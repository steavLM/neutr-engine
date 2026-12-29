// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// glimmer_flash_handle_state.cuh — GlimmerHandle State, Lifecycle & Wave 5/8 Helpers
//
// Part of the single-TU modular decomposition of `strata_glimmer_flash.cu`.
// Included strictly in order by `strata_glimmer_flash.cu` so the 42 Glimmer
// kernel headers (non-template __global__) and `neutr_splines.cuh`
// (__constant__ c_spline_meta) keep exact single-TU linkage and 0 B spills.
// =============================================================================
#pragma once

// =============================================================================
// Opaque C ABI Engine Handle (`struct GlimmerHandle`)
// =============================================================================

struct GlimmerHandle {
  using Clock = std::chrono::steady_clock;

  GlimmerConfig                  cfg{};
  GlimmerRuntimeConfig           runtime_cfg = glimmer_runtime_config_default();
  std::string                    model_dir_path;
  uint32_t                       flags              = 0;
  int32_t                        max_ctx            = 8192;
  int32_t                        max_slots          = 1;
  int32_t                        vmm_prewarm_slots  = 1;
  glimmer_tc::PrecisionMode      precision_mode     = glimmer_tc::PrecisionMode::MODELOPT_MIXED;
  glimmer_tc::ActQuantMode       act_quant_mode     = glimmer_tc::ActQuantMode::STATIC_INPUT_SCALE;
  bool                           use_neutr_splines  = false;
  bool                           use_graphs         = true;
  bool                           deterministic      = false;
  bool                           use_sam            = true;
  bool                           use_lm_shortlist   = true;
  bool                           use_tc_flash_prefill = true;

  // Wave 10 Architecture Feature Toggles & Preserved Caller Intent
  bool                           requested_w4a4_mlp      = false;  // H6: Preserves caller W4A4_MLP before sm_12x clamp
  bool                           use_fused_lmhead_argmax = true;   // W10-L1: sm_120a/sm_121a (NEUTR_FUSED_LMHEAD_ARGMAX=0 disables)
  bool                           use_lmhead_0kl_turbo    = true;   // 0-KL LM-Head: Strict 0.0 KL Kernels A+B+C (GLIMMER_LMHEAD_0KL_TURBO=0 disables)
  bool                           use_lm0kl_frspec        = true;   // 0-KL Kernel A: FR-Spec DFlash-2 32K + Dyn Prompt
  bool                           use_lm0kl_warppda       = true;   // 0-KL Kernel B: GraphedWarpPDA Sparse Active-Row LM-Head
  bool                           use_lm0kl_online        = true;   // 0-KL Kernel C: Fused Online M=1..64 Verify/Argmax
  bool                           use_5090_streamk_mb     = false;  // W10.5b: disabled/no-op (Stream-K strictly M==1 across decode/batch/multi)
  bool                           use_sm120_cublaslt_mlp  = false;  // Opt-in NEUTR_SM120_CUBLASLT_MLP=1 on RTX 5090 (sm_120a)
  int32_t                        prefill_chunk_cap       = glimmer_engine::kPrefillChunk;
  int32_t                        df2_taps_cap            = glimmer_engine::kPrefillChunk;
  int32_t                        hyperdrive_mode    = GLIMMER_HYPERDRIVE_SAFE;
  float                          hyperdrive_eps     = 0.0f;
  int32_t                        hyperdrive_max_k   = 15;

  strata::locality_domain::ProcessSmQuotaPartitioner sm_quota_partitioner{};
  cudaStream_t                   stream             = nullptr;
  cudaStream_t                   dynctx_cap_stream  = nullptr;
  size_t                         weight_vram_bytes  = 0;
  size_t                         scratch_vram_bytes = 0;
  size_t                         device_total_vram_bytes = 0;

  // Base 52L weights (Planar-P6/8 NVFP4)
  glimmer_tc::Nvfp4EmbedTable    embed_tokens{};
  glimmer_tc::Nvfp4Matrix        lm_head{};             // Full 202,048 (:8085 strictly 0.0 KL!)
  __nv_bfloat16*                 d_norms_arena      = nullptr;
  __nv_bfloat16*                 d_final_norm_w     = nullptr;
  glimmer_engine::GlimmerLayerWeights layers[glimmer_engine::kNumLayers]{};

  // Wave 4/9 DFlash-2 W2-202K (GB10) / W2-64K + R32 (RTX 5090 >64 SMs) + Zero-Copy Planar-P6 Rescore
  glimmer::GlimmerW2LMHead       df2_w2_head{};
  int32_t*                       d_df2_w2_vmap      = nullptr;
  glimmer::GlimmerExternalEmbed  df2_ext_embed{};
  glimmer::GlimmerExternalLMHead df2_ext_lm_head{};

  // Wave 4 TMA/Persistent W4A16 scratch (64 * kInter = 2.44 MiB) + Tree-16 & Fused Batch Workspaces
  glimmer_tma::W4A16Workspace    tma_f16_ws{};
  glimmer_mixed::GlimmerRaggedBatchDesc     tree_desc;
  glimmer_mixed::GlimmerMixedAttnWorkspace  tree_attn_ws;
  glimmer_mixed::GlimmerRaggedBatchDesc     batch_desc;
  glimmer_mixed::GlimmerMixedAttnWorkspace  batch_attn_ws;
  glimmer_engine::BatchRowSampleDesc*       d_batch_sample_descs = nullptr;  // [64]
  int32_t*                                  d_emitted_masked     = nullptr;  // [64] (glimmer::kSpecTree64Nodes)
  int32_t*                                  d_sam_seed_stage     = nullptr;  // [8192] = 32 KiB dedicated SAM seed staging (H1)
  int32_t*                                  h_sam_seed_pinned    = nullptr;  // [4 * 8192] = 128 KiB event-guarded host-pinned bounce ring
  cudaEvent_t                               ev_sam_seed_h2d[glimmer_hf_policy::kSamSeedPinnedRingSlots]{};
  bool                                      sam_seed_ring_armed[glimmer_hf_policy::kSamSeedPinnedRingSlots]{};
  uint32_t                                  sam_seed_ring_cursor = 0u;
  glimmer_hyperlmhead::HyperLmHeadWorkspace hyperlm_ws{};                    // Opt-in Tier A / Tier B Hyper-LMHead (0 B when off)
  glimmer_hyperprefill::HyperPrefillQsa4MWorkspace hyperprefill_qsa_ws{};    // Opt-in Path 2 certified QSA-4M prefill (0 B when off)
  mutable bool                              warned_hyperlm_tierb_8085 = false;
  mutable bool                              warned_hyperprefill_qsa4m_guard = false;

  // Wave 4-N5 Grace 20-Core NVLink-C2C / PCIe Coherent Mailbox + 0-us Cancel Mask Arena
  glimmer_grace::GlimmerGraceCoherentArena  grace_arena;
  bool                                      grace_mbox_poll_enabled = false;

  // Bit-exact lossless NTLK KV codec workspace (0 B VRAM when mode == OFF)
  mutable neutr_kv_codec::GpuCodecWorkspace kv_codec;

  // Async MappedHost grammar mailbox runtime & per-slot bindings (0 B idle when unused)
  neutr_grammar::MailboxRuntime             gm_rt{};
  uint64_t                                  slot_async_gram_gen[glimmer_engine::kMaxSlots]{};
  bool                                      slot_async_gram_active[glimmer_engine::kMaxSlots]{};
  int32_t*                                  d_gm_row_offsets    = nullptr;
  int32_t*                                  d_gm_row_counts     = nullptr;
  int8_t*                                   d_gm_tree_parent_i8 = nullptr;
  uint32_t*                                 h_gm_fc_pinned      = nullptr;

  // Wave 4 `:8086` Superluminal-ONLY Accelerators (NEVER allocated or invoked on `:8085`!)
  bool                                      superluminal_init_attempted = false;
  glimmer_dynctx::GlimmerDynCtxShortlist    dynctx;
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
  glimmer_qsa::GlimmerQsaCache              qsa_cache;
  glimmer_qsa::GlimmerQsaWorkspace          qsa_ws;
  glimmer_qsa::GlimmerQsaPolicy             qsa_pol = glimmer_qsa::GlimmerQsaPolicy::lossless_dense();
  glimmer_mix1::GlimmerMix1ModelPack        mix1_pack;
#endif

  // Wave 5 CascadeDF2 (:8085 0.0 KL & :8086) + `:8086`-ONLY QSA-4M / Orbital / NVMe / NoPe-Gist!
  int32_t                                   kv_mode                      = GLIMMER_KV_FULL_VMM;
  uint64_t                                  kv_tier_commit_hash          = 0ULL;
  int32_t                                   cascade_df2_enabled          = 1;
  int32_t                                   hyperflash_max_hops          = 2;
  mutable uint64_t                          cached_hf_step_counts[glimmer_hyperflash::kNumHyperFlashModes] = {0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL};
  mutable uint64_t                          cached_hf_w5_counts[3]       = {0ULL, 0ULL, 0ULL};
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
  int32_t                                   qsa4m_threshold              = glimmer_qsa4m::kSuperluminalQsa4MThresh;
  glimmer_qsa4m::GlimmerOrbitalCoherentRing orbital_ring;
  glimmer_qsa4m::GlimmerNvmeKvPager         nvme_pager;
  glimmer_engine::GlimmerQsa4MRuntime       qsa4m;
  glimmer_nope_gist::NoPeGistCompactionWorkspace nope_gist_ws;
  glimmer_engine::GlimmerNoPeGistSlotRuntime     nope_slots[glimmer_engine::kMaxSlots];
  glimmer_narmer_orbital::NarmerOrbitalRuntime   narmer_orbital;
  bool                                      narmer_bounded_global_vmm    = false;
  glimmer_prov::ProvBiasState               narmer_prov_bias{};  // default-OFF opt-in (0 B when STRATA_PROV_BIAS_PATH unset; O(1) frame_cap/slot)
  glimmer_prov::ProvBiasState               full_prov_bias{};    // default-OFF opt-in for :8086 FULL_VMM per-token NEUTRPRV v2 bias (0 B when unset)

  const float* full_prov_layer_bias_ptr(int32_t full_layer_idx) const noexcept {
    if (!full_prov_bias.enabled || full_prov_bias.d_bias == nullptr ||
        full_layer_idx < 0 || full_layer_idx >= full_prov_bias.n_layers) {
      return nullptr;
    }
    return full_prov_bias.d_bias +
           static_cast<size_t>(full_layer_idx) *
           static_cast<size_t>(full_prov_bias.n_heads_q) *
           static_cast<size_t>(full_prov_bias.n_tags);
  }

  const uint8_t* full_prov_slot_tags_ptr(int32_t slot_id) const noexcept {
    if (!full_prov_bias.enabled || full_prov_bias.d_kv_prov == nullptr ||
        slot_id < 0 || slot_id >= full_prov_bias.max_slots) {
      return nullptr;
    }
    return full_prov_bias.d_kv_prov +
           static_cast<size_t>(slot_id) * static_cast<size_t>(full_prov_bias.max_ctx);
  }

  const float* narmer_prov_layer_bias_ptr(int32_t full_layer_idx) const noexcept {
    if (!narmer_prov_bias.enabled || narmer_prov_bias.d_bias == nullptr ||
        full_layer_idx < 0 || full_layer_idx >= narmer_prov_bias.n_layers) {
      return nullptr;
    }
    return narmer_prov_bias.d_bias +
           static_cast<size_t>(full_layer_idx) *
           static_cast<size_t>(narmer_prov_bias.n_heads_q) *
           static_cast<size_t>(narmer_prov_bias.n_tags);
  }

  const uint8_t* narmer_prov_frame_tags_ptr(int32_t slot_id) const noexcept {
    if (!narmer_prov_bias.enabled || narmer_prov_bias.d_kv_prov == nullptr ||
        slot_id < 0 || slot_id >= narmer_prov_bias.max_slots) {
      return nullptr;
    }
    return narmer_prov_bias.d_kv_prov +
           static_cast<size_t>(slot_id) * static_cast<size_t>(narmer_prov_bias.max_ctx);
  }

  void init_narmer_prov_slot_tags(int32_t slot_id, cudaStream_t s) {
    if (!narmer_prov_bias.enabled || slot_id < 0 || slot_id >= narmer_prov_bias.max_slots) return;
    if (!nope_slots[slot_id].frame.ready) return;
    const auto& c = nope_slots[slot_id].frame.cfg;
    const int32_t fc = c.frame_cap();
    uint8_t* tags = const_cast<uint8_t*>(narmer_prov_frame_tags_ptr(slot_id));
    if (!tags || fc > narmer_prov_bias.max_ctx) return;
    (void)cudaMemsetAsync(tags, static_cast<int>(glimmer_prov::PROV_SYSTEM), static_cast<size_t>(fc), s);
    if (c.gist_cap > 0) {
      glimmer_narmer_orbital::k_narmer_prov_fill_band<<<static_cast<unsigned>((c.gist_cap + 127) / 128), 128u, 0, s>>>(
          tags, fc, c.gist_offset(), c.gist_cap, static_cast<uint8_t>(glimmer_prov::PROV_RECALLED_STALE_KV));
    }
    if (c.recalled_cap > 0) {
      glimmer_narmer_orbital::k_narmer_prov_fill_band<<<static_cast<unsigned>((c.recalled_cap + 127) / 128), 128u, 0, s>>>(
          tags, fc, c.recalled_offset(), c.recalled_cap, static_cast<uint8_t>(glimmer_prov::PROV_RECALLED_STALE_KV));
    }
    if (c.window_cap > 0) {
      glimmer_narmer_orbital::k_narmer_prov_fill_band<<<static_cast<unsigned>((c.window_cap + 127) / 128), 128u, 0, s>>>(
          tags, fc, c.window_offset(), c.window_cap, static_cast<uint8_t>(glimmer_prov::PROV_CURRENT_SELF));
    }
  }
  uint64_t                                  nope_gist_compactions_total  = 0;
  glimmer_kivi2_rt::GlimmerKivi2Runtime     kivi2_rt;
#endif  // STRATA_ENABLE_SUPERLUMINAL_ENABLED

  // Hybrid KV Cache & Attention Workspace
  glimmer_attn::GlimmerHybridKVCache kv;
  glimmer_attn::GlimmerAttnWorkspace attn_ws;
  glimmer_attn::BF16TokenKV*         d_spec_swa_stage = nullptr;  // [39 * 512] = 19.5 MiB

  // Per-slot state
  int32_t                        slot_seq_len[glimmer_engine::kMaxSlots]{};
  int32_t                        slot_sam_len[glimmer_engine::kMaxSlots]{};
  std::vector<int32_t>           slot_tokens[glimmer_engine::kMaxSlots];
  __nv_bfloat16*                 d_slot_last_hidden = nullptr;  // [max_slots, kHidden] BF16 (13 KiB/slot)
  std::vector<uint8_t>           slot_last_hidden_valid;
  std::vector<int32_t>           slot_last_hidden_seq_len;
  std::vector<int32_t>           slot_last_argmax_tok;

  bool has_valid_last_hidden(int32_t slot_id) const noexcept {
    if (d_slot_last_hidden == nullptr || slot_id < 0 || slot_id >= max_slots) return false;
    const size_t idx = static_cast<size_t>(slot_id);
    return idx < slot_last_hidden_valid.size() &&
           idx < slot_last_hidden_seq_len.size() &&
           slot_last_hidden_valid[idx] != 0u &&
           slot_seq_len[slot_id] > 0 &&
           slot_last_hidden_seq_len[idx] == slot_seq_len[slot_id];
  }
  int32_t*                       d_pos0_scalar      = nullptr;
  int32_t*                       d_slot_ids_batch   = nullptr;
  int32_t*                       d_pos_ids_batch    = nullptr;
  uint32_t*                      d_logit_mask[glimmer_engine::kMaxSlots]{};
  int32_t                        logit_mask_words[glimmer_engine::kMaxSlots]{};

  // Optional residual-stream probe capture

  // Activation & Scratch Buffers (pre-allocated once, Graph-safe!)
  int32_t*                       d_tok_ids          = nullptr;  // [kPrefillChunk]
  __nv_bfloat16*                 d_h                = nullptr;  // [kPrefillChunk, 6656]
  __nv_bfloat16*                 d_x_norm           = nullptr;  // [kPrefillChunk, 6656]
  __nv_bfloat16*                 d_qkvg             = nullptr;  // [kPrefillChunk, 8704]
  __nv_bfloat16*                 d_q_rot            = nullptr;  // [kPrefillChunk, 4096]
  __nv_bfloat16*                 d_attn_out         = nullptr;  // [kPrefillChunk, 4096]
  __nv_bfloat16*                 d_sub_out          = nullptr;  // [kPrefillChunk, 6656]
  __nv_bfloat16*                 d_mlp_act_bf16     = nullptr;  // [kPrefillChunk, 19968]
  __nv_bfloat16*                 d_mlp_gateup_bf16  = nullptr;  // [kPrefillChunk, 39936] (W4A16 only)
  __half*                        d_prefill_f16      = nullptr;  // [kPrefillChunk, 6656] native FP16 prefill scratch
  glimmer_tc::Nvfp4ActMatrix     act_h_nv{};                    // [kPrefillChunk, 6656]
  glimmer_tc::Nvfp4ActMatrix     act_i_nv{};                    // [kPrefillChunk, 19968]
  glimmer_tc::LmHeadWorkspace    lm_ws{};                       // [512]
  float*                         d_logits           = nullptr;  // [32, 202048]
  int32_t*                       d_argmax_ids       = nullptr;  // [512]
  float*                         d_argmax_vals      = nullptr;  // [512]

  // DFlash-2, N-Gram/SAM & Wave 4 Conditional CUDA 13.0 WHILE+IF SpecDevLoop State
  bool                           has_dflash         = false;
  glimmer::GlimmerDFlash2Engine  dflash;
  glimmer::GlimmerSpecDevLoopState spec_state;
  std::unique_ptr<glimmer_engine::GlimmerDevLoopRunnerT> spec_runner;
  float*                         d_df2_taps         = nullptr;  // [kPrefillChunk, 5 * 6656]
  float*                         d_ar_tap_ring      = nullptr;  // [16, 5 * 6656] lazy M=1 tap buffer
  int32_t                        ar_tap_pos0        = 0;
  int32_t                        ar_tap_count       = 0;
  int32_t*                       d_df2_draft_out    = nullptr;  // [32 * 16]
  int32_t*                       d_df2_draft_len    = nullptr;  // [32]
  int32_t*                       d_df2_anchor_dev   = nullptr;  // [32]
  int32_t*                       d_df2_pos0_dev     = nullptr;  // [32]
  int32_t*                       d_spec_emitted     = nullptr;  // [32 * 16]
  int32_t*                       d_spec_n_accepted  = nullptr;  // [32]
  int32_t*                       d_spec_n_commit    = nullptr;  // [32]
  int32_t*                       d_spec_next_anchor = nullptr;  // [32]
  int32_t*                       d_inj_src_row      = nullptr;  // [512] P1-1 batched DF2 inject maps
  int32_t*                       d_inj_slot_id      = nullptr;  // [512]
  int32_t*                       d_inj_pos          = nullptr;  // [512]
  int32_t*                       d_inj_new_kv_len   = nullptr;  // [32]
  glimmer::GlimmerNgramSamPool   sam_pool;
  bool                           sam_ready          = false;
  bool                           sam_shared_seeded  = false;
  int32_t                        sam_shared_slot    = -1;

  // Optional 50L ViT-G/14 Vision Encoder (0.0 MiB idle VRAM!)
  bool                           has_vit            = false;
  glimmer::GlimmerVitRuntime     vit;

  // Certified NeuTR Spline Bank + Optional External FastSplineTables
  glimmer_neutr::GlimmerNeutrSplineBank spline_bank;
  mutable glimmer_neutr::GlimmerNeutrAuditSnapshot cached_audit_snap{};
  mutable bool                   cached_audit_valid  = false;
  mutable uint64_t               cached_audit_gen    = 0ULL;
  mutable uint64_t               cached_audit_toks   = 0ULL;
  mutable uint64_t               cached_audit_rounds = 0ULL;
  mutable double                 cached_audit_ms_sum = -1.0;
  mutable Clock::time_point      cached_audit_tp{};
  mutable uint64_t               cached_cascade_m16_steps     = 0ULL;
  mutable uint64_t               cached_cascade_m32_df2_steps = 0ULL;
  mutable uint64_t               cached_cascade_m32_sam_steps = 0ULL;
  mutable uint64_t               cached_orbital_injected_tot  = 0ULL;

  bool is_stream_capturing() const noexcept {
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    const cudaError_t err = cudaStreamIsCapturing(stream, &cs);
    if (err != cudaSuccess) {
      (void)cudaGetLastError();
      return true;
    }
    return cs != cudaStreamCaptureStatusNone;
  }
  strata::FastSplineTables       df2_spline_tbl{};
  int32_t                        df2_is_neutr       = 0;
  strata::FastSplineMeta*        d_ext_sp_meta      = nullptr;
  strata::FastSeg*               d_ext_sp_segs      = nullptr;
  uint32_t*                      d_ext_sp_hints     = nullptr;
  strata::FastSeg*               d_ext_sp_direct    = nullptr;

  // Persistent CUDA Graph for M=1 decode on slot 0 (SpecDevLoop manages its own WHILE+IF graph!)
  cudaGraph_t                    graph_m1           = nullptr;
  cudaGraphExec_t                exec_m1            = nullptr;
  int32_t                        graph_hd_mode      = GLIMMER_HYPERDRIVE_SAFE;
  int32_t                        graph_kv_mode      = GLIMMER_KV_FULL_VMM;
  uint64_t                       graph_kivi2_gen    = 0ULL;
  int32_t                        graph_m1_split_bkt = -1;
  bool                           graph_qsa_active   = false;
  bool                           graph_qsa4m_active = false;
  bool                           graph_captured_any = false;
  bool                           profile_done       = false;
  bool                           profile_enabled    = false;

  // GPU Prefix Snapshot Cache
  std::unordered_map<int32_t, glimmer_engine::GpuPrefixSlot> gpu_prefixes;
  size_t                         gpu_prefix_used_bytes  = 0;

  // Zero-Recapture CUDA VMM Sleep & Wake State (preserves reserved VAs & captured CUDA Graphs)
  int32_t                        sleep_level            = 0;
  uint64_t                       sleep_reclaimed_bytes  = 0ULL;
  size_t                         l2_persist_win_bytes   = 0;
  size_t                         l2_persist_hw_limit    = 0;


  // Reusable host buffers
  std::vector<float>                      h_logits_tmp;
  std::vector<float>                      h_probs_tmp;

  // Wave 7 Multi-GPU Tensor Parallelism (tp_size in {1, 2, 4, 8})
  int32_t                                 tp_size = 1;
  int32_t                                 tp_dev0 = 0;
  std::unique_ptr<glimmer_tp::GlimmerTpEngine> tp;

  bool is_tp() const noexcept { return tp_size > 1 && tp != nullptr && tp->initialized; }

  // Live Telemetry
  double   prefill_ms_total     = 0.0;
  double   decode_ms_total      = 0.0;
  uint64_t prefill_tokens_total = 0;
  uint64_t decode_tokens_total  = 0;
  uint64_t spec_rounds          = 0;
  uint64_t drafts_offered       = 0;
  uint64_t drafts_accepted      = 0;
  uint64_t ngram_hits           = 0;
  uint64_t sam_hits             = 0;

  // Wave 8 Integrated Engine State (Lossless :8085 Firewall + Lazy Superluminal :8086)
  static constexpr int32_t                kWave8HistCapPerSlot            = 4096;
  uint64_t                                wave8_flags                     = glimmer_engine::kWave9DefaultLosslessFlags;
  uint64_t                                graph_wave8_flags               = glimmer_engine::kWave9DefaultLosslessFlags;
  uint64_t                                graph_m1_streamk_per_launch     = 0ULL;
  uint64_t                                graph_m1_pdl_per_launch         = 0ULL;
  uint64_t                                graph_verify_streamk_per_round  = 0ULL;
  uint64_t                                graph_verify_pdl_per_round      = 0ULL;
  bool                                    wave8_capturing_m1              = false;
  bool                                    wave8_capturing_verify          = false;

  glimmer_streamk::StreamKWorkspace       wave8_streamk_ws{};
  glimmer_streamk::GlimmerL2InversionPolicy wave8_l2_policy{};
  glimmer_streamk::GlimmerRooflineProfile wave8_roofline{};
  glimmer_pdl_attn::PdlAttnWorkspace      wave8_pdl_ws{};
  // [kMaxBatchSpecTokens * 104] FP32 (~104 KiB): partial_sum_sq sink for
  // launch_stage3_oproj_* when sum-of-squares output is requested (nullptr skips it on M=1 high-SM).
  float*                                  d_wave8_oproj_sumsq = nullptr;
  // [2048] u32 (8 KiB): auto-reset arrival counters for opt-in NEUTR_5090_GU_FUSED_KS2=1.
  uint32_t*                               d_wave8_gu_ks2_arr  = nullptr;
  glimmer_engine::Wave8LmUnifiedWorkspace wave8_lm_ws{};

  // Wave 8 Adaptive [F5-3] K* per-slot effort & draft K hint
  int32_t                                 slot_effort_level[glimmer_engine::kMaxSlots]{};
  int32_t                                 slot_draft_k_hint[glimmer_engine::kMaxSlots]{};
  int32_t                                 wave8_active_k_star_slot0       = 15;

  // Wave 8/9 WarpPDA-ForcedSplice per-slot lazy state + Track 2 GraphedWarpPDA Runner (0B idle VRAM!)
  glimmer_engine::Wave8SlotWarpPdaState   wave8_pda[glimmer_engine::kMaxSlots];
  glimmer_warppda_graph::WarpPdaGraphRunner wave9_warppda_runner{};
  uint64_t                                wave9_warppda_graph_epoch       = 0ULL;

  // Wave 8 GPU-Native Penalties + 168 B/tok Top-Logprobs (0B idle VRAM!)
  bool                                    wave8_pen_ready                 = false;
  glimmer_penalties::GlimmerSlotPenaltyConfig h_pen_cfgs[glimmer_engine::kMaxSlots]{};
  glimmer_penalties::GlimmerSlotPenaltyConfig* d_pen_cfgs                 = nullptr;
  int32_t*                                d_pen_hist_tokens               = nullptr;
  int32_t*                                d_pen_hist_counts               = nullptr;
  int32_t*                                d_pen_bias_tokens               = nullptr;
  float*                                  d_pen_bias_vals                 = nullptr;
  int32_t*                                d_pen_row_to_slot               = nullptr;
  std::vector<int32_t>                    slot_pen_hist_toks[glimmer_engine::kMaxSlots];
  std::vector<int32_t>                    slot_pen_hist_cnts[glimmer_engine::kMaxSlots];
  std::unordered_map<int32_t, int32_t>    slot_pen_hist_idx[glimmer_engine::kMaxSlots];
  bool                                    slot_pen_hist_synced[glimmer_engine::kMaxSlots]{};
  uint32_t                                slot_pen_hist_saturated[glimmer_engine::kMaxSlots]{};
  uint64_t                                wave8_pen_hist_saturated        = 0ULL;

  static constexpr int32_t kWave8SpecLogprobsCap = 512;
  int32_t                                 slot_top_logprobs_k[glimmer_engine::kMaxSlots]{};
  bool                                    wave8_logprobs_ready            = false;
  glimmer_penalties::TopLogprobsWorkspace wave8_logprobs_ws{};
  glimmer_penalties::GlimmerTopLogprobsResult* d_wave8_top_logprobs       = nullptr;
  glimmer_penalties::GlimmerTopLogprobsResult* d_wave8_spec_logprobs      = nullptr;
  int32_t*                                     d_wave8_spec_logprobs_count = nullptr;
  mutable std::deque<GlimmerWave8TopLogprobsResult> slot_logprobs_ring[glimmer_engine::kMaxSlots];

  // Wave 8/9 OmniTrie-64 Cold-Prose Controller + Online DF2 Bundle + Chunked Batch B=64
  glimmer_tree64::Tree64VerifyWorkspace   wave8_tree64_ws{};
  glimmer_df2_online::B51OnlineHead       wave8_df2_online{};
  glimmer_chunked::HybridHardwareBudget   wave8_chunked_budget{};
  glimmer_wave9::Wave9ColdProseController wave9_ctrl{};
  glimmer_wave9::Wave9OnlineDrafterBundle wave9_online{};

  // Wave 10 Pre-Allocated Graph-Safe Workspaces (0 B in TP mode!)
  // Track W10-L1 (~2.0625 MiB) + 0-KL LM-Head Workspaces
  glimmer_lmhead_fused::FusedArgmaxWorkspace  fused_lm_ws{};
  glimmer_lmhead_0kl::FrSpecShortlist          lm0kl_frspec{};
  bool                                         lm0kl_frspec_ready = false;
  glimmer_lmhead_0kl::WarpPdaSparseLmWorkspace lm0kl_warppda{};
  glimmer_lmhead_0kl::OnlineVerifyWorkspace    lm0kl_online{};

  // Opt-in RTX 5090 (sm_120a) cuBLASLt NVFP4 MLP context (NEUTR_SM120_CUBLASLT_MLP=1; 0 B otherwise)
  glimmer_cublaslt_nvfp4::Sm120CublasLtContext  sm120_ctx;


#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
  // Wave 8 :8086-ONLY Superluminal Subsystems (NEVER allocated or invoked on :8085!)
  glimmer_thought_gate::ThoughtGateDeviceContext wave8_tg_ctx{};
  glimmer_thought_gate::ThoughtGateConfig wave8_tg_cfg{};
  int32_t*                                d_wave8_tg_out_toks             = nullptr;
  uint32_t*                               d_wave8_tg_triggers             = nullptr;
  bool                                    wave8_tg_ready                  = false;

  glimmer_tq::TurboQuantConfig            wave8_tq_cfg                    = glimmer_tq::TurboQuantConfig::lossless_8085();
  glimmer_tq::TurboQuantRotation          wave8_tq_rot{};
  glimmer_tq::TurboQuantCertResult*       d_wave8_tq_cert                 = nullptr;
  float*                                  d_wave8_tq_q_f32                = nullptr;
  float*                                  d_wave8_tq_k_f32                = nullptr;
  __half*                                 d_wave8_tq_blk_mu               = nullptr;
  __nv_bfloat16*                          d_wave8_tq_blk_rad              = nullptr;
  float*                                  d_wave8_tq_blk_ub               = nullptr;
  float*                                  d_wave8_tq_log_z                = nullptr;
  uint32_t*                               d_wave8_tq_sel_bm               = nullptr;
  int32_t*                                d_wave8_tq_sel_blks             = nullptr;
  bool                                    wave8_tq_ready                  = false;

  glimmer_lexhash::LexHashConfig          wave8_lex_cfg                   = glimmer_lexhash::LexHashConfig::lossless_8085();
  glimmer_lexhash::LexHashIndex           wave8_lex_idx{};
  uint64_t*                               d_wave8_lex_keys                = nullptr;
  uint32_t*                               d_wave8_lex_blks                = nullptr;
  uint32_t*                               d_wave8_lex_out_blks            = nullptr;
  uint32_t*                               d_wave8_lex_out_cnt             = nullptr;
  bool                                    wave8_lex_ready                 = false;
#endif  // STRATA_ENABLE_SUPERLUMINAL_ENABLED

  // Wave 8 Telemetry Counters
  uint64_t                                wave8_streamk_gemm_dispatches     = 0ULL;
  uint64_t                                wave8_pdl_attn_dispatches         = 0ULL;
  uint64_t                                wave8_lm_unified_dispatches       = 0ULL;
  uint64_t                                wave8_warp_pda_spliced_tokens     = 0ULL;
  uint64_t                                wave8_warp_pda_masked_steps       = 0ULL;
  uint64_t                                wave8_adaptive_k_star_overrides   = 0ULL;
  uint64_t                                wave8_tree64_omnitrie_steps       = 0ULL;
  uint64_t                                wave8_chunked_batch_steps         = 0ULL;
  uint64_t                                wave8_gpu_penalty_steps           = 0ULL;
  uint64_t                                wave8_top_logprobs_tokens         = 0ULL;
  uint64_t                                wave8_mmap_brain_loads            = 0ULL;
  uint64_t                                wave8_super_thought_gate_triggers = 0ULL;
  uint64_t                                wave8_super_turboquant_certified  = 0ULL;

#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
  // Wave 11 :8086-ONLY MFlashKV + Lookahead + EXL3 + TQ2 Runtime (NEVER allocated on :8085!)
  glimmer_mflash::GlimmerMFlashKvRuntime  w11_mflash{};
  bool                                    w11_lookahead_loaded              = false;
  float                                   w11_tq2_cert_eps                  = 0.05f;
  std::string                             w11_lookahead_path{};
  std::string                             w11_exl3_dir{};
  // Opt-In (:8086 Superluminal ONLY) Glimmer-PHOTON (`GHF1`, 0 B VRAM when unloaded!)
  glimmer_photon::GlimmerPhotonRuntime    w12_photon{};
  std::string                             w12_photon_path{};
  // Opt-In (:8086 Superluminal ONLY) Certified Selective Global-KV runtime (0 B VRAM when OFF)
  bool                                     selective_kv_active               = false;
  neutr_selective_kv::SelectiveKvParams    selective_kv_cfg{};
  glimmer_selkv::GlimmerSelectiveKvRuntime selkv_rt{};
  uint64_t                                 graph_selkv_gen                   = 0ULL;
  bool                                     graph_selkv_active                = false;
#endif  // STRATA_ENABLE_SUPERLUMINAL_ENABLED

  void invalidate_graphs(bool keep_warppda_graph = false) {
    if (exec_m1)  { cudaGraphExecDestroy(exec_m1);  exec_m1  = nullptr; }
    if (graph_m1) { cudaGraphDestroy(graph_m1);     graph_m1 = nullptr; }
    if (spec_runner) spec_runner->invalidate_graph();
    if (tp) tp->invalidate_graphs();
    if (!keep_warppda_graph) {
      wave9_warppda_runner.invalidate_graphs();
      wave9_warppda_graph_epoch += 1ULL;
    }
    graph_captured_any = false;
    if (has_dflash) dflash.destroy_cached_graph();
  }

  void destroy_all() {
    gm_rt.abort_for_teardown();
    if (tp) {
      tp->destroy();
      tp.reset();
      (void)cudaSetDevice(tp_dev0);
    }
    if (stream) (void)cudaStreamSynchronize(stream);
    invalidate_graphs();
    spec_runner.reset();
    spec_state.destroy();
    grace_arena.destroy();

    if (d_gm_row_offsets)    { cudaFree(d_gm_row_offsets);    d_gm_row_offsets    = nullptr; }
    if (d_gm_row_counts)     { cudaFree(d_gm_row_counts);     d_gm_row_counts     = nullptr; }
    if (d_gm_tree_parent_i8) { cudaFree(d_gm_tree_parent_i8); d_gm_tree_parent_i8 = nullptr; }
    if (h_gm_fc_pinned)      { cudaFreeHost(h_gm_fc_pinned);  h_gm_fc_pinned      = nullptr; }
    gm_rt.destroy();
    for (int32_t s = 0; s < glimmer_engine::kMaxSlots; ++s) {
      slot_async_gram_active[s] = false;
      slot_async_gram_gen[s]    = 0ULL;
    }
    kv_codec.destroy();

    for (auto& kvp : gpu_prefixes) kvp.second.free_gpu();
    gpu_prefixes.clear();
    gpu_prefix_used_bytes = 0;
    sleep_level           = 0;
    sleep_reclaimed_bytes = 0ULL;
    slot_last_hidden_valid.clear();
    slot_last_hidden_seq_len.clear();
    slot_last_argmax_tok.clear();

    destroy_wave8_all();

    // Wave 10 / 0-KL LM-Head zero-leak workspace teardown
    glimmer_lmhead_fused::free_workspace(&fused_lm_ws);
    lm0kl_frspec.destroy();
    lm0kl_frspec_ready = false;
    lm0kl_warppda.destroy();
    lm0kl_online.destroy();
    sm120_ctx.destroy();

    for (int32_t s = 0; s < glimmer_engine::kMaxSlots; ++s) {
      if (d_logit_mask[s]) { cudaFree(d_logit_mask[s]); d_logit_mask[s] = nullptr; }
      logit_mask_words[s] = 0;
      slot_tokens[s].clear();
    }

    auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    cf(d_norms_arena);
    glimmer::free_w2_shortlist(df2_w2_head);
    cf(d_df2_w2_vmap);

    dynctx.destroy();
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
    qsa4m.destroy();
    orbital_ring.destroy();
    nvme_pager.destroy();
    for (int32_t s = 0; s < glimmer_engine::kMaxSlots; ++s) {
      nope_slots[s].destroy();
    }
    nope_gist_ws.destroy();
    narmer_prov_bias.destroy();
    full_prov_bias.destroy();
    narmer_orbital.destroy();
    qsa_ws.destroy();
    qsa_cache.destroy();
    selkv_rt.destroy();
    selective_kv_active = false;
    mix1_pack.release();
#endif  // STRATA_ENABLE_SUPERLUMINAL_ENABLED

    glimmer_tc::free_nvfp4_embed_table(&embed_tokens);
    glimmer_tc::free_nvfp4_matrix(&lm_head);
    for (int32_t il = 0; il < glimmer_engine::kNumLayers; ++il) {
      glimmer_tc::free_nvfp4_matrix(&layers[il].W_qkvg);
      glimmer_tc::free_nvfp4_matrix(&layers[il].W_o);
      glimmer_tc::free_nvfp4_matrix(&layers[il].W_gateup);
      glimmer_tc::free_nvfp4_matrix(&layers[il].W_down);
    }

    glimmer_tma::free_w4a16_workspace(&tma_f16_ws);
    tree_attn_ws.destroy();
    tree_desc.destroy();
    batch_attn_ws.destroy();
    batch_desc.destroy();
    cf(d_batch_sample_descs);
    cf(d_emitted_masked);
    cf(d_sam_seed_stage);
    for (int32_t i = 0; i < glimmer_hf_policy::kSamSeedPinnedRingSlots; ++i) {
      if (ev_sam_seed_h2d[i] != nullptr) {
        (void)cudaEventDestroy(ev_sam_seed_h2d[i]);
        ev_sam_seed_h2d[i] = nullptr;
      }
      sam_seed_ring_armed[i] = false;
    }
    if (h_sam_seed_pinned != nullptr) {
      (void)cudaFreeHost(h_sam_seed_pinned);
      h_sam_seed_pinned = nullptr;
    }
    sam_seed_ring_cursor = 0u;
    hyperlm_ws.destroy();
    hyperprefill_qsa_ws.destroy();

    glimmer_tc::free_nvfp4_act(&act_h_nv);
    glimmer_tc::free_nvfp4_act(&act_i_nv);
    glimmer_tc::free_lm_head_workspace(&lm_ws);

    cf(d_spec_swa_stage);
    cf(d_pos0_scalar); cf(d_slot_ids_batch); cf(d_pos_ids_batch);
    cf(d_tok_ids); cf(d_h); cf(d_x_norm); cf(d_qkvg); cf(d_q_rot);
    cf(d_attn_out); cf(d_sub_out); cf(d_mlp_act_bf16); cf(d_mlp_gateup_bf16); cf(d_prefill_f16);
    cf(d_logits); cf(d_argmax_ids); cf(d_argmax_vals);
    cf(d_slot_last_hidden);

    cf(d_df2_taps); cf(d_ar_tap_ring);
    cf(d_df2_draft_out); cf(d_df2_draft_len);
    cf(d_df2_anchor_dev); cf(d_df2_pos0_dev);
    cf(d_spec_emitted); cf(d_spec_n_accepted); cf(d_spec_n_commit); cf(d_spec_next_anchor);
    cf(d_inj_src_row); cf(d_inj_slot_id); cf(d_inj_pos); cf(d_inj_new_kv_len);

    cf(d_ext_sp_meta); cf(d_ext_sp_segs); cf(d_ext_sp_hints); cf(d_ext_sp_direct);

    if (has_dflash) { dflash.cleanup(); has_dflash = false; }
    if (sam_ready)  { sam_pool.destroy(); sam_ready = false; }
    if (has_vit)    { vit.cleanup(); has_vit = false; }

    spline_bank.destroy();
    attn_ws.destroy();
    kv.destroy();

    if (dynctx_cap_stream) { cudaStreamDestroy(dynctx_cap_stream); dynctx_cap_stream = nullptr; }
    if (sm_quota_partitioner.active) {
      // NEW-P2-4: Clear non-sticky SM-quota override so subsequent handles see full physical SMs!
      glimmer_hw::set_sm_quota_override(tp_dev0, 0);
    }
    if (sm_quota_partitioner.active && sm_quota_partitioner.owns_stream) {
      stream = nullptr;
      sm_quota_partitioner.destroy();
    } else {
      if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
      sm_quota_partitioner.destroy();
    }
  }

  ~GlimmerHandle() { destroy_all(); }

  bool is_superluminal_tier() const noexcept {
    return hyperdrive_mode >= GLIMMER_HYPERDRIVE_TURBO;
  }

#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
  bool is_kivi2_mode() const noexcept {
    return is_superluminal_tier() &&
           (kv_mode == GLIMMER_KV_KIVI2 || kv_mode == GLIMMER_KV_KEEPKV_20_80 ||
            kv_mode == GLIMMER_KV_ORBITAL_KIVI2);
  }

  bool is_qsa4m_mode() const noexcept {
    return is_superluminal_tier() &&
           (kv_mode == GLIMMER_KV_ORBITAL_QSA || kv_mode == GLIMMER_KV_ORBITAL_KIVI2);
  }

  bool is_small_vram_gpu() const noexcept {
    return device_total_vram_bytes > 0 && device_total_vram_bytes <= (26ULL << 30);
  }

  static size_t resolve_nvme_pager_cap_bytes(const std::string& dir, size_t default_cap) noexcept {
    size_t max_disk_bytes = default_cap;
    const char* env_gb = std::getenv("STRATA_GLIMMER_NVME_MAX_GB");
    bool has_env_cap = false;
    if (env_gb && env_gb[0] != '\0') {
      const long long gb = std::atoll(env_gb);
      if (gb > 0) {
        max_disk_bytes = static_cast<size_t>(gb) * (1ULL << 30);
        has_env_cap = true;
      }
    }
    if (!has_env_cap) {
      uint64_t avail_bytes = 0ULL;
      if (glimmer_qsa4m::GlimmerNvmeKvPager::query_free_space_bytes(dir.c_str(), avail_bytes)) {
        const uint64_t safe_cap = (avail_bytes / 5ULL) * 4ULL;
        const size_t min_floor = glimmer_qsa4m::GlimmerNvmeKvPager::kSlabDiskStride;
        if (safe_cap >= static_cast<uint64_t>(min_floor)) {
          max_disk_bytes = std::min<size_t>(default_cap, static_cast<size_t>(safe_cap));
        } else {
          // Leave at default_cap so enforce_free_space fails closed cleanly.
          max_disk_bytes = default_cap;
        }
      }
    }
    return max_disk_bytes;
  }

  bool ensure_kv_cap_for_mode(int32_t slot, int32_t end_pos, cudaStream_t s) {
    if (is_kivi2_mode() && kivi2_rt.ready) {
      return kv.ensure_slot_swa_only(slot, s) && kivi2_rt.ensure_slot_ready(slot);
    }
    if (is_nope_kv_mode() && narmer_bounded_global_vmm) {
      // Bounded Global NoPE VMM staging (page 0 = 2 MiB/layer * 13 = 26 MiB) instead of
      // mapping 3.66 GiB at 1M context (or ~14.6 GiB at 4.18M!).
      const int32_t stage_cap = std::min<int32_t>(
          end_pos, std::max<int32_t>(16, prefill_chunk_cap));
      return kv.ensure_slot_capacity(slot, stage_cap, s);
    }
    if (!kv.ensure_slot_capacity(slot, end_pos, s)) return false;
    if (is_superluminal_tier() && selective_kv_active && selkv_rt.ready &&
        kv_mode == GLIMMER_KV_FULL_VMM) {
      bool selkv_grew = false;
      if (!selkv_rt.ensure_slot_capacity(slot, end_pos, s, &selkv_grew)) return false;
      if (selkv_grew) invalidate_graphs();
    }
    return true;
  }
#else
  bool is_kivi2_mode() const noexcept { return false; }
  bool is_qsa4m_mode() const noexcept { return false; }

  bool is_small_vram_gpu() const noexcept {
    return device_total_vram_bytes > 0 && device_total_vram_bytes <= (26ULL << 30);
  }

  bool ensure_kv_cap_for_mode(int32_t slot, int32_t end_pos, cudaStream_t s) {
    return kv.ensure_slot_capacity(slot, end_pos, s);
  }
#endif  // STRATA_ENABLE_SUPERLUMINAL_ENABLED

  glimmer_lm_cert::GlimmerLmWeightView lm_weight_view() const noexcept {
    return glimmer_lm_cert::GlimmerLmWeightView::from_nvfp4_matrix(lm_head);
  }

  // Non-owning Nvfp4Matrix view over DynCtx's packed static shortlist (0B extra VRAM -> TMA48 TC!)
  glimmer_tc::Nvfp4Matrix dynctx_short_matrix_view() const noexcept {
    glimmer_tc::Nvfp4Matrix m{};
    m.q_tiles         = dynctx.d_short_q_tiles;
    m.s_tiles         = dynctx.d_short_s_tiles;
    m.row_id_map      = nullptr;
    m.N               = dynctx.V_short;
    m.K               = lm_head.K;
    m.n_row_tiles     = (dynctx.V_short + 15) >> 4;
    m.n_k128_tiles    = lm_head.n_k128_tiles;
    m.n_k256_tiles    = lm_head.n_k256_tiles;
    m.uniform_scale_2 = lm_head.uniform_scale_2;
    m.input_scale     = lm_head.input_scale;
    m.is_p6           = lm_head.is_p6;
    m.p6_base_off     = lm_head.p6_base_off;
    m.is_w4a4_trained = lm_head.is_w4a4_trained;
    m.seg_desc        = lm_head.seg_desc;
    return m;
  }

  void record_slot_tokens(int32_t slot_id, const int32_t* toks, int32_t n) {
    if (slot_id < 0 || slot_id >= max_slots || !toks || n <= 0) return;
    auto& v = slot_tokens[slot_id];
    constexpr size_t kMaxKeep = 65536;
    if (static_cast<size_t>(n) >= kMaxKeep) {
      v.assign(toks + (n - static_cast<int32_t>(kMaxKeep)), toks + n);
    } else {
      v.insert(v.end(), toks, toks + n);
      if (v.size() > kMaxKeep) {
        v.erase(v.begin(), v.begin() + static_cast<ptrdiff_t>(v.size() - kMaxKeep));
      }
    }
  }

  // Strictly lazy `:8086` Superluminal accelerator init (NEVER called on `:8085` lossless!)
  void ensure_superluminal_8086_ready() {
    using namespace glimmer_engine;
    if (!is_superluminal_tier() || is_tp()) {
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
      qsa_pol = glimmer_qsa::GlimmerQsaPolicy::lossless_dense();
#endif
      return;
    }
    if (superluminal_init_attempted) {
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
      if (qsa_cache.ready) {
        int32_t qsa_thresh = 65536;
        if (const char* ev = std::getenv("STRATA_GLIMMER_QSA_THRESHOLD")) {
          const int v = std::atoi(ev);
          if (v >= 4096) qsa_thresh = v;
        }
        qsa_pol = glimmer_qsa::GlimmerQsaPolicy::superluminal_8086(qsa_thresh);
      }
#endif
      return;
    }
    superluminal_init_attempted = true;

    // 1. :8086 DynCtx ASCII-First Shortlist + Cond-IF Fallback
    // (Skip when lm_head uses sm_86 Marlin-stride-4 so scalar DynCtx scorers never misread q_tiles.)
    if (use_lm_shortlist && !dynctx.active && lm_head.q_tiles != nullptr && !lm_head.is_sm86_stride4) {
      int32_t v_short = kDynCtxShortlistV;
      if (const char* ev = std::getenv("STRATA_GLIMMER_DYNCTX_V")) {
        const int v = std::atoi(ev);
        if (v >= 65536 && v <= 196608 && (v % 64) == 0) v_short = v;
      }
      std::vector<int32_t> ranked_ids;
      int32_t asc_inc = 0, asc_tot = 0;
      const std::string tok_path = model_dir_path + "/tokenizer.json";
      bool got_ascii = glimmer_dynctx::build_ascii_first_shortlist_from_tokenizer(
          tok_path, kVocab, v_short, ranked_ids, &asc_inc, &asc_tot);
      if (!got_ascii || static_cast<int32_t>(ranked_ids.size()) != v_short) {
        ranked_ids.resize(static_cast<size_t>(v_short));
        const int32_t n_spec = 2048;
        for (int32_t i = 0; i < v_short - n_spec; ++i) ranked_ids[static_cast<size_t>(i)] = i;
        for (int32_t i = 0; i < n_spec; ++i) {
          ranked_ids[static_cast<size_t>(v_short - n_spec + i)] = 200000 + i;
        }
      }
      if (dynctx.init_from_ranked_ids(
              lm_weight_view(), ranked_ids.data(), v_short, max_slots, max_slots, stream)) {
        if (!dynctx_cap_stream) {
          if (sm_quota_partitioner.active) {
            (void)sm_quota_partitioner.create_aux_stream(&dynctx_cap_stream, cudaStreamNonBlocking);
          } else {
            (void)cudaStreamCreateWithFlags(&dynctx_cap_stream, cudaStreamNonBlocking);
          }
        }
        weight_vram_bytes += dynctx.vram_bytes;
        const auto lmv = lm_weight_view();
        for (int32_t s = 0; s < max_slots; ++s) {
          if (!slot_tokens[s].empty()) {
            (void)dynctx.ingest_and_pack_host(
                lmv, s, slot_tokens[s].data(), static_cast<int32_t>(slot_tokens[s].size()), stream);
          }
        }
        std::fprintf(stderr,
            "[glimmer:8086] DynCtx ASCII-First Shortlist ready: V=%d (ascii=%d/%d, slots=%d, %.1f MiB)\n",
            v_short, asc_inc, asc_tot, max_slots, static_cast<double>(dynctx.vram_bytes) / (1024.0 * 1024.0));
      }
    }

#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
    // 2. :8086 QSA Hierarchical VMM Query-Sparse Attention (13 Global NoPE layers)
    bool want_qsa = true;
    if (const char* ev = std::getenv("STRATA_GLIMMER_QSA")) {
      if (std::strcmp(ev, "0") == 0 || std::strcmp(ev, "off") == 0 || std::strcmp(ev, "false") == 0) {
        want_qsa = false;
      }
    }
    if (want_qsa && !qsa_cache.ready) {
      int32_t qsa_thresh = 65536;
      if (const char* ev = std::getenv("STRATA_GLIMMER_QSA_THRESHOLD")) {
        const int v = std::atoi(ev);
        if (v >= 4096) qsa_thresh = v;
      }
      glimmer_qsa::GlimmerQsaConfig qc{};
      qc.max_slots            = max_slots;
      qc.max_global_ctx       = max_ctx;
      qc.num_global_layers    = kNumGlobLayers;
      qc.use_vmm              = kv.cfg.use_vmm;
      qc.vmm_max_bytes        = 4ULL << 30;
      qc.vmm_warm_cache_bytes = 32ULL << 20;
      if (qsa_cache.init(qc) && qsa_ws.init(std::min<int32_t>(max_slots, 8), max_ctx, 64)) {
        qsa_pol = glimmer_qsa::GlimmerQsaPolicy::superluminal_8086(qsa_thresh);
        for (int32_t s = 0; s < max_slots; ++s) {
          if (slot_seq_len[s] > 0) {
            (void)glimmer_qsa::launch_glimmer_qsa_rebuild_slot(kv, qsa_cache, s, slot_seq_len[s], stream);
          }
        }
        std::fprintf(stderr,
            "[glimmer:8086] QSA Hierarchical Global Attention ready: thresh=%d, vmm=%d\n",
            qsa_thresh, qsa_cache.vmm_active ? 1 : 0);
      } else {
        qsa_ws.destroy();
        qsa_cache.destroy();
        qsa_pol = glimmer_qsa::GlimmerQsaPolicy::lossless_dense();
      }
    }

    // 3. :8086 Opt-In MIX1 E8P / E8P+1b MLP Pack (ONLY when STRATA_GLIMMER_MIX1 is explicitly set!)
    if (const char* m1_env = std::getenv("STRATA_GLIMMER_MIX1")) {
      std::string preset(m1_env);
      if (preset == "e8p1b" || preset == "dual" || preset == "e8p") {
        glimmer_mix1::GlimmerMix1Plan plan{};
        if (preset == "e8p1b")     plan = glimmer_mix1::GlimmerMix1Plan::make_all_middle_e8p1b();
        else if (preset == "dual") plan = glimmer_mix1::GlimmerMix1Plan::make_dual_sensitivity(2.95f);
        else                       plan = glimmer_mix1::GlimmerMix1Plan::make_superluminal_e8p(8, 48);

        const char* home = std::getenv("HOME");
        const std::string cache_dir = (home && home[0]) ? (std::string(home) + "/.cache") : "/tmp";
        const std::string cache_path = cache_dir + "/glimmer_mix1_" + preset + ".gmx1";
        std::string err_msg;
        if (mix1_pack.load_from_file(cache_path.c_str(), /*max_M=*/64, &err_msg, &plan)) {
          std::fprintf(stderr, "[glimmer:8086] MIX1 (%s) loaded from cache %s (%.2f GiB)\n",
                       preset.c_str(), cache_path.c_str(),
                       static_cast<double>(mix1_pack.total_vram_bytes()) / (1024.0 * 1024.0 * 1024.0));
        } else {
          if (mix1_pack.ws.init(64, kHidden, kInter, stream) == cudaSuccess) {
            mix1_pack.plan = plan;
            bool ok_pack = true;
            for (int32_t il = 0; il < plan.n_layers && il < cfg.num_hidden_layers; ++il) {
              if (!plan.is_layer_compressed(il)) continue;
              if (glimmer_mix1::pack_planar_mlp_layer_to_mix1(
                      layers[il].W_gateup, layers[il].W_down,
                      plan.gate_fmt[il], plan.up_fmt[il], plan.down_fmt[il],
                      plan.hadamard_sign_mask, mix1_pack.ws.d_e8p_h2,
                      &mix1_pack.layers[il], stream) != cudaSuccess) {
                ok_pack = false;
                break;
              }
            }
            if (ok_pack && cudaStreamSynchronize(stream) == cudaSuccess) {
              mix1_pack.loaded = true;
              std::string save_err;
              (void)mix1_pack.save_to_file(cache_path.c_str(), &save_err);
              std::fprintf(stderr, "[glimmer:8086] MIX1 (%s) quantized & cached to %s (%.2f GiB, avg=%.2f bpw)\n",
                           preset.c_str(), cache_path.c_str(),
                           static_cast<double>(mix1_pack.total_vram_bytes()) / (1024.0 * 1024.0 * 1024.0),
                           plan.avg_mlp_bpw());
            } else {
              mix1_pack.release();
            }
          }
        }
      }
    }
#endif  // STRATA_ENABLE_SUPERLUMINAL_ENABLED
    (void)cudaStreamSynchronize(stream);
  }


  bool is_tap_layer(int32_t il, int32_t& out_tap_idx) const {
    for (int32_t t = 0; t < cfg.dflash.n_taps && t < GLIMMER_MAX_DFLASH_TAPS; ++t) {
      if (cfg.dflash.target_layer_ids[t] == il) {
        out_tap_idx = t;
        return true;
      }
    }
    return false;
  }

  bool ensure_w4a16_mlp_scratch() {
    if (d_mlp_gateup_bf16 != nullptr) return true;
    const size_t bytes =
        static_cast<size_t>(prefill_chunk_cap) * (2 * glimmer_engine::kInter) * sizeof(__nv_bfloat16);
    if (cudaMalloc(&d_mlp_gateup_bf16, bytes) != cudaSuccess) return false;
    scratch_vram_bytes += bytes;
    return true;
  }

  void flush_pending_ar_taps_slot0() {
    if (!has_dflash || ar_tap_count <= 0 || !d_ar_tap_ring) return;
    dflash.enqueue_inject_context_kv(
        0, d_ar_tap_ring, ar_tap_count, nullptr, ar_tap_pos0,
        df2_is_neutr, df2_spline_tbl, stream);
    dflash.rollback_kv(0, ar_tap_pos0 + ar_tap_count, stream);
    ar_tap_count = 0;
  }

#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
  bool is_nope_kv_mode() const noexcept {
    return is_superluminal_tier() &&
           (kv_mode == GLIMMER_KV_NARMER_NOPE || kv_mode == GLIMMER_KV_NARMER_ORBITAL);
  }

  bool is_narmer_orbital_mode() const noexcept {
    return is_superluminal_tier() && (kv_mode == GLIMMER_KV_NARMER_ORBITAL);
  }

  // Wave 5: Strictly `:8085`-safe teardown of ALL `:8086`-ONLY Wave 5 KV objects!
  void teardown_wave5_kv_modes() {
    if (stream) (void)cudaStreamSynchronize(stream);
    qsa4m.destroy();
    hyperprefill_qsa_ws.reset_all();
    narmer_orbital.destroy();
    orbital_ring.destroy();
    nvme_pager.destroy();
    for (int32_t s = 0; s < glimmer_engine::kMaxSlots; ++s) {
      nope_slots[s].destroy();
    }
    nope_gist_ws.destroy();
    narmer_prov_bias.destroy();
    full_prov_bias.destroy();
    kivi2_rt.destroy();
    w11_mflash.destroy();
    w11_lookahead_loaded = false;
    w11_lookahead_path.clear();
    w11_exl3_dir.clear();
    w12_photon.destroy();
    w12_photon_path.clear();
    selkv_rt.destroy();
    selective_kv_active = false;
    graph_selkv_active  = false;
    kv_mode             = GLIMMER_KV_FULL_VMM;
    kv_tier_commit_hash = 0ULL;
    narmer_bounded_global_vmm = false;
    qsa_pol             = glimmer_qsa::GlimmerQsaPolicy::lossless_dense();
    invalidate_graphs();
    graph_kv_mode       = kv_mode;
    graph_qsa4m_active  = false;
  }

  static int32_t resolve_qsa4m_threshold_env() {
    int32_t thresh = glimmer_qsa4m::kSuperluminalQsa4MThresh;  // 65,536 default
    if (const char* ev = std::getenv("STRATA_GLIMMER_QSA_THRESH")) {
      const int v = std::atoi(ev);
      if (v >= 32) return v;
    }
    if (const char* ev = std::getenv("STRATA_GLIMMER_QSA_THRESHOLD")) {
      const int v = std::atoi(ev);
      if (v >= 32) return v;
    }
    return thresh;
  }

  glimmer_qsa4m::Qsa4MConfig make_qsa4m_config() const noexcept {
    if (!is_qsa4m_mode() || kv_tier_commit_hash == 0ULL) {
      return glimmer_qsa4m::Qsa4MConfig::lossless_8085();
    }
    auto c = glimmer_qsa4m::Qsa4MConfig::superluminal_8086(kv_tier_commit_hash, qsa4m_threshold);
    c.max_ctx            = max_ctx;
    c.max_total_sel      = glimmer_engine::GlimmerQsa4MRuntime::kSel32Cap;  // 512 L1 -> <= 1024 blk16
    c.top_l3             = 128;  // 52% L3 @ 1M (245 superblocks); STRATA_QSA4M_TOP_L3=256 opt-in = 100% (~1.7x slower decode)
    c.top_l2             = 128;  // 2x broader L2 funnel -> 1,024 L1 candidates
    c.top_l1             = 440;  // 4 sink + 64 local + 440 QSA <= 512 (orbital takes priority)
    // Zig publishes up to block_budget=128 forced L1 ids sorted ASCENDING by blk_id (not score), so a
    // cap of 60 silently dropped every later live hit. Honor the full C2C ring (4 sink + 64 local +
    // 128 orbital <= 512 still leaves >= 316 QSA slots). Opt-down via STRATA_QSA4M_MAX_FORCED.
    c.max_forced_orbital = glimmer_qsa4m::kMaxOrbitalForced;
    auto parse_env_range = [](const char* name, int32_t min_v, int32_t max_v, int32_t& dst) noexcept {
      if (const char* e = std::getenv(name)) {
        char* end = nullptr;
        const long v = std::strtol(e, &end, 10);
        // Ignore empty / non-numeric / out-of-range values (atoi would silently map garbage -> 0).
        if (end != e && *end == '\0' && v >= min_v && v <= max_v) {
          dst = static_cast<int32_t>(v);
        }
      }
    };
    parse_env_range("STRATA_QSA4M_MAX_FORCED", 0, glimmer_qsa4m::kMaxOrbitalForced, c.max_forced_orbital);
    parse_env_range("STRATA_QSA4M_TOP_L3", 1, glimmer_qsa4m::kMaxTopL3Cap, c.top_l3);
    parse_env_range("STRATA_QSA4M_TOP_L2", 1, glimmer_qsa4m::kMaxTopL2Cap, c.top_l2);
    parse_env_range("STRATA_QSA4M_TOP_L1", 1, glimmer_qsa4m::kMaxTopL1Cap, c.top_l1);
    if (qsa4m_threshold < 4096) {
      c.sink_blks  = std::max<int32_t>(1, std::min<int32_t>(4, qsa4m_threshold / 64));
      c.local_blks = std::max<int32_t>(1, std::min<int32_t>(64, qsa4m_threshold / 64));
    }
    return c;
  }

  bool ensure_nope_slot_ready(int32_t slot_id) {
    if (!is_nope_kv_mode()) return false;
    if (slot_id < 0 || slot_id >= max_slots) return false;
    const auto ng_cfg = glimmer_nope_gist::NoPeGistFrameConfig::make_glimmer15_26h_128d(/*enable_8086=*/true);
    if (nope_gist_ws.d_ws == nullptr) {
      if (!nope_gist_ws.init(ng_cfg)) return false;
    }
    if (!nope_slots[slot_id].frame.ready) {
      if (!nope_slots[slot_id].frame.init(ng_cfg, /*zero_slab=*/true)) return false;
      nope_slots[slot_id].anchor_len      = 0;
      nope_slots[slot_id].window_len      = 0;
      nope_slots[slot_id].ingested_pos    = 0;
      nope_slots[slot_id].window_base_pos = 0;
      nope_slots[slot_id].anchor_sealed   = false;
      nope_slots[slot_id].compactions     = 0;
    }
    return true;
  }

  bool seal_nope_anchor_if_ready(int32_t slot_id, cudaStream_t s) {
    if (!is_narmer_orbital_mode() || !narmer_orbital.ready || !nvme_pager.is_initialized()) {
      return true;
    }
    auto& ns = nope_slots[slot_id];
    const auto& c = ns.frame.cfg;
    if (!ns.anchor_sealed && ns.anchor_len >= c.anchor_cap) {
      if (!narmer_orbital.seal_from_frame(
              slot_id, ns.frame, c.anchor_offset(), c.anchor_cap, 0ULL, nvme_pager, s)) {
        return false;
      }
      ns.anchor_sealed = true;
      if (ns.window_base_pos < static_cast<uint64_t>(c.anchor_cap)) {
        ns.window_base_pos = static_cast<uint64_t>(c.anchor_cap);
      }
    }
    return true;
  }

  bool compact_nope_slot_window_once(int32_t slot_id, cudaStream_t s, bool skip_seal = false) {
    using namespace glimmer_engine;
    if (!is_nope_kv_mode()) return false;
    auto& ns = nope_slots[slot_id];
    if (!ns.frame.ready || nope_gist_ws.d_ws == nullptr) return false;
    const auto& c = ns.frame.cfg;
    const int32_t n_absorb = std::min<int32_t>(c.bridge_cap, ns.window_len);
    if (n_absorb <= 0) return false;

    if (is_narmer_orbital_mode() && !skip_seal) {
      if (!seal_nope_anchor_if_ready(slot_id, s)) return false;
      const int32_t full_absorb = (n_absorb / glimmer_narmer_orbital::kL1Tokens) *
                                  glimmer_narmer_orbital::kL1Tokens;
      if (full_absorb > 0) {
        if (!narmer_orbital.seal_from_frame(
                slot_id, ns.frame, c.window_offset(), full_absorb,
                ns.window_base_pos, nvme_pager, s)) {
          return false;
        }
      }
    }

    const int32_t n_heads = c.num_heads();
    k_glimmer_nope_gist_shift_window_to_bridge<<<static_cast<unsigned>(n_heads), 256u, 0, s>>>(
        ns.frame.d_k_q, ns.frame.d_k_sc, ns.frame.d_v_q, ns.frame.d_v_sc,
        ns.frame.d_mass, ns.frame.d_attn_bias,
        c.frame_cap(), c.bridge_offset(), c.window_offset(),
        ns.window_len, n_absorb);
    if (narmer_prov_bias.enabled && slot_id < narmer_prov_bias.max_slots) {
      uint8_t* ptags = const_cast<uint8_t*>(narmer_prov_frame_tags_ptr(slot_id));
      if (ptags) {
        glimmer_narmer_orbital::k_narmer_prov_shift_window_to_bridge<<<1u, 128u, 0, s>>>(
            ptags, c.frame_cap(), c.bridge_offset(), c.window_offset(), ns.window_len, n_absorb);
      }
    }

    const cudaError_t ce = glimmer_nope_gist::launch_nope_gist_compact_nvfp4(
        ns.frame, nope_gist_ws, n_absorb,
        nullptr, nullptr, nullptr, nullptr, nullptr, s);
    if (ce != cudaSuccess) return false;

    k_glimmer_nope_gist_zero_band<<<static_cast<unsigned>(n_heads), 128u, 0, s>>>(
        ns.frame.d_mass, ns.frame.d_attn_bias, c.frame_cap(), c.bridge_offset(), n_absorb);

    ns.window_len -= n_absorb;
    if (is_narmer_orbital_mode()) {
      ns.window_base_pos += static_cast<uint64_t>(n_absorb);
    }
    ns.compactions += 1;
    nope_gist_compactions_total += 1;
    ns.frame.active_len = ns.active_frame_len();
    return true;
  }

  void sync_nope_slot_from_kv(int32_t slot_id, int32_t target_end_pos, cudaStream_t s) {
    using namespace glimmer_engine;
    if (!is_nope_kv_mode()) return;
    if (slot_id < 0 || slot_id >= max_slots || target_end_pos <= 0) return;
    if (!ensure_nope_slot_ready(slot_id)) return;

    auto& ns = nope_slots[slot_id];
    const auto& c = ns.frame.cfg;
    if (ns.ingested_pos > target_end_pos) {
      if (is_narmer_orbital_mode() && narmer_orbital.ready) {
        narmer_orbital.evict_slot(slot_id, nvme_pager);
      }
      ns.reset_slot(s);
    }
    const uint8_t* g_slot_base = kv.global_base_bytes() +
                                 static_cast<size_t>(slot_id) * kv.global_slot_stride_bytes();
    const bool is_nvfp4 = (kv.cfg.global_mode == glimmer_attn::GlobalKVMode::NVFP4_UNIT);

    auto launch_ingest = [&](int32_t src_pos0, int32_t dst_slot0, int32_t cnt) {
      const dim3 g(static_cast<unsigned>(cnt), 2u, static_cast<unsigned>(kNumGlobLayers));
      if (is_nvfp4) {
        k_glimmer_nope_gist_ingest_from_kv<true><<<g, 128u, 0, s>>>(
            g_slot_base, kv.global_layer_bytes,
            ns.frame.d_k_q, ns.frame.d_k_sc, ns.frame.d_v_q, ns.frame.d_v_sc,
            ns.frame.d_mass, ns.frame.d_attn_bias,
            c.frame_cap(), src_pos0, dst_slot0, cnt, 0);
      } else {
        k_glimmer_nope_gist_ingest_from_kv<false><<<g, 128u, 0, s>>>(
            g_slot_base, kv.global_layer_bytes,
            ns.frame.d_k_q, ns.frame.d_k_sc, ns.frame.d_v_q, ns.frame.d_v_sc,
            ns.frame.d_mass, ns.frame.d_attn_bias,
            c.frame_cap(), src_pos0, dst_slot0, cnt, 0);
      }
    };

    int32_t cur = ns.ingested_pos;
    if (is_nope_kv_mode() && narmer_bounded_global_vmm) {
      // Under bounded Global NoPE VMM, page 0 only holds the most recent <= prefill_chunk_cap
      // tokens (at src_pos0 = 0); never read historical unmapped [0..target_end_pos) VAs!
      const int32_t delta = target_end_pos - cur;
      if (delta > 0 && delta <= std::max<int32_t>(16, prefill_chunk_cap)) {
        int32_t off = 0;
        while (off < delta) {
          if (ns.anchor_len < c.anchor_cap) {
            const int32_t take = std::min<int32_t>(c.anchor_cap - ns.anchor_len, delta - off);
            launch_ingest(off, c.anchor_offset() + ns.anchor_len, take);
            ns.anchor_len += take;
            off += take;
            if (ns.anchor_len == c.anchor_cap) {
              (void)seal_nope_anchor_if_ready(slot_id, s);
            }
          } else if (ns.window_len < c.window_cap) {
            const int32_t take = std::min<int32_t>(c.window_cap - ns.window_len, delta - off);
            launch_ingest(off, c.window_offset() + ns.window_len, take);
            ns.window_len += take;
            off += take;
          } else {
            if (!compact_nope_slot_window_once(slot_id, s)) break;
          }
        }
        cur += off;
      }
    } else {
      while (cur < target_end_pos) {
        if (ns.anchor_len < c.anchor_cap) {
          const int32_t take = std::min<int32_t>(c.anchor_cap - ns.anchor_len, target_end_pos - cur);
          launch_ingest(cur, c.anchor_offset() + ns.anchor_len, take);
          ns.anchor_len += take;
          cur += take;
          if (is_narmer_orbital_mode() && ns.anchor_len == c.anchor_cap) {
            (void)seal_nope_anchor_if_ready(slot_id, s);
          }
        } else if (ns.window_len < c.window_cap) {
          const int32_t take = std::min<int32_t>(c.window_cap - ns.window_len, target_end_pos - cur);
          launch_ingest(cur, c.window_offset() + ns.window_len, take);
          ns.window_len += take;
          cur += take;
        } else {
          if (!compact_nope_slot_window_once(slot_id, s)) break;
        }
      }
    }
    ns.ingested_pos = cur;
    ns.frame.active_len = ns.active_frame_len();
    if (is_nope_kv_mode() && narmer_bounded_global_vmm &&
        ns.anchor_len >= c.anchor_cap &&
        ns.window_len + kMaxSpecBlock > c.window_cap) {
      (void)compact_nope_slot_window_once(slot_id, s);
    }
    if (is_narmer_orbital_mode() && narmer_orbital.ready && orbital_ring.h_ring != nullptr) {
      (void)narmer_orbital.refresh_recalled_from_ring(
          slot_id, ns.frame, orbital_ring.h_ring, orbital_ring.n_slots,
          kv_tier_commit_hash, nvme_pager, s);
      if (narmer_prov_bias.enabled && ns.frame.cfg.recalled_cap > 0) {
        uint8_t* ptags = const_cast<uint8_t*>(narmer_prov_frame_tags_ptr(slot_id));
        if (ptags) {
          glimmer_narmer_orbital::k_narmer_prov_fill_band<<<static_cast<unsigned>((ns.frame.cfg.recalled_cap + 127) / 128), 128u, 0, s>>>(
              ptags, ns.frame.cfg.frame_cap(), ns.frame.cfg.recalled_offset(), ns.frame.cfg.recalled_cap,
              static_cast<uint8_t>(glimmer_prov::PROV_RECALLED_STALE_KV));
        }
      }
    }
  }

  int32_t init_full_prov_bias_for_mode(uint64_t tier_commit_hash) {
    const bool prov_is_lossless = (!is_superluminal_tier()) || (tier_commit_hash == 0ULL) || is_tp();
    const int32_t prc = full_prov_bias.init_from_env(
        GLIMMER_NUM_LAYERS, GLIMMER_NUM_HEADS, max_slots, max_ctx,
        /*is_lossless_8085=*/prov_is_lossless);
    if (prc != glimmer_prov::PROV_OK) {
      full_prov_bias.destroy();
      return prc;
    }
    if (full_prov_bias.enabled) {
      for (int32_t s = 0; s < max_slots; ++s) {
        (void)full_prov_bias.reset_slot(s, stream);
      }
      invalidate_graphs();
    }
    return GLIMMER_OK;
  }

  void dispatch_qsa4m_sparse_attn_layer(
      int32_t              il,
      int32_t              slot_id,
      const int32_t*       d_pos0,
      int32_t              pos0_host,
      int32_t              M,
      const uint64_t*      d_tree_mask,
      int32_t              eff_splits,
      __half*              pre_f16,
      bool&                out_wrote_pre_f16,
      cudaStream_t         s,
      const float*         d_prov_layer_bias = nullptr,
      const uint8_t*       d_kv_prov = nullptr,
      int32_t              prov_n_tags = 0,
      int32_t              prov_max_ctx = 0) {
    using namespace glimmer_engine;
    const __nv_bfloat16* gate_ptr = d_qkvg + (kQDim + 2 * kKvDim);
    const void* kv_ptr = static_cast<const void*>(kv.global_nvfp4_ptr(slot_id, il));
    // Wave 11 (:8086 Superluminal ONLY): drain completed async 4 KiB NVMe CQ entries and
    // advance the +2 epoch reclamation clock after the final Global NoPE layer (il == 51).
    const bool use_w11_mflash =
        is_superluminal_tier() && !is_tp() && w11_mflash.mflash_active &&
        ((wave8_flags & GLIMMER_W11_FLAG_SUPER_MFLASHKV_4K) != 0ULL);
    if (use_w11_mflash && M == 1 && d_tree_mask == nullptr) {
      (void)w11_mflash.launch_complete_io_batch(64, s);
    }
    if (M == 1 && d_tree_mask == nullptr) {
      const int32_t ns = glimmer_qsa::choose_qsa_n_splits(1, 1, qsa_ws.max_M_splitk, eff_splits);
      glimmer_attn::launch_kernel_pdl(
          glimmer_qsa::k_glimmer_global_attn_qsa_nvfp4_m1,
          dim3(static_cast<unsigned>(ns), glimmer_qsa::kHkv, 1u), dim3(128u), 0, s,
          d_q_rot, kv_ptr, size_t(0),
          static_cast<const int32_t*>(nullptr), d_pos0, pos0_host,
          qsa_ws.d_sel_blks, qsa_ws.d_n_sel,
          qsa_ws.d_part_m, qsa_ws.d_part_l, qsa_ws.d_part_o, 1, ns, cfg.attn_scale,
          d_prov_layer_bias, d_kv_prov, prov_n_tags, prov_max_ctx);
      glimmer_attn::launch_kernel_pdl(
          glimmer_attn::k_glimmer_attn_reduce_gate,
          dim3(1u, glimmer_qsa::kHq), dim3(glimmer_qsa::kHd), 0, s,
          qsa_ws.d_part_m, qsa_ws.d_part_l, qsa_ws.d_part_o, gate_ptr, kQkvGateDim, d_attn_out,
          1, ns,
          static_cast<const glimmer_attn::BF16TokenKV*>(nullptr),
          static_cast<glimmer_attn::BF16Block16KV*>(nullptr),
          d_pos0, pos0_host, pre_f16);
      out_wrote_pre_f16 = (pre_f16 != nullptr);
      if (use_w11_mflash && il == (glimmer_mflash::kNumLayers - 1)) {
        w11_mflash.advance_gpu_epoch(1ULL);
      }
    } else if (M >= 8) {
      const int32_t q_tiles = (M + 7) >> 3;
      const int32_t ns = glimmer_qsa::choose_qsa_n_splits(q_tiles, M, qsa_ws.max_M_splitk, eff_splits);
      if (ns > 1) {
        glimmer_attn::launch_kernel_pdl(
            glimmer_qsa::k_glimmer_global_attn_qsa_nvfp4<true, 8>,
            dim3(static_cast<unsigned>(ns), glimmer_qsa::kHkv, static_cast<unsigned>(q_tiles)), dim3(256u), 0, s,
            d_q_rot, gate_ptr, kQkvGateDim, d_attn_out,
            kv_ptr, size_t(0),
            static_cast<const glimmer_qsa::GlimmerQsaSeqDesc*>(nullptr), 1,
            d_pos0, pos0_host, 0, M, static_cast<const uint16_t*>(nullptr), d_tree_mask,
            qsa_ws.d_sel_blks, qsa_ws.d_n_sel,
            qsa_ws.d_part_m, qsa_ws.d_part_l, qsa_ws.d_part_o, ns, cfg.attn_scale,
            d_prov_layer_bias, d_kv_prov, prov_n_tags, prov_max_ctx);
        glimmer_attn::launch_kernel_pdl(
            glimmer_attn::k_glimmer_attn_reduce_gate,
            dim3(static_cast<unsigned>(M), glimmer_qsa::kHq), dim3(glimmer_qsa::kHd), 0, s,
            qsa_ws.d_part_m, qsa_ws.d_part_l, qsa_ws.d_part_o, gate_ptr, kQkvGateDim, d_attn_out,
            M, ns,
            static_cast<const glimmer_attn::BF16TokenKV*>(nullptr),
            static_cast<glimmer_attn::BF16Block16KV*>(nullptr),
            d_pos0, pos0_host, static_cast<__half*>(nullptr));
      } else {
        glimmer_attn::launch_kernel_pdl(
            glimmer_qsa::k_glimmer_global_attn_qsa_nvfp4<false, 8>,
            dim3(static_cast<unsigned>(q_tiles), glimmer_qsa::kHkv, 1u), dim3(256u), 0, s,
            d_q_rot, gate_ptr, kQkvGateDim, d_attn_out,
            kv_ptr, size_t(0),
            static_cast<const glimmer_qsa::GlimmerQsaSeqDesc*>(nullptr), 1,
            d_pos0, pos0_host, 0, M, static_cast<const uint16_t*>(nullptr), d_tree_mask,
            qsa_ws.d_sel_blks, qsa_ws.d_n_sel,
            static_cast<float*>(nullptr), static_cast<float*>(nullptr), static_cast<float*>(nullptr),
            1, cfg.attn_scale,
            d_prov_layer_bias, d_kv_prov, prov_n_tags, prov_max_ctx);
      }
    } else {
      const int32_t q_tiles = (M + 3) >> 2;
      const int32_t ns = glimmer_qsa::choose_qsa_n_splits(q_tiles, M, qsa_ws.max_M_splitk, eff_splits);
      if (ns > 1) {
        glimmer_attn::launch_kernel_pdl(
            glimmer_qsa::k_glimmer_global_attn_qsa_nvfp4<true, 4>,
            dim3(static_cast<unsigned>(ns), glimmer_qsa::kHkv, static_cast<unsigned>(q_tiles)), dim3(128u), 0, s,
            d_q_rot, gate_ptr, kQkvGateDim, d_attn_out,
            kv_ptr, size_t(0),
            static_cast<const glimmer_qsa::GlimmerQsaSeqDesc*>(nullptr), 1,
            d_pos0, pos0_host, 0, M, static_cast<const uint16_t*>(nullptr), d_tree_mask,
            qsa_ws.d_sel_blks, qsa_ws.d_n_sel,
            qsa_ws.d_part_m, qsa_ws.d_part_l, qsa_ws.d_part_o, ns, cfg.attn_scale,
            d_prov_layer_bias, d_kv_prov, prov_n_tags, prov_max_ctx);
        glimmer_attn::launch_kernel_pdl(
            glimmer_attn::k_glimmer_attn_reduce_gate,
            dim3(static_cast<unsigned>(M), glimmer_qsa::kHq), dim3(glimmer_qsa::kHd), 0, s,
            qsa_ws.d_part_m, qsa_ws.d_part_l, qsa_ws.d_part_o, gate_ptr, kQkvGateDim, d_attn_out,
            M, ns,
            static_cast<const glimmer_attn::BF16TokenKV*>(nullptr),
            static_cast<glimmer_attn::BF16Block16KV*>(nullptr),
            d_pos0, pos0_host, static_cast<__half*>(nullptr));
      } else {
        glimmer_attn::launch_kernel_pdl(
            glimmer_qsa::k_glimmer_global_attn_qsa_nvfp4<false, 4>,
            dim3(static_cast<unsigned>(q_tiles), glimmer_qsa::kHkv, 1u), dim3(128u), 0, s,
            d_q_rot, gate_ptr, kQkvGateDim, d_attn_out,
            kv_ptr, size_t(0),
            static_cast<const glimmer_qsa::GlimmerQsaSeqDesc*>(nullptr), 1,
            d_pos0, pos0_host, 0, M, static_cast<const uint16_t*>(nullptr), d_tree_mask,
            qsa_ws.d_sel_blks, qsa_ws.d_n_sel,
            static_cast<float*>(nullptr), static_cast<float*>(nullptr), static_cast<float*>(nullptr),
            1, cfg.attn_scale,
            d_prov_layer_bias, d_kv_prov, prov_n_tags, prov_max_ctx);
      }
    }
  }
#else
  bool is_nope_kv_mode() const noexcept { return false; }
  bool is_narmer_orbital_mode() const noexcept { return false; }

  void teardown_wave5_kv_modes() {
    if (stream) (void)cudaStreamSynchronize(stream);
    kv_mode             = GLIMMER_KV_FULL_VMM;
    kv_tier_commit_hash = 0ULL;
    invalidate_graphs();
    graph_kv_mode       = kv_mode;
    graph_qsa4m_active  = false;
  }
#endif  // STRATA_ENABLE_SUPERLUMINAL_ENABLED


  // ===========================================================================
  // Wave 8 Integrated Lifecycle, Lossless Firewall & Hot-Path Helpers
  // ===========================================================================

  void init_wave8_core(int32_t dev_id, bool is_tp_mode) {
    using namespace glimmer_engine;
    wave8_flags       = resolve_default_wave8_flags();
    graph_wave8_flags = wave8_flags;
    wave8_active_k_star_slot0 = hyperdrive_max_k;
    for (int32_t s = 0; s < kMaxSlots; ++s) {
      slot_effort_level[s]    = GLIMMER_EFFORT_MEDIUM;
      slot_draft_k_hint[s]    = 0;
      slot_top_logprobs_k[s]     = 0;
      slot_pen_hist_synced[s]    = false;
      slot_pen_hist_saturated[s] = 0u;
      h_pen_cfgs[s] = glimmer_penalties::make_neutral_penalty_config(
          s * kWave8HistCapPerSlot, s * glimmer_penalties::kMaxLogitBias, kWave8HistCapPerSlot);
    }

    // Hardware-aware Chunked Batch B=64 budget (0B VRAM) across DGX Spark GB10 and RTX 5090
    const auto& dev_p  = glimmer_hw::glimmer_device_profile(dev_id);
    const int32_t sms  = dev_p.num_sms;
    const int32_t tp_w = (is_tp_mode && tp) ? tp->tp_size : 1;
    const auto hw_prof = glimmer_chunked::detect_hybrid_hardware_profile(dev_p.sm_arch_tag, sms, tp_w);
    wave8_chunked_budget = glimmer_chunked::make_hardware_budget(hw_prof);

    // Wave 9/10: Hardware-adaptive OmniTrie-64 Controller (GB10 sm_121a / RTX 5090 sm_120a, TP=1/2/4)
    glimmer_wave9::Wave9ColdProseConfig w9_cfg{};
    w9_cfg.tp_world_size = tp_w;
    w9_cfg.tp_nvlink_p2p = (is_tp_mode && tp) ? tp->comm.p2p_mesh_full : false;
    wave9_ctrl.init(w9_cfg, sms, dev_p.sm_arch_tag);
    if (is_tp_mode && tp) {
      tp->wave8_flags = wave8_flags;
    }

    // Initialize default architectural roofline profile (0 ms, no blocking micro-probe unless opted in)
    wave8_roofline = glimmer_streamk::GlimmerRooflineProfile{};
    wave8_roofline.device_id           = dev_id;
    wave8_roofline.sm_count            = sms;
    wave8_roofline.sm_arch_tag         = dev_p.sm_arch_tag;
    wave8_roofline.optimal_splitk_o    = 8;
    wave8_roofline.optimal_splitk_qkv  = 8;
    wave8_roofline.optimal_splitk_down = 12;
    wave8_roofline.optimal_m_ridge     = (dev_p.sm_arch_tag == 103 || dev_p.sm_arch_tag == 100 || dev_p.sm_arch_tag == 90)
                                             ? 64
                                             : ((sms > 64) ? 32 : 16);

    if (!is_tp_mode) {
      // Stream-K partial ring sized for M<=64 across W_down (12x1664 -> 19.5 MiB), W_qkvg (17 MiB), W_o (13 MiB)
      constexpr size_t kSkMaxFloats = 64ULL * 104ULL * 12ULL * 64ULL;  // 5,111,808 floats = 19.5 MiB
      if (glimmer_streamk::alloc_streamk_workspace(kSkMaxFloats, &wave8_streamk_ws) == cudaSuccess) {
        scratch_vram_bytes += wave8_streamk_ws.bytes();
      }
      wave8_l2_policy.init(dev_id);
      if (d_h != nullptr) {
        wave8_l2_policy.register_region(
            glimmer_streamk::L2HotRegionKind::ACTIVATIONS, d_h,
            static_cast<size_t>(64) * kHidden * sizeof(__nv_bfloat16));
      }
      if (wave8_streamk_ws.d_partials != nullptr) {
        wave8_l2_policy.register_region(
            glimmer_streamk::L2HotRegionKind::SPLITK_PARTIAL_RING,
            wave8_streamk_ws.d_partials, wave8_streamk_ws.bytes());
      }
      wave8_l2_policy.recompute_admissions();

      // PDL Attention workspace for M <= 32 (~36 MiB; Stage 1/2/3/4 zero-spill!)
      if (wave8_pdl_ws.init(32, stream)) {
        scratch_vram_bytes += 36ULL << 20;
      }
      const size_t w8_ss_bytes =
          static_cast<size_t>(kMaxBatchSpecTokens) * glimmer_pdl_attn::kNormChunksHidden * sizeof(float);
      if (cudaMalloc(&d_wave8_oproj_sumsq, w8_ss_bytes) == cudaSuccess) {
        scratch_vram_bytes += w8_ss_bytes;
      }
      const size_t w8_ks2_arr_bytes =
          static_cast<size_t>(glimmer_tma::detail::kMaxGuFusedKs2Tiles) * sizeof(uint32_t);
      if (cudaMalloc(&d_wave8_gu_ks2_arr, w8_ks2_arr_bytes) == cudaSuccess) {
        if (cudaMemsetAsync(d_wave8_gu_ks2_arr, 0, w8_ks2_arr_bytes, stream) == cudaSuccess) {
          scratch_vram_bytes += w8_ks2_arr_bytes;
        } else {
          cudaFree(d_wave8_gu_ks2_arr);
          d_wave8_gu_ks2_arr = nullptr;
        }
      }

      if (const char* ev_cal = std::getenv("STRATA_GLIMMER_ROOFLINE_CALIB")) {
        if (std::strcmp(ev_cal, "1") == 0) {
          (void)glimmer_streamk::calibrate_roofline_profile(&wave8_roofline, dev_id, stream);
        }
      }

      prewarm_wave8_optin_smem();
    }
  }

  void teardown_wave8_superluminal() {
    if (stream) (void)cudaStreamSynchronize(stream);
    wave8_flags &= ~GLIMMER_W8_SUPERLUMINAL_MASK;
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
    auto cf = [](auto*& ptr) { if (ptr) { cudaFree(ptr); ptr = nullptr; } };
    wave8_tg_ctx.destroy();
    cf(d_wave8_tg_out_toks);
    cf(d_wave8_tg_triggers);
    wave8_tg_ready = false;
    wave8_tg_cfg = glimmer_thought_gate::make_default_config(GLIMMER_HYPERDRIVE_SAFE, 0);

    cf(d_wave8_tq_cert); cf(d_wave8_tq_q_f32); cf(d_wave8_tq_k_f32);
    cf(d_wave8_tq_blk_mu); cf(d_wave8_tq_blk_rad); cf(d_wave8_tq_blk_ub);
    cf(d_wave8_tq_log_z); cf(d_wave8_tq_sel_bm); cf(d_wave8_tq_sel_blks);
    wave8_tq_cfg   = glimmer_tq::TurboQuantConfig::lossless_8085();
    wave8_tq_ready = false;

    wave8_lex_idx.free_device();
    cf(d_wave8_lex_keys); cf(d_wave8_lex_blks);
    cf(d_wave8_lex_out_blks); cf(d_wave8_lex_out_cnt);
    wave8_lex_cfg   = glimmer_lexhash::LexHashConfig::lossless_8085();
    wave8_lex_ready = false;

    w11_mflash.destroy();
    w11_lookahead_loaded = false;
    w11_tq2_cert_eps     = 0.05f;
    w11_lookahead_path.clear();
    w11_exl3_dir.clear();
    w12_photon.destroy();
    w12_photon_path.clear();
#endif  // STRATA_ENABLE_SUPERLUMINAL_ENABLED
  }

  void destroy_wave8_all() {
    teardown_wave8_superluminal();
    auto cf = [](auto*& ptr) { if (ptr) { cudaFree(ptr); ptr = nullptr; } };
    glimmer_streamk::free_streamk_workspace(&wave8_streamk_ws);
    wave8_pdl_ws.destroy();
    cf(d_wave8_oproj_sumsq);
    cf(d_wave8_gu_ks2_arr);
    wave8_lm_ws.destroy();
    for (int32_t s = 0; s < glimmer_engine::kMaxSlots; ++s) {
      wave8_pda[s].destroy();
      slot_pen_hist_toks[s].clear();
      slot_pen_hist_cnts[s].clear();
      slot_pen_hist_idx[s].clear();
      slot_logprobs_ring[s].clear();
    }
    cf(d_pen_cfgs); cf(d_pen_hist_tokens); cf(d_pen_hist_counts);
    cf(d_pen_bias_tokens); cf(d_pen_bias_vals); cf(d_pen_row_to_slot);
    wave8_pen_ready = false;
    wave8_logprobs_ws.destroy();
    cf(d_wave8_top_logprobs);
    cf(d_wave8_spec_logprobs);
    cf(d_wave8_spec_logprobs_count);
    wave8_logprobs_ready = false;
    wave8_tree64_ws.destroy();
    wave8_df2_online.destroy();
    wave9_online.destroy();
    wave9_warppda_runner.destroy();
  }

  bool ensure_wave8_superluminal_ready() {
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
    using namespace glimmer_engine;
    if (!is_superluminal_tier() || is_tp()) return false;
    const uint64_t eff_hash = (kv_tier_commit_hash != 0ULL) ? kv_tier_commit_hash : 0x80865752415441ULL;
    bool all_ok = true;

    if ((wave8_flags & GLIMMER_W8_FLAG_SUPER_THOUGHT_GATE) != 0ULL && !wave8_tg_ready) {
      glimmer_thought_gate::ThoughtGateHostLuts luts{};
      const std::string tok_path = model_dir_path + "/tokenizer.json";
      bool built = glimmer_thought_gate::build_luts_from_tokenizer_json(tok_path, luts);
      if (!built) {
        luts.tok_word_inc.assign(glimmer_thought_gate::kThoughtGateVocabSize, 0u);
        luts.tok_term_mask.assign(glimmer_thought_gate::kThoughtGateVocabSize, 0u);
      }
      if (wave8_tg_ctx.init(luts, max_slots, stream) == cudaSuccess &&
          cudaMalloc(&d_wave8_tg_out_toks, static_cast<size_t>(kMaxSlots) * sizeof(int32_t)) == cudaSuccess &&
          cudaMalloc(&d_wave8_tg_triggers, static_cast<size_t>(kMaxSlots) * sizeof(uint32_t)) == cudaSuccess) {
        wave8_tg_cfg = glimmer_thought_gate::make_default_config(hyperdrive_mode, 1);
        wave8_tg_ready = true;
      } else {
        wave8_tg_ctx.destroy();
        if (d_wave8_tg_out_toks) { cudaFree(d_wave8_tg_out_toks); d_wave8_tg_out_toks = nullptr; }
        if (d_wave8_tg_triggers) { cudaFree(d_wave8_tg_triggers); d_wave8_tg_triggers = nullptr; }
        wave8_flags &= ~GLIMMER_W8_FLAG_SUPER_THOUGHT_GATE;
        all_ok = false;
      }
    }

    if ((wave8_flags & GLIMMER_W8_FLAG_SUPER_TURBOQUANT_KV) != 0ULL && !wave8_tq_ready) {
      constexpr int32_t kCertMaxToks = 1024;
      constexpr int32_t kCertMaxBlks = kCertMaxToks / glimmer_tq::kTqCertBlkSize;
      constexpr int32_t kBmWords     = (kCertMaxBlks + 31) / 32;
      wave8_tq_cfg = glimmer_tq::TurboQuantConfig::superluminal_8086(eff_hash, glimmer_tq::kTqMode3Bit, 0.05f);
      wave8_tq_rot = glimmer_tq::make_rotation(0x54513836ULL, 0, 0);
      if (cudaMalloc(&d_wave8_tq_cert, sizeof(glimmer_tq::TurboQuantCertResult)) == cudaSuccess &&
          cudaMalloc(&d_wave8_tq_q_f32, 128 * sizeof(float)) == cudaSuccess &&
          cudaMalloc(&d_wave8_tq_k_f32, static_cast<size_t>(kCertMaxToks) * 128 * sizeof(float)) == cudaSuccess &&
          cudaMalloc(&d_wave8_tq_blk_mu, static_cast<size_t>(kCertMaxBlks) * 128 * sizeof(__half)) == cudaSuccess &&
          cudaMalloc(&d_wave8_tq_blk_rad, static_cast<size_t>(kCertMaxBlks) * sizeof(__nv_bfloat16)) == cudaSuccess &&
          cudaMalloc(&d_wave8_tq_blk_ub, static_cast<size_t>(kCertMaxBlks) * sizeof(float)) == cudaSuccess &&
          cudaMalloc(&d_wave8_tq_log_z, sizeof(float)) == cudaSuccess &&
          cudaMalloc(&d_wave8_tq_sel_bm, static_cast<size_t>(kBmWords) * sizeof(uint32_t)) == cudaSuccess &&
          cudaMalloc(&d_wave8_tq_sel_blks, static_cast<size_t>(kCertMaxBlks) * sizeof(int32_t)) == cudaSuccess) {
        wave8_tq_ready = true;
      } else {
        auto cf = [](auto*& ptr) { if (ptr) { cudaFree(ptr); ptr = nullptr; } };
        cf(d_wave8_tq_cert); cf(d_wave8_tq_q_f32); cf(d_wave8_tq_k_f32);
        cf(d_wave8_tq_blk_mu); cf(d_wave8_tq_blk_rad); cf(d_wave8_tq_blk_ub);
        cf(d_wave8_tq_log_z); cf(d_wave8_tq_sel_bm); cf(d_wave8_tq_sel_blks);
        wave8_flags &= ~GLIMMER_W8_FLAG_SUPER_TURBOQUANT_KV;
        all_ok = false;
      }
    }

    if ((wave8_flags & GLIMMER_W8_FLAG_SUPER_LEXHASH_QSA) != 0ULL && !wave8_lex_ready) {
      wave8_lex_cfg = glimmer_lexhash::LexHashConfig::superluminal_8086(eff_hash);
      wave8_lex_idx.reset_delta_host();
      if (wave8_lex_idx.upload_to_device(stream) == glimmer_lexhash::LEXHASH_OK &&
          cudaMalloc(&d_wave8_lex_keys, 64 * sizeof(uint64_t)) == cudaSuccess &&
          cudaMalloc(&d_wave8_lex_blks, 64 * sizeof(uint32_t)) == cudaSuccess &&
          cudaMalloc(&d_wave8_lex_out_blks, glimmer_lexhash::kLexMaxOutBlocks * sizeof(uint32_t)) == cudaSuccess &&
          cudaMalloc(&d_wave8_lex_out_cnt, sizeof(uint32_t)) == cudaSuccess) {
        wave8_lex_ready = true;
      } else {
        wave8_lex_idx.free_device();
        auto cf = [](auto*& ptr) { if (ptr) { cudaFree(ptr); ptr = nullptr; } };
        cf(d_wave8_lex_keys); cf(d_wave8_lex_blks);
        cf(d_wave8_lex_out_blks); cf(d_wave8_lex_out_cnt);
        wave8_flags &= ~GLIMMER_W8_FLAG_SUPER_LEXHASH_QSA;
        all_ok = false;
      }
    }
    return all_ok;
#else
    wave8_flags &= ~GLIMMER_W8_SUPERLUMINAL_MASK;
    return false;
#endif  // STRATA_ENABLE_SUPERLUMINAL_ENABLED
  }

  // Shared Wave 8 per-slot state reset (used by glimmer_slot_reset AND glimmer_wave8_mmap_brain_load!)
  void reset_wave8_slot_state(int32_t slot_id) {
    if (slot_id < 0 || slot_id >= max_slots) return;
    slot_effort_level[slot_id] = GLIMMER_EFFORT_MEDIUM;
    slot_draft_k_hint[slot_id] = 0;
    wave9_ctrl.reset_slot(slot_id, GLIMMER_EFFORT_MEDIUM);
    if (slot_id == 0) {
      // Clear per-request shared-hint Burst-1 unlock latch so subsequent hintless
      // cold-prose / effort=none requests do not inherit stale Burst-1 unlock!
      sam_shared_seeded = false;
      wave8_active_k_star_slot0 = hyperdrive_max_k;
      if (wave9_online.ready) {
        (void)wave9_online.reset_session(0x5B51BEEF2026ULL, stream);
      }
    }
    wave8_pda[slot_id].active   = false;
    wave8_pda[slot_id].desynced = false;
    wave8_pda[slot_id].h_cursor = glimmer_warp_pda::WarpPdaCursor{};
    {
      slot_async_gram_active[slot_id] = false;
      slot_async_gram_gen[slot_id]    = 0ULL;
      if (gm_rt.initialized) {
        (void)gm_rt.set_slot_state(slot_id, 0ULL, false, stream);
        (void)gm_rt.clear_slot_carryover(slot_id, stream);
      }
    }
    slot_pen_hist_toks[slot_id].clear();
    slot_pen_hist_cnts[slot_id].clear();
    slot_pen_hist_idx[slot_id].clear();
    slot_pen_hist_synced[slot_id]    = false;
    slot_pen_hist_saturated[slot_id] = 0u;
    h_pen_cfgs[slot_id] = glimmer_penalties::make_neutral_penalty_config(
        slot_id * kWave8HistCapPerSlot,
        slot_id * glimmer_penalties::kMaxLogitBias,
        kWave8HistCapPerSlot);
    if (wave8_pen_ready) {
      cudaMemcpyAsync(d_pen_cfgs + slot_id, &h_pen_cfgs[slot_id],
                      sizeof(glimmer_penalties::GlimmerSlotPenaltyConfig),
                      cudaMemcpyHostToDevice, stream);
    }
    slot_top_logprobs_k[slot_id] = 0;
    slot_logprobs_ring[slot_id].clear();
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
    if (wave8_tg_ready) {
      (void)wave8_tg_ctx.reset_slot(slot_id, false, stream);
    }
    // P1-8: Clear :8086 LexHash delta table on slot reset so stale slot blocks never leak across resets
    if (wave8_lex_ready && wave8_lex_idx.d_delta_slots != nullptr) {
      wave8_lex_idx.reset_delta_host();
      cudaMemcpyAsync(wave8_lex_idx.d_delta_slots, wave8_lex_idx.h_delta_slots.data(),
                      glimmer_lexhash::kLexDeltaBytes, cudaMemcpyHostToDevice, stream);
    }
#endif  // STRATA_ENABLE_SUPERLUMINAL_ENABLED
  }

  bool ensure_wave8_penalties_alloc() {
    using namespace glimmer_engine;
    if (wave8_pen_ready) return true;
    const size_t hist_tot = static_cast<size_t>(kMaxSlots) * kWave8HistCapPerSlot;
    const size_t bias_tot = static_cast<size_t>(kMaxSlots) * glimmer_penalties::kMaxLogitBias;
    if (cudaMalloc(&d_pen_cfgs, static_cast<size_t>(kMaxSlots) * sizeof(glimmer_penalties::GlimmerSlotPenaltyConfig)) != cudaSuccess ||
        cudaMalloc(&d_pen_hist_tokens, hist_tot * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_pen_hist_counts, hist_tot * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_pen_bias_tokens, bias_tot * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_pen_bias_vals, bias_tot * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_pen_row_to_slot, static_cast<size_t>(kMaxBatchSpecTokens) * sizeof(int32_t)) != cudaSuccess) {
      auto cf = [](auto*& ptr) { if (ptr) { cudaFree(ptr); ptr = nullptr; } };
      cf(d_pen_cfgs); cf(d_pen_hist_tokens); cf(d_pen_hist_counts);
      cf(d_pen_bias_tokens); cf(d_pen_bias_vals); cf(d_pen_row_to_slot);
      return false;
    }
    cudaMemcpyAsync(d_pen_cfgs, h_pen_cfgs,
                    static_cast<size_t>(kMaxSlots) * sizeof(glimmer_penalties::GlimmerSlotPenaltyConfig),
                    cudaMemcpyHostToDevice, stream);
    wave8_pen_ready = true;
    return true;
  }

  bool ensure_wave8_logprobs_alloc() {
    if (wave8_logprobs_ready) return true;
    if (!wave8_logprobs_ws.init(32, 64, stream) ||
        cudaMalloc(&d_wave8_top_logprobs, 32 * sizeof(glimmer_penalties::GlimmerTopLogprobsResult)) != cudaSuccess ||
        cudaMalloc(&d_wave8_spec_logprobs, static_cast<size_t>(kWave8SpecLogprobsCap) * sizeof(glimmer_penalties::GlimmerTopLogprobsResult)) != cudaSuccess ||
        cudaMalloc(&d_wave8_spec_logprobs_count, sizeof(int32_t)) != cudaSuccess) {
      wave8_logprobs_ws.destroy();
      if (d_wave8_top_logprobs) { cudaFree(d_wave8_top_logprobs); d_wave8_top_logprobs = nullptr; }
      if (d_wave8_spec_logprobs) { cudaFree(d_wave8_spec_logprobs); d_wave8_spec_logprobs = nullptr; }
      if (d_wave8_spec_logprobs_count) { cudaFree(d_wave8_spec_logprobs_count); d_wave8_spec_logprobs_count = nullptr; }
      return false;
    }
    wave8_logprobs_ready = true;
    return true;
  }

  bool slot_needs_wave8_penalties(int32_t sid) const noexcept {
    if ((wave8_flags & GLIMMER_W8_FLAG_GPU_PENALTIES) == 0ULL) return false;
    if (!wave8_pen_ready || sid < 0 || sid >= max_slots) return false;
    return !glimmer_penalties::is_slot_penalty_neutral(h_pen_cfgs[sid]);
  }

  bool slot_needs_wave8_logprobs(int32_t sid) const noexcept {
    if ((wave8_flags & GLIMMER_W8_FLAG_GPU_PENALTIES) == 0ULL) return false;
    if (!wave8_logprobs_ready || sid < 0 || sid >= max_slots) return false;
    return slot_top_logprobs_k[sid] > 0;
  }

  bool slot_needs_wave8_warp_pda(int32_t sid) const noexcept {
    if ((wave8_flags & GLIMMER_W8_FLAG_WARP_PDA_SPLICE) == 0ULL) return false;
    if (sid < 0 || sid >= max_slots) return false;
    return wave8_pda[sid].active && !wave8_pda[sid].desynced && wave8_pda[sid].gpu_alloc;
  }

  inline bool slot_needs_async_grammar(int32_t sid) const noexcept {
    if (!gm_rt.initialized || sid < 0 || sid >= max_slots) return false;
    return slot_async_gram_active[sid];
  }

  inline int32_t count_async_grammar_slots() const noexcept {
    int32_t cnt = 0;
    for (int32_t s = 0; s < max_slots && s < glimmer_engine::kMaxSlots; ++s) {
      if (slot_async_gram_active[s]) ++cnt;
    }
    return cnt;
  }

  bool ensure_gm_ready() {
    if (gm_rt.initialized) return true;
    const int32_t vocab = (cfg.vocab_size > 0) ? cfg.vocab_size : glimmer_engine::kVocab;
    const int32_t max_packed = glimmer_engine::kMaxBatchSpecTokens;
    const int32_t max_compact = runtime_cfg.grammar_max_compact_rows;
    const int32_t n_slots = std::max<int32_t>(1, std::min<int32_t>(max_slots, glimmer_engine::kMaxSlots));
    const uint64_t timeout_ms = static_cast<uint64_t>(
        (runtime_cfg.grammar_timeout_ms > 0) ? runtime_cfg.grammar_timeout_ms : 500);
    if (!gm_rt.init(vocab, n_slots, max_packed, max_compact, timeout_ms)) {
      return false;
    }
    if (cudaMalloc(&d_gm_row_offsets, static_cast<size_t>(neutr_grammar::NEUTR_GM_MAX_LANES) * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_gm_row_counts, static_cast<size_t>(neutr_grammar::NEUTR_GM_MAX_LANES) * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_gm_tree_parent_i8, static_cast<size_t>(neutr_grammar::NEUTR_GM_MAX_PROPOSED_TOKS) * sizeof(int8_t)) != cudaSuccess ||
        cudaHostAlloc(&h_gm_fc_pinned, sizeof(uint32_t), cudaHostAllocDefault) != cudaSuccess) {
      if (d_gm_row_offsets)    { cudaFree(d_gm_row_offsets);    d_gm_row_offsets    = nullptr; }
      if (d_gm_row_counts)     { cudaFree(d_gm_row_counts);     d_gm_row_counts     = nullptr; }
      if (d_gm_tree_parent_i8) { cudaFree(d_gm_tree_parent_i8); d_gm_tree_parent_i8 = nullptr; }
      if (h_gm_fc_pinned)      { cudaFreeHost(h_gm_fc_pinned);  h_gm_fc_pinned      = nullptr; }
      gm_rt.destroy();
      return false;
    }
    *h_gm_fc_pinned = 0u;
    return true;
  }

  bool wave8_pda_is_dead_or_desynced(int32_t sid) const noexcept {
    if ((wave8_flags & GLIMMER_W8_FLAG_WARP_PDA_SPLICE) == 0ULL) return false;
    if (sid < 0 || sid >= max_slots) return false;
    const auto& pda = wave8_pda[sid];
    if (pda.desynced) return true;
    if (!pda.active || !pda.gpu_alloc || !pda.h_table) return false;
    uint32_t vcnt = 0u;
    int32_t  ftok = -1;
    glimmer_engine::wave8_host_eval_pda_state(*pda.h_table, pda.h_cursor, vcnt, ftok);
    return (vcnt == 0u);
  }

  void enqueue_wave8_apply_penalties_single(int32_t sid, float* dst_logits_row, cudaStream_t s) {
    if (!slot_needs_wave8_penalties(sid) || dst_logits_row == nullptr) return;
    (void)glimmer_penalties::launch_apply_penalties_sparse(
        dst_logits_row, &h_pen_cfgs[sid], d_pen_cfgs + sid,
        d_pen_hist_tokens, d_pen_hist_counts, d_pen_bias_tokens, d_pen_bias_vals,
        nullptr, nullptr, nullptr, 1, 1, cfg.vocab_size, s);
    wave8_gpu_penalty_steps += 1;
  }

  bool omnitrie64_arch_enabled() const noexcept {
    static const bool sm8x_allow = []() {
      const char* ev = std::getenv("NEUTR_SM8X_ALLOW_OMNI64");
      return (ev != nullptr && std::strcmp(ev, "1") == 0);
    }();
    static const bool sm86_omni32 = []() {
      const char* ev = std::getenv("NEUTR_SM86_OMNI32");
      if (ev != nullptr && ev[0] != '\0') return (std::atoi(ev) != 0);
      return false;
    }();
    const auto& prof = glimmer_hw::glimmer_device_profile();
    return prof.has_pdl_tma || sm8x_allow || (prof.sm_arch_tag == 86 && sm86_omni32);
  }

  int32_t resolve_adaptive_k_star(
      int32_t sid, int32_t req_k, bool* out_overridden = nullptr,
      bool omnitrie_eligible = false) const noexcept {
    if (out_overridden) *out_overridden = false;
    // Wave 9/10 Hard Invariant (A3C2-P1-1): K=15 lock applies on OmniTrie-64-eligible single-slot calls
    // across TP=1, TP=2, AND TP=4; HYPERDRIVE_OFF, NARMER_NOPE, WarpPDA, and batched calls honor req_k!
    // On sm_86/sm_89 (lacking cc >= 9.0 TMA/PDL), OmniTrie64 is gated off by default unless
    // NEUTR_SM8X_ALLOW_OMNI64=1 is set, routing cleanly to Tree16.
    if (omnitrie_eligible &&
        omnitrie64_arch_enabled() &&
        ((wave8_flags & GLIMMER_W8_FLAG_TREE64_OMNITRIE) != 0ULL) &&
        (hyperdrive_mode != GLIMMER_HYPERDRIVE_OFF) &&
        (kv_mode != GLIMMER_KV_NARMER_NOPE) &&
        (kv_mode != GLIMMER_KV_NARMER_ORBITAL)) {
      return wave9_ctrl.resolve_draft_k(sid, req_k);  // ALWAYS 15!
    }
    const int32_t base_k = std::max<int32_t>(1, std::min<int32_t>(req_k > 0 ? req_k : hyperdrive_max_k, 15));
    if ((wave8_flags & GLIMMER_W8_FLAG_ADAPTIVE_K_STAR) == 0ULL) return base_k;
    if (sid < 0 || sid >= max_slots) return base_k;
    if (slot_draft_k_hint[sid] > 0) {
      const int32_t hint_k = std::max<int32_t>(1, std::min<int32_t>(slot_draft_k_hint[sid], 15));
      const int32_t eff    = std::min<int32_t>(base_k, hint_k);
      if (out_overridden && eff != base_k) *out_overridden = true;
      return eff;
    }
    return base_k;
  }

  void wave8_sync_penalty_slot_to_gpu(int32_t sid) {
    if (!wave8_pen_ready || sid < 0 || sid >= max_slots) return;
    const int32_t n_u = static_cast<int32_t>(slot_pen_hist_toks[sid].size());
    h_pen_cfgs[sid].n_hist_unique = n_u;
    if (n_u > 0) {
      const size_t off = static_cast<size_t>(h_pen_cfgs[sid].hist_offset);
      cudaMemcpyAsync(d_pen_hist_tokens + off, slot_pen_hist_toks[sid].data(),
                      static_cast<size_t>(n_u) * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
      cudaMemcpyAsync(d_pen_hist_counts + off, slot_pen_hist_cnts[sid].data(),
                      static_cast<size_t>(n_u) * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    }
    cudaMemcpyAsync(d_pen_cfgs + sid, &h_pen_cfgs[sid],
                    sizeof(glimmer_penalties::GlimmerSlotPenaltyConfig), cudaMemcpyHostToDevice, stream);
    slot_pen_hist_synced[sid] = true;
  }

  void wave8_rebuild_penalty_history(int32_t sid) {
    if (sid < 0 || sid >= max_slots) return;
    slot_pen_hist_toks[sid].clear();
    slot_pen_hist_cnts[sid].clear();
    slot_pen_hist_idx[sid].clear();
    for (int32_t tk : slot_tokens[sid]) {
      if (tk < 0 || tk >= cfg.vocab_size) continue;
      auto it = slot_pen_hist_idx[sid].find(tk);
      if (it != slot_pen_hist_idx[sid].end()) {
        slot_pen_hist_cnts[sid][static_cast<size_t>(it->second)] += 1;
      } else if (static_cast<int32_t>(slot_pen_hist_toks[sid].size()) < kWave8HistCapPerSlot) {
        const int32_t idx = static_cast<int32_t>(slot_pen_hist_toks[sid].size());
        slot_pen_hist_idx[sid][tk] = idx;
        slot_pen_hist_toks[sid].push_back(tk);
        slot_pen_hist_cnts[sid].push_back(1);
      } else {
        slot_pen_hist_saturated[sid] += 1u;
        wave8_pen_hist_saturated     += 1ULL;
      }
    }
    wave8_sync_penalty_slot_to_gpu(sid);
  }

  void wave8_update_penalty_history(int32_t sid, const int32_t* toks, int32_t n) {
    if (!slot_needs_wave8_penalties(sid) || !toks || n <= 0) return;
    if (!slot_pen_hist_synced[sid]) {
      wave8_rebuild_penalty_history(sid);
    }
    bool changed = false;
    for (int32_t i = 0; i < n; ++i) {
      const int32_t tk = toks[i];
      if (tk < 0 || tk >= cfg.vocab_size) continue;
      auto it = slot_pen_hist_idx[sid].find(tk);
      if (it != slot_pen_hist_idx[sid].end()) {
        slot_pen_hist_cnts[sid][static_cast<size_t>(it->second)] += 1;
        changed = true;
      } else if (static_cast<int32_t>(slot_pen_hist_toks[sid].size()) < kWave8HistCapPerSlot) {
        const int32_t idx = static_cast<int32_t>(slot_pen_hist_toks[sid].size());
        slot_pen_hist_idx[sid][tk] = idx;
        slot_pen_hist_toks[sid].push_back(tk);
        slot_pen_hist_cnts[sid].push_back(1);
        changed = true;
      } else {
        slot_pen_hist_saturated[sid] += 1u;
        wave8_pen_hist_saturated     += 1ULL;
      }
    }
    if (changed) wave8_sync_penalty_slot_to_gpu(sid);
  }

  void enqueue_wave8_apply_warp_pda_mask(int32_t sid, float* dst_logits_row, cudaStream_t s) {
    using namespace glimmer_engine;
    if (!slot_needs_wave8_warp_pda(sid) || dst_logits_row == nullptr) return;
    auto& pda = wave8_pda[sid];
    glimmer_warp_pda::k_warppda_prune_classes<<<1u, 32u, 0, s>>>(
        pda.d_table, pda.d_cursor, 1, pda.d_prune, pda.d_hier_mask);
    // P1-7: Read device pda.d_cursor consistently (never mix host by-value cursor with device cursor!)
    glimmer_warp_pda::k_warppda_prune_dense_202k_dev<<<25u, 256u, 0, s>>>(
        pda.d_table, pda.d_tok_cls, pda.d_cursor, pda.d_dense_mask, cfg.vocab_size);
    const dim3 gm(static_cast<unsigned>((cfg.vocab_size + 255) / 256));
    k_wave8_apply_pda_mask_f32<<<gm, 256u, 0, s>>>(
        dst_logits_row, pda.d_dense_mask, pda.d_prune, cfg.vocab_size);
    wave8_warp_pda_masked_steps += 1;
  }

  bool wave8_advance_pda_after_emit(int32_t sid, int32_t emitted_tok) {
    if (!slot_needs_wave8_warp_pda(sid)) return true;
    auto& pda = wave8_pda[sid];
    if (!pda.h_table) return false;
    bool was_forced = false;
    const bool ok = glimmer_engine::wave8_host_advance_pda_cursor(
        *pda.h_table, pda.h_tok_cls, pda.h_cursor, emitted_tok, &was_forced);
    if (!ok) {
      // P1-5: Fail closed on grammar cursor desync instead of silently un-constraining!
      pda.desynced = true;
      pda.active   = false;
      std::fprintf(stderr,
                   "[glimmer][wave8] WarpPDA cursor desync on slot %d (state=%u tok=%d); failing closed.\n",
                   sid, static_cast<unsigned>(pda.h_cursor.state), emitted_tok);
      return false;
    }
    if (was_forced) wave8_warp_pda_spliced_tokens += 1;
    cudaMemcpyAsync(pda.d_cursor, &pda.h_cursor, sizeof(glimmer_warp_pda::WarpPdaCursor),
                    cudaMemcpyHostToDevice, stream);
    return true;
  }

  void enqueue_wave8_extract_top_logprobs_single(
      int32_t sid, const float* d_logits_row, const int32_t* d_chosen_tok,
      float inv_temp, cudaStream_t s, GlimmerWave8TopLogprobsResult* h_dst) {
    if (!slot_needs_wave8_logprobs(sid) || !d_logits_row || !d_chosen_tok || !h_dst) return;
    const int32_t top_k = slot_top_logprobs_k[sid];
    (void)glimmer_penalties::launch_extract_top_logprobs<float>(
        d_logits_row, d_chosen_tok, d_wave8_top_logprobs, &wave8_logprobs_ws,
        1, cfg.vocab_size, top_k, inv_temp, 0, s);
    cudaMemcpyAsync(h_dst, d_wave8_top_logprobs, sizeof(GlimmerWave8TopLogprobsResult),
                    cudaMemcpyDeviceToHost, s);
  }

  void wave8_push_top_logprob_host(int32_t sid, const GlimmerWave8TopLogprobsResult& rec) {
    if (sid < 0 || sid >= max_slots) return;
    constexpr size_t kMaxRing = 4096;
    auto& q = slot_logprobs_ring[sid];
    if (q.size() >= kMaxRing) q.pop_front();
    q.push_back(rec);
    wave8_top_logprobs_tokens += 1;
  }

  // 64-bit Philox Exponential-Race + LogHist64 sampling (`strata_glimmer_lm_unified.cuh`)
  bool enqueue_wave8_lm_unified_sample_single(
      const float* d_logits_row, int32_t abs_pos, float temperature, float top_p, float min_p,
      uint64_t req_seed, int32_t* d_out_tok, cudaStream_t s) {
    if ((wave8_flags & GLIMMER_W8_FLAG_LM_UNIFIED) == 0ULL) return false;
    if (temperature <= 1.0e-5f) return false;
    if (!wave8_lm_ws.init()) return false;

    const double inv_t = 1.0 / static_cast<double>(temperature);
    const uint32_t u_pos = static_cast<uint32_t>(abs_pos >= 0 ? abs_pos : 0);
    cudaMemcpyAsync(wave8_lm_ws.d_abs_pos, &u_pos, sizeof(uint32_t), cudaMemcpyHostToDevice, s);

    glimmer_lm_unified::HierMask202KView empty_hm{};
    const uint32_t* tau_ptr = nullptr;
    if (top_p < 0.99999f || min_p > 0.0f) {
      glimmer_lm_unified::k_tp_loghist64_coarse<<<1u, 256u, 0, s>>>(
          d_logits_row, 1, cfg.vocab_size, 0, inv_t, empty_hm, nullptr,
          wave8_lm_ws.d_hist_slots, 0.0f);
      glimmer_lm_unified::k_tp_loghist64_merge_coarse<<<1u, 64u, 0, s>>>(
          wave8_lm_ws.d_hist_slots, 1, 1, static_cast<double>(temperature), top_p, min_p,
          wave8_lm_ws.d_nuc_states);
      // P0-2: 6 radix-64 zoom levels (64^6 = 2^36 > 2^32) guarantee exact 1-ULP FP32 key convergence!
      for (int z = 0; z < 6; ++z) {
        glimmer_lm_unified::k_tp_loghist64_zoom<<<1u, 256u, 0, s>>>(
            d_logits_row, 1, cfg.vocab_size, 0, inv_t, empty_hm, nullptr,
            wave8_lm_ws.d_nuc_states, wave8_lm_ws.d_hist_slots, 0.0f);
        glimmer_lm_unified::k_tp_loghist64_merge_zoom<<<1u, 32u, 0, s>>>(
            wave8_lm_ws.d_hist_slots, 1, 1, top_p, (z == 0 && min_p > 0.0f) ? 1 : 0,
            wave8_lm_ws.d_nuc_states, wave8_lm_ws.d_tau_keys);
      }
      tau_ptr = wave8_lm_ws.d_tau_keys;
    }

    const int32_t n_ctas = glimmer_engine::Wave8LmUnifiedWorkspace::kCtas;
    glimmer_lm_unified::k_lm_unified_epilogue_sample<true><<<dim3(static_cast<unsigned>(n_ctas), 1u), 256u, 0, s>>>(
        d_logits_row, 1, cfg.vocab_size, 0, 0.0f, inv_t, req_seed,
        wave8_lm_ws.d_abs_pos, 0x57384C4Du, empty_hm, nullptr, tau_ptr,
        wave8_lm_ws.d_cta_ent, nullptr, wave8_lm_ws.d_cta_race);
    glimmer_lm_unified::k_lm_unified_finalize<<<1u, 32u, 0, s>>>(
        wave8_lm_ws.d_cta_ent, 1, n_ctas, cfg.vocab_size, nullptr,
        wave8_lm_ws.d_ent_out, d_out_tok, nullptr, wave8_lm_ws.d_cta_race, nullptr);
    wave8_lm_unified_dispatches += 1;
    return true;
  }

  // Strictly :8086-ONLY ThoughtGate-SAM-PID hook (0 ns no-op on :8085!)
  void wave8_maybe_apply_thought_gate_m1(int32_t sid, int32_t* d_tok_inout, cudaStream_t s) {
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
    if (!is_superluminal_tier() || (wave8_flags & GLIMMER_W8_FLAG_SUPER_THOUGHT_GATE) == 0ULL) return;
    if (!wave8_tg_ready || d_tok_inout == nullptr || sid < 0 || sid >= max_slots) return;
    wave8_tg_cfg.hyperdrive_tier = hyperdrive_mode;
    wave8_tg_cfg.enabled         = 1;
    cudaMemcpyAsync(d_slot_ids_batch, &sid, sizeof(int32_t), cudaMemcpyHostToDevice, s);
    (void)wave8_tg_ctx.launch_step(
        wave8_tg_cfg, 1, d_tok_inout, nullptr, nullptr, 0, 1.0f, nullptr,
        d_wave8_tg_out_toks, d_wave8_tg_triggers, s, d_slot_ids_batch);
    cudaMemcpyAsync(d_tok_inout, d_wave8_tg_out_toks, sizeof(int32_t), cudaMemcpyDeviceToDevice, s);
    uint32_t trig = 0u;
    if (cudaMemcpyAsync(&trig, d_wave8_tg_triggers, sizeof(uint32_t), cudaMemcpyDeviceToHost, s) == cudaSuccess &&
        cudaStreamSynchronize(s) == cudaSuccess && trig != 0u) {
      wave8_super_thought_gate_triggers += 1;
    }
#else
    (void)sid; (void)d_tok_inout; (void)s;
#endif  // STRATA_ENABLE_SUPERLUMINAL_ENABLED
  }

  // Strictly :8086-ONLY TurboQuant Cauchy-Schwarz certificate evaluation on Global NoPE layers
  void wave8_maybe_cert_turboquant_layer(
      int32_t il, int32_t sid, int32_t pos0, const __nv_bfloat16* q_rot_src, cudaStream_t s) {
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
    if (!is_superluminal_tier() || (wave8_flags & GLIMMER_W8_FLAG_SUPER_TURBOQUANT_KV) == 0ULL) return;
    if (!wave8_tq_ready || !q_rot_src || !glimmer_attn::is_global_layer(il) || pos0 < 32) return;
    if (kv.cfg.global_mode != glimmer_attn::GlobalKVMode::NVFP4_UNIT) return;
    if (glimmer_attn::global_layer_idx(il) != 0) return;  // Certify representative Global NoPE layer 3
    const int32_t n_toks = std::min<int32_t>(pos0, 1024);
    const int32_t n_blks = (n_toks + glimmer_tq::kTqCertBlkSize - 1) >> glimmer_tq::kTqCertBlkShift;
    if (n_blks <= 0) return;
    glimmer_engine::k_wave8_bf16_to_f32_head<<<1u, 128u, 0, s>>>(q_rot_src, d_wave8_tq_q_f32, 128);
    glimmer_engine::k_wave8_extract_global_nvfp4_keys_f32<<<static_cast<unsigned>(n_toks), 128u, 0, s>>>(
        kv.global_nvfp4_ptr(sid, il), d_wave8_tq_k_f32, n_toks, 0);
    glimmer_tq::TurboQuantKeyView view{};
    view.d_blk_mu     = d_wave8_tq_blk_mu;
    view.d_blk_radius = d_wave8_tq_blk_rad;
    view.num_keys     = n_toks;
    view.num_blks     = n_blks;
    if (glimmer_tq::launch_build_blk32_cert<float>(d_wave8_tq_k_f32, view, wave8_tq_cfg, nullptr, s) == glimmer_tq::TQ_OK) {
      // Certify full selected bitmap (all blocks)
      const int32_t n_bm = (n_blks + 31) / 32;
      cudaMemsetAsync(d_wave8_tq_sel_bm, 0xFF, static_cast<size_t>(n_bm) * sizeof(uint32_t), s);
      if (glimmer_tq::launch_eval_attention_cert<float>(
              d_wave8_tq_q_f32, d_wave8_tq_k_f32, view, nullptr, 0,
              d_wave8_tq_sel_bm, d_wave8_tq_blk_ub, d_wave8_tq_log_z,
              d_wave8_tq_cert, wave8_tq_cfg, nullptr, s) == glimmer_tq::TQ_OK) {
        wave8_super_turboquant_certified += 1;
      }
    }
#else
    (void)il; (void)sid; (void)pos0; (void)q_rot_src; (void)s;
#endif  // STRATA_ENABLE_SUPERLUMINAL_ENABLED
  }

  // Strictly :8086-ONLY LexHash-QSA live delta insert + probe
  void wave8_maybe_lexhash_ingest_and_probe(int32_t sid, const int32_t* toks, int32_t n, int32_t pos0, cudaStream_t s) {
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
    if (!is_superluminal_tier() || (wave8_flags & GLIMMER_W8_FLAG_SUPER_LEXHASH_QSA) == 0ULL) return;
    if (!wave8_lex_ready || !toks || n <= 0) return;
    const int32_t take = std::min<int32_t>(n, 64);
    uint64_t h_keys[64];
    uint32_t h_blks[64];
    const uint64_t slot_salt = static_cast<uint64_t>(sid + 1) * 0x9E3779B97F4A7C15ULL;
    for (int32_t i = 0; i < take; ++i) {
      const int32_t tk = toks[i];
      h_keys[i] = glimmer_lexhash::lex_hash_token_ngram(&tk, 1) ^ slot_salt;
      h_blks[i] = static_cast<uint32_t>((pos0 + i) >> 5);
    }
    cudaMemcpyAsync(d_wave8_lex_keys, h_keys, static_cast<size_t>(take) * sizeof(uint64_t), cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(d_wave8_lex_blks, h_blks, static_cast<size_t>(take) * sizeof(uint32_t), cudaMemcpyHostToDevice, s);
    (void)glimmer_lexhash::launch_lexhash_delta_insert(
        wave8_lex_idx.d_delta_slots, d_wave8_lex_keys, d_wave8_lex_blks, take,
        wave8_lex_cfg, nullptr, s);
    (void)glimmer_lexhash::launch_lexhash_probe(
        wave8_lex_idx.device_view(), d_wave8_lex_keys, take,
        d_wave8_lex_out_blks, d_wave8_lex_out_cnt,
        wave8_lex_cfg, nullptr, s);
#else
    (void)sid; (void)toks; (void)n; (void)pos0; (void)s;
#endif  // STRATA_ENABLE_SUPERLUMINAL_ENABLED
  }

  // Wave 9/10 Track 2: CUDA-Graphed WarpPDA + DFlash-2 + SAM Fusion Runner
  //   - TP=1 multi-round conditional WHILE graph: 1 cudaStreamSynchronize across up to max_rounds!
  //   - Exact GPU masked top_k/min_p/top_p support filtering (0.000000 KL wrt constrained target!)
  //   - Opt-in/default-on SAM suffix drafting inside WarpPDA (NEUTR_WARPPDA_SAM=0 disables)
  //   - Context-edge guard: when rem_ctx < 16, runs eager eff_m_cap = rem_ctx (NEVER writes past max_ctx!)
  //   - Strict fail-closed dead-state / desync & EOS truncation!
  int32_t run_wave8_warppda_forced_splice_slot0(
      int32_t anchor_tok, int32_t k_verify,
      const int32_t* eos_ids_or_null, int32_t n_eos,
      int32_t* out_tokens, int32_t max_out_tokens,
      int32_t* out_n_tokens, int32_t* out_accepted,
      float temperature = 0.0f, uint64_t rng_seed = 0x57394752415048ULL,
      int32_t max_rounds = 1,
      float top_p = 1.0f, int32_t top_k = 0, float min_p = 0.0f) {
    using namespace glimmer_engine;
    if (wave8_pda_is_dead_or_desynced(0)) return GLIMMER_ERR_STATE;
    if (!slot_needs_wave8_warp_pda(0) || !has_dflash || is_kivi2_mode()) return GLIMMER_ERR_UNSUPPORTED;
    auto& pda = wave8_pda[0];
    flush_pending_ar_taps_slot0();
    check_graph_invalidation();

    const int32_t pos0    = slot_seq_len[0];
    const int32_t rem_ctx = max_ctx - pos0;
    if (rem_ctx <= 0) return GLIMMER_ERR_STATE;

    static const int32_t env_max_rounds = []() -> int32_t {
      const char* ev = std::getenv("NEUTR_WARPPDA_MAX_ROUNDS");
      if (ev != nullptr && ev[0] != '\0') {
        const int v = std::atoi(ev);
        if (v >= 1) return std::min<int32_t>(v, glimmer_warppda_graph::kMaxMultiRounds);
      }
      return 16;
    }();
    static const bool env_warppda_sam = []() -> bool {
      const char* ev = std::getenv("NEUTR_WARPPDA_SAM");
      if (ev == nullptr || ev[0] == '\0') return true;
      if (std::strcmp(ev, "0") == 0 || std::strcmp(ev, "off") == 0 ||
          std::strcmp(ev, "false") == 0 || std::strcmp(ev, "FALSE") == 0) {
        return false;
      }
      return std::atoi(ev) != 0;
    }();

    const int32_t eff_max_rounds = std::min<int32_t>(
        std::max<int32_t>(1, max_rounds), env_max_rounds);
    const int32_t eff_total_max_out = std::min<int32_t>({
        max_out_tokens, rem_ctx, glimmer_warppda_graph::kMaxMultiOut
    });
    // Fixed M=16 WarpPdaGraphRunner CUDA Graph capture vs M<=64 WarpPdaSparseLmWorkspace (P2-9):
    // WarpPdaGraphRunner captures fixed M=16 single-hop DFlash-2 (K=15) plans matching the
    // 128-byte WarpPdaCommitPacket ABI, while WarpPdaSparseLmWorkspace (kWarpPdaMaxM=64)
    // handles eager / Hyper-Flash Tree-32/48/64 sparse grammar LM-head rounds.
    static_assert(glimmer_warppda_graph::kGraphVerifyM <= glimmer_lmhead_0kl::kWarpPdaMaxM,
                  "WarpPDA graph capture M must fit within WarpPdaSparseLmWorkspace kWarpPdaMaxM=64");
    const int32_t eff_m_cap = std::min<int32_t>({
        glimmer_warppda_graph::kGraphVerifyM, eff_total_max_out, rem_ctx
    });
    if (eff_m_cap < 2) return GLIMMER_ERR_UNSUPPORTED;

    // Context-edge guard: NEVER replay a fixed M=16 CUDA Graph when rem_ctx < 16 (would write KV past max_ctx!).
    // Use eager eff_m_cap <= rem_ctx instead, and disable capture when NARMER_NOPE/ORBITAL is active.
    const bool use_warppda_graph =
        use_graphs &&
        (rem_ctx >= glimmer_warppda_graph::kGraphVerifyM) &&
        (kv_mode != GLIMMER_KV_NARMER_NOPE) &&
        (kv_mode != GLIMMER_KV_NARMER_ORBITAL);
    const int32_t ver_m = use_warppda_graph ? glimmer_warppda_graph::kGraphVerifyM : eff_m_cap;
    const int32_t max_df2_k = std::max<int32_t>(1, dflash.cfg.block_size - 1);
    const int32_t eff_k = std::max<int32_t>(1, std::min<int32_t>({
        (k_verify > 0) ? k_verify : max_df2_k,
        max_df2_k,
        ver_m - 1
    }));

    const bool use_cond_while_path =
#if defined(__CUDACC__) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
        use_warppda_graph && !is_tp() && (eff_max_rounds > 1) &&
        (rem_ctx >= glimmer_warppda_graph::kGraphVerifyM) && (eff_total_max_out >= 2);
#else
        false;
#endif

    // Ensure VMM KV / TP / optional :8086 QSA capacity across the entire burst BEFORE graph capture/replay!
    const int32_t burst_kv_span = (eff_max_rounds > 1)
        ? (eff_total_max_out + glimmer_warppda_graph::kGraphVerifyM)
        : ver_m;
    const int32_t kv_need = std::min<int32_t>(max_ctx, pos0 + burst_kv_span);
    if (is_tp()) {
      if (!tp->ensure_slot_capacity(0, kv_need)) return GLIMMER_ERR_OOM;
    } else {
      if (!kv.ensure_slot_capacity(0, kv_need, stream)) return GLIMMER_ERR_OOM;
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
      if (is_qsa4m_mode() && qsa4m.ready) {
        if (!qsa4m.ensure_slot_capacity(0, kv_need, stream)) return GLIMMER_ERR_OOM;
      } else if (is_superluminal_tier() && kv_mode == GLIMMER_KV_QSA && qsa_cache.ready) {
        if (!qsa_cache.ensure_slot_capacity(0, kv_need, stream)) return GLIMMER_ERR_OOM;
      } else if (is_superluminal_tier() && kv_mode == GLIMMER_KV_FULL_VMM &&
                 selective_kv_active && selkv_rt.ready) {
        bool selkv_grew = false;
        if (!selkv_rt.ensure_slot_capacity(0, kv_need, stream, &selkv_grew)) return GLIMMER_ERR_OOM;
        if (selkv_grew) invalidate_graphs();
      }
#endif
    }

    if (wave9_warppda_runner.init() != cudaSuccess) return GLIMMER_ERR_CUDA;
    wave9_warppda_runner.bind_external(
        pda.d_table, pda.d_tok_cls, pda.d_cursor, d_logits,
        pda.h_table.get(), pda.h_cursor, pda.desynced);

    // Keep SAM pool synchronized with anchor_tok BEFORE the burst/capture starts
    if (sam_ready && use_sam) {
      sam_pool.sync_async_ingest_before_capture(stream);
      if (slot_sam_len[0] == pos0) {
        cudaMemcpyAsync(d_df2_anchor_dev, &anchor_tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
        sam_pool.enqueue_ingest(0, d_df2_anchor_dev, 1, stream);
        slot_sam_len[0] = pos0 + 1;
      }
    }

    const bool warppda_sam_enabled =
        env_warppda_sam && sam_ready && use_sam &&
        (sam_pool.d_slot_tbl != nullptr) && spec_state.initialized() &&
        sam_pool.slot_state(0).valid();
    const int32_t sam_min_hit = (hyperdrive_mode >= GLIMMER_HYPERDRIVE_TURBO) ? 6 : 8;
    const glimmer::GlimmerNgramSamSlotState sam_st =
        warppda_sam_enabled ? sam_pool.slot_state(0) : glimmer::GlimmerNgramSamSlotState{};
    const glimmer::GlimmerNgramSamSlotState* sam_shared_ptr =
        (warppda_sam_enabled && sam_shared_slot >= 0) ? sam_pool.slot_state_dev_ptr(sam_shared_slot) : nullptr;

    // Arm Grace coherent cancel mask for slot 0 if initialized (0-us host abort across multi-round bursts)
    uint32_t cancel_expected_gen = 0u;
    const bool has_grace_cancel = (grace_arena.initialized && grace_arena.h_cancel != nullptr && grace_arena.d_cancel != nullptr);
    if (has_grace_cancel) {
      const uint32_t cur_act = __atomic_load_n(&grace_arena.h_cancel->active_bits, __ATOMIC_ACQUIRE);
      if ((cur_act & 1u) == 0u) {
        __atomic_fetch_or(&grace_arena.h_cancel->active_bits, 1u, __ATOMIC_RELEASE);
        glimmer_grace::host_c2c_store_fence();
      }
      cancel_expected_gen = __atomic_load_n(&grace_arena.h_cancel->generation, __ATOMIC_ACQUIRE);
    }

    static_assert(sizeof(glimmer_lmhead_0kl::WarpPdaGreedyOut) == sizeof(glimmer_warppda_graph::WarpPdaGreedyPartial) &&
                  offsetof(glimmer_lmhead_0kl::WarpPdaGreedyOut, best_val) == offsetof(glimmer_warppda_graph::WarpPdaGreedyPartial, best_val) &&
                  offsetof(glimmer_lmhead_0kl::WarpPdaGreedyOut, best_idx) == offsetof(glimmer_warppda_graph::WarpPdaGreedyPartial, best_idx) &&
                  offsetof(glimmer_lmhead_0kl::WarpPdaGreedyOut, has_valid) == offsetof(glimmer_warppda_graph::WarpPdaGreedyPartial, has_valid),
                  "WarpPdaGreedyOut layout parity check");
    static_assert(sizeof(glimmer_lmhead_0kl::WarpPdaSampleOut) == sizeof(glimmer_warppda_graph::WarpPdaSamplePartial) &&
                  offsetof(glimmer_lmhead_0kl::WarpPdaSampleOut, max_s) == offsetof(glimmer_warppda_graph::WarpPdaSamplePartial, max_s) &&
                  offsetof(glimmer_lmhead_0kl::WarpPdaSampleOut, sum_e) == offsetof(glimmer_warppda_graph::WarpPdaSamplePartial, sum_e) &&
                  offsetof(glimmer_lmhead_0kl::WarpPdaSampleOut, g_all_score) == offsetof(glimmer_warppda_graph::WarpPdaSamplePartial, g_all_score) &&
                  offsetof(glimmer_lmhead_0kl::WarpPdaSampleOut, g_excl_score) == offsetof(glimmer_warppda_graph::WarpPdaSamplePartial, g_excl_score) &&
                  offsetof(glimmer_lmhead_0kl::WarpPdaSampleOut, draft_scaled) == offsetof(glimmer_warppda_graph::WarpPdaSamplePartial, draft_scaled) &&
                  offsetof(glimmer_lmhead_0kl::WarpPdaSampleOut, g_all_idx) == offsetof(glimmer_warppda_graph::WarpPdaSamplePartial, g_all_idx) &&
                  offsetof(glimmer_lmhead_0kl::WarpPdaSampleOut, g_excl_idx) == offsetof(glimmer_warppda_graph::WarpPdaSamplePartial, g_excl_idx) &&
                  offsetof(glimmer_lmhead_0kl::WarpPdaSampleOut, flags) == offsetof(glimmer_warppda_graph::WarpPdaSamplePartial, flags),
                  "WarpPdaSampleOut layout parity check");

    const bool is_sampled_pda = (temperature > 1.0e-5f);
    const float eff_top_p_pda = (top_p > 0.0f && top_p <= 1.0f) ? top_p : 1.0f;
    const float eff_min_p_pda = (min_p > 0.0f) ? ((min_p >= 1.0f) ? 1.0f : min_p) : 0.0f;
    const int32_t eff_top_k_pda = (top_k > 0) ? top_k : 0;
    const bool has_filter_pda = is_sampled_pda &&
        glimmer_warppda_graph::detail::has_sampling_filter(
            eff_top_p_pda, eff_top_k_pda, eff_min_p_pda, cfg.vocab_size);
    const bool use_fused_pda_partials =
        !is_tp() &&
        use_lm0kl_warppda &&
        lm0kl_warppda.initialized &&
        (!is_sampled_pda || !(use_neutr_splines && spline_bank.is_initialized())) &&
        (pda.d_tok_cls != nullptr) &&
        (lm_head.is_sm86_stride4 == 0u) &&
        (lm_head.K > 0 && lm_head.K <= lm0kl_warppda.fused_K && (lm_head.K & 127) == 0) &&
        (ver_m >= 1 && ver_m <= glimmer_lmhead_0kl::kWarpPdaMaxM);

    // Initialize low-priority overlapped s_ctx stream ONCE before graph capture (hides ~0.3 ms/rd DF2 ctx KV inject!)
    bool use_async_ctx = false;
    if (!is_tp() && spec_runner != nullptr && spec_state.initialized() &&
        ver_m <= glimmer::kSpecMaxVerifyNodes) {
      if (spec_state.init_async_ctx_stream() == cudaSuccess &&
          spec_state.s_ctx != nullptr && spec_state.ev_ctx_done != nullptr) {
        use_async_ctx = true;
      }
    }

    const bool use_pda_bilinear =
        (dflash.d_pred_cb != nullptr && dflash.d_succ_cb != nullptr &&
         dflash.d_sel_hid != nullptr && dflash.d_top_vals != nullptr &&
         dflash.d_top_ids != nullptr);
    const bool use_warppda_tree16 =
        !is_tp() && tree_desc.ready && use_pda_bilinear && !is_nope_kv_mode() &&
        (ver_m >= 2 && ver_m <= glimmer_warppda_graph::kGraphVerifyM);

    glimmer_warppda_graph::WarpPdaGraphStepConfig wcfg{};
    wcfg.vocab_size                 = cfg.vocab_size;
    wcfg.k_df2                      = eff_k;
    wcfg.max_out_tokens             = eff_m_cap;
    wcfg.rem_ctx                    = rem_ctx;
    wcfg.temperature                = is_sampled_pda ? temperature : 0.0f;
    wcfg.top_p                      = eff_top_p_pda;
    wcfg.top_k                      = eff_top_k_pda;
    wcfg.min_p                      = eff_min_p_pda;
    wcfg.rng_seed                   = (rng_seed != 0ULL) ? rng_seed : 0x57394752415048ULL;
    wcfg.eos_ids                    = eos_ids_or_null;
    wcfg.n_eos                      = n_eos;
    wcfg.draft_index_mode           = glimmer_warppda_graph::kDraftAutoAlign;
    wcfg.enable_df2                 = true;
    wcfg.enable_sam                 = warppda_sam_enabled;
    wcfg.split_graph_for_tp         = is_tp();
    wcfg.use_graphs                 = use_warppda_graph;
    wcfg.fused_lm_produces_partials = use_fused_pda_partials;
    wcfg.enable_tree_plan           = use_warppda_tree16;
    wcfg.enable_forced_df2_skip     = use_cond_while_path;
    wcfg.graph_epoch                = wave9_warppda_graph_epoch;
    if (has_grace_cancel) {
      wcfg.d_cancel_active_bits = &grace_arena.d_cancel->active_bits;
      wcfg.d_cancel_bits        = &grace_arena.d_cancel->cancel_bits;
      wcfg.d_cancel_gen         = &grace_arena.d_cancel->generation;
      wcfg.h_cancel_active_bits = &grace_arena.h_cancel->active_bits;
      wcfg.h_cancel_bits        = &grace_arena.h_cancel->cancel_bits;
      wcfg.h_cancel_gen         = &grace_arena.h_cancel->generation;
      wcfg.cancel_slot_bit      = 1u;
      wcfg.cancel_expected_gen  = cancel_expected_gen;
    }

    const bool warppda_grace_enabled =
        grace_mbox_poll_enabled && grace_arena.initialized && grace_arena.d_mailbox != nullptr;

    auto sam_propose_cond_fn = [&](const glimmer_warppda_graph::WarpPdaDraftArgs& d_args,
                                   glimmer_warppda_graph::WarpPdaCondHandle_t h_dflash,
                                   cudaStream_t s) {
      glimmer::k_glimmer_ngram_sam_propose<<<1u, 32u, 0, s>>>(
          sam_st, d_args.d_draft_out, d_args.d_draft_len, d_args.draft_k,
          spec_state.d_bypass_flag,
          warppda_grace_enabled ? static_cast<glimmer::GlimmerCondHandle_t>(0)
                                : static_cast<glimmer::GlimmerCondHandle_t>(h_dflash),
          spec_state.d_sam_meta, sam_min_hit, sam_shared_ptr);
      if (warppda_grace_enabled) {
        glimmer_grace::k_glimmer_poll_grace_mailbox<<<1u, 32u, 0, s>>>(
            grace_arena.d_mailbox,
            /*d_slot_ids=*/nullptr,
            d_args.d_anchor_tok,
            d_args.d_pos0,
            /*B_slots=*/1,
            /*max_k=*/d_args.draft_k,
            /*draft_stride=*/d_args.draft_k,
            /*min_hit_bypass=*/sam_min_hit,
            /*min_match_len=*/glimmer_grace::kDefaultMinMatch,
            d_args.d_draft_out,
            d_args.d_draft_len,
            spec_state.d_bypass_flag,
            (spec_state.d_sam_meta != nullptr) ? &spec_state.d_sam_meta[0].matched_len : nullptr,
            /*merge_with_existing=*/1,
            static_cast<glimmer_grace::CondHandle_t>(h_dflash),
            spec_state.d_grace_poll_meta);
      }
    };

    int32_t df2_stage2_k = dflash.cfg.selector_top_k;
    auto draft_fn = [&](const glimmer_warppda_graph::WarpPdaDraftArgs& d_args, cudaStream_t s) {
      if (use_pda_bilinear) {
        const int32_t s2k = dflash.enqueue_draft_backbone_and_topk(
            /*B_slots=*/1, d_args.draft_k, /*d_slot_ids=*/nullptr,
            d_args.d_anchor_tok, d_args.d_pos0,
            df2_ext_embed, df2_ext_lm_head,
            /*num_attn_splits=*/0, df2_is_neutr, df2_spline_tbl, s);
        if (s2k > 0) df2_stage2_k = s2k;
        return;
      }
      if (warppda_sam_enabled && !use_cond_while_path) {
        glimmer::k_glimmer_ngram_sam_propose<<<1u, 32u, 0, s>>>(
            sam_st, spec_state.d_sam_draft_toks, spec_state.d_sam_draft_len, d_args.draft_k,
            spec_state.d_bypass_flag, 0, spec_state.d_sam_meta, sam_min_hit, sam_shared_ptr);
        if (warppda_grace_enabled) {
          glimmer_grace::k_glimmer_poll_grace_mailbox<<<1u, 32u, 0, s>>>(
              grace_arena.d_mailbox,
              /*d_slot_ids=*/nullptr,
              d_args.d_anchor_tok,
              d_args.d_pos0,
              /*B_slots=*/1,
              /*max_k=*/d_args.draft_k,
              /*draft_stride=*/d_args.draft_k,
              /*min_hit_bypass=*/sam_min_hit,
              /*min_match_len=*/glimmer_grace::kDefaultMinMatch,
              spec_state.d_sam_draft_toks,
              spec_state.d_sam_draft_len,
              spec_state.d_bypass_flag,
              (spec_state.d_sam_meta != nullptr) ? &spec_state.d_sam_meta[0].matched_len : nullptr,
              /*merge_with_existing=*/1,
              static_cast<glimmer_grace::CondHandle_t>(0),
              spec_state.d_grace_poll_meta);
        }
      }
      dflash.enqueue_draft_single(
          d_args.draft_k, d_args.d_anchor_tok, d_args.d_pos0,
          df2_ext_embed, df2_ext_lm_head,
          d_args.d_draft_out, d_args.d_draft_len,
          d_args.d_cand_ids_out, nullptr, nullptr, nullptr, nullptr,
          0.0f, 0, df2_is_neutr, df2_spline_tbl, s);
      if (warppda_sam_enabled && !use_cond_while_path) {
        glimmer::k_glimmer_merge_sam_batch<<<1u, 32u, 0, s>>>(
            1, d_args.draft_k, spec_state.d_bypass_flag,
            spec_state.d_sam_draft_toks, spec_state.d_sam_draft_len,
            d_args.d_draft_out, d_args.d_draft_len);
      }
    };

    auto plan_fn = [&](const glimmer_warppda_graph::WarpPdaPlanArgs& p_args, cudaStream_t s) {
      if (use_pda_bilinear && df2_stage2_k > 0) {
        glimmer_warppda_graph::k_warppda_bilinear_tree_plan_m16<<<1u, 256u, 0, s>>>(
            p_args.d_table, p_args.d_tok_cls, p_args.d_cursor, p_args.d_ctrl,
            p_args.d_draft_toks, p_args.d_draft_len, p_args.d_dflash_ran,
            dflash.d_pred_cb, dflash.d_succ_cb, dflash.d_sel_hid,
            dflash.d_top_vals, dflash.d_top_ids,
            eff_k, dflash.cfg.selector_top_k, df2_stage2_k,
            p_args.vocab_size, use_warppda_tree16 ? 1 : 0,
            p_args.d_plan, p_args.d_verify_toks);
      } else {
        glimmer_warppda_graph::k_warppda_plan_and_splice_block<<<1u, 32u, 0, s>>>(
            p_args.d_table, p_args.d_tok_cls, p_args.d_cursor, p_args.d_ctrl,
            p_args.d_draft_toks, p_args.d_draft_len, p_args.vocab_size,
            p_args.d_plan, p_args.d_verify_toks,
            p_args.d_cand_ids, dflash.cfg.selector_top_k);
      }
    };

    cudaError_t verify_cap_err = cudaSuccess;
    auto verify_fn = [&](const glimmer_warppda_graph::WarpPdaVerifyArgs& v_args, cudaStream_t s) {
      const int32_t M_run = use_warppda_graph ? v_args.n_verify_tokens : ver_m;
      if (is_tp()) {
        glimmer::GlimmerVerifyRequest vreq{};
        vreq.batch_size      = 1;
        vreq.draft_k         = eff_k;
        vreq.n_verify_tokens = M_run;
        vreq.mode            = glimmer::SPEC_GREEDY_CHAIN;
        vreq.is_tree         = false;
        vreq.need_logits     = true;
        vreq.allow_graph     = use_warppda_graph;
        vreq.d_verify_tokens = v_args.d_verify_tokens;
        vreq.d_pos0          = v_args.d_pos0;
        vreq.d_verify_logits = v_args.d_verify_logits;
        vreq.d_verify_argmax = nullptr;
        const bool use_neutr_cap = use_neutr_splines && spline_bank.is_initialized();
        tp->run_verify_from_r0_dev(vreq, d_df2_taps, /*apply_softcap=*/!use_neutr_cap);
        if (tp->graph_captured) graph_captured_any = true;
        if (use_neutr_cap && v_args.d_verify_logits != nullptr) {
          (void)glimmer_neutr::launch_neutr_logit_softcap_f32(
              spline_bank, v_args.d_verify_logits, v_args.d_verify_logits,
              M_run * cfg.vocab_size, s, true);
        }
        return;
      }
      cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
      const bool cap = (cudaStreamIsCapturing(s, &cs) == cudaSuccess && cs != cudaStreamCaptureStatusNone);
      if (cap) wave8_capturing_verify = true;
      const int32_t v_splits = strict_attn_splits(glimmer_hw::glimmer_device_profile());
      enqueue_base_layers(
          0, v_args.d_verify_tokens, /*embeds_already_in_dh=*/false,
          M_run, v_args.d_pos0, /*pos0_host=*/0,
          /*capture_taps=*/true,
          /*stage_swa_for_spec=*/(!use_warppda_tree16 && (M_run > 1)),
          /*n_splits_override=*/v_splits,
          s,
          /*use_tree_mask=*/use_warppda_tree16,
          use_warppda_tree16 ? v_args.d_tree_mask : nullptr,
          use_warppda_tree16 ? v_args.d_tree_depth : nullptr,
          /*async_stage_ctx_kv=*/use_async_ctx);
      if (cap) wave8_capturing_verify = false;
      const auto* d_pda_plan = (v_args.d_plan != nullptr) ? v_args.d_plan : wave9_warppda_runner.plan_dev();
      auto full_pda_fb = [&](cudaStream_t fs) {
        enqueue_lm_head(
            d_x_norm, M_run, /*slot_for_mask=*/-1,
            /*materialize_logits=*/true, /*need_argmax=*/false, fs,
            v_args.d_verify_logits, nullptr, /*allow_shortlist=*/false,
            (M_run >= 2 && M_run <= 64) ? tma_f16_ws.d_x_f16 : nullptr);
      };
      if (use_fused_pda_partials && d_pda_plan != nullptr) {
        // Zero-Logit-Spill Fused Masked Online MMA LM-Head (eliminates the 4,096-token
        // [16, 202048] 12.93 MiB FP32 logit spill completely at strict 0.000000 KL!):
        //   - Greedy & Unfiltered Sampled: 100% single-pass MMA -> direct partials (0 Cond-IF, 0 spill!)
        //   - Filtered Sampled (top_k/min_p/top_p): Certified Top-64 + Online LSE in 1 MMA pass,
        //     failing closed to exact full-vocab Cond-IF ONLY on <0.1% flat-entropy tails!
        const auto w_view = glimmer_lmhead_0kl::LmWeightView::from_nvfp4_matrix(lm_head);
        auto exact_pda_partials_fb = [&](cudaStream_t fs) {
          full_pda_fb(fs);
          const dim3 grid_v(static_cast<unsigned>(v_args.n_partials_per_row),
                            static_cast<unsigned>(glimmer_warppda_graph::kGraphVerifyM));
          if (!is_sampled_pda) {
            glimmer_warppda_graph::k_warppda_masked_argmax_m16_part<<<grid_v, 256u, 0, fs>>>(
                d_pda_plan, pda.d_tok_cls, v_args.d_verify_logits, cfg.vocab_size,
                v_args.d_greedy_partials);
          } else {
            if (has_filter_pda) {
              const dim3 grid_f(1u, static_cast<unsigned>(glimmer_warppda_graph::kGraphVerifyM));
              glimmer_warppda_graph::k_warppda_masked_filter_tau_m16<<<grid_f, 256u, 0, fs>>>(
                  d_pda_plan, v_args.d_ctrl, pda.d_tok_cls, v_args.d_verify_logits,
                  cfg.vocab_size, v_args.d_row_tau_key);
            }
            glimmer_warppda_graph::k_warppda_masked_sample_m16_part<<<grid_v, 256u, 0, fs>>>(
                d_pda_plan, v_args.d_ctrl, pda.d_tok_cls, v_args.d_verify_logits,
                cfg.vocab_size, v_args.d_sample_partials,
                has_filter_pda ? v_args.d_row_tau_key : nullptr);
          }
        };

        cudaError_t sp_err = cudaSuccess;
        if (!is_sampled_pda) {
          sp_err = lm0kl_warppda.run_fused_masked_greedy_m16(
              w_view, d_x_norm, M_run,
              d_pda_plan->row_needs_mask,
              &d_pda_plan->valid_cls_masks[0][0],
              pda.d_tok_cls,
              reinterpret_cast<glimmer_lmhead_0kl::WarpPdaGreedyOut*>(v_args.d_greedy_partials),
              v_args.n_partials_per_row, s,
              static_cast<float>(cfg.output_multiplier), cfg.final_logit_softcapping);
        } else if (!has_filter_pda) {
          sp_err = lm0kl_warppda.run_fused_masked_sample_m16(
              w_view, d_x_norm, M_run,
              d_pda_plan->row_needs_mask,
              &d_pda_plan->valid_cls_masks[0][0],
              d_pda_plan->plan_tokens,
              pda.d_tok_cls,
              &v_args.d_ctrl->rng_seed,
              &v_args.d_ctrl->pos0,
              &v_args.d_ctrl->temperature,
              reinterpret_cast<glimmer_lmhead_0kl::WarpPdaSampleOut*>(v_args.d_sample_partials),
              v_args.n_partials_per_row, s,
              static_cast<float>(cfg.output_multiplier), cfg.final_logit_softcapping,
              use_warppda_tree16 ? d_pda_plan->tree_depth : nullptr);
        } else {
          cudaGraph_t multi_root_g = use_cond_while_path ? wave9_warppda_runner.active_root_graph() : nullptr;
          sp_err = lm0kl_warppda.run_fused_masked_filtered_sample_or_fallback(
              w_view, d_x_norm, M_run,
              d_pda_plan->row_needs_mask,
              &d_pda_plan->valid_cls_masks[0][0],
              d_pda_plan->plan_tokens,
              pda.d_tok_cls,
              &v_args.d_ctrl->rng_seed,
              &v_args.d_ctrl->pos0,
              &v_args.d_ctrl->temperature,
              &v_args.d_ctrl->top_p,
              &v_args.d_ctrl->min_p,
              &v_args.d_ctrl->top_k,
              reinterpret_cast<glimmer_lmhead_0kl::WarpPdaSampleOut*>(v_args.d_sample_partials),
              v_args.n_partials_per_row, s, multi_root_g, exact_pda_partials_fb,
              static_cast<float>(cfg.output_multiplier), cfg.final_logit_softcapping,
              use_warppda_tree16 ? d_pda_plan->tree_depth : nullptr);
        }
        if (sp_err != cudaSuccess) {
          if (cap) {
            verify_cap_err = sp_err;
            std::fprintf(stderr, "[glimmer] WarpPDA fused masked LM-head capture failed: %s\n",
                         cudaGetErrorString(sp_err));
          } else {
            (void)cudaGetLastError();
            exact_pda_partials_fb(s);
          }
        }
        return;
      }
      const bool can_use_lm0kl_pda_plan =
          use_lm0kl_warppda &&
          lm0kl_warppda.initialized &&
          (!is_sampled_pda || !(use_neutr_splines && spline_bank.is_initialized())) &&
          (d_pda_plan != nullptr) &&
          (pda.d_tok_cls != nullptr) &&
          (v_args.d_verify_logits != nullptr) &&
          (M_run >= 1 && M_run <= glimmer_lmhead_0kl::kWarpPdaMaxM);
      if (can_use_lm0kl_pda_plan) {
        cudaGraph_t multi_root_g = use_cond_while_path ? wave9_warppda_runner.active_root_graph() : nullptr;
        cudaError_t sp_err = cudaSuccess;
#if GLIMMER_LM0KL_HAS_COND_GRAPH
        if (cap && multi_root_g != nullptr && lm0kl_warppda.cond_cap_stream != nullptr) {
          // Nested WHILE-body capture: conditional handles MUST be created on root_g (`graph_multi_`),
          // while inject_cond_if_node attaches the IF nodes to the active `while_body` capture graph.
          const auto w_view = glimmer_lmhead_0kl::LmWeightView::from_nvfp4_matrix(lm_head);
          glimmer_lmhead_0kl::detail::k_warppda_plan_union_init<<<1u, 32u, 0, s>>>(
              d_pda_plan->row_needs_mask, &d_pda_plan->valid_cls_masks[0][0], M_run,
              lm0kl_warppda.d_union_cls_mask, lm0kl_warppda.d_any_stochastic,
              lm0kl_warppda.d_num_active, lm0kl_warppda.d_overflow);
          const int32_t n_v4 = (w_view.V + 3) >> 2;
          const unsigned g_cmp = static_cast<unsigned>(std::max<int32_t>(1, std::min<int32_t>((n_v4 + 255) / 256, 64)));
          glimmer_lmhead_0kl::detail::k_warppda_compact_from_cls_mask<<<g_cmp, 256u, 0, s>>>(
              lm0kl_warppda.d_union_cls_mask, lm0kl_warppda.d_any_stochastic,
              pda.d_tok_cls, w_view.V, lm0kl_warppda.max_active_rows,
              lm0kl_warppda.d_active_ids, lm0kl_warppda.d_num_active, lm0kl_warppda.d_overflow);
          glimmer_lmhead_0kl::CondHandle_t h_sparse = 0, h_full = 0;
          if ((sp_err = cudaGraphConditionalHandleCreate(&h_sparse, multi_root_g, 0u, 0u)) == cudaSuccess &&
              (sp_err = cudaGraphConditionalHandleCreate(&h_full, multi_root_g, 0u, 0u)) == cudaSuccess) {
            glimmer_lmhead_0kl::detail::k_warppda_clamp_and_set_cond<<<1u, 32u, 0, s>>>(
                lm0kl_warppda.max_active_rows, 0, 0,
                lm0kl_warppda.d_num_active, lm0kl_warppda.d_overflow,
                lm0kl_warppda.d_meta_pair, h_sparse, h_full);
            sp_err = glimmer_lmhead_0kl::detail::inject_cond_if_node(
                s, lm0kl_warppda.cond_cap_stream, h_sparse, [&](cudaStream_t cs) {
                  (void)lm0kl_warppda.launch_sparse_scatter_plan(
                      w_view, d_x_norm, M_run,
                      d_pda_plan->row_needs_mask,
                      &d_pda_plan->valid_cls_masks[0][0],
                      pda.d_tok_cls, v_args.d_verify_logits,
                      lm0kl_warppda.max_ctas, cs,
                      static_cast<float>(cfg.output_multiplier),
                      cfg.final_logit_softcapping);
                });
            if (sp_err == cudaSuccess) {
              sp_err = glimmer_lmhead_0kl::detail::inject_cond_if_node(
                  s, lm0kl_warppda.cond_cap_stream, h_full, [&](cudaStream_t cs) {
                    full_pda_fb(cs);
                  });
            }
          }
        } else
#endif
        {
          sp_err = lm0kl_warppda.dispatch_sparse_plan_or_full(
              glimmer_lmhead_0kl::LmWeightView::from_nvfp4_matrix(lm_head),
              d_x_norm, M_run,
              d_pda_plan->row_needs_mask,
              &d_pda_plan->valid_cls_masks[0][0],
              pda.d_tok_cls,
              v_args.d_verify_logits,
              s,
              full_pda_fb,
              static_cast<float>(cfg.output_multiplier),
              cfg.final_logit_softcapping);
        }
        if (sp_err != cudaSuccess) {
          if (cap) {
            verify_cap_err = sp_err;
            std::fprintf(stderr, "[glimmer] WarpPDA sparse LM-head capture failed: %s\n",
                         cudaGetErrorString(sp_err));
          } else {
            (void)cudaGetLastError();
            full_pda_fb(s);
          }
        }
      } else {
        enqueue_lm_head(
            d_x_norm, M_run, /*slot_for_mask=*/-1,
            /*materialize_logits=*/true, /*need_argmax=*/false, s,
            v_args.d_verify_logits, nullptr, /*allow_shortlist=*/false,
            (M_run >= 2 && M_run <= 64) ? tma_f16_ws.d_x_f16 : nullptr);
      }
    };

    auto commit_fn = [&](const glimmer_warppda_graph::WarpPdaCommitArgs& c_args, cudaStream_t s) {
      const int32_t M_run = use_warppda_graph ? c_args.n_verify_tokens : ver_m;
      const int32_t* tree_idx_ptr = use_warppda_tree16 ? c_args.d_accepted_tree_indices : nullptr;
      if (is_tp()) {
        glimmer::GlimmerCommitContext cctx{};
        cctx.batch_size              = 1;
        cctx.n_verify_tokens         = M_run;
        cctx.is_tree                 = false;
        cctx.d_prev_pos0             = c_args.d_prev_pos0;
        cctx.d_new_pos0              = c_args.d_new_pos0;
        cctx.d_n_accepted            = c_args.d_n_accepted;
        cctx.d_n_committed           = c_args.d_n_committed;
        cctx.d_round_emitted         = c_args.d_committed_tokens;
        cctx.d_accepted_tree_indices = nullptr;
        tp->run_commit_from_r0_dev(cctx);
      } else if (M_run > 1) {
        k_glimmer_commit_all_swa_staged<<<dim3(static_cast<unsigned>(M_run),
                                               static_cast<unsigned>(kNumSwaLayers)),
                                          64u, 0, s>>>(
            d_spec_swa_stage, kMaxBatchSpecTokens,
            reinterpret_cast<uint8_t*>(kv.swa_layer_ptr(0, 0)),
            kv.swa_layer_bytes, c_args.d_prev_pos0, 0,
            c_args.d_n_committed, M_run, tree_idx_ptr);
        if (use_warppda_tree16 && tree_idx_ptr != nullptr) {
          uint8_t* g_slot_base = kv.global_base_bytes();
          (void)glimmer_wave9::enqueue_wave9_global_tree64_compact(
              g_slot_base, kv.global_layer_bytes, kv.cfg.global_mode,
              c_args.d_prev_pos0, c_args.d_n_committed, tree_idx_ptr,
              kNumGlobLayers, s);
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
          if (is_superluminal_tier() && kv_mode == GLIMMER_KV_ORBITAL_QSA && qsa4m.ready) {
            qsa4m.update_layers(kv, 0, kNumGlobLayers, 0, c_args.d_prev_pos0, 0, M_run, 0, s);
          } else if (is_superluminal_tier() && kv_mode == GLIMMER_KV_QSA && qsa_cache.ready) {
            glimmer_qsa::launch_glimmer_qsa_update_all_layers(
                kv, qsa_cache, 0, c_args.d_prev_pos0, 0, M_run, s);
          } else if (is_superluminal_tier() && kv_mode == GLIMMER_KV_FULL_VMM &&
                     selective_kv_active && selkv_rt.ready) {
            selkv_rt.update_all_layers(kv, 0, c_args.d_prev_pos0, 0, M_run, s, c_args.d_new_pos0);
          }
#endif
        }
      }
      if (use_async_ctx) {
        (void)spec_runner->enqueue_join_and_inject_staged_ctx_kv(
            dflash, /*slot_id=*/0, M_run,
            c_args.d_prev_pos0, c_args.d_new_pos0, c_args.d_n_committed,
            tree_idx_ptr, df2_is_neutr, df2_spline_tbl, s);
      } else {
        glimmer::enqueue_dflash_inject_verified_ctx_kv(
            dflash, /*slot_id=*/0, d_df2_taps, M_run,
            c_args.d_prev_pos0, c_args.d_new_pos0, c_args.d_n_committed,
            tree_idx_ptr, df2_is_neutr, df2_spline_tbl, s);
      }
      if (sam_ready && use_sam && sam_pool.d_slot_tbl != nullptr) {
        glimmer::k_glimmer_ngram_sam_ingest_batch_dev_count<<<1u, 32u, 0, s>>>(
            sam_pool.d_slot_tbl, /*d_slot_ids=*/nullptr, 1,
            c_args.d_committed_tokens, c_args.d_n_committed,
            glimmer_warppda_graph::kGraphVerifyM, glimmer_warppda_graph::kGraphVerifyM);
      }
    };

    glimmer_warppda_graph::WarpPdaMultiCommitPacket mpkt{};
    const cudaError_t ce = wave9_warppda_runner.step_multi_round_ex(
        sam_propose_cond_fn, warppda_sam_enabled && use_cond_while_path,
        warppda_sam_enabled ? spec_state.d_bypass_flag : nullptr,
        draft_fn, plan_fn, verify_fn, commit_fn,
        anchor_tok, pos0, eff_max_rounds, wcfg, stream,
        out_tokens, eff_total_max_out, mpkt);
    if (verify_cap_err != cudaSuccess) {
      wave9_warppda_runner.invalidate_graphs();
      return GLIMMER_ERR_CUDA;
    }
    if (ce != cudaSuccess) return GLIMMER_ERR_CUDA;

    if (mpkt.n_committed <= 0) {
      if (mpkt.last_status == glimmer_warppda_graph::kStatusDesync) {
        pda.desynced = true;
        pda.active   = false;
        pda.h_cursor = mpkt.next_cursor;
        return GLIMMER_ERR_STATE;
      }
      if (mpkt.last_status == glimmer_warppda_graph::kStatusDeadState) {
        pda.h_cursor = mpkt.next_cursor;
        return GLIMMER_ERR_STATE;
      }
      return GLIMMER_ERR_UNSUPPORTED;
    }

    const int32_t n_comm = std::min<int32_t>(mpkt.n_committed, max_out_tokens);
    pda.h_cursor         = mpkt.next_cursor;
    if (mpkt.last_status == glimmer_warppda_graph::kStatusDesync) {
      // Earlier rounds committed valid tokens before a later round rolled back; fail closed next call!
      pda.desynced = true;
      pda.active   = false;
    }
    slot_seq_len[0] = mpkt.new_pos0;
    if (sam_ready && use_sam) {
      slot_sam_len[0] = mpkt.new_pos0 + 1;
    }
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
    if (!is_tp() && is_nope_kv_mode() && mpkt.new_pos0 > pos0) {
      sync_nope_slot_from_kv(0, mpkt.new_pos0, stream);
      (void)cudaStreamSynchronize(stream);
    }
#endif
    record_slot_tokens(0, out_tokens, n_comm);
    const uint64_t rds = static_cast<uint64_t>(std::max<int32_t>(1, mpkt.rounds_executed));
    if (use_warppda_graph) {
      graph_captured_any = true;
      wave8_streamk_gemm_dispatches += rds * graph_verify_streamk_per_round;
      wave8_pdl_attn_dispatches     += rds * graph_verify_pdl_per_round;
    }
    wave8_warp_pda_spliced_tokens += static_cast<uint64_t>(mpkt.committed_forced);
    wave8_warp_pda_masked_steps   += static_cast<uint64_t>(mpkt.committed_stochastic);
    spec_rounds                   += rds;
    drafts_offered                += glimmer_hf_policy::compute_burst_drafts_offered(
                                         mpkt.rounds_executed, eff_k, eff_k + 1, mpkt.n_accepted);
    drafts_accepted               += static_cast<uint64_t>(mpkt.n_accepted);
    if (out_n_tokens) *out_n_tokens = n_comm;
    if (out_accepted) *out_accepted = mpkt.n_accepted;
    return out_tokens[n_comm - 1];
  }

  static inline bool env_parity_strict_enabled() noexcept {
    static const bool v = []() {
      const char* ev = std::getenv("NEUTR_PARITY_STRICT");
      return (ev != nullptr && std::atoi(ev) != 0);
    }();
    return v;
  }

  static inline int32_t strict_attn_splits(const glimmer_hw::GlimmerDeviceProfile& hw) noexcept {
    // Unify M=1 and tree/verify splits: 16 on sm_8x and >64-SM GPUs (5090/4090/3090), 8 on GB10.
    return (hw.sm_arch_tag < 90 || hw.num_sms > 64) ? 16 : 8;
  }


  // Forward/decode/verify methods defined out-of-line in `glimmer_flash_forward.cuh`:
  void enqueue_mlp_w4a16_w10(
      int32_t /*il*/,
      const glimmer_engine::GlimmerLayerWeights& L,
      int32_t M,
      bool /*dyn_a4*/,
      bool /*superluminal*/,
      bool use_w8_sk_m1,
      bool w8_is_capturing,
      const glimmer_streamk::GlimmerL2InversionPolicy* w8_l2_pol,
      const glimmer_hw::GlimmerDeviceProfile& hw,
      uint64_t& sk_cnt_out,
      cudaStream_t s,
      __half* pre_f16_opt = nullptr);

  void enqueue_mlp_w4a16(
      const glimmer_engine::GlimmerLayerWeights& L,
      int32_t M,
      bool use_w8_sk_m1,
      bool w8_is_capturing,
      const glimmer_streamk::GlimmerL2InversionPolicy* w8_l2_pol,
      uint64_t& sk_cnt_out,
      cudaStream_t s,
      __half* pre_f16_opt = nullptr);

  void enqueue_base_layers(
      int32_t              slot_id,
      const int32_t*       d_toks_in,
      bool                 embeds_already_in_dh,
      int32_t              M,
      const int32_t*       d_pos0,
      int32_t              pos0_host,
      bool                 capture_taps,
      bool                 stage_swa_for_spec,
      int32_t              n_splits_override,
      cudaStream_t         s,
      bool                 use_tree_mask = false,
      const uint64_t*      d_tree_mask = nullptr,
      const int32_t*       d_tree_depth = nullptr,
      bool                 async_stage_ctx_kv = false,
      bool                 defer_kivi2_commit = false,
      int32_t              tap_skip = 0
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
      , const glimmer_photon::GlimmerPhotonPassCtx* photon_ctx = nullptr
#endif
  );

  void enqueue_base_layers_batched(
      int32_t        B,
      const int32_t* d_toks_in,
      const int32_t* d_slot_ids,
      const int32_t* d_pos_ids,
      cudaStream_t   s);

  void enqueue_base_layers_mixed_batch(
      int32_t        M_tot,
      const int32_t* d_toks_packed,
      cudaStream_t   s);

  void enqueue_lm_head(
      const __nv_bfloat16* d_final_h,
      int32_t              M_lm,
      int32_t              slot_for_mask,
      bool                 materialize_logits,
      bool                 need_argmax,
      cudaStream_t         s,
      float*               out_logits_override = nullptr,
      int32_t*             out_argmax_override = nullptr,
      bool                 allow_hyperdrive_shortlist = false,
      const __half*        pre_x_f16 = nullptr,
      const int32_t*       d_draft_toks_opt = nullptr,
      cudaGraph_t          root_graph_opt = nullptr,
      const int32_t*       d_tree_parent_opt = nullptr);

  bool fetch_audit_once(glimmer_neutr::GlimmerNeutrAuditSnapshot* out) const;

  void check_graph_invalidation();

  int32_t run_decode_m1_slot0(int32_t tok, float* out_logits_or_null);

  int32_t run_decode_m1_slot0_sampled(
      int32_t tok, float temperature, float top_p, int32_t top_k, float min_p, uint64_t req_seed);

  void run_profile_m16_breakdown(int32_t anchor_tok, int32_t pos0);

  glimmer::GlimmerSpecRoundConfig make_spec_round_cfg(
      int32_t k_verify,
      int32_t max_rounds,
      int32_t max_out_tokens,
      float temperature,
      float top_p,
      int32_t top_k,
      float min_p,
      uint64_t seed,
      const int32_t* eos_ids_or_null,
      int32_t n_eos) const;
};
