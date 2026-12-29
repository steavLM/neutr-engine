// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/glimmer/strata_glimmer_tp.cuh (inside namespace glimmer_tp).
// =============================================================================
// 9. Per-Rank State & Full Multi-GPU GlimmerTpEngine
// =============================================================================

struct TpLayerWeights {
  __nv_bfloat16*          d_input_ln_w      = nullptr;
  __nv_bfloat16*          d_post_attn_ln_w  = nullptr;
  __nv_bfloat16*          d_pre_ffn_ln_w    = nullptr;
  __nv_bfloat16*          d_post_ffn_ln_w   = nullptr;
  glimmer_tc::Nvfp4Matrix W_qkvg{};         // [2*q_dim_loc + 256, 6656]
  glimmer_tc::Nvfp4Matrix W_o{};            // [6656, q_dim_loc]
  glimmer_tc::Nvfp4Matrix W_gateup{};       // [2*I_loc, 6656]
  glimmer_tc::Nvfp4Matrix W_down{};         // [6656, I_loc]
  float                   gateup_input_scale = 0.0f;
  float                   down_input_scale   = 0.0f;
};

struct TpGpuPrefixSlot {
  int32_t seq_len      = 0;
  size_t  swa_bytes    = 0;
  size_t  global_bytes = 0;
  void*   d_swa        = nullptr;
  void*   d_global     = nullptr;

  void free_gpu(int32_t dev_id) {
    if (d_swa || d_global) (void)cudaSetDevice(dev_id);
    if (d_swa)    { cudaFree(d_swa);    d_swa = nullptr; }
    if (d_global) { cudaFree(d_global); d_global = nullptr; }
    seq_len = 0;
    swa_bytes = global_bytes = 0;
  }
};

struct TpVerifyGraphKey {
  int32_t         M               = 0;
  bool            is_tree         = false;
  bool            need_logits     = false;
  bool            capture_taps    = false;
  bool            apply_softcap   = false;
  const int32_t*  d_verify_tokens = nullptr;
  const int32_t*  d_pos0          = nullptr;
  const uint64_t* d_tree_mask     = nullptr;
  const int32_t*  d_tree_depth    = nullptr;
  int32_t*        d_verify_argmax = nullptr;
  float*          d_verify_logits = nullptr;
  float*          d_df2_taps      = nullptr;

  bool operator==(const TpVerifyGraphKey& o) const noexcept {
    return M == o.M && is_tree == o.is_tree && need_logits == o.need_logits &&
           capture_taps == o.capture_taps && apply_softcap == o.apply_softcap &&
           d_verify_tokens == o.d_verify_tokens &&
           d_pos0 == o.d_pos0 && d_tree_mask == o.d_tree_mask &&
           d_tree_depth == o.d_tree_depth && d_verify_argmax == o.d_verify_argmax &&
           d_verify_logits == o.d_verify_logits && d_df2_taps == o.d_df2_taps;
  }
};

struct TpM1GraphKey {
  bool     capture_taps    = false;
  bool     apply_softcap   = false;
  float*   r0_df2_taps_opt = nullptr;
  int32_t* r0_dst_argmax   = nullptr;
  float*   r0_dst_avals    = nullptr;

  bool operator==(const TpM1GraphKey& o) const noexcept {
    return capture_taps == o.capture_taps && apply_softcap == o.apply_softcap &&
           r0_df2_taps_opt == o.r0_df2_taps_opt &&
           r0_dst_argmax == o.r0_dst_argmax && r0_dst_avals == o.r0_dst_avals;
  }
};

struct TpBatchGraphKey {
  int32_t  B               = 0;
  bool     capture_taps    = false;
  bool     apply_softcap   = false;
  float*   r0_df2_taps_opt = nullptr;
  int32_t* r0_dst_argmax   = nullptr;
  float*   r0_dst_avals    = nullptr;

  bool operator==(const TpBatchGraphKey& o) const noexcept {
    return B == o.B && capture_taps == o.capture_taps && apply_softcap == o.apply_softcap &&
           r0_df2_taps_opt == o.r0_df2_taps_opt &&
           r0_dst_argmax == o.r0_dst_argmax && r0_dst_avals == o.r0_dst_avals;
  }
};

struct TpRankState {
  int32_t      rank           = 0;
  int32_t      dev_id         = 0;
  int32_t      sm_count       = 48;
  int32_t      hq_local       = 16;
  int32_t      kv_head_global = 0;
  int32_t      q_dim_loc      = 2048;
  int32_t      qkvg_dim_loc   = 4352;
  int32_t      inter_loc      = 9984;
  int32_t      v_offset       = 0;
  int32_t      v_local        = 101024;

  cudaStream_t stream         = nullptr;
  strata::locality_domain::ProcessSmQuotaPartitioner sm_quota{};
  bool         owns_stream    = true;
  bool         owns_embed     = true;
  size_t       weight_vram    = 0;
  size_t       scratch_vram   = 0;

  // Weights
  glimmer_tc::Nvfp4EmbedTable embed_tokens{};
  glimmer_tc::Nvfp4Matrix     W_lm{};
  __nv_bfloat16*              d_norms_arena  = nullptr;
  __nv_bfloat16*              d_final_norm_w = nullptr;
  TpLayerWeights              layers[kTpNumLayers]{};

  // 1-KV-Head KV Cache & Workspaces
  GlimmerTpHybridKVCache                 kv;
  GlimmerTpAttnWorkspace                 attn_ws;
  glimmer_tma::W4A16Workspace            tma_f16_ws{};
  glimmer_mixed::GlimmerRaggedBatchDesc  tree_desc;
  GlimmerTpMixedAttnWorkspace            tree_attn_ws;
  glimmer_mixed::GlimmerRaggedBatchDesc  batch_desc;
  GlimmerTpMixedAttnWorkspace            batch_attn_ws;
  TpBF16TokenKV*                         d_spec_swa_stage = nullptr;  // [39 * 512]

  // Wave 8/10 Stream-K M=1 + PDL Stage-3 + FusedArgmaxLMHead Workspaces
  glimmer_streamk::StreamKWorkspace          streamk_ws{};
  glimmer_streamk::GlimmerL2InversionPolicy  l2_policy{};
  float*                                     d_pdl_oproj_sumsq = nullptr;  // [512 * 104]
  glimmer_lmhead_fused::FusedArgmaxWorkspace fused_lm_ws{};

  // Scratch buffers
  int32_t*       d_tok_ids         = nullptr;  // [kTpPrefillChunk]
  int32_t*       d_pos0_scalar     = nullptr;  // [1]
  int32_t*       d_slot_ids_batch  = nullptr;  // [kTpMaxSlots]
  int32_t*       d_pos_ids_batch   = nullptr;  // [kTpMaxSlots]
  int32_t*       d_n_commit_batch  = nullptr;  // [kTpMaxSlots]
  uint64_t*      d_tree_mask_loc   = nullptr;  // [kTpMaxTreeNodes]
  int32_t*       d_tree_depth_loc  = nullptr;  // [kTpMaxTreeNodes]
  int32_t*       d_prev_pos0_loc   = nullptr;  // [1]
  int32_t*       d_n_comm_loc      = nullptr;  // [1]
  int32_t*       d_tree_idx_loc    = nullptr;  // [kTpMaxTreeNodes]

  __nv_bfloat16* d_h               = nullptr;  // [kTpPrefillChunk, 6656]
  __nv_bfloat16* d_x_norm          = nullptr;  // [kTpPrefillChunk, 6656]
  __nv_bfloat16* d_qkvg            = nullptr;  // [kTpPrefillChunk, qkvg_dim_loc]
  __nv_bfloat16* d_q_rot           = nullptr;  // [kTpPrefillChunk, q_dim_loc]
  __nv_bfloat16* d_attn_out        = nullptr;  // [kTpPrefillChunk, q_dim_loc]
  __nv_bfloat16* d_sub_out         = nullptr;  // [kTpPrefillChunk, 6656]
  float*         d_sub_out_f32     = nullptr;  // [kTpPrefillChunk, 6656] (pure FP32 partials!)
  float*         d_nccl_tmp_f32    = nullptr;  // [kTpPrefillChunk, 6656] (only if NCCL active)
  __nv_bfloat16* d_mlp_act_bf16    = nullptr;  // [kTpPrefillChunk, inter_loc]
  __nv_bfloat16* d_mlp_gateup_bf16 = nullptr;  // [kTpPrefillChunk, 2*inter_loc] (W4A16 only)
  float*         d_row_amax_local  = nullptr;  // [kTpPrefillChunk]
  float*         d_row_amax_global = nullptr;  // [kTpPrefillChunk]

  glimmer_tc::Nvfp4ActMatrix  act_h_nv{};      // [kTpPrefillChunk, 6656]
  glimmer_tc::Nvfp4ActMatrix  act_i_nv{};      // [kTpPrefillChunk, inter_loc, K_pad%256==0]
  glimmer_tc::LmHeadWorkspace lm_ws{};         // [512]
  int32_t*                    d_local_argmax_ids  = nullptr;  // [512]
  float*                      d_local_argmax_vals = nullptr;  // [512]
  float*                      d_logits_local = nullptr;       // [32, v_local]

  // Per-rank captured CUDA Graphs (M=1 decode + M<=64 verify + B<=64 batched decode!)
  cudaGraph_t     graph_m1     = nullptr;
  cudaGraphExec_t exec_m1      = nullptr;
  bool            m1_cap_taps  = false;
  cudaGraph_t     graph_verify[kTpVerifyGraphCacheSize]{};
  cudaGraphExec_t exec_verify[kTpVerifyGraphCacheSize]{};
  cudaGraph_t     graph_batch[kTpBatchGraphCacheSize]{};
  cudaGraphExec_t exec_batch[kTpBatchGraphCacheSize]{};

  // Immutable per-rank mirror of Rank 0's ORBS + Stage-3b snapshot (0 B GPU VRAM).
  ::neutr::orbital_tp::OrbitalStepSnapshot last_orbital_snapshot{};

  std::unordered_map<int32_t, TpGpuPrefixSlot> gpu_prefixes;

  void invalidate_graphs() {
    (void)cudaSetDevice(dev_id);
    if (exec_m1)  { cudaGraphExecDestroy(exec_m1);  exec_m1  = nullptr; }
    if (graph_m1) { cudaGraphDestroy(graph_m1);     graph_m1 = nullptr; }
    for (int32_t gi = 0; gi < kTpVerifyGraphCacheSize; ++gi) {
      if (exec_verify[gi])  { cudaGraphExecDestroy(exec_verify[gi]);  exec_verify[gi]  = nullptr; }
      if (graph_verify[gi]) { cudaGraphDestroy(graph_verify[gi]);     graph_verify[gi] = nullptr; }
    }
    for (int32_t gi = 0; gi < kTpBatchGraphCacheSize; ++gi) {
      if (exec_batch[gi])  { cudaGraphExecDestroy(exec_batch[gi]);  exec_batch[gi]  = nullptr; }
      if (graph_batch[gi]) { cudaGraphDestroy(graph_batch[gi]);     graph_batch[gi] = nullptr; }
    }
  }

  void destroy() {
    (void)cudaSetDevice(dev_id);
    if (stream) (void)cudaStreamSynchronize(stream);
    invalidate_graphs();
    for (auto& kvp : gpu_prefixes) kvp.second.free_gpu(dev_id);
    gpu_prefixes.clear();

    auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    cf(d_norms_arena);
    if (owns_embed) glimmer_tc::free_nvfp4_embed_table(&embed_tokens);
    else            embed_tokens = {};
    glimmer_tc::free_nvfp4_matrix(&W_lm);
    for (int32_t il = 0; il < kTpNumLayers; ++il) {
      glimmer_tc::free_nvfp4_matrix(&layers[il].W_qkvg);
      glimmer_tc::free_nvfp4_matrix(&layers[il].W_o);
      glimmer_tc::free_nvfp4_matrix(&layers[il].W_gateup);
      glimmer_tc::free_nvfp4_matrix(&layers[il].W_down);
    }

    glimmer_tma::free_w4a16_workspace(&tma_f16_ws);
    glimmer_streamk::free_streamk_workspace(&streamk_ws);
    glimmer_lmhead_fused::free_workspace(&fused_lm_ws);
    cf(d_pdl_oproj_sumsq);
    tree_attn_ws.destroy();
    tree_desc.destroy();
    batch_attn_ws.destroy();
    batch_desc.destroy();
    cf(d_spec_swa_stage);

    glimmer_tc::free_nvfp4_act(&act_h_nv);
    glimmer_tc::free_nvfp4_act(&act_i_nv);
    glimmer_tc::free_lm_head_workspace(&lm_ws);

    cf(d_tok_ids); cf(d_pos0_scalar); cf(d_slot_ids_batch); cf(d_pos_ids_batch);
    cf(d_n_commit_batch); cf(d_tree_mask_loc); cf(d_tree_depth_loc);
    cf(d_prev_pos0_loc); cf(d_n_comm_loc); cf(d_tree_idx_loc);
    cf(d_h); cf(d_x_norm); cf(d_qkvg); cf(d_q_rot); cf(d_attn_out);
    cf(d_sub_out); cf(d_sub_out_f32); cf(d_nccl_tmp_f32);
    cf(d_mlp_act_bf16); cf(d_mlp_gateup_bf16);
    cf(d_row_amax_local); cf(d_row_amax_global);
    cf(d_local_argmax_ids); cf(d_local_argmax_vals); cf(d_logits_local);

    attn_ws.destroy();
    kv.destroy();
    if (sm_quota.active) {
      // NEW-P2-4: Clear non-sticky per-rank SM-quota override on teardown!
      glimmer_hw::set_sm_quota_override(dev_id, 0);
    }
    if (sm_quota.active && sm_quota.owns_stream) {
      stream      = nullptr;
      owns_stream = false;
      sm_quota.destroy();
    } else {
      if (owns_stream && stream) { cudaStreamDestroy(stream); stream = nullptr; }
      sm_quota.destroy();
    }
  }
};

struct GlimmerTpEngine {
  int32_t                    tp_size        = 1;
  int32_t                    dev_ids[kMaxTp]{};
  GlimmerConfig              cfg{};
  int32_t                    max_ctx        = 8192;
  int32_t                    max_slots      = 1;
  uint32_t                   flags          = 0;
  uint64_t                   wave8_flags    = GLIMMER_W8_LOSSLESS_MASK;
  glimmer_tc::PrecisionMode  precision_mode = glimmer_tc::PrecisionMode::MODELOPT_MIXED;
  glimmer_tc::ActQuantMode   act_quant_mode = glimmer_tc::ActQuantMode::STATIC_INPUT_SCALE;
  bool                       deterministic  = false;
  bool                       use_graphs     = true;
  bool                       local_dyn_a4   = false;  // env NEUTR_TP_LOCAL_DYN_A4=1 ablation
  bool                       graph_captured = false;
  bool                       initialized    = false;

  GlimmerTpComm              comm;
  GlimmerTpWorkerPool        pool;
  TpRankState                ranks[kMaxTp];
  TpM1GraphKey               m1_graph_key{};
  bool                       m1_graph_valid              = false;
  uint64_t                   m1_graph_streamk_per_launch = 0ULL;
  uint64_t                   m1_graph_pdl_per_launch     = 0ULL;
  TpVerifyGraphKey           verify_graph_keys[kTpVerifyGraphCacheSize]{};
  bool                       verify_graph_valid[kTpVerifyGraphCacheSize]{};
  uint64_t                   verify_graph_lru[kTpVerifyGraphCacheSize]{};
  uint64_t                   verify_graph_tick = 0ULL;
  TpBatchGraphKey            batch_graph_keys[kTpBatchGraphCacheSize]{};
  bool                       batch_graph_valid[kTpBatchGraphCacheSize]{};
  uint64_t                   batch_graph_lru[kTpBatchGraphCacheSize]{};
  uint64_t                   batch_graph_tick  = 0ULL;
  int32_t                    last_batch_graph_B = 0;

  std::atomic<uint64_t>      streamk_dispatches{0ULL};
  std::atomic<uint64_t>      pdl_attn_dispatches{0ULL};
  uint64_t                   orbital_step_epoch = 0ULL;

  // Rank 0 snapshots the 576 B ORBS frame once, builds deterministic sorted
  // Stage-3b PhotonRefreshSpans, mirrors the immutable 1664 B OrbitalStepSnapshot
  // to ranks 1..tp-1, and verifies cross-rank agreement (fails closed on mismatch).
  bool broadcast_orbital_snapshot(
      const ::neutr::orbital_tp::OrbitalForcedFrame* r0_entry,
      int32_t                                        slot_id,
      uint64_t                                       tier_commit_hash,
      int32_t                                        l1_shift,
      int32_t                                        l1_tokens,
      int32_t                                        pad_left,
      int32_t                                        pad_right,
      int32_t                                        comp_end,
      int32_t                                        max_coalesce_len,
      int32_t                                        max_total_tokens,
      ::neutr::orbital_tp::OrbitalStepSnapshot*      out_r0_snap_opt = nullptr) {
    namespace otp = ::neutr::orbital_tp;
    if (tp_size <= 0 || tp_size > kMaxTp) return false;
    const uint64_t epoch = ++orbital_step_epoch;
    otp::OrbitalStepSnapshot snap{};
    const otp::OrbitalStatus st = otp::snapshot_orbital_ring_entry(
        r0_entry, slot_id, tier_commit_hash, epoch, &snap);
    if (st == otp::STATUS_OK && comp_end > 0) {
      snap.span_count = otp::build_photon_refresh_spans(
          snap.frame, l1_shift, l1_tokens, pad_left, pad_right,
          comp_end, max_coalesce_len, max_total_tokens,
          snap.spans, otp::kMaxBroadcastSpans);
      otp::finalize_snapshot_checksums(&snap);
    }

    uint32_t r_seq[kMaxTp]{};
    uint32_t r_ck[kMaxTp]{};
    uint32_t r_sp[kMaxTp]{};
    bool all_ok = true;
    const int32_t max_span_end = (comp_end > 0) ? comp_end : std::numeric_limits<int32_t>::max();
    for (int32_t r = 0; r < tp_size; ++r) {
      ranks[r].last_orbital_snapshot = snap;
      const bool ok = otp::validate_broadcast_snapshot(
          ranks[r].last_orbital_snapshot, slot_id, tier_commit_hash, epoch, max_span_end);
      if (!ok) all_ok = false;
      r_seq[r] = ok ? ranks[r].last_orbital_snapshot.rank0_seq_gen : otp::kInvalidSeqGen;
      r_ck[r]  = ok ? ranks[r].last_orbital_snapshot.frame.checksum_xor : otp::kInvalidChecksum;
      r_sp[r]  = ok ? ranks[r].last_orbital_snapshot.span_checksum_xor : otp::kInvalidSpanChecksum;
    }
    const bool agree = all_ok && otp::verify_rank_agreement(r_seq, r_ck, r_sp, tp_size);
    if (!agree) {
      for (int32_t r = 0; r < tp_size; ++r) {
        std::memset(&ranks[r].last_orbital_snapshot, 0, sizeof(ranks[r].last_orbital_snapshot));
      }
      if (out_r0_snap_opt) std::memset(out_r0_snap_opt, 0, sizeof(*out_r0_snap_opt));
      return false;
    }
    if (out_r0_snap_opt) *out_r0_snap_opt = ranks[0].last_orbital_snapshot;
    return true;
  }

  // Dynamic SM-clamped GEMM helpers (uses full 170 SMs / 340 CTAs on RTX 5090!)
  static inline int32_t clamp_ctas(int32_t target, int32_t n_tiles) {
    return std::max<int32_t>(1, std::min<int32_t>(target, std::max<int32_t>(1, n_tiles)));
  }

  static inline void tp_gemm_w4a16(
      const TpRankState& r,
      const glimmer_tc::Nvfp4Matrix& W,
      const __nv_bfloat16* x_bf16,
      int32_t M,
      glimmer_tma::W4A16Workspace* ws,
      __nv_bfloat16* y_bf16,
      float* y_f32,
      cudaStream_t s,
      const __half* pre_f16) {
    (void)r;
    glimmer_tma::gemm_nvfp4_w4a16_best(
        W, (M == 1 && pre_f16 != nullptr) ? nullptr : x_bf16,
        M, ws, y_bf16, y_f32, s, 1.0f, pre_f16);
  }

  static inline void tp_fused_gate_up_swiglu(
      const TpRankState& r,
      const glimmer_tc::Nvfp4Matrix& W_gu,
      const glimmer_tc::Nvfp4ActMatrix& x_nv,
      int32_t M,
      float dn_s2,
      glimmer_tc::Nvfp4ActMatrix h_nv_out,
      __nv_bfloat16* h_bf16_out,
      cudaStream_t s) {
    glimmer_tma::fused_gate_up_swiglu_best(
        W_gu, x_nv, M, dn_s2, h_nv_out, h_bf16_out, s,
        r.streamk_ws.d_partials, r.streamk_ws.cap_floats);
  }

  static inline void tp_gemm_w4a4_down(
      const TpRankState& r,
      const glimmer_tc::Nvfp4Matrix& W_dn,
      const glimmer_tc::Nvfp4ActMatrix& x_nv,
      int32_t M,
      __nv_bfloat16* y_bf16,
      float* y_f32,
      cudaStream_t s) {
    (void)r;
    glimmer_tma::gemm_nvfp4_w4a4_fast(W_dn, x_nv, M, y_bf16, y_f32, s, 1.0f);
  }

  // Helper to dispatch templated 1-KV-head attention on HQ_LOCAL in {16, 8, 4}
  template <typename Fn>
  static inline void dispatch_hq(int32_t hq_local, Fn&& fn) {
    if (hq_local == 16)      fn(std::integral_constant<int32_t, 16>{});
    else if (hq_local == 8)  fn(std::integral_constant<int32_t, 8>{});
    else                     fn(std::integral_constant<int32_t, 4>{});
  }

  bool is_tap_layer(int32_t il, int32_t& out_tap_idx) const noexcept {
    for (int32_t t = 0; t < cfg.dflash.n_taps && t < GLIMMER_MAX_DFLASH_TAPS; ++t) {
      if (cfg.dflash.target_layer_ids[t] == il) {
        out_tap_idx = t;
        return true;
      }
    }
    return false;
  }

  // ---------------------------------------------------------------------------
  // Initialization: Load Once, Zero-Requant Slice & Parallel Upload Across GPUs
  // ---------------------------------------------------------------------------
  bool init(
      const char* model_dir,
      const GlimmerConfig& model_cfg,
      int32_t in_max_ctx,
      int32_t in_max_slots,
      uint32_t in_flags,
      int32_t in_tp_size,
      const int32_t* in_devs,
      cudaStream_t r0_stream,
      const glimmer_tc::Nvfp4EmbedTable* r0_borrowed_embed,
      glimmer_tc::Nvfp4Matrix* out_r0_full_lm_for_dflash_or_null) {
    destroy();
    if (in_tp_size != 2 && in_tp_size != 4 && in_tp_size != 8) return false;
    int ngpu = 0;
    if (cudaGetDeviceCount(&ngpu) != cudaSuccess || ngpu < in_tp_size) {
      std::fprintf(stderr, "[glimmer-tp] Requested TP=%d but only %d CUDA GPUs visible\n",
                   in_tp_size, ngpu);
      return false;
    }

    tp_size        = in_tp_size;
    cfg            = model_cfg;
    max_ctx        = in_max_ctx;
    max_slots      = in_max_slots;
    flags          = in_flags;
    precision_mode = (in_flags & GLIMMER_FLAG_NVFP4_W4A4_MLP)
                         ? glimmer_tc::PrecisionMode::MODELOPT_MIXED
                         : glimmer_tc::PrecisionMode::W4A16;
    act_quant_mode = (in_flags & GLIMMER_FLAG_DYNAMIC_A4_MLP)
                         ? glimmer_tc::ActQuantMode::DYNAMIC_PER_TOKEN
                         : glimmer_tc::ActQuantMode::STATIC_INPUT_SCALE;
    deterministic  = (in_flags & GLIMMER_FLAG_DETERMINISTIC) != 0u;
    use_graphs     = (in_flags & GLIMMER_FLAG_NO_GRAPHS) == 0u;
    if (const char* ev = std::getenv("NEUTR_TP_LOCAL_DYN_A4")) {
      local_dyn_a4 = (std::atoi(ev) != 0);
    }

    for (int32_t r = 0; r < tp_size; ++r) {
      dev_ids[r] = (in_devs != nullptr) ? in_devs[r] : r;
      if (dev_ids[r] < 0 || dev_ids[r] >= ngpu) return false;
      for (int32_t j = 0; j < r; ++j) {
        if (dev_ids[j] == dev_ids[r]) return false;
      }
    }

    // P0-B Guard: warp-level mma.sync.m16n8k64 NVFP4 is sm_12x ONLY (non-sm_12x -> W4A16 strict 0.0 KL)
    bool all_sm12x_fp4 = true;
    for (int32_t r = 0; r < tp_size; ++r) {
      if (!glimmer_hw::glimmer_device_profile(dev_ids[r]).has_sm12x_fp4_mma) {
        all_sm12x_fp4 = false;
        break;
      }
    }
    if (!all_sm12x_fp4 && precision_mode != glimmer_tc::PrecisionMode::W4A16) {
      const auto& p0 = glimmer_hw::glimmer_device_profile(dev_ids[0]);
      std::fprintf(stderr,
                   "[glimmer-tp] Arch cc %d.%d lacks warp mma.sync.m16n8k64 NVFP4; auto-selecting W4A16 FP16-TC (strict 0.0 KL)\n",
                   p0.major, p0.minor);
      precision_mode = glimmer_tc::PrecisionMode::W4A16;
    }

    if (!comm.init(tp_size, dev_ids)) {
      std::fprintf(stderr, "[glimmer-tp] Failed initializing TP comm mesh (TP=%d)\n", tp_size);
      destroy();
      return false;
    }

    // Configure exact sharding geometry per rank
    const int32_t total_v_tiles = kTpVocab / 16;  // 12628
    const int32_t base_v_tiles  = total_v_tiles / tp_size;
    const int32_t rem_v_tiles   = total_v_tiles % tp_size;
    int32_t v_cur = 0;

    for (int32_t r = 0; r < tp_size; ++r) {
      auto& rk = ranks[r];
      rk.rank           = r;
      rk.dev_id         = dev_ids[r];
      const int32_t phys_sms = glimmer_hw::glimmer_device_profile(rk.dev_id).num_sms;
      rk.sm_count       = glimmer_hw::glimmer_device_profile(rk.dev_id).effective_sms();
      rk.hq_local       = GLIMMER_NUM_HEADS / tp_size;      // 16 / 8 / 4
      rk.kv_head_global = (r * GLIMMER_NUM_KV_HEADS) / tp_size;  // 0 or 1
      rk.q_dim_loc      = rk.hq_local * kTpHd;              // 2048 / 1024 / 512
      rk.qkvg_dim_loc   = 2 * rk.q_dim_loc + 2 * kTpHd;     // 4352 / 2304 / 1280
      rk.inter_loc      = kTpInter / tp_size;               // 9984 / 4992 / 2496
      const int32_t my_vt = base_v_tiles + ((r < rem_v_tiles) ? 1 : 0);
      rk.v_offset       = v_cur;
      rk.v_local        = my_vt * 16;
      v_cur            += rk.v_local;

      (void)cudaSetDevice(rk.dev_id);
      if (r == 0 && r0_stream != nullptr) {
        rk.stream      = r0_stream;
        rk.owns_stream = false;
      } else {
        // P1-7 / NEW-P2-4: Bind non-rank-0 TP worker streams to Green Context SM quota when configured!
        if (rk.sm_quota.try_init_from_env(&rk.stream, rk.dev_id) && rk.sm_quota.active) {
          rk.sm_count = rk.sm_quota.effective_sms(phys_sms);
          glimmer_hw::set_sm_quota_override(rk.dev_id, rk.sm_count);
          rk.owns_stream = true;
        } else {
          if (cudaStreamCreateWithFlags(&rk.stream, cudaStreamNonBlocking) != cudaSuccess) {
            destroy();
            return false;
          }
          rk.owns_stream = true;
        }
      }
      // Pre-warm ALL TMA & TC opt-in SMEM attributes (BOTH OBF=true & OBF=false) on this GPU!
      tp_prewarm_optin_smem_for_current_device();
    }

    pool.start(tp_size, dev_ids);

    // Open safetensors ONCE and stream weights to all GPUs in parallel!
    const bool use_odirect = (flags & GLIMMER_FLAG_ODIRECT_LOAD) != 0u;
    glimmer::SafetensorsStore base_st;
    if (!base_st.open(model_dir, use_odirect)) {
      std::fprintf(stderr, "[glimmer-tp] Failed opening safetensors in %s\n", model_dir);
      destroy();
      return false;
    }

    auto acquire = [&](const glimmer::StTensorView& tv, std::vector<uint8_t>& buf) -> const uint8_t* {
      if (tv.ptr != nullptr) return tv.ptr;
      buf.resize(static_cast<size_t>(tv.nbytes));
      if (!base_st.read_tensor(tv, buf.data(), buf.size())) return nullptr;
      return buf.data();
    };
    std::vector<uint8_t> stg_w[4], stg_s[4];

    // 1. Embeddings (borrow on Rank 0 if caller already uploaded; upload on Ranks 1..W-1)
    {
      glimmer::Nvfp4TensorSpec emb_sp{};
      if (!base_st.find_nvfp4("model.language_model.embed_tokens", &emb_sp)) { destroy(); return false; }
      const uint8_t* hw = acquire(*emb_sp.weight, stg_w[0]);
      const uint8_t* hs = acquire(*emb_sp.weight_scale, stg_s[0]);
      if (!hw || !hs) { destroy(); return false; }

      std::atomic<bool> ok{true};
      pool.run_all([&](int32_t r) {
        auto& rk = ranks[r];
        if (r == 0 && r0_borrowed_embed != nullptr && r0_borrowed_embed->q_plane != nullptr) {
          rk.embed_tokens = *r0_borrowed_embed;
          rk.owns_embed   = false;
          return;
        }
        rk.owns_embed = true;
        if (glimmer_tc::upload_nvfp4_embed_table(
                hw, hs, emb_sp.scale_2, static_cast<int32_t>(emb_sp.rows),
                static_cast<int32_t>(emb_sp.cols), &rk.embed_tokens, rk.stream) != cudaSuccess) {
          ok.store(false);
          return;
        }
        rk.weight_vram += rk.embed_tokens.total_bytes();
      });
      if (!ok.load()) { destroy(); return false; }
    }

    // 2. Vocab-Parallel LM-Head (sharded in exact 16-row tiles with global row_id_map!)
    //    + optional full 202K copy on Rank 0 ONLY for DFlash-2 P6-Rescore-64!
    {
      glimmer::Nvfp4TensorSpec lm_sp{};
      if (!base_st.find_nvfp4("lm_head", &lm_sp)) { destroy(); return false; }
      const uint8_t* hw = acquire(*lm_sp.weight, stg_w[0]);
      const uint8_t* hs = acquire(*lm_sp.weight_scale, stg_s[0]);
      if (!hw || !hs) { destroy(); return false; }

      std::atomic<bool> ok{true};
      pool.run_all([&](int32_t r) {
        auto& rk = ranks[r];
        auto seg = slice_nvfp4_rows(hw, hs, kTpHidden, rk.v_offset, rk.v_local, lm_sp.scale_2, 0.0f);
        if (glimmer_tc::repack_single_nvfp4(
                seg.weight, seg.weight_scale, rk.v_local, kTpHidden, lm_sp.scale_2, 0.0f,
                /*allow_p6=*/true, /*is_w4a4=*/false, &rk.W_lm, rk.stream) != cudaSuccess) {
          ok.store(false);
          return;
        }
        // Populate exact global vocab ID map [v_offset .. v_offset + v_local - 1]
        std::vector<int32_t> h_ids(static_cast<size_t>(rk.v_local));
        for (int32_t i = 0; i < rk.v_local; ++i) h_ids[static_cast<size_t>(i)] = rk.v_offset + i;
        if (cudaMalloc(reinterpret_cast<void**>(&rk.W_lm.row_id_map), static_cast<size_t>(rk.v_local) * sizeof(int32_t)) != cudaSuccess ||
            cudaMemcpyAsync(rk.W_lm.row_id_map, h_ids.data(),
                            static_cast<size_t>(rk.v_local) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, rk.stream) != cudaSuccess ||
            cudaStreamSynchronize(rk.stream) != cudaSuccess) {
          ok.store(false);
          return;
        }
        rk.weight_vram += rk.W_lm.total_bytes();

        if (r == 0 && out_r0_full_lm_for_dflash_or_null != nullptr &&
            out_r0_full_lm_for_dflash_or_null->q_tiles == nullptr) {
          if (glimmer_tc::repack_single_nvfp4(
                  hw, hs, static_cast<int32_t>(lm_sp.rows), static_cast<int32_t>(lm_sp.cols),
                  lm_sp.scale_2, 0.0f, true, false, out_r0_full_lm_for_dflash_or_null, rk.stream) != cudaSuccess) {
            ok.store(false);
          }
        }
      });
      if (!ok.load()) { destroy(); return false; }
    }

    // 3. All 209 BF16 RMSNorm weights (replicated on every rank — only 2.65 MiB/GPU!)
    {
      const int32_t n_norms    = cfg.num_hidden_layers * 4 + 1;
      const size_t  norm_elems = static_cast<size_t>(kTpHidden);
      const size_t  arena_b    = static_cast<size_t>(n_norms) * norm_elems * sizeof(__nv_bfloat16);
      std::vector<uint16_t> h_norms(static_cast<size_t>(n_norms) * norm_elems, 0u);

      auto load_norm = [&](const std::string& key, int32_t slot) -> bool {
        const glimmer::StTensorView* tv = base_st.find(key);
        if (!tv || tv->dtype != glimmer::StDType::BF16 || tv->numel() != kTpHidden) return false;
        return base_st.read_tensor(*tv, h_norms.data() + static_cast<size_t>(slot) * norm_elems,
                                   norm_elems * sizeof(uint16_t));
      };
      for (int32_t il = 0; il < cfg.num_hidden_layers; ++il) {
        const std::string p = "model.language_model.layers." + std::to_string(il) + ".";
        if (!load_norm(p + "input_layernorm.weight",            il * 4 + 0) ||
            !load_norm(p + "post_attention_layernorm.weight",   il * 4 + 1) ||
            !load_norm(p + "pre_feedforward_layernorm.weight",  il * 4 + 2) ||
            !load_norm(p + "post_feedforward_layernorm.weight", il * 4 + 3)) {
          destroy();
          return false;
        }
      }
      if (!load_norm("model.language_model.norm.weight", cfg.num_hidden_layers * 4)) {
        destroy();
        return false;
      }

      std::atomic<bool> ok{true};
      pool.run_all([&](int32_t r) {
        auto& rk = ranks[r];
        if (cudaMalloc(reinterpret_cast<void**>(&rk.d_norms_arena), arena_b) != cudaSuccess ||
            cudaMemcpyAsync(rk.d_norms_arena, h_norms.data(), arena_b,
                            cudaMemcpyHostToDevice, rk.stream) != cudaSuccess ||
            cudaStreamSynchronize(rk.stream) != cudaSuccess) {
          ok.store(false);
          return;
        }
        rk.weight_vram += arena_b;
        for (int32_t il = 0; il < cfg.num_hidden_layers; ++il) {
          rk.layers[il].d_input_ln_w     = rk.d_norms_arena + static_cast<size_t>(il * 4 + 0) * norm_elems;
          rk.layers[il].d_post_attn_ln_w = rk.d_norms_arena + static_cast<size_t>(il * 4 + 1) * norm_elems;
          rk.layers[il].d_pre_ffn_ln_w   = rk.d_norms_arena + static_cast<size_t>(il * 4 + 2) * norm_elems;
          rk.layers[il].d_post_ffn_ln_w  = rk.d_norms_arena + static_cast<size_t>(il * 4 + 3) * norm_elems;
        }
        rk.d_final_norm_w = rk.d_norms_arena + static_cast<size_t>(cfg.num_hidden_layers * 4) * norm_elems;
      });
      if (!ok.load()) { destroy(); return false; }
    }

    // 4. Sharded 52 Dense Decoder Layers (ZERO re-quantization!)
    for (int32_t il = 0; il < cfg.num_hidden_layers; ++il) {
      const std::string p = "model.language_model.layers." + std::to_string(il) + ".";

      // 4a. Column-Parallel QKVGate [q_dim_loc, 128, 128, q_dim_loc]
      glimmer::Nvfp4TensorSpec q_sp{}, k_sp{}, v_sp{}, g_sp{};
      if (!base_st.find_nvfp4(p + "self_attn.q_proj", &q_sp) ||
          !base_st.find_nvfp4(p + "self_attn.k_proj", &k_sp) ||
          !base_st.find_nvfp4(p + "self_attn.v_proj", &v_sp) ||
          !base_st.find_nvfp4(p + "self_attn.gate_proj", &g_sp)) {
        destroy(); return false;
      }
      const uint8_t* qw = acquire(*q_sp.weight, stg_w[0]); const uint8_t* qs = acquire(*q_sp.weight_scale, stg_s[0]);
      const uint8_t* kw = acquire(*k_sp.weight, stg_w[1]); const uint8_t* ks = acquire(*k_sp.weight_scale, stg_s[1]);
      const uint8_t* vw = acquire(*v_sp.weight, stg_w[2]); const uint8_t* vs = acquire(*v_sp.weight_scale, stg_s[2]);
      const uint8_t* gw = acquire(*g_sp.weight, stg_w[3]); const uint8_t* gs = acquire(*g_sp.weight_scale, stg_s[3]);
      if (!qw || !qs || !kw || !ks || !vw || !vs || !gw || !gs) { destroy(); return false; }

      std::atomic<bool> ok{true};
      pool.run_all([&](int32_t r) {
        auto& rk = ranks[r];
        auto q_seg = slice_nvfp4_rows(qw, qs, kTpHidden, r * rk.q_dim_loc, rk.q_dim_loc, q_sp.scale_2, 0.0f);
        auto k_seg = slice_nvfp4_rows(kw, ks, kTpHidden, rk.kv_head_global * kTpHd, kTpHd, k_sp.scale_2, 0.0f);
        auto v_seg = slice_nvfp4_rows(vw, vs, kTpHidden, rk.kv_head_global * kTpHd, kTpHd, v_sp.scale_2, 0.0f);
        auto g_seg = slice_nvfp4_rows(gw, gs, kTpHidden, r * rk.q_dim_loc, rk.q_dim_loc, g_sp.scale_2, 0.0f);
        if (glimmer_tc::repack_qkv_gate_slab(q_seg, k_seg, v_seg, g_seg, kTpHidden,
                                             /*allow_p6=*/true, &rk.layers[il].W_qkvg, rk.stream) != cudaSuccess) {
          ok.store(false);
        }
      });
      if (!ok.load()) { destroy(); return false; }

      // 4b. Row-Parallel O-Proj [6656, q_dim_loc] (column-sliced!)
      glimmer::Nvfp4TensorSpec o_sp{};
      if (!base_st.find_nvfp4(p + "self_attn.o_proj", &o_sp)) { destroy(); return false; }
      const uint8_t* ow = acquire(*o_sp.weight, stg_w[0]);
      const uint8_t* os = acquire(*o_sp.weight_scale, stg_s[0]);
      if (!ow || !os) { destroy(); return false; }

      pool.run_all([&](int32_t r) {
        auto& rk = ranks[r];
        std::vector<uint8_t> sub_w, sub_s;
        slice_nvfp4_cols(ow, os, static_cast<int32_t>(o_sp.rows), static_cast<int32_t>(o_sp.cols),
                         r * rk.q_dim_loc, rk.q_dim_loc, sub_w, sub_s);
        if (glimmer_tc::repack_single_nvfp4(
                sub_w.data(), sub_s.data(), static_cast<int32_t>(o_sp.rows), rk.q_dim_loc,
                o_sp.scale_2, 0.0f, /*allow_p6=*/true, /*is_w4a4=*/false,
                &rk.layers[il].W_o, rk.stream) != cudaSuccess) {
          ok.store(false);
        }
      });
      if (!ok.load()) { destroy(); return false; }

      // 4c. Column-Parallel GateUp [2*I_loc, 6656]
      glimmer::Nvfp4TensorSpec mg_sp{}, mu_sp{};
      if (!base_st.find_nvfp4(p + "mlp.gate_proj", &mg_sp) ||
          !base_st.find_nvfp4(p + "mlp.up_proj", &mu_sp)) {
        destroy(); return false;
      }
      const uint8_t* mgw = acquire(*mg_sp.weight, stg_w[0]); const uint8_t* mgs = acquire(*mg_sp.weight_scale, stg_s[0]);
      const uint8_t* muw = acquire(*mu_sp.weight, stg_w[1]); const uint8_t* mus = acquire(*mu_sp.weight_scale, stg_s[1]);
      if (!mgw || !mgs || !muw || !mus) { destroy(); return false; }

      pool.run_all([&](int32_t r) {
        auto& rk = ranks[r];
        auto mg_seg = slice_nvfp4_rows(mgw, mgs, kTpHidden, r * rk.inter_loc, rk.inter_loc, mg_sp.scale_2, mg_sp.act_scale);
        auto mu_seg = slice_nvfp4_rows(muw, mus, kTpHidden, r * rk.inter_loc, rk.inter_loc, mu_sp.scale_2, mu_sp.act_scale);
        if (glimmer_tc::repack_gate_up_slab(mg_seg, mu_seg, kTpHidden,
                                            /*allow_p6=*/true, &rk.layers[il].W_gateup, rk.stream) != cudaSuccess) {
          ok.store(false);
        }
        rk.layers[il].gateup_input_scale = mg_sp.has_input_scale ? mg_sp.act_scale : 0.0f;
      });
      if (!ok.load()) { destroy(); return false; }

      // 4d. Row-Parallel Down-Proj [6656, I_loc] (column-sliced!)
      glimmer::Nvfp4TensorSpec md_sp{};
      if (!base_st.find_nvfp4(p + "mlp.down_proj", &md_sp)) { destroy(); return false; }
      const uint8_t* dw = acquire(*md_sp.weight, stg_w[0]);
      const uint8_t* ds = acquire(*md_sp.weight_scale, stg_s[0]);
      if (!dw || !ds) { destroy(); return false; }

      pool.run_all([&](int32_t r) {
        auto& rk = ranks[r];
        std::vector<uint8_t> sub_w, sub_s;
        slice_nvfp4_cols(dw, ds, static_cast<int32_t>(md_sp.rows), static_cast<int32_t>(md_sp.cols),
                         r * rk.inter_loc, rk.inter_loc, sub_w, sub_s);
        if (glimmer_tc::repack_single_nvfp4(
                sub_w.data(), sub_s.data(), static_cast<int32_t>(md_sp.rows), rk.inter_loc,
                md_sp.scale_2, md_sp.act_scale, /*allow_p6=*/true, /*is_w4a4=*/true,
                &rk.layers[il].W_down, rk.stream) != cudaSuccess) {
          ok.store(false);
        }
        rk.layers[il].down_input_scale = md_sp.has_input_scale ? md_sp.act_scale : 0.0f;
        rk.weight_vram += rk.layers[il].W_qkvg.total_bytes() + rk.layers[il].W_o.total_bytes() +
                          rk.layers[il].W_gateup.total_bytes() + rk.layers[il].W_down.total_bytes();
      });
      if (!ok.load()) { destroy(); return false; }
    }

    base_st.evict_page_cache();
    base_st.close();
    for (int i = 0; i < 4; ++i) {
      stg_w[i].clear(); stg_w[i].shrink_to_fit();
      stg_s[i].clear(); stg_s[i].shrink_to_fit();
    }

    // 5. Initialize Per-Rank 1-KV-Head Hybrid KV Cache + Scratch Arenas
    {
      uint64_t vmm_max_mib = 24576ULL;
      if (const char* ev = std::getenv("STRATA_VMM_KV_MAX_MIB")) {
        const long long v = std::atoll(ev);
        if (v >= 512) vmm_max_mib = static_cast<uint64_t>(v);
      }
      uint64_t vmm_warm_mib = 64ULL;
      if (const char* ev = std::getenv("STRATA_VMM_KV_WARM_MIB")) {
        const long long v = std::atoll(ev);
        if (v >= 16) vmm_warm_mib = static_cast<uint64_t>(v);
      }

      std::atomic<bool> ok{true};
      pool.run_all([&](int32_t r) {
        auto& rk = ranks[r];
        glimmer_attn::GlimmerKVConfig kvc{};
        kvc.max_slots            = max_slots;
        kvc.max_global_ctx       = max_ctx;
        kvc.global_mode          = (flags & GLIMMER_FLAG_NVFP4_GLOBAL_KV)
                                       ? glimmer_attn::GlobalKVMode::NVFP4_UNIT
                                       : glimmer_attn::GlobalKVMode::BF16_DEBUG;
        kvc.use_vmm              = (flags & GLIMMER_FLAG_VMM_KV) != 0u;
        kvc.vmm_max_bytes        = vmm_max_mib << 20;
        kvc.vmm_warm_cache_bytes = vmm_warm_mib << 20;
        kvc.device_id            = rk.dev_id;
        kvc.num_swa_layers       = kTpNumSwaLayers;
        kvc.num_global_layers    = kTpNumGlobalLayers;

        auto alloc_sc = [&](auto*& ptr, size_t nbytes) -> bool {
          if (cudaMalloc(reinterpret_cast<void**>(&ptr), nbytes) != cudaSuccess) return false;
          rk.scratch_vram += nbytes;
          return true;
        };
        const size_t M_ch = static_cast<size_t>(kTpPrefillChunk);
        const size_t swa_st_b = static_cast<size_t>(kTpNumSwaLayers) * kTpMaxBatchSpec * sizeof(TpBF16TokenKV);
        constexpr size_t kTpSkMaxFloats = 4ULL * 104ULL * 12ULL * 64ULL;  // ~1.22 MiB/GPU for M=1 Stream-K
        const size_t pdl_ss_b =
            static_cast<size_t>(kTpMaxBatchSpec) * glimmer_pdl_attn::kNormChunksHidden * sizeof(float);

        if (!rk.kv.init(kvc) ||
            !rk.attn_ws.init(rk.hq_local, std::max<int32_t>(max_slots, kTpMaxGraphM), kTpPrefillChunk) ||
            !alloc_sc(rk.d_spec_swa_stage, swa_st_b) ||
            glimmer_tma::alloc_w4a16_workspace(kTpMaxGraphM, std::max<int32_t>(kTpHidden, rk.inter_loc), &rk.tma_f16_ws) != cudaSuccess ||
            glimmer_streamk::alloc_streamk_workspace(kTpSkMaxFloats, &rk.streamk_ws) != cudaSuccess ||
            !alloc_sc(rk.d_pdl_oproj_sumsq, pdl_ss_b) ||
            glimmer_lmhead_fused::alloc_workspace(&rk.fused_lm_ws, kTpMaxGraphM, kTpHidden,
                                                  glimmer_lmhead_fused::kMaxVBlocks, rk.dev_id) != cudaSuccess ||
            !rk.tree_desc.init(kTpMaxTreeNodes, 128, kTpMaxTreeNodes, 1024, 16) ||
            !rk.tree_attn_ws.init(rk.hq_local, kTpMaxTreeNodes, 1024) ||
            !rk.batch_desc.init(kTpMaxBatchSpec, 256, kTpMaxBatchSpec, 4096, 16) ||
            !rk.batch_attn_ws.init(rk.hq_local, kTpMaxBatchSpec, 4096) ||
            !alloc_sc(rk.d_tok_ids, M_ch * sizeof(int32_t)) ||
            !alloc_sc(rk.d_pos0_scalar, sizeof(int32_t)) ||
            !alloc_sc(rk.d_slot_ids_batch, static_cast<size_t>(kTpMaxSlots) * sizeof(int32_t)) ||
            !alloc_sc(rk.d_pos_ids_batch, static_cast<size_t>(kTpMaxSlots) * sizeof(int32_t)) ||
            !alloc_sc(rk.d_n_commit_batch, static_cast<size_t>(kTpMaxSlots) * sizeof(int32_t)) ||
            !alloc_sc(rk.d_tree_mask_loc, static_cast<size_t>(kTpMaxTreeNodes) * sizeof(uint64_t)) ||
            !alloc_sc(rk.d_tree_depth_loc, static_cast<size_t>(kTpMaxTreeNodes) * sizeof(int32_t)) ||
            !alloc_sc(rk.d_prev_pos0_loc, sizeof(int32_t)) ||
            !alloc_sc(rk.d_n_comm_loc, sizeof(int32_t)) ||
            !alloc_sc(rk.d_tree_idx_loc, static_cast<size_t>(kTpMaxTreeNodes) * sizeof(int32_t)) ||
            !alloc_sc(rk.d_h, M_ch * kTpHidden * sizeof(__nv_bfloat16)) ||
            !alloc_sc(rk.d_x_norm, M_ch * kTpHidden * sizeof(__nv_bfloat16)) ||
            !alloc_sc(rk.d_qkvg, M_ch * static_cast<size_t>(rk.qkvg_dim_loc) * sizeof(__nv_bfloat16)) ||
            !alloc_sc(rk.d_q_rot, M_ch * static_cast<size_t>(rk.q_dim_loc) * sizeof(__nv_bfloat16)) ||
            !alloc_sc(rk.d_attn_out, M_ch * static_cast<size_t>(rk.q_dim_loc) * sizeof(__nv_bfloat16)) ||
            !alloc_sc(rk.d_sub_out, M_ch * kTpHidden * sizeof(__nv_bfloat16)) ||
            !alloc_sc(rk.d_sub_out_f32, M_ch * kTpHidden * sizeof(float)) ||
            !alloc_sc(rk.d_mlp_act_bf16, M_ch * static_cast<size_t>(rk.inter_loc) * sizeof(__nv_bfloat16)) ||
            !alloc_sc(rk.d_row_amax_local, M_ch * sizeof(float)) ||
            !alloc_sc(rk.d_row_amax_global, M_ch * sizeof(float)) ||
            !alloc_sc(rk.d_local_argmax_ids, static_cast<size_t>(kTpMaxBatchSpec) * sizeof(int32_t)) ||
            !alloc_sc(rk.d_local_argmax_vals, static_cast<size_t>(kTpMaxBatchSpec) * sizeof(float)) ||
            !alloc_sc(rk.d_logits_local, static_cast<size_t>(kTpLogitsChunk) * static_cast<size_t>(rk.v_local) * sizeof(float)) ||
            alloc_nvfp4_act_tp256(kTpPrefillChunk, kTpHidden, &rk.act_h_nv) != cudaSuccess ||
            alloc_nvfp4_act_tp256(kTpPrefillChunk, rk.inter_loc, &rk.act_i_nv) != cudaSuccess ||
            glimmer_tc::alloc_lm_head_workspace(kTpMaxBatchSpec, rk.v_local, 1, &rk.lm_ws) != cudaSuccess ||
            !rk.kv.ensure_slot_capacity(0, 16, rk.stream)) {
          ok.store(false);
          return;
        }
        rk.l2_policy.init(rk.dev_id);
        rk.l2_policy.register_region(
            glimmer_streamk::L2HotRegionKind::ACTIVATIONS, rk.d_h,
            static_cast<size_t>(kTpMaxGraphM) * kTpHidden * sizeof(__nv_bfloat16));
        rk.l2_policy.register_region(
            glimmer_streamk::L2HotRegionKind::SPLITK_PARTIAL_RING,
            rk.streamk_ws.d_partials, rk.streamk_ws.bytes());
        rk.l2_policy.recompute_admissions();
        rk.scratch_vram += rk.streamk_ws.bytes();
        rk.scratch_vram += static_cast<size_t>(rk.fused_lm_ws.max_v_blocks) * rk.fused_lm_ws.max_M * 5ull * sizeof(glimmer_lmhead_fused::ValIdx) +
                           static_cast<size_t>(rk.fused_lm_ws.max_M) * rk.fused_lm_ws.max_K * sizeof(__half);
        if (comm.mode == TP_TRANS_NCCL) {
          if (!alloc_sc(rk.d_nccl_tmp_f32, M_ch * kTpHidden * sizeof(float))) { ok.store(false); return; }
        }
        if (precision_mode == glimmer_tc::PrecisionMode::W4A16) {
          if (!alloc_sc(rk.d_mlp_gateup_bf16, M_ch * static_cast<size_t>(2 * rk.inter_loc) * sizeof(__nv_bfloat16))) {
            ok.store(false); return;
          }
        }
        rk.scratch_vram += static_cast<size_t>(rk.tma_f16_ws.cap_elems) * sizeof(__half);
        if (cudaStreamSynchronize(rk.stream) != cudaSuccess) ok.store(false);
      });
      if (!ok.load()) { destroy(); return false; }
    }

    initialized = true;
    const char* tr_str = (comm.mode == TP_TRANS_P2P_PUSH)   ? "P2P_PUSH"
                       : (comm.mode == TP_TRANS_PINNED_ZC)  ? (comm.sharp_l3_enabled ? "PINNED_ZC+SHARP_L3" : "PINNED_ZC")
                       : (comm.mode == TP_TRANS_NCCL)       ? "NCCL" : "HOST";
    std::fprintf(stderr,
        "[glimmer-tp] TP=%d Engine ready: transport=%s (p2p_mesh=%d, wire=%s, dyn_a4=%s, sm=%d/gpu, "
        "H_q_loc=%d, H_kv_loc=1, I_loc=%d, V_loc=%d, %.2f GiB weights/gpu)\n",
        tp_size, tr_str, comm.p2p_mesh_full ? 1 : 0,
        comm.ar_bf16_wire ? "BF16" : "FP32",
        (act_quant_mode == glimmer_tc::ActQuantMode::DYNAMIC_PER_TOKEN) ? (local_dyn_a4 ? "local" : "global-exact") : "static",
        ranks[0].sm_count, ranks[0].hq_local, ranks[0].inter_loc, ranks[0].v_local,
        static_cast<double>(ranks[0].weight_vram) / (1024.0 * 1024.0 * 1024.0));
    return true;
  }

  void invalidate_graphs() {
    if (!initialized) return;
    pool.run_all([&](int32_t r) { ranks[r].invalidate_graphs(); });
    m1_graph_valid              = false;
    m1_graph_streamk_per_launch = 0ULL;
    m1_graph_pdl_per_launch     = 0ULL;
    for (int32_t gi = 0; gi < kTpVerifyGraphCacheSize; ++gi) {
      verify_graph_valid[gi] = false;
      verify_graph_lru[gi]   = 0ULL;
    }
    verify_graph_tick = 0ULL;
    for (int32_t gi = 0; gi < kTpBatchGraphCacheSize; ++gi) {
      batch_graph_valid[gi] = false;
      batch_graph_lru[gi]   = 0ULL;
    }
    batch_graph_tick   = 0ULL;
    last_batch_graph_B = 0;
    graph_captured     = false;
  }

  void sync_all_ranks() {
    if (!initialized) return;
    pool.run_all([&](int32_t r) { (void)cudaStreamSynchronize(ranks[r].stream); });
  }

  void destroy() {
    if (initialized) {
      comm.signal_abort();
      sync_all_ranks();
      pool.stop();
      for (int32_t r = 0; r < tp_size; ++r) ranks[r].destroy();
    } else {
      pool.stop();
    }
    comm.destroy();
    m1_graph_valid              = false;
    m1_graph_streamk_per_launch = 0ULL;
    m1_graph_pdl_per_launch     = 0ULL;
    for (int32_t gi = 0; gi < kTpVerifyGraphCacheSize; ++gi) {
      verify_graph_valid[gi] = false;
      verify_graph_lru[gi]   = 0ULL;
    }
    verify_graph_tick = 0ULL;
    for (int32_t gi = 0; gi < kTpBatchGraphCacheSize; ++gi) {
      batch_graph_valid[gi] = false;
      batch_graph_lru[gi]   = 0ULL;
    }
    batch_graph_tick   = 0ULL;
    last_batch_graph_B = 0;
    graph_captured     = false;
    initialized        = false;
    tp_size            = 1;
  }

  ~GlimmerTpEngine() { destroy(); }

  bool ensure_slot_capacity(int32_t slot_id, int32_t total_tokens) {
    bool all_have = true;
    for (int32_t r = 0; r < tp_size; ++r) {
      if (!ranks[r].kv.has_slot_capacity_fast(slot_id, total_tokens)) {
        all_have = false;
        break;
      }
    }
    if (all_have) return true;
    std::atomic<bool> ok{true};
    pool.run_all([&](int32_t r) {
      if (!ranks[r].kv.ensure_slot_capacity(slot_id, total_tokens, ranks[r].stream)) {
        ok.store(false);
      }
    });
    return ok.load();
  }

  bool ensure_slots_capacity_batch(int32_t n_active, const int32_t* slot_ids, const int32_t* req_tokens) {
    if (n_active <= 0 || slot_ids == nullptr || req_tokens == nullptr) return false;
    bool all_have = true;
    for (int32_t b = 0; b < n_active && all_have; ++b) {
      for (int32_t r = 0; r < tp_size; ++r) {
        if (!ranks[r].kv.has_slot_capacity_fast(slot_ids[b], req_tokens[b])) {
          all_have = false;
          break;
        }
      }
    }
    if (all_have) return true;
    std::atomic<bool> ok{true};
    pool.run_all([&](int32_t r) {
      for (int32_t b = 0; b < n_active; ++b) {
        if (!ranks[r].kv.ensure_slot_capacity(slot_ids[b], req_tokens[b], ranks[r].stream)) {
          ok.store(false);
          return;
        }
      }
    });
    return ok.load();
  }

  void reset_slot(int32_t slot_id) {
    sync_all_ranks();
    pool.run_all([&](int32_t r) {
      ranks[r].kv.release_slot(slot_id, (slot_id == 0) ? 1u : 0u);
    });
  }

  // Zero-recapture CUDA VMM Sleep across all TP ranks:
  // resets L2 persisting windows, frees per-rank GPU prefix slots, unmaps all VMM KV slots
  // (`keep_pages = 0`) and trims VMM free handle caches while keeping every `va_base` and
  // every captured CUDA Graph intact (ZERO graph invalidation!).
  uint64_t sleep_vmm() {
    if (!initialized) return 0ULL;
    sync_all_ranks();
    std::atomic<uint64_t> reclaimed{0ULL};
    pool.run_all([&](int32_t r) {
      auto& rk = ranks[r];
      (void)cudaSetDevice(rk.dev_id);
      (void)cudaDeviceSynchronize();
      rk.l2_policy.reset_window(rk.stream);
      uint64_t local_rec = 0ULL;
      for (auto& kvp : rk.gpu_prefixes) {
        local_rec += static_cast<uint64_t>(kvp.second.swa_bytes + kvp.second.global_bytes);
        kvp.second.free_gpu(rk.dev_id);
      }
      rk.gpu_prefixes.clear();
      if (rk.kv.global_vmm_active && rk.kv.global_vmm.active()) {
        const size_t before = rk.kv.vmm_pool.mapped_bytes() + rk.kv.vmm_pool.cached_free_bytes();
        for (int32_t s = 0; s < max_slots; ++s) {
          rk.kv.global_vmm.release_slot(s, 0u);
        }
        rk.kv.vmm_pool.trim_free_cache();
        const size_t after = rk.kv.vmm_pool.mapped_bytes() + rk.kv.vmm_pool.cached_free_bytes();
        if (before > after) local_rec += static_cast<uint64_t>(before - after);
      }
      reclaimed.fetch_add(local_rec, std::memory_order_relaxed);
    });
    (void)cudaSetDevice(dev_ids[0]);
    return reclaimed.load(std::memory_order_relaxed);
  }

  // Zero-recapture VMM Wake across all TP ranks: re-prewarms slot 0 page 0 without graph invalidation.
  bool wake_vmm() {
    if (!initialized) return false;
    if (!ensure_slot_capacity(0, 16)) {
      (void)cudaSetDevice(dev_ids[0]);
      return false;
    }
    sync_all_ranks();
    (void)cudaSetDevice(dev_ids[0]);
    return true;
  }

  // ---------------------------------------------------------------------------
  // Core Per-Rank 52-Layer TP Forward (Prefill, M=1 AR, M<=64 Linear & OmniTrie-64!)
  // 100% CUDA-Graph Capture Safe!
  // ---------------------------------------------------------------------------
  void enqueue_rank_base_layers(
      int32_t              r_idx,
      int32_t              slot_id,
      const int32_t*       d_toks_in,
      bool                 embeds_already_in_dh,
      int32_t              M,
      const int32_t*       d_pos0,
      int32_t              pos0_host,
      bool                 capture_taps,
      float*               r0_df2_taps_opt,
      bool                 stage_swa_for_spec,
      int32_t              n_splits_override,
      bool                 use_tree_mask,
      const uint64_t*      d_tree_mask,
      const int32_t*       d_tree_depth,
      cudaStream_t         s,
      uint64_t*            out_sk_cnt   = nullptr,
      uint64_t*            out_pdl_cnt  = nullptr,
      int32_t              tap_skip     = 0,
      int32_t              df2_taps_cap = kTpPrefillChunk) {
    auto& rk = ranks[r_idx];
    const bool use_w4a4 = (precision_mode != glimmer_tc::PrecisionMode::W4A16);
    const bool dyn_a4   = (act_quant_mode == glimmer_tc::ActQuantMode::DYNAMIC_PER_TOKEN);
    const bool bf16_ar  = comm.ar_bf16_wire;
    __half* const pre_f16 = (M >= 1 && M <= 64 && rk.tma_f16_ws.d_x_f16 != nullptr)
                                ? rk.tma_f16_ws.d_x_f16
                                : nullptr;

    // Wave 8/10 Stream-K M=1 + PDL Attention on TP=2 & TP=4 (sm_120a / sm_121a, 0.000000 KL!)
    const auto& hw_p = glimmer_hw::glimmer_device_profile(rk.dev_id);
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    const bool is_capturing =
        (cudaStreamIsCapturing(s, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone);
    const bool use_sk_m1 =
        (M == 1) && (hw_p.sm_arch_tag >= 90) &&
        ((wave8_flags & GLIMMER_W8_FLAG_STREAMK_GEMM) != 0ULL) &&
        (rk.streamk_ws.d_partials != nullptr);
    const bool use_sk_w4a4_m1 = use_sk_m1 && hw_p.has_sm12x_fp4_mma;
    const bool use_pdl_m1 =
        (M == 1) && (hw_p.sm_arch_tag >= 90) &&
        ((wave8_flags & GLIMMER_W8_FLAG_PDL_ATTN) != 0ULL) &&
        !use_tree_mask;
    const glimmer_streamk::GlimmerL2InversionPolicy* l2_pol =
        (!is_capturing && use_sk_m1) ? &rk.l2_policy : nullptr;
    uint64_t sk_cnt  = 0ULL;
    uint64_t pdl_cnt = 0ULL;

    if (use_tree_mask && rk.tree_desc.ready) {
      const int32_t tree_splits = deterministic
                                      ? 1
                                      : ((rk.sm_count > 64 || !hw_p.has_pdl_tma) ? 16 : 8);
      k_tp_fill_tree64_plan<<<1u, 64u, 0, s>>>(
          rk.tree_desc.d_plan, slot_id, d_pos0, d_tree_mask, d_tree_depth, M, tree_splits);
      glimmer_mixed::launch_build_mixed_batch_desc(rk.tree_desc, s);
    }

    if (!embeds_already_in_dh) {
      glimmer_tc::embed_gather_nvfp4(
          rk.embed_tokens, d_toks_in, M, nullptr, rk.d_h, cfg.rms_norm_eps, s);
    }

    glimmer_attn::launch_rmsnorm_centered(
        rk.d_h, rk.layers[0].d_input_ln_w, rk.d_x_norm, M, kTpHidden, cfg.rms_norm_eps, s, pre_f16);

    static const bool tp_env_parity_strict_base = []() {
      const char* ev = std::getenv("NEUTR_PARITY_STRICT");
      return (ev != nullptr && std::atoi(ev) != 0);
    }();
    const bool tp_parity_strict_base = deterministic || tp_env_parity_strict_base;
    const int32_t eff_splits = deterministic
        ? 1
        : ((tp_parity_strict_base && M <= 64)
               ? ((rk.sm_count > 64 || !hw_p.has_pdl_tma) ? 16 : 8)
               : n_splits_override);

    for (int32_t il = 0; il < cfg.num_hidden_layers; ++il) {
      const auto& L = rk.layers[il];
      const bool is_glob = glimmer_attn::is_global_layer(il);

      // Tap capture on Rank 0 ONLY (residual stream h is identical across ranks -> 0 tap comm!)
      if (r_idx == 0 && capture_taps && r0_df2_taps_opt != nullptr &&
          tap_skip >= 0 && tap_skip < M && df2_taps_cap > 0) {
        int32_t tap_idx = -1;
        if (is_tap_layer(il, tap_idx)) {
          const int32_t tap_cnt = std::min<int32_t>(M - tap_skip, df2_taps_cap);
          if (tap_cnt > 0) {
            const dim3 cur_tap_grid(static_cast<unsigned>((kTpHidden + 255) / 256),
                                    static_cast<unsigned>(tap_cnt));
            k_tp_capture_tap_bf16_to_f32<<<cur_tap_grid, 256u, 0, s>>>(
                rk.d_h + static_cast<int64_t>(tap_skip) * kTpHidden,
                r0_df2_taps_opt, tap_cnt, kTpHidden, tap_idx, cfg.dflash.n_taps,
                0, df2_taps_cap);
          }
        }
      }

      // 1. Column-Parallel QKVGate [M, qkvg_dim_loc] (Stream-K M=1 -> 100% SM occupancy on TP=2/TP=4!)
      bool qkv_done = false;
      if (use_sk_m1 && (L.W_qkvg.K & 127) == 0 && (L.W_qkvg.N & 63) == 0) {
        const auto qkv_plan = glimmer_streamk::SplitKPlan::canonical_for_shape(
            L.W_qkvg.N, L.W_qkvg.K, tp_size, /*row_parallel=*/false);
        if (qkv_plan.n_k128 == L.W_qkvg.n_k128_tiles && qkv_plan.is_supported_reduction() &&
            glimmer_streamk::gemm_streamk_w4a16<true>(
                L.W_qkvg, rk.d_x_norm, 1, qkv_plan, &rk.streamk_ws, l2_pol,
                rk.d_qkvg, nullptr, s, 1.0f) == cudaSuccess) {
          sk_cnt += 1;
          qkv_done = true;
        } else {
          (void)cudaGetLastError();
        }
      }
      if (!qkv_done) {
        tp_gemm_w4a16(rk, L.W_qkvg, rk.d_x_norm, M, &rk.tma_f16_ws, rk.d_qkvg, nullptr, s, pre_f16);
      }

      // 2. Local 1-KV-Head QK-Norm + NeoX RoPE/NoPE + KV Store + FlashAttn + Sigmoid Gate (PDL-chained!)
      bool attn_wrote_pre_f16 = false;
      if (use_tree_mask && rk.tree_desc.ready) {
        TpBF16TokenKV* swa_st = is_glob
            ? nullptr
            : (rk.d_spec_swa_stage + static_cast<size_t>(glimmer_attn::swa_layer_idx(il)) * kTpMaxBatchSpec);
        dispatch_hq(rk.hq_local, [&](auto hq_tag) {
          constexpr int32_t HQ = decltype(hq_tag)::value;
          launch_tp_mixed_attention_t<HQ>(
              rk.d_qkvg, rk.d_q_rot, rk.d_attn_out, rk.kv, rk.tree_attn_ws,
              il, rk.tree_desc, swa_st, cfg.attn_scale, s);
        });
      } else {
        TpBF16TokenKV* swa_stage = nullptr;
        bool commit_swa_after = true;
        if (!is_glob && M > 1) {
          if (stage_swa_for_spec) {
            swa_stage = rk.d_spec_swa_stage +
                        static_cast<size_t>(glimmer_attn::swa_layer_idx(il)) * kTpMaxBatchSpec;
            commit_swa_after = false;
          } else {
            swa_stage = rk.attn_ws.d_swa_stage;
            commit_swa_after = true;
          }
        }
        dispatch_hq(rk.hq_local, [&](auto hq_tag) {
          constexpr int32_t HQ = decltype(hq_tag)::value;
          launch_tp_qknorm_rope_kvstore_t<HQ>(
              rk.d_qkvg, rk.d_q_rot, rk.kv, il, slot_id, nullptr, d_pos0, pos0_host, M, swa_stage, s);
          launch_tp_attention_gated_t<HQ>(
              rk.d_q_rot, rk.d_qkvg + (rk.q_dim_loc + 2 * kTpHd), rk.qkvg_dim_loc,
              rk.d_attn_out, rk.kv, rk.attn_ws, il, slot_id, d_pos0, pos0_host, M,
              swa_stage, commit_swa_after, cfg.attn_scale, eff_splits, s, pre_f16);
        });
        attn_wrote_pre_f16 = (pre_f16 != nullptr);
      }

      // 3. Row-Parallel O-Proj [M, 6656] (PDL Stage-3 M=1 4x512/2x512 OR Stream-K M=1!)
      //    -> AllReduce BEFORE post_attention_layernorm!
      bool o_done = false;
      if (use_pdl_m1 && bf16_ar && rk.d_pdl_oproj_sumsq != nullptr) {
        if (glimmer_pdl_attn::launch_stage3_oproj_bf16_res_sumsq<
                glimmer_pdl_attn::Stage3Mode::POSTNORM_SUB_SUMSQ, true>(
                L.W_o, rk.d_attn_out, nullptr, rk.d_sub_out,
                (hw_p.num_sms > 64) ? nullptr : rk.d_pdl_oproj_sumsq,
                1, s, 1.0f) == cudaSuccess) {
          pdl_cnt += 1;
          o_done = true;
        } else {
          (void)cudaGetLastError();
        }
      }
      if (!o_done && use_sk_m1 && (L.W_o.K & 127) == 0 && (L.W_o.N & 63) == 0) {
        const auto o_plan = glimmer_streamk::SplitKPlan::canonical_for_shape(
            L.W_o.N, L.W_o.K, tp_size, /*row_parallel=*/true);
        if (o_plan.n_k128 == L.W_o.n_k128_tiles && o_plan.is_supported_reduction() &&
            glimmer_streamk::gemm_streamk_w4a16<true>(
                L.W_o, rk.d_attn_out, 1, o_plan, &rk.streamk_ws, l2_pol,
                bf16_ar ? rk.d_sub_out : nullptr,
                bf16_ar ? nullptr : rk.d_sub_out_f32, s, 1.0f) == cudaSuccess) {
          sk_cnt += 1;
          if (use_pdl_m1) pdl_cnt += 1;
          o_done = true;
        } else {
          (void)cudaGetLastError();
        }
      }
      if (!o_done) {
        if (use_pdl_m1) pdl_cnt += 1;
        tp_gemm_w4a16(
            rk, L.W_o, rk.d_attn_out, M, &rk.tma_f16_ws,
            bf16_ar ? rk.d_sub_out : nullptr,
            bf16_ar ? nullptr : rk.d_sub_out_f32,
            s, attn_wrote_pre_f16 ? pre_f16 : nullptr);
      }
      comm.enqueue_allreduce_hidden(
          r_idx, rk.d_sub_out_f32, rk.d_sub_out, rk.d_sub_out, rk.d_nccl_tmp_f32, M, s);

      // 4. Post-Attn Norm + Residual + Pre-FFN Norm + Sharded Dense SwiGLU MLP
      if (use_w4a4) {
        const float gu_s2 = (!dyn_a4 && L.gateup_input_scale > 0.0f) ? L.gateup_input_scale : 0.0f;
        glimmer_attn::NVFP4ActView nv_view{rk.act_h_nv.q, rk.act_h_nv.sc, rk.act_h_nv.s2, kTpHidden};
        glimmer_attn::launch_fused_postnorm_res_prenorm_nvfp4(
            rk.d_sub_out, rk.d_h, L.d_post_attn_ln_w, L.d_pre_ffn_ln_w,
            rk.d_h, nv_view, nullptr, M, kTpHidden, cfg.post_norm_eps, cfg.rms_norm_eps,
            gu_s2, nullptr, s);

        const float dn_s2 = (!dyn_a4 && L.down_input_scale > 0.0f) ? L.down_input_scale : 0.0f;
        tp_fused_gate_up_swiglu(
            rk, L.W_gateup, rk.act_h_nv, M, dn_s2, rk.act_i_nv,
            (dn_s2 <= 0.0f) ? rk.d_mlp_act_bf16 : nullptr, s);
        if (dn_s2 <= 0.0f) {
          if (local_dyn_a4) {
            glimmer_tc::quantize_bf16_to_nvfp4(rk.d_mlp_act_bf16, M, rk.inter_loc, 0.0f, rk.act_i_nv, s);
          } else {
            // Bit-exact global per-token amax across all TP ranks -> identical s2[m] to TP=1!
            glimmer_attn::launch_kernel_pdl(
                k_tp_row_amax_bf16, dim3(static_cast<unsigned>(M)), dim3(256u), 0, s,
                rk.d_mlp_act_bf16, rk.d_row_amax_local, M, rk.inter_loc);
            comm.enqueue_allreduce_max_f32(r_idx, rk.d_row_amax_local, rk.d_row_amax_global, M, s);
            glimmer_attn::launch_kernel_pdl(
                k_tp_quant_bf16_to_nvfp4_given_amax, dim3(static_cast<unsigned>(M)), dim3(256u), 0, s,
                rk.d_mlp_act_bf16, rk.d_row_amax_global, rk.act_i_nv, M, rk.inter_loc);
          }
        }
        bool dn_done = false;
        if (use_sk_w4a4_m1 && (L.W_down.K & 127) == 0 && (L.W_down.N & 63) == 0) {
          const auto dn_plan = glimmer_streamk::SplitKPlan::canonical_for_shape(
              L.W_down.N, L.W_down.K, tp_size, /*row_parallel=*/true);
          if (dn_plan.n_k128 == L.W_down.n_k128_tiles && dn_plan.is_supported_reduction() &&
              glimmer_streamk::gemm_streamk_w4a4<true>(
                  L.W_down, rk.act_i_nv, 1, dn_plan, &rk.streamk_ws, l2_pol,
                  bf16_ar ? rk.d_sub_out : nullptr,
                  bf16_ar ? nullptr : rk.d_sub_out_f32, s, 1.0f) == cudaSuccess) {
            sk_cnt += 1;
            dn_done = true;
          } else {
            (void)cudaGetLastError();
          }
        }
        if (!dn_done) {
          tp_gemm_w4a4_down(
              rk, L.W_down, rk.act_i_nv, M,
              bf16_ar ? rk.d_sub_out : nullptr,
              bf16_ar ? nullptr : rk.d_sub_out_f32, s);
        }
      } else {
        glimmer_attn::launch_fused_postnorm_res_prenorm(
            rk.d_sub_out, rk.d_h, L.d_post_attn_ln_w, L.d_pre_ffn_ln_w,
            rk.d_h, rk.d_x_norm, M, kTpHidden, cfg.post_norm_eps, cfg.rms_norm_eps, true, s);
        bool gu_done = false;
        if (use_sk_m1 && L.W_gateup.K <= 8192 && (L.W_gateup.N & 31) == 0) {
          if (glimmer_streamk::fused_gate_up_swiglu_streamk_w4a16_m1<true>(
                  L.W_gateup, rk.d_x_norm, l2_pol, rk.d_mlp_act_bf16, s) == cudaSuccess) {
            sk_cnt += 1;
            gu_done = true;
          } else {
            (void)cudaGetLastError();
          }
        } else if (M >= 2 && M <= 64 && rk.d_mlp_gateup_bf16 != nullptr) {
          tp_gemm_w4a16(rk, L.W_gateup, rk.d_x_norm, M, &rk.tma_f16_ws, rk.d_mlp_gateup_bf16, nullptr, s, nullptr);
          const int64_t tot_i = static_cast<int64_t>(M) * rk.inter_loc;
          glimmer_tc::detail::k_swiglu_bf16_from_gate_up<<<
              static_cast<uint32_t>((tot_i + 255) / 256), 256u, 0, s>>>(
              rk.d_mlp_gateup_bf16, rk.d_mlp_act_bf16, M, rk.inter_loc);
          gu_done = true;
        }
        if (!gu_done) {
          glimmer_tc::fused_gate_up_swiglu_w4a16(
              L.W_gateup, rk.d_x_norm, M, rk.d_mlp_gateup_bf16, rk.d_mlp_act_bf16, s);
        }

        bool dn_done = false;
        if (use_sk_m1 && L.W_down.K <= 20480 && (L.W_down.K & 127) == 0 && (L.W_down.N & 63) == 0) {
          const auto dn_plan = glimmer_streamk::SplitKPlan::canonical_for_shape(
              L.W_down.N, L.W_down.K, tp_size, /*row_parallel=*/true);
          if (dn_plan.n_k128 == L.W_down.n_k128_tiles && dn_plan.is_supported_reduction() &&
              glimmer_streamk::gemm_streamk_w4a16<true>(
                  L.W_down, rk.d_mlp_act_bf16, 1, dn_plan, &rk.streamk_ws, l2_pol,
                  bf16_ar ? rk.d_sub_out : nullptr,
                  bf16_ar ? nullptr : rk.d_sub_out_f32, s, 1.0f) == cudaSuccess) {
            sk_cnt += 1;
            dn_done = true;
          } else {
            (void)cudaGetLastError();
          }
        } else if (M >= 2 && M <= 64) {
          tp_gemm_w4a16(
              rk, L.W_down, rk.d_mlp_act_bf16, M, &rk.tma_f16_ws,
              bf16_ar ? rk.d_sub_out : nullptr,
              bf16_ar ? nullptr : rk.d_sub_out_f32, s, nullptr);
          dn_done = true;
        }
        if (!dn_done) {
          glimmer_tc::gemm_nvfp4_w4a16_bf16(
              L.W_down, rk.d_mlp_act_bf16, M,
              bf16_ar ? rk.d_sub_out : nullptr,
              bf16_ar ? nullptr : rk.d_sub_out_f32, s, 1.0f);
        }
      }

      // 5. AllReduce Row-Parallel Down-Proj BEFORE post_feedforward_layernorm!
      comm.enqueue_allreduce_hidden(
          r_idx, rk.d_sub_out_f32, rk.d_sub_out, rk.d_sub_out, rk.d_nccl_tmp_f32, M, s);

      // 6. Post-FFN Norm + Residual + Next Pre-Attn / Final Norm
      if (il + 1 < cfg.num_hidden_layers) {
        glimmer_attn::launch_fused_postnorm_res_prenorm(
            rk.d_sub_out, rk.d_h, L.d_post_ffn_ln_w, rk.layers[il + 1].d_input_ln_w,
            rk.d_h, rk.d_x_norm, M, kTpHidden, cfg.post_norm_eps, cfg.rms_norm_eps, true, s, pre_f16);
      } else {
        glimmer_attn::launch_fused_postnorm_res_prenorm(
            rk.d_sub_out, rk.d_h, L.d_post_ffn_ln_w, rk.d_final_norm_w,
            rk.d_h, rk.d_x_norm, M, kTpHidden, cfg.post_norm_eps, cfg.rms_norm_eps, false, s, pre_f16);
      }
    }

    if (r_idx == 0) {
      if (out_sk_cnt)  *out_sk_cnt  = sk_cnt;
      if (out_pdl_cnt) *out_pdl_cnt = pdl_cnt;
      if (!is_capturing && out_sk_cnt == nullptr && sk_cnt > 0ULL) {
        streamk_dispatches.fetch_add(sk_cnt, std::memory_order_relaxed);
      }
      if (!is_capturing && out_pdl_cnt == nullptr && pdl_cnt > 0ULL) {
        pdl_attn_dispatches.fetch_add(pdl_cnt, std::memory_order_relaxed);
      }
    }
  }

  // ---------------------------------------------------------------------------
  // Per-Rank Batched 52-Layer TP Decode (B = 1..64 independent slots, Graph-safe!)
  // ---------------------------------------------------------------------------
  void enqueue_rank_base_layers_batched(
      int32_t        r_idx,
      int32_t        B,
      const int32_t* d_toks_in,
      const int32_t* d_slot_ids,
      const int32_t* d_pos_ids,
      float*         r0_df2_taps_opt,
      cudaStream_t   s) {
    auto& rk = ranks[r_idx];
    const bool use_w4a4 = (precision_mode != glimmer_tc::PrecisionMode::W4A16);
    const bool dyn_a4   = (act_quant_mode == glimmer_tc::ActQuantMode::DYNAMIC_PER_TOKEN);
    const bool bf16_ar  = comm.ar_bf16_wire;
    // Scale split-K cleanly with B so B=64 runs 256 CTAs (4x less reduction tax than ns=16!)
    const int32_t ns    = deterministic ? 1 : ((B >= 48) ? 4 : ((B >= 16) ? 8 : 16));
    __half* const pre_f16 = (B >= 1 && B <= 64 && rk.tma_f16_ws.d_x_f16 != nullptr)
                                ? rk.tma_f16_ws.d_x_f16 : nullptr;
    const dim3 tap_grid(static_cast<unsigned>((kTpHidden + 255) / 256), static_cast<unsigned>(B));

    glimmer_tc::embed_gather_nvfp4(rk.embed_tokens, d_toks_in, B, nullptr, rk.d_h, cfg.rms_norm_eps, s);
    glimmer_attn::launch_rmsnorm_centered(
        rk.d_h, rk.layers[0].d_input_ln_w, rk.d_x_norm, B, kTpHidden, cfg.rms_norm_eps, s, pre_f16);

    for (int32_t il = 0; il < cfg.num_hidden_layers; ++il) {
      const auto& L = rk.layers[il];
      if (r_idx == 0 && r0_df2_taps_opt != nullptr) {
        int32_t tap_idx = -1;
        if (is_tap_layer(il, tap_idx)) {
          k_tp_capture_tap_bf16_to_f32<<<tap_grid, 256u, 0, s>>>(
              rk.d_h, r0_df2_taps_opt, B, kTpHidden, tap_idx, cfg.dflash.n_taps);
        }
      }
      tp_gemm_w4a16(rk, L.W_qkvg, rk.d_x_norm, B, &rk.tma_f16_ws, rk.d_qkvg, nullptr, s, pre_f16);
      dispatch_hq(rk.hq_local, [&](auto hq_tag) {
        constexpr int32_t HQ = decltype(hq_tag)::value;
        launch_tp_qknorm_rope_kvstore_t<HQ>(
            rk.d_qkvg, rk.d_q_rot, rk.kv, il, 0, d_slot_ids, d_pos_ids, 0, B, nullptr, s);
        launch_tp_attention_decode_batched_t<HQ>(
            rk.d_q_rot, rk.d_qkvg + (rk.q_dim_loc + 2 * kTpHd), rk.qkvg_dim_loc,
            rk.d_attn_out, rk.kv, rk.attn_ws, il, d_slot_ids, d_pos_ids, B, cfg.attn_scale, ns, s, pre_f16);
      });
      tp_gemm_w4a16(
          rk, L.W_o, rk.d_attn_out, B, &rk.tma_f16_ws,
          bf16_ar ? rk.d_sub_out : nullptr,
          bf16_ar ? nullptr : rk.d_sub_out_f32, s, pre_f16);
      comm.enqueue_allreduce_hidden(
          r_idx, rk.d_sub_out_f32, rk.d_sub_out, rk.d_sub_out, rk.d_nccl_tmp_f32, B, s);

      if (use_w4a4) {
        const float gu_s2 = (!dyn_a4 && L.gateup_input_scale > 0.0f) ? L.gateup_input_scale : 0.0f;
        glimmer_attn::NVFP4ActView nv_view{rk.act_h_nv.q, rk.act_h_nv.sc, rk.act_h_nv.s2, kTpHidden};
        glimmer_attn::launch_fused_postnorm_res_prenorm_nvfp4(
            rk.d_sub_out, rk.d_h, L.d_post_attn_ln_w, L.d_pre_ffn_ln_w,
            rk.d_h, nv_view, nullptr, B, kTpHidden, cfg.post_norm_eps, cfg.rms_norm_eps, gu_s2, nullptr, s);
        const float dn_s2 = (!dyn_a4 && L.down_input_scale > 0.0f) ? L.down_input_scale : 0.0f;
        tp_fused_gate_up_swiglu(
            rk, L.W_gateup, rk.act_h_nv, B, dn_s2, rk.act_i_nv,
            (dn_s2 <= 0.0f) ? rk.d_mlp_act_bf16 : nullptr, s);
        if (dn_s2 <= 0.0f) {
          if (local_dyn_a4) {
            glimmer_tc::quantize_bf16_to_nvfp4(rk.d_mlp_act_bf16, B, rk.inter_loc, 0.0f, rk.act_i_nv, s);
          } else {
            glimmer_attn::launch_kernel_pdl(
                k_tp_row_amax_bf16, dim3(static_cast<unsigned>(B)), dim3(256u), 0, s,
                rk.d_mlp_act_bf16, rk.d_row_amax_local, B, rk.inter_loc);
            comm.enqueue_allreduce_max_f32(r_idx, rk.d_row_amax_local, rk.d_row_amax_global, B, s);
            glimmer_attn::launch_kernel_pdl(
                k_tp_quant_bf16_to_nvfp4_given_amax, dim3(static_cast<unsigned>(B)), dim3(256u), 0, s,
                rk.d_mlp_act_bf16, rk.d_row_amax_global, rk.act_i_nv, B, rk.inter_loc);
          }
        }
        tp_gemm_w4a4_down(
            rk, L.W_down, rk.act_i_nv, B,
            bf16_ar ? rk.d_sub_out : nullptr, bf16_ar ? nullptr : rk.d_sub_out_f32, s);
      } else {
        glimmer_attn::launch_fused_postnorm_res_prenorm(
            rk.d_sub_out, rk.d_h, L.d_post_attn_ln_w, L.d_pre_ffn_ln_w,
            rk.d_h, rk.d_x_norm, B, kTpHidden, cfg.post_norm_eps, cfg.rms_norm_eps, true, s);
        if (B >= 2 && B <= 64 && rk.d_mlp_gateup_bf16 != nullptr) {
          tp_gemm_w4a16(rk, L.W_gateup, rk.d_x_norm, B, &rk.tma_f16_ws, rk.d_mlp_gateup_bf16, nullptr, s, nullptr);
          const int64_t tot_i = static_cast<int64_t>(B) * rk.inter_loc;
          glimmer_tc::detail::k_swiglu_bf16_from_gate_up<<<
              static_cast<uint32_t>((tot_i + 255) / 256), 256u, 0, s>>>(
              rk.d_mlp_gateup_bf16, rk.d_mlp_act_bf16, B, rk.inter_loc);
          tp_gemm_w4a16(
              rk, L.W_down, rk.d_mlp_act_bf16, B, &rk.tma_f16_ws,
              bf16_ar ? rk.d_sub_out : nullptr, bf16_ar ? nullptr : rk.d_sub_out_f32, s, nullptr);
        } else {
          glimmer_tc::fused_gate_up_swiglu_w4a16(
              L.W_gateup, rk.d_x_norm, B, rk.d_mlp_gateup_bf16, rk.d_mlp_act_bf16, s);
          glimmer_tc::gemm_nvfp4_w4a16_bf16(
              L.W_down, rk.d_mlp_act_bf16, B,
              bf16_ar ? rk.d_sub_out : nullptr, bf16_ar ? nullptr : rk.d_sub_out_f32, s, 1.0f);
        }
      }
      comm.enqueue_allreduce_hidden(
          r_idx, rk.d_sub_out_f32, rk.d_sub_out, rk.d_sub_out, rk.d_nccl_tmp_f32, B, s);
      if (il + 1 < cfg.num_hidden_layers) {
        glimmer_attn::launch_fused_postnorm_res_prenorm(
            rk.d_sub_out, rk.d_h, L.d_post_ffn_ln_w, rk.layers[il + 1].d_input_ln_w,
            rk.d_h, rk.d_x_norm, B, kTpHidden, cfg.post_norm_eps, cfg.rms_norm_eps, true, s, pre_f16);
      } else {
        glimmer_attn::launch_fused_postnorm_res_prenorm(
            rk.d_sub_out, rk.d_h, L.d_post_ffn_ln_w, rk.d_final_norm_w,
            rk.d_h, rk.d_x_norm, B, kTpHidden, cfg.post_norm_eps, cfg.rms_norm_eps, false, s, pre_f16);
      }
    }
  }

  // ---------------------------------------------------------------------------
  // Per-Rank Fused Mixed-Batch Speculative Verify (Suite B B=2..32!)
  // ---------------------------------------------------------------------------
  void enqueue_rank_base_layers_mixed_batch(
      int32_t        r_idx,
      int32_t        M_tot,
      const int32_t* d_toks_packed,
      float*         r0_df2_taps_opt,
      cudaStream_t   s) {
    auto& rk = ranks[r_idx];
    const bool use_w4a4 = (precision_mode != glimmer_tc::PrecisionMode::W4A16);
    const bool dyn_a4   = (act_quant_mode == glimmer_tc::ActQuantMode::DYNAMIC_PER_TOKEN);
    const bool bf16_ar  = comm.ar_bf16_wire;
    __half* const pre_f16 = (M_tot >= 2 && M_tot <= 64 && rk.tma_f16_ws.d_x_f16 != nullptr)
                                ? rk.tma_f16_ws.d_x_f16 : nullptr;
    const dim3 tap_grid(static_cast<unsigned>((kTpHidden + 255) / 256), static_cast<unsigned>(M_tot));

    glimmer_tc::embed_gather_nvfp4(rk.embed_tokens, d_toks_packed, M_tot, nullptr, rk.d_h, cfg.rms_norm_eps, s);
    glimmer_attn::launch_rmsnorm_centered(
        rk.d_h, rk.layers[0].d_input_ln_w, rk.d_x_norm, M_tot, kTpHidden, cfg.rms_norm_eps, s, pre_f16);

    for (int32_t il = 0; il < cfg.num_hidden_layers; ++il) {
      const auto& L = rk.layers[il];
      const bool is_glob = glimmer_attn::is_global_layer(il);
      if (r_idx == 0 && r0_df2_taps_opt != nullptr) {
        int32_t tap_idx = -1;
        if (is_tap_layer(il, tap_idx)) {
          k_tp_capture_tap_bf16_to_f32<<<tap_grid, 256u, 0, s>>>(
              rk.d_h, r0_df2_taps_opt, M_tot, kTpHidden, tap_idx, cfg.dflash.n_taps);
        }
      }
      tp_gemm_w4a16(rk, L.W_qkvg, rk.d_x_norm, M_tot, &rk.tma_f16_ws, rk.d_qkvg, nullptr, s, pre_f16);
      TpBF16TokenKV* swa_st = is_glob
          ? nullptr
          : (rk.d_spec_swa_stage + static_cast<size_t>(glimmer_attn::swa_layer_idx(il)) * kTpMaxBatchSpec);
      dispatch_hq(rk.hq_local, [&](auto hq_tag) {
        constexpr int32_t HQ = decltype(hq_tag)::value;
        launch_tp_mixed_attention_t<HQ>(
            rk.d_qkvg, rk.d_q_rot, rk.d_attn_out, rk.kv, rk.batch_attn_ws,
            il, rk.batch_desc, swa_st, cfg.attn_scale, s);
      });
      tp_gemm_w4a16(
          rk, L.W_o, rk.d_attn_out, M_tot, &rk.tma_f16_ws,
          bf16_ar ? rk.d_sub_out : nullptr, bf16_ar ? nullptr : rk.d_sub_out_f32, s, nullptr);
      comm.enqueue_allreduce_hidden(
          r_idx, rk.d_sub_out_f32, rk.d_sub_out, rk.d_sub_out, rk.d_nccl_tmp_f32, M_tot, s);

      if (use_w4a4) {
        const float gu_s2 = (!dyn_a4 && L.gateup_input_scale > 0.0f) ? L.gateup_input_scale : 0.0f;
        glimmer_attn::NVFP4ActView nv_view{rk.act_h_nv.q, rk.act_h_nv.sc, rk.act_h_nv.s2, kTpHidden};
        glimmer_attn::launch_fused_postnorm_res_prenorm_nvfp4(
            rk.d_sub_out, rk.d_h, L.d_post_attn_ln_w, L.d_pre_ffn_ln_w,
            rk.d_h, nv_view, nullptr, M_tot, kTpHidden, cfg.post_norm_eps, cfg.rms_norm_eps, gu_s2, nullptr, s);
        const float dn_s2 = (!dyn_a4 && L.down_input_scale > 0.0f) ? L.down_input_scale : 0.0f;
        tp_fused_gate_up_swiglu(
            rk, L.W_gateup, rk.act_h_nv, M_tot, dn_s2, rk.act_i_nv,
            (dn_s2 <= 0.0f) ? rk.d_mlp_act_bf16 : nullptr, s);
        if (dn_s2 <= 0.0f) {
          if (local_dyn_a4) {
            glimmer_tc::quantize_bf16_to_nvfp4(rk.d_mlp_act_bf16, M_tot, rk.inter_loc, 0.0f, rk.act_i_nv, s);
          } else {
            glimmer_attn::launch_kernel_pdl(
                k_tp_row_amax_bf16, dim3(static_cast<unsigned>(M_tot)), dim3(256u), 0, s,
                rk.d_mlp_act_bf16, rk.d_row_amax_local, M_tot, rk.inter_loc);
            comm.enqueue_allreduce_max_f32(r_idx, rk.d_row_amax_local, rk.d_row_amax_global, M_tot, s);
            glimmer_attn::launch_kernel_pdl(
                k_tp_quant_bf16_to_nvfp4_given_amax, dim3(static_cast<unsigned>(M_tot)), dim3(256u), 0, s,
                rk.d_mlp_act_bf16, rk.d_row_amax_global, rk.act_i_nv, M_tot, rk.inter_loc);
          }
        }
        tp_gemm_w4a4_down(
            rk, L.W_down, rk.act_i_nv, M_tot,
            bf16_ar ? rk.d_sub_out : nullptr, bf16_ar ? nullptr : rk.d_sub_out_f32, s);
      } else {
        glimmer_attn::launch_fused_postnorm_res_prenorm(
            rk.d_sub_out, rk.d_h, L.d_post_attn_ln_w, L.d_pre_ffn_ln_w,
            rk.d_h, rk.d_x_norm, M_tot, kTpHidden, cfg.post_norm_eps, cfg.rms_norm_eps, true, s);
        if (M_tot >= 2 && M_tot <= 64 && rk.d_mlp_gateup_bf16 != nullptr) {
          tp_gemm_w4a16(rk, L.W_gateup, rk.d_x_norm, M_tot, &rk.tma_f16_ws, rk.d_mlp_gateup_bf16, nullptr, s, nullptr);
          const int64_t tot_i = static_cast<int64_t>(M_tot) * rk.inter_loc;
          glimmer_tc::detail::k_swiglu_bf16_from_gate_up<<<
              static_cast<uint32_t>((tot_i + 255) / 256), 256u, 0, s>>>(
              rk.d_mlp_gateup_bf16, rk.d_mlp_act_bf16, M_tot, rk.inter_loc);
          tp_gemm_w4a16(
              rk, L.W_down, rk.d_mlp_act_bf16, M_tot, &rk.tma_f16_ws,
              bf16_ar ? rk.d_sub_out : nullptr, bf16_ar ? nullptr : rk.d_sub_out_f32, s, nullptr);
        } else {
          glimmer_tc::fused_gate_up_swiglu_w4a16(
              L.W_gateup, rk.d_x_norm, M_tot, rk.d_mlp_gateup_bf16, rk.d_mlp_act_bf16, s);
          glimmer_tc::gemm_nvfp4_w4a16_bf16(
              L.W_down, rk.d_mlp_act_bf16, M_tot,
              bf16_ar ? rk.d_sub_out : nullptr, bf16_ar ? nullptr : rk.d_sub_out_f32, s, 1.0f);
        }
      }
      comm.enqueue_allreduce_hidden(
          r_idx, rk.d_sub_out_f32, rk.d_sub_out, rk.d_sub_out, rk.d_nccl_tmp_f32, M_tot, s);
      if (il + 1 < cfg.num_hidden_layers) {
        glimmer_attn::launch_fused_postnorm_res_prenorm(
            rk.d_sub_out, rk.d_h, L.d_post_ffn_ln_w, rk.layers[il + 1].d_input_ln_w,
            rk.d_h, rk.d_x_norm, M_tot, kTpHidden, cfg.post_norm_eps, cfg.rms_norm_eps, true, s, pre_f16);
      } else {
        glimmer_attn::launch_fused_postnorm_res_prenorm(
            rk.d_sub_out, rk.d_h, L.d_post_ffn_ln_w, rk.d_final_norm_w,
            rk.d_h, rk.d_x_norm, M_tot, kTpHidden, cfg.post_norm_eps, cfg.rms_norm_eps, false, s, pre_f16);
      }
    }
  }

  // ---------------------------------------------------------------------------
  // Vocab-Parallel LM-Head (Greedy 8B/tok Argmax-u64 OR Full Logit Gather on R0)
  // Safely chunks materialize_logits at <= kTpMaxSlots (32) and greedy at <= 512
  // so rk.d_logits_local & comm.d_pinned_logits_stage NEVER overflow!
  // ---------------------------------------------------------------------------
  void enqueue_rank_lm_head(
      int32_t              r_idx,
      const __nv_bfloat16* d_final_h,
      int32_t              M_lm,
      bool                 materialize_logits,
      bool                 apply_softcap,
      float*               r0_dst_logits,   // [M_lm, V_full] on GPU 0 (or nullptr)
      int32_t*             r0_dst_argmax,   // [M_lm] on GPU 0 (or nullptr)
      float*               r0_dst_avals,    // [M_lm] on GPU 0 (or nullptr)
      const __half*        pre_x_f16,
      cudaStream_t         s) {
    if (M_lm <= 0) return;
    auto& rk = ranks[r_idx];

    if (!materialize_logits) {
      // Fast greedy vocab-parallel path:
      //   - M >= 2 (or deterministic M == 1): W10-L1 Zero-Logit-Spill FusedArgmaxLMHead
      //     (single weight pass for all M <= 64, ZERO global atomicMax contention, exact post-tanh
      //     tie-breaking using rk.W_lm.row_id_map = [v_offset .. v_offset + v_local - 1])
      //     followed by ONE single M-wide comm.enqueue_allreduce_max_u64_unpack (8B/tok, 1 barrier)!
      //   - M == 1 (!deterministic): TMA48 direct key pack + 1-CTA AllReduce-Max-u64 (8B/tok)!
      const float eff_softcap = apply_softcap ? cfg.final_logit_softcapping : 0.0f;
      const float eff_scale   = apply_softcap ? static_cast<float>(cfg.output_multiplier) : 1.0f;
      const float pre_scale   = (eff_softcap > 0.0f) ? (eff_scale / eff_softcap) : eff_scale;
      constexpr int32_t kMaxGreedyChunk = GlimmerTpComm::kCh1MaxStrideU64;

      for (int32_t m_off = 0; m_off < M_lm; m_off += kMaxGreedyChunk) {
        const int32_t cur_m   = std::min<int32_t>(kMaxGreedyChunk, M_lm - m_off);
        const __nv_bfloat16* h_ptr = d_final_h + static_cast<size_t>(m_off) * kTpHidden;
        const __half* pre_ptr      = (m_off == 0 && cur_m <= 64) ? pre_x_f16 : nullptr;

        static const bool tp_env_parity_strict_lm = []() {
          const char* ev = std::getenv("NEUTR_PARITY_STRICT");
          return (ev != nullptr && std::atoi(ev) != 0);
        }();
        const bool tp_parity_strict_lm = deterministic || tp_env_parity_strict_lm;
        bool fused_ok = false;
        const bool want_fused =
            (rk.fused_lm_ws.d_partial_top1 != nullptr) &&
            (rk.d_local_argmax_vals != nullptr) &&
            (tp_parity_strict_lm ? (cur_m >= 1) : (cur_m >= 2));
        if (want_fused) {
          // Single weight pass per <=64 tokens across sharded W_lm (row_id_map holds exact global IDs!)
          // Always pass non-null h_ptr alongside pre_ptr (reads BF16 / pre-converted FP16 on sm_120a/sm_121a)
          const cudaError_t f_err = glimmer_lmhead_fused::lmhead_argmax_fused_nvfp4(
              rk.W_lm, h_ptr, cur_m, &rk.fused_lm_ws,
              rk.d_local_argmax_ids, rk.d_local_argmax_vals,
              /*d_top4_ids=*/nullptr, /*d_top4_vals=*/nullptr,
              apply_softcap, eff_scale, eff_softcap, s, pre_ptr,
              /*v_blocks_override=*/0, /*force_mma_m1=*/(tp_parity_strict_lm && cur_m == 1));
          if (f_err == cudaSuccess) {
            k_tp_pack_argmax_keys_u64<<<static_cast<unsigned>((cur_m + 63) / 64), 64u, 0, s>>>(
                rk.d_local_argmax_vals, rk.d_local_argmax_ids, rk.lm_ws.d_argmax_keys, cur_m);
            fused_ok = true;
          } else {
            (void)cudaGetLastError();
          }
        }

        float ar_deferred_softcap = 0.0f;
        if (!fused_ok) {
          const int32_t n_ctas  = (rk.sm_count > 64 && cur_m <= 32) ? (rk.sm_count * 2) : rk.sm_count;
          const __nv_bfloat16* bf16_in = (cur_m == 1 && pre_ptr != nullptr) ? nullptr : h_ptr;
          const bool can_tma = (cur_m <= rk.lm_ws.max_M) && glimmer_hw::glimmer_device_profile().has_pdl_tma;

          if (can_tma) {
            glimmer_tma::ptx::launch_maybe_pdl<true>(
                glimmer_tc::detail::k_lm_head_init_keys,
                dim3(static_cast<unsigned>((cur_m + 31) / 32)), dim3(32u), 0, s,
                rk.lm_ws.d_argmax_keys, cur_m);
            glimmer_tma::lm_head_nvfp4_tma<true>(
                rk.W_lm, bf16_in, cur_m, &rk.tma_f16_ws,
                /*logits_f32_opt=*/nullptr,
                /*argmax_ids_opt=*/rk.d_local_argmax_ids,
                /*argmax_vals_opt=*/nullptr,
                &rk.lm_ws,
                apply_softcap,
                eff_scale,
                eff_softcap,
                s, n_ctas, 0, -1, /*init_and_unpack=*/false, pre_ptr);
            ar_deferred_softcap = 0.0f;  // lm_head_nvfp4_tma applied post-tanh softcap before packing keys
          } else {
            glimmer_tc::lm_head_nvfp4_bf16(
                rk.W_lm, h_ptr, cur_m, nullptr,
                rk.d_local_argmax_ids, nullptr, nullptr, nullptr, 1,
                &rk.lm_ws, true, pre_scale, 0.0f, s);
            ar_deferred_softcap = eff_softcap;
          }
        }
        comm.enqueue_allreduce_max_u64_unpack(
            r_idx, rk.lm_ws.d_argmax_keys,
            (r_idx == 0 && r0_dst_argmax != nullptr) ? (r0_dst_argmax + m_off) : nullptr,
            (r_idx == 0 && r0_dst_avals  != nullptr) ? (r0_dst_avals  + m_off) : nullptr,
            cur_m, ar_deferred_softcap, s);
      }
    } else {
      // Materialize [cur_m, v_local] FP32 logits in chunks <= kTpMaxSlots (32) to bound
      // rk.d_logits_local & comm.d_pinned_logits_stage cleanly with ZERO OOB!
      const float lm_sc  = apply_softcap ? static_cast<float>(cfg.output_multiplier) : 1.0f;
      const float lm_cap = apply_softcap ? cfg.final_logit_softcapping : 0.0f;

      for (int32_t m_off = 0; m_off < M_lm; m_off += kTpLogitsChunk) {
        const int32_t cur_m  = std::min<int32_t>(kTpLogitsChunk, M_lm - m_off);
        const int32_t n_ctas = (rk.sm_count > 64 && cur_m <= 32) ? (rk.sm_count * 2) : rk.sm_count;
        const __nv_bfloat16* h_ptr = d_final_h + static_cast<size_t>(m_off) * kTpHidden;
        const __half* pre_ptr = (pre_x_f16 != nullptr && m_off + cur_m <= 64)
                                    ? (pre_x_f16 + static_cast<size_t>(m_off) * kTpHidden)
                                    : nullptr;
        const __nv_bfloat16* bf16_in = (cur_m == 1 && pre_ptr != nullptr) ? nullptr : h_ptr;
        float* dst_logits_chunk = (r0_dst_logits != nullptr)
                                      ? (r0_dst_logits + static_cast<size_t>(m_off) * cfg.vocab_size)
                                      : nullptr;
        const bool can_tma = (cur_m <= 64) && glimmer_hw::glimmer_device_profile().has_pdl_tma;

        if (can_tma) {
          glimmer_tma::lm_head_nvfp4_tma<true>(
              rk.W_lm, bf16_in, cur_m, &rk.tma_f16_ws,
              rk.d_logits_local, nullptr, nullptr, &rk.lm_ws,
              apply_softcap, lm_sc, lm_cap,
              s, n_ctas, 0, -1, true, pre_ptr);
        } else {
          glimmer_tc::lm_head_nvfp4_bf16(
              rk.W_lm, h_ptr, cur_m, rk.d_logits_local, nullptr, nullptr, nullptr, nullptr, 1,
              &rk.lm_ws, apply_softcap, lm_sc, lm_cap, s);
        }
        // Scatter into Rank 0's destination (direct P2P or pinned zero-copy!)
        float* scatter_dst = comm.p2p_mesh_full ? dst_logits_chunk : comm.d_pinned_logits_stage;
        if (scatter_dst != nullptr) {
          const dim3 gsc(static_cast<unsigned>(((rk.v_local >> 2) + 255) / 256), static_cast<unsigned>(cur_m));
          k_tp_scatter_logits_f32<<<gsc, 256u, 0, s>>>(
              rk.d_logits_local, scatter_dst, cur_m, rk.v_local, rk.v_offset, cfg.vocab_size);
        }
        // Lightweight 1-CTA barrier on Channel 1b so Rank 0 knows all peers finished scattering!
        comm.enqueue_allreduce_max_u64_unpack(r_idx, rk.lm_ws.d_argmax_keys, nullptr, nullptr, 1, 0.0f, s);
        if (r_idx == 0 && !comm.p2p_mesh_full && dst_logits_chunk != nullptr && comm.h_pinned_logits_stage != nullptr) {
          cudaMemcpyAsync(dst_logits_chunk, comm.h_pinned_logits_stage,
                          static_cast<size_t>(cur_m) * cfg.vocab_size * sizeof(float),
                          cudaMemcpyHostToDevice, s);
        }
        // A3C-P0-2: Second symmetric barrier on non-P2P multi-chunk gather so peers do NOT overwrite
        // d_pinned_logits_stage with chunk k+1 while Rank 0 is still copying chunk k over PCIe!
        if (!comm.p2p_mesh_full && (m_off + cur_m < M_lm)) {
          comm.enqueue_allreduce_max_u64_unpack(r_idx, rk.lm_ws.d_argmax_keys, nullptr, nullptr, 1, 0.0f, s);
        }
        if (r_idx == 0 && r0_dst_argmax != nullptr && dst_logits_chunk != nullptr) {
          k_tp_argmax_f32<<<static_cast<unsigned>(cur_m), 256u, 0, s>>>(
              dst_logits_chunk,
              r0_dst_argmax + m_off,
              (r0_dst_avals != nullptr) ? (r0_dst_avals + m_off) : nullptr,
              cur_m, cfg.vocab_size);
        }
      }
    }
  }

  // ---------------------------------------------------------------------------
  // High-Level Engine Operations Called by GlimmerHandle
  // ---------------------------------------------------------------------------

  // Prefill one chunk (text OR pre-built VLM embeds on Rank 0's d_h)
  bool run_prefill_chunk(
      int32_t              slot_id,
      const int32_t*       h_tokens,           // [chunk] host tokens (used if !embeds_on_r0)
      const __nv_bfloat16* r0_vlm_embeds_opt,  // [chunk, 6656] on GPU 0 if VLM
      int32_t              chunk,
      int32_t              pos,
      bool                 capture_taps,
      float*               r0_df2_taps_opt,
      bool                 compute_last_lm,
      bool                 materialize_logits,
      bool                 apply_softcap,
      float*               r0_dst_logits,
      int32_t*             r0_dst_argmax,
      float*               r0_dst_avals,
      int32_t              tap_skip     = 0,
      int32_t              df2_taps_cap = kTpPrefillChunk,
      const ::neutr::orbital_tp::OrbitalForcedFrame* r0_orbital_frame_opt = nullptr,
      uint64_t             orbital_tier_commit_hash = 0ULL,
      __nv_bfloat16*       r0_dst_last_hidden = nullptr) {
    if (chunk <= 0 || chunk > kTpPrefillChunk) return false;
    if (r0_orbital_frame_opt != nullptr && orbital_tier_commit_hash != 0ULL) {
      constexpr int32_t kOrbL1Shift        = 5;     // glimmer_qsa4m::kQsa4ML1Shift (32-tok L1)
      constexpr int32_t kOrbL1Tokens       = 32;    // glimmer_qsa4m::kQsa4ML1Tokens
      constexpr int32_t kOrbPadLeft        = 64;    // glimmer_photon::GlimmerPhotonRuntime::kStage3bPadLeft
      constexpr int32_t kOrbPadRight       = 32;    // glimmer_photon::GlimmerPhotonRuntime::kStage3bPadRight
      constexpr int32_t kOrbMaxRefreshToks = 8192;  // glimmer_photon::GlimmerPhotonRuntime::kStage3bMaxRefresh
      const int32_t comp_end = (pos >= 0)
                                   ? static_cast<int32_t>(std::min<int64_t>(
                                         static_cast<int64_t>(max_ctx),
                                         static_cast<int64_t>(pos) + static_cast<int64_t>(chunk)))
                                   : 0;
      if (!broadcast_orbital_snapshot(
              r0_orbital_frame_opt, slot_id, orbital_tier_commit_hash,
              kOrbL1Shift, kOrbL1Tokens, kOrbPadLeft, kOrbPadRight,
              comp_end, kTpPrefillChunk, kOrbMaxRefreshToks)) {
        return false;
      }
    }
    if (materialize_logits && !comm.p2p_mesh_full) {
      if (!comm.ensure_pinned_logits_stage()) return false;
    }

    // If VLM pre-built embeds on GPU 0, broadcast [chunk, 6656] BF16 to ranks 1..W-1
    std::vector<uint16_t> h_vlm_bounce;
    if (r0_vlm_embeds_opt != nullptr) {
      const size_t emb_b = static_cast<size_t>(chunk) * kTpHidden * sizeof(__nv_bfloat16);
      (void)cudaSetDevice(dev_ids[0]);
      if (r0_vlm_embeds_opt != ranks[0].d_h) {
        cudaMemcpyAsync(ranks[0].d_h, r0_vlm_embeds_opt, emb_b, cudaMemcpyDeviceToDevice, ranks[0].stream);
      }
      if (comm.p2p_mesh_full) {
        (void)cudaStreamSynchronize(ranks[0].stream);
        for (int32_t r = 1; r < tp_size; ++r) {
          cudaMemcpyPeerAsync(ranks[r].d_h, dev_ids[r], ranks[0].d_h, dev_ids[0], emb_b, ranks[r].stream);
        }
      } else {
        h_vlm_bounce.resize(static_cast<size_t>(chunk) * kTpHidden);
        cudaMemcpyAsync(h_vlm_bounce.data(), ranks[0].d_h, emb_b, cudaMemcpyDeviceToHost, ranks[0].stream);
        (void)cudaStreamSynchronize(ranks[0].stream);
        for (int32_t r = 1; r < tp_size; ++r) {
          (void)cudaSetDevice(dev_ids[r]);
          cudaMemcpyAsync(ranks[r].d_h, h_vlm_bounce.data(), emb_b, cudaMemcpyHostToDevice, ranks[r].stream);
        }
        (void)cudaSetDevice(dev_ids[0]);
      }
    }

    pool.run_all([&](int32_t r) {
      auto& rk = ranks[r];
      if (r0_vlm_embeds_opt == nullptr) {
        cudaMemcpyAsync(rk.d_tok_ids, h_tokens, static_cast<size_t>(chunk) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, rk.stream);
      }
      enqueue_rank_base_layers(
          r, slot_id, rk.d_tok_ids, /*embeds_already_in_dh=*/(r0_vlm_embeds_opt != nullptr),
          chunk, nullptr, pos, capture_taps, r0_df2_taps_opt,
          /*stage_swa_for_spec=*/false, /*n_splits_override=*/0,
          /*use_tree_mask=*/false, nullptr, nullptr, rk.stream,
          nullptr, nullptr, tap_skip, df2_taps_cap);
      if (r == 0 && r0_dst_last_hidden != nullptr) {
        const __nv_bfloat16* last_h = rk.d_x_norm + static_cast<int64_t>(chunk - 1) * kTpHidden;
        cudaMemcpyAsync(r0_dst_last_hidden, last_h,
                        static_cast<size_t>(kTpHidden) * sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToDevice, rk.stream);
      }
      if (compute_last_lm) {
        const __nv_bfloat16* last_h = rk.d_x_norm + static_cast<int64_t>(chunk - 1) * kTpHidden;
        enqueue_rank_lm_head(
            r, last_h, 1, materialize_logits, apply_softcap,
            r0_dst_logits, r0_dst_argmax, r0_dst_avals, nullptr, rk.stream);
      }
    });
    return true;
  }

  // Zero-layer LM-Head resume from Rank 0's cached [1, kTpHidden] post-RMSNorm BF16 hidden state.
  bool run_lm_head_from_hidden(
      const __nv_bfloat16* r0_d_hidden,
      bool                 materialize_logits,
      bool                 apply_softcap,
      float*               r0_dst_logits,
      int32_t*             r0_dst_argmax,
      float*               r0_dst_avals) {
    if (!initialized || r0_d_hidden == nullptr) return false;
    if (materialize_logits && !comm.p2p_mesh_full) {
      if (!comm.ensure_pinned_logits_stage()) return false;
    }

    const size_t hid_b = static_cast<size_t>(kTpHidden) * sizeof(__nv_bfloat16);
    std::vector<uint16_t> h_bounce;
    (void)cudaSetDevice(dev_ids[0]);
    if (r0_d_hidden != ranks[0].d_x_norm) {
      if (cudaMemcpyAsync(ranks[0].d_x_norm, r0_d_hidden, hid_b,
                          cudaMemcpyDeviceToDevice, ranks[0].stream) != cudaSuccess) {
        return false;
      }
    }
    if (comm.p2p_mesh_full) {
      if (cudaStreamSynchronize(ranks[0].stream) != cudaSuccess) return false;
      for (int32_t r = 1; r < tp_size; ++r) {
        if (cudaMemcpyPeerAsync(ranks[r].d_x_norm, dev_ids[r], ranks[0].d_x_norm, dev_ids[0],
                                hid_b, ranks[r].stream) != cudaSuccess) {
          return false;
        }
      }
    } else {
      h_bounce.resize(static_cast<size_t>(kTpHidden));
      if (cudaMemcpyAsync(h_bounce.data(), ranks[0].d_x_norm, hid_b,
                          cudaMemcpyDeviceToHost, ranks[0].stream) != cudaSuccess ||
          cudaStreamSynchronize(ranks[0].stream) != cudaSuccess) {
        return false;
      }
      for (int32_t r = 1; r < tp_size; ++r) {
        (void)cudaSetDevice(dev_ids[r]);
        if (cudaMemcpyAsync(ranks[r].d_x_norm, h_bounce.data(), hid_b,
                            cudaMemcpyHostToDevice, ranks[r].stream) != cudaSuccess) {
          (void)cudaSetDevice(dev_ids[0]);
          return false;
        }
      }
      (void)cudaSetDevice(dev_ids[0]);
    }

    pool.run_all([&](int32_t r) {
      auto& rk = ranks[r];
      enqueue_rank_lm_head(
          r, rk.d_x_norm, 1, materialize_logits, apply_softcap,
          r0_dst_logits, r0_dst_argmax, r0_dst_avals, nullptr, rk.stream);
    });
    return true;
  }

  // Multi-GPU CUDA-Graphed M=1 Decode on Slot 0!
  bool run_decode_m1_slot0(
      int32_t  tok,
      int32_t  pos0,
      bool     capture_taps,
      float*   r0_df2_taps_opt,
      bool     materialize_logits,
      bool     apply_softcap,
      bool     allow_graph,
      float*   r0_dst_logits,
      int32_t* r0_dst_argmax,
      float*   r0_dst_avals) {
    if (!initialized || pos0 < 0 || pos0 >= max_ctx) return false;
    const bool can_graph = use_graphs && allow_graph && !materialize_logits && (comm.mode != TP_TRANS_NCCL);
    if (materialize_logits && !comm.p2p_mesh_full) {
      if (!comm.ensure_pinned_logits_stage()) return false;
    }

    TpM1GraphKey m1_key{};
    m1_key.capture_taps    = capture_taps;
    m1_key.apply_softcap   = apply_softcap;
    m1_key.r0_df2_taps_opt = r0_df2_taps_opt;
    m1_key.r0_dst_argmax   = r0_dst_argmax;
    m1_key.r0_dst_avals    = r0_dst_avals;

    bool all_m1_ready = true;
    for (int32_t r = 0; r < tp_size; ++r) {
      if (ranks[r].exec_m1 == nullptr) { all_m1_ready = false; break; }
    }
    if (can_graph && (!m1_graph_valid || !(m1_graph_key == m1_key) || !all_m1_ready)) {
      std::atomic<bool> ok{true};
      static const bool tp_env_parity_strict_m1 = []() {
        const char* ev = std::getenv("NEUTR_PARITY_STRICT");
        return (ev != nullptr && std::atoi(ev) != 0);
      }();
      const bool tp_parity_strict_m1 = deterministic || tp_env_parity_strict_m1;
      const int32_t m1_splits = deterministic
                                    ? 1
                                    : (tp_parity_strict_m1
                                           ? ((ranks[0].sm_count > 64 || !glimmer_hw::glimmer_device_profile().has_pdl_tma) ? 16 : 8)
                                           : std::min<int32_t>(glimmer_attn::kMaxSplits,
                                                               std::max<int32_t>(16, ranks[0].sm_count / 2)));
      uint64_t cap_sk_cnt  = 0ULL;
      uint64_t cap_pdl_cnt = 0ULL;
      sync_all_ranks();
      pool.run_all([&](int32_t r) {
        auto& rk = ranks[r];
        if (rk.exec_m1)  { cudaGraphExecDestroy(rk.exec_m1);  rk.exec_m1  = nullptr; }
        if (rk.graph_m1) { cudaGraphDestroy(rk.graph_m1);     rk.graph_m1 = nullptr; }
        if (cudaStreamBeginCapture(rk.stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
          ok.store(false); return;
        }
        enqueue_rank_base_layers(
            r, 0, rk.d_tok_ids, false, 1, rk.d_pos0_scalar, 0,
            capture_taps, r0_df2_taps_opt, false, /*n_splits_override=*/m1_splits,
            false, nullptr, nullptr, rk.stream,
            (r == 0) ? &cap_sk_cnt : nullptr,
            (r == 0) ? &cap_pdl_cnt : nullptr);
        enqueue_rank_lm_head(
            r, rk.d_x_norm, 1, false, apply_softcap,
            nullptr, r0_dst_argmax, r0_dst_avals, rk.tma_f16_ws.d_x_f16, rk.stream);
        const cudaError_t end_err = cudaStreamEndCapture(rk.stream, &rk.graph_m1);
        if (end_err != cudaSuccess || rk.graph_m1 == nullptr ||
            cudaGraphInstantiate(&rk.exec_m1, rk.graph_m1, 0) != cudaSuccess) {
          if (rk.graph_m1) { cudaGraphDestroy(rk.graph_m1); rk.graph_m1 = nullptr; }
          ok.store(false); return;
        }
        rk.m1_cap_taps = capture_taps;
      });
      if (!ok.load()) {
        invalidate_graphs();
        return false;
      }
      m1_graph_key                = m1_key;
      m1_graph_valid              = true;
      m1_graph_streamk_per_launch = cap_sk_cnt;
      m1_graph_pdl_per_launch     = cap_pdl_cnt;
      graph_captured              = true;
    }

    std::atomic<bool> ok{true};
    bool launched_graph = false;
    pool.run_all([&](int32_t r) {
      auto& rk = ranks[r];
      if (cudaMemcpyAsync(rk.d_tok_ids, &tok, sizeof(int32_t), cudaMemcpyHostToDevice, rk.stream) != cudaSuccess ||
          cudaMemcpyAsync(rk.d_pos0_scalar, &pos0, sizeof(int32_t), cudaMemcpyHostToDevice, rk.stream) != cudaSuccess) {
        ok.store(false);
        comm.signal_abort();
        return;
      }
      if (can_graph && m1_graph_valid && rk.exec_m1 != nullptr) {
        if (r == 0) launched_graph = true;
        if (cudaGraphLaunch(rk.exec_m1, rk.stream) != cudaSuccess) {
          ok.store(false);
          comm.signal_abort();
        }
      } else {
        enqueue_rank_base_layers(
            r, 0, rk.d_tok_ids, false, 1, rk.d_pos0_scalar, pos0,
            capture_taps, r0_df2_taps_opt, false, 0, false, nullptr, nullptr, rk.stream);
        enqueue_rank_lm_head(
            r, rk.d_x_norm, 1, materialize_logits, apply_softcap,
            r0_dst_logits, r0_dst_argmax, r0_dst_avals, rk.tma_f16_ws.d_x_f16, rk.stream);
        if (cudaGetLastError() != cudaSuccess) {
          ok.store(false);
          comm.signal_abort();
        }
      }
    });
    if (!ok.load()) {
      comm.signal_abort();
      sync_all_ranks();
      invalidate_graphs();
      return false;
    }
    if (launched_graph) {
      if (m1_graph_streamk_per_launch > 0ULL) {
        streamk_dispatches.fetch_add(m1_graph_streamk_per_launch, std::memory_order_relaxed);
      }
      if (m1_graph_pdl_per_launch > 0ULL) {
        pdl_attn_dispatches.fetch_add(m1_graph_pdl_per_launch, std::memory_order_relaxed);
      }
    }
    return true;
  }

  // Multi-GPU Batched Decode (B = 1..kTpMaxSlots independent slots)
  // Wave 10: Bucketed 8-entry LRU TP CUDA Graph cache for B <= 64 (0 ungraphed per-layer launches!)
  bool run_decode_batch(
      int32_t        B,
      const int32_t* h_tokens,
      const int32_t* h_slot_ids,
      const int32_t* h_pos_ids,
      float*         r0_df2_taps_opt,
      bool           materialize_logits,
      bool           apply_softcap,
      float*         r0_dst_logits,
      int32_t*       r0_dst_argmax,
      float*         r0_dst_avals) {
    if (!initialized || B <= 0 || B > kTpMaxSlots ||
        h_tokens == nullptr || h_slot_ids == nullptr || h_pos_ids == nullptr) {
      return false;
    }
    for (int32_t b = 0; b < B; ++b) {
      if (h_slot_ids[b] < 0 || h_slot_ids[b] >= max_slots ||
          h_pos_ids[b] < 0 || h_pos_ids[b] >= max_ctx) {
        return false;
      }
    }
    if (materialize_logits && !comm.p2p_mesh_full) {
      if (!comm.ensure_pinned_logits_stage()) return false;
    }

    const bool can_graph = use_graphs && !materialize_logits && (B <= kTpMaxGraphM) &&
                           (comm.mode != TP_TRANS_NCCL);
    TpBatchGraphKey bkey{};
    bkey.B               = B;
    bkey.capture_taps    = (r0_df2_taps_opt != nullptr);
    bkey.apply_softcap   = apply_softcap;
    bkey.r0_df2_taps_opt = r0_df2_taps_opt;
    bkey.r0_dst_argmax   = r0_dst_argmax;
    bkey.r0_dst_avals    = r0_dst_avals;

    auto all_ranks_batch_ready = [&](int32_t gi) -> bool {
      for (int32_t r = 0; r < tp_size; ++r) {
        if (ranks[r].exec_batch[gi] == nullptr) return false;
      }
      return true;
    };

    int32_t hit_gi = -1;
    if (can_graph) {
      for (int32_t gi = 0; gi < kTpBatchGraphCacheSize; ++gi) {
        if (batch_graph_valid[gi] && (batch_graph_keys[gi] == bkey) && all_ranks_batch_ready(gi)) {
          hit_gi = gi;
          break;
        }
      }
      // Capture immediately for canonical B in {1,2,4,8,16,32,48,64} or on repeated steady B
      // (avoids throwaway 1-shot graph capture during 1-step tail drain 63->61->58!)
      if (hit_gi < 0 && (tp_is_canonical_graph_m(B) || last_batch_graph_B == B)) {
        int32_t victim = -1;
        for (int32_t gi = 0; gi < kTpBatchGraphCacheSize; ++gi) {
          if (!batch_graph_valid[gi] || !all_ranks_batch_ready(gi)) { victim = gi; break; }
        }
        if (victim < 0) {
          victim = 0;
          for (int32_t gi = 1; gi < kTpBatchGraphCacheSize; ++gi) {
            if (batch_graph_lru[gi] < batch_graph_lru[victim]) victim = gi;
          }
        }
        sync_all_ranks();
        std::atomic<bool> cap_ok{true};
        pool.run_all([&](int32_t r) {
          auto& rk = ranks[r];
          if (rk.exec_batch[victim])  { cudaGraphExecDestroy(rk.exec_batch[victim]);  rk.exec_batch[victim]  = nullptr; }
          if (rk.graph_batch[victim]) { cudaGraphDestroy(rk.graph_batch[victim]);     rk.graph_batch[victim] = nullptr; }
          if (cudaStreamBeginCapture(rk.stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            cap_ok.store(false); return;
          }
          enqueue_rank_base_layers_batched(
              r, B, rk.d_tok_ids, rk.d_slot_ids_batch, rk.d_pos_ids_batch, r0_df2_taps_opt, rk.stream);
          enqueue_rank_lm_head(
              r, rk.d_x_norm, B, false, apply_softcap,
              nullptr, r0_dst_argmax, r0_dst_avals,
              (B >= 1 && B <= 64) ? rk.tma_f16_ws.d_x_f16 : nullptr, rk.stream);
          const cudaError_t end_err = cudaStreamEndCapture(rk.stream, &rk.graph_batch[victim]);
          if (end_err != cudaSuccess || rk.graph_batch[victim] == nullptr ||
              cudaGraphInstantiate(&rk.exec_batch[victim], rk.graph_batch[victim], 0) != cudaSuccess) {
            if (rk.graph_batch[victim]) { cudaGraphDestroy(rk.graph_batch[victim]); rk.graph_batch[victim] = nullptr; }
            cap_ok.store(false); return;
          }
        });
        if (cap_ok.load() && all_ranks_batch_ready(victim)) {
          batch_graph_keys[victim]  = bkey;
          batch_graph_valid[victim] = true;
          hit_gi                    = victim;
          graph_captured            = true;
        } else {
          pool.run_all([&](int32_t r) {
            auto& rk = ranks[r];
            if (rk.exec_batch[victim])  { cudaGraphExecDestroy(rk.exec_batch[victim]);  rk.exec_batch[victim]  = nullptr; }
            if (rk.graph_batch[victim]) { cudaGraphDestroy(rk.graph_batch[victim]);     rk.graph_batch[victim] = nullptr; }
          });
          batch_graph_valid[victim] = false;
        }
      }
      last_batch_graph_B = B;
    }

    const bool use_batch_graph =
        can_graph && hit_gi >= 0 && batch_graph_valid[hit_gi] && all_ranks_batch_ready(hit_gi);
    if (use_batch_graph) {
      batch_graph_lru[hit_gi] = ++batch_graph_tick;
    }

    std::atomic<bool> ok{true};
    pool.run_all([&](int32_t r) {
      auto& rk = ranks[r];
      if (cudaMemcpyAsync(rk.d_tok_ids, h_tokens, static_cast<size_t>(B) * sizeof(int32_t),
                          cudaMemcpyHostToDevice, rk.stream) != cudaSuccess ||
          cudaMemcpyAsync(rk.d_slot_ids_batch, h_slot_ids, static_cast<size_t>(B) * sizeof(int32_t),
                          cudaMemcpyHostToDevice, rk.stream) != cudaSuccess ||
          cudaMemcpyAsync(rk.d_pos_ids_batch, h_pos_ids, static_cast<size_t>(B) * sizeof(int32_t),
                          cudaMemcpyHostToDevice, rk.stream) != cudaSuccess) {
        ok.store(false);
        comm.signal_abort();
        return;
      }
      if (use_batch_graph) {
        if (ranks[r].exec_batch[hit_gi] == nullptr ||
            cudaGraphLaunch(ranks[r].exec_batch[hit_gi], rk.stream) != cudaSuccess) {
          ok.store(false);
          comm.signal_abort();
        }
      } else {
        enqueue_rank_base_layers_batched(
            r, B, rk.d_tok_ids, rk.d_slot_ids_batch, rk.d_pos_ids_batch, r0_df2_taps_opt, rk.stream);
        enqueue_rank_lm_head(
            r, rk.d_x_norm, B, materialize_logits, apply_softcap,
            r0_dst_logits, r0_dst_argmax, r0_dst_avals,
            (B >= 1 && B <= 64) ? rk.tma_f16_ws.d_x_f16 : nullptr, rk.stream);
        if (cudaGetLastError() != cudaSuccess) {
          ok.store(false);
          comm.signal_abort();
        }
      }
    });
    if (!ok.load()) {
      comm.signal_abort();
      sync_all_ranks();
      if (use_batch_graph && hit_gi >= 0) {
        pool.run_all([&](int32_t r) {
          auto& rk = ranks[r];
          if (rk.exec_batch[hit_gi])  { cudaGraphExecDestroy(rk.exec_batch[hit_gi]);  rk.exec_batch[hit_gi]  = nullptr; }
          if (rk.graph_batch[hit_gi]) { cudaGraphDestroy(rk.graph_batch[hit_gi]);     rk.graph_batch[hit_gi] = nullptr; }
        });
        batch_graph_valid[hit_gi] = false;
      }
      return false;
    }
    return true;
  }

  // ---------------------------------------------------------------------------
  // Zero-Host-Sync Multi-GPU CUDA-Graphed DFlash-2 / OmniTrie-64 Verify (M <= 64!)
  // Invoked directly from GlimmerBaseVerifyCallback on Rank 0's stream!
  // ---------------------------------------------------------------------------
  void run_verify_from_r0_dev(
      const glimmer::GlimmerVerifyRequest& req,
      float* r0_df2_taps,
      bool   apply_softcap) {
    const int32_t M = req.n_verify_tokens;
    if (!initialized || M <= 0 || M > kTpPrefillChunk) return;
    if (req.need_logits && !comm.p2p_mesh_full) {
      if (!comm.ensure_pinned_logits_stage()) return;
    }

    const bool can_graph = use_graphs && req.allow_graph && (M <= kTpMaxGraphM) && (comm.mode != TP_TRANS_NCCL);
    TpVerifyGraphKey key{};
    key.M               = M;
    key.is_tree         = req.is_tree;
    key.need_logits     = req.need_logits;
    key.capture_taps    = (r0_df2_taps != nullptr);
    key.apply_softcap   = apply_softcap;
    key.d_verify_tokens = req.d_verify_tokens;
    key.d_pos0          = req.d_pos0;
    key.d_tree_mask     = req.d_tree_mask;
    key.d_tree_depth    = req.d_tree_depth;
    key.d_verify_argmax = req.d_verify_argmax;
    key.d_verify_logits = req.d_verify_logits;
    key.d_df2_taps      = r0_df2_taps;

    auto enqueue_verify_body = [&](int32_t r) {
      auto& rk = ranks[r];
      // 1. GPU Broadcast verify metadata from Rank 0 -> Peers 1..W-1 (ZERO host sync!)
      comm.enqueue_bcast_verify_meta(
          r, req.d_verify_tokens, req.d_pos0, req.d_tree_mask, req.d_tree_depth,
          M, req.is_tree ? 1 : 0,
          rk.d_tok_ids, rk.d_pos0_scalar, rk.d_tree_mask_loc, rk.d_tree_depth_loc, rk.stream);

      const int32_t*  tok_ptr   = (r == 0) ? req.d_verify_tokens : rk.d_tok_ids;
      const int32_t*  pos_ptr   = (r == 0) ? req.d_pos0          : rk.d_pos0_scalar;
      const uint64_t* mask_ptr  = (r == 0) ? req.d_tree_mask     : rk.d_tree_mask_loc;
      const int32_t*  depth_ptr = (r == 0) ? req.d_tree_depth    : rk.d_tree_depth_loc;

      static const bool tp_env_parity_strict_vf = []() {
        const char* ev = std::getenv("NEUTR_PARITY_STRICT");
        return (ev != nullptr && std::atoi(ev) != 0);
      }();
      const bool tp_parity_strict_vf = deterministic || tp_env_parity_strict_vf;
      const int32_t vf_splits = tp_parity_strict_vf
                                    ? ((rk.sm_count > 64 || !glimmer_hw::glimmer_device_profile().has_pdl_tma) ? 16 : 8)
                                    : 8;
      // 2. Full 52-Layer TP Forward (with 1-KV-head SWA staging & Rank 0 5-tap capture)
      enqueue_rank_base_layers(
          r, 0, tok_ptr, false, M, pos_ptr, 0,
          /*capture_taps=*/(r0_df2_taps != nullptr), r0_df2_taps,
          /*stage_swa_for_spec=*/!req.is_tree, /*n_splits_override=*/vf_splits,
          /*use_tree_mask=*/req.is_tree, mask_ptr, depth_ptr, rk.stream);

      // 3. Vocab-Parallel LM-Head (8B/tok Argmax-u64 for greedy; scatter for sampled!)
      enqueue_rank_lm_head(
          r, rk.d_x_norm, M, req.need_logits, apply_softcap,
          req.d_verify_logits, req.d_verify_argmax, nullptr,
          (M >= 2 && M <= 64) ? rk.tma_f16_ws.d_x_f16 : nullptr, rk.stream);
    };

    // Wave 9 A1-2 / SB-2: 4-entry per-rank LRU TpVerifyGraphKey cache + all-rank non-null exec_verify guard!
    auto all_ranks_exec_ready = [&](int32_t gi) -> bool {
      for (int32_t r = 0; r < tp_size; ++r) {
        if (ranks[r].exec_verify[gi] == nullptr) return false;
      }
      return true;
    };
    int32_t hit_gi = -1;
    if (can_graph) {
      for (int32_t gi = 0; gi < kTpVerifyGraphCacheSize; ++gi) {
        if (verify_graph_valid[gi] && (verify_graph_keys[gi] == key) && all_ranks_exec_ready(gi)) {
          hit_gi = gi;
          break;
        }
      }
      if (hit_gi < 0) {
        int32_t victim = -1;
        for (int32_t gi = 0; gi < kTpVerifyGraphCacheSize; ++gi) {
          if (!verify_graph_valid[gi] || !all_ranks_exec_ready(gi)) { victim = gi; break; }
        }
        if (victim < 0) {
          victim = 0;
          for (int32_t gi = 1; gi < kTpVerifyGraphCacheSize; ++gi) {
            if (verify_graph_lru[gi] < verify_graph_lru[victim]) victim = gi;
          }
        }
        sync_all_ranks();
        std::atomic<bool> ok{true};
        pool.run_all([&](int32_t r) {
          auto& rk = ranks[r];
          if (rk.exec_verify[victim])  { cudaGraphExecDestroy(rk.exec_verify[victim]);  rk.exec_verify[victim]  = nullptr; }
          if (rk.graph_verify[victim]) { cudaGraphDestroy(rk.graph_verify[victim]);     rk.graph_verify[victim] = nullptr; }
          if (cudaStreamBeginCapture(rk.stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            ok.store(false); return;
          }
          enqueue_verify_body(r);
          const cudaError_t end_err = cudaStreamEndCapture(rk.stream, &rk.graph_verify[victim]);
          if (end_err != cudaSuccess || rk.graph_verify[victim] == nullptr ||
              cudaGraphInstantiate(&rk.exec_verify[victim], rk.graph_verify[victim], 0) != cudaSuccess) {
            if (rk.graph_verify[victim]) { cudaGraphDestroy(rk.graph_verify[victim]); rk.graph_verify[victim] = nullptr; }
            ok.store(false); return;
          }
        });
        if (ok.load() && all_ranks_exec_ready(victim)) {
          verify_graph_keys[victim]  = key;
          verify_graph_valid[victim] = true;
          hit_gi                     = victim;
          graph_captured             = true;
        } else {
          pool.run_all([&](int32_t r) {
            auto& rk = ranks[r];
            if (rk.exec_verify[victim])  { cudaGraphExecDestroy(rk.exec_verify[victim]);  rk.exec_verify[victim]  = nullptr; }
            if (rk.graph_verify[victim]) { cudaGraphDestroy(rk.graph_verify[victim]);     rk.graph_verify[victim] = nullptr; }
          });
          verify_graph_valid[victim] = false;
        }
      }
    }

    if (can_graph && hit_gi >= 0 && verify_graph_valid[hit_gi] && all_ranks_exec_ready(hit_gi)) {
      verify_graph_lru[hit_gi] = ++verify_graph_tick;
      std::atomic<bool> ok{true};
      pool.run_all([&](int32_t r) {
        if (ranks[r].exec_verify[hit_gi] == nullptr ||
            cudaGraphLaunch(ranks[r].exec_verify[hit_gi], ranks[r].stream) != cudaSuccess) {
          ok.store(false);
          comm.signal_abort();
        }
      });
      if (!ok.load()) {
        comm.signal_abort();
        sync_all_ranks();
        pool.run_all([&](int32_t r) {
          auto& rk = ranks[r];
          if (rk.exec_verify[hit_gi])  { cudaGraphExecDestroy(rk.exec_verify[hit_gi]);  rk.exec_verify[hit_gi]  = nullptr; }
          if (rk.graph_verify[hit_gi]) { cudaGraphDestroy(rk.graph_verify[hit_gi]);     rk.graph_verify[hit_gi] = nullptr; }
        });
        verify_graph_valid[hit_gi] = false;
        std::fprintf(stderr, "[glimmer-tp] ERROR: cudaGraphLaunch failed on verify slot %d; signaled peer abort & destroyed slot!\n", hit_gi);
      }
    } else {
      std::atomic<bool> ok{true};
      pool.run_all([&](int32_t r) {
        enqueue_verify_body(r);
        if (cudaGetLastError() != cudaSuccess) {
          ok.store(false);
          comm.signal_abort();
        }
      });
      if (!ok.load()) {
        comm.signal_abort();
        sync_all_ranks();
      }
    }
  }

  // Parallel SWA + Global Tree-16 Commit across all TP ranks (ZERO host sync!)
  void run_commit_from_r0_dev(const glimmer::GlimmerCommitContext& cctx) {
    const int32_t has_ti = (cctx.is_tree && cctx.d_accepted_tree_indices != nullptr) ? 1 : 0;
    pool.run_all([&](int32_t r) {
      auto& rk = ranks[r];
      comm.enqueue_bcast_commit_meta(
          r, cctx.d_prev_pos0, cctx.d_n_committed, cctx.d_accepted_tree_indices, has_ti,
          rk.d_prev_pos0_loc, rk.d_n_comm_loc, rk.d_tree_idx_loc, rk.stream);

      const int32_t* p0_ptr = (r == 0) ? cctx.d_prev_pos0             : rk.d_prev_pos0_loc;
      const int32_t* nc_ptr = (r == 0) ? cctx.d_n_committed           : rk.d_n_comm_loc;
      const int32_t* ti_ptr = has_ti ? ((r == 0) ? cctx.d_accepted_tree_indices : rk.d_tree_idx_loc)
                                     : nullptr;

      k_tp_commit_all_swa_staged<<<dim3(static_cast<unsigned>(cctx.n_verify_tokens),
                                        static_cast<unsigned>(kTpNumSwaLayers)),
                                   32u, 0, rk.stream>>>(
          rk.d_spec_swa_stage, kTpMaxBatchSpec,
          reinterpret_cast<uint8_t*>(rk.kv.swa_layer_ptr(0, 0)),
          rk.kv.swa_layer_bytes, p0_ptr, 0, nc_ptr, cctx.n_verify_tokens, ti_ptr);

      if (has_ti) {
        uint8_t* g_slot_base = rk.kv.global_base_bytes();
        if (rk.kv.cfg.global_mode == glimmer_attn::GlobalKVMode::NVFP4_UNIT) {
          k_tp_compact_global_tree64<true><<<static_cast<unsigned>(kTpNumGlobalLayers), 128u, 0, rk.stream>>>(
              g_slot_base, rk.kv.global_layer_bytes, p0_ptr, nc_ptr, ti_ptr);
        } else {
          k_tp_compact_global_tree64<false><<<static_cast<unsigned>(kTpNumGlobalLayers), 128u, 0, rk.stream>>>(
              g_slot_base, rk.kv.global_layer_bytes, p0_ptr, nc_ptr, ti_ptr);
        }
      }
    });
  }

  // Full TP Ragged Mixed-Batch Speculative Verify (Suite B B=2..32!)
  bool run_mixed_batch_verify(
      int32_t M_tot,
      const glimmer_mixed::GlimmerMixedBatchPlan& h_plan,
      const int32_t* r0_d_toks_packed,
      float* r0_df2_taps_opt,
      bool any_sampled,
      int32_t n_active,
      int32_t B_stride,
      int32_t* r0_d_argmax_out) {
    if (!initialized || M_tot <= 0 || M_tot > kTpMaxBatchSpec || r0_d_toks_packed == nullptr) {
      return false;
    }
    // Copy packed token IDs from GPU 0 to peers 1..W-1
    std::vector<int32_t> h_toks;
    const size_t tok_b = static_cast<size_t>(M_tot) * sizeof(int32_t);
    if (comm.p2p_mesh_full) {
      (void)cudaSetDevice(dev_ids[0]);
      (void)cudaStreamSynchronize(ranks[0].stream);
      for (int32_t r = 1; r < tp_size; ++r) {
        cudaMemcpyPeerAsync(ranks[r].d_tok_ids, dev_ids[r], r0_d_toks_packed, dev_ids[0], tok_b, ranks[r].stream);
      }
    } else {
      h_toks.resize(static_cast<size_t>(M_tot));
      (void)cudaSetDevice(dev_ids[0]);
      cudaMemcpyAsync(h_toks.data(), r0_d_toks_packed, tok_b, cudaMemcpyDeviceToHost, ranks[0].stream);
      (void)cudaStreamSynchronize(ranks[0].stream);
      for (int32_t r = 1; r < tp_size; ++r) {
        (void)cudaSetDevice(dev_ids[r]);
        cudaMemcpyAsync(ranks[r].d_tok_ids, h_toks.data(), tok_b, cudaMemcpyHostToDevice, ranks[r].stream);
      }
      (void)cudaSetDevice(dev_ids[0]);
    }

    pool.run_all([&](int32_t r) {
      auto& rk = ranks[r];
      std::memcpy(rk.batch_desc.h_plan_pinned, &h_plan, sizeof(h_plan));
      cudaMemcpyAsync(rk.batch_desc.d_plan, rk.batch_desc.h_plan_pinned,
                      sizeof(h_plan), cudaMemcpyHostToDevice, rk.stream);
      glimmer_mixed::launch_build_mixed_batch_desc(rk.batch_desc, rk.stream);

      const int32_t* tok_ptr = (r == 0) ? r0_d_toks_packed : rk.d_tok_ids;
      enqueue_rank_base_layers_mixed_batch(r, M_tot, tok_ptr, r0_df2_taps_opt, rk.stream);

      if (!any_sampled) {
        enqueue_rank_lm_head(
            r, rk.d_x_norm, M_tot, /*materialize_logits=*/false, /*apply_softcap=*/true,
            nullptr, r0_d_argmax_out, nullptr,
            (M_tot >= 2 && M_tot <= 64) ? rk.tma_f16_ws.d_x_f16 : nullptr, rk.stream);
      }
    });
    (void)n_active; (void)B_stride;
    return true;
  }

  // Materialize a sub-chunk of [sub_M, V] logits from rk.d_x_norm + row0*H onto Rank 0 (for sampled batch verify!)
  // Automatically chunks inside enqueue_rank_lm_head in slices <= kTpMaxSlots (32) with ZERO OOB!
  bool run_lm_head_chunk_from_xnorm(
      int32_t row0,
      int32_t sub_M,
      bool    apply_softcap,
      float*  r0_dst_logits) {
    if (!initialized || row0 < 0 || sub_M <= 0 || row0 + sub_M > kTpPrefillChunk || r0_dst_logits == nullptr) {
      return false;
    }
    if (!comm.p2p_mesh_full && !comm.ensure_pinned_logits_stage()) return false;
    pool.run_all([&](int32_t r) {
      auto& rk = ranks[r];
      enqueue_rank_lm_head(
          r, rk.d_x_norm + static_cast<int64_t>(row0) * kTpHidden, sub_M,
          /*materialize_logits=*/true, apply_softcap,
          r0_dst_logits, nullptr, nullptr, nullptr, rk.stream);
    });
    return true;
  }

  // Parallel Batched SWA Commit across all B slots & 39 SWA layers on all TP ranks
  void run_mixed_batch_commit_swa(
      int32_t n_active,
      const int32_t* h_slot_ids,
      const int32_t* h_pos,
      const int32_t* h_n_commit,
      int32_t B_stride) {
    if (!initialized || n_active <= 0 || n_active > kTpMaxSlots || B_stride <= 0 ||
        h_slot_ids == nullptr || h_pos == nullptr || h_n_commit == nullptr) {
      return;
    }
    pool.run_all([&](int32_t r) {
      auto& rk = ranks[r];
      cudaMemcpyAsync(rk.d_slot_ids_batch, h_slot_ids, static_cast<size_t>(n_active) * sizeof(int32_t),
                      cudaMemcpyHostToDevice, rk.stream);
      cudaMemcpyAsync(rk.d_pos_ids_batch, h_pos, static_cast<size_t>(n_active) * sizeof(int32_t),
                      cudaMemcpyHostToDevice, rk.stream);
      cudaMemcpyAsync(rk.d_n_commit_batch, h_n_commit, static_cast<size_t>(n_active) * sizeof(int32_t),
                      cudaMemcpyHostToDevice, rk.stream);
      k_tp_commit_all_swa_staged_batch<<<
          dim3(static_cast<unsigned>(B_stride), static_cast<unsigned>(kTpNumSwaLayers), static_cast<unsigned>(n_active)),
          32u, 0, rk.stream>>>(
          rk.d_spec_swa_stage, kTpMaxBatchSpec,
          reinterpret_cast<uint8_t*>(rk.kv.swa_base_ptr()),
          rk.kv.swa_slot_stride_bytes(), rk.kv.swa_layer_bytes,
          rk.d_slot_ids_batch, rk.d_pos_ids_batch, rk.d_n_commit_batch, B_stride);
    });
  }

  // ---------------------------------------------------------------------------
  // GPU & Host Prefix Cache Snapshots Across All TP Ranks
  // ---------------------------------------------------------------------------
  bool gpu_prefix_save(int32_t slot_id, int32_t prefix_slot_id, int32_t seq_len, size_t* out_kv_bytes) {
    if (!initialized || slot_id < 0 || slot_id >= max_slots || seq_len <= 0 || seq_len > max_ctx) {
      return false;
    }
    sync_all_ranks();
    const int32_t swa_toks = std::min<int32_t>(seq_len, kTpSwaWindow);
    const size_t swa_per_layer  = GlimmerTpHybridKVCache::tokens_to_blk16_bytes(swa_toks, sizeof(TpBF16Block16KV));
    const size_t glob_per_layer = GlimmerTpHybridKVCache::tokens_to_blk16_bytes(seq_len, ranks[0].kv.global_blk16_bytes);
    const size_t swa_tot  = static_cast<size_t>(kTpNumSwaLayers) * swa_per_layer;
    const size_t glob_tot = static_cast<size_t>(kTpNumGlobalLayers) * glob_per_layer;

    std::atomic<bool> ok{true};
    pool.run_all([&](int32_t r) {
      auto& rk = ranks[r];
      auto& ps = rk.gpu_prefixes[prefix_slot_id];
      ps.free_gpu(rk.dev_id);
      if (cudaMalloc(reinterpret_cast<void**>(&ps.d_swa), swa_tot) != cudaSuccess ||
          cudaMalloc(reinterpret_cast<void**>(&ps.d_global), glob_tot) != cudaSuccess) {
        ps.free_gpu(rk.dev_id);
        ok.store(false);
        return;
      }
      for (int32_t s = 0; s < kTpNumSwaLayers; ++s) {
        const uint8_t* src = reinterpret_cast<const uint8_t*>(rk.kv.swa_base_ptr()) +
                             (static_cast<size_t>(slot_id) * kTpNumSwaLayers + s) * rk.kv.swa_layer_bytes;
        cudaMemcpyAsync(reinterpret_cast<uint8_t*>(ps.d_swa) + static_cast<size_t>(s) * swa_per_layer,
                        src, swa_per_layer, cudaMemcpyDeviceToDevice, rk.stream);
      }
      for (int32_t g = 0; g < kTpNumGlobalLayers; ++g) {
        const uint8_t* src = rk.kv.global_base_bytes() +
                             (static_cast<size_t>(slot_id) * kTpNumGlobalLayers + g) * rk.kv.global_layer_bytes;
        cudaMemcpyAsync(reinterpret_cast<uint8_t*>(ps.d_global) + static_cast<size_t>(g) * glob_per_layer,
                        src, glob_per_layer, cudaMemcpyDeviceToDevice, rk.stream);
      }
      if (cudaStreamSynchronize(rk.stream) != cudaSuccess) {
        ps.free_gpu(rk.dev_id);
        ok.store(false);
        return;
      }
      ps.seq_len      = seq_len;
      ps.swa_bytes    = swa_tot;
      ps.global_bytes = glob_tot;
    });
    if (!ok.load()) {
      gpu_prefix_free(prefix_slot_id);
      return false;
    }
    if (out_kv_bytes) *out_kv_bytes = static_cast<size_t>(tp_size) * (swa_tot + glob_tot);
    return true;
  }

  bool gpu_prefix_load(int32_t slot_id, int32_t prefix_slot_id, int32_t* out_seq_len) {
    if (!initialized || slot_id < 0 || slot_id >= max_slots) return false;
    auto it0 = ranks[0].gpu_prefixes.find(prefix_slot_id);
    if (it0 == ranks[0].gpu_prefixes.end() || it0->second.seq_len <= 0 || it0->second.seq_len > max_ctx) return false;
    const int32_t seq_len = it0->second.seq_len;
    if (!ensure_slot_capacity(slot_id, seq_len)) return false;

    std::atomic<bool> ok{true};
    pool.run_all([&](int32_t r) {
      auto& rk = ranks[r];
      auto it = rk.gpu_prefixes.find(prefix_slot_id);
      if (it == rk.gpu_prefixes.end() || it->second.seq_len != seq_len) { ok.store(false); return; }
      const auto& ps = it->second;
      const size_t swa_pl  = ps.swa_bytes / static_cast<size_t>(kTpNumSwaLayers);
      const size_t glob_pl = ps.global_bytes / static_cast<size_t>(kTpNumGlobalLayers);
      for (int32_t s = 0; s < kTpNumSwaLayers; ++s) {
        uint8_t* dst = reinterpret_cast<uint8_t*>(rk.kv.swa_base_ptr()) +
                       (static_cast<size_t>(slot_id) * kTpNumSwaLayers + s) * rk.kv.swa_layer_bytes;
        cudaMemcpyAsync(dst, reinterpret_cast<const uint8_t*>(ps.d_swa) + static_cast<size_t>(s) * swa_pl,
                        swa_pl, cudaMemcpyDeviceToDevice, rk.stream);
      }
      for (int32_t g = 0; g < kTpNumGlobalLayers; ++g) {
        uint8_t* dst = rk.kv.global_base_bytes() +
                       (static_cast<size_t>(slot_id) * kTpNumGlobalLayers + g) * rk.kv.global_layer_bytes;
        cudaMemcpyAsync(dst, reinterpret_cast<const uint8_t*>(ps.d_global) + static_cast<size_t>(g) * glob_pl,
                        glob_pl, cudaMemcpyDeviceToDevice, rk.stream);
      }
      if (cudaStreamSynchronize(rk.stream) != cudaSuccess) ok.store(false);
    });
    if (ok.load() && out_seq_len) *out_seq_len = seq_len;
    return ok.load();
  }

  void gpu_prefix_free(int32_t prefix_slot_id) {
    if (!initialized) return;
    pool.run_all([&](int32_t r) {
      auto& rk = ranks[r];
      auto it = rk.gpu_prefixes.find(prefix_slot_id);
      if (it != rk.gpu_prefixes.end()) {
        it->second.free_gpu(rk.dev_id);
        rk.gpu_prefixes.erase(it);
      }
    });
  }

  // Canonical 2-KV-head Host Prefix Save/Load (100% binary-compatible with TP=1 GLMRPFX1!)
  bool host_prefix_save_kv(int32_t slot_id, int32_t seq_len, glimmer_attn::GlimmerKVPrefixSnapshot& out) const {
    if (!initialized || slot_id < 0 || slot_id >= max_slots || seq_len <= 0 || seq_len > max_ctx) {
      return false;
    }
    for (int32_t r = 0; r < tp_size; ++r) {
      (void)cudaSetDevice(ranks[r].dev_id);
      (void)cudaStreamSynchronize(ranks[r].stream);
    }
    const int32_t r_h0 = 0;
    const int32_t r_h1 = tp_size / 2;
    const int32_t swa_toks = std::min<int32_t>(seq_len, kTpSwaWindow);
    const int32_t swa_nblk = (swa_toks + 15) >> 4;
    const int32_t glb_nblk = (seq_len + 15) >> 4;
    const bool is_nvfp4 = (ranks[0].kv.cfg.global_mode == glimmer_attn::GlobalKVMode::NVFP4_UNIT);

    out.seq_len           = seq_len;
    out.num_swa_layers    = kTpNumSwaLayers;
    out.num_global_layers = kTpNumGlobalLayers;
    out.global_mode       = ranks[0].kv.cfg.global_mode;
    out.swa_host.resize(static_cast<size_t>(kTpNumSwaLayers) * swa_nblk * sizeof(glimmer_attn::BF16Block16KV));
    out.global_host.resize(static_cast<size_t>(kTpNumGlobalLayers) * glb_nblk *
                           (is_nvfp4 ? sizeof(glimmer_attn::NVFP4Block16KV) : sizeof(glimmer_attn::BF16Block16KV)));

    std::vector<TpBF16Block16KV> tmp_swa[2];
    tmp_swa[0].resize(static_cast<size_t>(swa_nblk));
    tmp_swa[1].resize(static_cast<size_t>(swa_nblk));
    for (int32_t s = 0; s < kTpNumSwaLayers; ++s) {
      for (int h = 0; h < 2; ++h) {
        const auto& rk = ranks[h == 0 ? r_h0 : r_h1];
        (void)cudaSetDevice(rk.dev_id);
        const uint8_t* src = reinterpret_cast<const uint8_t*>(rk.kv.swa_base_ptr()) +
                             (static_cast<size_t>(slot_id) * kTpNumSwaLayers + s) * rk.kv.swa_layer_bytes;
        if (cudaMemcpy(tmp_swa[h].data(), src, static_cast<size_t>(swa_nblk) * sizeof(TpBF16Block16KV),
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
          (void)cudaSetDevice(dev_ids[0]); return false;
        }
      }
      auto* dst_blks = reinterpret_cast<glimmer_attn::BF16Block16KV*>(out.swa_host.data()) +
                       static_cast<size_t>(s) * swa_nblk;
      for (int32_t b = 0; b < swa_nblk; ++b) {
        std::memcpy(&dst_blks[b].head[0], &tmp_swa[0][b], sizeof(TpBF16Block16KV));
        std::memcpy(&dst_blks[b].head[1], &tmp_swa[1][b], sizeof(TpBF16Block16KV));
      }
    }

    const size_t g_b1 = ranks[0].kv.global_blk16_bytes;
    std::vector<uint8_t> tmp_glb[2];
    tmp_glb[0].resize(static_cast<size_t>(glb_nblk) * g_b1);
    tmp_glb[1].resize(static_cast<size_t>(glb_nblk) * g_b1);
    for (int32_t g = 0; g < kTpNumGlobalLayers; ++g) {
      for (int h = 0; h < 2; ++h) {
        const auto& rk = ranks[h == 0 ? r_h0 : r_h1];
        (void)cudaSetDevice(rk.dev_id);
        const uint8_t* src = rk.kv.global_base_bytes() +
                             (static_cast<size_t>(slot_id) * kTpNumGlobalLayers + g) * rk.kv.global_layer_bytes;
        if (cudaMemcpy(tmp_glb[h].data(), src, static_cast<size_t>(glb_nblk) * g_b1,
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
          (void)cudaSetDevice(dev_ids[0]); return false;
        }
      }
      uint8_t* dst_layer = out.global_host.data() + static_cast<size_t>(g) * glb_nblk * (2 * g_b1);
      for (int32_t b = 0; b < glb_nblk; ++b) {
        std::memcpy(dst_layer + static_cast<size_t>(b) * (2 * g_b1),          tmp_glb[0].data() + static_cast<size_t>(b) * g_b1, g_b1);
        std::memcpy(dst_layer + static_cast<size_t>(b) * (2 * g_b1) + g_b1,   tmp_glb[1].data() + static_cast<size_t>(b) * g_b1, g_b1);
      }
    }
    (void)cudaSetDevice(dev_ids[0]);
    return true;
  }

  bool host_prefix_load_kv(int32_t slot_id, const glimmer_attn::GlimmerKVPrefixSnapshot& snap) {
    if (!initialized || slot_id < 0 || slot_id >= max_slots ||
        snap.seq_len <= 0 || snap.seq_len > max_ctx ||
        snap.num_swa_layers != kTpNumSwaLayers || snap.num_global_layers != kTpNumGlobalLayers ||
        snap.global_mode != ranks[0].kv.cfg.global_mode) {
      return false;
    }
    const int32_t swa_toks = std::min<int32_t>(snap.seq_len, kTpSwaWindow);
    const int32_t swa_nblk = (swa_toks + 15) >> 4;
    const int32_t glb_nblk = (snap.seq_len + 15) >> 4;
    const size_t  g_b1     = ranks[0].kv.global_blk16_bytes;
    const size_t  need_swa = static_cast<size_t>(kTpNumSwaLayers) * swa_nblk * sizeof(glimmer_attn::BF16Block16KV);
    const size_t  need_glb = static_cast<size_t>(kTpNumGlobalLayers) * glb_nblk * (2 * g_b1);
    if (snap.swa_host.size() < need_swa || snap.global_host.size() < need_glb) {
      return false;
    }
    if (!ensure_slot_capacity(slot_id, snap.seq_len)) return false;

    std::vector<TpBF16Block16KV> tmp_swa[2];
    tmp_swa[0].resize(static_cast<size_t>(swa_nblk));
    tmp_swa[1].resize(static_cast<size_t>(swa_nblk));
    for (int32_t s = 0; s < kTpNumSwaLayers; ++s) {
      const auto* src_blks = reinterpret_cast<const glimmer_attn::BF16Block16KV*>(snap.swa_host.data()) +
                             static_cast<size_t>(s) * swa_nblk;
      for (int32_t b = 0; b < swa_nblk; ++b) {
        std::memcpy(&tmp_swa[0][b], &src_blks[b].head[0], sizeof(TpBF16Block16KV));
        std::memcpy(&tmp_swa[1][b], &src_blks[b].head[1], sizeof(TpBF16Block16KV));
      }
      for (int32_t r = 0; r < tp_size; ++r) {
        auto& rk = ranks[r];
        (void)cudaSetDevice(rk.dev_id);
        uint8_t* dst = reinterpret_cast<uint8_t*>(rk.kv.swa_base_ptr()) +
                       (static_cast<size_t>(slot_id) * kTpNumSwaLayers + s) * rk.kv.swa_layer_bytes;
        if (cudaMemcpyAsync(dst, tmp_swa[rk.kv_head_global].data(),
                            static_cast<size_t>(swa_nblk) * sizeof(TpBF16Block16KV),
                            cudaMemcpyHostToDevice, rk.stream) != cudaSuccess) {
          (void)cudaSetDevice(dev_ids[0]); return false;
        }
      }
      sync_all_ranks();
    }

    std::vector<uint8_t> tmp_glb[2];
    tmp_glb[0].resize(static_cast<size_t>(glb_nblk) * g_b1);
    tmp_glb[1].resize(static_cast<size_t>(glb_nblk) * g_b1);
    for (int32_t g = 0; g < kTpNumGlobalLayers; ++g) {
      const uint8_t* src_layer = snap.global_host.data() + static_cast<size_t>(g) * glb_nblk * (2 * g_b1);
      for (int32_t b = 0; b < glb_nblk; ++b) {
        std::memcpy(tmp_glb[0].data() + static_cast<size_t>(b) * g_b1, src_layer + static_cast<size_t>(b) * (2 * g_b1), g_b1);
        std::memcpy(tmp_glb[1].data() + static_cast<size_t>(b) * g_b1, src_layer + static_cast<size_t>(b) * (2 * g_b1) + g_b1, g_b1);
      }
      for (int32_t r = 0; r < tp_size; ++r) {
        auto& rk = ranks[r];
        (void)cudaSetDevice(rk.dev_id);
        uint8_t* dst = rk.kv.global_base_bytes() +
                       (static_cast<size_t>(slot_id) * kTpNumGlobalLayers + g) * rk.kv.global_layer_bytes;
        if (cudaMemcpyAsync(dst, tmp_glb[rk.kv_head_global].data(),
                            static_cast<size_t>(glb_nblk) * g_b1,
                            cudaMemcpyHostToDevice, rk.stream) != cudaSuccess) {
          (void)cudaSetDevice(dev_ids[0]); return false;
        }
      }
      sync_all_ranks();
    }
    (void)cudaSetDevice(dev_ids[0]);
    return true;
  }

  void collect_vram_kv_bytes(size_t& out_kv_bytes, size_t& out_vram_bytes) const noexcept {
    size_t kv_tot = 0, vram_tot = 0;
    for (int32_t r = 0; r < tp_size; ++r) {
      const size_t rk_kv = ranks[r].kv.swa_physical_bytes() + ranks[r].kv.global_physical_bytes();
      kv_tot   += rk_kv;
      vram_tot += ranks[r].weight_vram + ranks[r].scratch_vram + rk_kv;
    }
    out_kv_bytes   = kv_tot;
    out_vram_bytes = vram_tot;
  }

  void get_stats(GlimmerTpStats* out) const noexcept {
    if (!out) return;
    std::memset(out, 0, sizeof(*out));
    out->tp_size        = tp_size;
    out->transport_mode = static_cast<int32_t>(comm.mode);
    out->p2p_mesh_full  = comm.p2p_mesh_full ? 1 : 0;
    out->ar_bf16_wire   = comm.ar_bf16_wire ? 1 : 0;
    out->allreduce_calls = comm.ar_calls.load(std::memory_order_relaxed);
    out->allreduce_bytes = comm.ar_bytes.load(std::memory_order_relaxed);
    out->allreduce_ms_est = comm.ar_ms_est;
    for (int32_t r = 0; r < tp_size && r < kMaxTp; ++r) {
      out->device_ids[r] = ranks[r].dev_id;
      out->sm_counts[r]  = ranks[r].sm_count;
      out->vram_bytes_per_rank[r] =
          ranks[r].weight_vram + ranks[r].scratch_vram +
          ranks[r].kv.swa_physical_bytes() + ranks[r].kv.global_physical_bytes();
    }
  }
};

