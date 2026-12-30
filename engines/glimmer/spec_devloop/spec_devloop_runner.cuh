// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/glimmer/strata_glimmer_spec_devloop.cuh (inside namespace glimmer).
// ============================================================================
// 5. GlimmerSpecDevLoopRunner — Conditional CUDA 13.0 WHILE + IF Orchestrator
// ============================================================================

template <typename TargetVerifyFn, typename InjectCtxFn, typename DraftFn = GlimmerDefaultDFlashDraftFn>
struct GlimmerSpecDevLoopRunner {
  GlimmerSpecDevLoopState* state       = nullptr;
  GlimmerNgramSamPool*     sam_pool    = nullptr;
  TargetVerifyFn           target_verify_fn;
  InjectCtxFn              inject_ctx_fn;
  DraftFn                  draft_fn;

  // Persistent Conditional CUDA 13.0 WHILE + IF(dflash_if) Graph Cache
  GlimmerCondWhileSpecLoop while_loop{};

  // Optional Wave 4 hooks (default nullptr -> 100% backwards compatible!)
  glimmer_grace::GlimmerCoherentSuffixMailbox* d_grace_mailbox     = nullptr;
  glimmer_grace::GlimmerCoherentCancelMask*    d_grace_cancel_mask = nullptr;
  const GlimmerNgramSamSlotState*              sam_shared_slot     = nullptr;

  // Optional additive GPU penalty/bias & exact top_logprobs hooks for B=1 spec_devloop (default off!)
  GlimmerSpecPenLogprobHooks                   pen_lp_hooks{};
  // Optional async MappedHost grammar mailbox hooks for B=1 spec_devloop (default off)
  GlimmerSpecAsyncGrammarHooks                 async_gram_hooks{};

  struct GraphKey {
    GlimmerSpecMode mode                = SPEC_GREEDY_CHAIN;
    int32_t         slot_id             = -1;
    int32_t         draft_k             = 0;
    int32_t         vocab_size          = 0;
    int32_t         sam_min_hit         = 0;
    bool            enable_sam          = false;
    bool            use_block_verify    = false;
    bool            enable_calib        = false;
    bool            target_has_argmax   = true;
    float           temperature         = 0.0f;
    float           top_p               = 1.0f;
    int32_t         top_k               = 0;
    float           min_p               = 0.0f;
    float           tree_branch_thresh  = 0.80f;
    float           tree_depth_decay    = 0.96f;
    int32_t         tree_max_kids       = 4;
    float           tree_logit_temp     = 3.2f;
    float           ze_beta             = 0.25f;
    float           hyperdrive_eps      = 0.0f;
    float           dflash_p_min        = 0.0f;
    int32_t         dflash_attn_splits  = 0;
    int32_t         is_neutr            = 0;
    float           viterbi_gamma       = 0.50f;
    bool            enable_bilinear_tree = true;
    int32_t         grace_min_match_len = 4;
    bool            enable_cascade_df2  = false;
    float           cascade_t_ver16_ms  = 58.0f;
    float           cascade_t_ver32_ms  = 74.0f;
    float           cascade_min_e1      = 7.0f;
    float           cascade_min_p_tail  = 0.75f;
    float           cascade_hyst        = 0.02f;
    int32_t         cascade_sam_min_len = 12;
    int32_t         hyperflash_max_hops = 2;
    float           hf_t_ver48_ms       = 70.0f;
    float           hf_t_ver64_ms       = 75.0f;
    int32_t         hf_sam64_min_len    = 24;
    bool            use_hyperlmhead_zero_mat = false;
    bool            cascade_allow_m32   = true;
    float           cascade_m32_margin  = 0.12f;
    float           cascade_min_ratio   = 1.35f;
    int32_t         cascade_tail_window = 3;
    int32_t         cascade_m32_warmup  = 2;
    bool            pen_active          = false;
    bool            pen_include_root    = true;
    int32_t         pen_num_slots       = 0;
    int32_t         pen_slot_id         = 0;
    const void*     pen_cfgs_ptr        = nullptr;
    const void*     pen_htok_ptr        = nullptr;
    const void*     pen_hcnt_ptr        = nullptr;
    const void*     pen_btok_ptr        = nullptr;
    const void*     pen_bval_ptr        = nullptr;
    const void*     pen_ov_ptr          = nullptr;
    bool            lp_active           = false;
    int32_t         lp_cap              = 0;
    int32_t         lp_top_k            = 0;
    const void*     lp_out_ptr          = nullptr;
    const void*     lp_cnt_ptr          = nullptr;
    bool            async_gram_active   = false;
    int32_t         async_gram_slot_id  = 0;
    const void*     async_gram_rt_ptr   = nullptr;
    const void*     async_gram_tp_i8    = nullptr;
    int32_t         tree64_m_budget     = kSpecTree64Nodes;
    int32_t         tree64_topology     = 0;
    float           tree64_calib_temp   = 1.50f;
    float           tree64_wide_temp    = 1.50f;
    float           tree64_deep_temp    = 1.25f;
    float           tree64_wide_p1_th   = 0.70f;
    float           tree64_deep_p1_th   = 0.85f;
    int32_t         tree64_wide_max_dep = 15;
    int32_t         tree64_d1_min       = 1;
    int32_t         tree64_d1_max       = 12;
    int32_t         tree64_d2_max       = 6;
    int32_t         tree64_d3_max       = 3;
    bool            enable_b51          = false;
    bool            enable_b62          = true;
    float           b51_lr_b            = 0.35f;
    float           b51_lr_bias         = 0.25f;
    float           b51_lr_a            = 0.04f;
    float           b51_weight_decay    = 0.002f;
    float           b51_margin_target   = 2.5f;
    float           b51_huber_delta     = 1.0f;
    float           b51_b_clamp         = 8.0f;
    float           b51_bias_clamp      = 6.0f;
    float           b51_a_clamp         = 0.25f;
    float           b51_logit_scale     = 1.0f;
    int32_t         b51_a_ranks         = 1;
    uint64_t        b51_gen             = 0ULL;
    const void*     b51_head_ptr        = nullptr;
    const void*     b51_hidden_f32_ptr  = nullptr;
    const void*     b51_d_slot_id       = nullptr;
    const void*     b51_d_slot_to_vocab = nullptr;
    const void*     b51_d_slot_age      = nullptr;
    const void*     b51_d_A_bf16        = nullptr;
    const void*     b51_d_A_fp32        = nullptr;
    const void*     b51_d_B_bf16        = nullptr;
    const void*     b51_d_B_fp32        = nullptr;
    const void*     b51_d_b_sess        = nullptr;
    const void*     b51_d_meta          = nullptr;
    const void*     sam_hdr_ptr         = nullptr;
    const void*     ext_logits_ptr      = nullptr;
    const void*     grace_mbox_ptr      = nullptr;
    const void*     grace_cancel_ptr    = nullptr;
    const void*     sam_shared_ptr      = nullptr;
    const void*     sm120_df2_lt_ptr     = nullptr;
    bool            sm120_df2_lt_init    = false;
    bool            sm120_df2_lt_lm      = false;

    bool operator==(const GraphKey& o) const noexcept {
      return mode                 == o.mode &&
             slot_id              == o.slot_id &&
             draft_k              == o.draft_k &&
             vocab_size           == o.vocab_size &&
             sam_min_hit          == o.sam_min_hit &&
             enable_sam           == o.enable_sam &&
             use_block_verify     == o.use_block_verify &&
             enable_calib         == o.enable_calib &&
             target_has_argmax    == o.target_has_argmax &&
             temperature          == o.temperature &&
             top_p                == o.top_p &&
             top_k                == o.top_k &&
             min_p                == o.min_p &&
             tree_branch_thresh   == o.tree_branch_thresh &&
             tree_depth_decay     == o.tree_depth_decay &&
             tree_max_kids        == o.tree_max_kids &&
             tree_logit_temp      == o.tree_logit_temp &&
             ze_beta              == o.ze_beta &&
             hyperdrive_eps       == o.hyperdrive_eps &&
             dflash_p_min         == o.dflash_p_min &&
             dflash_attn_splits   == o.dflash_attn_splits &&
             is_neutr             == o.is_neutr &&
             viterbi_gamma        == o.viterbi_gamma &&
             enable_bilinear_tree == o.enable_bilinear_tree &&
             grace_min_match_len  == o.grace_min_match_len &&
             enable_cascade_df2   == o.enable_cascade_df2 &&
             cascade_t_ver16_ms   == o.cascade_t_ver16_ms &&
             cascade_t_ver32_ms   == o.cascade_t_ver32_ms &&
             cascade_min_e1       == o.cascade_min_e1 &&
             cascade_min_p_tail   == o.cascade_min_p_tail &&
             cascade_hyst         == o.cascade_hyst &&
             cascade_sam_min_len  == o.cascade_sam_min_len &&
             hyperflash_max_hops  == o.hyperflash_max_hops &&
             hf_t_ver48_ms        == o.hf_t_ver48_ms &&
             hf_t_ver64_ms        == o.hf_t_ver64_ms &&
             hf_sam64_min_len     == o.hf_sam64_min_len &&
             use_hyperlmhead_zero_mat == o.use_hyperlmhead_zero_mat &&
             cascade_allow_m32    == o.cascade_allow_m32 &&
             cascade_m32_margin   == o.cascade_m32_margin &&
             cascade_min_ratio    == o.cascade_min_ratio &&
             cascade_tail_window  == o.cascade_tail_window &&
             cascade_m32_warmup   == o.cascade_m32_warmup &&
             pen_active           == o.pen_active &&
             pen_include_root     == o.pen_include_root &&
             pen_num_slots        == o.pen_num_slots &&
             pen_slot_id          == o.pen_slot_id &&
             pen_cfgs_ptr         == o.pen_cfgs_ptr &&
             pen_htok_ptr         == o.pen_htok_ptr &&
             pen_hcnt_ptr         == o.pen_hcnt_ptr &&
             pen_btok_ptr         == o.pen_btok_ptr &&
             pen_bval_ptr         == o.pen_bval_ptr &&
             pen_ov_ptr           == o.pen_ov_ptr &&
             lp_active            == o.lp_active &&
             lp_cap               == o.lp_cap &&
             lp_top_k             == o.lp_top_k &&
             lp_out_ptr           == o.lp_out_ptr &&
             lp_cnt_ptr           == o.lp_cnt_ptr &&
             async_gram_active    == o.async_gram_active &&
             async_gram_slot_id   == o.async_gram_slot_id &&
             async_gram_rt_ptr    == o.async_gram_rt_ptr &&
             async_gram_tp_i8     == o.async_gram_tp_i8 &&
             tree64_m_budget      == o.tree64_m_budget &&
             tree64_topology      == o.tree64_topology &&
             tree64_calib_temp    == o.tree64_calib_temp &&
             tree64_wide_temp     == o.tree64_wide_temp &&
             tree64_deep_temp     == o.tree64_deep_temp &&
             tree64_wide_p1_th    == o.tree64_wide_p1_th &&
             tree64_deep_p1_th    == o.tree64_deep_p1_th &&
             tree64_wide_max_dep  == o.tree64_wide_max_dep &&
             tree64_d1_min        == o.tree64_d1_min &&
             tree64_d1_max        == o.tree64_d1_max &&
             tree64_d2_max        == o.tree64_d2_max &&
             tree64_d3_max        == o.tree64_d3_max &&
             enable_b51           == o.enable_b51 &&
             enable_b62           == o.enable_b62 &&
             b51_lr_b             == o.b51_lr_b &&
             b51_lr_bias          == o.b51_lr_bias &&
             b51_lr_a             == o.b51_lr_a &&
             b51_weight_decay     == o.b51_weight_decay &&
             b51_margin_target    == o.b51_margin_target &&
             b51_huber_delta      == o.b51_huber_delta &&
             b51_b_clamp          == o.b51_b_clamp &&
             b51_bias_clamp       == o.b51_bias_clamp &&
             b51_a_clamp          == o.b51_a_clamp &&
             b51_logit_scale      == o.b51_logit_scale &&
             b51_a_ranks          == o.b51_a_ranks &&
             b51_gen              == o.b51_gen &&
             b51_head_ptr         == o.b51_head_ptr &&
             b51_hidden_f32_ptr   == o.b51_hidden_f32_ptr &&
             b51_d_slot_id        == o.b51_d_slot_id &&
             b51_d_slot_to_vocab  == o.b51_d_slot_to_vocab &&
             b51_d_slot_age       == o.b51_d_slot_age &&
             b51_d_A_bf16         == o.b51_d_A_bf16 &&
             b51_d_A_fp32         == o.b51_d_A_fp32 &&
             b51_d_B_bf16         == o.b51_d_B_bf16 &&
             b51_d_B_fp32         == o.b51_d_B_fp32 &&
             b51_d_b_sess         == o.b51_d_b_sess &&
             b51_d_meta           == o.b51_d_meta &&
             sam_hdr_ptr          == o.sam_hdr_ptr &&
             ext_logits_ptr       == o.ext_logits_ptr &&
             grace_mbox_ptr       == o.grace_mbox_ptr &&
             grace_cancel_ptr     == o.grace_cancel_ptr &&
             sam_shared_ptr       == o.sam_shared_ptr &&
             sm120_df2_lt_ptr      == o.sm120_df2_lt_ptr &&
             sm120_df2_lt_init     == o.sm120_df2_lt_init &&
             sm120_df2_lt_lm       == o.sm120_df2_lt_lm;
    }
    bool operator!=(const GraphKey& o) const noexcept { return !(*this == o); }
  };

  // Wave 10.6 Trap #2 Fix: 8-entry LRU graph cache (0 extra VRAM -> zero thrash across wide=64/balanced=32/deep=16/cascade!)
  static constexpr int32_t kMaxCachedWhileGraphs = 8;
  struct CachedWhileGraphEntry {
    GraphKey        key{};
    cudaGraphExec_t exec_g    = nullptr;
    uint64_t        last_used = 0ULL;
    bool            valid     = false;
  };
  CachedWhileGraphEntry graph_lru[kMaxCachedWhileGraphs]{};
  uint64_t              graph_lru_clock = 0ULL;

  GraphKey     cached_key{};
  bool         has_cached_graph = false;
  cudaStream_t fallback_stream  = nullptr;

  GlimmerSpecDevLoopRunner(
      GlimmerSpecDevLoopState* st,
      GlimmerNgramSamPool*     sam,
      TargetVerifyFn           verify_cb,
      InjectCtxFn              inject_cb,
      DraftFn                  draft_cb = DraftFn{})
      : state(st),
        sam_pool(sam),
        target_verify_fn(std::move(verify_cb)),
        inject_ctx_fn(std::move(inject_cb)),
        draft_fn(std::move(draft_cb)) {}

  ~GlimmerSpecDevLoopRunner() { destroy(); }
  GlimmerSpecDevLoopRunner(const GlimmerSpecDevLoopRunner&) = delete;
  GlimmerSpecDevLoopRunner& operator=(const GlimmerSpecDevLoopRunner&) = delete;

  // Wave 4-N5 Grace Coherent C2C Hooks (optional; invalidates graph cache on change)
  void set_grace_hooks(
      glimmer_grace::GlimmerCoherentSuffixMailbox* mbox,
      glimmer_grace::GlimmerCoherentCancelMask*    cancel_mask = nullptr) noexcept {
    if (d_grace_mailbox != mbox || d_grace_cancel_mask != cancel_mask) {
      d_grace_mailbox     = mbox;
      d_grace_cancel_mask = cancel_mask;
      invalidate_graph();
    }
  }

  // Wave 4 Cross-Slot Shared SAM Fallback Hook (device pointer from sam_pool->slot_state_dev_ptr(sid))
  void set_sam_shared_slot(const GlimmerNgramSamSlotState* d_shared_slot) noexcept {
    if (sam_shared_slot != d_shared_slot) {
      sam_shared_slot = d_shared_slot;
      invalidate_graph();
    }
  }

  // Optional additive GPU penalty/bias + exact top_logprobs hooks for B=1 speculative decoding.
  // All hook fields are encoded in GraphKey inside graph_lru[8], so switching
  // between neutral, penalty, and logprobs requests reuses cached graphs.
  void set_penalty_logprob_hooks(const GlimmerSpecPenLogprobHooks& hooks) noexcept {
    pen_lp_hooks = hooks;
  }

  void clear_penalty_logprob_hooks() noexcept {
    pen_lp_hooks = GlimmerSpecPenLogprobHooks{};
  }

  // All async grammar hook fields are encoded in GraphKey inside graph_lru[8],
  // so toggling constrained vs unconstrained requests hits the LRU cache.
  void set_async_grammar_hooks(const GlimmerSpecAsyncGrammarHooks& hooks) noexcept {
    async_gram_hooks = hooks;
  }

  void clear_async_grammar_hooks() noexcept {
    async_gram_hooks = GlimmerSpecAsyncGrammarHooks{};
  }

  void enqueue_async_grammar_publish(
      const int32_t* d_verify_tokens,
      const int32_t* d_tree_parent_i32,
      int32_t        n_verify,
      bool           is_tree,
      cudaStream_t   s) const {
#if defined(NEUTR_GRAMMAR_MAILBOX_DEFINE_KERNELS)
    if (!async_gram_hooks.enabled() || n_verify <= 0) return;
    neutr_grammar::MailboxRuntime* rt = async_gram_hooks.gm_rt;
    const int8_t* d_tp_i8 = nullptr;
    if (is_tree && d_tree_parent_i32 != nullptr && async_gram_hooks.d_tree_parent_i8 != nullptr) {
      const int32_t n_pack = (n_verify > neutr_grammar::NEUTR_GM_MAX_PROPOSED_TOKS)
                                 ? neutr_grammar::NEUTR_GM_MAX_PROPOSED_TOKS
                                 : n_verify;
      k_glimmer_pack_tree_parent_i8<<<1u, 64u, 0, s>>>(
          d_tree_parent_i32, async_gram_hooks.d_tree_parent_i8, n_pack);
      d_tp_i8 = async_gram_hooks.d_tree_parent_i8;
    }
    const uint64_t eff_gen = (rt->d_slot_gen != nullptr) ? 0ULL : async_gram_hooks.generation;
    neutr_grammar::k_neutr_grammar_publish_single<<<1u, 64u, 0, s>>>(
        rt->d_base,
        rt->d_cur_epoch,
        rt->d_slot_commit_seq,
        rt->d_slot_emitted_count,
        rt->d_slot_emitted_toks,
        rt->d_slot_active,
        rt->d_slot_gen,
        async_gram_hooks.slot_id,
        eff_gen,
        d_verify_tokens,
        n_verify,
        nullptr,
        d_tp_i8,
        (is_tree && d_tp_i8 != nullptr) ? 1 : 0);
#else
    (void)d_verify_tokens; (void)d_tree_parent_i32; (void)n_verify; (void)is_tree; (void)s;
#endif
  }

  void enqueue_async_grammar_wait_and_mask(
      float*       logits_ptr,
      int32_t      n_verify,
      int32_t      vocab_size,
      cudaStream_t s) const {
#if defined(NEUTR_GRAMMAR_MAILBOX_DEFINE_KERNELS)
    if (!async_gram_hooks.enabled() || logits_ptr == nullptr || n_verify <= 0 || vocab_size <= 0) return;
    neutr_grammar::MailboxRuntime* rt = async_gram_hooks.gm_rt;
    neutr_grammar::k_neutr_grammar_wait_ready<<<1u, 32u, 0, s>>>(
        rt->d_base,
        rt->d_cur_epoch,
        rt->d_fail_closed,
        state->d_stop_flag,
        rt->wall_clock_khz);
    const dim3 grid_mask(
        static_cast<unsigned>((vocab_size + 255) / 256),
        static_cast<unsigned>(n_verify));
    neutr_grammar::k_neutr_grammar_apply_compact_masks_f32<<<grid_mask, 256u, 0, s>>>(
        logits_ptr,
        vocab_size,
        vocab_size,
        /*row_base=*/0,
        rt->d_base,
        rt->d_cur_epoch,
        rt->d_fail_closed,
        -INFINITY,
        state->d_stop_flag);
#else
    (void)logits_ptr; (void)n_verify; (void)vocab_size; (void)s;
#endif
  }

  void enqueue_async_grammar_record_commit(cudaStream_t s) const {
#if defined(NEUTR_GRAMMAR_MAILBOX_DEFINE_KERNELS)
    if (!async_gram_hooks.enabled()) return;
    neutr_grammar::MailboxRuntime* rt = async_gram_hooks.gm_rt;
    neutr_grammar::k_neutr_grammar_record_commit_single<<<1u, 64u, 0, s>>>(
        rt->d_cur_epoch,
        async_gram_hooks.slot_id,
        state->d_round_n_emitted,
        state->d_round_emitted,
        rt->d_slot_commit_seq,
        rt->d_slot_emitted_count,
        rt->d_slot_emitted_toks,
        0,
        rt->d_fail_closed);
#else
    (void)s;
#endif
  }

  void enqueue_post_commit_pen_logprobs(
      const GlimmerSpecRoundConfig& cfg,
      int32_t                       n_verify,
      const float*                  logits_ptr,
      const int32_t*                d_verify_tokens_or_tree,
      const int32_t*                d_accepted_tree_indices,
      cudaStream_t                  s) const {
    if (pen_lp_hooks.logprobs_enabled() && logits_ptr != nullptr && n_verify > 0) {
      const float inv_t = (cfg.temperature > kSpecGreedyTempEps) ? (1.0f / cfg.temperature) : 1.0f;
      k_glimmer_extract_spec_emitted_logprobs<<<static_cast<uint32_t>(n_verify), 256u, 0, s>>>(
          logits_ptr,
          state->d_round_emitted,
          state->d_round_n_emitted,
          d_accepted_tree_indices,
          state->d_out_count,
          pen_lp_hooks.d_logprobs_out,
          pen_lp_hooks.d_logprobs_count,
          n_verify,
          cfg.vocab_size,
          pen_lp_hooks.logprobs_cap,
          pen_lp_hooks.logprobs_top_k,
          inv_t);
    }
    if (pen_lp_hooks.pen_enabled() && n_verify > 0) {
      k_glimmer_update_spec_pen_history<<<1u, 256u, 0, s>>>(
          pen_lp_hooks.d_pen_cfgs,
          pen_lp_hooks.d_pen_hist_tokens,
          pen_lp_hooks.d_pen_hist_counts,
          d_verify_tokens_or_tree,
          state->d_round_emitted,
          state->d_round_n_emitted,
          pen_lp_hooks.pen_slot_id,
          pen_lp_hooks.pen_num_slots,
          n_verify,
          cfg.vocab_size,
          pen_lp_hooks.include_root_in_prefix ? 1 : 0,
          pen_lp_hooks.d_pen_overflow_cnt);
    }
  }

  // Wave 4 Overlapped Low-Priority Context KV Injection Hooks (`s_ctx` + `ev_tap49`/`ev_ctx_done`)
  cudaError_t init_async_ctx_stream(cudaStream_t check_stream = nullptr) {
    if (state == nullptr || !state->initialized()) return cudaErrorInvalidValue;
    return state->init_async_ctx_stream(check_stream);
  }

  cudaError_t record_tap49_event(cudaStream_t main_stream) {
    if (state == nullptr || !state->initialized()) return cudaErrorInvalidValue;
    if (state->s_ctx == nullptr || state->ev_tap49 == nullptr) {
      cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
      const cudaError_t cap_q = cudaStreamIsCapturing(main_stream, &cs);
      if (cap_q != cudaSuccess) {
        (void)cudaGetLastError();
        return cudaErrorStreamCaptureUnsupported;
      }
      if (cs != cudaStreamCaptureStatusNone) {
        return cudaErrorStreamCaptureUnsupported;
      }
      cudaError_t ce = state->init_async_ctx_stream(main_stream);
      if (ce != cudaSuccess) return ce;
    }
    return cudaEventRecord(state->ev_tap49, main_stream);
  }

  cudaError_t launch_async_ctx_kv_stage(
      const GlimmerDFlash2Engine& dflash,
      const float*                d_target_hidden_5xH,
      int32_t                     M_max,
      int32_t                     is_neutr,
      strata::FastSplineTables    tbl,
      cudaStream_t                main_stream = nullptr) {
    if (state == nullptr || !state->initialized()) return cudaErrorInvalidValue;
    return enqueue_dflash_stage_ctx_kv_async(
        *state, dflash, d_target_hidden_5xH, M_max, is_neutr, tbl, main_stream);
  }

  cudaError_t enqueue_join_and_inject_staged_ctx_kv(
      const GlimmerDFlash2Engine& dflash,
      int32_t                     slot_id,
      int32_t                     M_max,
      const int32_t*              d_prev_pos0,
      const int32_t*              d_new_pos0,
      const int32_t*              d_n_committed,
      const int32_t*              d_tree_indices,
      int32_t                     is_neutr,
      strata::FastSplineTables    tbl,
      cudaStream_t                main_stream) const {
    if (state == nullptr || !state->initialized()) return cudaErrorInvalidValue;
    return enqueue_dflash_join_and_inject_staged_ctx_kv(
        *state, dflash, slot_id, M_max,
        d_prev_pos0, d_new_pos0, d_n_committed, d_tree_indices,
        is_neutr, tbl, main_stream);
  }

  void invalidate_graph() noexcept {
    while_loop.exec_g = nullptr;  // owned by graph_lru[]
    while_loop.destroy_graph();
    for (int32_t i = 0; i < kMaxCachedWhileGraphs; ++i) {
      if (graph_lru[i].exec_g != nullptr) {
        cudaGraphExecDestroy(graph_lru[i].exec_g);
        graph_lru[i].exec_g = nullptr;
      }
      graph_lru[i].valid     = false;
      graph_lru[i].last_used = 0ULL;
    }
    has_cached_graph = false;
  }

  void destroy() noexcept {
    invalidate_graph();
    while_loop.destroy();
    if (fallback_stream != nullptr) {
      cudaStreamDestroy(fallback_stream);
      fallback_stream = nullptr;
    }
  }

  // Ensure a non-default stream for CUDA Graph capture (legacy stream 0 cannot capture!)
  cudaError_t resolve_capture_stream(cudaStream_t user_stream, cudaStream_t& out_stream) {
    if (user_stream != nullptr) {
      out_stream = user_stream;
      return cudaSuccess;
    }
    if (fallback_stream == nullptr) {
      if (state != nullptr && state->sm_quota_partitioner != nullptr &&
          state->sm_quota_partitioner->active) {
        if (!state->sm_quota_partitioner->create_aux_stream(&fallback_stream, cudaStreamNonBlocking)) {
          return cudaErrorUnknown;
        }
      } else {
        cudaError_t ce = cudaStreamCreateWithFlags(&fallback_stream, cudaStreamNonBlocking);
        if (ce != cudaSuccess) return ce;
      }
    }
    out_stream = fallback_stream;
    return cudaSuccess;
  }

  // Helper: build launch init packet for B=1
  static GlimmerSingleLaunchInit make_single_init_packet(
      int32_t anchor_tok,
      int32_t pos0,
      const GlimmerSpecRoundConfig& cfg,
      uint64_t rng_state,
      int32_t slot_id = 0) noexcept {
    GlimmerSingleLaunchInit p{};
    p.anchor_tok     = anchor_tok;
    p.pos0           = pos0;
    p.draft_k        = cfg.draft_k;
    p.max_new_tokens = cfg.max_new_tokens;
    p.n_stop_ids     = cfg.n_stop_ids;
    p.stop_lo = make_int4(cfg.stop_ids[0], cfg.stop_ids[1], cfg.stop_ids[2], cfg.stop_ids[3]);
    p.stop_hi = make_int4(cfg.stop_ids[4], cfg.stop_ids[5], cfg.stop_ids[6], cfg.stop_ids[7]);

    // CRITICAL (Wave 9 Track 10 P0 5.10x Calibration Fix):
    // Muse Glimmer raw lm_head logits are 1/0.196116 = 5.10x larger than calibrated log-probs.
    // Tree modes (GREEDY_TREE16 & GREEDY_TREE64) MUST use calibrated `cfg.tree_logit_temp` (default 3.2f)
    // for softmax branch probabilities — NEVER uncalibrated T=1.0f (which collapses branching on 57/43 coin flips!).
    if (cfg.mode == SPEC_GREEDY_CHAIN) {
      p.dflash_temp   = 0.0f;
      p.dflash_greedy = 1;
      p.verify_temp   = 0.0f;
    } else if (cfg.mode == SPEC_GREEDY_TREE16 || cfg.mode == SPEC_GREEDY_TREE64) {
      p.dflash_temp   = cfg.tree_logit_temp;
      p.dflash_greedy = 0;
      p.verify_temp   = 0.0f;
    } else {
      const float t = (cfg.temperature > kSpecGreedyTempEps) ? cfg.temperature : 1.0f;
      p.dflash_temp   = t;
      p.dflash_greedy = 0;
      p.verify_temp   = t;
    }
    p.top_k     = cfg.top_k;
    p.top_p     = cfg.top_p;
    p.min_p     = cfg.min_p;
    p.rng_state = (rng_state != 0ULL) ? rng_state : cfg.req_seed;
    p.req_seed   = cfg.req_seed;
    p.slot_id    = slot_id;
    p.max_rounds = (cfg.max_rounds > 0) ? cfg.max_rounds : 1;
    return p;
  }

  // Enqueue the DFlash-2 draft body for B=1 (captured inside IF(h_dflash) or run eagerly on SAM miss!)
  void enqueue_single_dflash_body(
      const GlimmerSpecRoundConfig& cfg,
      cudaStream_t                  s,
      int32_t                       slot_id = 0) {
    constexpr bool kIsDefaultDFlash = std::is_same<DraftFn, GlimmerDefaultDFlashDraftFn>::value;
    const bool is_tree       = is_spec_tree_mode(cfg.mode);
    const bool is_tree64     = is_spec_tree64_mode(cfg.mode);
    const bool is_sampled    = is_spec_sampled_mode(cfg.mode);
    const bool need_probs    = is_tree || (cfg.mode == SPEC_SAMPLED_REJECTION);
    const bool use_calib     = is_sampled && cfg.enable_online_calib;
    const bool use_bilinear  = kIsDefaultDFlash && is_tree && !is_tree64 && cfg.enable_bilinear_tree;
    const bool use_omnitrie64 = kIsDefaultDFlash && is_tree64;
    const bool use_post_cal  = (!kIsDefaultDFlash) && use_calib;

    if (cfg.mode == SPEC_SAMPLED_REJECTION) {
      k_glimmer_gen_round_uniforms<<<1u, 32u, 0, s>>>(
          state->d_rng_state, 1, cfg.draft_k,
          use_post_cal ? state->d_walk_uniforms : nullptr,
          state->d_draft_uniforms,
          nullptr);
    }

    int32_t tmode = static_cast<int32_t>(glimmer_okc::TreeBuildMode::GREEDY_CONFIDENCE);
    float   decay = cfg.tree_depth_decay;
    if (cfg.mode == SPEC_SAMPLED_ZE) {
      tmode = static_cast<int32_t>(glimmer_okc::TreeBuildMode::ZERO_ENTROPY);
      decay = 1.0f;
    } else if (cfg.mode == SPEC_HYPERDRIVE_MZE) {
      tmode = static_cast<int32_t>(glimmer_okc::TreeBuildMode::MONOTONE_ZE);
      decay = 1.0f;
    }

    const bool has_sam_meta = (sam_pool != nullptr && cfg.enable_sam_bypass);
    if (is_tree64 && has_sam_meta) {
      k_glimmer_extract_sam_matched_len<<<1u, 32u, 0, s>>>(
          state->d_sam_meta, state->d_sam_matched_len, 1);
    }

    GlimmerDraftRequest dreq{};
    dreq.batch_size      = 1;
    dreq.draft_k         = cfg.draft_k;
    dreq.mode            = cfg.mode;
    dreq.need_cand_probs = need_probs && !use_bilinear && !use_omnitrie64;
    dreq.p_min           = cfg.dflash_p_min;
    dreq.attn_splits     = cfg.dflash_attn_splits;
    dreq.is_neutr        = cfg.is_neutr;
    dreq.d_slot_ids      = nullptr;
    dreq.d_anchor_toks   = state->d_anchor_tok;
    dreq.d_pos0          = state->d_pos0;
    dreq.d_temperatures  = (cfg.mode == SPEC_GREEDY_CHAIN) ? nullptr : state->d_temperatures;
    dreq.d_greedy_mask   = (cfg.mode == SPEC_GREEDY_CHAIN) ? nullptr : state->d_greedy_mask;
    dreq.d_uniforms      = (cfg.mode == SPEC_SAMPLED_REJECTION)
        ? (use_post_cal ? state->d_walk_uniforms : state->d_draft_uniforms)
        : nullptr;
    dreq.d_draft_out     = state->d_draft_toks;
    dreq.d_n_valid_out   = state->d_draft_len;
    dreq.d_cand_ids_out  = (dreq.need_cand_probs || use_omnitrie64) ? state->d_cand_ids : nullptr;
    dreq.d_cand_q_out    = (dreq.need_cand_probs || use_omnitrie64) ? state->d_cand_q   : nullptr;

    // Wave 4+9 inline OKC calibration, Viterbi lookahead, 2D Bilinear Tree-16, and OmniTrie-64!
    dreq.d_tau_depth          = use_calib ? state->calib.view.d_tau_depth : nullptr;
    dreq.viterbi_gamma        = (cfg.mode == SPEC_GREEDY_CHAIN || (is_tree && !is_tree64)) ? cfg.viterbi_gamma : 0.0f;
    dreq.build_bilinear_tree  = use_bilinear;
    dreq.tree_mode_int        = tmode;
    dreq.tree_branch_thresh   = cfg.tree_branch_thresh;
    dreq.tree_depth_decay     = decay;
    dreq.tree_logit_temp      = cfg.tree_logit_temp;
    dreq.ze_beta              = cfg.ze_beta;
    dreq.d_req_seeds          = state->d_req_seeds;
    dreq.req_seed_imm         = cfg.req_seed;
    dreq.tree_out             = state->tree.view;
    dreq.d_sam_toks           = state->d_draft_toks;  // aliasing-safe (read into SMEM before write!)
    dreq.d_sam_meta           = has_sam_meta ? state->d_sam_meta : nullptr;
    dreq.sam_min_branch_match = 3;
    dreq.build_omnitrie64     = use_omnitrie64;
    dreq.tree64_cfg           = cfg.make_tree64_cfg();
    dreq.tree64_out           = state->omni_tree64.view;
    dreq.d_sam_len            = has_sam_meta ? state->d_draft_len : nullptr;
    dreq.d_sam_matched_len    = has_sam_meta ? state->d_sam_matched_len : nullptr;
    dreq.d_b62_branch         = (slot_id == 0 && cfg.enable_b62_shifted_suffix) ? state->d_b62_branch : nullptr;
    dreq.b51_head             = (slot_id == 0 && cfg.enable_b51_online_head) ? state->b51_head_view : nullptr;
    dreq.b51_logit_scale      = cfg.b51_cfg.logit_scale;

    draft_fn(dreq, s);

    if (use_post_cal) {
      // Custom/mock DraftFn path: re-temper raw q -> q_cal externally
      k_glimmer_apply_calib_and_sample<<<dim3(1u, static_cast<uint32_t>(cfg.draft_k)), 32u, 0, s>>>(
          state->d_cand_ids, state->d_cand_q, state->calib.view.d_tau_depth,
          (cfg.mode == SPEC_SAMPLED_REJECTION) ? state->d_draft_uniforms : nullptr,
          state->d_bypass_flag,
          cfg.draft_k, kSpecMaxCands,
          (cfg.mode == SPEC_SAMPLED_REJECTION) ? state->d_draft_toks : nullptr,
          state->d_cand_q_cal);
    }

    if (is_tree64 && !use_omnitrie64) {
      // Custom/mock DraftFn path for SPEC_GREEDY_TREE64: build OmniTrie-64 directly from d_cand_ids/d_cand_q!
      glimmer_tree64::k_build_omnitrie64_from_trellis<<<1u, 256u, 0, s>>>(
          nullptr, state->d_cand_ids, state->d_cand_q, state->d_anchor_tok,
          1, cfg.draft_k, kSpecMaxCands, kSpecMaxCands, cfg.vocab_size,
          cfg.make_tree64_cfg(), state->omni_tree64.view, state->d_draft_toks,
          has_sam_meta ? state->d_draft_toks : nullptr,
          has_sam_meta ? state->d_draft_len : nullptr,
          has_sam_meta ? state->d_sam_matched_len : nullptr,
          cfg.enable_b62_shifted_suffix ? state->d_b62_branch : nullptr);
    } else if (is_tree && !is_tree64 && !use_bilinear) {
      const float* q_tree = use_post_cal ? state->d_cand_q_cal : state->d_cand_q;
      glimmer_okc::k_build_dflash_tree16<<<1u, 32u, 0, s>>>(
          state->d_anchor_tok, 0,
          state->d_cand_ids, q_tree, nullptr,
          cfg.draft_k, kSpecMaxCands,
          tmode, cfg.tree_branch_thresh, decay, cfg.tree_max_kids,
          state->d_req_seeds, cfg.req_seed,
          state->d_pos0, 0, cfg.ze_beta, state->tree.view);
    }
  }

  // Enqueue the post-draft target verify + commit + inject_ctx + SAM ingest for B=1
  void enqueue_single_post_draft(
      int32_t                       slot_id,
      const GlimmerSpecRoundConfig& cfg,
      float*                        ext_verify_logits,
      GlimmerCondWhileCtrlBlock*    d_while_ctrl,
      cudaStream_t                  s,
      bool                          count_m16_step = true) {
    constexpr bool kIsDefaultDFlash = std::is_same<DraftFn, GlimmerDefaultDFlashDraftFn>::value;
    const bool    is_tree         = is_spec_tree_mode(cfg.mode);
    const bool    is_tree64       = is_spec_tree64_mode(cfg.mode);
    const bool    need_pen        = pen_lp_hooks.pen_enabled();
    const bool    need_lp         = pen_lp_hooks.logprobs_enabled();
    const bool    need_async_gram = async_gram_hooks.enabled();
    const bool    is_ze_mode      = (cfg.mode == SPEC_SAMPLED_ZE);
    const bool    is_filtered_ze  = (cfg.top_k > 0 && cfg.top_k < cfg.vocab_size) ||
                                    (cfg.top_p > 0.0f && cfg.top_p < 1.0f) ||
                                    (cfg.min_p > 0.0f);
    const int32_t n_verify        = is_tree64 ? cfg.tree64_m_budget : (is_tree ? kSpecTreeNodes : (cfg.draft_k + 1));
    const bool    use_zero_mat_ze = cfg.use_hyperlmhead_zero_mat && is_ze_mode && is_tree && !is_tree64 &&
                                    !is_filtered_ze && (n_verify >= 1 && n_verify <= kSpecTree64Nodes) &&
                                    !need_pen && !need_lp && !need_async_gram && cfg.target_writes_argmax;
    const bool    need_logits     = (is_spec_sampled_mode(cfg.mode) && !use_zero_mat_ze) ||
                                    !cfg.target_writes_argmax || need_pen || need_lp || need_async_gram;
    float*        logits_ptr      = (ext_verify_logits != nullptr) ? ext_verify_logits : state->d_verify_logits;

    if (is_tree64) {
      // If SAM or Grace bypassed DFlash-2, pack linear draft (up to n_verify - 1 <= 63!) into OmniTrie-64 in 2 warps!
      int32_t tree64_max_k = std::max<int32_t>(1, std::min<int32_t>(n_verify - 1, kSpecMaxVerifyNodes - 1));
      if (need_async_gram && tree64_max_k > neutr_grammar::NEUTR_GM_MAX_COMMIT_TOKS - 1) {
        tree64_max_k = neutr_grammar::NEUTR_GM_MAX_COMMIT_TOKS - 1;
      }
      glimmer_tree64::k_glimmer_chain_to_tree64<<<1u, 64u, 0, s>>>(
          1, tree64_max_k, kSpecMaxVerifyNodes, cfg.vocab_size,
          state->d_anchor_tok, state->d_draft_toks, state->d_draft_len,
          state->d_bypass_flag, /*only_when_bypass=*/1, n_verify, state->omni_tree64.view);
    } else if (is_tree) {
      // If SAM or Grace bypassed DFlash-2, turn linear draft into a 16-node linear tree in 1 warp!
      k_glimmer_chain_to_tree16<<<1u, 32u, 0, s>>>(
          1, cfg.draft_k, cfg.vocab_size,
          state->d_anchor_tok, state->d_draft_toks, state->d_draft_len,
          state->d_bypass_flag, /*only_when_bypass=*/1, state->tree.view);
      k_glimmer_widen_tree16_mask_u64<<<1u, 32u, 0, s>>>(
          state->tree.view.d_tree_mask, state->d_tree16_mask_u64, 1);
    } else {
      k_glimmer_prep_verify_chain<<<1u, 32u, 0, s>>>(
          1, cfg.draft_k, cfg.vocab_size,
          state->d_anchor_tok, state->d_draft_toks, state->d_pos0,
          state->d_prev_pos0, state->d_verify_tokens);
    }
    if (count_m16_step && !is_tree64 && state->d_cascade_step_counts != nullptr) {
      k_glimmer_cascade_count_m16<<<1u, 32u, 0, s>>>(state->d_cascade_step_counts, state->d_hf_step_counts);
    }

    // Target 52-layer forward pass
    GlimmerVerifyRequest vreq{};
    vreq.batch_size      = 1;
    vreq.draft_k         = cfg.draft_k;
    vreq.n_verify_tokens = n_verify;
    vreq.tree_stride     = is_tree64 ? kSpecTree64Nodes : (is_tree ? kSpecTreeNodes : 0);
    vreq.mode            = cfg.mode;
    vreq.is_tree         = is_tree;
    vreq.need_logits     = need_logits;
    vreq.allow_graph     = cfg.allow_verify_graph;
    vreq.d_slot_ids      = nullptr;
    vreq.d_verify_tokens = is_tree64 ? state->omni_tree64.view.d_tree_tokens
                                     : (is_tree ? state->tree.view.d_tree_tokens : state->d_verify_tokens);
    vreq.d_pos0          = state->d_pos0;
    vreq.d_draft_len     = state->d_draft_len;
    vreq.d_bypass_flag   = state->d_bypass_flag;
    vreq.d_tree_parent   = is_tree64 ? state->omni_tree64.view.d_tree_parent
                                     : (is_tree ? state->tree.view.d_tree_parent : nullptr);
    vreq.d_tree_depth    = is_tree64 ? state->omni_tree64.view.d_tree_depth
                                     : (is_tree ? state->tree.view.d_tree_depth  : nullptr);
    vreq.d_tree_mask     = is_tree64 ? state->omni_tree64.view.d_tree_mask
                                     : (is_tree ? state->d_tree16_mask_u64       : nullptr);
    vreq.d_cascade_mode     = nullptr;
    vreq.d_verify_logits    = logits_ptr;
    vreq.d_verify_argmax    = state->d_verify_argmax;
    vreq.ze_online_zero_mat = use_zero_mat_ze;
    vreq.ze_temperature     = cfg.temperature;
    vreq.ze_top_k           = cfg.top_k;
    vreq.ze_top_p           = cfg.top_p;
    vreq.ze_min_p           = cfg.min_p;
    vreq.d_ze_req_seeds     = state->d_req_seeds;
    vreq.ze_req_seed_imm    = cfg.req_seed;

    if (need_async_gram) {
      enqueue_async_grammar_publish(vreq.d_verify_tokens, vreq.d_tree_parent, n_verify, is_tree, s);
    }

    target_verify_fn(vreq, s);

    if (need_pen && logits_ptr != nullptr) {
      k_glimmer_apply_spec_penalties_exact<<<static_cast<uint32_t>(n_verify), 128u, 0, s>>>(
          logits_ptr,
          pen_lp_hooks.d_pen_cfgs,
          pen_lp_hooks.d_pen_hist_tokens,
          pen_lp_hooks.d_pen_hist_counts,
          pen_lp_hooks.d_pen_bias_tokens,
          pen_lp_hooks.d_pen_bias_vals,
          vreq.d_verify_tokens,
          vreq.d_tree_parent,
          pen_lp_hooks.pen_slot_id,
          pen_lp_hooks.pen_num_slots,
          n_verify,
          cfg.vocab_size,
          pen_lp_hooks.include_root_in_prefix ? 1 : 0);
    }

    if (need_async_gram && logits_ptr != nullptr) {
      enqueue_async_grammar_wait_and_mask(logits_ptr, n_verify, cfg.vocab_size, s);
    }

    if (!is_spec_sampled_mode(cfg.mode) && (need_pen || need_async_gram || !cfg.target_writes_argmax) && logits_ptr != nullptr) {
      k_glimmer_argmax_logits<<<static_cast<uint32_t>(n_verify), 256u, 0, s>>>(
          logits_ptr, n_verify, cfg.vocab_size, state->d_verify_argmax);
    }

    // Mode-specific GPU verify + zero-host-sync commit
    if (cfg.mode == SPEC_GREEDY_CHAIN) {
      // Safety guard: d_verify_p_draft/d_verify_p_top1 are zero-allocated and never written
      // by target verify; force hd_eps = 0.0f on SPEC_GREEDY_CHAIN so :8086 stays strictly lossless & valid!
      const float hd_eps = 0.0f;
      k_glimmer_verify_greedy_chain<<<1u, 32u, 0, s>>>(
          state->d_verify_argmax,
          state->d_draft_toks,
          state->d_draft_len,
          state->d_bypass_flag,
          cfg.draft_k,
          n_verify,
          state->d_out_tokens,
          state->max_gen,
          state->d_out_count,
          state->d_max_new_tokens,
          cfg.max_new_tokens,
          state->d_stop_ids,
          state->d_n_stop_ids,
          cfg.n_stop_ids,
          state->d_anchor_tok,
          state->d_pos0,
          state->d_prev_pos0,
          state->d_n_accepted,
          state->d_total_accepted,
          state->d_bonus_tok,
          state->d_round_emitted,
          state->d_round_n_emitted,
          state->d_stop_flag,
          d_while_ctrl,
          state->d_stats,
          nullptr,
          nullptr,
          hd_eps,
          cfg.hyperdrive.lenient_p_floor,
          cfg.hyperdrive.lenient_p_top1_ceil,
          cfg.hyperdrive.lenient_max_streak,
          state->d_lenient_streak);
    } else if (cfg.mode == SPEC_GREEDY_TREE64) {
      // Wave 9 Strict 0.000000 KL 64-Node Exact Tree Verify + Zero-Host-Sync Commit + B6-2 + B5-1!
      glimmer_tree64::k_glimmer_verify_greedy_tree64<<<1u, 64u, 0, s>>>(
          state->omni_tree64.view, state->d_verify_argmax, n_verify);
      k_glimmer_commit_verified_round<<<1u, 32u, 0, s>>>(
          state->omni_tree64.view.d_out_toks,
          state->omni_tree64.view.d_n_accepted,
          state->omni_tree64.view.d_bonus_tok,
          state->d_draft_len,
          state->d_bypass_flag,
          cfg.draft_k,
          kSpecTree64Nodes,
          static_cast<int32_t>(cfg.mode),
          state->d_out_tokens,
          state->max_gen,
          state->d_out_count,
          state->d_max_new_tokens,
          cfg.max_new_tokens,
          state->d_stop_ids,
          state->d_n_stop_ids,
          cfg.n_stop_ids,
          state->d_anchor_tok,
          state->d_pos0,
          state->d_prev_pos0,
          state->d_n_accepted,
          state->d_total_accepted,
          state->d_bonus_tok,
          state->d_round_emitted,
          state->d_round_n_emitted,
          state->d_stop_flag,
          d_while_ctrl,
          state->d_stats,
          kSpecTree64Nodes);
      // Zero-FLOP [B6-2] shifted-suffix recovery from primary draft chain for next round!
      if (cfg.enable_b62_shifted_suffix && state->d_b62_branch != nullptr) {
        glimmer_tree64::k_glimmer_b62_shifted_suffix_recover<<<1u, 32u, 0, s>>>(
            state->d_draft_toks, cfg.draft_k,
            state->omni_tree64.view.d_reject_depth, -1, -1,
            0.55f, 0.40f, state->d_b62_branch, state->omni_tree64.view.d_bonus_tok);
      }
      // Zero-host-sync [B5-1] online drafter head pairwise SGD update from target rejection (slot 0 ONLY — A3C1-P1-3)!
      if (slot_id == 0 && cfg.enable_b51_online_head && state->b51_head_view != nullptr) {
        const float* d_h_f32 = state->d_b51_hidden_f32;
        if constexpr (kIsDefaultDFlash) {
          if (d_h_f32 == nullptr && draft_fn.dflash != nullptr) d_h_f32 = draft_fn.dflash->d_x;
        }
        if (d_h_f32 != nullptr) {
          glimmer_df2_online::launch_b51_online_head_update_from_f32_1cta(
              *state->b51_head_view, d_h_f32, cfg.draft_k,
              state->omni_tree64.view.d_reject_depth,
              state->omni_tree64.view.d_bonus_tok,
              state->omni_tree64.view.d_reject_draft_tok,
              state->d_bypass_flag, cfg.b51_cfg, s);
        }
      }
    } else if (cfg.mode == SPEC_GREEDY_TREE16) {
      glimmer_okc::k_verify_greedy_tree16<<<1u, 32u, 0, s>>>(
          state->tree.view, state->d_verify_argmax);
      k_glimmer_commit_verified_round<<<1u, 32u, 0, s>>>(
          state->tree.view.d_out_toks,
          state->tree.view.d_n_accepted,
          state->tree.view.d_bonus_tok,
          state->d_draft_len,
          state->d_bypass_flag,
          cfg.draft_k,
          kSpecTreeNodes,
          static_cast<int32_t>(cfg.mode),
          state->d_out_tokens,
          state->max_gen,
          state->d_out_count,
          state->d_max_new_tokens,
          cfg.max_new_tokens,
          state->d_stop_ids,
          state->d_n_stop_ids,
          cfg.n_stop_ids,
          state->d_anchor_tok,
          state->d_pos0,
          state->d_prev_pos0,
          state->d_n_accepted,
          state->d_total_accepted,
          state->d_bonus_tok,
          state->d_round_emitted,
          state->d_round_n_emitted,
          state->d_stop_flag,
          d_while_ctrl,
          state->d_stats);
    } else if (cfg.mode == SPEC_SAMPLED_REJECTION) {
      k_glimmer_gen_round_uniforms<<<1u, 32u, 0, s>>>(
          state->d_rng_state, 1, cfg.draft_k,
          nullptr, nullptr, state->d_verify_uniforms);

      // Default DFlash-2 calibrated q inline into state->d_cand_q; custom DraftFn wrote d_cand_q_cal
      const float* q_ptr = (!kIsDefaultDFlash && cfg.enable_online_calib)
          ? state->d_cand_q_cal : state->d_cand_q;
      glimmer_okc::GlimmerProposalCalibView calib_view{};
      if (cfg.enable_online_calib) calib_view = state->calib.view;

      // Wave 4: 48-CTA Stage-1 LSE + Stage-2 Verifier (automatic fallback when top_k/top_p/min_p active)
      enqueue_verify_sampled_chain_fast(
          logits_ptr,
          state->d_draft_toks,
          state->d_draft_len,
          state->d_bypass_flag,
          state->d_cand_ids,
          q_ptr,
          1,
          cfg.draft_k,
          kSpecMaxCands,
          cfg.vocab_size,
          nullptr, cfg.temperature,
          nullptr, cfg.top_k,
          nullptr, cfg.top_p,
          nullptr, cfg.min_p,
          state->d_verify_uniforms,
          cfg.use_block_verify ? 1 : 0,
          state->d_verified_toks,
          state->d_verified_n_acc,
          state->d_verified_bonus,
          calib_view,
          nullptr, nullptr, nullptr, nullptr,
          &state->fast_verify_scratch,
          s);

      k_glimmer_commit_verified_round<<<1u, 32u, 0, s>>>(
          state->d_verified_toks,
          state->d_verified_n_acc,
          state->d_verified_bonus,
          state->d_draft_len,
          state->d_bypass_flag,
          cfg.draft_k,
          cfg.draft_k + 1,
          static_cast<int32_t>(cfg.mode),
          state->d_out_tokens,
          state->max_gen,
          state->d_out_count,
          state->d_max_new_tokens,
          cfg.max_new_tokens,
          state->d_stop_ids,
          state->d_n_stop_ids,
          cfg.n_stop_ids,
          state->d_anchor_tok,
          state->d_pos0,
          state->d_prev_pos0,
          state->d_n_accepted,
          state->d_total_accepted,
          state->d_bonus_tok,
          state->d_round_emitted,
          state->d_round_n_emitted,
          state->d_stop_flag,
          d_while_ctrl,
          state->d_stats);
    } else {
      // SPEC_SAMPLED_ZE or SPEC_HYPERDRIVE_MZE -> Tier A zero-mat ZE (0 B d_logits) or Wave 4 48-CTA verifier!
      if (use_zero_mat_ze) {
        glimmer_okc::k_verify_greedy_tree16<<<1u, 32u, 0, s>>>(
            state->tree.view, state->d_verify_argmax);
      } else {
        enqueue_verify_ze_or_mze(
            cfg.mode,
            state->tree.view,
            logits_ptr,
            1,
            kSpecTreeNodes,
            kSpecTreeNodes,
            cfg.vocab_size,
            nullptr, cfg.temperature,
            nullptr, cfg.top_k,
            nullptr, cfg.top_p,
            state->d_req_seeds, cfg.req_seed,
            state->d_pos0, 0,
            s,
            nullptr, cfg.min_p,
            &state->fast_verify_scratch);
      }

      if (cfg.enable_online_calib) {
        k_glimmer_update_tree_calib<<<1u, 32u, 0, s>>>(
            state->calib.view, state->tree.view.d_n_accepted, state->d_bypass_flag, 1, cfg.draft_k);
      }

      k_glimmer_commit_verified_round<<<1u, 32u, 0, s>>>(
          state->tree.view.d_out_toks,
          state->tree.view.d_n_accepted,
          state->tree.view.d_bonus_tok,
          state->d_draft_len,
          state->d_bypass_flag,
          cfg.draft_k,
          kSpecTreeNodes,
          static_cast<int32_t>(cfg.mode),
          state->d_out_tokens,
          state->max_gen,
          state->d_out_count,
          state->d_max_new_tokens,
          cfg.max_new_tokens,
          state->d_stop_ids,
          state->d_n_stop_ids,
          cfg.n_stop_ids,
          state->d_anchor_tok,
          state->d_pos0,
          state->d_prev_pos0,
          state->d_n_accepted,
          state->d_total_accepted,
          state->d_bonus_tok,
          state->d_round_emitted,
          state->d_round_n_emitted,
          state->d_stop_flag,
          d_while_ctrl,
          state->d_stats);
    }

    if (need_async_gram) {
      enqueue_async_grammar_record_commit(s);
    }

    // Exact speculative emitted-token logprobs & GPU penalty history update (zero host sync!)
    enqueue_post_commit_pen_logprobs(
        cfg,
        n_verify,
        logits_ptr,
        vreq.d_verify_tokens,
        is_tree64 ? state->omni_tree64.view.d_accepted_tree_indices
                  : (is_tree ? state->tree.view.d_accepted_tree_indices : nullptr),
        s);

    // Target KV commit/compaction + DFlash-2 5-tap context KV injection
    GlimmerCommitContext cctx{};
    cctx.batch_size              = 1;
    cctx.draft_k                 = cfg.draft_k;
    cctx.n_verify_tokens         = n_verify;
    cctx.tree_stride             = is_tree64 ? kSpecTree64Nodes : (is_tree ? kSpecTreeNodes : 0);
    cctx.emit_stride             = is_tree64 ? kSpecTree64Nodes : kSpecBlockStride;
    cctx.mode                    = cfg.mode;
    cctx.is_tree                 = is_tree;
    cctx.d_slot_ids              = nullptr;
    cctx.d_prev_pos0             = state->d_prev_pos0;
    cctx.d_new_pos0              = state->d_pos0;
    cctx.d_n_accepted            = state->d_n_accepted;
    cctx.d_n_committed           = state->d_round_n_emitted;
    cctx.d_round_emitted         = state->d_round_emitted;
    cctx.d_accepted_tree_indices = is_tree64 ? state->omni_tree64.view.d_accepted_tree_indices
                                             : (is_tree ? state->tree.view.d_accepted_tree_indices : nullptr);
    cctx.d_stop_flag             = state->d_stop_flag;

    inject_ctx_fn(cctx, s);

    // Zero-host-sync GPU Online SAM + 3..8-Gram ingest of emitted tokens!
    if (sam_pool != nullptr && slot_id >= 0 && slot_id < sam_pool->num_slots) {
      sam_pool->enqueue_ingest_dev_count(
          slot_id, state->d_round_emitted, state->d_round_n_emitted,
          is_tree64 ? n_verify : (cfg.draft_k + 1), s);
    }
  }

  // Wave 5 CascadeDF2 eligibility helper (strictly 0.000000 KL: Greedy Tree-32 & Stateless ZE Tree-32!)
  static inline bool is_cascade_eligible(const GlimmerSpecRoundConfig& cfg) noexcept {
    const CascadeRuntimePolicy pol = resolve_cascade_runtime_policy();
    return pol.allow_m32 &&
           cfg.enable_cascade_df2 &&
           (cfg.draft_k == kSpecMaxDraftK) &&
           (cfg.mode == SPEC_GREEDY_TREE16 || cfg.mode == SPEC_SAMPLED_ZE);
  }

  static inline glimmer_cascade::CascadeGateConfig make_effective_cascade_cfg(
      const GlimmerSpecRoundConfig& cfg,
      const CascadeRuntimePolicy&   pol) noexcept {
    const auto& hw_p = glimmer_hw::glimmer_device_profile();
    const bool is_high_sm_bw = (hw_p.sm_arch_tag >= 120 && hw_p.num_sms > 64);
    glimmer_cascade::CascadeGateConfig gcfg = cfg.cascade_cfg;
    gcfg.hop1_k            = kSpecMaxDraftK;
    gcfg.hop2_k            = kSpecMaxDraftK;
    gcfg.inputs_are_logits = false;
    gcfg.tail_window       = pol.tail_window;
    gcfg.hysteresis_margin = pol.margin_overridden
        ? pol.hysteresis_margin
        : std::max<float>(gcfg.hysteresis_margin, pol.hysteresis_margin);
    if (pol.min_pt_overridden) {
      gcfg.min_p_tail = pol.min_p_tail_override;
    } else if (is_high_sm_bw) {
      gcfg.min_p_tail = std::min<float>(gcfg.min_p_tail, 0.50f);
    }
    if (pol.min_e1_overridden) {
      gcfg.min_e1 = pol.min_e1_override;
    } else if (is_high_sm_bw) {
      gcfg.min_e1 = std::min<float>(gcfg.min_e1, 5.5f);
    }
    if (pol.t_draft_ms_override > 0.0f) gcfg.t_draft_ms = pol.t_draft_ms_override;
    if (pol.t_ver16_ms_override > 0.0f) gcfg.t_ver16_ms = pol.t_ver16_ms_override;
    if (pol.t_ver32_ms_override > 0.0f) gcfg.t_ver32_ms = pol.t_ver32_ms_override;
    return gcfg;
  }

  static inline bool cascade_telemetry_enabled() noexcept {
    static const bool enabled = []() {
      const char* ev = std::getenv("NEUTR_CASCADE_TELEMETRY");
      if (ev == nullptr) return true;
      return !(std::strcmp(ev, "0") == 0 || std::strcmp(ev, "off") == 0 || std::strcmp(ev, "false") == 0);
    }();
    return enabled;
  }

  // Wave 5 CascadeDF2 Hop-1 DFlash-2 draft (exact Bilinear Tree-16 + top-16 cands) +
  // candidate sort + Grace C2C & GPU SAM tail probe + GB10 cost-model gate eval
  void enqueue_cascade_hop1_dflash(
      int32_t                       slot_id,
      const GlimmerSpecRoundConfig& cfg,
      cudaStream_t                  s) {
    constexpr bool kIsDefaultDFlash = std::is_same<DraftFn, GlimmerDefaultDFlashDraftFn>::value;
    const bool is_sampled   = is_spec_sampled_mode(cfg.mode);
    const bool use_calib    = is_sampled && cfg.enable_online_calib;
    const bool use_bilinear = kIsDefaultDFlash && cfg.enable_bilinear_tree;
    const int32_t tmode = (cfg.mode == SPEC_SAMPLED_ZE)
        ? static_cast<int32_t>(glimmer_okc::TreeBuildMode::ZERO_ENTROPY)
        : static_cast<int32_t>(glimmer_okc::TreeBuildMode::GREEDY_CONFIDENCE);
    const float decay = (cfg.mode == SPEC_SAMPLED_ZE) ? 1.0f : cfg.tree_depth_decay;

    GlimmerNgramSamSlotState sam_st{};
    if (sam_pool != nullptr && cfg.enable_sam_bypass && slot_id >= 0 && slot_id < sam_pool->num_slots) {
      sam_st = sam_pool->slot_state(slot_id);
    }
    const bool has_tail_sam = (d_grace_mailbox != nullptr) || sam_st.valid();

    GlimmerDraftRequest dreq{};
    dreq.batch_size           = 1;
    dreq.draft_k              = kSpecMaxDraftK;
    dreq.mode                 = cfg.mode;
    dreq.need_cand_probs      = true;
    dreq.p_min                = cfg.dflash_p_min;
    dreq.attn_splits          = cfg.dflash_attn_splits;
    dreq.is_neutr             = cfg.is_neutr;
    dreq.d_slot_ids           = nullptr;
    dreq.d_anchor_toks        = state->d_anchor_tok;
    dreq.d_pos0               = state->d_pos0;
    dreq.d_temperatures       = state->d_temperatures;
    dreq.d_greedy_mask        = state->d_greedy_mask;
    dreq.d_uniforms           = nullptr;
    dreq.d_draft_out          = state->d_draft_toks;
    dreq.d_n_valid_out        = state->d_draft_len;
    dreq.d_cand_ids_out       = state->d_cand_ids;
    dreq.d_cand_q_out         = state->d_cand_q;
    dreq.d_tau_depth          = use_calib ? state->calib.view.d_tau_depth : nullptr;
    dreq.viterbi_gamma        = cfg.viterbi_gamma;
    dreq.build_bilinear_tree  = use_bilinear;
    dreq.tree_mode_int        = tmode;
    dreq.tree_branch_thresh   = cfg.tree_branch_thresh;
    dreq.tree_depth_decay     = decay;
    dreq.tree_logit_temp      = cfg.tree_logit_temp;
    dreq.ze_beta              = cfg.ze_beta;
    dreq.d_req_seeds          = state->d_req_seeds;
    dreq.req_seed_imm         = cfg.req_seed;
    dreq.tree_out             = state->tree.view;
    dreq.d_sam_toks           = state->d_draft_toks;
    dreq.d_sam_meta           = sam_st.valid() ? state->d_sam_meta : nullptr;
    dreq.sam_min_branch_match = kNgramSamDefaultMinMatch;
    const bool rec_tel = cascade_telemetry_enabled() && (state->d_cascade_ts != nullptr);
    if (rec_tel) {
      glimmer_cascade::launch_cascade_record_ts(state->d_cascade_ts, 0, s);
    }
    draft_fn(dreq, s);

    // Ensure row [0]==(p_top1, prim_tok) and [1]==(p_top2, second_tok) before gate & Tree-32 builder!
    k_glimmer_sort_cand_rows_desc<<<static_cast<uint32_t>(kSpecMaxDraftK), 32u, 0, s>>>(
        state->d_cand_ids, state->d_cand_q, state->d_draft_toks, kSpecMaxDraftK);
    if (rec_tel) {
      glimmer_cascade::launch_cascade_record_ts(state->d_cascade_ts, 1, s);
    }

    // Custom/mock DraftFn fallback: populate state->tree.view so Mode 0 h_ver16 always has a valid Tree-16!
    if (!use_bilinear) {
      glimmer_okc::k_build_dflash_tree16<<<1u, 32u, 0, s>>>(
          state->d_anchor_tok, 0,
          state->d_cand_ids, state->d_cand_q, nullptr,
          kSpecMaxDraftK, kSpecMaxCands,
          tmode, cfg.tree_branch_thresh, decay, cfg.tree_max_kids,
          state->d_req_seeds, cfg.req_seed,
          state->d_pos0, 0, cfg.ze_beta, state->tree.view);
    }

    // Prepare Hop-2 anchor token + tail Grace SAM poll pos0 (d_pos0 + 15)
    k_glimmer_cascade_prep_hop2_inputs<<<1u, 32u, 0, s>>>(
        state->d_draft_toks, state->d_pos0, kSpecMaxDraftK, cfg.vocab_size,
        state->d_hop2_anchor, state->d_hop2_pos0,
        state->d_cascade_sam_len, state->d_cascade_sam_byp);

    // Optional zero-cost Grace C2C tail suffix poll at Hop-1 tail (sets d_cascade_sam_len in 0..16)
    if (d_grace_mailbox != nullptr) {
      glimmer_grace::k_glimmer_poll_grace_mailbox<<<1u, 32u, 0, s>>>(
          d_grace_mailbox, state->d_slot_ids, state->d_hop2_anchor, state->d_hop2_pos0,
          1, 16, 16, 1, cfg.cascade_cfg.sam_min_match_len,
          state->d_cascade_sam_toks, state->d_cascade_sam_len, state->d_cascade_sam_byp,
          nullptr, 0, 0, nullptr);
    }
    // Zero-cost 1-warp on-GPU SAM/N-gram tail continuation probe (fires Mode 2 M32_SAM_EXTEND!)
    if (sam_st.valid()) {
      k_glimmer_cascade_gpu_sam_tail_probe<<<1u, 32u, 0, s>>>(
          sam_st, state->d_draft_toks, kSpecMaxDraftK, cfg.cascade_cfg.sam_min_match_len,
          state->d_cascade_sam_toks, state->d_cascade_sam_len, state->d_cascade_sam_byp);
    }

    // Online cost-model & confidence gate -> writes d_cascade_mode in {0=M16, 1=DF2, 2=SAM},
    // followed by strict M=32 guard (anti-inversion ratio, tail window, SAM floors, rem budget, warmup).
    const CascadeRuntimePolicy pol = resolve_cascade_runtime_policy();
    const glimmer_cascade::CascadeGateConfig gcfg = make_effective_cascade_cfg(cfg, pol);
    glimmer_cascade::launch_cascade_gate_eval(
        1, state->d_cand_q, kSpecMaxCands, nullptr,
        has_tail_sam ? state->d_cascade_sam_len : nullptr, 0,
        state->d_cascade_lat, gcfg,
        state->d_cascade_mode, state->d_cascade_target_m,
        state->d_cascade_do_hop2, state->d_cascade_do_ver32,
        state->d_cascade_stats, s);
    k_glimmer_cascade_guard_m32<<<1u, 32u, 0, s>>>(
        state->d_cascade_stats, state->d_cascade_lat, state->d_cascade_obs_counts,
        state->d_out_count, state->d_max_new_tokens, cfg.max_new_tokens,
        pol.allow_m32 ? 1 : 0, gcfg.hysteresis_margin, pol.min_m32_ratio,
        gcfg.min_p_tail, gcfg.min_e1, gcfg.sam_accept_prior, gcfg.sam_min_match_len,
        static_cast<uint32_t>(pol.min_warmup_m16),
        state->d_cascade_mode, state->d_cascade_target_m,
        state->d_cascade_do_hop2, state->d_cascade_do_ver32,
        state->d_cascade_stats);
  }

  // Wave 5 CascadeDF2 Hop-2 DFlash-2 draft (runs ONLY when d_cascade_mode == 1!)
  // Uses valid verified context KV (`d_pos0`) with Hop-1 primary tail token as anchor!
  void enqueue_cascade_hop2_dflash(
      const GlimmerSpecRoundConfig& cfg,
      cudaStream_t                  s) {
    const bool is_sampled = is_spec_sampled_mode(cfg.mode);
    const bool use_calib  = is_sampled && cfg.enable_online_calib;

    GlimmerDraftRequest dreq{};
    dreq.batch_size          = 1;
    dreq.draft_k             = kSpecMaxDraftK;
    dreq.mode                = cfg.mode;
    dreq.need_cand_probs     = true;
    dreq.p_min               = cfg.dflash_p_min;
    dreq.attn_splits         = cfg.dflash_attn_splits;
    dreq.is_neutr            = cfg.is_neutr;
    dreq.d_slot_ids          = nullptr;
    dreq.d_anchor_toks       = state->d_hop2_anchor;
    dreq.d_pos0              = state->d_pos0;       // A3C-P0-3: exact KV upper bound (Hop-1 drafts not in KV pool!)
    dreq.d_rope_pos0         = state->d_hop2_pos0;  // A3C-P0-3: pos0 + 15 exact RoPE-only offset!
    dreq.d_temperatures      = state->d_temperatures;
    dreq.d_greedy_mask       = state->d_greedy_mask;
    dreq.d_uniforms          = nullptr;
    dreq.d_draft_out         = state->d_hop2_draft_toks;
    dreq.d_n_valid_out       = state->d_hop2_draft_len;
    dreq.d_cand_ids_out      = state->d_hop2_cand_ids;
    dreq.d_cand_q_out        = state->d_hop2_cand_q;
    dreq.d_tau_depth         = use_calib ? state->calib.view.d_tau_depth : nullptr;
    dreq.viterbi_gamma       = cfg.viterbi_gamma;
    dreq.build_bilinear_tree = false;
    draft_fn(dreq, s);

    k_glimmer_sort_cand_rows_desc<<<static_cast<uint32_t>(kSpecMaxDraftK), 32u, 0, s>>>(
        state->d_hop2_cand_ids, state->d_hop2_cand_q, state->d_hop2_draft_toks, kSpecMaxDraftK);
  }

  // Wave 5 CascadeDF2 Tree-32 builder (runs ONLY for Mode 1 M32_CASCADE_DF2 & Mode 2 M32_SAM_EXTEND!)
  void enqueue_cascade_build_tree32(
      int32_t                       slot_id,
      const GlimmerSpecRoundConfig& cfg,
      cudaStream_t                  s) {
    const auto bmode = (cfg.mode == SPEC_SAMPLED_ZE)
        ? glimmer_cascade::CascadeTreeBuildMode::ZERO_ENTROPY
        : glimmer_cascade::CascadeTreeBuildMode::GREEDY_CONFIDENCE;
    const float decay = (cfg.mode == SPEC_SAMPLED_ZE) ? 1.0f : cfg.tree_depth_decay;
    const bool has_tail_sam = (d_grace_mailbox != nullptr) ||
        (sam_pool != nullptr && cfg.enable_sam_bypass && slot_id >= 0 && slot_id < sam_pool->num_slots &&
         sam_pool->slot_state(slot_id).valid());
    glimmer_cascade::launch_build_cascade_tree32(
        1,
        state->d_anchor_tok, 0,
        state->d_cascade_mode, 0,
        state->d_cand_ids, state->d_cand_q,
        state->d_hop2_cand_ids, state->d_hop2_cand_q,
        /*d_viterbi_B=*/nullptr,
        kSpecMaxDraftK, kSpecMaxDraftK,
        kSpecMaxCands, kSpecMaxCands,
        cfg.vocab_size,
        bmode,
        state->cascade_tree.view,
        cfg.tree_branch_thresh,
        decay,
        0.0f,
        cfg.ze_beta,
        state->d_req_seeds, cfg.req_seed,
        state->d_pos0, 0,
        has_tail_sam ? state->d_cascade_sam_toks : nullptr,
        16,
        has_tail_sam ? state->d_cascade_sam_len : nullptr,
        0,
        s);
  }

  // Wave 5 CascadeDF2 Target Verify (M=16 or M=32) + Strictly 0.000000 KL Verify/Commit + Inject + SAM
  void enqueue_cascade_verify_and_commit(
      int32_t                       slot_id,
      int32_t                       M_verify,
      const GlimmerSpecRoundConfig& cfg,
      float*                        ext_verify_logits,
      GlimmerCondWhileCtrlBlock*    d_while_ctrl,
      cudaStream_t                  s) {
    const bool  is_ze           = (cfg.mode == SPEC_SAMPLED_ZE);
    const bool  need_pen        = pen_lp_hooks.pen_enabled();
    const bool  need_lp         = pen_lp_hooks.logprobs_enabled();
    const bool  need_async_gram = async_gram_hooks.enabled();
    const bool  need_logits     = is_ze || !cfg.target_writes_argmax || need_pen || need_lp || need_async_gram;
    float*      logits_ptr      = (ext_verify_logits != nullptr) ? ext_verify_logits : state->d_verify_logits;

    GlimmerVerifyRequest vreq{};
    vreq.batch_size      = 1;
    vreq.draft_k         = M_verify - 1;
    vreq.n_verify_tokens = M_verify;
    vreq.tree_stride     = kSpecCascadeNodes;
    vreq.mode            = cfg.mode;
    vreq.is_tree         = true;
    vreq.need_logits     = need_logits;
    vreq.allow_graph     = cfg.allow_verify_graph;
    vreq.d_slot_ids      = nullptr;
    vreq.d_verify_tokens = state->cascade_tree.view.d_tree_tokens;
    vreq.d_pos0          = state->d_pos0;
    vreq.d_draft_len     = state->d_draft_len;
    vreq.d_bypass_flag   = state->d_bypass_flag;
    vreq.d_tree_parent   = state->cascade_tree.view.d_tree_parent;
    vreq.d_tree_depth    = state->cascade_tree.view.d_tree_depth;
    vreq.d_tree_mask     = state->cascade_tree.view.d_tree_mask;
    vreq.d_cascade_mode  = state->d_cascade_mode;
    vreq.d_verify_logits = logits_ptr;
    vreq.d_verify_argmax = state->d_verify_argmax;

    if (need_async_gram) {
      enqueue_async_grammar_publish(vreq.d_verify_tokens, vreq.d_tree_parent, M_verify, true, s);
    }

    target_verify_fn(vreq, s);

    if (need_pen && logits_ptr != nullptr) {
      k_glimmer_apply_spec_penalties_exact<<<static_cast<uint32_t>(M_verify), 128u, 0, s>>>(
          logits_ptr,
          pen_lp_hooks.d_pen_cfgs,
          pen_lp_hooks.d_pen_hist_tokens,
          pen_lp_hooks.d_pen_hist_counts,
          pen_lp_hooks.d_pen_bias_tokens,
          pen_lp_hooks.d_pen_bias_vals,
          state->cascade_tree.view.d_tree_tokens,
          state->cascade_tree.view.d_tree_parent,
          pen_lp_hooks.pen_slot_id,
          pen_lp_hooks.pen_num_slots,
          M_verify,
          cfg.vocab_size,
          pen_lp_hooks.include_root_in_prefix ? 1 : 0);
    }

    if (need_async_gram && logits_ptr != nullptr) {
      enqueue_async_grammar_wait_and_mask(logits_ptr, M_verify, cfg.vocab_size, s);
    }

    if (!is_ze) {
      if ((need_pen || need_async_gram || !cfg.target_writes_argmax) && logits_ptr != nullptr) {
        k_glimmer_argmax_logits<<<static_cast<uint32_t>(M_verify), 256u, 0, s>>>(
            logits_ptr, M_verify, cfg.vocab_size, state->d_verify_argmax);
      }
      glimmer_cascade::launch_verify_cascade_tree32_greedy(
          1, state->cascade_tree.view, state->d_verify_argmax, s, M_verify);
    } else {
      glimmer_cascade::launch_verify_cascade_tree32_ze(
          1, state->cascade_tree.view, logits_ptr, cfg.vocab_size,
          cfg.temperature, cfg.top_k, cfg.top_p,
          state->d_req_seeds, cfg.req_seed,
          state->d_pos0, 0,
          cfg.min_p, nullptr, s, M_verify);
      if (cfg.enable_online_calib) {
        k_glimmer_update_tree_calib<<<1u, 32u, 0, s>>>(
            state->calib.view, state->cascade_tree.view.d_n_accepted, state->d_bypass_flag, 1, cfg.draft_k);
      }
    }

    k_glimmer_commit_verified_round<<<1u, 32u, 0, s>>>(
        state->cascade_tree.view.d_out_toks,
        state->cascade_tree.view.d_n_accepted,
        state->cascade_tree.view.d_bonus_tok,
        state->d_draft_len,
        state->d_bypass_flag,
        M_verify - 1,
        kSpecCascadeNodes,
        static_cast<int32_t>(cfg.mode),
        state->d_out_tokens,
        state->max_gen,
        state->d_out_count,
        state->d_max_new_tokens,
        cfg.max_new_tokens,
        state->d_stop_ids,
        state->d_n_stop_ids,
        cfg.n_stop_ids,
        state->d_anchor_tok,
        state->d_pos0,
        state->d_prev_pos0,
        state->d_n_accepted,
        state->d_total_accepted,
        state->d_bonus_tok,
        state->d_round_emitted,
        state->d_round_n_emitted,
        state->d_stop_flag,
        d_while_ctrl,
        state->d_stats,
        kSpecCascadeNodes);

    if (need_async_gram) {
      enqueue_async_grammar_record_commit(s);
    }

    enqueue_post_commit_pen_logprobs(
        cfg,
        M_verify,
        logits_ptr,
        state->cascade_tree.view.d_tree_tokens,
        state->cascade_tree.view.d_accepted_tree_indices,
        s);

    GlimmerCommitContext cctx{};
    cctx.batch_size              = 1;
    cctx.draft_k                 = M_verify - 1;
    cctx.n_verify_tokens         = M_verify;
    cctx.tree_stride             = kSpecCascadeNodes;
    cctx.emit_stride             = kSpecCascadeNodes;
    cctx.mode                    = cfg.mode;
    cctx.is_tree                 = true;
    cctx.d_slot_ids              = nullptr;
    cctx.d_prev_pos0             = state->d_prev_pos0;
    cctx.d_new_pos0              = state->d_pos0;
    cctx.d_n_accepted            = state->d_n_accepted;
    cctx.d_n_committed           = state->d_round_n_emitted;
    cctx.d_round_emitted         = state->d_round_emitted;
    cctx.d_accepted_tree_indices = state->cascade_tree.view.d_accepted_tree_indices;
    cctx.d_stop_flag             = state->d_stop_flag;

    inject_ctx_fn(cctx, s);

    if (sam_pool != nullptr && slot_id >= 0 && slot_id < sam_pool->num_slots) {
      sam_pool->enqueue_ingest_dev_count(
          slot_id, state->d_round_emitted, state->d_round_n_emitted, M_verify, s);
    }
  }

  // Wide W=64 Bypass Target Verify (M=64) + Strictly 0.000000 KL Greedy / 2-Stage Exp-Race ZE Verify + Commit + Inject + SAM
  void enqueue_cascade_verify64_and_commit(
      int32_t                       slot_id,
      const GlimmerSpecRoundConfig& cfg,
      float*                        ext_verify_logits,
      GlimmerCondWhileCtrlBlock*    d_while_ctrl,
      cudaStream_t                  s) {
    const int32_t M_verify        = kSpecTree64Nodes;
    const bool    is_ze           = (cfg.mode == SPEC_SAMPLED_ZE);
    const bool    need_pen        = pen_lp_hooks.pen_enabled();
    const bool    need_lp         = pen_lp_hooks.logprobs_enabled();
    const bool    need_async_gram = async_gram_hooks.enabled();
    const bool    need_logits     = is_ze || !cfg.target_writes_argmax || need_pen || need_lp || need_async_gram;
    float*        logits_ptr      = (ext_verify_logits != nullptr) ? ext_verify_logits : state->d_verify_logits;

    GlimmerVerifyRequest vreq{};
    vreq.batch_size      = 1;
    vreq.draft_k         = M_verify - 1;
    vreq.n_verify_tokens = M_verify;
    vreq.tree_stride     = kSpecTree64Nodes;
    vreq.mode            = cfg.mode;
    vreq.is_tree         = true;
    vreq.need_logits     = need_logits;
    vreq.allow_graph     = cfg.allow_verify_graph;
    vreq.d_slot_ids      = nullptr;
    vreq.d_verify_tokens = state->omni_tree64.view.d_tree_tokens;
    vreq.d_pos0          = state->d_pos0;
    vreq.d_draft_len     = state->d_draft_len;
    vreq.d_bypass_flag   = state->d_bypass_flag;
    vreq.d_tree_parent   = state->omni_tree64.view.d_tree_parent;
    vreq.d_tree_depth    = state->omni_tree64.view.d_tree_depth;
    vreq.d_tree_mask     = state->omni_tree64.view.d_tree_mask;
    vreq.d_cascade_mode  = state->d_cascade_mode;
    vreq.d_verify_logits = logits_ptr;
    vreq.d_verify_argmax = state->d_verify_argmax;

    if (need_async_gram) {
      enqueue_async_grammar_publish(vreq.d_verify_tokens, vreq.d_tree_parent, M_verify, true, s);
    }

    target_verify_fn(vreq, s);

    if (need_pen && logits_ptr != nullptr) {
      k_glimmer_apply_spec_penalties_exact<<<static_cast<uint32_t>(M_verify), 128u, 0, s>>>(
          logits_ptr,
          pen_lp_hooks.d_pen_cfgs,
          pen_lp_hooks.d_pen_hist_tokens,
          pen_lp_hooks.d_pen_hist_counts,
          pen_lp_hooks.d_pen_bias_tokens,
          pen_lp_hooks.d_pen_bias_vals,
          state->omni_tree64.view.d_tree_tokens,
          state->omni_tree64.view.d_tree_parent,
          pen_lp_hooks.pen_slot_id,
          pen_lp_hooks.pen_num_slots,
          M_verify,
          cfg.vocab_size,
          pen_lp_hooks.include_root_in_prefix ? 1 : 0);
    }

    if (need_async_gram && logits_ptr != nullptr) {
      enqueue_async_grammar_wait_and_mask(logits_ptr, M_verify, cfg.vocab_size, s);
    }

    if (!is_ze) {
      if ((need_pen || need_async_gram || !cfg.target_writes_argmax) && logits_ptr != nullptr) {
        k_glimmer_argmax_logits<<<static_cast<uint32_t>(M_verify), 256u, 0, s>>>(
            logits_ptr, M_verify, cfg.vocab_size, state->d_verify_argmax);
      }
      glimmer_tree64::k_glimmer_verify_greedy_tree64<<<1u, 64u, 0, s>>>(
          state->omni_tree64.view, state->d_verify_argmax, M_verify);
    } else {
      (void)enqueue_verify_tree64_ze(
          1, state->omni_tree64.view, logits_ptr, cfg.vocab_size,
          cfg.temperature, cfg.top_k, cfg.top_p,
          state->d_req_seeds, cfg.req_seed,
          state->d_pos0, 0,
          cfg.min_p, nullptr,
          state->cascade_tree.view.d_verify_partials, s, M_verify);
      if (cfg.enable_online_calib) {
        k_glimmer_update_tree_calib<<<1u, 32u, 0, s>>>(
            state->calib.view, state->omni_tree64.view.d_n_accepted, state->d_bypass_flag, 1, cfg.draft_k);
      }
    }

    k_glimmer_commit_verified_round<<<1u, 32u, 0, s>>>(
        state->omni_tree64.view.d_out_toks,
        state->omni_tree64.view.d_n_accepted,
        state->omni_tree64.view.d_bonus_tok,
        state->d_draft_len,
        state->d_bypass_flag,
        M_verify - 1,
        kSpecTree64Nodes,
        static_cast<int32_t>(cfg.mode),
        state->d_out_tokens,
        state->max_gen,
        state->d_out_count,
        state->d_max_new_tokens,
        cfg.max_new_tokens,
        state->d_stop_ids,
        state->d_n_stop_ids,
        cfg.n_stop_ids,
        state->d_anchor_tok,
        state->d_pos0,
        state->d_prev_pos0,
        state->d_n_accepted,
        state->d_total_accepted,
        state->d_bonus_tok,
        state->d_round_emitted,
        state->d_round_n_emitted,
        state->d_stop_flag,
        d_while_ctrl,
        state->d_stats,
        kSpecTree64Nodes);

    if (need_async_gram) {
      enqueue_async_grammar_record_commit(s);
    }

    enqueue_post_commit_pen_logprobs(
        cfg,
        M_verify,
        logits_ptr,
        state->omni_tree64.view.d_tree_tokens,
        state->omni_tree64.view.d_accepted_tree_indices,
        s);

    GlimmerCommitContext cctx{};
    cctx.batch_size              = 1;
    cctx.draft_k                 = M_verify - 1;
    cctx.n_verify_tokens         = M_verify;
    cctx.tree_stride             = kSpecTree64Nodes;
    cctx.emit_stride             = kSpecTree64Nodes;
    cctx.mode                    = cfg.mode;
    cctx.is_tree                 = true;
    cctx.d_slot_ids              = nullptr;
    cctx.d_prev_pos0             = state->d_prev_pos0;
    cctx.d_new_pos0              = state->d_pos0;
    cctx.d_n_accepted            = state->d_n_accepted;
    cctx.d_n_committed           = state->d_round_n_emitted;
    cctx.d_round_emitted         = state->d_round_emitted;
    cctx.d_accepted_tree_indices = state->omni_tree64.view.d_accepted_tree_indices;
    cctx.d_stop_flag             = state->d_stop_flag;

    inject_ctx_fn(cctx, s);

    if (sam_pool != nullptr && slot_id >= 0 && slot_id < sam_pool->num_slots) {
      sam_pool->enqueue_ingest_dev_count(
          slot_id, state->d_round_emitted, state->d_round_n_emitted, M_verify, s);
    }
  }

  // Reflexive Multi-Hop Hyper-Flash eligibility (active when cascade_df2 && max_hops >= 3)
  static inline bool is_hyperflash_eligible(const GlimmerSpecRoundConfig& cfg) noexcept {
    return is_cascade_eligible(cfg) && (cfg.hyperflash_max_hops >= 3);
  }

  // Hyper-Flash Hop-1 DFlash-2 draft + sort + GPU/Shared/Grace SAM-64 tail probe + Bellman Gate(1)
  void enqueue_hyperflash_hop1_dflash(
      int32_t                       slot_id,
      const GlimmerSpecRoundConfig& cfg,
      cudaStream_t                  s) {
    constexpr bool kIsDefaultDFlash = std::is_same<DraftFn, GlimmerDefaultDFlashDraftFn>::value;
    const bool is_sampled   = is_spec_sampled_mode(cfg.mode);
    const bool use_calib    = is_sampled && cfg.enable_online_calib;
    const bool use_bilinear = kIsDefaultDFlash && cfg.enable_bilinear_tree;
    const int32_t tmode = (cfg.mode == SPEC_SAMPLED_ZE)
        ? static_cast<int32_t>(glimmer_okc::TreeBuildMode::ZERO_ENTROPY)
        : static_cast<int32_t>(glimmer_okc::TreeBuildMode::GREEDY_CONFIDENCE);
    const float decay = (cfg.mode == SPEC_SAMPLED_ZE) ? 1.0f : cfg.tree_depth_decay;

    GlimmerNgramSamSlotState sam_st{};
    if (sam_pool != nullptr && cfg.enable_sam_bypass && slot_id >= 0 && slot_id < sam_pool->num_slots) {
      sam_st = sam_pool->slot_state(slot_id);
    }
    const bool has_tail_sam = (d_grace_mailbox != nullptr) || sam_st.valid() || (sam_shared_slot != nullptr);

    GlimmerDraftRequest dreq{};
    dreq.batch_size           = 1;
    dreq.draft_k              = kSpecMaxDraftK;
    dreq.mode                 = cfg.mode;
    dreq.need_cand_probs      = true;
    dreq.p_min                = cfg.dflash_p_min;
    dreq.attn_splits          = cfg.dflash_attn_splits;
    dreq.is_neutr             = cfg.is_neutr;
    dreq.d_slot_ids           = nullptr;
    dreq.d_anchor_toks        = state->d_anchor_tok;
    dreq.d_pos0               = state->d_pos0;
    dreq.d_temperatures       = state->d_temperatures;
    dreq.d_greedy_mask        = state->d_greedy_mask;
    dreq.d_uniforms           = nullptr;
    dreq.d_draft_out          = state->d_draft_toks;
    dreq.d_n_valid_out        = state->d_draft_len;
    dreq.d_cand_ids_out       = state->d_cand_ids;
    dreq.d_cand_q_out         = state->d_cand_q;
    dreq.d_tau_depth          = use_calib ? state->calib.view.d_tau_depth : nullptr;
    dreq.viterbi_gamma        = cfg.viterbi_gamma;
    dreq.build_bilinear_tree  = use_bilinear;
    dreq.tree_mode_int        = tmode;
    dreq.tree_branch_thresh   = cfg.tree_branch_thresh;
    dreq.tree_depth_decay     = decay;
    dreq.tree_logit_temp      = cfg.tree_logit_temp;
    dreq.ze_beta              = cfg.ze_beta;
    dreq.d_req_seeds          = state->d_req_seeds;
    dreq.req_seed_imm         = cfg.req_seed;
    dreq.tree_out             = state->tree.view;
    dreq.d_sam_toks           = state->d_draft_toks;
    dreq.d_sam_meta           = sam_st.valid() ? state->d_sam_meta : nullptr;
    dreq.sam_min_branch_match = kNgramSamDefaultMinMatch;
    if (state->d_hf_ts != nullptr) {
      glimmer_hyperflash::launch_hyperflash_record_ts(state->d_hf_ts, 0, s);
    }
    draft_fn(dreq, s);
    if (state->d_hf_ts != nullptr) {
      glimmer_hyperflash::launch_hyperflash_record_ts(state->d_hf_ts, 1, s);
    }

    k_glimmer_sort_cand_rows_desc<<<static_cast<uint32_t>(kSpecMaxDraftK), 32u, 0, s>>>(
        state->d_cand_ids, state->d_cand_q, state->d_draft_toks, kSpecMaxDraftK);

    if (!use_bilinear) {
      glimmer_okc::k_build_dflash_tree16<<<1u, 32u, 0, s>>>(
          state->d_anchor_tok, 0,
          state->d_cand_ids, state->d_cand_q, nullptr,
          kSpecMaxDraftK, kSpecMaxCands,
          tmode, cfg.tree_branch_thresh, decay, cfg.tree_max_kids,
          state->d_req_seeds, cfg.req_seed,
          state->d_pos0, 0, cfg.ze_beta, state->tree.view);
    }

    k_glimmer_hyperflash_prep_hop_inputs<<<1u, 32u, 0, s>>>(
        state->d_draft_toks, state->d_pos0, kSpecMaxDraftK, kSpecMaxDraftK, cfg.vocab_size,
        state->d_hop2_anchor, state->d_hop2_pos0,
        state->d_hf_sam_len, state->d_hf_sam_byp);

    if (d_grace_mailbox != nullptr) {
      glimmer_grace::k_glimmer_poll_grace_mailbox<<<1u, 32u, 0, s>>>(
          d_grace_mailbox, state->d_slot_ids, state->d_hop2_anchor, state->d_hop2_pos0,
          1, glimmer_hyperflash::kSamMaxExtTokens, glimmer_hyperflash::kSamMaxExtTokens,
          1, cfg.hyperflash_cfg.sam32_min_match_len,
          state->d_hf_sam_toks, state->d_hf_sam_len, state->d_hf_sam_byp,
          nullptr, 0, 0, nullptr);
    }

    if (sam_st.valid() || sam_shared_slot != nullptr) {
      k_glimmer_hyperflash_gpu_sam_tail_probe<<<1u, 32u, 0, s>>>(
          sam_st, sam_shared_slot, state->d_draft_toks, kSpecMaxDraftK,
          cfg.hyperflash_cfg.sam32_min_match_len,
          state->d_hf_sam_toks, state->d_hf_sam_len, state->d_hf_sam_byp);
    }

    glimmer_hyperflash::HyperFlashGateConfig gcfg = cfg.hyperflash_cfg;
    gcfg.hop_k             = kSpecMaxDraftK;
    gcfg.max_hops          = cfg.hyperflash_max_hops;
    gcfg.inputs_are_logits = false;
    gcfg.latency_mode_tag  = (cfg.mode == SPEC_SAMPLED_ZE) ? 1u : 0u;
    glimmer_hyperflash::launch_hyperflash_gate_eval(
        1, /*hop_idx=*/1, state->d_cand_q, kSpecMaxCands, nullptr,
        has_tail_sam ? state->d_hf_sam_len : nullptr, 0,
        state->d_hf_lat, gcfg, state->d_hf_state,
        state->d_hf_mode, state->d_hf_target_m, state->d_hf_continue,
        /*next_hop_if=*/0, s);
  }

  // Hyper-Flash Hop-N (hop_idx in {2, 3, 4}) DFlash-2 draft + sort + optional Bellman Gate(hop_idx)
  void enqueue_hyperflash_hop_n_dflash(
      int32_t                       hop_idx,
      const GlimmerSpecRoundConfig& cfg,
      GlimmerCondHandle_t           h_next_hop_if,
      cudaStream_t                  s) {
    const bool is_sampled = is_spec_sampled_mode(cfg.mode);
    const bool use_calib  = is_sampled && cfg.enable_online_calib;

    int32_t* d_anc   = (hop_idx == 2) ? state->d_hop2_anchor     : ((hop_idx == 3) ? state->d_hop3_anchor     : state->d_hop4_anchor);
    int32_t* d_rpos  = (hop_idx == 2) ? state->d_hop2_pos0       : ((hop_idx == 3) ? state->d_hop3_pos0       : state->d_hop4_pos0);
    int32_t* d_dtoks = (hop_idx == 2) ? state->d_hop2_draft_toks : ((hop_idx == 3) ? state->d_hop3_draft_toks : state->d_hop4_draft_toks);
    int32_t* d_dlen  = (hop_idx == 2) ? state->d_hop2_draft_len  : ((hop_idx == 3) ? state->d_hop3_draft_len  : state->d_hop4_draft_len);
    int32_t* d_cids  = (hop_idx == 2) ? state->d_hop2_cand_ids   : ((hop_idx == 3) ? state->d_hop3_cand_ids   : state->d_hop4_cand_ids);
    float*   d_cq    = (hop_idx == 2) ? state->d_hop2_cand_q     : ((hop_idx == 3) ? state->d_hop3_cand_q     : state->d_hop4_cand_q);

    GlimmerDraftRequest dreq{};
    dreq.batch_size          = 1;
    dreq.draft_k             = kSpecMaxDraftK;
    dreq.mode                = cfg.mode;
    dreq.need_cand_probs     = true;
    dreq.p_min               = cfg.dflash_p_min;
    dreq.attn_splits         = cfg.dflash_attn_splits;
    dreq.is_neutr            = cfg.is_neutr;
    dreq.d_slot_ids          = nullptr;
    dreq.d_anchor_toks       = d_anc;
    dreq.d_pos0              = state->d_pos0;
    dreq.d_rope_pos0         = d_rpos;
    dreq.d_temperatures      = state->d_temperatures;
    dreq.d_greedy_mask       = state->d_greedy_mask;
    dreq.d_uniforms          = nullptr;
    dreq.d_draft_out         = d_dtoks;
    dreq.d_n_valid_out       = d_dlen;
    dreq.d_cand_ids_out      = d_cids;
    dreq.d_cand_q_out        = d_cq;
    dreq.d_tau_depth         = use_calib ? state->calib.view.d_tau_depth : nullptr;
    dreq.viterbi_gamma       = cfg.viterbi_gamma;
    dreq.build_bilinear_tree = false;
    draft_fn(dreq, s);

    k_glimmer_sort_cand_rows_desc<<<static_cast<uint32_t>(kSpecMaxDraftK), 32u, 0, s>>>(
        d_cids, d_cq, d_dtoks, kSpecMaxDraftK);

    if (hop_idx == 2 || hop_idx == 3) {
      int32_t* next_anc  = (hop_idx == 2) ? state->d_hop3_anchor : state->d_hop4_anchor;
      int32_t* next_rpos = (hop_idx == 2) ? state->d_hop3_pos0   : state->d_hop4_pos0;
      k_glimmer_hyperflash_prep_hop_inputs<<<1u, 32u, 0, s>>>(
          d_dtoks, state->d_pos0, kSpecMaxDraftK, hop_idx * kSpecMaxDraftK, cfg.vocab_size,
          next_anc, next_rpos, nullptr, nullptr);

      glimmer_hyperflash::HyperFlashGateConfig gcfg = cfg.hyperflash_cfg;
      gcfg.hop_k             = kSpecMaxDraftK;
      gcfg.max_hops          = cfg.hyperflash_max_hops;
      gcfg.inputs_are_logits = false;
      gcfg.latency_mode_tag  = (cfg.mode == SPEC_SAMPLED_ZE) ? 1u : 0u;
      glimmer_hyperflash::launch_hyperflash_gate_eval(
          1, hop_idx, d_cq, kSpecMaxCands, nullptr,
          nullptr, 0,
          state->d_hf_lat, gcfg, state->d_hf_state,
          state->d_hf_mode, state->d_hf_target_m, state->d_hf_continue,
          h_next_hop_if, s);
    }
  }

  // Hyper-Flash Exact 64-Node Tree-64 Builder with PASTree Pairwise Fork Allocation
  void enqueue_hyperflash_build_tree64(
      int32_t                       slot_id,
      const GlimmerSpecRoundConfig& cfg,
      cudaStream_t                  s) {
    const auto bmode = (cfg.mode == SPEC_SAMPLED_ZE)
        ? glimmer_hyperflash::HyperFlashTreeBuildMode::ZERO_ENTROPY
        : glimmer_hyperflash::HyperFlashTreeBuildMode::GREEDY_CONFIDENCE;
    const float decay = (cfg.mode == SPEC_SAMPLED_ZE) ? 1.0f : cfg.tree_depth_decay;
    const bool has_tail_sam = (d_grace_mailbox != nullptr) || (sam_shared_slot != nullptr) ||
        (sam_pool != nullptr && cfg.enable_sam_bypass && slot_id >= 0 && slot_id < sam_pool->num_slots &&
         sam_pool->slot_state(slot_id).valid());
    glimmer_hyperflash::launch_build_hyperflash_tree64(
        1,
        state->d_anchor_tok, 0,
        state->d_hf_mode, 0,
        state->d_cand_ids,      state->d_cand_q,
        state->d_hop2_cand_ids, state->d_hop2_cand_q,
        state->d_hop3_cand_ids, state->d_hop3_cand_q,
        state->d_hop4_cand_ids, state->d_hop4_cand_q,
        /*d_pairwise_scores=*/nullptr, 0, 0, glimmer_hyperflash::kDefaultPasTreeLambda,
        kSpecMaxDraftK, kSpecMaxCands, kSpecMaxCands,
        cfg.vocab_size,
        bmode,
        state->hf_tree.view,
        cfg.tree_branch_thresh,
        decay,
        cfg.ze_beta,
        state->d_req_seeds, cfg.req_seed,
        state->d_pos0, 0,
        has_tail_sam ? state->d_hf_sam_toks : nullptr,
        glimmer_hyperflash::kSamMaxExtTokens,
        has_tail_sam ? state->d_hf_sam_len : nullptr,
        0,
        s);
  }

  // Hyper-Flash Target Verify (M=32, M=48, or M=64) + Strictly 0.000000 KL Tree-64 Verify & Commit
  // (Full parity with Wave 8/v1.6 penalties, top-k logprobs, and async grammar hooks.)
  void enqueue_hyperflash_verify_and_commit(
      int32_t                       slot_id,
      int32_t                       M_verify,
      const GlimmerSpecRoundConfig& cfg,
      float*                        ext_verify_logits,
      GlimmerCondWhileCtrlBlock*    d_while_ctrl,
      cudaStream_t                  s) {
    const bool is_ze           = (cfg.mode == SPEC_SAMPLED_ZE);
    const bool need_pen        = pen_lp_hooks.pen_enabled();
    const bool need_lp         = pen_lp_hooks.logprobs_enabled();
    const bool need_async_gram = async_gram_hooks.enabled();
    const bool is_filtered_ze  = (cfg.top_k > 0 && cfg.top_k < cfg.vocab_size) ||
                                 (cfg.top_p > 0.0f && cfg.top_p < 1.0f) ||
                                 (cfg.min_p > 0.0f);
    // Tier A (0.000000 KL): Zero-materialization online ZE epilogue when opt-in enabled!
    // Unfiltered T > 0 Tree-64 draws directly into d_verify_argmax with 0 B d_logits traffic.
    const bool use_zero_mat_ze =
        cfg.use_hyperlmhead_zero_mat && is_ze && !is_filtered_ze &&
        (M_verify >= 1 && M_verify <= kSpecTree64Nodes) &&
        !need_pen && !need_lp && !need_async_gram && cfg.target_writes_argmax;
    const bool need_logits     = (is_ze && !use_zero_mat_ze) || !cfg.target_writes_argmax ||
                                 need_pen || need_lp || need_async_gram;
    float*     logits_ptr      = (ext_verify_logits != nullptr) ? ext_verify_logits : state->d_verify_logits;
    const uint32_t hf_mode_tag = is_ze ? 1u : 0u;

    GlimmerVerifyRequest vreq{};
    vreq.batch_size         = 1;
    vreq.draft_k            = M_verify - 1;
    vreq.n_verify_tokens    = M_verify;
    vreq.tree_stride        = kSpecTree64Nodes;
    vreq.mode               = cfg.mode;
    vreq.is_tree            = true;
    vreq.need_logits        = need_logits;
    vreq.allow_graph        = cfg.allow_verify_graph;
    vreq.d_slot_ids         = nullptr;
    vreq.d_verify_tokens    = state->hf_tree.view.d_tree_tokens;
    vreq.d_pos0             = state->d_pos0;
    vreq.d_draft_len        = state->d_draft_len;
    vreq.d_bypass_flag      = state->d_bypass_flag;
    vreq.d_tree_parent      = state->hf_tree.view.d_tree_parent;
    vreq.d_tree_depth       = state->hf_tree.view.d_tree_depth;
    vreq.d_tree_mask        = state->hf_tree.view.d_tree_mask;
    vreq.d_cascade_mode     = state->d_hf_mode;
    vreq.d_verify_logits    = logits_ptr;
    vreq.d_verify_argmax    = state->d_verify_argmax;
    vreq.ze_online_zero_mat = use_zero_mat_ze;
    vreq.ze_temperature     = cfg.temperature;
    vreq.ze_top_k           = cfg.top_k;
    vreq.ze_top_p           = cfg.top_p;
    vreq.ze_min_p           = cfg.min_p;
    vreq.d_ze_req_seeds     = state->d_req_seeds;
    vreq.ze_req_seed_imm    = cfg.req_seed;

    if (need_async_gram) {
      enqueue_async_grammar_publish(vreq.d_verify_tokens, vreq.d_tree_parent, M_verify, true, s);
    }

    if (state->d_hf_ts != nullptr) {
      glimmer_hyperflash::launch_hyperflash_record_ts(state->d_hf_ts, 2, s);
    }
    target_verify_fn(vreq, s);
    if (state->d_hf_ts != nullptr && state->d_hf_lat != nullptr) {
      glimmer_hyperflash::launch_hyperflash_telemetry_update_from_ts(
          state->d_hf_lat, state->d_hf_ts, state->d_bypass_flag, M_verify, hf_mode_tag, s);
    }

    if (need_pen && logits_ptr != nullptr) {
      k_glimmer_apply_spec_penalties_exact<<<static_cast<uint32_t>(M_verify), 128u, 0, s>>>(
          logits_ptr,
          pen_lp_hooks.d_pen_cfgs,
          pen_lp_hooks.d_pen_hist_tokens,
          pen_lp_hooks.d_pen_hist_counts,
          pen_lp_hooks.d_pen_bias_tokens,
          pen_lp_hooks.d_pen_bias_vals,
          state->hf_tree.view.d_tree_tokens,
          state->hf_tree.view.d_tree_parent,
          pen_lp_hooks.pen_slot_id,
          pen_lp_hooks.pen_num_slots,
          M_verify,
          cfg.vocab_size,
          pen_lp_hooks.include_root_in_prefix ? 1 : 0);
    }

    if (need_async_gram && logits_ptr != nullptr) {
      enqueue_async_grammar_wait_and_mask(logits_ptr, M_verify, cfg.vocab_size, s);
    }

    if (!is_ze || use_zero_mat_ze) {
      if (!is_ze && (need_pen || need_async_gram || !cfg.target_writes_argmax) && logits_ptr != nullptr) {
        k_glimmer_argmax_logits<<<static_cast<uint32_t>(M_verify), 256u, 0, s>>>(
            logits_ptr, M_verify, cfg.vocab_size, state->d_verify_argmax);
      }
      glimmer_hyperflash::launch_verify_hyperflash_tree64_greedy(
          1, state->hf_tree.view, state->d_verify_argmax, s, M_verify);
      if (is_ze && cfg.enable_online_calib) {
        k_glimmer_update_tree_calib<<<1u, 32u, 0, s>>>(
            state->calib.view, state->hf_tree.view.d_n_accepted, state->d_bypass_flag, 1, cfg.draft_k);
      }
    } else {
      glimmer_hyperflash::launch_verify_hyperflash_tree64_ze(
          1, state->hf_tree.view, logits_ptr, cfg.vocab_size,
          cfg.temperature, cfg.top_k, cfg.top_p,
          state->d_req_seeds, cfg.req_seed,
          state->d_pos0, 0,
          cfg.min_p, nullptr, s, M_verify);
      if (cfg.enable_online_calib) {
        k_glimmer_update_tree_calib<<<1u, 32u, 0, s>>>(
            state->calib.view, state->hf_tree.view.d_n_accepted, state->d_bypass_flag, 1, cfg.draft_k);
      }
    }

    k_glimmer_commit_verified_round<<<1u, 32u, 0, s>>>(
        state->hf_tree.view.d_out_toks,
        state->hf_tree.view.d_n_accepted,
        state->hf_tree.view.d_bonus_tok,
        state->d_draft_len,
        state->d_bypass_flag,
        M_verify - 1,
        kSpecTree64Nodes,
        static_cast<int32_t>(cfg.mode),
        state->d_out_tokens,
        state->max_gen,
        state->d_out_count,
        state->d_max_new_tokens,
        cfg.max_new_tokens,
        state->d_stop_ids,
        state->d_n_stop_ids,
        cfg.n_stop_ids,
        state->d_anchor_tok,
        state->d_pos0,
        state->d_prev_pos0,
        state->d_n_accepted,
        state->d_total_accepted,
        state->d_bonus_tok,
        state->d_round_emitted,
        state->d_round_n_emitted,
        state->d_stop_flag,
        d_while_ctrl,
        state->d_stats,
        kSpecTree64Nodes);

    if (need_async_gram) {
      enqueue_async_grammar_record_commit(s);
    }

    enqueue_post_commit_pen_logprobs(
        cfg,
        M_verify,
        logits_ptr,
        state->hf_tree.view.d_tree_tokens,
        state->hf_tree.view.d_accepted_tree_indices,
        s);

    GlimmerCommitContext cctx{};
    cctx.batch_size              = 1;
    cctx.draft_k                 = M_verify - 1;
    cctx.n_verify_tokens         = M_verify;
    cctx.tree_stride             = kSpecTree64Nodes;
    cctx.emit_stride             = kSpecTree64Nodes;
    cctx.mode                    = cfg.mode;
    cctx.is_tree                 = true;
    cctx.d_slot_ids              = nullptr;
    cctx.d_prev_pos0             = state->d_prev_pos0;
    cctx.d_new_pos0              = state->d_pos0;
    cctx.d_n_accepted            = state->d_n_accepted;
    cctx.d_n_committed           = state->d_round_n_emitted;
    cctx.d_round_emitted         = state->d_round_emitted;
    cctx.d_accepted_tree_indices = state->hf_tree.view.d_accepted_tree_indices;
    cctx.d_stop_flag             = state->d_stop_flag;

    inject_ctx_fn(cctx, s);

    if (sam_pool != nullptr && slot_id >= 0 && slot_id < sam_pool->num_slots) {
      sam_pool->enqueue_ingest_dev_count(
          slot_id, state->d_round_emitted, state->d_round_n_emitted, M_verify, s);
    }
  }

  // Build (or reuse cached) Conditional CUDA 13.0 WHILE + IF(dflash_if) Graph for B=1.
  // NOTE: graph_lru[] strictly owns every cudaGraphExec_t; while_loop.exec_g is NEVER left
  // pointing to an LRU-owned handle at rest (prevents accidental double-free on while_loop.destroy_graph()).
  cudaError_t ensure_cond_while_graph(
      int32_t                       slot_id,
      const GlimmerSpecRoundConfig& cfg,
      float*                        ext_verify_logits,
      cudaStream_t                  cap_stream,
      cudaGraphExec_t*              out_exec_g = nullptr) {
    GlimmerNgramSamSlotState sam_st{};
    if (sam_pool != nullptr && cfg.enable_sam_bypass && slot_id >= 0 && slot_id < sam_pool->num_slots) {
      sam_st = sam_pool->slot_state(slot_id);
    }

    const CascadeRuntimePolicy cas_pol = resolve_cascade_runtime_policy();
    const bool use_cascade    = is_cascade_eligible(cfg);
    const bool use_hyperflash = is_hyperflash_eligible(cfg);
    const glimmer_cascade::CascadeGateConfig eff_cas_cfg = make_effective_cascade_cfg(cfg, cas_pol);

    GraphKey key{};
    key.mode                 = cfg.mode;
    key.slot_id              = slot_id;
    key.draft_k              = cfg.draft_k;
    key.vocab_size           = cfg.vocab_size;
    key.sam_min_hit          = cfg.sam_min_hit_bypass;
    key.enable_sam           = sam_st.valid();
    key.use_block_verify     = cfg.use_block_verify;
    key.enable_calib         = cfg.enable_online_calib;
    key.target_has_argmax    = cfg.target_writes_argmax;
    key.temperature          = cfg.temperature;
    key.top_p                = cfg.top_p;
    key.top_k                = cfg.top_k;
    key.min_p                = cfg.min_p;
    key.tree_branch_thresh   = cfg.tree_branch_thresh;
    key.tree_depth_decay     = cfg.tree_depth_decay;
    key.tree_max_kids        = cfg.tree_max_kids;
    key.tree_logit_temp      = cfg.tree_logit_temp;
    key.ze_beta              = cfg.ze_beta;
    key.hyperdrive_eps       = (cfg.hyperdrive.tier_mode == glimmer_neutr::GLIMMER_TIER_SUPERLUMINAL_8086)
        ? cfg.hyperdrive.hyperdrive_eps : 0.0f;
    key.dflash_p_min         = cfg.dflash_p_min;
    key.dflash_attn_splits   = cfg.dflash_attn_splits;
    key.is_neutr             = cfg.is_neutr;
    key.viterbi_gamma        = (cfg.mode == SPEC_GREEDY_TREE64 || cfg.mode == SPEC_SAMPLED_REJECTION)
                                   ? 0.0f : cfg.viterbi_gamma;
    key.enable_bilinear_tree = cfg.enable_bilinear_tree;
    key.grace_min_match_len  = cfg.grace_min_match_len;
    key.enable_cascade_df2   = use_cascade;
    key.cascade_t_ver16_ms   = cfg.cascade_cfg.t_ver16_ms;
    key.cascade_t_ver32_ms   = cfg.cascade_cfg.t_ver32_ms;
    key.cascade_min_e1       = cfg.cascade_cfg.min_e1;
    key.cascade_min_p_tail   = cfg.cascade_cfg.min_p_tail;
    key.cascade_hyst         = cfg.cascade_cfg.hysteresis_margin;
    key.cascade_sam_min_len  = cfg.cascade_cfg.sam_min_match_len;
    key.hyperflash_max_hops  = use_hyperflash ? cfg.hyperflash_max_hops : 2;
    key.hf_t_ver48_ms        = cfg.hyperflash_cfg.t_ver48_ms;
    key.hf_t_ver64_ms        = cfg.hyperflash_cfg.t_ver64_ms;
    key.hf_sam64_min_len     = cfg.hyperflash_cfg.sam64_min_match_len;
    key.use_hyperlmhead_zero_mat = cfg.use_hyperlmhead_zero_mat;
    key.cascade_allow_m32    = cas_pol.allow_m32;
    key.cascade_m32_margin   = eff_cas_cfg.hysteresis_margin;
    key.cascade_min_ratio    = cas_pol.min_m32_ratio;
    key.cascade_tail_window  = cas_pol.tail_window;
    key.cascade_m32_warmup   = cas_pol.min_warmup_m16;
    key.pen_active           = pen_lp_hooks.pen_enabled();
    key.pen_include_root     = pen_lp_hooks.include_root_in_prefix;
    key.pen_num_slots        = pen_lp_hooks.pen_num_slots;
    key.pen_slot_id          = pen_lp_hooks.pen_slot_id;
    key.pen_cfgs_ptr         = pen_lp_hooks.d_pen_cfgs;
    key.pen_htok_ptr         = pen_lp_hooks.d_pen_hist_tokens;
    key.pen_hcnt_ptr         = pen_lp_hooks.d_pen_hist_counts;
    key.pen_btok_ptr         = pen_lp_hooks.d_pen_bias_tokens;
    key.pen_bval_ptr         = pen_lp_hooks.d_pen_bias_vals;
    key.pen_ov_ptr           = pen_lp_hooks.d_pen_overflow_cnt;
    key.lp_active            = pen_lp_hooks.logprobs_enabled();
    key.lp_cap               = pen_lp_hooks.logprobs_cap;
    key.lp_top_k             = pen_lp_hooks.logprobs_top_k;
    key.lp_out_ptr           = pen_lp_hooks.d_logprobs_out;
    key.lp_cnt_ptr           = pen_lp_hooks.d_logprobs_count;
    key.async_gram_active    = async_gram_hooks.enabled();
    key.async_gram_slot_id   = async_gram_hooks.slot_id;
    key.async_gram_rt_ptr    = async_gram_hooks.gm_rt;
    key.async_gram_tp_i8     = async_gram_hooks.d_tree_parent_i8;
    key.tree64_m_budget      = cfg.tree64_m_budget;
    key.tree64_topology      = cfg.tree64_topology;
    key.tree64_calib_temp    = cfg.tree64_calib_temp;
    key.tree64_wide_temp     = cfg.tree64_wide_temp;
    key.tree64_deep_temp     = cfg.tree64_deep_temp;
    key.tree64_wide_p1_th    = cfg.tree64_wide_p1_thresh;
    key.tree64_deep_p1_th    = cfg.tree64_deep_p1_thresh;
    key.tree64_wide_max_dep  = cfg.tree64_wide_max_depth;
    key.tree64_d1_min        = cfg.tree64_d1_min_fanout;
    key.tree64_d1_max        = cfg.tree64_d1_max_fanout;
    key.tree64_d2_max        = cfg.tree64_d2_max_fanout;
    key.tree64_d3_max        = cfg.tree64_d3_max_fanout;
    key.enable_b51           = cfg.enable_b51_online_head;
    key.enable_b62           = cfg.enable_b62_shifted_suffix;
    key.b51_lr_b             = cfg.b51_cfg.lr_b;
    key.b51_lr_bias          = cfg.b51_cfg.lr_bias;
    key.b51_lr_a             = cfg.b51_cfg.lr_a;
    key.b51_weight_decay     = cfg.b51_cfg.weight_decay;
    key.b51_margin_target    = cfg.b51_cfg.margin_target;
    key.b51_huber_delta      = cfg.b51_cfg.huber_delta;
    key.b51_b_clamp          = cfg.b51_cfg.b_clamp;
    key.b51_bias_clamp       = cfg.b51_cfg.bias_clamp;
    key.b51_a_clamp          = cfg.b51_cfg.a_clamp;
    key.b51_logit_scale      = cfg.b51_cfg.logit_scale;
    key.b51_a_ranks          = cfg.b51_cfg.a_ranks_per_step;
    key.b51_gen              = state->b51_gen;
    key.b51_head_ptr         = state->b51_head_view;
    key.b51_hidden_f32_ptr   = state->d_b51_hidden_f32;
    if (state->b51_head_view != nullptr) {
      key.b51_d_slot_id       = state->b51_head_view->d_slot_id;
      key.b51_d_slot_to_vocab = state->b51_head_view->d_slot_to_vocab;
      key.b51_d_slot_age      = state->b51_head_view->d_slot_age;
      key.b51_d_A_bf16        = state->b51_head_view->d_A_bf16;
      key.b51_d_A_fp32        = state->b51_head_view->d_A_fp32;
      key.b51_d_B_bf16        = state->b51_head_view->d_B_bf16;
      key.b51_d_B_fp32        = state->b51_head_view->d_B_fp32;
      key.b51_d_b_sess        = state->b51_head_view->d_b_sess;
      key.b51_d_meta          = state->b51_head_view->d_meta;
    }
    key.sam_hdr_ptr          = sam_st.hdr;
    key.ext_logits_ptr       = ext_verify_logits;
    key.grace_mbox_ptr       = d_grace_mailbox;
    key.grace_cancel_ptr     = d_grace_cancel_mask;
    key.sam_shared_ptr       = sam_shared_slot;

    for (int32_t i = 0; i < kMaxCachedWhileGraphs; ++i) {
      if (graph_lru[i].valid && graph_lru[i].exec_g != nullptr && key == graph_lru[i].key) {
        graph_lru[i].last_used = ++graph_lru_clock;
        if (out_exec_g != nullptr) *out_exec_g = graph_lru[i].exec_g;
        while_loop.exec_g      = nullptr;  // non-owning; strictly owned by graph_lru[i]
        cached_key             = key;
        has_cached_graph       = true;
        return cudaSuccess;
      }
    }

    cudaError_t ce = while_loop.init_ctrl();
    if (ce != cudaSuccess) return ce;

    // Drain any prior async SAM prefill ingest before capturing graph bodies so
    // wait_async_ingest()'s capture-mode early return cannot race with sam_async_stream.
    if (sam_pool != nullptr) {
      sam_pool->sync_async_ingest_before_capture(cap_stream);
    }

    // Detach non-owning active pointer before building so destroy_graph() NEVER frees an LRU-owned exec_g!
    while_loop.exec_g = nullptr;

    if (use_hyperflash) {
#if GLIMMER_HAS_COND_GRAPH
      // Reflexive Multi-Hop Hyper-Flash Conditional CUDA 13.0 WHILE + Flat-Sibling IF Graph (0.000000 KL):
      //   [seed] -> WHILE(h_while):
      //     1) GPU SAM propose + SAM-64 bypass extend + Grace C2C mailbox poll (up to 63 toks) -> h_dflash
      //     2) IF(h_dflash): Hop-1 DFlash-2 + sort + SAM-64/Shared-SAM tail probe + Bellman Gate(1)
      //     3) k_glimmer_hyperflash_dispatch_hop1 -> resets h_hop3/h_hop4=0, sets h_hop2
      //     4) IF(h_hop2): Hop-2 DFlash-2 + sort + Bellman Gate(2) -> sets h_hop3
      //     5) IF(h_hop3): Hop-3 DFlash-2 + sort + Bellman Gate(3) -> sets h_hop4
      //     6) IF(h_hop4): Hop-4 DFlash-2 + sort
      //     7) k_glimmer_hyperflash_dispatch_final -> sets {h_build_t64, h_ver16, h_ver32, h_ver48, h_ver64}
      //     8) IF(h_build_t64): k_glimmer_build_hyperflash_tree64 (PASTree pairwise branching)
      //     9) IF(h_ver16) / IF(h_ver32) / IF(h_ver48) / IF(h_ver64): 52L Verify + 0-KL Commit + Inject + SAM
      //    10) Loop controller node
      while_loop.destroy_graph();
      ce = cudaGraphCreate(&while_loop.root_g, 0);
      if (ce != cudaSuccess) { has_cached_graph = false; return ce; }

      GlimmerCondHandle_t h_hop2 = 0, h_hop3 = 0, h_hop4 = 0;
      GlimmerCondHandle_t h_build_t64 = 0, h_ver16 = 0, h_ver32 = 0, h_ver48 = 0, h_ver64 = 0;
      if ((ce = cudaGraphConditionalHandleCreate(&while_loop.h_while,  while_loop.root_g, 0u, 0u)) != cudaSuccess ||
          (ce = cudaGraphConditionalHandleCreate(&while_loop.h_dflash, while_loop.root_g, 1u, 0u)) != cudaSuccess ||
          (ce = cudaGraphConditionalHandleCreate(&h_hop2,              while_loop.root_g, 0u, 0u)) != cudaSuccess ||
          (ce = cudaGraphConditionalHandleCreate(&h_hop3,              while_loop.root_g, 0u, 0u)) != cudaSuccess ||
          (ce = cudaGraphConditionalHandleCreate(&h_hop4,              while_loop.root_g, 0u, 0u)) != cudaSuccess ||
          (ce = cudaGraphConditionalHandleCreate(&h_build_t64,         while_loop.root_g, 0u, 0u)) != cudaSuccess ||
          (ce = cudaGraphConditionalHandleCreate(&h_ver16,             while_loop.root_g, 1u, 0u)) != cudaSuccess ||
          (ce = cudaGraphConditionalHandleCreate(&h_ver32,             while_loop.root_g, 0u, 0u)) != cudaSuccess ||
          (ce = cudaGraphConditionalHandleCreate(&h_ver48,             while_loop.root_g, 0u, 0u)) != cudaSuccess ||
          (ce = cudaGraphConditionalHandleCreate(&h_ver64,             while_loop.root_g, 0u, 0u)) != cudaSuccess) {
        while_loop.destroy_graph(); has_cached_graph = false; return ce;
      }

      cudaGraphNode_t n_seed = nullptr;
      if (d_grace_cancel_mask != nullptr) {
        glimmer_grace::GlimmerWhileDecideState*   a_ws = state->d_while_decide_state;
        glimmer_grace::GlimmerCoherentCancelMask* a_cm = d_grace_cancel_mask;
        const int32_t*                            a_ms = state->d_max_rounds;
        glimmer_grace::CondHandle_t               a_hw = while_loop.h_while;
        void* args[] = {&a_ws, &a_cm, &a_ms, &a_hw};
        cudaKernelNodeParams kp{};
        kp.func = reinterpret_cast<void*>(glimmer_grace::k_glimmer_while_seed_coherent_dev);
        kp.gridDim = dim3(1u, 1u, 1u); kp.blockDim = dim3(32u, 1u, 1u); kp.kernelParams = args;
        ce = cudaGraphAddKernelNode(&n_seed, while_loop.root_g, nullptr, 0, &kp);
      } else {
        GlimmerCondWhileCtrlBlock* a_ctrl = while_loop.d_ctrl;
        GlimmerCondHandle_t        a_hw   = while_loop.h_while;
        void* args[] = {&a_ctrl, &a_hw};
        cudaKernelNodeParams kp{};
        kp.func = reinterpret_cast<void*>(k_glimmer_cond_while_seed);
        kp.gridDim = dim3(1u, 1u, 1u); kp.blockDim = dim3(32u, 1u, 1u); kp.kernelParams = args;
        ce = cudaGraphAddKernelNode(&n_seed, while_loop.root_g, nullptr, 0, &kp);
      }
      if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }

      cudaGraphNode_t n_while = nullptr;
      cudaGraph_t     while_body = nullptr;
      {
        cudaGraphNodeParams np{};
        np.type               = cudaGraphNodeTypeConditional;
        np.conditional.handle = while_loop.h_while;
        np.conditional.type   = cudaGraphCondTypeWhile;
        np.conditional.size   = 1;
        ce = ngram_sam_detail::graph_add_node_compat(&n_while, while_loop.root_g, &n_seed, 1, &np);
        if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }
        while_body = np.conditional.phGraph_out[0];
      }

      cudaGraphNode_t prev_node = nullptr;
      if (sam_st.valid() || d_grace_mailbox == nullptr) {
        GlimmerNgramSamSlotState        a_st   = sam_st;
        int32_t*                        a_out  = state->d_draft_toks;
        int32_t*                        a_len  = state->d_draft_len;
        int32_t                         a_mk   = kSpecMaxDraftK;
        int32_t*                        a_byp  = state->d_bypass_flag;
        GlimmerCondHandle_t             a_if   = (d_grace_mailbox == nullptr) ? while_loop.h_dflash : 0;
        GlimmerNgramSamMeta*            a_meta = state->d_sam_meta;
        int32_t                         a_mh   = cfg.sam_min_hit_bypass;
        const GlimmerNgramSamSlotState* a_sh   = sam_shared_slot;
        void* args[] = {&a_st, &a_out, &a_len, &a_mk, &a_byp, &a_if, &a_meta, &a_mh, &a_sh};
        cudaKernelNodeParams kp{};
        kp.func = reinterpret_cast<void*>(k_glimmer_ngram_sam_propose);
        kp.gridDim = dim3(1u, 1u, 1u); kp.blockDim = dim3(32u, 1u, 1u); kp.kernelParams = args;
        ce = cudaGraphAddKernelNode(&prev_node, while_body, nullptr, 0, &kp);
        if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }

        if (sam_st.valid()) {
          GlimmerNgramSamSlotState        b_st   = sam_st;
          const GlimmerNgramSamSlotState* b_sh   = sam_shared_slot;
          const GlimmerNgramSamMeta*      b_meta = state->d_sam_meta;
          const int32_t*                  b_byp  = state->d_bypass_flag;
          int32_t*                        b_out  = state->d_draft_toks;
          int32_t*                        b_len  = state->d_draft_len;
          void* bargs[] = {&b_st, &b_sh, &b_meta, &b_byp, &b_out, &b_len};
          cudaKernelNodeParams bkp{};
          bkp.func = reinterpret_cast<void*>(k_glimmer_hyperflash_sam64_extend_bypass);
          bkp.gridDim = dim3(1u, 1u, 1u); bkp.blockDim = dim3(32u, 1u, 1u); bkp.kernelParams = bargs;
          cudaGraphNode_t n_ext = nullptr;
          ce = cudaGraphAddKernelNode(&n_ext, while_body, &prev_node, 1, &bkp);
          if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }
          prev_node = n_ext;
        }
      }
      if (d_grace_mailbox != nullptr) {
        glimmer_grace::GlimmerCoherentSuffixMailbox* a_mb  = d_grace_mailbox;
        const int32_t*                               a_sid = state->d_slot_ids;
        const int32_t*                               a_anc = state->d_anchor_tok;
        const int32_t*                               a_pos = state->d_pos0;
        int32_t                                      a_B   = 1;
        int32_t                                      a_mk  = kSpecTree64Nodes - 1;
        int32_t                                      a_str = kSpecTree64Nodes;
        int32_t                                      a_mh  = cfg.sam_min_hit_bypass;
        int32_t                                      a_mm  = cfg.grace_min_match_len;
        int32_t*                                     a_out = state->d_draft_toks;
        int32_t*                                     a_len = state->d_draft_len;
        int32_t*                                     a_byp = state->d_bypass_flag;
        const int32_t*                               a_eml = sam_st.valid() ? &state->d_sam_meta[0].matched_len : nullptr;
        int32_t                                      a_mrg = sam_st.valid() ? 1 : 0;
        glimmer_grace::CondHandle_t                  a_if  = while_loop.h_dflash;
        glimmer_grace::GlimmerGracePollMeta*         a_gm  = state->d_grace_poll_meta;
        void* args[] = {&a_mb, &a_sid, &a_anc, &a_pos, &a_B, &a_mk, &a_str, &a_mh, &a_mm,
                        &a_out, &a_len, &a_byp, &a_eml, &a_mrg, &a_if, &a_gm};
        cudaKernelNodeParams kp{};
        kp.func = reinterpret_cast<void*>(glimmer_grace::k_glimmer_poll_grace_mailbox);
        kp.gridDim = dim3(1u, 1u, 1u); kp.blockDim = dim3(32u, 1u, 1u); kp.kernelParams = args;
        cudaGraphNode_t n_grace = nullptr;
        ce = cudaGraphAddKernelNode(&n_grace, while_body,
                                    (prev_node != nullptr) ? &prev_node : nullptr,
                                    (prev_node != nullptr) ? 1 : 0, &kp);
        if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }
        prev_node = n_grace;
      }

      auto add_if_node = [&](GlimmerCondHandle_t h_cond, cudaGraphNode_t dep,
                             cudaGraphNode_t& out_node, cudaGraph_t& out_body) -> cudaError_t {
        cudaGraphNodeParams np{};
        np.type               = cudaGraphNodeTypeConditional;
        np.conditional.handle = h_cond;
        np.conditional.type   = cudaGraphCondTypeIf;
        np.conditional.size   = 1;
        cudaError_t err = ngram_sam_detail::graph_add_node_compat(
            &out_node, while_body, (dep != nullptr) ? &dep : nullptr, (dep != nullptr) ? 1 : 0, &np);
        if (err == cudaSuccess) out_body = np.conditional.phGraph_out[0];
        return err;
      };

      cudaGraphNode_t n_if_hop1 = nullptr;
      cudaGraph_t     g_if_hop1 = nullptr;
      ce = add_if_node(while_loop.h_dflash, prev_node, n_if_hop1, g_if_hop1);
      if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }

      ce = cudaStreamSynchronize(cap_stream);
      if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }
      ce = cudaStreamBeginCaptureToGraph(cap_stream, g_if_hop1, nullptr, nullptr, 0,
                                         cudaStreamCaptureModeThreadLocal);
      if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }
      this->enqueue_hyperflash_hop1_dflash(slot_id, cfg, cap_stream);
      cudaGraph_t cap_tmp = nullptr;
      ce = cudaStreamEndCapture(cap_stream, &cap_tmp);
      if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }

      cudaGraphNode_t n_disp1 = nullptr;
      {
        const int32_t*      a_byp = state->d_bypass_flag;
        const int32_t*      a_cnt = state->d_hf_continue;
        GlimmerCondHandle_t a_h2  = h_hop2;
        GlimmerCondHandle_t a_h3  = h_hop3;
        GlimmerCondHandle_t a_h4  = h_hop4;
        void* args[] = {&a_byp, &a_cnt, &a_h2, &a_h3, &a_h4};
        cudaKernelNodeParams kp{};
        kp.func = reinterpret_cast<void*>(k_glimmer_hyperflash_dispatch_hop1);
        kp.gridDim = dim3(1u, 1u, 1u); kp.blockDim = dim3(32u, 1u, 1u); kp.kernelParams = args;
        ce = cudaGraphAddKernelNode(&n_disp1, while_body, &n_if_hop1, 1, &kp);
        if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }
      }

      cudaGraphNode_t n_if_hop2 = nullptr;
      cudaGraph_t     g_if_hop2 = nullptr;
      ce = add_if_node(h_hop2, n_disp1, n_if_hop2, g_if_hop2);
      if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }
      ce = cudaStreamBeginCaptureToGraph(cap_stream, g_if_hop2, nullptr, nullptr, 0,
                                         cudaStreamCaptureModeThreadLocal);
      if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }
      this->enqueue_hyperflash_hop_n_dflash(2, cfg, h_hop3, cap_stream);
      ce = cudaStreamEndCapture(cap_stream, &cap_tmp);
      if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }

      cudaGraphNode_t n_if_hop3 = nullptr;
      cudaGraph_t     g_if_hop3 = nullptr;
      ce = add_if_node(h_hop3, n_if_hop2, n_if_hop3, g_if_hop3);
      if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }
      ce = cudaStreamBeginCaptureToGraph(cap_stream, g_if_hop3, nullptr, nullptr, 0,
                                         cudaStreamCaptureModeThreadLocal);
      if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }
      this->enqueue_hyperflash_hop_n_dflash(3, cfg, h_hop4, cap_stream);
      ce = cudaStreamEndCapture(cap_stream, &cap_tmp);
      if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }

      cudaGraphNode_t n_if_hop4 = nullptr;
      cudaGraph_t     g_if_hop4 = nullptr;
      ce = add_if_node(h_hop4, n_if_hop3, n_if_hop4, g_if_hop4);
      if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }
      ce = cudaStreamBeginCaptureToGraph(cap_stream, g_if_hop4, nullptr, nullptr, 0,
                                         cudaStreamCaptureModeThreadLocal);
      if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }
      this->enqueue_hyperflash_hop_n_dflash(4, cfg, 0, cap_stream);
      ce = cudaStreamEndCapture(cap_stream, &cap_tmp);
      if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }

      cudaGraphNode_t n_disp_final = nullptr;
      {
        const int32_t*                                  a_byp  = state->d_bypass_flag;
        const int32_t*                                  a_anc  = state->d_anchor_tok;
        const int32_t*                                  a_dt   = state->d_draft_toks;
        int32_t*                                        a_dl   = state->d_draft_len;
        int32_t                                         a_v    = cfg.vocab_size;
        int32_t*                                        a_hm   = state->d_hf_mode;
        int32_t*                                        a_tm   = state->d_hf_target_m;
        glimmer_hyperflash::GlimmerHyperFlashTree64View a_ht   = state->hf_tree.view;
        uint64_t*                                       a_hcnt = state->d_hf_step_counts;
        uint64_t*                                       a_ccnt = state->d_cascade_step_counts;
        GlimmerCondHandle_t                             a_hb   = h_build_t64;
        GlimmerCondHandle_t                             a_hv16 = h_ver16;
        GlimmerCondHandle_t                             a_hv32 = h_ver32;
        GlimmerCondHandle_t                             a_hv48 = h_ver48;
        GlimmerCondHandle_t                             a_hv64 = h_ver64;
        void* args[] = {&a_byp, &a_anc, &a_dt, &a_dl, &a_v, &a_hm, &a_tm, &a_ht,
                        &a_hcnt, &a_ccnt, &a_hb, &a_hv16, &a_hv32, &a_hv48, &a_hv64};
        cudaKernelNodeParams kp{};
        kp.func = reinterpret_cast<void*>(k_glimmer_hyperflash_dispatch_final);
        kp.gridDim = dim3(1u, 1u, 1u); kp.blockDim = dim3(32u, 1u, 1u); kp.kernelParams = args;
        ce = cudaGraphAddKernelNode(&n_disp_final, while_body, &n_if_hop4, 1, &kp);
        if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }
      }

      cudaGraphNode_t n_if_build = nullptr;
      cudaGraph_t     g_if_build = nullptr;
      ce = add_if_node(h_build_t64, n_disp_final, n_if_build, g_if_build);
      if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }
      ce = cudaStreamBeginCaptureToGraph(cap_stream, g_if_build, nullptr, nullptr, 0,
                                         cudaStreamCaptureModeThreadLocal);
      if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }
      this->enqueue_hyperflash_build_tree64(slot_id, cfg, cap_stream);
      ce = cudaStreamEndCapture(cap_stream, &cap_tmp);
      if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }

      GlimmerCondWhileCtrlBlock* ctrl_dev = (d_grace_cancel_mask == nullptr) ? while_loop.d_ctrl : nullptr;
      cudaGraphNode_t n_if_ver16 = nullptr, n_if_ver32 = nullptr, n_if_ver48 = nullptr, n_if_ver64 = nullptr;
      cudaGraph_t     g_if_ver16 = nullptr, g_if_ver32 = nullptr, g_if_ver48 = nullptr, g_if_ver64 = nullptr;

      ce = add_if_node(h_ver16, n_if_build, n_if_ver16, g_if_ver16);
      if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }
      ce = cudaStreamBeginCaptureToGraph(cap_stream, g_if_ver16, nullptr, nullptr, 0,
                                         cudaStreamCaptureModeThreadLocal);
      if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }
      if (state->d_hf_ts != nullptr) {
        glimmer_hyperflash::launch_hyperflash_record_ts(state->d_hf_ts, 2, cap_stream);
      }
      this->enqueue_single_post_draft(slot_id, cfg, ext_verify_logits, ctrl_dev, cap_stream, /*count_m16_step=*/false);
      if (state->d_hf_ts != nullptr && state->d_hf_lat != nullptr) {
        const uint32_t hf_mode_tag = (cfg.mode == SPEC_SAMPLED_ZE) ? 1u : 0u;
        glimmer_hyperflash::launch_hyperflash_telemetry_update_from_ts(
            state->d_hf_lat, state->d_hf_ts, state->d_bypass_flag,
            glimmer_hyperflash::kTree16Nodes, hf_mode_tag, cap_stream);
      }
      ce = cudaStreamEndCapture(cap_stream, &cap_tmp);
      if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }

      ce = add_if_node(h_ver32, n_if_ver16, n_if_ver32, g_if_ver32);
      if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }
      ce = cudaStreamBeginCaptureToGraph(cap_stream, g_if_ver32, nullptr, nullptr, 0,
                                         cudaStreamCaptureModeThreadLocal);
      if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }
      this->enqueue_hyperflash_verify_and_commit(slot_id, glimmer_hyperflash::kTree32Nodes, cfg, ext_verify_logits, ctrl_dev, cap_stream);
      ce = cudaStreamEndCapture(cap_stream, &cap_tmp);
      if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }

      ce = add_if_node(h_ver48, n_if_ver32, n_if_ver48, g_if_ver48);
      if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }
      ce = cudaStreamBeginCaptureToGraph(cap_stream, g_if_ver48, nullptr, nullptr, 0,
                                         cudaStreamCaptureModeThreadLocal);
      if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }
      this->enqueue_hyperflash_verify_and_commit(slot_id, glimmer_hyperflash::kTree48Nodes, cfg, ext_verify_logits, ctrl_dev, cap_stream);
      ce = cudaStreamEndCapture(cap_stream, &cap_tmp);
      if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }

      ce = add_if_node(h_ver64, n_if_ver48, n_if_ver64, g_if_ver64);
      if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }
      ce = cudaStreamBeginCaptureToGraph(cap_stream, g_if_ver64, nullptr, nullptr, 0,
                                         cudaStreamCaptureModeThreadLocal);
      if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }
      this->enqueue_hyperflash_verify_and_commit(slot_id, glimmer_hyperflash::kTree64Nodes, cfg, ext_verify_logits, ctrl_dev, cap_stream);
      ce = cudaStreamEndCapture(cap_stream, &cap_tmp);
      if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }

      ce = cudaStreamBeginCaptureToGraph(cap_stream, while_body, &n_if_ver64, nullptr, 1,
                                         cudaStreamCaptureModeThreadLocal);
      if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }
      if (d_grace_cancel_mask != nullptr) {
        glimmer_grace::k_glimmer_while_decide<<<1u, 32u, 0, cap_stream>>>(
            state->d_while_decide_state, d_grace_cancel_mask,
            state->d_bypass_flag, state->d_stop_flag, 1,
            while_loop.h_while, state->d_slot_ids);
      } else {
        k_glimmer_cond_while_ctrl<<<1u, 32u, 0, cap_stream>>>(
            while_loop.d_ctrl, state->d_bypass_flag, while_loop.h_while);
      }
      ce = cudaStreamEndCapture(cap_stream, &cap_tmp);
      if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }

      ce = cudaGraphInstantiate(&while_loop.exec_g, while_loop.root_g, 0);
      if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }
      cudaGraphDestroy(while_loop.root_g);
      while_loop.root_g = nullptr;
#else
      ce = cudaErrorNotSupported;
#endif
    } else if (use_cascade) {
#if GLIMMER_HAS_COND_GRAPH
      // Wave 5+Wide64 CascadeDF2 Conditional CUDA 13.0 WHILE + Flat-Sibling IF Graph (0.000000 KL!):
      //   [seed] -> WHILE(h_while):
      //     1) GPU SAM propose + optional Grace C2C mailbox poll (up to 63 tokens!) -> sets h_dflash
      //     2) IF(h_dflash): Hop-1 DFlash-2 + sort + Grace tail poll + k_glimmer_cascade_gate_eval
      //     3) k_glimmer_cascade_dispatch_and_bypass -> sets strictly mutually exclusive {h_ver16, h_ver32, h_ver64}
      //     4) IF(h_hop2): Hop-2 DFlash-2 + sort
      //     5) IF(h_build_tree32): k_glimmer_build_cascade_tree32
      //     6) IF(h_ver16): 52L verify(M=16) + Tree-16 verify/commit + inject + SAM
      //     7) IF(h_ver32): 52L verify(M=32) + Tree-32 verify/commit + inject + SAM
      //     8) [when Grace mailbox attached] IF(h_ver64): chain_to_tree64 + 52L verify(M=64) + Tree-64 Greedy/ZE verify/commit + inject + SAM
      //     9) k_glimmer_while_decide / k_glimmer_cond_while_ctrl
      while_loop.destroy_graph();
      ce = cudaGraphCreate(&while_loop.root_g, 0);
      if (ce != cudaSuccess) { has_cached_graph = false; return ce; }

      const bool has_w64 = (d_grace_mailbox != nullptr);
      GlimmerCondHandle_t h_hop2 = 0, h_build_t32 = 0, h_ver16 = 0, h_ver32 = 0, h_ver64 = 0;
      if ((ce = cudaGraphConditionalHandleCreate(&while_loop.h_while,  while_loop.root_g, 0u, 0u)) != cudaSuccess ||
          (ce = cudaGraphConditionalHandleCreate(&while_loop.h_dflash, while_loop.root_g, 1u, 0u)) != cudaSuccess ||
          (ce = cudaGraphConditionalHandleCreate(&h_hop2,              while_loop.root_g, 0u, 0u)) != cudaSuccess ||
          (ce = cudaGraphConditionalHandleCreate(&h_build_t32,         while_loop.root_g, 0u, 0u)) != cudaSuccess ||
          (ce = cudaGraphConditionalHandleCreate(&h_ver16,             while_loop.root_g, 1u, 0u)) != cudaSuccess ||
          (ce = cudaGraphConditionalHandleCreate(&h_ver32,             while_loop.root_g, 0u, 0u)) != cudaSuccess) {
        while_loop.destroy_graph(); has_cached_graph = false; return ce;
      }
      if (has_w64) {
        if ((ce = cudaGraphConditionalHandleCreate(&h_ver64, while_loop.root_g, 0u, 0u)) != cudaSuccess) {
          while_loop.destroy_graph(); has_cached_graph = false; return ce;
        }
      }

      // 1. Seed node in root_g
      cudaGraphNode_t n_seed = nullptr;
      if (d_grace_cancel_mask != nullptr) {
        glimmer_grace::GlimmerWhileDecideState*   a_ws  = state->d_while_decide_state;
        glimmer_grace::GlimmerCoherentCancelMask* a_cm  = d_grace_cancel_mask;
        const int32_t*                            a_ms  = state->d_max_rounds;
        glimmer_grace::CondHandle_t               a_hw  = while_loop.h_while;
        void* args[] = {&a_ws, &a_cm, &a_ms, &a_hw};
        cudaKernelNodeParams kp{};
        kp.func = reinterpret_cast<void*>(glimmer_grace::k_glimmer_while_seed_coherent_dev);
        kp.gridDim = dim3(1u, 1u, 1u); kp.blockDim = dim3(32u, 1u, 1u); kp.kernelParams = args;
        ce = cudaGraphAddKernelNode(&n_seed, while_loop.root_g, nullptr, 0, &kp);
      } else {
        GlimmerCondWhileCtrlBlock* a_ctrl = while_loop.d_ctrl;
        GlimmerCondHandle_t        a_hw   = while_loop.h_while;
        void* args[] = {&a_ctrl, &a_hw};
        cudaKernelNodeParams kp{};
        kp.func = reinterpret_cast<void*>(k_glimmer_cond_while_seed);
        kp.gridDim = dim3(1u, 1u, 1u); kp.blockDim = dim3(32u, 1u, 1u); kp.kernelParams = args;
        ce = cudaGraphAddKernelNode(&n_seed, while_loop.root_g, nullptr, 0, &kp);
      }
      if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }

      // 2. WHILE(h_while) node in root_g
      cudaGraphNode_t n_while = nullptr;
      cudaGraph_t     while_body = nullptr;
      {
        cudaGraphNodeParams np{};
        np.type               = cudaGraphNodeTypeConditional;
        np.conditional.handle = while_loop.h_while;
        np.conditional.type   = cudaGraphCondTypeWhile;
        np.conditional.size   = 1;
        ce = ngram_sam_detail::graph_add_node_compat(&n_while, while_loop.root_g, &n_seed, 1, &np);
        if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }
        while_body = np.conditional.phGraph_out[0];
      }

      // 3. Inside while_body: GPU SAM propose + optional Grace C2C mailbox poll (up to 31 tokens!)
      cudaGraphNode_t prev_node = nullptr;
      if (sam_st.valid() || d_grace_mailbox == nullptr) {
        GlimmerNgramSamSlotState        a_st   = sam_st;
        int32_t*                        a_out  = state->d_draft_toks;
        int32_t*                        a_len  = state->d_draft_len;
        int32_t                         a_mk   = kSpecMaxDraftK;
        int32_t*                        a_byp  = state->d_bypass_flag;
        GlimmerCondHandle_t             a_if   = (d_grace_mailbox == nullptr) ? while_loop.h_dflash : 0;
        GlimmerNgramSamMeta*            a_meta = state->d_sam_meta;
        int32_t                         a_mh   = cfg.sam_min_hit_bypass;
        const GlimmerNgramSamSlotState* a_sh   = sam_shared_slot;
        void* args[] = {&a_st, &a_out, &a_len, &a_mk, &a_byp, &a_if, &a_meta, &a_mh, &a_sh};
        cudaKernelNodeParams kp{};
        kp.func = reinterpret_cast<void*>(k_glimmer_ngram_sam_propose);
        kp.gridDim = dim3(1u, 1u, 1u); kp.blockDim = dim3(32u, 1u, 1u); kp.kernelParams = args;
        ce = cudaGraphAddKernelNode(&prev_node, while_body, nullptr, 0, &kp);
        if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }
      }
      if (d_grace_mailbox != nullptr) {
        glimmer_grace::GlimmerCoherentSuffixMailbox* a_mb  = d_grace_mailbox;
        const int32_t*                               a_sid = state->d_slot_ids;
        const int32_t*                               a_anc = state->d_anchor_tok;
        const int32_t*                               a_pos = state->d_pos0;
        int32_t                                      a_B   = 1;
        int32_t                                      a_mk  = kSpecMaxVerifyNodes - 1;  // 63!
        int32_t                                      a_str = kSpecMaxVerifyNodes;      // 64!
        int32_t                                      a_mh  = cfg.sam_min_hit_bypass;
        int32_t                                      a_mm  = cfg.grace_min_match_len;
        int32_t*                                     a_out = state->d_draft_toks;
        int32_t*                                     a_len = state->d_draft_len;
        int32_t*                                     a_byp = state->d_bypass_flag;
        const int32_t*                               a_eml = sam_st.valid() ? &state->d_sam_meta[0].matched_len : nullptr;
        int32_t                                      a_mrg = sam_st.valid() ? 1 : 0;
        glimmer_grace::CondHandle_t                  a_if  = while_loop.h_dflash;
        glimmer_grace::GlimmerGracePollMeta*         a_gm  = state->d_grace_poll_meta;
        void* args[] = {&a_mb, &a_sid, &a_anc, &a_pos, &a_B, &a_mk, &a_str, &a_mh, &a_mm,
                        &a_out, &a_len, &a_byp, &a_eml, &a_mrg, &a_if, &a_gm};
        cudaKernelNodeParams kp{};
        kp.func = reinterpret_cast<void*>(glimmer_grace::k_glimmer_poll_grace_mailbox);
        kp.gridDim = dim3(1u, 1u, 1u); kp.blockDim = dim3(32u, 1u, 1u); kp.kernelParams = args;
        cudaGraphNode_t n_grace = nullptr;
        ce = cudaGraphAddKernelNode(&n_grace, while_body,
                                    (prev_node != nullptr) ? &prev_node : nullptr,
                                    (prev_node != nullptr) ? 1 : 0, &kp);
        if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }
        prev_node = n_grace;
      }

      auto add_if_node = [&](GlimmerCondHandle_t h_cond, cudaGraphNode_t dep,
                             cudaGraphNode_t& out_node, cudaGraph_t& out_body) -> cudaError_t {
        cudaGraphNodeParams np{};
        np.type               = cudaGraphNodeTypeConditional;
        np.conditional.handle = h_cond;
        np.conditional.type   = cudaGraphCondTypeIf;
        np.conditional.size   = 1;
        cudaError_t err = ngram_sam_detail::graph_add_node_compat(
            &out_node, while_body, (dep != nullptr) ? &dep : nullptr, (dep != nullptr) ? 1 : 0, &np);
        if (err == cudaSuccess) out_body = np.conditional.phGraph_out[0];
        return err;
      };

      // 4. IF(h_dflash): Hop-1 DFlash-2 + sort + Grace tail poll + Cascade gate eval
      cudaGraphNode_t n_if_hop1 = nullptr;
      cudaGraph_t     g_if_hop1 = nullptr;
      ce = add_if_node(while_loop.h_dflash, prev_node, n_if_hop1, g_if_hop1);
      if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }

      ce = cudaStreamSynchronize(cap_stream);
      if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }
      ce = cudaStreamBeginCaptureToGraph(cap_stream, g_if_hop1, nullptr, nullptr, 0,
                                         cudaStreamCaptureModeThreadLocal);
      if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }
      this->enqueue_cascade_hop1_dflash(slot_id, cfg, cap_stream);
      cudaGraph_t cap_tmp = nullptr;
      ce = cudaStreamEndCapture(cap_stream, &cap_tmp);
      if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }

      // 5. Cascade dispatch + bypass Tree-16/Tree-32/Tree-64 WideVerifyPolicy kernel node
      cudaGraphNode_t n_disp = nullptr;
      {
        const int32_t*                             a_byp  = state->d_bypass_flag;
        const int32_t*                             a_anc  = state->d_anchor_tok;
        const int32_t*                             a_dt   = state->d_draft_toks;
        int32_t*                                   a_dl   = state->d_draft_len;
        int32_t                                    a_v    = cfg.vocab_size;
        int32_t*                                   a_cm   = state->d_cascade_mode;
        int32_t*                                   a_tm   = state->d_cascade_target_m;
        int32_t*                                   a_dh2  = state->d_cascade_do_hop2;
        int32_t*                                   a_dv32 = state->d_cascade_do_ver32;
        glimmer_cascade::GlimmerCascadeTree32View  a_ct   = state->cascade_tree.view;
        uint64_t*                                  a_cnt  = state->d_cascade_step_counts;
        GlimmerCondHandle_t                        a_hh2  = h_hop2;
        GlimmerCondHandle_t                        a_hb   = h_build_t32;
        GlimmerCondHandle_t                        a_hv16 = h_ver16;
        GlimmerCondHandle_t                        a_hv32 = h_ver32;
        GlimmerCondHandle_t                        a_hv64 = h_ver64;
        const glimmer_grace::GlimmerGracePollMeta* a_gm   = has_w64 ? state->d_grace_poll_meta : nullptr;
        const GlimmerNgramSamMeta*                 a_sm   = sam_st.valid() ? state->d_sam_meta : nullptr;
        int32_t                                    a_aw64 = has_w64 ? 1 : 0;
        void* args[] = {&a_byp, &a_anc, &a_dt, &a_dl, &a_v, &a_cm, &a_tm, &a_dh2, &a_dv32,
                        &a_ct, &a_cnt, &a_hh2, &a_hb, &a_hv16, &a_hv32, &a_hv64, &a_gm, &a_sm, &a_aw64};
        cudaKernelNodeParams kp{};
        kp.func = reinterpret_cast<void*>(k_glimmer_cascade_dispatch_and_bypass);
        kp.gridDim = dim3(1u, 1u, 1u); kp.blockDim = dim3(32u, 1u, 1u); kp.kernelParams = args;
        ce = cudaGraphAddKernelNode(&n_disp, while_body, &n_if_hop1, 1, &kp);
        if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }
      }

      // 6. IF(h_hop2): Hop-2 DFlash-2 draft + sort (runs ONLY when mode == 1!)
      cudaGraphNode_t n_if_hop2 = nullptr;
      cudaGraph_t     g_if_hop2 = nullptr;
      ce = add_if_node(h_hop2, n_disp, n_if_hop2, g_if_hop2);
      if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }
      ce = cudaStreamBeginCaptureToGraph(cap_stream, g_if_hop2, nullptr, nullptr, 0,
                                         cudaStreamCaptureModeThreadLocal);
      if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }
      this->enqueue_cascade_hop2_dflash(cfg, cap_stream);
      ce = cudaStreamEndCapture(cap_stream, &cap_tmp);
      if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }

      // 7. IF(h_build_t32): Build exact Cascade Tree-32 (runs ONLY for Mode 1 DF2 & Mode 2 SAM!)
      cudaGraphNode_t n_if_build = nullptr;
      cudaGraph_t     g_if_build = nullptr;
      ce = add_if_node(h_build_t32, n_if_hop2, n_if_build, g_if_build);
      if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }
      ce = cudaStreamBeginCaptureToGraph(cap_stream, g_if_build, nullptr, nullptr, 0,
                                         cudaStreamCaptureModeThreadLocal);
      if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }
      this->enqueue_cascade_build_tree32(slot_id, cfg, cap_stream);
      ce = cudaStreamEndCapture(cap_stream, &cap_tmp);
      if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }

      // 8. IF(h_ver16): Exact Wave 4 Bilinear Tree-16 M=16 Verify + 48-CTA Fast ZE + Commit + Inject + SAM
      GlimmerCondWhileCtrlBlock* ctrl_dev = (d_grace_cancel_mask == nullptr) ? while_loop.d_ctrl : nullptr;
      cudaGraphNode_t n_if_ver16 = nullptr;
      cudaGraph_t     g_if_ver16 = nullptr;
      ce = add_if_node(h_ver16, n_if_build, n_if_ver16, g_if_ver16);
      if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }
      ce = cudaStreamBeginCaptureToGraph(cap_stream, g_if_ver16, nullptr, nullptr, 0,
                                         cudaStreamCaptureModeThreadLocal);
      if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }
      const bool rec_tel = cascade_telemetry_enabled() &&
                           (state->d_cascade_ts != nullptr) &&
                           (state->d_cascade_lat != nullptr);
      if (rec_tel) {
        glimmer_cascade::launch_cascade_record_ts(state->d_cascade_ts, 2, cap_stream);
      }
      this->enqueue_single_post_draft(slot_id, cfg, ext_verify_logits, ctrl_dev, cap_stream, /*count_m16_step=*/false);
      if (rec_tel) {
        k_glimmer_cascade_telemetry_update_guarded<<<1u, 32u, 0, cap_stream>>>(
            state->d_cascade_lat, state->d_cascade_ts, state->d_bypass_flag,
            state->d_cascade_obs_counts, /*is_ver32=*/0, cas_pol.min_m32_ratio);
      }
      ce = cudaStreamEndCapture(cap_stream, &cap_tmp);
      if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }

      // 9. IF(h_ver32): Verify M=32 + Commit + Inject + SAM
      cudaGraphNode_t n_if_ver32 = nullptr;
      cudaGraph_t     g_if_ver32 = nullptr;
      ce = add_if_node(h_ver32, n_if_ver16, n_if_ver32, g_if_ver32);
      if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }
      ce = cudaStreamBeginCaptureToGraph(cap_stream, g_if_ver32, nullptr, nullptr, 0,
                                         cudaStreamCaptureModeThreadLocal);
      if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }
      if (rec_tel) {
        glimmer_cascade::launch_cascade_record_ts(state->d_cascade_ts, 2, cap_stream);
      }
      this->enqueue_cascade_verify_and_commit(slot_id, kSpecCascadeNodes, cfg, ext_verify_logits, ctrl_dev, cap_stream);
      if (rec_tel) {
        k_glimmer_cascade_telemetry_update_guarded<<<1u, 32u, 0, cap_stream>>>(
            state->d_cascade_lat, state->d_cascade_ts, state->d_bypass_flag,
            state->d_cascade_obs_counts, /*is_ver32=*/1, cas_pol.min_m32_ratio);
      }
      ce = cudaStreamEndCapture(cap_stream, &cap_tmp);
      if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }

      // 9b. IF(h_ver64): Sibling Wide W=64 Bypass Verify (M=64) + Greedy/ZE Verify + Commit + Inject + SAM
      cudaGraphNode_t n_last_ver = n_if_ver32;
      if (has_w64) {
        cudaGraphNode_t n_if_ver64 = nullptr;
        cudaGraph_t     g_if_ver64 = nullptr;
        ce = add_if_node(h_ver64, n_if_ver32, n_if_ver64, g_if_ver64);
        if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }
        ce = cudaStreamBeginCaptureToGraph(cap_stream, g_if_ver64, nullptr, nullptr, 0,
                                           cudaStreamCaptureModeThreadLocal);
        if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }
        glimmer_tree64::k_glimmer_chain_to_tree64<<<1u, 64u, 0, cap_stream>>>(
            1, kSpecMaxVerifyNodes - 1, kSpecMaxVerifyNodes, cfg.vocab_size,
            state->d_anchor_tok, state->d_draft_toks, state->d_draft_len,
            state->d_bypass_flag, /*only_when_bypass=*/0, kSpecTree64Nodes,
            state->omni_tree64.view);
        this->enqueue_cascade_verify64_and_commit(slot_id, cfg, ext_verify_logits, ctrl_dev, cap_stream);
        ce = cudaStreamEndCapture(cap_stream, &cap_tmp);
        if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }
        n_last_ver = n_if_ver64;
      }

      // 10. Loop controller node in while_body after n_last_ver
      ce = cudaStreamBeginCaptureToGraph(cap_stream, while_body, &n_last_ver, nullptr, 1,
                                         cudaStreamCaptureModeThreadLocal);
      if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }
      if (d_grace_cancel_mask != nullptr) {
        glimmer_grace::k_glimmer_while_decide<<<1u, 32u, 0, cap_stream>>>(
            state->d_while_decide_state, d_grace_cancel_mask,
            state->d_bypass_flag, state->d_stop_flag, 1,
            while_loop.h_while, state->d_slot_ids);
      } else {
        k_glimmer_cond_while_ctrl<<<1u, 32u, 0, cap_stream>>>(
            while_loop.d_ctrl, state->d_bypass_flag, while_loop.h_while);
      }
      ce = cudaStreamEndCapture(cap_stream, &cap_tmp);
      if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }

      // 11. Instantiate executable graph & release template
      ce = cudaGraphInstantiate(&while_loop.exec_g, while_loop.root_g, 0);
      if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }
      cudaGraphDestroy(while_loop.root_g);
      while_loop.root_g = nullptr;
#else
      ce = cudaErrorNotSupported;
#endif
    } else if (d_grace_mailbox == nullptr && d_grace_cancel_mask == nullptr) {
      GlimmerCondWhileCtrlBlock* ctrl_dev = while_loop.d_ctrl;
      ce = while_loop.build(
          cap_stream,
          sam_st,
          state->d_draft_toks,
          state->d_draft_len,
          cfg.draft_k,
          state->d_bypass_flag,
          state->d_sam_meta,
          cfg.sam_min_hit_bypass,
          [&](cudaStream_t cs) {
            this->enqueue_single_dflash_body(cfg, cs, slot_id);
          },
          [&](cudaStream_t cs) {
            this->enqueue_single_post_draft(slot_id, cfg, ext_verify_logits, ctrl_dev, cs);
          },
          /*release_template_graph=*/true,
          sam_shared_slot);
    } else {
#if GLIMMER_HAS_COND_GRAPH
      // Wave 4-N5 Grace Coherent C2C Conditional WHILE + IF Graph:
      //   [seed: k_glimmer_while_seed_coherent or k_glimmer_cond_while_seed]
      //     -> WHILE(h_while):
      //          1) k_glimmer_ngram_sam_propose (with optional sam_shared_slot)
      //          2) k_glimmer_poll_grace_mailbox (merges Grace Suffix256K/AlphaSAM/Corpus + sets h_dflash!)
      //          3) IF(h_dflash) -> DFlash-2 5L + W2-202K + Bilinear Tree-16
      //          4) target verify + commit + inject_ctx + SAM ingest
      //          5) k_glimmer_while_decide (0-us SSE disconnect / K-way sibling abort!)
      while_loop.destroy_graph();
      ce = cudaGraphCreate(&while_loop.root_g, 0);
      if (ce != cudaSuccess) { has_cached_graph = false; return ce; }

      ce = cudaGraphConditionalHandleCreate(&while_loop.h_while, while_loop.root_g, 0u, 0u);
      if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }
      ce = cudaGraphConditionalHandleCreate(&while_loop.h_dflash, while_loop.root_g, 1u, 0u);
      if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }

      // 1. Seed kernel node in root_g
      cudaGraphNode_t n_seed = nullptr;
      if (d_grace_cancel_mask != nullptr) {
        glimmer_grace::GlimmerWhileDecideState*   a_ws  = state->d_while_decide_state;
        glimmer_grace::GlimmerCoherentCancelMask* a_cm  = d_grace_cancel_mask;
        const int32_t*                            a_ms  = state->d_max_rounds;
        glimmer_grace::CondHandle_t               a_hw  = while_loop.h_while;
        void* args[] = {&a_ws, &a_cm, &a_ms, &a_hw};
        cudaKernelNodeParams kp{};
        kp.func         = reinterpret_cast<void*>(glimmer_grace::k_glimmer_while_seed_coherent_dev);
        kp.gridDim      = dim3(1u, 1u, 1u);
        kp.blockDim     = dim3(32u, 1u, 1u);
        kp.kernelParams = args;
        ce = cudaGraphAddKernelNode(&n_seed, while_loop.root_g, nullptr, 0, &kp);
      } else {
        GlimmerCondWhileCtrlBlock* a_ctrl = while_loop.d_ctrl;
        GlimmerCondHandle_t        a_hw   = while_loop.h_while;
        void* args[] = {&a_ctrl, &a_hw};
        cudaKernelNodeParams kp{};
        kp.func         = reinterpret_cast<void*>(k_glimmer_cond_while_seed);
        kp.gridDim      = dim3(1u, 1u, 1u);
        kp.blockDim     = dim3(32u, 1u, 1u);
        kp.kernelParams = args;
        ce = cudaGraphAddKernelNode(&n_seed, while_loop.root_g, nullptr, 0, &kp);
      }
      if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }

      // 2. WHILE(h_while) node in root_g
      cudaGraphNode_t n_while = nullptr;
      cudaGraph_t     while_body = nullptr;
      {
        cudaGraphNodeParams np{};
        np.type               = cudaGraphNodeTypeConditional;
        np.conditional.handle = while_loop.h_while;
        np.conditional.type   = cudaGraphCondTypeWhile;
        np.conditional.size   = 1;
        ce = ngram_sam_detail::graph_add_node_compat(&n_while, while_loop.root_g, &n_seed, 1, &np);
        if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }
        while_body = np.conditional.phGraph_out[0];
      }

      // 3. Inside while_body: Node A1 = GPU SAM propose (and/or Node A2 = Grace C2C mailbox poll)
      cudaGraphNode_t prev_node = nullptr;
      if (sam_st.valid() || d_grace_mailbox == nullptr) {
        GlimmerNgramSamSlotState        a_st   = sam_st;
        int32_t*                        a_out  = state->d_draft_toks;
        int32_t*                        a_len  = state->d_draft_len;
        int32_t                         a_mk   = cfg.draft_k;
        int32_t*                        a_byp  = state->d_bypass_flag;
        GlimmerCondHandle_t             a_if   = (d_grace_mailbox == nullptr) ? while_loop.h_dflash : 0;
        GlimmerNgramSamMeta*            a_meta = state->d_sam_meta;
        int32_t                         a_mh   = cfg.sam_min_hit_bypass;
        const GlimmerNgramSamSlotState* a_sh   = sam_shared_slot;
        void* args[] = {&a_st, &a_out, &a_len, &a_mk, &a_byp, &a_if, &a_meta, &a_mh, &a_sh};
        cudaKernelNodeParams kp{};
        kp.func         = reinterpret_cast<void*>(k_glimmer_ngram_sam_propose);
        kp.gridDim      = dim3(1u, 1u, 1u);
        kp.blockDim     = dim3(32u, 1u, 1u);
        kp.kernelParams = args;
        ce = cudaGraphAddKernelNode(&prev_node, while_body, nullptr, 0, &kp);
        if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }
      }
      if (d_grace_mailbox != nullptr) {
        const bool is_t64 = is_spec_tree64_mode(cfg.mode);
        glimmer_grace::GlimmerCoherentSuffixMailbox* a_mb  = d_grace_mailbox;
        const int32_t*                               a_sid = state->d_slot_ids;
        const int32_t*                               a_anc = state->d_anchor_tok;
        const int32_t*                               a_pos = state->d_pos0;
        int32_t                                      a_B   = 1;
        int32_t                                      a_mk  = is_t64
            ? std::max<int32_t>(1, std::min<int32_t>(cfg.tree64_m_budget - 1, kSpecMaxVerifyNodes - 1))
            : cfg.draft_k;
        int32_t                                      a_str = is_t64 ? kSpecMaxVerifyNodes : cfg.draft_k;
        int32_t                                      a_mh  = cfg.sam_min_hit_bypass;
        int32_t                                      a_mm  = cfg.grace_min_match_len;
        int32_t*                                     a_out = state->d_draft_toks;
        int32_t*                                     a_len = state->d_draft_len;
        int32_t*                                     a_byp = state->d_bypass_flag;
        const int32_t*                               a_eml = sam_st.valid() ? &state->d_sam_meta[0].matched_len : nullptr;
        int32_t                                      a_mrg = sam_st.valid() ? 1 : 0;
        glimmer_grace::CondHandle_t                  a_if  = while_loop.h_dflash;
        glimmer_grace::GlimmerGracePollMeta*         a_gm  = state->d_grace_poll_meta;
        void* args[] = {&a_mb, &a_sid, &a_anc, &a_pos, &a_B, &a_mk, &a_str, &a_mh, &a_mm,
                        &a_out, &a_len, &a_byp, &a_eml, &a_mrg, &a_if, &a_gm};
        cudaKernelNodeParams kp{};
        kp.func         = reinterpret_cast<void*>(glimmer_grace::k_glimmer_poll_grace_mailbox);
        kp.gridDim      = dim3(1u, 1u, 1u);
        kp.blockDim     = dim3(32u, 1u, 1u);
        kp.kernelParams = args;
        cudaGraphNode_t n_grace = nullptr;
        ce = cudaGraphAddKernelNode(&n_grace, while_body,
                                    (prev_node != nullptr) ? &prev_node : nullptr,
                                    (prev_node != nullptr) ? 1 : 0, &kp);
        if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }
        prev_node = n_grace;
      }

      // 4. Inside while_body: IF(h_dflash) -> runs DFlash-2 ONLY on SAM + Grace miss!
      cudaGraphNode_t n_if = nullptr;
      cudaGraph_t     if_body = nullptr;
      {
        cudaGraphNodeParams np{};
        np.type               = cudaGraphNodeTypeConditional;
        np.conditional.handle = while_loop.h_dflash;
        np.conditional.type   = cudaGraphCondTypeIf;
        np.conditional.size   = 1;
        ce = ngram_sam_detail::graph_add_node_compat(
            &n_if, while_body,
            (prev_node != nullptr) ? &prev_node : nullptr,
            (prev_node != nullptr) ? 1 : 0, &np);
        if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }
        if_body = np.conditional.phGraph_out[0];
      }

      // 5. Capture DFlash-2 body directly into if_body
      ce = cudaStreamSynchronize(cap_stream);
      if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }
      ce = cudaStreamBeginCaptureToGraph(cap_stream, if_body, nullptr, nullptr, 0,
                                         cudaStreamCaptureModeThreadLocal);
      if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }
      this->enqueue_single_dflash_body(cfg, cap_stream, slot_id);
      cudaGraph_t cap_if = nullptr;
      ce = cudaStreamEndCapture(cap_stream, &cap_if);
      if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }

      // 6. Capture post-draft + loop controller into while_body after n_if
      ce = cudaStreamBeginCaptureToGraph(cap_stream, while_body, &n_if, nullptr, 1,
                                         cudaStreamCaptureModeThreadLocal);
      if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }
      GlimmerCondWhileCtrlBlock* ctrl_dev = (d_grace_cancel_mask == nullptr) ? while_loop.d_ctrl : nullptr;
      this->enqueue_single_post_draft(slot_id, cfg, ext_verify_logits, ctrl_dev, cap_stream);
      if (d_grace_cancel_mask != nullptr) {
        glimmer_grace::k_glimmer_while_decide<<<1u, 32u, 0, cap_stream>>>(
            state->d_while_decide_state, d_grace_cancel_mask,
            state->d_bypass_flag, state->d_stop_flag, 1,
            while_loop.h_while, state->d_slot_ids);
      } else {
        k_glimmer_cond_while_ctrl<<<1u, 32u, 0, cap_stream>>>(
            while_loop.d_ctrl, state->d_bypass_flag, while_loop.h_while);
      }
      cudaGraph_t cap_post = nullptr;
      ce = cudaStreamEndCapture(cap_stream, &cap_post);
      if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }

      // 7. Instantiate executable graph & release template
      ce = cudaGraphInstantiate(&while_loop.exec_g, while_loop.root_g, 0);
      if (ce != cudaSuccess) { while_loop.destroy_graph(); has_cached_graph = false; return ce; }
      cudaGraphDestroy(while_loop.root_g);
      while_loop.root_g = nullptr;
#else
      ce = cudaErrorNotSupported;
#endif
    }
    if (ce != cudaSuccess || while_loop.exec_g == nullptr) {
      while_loop.destroy_graph();
      has_cached_graph = false;
      return (ce != cudaSuccess) ? ce : cudaErrorUnknown;
    }
    int32_t victim = -1;
    for (int32_t i = 0; i < kMaxCachedWhileGraphs; ++i) {
      if (!graph_lru[i].valid || graph_lru[i].exec_g == nullptr) {
        victim = i;
        break;
      }
      if (victim < 0 || graph_lru[i].last_used < graph_lru[victim].last_used) {
        victim = i;
      }
    }
    if (graph_lru[victim].exec_g != nullptr) {
      cudaGraphExecDestroy(graph_lru[victim].exec_g);
      graph_lru[victim].exec_g = nullptr;
    }
    cudaGraphExec_t built_exec  = while_loop.exec_g;
    while_loop.exec_g           = nullptr;  // ownership transferred strictly to graph_lru[victim]
    graph_lru[victim].key       = key;
    graph_lru[victim].exec_g    = built_exec;
    graph_lru[victim].last_used = ++graph_lru_clock;
    graph_lru[victim].valid     = true;
    if (out_exec_g != nullptr) *out_exec_g = built_exec;
    cached_key                  = key;
    has_cached_graph            = true;
    return cudaSuccess;
  }

  // Read back B=1 results cleanly via pinned staging buffer
  cudaError_t readback_single_result(
      int32_t*                  h_out_tokens,
      int32_t                   max_out_tokens,
      GlimmerSpecDevLoopResult* out_res,
      bool                      from_while_graph,
      cudaStream_t              s) const {
    // Wave 7 Single-DMA / Single-Sync Readback: packs all 8 scalars + up to 64 emitted tokens into ONE
    // 320B pinned D2H transfer (deletes 8 tiny DMA descriptors + 2nd cudaStreamSynchronize per round!).
    auto* hm = state->h_meta;
    const bool read_grace_wds = from_while_graph && (d_grace_cancel_mask != nullptr) &&
                                (state->d_while_decide_state != nullptr);
    const int32_t inline_cap = (h_out_tokens != nullptr && max_out_tokens > 0)
        ? ((max_out_tokens < kSpecInlineReadbackToks) ? max_out_tokens : kSpecInlineReadbackToks)
        : 0;
    k_glimmer_pack_single_readback<<<1u, 64u, 0, s>>>(
        state->d_single_pkt,
        state->d_out_count, state->d_total_accepted, state->d_anchor_tok, state->d_pos0,
        state->d_stop_flag, state->d_bypass_flag, state->d_rng_state,
        read_grace_wds ? state->d_while_decide_state : nullptr,
        state->d_out_tokens, inline_cap, state->omni_tree64.view.d_root_p1,
        state->d_stats);
    cudaError_t ce = cudaMemcpyAsync(
        &hm->single_pkt, state->d_single_pkt, sizeof(GlimmerSingleReadbackPacket),
        cudaMemcpyDeviceToHost, s);
    if (ce != cudaSuccess) return ce;
    if ((ce = cudaStreamSynchronize(s)) != cudaSuccess) return ce;

    const auto& pkt = hm->single_pkt;
    const uint64_t prev_drafted  = state->h_last_stats_drafted;
    const uint64_t cur_drafted   = pkt.stats_drafted;
    const uint64_t burst_drafted = (cur_drafted >= prev_drafted) ? (cur_drafted - prev_drafted) : cur_drafted;
    state->h_last_stats_drafted  = cur_drafted;
    const int32_t n_emit = pkt.out_count;
    if (h_out_tokens != nullptr && max_out_tokens > 0 && n_emit > 0) {
      const int32_t copy_n = (n_emit < max_out_tokens) ? n_emit : max_out_tokens;
      if (copy_n <= kSpecInlineReadbackToks) {
        std::memcpy(h_out_tokens, pkt.inline_tokens, static_cast<size_t>(copy_n) * sizeof(int32_t));
      } else {
        ce = cudaMemcpyAsync(h_out_tokens, state->d_out_tokens,
                             static_cast<size_t>(copy_n) * sizeof(int32_t),
                             cudaMemcpyDeviceToHost, s);
        if (ce != cudaSuccess) return ce;
        ce = cudaStreamSynchronize(s);
        if (ce != cudaSuccess) return ce;
      }
    }

    if (out_res != nullptr) {
      out_res->n_emitted      = n_emit;
      out_res->n_accepted     = pkt.total_accepted;
      out_res->last_tok       = pkt.out_anchor;
      out_res->new_pos0       = pkt.out_pos0;
      out_res->stopped        = pkt.stop_flag;
      out_res->rng_state_out  = pkt.out_rng_state;
      out_res->drafts_offered = burst_drafted;
      out_res->root_p1        = pkt.root_p1;
      if (read_grace_wds) {
        out_res->rounds_executed   = pkt.wds_steps;
        out_res->sam_bypass_rounds = pkt.wds_bypass_cnt;
        out_res->dflash_rounds     = pkt.wds_dflash_cnt;
      } else if (from_while_graph && while_loop.h_ctrl != nullptr) {
        out_res->rounds_executed   = while_loop.h_ctrl->step_counter;
        out_res->sam_bypass_rounds = while_loop.h_ctrl->bypass_steps;
        out_res->dflash_rounds     = while_loop.h_ctrl->dflash_steps;
      } else {
        out_res->rounds_executed   = 1;
        out_res->sam_bypass_rounds = (pkt.bypass_flag != 0) ? 1 : 0;
        out_res->dflash_rounds     = (pkt.bypass_flag != 0) ? 0 : 1;
      }
    }
    return cudaSuccess;
  }

  // --------------------------------------------------------------------------
  // Public API 1: Conditional CUDA 13.0 WHILE + IF(dflash_if) Greedy DevLoop
  // Executes up to `cfg.max_rounds` (dozens of tokens!) completely on-GPU with
  // ZERO host-CPU round-trips, skipping all 5 DFlash-2 layers in ~9.2 us on SAM hit!
  // --------------------------------------------------------------------------
  cudaError_t run_greedy_devloop(
      int32_t                       slot_id,
      int32_t                       initial_anchor_tok,
      int32_t                       initial_pos0,
      const GlimmerSpecRoundConfig& user_cfg,
      int32_t*                      h_out_tokens      = nullptr,
      int32_t                       max_out_tokens    = 0,
      GlimmerSpecDevLoopResult*     out_res           = nullptr,
      cudaStream_t                  user_stream       = 0,
      float*                        ext_verify_logits = nullptr,
      bool                          sync_to_host      = true) {
    if (state == nullptr || !state->initialized()) return cudaErrorInvalidValue;
    GlimmerSpecRoundConfig cfg = user_cfg;
    if (cfg.mode != SPEC_GREEDY_CHAIN && cfg.mode != SPEC_GREEDY_TREE16 && cfg.mode != SPEC_GREEDY_TREE64) {
      cfg.mode = SPEC_GREEDY_CHAIN;
    }
    cfg.sanitize();
    if (max_out_tokens > 0 && max_out_tokens < cfg.max_new_tokens) {
      cfg.max_new_tokens = max_out_tokens;
    }
    if (cfg.max_new_tokens > state->max_gen) cfg.max_new_tokens = state->max_gen;

    cudaStream_t s = nullptr;
    cudaError_t ce = resolve_capture_stream(user_stream, s);
    if (ce != cudaSuccess) return ce;

    if (GlimmerCondWhileSpecLoop::supported()) {
      if (sam_pool != nullptr) {
        sam_pool->sync_async_ingest_before_capture(s);
      }
      cudaGraphExec_t active_exec = nullptr;
      ce = ensure_cond_while_graph(slot_id, cfg, ext_verify_logits, s, &active_exec);
      if (ce != cudaSuccess) return ce;

      const GlimmerSingleLaunchInit init_p =
          make_single_init_packet(initial_anchor_tok, initial_pos0, cfg, cfg.req_seed, slot_id);
      k_glimmer_init_single_launch<<<1u, 32u, 0, s>>>(
          init_p,
          state->d_anchor_tok, state->d_pos0, state->d_prev_pos0,
          state->d_draft_len, state->d_out_count, state->d_n_accepted,
          state->d_total_accepted, state->d_round_n_emitted, state->d_stop_flag,
          state->d_bypass_flag, state->d_max_new_tokens, state->d_n_stop_ids,
          state->d_stop_ids, state->d_lenient_streak, state->d_temperatures,
          state->d_greedy_mask, state->d_top_k, state->d_top_p, state->d_min_p,
          state->d_rng_state, state->d_req_seeds, state->d_slot_ids, state->d_b62_branch, state->d_max_rounds, state->omni_tree64.view.d_root_p1);

      if (pen_lp_hooks.logprobs_enabled() && pen_lp_hooks.d_logprobs_count != nullptr) {
        if ((ce = cudaMemsetAsync(pen_lp_hooks.d_logprobs_count, 0, sizeof(int32_t), s)) != cudaSuccess) return ce;
      }

      while_loop.exec_g = active_exec;
      ce = while_loop.launch(cfg.max_rounds, s);
      while_loop.exec_g = nullptr;
      if (ce != cudaSuccess) return ce;
      if (!sync_to_host) return cudaSuccess;
      return readback_single_result(h_out_tokens, max_out_tokens, out_res, /*from_while_graph=*/true, s);
    }

    // Fallback (pre-12.4 CUDA only): eager loop
    return run_eager_multi_round(
        slot_id, initial_anchor_tok, initial_pos0, cfg, cfg.req_seed,
        h_out_tokens, max_out_tokens, out_res, s, ext_verify_logits);
  }

  // --------------------------------------------------------------------------
  // Public API 2: Multi-Round Conditional CUDA 13.0 WHILE + IF DevLoop (ALL 5 modes!)
  // Supports SPEC_GREEDY_CHAIN, SPEC_GREEDY_TREE16, SPEC_SAMPLED_REJECTION
  // (with T>0 SAM bypass + online calibration!), SPEC_SAMPLED_ZE, SPEC_HYPERDRIVE_MZE.
  // --------------------------------------------------------------------------
  cudaError_t run_devloop(
      int32_t                       slot_id,
      int32_t                       initial_anchor_tok,
      int32_t                       initial_pos0,
      const GlimmerSpecRoundConfig& user_cfg,
      uint64_t*                     io_rng_state      = nullptr,
      int32_t*                      h_out_tokens      = nullptr,
      int32_t                       max_out_tokens    = 0,
      GlimmerSpecDevLoopResult*     out_res           = nullptr,
      cudaStream_t                  user_stream       = 0,
      float*                        ext_verify_logits = nullptr,
      bool                          sync_to_host      = true) {
    if (state == nullptr || !state->initialized()) return cudaErrorInvalidValue;
    GlimmerSpecRoundConfig cfg = user_cfg;
    cfg.sanitize();
    if (max_out_tokens > 0 && max_out_tokens < cfg.max_new_tokens) {
      cfg.max_new_tokens = max_out_tokens;
    }
    if (cfg.max_new_tokens > state->max_gen) cfg.max_new_tokens = state->max_gen;

    const uint64_t seed_in = (io_rng_state != nullptr && *io_rng_state != 0ULL)
        ? *io_rng_state : cfg.req_seed;

    cudaStream_t s = nullptr;
    cudaError_t ce = resolve_capture_stream(user_stream, s);
    if (ce != cudaSuccess) return ce;

    if (GlimmerCondWhileSpecLoop::supported()) {
      if (sam_pool != nullptr) {
        sam_pool->sync_async_ingest_before_capture(s);
      }
      cudaGraphExec_t active_exec = nullptr;
      ce = ensure_cond_while_graph(slot_id, cfg, ext_verify_logits, s, &active_exec);
      if (ce != cudaSuccess) return ce;

      const GlimmerSingleLaunchInit init_p =
          make_single_init_packet(initial_anchor_tok, initial_pos0, cfg, seed_in, slot_id);
      k_glimmer_init_single_launch<<<1u, 32u, 0, s>>>(
          init_p,
          state->d_anchor_tok, state->d_pos0, state->d_prev_pos0,
          state->d_draft_len, state->d_out_count, state->d_n_accepted,
          state->d_total_accepted, state->d_round_n_emitted, state->d_stop_flag,
          state->d_bypass_flag, state->d_max_new_tokens, state->d_n_stop_ids,
          state->d_stop_ids, state->d_lenient_streak, state->d_temperatures,
          state->d_greedy_mask, state->d_top_k, state->d_top_p, state->d_min_p,
          state->d_rng_state, state->d_req_seeds, state->d_slot_ids, state->d_b62_branch, state->d_max_rounds, state->omni_tree64.view.d_root_p1);

      if (pen_lp_hooks.logprobs_enabled() && pen_lp_hooks.d_logprobs_count != nullptr) {
        if ((ce = cudaMemsetAsync(pen_lp_hooks.d_logprobs_count, 0, sizeof(int32_t), s)) != cudaSuccess) return ce;
      }

      while_loop.exec_g = active_exec;
      ce = while_loop.launch(cfg.max_rounds, s);
      while_loop.exec_g = nullptr;
      if (ce != cudaSuccess) return ce;
      if (!sync_to_host) return cudaSuccess;
      GlimmerSpecDevLoopResult local_res{};
      ce = readback_single_result(h_out_tokens, max_out_tokens, &local_res, /*from_while_graph=*/true, s);
      if (ce != cudaSuccess) return ce;
      if (io_rng_state != nullptr) *io_rng_state = local_res.rng_state_out;
      if (out_res != nullptr) *out_res = local_res;
      return cudaSuccess;
    }

    GlimmerSpecDevLoopResult local_res{};
    ce = run_eager_multi_round(
        slot_id, initial_anchor_tok, initial_pos0, cfg, seed_in,
        h_out_tokens, max_out_tokens, &local_res, s, ext_verify_logits);
    if (ce != cudaSuccess) return ce;
    if (io_rng_state != nullptr) *io_rng_state = local_res.rng_state_out;
    if (out_res != nullptr) *out_res = local_res;
    return cudaSuccess;
  }

  // --------------------------------------------------------------------------
  // Public API 3: Single-Round Eager / Graphed Step (glimmer_dflash_step / _sampled)
  // For streaming token-by-token host callbacks per speculative round!
  // --------------------------------------------------------------------------
  cudaError_t run_single_round(
      int32_t                       slot_id,
      int32_t                       anchor_tok,
      int32_t                       pos0,
      const GlimmerSpecRoundConfig& user_cfg,
      uint64_t*                     io_rng_state      = nullptr,
      int32_t*                      h_out_tokens      = nullptr,
      int32_t                       max_out_tokens    = 0,
      GlimmerSpecDevLoopResult*     out_res           = nullptr,
      cudaStream_t                  user_stream       = 0,
      bool                          use_graph         = true,
      float*                        ext_verify_logits = nullptr,
      bool                          sync_to_host      = true) {
    if (state == nullptr || !state->initialized()) return cudaErrorInvalidValue;
    GlimmerSpecRoundConfig cfg = user_cfg;
    cfg.max_rounds = 1;
    cfg.sanitize();
    if (max_out_tokens > 0 && max_out_tokens < cfg.max_new_tokens) {
      cfg.max_new_tokens = max_out_tokens;
    }
    if (cfg.max_new_tokens > state->max_gen) cfg.max_new_tokens = state->max_gen;

    if (use_graph && GlimmerCondWhileSpecLoop::supported()) {
      return run_devloop(
          slot_id, anchor_tok, pos0, cfg, io_rng_state,
          h_out_tokens, max_out_tokens, out_res, user_stream, ext_verify_logits, sync_to_host);
    }

    // Eager single-round path (e.g., GLIMMER_FLAG_NO_GRAPHS or debug/parity mode)
    const uint64_t seed_in = (io_rng_state != nullptr && *io_rng_state != 0ULL)
        ? *io_rng_state : cfg.req_seed;
    const GlimmerSingleLaunchInit init_p = make_single_init_packet(anchor_tok, pos0, cfg, seed_in, slot_id);
    k_glimmer_init_single_launch<<<1u, 32u, 0, user_stream>>>(
        init_p,
        state->d_anchor_tok, state->d_pos0, state->d_prev_pos0,
        state->d_draft_len, state->d_out_count, state->d_n_accepted,
        state->d_total_accepted, state->d_round_n_emitted, state->d_stop_flag,
        state->d_bypass_flag, state->d_max_new_tokens, state->d_n_stop_ids,
        state->d_stop_ids, state->d_lenient_streak, state->d_temperatures,
        state->d_greedy_mask, state->d_top_k, state->d_top_p, state->d_min_p,
        state->d_rng_state, state->d_req_seeds, state->d_slot_ids, state->d_b62_branch, state->d_max_rounds, state->omni_tree64.view.d_root_p1);

    if (pen_lp_hooks.logprobs_enabled() && pen_lp_hooks.d_logprobs_count != nullptr) {
      cudaError_t lce = cudaMemsetAsync(pen_lp_hooks.d_logprobs_count, 0, sizeof(int32_t), user_stream);
      if (lce != cudaSuccess) return lce;
    }

    bool sam_hit = false;
    const bool use_cascade    = is_cascade_eligible(cfg);
    const bool use_hyperflash = is_hyperflash_eligible(cfg);
    const bool use_gpu_sam    = (sam_pool != nullptr && cfg.enable_sam_bypass &&
                                 slot_id >= 0 && slot_id < sam_pool->num_slots);
    if (use_gpu_sam) {
      sam_pool->enqueue_propose(
          slot_id, state->d_draft_toks, state->d_draft_len, cfg.draft_k,
          state->d_bypass_flag, 0, state->d_sam_meta, cfg.sam_min_hit_bypass,
          user_stream, sam_shared_slot);
      if (use_hyperflash) {
        k_glimmer_hyperflash_sam64_extend_bypass<<<1u, 32u, 0, user_stream>>>(
            sam_pool->slot_state(slot_id), sam_shared_slot, state->d_sam_meta,
            state->d_bypass_flag, state->d_draft_toks, state->d_draft_len);
      }
    }
    if (d_grace_mailbox != nullptr) {
      const bool    is_t64   = is_spec_tree64_mode(cfg.mode);
      const int32_t poll_mk  = (use_hyperflash || use_cascade)
          ? (kSpecMaxVerifyNodes - 1)
          : (is_t64 ? std::max<int32_t>(1, std::min<int32_t>(cfg.tree64_m_budget - 1, kSpecMaxVerifyNodes - 1))
                    : cfg.draft_k);
      const int32_t poll_str = (use_hyperflash || use_cascade || is_t64) ? kSpecMaxVerifyNodes : cfg.draft_k;
      glimmer_grace::k_glimmer_poll_grace_mailbox<<<1u, 32u, 0, user_stream>>>(
          d_grace_mailbox, state->d_slot_ids, state->d_anchor_tok, state->d_pos0,
          1, poll_mk, poll_str, cfg.sam_min_hit_bypass, cfg.grace_min_match_len,
          state->d_draft_toks, state->d_draft_len, state->d_bypass_flag,
          use_gpu_sam ? &state->d_sam_meta[0].matched_len : nullptr,
          use_gpu_sam ? 1 : 0, 0, state->d_grace_poll_meta);
    }
    if (use_gpu_sam || d_grace_mailbox != nullptr) {
      cudaError_t ce = cudaMemcpyAsync(&state->h_meta->bypass_flag[0], state->d_bypass_flag,
                                       sizeof(int32_t), cudaMemcpyDeviceToHost, user_stream);
      if (ce != cudaSuccess) return ce;
      ce = cudaStreamSynchronize(user_stream);
      if (ce != cudaSuccess) return ce;
      sam_hit = (state->h_meta->bypass_flag[0] != 0);
    }

    if (use_hyperflash) {
      cudaError_t ce = run_one_eager_hyperflash_round(slot_id, cfg, sam_hit, ext_verify_logits, user_stream);
      if (ce != cudaSuccess) return ce;
    } else if (use_cascade) {
      cudaError_t ce = run_one_eager_cascade_round(slot_id, cfg, sam_hit, ext_verify_logits, user_stream);
      if (ce != cudaSuccess) return ce;
    } else {
      if (!sam_hit) {
        enqueue_single_dflash_body(cfg, user_stream, slot_id);
      }
      enqueue_single_post_draft(slot_id, cfg, ext_verify_logits, nullptr, user_stream);
    }

    if (!sync_to_host) return cudaGetLastError();
    GlimmerSpecDevLoopResult local_res{};
    cudaError_t ce = readback_single_result(h_out_tokens, max_out_tokens, &local_res, /*from_while_graph=*/false, user_stream);
    if (ce != cudaSuccess) return ce;
    if (io_rng_state != nullptr) *io_rng_state = local_res.rng_state_out;
    if (out_res != nullptr) *out_res = local_res;
    return cudaSuccess;
  }

  // --------------------------------------------------------------------------
  // Public API 4: Continuous-Batched Speculative Round (B = 1..32)
  // Powers `glimmer_dflash_batch_step` across all 5 speculative modes!
  // --------------------------------------------------------------------------
  cudaError_t run_batch_round(
      int32_t                       B_slots,
      const int32_t*                h_slot_ids,         // [B] or nullptr -> 0..B-1
      const int32_t*                h_anchor_toks,      // [B]
      const int32_t*                h_pos0,             // [B]
      const GlimmerSpecRoundConfig& user_cfg,
      const GlimmerSamplingParams*  h_sampling_or_null, // optional per-slot [B]
      int32_t*                      h_out_tokens_flat,  // [B, max_out_per_slot] (optional)
      int32_t                       max_out_per_slot,
      int32_t*                      h_out_n_tokens,     // [B] (optional)
      int32_t*                      h_out_accepted,     // [B] (optional)
      int32_t*                      h_out_new_pos0    = nullptr,  // [B] (optional)
      uint64_t*                     h_out_rng_states  = nullptr,  // [B] (optional)
      GlimmerSpecBatchResult*       out_batch_res     = nullptr,
      cudaStream_t                  stream            = 0,
      float*                        ext_verify_logits = nullptr) {
    if (state == nullptr || !state->initialized() || h_anchor_toks == nullptr || h_pos0 == nullptr) {
      return cudaErrorInvalidValue;
    }
    if (B_slots < 1 || B_slots > state->max_batch) return cudaErrorInvalidValue;

    constexpr bool kIsDefaultDFlash = std::is_same<DraftFn, GlimmerDefaultDFlashDraftFn>::value;
    GlimmerSpecRoundConfig cfg = user_cfg;
    cfg.sanitize();
    const bool    is_tree       = is_spec_tree_mode(cfg.mode);
    const bool    is_tree64     = is_spec_tree64_mode(cfg.mode);
    const bool    is_sampled    = is_spec_sampled_mode(cfg.mode);
    const bool    need_probs    = is_tree || (cfg.mode == SPEC_SAMPLED_REJECTION);
    const bool    use_calib     = is_sampled && cfg.enable_online_calib;
    const bool    use_bilinear  = kIsDefaultDFlash && is_tree && !is_tree64 && cfg.enable_bilinear_tree;
    const bool    use_omnitrie64 = kIsDefaultDFlash && is_tree64;
    const bool    use_post_cal  = (!kIsDefaultDFlash) && use_calib;
    const bool    need_logits   = is_sampled || !cfg.target_writes_argmax;
    const int32_t n_verify      = is_tree64 ? cfg.tree64_m_budget : (is_tree ? kSpecTreeNodes : (cfg.draft_k + 1));
    const int32_t emit_stride   = is_tree64 ? kSpecTree64Nodes : kSpecBlockStride;
    const int32_t max_new_slot  = (max_out_per_slot > 0 && max_out_per_slot < state->max_gen)
        ? max_out_per_slot : (is_tree64 ? n_verify : (cfg.draft_k + 1));
    float* logits_ptr = (ext_verify_logits != nullptr) ? ext_verify_logits : state->d_verify_logits;

    // 1. Stage per-slot inputs into pinned host buffer & upload asynchronously
    auto* hm = state->h_meta;
    for (int32_t b = 0; b < B_slots; ++b) {
      hm->slot_ids[b]    = (h_slot_ids != nullptr) ? h_slot_ids[b] : b;
      hm->anchor_toks[b] = h_anchor_toks[b];
      hm->pos0[b]        = h_pos0[b];

      if (h_sampling_or_null != nullptr) {
        const auto& sp = h_sampling_or_null[b];
        const bool is_greedy_tree = (cfg.mode == SPEC_GREEDY_TREE16 || cfg.mode == SPEC_GREEDY_TREE64);
        const float t  = (sp.temperature > 1.0e-5f)
            ? sp.temperature : (is_greedy_tree ? cfg.tree_logit_temp : (is_tree ? 1.0f : 0.0f));
        hm->temperatures[b] = t;
        hm->greedy_mask[b]  = (cfg.mode == SPEC_GREEDY_CHAIN && sp.temperature <= kSpecGreedyTempEps) ? 1 : 0;
        hm->top_k[b]        = sp.top_k;
        hm->top_p[b]        = (sp.top_p > 0.0f && sp.top_p <= 1.0f) ? sp.top_p : 1.0f;
        hm->min_p[b]        = (sp.min_p > 0.0f && sp.min_p < 1.0f) ? sp.min_p : 0.0f;
        hm->rng_state[b]    = (sp.seed != 0ULL) ? sp.seed : (cfg.req_seed + static_cast<uint64_t>(b));
        hm->req_seeds[b]    = hm->rng_state[b];
      } else {
        const float t = (cfg.mode == SPEC_GREEDY_CHAIN)
            ? 0.0f
            : ((cfg.mode == SPEC_GREEDY_TREE16 || cfg.mode == SPEC_GREEDY_TREE64)
                   ? cfg.tree_logit_temp
                   : ((cfg.temperature > 1.0e-5f) ? cfg.temperature : 1.0f));
        hm->temperatures[b] = t;
        hm->greedy_mask[b]  = (cfg.mode == SPEC_GREEDY_CHAIN) ? 1 : 0;
        hm->top_k[b]        = cfg.top_k;
        hm->top_p[b]        = cfg.top_p;
        hm->min_p[b]        = cfg.min_p;
        hm->rng_state[b]    = cfg.req_seed + static_cast<uint64_t>(b);
        hm->req_seeds[b]    = cfg.req_seed + static_cast<uint64_t>(b);
      }
    }
    for (int32_t i = 0; i < kSpecMaxStopIds; ++i) hm->stop_ids[i] = cfg.stop_ids[i];

    const size_t b_i32 = static_cast<size_t>(B_slots) * sizeof(int32_t);
    const size_t b_f32 = static_cast<size_t>(B_slots) * sizeof(float);
    const size_t b_u64 = static_cast<size_t>(B_slots) * sizeof(uint64_t);
    cudaError_t ce = cudaSuccess;
    if ((ce = cudaMemcpyAsync(state->d_slot_ids,     hm->slot_ids,     b_i32, cudaMemcpyHostToDevice, stream)) != cudaSuccess) return ce;
    if ((ce = cudaMemcpyAsync(state->d_anchor_tok,   hm->anchor_toks,  b_i32, cudaMemcpyHostToDevice, stream)) != cudaSuccess) return ce;
    if ((ce = cudaMemcpyAsync(state->d_pos0,         hm->pos0,         b_i32, cudaMemcpyHostToDevice, stream)) != cudaSuccess) return ce;
    if ((ce = cudaMemcpyAsync(state->d_temperatures, hm->temperatures, b_f32, cudaMemcpyHostToDevice, stream)) != cudaSuccess) return ce;
    if ((ce = cudaMemcpyAsync(state->d_greedy_mask,  hm->greedy_mask,  b_i32, cudaMemcpyHostToDevice, stream)) != cudaSuccess) return ce;
    if ((ce = cudaMemcpyAsync(state->d_top_k,        hm->top_k,        b_i32, cudaMemcpyHostToDevice, stream)) != cudaSuccess) return ce;
    if ((ce = cudaMemcpyAsync(state->d_top_p,        hm->top_p,        b_f32, cudaMemcpyHostToDevice, stream)) != cudaSuccess) return ce;
    if ((ce = cudaMemcpyAsync(state->d_min_p,        hm->min_p,        b_f32, cudaMemcpyHostToDevice, stream)) != cudaSuccess) return ce;
    if ((ce = cudaMemcpyAsync(state->d_rng_state,    hm->rng_state,    b_u64, cudaMemcpyHostToDevice, stream)) != cudaSuccess) return ce;
    if ((ce = cudaMemcpyAsync(state->d_req_seeds,    hm->req_seeds,    b_u64, cudaMemcpyHostToDevice, stream)) != cudaSuccess) return ce;
    if ((ce = cudaMemcpyAsync(state->d_stop_ids,     hm->stop_ids,     kSpecMaxStopIds * sizeof(int32_t), cudaMemcpyHostToDevice, stream)) != cudaSuccess) return ce;

    k_glimmer_reset_batch_round_flags<<<static_cast<uint32_t>(B_slots), 32u, 0, stream>>>(
        B_slots, cfg.draft_k, max_new_slot,
        state->d_pos0, state->d_prev_pos0, state->d_draft_len,
        state->d_out_count, state->d_n_accepted, state->d_total_accepted,
        state->d_round_n_emitted, state->d_stop_flag, state->d_bypass_flag,
        state->d_max_new_tokens);

    // 2. Batched GPU SAM/N-Gram propose + optional Wave 4-N5 Grace Coherent C2C Mailbox Poll
    const bool use_sam   = (sam_pool != nullptr && cfg.enable_sam_bypass && sam_pool->d_slot_tbl != nullptr);
    const bool use_grace = (d_grace_mailbox != nullptr);
    if (use_sam) {
      k_glimmer_ngram_sam_propose_batch<<<static_cast<uint32_t>(B_slots), 32u, 0, stream>>>(
          sam_pool->d_slot_tbl, state->d_slot_ids, B_slots,
          state->d_sam_draft_toks, state->d_sam_draft_len, cfg.draft_k,
          state->d_bypass_flag, state->d_sam_meta, sam_shared_slot);
    }
    if (use_grace) {
      if (use_sam) {
        k_glimmer_extract_sam_matched_len<<<1u, 32u, 0, stream>>>(
            state->d_sam_meta, state->d_sam_matched_len, B_slots);
      }
      glimmer_grace::k_glimmer_poll_grace_mailbox<<<static_cast<uint32_t>(B_slots), 32u, 0, stream>>>(
          d_grace_mailbox, state->d_slot_ids, state->d_anchor_tok, state->d_pos0,
          B_slots, cfg.draft_k, cfg.draft_k, cfg.sam_min_hit_bypass, cfg.grace_min_match_len,
          state->d_sam_draft_toks, state->d_sam_draft_len, state->d_bypass_flag,
          use_sam ? state->d_sam_matched_len : nullptr,
          use_sam ? 1 : 0, 0, state->d_grace_poll_meta);
    }

    // 3. Batched uniform generation + DFlash-2 draft + SAM/Grace merge + calibration / tree build
    if (cfg.mode == SPEC_SAMPLED_REJECTION) {
      k_glimmer_gen_round_uniforms<<<static_cast<uint32_t>(B_slots), 32u, 0, stream>>>(
          state->d_rng_state, B_slots, cfg.draft_k,
          use_post_cal ? state->d_walk_uniforms : nullptr,
          state->d_draft_uniforms,
          state->d_verify_uniforms);
    }

    int32_t tmode = static_cast<int32_t>(glimmer_okc::TreeBuildMode::GREEDY_CONFIDENCE);
    float   decay = cfg.tree_depth_decay;
    if (cfg.mode == SPEC_SAMPLED_ZE) {
      tmode = static_cast<int32_t>(glimmer_okc::TreeBuildMode::ZERO_ENTROPY);
      decay = 1.0f;
    } else if (cfg.mode == SPEC_HYPERDRIVE_MZE) {
      tmode = static_cast<int32_t>(glimmer_okc::TreeBuildMode::MONOTONE_ZE);
      decay = 1.0f;
    }

    if (is_tree64 && use_sam && !use_grace) {
      k_glimmer_extract_sam_matched_len<<<1u, 32u, 0, stream>>>(
          state->d_sam_meta, state->d_sam_matched_len, B_slots);
    }

    GlimmerDraftRequest dreq{};
    dreq.batch_size      = B_slots;
    dreq.draft_k         = cfg.draft_k;
    dreq.mode            = cfg.mode;
    dreq.need_cand_probs = need_probs && !use_bilinear && !use_omnitrie64;
    dreq.p_min           = cfg.dflash_p_min;
    dreq.attn_splits     = cfg.dflash_attn_splits;
    dreq.is_neutr        = cfg.is_neutr;
    dreq.d_slot_ids      = state->d_slot_ids;
    dreq.d_anchor_toks   = state->d_anchor_tok;
    dreq.d_pos0          = state->d_pos0;
    dreq.d_temperatures  = (cfg.mode == SPEC_GREEDY_CHAIN) ? nullptr : state->d_temperatures;
    dreq.d_greedy_mask   = (cfg.mode == SPEC_GREEDY_CHAIN) ? nullptr : state->d_greedy_mask;
    dreq.d_uniforms      = (cfg.mode == SPEC_SAMPLED_REJECTION)
        ? (use_post_cal ? state->d_walk_uniforms : state->d_draft_uniforms)
        : nullptr;
    dreq.d_draft_out     = state->d_draft_toks;
    dreq.d_n_valid_out   = state->d_draft_len;
    dreq.d_cand_ids_out  = (dreq.need_cand_probs || use_omnitrie64) ? state->d_cand_ids : nullptr;
    dreq.d_cand_q_out    = (dreq.need_cand_probs || use_omnitrie64) ? state->d_cand_q   : nullptr;

    dreq.d_tau_depth          = use_calib ? state->calib.view.d_tau_depth : nullptr;
    dreq.viterbi_gamma        = (cfg.mode == SPEC_GREEDY_CHAIN || (is_tree && !is_tree64)) ? cfg.viterbi_gamma : 0.0f;
    dreq.build_bilinear_tree  = use_bilinear;
    dreq.tree_mode_int        = tmode;
    dreq.tree_branch_thresh   = cfg.tree_branch_thresh;
    dreq.tree_depth_decay     = decay;
    dreq.tree_logit_temp      = cfg.tree_logit_temp;
    dreq.ze_beta              = cfg.ze_beta;
    dreq.d_req_seeds          = state->d_req_seeds;
    dreq.req_seed_imm         = cfg.req_seed;
    dreq.tree_out             = state->tree.view;
    dreq.d_sam_toks           = use_sam ? state->d_sam_draft_toks : nullptr;
    dreq.d_sam_meta           = use_sam ? state->d_sam_meta : nullptr;
    dreq.sam_min_branch_match = 3;
    dreq.build_omnitrie64     = use_omnitrie64;
    dreq.tree64_cfg           = cfg.make_tree64_cfg();
    dreq.tree64_out           = state->omni_tree64.view;
    dreq.d_sam_len            = use_sam ? state->d_sam_draft_len : nullptr;
    dreq.d_sam_matched_len    = use_sam ? state->d_sam_matched_len : nullptr;
    const bool b51_slot0_ok   = (B_slots == 1) && ((h_slot_ids == nullptr) || (h_slot_ids[0] == 0));
    dreq.d_b62_branch         = nullptr;  // A3C1-P1-3: no cross-slot B6-2 bleed in batch round!
    dreq.b51_head             = (b51_slot0_ok && cfg.enable_b51_online_head) ? state->b51_head_view : nullptr;
    dreq.b51_logit_scale      = cfg.b51_cfg.logit_scale;

    draft_fn(dreq, stream);

    if (use_sam || use_grace) {
      k_glimmer_merge_sam_batch<<<static_cast<uint32_t>(B_slots), 32u, 0, stream>>>(
          B_slots, cfg.draft_k, state->d_bypass_flag,
          state->d_sam_draft_toks, state->d_sam_draft_len,
          state->d_draft_toks, state->d_draft_len);
    }

    if (use_post_cal) {
      k_glimmer_apply_calib_and_sample<<<dim3(static_cast<uint32_t>(B_slots), static_cast<uint32_t>(cfg.draft_k)), 32u, 0, stream>>>(
          state->d_cand_ids, state->d_cand_q, state->calib.view.d_tau_depth,
          (cfg.mode == SPEC_SAMPLED_REJECTION) ? state->d_draft_uniforms : nullptr,
          state->d_bypass_flag,
          cfg.draft_k, kSpecMaxCands,
          (cfg.mode == SPEC_SAMPLED_REJECTION) ? state->d_draft_toks : nullptr,
          state->d_cand_q_cal);
    }

    if (is_tree64) {
      if (!use_omnitrie64) {
        glimmer_tree64::k_build_omnitrie64_from_trellis<<<static_cast<uint32_t>(B_slots), 256u, 0, stream>>>(
            nullptr, state->d_cand_ids, state->d_cand_q, state->d_anchor_tok,
            B_slots, cfg.draft_k, kSpecMaxCands, kSpecMaxCands, cfg.vocab_size,
            cfg.make_tree64_cfg(), state->omni_tree64.view, state->d_draft_toks,
            use_sam ? state->d_sam_draft_toks : nullptr,
            use_sam ? state->d_sam_draft_len : nullptr,
            use_sam ? state->d_sam_matched_len : nullptr,
            nullptr);
      }
      if (use_sam || use_grace) {
        glimmer_tree64::k_glimmer_chain_to_tree64<<<static_cast<uint32_t>(B_slots), 64u, 0, stream>>>(
            B_slots, cfg.draft_k, cfg.draft_k, cfg.vocab_size,
            state->d_anchor_tok, state->d_draft_toks, state->d_draft_len,
            state->d_bypass_flag, /*only_when_bypass=*/1, n_verify, state->omni_tree64.view);
      }
    } else if (is_tree) {
      if (!use_bilinear) {
        const float* q_tree = use_post_cal ? state->d_cand_q_cal : state->d_cand_q;
        glimmer_okc::k_build_dflash_tree16<<<static_cast<uint32_t>(B_slots), 32u, 0, stream>>>(
            state->d_anchor_tok, 0,
            state->d_cand_ids, q_tree, nullptr,
            cfg.draft_k, kSpecMaxCands,
            tmode, cfg.tree_branch_thresh, decay, cfg.tree_max_kids,
            state->d_req_seeds, cfg.req_seed,
            state->d_pos0, 0, cfg.ze_beta, state->tree.view);
      }
      if (use_sam || use_grace) {
        k_glimmer_chain_to_tree16<<<static_cast<uint32_t>(B_slots), 32u, 0, stream>>>(
            B_slots, cfg.draft_k, cfg.vocab_size,
            state->d_anchor_tok, state->d_draft_toks, state->d_draft_len,
            state->d_bypass_flag, /*only_when_bypass=*/1, state->tree.view);
      }
      k_glimmer_widen_tree16_mask_u64<<<static_cast<uint32_t>(B_slots), 32u, 0, stream>>>(
          state->tree.view.d_tree_mask, state->d_tree16_mask_u64, B_slots);
    } else {
      k_glimmer_prep_verify_chain<<<static_cast<uint32_t>(B_slots), 32u, 0, stream>>>(
          B_slots, cfg.draft_k, cfg.vocab_size,
          state->d_anchor_tok, state->d_draft_toks, state->d_pos0,
          state->d_prev_pos0, state->d_verify_tokens);
    }

    // 4. Batched 52-layer target verification
    GlimmerVerifyRequest vreq{};
    vreq.batch_size      = B_slots;
    vreq.draft_k         = cfg.draft_k;
    vreq.n_verify_tokens = n_verify;
    vreq.tree_stride     = is_tree64 ? kSpecTree64Nodes : (is_tree ? kSpecTreeNodes : 0);
    vreq.mode            = cfg.mode;
    vreq.is_tree         = is_tree;
    vreq.need_logits     = need_logits;
    vreq.allow_graph     = cfg.allow_verify_graph;
    vreq.d_slot_ids      = state->d_slot_ids;
    vreq.d_verify_tokens = is_tree64 ? state->omni_tree64.view.d_tree_tokens
                                     : (is_tree ? state->tree.view.d_tree_tokens : state->d_verify_tokens);
    vreq.d_pos0          = state->d_pos0;
    vreq.d_draft_len     = state->d_draft_len;
    vreq.d_bypass_flag   = state->d_bypass_flag;
    vreq.d_tree_parent   = is_tree64 ? state->omni_tree64.view.d_tree_parent
                                     : (is_tree ? state->tree.view.d_tree_parent : nullptr);
    vreq.d_tree_depth    = is_tree64 ? state->omni_tree64.view.d_tree_depth
                                     : (is_tree ? state->tree.view.d_tree_depth  : nullptr);
    vreq.d_tree_mask     = is_tree64 ? state->omni_tree64.view.d_tree_mask
                                     : (is_tree ? state->d_tree16_mask_u64       : nullptr);
    vreq.d_cascade_mode  = nullptr;
    vreq.d_verify_logits = logits_ptr;
    vreq.d_verify_argmax = state->d_verify_argmax;

    target_verify_fn(vreq, stream);

    if (!is_sampled && !cfg.target_writes_argmax && logits_ptr != nullptr) {
      const int32_t total_rows = B_slots * n_verify;
      k_glimmer_argmax_logits<<<static_cast<uint32_t>(total_rows), 256u, 0, stream>>>(
          logits_ptr, total_rows, cfg.vocab_size, state->d_verify_argmax);
    }

    // 5. Batched verify + commit
    if (cfg.mode == SPEC_GREEDY_CHAIN) {
      // Safety guard: force hd_eps = 0.0f (d_verify_p_draft/d_verify_p_top1 unpopulated).
      const float hd_eps = 0.0f;
      k_glimmer_verify_greedy_chain<<<static_cast<uint32_t>(B_slots), 32u, 0, stream>>>(
          state->d_verify_argmax,
          state->d_draft_toks,
          state->d_draft_len,
          state->d_bypass_flag,
          cfg.draft_k,
          n_verify,
          state->d_out_tokens,
          state->max_gen,
          state->d_out_count,
          state->d_max_new_tokens,
          max_new_slot,
          state->d_stop_ids,
          nullptr,
          cfg.n_stop_ids,
          state->d_anchor_tok,
          state->d_pos0,
          state->d_prev_pos0,
          state->d_n_accepted,
          state->d_total_accepted,
          state->d_bonus_tok,
          state->d_round_emitted,
          state->d_round_n_emitted,
          state->d_stop_flag,
          nullptr,
          state->d_stats,
          nullptr,
          nullptr,
          hd_eps,
          cfg.hyperdrive.lenient_p_floor,
          cfg.hyperdrive.lenient_p_top1_ceil,
          cfg.hyperdrive.lenient_max_streak,
          state->d_lenient_streak);
    } else if (cfg.mode == SPEC_GREEDY_TREE64) {
      glimmer_tree64::k_glimmer_verify_greedy_tree64<<<static_cast<uint32_t>(B_slots), 64u, 0, stream>>>(
          state->omni_tree64.view, state->d_verify_argmax, n_verify);
      k_glimmer_commit_verified_round<<<static_cast<uint32_t>(B_slots), 32u, 0, stream>>>(
          state->omni_tree64.view.d_out_toks, state->omni_tree64.view.d_n_accepted,
          state->omni_tree64.view.d_bonus_tok,
          state->d_draft_len, state->d_bypass_flag, cfg.draft_k, kSpecTree64Nodes,
          static_cast<int32_t>(cfg.mode),
          state->d_out_tokens, state->max_gen, state->d_out_count,
          state->d_max_new_tokens, max_new_slot,
          state->d_stop_ids, nullptr, cfg.n_stop_ids,
          state->d_anchor_tok, state->d_pos0, state->d_prev_pos0,
          state->d_n_accepted, state->d_total_accepted, state->d_bonus_tok,
          state->d_round_emitted, state->d_round_n_emitted, state->d_stop_flag,
          nullptr, state->d_stats, emit_stride);
    } else if (cfg.mode == SPEC_GREEDY_TREE16) {
      glimmer_okc::k_verify_greedy_tree16<<<static_cast<uint32_t>(B_slots), 32u, 0, stream>>>(
          state->tree.view, state->d_verify_argmax);
      k_glimmer_commit_verified_round<<<static_cast<uint32_t>(B_slots), 32u, 0, stream>>>(
          state->tree.view.d_out_toks, state->tree.view.d_n_accepted, state->tree.view.d_bonus_tok,
          state->d_draft_len, state->d_bypass_flag, cfg.draft_k, kSpecTreeNodes,
          static_cast<int32_t>(cfg.mode),
          state->d_out_tokens, state->max_gen, state->d_out_count,
          state->d_max_new_tokens, max_new_slot,
          state->d_stop_ids, nullptr, cfg.n_stop_ids,
          state->d_anchor_tok, state->d_pos0, state->d_prev_pos0,
          state->d_n_accepted, state->d_total_accepted, state->d_bonus_tok,
          state->d_round_emitted, state->d_round_n_emitted, state->d_stop_flag,
          nullptr, state->d_stats);
    } else if (cfg.mode == SPEC_SAMPLED_REJECTION) {
      const float* q_ptr = use_post_cal ? state->d_cand_q_cal : state->d_cand_q;
      glimmer_okc::GlimmerProposalCalibView inline_calib{};
      if (use_calib && B_slots == 1) inline_calib = state->calib.view;

      enqueue_verify_sampled_chain_fast(
          logits_ptr,
          state->d_draft_toks,
          state->d_draft_len,
          state->d_bypass_flag,
          state->d_cand_ids,
          q_ptr,
          B_slots,
          cfg.draft_k,
          kSpecMaxCands,
          cfg.vocab_size,
          (h_sampling_or_null != nullptr) ? state->d_temperatures : nullptr, cfg.temperature,
          (h_sampling_or_null != nullptr) ? state->d_top_k        : nullptr, cfg.top_k,
          (h_sampling_or_null != nullptr) ? state->d_top_p        : nullptr, cfg.top_p,
          (h_sampling_or_null != nullptr) ? state->d_min_p        : nullptr, cfg.min_p,
          state->d_verify_uniforms,
          cfg.use_block_verify ? 1 : 0,
          state->d_verified_toks,
          state->d_verified_n_acc,
          state->d_verified_bonus,
          inline_calib,
          (use_calib && B_slots > 1) ? state->d_calib_exp   : nullptr,
          (use_calib && B_slots > 1) ? state->d_calib_obs   : nullptr,
          (use_calib && B_slots > 1) ? state->d_calib_grad  : nullptr,
          (use_calib && B_slots > 1) ? state->d_calib_valid : nullptr,
          &state->fast_verify_scratch,
          stream);

      if (use_calib && B_slots > 1) {
        glimmer_okc::k_update_proposal_calib<<<static_cast<uint32_t>(cfg.draft_k), 32u, 0, stream>>>(
            state->calib.view,
            state->d_calib_exp, state->d_calib_obs, state->d_calib_grad, state->d_calib_valid,
            B_slots, cfg.draft_k);
      }

      k_glimmer_commit_verified_round<<<static_cast<uint32_t>(B_slots), 32u, 0, stream>>>(
          state->d_verified_toks, state->d_verified_n_acc, state->d_verified_bonus,
          state->d_draft_len, state->d_bypass_flag, cfg.draft_k, cfg.draft_k + 1,
          static_cast<int32_t>(cfg.mode),
          state->d_out_tokens, state->max_gen, state->d_out_count,
          state->d_max_new_tokens, max_new_slot,
          state->d_stop_ids, nullptr, cfg.n_stop_ids,
          state->d_anchor_tok, state->d_pos0, state->d_prev_pos0,
          state->d_n_accepted, state->d_total_accepted, state->d_bonus_tok,
          state->d_round_emitted, state->d_round_n_emitted, state->d_stop_flag,
          nullptr, state->d_stats);
    } else {
      // SPEC_SAMPLED_ZE or SPEC_HYPERDRIVE_MZE -> Wave 4: 48-CTA/16-CTA fast verifiers + exact min_p!
      enqueue_verify_ze_or_mze(
          cfg.mode,
          state->tree.view,
          logits_ptr,
          B_slots,
          kSpecTreeNodes,
          kSpecTreeNodes,
          cfg.vocab_size,
          (h_sampling_or_null != nullptr) ? state->d_temperatures : nullptr, cfg.temperature,
          (h_sampling_or_null != nullptr) ? state->d_top_k        : nullptr, cfg.top_k,
          (h_sampling_or_null != nullptr) ? state->d_top_p        : nullptr, cfg.top_p,
          state->d_req_seeds, cfg.req_seed,
          state->d_pos0, 0,
          stream,
          (h_sampling_or_null != nullptr) ? state->d_min_p        : nullptr, cfg.min_p,
          &state->fast_verify_scratch);

      if (use_calib) {
        k_glimmer_update_tree_calib<<<1u, 32u, 0, stream>>>(
            state->calib.view, state->tree.view.d_n_accepted, state->d_bypass_flag, B_slots, cfg.draft_k);
      }

      k_glimmer_commit_verified_round<<<static_cast<uint32_t>(B_slots), 32u, 0, stream>>>(
          state->tree.view.d_out_toks, state->tree.view.d_n_accepted, state->tree.view.d_bonus_tok,
          state->d_draft_len, state->d_bypass_flag, cfg.draft_k, kSpecTreeNodes,
          static_cast<int32_t>(cfg.mode),
          state->d_out_tokens, state->max_gen, state->d_out_count,
          state->d_max_new_tokens, max_new_slot,
          state->d_stop_ids, nullptr, cfg.n_stop_ids,
          state->d_anchor_tok, state->d_pos0, state->d_prev_pos0,
          state->d_n_accepted, state->d_total_accepted, state->d_bonus_tok,
          state->d_round_emitted, state->d_round_n_emitted, state->d_stop_flag,
          nullptr, state->d_stats);
    }

    if (d_grace_cancel_mask != nullptr) {
      glimmer_grace::k_glimmer_poll_cancel_batch<<<1u, 32u, 0, stream>>>(
          d_grace_cancel_mask, state->d_slot_ids, B_slots, state->d_stop_flag);
    }

    // 6. Batched KV commit/compaction & DFlash-2 context injection
    GlimmerCommitContext cctx{};
    cctx.batch_size              = B_slots;
    cctx.draft_k                 = cfg.draft_k;
    cctx.n_verify_tokens         = n_verify;
    cctx.tree_stride             = is_tree64 ? kSpecTree64Nodes : (is_tree ? kSpecTreeNodes : 0);
    cctx.emit_stride             = emit_stride;
    cctx.mode                    = cfg.mode;
    cctx.is_tree                 = is_tree;
    cctx.d_slot_ids              = state->d_slot_ids;
    cctx.d_prev_pos0             = state->d_prev_pos0;
    cctx.d_new_pos0              = state->d_pos0;
    cctx.d_n_accepted            = state->d_n_accepted;
    cctx.d_n_committed           = state->d_round_n_emitted;
    cctx.d_round_emitted         = state->d_round_emitted;
    cctx.d_accepted_tree_indices = is_tree64 ? state->omni_tree64.view.d_accepted_tree_indices
                                             : (is_tree ? state->tree.view.d_accepted_tree_indices : nullptr);
    cctx.d_stop_flag             = state->d_stop_flag;

    inject_ctx_fn(cctx, stream);

    // 7. Batched GPU SAM/N-Gram ingest (single kernel launch for all B slots!)
    if (sam_pool != nullptr && sam_pool->d_slot_tbl != nullptr) {
      k_glimmer_ngram_sam_ingest_batch_dev_count<<<static_cast<uint32_t>(B_slots), 32u, 0, stream>>>(
          sam_pool->d_slot_tbl, state->d_slot_ids, B_slots,
          state->d_round_emitted, state->d_round_n_emitted, emit_stride, emit_stride);
    }

    // 8. Batched pinned readback
    const size_t b_em_bytes = static_cast<size_t>(B_slots) * emit_stride * sizeof(int32_t);
    if ((ce = cudaMemcpyAsync(hm->round_n_emitted, state->d_round_n_emitted, b_i32,      cudaMemcpyDeviceToHost, stream)) != cudaSuccess) return ce;
    if ((ce = cudaMemcpyAsync(hm->n_accepted,      state->d_n_accepted,      b_i32,      cudaMemcpyDeviceToHost, stream)) != cudaSuccess) return ce;
    if ((ce = cudaMemcpyAsync(hm->out_pos0,        state->d_pos0,            b_i32,      cudaMemcpyDeviceToHost, stream)) != cudaSuccess) return ce;
    if ((ce = cudaMemcpyAsync(hm->out_rng_state,   state->d_rng_state,       b_u64,      cudaMemcpyDeviceToHost, stream)) != cudaSuccess) return ce;
    if ((ce = cudaMemcpyAsync(hm->round_emitted,   state->d_round_emitted,   b_em_bytes, cudaMemcpyDeviceToHost, stream)) != cudaSuccess) return ce;
    if ((ce = cudaStreamSynchronize(stream)) != cudaSuccess) return ce;

    int32_t tot_emit = 0;
    int32_t tot_acc  = 0;
    for (int32_t b = 0; b < B_slots; ++b) {
      const int32_t ne = hm->round_n_emitted[b];
      const int32_t na = hm->n_accepted[b];
      tot_emit += ne;
      tot_acc  += na;
      if (h_out_n_tokens   != nullptr) h_out_n_tokens[b]   = ne;
      if (h_out_accepted   != nullptr) h_out_accepted[b]   = na;
      if (h_out_new_pos0   != nullptr) h_out_new_pos0[b]   = hm->out_pos0[b];
      if (h_out_rng_states != nullptr) h_out_rng_states[b] = hm->out_rng_state[b];
      if (h_out_tokens_flat != nullptr && max_out_per_slot > 0 && ne > 0) {
        const int32_t copy_n = (ne < max_out_per_slot) ? ne : max_out_per_slot;
        std::memcpy(
            h_out_tokens_flat + static_cast<size_t>(b) * max_out_per_slot,
            hm->round_emitted + static_cast<size_t>(b) * emit_stride,
            static_cast<size_t>(copy_n) * sizeof(int32_t));
      }
    }
    if (out_batch_res != nullptr) {
      out_batch_res->total_emitted  = tot_emit;
      out_batch_res->total_accepted = tot_acc;
    }
    return cudaSuccess;
  }

 private:
  // Wave 5 Eager single CascadeDF2 round (for GLIMMER_FLAG_NO_GRAPHS / debug / fallback)
  cudaError_t run_one_eager_cascade_round(
      int32_t                       slot_id,
      const GlimmerSpecRoundConfig& cfg,
      bool                          sam_hit,
      float*                        ext_verify_logits,
      cudaStream_t                  s) {
    if (!sam_hit) {
      enqueue_cascade_hop1_dflash(slot_id, cfg, s);
    }
    const bool has_w64 = (d_grace_mailbox != nullptr);
    const bool has_sam = (sam_pool != nullptr && cfg.enable_sam_bypass &&
                          slot_id >= 0 && slot_id < sam_pool->num_slots);
    k_glimmer_cascade_dispatch_and_bypass<<<1u, 32u, 0, s>>>(
        state->d_bypass_flag, state->d_anchor_tok, state->d_draft_toks,
        state->d_draft_len, cfg.vocab_size,
        state->d_cascade_mode, state->d_cascade_target_m,
        state->d_cascade_do_hop2, state->d_cascade_do_ver32,
        state->cascade_tree.view, state->d_cascade_step_counts,
        0, 0, 0, 0, 0,
        has_w64 ? state->d_grace_poll_meta : nullptr,
        has_sam ? state->d_sam_meta : nullptr,
        has_w64 ? 1 : 0);

    cudaError_t ce = cudaMemcpyAsync(&state->h_meta->cascade_mode[0], state->d_cascade_mode,
                                     sizeof(int32_t), cudaMemcpyDeviceToHost, s);
    if (ce != cudaSuccess) return ce;
    ce = cudaMemcpyAsync(&state->h_meta->cascade_mode[1], state->d_cascade_target_m,
                         sizeof(int32_t), cudaMemcpyDeviceToHost, s);
    if (ce != cudaSuccess) return ce;
    ce = cudaStreamSynchronize(s);
    if (ce != cudaSuccess) return ce;

    const bool rec_tel = cascade_telemetry_enabled() &&
                         (state->d_cascade_ts != nullptr) &&
                         (state->d_cascade_lat != nullptr);
    const CascadeRuntimePolicy cas_pol = resolve_cascade_runtime_policy();
    const int32_t cmode    = state->h_meta->cascade_mode[0];
    const int32_t target_m = state->h_meta->cascade_mode[1];
    if (sam_hit && target_m == kSpecTree64Nodes) {
      glimmer_tree64::k_glimmer_chain_to_tree64<<<1u, 64u, 0, s>>>(
          1, kSpecMaxVerifyNodes - 1, kSpecMaxVerifyNodes, cfg.vocab_size,
          state->d_anchor_tok, state->d_draft_toks, state->d_draft_len,
          state->d_bypass_flag, /*only_when_bypass=*/0, kSpecTree64Nodes,
          state->omni_tree64.view);
      enqueue_cascade_verify64_and_commit(slot_id, cfg, ext_verify_logits, nullptr, s);
      return cudaGetLastError();
    }
    if (cmode == static_cast<int32_t>(glimmer_cascade::CascadeMode::M16_TREE16)) {
      if (rec_tel) glimmer_cascade::launch_cascade_record_ts(state->d_cascade_ts, 2, s);
      enqueue_single_post_draft(slot_id, cfg, ext_verify_logits, nullptr, s, /*count_m16_step=*/false);
      if (rec_tel) {
        k_glimmer_cascade_telemetry_update_guarded<<<1u, 32u, 0, s>>>(
            state->d_cascade_lat, state->d_cascade_ts, state->d_bypass_flag,
            state->d_cascade_obs_counts, /*is_ver32=*/0, cas_pol.min_m32_ratio);
      }
      return cudaGetLastError();
    }
    if (!sam_hit) {
      if (cmode == static_cast<int32_t>(glimmer_cascade::CascadeMode::M32_CASCADE_DF2)) {
        enqueue_cascade_hop2_dflash(cfg, s);
      }
      enqueue_cascade_build_tree32(slot_id, cfg, s);
    }
    if (rec_tel) glimmer_cascade::launch_cascade_record_ts(state->d_cascade_ts, 2, s);
    enqueue_cascade_verify_and_commit(slot_id, kSpecCascadeNodes, cfg, ext_verify_logits, nullptr, s);
    if (rec_tel) {
      k_glimmer_cascade_telemetry_update_guarded<<<1u, 32u, 0, s>>>(
          state->d_cascade_lat, state->d_cascade_ts, state->d_bypass_flag,
          state->d_cascade_obs_counts, /*is_ver32=*/1, cas_pol.min_m32_ratio);
    }
    return cudaGetLastError();
  }

  // Reflexive Multi-Hop Hyper-Flash Eager Single Round (for GLIMMER_FLAG_NO_GRAPHS / fallback)
  cudaError_t run_one_eager_hyperflash_round(
      int32_t                       slot_id,
      const GlimmerSpecRoundConfig& cfg,
      bool                          sam_hit,
      float*                        ext_verify_logits,
      cudaStream_t                  s) {
    cudaError_t ce = cudaSuccess;
    if (!sam_hit) {
      enqueue_hyperflash_hop1_dflash(slot_id, cfg, s);
      ce = cudaMemcpyAsync(&state->h_meta->hyperflash_continue[0], state->d_hf_continue,
                           sizeof(int32_t), cudaMemcpyDeviceToHost, s);
      if (ce != cudaSuccess) return ce;
      if ((ce = cudaStreamSynchronize(s)) != cudaSuccess) return ce;
      if (state->h_meta->hyperflash_continue[0] != 0) {
        enqueue_hyperflash_hop_n_dflash(2, cfg, 0, s);
        ce = cudaMemcpyAsync(&state->h_meta->hyperflash_continue[0], state->d_hf_continue,
                             sizeof(int32_t), cudaMemcpyDeviceToHost, s);
        if (ce != cudaSuccess) return ce;
        if ((ce = cudaStreamSynchronize(s)) != cudaSuccess) return ce;
        if (state->h_meta->hyperflash_continue[0] != 0 && cfg.hyperflash_max_hops >= 3) {
          enqueue_hyperflash_hop_n_dflash(3, cfg, 0, s);
          ce = cudaMemcpyAsync(&state->h_meta->hyperflash_continue[0], state->d_hf_continue,
                               sizeof(int32_t), cudaMemcpyDeviceToHost, s);
          if (ce != cudaSuccess) return ce;
          if ((ce = cudaStreamSynchronize(s)) != cudaSuccess) return ce;
          if (state->h_meta->hyperflash_continue[0] != 0 && cfg.hyperflash_max_hops >= 4) {
            enqueue_hyperflash_hop_n_dflash(4, cfg, 0, s);
          }
        }
      }
    }

    k_glimmer_hyperflash_dispatch_final<<<1u, 32u, 0, s>>>(
        state->d_bypass_flag, state->d_anchor_tok, state->d_draft_toks,
        state->d_draft_len, cfg.vocab_size,
        state->d_hf_mode, state->d_hf_target_m,
        state->hf_tree.view, state->d_hf_step_counts, state->d_cascade_step_counts,
        0, 0, 0, 0, 0);

    ce = cudaMemcpyAsync(&state->h_meta->hyperflash_mode[0], state->d_hf_mode,
                         sizeof(int32_t), cudaMemcpyDeviceToHost, s);
    if (ce != cudaSuccess) return ce;
    if ((ce = cudaStreamSynchronize(s)) != cudaSuccess) return ce;

    const int32_t hf_mode  = state->h_meta->hyperflash_mode[0];
    const int32_t target_m = glimmer_hyperflash::mode_target_m(hf_mode);
    if (target_m <= glimmer_hyperflash::kTree16Nodes) {
      if (state->d_hf_ts != nullptr) {
        glimmer_hyperflash::launch_hyperflash_record_ts(state->d_hf_ts, 2, s);
      }
      enqueue_single_post_draft(slot_id, cfg, ext_verify_logits, nullptr, s, /*count_m16_step=*/false);
      if (state->d_hf_ts != nullptr && state->d_hf_lat != nullptr) {
        const uint32_t hf_mode_tag = (cfg.mode == SPEC_SAMPLED_ZE) ? 1u : 0u;
        glimmer_hyperflash::launch_hyperflash_telemetry_update_from_ts(
            state->d_hf_lat, state->d_hf_ts, state->d_bypass_flag,
            glimmer_hyperflash::kTree16Nodes, hf_mode_tag, s);
      }
      return cudaGetLastError();
    }
    if (!sam_hit) {
      enqueue_hyperflash_build_tree64(slot_id, cfg, s);
    }
    enqueue_hyperflash_verify_and_commit(slot_id, target_m, cfg, ext_verify_logits, nullptr, s);
    return cudaGetLastError();
  }

  // Eager multi-round fallback for environments without Conditional CUDA Graphs (< 12.4)
  cudaError_t run_eager_multi_round(
      int32_t                       slot_id,
      int32_t                       initial_anchor_tok,
      int32_t                       initial_pos0,
      const GlimmerSpecRoundConfig& cfg,
      uint64_t                      seed_in,
      int32_t*                      h_out_tokens,
      int32_t                       max_out_tokens,
      GlimmerSpecDevLoopResult*     out_res,
      cudaStream_t                  s,
      float*                        ext_verify_logits) {
    const GlimmerSingleLaunchInit init_p = make_single_init_packet(initial_anchor_tok, initial_pos0, cfg, seed_in, slot_id);
    k_glimmer_init_single_launch<<<1u, 32u, 0, s>>>(
        init_p,
        state->d_anchor_tok, state->d_pos0, state->d_prev_pos0,
        state->d_draft_len, state->d_out_count, state->d_n_accepted,
        state->d_total_accepted, state->d_round_n_emitted, state->d_stop_flag,
        state->d_bypass_flag, state->d_max_new_tokens, state->d_n_stop_ids,
        state->d_stop_ids, state->d_lenient_streak, state->d_temperatures,
        state->d_greedy_mask, state->d_top_k, state->d_top_p, state->d_min_p,
        state->d_rng_state, state->d_req_seeds, state->d_slot_ids, state->d_b62_branch, state->d_max_rounds, state->omni_tree64.view.d_root_p1);

    if (pen_lp_hooks.logprobs_enabled() && pen_lp_hooks.d_logprobs_count != nullptr) {
      cudaError_t lce = cudaMemsetAsync(pen_lp_hooks.d_logprobs_count, 0, sizeof(int32_t), s);
      if (lce != cudaSuccess) return lce;
    }

    int32_t rounds_done   = 0;
    int32_t bypass_rounds = 0;
    int32_t dflash_rounds = 0;

    const bool use_cascade    = is_cascade_eligible(cfg);
    const bool use_hyperflash = is_hyperflash_eligible(cfg);
    const bool use_gpu_sam    = (sam_pool != nullptr && cfg.enable_sam_bypass &&
                                 slot_id >= 0 && slot_id < sam_pool->num_slots);
    for (int32_t r = 0; r < cfg.max_rounds; ++r) {
      bool sam_hit = false;
      if (use_gpu_sam) {
        sam_pool->enqueue_propose(
            slot_id, state->d_draft_toks, state->d_draft_len, cfg.draft_k,
            state->d_bypass_flag, 0, state->d_sam_meta, cfg.sam_min_hit_bypass, s, sam_shared_slot);
        if (use_hyperflash) {
          k_glimmer_hyperflash_sam64_extend_bypass<<<1u, 32u, 0, s>>>(
              sam_pool->slot_state(slot_id), sam_shared_slot, state->d_sam_meta,
              state->d_bypass_flag, state->d_draft_toks, state->d_draft_len);
        }
      }
      if (d_grace_mailbox != nullptr) {
        const bool    is_t64   = is_spec_tree64_mode(cfg.mode);
        const int32_t poll_mk  = (use_hyperflash || use_cascade)
            ? (kSpecMaxVerifyNodes - 1)
            : (is_t64 ? std::max<int32_t>(1, std::min<int32_t>(cfg.tree64_m_budget - 1, kSpecMaxVerifyNodes - 1))
                      : cfg.draft_k);
        const int32_t poll_str = (use_hyperflash || use_cascade || is_t64) ? kSpecMaxVerifyNodes : cfg.draft_k;
        glimmer_grace::k_glimmer_poll_grace_mailbox<<<1u, 32u, 0, s>>>(
            d_grace_mailbox, state->d_slot_ids, state->d_anchor_tok, state->d_pos0,
            1, poll_mk, poll_str, cfg.sam_min_hit_bypass, cfg.grace_min_match_len,
            state->d_draft_toks, state->d_draft_len, state->d_bypass_flag,
            use_gpu_sam ? &state->d_sam_meta[0].matched_len : nullptr,
            use_gpu_sam ? 1 : 0, 0, state->d_grace_poll_meta);
      }
      if (use_gpu_sam || d_grace_mailbox != nullptr) {
        cudaError_t ce = cudaMemcpyAsync(&state->h_meta->bypass_flag[0], state->d_bypass_flag,
                                         sizeof(int32_t), cudaMemcpyDeviceToHost, s);
        if (ce != cudaSuccess) return ce;
        ce = cudaStreamSynchronize(s);
        if (ce != cudaSuccess) return ce;
        sam_hit = (state->h_meta->bypass_flag[0] != 0);
      }
      if (use_hyperflash) {
        cudaError_t ce = run_one_eager_hyperflash_round(slot_id, cfg, sam_hit, ext_verify_logits, s);
        if (ce != cudaSuccess) return ce;
        if (!sam_hit) ++dflash_rounds; else ++bypass_rounds;
      } else if (use_cascade) {
        cudaError_t ce = run_one_eager_cascade_round(slot_id, cfg, sam_hit, ext_verify_logits, s);
        if (ce != cudaSuccess) return ce;
        if (!sam_hit) ++dflash_rounds; else ++bypass_rounds;
      } else {
        if (!sam_hit) {
          enqueue_single_dflash_body(cfg, s, slot_id);
          ++dflash_rounds;
        } else {
          ++bypass_rounds;
        }
        enqueue_single_post_draft(slot_id, cfg, ext_verify_logits, nullptr, s);
      }
      ++rounds_done;

      if (d_grace_cancel_mask != nullptr) {
        glimmer_grace::k_glimmer_poll_cancel_batch<<<1u, 32u, 0, s>>>(
            d_grace_cancel_mask, state->d_slot_ids, 1, state->d_stop_flag);
      }
      cudaError_t ce = cudaMemcpyAsync(&state->h_meta->stop_flag[0], state->d_stop_flag,
                                       sizeof(int32_t), cudaMemcpyDeviceToHost, s);
      if (ce != cudaSuccess) return ce;
      ce = cudaStreamSynchronize(s);
      if (ce != cudaSuccess) return ce;
      if (state->h_meta->stop_flag[0] != 0) break;
    }

    GlimmerSpecDevLoopResult local_res{};
    cudaError_t ce = readback_single_result(h_out_tokens, max_out_tokens, &local_res, /*from_while_graph=*/false, s);
    if (ce != cudaSuccess) return ce;
    local_res.rounds_executed   = rounds_done;
    local_res.sam_bypass_rounds = bypass_rounds;
    local_res.dflash_rounds     = dflash_rounds;
    if (out_res != nullptr) *out_res = local_res;
    return cudaSuccess;
  }
};

// Deduction factory helpers for ergonomic runner construction in `strata_glimmer_flash.cu`
template <typename TargetVerifyFn, typename InjectCtxFn>
static inline GlimmerSpecDevLoopRunner<
    typename std::decay<TargetVerifyFn>::type,
    typename std::decay<InjectCtxFn>::type,
    GlimmerDefaultDFlashDraftFn>
make_spec_devloop_runner(
    GlimmerSpecDevLoopState*    state,
    GlimmerNgramSamPool*        sam_pool,
    GlimmerDefaultDFlashDraftFn dflash_fn,
    TargetVerifyFn&&            verify_fn,
    InjectCtxFn&&               inject_fn) {
  return GlimmerSpecDevLoopRunner<
      typename std::decay<TargetVerifyFn>::type,
      typename std::decay<InjectCtxFn>::type,
      GlimmerDefaultDFlashDraftFn>(
      state, sam_pool,
      std::forward<TargetVerifyFn>(verify_fn),
      std::forward<InjectCtxFn>(inject_fn),
      std::move(dflash_fn));
}

template <typename TargetVerifyFn, typename InjectCtxFn, typename DraftFn>
static inline GlimmerSpecDevLoopRunner<
    typename std::decay<TargetVerifyFn>::type,
    typename std::decay<InjectCtxFn>::type,
    typename std::decay<DraftFn>::type>
make_spec_devloop_runner_custom(
    GlimmerSpecDevLoopState* state,
    GlimmerNgramSamPool*     sam_pool,
    DraftFn&&                draft_fn,
    TargetVerifyFn&&         verify_fn,
    InjectCtxFn&&            inject_fn) {
  return GlimmerSpecDevLoopRunner<
      typename std::decay<TargetVerifyFn>::type,
      typename std::decay<InjectCtxFn>::type,
      typename std::decay<DraftFn>::type>(
      state, sam_pool,
      std::forward<TargetVerifyFn>(verify_fn),
      std::forward<InjectCtxFn>(inject_fn),
      std::forward<DraftFn>(draft_fn));
}

