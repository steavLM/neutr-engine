// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/glimmer/strata_glimmer_warppda_graph.cuh (inside namespace glimmer_warppda_graph).
// =============================================================================
// 9. CUDA-Graphed WarpPDA + DFlash-2 Fusion Runner (`WarpPdaGraphRunner`)
// =============================================================================
//
// Works identically on:
//   - TP=1 (GB10 / 1x 5090): `split_graph_for_tp = false` -> ENTIRE round
//     (DFlash-2 Draft + Plan + M=16 Target Verify + Fused Masked Verify +
//      Cursor Commit + SWA/DF2/SAM Commit) captured in ONE `cudaGraphExec_t`!
//   - TP=2 / TP=4 (2x/4x 5090): `split_graph_for_tp = true` -> Rank 0 captures
//     `exec_pre` (Draft + Plan) & `exec_post` (Masked Verify + Cursor Commit)
//     around multi-GPU `tp->run_verify_from_r0_dev` (`rk.exec_verify`!) and
//     `tp->run_commit_from_r0_dev` — STILL ONLY 1 `cudaStreamSynchronize`/round!

struct WarpPdaGraphStepConfig {
  int32_t               vocab_size           = kPdaVocabSize;
  int32_t               k_df2                = 15;
  int32_t               max_out_tokens       = kGraphVerifyM;
  int32_t               rem_ctx              = 4096;
  float                 temperature          = 0.0f;
  float                 top_p                = 1.0f;
  int32_t               top_k                = 0;
  float                 min_p                = 0.0f;
  uint64_t              rng_seed             = 0x57394752415048ULL;
  const int32_t*        eos_ids              = nullptr;
  int32_t               n_eos                = 0;
  WarpPdaDraftIndexMode draft_index_mode     = kDraftAutoAlign;
  bool                  enable_df2           = true;
  bool                  enable_sam           = false;
  bool                  split_graph_for_tp   = false;
  bool                  use_graphs           = true;
  bool                  fused_lm_produces_partials = false; // Zero-spill fused LM-head populates partials directly!
  bool                  enable_tree_plan     = false; // PDA-aware Tree-16 bilinear plan (TP=1)
  bool                  enable_forced_df2_skip = false; // Cond-IF skip DFlash-2 on >= m_cap-1 forced / terminal rounds
  uint64_t              graph_epoch          = 0ULL; // bump to force recapture on handle changes
  // Optional coherent device/mapped host cancel pointers (e.g. Grace C2C cancel mask)
  const uint32_t*       d_cancel_active_bits = nullptr;
  const uint32_t*       d_cancel_bits        = nullptr;
  const uint32_t*       d_cancel_gen         = nullptr;
  const uint32_t*       h_cancel_active_bits = nullptr;
  const uint32_t*       h_cancel_bits        = nullptr;
  const uint32_t*       h_cancel_gen         = nullptr;
  uint32_t              cancel_slot_bit      = 0u;
  uint32_t              cancel_expected_gen  = 0u;
};

struct WarpPdaGraphStepStats {
  uint64_t rounds            = 0ULL;
  uint64_t total_committed   = 0ULL;
  uint64_t forced_spliced    = 0ULL;
  uint64_t stochastic_masked = 0ULL;
  uint64_t df2_accepted      = 0ULL;
  uint64_t df2_offered       = 0ULL;
  uint64_t graph_captures    = 0ULL;
  uint64_t graph_replays     = 0ULL;
};

struct WarpPdaGraphKey {
  const WarpPdaTable* d_table            = nullptr;
  const uint8_t*      d_tok_cls          = nullptr;
  WarpPdaCursor*      d_cursor           = nullptr;
  float*              d_verify_logits    = nullptr;
  int32_t             vocab_size         = 0;
  int32_t             k_df2              = 0;
  bool                is_sampled         = false;
  bool                has_filter         = false;
  bool                enable_df2         = false;
  bool                enable_sam         = false;
  bool                split_graph_for_tp = false;
  bool                fused_lm_produces_partials = false;
  bool                enable_tree_plan   = false;
  bool                enable_forced_df2_skip = false;
  const uint32_t*     d_cancel_active    = nullptr;
  const uint32_t*     d_cancel_bits      = nullptr;
  const uint32_t*     d_cancel_gen       = nullptr;
  uint64_t            graph_epoch        = 0ULL;

  bool operator==(const WarpPdaGraphKey& o) const noexcept {
    return d_table == o.d_table &&
           d_tok_cls == o.d_tok_cls &&
           d_cursor == o.d_cursor &&
           d_verify_logits == o.d_verify_logits &&
           vocab_size == o.vocab_size &&
           k_df2 == o.k_df2 &&
           is_sampled == o.is_sampled &&
           has_filter == o.has_filter &&
           enable_df2 == o.enable_df2 &&
           enable_sam == o.enable_sam &&
           split_graph_for_tp == o.split_graph_for_tp &&
           fused_lm_produces_partials == o.fused_lm_produces_partials &&
           enable_tree_plan == o.enable_tree_plan &&
           enable_forced_df2_skip == o.enable_forced_df2_skip &&
           d_cancel_active == o.d_cancel_active &&
           d_cancel_bits == o.d_cancel_bits &&
           d_cancel_gen == o.d_cancel_gen &&
           graph_epoch == o.graph_epoch;
  }
};

struct WarpPdaDefaultPlanFn {
  void operator()(const WarpPdaPlanArgs& p, cudaStream_t s) const noexcept {
    k_warppda_plan_and_splice_block<<<1u, 32u, 0, s>>>(
        p.d_table, p.d_tok_cls, p.d_cursor, p.d_ctrl,
        p.d_draft_toks, p.d_draft_len, p.vocab_size,
        p.d_plan, p.d_verify_toks, nullptr, 0);
  }
};

class WarpPdaGraphRunner {
 public:
  WarpPdaGraphRunner() = default;
  ~WarpPdaGraphRunner() { destroy(); }

  WarpPdaGraphRunner(const WarpPdaGraphRunner&) = delete;
  WarpPdaGraphRunner& operator=(const WarpPdaGraphRunner&) = delete;

  cudaError_t init() {
    if (initialized_) return cudaSuccess;
    cudaError_t ce = cudaSuccess;
    if ((ce = cudaMalloc(&d_ctrl_, sizeof(WarpPdaRoundCtrl))) != cudaSuccess ||
        (ce = cudaMalloc(&d_multi_ctrl_, sizeof(WarpPdaMultiCtrl))) != cudaSuccess ||
        (ce = cudaMalloc(&d_multi_out_tokens_, kMaxMultiOut * sizeof(int32_t))) != cudaSuccess ||
        (ce = cudaMalloc(&d_plan_, sizeof(WarpPdaGraphPlan))) != cudaSuccess ||
        (ce = cudaMalloc(&d_verify_toks_, kGraphVerifyM * sizeof(int32_t))) != cudaSuccess ||
        (ce = cudaMalloc(&d_draft_toks_, kGraphVerifyM * sizeof(int32_t))) != cudaSuccess ||
        (ce = cudaMalloc(&d_draft_len_, sizeof(int32_t))) != cudaSuccess ||
        (ce = cudaMalloc(&d_cand_ids_, kGraphVerifyM * 16 * sizeof(int32_t))) != cudaSuccess ||
        (ce = cudaMalloc(&d_dflash_ran_, sizeof(int32_t))) != cudaSuccess ||
        (ce = cudaMalloc(&d_accepted_tree_indices_, kGraphVerifyM * sizeof(int32_t))) != cudaSuccess ||
        (ce = cudaMalloc(&d_row_tau_key_, kGraphVerifyM * sizeof(uint32_t))) != cudaSuccess ||
        (ce = cudaMalloc(&d_greedy_partials_,
                         kGraphVerifyM * kVerifyCtasPerRow * sizeof(WarpPdaGreedyPartial))) != cudaSuccess ||
        (ce = cudaMalloc(&d_sample_partials_,
                         kGraphVerifyM * kVerifyCtasPerRow * sizeof(WarpPdaSamplePartial))) != cudaSuccess ||
        (ce = cudaMalloc(&d_commit_pkt_, sizeof(WarpPdaCommitPacket))) != cudaSuccess ||
        (ce = cudaHostAlloc(&h_ctrl_pinned_, sizeof(WarpPdaRoundCtrl), cudaHostAllocDefault)) != cudaSuccess ||
        (ce = cudaHostAlloc(&h_multi_ctrl_pinned_, sizeof(WarpPdaMultiCtrl), cudaHostAllocDefault)) != cudaSuccess ||
        (ce = cudaHostAlloc(&h_multi_out_pinned_, kMaxMultiOut * sizeof(int32_t), cudaHostAllocDefault)) != cudaSuccess ||
        (ce = cudaHostAlloc(&h_pkt_pinned_, sizeof(WarpPdaCommitPacket), cudaHostAllocDefault)) != cudaSuccess ||
        (ce = cudaStreamCreateWithFlags(&cap_stream_, cudaStreamNonBlocking)) != cudaSuccess) {
      destroy();
      return ce;
    }
    const int32_t unset_len = -1;
    const int32_t init_ran  = 1;
    int32_t init_tidx[kGraphVerifyM];
    for (int32_t i = 0; i < kGraphVerifyM; ++i) init_tidx[i] = i;
    if ((ce = cudaMemcpy(d_draft_len_, &unset_len, sizeof(int32_t), cudaMemcpyHostToDevice)) != cudaSuccess ||
        (ce = cudaMemcpy(d_dflash_ran_, &init_ran, sizeof(int32_t), cudaMemcpyHostToDevice)) != cudaSuccess ||
        (ce = cudaMemcpy(d_accepted_tree_indices_, init_tidx, sizeof(init_tidx), cudaMemcpyHostToDevice)) != cudaSuccess ||
        (ce = cudaMemset(d_row_tau_key_, 0, kGraphVerifyM * sizeof(uint32_t))) != cudaSuccess) {
      destroy();
      return ce;
    }
    initialized_ = true;
    return cudaSuccess;
  }

  void invalidate_graphs() noexcept {
    if (exec_full_)  { cudaGraphExecDestroy(exec_full_);  exec_full_  = nullptr; }
    if (graph_full_) { cudaGraphDestroy(graph_full_);     graph_full_ = nullptr; }
    if (exec_pre_)   { cudaGraphExecDestroy(exec_pre_);   exec_pre_   = nullptr; }
    if (graph_pre_)  { cudaGraphDestroy(graph_pre_);      graph_pre_  = nullptr; }
    if (exec_post_)  { cudaGraphExecDestroy(exec_post_);  exec_post_  = nullptr; }
    if (graph_post_) { cudaGraphDestroy(graph_post_);     graph_post_ = nullptr; }
    if (exec_multi_) { cudaGraphExecDestroy(exec_multi_); exec_multi_ = nullptr; }
    if (graph_multi_){ cudaGraphDestroy(graph_multi_);    graph_multi_= nullptr; }
    graph_valid_       = false;
    multi_graph_valid_ = false;
  }

  void destroy() noexcept {
    invalidate_graphs();
    auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    cf(d_ctrl_); cf(d_multi_ctrl_); cf(d_multi_out_tokens_);
    cf(d_plan_); cf(d_verify_toks_); cf(d_draft_toks_); cf(d_draft_len_);
    cf(d_cand_ids_); cf(d_dflash_ran_); cf(d_accepted_tree_indices_); cf(d_row_tau_key_);
    cf(d_greedy_partials_); cf(d_sample_partials_); cf(d_commit_pkt_);
    cf(d_owned_table_); cf(d_owned_tok_cls_); cf(d_owned_cursor_);
    if (h_owned_table_)       { delete h_owned_table_; h_owned_table_ = nullptr; }
    if (h_ctrl_pinned_)       { cudaFreeHost(h_ctrl_pinned_); h_ctrl_pinned_ = nullptr; }
    if (h_multi_ctrl_pinned_) { cudaFreeHost(h_multi_ctrl_pinned_); h_multi_ctrl_pinned_ = nullptr; }
    if (h_multi_out_pinned_)  { cudaFreeHost(h_multi_out_pinned_); h_multi_out_pinned_ = nullptr; }
    if (h_pkt_pinned_)        { cudaFreeHost(h_pkt_pinned_); h_pkt_pinned_ = nullptr; }
    if (cap_stream_)          { cudaStreamDestroy(cap_stream_); cap_stream_ = nullptr; }
    d_table_         = nullptr;
    d_tok_cls_       = nullptr;
    d_cursor_        = nullptr;
    d_verify_logits_ = nullptr;
    h_table_mirror_  = nullptr;
    h_cursor_        = WarpPdaCursor{};
    desynced_        = false;
    initialized_     = false;
  }

  // Zero-copy external binding for Phase 2 drop-in into `strata_glimmer_flash.cu`!
  // Reuses `Wave8SlotWarpPdaState::{d_table, d_tok_cls, d_cursor}` and `h->d_logits` directly.
  void bind_external(
      const WarpPdaTable* d_table,
      const uint8_t*      d_tok_cls,
      WarpPdaCursor*      d_cursor,
      float*              d_verify_logits,
      const WarpPdaTable* h_table_mirror,
      WarpPdaCursor       h_cursor_init,
      bool                is_desynced = false) noexcept {
    d_table_         = d_table;
    d_tok_cls_       = d_tok_cls;
    d_cursor_        = d_cursor;
    d_verify_logits_ = d_verify_logits;
    h_table_mirror_  = h_table_mirror;
    h_cursor_        = h_cursor_init;
    desynced_        = is_desynced;
  }

  // Self-contained binding from a 346,304 B `WarpPdaWirePayload` (ideal for standalone tests/benchmarks!)
  cudaError_t bind_wire_payload(
      const WarpPdaWirePayload& h_wire,
      float*                    d_verify_logits,
      cudaStream_t              stream) {
    cudaError_t ce = init();
    if (ce != cudaSuccess) return ce;
    if (!d_owned_table_) {
      if ((ce = cudaMalloc(&d_owned_table_, sizeof(WarpPdaTable))) != cudaSuccess ||
          (ce = cudaMalloc(&d_owned_tok_cls_, kTokenTransClsBytes)) != cudaSuccess ||
          (ce = cudaMalloc(&d_owned_cursor_, sizeof(WarpPdaCursor))) != cudaSuccess) {
        return ce;
      }
    }
    if (!h_owned_table_) {
      h_owned_table_ = new (std::nothrow) WarpPdaTable();
      if (!h_owned_table_) return cudaErrorMemoryAllocation;
    }
    std::memcpy(h_owned_table_, &h_wire.table, sizeof(WarpPdaTable));
    h_cursor_       = WarpPdaCursor{};
    h_cursor_.state = h_owned_table_->start_state;
    h_cursor_.stack = 0ULL;
    desynced_       = false;
    h_table_mirror_ = h_owned_table_;
    d_table_        = d_owned_table_;
    d_tok_cls_      = d_owned_tok_cls_;
    d_cursor_       = d_owned_cursor_;
    d_verify_logits_= d_verify_logits;

    if ((ce = cudaMemcpyAsync(d_owned_table_, h_owned_table_, sizeof(WarpPdaTable),
                              cudaMemcpyHostToDevice, stream)) != cudaSuccess ||
        (ce = cudaMemcpyAsync(d_owned_tok_cls_, h_wire.token_trans_cls, kTokenTransClsBytes,
                              cudaMemcpyHostToDevice, stream)) != cudaSuccess ||
        (ce = cudaMemcpyAsync(d_owned_cursor_, &h_cursor_, sizeof(WarpPdaCursor),
                              cudaMemcpyHostToDevice, stream)) != cudaSuccess) {
      return ce;
    }
    return cudaSuccess;
  }

  cudaError_t reset_cursor(uint8_t state, uint64_t stack, cudaStream_t stream) {
    if (!d_cursor_) return cudaErrorInvalidValue;
    h_cursor_.state = state;
    h_cursor_.stack = stack;
    desynced_       = false;
    return cudaMemcpyAsync(d_cursor_, &h_cursor_, sizeof(WarpPdaCursor),
                           cudaMemcpyHostToDevice, stream);
  }

  // Host fail-closed pre-check (matches Wave 8 `wave8_pda_is_dead_or_desynced`)
  bool is_dead_or_desynced() const noexcept {
    if (desynced_) return true;
    if (!h_table_mirror_) return false;
    uint32_t vcnt = 0u;
    int32_t  ftok = -1;
    pda_eval_state_scalar(*h_table_mirror_, h_cursor_.state, h_cursor_.stack, nullptr, vcnt, ftok);
    return (vcnt == 0u);
  }

  WarpPdaCursor                host_cursor() const noexcept { return h_cursor_; }
  bool                         is_desynced() const noexcept { return desynced_; }
  const WarpPdaGraphStepStats& stats()       const noexcept { return stats_; }
  void                         reset_stats()       noexcept { stats_ = WarpPdaGraphStepStats{}; }
  int32_t*                     draft_toks_dev()    noexcept { return d_draft_toks_; }
  int32_t*                     draft_len_dev()     noexcept { return d_draft_len_; }
  const WarpPdaGraphPlan*      plan_dev()    const noexcept { return d_plan_; }
  cudaGraph_t                  active_root_graph() const noexcept { return graph_multi_; }

  // Execute ONE CUDA-Graphed WarpPDA + DFlash-2 Fused Round with custom PlanFn (Tree-16 or linear)!
  template <typename DraftFn, typename PlanFn, typename VerifyFn, typename CommitFn>
  cudaError_t step_round_ex(
      DraftFn&&                     draft_fn,
      PlanFn&&                      plan_fn,
      VerifyFn&&                    verify_fn,
      CommitFn&&                    commit_fn,
      int32_t                       anchor_tok,
      int32_t                       pos0,
      const WarpPdaGraphStepConfig& cfg,
      cudaStream_t                  stream,
      WarpPdaCommitPacket&          out_pkt) {
    std::memset(&out_pkt, 0, sizeof(out_pkt));
    out_pkt.prev_pos0       = pos0;
    out_pkt.new_pos0        = pos0;
    out_pkt.next_anchor_tok = anchor_tok;
    out_pkt.next_cursor     = h_cursor_;

    if (!initialized_ || !d_table_ || !d_tok_cls_ || !d_cursor_ || !d_verify_logits_) {
      return cudaErrorInvalidValue;
    }
    // A2A-6: Guard float4-aligned vocab_size & prevent OOB against 202,048-byte token_trans_cls!
    if (cfg.vocab_size <= 0 || (cfg.vocab_size & 3) != 0 || cfg.vocab_size > kPdaVocabSize) {
      return cudaErrorInvalidValue;
    }

    // Fail-closed pre-check BEFORE launching any GPU work!
    if (desynced_) {
      out_pkt.status = kStatusDesync;
      return cudaSuccess;
    }
    if (is_dead_or_desynced()) {
      out_pkt.status     = kStatusDeadState;
      out_pkt.hit_accept = (h_table_mirror_ != nullptr &&
                            h_cursor_.state == h_table_mirror_->accept_state &&
                            h_cursor_.stack == 0ULL) ? 1 : 0;
      return cudaSuccess;
    }

    const int32_t eff_m_cap = std::min<int32_t>({
        kGraphVerifyM,
        std::max<int32_t>(0, cfg.max_out_tokens),
        std::max<int32_t>(0, cfg.rem_ctx)
    });
    if (eff_m_cap <= 0) {
      out_pkt.status = kStatusZeroCommit;
      return cudaSuccess;
    }

    const int32_t eff_k_df2 = cfg.enable_df2
        ? std::max<int32_t>(0, std::min<int32_t>(cfg.k_df2, kGraphVerifyM))
        : 0;
    const bool  is_sampled = (cfg.temperature > 1.0e-5f);
    const float eff_top_p  = (cfg.top_p > 0.0f && cfg.top_p <= 1.0f) ? cfg.top_p : 1.0f;
    const float eff_min_p  = (cfg.min_p > 0.0f) ? ((cfg.min_p >= 1.0f) ? 1.0f : cfg.min_p) : 0.0f;
    const int32_t eff_top_k = (cfg.top_k > 0) ? cfg.top_k : 0;
    const bool  has_filter = is_sampled &&
                             detail::has_sampling_filter(eff_top_p, eff_top_k, eff_min_p, cfg.vocab_size);

    // Populate pinned 112-byte control struct
    std::memset(h_ctrl_pinned_, 0, sizeof(WarpPdaRoundCtrl));
    h_ctrl_pinned_->rng_seed         = cfg.rng_seed;
    h_ctrl_pinned_->anchor_tok       = anchor_tok;
    h_ctrl_pinned_->pos0             = pos0;
    h_ctrl_pinned_->m_cap            = eff_m_cap;
    h_ctrl_pinned_->k_df2            = eff_k_df2;
    h_ctrl_pinned_->temperature      = is_sampled ? cfg.temperature : 0.0f;
    h_ctrl_pinned_->draft_index_mode = static_cast<uint8_t>(cfg.draft_index_mode);
    h_ctrl_pinned_->has_df2_drafts   = (cfg.enable_df2 && eff_k_df2 > 0) ? 1u : 0u;
    h_ctrl_pinned_->is_sampled       = is_sampled ? 1u : 0u;
    h_ctrl_pinned_->has_filter       = has_filter ? 1u : 0u;
    h_ctrl_pinned_->top_p            = eff_top_p;
    h_ctrl_pinned_->min_p            = eff_min_p;
    h_ctrl_pinned_->top_k            = eff_top_k;
    const int32_t n_eos = (cfg.eos_ids != nullptr && cfg.n_eos > 0)
        ? std::min<int32_t>(cfg.n_eos, kMaxEosIds)
        : 0;
    h_ctrl_pinned_->n_eos = n_eos;
    for (int32_t i = 0; i < n_eos; ++i) {
      h_ctrl_pinned_->eos_ids[i] = cfg.eos_ids[i];
    }

    cudaError_t ce = cudaMemcpyAsync(
        d_ctrl_, h_ctrl_pinned_, sizeof(WarpPdaRoundCtrl), cudaMemcpyHostToDevice, stream);
    if (ce != cudaSuccess) return ce;

    // Build fixed-address callback descriptors (100% invariant across graph replays!)
    WarpPdaDraftArgs d_args{};
    d_args.d_anchor_tok   = &d_ctrl_->anchor_tok;
    d_args.d_pos0         = &d_ctrl_->pos0;
    d_args.draft_k        = eff_k_df2;
    d_args.d_draft_out    = d_draft_toks_;
    d_args.d_draft_len    = d_draft_len_;
    d_args.d_cand_ids_out = d_cand_ids_;

    WarpPdaPlanArgs p_args{};
    p_args.d_table       = d_table_;
    p_args.d_tok_cls     = d_tok_cls_;
    p_args.d_cursor      = d_cursor_;
    p_args.d_ctrl        = d_ctrl_;
    p_args.d_draft_toks  = (cfg.enable_df2 && eff_k_df2 > 0) ? d_draft_toks_ : nullptr;
    p_args.d_draft_len   = (cfg.enable_df2 && eff_k_df2 > 0) ? d_draft_len_  : nullptr;
    p_args.d_cand_ids    = d_cand_ids_;
    p_args.d_dflash_ran  = nullptr;
    p_args.vocab_size    = cfg.vocab_size;
    p_args.d_plan        = d_plan_;
    p_args.d_verify_toks = d_verify_toks_;

    WarpPdaVerifyArgs v_args{};
    v_args.n_verify_tokens    = kGraphVerifyM;
    v_args.d_verify_tokens    = d_verify_toks_;
    v_args.d_pos0             = &d_ctrl_->pos0;
    v_args.d_active_rows      = &d_plan_->active_slots;
    v_args.d_m_cap            = &d_ctrl_->m_cap;
    v_args.d_verify_logits    = d_verify_logits_;
    v_args.vocab_size         = cfg.vocab_size;
    v_args.d_plan             = d_plan_;
    v_args.d_ctrl             = d_ctrl_;
    v_args.d_greedy_partials  = d_greedy_partials_;
    v_args.d_sample_partials  = d_sample_partials_;
    v_args.d_row_tau_key      = d_row_tau_key_;
    v_args.n_partials_per_row = kVerifyCtasPerRow;
    v_args.d_tree_mask        = d_plan_->tree_mask;
    v_args.d_tree_depth       = d_plan_->tree_depth;

    WarpPdaCommitArgs c_args{};
    c_args.n_verify_tokens         = kGraphVerifyM;
    c_args.d_prev_pos0             = &d_commit_pkt_->prev_pos0;
    c_args.d_new_pos0              = &d_commit_pkt_->new_pos0;
    c_args.d_n_committed           = &d_commit_pkt_->n_committed;
    c_args.d_n_accepted            = &d_commit_pkt_->n_accepted;
    c_args.d_committed_tokens      = d_commit_pkt_->committed_tokens;
    c_args.d_accepted_tree_indices = d_accepted_tree_indices_;
    c_args.d_is_tree_plan          = &d_plan_->is_tree_plan;

    auto enqueue_pre = [&](cudaStream_t s) {
      if (cfg.enable_df2 && eff_k_df2 > 0) {
        draft_fn(d_args, s);
      }
      plan_fn(p_args, s);
    };

    auto enqueue_post = [&](cudaStream_t s) {
      const dim3 grid_v(static_cast<unsigned>(kVerifyCtasPerRow), static_cast<unsigned>(kGraphVerifyM));
      if (!is_sampled) {
        if (!cfg.fused_lm_produces_partials) {
          k_warppda_masked_argmax_m16_part<<<grid_v, 256u, 0, s>>>(
              d_plan_, d_tok_cls_, d_verify_logits_, cfg.vocab_size, d_greedy_partials_);
        }
        k_warppda_verify_and_commit_block<false><<<1u, 32u, 0, s>>>(
            d_table_, d_tok_cls_, d_ctrl_, d_plan_,
            d_greedy_partials_, nullptr, kVerifyCtasPerRow, cfg.vocab_size,
            d_cursor_, d_commit_pkt_, d_accepted_tree_indices_);
      } else {
        if (!cfg.fused_lm_produces_partials) {
          if (has_filter) {
            const dim3 grid_f(1u, static_cast<unsigned>(kGraphVerifyM));
            k_warppda_masked_filter_tau_m16<<<grid_f, 256u, 0, s>>>(
                d_plan_, d_ctrl_, d_tok_cls_, d_verify_logits_, cfg.vocab_size, d_row_tau_key_);
          }
          k_warppda_masked_sample_m16_part<<<grid_v, 256u, 0, s>>>(
              d_plan_, d_ctrl_, d_tok_cls_, d_verify_logits_, cfg.vocab_size, d_sample_partials_,
              has_filter ? d_row_tau_key_ : nullptr);
        }
        k_warppda_verify_and_commit_block<true><<<1u, 32u, 0, s>>>(
            d_table_, d_tok_cls_, d_ctrl_, d_plan_,
            nullptr, d_sample_partials_, kVerifyCtasPerRow, cfg.vocab_size,
            d_cursor_, d_commit_pkt_, d_accepted_tree_indices_);
      }
    };

    WarpPdaGraphKey key{};
    key.d_table            = d_table_;
    key.d_tok_cls          = d_tok_cls_;
    key.d_cursor           = d_cursor_;
    key.d_verify_logits    = d_verify_logits_;
    key.vocab_size         = cfg.vocab_size;
    key.k_df2              = eff_k_df2;
    key.is_sampled         = is_sampled;
    key.has_filter         = has_filter;
    key.enable_df2         = cfg.enable_df2;
    key.enable_sam         = cfg.enable_sam;
    key.split_graph_for_tp = cfg.split_graph_for_tp;
    key.fused_lm_produces_partials = cfg.fused_lm_produces_partials;
    key.enable_tree_plan   = cfg.enable_tree_plan;
    key.enable_forced_df2_skip = cfg.enable_forced_df2_skip;
    key.graph_epoch        = cfg.graph_epoch;

    if (!cfg.use_graphs) {
      enqueue_pre(stream);
      verify_fn(v_args, stream);
      enqueue_post(stream);
      commit_fn(c_args, stream);
    } else if (!cfg.split_graph_for_tp) {
      // TP=1 Unified Single-Graph: entire round in ONE `cudaGraphLaunch`!
      if (!graph_valid_ || !(graph_key_ == key)) {
        ce = cudaStreamSynchronize(stream);
        if (ce != cudaSuccess) return ce;
        invalidate_graphs();
        ce = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
        if (ce != cudaSuccess) return ce;
        enqueue_pre(stream);
        verify_fn(v_args, stream);
        enqueue_post(stream);
        commit_fn(c_args, stream);
        ce = cudaStreamEndCapture(stream, &graph_full_);
        if (ce != cudaSuccess || graph_full_ == nullptr) {
          invalidate_graphs();
          return (ce != cudaSuccess) ? ce : cudaErrorUnknown;
        }
        ce = cudaGraphInstantiate(&exec_full_, graph_full_, 0);
        if (ce != cudaSuccess) {
          invalidate_graphs();
          return ce;
        }
        graph_key_   = key;
        graph_valid_ = true;
        stats_.graph_captures += 1ULL;
      }
      ce = cudaGraphLaunch(exec_full_, stream);
      if (ce != cudaSuccess) return ce;
      stats_.graph_replays += 1ULL;
    } else {
      // TP=2 / TP=4 Split-Graph: Rank 0 `exec_pre` + Multi-GPU `verify_fn` (own rk.exec_verify!)
      // + Rank 0 `exec_post` + `commit_fn`, STILL ONLY 1 host sync per round!
      if (!graph_valid_ || !(graph_key_ == key)) {
        ce = cudaStreamSynchronize(stream);
        if (ce != cudaSuccess) return ce;
        invalidate_graphs();
        ce = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
        if (ce != cudaSuccess) return ce;
        enqueue_pre(stream);
        ce = cudaStreamEndCapture(stream, &graph_pre_);
        if (ce != cudaSuccess || graph_pre_ == nullptr) {
          invalidate_graphs();
          return (ce != cudaSuccess) ? ce : cudaErrorUnknown;
        }
        ce = cudaGraphInstantiate(&exec_pre_, graph_pre_, 0);
        if (ce != cudaSuccess) {
          invalidate_graphs();
          return ce;
        }

        ce = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
        if (ce != cudaSuccess) {
          invalidate_graphs();
          return ce;
        }
        enqueue_post(stream);
        ce = cudaStreamEndCapture(stream, &graph_post_);
        if (ce != cudaSuccess || graph_post_ == nullptr) {
          invalidate_graphs();
          return (ce != cudaSuccess) ? ce : cudaErrorUnknown;
        }
        ce = cudaGraphInstantiate(&exec_post_, graph_post_, 0);
        if (ce != cudaSuccess) {
          invalidate_graphs();
          return ce;
        }
        graph_key_   = key;
        graph_valid_ = true;
        stats_.graph_captures += 1ULL;
      }
      if ((ce = cudaGraphLaunch(exec_pre_, stream)) != cudaSuccess) return ce;
      verify_fn(v_args, stream);
      if ((ce = cudaGraphLaunch(exec_post_, stream)) != cudaSuccess) return ce;
      commit_fn(c_args, stream);
      stats_.graph_replays += 1ULL;
    }

    // SINGLE 128-byte D2H readback + SINGLE `cudaStreamSynchronize` per round!
    ce = cudaMemcpyAsync(
        h_pkt_pinned_, d_commit_pkt_, sizeof(WarpPdaCommitPacket), cudaMemcpyDeviceToHost, stream);
    if (ce != cudaSuccess) return ce;
    ce = cudaStreamSynchronize(stream);
    if (ce != cudaSuccess) return ce;

    out_pkt   = *h_pkt_pinned_;
    h_cursor_ = out_pkt.next_cursor;
    if (out_pkt.status == kStatusDesync) {
      desynced_ = true;
    }

    stats_.rounds            += 1ULL;
    stats_.total_committed   += static_cast<uint64_t>(out_pkt.n_committed);
    stats_.forced_spliced    += static_cast<uint64_t>(out_pkt.committed_forced);
    stats_.stochastic_masked += static_cast<uint64_t>(out_pkt.committed_stochastic);
    stats_.df2_accepted      += static_cast<uint64_t>(out_pkt.df2_accepted);
    stats_.df2_offered       += static_cast<uint64_t>(out_pkt.df2_offered);
    return cudaSuccess;
  }

  // Execute ONE CUDA-Graphed WarpPDA + DFlash-2 Fused Round with EXACTLY ONE host sync!
  template <typename DraftFn, typename VerifyFn, typename CommitFn>
  cudaError_t step_round(
      DraftFn&&                     draft_fn,
      VerifyFn&&                    verify_fn,
      CommitFn&&                    commit_fn,
      int32_t                       anchor_tok,
      int32_t                       pos0,
      const WarpPdaGraphStepConfig& cfg,
      cudaStream_t                  stream,
      WarpPdaCommitPacket&          out_pkt) {
    return step_round_ex(
        std::forward<DraftFn>(draft_fn),
        WarpPdaDefaultPlanFn{},
        std::forward<VerifyFn>(verify_fn),
        std::forward<CommitFn>(commit_fn),
        anchor_tok, pos0, cfg, stream, out_pkt);
  }

  // Execute up to `max_rounds` consecutive WarpPDA + DFlash-2 (+ optional SAM bypass + forced DF2 skip + Tree-16)!
  template <typename SamProposeFn, typename DraftFn, typename PlanFn, typename VerifyFn, typename CommitFn>
  cudaError_t step_multi_round_ex(
      SamProposeFn&&                sam_propose_fn,
      bool                          use_sam_bypass,
      const int32_t*                d_sam_bypass_flag,
      DraftFn&&                     draft_fn,
      PlanFn&&                      plan_fn,
      VerifyFn&&                    verify_fn,
      CommitFn&&                    commit_fn,
      int32_t                       anchor_tok,
      int32_t                       pos0,
      int32_t                       max_rounds,
      const WarpPdaGraphStepConfig& cfg,
      cudaStream_t                  stream,
      int32_t*                      out_tokens,
      int32_t                       max_out_tokens,
      WarpPdaMultiCommitPacket&     out_multi_pkt) {
    out_multi_pkt = WarpPdaMultiCommitPacket{};
    out_multi_pkt.prev_pos0       = pos0;
    out_multi_pkt.new_pos0        = pos0;
    out_multi_pkt.next_anchor_tok = anchor_tok;
    out_multi_pkt.next_cursor     = h_cursor_;

    if (!initialized_ || !d_table_ || !d_tok_cls_ || !d_cursor_ || !d_verify_logits_ ||
        !out_tokens || max_out_tokens <= 0) {
      return cudaErrorInvalidValue;
    }
    if (cfg.vocab_size <= 0 || (cfg.vocab_size & 3) != 0 || cfg.vocab_size > kPdaVocabSize) {
      return cudaErrorInvalidValue;
    }
    if (desynced_) {
      out_multi_pkt.last_status = kStatusDesync;
      out_multi_pkt.stop_reason = kStopDesync;
      return cudaSuccess;
    }
    if (is_dead_or_desynced()) {
      out_multi_pkt.last_status = kStatusDeadState;
      out_multi_pkt.stop_reason = kStopDeadState;
      out_multi_pkt.hit_accept  = (h_table_mirror_ != nullptr &&
                                   h_cursor_.state == h_table_mirror_->accept_state &&
                                   h_cursor_.stack == 0ULL) ? 1 : 0;
      return cudaSuccess;
    }

    const int32_t eff_rounds  = std::max<int32_t>(1, std::min<int32_t>(max_rounds, kMaxMultiRounds));
    const int32_t eff_max_out = std::min<int32_t>({max_out_tokens, std::max<int32_t>(0, cfg.rem_ctx), kMaxMultiOut});
    if (eff_max_out <= 0) {
      out_multi_pkt.last_status = kStatusZeroCommit;
      out_multi_pkt.stop_reason = (cfg.rem_ctx <= 0) ? kStopRemCtx : kStopMaxOut;
      return cudaSuccess;
    }

    const bool can_cond_while =
#if GLIMMER_WARPPDA_HAS_COND_GRAPH
        (eff_rounds > 1) && cfg.use_graphs && !cfg.split_graph_for_tp &&
        (cfg.rem_ctx >= kGraphVerifyM) && (eff_max_out >= 2) && (cap_stream_ != nullptr);
#else
        false;
#endif

    if (!can_cond_while) {
      // Fallback: clean multi-round loop reusing cached step_round graphs (TP=2/4, rem_ctx<16, etc.)
      int32_t cur_anc = anchor_tok;
      int32_t cur_pos = pos0;
      int32_t cur_rem = cfg.rem_ctx;
      int32_t tot_c   = 0;
      int32_t tot_rds = 0;

      for (int32_t r = 0; r < eff_rounds && tot_c < eff_max_out && cur_rem > 0; ++r) {
        if (r > 0 && cfg.h_cancel_active_bits != nullptr && cfg.h_cancel_bits != nullptr &&
            cfg.h_cancel_gen != nullptr && cfg.cancel_slot_bit != 0u) {
          const uint32_t act = __atomic_load_n(cfg.h_cancel_active_bits, __ATOMIC_ACQUIRE);
          const uint32_t can = __atomic_load_n(cfg.h_cancel_bits, __ATOMIC_ACQUIRE);
          const uint32_t gen = __atomic_load_n(cfg.h_cancel_gen, __ATOMIC_ACQUIRE);
          if ((act & cfg.cancel_slot_bit) == 0u ||
              (can & cfg.cancel_slot_bit) != 0u ||
              gen != cfg.cancel_expected_gen) {
            out_multi_pkt.stop_reason = kStopCancelled;
            break;
          }
        }
        WarpPdaGraphStepConfig rcfg = cfg;
        rcfg.max_out_tokens = std::min<int32_t>(kGraphVerifyM, eff_max_out - tot_c);
        rcfg.rem_ctx        = cur_rem;
        rcfg.use_graphs     = cfg.use_graphs && (cur_rem >= kGraphVerifyM);

        WarpPdaCommitPacket pkt{};
        const cudaError_t ce = step_round_ex(
            draft_fn, plan_fn, verify_fn, commit_fn, cur_anc, cur_pos, rcfg, stream, pkt);
        if (ce != cudaSuccess) return ce;

        ++tot_rds;
        out_multi_pkt.last_status = pkt.status;
        out_multi_pkt.hit_eos     = pkt.hit_eos;
        out_multi_pkt.hit_accept  = pkt.hit_accept;
        out_multi_pkt.next_cursor = pkt.next_cursor;

        if (pkt.status != kStatusOk || pkt.n_committed <= 0) {
          out_multi_pkt.stop_reason = (pkt.status == kStatusDesync) ? kStopDesync :
                                      (pkt.status == kStatusDeadState) ? kStopDeadState :
                                      kStopZeroCommit;
          break;
        }
        const int32_t take = std::min<int32_t>(pkt.n_committed, eff_max_out - tot_c);
        for (int32_t i = 0; i < take; ++i) out_tokens[tot_c + i] = pkt.committed_tokens[i];
        tot_c += take;
        out_multi_pkt.n_committed          = tot_c;
        out_multi_pkt.n_accepted          += (take > 0) ? (take - 1) : 0;
        out_multi_pkt.committed_forced    += pkt.committed_forced;
        out_multi_pkt.committed_stochastic+= pkt.committed_stochastic;
        out_multi_pkt.df2_accepted        += pkt.df2_accepted;
        out_multi_pkt.df2_offered         += pkt.df2_offered;
        out_multi_pkt.new_pos0             = pkt.new_pos0;
        out_multi_pkt.next_anchor_tok      = pkt.next_anchor_tok;
        cur_pos                            = pkt.new_pos0;
        cur_anc                            = pkt.next_anchor_tok;
        cur_rem                           -= take;

        if (pkt.hit_eos != 0)    { out_multi_pkt.stop_reason = kStopEos; break; }
        if (pkt.hit_accept != 0) { out_multi_pkt.stop_reason = kStopAccept; break; }
        if (tot_c >= eff_max_out){ out_multi_pkt.stop_reason = kStopMaxOut; break; }
        if (cur_rem <= 0)        { out_multi_pkt.stop_reason = kStopRemCtx; break; }
        // Avoid launching a fixed M=16 graph on the next iteration when rem_ctx drops below 16
        if (cfg.use_graphs && !cfg.split_graph_for_tp && cur_rem < kGraphVerifyM) {
          out_multi_pkt.stop_reason = kStopRemCtx;
          break;
        }
      }
      if (out_multi_pkt.stop_reason == kStopNone) out_multi_pkt.stop_reason = kStopMaxRounds;
      out_multi_pkt.rounds_executed = tot_rds;
      return cudaSuccess;
    }

#if GLIMMER_WARPPDA_HAS_COND_GRAPH
    const int32_t eff_k_df2 = cfg.enable_df2
        ? std::max<int32_t>(0, std::min<int32_t>(cfg.k_df2, kGraphVerifyM))
        : 0;
    const bool    is_sampled = (cfg.temperature > 1.0e-5f);
    const float   eff_top_p  = (cfg.top_p > 0.0f && cfg.top_p <= 1.0f) ? cfg.top_p : 1.0f;
    const float   eff_min_p  = (cfg.min_p > 0.0f) ? ((cfg.min_p >= 1.0f) ? 1.0f : cfg.min_p) : 0.0f;
    const int32_t eff_top_k  = (cfg.top_k > 0) ? cfg.top_k : 0;
    const bool    has_filter = is_sampled &&
                               detail::has_sampling_filter(eff_top_p, eff_top_k, eff_min_p, cfg.vocab_size);
    const bool    eff_sam    = use_sam_bypass && cfg.enable_df2 && (eff_k_df2 > 0);
    const bool    eff_fskip  = cfg.enable_forced_df2_skip && cfg.enable_df2 && (eff_k_df2 > 0);
    const bool    use_df2_if = eff_sam || eff_fskip;

    // Populate pinned round-0 control packet (112 B) + multi-round control packet
    std::memset(h_ctrl_pinned_, 0, sizeof(WarpPdaRoundCtrl));
    h_ctrl_pinned_->rng_seed         = cfg.rng_seed;
    h_ctrl_pinned_->anchor_tok       = anchor_tok;
    h_ctrl_pinned_->pos0             = pos0;
    h_ctrl_pinned_->m_cap            = std::min<int32_t>({kGraphVerifyM, eff_max_out, cfg.rem_ctx});
    h_ctrl_pinned_->k_df2            = eff_k_df2;
    h_ctrl_pinned_->temperature      = is_sampled ? cfg.temperature : 0.0f;
    h_ctrl_pinned_->draft_index_mode = static_cast<uint8_t>(cfg.draft_index_mode);
    h_ctrl_pinned_->has_df2_drafts   = (cfg.enable_df2 && eff_k_df2 > 0) ? 1u : 0u;
    h_ctrl_pinned_->is_sampled       = is_sampled ? 1u : 0u;
    h_ctrl_pinned_->has_filter       = has_filter ? 1u : 0u;
    h_ctrl_pinned_->top_p            = eff_top_p;
    h_ctrl_pinned_->min_p            = eff_min_p;
    h_ctrl_pinned_->top_k            = eff_top_k;
    const int32_t n_eos = (cfg.eos_ids != nullptr && cfg.n_eos > 0)
        ? std::min<int32_t>(cfg.n_eos, kMaxEosIds)
        : 0;
    h_ctrl_pinned_->n_eos = n_eos;
    for (int32_t i = 0; i < n_eos; ++i) {
      h_ctrl_pinned_->eos_ids[i] = cfg.eos_ids[i];
    }

    std::memset(h_multi_ctrl_pinned_, 0, sizeof(WarpPdaMultiCtrl));
    h_multi_ctrl_pinned_->max_rounds          = eff_rounds;
    h_multi_ctrl_pinned_->max_out_tokens      = eff_max_out;
    h_multi_ctrl_pinned_->total_rem_ctx       = cfg.rem_ctx;
    h_multi_ctrl_pinned_->prev_pos0           = pos0;
    h_multi_ctrl_pinned_->new_pos0            = pos0;
    h_multi_ctrl_pinned_->next_anchor_tok     = anchor_tok;
    h_multi_ctrl_pinned_->cancel_slot_bit     = cfg.cancel_slot_bit;
    h_multi_ctrl_pinned_->cancel_expected_gen = cfg.cancel_expected_gen;
    h_multi_ctrl_pinned_->final_cursor        = h_cursor_;

    cudaError_t ce = cudaMemcpyAsync(
        d_ctrl_, h_ctrl_pinned_, sizeof(WarpPdaRoundCtrl), cudaMemcpyHostToDevice, stream);
    if (ce != cudaSuccess) return ce;
    ce = cudaMemcpyAsync(
        d_multi_ctrl_, h_multi_ctrl_pinned_, sizeof(WarpPdaMultiCtrl), cudaMemcpyHostToDevice, stream);
    if (ce != cudaSuccess) return ce;

    WarpPdaDraftArgs d_args{};
    d_args.d_anchor_tok   = &d_ctrl_->anchor_tok;
    d_args.d_pos0         = &d_ctrl_->pos0;
    d_args.draft_k        = eff_k_df2;
    d_args.d_draft_out    = d_draft_toks_;
    d_args.d_draft_len    = d_draft_len_;
    d_args.d_cand_ids_out = d_cand_ids_;

    WarpPdaPlanArgs p_args{};
    p_args.d_table       = d_table_;
    p_args.d_tok_cls     = d_tok_cls_;
    p_args.d_cursor      = d_cursor_;
    p_args.d_ctrl        = d_ctrl_;
    p_args.d_draft_toks  = (cfg.enable_df2 && eff_k_df2 > 0) ? d_draft_toks_ : nullptr;
    p_args.d_draft_len   = (cfg.enable_df2 && eff_k_df2 > 0) ? d_draft_len_  : nullptr;
    p_args.d_cand_ids    = d_cand_ids_;
    p_args.d_dflash_ran  = eff_fskip ? d_dflash_ran_ : nullptr;
    p_args.vocab_size    = cfg.vocab_size;
    p_args.d_plan        = d_plan_;
    p_args.d_verify_toks = d_verify_toks_;

    WarpPdaVerifyArgs v_args{};
    v_args.n_verify_tokens    = kGraphVerifyM;
    v_args.d_verify_tokens    = d_verify_toks_;
    v_args.d_pos0             = &d_ctrl_->pos0;
    v_args.d_active_rows      = &d_plan_->active_slots;
    v_args.d_m_cap            = &d_ctrl_->m_cap;
    v_args.d_verify_logits    = d_verify_logits_;
    v_args.vocab_size         = cfg.vocab_size;
    v_args.d_plan             = d_plan_;
    v_args.d_ctrl             = d_ctrl_;
    v_args.d_greedy_partials  = d_greedy_partials_;
    v_args.d_sample_partials  = d_sample_partials_;
    v_args.d_row_tau_key      = d_row_tau_key_;
    v_args.n_partials_per_row = kVerifyCtasPerRow;
    v_args.d_tree_mask        = d_plan_->tree_mask;
    v_args.d_tree_depth       = d_plan_->tree_depth;

    WarpPdaCommitArgs c_args{};
    c_args.n_verify_tokens         = kGraphVerifyM;
    c_args.d_prev_pos0             = &d_commit_pkt_->prev_pos0;
    c_args.d_new_pos0              = &d_commit_pkt_->new_pos0;
    c_args.d_n_committed           = &d_commit_pkt_->n_committed;
    c_args.d_n_accepted            = &d_commit_pkt_->n_accepted;
    c_args.d_committed_tokens      = d_commit_pkt_->committed_tokens;
    c_args.d_accepted_tree_indices = d_accepted_tree_indices_;
    c_args.d_is_tree_plan          = &d_plan_->is_tree_plan;

    WarpPdaGraphKey key{};
    key.d_table            = d_table_;
    key.d_tok_cls          = d_tok_cls_;
    key.d_cursor           = d_cursor_;
    key.d_verify_logits    = d_verify_logits_;
    key.vocab_size         = cfg.vocab_size;
    key.k_df2              = eff_k_df2;
    key.is_sampled         = is_sampled;
    key.has_filter         = has_filter;
    key.enable_df2         = cfg.enable_df2;
    key.enable_sam         = eff_sam;
    key.split_graph_for_tp = false;
    key.fused_lm_produces_partials = cfg.fused_lm_produces_partials;
    key.enable_tree_plan   = cfg.enable_tree_plan;
    key.enable_forced_df2_skip = eff_fskip;
    key.d_cancel_active    = cfg.d_cancel_active_bits;
    key.d_cancel_bits      = cfg.d_cancel_bits;
    key.d_cancel_gen       = cfg.d_cancel_gen;
    key.graph_epoch        = cfg.graph_epoch;

    auto destroy_multi = [&]() {
      if (exec_multi_)  { cudaGraphExecDestroy(exec_multi_); exec_multi_ = nullptr; }
      if (graph_multi_) { cudaGraphDestroy(graph_multi_);    graph_multi_ = nullptr; }
      multi_graph_valid_ = false;
    };

    if (!multi_graph_valid_ || !(multi_graph_key_ == key)) {
      destroy_multi();
      ce = cudaStreamSynchronize(cap_stream_);
      if (ce != cudaSuccess) return ce;

      ce = cudaGraphCreate(&graph_multi_, 0);
      if (ce != cudaSuccess) return ce;

      WarpPdaCondHandle_t h_while  = 0;
      WarpPdaCondHandle_t h_dflash = 0;
      if ((ce = cudaGraphConditionalHandleCreate(&h_while, graph_multi_, 0u, 0u)) != cudaSuccess) {
        destroy_multi(); return ce;
      }
      if (use_df2_if) {
        if ((ce = cudaGraphConditionalHandleCreate(&h_dflash, graph_multi_, 1u, 0u)) != cudaSuccess) {
          destroy_multi(); return ce;
        }
      }

      // 1. Seed node in root graph
      cudaGraphNode_t n_seed = nullptr;
      {
        const WarpPdaCursor* a_cur = d_cursor_;
        WarpPdaRoundCtrl*    a_ctr = d_ctrl_;
        WarpPdaMultiCtrl*    a_mul = d_multi_ctrl_;
        WarpPdaCondHandle_t  a_hw  = h_while;
        void* args[] = {&a_cur, &a_ctr, &a_mul, &a_hw};
        cudaKernelNodeParams kp{};
        kp.func         = reinterpret_cast<void*>(k_warppda_while_seed);
        kp.gridDim      = dim3(1u, 1u, 1u);
        kp.blockDim     = dim3(32u, 1u, 1u);
        kp.kernelParams = args;
        ce = cudaGraphAddKernelNode(&n_seed, graph_multi_, nullptr, 0, &kp);
        if (ce != cudaSuccess) { destroy_multi(); return ce; }
      }

      // 2. WHILE(h_while) conditional node in root graph
      cudaGraphNode_t n_while    = nullptr;
      cudaGraph_t     while_body = nullptr;
      {
        cudaGraphNodeParams np{};
        np.type               = cudaGraphNodeTypeConditional;
        np.conditional.handle = h_while;
        np.conditional.type   = cudaGraphCondTypeWhile;
        np.conditional.size   = 1;
        ce = detail::graph_add_node_compat(&n_while, graph_multi_, &n_seed, 1, &np);
        if (ce != cudaSuccess) { destroy_multi(); return ce; }
        while_body = np.conditional.phGraph_out[0];
      }

      auto enqueue_post_seed_body = [&](cudaStream_t s) {
        plan_fn(p_args, s);
        verify_fn(v_args, s);
        const dim3 grid_v(static_cast<unsigned>(kVerifyCtasPerRow), static_cast<unsigned>(kGraphVerifyM));
        if (!is_sampled) {
          if (!cfg.fused_lm_produces_partials) {
            k_warppda_masked_argmax_m16_part<<<grid_v, 256u, 0, s>>>(
                d_plan_, d_tok_cls_, d_verify_logits_, cfg.vocab_size, d_greedy_partials_);
          }
          k_warppda_verify_and_commit_block<false><<<1u, 32u, 0, s>>>(
              d_table_, d_tok_cls_, d_ctrl_, d_plan_,
              d_greedy_partials_, nullptr, kVerifyCtasPerRow, cfg.vocab_size,
              d_cursor_, d_commit_pkt_, d_accepted_tree_indices_);
        } else {
          if (!cfg.fused_lm_produces_partials) {
            if (has_filter) {
              const dim3 grid_f(1u, static_cast<unsigned>(kGraphVerifyM));
              k_warppda_masked_filter_tau_m16<<<grid_f, 256u, 0, s>>>(
                  d_plan_, d_ctrl_, d_tok_cls_, d_verify_logits_, cfg.vocab_size, d_row_tau_key_);
            }
            k_warppda_masked_sample_m16_part<<<grid_v, 256u, 0, s>>>(
                d_plan_, d_ctrl_, d_tok_cls_, d_verify_logits_, cfg.vocab_size, d_sample_partials_,
                has_filter ? d_row_tau_key_ : nullptr);
          }
          k_warppda_verify_and_commit_block<true><<<1u, 32u, 0, s>>>(
              d_table_, d_tok_cls_, d_ctrl_, d_plan_,
              nullptr, d_sample_partials_, kVerifyCtasPerRow, cfg.vocab_size,
              d_cursor_, d_commit_pkt_, d_accepted_tree_indices_);
        }
        commit_fn(c_args, s);
        k_warppda_while_advance<<<1u, 32u, 0, s>>>(
            d_commit_pkt_, d_ctrl_, d_multi_ctrl_, d_multi_out_tokens_,
            cfg.d_cancel_active_bits, cfg.d_cancel_bits, cfg.d_cancel_gen, h_while);
      };

      cudaGraph_t cap_tmp = nullptr;
      if (use_df2_if) {
        // 3a. Capture SAM propose and/or Forced-Prefix DFlash-2 gate into while_body
        ce = cudaStreamBeginCaptureToGraph(
            cap_stream_, while_body, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal);
        if (ce != cudaSuccess) { destroy_multi(); return ce; }
        if (eff_sam) {
          sam_propose_fn(d_args, eff_fskip ? static_cast<WarpPdaCondHandle_t>(0) : h_dflash, cap_stream_);
        }
        if (eff_fskip) {
          k_warppda_gate_dflash_cond<<<1u, 32u, 0, cap_stream_>>>(
              d_table_, d_tok_cls_, d_cursor_, d_ctrl_,
              eff_sam ? d_sam_bypass_flag : nullptr,
              cfg.vocab_size, d_draft_len_, d_dflash_ran_, h_dflash);
        }
        ce = cudaStreamEndCapture(cap_stream_, &cap_tmp);
        if (ce != cudaSuccess) { destroy_multi(); return ce; }

        size_t n_sam_nodes = 0;
        ce = cudaGraphGetNodes(while_body, nullptr, &n_sam_nodes);
        if (ce != cudaSuccess || n_sam_nodes == 0 || n_sam_nodes > 16) {
          destroy_multi();
          return (ce != cudaSuccess) ? ce : cudaErrorUnknown;
        }
        cudaGraphNode_t sam_nodes[16]{};
        ce = cudaGraphGetNodes(while_body, sam_nodes, &n_sam_nodes);
        if (ce != cudaSuccess) { destroy_multi(); return ce; }

        // 3b. Conditional IF(h_dflash) skips 5L DFlash-2 on strong SAM hits AND >= m_cap-1 forced rounds!
        cudaGraphNode_t n_if_df2 = nullptr;
        cudaGraph_t     g_if_df2 = nullptr;
        {
          cudaGraphNodeParams np{};
          np.type               = cudaGraphNodeTypeConditional;
          np.conditional.handle = h_dflash;
          np.conditional.type   = cudaGraphCondTypeIf;
          np.conditional.size   = 1;
          ce = detail::graph_add_node_compat(&n_if_df2, while_body, sam_nodes, n_sam_nodes, &np);
          if (ce != cudaSuccess) { destroy_multi(); return ce; }
          g_if_df2 = np.conditional.phGraph_out[0];
        }
        ce = cudaStreamBeginCaptureToGraph(
            cap_stream_, g_if_df2, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal);
        if (ce != cudaSuccess) { destroy_multi(); return ce; }
        draft_fn(d_args, cap_stream_);
        ce = cudaStreamEndCapture(cap_stream_, &cap_tmp);
        if (ce != cudaSuccess) { destroy_multi(); return ce; }

        // 3c. Capture remaining body after IF(h_dflash)
        ce = cudaStreamBeginCaptureToGraph(
            cap_stream_, while_body, &n_if_df2, nullptr, 1, cudaStreamCaptureModeThreadLocal);
        if (ce != cudaSuccess) { destroy_multi(); return ce; }
        enqueue_post_seed_body(cap_stream_);
        ce = cudaStreamEndCapture(cap_stream_, &cap_tmp);
        if (ce != cudaSuccess) { destroy_multi(); return ce; }
      } else {
        ce = cudaStreamBeginCaptureToGraph(
            cap_stream_, while_body, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal);
        if (ce != cudaSuccess) { destroy_multi(); return ce; }
        if (cfg.enable_df2 && eff_k_df2 > 0) {
          draft_fn(d_args, cap_stream_);
        }
        enqueue_post_seed_body(cap_stream_);
        ce = cudaStreamEndCapture(cap_stream_, &cap_tmp);
        if (ce != cudaSuccess) { destroy_multi(); return ce; }
      }

      ce = cudaGraphInstantiate(&exec_multi_, graph_multi_, 0);
      if (ce != cudaSuccess) { destroy_multi(); return ce; }
      multi_graph_key_   = key;
      multi_graph_valid_ = true;
      stats_.graph_captures += 1ULL;
    }

    // Launch ENTIRE multi-round burst + SINGLE sync!
    ce = cudaGraphLaunch(exec_multi_, stream);
    if (ce != cudaSuccess) return ce;
    ce = cudaMemcpyAsync(
        h_multi_ctrl_pinned_, d_multi_ctrl_, sizeof(WarpPdaMultiCtrl), cudaMemcpyDeviceToHost, stream);
    if (ce != cudaSuccess) return ce;
    ce = cudaMemcpyAsync(
        h_multi_out_pinned_, d_multi_out_tokens_,
        static_cast<size_t>(eff_max_out) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    if (ce != cudaSuccess) return ce;
    ce = cudaStreamSynchronize(stream);
    if (ce != cudaSuccess) return ce;

    const WarpPdaMultiCtrl& mc = *h_multi_ctrl_pinned_;
    const int32_t n_comm = std::max<int32_t>(0, std::min<int32_t>(mc.total_committed, eff_max_out));
    for (int32_t i = 0; i < n_comm; ++i) {
      out_tokens[i] = h_multi_out_pinned_[i];
    }
    h_cursor_ = mc.final_cursor;
    if (mc.last_status == kStatusDesync) {
      desynced_ = true;
    }

    out_multi_pkt.rounds_executed      = mc.round_idx;
    out_multi_pkt.n_committed          = n_comm;
    out_multi_pkt.n_accepted           = mc.total_accepted;
    out_multi_pkt.prev_pos0            = mc.prev_pos0;
    out_multi_pkt.new_pos0             = mc.new_pos0;
    out_multi_pkt.committed_forced     = mc.total_forced;
    out_multi_pkt.committed_stochastic = mc.total_stochastic;
    out_multi_pkt.df2_accepted         = mc.total_df2_accepted;
    out_multi_pkt.df2_offered          = mc.total_df2_offered;
    out_multi_pkt.last_status          = mc.last_status;
    out_multi_pkt.hit_eos              = mc.hit_eos;
    out_multi_pkt.hit_accept           = mc.hit_accept;
    out_multi_pkt.stop_reason          = mc.stop_reason;
    out_multi_pkt.next_anchor_tok      = mc.next_anchor_tok;
    out_multi_pkt.next_cursor          = mc.final_cursor;

    const uint64_t rds = static_cast<uint64_t>(std::max<int32_t>(0, mc.round_idx));
    stats_.graph_replays     += rds;
    stats_.rounds            += rds;
    stats_.total_committed   += static_cast<uint64_t>(n_comm);
    stats_.forced_spliced    += static_cast<uint64_t>(mc.total_forced);
    stats_.stochastic_masked += static_cast<uint64_t>(mc.total_stochastic);
    stats_.df2_accepted      += static_cast<uint64_t>(mc.total_df2_accepted);
    stats_.df2_offered       += static_cast<uint64_t>(mc.total_df2_offered);
    return cudaSuccess;
#else
    return cudaErrorNotSupported;
#endif
  }

  // Execute up to `max_rounds` consecutive WarpPDA + DFlash-2 (+ optional SAM bypass) rounds!
  template <typename SamProposeFn, typename DraftFn, typename VerifyFn, typename CommitFn>
  cudaError_t step_multi_round(
      SamProposeFn&&                sam_propose_fn,
      bool                          use_sam_bypass,
      DraftFn&&                     draft_fn,
      VerifyFn&&                    verify_fn,
      CommitFn&&                    commit_fn,
      int32_t                       anchor_tok,
      int32_t                       pos0,
      int32_t                       max_rounds,
      const WarpPdaGraphStepConfig& cfg,
      cudaStream_t                  stream,
      int32_t*                      out_tokens,
      int32_t                       max_out_tokens,
      WarpPdaMultiCommitPacket&     out_multi_pkt) {
    return step_multi_round_ex(
        std::forward<SamProposeFn>(sam_propose_fn),
        use_sam_bypass,
        nullptr,
        std::forward<DraftFn>(draft_fn),
        WarpPdaDefaultPlanFn{},
        std::forward<VerifyFn>(verify_fn),
        std::forward<CommitFn>(commit_fn),
        anchor_tok, pos0, max_rounds, cfg, stream,
        out_tokens, max_out_tokens, out_multi_pkt);
  }

 private:
  bool                   initialized_      = false;
  bool                   desynced_         = false;
  bool                   graph_valid_      = false;
  bool                   multi_graph_valid_= false;
  WarpPdaGraphKey        graph_key_{};
  WarpPdaGraphKey        multi_graph_key_{};
  WarpPdaCursor          h_cursor_{};
  const WarpPdaTable*    h_table_mirror_   = nullptr;
  WarpPdaGraphStepStats  stats_{};

  // Borrowed or owned PDA / verify logits device pointers
  const WarpPdaTable*    d_table_          = nullptr;
  const uint8_t*         d_tok_cls_        = nullptr;
  WarpPdaCursor*         d_cursor_         = nullptr;
  float*                 d_verify_logits_  = nullptr;

  // Optional owned PDA buffers (populated only by bind_wire_payload)
  WarpPdaTable*          h_owned_table_    = nullptr;
  WarpPdaTable*          d_owned_table_    = nullptr;
  uint8_t*               d_owned_tok_cls_  = nullptr;
  WarpPdaCursor*         d_owned_cursor_   = nullptr;

  // Lightweight runner workspace (< 48 KiB VRAM total!)
  WarpPdaRoundCtrl*      d_ctrl_             = nullptr;
  WarpPdaRoundCtrl*      h_ctrl_pinned_      = nullptr;
  WarpPdaMultiCtrl*      d_multi_ctrl_       = nullptr;
  WarpPdaMultiCtrl*      h_multi_ctrl_pinned_= nullptr;
  int32_t*               d_multi_out_tokens_ = nullptr;
  int32_t*               h_multi_out_pinned_ = nullptr;
  WarpPdaGraphPlan*      d_plan_             = nullptr;
  int32_t*               d_verify_toks_      = nullptr;
  int32_t*               d_draft_toks_       = nullptr;
  int32_t*               d_draft_len_        = nullptr;
  int32_t*               d_cand_ids_         = nullptr;
  int32_t*               d_dflash_ran_       = nullptr;
  int32_t*               d_accepted_tree_indices_ = nullptr;
  uint32_t*              d_row_tau_key_      = nullptr;
  WarpPdaGreedyPartial*  d_greedy_partials_  = nullptr;
  WarpPdaSamplePartial*  d_sample_partials_  = nullptr;
  WarpPdaCommitPacket*   d_commit_pkt_       = nullptr;
  WarpPdaCommitPacket*   h_pkt_pinned_       = nullptr;
  cudaStream_t           cap_stream_         = nullptr;

  // Cached CUDA Graphs (Unified TP=1, Split TP=2/4, or Conditional WHILE Multi-Round TP=1)
  cudaGraph_t            graph_full_       = nullptr;
  cudaGraphExec_t        exec_full_        = nullptr;
  cudaGraph_t            graph_pre_        = nullptr;
  cudaGraphExec_t        exec_pre_         = nullptr;
  cudaGraph_t            graph_post_       = nullptr;
  cudaGraphExec_t        exec_post_        = nullptr;
  cudaGraph_t            graph_multi_      = nullptr;
  cudaGraphExec_t        exec_multi_       = nullptr;
};

// =============================================================================
// 10. Exact Host CPU Reference Simulator (Bit-Exact Parity Oracle!)
// =============================================================================

inline void cpu_reference_warppda_round(
    const WarpPdaWirePayload&     wire,
    WarpPdaCursor&                io_cursor,
    int32_t                       anchor_tok,
    int32_t                       pos0,
    const int32_t*                h_draft_toks,      // [k_df2] or nullptr
    int32_t                       k_df2,
    const float*                  h_verify_logits,   // [16, vocab_size] (indexed by verify slot)
    const WarpPdaGraphStepConfig& cfg,
    WarpPdaCommitPacket&          out_pkt,
    int32_t                       out_verify_toks_opt[kGraphVerifyM] = nullptr) {
  std::memset(&out_pkt, 0, sizeof(out_pkt));
  out_pkt.prev_pos0       = pos0;
  out_pkt.new_pos0        = pos0;
  out_pkt.next_anchor_tok = anchor_tok;
  out_pkt.next_cursor     = io_cursor;

  const int32_t V     = cfg.vocab_size;
  const int32_t m_cap = std::min<int32_t>({
      kGraphVerifyM, std::max<int32_t>(0, cfg.max_out_tokens), std::max<int32_t>(0, cfg.rem_ctx)
  });
  const int32_t eff_k = (cfg.enable_df2 && h_draft_toks != nullptr)
      ? std::max<int32_t>(0, std::min<int32_t>(k_df2, kGraphVerifyM))
      : 0;

  if (out_verify_toks_opt) {
    for (int i = 0; i < kGraphVerifyM; ++i) {
      out_verify_toks_opt[i] = detail::clamp_tok(anchor_tok, V);
    }
  }
  if (m_cap <= 0) {
    out_pkt.status = kStatusZeroCommit;
    return;
  }

  // Stage 1: Plan & splice (exact scalar mirror of k_warppda_plan_and_splice_block)
  int32_t  plan_toks[kGraphVerifyM];
  uint8_t  is_forced[kGraphVerifyM]{};
  uint32_t cls_masks[kGraphVerifyM][kClassMaskWords]{};
  uint8_t  cur_s = io_cursor.state;
  uint64_t cur_k = io_cursor.stack;
  int32_t  m = 0, df_cur = 0, has_bonus = 0, dead_at_start = 0, hit_acc = 0;

  for (int i = 0; i < kGraphVerifyM; ++i) plan_toks[i] = -1;

  while (m < m_cap) {
    uint32_t vcnt = 0u;
    int32_t  ftok = -1;
    pda_eval_state_scalar(wire.table, cur_s, cur_k, cls_masks[m], vcnt, ftok);
    if (vcnt == 0u) {
      if (cur_s == wire.table.accept_state && cur_k == 0ULL) hit_acc = 1;
      if (m == 0) dead_at_start = 1;
      break;
    }
    if (vcnt == 1u && ftok >= 0 && ftok < V) {
      uint16_t entry = (wire.table.state_fast_forced_tok[cur_s] == ftok)
          ? wire.table.state_fast_forced_entry[cur_s]
          : wire.table.trans[cur_s][wire.token_trans_cls[ftok]];
      if (!pda_apply_transition(entry, cur_s, cur_k, wire.table.ret_state_lut)) {
        if (m == 0) dead_at_start = 1;
        break;
      }
      plan_toks[m] = ftok;
      is_forced[m] = 1u;
      if (out_verify_toks_opt && m + 1 < kGraphVerifyM) out_verify_toks_opt[m + 1] = ftok;
      if (cfg.draft_index_mode == kDraftPositional) {
        df_cur = m + 1;
      } else if (cfg.draft_index_mode == kDraftAutoAlign) {
        if (h_draft_toks && df_cur < eff_k) {
          if (h_draft_toks[df_cur] == ftok) df_cur += 1;
          else if (df_cur + 1 < eff_k && h_draft_toks[df_cur + 1] == ftok) df_cur += 2;
          else if (df_cur == m) df_cur += 1;
        }
      }
      ++m;
    } else {
      const int32_t ridx = (cfg.draft_index_mode == kDraftPositional) ? m : df_cur;
      bool ok_d = false;
      int32_t vd = -1;
      uint16_t entry = pda_invalid_entry();
      if (h_draft_toks && ridx < eff_k) {
        vd = h_draft_toks[ridx];
        if (vd >= 0 && vd < V) {
          entry = wire.table.trans[cur_s][wire.token_trans_cls[vd]];
          ok_d = pda_can_transition(entry, cur_k, wire.table.ret_state_lut);
        }
      }
      if (!ok_d) {
        has_bonus = 1;
        break;
      }
      plan_toks[m] = vd;
      is_forced[m] = 0u;
      if (out_verify_toks_opt && m + 1 < kGraphVerifyM) out_verify_toks_opt[m + 1] = vd;
      pda_apply_transition(entry, cur_s, cur_k, wire.table.ret_state_lut);
      df_cur = ridx + 1;
      ++m;
    }
  }
  const int32_t plan_len     = m;
  const int32_t active_slots = plan_len + has_bonus;
  if (dead_at_start || active_slots <= 0) {
    out_pkt.status     = dead_at_start ? kStatusDeadState : kStatusZeroCommit;
    out_pkt.hit_accept = hit_acc;
    return;
  }

  // Stage 2: Masked verify + sequential commit (exact CPU oracle!)
  const bool   is_sampled = (cfg.temperature > 1.0e-5f);
  const double inv_t      = is_sampled ? (1.0 / static_cast<double>(cfg.temperature)) : 1.0;

  const WarpPdaCursor pre_cur = io_cursor;
  cur_s = pre_cur.state;
  cur_k = pre_cur.stack;

  int32_t n_comm = 0, n_for = 0, n_sto = 0, n_df2_acc = 0, n_df2_off = 0, hit_eos = 0;
  int32_t status = kStatusOk;
  const int32_t n_eos = (cfg.eos_ids && cfg.n_eos > 0) ? std::min<int32_t>(cfg.n_eos, kMaxEosIds) : 0;

  for (int32_t slot = 0; slot < active_slots; ++slot) {
    int32_t emit_tok = -1;
    bool stop_after  = false;

    if (is_forced[slot]) {
      emit_tok = plan_toks[slot];
    } else {
      const float* row = h_verify_logits + static_cast<size_t>(slot) * static_cast<size_t>(V);
      const int32_t d_tok = (slot < plan_len) ? plan_toks[slot] : -1;
      if (slot < plan_len) ++n_df2_off;

      if (!is_sampled) {
        uint32_t hv = 0u;
        float    bv = -INFINITY;
        int32_t  bi = -1;
        for (int32_t v = 0; v < V; ++v) {
          const uint8_t cls = wire.token_trans_cls[v];
          if (((cls_masks[slot][cls >> 5] >> (cls & 31)) & 1u) == 0u) continue;
          const float x = detail::sanitize_logit(row[v]);
          if (detail::greedy_better(1u, x, v, hv, bv, bi)) {
            hv = 1u; bv = x; bi = v;
          }
        }
        if (d_tok >= 0 && hv && bi == d_tok) {
          emit_tok = d_tok;
          ++n_df2_acc;
        } else {
          emit_tok   = hv ? bi : -1;
          stop_after = true;
        }
      } else {
        const float   eff_top_p = (cfg.top_p > 0.0f && cfg.top_p <= 1.0f) ? cfg.top_p : 1.0f;
        const float   eff_min_p = (cfg.min_p > 0.0f) ? ((cfg.min_p >= 1.0f) ? 1.0f : cfg.min_p) : 0.0f;
        const int32_t eff_top_k = (cfg.top_k > 0) ? cfg.top_k : 0;
        const bool    has_flt   = detail::has_sampling_filter(eff_top_p, eff_top_k, eff_min_p, V);

        uint32_t max_k = 0u, min_k = 0xFFFFFFFFu, valid_cnt = 0u;
        uint32_t tau_key = 0u;
        if (has_flt) {
          for (int32_t v = 0; v < V; ++v) {
            const uint8_t cls = wire.token_trans_cls[v];
            if (((cls_masks[slot][cls >> 5] >> (cls & 31)) & 1u) == 0u) continue;
            const float lg = detail::sanitize_logit(row[v]);
            if (!detail::is_finite_f32(lg)) continue;
            const uint32_t k = detail::float_to_ord_u32(lg);
            if (k > max_k) max_k = k;
            if (k < min_k) min_k = k;
            ++valid_cnt;
          }
          if (valid_cnt == 0u) {
            tau_key = 0xFFFFFFFFu;
          } else {
            tau_key = min_k;
            const double row_max = static_cast<double>(detail::ord_u32_to_float(max_k));
            if (eff_top_k > 0 && static_cast<uint32_t>(eff_top_k) < valid_cnt) {
              uint32_t lo = min_k, hi = max_k;
              while (lo < hi) {
                const uint32_t mid = lo + ((hi - lo + 1u) >> 1);
                uint32_t c = 0u;
                for (int32_t v = 0; v < V; ++v) {
                  const uint8_t cls = wire.token_trans_cls[v];
                  if (((cls_masks[slot][cls >> 5] >> (cls & 31)) & 1u) == 0u) continue;
                  const float lg = detail::sanitize_logit(row[v]);
                  if (detail::is_finite_f32(lg) && detail::float_to_ord_u32(lg) >= mid) ++c;
                }
                if (c >= static_cast<uint32_t>(eff_top_k)) lo = mid;
                else hi = mid - 1u;
              }
              tau_key = lo;
            }
            if (eff_min_p > 0.0f) {
              const uint32_t mp_key = detail::min_p_threshold_key(max_k, row_max, inv_t, eff_min_p);
              if (mp_key > tau_key) tau_key = mp_key;
            }
            if (eff_top_p > 0.0f && eff_top_p < 1.0f && tau_key < max_k) {
              double Z = 0.0;
              for (int32_t v = 0; v < V; ++v) {
                const uint8_t cls = wire.token_trans_cls[v];
                if (((cls_masks[slot][cls >> 5] >> (cls & 31)) & 1u) == 0u) continue;
                const float lg = detail::sanitize_logit(row[v]);
                if (!detail::is_finite_f32(lg) || detail::float_to_ord_u32(lg) < tau_key) continue;
                const double d = (static_cast<double>(lg) - row_max) * inv_t;
                if (d > -745.0) Z += std::exp(d);
              }
              if (Z > 0.0 && detail::is_finite_f64(Z)) {
                const double tgt = static_cast<double>(eff_top_p) * Z;
                uint32_t lo = tau_key, hi = max_k;
                while (lo < hi) {
                  const uint32_t mid = lo + ((hi - lo + 1u) >> 1);
                  double m = 0.0;
                  for (int32_t v = 0; v < V; ++v) {
                    const uint8_t cls = wire.token_trans_cls[v];
                    if (((cls_masks[slot][cls >> 5] >> (cls & 31)) & 1u) == 0u) continue;
                    const float lg = detail::sanitize_logit(row[v]);
                    if (!detail::is_finite_f32(lg) || detail::float_to_ord_u32(lg) < mid) continue;
                    const double d = (static_cast<double>(lg) - row_max) * inv_t;
                    if (d > -745.0) m += std::exp(d);
                  }
                  if (m >= tgt) lo = mid;
                  else hi = mid - 1u;
                }
                tau_key = lo;
              }
            }
          }
        }

        const float inv_tf = static_cast<float>(inv_t);
        double   max_s = -INFINITY, sum_e = 0.0;
        float    ga_s = -INFINITY, ge_s = -INFINITY;
        double   d_sc = -INFINITY;
        int32_t  ga_i = -1, ge_i = -1;
        uint32_t hv = 0u, df = 0u;
        for (int32_t v = 0; v < V; ++v) {
          const uint8_t cls = wire.token_trans_cls[v];
          if (((cls_masks[slot][cls >> 5] >> (cls & 31)) & 1u) == 0u) continue;
          const float lg = detail::sanitize_logit(row[v]);
          if (has_flt && (!detail::is_finite_f32(lg) || detail::float_to_ord_u32(lg) < tau_key)) {
            continue;
          }
          const double sc = static_cast<double>(lg) * inv_t;
          hv = 1u;
          detail::lse_combine_f64(max_s, sum_e, sc, detail::is_finite_f64(sc) ? 1.0 : 0.0);
          if (v == d_tok) { d_sc = sc; df = 1u; }
          const float er = detail::exp_race_score_f32(
              lg, inv_tf, cfg.rng_seed, static_cast<uint32_t>(pos0 + slot),
              static_cast<uint32_t>(v), kPhiloxTagExpRace);
          if (detail::race_better_f32(v, er, ga_i, ga_s)) { ga_i = v; ga_s = er; }
          if (v != d_tok && detail::race_better_f32(v, er, ge_i, ge_s)) { ge_i = v; ge_s = er; }
        }
        if (!hv) {
          emit_tok = -1; stop_after = true;
        } else if (d_tok < 0) {
          emit_tok = ga_i; stop_after = true;
        } else {
          double p_d = (df && detail::is_finite_f64(d_sc) && detail::is_finite_f64(max_s) && sum_e > 0.0)
              ? std::min<double>(1.0, std::exp(d_sc - max_s) / sum_e)
              : 0.0;
          const uint64_t u64 = glimmer_lm_unified::philox_u64(
              cfg.rng_seed, static_cast<uint32_t>(pos0 + slot), 0xFFFFFFFFu, kPhiloxTagAccept);
          const double u_acc = glimmer_lm_unified::u64_to_uniform_f64_53(u64);
          if (u_acc < p_d) {
            emit_tok = d_tok;
            ++n_df2_acc;
          } else {
            emit_tok   = (ge_i >= 0) ? ge_i : ga_i;
            stop_after = true;
          }
        }
      }
    }

    bool applied = false;
    if (emit_tok >= 0 && emit_tok < V && cur_s != kInvalidState) {
      uint16_t entry = (wire.table.state_fast_forced_tok[cur_s] == emit_tok)
          ? wire.table.state_fast_forced_entry[cur_s]
          : wire.table.trans[cur_s][wire.token_trans_cls[emit_tok]];
      applied = pda_apply_transition(entry, cur_s, cur_k, wire.table.ret_state_lut);
    }
    if (!applied) {
      status = kStatusDesync;
      break;
    }

    out_pkt.committed_tokens[n_comm++] = emit_tok;
    if (is_forced[slot]) ++n_for; else ++n_sto;
    for (int32_t e = 0; e < n_eos; ++e) {
      if (emit_tok == cfg.eos_ids[e]) { hit_eos = 1; break; }
    }
    if (hit_eos || stop_after) break;
  }

  if (status == kStatusDesync) {
    for (int32_t i = 0; i < n_comm; ++i) {
      out_pkt.committed_tokens[i] = 0;
    }
    n_comm = 0; n_for = 0; n_sto = 0; n_df2_acc = 0; n_df2_off = 0;
    cur_s = pre_cur.state; cur_k = pre_cur.stack; hit_eos = 0;
  }
  io_cursor.state = cur_s;
  io_cursor.stack = cur_k;

  out_pkt.n_committed          = n_comm;
  out_pkt.n_accepted           = (n_comm > 0) ? (n_comm - 1) : 0;
  out_pkt.prev_pos0            = pos0;
  out_pkt.new_pos0             = pos0 + n_comm;
  out_pkt.committed_forced     = n_for;
  out_pkt.committed_stochastic = n_sto;
  out_pkt.df2_accepted         = n_df2_acc;
  out_pkt.df2_offered          = n_df2_off;
  out_pkt.status               = (status == kStatusOk && n_comm == 0) ? kStatusZeroCommit : status;
  out_pkt.hit_eos              = hit_eos;
  out_pkt.hit_accept           = (cur_s == wire.table.accept_state && cur_k == 0ULL) ? 1 : 0;
  out_pkt.next_anchor_tok      = (n_comm > 0) ? out_pkt.committed_tokens[n_comm - 1] : anchor_tok;
  out_pkt.next_cursor          = io_cursor;
}
