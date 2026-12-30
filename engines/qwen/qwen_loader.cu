// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Domain 1: qwen_loader.cu — Repackers, engine cleanup, PLE lookup/prefetch,
// YaRN/RoPE setters, reset_state, Planar-P6 load_mode0_moe_experts, and init_engine.
// Note: pure-host PleIoRing / PleNvmeReader / CountMinSketch4 / LayerExpertCache /
// SuffixNgramCache methods live in standalone host TU qwen_loader_io.cu.
// Original strata_qwen38_flash.cu ranges: L1351-L1419, L10484-L11409, L34603-L39030.

#ifdef QWEN_FLASH_SEC_LOADER_REPACK
static inline void convert_q8_0_to_q4_0_blocks(const uint8_t* src, uint8_t* dst, int64_t n_blocks) {
  for (int64_t b = 0; b < n_blocks; ++b) {
    const uint8_t* sp = src + b * 34;
    uint8_t* dp = dst + b * 18;
    uint16_t d8_bits = 0;
    memcpy(&d8_bits, sp, 2);
    const float d8 = fp16_bits_to_fp32(d8_bits);
    const int8_t* q8 = reinterpret_cast<const int8_t*>(sp + 2);
    float amax = 0.0f;
    float vals[32];
    for (int i = 0; i < 32; ++i) {
      const float v = d8 * static_cast<float>(q8[i]);
      vals[i] = v;
      const float av = fabsf(v);
      if (av > amax) amax = av;
    }
    const float d4 = amax / 7.5f;
    const uint16_t d4_bits = fp32_to_fp16_bits(d4);
    const float d4_q = fp16_bits_to_fp32(d4_bits);
    const float id4 = (d4_q > 0.0f) ? (1.0f / d4_q) : 0.0f;
    memcpy(dp, &d4_bits, 2);
    for (int j = 0; j < 16; ++j) {
      int lo = static_cast<int>(rintf(vals[j] * id4)) + 8;
      int hi = static_cast<int>(rintf(vals[j + 16] * id4)) + 8;
      lo = std::max(0, std::min(15, lo));
      hi = std::max(0, std::min(15, hi));
      dp[2 + j] = static_cast<uint8_t>(lo | (hi << 4));
    }
  }
}

static inline void convert_bf16_to_q8p_rows(const uint16_t* src_bf16, uint8_t* dst_q8p, int32_t rows, int32_t cols) {
  const int32_t rb = q8p_row_bytes(cols);
  const int32_t sc_off = q8p_scale_off(cols);
  const int32_t nb = cols >> 5;
  for (int32_t r = 0; r < rows; ++r) {
    const uint16_t* srow = src_bf16 + static_cast<size_t>(r) * cols;
    uint8_t* drow = dst_q8p + static_cast<size_t>(r) * rb;
    memset(drow, 0, static_cast<size_t>(rb));
    int8_t* q8_row = reinterpret_cast<int8_t*>(drow);
    uint16_t* sc_row = reinterpret_cast<uint16_t*>(drow + sc_off);
    for (int32_t b = 0; b < nb; ++b) {
      const uint16_t* sp = srow + (b << 5);
      float vals[32];
      float amax = 0.0f;
      for (int i = 0; i < 32; ++i) {
        const uint32_t u = static_cast<uint32_t>(sp[i]) << 16;
        float v = 0.0f;
        memcpy(&v, &u, sizeof(v));
        vals[i] = v;
        const float av = fabsf(v);
        if (av > amax) amax = av;
      }
      const float d = amax / 127.0f;
      const uint16_t d_bits = fp32_to_fp16_bits(d);
      const float d_q = fp16_bits_to_fp32(d_bits);
      const float id = (d_q > 0.0f) ? (1.0f / d_q) : 0.0f;
      sc_row[b] = d_bits;
      int8_t* q8 = q8_row + (b << 5);
      for (int i = 0; i < 32; ++i) {
        int q = static_cast<int>(rintf(vals[i] * id));
        if (q < -127) q = -127;
        else if (q > 127) q = 127;
        q8[i] = static_cast<int8_t>(q);
      }
    }
  }
}

#endif  // QWEN_FLASH_SEC_LOADER_REPACK

#ifdef QWEN_FLASH_SEC_LOADER_METHODS
  ~Qwen38Engine() { cleanup(); }

  void cleanup() {
#ifdef STRATA_GPU
    // Signal any active GPU async grammar waiter to exit fail-closed before stream teardown.
    gm_rt.abort_for_teardown();
    if (stream) { (void)cudaStreamSynchronize(stream); }
    destroy_gm_runtime();
    if (decode_graph_b1_lm6_exec) { cudaGraphExecDestroy(decode_graph_b1_lm6_exec); decode_graph_b1_lm6_exec = nullptr; }
    if (decode_graph_b1_lm6) { cudaGraphDestroy(decode_graph_b1_lm6); decode_graph_b1_lm6 = nullptr; }
    graph_b1_lm6_captured = false;
    for (int m = 0; m <= kMaxVerifyM; ++m) {
      if (decode_graph_execs[m]) { cudaGraphExecDestroy(decode_graph_execs[m]); decode_graph_execs[m] = nullptr; }
      if (decode_graphs[m]) { cudaGraphDestroy(decode_graphs[m]); decode_graphs[m] = nullptr; }
      graph_captured[m] = false;
      if (rollback_graph_execs[m]) { cudaGraphExecDestroy(rollback_graph_execs[m]); rollback_graph_execs[m] = nullptr; }
      if (rollback_graphs[m]) { cudaGraphDestroy(rollback_graphs[m]); rollback_graphs[m] = nullptr; }
      rollback_captured[m] = false;
      if (mtp_kv_graph_execs[m]) { cudaGraphExecDestroy(mtp_kv_graph_execs[m]); mtp_kv_graph_execs[m] = nullptr; }
      if (mtp_kv_graphs[m]) { cudaGraphDestroy(mtp_kv_graphs[m]); mtp_kv_graphs[m] = nullptr; }
      mtp_kv_captured[m] = false;
      for (int a = 0; a <= kMaxVerifyM; ++a) {
        if (tree_decode_graph_execs[m][a]) { cudaGraphExecDestroy(tree_decode_graph_execs[m][a]); tree_decode_graph_execs[m][a] = nullptr; }
        if (tree_decode_graphs[m][a]) { cudaGraphDestroy(tree_decode_graphs[m][a]); tree_decode_graphs[m][a] = nullptr; }
        tree_decode_captured[m][a] = false;
      }
      for (int a = 0; a < 3; ++a) {
        if (tree_rb_graph_execs[m][a]) { cudaGraphExecDestroy(tree_rb_graph_execs[m][a]); tree_rb_graph_execs[m][a] = nullptr; }
        if (tree_rb_graphs[m][a]) { cudaGraphDestroy(tree_rb_graphs[m][a]); tree_rb_graphs[m][a] = nullptr; }
        tree_rb_captured[m][a] = false;
      }
    }
    for (int m = 0; m <= kMaxBatchSlots; ++m) {
      if (batch_graph_execs[m]) { cudaGraphExecDestroy(batch_graph_execs[m]); batch_graph_execs[m] = nullptr; }
      if (batch_graphs[m]) { cudaGraphDestroy(batch_graphs[m]); batch_graphs[m] = nullptr; }
      batch_graph_captured[m] = false;
      if (batch_graph_lm6_execs[m]) { cudaGraphExecDestroy(batch_graph_lm6_execs[m]); batch_graph_lm6_execs[m] = nullptr; }
      if (batch_graph_lm6[m]) { cudaGraphDestroy(batch_graph_lm6[m]); batch_graph_lm6[m] = nullptr; }
      batch_graph_lm6_captured[m] = false;
      for (int ep = 0; ep < kMaxLoopExtraPasses; ++ep) {
        if (loop_batch_graph_execs[ep][m]) { cudaGraphExecDestroy(loop_batch_graph_execs[ep][m]); loop_batch_graph_execs[ep][m] = nullptr; }
        if (loop_batch_graphs[ep][m])      { cudaGraphDestroy(loop_batch_graphs[ep][m]);          loop_batch_graphs[ep][m] = nullptr; }
        loop_batch_graph_captured[ep][m] = false;
      }
      if (batch_mtp_graph_execs[m]) { cudaGraphExecDestroy(batch_mtp_graph_execs[m]); batch_mtp_graph_execs[m] = nullptr; }
      if (batch_mtp_graphs[m]) { cudaGraphDestroy(batch_mtp_graphs[m]); batch_mtp_graphs[m] = nullptr; }
      batch_mtp_graph_captured[m] = false;
      if (batch_mtp_suf_kv_graph_execs[m]) { cudaGraphExecDestroy(batch_mtp_suf_kv_graph_execs[m]); batch_mtp_suf_kv_graph_execs[m] = nullptr; }
      if (batch_mtp_suf_kv_graphs[m]) { cudaGraphDestroy(batch_mtp_suf_kv_graphs[m]); batch_mtp_suf_kv_graphs[m] = nullptr; }
      batch_mtp_suf_kv_captured[m] = false;
      if (batch_rb_ragged_graph_execs[m]) { cudaGraphExecDestroy(batch_rb_ragged_graph_execs[m]); batch_rb_ragged_graph_execs[m] = nullptr; }
      if (batch_rb_ragged_graphs[m]) { cudaGraphDestroy(batch_rb_ragged_graphs[m]); batch_rb_ragged_graphs[m] = nullptr; }
      batch_rb_ragged_captured[m] = false;
      for (int k = 0; k <= kMaxBatchDraftK; ++k) {
        if (batch_mtp_chain_graph_execs[m][k]) { cudaGraphExecDestroy(batch_mtp_chain_graph_execs[m][k]); batch_mtp_chain_graph_execs[m][k] = nullptr; }
        if (batch_mtp_chain_graphs[m][k]) { cudaGraphDestroy(batch_mtp_chain_graphs[m][k]); batch_mtp_chain_graphs[m][k] = nullptr; }
        batch_mtp_chain_captured[m][k] = false;
        if (batch_mtp_chain_prob_graph_execs[m][k]) { cudaGraphExecDestroy(batch_mtp_chain_prob_graph_execs[m][k]); batch_mtp_chain_prob_graph_execs[m][k] = nullptr; }
        if (batch_mtp_chain_prob_graphs[m][k]) { cudaGraphDestroy(batch_mtp_chain_prob_graphs[m][k]); batch_mtp_chain_prob_graphs[m][k] = nullptr; }
        batch_mtp_chain_prob_captured[m][k] = false;
        if (batch_mtp_chain_spec_graph_execs[m][k]) { cudaGraphExecDestroy(batch_mtp_chain_spec_graph_execs[m][k]); batch_mtp_chain_spec_graph_execs[m][k] = nullptr; }
        if (batch_mtp_chain_spec_graphs[m][k]) { cudaGraphDestroy(batch_mtp_chain_spec_graphs[m][k]); batch_mtp_chain_spec_graphs[m][k] = nullptr; }
        batch_mtp_chain_spec_captured[m][k] = false;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
        batch_mtp_chain_prob_is_cond[m][k] = false;
#endif
      }
#ifdef STRATA_HIP_AMD
      for (int k = 0; k < 2; ++k) {
        if (batch_mtp_hip_step_prob_execs[m][k]) { cudaGraphExecDestroy(batch_mtp_hip_step_prob_execs[m][k]); batch_mtp_hip_step_prob_execs[m][k] = nullptr; }
        if (batch_mtp_hip_step_prob_graphs[m][k]) { cudaGraphDestroy(batch_mtp_hip_step_prob_graphs[m][k]); batch_mtp_hip_step_prob_graphs[m][k] = nullptr; }
        batch_mtp_hip_step_prob_captured[m][k] = false;
      }
      for (int k = 0; k < kMaxBatchDraftK; ++k) {
        if (batch_mtp_hip_step_spec_execs[m][k]) { cudaGraphExecDestroy(batch_mtp_hip_step_spec_execs[m][k]); batch_mtp_hip_step_spec_execs[m][k] = nullptr; }
        if (batch_mtp_hip_step_spec_graphs[m][k]) { cudaGraphDestroy(batch_mtp_hip_step_spec_graphs[m][k]); batch_mtp_hip_step_spec_graphs[m][k] = nullptr; }
        batch_mtp_hip_step_spec_captured[m][k] = false;
      }
#endif
      for (int s = 0; s <= kMaxBatchDraftK + 1; ++s) {
        if (batch_ver_graph_execs[m][s]) { cudaGraphExecDestroy(batch_ver_graph_execs[m][s]); batch_ver_graph_execs[m][s] = nullptr; }
        if (batch_ver_graphs[m][s]) { cudaGraphDestroy(batch_ver_graphs[m][s]); batch_ver_graphs[m][s] = nullptr; }
        batch_ver_graph_captured[m][s] = false;
        if (batch_rb_graph_execs[m][s]) { cudaGraphExecDestroy(batch_rb_graph_execs[m][s]); batch_rb_graph_execs[m][s] = nullptr; }
        if (batch_rb_graphs[m][s]) { cudaGraphDestroy(batch_rb_graphs[m][s]); batch_rb_graphs[m][s] = nullptr; }
        batch_rb_graph_captured[m][s] = false;
      }
    }
    for (auto& kv : batch_ver_ragged_graphs) {
      if (kv.second.second) cudaGraphExecDestroy(kv.second.second);
      if (kv.second.first) cudaGraphDestroy(kv.second.first);
    }
    batch_ver_ragged_graphs.clear();
    for (int k = 0; k < kMaxVerifyM; ++k) {
      if (mtp_chain_graph_execs[k]) { cudaGraphExecDestroy(mtp_chain_graph_execs[k]); mtp_chain_graph_execs[k] = nullptr; }
      if (mtp_chain_graphs[k]) { cudaGraphDestroy(mtp_chain_graphs[k]); mtp_chain_graphs[k] = nullptr; }
      mtp_chain_captured[k] = false;
      if (mtp_chain_prob_graph_execs[k]) { cudaGraphExecDestroy(mtp_chain_prob_graph_execs[k]); mtp_chain_prob_graph_execs[k] = nullptr; }
      if (mtp_chain_prob_graphs[k]) { cudaGraphDestroy(mtp_chain_prob_graphs[k]); mtp_chain_prob_graphs[k] = nullptr; }
      mtp_chain_prob_captured[k] = false;
      for (int a = 0; a < 3; ++a) {
        if (mtp_tree_graph_execs[k][a]) { cudaGraphExecDestroy(mtp_tree_graph_execs[k][a]); mtp_tree_graph_execs[k][a] = nullptr; }
        if (mtp_tree_graphs[k][a]) { cudaGraphDestroy(mtp_tree_graphs[k][a]); mtp_tree_graphs[k][a] = nullptr; }
        mtp_tree_captured[k][a] = false;
      }
    }
    for (int c = 0; c <= kMaxBatchVerM; ++c) {
      if (batch_mtp_kv_graph_execs[c]) { cudaGraphExecDestroy(batch_mtp_kv_graph_execs[c]); batch_mtp_kv_graph_execs[c] = nullptr; }
      if (batch_mtp_kv_graphs[c]) { cudaGraphDestroy(batch_mtp_kv_graphs[c]); batch_mtp_kv_graphs[c] = nullptr; }
      batch_mtp_kv_graph_captured[c] = false;
    }
    if (mtp_step_graph_exec) { cudaGraphExecDestroy(mtp_step_graph_exec); mtp_step_graph_exec = nullptr; }
    if (mtp_step_graph) { cudaGraphDestroy(mtp_step_graph); mtp_step_graph = nullptr; }
    mtp_graph_captured = false;
    for (auto& kv : prefill_graphs) {
      if (kv.second.second) cudaGraphExecDestroy(kv.second.second);
      if (kv.second.first) cudaGraphDestroy(kv.second.first);
    }
    prefill_graphs.clear();
    destroy_loop_graphs();

#ifndef STRATA_HIP_AMD
    if (promo_stream) cudaStreamSynchronize(promo_stream);
#endif
    for (auto& ec : expert_caches) {
      if (ec.pinned_arena_base) {
        if (ec.pinned_arena_cuda_alloc) {
          cudaFreeHost(ec.pinned_arena_base);
        } else {
          if (ec.pinned_arena_registered) cudaHostUnregister(ec.pinned_arena_base);
          free(ec.pinned_arena_base);
        }
        ec.pinned_arena_base = nullptr;
        ec.pinned_arena_registered = false;
        ec.pinned_arena_cuda_alloc = false;
      }
    }

    if (stream) cudaStreamSynchronize(stream);
    destroy_vmm_batch_sets();
    destroy_vmm_single_sets();
    vmm_pool.destroy();

    auto dfree = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    auto hfree = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
    free_vmm_weight_slab(vmm_backbone_slab, d_backbone);
    dfree(d_hc_up_soa);
    dfree(d_hc_down_mma);
    dfree(d_hc_up_mma);
    dfree(d_router_bf16_pool);
#if STRATA_ENABLE_DENSE_INT8_ENABLED
    dense_int8.cleanup();  // [W6-C]
#endif
#ifdef STRATA_HIP_AMD
    dfree(d_hip_hc_i4h);
    dfree(d_hip_router_q8);
    dfree(d_hip_router_i4h);
    dfree(d_hip_q8_prefill);
    dfree(d_hip_q8_prefill_qsa);
#endif
    dfree(d_lm_head_w2_draft);
    dfree(d_lm_head_w2_vmap);
    dfree(d_w2_in_shortlist);  // [W6-A]
    h_w2_in_shortlist.clear();  // [W6-A]
    dfree(d_lm_head_mtp_nvfp4);
    dfree(d_lm_head_mtp_short);
    dfree(d_mtp_draft_vocab_map);
    free_vmm_weight_slab(vmm_experts_slab, d_experts);
    dfree(d_experts_p6_meta);
    dfree(d_experts_p6_off);
    dfree(d_moe_down_input_scales);
    dfree(d_bypass_pool);
    free_vmm_weight_slab(vmm_mtp_weights_slab, d_mtp_weights);
    dfree(d_single_last_res_hc);
    dfree(d_state_buf);
    dfree(d_prof_stats);
    prof_stats_layers = 0;
    dfree(d_spline_meta);
    dfree(d_spline_buf);
    d_spline_direct = nullptr;
    d_spline_segs = nullptr;
    d_spline_hints = nullptr;
    d_spline_bl_l1 = nullptr;
    d_spline_flat_l1 = nullptr;
    dfree(d_slot_gate_ptrs);
    dfree(d_sub_k);
    dfree(d_b_ple_conv);
    dfree(d_b_gdn_conv);
    dfree(d_b_gdn_S);
    dfree(d_b_kv_k);
    dfree(d_b_kv_v);
    dfree(d_b_kv_k_h);
    dfree(d_b_kv_v_h);
    dfree(d_b_kv_k_f8);
    dfree(d_b_kv_v_f8);
    dfree(d_b_kv_ksc_f4);
    dfree(d_b_kv_vsc_f4);
    dfree(d_b_kv_ks_f8);
    dfree(d_b_kv_vs_f8);
    dfree(d_b_mtp_kv_k);
    dfree(d_b_mtp_kv_v);
    dfree(d_b_mtp_kv_k_h);
    dfree(d_b_mtp_kv_v_h);
    dfree(d_b_mtp_kv_k_f8);
    dfree(d_b_mtp_kv_v_f8);
    dfree(d_b_mtp_kv_ksc_f4);
    dfree(d_b_mtp_kv_vsc_f4);
    dfree(d_b_mtp_kv_ks_f8);
    dfree(d_b_mtp_kv_vs_f8);
    dfree(d_b_mtp_rin_last);
    dfree(d_b_ple_conv_bak);
    dfree(d_b_gdn_conv_bak);
    dfree(d_b_gdn_S_bak);
    dfree(d_b_gdn_S_buf_idx);
    dfree(d_b_gdn_pend_k);
    dfree(d_b_gdn_pend_v);
    dfree(d_b_gdn_pend_gb);
    dfree(d_b_gdn_pend_cnt);
    dfree(d_b_gdn_pend_bank);
    dfree(d_b_gdn_pend_alt);
    dfree(d_b_ver_ple_normc);
    dfree(d_b_ver_qkv);
    dfree(d_b_ver_qkv_act);
    dfree(d_b_ver_beta);
    dfree(d_b_ver_alpha);
    dfree(d_b_pos);
    dfree(d_b_slot_ids);
    dfree(d_b_m_acc);
    dfree(d_b_src_idx);
    dfree(d_b_tok_off);
    dfree(d_b_tok_bi);
    dfree(d_b_tok_s);
    dfree(d_yarn_factor);
    dfree(d_b_yarn_factor);
    dfree(d_single_loop_cd_omega);
    dfree(d_b_loop_cd_omega);
    hfree(h_yarn_pinned);
    hfree(h_b_yarn_pinned);
    hfree(h_single_loop_cd_omega_pinned);
    hfree(h_b_loop_cd_omega_pinned);
    hfree(h_b_pos_pinned);
    hfree(h_b_slot_ids_pinned);
    hfree(h_b_m_acc_pinned);
    hfree(h_b_src_idx_pinned);
    hfree(h_b_drafts_pinned);
    hfree(h_b_draft_probs_pinned);
    hfree(h_b_tok_off_pinned);
    hfree(h_b_tok_bi_pinned);
    hfree(h_b_tok_s_pinned);
    hfree(h_b_cu_toks_pinned);
    hfree(h_b_cu_pos_pinned);
    hfree(h_b_cu_slots_pinned);
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
    dfree(d_b_mtp_cond_ctl);
    hfree(h_b_mtp_cond_ctl);
#endif
    batch_async_tail_pending = false;
    batch_pool_cap = 0;
    hfree(h_ple_emb_pinned);
    hfree(h_ple_emb_pinned_next);
    dfree(d_wy_W_f16);
    dfree(d_wy_U_f16);
    dfree(d_wy_QK_f16);
    dfree(d_wy_S_hist_f16);
    dfree(d_wy_ginit);
    dfree(d_wy_gtail);
    dfree(d_qsa_weights);
    dfree(d_qsa_raw_k);
    dfree(d_qsa_blk_k);
    dfree(d_b_qsa_blk_k);
    dfree(d_b_qsa_raw_k);
    dfree(d_qsa_blk_k_l2);      // [LANE-D]
    dfree(d_b_qsa_blk_k_l2);    // [LANE-D]
    dfree(d_b_qsa_blk_k_f8);    // [LANE-D]
    dfree(d_qsa_l2_keep_mask);  // [LANE-D]
    dfree(d_qsa_qk);
    dfree(d_qsa_qrot);
    dfree(d_qsa_scores_u);
    dfree(d_qsa_sel_blks);
    dfree(d_qsa_n_sel);
    dfree(d_qsa_guide_sel_blks);
    dfree(d_qsa_guide_n_sel);
    dfree(d_mtp_qsa_sel_blks);
    dfree(d_mtp_qsa_n_sel);
    dfree(d_mtp_qsa_tail0);
    dfree(d_b_mtp_qsa_sel_blks);
    dfree(d_b_mtp_qsa_n_sel);
    dfree(d_b_mtp_qsa_tail0);
    dfree(d_w3_moe_scratch);
    dfree(d_w3_scratch_s2);
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD)
    photon.destroy();
#if STRATA_ENABLE_LOOPD_ENABLED
    loopd_lora.destroy();  // [LANE-F]
#endif
#endif
    d_w3_xq = nullptr; d_w3_xs = nullptr; d_w3_hq = nullptr; d_w3_hs = nullptr;
    dfree(d_union_cand_ids);
    dfree(d_union_cand_p);
    dfree(d_union_top10_sum);
    dfree(d_w2_s1_val);
    dfree(d_w2_s1_idx);
    dfree(d_w2_top16_ids);
    dfree(d_w2_top16_logits);
    dfree(d_mtp_q_ids_chain);
    dfree(d_mtp_q_probs_chain);
    dfree(d_mtp_draft_q_chain);
    // [W6-A] Free fixed-address DynCtx buffers
    dfree(d_df2_dyn_ctx_ids);
    dfree(d_df2_dyn_ctx_cnt);
    dfree(d_df2_dyn_ctx_cursor);
    dfree(d_df2_dyn_ctx_stage);
    dfree(d_df2_dyn_ctx_stage_cnt);
    dfree(d_df2_dyn_ctx_stage_sid);
    hfree(h_df2_dyn_ctx_ids_pinned);
    hfree(h_df2_dyn_ctx_meta_pinned);
    hfree(h_df2_dyn_ctx_append_pinned);
    hfree(h_df2_dyn_ctx_append_cnt_pinned);
    hfree(h_df2_dyn_ctx_append_sid_pinned);
    hfree(h_df2_dyn_ctx_anc_pinned);
    hfree(h_df2_dyn_ctx_anc_sid_pinned);
    // [W7-A] Free fixed-address per-slot GPU suffix history ring buffers
    dfree(d_sdl_hist_toks);
    dfree(d_sdl_hist_len);
    dfree(d_sdl_hist_stage);
    hfree(h_sdl_hist_toks_pinned);
    hfree(h_sdl_hist_len_pinned);
    hfree(h_sdl_hist_step_pinned);
    dfree(d_slot_spec_params);
    dfree(d_ver_row_draft_tok);
    dfree(d_ver_row_draft_q);
    dfree(d_ver_row_q_ids);
    dfree(d_ver_row_q_probs);
    dfree(d_ver_accepted);
    dfree(d_ver_corr_tok);
    dfree(d_ver_noeos_tok);
    dfree(d_ver_p_ids);
    dfree(d_ver_p_probs);
    dfree(d_ver_p_nkeep);
    dfree(d_flm_val); dfree(d_flm_val2); dfree(d_flm_idx); dfree(d_flm_ne_val); dfree(d_flm_ne_idx); dfree(d_flm_margin);
    dfree(d_ver_p1_max_l); dfree(d_ver_p1_argmax); dfree(d_ver_p1_noeos);
    dfree(d_ver_p2_part_z); dfree(d_ver_p2_filt_cnt); dfree(d_ver_p2_filt_l); dfree(d_ver_p2_filt_i);
    dfree(d_tree_alt_ctrl);
    hfree(h_tree_alt_ctrl_pinned);
    dfree(d_grammar_bitmaps);
    dfree(d_mrope_pos);
    d_mrope_pos_cur = nullptr;
    dfree(d_single_rope_delta);
    dfree(d_b_rope_delta);
    dfree(d_vis_embeds);
    dfree(d_vis_tok_idx);
    dfree(d_vis_embeds_mtp);
    dfree(d_vis_tok_idx_mtp);
    hfree(h_single_rope_delta_pinned);
    hfree(h_b_rope_delta_pinned);
    vision_vit.cleanup();
    hfree(h_slot_spec_params);
    hfree(h_ver_row_draft_tok);
    hfree(h_ver_row_draft_q);
    hfree(h_ver_row_q_ids);
    hfree(h_ver_row_q_probs);
    hfree(h_ver_accepted);
    hfree(h_ver_corr_tok);
    hfree(h_ver_noeos_tok);
    hfree(h_ver_p_ids);
    hfree(h_ver_p_probs);
    hfree(h_ver_p_nkeep);
    hfree(h_mtp_draft_q_pinned);
    hfree(h_mtp_q_ids_pinned);
    hfree(h_mtp_q_probs_pinned);
    hfree(h_step_toks_pinned);
    hfree(h_step_pos_pinned);
    hfree(h_next_toks_pinned);
    hfree(h_top1_prob_pinned);
    hfree(h_sel_ids_pinned);
    hfree(h_qsa_mon_u16);
    df2.cleanup();
    // [LANE-C] 2E
    l20_probe.cleanup();
#if defined(__CUDACC__) && !defined(STRATA_HIP_AMD)
    mix1_tc_ws.release();
    mix1_moe_pack.release();
    sbm_ws.release();
    sbm_pack.release();
#endif
#ifdef STRATA_GPU
    lm_cert_sketch.destroy();
    dfree(d_hd_sparsity_tel);
    target_lm_shortlist.destroy();
    hyperlmhead_rt.destroy();
    if (hd_short_fb_cap_stream != nullptr) {
      cudaStreamDestroy(hd_short_fb_cap_stream);
      hd_short_fb_cap_stream = nullptr;
    }
    lm_head_target_short = RawMatrixDesc{};
    hd_spec_rt.destroy();
    orbital_c2c.destroy();
#endif
    loop_cond_pool.destroy(stream);
    loop_cond_failed_keys.clear();
    loop_cond_ctrl.destroy();
    loop_pack.cleanup();
    hfree(h_slot_ptrs_pinned);
    hfree(h_sub_k_pinned);
    hfree(h_grp_meta_pinned);
    hfree(h_miss_stage_pinned);
    if (ev_router_done) { cudaEventDestroy(ev_router_done); ev_router_done = nullptr; }
    if (ev_sel_d2h_done) { cudaEventDestroy(ev_sel_d2h_done); ev_sel_d2h_done = nullptr; }
    if (ev_miss_dma_done) { cudaEventDestroy(ev_miss_dma_done); ev_miss_dma_done = nullptr; }
    for (int i = 0; i < kMaxOverlapEvents; ++i) {
      if (ev_router_done_l[i]) { cudaEventDestroy(ev_router_done_l[i]); ev_router_done_l[i] = nullptr; }
      if (ev_miss_dma_done_l[i]) { cudaEventDestroy(ev_miss_dma_done_l[i]); ev_miss_dma_done_l[i] = nullptr; }
      if (ev_gdn_fork_l[i]) { cudaEventDestroy(ev_gdn_fork_l[i]); ev_gdn_fork_l[i] = nullptr; }
      if (ev_gdn_ba_l[i]) { cudaEventDestroy(ev_gdn_ba_l[i]); ev_gdn_ba_l[i] = nullptr; }
      if (ev_gdn_z_l[i]) { cudaEventDestroy(ev_gdn_z_l[i]); ev_gdn_z_l[i] = nullptr; }
    }
    for (int i = 0; i < 16; ++i) {
      if (ev_miss_dma_k[i]) { cudaEventDestroy(ev_miss_dma_k[i]); ev_miss_dma_k[i] = nullptr; }
    }
#ifndef STRATA_HIP_AMD
    for (int i = 0; i < kMaxOverlapEvents; ++i) {
      if (ev_promo_done_l[i]) { cudaEventDestroy(ev_promo_done_l[i]); ev_promo_done_l[i] = nullptr; }
      cpu_promo_pending[i].count = 0;
    }
    if (promo_stream) { cudaStreamDestroy(promo_stream); promo_stream = nullptr; }
    hfree(h_sel_weights_pinned);
    hfree(h_cpu_moe_x_pinned);
    hfree(h_cpu_moe_out_pinned);
    hfree(h_cpu_miss_mask_pinned);
    dfree(d_cpu_moe_out);
    dfree(d_cpu_miss_mask);
    cpu_moe_enabled = false;
    cpu_moe_cap_m = 0;
#endif
    if (cublas_lt) { cublasLtDestroy(cublas_lt); cublas_lt = nullptr; }
    if (cublas) { cublasDestroy(cublas); cublas = nullptr; }
    if (ev_df2_ovl_done) { cudaEventDestroy(ev_df2_ovl_done); ev_df2_ovl_done = nullptr; }
    if (ev_df2_preproj_done) { cudaEventDestroy(ev_df2_preproj_done); ev_df2_preproj_done = nullptr; }
    if (ev_df2_tap_ready) { cudaEventDestroy(ev_df2_tap_ready); ev_df2_tap_ready = nullptr; }
    dfree(d_ckpt_zero64);
    // Destroy lossless KV codec workspace (and any Green Context codec stream) BEFORE primary stream teardown.
    kv_codec.destroy();
#if defined(__CUDACC__) && !defined(STRATA_HIP_AMD)
    if (sm_quota_partitioner.active) {
      stream = nullptr;
      if (df2_proj_stream) { cudaStreamDestroy(df2_proj_stream); df2_proj_stream = nullptr; }
      if (copy_stream) { cudaStreamDestroy(copy_stream); copy_stream = nullptr; }
      sm_quota_partitioner.destroy();
      strata_qwen_set_sm_quota_override(0);
    } else
#endif
#if defined(__CUDACC__) && !defined(STRATA_HIP_AMD) && STRATA_ENABLE_GREEN_CTX_ENABLED
    if (galaxy_green_ctx.active) {
      // [Galaxy G1.3] GreenCtxPartitioner owns primary_stream (`stream`) and aux_stream (`df2_proj_stream`)
      // and destroys them BEFORE cuGreenCtxDestroy per CUDA 13.0 ordering rules.
      df2_proj_stream = nullptr;
      stream = nullptr;
      if (copy_stream) { cudaStreamDestroy(copy_stream); copy_stream = nullptr; }
      galaxy_green_ctx.destroy();
    } else {
      if (df2_proj_stream) { cudaStreamDestroy(df2_proj_stream); df2_proj_stream = nullptr; }
      if (copy_stream) { cudaStreamDestroy(copy_stream); copy_stream = nullptr; }
      if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
    }
#else
    if (df2_proj_stream) { cudaStreamDestroy(df2_proj_stream); df2_proj_stream = nullptr; }
    if (copy_stream) { cudaStreamDestroy(copy_stream); copy_stream = nullptr; }
    if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
#endif
    // [LANE-B] Destroy optional CUDA Green Contexts AFTER bound streams are destroyed
    green_ctx.destroy();
#endif
    kv_codec.destroy();
#if STRATA_ENABLE_DENSE_INT8_ENABLED
    dense_int8.cleanup();  // [W6-C]
#endif
    prefix_snapshots.clear();
    slot_tok_hists.clear();
    cpu_slots.clear();
    cpu_slot_cap = 0;
    ple_nvme.close_all();
    for (auto& s : shards) s.close();
    shards.clear();
  }

  const uint8_t* host_ptr_of(const TensorSpec& ts) const {
    if (ts.shard_idx < 0 || ts.shard_idx >= static_cast<int32_t>(shards.size())) return nullptr;
    return shards[static_cast<size_t>(ts.shard_idx)].ptr + ts.file_offset;
  }

  inline void peek_ple_rows_hist(int32_t tok, const std::vector<int32_t>& hist, uint64_t* out_rows) const {
    const int n_gram = cfg.ple_ngram_size;
    const int per_gram = cfg.ple_heads_per_ngram;
    const int64_t eos = cfg.ple_eos_token_id;
    int64_t ctx[8];
    ctx[0] = static_cast<int64_t>(tok);
    bool cut = false;
    const int hist_len = static_cast<int>(hist.size());
    for (int s = 1; s < n_gram; ++s) {
      const int32_t prev_t = (cut || hist_len < s) ? -1 : hist[static_cast<size_t>(hist_len - s)];
      cut = cut || (prev_t < 0) || (prev_t == eos);
      ctx[s] = cut ? eos : static_cast<int64_t>(prev_t);
    }
    for (int n = 2; n <= n_gram; ++n) {
      uint64_t mixed = static_cast<uint64_t>(ctx[0]) * cfg.ple_multipliers[0];
      for (int j = 1; j < n; ++j) {
        mixed ^= static_cast<uint64_t>(ctx[j]) * cfg.ple_multipliers[j];
      }
      const int base = (n - 2) * per_gram;
      for (int g = 0; g < per_gram; ++g) {
        const int h_i = base + g;
        out_rows[h_i] = (mixed % static_cast<uint64_t>(cfg.ple_head_vocab_sizes[h_i])) +
                        static_cast<uint64_t>(cfg.ple_head_offsets[h_i]);
      }
    }
  }

  // V12.7 Overlap B anchor PLE lookups into ple_nvme.cache while Step-1 GPU drafting runs (non-mutating!)
  void prefetch_ple_batch_anchors(int32_t B, const int32_t* slot_ids, const int32_t* cur_toks) {
    if (cfg.ple_layer_id < 0 || !ple_io_nvme || !ple_nvme.active || !ple_nvme.cache || B <= 0) return;
    const int n_heads = cfg.ple_n_heads;
    uint64_t rows[32];
    std::vector<PleNvmeReader::MissItem> misses;
    misses.reserve(static_cast<size_t>(B) * static_cast<size_t>(n_heads));
    for (int32_t b = 0; b < B; ++b) {
      const int32_t sid = slot_ids[b];
      if (sid < 0 || static_cast<size_t>(sid) >= slot_tok_hists.size()) continue;
      peek_ple_rows_hist(cur_toks[b], slot_tok_hists[static_cast<size_t>(sid)], rows);
      for (int h_i = 0; h_i < n_heads; ++h_i) {
        const uint64_t row = rows[h_i];
        const size_t sl = ple_nvme.slot_of(row);
        if (ple_nvme.cache[sl].key_p1 != row + 1) {
          misses.push_back(PleNvmeReader::MissItem{row, nullptr, sl});
        }
      }
    }
    if (!misses.empty()) {
      ple_nvme.fetch_misses(misses);
    }
  }

  inline void compute_ple_rows_hist(int32_t tok, std::vector<int32_t>& hist, uint64_t* out_rows) const {
    const int n_gram = cfg.ple_ngram_size;
    const int per_gram = cfg.ple_heads_per_ngram;
    const int64_t eos = cfg.ple_eos_token_id;
    int64_t ctx[8];
    ctx[0] = static_cast<int64_t>(tok);
    bool cut = false;
    const int hist_len = static_cast<int>(hist.size());
    for (int s = 1; s < n_gram; ++s) {
      const int32_t prev_t = (cut || hist_len < s) ? -1 : hist[static_cast<size_t>(hist_len - s)];
      cut = cut || (prev_t < 0) || (prev_t == eos);
      ctx[s] = cut ? eos : static_cast<int64_t>(prev_t);
    }
    hist.push_back(tok);
    for (int n = 2; n <= n_gram; ++n) {
      uint64_t mixed = static_cast<uint64_t>(ctx[0]) * cfg.ple_multipliers[0];
      for (int j = 1; j < n; ++j) {
        mixed ^= static_cast<uint64_t>(ctx[j]) * cfg.ple_multipliers[j];
      }
      const int base = (n - 2) * per_gram;
      for (int g = 0; g < per_gram; ++g) {
        const int h_i = base + g;
        out_rows[h_i] = (mixed % static_cast<uint64_t>(cfg.ple_head_vocab_sizes[h_i])) +
                        static_cast<uint64_t>(cfg.ple_head_offsets[h_i]);
      }
    }
  }

  void lookup_ple_batch_hist(const int32_t* toks, int32_t M, std::vector<int32_t>& hist, float* dst) {
    if (cfg.ple_layer_id < 0 || M <= 0) return;
    if (!ple_io_nvme && !ple_host_ptr) return;
    if (ple_io_nvme && !ple_nvme.active) return;
    const auto t0 = std::chrono::steady_clock::now();
    const int n_heads = cfg.ple_n_heads;
    const int hd = cfg.ple_head_dim;
    const int ple_dim = n_heads * hd;
    uint64_t rows[32];

    if (!ple_io_nvme) {
      if (M >= 256) {
        std::vector<uint64_t> all_rows(static_cast<size_t>(M) * static_cast<size_t>(n_heads));
        for (int32_t m = 0; m < M; ++m) {
          compute_ple_rows_hist(toks[m], hist, &all_rows[static_cast<size_t>(m) * n_heads]);
        }
        const unsigned hw = std::thread::hardware_concurrency();
        const int n_thr = std::max(1, std::min<int>(16, hw > 0 ? static_cast<int>(hw) : 8));
        if (n_thr > 1) {
          std::vector<std::thread> workers;
          workers.reserve(static_cast<size_t>(n_thr - 1));
          const int32_t chunk = (M + n_thr - 1) / n_thr;
          auto run_range = [&](int32_t m0, int32_t m1) {
            for (int32_t m = m0; m < m1; ++m) {
              const uint64_t* rm = &all_rows[static_cast<size_t>(m) * n_heads];
              float* d_m = dst + static_cast<size_t>(m) * ple_dim;
              for (int h_i = 0; h_i < n_heads; ++h_i) {
                cpu_dequant_row(ple_qtype,
                                ple_host_ptr + static_cast<size_t>(rm[h_i]) * ple_row_bytes,
                                d_m + h_i * hd, hd);
              }
            }
          };
          for (int t = 1; t < n_thr; ++t) {
            const int32_t m0 = t * chunk;
            if (m0 >= M) break;
            const int32_t m1 = std::min(M, m0 + chunk);
            workers.emplace_back(run_range, m0, m1);
          }
          run_range(0, std::min(M, chunk));
          for (auto& w : workers) w.join();
        } else {
          for (int32_t m = 0; m < M; ++m) {
            const uint64_t* rm = &all_rows[static_cast<size_t>(m) * n_heads];
            float* d_m = dst + static_cast<size_t>(m) * ple_dim;
            for (int h_i = 0; h_i < n_heads; ++h_i) {
              cpu_dequant_row(ple_qtype,
                              ple_host_ptr + static_cast<size_t>(rm[h_i]) * ple_row_bytes,
                              d_m + h_i * hd, hd);
            }
          }
        }
      } else {
        for (int32_t m = 0; m < M; ++m) {
          compute_ple_rows_hist(toks[m], hist, rows);
          float* d_m = dst + static_cast<size_t>(m) * ple_dim;
          for (int h_i = 0; h_i < n_heads; ++h_i) {
            cpu_dequant_row(ple_qtype,
                            ple_host_ptr + static_cast<size_t>(rows[h_i]) * ple_row_bytes,
                            d_m + h_i * hd, hd);
          }
        }
      }
    } else {
      std::vector<PleNvmeReader::MissItem> misses;
      misses.reserve(static_cast<size_t>(M) * static_cast<size_t>(n_heads));
      for (int32_t m = 0; m < M; ++m) {
        compute_ple_rows_hist(toks[m], hist, rows);
        float* d_m = dst + static_cast<size_t>(m) * ple_dim;
        for (int h_i = 0; h_i < n_heads; ++h_i) {
          const uint64_t row = rows[h_i];
          float* dh = d_m + h_i * hd;
          if (ple_nvme.cache) {
            const size_t sl = ple_nvme.slot_of(row);
            if (ple_nvme.cache[sl].key_p1 == row + 1) {
              cpu_dequant_row(ple_qtype, ple_nvme.cache[sl].data, dh, hd);
              ple_nvme.cache_hits += 1;
              continue;
            }
            misses.push_back(PleNvmeReader::MissItem{row, dh, sl});
          } else {
            misses.push_back(PleNvmeReader::MissItem{row, dh, 0});
          }
        }
      }
      ple_nvme.fetch_misses(misses);
    }
    const auto t1 = std::chrono::steady_clock::now();
    stats.ple_lookup_us_sum += std::chrono::duration<double, std::micro>(t1 - t0).count();
    stats.ple_lookups += static_cast<uint64_t>(M);
  }

  void lookup_ple_batch_slots(int32_t B, int32_t S, const int32_t* slot_ids, const int32_t* toks_bs, float* dst) {
    if (cfg.ple_layer_id < 0 || B <= 0 || S <= 0) return;
    if (!ple_io_nvme && !ple_host_ptr) return;
    if (ple_io_nvme && !ple_nvme.active) return;
    const auto t0 = std::chrono::steady_clock::now();
    const int n_heads = cfg.ple_n_heads;
    const int hd = cfg.ple_head_dim;
    const int ple_dim = n_heads * hd;
    uint64_t rows[32];

    if (!ple_io_nvme) {
      for (int32_t b = 0; b < B; ++b) {
        auto& hist = slot_tok_hists[static_cast<size_t>(slot_ids[b])];
        for (int32_t s = 0; s < S; ++s) {
          compute_ple_rows_hist(toks_bs[b * S + s], hist, rows);
          float* d_m = dst + static_cast<size_t>(b * S + s) * ple_dim;
          for (int h_i = 0; h_i < n_heads; ++h_i) {
            cpu_dequant_row(ple_qtype,
                            ple_host_ptr + static_cast<size_t>(rows[h_i]) * ple_row_bytes,
                            d_m + h_i * hd, hd);
          }
        }
      }
    } else {
      std::vector<PleNvmeReader::MissItem> misses;
      misses.reserve(static_cast<size_t>(B * S) * static_cast<size_t>(n_heads));
      for (int32_t b = 0; b < B; ++b) {
        auto& hist = slot_tok_hists[static_cast<size_t>(slot_ids[b])];
        for (int32_t s = 0; s < S; ++s) {
          compute_ple_rows_hist(toks_bs[b * S + s], hist, rows);
          float* d_m = dst + static_cast<size_t>(b * S + s) * ple_dim;
          for (int h_i = 0; h_i < n_heads; ++h_i) {
            const uint64_t row = rows[h_i];
            float* dh = d_m + h_i * hd;
            if (ple_nvme.cache) {
              const size_t sl = ple_nvme.slot_of(row);
              if (ple_nvme.cache[sl].key_p1 == row + 1) {
                cpu_dequant_row(ple_qtype, ple_nvme.cache[sl].data, dh, hd);
                ple_nvme.cache_hits += 1;
                continue;
              }
              misses.push_back(PleNvmeReader::MissItem{row, dh, sl});
            } else {
              misses.push_back(PleNvmeReader::MissItem{row, dh, 0});
            }
          }
        }
      }
      ple_nvme.fetch_misses(misses);
    }
    const auto t1 = std::chrono::steady_clock::now();
    stats.ple_lookup_us_sum += std::chrono::duration<double, std::micro>(t1 - t0).count();
    stats.ple_lookups += static_cast<uint64_t>(B * S);
  }

  void lookup_ple_batch_slots_ragged(int32_t B, const int32_t* tok_off, const int32_t* slot_ids,
                                     const int32_t* toks_flat, float* dst) {
    if (cfg.ple_layer_id < 0 || B <= 0 || !tok_off) return;
    const int32_t M_eff = tok_off[B];
    if (M_eff <= 0) return;
    if (!ple_io_nvme && !ple_host_ptr) return;
    if (ple_io_nvme && !ple_nvme.active) return;
    const auto t0 = std::chrono::steady_clock::now();
    const int n_heads = cfg.ple_n_heads;
    const int hd = cfg.ple_head_dim;
    const int ple_dim = n_heads * hd;
    uint64_t rows[32];

    if (!ple_io_nvme) {
      for (int32_t b = 0; b < B; ++b) {
        auto& hist = slot_tok_hists[static_cast<size_t>(slot_ids[b])];
        for (int32_t m = tok_off[b]; m < tok_off[b + 1]; ++m) {
          compute_ple_rows_hist(toks_flat[m], hist, rows);
          float* d_m = dst + static_cast<size_t>(m) * ple_dim;
          for (int h_i = 0; h_i < n_heads; ++h_i) {
            cpu_dequant_row(ple_qtype,
                            ple_host_ptr + static_cast<size_t>(rows[h_i]) * ple_row_bytes,
                            d_m + h_i * hd, hd);
          }
        }
      }
    } else {
      std::vector<PleNvmeReader::MissItem> misses;
      misses.reserve(static_cast<size_t>(M_eff) * static_cast<size_t>(n_heads));
      for (int32_t b = 0; b < B; ++b) {
        auto& hist = slot_tok_hists[static_cast<size_t>(slot_ids[b])];
        for (int32_t m = tok_off[b]; m < tok_off[b + 1]; ++m) {
          compute_ple_rows_hist(toks_flat[m], hist, rows);
          float* d_m = dst + static_cast<size_t>(m) * ple_dim;
          for (int h_i = 0; h_i < n_heads; ++h_i) {
            const uint64_t row = rows[h_i];
            float* dh = d_m + h_i * hd;
            if (ple_nvme.cache) {
              const size_t sl = ple_nvme.slot_of(row);
              if (ple_nvme.cache[sl].key_p1 == row + 1) {
                cpu_dequant_row(ple_qtype, ple_nvme.cache[sl].data, dh, hd);
                ple_nvme.cache_hits += 1;
                continue;
              }
              misses.push_back(PleNvmeReader::MissItem{row, dh, sl});
            } else {
              misses.push_back(PleNvmeReader::MissItem{row, dh, 0});
            }
          }
        }
      }
      ple_nvme.fetch_misses(misses);
    }
    const auto t1 = std::chrono::steady_clock::now();
    stats.ple_lookup_us_sum += std::chrono::duration<double, std::micro>(t1 - t0).count();
    stats.ple_lookups += static_cast<uint64_t>(M_eff);
  }

  void lookup_ple_host_ram_hist(int32_t tok, std::vector<int32_t>& hist, float* dst) {
    lookup_ple_batch_hist(&tok, 1, hist, dst);
  }

  void lookup_ple_host_ram(int32_t tok, float* dst) {
    lookup_ple_batch_hist(&tok, 1, tok_hist, dst);
  }

  float compute_yarn_for_len(int32_t need_ctx) const {
    if (!dynamic_yarn_enabled) return yarn_factor;
    const float omp = orig_max_pos;
    if (need_ctx <= static_cast<int32_t>(omp)) return 1.0f;
    float tier = 1.0f;
    while (tier < yarn_factor && static_cast<float>(need_ctx) > omp * tier) {
      tier *= 2.0f;
    }
    return std::min(tier, yarn_factor);
  }

  float set_single_yarn_factor(float yf) {
    const float clamped = std::max(1.0f, std::min(yf, yarn_factor));
    const float eff = dynamic_yarn_enabled ? clamped : yarn_factor;
    cur_single_yarn_factor = eff;
#ifdef STRATA_GPU
    if (cfg.use_cuda && d_yarn_factor && h_yarn_pinned && stream) {
      if (dist_device_id >= 0) CUDA_CHECK(cudaSetDevice(dist_device_id));
      *h_yarn_pinned = eff;
      CUDA_CHECK(cudaMemcpyAsync(d_yarn_factor, h_yarn_pinned, sizeof(float), cudaMemcpyHostToDevice, stream));
    }
#endif
    return eff;
  }

  float set_single_yarn_for_ctx(int32_t need_ctx) {
    return set_single_yarn_factor(compute_yarn_for_len(need_ctx));
  }

  float set_slot_yarn_factor(int32_t slot_id, float yf) {
    const float clamped = std::max(1.0f, std::min(yf, yarn_factor));
    const float eff = dynamic_yarn_enabled ? clamped : yarn_factor;
    if (slot_id < 0 || slot_id >= kMaxBatchSlots) return eff;
#ifdef STRATA_GPU
    if (cfg.use_cuda) {
      if (dist_device_id >= 0) CUDA_CHECK(cudaSetDevice(dist_device_id));
      ensure_cuda_batch_pool(slot_id + 1);
      if (static_cast<size_t>(slot_id) < slot_yarn_factors.size()) {
        slot_yarn_factors[static_cast<size_t>(slot_id)] = eff;
      }
      if (d_b_yarn_factor && h_b_yarn_pinned && stream && slot_id < batch_pool_cap) {
        h_b_yarn_pinned[slot_id] = eff;
        CUDA_CHECK(cudaMemcpyAsync(d_b_yarn_factor + slot_id, h_b_yarn_pinned + slot_id,
                                   sizeof(float), cudaMemcpyHostToDevice, stream));
      }
      return eff;
    }
#endif
    if (static_cast<size_t>(slot_id) >= slot_yarn_factors.size()) {
      slot_yarn_factors.resize(static_cast<size_t>(slot_id + 1), dynamic_yarn_enabled ? 1.0f : yarn_factor);
    }
    slot_yarn_factors[static_cast<size_t>(slot_id)] = eff;
    return eff;
  }

  float set_slot_yarn_for_ctx(int32_t slot_id, int32_t need_ctx) {
    return set_slot_yarn_factor(slot_id, compute_yarn_for_len(need_ctx));
  }

  void set_single_rope_delta(int32_t delta) {
    single_rope_delta = delta;
#ifdef STRATA_GPU
    if (cfg.use_cuda && d_single_rope_delta && h_single_rope_delta_pinned && stream) {
      if (dist_device_id >= 0) CUDA_CHECK(cudaSetDevice(dist_device_id));
      *h_single_rope_delta_pinned = delta;
      CUDA_CHECK(cudaMemcpyAsync(d_single_rope_delta, h_single_rope_delta_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    }
#endif
  }

  void set_slot_rope_delta(int32_t slot_id, int32_t delta) {
    if (slot_id < 0 || slot_id >= kMaxBatchSlots) return;
#ifdef STRATA_GPU
    if (cfg.use_cuda) {
      if (dist_device_id >= 0) CUDA_CHECK(cudaSetDevice(dist_device_id));
      ensure_cuda_batch_pool(slot_id + 1);
      if (static_cast<size_t>(slot_id) < slot_rope_deltas.size()) slot_rope_deltas[static_cast<size_t>(slot_id)] = delta;
      if (d_b_rope_delta && h_b_rope_delta_pinned && stream && slot_id < batch_pool_cap) {
        h_b_rope_delta_pinned[slot_id] = delta;
        CUDA_CHECK(cudaMemcpyAsync(d_b_rope_delta + slot_id, h_b_rope_delta_pinned + slot_id, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      }
      return;
    }
#endif
    if (static_cast<size_t>(slot_id) >= slot_rope_deltas.size()) slot_rope_deltas.resize(static_cast<size_t>(slot_id + 1), 0);
    slot_rope_deltas[static_cast<size_t>(slot_id)] = delta;
  }

  bool any_slot_has_rope_delta() const {
    for (int32_t d : slot_rope_deltas) {
      if (d != 0) return true;
    }
    return false;
  }

  void reset_state() {
    tok_hist.clear();
    mtp_tok_hist.clear();
    suffix_cache.begin_request();
    cur_pos = 0;
    mtp_kv_len = 0;
    single_last_res_hc_valid = false;
    single_last_argmax_tok = -1;
    single_last_top1_prob = 0.5f;
    single_last_margin = 1.0f;
    single_attn_escalate = false;
    set_single_yarn_factor(dynamic_yarn_enabled ? 1.0f : yarn_factor);
    set_single_rope_delta(0);
#ifdef STRATA_GPU
    d_mrope_pos_cur = nullptr;
    n_vis_in_chunk = 0;
    n_vis_in_mtp_chunk = 0;
    cur_single_loop_passes = loop_pack.loaded ? loop_pack.default_passes : 1;
    df2.kv_len = 0;
    df2_dyn_ctx_reset_slot(kDf2SingleDynSlot);  // [W6-A]
    sdl_hist_reset_slot(kDf2SingleDynSlot);     // [W7-A]
#endif
    memset(excess, 0, sizeof(excess));
    memset(tail, 0, sizeof(tail));
    if (cfg.use_cuda) {
#ifdef STRATA_GPU
      if (dist_device_id >= 0) CUDA_CHECK(cudaSetDevice(dist_device_id));
      const int conv_dim = cfg.gdn_key_heads * cfg.gdn_key_dim * 2 + cfg.gdn_value_heads * cfg.gdn_value_dim;
      const size_t gdn_conv_bytes = static_cast<size_t>(conv_dim) * (cfg.gdn_conv_kernel - 1) * sizeof(float);
      const size_t gdn_S_bytes = static_cast<size_t>(cfg.gdn_value_heads) * cfg.gdn_key_dim * cfg.gdn_value_dim * sizeof(__nv_bfloat16);
      for (int i = 0; i < cfg.n_linear; ++i) {
        CUDA_CHECK(cudaMemsetAsync(d_gdn_conv[i], 0, gdn_conv_bytes, stream));
        CUDA_CHECK(cudaMemsetAsync(d_gdn_S[i], 0, gdn_S_bytes, stream));
      }
      if (loop_pack.loaded && loop_n_core_lin > 0) {
        const size_t lc_bytes = static_cast<size_t>(loop_n_core_lin) * gdn_conv_bytes;
        const size_t ls_bytes = static_cast<size_t>(loop_n_core_lin) * gdn_S_bytes;
        for (int32_t ep = 0; ep < kMaxLoopExtraPasses; ++ep) {
          auto& ls = loop_single_state[ep];
          if (!ls.ready) continue;
          if (ls.d_gdn_conv_raw) CUDA_CHECK(cudaMemsetAsync(ls.d_gdn_conv_raw, 0, lc_bytes, stream));
          if (ls.d_gdn_S_raw)    CUDA_CHECK(cudaMemsetAsync(ls.d_gdn_S_raw, 0, ls_bytes, stream));
        }
      }
      if (cfg.ple_layer_id >= 0 && d_ple_conv_state) {
        const size_t ple_st_bytes = static_cast<size_t>(cfg.hc_count) * cfg.hidden *
                                    (cfg.ple_conv_kernel - 1) * cfg.ple_ngram_size * sizeof(float);
        CUDA_CHECK(cudaMemsetAsync(d_ple_conv_state, 0, ple_st_bytes, stream));
      }
      CUDA_CHECK(cudaMemsetAsync(d_excess, 0, CH_COUNT * sizeof(float), stream));
      CUDA_CHECK(cudaMemsetAsync(d_tail, 0, CH_COUNT * sizeof(float), stream));
      invalidate_single_mtp_qsa();
      CUDA_CHECK(cudaStreamSynchronize(stream));
      batch_async_tail_pending = false;
      release_single_kv();
#endif
    } else {
      std::fill(cpu_ple_conv_state.begin(), cpu_ple_conv_state.end(), 0.0f);
      for (auto& v : cpu_gdn_conv) std::fill(v.begin(), v.end(), 0.0f);
      for (auto& v : cpu_gdn_S) std::fill(v.begin(), v.end(), 0.0f);
      for (auto& v : cpu_kv_k) std::fill(v.begin(), v.end(), 0.0f);
      for (auto& v : cpu_kv_v) std::fill(v.begin(), v.end(), 0.0f);
      std::fill(cpu_mtp_kv_k.begin(), cpu_mtp_kv_k.end(), 0.0f);
      std::fill(cpu_mtp_kv_v.begin(), cpu_mtp_kv_v.end(), 0.0f);
    }
  }

  void reset_strata_cache_stats(bool flush_cache) {
    stats.strata_hits = 0;
    stats.strata_misses = 0;
    stats.strata_bypass_misses = 0;
    stats.strata_admitted_misses = 0;
    stats.strata_pcie_bytes = 0;
    stats.strata_miss_copy_ms = 0.0;
    stats.ple_lookups = 0;
    stats.ple_lookup_us_sum = 0.0;
    stats.spec_rounds = 0;
    stats.spec_drafts_offered = 0;
    stats.spec_drafts_accepted = 0;
    stats.spec_draft_ms = 0.0;
    stats.spec_verify_ms = 0.0;
    stats.spec_suffix_drafts_offered = 0;
    stats.spec_suffix_drafts_accepted = 0;
    if (flush_cache) {
      for (auto& ec : expert_caches) ec.reset();
      suffix_cache.clear_all();
    }
  }

#endif  // QWEN_FLASH_SEC_LOADER_METHODS

#ifdef QWEN_FLASH_SEC_LOADER_INIT
// -----------------------------------------------------------------------------
// Mode-0 Routed MoE Loader & Zero-Restart NVFP4 <-> Q3_32/Q2_16 Hotswap Helper
// -----------------------------------------------------------------------------

#ifdef STRATA_GPU
static inline void evict_non_ple_shard_cache(Qwen38Engine* eng) {
  const auto& cfg = eng->cfg;
  const int32_t n_shards = static_cast<int32_t>(eng->shards.size());
  const int32_t ple_sh = (cfg.ple_layer_id >= 0 && cfg.ple_table.nbytes > 0) ? cfg.ple_table.shard_idx : -1;
  const size_t ple_beg = (ple_sh >= 0) ? static_cast<size_t>(cfg.ple_table.file_offset) : 0;
  const size_t ple_end = (ple_sh >= 0) ? (ple_beg + static_cast<size_t>(cfg.ple_table.nbytes)) : 0;
  for (int i = 0; i < n_shards; ++i) {
    if (!eng->shards[i].owned_mmap || !eng->shards[i].ptr) continue;
    if (i != ple_sh) {
      drop_file_cache_range(eng->shards[i].fd, eng->shards[i].ptr, eng->shards[i].size, 0, eng->shards[i].size);
#ifdef __linux__
      if (eng->shards[i].fd >= 0) {
        (void)posix_fadvise(eng->shards[i].fd, 0, 0, POSIX_FADV_DONTNEED);
      }
#endif
    } else {
      if (ple_beg > 0) {
        drop_file_cache_range(eng->shards[i].fd, eng->shards[i].ptr, eng->shards[i].size, 0, ple_beg);
      }
      if (ple_end < eng->shards[i].size) {
        drop_file_cache_range(eng->shards[i].fd, eng->shards[i].ptr, eng->shards[i].size, ple_end, eng->shards[i].size - ple_end);
      }
    }
  }
}

#ifndef STRATA_HIP_AMD
// Per-expert exactness verifier for MIXED_P6 NVFP4 repack (Grid: n_experts, Block: 256).
// Marks failing outlier experts with out_exp_base_off[e] = 0xFFu (sentinel for raw NVFP4)
// and counts failures via atomicAdd(out_fail_cnt, 1); passing experts write exact min_sc in [0, 127].
static __global__ __launch_bounds__(256)
void k_check_nvfp4_slab_p6_mixed(
    const uint8_t* __restrict__ src_slab,
    int32_t n_experts, int32_t rows_per_exp, int32_t cols, int32_t src_rb,
    float* __restrict__ out_exp_s2,
    uint8_t* __restrict__ out_exp_base_off,
    int32_t* __restrict__ out_fail_cnt) {
  const int e = static_cast<int>(blockIdx.x);
  if (e >= n_experts) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int sc_off = nvfp4_scale_off(cols);
  const int s2_off = nvfp4_s2_off(cols);
  const int ns = cols >> 4;
  const size_t exp_stride = static_cast<size_t>(rows_per_exp) * static_cast<size_t>(src_rb);
  const uint8_t* exp_p = src_slab + static_cast<size_t>(e) * exp_stride;

  const uint32_t s2_ref_u = *reinterpret_cast<const uint32_t*>(exp_p + s2_off);
  int loc_min = static_cast<int>(p6::kP6MaxQwenScaleByte);
  int loc_max = 0;
  int loc_bad = 0;

  for (int r = tid; r < rows_per_exp; r += 256) {
    const uint8_t* rp = exp_p + static_cast<size_t>(r) * static_cast<size_t>(src_rb);
    const uint32_t s2_u = *reinterpret_cast<const uint32_t*>(rp + s2_off);
    if (s2_u != s2_ref_u) loc_bad = 1;
    const uint8_t* sc = rp + sc_off;
    for (int k = 0; k < ns; ++k) {
      const uint8_t b = sc[k];
      if (b > p6::kP6MaxQwenScaleByte) {
        loc_bad = 1;
      } else {
        const int bv = static_cast<int>(b);
        if (bv < loc_min) loc_min = bv;
        if (bv > loc_max) loc_max = bv;
      }
    }
  }

  __shared__ int s_min[8], s_max[8], s_bad[8];
  const int wid = tid >> 5;
  const int lane = tid & 31;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    loc_min = min(loc_min, __shfl_down_sync(0xFFFFFFFFu, loc_min, off));
    loc_max = max(loc_max, __shfl_down_sync(0xFFFFFFFFu, loc_max, off));
    loc_bad |= __shfl_down_sync(0xFFFFFFFFu, loc_bad, off);
  }
  if (lane == 0) {
    s_min[wid] = loc_min;
    s_max[wid] = loc_max;
    s_bad[wid] = loc_bad;
  }
  __syncthreads();
  if (tid == 0) {
    int f_min = s_min[0], f_max = s_max[0], f_bad = s_bad[0];
    for (int w = 1; w < 8; ++w) {
      f_min = min(f_min, s_min[w]);
      f_max = max(f_max, s_max[w]);
      f_bad |= s_bad[w];
    }
    if (f_bad != 0 || f_min > f_max || (f_max - f_min) > static_cast<int>(p6::kP6MaxCode)) {
      atomicAdd(out_fail_cnt, 1);
      out_exp_base_off[e] = 0xFFu;
      out_exp_s2[e] = 0.0f;
    } else {
      out_exp_base_off[e] = static_cast<uint8_t>(f_min);
      out_exp_s2[e] = *reinterpret_cast<const float*>(&s2_ref_u);
    }
  }
}

// Per-expert MIXED_P6 repacker (Grid: dim3(rows_per_exp, n_experts), Block: 128).
// Passing experts (exp_base_off[e] != 0xFFu) pack 100% bit-exactly into Planar-P6 at exp_dst_off[e];
// failing outlier experts (exp_base_off[e] == 0xFFu) copy raw GGML_NVFP4 rows at exp_dst_off[e].
static __global__ __launch_bounds__(128)
void k_pack_nvfp4_to_mixed_p6(
    const uint8_t* __restrict__ src_slab,
    uint8_t* __restrict__ dst_slab,
    const uint8_t* __restrict__ exp_base_off,
    const int64_t* __restrict__ exp_dst_off,
    int32_t n_experts, int32_t rows_per_exp, int32_t cols, int32_t src_rb) {
  const int r = static_cast<int>(blockIdx.x);
  const int e = static_cast<int>(blockIdx.y);
  if (r >= rows_per_exp || e >= n_experts) return;
  const int tid = static_cast<int>(threadIdx.x);
  const size_t src_exp_stride = static_cast<size_t>(rows_per_exp) * static_cast<size_t>(src_rb);
  const uint8_t* src_rp = src_slab + static_cast<size_t>(e) * src_exp_stride +
                          static_cast<size_t>(r) * static_cast<size_t>(src_rb);
  uint8_t* dst_exp = dst_slab + static_cast<size_t>(exp_dst_off[e]);
  const uint8_t bo = exp_base_off[e];

  if (bo == 0xFFu) {
    uint8_t* dst_rp = dst_exp + static_cast<size_t>(r) * static_cast<size_t>(src_rb);
    if ((src_rb & 15) == 0) {
      const int u4_cnt = src_rb >> 4;
      const uint4* s4 = reinterpret_cast<const uint4*>(src_rp);
      uint4* d4 = reinterpret_cast<uint4*>(dst_rp);
      for (int i = tid; i < u4_cnt; i += 128) d4[i] = s4[i];
    } else {
      for (int i = tid; i < src_rb; i += 128) dst_rp[i] = src_rp[i];
    }
    return;
  }

  const int q_rb = cols >> 1;
  const int s6_rb = nvfp4_p6_s6_row_bytes(cols);
  const int q_u4 = q_rb >> 4;
  const uint4* sq = reinterpret_cast<const uint4*>(src_rp);
  uint4* dq = reinterpret_cast<uint4*>(dst_exp + static_cast<size_t>(r) * static_cast<size_t>(q_rb));
  for (int i = tid; i < q_u4; i += 128) dq[i] = sq[i];

  const int n_g16 = cols >> 8;
  if (tid < n_g16) {
    const uint8_t* sc = src_rp + nvfp4_scale_off(cols) + tid * p6::kP6ScalesPerGroup;
    uint32_t w0 = 0u, w1 = 0u, w2 = 0u;
    p6::p6_pack16_codes(sc, bo, w0, w1, w2);
    uint32_t* ds = reinterpret_cast<uint32_t*>(
        dst_exp + static_cast<size_t>(rows_per_exp) * static_cast<size_t>(q_rb) +
        static_cast<size_t>(r) * static_cast<size_t>(s6_rb)) + tid * 3;
    ds[0] = w0;
    ds[1] = w1;
    ds[2] = w2;
  }
}
#endif  // !STRATA_HIP_AMD

static bool load_mode0_moe_experts(Qwen38Engine* eng, int32_t target_sub4_qtype, bool is_hotswap) {
  const auto& cfg = eng->cfg;
  const int32_t n_shards = static_cast<int32_t>(eng->shards.size());
  const int32_t ple_sh = (cfg.ple_layer_id >= 0 && cfg.ple_table.nbytes > 0) ? cfg.ple_table.shard_idx : -1;
  const size_t ple_beg = (ple_sh >= 0) ? static_cast<size_t>(cfg.ple_table.file_offset) : 0;
  const size_t ple_end = (ple_sh >= 0) ? (ple_beg + static_cast<size_t>(cfg.ple_table.nbytes)) : 0;

  struct MoeCopyItem {
    const uint8_t* src;
    size_t nbytes;
    size_t dst_off;
    RawMatrixDesc* dst_desc;
    const int64_t** dst_off_slot;
    int32_t shard_idx;
    int64_t file_offset;
    int32_t rows;
    int32_t cols;
    int32_t quant_nvfp4_to_sub4;
    size_t src_nbytes;
    int32_t src_row_bytes;
    int32_t dst_row_bytes;
    int32_t dst_qtype;
    int32_t total_rows;
    int32_t n_experts;
    const float* p6_s2;
    const uint8_t* p6_bo;
    size_t p6_off_idx;
  };
  std::vector<MoeCopyItem> exp_copies;
  exp_copies.reserve(static_cast<size_t>(cfg.n_layers) * 3u);
  size_t exp_total = 0;

  auto plan_exp = [&](const TensorSpec& ts, RawMatrixDesc& dst, const int64_t** off_slot) {
    const uint8_t* hp = eng->host_ptr_of(ts);
    if (!hp || ts.nbytes <= 0) return;
    const uint8_t* exp_src = hp;
    size_t exp_bytes_up = static_cast<size_t>(ts.nbytes);
    int64_t exp_file_off = ts.file_offset;
    int32_t sub4_qt = 0;
    int32_t dst_qt = ts.qtype;
    int32_t dst_rb = ts.row_bytes;
    size_t src_nb = static_cast<size_t>(ts.nbytes);
    int32_t tot_r = ts.rows * std::max<int32_t>(1, ts.n_experts);
    int32_t n_exp_loc = std::max<int32_t>(1, ts.n_experts);
    const bool sub4_cols_ok = (target_sub4_qtype == GGML_I4_H || target_sub4_qtype == GGML_Q3_H || target_sub4_qtype == GGML_Q2_H) ? ((ts.cols & 127) == 0) : ((ts.cols & 31) == 0);
    if (eng->ep_size <= 1 && target_sub4_qtype != 0 && ts.qtype == GGML_NVFP4 &&
        sub4_cols_ok && ts.cols <= 2560 && (ts.rows & 7) == 0 && ts.n_experts > 0) {
      sub4_qt = target_sub4_qtype;
      dst_qt = sub4_qt;
      dst_rb = (sub4_qt == GGML_I4_H)  ? i4h_row_bytes(ts.cols) :
               (sub4_qt == GGML_Q3_H)  ? q3h_row_bytes(ts.cols) :
               (sub4_qt == GGML_Q2_H)  ? q2h_row_bytes(ts.cols) :
               (sub4_qt == GGML_Q3_32) ? q3_32_row_bytes(ts.cols) : q2_16_row_bytes(ts.cols);
      exp_bytes_up = static_cast<size_t>(ts.n_experts) * static_cast<size_t>(ts.rows) * static_cast<size_t>(dst_rb);
    } else if (eng->ep_size > 1 && ts.n_experts == cfg.n_experts) {
      const size_t per_exp = static_cast<size_t>(ts.rows) * static_cast<size_t>(ts.row_bytes);
      exp_src = hp + static_cast<size_t>(eng->ep_e_beg) * per_exp;
      exp_bytes_up = static_cast<size_t>(eng->ep_e_local) * per_exp;
      exp_file_off = ts.file_offset + static_cast<int64_t>(eng->ep_e_beg) * static_cast<int64_t>(per_exp);
      src_nb = exp_bytes_up;
      tot_r = ts.rows * eng->ep_e_local;
      n_exp_loc = eng->ep_e_local;
    }
    const size_t off = exp_total;
    exp_total = (exp_total + exp_bytes_up + 255ULL) & ~size_t(255ULL);
    exp_copies.push_back({exp_src, exp_bytes_up, off, &dst, off_slot, ts.shard_idx, exp_file_off,
                          ts.rows, ts.cols, sub4_qt, src_nb, ts.row_bytes, dst_rb, dst_qt, tot_r,
                          n_exp_loc, nullptr, nullptr, SIZE_MAX});
  };

  for (int il = 0; il < cfg.n_layers; ++il) {
#if defined(__CUDACC__) && !defined(STRATA_HIP_AMD)
    if (eng->mix1_moe_pack.has_layer(il) ||
        (eng->sbm_pack.has_layer(il) && !eng->sbm_pack.pass_ge1_only)) {
      continue;  // [M9-B1/B2] Packed opt-in MoE slab replaces NVFP4 routed experts for this layer
    }
#endif
    const auto& s = eng->layer_specs[il];
    auto& L = eng->layers[il];
    plan_exp(s.ffn_gate_exps, L.ffn_gate_exps, &L.gate_exp_off_dev);
    plan_exp(s.ffn_up_exps, L.ffn_up_exps, &L.up_exp_off_dev);
    plan_exp(s.ffn_down_exps, L.ffn_down_exps, &L.down_exp_off_dev);
  }
  if (exp_total == 0) {
    if (eng->d_experts_p6_off) {
      cudaFree(eng->d_experts_p6_off);
      eng->d_experts_p6_off = nullptr;
    }
    for (int il = 0; il < cfg.n_layers; ++il) {
      eng->layers[il].gate_exp_off_dev = nullptr;
      eng->layers[il].up_exp_off_dev   = nullptr;
      eng->layers[il].down_exp_off_dev = nullptr;
    }
    eng->moe_sub4_qtype = target_sub4_qtype;
    // [W12-C] Even when MIX1/SBM supplies 100% of routed experts, backbone upload still faulted
    // ~3.22 GiB of body.bin into RSS & page cache — evict ALL non-PLE shards before returning!
    evict_non_ple_shard_cache(eng);
    return true;
  }

  // Wave 2E: 100% Bit-Exact Planar 6-Bit Offset-Exponent Scale NVFP4 Repack (4.375 bpw, -5.3% MoE DRAM, -0.9 GiB VRAM!)
  auto is_p6_eligible = [&](const MoeCopyItem& it) -> bool {
    if (it.dst_qtype != GGML_NVFP4 || it.quant_nvfp4_to_sub4 != 0 ||
        it.n_experts <= 0 || (it.cols & 255) != 0 || (it.rows & 15) != 0 || it.cols > 2560) {
      return false;
    }
    for (int il = 0; il < cfg.n_layers; ++il) {
      if (it.dst_desc == &eng->layers[il].ffn_down_exps) {
        return (it.cols <= 768);
      }
    }
    return true;
  };
  bool want_p6_repack = false;
#ifndef STRATA_HIP_AMD
  if (eng->cfg.exec_mode == 0 && eng->ep_size <= 1 && target_sub4_qtype == 0 &&
      !(getenv("STRATA_NO_NVFP4_P6") && atoi(getenv("STRATA_NO_NVFP4_P6")) != 0)) {
    for (const auto& it : exp_copies) {
      if (is_p6_eligible(it)) { want_p6_repack = true; break; }
    }
  }
#endif
  size_t alloc_exp_bytes = exp_total;
  size_t p6_meta_total = 0;
  if (want_p6_repack) {
    size_t p6_est = 0;
    for (const auto& it : exp_copies) {
      const size_t nb = is_p6_eligible(it)
          ? (static_cast<size_t>(it.n_experts) * static_cast<size_t>(it.rows) * static_cast<size_t>(nvfp4_p6_row_bytes(it.cols)))
          : it.nbytes;
      p6_est = (p6_est + nb + 255ULL) & ~size_t(255ULL);
      if (is_p6_eligible(it)) {
        const size_t s2_b = (static_cast<size_t>(it.n_experts) * sizeof(float) + 15ULL) & ~size_t(15ULL);
        const size_t bo_b = (static_cast<size_t>(it.n_experts) + 15ULL) & ~size_t(15ULL);
        p6_meta_total += s2_b + bo_b;
      }
    }
    alloc_exp_bytes = std::min<size_t>(exp_total, p6_est + (static_cast<size_t>(64) << 20));
  }

  std::unique_ptr<StrataVmmSlab> new_exp_slab;
  uint8_t* new_d_experts = nullptr;
  auto free_new_experts = [&]() {
    eng->free_vmm_weight_slab(new_exp_slab, new_d_experts);
  };
  auto alloc_new_experts = [&](size_t bytes) -> cudaError_t {
    free_new_experts();
    if (bytes == 0) return cudaSuccess;
    int dev = (eng->dist_device_id >= 0) ? eng->dist_device_id : 0;
    if (eng->dist_device_id < 0) (void)cudaGetDevice(&dev);
    auto cand = std::make_unique<StrataVmmSlab>();
    if (cand->init(dev, bytes, nullptr)) {
      new_d_experts = cand->ptr<uint8_t>();
      new_exp_slab = std::move(cand);
      return cudaSuccess;
    }
    return cudaMalloc(&new_d_experts, bytes);
  };
  uint8_t* new_d_p6_meta = nullptr;
  int64_t* new_d_p6_off  = nullptr;
  size_t vf = 0, vt = 0;
  const bool have_meminfo = (cudaMemGetInfo(&vf, &vt) == cudaSuccess);
  if (have_meminfo) {
    fprintf(stderr, "[STRATA-MOE-%s] pre-alloc VRAM free=%.2f GiB / total=%.2f GiB (need %.2f GiB)\n",
            is_hotswap ? "HOTSWAP" : "LOAD",
            vf / (1024.0 * 1024.0 * 1024.0), vt / (1024.0 * 1024.0 * 1024.0),
            alloc_exp_bytes / (1024.0 * 1024.0 * 1024.0));
  }
  const cudaError_t alloc_rc = alloc_new_experts(alloc_exp_bytes);
  if (alloc_rc != cudaSuccess || !new_d_experts) {
    const double gib = 1024.0 * 1024.0 * 1024.0;
    const double rec_gib = have_meminfo
        ? std::max(4.0, std::floor((static_cast<double>(vt) / gib) - 4.0))
        : 24.0;
    if (have_meminfo) {
      fprintf(stderr,
              "[STRATA-MOE-%s] cudaMalloc(%.2f GiB) failed: %s (free=%.2f GiB / total=%.2f GiB). "
              "MoE experts exceed available GPU VRAM under all_in_vram; re-run with "
              "--exec-mode strata_tiered_cache --vram-budget-gib %.0f\n",
              is_hotswap ? "HOTSWAP" : "LOAD",
              static_cast<double>(alloc_exp_bytes) / gib,
              cudaGetErrorString(alloc_rc),
              static_cast<double>(vf) / gib,
              static_cast<double>(vt) / gib,
              rec_gib);
    } else {
      fprintf(stderr,
              "[STRATA-MOE-%s] cudaMalloc(%.2f GiB) failed: %s. "
              "MoE experts exceed available GPU VRAM under all_in_vram; re-run with "
              "--exec-mode strata_tiered_cache --vram-budget-gib %.0f\n",
              is_hotswap ? "HOTSWAP" : "LOAD",
              static_cast<double>(alloc_exp_bytes) / gib,
              cudaGetErrorString(alloc_rc),
              rec_gib);
    }
    return false;
  }
  if (want_p6_repack && p6_meta_total > 0) {
    if (cudaMalloc(&new_d_p6_meta, p6_meta_total) != cudaSuccess || !new_d_p6_meta) {
      want_p6_repack = false;
      new_d_p6_meta = nullptr;
      if (alloc_exp_bytes < exp_total) {
        if (alloc_new_experts(exp_total) != cudaSuccess) return false;
        alloc_exp_bytes = exp_total;
      }
    }
  }

  // Wave V13.6+ Zero-Page-Cache NVMe Cache for Converted Sub-4-Bit MoE Weights (Q3_32 / Q2_16)!
  //   - Cuts cold startup and live hotswap to ~4.3s (Q3_32) / ~6.0s (NVFP4) via double-buffered O_DIRECT streaming!
  struct Sub4CacheHeader {
    char magic[8];          // "STMQ3C01"
    uint32_t version;       // 1
    int32_t qtype;          // GGML_Q3_32 or GGML_Q2_16
    uint64_t exp_total;
    uint64_t padded_total;  // (exp_total + 4095) & ~4095
    uint64_t n_items;
    uint64_t sub4_slabs;
    uint64_t sub4_src_tot;
    uint64_t sub4_dst_tot;
    uint64_t layout_hash;
    uint64_t crc_head;
    uint64_t crc_tail;
    uint8_t reserved[4096 - 88];
  };
  static_assert(sizeof(Sub4CacheHeader) == 4096, "Sub4CacheHeader must be 4096B for O_DIRECT alignment");

  auto fnv1a_update = [](uint64_t h, const void* data, size_t len) -> uint64_t {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
      h ^= static_cast<uint64_t>(p[i]);
      h *= 1099511628211ULL;
    }
    return h;
  };
  auto fnv1a_u64 = [&](uint64_t h, uint64_t v) -> uint64_t {
    return fnv1a_update(h, &v, sizeof(v));
  };
  auto pread_all = [](int fd, void* buf, size_t n, off_t off) -> bool {
    uint8_t* p = static_cast<uint8_t*>(buf);
    size_t done = 0;
    while (done < n) {
      ssize_t r = pread(fd, p + done, n - done, off + static_cast<off_t>(done));
      if (r < 0) {
        if (errno == EINTR) continue;
        return false;
      }
      if (r == 0) return false;
      done += static_cast<size_t>(r);
    }
    return true;
  };
  auto pwrite_all = [](int fd, const void* buf, size_t n, off_t off) -> bool {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t done = 0;
    while (done < n) {
      ssize_t w = pwrite(fd, p + done, n - done, off + static_cast<off_t>(done));
      if (w < 0) {
        if (errno == EINTR) continue;
        return false;
      }
      if (w == 0) return false;
      done += static_cast<size_t>(w);
    }
    return true;
  };

  size_t expected_sub4_slabs = 0;
  for (const auto& it : exp_copies) {
    if (it.quant_nvfp4_to_sub4 != 0) expected_sub4_slabs += 1;
  }

  bool use_sub4_cache = (eng->ep_size <= 1 && target_sub4_qtype != 0 && expected_sub4_slabs > 0 && exp_total > 0);
  if (const char* ev = getenv("STRATA_MOE_CACHE")) {
    use_sub4_cache = use_sub4_cache && (atoi(ev) != 0);
  }
  std::string sub4_cache_path;
  if (use_sub4_cache) {
    if (const char* ep = getenv("STRATA_MOE_CACHE_PATH"); ep && ep[0]) {
      sub4_cache_path = ep;
    } else if (n_shards > 0 && eng->shards[0].owned_mmap && !eng->shards[0].path.empty()) {
      const std::string& sp0 = eng->shards[0].path;
      const size_t sl = sp0.find_last_of('/');
      const char* fname = (target_sub4_qtype == GGML_I4_H)  ? "moe_i4h.bin" :
                          (target_sub4_qtype == GGML_Q3_H)  ? "moe_q3h.bin" :
                          (target_sub4_qtype == GGML_Q2_H)  ? "moe_q2h.bin" :
                          (target_sub4_qtype == GGML_Q3_32) ? "moe_q3_32.bin" : "moe_q2_16.bin";
      sub4_cache_path = (sl != std::string::npos) ? (sp0.substr(0, sl + 1) + fname) : std::string(fname);
    }
    if (sub4_cache_path.empty()) use_sub4_cache = false;
  }

  const size_t exp_padded_total = (exp_total + 4095ULL) & ~size_t(4095ULL);
  const size_t kCrcEdgeBytes = std::min<size_t>(65536ULL, exp_total);
  uint64_t expected_layout_hash = 14695981039346656037ULL;
  if (use_sub4_cache) {
    constexpr uint64_t kSub4QuantAlgoVer = 2ULL;  // Wave V15: Best-of-2 LS-MSE per-block I4_H
    expected_layout_hash = fnv1a_u64(expected_layout_hash, kSub4QuantAlgoVer);
#ifdef STRATA_HIP_AMD
    expected_layout_hash = fnv1a_u64(expected_layout_hash, strata_hip_i4h_pb_enabled() ? 1ULL : 0ULL);
#endif
    expected_layout_hash = fnv1a_u64(expected_layout_hash, static_cast<uint64_t>(cfg.n_layers));
    expected_layout_hash = fnv1a_u64(expected_layout_hash, static_cast<uint64_t>(cfg.n_experts));
    expected_layout_hash = fnv1a_u64(expected_layout_hash, static_cast<uint64_t>(cfg.hidden));
    expected_layout_hash = fnv1a_u64(expected_layout_hash, static_cast<uint64_t>(cfg.moe_inter));
    expected_layout_hash = fnv1a_u64(expected_layout_hash, static_cast<uint64_t>(eng->ep_size));
    expected_layout_hash = fnv1a_u64(expected_layout_hash, static_cast<uint64_t>(target_sub4_qtype));
    expected_layout_hash = fnv1a_u64(expected_layout_hash, static_cast<uint64_t>(exp_total));
    expected_layout_hash = fnv1a_u64(expected_layout_hash, static_cast<uint64_t>(exp_copies.size()));
    std::vector<uint8_t> seen_sh(static_cast<size_t>(std::max(1, n_shards)), 0);
    for (const auto& it : exp_copies) {
      if (it.shard_idx >= 0 && it.shard_idx < n_shards && !seen_sh[static_cast<size_t>(it.shard_idx)]) {
        seen_sh[static_cast<size_t>(it.shard_idx)] = 1;
        struct stat sh_st{};
        if (eng->shards[it.shard_idx].fd >= 0 && fstat(eng->shards[it.shard_idx].fd, &sh_st) == 0) {
          expected_layout_hash = fnv1a_u64(expected_layout_hash, static_cast<uint64_t>(it.shard_idx));
          expected_layout_hash = fnv1a_u64(expected_layout_hash, static_cast<uint64_t>(sh_st.st_size));
          expected_layout_hash = fnv1a_u64(expected_layout_hash, static_cast<uint64_t>(sh_st.st_mtime));
        }
      }
      expected_layout_hash = fnv1a_u64(expected_layout_hash, static_cast<uint64_t>(it.shard_idx));
      expected_layout_hash = fnv1a_u64(expected_layout_hash, static_cast<uint64_t>(it.file_offset));
      expected_layout_hash = fnv1a_u64(expected_layout_hash, static_cast<uint64_t>(it.src_nbytes));
      expected_layout_hash = fnv1a_u64(expected_layout_hash, static_cast<uint64_t>(it.nbytes));
      expected_layout_hash = fnv1a_u64(expected_layout_hash, static_cast<uint64_t>(it.dst_off));
      expected_layout_hash = fnv1a_u64(expected_layout_hash, static_cast<uint64_t>(it.src_row_bytes));
      expected_layout_hash = fnv1a_u64(expected_layout_hash, static_cast<uint64_t>(it.dst_row_bytes));
      expected_layout_hash = fnv1a_u64(expected_layout_hash, static_cast<uint64_t>(it.cols));
      expected_layout_hash = fnv1a_u64(expected_layout_hash, static_cast<uint64_t>(it.total_rows));
      expected_layout_hash = fnv1a_u64(expected_layout_hash, static_cast<uint64_t>(it.quant_nvfp4_to_sub4));
    }
  }

  constexpr size_t kIoChunk = 32ULL << 20;
  constexpr size_t kIoBufBytes = kIoChunk + 65536ULL;
  void* h_io_buf[2] = {nullptr, nullptr};
  bool h_io_reg[2] = {false, false};
  cudaEvent_t io_ev[2] = {nullptr, nullptr};
  auto alloc_io_bufs = [&]() -> bool {
    if (h_io_buf[0] != nullptr) return true;
    for (int b = 0; b < 2; ++b) {
      if (posix_memalign(&h_io_buf[b], 65536, kIoBufBytes) != 0 || !h_io_buf[b]) {
        for (int k = 0; k < b; ++k) {
          if (h_io_reg[k]) cudaHostUnregister(h_io_buf[k]);
          free(h_io_buf[k]); h_io_buf[k] = nullptr; h_io_reg[k] = false;
        }
        return false;
      }
      if (cudaHostRegister(h_io_buf[b], kIoBufBytes, cudaHostRegisterDefault) == cudaSuccess) {
        h_io_reg[b] = true;
      }
      CUDA_CHECK(cudaEventCreateWithFlags(&io_ev[b], cudaEventDisableTiming));
    }
    return true;
  };
  auto free_io_bufs = [&]() {
    for (int b = 0; b < 2; ++b) {
      if (io_ev[b]) { cudaEventDestroy(io_ev[b]); io_ev[b] = nullptr; }
      if (h_io_buf[b]) {
        if (h_io_reg[b]) { cudaHostUnregister(h_io_buf[b]); h_io_reg[b] = false; }
        free(h_io_buf[b]); h_io_buf[b] = nullptr;
      }
    }
  };

  // 1. Fast Path: Try loading validated sub-4-bit MoE weights directly from NVMe cache!
  bool loaded_from_sub4_cache = false;
  if (use_sub4_cache && alloc_io_bufs()) {
    bool direct_ok = false;
    int rfd = -1;
#ifdef O_DIRECT
    rfd = open(sub4_cache_path.c_str(), O_RDONLY | O_DIRECT);
    if (rfd >= 0) direct_ok = true;
#endif
    if (rfd < 0) {
      rfd = open(sub4_cache_path.c_str(), O_RDONLY);
#if defined(F_NOCACHE)
      if (rfd >= 0) (void)fcntl(rfd, F_NOCACHE, 1);
#endif
    }
    if (rfd >= 0) {
      struct stat cst{};
      Sub4CacheHeader hdr{};
      const bool stat_ok = (fstat(rfd, &cst) == 0) &&
                           (static_cast<uint64_t>(cst.st_size) == static_cast<uint64_t>(sizeof(Sub4CacheHeader)) + exp_padded_total);
      if (stat_ok && pread_all(rfd, h_io_buf[0], sizeof(Sub4CacheHeader), 0)) {
        memcpy(&hdr, h_io_buf[0], sizeof(Sub4CacheHeader));
        const bool hdr_ok =
            (memcmp(hdr.magic, "STMQ3C01", 8) == 0) &&
            (hdr.version == 1u) &&
            (hdr.qtype == target_sub4_qtype) &&
            (hdr.exp_total == exp_total) &&
            (hdr.padded_total == exp_padded_total) &&
            (hdr.n_items == exp_copies.size()) &&
            (hdr.layout_hash == expected_layout_hash);
        if (hdr_ok) {
          const auto t_c0 = std::chrono::steady_clock::now();
          uint64_t got_crc_head = 14695981039346656037ULL;
          uint64_t got_crc_tail = 14695981039346656037ULL;
          const size_t tail_beg = exp_total - kCrcEdgeBytes;
          bool read_ok = true;
          size_t chunk_idx = 0;
          for (size_t pos = 0; pos < exp_padded_total; pos += kIoChunk, ++chunk_idx) {
            const int b = static_cast<int>(chunk_idx & 1u);
            const size_t rd_bytes = std::min(kIoChunk, exp_padded_total - pos);
            const size_t cp_bytes = (pos < exp_total) ? std::min(kIoChunk, exp_total - pos) : 0;
            if (chunk_idx >= 2) {
              CUDA_CHECK(cudaEventSynchronize(io_ev[b]));
            }
            if (!pread_all(rfd, h_io_buf[b], rd_bytes, static_cast<off_t>(sizeof(Sub4CacheHeader) + pos))) {
              read_ok = false;
              break;
            }
            const uint8_t* bp = static_cast<const uint8_t*>(h_io_buf[b]);
            if (pos < kCrcEdgeBytes && cp_bytes > 0) {
              const size_t take = std::min(cp_bytes, kCrcEdgeBytes - pos);
              got_crc_head = fnv1a_update(got_crc_head, bp, take);
            }
            if (cp_bytes > 0 && pos + cp_bytes > tail_beg) {
              const size_t ov_beg = (pos < tail_beg) ? (tail_beg - pos) : 0;
              got_crc_tail = fnv1a_update(got_crc_tail, bp + ov_beg, cp_bytes - ov_beg);
            }
            if (cp_bytes > 0) {
              CUDA_CHECK(cudaMemcpyAsync(new_d_experts + pos, h_io_buf[b], cp_bytes,
                                         cudaMemcpyHostToDevice, eng->copy_stream));
              CUDA_CHECK(cudaEventRecord(io_ev[b], eng->copy_stream));
            }
#ifdef __linux__
            if (!direct_ok) {
              (void)posix_fadvise(rfd, static_cast<off_t>(sizeof(Sub4CacheHeader) + pos),
                                  static_cast<off_t>(rd_bytes), POSIX_FADV_DONTNEED);
            }
#endif
          }
          CUDA_CHECK(cudaStreamSynchronize(eng->copy_stream));
          if (read_ok && got_crc_head == hdr.crc_head && got_crc_tail == hdr.crc_tail) {
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_c0).count();
            const double gib = static_cast<double>(exp_total) / (1024.0 * 1024.0 * 1024.0);
            fprintf(stderr,
                    "[STRATA-MOE-%s] Loaded cached %s MoE weights from %s in %.2fs (%.2f GiB @ %.2f GiB/s, %s, 0 B page cache; saved %.2f GiB VRAM!)\n",
                    is_hotswap ? "HOTSWAP" : "SUB4",
                    (target_sub4_qtype == GGML_I4_H)  ? "I4_H" :
                    (target_sub4_qtype == GGML_Q3_H)  ? "Q3_H" :
                    (target_sub4_qtype == GGML_Q2_H)  ? "Q2_H" :
                    (target_sub4_qtype == GGML_Q3_32) ? "Q3_32" : "Q2_16",
                    sub4_cache_path.c_str(), sec, gib, gib / std::max(1e-6, sec),
                    direct_ok ? "O_DIRECT" : "pread",
                    static_cast<double>(hdr.sub4_src_tot - hdr.sub4_dst_tot) / (1024.0 * 1024.0 * 1024.0));
            loaded_from_sub4_cache = true;
          } else {
            fprintf(stderr, "[STRATA-MOE-SUB4] Cache %s failed integrity check (read_ok=%d); rebuilding cleanly...\n",
                    sub4_cache_path.c_str(), read_ok ? 1 : 0);
          }
        } else {
          fprintf(stderr, "[STRATA-MOE-SUB4] Cache %s stale or mismatched layout; rebuilding cleanly...\n",
                  sub4_cache_path.c_str());
        }
      }
      close(rfd);
    }
  }

  // 2. Miss / Direct NVFP4 Path: Fast O_DIRECT / Pinned-pread Streaming -> GPU -> Optional Atomic NVMe Cache Save!
  if (!loaded_from_sub4_cache) {
    const auto t_conv0 = std::chrono::steady_clock::now();
    const bool have_pinned_io = (exp_total >= (64ULL << 20)) && alloc_io_bufs();
    std::vector<int> direct_fds(static_cast<size_t>(std::max(1, n_shards)), -1);
    bool used_direct_shard = false;
#ifdef O_DIRECT
    if (have_pinned_io) {
      for (int s = 0; s < n_shards; ++s) {
        if (eng->shards[s].owned_mmap && eng->shards[s].fd >= 0 && !eng->shards[s].path.empty()) {
          int dfd = open(eng->shards[s].path.c_str(), O_RDONLY | O_DIRECT);
          if (dfd >= 0) direct_fds[static_cast<size_t>(s)] = dfd;
        }
      }
    }
#endif
    if (use_sub4_cache) {
      CUDA_CHECK(cudaMemsetAsync(new_d_experts, 0, exp_total, eng->stream));
    }
    uint8_t* d_nv_stage = nullptr;
    size_t d_nv_stage_cap = 0;
    size_t sub4_slabs = 0, sub4_src_tot = 0, sub4_dst_tot = 0;
    bool io_ev_armed[2] = {false, false};
    auto upload_range_fast = [&](uint8_t* gpu_dst, const MoeCopyItem& it, size_t nbytes_src) {
      if (have_pinned_io && it.shard_idx >= 0 && it.shard_idx < n_shards &&
          eng->shards[it.shard_idx].fd >= 0 && eng->shards[it.shard_idx].owned_mmap &&
          nbytes_src >= (1ULL << 20)) {
        const int sfd = eng->shards[it.shard_idx].fd;
        const int dfd = direct_fds[static_cast<size_t>(it.shard_idx)];
        const size_t sh_size = eng->shards[it.shard_idx].size;
        bool ok = true;
        size_t ci = 0;
        for (size_t pos = 0; pos < nbytes_src; pos += kIoChunk, ++ci) {
          const int b = static_cast<int>(ci & 1u);
          const size_t n = std::min(kIoChunk, nbytes_src - pos);
          if (io_ev_armed[b]) {
            CUDA_CHECK(cudaEventSynchronize(io_ev[b]));
            io_ev_armed[b] = false;
          }
          const size_t t_beg = static_cast<size_t>(it.file_offset) + pos;
          const bool overlaps_ple = (it.shard_idx == ple_sh) && (t_beg < ple_end && t_beg + n > ple_beg);
          const size_t lead = t_beg & 4095ULL;
          const size_t rd_off = t_beg - lead;
          const size_t rd_len = (lead + n + 4095ULL) & ~size_t(4095ULL);
          const bool try_direct = (dfd >= 0) && !overlaps_ple && (rd_off + rd_len <= sh_size) && (rd_len <= kIoBufBytes);
          bool did_direct = false;
          if (try_direct && pread_all(dfd, h_io_buf[b], rd_len, static_cast<off_t>(rd_off))) {
            did_direct = true;
            used_direct_shard = true;
          }
          if (did_direct) {
            CUDA_CHECK(cudaMemcpyAsync(gpu_dst + pos, static_cast<const uint8_t*>(h_io_buf[b]) + lead, n,
                                       cudaMemcpyHostToDevice, eng->stream));
            CUDA_CHECK(cudaEventRecord(io_ev[b], eng->stream));
            io_ev_armed[b] = true;
          } else {
            if (!pread_all(sfd, h_io_buf[b], n, static_cast<off_t>(t_beg))) {
              ok = false;
              break;
            }
            CUDA_CHECK(cudaMemcpyAsync(gpu_dst + pos, h_io_buf[b], n, cudaMemcpyHostToDevice, eng->stream));
            CUDA_CHECK(cudaEventRecord(io_ev[b], eng->stream));
            io_ev_armed[b] = true;
#ifdef __linux__
            if (!overlaps_ple) {
              (void)posix_fadvise(sfd, static_cast<off_t>(t_beg), static_cast<off_t>(n), POSIX_FADV_DONTNEED);
            }
#endif
          }
        }
        if (ok) return;
        CUDA_CHECK(cudaStreamSynchronize(eng->stream));
        io_ev_armed[0] = false;
        io_ev_armed[1] = false;
      }
      CUDA_CHECK(cudaMemcpyAsync(gpu_dst, it.src, nbytes_src, cudaMemcpyHostToDevice, eng->stream));
    };

    size_t p6_slabs_ok = 0, p6_slabs_tot = 0, p6_slabs_mixed = 0, p6_outliers_raw = 0, p6_src_tot = 0, p6_dst_tot = 0;
#ifndef STRATA_HIP_AMD
    if (want_p6_repack) {
#if defined(STRATA_HAS_B32_MOE_TC) && STRATA_HAS_B32_MOE_TC
      const bool allow_mixed_p6 = !(getenv("STRATA_NO_MOE_MIXED_P6") && atoi(getenv("STRATA_NO_MOE_MIXED_P6")) != 0);
#else
      const bool allow_mixed_p6 = false;
#endif
      uint8_t* d_nv_stage2 = nullptr;
      size_t d_nv_stage2_cap = 0;
      int32_t* d_p6_fail = nullptr;
      int64_t* d_tmp_exp_off = nullptr;
      size_t max_p6_n_exp = 0;
      for (const auto& it : exp_copies) {
        if (is_p6_eligible(it) && static_cast<size_t>(it.n_experts) > max_p6_n_exp) {
          max_p6_n_exp = static_cast<size_t>(it.n_experts);
        }
      }
      CUDA_CHECK(cudaMalloc(&d_p6_fail, 2u * sizeof(int32_t)));
      if (allow_mixed_p6 && max_p6_n_exp > 0) {
        CUDA_CHECK(cudaMalloc(&d_tmp_exp_off, 2u * max_p6_n_exp * sizeof(int64_t)));
      }
      std::vector<int64_t> h_all_p6_off;
      std::vector<uint8_t> h_bo_g, h_bo_u;
      std::vector<int64_t> h_off_g, h_off_u;
      size_t cur_dst_off = 0;
      size_t cur_meta_off = 0;
      bool p6_overflow = false;
      auto ensure_stage = [&](uint8_t*& buf, size_t& cap, size_t need) -> bool {
        if (cap >= need) return true;
        if (buf) { CUDA_CHECK(cudaFree(buf)); buf = nullptr; cap = 0; }
        if (cudaMalloc(&buf, need) != cudaSuccess || !buf) return false;
        cap = need;
        return true;
      };
      auto build_mixed_offs = [](const std::vector<uint8_t>& h_bo, int32_t rows, int32_t p6_rb, int32_t src_rb,
                                 std::vector<int64_t>& out_off) -> size_t {
        const size_t n_exp = h_bo.size();
        out_off.resize(n_exp);
        const size_t p6_eb  = static_cast<size_t>(rows) * static_cast<size_t>(p6_rb);
        const size_t raw_eb = static_cast<size_t>(rows) * static_cast<size_t>(src_rb);
        size_t pos = 0;
        for (size_t e = 0; e < n_exp; ++e) {
          out_off[e] = static_cast<int64_t>(pos);
          const size_t eb = (h_bo[e] == 0xFFu) ? raw_eb : p6_eb;
          pos = (pos + eb + 255ULL) & ~size_t(255ULL);
        }
        return pos;
      };
      auto evict_item = [&](const MoeCopyItem& it) {
        const size_t evict_bytes = (it.src_nbytes > 0) ? it.src_nbytes : it.nbytes;
        if (it.shard_idx >= 0 && it.shard_idx < n_shards && eng->shards[it.shard_idx].owned_mmap && evict_bytes >= (16ULL << 20)) {
          const size_t t_beg = static_cast<size_t>(it.file_offset);
          const size_t t_end = t_beg + evict_bytes;
          const bool overlaps_ple = (it.shard_idx == ple_sh) && (t_beg < ple_end && t_end > ple_beg);
          if (!overlaps_ple) {
            drop_file_cache_range(eng->shards[it.shard_idx].fd, eng->shards[it.shard_idx].ptr,
                                  eng->shards[it.shard_idx].size, t_beg, evict_bytes);
          }
        }
      };
      // Process slabs: pair (gate, up) within each layer (uniform P6 when all pass, per-expert MIXED_P6
      // when >=1 expert passes with per-expert byte offsets and 0xFFu raw outlier sentinel); down independently!
      size_t idx = 0;
      while (idx < exp_copies.size() && !p6_overflow) {
        // Detect adjacent (gate, up) pair of the same layer
        bool is_gu_pair = false;
        if (idx + 1 < exp_copies.size() && is_p6_eligible(exp_copies[idx]) && is_p6_eligible(exp_copies[idx + 1])) {
          for (int il = 0; il < cfg.n_layers; ++il) {
            if (exp_copies[idx].dst_desc == &eng->layers[il].ffn_gate_exps &&
                exp_copies[idx + 1].dst_desc == &eng->layers[il].ffn_up_exps) {
              is_gu_pair = true;
              break;
            }
          }
        }
        if (is_gu_pair) {
          auto& it_g = exp_copies[idx];
          auto& it_u = exp_copies[idx + 1];
          const size_t s2_bg = (static_cast<size_t>(it_g.n_experts) * sizeof(float) + 15ULL) & ~size_t(15ULL);
          const size_t bo_bg = (static_cast<size_t>(it_g.n_experts) + 15ULL) & ~size_t(15ULL);
          const size_t s2_bu = (static_cast<size_t>(it_u.n_experts) * sizeof(float) + 15ULL) & ~size_t(15ULL);
          const size_t bo_bu = (static_cast<size_t>(it_u.n_experts) + 15ULL) & ~size_t(15ULL);
          float* g_s2_p   = reinterpret_cast<float*>(new_d_p6_meta + cur_meta_off);
          uint8_t* g_bo_p = new_d_p6_meta + cur_meta_off + s2_bg;
          float* u_s2_p   = reinterpret_cast<float*>(new_d_p6_meta + cur_meta_off + s2_bg + bo_bg);
          uint8_t* u_bo_p = new_d_p6_meta + cur_meta_off + s2_bg + bo_bg + s2_bu;
          cur_meta_off += s2_bg + bo_bg + s2_bu + bo_bu;

          if (!ensure_stage(d_nv_stage, d_nv_stage_cap, it_g.src_nbytes) ||
              !ensure_stage(d_nv_stage2, d_nv_stage2_cap, it_u.src_nbytes)) {
            p6_overflow = true;
            break;
          }
          upload_range_fast(d_nv_stage, it_g, it_g.src_nbytes);
          upload_range_fast(d_nv_stage2, it_u, it_u.src_nbytes);
          CUDA_CHECK(cudaMemsetAsync(d_p6_fail, 0, 2u * sizeof(int32_t), eng->stream));
          k_check_nvfp4_slab_p6_mixed<<<static_cast<uint32_t>(it_g.n_experts), 256, 0, eng->stream>>>(
              d_nv_stage, it_g.n_experts, it_g.rows, it_g.cols, it_g.src_row_bytes, g_s2_p, g_bo_p, d_p6_fail);
          k_check_nvfp4_slab_p6_mixed<<<static_cast<uint32_t>(it_u.n_experts), 256, 0, eng->stream>>>(
              d_nv_stage2, it_u.n_experts, it_u.rows, it_u.cols, it_u.src_row_bytes, u_s2_p, u_bo_p, d_p6_fail + 1);
          int32_t h_fail[2] = {it_g.n_experts, it_u.n_experts};
          CUDA_CHECK(cudaMemcpyAsync(h_fail, d_p6_fail, 2u * sizeof(int32_t), cudaMemcpyDeviceToHost, eng->stream));
          CUDA_CHECK(cudaStreamSynchronize(eng->stream));

          const int32_t p6_rb_g = nvfp4_p6_row_bytes(it_g.cols);
          const int32_t p6_rb_u = nvfp4_p6_row_bytes(it_u.cols);
          const size_t p6_nb_g = static_cast<size_t>(it_g.n_experts) * static_cast<size_t>(it_g.rows) * static_cast<size_t>(p6_rb_g);
          const size_t p6_nb_u = static_cast<size_t>(it_u.n_experts) * static_cast<size_t>(it_u.rows) * static_cast<size_t>(p6_rb_u);
          p6_slabs_tot += 2;
          p6_src_tot += it_g.src_nbytes + it_u.src_nbytes;
          const bool can_mixed_gu =
              allow_mixed_p6 && d_tmp_exp_off != nullptr &&
              (h_fail[0] < it_g.n_experts || h_fail[1] < it_u.n_experts) &&
              it_g.src_row_bytes == it_u.src_row_bytes && (it_g.src_row_bytes & 15) == 0 &&
              it_g.src_row_bytes >= nvfp4_row_bytes(it_g.cols)
#if defined(STRATA_HAS_B32_MOE_TC) && STRATA_HAS_B32_MOE_TC
              && strata_b32_moe_tc_gu_tier(it_g.cols, it_g.src_row_bytes, it_g.rows) == B32MoeTcShapeTier::kQwen4 &&
              strata_b32_moe_tc_gu_tier(it_u.cols, it_u.src_row_bytes, it_u.rows) == B32MoeTcShapeTier::kQwen4
#endif
              ;
          if (h_fail[0] == 0 && h_fail[1] == 0) {
            const size_t off_g = cur_dst_off;
            const size_t off_u = (off_g + p6_nb_g + 255ULL) & ~size_t(255ULL);
            const size_t end_u = (off_u + p6_nb_u + 255ULL) & ~size_t(255ULL);
            if (end_u > alloc_exp_bytes) { p6_overflow = true; break; }
            k_pack_nvfp4_to_planar_p6<<<dim3(static_cast<uint32_t>(it_g.rows), static_cast<uint32_t>(it_g.n_experts)), 128, 0, eng->stream>>>(
                d_nv_stage, new_d_experts + off_g, g_bo_p, it_g.n_experts, it_g.rows, it_g.cols, it_g.src_row_bytes);
            k_pack_nvfp4_to_planar_p6<<<dim3(static_cast<uint32_t>(it_u.rows), static_cast<uint32_t>(it_u.n_experts)), 128, 0, eng->stream>>>(
                d_nv_stage2, new_d_experts + off_u, u_bo_p, it_u.n_experts, it_u.rows, it_u.cols, it_u.src_row_bytes);
            CUDA_CHECK(cudaStreamSynchronize(eng->stream));
            it_g.dst_off = off_g; it_g.dst_row_bytes = p6_rb_g; it_g.nbytes = p6_nb_g; it_g.p6_s2 = g_s2_p; it_g.p6_bo = g_bo_p; it_g.p6_off_idx = SIZE_MAX;
            it_u.dst_off = off_u; it_u.dst_row_bytes = p6_rb_u; it_u.nbytes = p6_nb_u; it_u.p6_s2 = u_s2_p; it_u.p6_bo = u_bo_p; it_u.p6_off_idx = SIZE_MAX;
            cur_dst_off = end_u;
            p6_slabs_ok += 2;
            p6_dst_tot += p6_nb_g + p6_nb_u;
          } else if (can_mixed_gu) {
            h_bo_g.resize(static_cast<size_t>(it_g.n_experts));
            h_bo_u.resize(static_cast<size_t>(it_u.n_experts));
            CUDA_CHECK(cudaMemcpyAsync(h_bo_g.data(), g_bo_p, h_bo_g.size(), cudaMemcpyDeviceToHost, eng->stream));
            CUDA_CHECK(cudaMemcpyAsync(h_bo_u.data(), u_bo_p, h_bo_u.size(), cudaMemcpyDeviceToHost, eng->stream));
            CUDA_CHECK(cudaStreamSynchronize(eng->stream));
            const size_t mix_nb_g = build_mixed_offs(h_bo_g, it_g.rows, p6_rb_g, it_g.src_row_bytes, h_off_g);
            const size_t mix_nb_u = build_mixed_offs(h_bo_u, it_u.rows, p6_rb_u, it_u.src_row_bytes, h_off_u);
            const size_t off_g = cur_dst_off;
            const size_t off_u = (off_g + mix_nb_g + 255ULL) & ~size_t(255ULL);
            const size_t end_u = (off_u + mix_nb_u + 255ULL) & ~size_t(255ULL);
            if (end_u > alloc_exp_bytes) { p6_overflow = true; break; }
            int64_t* d_off_g = d_tmp_exp_off;
            int64_t* d_off_u = d_tmp_exp_off + static_cast<size_t>(it_g.n_experts);
            CUDA_CHECK(cudaMemcpyAsync(d_off_g, h_off_g.data(), h_off_g.size() * sizeof(int64_t), cudaMemcpyHostToDevice, eng->stream));
            CUDA_CHECK(cudaMemcpyAsync(d_off_u, h_off_u.data(), h_off_u.size() * sizeof(int64_t), cudaMemcpyHostToDevice, eng->stream));
            k_pack_nvfp4_to_mixed_p6<<<dim3(static_cast<uint32_t>(it_g.rows), static_cast<uint32_t>(it_g.n_experts)), 128, 0, eng->stream>>>(
                d_nv_stage, new_d_experts + off_g, g_bo_p, d_off_g, it_g.n_experts, it_g.rows, it_g.cols, it_g.src_row_bytes);
            k_pack_nvfp4_to_mixed_p6<<<dim3(static_cast<uint32_t>(it_u.rows), static_cast<uint32_t>(it_u.n_experts)), 128, 0, eng->stream>>>(
                d_nv_stage2, new_d_experts + off_u, u_bo_p, d_off_u, it_u.n_experts, it_u.rows, it_u.cols, it_u.src_row_bytes);
            CUDA_CHECK(cudaStreamSynchronize(eng->stream));
            const size_t idx_g = h_all_p6_off.size();
            h_all_p6_off.insert(h_all_p6_off.end(), h_off_g.begin(), h_off_g.end());
            const size_t idx_u = h_all_p6_off.size();
            h_all_p6_off.insert(h_all_p6_off.end(), h_off_u.begin(), h_off_u.end());
            it_g.dst_off = off_g; it_g.dst_row_bytes = it_g.src_row_bytes; it_g.nbytes = mix_nb_g; it_g.p6_s2 = g_s2_p; it_g.p6_bo = g_bo_p; it_g.p6_off_idx = idx_g;
            it_u.dst_off = off_u; it_u.dst_row_bytes = it_u.src_row_bytes; it_u.nbytes = mix_nb_u; it_u.p6_s2 = u_s2_p; it_u.p6_bo = u_bo_p; it_u.p6_off_idx = idx_u;
            cur_dst_off = end_u;
            p6_slabs_ok += 2;
            p6_slabs_mixed += (h_fail[0] > 0 ? 1u : 0u) + (h_fail[1] > 0 ? 1u : 0u);
            p6_outliers_raw += static_cast<size_t>(h_fail[0] + h_fail[1]);
            p6_dst_tot += mix_nb_g + mix_nb_u;
          } else {
            const size_t off_g = cur_dst_off;
            const size_t off_u = (off_g + it_g.nbytes + 255ULL) & ~size_t(255ULL);
            const size_t end_u = (off_u + it_u.nbytes + 255ULL) & ~size_t(255ULL);
            if (end_u > alloc_exp_bytes) { p6_overflow = true; break; }
            CUDA_CHECK(cudaMemcpyAsync(new_d_experts + off_g, d_nv_stage, it_g.nbytes, cudaMemcpyDeviceToDevice, eng->stream));
            CUDA_CHECK(cudaMemcpyAsync(new_d_experts + off_u, d_nv_stage2, it_u.nbytes, cudaMemcpyDeviceToDevice, eng->stream));
            CUDA_CHECK(cudaStreamSynchronize(eng->stream));
            it_g.dst_off = off_g; it_g.p6_s2 = nullptr; it_g.p6_bo = nullptr; it_g.p6_off_idx = SIZE_MAX;
            it_u.dst_off = off_u; it_u.p6_s2 = nullptr; it_u.p6_bo = nullptr; it_u.p6_off_idx = SIZE_MAX;
            cur_dst_off = end_u;
            p6_dst_tot += it_g.nbytes + it_u.nbytes;
          }
          evict_item(it_g);
          evict_item(it_u);
          idx += 2;
        } else if (is_p6_eligible(exp_copies[idx])) {
          auto& it = exp_copies[idx];
          const size_t s2_b = (static_cast<size_t>(it.n_experts) * sizeof(float) + 15ULL) & ~size_t(15ULL);
          const size_t bo_b = (static_cast<size_t>(it.n_experts) + 15ULL) & ~size_t(15ULL);
          float* d_s2_p   = reinterpret_cast<float*>(new_d_p6_meta + cur_meta_off);
          uint8_t* d_bo_p = new_d_p6_meta + cur_meta_off + s2_b;
          cur_meta_off += s2_b + bo_b;

          if (!ensure_stage(d_nv_stage, d_nv_stage_cap, it.src_nbytes)) { p6_overflow = true; break; }
          upload_range_fast(d_nv_stage, it, it.src_nbytes);
          CUDA_CHECK(cudaMemsetAsync(d_p6_fail, 0, sizeof(int32_t), eng->stream));
          k_check_nvfp4_slab_p6_mixed<<<static_cast<uint32_t>(it.n_experts), 256, 0, eng->stream>>>(
              d_nv_stage, it.n_experts, it.rows, it.cols, it.src_row_bytes, d_s2_p, d_bo_p, d_p6_fail);
          int32_t h_fail = it.n_experts;
          CUDA_CHECK(cudaMemcpyAsync(&h_fail, d_p6_fail, sizeof(int32_t), cudaMemcpyDeviceToHost, eng->stream));
          CUDA_CHECK(cudaStreamSynchronize(eng->stream));

          const int32_t p6_rb = nvfp4_p6_row_bytes(it.cols);
          const size_t p6_nb = static_cast<size_t>(it.n_experts) * static_cast<size_t>(it.rows) * static_cast<size_t>(p6_rb);
          p6_slabs_tot += 1;
          p6_src_tot += it.src_nbytes;
          const bool can_mixed_dn =
              allow_mixed_p6 && d_tmp_exp_off != nullptr &&
              h_fail > 0 && h_fail < it.n_experts &&
              (it.src_row_bytes & 15) == 0 && it.src_row_bytes >= nvfp4_row_bytes(it.cols)
#if defined(STRATA_HAS_B32_MOE_TC) && STRATA_HAS_B32_MOE_TC
              && strata_b32_moe_tc_down_tier(it.cols, it.src_row_bytes, it.rows) == B32MoeTcShapeTier::kQwen4
#endif
              ;
          if (h_fail == 0) {
            const size_t off_d = cur_dst_off;
            const size_t end_d = (off_d + p6_nb + 255ULL) & ~size_t(255ULL);
            if (end_d > alloc_exp_bytes) { p6_overflow = true; break; }
            k_pack_nvfp4_to_planar_p6<<<dim3(static_cast<uint32_t>(it.rows), static_cast<uint32_t>(it.n_experts)), 128, 0, eng->stream>>>(
                d_nv_stage, new_d_experts + off_d, d_bo_p, it.n_experts, it.rows, it.cols, it.src_row_bytes);
            CUDA_CHECK(cudaStreamSynchronize(eng->stream));
            it.dst_off = off_d; it.dst_row_bytes = p6_rb; it.nbytes = p6_nb; it.p6_s2 = d_s2_p; it.p6_bo = d_bo_p; it.p6_off_idx = SIZE_MAX;
            cur_dst_off = end_d;
            p6_slabs_ok += 1;
            p6_dst_tot += p6_nb;
          } else if (can_mixed_dn) {
            h_bo_g.resize(static_cast<size_t>(it.n_experts));
            CUDA_CHECK(cudaMemcpyAsync(h_bo_g.data(), d_bo_p, h_bo_g.size(), cudaMemcpyDeviceToHost, eng->stream));
            CUDA_CHECK(cudaStreamSynchronize(eng->stream));
            const size_t mix_nb = build_mixed_offs(h_bo_g, it.rows, p6_rb, it.src_row_bytes, h_off_g);
            const size_t off_d = cur_dst_off;
            const size_t end_d = (off_d + mix_nb + 255ULL) & ~size_t(255ULL);
            if (end_d > alloc_exp_bytes) { p6_overflow = true; break; }
            CUDA_CHECK(cudaMemcpyAsync(d_tmp_exp_off, h_off_g.data(), h_off_g.size() * sizeof(int64_t), cudaMemcpyHostToDevice, eng->stream));
            k_pack_nvfp4_to_mixed_p6<<<dim3(static_cast<uint32_t>(it.rows), static_cast<uint32_t>(it.n_experts)), 128, 0, eng->stream>>>(
                d_nv_stage, new_d_experts + off_d, d_bo_p, d_tmp_exp_off, it.n_experts, it.rows, it.cols, it.src_row_bytes);
            CUDA_CHECK(cudaStreamSynchronize(eng->stream));
            const size_t idx_d = h_all_p6_off.size();
            h_all_p6_off.insert(h_all_p6_off.end(), h_off_g.begin(), h_off_g.end());
            it.dst_off = off_d; it.dst_row_bytes = it.src_row_bytes; it.nbytes = mix_nb; it.p6_s2 = d_s2_p; it.p6_bo = d_bo_p; it.p6_off_idx = idx_d;
            cur_dst_off = end_d;
            p6_slabs_ok += 1;
            p6_slabs_mixed += 1;
            p6_outliers_raw += static_cast<size_t>(h_fail);
            p6_dst_tot += mix_nb;
          } else {
            const size_t off_d = cur_dst_off;
            const size_t end_d = (off_d + it.nbytes + 255ULL) & ~size_t(255ULL);
            if (end_d > alloc_exp_bytes) { p6_overflow = true; break; }
            CUDA_CHECK(cudaMemcpyAsync(new_d_experts + off_d, d_nv_stage, it.nbytes, cudaMemcpyDeviceToDevice, eng->stream));
            CUDA_CHECK(cudaStreamSynchronize(eng->stream));
            it.dst_off = off_d; it.p6_s2 = nullptr; it.p6_bo = nullptr; it.p6_off_idx = SIZE_MAX;
            cur_dst_off = end_d;
            p6_dst_tot += it.nbytes;
          }
          evict_item(it);
          idx += 1;
        } else {
          auto& it = exp_copies[idx];
          const size_t off_d = cur_dst_off;
          const size_t end_d = (off_d + it.nbytes + 255ULL) & ~size_t(255ULL);
          if (end_d > alloc_exp_bytes) { p6_overflow = true; break; }
          upload_range_fast(new_d_experts + off_d, it, it.nbytes);
          CUDA_CHECK(cudaStreamSynchronize(eng->stream));
          it.dst_off = off_d; it.p6_s2 = nullptr; it.p6_bo = nullptr; it.p6_off_idx = SIZE_MAX;
          cur_dst_off = end_d;
          evict_item(it);
          idx += 1;
        }
      }
      if (d_nv_stage2)   { CUDA_CHECK(cudaFree(d_nv_stage2)); d_nv_stage2 = nullptr; }
      if (d_p6_fail)     { CUDA_CHECK(cudaFree(d_p6_fail)); d_p6_fail = nullptr; }
      if (d_tmp_exp_off) { CUDA_CHECK(cudaFree(d_tmp_exp_off)); d_tmp_exp_off = nullptr; }
      if (!p6_overflow && !h_all_p6_off.empty()) {
        const size_t off_bytes = h_all_p6_off.size() * sizeof(int64_t);
        if (cudaMalloc(&new_d_p6_off, off_bytes) != cudaSuccess || !new_d_p6_off) {
          (void)cudaGetLastError();
          new_d_p6_off = nullptr;
          p6_overflow = true;
        } else {
          CUDA_CHECK(cudaMemcpyAsync(new_d_p6_off, h_all_p6_off.data(), off_bytes,
                                     cudaMemcpyHostToDevice, eng->stream));
          CUDA_CHECK(cudaStreamSynchronize(eng->stream));
        }
      }
      if (p6_overflow) {
        // Clean fallback to standard NVFP4 allocation if a model exceeds P6 headroom
        if (d_nv_stage) { CUDA_CHECK(cudaFree(d_nv_stage)); d_nv_stage = nullptr; d_nv_stage_cap = 0; }
        if (new_d_p6_meta) { CUDA_CHECK(cudaFree(new_d_p6_meta)); new_d_p6_meta = nullptr; }
        if (new_d_p6_off)  { CUDA_CHECK(cudaFree(new_d_p6_off));  new_d_p6_off = nullptr; }
        if (alloc_new_experts(exp_total) != cudaSuccess) {
          for (int dfd : direct_fds) if (dfd >= 0) close(dfd);
          free_io_bufs();
          return false;
        }
        size_t reset_off = 0;
        for (auto& it : exp_copies) {
          it.dst_off = reset_off;
          it.dst_row_bytes = it.src_row_bytes;
          it.nbytes = it.src_nbytes;
          it.p6_s2 = nullptr;
          it.p6_bo = nullptr;
          it.p6_off_idx = SIZE_MAX;
          reset_off = (reset_off + it.nbytes + 255ULL) & ~size_t(255ULL);
          upload_range_fast(new_d_experts + it.dst_off, it, it.nbytes);
          CUDA_CHECK(cudaStreamSynchronize(eng->stream));
          evict_item(it);
        }
        want_p6_repack = false;
      } else {
        if (d_nv_stage) { CUDA_CHECK(cudaFree(d_nv_stage)); d_nv_stage = nullptr; d_nv_stage_cap = 0; }
      }
    } else
#endif
    {
    for (const auto& it : exp_copies) {
      if (it.quant_nvfp4_to_sub4 != 0) {
        if (d_nv_stage_cap < it.src_nbytes) {
          if (d_nv_stage) CUDA_CHECK(cudaFree(d_nv_stage));
          if (cudaMalloc(&d_nv_stage, it.src_nbytes) != cudaSuccess) {
            for (int dfd : direct_fds) if (dfd >= 0) close(dfd);
            free_io_bufs();
            free_new_experts();
            return false;
          }
          d_nv_stage_cap = it.src_nbytes;
        }
        upload_range_fast(d_nv_stage, it, it.src_nbytes);
#ifdef STRATA_HIP_AMD
        if (it.quant_nvfp4_to_sub4 == GGML_I4_H) {
          if (strata_hip_i4h_pb_enabled()) {
            const int blk = ((it.cols & 255) == 0) ? 256 : 128;
            const uint32_t g_pb = static_cast<uint32_t>((static_cast<int64_t>(it.total_rows) * (it.cols / blk) + 7) >> 3);
            k_rdna35_convert_nvfp4_to_i4h<<<g_pb, 256, 0, eng->stream>>>(
                d_nv_stage, it.src_row_bytes, new_d_experts + it.dst_off, it.dst_row_bytes,
                it.total_rows, it.cols);
          } else {
            k_rdna35_convert_nvfp4_to_i4h_1sc_all<<<static_cast<uint32_t>(it.total_rows), 256, 0, eng->stream>>>(
                d_nv_stage, it.src_row_bytes, new_d_experts + it.dst_off, it.dst_row_bytes,
                it.total_rows, it.cols);
          }
        } else if (it.quant_nvfp4_to_sub4 == GGML_Q3_H) {
          k_rdna35_convert_nvfp4_to_q3h_1sc_all<<<static_cast<uint32_t>(it.total_rows), 256, 0, eng->stream>>>(
              d_nv_stage, it.src_row_bytes, new_d_experts + it.dst_off, it.dst_row_bytes,
              it.total_rows, it.cols);
        } else if (it.quant_nvfp4_to_sub4 == GGML_Q2_H) {
          k_rdna35_convert_nvfp4_to_q2h_1sc_all<<<static_cast<uint32_t>(it.total_rows), 256, 0, eng->stream>>>(
              d_nv_stage, it.src_row_bytes, new_d_experts + it.dst_off, it.dst_row_bytes,
              it.total_rows, it.cols);
        } else
#endif
        if (it.quant_nvfp4_to_sub4 == GGML_Q3_32) {
          const int blocks = (it.total_rows + 7) >> 3;
          k_quant_nvfp4_to_sub4_rows<GGML_Q3_32><<<blocks, 256, 0, eng->stream>>>(
              d_nv_stage, it.src_row_bytes, new_d_experts + it.dst_off, it.dst_row_bytes,
              it.total_rows, it.cols);
        } else {
          const int blocks = (it.total_rows + 7) >> 3;
          k_quant_nvfp4_to_sub4_rows<GGML_Q2_16><<<blocks, 256, 0, eng->stream>>>(
              d_nv_stage, it.src_row_bytes, new_d_experts + it.dst_off, it.dst_row_bytes,
              it.total_rows, it.cols);
        }
        CUDA_CHECK(cudaStreamSynchronize(eng->stream));
        sub4_slabs += 1;
        sub4_src_tot += it.src_nbytes;
        sub4_dst_tot += it.nbytes;
      } else {
        upload_range_fast(new_d_experts + it.dst_off, it, it.nbytes);
        CUDA_CHECK(cudaStreamSynchronize(eng->stream));
      }
      const size_t evict_bytes = (it.src_nbytes > 0) ? it.src_nbytes : it.nbytes;
      if (it.shard_idx >= 0 && it.shard_idx < n_shards && eng->shards[it.shard_idx].owned_mmap && evict_bytes >= (16ULL << 20)) {
        const size_t t_beg = static_cast<size_t>(it.file_offset);
        const size_t t_end = t_beg + evict_bytes;
        const bool overlaps_ple = (it.shard_idx == ple_sh) && (t_beg < ple_end && t_end > ple_beg);
        if (!overlaps_ple) {
          drop_file_cache_range(eng->shards[it.shard_idx].fd, eng->shards[it.shard_idx].ptr,
                                eng->shards[it.shard_idx].size, t_beg, evict_bytes);
        }
      }
    }
    }
    for (int dfd : direct_fds) {
      if (dfd >= 0) close(dfd);
    }
    if (want_p6_repack && p6_slabs_ok > 0) {
      const double p6_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_conv0).count();
      const double saved_b = static_cast<double>(p6_src_tot) - static_cast<double>(p6_dst_tot);
      if (p6_slabs_mixed > 0) {
        fprintf(stderr,
                "[STRATA-MOE-P6] Repacked %zu/%zu NVFP4 MoE slabs (%zu mixed-P6, %zu outlier experts raw) -> 100%% bit-exact Planar-P6 (4.375 bpw) in %.2fs (%.2f GiB -> %.2f GiB, saved %.2f GiB VRAM = %.2f%% less MoE DRAM! %s)\n",
                p6_slabs_ok, p6_slabs_tot, p6_slabs_mixed, p6_outliers_raw, p6_sec,
                static_cast<double>(p6_src_tot) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(p6_dst_tot) / (1024.0 * 1024.0 * 1024.0),
                saved_b / (1024.0 * 1024.0 * 1024.0),
                100.0 * saved_b / std::max<double>(1.0, static_cast<double>(p6_src_tot)),
                used_direct_shard ? "O_DIRECT" : "pread");
      } else {
        fprintf(stderr,
                "[STRATA-MOE-P6] Repacked %zu/%zu NVFP4 MoE slabs -> 100%% bit-exact Planar-P6 (4.375 bpw) in %.2fs (%.2f GiB -> %.2f GiB, saved %.2f GiB VRAM = %.2f%% less MoE DRAM! %s)\n",
                p6_slabs_ok, p6_slabs_tot, p6_sec,
                static_cast<double>(p6_src_tot) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(p6_dst_tot) / (1024.0 * 1024.0 * 1024.0),
                saved_b / (1024.0 * 1024.0 * 1024.0),
                100.0 * saved_b / std::max<double>(1.0, static_cast<double>(p6_src_tot)),
                used_direct_shard ? "O_DIRECT" : "pread");
      }
    } else if (d_nv_stage) {
      CUDA_CHECK(cudaFree(d_nv_stage));
      d_nv_stage = nullptr;
      const double conv_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_conv0).count();
      fprintf(stderr,
              "[STRATA-MOE-%s] Converted %zu routed MoE slabs NVFP4 -> %s in %.2fs (%.2f GiB -> %.2f GiB, saved %.2f GiB = %.3fx less MoE DRAM! %s)\n",
              is_hotswap ? "HOTSWAP" : "SUB4",
              sub4_slabs,
              (target_sub4_qtype == GGML_I4_H)  ? "I4_H" :
                    (target_sub4_qtype == GGML_Q3_H)  ? "Q3_H" :
                    (target_sub4_qtype == GGML_Q2_H)  ? "Q2_H" :
              (target_sub4_qtype == GGML_Q3_32) ? "Q3_32" : "Q2_16",
              conv_sec,
              static_cast<double>(sub4_src_tot) / (1024.0 * 1024.0 * 1024.0),
              static_cast<double>(sub4_dst_tot) / (1024.0 * 1024.0 * 1024.0),
              static_cast<double>(sub4_src_tot - sub4_dst_tot) / (1024.0 * 1024.0 * 1024.0),
              static_cast<double>(sub4_src_tot) / std::max<double>(1.0, static_cast<double>(sub4_dst_tot)),
              used_direct_shard ? "O_DIRECT" : "pread");
    } else if (have_pinned_io && exp_total > 0) {
      const double load_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_conv0).count();
      const double gib = static_cast<double>(exp_total) / (1024.0 * 1024.0 * 1024.0);
      fprintf(stderr,
              "[STRATA-MOE-%s] Loaded %zu NVFP4 MoE slabs in %.2fs (%.2f GiB @ %.2f GiB/s, %s, 0 B page cache)\n",
              is_hotswap ? "HOTSWAP" : "LOAD",
              exp_copies.size(), load_sec, gib, gib / std::max(1e-6, load_sec),
              used_direct_shard ? "O_DIRECT" : "pread");
    }

    // Atomically persist converted Q3_32/Q2_16 MoE weights to NVMe cache for ~4.3s subsequent loads/hotswaps!
    if (use_sub4_cache && sub4_slabs > 0 && alloc_io_bufs()) {
      const auto t_save0 = std::chrono::steady_clock::now();
      const std::string tmp_path = sub4_cache_path + ".tmp." + std::to_string(static_cast<long>(getpid()));
      bool direct_wr = false;
      int wfd = -1;
#ifdef O_DIRECT
      wfd = open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_DIRECT, 0644);
      if (wfd >= 0) direct_wr = true;
#endif
      if (wfd < 0) {
        wfd = open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
#if defined(F_NOCACHE)
        if (wfd >= 0) (void)fcntl(wfd, F_NOCACHE, 1);
#endif
      }
      if (wfd < 0) {
        fprintf(stderr, "[STRATA-MOE-SUB4] Warning: cannot create NVMe cache %s (errno=%d); continuing without saving cache\n",
                tmp_path.c_str(), errno);
      } else {
        memset(h_io_buf[0], 0, sizeof(Sub4CacheHeader));
        bool wr_ok = pwrite_all(wfd, h_io_buf[0], sizeof(Sub4CacheHeader), 0);
        uint64_t crc_head = 14695981039346656037ULL;
        uint64_t crc_tail = 14695981039346656037ULL;
        const size_t tail_beg = exp_total - kCrcEdgeBytes;
        const size_t n_chunks = (exp_padded_total + kIoChunk - 1) / kIoChunk;
        if (wr_ok && n_chunks > 0) {
          auto launch_d2h = [&](size_t ci) {
            const int b = static_cast<int>(ci & 1u);
            const size_t pos = ci * kIoChunk;
            const size_t cp_bytes = (pos < exp_total) ? std::min(kIoChunk, exp_total - pos) : 0;
            if (cp_bytes > 0) {
              CUDA_CHECK(cudaMemcpyAsync(h_io_buf[b], new_d_experts + pos, cp_bytes,
                                         cudaMemcpyDeviceToHost, eng->copy_stream));
            }
            CUDA_CHECK(cudaEventRecord(io_ev[b], eng->copy_stream));
          };
          launch_d2h(0);
          for (size_t ci = 0; ci < n_chunks && wr_ok; ++ci) {
            const int b = static_cast<int>(ci & 1u);
            const size_t pos = ci * kIoChunk;
            const size_t wr_bytes = std::min(kIoChunk, exp_padded_total - pos);
            const size_t cp_bytes = (pos < exp_total) ? std::min(kIoChunk, exp_total - pos) : 0;
            CUDA_CHECK(cudaEventSynchronize(io_ev[b]));
            if (ci + 1 < n_chunks) launch_d2h(ci + 1);
            uint8_t* bp = static_cast<uint8_t*>(h_io_buf[b]);
            if (wr_bytes > cp_bytes) memset(bp + cp_bytes, 0, wr_bytes - cp_bytes);
            if (pos < kCrcEdgeBytes && cp_bytes > 0) {
              const size_t take = std::min(cp_bytes, kCrcEdgeBytes - pos);
              crc_head = fnv1a_update(crc_head, bp, take);
            }
            if (cp_bytes > 0 && pos + cp_bytes > tail_beg) {
              const size_t ov_beg = (pos < tail_beg) ? (tail_beg - pos) : 0;
              crc_tail = fnv1a_update(crc_tail, bp + ov_beg, cp_bytes - ov_beg);
            }
            if (!pwrite_all(wfd, bp, wr_bytes, static_cast<off_t>(sizeof(Sub4CacheHeader) + pos))) {
              wr_ok = false;
              break;
            }
#ifdef __linux__
            if (!direct_wr) {
              (void)posix_fadvise(wfd, static_cast<off_t>(sizeof(Sub4CacheHeader) + pos),
                                  static_cast<off_t>(wr_bytes), POSIX_FADV_DONTNEED);
            }
#endif
          }
          CUDA_CHECK(cudaStreamSynchronize(eng->copy_stream));
        }
        if (wr_ok) {
          Sub4CacheHeader hdr{};
          memcpy(hdr.magic, "STMQ3C01", 8);
          hdr.version = 1u;
          hdr.qtype = target_sub4_qtype;
          hdr.exp_total = exp_total;
          hdr.padded_total = exp_padded_total;
          hdr.n_items = exp_copies.size();
          hdr.sub4_slabs = sub4_slabs;
          hdr.sub4_src_tot = sub4_src_tot;
          hdr.sub4_dst_tot = sub4_dst_tot;
          hdr.layout_hash = expected_layout_hash;
          hdr.crc_head = crc_head;
          hdr.crc_tail = crc_tail;
          memcpy(h_io_buf[0], &hdr, sizeof(Sub4CacheHeader));
          wr_ok = pwrite_all(wfd, h_io_buf[0], sizeof(Sub4CacheHeader), 0) && (fsync(wfd) == 0);
        }
        const int saved_err = errno;
        close(wfd);
        if (wr_ok && rename(tmp_path.c_str(), sub4_cache_path.c_str()) == 0) {
          const double save_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_save0).count();
          const double gib = static_cast<double>(exp_total) / (1024.0 * 1024.0 * 1024.0);
          fprintf(stderr, "[STRATA-MOE-SUB4] Saved %s NVMe cache %s in %.2fs (%.2f GiB @ %.2f GiB/s, %s)\n",
                  (target_sub4_qtype == GGML_I4_H)  ? "I4_H" :
                    (target_sub4_qtype == GGML_Q3_H)  ? "Q3_H" :
                    (target_sub4_qtype == GGML_Q2_H)  ? "Q2_H" :
              (target_sub4_qtype == GGML_Q3_32) ? "Q3_32" : "Q2_16",
                  sub4_cache_path.c_str(), save_sec, gib, gib / std::max(1e-6, save_sec),
                  direct_wr ? "O_DIRECT" : "pwrite");
        } else {
          unlink(tmp_path.c_str());
          fprintf(stderr, "[STRATA-MOE-SUB4] Warning: failed writing NVMe cache %s (errno=%d); removed partial file\n",
                  sub4_cache_path.c_str(), saved_err);
        }
      }
    }
  }
  free_io_bufs();

  // Commit descriptors & per-layer expert strides atomically!
  if (eng->d_experts_p6_meta) {
    cudaFree(eng->d_experts_p6_meta);
    eng->d_experts_p6_meta = nullptr;
  }
  if (eng->d_experts_p6_off) {
    cudaFree(eng->d_experts_p6_off);
    eng->d_experts_p6_off = nullptr;
  }
  eng->free_vmm_weight_slab(eng->vmm_experts_slab, eng->d_experts);
  eng->vmm_experts_slab = std::move(new_exp_slab);
  eng->d_experts = new_d_experts;
  eng->d_experts_p6_meta = new_d_p6_meta;
  eng->d_experts_p6_off = new_d_p6_off;
  eng->d_experts_bytes = want_p6_repack ? alloc_exp_bytes : exp_total;
  eng->moe_sub4_qtype = target_sub4_qtype;
  for (int il = 0; il < cfg.n_layers; ++il) {
    eng->layers[il].gate_exp_off_dev = nullptr;
    eng->layers[il].up_exp_off_dev   = nullptr;
    eng->layers[il].down_exp_off_dev = nullptr;
  }
  for (const auto& it : exp_copies) {
    it.dst_desc->qtype = it.dst_qtype;
    it.dst_desc->rows = it.rows;
    it.dst_desc->cols = it.cols;
    it.dst_desc->row_bytes = it.dst_row_bytes;
    it.dst_desc->ptr = eng->d_experts + it.dst_off;
    it.dst_desc->p6_exp_s2 = it.p6_s2;
    it.dst_desc->p6_exp_base_off = it.p6_bo;
    if (it.dst_off_slot != nullptr) {
      *it.dst_off_slot = (new_d_p6_off != nullptr && it.p6_off_idx != SIZE_MAX)
                             ? (new_d_p6_off + it.p6_off_idx)
                             : nullptr;
    }
  }
  for (int il = 0; il < cfg.n_layers; ++il) {
    auto& L = eng->layers[il];
    L.gate_exp_bytes = static_cast<int64_t>(L.ffn_gate_exps.rows) * L.ffn_gate_exps.row_bytes;
    L.up_exp_bytes   = static_cast<int64_t>(L.ffn_up_exps.rows)   * L.ffn_up_exps.row_bytes;
    L.down_exp_bytes = static_cast<int64_t>(L.ffn_down_exps.rows) * L.ffn_down_exps.row_bytes;
  }

  // Evict ALL non-PLE file page cache across every shard (including non-PLE regions of the PLE shard!)
  evict_non_ple_shard_cache(eng);
  return true;
}
#endif  // __CUDACC__

// -----------------------------------------------------------------------------
// Engine Initialization (Maps Shards, Packs Pinned Cold Arena, Places MTP & Cache)
// -----------------------------------------------------------------------------

static bool init_engine(Qwen38Engine* eng, const Qwen38Config& cfg,
                        const LayerSpec* lspecs, const SplinePack& splines,
                        int32_t n_shards, const char* const* shard_paths,
                        const uint8_t* const* mem_shards, const int64_t* mem_sizes,
                        int32_t ep_rank = 0, int32_t ep_size = 1,
                        int32_t device_id = -1, int32_t group_id = 0) {
  eng->cfg = cfg;
  eng->engine_cfg = qwen_config_load_from_env();
  eng->has_mtp = (cfg.has_mtp != 0 && cfg.mtp_eh_proj.nbytes > 0);
  if (ep_size < 1 || ep_rank < 0 || ep_rank >= ep_size) {
    fprintf(stderr, "Invalid EP rank/size: rank=%d size=%d\n", ep_rank, ep_size);
    return false;
  }
  if (ep_size > 1 && (cfg.n_experts % ep_size) != 0) {
    fprintf(stderr, "EP size %d must evenly divide n_experts=%d\n", ep_size, cfg.n_experts);
    return false;
  }
  eng->ep_rank = ep_rank;
  eng->ep_size = ep_size;
  eng->ep_e_local = (ep_size > 1) ? (cfg.n_experts / ep_size) : cfg.n_experts;
  eng->ep_e_beg = ep_rank * eng->ep_e_local;
  eng->dist_device_id = device_id;
  eng->dist_group_id = group_id;
  if (ep_size > 1) {
    eng->dist_group = neutr_dist::GroupRegistry::instance().acquire(group_id, ep_size);
#ifdef STRATA_GPU
    if (cfg.use_cuda) {
      const size_t init_elems = static_cast<size_t>(kMaxPrefillChunk) * static_cast<size_t>(cfg.hidden);
      if (!eng->dist_group->register_rank_cuda(ep_rank, device_id, init_elems)) {
        fprintf(stderr, "Failed to register CUDA EP rank %d (dev=%d)\n", ep_rank, device_id);
        return false;
      }
      eng->dist_device_id = eng->dist_group->dev_ids[ep_rank];
    } else {
      eng->dist_group->register_rank_cpu(ep_rank);
    }
#else
    eng->dist_group->register_rank_cpu(ep_rank);
#endif
  }
  bool want_nvfp4_kv = false;
  if (const char* ev = getenv("STRATA_KV_NVFP4")) want_nvfp4_kv = (atoi(ev) != 0);
  eng->use_nvfp4_kv = cfg.use_cuda && want_nvfp4_kv && (cfg.head_dim >= 16) && ((cfg.head_dim & 15) == 0);
  bool want_fp8_kv = (!eng->use_nvfp4_kv) && (cfg.max_context > 131200);
  if (!eng->use_nvfp4_kv) {
    if (const char* ev = getenv("STRATA_KV_FP8")) want_fp8_kv = (atoi(ev) != 0);
  }
  eng->use_fp8_kv = cfg.use_cuda && (!eng->use_nvfp4_kv) && want_fp8_kv;
  bool want_fp16_kv = (!eng->use_nvfp4_kv) && (!eng->use_fp8_kv);
  if (!eng->use_nvfp4_kv && !eng->use_fp8_kv) {
    if (const char* ev = getenv("STRATA_KV_FP16")) want_fp16_kv = (atoi(ev) != 0);
  }
  eng->use_fp16_kv = cfg.use_cuda && (!eng->use_nvfp4_kv) && (!eng->use_fp8_kv) && want_fp16_kv;
  bool want_splitk = (cfg.max_context > 4096) || eng->use_fp16_kv || eng->use_fp8_kv || eng->use_nvfp4_kv;
  if (const char* ev = getenv("STRATA_SPLITK_ATTN")) want_splitk = (atoi(ev) != 0);
  eng->use_splitk_attn = cfg.use_cuda && want_splitk;
  // Native context auto-detect: Qwen4-35B-A3B (40L, H=2048, E=256) is native 1,048,576; Qwen3.8-Flash-Next is native 262,144!
  float orig_max_pos = (cfg.n_layers == 40 && cfg.hidden == 2048 && cfg.n_experts == 256) ? 1048576.0f : 262144.0f;
  if (const char* ev = getenv("STRATA_ORIG_MAX_POS")) {
    const float omp = static_cast<float>(atof(ev));
    if (omp >= 32768.0f && omp <= 4194304.0f) orig_max_pos = omp;
  }
  eng->orig_max_pos = orig_max_pos;
  eng->yarn_factor = (static_cast<float>(cfg.max_context) > orig_max_pos + 256.0f)
      ? std::max(1.0f, static_cast<float>(cfg.max_context) / orig_max_pos)
      : 1.0f;
  bool yarn_explicit_env = false;
  if (const char* ev = getenv("STRATA_YARN_FACTOR")) {
    const float yf = static_cast<float>(atof(ev));
    if (yf >= 1.0f && yf <= 32.0f) {
      eng->yarn_factor = yf;
      yarn_explicit_env = true;
    }
  }
  bool want_dyn_yarn = (eng->yarn_factor > 1.0001f) && !yarn_explicit_env;
  if (const char* ev = getenv("STRATA_DYNAMIC_YARN")) {
    want_dyn_yarn = (atoi(ev) != 0) && (eng->yarn_factor > 1.0001f);
  }
  eng->dynamic_yarn_enabled = want_dyn_yarn;
  eng->cur_single_yarn_factor = eng->dynamic_yarn_enabled ? 1.0f : eng->yarn_factor;
  fprintf(stderr, "[STRATA-CTX] max_context=%d orig_max_pos=%.0f max_yarn=%.2fx dynamic_yarn=%d kv_dtype=%s\n",
          cfg.max_context, eng->orig_max_pos, eng->yarn_factor, eng->dynamic_yarn_enabled ? 1 : 0,
          eng->use_nvfp4_kv ? "nvfp4" : (eng->use_fp8_kv ? "fp8" : (eng->use_fp16_kv ? "fp16" : "fp32")));
  if (const char* ev = getenv("STRATA_BATCH_SPEC_MIN_P")) {
    eng->batch_spec_min_p = static_cast<float>(atof(ev));
  }
  if (const char* ev = getenv("STRATA_BATCH_SPEC_MIN_K")) {
    eng->batch_spec_min_k = std::max<int32_t>(0, std::min<int32_t>(strata::kMaxBatchDraftK, atoi(ev)));
  }

  eng->layer_specs.assign(lspecs, lspecs + cfg.n_layers);
  eng->layers.resize(static_cast<size_t>(cfg.n_layers));

  // Build O(1) FastSeg + 1-load direct spline tables
  build_fast_splines(splines, eng->h_spline_meta, eng->h_spline_segs, eng->h_spline_hints, eng->h_spline_direct);
  eng->h_tbl = FastSplineTables{eng->h_spline_meta, eng->h_spline_segs.data(), eng->h_spline_hints.data(), eng->h_spline_direct.data(), nullptr};

  bool want_ple_nvme = false;
  if (const char* ev = getenv("NEUTR_PLE_IO")) {
    want_ple_nvme = (strcmp(ev, "nvme") == 0 || strcmp(ev, "1") == 0 || strcmp(ev, "direct") == 0);
  }
  size_t ple_cache_mb = 512;
  if (const char* ev = getenv("NEUTR_PLE_CACHE_MB")) {
    const long v = atol(ev);
    if (v >= 0 && v <= 16384) ple_cache_mb = static_cast<size_t>(v);
  }
#ifdef STRATA_GPU
  {
#ifdef STRATA_HIP_AMD
    eng->gdn_wy64_enabled = true;
#else
    int dev_id = 0;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&dev_id) == cudaSuccess && cudaGetDeviceProperties(&prop, dev_id) == cudaSuccess) {
      eng->gdn_wy64_enabled = (prop.memoryBusWidth >= 1024);
    }
#endif
  }
  if (const char* ev = getenv("NEUTR_GDN_WY64")) {
    eng->gdn_wy64_enabled = (atoi(ev) != 0);
  }
  if (const char* ev = getenv("STRATA_V123_GDN_TC")) {
    eng->v123_gdn_tc_enabled = (atoi(ev) != 0);
  }
  if (const char* ev = getenv("STRATA_V123_MOE_SWAP")) {
    eng->v123_moe_swap_enabled = (atoi(ev) != 0);
  }
  if (const char* ev = getenv("STRATA_V123_HC_FUSED_INJ")) {
    eng->v123_hc_fused_inj_enabled = (atoi(ev) != 0);
  }
  if (const char* ev = getenv("STRATA_HC_RES_BF16")) {
    eng->hc_res_bf16_enabled = (atoi(ev) != 0);
  }
  if (const char* ev = getenv("STRATA_MOE_BF16_ACC")) {
    eng->moe_bf16_acc_enabled = (atoi(ev) != 0);
  }
  if (const char* ev = getenv("STRATA_V124_PREFILL")) {
    eng->v124_prefill_enabled = (atoi(ev) != 0);
  }
  if (const char* ev = getenv("STRATA_VERIFY_M8_MODE1")) {
    eng->v124_verify_m8_mode1 = (atoi(ev) != 0);
  }
  if (const char* ev = getenv("STRATA_V125_FUSED_MOE_NV")) {
    eng->v125_fused_moe_nv = (atoi(ev) != 0);
  }
  if (const char* ev = getenv("STRATA_V125_FUSED_HC_UP")) {
    eng->v125_fused_hc_up = (atoi(ev) != 0);
  }
  if (const char* ev = getenv("STRATA_HC_S8_MMA")) {
    eng->v125_hc_s8_mma = (atoi(ev) != 0);
  }
  if (const char* ev = getenv("STRATA_MOE_GRP_TILE")) {
    const int32_t v = atoi(ev);
    if (v >= 0 && v <= 512) {
      eng->v125_moe_grp_tile = v;
      eng->moe_grp_tile_explicit = true;
    }
  }
  if (const char* ev = getenv("STRATA_V134_FP8_PREFILL")) {
    eng->v134_fp8_prefill = (atoi(ev) != 0);
  }
  if (const char* ev = getenv("STRATA_V134_QSA_GRP10")) {
    eng->v134_qsa_grp10 = (atoi(ev) != 0);
  }
  if (const char* ev = getenv("STRATA_V135_LT_NVFP4")) {
    eng->v135_lt_mask = (atoi(ev) != 0) ? 0x1F : 0;
  }
  if (const char* ev = getenv("STRATA_V135_LT_MASK")) {
    eng->v135_lt_mask = atoi(ev);
  }
  // V13.1 Spark 100+ tok/s Paths 1-4 controls (Paths 2-4 strictly opt-in; default = 100% bit-exact lossless NVFP4!)
  if (const char* ev = getenv("STRATA_SUFFIX_MAX_K")) {
    eng->suffix_max_k = std::max<int32_t>(0, std::min<int32_t>(kMaxVerifyM - 1, atoi(ev)));
  }
  if (strata_env_str("STRATA_MOE_MASS_TAU", nullptr) != nullptr) {
    const float v = strata_env_float("STRATA_MOE_MASS_TAU", 0.0f, 0.0f, 1.0f);
    if (v > 0.0f && v < 1.0f) eng->moe_prune_mass_thresh = v;
  } else if (strata_env_str("STRATA_MOE_MASS_THRESH", nullptr) != nullptr) {
    const float v = strata_env_float("STRATA_MOE_MASS_THRESH", 0.0f, 0.0f, 1.0f);
    if (v > 0.0f && v < 1.0f) eng->moe_prune_mass_thresh = v;
  }
  if (const char* ev = getenv("STRATA_MOE_MIN_K")) {
    const int32_t v = atoi(ev);
    if (v >= 1 && v <= cfg.n_experts_used) eng->moe_prune_min_k = v;
  }
  if (const char* ev = getenv("STRATA_MOE_MAX_K")) {
    const int32_t v = atoi(ev);
    if (v >= 1 && v <= cfg.n_experts_used) eng->moe_prune_max_k = v;
  }
  if (const char* ev = getenv("STRATA_MOE_PRUNE_ALL")) {
    eng->moe_prune_all_m = (atoi(ev) != 0);
  }
#ifdef STRATA_HIP_AMD
  eng->hip_iu4_enabled = cfg.use_cuda;
  if (const char* ev = getenv("STRATA_HIP_IU4")) {
    eng->hip_iu4_enabled = (atoi(ev) != 0) && cfg.use_cuda;
  }
#endif
  if (const char* ev = getenv("STRATA_MOE_QUANT")) {
    if (strcmp(ev, "q3h") == 0 || strcmp(ev, "Q3_H") == 0 || strcmp(ev, "q3_h") == 0) {
      eng->moe_sub4_qtype = GGML_Q3_H;
    } else if (strcmp(ev, "q3") == 0) {
#ifdef STRATA_HIP_AMD
      eng->moe_sub4_qtype = GGML_Q3_H;
#else
      eng->moe_sub4_qtype = GGML_Q3_32;
#endif
    } else if (strcmp(ev, "q3_32") == 0 || strcmp(ev, "Q3_32") == 0) {
      eng->moe_sub4_qtype = GGML_Q3_32;
    } else if (strcmp(ev, "q2h") == 0 || strcmp(ev, "Q2_H") == 0 || strcmp(ev, "q2_h") == 0) {
      eng->moe_sub4_qtype = GGML_Q2_H;
    } else if (strcmp(ev, "q2") == 0) {
#ifdef STRATA_HIP_AMD
      eng->moe_sub4_qtype = GGML_Q2_H;
#else
      eng->moe_sub4_qtype = GGML_Q2_16;
#endif
    } else if (strcmp(ev, "q2_16") == 0 || strcmp(ev, "Q2_16") == 0) {
      eng->moe_sub4_qtype = GGML_Q2_16;
    } else if (strcmp(ev, "i4") == 0 || strcmp(ev, "i4h") == 0 || strcmp(ev, "I4_H") == 0) {
      eng->moe_sub4_qtype = GGML_I4_H;
    } else if (strcmp(ev, "nvfp4") == 0 || strcmp(ev, "off") == 0 || strcmp(ev, "0") == 0) {
      eng->moe_sub4_qtype = 0;
    }
  } else if (eng->hip_iu4_enabled) {
    eng->moe_sub4_qtype = GGML_I4_H;
  }
  if (eng->cfg.exec_mode == 1) {
    eng->moe_sub4_qtype = 0;
  }
  if (const char* ev = getenv("STRATA_HC_NVFP4")) {
    eng->hc_nvfp4_enabled = (atoi(ev) != 0) && cfg.use_cuda;
  }
  // Wave V13.3 / V14: DFly2 MTP QSA Index Share + Layer-43 Guide + Union Cap + Sampled/Fast Spec Params
  if (const char* ev = getenv("STRATA_MTP_QSA_SHARE")) {
    eng->mtp_qsa_share_enabled = (atoi(ev) != 0);
  }
  if (const char* ev = getenv("STRATA_MTP_QSA_GUIDE_LAYER")) {
    eng->mtp_qsa_guide_layer = atoi(ev);
  }
  if (const char* ev = getenv("STRATA_MTP_QSA_MIN_CTX")) {
    const int32_t v = atoi(ev);
    if (v >= 0) eng->mtp_qsa_min_ctx = v;
  }
  if (const char* ev = getenv("STRATA_MTP_QSA_LOCAL")) {
    const int32_t v = atoi(ev);
    if (v >= 0) eng->mtp_qsa_local_win = v;
  }
  if (const char* ev = getenv("STRATA_BATCH_QSA")) {
    eng->batch_qsa_enabled = (atoi(ev) != 0);
  }
  if (const char* ev = strata_env_str("STRATA_MOE_UNION_CAP", nullptr)) {
    strata::hyperdrive::HyperdriveSparsityConfig::parse_union_cap_spec(
        ev, eng->moe_union_cap_per_req, eng->moe_union_cap_max, eng->moe_union_keep);
  } else if (const char* ev2 = strata_env_str("STRATA_MOE_UNION_BUDGET", nullptr)) {
    strata::hyperdrive::HyperdriveSparsityConfig::parse_union_cap_spec(
        ev2, eng->moe_union_cap_per_req, eng->moe_union_cap_max, eng->moe_union_keep);
  }
  if (const char* ev = getenv("STRATA_MOE_UNION_KEEP")) {
    const int32_t v = atoi(ev);
    if (v >= 0 && v <= 16) eng->moe_union_keep = v;
  }
  if (const char* ev = getenv("STRATA_MOE_UNION_BETA")) {
    eng->moe_union_beta = static_cast<float>(atof(ev));
  }
  if (const char* ev = getenv("STRATA_MTP_SAMPLE")) {
    eng->v14_mtp_sample_enabled = (atoi(ev) != 0);
  }
  if (const char* ev = getenv("STRATA_BLOCK_VERIFY")) {
    eng->block_verify_enabled = (atoi(ev) != 0);
  }
  if (const char* ev = getenv("STRATA_SPEC_MODE")) {
    if (strcmp(ev, "fast") == 0) {
      eng->v14_default_accept_top_k = 3;
      eng->v14_default_accept_margin = 2.0f;
      eng->v14_default_accept_soft = 0.35f;
    } else if (strcmp(ev, "exact") == 0) {
      eng->v14_default_accept_top_k = 1;
      eng->v14_default_accept_margin = 0.0f;
      eng->v14_default_accept_soft = 0.0f;
    }
  }
  if (const char* ev = getenv("STRATA_SPEC_ACCEPT_TOPK")) {
    char* endp = nullptr;
    errno = 0;
    const long v = strtol(ev, &endp, 10);
    if (endp != ev) {
      while (*endp == ' ' || *endp == '\t' || *endp == '\r' || *endp == '\n') ++endp;
      if (*endp == '\0' && errno != ERANGE) {
        const long max_topk = (cfg.vocab > 0) ? static_cast<long>(cfg.vocab) : 1L;
        eng->v14_default_accept_top_k = static_cast<int32_t>(std::min<long>(max_topk, std::max<long>(1L, v)));
      }
    }
  }
  if (const char* ev = getenv("STRATA_SPEC_ACCEPT_MARGIN")) {
    char* endp = nullptr;
    const float v = strtof(ev, &endp);
    if (endp != ev) {
      while (*endp == ' ' || *endp == '\t' || *endp == '\r' || *endp == '\n') ++endp;
      if (*endp == '\0' && isfinite(v) && v >= 0.0f) {
        eng->v14_default_accept_margin = v;
      }
    }
  }
  if (const char* ev = getenv("STRATA_SPEC_ACCEPT_SOFT")) {
    char* endp = nullptr;
    const float v = strtof(ev, &endp);
    if (endp != ev) {
      while (*endp == ' ' || *endp == '\t' || *endp == '\r' || *endp == '\n') ++endp;
      if (*endp == '\0' && isfinite(v)) {
        eng->v14_default_accept_soft = std::min<float>(0.45f, std::max<float>(0.0f, v));
      }
    }
  }
  if (eng->moe_prune_mass_thresh > 0.0f || eng->moe_prune_max_k > 0) {
    fprintf(stderr, "[STRATA-MOE-PRUNE] Router-mass dynamic top-K pruning active (thresh=%.3f, min_k=%d, max_k=%d, prune_all=%d)\n",
            eng->moe_prune_mass_thresh, eng->moe_prune_min_k, eng->moe_prune_max_k, eng->moe_prune_all_m ? 1 : 0);
  }
#ifdef STRATA_GPU
  eng->hd_sparsity = strata::hyperdrive::HyperdriveSparsityConfig::from_env(cfg.n_layers, cfg.n_experts_used);
  eng->hd_spec_rt.cfg = strata::hyperdrive::resolve_hyperdrive_spec_config_from_env();
  if (eng->hd_sparsity.disabled_killswitch) {
    eng->moe_prune_mass_thresh = 0.0f;
    eng->moe_union_cap_per_req = 0;
  }
#endif
  eng->hypermoe_cfg = strata::hypermoe::HyperMoeConfig::from_env(cfg.n_layers, cfg.n_experts, cfg.n_experts_used);
  eng->hyperloop_cfg = strata::hyperloop::HyperLoopConfig::from_env();
  eng->hyperlmhead_cfg = strata::hyperlmhead::HyperLmHeadConfig::from_env();
  // [Track D + NEW-P2-3] Desktop-only opt-in Coherence Suite (ALL default OFF = 0-bit diff on :8085)
  const int32_t init_qsa_rd = std::min<int32_t>(cfg.rotary_dim, 128);
  eng->qsa_ir_band_cfg = strata::coherence::IrBandConfig::from_env(
      /*hd=*/128, init_qsa_rd, /*blk=*/4, cfg.rope_theta);
  eng->qsa_ir_mask = strata::coherence::build_ir_rope_mask(
      eng->qsa_ir_band_cfg.head_dim, eng->qsa_ir_band_cfg.rope_dim,
      eng->qsa_ir_band_cfg.block_size, eng->qsa_ir_band_cfg.rope_base,
      eng->qsa_ir_band_cfg.phase_limit_rad);
  eng->qsa_pr_cfg = strata::coherence::PrTopKConfig::from_env(/*default_k_min=*/32);
  eng->qsa_ir_cut_cfg = strata::coherence::IrBoundaryConfig::from_env();
  eng->hyperloop_attn_mon_cfg = strata::coherence::AttnLockMirrorConfig::from_env();
#ifdef STRATA_GPU
  // [NeonXHigh P1-4 + NEW-P1-2 + Track D] Enforce :8085 Lossless / STRATA_DETERMINISTIC=1 / STRATA_NO_HYPERDRIVE=1
  // fail-closed firewall on all non-lossless Qwen Hyper-* & Coherence toggles BEFORE allocating runtime VRAM,
  // while permitting opt-in flags cleanly on ROCm/HIP (gfx1151), ep_size > 1, and standalone strata-bench!
  {
    const char* raw_hd_preset = strata_env_str("STRATA_HYPERDRIVE_PRESET", nullptr);
    const bool explicit_lossless_preset =
        (raw_hd_preset != nullptr && raw_hd_preset[0] != '\0' &&
         eng->hd_spec_rt.cfg.preset_id == strata::hyperdrive::kPresetLossless);
    const bool deterministic_env = (strata_env_int("STRATA_DETERMINISTIC", 0, 0, 1) != 0);
    if (!cfg.use_cuda || strata::hyperdrive::hd_kill_switch_active() ||
        explicit_lossless_preset || deterministic_env) {
      const bool blocked_any =
          (eng->hypermoe_cfg.mode_b_enabled() || eng->hyperloop_cfg.enabled ||
           eng->hyperloop_cfg.argmax_cert_enabled || eng->hyperlmhead_cfg.enabled ||
           eng->hyperlmhead_cfg.argmax_cert_enabled ||
           eng->qsa_ir_band_cfg.enabled || eng->qsa_pr_cfg.enabled ||
           eng->qsa_ir_cut_cfg.enabled || eng->hyperloop_attn_mon_cfg.enabled);
      if (blocked_any) {
        fprintf(stderr,
                "[qwen] [FIREWALL] Force-disabling non-lossless Hyper-*/Coherence toggles "
                "(mode_b_eps=%.3f->0, hyperloop=%d->0, hyperloop_cert=%d->0, hyperlmhead=%d->0, hyperlmhead_cert=%d->0, "
                "qsa_ir_band=%d->0, qsa_pr=%d->0, qsa_ir_cut=%d->0, attn_mon=%d->0) "
                "under lossless / deterministic / STRATA_NO_HYPERDRIVE guard "
                "(gpu=%d, preset=%s, deterministic=%d, kill_switch=%d)\n",
                static_cast<double>(eng->hypermoe_cfg.mass_eps),
                eng->hyperloop_cfg.enabled ? 1 : 0,
                eng->hyperloop_cfg.argmax_cert_enabled ? 1 : 0,
                eng->hyperlmhead_cfg.enabled ? 1 : 0,
                eng->hyperlmhead_cfg.argmax_cert_enabled ? 1 : 0,
                eng->qsa_ir_band_cfg.enabled ? 1 : 0,
                eng->qsa_pr_cfg.enabled ? 1 : 0,
                eng->qsa_ir_cut_cfg.enabled ? 1 : 0,
                eng->hyperloop_attn_mon_cfg.enabled ? 1 : 0,
                cfg.use_cuda ? 1 : 0,
                strata::hyperdrive::hyperdrive_preset_name(eng->hd_spec_rt.cfg.preset_id),
                deterministic_env ? 1 : 0,
                eng->hd_spec_rt.cfg.kill_switched);
        eng->hypermoe_cfg.mass_eps = 0.0f;
        eng->hyperloop_cfg.enabled = false;
        eng->hyperloop_cfg.argmax_cert_enabled = false;
        eng->hyperlmhead_cfg.enabled = false;
        eng->hyperlmhead_cfg.argmax_cert_enabled = false;
        eng->hyperlmhead_cfg.argmax_pert_radius = 0.0f;
        eng->qsa_ir_band_cfg.enabled = false;
        eng->qsa_pr_cfg.enabled = false;
        eng->qsa_ir_cut_cfg.enabled = false;
        eng->hyperloop_attn_mon_cfg.enabled = false;
      }
      eng->hyperlmhead_cfg.argmax_pert_radius = 0.0f;
    }
  }
#endif
  if (eng->qsa_ir_band_cfg.enabled || eng->qsa_pr_cfg.enabled ||
      eng->qsa_ir_cut_cfg.enabled || eng->hyperloop_attn_mon_cfg.enabled) {
    fprintf(stderr,
            "[qwen] Coherence suite enabled (qsa_ir_band=%d[n_ir=%d/%d,w=%.2f], qsa_pr=%d[tau=%.2f,gamma=%.2f,k_min=%d], "
            "qsa_ir_cut=%d[w=%d,z=%.2f], attn_mon=%d)\n",
            eng->qsa_ir_band_cfg.enabled ? 1 : 0, eng->qsa_ir_mask.n_ir, eng->qsa_ir_mask.head_dim,
            static_cast<double>(eng->qsa_ir_band_cfg.centroid_weight),
            eng->qsa_pr_cfg.enabled ? 1 : 0,
            static_cast<double>(eng->qsa_pr_cfg.tau), static_cast<double>(eng->qsa_pr_cfg.gamma), eng->qsa_pr_cfg.k_min,
            eng->qsa_ir_cut_cfg.enabled ? 1 : 0, eng->qsa_ir_cut_cfg.window_w, static_cast<double>(eng->qsa_ir_cut_cfg.z_cut),
            eng->hyperloop_attn_mon_cfg.enabled ? 1 : 0);
  }
#ifdef STRATA_GPU
  if (cfg.use_cuda && eng->hyperloop_attn_mon_cfg.enabled && eng->hyperloop_cfg.enabled) {
    const size_t mon_bytes = static_cast<size_t>(kMaxBatchSlots) *
                             static_cast<size_t>(strata::coherence::kMaxMonitorBlocks) * sizeof(uint16_t);
    if (cudaMallocHost(&eng->h_qsa_mon_u16, mon_bytes) != cudaSuccess) {
      eng->h_qsa_mon_u16 = nullptr;
      fprintf(stderr, "[qwen] WARNING: failed to allocate pinned QSA monitor staging buffer; disabling STRATA_HYPERLOOP_ATTN_MONITOR\n");
      eng->hyperloop_attn_mon_cfg.enabled = false;
    }
  }
#endif
  if (eng->hypermoe_cfg.tree_ctrl_enabled || eng->hypermoe_cfg.mode_b_enabled()) {
    fprintf(stderr,
            "[qwen] Hyper-MoE enabled (tree_ctrl=%d, dram_bw=%.1f GB/s, gdn_max_pend=%d, mode_b_eps=%.3f, depth_gamma=%.2f, min_k=%d)\n",
            eng->hypermoe_cfg.tree_ctrl_enabled ? 1 : 0,
            static_cast<double>(eng->hypermoe_cfg.bellman.dram_bw_gbps),
            strata::hypermoe::kHyperMoeGdnMaxPendS,
            static_cast<double>(eng->hypermoe_cfg.mass_eps),
            static_cast<double>(eng->hypermoe_cfg.depth_gamma),
            eng->hypermoe_cfg.min_k);
  }
  if (eng->hyperloop_cfg.enabled) {
    fprintf(stderr,
            "[qwen] Hyper-Loop enabled (max_T=%d, cost_lambda=%.3f, uloop=%d, early_top_k=%d)\n",
            eng->hyperloop_cfg.max_T,
            static_cast<double>(eng->hyperloop_cfg.cost_lambda),
            eng->hyperloop_cfg.uloop_enabled ? 1 : 0,
            eng->hyperloop_cfg.early_top_k);
  }
#ifdef STRATA_GPU
  if (eng->hyperlmhead_cfg.enabled) {
    if (!eng->hyperlmhead_rt.init(cfg.hidden, eng->hyperlmhead_cfg)) {
      fprintf(stderr, "[qwen] WARNING: Hyper-LMHead runtime allocation failed; disabling Tier B ancestral guard\n");
      eng->hyperlmhead_cfg.enabled = false;
    } else {
      fprintf(stderr,
              "[qwen] Hyper-LMHead Tier B enabled (shortlist=%d, margin=%.2f, ptop1=%.2f, max_fb_rows=%d)\n",
              eng->hyperlmhead_cfg.shortlist_vocab,
              static_cast<double>(eng->hyperlmhead_cfg.margin_thresh),
              static_cast<double>(eng->hyperlmhead_cfg.ptop1_thresh),
              eng->hyperlmhead_cfg.max_fb_rows);
    }
  }
  if (eng->hd_sparsity.any_active()) {
    eng->hd_sparsity.log_summary(stderr);
  }
  if (eng->hd_spec_rt.cfg.is_lenient_active() || eng->hd_spec_rt.cfg.is_trust_burst_active()) {
    fprintf(stderr,
            "[STRATA-HYPERDRIVE-H1] preset=%s eps=%.3f pfloor=%.3f max_streak=%d "
            "p_top1_ceil=%.3f hi_ent_p_top1=%.3f hi_ent_pfloor=%.3f hi_ent_eps=%.3f "
            "trust_burst_p=%.3f trust_burst_k=%d\n",
            strata::hyperdrive::hyperdrive_preset_name(eng->hd_spec_rt.cfg.preset_id),
            static_cast<double>(eng->hd_spec_rt.cfg.lenient_eps),
            static_cast<double>(eng->hd_spec_rt.cfg.lenient_pfloor),
            eng->hd_spec_rt.cfg.lenient_max_streak,
            static_cast<double>(eng->hd_spec_rt.cfg.lenient_p_top1_ceil),
            static_cast<double>(eng->hd_spec_rt.cfg.lenient_hi_ent_p_top1),
            static_cast<double>(eng->hd_spec_rt.cfg.lenient_hi_ent_pfloor),
            static_cast<double>(eng->hd_spec_rt.cfg.lenient_hi_ent_eps),
            static_cast<double>(eng->hd_spec_rt.cfg.trust_burst_p),
            eng->hd_spec_rt.cfg.trust_burst_k);
  }
#endif
#endif
  const int32_t ple_shard_idx = (cfg.ple_layer_id >= 0 && cfg.ple_table.nbytes > 0) ? cfg.ple_table.shard_idx : -1;
  bool ple_shard_dedicated = false;
  if (ple_shard_idx >= 0 && ple_shard_idx < n_shards && (!mem_shards || !mem_shards[ple_shard_idx]) &&
      shard_paths && shard_paths[ple_shard_idx] && shard_paths[ple_shard_idx][0]) {
    ple_shard_dedicated = true;
    auto chk_s = [&](const TensorSpec& ts) {
      if (ts.nbytes > 0 && ts.shard_idx == ple_shard_idx) ple_shard_dedicated = false;
    };
    chk_s(cfg.tok_embd); chk_s(cfg.lm_head); chk_s(cfg.hc_head_norm); chk_s(cfg.hc_head_down); chk_s(cfg.hc_head_up);
    for (int il = 0; il < cfg.n_layers && ple_shard_dedicated; ++il) {
      const auto& ls = eng->layer_specs[il];
      chk_s(ls.hc_attn_norm); chk_s(ls.hc_attn_down); chk_s(ls.hc_attn_up); chk_s(ls.hc_attn_inject);
      chk_s(ls.hc_ffn_norm); chk_s(ls.hc_ffn_down); chk_s(ls.hc_ffn_up); chk_s(ls.hc_ffn_inject);
      chk_s(ls.ple_key); chk_s(ls.ple_value); chk_s(ls.ple_norm_key); chk_s(ls.ple_norm_query); chk_s(ls.ple_norm_conv); chk_s(ls.ple_conv1d);
      chk_s(ls.ssm_qkv); chk_s(ls.ssm_gate); chk_s(ls.ssm_alpha); chk_s(ls.ssm_beta); chk_s(ls.ssm_out);
      chk_s(ls.attn_q); chk_s(ls.attn_k); chk_s(ls.attn_v); chk_s(ls.attn_o);
      chk_s(ls.ffn_gate_inp); chk_s(ls.ffn_gate_exps); chk_s(ls.ffn_up_exps); chk_s(ls.ffn_down_exps);
      chk_s(ls.ffn_gate_shexp); chk_s(ls.ffn_up_shexp); chk_s(ls.ffn_down_shexp);
    }
  }

  // Open/mmap shards (skip mmap completely on dedicated NVMe PLE shard -> 0 B Linux page cache!)
  // On discrete PCIe GPUs (Driver 580/595 HMM fix), back the PLE shard with writable anonymous RAM
  // (MAP_PRIVATE|MAP_ANONYMOUS + MADV_HUGEPAGE + 8-thread 16 MiB pread + POSIX_FADV_DONTNEED) while
  // preserving MAP_SHARED on UMA systems (e.g., GB10 where integrated != 0 || host_pt != 0).
  // Override: STRATA_PLE_ANON=auto|0|1 (default auto).
  bool ple_discrete_anon = false;
  bool ple_loaded_anon = false;
  int ple_numa_node = -1;
#if defined(__CUDACC__) && !defined(STRATA_HIP_AMD)
  if (cfg.use_cuda && !want_ple_nvme && ple_shard_idx >= 0) {
    int ple_anon_mode = -1;  // -1 = auto, 0 = force off, 1 = force on
    if (const char* ev = getenv("STRATA_PLE_ANON"); ev && ev[0]) {
      if (strcmp(ev, "auto") == 0 || strcmp(ev, "AUTO") == 0) {
        ple_anon_mode = -1;
      } else {
        ple_anon_mode = (atoi(ev) != 0) ? 1 : 0;
      }
    }
    int ple_dev = (device_id >= 0) ? device_id : 0;
    if (device_id < 0) (void)cudaGetDevice(&ple_dev);
    if (ple_anon_mode == 1) {
      ple_discrete_anon = true;
    } else if (ple_anon_mode < 0) {
      int integ = 1, host_pt = 1;
      if (cudaDeviceGetAttribute(&integ, cudaDevAttrIntegrated, ple_dev) == cudaSuccess &&
          cudaDeviceGetAttribute(&host_pt, cudaDevAttrPageableMemoryAccessUsesHostPageTables, ple_dev) == cudaSuccess &&
          integ == 0 && host_pt == 0) {
        ple_discrete_anon = true;
      }
    }
#ifdef __linux__
    if (ple_discrete_anon) {
      char pci_bus_id[32] = {};
      if (cudaDeviceGetPCIBusId(pci_bus_id, static_cast<int>(sizeof(pci_bus_id)), ple_dev) == cudaSuccess &&
          pci_bus_id[0] != '\0') {
        for (char* c = pci_bus_id; *c != '\0'; ++c) {
          if (*c >= 'A' && *c <= 'F') *c = static_cast<char>(*c - 'A' + 'a');
        }
        auto read_pci_numa = [](const char* bus_str) -> int {
          char sysfs_path[128] = {};
          snprintf(sysfs_path, sizeof(sysfs_path), "/sys/bus/pci/devices/%s/numa_node", bus_str);
          FILE* nf = fopen(sysfs_path, "r");
          if (!nf) return -1;
          int n_id = -1;
          if (fscanf(nf, "%d", &n_id) != 1 || n_id < 0 || n_id >= 64) n_id = -1;
          fclose(nf);
          return n_id;
        };
        ple_numa_node = read_pci_numa(pci_bus_id);
        if (ple_numa_node < 0 && strncmp(pci_bus_id, "0000", 4) == 0 && pci_bus_id[8] == ':') {
          ple_numa_node = read_pci_numa(pci_bus_id + 4);
        }
      }
      (void)cudaGetLastError();
    }
#endif
  }
#endif
  eng->shards.resize(static_cast<size_t>(n_shards));
  for (int i = 0; i < n_shards; ++i) {
    if (want_ple_nvme && ple_shard_dedicated && i == ple_shard_idx) {
      eng->shards[i].fd = -1;
      eng->shards[i].ptr = nullptr;
      eng->shards[i].size = 0;
      eng->shards[i].owned_mmap = false;
      continue;
    }
    if (mem_shards && mem_shards[i]) {
      eng->shards[i].ptr = const_cast<uint8_t*>(mem_shards[i]);
      eng->shards[i].size = static_cast<size_t>(mem_sizes[i]);
      eng->shards[i].owned_mmap = false;
    } else {
      int fd = open(shard_paths[i], O_RDONLY);
      if (fd < 0) { fprintf(stderr, "Failed to open shard %s\n", shard_paths[i]); return false; }
      struct stat st{};
      if (fstat(fd, &st) != 0) { close(fd); return false; }
      const size_t shard_sz = static_cast<size_t>(st.st_size);
      void* p = MAP_FAILED;
      if (ple_discrete_anon && i == ple_shard_idx && cfg.use_cuda && !want_ple_nvme && shard_sz > 0) {
        p = mmap(nullptr, shard_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p != MAP_FAILED) {
          bool ple_numa_mbind_ok = false;
          bool ple_numa_pin_ok = false;
#ifdef __linux__
          constexpr size_t kPleUlBits = sizeof(unsigned long) * 8u;
#if defined(SYS_sched_getaffinity) && defined(SYS_sched_setaffinity)
          constexpr size_t kPleCpuMaskWords = 16u;  // up to 1024 logical CPUs on 64-bit Linux
          unsigned long ple_node_cpumask[kPleCpuMaskWords] = {};
          bool ple_has_node_cpumask = false;
#endif
          if (ple_numa_node >= 0 && static_cast<size_t>(ple_numa_node) < kPleUlBits) {
#ifdef SYS_mbind
            // Best-effort MPOL_PREFERRED (1) VMA policy on GPU's local PCI NUMA node before page faults.
            // Silently ignored if blocked by Docker seccomp (EPERM).
            unsigned long numa_mask[2] = {1UL << static_cast<unsigned int>(ple_numa_node), 0UL};
            const size_t aligned_sz = (shard_sz + 4095ULL) & ~size_t(4095ULL);
            if (syscall(SYS_mbind, p, aligned_sz, 1 /*MPOL_PREFERRED*/, numa_mask,
                        static_cast<unsigned long>(kPleUlBits + 1u), 0UL) == 0) {
              ple_numa_mbind_ok = true;
            }
#endif
#if defined(SYS_sched_getaffinity) && defined(SYS_sched_setaffinity)
            // Also discover local NUMA node CPUs so the temporary pread threads first-touch pages on the
            // GPU's local NUMA node even in Docker containers where SYS_mbind returns EPERM!
            char cpulist_path[128] = {};
            snprintf(cpulist_path, sizeof(cpulist_path), "/sys/devices/system/node/node%d/cpulist", ple_numa_node);
            if (FILE* cf = fopen(cpulist_path, "r")) {
              char cbuf[1024] = {};
              if (fgets(cbuf, sizeof(cbuf), cf) != nullptr) {
                const char* cp = cbuf;
                while (*cp != '\0' && *cp != '\n') {
                  char* end1 = nullptr;
                  long lo = strtol(cp, &end1, 10);
                  if (end1 == cp) break;
                  long hi = lo;
                  if (*end1 == '-') {
                    char* end2 = nullptr;
                    hi = strtol(end1 + 1, &end2, 10);
                    cp = end2;
                  } else {
                    cp = end1;
                  }
                  const long max_cpu = static_cast<long>(kPleCpuMaskWords * kPleUlBits) - 1L;
                  if (lo >= 0 && hi >= lo) {
                    if (hi > max_cpu) hi = max_cpu;
                    for (long c = lo; c <= hi; ++c) {
                      ple_node_cpumask[static_cast<size_t>(c) / kPleUlBits] |=
                          (1UL << (static_cast<size_t>(c) % kPleUlBits));
                      ple_has_node_cpumask = true;
                    }
                  }
                  while (*cp == ',' || *cp == ' ' || *cp == '\t') ++cp;
                }
              }
              fclose(cf);
            }
#endif
          }
#endif
#ifdef MADV_HUGEPAGE
          (void)madvise(p, shard_sz, MADV_HUGEPAGE);
#endif
          const int n_thr = 8;
          constexpr size_t kPleChunk = 16ULL << 20;
          std::vector<std::thread> ths;
          std::vector<int> thr_ok(static_cast<size_t>(n_thr), 1);
          std::vector<int> thr_pinned(static_cast<size_t>(n_thr), 0);
          uint8_t* dst_base = static_cast<uint8_t*>(p);
          for (int t = 0; t < n_thr; ++t) {
            ths.emplace_back([&, t]() {
#if defined(__linux__) && defined(SYS_sched_getaffinity) && defined(SYS_sched_setaffinity)
              if (ple_has_node_cpumask) {
                unsigned long cur_mask[kPleCpuMaskWords] = {};
                unsigned long eff_mask[kPleCpuMaskWords] = {};
                if (syscall(SYS_sched_getaffinity, 0, static_cast<unsigned int>(sizeof(cur_mask)), cur_mask) > 0) {
                  unsigned long any = 0UL;
                  for (size_t w = 0; w < kPleCpuMaskWords; ++w) {
                    eff_mask[w] = cur_mask[w] & ple_node_cpumask[w];
                    any |= eff_mask[w];
                  }
                  if (any != 0UL &&
                      syscall(SYS_sched_setaffinity, 0, static_cast<unsigned int>(sizeof(eff_mask)), eff_mask) == 0) {
                    thr_pinned[static_cast<size_t>(t)] = 1;
                  }
                }
              }
#endif
              const size_t b0 = ((shard_sz * static_cast<size_t>(t)) / static_cast<size_t>(n_thr)) & ~size_t(4095ULL);
              const size_t b1 = (t + 1 == n_thr)
                  ? shard_sz
                  : (((shard_sz * static_cast<size_t>(t + 1)) / static_cast<size_t>(n_thr)) & ~size_t(4095ULL));
              size_t off = b0;
              while (off < b1) {
                const size_t n = std::min<size_t>(kPleChunk, b1 - off);
                size_t done = 0;
                while (done < n) {
                  const ssize_t r = pread(fd, dst_base + off + done, n - done, static_cast<off_t>(off + done));
                  if (r < 0) {
                    if (errno == EINTR) continue;
                    thr_ok[static_cast<size_t>(t)] = 0;
                    return;
                  }
                  if (r == 0) {
                    thr_ok[static_cast<size_t>(t)] = 0;
                    return;
                  }
                  done += static_cast<size_t>(r);
                }
#ifdef __linux__
                (void)posix_fadvise(fd, static_cast<off_t>(off), static_cast<off_t>(n), POSIX_FADV_DONTNEED);
#endif
                off += n;
              }
            });
          }
          for (auto& th : ths) th.join();
          bool all_ok = true;
          for (int ok_v : thr_ok) {
            if (!ok_v) all_ok = false;
          }
          for (int pin_v : thr_pinned) {
            if (pin_v) ple_numa_pin_ok = true;
          }
          if (!all_ok) {
            munmap(p, shard_sz);
            close(fd);
            fprintf(stderr, "Failed to pread PLE shard %s into anonymous RAM\n", shard_paths[i]);
            return false;
          }
#ifdef __linux__
          (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
          close(fd);
          fd = -1;
          ple_loaded_anon = true;
          if (ple_numa_node >= 0) {
            fprintf(stderr,
                    "[STRATA-PLE] Discrete PCIe GPU: loaded PLE shard into writable anon RAM (%.2f GiB, MADV_HUGEPAGE, numa=%d mbind=%d pin=%d, 0 B page cache)\n",
                    static_cast<double>(shard_sz) / (1024.0 * 1024.0 * 1024.0),
                    ple_numa_node, ple_numa_mbind_ok ? 1 : 0, ple_numa_pin_ok ? 1 : 0);
          } else {
            fprintf(stderr,
                    "[STRATA-PLE] Discrete PCIe GPU: loaded PLE shard into writable anon RAM (%.2f GiB, MADV_HUGEPAGE, 0 B page cache)\n",
                    static_cast<double>(shard_sz) / (1024.0 * 1024.0 * 1024.0));
          }
        }
      }
      if (p == MAP_FAILED) {
        // Use MAP_SHARED on PLE shard so multi-instance unified-memory servers explicitly share
        // read-only clean ple.bin pages with zero private-mapping CoW metadata overhead.
        const int mmap_flags = (i == ple_shard_idx) ? MAP_SHARED : MAP_PRIVATE;
        p = mmap(nullptr, shard_sz, PROT_READ, mmap_flags, fd, 0);
        if (p == MAP_FAILED) { fprintf(stderr, "Failed to mmap shard %s\n", shard_paths[i]); close(fd); return false; }
      }
      eng->shards[i].fd = fd;
      eng->shards[i].ptr = static_cast<uint8_t*>(p);
      eng->shards[i].size = shard_sz;
      eng->shards[i].owned_mmap = true;
      eng->shards[i].path = shard_paths[i];
    }
  }

  // Host-RAM OR Zero-Page-Cache NVMe io_uring PLE table (0 bytes VRAM!)
  if (cfg.ple_layer_id >= 0 && cfg.ple_table.nbytes > 0) {
    eng->ple_qtype = cfg.ple_table.qtype;
    eng->ple_row_bytes = cfg.ple_table.row_bytes;
    bool nvme_ok = false;
    if (want_ple_nvme && ple_shard_idx >= 0 && shard_paths && shard_paths[ple_shard_idx] &&
        (!mem_shards || !mem_shards[ple_shard_idx])) {
      nvme_ok = eng->ple_nvme.open_file(
          shard_paths[ple_shard_idx], static_cast<uint64_t>(cfg.ple_table.file_offset),
          cfg.ple_table.row_bytes, cfg.ple_table.qtype, cfg.ple_head_dim, ple_cache_mb);
    }
    if (nvme_ok) {
      eng->ple_io_nvme = true;
      eng->ple_host_ptr = nullptr;
      eng->stats.ple_host_ram_bytes = static_cast<int64_t>(eng->ple_nvme.cache_nbytes);
      fprintf(stderr, "[STRATA-PLE] NVMe %s PLE active (cache=%.1f MiB, 0 B page cache; saved %.2f GiB RAM!)\n",
              eng->ple_nvme.direct_ok ? "O_DIRECT+io_uring" : "pread-fallback",
              static_cast<double>(eng->ple_nvme.cache_nbytes) / (1024.0 * 1024.0),
              static_cast<double>(cfg.ple_table.nbytes - eng->stats.ple_host_ram_bytes) / (1024.0 * 1024.0 * 1024.0));
    } else {
      eng->ple_io_nvme = false;
      eng->ple_host_ptr = eng->host_ptr_of(cfg.ple_table);
      eng->stats.ple_host_ram_bytes = cfg.ple_table.nbytes;
      if (!ple_loaded_anon && cfg.use_cuda && eng->ple_host_ptr && cfg.ple_table.nbytes > (1LL << 26)) {
        const size_t ple_sz = static_cast<size_t>(cfg.ple_table.nbytes);
        madvise(const_cast<uint8_t*>(eng->ple_host_ptr), ple_sz, MADV_WILLNEED);
        const int n_thr = 8;
        std::vector<std::thread> ths;
        std::vector<uint64_t> sums(n_thr, 0);
        for (int t = 0; t < n_thr; ++t) {
          ths.emplace_back([&, t]() {
            const size_t b0 = (ple_sz * static_cast<size_t>(t)) / static_cast<size_t>(n_thr);
            const size_t b1 = (ple_sz * static_cast<size_t>(t + 1)) / static_cast<size_t>(n_thr);
            uint64_t acc = 0;
            for (size_t off = b0; off < b1; off += 4096) acc += eng->ple_host_ptr[off];
            sums[t] = acc;
          });
        }
        for (auto& th : ths) th.join();
        volatile uint64_t sink = 0;
        for (auto s : sums) sink += s;
      }
    }
  }

  auto align256 = [](size_t x) -> size_t { return (x + 255) & ~size_t(255); };

  struct CopyItem {
    const uint8_t* src;
    size_t nbytes;
    size_t dst_off;
    const void** target_ptr_slot;
    int32_t shard_idx;
    int64_t file_offset;
    bool quant_bf16_to_q8 = false;
    int32_t rows = 0;
    int32_t cols = 0;
    bool quant_bf16_to_nvfp4 = false;
    int32_t quant_nvfp4_to_sub4 = 0;
    size_t src_nbytes = 0;
    int32_t src_row_bytes = 0;
    int32_t dst_row_bytes = 0;
    int32_t total_rows = 0;
  };
  std::vector<CopyItem> bb_copies, mtp_copies;
  size_t bb_total = 0, mtp_total = 0;

  // Detect NVFP4 / W3-QAD models early so we can compact BF16 Hyper-Connections (hc_down/hc_up, 1.27 GB/tok!) to Q8_P or Blackwell native FP8_MMA in-VRAM!
  bool model_has_nvfp4 = (cfg.lm_head.qtype == GGML_NVFP4 || is_w3_qtype(cfg.lm_head.qtype));
  bool model_has_w3    = is_w3_qtype(cfg.lm_head.qtype);
  for (int il = 0; il < cfg.n_layers; ++il) {
    const auto& s = eng->layer_specs[il];
    if (s.ffn_gate_exps.qtype == GGML_NVFP4 || s.ssm_qkv.qtype == GGML_NVFP4 || s.attn_q.qtype == GGML_NVFP4) {
      model_has_nvfp4 = true;
    }
    if (is_w3_qtype(s.ffn_gate_exps.qtype) || is_w3_qtype(s.ssm_qkv.qtype) || is_w3_qtype(s.attn_q.qtype)) {
      model_has_nvfp4 = true;
      model_has_w3 = true;
    }
  }
  bool quant_hc_q8 = cfg.use_cuda && model_has_nvfp4;
  if (const char* ev = getenv("STRATA_QUANT_HC_Q8")) {
    quant_hc_q8 = (atoi(ev) != 0) && cfg.use_cuda;
  }
  const bool quant_hc_nvfp4 = eng->hc_nvfp4_enabled && cfg.use_cuda && model_has_nvfp4;
#if defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0)
  int fp8_hc_dev = 0;
  cudaDeviceProp fp8_hc_prop{};
  const bool is_sm120_hc =
      (cudaGetDevice(&fp8_hc_dev) == cudaSuccess &&
       cudaGetDeviceProperties(&fp8_hc_prop, fp8_hc_dev) == cudaSuccess &&
       fp8_hc_prop.major >= 12);
  bool quant_fp8_mma = is_sm120_hc && cfg.use_cuda && model_has_w3 && !quant_hc_nvfp4;
  if (const char* ev = getenv("STRATA_FP8_HC")) {
    quant_fp8_mma = is_sm120_hc && (atoi(ev) != 0) && cfg.use_cuda && !quant_hc_nvfp4;
  }
#else
  const bool quant_fp8_mma = false;
#endif
#if (defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0)) || defined(STRATA_HIP_AMD)
  bool quant_mtp_nvfp4 = cfg.use_cuda && model_has_w3;
#ifndef STRATA_HIP_AMD
  {
    int mtp_nv_dev = 0;
    cudaDeviceProp mtp_nv_prop{};
    if (cudaGetDevice(&mtp_nv_dev) != cudaSuccess ||
        cudaGetDeviceProperties(&mtp_nv_prop, mtp_nv_dev) != cudaSuccess ||
        mtp_nv_prop.major < 12) {
      quant_mtp_nvfp4 = false;
    }
  }
#endif
  if (const char* ev = getenv("STRATA_MTP_NVFP4")) {
    quant_mtp_nvfp4 = (atoi(ev) != 0) && cfg.use_cuda;
#ifndef STRATA_HIP_AMD
    int mtp_nv_dev = 0;
    cudaDeviceProp mtp_nv_prop{};
    if (cudaGetDevice(&mtp_nv_dev) != cudaSuccess ||
        cudaGetDeviceProperties(&mtp_nv_prop, mtp_nv_dev) != cudaSuccess ||
        mtp_nv_prop.major < 12) {
      quant_mtp_nvfp4 = false;
    }
#endif
  }
#else
  const bool quant_mtp_nvfp4 = false;
#endif

  auto bind_mat = [&](const TensorSpec& ts, RawMatrixDesc& dst, int pool_kind, bool allow_hc_q8 = false, bool allow_ba_bf16 = false, int fp8_kind = 0, bool allow_mtp_nvfp4 = false) {
    // pool_kind: 0 = backbone, 1 = target experts, 2 = mtp
    dst.qtype = ts.qtype;
    dst.rows = ts.rows;
    dst.cols = ts.cols;
    dst.row_bytes = ts.row_bytes;
    const uint8_t* hp = eng->host_ptr_of(ts);
    dst.ptr = hp;
    if (!hp || ts.nbytes <= 0) return;
    const bool do_fp8_mma =
        quant_fp8_mma && cfg.use_cuda && (ts.rows & 15) == 0 && (ts.cols & 31) == 0 &&
        (((fp8_kind == 1) && (pool_kind == 0 || pool_kind == 2) && ts.qtype == GGML_BF16 && ts.rows >= 32) ||
         (allow_ba_bf16 && pool_kind == 0 && ts.qtype == GGML_NVFP4 && ts.rows >= 16 && ts.rows <= 128));
    const bool do_fp8_hc_up =
        (fp8_kind == 2) && quant_fp8_mma && cfg.use_cuda && (pool_kind == 0 || pool_kind == 2) &&
        ts.qtype == GGML_BF16 && cfg.hc_count == 4 && (cfg.hidden & 31) == 0 &&
        ts.rows == cfg.hc_count * cfg.hidden && (ts.cols & 31) == 0;
    const bool do_mtp_nvfp4 =
        !do_fp8_mma && !do_fp8_hc_up && allow_mtp_nvfp4 && quant_mtp_nvfp4 && cfg.use_cuda && pool_kind == 2 &&
        ts.qtype == GGML_BF16 && (ts.cols % 32 == 0) && ts.rows >= 64;
    const bool do_hc_nvfp4 =
        !do_fp8_mma && !do_fp8_hc_up && !do_mtp_nvfp4 &&
        allow_hc_q8 && quant_hc_nvfp4 && cfg.use_cuda && (pool_kind == 0 || pool_kind == 2) &&
        ts.qtype == GGML_BF16 && (ts.cols % 32 == 0) && ts.rows >= 64;
    const bool do_hc_q8 =
        !do_fp8_mma && !do_fp8_hc_up && !do_mtp_nvfp4 && !do_hc_nvfp4 &&
        allow_hc_q8 && quant_hc_q8 && cfg.use_cuda && (pool_kind == 0 || pool_kind == 2) &&
        ts.qtype == GGML_BF16 && (ts.cols % 32 == 0) && ts.rows >= 64;
    static const bool hip_no_mtp_i4h = (getenv("STRATA_HIP_NO_MTP_I4H") && atoi(getenv("STRATA_HIP_NO_MTP_I4H")) != 0);
    // Wave V15: Default dense trunk to Official NVFP4 (+ Q8_BLK prefill sidecar = 0.0000 KL); STRATA_HIP_NO_DENSE_I4H=0 opts back into legacy dense I4_H
    static const bool hip_no_dense_i4h = !(getenv("STRATA_HIP_NO_DENSE_I4H") && atoi(getenv("STRATA_HIP_NO_DENSE_I4H")) == 0);
    const bool do_dense_i4h =
        eng->hip_iu4_enabled && !hip_no_dense_i4h && cfg.use_cuda && !(pool_kind == 2 && hip_no_mtp_i4h) &&
        ((pool_kind == 0 || (pool_kind == 2 && ts.n_experts <= 1)) &&
         ts.qtype == GGML_NVFP4 && (ts.cols & 127) == 0 && ts.rows >= 128);
    const bool do_ba_bf16 =
#ifdef STRATA_HIP_AMD
        allow_ba_bf16 && eng->hip_iu4_enabled && cfg.use_cuda && pool_kind == 0 &&
        ts.qtype == GGML_NVFP4 && ts.rows > 0 && ts.rows <= 128 && (ts.cols & 15) == 0;
#else
        false;
    (void)allow_ba_bf16;
#endif
    size_t upload_bytes = static_cast<size_t>(ts.nbytes);
    if (do_dense_i4h) {
      const int32_t i4h_rb = i4h_row_bytes(ts.cols);
      dst.qtype = GGML_I4_H;
      dst.row_bytes = i4h_rb;
      upload_bytes = static_cast<size_t>(ts.rows) * static_cast<size_t>(i4h_rb);
    } else if (do_ba_bf16) {
      const int32_t bf_rb = ts.cols * 2;
      dst.qtype = GGML_BF16;
      dst.row_bytes = bf_rb;
      upload_bytes = static_cast<size_t>(ts.rows) * static_cast<size_t>(bf_rb);
    } else if (do_fp8_mma) {
      dst.qtype = GGML_FP8_MMA;
      dst.row_bytes = fp8_mma_row_bytes(ts.cols);
      upload_bytes = static_cast<size_t>(ts.rows) * static_cast<size_t>(ts.cols) +
                     static_cast<size_t>(ts.rows) * static_cast<size_t>(ts.cols >> 5) +
                     static_cast<size_t>(ts.rows) * sizeof(float);
    } else if (do_fp8_hc_up) {
      dst.qtype = GGML_FP8_HC_UP;
      dst.row_bytes = fp8_mma_row_bytes(ts.cols);
      upload_bytes = static_cast<size_t>(ts.rows) * static_cast<size_t>(ts.cols) +
                     static_cast<size_t>(ts.rows) * static_cast<size_t>(ts.cols >> 5) +
                     static_cast<size_t>(ts.rows) * sizeof(float);
    } else if (do_hc_nvfp4 || do_mtp_nvfp4) {
      const int32_t nv_rb = nvfp4_row_bytes(ts.cols);
      dst.qtype = GGML_NVFP4;
      dst.row_bytes = nv_rb;
      upload_bytes = static_cast<size_t>(ts.rows) * static_cast<size_t>(nv_rb);
    } else if (do_hc_q8) {
      const int32_t q8p_rb = q8p_row_bytes(ts.cols);
      dst.qtype = GGML_Q8_P;
      dst.row_bytes = q8p_rb;
      upload_bytes = static_cast<size_t>(ts.rows) * static_cast<size_t>(q8p_rb);
    }
    dst.uniform_s2 = 0.0f;
    if (dst.qtype == GGML_NVFP4 && pool_kind == 0 && !do_hc_nvfp4 && !do_mtp_nvfp4 && !do_hc_q8 &&
        dst.rows > 0 && dst.cols >= 64 && (dst.cols & 63) == 0 &&
        dst.row_bytes >= nvfp4_s2_off(dst.cols) + 4 &&
        static_cast<size_t>(dst.rows) * static_cast<size_t>(dst.row_bytes) <= static_cast<size_t>(ts.nbytes)) {
      const int32_t s2_off = nvfp4_s2_off(dst.cols);
      float s0 = 0.0f;
      memcpy(&s0, hp + s2_off, sizeof(float));
      bool unif = (s0 > 0.0f && isfinite(s0));
      for (int32_t r = 1; r < dst.rows && unif; ++r) {
        float sr = 0.0f;
        memcpy(&sr, hp + static_cast<size_t>(r) * dst.row_bytes + s2_off, sizeof(float));
        if (sr != s0) unif = false;
      }
      if (unif) dst.uniform_s2 = s0;
    }
    const int32_t sub4_tag = do_dense_i4h ? GGML_I4_H :
                             (do_ba_bf16 ? GGML_BF16 :
                              (do_fp8_mma ? GGML_FP8_MMA :
                               (do_fp8_hc_up ? GGML_FP8_HC_UP : 0)));
    const bool do_bf16_nv4 = (do_hc_nvfp4 || do_mtp_nvfp4);
    if (cfg.use_cuda) {
      if (pool_kind == 0) {
        size_t off = bb_total;
        bb_total = align256(bb_total + upload_bytes);
        bb_copies.push_back({hp, upload_bytes, off, reinterpret_cast<const void**>(&dst.ptr), ts.shard_idx, ts.file_offset,
                             do_hc_q8, ts.rows, ts.cols, do_bf16_nv4, sub4_tag,
                             static_cast<size_t>(ts.nbytes), ts.row_bytes, dst.row_bytes, ts.rows});
      } else if (pool_kind == 1 && cfg.exec_mode == 0) {
        // Loaded via load_mode0_moe_experts() below (also supports zero-restart NVFP4 <-> I4_H/Q3_32/Q2_16 hotswap!)
        const bool sub4_cols_ok = (eng->moe_sub4_qtype == GGML_I4_H || eng->moe_sub4_qtype == GGML_Q3_H || eng->moe_sub4_qtype == GGML_Q2_H) ? ((ts.cols & 127) == 0) : ((ts.cols & 31) == 0);
        if (eng->ep_size <= 1 && eng->moe_sub4_qtype != 0 && ts.qtype == GGML_NVFP4 &&
            sub4_cols_ok && ts.cols <= 2560 && (ts.rows & 7) == 0 && ts.n_experts > 0) {
          dst.qtype = eng->moe_sub4_qtype;
          dst.row_bytes = (eng->moe_sub4_qtype == GGML_I4_H)  ? i4h_row_bytes(ts.cols) :
                          (eng->moe_sub4_qtype == GGML_Q3_H)  ? q3h_row_bytes(ts.cols) :
                          (eng->moe_sub4_qtype == GGML_Q2_H)  ? q2h_row_bytes(ts.cols) :
                          (eng->moe_sub4_qtype == GGML_Q3_32) ? q3_32_row_bytes(ts.cols) : q2_16_row_bytes(ts.cols);
        }
      } else if (pool_kind == 2) {
        size_t off = mtp_total;
        mtp_total = align256(mtp_total + upload_bytes);
        mtp_copies.push_back({hp, upload_bytes, off, reinterpret_cast<const void**>(&dst.ptr), ts.shard_idx, ts.file_offset,
                              do_hc_q8, ts.rows, ts.cols, do_bf16_nv4, sub4_tag,
                              static_cast<size_t>(ts.nbytes), ts.row_bytes, dst.row_bytes, ts.rows});
      }
    }
  };
  auto bind_f32 = [&](const TensorSpec& ts, const float*& dst, int pool_kind = 0) {
    const uint8_t* hp = eng->host_ptr_of(ts);
    dst = reinterpret_cast<const float*>(hp);
    if (!hp || ts.nbytes <= 0) return;
    if (cfg.use_cuda) {
      if (pool_kind == 2) {
        size_t off = mtp_total;
        mtp_total = align256(mtp_total + static_cast<size_t>(ts.nbytes));
        mtp_copies.push_back({hp, static_cast<size_t>(ts.nbytes), off, reinterpret_cast<const void**>(&dst), ts.shard_idx, ts.file_offset});
      } else {
        size_t off = bb_total;
        bb_total = align256(bb_total + static_cast<size_t>(ts.nbytes));
        bb_copies.push_back({hp, static_cast<size_t>(ts.nbytes), off, reinterpret_cast<const void**>(&dst), ts.shard_idx, ts.file_offset});
      }
    }
  };

  // Global weights
  bind_mat(cfg.tok_embd, eng->tok_embd, 0);
  bind_mat(cfg.lm_head, eng->lm_head, 0);
  bind_f32(cfg.hc_head_norm, eng->hc_head_norm, 0);
  bind_mat(cfg.hc_head_down, eng->hc_head_down, 0, true, false, 1);
  bind_mat(cfg.hc_head_up, eng->hc_head_up, 0, true, false, 2);

  int64_t total_expert_bytes_all = 0;
  size_t max_single_expert_slot_bytes = 0;

  for (int il = 0; il < cfg.n_layers; ++il) {
    const auto& s = eng->layer_specs[il];
    auto& L = eng->layers[il];
    L.is_full = s.is_full;
    L.is_ple = s.is_ple;
    L.state_index = s.state_index;

    bind_f32(s.hc_attn_norm, L.hc_attn_norm);
    bind_mat(s.hc_attn_down, L.hc_attn_down, 0, true, false, 1);
    bind_mat(s.hc_attn_up, L.hc_attn_up, 0, true, false, 2);
    bind_mat(s.hc_attn_inject, L.hc_attn_inject, 0);
    bind_f32(s.hc_ffn_norm, L.hc_ffn_norm);
    bind_mat(s.hc_ffn_down, L.hc_ffn_down, 0, true, false, 1);
    bind_mat(s.hc_ffn_up, L.hc_ffn_up, 0, true, false, 2);
    bind_mat(s.hc_ffn_inject, L.hc_ffn_inject, 0);

    if (s.is_ple) {
      bind_mat(s.ple_key, L.ple_key, 0);
      bind_mat(s.ple_value, L.ple_value, 0);
      bind_f32(s.ple_norm_key, L.ple_norm_key);
      bind_f32(s.ple_norm_query, L.ple_norm_query);
      bind_f32(s.ple_norm_conv, L.ple_norm_conv);
      bind_f32(s.ple_conv1d, L.ple_conv1d);
    }

    if (!s.is_full) {
      bind_mat(s.ssm_qkv, L.ssm_qkv, 0);
      bind_mat(s.ssm_gate, L.ssm_gate, 0);
      bind_mat(s.ssm_beta, L.ssm_beta, 0, false, true);
      bind_mat(s.ssm_alpha, L.ssm_alpha, 0, false, true);
      bind_f32(s.ssm_conv1d, L.ssm_conv1d);
      bind_f32(s.ssm_dt, L.ssm_dt);
      bind_f32(s.ssm_a, L.ssm_a);
      bind_f32(s.ssm_norm, L.ssm_norm);
      bind_mat(s.ssm_out, L.ssm_out, 0);
    } else {
      bind_mat(s.attn_q, L.attn_q, 0);
      bind_mat(s.attn_k, L.attn_k, 0);
      bind_mat(s.attn_v, L.attn_v, 0);
      bind_mat(s.attn_o, L.attn_o, 0);
      bind_f32(s.attn_q_norm, L.attn_q_norm);
      bind_f32(s.attn_k_norm, L.attn_k_norm);
    }

    bind_mat(s.ffn_gate_inp, L.ffn_gate_inp, 0, false, false, 1);
    bind_mat(s.ffn_gate_exps, L.ffn_gate_exps, 1);
    bind_mat(s.ffn_up_exps, L.ffn_up_exps, 1);
    bind_mat(s.ffn_down_exps, L.ffn_down_exps, 1);

    L.gate_exp_bytes = static_cast<int64_t>(L.ffn_gate_exps.rows) * L.ffn_gate_exps.row_bytes;
    L.up_exp_bytes   = static_cast<int64_t>(L.ffn_up_exps.rows)   * L.ffn_up_exps.row_bytes;
    L.down_exp_bytes = static_cast<int64_t>(L.ffn_down_exps.rows) * L.ffn_down_exps.row_bytes;
    total_expert_bytes_all += s.ffn_gate_exps.nbytes + s.ffn_up_exps.nbytes + s.ffn_down_exps.nbytes;
    const size_t sb = align256(static_cast<size_t>(L.gate_exp_bytes)) +
                      align256(static_cast<size_t>(L.up_exp_bytes)) +
                      align256(static_cast<size_t>(L.down_exp_bytes));
    if (sb > max_single_expert_slot_bytes) max_single_expert_slot_bytes = sb;

    bind_f32(s.ffn_gate_inp_shexp, L.ffn_gate_inp_shexp);
    bind_mat(s.ffn_gate_shexp, L.ffn_gate_shexp, 0);
    bind_mat(s.ffn_up_shexp, L.ffn_up_shexp, 0);
    bind_mat(s.ffn_down_shexp, L.ffn_down_shexp, 0);
  }
  eng->max_slot_stride = max_single_expert_slot_bytes;
  eng->total_experts_bytes_logical = total_expert_bytes_all;
  if (!cfg.use_cuda && cfg.exec_mode == 0) {
    eng->stats.experts_vram_bytes = (eng->ep_size > 1) ? (total_expert_bytes_all / eng->ep_size) : total_expert_bytes_all;
  }

  // Bind MTP drafter weights (Layer 48 + eh_proj split + hc_head)
  std::vector<uint8_t> mtp_q4_tmp_g, mtp_q4_tmp_u, mtp_q4_tmp_d;
  if (eng->has_mtp) {
    bind_f32(cfg.mtp_enorm, eng->mtp_enorm, 2);
    bind_f32(cfg.mtp_hnorm, eng->mtp_hnorm, 2);
    bind_f32(cfg.mtp_hc_head_norm, eng->mtp_hc_head_norm, 2);
    bind_mat(cfg.mtp_hc_head_down, eng->mtp_hc_head_down, 2, true, false, 1);
    bind_mat(cfg.mtp_hc_head_up, eng->mtp_hc_head_up, 2, true, false, 2);

    // Split eh_proj [H, 2*H] -> mtp_fc_emb [H, H] (cols 0..H-1) & mtp_fc_hid [H, H] (cols H..2H-1)
    const uint8_t* eh_ptr = eng->host_ptr_of(cfg.mtp_eh_proj);
    const int32_t eh_rows = cfg.mtp_eh_proj.rows;
    const int32_t half_cols = cfg.mtp_eh_proj.cols / 2;
    const int32_t half_rb = (cfg.mtp_eh_proj.qtype == GGML_NVFP4)
        ? nvfp4_row_bytes(half_cols)
        : (cfg.mtp_eh_proj.row_bytes / 2);
    const size_t half_bytes = static_cast<size_t>(eh_rows) * half_rb;
    eng->mtp_fc_emb_host.assign(half_bytes, 0);
    eng->mtp_fc_hid_host.assign(half_bytes, 0);
    if (cfg.mtp_eh_proj.qtype == GGML_NVFP4 && cfg.mtp_eh_proj.row_bytes != 2 * half_rb) {
      // Standard single-row GGML_NVFP4 [H, 2*H]: split packed nibbles, FP8 scales, and shared F32 s2
      const int32_t q_half = half_cols >> 1;
      const int32_t sc_half = half_cols >> 4;
      const int32_t src_sc_off = nvfp4_scale_off(cfg.mtp_eh_proj.cols);
      const int32_t src_s2_off = nvfp4_s2_off(cfg.mtp_eh_proj.cols);
      const int32_t dst_sc_off = nvfp4_scale_off(half_cols);
      const int32_t dst_s2_off = nvfp4_s2_off(half_cols);
      for (int r = 0; r < eh_rows; ++r) {
        const uint8_t* row = eh_ptr + static_cast<size_t>(r) * cfg.mtp_eh_proj.row_bytes;
        uint8_t* dst_e = eng->mtp_fc_emb_host.data() + static_cast<size_t>(r) * half_rb;
        uint8_t* dst_h = eng->mtp_fc_hid_host.data() + static_cast<size_t>(r) * half_rb;
        memcpy(dst_e, row, static_cast<size_t>(q_half));
        memcpy(dst_h, row + q_half, static_cast<size_t>(q_half));
        memcpy(dst_e + dst_sc_off, row + src_sc_off, static_cast<size_t>(sc_half));
        memcpy(dst_h + dst_sc_off, row + src_sc_off + sc_half, static_cast<size_t>(sc_half));
        memcpy(dst_e + dst_s2_off, row + src_s2_off, sizeof(float));
        memcpy(dst_h + dst_s2_off, row + src_s2_off, sizeof(float));
      }
    } else {
      for (int r = 0; r < eh_rows; ++r) {
        const uint8_t* row = eh_ptr + static_cast<size_t>(r) * cfg.mtp_eh_proj.row_bytes;
        memcpy(eng->mtp_fc_emb_host.data() + static_cast<size_t>(r) * half_rb, row, static_cast<size_t>(half_rb));
        memcpy(eng->mtp_fc_hid_host.data() + static_cast<size_t>(r) * half_rb, row + half_rb, static_cast<size_t>(half_rb));
      }
    }
    eng->mtp_fc_emb = RawMatrixDesc{cfg.mtp_eh_proj.qtype, eh_rows, half_cols, half_rb, eng->mtp_fc_emb_host.data()};
    eng->mtp_fc_hid = RawMatrixDesc{cfg.mtp_eh_proj.qtype, eh_rows, half_cols, half_rb, eng->mtp_fc_hid_host.data()};
    if (cfg.use_cuda) {
      static const bool hip_no_mtp_i4h_eh = (getenv("STRATA_HIP_NO_MTP_I4H") && atoi(getenv("STRATA_HIP_NO_MTP_I4H")) != 0);
      const bool do_mtp_eh_i4h =
          eng->hip_iu4_enabled && !hip_no_mtp_i4h_eh && eh_rows >= 128 &&
          (cfg.mtp_eh_proj.qtype == GGML_NVFP4 && (half_cols & 127) == 0);
      if (do_mtp_eh_i4h) {
        const int32_t i4h_rb = i4h_row_bytes(half_cols);
        const size_t i4h_bytes = static_cast<size_t>(eh_rows) * static_cast<size_t>(i4h_rb);
        eng->mtp_fc_emb.qtype = GGML_I4_H; eng->mtp_fc_emb.row_bytes = i4h_rb;
        eng->mtp_fc_hid.qtype = GGML_I4_H; eng->mtp_fc_hid.row_bytes = i4h_rb;
        size_t off_e = mtp_total; mtp_total = align256(mtp_total + i4h_bytes);
        mtp_copies.push_back({eng->mtp_fc_emb_host.data(), i4h_bytes, off_e, reinterpret_cast<const void**>(&eng->mtp_fc_emb.ptr), -1, 0,
                              false, eh_rows, half_cols, false, GGML_I4_H, half_bytes, half_rb, i4h_rb, eh_rows});
        size_t off_h = mtp_total; mtp_total = align256(mtp_total + i4h_bytes);
        mtp_copies.push_back({eng->mtp_fc_hid_host.data(), i4h_bytes, off_h, reinterpret_cast<const void**>(&eng->mtp_fc_hid.ptr), -1, 0,
                              false, eh_rows, half_cols, false, GGML_I4_H, half_bytes, half_rb, i4h_rb, eh_rows});
      } else if (quant_mtp_nvfp4 && cfg.mtp_eh_proj.qtype == GGML_BF16 && (half_cols % 32 == 0) && eh_rows >= 64) {
        const int32_t nv_rb = nvfp4_row_bytes(half_cols);
        const size_t nv_bytes = static_cast<size_t>(eh_rows) * static_cast<size_t>(nv_rb);
        eng->mtp_fc_emb.qtype = GGML_NVFP4; eng->mtp_fc_emb.row_bytes = nv_rb;
        eng->mtp_fc_hid.qtype = GGML_NVFP4; eng->mtp_fc_hid.row_bytes = nv_rb;
        size_t off_e = mtp_total; mtp_total = align256(mtp_total + nv_bytes);
        mtp_copies.push_back({eng->mtp_fc_emb_host.data(), nv_bytes, off_e, reinterpret_cast<const void**>(&eng->mtp_fc_emb.ptr), -1, 0,
                              false, eh_rows, half_cols, true, 0, half_bytes, half_rb, nv_rb, eh_rows});
        size_t off_h = mtp_total; mtp_total = align256(mtp_total + nv_bytes);
        mtp_copies.push_back({eng->mtp_fc_hid_host.data(), nv_bytes, off_h, reinterpret_cast<const void**>(&eng->mtp_fc_hid.ptr), -1, 0,
                              false, eh_rows, half_cols, true, 0, half_bytes, half_rb, nv_rb, eh_rows});
      } else {
        size_t off_e = mtp_total; mtp_total = align256(mtp_total + half_bytes);
        mtp_copies.push_back({eng->mtp_fc_emb_host.data(), half_bytes, off_e, reinterpret_cast<const void**>(&eng->mtp_fc_emb.ptr), -1, 0});
        size_t off_h = mtp_total; mtp_total = align256(mtp_total + half_bytes);
        mtp_copies.push_back({eng->mtp_fc_hid_host.data(), half_bytes, off_h, reinterpret_cast<const void**>(&eng->mtp_fc_hid.ptr), -1, 0});
      }
    }

    const auto& ms = cfg.mtp_layer;
    auto& ML = eng->mtp_layer;
    ML.is_full = 1;
    bind_f32(ms.hc_attn_norm, ML.hc_attn_norm, 2);
    bind_mat(ms.hc_attn_down, ML.hc_attn_down, 2, true, false, 1);
    bind_mat(ms.hc_attn_up, ML.hc_attn_up, 2, true, false, 2);
    bind_mat(ms.hc_attn_inject, ML.hc_attn_inject, 2);
    bind_f32(ms.hc_ffn_norm, ML.hc_ffn_norm, 2);
    bind_mat(ms.hc_ffn_down, ML.hc_ffn_down, 2, true, false, 1);
    bind_mat(ms.hc_ffn_up, ML.hc_ffn_up, 2, true, false, 2);
    bind_mat(ms.hc_ffn_inject, ML.hc_ffn_inject, 2);
    bind_mat(ms.attn_q, ML.attn_q, 2, false, false, 0, true);
    bind_mat(ms.attn_k, ML.attn_k, 2, false, false, 0, true);
    bind_mat(ms.attn_v, ML.attn_v, 2, false, false, 0, true);
    bind_mat(ms.attn_o, ML.attn_o, 2, false, false, 0, true);
    bind_f32(ms.attn_q_norm, ML.attn_q_norm, 2);
    bind_f32(ms.attn_k_norm, ML.attn_k_norm, 2);
    bind_mat(ms.ffn_gate_inp, ML.ffn_gate_inp, 2, false, false, 1);
    bind_f32(ms.ffn_gate_inp_shexp, ML.ffn_gate_inp_shexp, 2);
    bind_mat(ms.ffn_gate_shexp, ML.ffn_gate_shexp, 2, false, false, 0, true);
    bind_mat(ms.ffn_up_shexp, ML.ffn_up_shexp, 2, false, false, 0, true);
    bind_mat(ms.ffn_down_shexp, ML.ffn_down_shexp, 2, false, false, 0, true);

    // Optional offline Q8_0 -> Q4_0 compaction of MTP's 512 experts (-1.17 GiB VRAM & 2x draft speed!)
    if (cfg.mtp_quant_q4 && ms.ffn_gate_exps.qtype == GGML_Q8_0 &&
        ms.ffn_up_exps.qtype == GGML_Q8_0 && ms.ffn_down_exps.qtype == GGML_Q8_0) {
      auto conv_exp = [&](const TensorSpec& ts, RawMatrixDesc& dst, int64_t& eb_out, std::vector<uint8_t>& buf) {
        const int32_t rb4 = (ts.cols / 32) * 18;
        const int64_t eb4 = static_cast<int64_t>(ts.rows) * rb4;
        const int64_t tot4 = eb4 * ts.n_experts;
        buf.resize(static_cast<size_t>(tot4));
        const uint8_t* src_p = eng->host_ptr_of(ts);
        const int64_t nblk_per_exp = (static_cast<int64_t>(ts.rows) * ts.cols) / 32;
        const int n_thr = std::min<int>(8, std::max<int>(1, ts.n_experts));
        std::vector<std::thread> ths;
        for (int t = 0; t < n_thr; ++t) {
          ths.emplace_back([&, t]() {
            const int e0 = (ts.n_experts * t) / n_thr;
            const int e1 = (ts.n_experts * (t + 1)) / n_thr;
            for (int e = e0; e < e1; ++e) {
              convert_q8_0_to_q4_0_blocks(
                  src_p + static_cast<size_t>(e) * static_cast<size_t>(ts.rows) * ts.row_bytes,
                  buf.data() + static_cast<size_t>(e) * static_cast<size_t>(eb4),
                  nblk_per_exp);
            }
          });
        }
        for (auto& th : ths) th.join();
        dst = RawMatrixDesc{GGML_Q4_0, ts.rows, ts.cols, rb4, buf.data()};
        eb_out = eb4;
        if (cfg.use_cuda) {
          size_t off = mtp_total; mtp_total = align256(mtp_total + static_cast<size_t>(tot4));
          mtp_copies.push_back({buf.data(), static_cast<size_t>(tot4), off, reinterpret_cast<const void**>(&dst.ptr), -1, 0});
        }
      };
      conv_exp(ms.ffn_gate_exps, ML.ffn_gate_exps, ML.gate_exp_bytes, mtp_q4_tmp_g);
      conv_exp(ms.ffn_up_exps,   ML.ffn_up_exps,   ML.up_exp_bytes,   mtp_q4_tmp_u);
      conv_exp(ms.ffn_down_exps, ML.ffn_down_exps, ML.down_exp_bytes, mtp_q4_tmp_d);
      if (!cfg.use_cuda) {
        // Persist converted Q4 buffers for CPU execution
        const size_t sg = mtp_q4_tmp_g.size(), su = mtp_q4_tmp_u.size(), sd = mtp_q4_tmp_d.size();
        eng->mtp_exps_q4_host.resize(sg + su + sd);
        memcpy(eng->mtp_exps_q4_host.data(), mtp_q4_tmp_g.data(), sg);
        memcpy(eng->mtp_exps_q4_host.data() + sg, mtp_q4_tmp_u.data(), su);
        memcpy(eng->mtp_exps_q4_host.data() + sg + su, mtp_q4_tmp_d.data(), sd);
        ML.ffn_gate_exps.ptr = eng->mtp_exps_q4_host.data();
        ML.ffn_up_exps.ptr   = eng->mtp_exps_q4_host.data() + sg;
        ML.ffn_down_exps.ptr = eng->mtp_exps_q4_host.data() + sg + su;
      }
    } else if (eng->hip_iu4_enabled && cfg.use_cuda &&
               !(getenv("STRATA_HIP_NO_MTP_I4H") && atoi(getenv("STRATA_HIP_NO_MTP_I4H")) != 0) &&
               ms.ffn_gate_exps.qtype == GGML_NVFP4 && ms.ffn_up_exps.qtype == GGML_NVFP4 && ms.ffn_down_exps.qtype == GGML_NVFP4 &&
               (ms.ffn_gate_exps.cols & 127) == 0 && (ms.ffn_up_exps.cols & 127) == 0 && (ms.ffn_down_exps.cols & 127) == 0 &&
               ms.ffn_gate_exps.n_experts > 0) {
      auto bind_mtp_exp_i4h = [&](const TensorSpec& ts, RawMatrixDesc& dst, int64_t& eb_out) {
        const uint8_t* hp = eng->host_ptr_of(ts);
        const int32_t i4h_rb = i4h_row_bytes(ts.cols);
        const int32_t tot_rows = ts.rows * std::max<int32_t>(1, ts.n_experts);
        const size_t i4h_bytes = static_cast<size_t>(tot_rows) * static_cast<size_t>(i4h_rb);
        dst = RawMatrixDesc{GGML_I4_H, ts.rows, ts.cols, i4h_rb, hp, 0.0f};
        eb_out = static_cast<int64_t>(ts.rows) * static_cast<int64_t>(i4h_rb);
        size_t off = mtp_total;
        mtp_total = align256(mtp_total + i4h_bytes);
        mtp_copies.push_back({hp, i4h_bytes, off, reinterpret_cast<const void**>(&dst.ptr), ts.shard_idx, ts.file_offset,
                              false, tot_rows, ts.cols, false, GGML_I4_H,
                              static_cast<size_t>(ts.nbytes), ts.row_bytes, i4h_rb, tot_rows});
      };
      bind_mtp_exp_i4h(ms.ffn_gate_exps, ML.ffn_gate_exps, ML.gate_exp_bytes);
      bind_mtp_exp_i4h(ms.ffn_up_exps,   ML.ffn_up_exps,   ML.up_exp_bytes);
      bind_mtp_exp_i4h(ms.ffn_down_exps, ML.ffn_down_exps, ML.down_exp_bytes);
    } else {
      bind_mat(ms.ffn_gate_exps, ML.ffn_gate_exps, 2);
      bind_mat(ms.ffn_up_exps,   ML.ffn_up_exps,   2);
      bind_mat(ms.ffn_down_exps, ML.ffn_down_exps, 2);
      ML.gate_exp_bytes = static_cast<int64_t>(ms.ffn_gate_exps.rows) * ms.ffn_gate_exps.row_bytes;
      ML.up_exp_bytes   = static_cast<int64_t>(ms.ffn_up_exps.rows)   * ms.ffn_up_exps.row_bytes;
      ML.down_exp_bytes = static_cast<int64_t>(ms.ffn_down_exps.rows) * ms.ffn_down_exps.row_bytes;
    }
  }

  const int H = cfg.hidden, hc = cfg.hc_count, hc_dim = hc * H;
  const int Hk = cfg.gdn_key_heads, Hv = cfg.gdn_value_heads;
  const int dk = cfg.gdn_key_dim, dv = cfg.gdn_value_dim;
  const int conv_dim = 2 * Hk * dk + Hv * dv;
  const int Hq = cfg.n_heads, Hkv = cfg.n_kv_heads, hd = cfg.head_dim;

  if (!cfg.use_cuda) {
    if (cfg.ple_layer_id >= 0) {
      eng->cpu_ple_conv_state.assign(static_cast<size_t>(hc_dim) * (cfg.ple_conv_kernel - 1) * cfg.ple_ngram_size, 0.0f);
    }
    eng->cpu_gdn_conv.assign(static_cast<size_t>(cfg.n_linear),
                             std::vector<float>(static_cast<size_t>(conv_dim) * (cfg.gdn_conv_kernel - 1), 0.0f));
    eng->cpu_gdn_S.assign(static_cast<size_t>(cfg.n_linear),
                          std::vector<float>(static_cast<size_t>(Hv) * dk * dv, 0.0f));
    eng->cpu_kv_k.assign(static_cast<size_t>(cfg.n_full),
                         std::vector<float>(static_cast<size_t>(cfg.max_context) * Hkv * hd, 0.0f));
    eng->cpu_kv_v.assign(static_cast<size_t>(cfg.n_full),
                         std::vector<float>(static_cast<size_t>(cfg.max_context) * Hkv * hd, 0.0f));
    if (eng->has_mtp) {
      eng->cpu_mtp_kv_k.assign(static_cast<size_t>(cfg.max_context) * Hkv * hd, 0.0f);
      eng->cpu_mtp_kv_v.assign(static_cast<size_t>(cfg.max_context) * Hkv * hd, 0.0f);
      eng->cpu_mtp_rin_hist.assign(static_cast<size_t>(cfg.max_context), std::vector<float>(static_cast<size_t>(hc_dim), 0.0f));
    }

    if (cfg.exec_mode == 1) {
      int64_t budget = cfg.vram_budget_bytes;
      if (budget <= 0) budget = static_cast<int64_t>(max_single_expert_slot_bytes) * cfg.n_experts_used * cfg.n_layers * 2;
      eng->expert_caches.resize(static_cast<size_t>(cfg.n_layers));
      std::vector<int32_t> slots_per_layer(static_cast<size_t>(cfg.n_layers));
      size_t pool_total = 0;
      int64_t total_slots = 0;
      for (int il = 0; il < cfg.n_layers; ++il) {
        const auto& L = eng->layers[il];
        const size_t sb = align256(static_cast<size_t>(L.gate_exp_bytes)) +
                          align256(static_cast<size_t>(L.up_exp_bytes)) +
                          align256(static_cast<size_t>(L.down_exp_bytes));
        int64_t layer_b = budget / std::max(1, cfg.n_layers);
        int32_t ns = static_cast<int32_t>(layer_b / static_cast<int64_t>(std::max<size_t>(1, sb)));
        ns = std::max(cfg.n_experts_used, std::min(cfg.n_experts, ns));
        slots_per_layer[il] = ns;
        pool_total += static_cast<size_t>(ns) * sb;
        total_slots += ns;
      }
      eng->cpu_cache_pool.resize(pool_total);
      eng->cpu_bypass_pool.resize(static_cast<size_t>(kMaxBypassSlots) * max_single_expert_slot_bytes);
      size_t off = 0;
      for (int il = 0; il < cfg.n_layers; ++il) {
        const auto& L = eng->layers[il];
        const size_t sb = align256(static_cast<size_t>(L.gate_exp_bytes)) +
                          align256(static_cast<size_t>(L.up_exp_bytes)) +
                          align256(static_cast<size_t>(L.down_exp_bytes));
        eng->expert_caches[il].init(cfg.n_experts, slots_per_layer[il], cfg.cache_policy,
                                    L.gate_exp_bytes, L.up_exp_bytes, L.down_exp_bytes,
                                    eng->cpu_cache_pool.data() + off,
                                    L.ffn_gate_exps.ptr, L.ffn_up_exps.ptr, L.ffn_down_exps.ptr);
        off += static_cast<size_t>(slots_per_layer[il]) * sb;
      }
      eng->stats.strata_total_slots = total_slots;
      eng->stats.cold_experts_host_ram_bytes = total_expert_bytes_all;
      eng->stats.experts_vram_bytes = static_cast<int64_t>(pool_total);
    }
#if STRATA_ENABLE_DENSE_INT8_ENABLED
    // [W6-C] Opt-In BF16-Matched INT8 Dense + INT8 lm_head Sidecar (STRATA_DENSE_INT8=<path>, default OFF)
    if (const char* si8_ev = getenv("STRATA_DENSE_INT8"); si8_ev && si8_ev[0]) {
      eng->dense_int8.load_into_engine(eng, si8_ev);
    }
#endif
    if (eng->engine_cfg.kv_codec_mode != 0) {
      (void)eng->kv_codec.configure(
          neutr_kv_codec::CodecMode::CPU, false, eng->engine_cfg.kv_codec_sms, 0);
    }
    return true;
  }

#ifdef STRATA_GPU
  init_cuda_iq_tables();
  upload_fast_spline_meta_const(eng->h_spline_meta);
#ifndef STRATA_HIP_AMD
  // Pre-warm W3 FC2 S4 shared-memory carveout outside any CUDA Graph capture.
  (void)cudaFuncSetAttribute(k_moe_w3_fc2_wide_s4<true,  640>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
  (void)cudaFuncSetAttribute(k_moe_w3_fc2_wide_s4<false, 640>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
  (void)cudaFuncSetAttribute(k_moe_w3_fc2_wide_s4<true,  512>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
  (void)cudaFuncSetAttribute(k_moe_w3_fc2_wide_s4<false, 512>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
  (void)cudaGetLastError();
#endif
  {
    int cur_dev = (eng->dist_device_id >= 0) ? eng->dist_device_id : 0;
    (void)cudaGetDevice(&cur_dev);
#if defined(__CUDACC__) && !defined(STRATA_HIP_AMD) && STRATA_ENABLE_C2C_ZEROCOPY_ENABLED
    // [Galaxy G1.4] Probe NVLink-C2C coherent zero-copy caps (opt-in STRATA_C2C_ZEROCOPY=1)
    eng->c2c_caps = strata::c2c::probe_c2c_caps(cur_dev);
    eng->c2c_zc_on = strata::c2c::c2c_zerocopy_active(eng->c2c_caps);
    if (strata::c2c::env_c2c_zerocopy_enabled()) {
      strata::c2c::log_c2c_caps(eng->c2c_caps, eng->c2c_zc_on);
    }
#endif
#if defined(__CUDACC__) && !defined(STRATA_HIP_AMD)
    if (eng->sm_quota_partitioner.try_init_from_env(&eng->stream, cur_dev)) {
      // [P1-7] Bind copy_stream (overlapped Shared-Expert GEMMs) and df2_proj_stream inside the
      // same hardware SM-quota Green Context, and clamp Qwen's effective SM count for grid sizers!
      if (!eng->sm_quota_partitioner.create_aux_stream(&eng->copy_stream, cudaStreamNonBlocking)) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&eng->copy_stream, cudaStreamNonBlocking));
      }
      if (!eng->sm_quota_partitioner.create_aux_stream(&eng->df2_proj_stream, cudaStreamNonBlocking)) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&eng->df2_proj_stream, cudaStreamNonBlocking));
      }
      eng->effective_num_sms = eng->sm_quota_partitioner.effective_sms(strata_cuda_num_sms());
      strata_qwen_set_sm_quota_override(eng->effective_num_sms);
    } else
#endif
#if defined(__CUDACC__) && !defined(STRATA_HIP_AMD) && STRATA_ENABLE_GREEN_CTX_ENABLED
    // [Galaxy G1.3] Optional CUDA 13.0 Green Contexts SM partition for `stream` + `df2_proj_stream` (opt-in STRATA_GREEN_CTX=1)
    if (eng->galaxy_green_ctx.try_init_from_env(&eng->stream, &eng->df2_proj_stream, cur_dev)) {
      CUDA_CHECK(cudaStreamCreateWithFlags(&eng->copy_stream, cudaStreamNonBlocking));
    } else
#endif
    {
      // [LANE-B] Fallback SM-partitioned CUDA Green Context streams or standard streams
      if (!eng->green_ctx.try_init(&eng->stream, &eng->copy_stream)) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&eng->stream, cudaStreamNonBlocking));
        CUDA_CHECK(cudaStreamCreateWithFlags(&eng->copy_stream, cudaStreamNonBlocking));
      }
      CUDA_CHECK(cudaStreamCreateWithFlags(&eng->df2_proj_stream, cudaStreamNonBlocking));
    }
#ifdef STRATA_GPU
    CUDA_CHECK(cudaStreamCreateWithFlags(&eng->hd_short_fb_cap_stream, cudaStreamNonBlocking));
#endif
    if (eng->engine_cfg.kv_codec_mode != 0) {
      const auto cm = neutr_kv_codec::mode_from_int(eng->engine_cfg.kv_codec_mode);
      const int32_t crc = eng->kv_codec.configure(
          cm, eng->engine_cfg.kv_codec_green_ctx, eng->engine_cfg.kv_codec_sms, cur_dev);
      if (crc != neutr_kv_codec::kOk) {
        fprintf(stderr,
                "[qwen] lossless KV codec requested mode=%s failed (rc=%d), falling back to cpu\n",
                neutr_kv_codec::mode_name(cm), crc);
        (void)eng->kv_codec.configure(
            neutr_kv_codec::CodecMode::CPU, false, eng->engine_cfg.kv_codec_sms, cur_dev);
      }
    }
  }
  CUDA_CHECK(cudaEventCreateWithFlags(&eng->ev_df2_tap_ready, cudaEventDisableTiming));
  CUDA_CHECK(cudaEventCreateWithFlags(&eng->ev_df2_preproj_done, cudaEventDisableTiming));
  CUDA_CHECK(cudaEventCreateWithFlags(&eng->ev_df2_ovl_done, cudaEventDisableTiming));
  CUBLAS_CHECK(cublasCreate(&eng->cublas));
  CUBLAS_CHECK(cublasSetStream(eng->cublas, eng->stream));
  CUBLAS_CHECK(cublasSetMathMode(eng->cublas, CUBLAS_TENSOR_OP_MATH));
  if (cublasLtCreate(&eng->cublas_lt) != CUBLAS_STATUS_SUCCESS) {
    eng->cublas_lt = nullptr;
  }
  CUDA_CHECK(cudaEventCreateWithFlags(&eng->ev_router_done, cudaEventDisableTiming));
  CUDA_CHECK(cudaEventCreateWithFlags(&eng->ev_sel_d2h_done, cudaEventDisableTiming));
  CUDA_CHECK(cudaEventCreateWithFlags(&eng->ev_miss_dma_done, cudaEventDisableTiming));
  for (int i = 0; i < Qwen38Engine::kMaxOverlapEvents; ++i) {
    CUDA_CHECK(cudaEventCreateWithFlags(&eng->ev_router_done_l[i], cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&eng->ev_miss_dma_done_l[i], cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&eng->ev_gdn_fork_l[i], cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&eng->ev_gdn_ba_l[i], cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&eng->ev_gdn_z_l[i], cudaEventDisableTiming));
  }
  for (int i = 0; i < 16; ++i) {
    CUDA_CHECK(cudaEventCreateWithFlags(&eng->ev_miss_dma_k[i], cudaEventDisableTiming));
  }

  // Upload contiguous spline tables (direct + segs + hints) & pin in persistent L2!
  CUDA_CHECK(cudaMalloc(&eng->d_spline_meta, TBL_COUNT * sizeof(FastSplineMeta)));
  CUDA_CHECK(cudaMemcpy(eng->d_spline_meta, eng->h_spline_meta, TBL_COUNT * sizeof(FastSplineMeta), cudaMemcpyHostToDevice));
  {
    std::vector<BranchlessL1SplineBuf> h_bl_l1;
    build_branchless_spline_l1(eng->h_spline_meta, eng->h_spline_segs, eng->h_spline_hints, h_bl_l1);
    std::vector<FlatBlL1SplineBuf> h_flat_l1;
    build_flat_spline_l1(eng->h_spline_meta, eng->h_spline_segs, h_bl_l1, h_flat_l1);
    const size_t dir_b  = eng->h_spline_direct.size() * sizeof(FastSeg);
    const size_t dir_a  = align256(dir_b);
    const size_t seg_b  = eng->h_spline_segs.size() * sizeof(FastSeg);
    const size_t seg_a  = align256(seg_b);
    const size_t hnt_b  = eng->h_spline_hints.size() * sizeof(uint32_t);
    const size_t hnt_a  = align256(hnt_b);
    const size_t bl_b   = h_bl_l1.size() * sizeof(BranchlessL1SplineBuf);
    const size_t bl_a   = align256(bl_b);
    const size_t flat_b = h_flat_l1.size() * sizeof(FlatBlL1SplineBuf);
    const size_t tot_b  = align256(dir_a + seg_a + hnt_a + bl_a + flat_b);
    CUDA_CHECK(cudaMalloc(&eng->d_spline_buf, tot_b));
    eng->d_spline_direct = reinterpret_cast<FastSeg*>(eng->d_spline_buf);
    eng->d_spline_segs = reinterpret_cast<FastSeg*>(eng->d_spline_buf + dir_a);
    eng->d_spline_hints = reinterpret_cast<uint32_t*>(eng->d_spline_buf + dir_a + seg_a);
    eng->d_spline_bl_l1 = reinterpret_cast<void*>(eng->d_spline_buf + dir_a + seg_a + hnt_a);
    eng->d_spline_flat_l1 = reinterpret_cast<void*>(eng->d_spline_buf + dir_a + seg_a + hnt_a + bl_a);
    CUDA_CHECK(cudaMemcpy(eng->d_spline_direct, eng->h_spline_direct.data(), dir_b, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(eng->d_spline_segs, eng->h_spline_segs.data(), seg_b, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(eng->d_spline_hints, eng->h_spline_hints.data(), hnt_b, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(eng->d_spline_bl_l1, h_bl_l1.data(), bl_b, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(eng->d_spline_flat_l1, h_flat_l1.data(), flat_b, cudaMemcpyHostToDevice));
    eng->d_tbl = FastSplineTables{eng->d_spline_meta, eng->d_spline_segs, eng->d_spline_hints, eng->d_spline_direct, eng->d_spline_bl_l1, eng->d_spline_flat_l1};

#ifndef STRATA_HIP_AMD
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess) {
      // [M9-1A] Reserve full GB10 18 MiB persisting L2 (STRATA_NO_L2_PIN=1 falls back to legacy 12 MiB spline-only)
      eng->persisting_l2_max = eng->l2_pin.init(dev, eng->d_spline_buf, tot_b, eng->stream, eng->copy_stream);
      eng->d_spline_bytes    = eng->l2_pin.default_bytes;
    }
#endif
  }

  // Auto-fallback from Mode 0 (all_in_vram) -> Mode 1 (strata_tiered_cache) when routed MoE experts
  // exceed live free GPU VRAM and Mode 0 was NOT explicitly forced (vram_budget_bytes < 0 sentinel).
  // Runs BEFORE backbone/scratch allocation so Mode 1 uses compact scratch_m=512 (~0.45 GiB vs 6.7 GiB)
  // and skips Mode-0-only repacking (dense P6, BF16 P5, HC SoA/V17-MMA).
  if (eng->cfg.exec_mode == 0 && eng->cfg.vram_budget_bytes >= 0 && eng->ep_size <= 1) {
    bool ext_moe_pack = false;
#if defined(__CUDACC__) && !defined(STRATA_HIP_AMD)
    if (strata_env_str("STRATA_MOE_MIX1", nullptr) != nullptr) ext_moe_pack = true;
    if (strata_env_str("STRATA_SBM_MOE", nullptr) != nullptr) ext_moe_pack = true;
#endif
    if (!ext_moe_pack) {
#ifndef STRATA_HIP_AMD
      const bool allow_p6_est =
          (eng->moe_sub4_qtype == 0) &&
          !strata_env_bool("STRATA_NO_NVFP4_P6", false);
#else
      const bool allow_p6_est = false;
#endif
      auto sat_add = [](size_t a, size_t b) -> size_t {
        return (a > SIZE_MAX - b) ? SIZE_MAX : (a + b);
      };
      auto sat_mul = [](size_t a, size_t b) -> size_t {
        return (a > 0u && b > SIZE_MAX / a) ? SIZE_MAX : (a * b);
      };

      size_t est_mode0_exp_bytes = 0;
      auto add_est_exp = [&](const TensorSpec& ts, const RawMatrixDesc& md, bool is_down) {
        if (ts.nbytes <= 0 || ts.rows <= 0 || ts.cols <= 0 || md.row_bytes <= 0) return;
        const int32_t ne = std::max<int32_t>(1, ts.n_experts);
        const bool p6_ok = allow_p6_est && ts.qtype == GGML_NVFP4 && ts.n_experts > 0 &&
                           (ts.cols & 255) == 0 && (ts.rows & 15) == 0 &&
                           ts.cols <= (is_down ? 768 : 2560);
        const int32_t rb_i32 = p6_ok ? nvfp4_p6_row_bytes(ts.cols) : md.row_bytes;
        if (rb_i32 <= 0) return;
        const size_t rb = static_cast<size_t>(rb_i32);
        const size_t item_bytes = sat_mul(sat_mul(static_cast<size_t>(ne), static_cast<size_t>(ts.rows)), rb);
        const size_t next_sum = sat_add(est_mode0_exp_bytes, item_bytes);
        est_mode0_exp_bytes = (next_sum > SIZE_MAX - 255u) ? SIZE_MAX : align256(next_sum);
      };
      for (int il = 0; il < cfg.n_layers; ++il) {
        const auto& s = eng->layer_specs[il];
        const auto& L = eng->layers[il];
        add_est_exp(s.ffn_gate_exps, L.ffn_gate_exps, false);
        add_est_exp(s.ffn_up_exps,   L.ffn_up_exps,   false);
        add_est_exp(s.ffn_down_exps, L.ffn_down_exps, true);
      }

      // Estimate Mode-0 d_state_buf (prefill scratch + GDN state + static KV cache) + runtime headroom.
      int32_t est_scratch_m = kMaxPrefillChunk;
      if (cfg.max_context > 0 && cfg.max_context < kMaxPrefillChunk) {
        est_scratch_m = std::max<int32_t>(512, std::min<int32_t>(kMaxPrefillChunk, cfg.max_context));
      }
      if (eng->engine_cfg.prefill_chunk >= 16 && eng->engine_cfg.prefill_chunk <= kMaxPrefillChunk) {
        est_scratch_m = std::max<int32_t>(512, eng->engine_cfg.prefill_chunk);
      }
      est_scratch_m = std::max<int32_t>(est_scratch_m, std::max<int32_t>(kMaxBatchVerM, kMaxVerifyM));

      const size_t mb_sz    = static_cast<size_t>(std::max<int32_t>(1, est_scratch_m));
      const size_t h_sz     = static_cast<size_t>(std::max<int32_t>(0, H));
      const size_t hc_sz    = static_cast<size_t>(std::max<int32_t>(0, hc_dim));
      const size_t cd_sz    = static_cast<size_t>(std::max<int32_t>(0, conv_dim));
      const size_t hvdv_sz  = sat_mul(static_cast<size_t>(std::max<int32_t>(0, Hv)),
                                      static_cast<size_t>(std::max<int32_t>(0, dv)));
      const size_t hqhd_sz  = sat_mul(static_cast<size_t>(std::max<int32_t>(0, Hq)),
                                      static_cast<size_t>(std::max<int32_t>(0, hd)));
      const size_t hkvhd_sz = sat_mul(static_cast<size_t>(std::max<int32_t>(0, Hkv)),
                                      static_cast<size_t>(std::max<int32_t>(0, hd)));
      const size_t ple_sz   = static_cast<size_t>(std::max<int32_t>(32, cfg.ple_n_heads * cfg.ple_head_dim));
      const size_t nexp_u   = static_cast<size_t>(std::max<int32_t>(0, cfg.n_experts_used));
      const size_t moei_sz  = static_cast<size_t>(std::max<int32_t>(0, cfg.moe_inter));
      const size_t shex_sz  = static_cast<size_t>(std::max<int32_t>(0, cfg.shexp_inter));
      const size_t nexp_sz  = static_cast<size_t>(std::max<int32_t>(0, cfg.n_experts));

      size_t scratch_f32_per_tok = 0;
      scratch_f32_per_tok = sat_add(scratch_f32_per_tok, sat_mul(eng->has_mtp ? 14u : 10u, hc_sz));
      scratch_f32_per_tok = sat_add(scratch_f32_per_tok, sat_mul(eng->has_mtp ? 6u : 4u, h_sz));
      scratch_f32_per_tok = sat_add(scratch_f32_per_tok, ple_sz);
      scratch_f32_per_tok = sat_add(scratch_f32_per_tok, sat_mul(2u, cd_sz));
      scratch_f32_per_tok = sat_add(scratch_f32_per_tok, sat_mul(3u, hvdv_sz));
      scratch_f32_per_tok = sat_add(scratch_f32_per_tok, sat_mul(4u, hqhd_sz));
      scratch_f32_per_tok = sat_add(scratch_f32_per_tok, sat_mul(2u, hkvhd_sz));
      scratch_f32_per_tok = sat_add(scratch_f32_per_tok, sat_mul(nexp_u, sat_add(moei_sz, h_sz)));
      scratch_f32_per_tok = sat_add(scratch_f32_per_tok, sat_mul(2u, shex_sz));
      scratch_f32_per_tok = sat_add(scratch_f32_per_tok, nexp_sz);

      size_t q8_elems_per_tok = 0;
      q8_elems_per_tok = sat_add(q8_elems_per_tok, hc_sz);
      q8_elems_per_tok = sat_add(q8_elems_per_tok, h_sz);
      q8_elems_per_tok = sat_add(q8_elems_per_tok, ple_sz);
      q8_elems_per_tok = sat_add(q8_elems_per_tok, hvdv_sz);
      q8_elems_per_tok = sat_add(q8_elems_per_tok, hqhd_sz);
      q8_elems_per_tok = sat_add(q8_elems_per_tok, sat_mul(nexp_u, moei_sz));
      q8_elems_per_tok = sat_add(q8_elems_per_tok, shex_sz);
      if (eng->has_mtp) {
        q8_elems_per_tok = sat_add(q8_elems_per_tok, sat_add(h_sz, hc_sz));
      }
      const size_t max_fp16_cols_est = std::max<size_t>({hc_sz, cd_sz, hqhd_sz, hvdv_sz, shex_sz, 2048u});
      size_t scratch_bytes_per_tok = sat_mul(scratch_f32_per_tok, sizeof(float));
      scratch_bytes_per_tok = sat_add(scratch_bytes_per_tok, sat_add(q8_elems_per_tok, q8_elems_per_tok >> 2));
      if (cfg.use_q8x2) {
        scratch_bytes_per_tok = sat_add(scratch_bytes_per_tok, q8_elems_per_tok);
      }
      scratch_bytes_per_tok = sat_add(scratch_bytes_per_tok, sat_mul(max_fp16_cols_est, sizeof(__half)));

      size_t est_scratch_bytes = sat_mul(mb_sz, scratch_bytes_per_tok);
      est_scratch_bytes = sat_add(est_scratch_bytes, kMaxFp16WeightElems * sizeof(__half));
      est_scratch_bytes = sat_add(est_scratch_bytes,
                                  sat_mul(static_cast<size_t>(kMaxBatchVerM),
                                          sat_mul(static_cast<size_t>(std::max<int32_t>(0, cfg.vocab)), sizeof(float))));
      est_scratch_bytes = sat_add(est_scratch_bytes, 32ULL << 20);  // cuBLAS workspace

      const size_t n_lin_sz = static_cast<size_t>(std::max<int32_t>(0, cfg.n_linear));
      const size_t gdn_conv_k = static_cast<size_t>(std::max<int32_t>(0, cfg.gdn_conv_kernel - 1));
      const size_t gdn_s_one = sat_mul(n_lin_sz,
                                       sat_mul(hvdv_sz,
                                               sat_mul(static_cast<size_t>(std::max<int32_t>(0, dk)),
                                                       sizeof(__nv_bfloat16))));
      const size_t gdn_c_one = sat_mul(n_lin_sz, sat_mul(cd_sz, sat_mul(gdn_conv_k, sizeof(float))));
      const size_t gdn_one = sat_add(gdn_s_one, gdn_c_one);
      const size_t est_gdn_bytes = (eng->has_mtp || cfg.suffix_lookup) ? sat_mul(2u, gdn_one) : gdn_one;

      size_t vram_free = 0, vram_total = 0;
      const bool have_vram_info = (est_mode0_exp_bytes > 0u) &&
                                  (cudaMemGetInfo(&vram_free, &vram_total) == cudaSuccess);

      size_t est_kv_bytes = 0;
      if (have_vram_info && cfg.max_context > 0 && cfg.n_full > 0) {
        int vmm_req = -1;
        if (strata_env_str("STRATA_VMM_KV", nullptr) != nullptr) {
          vmm_req = strata_env_bool("STRATA_VMM_KV", false) ? 1 : 0;
        }
        const bool tight_24g_est = (vram_total > 0u && vram_total <= (26ULL << 30));
        const bool will_use_vmm = (eng->use_fp8_kv || eng->use_nvfp4_kv) &&
            ((vmm_req == 1) || (vmm_req < 0 && (cfg.max_context >= 262144 || (tight_24g_est && cfg.max_context >= 32768))));
        if (!will_use_vmm) {
          const size_t kv_layers = static_cast<size_t>(cfg.n_full) + (eng->has_mtp ? 1u : 0u);
          const size_t ctx_sz = static_cast<size_t>(cfg.max_context);
          const size_t hkv_sz = static_cast<size_t>(std::max<int32_t>(0, Hkv));
          const size_t hd_sz  = static_cast<size_t>(std::max<int32_t>(0, hd));
          size_t bytes_per_tok_head = 0;
          if (eng->use_nvfp4_kv) {
            bytes_per_tok_head = sat_add(hd_sz, sat_add(hd_sz >> 3, 2u * sizeof(float)));
          } else if (eng->use_fp8_kv) {
            bytes_per_tok_head = sat_add(sat_mul(2u, hd_sz), 2u * sizeof(float));
          } else if (eng->use_fp16_kv) {
            bytes_per_tok_head = sat_mul(hd_sz, 2u * sizeof(__half));
          } else {
            bytes_per_tok_head = sat_mul(hd_sz, 2u * sizeof(float));
          }
          const size_t kv_per_layer = sat_mul(ctx_sz, sat_mul(hkv_sz, bytes_per_tok_head));
          est_kv_bytes = sat_mul(kv_layers, kv_per_layer);
        }
      }

      const size_t est_state_bytes = sat_add(sat_add(est_scratch_bytes, est_gdn_bytes),
                                             sat_add(est_kv_bytes, 512ULL << 20));
      const size_t est_non_exp_bytes = sat_add(sat_add(bb_total, mtp_total), est_state_bytes);
      const bool mode0_exceeds_vram = have_vram_info &&
          (est_mode0_exp_bytes > vram_free || est_non_exp_bytes > vram_free - est_mode0_exp_bytes);
      if (mode0_exceeds_vram) {
        eng->cfg.exec_mode = 1;
        if (eng->moe_sub4_qtype != 0) {
          eng->moe_sub4_qtype = 0;
          max_single_expert_slot_bytes = 0;
          for (int il = 0; il < cfg.n_layers; ++il) {
            const auto& s = eng->layer_specs[il];
            auto& L = eng->layers[il];
            L.ffn_gate_exps.qtype     = s.ffn_gate_exps.qtype;
            L.ffn_gate_exps.row_bytes = s.ffn_gate_exps.row_bytes;
            L.ffn_up_exps.qtype       = s.ffn_up_exps.qtype;
            L.ffn_up_exps.row_bytes   = s.ffn_up_exps.row_bytes;
            L.ffn_down_exps.qtype     = s.ffn_down_exps.qtype;
            L.ffn_down_exps.row_bytes = s.ffn_down_exps.row_bytes;
            L.gate_exp_bytes = static_cast<int64_t>(L.ffn_gate_exps.rows) * L.ffn_gate_exps.row_bytes;
            L.up_exp_bytes   = static_cast<int64_t>(L.ffn_up_exps.rows)   * L.ffn_up_exps.row_bytes;
            L.down_exp_bytes = static_cast<int64_t>(L.ffn_down_exps.rows) * L.ffn_down_exps.row_bytes;
            const size_t sb = align256(static_cast<size_t>(L.gate_exp_bytes)) +
                              align256(static_cast<size_t>(L.up_exp_bytes)) +
                              align256(static_cast<size_t>(L.down_exp_bytes));
            if (sb > max_single_expert_slot_bytes) max_single_expert_slot_bytes = sb;
          }
          eng->max_slot_stride = max_single_expert_slot_bytes;
        }
        const size_t auto_headroom = (vram_total <= (26ULL << 30)) ? (2048ULL << 20) : (3072ULL << 20);
        const size_t safe_cap_sz = (vram_free > auto_headroom)
            ? (vram_free - auto_headroom)
            : ((vram_free / 4u) * 3u);
        const int64_t safe_cap = static_cast<int64_t>(
            std::min<size_t>(safe_cap_sz, static_cast<size_t>(INT64_MAX)));
        eng->cfg.vram_budget_bytes = (eng->cfg.vram_budget_bytes > 0)
            ? std::min<int64_t>(eng->cfg.vram_budget_bytes, safe_cap)
            : safe_cap;
        const double gib = 1024.0 * 1024.0 * 1024.0;
        const double est_total_gib =
            (static_cast<double>(est_mode0_exp_bytes) + static_cast<double>(est_non_exp_bytes)) / gib;
        fprintf(stderr,
                "[STRATA-EXEC-MODE] Mode 0 (all_in_vram) requires ~%.2f GiB VRAM "
                "(experts=%.2f GiB, backbone+mtp=%.2f GiB, state+kv=%.2f GiB), exceeding free VRAM %.2f GiB / %.2f GiB "
                "-> auto-switching to --exec-mode strata_tiered_cache --vram-budget-gib %.1f "
                "(pass --exec-mode all_in_vram to require full VRAM or "
                "--exec-mode strata_tiered_cache --vram-budget-gib <N> to tune the cache budget)\n",
                est_total_gib,
                static_cast<double>(est_mode0_exp_bytes) / gib,
                static_cast<double>(bb_total + mtp_total) / gib,
                static_cast<double>(est_state_bytes) / gib,
                static_cast<double>(vram_free) / gib,
                static_cast<double>(vram_total) / gib,
                static_cast<double>(eng->cfg.vram_budget_bytes) / gib);
      }
    }
  }

  // Upload backbone (~3.8 GiB with in-VRAM 16B-aligned Q8_P or opt-in NVFP4 HC compaction!)
  std::vector<uint8_t> tmp_hc_q8;
  uint16_t* d_hc_bf16_tmp = nullptr;
  size_t d_hc_bf16_cap = 0;
  size_t hc_nvfp4_mats = 0, hc_nvfp4_src_b = 0, hc_nvfp4_dst_b = 0;
  size_t dense_i4h_mats = 0, dense_i4h_src_b = 0, dense_i4h_dst_b = 0;
  size_t fp8_mma_mats = 0, fp8_mma_src_b = 0, fp8_mma_dst_b = 0;
  auto upload_item = [&](uint8_t* gpu_base, const CopyItem& it) {
#if (defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0))
    if (it.quant_nvfp4_to_sub4 == GGML_FP8_MMA || it.quant_nvfp4_to_sub4 == GGML_FP8_HC_UP) {
      const size_t bf16_bytes = static_cast<size_t>(it.rows) * static_cast<size_t>(it.cols) * 2u;
      if (d_hc_bf16_cap < bf16_bytes) {
        if (d_hc_bf16_tmp) CUDA_CHECK(cudaFree(d_hc_bf16_tmp));
        CUDA_CHECK(cudaMalloc(&d_hc_bf16_tmp, bf16_bytes));
        d_hc_bf16_cap = bf16_bytes;
      }
      if (it.src_row_bytes == it.cols * 2) {
        CUDA_CHECK(cudaMemcpy(d_hc_bf16_tmp, it.src, bf16_bytes, cudaMemcpyHostToDevice));
      } else {
        // Source is NVFP4 (e.g. ssm_beta / ssm_alpha [48, 2560]): exact host dequant -> BF16 -> per-32-group FP8_MMA!
        if (tmp_hc_q8.size() < bf16_bytes) tmp_hc_q8.resize(bf16_bytes);
        std::vector<float> f32_row(static_cast<size_t>(it.cols));
        uint16_t* dst_bf16 = reinterpret_cast<uint16_t*>(tmp_hc_q8.data());
        for (int32_t r = 0; r < it.rows; ++r) {
          cpu_dequant_row(GGML_NVFP4, it.src + static_cast<size_t>(r) * it.src_row_bytes, f32_row.data(), it.cols);
          uint16_t* out_r = dst_bf16 + static_cast<size_t>(r) * it.cols;
          for (int32_t c = 0; c < it.cols; ++c) {
            uint32_t u;
            memcpy(&u, &f32_row[static_cast<size_t>(c)], sizeof(u));
            const uint32_t lsb = (u >> 16) & 1u;
            u += 0x7FFFu + lsb;
            out_r[c] = static_cast<uint16_t>(u >> 16);
          }
        }
        CUDA_CHECK(cudaMemcpy(d_hc_bf16_tmp, tmp_hc_q8.data(), bf16_bytes, cudaMemcpyHostToDevice));
      }
      if (it.quant_nvfp4_to_sub4 == GGML_FP8_HC_UP) {
        k_convert_bf16_hc_up_to_fp8_mma<<<dim3(cfg.hidden >> 5, cfg.hc_count), 256, 0, eng->stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(d_hc_bf16_tmp), gpu_base + it.dst_off,
            cfg.hidden, cfg.hc_count, it.cols);
      } else {
        k_convert_bf16_to_fp8_mma<<<it.rows >> 4, 256, 0, eng->stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(d_hc_bf16_tmp), gpu_base + it.dst_off,
            it.rows, it.cols);
      }
      CUDA_CHECK(cudaStreamSynchronize(eng->stream));
      fp8_mma_mats += 1;
      fp8_mma_src_b += it.src_nbytes;
      fp8_mma_dst_b += it.nbytes;
    } else
#endif
#ifdef STRATA_HIP_AMD
    if (it.quant_nvfp4_to_sub4 == GGML_BF16) {
      if (tmp_hc_q8.size() < it.nbytes) tmp_hc_q8.resize(it.nbytes);
      std::vector<float> f32_row(static_cast<size_t>(it.cols));
      uint16_t* dst_bf16 = reinterpret_cast<uint16_t*>(tmp_hc_q8.data());
      for (int32_t r = 0; r < it.rows; ++r) {
        cpu_dequant_row(GGML_NVFP4, it.src + static_cast<size_t>(r) * it.src_row_bytes, f32_row.data(), it.cols);
        uint16_t* out_r = dst_bf16 + static_cast<size_t>(r) * it.cols;
        for (int32_t c = 0; c < it.cols; ++c) {
          uint32_t u;
          memcpy(&u, &f32_row[static_cast<size_t>(c)], sizeof(u));
          const uint32_t lsb = (u >> 16) & 1u;
          u += 0x7FFFu + lsb;
          out_r[c] = static_cast<uint16_t>(u >> 16);
        }
      }
      CUDA_CHECK(cudaMemcpy(gpu_base + it.dst_off, tmp_hc_q8.data(), it.nbytes, cudaMemcpyHostToDevice));
    } else if (it.quant_nvfp4_to_sub4 == GGML_I4_H) {
      if (d_hc_bf16_cap < it.src_nbytes) {
        if (d_hc_bf16_tmp) CUDA_CHECK(cudaFree(d_hc_bf16_tmp));
        CUDA_CHECK(cudaMalloc(&d_hc_bf16_tmp, it.src_nbytes));
        d_hc_bf16_cap = it.src_nbytes;
      }
      CUDA_CHECK(cudaMemcpy(d_hc_bf16_tmp, it.src, it.src_nbytes, cudaMemcpyHostToDevice));
      if (it.src_row_bytes == it.cols * 2) {
        k_rdna35_convert_bf16_to_i4h_256_1sc<<<static_cast<uint32_t>(it.rows), 256, 0, eng->stream>>>(
            reinterpret_cast<const uint16_t*>(d_hc_bf16_tmp),
            gpu_base + it.dst_off, it.dst_row_bytes, it.rows, it.cols);
      } else if (strata_hip_i4h_pb_enabled()) {
        const int blk = ((it.cols & 255) == 0) ? 256 : 128;
        const uint32_t g_pb = static_cast<uint32_t>((static_cast<int64_t>(it.rows) * (it.cols / blk) + 7) >> 3);
        k_rdna35_convert_nvfp4_to_i4h<<<g_pb, 256, 0, eng->stream>>>(
            reinterpret_cast<const uint8_t*>(d_hc_bf16_tmp), it.src_row_bytes,
            gpu_base + it.dst_off, it.dst_row_bytes, it.rows, it.cols);
      } else {
        k_rdna35_convert_nvfp4_to_i4h_1sc_all<<<static_cast<uint32_t>(it.rows), 256, 0, eng->stream>>>(
            reinterpret_cast<const uint8_t*>(d_hc_bf16_tmp), it.src_row_bytes,
            gpu_base + it.dst_off, it.dst_row_bytes, it.rows, it.cols);
      }
      CUDA_CHECK(cudaStreamSynchronize(eng->stream));
      dense_i4h_mats += 1;
      dense_i4h_src_b += it.src_nbytes;
      dense_i4h_dst_b += it.nbytes;
    } else
#endif
    if (it.quant_bf16_to_nvfp4) {
      if (d_hc_bf16_cap < it.src_nbytes) {
        if (d_hc_bf16_tmp) CUDA_CHECK(cudaFree(d_hc_bf16_tmp));
        CUDA_CHECK(cudaMalloc(&d_hc_bf16_tmp, it.src_nbytes));
        d_hc_bf16_cap = it.src_nbytes;
      }
      CUDA_CHECK(cudaMemcpy(d_hc_bf16_tmp, it.src, it.src_nbytes, cudaMemcpyHostToDevice));
      k_quant_bf16_to_nvfp4_rows<<<it.rows, 256, 0, eng->stream>>>(
          d_hc_bf16_tmp, gpu_base + it.dst_off, it.rows, it.cols, it.dst_row_bytes);
      CUDA_CHECK(cudaStreamSynchronize(eng->stream));
      hc_nvfp4_mats += 1;
      hc_nvfp4_src_b += it.src_nbytes;
      hc_nvfp4_dst_b += it.nbytes;
    } else if (it.quant_bf16_to_q8) {
      if (tmp_hc_q8.size() < it.nbytes) tmp_hc_q8.resize(it.nbytes);
      convert_bf16_to_q8p_rows(reinterpret_cast<const uint16_t*>(it.src), tmp_hc_q8.data(), it.rows, it.cols);
      CUDA_CHECK(cudaMemcpy(gpu_base + it.dst_off, tmp_hc_q8.data(), it.nbytes, cudaMemcpyHostToDevice));
    } else {
      CUDA_CHECK(cudaMemcpy(gpu_base + it.dst_off, it.src, it.nbytes, cudaMemcpyHostToDevice));
    }
    *it.target_ptr_slot = gpu_base + it.dst_off;
  };
  eng->d_backbone_bytes = bb_total;
  if (!eng->alloc_vmm_weight_slab(eng->vmm_backbone_slab, eng->d_backbone, bb_total, nullptr)) {
    CUDA_CHECK(cudaMalloc(&eng->d_backbone, bb_total));
  }
  for (const auto& it : bb_copies) upload_item(eng->d_backbone, it);
  // Upload MTP weights BEFORE building HIP HC/Router sidecars so mtp_layer & mtp_hc_head are already on GPU!
  if (eng->has_mtp && mtp_total > 0) {
    eng->d_mtp_bytes = mtp_total;
    if (!eng->alloc_vmm_weight_slab(eng->vmm_mtp_weights_slab, eng->d_mtp_weights, mtp_total, nullptr)) {
      CUDA_CHECK(cudaMalloc(&eng->d_mtp_weights, mtp_total));
    }
    for (const auto& it : mtp_copies) upload_item(eng->d_mtp_weights, it);
    // Release temporary MTP host buffers now that they are on GPU!
    eng->mtp_fc_emb_host.clear(); eng->mtp_fc_emb_host.shrink_to_fit();
    eng->mtp_fc_hid_host.clear(); eng->mtp_fc_hid_host.shrink_to_fit();
  }
#ifdef STRATA_HIP_AMD
  if (eng->hip_iu4_enabled && (cfg.hidden & 255) == 0 && cfg.hc_count == 4 &&
      (cfg.hc_lowrank == 320 || cfg.hc_lowrank == 256)) {
    // Build lightweight on-GPU I4_H sidecars for HC_DOWN (H256) and HC_UP (H64 1-scale) unless STRATA_HIP_NO_HC_I4H=1
    // (disabling HC I4_H keeps BF16/Q8_P Hyper-Connections exact instead of 1-scale 4-bit across 10,240 cols).
    // Wave V15: Default HC to exact Q8_P native IU8 WMMA (0.0000 KL); STRATA_HIP_NO_HC_I4H=0 opts back into legacy HC I4_H
    static const bool hip_no_hc_i4h = !(getenv("STRATA_HIP_NO_HC_I4H") && atoi(getenv("STRATA_HIP_NO_HC_I4H")) == 0);
    const int32_t hc_dim = cfg.hc_count * cfg.hidden;
    const int32_t dn_rb = i4h_row_bytes(hc_dim);
    const int32_t up_rb = ((cfg.hc_lowrank >> 1) + 2 + 15) & ~15;  // 176 B for K=320
    size_t hc_i4h_tot = 0;
    auto add_off = [&](size_t nb) -> size_t {
      const size_t o = hc_i4h_tot;
      hc_i4h_tot += align256(nb);
      return o;
    };
    struct HcI4hJob { const RawMatrixDesc* src; RawMatrixDesc* dst; size_t off; int32_t rb; int kind; }; // 0=dn, 1=up, 2=inj_bf16
    std::vector<HcI4hJob> hc_jobs;
    auto add_layer_hc_jobs = [&](ResolvedLayer& L) {
      if (L.hc_attn_down.qtype == GGML_Q8_P && L.hc_attn_down.cols == hc_dim &&
          L.hc_attn_up.qtype == GGML_Q8_P && L.hc_attn_up.cols == cfg.hc_lowrank) {
        hc_jobs.push_back({&L.hc_attn_down, &L.hc_attn_down_i4h, add_off(static_cast<size_t>(L.hc_attn_down.rows) * dn_rb), dn_rb, 0});
        hc_jobs.push_back({&L.hc_attn_up,   &L.hc_attn_up_i4h,   add_off(static_cast<size_t>(L.hc_attn_up.rows)   * up_rb), up_rb, 1});
        if (L.hc_attn_inject.qtype == GGML_BF16 && L.hc_attn_inject.rows == cfg.hc_count && L.hc_attn_inject.cols == hc_dim) {
          hc_jobs.push_back({&L.hc_attn_inject, &L.hc_attn_inject_i4h, add_off(static_cast<size_t>(L.hc_attn_inject.rows) * dn_rb), dn_rb, 2});
        }
      }
      if (L.hc_ffn_down.qtype == GGML_Q8_P && L.hc_ffn_down.cols == hc_dim &&
          L.hc_ffn_up.qtype == GGML_Q8_P && L.hc_ffn_up.cols == cfg.hc_lowrank) {
        hc_jobs.push_back({&L.hc_ffn_down, &L.hc_ffn_down_i4h, add_off(static_cast<size_t>(L.hc_ffn_down.rows) * dn_rb), dn_rb, 0});
        hc_jobs.push_back({&L.hc_ffn_up,   &L.hc_ffn_up_i4h,   add_off(static_cast<size_t>(L.hc_ffn_up.rows)   * up_rb), up_rb, 1});
        if (L.hc_ffn_inject.qtype == GGML_BF16 && L.hc_ffn_inject.rows == cfg.hc_count && L.hc_ffn_inject.cols == hc_dim) {
          hc_jobs.push_back({&L.hc_ffn_inject, &L.hc_ffn_inject_i4h, add_off(static_cast<size_t>(L.hc_ffn_inject.rows) * dn_rb), dn_rb, 2});
        }
      }
    };
    if (!hip_no_hc_i4h) {
      for (int il = 0; il < cfg.n_layers; ++il) {
        add_layer_hc_jobs(eng->layers[static_cast<size_t>(il)]);
      }
      if (eng->hc_head_down.qtype == GGML_Q8_P && eng->hc_head_down.cols == hc_dim &&
          eng->hc_head_up.qtype == GGML_Q8_P && eng->hc_head_up.cols == cfg.hc_lowrank) {
        hc_jobs.push_back({&eng->hc_head_down, &eng->hc_head_down_i4h, add_off(static_cast<size_t>(eng->hc_head_down.rows) * dn_rb), dn_rb, 0});
        hc_jobs.push_back({&eng->hc_head_up,   &eng->hc_head_up_i4h,   add_off(static_cast<size_t>(eng->hc_head_up.rows)   * up_rb), up_rb, 1});
      }
      if (eng->has_mtp) {
        add_layer_hc_jobs(eng->mtp_layer);
        if (eng->mtp_hc_head_down.qtype == GGML_Q8_P && eng->mtp_hc_head_down.cols == hc_dim &&
            eng->mtp_hc_head_up.qtype == GGML_Q8_P && eng->mtp_hc_head_up.cols == cfg.hc_lowrank) {
          hc_jobs.push_back({&eng->mtp_hc_head_down, &eng->mtp_hc_head_down_i4h, add_off(static_cast<size_t>(eng->mtp_hc_head_down.rows) * dn_rb), dn_rb, 0});
          hc_jobs.push_back({&eng->mtp_hc_head_up,   &eng->mtp_hc_head_up_i4h,   add_off(static_cast<size_t>(eng->mtp_hc_head_up.rows)   * up_rb), up_rb, 1});
        }
      }
    }
    if (hc_i4h_tot > 0) {
      CUDA_CHECK(cudaMalloc(&eng->d_hip_hc_i4h, hc_i4h_tot));
      eng->d_hip_hc_i4h_bytes = hc_i4h_tot;
      for (const auto& jb : hc_jobs) {
        uint8_t* dst_p = eng->d_hip_hc_i4h + jb.off;
        jb.dst->ptr = dst_p;
        jb.dst->qtype = GGML_I4_H;
        jb.dst->rows = jb.src->rows;
        jb.dst->cols = jb.src->cols;
        jb.dst->row_bytes = jb.rb;
        if (jb.kind == 1) {
          k_rdna35_convert_q8p_to_i4h_h64_1sc<<<(jb.src->rows + 7) >> 3, 256, 0, eng->stream>>>(
              jb.src->ptr, jb.src->row_bytes, dst_p, jb.rb, jb.src->rows, jb.src->cols);
        } else if (jb.kind == 2) {
          k_rdna35_convert_bf16_to_i4h_256_1sc<<<static_cast<uint32_t>(jb.src->rows), 256, 0, eng->stream>>>(
              reinterpret_cast<const uint16_t*>(jb.src->ptr), dst_p, jb.rb, jb.src->rows, jb.src->cols);
        } else {
          k_rdna35_convert_q8p_to_i4h_256_1sc<<<static_cast<uint32_t>(jb.src->rows), 256, 0, eng->stream>>>(
              jb.src->ptr, jb.src->row_bytes, dst_p, jb.rb, jb.src->rows, jb.src->cols);
        }
      }
      CUDA_CHECK(cudaStreamSynchronize(eng->stream));
      fprintf(stderr, "[STRATA-HIP-HC-I4H] Built %zu HC I4_H prefill+head+mtp sidecars (%.1f MiB)\n",
              hc_jobs.size(), static_cast<double>(hc_i4h_tot) / (1024.0 * 1024.0));
    }
    // Wave 7F + Wave 9 W9-D2 + Wave 11: H256 Hadamard INT8 (I8_H) sidecar for BF16 MoE router (+ MTP layer!)
    const bool want_rt_i4h_build = (getenv("STRATA_HIP_ROUTER_I4H") && atoi(getenv("STRATA_HIP_ROUTER_I4H")) != 0);
    const char* rt_q8_ev = getenv("STRATA_HIP_ROUTER_Q8");
    const bool want_rt_q8_build = !(rt_q8_ev && rt_q8_ev[0] == '0') && !want_rt_i4h_build;
    size_t rt_q8_tot = 0;
    auto acc_rt_q8 = [&](const ResolvedLayer& L) {
      if (L.ffn_gate_inp.qtype == GGML_BF16 && L.ffn_gate_inp.ptr != nullptr &&
          L.ffn_gate_inp.row_bytes == L.ffn_gate_inp.cols * 2 && (L.ffn_gate_inp.cols & 63) == 0) {
        rt_q8_tot += align256(static_cast<size_t>(L.ffn_gate_inp.rows) * L.ffn_gate_inp.cols);
        rt_q8_tot += align256(static_cast<size_t>(L.ffn_gate_inp.rows) * 2u);
      }
    };
    if (want_rt_q8_build) {
      for (int il = 0; il < cfg.n_layers; ++il) acc_rt_q8(eng->layers[static_cast<size_t>(il)]);
      if (eng->has_mtp) acc_rt_q8(eng->mtp_layer);
    }
    if (rt_q8_tot > 0) {
      CUDA_CHECK(cudaMalloc(&eng->d_hip_router_q8, rt_q8_tot));
      eng->d_hip_router_q8_bytes = rt_q8_tot;
      size_t roff = 0, rt_cnt = 0;
      auto build_rt_q8 = [&](ResolvedLayer& L) {
        if (L.ffn_gate_inp.qtype == GGML_BF16 && L.ffn_gate_inp.ptr != nullptr &&
            L.ffn_gate_inp.row_bytes == L.ffn_gate_inp.cols * 2 && (L.ffn_gate_inp.cols & 63) == 0) {
          int8_t* qp = reinterpret_cast<int8_t*>(eng->d_hip_router_q8 + roff);
          roff += align256(static_cast<size_t>(L.ffn_gate_inp.rows) * L.ffn_gate_inp.cols);
          _Float16* sp = reinterpret_cast<_Float16*>(eng->d_hip_router_q8 + roff);
          roff += align256(static_cast<size_t>(L.ffn_gate_inp.rows) * 2u);
          if ((L.ffn_gate_inp.cols & 255) == 0 && (L.ffn_gate_inp.cols >> 8) <= 16) {
            k_rdna35_quant_rows_bf16_to_i8h_256<<<static_cast<uint32_t>(L.ffn_gate_inp.rows), 256, 0, eng->stream>>>(
                L.ffn_gate_inp.ptr, qp, sp, L.ffn_gate_inp.rows, L.ffn_gate_inp.cols);
            L.ffn_gate_inp_q8_h256 = true;
          } else {
            k_rdna35_quant_rows_to_i8<true><<<static_cast<uint32_t>(L.ffn_gate_inp.rows), 256, 0, eng->stream>>>(
                L.ffn_gate_inp.ptr, qp, sp, L.ffn_gate_inp.rows, L.ffn_gate_inp.cols);
            L.ffn_gate_inp_q8_h256 = false;
          }
          L.ffn_gate_inp_q8 = qp;
          L.ffn_gate_inp_q8s = reinterpret_cast<const uint16_t*>(sp);
          rt_cnt += 1;
        }
      };
      for (int il = 0; il < cfg.n_layers; ++il) build_rt_q8(eng->layers[static_cast<size_t>(il)]);
      if (eng->has_mtp) build_rt_q8(eng->mtp_layer);
      CUDA_CHECK(cudaStreamSynchronize(eng->stream));
      fprintf(stderr, "[STRATA-HIP-RT-I8H] Built %zu H256 INT8 MoE router sidecars (%.1f MiB, 128x128 iu8 WMMA!)\n",
              rt_cnt, static_cast<double>(rt_q8_tot) / (1024.0 * 1024.0));
    }
    if (want_rt_i4h_build) {
      size_t rt_i4_tot = 0;
      for (int il = 0; il < cfg.n_layers; ++il) {
        auto& L = eng->layers[static_cast<size_t>(il)];
        if (L.ffn_gate_inp.qtype == GGML_BF16 && L.ffn_gate_inp.ptr != nullptr &&
            L.ffn_gate_inp.row_bytes == L.ffn_gate_inp.cols * 2 && (L.ffn_gate_inp.cols & 255) == 0) {
          rt_i4_tot += align256(static_cast<size_t>(L.ffn_gate_inp.rows) * i4h_row_bytes(L.ffn_gate_inp.cols));
        }
      }
      if (rt_i4_tot > 0) {
        CUDA_CHECK(cudaMalloc(&eng->d_hip_router_i4h, rt_i4_tot));
        eng->d_hip_router_i4h_bytes = rt_i4_tot;
        size_t roff = 0, rt_cnt = 0;
        for (int il = 0; il < cfg.n_layers; ++il) {
          auto& L = eng->layers[static_cast<size_t>(il)];
          if (L.ffn_gate_inp.qtype == GGML_BF16 && L.ffn_gate_inp.ptr != nullptr &&
              L.ffn_gate_inp.row_bytes == L.ffn_gate_inp.cols * 2 && (L.ffn_gate_inp.cols & 255) == 0) {
            const int32_t rb = i4h_row_bytes(L.ffn_gate_inp.cols);
            uint8_t* dp = eng->d_hip_router_i4h + roff;
            roff += align256(static_cast<size_t>(L.ffn_gate_inp.rows) * rb);
            k_rdna35_convert_bf16_to_i4h_256_1sc<<<static_cast<uint32_t>(L.ffn_gate_inp.rows), 256, 0, eng->stream>>>(
                reinterpret_cast<const uint16_t*>(L.ffn_gate_inp.ptr), dp, rb, L.ffn_gate_inp.rows, L.ffn_gate_inp.cols);
            L.ffn_gate_inp_i4h = RawMatrixDesc{GGML_I4_H, L.ffn_gate_inp.rows, L.ffn_gate_inp.cols, rb, dp, 0.0f};
            rt_cnt += 1;
          }
        }
        CUDA_CHECK(cudaStreamSynchronize(eng->stream));
        fprintf(stderr, "[STRATA-HIP-RT-I4H] Built %zu opt-in I4_H MoE router sidecars (%.1f MiB, 13.3 ms/48L!)\n",
                rt_cnt, static_cast<double>(rt_i4_tot) / (1024.0 * 1024.0));
      }
    }
    // Wave V15/V16: On-load Dense Trunk (I4_H_PB256/128 LS-MSE IU4 ~80 TOPS or Q8_256/128 IU8 ~45 TOPS) + Q8_256/ROW320 HC Prefill Sidecar!
    const bool hip_no_dense_q8 = (getenv("STRATA_HIP_NO_DENSE_Q8") && atoi(getenv("STRATA_HIP_NO_DENSE_Q8")) != 0);
    const bool hip_no_hc_q8 = (getenv("STRATA_HIP_NO_HC_Q8") && atoi(getenv("STRATA_HIP_NO_HC_Q8")) != 0);
    const int32_t v16_dense_pb_req = []() {
      const char* ev = getenv("STRATA_HIP_V16_DENSE_PB");
      return (ev && ev[0]) ? atoi(ev) : 256;  // 0=Q8_256/128 (IU8), 128=I4_H_PB128 (IU4), 256=I4_H_PB256 (IU4)
    }();
    const bool v16_keep_q8_out = (getenv("STRATA_HIP_V16_KEEP_Q8_OUT") && atoi(getenv("STRATA_HIP_V16_KEEP_Q8_OUT")) != 0);
    const int32_t v16_q8_out_mask = [&]() {
      const char* ev = getenv("STRATA_HIP_V16_Q8_OUT_MASK");
      if (ev && ev[0]) return atoi(ev);
      return v16_keep_q8_out ? 3 : 2;  // default 2 = attn_o in exact Q8_256, ssm_out in per-head I4_H_PB128 (1 GDN value head/block!)
    }();
    const bool v16_ssm_out_pb128 = []() {
      const char* ev = getenv("STRATA_HIP_V16_SSM_OUT_PB128");
      return !(ev && ev[0] == '0');
    }();
    const bool v16_shexp_q8 = (getenv("STRATA_HIP_V16_SHEXP_Q8") && atoi(getenv("STRATA_HIP_V16_SHEXP_Q8")) != 0);
    if (!hip_no_dense_q8) {
      struct Q8Job { RawMatrixDesc* m; size_t off; int32_t rb; int32_t kind; }; // 0=NVFP4->Q8, 1=Q8P->Q8_256, 2=Q8P->Q8_ROW320, 3=NVFP4->PB256, 4=NVFP4->PB128
      std::vector<Q8Job> q8_jobs;
      size_t q8_tot = 0;
      auto reg_q8 = [&](RawMatrixDesc& m, bool force_q8 = false, int32_t force_pb = 0) {
        if (m.qtype == GGML_NVFP4 && m.ptr != nullptr && m.rows >= 64 && (m.rows & 7) == 0 && (m.cols & 127) == 0) {
          const int32_t pb_blk = !force_q8
              ? (force_pb > 0 ? force_pb
                 : ((v16_dense_pb_req == 256 && (m.cols & 255) == 0) ? 256
                    : ((v16_dense_pb_req == 256 || v16_dense_pb_req == 128) ? 128 : 0)))
              : 0;
          if (pb_blk > 0) {
            const int32_t rb = i4h_pb_row_bytes(m.cols, pb_blk);
            q8_jobs.push_back({&m, q8_tot, rb, (pb_blk == 256) ? 3 : 4});
            q8_tot += align256(static_cast<size_t>(m.rows) * static_cast<size_t>(rb));
          } else {
            const int32_t rb = q8blk_row_bytes(m.cols);
            q8_jobs.push_back({&m, q8_tot, rb, 0});
            q8_tot += align256(static_cast<size_t>(m.rows) * static_cast<size_t>(rb));
          }
        }
      };
      auto reg_hc_q8 = [&](RawMatrixDesc& dn, RawMatrixDesc& up) {
        if (!hip_no_hc_q8 && cfg.hc_count == 4 && (cfg.hc_lowrank == 320 || cfg.hc_lowrank == 256) &&
            (cfg.hidden & 127) == 0 &&
            dn.qtype == GGML_Q8_P && dn.ptr != nullptr && dn.rows == cfg.hc_lowrank && (dn.cols & 255) == 0 &&
            up.qtype == GGML_Q8_P && up.ptr != nullptr && up.cols == cfg.hc_lowrank && up.rows == 4 * cfg.hidden) {
          const int32_t rb_dn = q8blk_row_bytes(dn.cols);
          const int32_t rb_up = (cfg.hc_lowrank + 2 + 15) & ~15;
          q8_jobs.push_back({&dn, q8_tot, rb_dn, 1});
          q8_tot += align256(static_cast<size_t>(dn.rows) * static_cast<size_t>(rb_dn));
          q8_jobs.push_back({&up, q8_tot, rb_up, 2});
          q8_tot += align256(static_cast<size_t>(up.rows) * static_cast<size_t>(rb_up));
        }
      };
      for (int il = 0; il < cfg.n_layers; ++il) {
        auto& L = eng->layers[static_cast<size_t>(il)];
        reg_q8(L.ssm_qkv, false); reg_q8(L.ssm_gate, false);
        reg_q8(L.ssm_out, (v16_q8_out_mask & 1) != 0, (v16_ssm_out_pb128 && v16_dense_pb_req > 0) ? 128 : 0);
        reg_q8(L.attn_q, false); reg_q8(L.attn_k, false); reg_q8(L.attn_v, false);
        reg_q8(L.attn_o, (v16_q8_out_mask & 2) != 0);
        reg_q8(L.ffn_gate_shexp, v16_shexp_q8); reg_q8(L.ffn_up_shexp, v16_shexp_q8); reg_q8(L.ffn_down_shexp, v16_shexp_q8);
        reg_q8(L.ple_key, false); reg_q8(L.ple_value, false);
        reg_hc_q8(L.hc_attn_down, L.hc_attn_up);
        reg_hc_q8(L.hc_ffn_down,  L.hc_ffn_up);
      }
      reg_hc_q8(eng->hc_head_down, eng->hc_head_up);
      if (q8_tot > 0 && cudaMalloc(&eng->d_hip_q8_prefill, q8_tot) == cudaSuccess) {
        eng->d_hip_q8_prefill_bytes = q8_tot;
        size_t n_pb = 0, n_q8 = 0;
        for (const auto& jb : q8_jobs) {
          uint8_t* dp = eng->d_hip_q8_prefill + jb.off;
          if (jb.kind == 3 || jb.kind == 4) {
            const int blk = (jb.kind == 3) ? 256 : 128;
            const uint32_t gq = static_cast<uint32_t>((static_cast<int64_t>(jb.m->rows) * (jb.m->cols / blk) + 7) >> 3);
            if (blk == 256) k_rdna35_convert_nvfp4_to_i4h_pb<256><<<gq, 256, 0, eng->stream>>>(jb.m->ptr, jb.m->row_bytes, dp, jb.rb, jb.m->rows, jb.m->cols);
            else            k_rdna35_convert_nvfp4_to_i4h_pb<128><<<gq, 256, 0, eng->stream>>>(jb.m->ptr, jb.m->row_bytes, dp, jb.rb, jb.m->rows, jb.m->cols);
            jb.m->q8_prefill_i4h_blk = blk;
            ++n_pb;
          } else if (jb.kind == 0) {
            const int blk = ((jb.m->cols & 255) == 0) ? 256 : 128;
            const uint32_t gq = static_cast<uint32_t>((static_cast<int64_t>(jb.m->rows) * (jb.m->cols / blk) + 7) >> 3);
            k_rdna35_convert_nvfp4_to_q8_blk<<<gq, 256, 0, eng->stream>>>(
                jb.m->ptr, jb.m->row_bytes, dp, jb.rb, jb.m->rows, jb.m->cols);
            jb.m->q8_prefill_i4h_blk = 0;
            ++n_q8;
          } else if (jb.kind == 1) {
            const uint32_t gq = static_cast<uint32_t>((static_cast<int64_t>(jb.m->rows) * (jb.m->cols >> 8) + 7) >> 3);
            k_rdna35_convert_q8p_to_q8_256<<<gq, 256, 0, eng->stream>>>(
                jb.m->ptr, jb.m->row_bytes, dp, jb.rb, jb.m->rows, jb.m->cols);
            jb.m->q8_prefill_i4h_blk = 0;
            ++n_q8;
          } else {
            const uint32_t gq = static_cast<uint32_t>((jb.m->rows + 7) >> 3);
            if (jb.m->cols == 256) {
              k_rdna35_convert_q8p_to_q8_row320<256><<<gq, 256, 0, eng->stream>>>(
                  jb.m->ptr, jb.m->row_bytes, dp, jb.rb, jb.m->rows);
            } else {
              k_rdna35_convert_q8p_to_q8_row320<320><<<gq, 256, 0, eng->stream>>>(
                  jb.m->ptr, jb.m->row_bytes, dp, jb.rb, jb.m->rows);
            }
            jb.m->q8_prefill_i4h_blk = 0;
            ++n_q8;
          }
          jb.m->q8_prefill_ptr = dp;
          jb.m->q8_prefill_rb  = jb.rb;
        }
        CUDA_CHECK(cudaStreamSynchronize(eng->stream));
        fprintf(stderr, "[STRATA-V16-PREFILL] Built %zu sidecars (%zu I4_H_PB LS-MSE + %zu exact Q8_256/128/320, %.1f MiB, q8_out_mask=%d, ssm_pb128=%d)\n",
                q8_jobs.size(), n_pb, n_q8, static_cast<double>(q8_tot) / (1024.0 * 1024.0),
                v16_q8_out_mask, v16_ssm_out_pb128 ? 1 : 0);
      }
    }
    // Wave V15: On-load GPU Official-Weight W2 98K Draft Shortlist for NVFP4 lm_head (68 MiB, ~67 ms, lossless under --accept exact!)
    const bool no_w2_auto = (getenv("STRATA_NO_W2_DRAFT") && atoi(getenv("STRATA_NO_W2_DRAFT")) != 0);
    if (!no_w2_auto && eng->has_mtp && eng->lm_head_w2_draft.ptr == nullptr &&
        eng->lm_head.qtype == GGML_NVFP4 && eng->lm_head.ptr != nullptr &&
        eng->lm_head.rows >= 98304 && (eng->lm_head.cols & 127) == 0) {
      constexpr int32_t kVShort = 98304;
      const int32_t K_lm = eng->lm_head.cols;
      const int32_t rb_w2 = w3_row_bytes(K_lm, 2);
      const size_t w2_bytes = static_cast<size_t>(kVShort) * static_cast<size_t>(rb_w2);
      if (cudaMalloc(&eng->d_lm_head_w2_draft, w2_bytes) == cudaSuccess) {
        k_rdna35_nvfp4_to_w2<<<kVShort >> 5, 256, 0, eng->stream>>>(
            eng->lm_head.ptr, eng->lm_head.row_bytes, eng->d_lm_head_w2_draft, kVShort, K_lm);
        CUDA_CHECK(cudaStreamSynchronize(eng->stream));
        eng->lm_head_w2_draft = RawMatrixDesc{GGML_W2, kVShort, K_lm, rb_w2, eng->d_lm_head_w2_draft, 0.0f};
        eng->rebuild_w2_shortlist_bitmap(nullptr, kVShort);  // [W6-A]
        fprintf(stderr, "[STRATA-V15-W2-DRAFT] GPU-packed official NVFP4 lm_head[0..%d) -> W2 draft shortlist (%.1f MiB, top-16 exact NVFP4 rescore!)\n",
                kVShort, static_cast<double>(w2_bytes) / (1024.0 * 1024.0));
      }
    }
  }
#endif
  if (d_hc_bf16_tmp) {
    CUDA_CHECK(cudaFree(d_hc_bf16_tmp));
    d_hc_bf16_tmp = nullptr;
    if (hc_nvfp4_mats > 0) {
      fprintf(stderr, "[STRATA-BF16-NVFP4] Quantized %zu BF16 matrices (HC/MTP) -> NVFP4 on-load (%.1f MiB -> %.1f MiB, saved %.1f MiB)\n",
              hc_nvfp4_mats,
              static_cast<double>(hc_nvfp4_src_b) / (1024.0 * 1024.0),
              static_cast<double>(hc_nvfp4_dst_b) / (1024.0 * 1024.0),
              static_cast<double>(hc_nvfp4_src_b - hc_nvfp4_dst_b) / (1024.0 * 1024.0));
    }
    if (fp8_mma_mats > 0) {
      fprintf(stderr, "[STRATA-V14-FP8] Converted %zu BF16 matrices (HC + Routers) -> Blackwell FP8_MMA on-load (%.1f MiB -> %.1f MiB, saved %.1f MiB)\n",
              fp8_mma_mats,
              static_cast<double>(fp8_mma_src_b) / (1024.0 * 1024.0),
              static_cast<double>(fp8_mma_dst_b) / (1024.0 * 1024.0),
              static_cast<double>(fp8_mma_src_b - fp8_mma_dst_b) / (1024.0 * 1024.0));
    }
    if (dense_i4h_mats > 0) {
      fprintf(stderr, "[STRATA-HIP-I4H] Converted %zu dense NVFP4 matrices -> QuaRot I4_H on-load (%.1f MiB -> %.1f MiB, saved %.1f MiB)\n",
              dense_i4h_mats,
              static_cast<double>(dense_i4h_src_b) / (1024.0 * 1024.0),
              static_cast<double>(dense_i4h_dst_b) / (1024.0 * 1024.0),
              static_cast<double>(dense_i4h_src_b - dense_i4h_dst_b) / (1024.0 * 1024.0));
    }
  }

#if STRATA_ENABLE_DENSE_INT8_ENABLED
  // [W6-C] Opt-In BF16-Matched INT8 Dense + INT8 lm_head Sidecar (STRATA_DENSE_INT8=<path>, default OFF -> 0 B VRAM)
  // Invoked BEFORE chk_nv / all_mixed_nvfp4 / LM-P6 / DENSE-P6 / BF16-P5 so Q8_0 matrices cleanly skip P6 repacking!
  if (const char* si8_ev = getenv("STRATA_DENSE_INT8"); si8_ev && si8_ev[0]) {
    eng->dense_int8.load_into_engine(eng, si8_ev);
  }
#endif

  // Allocate state + multi-token scratch + Q8_1 + optional NVFP4 + FP16 Tensor Core scratch in ONE contiguous GPU buffer
  {
    auto chk_nv = [&](const RawMatrixDesc& m, bool is_trunk = false) {
      if (m.qtype == GGML_NVFP4) {
        eng->has_nvfp4 = true;
        eng->has_actual_nvfp4 = true;
        if (is_trunk) eng->has_trunk_nvfp4 = true;
      } else if (is_w3_qtype(m.qtype)) {
        eng->has_nvfp4 = true;
        eng->has_w3 = true;
      } else if (m.qtype == GGML_I4_H || m.qtype == GGML_Q3_H || m.qtype == GGML_Q2_H) {
        eng->has_nvfp4 = true;
      }
    };
    chk_nv(eng->lm_head, true);
    bool all_trunk_mix_nv = true;  // [W7-A] Track 40-layer trunk independently of lm_head so head_int8.si8 preserves full Blackwell FP4xFP4 prefill!
    const bool lm_head_no_dp4a = (eng->lm_head.qtype == GGML_NVFP4 || eng->lm_head.qtype == GGML_I4_H ||
                                  is_w3_qtype(eng->lm_head.qtype) || !qtype_supports_dp4a(eng->lm_head.qtype));
    for (int il = 0; il < cfg.n_layers; ++il) {
      const auto& L = eng->layers[il];
      chk_nv(L.ssm_qkv, true); chk_nv(L.ssm_gate, true); chk_nv(L.ssm_beta, true); chk_nv(L.ssm_alpha, true); chk_nv(L.ssm_out, true);
      chk_nv(L.attn_q, true); chk_nv(L.attn_k, true); chk_nv(L.attn_v, true); chk_nv(L.attn_o, true);
      chk_nv(L.ple_key, false); chk_nv(L.ple_value, false);
      chk_nv(L.ffn_gate_exps, true); chk_nv(L.ffn_up_exps, true); chk_nv(L.ffn_down_exps, true);
      chk_nv(L.ffn_gate_shexp, true); chk_nv(L.ffn_up_shexp, true); chk_nv(L.ffn_down_shexp, true);
      auto chk_no_dp4a = [&](const RawMatrixDesc& m) { if (m.ptr && qtype_supports_dp4a(m.qtype)) all_trunk_mix_nv = false; };
      if (!L.is_full) { chk_no_dp4a(L.ssm_qkv); chk_no_dp4a(L.ssm_gate); chk_no_dp4a(L.ssm_beta); chk_no_dp4a(L.ssm_alpha); }
      else            { chk_no_dp4a(L.attn_q); chk_no_dp4a(L.attn_k); chk_no_dp4a(L.attn_v); }
      chk_no_dp4a(L.ffn_gate_inp); chk_no_dp4a(L.ffn_gate_exps); chk_no_dp4a(L.ffn_up_exps);
      chk_no_dp4a(L.ffn_gate_shexp); chk_no_dp4a(L.ffn_up_shexp);
    }
    if (eng->has_mtp) {
      const auto& ML = eng->mtp_layer;
      chk_nv(eng->mtp_fc_emb); chk_nv(eng->mtp_fc_hid);
      chk_nv(ML.attn_q); chk_nv(ML.attn_k); chk_nv(ML.attn_v); chk_nv(ML.attn_o);
      chk_nv(ML.ffn_gate_exps); chk_nv(ML.ffn_up_exps); chk_nv(ML.ffn_down_exps);
      chk_nv(ML.ffn_gate_shexp); chk_nv(ML.ffn_up_shexp); chk_nv(ML.ffn_down_shexp);
      auto chk_no_dp4a = [&](const RawMatrixDesc& m) { if (m.ptr && qtype_supports_dp4a(m.qtype)) all_trunk_mix_nv = false; };
      chk_no_dp4a(ML.attn_q); chk_no_dp4a(ML.attn_k); chk_no_dp4a(ML.attn_v);
      chk_no_dp4a(ML.ffn_gate_inp); chk_no_dp4a(ML.ffn_gate_exps); chk_no_dp4a(ML.ffn_up_exps);
      chk_no_dp4a(ML.ffn_gate_shexp); chk_no_dp4a(ML.ffn_up_shexp);
    }
#if defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0)
    {
      int cur_dev = 0;
      cudaDeviceProp prop{};
      if (cudaGetDevice(&cur_dev) == cudaSuccess &&
          cudaGetDeviceProperties(&prop, cur_dev) == cudaSuccess &&
          prop.major >= 12) {
        eng->has_blackwell_fp4_tc = eng->has_nvfp4;
      } else {
        eng->has_blackwell_fp4_tc = false;
      }
    }
#else
    eng->has_blackwell_fp4_tc = false;
#endif
#ifndef STRATA_HIP_AMD
    // Wave 3A: 100% Bit-Exact In-Place Planar-P6 (4.375 bpw) for lm_head + Zero-Split-s2 Dense Trunk Summary
    {
      int32_t n_dense_nv = 0, n_dense_us2 = 0;
      auto cnt_us2 = [&](const RawMatrixDesc& m) {
        if (m.qtype == GGML_NVFP4 && m.ptr != nullptr) {
          ++n_dense_nv;
          if (m.uniform_s2 > 0.0f) ++n_dense_us2;
        }
      };
      cnt_us2(eng->lm_head);
      for (int il = 0; il < cfg.n_layers; ++il) {
        const auto& L = eng->layers[il];
        cnt_us2(L.ssm_qkv); cnt_us2(L.ssm_gate); cnt_us2(L.ssm_alpha); cnt_us2(L.ssm_beta); cnt_us2(L.ssm_out);
        cnt_us2(L.attn_q); cnt_us2(L.attn_k); cnt_us2(L.attn_v); cnt_us2(L.attn_o);
        cnt_us2(L.ffn_gate_shexp); cnt_us2(L.ffn_up_shexp); cnt_us2(L.ffn_down_shexp);
      }
      // [P0-8(a)] Yield Planar-P6 repacking when opt-in STRATA_RESSERVE_MEXT=1 is set so ResServe
      // runs live on default Qwen CUDA raw GGML_NVFP4 dense + lm_head weights (0-bit diff when OFF).
      const bool resserve_mext_on = strata_env_bool("STRATA_RESSERVE_MEXT", false);
      const bool no_lm_p6 =
          (getenv("STRATA_NO_LM_P6") && atoi(getenv("STRATA_NO_LM_P6")) != 0) || resserve_mext_on;
      const bool no_dense_p6 =
          (getenv("STRATA_NO_DENSE_P6") && atoi(getenv("STRATA_NO_DENSE_P6")) != 0) ||
          (getenv("STRATA_NO_NVFP4_P6") && atoi(getenv("STRATA_NO_NVFP4_P6")) != 0) ||
          resserve_mext_on;
      if (resserve_mext_on) {
        fprintf(stderr, "[STRATA-RESSERVE] STRATA_RESSERVE_MEXT=1 active -> yielding dense & lm_head Planar-P6 packing\n");
      }
      if (!no_lm_p6 && cfg.use_cuda &&
          eng->lm_head.qtype == GGML_NVFP4 && eng->lm_head.ptr != nullptr &&
          eng->lm_head.uniform_s2 > 0.0f &&
          eng->lm_head.cols > 768 && eng->lm_head.cols <= 2560 &&
          (eng->lm_head.cols & 255) == 0 && (eng->lm_head.rows & 7) == 0 &&
          eng->lm_head.rows >= 512 && eng->lm_head.row_bytes <= 1456 &&
          (reinterpret_cast<uintptr_t>(eng->lm_head.ptr) & 15) == 0) {
        float*   d_chk_s2   = nullptr;
        uint8_t* d_chk_bo   = nullptr;
        int32_t* d_chk_fail = nullptr;
        if (cudaMalloc(&d_chk_s2, sizeof(float)) == cudaSuccess &&
            cudaMalloc(&d_chk_bo, sizeof(uint8_t)) == cudaSuccess &&
            cudaMalloc(&d_chk_fail, sizeof(int32_t)) == cudaSuccess) {
          CUDA_CHECK(cudaMemsetAsync(d_chk_fail, 0, sizeof(int32_t), eng->stream));
          k_check_nvfp4_slab_p6<<<1, 256, 0, eng->stream>>>(
              eng->lm_head.ptr, 1, eng->lm_head.rows, eng->lm_head.cols, eng->lm_head.row_bytes,
              d_chk_s2, d_chk_bo, d_chk_fail);
          int32_t h_fail = 1;
          uint8_t h_bo = 0;
          float h_s2 = 0.0f;
          CUDA_CHECK(cudaMemcpyAsync(&h_fail, d_chk_fail, sizeof(int32_t), cudaMemcpyDeviceToHost, eng->stream));
          CUDA_CHECK(cudaMemcpyAsync(&h_bo,   d_chk_bo,   sizeof(uint8_t), cudaMemcpyDeviceToHost, eng->stream));
          CUDA_CHECK(cudaMemcpyAsync(&h_s2,   d_chk_s2,   sizeof(float),   cudaMemcpyDeviceToHost, eng->stream));
          CUDA_CHECK(cudaStreamSynchronize(eng->stream));
          if (h_fail == 0 && h_s2 > 0.0f) {
            const int32_t p6_rb = nvfp4_p6_row_bytes(eng->lm_head.cols);
            const size_t p6_bytes = static_cast<size_t>(eng->lm_head.rows) * static_cast<size_t>(p6_rb);
            const size_t old_bytes = static_cast<size_t>(eng->lm_head.rows) * static_cast<size_t>(eng->lm_head.row_bytes);
            uint8_t* d_tmp_p6 = nullptr;
            if (p6_bytes <= old_bytes && cudaMalloc(&d_tmp_p6, p6_bytes) == cudaSuccess) {
              k_pack_nvfp4_to_planar_p6<<<dim3(static_cast<unsigned>(eng->lm_head.rows), 1u), 128, 0, eng->stream>>>(
                  eng->lm_head.ptr, d_tmp_p6, d_chk_bo,
                  1, eng->lm_head.rows, eng->lm_head.cols, eng->lm_head.row_bytes);
              CUDA_CHECK(cudaMemcpyAsync(const_cast<uint8_t*>(eng->lm_head.ptr), d_tmp_p6, p6_bytes,
                                         cudaMemcpyDeviceToDevice, eng->stream));
              CUDA_CHECK(cudaStreamSynchronize(eng->stream));
              CUDA_CHECK(cudaFree(d_tmp_p6));
              eng->lm_head.uniform_s2        = h_s2;
              eng->lm_head.p6_dense_base_off = h_bo;
              eng->lm_head.p6_dense_active   = 1u;
              fprintf(stderr,
                      "[STRATA-LM-P6] Repacked lm_head in-place -> 100%% bit-exact Planar-P6 (4.375 bpw, base_off=%u, %.2f -> %.2f MiB, saved %.2f MiB/step); dense uniform_s2=%d/%d\n",
                      static_cast<unsigned>(h_bo),
                      static_cast<double>(old_bytes) / (1024.0 * 1024.0),
                      static_cast<double>(p6_bytes) / (1024.0 * 1024.0),
                      static_cast<double>(old_bytes - p6_bytes) / (1024.0 * 1024.0),
                      n_dense_us2, n_dense_nv);
            }
          }
        }
        if (d_chk_s2)   cudaFree(d_chk_s2);
        if (d_chk_bo)   cudaFree(d_chk_bo);
        if (d_chk_fail) cudaFree(d_chk_fail);
      } else if (n_dense_nv > 0) {
        fprintf(stderr, "[STRATA-LM-P6] lm_head Planar-P6 skipped (no_lm_p6=%d hop=%d); dense uniform_s2=%d/%d\n",
                no_lm_p6 ? 1 : 0, 0, n_dense_us2, n_dense_nv);
      }
      // [LANE-B] Strictly-Lossless In-Place Planar-P6 (4.375 bpw) for ALL eligible Dense Trunk & Shared-Expert NVFP4 matrices!
      if (!no_dense_p6 && cfg.use_cuda && eng->cfg.exec_mode == 0) {
        std::vector<RawMatrixDesc*> p6_cands;
        auto add_p6_cand = [&](RawMatrixDesc& m) {
          if (m.qtype == GGML_NVFP4 && m.ptr != nullptr && m.p6_dense_active == 0u &&
              m.uniform_s2 > 0.0f && m.rows > 0 && m.cols > 0 &&
              (m.cols & 255) == 0 && (m.cols >> 8) <= 128 &&
              (m.row_bytes & 15) == 0 && (reinterpret_cast<uintptr_t>(m.ptr) & 15) == 0) {
            p6_cands.push_back(&m);
          }
        };
        for (int il = 0; il < cfg.n_layers; ++il) {
          auto& L = eng->layers[static_cast<size_t>(il)];
          add_p6_cand(L.ssm_qkv); add_p6_cand(L.ssm_gate); add_p6_cand(L.ssm_alpha); add_p6_cand(L.ssm_beta); add_p6_cand(L.ssm_out);
          add_p6_cand(L.attn_q); add_p6_cand(L.attn_k); add_p6_cand(L.attn_v); add_p6_cand(L.attn_o);
          add_p6_cand(L.ffn_gate_shexp); add_p6_cand(L.ffn_up_shexp); add_p6_cand(L.ffn_down_shexp);
        }
        if (eng->has_mtp) {
          auto& ML = eng->mtp_layer;
          add_p6_cand(ML.attn_q); add_p6_cand(ML.attn_k); add_p6_cand(ML.attn_v); add_p6_cand(ML.attn_o);
          add_p6_cand(ML.ffn_gate_shexp); add_p6_cand(ML.ffn_up_shexp); add_p6_cand(ML.ffn_down_shexp);
        }
        size_t max_p6_b = 0;
        for (RawMatrixDesc* mp : p6_cands) {
          const size_t pb = static_cast<size_t>(mp->rows) * static_cast<size_t>(nvfp4_p6_row_bytes(mp->cols));
          if (pb > max_p6_b) max_p6_b = pb;
        }
        if (!p6_cands.empty() && max_p6_b > 0) {
          float*   d_chk_s2   = nullptr;
          uint8_t* d_chk_bo   = nullptr;
          int32_t* d_chk_fail = nullptr;
          uint8_t* d_tmp_p6   = nullptr;
          if (cudaMalloc(&d_chk_s2, sizeof(float)) == cudaSuccess &&
              cudaMalloc(&d_chk_bo, sizeof(uint8_t)) == cudaSuccess &&
              cudaMalloc(&d_chk_fail, sizeof(int32_t)) == cudaSuccess &&
              cudaMalloc(&d_tmp_p6, max_p6_b) == cudaSuccess) {
            int32_t n_packed = 0;
            size_t old_tot_b = 0, new_tot_b = 0;
            for (RawMatrixDesc* mp : p6_cands) {
              const size_t p6_b  = static_cast<size_t>(mp->rows) * static_cast<size_t>(nvfp4_p6_row_bytes(mp->cols));
              const size_t old_b = static_cast<size_t>(mp->rows) * static_cast<size_t>(mp->row_bytes);
              if (p6_b > old_b) continue;
              CUDA_CHECK(cudaMemsetAsync(d_chk_fail, 0, sizeof(int32_t), eng->stream));
              k_check_nvfp4_slab_p6<<<1, 256, 0, eng->stream>>>(
                  mp->ptr, 1, mp->rows, mp->cols, mp->row_bytes,
                  d_chk_s2, d_chk_bo, d_chk_fail);
              int32_t h_fail = 1;
              uint8_t h_bo = 0;
              float h_s2 = 0.0f;
              CUDA_CHECK(cudaMemcpyAsync(&h_fail, d_chk_fail, sizeof(int32_t), cudaMemcpyDeviceToHost, eng->stream));
              CUDA_CHECK(cudaMemcpyAsync(&h_bo,   d_chk_bo,   sizeof(uint8_t), cudaMemcpyDeviceToHost, eng->stream));
              CUDA_CHECK(cudaMemcpyAsync(&h_s2,   d_chk_s2,   sizeof(float),   cudaMemcpyDeviceToHost, eng->stream));
              CUDA_CHECK(cudaStreamSynchronize(eng->stream));
              if (h_fail == 0 && h_s2 > 0.0f) {
                k_pack_nvfp4_to_planar_p6<<<dim3(static_cast<unsigned>(mp->rows), 1u), 128, 0, eng->stream>>>(
                    mp->ptr, d_tmp_p6, d_chk_bo,
                    1, mp->rows, mp->cols, mp->row_bytes);
                CUDA_CHECK(cudaMemcpyAsync(const_cast<uint8_t*>(mp->ptr), d_tmp_p6, p6_b,
                                           cudaMemcpyDeviceToDevice, eng->stream));
                CUDA_CHECK(cudaStreamSynchronize(eng->stream));
                mp->uniform_s2        = h_s2;
                mp->p6_dense_base_off = h_bo;
                mp->p6_dense_active   = 1u;
                ++n_packed;
                old_tot_b += old_b;
                new_tot_b += p6_b;
              }
            }
            fprintf(stderr,
                    "[STRATA-DENSE-P6] Repacked %d/%zu dense+shexp NVFP4 matrices -> 100%% bit-exact Planar-P6 (4.375 bpw, %.2f -> %.2f MiB, saved %.2f MiB/step)\n",
                    n_packed, p6_cands.size(),
                    static_cast<double>(old_tot_b) / (1024.0 * 1024.0),
                    static_cast<double>(new_tot_b) / (1024.0 * 1024.0),
                    static_cast<double>(old_tot_b - new_tot_b) / (1024.0 * 1024.0));
          }
          if (d_tmp_p6)   cudaFree(d_tmp_p6);
          if (d_chk_s2)   cudaFree(d_chk_s2);
          if (d_chk_bo)   cudaFree(d_chk_bo);
          if (d_chk_fail) cudaFree(d_chk_fail);
        }
      }
      // [V17-ROUTER] Raw BF16 router access for v17 2-stage router (40 MiB on Qwen4-35B-A3B).
      // - On >=28 GiB GPUs (e.g. RTX 5090 / GB10): keeps a contiguous L2-resident 40 MiB pool so P5 stays available for fallback.
      // - On <=26 GiB GPUs (e.g. 24 GiB RTX 3090): aliases L.ffn_gate_inp.ptr directly in-place (0.00 MiB extra VRAM!) and
      //   skips [STRATA-BF16-P5] in-place overwrite on L.ffn_gate_inp so DFlash2 + HC-V17-MMA never run out of VRAM.
      if (strata_router_v17_2s_enabled() && cfg.use_cuda && eng->cfg.exec_mode == 0 &&
          eng->d_router_bf16_pool == nullptr) {
        struct RouterPoolCand {
          const uint8_t* src_ptr;
          const uint8_t** dst_slot;
          size_t nbytes;
          size_t off;
        };
        std::vector<RouterPoolCand> rt_cands;
        size_t tot_rt_b = 0;
        auto add_rt_cand = [&](ResolvedLayer& L) {
          if (L.ffn_gate_inp.qtype == GGML_BF16 && L.ffn_gate_inp.ptr != nullptr &&
              L.ffn_gate_inp.p5_bf16_active == 0u &&
              L.ffn_gate_inp.rows == 256 && L.ffn_gate_inp.cols == 2048 &&
              L.ffn_gate_inp.row_bytes == 4096) {
            const size_t nb = static_cast<size_t>(L.ffn_gate_inp.rows) * static_cast<size_t>(L.ffn_gate_inp.row_bytes);
            const size_t aligned_nb = (nb + 255ULL) & ~size_t(255ULL);
            rt_cands.push_back({L.ffn_gate_inp.ptr, &L.ffn_gate_inp_raw_bf16, nb, tot_rt_b});
            tot_rt_b += aligned_nb;
          }
        };
        for (int il = 0; il < cfg.n_layers; ++il) {
          add_rt_cand(eng->layers[static_cast<size_t>(il)]);
        }
        if (eng->has_mtp) {
          add_rt_cand(eng->mtp_layer);
        }
        size_t free_b = 0, total_b = 0;
        if (!rt_cands.empty() && tot_rt_b > 0 &&
            cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
          const bool want_rt_pool =
              (total_b >= (28ULL << 30) && free_b >= tot_rt_b + (2200ULL << 20));
          bool pooled_ok = false;
          if (want_rt_pool &&
              cudaMalloc(&eng->d_router_bf16_pool, tot_rt_b) == cudaSuccess &&
              eng->d_router_bf16_pool != nullptr) {
            int32_t n_rt = 0;
            for (const auto& c : rt_cands) {
              uint8_t* dst = eng->d_router_bf16_pool + c.off;
              CUDA_CHECK(cudaMemcpyAsync(dst, c.src_ptr, c.nbytes, cudaMemcpyDeviceToDevice, eng->stream));
              *c.dst_slot = dst;
              ++n_rt;
            }
            CUDA_CHECK(cudaStreamSynchronize(eng->stream));
            pooled_ok = true;
            fprintf(stderr,
                    "[qwen:router] Kept %d raw BF16 router matrices (%.2f MiB, L2-resident pool)\n",
                    n_rt, static_cast<double>(tot_rt_b) / (1024.0 * 1024.0));
          } else if (want_rt_pool) {
            (void)cudaGetLastError();
            eng->d_router_bf16_pool = nullptr;
          }
          if (!pooled_ok) {
            int32_t n_rt = 0;
            for (const auto& c : rt_cands) {
              *c.dst_slot = c.src_ptr;
              ++n_rt;
            }
            fprintf(stderr,
                    "[qwen:router] Aliased %d raw BF16 router matrices in-place (0.00 MiB extra VRAM, P5 skipped on router)\n",
                    n_rt);
          }
        }
      }
      // [LANE-B] 100% Bit-Exact In-Place Structured Planar-BF16 (P5-BF16, 13 bpw) for BF16 HC & Router matrices!
      // Kill-switch: STRATA_NO_BF16_P5=1
      const bool no_bf16_p5 =
          (getenv("STRATA_NO_BF16_P5") && atoi(getenv("STRATA_NO_BF16_P5")) != 0);
      if (!no_bf16_p5 && cfg.use_cuda && eng->cfg.exec_mode == 0) {
        std::vector<RawMatrixDesc*> p5_cands;
        auto add_p5_cand = [&](RawMatrixDesc& m) {
          if (m.qtype == GGML_BF16 && m.ptr != nullptr && m.p5_bf16_active == 0u &&
              m.rows > 0 && m.cols >= 64 && (m.cols & 63) == 0 &&
              m.row_bytes == m.cols * 2 && (reinterpret_cast<uintptr_t>(m.ptr) & 15) == 0 &&
              static_cast<size_t>(m.rows) * static_cast<size_t>(m.cols) <= kMaxFp16WeightElems) {
            p5_cands.push_back(&m);
          }
        };
        for (int il = 0; il < cfg.n_layers; ++il) {
          auto& L = eng->layers[static_cast<size_t>(il)];
          add_p5_cand(L.hc_attn_down); add_p5_cand(L.hc_attn_up);
          add_p5_cand(L.hc_ffn_down);  add_p5_cand(L.hc_ffn_up);
          const bool rt_aliased_raw =
              (L.ffn_gate_inp_raw_bf16 != nullptr && L.ffn_gate_inp_raw_bf16 == L.ffn_gate_inp.ptr);
          if (!rt_aliased_raw &&
              !(strata_router_raw_bf16_enabled() &&
                L.ffn_gate_inp.rows == 256 && L.ffn_gate_inp.cols == 2048)) {
            add_p5_cand(L.ffn_gate_inp);
          }
        }
        add_p5_cand(eng->hc_head_down);
        add_p5_cand(eng->hc_head_up);
        if (eng->has_mtp) {
          auto& ML = eng->mtp_layer;
          add_p5_cand(ML.hc_attn_down); add_p5_cand(ML.hc_attn_up);
          add_p5_cand(ML.hc_ffn_down);  add_p5_cand(ML.hc_ffn_up);
          const bool rt_aliased_raw =
              (ML.ffn_gate_inp_raw_bf16 != nullptr && ML.ffn_gate_inp_raw_bf16 == ML.ffn_gate_inp.ptr);
          if (!rt_aliased_raw &&
              !(strata_router_raw_bf16_enabled() &&
                ML.ffn_gate_inp.rows == 256 && ML.ffn_gate_inp.cols == 2048)) {
            add_p5_cand(ML.ffn_gate_inp);
          }
          add_p5_cand(eng->mtp_hc_head_down);
          add_p5_cand(eng->mtp_hc_head_up);
        }
        int32_t max_p5_rows = 0;
        size_t  max_p5_b    = 0;
        for (RawMatrixDesc* mp : p5_cands) {
          if (mp->rows > max_p5_rows) max_p5_rows = mp->rows;
          const size_t pb = bf16_p5_total_bytes(mp->rows, mp->cols, true);
          if (pb > max_p5_b) max_p5_b = pb;
        }
        if (!p5_cands.empty() && max_p5_rows > 0 && max_p5_b > 0) {
          uint8_t* d_rmin  = nullptr;
          uint8_t* d_rmax  = nullptr;
          uint8_t* d_rbe   = nullptr;
          int32_t* d_rfail = nullptr;
          int32_t* d_mode  = nullptr;
          uint8_t* d_gbe   = nullptr;
          uint8_t* d_tmp5  = nullptr;
          if (cudaMalloc(&d_rmin,  static_cast<size_t>(max_p5_rows)) == cudaSuccess &&
              cudaMalloc(&d_rmax,  static_cast<size_t>(max_p5_rows)) == cudaSuccess &&
              cudaMalloc(&d_rbe,   static_cast<size_t>(max_p5_rows)) == cudaSuccess &&
              cudaMalloc(&d_rfail, sizeof(int32_t)) == cudaSuccess &&
              cudaMalloc(&d_mode,  sizeof(int32_t)) == cudaSuccess &&
              cudaMalloc(&d_gbe,   sizeof(uint8_t)) == cudaSuccess &&
              cudaMalloc(&d_tmp5,  max_p5_b) == cudaSuccess) {
            int32_t n_p5_glob = 0, n_p5_row = 0;
            size_t old_tot_b = 0, new_tot_b = 0;
            for (RawMatrixDesc* mp : p5_cands) {
              const size_t old_b = static_cast<size_t>(mp->rows) * static_cast<size_t>(mp->row_bytes);
              CUDA_CHECK(cudaMemsetAsync(d_rfail, 0, sizeof(int32_t), eng->stream));
              k_check_bf16_p5_rows<<<static_cast<uint32_t>(mp->rows), 128, 0, eng->stream>>>(
                  mp->ptr, mp->rows, mp->cols, mp->row_bytes, d_rmin, d_rmax, d_rbe, d_rfail);
              k_check_bf16_p5_finalize<<<1, 256, 0, eng->stream>>>(
                  d_rmin, d_rmax, d_rfail, mp->rows, d_mode, d_gbe);
              int32_t h_mode = 0;
              uint8_t h_gbe  = 0u;
              CUDA_CHECK(cudaMemcpyAsync(&h_mode, d_mode, sizeof(int32_t), cudaMemcpyDeviceToHost, eng->stream));
              CUDA_CHECK(cudaMemcpyAsync(&h_gbe,  d_gbe,  sizeof(uint8_t), cudaMemcpyDeviceToHost, eng->stream));
              CUDA_CHECK(cudaStreamSynchronize(eng->stream));
              if (h_mode == 1 || h_mode == 2) {
                const bool per_row = (h_mode == 2);
                const size_t new_b = bf16_p5_total_bytes(mp->rows, mp->cols, per_row);
                if (new_b <= old_b) {
                  k_pack_bf16_to_planar_p5<<<static_cast<uint32_t>(mp->rows), 128, 0, eng->stream>>>(
                      mp->ptr, d_tmp5, mp->rows, mp->cols, mp->row_bytes,
                      per_row ? 1u : 0u, h_gbe, d_rbe);
                  CUDA_CHECK(cudaMemcpyAsync(const_cast<uint8_t*>(mp->ptr), d_tmp5, new_b,
                                             cudaMemcpyDeviceToDevice, eng->stream));
                  CUDA_CHECK(cudaStreamSynchronize(eng->stream));
                  mp->p5_bf16_active   = 1u;
                  mp->p5_bf16_per_row  = per_row ? 1u : 0u;
                  mp->p5_bf16_base_exp = h_gbe;
                  if (per_row) ++n_p5_row; else ++n_p5_glob;
                  old_tot_b += old_b;
                  new_tot_b += new_b;
                }
              }
            }
            fprintf(stderr,
                    "[STRATA-BF16-P5] Repacked %d/%zu BF16 HC+router matrices (%d global, %d per-row) -> 100%% bit-exact Planar-P5 (13 bpw, %.2f -> %.2f MiB, saved %.2f MiB/step)\n",
                    n_p5_glob + n_p5_row, p5_cands.size(), n_p5_glob, n_p5_row,
                    static_cast<double>(old_tot_b) / (1024.0 * 1024.0),
                    static_cast<double>(new_tot_b) / (1024.0 * 1024.0),
                    static_cast<double>(old_tot_b - new_tot_b) / (1024.0 * 1024.0));
          }
          if (d_tmp5)  cudaFree(d_tmp5);
          if (d_gbe)   cudaFree(d_gbe);
          if (d_mode)  cudaFree(d_mode);
          if (d_rfail) cudaFree(d_rfail);
          if (d_rbe)   cudaFree(d_rbe);
          if (d_rmax)  cudaFree(d_rmax);
          if (d_rmin)  cudaFree(d_rmin);
        }
      }
      // [V5-HC-DISPATCH] Separate shadow Q8_P hc_up SoA [4*H, 256B] + [4*H, 16B] copy,
      // keeping AoS L.hc_*_up.ptr 100% untouched for M>8 prefill, cuBLAS, and STRATA_NO_HC_TURBO=1.
      // When HC_V17_2K is active (default on sm_120a+ / >=80-SM or STRATA_HC_V17_2K=1), skip the 80 redundant
      // layer hc_attn_up/hc_ffn_up SoA shadow copies (saves 170 MiB VRAM so HC-V17-MMA + DFlash2 fit cleanly
      // on 24 GiB GPUs!) while retaining the 2.12 MiB hc_head_up SoA copy for qwen_lmhead.cu.
      // Override STRATA_HC_UP_SOA=0|1 (explicit =1 forces full layer SoA shadow).
      static const int32_t hc_up_soa_expl = []() {
        const char* ev = getenv("STRATA_HC_UP_SOA");
        if (!ev || !ev[0]) return -1;
        return (atoi(ev) != 0) ? 1 : 0;
      }();
      const int32_t hc_up_soa_env = strata_no_hc_turbo()
          ? 0
          : ((hc_up_soa_expl >= 0) ? hc_up_soa_expl : ((strata_qwen_effective_num_sms() >= 80) ? 1 : 0));
      const bool skip_layer_hc_soa =
          (hc_up_soa_expl < 0) && strata_hc_v17_2k_enabled() &&
          cfg.hc_count == 4 && cfg.hidden == 2048 && cfg.hc_lowrank == 256;
      if (hc_up_soa_env != 0 && cfg.use_cuda && eng->cfg.exec_mode == 0 && cfg.hc_count == 4 && eng->d_hc_up_soa == nullptr) {
        size_t tot_soa_b = 0;
        struct HcSoaCand { const RawMatrixDesc* m; const uint8_t** dst_ptr; size_t off; };
        std::vector<HcSoaCand> soa_cands;
        auto add_soa_cand = [&](const RawMatrixDesc& m, const uint8_t*& dst_ptr) {
          if (m.qtype == GGML_Q8_P && m.ptr != nullptr && m.cols == 256 && m.row_bytes == 272 &&
              m.rows == cfg.hc_count * cfg.hidden && (reinterpret_cast<uintptr_t>(m.ptr) & 15u) == 0u) {
            const size_t nb = static_cast<size_t>(m.rows) * 272u;
            const size_t aligned_nb = (nb + 255u) & ~size_t(255u);
            soa_cands.push_back({&m, &dst_ptr, tot_soa_b});
            tot_soa_b += aligned_nb;
          }
        };
        if (!skip_layer_hc_soa) {
          for (int il = 0; il < cfg.n_layers; ++il) {
            auto& L = eng->layers[static_cast<size_t>(il)];
            add_soa_cand(L.hc_attn_up, L.hc_attn_up_soa_ptr);
            add_soa_cand(L.hc_ffn_up,  L.hc_ffn_up_soa_ptr);
          }
        }
        add_soa_cand(eng->hc_head_up, eng->hc_head_up_soa_ptr);
        if (eng->has_mtp) {
          add_soa_cand(eng->mtp_hc_head_up, eng->mtp_hc_head_up_soa_ptr);
        }
        size_t free_b = 0, total_b = 0;
        if (!soa_cands.empty() && tot_soa_b > 0 && cudaMemGetInfo(&free_b, &total_b) == cudaSuccess &&
            free_b >= tot_soa_b + (2200ULL << 20)) {
          if (cudaMalloc(&eng->d_hc_up_soa, tot_soa_b) == cudaSuccess) {
            int32_t n_soa = 0;
            for (auto& c : soa_cands) {
              uint8_t* dst = eng->d_hc_up_soa + c.off;
              k_repack_q8p_256_to_soa<<<static_cast<uint32_t>(c.m->rows), 32, 0, eng->stream>>>(
                  c.m->ptr, dst, c.m->rows);
              *c.dst_ptr = dst;
              ++n_soa;
            }
            CUDA_CHECK(cudaStreamSynchronize(eng->stream));
            fprintf(stderr,
                    "[STRATA-HC-SOA] Shadow-repacked %d/%zu Q8_P hc_up matrices -> SoA [4*H, 256B]+[4*H, 16B] (%.2f MiB VRAM, free=%.2f GiB, AoS preserved%s)\n",
                    n_soa, soa_cands.size(),
                    static_cast<double>(tot_soa_b) / (1024.0 * 1024.0),
                    static_cast<double>(free_b - tot_soa_b) / (1024.0 * 1024.0 * 1024.0),
                    skip_layer_hc_soa ? "; layer SoA skipped for HC-V17-MMA" : "");
          }
        }
      }
    }
#endif






    eng->all_trunk_mixed_nvfp4 = eng->has_nvfp4 && all_trunk_mix_nv;  // [W7-A]
    eng->all_mixed_nvfp4 = eng->all_trunk_mixed_nvfp4 && lm_head_no_dp4a;  // [W7-A]
    if (!eng->all_trunk_mixed_nvfp4 && getenv("STRATA_SUFFIX_MAX_K") == nullptr) {  // [W7-A]
      // Non-NVFP4 GGML models (e.g. UD-IQ4_XS) use Q8_1/Q8x2 __dp4a for M < 12 and FP16 cuBLAS
      // for M >= 12. Cap default suffix_max_k to 7 (M = K + 1 <= 8) so suffix-hybrid verify stays
      // on the exact __dp4a path (320/320 exact greedy parity & peak Q8_1 speed).
      eng->suffix_max_k = std::min<int32_t>(eng->suffix_max_k, 7);
    }
#ifdef STRATA_HIP_AMD
    if (getenv("STRATA_SUFFIX_MAX_K") == nullptr) {
      // On RDNA 3.5 (gfx1151), I4_H decode/verify M <= 11 uses exact W4A16 fdot2 (cos=1.00000 vs M=1)
      // while M >= 12 switches to W4A4 iu4 WMMA for >3,700 tok/s prefill. Cap default suffix_max_k to 7
      // (M = K + 1 <= 8, matching single-launch BM=8 fdot2/GDN/HC kernels) so Suffix+MTP speculative
      // verify stays 100% lossless bit-exact vs pure AR M=1.
      bool any_i4h = false;
      for (const auto& L : eng->layers) {
        if (L.ffn_gate_shexp.qtype == GGML_I4_H ||
            L.attn_o.qtype == GGML_I4_H || L.ssm_out.qtype == GGML_I4_H) {
          any_i4h = true;
          break;
        }
      }
      if (any_i4h) {
        eng->suffix_max_k = std::min<int32_t>(eng->suffix_max_k, 7);
      }
    }
#endif
    // [M9-1A] Opt-in aggressive native Blackwell m16n8k64 FP4xFP4 activation-quantized prefill (STRATA_FP4_ACT_PREFILL=1;
    // OFF by default so strictly-lossless 0.0 KL prefill stays unchanged!). Explicit threshold env vars override below.
    if (strata_fp4_act_prefill() && !strata_no_fp4_prefill() && eng->has_blackwell_fp4_tc) {
      eng->prefill_dense_nv_min_m = 32;
    }
    if (const char* ev = getenv("STRATA_NVFP4_MMA_MIN_M")) {
      const int32_t v = atoi(ev);
      if (v >= 9) eng->nvfp4_mma_min_m = v;
    }
    if (const char* ev = getenv("STRATA_DENSE_NVFP4_MMA_MIN_M")) {
      const int32_t v = atoi(ev);
      if (v >= 4) eng->dense_nvfp4_mma_min_m = v;
    }
    if (const char* ev = getenv("STRATA_PREFILL_DENSE_NV_MIN_M")) {
      const int32_t v = atoi(ev);
      if (v >= 16) eng->prefill_dense_nv_min_m = v;
    }
    if (const char* ev = getenv("STRATA_MOE_ATOMIC_M1")) {
      eng->v128_moe_atomic_m1 = (atoi(ev) != 0);
    }
    if (const char* ev = getenv("STRATA_BATCH_MTP_COND")) {
      eng->v128_cond_mtp_early_exit = (atoi(ev) != 0);
    }
    if (const char* ev = getenv("STRATA_MOE_HYBRID_FP4")) {
      eng->moe_hybrid_fp4 = (atoi(ev) != 0);
    }
    if (const char* ev = getenv("STRATA_MOE_F16_MIN_CNT")) {
      const int32_t v = atoi(ev);
      if (v >= 2 && v <= 16) eng->moe_f16_min_cnt = v;
    }
    if (eng->engine_cfg.prefill_chunk >= 16 && eng->engine_cfg.prefill_chunk <= kMaxPrefillChunk) {
      eng->prefill_chunk_m = eng->engine_cfg.prefill_chunk;
    }
    if (const char* ev = getenv("STRATA_PREFILL_PROFILE")) {
      eng->prefill_profile_enabled = (atoi(ev) != 0);
    }
    if (const char* ev = getenv("STRATA_B8_PROFILE")) {
      eng->b8_profile_mode = atoi(ev);
    }
    eng->decode_profile_mode = eng->engine_cfg.decode_profile;
    eng->shexp_late_join = eng->engine_cfg.shexp_late_join;
  }

  size_t st_off = 0;
  auto alloc_bytes = [&](size_t nb) -> size_t {
    size_t o = st_off;
    st_off = align256(st_off + std::max<size_t>(16, nb));
    return o;
  };
  auto alloc_f = [&](size_t n_elems) -> size_t { return alloc_bytes(n_elems * sizeof(float)); };
  struct Q8_1Off { size_t q, q_lo, ds32; int32_t cols; };
  auto alloc_q8_1 = [&](int32_t max_rows, int32_t cols) -> Q8_1Off {
    const int32_t pad_cols = (cols + 31) & ~31;
    Q8_1Off r;
    r.q    = alloc_bytes(static_cast<size_t>(max_rows) * pad_cols);
    r.q_lo = cfg.use_q8x2 ? alloc_bytes(static_cast<size_t>(max_rows) * pad_cols) : 0;
    r.ds32 = alloc_bytes(static_cast<size_t>(max_rows) * (pad_cols >> 5) * sizeof(float2));
    r.cols = cols;
    return r;
  };
  struct NVFP4Off { size_t q = 0, sc = 0, s2 = 0; int32_t cols = 0; bool valid = false; };
  auto alloc_nvfp4 = [&](int32_t max_rows, int32_t cols) -> NVFP4Off {
    NVFP4Off r{};
    if (!eng->has_blackwell_fp4_tc) return r;
    const int32_t pad_cols = (cols + 15) & ~15;
    r.q    = alloc_bytes(static_cast<size_t>(max_rows) * (pad_cols >> 1));
    r.sc   = alloc_bytes(static_cast<size_t>(max_rows) * (pad_cols >> 4));
    r.s2   = alloc_bytes(static_cast<size_t>(max_rows) * sizeof(float));
    r.cols = cols;
    r.valid = true;
    return r;
  };

  int32_t scratch_m = kMaxPrefillChunk;
  if (eng->cfg.exec_mode == 1) {
    // Tiered W-TinyLFU expert cache (16G/24G): keep prefill scratch compact (~0.45 GiB @ 512 vs
    // 6.7 GiB @ 8192) so the VRAM budget stays available for hot MoE experts instead of scratch!
    scratch_m = 512;
  } else if (cfg.max_context > 0 && cfg.max_context < kMaxPrefillChunk) {
    scratch_m = std::max<int32_t>(512, std::min<int32_t>(kMaxPrefillChunk, cfg.max_context));
  }
  // Honor STRATA_PREFILL_CHUNK on 24 GiB full_vram_experts cards too so d_state_buf shrinks from 6.7 GiB -> 0.45..1.7 GiB!
  // Runtime prefill_chunk_m accepts [16, kMaxPrefillChunk] (matching strata_set_prefill_chunk),
  // while the device scratch arena keeps an intentional 512-row floor for verify/batch/scratch safety.
  if (eng->engine_cfg.prefill_chunk >= 16 && eng->engine_cfg.prefill_chunk <= kMaxPrefillChunk) {
    scratch_m = std::max<int32_t>(512, eng->engine_cfg.prefill_chunk);
  }
  scratch_m = std::max<int32_t>(scratch_m, std::max<int32_t>(kMaxBatchVerM, kMaxVerifyM));
  eng->scratch_max_m = scratch_m;
  eng->prefill_chunk_m = std::min<int32_t>(eng->prefill_chunk_m, scratch_m);
  const int MB = scratch_m;
  const int ple_dim = std::max(32, cfg.ple_n_heads * cfg.ple_head_dim);
  const size_t o_emb = alloc_f(static_cast<size_t>(MB) * H);
  const size_t o_res_hc = alloc_f(static_cast<size_t>(MB) * hc_dim);
  const size_t o_xn = alloc_f(static_cast<size_t>(MB) * hc_dim);
  const size_t o_hc_lo = alloc_f(static_cast<size_t>(MB) * cfg.hc_lowrank);
  const size_t o_hc_gate = alloc_f(static_cast<size_t>(MB) * hc_dim);
  const size_t o_mixed = alloc_f(static_cast<size_t>(MB) * H);
  const size_t o_inject = alloc_f(static_cast<size_t>(MB) * hc);
  const size_t o_ple_emb = alloc_f(static_cast<size_t>(MB) * ple_dim);
  const size_t o_ple_k = alloc_f(static_cast<size_t>(MB) * hc_dim);
  const size_t o_ple_v = alloc_f(static_cast<size_t>(MB) * H);
  const size_t o_ple_kn = alloc_f(static_cast<size_t>(MB) * hc_dim);
  const size_t o_ple_qn = alloc_f(static_cast<size_t>(MB) * hc_dim);
  const size_t o_ple_gated = alloc_f(static_cast<size_t>(MB) * hc_dim);
  const size_t o_ple_normc = alloc_f(static_cast<size_t>(MB) * hc_dim);
  const size_t o_ple_cst = alloc_f(cfg.ple_layer_id >= 0 ? static_cast<size_t>(hc_dim) * (cfg.ple_conv_kernel - 1) * cfg.ple_ngram_size : 1);

  const size_t o_qkv = alloc_f(static_cast<size_t>(MB) * conv_dim);
  const size_t o_qkv_act = alloc_f(static_cast<size_t>(MB) * conv_dim);
  const size_t o_z = alloc_f(static_cast<size_t>(MB) * Hv * dv);
  const size_t o_beta = alloc_f(static_cast<size_t>(MB) * Hv);
  const size_t o_alpha = alloc_f(static_cast<size_t>(MB) * Hv);
  const size_t o_gdn_raw = alloc_f(static_cast<size_t>(MB) * Hv * dv);
  const size_t o_gdn_out = alloc_f(static_cast<size_t>(MB) * Hv * dv);
  const size_t o_block_out = alloc_f(static_cast<size_t>(MB) * H);

  const size_t o_attn_qfull = alloc_f(static_cast<size_t>(MB) * Hq * 2 * hd);
  const size_t o_attn_qrot = alloc_f(static_cast<size_t>(MB) * Hq * hd);
  const size_t o_attn_k = alloc_f(static_cast<size_t>(MB) * Hkv * hd);
  const size_t o_attn_v = alloc_f(static_cast<size_t>(MB) * Hkv * hd);
  const size_t o_attn_scores = eng->use_splitk_attn
      ? alloc_f(16)
      : alloc_f(static_cast<size_t>(kAttnScoreChunk) * Hq * cfg.max_context);
  const size_t o_splitk_ml = alloc_f(static_cast<size_t>(kMaxSplitKM) * Hq * kStrataSplitK * 2);
  const size_t o_splitk_o  = alloc_f(static_cast<size_t>(kMaxSplitKM) * Hq * kStrataSplitK * hd);
  const size_t o_attn_ctx = alloc_f(static_cast<size_t>(MB) * Hq * hd);

  const size_t o_router_logits = alloc_f(static_cast<size_t>(MB) * cfg.n_experts);
  const size_t o_sel_ids = alloc_f(static_cast<size_t>(MB) * cfg.n_experts_used);
  const size_t o_sel_weights = alloc_f(static_cast<size_t>(MB) * cfg.n_experts_used);
  const size_t o_moe_act_f32 = alloc_f(static_cast<size_t>(MB) * cfg.n_experts_used * cfg.moe_inter);
  const size_t o_moe_down_tmp = alloc_f(static_cast<size_t>(MB) * cfg.n_experts_used * H);
  const size_t o_shexp_out = alloc_f(static_cast<size_t>(MB) * H);
  const size_t o_shexp_g = alloc_f(static_cast<size_t>(MB) * cfg.shexp_inter);
  const size_t o_shexp_u = alloc_f(static_cast<size_t>(MB) * cfg.shexp_inter);
  const size_t o_shexp_gate_s = alloc_f(MB);
  const size_t o_logits = alloc_f(static_cast<size_t>(kMaxBatchVerM) * cfg.vocab);
  const size_t o_fp16_w = alloc_bytes(kMaxFp16WeightElems * sizeof(__half));
  const size_t max_fp16_cols = std::max<size_t>({
      static_cast<size_t>(hc_dim),
      static_cast<size_t>(conv_dim),
      static_cast<size_t>(Hq) * hd,
      static_cast<size_t>(Hv) * dv,
      static_cast<size_t>(cfg.shexp_inter),
      static_cast<size_t>(H) * hc,
      static_cast<size_t>(2048),
  });
  const size_t o_fp16_x = alloc_bytes(std::max<size_t>(static_cast<size_t>(MB) * max_fp16_cols * sizeof(__half), 8ULL << 20));
#ifdef STRATA_HIP_AMD
  const size_t o_hip_shexp_xq = alloc_bytes(
      align256(static_cast<size_t>(MB) * static_cast<size_t>(H)) +
      align256(static_cast<size_t>(MB) * static_cast<size_t>(std::max<int>(1, H >> 4)) * sizeof(_Float16)) + 512u);
#endif
  const size_t o_cublas_ws = alloc_bytes(32ULL << 20);

  const Q8_1Off qo_xn        = alloc_q8_1(MB, hc_dim);
  const Q8_1Off qo_hc_lo     = alloc_q8_1(MB, cfg.hc_lowrank);
  const Q8_1Off qo_mixed     = alloc_q8_1(MB, H);
  const Q8_1Off qo_ple_emb   = alloc_q8_1(MB, ple_dim);
  const Q8_1Off qo_gdn_out   = alloc_q8_1(MB, Hv * dv);
  const Q8_1Off qo_attn_ctx  = alloc_q8_1(MB, Hq * hd);
  const Q8_1Off qo_moe_act   = alloc_q8_1(MB * cfg.n_experts_used, cfg.moe_inter);
  const Q8_1Off qo_shexp_act = alloc_q8_1(MB, cfg.shexp_inter);

  const NVFP4Off nvo_mixed     = alloc_nvfp4(MB, H);
  const NVFP4Off nvo_ple_emb   = alloc_nvfp4(MB, ple_dim);
  const NVFP4Off nvo_gdn_out   = alloc_nvfp4(MB, Hv * dv);
  const NVFP4Off nvo_attn_ctx  = alloc_nvfp4(MB, Hq * hd);
  const NVFP4Off nvo_moe_act   = alloc_nvfp4(MB * cfg.n_experts_used, cfg.moe_inter);
  const NVFP4Off nvo_shexp_act = alloc_nvfp4(MB, cfg.shexp_inter);

  const int max_tot_ent = MB * cfg.n_experts_used;
  size_t o_n_unique[2], o_grp_eid[2], o_grp_off[2], o_grp_cnt[2], o_sorted_entry[2];
  for (int sl = 0; sl < 2; ++sl) {
    o_n_unique[sl] = alloc_f(1);
    o_grp_eid[sl] = alloc_f(max_tot_ent);
    o_grp_off[sl] = alloc_f(max_tot_ent);
    o_grp_cnt[sl] = alloc_f(max_tot_ent);
    o_sorted_entry[sl] = alloc_f(max_tot_ent);
  }

  const size_t o_inject_alt = alloc_f(static_cast<size_t>(MB) * hc);
  const size_t o_res_hc_bf16 = eng->hc_res_bf16_enabled
      ? alloc_bytes(static_cast<size_t>(MB) * hc_dim * sizeof(__nv_bfloat16)) : 0u;
  const size_t o_step_toks = alloc_f(MB);
  const size_t o_step_pos = alloc_f(4);
  const size_t o_next_toks = alloc_f(kMaxBatchVerM);
  const size_t o_argmax_val = alloc_f(static_cast<size_t>(kMaxBatchVerM) * kArgmaxBlocks);
  const size_t o_argmax_idx = alloc_f(static_cast<size_t>(kMaxBatchVerM) * kArgmaxBlocks);
  const size_t o_argmax_val2 = alloc_f(static_cast<size_t>(kMaxVerifyM) * kArgmaxBlocks);
  const size_t o_argmax_idx2 = alloc_f(static_cast<size_t>(kMaxVerifyM) * kArgmaxBlocks);
  const size_t o_top1_prob = alloc_f(kMaxBatchVerM);
  const size_t o_excess = alloc_f(CH_COUNT);
  const size_t o_tail = alloc_f(CH_COUNT);

  // [M9-1A] Allocate d_gdn_conv and d_gdn_S in separate contiguous slabs so single-slot d_gdn_S[0..n_linear-1]
  // can be pinned in GB10's 18 MiB hardware persisting L2 window (cudaAccessPolicyWindow) with 0 fragmentation!
  std::vector<size_t> o_gdn_conv(cfg.n_linear), o_gdn_S(cfg.n_linear);
  for (int i = 0; i < cfg.n_linear; ++i) {
    o_gdn_conv[i] = alloc_f(static_cast<size_t>(conv_dim) * (cfg.gdn_conv_kernel - 1));
  }
  const size_t o_gdn_S_slab_beg = st_off;
  for (int i = 0; i < cfg.n_linear; ++i) {
    o_gdn_S[i] = alloc_bytes(static_cast<size_t>(Hv) * dk * dv * sizeof(__nv_bfloat16));
  }
  const size_t o_gdn_S_slab_end = st_off;
  // Wave V13.2 vAttention Hardware-MMU Paged KV Pool: auto-active on >=262K FP8/NVFP4 KV,
  // or >=32K FP8/NVFP4 KV on <=26 GiB GPUs (e.g. 24 GiB RTX 3090 -> saves 200-680 MiB static KV/QSA
  // so HC-V17-MMA + DFlash2 + CUDA graphs fit cleanly at 32K & 64K ctx!).
  {
    int vmm_req = -1;  // -1 = auto, 0 = force off, 1 = force on
    if (const char* ev = getenv("STRATA_VMM_KV")) vmm_req = (atoi(ev) != 0) ? 1 : 0;
    size_t vmm_free_b = 0, vmm_total_b = 0;
    const bool tight_24g_gpu = cfg.use_cuda &&
        (cudaMemGetInfo(&vmm_free_b, &vmm_total_b) == cudaSuccess) &&
        (vmm_total_b > 0 && vmm_total_b <= (26ULL << 30));
    const bool want_vmm = cfg.use_cuda && (eng->use_fp8_kv || eng->use_nvfp4_kv) &&
        ((vmm_req == 1) || (vmm_req < 0 && (cfg.max_context >= 262144 || (tight_24g_gpu && cfg.max_context >= 32768))));
    if (want_vmm) {
      size_t cap_mib = tight_24g_gpu ? 8192 : 40960;  // physical KV pool cap (0 B allocated until mapped)
      size_t warm_mib = tight_24g_gpu ? 128 : 512;    // warm chunk reuse cache; excess returns to OS via cuMemRelease!
      if (const char* ev = getenv("STRATA_VMM_KV_MAX_MIB")) {
        const long long v = atoll(ev);
        if (v >= 256) cap_mib = static_cast<size_t>(v);
      }
      if (const char* ev = getenv("STRATA_VMM_KV_WARM_MIB")) {
        const long long v = atoll(ev);
        if (v >= 0) warm_mib = static_cast<size_t>(v);
      }
      int active_dev = (device_id >= 0) ? device_id : 0;
      if (device_id < 0) (void)cudaGetDevice(&active_dev);
      const size_t kv_layer_b = static_cast<size_t>(cfg.max_context) * cfg.n_kv_heads *
          (eng->use_nvfp4_kv ? static_cast<size_t>(cfg.head_dim >> 1) : static_cast<size_t>(cfg.head_dim));
      if (eng->vmm_pool.init(active_dev, cap_mib << 20, warm_mib << 20) &&
          (kv_layer_b % eng->vmm_pool.gran) == 0) {
        eng->vmm_kv_enabled = true;
        fprintf(stderr, "[STRATA-VMM-KV] Hardware-MMU Paged KV active (dev=%d, kv=%s, gran=%.2f MiB, max_ctx=%d, cap=%zu MiB, warm_cache=%zu MiB)\n",
                active_dev, eng->use_nvfp4_kv ? "nvfp4" : "fp8", eng->vmm_pool.gran / (1024.0 * 1024.0), cfg.max_context, cap_mib, warm_mib);
      } else {
        eng->vmm_pool.destroy();
        eng->vmm_kv_enabled = false;
        if (vmm_req == 1) {
          fprintf(stderr, "[STRATA-VMM-KV] Warning: STRATA_VMM_KV=1 unavailable or kv_layer=%zu not page-aligned; using static KV\n", kv_layer_b);
        }
      }
    }
  }

  std::vector<size_t> o_kv_k(cfg.n_full, 0), o_kv_v(cfg.n_full, 0);
  std::vector<size_t> o_kv_ksc(cfg.n_full, 0), o_kv_vsc(cfg.n_full, 0);
  std::vector<size_t> o_kv_ks(cfg.n_full, 0), o_kv_vs(cfg.n_full, 0);
  const size_t kv_layer_bytes_s = eng->use_nvfp4_kv
      ? (static_cast<size_t>(cfg.max_context) * Hkv * static_cast<size_t>(hd >> 1))
      : (static_cast<size_t>(cfg.max_context) * Hkv * hd * (eng->use_fp8_kv ? sizeof(uint8_t) : (eng->use_fp16_kv ? sizeof(__half) : sizeof(float))));
  const size_t kv_bsc_layer_bytes_s = static_cast<size_t>(cfg.max_context) * Hkv * static_cast<size_t>(hd >> 4);
  const size_t kv_sc_layer_bytes_s = static_cast<size_t>(cfg.max_context) * Hkv * sizeof(float);
  bool vmm_single_kv = false, vmm_single_kv_bsc = false, vmm_single_kv_sc = false;
  if (eng->vmm_kv_enabled && cfg.n_full > 0 &&
      eng->vmm_kv_k.init(&eng->vmm_pool, 1, cfg.n_full, kv_layer_bytes_s) &&
      eng->vmm_kv_v.init(&eng->vmm_pool, 1, cfg.n_full, kv_layer_bytes_s)) {
    vmm_single_kv = true;
    if (eng->use_nvfp4_kv) {
      if (eng->vmm_kv_ksc.init(&eng->vmm_pool, 1, cfg.n_full, kv_bsc_layer_bytes_s) &&
          eng->vmm_kv_vsc.init(&eng->vmm_pool, 1, cfg.n_full, kv_bsc_layer_bytes_s)) {
        vmm_single_kv_bsc = true;
      } else {
        eng->vmm_kv_ksc.destroy();
        eng->vmm_kv_vsc.destroy();
      }
    }
    if (eng->vmm_kv_ks.init(&eng->vmm_pool, 1, cfg.n_full, kv_sc_layer_bytes_s) &&
        eng->vmm_kv_vs.init(&eng->vmm_pool, 1, cfg.n_full, kv_sc_layer_bytes_s)) {
      vmm_single_kv_sc = true;
    } else {
      eng->vmm_kv_ks.destroy();
      eng->vmm_kv_vs.destroy();
    }
  } else {
    eng->vmm_kv_k.destroy();
    eng->vmm_kv_v.destroy();
  }
  for (int i = 0; i < cfg.n_full; ++i) {
    if (!vmm_single_kv) {
      o_kv_k[i] = alloc_bytes(kv_layer_bytes_s);
      o_kv_v[i] = alloc_bytes(kv_layer_bytes_s);
    }
    if (eng->use_nvfp4_kv && !vmm_single_kv_bsc) {
      o_kv_ksc[i] = alloc_bytes(kv_bsc_layer_bytes_s);
      o_kv_vsc[i] = alloc_bytes(kv_bsc_layer_bytes_s);
    }
    if ((eng->use_fp8_kv || eng->use_nvfp4_kv) && !vmm_single_kv_sc) {
      o_kv_ks[i] = alloc_f(static_cast<size_t>(cfg.max_context) * Hkv);
      o_kv_vs[i] = alloc_f(static_cast<size_t>(cfg.max_context) * Hkv);
    }
  }

  // Allocate MTP buffers (when has_mtp == 1) & verify rollback buffers (when has_mtp == 1 OR suffix_lookup == 1)
  size_t o_mtp_kv_k = 0, o_mtp_kv_v = 0, o_mtp_kv_ksc = 0, o_mtp_kv_vsc = 0, o_mtp_kv_ks = 0, o_mtp_kv_vs = 0;
  size_t o_mtp_rin = 0, o_mtp_rin_hist = 0, o_mtp_en = 0, o_mtp_e2 = 0;
  size_t o_mtp_hn = 0, o_mtp_h2 = 0, o_mtp_r = 0, o_mtp_toks = 0, o_mtp_pos = 0, o_mtp_dtok = 0;
  size_t o_mtp_dtok2 = 0, o_mtp_dbuf = 0, o_mtp_dprob = 0, o_mtp_r0_bak = 0;
  Q8_1Off qo_mtp_en{}, qo_mtp_hn{};
  NVFP4Off nvo_mtp_en{}, nvo_mtp_hn{};
  size_t o_gdn_S_bak = 0, o_gdn_conv_bak = 0, o_ple_conv_bak = 0;
  size_t o_ver_ple = 0, o_ver_qkv = 0, o_ver_qkv_act = 0, o_ver_beta = 0, o_ver_alpha = 0;
  bool vmm_single_mtp = false, vmm_single_mtp_bsc = false, vmm_single_mtp_sc = false;
  if (eng->has_mtp) {
    if (eng->vmm_kv_enabled &&
        eng->vmm_mtp_kv_k.init(&eng->vmm_pool, 1, 1, kv_layer_bytes_s) &&
        eng->vmm_mtp_kv_v.init(&eng->vmm_pool, 1, 1, kv_layer_bytes_s)) {
      vmm_single_mtp = true;
      if (eng->use_nvfp4_kv) {
        if (eng->vmm_mtp_kv_ksc.init(&eng->vmm_pool, 1, 1, kv_bsc_layer_bytes_s) &&
            eng->vmm_mtp_kv_vsc.init(&eng->vmm_pool, 1, 1, kv_bsc_layer_bytes_s)) {
          vmm_single_mtp_bsc = true;
        } else {
          eng->vmm_mtp_kv_ksc.destroy();
          eng->vmm_mtp_kv_vsc.destroy();
        }
      }
      if (eng->vmm_mtp_kv_ks.init(&eng->vmm_pool, 1, 1, kv_sc_layer_bytes_s) &&
          eng->vmm_mtp_kv_vs.init(&eng->vmm_pool, 1, 1, kv_sc_layer_bytes_s)) {
        vmm_single_mtp_sc = true;
      } else {
        eng->vmm_mtp_kv_ks.destroy();
        eng->vmm_mtp_kv_vs.destroy();
      }
    } else {
      eng->vmm_mtp_kv_k.destroy();
      eng->vmm_mtp_kv_v.destroy();
    }
    if (!vmm_single_mtp) {
      o_mtp_kv_k   = alloc_bytes(kv_layer_bytes_s);
      o_mtp_kv_v   = alloc_bytes(kv_layer_bytes_s);
    }
    if (eng->use_nvfp4_kv && !vmm_single_mtp_bsc) {
      o_mtp_kv_ksc = alloc_bytes(kv_bsc_layer_bytes_s);
      o_mtp_kv_vsc = alloc_bytes(kv_bsc_layer_bytes_s);
    }
    if ((eng->use_fp8_kv || eng->use_nvfp4_kv) && !vmm_single_mtp_sc) {
      o_mtp_kv_ks  = alloc_f(static_cast<size_t>(cfg.max_context) * Hkv);
      o_mtp_kv_vs  = alloc_f(static_cast<size_t>(cfg.max_context) * Hkv);
    }
    o_mtp_rin      = alloc_f(static_cast<size_t>(MB) * hc_dim);
    o_mtp_rin_hist = alloc_f(static_cast<size_t>(Qwen38Engine::kMtpRinRing) * hc_dim);
    o_mtp_en       = alloc_f(static_cast<size_t>(MB) * H);
    o_mtp_e2       = alloc_f(static_cast<size_t>(MB) * H);
    o_mtp_hn       = alloc_f(static_cast<size_t>(MB) * hc_dim);
    o_mtp_h2       = alloc_f(static_cast<size_t>(MB) * hc_dim);
    o_mtp_r        = alloc_f(static_cast<size_t>(MB) * hc_dim);
    qo_mtp_en      = alloc_q8_1(MB, H);
    qo_mtp_hn      = alloc_q8_1(MB, hc_dim);
    nvo_mtp_en     = alloc_nvfp4(MB, H);
    nvo_mtp_hn     = alloc_nvfp4(MB * hc, H);
    o_mtp_toks     = alloc_f(MB);
    o_mtp_pos      = alloc_f(4);
    o_mtp_dtok     = alloc_f(kMaxBatchSlots);
    o_mtp_dtok2    = alloc_f(kMaxVerifyM);
    o_mtp_dbuf     = alloc_f(kMaxBatchVerM);
    o_mtp_dprob    = alloc_f(kMaxBatchVerM);
    o_mtp_r0_bak   = alloc_f(hc_dim);
  }
  if (eng->has_mtp || cfg.suffix_lookup) {
    o_gdn_S_bak    = alloc_bytes(static_cast<size_t>(cfg.n_linear) * Hv * dk * dv * sizeof(__nv_bfloat16));
    o_gdn_conv_bak = alloc_f(static_cast<size_t>(cfg.n_linear) * conv_dim * (cfg.gdn_conv_kernel - 1));
    o_ple_conv_bak = alloc_f(cfg.ple_layer_id >= 0 ? static_cast<size_t>(hc_dim) * (cfg.ple_conv_kernel - 1) * cfg.ple_ngram_size : 1);
    o_ver_ple      = alloc_f(static_cast<size_t>(kMaxVerifyM) * hc_dim);
    o_ver_qkv      = alloc_f(static_cast<size_t>(cfg.n_linear) * kMaxVerifyM * conv_dim);
    o_ver_qkv_act  = alloc_f(static_cast<size_t>(cfg.n_linear) * kMaxVerifyM * conv_dim);
    o_ver_beta     = alloc_f(static_cast<size_t>(cfg.n_linear) * kMaxVerifyM * Hv);
    o_ver_alpha    = alloc_f(static_cast<size_t>(cfg.n_linear) * kMaxVerifyM * Hv);
  }

  const size_t o_coop_cnt = alloc_bytes(1024);    // [256] zero-init coop counters (128..159 wide HC combine, 160..191 Split-K16 HC down)
  const size_t o_hc_comb_sq = alloc_bytes(2048);  // [512] partial sq scratch (up to M=8 x hc=4 x S_SPLIT=16)
  const size_t o_hc_down_tmp = alloc_bytes(133120u * sizeof(float));  // 520 KiB: [32*256*16 + 16*8*16] sk=32 HC down + sk=16 Router Stage 1 scratch
  const size_t o_hc_down_cnt = alloc_bytes(33 * 128);  // [33 * 32] 128B-padded zero-init counters (0 false sharing)
  const size_t o_gdn_ng_cnt = alloc_bytes(std::max<size_t>(1, static_cast<size_t>(kMaxBatchSlots) * Hv) * sizeof(uint32_t));  // [kMaxBatchSlots * Hv] fused w16c norm+gate counters
  const int32_t b32_gu_done_stride = std::max<int32_t>(512, 32 * cfg.n_experts_used + 1);
  const size_t o_b32_gu_done = alloc_bytes(2u * 2u * static_cast<size_t>(b32_gu_done_stride) * sizeof(uint32_t));
  const size_t b32_all_raw_bo_bytes = static_cast<size_t>(std::max<int32_t>(512, cfg.n_experts));
  const size_t o_b32_all_raw_bo = alloc_bytes(b32_all_raw_bo_bytes);
  eng->d_state_bytes = st_off;
  CUDA_CHECK(cudaMalloc(&eng->d_state_buf, st_off));
  CUDA_CHECK(cudaMemset(eng->d_state_buf, 0, st_off));
  CUDA_CHECK(cudaMemset(eng->d_state_buf + o_b32_all_raw_bo, 0xFF, b32_all_raw_bo_bytes));
  const size_t last_res_hc_bytes = static_cast<size_t>(cfg.hc_count) * static_cast<size_t>(cfg.hidden) * sizeof(float);
  CUDA_CHECK(cudaMalloc(&eng->d_single_last_res_hc, last_res_hc_bytes));
  CUDA_CHECK(cudaMemset(eng->d_single_last_res_hc, 0, last_res_hc_bytes));
  eng->single_last_res_hc_valid = false;
  eng->single_last_argmax_tok = -1;
  auto ptr_f = [&](size_t o) -> float* { return reinterpret_cast<float*>(eng->d_state_buf + o); };
  auto bind_q8_1 = [&](const Q8_1Off& qo) -> Q8_1Mat {
    return Q8_1Mat{
        reinterpret_cast<int8_t*>(eng->d_state_buf + qo.q),
        cfg.use_q8x2 ? reinterpret_cast<int8_t*>(eng->d_state_buf + qo.q_lo) : nullptr,
        reinterpret_cast<float2*>(eng->d_state_buf + qo.ds32),
        qo.cols,
    };
  };
  auto bind_nvfp4 = [&](const NVFP4Off& no) -> NVFP4Mat {
    if (!no.valid) return NVFP4Mat{};
    return NVFP4Mat{
        eng->d_state_buf + no.q,
        eng->d_state_buf + no.sc,
        reinterpret_cast<float*>(eng->d_state_buf + no.s2),
        no.cols,
    };
  };

  eng->d_emb = ptr_f(o_emb); eng->d_res_hc = ptr_f(o_res_hc); eng->d_xn = ptr_f(o_xn);
  eng->d_hc_lo = ptr_f(o_hc_lo); eng->d_hc_gate = ptr_f(o_hc_gate); eng->d_mixed = ptr_f(o_mixed);
  eng->d_inject = ptr_f(o_inject); eng->d_inject_alt = ptr_f(o_inject_alt);
  eng->d_res_hc_bf16 = o_res_hc_bf16 ? reinterpret_cast<__nv_bfloat16*>(eng->d_state_buf + o_res_hc_bf16) : nullptr;
  eng->d_ple_emb = ptr_f(o_ple_emb); eng->d_ple_k = ptr_f(o_ple_k);
  eng->d_ple_v = ptr_f(o_ple_v); eng->d_ple_kn = ptr_f(o_ple_kn); eng->d_ple_qn = ptr_f(o_ple_qn);
  eng->d_ple_gated = ptr_f(o_ple_gated); eng->d_ple_normc = ptr_f(o_ple_normc);
  eng->d_ple_conv_state = ptr_f(o_ple_cst);
  eng->d_qkv = ptr_f(o_qkv); eng->d_qkv_act = ptr_f(o_qkv_act); eng->d_z = ptr_f(o_z);
  eng->d_beta = ptr_f(o_beta); eng->d_alpha = ptr_f(o_alpha); eng->d_gdn_raw = ptr_f(o_gdn_raw);
  eng->d_gdn_out = ptr_f(o_gdn_out); eng->d_block_out = ptr_f(o_block_out);
  eng->d_attn_qfull = ptr_f(o_attn_qfull); eng->d_attn_qrot = ptr_f(o_attn_qrot);
  eng->d_attn_k = ptr_f(o_attn_k); eng->d_attn_v = ptr_f(o_attn_v);
  eng->d_attn_scores = ptr_f(o_attn_scores); eng->d_attn_ctx = ptr_f(o_attn_ctx);
  eng->d_splitk_ml = ptr_f(o_splitk_ml); eng->d_splitk_o = ptr_f(o_splitk_o);
  eng->d_router_logits = ptr_f(o_router_logits);
  eng->d_sel_ids = reinterpret_cast<int32_t*>(ptr_f(o_sel_ids));
  eng->d_sel_weights = ptr_f(o_sel_weights);
  eng->d_moe_act_f32 = ptr_f(o_moe_act_f32);
  eng->d_moe_down_tmp = ptr_f(o_moe_down_tmp);
  eng->moe_down_tmp_bytes = static_cast<size_t>(MB) * cfg.n_experts_used * H * sizeof(float);
  eng->d_shexp_out = ptr_f(o_shexp_out); eng->d_shexp_g = ptr_f(o_shexp_g); eng->d_shexp_u = ptr_f(o_shexp_u);
  eng->d_shexp_gate_s = ptr_f(o_shexp_gate_s);
  eng->d_logits = ptr_f(o_logits);
  eng->d_fp16_w = reinterpret_cast<__half*>(eng->d_state_buf + o_fp16_w);
  eng->d_fp16_x = reinterpret_cast<__half*>(eng->d_state_buf + o_fp16_x);
#ifdef STRATA_HIP_AMD
  eng->d_hip_shexp_xq = eng->d_state_buf + o_hip_shexp_xq;
#endif
  eng->d_coop_cnt = reinterpret_cast<uint32_t*>(eng->d_state_buf + o_coop_cnt);
  eng->d_hc_comb_sq = ptr_f(o_hc_comb_sq);
  eng->d_hc_down_tmp = ptr_f(o_hc_down_tmp);
  eng->d_hc_down_cnt = reinterpret_cast<uint32_t*>(eng->d_state_buf + o_hc_down_cnt);
  eng->d_gdn_ng_cnt = reinterpret_cast<uint32_t*>(eng->d_state_buf + o_gdn_ng_cnt);
  eng->d_b32_gu_done = reinterpret_cast<uint32_t*>(eng->d_state_buf + o_b32_gu_done);
  eng->b32_gu_done_stride = b32_gu_done_stride;
  eng->d_b32_all_raw_bo = eng->d_state_buf + o_b32_all_raw_bo;

  eng->q_xn = bind_q8_1(qo_xn); eng->q_hc_lo = bind_q8_1(qo_hc_lo); eng->q_mixed = bind_q8_1(qo_mixed);
  eng->q_ple_emb = bind_q8_1(qo_ple_emb); eng->q_gdn_out = bind_q8_1(qo_gdn_out);
  eng->q_attn_ctx = bind_q8_1(qo_attn_ctx); eng->q_moe_act = bind_q8_1(qo_moe_act);
  eng->q_shexp_act = bind_q8_1(qo_shexp_act);

  eng->nv_mixed = bind_nvfp4(nvo_mixed); eng->nv_ple_emb = bind_nvfp4(nvo_ple_emb);
  eng->nv_gdn_out = bind_nvfp4(nvo_gdn_out); eng->nv_attn_ctx = bind_nvfp4(nvo_attn_ctx);
  eng->nv_moe_act = bind_nvfp4(nvo_moe_act); eng->nv_shexp_act = bind_nvfp4(nvo_shexp_act);

  for (int sl = 0; sl < 2; ++sl) {
    eng->d_n_unique[sl] = reinterpret_cast<int32_t*>(ptr_f(o_n_unique[sl]));
    eng->d_grp_eid[sl] = reinterpret_cast<int32_t*>(ptr_f(o_grp_eid[sl]));
    eng->d_grp_off[sl] = reinterpret_cast<int32_t*>(ptr_f(o_grp_off[sl]));
    eng->d_grp_cnt[sl] = reinterpret_cast<int32_t*>(ptr_f(o_grp_cnt[sl]));
    eng->d_sorted_entry[sl] = reinterpret_cast<int32_t*>(ptr_f(o_sorted_entry[sl]));
  }
  eng->grp_meta_stride = 1 + 4 * static_cast<size_t>(MB) * 16;

  eng->d_step_toks = reinterpret_cast<int32_t*>(ptr_f(o_step_toks));
  eng->d_step_pos = reinterpret_cast<int32_t*>(ptr_f(o_step_pos));
  eng->d_next_toks = reinterpret_cast<int32_t*>(ptr_f(o_next_toks));
  eng->d_argmax_val = ptr_f(o_argmax_val);
  eng->d_argmax_idx = reinterpret_cast<int32_t*>(ptr_f(o_argmax_idx));
  eng->d_argmax_val2 = ptr_f(o_argmax_val2);
  eng->d_argmax_idx2 = reinterpret_cast<int32_t*>(ptr_f(o_argmax_idx2));
  eng->d_top1_prob = ptr_f(o_top1_prob);
  eng->d_excess = ptr_f(o_excess); eng->d_tail = ptr_f(o_tail);

  eng->d_gdn_conv.resize(cfg.n_linear); eng->d_gdn_S.resize(cfg.n_linear);
  for (int i = 0; i < cfg.n_linear; ++i) {
    eng->d_gdn_conv[i] = ptr_f(o_gdn_conv[i]);
    eng->d_gdn_S[i] = reinterpret_cast<__nv_bfloat16*>(eng->d_state_buf + o_gdn_S[i]);
  }
  eng->d_gdn_S_slab       = (cfg.n_linear > 0) ? reinterpret_cast<__nv_bfloat16*>(eng->d_state_buf + o_gdn_S_slab_beg) : nullptr;
  eng->d_gdn_S_slab_bytes = (cfg.n_linear > 0 && o_gdn_S_slab_end > o_gdn_S_slab_beg) ? (o_gdn_S_slab_end - o_gdn_S_slab_beg) : 0u;
  eng->d_kv_k.resize(cfg.n_full, nullptr); eng->d_kv_v.resize(cfg.n_full, nullptr);
  eng->d_kv_k_h.resize(cfg.n_full, nullptr); eng->d_kv_v_h.resize(cfg.n_full, nullptr);
  eng->d_kv_k_f8.resize(cfg.n_full, nullptr); eng->d_kv_v_f8.resize(cfg.n_full, nullptr);
  eng->d_kv_ksc_f4.resize(cfg.n_full, nullptr); eng->d_kv_vsc_f4.resize(cfg.n_full, nullptr);
  eng->d_kv_ks_f8.resize(cfg.n_full, nullptr); eng->d_kv_vs_f8.resize(cfg.n_full, nullptr);
  for (int i = 0; i < cfg.n_full; ++i) {
    if (eng->use_nvfp4_kv) {
      const size_t kv_l_off = static_cast<size_t>(i) * static_cast<size_t>(cfg.max_context) * Hkv * static_cast<size_t>(hd >> 1);
      const size_t bsc_l_off = static_cast<size_t>(i) * static_cast<size_t>(cfg.max_context) * Hkv * static_cast<size_t>(hd >> 4);
      const size_t sc_l_off = static_cast<size_t>(i) * static_cast<size_t>(cfg.max_context) * Hkv;
      eng->d_kv_k_f8[i]   = vmm_single_kv     ? (eng->vmm_kv_k.ptr<uint8_t>()   + kv_l_off)  : (eng->d_state_buf + o_kv_k[i]);
      eng->d_kv_v_f8[i]   = vmm_single_kv     ? (eng->vmm_kv_v.ptr<uint8_t>()   + kv_l_off)  : (eng->d_state_buf + o_kv_v[i]);
      eng->d_kv_ksc_f4[i] = vmm_single_kv_bsc ? (eng->vmm_kv_ksc.ptr<uint8_t>() + bsc_l_off) : (eng->d_state_buf + o_kv_ksc[i]);
      eng->d_kv_vsc_f4[i] = vmm_single_kv_bsc ? (eng->vmm_kv_vsc.ptr<uint8_t>() + bsc_l_off) : (eng->d_state_buf + o_kv_vsc[i]);
      eng->d_kv_ks_f8[i]  = vmm_single_kv_sc  ? (eng->vmm_kv_ks.ptr<float>()    + sc_l_off)  : ptr_f(o_kv_ks[i]);
      eng->d_kv_vs_f8[i]  = vmm_single_kv_sc  ? (eng->vmm_kv_vs.ptr<float>()    + sc_l_off)  : ptr_f(o_kv_vs[i]);
    } else if (eng->use_fp8_kv) {
      const size_t kv_l_off = static_cast<size_t>(i) * static_cast<size_t>(cfg.max_context) * Hkv * hd;
      const size_t sc_l_off = static_cast<size_t>(i) * static_cast<size_t>(cfg.max_context) * Hkv;
      eng->d_kv_k_f8[i]  = vmm_single_kv    ? (eng->vmm_kv_k.ptr<uint8_t>() + kv_l_off) : (eng->d_state_buf + o_kv_k[i]);
      eng->d_kv_v_f8[i]  = vmm_single_kv    ? (eng->vmm_kv_v.ptr<uint8_t>() + kv_l_off) : (eng->d_state_buf + o_kv_v[i]);
      eng->d_kv_ks_f8[i] = vmm_single_kv_sc ? (eng->vmm_kv_ks.ptr<float>()  + sc_l_off) : ptr_f(o_kv_ks[i]);
      eng->d_kv_vs_f8[i] = vmm_single_kv_sc ? (eng->vmm_kv_vs.ptr<float>()  + sc_l_off) : ptr_f(o_kv_vs[i]);
    } else if (eng->use_fp16_kv) {
      eng->d_kv_k_h[i] = reinterpret_cast<__half*>(eng->d_state_buf + o_kv_k[i]);
      eng->d_kv_v_h[i] = reinterpret_cast<__half*>(eng->d_state_buf + o_kv_v[i]);
    } else {
      eng->d_kv_k[i] = ptr_f(o_kv_k[i]);
      eng->d_kv_v[i] = ptr_f(o_kv_v[i]);
    }
  }

  if (eng->has_mtp) {
    if (eng->use_nvfp4_kv) {
      eng->d_mtp_kv_k_f8   = vmm_single_mtp     ? eng->vmm_mtp_kv_k.ptr<uint8_t>()   : (eng->d_state_buf + o_mtp_kv_k);
      eng->d_mtp_kv_v_f8   = vmm_single_mtp     ? eng->vmm_mtp_kv_v.ptr<uint8_t>()   : (eng->d_state_buf + o_mtp_kv_v);
      eng->d_mtp_kv_ksc_f4 = vmm_single_mtp_bsc ? eng->vmm_mtp_kv_ksc.ptr<uint8_t>() : (eng->d_state_buf + o_mtp_kv_ksc);
      eng->d_mtp_kv_vsc_f4 = vmm_single_mtp_bsc ? eng->vmm_mtp_kv_vsc.ptr<uint8_t>() : (eng->d_state_buf + o_mtp_kv_vsc);
      eng->d_mtp_kv_ks_f8  = vmm_single_mtp_sc  ? eng->vmm_mtp_kv_ks.ptr<float>()    : ptr_f(o_mtp_kv_ks);
      eng->d_mtp_kv_vs_f8  = vmm_single_mtp_sc  ? eng->vmm_mtp_kv_vs.ptr<float>()    : ptr_f(o_mtp_kv_vs);
    } else if (eng->use_fp8_kv) {
      eng->d_mtp_kv_k_f8  = vmm_single_mtp    ? eng->vmm_mtp_kv_k.ptr<uint8_t>() : (eng->d_state_buf + o_mtp_kv_k);
      eng->d_mtp_kv_v_f8  = vmm_single_mtp    ? eng->vmm_mtp_kv_v.ptr<uint8_t>() : (eng->d_state_buf + o_mtp_kv_v);
      eng->d_mtp_kv_ks_f8 = vmm_single_mtp_sc ? eng->vmm_mtp_kv_ks.ptr<float>()  : ptr_f(o_mtp_kv_ks);
      eng->d_mtp_kv_vs_f8 = vmm_single_mtp_sc ? eng->vmm_mtp_kv_vs.ptr<float>()  : ptr_f(o_mtp_kv_vs);
    } else if (eng->use_fp16_kv) {
      eng->d_mtp_kv_k_h = reinterpret_cast<__half*>(eng->d_state_buf + o_mtp_kv_k);
      eng->d_mtp_kv_v_h = reinterpret_cast<__half*>(eng->d_state_buf + o_mtp_kv_v);
    } else {
      eng->d_mtp_kv_k = ptr_f(o_mtp_kv_k); eng->d_mtp_kv_v = ptr_f(o_mtp_kv_v);
    }
    eng->d_mtp_rin = ptr_f(o_mtp_rin);
    eng->d_mtp_rin_hist = (o_mtp_rin_hist > 0) ? ptr_f(o_mtp_rin_hist) : nullptr;
    eng->d_mtp_en = ptr_f(o_mtp_en); eng->d_mtp_e2 = ptr_f(o_mtp_e2);
    eng->d_mtp_hn = ptr_f(o_mtp_hn); eng->d_mtp_h2 = ptr_f(o_mtp_h2); eng->d_mtp_r = ptr_f(o_mtp_r);
    eng->q_mtp_en = bind_q8_1(qo_mtp_en); eng->q_mtp_hn = bind_q8_1(qo_mtp_hn);
    eng->nv_mtp_en = bind_nvfp4(nvo_mtp_en); eng->nv_mtp_hn = bind_nvfp4(nvo_mtp_hn);
    eng->d_mtp_toks = reinterpret_cast<int32_t*>(ptr_f(o_mtp_toks));
    eng->d_mtp_pos = reinterpret_cast<int32_t*>(ptr_f(o_mtp_pos));
    eng->d_mtp_draft_tok = reinterpret_cast<int32_t*>(ptr_f(o_mtp_dtok));
    eng->d_mtp_draft_tok2 = reinterpret_cast<int32_t*>(ptr_f(o_mtp_dtok2));
    eng->d_mtp_draft_buf = reinterpret_cast<int32_t*>(ptr_f(o_mtp_dbuf));
    eng->d_mtp_draft_prob = ptr_f(o_mtp_dprob);
    eng->d_mtp_r0_bak = ptr_f(o_mtp_r0_bak);
  }
  if (eng->has_mtp || cfg.suffix_lookup) {
    eng->d_gdn_S_bak = reinterpret_cast<__nv_bfloat16*>(eng->d_state_buf + o_gdn_S_bak); eng->d_gdn_conv_bak = ptr_f(o_gdn_conv_bak);
    eng->d_ple_conv_bak = ptr_f(o_ple_conv_bak); eng->d_ver_ple_normc = ptr_f(o_ver_ple);
    eng->d_ver_qkv = ptr_f(o_ver_qkv); eng->d_ver_qkv_act = ptr_f(o_ver_qkv_act);
    eng->d_ver_beta = ptr_f(o_ver_beta); eng->d_ver_alpha = ptr_f(o_ver_alpha);
  }
  // Wave V14: Resolve Layer-43 MTP QSA Guide + default Union-Cap budget for W3-QAD + allocate small V14 scratch buffers!
  if (eng->mtp_qsa_guide_layer < 0 || eng->mtp_qsa_guide_layer >= cfg.n_layers ||
      !eng->layers[static_cast<size_t>(eng->mtp_qsa_guide_layer)].is_full) {
    int32_t gl = cfg.n_layers - 1;
    if (cfg.n_layers >= 5 && eng->layers[static_cast<size_t>(cfg.n_layers - 5)].is_full) {
      gl = cfg.n_layers - 5;  // Layer 43 on 48-layer Qwen3.8 (second-to-last full-attn layer!)
    }
    eng->mtp_qsa_guide_layer = gl;
  }
  const bool union_cap_explicit =
      (strata_env_str("STRATA_MOE_UNION_CAP", nullptr) != nullptr) ||
      (strata_env_str("STRATA_MOE_UNION_BUDGET", nullptr) != nullptr);
  if (eng->has_w3 && !union_cap_explicit && eng->moe_union_cap_per_req == 0) {
    eng->moe_union_cap_per_req = 18;
    eng->moe_union_cap_max = 64;
  }
  if (eng->has_w3) {
    const size_t xq_b = align256(static_cast<size_t>(MB) * static_cast<size_t>(H));
    const size_t xs_b = align256(static_cast<size_t>(MB) * static_cast<size_t>(H >> 5) * sizeof(float));
    const size_t hq_b = align256(static_cast<size_t>(MB) * static_cast<size_t>(cfg.n_experts_used) * static_cast<size_t>(cfg.moe_inter));
    const size_t hs_b = align256(static_cast<size_t>(MB) * static_cast<size_t>(cfg.n_experts_used) * static_cast<size_t>(cfg.moe_inter >> 5) * sizeof(float));
    CUDA_CHECK(cudaMalloc(&eng->d_w3_moe_scratch, xq_b + xs_b + hq_b + hs_b));
    CUDA_CHECK(cudaMalloc(&eng->d_w3_scratch_s2, 8ULL << 20));
    eng->d_w3_xq = eng->d_w3_moe_scratch;
    eng->d_w3_xs = reinterpret_cast<float*>(eng->d_w3_moe_scratch + xq_b);
    eng->d_w3_hq = eng->d_w3_moe_scratch + xq_b + xs_b;
    eng->d_w3_hs = reinterpret_cast<float*>(eng->d_w3_moe_scratch + xq_b + xs_b + hq_b);
#ifdef STRATA_HIP_AMD
    const int32_t hip_pf_m = strata::w3_fp4_prefill_mode();
    const char* hip_pf_s = (hip_pf_m == 2) ? "hybrid_moe_i4h" : ((hip_pf_m == 1) ? "full_w3_i4h" : "exact_f16_wmma");
    fprintf(stderr, "[STRATA-V14-W3] Native gfx1151 RDNA 3.5 W3-QAD active (prefill=%s(%d), decode=f16_sk+sdot4_i8, moe_scratch=%.1f MiB, union_budget=%d:%d keep=%d beta=%.2f, qsa_guide=L%d min_ctx=%d local=%d)\n",
            hip_pf_s, hip_pf_m,
            static_cast<double>(xq_b + xs_b + hq_b + hs_b) / (1024.0 * 1024.0),
            eng->moe_union_cap_per_req, eng->moe_union_cap_max, eng->moe_union_keep, eng->moe_union_beta,
            eng->mtp_qsa_guide_layer, eng->mtp_qsa_min_ctx, eng->mtp_qsa_local_win);
#else
    const int32_t fp4_pf_m = eng->has_blackwell_fp4_tc ? strata::w3_fp4_prefill_mode() : 0;
    const char* fp4_pf_s = (fp4_pf_m == 2) ? "hybrid" : ((fp4_pf_m == 1) ? "full" : "exact_fp8");
    fprintf(stderr, "[STRATA-V14-W3] Native sm_121a W3-QAD active (fp4_prefill=%s(%d), moe_scratch=%.1f MiB, union_budget=%d:%d keep=%d beta=%.2f, qsa_guide=L%d min_ctx=%d local=%d)\n",
            fp4_pf_s, fp4_pf_m,
            static_cast<double>(xq_b + xs_b + hq_b + hs_b) / (1024.0 * 1024.0),
            eng->moe_union_cap_per_req, eng->moe_union_cap_max, eng->moe_union_keep, eng->moe_union_beta,
            eng->mtp_qsa_guide_layer, eng->mtp_qsa_min_ctx, eng->mtp_qsa_local_win);
#endif
  }
  // Tiny V14 Union-Cap + W2 Top-16 Rescore + Device-Side Sampled/Fast Spec Verify buffers (< 150 KB total!)
  CUDA_CHECK(cudaMalloc(&eng->d_union_cand_ids, static_cast<size_t>(kMaxBatchVerM) * Qwen38Engine::kUnionCandC * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&eng->d_union_cand_p, static_cast<size_t>(kMaxBatchVerM) * Qwen38Engine::kUnionCandC * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&eng->d_union_top10_sum, static_cast<size_t>(kMaxBatchVerM) * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&eng->d_w2_s1_val, static_cast<size_t>(kMaxBatchSlots) * 256 * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&eng->d_w2_s1_idx, static_cast<size_t>(kMaxBatchSlots) * 256 * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&eng->d_w2_top16_ids, static_cast<size_t>(kMaxBatchSlots) * 16 * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&eng->d_w2_top16_logits, static_cast<size_t>(kMaxBatchSlots) * 16 * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&eng->d_mtp_q_ids_chain, static_cast<size_t>(kMaxBatchDraftK) * kMaxBatchSlots * 16 * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&eng->d_mtp_q_probs_chain, static_cast<size_t>(kMaxBatchDraftK) * kMaxBatchSlots * 16 * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&eng->d_mtp_draft_q_chain, static_cast<size_t>(kMaxBatchDraftK) * kMaxBatchSlots * sizeof(float)));
  // [W6-A] Fixed-address per-slot DynCtx buffers (allocated once -> 100% CUDA-graph safe, ~520 KiB VRAM)
  CUDA_CHECK(cudaMalloc(&eng->d_df2_dyn_ctx_ids, static_cast<size_t>(Qwen38Engine::kDf2DynSlots) * kDf2DynCtxMax * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&eng->d_df2_dyn_ctx_cnt, static_cast<size_t>(Qwen38Engine::kDf2DynSlots) * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&eng->d_df2_dyn_ctx_cursor, static_cast<size_t>(Qwen38Engine::kDf2DynSlots) * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&eng->d_df2_dyn_ctx_stage, static_cast<size_t>(Qwen38Engine::kDf2DynSlots) * kDf2DynCtxMax * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&eng->d_df2_dyn_ctx_stage_cnt, static_cast<size_t>(kMaxBatchSlots) * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&eng->d_df2_dyn_ctx_stage_sid, static_cast<size_t>(kMaxBatchSlots) * sizeof(int32_t)));
  CUDA_CHECK(cudaMemset(eng->d_df2_dyn_ctx_cnt, 0, static_cast<size_t>(Qwen38Engine::kDf2DynSlots) * sizeof(int32_t)));
  CUDA_CHECK(cudaMemset(eng->d_df2_dyn_ctx_cursor, 0, static_cast<size_t>(Qwen38Engine::kDf2DynSlots) * sizeof(int32_t)));
  CUDA_CHECK(cudaMallocHost(&eng->h_df2_dyn_ctx_ids_pinned, static_cast<size_t>(Qwen38Engine::kDf2DynSlots) * kDf2DynCtxMax * sizeof(int32_t)));
  CUDA_CHECK(cudaMallocHost(&eng->h_df2_dyn_ctx_meta_pinned, static_cast<size_t>(Qwen38Engine::kDf2DynSlots) * 2 * sizeof(int32_t)));
  CUDA_CHECK(cudaMallocHost(&eng->h_df2_dyn_ctx_append_pinned, static_cast<size_t>(kMaxBatchSlots) * kMaxVerifyM * sizeof(int32_t)));
  CUDA_CHECK(cudaMallocHost(&eng->h_df2_dyn_ctx_append_cnt_pinned, static_cast<size_t>(kMaxBatchSlots) * sizeof(int32_t)));
  CUDA_CHECK(cudaMallocHost(&eng->h_df2_dyn_ctx_append_sid_pinned, static_cast<size_t>(kMaxBatchSlots) * sizeof(int32_t)));
  CUDA_CHECK(cudaMallocHost(&eng->h_df2_dyn_ctx_anc_pinned, static_cast<size_t>(kMaxBatchSlots) * sizeof(int32_t)));
  CUDA_CHECK(cudaMallocHost(&eng->h_df2_dyn_ctx_anc_sid_pinned, static_cast<size_t>(kMaxBatchSlots) * sizeof(int32_t)));
  eng->df2.set_dyn_ctx_ptrs(eng->d_df2_dyn_ctx_ids, eng->d_df2_dyn_ctx_cnt,
                            Qwen38Engine::kDf2DynSlots, Qwen38Engine::kDf2SingleDynSlot);
  // [W7-A] Fixed-address per-slot GPU suffix history ring (100% CUDA-graph safe, ~1.06 MiB VRAM, strictly per-request)
  CUDA_CHECK(cudaMalloc(&eng->d_sdl_hist_toks, static_cast<size_t>(Qwen38Engine::kDf2DynSlots) * kSdlHistCap * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&eng->d_sdl_hist_len,  static_cast<size_t>(Qwen38Engine::kDf2DynSlots) * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&eng->d_sdl_hist_stage, static_cast<size_t>(kSdlHistCap) * sizeof(int32_t)));
  CUDA_CHECK(cudaMemset(eng->d_sdl_hist_len, 0, static_cast<size_t>(Qwen38Engine::kDf2DynSlots) * sizeof(int32_t)));
  CUDA_CHECK(cudaMallocHost(&eng->h_sdl_hist_toks_pinned, static_cast<size_t>(Qwen38Engine::kDf2DynSlots) * kSdlHistCap * sizeof(int32_t)));
  CUDA_CHECK(cudaMallocHost(&eng->h_sdl_hist_len_pinned,  static_cast<size_t>(Qwen38Engine::kDf2DynSlots) * sizeof(int32_t)));
  CUDA_CHECK(cudaMallocHost(&eng->h_sdl_hist_step_pinned, static_cast<size_t>(kMaxBatchSlots) * Qwen38Engine::kSdlHistStepStride * sizeof(int32_t)));
  eng->df2.set_sdl_hist_ptrs(eng->d_sdl_hist_toks, eng->d_sdl_hist_len, Qwen38Engine::kDf2DynSlots);  // [W8-B]
  CUDA_CHECK(cudaMalloc(&eng->d_slot_spec_params, static_cast<size_t>(kMaxBatchSlots) * sizeof(SlotSpecParams)));
  CUDA_CHECK(cudaMalloc(&eng->d_ver_row_draft_tok, static_cast<size_t>(kMaxBatchVerM) * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&eng->d_ver_row_draft_q, static_cast<size_t>(kMaxBatchVerM) * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&eng->d_ver_row_q_ids, static_cast<size_t>(kMaxBatchVerM) * kSpecMaxQSupport * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&eng->d_ver_row_q_probs, static_cast<size_t>(kMaxBatchVerM) * kSpecMaxQSupport * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&eng->d_ver_accepted, static_cast<size_t>(kMaxBatchVerM) * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&eng->d_ver_corr_tok, static_cast<size_t>(kMaxBatchVerM) * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&eng->d_ver_noeos_tok, static_cast<size_t>(kMaxBatchVerM) * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&eng->d_ver_p_ids, static_cast<size_t>(kMaxBatchVerM) * 128 * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&eng->d_ver_p_probs, static_cast<size_t>(kMaxBatchVerM) * 128 * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&eng->d_ver_p_nkeep, static_cast<size_t>(kMaxBatchVerM) * sizeof(int32_t)));
  constexpr size_t kFlmPartStride = (static_cast<size_t>(kFusedLmCtas) > static_cast<size_t>(kSpecSplitV))
      ? static_cast<size_t>(kFusedLmCtas) : static_cast<size_t>(kSpecSplitV);
  CUDA_CHECK(cudaMalloc(&eng->d_flm_val,    static_cast<size_t>(kMaxBatchVerM) * kFlmPartStride * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&eng->d_flm_val2,   static_cast<size_t>(kMaxBatchVerM) * kFlmPartStride * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&eng->d_flm_idx,    static_cast<size_t>(kMaxBatchVerM) * kFlmPartStride * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&eng->d_flm_ne_val, static_cast<size_t>(kMaxBatchVerM) * kFlmPartStride * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&eng->d_flm_ne_idx, static_cast<size_t>(kMaxBatchVerM) * kFlmPartStride * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&eng->d_flm_margin, static_cast<size_t>(kMaxBatchVerM) * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&eng->d_ver_p1_max_l,  static_cast<size_t>(kMaxBatchVerM) * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&eng->d_ver_p1_argmax, static_cast<size_t>(kMaxBatchVerM) * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&eng->d_ver_p1_noeos,  static_cast<size_t>(kMaxBatchVerM) * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&eng->d_ver_p2_part_z,   static_cast<size_t>(kMaxBatchVerM) * kSpecSplitV * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&eng->d_ver_p2_filt_cnt, static_cast<size_t>(kMaxBatchVerM) * sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&eng->d_ver_p2_filt_l,   static_cast<size_t>(kMaxBatchVerM) * kSpecFiltCap * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&eng->d_ver_p2_filt_i,   static_cast<size_t>(kMaxBatchVerM) * kSpecFiltCap * sizeof(int32_t)));
#ifdef STRATA_GPU
  CUDA_CHECK(cudaMalloc(&eng->d_hd_sparsity_tel, sizeof(strata::hyperdrive::HyperdriveSparsityTelemetry)));
  CUDA_CHECK(cudaMemset(eng->d_hd_sparsity_tel, 0, sizeof(strata::hyperdrive::HyperdriveSparsityTelemetry)));
  CUDA_CHECK(eng->hd_spec_rt.init(kMaxBatchVerM, eng->hd_spec_rt.cfg));
  if (eng->loop_cond_ctrl.init() != strata::kLoopCondOk) {
    fprintf(stderr, "[STRATA-LOOP] WARNING: failed to initialize loop_cond_ctrl (conditional graph fallback enabled)\n");
  }
#endif
  CUDA_CHECK(cudaMalloc(&eng->d_tree_alt_ctrl, 2 * sizeof(int32_t)));
  CUDA_CHECK(cudaMallocHost(&eng->h_tree_alt_ctrl_pinned, 2 * sizeof(int32_t)));
  CUDA_CHECK(cudaMallocHost(&eng->h_slot_spec_params, static_cast<size_t>(kMaxBatchSlots) * sizeof(SlotSpecParams)));
  CUDA_CHECK(cudaMallocHost(&eng->h_ver_row_draft_tok, static_cast<size_t>(kMaxBatchVerM) * sizeof(int32_t)));
  CUDA_CHECK(cudaMallocHost(&eng->h_ver_row_draft_q, static_cast<size_t>(kMaxBatchVerM) * sizeof(float)));
  CUDA_CHECK(cudaMallocHost(&eng->h_ver_row_q_ids, static_cast<size_t>(kMaxBatchVerM) * kSpecMaxQSupport * sizeof(int32_t)));
  CUDA_CHECK(cudaMallocHost(&eng->h_ver_row_q_probs, static_cast<size_t>(kMaxBatchVerM) * kSpecMaxQSupport * sizeof(float)));
  CUDA_CHECK(cudaMallocHost(&eng->h_ver_accepted, static_cast<size_t>(kMaxBatchVerM) * sizeof(int32_t)));
  CUDA_CHECK(cudaMallocHost(&eng->h_ver_corr_tok, static_cast<size_t>(kMaxBatchVerM) * sizeof(int32_t)));
  CUDA_CHECK(cudaMallocHost(&eng->h_ver_noeos_tok, static_cast<size_t>(kMaxBatchVerM) * sizeof(int32_t)));
  CUDA_CHECK(cudaMallocHost(&eng->h_ver_p_ids, static_cast<size_t>(kMaxBatchVerM) * 128 * sizeof(int32_t)));
  CUDA_CHECK(cudaMallocHost(&eng->h_ver_p_probs, static_cast<size_t>(kMaxBatchVerM) * 128 * sizeof(float)));
  CUDA_CHECK(cudaMallocHost(&eng->h_ver_p_nkeep, static_cast<size_t>(kMaxBatchVerM) * sizeof(int32_t)));
  CUDA_CHECK(cudaMallocHost(&eng->h_mtp_draft_q_pinned, static_cast<size_t>(kMaxBatchDraftK) * kMaxBatchSlots * sizeof(float)));
  CUDA_CHECK(cudaMallocHost(&eng->h_mtp_q_ids_pinned, static_cast<size_t>(kMaxBatchDraftK) * kMaxBatchSlots * 16 * sizeof(int32_t)));
  CUDA_CHECK(cudaMallocHost(&eng->h_mtp_q_probs_pinned, static_cast<size_t>(kMaxBatchDraftK) * kMaxBatchSlots * 16 * sizeof(float)));

  // Unlock 99 KB shared memory carveout so FlashAttention-2 prefill & NVFP4 MMA run max CTAs/SM!
  (void)cudaFuncSetAttribute(k_attn_gqa_flash_prefill_batch, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_attn_gqa_flash_prefill_batch_fp16, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_attn_gqa_flash_prefill_v11_fp16<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kFlashV11SmemBytes);
  (void)cudaFuncSetAttribute(k_attn_gqa_flash_prefill_v11_fp16<false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_attn_gqa_flash_prefill_v11_fp16<false, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, kFlashV11SmemBytes);
  (void)cudaFuncSetAttribute(k_attn_gqa_flash_prefill_v11_fp16<false, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_attn_gqa_flash_prefill_v11_fp16<true,  false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kFlashV11SmemBytes);
  (void)cudaFuncSetAttribute(k_attn_gqa_flash_prefill_v11_fp16<true,  false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_attn_gqa_flash_prefill_v11_fp16<true,  true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, kFlashV11SmemBytes);
  (void)cudaFuncSetAttribute(k_attn_gqa_flash_prefill_v11_fp16<true,  true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_attn_gqa_flash_prefill_v11_fp16<2,     false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kFlashV11SmemBytes);
  (void)cudaFuncSetAttribute(k_attn_gqa_flash_prefill_v11_fp16<2,     false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_attn_gqa_flash_prefill_v11_fp16<2,     true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, kFlashV11SmemBytes);
  (void)cudaFuncSetAttribute(k_attn_gqa_flash_prefill_v11_fp16<2,     true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_attn_gqa_flash_prefill_fp8_tc<false, false>,    cudaFuncAttributeMaxDynamicSharedMemorySize, kFp8FlashV3SmemBytes);
  (void)cudaFuncSetAttribute(k_attn_gqa_flash_prefill_fp8_tc<false, false>,    cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_attn_gqa_flash_prefill_fp8_tc<true,  false>,    cudaFuncAttributeMaxDynamicSharedMemorySize, kFp8FlashV3SmemBytes);
  (void)cudaFuncSetAttribute(k_attn_gqa_flash_prefill_fp8_tc<true,  false>,    cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_attn_gqa_flash_prefill_fp8_tc<false, true>,     cudaFuncAttributeMaxDynamicSharedMemorySize, kFp8FlashV3SmemBytes);
  (void)cudaFuncSetAttribute(k_attn_gqa_flash_prefill_fp8_tc<false, true>,     cudaFuncAttributePreferredSharedMemoryCarveout, 100);
#ifndef STRATA_HIP_AMD
  strata_router_p5_coop_r4_init_smem();
#endif
  (void)cudaFuncSetAttribute(k_attn_gqa_flash_prefill_fp8_tc<true,  true>,     cudaFuncAttributeMaxDynamicSharedMemorySize, kFp8FlashV3SmemBytes);
  (void)cudaFuncSetAttribute(k_attn_gqa_flash_prefill_fp8_tc<true,  true>,     cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_attn_gqa_qsa_union8_flash_prefill_fp8_tc,      cudaFuncAttributeMaxDynamicSharedMemorySize, kQsaUnion8Fp8SmemBytes);
  (void)cudaFuncSetAttribute(k_attn_gqa_qsa_union8_flash_prefill_fp8_tc,      cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_attn_gqa_qsa_grp_flash_prefill_fp8_tc<10, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kQsaGrp10Fp8SmemBytes);
  (void)cudaFuncSetAttribute(k_attn_gqa_qsa_grp_flash_prefill_fp8_tc<10, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_attn_gqa_qsa_grp_flash_prefill_fp8_tc<10, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, kQsaGrp10Fp8SmemBytes);
  (void)cudaFuncSetAttribute(k_attn_gqa_qsa_grp_flash_prefill_fp8_tc<10, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_qsa_topk_grp_from_u16_fp16<10, false>,          cudaFuncAttributeMaxDynamicSharedMemorySize, kQsaTopkSmemBytes);
  (void)cudaFuncSetAttribute(k_qsa_topk_grp_from_u16_fp16<10, false>,          cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_qsa_topk_grp_from_u16_fp16<10, true>,           cudaFuncAttributeMaxDynamicSharedMemorySize, kQsaTopkSmemBytes);
  (void)cudaFuncSetAttribute(k_qsa_topk_grp_from_u16_fp16<10, true>,           cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_qsa_topk_grp_from_u16_fp16<16, false>,         cudaFuncAttributeMaxDynamicSharedMemorySize, kQsaTopkSmemBytes);
  (void)cudaFuncSetAttribute(k_qsa_topk_grp_from_u16_fp16<16, false>,         cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_qsa_topk_grp_from_u16_fp16<16, true>,          cudaFuncAttributeMaxDynamicSharedMemorySize, kQsaTopkSmemBytes);
  (void)cudaFuncSetAttribute(k_qsa_topk_grp_from_u16_fp16<16, true>,          cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_hc_up_gate_collapse_fp8_prefill<0, false>,     cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_hc_up_gate_collapse_fp8_prefill<0, true>,      cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_hc_up_gate_collapse_fp8_prefill<1, false>,     cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_hc_up_gate_collapse_fp8_prefill<1, true>,      cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_hc_up_gate_collapse_fp8_prefill<2, false>,       cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_hc_up_gate_collapse_fp8_prefill<2, true>,        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_hc_up_gate_collapse_fp8_prefill<0, false, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_hc_up_gate_collapse_fp8_prefill<0, true,  true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_hc_up_gate_collapse_fp8_prefill<1, false, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_hc_up_gate_collapse_fp8_prefill<1, true,  true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_gdn_wy64_state_scan, cudaFuncAttributeMaxDynamicSharedMemorySize, kStWy64ScanSmem);
  (void)cudaFuncSetAttribute(k_gdn_wy64_state_scan, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
#ifdef STRATA_GPU
  strata::gdn_tc_wy::preconfigure_gdn_tc_wy_smem();
#endif
  (void)cudaFuncSetAttribute(k_attn_gqa_qsa_flash_prefill_fp16, cudaFuncAttributeMaxDynamicSharedMemorySize, kQsaFlashSmemBytes);
  (void)cudaFuncSetAttribute(k_attn_gqa_qsa_flash_prefill_fp16, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_attn_gqa_qsa_union4_flash_prefill_fp16<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kQsaUnion4SmemBytes);
  (void)cudaFuncSetAttribute(k_attn_gqa_qsa_union4_flash_prefill_fp16<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_attn_gqa_qsa_union4_flash_prefill_fp16<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, kQsaUnion4SmemBytes);
  (void)cudaFuncSetAttribute(k_attn_gqa_qsa_union4_flash_prefill_fp16<true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_qsa_score_prefill_tc_fp16_q64<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kQsaScore64SmemBytes);
  (void)cudaFuncSetAttribute(k_qsa_score_prefill_tc_fp16_q64<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_qsa_score_prefill_tc_fp16_q64<true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, kQsaScore64SmemBytes);
  (void)cudaFuncSetAttribute(k_qsa_score_prefill_tc_fp16_q64<true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
#ifndef STRATA_HIP_AMD
  // [LANE-D] Register opt-in FP8 blk_k Tensor-Core prefill QSA scorer opt-in SMEM
  (void)cudaFuncSetAttribute(k_qsa_score_prefill_tc_fp8_q64<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kQsaScore64SmemBytes);
  (void)cudaFuncSetAttribute(k_qsa_score_prefill_tc_fp8_q64<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_qsa_score_prefill_tc_fp8_q64<true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, kQsaScore64SmemBytes);
  (void)cudaFuncSetAttribute(k_qsa_score_prefill_tc_fp8_q64<true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
#endif
  (void)cudaFuncSetAttribute(k_qsa_topk_from_u16_fp16, cudaFuncAttributeMaxDynamicSharedMemorySize, kQsaTopkSmemBytes);
  (void)cudaFuncSetAttribute(k_qsa_topk_from_u16_fp16, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_qsa_topk_from_u16_batch_seqs_fp16, cudaFuncAttributeMaxDynamicSharedMemorySize, kQsaTopkSmemBytes);
  (void)cudaFuncSetAttribute(k_qsa_topk_from_u16_batch_seqs_fp16, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD)
  (void)cudaFuncSetAttribute(k_photon_coarse_qsa_topk, cudaFuncAttributeMaxDynamicSharedMemorySize, kQsaTopkSmemBytes);
  (void)cudaFuncSetAttribute(k_photon_coarse_qsa_topk, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
#endif
  (void)cudaFuncSetAttribute(k_attn_gqa_qsa_union8_flash_prefill_fp16<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kQsaUnion8SmemBytes);
  (void)cudaFuncSetAttribute(k_attn_gqa_qsa_union8_flash_prefill_fp16<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_attn_gqa_qsa_union8_flash_prefill_fp16<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, kQsaUnion8SmemBytes);
  (void)cudaFuncSetAttribute(k_attn_gqa_qsa_union8_flash_prefill_fp16<true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_attn_gqa_qsa_union8_flash_prefill_fp16<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, kQsaUnion8SmemBytes);
  (void)cudaFuncSetAttribute(k_attn_gqa_qsa_union8_flash_prefill_fp16<2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_moe_gate_up_swiglu_nvfp4_grouped_cp2_small, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_shexp_gu_swiglu_nvfp4_f16_mma_t<2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_shexp_gu_swiglu_nvfp4_f16_mma_t<3>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_shexp_gu_swiglu_nvfp4_f16_mma_t<4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  // [LANE-B] Dense/Shared-Expert Planar-P6 MMA carveout registrations
  (void)cudaFuncSetAttribute(k_shexp_gu_swiglu_nvfp4_f16_mma_t<2, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_shexp_gu_swiglu_nvfp4_f16_mma_t<3, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_shexp_gu_swiglu_nvfp4_f16_mma_t<4, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_gemm_nvfp4_bf16_mma_t<1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_gemm_nvfp4_bf16_mma_t<2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_gemm_nvfp4_bf16_mma_t<3>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_gemm_nvfp4_bf16_mma_t<4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_gemm_nvfp4_bf16_mma_t<1, 8, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_gemm_nvfp4_bf16_mma_t<2, 8, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_gemm_nvfp4_bf16_mma_t<3, 8, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_gemm_nvfp4_bf16_mma_t<4, 8, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_gemm_nvfp4_mma<false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_gemm_nvfp4_mma<false, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_gemm_nvfp4_mma<true,  false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_gemm_nvfp4_mma<true,  true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  // [LANE-B] Planar-P6 dense/dual NVFP4 MMA registrations
  (void)cudaFuncSetAttribute(k_gemm_nvfp4_mma<false, false, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_gemm_nvfp4_mma<false, true,  true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_gemm_nvfp4_mma<true,  false, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_gemm_nvfp4_mma<true,  true,  true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_gemm_dual64_nvfp4_mma<false>,       cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_gemm_dual64_nvfp4_mma<true>,        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_moe_gate_up_swiglu_nvfp4_mma<0, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_moe_gate_up_swiglu_nvfp4_mma<1, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_moe_gate_up_swiglu_nvfp4_mma<2, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_moe_gate_up_swiglu_nvfp4_mma<0, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_moe_gate_up_swiglu_nvfp4_mma<1, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_moe_gate_up_swiglu_nvfp4_mma<2, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_moe_down_proj_nvfp4_mma_slab2<false, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_moe_down_proj_nvfp4_mma_slab2<true,  false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_moe_down_proj_nvfp4_mma_slab2<false, true,  false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_moe_down_proj_nvfp4_mma_slab2<true,  true,  false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_moe_down_proj_nvfp4_mma_slab2<false, false, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_moe_down_proj_nvfp4_mma_slab2<true,  false, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_moe_down_proj_nvfp4_mma_slab2<false, true,  true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_moe_down_proj_nvfp4_mma_slab2<true,  true,  true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  // [LANE-B] Planar-P6 dual/shexp FP16-input & small-batch MMA registrations
  (void)cudaFuncSetAttribute(k_gemm_dual_nvfp4_f16_mma<false>,       cudaFuncAttributePreferredSharedMemoryCarveout, 100);
#if !defined(STRATA_HIP_AMD) && defined(STRATA_HAS_B32_MOE_TC) && STRATA_HAS_B32_MOE_TC
  // [V15.3] Register 100% SMEM carveout for direct B32 r32/s128 MoE kernels (4 CTAs/SM = 90.9 KB, 3 CTAs/SM = 86.7 KB).
  (void)cudaFuncSetAttribute(k_b32_moe_gu_p6_tc_r32<false, false>,         cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_b32_moe_gu_p6_tc_r32<true,  false>,         cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_b32_moe_gu_p6_tc_r32<false, true>,          cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_b32_moe_gu_p6_tc_r32<true,  true>,          cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_b32_moe_gu_p6_tc_r32_m16<false, false>,     cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_b32_moe_gu_p6_tc_r32_m16<true,  false>,     cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_b32_moe_gu_p6_tc_r32_m16<false, true>,      cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_b32_moe_gu_p6_tc_r32_m16<true,  true>,      cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_b32_moe_gu_raw_tc_r32,                      cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_b32_moe_down_p6_tc_s128<false, false, false>,     cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_b32_moe_down_p6_tc_s128<true,  false, false>,     cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_b32_moe_down_p6_tc_s128<false, true,  false>,     cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_b32_moe_down_p6_tc_s128<true,  true,  false>,     cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_b32_moe_down_p6_tc_s128<false, false, true>,      cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_b32_moe_down_p6_tc_s128<true,  false, true>,      cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_b32_moe_down_p6_tc_s128<false, true,  true>,      cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_b32_moe_down_p6_tc_s128<true,  true,  true>,      cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_b32_moe_down_p6_tc_s128_m16<false, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_b32_moe_down_p6_tc_s128_m16<true,  false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_b32_moe_down_p6_tc_s128_m16<false, true,  false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_b32_moe_down_p6_tc_s128_m16<true,  true,  false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_b32_moe_down_p6_tc_s128_m16<false, false, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_b32_moe_down_p6_tc_s128_m16<true,  false, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_b32_moe_down_p6_tc_s128_m16<false, true,  true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_b32_moe_down_p6_tc_s128_m16<true,  true,  true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
#endif
  (void)cudaFuncSetAttribute(k_gemm_dual_nvfp4_f16_mma<true>,        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_shexp_gu_swiglu_nvfp4_f16_mma<false>,       cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_shexp_gu_swiglu_nvfp4_f16_mma<true>,        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_shexp_gu_swiglu_nvfp4_f16_mma<false, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_shexp_gu_swiglu_nvfp4_f16_mma<true,  true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_shexp_gu_swiglu_nvfp4_mma_small<2>,         cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_shexp_gu_swiglu_nvfp4_mma_small<3>,         cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_shexp_gu_swiglu_nvfp4_mma_small<4>,         cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_shexp_gu_swiglu_nvfp4_mma_small<2, true>,   cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_shexp_gu_swiglu_nvfp4_mma_small<3, true>,   cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_shexp_gu_swiglu_nvfp4_mma_small<4, true>,   cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_moe_down_proj_nvfp4_mma<false, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_moe_down_proj_nvfp4_mma<true,  false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_moe_down_proj_nvfp4_mma<false, true,  false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_moe_down_proj_nvfp4_mma<true,  true,  false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_moe_down_proj_nvfp4_mma<false, false, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_moe_down_proj_nvfp4_mma<true,  false, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_moe_down_proj_nvfp4_mma<false, true,  true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_moe_down_proj_nvfp4_mma<true,  true,  true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_gdn_recurrence_tc_smem32_f16<true>,    cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_gdn_recurrence_norm_gate_nvfp4_512<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kGdnFused512SmemBytes);
  (void)cudaFuncSetAttribute(k_gdn_recurrence_norm_gate_nvfp4_512<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_gdn_recurrence_norm_gate_nvfp4_512<true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, kGdnFused512SmemBytes);
  (void)cudaFuncSetAttribute(k_gdn_recurrence_norm_gate_nvfp4_512<true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_moe_gate_up_swiglu_nvfp4_f16_mma<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_moe_gate_up_swiglu_nvfp4_f16_mma<true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_moe_down_proj_nvfp4_f16_mma<false>,      cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_moe_down_proj_nvfp4_f16_mma<true>,       cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_moe_gate_up_swiglu_nvfp4_grouped_cp2_direct<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_moe_gate_up_swiglu_nvfp4_grouped_cp2_direct<true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_moe_down_proj_nvfp4_grouped_cp2_direct<false>,      cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_moe_down_proj_nvfp4_grouped_cp2_direct<true>,       cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_hc_down_inject_silu_q8p_mma_r16_t<1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_hc_down_inject_silu_q8p_mma_r16_t<2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_hc_down_inject_silu_q8p_mma_r16_t<3>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_hc_down_inject_silu_q8p_mma_r16_t<4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_hc_down_inject_silu_q8p_s8_mma_r16_t<1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_hc_down_inject_silu_q8p_s8_mma_r16_t<2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_hc_down_inject_silu_q8p_s8_mma_r16_t<3>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_hc_down_inject_silu_q8p_s8_mma_r16_t<4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_hc_down_inject_silu_q8p_mma_r64_t<4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_hc_down_inject_silu_q8p_mma_r64_t<8>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_hc_up_gate_collapse_q8p_mma_t<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, 32768);
  (void)cudaFuncSetAttribute(k_hc_up_gate_collapse_q8p_mma_t<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, 32768);
  (void)cudaFuncSetAttribute(k_hc_up_gate_collapse_q8p_mma_t<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, 32768);
  (void)cudaFuncSetAttribute(k_hc_up_gate_collapse_q8p_mma_t<2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_hc_up_gate_collapse_q8p_mma_t<3>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_hc_up_gate_collapse_q8p_mma_t<4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_hc_up_gate_collapse_q8p_s8_mma_t<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, 32768);
  (void)cudaFuncSetAttribute(k_hc_up_gate_collapse_q8p_s8_mma_t<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, 32768);
  (void)cudaFuncSetAttribute(k_hc_up_gate_collapse_q8p_s8_mma_t<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, 32768);
  (void)cudaFuncSetAttribute(k_hc_up_gate_collapse_q8p_s8_mma_t<2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_hc_up_gate_collapse_q8p_s8_mma_t<3>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_hc_up_gate_collapse_q8p_s8_mma_t<4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
#ifndef STRATA_HIP_AMD
  // V14-P1/P3 (V14.1 BM=8 carveout 65->50): splitk_f32l1 uses sm_80+ TC SMEM
  // (BM=4: 9,680 B -> 37.8 KiB@4, BM=8: 14,864 B -> 58.1 KiB@4 in 64 KiB SMEM + 64 KiB L1D, BM=16: 21,136 B -> 82.6 KiB@4 -> 1 wave on 170 SMs).
  (void)cudaFuncSetAttribute(k_m9_hc_down_q8p_splitk_f32l1<4,  false>, cudaFuncAttributePreferredSharedMemoryCarveout, 50);
  (void)cudaFuncSetAttribute(k_m9_hc_down_q8p_splitk_f32l1<4,  true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 50);
  (void)cudaFuncSetAttribute(k_m9_hc_down_q8p_splitk_f32l1<8,  false>, cudaFuncAttributePreferredSharedMemoryCarveout, 50);
  (void)cudaFuncSetAttribute(k_m9_hc_down_q8p_splitk_f32l1<8,  true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 50);
  (void)cudaFuncSetAttribute(k_m9_hc_down_q8p_splitk_f32l1<16, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_m9_hc_down_q8p_splitk_f32l1<16, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  // hc_up soa_tc static SMEM: BM=4: 6976 B (6 CTAs=42 KiB), BM=8: 9344 B (6 CTAs=55.5 KiB), BM=16: 14080 B (4 CTAs=55 KiB -> 1 wave on 170 SMs).
  // Carveout 50 targets 64 KiB SMEM / 64 KiB L1D on sm_120a so all 3 fit target wave/occupancy while keeping 32 KiB tbl.direct + xn_ptr warm in L1D.
  (void)cudaFuncSetAttribute(k_m9_hc_up_q8p_soa_tc<4,  true, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 50);
  (void)cudaFuncSetAttribute(k_m9_hc_up_q8p_soa_tc<4,  true, false, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 50);
  (void)cudaFuncSetAttribute(k_m9_hc_up_q8p_soa_tc<4,  true, true,  false>, cudaFuncAttributePreferredSharedMemoryCarveout, 50);
  (void)cudaFuncSetAttribute(k_m9_hc_up_q8p_soa_tc<4,  true, true,  true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 50);
  (void)cudaFuncSetAttribute(k_m9_hc_up_q8p_soa_tc<8,  true, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 50);
  (void)cudaFuncSetAttribute(k_m9_hc_up_q8p_soa_tc<8,  true, false, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 50);
  (void)cudaFuncSetAttribute(k_m9_hc_up_q8p_soa_tc<8,  true, true,  false>, cudaFuncAttributePreferredSharedMemoryCarveout, 50);
  (void)cudaFuncSetAttribute(k_m9_hc_up_q8p_soa_tc<8,  true, true,  true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 50);
  (void)cudaFuncSetAttribute(k_m9_hc_up_q8p_soa_tc<16, true, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 50);
  (void)cudaFuncSetAttribute(k_m9_hc_up_q8p_soa_tc<16, true, false, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 50);
  (void)cudaFuncSetAttribute(k_m9_hc_up_q8p_soa_tc<16, true, true,  false>, cudaFuncAttributePreferredSharedMemoryCarveout, 50);
  (void)cudaFuncSetAttribute(k_m9_hc_up_q8p_soa_tc<16, true, true,  true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 50);
#endif
  // V12.5e 2-CTA/SM SMEM Carveout=100 for 41.9 KB 128x128 NVFP4 GEMM & 34.9 KB SMEM-Spline 64d HC_UP!
  (void)cudaFuncSetAttribute(k_gemm_nvfp4_128x128<false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_gemm_nvfp4_128x128<false, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_gemm_nvfp4_128x128<true,  false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_gemm_nvfp4_128x128<true,  true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  // [LANE-B] Planar-P6 128x128 NVFP4 GEMM registrations
  (void)cudaFuncSetAttribute(k_gemm_nvfp4_128x128<false, false, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_gemm_nvfp4_128x128<false, true,  true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_gemm_nvfp4_128x128<true,  false, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_gemm_nvfp4_128x128<true,  true,  true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_hc_up_gate_collapse_q8p_s8_prefill<0, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_hc_up_gate_collapse_q8p_s8_prefill<0, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_hc_up_gate_collapse_q8p_s8_prefill<1, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_hc_up_gate_collapse_q8p_s8_prefill<1, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_hc_up_gate_collapse_q8p_s8_prefill<2, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_hc_up_gate_collapse_q8p_s8_prefill<2, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_gemm_nvfp4_mma_small<1, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_gemm_nvfp4_mma_small<2, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_gemm_nvfp4_mma_small<3, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_gemm_nvfp4_mma_small<4, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_gemm_nvfp4_mma_small<1, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_gemm_nvfp4_mma_small<2, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_gemm_nvfp4_mma_small<3, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_gemm_nvfp4_mma_small<4, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_gemm_nvfp4_mma_small<1, 8>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_gemm_nvfp4_mma_small<2, 8>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_gemm_nvfp4_mma_small<3, 8>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_gemm_nvfp4_mma_small<4, 8>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  // [LANE-B] Planar-P6 small-batch NVFP4 MMA registrations
  (void)cudaFuncSetAttribute(k_gemm_nvfp4_mma_small<1, 2, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_gemm_nvfp4_mma_small<2, 2, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_gemm_nvfp4_mma_small<3, 2, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_gemm_nvfp4_mma_small<4, 2, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_gemm_nvfp4_mma_small<1, 4, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_gemm_nvfp4_mma_small<2, 4, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_gemm_nvfp4_mma_small<3, 4, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_gemm_nvfp4_mma_small<4, 4, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_gemm_nvfp4_mma_small<1, 8, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_gemm_nvfp4_mma_small<2, 8, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_gemm_nvfp4_mma_small<3, 8, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_gemm_nvfp4_mma_small<4, 8, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  // V9.3 2-Stage cp.async.cg.L2::256B high-bandwidth kernels (95-100% STREAM M=1 & 85%+ STREAM M=2..5!)
  (void)cudaFuncSetAttribute(k_hc_up_gate_collapse_q8p_cp2<1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_hc_up_gate_collapse_q8p_cp2<2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_hc_up_gate_collapse_q8p_cp2<3>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_hc_up_gate_collapse_q8p_cp2<4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_hc_up_gate_collapse_q8p_cp2<5>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  (void)cudaFuncSetAttribute(k_hc_up_gate_collapse_q8p_cp2<8>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  auto set_v9_dyn = [](const void* fn, int smem_bytes) {
    (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    if (smem_bytes > 0) (void)cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
  };
  set_v9_dyn((const void*)k_gemm_nvfp4_cp2_2560<1>, 0);
  set_v9_dyn((const void*)k_gemm_nvfp4_cp2_2560<2>, 2 * 8 * 1456 + 2 * 5 * 16 * 33 * 4);
  set_v9_dyn((const void*)k_gemm_nvfp4_cp2_2560<3>, 2 * 8 * 1456 + 3 * 5 * 16 * 33 * 4);
  set_v9_dyn((const void*)k_gemm_nvfp4_cp2_2560<4>, 2 * 8 * 1456 + 4 * 5 * 16 * 33 * 4);
  set_v9_dyn((const void*)k_gemm_nvfp4_cp2_2560<5>, 2 * 8 * 1456 + 5 * 5 * 16 * 33 * 4);
  // [LANE-B] Planar-P6 cp2_2560 (cols=2560) & dual_cp2_2560 dynamic SMEM registrations
  set_v9_dyn((const void*)k_gemm_nvfp4_cp2_2560<1, 1456, 5, true>, 0);
  set_v9_dyn((const void*)k_gemm_nvfp4_cp2_2560<2, 1456, 5, true>, 2 * 8 * 1456 + 2 * 5 * 16 * 33 * 4);
  set_v9_dyn((const void*)k_gemm_nvfp4_cp2_2560<3, 1456, 5, true>, 2 * 8 * 1456 + 3 * 5 * 16 * 33 * 4);
  set_v9_dyn((const void*)k_gemm_nvfp4_cp2_2560<4, 1456, 5, true>, 2 * 8 * 1456 + 4 * 5 * 16 * 33 * 4);
  set_v9_dyn((const void*)k_gemm_nvfp4_cp2_2560<5, 1456, 5, true>, 2 * 8 * 1456 + 5 * 5 * 16 * 33 * 4);
  set_v9_dyn((const void*)k_gemm_dual_nvfp4_cp2_2560<1>, 0);
  set_v9_dyn((const void*)k_gemm_dual_nvfp4_cp2_2560<2>, 2 * 8 * 1456 + 2 * 5 * 16 * 33 * 4);
  set_v9_dyn((const void*)k_gemm_dual_nvfp4_cp2_2560<3>, 2 * 8 * 1456 + 3 * 5 * 16 * 33 * 4);
  set_v9_dyn((const void*)k_gemm_dual_nvfp4_cp2_2560<4>, 2 * 8 * 1456 + 4 * 5 * 16 * 33 * 4);
  set_v9_dyn((const void*)k_gemm_dual_nvfp4_cp2_2560<5>, 2 * 8 * 1456 + 5 * 5 * 16 * 33 * 4);
  set_v9_dyn((const void*)k_gemm_dual_nvfp4_cp2_2560<1, 1456, 5, true>, 0);
  set_v9_dyn((const void*)k_gemm_dual_nvfp4_cp2_2560<2, 1456, 5, true>, 2 * 8 * 1456 + 2 * 5 * 16 * 33 * 4);
  set_v9_dyn((const void*)k_gemm_dual_nvfp4_cp2_2560<3, 1456, 5, true>, 2 * 8 * 1456 + 3 * 5 * 16 * 33 * 4);
  set_v9_dyn((const void*)k_gemm_dual_nvfp4_cp2_2560<4, 1456, 5, true>, 2 * 8 * 1456 + 4 * 5 * 16 * 33 * 4);
  set_v9_dyn((const void*)k_gemm_dual_nvfp4_cp2_2560<5, 1456, 5, true>, 2 * 8 * 1456 + 5 * 5 * 16 * 33 * 4);
  set_v9_dyn((const void*)k_gemm_nvfp4_cp2_2560<1, 1168, 4>, 0);
  set_v9_dyn((const void*)k_gemm_nvfp4_cp2_2560<2, 1168, 4>, 2 * 8 * 1168 + 2 * 4 * 16 * 33 * 4);
  set_v9_dyn((const void*)k_gemm_nvfp4_cp2_2560<3, 1168, 4>, 2 * 8 * 1168 + 3 * 4 * 16 * 33 * 4);
  set_v9_dyn((const void*)k_gemm_nvfp4_cp2_2560<4, 1168, 4>, 2 * 8 * 1168 + 4 * 4 * 16 * 33 * 4);
  set_v9_dyn((const void*)k_gemm_nvfp4_cp2_2560<5, 1168, 4>, 2 * 8 * 1168 + 5 * 4 * 16 * 33 * 4);
  set_v9_dyn((const void*)k_gemm_nvfp4_cp2_2560<1, 1168, 4, true>, 0);
  set_v9_dyn((const void*)k_gemm_nvfp4_cp2_2560<2, 1168, 4, true>, 2 * 8 * 1168 + 2 * 4 * 16 * 33 * 4);
  set_v9_dyn((const void*)k_gemm_nvfp4_cp2_2560<3, 1168, 4, true>, 2 * 8 * 1168 + 3 * 4 * 16 * 33 * 4);
  set_v9_dyn((const void*)k_gemm_nvfp4_cp2_2560<4, 1168, 4, true>, 2 * 8 * 1168 + 4 * 4 * 16 * 33 * 4);
  set_v9_dyn((const void*)k_gemm_nvfp4_cp2_2560<5, 1168, 4, true>, 2 * 8 * 1168 + 5 * 4 * 16 * 33 * 4);
  set_v9_dyn((const void*)k_gemm_dual_nvfp4_cp2_2560<1, 1168, 4>, 0);
  set_v9_dyn((const void*)k_gemm_dual_nvfp4_cp2_2560<2, 1168, 4>, 2 * 8 * 1168 + 2 * 4 * 16 * 33 * 4);
  set_v9_dyn((const void*)k_gemm_dual_nvfp4_cp2_2560<3, 1168, 4>, 2 * 8 * 1168 + 3 * 4 * 16 * 33 * 4);
  set_v9_dyn((const void*)k_gemm_dual_nvfp4_cp2_2560<4, 1168, 4>, 2 * 8 * 1168 + 4 * 4 * 16 * 33 * 4);
  set_v9_dyn((const void*)k_gemm_dual_nvfp4_cp2_2560<5, 1168, 4>, 2 * 8 * 1168 + 5 * 4 * 16 * 33 * 4);
  set_v9_dyn((const void*)k_gemm_dual_nvfp4_cp2_2560<1, 1168, 4, true>, 0);
  set_v9_dyn((const void*)k_gemm_dual_nvfp4_cp2_2560<2, 1168, 4, true>, 2 * 8 * 1168 + 2 * 4 * 16 * 33 * 4);
  set_v9_dyn((const void*)k_gemm_dual_nvfp4_cp2_2560<3, 1168, 4, true>, 2 * 8 * 1168 + 3 * 4 * 16 * 33 * 4);
  set_v9_dyn((const void*)k_gemm_dual_nvfp4_cp2_2560<4, 1168, 4, true>, 2 * 8 * 1168 + 4 * 4 * 16 * 33 * 4);
  set_v9_dyn((const void*)k_gemm_dual_nvfp4_cp2_2560<5, 1168, 4, true>, 2 * 8 * 1168 + 5 * 4 * 16 * 33 * 4);
  set_v9_dyn((const void*)k_gemm_nvfp4_cp2_6k<1, false>, 0);
  set_v9_dyn((const void*)k_gemm_nvfp4_cp2_6k<1, true>, 0);
  set_v9_dyn((const void*)k_gemm_nvfp4_cp2_6k<1, false, true>, 0);
  set_v9_dyn((const void*)k_gemm_nvfp4_cp2_6k<1, true,  true>, 0);
  set_v9_dyn((const void*)k_gemm_nvfp4_cp1_8r_6k<2>, 0);
  set_v9_dyn((const void*)k_gemm_nvfp4_cp1_8r_6k<3>, 0);
  set_v9_dyn((const void*)k_gemm_nvfp4_cp1_8r_6k<4>, 0);
  set_v9_dyn((const void*)k_gemm_nvfp4_cp1_8r_6k<5>, 0);
  set_v9_dyn((const void*)k_gemm_nvfp4_cp1_8r_6k<2, true>, 0);
  set_v9_dyn((const void*)k_gemm_nvfp4_cp1_8r_6k<3, true>, 0);
  set_v9_dyn((const void*)k_gemm_nvfp4_cp1_8r_6k<4, true>, 0);
  set_v9_dyn((const void*)k_gemm_nvfp4_cp1_8r_6k<5, true>, 0);
  set_v9_dyn((const void*)k_gemm_nvfp4_cp2_smallk<1>, 0);
  set_v9_dyn((const void*)k_gemm_nvfp4_cp2_smallk<2>, 0);
  set_v9_dyn((const void*)k_gemm_nvfp4_cp2_smallk<3>, 0);
  set_v9_dyn((const void*)k_gemm_nvfp4_cp2_smallk<4>, 0);
  set_v9_dyn((const void*)k_gemm_nvfp4_cp2_smallk<5>, 0);
  set_v9_dyn((const void*)k_gemm_nvfp4_cp2_smallk<1, true>, 0);
  set_v9_dyn((const void*)k_gemm_nvfp4_cp2_smallk<2, true>, 0);
  set_v9_dyn((const void*)k_gemm_nvfp4_cp2_smallk<3, true>, 0);
  set_v9_dyn((const void*)k_gemm_nvfp4_cp2_smallk<4, true>, 0);
  set_v9_dyn((const void*)k_gemm_nvfp4_cp2_smallk<5, true>, 0);
  set_v9_dyn((const void*)k_shexp_gu_nvfp4_cp2<1>, 0);
  set_v9_dyn((const void*)k_shexp_gu_nvfp4_cp2<2>, 2 * 8 * 1456 + 2 * 5 * 16 * 33 * 4);
  set_v9_dyn((const void*)k_shexp_gu_nvfp4_cp2<3>, 2 * 8 * 1456 + 3 * 5 * 16 * 33 * 4);
  set_v9_dyn((const void*)k_shexp_gu_nvfp4_cp2<4>, 2 * 8 * 1456 + 4 * 5 * 16 * 33 * 4);
  set_v9_dyn((const void*)k_shexp_gu_nvfp4_cp2<5>, 2 * 8 * 1456 + 5 * 5 * 16 * 33 * 4);
  set_v9_dyn((const void*)k_shexp_gu_nvfp4_cp2<1, true>, 0);
  set_v9_dyn((const void*)k_shexp_gu_nvfp4_cp2<2, true>, 2 * 8 * 1456 + 2 * 5 * 16 * 33 * 4);
  set_v9_dyn((const void*)k_shexp_gu_nvfp4_cp2<3, true>, 2 * 8 * 1456 + 3 * 5 * 16 * 33 * 4);
  set_v9_dyn((const void*)k_shexp_gu_nvfp4_cp2<4, true>, 2 * 8 * 1456 + 4 * 5 * 16 * 33 * 4);
  set_v9_dyn((const void*)k_shexp_gu_nvfp4_cp2<5, true>, 2 * 8 * 1456 + 5 * 5 * 16 * 33 * 4);
  set_v9_dyn((const void*)k_moe_gate_up_swiglu_nvfp4_m1_cp2<false, false>, 0);
  set_v9_dyn((const void*)k_moe_gate_up_swiglu_nvfp4_m1_cp2<true,  false>, 0);
  set_v9_dyn((const void*)k_moe_gate_up_swiglu_nvfp4_m1_cp2<false, true>,  0);
  set_v9_dyn((const void*)k_moe_gate_up_swiglu_nvfp4_m1_cp2<true,  true>,  0);
  set_v9_dyn((const void*)k_moe_down_proj_nvfp4_m1_cp2<false, false>, 0);
  set_v9_dyn((const void*)k_moe_down_proj_nvfp4_m1_cp2<true,  false>, 0);
  set_v9_dyn((const void*)k_moe_down_proj_nvfp4_m1_cp2<false, true>,  0);
  set_v9_dyn((const void*)k_moe_down_proj_nvfp4_m1_cp2<true,  true>,  0);
  set_v9_dyn((const void*)k_moe_gate_up_swiglu_nvfp4_grouped_cp2, 0);
  set_v9_dyn((const void*)k_moe_down_proj_nvfp4_grouped_cp2, 0);
  set_v9_dyn((const void*)k_moe_gate_up_swiglu_nvfp4_grouped_cp2_direct<false>, 0);
  set_v9_dyn((const void*)k_moe_gate_up_swiglu_nvfp4_grouped_cp2_direct<true>,  0);
  set_v9_dyn((const void*)k_moe_down_proj_nvfp4_grouped_cp2_direct<false>, 0);
  set_v9_dyn((const void*)k_moe_down_proj_nvfp4_grouped_cp2_direct<true>,  0);
  // V13.1 Sub-4-bit Routed MoE cp.async.cg kernels (Q3_32 & Q2_16)
  set_v9_dyn((const void*)k_moe_gate_up_swiglu_sub4_m1_cp2<GGML_Q3_32, false>, 0);
  set_v9_dyn((const void*)k_moe_gate_up_swiglu_sub4_m1_cp2<GGML_Q3_32, true>,  0);
  set_v9_dyn((const void*)k_moe_down_proj_sub4_m1_cp2<GGML_Q3_32, false>,      0);
  set_v9_dyn((const void*)k_moe_down_proj_sub4_m1_cp2<GGML_Q3_32, true>,       0);
  set_v9_dyn((const void*)k_moe_gate_up_swiglu_sub4_grouped_cp2<GGML_Q3_32>,   0);
  set_v9_dyn((const void*)k_moe_down_proj_sub4_grouped_cp2<GGML_Q3_32>,        0);
  set_v9_dyn((const void*)k_moe_gate_up_swiglu_sub4_m1_cp2<GGML_Q2_16, false>, 0);
  set_v9_dyn((const void*)k_moe_gate_up_swiglu_sub4_m1_cp2<GGML_Q2_16, true>,  0);
  set_v9_dyn((const void*)k_moe_down_proj_sub4_m1_cp2<GGML_Q2_16, false>,      0);
  set_v9_dyn((const void*)k_moe_down_proj_sub4_m1_cp2<GGML_Q2_16, true>,       0);
  set_v9_dyn((const void*)k_moe_gate_up_swiglu_sub4_grouped_cp2<GGML_Q2_16>,   0);
  set_v9_dyn((const void*)k_moe_down_proj_sub4_grouped_cp2<GGML_Q2_16>,        0);
#if (defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0))
  set_v9_dyn((const void*)k_moe_gate_up_swiglu_q3_nvfp4_mma<2>,                 0);
  set_v9_dyn((const void*)k_moe_down_proj_q3_nvfp4_mma_slab2<false, false>,     0);
  set_v9_dyn((const void*)k_moe_down_proj_q3_nvfp4_mma_slab2<true,  false>,     0);
  set_v9_dyn((const void*)k_moe_down_proj_q3_nvfp4_mma_slab2<false, true>,      0);
  set_v9_dyn((const void*)k_moe_down_proj_q3_nvfp4_mma_slab2<true,  true>,      0);
#endif
#ifndef STRATA_HIP_AMD
  // [W8-A] Register Wave 8A HC, Quad/4K Dense NVFP4, and M=1/Grouped MoE+ShExp SMEM attributes
  auto reg_w8_hc = [&](auto bm_tag) {
    constexpr int BM = decltype(bm_tag)::value;
    set_v9_dyn((const void*)k_hc_down_inject_silu_q8p_cp2<BM, false, 8704>,  0);
    set_v9_dyn((const void*)k_hc_down_inject_silu_q8p_cp2<BM, true,  8704>,  0);
    set_v9_dyn((const void*)k_hc_down_inject_silu_q8p_cp2<BM, false, 11264>, 0);
    set_v9_dyn((const void*)k_hc_down_inject_silu_q8p_cp2<BM, true,  11264>, 0);
    set_v9_dyn((const void*)k_hc_up_gate_collapse_q8p_cp2_4d<BM, 272, 64>,   0);
    set_v9_dyn((const void*)k_hc_up_gate_collapse_q8p_cp2_4d<BM, 384, 80>,   0);
  };
  reg_w8_hc(std::integral_constant<int, 1>{});
  reg_w8_hc(std::integral_constant<int, 2>{});
  reg_w8_hc(std::integral_constant<int, 3>{});
  reg_w8_hc(std::integral_constant<int, 4>{});
  reg_w8_hc(std::integral_constant<int, 5>{});
  reg_w8_hc(std::integral_constant<int, 8>{});
  auto reg_w8_dense = [&](auto bm_tag) {
    constexpr int BM = decltype(bm_tag)::value;
    constexpr int d2k = (BM == 1) ? 0 : (2 * 8 * 1168 + BM * 4 * 16 * 33 * 4);
    constexpr int d25 = (BM == 1) ? 0 : (2 * 8 * 1456 + BM * 5 * 16 * 33 * 4);
    set_v9_dyn((const void*)k_gemm_quad_nvfp4_cp2<BM, 1168, 4, false, false>, d2k);
    set_v9_dyn((const void*)k_gemm_quad_nvfp4_cp2<BM, 1168, 4, true,  false>, d2k);
    set_v9_dyn((const void*)k_gemm_quad_nvfp4_cp2<BM, 1168, 4, false, true>,  d2k);
    set_v9_dyn((const void*)k_gemm_quad_nvfp4_cp2<BM, 1168, 4, true,  true>,  d2k);
    set_v9_dyn((const void*)k_gemm_quad_nvfp4_cp2<BM, 1456, 5, false, false>, d25);
    set_v9_dyn((const void*)k_gemm_quad_nvfp4_cp2<BM, 1456, 5, true,  false>, d25);
    set_v9_dyn((const void*)k_gemm_quad_nvfp4_cp2<BM, 1456, 5, false, true>,  d25);
    set_v9_dyn((const void*)k_gemm_quad_nvfp4_cp2<BM, 1456, 5, true,  true>,  d25);
    set_v9_dyn((const void*)k_gemm_nvfp4_cp2_4k<BM, false>, 0);
    set_v9_dyn((const void*)k_gemm_nvfp4_cp2_4k<BM, true>,  0);
    set_v9_dyn((const void*)k_shexp_gu_nvfp4_cp2<BM, false, 1168, 4>, d2k);
    set_v9_dyn((const void*)k_shexp_gu_nvfp4_cp2<BM, true,  1168, 4>, d2k);
  };
  reg_w8_dense(std::integral_constant<int, 1>{});
  reg_w8_dense(std::integral_constant<int, 2>{});
  reg_w8_dense(std::integral_constant<int, 3>{});
  reg_w8_dense(std::integral_constant<int, 4>{});
  reg_w8_dense(std::integral_constant<int, 5>{});
  set_v9_dyn((const void*)k_moe_gate_up_swiglu_nvfp4_m1_cp2_w8<false, 1168, 4>, 0);
  set_v9_dyn((const void*)k_moe_gate_up_swiglu_nvfp4_m1_cp2_w8<true,  1168, 4>, 0);
  set_v9_dyn((const void*)k_moe_gate_up_swiglu_nvfp4_m1_cp2_w8<false, 1456, 5>, 0);
  set_v9_dyn((const void*)k_moe_gate_up_swiglu_nvfp4_m1_cp2_w8<true,  1456, 5>, 0);
  set_v9_dyn((const void*)k_moe_down_proj_nvfp4_m1_cp2_w8<false, 2>, 0);
  set_v9_dyn((const void*)k_moe_down_proj_nvfp4_m1_cp2_w8<true,  2>, 0);
  set_v9_dyn((const void*)k_moe_down_proj_nvfp4_m1_cp2_w8<false, 3>, 0);
  set_v9_dyn((const void*)k_moe_down_proj_nvfp4_m1_cp2_w8<true,  3>, 0);
  set_v9_dyn((const void*)k_moe_down_proj_nvfp4_m1_cp2_w8_r8<false, 2>, 0);
  set_v9_dyn((const void*)k_moe_down_proj_nvfp4_m1_cp2_w8_r8<true,  2>, 0);
  set_v9_dyn((const void*)k_moe_down_proj_nvfp4_m1_cp2_w8_r8<false, 3>, 0);
  set_v9_dyn((const void*)k_moe_down_proj_nvfp4_m1_cp2_w8_r8<true,  3>, 0);
  set_v9_dyn((const void*)k_moe_gate_up_swiglu_nvfp4_grouped_cp2_direct<false, 1168, 4>, 0);
  set_v9_dyn((const void*)k_moe_gate_up_swiglu_nvfp4_grouped_cp2_direct<true,  1168, 4>, 0);
  set_v9_dyn((const void*)k_moe_down_proj_nvfp4_grouped_cp2_direct<false, 2>, 0);
  set_v9_dyn((const void*)k_moe_down_proj_nvfp4_grouped_cp2_direct<true,  2>, 0);
#endif
  (void)cudaGetLastError();  // Clear any unsupported carveout/smem attribute probe errors on HIP/CUDA

  // Pinned host staging buffers (double-buffered slot_ptrs & grp_meta for race-free overlap!)
  CUDA_CHECK(cudaMallocHost(&eng->h_ple_emb_pinned, static_cast<size_t>(MB) * ple_dim * sizeof(float)));
  CUDA_CHECK(cudaMallocHost(&eng->h_ple_emb_pinned_next, static_cast<size_t>(MB) * ple_dim * sizeof(float)));

  // Optional Native QSA Sparse-Attention Sidecar (NEUTR_QSA=1 or STRATA_QSA=1, loads 11.2 MB qsa_indexer.bin next to body.bin!)
  if (const char* ev = getenv("NEUTR_QSA")) {
    eng->qsa_enabled = (atoi(ev) != 0);
  } else if (const char* ev = getenv("STRATA_QSA")) {
    eng->qsa_enabled = (atoi(ev) != 0);
  }
  if (eng->qsa_enabled && cfg.use_cuda && cfg.n_full > 0 && (eng->use_fp16_kv || eng->use_fp8_kv || eng->use_nvfp4_kv)) {
    std::string qsa_path;
    if (const char* ep = getenv("NEUTR_QSA_PATH"); ep && ep[0]) {
      qsa_path = ep;
    } else if (shard_paths && shard_paths[0]) {
      std::string sp0(shard_paths[0]);
      size_t sl = sp0.find_last_of('/');
      qsa_path = (sl != std::string::npos) ? (sp0.substr(0, sl + 1) + "qsa_indexer.bin") : "qsa_indexer.bin";
    }
    if (!qsa_path.empty()) {
      FILE* qf = fopen(qsa_path.c_str(), "rb");
      if (qf) {
        uint32_t hdr[16]{};
        if (fread(hdr, sizeof(uint32_t), 16, qf) == 16 &&
            memcmp(hdr, "QSA1", 4) == 0 && hdr[1] == 1 &&
            static_cast<int32_t>(hdr[2]) == cfg.n_full &&
            static_cast<int32_t>(hdr[3]) == cfg.hidden) {
          const int32_t n_full = static_cast<int32_t>(hdr[2]);
          const int32_t idx_hd = static_cast<int32_t>(hdr[6]);
          const int32_t budget = static_cast<int32_t>(hdr[7]);
          const int32_t compress = static_cast<int32_t>(hdr[8]);
          const int32_t rot_d = static_cast<int32_t>(hdr[9]);
          const int32_t qk_rows = static_cast<int32_t>(hdr[10]);
          const int32_t qk_rb = static_cast<int32_t>(hdr[11]);
          const size_t qk_bytes = static_cast<size_t>(qk_rows) * static_cast<size_t>(qk_rb);
          const size_t norm_bytes = static_cast<size_t>(idx_hd) * sizeof(float);
          const size_t layer_stride = qk_bytes + 2 * norm_bytes;
          const size_t total_w = static_cast<size_t>(n_full) * layer_stride;
          std::vector<uint8_t> h_qsa(total_w);
          if (fread(h_qsa.data(), 1, total_w, qf) == total_w) {
            CUDA_CHECK(cudaMalloc(&eng->d_qsa_weights, total_w));
            CUDA_CHECK(cudaMemcpy(eng->d_qsa_weights, h_qsa.data(), total_w, cudaMemcpyHostToDevice));
            eng->qsa_qk_proj.resize(n_full);
            eng->qsa_q_norm.resize(n_full);
            eng->qsa_k_norm.resize(n_full);
            for (int fi = 0; fi < n_full; ++fi) {
              uint8_t* base = eng->d_qsa_weights + static_cast<size_t>(fi) * layer_stride;
              eng->qsa_qk_proj[fi] = RawMatrixDesc{GGML_NVFP4, qk_rows, cfg.hidden, qk_rb, base};
              eng->qsa_q_norm[fi] = reinterpret_cast<const float*>(base + qk_bytes);
              eng->qsa_k_norm[fi] = reinterpret_cast<const float*>(base + qk_bytes + norm_bytes);
            }
#ifdef STRATA_HIP_AMD
            static const bool hip_no_dense_i4h_qsa = !(getenv("STRATA_HIP_NO_DENSE_I4H") && atoi(getenv("STRATA_HIP_NO_DENSE_I4H")) == 0);
            if (eng->hip_iu4_enabled && !hip_no_dense_i4h_qsa && (cfg.hidden & 255) == 0 && i4h_row_bytes(cfg.hidden) <= qk_rb) {
              const int32_t i4_rb = i4h_row_bytes(cfg.hidden);
              uint8_t* d_tmp_qsa = nullptr;
              CUDA_CHECK(cudaMalloc(&d_tmp_qsa, qk_bytes));
              for (int fi = 0; fi < n_full; ++fi) {
                uint8_t* base = eng->d_qsa_weights + static_cast<size_t>(fi) * layer_stride;
                CUDA_CHECK(cudaMemcpyAsync(d_tmp_qsa, base, qk_bytes, cudaMemcpyDeviceToDevice, eng->stream));
                if (strata_hip_i4h_pb_enabled()) {
                  const uint32_t g_pb = static_cast<uint32_t>((static_cast<int64_t>(qk_rows) * (cfg.hidden >> 8) + 7) >> 3);
                  k_rdna35_convert_nvfp4_to_i4h<<<g_pb, 256, 0, eng->stream>>>(d_tmp_qsa, qk_rb, base, i4_rb, qk_rows, cfg.hidden);
                } else {
                  k_rdna35_convert_nvfp4_to_i4h_1sc_all<<<static_cast<uint32_t>(qk_rows), 256, 0, eng->stream>>>(
                      d_tmp_qsa, qk_rb, base, i4_rb, qk_rows, cfg.hidden);
                }
                eng->qsa_qk_proj[fi] = RawMatrixDesc{GGML_I4_H, qk_rows, cfg.hidden, i4_rb, base};
              }
              CUDA_CHECK(cudaStreamSynchronize(eng->stream));
              CUDA_CHECK(cudaFree(d_tmp_qsa));
            } else if (eng->hip_iu4_enabled && hip_no_dense_i4h_qsa && (cfg.hidden & 127) == 0 && (qk_rows & 7) == 0 &&
                       !(getenv("STRATA_HIP_NO_DENSE_Q8") && atoi(getenv("STRATA_HIP_NO_DENSE_Q8")) != 0)) {
              const int32_t qsa_pb_req = []() { const char* ev = getenv("STRATA_HIP_V16_DENSE_PB"); return (ev && ev[0]) ? atoi(ev) : 256; }();
              const bool qsa_force_q8 = (getenv("STRATA_HIP_V16_QSA_Q8") && atoi(getenv("STRATA_HIP_V16_QSA_Q8")) != 0);
              const int32_t qsa_pb_blk = (!qsa_force_q8 && qsa_pb_req > 0) ? (((qsa_pb_req == 256) && (cfg.hidden & 255) == 0) ? 256 : 128) : 0;
              const int32_t q8_rb = (qsa_pb_blk > 0) ? i4h_pb_row_bytes(cfg.hidden, qsa_pb_blk) : q8blk_row_bytes(cfg.hidden);
              const size_t q8_one = (static_cast<size_t>(qk_rows) * static_cast<size_t>(q8_rb) + 255u) & ~size_t(255u);
              const size_t q8_tot = q8_one * static_cast<size_t>(n_full);
              if (cudaMalloc(&eng->d_hip_q8_prefill_qsa, q8_tot) == cudaSuccess) {
                eng->d_hip_q8_prefill_qsa_bytes = q8_tot;
                const int blk = (qsa_pb_blk > 0) ? qsa_pb_blk : (((cfg.hidden & 255) == 0) ? 256 : 128);
                const uint32_t gq = static_cast<uint32_t>((static_cast<int64_t>(qk_rows) * (cfg.hidden / blk) + 7) >> 3);
                for (int fi = 0; fi < n_full; ++fi) {
                  uint8_t* dp = eng->d_hip_q8_prefill_qsa + static_cast<size_t>(fi) * q8_one;
                  if (qsa_pb_blk == 256) {
                    k_rdna35_convert_nvfp4_to_i4h_pb<256><<<gq, 256, 0, eng->stream>>>(
                        eng->qsa_qk_proj[fi].ptr, eng->qsa_qk_proj[fi].row_bytes, dp, q8_rb, qk_rows, cfg.hidden);
                  } else if (qsa_pb_blk == 128) {
                    k_rdna35_convert_nvfp4_to_i4h_pb<128><<<gq, 256, 0, eng->stream>>>(
                        eng->qsa_qk_proj[fi].ptr, eng->qsa_qk_proj[fi].row_bytes, dp, q8_rb, qk_rows, cfg.hidden);
                  } else {
                    k_rdna35_convert_nvfp4_to_q8_blk<<<gq, 256, 0, eng->stream>>>(
                        eng->qsa_qk_proj[fi].ptr, eng->qsa_qk_proj[fi].row_bytes, dp, q8_rb, qk_rows, cfg.hidden);
                  }
                  eng->qsa_qk_proj[fi].q8_prefill_ptr = dp;
                  eng->qsa_qk_proj[fi].q8_prefill_rb  = q8_rb;
                  eng->qsa_qk_proj[fi].q8_prefill_i4h_blk = qsa_pb_blk;
                }
                CUDA_CHECK(cudaStreamSynchronize(eng->stream));
              }
            }
#endif
#if STRATA_ENABLE_DENSE_INT8_ENABLED
            // [W6-C] Apply optional SI8D Q8_0 override to NVFP4 qsa_qk_proj (never downgrades BF16)
            if (eng->dense_int8.apply_pending_qsa(eng) > 0) {
              eng->all_trunk_mixed_nvfp4 = false;  // [W7-A]
              eng->all_mixed_nvfp4 = false;
            }
#endif
            const size_t max_blks = std::max<size_t>(1, static_cast<size_t>(cfg.max_context >> 2));
            // Keep qsa_score_tile_m >= 256 (kMaxBatchVerM) even at 4M ctx so batch QSA never silently disables!
            const size_t max_score_bytes = (cfg.max_context > 2097152) ? (512ULL << 20) : (256ULL << 20);
            size_t tile_m = max_score_bytes / (max_blks * sizeof(uint16_t));
            const size_t tile_align = (tile_m >= 64) ? 64 : 16;
            tile_m = std::max<size_t>(16, std::min<size_t>(static_cast<size_t>(MB), (tile_m / tile_align) * tile_align));
            eng->qsa_score_tile_m = static_cast<int32_t>(tile_m);
            CUDA_CHECK(cudaMalloc(&eng->d_qsa_raw_k, static_cast<size_t>(n_full) * kQsaRawRing * 128 * sizeof(__half)));
            if (eng->vmm_kv_enabled &&
                eng->vmm_qsa_blk_k.init(&eng->vmm_pool, 1, n_full, max_blks * 128 * sizeof(__half))) {
              eng->d_qsa_blk_k = eng->vmm_qsa_blk_k.ptr<__half>();
            } else {
              eng->vmm_qsa_blk_k.destroy();
              CUDA_CHECK(cudaMalloc(&eng->d_qsa_blk_k, static_cast<size_t>(n_full) * max_blks * 128 * sizeof(__half)));
            }
            // [LANE-D] 2-Level Bit-Exact Hierarchical QSA Index (STRATA_NO_QSA_HIER=1 disables) + Optional FP8 blk_k (STRATA_QSA_FP8_BLKK=1)
            {
              const char* ev_no_hier = getenv("STRATA_NO_QSA_HIER");
              eng->qsa_hier_enabled = !(ev_no_hier && atoi(ev_no_hier) != 0);
              const char* ev_fp8_blkk = getenv("STRATA_QSA_FP8_BLKK");
#ifdef STRATA_HIP_AMD
              eng->qsa_fp8_blkk = false;
              (void)ev_fp8_blkk;
#else
              eng->qsa_fp8_blkk = (ev_fp8_blkk && atoi(ev_fp8_blkk) != 0) &&
                                  (strata_cuda_max_optin_smem() >= kQsaScore64SmemBytes);
#endif
              const size_t vmm_gran = (eng->vmm_kv_enabled && eng->vmm_pool.ready) ? eng->vmm_pool.gran : 0u;
              eng->qsa_l2_layer_bytes  = st_qsa_l2_layer_bytes(max_blks, vmm_gran);
              eng->qsa_fp8_layer_bytes = st_qsa_fp8_layer_bytes(max_blks, vmm_gran);
              const size_t max_sbs = std::max<size_t>(1, (max_blks + 7u) >> 3);
              eng->qsa_l2_mask_stride_u32 = static_cast<int32_t>((max_sbs + 31u) >> 5);
              if (eng->qsa_hier_enabled) {
                const size_t mask_bytes = static_cast<size_t>(kMaxBatchSlots) * static_cast<size_t>(eng->qsa_l2_mask_stride_u32) * sizeof(uint32_t);
                CUDA_CHECK(cudaMalloc(&eng->d_qsa_l2_keep_mask, mask_bytes));
                CUDA_CHECK(cudaMemset(eng->d_qsa_l2_keep_mask, 0, mask_bytes));
                if (eng->vmm_kv_enabled &&
                    eng->vmm_qsa_blk_k_l2.init(&eng->vmm_pool, 1, n_full, eng->qsa_l2_layer_bytes)) {
                  eng->d_qsa_blk_k_l2 = eng->vmm_qsa_blk_k_l2.ptr<uint8_t>();
                } else {
                  eng->vmm_qsa_blk_k_l2.destroy();
                  const size_t l2_tot = static_cast<size_t>(n_full) * eng->qsa_l2_layer_bytes;
                  if (l2_tot <= (128ULL << 20)) {
                    CUDA_CHECK(cudaMalloc(&eng->d_qsa_blk_k_l2, l2_tot));
                    CUDA_CHECK(cudaMemset(eng->d_qsa_blk_k_l2, 0, l2_tot));
                  }
                }
              }
            }
            CUDA_CHECK(cudaMalloc(&eng->d_qsa_qk, static_cast<size_t>(MB) * 640 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&eng->d_qsa_qrot, static_cast<size_t>(MB) * 4 * 128 * sizeof(__half)));
            CUDA_CHECK(cudaMalloc(&eng->d_qsa_scores_u, tile_m * max_blks * sizeof(uint16_t)));
            CUDA_CHECK(cudaMalloc(&eng->d_qsa_sel_blks, static_cast<size_t>(MB) * kQsaTopkBlks * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&eng->d_qsa_n_sel, static_cast<size_t>(MB) * sizeof(int32_t)));
            CUDA_CHECK(cudaMemset(eng->d_qsa_n_sel, 0xFF, static_cast<size_t>(MB) * sizeof(int32_t)));
            if (eng->has_mtp) {
              CUDA_CHECK(cudaMalloc(&eng->d_qsa_guide_sel_blks, static_cast<size_t>(kMaxBatchVerM) * kQsaTopkBlks * sizeof(int32_t)));
              CUDA_CHECK(cudaMalloc(&eng->d_qsa_guide_n_sel, static_cast<size_t>(kMaxBatchVerM) * sizeof(int32_t)));
              CUDA_CHECK(cudaMemset(eng->d_qsa_guide_n_sel, 0xFF, static_cast<size_t>(kMaxBatchVerM) * sizeof(int32_t)));
              CUDA_CHECK(cudaMalloc(&eng->d_mtp_qsa_sel_blks, static_cast<size_t>(kQsaTopkBlks) * sizeof(int32_t)));
              CUDA_CHECK(cudaMalloc(&eng->d_mtp_qsa_n_sel, sizeof(int32_t)));
              CUDA_CHECK(cudaMalloc(&eng->d_mtp_qsa_tail0, sizeof(int32_t)));
              CUDA_CHECK(cudaMemset(eng->d_mtp_qsa_n_sel, 0xFF, sizeof(int32_t)));
              CUDA_CHECK(cudaMemset(eng->d_mtp_qsa_tail0, 0xFF, sizeof(int32_t)));
            }
            eng->qsa_n_full = n_full;
            eng->qsa_budget = budget;
            eng->qsa_compress = compress;
            eng->qsa_rotary_dim = rot_d;
            const int32_t prev_ir_n   = eng->qsa_ir_mask.n_ir;
            const int32_t prev_ir_rd  = eng->qsa_ir_band_cfg.rope_dim;
            const int32_t prev_ir_blk = eng->qsa_ir_band_cfg.block_size;
            eng->qsa_ir_band_cfg.rope_dim = std::max<int32_t>(0, std::min<int32_t>(rot_d, 128));
            eng->qsa_ir_band_cfg.block_size = std::max<int32_t>(1, compress);
            eng->qsa_ir_mask = strata::coherence::build_ir_rope_mask(
                128, eng->qsa_ir_band_cfg.rope_dim, eng->qsa_ir_band_cfg.block_size,
                cfg.rope_theta, eng->qsa_ir_band_cfg.phase_limit_rad);
            if ((eng->qsa_ir_band_cfg.enabled || eng->qsa_ir_cut_cfg.enabled) &&
                (eng->qsa_ir_mask.n_ir != prev_ir_n ||
                 eng->qsa_ir_band_cfg.rope_dim != prev_ir_rd ||
                 eng->qsa_ir_band_cfg.block_size != prev_ir_blk)) {
              fprintf(stderr,
                      "[qwen] QSA sidecar updated IR-band mask (rope_dim=%d->%d, block_size=%d->%d, n_ir=%d->%d/%d)\n",
                      prev_ir_rd, eng->qsa_ir_band_cfg.rope_dim,
                      prev_ir_blk, eng->qsa_ir_band_cfg.block_size,
                      prev_ir_n, eng->qsa_ir_mask.n_ir, eng->qsa_ir_mask.head_dim);
            }
            eng->qsa_loaded = true;
            fprintf(stderr, "[STRATA-QSA] Native QSA Indexer loaded from %s (%.2f MiB weights, ring=%d, tile_m=%d, budget=%d, kv=%s, yarn=%.2fx@%.0f, mtp_share=%d, batch_qsa=%d, hier_l2=%d(%.2f MiB/L), fp8_blkk=%d)\n",
                    qsa_path.c_str(), static_cast<double>(total_w) / (1024.0 * 1024.0),
                    kQsaRawRing, eng->qsa_score_tile_m, budget,
                    eng->use_nvfp4_kv ? "nvfp4" : (eng->use_fp8_kv ? "fp8" : "fp16"), eng->yarn_factor, eng->orig_max_pos,
                    eng->mtp_qsa_share_enabled ? 1 : 0, eng->batch_qsa_enabled ? 1 : 0,
                    (eng->qsa_hier_enabled && eng->d_qsa_blk_k_l2 != nullptr) ? 1 : 0,
                    static_cast<double>(eng->qsa_l2_layer_bytes) / (1024.0 * 1024.0),
                    eng->qsa_fp8_blkk ? 1 : 0);
          }
        }
#ifdef __linux__
        (void)posix_fadvise(fileno(qf), 0, 0, POSIX_FADV_DONTNEED);
#endif
        fclose(qf);
      } else {
        fprintf(stderr, "[STRATA-QSA] Warning: NEUTR_QSA=1 but %s not found; using Dense V11 FlashPrefill\n", qsa_path.c_str());
      }
    }
  }
  strata_upload_rope_f64_cache(cfg.rotary_dim, eng->qsa_rotary_dim, cfg.rope_theta, eng->yarn_factor, eng->orig_max_pos);

  CUDA_CHECK(cudaMallocHost(&eng->h_step_toks_pinned, static_cast<size_t>(2 * kMaxPrefillChunk) * sizeof(int32_t)));
  CUDA_CHECK(cudaMallocHost(&eng->h_step_pos_pinned, static_cast<size_t>(kMaxVerifyM + 4) * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&eng->d_yarn_factor, sizeof(float)));
  CUDA_CHECK(cudaMallocHost(&eng->h_yarn_pinned, sizeof(float)));
  *eng->h_yarn_pinned = eng->cur_single_yarn_factor;
  CUDA_CHECK(cudaMemcpy(eng->d_yarn_factor, eng->h_yarn_pinned, sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMalloc(&eng->d_single_loop_cd_omega, sizeof(float)));
  CUDA_CHECK(cudaMallocHost(&eng->h_single_loop_cd_omega_pinned, sizeof(float)));
  *eng->h_single_loop_cd_omega_pinned = 0.0f;
  CUDA_CHECK(cudaMemcpy(eng->d_single_loop_cd_omega, eng->h_single_loop_cd_omega_pinned, sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMalloc(&eng->d_single_rope_delta, sizeof(int32_t)));
  CUDA_CHECK(cudaMallocHost(&eng->h_single_rope_delta_pinned, sizeof(int32_t)));
  *eng->h_single_rope_delta_pinned = 0;
  CUDA_CHECK(cudaMemcpy(eng->d_single_rope_delta, eng->h_single_rope_delta_pinned, sizeof(int32_t), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMallocHost(&eng->h_next_toks_pinned, static_cast<size_t>(kMaxBatchVerM) * sizeof(int32_t)));
  CUDA_CHECK(cudaMallocHost(&eng->h_top1_prob_pinned, static_cast<size_t>(kMaxVerifyM) * sizeof(float)));
  CUDA_CHECK(cudaMallocHost(&eng->h_sel_ids_pinned, static_cast<size_t>(MB) * 16 * sizeof(int32_t)));
  CUDA_CHECK(cudaMallocHost(&eng->h_slot_ptrs_pinned, 2 * 3 * static_cast<size_t>(MB) * 16 * sizeof(const uint8_t*)));
  CUDA_CHECK(cudaMallocHost(&eng->h_sub_k_pinned, 32 * sizeof(int32_t)));
  CUDA_CHECK(cudaMallocHost(&eng->h_grp_meta_pinned, 2 * eng->grp_meta_stride * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&eng->d_slot_gate_ptrs, 2 * 3 * static_cast<size_t>(MB) * 16 * sizeof(const uint8_t*)));
  CUDA_CHECK(cudaMalloc(&eng->d_sub_k, 32 * sizeof(int32_t)));

  // Attach pre-allocated 32 MiB workspace so cuBLAS/cuBLASLt Tensor Core GEMMs are 100% CUDA-Graph capture safe!
  eng->d_cublas_ws = eng->d_state_buf + o_cublas_ws;
  CUBLAS_CHECK(cublasSetWorkspace(eng->cublas, eng->d_cublas_ws, 32ULL << 20));

  // Warm up cuBLAS Tensor Core heuristics ONCE during init (eliminates ~450 ms first-call pp32 JIT!)
  {
    const float w_alpha = 1.0f, w_beta = 0.0f;
    cublasGemmEx(eng->cublas, CUBLAS_OP_T, CUBLAS_OP_N, 64, 32, 64,
                 &w_alpha, eng->d_fp16_w, CUDA_R_16F, 64, eng->d_fp16_x, CUDA_R_16F, 64,
                 &w_beta, eng->d_mixed, CUDA_R_32F, 64, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    cublasGemmEx(eng->cublas, CUBLAS_OP_T, CUBLAS_OP_N, 64, 32, 64,
                 &w_alpha, eng->d_fp16_w, CUDA_R_16BF, 64, eng->d_fp16_x, CUDA_R_16BF, 64,
                 &w_beta, eng->d_mixed, CUDA_R_32F, 64, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    CUDA_CHECK(cudaStreamSynchronize(eng->stream));
  }

  // Optional NVFP4 (or HIP QuaRot I4_H!) draft-only copy of BF16 lm_head (0.35 GiB -> 4x faster MTP drafting, target verify stays 100% exact BF16!)
  if (eng->has_mtp && eng->lm_head.qtype == GGML_BF16 && eng->lm_head.ptr != nullptr &&
      (eng->lm_head.cols & 15) == 0 && eng->lm_head.rows >= 65536) {
#ifdef STRATA_HIP_AMD
    if (eng->hip_iu4_enabled && (eng->lm_head.cols & 255) == 0) {
      const int32_t rb_i4 = i4h_row_bytes(eng->lm_head.cols);
      const size_t nbytes_i4 = static_cast<size_t>(eng->lm_head.rows) * rb_i4;
      CUDA_CHECK(cudaMalloc(&eng->d_lm_head_mtp_nvfp4, nbytes_i4));
      k_rdna35_convert_bf16_to_i4h_256_1sc<<<static_cast<uint32_t>(eng->lm_head.rows), 256, 0, eng->stream>>>(
          reinterpret_cast<const uint16_t*>(eng->lm_head.ptr), eng->d_lm_head_mtp_nvfp4,
          rb_i4, eng->lm_head.rows, eng->lm_head.cols);
      CUDA_CHECK(cudaStreamSynchronize(eng->stream));
      eng->lm_head_mtp_nvfp4.ptr = eng->d_lm_head_mtp_nvfp4;
      eng->lm_head_mtp_nvfp4.qtype = GGML_I4_H;
      eng->lm_head_mtp_nvfp4.rows = eng->lm_head.rows;
      eng->lm_head_mtp_nvfp4.cols = eng->lm_head.cols;
      eng->lm_head_mtp_nvfp4.row_bytes = rb_i4;
    } else
#endif
    {
      const int32_t rb_nv = nvfp4_row_bytes(eng->lm_head.cols);
      const size_t nbytes_nv = static_cast<size_t>(eng->lm_head.rows) * rb_nv;
      CUDA_CHECK(cudaMalloc(&eng->d_lm_head_mtp_nvfp4, nbytes_nv));
      k_quant_bf16_to_nvfp4_rows<<<eng->lm_head.rows, 256, 0, eng->stream>>>(
          reinterpret_cast<const uint16_t*>(eng->lm_head.ptr), eng->d_lm_head_mtp_nvfp4,
          eng->lm_head.rows, eng->lm_head.cols, rb_nv);
      CUDA_CHECK(cudaStreamSynchronize(eng->stream));
      eng->lm_head_mtp_nvfp4.ptr = eng->d_lm_head_mtp_nvfp4;
      eng->lm_head_mtp_nvfp4.qtype = GGML_NVFP4;
      eng->lm_head_mtp_nvfp4.rows = eng->lm_head.rows;
      eng->lm_head_mtp_nvfp4.cols = eng->lm_head.cols;
      eng->lm_head_mtp_nvfp4.row_bytes = rb_nv;
    }
  }

  // V8 Level 1 / V16: Lossless pruned draft vocabulary shortlist for MTP/DF2 drafting!
  // Target verification ALWAYS uses exact full `lm_head` (100% lossless greedy/sampled parity!).
  // Default 98304 on >=80-SM CUDA GPUs when vocab >= 131072; STRATA_DF2_SHORT_VOCAB=0 disables.
  int32_t df2_short_v = -1;
  if (const char* ev = getenv("STRATA_DF2_SHORT_VOCAB"); ev && ev[0]) {
    df2_short_v = atoi(ev);
  }
  if (df2_short_v < 0) {
#ifndef STRATA_HIP_AMD
    const RawMatrixDesc& chk_lm = eng->lm_head_mtp_nvfp4.ptr ? eng->lm_head_mtp_nvfp4 : eng->lm_head;
    df2_short_v = (cfg.use_cuda && strata_qwen_effective_num_sms() >= 80 && chk_lm.rows >= 131072) ? 98304 : 0;
#else
    df2_short_v = 0;
#endif
  }
  if (eng->has_mtp || df2_short_v > 0) {
    const RawMatrixDesc& base_draft = eng->lm_head_mtp_nvfp4.ptr ? eng->lm_head_mtp_nvfp4 : eng->lm_head;
    int32_t want_v = eng->has_mtp ? cfg.mtp_draft_vocab : df2_short_v;
    if (eng->has_mtp) {
      if (const char* ev = getenv("STRATA_MTP_DRAFT_VOCAB")) {
        want_v = atoi(ev);
      }
      if (want_v == 0 && base_draft.rows >= 131072) {
        want_v = 65536;
      }
    }
    if (want_v > 0 && want_v < base_draft.rows && base_draft.ptr != nullptr && !is_w3_qtype(base_draft.qtype)) {
      const int32_t v_short = std::min<int32_t>(base_draft.rows, ((want_v + 15) / 16) * 16);
      if (v_short < base_draft.rows) {
        std::vector<int32_t> h_vmap(static_cast<size_t>(v_short));
        int32_t n_spec = 0;
        constexpr int32_t spec_start = 248044;
        if (base_draft.rows >= 248077 && v_short >= 256) {
          n_spec = std::min<int32_t>(64, base_draft.rows - spec_start);
        }
        const int32_t n_base = v_short - n_spec;
        for (int32_t i = 0; i < n_base; ++i) h_vmap[static_cast<size_t>(i)] = i;
        for (int32_t i = 0; i < n_spec; ++i) h_vmap[static_cast<size_t>(n_base + i)] = spec_start + i;
        const bool base_is_p6 = (base_draft.qtype == GGML_NVFP4 && base_draft.p6_dense_active != 0u &&
                                 (base_draft.cols & 255) == 0);
        const bool quant_bf16_to_nvfp4 =
            (base_draft.qtype == GGML_BF16 && base_draft.p5_bf16_active == 0u &&
             base_draft.row_bytes == base_draft.cols * 2 && (base_draft.cols & 15) == 0);
        const int32_t q_rb_s  = base_draft.cols >> 1;
        const int32_t s6_rb_s = nvfp4_p6_s6_row_bytes(base_draft.cols);
        const int32_t nv_rb_s = quant_bf16_to_nvfp4 ? nvfp4_row_bytes(base_draft.cols) : 0;
        const size_t short_bytes = base_is_p6
            ? (static_cast<size_t>(v_short) * static_cast<size_t>(q_rb_s + s6_rb_s))
            : (quant_bf16_to_nvfp4
                   ? (static_cast<size_t>(v_short) * static_cast<size_t>(nv_rb_s))
                   : (static_cast<size_t>(v_short) * static_cast<size_t>(base_draft.row_bytes)));
        CUDA_CHECK(cudaMalloc(&eng->d_mtp_draft_vocab_map, static_cast<size_t>(v_short) * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(eng->d_mtp_draft_vocab_map, h_vmap.data(),
                              static_cast<size_t>(v_short) * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&eng->d_lm_head_mtp_short, short_bytes));
        if (base_is_p6) {
          // Planar-P6 stores Q nibbles [rows, q_rb_s] and packed 6-bit E4M3 scales [rows, s6_rb_s] in separate planes.
          k_gather_rows_u8<<<v_short, 256, 0, eng->stream>>>(
              base_draft.ptr, eng->d_lm_head_mtp_short, eng->d_mtp_draft_vocab_map,
              v_short, q_rb_s);
          k_gather_rows_u8<<<v_short, 256, 0, eng->stream>>>(
              base_draft.ptr + static_cast<size_t>(base_draft.rows) * static_cast<size_t>(q_rb_s),
              eng->d_lm_head_mtp_short + static_cast<size_t>(v_short) * static_cast<size_t>(q_rb_s),
              eng->d_mtp_draft_vocab_map, v_short, s6_rb_s);
        } else if (quant_bf16_to_nvfp4) {
          // Quantize draft-only shortlist BF16 -> NVFP4 in bounded 16K-row chunks (~64 MiB temp peak,
          // -275 MiB permanent VRAM, 3.6x faster DF2 draft LM head, unlocks ovl_draft_on in WHILE!).
          // Target verification ALWAYS uses exact full BF16 eng->lm_head.
          const int32_t chunk_r = std::min<int32_t>(v_short, 16384);
          uint8_t* d_tmp_bf16_s = nullptr;
          CUDA_CHECK(cudaMalloc(&d_tmp_bf16_s, static_cast<size_t>(chunk_r) * static_cast<size_t>(base_draft.row_bytes)));
          for (int32_t off = 0; off < v_short; off += chunk_r) {
            const int32_t cnt = std::min<int32_t>(chunk_r, v_short - off);
            k_gather_rows_u8<<<cnt, 256, 0, eng->stream>>>(
                base_draft.ptr, d_tmp_bf16_s, eng->d_mtp_draft_vocab_map + off,
                cnt, base_draft.row_bytes);
            k_quant_bf16_to_nvfp4_rows<<<cnt, 256, 0, eng->stream>>>(
                reinterpret_cast<const uint16_t*>(d_tmp_bf16_s),
                eng->d_lm_head_mtp_short + static_cast<size_t>(off) * static_cast<size_t>(nv_rb_s),
                cnt, base_draft.cols, nv_rb_s);
          }
          CUDA_CHECK(cudaStreamSynchronize(eng->stream));
          CUDA_CHECK(cudaFree(d_tmp_bf16_s));
        } else {
          k_gather_rows_u8<<<v_short, 256, 0, eng->stream>>>(
              base_draft.ptr, eng->d_lm_head_mtp_short, eng->d_mtp_draft_vocab_map,
              v_short, base_draft.row_bytes);
        }
        CUDA_CHECK(cudaStreamSynchronize(eng->stream));
        eng->lm_head_mtp_short = base_draft;
        eng->lm_head_mtp_short.ptr = eng->d_lm_head_mtp_short;
        eng->lm_head_mtp_short.rows = v_short;
        if (quant_bf16_to_nvfp4) {
          eng->lm_head_mtp_short.qtype = GGML_NVFP4;
          eng->lm_head_mtp_short.row_bytes = nv_rb_s;
          eng->lm_head_mtp_short.p5_bf16_active = 0u;
          eng->lm_head_mtp_short.p6_dense_active = 0u;
          eng->lm_head_mtp_short.uniform_s2 = 0.0f;
        }
        eng->d_mtp_bytes += short_bytes + static_cast<size_t>(v_short) * sizeof(int32_t);
        fprintf(stderr, "%s Built %d-row draft lm_head (qtype=%d, planar_p6=%d, %.2f MiB)\n",
                eng->has_mtp ? "[STRATA-MTP-SHORT]" : "[STRATA-DF2-SHORT]",
                v_short, eng->lm_head_mtp_short.qtype, base_is_p6 ? 1 : 0,
                static_cast<double>(short_bytes) / (1024.0 * 1024.0));
      }
    }
  }

  // Experts placement: mode 0 (all in VRAM, supports zero-restart NVFP4 <-> Q3_32/Q2_16 hotswap!) OR mode 1 (Strata W-TinyLFU GPU Cache + Pinned Host Arena!)
  if (eng->cfg.exec_mode == 0) {
#if defined(__CUDACC__) && !defined(STRATA_HIP_AMD)
    // [M9-B1/B2] Strictly opt-in sub-4-bit MIX1/E8P (STRATA_MOE_MIX1) or Shared-Basis Residual MoE (STRATA_SBM_MOE).
    // Default OFF -> 0 VRAM overhead, 100% lossless 4.375 bpw Planar-P6 MoE!
    if (eng->ep_size <= 1) {
      if (const char* mix1_ev = getenv("STRATA_MOE_MIX1"); mix1_ev && mix1_ev[0]) {
        std::string mix1_err;
        if (!eng->mix1_moe_pack.load_from_file(mix1_ev, cfg.n_layers, cfg.n_experts, cfg.hidden, cfg.moe_inter, &mix1_err)) {
          fprintf(stderr, "[qwen:mix1] ERROR loading %s: %s (falling back to NVFP4)\n", mix1_ev, mix1_err.c_str());
        } else {
          int32_t n_m1_layers = 0;
          for (int il = 0; il < cfg.n_layers; ++il) if (eng->mix1_moe_pack.has_layer(il)) ++n_m1_layers;
          const size_t init_mix1_rot = std::max<size_t>(
              static_cast<size_t>(kMaxPrefillChunk) * static_cast<size_t>(cfg.hidden),
              static_cast<size_t>(kMaxPrefillChunk) * static_cast<size_t>(std::max<int32_t>(cfg.n_experts_used, 8)) * static_cast<size_t>(cfg.moe_inter));
          CUDA_CHECK(eng->mix1_tc_ws.ensure(init_mix1_rot));
          fprintf(stderr, "[qwen:mix1] Loaded %s (%d/%d layers, %.2f GiB VRAM; dense/head/ShExp untouched @ Planar-P6, tc_ws=%.1f MiB)\n",
                  mix1_ev, n_m1_layers, cfg.n_layers,
                  static_cast<double>(eng->mix1_moe_pack.payload_bytes) / (1024.0 * 1024.0 * 1024.0),
                  static_cast<double>(init_mix1_rot * sizeof(__half)) / (1024.0 * 1024.0));
        }
      } else if (const char* sbm_ev = getenv("STRATA_SBM_MOE"); sbm_ev && sbm_ev[0]) {
        std::string sbm_err;
        if (!eng->sbm_pack.load_from_file(sbm_ev, &sbm_err)) {
          fprintf(stderr, "[qwen:sbm] ERROR loading %s: %s (falling back to NVFP4)\n", sbm_ev, sbm_err.c_str());
        } else {
          const char* pg1_ev = getenv("STRATA_SBM_MOE_PASS_GE1");
          eng->sbm_pack.pass_ge1_only = (pg1_ev && pg1_ev[0] && atoi(pg1_ev) != 0);
          const int32_t max_r = eng->sbm_pack.max_rank();
          const int32_t init_sbm_m = std::max<int32_t>(std::max<int32_t>(64, kMaxBatchVerM), cfg.n_experts_used);
          CUDA_CHECK(eng->sbm_ws.allocate(init_sbm_m, std::max<int32_t>(cfg.n_experts_used, 8),
                                          cfg.hidden, cfg.moe_inter, cfg.n_experts, max_r));
          fprintf(stderr, "[qwen:sbm] Loaded %s (v%u, %zu layers, max_r_gu=%d max_r_dn=%d, %s, pass_ge1_only=%d, %.2f GiB VRAM)\n",
                  sbm_ev, eng->sbm_pack.hdr.version, eng->sbm_pack.layers.size(),
                  eng->sbm_pack.max_rank_gu, eng->sbm_pack.max_rank_dn,
                  eng->sbm_pack.is_uniform_ranks() ? "uniform" : "var-rank",
                  eng->sbm_pack.pass_ge1_only ? 1 : 0,
                  static_cast<double>(eng->sbm_pack.payload_bytes) / (1024.0 * 1024.0 * 1024.0));
        }
      }
    }
#endif
    if (!load_mode0_moe_experts(eng, eng->moe_sub4_qtype, false)) return false;
#if defined(__CUDACC__) && !defined(STRATA_HIP_AMD)
    // [V17-HC-MMA] Post-MoE MMA-fragment-native Q8_P HC Down/Up shadow repacking (~357 MiB on Qwen4-35B-A3B).
    // Runs AFTER load_mode0_moe_experts so post-MoE free VRAM is exact (requires >= 600 MiB headroom).
    if (strata_hc_v17_2k_enabled() && cfg.use_cuda && eng->cfg.exec_mode == 0 &&
        cfg.hc_count == 4 && cfg.hidden == 2048 && cfg.hc_lowrank == 256 &&
        eng->d_hc_down_mma == nullptr && eng->d_hc_up_mma == nullptr) {
      struct HcMmaCand {
        const RawMatrixDesc* m;
        const uint8_t** dst_ptr;
        size_t off;
      };
      std::vector<HcMmaCand> down_cands, up_cands;
      size_t tot_dn_b = 0, tot_up_b = 0;
      auto add_dn_cand = [&](const RawMatrixDesc& m, const uint8_t*& dst_ptr) {
        if (m.qtype == GGML_Q8_P && m.ptr != nullptr &&
            m.rows == 256 && m.cols == 8192 &&
            (m.rows % 16) == 0 && (m.cols % 64) == 0 &&
            (reinterpret_cast<uintptr_t>(m.ptr) & 15u) == 0u) {
          const size_t nb = strata_hc_v17_mma_bytes(m.rows, m.cols);
          const size_t aligned_nb = (nb + 255ULL) & ~size_t(255ULL);
          down_cands.push_back({&m, &dst_ptr, tot_dn_b});
          tot_dn_b += aligned_nb;
        }
      };
      auto add_up_cand = [&](const RawMatrixDesc& m, const uint8_t*& dst_ptr) {
        if (m.qtype == GGML_Q8_P && m.ptr != nullptr &&
            m.rows == 8192 && m.cols == 256 &&
            (m.rows % 16) == 0 && (m.cols % 64) == 0 &&
            (reinterpret_cast<uintptr_t>(m.ptr) & 15u) == 0u) {
          const size_t nb = strata_hc_v17_mma_bytes(m.rows, m.cols);
          const size_t aligned_nb = (nb + 255ULL) & ~size_t(255ULL);
          up_cands.push_back({&m, &dst_ptr, tot_up_b});
          tot_up_b += aligned_nb;
        }
      };
      for (int il = 0; il < cfg.n_layers; ++il) {
        auto& L = eng->layers[static_cast<size_t>(il)];
        add_dn_cand(L.hc_attn_down, L.hc_attn_down_mma_ptr);
        add_dn_cand(L.hc_ffn_down,  L.hc_ffn_down_mma_ptr);
        add_up_cand(L.hc_attn_up,   L.hc_attn_up_mma_ptr);
        add_up_cand(L.hc_ffn_up,    L.hc_ffn_up_mma_ptr);
      }
      if (eng->has_mtp) {
        auto& L = eng->mtp_layer;
        add_dn_cand(L.hc_attn_down, L.hc_attn_down_mma_ptr);
        add_dn_cand(L.hc_ffn_down,  L.hc_ffn_down_mma_ptr);
        add_up_cand(L.hc_attn_up,   L.hc_attn_up_mma_ptr);
        add_up_cand(L.hc_ffn_up,    L.hc_ffn_up_mma_ptr);
      }
      const size_t tot_mma_b = tot_dn_b + tot_up_b;
      size_t free_b = 0, total_b = 0;
      if (!down_cands.empty() && !up_cands.empty() && tot_dn_b > 0 && tot_up_b > 0 &&
          cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        // Reserve >= 1024 MiB post-allocation headroom on <=26 GiB GPUs (e.g. 24 GiB RTX 3090) so
        // strata_load_dflash2 (~0.85-0.95 GiB) + CUDA graphs never OOM; 600 MiB on >=28 GiB GPUs.
        const size_t min_headroom_b = (total_b <= (26ULL << 30)) ? (1024ULL << 20) : (600ULL << 20);
        if (free_b >= tot_mma_b + min_headroom_b) {
          if (cudaMalloc(&eng->d_hc_down_mma, tot_dn_b) == cudaSuccess &&
              cudaMalloc(&eng->d_hc_up_mma, tot_up_b) == cudaSuccess) {
            int32_t n_dn = 0, n_up = 0;
            for (const auto& c : down_cands) {
              uint8_t* dst = eng->d_hc_down_mma + c.off;
              k_v17_repack_q8p_down_to_mma<<<dim3(static_cast<uint32_t>(c.m->rows / 16),
                                                  static_cast<uint32_t>(c.m->cols / 64)),
                                             32, 0, eng->stream>>>(
                  c.m->ptr, dst, c.m->rows, c.m->cols);
              *c.dst_ptr = dst;
              ++n_dn;
            }
            for (const auto& c : up_cands) {
              uint8_t* dst = eng->d_hc_up_mma + c.off;
              k_v17_repack_q8p_up_to_mma<<<dim3(static_cast<uint32_t>(c.m->rows / 16),
                                                static_cast<uint32_t>(c.m->cols / 64)),
                                           32, 0, eng->stream>>>(
                  c.m->ptr, dst, c.m->rows, c.m->cols);
              *c.dst_ptr = dst;
              ++n_up;
            }
            CUDA_CHECK(cudaStreamSynchronize(eng->stream));
            fprintf(stderr,
                    "[qwen:hc] Repacked %d down + %d up Q8_P matrices (%.2f MiB, free=%.2f GiB)\n",
                    n_dn, n_up,
                    static_cast<double>(tot_mma_b) / (1024.0 * 1024.0),
                    static_cast<double>(free_b - tot_mma_b) / (1024.0 * 1024.0 * 1024.0));
          } else {
            (void)cudaGetLastError();
            if (eng->d_hc_down_mma) { cudaFree(eng->d_hc_down_mma); eng->d_hc_down_mma = nullptr; }
            if (eng->d_hc_up_mma)   { cudaFree(eng->d_hc_up_mma);   eng->d_hc_up_mma = nullptr; }
          }
        } else {
          fprintf(stderr,
                  "[qwen:hc] Skipped repacking (need %.2f MiB + %.0f MiB headroom for DFlash2/graphs, free=%.2f MiB)\n",
                  static_cast<double>(tot_mma_b) / (1024.0 * 1024.0),
                  static_cast<double>(min_headroom_b) / (1024.0 * 1024.0),
                  static_cast<double>(free_b) / (1024.0 * 1024.0));
        }
      }
    }
#endif
    eng->stats.cold_experts_host_ram_bytes = 0;
  } else {
    // Allocate compact bypass scratch pool (kMaxBypassSlots * max_single_expert_slot_bytes ~ 96 MiB)
    eng->d_bypass_bytes = static_cast<size_t>(kMaxBypassSlots) * max_single_expert_slot_bytes;
    const cudaError_t bypass_rc = cudaMalloc(&eng->d_bypass_pool, eng->d_bypass_bytes);
    if (bypass_rc != cudaSuccess || (eng->d_bypass_bytes > 0u && !eng->d_bypass_pool)) {
      const double gib = 1024.0 * 1024.0 * 1024.0;
      fprintf(stderr,
              "[STRATA-TIERED-CACHE] cudaMalloc(%.2f GiB) for bypass pool failed: %s. "
              "Try lowering --vram-budget-gib or --max-context.\n",
              static_cast<double>(eng->d_bypass_bytes) / gib,
              cudaGetErrorString(bypass_rc));
      eng->d_bypass_pool = nullptr;
      eng->d_bypass_bytes = 0;
      return false;
    }

    // Strictly respect eng->cfg.vram_budget_bytes (including MTP + bypass + backbone + state + 768 MiB CUDA ctx!)
    const int64_t overhead_bytes = static_cast<int64_t>(bb_total + st_off + eng->d_mtp_bytes + eng->d_bypass_bytes) + (768LL << 20);
    const int64_t min_slots_bytes = static_cast<int64_t>(max_single_expert_slot_bytes) * cfg.n_experts_used * cfg.n_layers;
    const bool auto_budget = (eng->cfg.vram_budget_bytes <= 0);
    int64_t cache_budget = min_slots_bytes;
    if (!auto_budget && eng->cfg.vram_budget_bytes > overhead_bytes) {
      cache_budget = std::max<int64_t>(min_slots_bytes, eng->cfg.vram_budget_bytes - overhead_bytes);
    }
    size_t cur_free = 0, cur_total = 0;
    const bool have_cur_meminfo = (cudaMemGetInfo(&cur_free, &cur_total) == cudaSuccess);
    if (have_cur_meminfo) {
      if (min_slots_bytes > 0 && cur_free < static_cast<size_t>(min_slots_bytes)) {
        const double gib = 1024.0 * 1024.0 * 1024.0;
        fprintf(stderr,
                "[STRATA-TIERED-CACHE] OOM: free VRAM %.2f GiB / total %.2f GiB is below the minimum "
                "tiered expert cache requirement (%.2f GiB for %d active experts x %d layers).\n",
                static_cast<double>(cur_free) / gib,
                static_cast<double>(cur_total) / gib,
                static_cast<double>(min_slots_bytes) / gib,
                cfg.n_experts_used, cfg.n_layers);
        return false;
      }
      const size_t post_headroom = (cur_total <= (26ULL << 30)) ? (1024ULL << 20) : (1536ULL << 20);
      const size_t max_safe_raw = (cur_free > post_headroom)
          ? (cur_free - post_headroom)
          : ((cur_free / 4u) * 3u);
      const int64_t max_safe_pool = std::max<int64_t>(
          min_slots_bytes,
          static_cast<int64_t>(std::min<size_t>(max_safe_raw, static_cast<size_t>(INT64_MAX))));
      if (auto_budget || cache_budget > max_safe_pool) {
        cache_budget = max_safe_pool;
      }
    }
    if (auto_budget) {
      eng->cfg.vram_budget_bytes = (cache_budget <= INT64_MAX - overhead_bytes)
          ? (overhead_bytes + cache_budget)
          : INT64_MAX;
    }
    eng->expert_caches.resize(static_cast<size_t>(cfg.n_layers));

    std::vector<size_t> layer_sb(cfg.n_layers);
    double sum_sb = 0.0;
    for (int il = 0; il < cfg.n_layers; ++il) {
      const auto& L = eng->layers[il];
      layer_sb[il] = align256(static_cast<size_t>(L.gate_exp_bytes)) +
                     align256(static_cast<size_t>(L.up_exp_bytes)) +
                     align256(static_cast<size_t>(L.down_exp_bytes));
      sum_sb += static_cast<double>(layer_sb[il]);
    }
    std::vector<int32_t> slots_per_layer(cfg.n_layers);
    size_t pool_total = 0;
    int64_t total_slots = 0;
    for (int il = 0; il < cfg.n_layers; ++il) {
      const int64_t lb = (sum_sb > 0.0)
          ? static_cast<int64_t>(static_cast<double>(cache_budget) * (static_cast<double>(layer_sb[il]) / sum_sb))
          : 0;
      int32_t ns = static_cast<int32_t>(lb / static_cast<int64_t>(std::max<size_t>(1, layer_sb[il])));
      ns = std::max(cfg.n_experts_used, std::min(cfg.n_experts, ns));
      slots_per_layer[il] = ns;
      pool_total += static_cast<size_t>(ns) * layer_sb[il];
      total_slots += ns;
    }
    cudaError_t pool_rc = cudaSuccess;
    if (!eng->alloc_vmm_weight_slab(eng->vmm_experts_slab, eng->d_experts, pool_total, nullptr)) {
      pool_rc = cudaGetLastError();
      if (pool_rc == cudaSuccess) pool_rc = cudaErrorMemoryAllocation;
    }
    if (pool_rc != cudaSuccess || (pool_total > 0u && !eng->d_experts)) {
      const double gib = 1024.0 * 1024.0 * 1024.0;
      eng->d_experts = nullptr;
      eng->d_experts_bytes = 0;
      if (have_cur_meminfo) {
        fprintf(stderr,
                "[STRATA-TIERED-CACHE] cudaMalloc(%.2f GiB) failed: %s "
                "(free=%.2f GiB / total=%.2f GiB, slots=%lld). "
                "Try lowering --vram-budget-gib or --max-context.\n",
                static_cast<double>(pool_total) / gib,
                cudaGetErrorString(pool_rc),
                static_cast<double>(cur_free) / gib,
                static_cast<double>(cur_total) / gib,
                static_cast<long long>(total_slots));
      } else {
        fprintf(stderr,
                "[STRATA-TIERED-CACHE] cudaMalloc(%.2f GiB) failed: %s (slots=%lld). "
                "Try lowering --vram-budget-gib or --max-context.\n",
                static_cast<double>(pool_total) / gib,
                cudaGetErrorString(pool_rc),
                static_cast<long long>(total_slots));
      }
      return false;
    }
    eng->d_experts_bytes = pool_total;
    eng->h_miss_stage_bytes = max_single_expert_slot_bytes;
    CUDA_CHECK(cudaMallocHost(&eng->h_miss_stage_pinned,
                              eng->h_miss_stage_bytes * static_cast<size_t>(std::max(1, cfg.n_experts_used))));

    size_t off = 0;
    for (int il = 0; il < cfg.n_layers; ++il) {
      const auto& L = eng->layers[il];
      eng->expert_caches[il].init(cfg.n_experts, slots_per_layer[il], cfg.cache_policy,
                                  L.gate_exp_bytes, L.up_exp_bytes, L.down_exp_bytes,
                                  eng->d_experts + off,
                                  L.ffn_gate_exps.ptr, L.ffn_up_exps.ptr, L.ffn_down_exps.ptr);
      off += static_cast<size_t>(slots_per_layer[il]) * layer_sb[il];
    }

    // Build contiguous Pinned Host Cold-Expert Arena in parallel across 8 threads (~15s load, 0 memcpy on miss!)
    if (cfg.use_pinned_cold_arena) {
      int pinned_ok = 0;
      const int n_thr = std::min<int>(8, std::max<int>(1, cfg.n_layers));
      std::vector<std::thread> ths;
      for (int t = 0; t < n_thr; ++t) {
        ths.emplace_back([&, t]() {
          const int l0 = (cfg.n_layers * t) / n_thr;
          const int l1 = (cfg.n_layers * (t + 1)) / n_thr;
          for (int il = l0; il < l1; ++il) {
            auto& ec = eng->expert_caches[il];
            const size_t layer_bytes = static_cast<size_t>(ec.n_experts) * static_cast<size_t>(ec.slot_stride);
            void* ptr = nullptr;
            if (posix_memalign(&ptr, 4096, layer_bytes) != 0 || !ptr) continue;
            uint8_t* base = static_cast<uint8_t*>(ptr);
            const size_t gb = static_cast<size_t>(ec.gate_exp_bytes);
            const size_t ub = static_cast<size_t>(ec.up_exp_bytes);
            const size_t db = static_cast<size_t>(ec.down_exp_bytes);
            for (int e = 0; e < ec.n_experts; ++e) {
              uint8_t* dst = base + static_cast<size_t>(e) * static_cast<size_t>(ec.slot_stride);
              memcpy(dst,                                 ec.host_gate_base + static_cast<size_t>(e) * gb, gb);
              memcpy(dst + ec.aligned_gb,                 ec.host_up_base   + static_cast<size_t>(e) * ub, ub);
              memcpy(dst + ec.aligned_gb + ec.aligned_ub, ec.host_down_base + static_cast<size_t>(e) * db, db);
            }
            ec.pinned_arena_base = base;
          }
        });
      }
      for (auto& th : ths) th.join();

      // Release mmap page cache for expert shards BEFORE pinning so RSS doesn't double!
      evict_non_ple_shard_cache(eng);
      // Pin each layer slab for direct PCIe DMA
      for (int il = 0; il < cfg.n_layers; ++il) {
        auto& ec = eng->expert_caches[il];
        if (!ec.pinned_arena_base) continue;
        const size_t layer_bytes = static_cast<size_t>(ec.n_experts) * static_cast<size_t>(ec.slot_stride);
        if (cudaHostRegister(ec.pinned_arena_base, layer_bytes, cudaHostRegisterPortable) == cudaSuccess) {
          ec.pinned_arena_registered = true;
          ++pinned_ok;
        } else {
          (void)cudaGetLastError();
        }
      }
      eng->stats.pinned_arena_active = (pinned_ok == cfg.n_layers) ? 1 : 0;
    }

#ifndef STRATA_HIP_AMD
    // Hybrid GPU-hot + CPU-cold MoE overlap (NEUTR_CPU_MOE=1 default when exec_mode==1 && pinned cold arena; =0 forces pure PCIe DMA).
    {
      const char* ev_cpu_moe = getenv("NEUTR_CPU_MOE");
      const bool want_cpu_moe = (STRATA_HAS_Q38_CPU_MOE != 0) &&
                                cfg.use_pinned_cold_arena &&
                                (eng->stats.pinned_arena_active == 1) &&
                                !(ev_cpu_moe && atoi(ev_cpu_moe) == 0);
      if (want_cpu_moe) {
        const char* ev_max_m = getenv("NEUTR_CPU_MOE_MAX_M");
        const char* ev_promo = getenv("NEUTR_CPU_MOE_PROMO_CAP");
        const int32_t max_m = std::max<int32_t>(1, std::min<int32_t>(32, std::min<int32_t>(MB, (ev_max_m && ev_max_m[0]) ? atoi(ev_max_m) : 32)));
        const int32_t promo_cap = std::max<int32_t>(
            0, std::min<int32_t>(Qwen38Engine::kMaxCpuPromoPerLayer,
                                 (ev_promo && ev_promo[0]) ? atoi(ev_promo) : 1));
        const size_t H_sz = static_cast<size_t>(cfg.hidden);
        eng->cpu_moe_cap_m = max_m;
        eng->cpu_moe_max_m = max_m;
        eng->cpu_moe_promo_cap = promo_cap;
        CUDA_CHECK(cudaStreamCreateWithFlags(&eng->promo_stream, cudaStreamNonBlocking));
        for (int i = 0; i < Qwen38Engine::kMaxOverlapEvents; ++i) {
          CUDA_CHECK(cudaEventCreateWithFlags(&eng->ev_promo_done_l[i], cudaEventDisableTiming));
        }
        CUDA_CHECK(cudaMallocHost(&eng->h_sel_weights_pinned, static_cast<size_t>(max_m) * 16 * sizeof(float)));
        CUDA_CHECK(cudaMallocHost(&eng->h_cpu_moe_x_pinned, static_cast<size_t>(max_m) * H_sz * sizeof(float)));
        CUDA_CHECK(cudaMallocHost(&eng->h_cpu_moe_out_pinned, static_cast<size_t>(max_m) * H_sz * sizeof(float)));
        CUDA_CHECK(cudaMallocHost(&eng->h_cpu_miss_mask_pinned, static_cast<size_t>(max_m) * 16 * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&eng->d_cpu_moe_out, static_cast<size_t>(max_m) * H_sz * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&eng->d_cpu_miss_mask, static_cast<size_t>(max_m) * 16 * sizeof(uint8_t)));
#if STRATA_HAS_Q38_CPU_MOE
        eng->cpu_moe_jobs.reserve(512);
        eng->cpu_moe_pool.init();
#endif
        eng->cpu_moe_enabled = true;
        fprintf(stderr, "[STRATA-CPU-MOE] Hybrid GPU-hot + CPU-cold MoE overlap ENABLED (max_m=%d, promo_cap=%d, act_buf=%.1f KiB)\n",
                max_m, promo_cap, static_cast<double>(static_cast<size_t>(max_m) * H_sz * sizeof(float)) / 1024.0);
      } else if (cfg.use_pinned_cold_arena && eng->stats.pinned_arena_active == 1) {
        fprintf(stderr, "[STRATA-CPU-MOE] Disabled (compiled=%d, NEUTR_CPU_MOE=%s) -> pure PCIe DMA fallback\n",
                STRATA_HAS_Q38_CPU_MOE, (ev_cpu_moe && ev_cpu_moe[0]) ? ev_cpu_moe : "default");
      }
    }
#endif

    eng->stats.strata_total_slots = total_slots;
    eng->stats.cold_experts_host_ram_bytes = total_expert_bytes_all;
    fprintf(stderr,
            "[STRATA-TIERED-CACHE] Active: %lld hot expert slots (%.2f GiB VRAM pool, budget=%.2f GiB, cold_ram=%.2f GiB, pinned_arena=%d)\n",
            static_cast<long long>(total_slots),
            static_cast<double>(pool_total) / (1024.0 * 1024.0 * 1024.0),
            static_cast<double>(eng->cfg.vram_budget_bytes) / (1024.0 * 1024.0 * 1024.0),
            static_cast<double>(total_expert_bytes_all) / (1024.0 * 1024.0 * 1024.0),
            eng->stats.pinned_arena_active);
  }

  eng->stats.backbone_vram_bytes = static_cast<int64_t>(eng->d_backbone_bytes);
  size_t extra_moe_vram_bytes = 0;
#if defined(__CUDACC__) && !defined(STRATA_HIP_AMD)
  if (eng->mix1_moe_pack.loaded) extra_moe_vram_bytes += eng->mix1_moe_pack.payload_bytes;
  if (eng->sbm_pack.d_payload != nullptr) extra_moe_vram_bytes += eng->sbm_pack.payload_bytes;
#endif
  eng->stats.experts_vram_bytes = static_cast<int64_t>(eng->d_experts_bytes + eng->d_bypass_bytes + extra_moe_vram_bytes);
  eng->stats.state_vram_bytes = static_cast<int64_t>(eng->d_state_bytes);
  eng->stats.mtp_vram_bytes = static_cast<int64_t>(eng->d_mtp_bytes);
  eng->stats.total_vram_bytes = eng->stats.backbone_vram_bytes + eng->stats.experts_vram_bytes +
                                eng->stats.state_vram_bytes + eng->stats.mtp_vram_bytes;
  if (!eng->layers.empty()) {
    const auto& L0 = eng->layers[0];
    fprintf(stderr,
            "[STRATA-HC-INFO] hc_count=%d hc_lowrank=%d hidden=%d "
            "hc_attn_down(qtype=%d,p5=%u,rows=%d,cols=%d) "
            "hc_attn_up(qtype=%d,p5=%u,rows=%d,cols=%d) "
            "hc_ffn_down(qtype=%d,p5=%u) hc_ffn_up(qtype=%d,p5=%u)\n",
            cfg.hc_count, cfg.hc_lowrank, cfg.hidden,
            L0.hc_attn_down.qtype, static_cast<unsigned>(L0.hc_attn_down.p5_bf16_active),
            L0.hc_attn_down.rows, L0.hc_attn_down.cols,
            L0.hc_attn_up.qtype, static_cast<unsigned>(L0.hc_attn_up.p5_bf16_active),
            L0.hc_attn_up.rows, L0.hc_attn_up.cols,
            L0.hc_ffn_down.qtype, static_cast<unsigned>(L0.hc_ffn_down.p5_bf16_active),
            L0.hc_ffn_up.qtype, static_cast<unsigned>(L0.hc_ffn_up.p5_bf16_active));
  }
  eng->refresh_hyperdrive_stats_on_gpu_thread();
  strata_host_malloc_trim();
  return true;
#else
  fprintf(stderr, "strata_qwen38_flash compiled without CUDA support\n");
  return false;
#endif
}

}  // namespace strata
#endif  // QWEN_FLASH_SEC_LOADER_INIT
