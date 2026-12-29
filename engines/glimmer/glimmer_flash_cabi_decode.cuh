// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// glimmer_flash_cabi_decode.cuh — C ABI Sections 3-4: AR Decode, Batching & DFlash-2
//
// Part of the single-TU modular decomposition of `strata_glimmer_flash.cu`.
// Included strictly in order by `strata_glimmer_flash.cu` so the 42 Glimmer
// kernel headers (non-template __global__) and `neutr_splines.cuh`
// (__constant__ c_spline_meta) keep exact single-TU linkage and 0 B spills.
// =============================================================================
#pragma once

extern "C" {

// -----------------------------------------------------------------------------
// 3. Autoregressive Decode & Continuous Batching (B = 1..32)
// -----------------------------------------------------------------------------

GLIMMER_API int32_t glimmer_decode_step(
    GlimmerHandle* h,
    int32_t tok,
    float* out_logits_or_null) {
  if (!h) return GLIMMER_ERR_INVALID_ARG;
  if (h->slot_needs_async_grammar(0)) {
    const int32_t sid0 = 0;
    int32_t out_tok = -1;
    const int32_t rc = glimmer_slot_decode_batch(
        h, 1, &sid0, &tok, nullptr, &out_tok, out_logits_or_null);
    return (rc < 0) ? rc : out_tok;
  }
  const auto t0 = GlimmerHandle::Clock::now();
  const int32_t next_tok = h->run_decode_m1_slot0(tok, out_logits_or_null);
  if (next_tok < 0) return next_tok;
  const auto t1 = GlimmerHandle::Clock::now();
  h->decode_ms_total     += std::chrono::duration<double, std::milli>(t1 - t0).count();
  h->decode_tokens_total += 1;
  return next_tok;
}

GLIMMER_API int32_t glimmer_slot_decode_batch(
    GlimmerHandle* h,
    int32_t n_active,
    const int32_t* slot_ids,
    const int32_t* in_tokens,
    const GlimmerSamplingParams* sampling_or_null,
    int32_t* out_tokens,
    float* out_logits_or_null) {
  using namespace glimmer_engine;
  if (!h || n_active <= 0 || n_active > h->max_slots || !slot_ids || !in_tokens || !out_tokens) {
    return GLIMMER_ERR_INVALID_ARG;
  }

  if (n_active == 1 && slot_ids[0] == 0 && !h->slot_needs_async_grammar(0) &&
      (sampling_or_null == nullptr || sampling_or_null[0].temperature <= 0.0f)) {
    const int32_t nt = glimmer_decode_step(h, in_tokens[0], out_logits_or_null);
    if (nt < 0) return nt;
    out_tokens[0] = nt;
    return GLIMMER_OK;
  }
  if (h->is_kivi2_mode()) {
    if (h->is_tp()) return GLIMMER_ERR_UNSUPPORTED;
    if (n_active == 1 && slot_ids[0] == 0 && !h->slot_needs_async_grammar(0) &&
        out_logits_or_null == nullptr && sampling_or_null != nullptr) {
      const auto& sp = sampling_or_null[0];
      const int32_t nt = h->run_decode_m1_slot0_sampled(
          in_tokens[0], sp.temperature, sp.top_p, sp.top_k, sp.min_p, 0x9E3779B97F4A7C15ULL);
      if (nt < 0) return nt;
      out_tokens[0] = nt;
      return GLIMMER_OK;
    }
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
    if (!h->kivi2_rt.ready) return GLIMMER_ERR_STATE;
#endif
    for (int32_t b = 0; b < n_active; ++b) {
      for (int32_t b2 = 0; b2 < b; ++b2) {
        if (slot_ids[b2] == slot_ids[b]) return GLIMMER_ERR_INVALID_ARG;
      }
    }
  }

  int32_t h_pos[kMaxSlots];
  int32_t h_req_toks[kMaxSlots];
  bool any_sampled = false, any_mask = false, any_w8_pen = false, any_w8_pda = false, any_w8_lp = false;
  bool any_async_gram = false;
  for (int32_t b = 0; b < n_active; ++b) {
    const int32_t sid = slot_ids[b];
    if (sid < 0 || sid >= h->max_slots) return GLIMMER_ERR_INVALID_ARG;
    if (sid == 0) h->flush_pending_ar_taps_slot0();
    h_pos[b] = h->slot_seq_len[sid];
    if (h_pos[b] >= h->max_ctx) return GLIMMER_ERR_STATE;
    h_req_toks[b] = h_pos[b] + 1;
    if (!h->is_tp()) {
      if (!h->ensure_kv_cap_for_mode(sid, h_pos[b] + 1, h->stream)) return GLIMMER_ERR_OOM;
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
      if (h->is_qsa4m_mode() && h->qsa4m.ready) {
        if (!h->qsa4m.ensure_slot_capacity(sid, h_pos[b] + 1, h->stream)) return GLIMMER_ERR_OOM;
      } else if (h->is_superluminal_tier() && h->kv_mode == GLIMMER_KV_QSA && h->qsa_cache.ready) {
        if (!h->qsa_cache.ensure_slot_capacity(sid, h_pos[b] + 1, h->stream)) return GLIMMER_ERR_OOM;
      }
#endif
    }
    if (sampling_or_null != nullptr && sampling_or_null[b].temperature > 0.0f) any_sampled = true;
    if (h->d_logit_mask[sid] != nullptr) any_mask = true;
    const bool slot_ag = h->slot_needs_async_grammar(sid);
    if (slot_ag) any_async_gram = true;
    if (!slot_ag && h->wave8_pda_is_dead_or_desynced(sid)) return GLIMMER_ERR_STATE;
    if (h->slot_needs_wave8_penalties(sid)) {
      h->wave8_update_penalty_history(sid, &in_tokens[b], 1);
      any_w8_pen = true;
    }
    if (!slot_ag && h->slot_needs_wave8_warp_pda(sid)) any_w8_pda = true;
    if (h->slot_needs_wave8_logprobs(sid)) any_w8_lp = true;
  }
  if (h->is_tp()) {
    if (!h->tp->ensure_slots_capacity_batch(n_active, slot_ids, h_req_toks)) return GLIMMER_ERR_OOM;
  }

  const auto t0 = GlimmerHandle::Clock::now();
  const bool need_logits   = (out_logits_or_null != nullptr) || any_sampled || any_mask || any_w8_pen || any_w8_pda || any_w8_lp || any_async_gram;
  const bool use_neutr_cap = need_logits && h->use_neutr_splines && h->spline_bank.is_initialized();
  const bool need_post_mod = any_mask || any_w8_pen || any_w8_pda || any_async_gram;

  // Always upload slot_ids/pos_ids to Rank 0 so Wave 7 batched DFlash-2 context KV inject has them in both TP & single-GPU!
  cudaMemcpyAsync(h->d_slot_ids_batch, slot_ids, static_cast<size_t>(n_active) * sizeof(int32_t),
                  cudaMemcpyHostToDevice, h->stream);
  cudaMemcpyAsync(h->d_pos_ids_batch, h_pos, static_cast<size_t>(n_active) * sizeof(int32_t),
                  cudaMemcpyHostToDevice, h->stream);

  const int32_t gm_lane0_cnt = std::min<int32_t>(n_active, neutr_grammar::NEUTR_GM_MAX_LANES);
  if (any_async_gram) {
    cudaMemcpyAsync(h->d_tok_ids, in_tokens, static_cast<size_t>(n_active) * sizeof(int32_t),
                    cudaMemcpyHostToDevice, h->stream);
    // Unit-stride publish (`d_row_offsets == nullptr`, `d_row_counts == nullptr` -> offset = b, count = 1).
    neutr_grammar::k_neutr_grammar_publish_batch<<<static_cast<unsigned>(gm_lane0_cnt), 64u, 0, h->stream>>>(
        h->gm_rt.d_base, gm_lane0_cnt,
        h->d_slot_ids_batch,
        h->gm_rt.d_slot_active, h->gm_rt.d_slot_gen,
        nullptr, nullptr,
        h->d_tok_ids,
        nullptr, nullptr,
        h->gm_rt.d_slot_commit_seq, h->gm_rt.d_slot_emitted_count, h->gm_rt.d_slot_emitted_toks);
    neutr_grammar::k_neutr_grammar_publish_release<<<1u, 32u, 0, h->stream>>>(
        h->gm_rt.d_base, h->gm_rt.d_cur_epoch, gm_lane0_cnt, gm_lane0_cnt, nullptr);
  }

  const int32_t* tok_dev_for_sam = h->d_tok_ids;
  if (h->is_tp()) {
    if (!h->tp->run_decode_batch(
            n_active, in_tokens, slot_ids, h_pos,
            h->has_dflash ? h->d_df2_taps : nullptr,
            need_logits, /*apply_softcap=*/!use_neutr_cap,
            need_logits ? h->d_logits : nullptr,
            (!any_sampled && !need_post_mod && !use_neutr_cap) ? h->d_argmax_ids : nullptr,
            (!any_sampled && !need_post_mod && !use_neutr_cap) ? h->d_argmax_vals : nullptr)) {
      return GLIMMER_ERR_CUDA;
    }
    if (h->tp->graph_captured) h->graph_captured_any = true;
    tok_dev_for_sam = h->tp->ranks[0].d_tok_ids;
    if (use_neutr_cap) {
      (void)glimmer_neutr::launch_neutr_logit_softcap_f32(
          h->spline_bank, h->d_logits, h->d_logits, n_active * h->cfg.vocab_size, h->stream, true);
      if (!any_sampled && !need_post_mod) {
        k_glimmer_argmax_f32<<<n_active, 256, 0, h->stream>>>(
            h->d_logits, h->d_argmax_ids, h->d_argmax_vals, n_active, h->cfg.vocab_size);
      }
    }
  } else {
    cudaMemcpyAsync(h->d_tok_ids, in_tokens, static_cast<size_t>(n_active) * sizeof(int32_t),
                    cudaMemcpyHostToDevice, h->stream);

#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
    if (h->is_kivi2_mode()) {
      if (!h->kivi2_rt.prepare_batch_descs(
              n_active, slot_ids, h->stream, &h->attn_ws,
              glimmer_hw::glimmer_device_profile().effective_sms())) {
        return GLIMMER_ERR_OOM;
      }
    }

    h->enqueue_base_layers_batched(n_active, h->d_tok_ids, h->d_slot_ids_batch, h->d_pos_ids_batch, h->stream);

    if (h->is_kivi2_mode()) {
      // ORBITAL_KIVI2 batched decode attends densely over the INT2 pool (exact), but MUST keep the
      // QSA-4M L1/L2/L3 summaries in sync: fold each slot's staged row b (d_chunk_k row b) into its
      // L1 BEFORE commit_staged_batch appends/seals it (reads old tail [0, tail_len) + row b).
      if (h->kv_mode == GLIMMER_KV_ORBITAL_KIVI2 && h->qsa4m.ready && !h->deterministic) {
        for (int32_t b = 0; b < n_active; ++b) {
          const int32_t sid = slot_ids[b];
          const auto& kst = h->kivi2_rt.slots[sid];
          h->qsa4m.update_from_kivi2_bf16(
              kst.d_tail_k,
              h->kivi2_rt.d_chunk_k + static_cast<size_t>(b) * glimmer_attn::kHkv * glimmer_attn::kHd,
              kst.tail_len, h->kivi2_rt.chunk_cap, kst.n_sealed_blk, sid, 1, h->stream);
        }
      }
      const int32_t krc = h->kivi2_rt.commit_staged_batch(n_active, slot_ids, h->d_h, h->stream);
      if (krc == -1) return GLIMMER_ERR_OOM;
      if (krc != 0) return GLIMMER_ERR_CUDA;
    }

    if (h->is_superluminal_tier() && h->kv_mode == GLIMMER_KV_ORBITAL_QSA && h->qsa4m.ready) {
      for (int32_t b = 0; b < n_active; ++b) {
        h->qsa4m.update_layers(h->kv, 0, kNumGlobLayers, slot_ids[b], nullptr, h_pos[b], 1, 0, h->stream);
        h->hyperprefill_qsa_ws.clamp_slot_sealed_floor(slot_ids[b], h_pos[b]);
      }
    } else if (h->is_superluminal_tier() && h->kv_mode == GLIMMER_KV_QSA && h->qsa_cache.ready) {
      for (int32_t b = 0; b < n_active; ++b) {
        glimmer_qsa::launch_glimmer_qsa_update_all_layers(
            h->kv, h->qsa_cache, slot_ids[b], nullptr, h_pos[b], 1, h->stream);
      }
    } else if (h->is_nope_kv_mode()) {
      for (int32_t b = 0; b < n_active; ++b) {
        h->sync_nope_slot_from_kv(slot_ids[b], h_pos[b] + 1, h->stream);
      }
    }
#else
    h->enqueue_base_layers_batched(n_active, h->d_tok_ids, h->d_slot_ids_batch, h->d_pos_ids_batch, h->stream);
#endif

    const __half* pre_f16 = (n_active >= 1 && n_active <= 64) ? h->tma_f16_ws.d_x_f16 : nullptr;
    h->enqueue_lm_head(h->d_x_norm, n_active, /*slot_for_mask=*/-1, need_logits,
                       !any_sampled && !need_post_mod,
                       h->stream, nullptr, nullptr, false, pre_f16);
  }

  if (any_mask || any_w8_pen || any_w8_pda || any_async_gram) {
    for (int32_t b = 0; b < n_active; ++b) {
      const int32_t sid = slot_ids[b];
      float* row_l = h->d_logits + static_cast<int64_t>(b) * h->cfg.vocab_size;
      if (h->d_logit_mask[sid] != nullptr) {
        dim3 gm(static_cast<unsigned>((h->cfg.vocab_size + 255) / 256), 1u);
        k_glimmer_apply_logit_mask_f32<<<gm, 256, 0, h->stream>>>(
            row_l, h->d_logit_mask[sid], h->logit_mask_words[sid], 1, h->cfg.vocab_size);
      }
      if (h->slot_needs_wave8_penalties(sid)) {
        (void)glimmer_penalties::launch_apply_penalties_sparse(
            row_l, &h->h_pen_cfgs[sid], h->d_pen_cfgs + sid,
            h->d_pen_hist_tokens, h->d_pen_hist_counts, h->d_pen_bias_tokens, h->d_pen_bias_vals,
            nullptr, nullptr, nullptr, 1, 1, h->cfg.vocab_size, h->stream);
        h->wave8_gpu_penalty_steps += 1;
      }
      if (!h->slot_needs_async_grammar(sid) && h->slot_needs_wave8_warp_pda(sid)) {
        h->enqueue_wave8_apply_warp_pda_mask(sid, row_l, h->stream);
      }
    }
    if (any_async_gram) {
      uint32_t h_gm_fc0_fallback = 0u;
      uint32_t* h_gm_fc0_ptr = (h->h_gm_fc_pinned != nullptr) ? h->h_gm_fc_pinned : &h_gm_fc0_fallback;
      *h_gm_fc0_ptr = 0u;
      neutr_grammar::k_neutr_grammar_wait_ready<<<1u, 32u, 0, h->stream>>>(
          h->gm_rt.d_base, h->gm_rt.d_cur_epoch, h->gm_rt.d_fail_closed, nullptr,
          h->gm_rt.wall_clock_khz);
      {
        const dim3 g_gm0(
            static_cast<unsigned>((h->cfg.vocab_size + 255) / 256),
            static_cast<unsigned>(gm_lane0_cnt));
        neutr_grammar::k_neutr_grammar_apply_compact_masks_f32<<<g_gm0, 256u, 0, h->stream>>>(
            h->d_logits, h->cfg.vocab_size, h->cfg.vocab_size, /*row_base=*/0,
            h->gm_rt.d_base, h->gm_rt.d_cur_epoch, h->gm_rt.d_fail_closed, -INFINITY, nullptr);
      }
      cudaMemcpyAsync(h_gm_fc0_ptr, h->gm_rt.d_fail_closed, sizeof(uint32_t),
                      cudaMemcpyDeviceToHost, h->stream);
      {
        const cudaError_t ce_gm0 = cudaStreamSynchronize(h->stream);
        if (ce_gm0 != cudaSuccess) {
          std::fprintf(stderr, "[glimmer] CUDA sync error at line %d: %s\n", __LINE__, cudaGetErrorString(ce_gm0));
          return GLIMMER_ERR_CUDA;
        }
      }
      if (*h_gm_fc0_ptr != 0u) {
        return GLIMMER_ERR_STATE;
      }
      if (n_active > neutr_grammar::NEUTR_GM_MAX_LANES) {
        uint32_t h_gm_fc1_fallback = 0u;
        uint32_t* h_gm_fc1_ptr = (h->h_gm_fc_pinned != nullptr) ? h->h_gm_fc_pinned : &h_gm_fc1_fallback;
        *h_gm_fc1_ptr = 0u;
        const int32_t gm_lane1_cnt = n_active - neutr_grammar::NEUTR_GM_MAX_LANES;
        neutr_grammar::k_neutr_grammar_publish_batch<<<static_cast<unsigned>(gm_lane1_cnt), 64u, 0, h->stream>>>(
            h->gm_rt.d_base, gm_lane1_cnt,
            h->d_slot_ids_batch + neutr_grammar::NEUTR_GM_MAX_LANES,
            h->gm_rt.d_slot_active, h->gm_rt.d_slot_gen,
            nullptr, nullptr,
            h->d_tok_ids + neutr_grammar::NEUTR_GM_MAX_LANES,
            nullptr, nullptr,
            h->gm_rt.d_slot_commit_seq, h->gm_rt.d_slot_emitted_count, h->gm_rt.d_slot_emitted_toks);
        neutr_grammar::k_neutr_grammar_publish_release<<<1u, 32u, 0, h->stream>>>(
            h->gm_rt.d_base, h->gm_rt.d_cur_epoch, gm_lane1_cnt, gm_lane1_cnt, nullptr);
        neutr_grammar::k_neutr_grammar_wait_ready<<<1u, 32u, 0, h->stream>>>(
            h->gm_rt.d_base, h->gm_rt.d_cur_epoch, h->gm_rt.d_fail_closed, nullptr,
            h->gm_rt.wall_clock_khz);
        {
          const dim3 g_gm1(
              static_cast<unsigned>((h->cfg.vocab_size + 255) / 256),
              static_cast<unsigned>(gm_lane1_cnt));
          neutr_grammar::k_neutr_grammar_apply_compact_masks_f32<<<g_gm1, 256u, 0, h->stream>>>(
              h->d_logits + static_cast<size_t>(neutr_grammar::NEUTR_GM_MAX_LANES) * static_cast<size_t>(h->cfg.vocab_size),
              h->cfg.vocab_size, h->cfg.vocab_size, /*row_base=*/0,
              h->gm_rt.d_base, h->gm_rt.d_cur_epoch, h->gm_rt.d_fail_closed, -INFINITY, nullptr);
        }
        cudaMemcpyAsync(h_gm_fc1_ptr, h->gm_rt.d_fail_closed, sizeof(uint32_t),
                        cudaMemcpyDeviceToHost, h->stream);
        {
          const cudaError_t ce_gm1 = cudaStreamSynchronize(h->stream);
          if (ce_gm1 != cudaSuccess) {
            std::fprintf(stderr, "[glimmer] CUDA sync error at line %d: %s\n", __LINE__, cudaGetErrorString(ce_gm1));
            return GLIMMER_ERR_CUDA;
          }
        }
        if (*h_gm_fc1_ptr != 0u) {
          return GLIMMER_ERR_STATE;
        }
      }
    }
    if (!any_sampled) {
      k_glimmer_argmax_f32<<<n_active, 256, 0, h->stream>>>(
          h->d_logits, h->d_argmax_ids, h->d_argmax_vals, n_active, h->cfg.vocab_size);
    }
  }

  if (h->has_dflash) {
    if (n_active > 1 && h->d_inj_new_kv_len != nullptr) {
      int32_t h_new_kv[kMaxSlots];
      for (int32_t b = 0; b < n_active; ++b) h_new_kv[b] = h_pos[b] + 1;
      cudaMemcpyAsync(h->d_inj_new_kv_len, h_new_kv, static_cast<size_t>(n_active) * sizeof(int32_t),
                      cudaMemcpyHostToDevice, h->stream);
      h->dflash.enqueue_inject_context_kv_batched(
          h->d_df2_taps, h->d_slot_ids_batch, h->d_pos_ids_batch, n_active,
          h->df2_is_neutr, h->df2_spline_tbl, h->stream);
      h->dflash.rollback_kv_batch(h->d_slot_ids_batch, h->d_inj_new_kv_len, n_active, h->stream);
    } else {
      for (int32_t b = 0; b < n_active; ++b) {
        const int32_t sid = slot_ids[b];
        h->dflash.enqueue_inject_context_kv(
            sid, h->d_df2_taps + static_cast<size_t>(b) * kDFlashTaps * kHidden,
            1, nullptr, h_pos[b], h->df2_is_neutr, h->df2_spline_tbl, h->stream);
        h->dflash.rollback_kv(sid, h_pos[b] + 1, h->stream);
      }
    }
  }
  if (h->sam_ready && h->use_sam) {
    for (int32_t b = 0; b < n_active; ++b) {
      const int32_t sid = slot_ids[b];
      if (h->slot_sam_len[sid] == h_pos[b]) {
        h->sam_pool.enqueue_ingest(sid, tok_dev_for_sam + b, 1, h->stream);
        h->slot_sam_len[sid] = h_pos[b] + 1;
      }
    }
  }
  if (!h->is_tp() && h->is_superluminal_tier() && h->dynctx.active) {
    const auto lmv = h->lm_weight_view();
    for (int32_t b = 0; b < n_active; ++b) {
      h->dynctx.ingest_and_pack_gpu(lmv, slot_ids[b], h->d_tok_ids + b, 1, h->stream, 64);
    }
  }

  // Wave 7 Zero-Host-D2H GPU Stateless Gumbel-Max Sampling:
  // Never copy [B, 202048] FP32 logits (up to 25.9 MB!) D2H just to sample on CPU!
  if (any_sampled) {
    BatchRowSampleDesc h_descs[kMaxSlots];
    for (int32_t b = 0; b < n_active; ++b) {
      const GlimmerSamplingParams sp = sampling_or_null[b];
      h_descs[b].req_seed    = (sp.seed != 0ULL) ? sp.seed : 0x9E3779B97F4A7C15ULL;
      h_descs[b].temperature = sp.temperature;
      h_descs[b].top_p       = (sp.top_p > 0.0f && sp.top_p <= 1.0f) ? sp.top_p : 1.0f;
      h_descs[b].min_p       = (sp.min_p > 0.0f && sp.min_p < 1.0f) ? sp.min_p : 0.0f;
      h_descs[b].top_k       = (sp.top_k > 0) ? sp.top_k : 0;
      h_descs[b].abs_pos     = h_pos[b];
      h_descs[b].pad0        = 0;
    }
    cudaMemcpyAsync(h->d_batch_sample_descs, h_descs,
                    static_cast<size_t>(n_active) * sizeof(BatchRowSampleDesc),
                    cudaMemcpyHostToDevice, h->stream);
    k_glimmer_sample_gumbel_rows_f32<<<static_cast<unsigned>(n_active), 256u, 0, h->stream>>>(
        h->d_logits, h->d_batch_sample_descs, h->d_argmax_ids, n_active, h->cfg.vocab_size);
  }
  if (any_async_gram) {
    neutr_grammar::k_neutr_grammar_record_commit_batch<<<static_cast<unsigned>(gm_lane0_cnt), 64u, 0, h->stream>>>(
        h->gm_rt.d_cur_epoch, gm_lane0_cnt,
        h->d_slot_ids_batch,
        nullptr, h->d_argmax_ids, /*emitted_stride=*/1,
        h->gm_rt.d_slot_commit_seq, h->gm_rt.d_slot_emitted_count, h->gm_rt.d_slot_emitted_toks,
        /*static_n_emitted=*/1, h->gm_rt.d_fail_closed);
    if (n_active > neutr_grammar::NEUTR_GM_MAX_LANES) {
      const int32_t gm_lane1_cnt = n_active - neutr_grammar::NEUTR_GM_MAX_LANES;
      neutr_grammar::k_neutr_grammar_record_commit_batch<<<static_cast<unsigned>(gm_lane1_cnt), 64u, 0, h->stream>>>(
          h->gm_rt.d_cur_epoch, gm_lane1_cnt,
          h->d_slot_ids_batch + neutr_grammar::NEUTR_GM_MAX_LANES,
          nullptr, h->d_argmax_ids + neutr_grammar::NEUTR_GM_MAX_LANES, /*emitted_stride=*/1,
          h->gm_rt.d_slot_commit_seq, h->gm_rt.d_slot_emitted_count, h->gm_rt.d_slot_emitted_toks,
          /*static_n_emitted=*/1, h->gm_rt.d_fail_closed);
    }
  }
  GlimmerWave8TopLogprobsResult h_batch_lp[kMaxSlots]{};
  if (any_w8_lp) {
    for (int32_t b = 0; b < n_active; ++b) {
      const int32_t sid = slot_ids[b];
      if (h->slot_needs_wave8_logprobs(sid)) {
        const float temp = (sampling_or_null != nullptr && sampling_or_null[b].temperature > 1.0e-5f)
                               ? sampling_or_null[b].temperature : 1.0f;
        h->enqueue_wave8_extract_top_logprobs_single(
            sid, h->d_logits + static_cast<int64_t>(b) * h->cfg.vocab_size,
            h->d_argmax_ids + b, 1.0f / temp, h->stream, &h_batch_lp[b]);
      }
    }
  }
  if (out_logits_or_null != nullptr) {
    const size_t logits_tot = static_cast<size_t>(n_active) * h->cfg.vocab_size;
    cudaMemcpyAsync(out_logits_or_null, h->d_logits, logits_tot * sizeof(float),
                    cudaMemcpyDeviceToHost, h->stream);
  }
  cudaMemcpyAsync(out_tokens, h->d_argmax_ids,
                  static_cast<size_t>(n_active) * sizeof(int32_t),
                  cudaMemcpyDeviceToHost, h->stream);
  {
    const cudaError_t ce_sync = cudaStreamSynchronize(h->stream);
    if (ce_sync != cudaSuccess) {
      std::fprintf(stderr, "[glimmer] CUDA sync error at line %d: %s\n", __LINE__, cudaGetErrorString(ce_sync));
      return GLIMMER_ERR_CUDA;
    }
  }

  bool any_pda_fail = false;
  for (int32_t b = 0; b < n_active; ++b) {
    const int32_t sid = slot_ids[b];
    if (out_tokens[b] < 0 || out_tokens[b] >= h->cfg.vocab_size) {
      any_pda_fail = true;
      continue;
    }
    if (h->slot_needs_wave8_logprobs(sid)) h->wave8_push_top_logprob_host(sid, h_batch_lp[b]);
    if (!h->slot_needs_async_grammar(sid) && h->slot_needs_wave8_warp_pda(sid) &&
        !h->wave8_advance_pda_after_emit(sid, out_tokens[b])) {
      any_pda_fail = true;
      continue;
    }
    h->slot_seq_len[sid] = h_pos[b] + 1;
    h->record_slot_tokens(sid, &in_tokens[b], 1);
  }
  if (any_pda_fail) return GLIMMER_ERR_STATE;
  if ((h->wave8_flags & GLIMMER_W8_FLAG_CHUNKED_BATCH_B64) != 0ULL) {
    h->wave8_chunked_batch_steps += 1;
  }

  const auto t1 = GlimmerHandle::Clock::now();
  h->decode_ms_total     += std::chrono::duration<double, std::milli>(t1 - t0).count();
  h->decode_tokens_total += static_cast<uint64_t>(n_active);
  return GLIMMER_OK;
}

// -----------------------------------------------------------------------------
// 4. Native DFlash-2 Speculative Decoding (Wave 4 Conditional CUDA 13.0 WHILE+IF DevLoop!)
//    - Greedy: Lossless SPEC_GREEDY_TREE16 (:8085 SAFE & :8086 TURBO/EXTREME) + CHAIN (OFF)
//    - Sampled: SPEC_SAMPLED_REJECTION (OFF), SPEC_SAMPLED_ZE (:8085 exact 0.0 KL),
//               SPEC_HYPERDRIVE_MZE (:8086 Hyperdrive) + OKC + Grace C2C + Shared SAM!
// -----------------------------------------------------------------------------

static int32_t run_spec_devloop_slot0(
    GlimmerHandle* h,
    int32_t anchor_tok,
    int32_t k_verify,
    int32_t max_rounds,
    float temperature,
    float top_p,
    int32_t top_k,
    float min_p,
    uint64_t* rng_state,
    const int32_t* eos_ids_or_null,
    int32_t n_eos,
    int32_t* out_tokens,
    int32_t max_out_tokens,
    int32_t* out_n_tokens,
    int32_t* out_accepted) {
  using namespace glimmer_engine;
  if (!h || !out_tokens || max_out_tokens <= 0) return GLIMMER_ERR_INVALID_ARG;
  if (out_n_tokens) *out_n_tokens = 0;
  if (out_accepted) *out_accepted = 0;

  const uint64_t seed_in = (rng_state && *rng_state != 0ULL) ? *rng_state : 0x9E3779B97F4A7C15ULL;

  // Helper: clean M=1 fallback (used when no DFlash-2, grammar mask attached [P0-8], or 1 tok left [P0-5]!)
  auto run_m1_fallback = [&]() -> int32_t {
    if (h->slot_needs_async_grammar(0)) {
      const int32_t sid0 = 0;
      GlimmerSamplingParams sp{};
      sp.temperature    = temperature;
      sp.top_p          = top_p;
      sp.top_k          = top_k;
      sp.min_p          = min_p;
      sp.repeat_penalty = 1.0f;
      sp.seed           = seed_in;
      int32_t out_tok = -1;
      const int32_t rc = glimmer_slot_decode_batch(
          h, 1, &sid0, &anchor_tok,
          (temperature > 0.0f) ? &sp : nullptr,
          &out_tok, nullptr);
      if (rc < 0) return rc;
      out_tokens[0] = out_tok;
      if (out_n_tokens) *out_n_tokens = 1;
      return out_tok;
    }
    if (temperature > 0.0f) {
      // Wave 7: Run stateless Gumbel-Max directly on GPU (0 D2H logit copy vs 808 KB + 1.5-3 ms CPU loop!)
      const auto t0_fb = GlimmerHandle::Clock::now();
      const int32_t tok = h->run_decode_m1_slot0_sampled(
          anchor_tok, temperature, top_p, top_k, min_p, seed_in);
      if (tok < 0) return tok;
      const auto t1_fb = GlimmerHandle::Clock::now();
      h->decode_ms_total     += std::chrono::duration<double, std::milli>(t1_fb - t0_fb).count();
      h->decode_tokens_total += 1;
      out_tokens[0] = tok;
      if (out_n_tokens) *out_n_tokens = 1;
      return tok;
    }
    const int32_t nt = glimmer_decode_step(h, anchor_tok, nullptr);
    if (nt < 0) return nt;
    out_tokens[0] = nt;
    if (out_n_tokens) *out_n_tokens = 1;
    return nt;
  };

  const bool need_async_gram = h->slot_needs_async_grammar(0);

  if (!need_async_gram && h->wave8_pda_is_dead_or_desynced(0)) {
    return GLIMMER_ERR_STATE;
  }

  // Precedence: (1) WarpPDA when active without async grammar;
  //             (2) Async grammar executes full W > 1 SpecDevLoop below.
  if (h->slot_needs_wave8_warp_pda(0) && !need_async_gram) {
    if (h->has_dflash &&
        h->d_logit_mask[0] == nullptr &&
        !h->slot_needs_wave8_penalties(0) && !h->slot_needs_wave8_logprobs(0) &&
        max_out_tokens > 1) {
      const auto t0_pda = GlimmerHandle::Clock::now();
      const int32_t pda_rc = h->run_wave8_warppda_forced_splice_slot0(
          anchor_tok, k_verify, eos_ids_or_null, n_eos,
          out_tokens, max_out_tokens, out_n_tokens, out_accepted,
          temperature, seed_in, max_rounds, top_p, top_k, min_p);
      if (pda_rc >= 0) {
        const auto t1_pda = GlimmerHandle::Clock::now();
        h->decode_ms_total += std::chrono::duration<double, std::milli>(t1_pda - t0_pda).count();
        h->decode_tokens_total += static_cast<uint64_t>(out_n_tokens ? *out_n_tokens : 1);
        return pda_rc;
      }
      if (pda_rc == GLIMMER_ERR_STATE || pda_rc == GLIMMER_ERR_OOM || pda_rc == GLIMMER_ERR_CUDA) {
        return pda_rc;
      }
    }
    return run_m1_fallback();
  }

  // P0-8: Force clean M=1 decode when no DFlash-2 or external grammar logit mask is active.
  // GPU penalties/logit_bias & exact top_logprobs run inside spec_devloop via GlimmerSpecPenLogprobHooks.
  if (!h->has_dflash || !h->spec_runner || h->d_logit_mask[0] != nullptr) {
    return run_m1_fallback();
  }

#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
  // Guard bounded Global NoPE VMM (narmer-orbital / narmer-nope): M>1 SpecDevLoop verify
  // writes past page 0 staging buffer, so route cleanly to M=1 NoPe-Gist decode!
  if (h->is_nope_kv_mode() && h->narmer_bounded_global_vmm) {
    return run_m1_fallback();
  }
#endif

  const bool need_spec_pen = h->slot_needs_wave8_penalties(0);
  const bool need_spec_lp  = h->slot_needs_wave8_logprobs(0);
  if (need_spec_lp && (!h->d_wave8_spec_logprobs || !h->d_wave8_spec_logprobs_count)) {
    return run_m1_fallback();
  }

#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
  if (h->is_kivi2_mode() && !h->kivi2_rt.ready) return GLIMMER_ERR_STATE;
#endif
  h->flush_pending_ar_taps_slot0();
  h->check_graph_invalidation();

  const int32_t pos0 = h->slot_seq_len[0];
  const int32_t rem_ctx = h->max_ctx - pos0;
  if (rem_ctx <= 0) return GLIMMER_ERR_STATE;

  // Wave 9: Hard K=15 invariant under OmniTrie-64 (Wave 8 [F5-3] K*=7 shrink deleted!)
  bool w8_k_overridden = false;
  int32_t eff_k = h->resolve_adaptive_k_star(0, k_verify, &w8_k_overridden, /*omnitrie_eligible=*/(temperature <= glimmer::kSpecGreedyTempEps));
  if (w8_k_overridden) {
    h->wave8_adaptive_k_star_overrides += 1;
  }
  int32_t eff_max_out = std::min<int32_t>({max_out_tokens, rem_ctx, h->spec_state.max_gen});
  if (need_spec_lp) {
    eff_max_out = std::min<int32_t>(eff_max_out, GlimmerHandle::kWave8SpecLogprobsCap);
  }
  int32_t eff_rounds  = std::max<int32_t>(1, max_rounds);

  if (rem_ctx <= 1 || eff_max_out <= 1) {
    return run_m1_fallback();
  }

  // Build round config first (selecting OmniTrie-64 / CascadeDF2 / Tree-16 / ZE / MZE / Chain)
  glimmer::GlimmerSpecRoundConfig rcfg = h->make_spec_round_cfg(
      eff_k, eff_rounds, eff_max_out, temperature, top_p, top_k, min_p,
      seed_in, eos_ids_or_null, n_eos);

  // Guard Reflexive Hyper-Flash (M=64 headroom) & CascadeDF2 (M=32 or Grace W=64 headroom) against context edge!
  if (rcfg.enable_cascade_df2 && rcfg.hyperflash_max_hops >= 3 &&
      !(eff_max_out > kMaxSpecBlock && rem_ctx >= kMaxHyperFlashBlock &&
        pos0 + eff_max_out + kMaxHyperFlashBlock <= h->max_ctx)) {
    rcfg.hyperflash_max_hops     = 2;
    rcfg.hyperflash_cfg.max_hops = 2;
  }
  const bool cascade_w64_eligible =
      rcfg.enable_cascade_df2 && !need_async_gram &&
      (h->spec_runner != nullptr && h->spec_runner->d_grace_mailbox != nullptr);
  const int32_t cascade_req_m =
      cascade_w64_eligible ? glimmer_wave9::kTree64Nodes : kMaxCascadeBlock;
  if (rcfg.enable_cascade_df2 &&
      !(eff_max_out > kMaxSpecBlock && rem_ctx >= cascade_req_m &&
        pos0 + eff_max_out + cascade_req_m <= h->max_ctx)) {
    rcfg.enable_cascade_df2 = false;
  }

  // Context-edge guard: Whenever rem_ctx < tree64_m_budget (for TREE64) or
  // rem_ctx < kSpecTreeNodes (16, for TREE16/ZE/MZE), fall back cleanly to linear CHAIN/REJECTION
  // with eff_k = min(eff_k, rem_ctx - 1) so verify NEVER writes KV past max_ctx!
  if (rcfg.mode == glimmer::SPEC_GREEDY_TREE64 && rem_ctx < rcfg.tree64_m_budget) {
    rcfg.mode               = glimmer::SPEC_GREEDY_CHAIN;
    rcfg.enable_cascade_df2 = false;
    rcfg.allow_verify_graph = false;
    eff_k                   = std::max<int32_t>(1, std::min<int32_t>(rcfg.draft_k, rem_ctx - 1));
    rcfg.draft_k            = eff_k;
    eff_rounds              = 1;
    rcfg.max_rounds         = 1;
    eff_max_out             = std::min<int32_t>(eff_max_out, rem_ctx);
    rcfg.max_new_tokens     = eff_max_out;
  } else if (glimmer::is_spec_tree_mode(rcfg.mode) && rem_ctx < glimmer::kSpecTreeNodes) {
    rcfg.mode               = (temperature > glimmer::kSpecGreedyTempEps)
                                  ? glimmer::SPEC_SAMPLED_REJECTION
                                  : glimmer::SPEC_GREEDY_CHAIN;
    rcfg.enable_cascade_df2 = false;
    rcfg.allow_verify_graph = false;
    eff_k                   = std::max<int32_t>(1, std::min<int32_t>(rcfg.draft_k, rem_ctx - 1));
    rcfg.draft_k            = eff_k;
    eff_rounds              = 1;
    rcfg.max_rounds         = 1;
    eff_max_out             = std::min<int32_t>(eff_max_out, rem_ctx);
    rcfg.max_new_tokens     = eff_max_out;
  } else if (rem_ctx <= rcfg.draft_k) {
    rcfg.allow_verify_graph = false;
    eff_k                   = std::max<int32_t>(1, std::min<int32_t>(rcfg.draft_k, rem_ctx - 1));
    rcfg.draft_k            = eff_k;
    eff_rounds              = 1;
    rcfg.max_rounds         = 1;
    eff_max_out             = std::min<int32_t>(eff_max_out, rem_ctx);
    rcfg.max_new_tokens     = eff_max_out;
  }

  const bool hf_m64_eligible = rcfg.enable_cascade_df2 && (rcfg.hyperflash_max_hops >= 3);
  const bool cascade_w64_active =
      rcfg.enable_cascade_df2 && !need_async_gram &&
      (h->spec_runner != nullptr && h->spec_runner->d_grace_mailbox != nullptr);
  const int32_t active_verify_m =
      (rcfg.mode == glimmer::SPEC_GREEDY_TREE64) ? rcfg.tree64_m_budget :
      (hf_m64_eligible || cascade_w64_active)    ? kMaxHyperFlashBlock :
      (rcfg.enable_cascade_df2)                  ? kMaxCascadeBlock :
      (glimmer::is_spec_tree_mode(rcfg.mode))    ? glimmer::kSpecTreeNodes :
                                                   (rcfg.draft_k + 1);
  // Set pad_block = 64 whenever SPEC_GREEDY_TREE64, Hyper-Flash M<=64, or CascadeDF2 W=64 is active!
  const int32_t pad_block =
      (rcfg.mode == glimmer::SPEC_GREEDY_TREE64 || hf_m64_eligible || cascade_w64_active)
          ? glimmer_wave9::kTree64Nodes
          : (rcfg.enable_cascade_df2 ? kMaxCascadeBlock : kMaxSpecBlock);

  // Ensure even the FINAL round of a multi-round WHILE burst NEVER writes verify slots past max_ctx!
  if (pos0 + eff_max_out + active_verify_m - 1 > h->max_ctx) {
    const int32_t safe_multi = h->max_ctx - pos0 - active_verify_m + 1;
    if (safe_multi >= 2) {
      eff_max_out         = std::min<int32_t>(eff_max_out, safe_multi);
      rcfg.max_new_tokens = eff_max_out;
    } else {
      eff_rounds          = 1;
      rcfg.max_rounds     = 1;
      eff_max_out         = std::min<int32_t>(eff_max_out, rem_ctx);
      rcfg.max_new_tokens = eff_max_out;
    }
  }
  rcfg.hyperdrive.draft_depth_k = rcfg.draft_k;
  h->wave8_active_k_star_slot0  = rcfg.draft_k;

  // Ensure VMM KV & optional :8086 QSA / QSA-4M pages are pre-mapped across the entire burst BEFORE WHILE graph!
  const int32_t max_burst_kv = std::min<int32_t>(
      h->max_ctx,
      pos0 + ((eff_rounds > 1) ? eff_max_out : 0) + std::max<int32_t>(pad_block, active_verify_m));
  if (h->is_tp()) {
    if (!h->tp->ensure_slot_capacity(0, max_burst_kv)) return GLIMMER_ERR_OOM;
  } else {
    if (!h->ensure_kv_cap_for_mode(0, max_burst_kv, h->stream)) return GLIMMER_ERR_OOM;
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
    if (h->is_qsa4m_mode() && h->qsa4m.ready) {
      if (!h->qsa4m.ensure_slot_capacity(0, max_burst_kv, h->stream)) return GLIMMER_ERR_OOM;
    } else if (h->is_superluminal_tier() && h->kv_mode == GLIMMER_KV_QSA && h->qsa_cache.ready) {
      if (!h->qsa_cache.ensure_slot_capacity(0, max_burst_kv, h->stream)) return GLIMMER_ERR_OOM;
    }
#endif
  }

  // Drain any prior async SAM ingest and ensure initial anchor_tok is ingested before WHILE capture/launch!
  if (h->sam_ready && h->use_sam) {
    h->sam_pool.sync_async_ingest_before_capture(h->stream);
    if (h->slot_sam_len[0] == pos0) {
      cudaMemcpyAsync(h->d_df2_anchor_dev, &anchor_tok, sizeof(int32_t), cudaMemcpyHostToDevice, h->stream);
      h->sam_pool.enqueue_ingest(0, h->d_df2_anchor_dev, 1, h->stream);
      h->slot_sam_len[0] = pos0 + 1;
    }
  }
  if (!h->is_tp() && h->is_superluminal_tier() && h->dynctx.active) {
    (void)h->dynctx.ingest_and_pack_host(h->lm_weight_view(), 0, &anchor_tok, 1, h->stream);
  }

  // If TP (multi-GPU exec_verify graph runs per-round inside GlimmerBaseVerifyCallback!),
  // probe is active, NARMER_NOPE/KIVI2 active, or near context edge, use per-round runner
  const bool can_graph = !h->is_tp() && h->use_graphs &&
                         (rem_ctx > pad_block) && (h->kv_mode != GLIMMER_KV_NARMER_NOPE) &&
                         (h->kv_mode != GLIMMER_KV_NARMER_ORBITAL) &&
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
                         !h->full_prov_bias.enabled &&
#endif
                         !h->is_kivi2_mode();

  const auto t0 = GlimmerHandle::Clock::now();
  glimmer::GlimmerSpecDevLoopResult res{};
  uint64_t io_rng = seed_in;
  cudaError_t ce = cudaSuccess;

  if (!h->is_tp() && h->profile_enabled && !h->profile_done) {
    h->run_profile_m16_breakdown(anchor_tok, pos0);
  }

  // Wave 4-N5 Grace Coherent Cancel Mask: if standalone caller didn't arm active_bits via
  // cancel_mask_reset_burst(), arm slot 0 without clobbering any host-issued cancel_bits/generation!
  if (h->grace_arena.initialized && h->grace_arena.h_cancel != nullptr) {
    const uint32_t cur_act = __atomic_load_n(&h->grace_arena.h_cancel->active_bits, __ATOMIC_ACQUIRE);
    if ((cur_act & 1u) == 0u) {
      __atomic_fetch_or(&h->grace_arena.h_cancel->active_bits, 1u, __ATOMIC_RELEASE);
      glimmer_grace::host_c2c_store_fence();
    }
  }

  struct SpecPenLpHooksGuard {
    GlimmerDevLoopRunnerT* runner;
    explicit SpecPenLpHooksGuard(GlimmerDevLoopRunnerT* r) : runner(r) {}
    ~SpecPenLpHooksGuard() {
      if (runner) runner->clear_penalty_logprob_hooks();
    }
  };
  SpecPenLpHooksGuard hooks_guard(h->spec_runner.get());
  if (need_spec_pen || need_spec_lp) {
    glimmer::GlimmerSpecPenLogprobHooks hooks{};
    if (need_spec_pen) {
      hooks.d_pen_cfgs             = h->d_pen_cfgs;
      hooks.d_pen_hist_tokens      = h->d_pen_hist_tokens;
      hooks.d_pen_hist_counts      = h->d_pen_hist_counts;
      hooks.d_pen_bias_tokens      = h->d_pen_bias_tokens;
      hooks.d_pen_bias_vals        = h->d_pen_bias_vals;
      hooks.pen_num_slots          = h->max_slots;
      hooks.pen_slot_id            = 0;
      hooks.pen_active             = true;
      hooks.include_root_in_prefix = true;
      hooks.d_pen_overflow_cnt     = nullptr;
    }
    if (need_spec_lp) {
      hooks.d_logprobs_out         = h->d_wave8_spec_logprobs;
      hooks.d_logprobs_count       = h->d_wave8_spec_logprobs_count;
      hooks.logprobs_cap           = GlimmerHandle::kWave8SpecLogprobsCap;
      hooks.logprobs_top_k         = h->slot_top_logprobs_k[0];
      hooks.logprobs_active        = true;
    }
    h->spec_runner->set_penalty_logprob_hooks(hooks);
  } else {
    h->spec_runner->clear_penalty_logprob_hooks();
  }

  if (need_async_gram) {
    glimmer::GlimmerSpecAsyncGrammarHooks ag_hooks{};
    ag_hooks.gm_rt            = &h->gm_rt;
    ag_hooks.slot_id          = 0;
    ag_hooks.generation       = h->slot_async_gram_gen[0];
    ag_hooks.d_tree_parent_i8 = h->d_gm_tree_parent_i8;
    h->spec_runner->set_async_grammar_hooks(ag_hooks);
    (void)cudaMemsetAsync(h->gm_rt.d_fail_closed, 0, sizeof(uint32_t), h->stream);
  } else {
    h->spec_runner->clear_async_grammar_hooks();
  }

  std::vector<GlimmerWave8TopLogprobsResult> spec_lp_host;
  auto drain_spec_logprobs_once = [&](int32_t expected_emitted) -> cudaError_t {
    if (!need_spec_lp || expected_emitted <= 0) return cudaSuccess;
    int32_t h_lp_cnt = 0;
    cudaError_t lce = cudaMemcpyAsync(&h_lp_cnt, h->d_wave8_spec_logprobs_count,
                                      sizeof(int32_t), cudaMemcpyDeviceToHost, h->stream);
    if (lce != cudaSuccess) return lce;
    lce = cudaStreamSynchronize(h->stream);
    if (lce != cudaSuccess) return lce;
    const int32_t n_lp = std::max<int32_t>(0, std::min<int32_t>({
        h_lp_cnt, expected_emitted, GlimmerHandle::kWave8SpecLogprobsCap
    }));
    if (n_lp <= 0) return cudaSuccess;
    const size_t base_off = spec_lp_host.size();
    spec_lp_host.resize(base_off + static_cast<size_t>(n_lp));
    lce = cudaMemcpyAsync(spec_lp_host.data() + base_off, h->d_wave8_spec_logprobs,
                          static_cast<size_t>(n_lp) * sizeof(GlimmerWave8TopLogprobsResult),
                          cudaMemcpyDeviceToHost, h->stream);
    if (lce != cudaSuccess) return lce;
    return cudaStreamSynchronize(h->stream);
  };

  if (can_graph) {
    ce = h->spec_runner->run_devloop(
        /*slot_id=*/0, anchor_tok, pos0, rcfg, &io_rng,
        out_tokens, eff_max_out, &res, h->stream,
        /*ext_verify_logits=*/h->d_logits, /*sync_to_host=*/true);
    if (ce == cudaSuccess) {
      h->graph_captured_any = true;
      const uint64_t rds = static_cast<uint64_t>(std::max<int32_t>(1, res.rounds_executed));
      h->wave8_streamk_gemm_dispatches += rds * h->graph_verify_streamk_per_round;
      h->wave8_pdl_attn_dispatches     += rds * h->graph_verify_pdl_per_round;
      if (need_spec_lp && res.n_emitted > 0) {
        ce = drain_spec_logprobs_once(res.n_emitted);
      }
    }
  } else {
    int32_t cur_anc = anchor_tok;
    int32_t cur_pos = pos0;
    int32_t tot_em  = 0;
    int32_t tot_acc = 0;
    int32_t tot_rds = 0;
    int32_t tot_sam = 0;
    int32_t tot_df  = 0;
    bool    hit_eos = false;
    float   last_p1 = -1.0f;
    for (int32_t r = 0; r < eff_rounds && tot_em < eff_max_out; ++r) {
      glimmer::GlimmerSpecRoundConfig r1 = rcfg;
      r1.max_rounds = 1;
      r1.max_new_tokens = eff_max_out - tot_em;
      glimmer::GlimmerSpecDevLoopResult step_res{};
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
      if (h->is_kivi2_mode()) h->kivi2_rt.last_commit_ok = true;
#endif
      ce = h->spec_runner->run_single_round(
          /*slot_id=*/0, cur_anc, cur_pos, r1, &io_rng,
          out_tokens + tot_em, eff_max_out - tot_em, &step_res, h->stream,
          /*use_graph=*/false, /*ext_verify_logits=*/h->d_logits, /*sync_to_host=*/true);
      if (ce != cudaSuccess) {
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
        if (h->is_kivi2_mode()) h->kivi2_rt.clear_pending_verify();
#endif
        break;
      }
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
      if (h->is_kivi2_mode() && !h->kivi2_rt.last_commit_ok) {
        h->kivi2_rt.clear_pending_verify();
        h->check_graph_invalidation();
        if (need_spec_pen) h->slot_pen_hist_synced[0] = false;
        return GLIMMER_ERR_CUDA;
      }
#endif
      if (need_spec_lp && step_res.n_emitted > 0) {
        ce = drain_spec_logprobs_once(step_res.n_emitted);
        if (ce != cudaSuccess) break;
      }
      tot_em  += step_res.n_emitted;
      tot_acc += step_res.n_accepted;
      tot_rds += std::max<int32_t>(1, step_res.rounds_executed);
      tot_sam += step_res.sam_bypass_rounds;
      tot_df  += step_res.dflash_rounds;
      cur_pos  = step_res.new_pos0;
      if (step_res.root_p1 >= 0.0f) last_p1 = step_res.root_p1;
      if (step_res.n_emitted > 0) cur_anc = out_tokens[tot_em - 1];
      if (step_res.stopped || step_res.n_emitted <= 0) { hit_eos = (step_res.stopped != 0); break; }
    }
    res.n_emitted         = tot_em;
    res.n_accepted        = tot_acc;
    res.rounds_executed   = tot_rds;
    res.sam_bypass_rounds = tot_sam;
    res.dflash_rounds     = tot_df;
    res.new_pos0          = cur_pos;
    res.last_tok          = cur_anc;
    res.stopped           = hit_eos ? 1 : 0;
    res.root_p1           = last_p1;
  }
  if (need_spec_pen) {
    h->slot_pen_hist_synced[0] = false;
  }
  if (ce != cudaSuccess) {
    std::fprintf(stderr, "[glimmer] SpecDevLoop CUDA error: %s\n", cudaGetErrorString(ce));
    return GLIMMER_ERR_CUDA;
  }
  if (need_async_gram) {
    uint32_t h_gm_fc_fallback = 0u;
    uint32_t* h_gm_fc_ptr = (h->h_gm_fc_pinned != nullptr) ? h->h_gm_fc_pinned : &h_gm_fc_fallback;
    *h_gm_fc_ptr = 0u;
    cudaError_t ce_gm = cudaMemcpyAsync(h_gm_fc_ptr, h->gm_rt.d_fail_closed,
                                        sizeof(uint32_t), cudaMemcpyDeviceToHost, h->stream);
    if (ce_gm == cudaSuccess) ce_gm = cudaStreamSynchronize(h->stream);
    if (ce_gm != cudaSuccess) {
      std::fprintf(stderr, "[glimmer] CUDA sync error at line %d: %s\n", __LINE__, cudaGetErrorString(ce_gm));
      return GLIMMER_ERR_CUDA;
    }
    if (*h_gm_fc_ptr != 0u) {
      if (out_n_tokens) *out_n_tokens = 0;
      if (out_accepted) *out_accepted = 0;
      return GLIMMER_ERR_STATE;
    }
  }
  if (need_spec_lp) {
    for (const auto& rec : spec_lp_host) {
      h->wave8_push_top_logprob_host(0, rec);
    }
  }
  if (need_spec_pen) {
    h->wave8_gpu_penalty_steps += static_cast<uint64_t>(std::max<int32_t>(1, res.rounds_executed));
  }

  const auto t1 = GlimmerHandle::Clock::now();
  // Stateless RNG invariant: NEVER mutate `*rng_state` back into `req_seed` in ZE/MZE mode so
  // `rounds=1` streaming vs `rounds=4` produces bit-identical output!
  if (rng_state &&
      rcfg.mode != glimmer::SPEC_SAMPLED_ZE &&
      rcfg.mode != glimmer::SPEC_HYPERDRIVE_MZE) {
    *rng_state = io_rng;
  }

  h->slot_seq_len[0]     = res.new_pos0;
  // NEW-P1-1: Clamp Hyper-Prefill QSA-4M sealed watermark to `pos0 & ~63` because speculative
  // decode commits KV tokens >= pos0 without re-sealing block-64 boxes; next Turn prefill catches up!
  h->hyperprefill_qsa_ws.clamp_slot_sealed_floor(0, pos0);
  if (h->is_kivi2_mode()) {
    h->check_graph_invalidation();
  }
  h->slot_sam_len[0]     = res.new_pos0 + 1;  // last committed token (= next anchor) was ingested by runner!
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
  if (h->is_nope_kv_mode() && res.new_pos0 > pos0) {
    h->sync_nope_slot_from_kv(0, res.new_pos0, h->stream);
    (void)cudaStreamSynchronize(h->stream);
  }
#endif
  if (res.n_emitted > 0) h->record_slot_tokens(0, out_tokens, res.n_emitted);
  h->decode_ms_total     += std::chrono::duration<double, std::milli>(t1 - t0).count();
  h->decode_tokens_total += static_cast<uint64_t>(res.n_emitted);
  h->spec_rounds         += static_cast<uint64_t>(std::max<int32_t>(1, res.rounds_executed));
  {
    const int32_t active_verify_m = rcfg.enable_cascade_df2
        ? glimmer_hf_policy::hyperflash_target_m_for_hops(rcfg.hyperflash_max_hops)
        : ((rcfg.mode == glimmer::SPEC_GREEDY_TREE64) ? rcfg.tree64_m_budget : (rcfg.draft_k + 1));
    // P2-9: Feed exact device-accumulated `res.drafts_offered` (from `d_stats->drafted`) so dynamic
    // M16_1HOP / M32 / M48 / M64_SAM_EXTEND bursts report exact drafts_offered!
    h->drafts_offered    += glimmer_hf_policy::compute_burst_drafts_offered(
                                res.rounds_executed, rcfg.draft_k, active_verify_m,
                                res.n_accepted, res.drafts_offered);
  }
  h->drafts_accepted     += static_cast<uint64_t>(res.n_accepted);
  h->sam_hits            += static_cast<uint64_t>(res.sam_bypass_rounds);
  if (rcfg.mode == glimmer::SPEC_GREEDY_TREE64) {
    h->wave8_tree64_omnitrie_steps += static_cast<uint64_t>(std::max<int32_t>(1, res.rounds_executed));
  }
  {
    const float obs_root_p1 =
        (rcfg.mode == glimmer::SPEC_GREEDY_TREE64) ? res.root_p1 : -1.0f;
    const int32_t rds_obs = std::max<int32_t>(1, res.rounds_executed);
    const int32_t avg_acc = (res.n_accepted + (rds_obs >> 1)) / rds_obs;
    const int8_t  b51_budget_ok = (eff_max_out >= h->wave9_ctrl.cfg.b51_min_gen_tokens) ? 1 : 0;
    h->wave9_ctrl.observe_round(0, avg_acc, obs_root_p1, b51_budget_ok, rds_obs, res.sam_bypass_rounds);
  }

  if (out_n_tokens) *out_n_tokens = res.n_emitted;
  if (out_accepted) *out_accepted = res.n_accepted;
  return (res.n_emitted > 0) ? out_tokens[res.n_emitted - 1] : GLIMMER_ERR_STATE;
}

GLIMMER_API int32_t glimmer_dflash_step(
    GlimmerHandle* h,
    int32_t anchor_tok,
    int32_t k_verify,
    int32_t max_rounds,
    const int32_t* eos_ids_or_null,
    int32_t n_eos,
    int32_t* out_tokens,
    int32_t max_out_tokens,
    int32_t* out_n_tokens,
    int32_t* out_accepted) {
  return run_spec_devloop_slot0(
      h, anchor_tok, k_verify, max_rounds,
      /*temperature=*/0.0f, /*top_p=*/1.0f, /*top_k=*/0, /*min_p=*/0.0f,
      /*rng_state=*/nullptr, eos_ids_or_null, n_eos,
      out_tokens, max_out_tokens, out_n_tokens, out_accepted);
}

GLIMMER_API int32_t glimmer_dflash_step_sampled(
    GlimmerHandle* h,
    int32_t anchor_tok,
    int32_t k_verify,
    int32_t max_rounds,
    float temperature,
    float top_p,
    int32_t top_k,
    float min_p,
    uint64_t* rng_state,
    const int32_t* eos_ids_or_null,
    int32_t n_eos,
    int32_t* out_tokens,
    int32_t max_out_tokens,
    int32_t* out_n_tokens,
    int32_t* out_accepted) {
  return run_spec_devloop_slot0(
      h, anchor_tok, k_verify, max_rounds,
      temperature, top_p, top_k, min_p, rng_state,
      eos_ids_or_null, n_eos, out_tokens, max_out_tokens, out_n_tokens, out_accepted);
}

GLIMMER_API int32_t glimmer_dflash_batch_step(
    GlimmerHandle* h,
    int32_t n_active,
    const int32_t* slot_ids,
    const int32_t* anchor_toks,
    int32_t k_verify,
    const GlimmerSamplingParams* sampling_or_null,
    int32_t* out_tokens_flat,
    int32_t max_out_per_slot,
    int32_t* out_n_tokens,
    int32_t* out_accepted) {
  using namespace glimmer_engine;
  if (!h || n_active <= 0 || n_active > h->max_slots || !slot_ids || !anchor_toks ||
      !out_tokens_flat || max_out_per_slot <= 0 || !out_n_tokens || !out_accepted) {
    return GLIMMER_ERR_INVALID_ARG;
  }

  if (h->is_kivi2_mode() && !(n_active == 1 && slot_ids[0] == 0)) {
    return GLIMMER_ERR_UNSUPPORTED;
  }

  auto delegate_to_decode_batch = [&]() -> int32_t {
    int32_t tmp_out[kMaxSlots];
    const int32_t rc = glimmer_slot_decode_batch(
        h, n_active, slot_ids, anchor_toks, sampling_or_null, tmp_out, nullptr);
    if (rc < 0) return rc;
    for (int32_t b = 0; b < n_active; ++b) {
      out_tokens_flat[b * max_out_per_slot] = tmp_out[b];
      out_n_tokens[b] = 1;
      out_accepted[b] = 0;
    }
    return n_active;
  };

  // Audit #2 P0-4: If no DFlash-2 OR max_out_per_slot <= 1, delegate cleanly to decode_batch!
  if (!h->has_dflash || max_out_per_slot <= 1) {
    return delegate_to_decode_batch();
  }

  // Single-active slot 0 routes directly through `glimmer_dflash_step[_sampled]` BEFORE the
  // multi-slot Wave 8 delegation guard so WarpPDA / penalties / logprobs on slot 0 keep full DFlash-2!
  if (n_active == 1 && slot_ids[0] == 0) {
    int32_t nt = 0, na = 0;
    int32_t rc = 0;
    if (sampling_or_null != nullptr && sampling_or_null[0].temperature > 0.0f) {
      uint64_t rng = sampling_or_null[0].seed;
      rc = glimmer_dflash_step_sampled(
          h, anchor_toks[0], k_verify, 1,
          sampling_or_null[0].temperature, sampling_or_null[0].top_p,
          sampling_or_null[0].top_k, sampling_or_null[0].min_p, &rng,
          nullptr, 0, out_tokens_flat, max_out_per_slot, &nt, &na);
    } else {
      rc = glimmer_dflash_step(
          h, anchor_toks[0], k_verify, 1, nullptr, 0,
          out_tokens_flat, max_out_per_slot, &nt, &na);
    }
    if (rc < 0) return rc;
    out_n_tokens[0] = nt;
    out_accepted[0] = na;
    return nt;
  }

  // For B > 1 (or non-slot-0), delegate cleanly if any active slot has logit mask,
  // WarpPDA (without async grammar), GPU penalties, or top_logprobs.
  // Async grammar slots remain on the W > 1 batched speculative path.
  bool any_async_gram = false;
  for (int32_t b = 0; b < n_active; ++b) {
    const int32_t sid = slot_ids[b];
    if (sid < 0 || sid >= h->max_slots) return GLIMMER_ERR_INVALID_ARG;
    const bool slot_ag = h->slot_needs_async_grammar(sid);
    if (slot_ag) any_async_gram = true;
    if (h->d_logit_mask[sid] != nullptr || (!slot_ag && h->slot_needs_wave8_warp_pda(sid)) ||
        h->slot_needs_wave8_penalties(sid) || h->slot_needs_wave8_logprobs(sid)) {
      return delegate_to_decode_batch();
    }
  }
  if (any_async_gram && n_active > neutr_grammar::NEUTR_GM_MAX_LANES) {
    return delegate_to_decode_batch();
  }

  // Compute K clamped to [1..15], Adaptive [F5-3] K*, max_out_per_slot - 1, buffer cap, and rem_ctx - 1
  int32_t max_k_by_buf = (kMaxBatchSpecTokens / n_active) - 1;
  int32_t K = std::min<int32_t>({
      k_verify > 0 ? k_verify : h->hyperdrive_max_k,
      15,
      max_out_per_slot - 1,
      max_k_by_buf});

  int32_t h_pos[kMaxSlots];
  bool any_sampled = false;
  bool any_k_ov = false;
  for (int32_t b = 0; b < n_active; ++b) {
    const int32_t sid = slot_ids[b];
    if (sid == 0) h->flush_pending_ar_taps_slot0();
    h_pos[b] = h->slot_seq_len[sid];
    const int32_t rem_ctx = h->max_ctx - h_pos[b];
    if (rem_ctx <= 0) return GLIMMER_ERR_STATE;
    if (rem_ctx - 1 < K) K = rem_ctx - 1;
    bool slot_ov = false;
    const int32_t sk = h->resolve_adaptive_k_star(sid, k_verify, &slot_ov);
    if (slot_ov) any_k_ov = true;
    if (sk < K) K = sk;
    if (sampling_or_null != nullptr && sampling_or_null[b].temperature > 0.0f) any_sampled = true;
  }
  if (any_k_ov) h->wave8_adaptive_k_star_overrides += 1;
  for (int32_t b = 0; b < n_active; ++b) {
    if (slot_ids[b] == 0) h->wave8_active_k_star_slot0 = K;
  }
  if (K < 1) return delegate_to_decode_batch();

  // Wave 8/9 Chunked Batch B=64 telemetry
  if ((h->wave8_flags & GLIMMER_W8_FLAG_CHUNKED_BATCH_B64) != 0ULL) {
    h->wave8_chunked_batch_steps += 1;
  }

  const int32_t B_stride = K + 1;
  const int32_t M_tot    = n_active * B_stride;
  if (h->is_tp()) {
    int32_t h_req_spec[kMaxSlots];
    for (int32_t b = 0; b < n_active; ++b) h_req_spec[b] = h_pos[b] + B_stride;
    if (!h->tp->ensure_slots_capacity_batch(n_active, slot_ids, h_req_spec)) return GLIMMER_ERR_OOM;
  } else {
    for (int32_t b = 0; b < n_active; ++b) {
      const int32_t sid = slot_ids[b];
      if (!h->kv.ensure_slot_capacity(sid, h_pos[b] + B_stride, h->stream)) return GLIMMER_ERR_OOM;
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
      if (h->is_qsa4m_mode() && h->qsa4m.ready) {
        if (!h->qsa4m.ensure_slot_capacity(sid, h_pos[b] + B_stride, h->stream)) return GLIMMER_ERR_OOM;
      } else if (h->is_superluminal_tier() && h->kv_mode == GLIMMER_KV_QSA && h->qsa_cache.ready) {
        if (!h->qsa_cache.ensure_slot_capacity(sid, h_pos[b] + B_stride, h->stream)) return GLIMMER_ERR_OOM;
      }
#endif
    }
  }

  const auto t0 = GlimmerHandle::Clock::now();

  // 1. Upload slot_ids, anchor_toks, h_pos & run ONE batched DFlash-2 draft across all B slots!
  cudaMemcpyAsync(h->d_slot_ids_batch, slot_ids, static_cast<size_t>(n_active) * sizeof(int32_t),
                  cudaMemcpyHostToDevice, h->stream);
  cudaMemcpyAsync(h->d_df2_anchor_dev, anchor_toks, static_cast<size_t>(n_active) * sizeof(int32_t),
                  cudaMemcpyHostToDevice, h->stream);
  cudaMemcpyAsync(h->d_df2_pos0_dev, h_pos, static_cast<size_t>(n_active) * sizeof(int32_t),
                  cudaMemcpyHostToDevice, h->stream);

  // P0-4: Batched GPU SAM/N-Gram propose + OKC d_tau_depth + per-slot temps inside glimmer_dflash_batch_step!
  const bool use_batch_sam =
      h->sam_ready && h->use_sam && (h->hyperdrive_mode != GLIMMER_HYPERDRIVE_OFF) &&
      (h->sam_pool.d_slot_tbl != nullptr) && h->spec_state.initialized() &&
      (n_active <= h->spec_state.max_batch);
  if (use_batch_sam) {
    h->sam_pool.wait_async_ingest_all(h->stream);
    for (int32_t b = 0; b < n_active; ++b) {
      const int32_t sid = slot_ids[b];
      if (h->slot_sam_len[sid] == h_pos[b]) {
        h->sam_pool.enqueue_ingest(sid, h->d_df2_anchor_dev + b, 1, h->stream);
        h->slot_sam_len[sid] = h_pos[b] + 1;
      }
    }
    const glimmer::GlimmerNgramSamSlotState* sh_ptr =
        (h->sam_shared_slot >= 0) ? h->sam_pool.slot_state_dev_ptr(h->sam_shared_slot) : nullptr;
    glimmer::k_glimmer_ngram_sam_propose_batch<<<static_cast<unsigned>(n_active), 32u, 0, h->stream>>>(
        h->sam_pool.d_slot_tbl, h->d_slot_ids_batch, n_active,
        h->spec_state.d_sam_draft_toks, h->spec_state.d_sam_draft_len, K,
        h->spec_state.d_bypass_flag, h->spec_state.d_sam_meta, sh_ptr);
  }

  const float*   batch_tau_depth =
      (any_sampled && h->spec_state.initialized()) ? h->spec_state.calib.view.d_tau_depth : nullptr;
  const float*   d_batch_temps   = nullptr;
  const int32_t* d_batch_gmask   = nullptr;
  if (any_sampled && h->spec_state.initialized() && n_active <= h->spec_state.max_batch) {
    auto* hm = h->spec_state.h_meta;
    for (int32_t b = 0; b < n_active; ++b) {
      const float t = sampling_or_null[b].temperature;
      hm->temperatures[b] = (t > 1.0e-5f) ? t : 0.0f;
      hm->greedy_mask[b]  = (t > 1.0e-5f) ? 0 : 1;
    }
    cudaMemcpyAsync(h->spec_state.d_temperatures, hm->temperatures,
                    static_cast<size_t>(n_active) * sizeof(float), cudaMemcpyHostToDevice, h->stream);
    cudaMemcpyAsync(h->spec_state.d_greedy_mask, hm->greedy_mask,
                    static_cast<size_t>(n_active) * sizeof(int32_t), cudaMemcpyHostToDevice, h->stream);
    d_batch_temps = h->spec_state.d_temperatures;
    d_batch_gmask = h->spec_state.d_greedy_mask;
  }

  // Run single-pass enqueue_draft_batch across all n_active slots when M_tot <= max_m_scratch
  // (eliminates 2x-8x DFlash-2 weight re-reads at B=16/32/64; M_tot > 64 dispatches native-FP16 prefill W4A16).
  static const bool df2_batch_single = []() {
    const char* ev = std::getenv("STRATA_DF2_BATCH_SINGLE");
    return !(ev != nullptr && std::strcmp(ev, "0") == 0);
  }();
  const int32_t max_draft_b = (df2_batch_single && M_tot <= h->dflash.max_m_scratch)
                                  ? n_active
                                  : std::max<int32_t>(1, 64 / B_stride);
  for (int32_t b0 = 0; b0 < n_active; b0 += max_draft_b) {
    const int32_t sub_b = std::min<int32_t>(max_draft_b, n_active - b0);
    h->dflash.enqueue_draft_batch(
        sub_b, K, h->d_slot_ids_batch + b0, h->d_df2_anchor_dev + b0, h->d_df2_pos0_dev + b0,
        h->df2_ext_embed, h->df2_ext_lm_head,
        h->d_df2_draft_out + b0 * K, h->d_df2_draft_len + b0, nullptr, nullptr,
        d_batch_temps ? (d_batch_temps + b0) : nullptr,
        d_batch_gmask ? (d_batch_gmask + b0) : nullptr,
        nullptr, 0.0f, /*num_attn_splits=*/0,
        h->df2_is_neutr, h->df2_spline_tbl, h->stream,
        batch_tau_depth, /*viterbi_gamma=*/0.50f);
  }

  if (use_batch_sam) {
    glimmer::k_glimmer_merge_sam_batch<<<static_cast<unsigned>(n_active), 32u, 0, h->stream>>>(
        n_active, K, h->spec_state.d_bypass_flag,
        h->spec_state.d_sam_draft_toks, h->spec_state.d_sam_draft_len,
        h->d_df2_draft_out, h->d_df2_draft_len);
  }

  // 2. Pack [anchor_b, draft_b[0..K-1]] for all B slots into d_tok_ids[0..M_tot-1] on GPU
  k_glimmer_build_verify_toks_batch<<<static_cast<unsigned>(n_active), 32u, 0, h->stream>>>(
      h->d_tok_ids, h->d_df2_anchor_dev, h->d_df2_draft_out, K);

  if (any_async_gram) {
    int32_t h_gm_cnts[neutr_grammar::NEUTR_GM_MAX_LANES];
    for (int32_t b = 0; b < n_active; ++b) {
      h_gm_cnts[b] = B_stride;
    }
    cudaMemcpyAsync(h->d_gm_row_counts, h_gm_cnts,
                    static_cast<size_t>(n_active) * sizeof(int32_t),
                    cudaMemcpyHostToDevice, h->stream);
    neutr_grammar::k_neutr_grammar_publish_batch<<<static_cast<unsigned>(n_active), 64u, 0, h->stream>>>(
        h->gm_rt.d_base, n_active,
        h->d_slot_ids_batch,
        h->gm_rt.d_slot_active, h->gm_rt.d_slot_gen,
        nullptr, h->d_gm_row_counts,
        h->d_tok_ids,
        nullptr, nullptr,
        h->gm_rt.d_slot_commit_seq, h->gm_rt.d_slot_emitted_count, h->gm_rt.d_slot_emitted_toks);
    neutr_grammar::k_neutr_grammar_publish_release<<<1u, 32u, 0, h->stream>>>(
        h->gm_rt.d_base, h->gm_rt.d_cur_epoch, n_active, M_tot, nullptr);
  }

  // 3. Build device-side Ragged Batch Attention Plan for all B slots (single trunk pass!)
  glimmer_mixed::GlimmerMixedBatchPlan h_plan_local{};
  {
    int32_t max_pos = 0;
    for (int32_t b = 0; b < n_active; ++b) {
      if (h_pos[b] > max_pos) max_pos = h_pos[b];
    }
    h_plan_local.num_seqs       = n_active;
    h_plan_local.force_n_splits = (h->deterministic || max_pos < 512) ? 1 : 0;
    h_plan_local.reserved0      = glimmer_hw::glimmer_device_profile().effective_sms();
    for (int32_t b = 0; b < n_active; ++b) {
      h_plan_local.seqs[b] = glimmer_mixed::make_verify_linear_seq(
          slot_ids[b], h_pos[b], B_stride, /*commit_swa=*/false, /*capture_tap=*/true);
    }
    if (!h->is_tp()) {
      *h->batch_desc.h_plan_pinned = h_plan_local;
      cudaMemcpyAsync(h->batch_desc.d_plan, h->batch_desc.h_plan_pinned,
                      sizeof(glimmer_mixed::GlimmerMixedBatchPlan), cudaMemcpyHostToDevice, h->stream);
      glimmer_mixed::launch_build_mixed_batch_desc(h->batch_desc, h->stream);
    }
  }

  // 4 & 5. ONE Fused 52L Pass + LM-Head across all B slots (Full TP or Single-GPU!)
  const bool need_chunked_lm = any_sampled || any_async_gram;
  if (h->is_tp()) {
    if (!h->tp->run_mixed_batch_verify(
            M_tot, h_plan_local, h->d_tok_ids, h->d_df2_taps,
            need_chunked_lm, n_active, B_stride, h->d_argmax_ids)) {
      return GLIMMER_ERR_CUDA;
    }
    if (need_chunked_lm) {
      if (any_async_gram) {
        neutr_grammar::k_neutr_grammar_wait_ready<<<1u, 32u, 0, h->stream>>>(
            h->gm_rt.d_base, h->gm_rt.d_cur_epoch, h->gm_rt.d_fail_closed, nullptr,
            h->gm_rt.wall_clock_khz);
      }
      const bool use_neutr_cap = h->use_neutr_splines && h->spline_bank.is_initialized();
      // Keep sub_M <= kTpLogitsChunk (32) to fit strictly inside TP pinned/local logits stage!
      const int32_t slots_per_chunk = std::max<int32_t>(1, std::min<int32_t>(kMaxSlots, glimmer_tp::kTpLogitsChunk) / B_stride);
      for (int32_t b0 = 0; b0 < n_active; b0 += slots_per_chunk) {
        const int32_t b1    = std::min<int32_t>(n_active, b0 + slots_per_chunk);
        const int32_t row0  = b0 * B_stride;
        const int32_t sub_M = (b1 - b0) * B_stride;

        if (!h->tp->run_lm_head_chunk_from_xnorm(row0, sub_M, /*apply_softcap=*/!use_neutr_cap, h->d_logits)) {
          return GLIMMER_ERR_CUDA;
        }
        if (use_neutr_cap) {
          (void)glimmer_neutr::launch_neutr_logit_softcap_f32(
              h->spline_bank, h->d_logits, h->d_logits, sub_M * h->cfg.vocab_size, h->stream, true);
        }
        if (any_async_gram) {
          const dim3 g_gm(
              static_cast<unsigned>((h->cfg.vocab_size + 255) / 256),
              static_cast<unsigned>(sub_M));
          neutr_grammar::k_neutr_grammar_apply_compact_masks_f32<<<g_gm, 256u, 0, h->stream>>>(
              h->d_logits, h->cfg.vocab_size, h->cfg.vocab_size, row0,
              h->gm_rt.d_base, h->gm_rt.d_cur_epoch, h->gm_rt.d_fail_closed, -INFINITY, nullptr);
        }

        if (any_sampled) {
          BatchRowSampleDesc h_descs[kMaxSlots];
          int32_t r = 0;
          for (int32_t b = b0; b < b1; ++b) {
            const GlimmerSamplingParams sp = sampling_or_null[b];
            const uint64_t eff_seed = (sp.seed != 0ULL) ? sp.seed : 0x9E3779B97F4A7C15ULL;
            for (int32_t j = 0; j < B_stride; ++j) {
              h_descs[r].req_seed    = eff_seed;
              h_descs[r].temperature = sp.temperature;
              h_descs[r].top_p       = (sp.top_p > 0.0f && sp.top_p <= 1.0f) ? sp.top_p : 1.0f;
              h_descs[r].min_p       = (sp.min_p > 0.0f && sp.min_p < 1.0f) ? sp.min_p : 0.0f;
              h_descs[r].top_k       = (sp.top_k > 0) ? sp.top_k : 0;
              h_descs[r].abs_pos     = h_pos[b] + j;
              h_descs[r].pad0        = 0;
              ++r;
            }
          }
          cudaMemcpyAsync(h->d_batch_sample_descs, h_descs,
                          static_cast<size_t>(sub_M) * sizeof(BatchRowSampleDesc),
                          cudaMemcpyHostToDevice, h->stream);
          k_glimmer_sample_gumbel_rows_f32<<<static_cast<unsigned>(sub_M), 256u, 0, h->stream>>>(
              h->d_logits, h->d_batch_sample_descs, h->d_argmax_ids + row0, sub_M, h->cfg.vocab_size);
        } else {
          k_glimmer_argmax_f32<<<sub_M, 256, 0, h->stream>>>(
              h->d_logits, h->d_argmax_ids + row0, h->d_argmax_vals + row0, sub_M, h->cfg.vocab_size);
        }
        if (!h->tp->comm.p2p_mesh_full && b1 < n_active) {
          (void)cudaStreamSynchronize(h->stream);
        }
      }
    }
  } else {
    h->enqueue_base_layers_mixed_batch(M_tot, h->d_tok_ids, h->stream);

    if (!need_chunked_lm) {
      const __half* pre_f16 = (M_tot >= 2 && M_tot <= 64) ? h->tma_f16_ws.d_x_f16 : nullptr;
      h->enqueue_lm_head(
          h->d_x_norm, M_tot, /*slot_for_mask=*/-1,
          /*materialize_logits=*/false, /*need_argmax=*/true,
          h->stream, nullptr, h->d_argmax_ids, /*allow_hyperdrive_shortlist=*/false, pre_f16);
    } else {
      if (any_async_gram) {
        neutr_grammar::k_neutr_grammar_wait_ready<<<1u, 32u, 0, h->stream>>>(
            h->gm_rt.d_base, h->gm_rt.d_cur_epoch, h->gm_rt.d_fail_closed, nullptr,
            h->gm_rt.wall_clock_khz);
      }
      // B=32 hardened: Slice lm_head + mask/sample/argmax over d_logits[64, 202048] in chunks <= 64 rows
      const int32_t slots_per_chunk = std::max<int32_t>(1, kBatchLogitsRows / B_stride);
      for (int32_t b0 = 0; b0 < n_active; b0 += slots_per_chunk) {
        const int32_t b1    = std::min<int32_t>(n_active, b0 + slots_per_chunk);
        const int32_t row0  = b0 * B_stride;
        const int32_t sub_M = (b1 - b0) * B_stride;
        const __half* sub_pre_f16 =
            (row0 == 0 && M_tot <= 64 && sub_M == M_tot) ? h->tma_f16_ws.d_x_f16 : nullptr;

        h->enqueue_lm_head(
            h->d_x_norm + static_cast<int64_t>(row0) * kHidden,
            sub_M, /*slot_for_mask=*/-1,
            /*materialize_logits=*/true, /*need_argmax=*/false,
            h->stream, h->d_logits, nullptr, /*allow_hyperdrive_shortlist=*/false, sub_pre_f16);

        if (any_async_gram) {
          const dim3 g_gm(
              static_cast<unsigned>((h->cfg.vocab_size + 255) / 256),
              static_cast<unsigned>(sub_M));
          neutr_grammar::k_neutr_grammar_apply_compact_masks_f32<<<g_gm, 256u, 0, h->stream>>>(
              h->d_logits, h->cfg.vocab_size, h->cfg.vocab_size, row0,
              h->gm_rt.d_base, h->gm_rt.d_cur_epoch, h->gm_rt.d_fail_closed, -INFINITY, nullptr);
        }

        if (any_sampled) {
          BatchRowSampleDesc h_descs[kBatchLogitsRows];
          int32_t r = 0;
          for (int32_t b = b0; b < b1; ++b) {
            const GlimmerSamplingParams sp = sampling_or_null[b];
            const uint64_t eff_seed = (sp.seed != 0ULL) ? sp.seed : 0x9E3779B97F4A7C15ULL;
            for (int32_t j = 0; j < B_stride; ++j) {
              h_descs[r].req_seed    = eff_seed;
              h_descs[r].temperature = sp.temperature;
              h_descs[r].top_p       = (sp.top_p > 0.0f && sp.top_p <= 1.0f) ? sp.top_p : 1.0f;
              h_descs[r].min_p       = (sp.min_p > 0.0f && sp.min_p < 1.0f) ? sp.min_p : 0.0f;
              h_descs[r].top_k       = (sp.top_k > 0) ? sp.top_k : 0;
              h_descs[r].abs_pos     = h_pos[b] + j;
              h_descs[r].pad0        = 0;
              ++r;
            }
          }
          cudaMemcpyAsync(h->d_batch_sample_descs, h_descs,
                          static_cast<size_t>(sub_M) * sizeof(BatchRowSampleDesc),
                          cudaMemcpyHostToDevice, h->stream);
          k_glimmer_sample_gumbel_rows_f32<<<static_cast<unsigned>(sub_M), 256u, 0, h->stream>>>(
              h->d_logits, h->d_batch_sample_descs, h->d_argmax_ids + row0, sub_M, h->cfg.vocab_size);
        } else {
          k_glimmer_argmax_f32<<<sub_M, 256, 0, h->stream>>>(
              h->d_logits, h->d_argmax_ids + row0, h->d_argmax_vals + row0, sub_M, h->cfg.vocab_size);
        }
      }
    }
  }

  if (any_async_gram) {
    uint32_t h_gm_fc_fallback = 0u;
    uint32_t* h_gm_fc_ptr = (h->h_gm_fc_pinned != nullptr) ? h->h_gm_fc_pinned : &h_gm_fc_fallback;
    *h_gm_fc_ptr = 0u;
    cudaMemcpyAsync(h_gm_fc_ptr, h->gm_rt.d_fail_closed, sizeof(uint32_t),
                    cudaMemcpyDeviceToHost, h->stream);
    const cudaError_t ce_gm = cudaStreamSynchronize(h->stream);
    if (ce_gm != cudaSuccess) {
      std::fprintf(stderr, "[glimmer] CUDA sync error at line %d: %s\n", __LINE__, cudaGetErrorString(ce_gm));
      return GLIMMER_ERR_CUDA;
    }
    if (*h_gm_fc_ptr != 0u) {
      return GLIMMER_ERR_STATE;
    }
  }

  // 6. Batched verification on device (1 warp per slot) + OKC online calib update + Batched SWA commit!
  k_glimmer_verify_greedy_batch_dev<<<static_cast<unsigned>(n_active), 32u, 0, h->stream>>>(
      h->d_df2_draft_out, use_batch_sam ? h->d_df2_draft_len : nullptr, h->d_argmax_ids, K,
      h->d_spec_emitted, h->d_spec_n_accepted, h->d_spec_n_commit, h->d_spec_next_anchor);

  if (any_async_gram) {
    neutr_grammar::k_neutr_grammar_record_commit_batch<<<static_cast<unsigned>(n_active), 64u, 0, h->stream>>>(
        h->gm_rt.d_cur_epoch, n_active,
        h->d_slot_ids_batch,
        h->d_spec_n_commit,
        h->d_spec_emitted, B_stride,
        h->gm_rt.d_slot_commit_seq, h->gm_rt.d_slot_emitted_count, h->gm_rt.d_slot_emitted_toks,
        0, h->gm_rt.d_fail_closed);
  }

  if (any_sampled && h->spec_state.initialized()) {
    glimmer::k_glimmer_update_tree_calib<<<1u, 32u, 0, h->stream>>>(
        h->spec_state.calib.view, h->d_spec_n_accepted,
        use_batch_sam ? h->spec_state.d_bypass_flag : nullptr, n_active, K);
  }

  if (!h->is_tp()) {
    k_glimmer_commit_all_swa_staged_batch<<<
        dim3(static_cast<unsigned>(B_stride), static_cast<unsigned>(kNumSwaLayers), static_cast<unsigned>(n_active)),
        64u, 0, h->stream>>>(
        h->d_spec_swa_stage, kMaxBatchSpecTokens,
        reinterpret_cast<uint8_t*>(h->kv.swa_base_ptr()),
        h->kv.swa_slot_stride_bytes(), h->kv.swa_layer_bytes,
        h->d_slot_ids_batch, h->d_df2_pos0_dev, h->d_spec_n_commit, B_stride);
  }

  // 7. Single D2H copy + ONLY sync in glimmer_dflash_batch_step!
  int32_t h_em_all[kMaxBatchSpecTokens];
  int32_t h_na_all[kMaxSlots];
  int32_t h_nc_all[kMaxSlots];
  int32_t h_bypass_all[kMaxSlots]{};
  cudaMemcpyAsync(h_em_all, h->d_spec_emitted, static_cast<size_t>(M_tot) * sizeof(int32_t),
                  cudaMemcpyDeviceToHost, h->stream);
  cudaMemcpyAsync(h_na_all, h->d_spec_n_accepted, static_cast<size_t>(n_active) * sizeof(int32_t),
                  cudaMemcpyDeviceToHost, h->stream);
  cudaMemcpyAsync(h_nc_all, h->d_spec_n_commit, static_cast<size_t>(n_active) * sizeof(int32_t),
                  cudaMemcpyDeviceToHost, h->stream);
  if (use_batch_sam) {
    cudaMemcpyAsync(h_bypass_all, h->spec_state.d_bypass_flag, static_cast<size_t>(n_active) * sizeof(int32_t),
                    cudaMemcpyDeviceToHost, h->stream);
  }
  {
    const cudaError_t ce_sync = cudaStreamSynchronize(h->stream);
    if (ce_sync != cudaSuccess) {
      std::fprintf(stderr, "[glimmer] CUDA sync error at line %d: %s\n", __LINE__, cudaGetErrorString(ce_sync));
      return GLIMMER_ERR_CUDA;
    }
  }
  if (h->is_tp()) {
    h->tp->run_mixed_batch_commit_swa(n_active, slot_ids, h_pos, h_nc_all, B_stride);
  }

  // 8. P1-1: Single Batched DFlash-2 Context KV Injection across ALL B slots (1x 162.9 MB read vs B x 162.9 MB!)
  //    + SAM/QSA/DynCtx update enqueued asynchronously on h->stream (ZERO 2nd cudaStreamSynchronize!)
  const auto lmv = h->lm_weight_view();
  const bool dynctx_on = !h->is_tp() && h->is_superluminal_tier() && h->dynctx.active;
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
  const bool qsa_on    = !h->is_tp() && h->is_superluminal_tier() && (h->kv_mode == GLIMMER_KV_QSA) && h->qsa_cache.ready;
#endif
  int32_t total_committed = 0;

  for (int32_t b = 0; b < n_active; ++b) {
    const int32_t sid    = slot_ids[b];
    const int32_t pos0   = h_pos[b];
    const int32_t emit_n = std::max<int32_t>(1, std::min<int32_t>(h_nc_all[b], max_out_per_slot));
    const int32_t acc_n  = std::min<int32_t>(h_na_all[b], emit_n - 1);

    // Audit #7 Bug A Fix: Ingest ACTUAL emitted tokens (`d_spec_emitted`), NOT `d_tok_ids`!
    if (h->sam_ready && h->use_sam) {
      if (h->slot_sam_len[sid] == pos0) {
        h->sam_pool.enqueue_ingest(sid, h->d_df2_anchor_dev + b, 1, h->stream);
      }
      h->sam_pool.enqueue_ingest(sid, h->d_spec_emitted + b * B_stride, emit_n, h->stream);
      h->slot_sam_len[sid] = pos0 + emit_n + 1;
    }
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
    if (!h->is_tp()) {
      if (h->is_superluminal_tier() && h->kv_mode == GLIMMER_KV_ORBITAL_QSA && h->qsa4m.ready) {
        h->qsa4m.update_layers(h->kv, 0, kNumGlobLayers, sid, nullptr, pos0, emit_n, 0, h->stream);
        h->hyperprefill_qsa_ws.clamp_slot_sealed_floor(sid, pos0);
      } else if (qsa_on) {
        glimmer_qsa::launch_glimmer_qsa_update_all_layers(
            h->kv, h->qsa_cache, sid, nullptr, pos0, emit_n, h->stream);
      } else if (h->is_nope_kv_mode()) {
        h->sync_nope_slot_from_kv(sid, pos0 + emit_n, h->stream);
      }
    }
#endif
    if (dynctx_on) {
      h->dynctx.ingest_and_pack_gpu(lmv, sid, h->d_spec_emitted + b * B_stride, emit_n, h->stream, 64);
    }

    h->slot_seq_len[sid] = pos0 + emit_n;
    const int32_t* em_ptr = h_em_all + b * B_stride;
    for (int32_t j = 0; j < emit_n; ++j) out_tokens_flat[b * max_out_per_slot + j] = em_ptr[j];
    h->record_slot_tokens(sid, em_ptr, emit_n);
    out_n_tokens[b] = emit_n;
    out_accepted[b] = acc_n;
    total_committed += emit_n;
    h->spec_rounds     += 1;
    h->drafts_offered  += static_cast<uint64_t>(K);
    h->drafts_accepted += static_cast<uint64_t>(acc_n);
    if (use_batch_sam && h_bypass_all[b] != 0) h->sam_hits += 1;
  }

  if (total_committed > 0 && h->d_inj_src_row != nullptr) {
    k_glimmer_build_batch_inj_maps<<<1u, 32u, 0, h->stream>>>(
        h->d_slot_ids_batch, h->d_df2_pos0_dev, h->d_spec_n_commit,
        n_active, B_stride, max_out_per_slot,
        h->d_inj_src_row, h->d_inj_slot_id, h->d_inj_pos, h->d_inj_new_kv_len);
    // Zero extra VRAM: d_df2_taps has kPrefillChunk=1024 rows while M_tot<=512; pack into upper half [512..1023]!
    const int32_t tap_elems = kDFlashTaps * kHidden;
    float* d_packed_taps = h->d_df2_taps + static_cast<size_t>(kMaxBatchSpecTokens) * tap_elems;
    dim3 g_pack(static_cast<unsigned>(((tap_elems >> 2) + 255) / 256), static_cast<unsigned>(total_committed));
    k_glimmer_pack_batch_taps_f32<<<g_pack, 256u, 0, h->stream>>>(
        h->d_df2_taps, h->d_inj_src_row, d_packed_taps, total_committed, tap_elems);
    h->dflash.enqueue_inject_context_kv_batched(
        d_packed_taps, h->d_inj_slot_id, h->d_inj_pos, total_committed,
        h->df2_is_neutr, h->df2_spline_tbl, h->stream);
    h->dflash.rollback_kv_batch(h->d_slot_ids_batch, h->d_inj_new_kv_len, n_active, h->stream);
  }
  // Stream-ordered safe: next CUDA call on h->stream waits on batched DF2 inject/SAM ingest automatically,
  // while host immediately streams SSE tokens with ZERO 2nd cudaStreamSynchronize!
  if (cudaGetLastError() != cudaSuccess) return GLIMMER_ERR_CUDA;
  const auto t1 = GlimmerHandle::Clock::now();
  h->decode_ms_total     += std::chrono::duration<double, std::milli>(t1 - t0).count();
  h->decode_tokens_total += static_cast<uint64_t>(total_committed);
  return total_committed;
}

GLIMMER_API int32_t glimmer_set_hyperdrive(
    GlimmerHandle* h,
    int32_t mode,
    float lenient_eps,
    int32_t max_k) {
  if (!h || mode < GLIMMER_HYPERDRIVE_OFF || mode > GLIMMER_HYPERDRIVE_EXTREME) {
    return GLIMMER_ERR_INVALID_ARG;
  }
  const bool was_super = h->is_superluminal_tier();
  if (h->hyperdrive_mode != mode) {
    h->hyperdrive_mode = mode;
    h->invalidate_graphs();
    h->graph_hd_mode = mode;
  }
  h->hyperdrive_eps = std::isfinite(lenient_eps) ? std::clamp(lenient_eps, 0.0f, 0.25f) : 0.0f;
  if (max_k >= 1 && max_k <= 15) h->hyperdrive_max_k = max_k;
  if (h->is_superluminal_tier()) {
    h->ensure_superluminal_8086_ready();
    h->ensure_wave8_superluminal_ready();
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
    if (!was_super && h->kv_mode == GLIMMER_KV_FULL_VMM && h->qsa_cache.ready) {
      h->kv_mode = GLIMMER_KV_QSA;
      h->graph_kv_mode = h->kv_mode;
    }
#else
    (void)was_super;
#endif
  } else {
    // STRICT :8085 ISOLATION: Downgrading to SAFE/OFF tears down ALL :8086 Wave 5 & Wave 8 Superluminal state!
    h->teardown_wave5_kv_modes();
    h->teardown_wave8_superluminal();
  }
  return GLIMMER_OK;
}

GLIMMER_API int32_t glimmer_set_logit_mask(
    GlimmerHandle* h,
    int32_t slot_id,
    const uint32_t* bitmask_or_null,
    int32_t n_words) {
  if (!h || slot_id < 0 || slot_id >= h->max_slots) return GLIMMER_ERR_INVALID_ARG;
  if (bitmask_or_null == nullptr || n_words <= 0) {
    if (h->d_logit_mask[slot_id]) {
      // P0-8: Always sync stream before freeing GPU logit bitmask!
      (void)cudaStreamSynchronize(h->stream);
      cudaFree(h->d_logit_mask[slot_id]);
      h->d_logit_mask[slot_id] = nullptr;
    }
    h->logit_mask_words[slot_id] = 0;
    return GLIMMER_OK;
  }
  const size_t bytes = static_cast<size_t>(n_words) * sizeof(uint32_t);
  if (h->logit_mask_words[slot_id] < n_words || h->d_logit_mask[slot_id] == nullptr) {
    if (h->d_logit_mask[slot_id]) {
      (void)cudaStreamSynchronize(h->stream);
      cudaFree(h->d_logit_mask[slot_id]);
      h->d_logit_mask[slot_id] = nullptr;
    }
    if (cudaMalloc(&h->d_logit_mask[slot_id], bytes) != cudaSuccess) {
      h->d_logit_mask[slot_id] = nullptr;
      h->logit_mask_words[slot_id] = 0;
      return GLIMMER_ERR_OOM;
    }
  }
  h->logit_mask_words[slot_id] = n_words;
  if (cudaMemcpyAsync(h->d_logit_mask[slot_id], bitmask_or_null, bytes,
                      cudaMemcpyHostToDevice, h->stream) != cudaSuccess) {
    return GLIMMER_ERR_CUDA;
  }
  return GLIMMER_OK;
}

GLIMMER_API void glimmer_sam_seed(
    GlimmerHandle* h,
    const int32_t* tokens,
    int32_t n_tokens,
    int32_t shared) {
  if (!h || !h->sam_ready || !tokens || n_tokens <= 0) return;
  const bool use_shared = (shared != 0 && h->sam_shared_slot >= 0);
  const int32_t target_slot = use_shared ? h->sam_shared_slot : 0;
  // H1 + O1: Stage via dedicated 32 KiB device buffer (never clobber h->d_tok_ids) +
  // event-guarded 4-slot host-pinned bounce ring (100% lifetime-safe even if an external
  // C ABI caller passes cudaHostAlloc memory and frees immediately after returning!),
  // insert a `-1` boundary sentinel once between consecutive shared hints, and run
  // parallel `<<<32, 256>>>` 3..8-gram ingest with ZERO host `cudaStreamSynchronize` stall!
  int32_t* stage_buf = (h->d_sam_seed_stage != nullptr) ? h->d_sam_seed_stage : h->d_tok_ids;
  const int32_t stage_cap = (h->d_sam_seed_stage != nullptr)
      ? glimmer_hf_policy::kSamSeedStageTokens : h->prefill_chunk_cap;
  const bool use_pinned_ring =
      (h->h_sam_seed_pinned != nullptr) &&
      (stage_cap <= glimmer_hf_policy::kSamSeedStageTokens);

  // Fallback lifetime check if host-pinned bounce ring was unavailable: detect pinned/managed
  // caller memory via cudaPointerGetAttributes so we copy through a local pageable bounce
  // (which cudaMemcpyAsync drains synchronously before returning, preventing caller UAF).
  bool caller_is_pinned_fallback = false;
  if (!use_pinned_ring) {
    cudaPointerAttributes attr{};
    const cudaError_t ae = cudaPointerGetAttributes(&attr, tokens);
    if (ae == cudaSuccess) {
      caller_is_pinned_fallback =
          (attr.type == cudaMemoryTypeHost || attr.type == cudaMemoryTypeManaged);
    } else {
      (void)cudaGetLastError();  // Unregistered pageable host pointer on older CUDA runtimes
    }
  }
  std::vector<int32_t> pageable_bounce;

  int32_t done = 0;
  while (done < n_tokens) {
    const int32_t chunk = std::min<int32_t>(stage_cap, n_tokens - done);
    const size_t  bytes = static_cast<size_t>(chunk) * sizeof(int32_t);
    if (use_pinned_ring) {
      const uint32_t b = h->sam_seed_ring_cursor &
                         static_cast<uint32_t>(glimmer_hf_policy::kSamSeedPinnedRingSlots - 1);
      h->sam_seed_ring_cursor = (b + 1u) &
                                static_cast<uint32_t>(glimmer_hf_policy::kSamSeedPinnedRingSlots - 1);
      if (h->sam_seed_ring_armed[b] && h->ev_sam_seed_h2d[b] != nullptr) {
        if (cudaEventSynchronize(h->ev_sam_seed_h2d[b]) != cudaSuccess) return;
      }
      int32_t* h_slot = h->h_sam_seed_pinned +
                        static_cast<size_t>(b) * static_cast<size_t>(glimmer_hf_policy::kSamSeedStageTokens);
      std::memcpy(h_slot, tokens + done, bytes);
      if (cudaMemcpyAsync(stage_buf, h_slot, bytes, cudaMemcpyHostToDevice, h->stream) != cudaSuccess) {
        return;
      }
      if (h->ev_sam_seed_h2d[b] != nullptr &&
          cudaEventRecord(h->ev_sam_seed_h2d[b], h->stream) == cudaSuccess) {
        h->sam_seed_ring_armed[b] = true;
      }
    } else if (caller_is_pinned_fallback) {
      pageable_bounce.assign(tokens + done, tokens + done + chunk);
      if (cudaMemcpyAsync(stage_buf, pageable_bounce.data(), bytes,
                          cudaMemcpyHostToDevice, h->stream) != cudaSuccess) {
        return;
      }
    } else {
      if (cudaMemcpyAsync(stage_buf, tokens + done, bytes,
                          cudaMemcpyHostToDevice, h->stream) != cudaSuccess) {
        return;
      }
    }
    if (use_shared) {
      h->sam_pool.enqueue_shared_ingest_parallel(
          target_slot, stage_buf, chunk, /*insert_sentinel=*/(done == 0), h->stream);
    } else {
      h->sam_pool.enqueue_ingest(target_slot, stage_buf, chunk, h->stream);
    }
    done += chunk;
  }
  if (use_shared) {
    h->sam_shared_seeded = true;
  }
  // NEW-P2-1: Do NOT increment `h->slot_sam_len[0]` when `shared == 0`!
  // `slot_sam_len[0]` tracks the exact KV `pos0` anchor-ingestion watermark checked at
  // `run_spec_devloop_slot0` (`if (h->slot_sam_len[0] == pos0)`), whereas `glimmer_sam_seed`
  // injects auxiliary draft hints without advancing KV `pos0`.
}

}  // extern "C"
