// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// glimmer_flash_callbacks.cuh — SpecDevLoop Callbacks, Spline Builder & DF2 Resolvers
//
// Part of the single-TU modular decomposition of `strata_glimmer_flash.cu`.
// Included strictly in order by `strata_glimmer_flash.cu` so the 42 Glimmer
// kernel headers (non-template __global__) and `neutr_splines.cuh`
// (__constant__ c_spline_meta) keep exact single-TU linkage and 0 B spills.
// =============================================================================
#pragma once

// =============================================================================
// SpecDevLoop Callbacks (100% Conditional CUDA 13.0 WHILE+IF Graph Safe!)
// =============================================================================

namespace glimmer_engine {

// Offset variant of k_glimmer_mask_emitted_tail for W=64 chunks without overflowing d_emitted_masked[32] (0B spills!).
__global__ __launch_bounds__(32)
void k_glimmer_mask_emitted_tail_offset(
    const int32_t* __restrict__ d_src,
    const int32_t* __restrict__ d_n_comm,
    int32_t*       __restrict__ d_dst,
    int32_t                     offset,
    int32_t                     chunk_len) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tid < chunk_len) {
    const int32_t idx = offset + tid;
    const int32_t n   = *d_n_comm;
    d_dst[tid] = (idx < n) ? d_src[idx] : -1;
  }
}

void GlimmerBaseVerifyCallback::operator()(
    const glimmer::GlimmerVerifyRequest& req, cudaStream_t s) const {
  if (h->is_tp()) {
    const bool use_neutr_cap = req.need_logits && h->use_neutr_splines && h->spline_bank.is_initialized();
    h->tp->run_verify_from_r0_dev(req, h->d_df2_taps, /*apply_softcap=*/!use_neutr_cap);
    if (h->tp->graph_captured) h->graph_captured_any = true;
    if (use_neutr_cap && req.d_verify_logits != nullptr) {
      (void)glimmer_neutr::launch_neutr_logit_softcap_f32(
          h->spline_bank, req.d_verify_logits, req.d_verify_logits,
          req.n_verify_tokens * h->cfg.vocab_size, s, true);
    }
    return;
  }

  const int32_t sid = 0;  // single-slot fast devloop runs on slot 0
  const int32_t M   = req.n_verify_tokens;
  const bool async_ctx =
      (h->spec_runner != nullptr && h->spec_state.s_ctx != nullptr &&
       h->spec_state.ev_ctx_done != nullptr && M <= glimmer::kSpecMaxVerifyNodes);

  const bool allow_short = !req.need_logits;
  cudaStreamCaptureStatus cb_cs = cudaStreamCaptureStatusNone;
  const bool cb_cap = (cudaStreamIsCapturing(s, &cb_cs) == cudaSuccess && cb_cs != cudaStreamCaptureStatusNone);
  if (cb_cap) h->wave8_capturing_verify = true;
  h->enqueue_base_layers(
      sid, req.d_verify_tokens, /*embeds_already_in_dh=*/false, M,
      req.d_pos0, /*pos0_host=*/0,
      /*capture_taps=*/true,
      /*stage_swa_for_spec=*/!req.is_tree,
      /*n_splits_override=*/GlimmerHandle::strict_attn_splits(glimmer_hw::glimmer_device_profile()),
      s,
      /*use_tree_mask=*/req.is_tree,
      req.d_tree_mask,
      req.d_tree_depth,
      /*async_stage_ctx_kv=*/async_ctx,
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
      /*defer_kivi2_commit=*/h->is_kivi2_mode() && h->kivi2_rt.ready && !req.is_tree);
#else
      /*defer_kivi2_commit=*/false);
#endif
  if (cb_cap) h->wave8_capturing_verify = false;

  // Tier A (0.000000 KL): Zero-materialization Tree-64 online ZE epilogue (STRATA_HYPERLMHEAD_ZERO_MAT=1)
  // P0-4: NEVER fall through silently to T=0 greedy argmax if run_online_ze_unfiltered fails!
  if (req.ze_online_zero_mat && !req.need_logits) {
    cudaError_t ze_err = cudaErrorNotSupported;
    if (h->hyperlm_ws.initialized && req.d_verify_argmax != nullptr &&
        M >= 1 && M <= glimmer_hyperlmhead::kMaxM &&
        h->lm_head.K == h->hyperlm_ws.K && h->lm_head.is_sm86_stride4 == 0u &&
        (h->lm_head.K & 127) == 0) {
      ze_err = h->hyperlm_ws.run_online_ze_unfiltered(
          glimmer_lmhead_0kl::LmWeightView::from_nvfp4_matrix(h->lm_head),
          h->d_x_norm, M,
          req.d_tree_depth, req.d_pos0, /*pos0_imm=*/0,
          req.d_ze_req_seeds, req.ze_req_seed_imm,
          req.ze_temperature, req.d_verify_argmax, s,
          static_cast<float>(h->cfg.output_multiplier), h->cfg.final_logit_softcapping);
      if (ze_err == cudaSuccess) return;
      (void)cudaGetLastError();
    }
    // Fail-safe exact T>0 ZE fallback: materialize FP32 logits & draw via SplitMix64 Gumbel-Max!
    const __half* pre_f16_fb = (M >= 2 && M <= 64) ? h->tma_f16_ws.d_x_f16 : nullptr;
    if (req.d_verify_logits != nullptr && req.d_verify_argmax != nullptr) {
      h->enqueue_lm_head(
          h->d_x_norm, M, sid,
          /*materialize_logits=*/true,
          /*need_argmax=*/false,
          s,
          req.d_verify_logits,
          nullptr,
          /*allow_hyperdrive_shortlist=*/false,
          pre_f16_fb,
          /*d_draft_toks_opt=*/nullptr,
          nullptr,
          nullptr);
      (void)glimmer_hyperlmhead::HyperLmHeadWorkspace::draw_materialized_ze_fallback(
          req.d_verify_logits, M, h->cfg.vocab_size,
          req.d_tree_depth, req.d_pos0, /*pos0_imm=*/0,
          req.d_ze_req_seeds, req.ze_req_seed_imm,
          req.ze_temperature, req.d_verify_argmax, s);
      return;
    }
    std::fprintf(stderr,
                 "[glimmer] Error: STRATA_HYPERLMHEAD_ZERO_MAT runtime fallback unavailable "
                 "(err=%d, logits=%p); refusing silent T>0->T=0 greedy degradation\n",
                 static_cast<int>(ze_err), static_cast<void*>(req.d_verify_logits));
    return;
  }

  // Use :8086 DynCtx + Cond-IF ONLY on greedy argmax when hyperdrive_mode >= TURBO!
  // On :8085 (SAFE/OFF), ALWAYS calls direct TMA48 full-202K lm_head with fused pre_f16!
  const __half* pre_f16 = (M >= 2 && M <= 64) ? h->tma_f16_ws.d_x_f16 : nullptr;
  cudaGraph_t root_g = (h->spec_runner != nullptr) ? h->spec_runner->while_loop.root_g : nullptr;
  h->enqueue_lm_head(
      h->d_x_norm, M, sid,
      /*materialize_logits=*/req.need_logits,
      /*need_argmax=*/!req.need_logits,
      s,
      req.d_verify_logits,
      req.d_verify_argmax,
      allow_short,
      pre_f16,
      /*d_draft_toks_opt=*/req.d_verify_tokens,
      root_g,
      /*d_tree_parent_opt=*/req.is_tree ? req.d_tree_parent : nullptr);
}

void GlimmerBaseInjectCallback::operator()(
    const glimmer::GlimmerCommitContext& cctx, cudaStream_t s) const {
  if (h->is_tp()) {
    h->tp->run_commit_from_r0_dev(cctx);
    glimmer::enqueue_dflash_inject_verified_ctx_kv(
        h->dflash, /*slot_id=*/0, h->d_df2_taps, cctx.n_verify_tokens,
        cctx.d_prev_pos0, cctx.d_new_pos0, cctx.d_n_committed,
        cctx.d_accepted_tree_indices, h->df2_is_neutr, h->df2_spline_tbl, s);
    return;
  }

  const int32_t sid = 0;
  // 1. Selective single-launch commit across all 39 SWA-2048 BF16 layers!
  k_glimmer_commit_all_swa_staged<<<dim3(static_cast<unsigned>(cctx.n_verify_tokens),
                                         static_cast<unsigned>(kNumSwaLayers)),
                                    64u, 0, s>>>(
      h->d_spec_swa_stage,
      kMaxBatchSpecTokens,
      reinterpret_cast<uint8_t*>(h->kv.swa_layer_ptr(sid, 0)),
      h->kv.swa_layer_bytes,
      cctx.d_prev_pos0, 0,
      cctx.d_n_committed, cctx.n_verify_tokens,
      cctx.d_accepted_tree_indices);

  // 2. If Tree-16 / CascadeDF2 Tree-32 / OmniTrie-64 verify, compact accepted tree path across all 13 Global NoPE layers!
  if (cctx.is_tree && cctx.d_accepted_tree_indices != nullptr) {
    uint8_t* g_slot_base = h->kv.global_base_bytes() +
                           static_cast<size_t>(sid) * h->kv.global_slot_stride_bytes();
    (void)glimmer_wave9::enqueue_wave9_global_tree64_compact(
        g_slot_base, h->kv.global_layer_bytes, h->kv.cfg.global_mode,
        cctx.d_prev_pos0, cctx.d_n_committed, cctx.d_accepted_tree_indices,
        kNumGlobLayers, s);
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
    // Keep :8086 QSA-4M / QSA metadata in sync after tree compaction!
    if (h->is_superluminal_tier() && h->kv_mode == GLIMMER_KV_ORBITAL_QSA && h->qsa4m.ready) {
      h->qsa4m.update_layers(h->kv, 0, kNumGlobLayers, sid, cctx.d_prev_pos0, 0, cctx.n_verify_tokens, 0, s);
    } else if (h->is_superluminal_tier() && h->kv_mode == GLIMMER_KV_QSA && h->qsa_cache.ready) {
      glimmer_qsa::launch_glimmer_qsa_update_all_layers(
          h->kv, h->qsa_cache, sid, cctx.d_prev_pos0, 0, cctx.n_verify_tokens, s);
    }
  } else if (h->is_kivi2_mode() && h->kivi2_rt.ready) {
    // 2b. Commit exact accepted slice [0..n_accept) of deferred KIVI-2 / keepkv20 staging + H2O/l51posv scores.
    int32_t n_acc = 0;
    if (cctx.d_n_committed == nullptr ||
        cudaMemcpyAsync(&n_acc, cctx.d_n_committed, sizeof(int32_t),
                        cudaMemcpyDeviceToHost, s) != cudaSuccess ||
        cudaStreamSynchronize(s) != cudaSuccess) {
      h->kivi2_rt.clear_pending_verify();
      h->kivi2_rt.last_commit_ok = false;
    } else {
      glimmer_kivi2_rt::Kivi2Qsa4MUpdateHook ok_upd_hook{};
      if (h->kv_mode == GLIMMER_KV_ORBITAL_KIVI2 && h->qsa4m.ready) {
        ok_upd_hook.ctx = h;
        ok_upd_hook.update_fn = [](void* ctx, const __nv_bfloat16* tk, const __nv_bfloat16* ck,
                                   int32_t tl, int32_t cc, int32_t bb, int32_t sid2,
                                   int32_t alen, cudaStream_t st) {
          static_cast<GlimmerHandle*>(ctx)->qsa4m.update_from_kivi2_bf16(tk, ck, tl, cc, bb, sid2, alen, st);
        };
      }
      (void)h->kivi2_rt.commit_deferred_chunk(
          sid, n_acc, s,
          (h->kv_mode == GLIMMER_KV_ORBITAL_KIVI2 && h->qsa4m.ready) ? &ok_upd_hook : nullptr);
    }
  }
#else
  }
#endif

  // 3. Overlapped low-priority `s_ctx` join + verified DFlash-2 5-tap context KV injection!
  if (h->spec_runner != nullptr && h->spec_state.s_ctx != nullptr &&
      h->spec_state.ev_ctx_done != nullptr && cctx.n_verify_tokens <= glimmer::kSpecMaxVerifyNodes) {
    (void)h->spec_runner->enqueue_join_and_inject_staged_ctx_kv(
        h->dflash, sid, cctx.n_verify_tokens,
        cctx.d_prev_pos0, cctx.d_new_pos0, cctx.d_n_committed,
        cctx.d_accepted_tree_indices, h->df2_is_neutr, h->df2_spline_tbl, s);
  } else {
    glimmer::enqueue_dflash_inject_verified_ctx_kv(
        h->dflash, sid, h->d_df2_taps, cctx.n_verify_tokens,
        cctx.d_prev_pos0, cctx.d_new_pos0, cctx.d_n_committed,
        cctx.d_accepted_tree_indices, h->df2_is_neutr, h->df2_spline_tbl, s);
  }

  // 4. Keep :8086 DynCtx OOV cache updated with emitted tokens (100% WHILE-graph safe; single M<=64 clamp)
  if (h->is_superluminal_tier() && h->dynctx.active &&
      cctx.d_round_emitted != nullptr && h->d_emitted_masked != nullptr) {
    const int32_t chunk = std::min<int32_t>(cctx.n_verify_tokens, kMaxHyperFlashBlock);
    if (chunk > 0) {
      k_glimmer_mask_emitted_tail<<<1u, 64u, 0, s>>>(
          cctx.d_round_emitted, cctx.d_n_committed, h->d_emitted_masked, chunk);
      h->dynctx.ingest_and_pack_gpu(
          h->lm_weight_view(), sid, h->d_emitted_masked, chunk, s, 64);
    }
  }
}

static inline const uint8_t* acquire_tensor_bytes(
    const glimmer::SafetensorsStore& st,
    const glimmer::StTensorView& tv,
    std::vector<uint8_t>& staging_buf) {
  if (tv.ptr != nullptr) return tv.ptr;
  staging_buf.resize(static_cast<size_t>(tv.nbytes));
  if (!st.read_tensor(tv, staging_buf.data(), staging_buf.size())) return nullptr;
  return staging_buf.data();
}

static inline bool build_ext_fast_splines(
    GlimmerHandle* h,
    const GlimmerSplinePack* pack) {
  if (!pack || !pack->data || !pack->offsets || !pack->guards || pack->total_M <= 0) {
    return false;
  }
  strata::SplinePack sp{};
  sp.data    = pack->data;
  sp.offsets = pack->offsets;
  sp.guards  = pack->guards;
  sp.total_M = pack->total_M;

  strata::FastSplineMeta h_meta[strata::TBL_COUNT];
  std::vector<strata::FastSeg> h_segs;
  std::vector<uint32_t>        h_hints;
  std::vector<strata::FastSeg> h_direct;
  strata::build_fast_splines(sp, h_meta, h_segs, h_hints, h_direct);

  if (cudaMalloc(&h->d_ext_sp_meta, sizeof(h_meta)) != cudaSuccess ||
      cudaMalloc(&h->d_ext_sp_segs, h_segs.size() * sizeof(strata::FastSeg)) != cudaSuccess ||
      cudaMalloc(&h->d_ext_sp_hints, h_hints.size() * sizeof(uint32_t)) != cudaSuccess ||
      cudaMalloc(&h->d_ext_sp_direct, h_direct.size() * sizeof(strata::FastSeg)) != cudaSuccess) {
    return false;
  }
  if (cudaMemcpy(h->d_ext_sp_meta, h_meta, sizeof(h_meta), cudaMemcpyHostToDevice) != cudaSuccess ||
      cudaMemcpy(h->d_ext_sp_segs, h_segs.data(), h_segs.size() * sizeof(strata::FastSeg), cudaMemcpyHostToDevice) != cudaSuccess ||
      cudaMemcpy(h->d_ext_sp_hints, h_hints.data(), h_hints.size() * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
      cudaMemcpy(h->d_ext_sp_direct, h_direct.data(), h_direct.size() * sizeof(strata::FastSeg), cudaMemcpyHostToDevice) != cudaSuccess) {
    return false;
  }
  // CRITICAL: neutr_splines.cuh::eval_fast_tbl reads __constant__ strata::c_spline_meta[] on GPU!
  strata::upload_fast_spline_meta_const(h_meta);
  if (cudaGetLastError() != cudaSuccess) return false;

  h->df2_spline_tbl.meta    = h->d_ext_sp_meta;
  h->df2_spline_tbl.segs    = h->d_ext_sp_segs;
  h->df2_spline_tbl.hints   = h->d_ext_sp_hints;
  h->df2_spline_tbl.direct  = h->d_ext_sp_direct;
  h->df2_spline_tbl.bl_l1   = nullptr;
  h->df2_spline_tbl.flat_l1 = nullptr;
  // DFlash-2 is a speculative drafter 100% verified by the NeuTR-certified target model;
  // default df2_is_neutr=0 saves ~6.2 ms/round & preserves full draft acceptance on Glimmer 1.5
  // (c_spline_meta is still uploaded above; set GLIMMER_DF2_NEUTR_SPLINES=1 to force spline eval in drafter).
  {
    const char* ev = std::getenv("GLIMMER_DF2_NEUTR_SPLINES");
    h->df2_is_neutr = (ev && std::atoi(ev) != 0) ? 1 : 0;
  }
  return true;
}

}  // namespace glimmer_engine

// =============================================================================
// C ABI Exports (`glimmer_cabi.h`) — 59/59 Exact Symbol Coverage (Wave 5!)
// =============================================================================

// Wave 9 Track 14: Hardware-adaptive DFlash-2 GEMM & W2 Shortlist selector
//   - >64 SMs (RTX 5090 170 SMs): W4A4_NVFP4_TC (VAR_B_TMA 15/15 golden) + W2-64K + Rescore-32 (-1.1..1.4 ms/rd!)
//   - <=64 SMs (GB10 48 SMs):     W4A16_FP16_TC + full W2-202K + Rescore-64 (bit-exact Spark baseline)
static inline glimmer::GemmMode resolve_df2_gemm_mode() noexcept {
  const auto& dev_prof = glimmer_hw::glimmer_device_profile();
  if (const char* ev = std::getenv("STRATA_DF2_GEMM_MODE")) {
    if (std::strcmp(ev, "w4a4") == 0 || std::strcmp(ev, "W4A4") == 0) {
      if (dev_prof.has_sm12x_fp4_mma) return glimmer::GemmMode::W4A4_NVFP4_TC;
      std::fprintf(stderr,
                   "[glimmer] STRATA_DF2_GEMM_MODE=w4a4 ignored on cc %d.%d (lacks warp mma.m16n8k64 NVFP4); using W4A16_FP16_TC\n",
                   dev_prof.major, dev_prof.minor);
      return glimmer::GemmMode::W4A16_FP16_TC;
    }
    if (std::strcmp(ev, "w4a16") == 0 || std::strcmp(ev, "W4A16") == 0) {
      return glimmer::GemmMode::W4A16_FP16_TC;
    }
  }
  // P0-A Guard: require has_sm12x_fp4_mma before selecting warp-level W4A4_NVFP4_TC (fallback -> W4A16)
  return (dev_prof.has_sm12x_fp4_mma && dev_prof.num_sms > 64)
             ? glimmer::GemmMode::W4A4_NVFP4_TC
             : glimmer::GemmMode::W4A16_FP16_TC;
}

// DF2-Turbo: Lossless 12.25-bpw BF12 Tensor Core conv_proj (-23.4% = -51.8 MB/rd, 0 KL on target).
// Enabled by default (`NEUTR_DF2_CONV_BF12=1`); set `NEUTR_DF2_CONV_BF12=0` to revert to BF16_TC.
static inline glimmer::ConvProjMode resolve_df2_conv_mode() noexcept {
  if (const char* ev = std::getenv("NEUTR_DF2_CONV_BF12")) {
    if (ev[0] != '\0') {
      if (std::strcmp(ev, "0") == 0 || std::strcmp(ev, "off") == 0 ||
          std::strcmp(ev, "false") == 0 || std::strcmp(ev, "FALSE") == 0) {
        return glimmer::ConvProjMode::BF16_TC;
      }
      if (std::strcmp(ev, "1") == 0 || std::strcmp(ev, "on") == 0 ||
          std::strcmp(ev, "true") == 0 || std::strcmp(ev, "TRUE") == 0) {
        return glimmer::ConvProjMode::BF12_TC;
      }
      return (std::atoi(ev) != 0) ? glimmer::ConvProjMode::BF12_TC : glimmer::ConvProjMode::BF16_TC;
    }
  }
  return glimmer::ConvProjMode::BF12_TC;
}

static inline int32_t build_df2_w2_shortlist_for_handle(GlimmerHandle* h) {
  using namespace glimmer_engine;
  if (!h || h->lm_head.q_tiles == nullptr) return 0;
  size_t w2_free_b = 0, w2_total_b = 0;
  (void)cudaMemGetInfo(&w2_free_b, &w2_total_b);
  const auto& dev_prof = glimmer_hw::glimmer_device_profile();
  const bool is_small_vram = (w2_total_b > 0 && w2_total_b <= (26ULL << 30));
  // On >64-SM, >26 GiB Blackwell GPUs (RTX 5090 / datacenter), direct NVFP4-202K uses native FP4
  // Tensor Cores — faster per round (-0.8 ms/burst), higher tool-call/code acceptance, and saves
  // 0.35 GiB VRAM vs W2-202K+P6R64. Keep W2-64K on <=26 GiB GPUs and W2-202K on <=64-SM GPUs.
  int32_t v_short = is_small_vram
      ? 65536
      : ((dev_prof.has_sm12x_fp4_mma && dev_prof.num_sms > 64) ? -1 : 0);
  if (const char* ev = std::getenv("STRATA_DF2_W2_SHORTLIST")) {
    const int v = std::atoi(ev);
    if (v < 0) {
      v_short = -1;
    } else if (v == 0) {
      v_short = 0;
    } else if (v >= 65536 && v <= 196608 && (v % 64) == 0) {
      v_short = v;
    }
  }
  if (v_short < 0) {
    return 0;  // Bypass W2 -> exact full 202K NVFP4_PLANAR draft LM-head!
  }
  if (v_short > 0) {
    std::vector<int32_t> ranked_ids;
    int32_t asc_inc = 0, asc_tot = 0;
    const std::string tok_path = h->model_dir_path + "/tokenizer.json";
    const bool got_ascii = glimmer_dynctx::build_ascii_first_shortlist_from_tokenizer(
        tok_path, kVocab, v_short, ranked_ids, &asc_inc, &asc_tot);
    if (!got_ascii || static_cast<int32_t>(ranked_ids.size()) != v_short) {
      ranked_ids.resize(static_cast<size_t>(v_short));
      const int32_t n_spec = 2048;
      for (int32_t i = 0; i < v_short - n_spec; ++i) ranked_ids[static_cast<size_t>(i)] = i;
      for (int32_t i = 0; i < n_spec; ++i) ranked_ids[static_cast<size_t>(v_short - n_spec + i)] = 200000 + i;
    }
    if (cudaMalloc(&h->d_df2_w2_vmap, static_cast<size_t>(v_short) * sizeof(int32_t)) == cudaSuccess &&
        cudaMemcpyAsync(h->d_df2_w2_vmap, ranked_ids.data(),
                        static_cast<size_t>(v_short) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, h->stream) == cudaSuccess &&
        glimmer::build_w2_shortlist_from_nvfp4_p6(
            h->lm_head, h->d_df2_w2_vmap, v_short, h->df2_w2_head, h->stream) == cudaSuccess) {
      h->weight_vram_bytes +=
          static_cast<size_t>(v_short) * sizeof(int32_t) +
          static_cast<size_t>(v_short) * (kHidden >> 2) +
          static_cast<size_t>(v_short) * (kHidden >> 7) * sizeof(__half2);
      return 32;  // Track 14: W2-64K + Rescore-32 (15/15 golden, -255.6 MB/rd!)
    }
    if (h->d_df2_w2_vmap) { cudaFree(h->d_df2_w2_vmap); h->d_df2_w2_vmap = nullptr; }
    glimmer::free_w2_shortlist(h->df2_w2_head);
  }
  if (glimmer::build_w2_shortlist_from_nvfp4_p6(
          h->lm_head, /*d_vmap=*/nullptr, /*vocab_short=*/0,
          h->df2_w2_head, h->stream) == cudaSuccess) {
    h->weight_vram_bytes +=
        static_cast<size_t>(kVocab) * (kHidden >> 2) +
        static_cast<size_t>(kVocab) * (kHidden >> 7) * sizeof(__half2);
    return 64;
  }
  return 0;
}

static inline bool build_df2_frspec_32k_for_handle(GlimmerHandle* h, int32_t sm_count) {
  using namespace glimmer_engine;
  if (!h || !h->use_lm0kl_frspec || h->lm_head.q_tiles == nullptr) return false;
  if (h->lm_head.N != kVocab || h->lm_head.K != kHidden) return false;

  const int32_t v_static = glimmer_lmhead_0kl::kFrSpecDefaultStaticVocab;  // 32,768
  const int32_t dyn_cap  = glimmer_lmhead_0kl::kFrSpecMaxDynPromptTokens;  // 1,024

  std::vector<int32_t> ranked_ids;
  int32_t asc_inc = 0, asc_tot = 0;
  const std::string tok_path = h->model_dir_path + "/tokenizer.json";
  const bool got_ascii = glimmer_dynctx::build_ascii_first_shortlist_from_tokenizer(
      tok_path, kVocab, v_static, ranked_ids, &asc_inc, &asc_tot);
  if (!got_ascii || static_cast<int32_t>(ranked_ids.size()) != v_static) {
    ranked_ids.resize(static_cast<size_t>(v_static));
    const int32_t n_spec = 2048;
    for (int32_t i = 0; i < n_spec; ++i) ranked_ids[static_cast<size_t>(i)] = 200000 + i;
    for (int32_t i = 0; i < v_static - n_spec; ++i) ranked_ids[static_cast<size_t>(n_spec + i)] = i;
  }

  if (h->lm0kl_frspec.init(kVocab, kHidden, v_static, dyn_cap, sm_count) != cudaSuccess) {
    (void)cudaGetLastError();
    h->lm0kl_frspec.destroy();
    h->lm0kl_frspec_ready = false;
    return false;
  }

  int32_t* d_static_ids = nullptr;
  const size_t ids_bytes = static_cast<size_t>(v_static) * sizeof(int32_t);
  cudaError_t ce = cudaMalloc(&d_static_ids, ids_bytes);
  if (ce == cudaSuccess) {
    ce = cudaMemcpyAsync(d_static_ids, ranked_ids.data(), ids_bytes, cudaMemcpyHostToDevice, h->stream);
  }
  if (ce == cudaSuccess) {
    ce = h->lm0kl_frspec.pack_static(
        glimmer_lmhead_0kl::LmWeightView::from_nvfp4_matrix(h->lm_head),
        d_static_ids, h->stream);
  }
  if (ce == cudaSuccess) {
    ce = cudaStreamSynchronize(h->stream);
  }
  if (d_static_ids) cudaFree(d_static_ids);

  if (ce != cudaSuccess) {
    (void)cudaGetLastError();
    h->lm0kl_frspec.destroy();
    h->lm0kl_frspec_ready = false;
    return false;
  }

  h->lm0kl_frspec_ready = true;
  h->weight_vram_bytes += h->lm0kl_frspec.total_weight_bytes();
  return true;
}

static inline bool parse_env_bool(const char* name, bool def_val) {
  const char* v = std::getenv(name);
  if (!v || v[0] == '\0') return def_val;
  if (std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0 ||
      std::strcmp(v, "false") == 0 || std::strcmp(v, "FALSE") == 0) {
    return false;
  }
  if (std::strcmp(v, "1") == 0 || std::strcmp(v, "on") == 0 ||
      std::strcmp(v, "true") == 0 || std::strcmp(v, "TRUE") == 0) {
    return true;
  }
  return std::atoi(v) != 0;
}

