// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// glimmer_flash_forward.cuh — GlimmerHandle Forward, Prefill, Decode & LM-Head Execution
//
// Part of the single-TU modular decomposition of `strata_glimmer_flash.cu`.
// Included strictly in order by `strata_glimmer_flash.cu` so the 42 Glimmer
// kernel headers (non-template __global__) and `neutr_splines.cuh`
// (__constant__ c_spline_meta) keep exact single-TU linkage and 0 B spills.
// =============================================================================
#pragma once

// Out-of-line inline definitions for GlimmerHandle forward, prefill, decode,
// LM-head, profiling, and SpecDevLoop round config methods.

  // ---------------------------------------------------------------------------
  // Desktop W4A16 MLP Helper (sm_86/sm_89 peak W4A16; sm_120a/sm_121a Stream-K + TMA + glimmer_tc)
  // ---------------------------------------------------------------------------
inline void GlimmerHandle::enqueue_mlp_w4a16_w10(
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
    __half* pre_f16_opt /*= nullptr*/) {
  using namespace glimmer_engine;
  const bool is_sm8x = !hw.has_pdl_tma;
  __half* const gu_pre_f16 = (is_sm8x && M >= 2) ? pre_f16_opt : nullptr;
  glimmer_attn::launch_fused_postnorm_res_prenorm(
      d_sub_out, d_h, L.d_post_attn_ln_w, L.d_pre_ffn_ln_w,
      d_h, d_x_norm, M, kHidden, cfg.post_norm_eps, cfg.rms_norm_eps, true, s, gu_pre_f16);
  if (is_sm8x) {
    __half* sm8x_down_f16 = nullptr;
    if (M >= 2 && gu_pre_f16 != nullptr && (L.W_down.K & 7) == 0) {
      auto& ws = glimmer_sm8x::device_ws();
      if (ws.ensure(static_cast<int64_t>(M) * kInter, 0) == cudaSuccess &&
          ws.d_x_f16 != gu_pre_f16) {
        sm8x_down_f16 = ws.d_x_f16;
      }
    }
    bool wrote_down_f16 = false;
    glimmer_sm8x::dispatch_fused_gate_up_swiglu_peak(
        L.W_gateup, d_x_norm, gu_pre_f16, M, d_mlp_act_bf16, s, sm8x_down_f16, &wrote_down_f16);
    glimmer_sm8x::dispatch_w4a16_peak<false>(
        L.W_down, d_mlp_act_bf16, wrote_down_f16 ? sm8x_down_f16 : nullptr, M, 0, L.W_down.n_row_tiles,
        1.0f, 0.0f, d_sub_out, nullptr, nullptr, 1.0f, s);
    return;
  }

  bool gu_done = false;
  if (use_w8_sk_m1 && M == 1 && L.W_gateup.K <= 8192) {
    if (glimmer_streamk::fused_gate_up_swiglu_streamk_w4a16_m1<true>(
            L.W_gateup, d_x_norm, w8_l2_pol, d_mlp_act_bf16, s) == cudaSuccess) {
      sk_cnt_out += 1;
      gu_done = true;
    } else {
      (void)cudaGetLastError();
    }
  } else if (!hw.has_sm12x_fp4_mma && M >= 2 && M <= 15 && d_mlp_gateup_bf16 != nullptr) {
    glimmer_tma::gemm_nvfp4_w4a16_best(
        L.W_gateup, d_x_norm, M, &tma_f16_ws, d_mlp_gateup_bf16, nullptr, s, 1.0f, nullptr);
    const int64_t total_i = static_cast<int64_t>(M) * kInter;
    glimmer_tc::detail::k_swiglu_bf16_from_gate_up<<<
        static_cast<uint32_t>((total_i + 255) / 256), 256u, 0, s>>>(
        d_mlp_gateup_bf16, d_mlp_act_bf16, M, kInter);
    gu_done = true;
  }
  if (!gu_done) {
    glimmer_tc::fused_gate_up_swiglu_w4a16(
        L.W_gateup, d_x_norm, M, d_mlp_gateup_bf16, d_mlp_act_bf16, s);
  }

  const bool sk_parity_strict = deterministic || env_parity_strict_enabled();
  bool down_done = false;
  const bool sk_down_ok =
      (L.W_down.K <= 20480) &&
      ((use_w8_sk_m1 && (M == 1 || (sk_parity_strict && M >= 2 && M <= 64))) ||
       (!hw.has_sm12x_fp4_mma && hw.sm_arch_tag >= 90 &&
        ((wave8_flags & GLIMMER_W8_FLAG_STREAMK_GEMM) != 0ULL) &&
        wave8_streamk_ws.d_partials != nullptr && M >= 2 && M <= 15));
  if (sk_down_ok) {
    const glimmer_streamk::GlimmerL2InversionPolicy* dn_l2_pol =
        (!w8_is_capturing) ? &wave8_l2_policy : nullptr;
    const auto dn_plan = glimmer_streamk::SplitKPlan::canonical_for_shape(
        L.W_down.N, L.W_down.K, 1, /*row_parallel=*/true);
    if (glimmer_streamk::gemm_streamk_w4a16<true>(
            L.W_down, d_mlp_act_bf16, M, dn_plan, &wave8_streamk_ws, dn_l2_pol,
            d_sub_out, nullptr, s, 1.0f) == cudaSuccess) {
      sk_cnt_out += 1;
      down_done = true;
    } else {
      (void)cudaGetLastError();
    }
  }
  if (!down_done) {
    glimmer_tc::gemm_nvfp4_w4a16_bf16(L.W_down, d_mlp_act_bf16, M, d_sub_out, nullptr, s, 1.0f);
  }
}

  // ---------------------------------------------------------------------------
  // Blackwell sm_120a / sm_121a W4A16 MLP Helper (Stream-K M=1 + TMA W4A16)
  // ---------------------------------------------------------------------------
inline void GlimmerHandle::enqueue_mlp_w4a16(
    const glimmer_engine::GlimmerLayerWeights& L,
    int32_t M,
    bool use_w8_sk_m1,
    bool w8_is_capturing,
    const glimmer_streamk::GlimmerL2InversionPolicy* w8_l2_pol,
    uint64_t& sk_cnt_out,
    cudaStream_t s,
    __half* pre_f16_opt /*= nullptr*/) {
  using namespace glimmer_engine;
  const bool is_sm8x = !glimmer_hw::glimmer_device_profile().has_pdl_tma;
  __half* const gu_pre_f16 = (is_sm8x && M >= 2) ? pre_f16_opt : nullptr;
  glimmer_attn::launch_fused_postnorm_res_prenorm(
      d_sub_out, d_h, L.d_post_attn_ln_w, L.d_pre_ffn_ln_w,
      d_h, d_x_norm, M, kHidden, cfg.post_norm_eps, cfg.rms_norm_eps, true, s, gu_pre_f16);

  if (is_sm8x) {
    __half* sm8x_down_f16 = nullptr;
    if (M >= 2 && gu_pre_f16 != nullptr && (L.W_down.K & 7) == 0) {
      auto& ws = glimmer_sm8x::device_ws();
      if (ws.ensure(static_cast<int64_t>(M) * kInter, 0) == cudaSuccess &&
          ws.d_x_f16 != gu_pre_f16) {
        sm8x_down_f16 = ws.d_x_f16;
      }
    }
    bool wrote_down_f16 = false;
    glimmer_sm8x::dispatch_fused_gate_up_swiglu_peak(
        L.W_gateup, d_x_norm, gu_pre_f16, M, d_mlp_act_bf16, s, sm8x_down_f16, &wrote_down_f16);
    glimmer_sm8x::dispatch_w4a16_peak<false>(
        L.W_down, d_mlp_act_bf16, wrote_down_f16 ? sm8x_down_f16 : nullptr, M, 0, L.W_down.n_row_tiles,
        1.0f, 0.0f, d_sub_out, nullptr, nullptr, 1.0f, s);
    return;
  }

  bool gu_done = false;
  if (use_w8_sk_m1 && M == 1) {
    if (glimmer_streamk::fused_gate_up_swiglu_streamk_w4a16_m1<true>(
            L.W_gateup, d_x_norm, w8_l2_pol, d_mlp_act_bf16, s) == cudaSuccess) {
      sk_cnt_out += 1;
      gu_done = true;
    } else {
      (void)cudaGetLastError();
    }
  }
  if (!gu_done) {
    glimmer_tc::fused_gate_up_swiglu_w4a16(
        L.W_gateup, d_x_norm, M, d_mlp_gateup_bf16, d_mlp_act_bf16, s);
  }

  bool down_done = false;
  if (use_w8_sk_m1 && M == 1 && L.W_down.K <= 20480) {
    const glimmer_streamk::GlimmerL2InversionPolicy* dn_l2_pol =
        (!w8_is_capturing) ? &wave8_l2_policy : nullptr;
    const auto dn_plan = glimmer_streamk::SplitKPlan::canonical_for_shape(
        L.W_down.N, L.W_down.K, 1, /*row_parallel=*/true);
    if (glimmer_streamk::gemm_streamk_w4a16<true>(
            L.W_down, d_mlp_act_bf16, M, dn_plan, &wave8_streamk_ws, dn_l2_pol,
            d_sub_out, nullptr, s, 1.0f) == cudaSuccess) {
      sk_cnt_out += 1;
      down_done = true;
    } else {
      (void)cudaGetLastError();
    }
  }
  if (!down_done) {
    glimmer_tc::gemm_nvfp4_w4a16_bf16(L.W_down, d_mlp_act_bf16, M, d_sub_out, nullptr, s, 1.0f);
  }
}

  // ---------------------------------------------------------------------------
  // Core 52-Layer Muse Glimmer 1.5 Forward Pass (Wave 3 48-SM Persistent + TMA!)
  // Supports Prefill, M=1 AR, M=16 Linear Verify, M=16 Tree Verify, VLM Prefill!
  // 100% Conditional CUDA 13.0 WHILE+IF Graph Capturable (uses explicit stream `s`)!
  // ---------------------------------------------------------------------------
inline void GlimmerHandle::enqueue_base_layers(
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
    bool                 use_tree_mask /*= false*/,
    const uint64_t*      d_tree_mask /*= nullptr*/,
    const int32_t*       d_tree_depth /*= nullptr*/,
    bool                 async_stage_ctx_kv /*= false*/,
    bool                 defer_kivi2_commit /*= false*/,
    int32_t              tap_skip /*= 0*/
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
    , const glimmer_photon::GlimmerPhotonPassCtx* photon_ctx /*= nullptr*/
#endif
) {
  using namespace glimmer_engine;
  const bool use_w4a4       = (precision_mode != glimmer_tc::PrecisionMode::W4A16);
  const bool dyn_a4         = (act_quant_mode == glimmer_tc::ActQuantMode::DYNAMIC_PER_TOKEN);
  const bool  superluminal  = is_superluminal_tier();
  const bool  is_nvfp4_kv   = (kv.cfg.global_mode == glimmer_attn::GlobalKVMode::NVFP4_UNIT);

#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
  const int32_t photon_mode    = (photon_ctx != nullptr) ? photon_ctx->mode : 0;
  const bool photon_any        = (photon_ctx != nullptr) &&
                                 (photon_mode != 0 || photon_ctx->teacher_hook != nullptr);
  const bool photon_stage1     = (photon_ctx != nullptr) && (photon_mode == 1);
  const bool photon_stage2     = (photon_ctx != nullptr) && (photon_mode == 2);
  const bool photon_refresh3b  = (photon_ctx != nullptr) && (photon_mode == 3);
  const bool photon_skip_kv    = photon_stage2 && photon_ctx->use_skip_kv_write && w12_photon.loaded;
  const int32_t photon_k_early = (photon_stage1 || photon_stage2 ||
                                  (photon_ctx != nullptr && photon_ctx->teacher_hook != nullptr))
                                     ? std::max<int32_t>(1, std::min<int32_t>(3, photon_ctx->k_early_layers))
                                     : 0;
  const int32_t photon_il_begin = photon_stage2 ? photon_k_early : 0;
  const int32_t photon_il_end   = photon_stage1 ? photon_k_early : cfg.num_hidden_layers;
  const bool  want_qsa4m_update =
      superluminal && (!photon_any || photon_refresh3b) &&
      (kv_mode == GLIMMER_KV_ORBITAL_QSA) && qsa4m.ready && !deterministic;
  const bool  use_qsa4m_8086 =
      superluminal && (kv_mode == GLIMMER_KV_ORBITAL_QSA) && qsa4m.ready && !deterministic &&
      (!photon_any || photon_skip_kv || photon_refresh3b) &&
      (((photon_skip_kv || photon_refresh3b) ? pos0_host : (slot_seq_len[slot_id] + M)) +
           ((photon_skip_kv || photon_refresh3b) ? 0 : 512) >= qsa4m_threshold);
  // P1-1 + P2-7: Opt-in GLIMMER_HYPERPREFILL_QSA4M=1 requires --superluminal + ORBITAL_QSA + !deterministic!
  // Fail closed with a clear one-time stderr notice if requested without those prerequisites (never silent no-op!).
  const bool want_hyperprefill_qsa4m =
      (runtime_cfg.hyperprefill_qsa4m != 0) && superluminal &&
      (kv_mode == GLIMMER_KV_ORBITAL_QSA) && !deterministic && is_nvfp4_kv;
  if (runtime_cfg.hyperprefill_qsa4m != 0 && !want_hyperprefill_qsa4m && !warned_hyperprefill_qsa4m_guard) {
    warned_hyperprefill_qsa4m_guard = true;
    std::fprintf(stderr,
                 "[glimmer] Notice: GLIMMER_HYPERPREFILL_QSA4M=1 ignored (fail-closed to exact prefill): "
                 "requires :8086 --superluminal, kv_mode=ORBITAL_QSA, NVFP4 KV, and !deterministic "
                 "(superluminal=%d, kv_mode=%d, nvfp4=%d, det=%d)\n",
                 superluminal ? 1 : 0, static_cast<int>(kv_mode),
                 is_nvfp4_kv ? 1 : 0, deterministic ? 1 : 0);
  }
  if (want_hyperprefill_qsa4m && !hyperprefill_qsa_ws.ready) {
    if (!hyperprefill_qsa_ws.init(max_slots, max_ctx)) {
      if (!warned_hyperprefill_qsa4m_guard) {
        warned_hyperprefill_qsa4m_guard = true;
        std::fprintf(stderr,
                     "[glimmer] Warning: GLIMMER_HYPERPREFILL_QSA4M=1 workspace OOM; failing closed to exact prefill\n");
      }
    }
  }
  const glimmer_qsa4m::Qsa4MConfig qsa4m_cfg = use_qsa4m_8086
                                                   ? make_qsa4m_config()
                                                   : glimmer_qsa4m::Qsa4MConfig::lossless_8085();

  const bool  want_qsa_update =
      superluminal && !photon_any && (kv_mode == GLIMMER_KV_QSA) && qsa_cache.ready && !deterministic;
  const bool  use_qsa_8086 =
      want_qsa_update && is_nvfp4_kv && (slot_seq_len[slot_id] + 512 >= qsa_pol.qsa_threshold);
  const bool  want_selkv_update =
      superluminal && !is_tp() && !photon_any && !is_nope_kv_mode() && !is_kivi2_mode() &&
      (kv_mode == GLIMMER_KV_FULL_VMM) && selective_kv_active && selkv_rt.ready && !deterministic;
  const bool  use_selkv_8086 =
      want_selkv_update && !use_tree_mask && !full_prov_bias.enabled &&
      (M >= 1 && M <= glimmer_selkv::kMaxSelKvM);

  const bool  use_nope_gist_m1 =
      !photon_any && is_nope_kv_mode() && (M == 1) && !use_tree_mask &&
      (slot_id >= 0 && slot_id < max_slots) && nope_slots[slot_id].frame.ready;
  const bool  use_nope_gist_prefill_bounded =
      !photon_any && is_nope_kv_mode() && narmer_bounded_global_vmm && !use_nope_gist_m1 &&
      !use_tree_mask && (M >= 1) && (slot_id >= 0 && slot_id < max_slots) &&
      nope_slots[slot_id].frame.ready;
  int32_t nope_pf_dst_slot0 = -1;
  if (use_nope_gist_prefill_bounded) {
    const auto& ns = nope_slots[slot_id];
    const auto& c  = ns.frame.cfg;
    if (ns.anchor_len < c.anchor_cap && ns.anchor_len + M <= c.anchor_cap) {
      nope_pf_dst_slot0 = c.anchor_offset() + ns.anchor_len;
    } else if (ns.anchor_len >= c.anchor_cap && ns.window_len + M <= c.window_cap) {
      nope_pf_dst_slot0 = c.window_offset() + ns.window_len;
    }
  }
  const bool  use_kivi2_8086 =
      (!photon_any || photon_skip_kv || photon_refresh3b) && superluminal &&
      ((kv_mode == GLIMMER_KV_KIVI2 || kv_mode == GLIMMER_KV_ORBITAL_KIVI2) ||
       (!photon_any && kv_mode == GLIMMER_KV_KEEPKV_20_80)) &&
      kivi2_rt.ready && !use_tree_mask;
  const bool  use_orbital_kivi2_qsa =
      use_kivi2_8086 && (kv_mode == GLIMMER_KV_ORBITAL_KIVI2) && qsa4m.ready && !deterministic;
  const glimmer_qsa4m::Qsa4MConfig ok_qsa_cfg =
      use_orbital_kivi2_qsa ? make_qsa4m_config() : glimmer_qsa4m::Qsa4MConfig::lossless_8085();
  glimmer_kivi2_rt::Kivi2Qsa4MUpdateHook ok_upd_hook{};
  if (use_orbital_kivi2_qsa) {
    ok_upd_hook.ctx = this;
    ok_upd_hook.update_fn = [](void* ctx, const __nv_bfloat16* tk, const __nv_bfloat16* ck,
                               int32_t tl, int32_t cc, int32_t bb, int32_t sid,
                               int32_t alen, cudaStream_t st) {
      auto* self = static_cast<GlimmerHandle*>(ctx);
      self->qsa4m.update_from_kivi2_bf16(tk, ck, tl, cc, bb, sid, alen, st);
    };
  }
  struct OkSelCtx {
    GlimmerHandle* self;
    glimmer_qsa4m::Qsa4MConfig cfg;
  } ok_sel_ctx{this, ok_qsa_cfg};
  glimmer_kivi2_rt::Kivi2SparseSelHook ok_sel_hook{};
  if (use_orbital_kivi2_qsa && kivi2_rt.d_sel_64 != nullptr && kivi2_rt.d_cnt_64 != nullptr) {
    ok_sel_hook.ctx = &ok_sel_ctx;
    ok_sel_hook.d_sel_64 = kivi2_rt.d_sel_64;
    ok_sel_hook.d_cnt_64 = kivi2_rt.d_cnt_64;
    ok_sel_hook.cap64 = kivi2_rt.sel_64_cap;
    ok_sel_hook.min_sealed_blk = std::max<int32_t>(1, qsa4m_threshold / glimmer_kivi2::kBlkTok);
    ok_sel_hook.select_fn = [](void* ctx, const __nv_bfloat16* q_sel, int32_t g_idx, int32_t sid,
                               int32_t n_sb, int32_t sel_m, int32_t /*total_m*/, cudaStream_t st) {
      auto* sc = static_cast<OkSelCtx*>(ctx);
      sc->self->qsa4m.select_l1_to_blk64_layer(
          q_sel, g_idx, sid, n_sb, sel_m, sc->cfg,
          sc->self->orbital_ring.d_ring, sc->self->orbital_ring.n_slots,
          sc->self->kivi2_rt.d_sel_64, sc->self->kivi2_rt.d_cnt_64,
          sc->self->kivi2_rt.sel_64_cap, st);
    };
  }
  int32_t nope_dst_slot   = -1;
  int32_t nope_active_len = 0;
  if (use_nope_gist_m1) {
    const auto& ns = nope_slots[slot_id];
    const auto& c  = ns.frame.cfg;
    if (ns.anchor_len < c.anchor_cap) {
      nope_dst_slot = c.anchor_offset() + ns.anchor_len;
    } else if (ns.window_len < c.window_cap) {
      nope_dst_slot = c.window_offset() + ns.window_len;
    }
    if (nope_dst_slot >= 0 && nope_dst_slot < c.frame_cap()) {
      nope_active_len = std::max<int32_t>(ns.active_frame_len(), nope_dst_slot + 1);
    } else {
      nope_dst_slot = -1;
    }
  }

  const bool  use_mix1_8086   = superluminal && mix1_pack.loaded && (M <= 64);
#else
  (void)superluminal;
  (void)is_nvfp4_kv;
  (void)defer_kivi2_commit;
  const bool  use_qsa4m_8086 = false;
  const bool  use_qsa_8086 = false;
  const bool  use_selkv_8086 = false;
  const bool  use_nope_gist_m1 = false;
  const bool  use_nope_gist_prefill_bounded = false;
  const bool  use_kivi2_8086 = false;
  const bool  use_mix1_8086 = false;
#endif  // STRATA_ENABLE_SUPERLUMINAL_ENABLED
  static const bool pf_fast_on = []() {
    const char* ev = std::getenv("STRATA_PF_FAST");
    return !(ev != nullptr && std::strcmp(ev, "0") == 0);
  }();
  static const bool pf_double_f16 = []() {
    const char* ev = std::getenv("STRATA_PF_DOUBLE_F16");
    return (ev == nullptr || std::atoi(ev) != 0);
  }();
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
  const bool  full_prov_on  = superluminal && !is_tp() && !is_nope_kv_mode() && full_prov_bias.enabled;
#else
  const bool  full_prov_on  = false;
#endif
  const bool  use_pf_f16    = pf_fast_on && glimmer_hw::glimmer_device_profile().has_pdl_tma &&
                              (M > 64) && (M <= prefill_chunk_cap) && (d_prefill_f16 != nullptr) &&
                              !use_tree_mask && !use_kivi2_8086 &&
                              use_tc_flash_prefill && !full_prov_on;
  const bool  use_sm8x_pf_f16 = !glimmer_hw::glimmer_device_profile().has_pdl_tma &&
                                (M >= 2) && (M <= prefill_chunk_cap) && (d_prefill_f16 != nullptr);
  __half* const pre_f16     = (M >= 1 && M <= 64 && tma_f16_ws.d_x_f16 != nullptr)
                                  ? tma_f16_ws.d_x_f16
                                  : (((use_pf_f16 && pf_double_f16) || use_sm8x_pf_f16) ? d_prefill_f16 : nullptr);

  // Wave 8 Stream-K GEMM + PDL Tail-Chained Attention (strictly 0.000000 KL!)
  // Wave 10 Hardware gates: W4A16 Stream-K & PDL >= cc 9.0; W4A4 Stream-K requires sm_12x FP4 MMA!
  const auto& w8_hw_prof = glimmer_hw::glimmer_device_profile();
  const int32_t w8_sm_tag = w8_hw_prof.sm_arch_tag;
  cudaStreamCaptureStatus w8_cap_st = cudaStreamCaptureStatusNone;
  const bool w8_is_capturing =
      (cudaStreamIsCapturing(s, &w8_cap_st) == cudaSuccess && w8_cap_st != cudaStreamCaptureStatusNone);
  __half* const attn_pre_f16 = pre_f16;
  const bool  parity_strict = deterministic || env_parity_strict_enabled();
  const bool  use_w8_streamk =
      (w8_sm_tag >= 90) &&
      ((wave8_flags & GLIMMER_W8_FLAG_STREAMK_GEMM) != 0ULL) &&
      (wave8_streamk_ws.d_partials != nullptr) &&
      ((M == 1) || (parity_strict && M >= 2 && M <= 64));
  const bool  use_w8_streamk_w4a4 = use_w8_streamk && w8_hw_prof.has_sm12x_fp4_mma;
  const bool  w8_high_sm_gpu = (w8_hw_prof.num_sms > 64);
  const bool  w8_drop_sumsq_m1 =
      !parity_strict && (w8_high_sm_gpu || glimmer_pdl_attn::gb10_oproj_416_enabled(w8_hw_prof));
  static const bool env_5090_drop_dead_f16 = []() {
    const char* ev = std::getenv("NEUTR_5090_DROP_DEAD_F16");
    return !(ev != nullptr && ev[0] == '0' && ev[1] == '\0');
  }();
  const bool  w8_skip_pre_f16_m1 =
      env_5090_drop_dead_f16 && (w8_sm_tag == 120) && w8_high_sm_gpu &&
      use_w8_streamk && !parity_strict && (M == 1) && !use_tree_mask &&
      !use_nope_gist_m1 && !use_kivi2_8086 && !use_qsa4m_8086 && !use_qsa_8086 && !use_selkv_8086;
  const bool  use_w8_pdl =
      (w8_sm_tag >= 90) &&
      ((wave8_flags & GLIMMER_W8_FLAG_PDL_ATTN) != 0ULL) &&
      (wave8_pdl_ws.d_qkvg != nullptr) && (M == 1 && wave8_pdl_ws.max_M >= 1) &&
      !use_tree_mask && (pre_f16 != nullptr)
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
      && !photon_any
#endif
      ;
  const glimmer_streamk::GlimmerL2InversionPolicy* w8_l2_pol =
      (!w8_is_capturing && use_w8_streamk) ? &wave8_l2_policy : nullptr;
  uint64_t w8_layer_sk_cnt  = 0ULL;
  uint64_t w8_layer_pdl_cnt = 0ULL;

  // 0. If M=16/32 Tree-Masked Verify, build device-only tree attention descriptor (< 3 us, Graph-safe!)
  if (use_tree_mask && tree_desc.ready) {
    const int32_t tree_splits = deterministic ? 1 : strict_attn_splits(w8_hw_prof);
    k_glimmer_fill_tree_plan<<<1u, 64u, 0, s>>>(
        tree_desc.d_plan, slot_id, d_pos0, d_tree_mask, d_tree_depth, M, tree_splits);
    glimmer_mixed::launch_build_mixed_batch_desc(tree_desc, s);
  }

  // 1. Embedding lookup + unweighted embed_norm (eps=1e-5)
  if (!embeds_already_in_dh) {
    glimmer_tc::embed_gather_nvfp4(
        embed_tokens, d_toks_in, M, /*out_raw=*/nullptr, /*out_norm=*/d_h,
        cfg.rms_norm_eps, s);
  }

  // 2. Layer 0 (or K_early in PHOTON Stage 2) pre-attention centered RMSNorm (eps=1e-5) -> BF16 + FP16
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
  const int32_t first_il = photon_il_begin;
  const int32_t end_il   = photon_il_end;
#else
  const int32_t first_il = 0;
  const int32_t end_il   = cfg.num_hidden_layers;
#endif
  glimmer_attn::launch_rmsnorm_centered(
      d_h, layers[first_il].d_input_ln_w, d_x_norm, M, kHidden, cfg.rms_norm_eps, s,
      w8_skip_pre_f16_m1 ? nullptr : pre_f16);

  // 3. 52 Dense Decoder Layers (sliced for PHOTON Stage 1/2 when photon_ctx != nullptr)
  const int32_t eff_splits = deterministic
      ? 1
      : ((parity_strict && M <= 64) ? strict_attn_splits(w8_hw_prof) : n_splits_override);

  for (int32_t il = first_il; il < end_il; ++il) {
    const auto& L = layers[il];
    const bool is_glob = glimmer_attn::is_global_layer(il);

    // 3a. DFlash-2 5-Tap Capture BEFORE layer `il` runs (`h` entering layer `il`!)
    if (capture_taps && has_dflash && d_df2_taps != nullptr && tap_skip < M) {
      int32_t tap_idx = -1;
      if (is_tap_layer(il, tap_idx)) {
        const int32_t tap_cnt = std::min<int32_t>(M - tap_skip, df2_taps_cap);
        if (tap_cnt > 0) {
          const dim3 cur_tap_grid(static_cast<unsigned>((kHidden + 255) / 256),
                                  static_cast<unsigned>(tap_cnt));
          k_glimmer_capture_tap_bf16_to_f32<<<cur_tap_grid, 256, 0, s>>>(
              d_h + static_cast<int64_t>(tap_skip) * kHidden,
              d_df2_taps, tap_cnt, kHidden, tap_idx, cfg.dflash.n_taps);
          // Wave 4/5 Overlapped low-priority s_ctx Context KV stage right after Layer 49 tap!
          if (async_stage_ctx_kv && spec_runner && spec_state.s_ctx != nullptr &&
              tap_idx == cfg.dflash.n_taps - 1 && tap_cnt <= glimmer::kSpecMaxVerifyNodes) {
            (void)spec_runner->record_tap49_event(s);
            (void)spec_runner->launch_async_ctx_kv_stage(
                dflash, d_df2_taps, tap_cnt, df2_is_neutr, df2_spline_tbl, s);
          }
        }
      }
    }


    // 3b..3e. Wave 8 PDL Tail-Chained Attention (Stage 1+2+3, 0 ULP, SMEM <= 99 KiB)
    const bool layer_w8_pdl =
        use_w8_pdl && !full_prov_on &&
        (w8_high_sm_gpu || !use_w8_streamk) &&
        (!is_glob || (!use_nope_gist_m1 && !use_kivi2_8086 && !use_qsa4m_8086 && !use_qsa_8086 && !use_selkv_8086)) &&
        !(M >= 32 && use_tc_flash_prefill);
    bool pdl_handled_oproj = false;
    if (layer_w8_pdl) {
      glimmer_pdl_attn::PdlAttnWorkspace lws = wave8_pdl_ws;
      bool commit_swa_after = true;
      if (!is_glob && M > 1 && stage_swa_for_spec) {
        lws.d_swa_stage  = d_spec_swa_stage + static_cast<size_t>(glimmer_attn::swa_layer_idx(il)) * kMaxBatchSpecTokens;
        commit_swa_after = false;
      }
      cudaError_t pdl_err = cudaSuccess;
      if (use_w8_streamk) {
        // Stream-K W4A16 QKVGate (0 ULP invariant across M=1/16/64/128 and sm_120a/sm_121a!)
        // tail-chained directly into PDL Stage 1b (QK-Norm/RoPE/KVStore) -> Stage 2 -> Stage 3 BF16!
        const auto qkv_plan = glimmer_streamk::SplitKPlan::canonical_for_shape(L.W_qkvg.N, L.W_qkvg.K, 1, false);
        pdl_err = glimmer_streamk::gemm_streamk_w4a16<true>(
            L.W_qkvg, d_x_norm, M, qkv_plan, &wave8_streamk_ws, w8_l2_pol, lws.d_qkvg, nullptr, s, 1.0f);
        if (pdl_err == cudaSuccess) {
          w8_layer_sk_cnt += 1;
          const dim3 rope_grid(M, glimmer_pdl_attn::kHq + glimmer_pdl_attn::kHkv);
          if (!is_glob) {
            glimmer_attn::BF16Block16KV* swa_ptr = kv.swa_layer_ptr(slot_id, il);
            glimmer_attn::BF16TokenKV* eff_stage = (M > 1) ? lws.d_swa_stage : nullptr;
            if (glimmer_pdl_attn::sm120_shared_rope_enabled(w8_hw_prof)) {
              pdl_err = glimmer_pdl_attn::ptx::launch_pdl<true>(
                  glimmer_pdl_attn::k_pdl_qknorm_rope_kvstore_srope<true>,
                  dim3(M, 1), dim3(1024), 0, s,
                  lws.d_qkvg, lws.d_q_rot, swa_ptr, eff_stage,
                  d_pos0, pos0_host, M, glimmer_attn::kRopeTheta, glimmer_attn::kRmsEps);
            } else {
              pdl_err = glimmer_pdl_attn::ptx::launch_pdl<true>(
                  glimmer_pdl_attn::k_pdl_qknorm_rope_kvstore<false, false, true>,
                  rope_grid, dim3(64), 0, s,
                  lws.d_qkvg, lws.d_q_rot, swa_ptr, static_cast<uint8_t*>(nullptr), eff_stage,
                  d_pos0, pos0_host, M, glimmer_attn::kRopeTheta, glimmer_attn::kRmsEps);
            }
          } else if (is_nvfp4_kv) {
            uint8_t* g_ptr = reinterpret_cast<uint8_t*>(kv.global_nvfp4_ptr(slot_id, il));
            pdl_err = glimmer_pdl_attn::ptx::launch_pdl<true>(
                glimmer_pdl_attn::k_pdl_qknorm_rope_kvstore<true, true, true>,
                rope_grid, dim3(64), 0, s,
                lws.d_qkvg, lws.d_q_rot, static_cast<glimmer_attn::BF16Block16KV*>(nullptr), g_ptr,
                static_cast<glimmer_attn::BF16TokenKV*>(nullptr),
                d_pos0, pos0_host, M, glimmer_attn::kRopeTheta, glimmer_attn::kRmsEps);
          } else {
            uint8_t* g_ptr = reinterpret_cast<uint8_t*>(kv.global_bf16_ptr(slot_id, il));
            pdl_err = glimmer_pdl_attn::ptx::launch_pdl<true>(
                glimmer_pdl_attn::k_pdl_qknorm_rope_kvstore<true, false, true>,
                rope_grid, dim3(64), 0, s,
                lws.d_qkvg, lws.d_q_rot, static_cast<glimmer_attn::BF16Block16KV*>(nullptr), g_ptr,
                static_cast<glimmer_attn::BF16TokenKV*>(nullptr),
                d_pos0, pos0_host, M, glimmer_attn::kRopeTheta, glimmer_attn::kRmsEps);
          }
        }
      } else {
        pdl_err = glimmer_pdl_attn::launch_stage1_qkvgate_and_rope<true>(
            L.W_qkvg, pre_f16, lws, kv, il, slot_id, d_pos0, pos0_host, M, s, 1.0f);
      }
      if (pdl_err == cudaSuccess) {
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
        if (is_glob && want_qsa4m_update) {
          qsa4m.update_layers(kv, glimmer_attn::global_layer_idx(il), 1, slot_id, d_pos0, pos0_host, M, 0, s);
        } else if (is_glob && want_qsa_update) {
          glimmer_qsa::launch_glimmer_qsa_update_layer(kv, qsa_cache, il, slot_id, d_pos0, pos0_host, M, s);
        } else if (is_glob && want_selkv_update) {
          selkv_rt.update_layer(kv, glimmer_attn::global_layer_idx(il), slot_id, d_pos0, pos0_host, M, s);
        }
#endif
        pdl_err = glimmer_pdl_attn::launch_stage2_splitkv64_attn_gate<true>(
            lws, kv, il, slot_id, d_pos0, pos0_host, M, commit_swa_after, eff_splits, cfg.attn_scale, s,
            /*skip_attn_bf16_out=*/(w8_sm_tag == 120 && w8_high_sm_gpu && env_5090_drop_dead_f16));
      }
      if (pdl_err == cudaSuccess) {
        pdl_err = glimmer_pdl_attn::launch_stage3_oproj_res_sumsq<glimmer_pdl_attn::Stage3Mode::POSTNORM_SUB_SUMSQ, true>(
            L.W_o, lws.d_attn_f16, nullptr, d_sub_out,
            (M == 1 && w8_drop_sumsq_m1) ? nullptr : lws.d_partial_sum_sq, M, s, 1.0f,
            lws.d_oproj_half, lws.d_oproj_arr);
        if (pdl_err == cudaSuccess) {
          w8_layer_pdl_cnt += 1;
        } else {
          (void)cudaGetLastError();
          glimmer_tma::gemm_nvfp4_w4a16_best(
              L.W_o, nullptr, M, &tma_f16_ws, d_sub_out, nullptr, s, 1.0f, lws.d_attn_f16);
        }
        pdl_handled_oproj = true;
      } else {
        (void)cudaGetLastError();
        pdl_handled_oproj = false;
      }
    }

    if (!pdl_handled_oproj) {
    // 3b. Fused QKVGate projection [M, 8704] (Stream-K / Prefill-F16 / TMA)
    const bool w8_pdl_flag_on =
        (w8_sm_tag >= 90) &&
        ((wave8_flags & GLIMMER_W8_FLAG_PDL_ATTN) != 0ULL);
    static const bool unblock_gb10_sk = []() {
      const char* ev = std::getenv("STRATA_GB10_UNBLOCK_SK");
      return !(ev && std::strcmp(ev, "0") == 0);
    }();
    const bool use_w8_sk_qkv  = use_w8_streamk && (parity_strict || w8_high_sm_gpu || !w8_pdl_flag_on || unblock_gb10_sk);
    bool qkv_done_sk = false;
    if (use_w8_sk_qkv && M <= 64) {
      const auto qkv_plan = glimmer_streamk::SplitKPlan::canonical_for_shape(L.W_qkvg.N, L.W_qkvg.K, 1, false);
      if (glimmer_streamk::gemm_streamk_w4a16<true>(
              L.W_qkvg, d_x_norm, M, qkv_plan, &wave8_streamk_ws, w8_l2_pol, d_qkvg, nullptr, s, 1.0f) == cudaSuccess) {
        w8_layer_sk_cnt += 1;
        qkv_done_sk = true;
      } else {
        (void)cudaGetLastError();
      }
    }
    if (!qkv_done_sk) {
      if (use_pf_f16 && pre_f16 != nullptr) {
        glimmer_prefill_fast::gemm_w4a16_prefill_f16(
            L.W_qkvg, pre_f16, M, d_qkvg, nullptr, s, 1.0f);
      } else if (use_pf_f16) {
        glimmer_prefill_fast::gemm_w4a16_prefill_bf16_via_f16(
            L.W_qkvg, d_x_norm, d_prefill_f16, static_cast<int64_t>(prefill_chunk_cap) * kHidden,
            M, d_qkvg, nullptr, s, 1.0f);
      } else {
        const __half* const qkv_pre_f16 = w8_skip_pre_f16_m1 ? nullptr : pre_f16;
        glimmer_tma::gemm_nvfp4_w4a16_best(
            L.W_qkvg, (M == 1 && qkv_pre_f16 != nullptr) ? nullptr : d_x_norm,
            M, &tma_f16_ws, d_qkvg, nullptr, s, 1.0f, qkv_pre_f16);
      }
    }

    // 3c & 3d. QK-Norm + NeoX RoPE/NoPE + KV Store + 16:1 GQA FlashAttention + Fused Sigmoid Gate
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
    // PHOTON: capture pre-norm Global NoPE K/V right after QKVGate projection (before QK-norm/store).
    __nv_bfloat16* photon_kc_ptr = nullptr;
    __nv_bfloat16* photon_vc_ptr = nullptr;
    bool photon_kv_extracted = false;
    if (is_glob && photon_any) {
      const int32_t g_idx_ph = glimmer_attn::global_layer_idx(il);
      const bool need_tap_kv = (photon_ctx->teacher_hook != nullptr &&
                                photon_ctx->teacher_hook->on_global_kv != nullptr);
      photon_kc_ptr = photon_ctx->d_k_tmp ? photon_ctx->d_k_tmp : w12_photon.d_k_coarse;
      photon_vc_ptr = photon_ctx->d_v_tmp ? photon_ctx->d_v_tmp : w12_photon.d_v_coarse;
      const int32_t kv_cap_ph = photon_ctx->d_k_tmp ? photon_ctx->k_tmp_cap : w12_photon.max_mc_cap;
      if ((need_tap_kv || photon_skip_kv) && photon_kc_ptr != nullptr && photon_vc_ptr != nullptr &&
          kv_cap_ph > 0) {
        if (M <= kv_cap_ph) {
          glimmer_photon::GlimmerPhotonRuntime::launch_extract_kv(
              d_qkvg, kQkvGateDim, kQDim, kKvDim, photon_kc_ptr, photon_vc_ptr, M, s);
          photon_kv_extracted = true;
          if (need_tap_kv) {
            photon_ctx->teacher_hook->on_global_kv(
                photon_ctx->teacher_hook->user_ctx, g_idx_ph, photon_stage2,
                photon_kc_ptr, photon_vc_ptr, M, s);
          }
        } else if (need_tap_kv) {
          for (int32_t off = 0; off < M; off += kv_cap_ph) {
            const int32_t sub = std::min<int32_t>(kv_cap_ph, M - off);
            glimmer_photon::GlimmerPhotonRuntime::launch_extract_kv(
                d_qkvg + static_cast<size_t>(off) * kQkvGateDim,
                kQkvGateDim, kQDim, kKvDim, photon_kc_ptr, photon_vc_ptr, sub, s);
            photon_ctx->teacher_hook->on_global_kv(
                photon_ctx->teacher_hook->user_ctx, g_idx_ph, photon_stage2,
                photon_kc_ptr, photon_vc_ptr, sub, s);
          }
        }
      }
    }
    const int32_t  eff_pos0_h = photon_stage2
                                    ? (is_glob ? photon_ctx->glob_pos0 : photon_ctx->swa_pos0)
                                    : pos0_host;
    const int32_t* eff_d_pos0 = photon_stage2 ? nullptr : d_pos0;
#else
    const int32_t  eff_pos0_h = pos0_host;
    const int32_t* eff_d_pos0 = d_pos0;
#endif
    bool attn_wrote_pre_f16 = false;
    if (use_tree_mask && tree_desc.ready) {
      // Wave 4/5 Zero-Copy direct swa_stage_override: DELETES all 39 k_glimmer_copy_swa_stage launches!
      glimmer_attn::BF16TokenKV* swa_st =
          is_glob ? nullptr
                  : (d_spec_swa_stage + static_cast<size_t>(glimmer_attn::swa_layer_idx(il)) * kMaxBatchSpecTokens);
      glimmer_mixed::launch_mixed_qknorm_rope_kvstore_packed(
          d_qkvg, d_q_rot, kv, il, tree_desc, swa_st, /*graph_safe=*/true, s, M);
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
      if (is_glob && want_qsa4m_update && M <= 64) {
        qsa4m.update_layers(kv, glimmer_attn::global_layer_idx(il), 1, slot_id, d_pos0, pos0_host, M, 0, s);
      } else if (is_glob && want_qsa_update && M <= 64) {
        glimmer_qsa::launch_glimmer_qsa_update_layer(
            kv, qsa_cache, il, slot_id, d_pos0, pos0_host, M, s);
      } else if (is_glob && want_selkv_update && M <= 64) {
        selkv_rt.update_layer(kv, glimmer_attn::global_layer_idx(il), slot_id, d_pos0, pos0_host, M, s);
      }
      if (is_glob && use_qsa4m_8086 && M <= 64 && qsa_ws.d_sel_blks != nullptr) {
        qsa4m.select_and_expand_layer(
            d_q_rot, glimmer_attn::global_layer_idx(il), slot_id, d_pos0, pos0_host, M,
            qsa4m_cfg, orbital_ring.d_ring, orbital_ring.n_slots, qsa_ws, s);
        if (is_nvfp4_kv) {
          dispatch_qsa4m_sparse_attn_layer(
              il, slot_id, d_pos0, pos0_host, M, d_tree_mask, eff_splits, attn_pre_f16, attn_wrote_pre_f16, s,
              full_prov_on ? full_prov_layer_bias_ptr(il) : nullptr,
              full_prov_on ? full_prov_slot_tags_ptr(slot_id) : nullptr,
              full_prov_on ? full_prov_bias.n_tags : 0,
              full_prov_on ? full_prov_bias.max_ctx : 0);
        } else {
          glimmer_mixed::launch_mixed_attention_gated(
              d_q_rot, d_qkvg + (kQDim + 2 * kKvDim), kQkvGateDim,
              d_attn_out, kv, tree_attn_ws, il, tree_desc, /*commit_swa_after=*/false,
              cfg.attn_scale, /*graph_safe=*/true, s, /*swa_stage_override=*/swa_st, attn_pre_f16, M);
          attn_wrote_pre_f16 = (attn_pre_f16 != nullptr);
        }
      } else if (is_glob && use_qsa_8086 && M <= 64) {
        glimmer_qsa::launch_glimmer_global_attn_qsa_gated(
            d_q_rot, d_qkvg + (kQDim + 2 * kKvDim), kQkvGateDim,
            d_attn_out, kv, qsa_cache, qsa_ws, il, slot_id, d_pos0, pos0_host, M,
            qsa_pol, d_tree_mask, cfg.attn_scale, eff_splits, s,
            full_prov_on ? full_prov_layer_bias_ptr(il) : nullptr,
            full_prov_on ? full_prov_slot_tags_ptr(slot_id) : nullptr,
            full_prov_on ? full_prov_bias.n_tags : 0,
            full_prov_on ? full_prov_bias.max_ctx : 0);
      } else {
        glimmer_mixed::launch_mixed_attention_gated(
            d_q_rot, d_qkvg + (kQDim + 2 * kKvDim), kQkvGateDim,
            d_attn_out, kv, tree_attn_ws, il, tree_desc, /*commit_swa_after=*/false,
            cfg.attn_scale, /*graph_safe=*/true, s, /*swa_stage_override=*/swa_st, attn_pre_f16, M);
        attn_wrote_pre_f16 = (attn_pre_f16 != nullptr);
      }
#else
      glimmer_mixed::launch_mixed_attention_gated(
          d_q_rot, d_qkvg + (kQDim + 2 * kKvDim), kQkvGateDim,
          d_attn_out, kv, tree_attn_ws, il, tree_desc, /*commit_swa_after=*/false,
          cfg.attn_scale, /*graph_safe=*/true, s, /*swa_stage_override=*/swa_st, attn_pre_f16, M);
      attn_wrote_pre_f16 = (attn_pre_f16 != nullptr);
#endif
    } else {
      glimmer_attn::BF16TokenKV* swa_stage = nullptr;
      bool commit_swa_after = true;
      if (!is_glob) {
        if (stage_swa_for_spec && M > 1) {
          const int32_t s_idx = glimmer_attn::swa_layer_idx(il);
          swa_stage = d_spec_swa_stage + static_cast<size_t>(s_idx) * kMaxBatchSpecTokens;
          commit_swa_after = false;
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
        } else if (photon_refresh3b) {
          // Stage-3b exact refresh: stage SWA K/V locally and NEVER commit into live SWA-2048 ring!
          swa_stage = attn_ws.d_swa_stage;
          commit_swa_after = false;
#endif
        } else if (M > 1) {
          if (eff_d_pos0 != nullptr || eff_pos0_h < 0 || (eff_pos0_h + M > glimmer_attn::kSwaWindow)) {
            swa_stage = attn_ws.d_swa_stage;
            commit_swa_after = true;
          } else {
            // Non-wrapping SWA prefill (pos0 + M <= 2048): direct ring write has zero aliasing!
            swa_stage = nullptr;
            commit_swa_after = false;
          }
        }
      }
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
      if (is_glob && use_kivi2_8086) {
        // Stage-3b refreshes a historical 64-tok-aligned span [win_base_pos, win_base_pos + M)
        // after Stage 2 already sealed up to win_end: clamp history strictly to [0, win_base_pos)
        // so refreshed tokens attend causally with zero future leakage and zero self-duplication.
        const int32_t kivi2_sealed_limit =
            photon_refresh3b ? (photon_ctx->win_base_pos / glimmer_kivi2::kBlkTok) : -1;
        kivi2_rt.launch_global_qknorm_and_attn(
            slot_id, il, d_qkvg, d_q_rot, d_attn_out, attn_pre_f16,
            attn_ws, (M == 1 && d_pos0 != nullptr) ? d_pos0 : nullptr,
            M, cfg.attn_scale, glimmer_hw::glimmer_device_profile().effective_sms(), s,
            defer_kivi2_commit,
            use_orbital_kivi2_qsa ? &ok_sel_hook : nullptr,
            kivi2_sealed_limit,
            full_prov_on ? full_prov_layer_bias_ptr(il) : nullptr,
            full_prov_on ? full_prov_slot_tags_ptr(slot_id) : nullptr,
            full_prov_on ? full_prov_bias.n_tags : 0,
            full_prov_on ? full_prov_bias.max_ctx : 0);
        attn_wrote_pre_f16 = (attn_pre_f16 != nullptr);
        if (photon_skip_kv) {
          if (!kivi2_rt.last_commit_ok || !photon_kv_extracted ||
              photon_kc_ptr == nullptr || photon_vc_ptr == nullptr ||
              photon_ctx->win_tokens <= 0) {
            kivi2_rt.last_commit_ok = false;
          } else {
            const int32_t g_idx_sk = glimmer_attn::global_layer_idx(il);
            for (int32_t tile_off = 0; tile_off < photon_ctx->win_tokens;
                 tile_off += glimmer_photon::kPhotonSkipTileToks) {
              const int32_t T_tile = std::min<int32_t>(
                  glimmer_photon::kPhotonSkipTileToks, photon_ctx->win_tokens - tile_off);
              if (!w12_photon.launch_skip_kv_tile(
                      g_idx_sk, photon_kc_ptr, photon_vc_ptr,
                      w12_photon.d_k_full, w12_photon.d_v_full,
                      tile_off, T_tile, M, cfg.rms_norm_eps, s)) {
                kivi2_rt.last_commit_ok = false;
                break;
              }
              const __nv_bfloat16* d_kn = kivi2_rt.write_external_fullrate_layer_bf16(
                  slot_id, g_idx_sk, w12_photon.d_k_full, w12_photon.d_v_full,
                  photon_ctx->win_base_pos + tile_off, T_tile,
                  /*apply_knorm=*/true, /*is_overwrite=*/false, cfg.rms_norm_eps, s);
              if (d_kn == nullptr) {
                kivi2_rt.last_commit_ok = false;
                break;
              }
              if (use_orbital_kivi2_qsa) {
                qsa4m.update_layer_from_kivi2_bf16(
                    g_idx_sk, d_kn, photon_ctx->win_base_pos + tile_off, T_tile, slot_id, s, 0);
              }
            }
          }
        } else if (photon_refresh3b) {
          const int32_t g_idx_rf = glimmer_attn::global_layer_idx(il);
          const __nv_bfloat16* d_kn = kivi2_rt.write_external_fullrate_layer_bf16(
              slot_id, g_idx_rf,
              kivi2_rt.chunk_k_layer(g_idx_rf), kivi2_rt.chunk_v_layer(g_idx_rf),
              photon_ctx->win_base_pos, M,
              /*apply_knorm=*/false, /*is_overwrite=*/true, cfg.rms_norm_eps, s);
          if (d_kn == nullptr) {
            kivi2_rt.last_commit_ok = false;
          } else if (use_orbital_kivi2_qsa) {
            // Preserve full slot_seq_len[slot_id] so L2/L3 min/max boxes do not truncate
            // children >= win_base_pos + M when overwriting a historical Stage-3b span.
            qsa4m.update_layer_from_kivi2_bf16(
                g_idx_rf, d_kn, photon_ctx->win_base_pos, M, slot_id, s, slot_seq_len[slot_id]);
          }
        }
      } else {
      const bool g_use_zero_stage_pos =
          is_glob && !photon_any && narmer_bounded_global_vmm &&
          ((use_nope_gist_m1 && nope_dst_slot >= 0) ||
           (use_nope_gist_prefill_bounded && nope_pf_dst_slot0 >= 0 &&
            M <= std::max<int32_t>(16, prefill_chunk_cap)));
      const int32_t* kv_d_pos0 = g_use_zero_stage_pos ? nullptr : eff_d_pos0;
      const int32_t  kv_pos0_h = g_use_zero_stage_pos ? 0 : eff_pos0_h;
      glimmer_attn::launch_fused_qknorm_rope_kvstore_packed(
          d_qkvg, d_q_rot, kv, il, slot_id,
          (!is_glob && photon_refresh3b) ? nullptr : kv_d_pos0,
          (!is_glob && photon_refresh3b) ? 0 : kv_pos0_h,
          M, swa_stage, s);
      if (is_glob && want_qsa4m_update) {
        const int32_t qsa_tot_len = photon_refresh3b ? slot_seq_len[slot_id] : 0;
        qsa4m.update_layers(kv, glimmer_attn::global_layer_idx(il), 1, slot_id, d_pos0, pos0_host, M, qsa_tot_len, s);
        if (want_hyperprefill_qsa4m && hyperprefill_qsa_ws.ready && eff_d_pos0 == nullptr) {
          if (photon_refresh3b) {
            hyperprefill_qsa_ws.clamp_slot_sealed_floor(slot_id, eff_pos0_h);
          }
          const int32_t seal_tot = (qsa_tot_len > 0) ? qsa_tot_len : (eff_pos0_h + M);
          hyperprefill_qsa_ws.seal_layer_nvfp4(
              kv.global_nvfp4_ptr(slot_id, il), slot_id,
              glimmer_attn::global_layer_idx(il), eff_pos0_h, M, seal_tot, s);
        }
      } else if (is_glob && want_qsa_update) {
        glimmer_qsa::launch_glimmer_qsa_update_layer(
            kv, qsa_cache, il, slot_id, d_pos0, pos0_host, M, s);
      } else if (is_glob && want_selkv_update) {
        selkv_rt.update_layer(kv, glimmer_attn::global_layer_idx(il), slot_id, d_pos0, pos0_host, M, s);
      }
      if (is_glob && use_nope_gist_m1 && nope_dst_slot >= 0) {
        const int32_t g_idx = glimmer_attn::global_layer_idx(il);
        auto& ns = nope_slots[slot_id];
        const uint8_t* g_slot_base = kv.global_base_bytes() +
                                     static_cast<size_t>(slot_id) * kv.global_slot_stride_bytes();
        if (is_nvfp4_kv) {
          k_glimmer_nope_gist_ingest_from_kv<true><<<dim3(1u, 2u, 1u), 128u, 0, s>>>(
              g_slot_base, kv.global_layer_bytes,
              ns.frame.d_k_q, ns.frame.d_k_sc, ns.frame.d_v_q, ns.frame.d_v_sc,
              ns.frame.d_mass, ns.frame.d_attn_bias,
              ns.frame.cfg.frame_cap(), kv_pos0_h, nope_dst_slot, 1, g_idx);
        } else {
          k_glimmer_nope_gist_ingest_from_kv<false><<<dim3(1u, 2u, 1u), 128u, 0, s>>>(
              g_slot_base, kv.global_layer_bytes,
              ns.frame.d_k_q, ns.frame.d_k_sc, ns.frame.d_v_q, ns.frame.d_v_sc,
              ns.frame.d_mass, ns.frame.d_attn_bias,
              ns.frame.cfg.frame_cap(), kv_pos0_h, nope_dst_slot, 1, g_idx);
        }
        (void)glimmer_nope_gist::launch_nope_gist_attn_decode<__nv_bfloat16>(
            d_q_rot, ns.frame, g_idx, d_attn_out, 32, nope_active_len, cfg.attn_scale, s,
            narmer_prov_layer_bias_ptr(il), narmer_prov_frame_tags_ptr(slot_id),
            narmer_prov_bias.enabled ? narmer_prov_bias.n_tags : 0);
        k_glimmer_apply_sigmoid_gate_bf16<<<32u, 128u, 0, s>>>(
            d_attn_out, d_qkvg + (kQDim + 2 * kKvDim), pre_f16);
        attn_wrote_pre_f16 = (pre_f16 != nullptr);
      } else if (is_glob && use_nope_gist_prefill_bounded && nope_pf_dst_slot0 >= 0) {
        const int32_t g_idx = glimmer_attn::global_layer_idx(il);
        auto& ns = nope_slots[slot_id];
        const uint8_t* g_slot_base = kv.global_base_bytes() +
                                     static_cast<size_t>(slot_id) * kv.global_slot_stride_bytes();
        if (is_nvfp4_kv) {
          k_glimmer_nope_gist_ingest_from_kv<true><<<dim3(static_cast<unsigned>(M), 2u, 1u), 128u, 0, s>>>(
              g_slot_base, kv.global_layer_bytes,
              ns.frame.d_k_q, ns.frame.d_k_sc, ns.frame.d_v_q, ns.frame.d_v_sc,
              ns.frame.d_mass, ns.frame.d_attn_bias,
              ns.frame.cfg.frame_cap(), 0, nope_pf_dst_slot0, M, g_idx);
        } else {
          k_glimmer_nope_gist_ingest_from_kv<false><<<dim3(static_cast<unsigned>(M), 2u, 1u), 128u, 0, s>>>(
              g_slot_base, kv.global_layer_bytes,
              ns.frame.d_k_q, ns.frame.d_k_sc, ns.frame.d_v_q, ns.frame.d_v_sc,
              ns.frame.d_mass, ns.frame.d_attn_bias,
              ns.frame.cfg.frame_cap(), 0, nope_pf_dst_slot0, M, g_idx);
        }
        (void)glimmer_narmer_orbital::launch_prefill_attn_and_gate(
            d_q_rot, d_qkvg + (kQDim + 2 * kKvDim), kQkvGateDim,
            ns.frame, g_idx, d_attn_out, 32, nope_pf_dst_slot0 + 1, M, cfg.attn_scale, s,
            narmer_prov_layer_bias_ptr(il), narmer_prov_frame_tags_ptr(slot_id),
            narmer_prov_bias.enabled ? narmer_prov_bias.n_tags : 0);
        attn_wrote_pre_f16 = false;
      } else if (is_glob && use_qsa4m_8086 && M <= 64 && qsa_ws.d_sel_blks != nullptr) {
        if (photon_refresh3b && (eff_pos0_h + M) < qsa4m_threshold) {
          glimmer_attn::launch_glimmer_attention_gated(
              d_q_rot, d_qkvg + (kQDim + 2 * kKvDim), kQkvGateDim,
              d_attn_out, kv, attn_ws, il, slot_id, eff_d_pos0, eff_pos0_h, M,
              swa_stage, commit_swa_after, cfg.attn_scale, eff_splits, s, pre_f16,
              full_prov_on ? full_prov_layer_bias_ptr(il) : nullptr,
              full_prov_on ? full_prov_slot_tags_ptr(slot_id) : nullptr,
              full_prov_on ? full_prov_bias.n_tags : 0,
              full_prov_on ? full_prov_bias.max_ctx : 0);
          attn_wrote_pre_f16 = (pre_f16 != nullptr);
        } else {
        qsa4m.select_and_expand_layer(
            d_q_rot, glimmer_attn::global_layer_idx(il), slot_id,
            photon_refresh3b ? nullptr : d_pos0,
            eff_pos0_h, M,
            qsa4m_cfg, orbital_ring.d_ring, orbital_ring.n_slots, qsa_ws, s);
        if (is_nvfp4_kv) {
          dispatch_qsa4m_sparse_attn_layer(
              il, slot_id, photon_refresh3b ? nullptr : d_pos0, eff_pos0_h, M,
              nullptr, eff_splits, pre_f16, attn_wrote_pre_f16, s,
              full_prov_on ? full_prov_layer_bias_ptr(il) : nullptr,
              full_prov_on ? full_prov_slot_tags_ptr(slot_id) : nullptr,
              full_prov_on ? full_prov_bias.n_tags : 0,
              full_prov_on ? full_prov_bias.max_ctx : 0);
        } else {
          glimmer_attn::launch_glimmer_attention_gated(
              d_q_rot, d_qkvg + (kQDim + 2 * kKvDim), kQkvGateDim,
              d_attn_out, kv, attn_ws, il, slot_id, photon_refresh3b ? nullptr : d_pos0, eff_pos0_h, M,
              swa_stage, commit_swa_after, cfg.attn_scale, eff_splits, s, pre_f16,
              full_prov_on ? full_prov_layer_bias_ptr(il) : nullptr,
              full_prov_on ? full_prov_slot_tags_ptr(slot_id) : nullptr,
              full_prov_on ? full_prov_bias.n_tags : 0,
              full_prov_on ? full_prov_bias.max_ctx : 0);
          attn_wrote_pre_f16 = (pre_f16 != nullptr);
        }
        }
      } else if (is_glob && use_qsa_8086 && M <= 64) {
        glimmer_qsa::launch_glimmer_global_attn_qsa_gated(
            d_q_rot, d_qkvg + (kQDim + 2 * kKvDim), kQkvGateDim,
            d_attn_out, kv, qsa_cache, qsa_ws, il, slot_id, d_pos0, pos0_host, M,
            qsa_pol, nullptr, cfg.attn_scale, eff_splits, s,
            full_prov_on ? full_prov_layer_bias_ptr(il) : nullptr,
            full_prov_on ? full_prov_slot_tags_ptr(slot_id) : nullptr,
            full_prov_on ? full_prov_bias.n_tags : 0,
            full_prov_on ? full_prov_bias.max_ctx : 0);
      } else if (is_glob && use_selkv_8086) {
        selkv_rt.launch_global_attn_certified(
            d_q_rot, d_qkvg + (kQDim + 2 * kKvDim), kQkvGateDim,
            d_attn_out, pre_f16, kv, il, slot_id, d_pos0, pos0_host, M,
            cfg.attn_scale, s);
        attn_wrote_pre_f16 = (pre_f16 != nullptr);
      } else if (is_glob && is_nvfp4_kv && use_qsa4m_8086 && M > 64 && use_tc_flash_prefill &&
                 eff_pos0_h >= qsa4m_threshold && qsa4m.ready && qsa_ws.d_sel_blks != nullptr &&
                 (want_hyperprefill_qsa4m ||
                  ([]() { const char* e = std::getenv("STRATA_QSA4M_SPARSE_PREFILL"); return e == nullptr || std::atoi(e) != 0; }()))) {
        if (want_hyperprefill_qsa4m && hyperprefill_qsa_ws.ready && !full_prov_on &&
            (eff_pos0_h & ~63) > glimmer_hyperprefill::kQsaLocalWindow &&
            ((eff_pos0_h >> 6) <= static_cast<int64_t>(hyperprefill_qsa_ws.max_blk64))) {
          // Hyper-Prefill Path 2 (:8086 ONLY, GLIMMER_HYPERPREFILL_QSA4M=1):
          // Certified Cauchy-Schwarz 64-token centroid-radius selector (exact sinks [0..256)
          // + local 4096 + provable tail-mass <= 0.01; auto dense fallback if uncertifiable!).
          // NEW-P0-1: >256K contexts (`eff_pos0_h >> 6 > max_blk64`) route cleanly to the 4M-capable
          // `qsa4m` `else` branch below.
          // NEW-P1-1: Catch-up seal `[sealed_toks & ~63 .. hist_end_tok64)` before `select_layer`
          // so Turn 2+ prefill and prefix/brain-restored turns NEVER read zeroed/stale boxes!
          const int32_t hist_end_tok64 = eff_pos0_h & ~63;
          const int32_t g_idx_hp       = glimmer_attn::global_layer_idx(il);
          hyperprefill_qsa_ws.catchup_seal_layer_nvfp4(
              kv.global_nvfp4_ptr(slot_id, il), slot_id, g_idx_hp, hist_end_tok64, s);
          const int32_t sel_m64        = std::min<int32_t>(M, 64);
          const __nv_bfloat16* q_sel64 = d_q_rot + static_cast<size_t>(M - sel_m64) * kQDim;
          strata::coherence::PrTopKConfig hp_pr_cfg{};
          if (qsa4m_cfg.is_superluminal_armed() && qsa4m_cfg.enable_pr_topk != 0) {
            hp_pr_cfg.enabled = true;
            hp_pr_cfg.tau     = qsa4m_cfg.pr_tau;
            hp_pr_cfg.gamma   = qsa4m_cfg.pr_gamma;
            hp_pr_cfg.k_min   = qsa4m_cfg.pr_k_min;
          }
          hyperprefill_qsa_ws.select_layer(
              q_sel64, sel_m64, slot_id, g_idx_hp,
              hist_end_tok64, cfg.attn_scale, glimmer_hyperprefill::kQsaDefaultEpsAttn, s, hp_pr_cfg);
          glimmer_tc_prefill::launch_glimmer_tc_flash_prefill_hyper_qsa4m(
              d_q_rot, d_qkvg + (kQDim + 2 * kKvDim), kQkvGateDim,
              d_attn_out, kv, il, slot_id, eff_d_pos0, eff_pos0_h, M,
              hyperprefill_qsa_ws.d_sel_blk64, hyperprefill_qsa_ws.d_cnt_blk64,
              glimmer_hyperprefill::HyperPrefillQsa4MWorkspace::kSel64Cap,
              cfg.attn_scale, s, attn_pre_f16,
              w8_hw_prof.l2_cache_bytes >= (64ULL << 20));
          attn_wrote_pre_f16 = (attn_pre_f16 != nullptr);
        } else {
          // Block-sparse QSA-4M prefill (:8086 ONLY, opt-out via STRATA_QSA4M_SPARSE_PREFILL=0):
          // score trailing <=64 queries of this chunk against all L3->L2->L1 blocks across [0, pos0 & ~31),
          // attend to selected historical L1 blocks + exact causal intra-chunk [pos0 & ~31, pos0 + t]!
          // Selector seq_len := sel_pos0 + sel_m == (pos0 & ~31) so sink/local_blks/top-K budget is
          // spent ONLY on history the sparse kernel can use (it drops ids >= (pos0 & ~31) >> 5).
          const int32_t hist_end_tok = eff_pos0_h & ~31;
          const int32_t sel_m    = std::min<int32_t>(std::min<int32_t>(M, 64), std::max<int32_t>(1, hist_end_tok));
          const int32_t sel_pos0 = std::max<int32_t>(0, hist_end_tok - sel_m);
          const __nv_bfloat16* q_sel = d_q_rot + static_cast<size_t>(M - sel_m) * kQDim;
          qsa4m.select_and_expand_layer(
              q_sel, glimmer_attn::global_layer_idx(il), slot_id, nullptr, sel_pos0, sel_m,
              qsa4m_cfg, orbital_ring.d_ring, orbital_ring.n_slots, qsa_ws, s);
          glimmer_tc_prefill::launch_glimmer_tc_flash_prefill_nvfp4_sparse(
              d_q_rot, d_qkvg + (kQDim + 2 * kKvDim), kQkvGateDim,
              d_attn_out, kv, il, slot_id, eff_d_pos0, eff_pos0_h, M,
              qsa4m.d_sel_blks_32, qsa4m.d_sel_count_32,
              glimmer_engine::GlimmerQsa4MRuntime::kSel32Cap,
              cfg.attn_scale, s, attn_pre_f16,
              w8_hw_prof.l2_cache_bytes >= (64ULL << 20),
              full_prov_on ? full_prov_layer_bias_ptr(il) : nullptr,
              full_prov_on ? full_prov_slot_tags_ptr(slot_id) : nullptr,
              full_prov_on ? full_prov_bias.n_tags : 0,
              full_prov_on ? full_prov_bias.max_ctx : 0);
          attn_wrote_pre_f16 = (attn_pre_f16 != nullptr);
        }
      } else if (M >= 32 && use_tc_flash_prefill && !full_prov_on) {
        // Wave 6-TcFlashPrefill: 87.6 TF Blackwell TC FlashAttention-2 (0B spills, strict 0.000000 KL!)
        // Handles SWA-2048 BF16 (+ staged commit) & Global-NoPE NVFP4_UNIT/BF16 + fused Sigmoid + pre_f16!
        // Stage-3b refresh (non-global): use local SWA-2048 within [sub_beg, sub_beg+M) without reading
        // stale/coarse SWA ring slots outside the refreshed span by launching with pos0=0 on swa_stage!
        const int32_t tc_pos0_h = (!is_glob && photon_refresh3b) ? 0 : eff_pos0_h;
        const int32_t* tc_d_pos0 = (!is_glob && photon_refresh3b) ? nullptr : eff_d_pos0;
        glimmer_tc_prefill::launch_glimmer_tc_flash_prefill(
            d_q_rot, d_qkvg + (kQDim + 2 * kKvDim), kQkvGateDim,
            d_attn_out, kv, il, slot_id, tc_d_pos0, tc_pos0_h, M,
            swa_stage, commit_swa_after, cfg.attn_scale, s, attn_pre_f16,
            w8_hw_prof.l2_cache_bytes >= (64ULL << 20),
            runtime_cfg.hyperprefill_multiq32 != 0);
        attn_wrote_pre_f16 = (attn_pre_f16 != nullptr);
      } else {
        const int32_t ga_pos0_h = (!is_glob && photon_refresh3b) ? 0 : eff_pos0_h;
        const int32_t* ga_d_pos0 = (!is_glob && photon_refresh3b) ? nullptr : eff_d_pos0;
        glimmer_attn::launch_glimmer_attention_gated(
            d_q_rot, d_qkvg + (kQDim + 2 * kKvDim), kQkvGateDim,
            d_attn_out, kv, attn_ws, il, slot_id, ga_d_pos0, ga_pos0_h, M,
            swa_stage, commit_swa_after, cfg.attn_scale, eff_splits, s, attn_pre_f16,
            full_prov_on ? full_prov_layer_bias_ptr(il) : nullptr,
            full_prov_on ? full_prov_slot_tags_ptr(slot_id) : nullptr,
            full_prov_on ? full_prov_bias.n_tags : 0,
            full_prov_on ? full_prov_bias.max_ctx : 0);
        attn_wrote_pre_f16 = (attn_pre_f16 != nullptr);
      }
      // PHOTON Phase 2: after Stage 2 coarse attention reads [0, win_base_pos) + temp coarse
      // [win_base_pos, win_base_pos + M_c), reconstruct FULL-RATE [win_base_pos, +win_tokens)
      // K/V via Skip-KV in 1024-tok tiles, overwrite kv.global cleanly, and refresh QSA-4M!
      if (is_glob && photon_skip_kv && photon_kv_extracted &&
          photon_kc_ptr != nullptr && photon_vc_ptr != nullptr) {
        const int32_t g_idx_sk = glimmer_attn::global_layer_idx(il);
        uint8_t* g_layer_dst = is_nvfp4_kv
            ? reinterpret_cast<uint8_t*>(kv.global_nvfp4_ptr(slot_id, il))
            : reinterpret_cast<uint8_t*>(kv.global_bf16_ptr(slot_id, il));
        for (int32_t tile_off = 0; tile_off < photon_ctx->win_tokens;
             tile_off += glimmer_photon::kPhotonSkipTileToks) {
          const int32_t T_tile = std::min<int32_t>(
              glimmer_photon::kPhotonSkipTileToks, photon_ctx->win_tokens - tile_off);
          if (w12_photon.launch_skip_kv_tile(
                  g_idx_sk, photon_kc_ptr, photon_vc_ptr,
                  w12_photon.d_k_full, w12_photon.d_v_full,
                  tile_off, T_tile, M, cfg.rms_norm_eps, s)) {
            glimmer_photon::GlimmerPhotonRuntime::launch_write_global_kv(
                is_nvfp4_kv, w12_photon.d_k_full, w12_photon.d_v_full,
                g_layer_dst, photon_ctx->win_base_pos + tile_off, T_tile,
                cfg.rms_norm_eps, s);
          }
        }
        if (kv_mode == GLIMMER_KV_ORBITAL_QSA && qsa4m.ready && !deterministic) {
          qsa4m.update_layers(kv, g_idx_sk, 1, slot_id, nullptr,
                              photon_ctx->win_base_pos, photon_ctx->win_tokens, 0, s);
          if (want_hyperprefill_qsa4m && hyperprefill_qsa_ws.ready) {
            hyperprefill_qsa_ws.seal_layer_nvfp4(
                kv.global_nvfp4_ptr(slot_id, il), slot_id, g_idx_sk,
                photon_ctx->win_base_pos, photon_ctx->win_tokens,
                photon_ctx->win_base_pos + photon_ctx->win_tokens, s);
          }
        }
      }
      }
#else
      glimmer_attn::launch_fused_qknorm_rope_kvstore_packed(
          d_qkvg, d_q_rot, kv, il, slot_id, d_pos0, pos0_host, M, swa_stage, s);
      if (M >= 32 && use_tc_flash_prefill) {
        glimmer_tc_prefill::launch_glimmer_tc_flash_prefill(
            d_q_rot, d_qkvg + (kQDim + 2 * kKvDim), kQkvGateDim,
            d_attn_out, kv, il, slot_id, d_pos0, pos0_host, M,
            swa_stage, commit_swa_after, cfg.attn_scale, s, attn_pre_f16,
            w8_hw_prof.l2_cache_bytes >= (64ULL << 20),
            runtime_cfg.hyperprefill_multiq32 != 0);
        attn_wrote_pre_f16 = (attn_pre_f16 != nullptr);
      } else {
        glimmer_attn::launch_glimmer_attention_gated(
            d_q_rot, d_qkvg + (kQDim + 2 * kKvDim), kQkvGateDim,
            d_attn_out, kv, attn_ws, il, slot_id, d_pos0, pos0_host, M,
            swa_stage, commit_swa_after, cfg.attn_scale, eff_splits, s, attn_pre_f16);
        attn_wrote_pre_f16 = (attn_pre_f16 != nullptr);
      }
#endif  // STRATA_ENABLE_SUPERLUMINAL_ENABLED
    }


    // 3e. Attention O-proj [M, 6656] (PDL Stage-3 / Stream-K / Prefill-F16 / TMA)
    bool oproj_done_w8 = false;
    if (w8_pdl_flag_on && d_wave8_oproj_sumsq != nullptr && M == 1) {
      const cudaError_t op_err = (!attn_wrote_pre_f16 || attn_pre_f16 == nullptr)
          ? glimmer_pdl_attn::launch_stage3_oproj_bf16_res_sumsq<glimmer_pdl_attn::Stage3Mode::POSTNORM_SUB_SUMSQ, true>(
                L.W_o, d_attn_out, nullptr, d_sub_out, w8_drop_sumsq_m1 ? nullptr : d_wave8_oproj_sumsq, M, s, 1.0f)
          : glimmer_pdl_attn::launch_stage3_oproj_res_sumsq<glimmer_pdl_attn::Stage3Mode::POSTNORM_SUB_SUMSQ, true>(
                L.W_o, attn_pre_f16, nullptr, d_sub_out, w8_drop_sumsq_m1 ? nullptr : d_wave8_oproj_sumsq, M, s, 1.0f,
                wave8_pdl_ws.d_oproj_half, wave8_pdl_ws.d_oproj_arr);
      if (op_err == cudaSuccess) {
        w8_layer_pdl_cnt += 1;
        oproj_done_w8 = true;
      } else {
        (void)cudaGetLastError();
      }
    } else if (use_w8_streamk && M <= 64) {
      const auto o_plan = glimmer_streamk::SplitKPlan::canonical_for_shape(L.W_o.N, L.W_o.K, 1, /*row_parallel=*/true);
      if (glimmer_streamk::gemm_streamk_w4a16<true>(
              L.W_o, d_attn_out, M, o_plan, &wave8_streamk_ws, w8_l2_pol, d_sub_out, nullptr, s, 1.0f) == cudaSuccess) {
        w8_layer_sk_cnt += 1;
        oproj_done_w8 = true;
      } else {
        (void)cudaGetLastError();
      }
    }
    if (!oproj_done_w8) {
      if (use_pf_f16 && attn_wrote_pre_f16) {
        glimmer_prefill_fast::gemm_w4a16_prefill_f16(
            L.W_o, attn_pre_f16, M, d_sub_out, nullptr, s, 1.0f);
      } else if (pf_fast_on && w8_hw_prof.has_pdl_tma && M > 64 && d_prefill_f16 != nullptr) {
        glimmer_prefill_fast::gemm_w4a16_prefill_bf16_via_f16(
            L.W_o, d_attn_out, d_prefill_f16, static_cast<int64_t>(prefill_chunk_cap) * kHidden,
            M, d_sub_out, nullptr, s, 1.0f);
      } else {
        glimmer_tma::gemm_nvfp4_w4a16_best(
            L.W_o, (M == 1 && attn_wrote_pre_f16) ? nullptr : d_attn_out,
            M, &tma_f16_ws, d_sub_out, nullptr, s, 1.0f,
            attn_wrote_pre_f16 ? attn_pre_f16 : nullptr);
      }
    }
    }  // if (!pdl_handled_oproj)

    // Strictly :8086-ONLY TurboQuant Cauchy-Schwarz cert on Global NoPE layers (0 ns on :8085!)
    // P0-4: Pass fresh PDL rotated Q (wave8_pdl_ws.d_q_rot) when PDL ran (e.g. 170-SM RTX 5090)!
    if (!w8_is_capturing && is_glob && superluminal && !use_kivi2_8086 &&
        (wave8_flags & GLIMMER_W8_FLAG_SUPER_TURBOQUANT_KV) != 0ULL) {
      wave8_maybe_cert_turboquant_layer(
          il, slot_id, pos0_host > 0 ? pos0_host : slot_seq_len[slot_id],
          pdl_handled_oproj ? wave8_pdl_ws.d_q_rot : d_q_rot, s);
    }

    // 3f & 3g. Post-attn norm + residual + pre-FFN norm + MLP (NVFP4 W4A4/W4A16 or :8086 MIX1!)
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
    const bool layer_mix1 = use_mix1_8086 && mix1_pack.has_layer(il);

    if (layer_mix1) {
      glimmer_attn::launch_fused_postnorm_res_prenorm(
          d_sub_out, d_h, L.d_post_attn_ln_w, L.d_pre_ffn_ln_w,
          d_h, d_x_norm, M, kHidden, cfg.post_norm_eps, cfg.rms_norm_eps, true, s);
      const bool need_act = false;
      glimmer_mix1::mlp_layer_mix1(
          mix1_pack.layers[il], d_x_norm, M, mix1_pack.ws, d_mlp_act_bf16,
          nullptr, d_sub_out, nullptr, need_act, s);
    } else
#endif
    if (use_w4a4) {
      const float gu_s2 = (!dyn_a4 && L.gateup_input_scale > 0.0f) ? L.gateup_input_scale : 0.0f;
      // Opt-in NEUTR_SM120_CUBLASLT_MLP=1 (default off): cublasLt materializes GateUp to BF16
      // before SwiGLU+NVFP4 requant (vs register-fused FP32 SwiGLU in TMA W4A4), uses cuBLASLt
      // split-K reduction order, caps M buckets at 4096, and duplicates 52L MLP weights in VRAM.
      const bool sm120_lt_mlp_ok =
          use_sm120_cublaslt_mlp && w8_hw_prof.has_sm12x_cublaslt_nvfp4 &&
          sm120_ctx.initialized() && (M >= 128) &&
          (M <= sm120_ctx.max_M()) && (M <= prefill_chunk_cap) &&
          (d_mlp_gateup_bf16 != nullptr);
      bool sm120_lt_mlp_done = false;
      if (sm120_lt_mlp_ok) {
        bool sm120_act_h_prequant = false;
        if (gu_s2 > 0.0f &&
            sm120_ctx.fused_postnorm_res_prenorm_to_act_h(
                d_sub_out, d_h, L.d_post_attn_ln_w, L.d_pre_ffn_ln_w,
                d_h, d_x_norm, M, prefill_chunk_cap,
                cfg.post_norm_eps, cfg.rms_norm_eps, /*pre_is_centered=*/true,
                gu_s2, s, nullptr) == cudaSuccess) {
          sm120_act_h_prequant = true;
        } else {
          if (gu_s2 > 0.0f) (void)cudaGetLastError();
          glimmer_attn::launch_fused_postnorm_res_prenorm(
              d_sub_out, d_h, L.d_post_attn_ln_w, L.d_pre_ffn_ln_w,
              d_h, d_x_norm, M, kHidden, cfg.post_norm_eps, cfg.rms_norm_eps, true, s);
        }
        if (sm120_ctx.mlp_swiglu_bf16(
                il, d_x_norm, d_mlp_gateup_bf16, d_sub_out,
                M, prefill_chunk_cap, dyn_a4,
                /*d_act_out_bf16=*/nullptr, s, sm120_act_h_prequant) == CUBLAS_STATUS_SUCCESS) {
          sm120_lt_mlp_done = true;
        } else {
          (void)cudaGetLastError();
          glimmer_tc::quantize_bf16_to_nvfp4(d_x_norm, M, kHidden, gu_s2, act_h_nv, s);
        }
      } else {
        glimmer_attn::NVFP4ActView nv_view{act_h_nv.q, act_h_nv.sc, act_h_nv.s2, kHidden};
        glimmer_attn::launch_fused_postnorm_res_prenorm_nvfp4(
            d_sub_out, d_h, L.d_post_attn_ln_w, L.d_pre_ffn_ln_w,
            d_h, nv_view, nullptr, M, kHidden, cfg.post_norm_eps, cfg.rms_norm_eps,
            gu_s2, nullptr, s);
      }
      if (!sm120_lt_mlp_done) {
        const float dn_s2 = (!dyn_a4 && L.down_input_scale > 0.0f) ? L.down_input_scale : 0.0f;
        const bool need_bf16_act = (dn_s2 <= 0.0f);
        glimmer_tma::fused_gate_up_swiglu_best(
            L.W_gateup, act_h_nv, M, dn_s2, act_i_nv,
            need_bf16_act ? d_mlp_act_bf16 : nullptr, s,
            wave8_streamk_ws.d_partials, wave8_streamk_ws.cap_floats,
            (M == 1) ? d_wave8_gu_ks2_arr : nullptr);
        if (dn_s2 <= 0.0f) {
          glimmer_tc::quantize_bf16_to_nvfp4(d_mlp_act_bf16, M, kInter, 0.0f, act_i_nv, s);
        }
        static const bool unblock_gb10_sk_dn = []() {
          const char* ev = std::getenv("STRATA_GB10_UNBLOCK_SK");
          return !(ev && std::strcmp(ev, "0") == 0);
        }();
        static const bool env_sk_w4a4_mb = []() {
          const char* ev = std::getenv("NEUTR_SK_W4A4_MB");
          return (ev != nullptr && std::atoi(ev) != 0);
        }();
        static const int32_t env_sk_w4a4_mb_max_m = []() -> int32_t {
          const char* ev = std::getenv("NEUTR_SK_W4A4_MB_MAX_M");
          if (ev == nullptr || ev[0] == '\0') return 16;
          return std::max<int32_t>(2, std::min<int32_t>(std::atoi(ev), 64));
        }();
        const bool use_w8_sk_down_mb =
            env_sk_w4a4_mb && w8_hw_prof.has_sm12x_fp4_mma &&
            ((wave8_flags & GLIMMER_W8_FLAG_STREAMK_GEMM) != 0ULL) &&
            (wave8_streamk_ws.d_partials != nullptr) && (M >= 2 && M <= env_sk_w4a4_mb_max_m);
        const bool use_w8_sk_down =
            (use_w8_streamk_w4a4 && (parity_strict || w8_high_sm_gpu || ((wave8_flags & GLIMMER_W8_FLAG_PDL_ATTN) == 0ULL) || unblock_gb10_sk_dn)) ||
            use_w8_sk_down_mb;
        bool down_done_sk = false;
        if (use_w8_sk_down) {
          const auto dn_plan = glimmer_streamk::SplitKPlan::canonical_for_shape(
              L.W_down.N, L.W_down.K, 1, /*row_parallel=*/true);
          if (glimmer_streamk::gemm_streamk_w4a4<true>(
                  L.W_down, act_i_nv, M, dn_plan, &wave8_streamk_ws, w8_l2_pol, d_sub_out, nullptr, s, 1.0f) == cudaSuccess) {
            w8_layer_sk_cnt += 1;
            down_done_sk = true;
          } else {
            (void)cudaGetLastError();
          }
        }
        if (!down_done_sk) {
          glimmer_tma::gemm_nvfp4_w4a4_fast(L.W_down, act_i_nv, M, d_sub_out, nullptr, s, 1.0f);
        }
      }
    } else {
      enqueue_mlp_w4a16_w10(
          il, L, M, dyn_a4, superluminal,
          use_w8_streamk, w8_is_capturing, w8_l2_pol, w8_hw_prof,
          w8_layer_sk_cnt, s, pre_f16);
    }


    // 3h. Fused post_feedforward_layernorm + residual add + next pre-attn/final norm
    if (il + 1 < cfg.num_hidden_layers) {
      glimmer_attn::launch_fused_postnorm_res_prenorm(
          d_sub_out, d_h, L.d_post_ffn_ln_w, layers[il + 1].d_input_ln_w,
          d_h, d_x_norm, M, kHidden, cfg.post_norm_eps, cfg.rms_norm_eps,
          /*pre_is_centered=*/true, s, w8_skip_pre_f16_m1 ? nullptr : pre_f16);
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
      if ((photon_stage1 || (photon_ctx != nullptr && photon_ctx->teacher_hook != nullptr)) &&
          (il + 1 == photon_k_early)) {
        if (photon_stage1 && photon_ctx->d_hbar_dst != nullptr) {
          (void)cudaMemcpyAsync(
              photon_ctx->d_hbar_dst, d_h,
              static_cast<size_t>(M) * kHidden * sizeof(__nv_bfloat16),
              cudaMemcpyDeviceToDevice, s);
        }
        if (photon_ctx->teacher_hook != nullptr && photon_ctx->teacher_hook->on_l2_hbar != nullptr) {
          photon_ctx->teacher_hook->on_l2_hbar(photon_ctx->teacher_hook->user_ctx, d_h, M, s);
        }
        if (photon_stage1) return;
      }
#endif
    } else {
      glimmer_attn::launch_fused_postnorm_res_prenorm(
          d_sub_out, d_h, L.d_post_ffn_ln_w, d_final_norm_w,
          d_h, d_x_norm, M, kHidden, cfg.post_norm_eps, cfg.rms_norm_eps,
          /*pre_is_centered=*/false, s, w8_skip_pre_f16_m1 ? nullptr : pre_f16);
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
      if (use_kivi2_8086) {
        kivi2_rt.launch_layer51_velocity(slot_id, d_h, M, s, defer_kivi2_commit);
        if (photon_skip_kv || photon_refresh3b) {
          // PHOTON Stage-2 Skip-KV and Stage-3b exact refresh already wrote/updated KIVI-2 blocks directly.
        } else if (defer_kivi2_commit) {
          // Defer kivi2/keepkv20 commit until exact n_accept (1..M) is decided in GlimmerBaseInjectCallback.
        } else if (w8_is_capturing && M == 1 && d_pos0 != nullptr) {
          kivi2_rt.launch_append_tail_m1_graph(slot_id, d_pos0, s);
        } else {
          const bool kivi2_ok = kivi2_rt.commit_staged_chunk(
              slot_id, M, s, false, use_orbital_kivi2_qsa ? &ok_upd_hook : nullptr);
          // Surface grow_k2/grow_hi OOM (or > max_blk64) to the caller instead of silently
          // advancing slot_seq_len over un-sealed KV.
          if (!kivi2_ok) kivi2_rt.last_commit_ok = false;
        }
      }
#endif
    }
  }

  if (wave8_capturing_m1) {
    graph_m1_streamk_per_launch = w8_layer_sk_cnt;
    graph_m1_pdl_per_launch     = w8_layer_pdl_cnt;
  } else if (wave8_capturing_verify) {
    graph_verify_streamk_per_round = w8_layer_sk_cnt;
    graph_verify_pdl_per_round     = w8_layer_pdl_cnt;
  } else if (!w8_is_capturing) {
    wave8_streamk_gemm_dispatches += w8_layer_sk_cnt;
    wave8_pdl_attn_dispatches     += w8_layer_pdl_cnt;
  }
  // Wave 9: wave8_tree64_omnitrie_steps is accurately incremented per SPEC_GREEDY_TREE64 round in run_spec_devloop_slot0!
}

  // ---------------------------------------------------------------------------
  // Batched 52-Layer Decode Pass (B = 1..32 independent slots, single weight read!)
  // ---------------------------------------------------------------------------
inline void GlimmerHandle::enqueue_base_layers_batched(
    int32_t        B,
    const int32_t* d_toks_in,
    const int32_t* d_slot_ids,
    const int32_t* d_pos_ids,
    cudaStream_t   s) {
  using namespace glimmer_engine;
  const bool use_w4a4       = (precision_mode != glimmer_tc::PrecisionMode::W4A16);
  const bool dyn_a4         = (act_quant_mode == glimmer_tc::ActQuantMode::DYNAMIC_PER_TOKEN);
  const bool  superluminal   = is_superluminal_tier();
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
  const bool  use_mix1_8086  = superluminal && mix1_pack.loaded && (B <= 64);
  const bool  use_kivi2_8086 =
      superluminal && is_kivi2_mode() && kivi2_rt.ready;  // incl. ORBITAL_KIVI2 (Global NoPE VMM is 0 B!)
#else
  (void)superluminal;
#endif
  const auto& w8_hw_b       = glimmer_hw::glimmer_device_profile();
  const int32_t w8_sm_b     = w8_hw_b.sm_arch_tag;
  cudaStreamCaptureStatus w8_cap_b = cudaStreamCaptureStatusNone;
  const bool  w8_cap_b_on   = (cudaStreamIsCapturing(s, &w8_cap_b) == cudaSuccess && w8_cap_b != cudaStreamCaptureStatusNone);
  const bool  use_w8_sk_b   = (w8_sm_b >= 90) &&
                              ((wave8_flags & GLIMMER_W8_FLAG_STREAMK_GEMM) != 0ULL) &&
                              (wave8_streamk_ws.d_partials != nullptr) &&
                              (B == 1);
  const bool  use_w8_sk4_b  = use_w8_sk_b && w8_hw_b.has_sm12x_fp4_mma;
  const bool  use_w8_pdl_ob = (w8_sm_b >= 90) &&
                              ((wave8_flags & GLIMMER_W8_FLAG_PDL_ATTN) != 0ULL) &&
                              (d_wave8_oproj_sumsq != nullptr) && (B == 1);
  const bool  w8_hi_sm_b    = (w8_hw_b.num_sms > 64);
  const bool  w8_drop_ss_b  = w8_hi_sm_b || glimmer_pdl_attn::gb10_oproj_416_enabled(w8_hw_b);
  const glimmer_streamk::GlimmerL2InversionPolicy* w8_l2_b = (!w8_cap_b_on && use_w8_sk_b) ? &wave8_l2_policy : nullptr;
  const int32_t sms         = glimmer_hw::glimmer_device_profile().effective_sms();
  const int32_t ns          = deterministic ? 1 : std::min<int32_t>(glimmer_attn::kMaxSplits, std::max<int32_t>(16, sms / std::max<int32_t>(1, B)));
  __half* const pre_f16     = (B >= 1 && B <= 64 && tma_f16_ws.d_x_f16 != nullptr)
                                  ? tma_f16_ws.d_x_f16
                                  : nullptr;
  const dim3 tap_grid(static_cast<unsigned>((kHidden + 255) / 256), static_cast<unsigned>(B));

  glimmer_tc::embed_gather_nvfp4(
      embed_tokens, d_toks_in, B, nullptr, d_h, cfg.rms_norm_eps, s);
  glimmer_attn::launch_rmsnorm_centered(
      d_h, layers[0].d_input_ln_w, d_x_norm, B, kHidden, cfg.rms_norm_eps, s, pre_f16);

  for (int32_t il = 0; il < cfg.num_hidden_layers; ++il) {
    const auto& L = layers[il];

    if (has_dflash && d_df2_taps != nullptr) {
      int32_t tap_idx = -1;
      if (is_tap_layer(il, tap_idx)) {
        k_glimmer_capture_tap_bf16_to_f32<<<tap_grid, 256, 0, s>>>(
            d_h, d_df2_taps, B, kHidden, tap_idx, cfg.dflash.n_taps);
      }
    }

    const bool use_w8_sk_qkv_b = use_w8_sk_b && (w8_hi_sm_b || !use_w8_pdl_ob);
    bool qkv_b_sk = false;
    if (use_w8_sk_qkv_b && B <= 64) {
      const auto qp = glimmer_streamk::SplitKPlan::canonical_for_shape(L.W_qkvg.N, L.W_qkvg.K, 1, false);
      if (glimmer_streamk::gemm_streamk_w4a16<true>(
              L.W_qkvg, d_x_norm, B, qp, &wave8_streamk_ws, w8_l2_b, d_qkvg, nullptr, s, 1.0f) == cudaSuccess) {
        wave8_streamk_gemm_dispatches += 1;
        qkv_b_sk = true;
      } else {
        (void)cudaGetLastError();
      }
    }
    if (!qkv_b_sk) {
      glimmer_tma::gemm_nvfp4_w4a16_best(
          L.W_qkvg, (B == 1 && pre_f16 != nullptr) ? nullptr : d_x_norm,
          B, &tma_f16_ws, d_qkvg, nullptr, s, 1.0f, pre_f16);
    }
    __half* const attn_pre_f16_b = pre_f16;
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
    if (glimmer_attn::is_global_layer(il) && use_kivi2_8086) {
      (void)kivi2_rt.launch_global_qknorm_and_attn_batch(
          B, il, d_qkvg, d_q_rot, d_attn_out, attn_pre_f16_b,
          attn_ws, cfg.attn_scale, sms, s);
    } else {
      glimmer_attn::launch_fused_qknorm_rope_kvstore_batched(
          d_qkvg, d_q_rot, kv, il, d_slot_ids, d_pos_ids, B, s);
      if (glimmer_attn::is_global_layer(il) && superluminal && !is_tp() &&
          kv_mode == GLIMMER_KV_FULL_VMM && selective_kv_active && selkv_rt.ready && !deterministic) {
        selkv_rt.update_layer_batched(kv, glimmer_attn::global_layer_idx(il), d_slot_ids, d_pos_ids, B, s);
      }
      glimmer_attn::launch_glimmer_attention_decode_batched(
          d_q_rot, d_qkvg + (kQDim + 2 * kKvDim), kQkvGateDim,
          d_attn_out, kv, attn_ws, il, d_slot_ids, d_pos_ids, B, cfg.attn_scale, ns, s, attn_pre_f16_b);
    }

    const bool layer_mix1   = use_mix1_8086 && mix1_pack.has_layer(il);
#else
    glimmer_attn::launch_fused_qknorm_rope_kvstore_batched(
        d_qkvg, d_q_rot, kv, il, d_slot_ids, d_pos_ids, B, s);
    glimmer_attn::launch_glimmer_attention_decode_batched(
        d_q_rot, d_qkvg + (kQDim + 2 * kKvDim), kQkvGateDim,
        d_attn_out, kv, attn_ws, il, d_slot_ids, d_pos_ids, B, cfg.attn_scale, ns, s, attn_pre_f16_b);
#endif
    bool oproj_b_w8 = false;
    if (use_w8_pdl_ob) {
      const cudaError_t op_err = (attn_pre_f16_b == nullptr)
          ? glimmer_pdl_attn::launch_stage3_oproj_bf16_res_sumsq<glimmer_pdl_attn::Stage3Mode::POSTNORM_SUB_SUMSQ, true>(
                L.W_o, d_attn_out, nullptr, d_sub_out, w8_drop_ss_b ? nullptr : d_wave8_oproj_sumsq, B, s, 1.0f)
          : glimmer_pdl_attn::launch_stage3_oproj_res_sumsq<glimmer_pdl_attn::Stage3Mode::POSTNORM_SUB_SUMSQ, true>(
                L.W_o, attn_pre_f16_b, nullptr, d_sub_out, w8_drop_ss_b ? nullptr : d_wave8_oproj_sumsq, B, s, 1.0f);
      if (op_err == cudaSuccess) {
        wave8_pdl_attn_dispatches += 1;
        oproj_b_w8 = true;
      } else {
        (void)cudaGetLastError();
      }
    } else if (use_w8_sk_b && B <= 64) {
      const auto op = glimmer_streamk::SplitKPlan::canonical_for_shape(L.W_o.N, L.W_o.K, 1, /*row_parallel=*/true);
      if (glimmer_streamk::gemm_streamk_w4a16<true>(
              L.W_o, d_attn_out, B, op, &wave8_streamk_ws, w8_l2_b, d_sub_out, nullptr, s, 1.0f) == cudaSuccess) {
        wave8_streamk_gemm_dispatches += 1;
        oproj_b_w8 = true;
      } else {
        (void)cudaGetLastError();
      }
    }
    if (!oproj_b_w8) {
      glimmer_tma::gemm_nvfp4_w4a16_best(
          L.W_o, (B == 1 && attn_pre_f16_b != nullptr) ? nullptr : d_attn_out,
          B, &tma_f16_ws, d_sub_out, nullptr, s, 1.0f, attn_pre_f16_b);
    }

#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
    if (layer_mix1) {
      glimmer_attn::launch_fused_postnorm_res_prenorm(
          d_sub_out, d_h, L.d_post_attn_ln_w, L.d_pre_ffn_ln_w,
          d_h, d_x_norm, B, kHidden, cfg.post_norm_eps, cfg.rms_norm_eps, true, s);
      glimmer_mix1::mlp_layer_mix1(
          mix1_pack.layers[il], d_x_norm, B, mix1_pack.ws, d_mlp_act_bf16,
          nullptr, d_sub_out, nullptr, false, s);
    } else
#endif
    if (use_w4a4) {
      const float gu_s2 = (!dyn_a4 && L.gateup_input_scale > 0.0f) ? L.gateup_input_scale : 0.0f;
      glimmer_attn::NVFP4ActView nv_view{act_h_nv.q, act_h_nv.sc, act_h_nv.s2, kHidden};
      glimmer_attn::launch_fused_postnorm_res_prenorm_nvfp4(
          d_sub_out, d_h, L.d_post_attn_ln_w, L.d_pre_ffn_ln_w,
          d_h, nv_view, nullptr, B, kHidden, cfg.post_norm_eps, cfg.rms_norm_eps,
          gu_s2, nullptr, s);
      const float dn_s2 = (!dyn_a4 && L.down_input_scale > 0.0f) ? L.down_input_scale : 0.0f;
      const bool need_bf16_act = (dn_s2 <= 0.0f);
      glimmer_tma::fused_gate_up_swiglu_best(
          L.W_gateup, act_h_nv, B, dn_s2, act_i_nv,
          need_bf16_act ? d_mlp_act_bf16 : nullptr, s,
          wave8_streamk_ws.d_partials, wave8_streamk_ws.cap_floats);
      if (dn_s2 <= 0.0f) {
        glimmer_tc::quantize_bf16_to_nvfp4(d_mlp_act_bf16, B, kInter, 0.0f, act_i_nv, s);
      }
      static const bool env_sk_w4a4_mb_b = []() {
        const char* ev = std::getenv("NEUTR_SK_W4A4_MB");
        return (ev != nullptr && std::atoi(ev) != 0);
      }();
      static const int32_t env_sk_w4a4_mb_max_m_b = []() -> int32_t {
        const char* ev = std::getenv("NEUTR_SK_W4A4_MB_MAX_M");
        if (ev == nullptr || ev[0] == '\0') return 16;
        return std::max<int32_t>(2, std::min<int32_t>(std::atoi(ev), 64));
      }();
      const bool use_w8_sk4_b_mb =
          env_sk_w4a4_mb_b && w8_hw_b.has_sm12x_fp4_mma &&
          ((wave8_flags & GLIMMER_W8_FLAG_STREAMK_GEMM) != 0ULL) &&
          (wave8_streamk_ws.d_partials != nullptr) && (B >= 2 && B <= env_sk_w4a4_mb_max_m_b);
      bool down_b_sk = false;
      if ((use_w8_sk4_b && (w8_hi_sm_b || !use_w8_pdl_ob)) || use_w8_sk4_b_mb) {
        const auto dp = glimmer_streamk::SplitKPlan::canonical_for_shape(L.W_down.N, L.W_down.K, 1, /*row_parallel=*/true);
        if (glimmer_streamk::gemm_streamk_w4a4<true>(
                L.W_down, act_i_nv, B, dp, &wave8_streamk_ws, w8_l2_b, d_sub_out, nullptr, s, 1.0f) == cudaSuccess) {
          wave8_streamk_gemm_dispatches += 1;
          down_b_sk = true;
        } else {
          (void)cudaGetLastError();
        }
      }
      if (!down_b_sk) {
        glimmer_tma::gemm_nvfp4_w4a4_fast(L.W_down, act_i_nv, B, d_sub_out, nullptr, s, 1.0f);
      }
    } else {
      enqueue_mlp_w4a16_w10(
          il, L, B, dyn_a4, superluminal,
          use_w8_sk_b, w8_cap_b_on, w8_l2_b, w8_hw_b,
          wave8_streamk_gemm_dispatches, s, pre_f16);
    }


    if (il + 1 < cfg.num_hidden_layers) {
      glimmer_attn::launch_fused_postnorm_res_prenorm(
          d_sub_out, d_h, L.d_post_ffn_ln_w, layers[il + 1].d_input_ln_w,
          d_h, d_x_norm, B, kHidden, cfg.post_norm_eps, cfg.rms_norm_eps, true, s, pre_f16);
    } else {
      glimmer_attn::launch_fused_postnorm_res_prenorm(
          d_sub_out, d_h, L.d_post_ffn_ln_w, d_final_norm_w,
          d_h, d_x_norm, B, kHidden, cfg.post_norm_eps, cfg.rms_norm_eps, false, s, pre_f16);
    }
  }
}

  // ---------------------------------------------------------------------------
  // Wave 4 Single-Pass Fused Ragged Batched Speculative Verify (B=2..32, M_tot <= 512!)
  // Reads the 12.82 GiB 52L trunk ONCE across ALL B slots (15.1 -> 450-750+ tok/s!)
  // Uses direct zero-copy `swa_stage_override` into `d_spec_swa_stage[39, 512]`!
  // ---------------------------------------------------------------------------
inline void GlimmerHandle::enqueue_base_layers_mixed_batch(
    int32_t        M_tot,
    const int32_t* d_toks_packed,
    cudaStream_t   s) {
  using namespace glimmer_engine;
  const bool use_w4a4       = (precision_mode != glimmer_tc::PrecisionMode::W4A16);
  const bool dyn_a4         = (act_quant_mode == glimmer_tc::ActQuantMode::DYNAMIC_PER_TOKEN);
  const bool  superluminal  = is_superluminal_tier();
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
  const bool  use_mix1_8086 = superluminal && mix1_pack.loaded && (M_tot <= 64);
#else
  (void)superluminal;
#endif
  const auto& w8_hw_m       = glimmer_hw::glimmer_device_profile();
  const int32_t w8_sm_m     = w8_hw_m.sm_arch_tag;
  cudaStreamCaptureStatus w8_cap_m = cudaStreamCaptureStatusNone;
  const bool  w8_cap_m_on   = (cudaStreamIsCapturing(s, &w8_cap_m) == cudaSuccess && w8_cap_m != cudaStreamCaptureStatusNone);
  const bool  use_w8_sk_m   = (w8_sm_m >= 90) &&
                              ((wave8_flags & GLIMMER_W8_FLAG_STREAMK_GEMM) != 0ULL) &&
                              (wave8_streamk_ws.d_partials != nullptr) &&
                              (M_tot == 1);
  const bool  use_w8_sk4_m  = use_w8_sk_m && w8_hw_m.has_sm12x_fp4_mma;
  const bool  use_w8_pdl_om = (w8_sm_m >= 90) &&
                              ((wave8_flags & GLIMMER_W8_FLAG_PDL_ATTN) != 0ULL) &&
                              (d_wave8_oproj_sumsq != nullptr) && (M_tot == 1);
  const bool  w8_hi_sm_m    = (w8_hw_m.num_sms > 64);
  const bool  w8_drop_ss_m  = w8_hi_sm_m || glimmer_pdl_attn::gb10_oproj_416_enabled(w8_hw_m);
  const glimmer_streamk::GlimmerL2InversionPolicy* w8_l2_m = (!w8_cap_m_on && use_w8_sk_m) ? &wave8_l2_policy : nullptr;
  static const bool mb_pf_fast_on = []() {
    const char* ev = std::getenv("STRATA_PF_FAST");
    return !(ev != nullptr && std::strcmp(ev, "0") == 0);
  }();
  static const bool mb_pf_double_f16 = []() {
    const char* ev = std::getenv("STRATA_PF_DOUBLE_F16");
    return (ev == nullptr || std::atoi(ev) != 0);
  }();
  const bool  use_mb_pf_f16 = mb_pf_fast_on && w8_hw_m.has_pdl_tma &&
                              (M_tot > 64) && (M_tot <= prefill_chunk_cap) && (d_prefill_f16 != nullptr);
  const bool  use_mb_sm8x_pf_f16 = !w8_hw_m.has_pdl_tma &&
                                   (M_tot >= 2) && (M_tot <= prefill_chunk_cap) && (d_prefill_f16 != nullptr);
  __half* const pre_f16     = (M_tot >= 2 && M_tot <= 64 && tma_f16_ws.d_x_f16 != nullptr)
                                  ? tma_f16_ws.d_x_f16
                                  : (((use_mb_pf_f16 && mb_pf_double_f16) || use_mb_sm8x_pf_f16) ? d_prefill_f16 : nullptr);
  const dim3 tap_grid(static_cast<unsigned>((kHidden + 255) / 256), static_cast<unsigned>(M_tot));

  glimmer_tc::embed_gather_nvfp4(
      embed_tokens, d_toks_packed, M_tot, nullptr, d_h, cfg.rms_norm_eps, s);
  glimmer_attn::launch_rmsnorm_centered(
      d_h, layers[0].d_input_ln_w, d_x_norm, M_tot, kHidden, cfg.rms_norm_eps, s, pre_f16);

  for (int32_t il = 0; il < cfg.num_hidden_layers; ++il) {
    const auto& L = layers[il];
    const bool is_glob = glimmer_attn::is_global_layer(il);

    if (has_dflash && d_df2_taps != nullptr) {
      int32_t tap_idx = -1;
      if (is_tap_layer(il, tap_idx)) {
        k_glimmer_capture_tap_bf16_to_f32<<<tap_grid, 256, 0, s>>>(
            d_h, d_df2_taps, M_tot, kHidden, tap_idx, cfg.dflash.n_taps);
      }
    }

    const bool use_w8_sk_qkv_m = use_w8_sk_m && (w8_hi_sm_m || !use_w8_pdl_om);
    bool qkv_m_sk = false;
    if (use_w8_sk_qkv_m) {
      const auto qp = glimmer_streamk::SplitKPlan::canonical_for_shape(L.W_qkvg.N, L.W_qkvg.K, 1, false);
      if (glimmer_streamk::gemm_streamk_w4a16<true>(
              L.W_qkvg, d_x_norm, M_tot, qp, &wave8_streamk_ws, w8_l2_m, d_qkvg, nullptr, s, 1.0f) == cudaSuccess) {
        wave8_streamk_gemm_dispatches += 1;
        qkv_m_sk = true;
      } else {
        (void)cudaGetLastError();
      }
    }
    if (!qkv_m_sk) {
      if (use_mb_pf_f16 && pre_f16 != nullptr) {
        glimmer_prefill_fast::gemm_w4a16_prefill_f16(
            L.W_qkvg, pre_f16, M_tot, d_qkvg, nullptr, s, 1.0f);
      } else if (use_mb_pf_f16) {
        glimmer_prefill_fast::gemm_w4a16_prefill_bf16_via_f16(
            L.W_qkvg, d_x_norm, d_prefill_f16, static_cast<int64_t>(prefill_chunk_cap) * kHidden,
            M_tot, d_qkvg, nullptr, s, 1.0f);
      } else {
        glimmer_tma::gemm_nvfp4_w4a16_best(
            L.W_qkvg, d_x_norm, M_tot, &tma_f16_ws, d_qkvg, nullptr, s, 1.0f, pre_f16);
      }
    }

    glimmer_attn::BF16TokenKV* swa_st =
        is_glob ? nullptr
                : (d_spec_swa_stage + static_cast<size_t>(glimmer_attn::swa_layer_idx(il)) * kMaxBatchSpecTokens);
    __half* const attn_pre_f16_m = (use_mb_pf_f16 && !mb_pf_double_f16) ? nullptr : pre_f16;
    glimmer_mixed::launch_mixed_qknorm_rope_kvstore_packed(
        d_qkvg, d_q_rot, kv, il, batch_desc, swa_st, /*graph_safe=*/true, s, M_tot);
    glimmer_mixed::launch_mixed_attention_gated(
        d_q_rot, d_qkvg + (kQDim + 2 * kKvDim), kQkvGateDim,
        d_attn_out, kv, batch_attn_ws, il, batch_desc, /*commit_swa_after=*/false,
        cfg.attn_scale, /*graph_safe=*/true, s, /*swa_stage_override=*/swa_st, attn_pre_f16_m, M_tot);

#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
    const bool layer_mix1   = use_mix1_8086 && mix1_pack.has_layer(il);
#endif
    bool oproj_m_w8 = false;
    if (use_w8_pdl_om) {
      const cudaError_t op_err = (attn_pre_f16_m == nullptr)
          ? glimmer_pdl_attn::launch_stage3_oproj_bf16_res_sumsq<glimmer_pdl_attn::Stage3Mode::POSTNORM_SUB_SUMSQ, true>(
                L.W_o, d_attn_out, nullptr, d_sub_out, w8_drop_ss_m ? nullptr : d_wave8_oproj_sumsq, M_tot, s, 1.0f)
          : glimmer_pdl_attn::launch_stage3_oproj_res_sumsq<glimmer_pdl_attn::Stage3Mode::POSTNORM_SUB_SUMSQ, true>(
                L.W_o, attn_pre_f16_m, nullptr, d_sub_out, w8_drop_ss_m ? nullptr : d_wave8_oproj_sumsq, M_tot, s, 1.0f);
      if (op_err == cudaSuccess) {
        wave8_pdl_attn_dispatches += 1;
        oproj_m_w8 = true;
      } else {
        (void)cudaGetLastError();
      }
    } else if (use_w8_sk_m) {
      const auto op = glimmer_streamk::SplitKPlan::canonical_for_shape(L.W_o.N, L.W_o.K, 1, /*row_parallel=*/true);
      if (glimmer_streamk::gemm_streamk_w4a16<true>(
              L.W_o, d_attn_out, M_tot, op, &wave8_streamk_ws, w8_l2_m, d_sub_out, nullptr, s, 1.0f) == cudaSuccess) {
        wave8_streamk_gemm_dispatches += 1;
        oproj_m_w8 = true;
      } else {
        (void)cudaGetLastError();
      }
    }
    if (!oproj_m_w8) {
      if (use_mb_pf_f16 && attn_pre_f16_m != nullptr) {
        glimmer_prefill_fast::gemm_w4a16_prefill_f16(
            L.W_o, attn_pre_f16_m, M_tot, d_sub_out, nullptr, s, 1.0f);
      } else if (use_mb_pf_f16) {
        glimmer_prefill_fast::gemm_w4a16_prefill_bf16_via_f16(
            L.W_o, d_attn_out, d_prefill_f16, static_cast<int64_t>(prefill_chunk_cap) * kHidden,
            M_tot, d_sub_out, nullptr, s, 1.0f);
      } else {
        glimmer_tma::gemm_nvfp4_w4a16_best(
            L.W_o, d_attn_out, M_tot, &tma_f16_ws, d_sub_out, nullptr, s, 1.0f, attn_pre_f16_m);
      }
    }

#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
    if (layer_mix1) {
      glimmer_attn::launch_fused_postnorm_res_prenorm(
          d_sub_out, d_h, L.d_post_attn_ln_w, L.d_pre_ffn_ln_w,
          d_h, d_x_norm, M_tot, kHidden, cfg.post_norm_eps, cfg.rms_norm_eps, true, s);
      glimmer_mix1::mlp_layer_mix1(
          mix1_pack.layers[il], d_x_norm, M_tot, mix1_pack.ws, d_mlp_act_bf16,
          nullptr, d_sub_out, nullptr, false, s);
    } else
#endif
    if (use_w4a4) {
      const float gu_s2 = (!dyn_a4 && L.gateup_input_scale > 0.0f) ? L.gateup_input_scale : 0.0f;
      glimmer_attn::NVFP4ActView nv_view{act_h_nv.q, act_h_nv.sc, act_h_nv.s2, kHidden};
      glimmer_attn::launch_fused_postnorm_res_prenorm_nvfp4(
          d_sub_out, d_h, L.d_post_attn_ln_w, L.d_pre_ffn_ln_w,
          d_h, nv_view, nullptr, M_tot, kHidden, cfg.post_norm_eps, cfg.rms_norm_eps,
          gu_s2, nullptr, s);
      const float dn_s2 = (!dyn_a4 && L.down_input_scale > 0.0f) ? L.down_input_scale : 0.0f;
      const bool need_bf16_act = (dn_s2 <= 0.0f);
      // Strike #4: Execute GateUp+SwiGLU and Down in a single pass across all M_tot <= 512
      // tokens instead of slicing mo += 64 (which re-read 52L MLP weights 2x-8x on M_tot > 64).
      // M_tot <= 64 keeps the TMA fast paths; M_tot > 64 dispatches kGroupM=8 L2-swizzled
      // 128x128 FP4 TC kernels (act_h_nv/act_i_nv/d_mlp_act_bf16/d_sub_out hold 1024 rows).
      glimmer_tma::fused_gate_up_swiglu_best(
          L.W_gateup, act_h_nv, M_tot, dn_s2, act_i_nv,
          need_bf16_act ? d_mlp_act_bf16 : nullptr, s,
          wave8_streamk_ws.d_partials, wave8_streamk_ws.cap_floats);
      if (dn_s2 <= 0.0f) {
        glimmer_tc::quantize_bf16_to_nvfp4(d_mlp_act_bf16, M_tot, kInter, 0.0f, act_i_nv, s);
      }
      static const bool env_sk_w4a4_mb_m = []() {
        const char* ev = std::getenv("NEUTR_SK_W4A4_MB");
        return (ev != nullptr && std::atoi(ev) != 0);
      }();
      static const int32_t env_sk_w4a4_mb_max_m_m = []() -> int32_t {
        const char* ev = std::getenv("NEUTR_SK_W4A4_MB_MAX_M");
        if (ev == nullptr || ev[0] == '\0') return 16;
        return std::max<int32_t>(2, std::min<int32_t>(std::atoi(ev), 64));
      }();
      const bool use_w8_sk4_m_mb =
          env_sk_w4a4_mb_m && w8_hw_m.has_sm12x_fp4_mma &&
          ((wave8_flags & GLIMMER_W8_FLAG_STREAMK_GEMM) != 0ULL) &&
          (wave8_streamk_ws.d_partials != nullptr) && (M_tot >= 2 && M_tot <= env_sk_w4a4_mb_max_m_m);
      bool down_m_sk = false;
      if ((use_w8_sk4_m && (w8_hi_sm_m || !use_w8_pdl_om)) || use_w8_sk4_m_mb) {
        const auto dp = glimmer_streamk::SplitKPlan::canonical_for_shape(L.W_down.N, L.W_down.K, 1, /*row_parallel=*/true);
        if (glimmer_streamk::gemm_streamk_w4a4<true>(
                L.W_down, act_i_nv, M_tot, dp, &wave8_streamk_ws, w8_l2_m, d_sub_out, nullptr, s, 1.0f) == cudaSuccess) {
          wave8_streamk_gemm_dispatches += 1;
          down_m_sk = true;
        } else {
          (void)cudaGetLastError();
        }
      }
      if (!down_m_sk) {
        glimmer_tma::gemm_nvfp4_w4a4_fast(L.W_down, act_i_nv, M_tot, d_sub_out, nullptr, s, 1.0f);
      }
    } else {
      enqueue_mlp_w4a16_w10(
          il, L, M_tot, dyn_a4, superluminal,
          use_w8_sk_m, w8_cap_m_on, w8_l2_m, w8_hw_m,
          wave8_streamk_gemm_dispatches, s, pre_f16);
    }


    if (il + 1 < cfg.num_hidden_layers) {
      glimmer_attn::launch_fused_postnorm_res_prenorm(
          d_sub_out, d_h, L.d_post_ffn_ln_w, layers[il + 1].d_input_ln_w,
          d_h, d_x_norm, M_tot, kHidden, cfg.post_norm_eps, cfg.rms_norm_eps, true, s, pre_f16);
    } else {
      glimmer_attn::launch_fused_postnorm_res_prenorm(
          d_sub_out, d_h, L.d_post_ffn_ln_w, d_final_norm_w,
          d_h, d_x_norm, M_tot, kHidden, cfg.post_norm_eps, cfg.rms_norm_eps, false, s, pre_f16);
    }
  }
}

  // ---------------------------------------------------------------------------
  // LM-Head:
  //   - `:8085` Lossless (`hyperdrive_mode <= SAFE`): ALWAYS direct TMA48 full-202K (0.000000 KL!)
  //   - `:8086` Superluminal (`>= TURBO`): ASCII-First DynCtx Shortlist + Cond-IF Full-202K Fallback!
  //   + Certified NeuTR Softcap + Optional Logit Bitmask + Argmax
  // ---------------------------------------------------------------------------
inline void GlimmerHandle::enqueue_lm_head(
    const __nv_bfloat16* d_final_h,
    int32_t              M_lm,
    int32_t              slot_for_mask,
    bool                 materialize_logits,
    bool                 need_argmax,
    cudaStream_t         s,
    float*               out_logits_override /*= nullptr*/,
    int32_t*             out_argmax_override /*= nullptr*/,
    bool                 allow_hyperdrive_shortlist /*= false*/,
    const __half*        pre_x_f16 /*= nullptr*/,
    const int32_t*       d_draft_toks_opt /*= nullptr*/,
    cudaGraph_t          root_graph_opt /*= nullptr*/,
    const int32_t*       d_tree_parent_opt /*= nullptr*/) {
  using namespace glimmer_engine;
  float*   dst_logits = out_logits_override ? out_logits_override : d_logits;
  int32_t* dst_argmax = out_argmax_override ? out_argmax_override : d_argmax_ids;
  float*   dst_avals  = out_argmax_override ? nullptr : d_argmax_vals;

  const uint32_t* mask_ptr =
      (slot_for_mask >= 0 && slot_for_mask < max_slots) ? d_logit_mask[slot_for_mask] : nullptr;
  const int32_t mask_words =
      (slot_for_mask >= 0 && slot_for_mask < max_slots) ? logit_mask_words[slot_for_mask] : 0;

  const bool slot_has_w8_mod = (slot_for_mask >= 0) &&
      (slot_needs_wave8_penalties(slot_for_mask) ||
       slot_needs_wave8_warp_pda(slot_for_mask) ||
       slot_needs_wave8_logprobs(slot_for_mask));
  const bool w8_pen = (M_lm == 1) && (slot_for_mask >= 0) && slot_needs_wave8_penalties(slot_for_mask);
  const bool w8_pda = (M_lm == 1) && (slot_for_mask >= 0) && slot_needs_wave8_warp_pda(slot_for_mask);
  const bool w8_lp  = (M_lm == 1) && (slot_for_mask >= 0) && slot_needs_wave8_logprobs(slot_for_mask);
  const bool must_mat      = materialize_logits || (mask_ptr != nullptr) || slot_has_w8_mod;
  const bool use_neutr_cap = must_mat && use_neutr_splines && spline_bank.is_initialized();

  // Track W10-L1: Zero-Logit-Spill Fused Argmax LM-Head eligibility (sm_86/89/120a/121a)
  static const bool env_sm120_lm_m1_fused = []() {
    const char* ev = std::getenv("NEUTR_SM120_LM_M1_FUSED");
    return !(ev != nullptr && ev[0] == '0' && ev[1] == '\0');
  }();
  static const bool env_sm121_lm_m1_fused = []() {
    const char* ev = std::getenv("NEUTR_SM121_LM_M1_FUSED");
    return !(ev != nullptr && ev[0] == '0' && ev[1] == '\0');
  }();
  const auto& lm_prof = glimmer_hw::glimmer_device_profile();
  const bool is_sm121_gb10 =
      lm_prof.sm_arch_tag == 121 && lm_prof.num_sms >= 48 && lm_prof.num_sms <= 64;
  const bool parity_strict_lm = deterministic || env_parity_strict_enabled();
  const bool sm120_lm_m1_fused =
      !parity_strict_lm &&
      (M_lm == 1) &&
      lm_prof.has_sm12x_fp4_mma &&
      ((lm_prof.num_sms > 64 && env_sm120_lm_m1_fused) ||
       (is_sm121_gb10 && env_sm121_lm_m1_fused));

  const bool can_use_fused_argmax =
      lm_prof.has_pdl_tma &&
      use_fused_lmhead_argmax &&
      !must_mat &&
      need_argmax &&
      !use_neutr_cap &&
      (((parity_strict_lm || sm120_lm_m1_fused) ? (M_lm >= 1) : (M_lm >= 2)) && M_lm <= kMaxBatchSpecTokens) &&
      (d_final_h != nullptr) &&
      (dst_argmax != nullptr) &&
      (fused_lm_ws.d_partial_top1 != nullptr);

  // 0-KL Kernel C: Zero-Logit-Materialization Online M=1..64 Greedy Verify (< 64 KB partials, 0.000000 KL)
  // Bypass on sm_86 by default so LM-Head routes to upgraded k_sm8x_mb_ldm (FP16-acc + ldmatrix.x4 + stride-4).
  static const bool env_sm86_lmhead_sm8x = []() {
    const char* ev = std::getenv("NEUTR_SM86_LMHEAD_SM8X");
    if (ev != nullptr && ev[0] != '\0') return (std::atoi(ev) != 0);
    return true;
  }();
  const bool bypass_lm0kl_sm86 = (lm_prof.sm_arch_tag == 86) && env_sm86_lmhead_sm8x;
  const bool can_use_lm0kl_online =
      !bypass_lm0kl_sm86 &&
      use_lm0kl_online &&
      lm0kl_online.initialized &&
      !must_mat &&
      need_argmax &&
      !use_neutr_cap &&
      !(sm120_lm_m1_fused && use_fused_lmhead_argmax && (fused_lm_ws.d_partial_top1 != nullptr)) &&
      (M_lm >= 1 && M_lm <= glimmer_lmhead_0kl::kOnlineVerifyMaxM) &&
      (d_final_h != nullptr) &&
      (dst_argmax != nullptr) &&
      (lm_head.K == lm0kl_online.K);

  // 0-KL Kernel B: Sparse Active-Row LM-Head for single-step WarpPDA or logit bitmask (<= 4,096 active -> 98-100% skip!)
  const bool can_use_lm0kl_sparse_mask =
      use_lm0kl_warppda &&
      lm0kl_warppda.initialized &&
      !materialize_logits &&
      need_argmax &&
      !use_neutr_cap &&
      !w8_pen &&
      !w8_lp &&
      (dst_argmax != nullptr) &&
      (d_final_h != nullptr) &&
      (M_lm >= 1 && M_lm <= glimmer_lmhead_0kl::kWarpPdaMaxM) &&
      ((w8_pda && mask_ptr == nullptr) || (mask_ptr != nullptr && !w8_pda && mask_words > 0));

  // STRICT :8085 ISOLATION: DynCtx is ONLY allowed when hyperdrive_mode >= TURBO!
  if (runtime_cfg.hyperlmhead_tierb != 0 && !is_superluminal_tier() && !warned_hyperlm_tierb_8085) {
    warned_hyperlm_tierb_8085 = true;
    std::fprintf(stderr,
                 "[glimmer] Notice: STRATA_HYPERLMHEAD_TIERB=1 is :8086-only and force-disabled on :8085 lossless tier\n");
  }
  const bool use_dynctx_8086 =
      allow_hyperdrive_shortlist &&
      !must_mat &&
      need_argmax &&
      !use_neutr_cap &&
      is_superluminal_tier() &&
      dynctx.active &&
      (slot_for_mask >= 0 && slot_for_mask < max_slots) &&
      (M_lm > 0 && M_lm <= glimmer_dynctx::kMaxM);

  auto call_lm_head_tma = [&](const glimmer_tc::Nvfp4Matrix& mat,
                              const __nv_bfloat16* bf16_in,
                              const __half* f16_in,
                              int32_t m_tot,
                              float* out_l,
                              int32_t* out_am,
                              float* out_av,
                              bool apply_sc,
                              float l_scale,
                              float l_cap,
                              cudaStream_t st) {
    static const bool env_lmhead_chunk16 = []() {
      const char* ev = std::getenv("NEUTR_LMHEAD_TMA_CHUNK16");
      return (ev != nullptr && std::atoi(ev) != 0);
    }();
    if (env_lmhead_chunk16 && m_tot > 16 && m_tot <= 64) {
      // Legacy opt-in 16-row slicing path (re-reads 756 MB LM-Head 2x-4x; off by default).
      for (int32_t m0 = 0; m0 < m_tot; m0 += 16) {
        const int32_t mc = std::min<int32_t>(16, m_tot - m0);
        glimmer_tma::lm_head_nvfp4_best(
            mat,
            bf16_in ? (bf16_in + static_cast<int64_t>(m0) * kHidden) : nullptr,
            mc, &tma_f16_ws,
            out_l ? (out_l + static_cast<int64_t>(m0) * mat.N) : nullptr,
            out_am ? (out_am + m0) : nullptr,
            out_av ? (out_av + m0) : nullptr,
            &lm_ws, apply_sc, l_scale, l_cap, st,
            f16_in ? (f16_in + static_cast<int64_t>(m0) * kHidden) : nullptr);
      }
    } else {
      // Single-pass NT=4 (M=17..32) / NT=8 (M=33..64) avoids 2x-4x 756 MB LM-Head re-reads.
      const __nv_bfloat16* b_in = (m_tot == 1 && f16_in != nullptr) ? nullptr : bf16_in;
      glimmer_tma::lm_head_nvfp4_best(
          mat, b_in, m_tot, &tma_f16_ws, out_l, out_am, out_av,
          &lm_ws, apply_sc, l_scale, l_cap, st, f16_in);
    }
  };

  auto call_lm_head_fused_argmax = [&](cudaStream_t st) {
    // Zero-logit-spill fused argmax LM-Head with clean fallback to call_lm_head_tma.
    // Pass d_final_h alongside pre_x_f16 (only when M_lm <= 64 so we never read past 64-row pre_x_f16).
    const __half* fused_pre_f16 = (M_lm <= 64) ? pre_x_f16 : nullptr;
    const cudaError_t lm_err = glimmer_lmhead_fused::lmhead_argmax_fused_nvfp4(
        lm_head,
        d_final_h,
        M_lm,
        &fused_lm_ws,
        dst_argmax,
        dst_avals,
        /*d_top4_ids=*/nullptr,
        /*d_top4_vals=*/nullptr,
        /*apply_softcap=*/true,
        static_cast<float>(cfg.output_multiplier),
        cfg.final_logit_softcapping,
        st,
        fused_pre_f16,
        /*v_blocks_override=*/0,
        /*force_mma_m1=*/(parity_strict_lm && M_lm == 1));
    if (lm_err != cudaSuccess) {
      (void)cudaGetLastError();
      call_lm_head_tma(
          lm_head, d_final_h, (M_lm <= 64) ? pre_x_f16 : nullptr, M_lm,
          nullptr, dst_argmax, dst_avals,
          /*apply_sc=*/true,
          static_cast<float>(cfg.output_multiplier), cfg.final_logit_softcapping, st);
    }
  };

  if (use_dynctx_8086) {
    glimmer_dynctx::DynCtxGuardOpts opts{};
    opts.fallback_margin_thresh    = 0.50f;
    opts.fallback_min_logit_thresh = -1e25f;
    opts.check_oov_draft           = (d_draft_toks_opt != nullptr);
    // Tier B fix: never let rejected off-path leaves force a 64-row fallback!
    opts.prefix_only               = (M_lm > 1 && d_draft_toks_opt != nullptr);
    opts.apply_softcap             = true;
    opts.inputs_are_softcapped     = false;
    opts.logit_scale               = static_cast<float>(cfg.output_multiplier);
    opts.softcap                   = cfg.final_logit_softcapping;

    // For M >= 2 (e.g. M=16..64 DFlash/Hyper-Flash verify), score the active shortlist via TMA48 Tensor Cores
    // + 0.05 ms top-2 reduction, then merge dynamic context & Cond-IF!
    const int32_t* ext_am = nullptr;
    const float*   ext_m1 = nullptr;
    const float*   ext_m2 = nullptr;
    if (M_lm >= 1 && M_lm <= kMaxSlots && dynctx.V_short <= kVocab) {
      const glimmer_tc::Nvfp4Matrix short_mat = dynctx_short_matrix_view();
      call_lm_head_tma(
          short_mat, d_final_h, pre_x_f16, M_lm,
          d_logits, nullptr, nullptr,
          /*apply_sc=*/false, 1.0f, 0.0f, s);
      k_glimmer_top2_shortlist_f32<<<static_cast<unsigned>(M_lm), 256u, 0, s>>>(
          d_logits, dynctx.d_short_to_full,
          dynctx.d_short_argmax, dynctx.d_short_max1, dynctx.d_short_max2,
          M_lm, dynctx.V_short, static_cast<float>(cfg.output_multiplier));
      ext_am = dynctx.d_short_argmax;
      ext_m1 = dynctx.d_short_max1;
      ext_m2 = dynctx.d_short_max2;
    }

    auto full_fallback = [&](cudaStream_t fb_s) {
      if (can_use_lm0kl_online) {
        const cudaError_t c_err = lm0kl_online.run_greedy_verify(
            glimmer_lmhead_0kl::LmWeightView::from_nvfp4_matrix(lm_head),
            d_final_h, M_lm, dst_argmax, dst_avals, fb_s,
            static_cast<float>(cfg.output_multiplier), cfg.final_logit_softcapping);
        if (c_err == cudaSuccess) return;
        (void)cudaGetLastError();
      }
      if (can_use_fused_argmax) {
        call_lm_head_fused_argmax(fb_s);
      } else {
        call_lm_head_tma(
            lm_head, d_final_h, pre_x_f16, M_lm,
            nullptr, dst_argmax, dst_avals,
            /*apply_sc=*/true,
            static_cast<float>(cfg.output_multiplier), cfg.final_logit_softcapping,
            fb_s);
      }
    };

    // Tier B (:8086 opt-in STRATA_HYPERLMHEAD_TIERB=1): walk Tree-64 from root FIRST on
    // Static + DynCtx, verify margin/OOV ONLY on accepted path (<= n_acc + 1), rescore
    // compacted uncertain rows (`M_fb <= 2`) via 0-KL W4A16 MMA over V_full (~0.25 ms vs 64-row),
    // and run post-rescore ancestral verification to escalate cleanly if an uncertified child unlocks!
    if (runtime_cfg.hyperlmhead_tierb != 0 && hyperlm_ws.initialized &&
        M_lm > 1 && M_lm <= glimmer_hyperlmhead::kMaxM &&
        d_draft_toks_opt != nullptr && ext_am != nullptr && ext_m1 != nullptr && ext_m2 != nullptr) {
      glimmer_dynctx::DynCtxGuardOpts merge_opts = opts;
      merge_opts.fallback_margin_thresh    = 0.0f;    // merge-only: defer guard to ancestral tree walk
      merge_opts.fallback_min_logit_thresh = -1e25f;
      merge_opts.check_oov_draft           = false;
      merge_opts.prefix_only               = false;
      merge_opts.apply_softcap             = false;
      merge_opts.inputs_are_softcapped     = false;
      merge_opts.apply_logit_scale         = true;    // P0-5: scale DynCtx OOV logits by 5.10x output_multiplier without tanh!
      dynctx.dispatch_score_merge_and_guard<glimmer_lm_cert::ActDtype::BF16>(
          slot_for_mask, d_final_h, M_lm, d_draft_toks_opt,
          ext_am, ext_m1, ext_m2,
          dynctx.d_short_argmax, dynctx.d_short_max1, dynctx.d_short_max2,
          /*d_out_accepted=*/nullptr, s, merge_opts, /*h_run_full_lm=*/0);

      static const glimmer_hyperlmhead::TierBTreeGuardConfig kTierBEnvCertCfg =
          glimmer_hyperlmhead::TierBTreeGuardConfig::from_env(/*allow_lossy_8086=*/true);
      glimmer_hyperlmhead::TierBTreeGuardConfig tb_cfg{};
      tb_cfg.margin_thresh       = opts.fallback_margin_thresh;
      tb_cfg.min_p1_active       = 0.0f;
      tb_cfg.softcap             = opts.apply_softcap ? opts.softcap : 0.0f;
      tb_cfg.max_compacted_fb    = glimmer_hyperlmhead::kTierBMaxCompactedFb;
      tb_cfg.max2_is_margin      = true;
      if (is_superluminal_tier()) {
        tb_cfg.argmax_cert_enabled = kTierBEnvCertCfg.argmax_cert_enabled;
        tb_cfg.argmax_pert_radius  = kTierBEnvCertCfg.argmax_pert_radius;
      }

      // Exact full-vocab rescore over ONLY compacted uncertain rows (`M_fb <= 2`, ~0.25 ms)
      auto compacted_fallback = [&](const __nv_bfloat16* x_fb, int32_t m_fb,
                                    int32_t* fb_am, float* fb_av, cudaStream_t fb_s) {
        if (can_use_lm0kl_online) {
          const cudaError_t c_err = lm0kl_online.run_greedy_verify(
              glimmer_lmhead_0kl::LmWeightView::from_nvfp4_matrix(lm_head),
              x_fb, m_fb, fb_am, fb_av, fb_s,
              static_cast<float>(cfg.output_multiplier), cfg.final_logit_softcapping);
          if (c_err == cudaSuccess) return;
          (void)cudaGetLastError();
        }
        call_lm_head_tma(
            lm_head, x_fb, /*f16_in=*/nullptr, m_fb,
            nullptr, fb_am, fb_av,
            /*apply_sc=*/true,
            static_cast<float>(cfg.output_multiplier), cfg.final_logit_softcapping, fb_s);
      };

      (void)hyperlm_ws.dispatch_tierb_ancestral_or_fallback(
          d_final_h, M_lm, d_draft_toks_opt, d_tree_parent_opt,
          dynctx.d_full_to_short, dynctx.V_full,
          dynctx.d_short_argmax, dynctx.d_short_max1, dynctx.d_short_max2,
          /*d_short_lse_opt=*/nullptr,
          dst_argmax, dst_avals, tb_cfg, s, root_graph_opt, dynctx_cap_stream,
          compacted_fallback, full_fallback);
      return;
    }

    (void)dynctx.dispatch_dynctx_cond_if<glimmer_lm_cert::ActDtype::BF16>(
        slot_for_mask, d_final_h, M_lm, d_draft_toks_opt,
        ext_am, ext_m1, ext_m2,
        dst_argmax, dst_avals, /*d_out_margin=*/nullptr, /*d_out_accepted=*/nullptr,
        s, root_graph_opt, dynctx_cap_stream, full_fallback, opts);
    return;
  }

  if (use_neutr_cap) {
    call_lm_head_tma(
        lm_head, d_final_h, pre_x_f16, M_lm, dst_logits, nullptr, nullptr,
        /*apply_sc=*/false, 1.0f, 0.0f, s);
    (void)glimmer_neutr::launch_neutr_logit_softcap_f32(
        spline_bank, dst_logits, dst_logits, M_lm * cfg.vocab_size, s, true);
    if (mask_ptr != nullptr) {
      dim3 g_mask(static_cast<unsigned>((cfg.vocab_size + 255) / 256), static_cast<unsigned>(M_lm));
      k_glimmer_apply_logit_mask_f32<<<g_mask, 256, 0, s>>>(
          dst_logits, mask_ptr, mask_words, M_lm, cfg.vocab_size);
    }
    if (w8_pen) {
      (void)glimmer_penalties::launch_apply_penalties_sparse(
          dst_logits, &h_pen_cfgs[slot_for_mask], d_pen_cfgs + slot_for_mask,
          d_pen_hist_tokens, d_pen_hist_counts, d_pen_bias_tokens, d_pen_bias_vals,
          nullptr, nullptr, nullptr, 1, 1, cfg.vocab_size, s);
      wave8_gpu_penalty_steps += 1;
    }
    if (w8_pda) {
      enqueue_wave8_apply_warp_pda_mask(slot_for_mask, dst_logits, s);
    }
    if (need_argmax) {
      k_glimmer_argmax_f32<<<M_lm, 256, 0, s>>>(
          dst_logits, dst_argmax, dst_avals, M_lm, cfg.vocab_size);
    }
  } else if (can_use_lm0kl_sparse_mask) {
    if (w8_pda) {
      auto& pda = wave8_pda[slot_for_mask];
      glimmer_warp_pda::k_warppda_prune_classes<<<1u, 32u, 0, s>>>(
          pda.d_table, pda.d_cursor, 1, pda.d_prune, pda.d_hier_mask);
      glimmer_warp_pda::k_warppda_prune_dense_202k_dev<<<25u, 256u, 0, s>>>(
          pda.d_table, pda.d_tok_cls, pda.d_cursor, pda.d_dense_mask, cfg.vocab_size);
      wave8_warp_pda_masked_steps += 1;
      auto pda_full_fb = [&](cudaStream_t fs) {
        if (!bypass_lm0kl_sm86 && lm0kl_online.initialized &&
            lm_head.is_sm86_stride4 == 0u && lm_head.K == lm0kl_online.K) {
          const cudaError_t bm_err = lm0kl_online.run_bitmask_greedy_verify(
              glimmer_lmhead_0kl::LmWeightView::from_nvfp4_matrix(lm_head),
              d_final_h, M_lm, pda.d_dense_mask, cfg.vocab_size,
              dst_argmax, dst_avals, fs,
              static_cast<float>(cfg.output_multiplier), cfg.final_logit_softcapping);
          if (bm_err == cudaSuccess) return;
          (void)cudaGetLastError();
        }
        call_lm_head_tma(
            lm_head, d_final_h, pre_x_f16, M_lm, dst_logits, nullptr, nullptr,
            /*apply_sc=*/true,
            static_cast<float>(cfg.output_multiplier), cfg.final_logit_softcapping, fs);
        const dim3 gm(static_cast<unsigned>((cfg.vocab_size + 255) / 256));
        k_wave8_apply_pda_mask_f32<<<gm, 256u, 0, fs>>>(
            dst_logits, pda.d_dense_mask, pda.d_prune, cfg.vocab_size);
        k_glimmer_argmax_f32<<<M_lm, 256, 0, fs>>>(
            dst_logits, dst_argmax, dst_avals, M_lm, cfg.vocab_size);
      };
      const cudaError_t sp_err = lm0kl_warppda.dispatch_sparse_bitmask_or_full(
          glimmer_lmhead_0kl::LmWeightView::from_nvfp4_matrix(lm_head),
          d_final_h, M_lm, pda.d_dense_mask, cfg.vocab_size,
          dst_argmax, dst_avals, s, pda_full_fb, /*fallback_on_empty=*/false,
          static_cast<float>(cfg.output_multiplier), cfg.final_logit_softcapping);
      if (sp_err != cudaSuccess) {
        (void)cudaGetLastError();
        pda_full_fb(s);
      }
    } else {
      const int32_t bm_v = std::min<int32_t>(cfg.vocab_size, mask_words * 32);
      auto mask_full_fb = [&](cudaStream_t fs) {
        call_lm_head_tma(
            lm_head, d_final_h, pre_x_f16, M_lm, dst_logits, nullptr, nullptr,
            /*apply_sc=*/true,
            static_cast<float>(cfg.output_multiplier), cfg.final_logit_softcapping, fs);
        dim3 g_mask(static_cast<unsigned>((cfg.vocab_size + 255) / 256), static_cast<unsigned>(M_lm));
        k_glimmer_apply_logit_mask_f32<<<g_mask, 256, 0, fs>>>(
            dst_logits, mask_ptr, mask_words, M_lm, cfg.vocab_size);
        k_glimmer_argmax_f32<<<M_lm, 256, 0, fs>>>(
            dst_logits, dst_argmax, dst_avals, M_lm, cfg.vocab_size);
      };
      const cudaError_t sp_err = lm0kl_warppda.dispatch_sparse_bitmask_or_full(
          glimmer_lmhead_0kl::LmWeightView::from_nvfp4_matrix(lm_head),
          d_final_h, M_lm, mask_ptr, bm_v,
          dst_argmax, dst_avals, s, mask_full_fb, /*fallback_on_empty=*/true,
          static_cast<float>(cfg.output_multiplier), cfg.final_logit_softcapping);
      if (sp_err != cudaSuccess) {
        (void)cudaGetLastError();
        mask_full_fb(s);
      }
    }
  } else if (mask_ptr != nullptr || w8_pen || w8_pda) {
    call_lm_head_tma(
        lm_head, d_final_h, pre_x_f16, M_lm, dst_logits, nullptr, nullptr,
        /*apply_sc=*/true,
        static_cast<float>(cfg.output_multiplier), cfg.final_logit_softcapping, s);
    if (mask_ptr != nullptr) {
      dim3 g_mask(static_cast<unsigned>((cfg.vocab_size + 255) / 256), static_cast<unsigned>(M_lm));
      k_glimmer_apply_logit_mask_f32<<<g_mask, 256, 0, s>>>(
          dst_logits, mask_ptr, mask_words, M_lm, cfg.vocab_size);
    }
    if (w8_pen) {
      (void)glimmer_penalties::launch_apply_penalties_sparse(
          dst_logits, &h_pen_cfgs[slot_for_mask], d_pen_cfgs + slot_for_mask,
          d_pen_hist_tokens, d_pen_hist_counts, d_pen_bias_tokens, d_pen_bias_vals,
          nullptr, nullptr, nullptr, 1, 1, cfg.vocab_size, s);
      wave8_gpu_penalty_steps += 1;
    }
    if (w8_pda) {
      enqueue_wave8_apply_warp_pda_mask(slot_for_mask, dst_logits, s);
    }
    if (need_argmax) {
      k_glimmer_argmax_f32<<<M_lm, 256, 0, s>>>(
          dst_logits, dst_argmax, dst_avals, M_lm, cfg.vocab_size);
    }
  } else if (can_use_lm0kl_online) {
    const cudaError_t c_err = lm0kl_online.run_greedy_verify(
        glimmer_lmhead_0kl::LmWeightView::from_nvfp4_matrix(lm_head),
        d_final_h, M_lm, dst_argmax, dst_avals, s,
        static_cast<float>(cfg.output_multiplier), cfg.final_logit_softcapping);
    if (c_err != cudaSuccess) {
      (void)cudaGetLastError();
      if (can_use_fused_argmax) {
        call_lm_head_fused_argmax(s);
      } else {
        call_lm_head_tma(
            lm_head, d_final_h, pre_x_f16, M_lm,
            nullptr, dst_argmax, dst_avals,
            /*apply_sc=*/true,
            static_cast<float>(cfg.output_multiplier), cfg.final_logit_softcapping, s);
      }
    }
  } else if (can_use_fused_argmax) {
    call_lm_head_fused_argmax(s);
  } else {
    call_lm_head_tma(
        lm_head, d_final_h, pre_x_f16, M_lm,
        must_mat ? dst_logits : nullptr,
        need_argmax ? dst_argmax : nullptr,
        need_argmax ? dst_avals : nullptr,
        /*apply_sc=*/true,
        static_cast<float>(cfg.output_multiplier), cfg.final_logit_softcapping, s);
  }
}

inline bool GlimmerHandle::fetch_audit_once(glimmer_neutr::GlimmerNeutrAuditSnapshot* out) const {
  if (!out || !spline_bank.is_initialized()) return false;
  if (is_stream_capturing()) {
    if (cached_audit_valid) {
      *out = cached_audit_snap;
      return true;
    }
    return false;
  }
  const uint64_t cur_gen    = spline_bank.audit_generation();
  const uint64_t cur_toks   = prefill_tokens_total + decode_tokens_total;
  const uint64_t cur_rounds = spec_rounds;
  const double   cur_ms_sum = prefill_ms_total + decode_ms_total;
  const auto     now        = Clock::now();
  if (cached_audit_valid &&
      cached_audit_gen == cur_gen &&
      cached_audit_toks == cur_toks &&
      cached_audit_rounds == cur_rounds &&
      cached_audit_ms_sum == cur_ms_sum &&
      (now - cached_audit_tp) < std::chrono::milliseconds(5)) {
    *out = cached_audit_snap;
    return true;
  }
  glimmer_neutr::GlimmerNeutrAuditSnapshot fresh{};
  if (spline_bank.fetch_audit(&fresh, stream) != cudaSuccess) {
    cached_audit_valid = false;
    return false;
  }
  cached_audit_snap   = fresh;
  cached_audit_valid  = true;
  cached_audit_gen    = cur_gen;
  cached_audit_toks   = cur_toks;
  cached_audit_rounds = cur_rounds;
  cached_audit_ms_sum = cur_ms_sum;
  cached_audit_tp     = now;
  *out = fresh;
  return true;
}

inline void GlimmerHandle::check_graph_invalidation() {
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
  const bool cur_qsa = is_superluminal_tier() && (kv_mode == GLIMMER_KV_QSA) &&
                       qsa_cache.ready && !deterministic &&
                       (slot_seq_len[0] + 512 >= qsa_pol.qsa_threshold);
  const bool cur_qsa4m = is_qsa4m_mode() &&
                         qsa4m.ready && !deterministic &&
                         (slot_seq_len[0] + 512 >= qsa4m_threshold);
#else
  const bool cur_qsa = false;
  const bool cur_qsa4m = false;
#endif
  const auto& bkt_prof = glimmer_hw::glimmer_device_profile();
  static const bool env_5090_m1_splits_bkt = []() {
    const char* ev = std::getenv("NEUTR_5090_M1_SPLITS");
    return !(ev != nullptr && ev[0] == '0' && ev[1] == '\0');
  }();
  const bool bkt_is_sm120_hi =
      (bkt_prof.sm_arch_tag == 120 && bkt_prof.num_sms > 64 && env_5090_m1_splits_bkt);
  const bool bkt_is_gb10 =
      (bkt_prof.sm_arch_tag == 121 && bkt_prof.num_sms >= 48 && bkt_prof.num_sms <= 64);
  const bool bkt_parity_strict = deterministic || env_parity_strict_enabled();
  const int32_t cur_m1_bkt =
      deterministic
          ? -1
          : (bkt_parity_strict
                 ? strict_attn_splits(bkt_prof)
                 : (bkt_is_sm120_hi
                        ? ((slot_seq_len[0] <= 64)
                               ? 1
                               : ((slot_seq_len[0] <= 512)
                                      ? 8
                                      : ((slot_seq_len[0] <= 2048) ? 24 : 64)))
                        : (bkt_is_gb10
                               ? bkt_prof.attn_m1_splits(slot_seq_len[0] + 1, glimmer_attn::kMaxSplits)
                               : -1)));
  if (hyperdrive_mode != graph_hd_mode || kv_mode != graph_kv_mode ||
      cur_qsa != graph_qsa_active || cur_qsa4m != graph_qsa4m_active ||
      cur_m1_bkt != graph_m1_split_bkt ||
      wave8_flags != graph_wave8_flags
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
      || (is_kivi2_mode() && kivi2_rt.pool_gen != graph_kivi2_gen)
      || (selective_kv_active != graph_selkv_active)
      || (selective_kv_active && selkv_rt.pool_gen != graph_selkv_gen)
#endif
      ) {
    invalidate_graphs();
    graph_hd_mode      = hyperdrive_mode;
    graph_kv_mode      = kv_mode;
    graph_qsa_active   = cur_qsa;
    graph_qsa4m_active = cur_qsa4m;
    graph_m1_split_bkt = cur_m1_bkt;
    graph_wave8_flags  = wave8_flags;
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
    graph_kivi2_gen    = kivi2_rt.pool_gen;
    graph_selkv_active = selective_kv_active;
    graph_selkv_gen    = selkv_rt.pool_gen;
#endif
  }
}

  // Run M=1 decode on slot 0 (CUDA-graphed when enabled & no logits/mask!)
inline int32_t GlimmerHandle::run_decode_m1_slot0(int32_t tok, float* out_logits_or_null) {
  using namespace glimmer_engine;
  const int32_t pos0 = slot_seq_len[0];
  if (pos0 >= max_ctx) return GLIMMER_ERR_STATE;
  if (wave8_pda_is_dead_or_desynced(0)) return GLIMMER_ERR_STATE;

  if (is_tp()) {
    if (!tp->ensure_slot_capacity(0, pos0 + 1)) return GLIMMER_ERR_OOM;
    const bool want_logits   = (out_logits_or_null != nullptr);
    const bool has_mask      = (d_logit_mask[0] != nullptr);
    const bool w8_pen0       = slot_needs_wave8_penalties(0);
    const bool w8_pda0       = slot_needs_wave8_warp_pda(0);
    const bool w8_lp0        = slot_needs_wave8_logprobs(0);
    const bool must_mat      = want_logits || has_mask || w8_pen0 || w8_pda0 || w8_lp0;
    const bool use_neutr_cap = must_mat && use_neutr_splines && spline_bank.is_initialized();
    const bool post_argmax   = has_mask || use_neutr_cap || w8_pen0 || w8_pda0;
    const bool allow_graph   = use_graphs && !must_mat;

    if (w8_pen0) {
      wave8_update_penalty_history(0, &tok, 1);
    }

    if (!tp->run_decode_m1_slot0(
            tok, pos0, has_dflash, has_dflash ? d_df2_taps : nullptr,
            must_mat, /*apply_softcap=*/!use_neutr_cap, allow_graph,
            must_mat ? d_logits : nullptr,
            post_argmax ? nullptr : d_argmax_ids,
            post_argmax ? nullptr : d_argmax_vals)) {
      return GLIMMER_ERR_CUDA;
    }
    if (tp->graph_captured) graph_captured_any = true;

    if (use_neutr_cap) {
      (void)glimmer_neutr::launch_neutr_logit_softcap_f32(
          spline_bank, d_logits, d_logits, cfg.vocab_size, stream, true);
    }
    if (has_mask) {
      dim3 g_mask(static_cast<unsigned>((cfg.vocab_size + 255) / 256), 1u);
      k_glimmer_apply_logit_mask_f32<<<g_mask, 256, 0, stream>>>(
          d_logits, d_logit_mask[0], logit_mask_words[0], 1, cfg.vocab_size);
    }
    if (w8_pen0) {
      enqueue_wave8_apply_penalties_single(0, d_logits, stream);
    }
    if (w8_pda0) {
      enqueue_wave8_apply_warp_pda_mask(0, d_logits, stream);
    }
    if (post_argmax) {
      k_glimmer_argmax_f32<<<1, 256, 0, stream>>>(
          d_logits, d_argmax_ids, d_argmax_vals, 1, cfg.vocab_size);
    }

    if (has_dflash && d_ar_tap_ring != nullptr) {
      if (ar_tap_count == 0) ar_tap_pos0 = pos0;
      else if (ar_tap_pos0 + ar_tap_count != pos0) {
        flush_pending_ar_taps_slot0();
        ar_tap_pos0 = pos0;
      }
      const size_t one_tap_elems = static_cast<size_t>(kDFlashTaps) * kHidden;
      cudaMemcpyAsync(d_ar_tap_ring + static_cast<size_t>(ar_tap_count) * one_tap_elems,
                      d_df2_taps, one_tap_elems * sizeof(float),
                      cudaMemcpyDeviceToDevice, stream);
      ar_tap_count += 1;
      if (ar_tap_count >= kMaxSpecBlock) flush_pending_ar_taps_slot0();
    }
    if (sam_ready && use_sam && slot_sam_len[0] == pos0) {
      sam_pool.enqueue_ingest(0, tp->ranks[0].d_tok_ids, 1, stream);
      slot_sam_len[0] = pos0 + 1;
    }
    record_slot_tokens(0, &tok, 1);

    GlimmerWave8TopLogprobsResult h_lp_rec{};
    if (w8_lp0) {
      enqueue_wave8_extract_top_logprobs_single(0, d_logits, d_argmax_ids, 1.0f, stream, &h_lp_rec);
    }

    int32_t next_tok = -1;
    cudaMemcpyAsync(&next_tok, d_argmax_ids, sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    if (want_logits) {
      cudaMemcpyAsync(out_logits_or_null, d_logits,
                      static_cast<size_t>(cfg.vocab_size) * sizeof(float),
                      cudaMemcpyDeviceToHost, stream);
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) return GLIMMER_ERR_CUDA;
    if (next_tok < 0 || next_tok >= cfg.vocab_size) return GLIMMER_ERR_STATE;
    if (w8_lp0) {
      wave8_push_top_logprob_host(0, h_lp_rec);
    }
    if (w8_pda0 && !wave8_advance_pda_after_emit(0, next_tok)) {
      return GLIMMER_ERR_STATE;
    }
    slot_seq_len[0] = pos0 + 1;
    return next_tok;
  }

  if (!ensure_kv_cap_for_mode(0, pos0 + 1, stream)) return GLIMMER_ERR_OOM;
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
  if (is_qsa4m_mode() && qsa4m.ready) {
    if (!qsa4m.ensure_slot_capacity(0, pos0 + 1, stream)) return GLIMMER_ERR_OOM;
  } else if (is_superluminal_tier() && kv_mode == GLIMMER_KV_QSA && qsa_cache.ready) {
    if (!qsa_cache.ensure_slot_capacity(0, pos0 + 1, stream)) return GLIMMER_ERR_OOM;
  }

  const bool is_narmer_nope = is_nope_kv_mode();
  const bool is_kivi2_rt    = is_kivi2_mode();
  bool nope_ingested_here = false;
  if (is_narmer_nope) {
    if (!ensure_nope_slot_ready(0)) return GLIMMER_ERR_OOM;
    sync_nope_slot_from_kv(0, pos0, stream);
    auto& ns = nope_slots[0];
    if (ns.anchor_len >= ns.frame.cfg.anchor_cap && ns.window_len >= ns.frame.cfg.window_cap) {
      if (!compact_nope_slot_window_once(0, stream)) return GLIMMER_ERR_CUDA;
    }
    if (is_narmer_orbital_mode() && narmer_orbital.ready && orbital_ring.h_ring != nullptr) {
      (void)narmer_orbital.refresh_recalled_from_ring(
          0, ns.frame, orbital_ring.h_ring, orbital_ring.n_slots,
          kv_tier_commit_hash, nvme_pager, stream);
      if (narmer_prov_bias.enabled && ns.frame.cfg.recalled_cap > 0) {
        uint8_t* ptags = const_cast<uint8_t*>(narmer_prov_frame_tags_ptr(0));
        if (ptags) {
          glimmer_narmer_orbital::k_narmer_prov_fill_band<<<static_cast<unsigned>((ns.frame.cfg.recalled_cap + 127) / 128), 128u, 0, stream>>>(
              ptags, ns.frame.cfg.frame_cap(), ns.frame.cfg.recalled_offset(), ns.frame.cfg.recalled_cap,
              static_cast<uint8_t>(glimmer_prov::PROV_RECALLED_STALE_KV));
        }
      }
    }
    nope_ingested_here = true;
  }

  check_graph_invalidation();
  const bool want_logits = (out_logits_or_null != nullptr);
  const bool has_mask    = (d_logit_mask[0] != nullptr);
  const bool w8_pen0     = slot_needs_wave8_penalties(0);
  const bool w8_lp0      = slot_needs_wave8_logprobs(0);
  const bool w8_pda0     = slot_needs_wave8_warp_pda(0);
  const bool w8_tg0      = is_superluminal_tier() && ((wave8_flags & GLIMMER_W8_FLAG_SUPER_THOUGHT_GATE) != 0ULL) && wave8_tg_ready;
  const bool w8_tq0      = is_superluminal_tier() && ((wave8_flags & GLIMMER_W8_FLAG_SUPER_TURBOQUANT_KV) != 0ULL) && wave8_tq_ready;
  // Allow exec_m1 CUDA Graph on 63/64 kivi2/keepkv20 decode steps (seal runs eager on (pos0 & 63) == 63)!
  const bool kivi2_graph_ok =
      !is_kivi2_rt || (!is_qsa4m_mode() &&
                       (pos0 & (glimmer_kivi2::kBlkTok - 1)) != (glimmer_kivi2::kBlkTok - 1) &&
                       (!kivi2_rt.is_keepkv20 || pos0 >= glimmer_kivi2::kBlkTok));
#else
  const bool is_narmer_nope = false;
  const bool is_kivi2_rt    = false;
  const bool nope_ingested_here = false;
  check_graph_invalidation();
  const bool want_logits = (out_logits_or_null != nullptr);
  const bool has_mask    = (d_logit_mask[0] != nullptr);
  const bool w8_pen0     = slot_needs_wave8_penalties(0);
  const bool w8_lp0      = slot_needs_wave8_logprobs(0);
  const bool w8_pda0     = slot_needs_wave8_warp_pda(0);
  const bool w8_tg0      = false;
  const bool w8_tq0      = false;
  const bool kivi2_graph_ok = true;
#endif  // STRATA_ENABLE_SUPERLUMINAL_ENABLED
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
  const bool full_prov_graph_ok = !full_prov_bias.enabled;
#else
  const bool full_prov_graph_ok = true;
#endif
  const bool can_graph   = use_graphs && !want_logits && !has_mask && !is_narmer_nope && kivi2_graph_ok &&
                           full_prov_graph_ok &&
                           !w8_pen0 && !w8_lp0 && !w8_pda0 && !w8_tg0 && !w8_tq0;

  if (w8_pen0) {
    wave8_update_penalty_history(0, &tok, 1);
  }
  if (is_superluminal_tier() && ((wave8_flags & GLIMMER_W8_FLAG_SUPER_LEXHASH_QSA) != 0ULL)) {
    wave8_maybe_lexhash_ingest_and_probe(0, &tok, 1, pos0, stream);
  }

  cudaMemcpyAsync(d_tok_ids, &tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(d_pos0_scalar, &pos0, sizeof(int32_t), cudaMemcpyHostToDevice, stream);

  if (is_superluminal_tier() && dynctx.active) {
    dynctx.ingest_and_pack_gpu(lm_weight_view(), 0, d_tok_ids, 1, stream, 64);
  }

  if (can_graph) {
    if (exec_m1 == nullptr) {
      if (cudaStreamSynchronize(stream) != cudaSuccess) return GLIMMER_ERR_CUDA;
      if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        return GLIMMER_ERR_CUDA;
      }
      wave8_capturing_m1 = true;
      const auto& m1_prof = glimmer_hw::glimmer_device_profile();
      static const bool env_5090_m1_splits = []() {
        const char* ev = std::getenv("NEUTR_5090_M1_SPLITS");
        return !(ev != nullptr && ev[0] == '0' && ev[1] == '\0');
      }();
      static const bool env_5090_drop_f16_lm = []() {
        const char* ev = std::getenv("NEUTR_5090_DROP_DEAD_F16");
        return !(ev != nullptr && ev[0] == '0' && ev[1] == '\0');
      }();
      const bool m1_is_sm120_hi =
          (m1_prof.sm_arch_tag == 120 && m1_prof.num_sms > 64 && env_5090_m1_splits);
      const bool m1_is_gb10 =
          (m1_prof.sm_arch_tag == 121 && m1_prof.num_sms >= 48 && m1_prof.num_sms <= 64);
      const bool m1_parity_strict = deterministic || env_parity_strict_enabled();
      const int32_t m1_splits = deterministic
          ? 1
          : (m1_parity_strict
                 ? strict_attn_splits(m1_prof)
                 : (m1_is_sm120_hi
                        ? ((pos0 <= 64) ? 1 : ((pos0 <= 512) ? 8 : ((pos0 <= 2048) ? 24 : 64)))
                        : (m1_is_gb10
                               ? m1_prof.attn_m1_splits(pos0 + 1, glimmer_attn::kMaxSplits)
                               : std::min<int32_t>(
                                     glimmer_attn::kMaxSplits,
                                     std::max<int32_t>(16, m1_prof.effective_sms() / 2)))));
      const bool w8_skip_f16_lm_m1 =
          !m1_parity_strict &&
          env_5090_drop_f16_lm && (m1_prof.sm_arch_tag == 120) && (m1_prof.num_sms > 64) &&
          ((wave8_flags & GLIMMER_W8_FLAG_STREAMK_GEMM) != 0ULL) &&
          (wave8_streamk_ws.d_partials != nullptr) &&
          !is_kivi2_rt && !is_narmer_nope
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
          && !(is_qsa4m_mode() && qsa4m.ready)
          && !(is_superluminal_tier() && kv_mode == GLIMMER_KV_QSA && qsa_cache.ready)
          && !(is_superluminal_tier() && kv_mode == GLIMMER_KV_FULL_VMM && selective_kv_active && selkv_rt.ready)
#endif
          ;
      enqueue_base_layers(0, d_tok_ids, false, 1, d_pos0_scalar, 0,
                          /*capture_taps=*/has_dflash, /*stage_swa=*/false,
                          /*n_splits_override=*/m1_splits, stream);
      enqueue_lm_head(d_x_norm, 1, 0, /*materialize_logits=*/false, /*need_argmax=*/true,
                      stream, nullptr, nullptr, /*allow_hyperdrive_shortlist=*/true,
                      w8_skip_f16_lm_m1 ? nullptr : tma_f16_ws.d_x_f16);
      wave8_capturing_m1 = false;
      if (cudaStreamEndCapture(stream, &graph_m1) != cudaSuccess ||
          cudaGraphInstantiate(&exec_m1, graph_m1, 0) != cudaSuccess) {
        invalidate_graphs();
        return GLIMMER_ERR_CUDA;
      }
      graph_captured_any = true;
    }
    if (cudaGraphLaunch(exec_m1, stream) != cudaSuccess) return GLIMMER_ERR_CUDA;
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
    if (is_kivi2_rt) {
      kivi2_rt.slots[0].tail_len = (pos0 & (glimmer_kivi2::kBlkTok - 1)) + 1;
    }
#endif
    wave8_streamk_gemm_dispatches += graph_m1_streamk_per_launch;
    wave8_pdl_attn_dispatches     += graph_m1_pdl_per_launch;
  } else {
    const auto& m1_prof_e = glimmer_hw::glimmer_device_profile();
    const bool m1_parity_strict_e = deterministic || env_parity_strict_enabled();
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
    if (is_kivi2_rt) kivi2_rt.last_commit_ok = true;
#endif
    enqueue_base_layers(0, d_tok_ids, false, 1, d_pos0_scalar, pos0,
                        /*capture_taps=*/has_dflash, /*stage_swa=*/false,
                        /*n_splits_override=*/(m1_parity_strict_e && !deterministic) ? strict_attn_splits(m1_prof_e) : 0,
                        stream);
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
    if (is_kivi2_rt && !kivi2_rt.last_commit_ok) return GLIMMER_ERR_OOM;
#endif
    static const bool env_5090_drop_f16_lm_e = []() {
      const char* ev = std::getenv("NEUTR_5090_DROP_DEAD_F16");
      return !(ev != nullptr && ev[0] == '0' && ev[1] == '\0');
    }();
    const bool w8_skip_f16_lm_m1_e =
        !m1_parity_strict_e &&
        env_5090_drop_f16_lm_e && (m1_prof_e.sm_arch_tag == 120) && (m1_prof_e.num_sms > 64) &&
        ((wave8_flags & GLIMMER_W8_FLAG_STREAMK_GEMM) != 0ULL) &&
        (wave8_streamk_ws.d_partials != nullptr) &&
        !is_kivi2_rt && !is_narmer_nope
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
        && !(is_qsa4m_mode() && qsa4m.ready)
        && !(is_superluminal_tier() && kv_mode == GLIMMER_KV_QSA && qsa_cache.ready)
        && !(is_superluminal_tier() && kv_mode == GLIMMER_KV_FULL_VMM && selective_kv_active && selkv_rt.ready)
#endif
        ;
    enqueue_lm_head(d_x_norm, 1, 0, want_logits, /*need_argmax=*/true,
                    stream, nullptr, nullptr, /*allow_hyperdrive_shortlist=*/!want_logits,
                    w8_skip_f16_lm_m1_e ? nullptr : tma_f16_ws.d_x_f16);
  }

  // Buffer DFlash-2 context taps lazily (flushes in batches of 16 or before DFlash/prefix call)
  if (has_dflash && d_ar_tap_ring != nullptr) {
    if (ar_tap_count == 0) ar_tap_pos0 = pos0;
    else if (ar_tap_pos0 + ar_tap_count != pos0) {
      flush_pending_ar_taps_slot0();
      ar_tap_pos0 = pos0;
    }
    const size_t one_tap_elems = static_cast<size_t>(kDFlashTaps) * kHidden;
    cudaMemcpyAsync(d_ar_tap_ring + static_cast<size_t>(ar_tap_count) * one_tap_elems,
                    d_df2_taps, one_tap_elems * sizeof(float),
                    cudaMemcpyDeviceToDevice, stream);
    ar_tap_count += 1;
    if (ar_tap_count >= kMaxSpecBlock) flush_pending_ar_taps_slot0();
  }
  if (sam_ready && use_sam && slot_sam_len[0] == pos0) {
    sam_pool.enqueue_ingest(0, d_tok_ids, 1, stream);
    slot_sam_len[0] = pos0 + 1;
  }
  record_slot_tokens(0, &tok, 1);

  if (w8_tg0) {
    wave8_maybe_apply_thought_gate_m1(0, d_argmax_ids, stream);
  }
  GlimmerWave8TopLogprobsResult h_lp_rec{};
  if (w8_lp0) {
    enqueue_wave8_extract_top_logprobs_single(0, d_logits, d_argmax_ids, 1.0f, stream, &h_lp_rec);
  }

  int32_t next_tok = -1;
  cudaMemcpyAsync(&next_tok, d_argmax_ids, sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
  if (want_logits) {
    cudaMemcpyAsync(out_logits_or_null, d_logits,
                    static_cast<size_t>(cfg.vocab_size) * sizeof(float),
                    cudaMemcpyDeviceToHost, stream);
  }
  if (cudaStreamSynchronize(stream) != cudaSuccess) return GLIMMER_ERR_CUDA;
  if (next_tok < 0 || next_tok >= cfg.vocab_size) return GLIMMER_ERR_STATE;
  if (w8_lp0) {
    wave8_push_top_logprob_host(0, h_lp_rec);
  }
  if (w8_pda0 && !wave8_advance_pda_after_emit(0, next_tok)) {
    return GLIMMER_ERR_STATE;
  }
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
  if (is_kivi2_rt && !can_graph && kivi2_rt.pool_gen != graph_kivi2_gen) {
    // Only invalidate exec_m1 when pool pointers actually changed (grow_k2/grow_hi),
    // not on every 64th seal step.
    invalidate_graphs();
    graph_kivi2_gen = kivi2_rt.pool_gen;
  }
  if (nope_ingested_here) {
    auto& ns = nope_slots[0];
    if (ns.anchor_len < ns.frame.cfg.anchor_cap) {
      ns.anchor_len += 1;
      if (is_narmer_orbital_mode() && ns.anchor_len == ns.frame.cfg.anchor_cap) {
        (void)seal_nope_anchor_if_ready(0, stream);
      }
    } else if (ns.window_len < ns.frame.cfg.window_cap) {
      ns.window_len += 1;
    }
    ns.ingested_pos = pos0 + 1;
    ns.frame.active_len = ns.active_frame_len();
  }
#else
  (void)nope_ingested_here;
#endif
  slot_seq_len[0] = pos0 + 1;
  return next_tok;
}

  // Wave 7 Zero-Host-D2H Sampled M=1 Decode on Slot 0 (strictly 0.000000 KL!)
  // Eliminates 808 KB D2H logit copy + ~1.5-3.0 ms CPU 202K Gumbel loop in temp>0 M=1 fallback!
inline int32_t GlimmerHandle::run_decode_m1_slot0_sampled(
    int32_t tok, float temperature, float top_p, int32_t top_k, float min_p, uint64_t req_seed) {
  using namespace glimmer_engine;
  const int32_t pos0 = slot_seq_len[0];
  if (pos0 >= max_ctx) return GLIMMER_ERR_STATE;
  if (wave8_pda_is_dead_or_desynced(0)) return GLIMMER_ERR_STATE;

  const int32_t* tok_dev_for_sam = d_tok_ids;
  if (is_tp()) {
    if (!tp->ensure_slot_capacity(0, pos0 + 1)) return GLIMMER_ERR_OOM;
    const bool has_mask      = (d_logit_mask[0] != nullptr);
    const bool w8_pen0       = slot_needs_wave8_penalties(0);
    const bool w8_pda0       = slot_needs_wave8_warp_pda(0);
    const bool use_neutr_cap = use_neutr_splines && spline_bank.is_initialized();
    if (w8_pen0) {
      wave8_update_penalty_history(0, &tok, 1);
    }
    if (!tp->run_decode_m1_slot0(
            tok, pos0, has_dflash, has_dflash ? d_df2_taps : nullptr,
            /*materialize_logits=*/true, /*apply_softcap=*/!use_neutr_cap, /*allow_graph=*/false,
            d_logits, nullptr, nullptr)) {
      return GLIMMER_ERR_CUDA;
    }
    tok_dev_for_sam = tp->ranks[0].d_tok_ids;
    if (use_neutr_cap) {
      (void)glimmer_neutr::launch_neutr_logit_softcap_f32(
          spline_bank, d_logits, d_logits, cfg.vocab_size, stream, true);
    }
    if (has_mask) {
      dim3 g_mask(static_cast<unsigned>((cfg.vocab_size + 255) / 256), 1u);
      k_glimmer_apply_logit_mask_f32<<<g_mask, 256, 0, stream>>>(
          d_logits, d_logit_mask[0], logit_mask_words[0], 1, cfg.vocab_size);
    }
    if (w8_pen0) {
      enqueue_wave8_apply_penalties_single(0, d_logits, stream);
    }
    if (w8_pda0) {
      enqueue_wave8_apply_warp_pda_mask(0, d_logits, stream);
    }
  } else {
    if (!ensure_kv_cap_for_mode(0, pos0 + 1, stream)) return GLIMMER_ERR_OOM;
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
    if (is_qsa4m_mode() && qsa4m.ready) {
      if (!qsa4m.ensure_slot_capacity(0, pos0 + 1, stream)) return GLIMMER_ERR_OOM;
    } else if (is_superluminal_tier() && kv_mode == GLIMMER_KV_QSA && qsa_cache.ready) {
      if (!qsa_cache.ensure_slot_capacity(0, pos0 + 1, stream)) return GLIMMER_ERR_OOM;
    }
#endif

    if (slot_needs_wave8_penalties(0)) {
      wave8_update_penalty_history(0, &tok, 1);
    }
    cudaMemcpyAsync(d_tok_ids, &tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(d_pos0_scalar, &pos0, sizeof(int32_t), cudaMemcpyHostToDevice, stream);

    const bool smp_parity_strict = deterministic || env_parity_strict_enabled();
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
    if (is_kivi2_mode()) kivi2_rt.last_commit_ok = true;
#endif
    enqueue_base_layers(0, d_tok_ids, false, 1, d_pos0_scalar, pos0,
                        /*capture_taps=*/has_dflash, /*stage_swa=*/false,
                        /*n_splits_override=*/(smp_parity_strict && !deterministic)
                            ? strict_attn_splits(glimmer_hw::glimmer_device_profile())
                            : 0,
                        stream);
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
    if (is_kivi2_mode() && !kivi2_rt.last_commit_ok) return GLIMMER_ERR_OOM;
#endif
    enqueue_lm_head(d_x_norm, 1, 0, /*materialize_logits=*/true, /*need_argmax=*/false,
                    stream, d_logits, nullptr, /*allow_hyperdrive_shortlist=*/false,
                    tma_f16_ws.d_x_f16);
  }

  const uint64_t eff_seed = (req_seed != 0ULL) ? req_seed : 0x9E3779B97F4A7C15ULL;
  const float eff_top_p   = (top_p > 0.0f && top_p <= 1.0f) ? top_p : 1.0f;
  const float eff_min_p   = (min_p > 0.0f && min_p < 1.0f) ? min_p : 0.0f;
  const int32_t eff_top_k = (top_k > 0) ? top_k : 0;

  // P1-10: Sampling RNG contract:
  //   - When GLIMMER_W8_FLAG_LM_UNIFIED is set and top_k == 0, single-slot M=1 uses exact
  //     64-bit Philox Exp-Race + 6-level LogHist64 (0.000000 KL, TP=1/2/4 architecture-invariant).
  //   - Batched decode (`glimmer_slot_decode_batch`) & top_k > 0 use stateless Gumbel-Max
  //     (`k_glimmer_sample_gumbel_rows_f32`), also exact 0.000000 KL with its own RNG stream.
  //   - Callers requiring bit-identical seeded trajectories across single-slot M=1 and B>1 batch
  //     can clear GLIMMER_W8_FLAG_LM_UNIFIED via glimmer_wave8_set_flags().
  bool used_lm_unified = false;
  if (eff_top_k == 0 && (wave8_flags & GLIMMER_W8_FLAG_LM_UNIFIED) != 0ULL) {
    used_lm_unified = enqueue_wave8_lm_unified_sample_single(
        d_logits, pos0, temperature, eff_top_p, eff_min_p, eff_seed, d_argmax_ids, stream);
  }
  if (!used_lm_unified) {
    BatchRowSampleDesc desc{};
    desc.req_seed    = eff_seed;
    desc.temperature = temperature;
    desc.top_p       = eff_top_p;
    desc.min_p       = eff_min_p;
    desc.top_k       = eff_top_k;
    desc.abs_pos     = pos0;
    desc.pad0        = 0;
    cudaMemcpyAsync(d_batch_sample_descs, &desc, sizeof(BatchRowSampleDesc), cudaMemcpyHostToDevice, stream);
    k_glimmer_sample_gumbel_rows_f32<<<1u, 256u, 0, stream>>>(
        d_logits, d_batch_sample_descs, d_argmax_ids, 1, cfg.vocab_size);
  }
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
  if (is_superluminal_tier() && ((wave8_flags & GLIMMER_W8_FLAG_SUPER_THOUGHT_GATE) != 0ULL) && wave8_tg_ready) {
    wave8_maybe_apply_thought_gate_m1(0, d_argmax_ids, stream);
  }
#endif

  if (has_dflash && d_ar_tap_ring != nullptr) {
    if (ar_tap_count == 0) ar_tap_pos0 = pos0;
    else if (ar_tap_pos0 + ar_tap_count != pos0) {
      flush_pending_ar_taps_slot0();
      ar_tap_pos0 = pos0;
    }
    const size_t one_tap_elems = static_cast<size_t>(kDFlashTaps) * kHidden;
    cudaMemcpyAsync(d_ar_tap_ring + static_cast<size_t>(ar_tap_count) * one_tap_elems,
                    d_df2_taps, one_tap_elems * sizeof(float),
                    cudaMemcpyDeviceToDevice, stream);
    ar_tap_count += 1;
    if (ar_tap_count >= kMaxSpecBlock) flush_pending_ar_taps_slot0();
  }
  if (sam_ready && use_sam && slot_sam_len[0] == pos0) {
    sam_pool.enqueue_ingest(0, tok_dev_for_sam, 1, stream);
    slot_sam_len[0] = pos0 + 1;
  }
  record_slot_tokens(0, &tok, 1);

  GlimmerWave8TopLogprobsResult h_lp_rec{};
  const bool w8_lp0 = slot_needs_wave8_logprobs(0);
  if (w8_lp0) {
    const float inv_t = (temperature > 1.0e-5f) ? (1.0f / temperature) : 1.0f;
    enqueue_wave8_extract_top_logprobs_single(0, d_logits, d_argmax_ids, inv_t, stream, &h_lp_rec);
  }
  int32_t next_tok = -1;
  cudaMemcpyAsync(&next_tok, d_argmax_ids, sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
  if (cudaStreamSynchronize(stream) != cudaSuccess) return GLIMMER_ERR_CUDA;
  // P1-5: Never return raw -1 (which collides with GLIMMER_ERR_INVALID_ARG) on all-masked logits!
  if (next_tok < 0 || next_tok >= cfg.vocab_size) return GLIMMER_ERR_STATE;
  if (w8_lp0) {
    wave8_push_top_logprob_host(0, h_lp_rec);
  }
  if (slot_needs_wave8_warp_pda(0) && !wave8_advance_pda_after_emit(0, next_tok)) {
    return GLIMMER_ERR_STATE;
  }
  slot_seq_len[0] = pos0 + 1;
  return next_tok;
}

  // Opt-in exact cudaEventElapsedTime component breakdown (0 ns when GLIMMER_PROFILE unset!)
inline void GlimmerHandle::run_profile_m16_breakdown(int32_t anchor_tok, int32_t pos0) {
  using namespace glimmer_engine;
  if (!profile_enabled || profile_done || !has_dflash) return;
  profile_done = true;

  cudaEvent_t ev0, ev1;
  cudaEventCreate(&ev0);
  cudaEventCreate(&ev1);
  auto timed = [&](auto&& fn) -> float {
    cudaEventRecord(ev0, stream);
    fn();
    cudaEventRecord(ev1, stream);
    cudaEventSynchronize(ev1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);
    return ms;
  };

  const int32_t M = 16;
  const int32_t K = 15;
  const bool use_w4a4 = (precision_mode != glimmer_tc::PrecisionMode::W4A16);
  const bool dyn_a4   = (act_quant_mode == glimmer_tc::ActQuantMode::DYNAMIC_PER_TOKEN);
  __half* const pre_f16 = tma_f16_ws.d_x_f16;
  const dim3 tap_grid(static_cast<unsigned>((kHidden + 255) / 256), static_cast<unsigned>(M));

  cudaMemcpyAsync(d_df2_anchor_dev, &anchor_tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(d_df2_pos0_dev, &pos0, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
  dflash.enqueue_draft_single(K, d_df2_anchor_dev, d_df2_pos0_dev, df2_ext_embed, df2_ext_lm_head,
                              d_df2_draft_out, d_df2_draft_len, nullptr, nullptr,
                              nullptr, nullptr, nullptr, 0.0f, 0, df2_is_neutr, df2_spline_tbl, stream);
  k_glimmer_build_verify_toks<<<1, 32, 0, stream>>>(d_tok_ids, nullptr, anchor_tok, d_df2_draft_out, K);
  cudaStreamSynchronize(stream);

  float t_df2 = timed([&]() {
    dflash.enqueue_draft_single(K, d_df2_anchor_dev, d_df2_pos0_dev, df2_ext_embed, df2_ext_lm_head,
                                d_df2_draft_out, d_df2_draft_len, nullptr, nullptr,
                                nullptr, nullptr, nullptr, 0.0f, 0, df2_is_neutr, df2_spline_tbl, stream);
  });

  float t_emb = timed([&]() {
    glimmer_tc::embed_gather_nvfp4(embed_tokens, d_tok_ids, M, nullptr, d_h, cfg.rms_norm_eps, stream);
    glimmer_attn::launch_rmsnorm_centered(d_h, layers[0].d_input_ln_w, d_x_norm, M, kHidden, cfg.rms_norm_eps, stream, pre_f16);
  });

  float t_taps = 0.0f, t_qkvg = 0.0f, t_attn = 0.0f, t_oproj = 0.0f;
  float t_norm1 = 0.0f, t_gu = 0.0f, t_down = 0.0f, t_norm2 = 0.0f;

  for (int32_t il = 0; il < cfg.num_hidden_layers; ++il) {
    const auto& L = layers[il];
    int32_t tap_idx = -1;
    if (is_tap_layer(il, tap_idx)) {
      t_taps += timed([&]() {
        k_glimmer_capture_tap_bf16_to_f32<<<tap_grid, 256, 0, stream>>>(
            d_h, d_df2_taps, M, kHidden, tap_idx, cfg.dflash.n_taps);
      });
    }
    t_qkvg += timed([&]() {
      glimmer_tma::gemm_nvfp4_w4a16_best(L.W_qkvg, d_x_norm, M, &tma_f16_ws, d_qkvg, nullptr, stream, 1.0f, pre_f16);
    });
    t_attn += timed([&]() {
      glimmer_attn::BF16TokenKV* swa_stage = nullptr;
      if (!glimmer_attn::is_global_layer(il)) {
        swa_stage = d_spec_swa_stage + static_cast<size_t>(glimmer_attn::swa_layer_idx(il)) * kMaxBatchSpecTokens;
      }
      glimmer_attn::launch_fused_qknorm_rope_kvstore_packed(
          d_qkvg, d_q_rot, kv, il, 0, d_df2_pos0_dev, pos0, M, swa_stage, stream);
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
      const bool df_prov_on = is_superluminal_tier() && !is_tp() && !is_nope_kv_mode() && full_prov_bias.enabled;
      glimmer_attn::launch_glimmer_attention_gated(
          d_q_rot, d_qkvg + (kQDim + 2 * kKvDim), kQkvGateDim,
          d_attn_out, kv, attn_ws, il, 0, d_df2_pos0_dev, pos0, M,
          swa_stage, false, cfg.attn_scale, 8, stream, pre_f16,
          df_prov_on ? full_prov_layer_bias_ptr(il) : nullptr,
          df_prov_on ? full_prov_slot_tags_ptr(0) : nullptr,
          df_prov_on ? full_prov_bias.n_tags : 0,
          df_prov_on ? full_prov_bias.max_ctx : 0);
#else
      glimmer_attn::launch_glimmer_attention_gated(
          d_q_rot, d_qkvg + (kQDim + 2 * kKvDim), kQkvGateDim,
          d_attn_out, kv, attn_ws, il, 0, d_df2_pos0_dev, pos0, M,
          swa_stage, false, cfg.attn_scale, 8, stream, pre_f16);
#endif
    });
    t_oproj += timed([&]() {
      glimmer_tma::gemm_nvfp4_w4a16_best(L.W_o, d_attn_out, M, &tma_f16_ws, d_sub_out, nullptr, stream, 1.0f, pre_f16);
    });
    t_norm1 += timed([&]() {
      if (use_w4a4) {
        const float gu_s2 = (!dyn_a4 && L.gateup_input_scale > 0.0f) ? L.gateup_input_scale : 0.0f;
        glimmer_attn::NVFP4ActView nv_view{act_h_nv.q, act_h_nv.sc, act_h_nv.s2, kHidden};
        glimmer_attn::launch_fused_postnorm_res_prenorm_nvfp4(
            d_sub_out, d_h, L.d_post_attn_ln_w, L.d_pre_ffn_ln_w,
            d_h, nv_view, nullptr, M, kHidden, cfg.post_norm_eps, cfg.rms_norm_eps, gu_s2, nullptr, stream);
      } else {
        glimmer_attn::launch_fused_postnorm_res_prenorm(
            d_sub_out, d_h, L.d_post_attn_ln_w, L.d_pre_ffn_ln_w,
            d_h, d_x_norm, M, kHidden, cfg.post_norm_eps, cfg.rms_norm_eps, true, stream,
            (!glimmer_hw::glimmer_device_profile().has_pdl_tma && M >= 2) ? pre_f16 : nullptr);
      }
    });
    __half* sm8x_down_f16_prof = nullptr;
    bool wrote_down_f16_prof = false;
    t_gu += timed([&]() {
      if (use_w4a4) {
        const float dn_s2 = (!dyn_a4 && L.down_input_scale > 0.0f) ? L.down_input_scale : 0.0f;
        glimmer_tma::fused_gate_up_swiglu_best(L.W_gateup, act_h_nv, M, dn_s2, act_i_nv, nullptr, stream);
      } else if (!glimmer_hw::glimmer_device_profile().has_pdl_tma) {
        __half* const gu_pre = (M >= 2) ? pre_f16 : nullptr;
        if (M >= 2 && gu_pre != nullptr && (L.W_down.K & 7) == 0) {
          auto& ws = glimmer_sm8x::device_ws();
          if (ws.ensure(static_cast<int64_t>(M) * kInter, 0) == cudaSuccess &&
              ws.d_x_f16 != gu_pre) {
            sm8x_down_f16_prof = ws.d_x_f16;
          }
        }
        glimmer_sm8x::dispatch_fused_gate_up_swiglu_peak(
            L.W_gateup, d_x_norm, gu_pre, M, d_mlp_act_bf16, stream, sm8x_down_f16_prof, &wrote_down_f16_prof);
      } else {
        glimmer_tc::fused_gate_up_swiglu_w4a16(L.W_gateup, d_x_norm, M, d_mlp_gateup_bf16, d_mlp_act_bf16, stream);
      }
    });
    t_down += timed([&]() {
      if (use_w4a4) {
        glimmer_tma::gemm_nvfp4_w4a4_fast(L.W_down, act_i_nv, M, d_sub_out, nullptr, stream, 1.0f);
      } else if (!glimmer_hw::glimmer_device_profile().has_pdl_tma) {
        glimmer_sm8x::dispatch_w4a16_peak<false>(
            L.W_down, d_mlp_act_bf16, wrote_down_f16_prof ? sm8x_down_f16_prof : nullptr, M, 0, L.W_down.n_row_tiles,
            1.0f, 0.0f, d_sub_out, nullptr, nullptr, 1.0f, stream);
      } else {
        glimmer_tc::gemm_nvfp4_w4a16_bf16(L.W_down, d_mlp_act_bf16, M, d_sub_out, nullptr, stream, 1.0f);
      }
    });
    t_norm2 += timed([&]() {
      if (il + 1 < cfg.num_hidden_layers) {
        glimmer_attn::launch_fused_postnorm_res_prenorm(
            d_sub_out, d_h, L.d_post_ffn_ln_w, layers[il + 1].d_input_ln_w,
            d_h, d_x_norm, M, kHidden, cfg.post_norm_eps, cfg.rms_norm_eps, true, stream, pre_f16);
      } else {
        glimmer_attn::launch_fused_postnorm_res_prenorm(
            d_sub_out, d_h, L.d_post_ffn_ln_w, d_final_norm_w,
            d_h, d_x_norm, M, kHidden, cfg.post_norm_eps, cfg.rms_norm_eps, false, stream, pre_f16);
      }
    });
  }

  auto timed_min3 = [&](auto&& fn) -> float {
    float best = 1e9f;
    for (int rep = 0; rep < 3; ++rep) {
      float v = timed(fn);
      if (v < best) best = v;
    }
    return best;
  };
  t_df2 = std::min(t_df2, timed_min3([&]() {
    dflash.enqueue_draft_single(K, d_df2_anchor_dev, d_df2_pos0_dev, df2_ext_embed, df2_ext_lm_head,
                                d_df2_draft_out, d_df2_draft_len, nullptr, nullptr,
                                nullptr, nullptr, nullptr, 0.0f, 0, df2_is_neutr, df2_spline_tbl, stream);
  }));
  float t_lm202 = timed_min3([&]() {
    glimmer_tma::lm_head_nvfp4_best(
        lm_head, d_x_norm, M, &tma_f16_ws, nullptr, d_argmax_ids, d_argmax_vals,
        &lm_ws, true, static_cast<float>(cfg.output_multiplier), cfg.final_logit_softcapping, stream, pre_f16);
  });
  float t_dyn = 0.0f;
  if (is_superluminal_tier() && dynctx.active) {
    t_dyn = timed_min3([&]() {
      dynctx.score_static_shortlist_top2<glimmer_lm_cert::ActDtype::BF16>(d_x_norm, M, stream);
    });
  }
  float t_inj = timed([&]() {
    glimmer::enqueue_dflash_inject_verified_ctx_kv(
        dflash, 0, d_df2_taps, M, d_df2_pos0_dev, d_df2_pos0_dev, nullptr, nullptr,
        df2_is_neutr, df2_spline_tbl, stream);
  });
  float t_swa = timed([&]() {
    k_glimmer_commit_all_swa_staged<<<dim3(16u, static_cast<unsigned>(kNumSwaLayers)), 64u, 0, stream>>>(
        d_spec_swa_stage, kMaxBatchSpecTokens, reinterpret_cast<uint8_t*>(kv.swa_layer_ptr(0, 0)),
        kv.swa_layer_bytes, d_df2_pos0_dev, pos0, nullptr, 16, nullptr);
  });
  dflash.rollback_kv(0, pos0, stream);
  cudaStreamSynchronize(stream);

  const float t_52l_gemm = t_qkvg + t_oproj + t_gu + t_down;
  const float t_52l_tot  = t_emb + t_taps + t_52l_gemm + t_attn + t_norm1 + t_norm2;
  const float t_tot_202  = t_df2 + t_52l_tot + t_lm202 + t_inj + t_swa;

  std::fprintf(stderr,
      "[PROFILE M=16 pos=%d] QKVGate=%.2fms | O=%.2fms | GateUp=%.2fms | Down=%.2fms (52L-GEMM=%.2fms)\n"
      "[PROFILE M=16]         Attn=%.2fms | Norms=%.2fms | Emb+Taps=%.2fms | 52L-Total=%.2fms\n"
      "[PROFILE M=16]         LM-202K=%.2fms | DynCtx=%.2fms | DFlash2=%.2fms | CtxInj=%.2fms | SWA=%.2fms\n"
      "[PROFILE M=16]         Round-Total: Lossless-202K=%.2fms\n",
      pos0, t_qkvg, t_oproj, t_gu, t_down, t_52l_gemm,
      t_attn, t_norm1 + t_norm2, t_emb + t_taps, t_52l_tot,
      t_lm202, t_dyn, t_df2, t_inj, t_swa, t_tot_202);

  cudaEventDestroy(ev0);
  cudaEventDestroy(ev1);
}

  // Helper to configure GlimmerSpecRoundConfig from current Hyperdrive tier + sampling params
inline glimmer::GlimmerSpecRoundConfig GlimmerHandle::make_spec_round_cfg(
    int32_t k_verify,
    int32_t max_rounds,
    int32_t max_out_tokens,
    float temperature,
    float top_p,
    int32_t top_k,
    float min_p,
    uint64_t seed,
    const int32_t* eos_ids_or_null,
    int32_t n_eos) const {
  glimmer::GlimmerSpecRoundConfig rcfg{};
  rcfg.draft_k              = std::max<int32_t>(1, std::min<int32_t>(k_verify > 0 ? k_verify : hyperdrive_max_k, 15));
  rcfg.vocab_size           = cfg.vocab_size;
  rcfg.max_new_tokens       = std::max<int32_t>(1, max_out_tokens);
  rcfg.max_rounds           = std::max<int32_t>(1, max_rounds);
  rcfg.temperature          = temperature;
  rcfg.top_p                = (top_p > 0.0f && top_p <= 1.0f) ? top_p : 1.0f;
  rcfg.top_k                = (top_k > 0) ? top_k : 0;
  rcfg.min_p                = (min_p > 0.0f && min_p < 1.0f) ? min_p : 0.0f;
  rcfg.req_seed             = (seed != 0ULL) ? seed : 0x9E3779B97F4A7C15ULL;
  rcfg.enable_sam_bypass    = sam_ready && use_sam && (hyperdrive_mode != GLIMMER_HYPERDRIVE_OFF);
  rcfg.sam_min_hit_bypass   = (hyperdrive_mode >= GLIMMER_HYPERDRIVE_TURBO) ? 6 : 8;
  rcfg.use_block_verify     = true;
  rcfg.enable_online_calib  = true;
  rcfg.tree_branch_thresh   = 0.80f;
  rcfg.tree_depth_decay     = 0.96f;
  rcfg.tree_logit_temp      = 3.2f;  // Track 10/14: calibrated 5.10x raw-logit softmax temperature for Tree-16
  rcfg.ze_beta              = 0.25f;
  rcfg.viterbi_gamma        = 0.50f;
  rcfg.enable_bilinear_tree = true;
  rcfg.dflash_attn_splits   = 0;  // Wave 4/9: context-adaptive 1/2/4 (GB10) or 1/4/8 (RTX 5090) splits!
  rcfg.is_neutr             = df2_is_neutr;
  rcfg.target_writes_argmax = true;
  const bool is_greedy_t = (temperature <= glimmer::kSpecGreedyTempEps);
  const bool is_ze_safe  = (!is_greedy_t) && (hyperdrive_mode == GLIMMER_HYPERDRIVE_SAFE);
  const bool kv_allows_cascade =
      !is_tp() &&
      (cascade_df2_enabled != 0) &&
      (is_greedy_t || is_ze_safe) &&
      (rcfg.max_new_tokens > 16) &&
      (hyperdrive_mode != GLIMMER_HYPERDRIVE_OFF) &&
      (kv_mode != GLIMMER_KV_NARMER_NOPE) &&
      (kv_mode != GLIMMER_KV_NARMER_ORBITAL) &&
      !is_kivi2_mode();
  rcfg.enable_cascade_df2       = kv_allows_cascade && (rcfg.draft_k == 15);
  rcfg.hyperflash_max_hops      = std::max<int32_t>(1, std::min<int32_t>(hyperflash_max_hops, 4));
  rcfg.hyperflash_cfg.max_hops  = rcfg.hyperflash_max_hops;
  // P0-4: Gate Tier A zero-mat ZE strictly on compatible single-GPU non-sm86-stride4 non-NeuTR-spline LM-head!
  rcfg.use_hyperlmhead_zero_mat =
      (runtime_cfg.hyperlmhead_zero_mat != 0) &&
      hyperlm_ws.initialized && !is_tp() &&
      (lm_head.is_sm86_stride4 == 0u) &&
      ((lm_head.K & 127) == 0) &&
      (lm_head.K == hyperlm_ws.K) &&
      !(use_neutr_splines && spline_bank.is_initialized());
  if (!is_greedy_t && !is_ze_safe) {
    rcfg.cascade_cfg.t_ver16_ms        = 70.0f;
    rcfg.cascade_cfg.t_ver32_ms        = 105.0f;
    rcfg.cascade_cfg.min_p_tail        = 0.92f;
    rcfg.cascade_cfg.min_e1            = 10.0f;
    rcfg.cascade_cfg.hysteresis_margin = 0.08f;
    rcfg.hyperflash_cfg.t_flash_ms     = 7.0f;
    rcfg.hyperflash_cfg.t_ver16_ms     = 70.0f;
    rcfg.hyperflash_cfg.t_ver32_ms     = 105.0f;
    rcfg.hyperflash_cfg.t_ver48_ms     = 125.0f;
    rcfg.hyperflash_cfg.t_ver64_ms     = 145.0f;
    rcfg.hyperflash_cfg.min_p_tail     = 0.92f;
    rcfg.hyperflash_cfg.min_e1         = 10.0f;
    rcfg.hyperflash_cfg.hysteresis_margin = 0.08f;
  } else if (glimmer_hw::glimmer_device_profile().sm_arch_tag >= 120 &&
             glimmer_hw::glimmer_device_profile().num_sms > 64) {
    rcfg.cascade_cfg.t_draft_ms        = 2.2f;
    rcfg.cascade_cfg.t_ver16_ms        = 11.5f;
    rcfg.cascade_cfg.t_ver32_ms        = 14.5f;
    rcfg.cascade_cfg.min_p_tail        = 0.50f;
    rcfg.cascade_cfg.min_e1            = 5.5f;
    rcfg.cascade_cfg.hysteresis_margin = 0.01f;
    rcfg.hyperflash_cfg.t_flash_ms     = 2.2f;
    rcfg.hyperflash_cfg.t_ver16_ms     = 11.5f;
    rcfg.hyperflash_cfg.t_ver32_ms     = 14.5f;
    rcfg.hyperflash_cfg.t_ver48_ms     = 16.0f;
    rcfg.hyperflash_cfg.t_ver64_ms     = 17.5f;
    rcfg.hyperflash_cfg.min_p_tail     = 0.78f;
    rcfg.hyperflash_cfg.min_e1         = 6.0f;
    rcfg.hyperflash_cfg.hysteresis_margin = 0.03f;
  } else if (glimmer_hw::glimmer_device_profile().sm_arch_tag == 89) {
    rcfg.cascade_cfg.t_draft_ms        = 4.0f;
    rcfg.cascade_cfg.t_ver16_ms        = 22.0f;
    rcfg.cascade_cfg.t_ver32_ms        = 30.0f;
    rcfg.cascade_cfg.min_p_tail        = 0.80f;
    rcfg.cascade_cfg.min_e1            = 6.8f;
    rcfg.cascade_cfg.hysteresis_margin = 0.04f;
    rcfg.hyperflash_cfg.t_flash_ms     = 4.0f;
    rcfg.hyperflash_cfg.t_ver16_ms     = 22.0f;
    rcfg.hyperflash_cfg.t_ver32_ms     = 30.0f;
    rcfg.hyperflash_cfg.t_ver48_ms     = 35.0f;
    rcfg.hyperflash_cfg.t_ver64_ms     = 40.0f;
    rcfg.hyperflash_cfg.min_p_tail     = 0.80f;
    rcfg.hyperflash_cfg.min_e1         = 6.5f;
    rcfg.hyperflash_cfg.hysteresis_margin = 0.04f;
  } else if (glimmer_hw::glimmer_device_profile().sm_arch_tag == 86) {
    rcfg.cascade_cfg.t_draft_ms        = 5.5f;
    rcfg.cascade_cfg.t_ver16_ms        = 32.0f;
    rcfg.cascade_cfg.t_ver32_ms        = 43.0f;
    rcfg.cascade_cfg.min_p_tail        = 0.80f;
    rcfg.cascade_cfg.min_e1            = 6.8f;
    rcfg.cascade_cfg.hysteresis_margin = 0.04f;
    rcfg.hyperflash_cfg.t_flash_ms     = 5.5f;
    rcfg.hyperflash_cfg.t_ver16_ms     = 32.0f;
    rcfg.hyperflash_cfg.t_ver32_ms     = 43.0f;
    rcfg.hyperflash_cfg.t_ver48_ms     = 50.0f;
    rcfg.hyperflash_cfg.t_ver64_ms     = 57.0f;
    rcfg.hyperflash_cfg.min_p_tail     = 0.80f;
    rcfg.hyperflash_cfg.min_e1         = 6.5f;
    rcfg.hyperflash_cfg.hysteresis_margin = 0.04f;
  } else {
    rcfg.cascade_cfg.t_draft_ms        = 7.0f;
    rcfg.cascade_cfg.t_ver16_ms        = 58.0f;
    rcfg.cascade_cfg.t_ver32_ms        = 78.0f;
    rcfg.cascade_cfg.min_p_tail        = 0.82f;
    rcfg.cascade_cfg.min_e1            = 7.0f;
    rcfg.cascade_cfg.hysteresis_margin = 0.05f;
    rcfg.hyperflash_cfg.t_flash_ms     = 7.0f;
    rcfg.hyperflash_cfg.t_ver16_ms     = 55.4f;
    rcfg.hyperflash_cfg.t_ver32_ms     = 65.0f;
    rcfg.hyperflash_cfg.t_ver48_ms     = 70.0f;
    rcfg.hyperflash_cfg.t_ver64_ms     = 75.0f;
    rcfg.hyperflash_cfg.min_p_tail     = 0.78f;
    rcfg.hyperflash_cfg.min_e1         = 5.0f;
    rcfg.hyperflash_cfg.hysteresis_margin = 0.02f;
  }
  if (is_greedy_t || is_ze_safe) {
    static const float env_tver16 = []() -> float {
      const char* ev = std::getenv("NEUTR_CASCADE_TVER16_MS");
      if (!ev || !ev[0]) return -1.0f;
      const float v = std::strtof(ev, nullptr);
      return (std::isfinite(v) && v > 0.0f) ? v : -1.0f;
    }();
    static const float env_tver32 = []() -> float {
      const char* ev = std::getenv("NEUTR_CASCADE_TVER32_MS");
      if (!ev || !ev[0]) return -1.0f;
      const float v = std::strtof(ev, nullptr);
      return (std::isfinite(v) && v > 0.0f) ? v : -1.0f;
    }();
    static const float env_tdraft = []() -> float {
      const char* ev = std::getenv("NEUTR_CASCADE_TDRAFT_MS");
      if (!ev || !ev[0]) return -1.0f;
      const float v = std::strtof(ev, nullptr);
      return (std::isfinite(v) && v > 0.0f) ? v : -1.0f;
    }();
    if (env_tver16 > 0.0f) rcfg.cascade_cfg.t_ver16_ms = env_tver16;
    if (env_tver32 > 0.0f) rcfg.cascade_cfg.t_ver32_ms = env_tver32;
    if (env_tdraft > 0.0f) rcfg.cascade_cfg.t_draft_ms = env_tdraft;
    if (wave9_ctrl.cfg.cascade_min_e1_override >= 0.0f) {
      rcfg.cascade_cfg.min_e1 = wave9_ctrl.cfg.cascade_min_e1_override;
    }
    if (wave9_ctrl.cfg.cascade_min_p_tail_override >= 0.0f) {
      rcfg.cascade_cfg.min_p_tail = wave9_ctrl.cfg.cascade_min_p_tail_override;
    }
  }

  if (hyperdrive_mode >= GLIMMER_HYPERDRIVE_TURBO) {
    rcfg.hyperdrive.tier_mode      = glimmer_neutr::GLIMMER_TIER_SUPERLUMINAL_8086;
    rcfg.hyperdrive.draft_depth_k  = rcfg.draft_k;
    rcfg.hyperdrive.hyperdrive_eps = hyperdrive_eps;
  } else {
    rcfg.hyperdrive.tier_mode      = glimmer_neutr::GLIMMER_TIER_LOSSLESS_8085;
    rcfg.hyperdrive.draft_depth_k  = rcfg.draft_k;
    rcfg.hyperdrive.hyperdrive_eps = 0.0f;
  }

  if (is_kivi2_mode()) {
    // KIVI-2 / keepkv20 deferred verify currently supports sequential linear draft verify only (no tree mask).
    rcfg.mode = is_greedy_t ? glimmer::SPEC_GREEDY_CHAIN : glimmer::SPEC_SAMPLED_REJECTION;
  } else if (omnitrie64_arch_enabled() &&
      ((wave8_flags & GLIMMER_W8_FLAG_TREE64_OMNITRIE) != 0ULL) &&
      (hyperdrive_mode != GLIMMER_HYPERDRIVE_OFF) &&
      (kv_mode != GLIMMER_KV_NARMER_NOPE) &&
      (kv_mode != GLIMMER_KV_NARMER_ORBITAL)) {
    // Wave 9/10 Track 1: Hardware-Adaptive OmniTrie-64 Cold-Prose Accelerator (TP=1, TP=2, & TP=4!
    // Calibrated T=1.50f, hard K=15 invariant, strict 0.000000 KL!)
    (void)wave9_ctrl.apply_to_round_cfg(
        /*sid=*/0, rcfg, hyperdrive_mode, wave9_online.ready, kv_allows_cascade, sam_shared_seeded);
    rcfg.hyperdrive.draft_depth_k = rcfg.draft_k;
  } else if (is_greedy_t) {
    // Lossless SPEC_GREEDY_TREE16 (calibrated T=3.2f, full K=15 — [F5-3] K*=7 shrink deleted!)
    rcfg.mode = (hyperdrive_mode == GLIMMER_HYPERDRIVE_OFF)
                    ? glimmer::SPEC_GREEDY_CHAIN
                    : glimmer::SPEC_GREEDY_TREE16;
  } else {
    if (hyperdrive_mode == GLIMMER_HYPERDRIVE_OFF) {
      rcfg.mode = glimmer::SPEC_SAMPLED_REJECTION;
    } else if (hyperdrive_mode >= GLIMMER_HYPERDRIVE_TURBO) {
      rcfg.mode = glimmer::SPEC_HYPERDRIVE_MZE;
    } else {
      rcfg.mode = glimmer::SPEC_SAMPLED_ZE;
    }
  }

  if (eos_ids_or_null != nullptr && n_eos > 0) {
    rcfg.set_stop_ids(eos_ids_or_null, n_eos);
  } else {
    rcfg.set_stop_ids(cfg.eos_token_ids, cfg.n_eos_tokens);
  }
  rcfg.enforce_tier_policy();
  return rcfg;
}
