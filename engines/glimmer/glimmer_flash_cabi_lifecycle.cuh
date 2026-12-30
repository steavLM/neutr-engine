// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// glimmer_flash_cabi_lifecycle.cuh — C ABI Sections 1-2: Lifecycle, Metadata & Prefill
//
// Part of the single-TU modular decomposition of `strata_glimmer_flash.cu`.
// Included strictly in order by `strata_glimmer_flash.cu` so the 42 Glimmer
// kernel headers (non-template __global__) and `neutr_splines.cuh`
// (__constant__ c_spline_meta) keep exact single-TU linkage and 0 B spills.
// =============================================================================
#pragma once

extern "C" {

// -----------------------------------------------------------------------------
// 1. Lifecycle & Metadata Queries
// -----------------------------------------------------------------------------

GLIMMER_API GlimmerHandle* glimmer_create(
    const char* model_dir,
    const char* dflash_dir,
    const GlimmerSplinePack* spline_pack,
    int32_t max_ctx,
    int32_t max_slots,
    uint32_t flags) {
  using namespace glimmer_engine;
  if (!model_dir || model_dir[0] == '\0') return nullptr;

  auto* h = new GlimmerHandle();
  h->runtime_cfg       = glimmer_runtime_config_from_env();
  h->model_dir_path    = model_dir;
  h->flags             = flags;
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
  h->max_ctx           = (max_ctx > 0) ? std::min<int32_t>(max_ctx, glimmer_qsa4m::kQsa4MMaxCtx) : 8192;
#else
  h->max_ctx           = (max_ctx > 0) ? std::min<int32_t>(max_ctx, kGlimmerMaxCtx) : 8192;
#endif
  h->max_slots         = std::max<int32_t>(1, std::min<int32_t>(max_slots > 0 ? max_slots : 1, kMaxSlots));
  h->use_neutr_splines = (flags & GLIMMER_FLAG_NEUTR_SPLINES) != 0u;
  h->use_graphs        = (flags & GLIMMER_FLAG_NO_GRAPHS) == 0u;
  h->deterministic     = (flags & GLIMMER_FLAG_DETERMINISTIC) != 0u;
  h->use_sam           = (flags & GLIMMER_FLAG_NO_SAM) == 0u;
  h->use_lm_shortlist  = (flags & GLIMMER_FLAG_NO_LM_SHORTLIST) == 0u;
  { const char* pe = std::getenv("GLIMMER_PROFILE"); h->profile_enabled = (pe && std::atoi(pe) != 0); }
  { const char* te = std::getenv("GLIMMER_TC_FLASH_PREFILL"); h->use_tc_flash_prefill = (te == nullptr || std::atoi(te) != 0); }
  const auto& dev_prof = glimmer_hw::glimmer_device_profile();
  h->cascade_df2_enabled = 1;
  if (const char* ce = std::getenv("STRATA_GLIMMER_CASCADE_DF2")) {
    if (std::strcmp(ce, "0") == 0 || std::strcmp(ce, "off") == 0 ||
        std::strcmp(ce, "false") == 0 || std::strcmp(ce, "no") == 0) {
      h->cascade_df2_enabled = 0;
    } else {
      h->cascade_df2_enabled = 1;
    }
  }
  // Default 2 on >64-SM GPUs (RTX 3090/4090/5090) and 1 on <=64-SM GPUs (48-SM GB10);
  // set GLIMMER_HYPERFLASH_MAX_HOPS=1..4 to override explicitly.
  h->hyperflash_max_hops = glimmer_hf_policy::resolve_default_hyperflash_max_hops(
      dev_prof.effective_sms(),
      h->cascade_df2_enabled,
      strata_env_int("GLIMMER_HYPERFLASH_MAX_HOPS", 0, 0, 4));
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
  h->qsa4m_threshold   = GlimmerHandle::resolve_qsa4m_threshold_env();
#endif
  h->kv_mode           = GLIMMER_KV_FULL_VMM;
  h->kv_tier_commit_hash = 0ULL;
  h->hyperdrive_mode   = h->use_graphs ? GLIMMER_HYPERDRIVE_SAFE : GLIMMER_HYPERDRIVE_OFF;
  h->graph_hd_mode     = h->hyperdrive_mode;
  h->graph_kv_mode     = h->kv_mode;

  // H6: Preserve caller W4A4_MLP intent BEFORE clamping precision_mode to W4A16 on !has_sm12x_fp4_mma!
  h->requested_w4a4_mlp = (flags & GLIMMER_FLAG_NVFP4_W4A4_MLP) != 0u;
  const bool want_sm120_lt =
      dev_prof.has_sm12x_cublaslt_nvfp4 && h->requested_w4a4_mlp &&
      parse_env_bool("NEUTR_SM120_CUBLASLT_MLP", false);
  h->prefill_chunk_cap = glimmer_engine::resolve_prefill_chunk_cap(dev_prof, want_sm120_lt);
  h->df2_taps_cap = std::min<int32_t>(h->prefill_chunk_cap, GLIMMER_DFLASH_SLIDING_WINDOW);
  h->precision_mode = h->requested_w4a4_mlp
                          ? glimmer_tc::PrecisionMode::MODELOPT_MIXED
                          : glimmer_tc::PrecisionMode::W4A16;
  if (!dev_prof.has_sm12x_fp4_mma && h->precision_mode != glimmer_tc::PrecisionMode::W4A16) {
    h->precision_mode = glimmer_tc::PrecisionMode::W4A16;
  }
  h->act_quant_mode = (flags & GLIMMER_FLAG_DYNAMIC_A4_MLP)
                          ? glimmer_tc::ActQuantMode::DYNAMIC_PER_TOKEN
                          : glimmer_tc::ActQuantMode::STATIC_INPUT_SCALE;

  // Wave 10 / 0-KL LM-Head feature toggles (strict :8085 0.000000 KL defaults!)
  // On >64-SM, >26 GiB GPUs (RTX 5090 / datacenter), full 202K W2+P6R64 avoids FRSpec-32K OOV drops
  // on tool-call/code subwords (+206 tok/s on agentic tool calls, +21 tok/s on code), while keeping
  // GB10 (48-SM) and 24 GiB GPUs (RTX 3090/4090) on FRSpec-32K to preserve 65K-ctx VRAM headroom.
  size_t init_free_b = 0, init_total_b = 0;
  (void)cudaMemGetInfo(&init_free_b, &init_total_b);
  const bool is_small_vram_gpu = (init_total_b > 0 && init_total_b <= (26ULL << 30));
  const bool default_frspec_32k = (dev_prof.num_sms <= 64) || is_small_vram_gpu;
  h->use_fused_lmhead_argmax = parse_env_bool("NEUTR_FUSED_LMHEAD_ARGMAX", true);
  h->use_lmhead_0kl_turbo    = parse_env_bool("GLIMMER_LMHEAD_0KL_TURBO", true);
  h->use_lm0kl_frspec        = h->use_lmhead_0kl_turbo && parse_env_bool("NEUTR_DF2_FRSPEC_32K", default_frspec_32k);
  h->use_lm0kl_warppda       = h->use_lmhead_0kl_turbo && parse_env_bool("GLIMMER_LMHEAD_0KL_WARPPDA", true);
  h->use_lm0kl_online        = h->use_lmhead_0kl_turbo && parse_env_bool("GLIMMER_LMHEAD_0KL_ONLINE", true);
  // Wave 10.5b: Keep Stream-K strictly M==1 across decode/batch/multi (NEUTR_5090_STREAMK_MB disabled/no-op).
  h->use_5090_streamk_mb = false;
  if (dev_prof.has_sm12x_cublaslt_nvfp4) {
    h->use_sm120_cublaslt_mlp =
        h->requested_w4a4_mlp && parse_env_bool("NEUTR_SM120_CUBLASLT_MLP", false);
  }

  const char* eff_dflash_dir = ((flags & GLIMMER_FLAG_NO_DFLASH) == 0u && dflash_dir && dflash_dir[0] != '\0')
                                   ? dflash_dir
                                   : nullptr;

  if (glimmer_config_load_dir(model_dir, eff_dflash_dir, &h->cfg) != 0) {
    std::fprintf(stderr, "[glimmer] Failed loading config from %s\n", model_dir);
    delete h;
    return nullptr;
  }

  {
    int cur_dev = 0;
    (void)cudaGetDevice(&cur_dev);
    if (!h->sm_quota_partitioner.try_init_from_env(&h->stream, cur_dev)) {
      if (cudaStreamCreateWithFlags(&h->stream, cudaStreamNonBlocking) != cudaSuccess) {
        delete h;
        return nullptr;
      }
    } else if (h->sm_quota_partitioner.active) {
      // P1-7 / NEW-P2-4: Set non-sticky SM-quota override (`effective_sms()`) without mutating
      // physical hardware `num_sms` so chip-tier checks stay exact while persistent grids scale!
      const int32_t eff_sms = h->sm_quota_partitioner.effective_sms(
          glimmer_hw::glimmer_device_profile(cur_dev).num_sms);
      glimmer_hw::set_sm_quota_override(cur_dev, eff_sms);
    }
  }

  {
    int cur_dev = 0;
    (void)cudaGetDevice(&cur_dev);
    h->tp_dev0 = cur_dev;
    const neutr_kv_codec::CodecMode cmode =
        neutr_kv_codec::mode_from_int(h->runtime_cfg.kv_codec_mode);
    if (h->kv_codec.configure(
            cmode,
            h->runtime_cfg.kv_codec_green_ctx != 0,
            h->runtime_cfg.kv_codec_sms,
            cur_dev) != neutr_kv_codec::kOk) {
      std::fprintf(stderr, "[glimmer] Warning: KV codec init failed for mode=%d; falling back to off\n",
                   h->runtime_cfg.kv_codec_mode);
      (void)h->kv_codec.configure(neutr_kv_codec::CodecMode::OFF, false,
                                  h->runtime_cfg.kv_codec_sms, cur_dev);
    }
  }

  // Opt-in RTX 5090 (sm_120a) cuBLASLt NVFP4 MLP context (NEUTR_SM120_CUBLASLT_MLP=1; 0 B by default).
  if (h->use_sm120_cublaslt_mlp) {
    const cublasStatus_t lt_st = h->sm120_ctx.init(
        h->cfg.num_hidden_layers,
        h->prefill_chunk_cap,
        kHidden,
        kQDim,
        kInter,
        kVocab,
        /*max_lm_M=*/64,
        /*enable_attn=*/false,
        /*enable_lmhead=*/false,
        glimmer_cublaslt_nvfp4::resolve_sm120_workspace_bytes(),
        glimmer_cublaslt_nvfp4::kDefaultAttnStaticS2,
        /*pin_small_m_algo=*/true);
    if (lt_st == CUBLAS_STATUS_SUCCESS &&
        h->sm120_ctx.engine().has_core_mlp_plans(h->prefill_chunk_cap, false, false)) {
      h->scratch_vram_bytes += h->sm120_ctx.scratch_vram_bytes();
    } else {
      std::fprintf(stderr,
                   "[glimmer] Warning: sm_120a cuBLASLt MLP init incomplete (status=%d, plans=%zu); falling back to W4A16\n",
                   static_cast<int>(lt_st), h->sm120_ctx.engine().cached_plan_count());
      h->sm120_ctx.destroy();
      h->use_sm120_cublaslt_mlp = false;
    }
  }

  if (!dev_prof.has_sm12x_fp4_mma && h->requested_w4a4_mlp) {
    std::fprintf(stderr,
                 "[glimmer] Arch cc %d.%d lacks warp mma.sync.m16n8k64 NVFP4; auto-selecting W4A16 FP16-TC (strict 0.0 KL)\n",
                 dev_prof.major, dev_prof.minor);
  }

  // Always initialize certified NeuTR Spline Bank (~104 KiB VRAM, unsafe_excess_total == 0.0)
  if (h->spline_bank.init() != cudaSuccess) {
    std::fprintf(stderr, "[glimmer] Failed initializing NeuTR spline bank\n");
    delete h;
    return nullptr;
  }
  if (spline_pack != nullptr) {
    (void)build_ext_fast_splines(h, spline_pack);
  }

  const bool use_odirect = (flags & GLIMMER_FLAG_ODIRECT_LOAD) != 0u;
  glimmer::SafetensorsStore base_st;
  if (!base_st.open(model_dir, use_odirect)) {
    std::fprintf(stderr, "[glimmer] Failed opening safetensors in %s\n", model_dir);
    delete h;
    return nullptr;
  }

  std::vector<uint8_t> stg_w[4], stg_s[4];
  const bool want_dflash = (eff_dflash_dir != nullptr);

  // 1. Load embed_tokens (row-major Planar-8 NVFP4, shared zero-copy with DFlash-2!)
  {
    glimmer::Nvfp4TensorSpec emb_spec{};
    if (!base_st.find_nvfp4("model.language_model.embed_tokens", &emb_spec)) {
      std::fprintf(stderr, "[glimmer] Missing model.language_model.embed_tokens NVFP4 tensors\n");
      delete h;
      return nullptr;
    }
    const uint8_t* hw = acquire_tensor_bytes(base_st, *emb_spec.weight, stg_w[0]);
    const uint8_t* hs = acquire_tensor_bytes(base_st, *emb_spec.weight_scale, stg_s[0]);
    if (!hw || !hs ||
        glimmer_tc::upload_nvfp4_embed_table(
            hw, hs, emb_spec.scale_2, static_cast<int32_t>(emb_spec.rows),
            static_cast<int32_t>(emb_spec.cols), &h->embed_tokens, h->stream) != cudaSuccess) {
      std::fprintf(stderr, "[glimmer] Failed uploading embed_tokens\n");
      delete h;
      return nullptr;
    }
    h->weight_vram_bytes += h->embed_tokens.total_bytes();
  }

  const bool use_sm86_s4 = glimmer_tc::sm86_stride4_enabled();
  // 2. Load lm_head (Full 202K Planar-P6 ONLY — ZERO duplicate planar copy, saves 721.4 + 227.5 MiB on :8085!)
  //    DFlash-2 builds Full-Vocab W2-202K directly from Planar-P6 `h->lm_head` + P6-Rescore-64!
  {
    glimmer::Nvfp4TensorSpec lm_spec{};
    if (!base_st.find_nvfp4("lm_head", &lm_spec)) {
      std::fprintf(stderr, "[glimmer] Missing lm_head NVFP4 tensors\n");
      delete h;
      return nullptr;
    }
    const uint8_t* hw = acquire_tensor_bytes(base_st, *lm_spec.weight, stg_w[0]);
    const uint8_t* hs = acquire_tensor_bytes(base_st, *lm_spec.weight_scale, stg_s[0]);
    if (!hw || !hs ||
        glimmer_tc::repack_single_nvfp4(
            hw, hs, static_cast<int32_t>(lm_spec.rows), static_cast<int32_t>(lm_spec.cols),
            lm_spec.scale_2, 0.0f, /*allow_p6=*/true, /*is_w4a4=*/false,
            &h->lm_head, h->stream, use_sm86_s4) != cudaSuccess) {
      std::fprintf(stderr, "[glimmer] Failed repacking lm_head\n");
      delete h;
      return nullptr;
    }
    h->weight_vram_bytes += h->lm_head.total_bytes();
    if (want_dflash) {
      if (!build_df2_frspec_32k_for_handle(h, dev_prof.num_sms)) {
        (void)build_df2_w2_shortlist_for_handle(h);
      }
    }
  }

  // 3. Load all 209 BF16 RMSNorm weights into one contiguous GPU arena
  {
    const int32_t n_norms = h->cfg.num_hidden_layers * 4 + 1;
    const size_t norm_elems = static_cast<size_t>(kHidden);
    const size_t arena_bytes = static_cast<size_t>(n_norms) * norm_elems * sizeof(__nv_bfloat16);
    std::vector<uint16_t> h_norms(static_cast<size_t>(n_norms) * norm_elems, 0u);

    auto load_bf16_norm = [&](const std::string& key, int32_t slot) -> bool {
      const glimmer::StTensorView* tv = base_st.find(key);
      if (!tv || tv->dtype != glimmer::StDType::BF16 || tv->numel() != kHidden) {
        std::fprintf(stderr, "[glimmer] Missing/invalid BF16 norm tensor: %s\n", key.c_str());
        return false;
      }
      return base_st.read_tensor(*tv, h_norms.data() + static_cast<size_t>(slot) * norm_elems,
                                 norm_elems * sizeof(uint16_t));
    };

    for (int32_t il = 0; il < h->cfg.num_hidden_layers; ++il) {
      const std::string p = "model.language_model.layers." + std::to_string(il) + ".";
      if (!load_bf16_norm(p + "input_layernorm.weight",            il * 4 + 0) ||
          !load_bf16_norm(p + "post_attention_layernorm.weight",   il * 4 + 1) ||
          !load_bf16_norm(p + "pre_feedforward_layernorm.weight",  il * 4 + 2) ||
          !load_bf16_norm(p + "post_feedforward_layernorm.weight", il * 4 + 3)) {
        delete h;
        return nullptr;
      }
    }
    if (!load_bf16_norm("model.language_model.norm.weight", h->cfg.num_hidden_layers * 4)) {
      delete h;
      return nullptr;
    }

    if (cudaMalloc(&h->d_norms_arena, arena_bytes) != cudaSuccess ||
        cudaMemcpyAsync(h->d_norms_arena, h_norms.data(), arena_bytes,
                        cudaMemcpyHostToDevice, h->stream) != cudaSuccess) {
      delete h;
      return nullptr;
    }
    h->weight_vram_bytes += arena_bytes;
    for (int32_t il = 0; il < h->cfg.num_hidden_layers; ++il) {
      h->layers[il].d_input_ln_w     = h->d_norms_arena + static_cast<size_t>(il * 4 + 0) * norm_elems;
      h->layers[il].d_post_attn_ln_w = h->d_norms_arena + static_cast<size_t>(il * 4 + 1) * norm_elems;
      h->layers[il].d_pre_ffn_ln_w   = h->d_norms_arena + static_cast<size_t>(il * 4 + 2) * norm_elems;
      h->layers[il].d_post_ffn_ln_w  = h->d_norms_arena + static_cast<size_t>(il * 4 + 3) * norm_elems;
    }
    h->d_final_norm_w = h->d_norms_arena + static_cast<size_t>(h->cfg.num_hidden_layers * 4) * norm_elems;
  }

  // 4. Load & Planar-P6 Repack All 52 Dense Layers
  for (int32_t il = 0; il < h->cfg.num_hidden_layers; ++il) {
    const std::string p = "model.language_model.layers." + std::to_string(il) + ".";
    auto& L = h->layers[il];

    glimmer::Nvfp4TensorSpec q_sp{}, k_sp{}, v_sp{}, g_sp{};
    if (!base_st.find_nvfp4(p + "self_attn.q_proj", &q_sp) ||
        !base_st.find_nvfp4(p + "self_attn.k_proj", &k_sp) ||
        !base_st.find_nvfp4(p + "self_attn.v_proj", &v_sp) ||
        !base_st.find_nvfp4(p + "self_attn.gate_proj", &g_sp)) {
      std::fprintf(stderr, "[glimmer] Missing attn NVFP4 tensors on layer %d\n", il);
      delete h;
      return nullptr;
    }
    glimmer_tc::HostNvfp4Segment q_seg{
        acquire_tensor_bytes(base_st, *q_sp.weight, stg_w[0]),
        acquire_tensor_bytes(base_st, *q_sp.weight_scale, stg_s[0]),
        static_cast<int32_t>(q_sp.rows), q_sp.scale_2, 0.0f};
    glimmer_tc::HostNvfp4Segment k_seg{
        acquire_tensor_bytes(base_st, *k_sp.weight, stg_w[1]),
        acquire_tensor_bytes(base_st, *k_sp.weight_scale, stg_s[1]),
        static_cast<int32_t>(k_sp.rows), k_sp.scale_2, 0.0f};
    glimmer_tc::HostNvfp4Segment v_seg{
        acquire_tensor_bytes(base_st, *v_sp.weight, stg_w[2]),
        acquire_tensor_bytes(base_st, *v_sp.weight_scale, stg_s[2]),
        static_cast<int32_t>(v_sp.rows), v_sp.scale_2, 0.0f};
    glimmer_tc::HostNvfp4Segment g_seg{
        acquire_tensor_bytes(base_st, *g_sp.weight, stg_w[3]),
        acquire_tensor_bytes(base_st, *g_sp.weight_scale, stg_s[3]),
        static_cast<int32_t>(g_sp.rows), g_sp.scale_2, 0.0f};
    if (glimmer_tc::repack_qkv_gate_slab(q_seg, k_seg, v_seg, g_seg, kHidden,
                                         /*allow_p6=*/true, &L.W_qkvg, h->stream, use_sm86_s4) != cudaSuccess) {
      delete h;
      return nullptr;
    }

    glimmer::Nvfp4TensorSpec o_sp{};
    if (!base_st.find_nvfp4(p + "self_attn.o_proj", &o_sp)) { delete h; return nullptr; }
    const uint8_t* ow = acquire_tensor_bytes(base_st, *o_sp.weight, stg_w[0]);
    const uint8_t* os = acquire_tensor_bytes(base_st, *o_sp.weight_scale, stg_s[0]);
    if (glimmer_tc::repack_single_nvfp4(
            ow, os, static_cast<int32_t>(o_sp.rows), static_cast<int32_t>(o_sp.cols),
            o_sp.scale_2, 0.0f, /*allow_p6=*/true, /*is_w4a4=*/false,
            &L.W_o, h->stream, use_sm86_s4) != cudaSuccess) {
      delete h;
      return nullptr;
    }

    glimmer::Nvfp4TensorSpec mg_sp{}, mu_sp{};
    if (!base_st.find_nvfp4(p + "mlp.gate_proj", &mg_sp) ||
        !base_st.find_nvfp4(p + "mlp.up_proj", &mu_sp)) {
      delete h;
      return nullptr;
    }
    glimmer_tc::HostNvfp4Segment mg_seg{
        acquire_tensor_bytes(base_st, *mg_sp.weight, stg_w[0]),
        acquire_tensor_bytes(base_st, *mg_sp.weight_scale, stg_s[0]),
        static_cast<int32_t>(mg_sp.rows), mg_sp.scale_2, mg_sp.act_scale};
    glimmer_tc::HostNvfp4Segment mu_seg{
        acquire_tensor_bytes(base_st, *mu_sp.weight, stg_w[1]),
        acquire_tensor_bytes(base_st, *mu_sp.weight_scale, stg_s[1]),
        static_cast<int32_t>(mu_sp.rows), mu_sp.scale_2, mu_sp.act_scale};
    if (glimmer_tc::repack_gate_up_slab(mg_seg, mu_seg, kHidden,
                                        /*allow_p6=*/true, &L.W_gateup, h->stream, use_sm86_s4) != cudaSuccess) {
      delete h;
      return nullptr;
    }
    L.gateup_input_scale = mg_sp.has_input_scale ? mg_sp.act_scale : 0.0f;
    if (h->use_sm120_cublaslt_mlp) {
      if (h->sm120_ctx.prepare_layer_gateup_from_planar(
              il, L.W_gateup.q_tiles, L.W_gateup.s_tiles, L.W_gateup.N, L.W_gateup.K,
              L.W_gateup.is_p6, L.W_gateup.p6_base_off,
              L.W_gateup.seg_desc.num_segments, L.W_gateup.seg_desc.seg_end, L.W_gateup.seg_desc.seg_s2,
              h->stream, L.gateup_input_scale) != cudaSuccess) {
        delete h;
        return nullptr;
      }
      h->weight_vram_bytes += h->sm120_ctx.layer(il).W_gateup.total_bytes();
    }

    glimmer::Nvfp4TensorSpec md_sp{};
    if (!base_st.find_nvfp4(p + "mlp.down_proj", &md_sp)) { delete h; return nullptr; }
    const uint8_t* dw = acquire_tensor_bytes(base_st, *md_sp.weight, stg_w[0]);
    const uint8_t* ds = acquire_tensor_bytes(base_st, *md_sp.weight_scale, stg_s[0]);
    if (glimmer_tc::repack_single_nvfp4(
            dw, ds, static_cast<int32_t>(md_sp.rows), static_cast<int32_t>(md_sp.cols),
            md_sp.scale_2, md_sp.act_scale, /*allow_p6=*/true, /*is_w4a4=*/true,
            &L.W_down, h->stream, use_sm86_s4) != cudaSuccess) {
      delete h;
      return nullptr;
    }
    L.down_input_scale = md_sp.has_input_scale ? md_sp.act_scale : 0.0f;
    if (h->use_sm120_cublaslt_mlp) {
      if (h->sm120_ctx.prepare_layer_down_from_planar(
              il, L.W_down.q_tiles, L.W_down.s_tiles, L.W_down.N, L.W_down.K,
              L.W_down.is_p6, L.W_down.p6_base_off,
              L.W_down.uniform_scale_2, h->stream, L.down_input_scale) != cudaSuccess) {
        delete h;
        return nullptr;
      }
      h->weight_vram_bytes += h->sm120_ctx.layer(il).W_down.total_bytes();
    }

    h->weight_vram_bytes +=
        L.W_qkvg.total_bytes() + L.W_o.total_bytes() +
        L.W_gateup.total_bytes() + L.W_down.total_bytes();
  }

  base_st.evict_page_cache();
  base_st.close();
  for (int i = 0; i < 4; ++i) { stg_w[i].clear(); stg_w[i].shrink_to_fit(); stg_s[i].clear(); stg_s[i].shrink_to_fit(); }

  // 5. Initialize Hybrid KV Cache (P0-6 env-configurable VMM limits!) + TMA/Tree/Batch Workspaces
  {
    size_t free_b_kv = 0, total_b_kv = 0;
    if (cudaMemGetInfo(&free_b_kv, &total_b_kv) == cudaSuccess) {
      h->device_total_vram_bytes = total_b_kv;
    } else {
      (void)cudaGetLastError();
    }
    const bool small_vram_gpu = h->is_small_vram_gpu();
    uint64_t vmm_max_mib = small_vram_gpu ? 4096ULL : 49152ULL;  // 4 GiB cap on <=24 GiB; 48 GiB otherwise
    if (const char* ev = std::getenv("STRATA_VMM_KV_MAX_MIB")) {
      const long long v = std::atoll(ev);
      if (v >= 512) vmm_max_mib = static_cast<uint64_t>(v);
    }
    uint64_t vmm_warm_mib = small_vram_gpu ? 128ULL : 512ULL;  // Trim warm handle cache on <=24 GiB GPUs
    if (const char* ev = std::getenv("STRATA_VMM_KV_WARM_MIB")) {
      const long long v = std::atoll(ev);
      if (v >= 16) vmm_warm_mib = static_cast<uint64_t>(v);
    }

    glimmer_attn::GlimmerKVConfig kvc{};
    kvc.max_slots            = h->max_slots;
    kvc.max_global_ctx       = h->max_ctx;
    kvc.global_mode          = (flags & GLIMMER_FLAG_NVFP4_GLOBAL_KV)
                                   ? glimmer_attn::GlobalKVMode::NVFP4_UNIT
                                   : glimmer_attn::GlobalKVMode::BF16_DEBUG;
    kvc.use_vmm              = (flags & GLIMMER_FLAG_VMM_KV) != 0u;
    kvc.vmm_max_bytes        = vmm_max_mib << 20;
    kvc.vmm_warm_cache_bytes = vmm_warm_mib << 20;
    kvc.num_swa_layers       = kNumSwaLayers;
    kvc.num_global_layers    = kNumGlobLayers;
    if (!h->kv.init(kvc) || !h->attn_ws.init(std::max<int32_t>(h->max_slots, 32), h->prefill_chunk_cap)) {
      std::fprintf(stderr, "[glimmer] Failed initializing Hybrid KV cache\n");
      delete h;
      return nullptr;
    }
    const size_t swa_stage_bytes =
        static_cast<size_t>(kNumSwaLayers) * kMaxBatchSpecTokens * sizeof(glimmer_attn::BF16TokenKV);
    if (cudaMalloc(&h->d_spec_swa_stage, swa_stage_bytes) != cudaSuccess ||
        glimmer_tma::alloc_w4a16_workspace(64, kInter, &h->tma_f16_ws) != cudaSuccess ||
        !h->tree_desc.init(/*cap_tokens=*/64, /*cap_tiles=*/128, /*cap_split_tokens=*/64,
                           /*cap_split_part_slots=*/1024, /*cap_splits_per_seq=*/16) ||
        !h->tree_attn_ws.init(/*cap_tokens=*/64, /*cap_split_part_slots=*/1024) ||
        !h->batch_desc.init(/*cap_tokens=*/kMaxBatchSpecTokens, /*cap_tiles=*/1024,
                            /*cap_split_tokens=*/kMaxBatchSpecTokens,
                            /*cap_split_part_slots=*/8192, /*cap_splits_per_seq=*/16) ||
        !h->batch_attn_ws.init(/*cap_tokens=*/kMaxBatchSpecTokens, /*cap_split_part_slots=*/8192)) {
      std::fprintf(stderr, "[glimmer] Failed allocating Wave 4/5 TMA/Tree/Batch workspaces\n");
      delete h;
      return nullptr;
    }
    h->scratch_vram_bytes += swa_stage_bytes + static_cast<size_t>(h->tma_f16_ws.cap_elems) * sizeof(__half);
  }

  // 6. Allocate Pre-Sized Activation & Scratch Arena (`kPrefillChunk = 1024`, `kMaxBatchSpecTokens = 512`)
  {
    auto alloc_sc = [&](auto*& ptr, size_t nbytes) -> bool {
      if (cudaMalloc(&ptr, nbytes) != cudaSuccess) return false;
      h->scratch_vram_bytes += nbytes;
      return true;
    };
    const size_t M_ch = static_cast<size_t>(h->prefill_chunk_cap);
    if (!alloc_sc(h->d_pos0_scalar, sizeof(int32_t)) ||
        !alloc_sc(h->d_slot_ids_batch, static_cast<size_t>(kMaxSlots) * sizeof(int32_t)) ||
        !alloc_sc(h->d_pos_ids_batch, static_cast<size_t>(kMaxSlots) * sizeof(int32_t)) ||
        !alloc_sc(h->d_batch_sample_descs, static_cast<size_t>(kBatchLogitsRows) * sizeof(BatchRowSampleDesc)) ||
        !alloc_sc(h->d_emitted_masked, static_cast<size_t>(glimmer::kSpecTree64Nodes) * sizeof(int32_t)) ||
        !alloc_sc(h->d_sam_seed_stage, static_cast<size_t>(glimmer_hf_policy::kSamSeedStageTokens) * sizeof(int32_t)) ||
        !alloc_sc(h->d_slot_last_hidden, static_cast<size_t>(h->max_slots) * kHidden * sizeof(__nv_bfloat16)) ||
        !alloc_sc(h->d_tok_ids, M_ch * sizeof(int32_t)) ||
        !alloc_sc(h->d_h, M_ch * kHidden * sizeof(__nv_bfloat16)) ||
        !alloc_sc(h->d_x_norm, M_ch * kHidden * sizeof(__nv_bfloat16)) ||
        !alloc_sc(h->d_qkvg, M_ch * kQkvGateDim * sizeof(__nv_bfloat16)) ||
        !alloc_sc(h->d_q_rot, M_ch * kQDim * sizeof(__nv_bfloat16)) ||
        !alloc_sc(h->d_attn_out, M_ch * kQDim * sizeof(__nv_bfloat16)) ||
        !alloc_sc(h->d_sub_out, M_ch * kHidden * sizeof(__nv_bfloat16)) ||
        !alloc_sc(h->d_mlp_act_bf16, M_ch * kInter * sizeof(__nv_bfloat16)) ||
        !alloc_sc(h->d_prefill_f16, M_ch * kHidden * sizeof(__half)) ||
        !alloc_sc(h->d_logits, static_cast<size_t>(kBatchLogitsRows) * kVocab * sizeof(float)) ||
        !alloc_sc(h->d_argmax_ids, static_cast<size_t>(kMaxBatchSpecTokens) * sizeof(int32_t)) ||
        !alloc_sc(h->d_argmax_vals, static_cast<size_t>(kMaxBatchSpecTokens) * sizeof(float)) ||
        glimmer_tc::alloc_nvfp4_act(h->prefill_chunk_cap, kHidden, &h->act_h_nv) != cudaSuccess ||
        glimmer_tc::alloc_nvfp4_act(h->prefill_chunk_cap, kInter, &h->act_i_nv) != cudaSuccess ||
        glimmer_tc::alloc_lm_head_workspace(kMaxBatchSpecTokens, kVocab, 1, &h->lm_ws) != cudaSuccess) {
      std::fprintf(stderr, "[glimmer] OOM allocating activation scratch arena\n");
      delete h;
      return nullptr;
    }
    if (h->precision_mode == glimmer_tc::PrecisionMode::W4A16 ||
        h->use_sm120_cublaslt_mlp) {
      if (!h->ensure_w4a16_mlp_scratch()) { delete h; return nullptr; }
    }
    h->slot_last_hidden_valid.assign(static_cast<size_t>(h->max_slots), 0u);
    h->slot_last_hidden_seq_len.assign(static_cast<size_t>(h->max_slots), 0);
    h->slot_last_argmax_tok.assign(static_cast<size_t>(h->max_slots), -1);

    // Wave 10 / 10.5 Pre-Allocated Graph-Safe Workspaces (single-GPU; 0 B in TP mode!)
    if (glimmer_lmhead_fused::alloc_workspace(&h->fused_lm_ws, 64, kHidden, 512, dev_prof.device_id) != cudaSuccess) {
      std::fprintf(stderr, "[glimmer] OOM allocating Wave 10 fused LM-Head argmax workspace\n");
      delete h;
      return nullptr;
    }
    h->scratch_vram_bytes +=
        static_cast<size_t>(h->fused_lm_ws.max_v_blocks) * static_cast<size_t>(h->fused_lm_ws.max_M) *
            5ull * sizeof(glimmer_lmhead_fused::ValIdx) +
        static_cast<size_t>(h->fused_lm_ws.max_M) * static_cast<size_t>(h->fused_lm_ws.max_K) * sizeof(__half);

    const int32_t eff_sms_ws = h->sm_quota_partitioner.effective_sms(dev_prof.num_sms);
    // Strict 0.000000 KL LM-Head Workspaces (< 1 MiB combined; 0B idle target weight copy!)
    if (h->use_lm0kl_online) {
      if (h->lm0kl_online.init(64, kHidden, eff_sms_ws) == cudaSuccess) {
        h->scratch_vram_bytes +=
            glimmer_lmhead_0kl::kOnlineVerifyMaxBytes +
            static_cast<size_t>(h->lm0kl_online.max_M) * static_cast<size_t>(kHidden) * sizeof(__half) +
            static_cast<size_t>(h->lm0kl_online.max_M) * sizeof(float);
      } else {
        (void)cudaGetLastError();
        h->lm0kl_online.destroy();
      }
    }
    if (h->use_lm0kl_warppda) {
      if (h->lm0kl_warppda.init(eff_sms_ws) == cudaSuccess) {
        h->scratch_vram_bytes += h->lm0kl_warppda.vram_bytes();
      } else {
        (void)cudaGetLastError();
        h->lm0kl_warppda.destroy();
      }
    }
    if (h->runtime_cfg.hyperlmhead_zero_mat || h->runtime_cfg.hyperlmhead_tierb) {
      if (h->hyperlm_ws.init(kHidden, eff_sms_ws) != cudaSuccess) {
        (void)cudaGetLastError();
        h->hyperlm_ws.destroy();
      }
    }

  }

  // 7. Initialize Wave 4-N5 Grace 20-Core NVLink-C2C / PCIe Coherent Arena + GPU N-Gram / SAM Pool
  {
    int dev_id = 0;
    (void)cudaGetDevice(&dev_id);
    (void)h->grace_arena.init(dev_id);
    h->grace_mbox_poll_enabled =
        h->grace_arena.initialized && !parse_env_bool("NEUTR_DISABLE_GRACE_POLL", false);
  }
  if (h->use_sam) {
    glimmer::GlimmerNgramSamConfig scfg{};
    scfg.max_draft_k    = 15;
    scfg.min_hit_bypass = 6;
    scfg.min_match_len  = 4;
    if (h->sam_pool.init(h->max_slots + 1, scfg, h->stream, h->max_slots) == cudaSuccess) {
      h->sam_pool.set_sm_quota_partitioner(&h->sm_quota_partitioner);
      h->sam_ready         = true;
      h->sam_shared_slot   = h->max_slots;
      h->sam_shared_seeded = false;
    }
    // Event-guarded 4-slot host-pinned bounce ring (128 KiB host, 0 B VRAM) so
    // glimmer_sam_seed is 100% lifetime-safe for pinned C ABI callers with zero stream sync!
    if (cudaHostAlloc(
            &h->h_sam_seed_pinned,
            static_cast<size_t>(glimmer_hf_policy::kSamSeedPinnedRingSlots) *
                static_cast<size_t>(glimmer_hf_policy::kSamSeedStageTokens) * sizeof(int32_t),
            cudaHostAllocDefault) == cudaSuccess) {
      bool ev_ok = true;
      for (int32_t i = 0; i < glimmer_hf_policy::kSamSeedPinnedRingSlots; ++i) {
        h->sam_seed_ring_armed[i] = false;
        if (cudaEventCreateWithFlags(&h->ev_sam_seed_h2d[i], cudaEventDisableTiming) != cudaSuccess) {
          ev_ok = false;
          break;
        }
      }
      if (!ev_ok) {
        for (int32_t i = 0; i < glimmer_hf_policy::kSamSeedPinnedRingSlots; ++i) {
          if (h->ev_sam_seed_h2d[i]) { (void)cudaEventDestroy(h->ev_sam_seed_h2d[i]); h->ev_sam_seed_h2d[i] = nullptr; }
        }
        (void)cudaFreeHost(h->h_sam_seed_pinned);
        h->h_sam_seed_pinned = nullptr;
        (void)cudaGetLastError();
      }
    } else {
      h->h_sam_seed_pinned = nullptr;
      (void)cudaGetLastError();
    }
  }

  // 8. Load Optional 5-Layer DFlash-2 Assistant (`W4A16_FP16_TC + W2`)
  //    AND wire Conditional CUDA 13.0 WHILE+IF SpecDevLoop Runner + Grace C2C + Shared SAM + s_ctx!
  if (want_dflash) {
    // Allocate >= 2 DFlash batch slots so max_m_scratch >= 32 (CascadeDF2 Tree-32 zero-dynamic-alloc!)
    const int32_t df2_slots = std::max<int32_t>(h->max_slots, 2);
    if (h->dflash.load_from_dir(eff_dflash_dir, df2_slots,
                                resolve_df2_conv_mode(),
                                resolve_df2_gemm_mode(),
                                kVocab, h->stream)) {
      h->has_dflash = true;
      h->cfg.dflash.enabled = 1;
      (void)h->dflash.ensure_prefill_capacity(h->prefill_chunk_cap);

      if (!h->lm0kl_frspec_ready && h->df2_w2_head.q == nullptr) {
        if (!build_df2_frspec_32k_for_handle(h, dev_prof.num_sms)) {
          (void)build_df2_w2_shortlist_for_handle(h);
        }
      }

      h->df2_ext_embed.format      = glimmer::EmbedFormat::NVFP4_PLANAR;
      h->df2_ext_embed.nv_q        = h->embed_tokens.q_plane;
      h->df2_ext_embed.nv_sc       = h->embed_tokens.s_plane;
      h->df2_ext_embed.nv_s2       = h->embed_tokens.scale_2;
      h->df2_ext_embed.vocab_size  = h->embed_tokens.V;
      h->df2_ext_embed.hidden_size = h->embed_tokens.K;

      h->df2_ext_lm_head.nv_q       = nullptr;
      h->df2_ext_lm_head.nv_sc      = nullptr;
      h->df2_ext_lm_head.nv_s2      = h->lm_head.uniform_scale_2;
      h->df2_ext_lm_head.full_vocab = kVocab;
      h->df2_ext_lm_head.nv_p6      = &h->lm_head;
      h->df2_ext_lm_head.frspec     = nullptr;
      if (h->lm0kl_frspec_ready) {
        h->df2_ext_lm_head.format    = glimmer::LMHeadFormat::FRSPEC_NVFP4;
        h->df2_ext_lm_head.frspec    = &h->lm0kl_frspec;
        h->df2_ext_lm_head.rescore_k = 0;
      } else if (h->df2_w2_head.q != nullptr) {
        h->df2_ext_lm_head.format    = glimmer::LMHeadFormat::W2_SHORTLIST;
        h->df2_ext_lm_head.w2        = h->df2_w2_head;
        h->df2_ext_lm_head.rescore_k = (h->df2_w2_head.vmap != nullptr) ? 32 : 64;
      } else {
        h->df2_ext_lm_head.format    = glimmer::LMHeadFormat::NVFP4_PLANAR;
        h->df2_ext_lm_head.rescore_k = 0;
      }

      auto alloc_df = [&](auto*& ptr, size_t nbytes) -> bool {
        if (cudaMalloc(&ptr, nbytes) != cudaSuccess) return false;
        h->scratch_vram_bytes += nbytes;
        return true;
      };
      if (!alloc_df(h->d_df2_taps, static_cast<size_t>(h->df2_taps_cap) * kDFlashTaps * kHidden * sizeof(float)) ||
          !alloc_df(h->d_ar_tap_ring, static_cast<size_t>(kMaxSpecBlock) * kDFlashTaps * kHidden * sizeof(float)) ||
          !alloc_df(h->d_df2_draft_out, static_cast<size_t>(kMaxSlots) * kMaxSpecBlock * sizeof(int32_t)) ||
          !alloc_df(h->d_df2_draft_len, static_cast<size_t>(kMaxSlots) * sizeof(int32_t)) ||
          !alloc_df(h->d_df2_anchor_dev, static_cast<size_t>(kMaxSlots) * sizeof(int32_t)) ||
          !alloc_df(h->d_df2_pos0_dev, static_cast<size_t>(kMaxSlots) * sizeof(int32_t)) ||
          !alloc_df(h->d_spec_emitted, static_cast<size_t>(kMaxSlots) * kMaxSpecBlock * sizeof(int32_t)) ||
          !alloc_df(h->d_spec_n_accepted, static_cast<size_t>(kMaxSlots) * sizeof(int32_t)) ||
          !alloc_df(h->d_spec_n_commit, static_cast<size_t>(kMaxSlots) * sizeof(int32_t)) ||
          !alloc_df(h->d_spec_next_anchor, static_cast<size_t>(kMaxSlots) * sizeof(int32_t)) ||
          !alloc_df(h->d_inj_src_row, static_cast<size_t>(kMaxBatchSpecTokens) * sizeof(int32_t)) ||
          !alloc_df(h->d_inj_slot_id, static_cast<size_t>(kMaxBatchSpecTokens) * sizeof(int32_t)) ||
          !alloc_df(h->d_inj_pos, static_cast<size_t>(kMaxBatchSpecTokens) * sizeof(int32_t)) ||
          !alloc_df(h->d_inj_new_kv_len, static_cast<size_t>(kMaxSlots) * sizeof(int32_t)) ||
          h->spec_state.init(std::min<int32_t>(h->max_slots, glimmer::kSpecMaxBatch),
                             /*max_gen_tokens=*/512, /*alloc_logits_v=*/0, h->stream) != cudaSuccess) {
        delete h;
        return nullptr;
      }
      h->spec_state.set_sm_quota_partitioner(&h->sm_quota_partitioner);
      for (int32_t s = 0; s < h->max_slots; ++s) {
        h->dflash.reset_kv(s, h->stream);
      }

      glimmer::GlimmerDefaultDFlashDraftFn draft_fn{};
      draft_fn.dflash     = &h->dflash;
      draft_fn.tok_embd   = h->df2_ext_embed;
      draft_fn.lm_head    = h->df2_ext_lm_head;
      draft_fn.spline_tbl = h->df2_spline_tbl;

      h->spec_runner = std::make_unique<GlimmerDevLoopRunnerT>(
          &h->spec_state,
          h->sam_ready ? &h->sam_pool : nullptr,
          GlimmerBaseVerifyCallback{h},
          GlimmerBaseInjectCallback{h},
          draft_fn);
      if (h->grace_arena.initialized) {
        const bool enable_grace_mbox_poll = h->grace_mbox_poll_enabled;
        h->spec_runner->set_grace_hooks(
            enable_grace_mbox_poll ? h->grace_arena.d_mailbox : nullptr,
            h->grace_arena.d_cancel);
      }
      if (h->sam_ready && h->sam_shared_slot >= 0) {
        h->spec_runner->set_sam_shared_slot(h->sam_pool.slot_state_dev_ptr(h->sam_shared_slot));
      }
      (void)h->spec_runner->init_async_ctx_stream();
      // Wave 9 Track 1: Initialize B5-1 online drafter head + D6-3 + Tree64 workspace (~2.0 MiB)
      if (h->wave9_online.init(glimmer_wave9::kTree64Nodes, 32, 0x5B51BEEF2026ULL, h->stream)) {
        h->wave9_online.attach_to_spec_state(h->spec_state, nullptr);
      }
    } else {
      std::fprintf(stderr, "[glimmer] Warning: DFlash-2 failed to load from %s (continuing without)\n",
                   eff_dflash_dir);
      h->cfg.dflash.enabled = 0;
    }
  }

  // 9. Index 50L ViT-G/14 Vision Encoder (ZERO idle VRAM unless GLIMMER_FLAG_EAGER_VIT!)
  if ((flags & GLIMMER_FLAG_NO_VIT) == 0u && h->cfg.has_vision_tower) {
    if (h->vit.init_index(model_dir, /*dynamic=*/true)) {
      h->has_vit = true;
      if ((flags & GLIMMER_FLAG_EAGER_VIT) != 0u) {
        (void)h->vit.stage_all_once();
      }
    }
  }

  // P1-3: Pre-map VMM page 0 on slots 0..7 (<=2 on <=26 GiB GPUs, configurable via STRATA_VMM_PREWARM_SLOTS)
  // BEFORE any CUDA Graph capture!
  // Eliminates synchronous cuMemCreate/cuMemMap/cudaDeviceSynchronize stalls on concurrent B=2..8 bursts.
  {
    int32_t prewarm_req = 8;
    if (const char* ev = std::getenv("STRATA_VMM_PREWARM_SLOTS")) {
      const int v = std::atoi(ev);
      if (v >= 1) prewarm_req = v;
    } else {
      size_t free_b = 0, total_b = 0;
      if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        if (total_b <= (26ULL << 30)) prewarm_req = 2;
      } else {
        (void)cudaGetLastError();
      }
    }
    h->vmm_prewarm_slots = std::max<int32_t>(1, std::min<int32_t>(h->max_slots, prewarm_req));
    for (int32_t ws = 0; ws < h->vmm_prewarm_slots; ++ws) {
      if (!h->kv.ensure_slot_capacity(ws, 16, h->stream)) {
        if (ws == 0) { delete h; return nullptr; }
        h->vmm_prewarm_slots = ws;
        break;
      }
    }
  }
  prewarm_tma_optin_smem();
  h->init_wave8_core(dev_prof.device_id, /*is_tp_mode=*/false);
  // Configure hardware L2 persisting cache window on large-L2 GPUs.
  // On 96 MiB L2 RTX 5090 (sm_120a), locking 48 MiB exclusively for Global NoPE KV
  // starves the 78 MiB active SWA KV + streaming weights; cap default persist budget
  // at 16 MiB (leaving 80 MiB unreserved!). Explicit NEUTR_L2_PERSIST_MB overrides.
  size_t l2_pin_bytes = 0;
  size_t l2_hw_limit_bytes = 0;
  const char* ev_l2_persist_mb = std::getenv("NEUTR_L2_PERSIST_MB");
  const bool explicit_l2_persist_env = (ev_l2_persist_mb != nullptr && ev_l2_persist_mb[0] != '\0');
  if (!explicit_l2_persist_env &&
      dev_prof.sm_arch_tag == 120 &&
      dev_prof.l2_persist_enabled &&
      dev_prof.persisting_l2_max_bytes > 0 &&
      dev_prof.l2_cache_bytes >= (64ULL << 20) &&
      dev_prof.l2_cache_bytes < (100ULL << 20) &&
      h->kv.global_base_bytes() != nullptr &&
      h->kv.global_slot_stride_bytes() > 0) {
    static const int32_t env_5090_l2_pin_mb = []() -> int32_t {
      const char* ev = std::getenv("NEUTR_5090_L2_PIN_MB");
      if (ev == nullptr || ev[0] == '\0') return 16;
      return std::max<int32_t>(0, std::min<int32_t>(std::atoi(ev), 48));
    }();
    const size_t target_persist =
        std::min<size_t>(dev_prof.persisting_l2_max_bytes, static_cast<size_t>(env_5090_l2_pin_mb) << 20);
    const size_t max_win =
        (dev_prof.access_policy_max_window > 0) ? dev_prof.access_policy_max_window : target_persist;
    const size_t win_bytes =
        std::min<size_t>({h->kv.global_slot_stride_bytes(), target_persist, max_win});
    if (target_persist > 0 && win_bytes > 0 &&
        cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, target_persist) == cudaSuccess) {
      cudaStreamAttrValue attr{};
      attr.accessPolicyWindow.base_ptr  = h->kv.global_base_bytes();
      attr.accessPolicyWindow.num_bytes = win_bytes;
      attr.accessPolicyWindow.hitRatio  = 1.0f;
      attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
      attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;
      if (cudaStreamSetAttribute(h->stream, cudaStreamAttributeAccessPolicyWindow, &attr) == cudaSuccess) {
        l2_pin_bytes      = win_bytes;
        l2_hw_limit_bytes = target_persist;
      } else {
        (void)cudaGetLastError();
      }
    } else {
      (void)cudaGetLastError();
    }
  } else {
    l2_pin_bytes = dev_prof.apply_l2_persistence_window(
        h->stream,
        h->kv.global_base_bytes(),
        h->kv.global_slot_stride_bytes(),
        /*hit_ratio=*/1.0f);
    if (l2_pin_bytes > 0) {
      l2_hw_limit_bytes = dev_prof.recommended_l2_persist_bytes();
    }
  }
  if (l2_pin_bytes > 0) {
    // P0-3: Preserve glimmer_create Global NoPE KV persisting L2 window (16 MiB default on RTX 5090)!
    // Seed cached window state AFTER register_region() so ensure_hot_window_for_gemm()
    // sees has_active_window_on_stream(h->stream) == true and NEVER shrinks
    // cudaLimitPersistingL2CacheSize (e.g. 48 MiB -> 19.5 MiB on RTX 5090)!
    h->l2_persist_win_bytes = l2_pin_bytes;
    h->l2_persist_hw_limit  = (l2_hw_limit_bytes > 0) ? l2_hw_limit_bytes : l2_pin_bytes;
    h->wave8_l2_policy.register_region(
        glimmer_streamk::L2HotRegionKind::SLOT0_NOPE_KV,
        h->kv.global_base_bytes(), l2_pin_bytes);
    h->wave8_l2_policy.seed_cached_window(
        dev_prof.device_id,
        h->wave8_l2_policy.policy_epoch,
        l2_pin_bytes,
        h->stream,
        h->kv.global_base_bytes(),
        l2_pin_bytes,
        1.0f);
  }

  if (cudaStreamSynchronize(h->stream) != cudaSuccess) {
    delete h;
    return nullptr;
  }

  const bool df2_bf12 = (h->dflash.cfg.conv_mode == glimmer::ConvProjMode::BF12_TC);
  const char* df2_mode_str = !h->has_dflash
      ? "off"
      : (h->lm0kl_frspec_ready
             ? (df2_bf12 ? "FRSpec-32K+Dyn+BF12" : "FRSpec-32K+Dyn+BF16")
             : (h->df2_w2_head.q != nullptr
                    ? (h->df2_w2_head.vmap != nullptr
                           ? (df2_bf12 ? "W2-Short+P6R32+BF12" : "W2-Short+P6R32+BF16")
                           : (df2_bf12 ? "W2-202K+P6R64+BF12" : "W2-202K+P6R64+BF16"))
                    : (df2_bf12 ? "NVFP4-202K+BF12" : "NVFP4-202K+BF16")));
  std::fprintf(stderr,
               "[glimmer] Engine ready on cc %d.%d (%d SMs, %.0f MiB L2, persist=%.0f MiB): 52L NVFP4-TMA/P%d (%.2f GiB weights, %s, global_kv=%s, max_ctx=%d, pf_chunk=%d, vmm=%d[prewarm=%d], tc_prefill=%d, fused_lm=%d, lm0kl=%d, sm120_lt_mlp=%d, dflash=%d[%s], cascade_df2=%d, grace_c2c=%d, vit=%d[eager=%d], sam=%d, neutr=%d)\n",
               dev_prof.major, dev_prof.minor, dev_prof.num_sms,
               static_cast<double>(dev_prof.l2_cache_bytes) / (1024.0 * 1024.0),
               static_cast<double>(l2_pin_bytes) / (1024.0 * 1024.0),
               dev_prof.num_sms,
               static_cast<double>(h->weight_vram_bytes) / (1024.0 * 1024.0 * 1024.0),
               (h->precision_mode != glimmer_tc::PrecisionMode::W4A16)
                   ? "W4A4-MLP"
                   : "W4A16",
               (h->kv.cfg.global_mode == glimmer_attn::GlobalKVMode::NVFP4_UNIT) ? "NVFP4-unit" : "BF16",
               h->max_ctx,
               h->prefill_chunk_cap,
               h->kv.global_vmm_active ? 1 : 0,
               h->vmm_prewarm_slots,
               h->use_tc_flash_prefill ? 1 : 0,
               h->use_fused_lmhead_argmax ? 1 : 0,
               h->use_lmhead_0kl_turbo ? 1 : 0,
               h->use_sm120_cublaslt_mlp ? 1 : 0,
               h->has_dflash ? 1 : 0,
               df2_mode_str,
               h->cascade_df2_enabled,
               h->grace_arena.initialized ? 1 : 0,
               h->has_vit ? 1 : 0,
               ((flags & GLIMMER_FLAG_EAGER_VIT) != 0u) ? 1 : 0,
               h->sam_ready ? 1 : 0,
               h->use_neutr_splines ? 1 : 0);
  return h;
}

GLIMMER_API GlimmerHandle* glimmer_create_tp(
    const char* model_dir,
    const char* dflash_dir,
    const GlimmerSplinePack* spline_pack,
    int32_t max_ctx,
    int32_t max_slots,
    uint32_t flags,
    int32_t tp_size,
    const int32_t* device_ids_or_null) {
  using namespace glimmer_engine;
  if (!model_dir || model_dir[0] == '\0') return nullptr;
  if (tp_size <= 1) {
    if (tp_size != 1) {
      std::fprintf(stderr, "[glimmer-tp] Invalid tp_size=%d (supported: 1, 2, 4, 8)\n", tp_size);
      return nullptr;
    }
    if (device_ids_or_null != nullptr) {
      int ngpu = 0;
      if (cudaGetDeviceCount(&ngpu) != cudaSuccess ||
          device_ids_or_null[0] < 0 || device_ids_or_null[0] >= ngpu) {
        std::fprintf(stderr, "[glimmer-tp] Invalid device_id=%d (visible GPUs=%d)\n",
                     device_ids_or_null[0], ngpu);
        return nullptr;
      }
      if (cudaSetDevice(device_ids_or_null[0]) != cudaSuccess) return nullptr;
    }
    GlimmerHandle* h = glimmer_create(model_dir, dflash_dir, spline_pack, max_ctx, max_slots, flags);
    if (h != nullptr) {
      h->tp_size = 1;
      int cur_dev = 0;
      (void)cudaGetDevice(&cur_dev);
      h->tp_dev0 = cur_dev;
    }
    return h;
  }

  if (tp_size != 2 && tp_size != 4 && tp_size != 8) {
    std::fprintf(stderr, "[glimmer-tp] Unsupported tp_size=%d (must be power of 2 in {1,2,4,8})\n", tp_size);
    return nullptr;
  }

  int ngpu = 0;
  if (cudaGetDeviceCount(&ngpu) != cudaSuccess || ngpu < tp_size) {
    std::fprintf(stderr, "[glimmer-tp] Requested TP=%d but only %d CUDA GPUs visible\n", tp_size, ngpu);
    return nullptr;
  }
  int32_t dev_ids[8] = {0, 1, 2, 3, 4, 5, 6, 7};
  for (int32_t r = 0; r < tp_size; ++r) {
    dev_ids[r] = (device_ids_or_null != nullptr) ? device_ids_or_null[r] : r;
    if (dev_ids[r] < 0 || dev_ids[r] >= ngpu) {
      std::fprintf(stderr, "[glimmer-tp] Invalid device_ids[%d]=%d (visible=%d)\n", r, dev_ids[r], ngpu);
      return nullptr;
    }
    for (int32_t j = 0; j < r; ++j) {
      if (dev_ids[j] == dev_ids[r]) {
        std::fprintf(stderr, "[glimmer-tp] Duplicate device_id=%d in TP device list\n", dev_ids[r]);
        return nullptr;
      }
    }
  }

  if (cudaSetDevice(dev_ids[0]) != cudaSuccess) return nullptr;

  auto* h = new GlimmerHandle();
  h->runtime_cfg         = glimmer_runtime_config_from_env();
  h->tp_size             = tp_size;
  h->tp_dev0             = dev_ids[0];
  h->model_dir_path      = model_dir;
  h->flags               = flags;
  h->max_ctx             = (max_ctx > 0) ? std::min<int32_t>(max_ctx, GLIMMER_MAX_POS_EMBED) : 8192;
  h->max_slots           = std::max<int32_t>(1, std::min<int32_t>(max_slots > 0 ? max_slots : 1, kMaxSlots));
  h->use_neutr_splines   = (flags & GLIMMER_FLAG_NEUTR_SPLINES) != 0u;
  h->use_graphs          = (flags & GLIMMER_FLAG_NO_GRAPHS) == 0u;
  h->deterministic       = (flags & GLIMMER_FLAG_DETERMINISTIC) != 0u;
  h->use_sam             = (flags & GLIMMER_FLAG_NO_SAM) == 0u;
  h->use_lm_shortlist    = (flags & GLIMMER_FLAG_NO_LM_SHORTLIST) == 0u;
  h->hyperdrive_mode     = h->use_graphs ? GLIMMER_HYPERDRIVE_SAFE : GLIMMER_HYPERDRIVE_OFF;
  h->graph_hd_mode       = h->hyperdrive_mode;
  h->cascade_df2_enabled = 0;  // TP verify graph uses Tree-16 (M<=16)
  h->hyperflash_max_hops = 1;
  h->use_lmhead_0kl_turbo = parse_env_bool("GLIMMER_LMHEAD_0KL_TURBO", true);
  const bool tp_default_frspec_32k = (glimmer_hw::glimmer_device_profile(dev_ids[0]).num_sms <= 64);
  h->use_lm0kl_frspec     = h->use_lmhead_0kl_turbo && parse_env_bool("NEUTR_DF2_FRSPEC_32K", tp_default_frspec_32k);
  h->use_lm0kl_warppda    = h->use_lmhead_0kl_turbo && parse_env_bool("GLIMMER_LMHEAD_0KL_WARPPDA", true);
  h->use_lm0kl_online     = h->use_lmhead_0kl_turbo && parse_env_bool("GLIMMER_LMHEAD_0KL_ONLINE", true);

  bool all_ranks_sm12x_fp4 = true;
  int32_t non_sm12x_maj = 0, non_sm12x_min = 0;
  for (int32_t r = 0; r < tp_size; ++r) {
    const auto& rp = glimmer_hw::glimmer_device_profile(dev_ids[r]);
    if (!rp.has_sm12x_fp4_mma) {
      all_ranks_sm12x_fp4 = false;
      non_sm12x_maj = rp.major;
      non_sm12x_min = rp.minor;
      break;
    }
  }
  h->precision_mode = (flags & GLIMMER_FLAG_NVFP4_W4A4_MLP)
                          ? glimmer_tc::PrecisionMode::MODELOPT_MIXED
                          : glimmer_tc::PrecisionMode::W4A16;
  if (!all_ranks_sm12x_fp4 && h->precision_mode != glimmer_tc::PrecisionMode::W4A16) {
    std::fprintf(stderr,
                 "[glimmer-tp] Arch cc %d.%d lacks warp mma.sync.m16n8k64 NVFP4; auto-selecting W4A16 FP16-TC (strict 0.0 KL)\n",
                 non_sm12x_maj, non_sm12x_min);
    h->precision_mode = glimmer_tc::PrecisionMode::W4A16;
  }
  h->act_quant_mode = (flags & GLIMMER_FLAG_DYNAMIC_A4_MLP)
                          ? glimmer_tc::ActQuantMode::DYNAMIC_PER_TOKEN
                          : glimmer_tc::ActQuantMode::STATIC_INPUT_SCALE;
  {
    const auto& r0_prof = glimmer_hw::glimmer_device_profile(dev_ids[0]);
    h->prefill_chunk_cap = std::min<int32_t>(
        glimmer_engine::resolve_prefill_chunk_cap(r0_prof, false),
        glimmer_tp::kTpPrefillChunk);
    h->df2_taps_cap = std::min<int32_t>(h->prefill_chunk_cap, GLIMMER_DFLASH_SLIDING_WINDOW);
  }

  const char* eff_dflash_dir = ((flags & GLIMMER_FLAG_NO_DFLASH) == 0u && dflash_dir && dflash_dir[0] != '\0')
                                   ? dflash_dir
                                   : nullptr;
  const bool want_dflash = (eff_dflash_dir != nullptr);

  if (glimmer_config_load_dir(model_dir, eff_dflash_dir, &h->cfg) != 0) {
    std::fprintf(stderr, "[glimmer-tp] Failed loading config from %s\n", model_dir);
    delete h;
    return nullptr;
  }

  {
    int cur_dev = 0;
    (void)cudaGetDevice(&cur_dev);
    if (!h->sm_quota_partitioner.try_init_from_env(&h->stream, cur_dev)) {
      if (cudaStreamCreateWithFlags(&h->stream, cudaStreamNonBlocking) != cudaSuccess) {
        delete h;
        return nullptr;
      }
    } else if (h->sm_quota_partitioner.active) {
      // P1-7 / NEW-P2-4: Set non-sticky SM-quota override (`effective_sms()`) without mutating
      // physical hardware `num_sms` so chip-tier checks stay exact while persistent grids scale!
      const int32_t eff_sms = h->sm_quota_partitioner.effective_sms(
          glimmer_hw::glimmer_device_profile(cur_dev).num_sms);
      glimmer_hw::set_sm_quota_override(cur_dev, eff_sms);
    }
  }

  {
    int cur_dev = 0;
    (void)cudaGetDevice(&cur_dev);
    h->tp_dev0 = cur_dev;
    const neutr_kv_codec::CodecMode cmode =
        neutr_kv_codec::mode_from_int(h->runtime_cfg.kv_codec_mode);
    if (h->kv_codec.configure(
            cmode,
            h->runtime_cfg.kv_codec_green_ctx != 0,
            h->runtime_cfg.kv_codec_sms,
            cur_dev) != neutr_kv_codec::kOk) {
      std::fprintf(stderr, "[glimmer] Warning: KV codec init failed for mode=%d; falling back to off\n",
                   h->runtime_cfg.kv_codec_mode);
      (void)h->kv_codec.configure(neutr_kv_codec::CodecMode::OFF, false,
                                  h->runtime_cfg.kv_codec_sms, cur_dev);
    }
  }

  // 1. Initialize certified NeuTR Spline Bank on Rank 0
  if (h->spline_bank.init() != cudaSuccess) {
    std::fprintf(stderr, "[glimmer-tp] Failed initializing NeuTR spline bank\n");
    delete h;
    return nullptr;
  }
  if (spline_pack != nullptr) {
    (void)build_ext_fast_splines(h, spline_pack);
  }

  // 2. Load embed_tokens on Rank 0 (zero-copy shared by TP Rank 0 AND DFlash-2!)
  {
    const bool use_odirect = (flags & GLIMMER_FLAG_ODIRECT_LOAD) != 0u;
    glimmer::SafetensorsStore emb_st;
    glimmer::Nvfp4TensorSpec emb_spec{};
    if (!emb_st.open(model_dir, use_odirect) ||
        !emb_st.find_nvfp4("model.language_model.embed_tokens", &emb_spec)) {
      std::fprintf(stderr, "[glimmer-tp] Failed finding embed_tokens in %s\n", model_dir);
      delete h;
      return nullptr;
    }
    std::vector<uint8_t> sw, ss;
    const uint8_t* hw = acquire_tensor_bytes(emb_st, *emb_spec.weight, sw);
    const uint8_t* hs = acquire_tensor_bytes(emb_st, *emb_spec.weight_scale, ss);
    if (!hw || !hs ||
        glimmer_tc::upload_nvfp4_embed_table(
            hw, hs, emb_spec.scale_2, static_cast<int32_t>(emb_spec.rows),
            static_cast<int32_t>(emb_spec.cols), &h->embed_tokens, h->stream) != cudaSuccess) {
      std::fprintf(stderr, "[glimmer-tp] Failed uploading Rank 0 embed_tokens\n");
      delete h;
      return nullptr;
    }
    h->weight_vram_bytes += h->embed_tokens.total_bytes();
    emb_st.close();
  }

  // 3. Allocate Rank 0 shared scratch buffers (NOT duplicating 52L trunk weights or 2-KV-head cache!)
  {
    auto alloc_sc = [&](auto*& ptr, size_t nbytes) -> bool {
      if (cudaMalloc(&ptr, nbytes) != cudaSuccess) return false;
      h->scratch_vram_bytes += nbytes;
      return true;
    };
    const size_t M_ch = static_cast<size_t>(h->prefill_chunk_cap);
    if (!alloc_sc(h->d_pos0_scalar, sizeof(int32_t)) ||
        !alloc_sc(h->d_slot_ids_batch, static_cast<size_t>(kMaxSlots) * sizeof(int32_t)) ||
        !alloc_sc(h->d_pos_ids_batch, static_cast<size_t>(kMaxSlots) * sizeof(int32_t)) ||
        !alloc_sc(h->d_batch_sample_descs, static_cast<size_t>(kBatchLogitsRows) * sizeof(BatchRowSampleDesc)) ||
        !alloc_sc(h->d_emitted_masked, static_cast<size_t>(glimmer::kSpecTree64Nodes) * sizeof(int32_t)) ||
        !alloc_sc(h->d_sam_seed_stage, static_cast<size_t>(glimmer_hf_policy::kSamSeedStageTokens) * sizeof(int32_t)) ||
        !alloc_sc(h->d_slot_last_hidden, static_cast<size_t>(h->max_slots) * kHidden * sizeof(__nv_bfloat16)) ||
        !alloc_sc(h->d_tok_ids, M_ch * sizeof(int32_t)) ||
        !alloc_sc(h->d_h, M_ch * kHidden * sizeof(__nv_bfloat16)) ||
        !alloc_sc(h->d_logits, static_cast<size_t>(kBatchLogitsRows) * kVocab * sizeof(float)) ||
        !alloc_sc(h->d_argmax_ids, static_cast<size_t>(kMaxBatchSpecTokens) * sizeof(int32_t)) ||
        !alloc_sc(h->d_argmax_vals, static_cast<size_t>(kMaxBatchSpecTokens) * sizeof(float))) {
      std::fprintf(stderr, "[glimmer-tp] OOM allocating Rank 0 shared scratch\n");
      delete h;
      return nullptr;
    }
    h->slot_last_hidden_valid.assign(static_cast<size_t>(h->max_slots), 0u);
    h->slot_last_hidden_seq_len.assign(static_cast<size_t>(h->max_slots), 0);
    h->slot_last_argmax_tok.assign(static_cast<size_t>(h->max_slots), -1);
  }

  // 4. Initialize Multi-GPU TP Engine (single-pass safetensors zero-requant slice + upload across all GPUs!)
  h->tp = std::make_unique<glimmer_tp::GlimmerTpEngine>();
  if (!h->tp->init(model_dir, h->cfg, h->max_ctx, h->max_slots, h->flags, tp_size, dev_ids,
                   h->stream, &h->embed_tokens, want_dflash ? &h->lm_head : nullptr)) {
    std::fprintf(stderr, "[glimmer-tp] Failed initializing GlimmerTpEngine (TP=%d)\n", tp_size);
    delete h;
    return nullptr;
  }
  (void)cudaSetDevice(dev_ids[0]);
  if (want_dflash && h->lm_head.q_tiles != nullptr) {
    h->weight_vram_bytes += h->lm_head.total_bytes();
    const int32_t r0_sms = glimmer_hw::glimmer_device_profile(dev_ids[0]).num_sms;
    if (!build_df2_frspec_32k_for_handle(h, r0_sms)) {
      (void)build_df2_w2_shortlist_for_handle(h);
    }
  }

  // 5. Initialize Grace Coherent Arena + SAM Pool on Rank 0
  (void)h->grace_arena.init(dev_ids[0]);
  h->grace_mbox_poll_enabled =
      h->grace_arena.initialized && !parse_env_bool("NEUTR_DISABLE_GRACE_POLL", false);
  if (h->use_sam) {
    glimmer::GlimmerNgramSamConfig scfg{};
    scfg.max_draft_k    = 15;
    scfg.min_hit_bypass = 6;
    scfg.min_match_len  = 4;
    if (h->sam_pool.init(h->max_slots + 1, scfg, h->stream, h->max_slots) == cudaSuccess) {
      h->sam_pool.set_sm_quota_partitioner(&h->sm_quota_partitioner);
      h->sam_ready         = true;
      h->sam_shared_slot   = h->max_slots;
      h->sam_shared_seeded = false;
    }
    // Event-guarded 4-slot host-pinned bounce ring (128 KiB host, 0 B VRAM) so
    // glimmer_sam_seed is 100% lifetime-safe for pinned C ABI callers with zero stream sync!
    if (cudaHostAlloc(
            &h->h_sam_seed_pinned,
            static_cast<size_t>(glimmer_hf_policy::kSamSeedPinnedRingSlots) *
                static_cast<size_t>(glimmer_hf_policy::kSamSeedStageTokens) * sizeof(int32_t),
            cudaHostAllocDefault) == cudaSuccess) {
      bool ev_ok = true;
      for (int32_t i = 0; i < glimmer_hf_policy::kSamSeedPinnedRingSlots; ++i) {
        h->sam_seed_ring_armed[i] = false;
        if (cudaEventCreateWithFlags(&h->ev_sam_seed_h2d[i], cudaEventDisableTiming) != cudaSuccess) {
          ev_ok = false;
          break;
        }
      }
      if (!ev_ok) {
        for (int32_t i = 0; i < glimmer_hf_policy::kSamSeedPinnedRingSlots; ++i) {
          if (h->ev_sam_seed_h2d[i]) { (void)cudaEventDestroy(h->ev_sam_seed_h2d[i]); h->ev_sam_seed_h2d[i] = nullptr; }
        }
        (void)cudaFreeHost(h->h_sam_seed_pinned);
        h->h_sam_seed_pinned = nullptr;
        (void)cudaGetLastError();
      }
    } else {
      h->h_sam_seed_pinned = nullptr;
      (void)cudaGetLastError();
    }
  }

  // 6. Load Optional 5-Layer DFlash-2 Assistant on Rank 0 (ZERO inter-GPU sync during drafting!)
  if (want_dflash) {
    const int32_t df2_slots = std::max<int32_t>(h->max_slots, 2);
    if (h->dflash.load_from_dir(eff_dflash_dir, df2_slots,
                                resolve_df2_conv_mode(),
                                resolve_df2_gemm_mode(),
                                kVocab, h->stream)) {
      h->has_dflash = true;
      h->cfg.dflash.enabled = 1;
      (void)h->dflash.ensure_prefill_capacity(h->prefill_chunk_cap);

      h->df2_ext_embed.format      = glimmer::EmbedFormat::NVFP4_PLANAR;
      h->df2_ext_embed.nv_q        = h->embed_tokens.q_plane;
      h->df2_ext_embed.nv_sc       = h->embed_tokens.s_plane;
      h->df2_ext_embed.nv_s2       = h->embed_tokens.scale_2;
      h->df2_ext_embed.vocab_size  = h->embed_tokens.V;
      h->df2_ext_embed.hidden_size = h->embed_tokens.K;

      h->df2_ext_lm_head.nv_q       = nullptr;
      h->df2_ext_lm_head.nv_sc      = nullptr;
      h->df2_ext_lm_head.nv_s2      = h->lm_head.uniform_scale_2;
      h->df2_ext_lm_head.full_vocab = kVocab;
      h->df2_ext_lm_head.nv_p6      = &h->lm_head;
      h->df2_ext_lm_head.frspec     = nullptr;
      if (h->lm0kl_frspec_ready) {
        h->df2_ext_lm_head.format    = glimmer::LMHeadFormat::FRSPEC_NVFP4;
        h->df2_ext_lm_head.frspec    = &h->lm0kl_frspec;
        h->df2_ext_lm_head.rescore_k = 0;
      } else if (h->df2_w2_head.q != nullptr) {
        h->df2_ext_lm_head.format    = glimmer::LMHeadFormat::W2_SHORTLIST;
        h->df2_ext_lm_head.w2        = h->df2_w2_head;
        h->df2_ext_lm_head.rescore_k = (h->df2_w2_head.vmap != nullptr) ? 32 : 64;
      } else {
        h->df2_ext_lm_head.format    = glimmer::LMHeadFormat::NVFP4_PLANAR;
        h->df2_ext_lm_head.rescore_k = 0;
      }

      auto alloc_df = [&](auto*& ptr, size_t nbytes) -> bool {
        if (cudaMalloc(&ptr, nbytes) != cudaSuccess) return false;
        h->scratch_vram_bytes += nbytes;
        return true;
      };
      if (!alloc_df(h->d_df2_taps, static_cast<size_t>(h->df2_taps_cap) * kDFlashTaps * kHidden * sizeof(float)) ||
          !alloc_df(h->d_ar_tap_ring, static_cast<size_t>(kMaxSpecBlock) * kDFlashTaps * kHidden * sizeof(float)) ||
          !alloc_df(h->d_df2_draft_out, static_cast<size_t>(kMaxSlots) * kMaxSpecBlock * sizeof(int32_t)) ||
          !alloc_df(h->d_df2_draft_len, static_cast<size_t>(kMaxSlots) * sizeof(int32_t)) ||
          !alloc_df(h->d_df2_anchor_dev, static_cast<size_t>(kMaxSlots) * sizeof(int32_t)) ||
          !alloc_df(h->d_df2_pos0_dev, static_cast<size_t>(kMaxSlots) * sizeof(int32_t)) ||
          !alloc_df(h->d_spec_emitted, static_cast<size_t>(kMaxSlots) * kMaxSpecBlock * sizeof(int32_t)) ||
          !alloc_df(h->d_spec_n_accepted, static_cast<size_t>(kMaxSlots) * sizeof(int32_t)) ||
          !alloc_df(h->d_spec_n_commit, static_cast<size_t>(kMaxSlots) * sizeof(int32_t)) ||
          !alloc_df(h->d_spec_next_anchor, static_cast<size_t>(kMaxSlots) * sizeof(int32_t)) ||
          !alloc_df(h->d_inj_src_row, static_cast<size_t>(kMaxBatchSpecTokens) * sizeof(int32_t)) ||
          !alloc_df(h->d_inj_slot_id, static_cast<size_t>(kMaxBatchSpecTokens) * sizeof(int32_t)) ||
          !alloc_df(h->d_inj_pos, static_cast<size_t>(kMaxBatchSpecTokens) * sizeof(int32_t)) ||
          !alloc_df(h->d_inj_new_kv_len, static_cast<size_t>(kMaxSlots) * sizeof(int32_t)) ||
          h->spec_state.init(std::min<int32_t>(h->max_slots, glimmer::kSpecMaxBatch),
                             /*max_gen_tokens=*/512, /*alloc_logits_v=*/0, h->stream) != cudaSuccess) {
        delete h;
        return nullptr;
      }
      h->spec_state.set_sm_quota_partitioner(&h->sm_quota_partitioner);
      for (int32_t s = 0; s < h->max_slots; ++s) {
        h->dflash.reset_kv(s, h->stream);
      }

      glimmer::GlimmerDefaultDFlashDraftFn draft_fn{};
      draft_fn.dflash     = &h->dflash;
      draft_fn.tok_embd   = h->df2_ext_embed;
      draft_fn.lm_head    = h->df2_ext_lm_head;
      draft_fn.spline_tbl = h->df2_spline_tbl;

      h->spec_runner = std::make_unique<GlimmerDevLoopRunnerT>(
          &h->spec_state,
          h->sam_ready ? &h->sam_pool : nullptr,
          GlimmerBaseVerifyCallback{h},
          GlimmerBaseInjectCallback{h},
          draft_fn);
      if (h->grace_arena.initialized) {
        const bool enable_grace_mbox_poll = h->grace_mbox_poll_enabled;
        h->spec_runner->set_grace_hooks(
            enable_grace_mbox_poll ? h->grace_arena.d_mailbox : nullptr,
            h->grace_arena.d_cancel);
      }
      if (h->sam_ready && h->sam_shared_slot >= 0) {
        h->spec_runner->set_sam_shared_slot(h->sam_pool.slot_state_dev_ptr(h->sam_shared_slot));
      }
      // NOTE: Do NOT call init_async_ctx_stream() in TP mode — keeps s_ctx=nullptr so
      // GlimmerBaseVerifyCallback's multi-GPU CUDA Graph has zero cross-stream hazard!
      // Wave 10 TP-OmniTrie-64: Initialize B5-1 online drafter head + D6-3 + Tree64 workspace on Rank 0 (~2.0 MiB)
      if (h->wave9_online.init(glimmer_wave9::kTree64Nodes, 32, 0x5B51BEEF2026ULL, h->stream)) {
        h->wave9_online.attach_to_spec_state(h->spec_state, nullptr);
      }
    } else {
      std::fprintf(stderr, "[glimmer-tp] Warning: DFlash-2 failed to load from %s (continuing without)\n",
                   eff_dflash_dir);
      h->cfg.dflash.enabled = 0;
    }
  }

  // 7. Index Optional 50L ViT-G/14 Vision Encoder on Rank 0
  if ((flags & GLIMMER_FLAG_NO_VIT) == 0u && h->cfg.has_vision_tower) {
    if (h->vit.init_index(model_dir, /*dynamic=*/true)) {
      h->has_vit = true;
      if ((flags & GLIMMER_FLAG_EAGER_VIT) != 0u) {
        (void)h->vit.stage_all_once();
      }
    }
  }

  // 8. Pre-map Slot 0 KV across all ranks

  if (!h->tp->ensure_slot_capacity(0, 16)) {
    delete h;
    return nullptr;
  }
  h->tp->sync_all_ranks();
  (void)cudaSetDevice(dev_ids[0]);
  h->init_wave8_core(dev_ids[0], /*is_tp_mode=*/true);
  if (cudaStreamSynchronize(h->stream) != cudaSuccess) {
    delete h;
    return nullptr;
  }

  const char* trans_name = "NONE";
  if (h->tp->comm.mode == glimmer_tp::TP_TRANS_P2P_PUSH)  trans_name = "P2P_PUSH";
  else if (h->tp->comm.mode == glimmer_tp::TP_TRANS_PINNED_ZC) trans_name = "PINNED_ZC";
  else if (h->tp->comm.mode == glimmer_tp::TP_TRANS_NCCL)      trans_name = "NCCL";
  std::fprintf(stderr,
               "[glimmer-tp] Wave 7 TP=%d Engine ready (transport=%s, p2p_mesh=%d, wire=%s, sm=%d/gpu, Hq_loc=%d, Hkv_loc=1, I_loc=%d, dflash=%d, vit=%d, sam=%d, neutr=%d)\n",
               tp_size, trans_name, h->tp->comm.p2p_mesh_full ? 1 : 0,
               h->tp->comm.ar_bf16_wire ? "BF16" : "FP32",
               h->tp->ranks[0].sm_count, h->tp->ranks[0].hq_local, h->tp->ranks[0].inter_loc,
               h->has_dflash ? 1 : 0, h->has_vit ? 1 : 0,
               h->sam_ready ? 1 : 0, h->use_neutr_splines ? 1 : 0);
  return h;
}

GLIMMER_API int32_t glimmer_get_tp_size(const GlimmerHandle* h) {
  return h ? h->tp_size : 0;
}

GLIMMER_API int32_t glimmer_get_tp_stats(const GlimmerHandle* h, GlimmerTpStats* out_stats) {
  if (!h || !out_stats) return GLIMMER_ERR_INVALID_ARG;
  if (h->is_tp()) {
    h->tp->get_stats(out_stats);
    return GLIMMER_OK;
  }
  std::memset(out_stats, 0, sizeof(*out_stats));
  out_stats->tp_size = 1;
  out_stats->transport_mode = 0;
  out_stats->device_ids[0] = h->tp_dev0;
  out_stats->sm_counts[0] = glimmer_tp::tp_device_sm_count(h->tp_dev0);
  out_stats->vram_bytes_per_rank[0] =
      h->weight_vram_bytes + h->scratch_vram_bytes +
      h->kv.swa_physical_bytes() + h->kv.global_physical_bytes();
  return GLIMMER_OK;
}

GLIMMER_API void glimmer_destroy(GlimmerHandle* h) {
  delete h;
}

GLIMMER_API void glimmer_reset(GlimmerHandle* h) {
  if (!h) return;
  for (int32_t s = 0; s < h->max_slots; ++s) (void)glimmer_slot_reset(h, s);
}

GLIMMER_API int32_t glimmer_slot_reset(GlimmerHandle* h, int32_t slot_id) {
  if (!h || slot_id < 0 || slot_id >= h->max_slots) return GLIMMER_ERR_INVALID_ARG;
  h->slot_seq_len[slot_id] = 0;
  h->slot_sam_len[slot_id] = 0;
  h->slot_tokens[slot_id].clear();
  h->hyperprefill_qsa_ws.reset_slot(slot_id);
  if (static_cast<size_t>(slot_id) < h->slot_last_hidden_valid.size()) {
    h->slot_last_hidden_valid[static_cast<size_t>(slot_id)] = 0u;
  }
  if (static_cast<size_t>(slot_id) < h->slot_last_hidden_seq_len.size()) {
    h->slot_last_hidden_seq_len[static_cast<size_t>(slot_id)] = 0;
  }
  if (static_cast<size_t>(slot_id) < h->slot_last_argmax_tok.size()) {
    h->slot_last_argmax_tok[static_cast<size_t>(slot_id)] = -1;
  }
  if (h->sleep_level > 0) {
    if (slot_id == 0) {
      h->ar_tap_count      = 0;
      h->sam_shared_seeded = false;
    }
    return GLIMMER_OK;
  }
  if (slot_id == 0) {
    h->ar_tap_count      = 0;
    h->sam_shared_seeded = false;
    if (h->spec_state.calib.view.d_tau_depth != nullptr) {
      (void)h->spec_state.calib.reset(h->stream);
    }
  }
  if (h->has_dflash) h->dflash.reset_kv(slot_id, h->stream);
  if (h->sam_ready)  h->sam_pool.reset_slot(slot_id, h->stream);
  if (h->dynctx.active) h->dynctx.reset_slot(slot_id, h->stream);
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
  if (h->nope_slots[slot_id].frame.ready) {
    h->nope_slots[slot_id].reset_slot(h->stream);
    h->init_narmer_prov_slot_tags(slot_id, h->stream);
  }
  if (h->full_prov_bias.enabled) {
    (void)h->full_prov_bias.reset_slot(slot_id, h->stream);
  }
  if (h->narmer_orbital.ready) h->narmer_orbital.evict_slot(slot_id, h->nvme_pager);
  h->w12_photon.reset_slot_stats(slot_id);
  if (h->kivi2_rt.ready) {
    h->kivi2_rt.reset_slot(slot_id);
    if (slot_id == 0) h->invalidate_graphs();
  }
  if (h->nvme_pager.is_initialized()) h->nvme_pager.evict_slot(slot_id);
  if (h->orbital_ring.h_ring != nullptr && slot_id < h->orbital_ring.n_slots &&
      h->kv_tier_commit_hash != 0ULL) {
    glimmer_qsa4m::host_clear_orbital_forced(
        &h->orbital_ring.h_ring[slot_id], slot_id, h->kv_tier_commit_hash);
  }
#endif
  // P0-7: Clear per-slot logit mask safely on slot reset!
  if (h->d_logit_mask[slot_id] != nullptr) {
    (void)cudaStreamSynchronize(h->stream);
    cudaFree(h->d_logit_mask[slot_id]);
    h->d_logit_mask[slot_id] = nullptr;
    h->logit_mask_words[slot_id] = 0;
  }
  // Wave 8 per-slot state reset (WarpPDA, Penalties, TopLogprobs, Adaptive K*, ThoughtGate, LexHash)
  h->reset_wave8_slot_state(slot_id);
  // P1-3: Keep page 0 mapped on all pre-warmed slots (0..vmm_prewarm_slots-1) to eliminate VMM fault + sync on burst reuse!
  if (h->is_tp()) {
    h->tp->reset_slot(slot_id);
  } else {
    if (h->kv.global_vmm_active) {
      if (slot_id < h->vmm_prewarm_slots) {
        (void)h->kv.release_slot_keep_sink(slot_id, false);
      } else {
        (void)h->kv.release_slot(slot_id, 0u, false);
      }
    }
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
    if (h->qsa4m.ready && h->qsa4m.vmm_active) h->qsa4m.release_slot(slot_id, (slot_id < h->vmm_prewarm_slots) ? 1u : 0u);
    if (h->nvme_pager.is_initialized() && h->is_qsa4m_mode()) {
      h->nvme_pager.evict_slot(slot_id);
    }
    if (h->is_narmer_orbital_mode() && h->narmer_orbital.ready) {
      h->narmer_orbital.evict_slot(slot_id, h->nvme_pager);
    }
#endif
  }
  return GLIMMER_OK;
}

GLIMMER_API int32_t glimmer_seq_len(const GlimmerHandle* h) {
  return h ? h->slot_seq_len[0] : 0;
}

GLIMMER_API int32_t glimmer_slot_seq_len(const GlimmerHandle* h, int32_t slot_id) {
  if (!h || slot_id < 0 || slot_id >= h->max_slots) return 0;
  return h->slot_seq_len[slot_id];
}

GLIMMER_API int32_t glimmer_vocab_size(const GlimmerHandle* h) {
  return h ? h->cfg.vocab_size : GLIMMER_VOCAB_SIZE;
}

GLIMMER_API int32_t glimmer_has_dflash(const GlimmerHandle* h) {
  return (h && h->has_dflash) ? 1 : 0;
}

GLIMMER_API int32_t glimmer_has_vit(const GlimmerHandle* h) {
  return (h && h->has_vit) ? 1 : 0;
}

GLIMMER_API int32_t glimmer_get_config(const GlimmerHandle* h, GlimmerConfig* out_cfg) {
  if (!h || !out_cfg) return GLIMMER_ERR_INVALID_ARG;
  *out_cfg = h->cfg;
  return GLIMMER_OK;
}

// -----------------------------------------------------------------------------
// 2. Prefill & Multimodal VLM Prefill
// -----------------------------------------------------------------------------

static int32_t glimmer_slot_prefill_chunk_impl(
    GlimmerHandle* h,
    int32_t slot_id,
    const int32_t* tokens,
    int32_t n_tokens,
    int32_t total_prompt_end,
    int32_t is_final_chunk,
    float* out_logits_or_null,
    bool no_sync) {
  using namespace glimmer_engine;
  if (!h || !tokens || n_tokens <= 0 || slot_id < 0 || slot_id >= h->max_slots) {
    return GLIMMER_ERR_INVALID_ARG;
  }
  if (h->sleep_level > 0) return GLIMMER_ERR_STATE;
  if (no_sync && (slot_id >= kMaxSlots || is_final_chunk == 0 || out_logits_or_null != nullptr ||
                  h->d_logit_mask[slot_id] != nullptr ||
                  h->slot_needs_wave8_penalties(slot_id) ||
                  h->slot_needs_wave8_warp_pda(slot_id) ||
                  h->slot_needs_wave8_logprobs(slot_id))) {
    return GLIMMER_ERR_INVALID_ARG;
  }
  if (slot_id == 0) h->flush_pending_ar_taps_slot0();
  const int32_t start_pos = h->slot_seq_len[slot_id];
  const int32_t end_pos   = start_pos + n_tokens;
  if (end_pos > h->max_ctx) return GLIMMER_ERR_STATE;
  if (h->wave8_pda_is_dead_or_desynced(slot_id)) return GLIMMER_ERR_STATE;
  if (h->is_tp()) {
    if (!h->tp->ensure_slot_capacity(slot_id, end_pos)) return GLIMMER_ERR_OOM;
  } else {
    if (!h->ensure_kv_cap_for_mode(slot_id, end_pos, h->stream)) {
      return GLIMMER_ERR_OOM;
    }
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
    if (h->is_qsa4m_mode() && h->qsa4m.ready) {
      if (!h->qsa4m.ensure_slot_capacity(slot_id, end_pos, h->stream)) return GLIMMER_ERR_OOM;
    } else if (h->is_superluminal_tier() && h->kv_mode == GLIMMER_KV_QSA && h->qsa_cache.ready) {
      if (!h->qsa_cache.ensure_slot_capacity(slot_id, end_pos, h->stream)) return GLIMMER_ERR_OOM;
    }
#endif
  }

  // Audit #1 (-8.47s 128K TTFT fix): ONLY capture taps & inject DFlash-2 context KV
  // on chunks overlapping the last GLIMMER_DFLASH_SLIDING_WINDOW (2048) tokens!
  const int32_t eff_total_end = std::min<int32_t>(h->max_ctx, std::max<int32_t>(end_pos, total_prompt_end));
  const int32_t df2_win_start = std::max<int32_t>(0, eff_total_end - GLIMMER_DFLASH_SLIDING_WINDOW);
  const bool final_chunk   = (is_final_chunk != 0) || (out_logits_or_null != nullptr);
  const auto lmv = h->lm_weight_view();
  const bool dynctx_on     = !h->is_tp() && h->is_superluminal_tier() && h->dynctx.active;
  const bool has_mask      = (h->d_logit_mask[slot_id] != nullptr);
  const bool w8_pen        = final_chunk && h->slot_needs_wave8_penalties(slot_id);
  const bool w8_pda        = final_chunk && h->slot_needs_wave8_warp_pda(slot_id);
  const bool w8_lp         = final_chunk && h->slot_needs_wave8_logprobs(slot_id);
  const bool must_mat      = (out_logits_or_null != nullptr) || has_mask || w8_pen || w8_pda || w8_lp;
  const bool use_neutr_cap = must_mat && h->use_neutr_splines && h->spline_bank.is_initialized();
  const bool post_argmax   = has_mask || use_neutr_cap || w8_pen || w8_pda;

  const auto t0 = GlimmerHandle::Clock::now();
  int32_t pos = start_pos;
  int32_t done = 0;
  bool captured_last_hidden = false;

#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
  // Glimmer-PHOTON inference (:8086 single-GPU NVFP4_UNIT/BF16 + QSA-4M, or KIVI-2/orbital-kivi2 INT2-g64).
  const bool photon_kivi2_ok =
      (h->kv_mode == GLIMMER_KV_KIVI2 || h->kv_mode == GLIMMER_KV_ORBITAL_KIVI2) &&
      h->kivi2_rt.ready && !h->kivi2_rt.is_keepkv20;
  bool photon_inf_ok =
      !h->is_tp() && h->is_superluminal_tier() && !h->deterministic &&
      h->w12_photon.loaded && !h->w12_photon.teacher_taps_armed &&
      !h->is_nope_kv_mode() &&
      h->w12_photon.hdr.k_early_layers <= 3u &&
      (photon_kivi2_ok ||
       (!h->is_kivi2_mode() &&
        (h->kv.cfg.global_mode == glimmer_attn::GlobalKVMode::NVFP4_UNIT ||
         h->kv.cfg.global_mode == glimmer_attn::GlobalKVMode::BF16_DEBUG)));
  if (h->w12_photon.loaded && !h->w12_photon.teacher_taps_armed && !photon_inf_ok && h->is_kivi2_mode()) {
    static bool warned_photon_kivi2 = false;
    if (!warned_photon_kivi2) {
      warned_photon_kivi2 = true;
      std::fprintf(stderr,
          "[glimmer:8086] Glimmer-PHOTON supports NVFP4_UNIT/BF16 and KIVI-2/orbital-kivi2 (not keepkv20); "
          "falling back to exact prefill.\n");
    }
  }
  const int32_t photon_C = photon_inf_ok ? static_cast<int32_t>(h->w12_photon.hdr.compress_factor) : 0;
  int32_t photon_win = photon_inf_ok ? h->w12_photon.win_tokens : 0;
  if (photon_inf_ok && photon_win / photon_C > h->prefill_chunk_cap) {
    photon_win = ((h->prefill_chunk_cap * photon_C) / glimmer_photon::kPhotonWinAlign) *
                 glimmer_photon::kPhotonWinAlign;
    if (photon_win < glimmer_photon::kPhotonWinAlign) photon_inf_ok = false;
  }
#endif

#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
  // Minimum compressible window (multiple of 64): lets PHOTON fire even when the server's chunk
  // boundaries are not 64-aligned (e.g. system-prompt split at pos=23) or chunk < photon_win.
  const int32_t photon_min_win = photon_inf_ok
      ? std::min<int32_t>(photon_win, std::max<int32_t>(glimmer_photon::kPhotonWinAlign, 2048))
      : 0;
  // Anchor tail protection on end_pos for final_chunk so final_chunk NEVER skips enqueue_lm_head
  // or leaves coarse KV inside the live SWA-2048 ring (even if total_prompt_end > end_pos).
  const int32_t photon_tail_end = std::max<int32_t>(0, final_chunk ? end_pos : eff_total_end);
  // Last token position (exclusive) that may be compressed: keeps tail_exact (>= 2048) and the
  // DFlash-2 2048-tok tap window exact so the live SWA-2048 ring is bit-exact at decode start.
  const int32_t photon_comp_end = photon_inf_ok
      ? std::max<int32_t>(0, std::min<int32_t>(photon_tail_end - h->w12_photon.tail_exact,
                                               h->has_dflash ? df2_win_start : photon_tail_end))
      : 0;
  const bool photon_stats_on = h->w12_photon.loaded && slot_id >= 0 &&
                               slot_id < glimmer_photon::GlimmerPhotonRuntime::kStatSlots;
  const bool photon_salience_on =
      photon_inf_ok && glimmer_photon::intrinsic_salience_enabled(h->is_superluminal_tier(), h->is_tp());

  // Stage-3b Orbital-guided exact refresh: snapshot host-published C2C forced L1 block IDs
  // (32-tok blocks) once per chunk call (validated via seqlock + ORBS magic + hash + checksum),
  // expand each block by [-64, +32) for clean local SWA context, clamp to [0, photon_comp_end),
  // and coalesce overlapping spans (<= prefill_chunk_cap, <= kStage3bMaxRefresh total tokens).
  // Reuses the shared Glimmer-PHOTON / `neutr::orbital_tp` deterministic contract so TP=1 and TP>=2 agree bit-for-bit.
  ::neutr::orbital_tp::OrbitalStepSnapshot otp_snap{};
  if (photon_inf_ok && h->orbital_ring.h_ring != nullptr &&
      slot_id >= 0 && slot_id < h->orbital_ring.n_slots &&
      h->kv_tier_commit_hash != 0ULL && photon_comp_end > 0) {
    namespace otp = ::neutr::orbital_tp;
    static_assert(sizeof(glimmer_qsa4m::GlimmerOrbitalForcedBlocks) == sizeof(otp::OrbitalForcedFrame),
                  "GlimmerOrbitalForcedBlocks must match OrbitalForcedFrame (576 B)");
    const auto* otp_entry = reinterpret_cast<const otp::OrbitalForcedFrame*>(&h->orbital_ring.h_ring[slot_id]);
    if (otp::snapshot_orbital_ring_entry(
            otp_entry, slot_id, h->kv_tier_commit_hash, 1ULL, &otp_snap) == otp::STATUS_OK) {
      otp_snap.span_count = otp::build_photon_refresh_spans(
          otp_snap.frame,
          glimmer_qsa4m::kQsa4ML1Shift, glimmer_qsa4m::kQsa4ML1Tokens,
          glimmer_photon::GlimmerPhotonRuntime::kStage3bPadLeft,
          glimmer_photon::GlimmerPhotonRuntime::kStage3bPadRight,
          photon_comp_end, h->prefill_chunk_cap,
          glimmer_photon::GlimmerPhotonRuntime::kStage3bMaxRefresh,
          otp_snap.spans, otp::kMaxBroadcastSpans);
    }
  }
  const int32_t photon_chunk_base = start_pos;
  const int32_t photon_chunk_end  = start_pos + n_tokens;
#endif

  while (done < n_tokens) {
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
    int32_t photon_align_chunk = 0;
    int32_t photon_w = 0;
    if (photon_inf_ok) {
      const int32_t mis = pos % glimmer_photon::kPhotonWinAlign;
      const int32_t a   = (mis == 0) ? 0 : (glimmer_photon::kPhotonWinAlign - mis);
      const int32_t p_al = pos + a;
      int32_t w = std::min<int32_t>(photon_win, std::min<int32_t>(n_tokens - done - a, photon_comp_end - p_al));
      w = (w / glimmer_photon::kPhotonWinAlign) * glimmer_photon::kPhotonWinAlign;
      if (w >= photon_min_win && h->w12_photon.should_compress_range(p_al, w, photon_tail_end)) {
        if (a > 0) {
          photon_align_chunk = a;   // run a tiny exact chunk so pos becomes 64-aligned
        } else {
          photon_w = w;
        }
      }
    }
    // Compress aligned windows strictly before [photon_tail_end - tail_exact, photon_tail_end)
    // so live SWA-2048 ring (and DFlash-2 2048-tok tap tail) stay 100% bit-exact!
    if (photon_w > 0) {
      const int32_t cur_photon_win = photon_w;  // this window's size (multiple of 64, <= runtime win)
      const int32_t M_c     = cur_photon_win / photon_C;
      const int32_t k_early = static_cast<int32_t>(h->w12_photon.hdr.k_early_layers);
      // Stage 1: L0..K_early-1 exact in <= prefill_chunk_cap sub-chunks -> save d_hbar
      for (int32_t off = 0; off < cur_photon_win; off += h->prefill_chunk_cap) {
        const int32_t sub = std::min<int32_t>(h->prefill_chunk_cap, cur_photon_win - off);
        cudaMemcpyAsync(h->d_tok_ids, tokens + done + off,
                        static_cast<size_t>(sub) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, h->stream);
        if (h->sam_ready && h->use_sam) {
          if (!h->sam_pool.enqueue_ingest_async(slot_id, h->d_tok_ids, sub, h->stream)) {
            h->sam_pool.enqueue_ingest(slot_id, h->d_tok_ids, sub, h->stream);
          }
        }
        if (dynctx_on) {
          h->dynctx.ingest_and_pack_gpu(lmv, slot_id, h->d_tok_ids, sub, h->stream);
        }
        glimmer_photon::GlimmerPhotonPassCtx pctx1{};
        pctx1.mode            = 1;
        pctx1.win_base_pos    = pos + off;
        pctx1.win_tokens      = sub;
        pctx1.compress_factor = photon_C;
        pctx1.k_early_layers  = k_early;
        pctx1.d_hbar_dst      = h->w12_photon.d_hbar + static_cast<size_t>(off) * kHidden;
        h->enqueue_base_layers(
            slot_id, h->d_tok_ids, /*embeds_already_in_dh=*/false, sub,
            nullptr, pos + off, false, false, 0, h->stream,
            false, nullptr, nullptr, false, false, 0, &pctx1);
      }
      // Phase 1 (:8086 ONLY, opt-in STRATA_PHOTON_INTRINSIC_SALIENCE=1):
      // Score each 32-tok block in d_hbar[0..cur_photon_win) with forward-only residual innovation
      // + sub-block variance + Regime-3 band-pass ceiling, selecting <= 2 peak salient spans
      // per 8K window to union with ORBS query-matched spans before Stage-3b exact refresh!
      int32_t sal_rel_blks[glimmer_photon::kPhotonMaxSaliencePerWin]{};
      int32_t sal_n_picked = 0;
      if (photon_salience_on) {
        sal_n_picked = h->w12_photon.select_stage1_salient_blocks(cur_photon_win, sal_rel_blks, h->stream);
      }

      // Pool Stage 1 -> Stage 2 (`d_hbar` [cur_photon_win, 6656] -> `d_coarse` [M_c, 6656])
      if (!h->w12_photon.launch_pool_stage1_to_stage2(M_c, 0, h->stream)) {
        return GLIMMER_ERR_CUDA;
      }
      if (cudaMemcpyAsync(h->d_h, h->w12_photon.d_coarse,
                          static_cast<size_t>(M_c) * kHidden * sizeof(__nv_bfloat16),
                          cudaMemcpyDeviceToDevice, h->stream) != cudaSuccess) {
        return GLIMMER_ERR_CUDA;
      }
      // Stage 2: L{K_early}..L51 coarse M_c + Skip-KV 1024-tok full-rate Global KV write + QSA-4M update
      if (photon_kivi2_ok) {
        h->kivi2_rt.last_commit_ok = true;
        if (!h->kivi2_rt.reserve_blocks(slot_id, (pos + cur_photon_win) / glimmer_kivi2::kBlkTok, h->stream)) {
          return GLIMMER_ERR_OOM;
        }
      }
      glimmer_photon::GlimmerPhotonPassCtx pctx2{};
      pctx2.mode              = 2;
      pctx2.win_base_pos      = pos;
      pctx2.win_tokens        = cur_photon_win;
      pctx2.compress_factor   = photon_C;
      pctx2.k_early_layers    = k_early;
      pctx2.swa_pos0          = pos / photon_C;
      pctx2.glob_pos0         = pos;
      pctx2.use_skip_kv_write = true;
      h->enqueue_base_layers(
          slot_id, nullptr, /*embeds_already_in_dh=*/true, M_c,
          nullptr, pos, false, false, 0, h->stream,
          false, nullptr, nullptr, false, false, 0, &pctx2);
      if (photon_kivi2_ok && !h->kivi2_rt.last_commit_ok) {
        return GLIMMER_ERR_OOM;
      }
      pos  += cur_photon_win;
      done += cur_photon_win;
      h->slot_seq_len[slot_id] = pos;
      captured_last_hidden = false;
      if (photon_stats_on) {
        h->w12_photon.slot_windows[slot_id]   += 1;
        h->w12_photon.slot_comp_toks[slot_id] += cur_photon_win;
        h->w12_photon.total_windows   += 1;
        h->w12_photon.total_comp_toks += static_cast<uint64_t>(cur_photon_win);
      }

      // Stage-3b Orbital + Intrinsic Salience exact refresh: immediately after this compressed
      // PHOTON window writes Skip-KV Global NoPE slots [win_beg, pos), union ORBS query-matched
      // spans with <= 2 Stage-1 intrinsic-salience spans (deduplicated & coalesced, still bounded
      // globally inside kStage3bMaxRefresh = 8192).
      // CRITICAL PRIORITY RESERVATION: Explicit ORBS spans across ALL remaining windows
      // [win_beg, min(photon_comp_end, photon_chunk_end)) ALWAYS have first claim on
      // kStage3bMaxRefresh; unsolicited salience spans ONLY use remaining slack (and are
      // additionally capped at kStage3bMaxSalienceRefresh = 2048) so they NEVER starve ORBS!
      const bool has_orbs_spans =
          (otp_snap.snapshot_status == ::neutr::orbital_tp::STATUS_OK && otp_snap.span_count > 0u);
      if (has_orbs_spans || sal_n_picked > 0) {
        const int32_t win_beg   = pos - cur_photon_win;
        const int32_t win_end   = pos;
        const int32_t max_r_end = std::min<int32_t>(win_end, photon_chunk_end);
        const int32_t rem_limit = std::min<int32_t>(photon_comp_end, photon_chunk_end);
        const int32_t cap       = h->prefill_chunk_cap;
        if (cap >= 2) {
          // Compute exact explicit ORBS tokens still pending AFTER this window (win_end..rem_limit).
          int64_t future_orbs_toks = 0;
          if (has_orbs_spans) {
            for (uint32_t sp_i = 0u; sp_i < otp_snap.span_count; ++sp_i) {
              const auto& sp = otp_snap.spans[sp_i];
              if (sp.end <= win_end || sp.beg >= rem_limit) continue;
              int32_t fb = std::max<int32_t>(sp.beg, win_end);
              int32_t fe = std::min<int32_t>(sp.end, rem_limit);
              if (photon_kivi2_ok) {
                fb = std::max<int32_t>(win_end, (fb / 64) * 64);
                fe = std::min<int32_t>(rem_limit, ((fe + 63) / 64) * 64);
              }
              if (fe > fb) future_orbs_toks += static_cast<int64_t>(fe - fb);
            }
          }

          struct WinRefreshSpan { int32_t beg; int32_t end; bool from_orbs; bool from_salience; };
          std::vector<WinRefreshSpan> win_spans;
          win_spans.reserve(static_cast<size_t>(has_orbs_spans ? otp_snap.span_count : 0u) +
                            static_cast<size_t>(sal_n_picked));

          if (has_orbs_spans) {
            for (uint32_t sp_i = 0u; sp_i < otp_snap.span_count; ++sp_i) {
              const auto& sp = otp_snap.spans[sp_i];
              if (sp.end <= win_beg || sp.beg >= win_end) continue;
              int32_t r_beg = std::max<int32_t>(sp.beg, photon_chunk_base);
              int32_t r_end = std::min<int32_t>(sp.end, max_r_end);
              if (sp.beg < win_beg) {
                r_beg = std::max<int32_t>(r_beg, win_beg - glimmer_photon::GlimmerPhotonRuntime::kStage3bPadLeft);
              }
              if (photon_kivi2_ok) {
                // KIVI-2 INT2-g64 packs 64-tok blocks; align Stage-3b overwrites to full 64-tok block bounds.
                r_beg = std::max<int32_t>(std::max<int32_t>(win_beg, photon_chunk_base), (r_beg / 64) * 64);
                r_end = std::min<int32_t>(max_r_end, ((r_end + 63) / 64) * 64);
              }
              if (r_beg < r_end) {
                win_spans.push_back(WinRefreshSpan{r_beg, r_end, true, false});
              }
            }
          }

          for (int32_t si = 0; si < sal_n_picked; ++si) {
            const int32_t blk_tok0 = win_beg + sal_rel_blks[si] * glimmer_photon::kPhotonSalienceBlkTok;
            int32_t r_beg = std::max<int32_t>(
                std::max<int32_t>(win_beg, photon_chunk_base),
                blk_tok0 - glimmer_photon::GlimmerPhotonRuntime::kStage3bPadLeft);
            int32_t r_end = std::min<int32_t>(
                max_r_end,
                blk_tok0 + glimmer_photon::kPhotonSalienceBlkTok +
                    glimmer_photon::GlimmerPhotonRuntime::kStage3bPadRight);
            if (photon_kivi2_ok) {
              r_beg = std::max<int32_t>(std::max<int32_t>(win_beg, photon_chunk_base), (r_beg / 64) * 64);
              r_end = std::min<int32_t>(max_r_end, ((r_end + 63) / 64) * 64);
            }
            if (r_beg < r_end) {
              win_spans.push_back(WinRefreshSpan{r_beg, r_end, false, true});
            }
          }

          // Sort & coalesce overlapping spans inside this window so no token is refreshed twice.
          std::sort(win_spans.begin(), win_spans.end(),
                    [](const WinRefreshSpan& a, const WinRefreshSpan& b) {
                      return (a.beg != b.beg) ? (a.beg < b.beg) : (a.end < b.end);
                    });
          std::vector<WinRefreshSpan> merged_spans;
          merged_spans.reserve(win_spans.size());
          for (const auto& sp : win_spans) {
            if (!merged_spans.empty() && sp.beg <= merged_spans.back().end) {
              merged_spans.back().end = std::max<int32_t>(merged_spans.back().end, sp.end);
              merged_spans.back().from_orbs     = merged_spans.back().from_orbs || sp.from_orbs;
              merged_spans.back().from_salience = merged_spans.back().from_salience || sp.from_salience;
            } else {
              merged_spans.push_back(sp);
            }
          }

          // Count explicit ORBS tokens inside THIS window so unsolicited salience spans earlier
          // in the same window cannot starve an ORBS span later in the same window either.
          int64_t this_win_orbs_rem = 0;
          for (const auto& sp : merged_spans) {
            if (sp.from_orbs) this_win_orbs_rem += static_cast<int64_t>(sp.end - sp.beg);
          }

          for (const auto& sp : merged_spans) {
            int32_t r_beg = sp.beg;
            int32_t r_end = sp.end;
            const int64_t already_refreshed = photon_stats_on ? h->w12_photon.slot_refresh_toks[slot_id] : 0;
            const int64_t total_budget_left =
                static_cast<int64_t>(glimmer_photon::GlimmerPhotonRuntime::kStage3bMaxRefresh) - already_refreshed;
            // Never launch M == 1 against swa_stage: launch_glimmer_attention_gated ignores
            // swa_stage_opt when M == 1 and would read stale swa_ring[0].
            if (total_budget_left < 2) break;

            int64_t span_budget = total_budget_left;
            if (sp.from_orbs) {
              this_win_orbs_rem = std::max<int64_t>(0, this_win_orbs_rem - static_cast<int64_t>(r_end - r_beg));
            } else {
              const int64_t already_sal_toks = photon_stats_on ? h->w12_photon.slot_salience_toks[slot_id] : 0;
              const int64_t sal_cap_left =
                  static_cast<int64_t>(glimmer_photon::GlimmerPhotonRuntime::kStage3bMaxSalienceRefresh) -
                  already_sal_toks;
              const int64_t slack_left = total_budget_left - (future_orbs_toks + this_win_orbs_rem);
              span_budget = std::min<int64_t>(sal_cap_left, slack_left);
              if (span_budget < 2) continue;
            }

            if (r_end - r_beg == 1) {
              if (r_beg > photon_chunk_base) {
                --r_beg;
              } else if (r_end < max_r_end) {
                ++r_end;
              } else {
                continue;
              }
            }
            if (static_cast<int64_t>(r_end - r_beg) > span_budget) {
              r_end = r_beg + static_cast<int32_t>(span_budget);
              if (photon_kivi2_ok) {
                r_end = r_beg + ((r_end - r_beg) / glimmer_kivi2::kBlkTok) * glimmer_kivi2::kBlkTok;
              }
            }
            if (r_end - r_beg < 2) continue;
            if (sp.from_salience && photon_stats_on) {
              h->w12_photon.slot_salience_spans[slot_id] += 1;
              h->w12_photon.total_salience_spans += 1;
              if (!sp.from_orbs) {
                h->w12_photon.slot_salience_toks[slot_id] += static_cast<int64_t>(r_end - r_beg);
              }
            }
            for (int32_t sub_beg = r_beg; sub_beg < r_end; ) {
              const int32_t rem = r_end - sub_beg;
              int32_t sub_len = std::min<int32_t>(cap, rem);
              // Split (cap + 1) tail into (cap - 1) + 2 so sub_len is always >= 2.
              if (rem > cap && (rem - sub_len) == 1 && cap >= 3) {
                sub_len = cap - 1;
              }
              if (sub_len < 2) break;
              cudaMemcpyAsync(h->d_tok_ids, tokens + (sub_beg - photon_chunk_base),
                              static_cast<size_t>(sub_len) * sizeof(int32_t),
                              cudaMemcpyHostToDevice, h->stream);
              glimmer_photon::GlimmerPhotonPassCtx pctx3{};
              pctx3.mode              = 3;
              pctx3.win_base_pos      = sub_beg;
              pctx3.win_tokens        = sub_len;
              pctx3.compress_factor   = photon_C;
              pctx3.k_early_layers    = k_early;
              pctx3.swa_pos0          = sub_beg;
              pctx3.glob_pos0         = sub_beg;
              pctx3.use_skip_kv_write = false;
              if (photon_kivi2_ok) h->kivi2_rt.last_commit_ok = true;
              h->enqueue_base_layers(
                  slot_id, h->d_tok_ids, /*embeds_already_in_dh=*/false, sub_len,
                  nullptr, sub_beg, false, false, 0, h->stream,
                  false, nullptr, nullptr, false, false, 0, &pctx3);
              if (photon_kivi2_ok && !h->kivi2_rt.last_commit_ok) {
                return GLIMMER_ERR_OOM;
              }
              if (photon_stats_on) {
                h->w12_photon.slot_refresh_spans[slot_id] += 1;
                h->w12_photon.slot_refresh_toks[slot_id]  += sub_len;
                h->w12_photon.total_refresh_spans += 1;
                h->w12_photon.total_refresh_toks  += static_cast<uint64_t>(sub_len);
              }
              sub_beg += sub_len;
            }
          }
        }
      }
      continue;
    }
#endif
    int32_t chunk = std::min<int32_t>(h->prefill_chunk_cap, n_tokens - done);
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
    if (photon_align_chunk > 0) chunk = std::min<int32_t>(chunk, photon_align_chunk);
    if (photon_stats_on) h->w12_photon.slot_exact_toks[slot_id] += chunk;
#endif
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
    if (!h->is_tp() && h->is_nope_kv_mode() && h->narmer_bounded_global_vmm) {
      if (!h->ensure_nope_slot_ready(slot_id)) return GLIMMER_ERR_OOM;
      auto& ns = h->nope_slots[slot_id];
      const auto& c = ns.frame.cfg;
      if (ns.anchor_len < c.anchor_cap) {
        chunk = std::min<int32_t>(chunk, c.anchor_cap - ns.anchor_len);
      } else {
        // Batched compaction keeps prefill at full M=prefill_chunk_cap (e.g. 1024)
        // instead of stalling at M=bridge_cap (128), and seals all freed L1 blocks
        // in one seal_from_frame() pass instead of 8 separate per-128 syncs!
        const int32_t target_free = std::min<int32_t>(chunk, c.window_cap);
        if (ns.window_len + target_free > c.window_cap && c.bridge_cap > 0) {
          const int32_t need  = (ns.window_len + target_free) - c.window_cap;
          const int32_t steps = std::min<int32_t>(
              (need + c.bridge_cap - 1) / c.bridge_cap,
              ns.window_len / c.bridge_cap);
          if (steps > 0) {
            const int32_t total_absorb = steps * c.bridge_cap;
            if (h->is_narmer_orbital_mode()) {
              if (!h->seal_nope_anchor_if_ready(slot_id, h->stream)) return GLIMMER_ERR_CUDA;
              const int32_t full_absorb = (total_absorb / glimmer_narmer_orbital::kL1Tokens) *
                                          glimmer_narmer_orbital::kL1Tokens;
              if (full_absorb > 0) {
                if (!h->narmer_orbital.seal_from_frame(
                        slot_id, ns.frame, c.window_offset(), full_absorb,
                        ns.window_base_pos, h->nvme_pager, h->stream)) {
                  return GLIMMER_ERR_CUDA;
                }
              }
            }
            for (int32_t si = 0; si < steps; ++si) {
              if (!h->compact_nope_slot_window_once(slot_id, h->stream, /*skip_seal=*/true)) {
                return GLIMMER_ERR_CUDA;
              }
            }
          } else if (ns.window_len >= c.window_cap) {
            if (!h->compact_nope_slot_window_once(slot_id, h->stream, /*skip_seal=*/false)) {
              return GLIMMER_ERR_CUDA;
            }
          }
        }
        chunk = std::min<int32_t>(chunk, c.window_cap - ns.window_len);
      }
      if (chunk <= 0) return GLIMMER_ERR_STATE;
    }
#endif
    const bool is_last_iter     = (done + chunk == n_tokens);
    const bool is_last_chunk    = final_chunk && is_last_iter;
    const bool chunk_needs_taps = h->has_dflash && (pos + chunk > df2_win_start);
    const int32_t skip = chunk_needs_taps ? std::max<int32_t>(0, df2_win_start - pos) : 0;
    const int32_t cnt  = chunk_needs_taps ? (chunk - skip) : 0;

    const int32_t* tok_dev_for_sam = h->d_tok_ids;
    bool sam_ingested_chunk = false;
    if (h->is_tp()) {
      if (is_last_chunk && w8_pen) {
        h->wave8_update_penalty_history(slot_id, tokens, n_tokens);
      }
      const ::neutr::orbital_tp::OrbitalForcedFrame* orb_frame_opt = nullptr;
      uint64_t orb_tier_hash = 0ULL;
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
      if (h->is_superluminal_tier() && h->orbital_ring.h_ring != nullptr &&
          slot_id < h->orbital_ring.n_slots &&
          __atomic_load_n(&h->orbital_ring.h_ring[slot_id].seq_gen, __ATOMIC_ACQUIRE) != 0u &&
          h->kv_tier_commit_hash != 0ULL) {
        static_assert(sizeof(glimmer_qsa4m::GlimmerOrbitalForcedBlocks) ==
                          sizeof(::neutr::orbital_tp::OrbitalForcedFrame),
                      "GlimmerOrbitalForcedBlocks / OrbitalForcedFrame size mismatch");
        orb_frame_opt = reinterpret_cast<const ::neutr::orbital_tp::OrbitalForcedFrame*>(
            &h->orbital_ring.h_ring[slot_id]);
        orb_tier_hash = h->kv_tier_commit_hash;
      }
#endif
      __nv_bfloat16* tp_last_hid_dst =
          (is_last_iter && h->d_slot_last_hidden != nullptr)
              ? (h->d_slot_last_hidden + static_cast<size_t>(slot_id) * kHidden)
              : nullptr;
      if (!h->tp->run_prefill_chunk(
              slot_id, tokens + done, /*r0_vlm_embeds_opt=*/nullptr, chunk, pos,
              chunk_needs_taps, chunk_needs_taps ? h->d_df2_taps : nullptr,
              /*compute_last_lm=*/is_last_chunk,
              /*materialize_logits=*/must_mat,
              /*apply_softcap=*/!use_neutr_cap,
              must_mat ? h->d_logits : nullptr,
              post_argmax ? nullptr : h->d_argmax_ids,
              post_argmax ? nullptr : h->d_argmax_vals,
              /*tap_skip=*/skip,
              /*df2_taps_cap=*/h->df2_taps_cap,
              orb_frame_opt,
              orb_tier_hash,
              tp_last_hid_dst)) {
        return GLIMMER_ERR_CUDA;
      }
      if (tp_last_hid_dst != nullptr) captured_last_hidden = true;
      tok_dev_for_sam = h->tp->ranks[0].d_tok_ids;
      if (is_last_chunk) {
        if (use_neutr_cap) {
          (void)glimmer_neutr::launch_neutr_logit_softcap_f32(
              h->spline_bank, h->d_logits, h->d_logits, h->cfg.vocab_size, h->stream, true);
        }
        if (has_mask) {
          dim3 gm(static_cast<unsigned>((h->cfg.vocab_size + 255) / 256), 1u);
          k_glimmer_apply_logit_mask_f32<<<gm, 256, 0, h->stream>>>(
              h->d_logits, h->d_logit_mask[slot_id], h->logit_mask_words[slot_id], 1, h->cfg.vocab_size);
        }
        if (w8_pen) {
          h->enqueue_wave8_apply_penalties_single(slot_id, h->d_logits, h->stream);
        }
        if (w8_pda) {
          h->enqueue_wave8_apply_warp_pda_mask(slot_id, h->d_logits, h->stream);
        }
        if (post_argmax) {
          k_glimmer_argmax_f32<<<1, 256, 0, h->stream>>>(
              h->d_logits, h->d_argmax_ids, h->d_argmax_vals, 1, h->cfg.vocab_size);
        }
      }
    } else {
      cudaMemcpyAsync(h->d_tok_ids, tokens + done,
                      static_cast<size_t>(chunk) * sizeof(int32_t),
                      cudaMemcpyHostToDevice, h->stream);
      // Launch low-priority async SAM ingest BEFORE 52L forward pass so even single-chunk
      // 4K/8K prefill overlaps 100% of single-thread SAM work behind GPU matmuls & attention!
      if (h->sam_ready && h->use_sam) {
        sam_ingested_chunk = h->sam_pool.enqueue_ingest_async(slot_id, h->d_tok_ids, chunk, h->stream);
      }

#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
      if (h->is_kivi2_mode()) h->kivi2_rt.last_commit_ok = true;
#endif
      h->enqueue_base_layers(
          slot_id, h->d_tok_ids, /*embeds_already_in_dh=*/false, chunk,
          /*d_pos0=*/nullptr, pos,
          /*capture_taps=*/chunk_needs_taps,
          /*stage_swa_for_spec=*/false,
          /*n_splits_override=*/0, h->stream,
          /*use_tree_mask=*/false, nullptr, nullptr, false, false,
          /*tap_skip=*/skip);
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
      if (h->is_kivi2_mode() && !h->kivi2_rt.last_commit_ok) {
        std::fprintf(stderr, "[glimmer:kivi2] ERROR: commit_staged_chunk failed (OOM / > max_blk64) slot=%d pos=%d chunk=%d\n",
                     slot_id, pos, chunk);
        return GLIMMER_ERR_OOM;
      }
      if (h->is_nope_kv_mode() && h->narmer_bounded_global_vmm) {
        auto& ns = h->nope_slots[slot_id];
        const auto& c = ns.frame.cfg;
        if (ns.anchor_len < c.anchor_cap) {
          ns.anchor_len += chunk;
          if (h->is_narmer_orbital_mode() && ns.anchor_len == c.anchor_cap) {
            if (!h->seal_nope_anchor_if_ready(slot_id, h->stream)) return GLIMMER_ERR_CUDA;
          }
        } else {
          ns.window_len += chunk;
        }
        ns.ingested_pos = pos + chunk;
        ns.frame.active_len = ns.active_frame_len();
      }
#endif
      if (is_last_iter && h->d_slot_last_hidden != nullptr) {
        const __nv_bfloat16* last_h =
            h->d_x_norm + static_cast<int64_t>(chunk - 1) * kHidden;
        cudaMemcpyAsync(
            h->d_slot_last_hidden + static_cast<size_t>(slot_id) * kHidden,
            last_h,
            static_cast<size_t>(kHidden) * sizeof(__nv_bfloat16),
            cudaMemcpyDeviceToDevice, h->stream);
        captured_last_hidden = true;
      }
    }

    if (chunk_needs_taps && cnt > 0) {
      // Both TP and single-GPU shift capture source by `skip` so d_df2_taps stays bounded at df2_taps_cap rows.
      const float* taps_base = h->d_df2_taps;
      // Guard against DFlash2 scratch path (`64 < cnt <= max_m_scratch`) where W4A16 TMA fallback expects BF16:
      // sub-chunk <= 64 keeps TMA48 FP16 fast path; cnt > max_m_scratch uses weight-stationary 512-tok prefill!
      if (cnt > 64 && cnt <= h->dflash.max_m_scratch) {
        for (int32_t off = 0; off < cnt; off += 64) {
          const int32_t sub = std::min<int32_t>(64, cnt - off);
          h->dflash.enqueue_inject_context_kv(
              slot_id, taps_base + static_cast<size_t>(off) * kDFlashTaps * kHidden,
              sub, nullptr, pos + skip + off,
              h->df2_is_neutr, h->df2_spline_tbl, h->stream);
        }
      } else {
        h->dflash.enqueue_inject_context_kv(
            slot_id, taps_base, cnt, nullptr, pos + skip,
            h->df2_is_neutr, h->df2_spline_tbl, h->stream);
      }
    }
    if (h->sam_ready && h->use_sam && !sam_ingested_chunk) {
      if (!h->sam_pool.enqueue_ingest_async(slot_id, tok_dev_for_sam, chunk, h->stream)) {
        h->sam_pool.enqueue_ingest(slot_id, tok_dev_for_sam, chunk, h->stream);
      }
    }
    if (is_last_chunk && h->lm0kl_frspec_ready && tok_dev_for_sam != nullptr && chunk > 0) {
      (void)h->lm0kl_frspec.update_dynamic_prompt_tokens(
          glimmer_lmhead_0kl::LmWeightView::from_nvfp4_matrix(h->lm_head),
          tok_dev_for_sam, chunk, h->stream, /*reset_existing=*/(slot_id == 0));
    }
    if (dynctx_on) {
      h->dynctx.ingest_and_pack_gpu(lmv, slot_id, h->d_tok_ids, chunk, h->stream);
    }
    if (is_last_chunk && !h->is_tp()) {
      if (h->slot_needs_wave8_penalties(slot_id)) {
        h->wave8_update_penalty_history(slot_id, tokens, n_tokens);
      }
      const __nv_bfloat16* last_h =
          h->d_x_norm + static_cast<int64_t>(chunk - 1) * kHidden;
      h->enqueue_lm_head(last_h, 1, slot_id,
                         /*materialize_logits=*/(out_logits_or_null != nullptr),
                         /*need_argmax=*/true, h->stream, nullptr, nullptr,
                         /*allow_hyperdrive_shortlist=*/(out_logits_or_null == nullptr));
    }
    pos  += chunk;
    done += chunk;
  }

#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
  if (final_chunk && photon_stats_on) {
    auto& ph = h->w12_photon;
    std::fprintf(stderr,
        "[glimmer:8086] PHOTON stats: slot=%d windows=%lld compressed_toks=%lld exact_toks=%lld "
        "refresh_spans=%lld refresh_toks=%lld salience_spans=%lld prompt_end=%d tail_exact=%d C=%u "
        "(cumulative windows=%llu compressed_toks=%llu refresh_spans=%llu refresh_toks=%llu salience_spans=%llu)%s\n",
        slot_id,
        static_cast<long long>(ph.slot_windows[slot_id]),
        static_cast<long long>(ph.slot_comp_toks[slot_id]),
        static_cast<long long>(ph.slot_exact_toks[slot_id]),
        static_cast<long long>(ph.slot_refresh_spans[slot_id]),
        static_cast<long long>(ph.slot_refresh_toks[slot_id]),
        static_cast<long long>(ph.slot_salience_spans[slot_id]),
        pos, ph.tail_exact, ph.hdr.compress_factor,
        static_cast<unsigned long long>(ph.total_windows),
        static_cast<unsigned long long>(ph.total_comp_toks),
        static_cast<unsigned long long>(ph.total_refresh_spans),
        static_cast<unsigned long long>(ph.total_refresh_toks),
        static_cast<unsigned long long>(ph.total_salience_spans),
        photon_inf_ok ? "" : " [Glimmer-PHOTON inactive: mode/tier unsupported]");
    ph.reset_slot_stats(slot_id);
  }
#endif

  if (!final_chunk) {
    h->slot_seq_len[slot_id] = pos;
    h->slot_sam_len[slot_id] = pos;
    if (static_cast<size_t>(slot_id) < h->slot_last_hidden_valid.size()) {
      h->slot_last_hidden_valid[static_cast<size_t>(slot_id)] = captured_last_hidden ? 1u : 0u;
    }
    if (static_cast<size_t>(slot_id) < h->slot_last_hidden_seq_len.size()) {
      h->slot_last_hidden_seq_len[static_cast<size_t>(slot_id)] = captured_last_hidden ? pos : 0;
    }
    if (static_cast<size_t>(slot_id) < h->slot_last_argmax_tok.size()) {
      h->slot_last_argmax_tok[static_cast<size_t>(slot_id)] = -1;
    }
    h->record_slot_tokens(slot_id, tokens, n_tokens);
    const auto t1 = GlimmerHandle::Clock::now();
    h->prefill_ms_total     += std::chrono::duration<double, std::milli>(t1 - t0).count();
    h->prefill_tokens_total += static_cast<uint64_t>(n_tokens);
    return GLIMMER_OK;
  }

  if (h->has_dflash) h->dflash.rollback_kv(slot_id, pos, h->stream);
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
  if (!h->is_tp() && h->is_nope_kv_mode()) {
    h->sync_nope_slot_from_kv(slot_id, pos, h->stream);
  }
#endif

  // Audit #7 Bug B: Ingest prefill's first emitted token `next_tok` into SAM when greedy
  // (closing 1-token seam gap between prompt end and first decode round!)
  const bool ingested_first_emitted = (h->sam_ready && h->use_sam && out_logits_or_null == nullptr);
  if (ingested_first_emitted) {
    h->sam_pool.enqueue_ingest(slot_id, h->d_argmax_ids, 1, h->stream);
  } else if (h->sam_ready && h->use_sam) {
    h->sam_pool.wait_async_ingest(slot_id, h->stream);
  }
  if (dynctx_on && out_logits_or_null == nullptr) {
    h->dynctx.ingest_and_pack_gpu(lmv, slot_id, h->d_argmax_ids, 1, h->stream, 64);
  }

  GlimmerWave8TopLogprobsResult h_pf_lp{};
  const bool w8_pf_lp = h->slot_needs_wave8_logprobs(slot_id);
  if (w8_pf_lp) {
    h->enqueue_wave8_extract_top_logprobs_single(slot_id, h->d_logits, h->d_argmax_ids, 1.0f, h->stream, &h_pf_lp);
  }

  if (no_sync) {
    const cudaError_t ce_cpy = cudaMemcpyAsync(
        h->d_argmax_ids + kMaxSlots + slot_id,
        h->d_argmax_ids,
        sizeof(int32_t),
        cudaMemcpyDeviceToDevice,
        h->stream);
    if (ce_cpy != cudaSuccess) {
      std::fprintf(stderr, "[glimmer] CUDA D2D burst token stage error at line %d: %s\n",
                   __LINE__, cudaGetErrorString(ce_cpy));
      return GLIMMER_ERR_CUDA;
    }
    h->slot_seq_len[slot_id] = pos;
    h->slot_sam_len[slot_id] = ingested_first_emitted ? (pos + 1) : pos;
    if (static_cast<size_t>(slot_id) < h->slot_last_hidden_valid.size()) {
      h->slot_last_hidden_valid[static_cast<size_t>(slot_id)] = captured_last_hidden ? 1u : 0u;
    }
    if (static_cast<size_t>(slot_id) < h->slot_last_hidden_seq_len.size()) {
      h->slot_last_hidden_seq_len[static_cast<size_t>(slot_id)] = captured_last_hidden ? pos : 0;
    }
    if (static_cast<size_t>(slot_id) < h->slot_last_argmax_tok.size()) {
      h->slot_last_argmax_tok[static_cast<size_t>(slot_id)] = -1;
    }
    h->record_slot_tokens(slot_id, tokens, n_tokens);
    const auto t1 = GlimmerHandle::Clock::now();
    h->prefill_ms_total     += std::chrono::duration<double, std::milli>(t1 - t0).count();
    h->prefill_tokens_total += static_cast<uint64_t>(n_tokens);
    return GLIMMER_OK;
  }

  int32_t next_tok = -1;
  cudaMemcpyAsync(&next_tok, h->d_argmax_ids, sizeof(int32_t), cudaMemcpyDeviceToHost, h->stream);
  if (out_logits_or_null != nullptr) {
    cudaMemcpyAsync(out_logits_or_null, h->d_logits,
                    static_cast<size_t>(h->cfg.vocab_size) * sizeof(float),
                    cudaMemcpyDeviceToHost, h->stream);
  }
  {
    const cudaError_t ce_sync = cudaStreamSynchronize(h->stream);
    if (ce_sync != cudaSuccess) {
      std::fprintf(stderr, "[glimmer] CUDA sync error at line %d: %s\n", __LINE__, cudaGetErrorString(ce_sync));
      return GLIMMER_ERR_CUDA;
    }
  }
  if (next_tok < 0 || next_tok >= h->cfg.vocab_size) return GLIMMER_ERR_STATE;

  if (w8_pf_lp) {
    h->wave8_push_top_logprob_host(slot_id, h_pf_lp);
  }
  if (h->slot_needs_wave8_warp_pda(slot_id) && !h->wave8_advance_pda_after_emit(slot_id, next_tok)) {
    return GLIMMER_ERR_STATE;
  }
  h->slot_seq_len[slot_id] = pos;
  h->slot_sam_len[slot_id] = ingested_first_emitted ? (pos + 1) : pos;
  {
    const bool unconstrained_greedy =
        (out_logits_or_null == nullptr) && !has_mask && !w8_pen && !w8_pda;
    if (static_cast<size_t>(slot_id) < h->slot_last_hidden_valid.size()) {
      h->slot_last_hidden_valid[static_cast<size_t>(slot_id)] = captured_last_hidden ? 1u : 0u;
    }
    if (static_cast<size_t>(slot_id) < h->slot_last_hidden_seq_len.size()) {
      h->slot_last_hidden_seq_len[static_cast<size_t>(slot_id)] = captured_last_hidden ? pos : 0;
    }
    if (static_cast<size_t>(slot_id) < h->slot_last_argmax_tok.size()) {
      h->slot_last_argmax_tok[static_cast<size_t>(slot_id)] =
          (captured_last_hidden && unconstrained_greedy) ? next_tok : -1;
    }
  }
  h->record_slot_tokens(slot_id, tokens, n_tokens);

  const auto t1 = GlimmerHandle::Clock::now();
  h->prefill_ms_total     += std::chrono::duration<double, std::milli>(t1 - t0).count();
  h->prefill_tokens_total += static_cast<uint64_t>(n_tokens);
  return next_tok;
}

GLIMMER_API int32_t glimmer_slot_prefill_chunk(
    GlimmerHandle* h,
    int32_t slot_id,
    const int32_t* tokens,
    int32_t n_tokens,
    int32_t total_prompt_end,
    int32_t is_final_chunk,
    float* out_logits_or_null) {
  return glimmer_slot_prefill_chunk_impl(
      h, slot_id, tokens, n_tokens, total_prompt_end, is_final_chunk, out_logits_or_null, false);
}

GLIMMER_API int32_t glimmer_slot_prefill_chunk_nosync(
    GlimmerHandle* h,
    int32_t slot_id,
    const int32_t* tokens,
    int32_t n_tokens,
    int32_t total_prompt_end,
    int32_t is_final_chunk) {
  return glimmer_slot_prefill_chunk_impl(
      h, slot_id, tokens, n_tokens, total_prompt_end, is_final_chunk, nullptr, is_final_chunk != 0);
}

GLIMMER_API int32_t glimmer_prefill_burst_sync(
    GlimmerHandle* h,
    const int32_t* slot_ids,
    int32_t n_slots,
    int32_t* out_next_toks) {
  using namespace glimmer_engine;
  if (!h || !slot_ids || !out_next_toks || n_slots < 0 || n_slots > kMaxSlots) {
    return GLIMMER_ERR_INVALID_ARG;
  }
  if (h->sleep_level > 0) return GLIMMER_ERR_STATE;
  if (n_slots == 0) return GLIMMER_OK;
  for (int32_t i = 0; i < n_slots; ++i) {
    if (slot_ids[i] < 0 || slot_ids[i] >= h->max_slots || slot_ids[i] >= kMaxSlots) {
      return GLIMMER_ERR_INVALID_ARG;
    }
  }
  int32_t h_all[kMaxSlots]{};
  const cudaError_t ce_cpy = cudaMemcpyAsync(
      h_all, h->d_argmax_ids + kMaxSlots,
      static_cast<size_t>(kMaxSlots) * sizeof(int32_t),
      cudaMemcpyDeviceToHost, h->stream);
  if (ce_cpy != cudaSuccess) {
    std::fprintf(stderr, "[glimmer] CUDA burst D2H error at line %d: %s\n", __LINE__, cudaGetErrorString(ce_cpy));
    return GLIMMER_ERR_CUDA;
  }
  const cudaError_t ce_sync = cudaStreamSynchronize(h->stream);
  if (ce_sync != cudaSuccess) {
    std::fprintf(stderr, "[glimmer] CUDA burst sync error at line %d: %s\n", __LINE__, cudaGetErrorString(ce_sync));
    return GLIMMER_ERR_CUDA;
  }
  for (int32_t i = 0; i < n_slots; ++i) {
    const int32_t sid = slot_ids[i];
    const int32_t tok = h_all[sid];
    const bool ok_tok = (tok >= 0 && tok < h->cfg.vocab_size);
    out_next_toks[i] = ok_tok ? tok : GLIMMER_ERR_STATE;
    if (ok_tok && h->has_valid_last_hidden(sid) &&
        static_cast<size_t>(sid) < h->slot_last_argmax_tok.size()) {
      h->slot_last_argmax_tok[static_cast<size_t>(sid)] = tok;
    }
  }
  return GLIMMER_OK;
}

GLIMMER_API int32_t glimmer_slot_prefill(
    GlimmerHandle* h,
    int32_t slot_id,
    const int32_t* tokens,
    int32_t n_tokens,
    float* out_logits_or_null) {
  if (!h || !tokens || n_tokens <= 0 || slot_id < 0 || slot_id >= h->max_slots) {
    return GLIMMER_ERR_INVALID_ARG;
  }
  const int32_t total_end = static_cast<int32_t>(
      std::min<int64_t>(h->max_ctx, static_cast<int64_t>(h->slot_seq_len[slot_id]) + n_tokens));
  return glimmer_slot_prefill_chunk(
      h, slot_id, tokens, n_tokens, total_end, 1, out_logits_or_null);
}

GLIMMER_API int32_t glimmer_prefill(
    GlimmerHandle* h,
    const int32_t* tokens,
    int32_t n_tokens,
    float* out_logits_or_null) {
  return glimmer_slot_prefill(h, 0, tokens, n_tokens, out_logits_or_null);
}

GLIMMER_API int32_t glimmer_prefill_vlm(
    GlimmerHandle* h,
    int32_t slot_id,
    const int32_t* tokens,
    int32_t n_tokens,
    const float* pixel_patches,
    int32_t n_patches,
    const int32_t* grid_thw,
    int32_t n_media,
    int32_t is_video,
    float* out_logits_or_null) {
  using namespace glimmer_engine;
  if (!h || !tokens || n_tokens <= 0 || slot_id < 0 || slot_id >= h->max_slots) {
    return GLIMMER_ERR_INVALID_ARG;
  }
  if (h->sleep_level > 0) return GLIMMER_ERR_STATE;
  if (n_media <= 0 || !pixel_patches || !grid_thw || n_patches <= 0) {
    return glimmer_slot_prefill(h, slot_id, tokens, n_tokens, out_logits_or_null);
  }
  if (!h->has_vit || !h->vit.indexed) return GLIMMER_ERR_UNSUPPORTED;

  if (slot_id == 0) h->flush_pending_ar_taps_slot0();
  const int32_t start_pos = h->slot_seq_len[slot_id];
  const int32_t end_pos   = start_pos + n_tokens;
  if (end_pos > h->max_ctx) return GLIMMER_ERR_STATE;
  if (h->wave8_pda_is_dead_or_desynced(slot_id)) return GLIMMER_ERR_STATE;
  if (h->is_tp()) {
    if (!h->tp->ensure_slot_capacity(slot_id, end_pos)) return GLIMMER_ERR_OOM;
  } else {
    if (!h->ensure_kv_cap_for_mode(slot_id, end_pos, h->stream)) {
      return GLIMMER_ERR_OOM;
    }
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
    if (h->is_qsa4m_mode() && h->qsa4m.ready) {
      if (!h->qsa4m.ensure_slot_capacity(slot_id, end_pos, h->stream)) return GLIMMER_ERR_OOM;
    } else if (h->is_superluminal_tier() && h->kv_mode == GLIMMER_KV_QSA && h->qsa_cache.ready) {
      if (!h->qsa_cache.ensure_slot_capacity(slot_id, end_pos, h->stream)) return GLIMMER_ERR_OOM;
    }
#endif
  }

  // Strict gt, gh, gw > 0 validation + int64_t overflow check!
  int64_t total_vis_toks_64 = 0;
  int64_t total_patches_64  = 0;
  for (int32_t m = 0; m < n_media; ++m) {
    const int32_t gt = grid_thw[m * 3 + 0];
    const int32_t gh = grid_thw[m * 3 + 1];
    const int32_t gw = grid_thw[m * 3 + 2];
    if (gt <= 0 || gh <= 0 || gw <= 0) return GLIMMER_ERR_INVALID_ARG;
    const int64_t prod_ghw = static_cast<int64_t>(gh) * static_cast<int64_t>(gw);
    if (prod_ghw > static_cast<int64_t>(n_patches) ||
        static_cast<int64_t>(gt) > (static_cast<int64_t>(n_patches) - total_patches_64) / prod_ghw) {
      return GLIMMER_ERR_INVALID_ARG;
    }
    const int32_t n_out = is_video ? h->vit.calc_video_tokens(gt, gh, gw)
                                   : h->vit.calc_image_tokens(gt, gh, gw);
    if (n_out <= 0) return GLIMMER_ERR_INVALID_ARG;
    total_vis_toks_64 += static_cast<int64_t>(n_out);
    total_patches_64  += static_cast<int64_t>(gt) * prod_ghw;
    if (total_vis_toks_64 > static_cast<int64_t>(h->max_ctx)) return GLIMMER_ERR_INVALID_ARG;
  }
  if (total_patches_64 > static_cast<int64_t>(n_patches)) return GLIMMER_ERR_INVALID_ARG;
  const int32_t total_vis_toks = static_cast<int32_t>(total_vis_toks_64);

  __nv_bfloat16* d_vis_all = nullptr;
  if (cudaMalloc(&d_vis_all,
                 static_cast<size_t>(total_vis_toks) * kHidden * sizeof(__nv_bfloat16)) != cudaSuccess) {
    return GLIMMER_ERR_OOM;
  }

  // Deterministic host-RAM SHA-256 VisionCache (default OFF = 0 MiB; 0 B persistent GPU VRAM):
  // Cache hits skip both ScopedVitStage weight staging and 50-layer ViT-G/14 compute with bit-exact BF16 output.
  const int64_t patch_dim = static_cast<int64_t>(h->vit.cfg.patch_dim());
  const bool use_vcache = h->vit.vision_cache.is_enabled();
  std::vector<int32_t> media_out(static_cast<size_t>(n_media), 0);
  std::vector<int64_t> media_vis_off(static_cast<size_t>(n_media), 0);
  std::vector<int64_t> media_patch_off(static_cast<size_t>(n_media), 0);
  std::vector<uint8_t> media_hit(static_cast<size_t>(n_media), 0u);
  std::vector<neutr_vision::Sha256Digest> media_keys;
  if (use_vcache) media_keys.resize(static_cast<size_t>(n_media));

  {
    int64_t vis_off = 0, patch_off = 0;
    const uint64_t vit_fp = use_vcache ? h->vit.vision_cache_fingerprint() : 0ULL;
    std::vector<uint16_t> hit_buf;
    for (int32_t m = 0; m < n_media; ++m) {
      const int32_t gt = grid_thw[m * 3 + 0];
      const int32_t gh = grid_thw[m * 3 + 1];
      const int32_t gw = grid_thw[m * 3 + 2];
      const int32_t n_out = is_video ? h->vit.calc_video_tokens(gt, gh, gw)
                                     : h->vit.calc_image_tokens(gt, gh, gw);
      media_out[static_cast<size_t>(m)]       = n_out;
      media_vis_off[static_cast<size_t>(m)]   = vis_off;
      media_patch_off[static_cast<size_t>(m)] = patch_off;
      const int64_t item_patches = static_cast<int64_t>(gt) * static_cast<int64_t>(gh) * static_cast<int64_t>(gw);
      if (use_vcache) {
        const size_t n_floats = static_cast<size_t>(item_patches * patch_dim);
        media_keys[static_cast<size_t>(m)] = neutr_vision::compute_media_key(
            vit_fp, gt, gh, gw, is_video != 0,
            pixel_patches + static_cast<size_t>(patch_off * patch_dim), n_floats);
        if (h->vit.vision_cache.lookup(media_keys[static_cast<size_t>(m)], n_out, hit_buf) &&
            hit_buf.size() == static_cast<size_t>(n_out) * static_cast<size_t>(kHidden)) {
          if (cudaMemcpy(d_vis_all + static_cast<size_t>(vis_off) * kHidden,
                         hit_buf.data(),
                         hit_buf.size() * sizeof(uint16_t),
                         cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaFree(d_vis_all);
            return GLIMMER_ERR_CUDA;
          }
          media_hit[static_cast<size_t>(m)] = 1u;
        }
      }
      vis_off   += n_out;
      patch_off += item_patches;
    }
  }

  bool any_miss = false;
  for (int32_t m = 0; m < n_media; ++m) {
    if (media_hit[static_cast<size_t>(m)] == 0u) {
      any_miss = true;
      break;
    }
  }

  if (any_miss) {
    // Stage ViT weights once across missed media items in this batch via ScopedVitStage.
    {
      glimmer::GlimmerVitRuntime::ScopedVitStage vit_stage(h->vit);
      for (int32_t m = 0; m < n_media; ++m) {
        if (media_hit[static_cast<size_t>(m)] != 0u) continue;
        const int32_t gt = grid_thw[m * 3 + 0];
        const int32_t gh = grid_thw[m * 3 + 1];
        const int32_t gw = grid_thw[m * 3 + 2];
        const int32_t n_out = h->vit.encode_patches_to_device(
            pixel_patches + static_cast<size_t>(media_patch_off[static_cast<size_t>(m)] * patch_dim),
            gt, gh, gw, is_video != 0,
            d_vis_all + static_cast<size_t>(media_vis_off[static_cast<size_t>(m)]) * kHidden,
            h->stream);
        if (n_out <= 0) { cudaFree(d_vis_all); return GLIMMER_ERR_CUDA; }
      }
    }
    // With resident ViT weights the encodes above return before the GPU finishes (the
    // output reaches h->stream through an event). Wait here so the decoder prefill clock
    // below (prefill_ms_total) does not absorb the ViT GPU time: the server reports
    // (multimodal prefill wall - decoder prefill) as the ViT cost. h->stream already
    // waits on the same event, so this adds only host launch latency.
    if (!h->vit.wait_encode_complete()) { cudaFree(d_vis_all); return GLIMMER_ERR_CUDA; }

    if (use_vcache) {
      std::vector<uint16_t> miss_buf;
      for (int32_t m = 0; m < n_media; ++m) {
        if (media_hit[static_cast<size_t>(m)] != 0u) continue;
        const int32_t n_out = media_out[static_cast<size_t>(m)];
        const size_t n_u16  = static_cast<size_t>(n_out) * static_cast<size_t>(kHidden);
        miss_buf.resize(n_u16);
        if (cudaMemcpy(miss_buf.data(),
                       d_vis_all + static_cast<size_t>(media_vis_off[static_cast<size_t>(m)]) * kHidden,
                       n_u16 * sizeof(uint16_t),
                       cudaMemcpyDeviceToHost) == cudaSuccess) {
          (void)h->vit.vision_cache.insert(
              media_keys[static_cast<size_t>(m)], n_out, miss_buf.data(), n_u16);
        }
      }
    }
  }

  const int32_t target_tok = is_video ? h->cfg.video_token_id : h->cfg.image_token_id;
  std::vector<int32_t> ph_positions;
  ph_positions.reserve(static_cast<size_t>(total_vis_toks));
  for (int32_t i = 0; i < n_tokens; ++i) {
    if (tokens[i] == target_tok) ph_positions.push_back(i);
  }
  const int32_t n_splice_total = std::min<int32_t>(static_cast<int32_t>(ph_positions.size()), total_vis_toks);

  int32_t* d_dst_pos = nullptr;
  if (n_splice_total > 0) {
    if (cudaMalloc(&d_dst_pos, static_cast<size_t>(h->prefill_chunk_cap) * sizeof(int32_t)) != cudaSuccess) {
      cudaFree(d_vis_all);
      return GLIMMER_ERR_OOM;
    }
  }

  const int32_t df2_win_start = std::max<int32_t>(0, end_pos - GLIMMER_DFLASH_SLIDING_WINDOW);
  const auto lmv = h->lm_weight_view();
  const bool dynctx_on = h->is_superluminal_tier() && h->dynctx.active;

  const auto t0 = GlimmerHandle::Clock::now();
  int32_t pos = start_pos, done = 0, ph_cursor = 0;

  while (done < n_tokens) {
    const int32_t chunk = std::min<int32_t>(h->prefill_chunk_cap, n_tokens - done);
    const bool is_last_chunk = (done + chunk == n_tokens);
    const bool chunk_needs_taps = h->has_dflash && (pos + chunk > df2_win_start);
    const int32_t skip = chunk_needs_taps ? std::max<int32_t>(0, df2_win_start - pos) : 0;
    const int32_t cnt  = chunk_needs_taps ? (chunk - skip) : 0;

    cudaMemcpyAsync(h->d_tok_ids, tokens + done,
                    static_cast<size_t>(chunk) * sizeof(int32_t),
                    cudaMemcpyHostToDevice, h->stream);
    glimmer_tc::embed_gather_nvfp4(
        h->embed_tokens, h->d_tok_ids, chunk, nullptr, h->d_h,
        h->cfg.rms_norm_eps, h->stream);

    std::vector<int32_t> chunk_rel_pos;
    const int32_t vis_chunk_start = ph_cursor;
    while (ph_cursor < n_splice_total && ph_positions[ph_cursor] < done + chunk) {
      chunk_rel_pos.push_back(ph_positions[ph_cursor] - done);
      ++ph_cursor;
    }
    if (!chunk_rel_pos.empty()) {
      cudaMemcpyAsync(d_dst_pos, chunk_rel_pos.data(),
                      chunk_rel_pos.size() * sizeof(int32_t),
                      cudaMemcpyHostToDevice, h->stream);
      glimmer::scatter_vision_embeds_bf16(
          h->d_h,
          d_vis_all + static_cast<size_t>(vis_chunk_start) * kHidden,
          d_dst_pos, static_cast<int32_t>(chunk_rel_pos.size()),
          kHidden, h->stream);
    }

    const bool vlm_has_mask      = (h->d_logit_mask[slot_id] != nullptr);
    const bool vlm_must_mat      = (out_logits_or_null != nullptr) || vlm_has_mask;
    const bool vlm_use_neutr_cap = vlm_must_mat && h->use_neutr_splines && h->spline_bank.is_initialized();

    if (h->is_tp()) {
      __nv_bfloat16* vlm_tp_last_hid =
          (is_last_chunk && h->d_slot_last_hidden != nullptr)
              ? (h->d_slot_last_hidden + static_cast<size_t>(slot_id) * kHidden)
              : nullptr;
      if (!h->tp->run_prefill_chunk(
              slot_id, /*h_tokens=*/nullptr, /*r0_vlm_embeds_opt=*/h->d_h, chunk, pos,
              chunk_needs_taps, chunk_needs_taps ? h->d_df2_taps : nullptr,
              /*compute_last_lm=*/is_last_chunk,
              /*materialize_logits=*/vlm_must_mat,
              /*apply_softcap=*/!vlm_use_neutr_cap,
              vlm_must_mat ? h->d_logits : nullptr,
              (vlm_has_mask || vlm_use_neutr_cap) ? nullptr : h->d_argmax_ids,
              (vlm_has_mask || vlm_use_neutr_cap) ? nullptr : h->d_argmax_vals,
              /*tap_skip=*/skip,
              /*df2_taps_cap=*/h->df2_taps_cap,
              nullptr,
              0ULL,
              vlm_tp_last_hid)) {
        if (d_dst_pos) cudaFree(d_dst_pos);
        cudaFree(d_vis_all);
        return GLIMMER_ERR_CUDA;
      }
      if (is_last_chunk) {
        if (vlm_use_neutr_cap) {
          (void)glimmer_neutr::launch_neutr_logit_softcap_f32(
              h->spline_bank, h->d_logits, h->d_logits, h->cfg.vocab_size, h->stream, true);
        }
        if (vlm_has_mask) {
          dim3 gm(static_cast<unsigned>((h->cfg.vocab_size + 255) / 256), 1u);
          k_glimmer_apply_logit_mask_f32<<<gm, 256, 0, h->stream>>>(
              h->d_logits, h->d_logit_mask[slot_id], h->logit_mask_words[slot_id], 1, h->cfg.vocab_size);
        }
        if (vlm_has_mask || vlm_use_neutr_cap) {
          k_glimmer_argmax_f32<<<1, 256, 0, h->stream>>>(
              h->d_logits, h->d_argmax_ids, h->d_argmax_vals, 1, h->cfg.vocab_size);
        }
      }
    } else {
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
      if (h->is_kivi2_mode()) h->kivi2_rt.last_commit_ok = true;
#endif
      h->enqueue_base_layers(
          slot_id, h->d_tok_ids, /*embeds_already_in_dh=*/true, chunk,
          nullptr, pos, chunk_needs_taps, false, 0, h->stream,
          false, nullptr, nullptr, false, false, skip);
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
      if (h->is_kivi2_mode() && !h->kivi2_rt.last_commit_ok) {
        if (d_dst_pos) cudaFree(d_dst_pos);
        cudaFree(d_vis_all);
        return GLIMMER_ERR_OOM;
      }
#endif
    }

    if (chunk_needs_taps && cnt > 0) {
      const float* taps_base = h->d_df2_taps;
      // Guard against DFlash2 scratch path (`64 < cnt <= max_m_scratch`) where W4A16 TMA fallback expects BF16:
      // sub-chunk <= 64 keeps TMA48 FP16 fast path; cnt > max_m_scratch uses weight-stationary 512-tok prefill!
      if (cnt > 64 && cnt <= h->dflash.max_m_scratch) {
        for (int32_t off = 0; off < cnt; off += 64) {
          const int32_t sub = std::min<int32_t>(64, cnt - off);
          h->dflash.enqueue_inject_context_kv(
              slot_id, taps_base + static_cast<size_t>(off) * kDFlashTaps * kHidden,
              sub, nullptr, pos + skip + off,
              h->df2_is_neutr, h->df2_spline_tbl, h->stream);
        }
      } else {
        h->dflash.enqueue_inject_context_kv(
            slot_id, taps_base, cnt, nullptr, pos + skip,
            h->df2_is_neutr, h->df2_spline_tbl, h->stream);
      }
    }
    if (h->sam_ready && h->use_sam) {
      if (!h->sam_pool.enqueue_ingest_async(slot_id, h->d_tok_ids, chunk, h->stream)) {
        h->sam_pool.enqueue_ingest(slot_id, h->d_tok_ids, chunk, h->stream);
      }
    }
    if (h->lm0kl_frspec_ready && h->d_tok_ids != nullptr && chunk > 0) {
      (void)h->lm0kl_frspec.update_dynamic_prompt_tokens(
          glimmer_lmhead_0kl::LmWeightView::from_nvfp4_matrix(h->lm_head),
          h->d_tok_ids, chunk, h->stream, /*reset_existing=*/(slot_id == 0 && pos == 0));
    }
    if (dynctx_on && !h->is_tp()) {
      h->dynctx.ingest_and_pack_gpu(lmv, slot_id, h->d_tok_ids, chunk, h->stream);
    }
    if (is_last_chunk && !h->is_tp()) {
      const __nv_bfloat16* last_h =
          h->d_x_norm + static_cast<int64_t>(chunk - 1) * kHidden;
      if (h->d_slot_last_hidden != nullptr) {
        cudaMemcpyAsync(
            h->d_slot_last_hidden + static_cast<size_t>(slot_id) * kHidden,
            last_h,
            static_cast<size_t>(kHidden) * sizeof(__nv_bfloat16),
            cudaMemcpyDeviceToDevice, h->stream);
      }
      h->enqueue_lm_head(last_h, 1, slot_id,
                         (out_logits_or_null != nullptr), true, h->stream, nullptr, nullptr,
                         (out_logits_or_null == nullptr));
    }
    pos  += chunk;
    done += chunk;
  }

  if (h->has_dflash) h->dflash.rollback_kv(slot_id, pos, h->stream);
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
  if (!h->is_tp() && h->is_nope_kv_mode()) {
    h->sync_nope_slot_from_kv(slot_id, pos, h->stream);
  }
#endif
  const bool ingested_first_emitted = (h->sam_ready && h->use_sam && out_logits_or_null == nullptr);
  if (ingested_first_emitted) {
    h->sam_pool.enqueue_ingest(slot_id, h->d_argmax_ids, 1, h->stream);
  } else if (h->sam_ready && h->use_sam) {
    h->sam_pool.wait_async_ingest(slot_id, h->stream);
  }
  if (dynctx_on && !h->is_tp() && out_logits_or_null == nullptr) {
    h->dynctx.ingest_and_pack_gpu(lmv, slot_id, h->d_argmax_ids, 1, h->stream, 64);
  }

  int32_t next_tok = -1;
  cudaMemcpyAsync(&next_tok, h->d_argmax_ids, sizeof(int32_t), cudaMemcpyDeviceToHost, h->stream);
  if (out_logits_or_null != nullptr) {
    cudaMemcpyAsync(out_logits_or_null, h->d_logits,
                    static_cast<size_t>(h->cfg.vocab_size) * sizeof(float),
                    cudaMemcpyDeviceToHost, h->stream);
  }
  const cudaError_t se = cudaStreamSynchronize(h->stream);
  if (d_dst_pos) cudaFree(d_dst_pos);
  cudaFree(d_vis_all);
  if (se != cudaSuccess) return GLIMMER_ERR_CUDA;

  h->slot_seq_len[slot_id] = pos;
  h->slot_sam_len[slot_id] = ingested_first_emitted ? (pos + 1) : pos;
  {
    const bool vlm_has_hid = (h->d_slot_last_hidden != nullptr);
    const bool vlm_unconstrained_greedy =
        (out_logits_or_null == nullptr) &&
        (h->d_logit_mask[slot_id] == nullptr) &&
        !h->slot_needs_wave8_penalties(slot_id) &&
        !h->slot_needs_wave8_warp_pda(slot_id);
    if (static_cast<size_t>(slot_id) < h->slot_last_hidden_valid.size()) {
      h->slot_last_hidden_valid[static_cast<size_t>(slot_id)] = vlm_has_hid ? 1u : 0u;
    }
    if (static_cast<size_t>(slot_id) < h->slot_last_hidden_seq_len.size()) {
      h->slot_last_hidden_seq_len[static_cast<size_t>(slot_id)] = vlm_has_hid ? pos : 0;
    }
    if (static_cast<size_t>(slot_id) < h->slot_last_argmax_tok.size()) {
      h->slot_last_argmax_tok[static_cast<size_t>(slot_id)] =
          (vlm_has_hid && vlm_unconstrained_greedy && next_tok >= 0 && next_tok < h->cfg.vocab_size)
              ? next_tok
              : -1;
    }
  }
  h->record_slot_tokens(slot_id, tokens, n_tokens);
  const auto t1 = GlimmerHandle::Clock::now();
  h->prefill_ms_total     += std::chrono::duration<double, std::milli>(t1 - t0).count();
  h->prefill_tokens_total += static_cast<uint64_t>(n_tokens);
  return next_tok;
}

GLIMMER_API int32_t glimmer_set_vision_cache_mb(GlimmerHandle* h, int32_t max_mb) {
  if (!h) return GLIMMER_ERR_INVALID_ARG;
  if (!h->vit.vision_cache.configure_mb(max_mb)) {
    return GLIMMER_ERR_INVALID_ARG;
  }
  return GLIMMER_OK;
}

GLIMMER_API int32_t glimmer_get_vision_cache_stats(
    const GlimmerHandle* h, GlimmerVisionCacheStats* out) {
  if (!h || !out) return GLIMMER_ERR_INVALID_ARG;
  const neutr_vision::VisionCacheSnapshot snap = h->vit.vision_cache.snapshot();
  out->enabled       = snap.enabled;
  out->entries       = snap.entries;
  out->max_bytes     = snap.max_bytes;
  out->current_bytes = snap.current_bytes;
  out->hits          = snap.hits;
  out->misses        = snap.misses;
  out->evictions     = snap.evictions;
  return GLIMMER_OK;
}

// -----------------------------------------------------------------------------
// 2b. Zero-Recapture CUDA VMM Sleep/Wake & Full-Prompt-Hit Zero-Layer Resume
//     (Unconditionally exported on BOTH :8085 lossless and :8086 superluminal!)
// -----------------------------------------------------------------------------

GLIMMER_API int32_t glimmer_sleep(GlimmerHandle* h, int32_t level) {
  if (!h || (level != 1 && level != 2)) return GLIMMER_ERR_INVALID_ARG;
  if (h->sleep_level > 0) return GLIMMER_OK;

  // Reset lightweight slot side-state on stream BEFORE draining & unmapping VMM KV.
  // None of these calls invalidate captured CUDA Graphs.
  h->hyperprefill_qsa_ws.reset_all();
  for (int32_t s = 0; s < h->max_slots; ++s) {
    if (h->has_dflash) h->dflash.reset_kv(s, h->stream);
    if (h->sam_ready)  h->sam_pool.reset_slot(s, h->stream);
    if (h->dynctx.active) h->dynctx.reset_slot(s, h->stream);
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
    if (h->nope_slots[s].frame.ready) {
      h->nope_slots[s].reset_slot(h->stream);
      h->init_narmer_prov_slot_tags(s, h->stream);
    }
    if (h->full_prov_bias.enabled) {
      (void)h->full_prov_bias.reset_slot(s, h->stream);
    }
    if (h->narmer_orbital.ready) h->narmer_orbital.evict_slot(s, h->nvme_pager);
    if (h->nvme_pager.is_initialized()) h->nvme_pager.evict_slot(s);
    if (h->orbital_ring.h_ring != nullptr && s < h->orbital_ring.n_slots &&
        h->kv_tier_commit_hash != 0ULL) {
      glimmer_qsa4m::host_clear_orbital_forced(
          &h->orbital_ring.h_ring[s], s, h->kv_tier_commit_hash);
    }
#endif
    h->reset_wave8_slot_state(s);
  }

  // Synchronize streams & device, and clear persisting L2 window BEFORE unmapping VMM KV.
  if (h->stream) {
    const cudaError_t se = cudaStreamSynchronize(h->stream);
    if (se != cudaSuccess) {
      std::fprintf(stderr, "[glimmer] glimmer_sleep stream sync failed: %s\n", cudaGetErrorString(se));
      return GLIMMER_ERR_CUDA;
    }
  }
  const cudaError_t de = cudaDeviceSynchronize();
  if (de != cudaSuccess) {
    std::fprintf(stderr, "[glimmer] glimmer_sleep device sync failed: %s\n", cudaGetErrorString(de));
    return GLIMMER_ERR_CUDA;
  }
  if (!h->is_tp()) {
    h->wave8_l2_policy.reset_window(h->stream);
  } else {
    (void)cudaCtxResetPersistingL2Cache();
    (void)cudaGetLastError();
  }

  // Evict & free all GPU prefix cache entries (d_swa, d_global, d_df2_k, d_df2_v, d_last_hidden).
  uint64_t reclaimed = 0ULL;
  for (auto& kvp : h->gpu_prefixes) {
    if (h->is_tp()) {
      // In TP mode, `swa_bytes` tracks per-rank KV bytes (reclaimed inside tp->sleep_vmm()).
      reclaimed += static_cast<uint64_t>(kvp.second.df2_kv_bytes);
      if (kvp.second.has_last_hidden && kvp.second.d_last_hidden != nullptr) {
        reclaimed += static_cast<uint64_t>(glimmer_engine::kHidden) * sizeof(__nv_bfloat16);
      }
    } else {
      reclaimed += static_cast<uint64_t>(kvp.second.total_bytes());
    }
    kvp.second.free_gpu();
  }
  h->gpu_prefixes.clear();
  h->gpu_prefix_used_bytes = 0;

  // Release ALL VMM physical KV chunks (`keep_pages = 0`) and trim free handle caches back to OS,
  // preserving every reserved `va_base` and every captured CUDA Graph (ZERO graph invalidation!).
  if (h->is_tp()) {
    reclaimed += h->tp->sleep_vmm();
  } else {
    const size_t kv_before = h->kv.vmm_pool.mapped_bytes() + h->kv.vmm_pool.cached_free_bytes();
    if (h->kv.global_vmm.active()) {
      for (int32_t s = 0; s < h->max_slots; ++s) {
        h->kv.global_vmm.release_slot(s, 0u);
      }
    }
    if (h->kv.swa_vmm.active()) {
      for (int32_t s = 0; s < h->max_slots; ++s) {
        h->kv.swa_vmm.release_slot(s, 0u);
      }
    }
    h->kv.vmm_pool.trim_free_cache();
    const size_t kv_after = h->kv.vmm_pool.mapped_bytes() + h->kv.vmm_pool.cached_free_bytes();
    if (kv_before > kv_after) reclaimed += static_cast<uint64_t>(kv_before - kv_after);

#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
    if (h->qsa4m.ready && h->qsa4m.vmm_active) {
      const size_t q4_before = h->qsa4m.vmm_pool.mapped_bytes() + h->qsa4m.vmm_pool.cached_free_bytes();
      for (int32_t s = 0; s < h->max_slots; ++s) {
        h->qsa4m.l1_vmm.release_slot(s, 0u);
        h->qsa4m.l2_vmm.release_slot(s, 0u);
        h->qsa4m.l3_vmm.release_slot(s, 0u);
      }
      h->qsa4m.vmm_pool.trim_free_cache();
      const size_t q4_after = h->qsa4m.vmm_pool.mapped_bytes() + h->qsa4m.vmm_pool.cached_free_bytes();
      if (q4_before > q4_after) reclaimed += static_cast<uint64_t>(q4_before - q4_after);
    }
    if (h->qsa_cache.ready && h->qsa_cache.vmm_active) {
      const size_t qc_before = h->qsa_cache.vmm_pool.mapped_bytes() + h->qsa_cache.vmm_pool.cached_free_bytes();
      for (int32_t s = 0; s < h->max_slots; ++s) {
        h->qsa_cache.blk_k_vmm.release_slot(s, 0u);
        h->qsa_cache.l2_vmm.release_slot(s, 0u);
      }
      h->qsa_cache.vmm_pool.trim_free_cache();
      const size_t qc_after = h->qsa_cache.vmm_pool.mapped_bytes() + h->qsa_cache.vmm_pool.cached_free_bytes();
      if (qc_before > qc_after) reclaimed += static_cast<uint64_t>(qc_before - qc_after);
    }
#endif
  }

  // Clear per-slot logical sequence & cached hidden/argmax state.
  for (int32_t s = 0; s < h->max_slots; ++s) {
    h->slot_seq_len[s] = 0;
    h->slot_sam_len[s] = 0;
    h->slot_tokens[s].clear();
    if (static_cast<size_t>(s) < h->slot_last_hidden_valid.size()) {
      h->slot_last_hidden_valid[static_cast<size_t>(s)] = 0u;
    }
    if (static_cast<size_t>(s) < h->slot_last_hidden_seq_len.size()) {
      h->slot_last_hidden_seq_len[static_cast<size_t>(s)] = 0;
    }
    if (static_cast<size_t>(s) < h->slot_last_argmax_tok.size()) {
      h->slot_last_argmax_tok[static_cast<size_t>(s)] = -1;
    }
    if (h->d_logit_mask[s] != nullptr) {
      cudaFree(h->d_logit_mask[s]);
      h->d_logit_mask[s] = nullptr;
      h->logit_mask_words[s] = 0;
    }
  }
  h->ar_tap_count          = 0;
  h->sleep_level           = level;
  h->sleep_reclaimed_bytes = reclaimed;
  return GLIMMER_OK;
}

GLIMMER_API int32_t glimmer_wake_up(GlimmerHandle* h) {
  if (!h) return GLIMMER_ERR_INVALID_ARG;
  if (h->sleep_level == 0) return GLIMMER_OK;

  // Re-prewarm VMM page 0 on prewarm slots (at the exact same preserved `va_base`!) with
  // ZERO CUDA Graph invalidation.
  if (h->is_tp()) {
    if (!h->tp->wake_vmm()) return GLIMMER_ERR_OOM;
  } else {
    if (h->kv.global_vmm.active() || h->kv.swa_vmm.active()) {
      const int32_t prewarm_n = std::max<int32_t>(1, std::min<int32_t>(h->max_slots, h->vmm_prewarm_slots));
      for (int32_t ws = 0; ws < prewarm_n; ++ws) {
        const bool ok = h->is_kivi2_mode()
                            ? h->kv.ensure_slot_swa_only(ws, h->stream)
                            : h->kv.ensure_slot_capacity(ws, 16, h->stream);
        if (!ok) {
          if (ws == 0) return GLIMMER_ERR_OOM;
          break;
        }
      }
    }
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
    if (h->is_qsa4m_mode() && h->qsa4m.ready && h->qsa4m.vmm_active) {
      if (!h->qsa4m.ensure_slot_capacity(0, 16, h->stream)) return GLIMMER_ERR_OOM;
    } else if (h->is_superluminal_tier() && h->kv_mode == GLIMMER_KV_QSA &&
               h->qsa_cache.ready && h->qsa_cache.vmm_active) {
      if (!h->qsa_cache.ensure_slot_capacity(0, 16, h->stream)) return GLIMMER_ERR_OOM;
    }
#endif

    // Restore persisting L2 cache policy window on `h->stream` if previously configured.
    if (h->l2_persist_win_bytes > 0 && h->kv.global_base_bytes() != nullptr) {
      const size_t limit_b =
          (h->l2_persist_hw_limit > 0) ? h->l2_persist_hw_limit : h->l2_persist_win_bytes;
      if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, limit_b) == cudaSuccess) {
        cudaStreamAttrValue attr{};
        attr.accessPolicyWindow.base_ptr  = h->kv.global_base_bytes();
        attr.accessPolicyWindow.num_bytes = h->l2_persist_win_bytes;
        attr.accessPolicyWindow.hitRatio  = 1.0f;
        attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
        attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;
        if (cudaStreamSetAttribute(h->stream, cudaStreamAttributeAccessPolicyWindow, &attr) == cudaSuccess) {
          const auto& dev_prof = glimmer_hw::glimmer_device_profile();
          h->wave8_l2_policy.seed_cached_window(
              dev_prof.device_id,
              h->wave8_l2_policy.policy_epoch,
              h->l2_persist_win_bytes,
              h->stream,
              h->kv.global_base_bytes(),
              h->l2_persist_win_bytes,
              1.0f);
        } else {
          (void)cudaGetLastError();
        }
      } else {
        (void)cudaGetLastError();
      }
    }

    if (h->stream) {
      const cudaError_t se = cudaStreamSynchronize(h->stream);
      if (se != cudaSuccess) {
        std::fprintf(stderr, "[glimmer] glimmer_wake_up stream sync failed: %s\n", cudaGetErrorString(se));
        return GLIMMER_ERR_CUDA;
      }
    }
  }

  h->sleep_level           = 0;
  h->sleep_reclaimed_bytes = 0ULL;
  return GLIMMER_OK;
}

GLIMMER_API int32_t glimmer_is_sleeping(const GlimmerHandle* h) {
  return h ? h->sleep_level : GLIMMER_ERR_INVALID_ARG;
}

GLIMMER_API int32_t glimmer_slot_resume_lm_head(
    GlimmerHandle* h, int32_t slot_id, float* out_logits_or_null) {
  using namespace glimmer_engine;
  if (!h || h->sleep_level != 0 || slot_id < 0 || slot_id >= h->max_slots) {
    return GLIMMER_ERR_INVALID_ARG;
  }
  if (!h->has_valid_last_hidden(slot_id)) {
    return GLIMMER_ERR_INVALID_ARG;
  }
  if (h->wave8_pda_is_dead_or_desynced(slot_id)) {
    return GLIMMER_ERR_STATE;
  }

  const int32_t pos        = h->slot_seq_len[slot_id];
  const auto lmv           = h->lm_weight_view();
  const bool dynctx_on     = !h->is_tp() && h->is_superluminal_tier() && h->dynctx.active;
  const bool has_mask      = (h->d_logit_mask[slot_id] != nullptr);
  const bool w8_pen        = h->slot_needs_wave8_penalties(slot_id);
  const bool w8_pda        = h->slot_needs_wave8_warp_pda(slot_id);
  const bool w8_lp         = h->slot_needs_wave8_logprobs(slot_id);
  const bool must_mat      = (out_logits_or_null != nullptr) || has_mask || w8_pen || w8_pda || w8_lp;
  const bool use_neutr_cap = must_mat && h->use_neutr_splines && h->spline_bank.is_initialized();
  const bool post_argmax   = has_mask || use_neutr_cap || w8_pen || w8_pda;
  const bool unconstrained_greedy =
      (out_logits_or_null == nullptr) && !has_mask && !w8_pen && !w8_pda;

  if (w8_pen && !h->slot_pen_hist_synced[slot_id]) {
    h->wave8_rebuild_penalty_history(slot_id);
  }

  const __nv_bfloat16* cached_h =
      h->d_slot_last_hidden + static_cast<size_t>(slot_id) * kHidden;

  // Run ONLY the LM-Head (0 transformer layers!) on the cached 13 KiB post-RMSNorm hidden vector.
  if (h->is_tp()) {
    if (!h->tp->run_lm_head_from_hidden(
            cached_h,
            /*materialize_logits=*/must_mat,
            /*apply_softcap=*/!use_neutr_cap,
            must_mat ? h->d_logits : nullptr,
            post_argmax ? nullptr : h->d_argmax_ids,
            post_argmax ? nullptr : h->d_argmax_vals)) {
      return GLIMMER_ERR_CUDA;
    }
    if (use_neutr_cap) {
      (void)glimmer_neutr::launch_neutr_logit_softcap_f32(
          h->spline_bank, h->d_logits, h->d_logits, h->cfg.vocab_size, h->stream, true);
    }
    if (has_mask) {
      dim3 gm(static_cast<unsigned>((h->cfg.vocab_size + 255) / 256), 1u);
      k_glimmer_apply_logit_mask_f32<<<gm, 256, 0, h->stream>>>(
          h->d_logits, h->d_logit_mask[slot_id], h->logit_mask_words[slot_id], 1, h->cfg.vocab_size);
    }
    if (w8_pen) {
      h->enqueue_wave8_apply_penalties_single(slot_id, h->d_logits, h->stream);
    }
    if (w8_pda) {
      h->enqueue_wave8_apply_warp_pda_mask(slot_id, h->d_logits, h->stream);
    }
    if (post_argmax) {
      k_glimmer_argmax_f32<<<1, 256, 0, h->stream>>>(
          h->d_logits, h->d_argmax_ids, h->d_argmax_vals, 1, h->cfg.vocab_size);
    }
  } else {
    h->enqueue_lm_head(
        cached_h, /*M_lm=*/1, slot_id,
        /*materialize_logits=*/(out_logits_or_null != nullptr),
        /*need_argmax=*/true, h->stream, nullptr, nullptr,
        /*allow_hyperdrive_shortlist=*/(out_logits_or_null == nullptr));
  }

  // Match glimmer_slot_prefill_chunk_impl: ingest emitted token into SAM/DynCtx when greedy
  // (guarded by slot_sam_len == pos so repeated resume calls never double-ingest).
  const bool need_first_emit_ingest = (out_logits_or_null == nullptr) && (h->slot_sam_len[slot_id] == pos);
  const bool ingested_first_emitted = (h->sam_ready && h->use_sam && need_first_emit_ingest);
  if (ingested_first_emitted) {
    h->sam_pool.enqueue_ingest(slot_id, h->d_argmax_ids, 1, h->stream);
  } else if (h->sam_ready && h->use_sam) {
    h->sam_pool.wait_async_ingest(slot_id, h->stream);
  }
  if (dynctx_on && need_first_emit_ingest) {
    h->dynctx.ingest_and_pack_gpu(lmv, slot_id, h->d_argmax_ids, 1, h->stream, 64);
  }

  GlimmerWave8TopLogprobsResult h_pf_lp{};
  if (w8_lp) {
    h->enqueue_wave8_extract_top_logprobs_single(slot_id, h->d_logits, h->d_argmax_ids, 1.0f, h->stream, &h_pf_lp);
  }

  int32_t next_tok = -1;
  cudaMemcpyAsync(&next_tok, h->d_argmax_ids, sizeof(int32_t), cudaMemcpyDeviceToHost, h->stream);
  if (out_logits_or_null != nullptr) {
    cudaMemcpyAsync(out_logits_or_null, h->d_logits,
                    static_cast<size_t>(h->cfg.vocab_size) * sizeof(float),
                    cudaMemcpyDeviceToHost, h->stream);
  }
  {
    const cudaError_t ce_sync = cudaStreamSynchronize(h->stream);
    if (ce_sync != cudaSuccess) {
      std::fprintf(stderr, "[glimmer] CUDA sync error in glimmer_slot_resume_lm_head: %s\n",
                   cudaGetErrorString(ce_sync));
      return GLIMMER_ERR_CUDA;
    }
  }
  if (next_tok < 0 || next_tok >= h->cfg.vocab_size) return GLIMMER_ERR_STATE;

  if (w8_lp) {
    h->wave8_push_top_logprob_host(slot_id, h_pf_lp);
  }
  if (w8_pda && !h->wave8_advance_pda_after_emit(slot_id, next_tok)) {
    return GLIMMER_ERR_STATE;
  }
  if (ingested_first_emitted) {
    h->slot_sam_len[slot_id] = pos + 1;
  }
  if (unconstrained_greedy && static_cast<size_t>(slot_id) < h->slot_last_argmax_tok.size()) {
    h->slot_last_argmax_tok[static_cast<size_t>(slot_id)] = next_tok;
  }
  return next_tok;
}

GLIMMER_API int32_t glimmer_slot_cached_argmax(const GlimmerHandle* h, int32_t slot_id) {
  if (!h || h->sleep_level != 0 || !h->has_valid_last_hidden(slot_id)) return -1;
  const size_t idx = static_cast<size_t>(slot_id);
  if (idx >= h->slot_last_argmax_tok.size()) return -1;
  return h->slot_last_argmax_tok[idx];
}

}  // extern "C"
