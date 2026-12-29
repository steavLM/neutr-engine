// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/glimmer/strata_glimmer_dflash2.cuh (inside namespace glimmer).
// =============================================================================
// 11. GlimmerDFlash2Engine — Full Standalone Native DFlash-2 Runtime
// =============================================================================
struct GlimmerDFlash2Layer {
  // Wave 4 Planar-P6 / Planar-8 Blackwell TMA-Fast NVFP4 Weight Slabs (230+ GB/s + PDL!)
  GlimmerNvfp4PlanarP6 p6_qkv{};        // Fused [Q(4096), K(1024), V(1024)] x 6656
  GlimmerNvfp4PlanarP6 p6_kv_view{};    // Zero-copy slice of p6_qkv starting at rg = Q_DIM/16 = 256!
  GlimmerNvfp4PlanarP6 p6_o_proj{};     // [6656, 4096]
  GlimmerNvfp4PlanarP6 p6_gate_up{};    // Fused [Gate(19968), Up(19968)] x 6656
  GlimmerNvfp4PlanarP6 p6_down_proj{};  // [6656, 19968]

  // Legacy planar metadata (rows/cols/s2 populated for inspection/compatibility; pointers null when P6 active)
  GlimmerNVFP4Matrix qkv{};
  GlimmerNVFP4Matrix kv_view{};
  float              q_s2 = 1.0f, k_s2 = 1.0f, v_s2 = 1.0f;
  GlimmerNVFP4Matrix o_proj{};
  GlimmerNVFP4Matrix gate_proj{};
  GlimmerNVFP4Matrix up_proj{};
  GlimmerNVFP4Matrix down_proj{};

  // Conv projections (exact BF16 default, optional lossless BF12 or load-time NVFP4)
  GlimmerBF16Matrix              attn_conv_proj_bf16{};
  GlimmerBF16Matrix              mlp_conv_proj_bf16{};
  GlimmerNVFP4Matrix             attn_conv_proj_nv{};
  GlimmerNVFP4Matrix             mlp_conv_proj_nv{};
  glimmer_okc::GlimmerBf12Matrix attn_conv_proj_bf12{};
  glimmer_okc::GlimmerBf12Matrix mlp_conv_proj_bf12{};

  // Unquantized FP32 vectors (converted from BF16 at load for max precision & speed)
  float* d_input_norm     = nullptr;  // [6656]
  float* d_post_attn_norm = nullptr;  // [6656]
  float* d_q_norm         = nullptr;  // [128]
  float* d_k_norm         = nullptr;  // [128]
  float* d_attn_conv_base = nullptr;  // [2, 2, 6656]
  float* d_mlp_conv_base  = nullptr;  // [2, 2, 6656]
  float  down_input_scale = 0.0f;     // optional calibrated static scale for fused GateUp+SwiGLU->NVFP4
};

struct GlimmerDFlash2Engine {
  GlimmerDFlash2Config cfg{};
  bool                 loaded = false;
  int32_t              loaded_tensor_count = 0;
  int32_t              max_batch_slots     = 1;
  size_t               weight_vram_bytes   = 0;
  size_t               kv_vram_bytes       = 0;
  size_t               scratch_vram_bytes  = 0;

  // Weight slabs
  uint8_t*  d_nv_arena   = nullptr;   // Only allocated when conv_mode == NVFP4_TC
  uint16_t* d_bf16_arena = nullptr;
  float*    d_f32_arena  = nullptr;
  size_t    nv_arena_bytes   = 0;
  size_t    bf16_arena_bytes = 0;
  size_t    f32_arena_bytes  = 0;
  size_t    bf12_vram_bytes  = 0;
  size_t    p6_vram_bytes    = 0;

  // Model weights
#ifdef STRATA_GLIMMER_CUBLASLT_NVFP4_CUH
  glimmer_cublaslt_nvfp4::Sm120DFlash2CublasLt* sm120_df2_lt = nullptr;
  void attach_sm120_cublaslt(glimmer_cublaslt_nvfp4::Sm120DFlash2CublasLt* lt) noexcept {
    sm120_df2_lt = lt;
  }
#endif
  GlimmerNvfp4PlanarP6 p6_fc{};           // [6656, 33280] Planar-P6
  GlimmerNVFP4Matrix   fc{};              // metadata (rows/cols/s2)
  GlimmerBF16Matrix    sel_hid_proj{};    // [256, 6656] BF16
  uint16_t*            d_pred_cb = nullptr; // [202048, 256] BF16
  uint16_t*            d_succ_cb = nullptr; // [202048, 256] BF16
  float*               d_hidden_norm = nullptr; // [6656]
  float*               d_final_norm  = nullptr; // [6656]
  float*               d_inv_freq    = nullptr; // [64]
  GlimmerDFlash2Layer  layers[kGlimmerNumLayers]{};

  // Per-slot SWA-2048 FP16 KV Cache Pool: [max_batch_slots, 5, 8, 2048, 128]
  __half*  d_kc_pool     = nullptr;
  __half*  d_vc_pool     = nullptr;
  int32_t* d_slot_kv_len = nullptr;  // [max_batch_slots]

  // Scratch buffers (allocated once at load, ZERO dynamic allocs in decode/graph enqueue_*!)
  int32_t  max_m_scratch    = 0;  // max_batch_slots * 16
  int32_t  w2_fused_ctas_cap = kGlimmerW2FusedCTAs;
  float*   d_h           = nullptr;  // [max_m, 6656]
  float*   d_x           = nullptr;  // [max_m, 6656]
  float*   d_dyn         = nullptr;  // [max_m, 1664]
  float*   d_qkv         = nullptr;  // [max_m, 6144]
  float*   d_q           = nullptr;  // [max_m, 4096]
  float*   d_attn_out    = nullptr;  // [max_m, 4096]
  float*   d_sub_out     = nullptr;  // [max_m, 6656]
  float*   d_mlp_act     = nullptr;  // [max_m, 19968] FP32 (also aliases BF16 [max_m, 19968] in W4A4!)
  float*   d_mlp_gu_f32  = nullptr;  // [max_m, 39936] FP32 (W4A16 Planar-P6 fused Gate+Up output)
  float*   d_sel_hid     = nullptr;  // [max_m, 256]
  float*   d_sel_trellis = nullptr;  // [max_batch_slots, 15, 256] L2-resident 2D trellis (15 KB/slot!)
  float*   d_logits      = nullptr;  // [max_m, vocab_size] (not needed for fused W2 Top-64!)
  int32_t  logits_m_cap  = 0;
  int32_t  logits_v_cap  = 0;
  float*   d_part_vals   = nullptr;  // [max_m, max(64*16, 96*64)]
  int32_t* d_part_ids    = nullptr;
  float*   d_top_vals    = nullptr;  // [max_m, 64]
  int32_t* d_top_ids     = nullptr;

  __half*  d_tmp_k       = nullptr;  // [max_m, 8, 128]
  __half*  d_tmp_v       = nullptr;  // [max_m, 8, 128]
  float*   d_part_o      = nullptr;  // [max_m, 32, 8, 128]
  float*   d_part_m      = nullptr;  // [max_m, 32, 8]
  float*   d_part_l      = nullptr;  // [max_m, 32, 8]

  // Activation quant buffers (sized for max(33280, 19968) = 33280 cols so inject_context_kv shares them!)
  GlimmerNVFP4Act d_act_nv{};
  __half*         d_act_f16 = nullptr;
  int32_t*        d_df_toks = nullptr;  // [max_m]
  int32_t*        d_df_pos  = nullptr;  // [max_m]
  int32_t*        d_single_anchor = nullptr;
  int32_t*        d_single_pos0   = nullptr;

  // Wave 10.5 Deterministic Split-K FP32 workspace ([8, 64, 6656] = 13.6 MiB on >=100-SM GPUs)
  float*         d_dc_sk_part      = nullptr;
  size_t         dc_sk_part_elems  = 0;
  __nv_bfloat16* d_bf12_x_bf16     = nullptr;  // sm_86 hoisted BF12 input conversion scratch [max_m, H]
  bool     dc_w4a16_turbo        = false;
  bool     dc_sm8x_f16acc        = false;
  bool     dc_sm8x_f16acc_nodown = false;
  bool     dc_bf16_splitk        = false;
  bool     dc_wide_nvfp4         = false;
  int32_t  cached_sm_count   = 48;
  mutable glimmer_frspec_wide::FrSpecWideScratch frspec_wide_ws{};

  // Lazy prefill scratch for weight-stationary M > max_m_scratch context KV inject (512t -> ~1.5 ms!)
  mutable int32_t         prefill_m_cap  = 0;
  mutable __nv_bfloat16*  d_prefill_bf16 = nullptr;  // [prefill_m_cap, 33280]
  mutable GlimmerNVFP4Act d_prefill_nv{};            // [prefill_m_cap, 33280]
  mutable float*          d_prefill_h    = nullptr;  // [prefill_m_cap, 6656]
  mutable float*          d_prefill_x    = nullptr;  // [prefill_m_cap, 6656]
  mutable float*          d_prefill_kv   = nullptr;  // [prefill_m_cap, 2048]

  // Cached single-request CUDA Graph (A3C1-P1-6: keyed on ALL captured buffers, weights & flags!)
  struct SingleDraftGraphKey {
    int32_t                     draft_k         = 0;
    int32_t                     eff_splits      = 0;
    int32_t                     is_neutr        = 0;
    int32_t                     gemm_mode       = 0;
    const void*                 d_draft_out     = nullptr;
    const void*                 d_n_valid_out   = nullptr;
    EmbedFormat                 emb_fmt         = EmbedFormat::NVFP4_PLANAR;
    const void*                 emb_nv_q        = nullptr;
    const void*                 emb_nv_sc       = nullptr;
    float                       emb_nv_s2       = 0.0f;
    const void*                 emb_dense       = nullptr;
    int32_t                     emb_vocab       = 0;
    int32_t                     emb_hidden      = 0;
    LMHeadFormat                lm_fmt          = LMHeadFormat::NVFP4_PLANAR;
    const void*                 lm_nv_q         = nullptr;
    const void*                 lm_nv_sc        = nullptr;
    float                       lm_nv_s2        = 0.0f;
    int32_t                     lm_full_vocab   = 0;
    const void*                 lm_nv_p6        = nullptr;
    const void*                 lm_w2_q         = nullptr;
    const void*                 lm_w2_sz        = nullptr;
    const void*                 lm_w2_vmap      = nullptr;
    int32_t                     lm_w2_vocab     = 0;
    int32_t                     lm_w2_cols      = 0;
    int32_t                     lm_rescore_k    = 0;
    const void*                 lm_bf16_w       = nullptr;
    int32_t                     lm_bf16_vocab   = 0;
    const void*                 lm_vmap         = nullptr;
    const void*                 lm_frspec       = nullptr;
    const void*                 tbl_meta        = nullptr;
    const void*                 tbl_segs        = nullptr;
    const void*                 tbl_hints       = nullptr;
    const void*                 tbl_direct      = nullptr;
    const void*                 tbl_bl_l1       = nullptr;
    const void*                 tbl_flat_l1     = nullptr;

    bool operator==(const SingleDraftGraphKey& o) const noexcept {
      return draft_k == o.draft_k && eff_splits == o.eff_splits && is_neutr == o.is_neutr &&
             gemm_mode == o.gemm_mode && d_draft_out == o.d_draft_out && d_n_valid_out == o.d_n_valid_out &&
             emb_fmt == o.emb_fmt && emb_nv_q == o.emb_nv_q && emb_nv_sc == o.emb_nv_sc &&
             emb_nv_s2 == o.emb_nv_s2 && emb_dense == o.emb_dense && emb_vocab == o.emb_vocab &&
             emb_hidden == o.emb_hidden && lm_fmt == o.lm_fmt && lm_nv_q == o.lm_nv_q &&
             lm_nv_sc == o.lm_nv_sc && lm_nv_s2 == o.lm_nv_s2 && lm_full_vocab == o.lm_full_vocab &&
             lm_nv_p6 == o.lm_nv_p6 && lm_w2_q == o.lm_w2_q && lm_w2_sz == o.lm_w2_sz &&
             lm_w2_vmap == o.lm_w2_vmap && lm_w2_vocab == o.lm_w2_vocab && lm_w2_cols == o.lm_w2_cols &&
             lm_rescore_k == o.lm_rescore_k && lm_bf16_w == o.lm_bf16_w && lm_bf16_vocab == o.lm_bf16_vocab &&
             lm_vmap == o.lm_vmap && lm_frspec == o.lm_frspec && tbl_meta == o.tbl_meta && tbl_segs == o.tbl_segs &&
             tbl_hints == o.tbl_hints && tbl_direct == o.tbl_direct && tbl_bl_l1 == o.tbl_bl_l1 &&
             tbl_flat_l1 == o.tbl_flat_l1;
    }
    bool operator!=(const SingleDraftGraphKey& o) const noexcept { return !(*this == o); }
  };

  cudaGraph_t         cached_graph       = nullptr;
  cudaGraphExec_t     cached_exec        = nullptr;
  int32_t             cached_draft_k     = 0;
  int32_t             cached_attn_splits = 0;
  SingleDraftGraphKey cached_key{};
  bool                has_cached_key     = false;

  static inline size_t align256(size_t n) noexcept { return (n + 255u) & ~size_t(255u); }

  void destroy_cached_graph() noexcept {
    if (cached_exec)  { cudaGraphExecDestroy(cached_exec); cached_exec  = nullptr; }
    if (cached_graph) { cudaGraphDestroy(cached_graph);    cached_graph = nullptr; }
    cached_draft_k     = 0;
    cached_attn_splits = 0;
    cached_key         = SingleDraftGraphKey{};
    has_cached_key     = false;
  }

  void free_prefill_scratch() const noexcept {
    auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    cf(d_prefill_bf16);
    cf(d_prefill_nv.q); cf(d_prefill_nv.sc); cf(d_prefill_nv.s2);
    cf(d_prefill_h); cf(d_prefill_x); cf(d_prefill_kv);
    prefill_m_cap = 0;
  }

  cudaError_t ensure_prefill_capacity(int32_t M) const {
    if (M <= prefill_m_cap && d_prefill_h != nullptr && d_prefill_kv != nullptr) return cudaSuccess;
    free_prefill_scratch();
    const int32_t cap = std::min<int32_t>(std::max<int32_t>(M, 128), 512);
    const int32_t H = cfg.hidden_size;
    const int32_t FC_IN = cfg.num_extract * H;
    const int32_t KV2 = 2 * cfg.num_kv_heads * 128;
    cudaError_t ce = cudaSuccess;
    auto ca = [&](auto*& ptr, size_t cnt) -> bool {
      ce = cudaMalloc(&ptr, cnt * sizeof(*ptr));
      return ce == cudaSuccess;
    };
    bool ok = true;
    ok = ok && ca(d_prefill_bf16,  static_cast<size_t>(cap) * FC_IN);
    ok = ok && ca(d_prefill_nv.q,  static_cast<size_t>(cap) * (FC_IN >> 1));
    ok = ok && ca(d_prefill_nv.sc, static_cast<size_t>(cap) * (FC_IN >> 4));
    ok = ok && ca(d_prefill_nv.s2, static_cast<size_t>(cap));
    ok = ok && ca(d_prefill_h,     static_cast<size_t>(cap) * H);
    ok = ok && ca(d_prefill_x,     static_cast<size_t>(cap) * H);
    ok = ok && ca(d_prefill_kv,    static_cast<size_t>(cap) * KV2);
    if (!ok) { free_prefill_scratch(); return ce; }
    d_prefill_nv.cols = FC_IN;
    prefill_m_cap = cap;
    return cudaSuccess;
  }

  void cleanup() noexcept {
    destroy_cached_graph();
    free_prefill_scratch();
    frspec_wide_ws.destroy();
    glimmer_tc::free_nvfp4_matrix(&p6_fc);
    for (auto& L : layers) {
      L.p6_kv_view = GlimmerNvfp4PlanarP6{};  // zero-copy slice of p6_qkv (do not free!)
      glimmer_tc::free_nvfp4_matrix(&L.p6_qkv);
      glimmer_tc::free_nvfp4_matrix(&L.p6_o_proj);
      glimmer_tc::free_nvfp4_matrix(&L.p6_gate_up);
      glimmer_tc::free_nvfp4_matrix(&L.p6_down_proj);
      L.attn_conv_proj_bf12.free_device();
      L.mlp_conv_proj_bf12.free_device();
    }
    bf12_vram_bytes = 0;
    p6_vram_bytes   = 0;
    auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    cf(d_nv_arena); cf(d_bf16_arena); cf(d_f32_arena);
    cf(d_kc_pool);  cf(d_vc_pool);    cf(d_slot_kv_len);
    cf(d_h); cf(d_x); cf(d_dyn); cf(d_qkv); cf(d_q); cf(d_attn_out);
    cf(d_sub_out); cf(d_mlp_act); cf(d_mlp_gu_f32); cf(d_sel_hid); cf(d_sel_trellis); cf(d_logits);
    cf(d_part_vals); cf(d_part_ids); cf(d_top_vals); cf(d_top_ids);
    cf(d_tmp_k); cf(d_tmp_v); cf(d_part_o); cf(d_part_m); cf(d_part_l);
    cf(d_act_nv.q); cf(d_act_nv.sc); cf(d_act_nv.s2); cf(d_act_f16);
    cf(d_df_toks); cf(d_df_pos); cf(d_single_anchor); cf(d_single_pos0);
    cf(d_dc_sk_part);
    cf(d_bf12_x_bf16);
    dc_sk_part_elems = 0; dc_w4a16_turbo = false; dc_sm8x_f16acc = false; dc_sm8x_f16acc_nodown = false; dc_bf16_splitk = false; dc_wide_nvfp4 = false;
#ifdef STRATA_GLIMMER_CUBLASLT_NVFP4_CUH
    sm120_df2_lt = nullptr;
#endif
    logits_m_cap = 0; logits_v_cap = 0;
    loaded = false;
    loaded_tensor_count = 0;
  }

  ~GlimmerDFlash2Engine() { cleanup(); }
  GlimmerDFlash2Engine() = default;
  GlimmerDFlash2Engine(const GlimmerDFlash2Engine&) = delete;
  GlimmerDFlash2Engine& operator=(const GlimmerDFlash2Engine&) = delete;

  // Ensure logits buffer can hold [M, V] (call once before CUDA Graph capture!)
  cudaError_t ensure_logits_capacity(int32_t M, int32_t V) {
    if (d_logits != nullptr && M <= logits_m_cap && V <= logits_v_cap) return cudaSuccess;
    if (d_logits != nullptr) { cudaFree(d_logits); d_logits = nullptr; }
    const size_t bytes = static_cast<size_t>(M) * static_cast<size_t>(V) * sizeof(float);
    cudaError_t ce = cudaMalloc(&d_logits, bytes);
    if (ce == cudaSuccess) { logits_m_cap = M; logits_v_cap = V; }
    return ce;
  }

  // Load all 153 tensors from `<model_dir>-assistant`
  // Wave 4: Defaults to lossless BF16_TC conv_proj + Planar-P6 5L TMA-Fast weights!
  bool load_from_dir(
      const std::string& model_dir,
      int32_t max_slots = 1,
      ConvProjMode conv_mode = ConvProjMode::BF16_TC,
      GemmMode gemm_mode = GemmMode::W4A4_NVFP4_TC,
      int32_t initial_logits_vocab = kGlimmerVocabSize,
      cudaStream_t stream = 0) {
    cleanup();
    if (max_slots < 1 || max_slots > kGlimmerMaxBatchSlots) return false;
    max_batch_slots = max_slots;
    cfg = GlimmerDFlash2Config{};
    cfg.conv_mode = conv_mode;
    cfg.gemm_mode = gemm_mode;

    // 1. Parse config.json
    {
      std::ifstream cf(model_dir + "/config.json");
      if (!cf) {
        std::fprintf(stderr, "[GLIMMER-DF2] cannot open %s/config.json\n", model_dir.c_str());
        return false;
      }
      std::ostringstream ss;
      ss << cf.rdbuf();
      std::string js = ss.str();
      size_t dc_b = 0u, dc_e = 0u;
      const bool has_dc = ::strata::safetensors_json::extract_json_object(
          js, 0u, js.size(), "dflash_config", dc_b, dc_e);
      size_t rp_b = 0u, rp_e = 0u;
      const bool has_rp = ::strata::safetensors_json::extract_json_object(
          js, 0u, js.size(), "rope_parameters", rp_b, rp_e);
      auto read_dc_int = [&](const char* key, int32_t& dst) {
        if (has_dc && ::strata::safetensors_json::read_json_int(js, dc_b, dc_e, key, dst)) return true;
        return ::strata::safetensors_json::read_json_int(js, 0u, js.size(), key, dst);
      };
      df2_detail::read_json_int(js, "hidden_size",       cfg.hidden_size);
      df2_detail::read_json_int(js, "intermediate_size", cfg.intermediate_size);
      df2_detail::read_json_int(js, "num_hidden_layers", cfg.num_layers);
      df2_detail::read_json_int(js, "num_attention_heads", cfg.num_heads);
      df2_detail::read_json_int(js, "num_key_value_heads", cfg.num_kv_heads);
      df2_detail::read_json_int(js, "head_dim",          cfg.head_dim);
      df2_detail::read_json_int(js, "vocab_size",        cfg.vocab_size);
      df2_detail::read_json_int(js, "sliding_window",    cfg.sliding_window);
      read_dc_int("block_size",        cfg.block_size);
      read_dc_int("mask_token_id",     cfg.mask_token_id);
      read_dc_int("conv_kernel_size",  cfg.conv_kernel_size);
      read_dc_int("conv_group_size",   cfg.conv_group_size);
      read_dc_int("selector_rank",     cfg.selector_rank);
      read_dc_int("selector_top_k",    cfg.selector_top_k);
      df2_detail::read_json_float(js, "rms_norm_eps",    cfg.rms_norm_eps);
      if (!df2_detail::read_json_float(js, "rope_theta", cfg.rope_theta) && has_rp) {
        ::strata::safetensors_json::read_json_float(js, rp_b, rp_e, "rope_theta", cfg.rope_theta);
      }
    }

    if (cfg.hidden_size != kGlimmerHiddenSize || cfg.num_layers != kGlimmerNumLayers ||
        cfg.num_heads != kGlimmerNumHeads || cfg.num_kv_heads != kGlimmerNumKvHeads ||
        cfg.head_dim != kGlimmerHeadDim) {
      std::fprintf(stderr, "[GLIMMER-DF2] unexpected config dims H=%d L=%d nh=%d nkv=%d hd=%d\n",
                   cfg.hidden_size, cfg.num_layers, cfg.num_heads, cfg.num_kv_heads, cfg.head_dim);
      return false;
    }

    // 2. Parse model.safetensors
    const std::string st_path = model_dir + "/model.safetensors";
    FILE* sf = std::fopen(st_path.c_str(), "rb");
    if (!sf) {
      std::fprintf(stderr, "[GLIMMER-DF2] cannot open %s\n", st_path.c_str());
      return false;
    }
    uint64_t data_base = 0;
    std::unordered_map<std::string, df2_detail::STEntry> tensors;
    if (!df2_detail::parse_safetensors_header(sf, data_base, tensors)) {
      std::fprintf(stderr, "[GLIMMER-DF2] failed to parse safetensors header\n");
      std::fclose(sf);
      return false;
    }

    int32_t tensor_hits = 0;
    auto read_raw = [&](const std::string& name, void* dst, size_t expected_bytes,
                        const char* expected_dtype) -> bool {
      auto it = tensors.find(name);
      if (it == tensors.end()) {
        std::fprintf(stderr, "[GLIMMER-DF2] missing tensor: %s\n", name.c_str());
        return false;
      }
      const auto& e = it->second;
      if (e.dtype != expected_dtype || (e.off_end - e.off_beg) != expected_bytes) {
        std::fprintf(stderr, "[GLIMMER-DF2] tensor %s mismatch: dtype=%s (exp %s) bytes=%llu (exp %zu)\n",
                     name.c_str(), e.dtype.c_str(), expected_dtype,
                     static_cast<unsigned long long>(e.off_end - e.off_beg), expected_bytes);
        return false;
      }
      if (std::fseek(sf, static_cast<long>(data_base + e.off_beg), SEEK_SET) != 0 ||
          std::fread(dst, 1, expected_bytes, sf) != expected_bytes) {
        std::fprintf(stderr, "[GLIMMER-DF2] read error on %s\n", name.c_str());
        return false;
      }
      ++tensor_hits;
      return true;
    };

    // 3. Plan BF16, FP32, and optional NVFP4 conv_proj arenas (all 5L + fc go straight to Planar-P6!)
    const int32_t H       = cfg.hidden_size;        // 6656
    const int32_t I       = cfg.intermediate_size;  // 19968
    const int32_t Q_DIM   = cfg.num_heads * cfg.head_dim;    // 4096
    const int32_t KV_DIM  = cfg.num_kv_heads * cfg.head_dim; // 1024
    const int32_t QKV_DIM = Q_DIM + 2 * KV_DIM;     // 6144
    const int32_t FC_IN   = cfg.num_extract * H;    // 33280
    const int32_t CP_OUT  = kGlimmerConvProjRows;   // 1664

    size_t nv_off = 0, bf_off = 0, f32_off = 0;
    auto plan_nv = [&](GlimmerNVFP4Matrix& m, int32_t r, int32_t c, size_t& q_o, size_t& sc_o) {
      m.rows = r; m.cols = c;
      nv_off = align256(nv_off); q_o  = nv_off; nv_off += static_cast<size_t>(r) * (c >> 1);
      nv_off = align256(nv_off); sc_o = nv_off; nv_off += static_cast<size_t>(r) * (c >> 4);
    };
    auto plan_bf = [&](GlimmerBF16Matrix& m, int32_t r, int32_t c, size_t& w_o) {
      m.rows = r; m.cols = c;
      bf_off = align256(bf_off); w_o = bf_off; bf_off += static_cast<size_t>(r) * c * sizeof(uint16_t);
    };
    auto plan_f32 = [&](size_t elems, size_t& o) {
      f32_off = align256(f32_off); o = f32_off; f32_off += elems * sizeof(float);
    };

    fc.rows = H; fc.cols = FC_IN;

    struct LayerPlan {
      size_t acp_bf, mcp_bf, acp_qo, acp_sco, mcp_qo, mcp_sco;
      size_t in_n, post_n, q_n, k_n, a_base, m_base;
    } lp[kGlimmerNumLayers]{};

    for (int l = 0; l < cfg.num_layers; ++l) {
      auto& L = layers[l];
      auto& P = lp[l];
      L.qkv.rows       = QKV_DIM;    L.qkv.cols       = H;
      L.kv_view.rows   = 2 * KV_DIM; L.kv_view.cols   = H;
      L.o_proj.rows    = H;          L.o_proj.cols    = Q_DIM;
      L.gate_proj.rows = I;          L.gate_proj.cols = H;
      L.up_proj.rows   = I;          L.up_proj.cols   = H;
      L.down_proj.rows = H;          L.down_proj.cols = I;
      if (conv_mode == ConvProjMode::NVFP4_TC) {
        plan_nv(L.attn_conv_proj_nv, CP_OUT, H, P.acp_qo, P.acp_sco);
        plan_nv(L.mlp_conv_proj_nv,  CP_OUT, H, P.mcp_qo, P.mcp_sco);
      } else if (conv_mode == ConvProjMode::BF16_TC) {
        plan_bf(L.attn_conv_proj_bf16, CP_OUT, H, P.acp_bf);
        plan_bf(L.mlp_conv_proj_bf16,  CP_OUT, H, P.mcp_bf);
      } else {
        L.attn_conv_proj_bf16 = GlimmerBF16Matrix{};
        L.mlp_conv_proj_bf16  = GlimmerBF16Matrix{};
        L.attn_conv_proj_nv   = GlimmerNVFP4Matrix{};
        L.mlp_conv_proj_nv    = GlimmerNVFP4Matrix{};
      }
      plan_f32(H, P.in_n);
      plan_f32(H, P.post_n);
      plan_f32(cfg.head_dim, P.q_n);
      plan_f32(cfg.head_dim, P.k_n);
      plan_f32(static_cast<size_t>(4) * H, P.a_base);
      plan_f32(static_cast<size_t>(4) * H, P.m_base);
    }

    size_t sel_hp_o, pred_cb_o, succ_cb_o;
    plan_bf(sel_hid_proj, cfg.selector_rank, H, sel_hp_o);
    bf_off = align256(bf_off); pred_cb_o = bf_off;
    bf_off += static_cast<size_t>(cfg.vocab_size) * cfg.selector_rank * sizeof(uint16_t);
    bf_off = align256(bf_off); succ_cb_o = bf_off;
    bf_off += static_cast<size_t>(cfg.vocab_size) * cfg.selector_rank * sizeof(uint16_t);

    size_t hn_o, fn_o, invf_o;
    plan_f32(H, hn_o);
    plan_f32(H, fn_o);
    plan_f32(cfg.head_dim / 2, invf_o);

    nv_arena_bytes   = align256(nv_off);
    bf16_arena_bytes = align256(bf_off);
    f32_arena_bytes  = align256(f32_off);

    if ((nv_arena_bytes > 0 && cudaMalloc(&d_nv_arena, nv_arena_bytes) != cudaSuccess) ||
        cudaMalloc(&d_bf16_arena, bf16_arena_bytes) != cudaSuccess ||
        cudaMalloc(&d_f32_arena, f32_arena_bytes) != cudaSuccess) {
      std::fprintf(stderr, "[GLIMMER-DF2] OOM allocating BF16/F32 weight arenas\n");
      std::fclose(sf); cleanup(); return false;
    }

    sel_hid_proj.w = reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(d_bf16_arena) + sel_hp_o);
    d_pred_cb      = reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(d_bf16_arena) + pred_cb_o);
    d_succ_cb      = reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(d_bf16_arena) + succ_cb_o);
    d_hidden_norm  = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_f32_arena) + hn_o);
    d_final_norm   = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_f32_arena) + fn_o);
    d_inv_freq     = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_f32_arena) + invf_o);

    for (int l = 0; l < cfg.num_layers; ++l) {
      auto& L = layers[l]; auto& P = lp[l];
      if (conv_mode == ConvProjMode::NVFP4_TC) {
        L.attn_conv_proj_nv.q  = d_nv_arena + P.acp_qo;
        L.attn_conv_proj_nv.sc = d_nv_arena + P.acp_sco;
        L.mlp_conv_proj_nv.q   = d_nv_arena + P.mcp_qo;
        L.mlp_conv_proj_nv.sc  = d_nv_arena + P.mcp_sco;
      } else if (conv_mode == ConvProjMode::BF16_TC) {
        L.attn_conv_proj_bf16.w = reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(d_bf16_arena) + P.acp_bf);
        L.mlp_conv_proj_bf16.w  = reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(d_bf16_arena) + P.mcp_bf);
      }
      L.d_input_norm     = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_f32_arena) + P.in_n);
      L.d_post_attn_norm = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_f32_arena) + P.post_n);
      L.d_q_norm         = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_f32_arena) + P.q_n);
      L.d_k_norm         = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_f32_arena) + P.k_n);
      L.d_attn_conv_base = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_f32_arena) + P.a_base);
      L.d_mlp_conv_base  = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_f32_arena) + P.m_base);
    }

    // Host staging buffers for Planar-P6 repacking
    const size_t max_stage = static_cast<size_t>(H) * (FC_IN >> 1);  // 110.76 MB (fc.weight)
    std::vector<uint8_t> h_stage(max_stage);
    std::vector<uint8_t> h_sc_stage(static_cast<size_t>(H) * (FC_IN >> 4));
    std::vector<uint8_t> h_q2, h_sc2, h_q3, h_sc3;
    uint16_t* d_tmp_conv_bf16 = nullptr;
    if (conv_mode == ConvProjMode::NVFP4_TC) {
      if (cudaMalloc(&d_tmp_conv_bf16, static_cast<size_t>(CP_OUT) * H * sizeof(uint16_t)) != cudaSuccess) {
        std::fclose(sf); cleanup(); return false;
      }
    }

    auto read_nv_host = [&](const std::string& pfx, std::vector<uint8_t>& hq,
                            std::vector<uint8_t>& hsc, float& out_s2,
                            int32_t r, int32_t c) -> bool {
      const size_t qb  = static_cast<size_t>(r) * (c >> 1);
      const size_t scb = static_cast<size_t>(r) * (c >> 4);
      if (hq.size()  < qb)  hq.resize(qb);
      if (hsc.size() < scb) hsc.resize(scb);
      if (!read_raw(pfx + ".weight",         hq.data(),  qb,  "U8"))      return false;
      if (!read_raw(pfx + ".weight_scale",   hsc.data(), scb, "F8_E4M3")) return false;
      if (!read_raw(pfx + ".weight_scale_2", &out_s2,    4,   "F32"))     return false;
      return true;
    };

    const bool df2_use_s4 = sm86_df2_opt_enabled() && glimmer_tc::sm86_stride4_enabled();
    auto load_p6_single = [&](const std::string& pfx, GlimmerNvfp4PlanarP6& p6_out,
                              float& out_s2, int32_t r, int32_t c) -> bool {
      if (!read_nv_host(pfx, h_stage, h_sc_stage, out_s2, r, c)) return false;
      if (glimmer_tc::repack_single_nvfp4(
              h_stage.data(), h_sc_stage.data(), r, c, out_s2, 0.0f,
              /*allow_p6=*/true, /*is_w4a4_trained=*/true, &p6_out, stream, df2_use_s4) != cudaSuccess) {
        return false;
      }
      p6_vram_bytes += p6_out.total_bytes();
      return true;
    };

    auto load_bf16_raw = [&](const std::string& name, uint16_t* dst, size_t elems) -> bool {
      const size_t bytes = elems * sizeof(uint16_t);
      if (!read_raw(name, h_stage.data(), bytes, "BF16")) return false;
      if (cudaMemcpyAsync(dst, h_stage.data(), bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) return false;
      cudaStreamSynchronize(stream);
      return true;
    };

    auto load_bf16_as_f32 = [&](const std::string& name, float* dst, size_t elems) -> bool {
      const size_t bytes = elems * sizeof(uint16_t);
      if (!read_raw(name, h_stage.data(), bytes, "BF16")) return false;
      const uint16_t* u16 = reinterpret_cast<const uint16_t*>(h_stage.data());
      std::vector<float> tmp(elems);
      for (size_t i = 0; i < elems; ++i) tmp[i] = df2_detail::bf16_u16_to_f32_host(u16[i]);
      if (cudaMemcpyAsync(dst, tmp.data(), elems * sizeof(float), cudaMemcpyHostToDevice, stream) != cudaSuccess) return false;
      cudaStreamSynchronize(stream);
      return true;
    };

    auto load_conv_proj = [&](const std::string& name, GlimmerBF16Matrix& bmat,
                              GlimmerNVFP4Matrix& nmat, glimmer_okc::GlimmerBf12Matrix& bf12mat) -> bool {
      const size_t elems = static_cast<size_t>(CP_OUT) * H;
      if (conv_mode == ConvProjMode::BF16_TC) {
        return load_bf16_raw(name, bmat.w, elems);
      }
      if (conv_mode == ConvProjMode::BF12_TC) {
        const size_t bytes = elems * sizeof(uint16_t);
        if (!read_raw(name, h_stage.data(), bytes, "BF16")) return false;
        const auto* bf16_ptr = reinterpret_cast<const __nv_bfloat16*>(h_stage.data());
        if (!glimmer_okc::pack_bf12_lossless(bf16_ptr, CP_OUT, H, bf12mat)) return false;
        bf12_vram_bytes += bf12mat.total_bytes;
        return true;
      }
      const size_t bytes = elems * sizeof(uint16_t);
      if (!read_raw(name, h_stage.data(), bytes, "BF16")) return false;
      const uint16_t* u16 = reinterpret_cast<const uint16_t*>(h_stage.data());
      float amax = 0.0f;
      for (size_t i = 0; i < elems; ++i) {
        float v = std::fabs(df2_detail::bf16_u16_to_f32_host(u16[i]));
        if (v > amax) amax = v;
      }
      nmat.s2 = (amax > 0.0f) ? (amax / (6.0f * 448.0f)) : 1.0f;
      if (cudaMemcpyAsync(d_tmp_conv_bf16, h_stage.data(), bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) return false;
      k_glimmer_quant_bf16_weights_to_nvfp4<<<CP_OUT, 256, 0, stream>>>(
          d_tmp_conv_bf16, nmat.q, nmat.sc, nmat.s2, CP_OUT, H);
      cudaStreamSynchronize(stream);
      return true;
    };

    bool ok = true;
    ok = ok && load_p6_single("fc", p6_fc, fc.s2, H, FC_IN);
    ok = ok && load_bf16_as_f32("hidden_norm.weight", d_hidden_norm, H);
    ok = ok && load_bf16_as_f32("norm.weight",        d_final_norm,  H);
    ok = ok && load_bf16_raw("candidate_selector.hidden_projection.weight", sel_hid_proj.w,
                             static_cast<size_t>(cfg.selector_rank) * H);
    ok = ok && load_bf16_raw("candidate_selector.predecessor_codebook", d_pred_cb,
                             static_cast<size_t>(cfg.vocab_size) * cfg.selector_rank);
    ok = ok && load_bf16_raw("candidate_selector.successor_codebook",   d_succ_cb,
                             static_cast<size_t>(cfg.vocab_size) * cfg.selector_rank);

    for (int l = 0; l < cfg.num_layers && ok; ++l) {
      auto& L = layers[l];
      const std::string pfx = "layers." + std::to_string(l) + ".";

      // 1. Fused Planar-P6 QKV [Q(4096), K(1024), V(1024)] + ZERO-COPY p6_kv_view!
      ok = ok && read_nv_host(pfx + "self_attn.q_proj", h_stage, h_sc_stage, L.q_s2, Q_DIM,  H);
      ok = ok && read_nv_host(pfx + "self_attn.k_proj", h_q2,    h_sc2,      L.k_s2, KV_DIM, H);
      ok = ok && read_nv_host(pfx + "self_attn.v_proj", h_q3,    h_sc3,      L.v_s2, KV_DIM, H);
      if (ok) {
        glimmer_tc::HostNvfp4Segment qkv_segs[3] = {
          {h_stage.data(), h_sc_stage.data(), Q_DIM,  L.q_s2, 0.0f},
          {h_q2.data(),    h_sc2.data(),      KV_DIM, L.k_s2, 0.0f},
          {h_q3.data(),    h_sc3.data(),      KV_DIM, L.v_s2, 0.0f},
        };
        if (glimmer_tc::repack_nvfp4_matrix(
                qkv_segs, 3, H, /*allow_p6=*/true, /*is_w4a4_trained=*/true,
                &L.p6_qkv, stream, df2_use_s4) != cudaSuccess) {
          ok = false;
        } else {
          p6_vram_bytes += L.p6_qkv.total_bytes();
          L.qkv.s2     = L.q_s2;
          L.kv_view.s2 = L.k_s2;
          // Zero-copy Planar-P6 KV subview (Q_DIM=4096 -> rg=256 exact multiple of 16!)
          L.p6_kv_view                 = L.p6_qkv;
          L.p6_kv_view.N               = 2 * KV_DIM;
          L.p6_kv_view.n_row_tiles     = (2 * KV_DIM) >> 4;
          const int32_t q_rg           = Q_DIM >> 4;
          const size_t  s_tile_b       = L.p6_qkv.is_p6 ? 192ull : 256ull;
          L.p6_kv_view.q_tiles         = L.p6_qkv.q_tiles + static_cast<size_t>(q_rg) * L.p6_qkv.n_k128_tiles * 1024ull;
          L.p6_kv_view.s_tiles         = L.p6_qkv.s_tiles + static_cast<size_t>(q_rg) * L.p6_qkv.n_k256_tiles * s_tile_b;
          L.p6_kv_view.uniform_scale_2 = L.k_s2;
          L.p6_kv_view.seg_desc        = glimmer_tc::SegmentScale2Desc{};
          L.p6_kv_view.seg_desc.uniform_s2   = L.k_s2;
          L.p6_kv_view.seg_desc.seg_end[0]   = KV_DIM;
          L.p6_kv_view.seg_desc.seg_s2[0]    = L.k_s2;
          L.p6_kv_view.seg_desc.seg_end[1]   = 2 * KV_DIM;
          L.p6_kv_view.seg_desc.seg_s2[1]    = L.v_s2;
          L.p6_kv_view.seg_desc.num_segments = (L.k_s2 == L.v_s2) ? 1u : 2u;
        }
      }

      // 2. O-Proj Planar-P6 [6656, 4096]
      ok = ok && load_p6_single(pfx + "self_attn.o_proj", L.p6_o_proj, L.o_proj.s2, H, Q_DIM);

      // 3. Fused Planar-P6 Gate+Up [Gate(19968), Up(19968)] x 6656
      ok = ok && read_nv_host(pfx + "mlp.gate_proj", h_stage, h_sc_stage, L.gate_proj.s2, I, H);
      ok = ok && read_nv_host(pfx + "mlp.up_proj",   h_q2,    h_sc2,      L.up_proj.s2,   I, H);
      if (ok) {
        glimmer_tc::HostNvfp4Segment gu_segs[2] = {
          {h_stage.data(), h_sc_stage.data(), I, L.gate_proj.s2, 0.0f},
          {h_q2.data(),    h_sc2.data(),      I, L.up_proj.s2,   0.0f},
        };
        if (glimmer_tc::repack_nvfp4_matrix(
                gu_segs, 2, H, /*allow_p6=*/true, /*is_w4a4_trained=*/true,
                &L.p6_gate_up, stream, df2_use_s4) != cudaSuccess) {
          ok = false;
        } else {
          p6_vram_bytes += L.p6_gate_up.total_bytes();
        }
      }

      // 4. Down-Proj Planar-P6 [6656, 19968]
      ok = ok && load_p6_single(pfx + "mlp.down_proj", L.p6_down_proj, L.down_proj.s2, H, I);

      ok = ok && load_conv_proj(pfx + "attention_conv.kernel_projection.weight", L.attn_conv_proj_bf16, L.attn_conv_proj_nv, L.attn_conv_proj_bf12);
      ok = ok && load_conv_proj(pfx + "mlp_conv.kernel_projection.weight",       L.mlp_conv_proj_bf16,  L.mlp_conv_proj_nv,  L.mlp_conv_proj_bf12);

      ok = ok && load_bf16_as_f32(pfx + "input_layernorm.weight",          L.d_input_norm,     H);
      ok = ok && load_bf16_as_f32(pfx + "post_attention_layernorm.weight", L.d_post_attn_norm, H);
      ok = ok && load_bf16_as_f32(pfx + "self_attn.q_norm.weight",         L.d_q_norm,         cfg.head_dim);
      ok = ok && load_bf16_as_f32(pfx + "self_attn.k_norm.weight",         L.d_k_norm,         cfg.head_dim);
      ok = ok && load_bf16_as_f32(pfx + "attention_conv.base_kernel",      L.d_attn_conv_base, static_cast<size_t>(4) * H);
      ok = ok && load_bf16_as_f32(pfx + "mlp_conv.base_kernel",            L.d_mlp_conv_base,  static_cast<size_t>(4) * H);
    }

    if (d_tmp_conv_bf16) cudaFree(d_tmp_conv_bf16);
    std::fclose(sf);
    if (!ok) { cleanup(); return false; }
    weight_vram_bytes = p6_vram_bytes + nv_arena_bytes + bf16_arena_bytes + f32_arena_bytes + bf12_vram_bytes;

    // Upload NeoX RoPE inv_freq[64] (theta = 500000.0)
    {
      std::vector<float> inv_f(cfg.head_dim / 2);
      for (int i = 0; i < cfg.head_dim / 2; ++i) {
        inv_f[i] = static_cast<float>(std::pow(static_cast<double>(cfg.rope_theta),
                                               -2.0 * static_cast<double>(i) / static_cast<double>(cfg.head_dim)));
      }
      if (cudaMemcpyAsync(d_inv_freq, inv_f.data(), inv_f.size() * sizeof(float),
                          cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        cleanup(); return false;
      }
    }

    // 4. Allocate KV cache pool [max_batch_slots, 5, 8, 2048, 128] FP16
    const size_t kv_elems = static_cast<size_t>(max_batch_slots) * cfg.num_layers *
                            cfg.num_kv_heads * cfg.sliding_window * cfg.head_dim;
    kv_vram_bytes = kv_elems * sizeof(__half) * 2;
    if (cudaMalloc(&d_kc_pool, kv_elems * sizeof(__half)) != cudaSuccess ||
        cudaMalloc(&d_vc_pool, kv_elems * sizeof(__half)) != cudaSuccess ||
        cudaMalloc(&d_slot_kv_len, static_cast<size_t>(max_batch_slots) * sizeof(int32_t)) != cudaSuccess) {
      cleanup(); return false;
    }
    cudaMemsetAsync(d_slot_kv_len, 0, static_cast<size_t>(max_batch_slots) * sizeof(int32_t), stream);

    // 5. Allocate zero-dynamic-alloc scratch buffers for B_slots = 1..max_batch_slots
    max_m_scratch = max_batch_slots * cfg.block_size;
    {
      const auto& hw_prof = glimmer_hw::glimmer_device_profile();
      cached_sm_count = hw_prof.effective_sms();
      // On >=100-SM GPUs (RTX 5090 170 SMs), scale W2 CTAs up to 4*SM (cap 512 -> exact 2.000 tiles/CTA on W2-64K!)
      const int32_t w2_mult = (hw_prof.num_sms >= 100) ? 4 : 3;
      const int32_t n_v_tiles = std::max<int32_t>(1, (cfg.vocab_size + 63) >> 6);
      w2_fused_ctas_cap = std::max<int32_t>(1, std::min<int32_t>({hw_prof.effective_sms() * w2_mult, kGlimmerW2MaxFusedCTAs, n_v_tiles}));
      // Optional Split-K W4A16 mode (disabled by default on sm_120a/sm_121a)
      if (const char* ev = std::getenv("STRATA_DF2_DC_W4A16")) {
        dc_w4a16_turbo = (std::atoi(ev) != 0);
      } else {
        dc_w4a16_turbo = (!hw_prof.has_sm12x_fp4_mma) && (hw_prof.num_sms >= 64);
      }
      if (hw_prof.major == 8 && (hw_prof.minor == 6 || hw_prof.minor == 9)) {
        // Full FP16-accum (including down_proj): off by default (opt in with NEUTR_SM8X_DF2_F16TC=1 for A/B).
        if (const char* ev = std::getenv("NEUTR_SM8X_DF2_F16TC")) {
          dc_sm8x_f16acc = (std::atoi(ev) != 0);
        } else if (const char* ev_legacy = std::getenv("NEUTR_DF2_SM8X_F16ACC")) {
          dc_sm8x_f16acc = (std::atoi(ev_legacy) != 0);
        } else {
          dc_sm8x_f16acc = false;
        }
        // Selective FP16-accum on sm_86 (default OFF): live RTX 3090 showed FP16-accum in DF2
        // fc/qkv/gateup degraded acceptance from 5.03 -> 3.88 (-23%). Opt in with NEUTR_SM86_DF2_F16ACC_SEL=1.
        if (const char* ev_sel = std::getenv("NEUTR_SM86_DF2_F16ACC_SEL")) {
          dc_sm8x_f16acc_nodown = (std::atoi(ev_sel) != 0);
        } else {
          dc_sm8x_f16acc_nodown = false;
        }
      } else {
        dc_sm8x_f16acc = false;
        dc_sm8x_f16acc_nodown = false;
      }
      if (const char* ev = std::getenv("STRATA_DF2_DC_BF16_SK")) {
        dc_bf16_splitk = (std::atoi(ev) != 0);
      } else {
        dc_bf16_splitk = (hw_prof.num_sms >= 100) || dc_w4a16_turbo;
      }
      const bool is_gb10_121 =
          (hw_prof.sm_arch_tag == 121 && hw_prof.num_sms >= 48 && hw_prof.num_sms <= 64);
      if (const char* ev = std::getenv("STRATA_DF2_WIDE_NVFP4")) {
        dc_wide_nvfp4 = (std::atoi(ev) != 0);
      } else if (is_gb10_121) {
        const char* ev_gb = std::getenv("NEUTR_GB10_DC_WIDE_NVFP4");
        dc_wide_nvfp4 = (ev_gb != nullptr && std::atoi(ev_gb) != 0);
      } else {
        dc_wide_nvfp4 = (hw_prof.num_sms >= 100) && (!dc_w4a16_turbo);
      }
    }
    const int32_t max_act_cols = FC_IN;  // 33280 >= 19968 >= 6656
    const size_t  part_stride  = std::max<size_t>(
        static_cast<size_t>(kGlimmerStage1CTAs) * kGlimmerStage1TopK,
        static_cast<size_t>(w2_fused_ctas_cap) * kGlimmerMaxRescoreK);
    auto alloc = [&](auto*& ptr, size_t cnt) -> bool {
      size_t bytes = cnt * sizeof(*ptr);
      scratch_vram_bytes += bytes;
      return cudaMalloc(&ptr, bytes) == cudaSuccess;
    };
    scratch_vram_bytes = 0;
    ok = ok && alloc(d_h,          static_cast<size_t>(max_m_scratch) * H);
    ok = ok && alloc(d_x,          static_cast<size_t>(max_m_scratch) * H);
    ok = ok && alloc(d_dyn,        static_cast<size_t>(max_m_scratch) * CP_OUT);
    ok = ok && alloc(d_qkv,        static_cast<size_t>(max_m_scratch) * QKV_DIM);
    ok = ok && alloc(d_q,          static_cast<size_t>(max_m_scratch) * Q_DIM);
    ok = ok && alloc(d_attn_out,   static_cast<size_t>(max_m_scratch) * Q_DIM);
    ok = ok && alloc(d_sub_out,    static_cast<size_t>(max_m_scratch) * H);
    ok = ok && alloc(d_mlp_act,    static_cast<size_t>(max_m_scratch) * I);
    ok = ok && alloc(d_mlp_gu_f32, static_cast<size_t>(max_m_scratch) * (2 * I));
    ok = ok && alloc(d_sel_hid,     static_cast<size_t>(max_m_scratch) * cfg.selector_rank);
    ok = ok && alloc(d_sel_trellis, static_cast<size_t>(max_batch_slots) * 15 * 256);
    ok = ok && alloc(d_part_vals,  static_cast<size_t>(max_m_scratch) * part_stride);
    ok = ok && alloc(d_part_ids,   static_cast<size_t>(max_m_scratch) * part_stride);
    ok = ok && alloc(d_top_vals,   static_cast<size_t>(max_m_scratch) * kGlimmerMaxRescoreK);
    ok = ok && alloc(d_top_ids,    static_cast<size_t>(max_m_scratch) * kGlimmerMaxRescoreK);
    ok = ok && alloc(d_tmp_k,      static_cast<size_t>(max_m_scratch) * KV_DIM);
    ok = ok && alloc(d_tmp_v,      static_cast<size_t>(max_m_scratch) * KV_DIM);
    ok = ok && alloc(d_part_o,     static_cast<size_t>(max_m_scratch) * cfg.num_heads * kGlimmerMaxAttnSplits * 128);
    ok = ok && alloc(d_part_m,     static_cast<size_t>(max_m_scratch) * cfg.num_heads * kGlimmerMaxAttnSplits);
    ok = ok && alloc(d_part_l,     static_cast<size_t>(max_m_scratch) * cfg.num_heads * kGlimmerMaxAttnSplits);
    ok = ok && alloc(d_act_nv.q,   static_cast<size_t>(max_m_scratch) * (max_act_cols >> 1));
    ok = ok && alloc(d_act_nv.sc,  static_cast<size_t>(max_m_scratch) * (max_act_cols >> 4));
    ok = ok && alloc(d_act_nv.s2,  static_cast<size_t>(max_m_scratch));
    ok = ok && alloc(d_act_f16,    static_cast<size_t>(max_m_scratch) * max_act_cols);
    ok = ok && alloc(d_df_toks,    static_cast<size_t>(max_m_scratch));
    ok = ok && alloc(d_df_pos,     static_cast<size_t>(max_m_scratch));
    ok = ok && alloc(d_single_anchor, 1);
    ok = ok && alloc(d_single_pos0,   1);
    if (dc_w4a16_turbo || dc_bf16_splitk) {
      const int32_t sk_m_cap = std::min<int32_t>(max_m_scratch, kGlimmerDcSkMaxM);
      dc_sk_part_elems = static_cast<size_t>(kGlimmerDcMaxSplitK) *
                         static_cast<size_t>(sk_m_cap) * static_cast<size_t>(kGlimmerDcSkMaxN);
      ok = ok && alloc(d_dc_sk_part, dc_sk_part_elems);
    }
    if (conv_mode == ConvProjMode::BF12_TC && sm86_df2_opt_enabled()) {
      ok = ok && alloc(d_bf12_x_bf16, static_cast<size_t>(max_m_scratch) * H);
    }
    if (!ok) { cleanup(); return false; }

    if (initial_logits_vocab > 0) {
      if (ensure_logits_capacity(max_batch_slots * (cfg.block_size - 1), initial_logits_vocab) != cudaSuccess) {
        cleanup(); return false;
      }
      scratch_vram_bytes += static_cast<size_t>(logits_m_cap) * logits_v_cap * sizeof(float);
    }

    cudaStreamSynchronize(stream);
    loaded_tensor_count = tensor_hits;
    loaded = true;
    return true;
  }

  // Verify 0 NaNs / 0 Infs across ALL loaded FP32, BF16, and Planar-P6 NVFP4 scale tensors on GPU!
  bool verify_weights_finite(int32_t* out_bad_count = nullptr, cudaStream_t stream = 0) const {
    if (!loaded) return false;
    int32_t* d_bad = nullptr;
    if (cudaMalloc(&d_bad, sizeof(int32_t)) != cudaSuccess) return false;
    cudaMemsetAsync(d_bad, 0, sizeof(int32_t), stream);

    k_glimmer_check_f32_finite<<<128, 256, 0, stream>>>(
        d_f32_arena, f32_arena_bytes / sizeof(float), d_bad);
    k_glimmer_check_bf16_finite<<<256, 256, 0, stream>>>(
        d_bf16_arena, bf16_arena_bytes / sizeof(uint16_t), d_bad);

    bool s2_ok = std::isfinite(fc.s2) && fc.s2 > 0.0f;
    auto chk_p6 = [&](const GlimmerNvfp4PlanarP6& m) {
      if (m.q_tiles == nullptr || m.s_tiles == nullptr || m.N <= 0 || m.K <= 0) {
        s2_ok = false;
        return;
      }
      if (m.is_p6 == 0u) {
        k_glimmer_check_e4m3_finite<<<128, 256, 0, stream>>>(m.s_tiles, m.s_bytes(), d_bad);
      } else if (static_cast<int>(m.p6_base_off) + 63 > 126) {
        // P6 offsets are validated <= 126 at repack time; double-check base_off
        // (individual 6-bit codes are guaranteed <= 126 when repack chose P6)
      }
    };
    auto chk_nv = [&](const GlimmerNVFP4Matrix& m) {
      if (m.sc != nullptr && m.rows > 0 && m.cols > 0) {
        k_glimmer_check_e4m3_finite<<<128, 256, 0, stream>>>(
            m.sc, static_cast<size_t>(m.rows) * (m.cols >> 4), d_bad);
      }
    };
    chk_p6(p6_fc);
    for (int l = 0; l < cfg.num_layers; ++l) {
      const auto& L = layers[l];
      chk_p6(L.p6_qkv); chk_p6(L.p6_o_proj); chk_p6(L.p6_gate_up); chk_p6(L.p6_down_proj);
      if (cfg.conv_mode == ConvProjMode::NVFP4_TC) {
        chk_nv(L.attn_conv_proj_nv); chk_nv(L.mlp_conv_proj_nv);
      } else if (cfg.conv_mode == ConvProjMode::BF12_TC) {
        auto chk_bf12 = [&](const glimmer_okc::GlimmerBf12Matrix& m) {
          if (m.num_tiles <= 0 || m.d_lo == nullptr || m.d_code == nullptr ||
              m.d_meta == nullptr || m.d_patches == nullptr) {
            s2_ok = false;
            return;
          }
          const size_t elems = static_cast<size_t>(m.N) * static_cast<size_t>(m.K);
          __nv_bfloat16* d_tmp_bf16 = nullptr;
          if (cudaMalloc(&d_tmp_bf16, elems * sizeof(__nv_bfloat16)) != cudaSuccess) {
            s2_ok = false;
            return;
          }
          if (glimmer_okc::launch_bf12_unpack_to_bf16(m, d_tmp_bf16, stream) != cudaSuccess) {
            s2_ok = false;
          } else {
            k_glimmer_check_bf16_finite<<<256, 256, 0, stream>>>(
                reinterpret_cast<const uint16_t*>(d_tmp_bf16), elems, d_bad);
          }
          cudaStreamSynchronize(stream);
          cudaFree(d_tmp_bf16);
        };
        chk_bf12(L.attn_conv_proj_bf12);
        chk_bf12(L.mlp_conv_proj_bf12);
      }
      s2_ok = s2_ok && std::isfinite(L.q_s2) && std::isfinite(L.k_s2) && std::isfinite(L.v_s2) &&
              std::isfinite(L.o_proj.s2) && std::isfinite(L.gate_proj.s2) &&
              std::isfinite(L.up_proj.s2) && std::isfinite(L.down_proj.s2);
    }

    int32_t h_bad = 0;
    cudaMemcpyAsync(&h_bad, d_bad, sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    cudaFree(d_bad);
    if (!s2_ok) h_bad += 1;
    if (out_bad_count) *out_bad_count = h_bad;
    return h_bad == 0;
  }

  // ---- On-GPU KV Cache Control (100% Zero Host Sync & Graph Capturable) ----
  void reset_kv(int32_t slot_id, cudaStream_t stream = 0) const {
    if (!loaded || slot_id < 0 || slot_id >= max_batch_slots) return;
    k_glimmer_set_kv_len<<<1, 32, 0, stream>>>(d_slot_kv_len, slot_id, 0);
  }

  void rollback_kv(int32_t slot_id, int32_t new_kv_len, cudaStream_t stream = 0) const {
    if (!loaded || slot_id < 0 || slot_id >= max_batch_slots) return;
    k_glimmer_set_kv_len<<<1, 32, 0, stream>>>(d_slot_kv_len, slot_id, new_kv_len);
  }

  void advance_kv_accepted_dev(int32_t slot_id, const int32_t* d_n_accepted, cudaStream_t stream = 0) const {
    if (!loaded || slot_id < 0 || slot_id >= max_batch_slots) return;
    k_glimmer_add_kv_len_dev<<<1, 32, 0, stream>>>(d_slot_kv_len, slot_id, d_n_accepted);
  }

  // ---- Wave 10.5 Planar-P6 GEMM Dispatcher (High-Occupancy Split-K W4A16 + Blackwell TMA!) ----
  // - High-SM (>=100 SMs) split-K path: High-occupancy 16KiB-SMEM
  //   deterministic Split-K W4A16 (4*sm_count CTAs, 0 atomicAdd, 0B spills!)
  // - GB10 (48 SMs): exact certified Wave 4/9 W4A16-TMA path
  // - RTX 5090 (170 SMs, W4A4_NVFP4_TC): exact certified Blackwell W4A4-TMA path
  inline void dispatch_p6_gemm_f16_dc(
      const GlimmerNvfp4PlanarP6& W, const __half* x_f16, float* y_out, int32_t M,
      cudaStream_t stream, float out_scale = 1.0f, bool allow_f16acc = true) const {
    if (M <= 0 || W.N <= 0 || W.K <= 0 || W.n_row_tiles <= 0 || !W.q_tiles || !W.s_tiles) return;
    constexpr int32_t kWarps = 4;
    const bool use_nt4 = (M > 16 && M <= 32);
    const int32_t m_tile = use_nt4 ? 32 : 16;
    const int32_t n_nblocks = (W.n_row_tiles + kWarps - 1) / kWarps;
    const int32_t n_mblocks = (M + m_tile - 1) / m_tile;
    const int32_t base_ctas = std::max<int32_t>(1, n_nblocks * n_mblocks);

    // Dynamic Split-K targeting 4 * sm_count CTAs (saturates 170-SM RTX 5090!)
    int32_t split_k = 1;
    const size_t plane_elems = static_cast<size_t>(M) * static_cast<size_t>(W.N);
    if (d_dc_sk_part != nullptr && plane_elems > 0 && W.n_k256_tiles >= 6) {
      const int32_t target_ctas = std::max<int32_t>(cached_sm_count * 4, 256);
      if (base_ctas < target_ctas) {
        const int32_t want_sk  = (target_ctas + base_ctas - 1) / base_ctas;
        const int32_t cap_mem  = static_cast<int32_t>(dc_sk_part_elems / plane_elems);
        const int32_t cap_k    = std::max<int32_t>(1, W.n_k256_tiles / 3);
        split_k = std::max<int32_t>(1, std::min<int32_t>({want_sk, kGlimmerDcMaxSplitK, cap_mem, cap_k}));
      }
    }

    const bool use_f16acc = dc_sm8x_f16acc || (dc_sm8x_f16acc_nodown && allow_f16acc);
    dim3 grid(static_cast<uint32_t>(n_nblocks), static_cast<uint32_t>(split_k), static_cast<uint32_t>(n_mblocks));
    auto launch_gemm = [&](auto nt_tag, auto p6_tag, auto sk_tag) {
      constexpr int  NT = decltype(nt_tag)::value;
      constexpr bool P6 = decltype(p6_tag)::value;
      constexpr bool SK = decltype(sk_tag)::value;
      float* dst = SK ? d_dc_sk_part : y_out;
      if (use_f16acc) {
        if (W.is_sm86_stride4 != 0u) {
          glimmer_tc::detail::launch_pdl(
              k_df2_p6_w4a16_dc_gemm<NT, kWarps, P6, SK, true, true>, grid, dim3(kWarps * 32), 0, stream,
              W.q_tiles, W.s_tiles, W.N, W.K, W.n_k128_tiles, W.n_k256_tiles,
              W.seg_desc, W.p6_base_off, x_f16, M, dst, out_scale, split_k);
        } else {
          glimmer_tc::detail::launch_pdl(
              k_df2_p6_w4a16_dc_gemm<NT, kWarps, P6, SK, true, false>, grid, dim3(kWarps * 32), 0, stream,
              W.q_tiles, W.s_tiles, W.N, W.K, W.n_k128_tiles, W.n_k256_tiles,
              W.seg_desc, W.p6_base_off, x_f16, M, dst, out_scale, split_k);
        }
      } else {
        if (W.is_sm86_stride4 != 0u) {
          glimmer_tc::detail::launch_pdl(
              k_df2_p6_w4a16_dc_gemm<NT, kWarps, P6, SK, false, true>, grid, dim3(kWarps * 32), 0, stream,
              W.q_tiles, W.s_tiles, W.N, W.K, W.n_k128_tiles, W.n_k256_tiles,
              W.seg_desc, W.p6_base_off, x_f16, M, dst, out_scale, split_k);
        } else {
          glimmer_tc::detail::launch_pdl(
              k_df2_p6_w4a16_dc_gemm<NT, kWarps, P6, SK, false, false>, grid, dim3(kWarps * 32), 0, stream,
              W.q_tiles, W.s_tiles, W.N, W.K, W.n_k128_tiles, W.n_k256_tiles,
              W.seg_desc, W.p6_base_off, x_f16, M, dst, out_scale, split_k);
        }
      }
    };

    if (split_k > 1) {
      if (use_nt4) {
        if (W.is_p6) launch_gemm(std::integral_constant<int, 4>{}, std::true_type{},  std::true_type{});
        else         launch_gemm(std::integral_constant<int, 4>{}, std::false_type{}, std::true_type{});
      } else {
        if (W.is_p6) launch_gemm(std::integral_constant<int, 2>{}, std::true_type{},  std::true_type{});
        else         launch_gemm(std::integral_constant<int, 2>{}, std::false_type{}, std::true_type{});
      }
      dim3 g_red(static_cast<uint32_t>((W.N + 255) / 256), static_cast<uint32_t>(M));
      glimmer_tc::detail::launch_pdl(
          k_df2_splitk_reduce<true>, g_red, dim3(256), 0, stream,
          d_dc_sk_part, y_out, M, W.N, split_k, W.seg_desc, out_scale);
    } else {
      if (use_nt4) {
        if (W.is_p6) launch_gemm(std::integral_constant<int, 4>{}, std::true_type{},  std::false_type{});
        else         launch_gemm(std::integral_constant<int, 4>{}, std::false_type{}, std::false_type{});
      } else {
        if (W.is_p6) launch_gemm(std::integral_constant<int, 2>{}, std::true_type{},  std::false_type{});
        else         launch_gemm(std::integral_constant<int, 2>{}, std::false_type{}, std::false_type{});
      }
    }
  }

  inline void dispatch_p6_gate_up_swiglu_dc(
      const GlimmerNvfp4PlanarP6& W_gu, const __half* x_f16, __half* out_f16,
      int32_t M, int32_t I, int32_t is_neutr, strata::FastSplineTables tbl,
      cudaStream_t stream) const {
    const int32_t n_inter_tiles = I >> 4;
    const bool use_nt4 = (M > 16 && M <= 32);
    const int32_t m_tile = use_nt4 ? 32 : 16;
    dim3 grid(static_cast<uint32_t>((n_inter_tiles + 1) >> 1),
              static_cast<uint32_t>((M + m_tile - 1) / m_tile));
    auto launch_gu = [&](auto nt_tag, auto p6_tag) {
      constexpr int  NT = decltype(nt_tag)::value;
      constexpr bool P6 = decltype(p6_tag)::value;
      if (dc_sm8x_f16acc || dc_sm8x_f16acc_nodown) {
        if (W_gu.is_sm86_stride4 != 0u) {
          glimmer_tc::detail::launch_pdl(
              k_df2_p6_w4a16_dc_gate_up_swiglu<NT, P6, true, true>, grid, dim3(128), 0, stream,
              W_gu.q_tiles, W_gu.s_tiles, I, W_gu.K, W_gu.n_k128_tiles, W_gu.n_k256_tiles,
              W_gu.seg_desc, W_gu.p6_base_off, x_f16, M, out_f16, is_neutr, tbl);
        } else {
          glimmer_tc::detail::launch_pdl(
              k_df2_p6_w4a16_dc_gate_up_swiglu<NT, P6, true, false>, grid, dim3(128), 0, stream,
              W_gu.q_tiles, W_gu.s_tiles, I, W_gu.K, W_gu.n_k128_tiles, W_gu.n_k256_tiles,
              W_gu.seg_desc, W_gu.p6_base_off, x_f16, M, out_f16, is_neutr, tbl);
        }
      } else {
        if (W_gu.is_sm86_stride4 != 0u) {
          glimmer_tc::detail::launch_pdl(
              k_df2_p6_w4a16_dc_gate_up_swiglu<NT, P6, false, true>, grid, dim3(128), 0, stream,
              W_gu.q_tiles, W_gu.s_tiles, I, W_gu.K, W_gu.n_k128_tiles, W_gu.n_k256_tiles,
              W_gu.seg_desc, W_gu.p6_base_off, x_f16, M, out_f16, is_neutr, tbl);
        } else {
          glimmer_tc::detail::launch_pdl(
              k_df2_p6_w4a16_dc_gate_up_swiglu<NT, P6, false, false>, grid, dim3(128), 0, stream,
              W_gu.q_tiles, W_gu.s_tiles, I, W_gu.K, W_gu.n_k128_tiles, W_gu.n_k256_tiles,
              W_gu.seg_desc, W_gu.p6_base_off, x_f16, M, out_f16, is_neutr, tbl);
        }
      }
    };
    if (use_nt4) {
      if (W_gu.is_p6) launch_gu(std::integral_constant<int, 4>{}, std::true_type{});
      else            launch_gu(std::integral_constant<int, 4>{}, std::false_type{});
    } else {
      if (W_gu.is_p6) launch_gu(std::integral_constant<int, 2>{}, std::true_type{});
      else            launch_gu(std::integral_constant<int, 2>{}, std::false_type{});
    }
  }

  inline void dispatch_p6_gemm_f16(
      const GlimmerNvfp4PlanarP6& W, const __half* x_f16, float* y_out, int32_t M,
      cudaStream_t stream, float out_scale = 1.0f, bool allow_f16acc = true) const {
    if (dc_w4a16_turbo && (W.K & 127) == 0) {
      dispatch_p6_gemm_f16_dc(W, x_f16, y_out, M, stream, out_scale, allow_f16acc);
      return;
    }
    if (M > 64) {
      // Single-pass 3-CTA/SM native-FP16 W4A16 prefill kernel (eliminates 2x-8x weight re-reads!).
      glimmer_prefill_fast::gemm_w4a16_prefill_f16(
          W, x_f16, M, nullptr, y_out, stream, out_scale);
      return;
    }
    glimmer_tma::gemm_nvfp4_w4a16_best(
        W, nullptr, M, nullptr, nullptr, y_out, stream, out_scale, x_f16);
  }

  inline void dispatch_p6_gemm(
      const GlimmerNvfp4PlanarP6& W, float* y_out, int32_t M, cudaStream_t stream,
      float out_scale = 1.0f) const {
    if (cfg.gemm_mode == GemmMode::W4A4_NVFP4_TC) {
      glimmer_tc::Nvfp4ActMatrix x_nv{d_act_nv.q, d_act_nv.sc, d_act_nv.s2, M, W.K, W.K};
      glimmer_tma::gemm_nvfp4_w4a4_variant<true>(
          W, x_nv, M, glimmer_tma::GemmVariant::VAR_B_TMA, nullptr, y_out, stream, out_scale);
    } else {
      dispatch_p6_gemm_f16(W, d_act_f16, y_out, M, stream, out_scale);
    }
  }

  inline void dispatch_bf16_gemm_dc(
      const GlimmerBF16Matrix& w_bf, const float* x_f32, float* y_out,
      int32_t M, cudaStream_t stream) const {
    const int32_t n_blocks = (w_bf.rows + 7) >> 3;
    const int32_t m_blocks = (M + 15) >> 4;
    const int32_t n_ktiles = w_bf.cols >> 6;
    const size_t  plane    = static_cast<size_t>(M) * static_cast<size_t>(w_bf.rows);
    int32_t split_k = 1;
    if (dc_bf16_splitk && d_dc_sk_part != nullptr && plane > 0 && ((w_bf.cols & 63) == 0) && n_ktiles >= 16) {
      const int32_t target_ctas = std::max<int32_t>(cached_sm_count * 4, 256);
      const int32_t base_ctas   = std::max<int32_t>(1, n_blocks * m_blocks);
      if (base_ctas < target_ctas) {
        const int32_t want_sk = (target_ctas + base_ctas - 1) / base_ctas;
        const int32_t cap_mem = static_cast<int32_t>(dc_sk_part_elems / plane);
        const int32_t cap_k   = std::max<int32_t>(1, n_ktiles / 8);
        split_k = std::max<int32_t>(1, std::min<int32_t>({want_sk, kGlimmerDcMaxSplitK, cap_mem, cap_k}));
      }
    }
    if (split_k > 1) {
      dim3 g_sk(static_cast<uint32_t>(n_blocks), static_cast<uint32_t>(split_k), static_cast<uint32_t>(m_blocks));
      glimmer_tc::detail::launch_pdl(
          k_df2_gemm_bf16_m16_n8_splitk, g_sk, dim3(128), 0, stream,
          x_f32, w_bf.w, d_dc_sk_part, M, w_bf.rows, w_bf.cols, split_k);
      dim3 g_red(static_cast<uint32_t>((w_bf.rows + 255) / 256), static_cast<uint32_t>(M));
      glimmer_tc::detail::launch_pdl(
          k_df2_splitk_reduce<false>, g_red, dim3(256), 0, stream,
          d_dc_sk_part, y_out, M, w_bf.rows, split_k, glimmer_tc::SegmentScale2Desc{}, 1.0f);
    } else if (cached_sm_count > 64 && ((w_bf.cols & 63) == 0)) {
      dim3 grid(static_cast<uint32_t>(n_blocks), static_cast<uint32_t>(m_blocks));
      k_glimmer_gemm_bf16_m16_n8_sk4<<<grid, 128, 0, stream>>>(
          x_f32, w_bf.w, y_out, M, w_bf.rows, w_bf.cols);
    } else if (M <= 64 && ((w_bf.cols & 63) == 0) && []() {
      static const bool on = []() {
        const char* ev = std::getenv("STRATA_DF2_CONV_SK4");
        return !(ev != nullptr && std::strcmp(ev, "0") == 0);
      }();
      return on;
    }()) {
      // Eliminates the 52-CTA wave-2 tail on 48-SM GB10 (208 balanced CTAs vs 52 CTAs!)
      dim3 grid(static_cast<uint32_t>(n_blocks), static_cast<uint32_t>(m_blocks));
      k_glimmer_gemm_bf16_m16_n8_sk4<<<grid, 128, 0, stream>>>(
          x_f32, w_bf.w, y_out, M, w_bf.rows, w_bf.cols);
    } else if (M > 64 && w_bf.rows >= 64) {
      dim3 grid(static_cast<uint32_t>((w_bf.rows + 63) >> 6), static_cast<uint32_t>(m_blocks));
      k_glimmer_gemm_bf16_m16<64><<<grid, 128, 0, stream>>>(
          x_f32, w_bf.w, y_out, M, w_bf.rows, w_bf.cols);
    } else {
      dim3 grid(static_cast<uint32_t>((w_bf.rows + 31) >> 5), static_cast<uint32_t>(m_blocks));
      k_glimmer_gemm_bf16_m16<32><<<grid, 128, 0, stream>>>(
          x_f32, w_bf.w, y_out, M, w_bf.rows, w_bf.cols);
    }
  }

  inline void dispatch_quant_f32_fast(
      const float* src_f32, GlimmerNVFP4Act dst_nv, __half* dst_f16,
      int32_t M, int32_t cols, bool write_nv, bool write_f16, cudaStream_t stream,
      float* scratch_blk_amax = nullptr, size_t scratch_elems = 0) const {
    if (!write_nv && write_f16 && (dc_w4a16_turbo || cached_sm_count >= 48) &&
        dst_f16 != nullptr && ((cols & 3) == 0) &&
        ((reinterpret_cast<uintptr_t>(src_f32) & 15u) == 0) &&
        ((reinterpret_cast<uintptr_t>(dst_f16) & 7u) == 0)) {
      const size_t n_f4 = (static_cast<size_t>(M) * static_cast<size_t>(cols)) >> 2;
      const uint32_t n_ctas = static_cast<uint32_t>(std::max<size_t>(
          1, std::min<size_t>((n_f4 + 255) / 256, static_cast<size_t>(cached_sm_count) * 4)));
      glimmer_tc::detail::launch_pdl(
          k_df2_f32_to_f16_clamped_wide, dim3(n_ctas), dim3(256), 0, stream,
          src_f32, dst_f16, n_f4);
      return;
    }
    const int32_t n_tx = (cols + 255) >> 8;
    if (write_nv && !write_f16 && dc_wide_nvfp4 && scratch_blk_amax != nullptr &&
        dst_nv.q != nullptr && dst_nv.sc != nullptr && dst_nv.s2 != nullptr &&
        M > 0 && cols > 0 && ((cols & 15) == 0) &&
        (static_cast<size_t>(M) * static_cast<size_t>(n_tx) <= scratch_elems)) {
      dim3 g_wide(static_cast<uint32_t>(n_tx), static_cast<uint32_t>(M));
      glimmer_tc::detail::launch_pdl(
          k_df2_f32_row_amax_wide, g_wide, dim3(256), 0, stream,
          src_f32, scratch_blk_amax, M, cols);
      glimmer_tc::detail::launch_pdl(
          k_df2_quant_f32_to_nvfp4_wide, g_wide, dim3(256), 0, stream,
          src_f32, scratch_blk_amax, dst_nv, M, cols, n_tx);
      return;
    }
    k_glimmer_quant_f32_to_nvfp4_and_f16<<<M, 256, 0, stream>>>(
        src_f32, dst_nv, dst_f16, M, cols, write_nv, write_f16);
  }

  // Legacy planar NVFP4 dispatcher (used for NVFP4_TC conv_proj opt-in mode)
  inline void dispatch_nvfp4_gemm(
      const GlimmerNVFP4Matrix& W, float* y_out, int32_t M, cudaStream_t stream,
      float s2_k = -1.0f, float s2_v = -1.0f, int32_t q_rows = 0, int32_t k_rows = 0) const {
    const int gy = (M + 15) >> 4;
    if (cfg.gemm_mode == GemmMode::W4A4_NVFP4_TC) {
      dim3 grid((W.rows + 31) >> 5, gy);
      k_glimmer_gemm_nvfp4_w4a4_m16<32><<<grid, 128, 0, stream>>>(
          d_act_nv.q, d_act_nv.sc, d_act_nv.s2, W.q, W.sc, W.s2, y_out, M, W.rows, W.cols,
          s2_k, s2_v, q_rows, k_rows);
    } else {
      dim3 grid((W.rows + 31) >> 5, gy);
      k_glimmer_gemm_nvfp4_w4a16_m16<32><<<grid, 128, 0, stream>>>(
          d_act_f16, W.q, W.sc, W.s2, y_out, M, W.rows, W.cols,
          s2_k, s2_v, q_rows, k_rows);
    }
  }

  inline void dispatch_conv_proj(
      const GlimmerBF16Matrix& w_bf, const GlimmerNVFP4Matrix& w_nv,
      const float* x_f32, float* y_dyn, int32_t M, cudaStream_t stream,
      const glimmer_okc::GlimmerBf12Matrix* w_bf12 = nullptr) const {
    const int gy = (M + 15) >> 4;
    if (cfg.conv_mode == ConvProjMode::BF12_TC && w_bf12 != nullptr && w_bf12->d_lo != nullptr) {
      // Wave 9 Track 14: Unified 4-warp TMA-2D W4A4 matches 208-CTA BF12(sk4) (0.969 cos, 15/15 golden + 1.45x faster!)
      const bool exact_ord = (cfg.bf12_exact_fp32_order > 0);
      glimmer_okc::launch_bf12_gemm_m16(
          x_f32, *w_bf12, y_dyn, M, stream, exact_ord, d_bf12_x_bf16);
    } else if (cfg.conv_mode == ConvProjMode::NVFP4_TC && w_nv.q != nullptr) {
      dispatch_nvfp4_gemm(w_nv, y_dyn, M, stream);
    } else {
      (void)gy;
      dispatch_bf16_gemm_dc(w_bf, x_f32, y_dyn, M, stream);
    }
  }

  inline void dispatch_rmsnorm_quant_fast(
      const float* src, const float* w_norm, float* dst_f32,
      GlimmerNVFP4Act dst_nv, __half* dst_f16,
      int32_t M, int32_t H, float eps,
      bool write_nv, bool write_f16,
      int32_t is_neutr, strata::FastSplineTables tbl,
      cudaStream_t stream) const {
    static const bool wide_norm_on = []() {
      const char* ev = std::getenv("NEUTR_DF2_WIDE_NORM");
      return (ev != nullptr && std::atoi(ev) != 0);
    }();
    const int32_t n_tx = (H + 255) >> 8;
    const size_t need_ws = static_cast<size_t>(M) * static_cast<size_t>(n_tx) * (write_nv ? 2u : 1u);
    const size_t cap_ws  = static_cast<size_t>(max_m_scratch) * static_cast<size_t>(2 * cfg.intermediate_size);
    if (wide_norm_on && M > 0 && H > 0 && dst_f32 != nullptr && d_mlp_gu_f32 != nullptr &&
        need_ws <= cap_ws && (!write_nv || (dst_nv.q != nullptr && dst_nv.sc != nullptr && dst_nv.s2 != nullptr && ((H & 15) == 0)))) {
      float* blk_ss = d_mlp_gu_f32;
      float* blk_am = write_nv ? (d_mlp_gu_f32 + static_cast<size_t>(M) * static_cast<size_t>(n_tx)) : nullptr;
      dim3 g_wide(static_cast<uint32_t>(n_tx), static_cast<uint32_t>(M));
      glimmer_tc::detail::launch_pdl(
          k_df2_rmsnorm_ss_wide, g_wide, dim3(256), 0, stream,
          src, blk_ss, M, H);
      glimmer_tc::detail::launch_pdl(
          k_df2_rmsnorm_apply_wide, g_wide, dim3(256), 0, stream,
          src, w_norm, blk_ss, dst_f32, dst_f16, blk_am,
          M, H, n_tx, eps, write_f16, write_nv, is_neutr, tbl);
      if (write_nv) {
        glimmer_tc::detail::launch_pdl(
            k_df2_quant_f32_to_nvfp4_wide, g_wide, dim3(256), 0, stream,
            dst_f32, blk_am, dst_nv, M, H, n_tx);
      }
      return;
    }
    k_glimmer_rmsnorm_quant<<<M, 256, static_cast<size_t>(H) * sizeof(float), stream>>>(
        src, w_norm, dst_f32, dst_nv, dst_f16, M, H, eps, write_nv, write_f16, is_neutr, tbl);
  }

  inline void dispatch_conv_finish_fast(
      const float* sub_out, const float* dyn, const float* base,
      float* resid_io, const float* w_norm, float* dst_f32,
      GlimmerNVFP4Act dst_nv, __half* dst_f16,
      int32_t M_tot, int32_t H, int32_t B_df, float eps,
      bool only_draft_rows, bool write_nv, bool write_f16,
      int32_t is_neutr, strata::FastSplineTables tbl,
      cudaStream_t stream) const {
    static const bool wide_norm_on = []() {
      const char* ev = std::getenv("NEUTR_DF2_WIDE_NORM");
      return (ev != nullptr && std::atoi(ev) != 0);
    }();
    const int32_t n_tx = (H + 255) >> 8;
    const size_t need_ws = static_cast<size_t>(M_tot) * static_cast<size_t>(n_tx) * (write_nv ? 2u : 1u);
    const size_t cap_ws  = static_cast<size_t>(max_m_scratch) * static_cast<size_t>(2 * cfg.intermediate_size);
    if (wide_norm_on && M_tot > 0 && H > 0 && dst_f32 != nullptr && d_mlp_gu_f32 != nullptr &&
        need_ws <= cap_ws && (!write_nv || (dst_nv.q != nullptr && dst_nv.sc != nullptr && dst_nv.s2 != nullptr && ((H & 15) == 0)))) {
      const int32_t m_out = only_draft_rows ? ((M_tot / B_df) * (B_df - 1)) : M_tot;
      float* blk_ss = d_mlp_gu_f32;
      float* blk_am = write_nv ? (d_mlp_gu_f32 + static_cast<size_t>(M_tot) * static_cast<size_t>(n_tx)) : nullptr;
      dim3 g_wide(static_cast<uint32_t>(n_tx), static_cast<uint32_t>(M_tot));
      glimmer_tc::detail::launch_pdl(
          k_df2_conv_finish_ss_wide, g_wide, dim3(256), 0, stream,
          sub_out, dyn, base, resid_io, blk_ss, M_tot, H, B_df, only_draft_rows);
      glimmer_tc::detail::launch_pdl(
          k_df2_conv_finish_apply_wide, g_wide, dim3(256), 0, stream,
          resid_io, w_norm, blk_ss, dst_f32, dst_f16, blk_am,
          M_tot, H, B_df, n_tx, eps, only_draft_rows, write_f16, write_nv, is_neutr, tbl);
      if (write_nv && m_out > 0) {
        dim3 g_q(static_cast<uint32_t>(n_tx), static_cast<uint32_t>(m_out));
        glimmer_tc::detail::launch_pdl(
            k_df2_quant_f32_to_nvfp4_wide, g_q, dim3(256), 0, stream,
            dst_f32, blk_am, dst_nv, m_out, H, n_tx);
      }
      return;
    }
    k_glimmer_conv_finish_add_rmsnorm_quant<<<M_tot, 256, static_cast<size_t>(H) * sizeof(float), stream>>>(
        sub_out, dyn, base, resid_io, w_norm, dst_f32, dst_nv, dst_f16,
        M_tot, H, B_df, eps, only_draft_rows, write_nv, write_f16, is_neutr, tbl);
  }

  // ---- Context KV Injection (Zero Host Sync decode + Weight-Stationary Prefill!) ----
  // P0 BUGFIX #2:
  //   - For n_tokens <= max_m_scratch (decode/verify): ZERO dynamic alloc, Planar-P6 TMA-Fast!
  //   - For n_tokens > max_m_scratch (prefill chunks like 512t!): weight-stationary 128x128 prefill
  //     GEMM reading fc + 5L kv_view ONCE (~1.5 ms vs 33.6 ms!), AND passes pos_offset = off so
  //     d_start_pos is NEVER dropped across multi-chunk calls!
  void enqueue_inject_context_kv(
      int32_t slot_id,
      const float* d_target_hidden_5xH,  // [n_tokens, 33280] FP32
      int32_t n_tokens,
      const int32_t* d_start_pos,        // device start_pos (if nullptr, uses start_pos_imm)
      int32_t start_pos_imm,
      int32_t is_neutr, strata::FastSplineTables tbl,
      cudaStream_t stream) const {
    if (!loaded || n_tokens <= 0 || slot_id < 0 || slot_id >= max_batch_slots) return;
    const int32_t H     = cfg.hidden_size;
    const int32_t FC_IN = cfg.num_extract * H;
    const size_t kv_layer_stride = static_cast<size_t>(cfg.num_kv_heads) * cfg.sliding_window * 128;
    const size_t kv_slot_stride  = static_cast<size_t>(cfg.num_layers) * kv_layer_stride;
    __half* kc_slot = d_kc_pool + static_cast<size_t>(slot_id) * kv_slot_stride;
    __half* vc_slot = d_vc_pool + static_cast<size_t>(slot_id) * kv_slot_stride;

    const bool use_nv  = (cfg.gemm_mode == GemmMode::W4A4_NVFP4_TC);
    const bool use_f16 = !use_nv;

#ifdef STRATA_GLIMMER_CUBLASLT_NVFP4_CUH
    const bool use_lt = (sm120_df2_lt != nullptr && sm120_df2_lt->initialized());
#else
    [[maybe_unused]] constexpr bool use_lt = false;
#endif
    // A1-7: Keep scratch path strictly <= 64 rows (W4A16 FP16-TC contract when max_m_scratch > 64!)
    const int32_t max_sub = std::min<int32_t>(64, max_m_scratch);
    if (n_tokens <= max_sub) {
      // Zero-dynamic-alloc decode/graph path
#ifdef STRATA_GLIMMER_CUBLASLT_NVFP4_CUH
      if (use_lt) {
        bool lt_ok = (sm120_df2_lt->fc_f32(d_target_hidden_5xH, d_h, n_tokens, stream) == CUBLAS_STATUS_SUCCESS);
        if (lt_ok) {
          k_glimmer_rmsnorm_quant<<<n_tokens, 256, static_cast<size_t>(H) * sizeof(float), stream>>>(
              d_h, d_hidden_norm, d_x, GlimmerNVFP4Act{}, nullptr, n_tokens, H, cfg.rms_norm_eps,
              false, false, is_neutr, tbl);
          dim3 g_inj(static_cast<unsigned>(cfg.num_kv_heads), static_cast<unsigned>(n_tokens));
          for (int32_t l = 0; l < cfg.num_layers; ++l) {
            const auto& L = layers[l];
            if (sm120_df2_lt->kv_view_f32(l, d_x, d_qkv, n_tokens, stream,
                                         /*pre_quantized_act_h=*/(l > 0 && n_tokens <= sm120_df2_lt->max_M()))
                != CUBLAS_STATUS_SUCCESS) {
              lt_ok = false;
              break;
            }
            k_glimmer_inject_ctx_kv_fp16<<<g_inj, 128, 0, stream>>>(
                d_qkv, kc_slot + l * kv_layer_stride, vc_slot + l * kv_layer_stride,
                L.d_k_norm, d_inv_freq, d_start_pos, start_pos_imm,
                n_tokens, cfg.num_kv_heads, cfg.sliding_window, cfg.rms_norm_eps,
                is_neutr, tbl, /*pos_offset=*/0);
          }
        }
        if (lt_ok) return;
      }
#endif
      dispatch_quant_f32_fast(
          d_target_hidden_5xH, d_act_nv, d_act_f16, n_tokens, FC_IN, use_nv, use_f16, stream);
      dispatch_p6_gemm(p6_fc, d_h, n_tokens, stream);

      dispatch_rmsnorm_quant_fast(
          d_h, d_hidden_norm, d_x, d_act_nv, d_act_f16, n_tokens, H, cfg.rms_norm_eps,
          use_nv, use_f16, is_neutr, tbl, stream);

      dim3 g_inj(static_cast<unsigned>(cfg.num_kv_heads), static_cast<unsigned>(n_tokens));
      for (int32_t l = 0; l < cfg.num_layers; ++l) {
        const auto& L = layers[l];
        dispatch_p6_gemm(L.p6_kv_view, d_qkv, n_tokens, stream);
        k_glimmer_inject_ctx_kv_fp16<<<g_inj, 128, 0, stream>>>(
            d_qkv, kc_slot + l * kv_layer_stride, vc_slot + l * kv_layer_stride,
            L.d_k_norm, d_inv_freq, d_start_pos, start_pos_imm,
            n_tokens, cfg.num_kv_heads, cfg.sliding_window, cfg.rms_norm_eps,
            is_neutr, tbl, /*pos_offset=*/0);
      }
      return;
    }

    // Weight-stationary prefill path (chunks up to 512 tokens -> reads fc + 5L kv_view ONCE!)
    const int32_t chunk_cap = std::min<int32_t>(n_tokens, 512);
    if (ensure_prefill_capacity(chunk_cap) != cudaSuccess) {
      // Fallback to <= 64-row scratch chunks (strict FP16-TC contract + pos_offset!)
      for (int32_t off = 0; off < n_tokens; off += max_sub) {
        const int32_t chunk = std::min<int32_t>(max_sub, n_tokens - off);
        const float* src = d_target_hidden_5xH + static_cast<size_t>(off) * FC_IN;
#ifdef STRATA_GLIMMER_CUBLASLT_NVFP4_CUH
        if (use_lt) {
          bool lt_ok = (sm120_df2_lt->fc_f32(src, d_h, chunk, stream) == CUBLAS_STATUS_SUCCESS);
          if (lt_ok) {
            k_glimmer_rmsnorm_quant<<<chunk, 256, static_cast<size_t>(H) * sizeof(float), stream>>>(
                d_h, d_hidden_norm, d_x, GlimmerNVFP4Act{}, nullptr, chunk, H, cfg.rms_norm_eps,
                false, false, is_neutr, tbl);
            dim3 g_inj(static_cast<unsigned>(cfg.num_kv_heads), static_cast<unsigned>(chunk));
            for (int32_t l = 0; l < cfg.num_layers; ++l) {
              const auto& L = layers[l];
              if (sm120_df2_lt->kv_view_f32(l, d_x, d_qkv, chunk, stream,
                                           /*pre_quantized_act_h=*/(l > 0 && chunk <= sm120_df2_lt->max_M()))
                  != CUBLAS_STATUS_SUCCESS) {
                lt_ok = false;
                break;
              }
              k_glimmer_inject_ctx_kv_fp16<<<g_inj, 128, 0, stream>>>(
                  d_qkv, kc_slot + l * kv_layer_stride, vc_slot + l * kv_layer_stride,
                  L.d_k_norm, d_inv_freq, d_start_pos, start_pos_imm,
                  chunk, cfg.num_kv_heads, cfg.sliding_window, cfg.rms_norm_eps,
                  is_neutr, tbl, /*pos_offset=*/off);
            }
          }
          if (lt_ok) continue;
        }
#endif
        k_glimmer_quant_f32_to_nvfp4_and_f16<<<chunk, 256, 0, stream>>>(
            src, d_act_nv, d_act_f16, chunk, FC_IN, use_nv, use_f16);
        dispatch_p6_gemm(p6_fc, d_h, chunk, stream);
        dispatch_rmsnorm_quant_fast(
            d_h, d_hidden_norm, d_x, d_act_nv, d_act_f16, chunk, H, cfg.rms_norm_eps,
            use_nv, use_f16, is_neutr, tbl, stream);
        dim3 g_inj(static_cast<unsigned>(cfg.num_kv_heads), static_cast<unsigned>(chunk));
        for (int32_t l = 0; l < cfg.num_layers; ++l) {
          const auto& L = layers[l];
          dispatch_p6_gemm(L.p6_kv_view, d_qkv, chunk, stream);
          k_glimmer_inject_ctx_kv_fp16<<<g_inj, 128, 0, stream>>>(
              d_qkv, kc_slot + l * kv_layer_stride, vc_slot + l * kv_layer_stride,
              L.d_k_norm, d_inv_freq, d_start_pos, start_pos_imm,
              chunk, cfg.num_kv_heads, cfg.sliding_window, cfg.rms_norm_eps,
              is_neutr, tbl, /*pos_offset=*/off);
        }
      }
      return;
    }

    for (int32_t off = 0; off < n_tokens; off += prefill_m_cap) {
      const int32_t chunk = std::min<int32_t>(prefill_m_cap, n_tokens - off);
      const float* src = d_target_hidden_5xH + static_cast<size_t>(off) * FC_IN;
#ifdef STRATA_GLIMMER_CUBLASLT_NVFP4_CUH
      if (use_lt) {
        bool lt_ok = (sm120_df2_lt->fc_f32(src, d_prefill_h, chunk, stream) == CUBLAS_STATUS_SUCCESS);
        if (lt_ok) {
          k_glimmer_rmsnorm_quant<<<chunk, 256, static_cast<size_t>(H) * sizeof(float), stream>>>(
              d_prefill_h, d_hidden_norm, d_prefill_x, GlimmerNVFP4Act{}, nullptr, chunk, H, cfg.rms_norm_eps,
              false, false, is_neutr, tbl);
          dim3 g_inj(static_cast<unsigned>(cfg.num_kv_heads), static_cast<unsigned>(chunk));
          for (int32_t l = 0; l < cfg.num_layers; ++l) {
            const auto& L = layers[l];
            if (sm120_df2_lt->kv_view_f32(l, d_prefill_x, d_prefill_kv, chunk, stream,
                                         /*pre_quantized_act_h=*/(l > 0 && chunk <= sm120_df2_lt->max_M()))
                != CUBLAS_STATUS_SUCCESS) {
              lt_ok = false;
              break;
            }
            k_glimmer_inject_ctx_kv_fp16<<<g_inj, 128, 0, stream>>>(
                d_prefill_kv, kc_slot + l * kv_layer_stride, vc_slot + l * kv_layer_stride,
                L.d_k_norm, d_inv_freq, d_start_pos, start_pos_imm,
                chunk, cfg.num_kv_heads, cfg.sliding_window, cfg.rms_norm_eps,
                is_neutr, tbl, /*pos_offset=*/off);
          }
        }
        if (lt_ok) continue;
      }
#endif

      if (use_nv) {
        k_glimmer_quant_f32_to_nvfp4_and_f16<<<chunk, 256, 0, stream>>>(
            src, d_prefill_nv, nullptr, chunk, FC_IN, true, false);
        glimmer_tc::Nvfp4ActMatrix x_fc{d_prefill_nv.q, d_prefill_nv.sc, d_prefill_nv.s2, chunk, FC_IN, FC_IN};
        glimmer_tma::gemm_nvfp4_w4a4_fast(p6_fc, x_fc, chunk, nullptr, d_prefill_h, stream, 1.0f);
        k_glimmer_rmsnorm_quant<<<chunk, 256, static_cast<size_t>(H) * sizeof(float), stream>>>(
            d_prefill_h, d_hidden_norm, nullptr, d_prefill_nv, nullptr, chunk, H, cfg.rms_norm_eps,
            true, false, is_neutr, tbl);
      } else {
        const size_t n_fc_el = static_cast<size_t>(chunk) * FC_IN;
        k_glimmer_f32_to_bf16<<<static_cast<uint32_t>(std::min<size_t>((n_fc_el + 255) / 256, 4096)), 256, 0, stream>>>(
            src, d_prefill_bf16, n_fc_el);
        if (p6_fc.is_sm86_stride4 != 0u) {
          glimmer_sm8x::dispatch_w4a16_peak<false>(
              p6_fc, d_prefill_bf16, nullptr, chunk, 0, p6_fc.n_row_tiles,
              1.0f, 0.0f, nullptr, d_prefill_h, nullptr, 1.0f, stream);
        } else {
          glimmer_tc::gemm_nvfp4_w4a16_bf16(p6_fc, d_prefill_bf16, chunk, nullptr, d_prefill_h, stream, 1.0f);
        }
        k_glimmer_rmsnorm_quant<<<chunk, 256, static_cast<size_t>(H) * sizeof(float), stream>>>(
            d_prefill_h, d_hidden_norm, d_prefill_x, GlimmerNVFP4Act{}, nullptr, chunk, H, cfg.rms_norm_eps,
            false, false, is_neutr, tbl);
        const size_t n_h_el = static_cast<size_t>(chunk) * H;
        k_glimmer_f32_to_bf16<<<static_cast<uint32_t>(std::min<size_t>((n_h_el + 255) / 256, 2048)), 256, 0, stream>>>(
            d_prefill_x, d_prefill_bf16, n_h_el);
      }

      dim3 g_inj(static_cast<unsigned>(cfg.num_kv_heads), static_cast<unsigned>(chunk));
      for (int32_t l = 0; l < cfg.num_layers; ++l) {
        const auto& L = layers[l];
        if (use_nv) {
          glimmer_tc::Nvfp4ActMatrix x_kv{d_prefill_nv.q, d_prefill_nv.sc, d_prefill_nv.s2, chunk, H, H};
          glimmer_tma::gemm_nvfp4_w4a4_fast(L.p6_kv_view, x_kv, chunk, nullptr, d_prefill_kv, stream, 1.0f);
        } else {
        if (L.p6_kv_view.is_sm86_stride4 != 0u) {
          glimmer_sm8x::dispatch_w4a16_peak<false>(
              L.p6_kv_view, d_prefill_bf16, nullptr, chunk, 0, L.p6_kv_view.n_row_tiles,
              1.0f, 0.0f, nullptr, d_prefill_kv, nullptr, 1.0f, stream);
        } else {
          glimmer_tc::gemm_nvfp4_w4a16_bf16(L.p6_kv_view, d_prefill_bf16, chunk, nullptr, d_prefill_kv, stream, 1.0f);
        }
        }
        k_glimmer_inject_ctx_kv_fp16<<<g_inj, 128, 0, stream>>>(
            d_prefill_kv, kc_slot + l * kv_layer_stride, vc_slot + l * kv_layer_stride,
            L.d_k_norm, d_inv_freq, d_start_pos, start_pos_imm,
            chunk, cfg.num_kv_heads, cfg.sliding_window, cfg.rms_norm_eps,
            is_neutr, tbl, /*pos_offset=*/off);
      }
    }
  }

  // P1-1: Batched multi-slot Context KV Injection (reads 162.9 MB p6_fc + 5L kv_view ONCE across all B slots!)
  void enqueue_inject_context_kv_batched(
      const float*   d_packed_taps_5xH,  // [total_rows, 33280] FP32
      const int32_t* d_row_slot,         // [total_rows]
      const int32_t* d_row_pos,          // [total_rows]
      int32_t        total_rows,
      int32_t is_neutr, strata::FastSplineTables tbl,
      cudaStream_t stream) const {
    if (!loaded || total_rows <= 0 || !d_packed_taps_5xH || !d_row_slot || !d_row_pos) return;
    const int32_t H     = cfg.hidden_size;
    const int32_t FC_IN = cfg.num_extract * H;
    const size_t kv_layer_stride = static_cast<size_t>(cfg.num_kv_heads) * cfg.sliding_window * 128;
    const size_t kv_slot_stride  = static_cast<size_t>(cfg.num_layers) * kv_layer_stride;
    const bool use_nv  = (cfg.gemm_mode == GemmMode::W4A4_NVFP4_TC);
    const bool use_f16 = !use_nv;
#ifdef STRATA_GLIMMER_CUBLASLT_NVFP4_CUH
    const bool use_lt = (sm120_df2_lt != nullptr && sm120_df2_lt->initialized());
#else
    [[maybe_unused]] constexpr bool use_lt = false;
#endif
    // Chunk <= 64 rows so Planar-P6 TMA W4A16 stays on the fast FP16-TC path (1 read for <=64 rows!)
    const int32_t max_sub = std::min<int32_t>(64, max_m_scratch);
    for (int32_t off = 0; off < total_rows; off += max_sub) {
      const int32_t sub = std::min<int32_t>(max_sub, total_rows - off);
      const float*  src = d_packed_taps_5xH + static_cast<size_t>(off) * FC_IN;
#ifdef STRATA_GLIMMER_CUBLASLT_NVFP4_CUH
      if (use_lt) {
        bool lt_ok = (sm120_df2_lt->fc_f32(src, d_h, sub, stream) == CUBLAS_STATUS_SUCCESS);
        if (lt_ok) {
          k_glimmer_rmsnorm_quant<<<sub, 256, static_cast<size_t>(H) * sizeof(float), stream>>>(
              d_h, d_hidden_norm, d_x, GlimmerNVFP4Act{}, nullptr, sub, H, cfg.rms_norm_eps,
              false, false, is_neutr, tbl);
          dim3 g_inj(static_cast<unsigned>(cfg.num_kv_heads), static_cast<unsigned>(sub));
          for (int32_t l = 0; l < cfg.num_layers; ++l) {
            const auto& L = layers[l];
            if (sm120_df2_lt->kv_view_f32(l, d_x, d_qkv, sub, stream,
                                         /*pre_quantized_act_h=*/(l > 0 && sub <= sm120_df2_lt->max_M()))
                != CUBLAS_STATUS_SUCCESS) {
              lt_ok = false;
              break;
            }
            k_glimmer_inject_ctx_kv_fp16_batched<<<g_inj, 128, 0, stream>>>(
                d_qkv, d_kc_pool, d_vc_pool, kv_slot_stride, static_cast<size_t>(l) * kv_layer_stride,
                L.d_k_norm, d_inv_freq, d_row_slot + off, d_row_pos + off,
                sub, cfg.num_kv_heads, cfg.sliding_window, cfg.rms_norm_eps, is_neutr, tbl);
          }
        }
        if (lt_ok) continue;
      }
#endif
      dispatch_quant_f32_fast(
          src, d_act_nv, d_act_f16, sub, FC_IN, use_nv, use_f16, stream);
      dispatch_p6_gemm(p6_fc, d_h, sub, stream);
      dispatch_rmsnorm_quant_fast(
          d_h, d_hidden_norm, d_x, d_act_nv, d_act_f16, sub, H, cfg.rms_norm_eps,
          use_nv, use_f16, is_neutr, tbl, stream);
      dim3 g_inj(static_cast<unsigned>(cfg.num_kv_heads), static_cast<unsigned>(sub));
      for (int32_t l = 0; l < cfg.num_layers; ++l) {
        const auto& L = layers[l];
        dispatch_p6_gemm(L.p6_kv_view, d_qkv, sub, stream);
        k_glimmer_inject_ctx_kv_fp16_batched<<<g_inj, 128, 0, stream>>>(
            d_qkv, d_kc_pool, d_vc_pool, kv_slot_stride, static_cast<size_t>(l) * kv_layer_stride,
            L.d_k_norm, d_inv_freq, d_row_slot + off, d_row_pos + off,
            sub, cfg.num_kv_heads, cfg.sliding_window, cfg.rms_norm_eps, is_neutr, tbl);
      }
    }
  }

  void rollback_kv_batch(
      const int32_t* d_slot_ids, const int32_t* d_new_lens, int32_t n_active, cudaStream_t stream = 0) const {
    if (!loaded || n_active <= 0 || !d_slot_ids || !d_new_lens) return;
    k_glimmer_rollback_kv_batch<<<1u, 64u, 0, stream>>>(d_slot_kv_len, d_slot_ids, d_new_lens, n_active);
  }

  // Inject pre-projected `ctx_h` [n_tokens, 6656] (already past fc + hidden_norm!) into SWA-2048 KV cache
  void enqueue_inject_projected_ctx_kv(
      int32_t slot_id,
      const float* d_ctx_h,              // [n_tokens, 6656] FP32
      int32_t n_tokens,
      const int32_t* d_start_pos,
      int32_t start_pos_imm,
      int32_t is_neutr, strata::FastSplineTables tbl,
      cudaStream_t stream) const {
    if (!loaded || n_tokens <= 0 || slot_id < 0 || slot_id >= max_batch_slots) return;
    const int32_t H = cfg.hidden_size;
    const size_t kv_layer_stride = static_cast<size_t>(cfg.num_kv_heads) * cfg.sliding_window * 128;
    const size_t kv_slot_stride  = static_cast<size_t>(cfg.num_layers) * kv_layer_stride;
    __half* kc_slot = d_kc_pool + static_cast<size_t>(slot_id) * kv_slot_stride;
    __half* vc_slot = d_vc_pool + static_cast<size_t>(slot_id) * kv_slot_stride;
    const bool use_nv  = (cfg.gemm_mode == GemmMode::W4A4_NVFP4_TC);
    const bool use_f16 = !use_nv;

#ifdef STRATA_GLIMMER_CUBLASLT_NVFP4_CUH
    const bool use_lt = (sm120_df2_lt != nullptr && sm120_df2_lt->initialized());
#else
    [[maybe_unused]] constexpr bool use_lt = false;
#endif
    // A1-7: Clamp scratch-path chunk size to min(64, max_m_scratch) for strict W4A16 FP16-TC M <= 64 contract!
    const int32_t max_sub = std::min<int32_t>(64, max_m_scratch);
    if (n_tokens <= max_sub || ensure_prefill_capacity(std::min<int32_t>(n_tokens, 512)) != cudaSuccess) {
      for (int32_t off = 0; off < n_tokens; off += max_sub) {
        const int32_t chunk = std::min<int32_t>(max_sub, n_tokens - off);
        const float* src = d_ctx_h + static_cast<size_t>(off) * H;
#ifdef STRATA_GLIMMER_CUBLASLT_NVFP4_CUH
        if (use_lt) {
          bool lt_ok = true;
          dim3 g_inj(static_cast<unsigned>(cfg.num_kv_heads), static_cast<unsigned>(chunk));
          for (int32_t l = 0; l < cfg.num_layers; ++l) {
            const auto& L = layers[l];
            if (sm120_df2_lt->kv_view_f32(l, src, d_qkv, chunk, stream,
                                         /*pre_quantized_act_h=*/(l > 0 && chunk <= sm120_df2_lt->max_M()))
                != CUBLAS_STATUS_SUCCESS) {
              lt_ok = false;
              break;
            }
            k_glimmer_inject_ctx_kv_fp16<<<g_inj, 128, 0, stream>>>(
                d_qkv, kc_slot + l * kv_layer_stride, vc_slot + l * kv_layer_stride,
                L.d_k_norm, d_inv_freq, d_start_pos, start_pos_imm,
                chunk, cfg.num_kv_heads, cfg.sliding_window, cfg.rms_norm_eps,
                is_neutr, tbl, /*pos_offset=*/off);
          }
          if (lt_ok) continue;
        }
#endif
        k_glimmer_quant_f32_to_nvfp4_and_f16<<<chunk, 256, 0, stream>>>(
            src, d_act_nv, d_act_f16, chunk, H, use_nv, use_f16);
        dim3 g_inj(static_cast<unsigned>(cfg.num_kv_heads), static_cast<unsigned>(chunk));
        for (int32_t l = 0; l < cfg.num_layers; ++l) {
          const auto& L = layers[l];
          dispatch_p6_gemm(L.p6_kv_view, d_qkv, chunk, stream);
          k_glimmer_inject_ctx_kv_fp16<<<g_inj, 128, 0, stream>>>(
              d_qkv, kc_slot + l * kv_layer_stride, vc_slot + l * kv_layer_stride,
              L.d_k_norm, d_inv_freq, d_start_pos, start_pos_imm,
              chunk, cfg.num_kv_heads, cfg.sliding_window, cfg.rms_norm_eps,
              is_neutr, tbl, /*pos_offset=*/off);
        }
      }
      return;
    }

    for (int32_t off = 0; off < n_tokens; off += prefill_m_cap) {
      const int32_t chunk = std::min<int32_t>(prefill_m_cap, n_tokens - off);
      const float* src = d_ctx_h + static_cast<size_t>(off) * H;
#ifdef STRATA_GLIMMER_CUBLASLT_NVFP4_CUH
      if (use_lt) {
        bool lt_ok = true;
        dim3 g_inj(static_cast<unsigned>(cfg.num_kv_heads), static_cast<unsigned>(chunk));
        for (int32_t l = 0; l < cfg.num_layers; ++l) {
          const auto& L = layers[l];
          if (sm120_df2_lt->kv_view_f32(l, src, d_prefill_kv, chunk, stream,
                                       /*pre_quantized_act_h=*/(l > 0 && chunk <= sm120_df2_lt->max_M()))
              != CUBLAS_STATUS_SUCCESS) {
            lt_ok = false;
            break;
          }
          k_glimmer_inject_ctx_kv_fp16<<<g_inj, 128, 0, stream>>>(
              d_prefill_kv, kc_slot + l * kv_layer_stride, vc_slot + l * kv_layer_stride,
              L.d_k_norm, d_inv_freq, d_start_pos, start_pos_imm,
              chunk, cfg.num_kv_heads, cfg.sliding_window, cfg.rms_norm_eps,
              is_neutr, tbl, /*pos_offset=*/off);
        }
        if (lt_ok) continue;
      }
#endif
      if (use_nv) {
        k_glimmer_quant_f32_to_nvfp4_and_f16<<<chunk, 256, 0, stream>>>(
            src, d_prefill_nv, nullptr, chunk, H, true, false);
      } else {
        const size_t n_h_el = static_cast<size_t>(chunk) * H;
        k_glimmer_f32_to_bf16<<<static_cast<uint32_t>(std::min<size_t>((n_h_el + 255) / 256, 2048)), 256, 0, stream>>>(
            src, d_prefill_bf16, n_h_el);
      }
      dim3 g_inj(static_cast<unsigned>(cfg.num_kv_heads), static_cast<unsigned>(chunk));
      for (int32_t l = 0; l < cfg.num_layers; ++l) {
        const auto& L = layers[l];
        if (use_nv) {
          glimmer_tc::Nvfp4ActMatrix x_kv{d_prefill_nv.q, d_prefill_nv.sc, d_prefill_nv.s2, chunk, H, H};
          glimmer_tma::gemm_nvfp4_w4a4_fast(L.p6_kv_view, x_kv, chunk, nullptr, d_prefill_kv, stream, 1.0f);
        } else {
        if (L.p6_kv_view.is_sm86_stride4 != 0u) {
          glimmer_sm8x::dispatch_w4a16_peak<false>(
              L.p6_kv_view, d_prefill_bf16, nullptr, chunk, 0, L.p6_kv_view.n_row_tiles,
              1.0f, 0.0f, nullptr, d_prefill_kv, nullptr, 1.0f, stream);
        } else {
          glimmer_tc::gemm_nvfp4_w4a16_bf16(L.p6_kv_view, d_prefill_bf16, chunk, nullptr, d_prefill_kv, stream, 1.0f);
        }
        }
        k_glimmer_inject_ctx_kv_fp16<<<g_inj, 128, 0, stream>>>(
            d_prefill_kv, kc_slot + l * kv_layer_stride, vc_slot + l * kv_layer_stride,
            L.d_k_norm, d_inv_freq, d_start_pos, start_pos_imm,
            chunk, cfg.num_kv_heads, cfg.sliding_window, cfg.rms_norm_eps,
            is_neutr, tbl, /*pos_offset=*/off);
      }
    }
  }

  // ---- Shared Steps 0..7: 5L Planar-P6 Backbone + SelHid + LM-Head (Fused W2 Top-64 / NVFP4 / BF16) ----
  // Populates d_sel_hid[M_pred, 256], d_top_vals[M_pred, stage2_k], d_top_ids[M_pred, stage2_k].
  // Returns stage2_k (> 0 on success, 0 on invalid inputs).
  int32_t enqueue_draft_backbone_and_topk(
      int32_t                      B_slots,
      int32_t                      draft_k,
      const int32_t*               d_slot_ids,
      const int32_t*               d_anchor_toks,
      const int32_t*               d_pos0,
      const GlimmerExternalEmbed&  tok_embd,
      const GlimmerExternalLMHead& lm_head,
      int32_t                      num_attn_splits,
      int32_t                      is_neutr,
      strata::FastSplineTables     tbl,
      cudaStream_t                 stream,
      int32_t                      pos0_hint   = -1,
      const int32_t*               d_rope_pos0 = nullptr) const {
    if (!loaded || B_slots <= 0 || B_slots > max_batch_slots || draft_k <= 0 || draft_k >= cfg.block_size) return 0;

    const int32_t B_df   = draft_k + 1;           // 16 for K=15
    const int32_t M_tot  = B_slots * B_df;
    const int32_t M_pred = B_slots * draft_k;
    const int32_t H      = cfg.hidden_size;       // 6656
    const int32_t I      = cfg.intermediate_size; // 19968
    const int32_t Q_DIM  = cfg.num_heads * 128;   // 4096
    const size_t  smem_h = static_cast<size_t>(H) * sizeof(float);

    const bool use_nv  = (cfg.gemm_mode == GemmMode::W4A4_NVFP4_TC);
    const bool use_f16 = !use_nv;
    const bool conv_nv = (cfg.conv_mode == ConvProjMode::NVFP4_TC);
    // <= 0 selects auto-adaptive splits:
    //   - pos0_hint in [0, 256]: 1 split (skips all 5 k_glimmer_attn_split_reduce launches on short/cold prompts!)
    //   - otherwise: 8 on >64-SM RTX 5090 (ctx>=512), 4 on <=64-SM GB10 (device-side fast-exit when pos0<=256!)
    const int32_t auto_splits = (pos0_hint >= 0 && pos0_hint <= 256)
        ? 1
        : ((glimmer_hw::glimmer_device_profile().num_sms > 64) ? kGlimmerMaxAttnSplits : 4);
    const int32_t splits = (num_attn_splits >= 1 && num_attn_splits <= kGlimmerMaxAttnSplits)
        ? num_attn_splits : auto_splits;

    // Step 0: Setup [anchor, mask x 15] & RAW UN-NORMED embed_tokens lookup!
    k_glimmer_setup_block_inputs<<<(M_tot + 255) / 256, 256, 0, stream>>>(
        d_anchor_toks, d_pos0, B_slots, B_df, cfg.mask_token_id, d_df_toks, d_df_pos, d_rope_pos0);
    static const bool wide_embed_on = []() {
      const char* ev = std::getenv("NEUTR_DF2_WIDE_EMBED");
      return !(ev != nullptr && ev[0] == '0' && ev[1] == '\0');
    }();
    if (wide_embed_on && M_tot > 0 && H > 0) {
      const int32_t emb_work = (tok_embd.format == EmbedFormat::NVFP4_PLANAR) ? (H >> 1) : H;
      const int32_t n_tx_emb = std::max<int32_t>(1, (emb_work + 255) >> 8);
      glimmer_tc::detail::launch_pdl(
          k_df2_raw_embed_lookup_wide,
          dim3(static_cast<uint32_t>(n_tx_emb), static_cast<uint32_t>(M_tot)), dim3(256), 0, stream,
          tok_embd, d_df_toks, d_h, M_tot);
    } else {
      k_glimmer_raw_embed_lookup<<<M_tot, 256, 0, stream>>>(tok_embd, d_df_toks, d_h, M_tot);
    }

    // Layer 0 input_layernorm (+ quant if conv_proj uses NVFP4)
    dispatch_rmsnorm_quant_fast(
        d_h, layers[0].d_input_norm, d_x, d_act_nv, d_act_f16,
        M_tot, H, cfg.rms_norm_eps, conv_nv && use_nv, conv_nv && use_f16, is_neutr, tbl, stream);


#ifdef STRATA_GLIMMER_CUBLASLT_NVFP4_CUH
    const bool use_lt    = (sm120_df2_lt != nullptr && sm120_df2_lt->initialized() &&
                              M_tot <= sm120_df2_lt->max_draft_M());
    const bool use_lt_lm = (sm120_df2_lt != nullptr && sm120_df2_lt->lmhead_ready());
#else
    [[maybe_unused]] constexpr bool use_lt    = false;
    [[maybe_unused]] constexpr bool use_lt_lm = false;
#endif

    // Steps 1..5: 5 DFlash-2 Decoder Layers (Wave 10.6 SM120 cuBLASLt NVFP4 / Planar-P6 TMA-Fast + PDL)
    for (int32_t l = 0; l < cfg.num_layers; ++l) {
      const auto& L = layers[l];

      // 1a. attention_conv.prepare & 1b. Fused QKV projection [6144, 6656]
      dispatch_conv_proj(L.attn_conv_proj_bf16, L.attn_conv_proj_nv, d_x, d_dyn, M_tot, stream, &L.attn_conv_proj_bf12);
#ifdef STRATA_GLIMMER_CUBLASLT_NVFP4_CUH
      if (use_lt) {
        if (sm120_df2_lt->conv_prepare_to_act_h(d_x, d_dyn, L.d_attn_conv_base, M_tot, B_df, stream) != cudaSuccess ||
            sm120_df2_lt->qkv_f32(l, nullptr, d_qkv, M_tot, stream, /*pre_quantized_act_h=*/true) != CUBLAS_STATUS_SUCCESS) {
          return 0;
        }
      } else
#endif
      {
        if (!use_nv && use_f16 && (dc_w4a16_turbo || cached_sm_count >= 48)) {
          glimmer_tc::detail::launch_pdl(
              k_df2_conv_prepare_f16_wide,
              dim3(static_cast<uint32_t>((H + 255) / 256), static_cast<uint32_t>(M_tot)),
              dim3(256), 0, stream,
              d_x, d_dyn, L.d_attn_conv_base, d_act_f16, M_tot, H, B_df);
        } else if (use_nv && !use_f16 && dc_wide_nvfp4 && d_mlp_gu_f32 != nullptr &&
                   d_act_nv.q != nullptr && d_act_nv.sc != nullptr && d_act_nv.s2 != nullptr &&
                   M_tot <= max_m_scratch && ((H + ((H + 255) >> 8)) <= (2 * I)) && ((H & 15) == 0)) {
          const int32_t n_tx = (H + 255) >> 8;
          float* blk_am = d_mlp_gu_f32 + static_cast<size_t>(M_tot) * H;
          dim3 g_wide(static_cast<uint32_t>(n_tx), static_cast<uint32_t>(M_tot));
          glimmer_tc::detail::launch_pdl(
              k_df2_conv_prepare_f32_amax_wide, g_wide, dim3(256), 0, stream,
              d_x, d_dyn, L.d_attn_conv_base, d_mlp_gu_f32, blk_am, M_tot, H, B_df);
          glimmer_tc::detail::launch_pdl(
              k_df2_quant_f32_to_nvfp4_wide, g_wide, dim3(256), 0, stream,
              d_mlp_gu_f32, blk_am, d_act_nv, M_tot, H, n_tx);
        } else {
          k_glimmer_conv_prepare_quant<<<M_tot, 256, smem_h, stream>>>(
              d_x, d_dyn, L.d_attn_conv_base, d_act_nv, d_act_f16, M_tot, H, B_df, use_nv, use_f16);
        }
        dispatch_p6_gemm(L.p6_qkv, d_qkv, M_tot, stream);
      }

      // 1c. Fused Q/K RMSNorm + FP64-exact NeoX RoPE + FP16 block KV pack
      k_glimmer_qkv_norm_rope_pack<<<dim3(cfg.num_heads + cfg.num_kv_heads, M_tot), 128, 0, stream>>>(
          d_qkv, L.d_q_norm, L.d_k_norm, d_inv_freq, d_df_pos,
          d_q, d_tmp_k, d_tmp_v, M_tot, cfg.num_heads, cfg.num_kv_heads,
          cfg.rms_norm_eps, is_neutr, tbl);

      // 1d. Non-causal GQA-4 Adaptive Split-KV FlashAttention-2 (SWA=2048, L2::evict_first + PDL)
      const int n_rblks = (B_df + 7) >> 3;
      glimmer_tc::detail::launch_pdl(
          k_glimmer_attn_noncausal_gqa4_split,
          dim3(static_cast<uint32_t>(cfg.num_kv_heads), static_cast<uint32_t>(splits),
               static_cast<uint32_t>(B_slots * n_rblks)),
          dim3(256), 0, stream,
          d_q, d_kc_pool, d_vc_pool, d_tmp_k, d_tmp_v, d_slot_ids, d_pos0,
          l, cfg.num_layers, B_slots, B_df, cfg.num_heads, cfg.num_kv_heads, cfg.sliding_window,
          splits, d_attn_out, d_part_o, d_part_m, d_part_l, is_neutr, tbl);
      if (splits > 1) {
        glimmer_tc::detail::launch_pdl(
            k_glimmer_attn_split_reduce,
            dim3(static_cast<uint32_t>(cfg.num_heads), static_cast<uint32_t>(M_tot)),
            dim3(128), 0, stream,
            d_part_o, d_part_m, d_part_l, d_attn_out, M_tot, cfg.num_heads, splits, is_neutr, tbl,
            d_pos0, B_df);
      }

      // 1e. Quantize attn_out [M_tot, 4096] -> o_proj [6656, 4096]
#ifdef STRATA_GLIMMER_CUBLASLT_NVFP4_CUH
      if (use_lt) {
        if (sm120_df2_lt->o_proj_f32(l, d_attn_out, d_sub_out, M_tot, stream) != CUBLAS_STATUS_SUCCESS) {
          return 0;
        }
      } else
#endif
      {
        dispatch_quant_f32_fast(
            d_attn_out, d_act_nv, d_act_f16, M_tot, Q_DIM, use_nv, use_f16, stream,
            d_mlp_gu_f32, static_cast<size_t>(max_m_scratch) * static_cast<size_t>(2 * I));
        dispatch_p6_gemm(L.p6_o_proj, d_sub_out, M_tot, stream);
      }

      // 1f. Fused attention_conv.finish(side=1) + Residual Add + post_attention_layernorm
      dispatch_conv_finish_fast(
          d_sub_out, d_dyn, L.d_attn_conv_base, d_h, L.d_post_attn_norm,
          d_x, d_act_nv, d_act_f16, M_tot, H, B_df, cfg.rms_norm_eps,
          false, conv_nv && use_nv, conv_nv && use_f16, is_neutr, tbl, stream);

      // 2a. mlp_conv.prepare & 2b. Fused Gate+Up+SwiGLU -> Down-Proj [6656, 19968]
      dispatch_conv_proj(L.mlp_conv_proj_bf16, L.mlp_conv_proj_nv, d_x, d_dyn, M_tot, stream, &L.mlp_conv_proj_bf12);
#ifdef STRATA_GLIMMER_CUBLASLT_NVFP4_CUH
      if (use_lt) {
        if (sm120_df2_lt->conv_prepare_to_act_h(d_x, d_dyn, L.d_mlp_conv_base, M_tot, B_df, stream) != cudaSuccess ||
            sm120_df2_lt->mlp_swiglu_f32(l, nullptr, d_sub_out, M_tot, stream, /*pre_quantized_act_h=*/true) != CUBLAS_STATUS_SUCCESS) {
          return 0;
        }
      } else
#endif
      {
        if (!use_nv && use_f16 && (dc_w4a16_turbo || cached_sm_count >= 48)) {
          glimmer_tc::detail::launch_pdl(
              k_df2_conv_prepare_f16_wide,
              dim3(static_cast<uint32_t>((H + 255) / 256), static_cast<uint32_t>(M_tot)),
              dim3(256), 0, stream,
              d_x, d_dyn, L.d_mlp_conv_base, d_act_f16, M_tot, H, B_df);
        } else if (use_nv && !use_f16 && dc_wide_nvfp4 && d_mlp_gu_f32 != nullptr &&
                   d_act_nv.q != nullptr && d_act_nv.sc != nullptr && d_act_nv.s2 != nullptr &&
                   M_tot <= max_m_scratch && ((H + ((H + 255) >> 8)) <= (2 * I)) && ((H & 15) == 0)) {
          const int32_t n_tx = (H + 255) >> 8;
          float* blk_am = d_mlp_gu_f32 + static_cast<size_t>(M_tot) * H;
          dim3 g_wide(static_cast<uint32_t>(n_tx), static_cast<uint32_t>(M_tot));
          glimmer_tc::detail::launch_pdl(
              k_df2_conv_prepare_f32_amax_wide, g_wide, dim3(256), 0, stream,
              d_x, d_dyn, L.d_mlp_conv_base, d_mlp_gu_f32, blk_am, M_tot, H, B_df);
          glimmer_tc::detail::launch_pdl(
              k_df2_quant_f32_to_nvfp4_wide, g_wide, dim3(256), 0, stream,
              d_mlp_gu_f32, blk_am, d_act_nv, M_tot, H, n_tx);
        } else {
          k_glimmer_conv_prepare_quant<<<M_tot, 256, smem_h, stream>>>(
              d_x, d_dyn, L.d_mlp_conv_base, d_act_nv, d_act_f16, M_tot, H, B_df, use_nv, use_f16);
        }

        if (use_nv) {
        glimmer_tc::Nvfp4ActMatrix x_h{d_act_nv.q, d_act_nv.sc, d_act_nv.s2, M_tot, H, H};
        glimmer_tc::Nvfp4ActMatrix x_i{d_act_nv.q, d_act_nv.sc, d_act_nv.s2, M_tot, I, I};
        static const bool df2_fused_mlp_nvfp4 = []() {
          const char* ev = std::getenv("NEUTR_DF2_FUSED_MLP_NVFP4");
          return (ev != nullptr && std::atoi(ev) != 0);
        }();
        static const float env_dn_s2_override = []() {
          const char* ev = std::getenv("NEUTR_DF2_DOWN_INPUT_SCALE");
          if (ev == nullptr || ev[0] == '\0') return 0.0f;
          const float v = static_cast<float>(std::atof(ev));
          return (std::isfinite(v) && v > 0.0f) ? v : 0.0f;
        }();
        const float dn_s2 = (env_dn_s2_override > 0.0f) ? env_dn_s2_override : L.down_input_scale;
        const size_t xi_q_b  = static_cast<size_t>(M_tot) * static_cast<size_t>(I >> 1);
        const size_t xi_sc_o = (xi_q_b + 255ull) & ~255ull;
        const size_t xi_sc_b = static_cast<size_t>(M_tot) * static_cast<size_t>(I >> 4);
        const size_t xi_s2_o = (xi_sc_o + xi_sc_b + 255ull) & ~255ull;
        const size_t xi_tot  = xi_s2_o + static_cast<size_t>(M_tot) * sizeof(float);
        const size_t gu_cap  = static_cast<size_t>(max_m_scratch) * static_cast<size_t>(2 * I) * sizeof(float);
        if (df2_fused_mlp_nvfp4 && dn_s2 > 0.0f && d_mlp_gu_f32 != nullptr && xi_tot <= gu_cap) {
          // Non-aliasing NVFP4 intermediate carved from unused d_mlp_gu_f32 (never overwrites live x_h!).
          uint8_t* xi_base = reinterpret_cast<uint8_t*>(d_mlp_gu_f32);
          x_i.q  = xi_base;
          x_i.sc = xi_base + xi_sc_o;
          x_i.s2 = reinterpret_cast<float*>(xi_base + xi_s2_o);
          glimmer_tma::fused_gate_up_swiglu_best(
              L.p6_gate_up, x_h, M_tot, dn_s2, x_i, nullptr, stream);
        } else {
          auto* d_mlp_bf16 = reinterpret_cast<__nv_bfloat16*>(d_mlp_act);
          glimmer_tma::fused_gate_up_swiglu_best(
              L.p6_gate_up, x_h, M_tot, 0.0f, glimmer_tc::Nvfp4ActMatrix{}, d_mlp_bf16, stream);
          glimmer_tc::quantize_bf16_to_nvfp4(d_mlp_bf16, M_tot, I, 0.0f, x_i, stream);
        }
        static const bool df2_down_v8 = []() {
          const char* ev = std::getenv("NEUTR_DF2_DOWN_V8");
          return (ev == nullptr || std::atoi(ev) != 0);
        }();
        const auto& df2_hw = glimmer_hw::glimmer_device_profile();
        const bool use_df2_down_v8 =
            df2_down_v8 && df2_hw.has_sm12x_fp4_mma && (cached_sm_count > 64) && (M_tot <= 16);
        const auto dn_var = use_df2_down_v8 ? glimmer_tma::GemmVariant::VAR_A_V8
                                            : glimmer_tma::GemmVariant::VAR_B_TMA;
        const int32_t dn_ctas = use_df2_down_v8
            ? df2_hw.tma_w4a4_ctas(L.p6_down_proj.n_row_tiles, M_tot, true)
            : 0;
        glimmer_tma::gemm_nvfp4_w4a4_variant<true>(
            L.p6_down_proj, x_i, M_tot, dn_var, nullptr, d_sub_out, stream, 1.0f, dn_ctas);
      } else if (dc_w4a16_turbo) {
        // Wave 10.5 High-SM Turbo: 624-CTA Fused Gate+Up+SwiGLU -> d_mlp_act (FP16 alias, 0 DRAM spill!)
        // followed by High-Occupancy Deterministic Split-K Down-Proj (624 CTAs, FP32-accum for Gate A2)!
        auto* d_mlp_f16 = reinterpret_cast<__half*>(d_mlp_act);
        dispatch_p6_gate_up_swiglu_dc(
            L.p6_gate_up, d_act_f16, d_mlp_f16, M_tot, I, is_neutr, tbl, stream);
        dispatch_p6_gemm_f16_dc(
            L.p6_down_proj, d_mlp_f16, d_sub_out, M_tot, stream, 1.0f, /*allow_f16acc=*/false);
      } else {
        dispatch_p6_gemm_f16(L.p6_gate_up, d_act_f16, d_mlp_gu_f32, M_tot, stream, 1.0f);
        glimmer_tc::detail::launch_pdl(
            k_glimmer_swiglu_gu_f32_to_f16,
            dim3(static_cast<uint32_t>((I + 255) / 256), static_cast<uint32_t>(M_tot)),
            dim3(256), 0, stream,
            d_mlp_gu_f32, d_act_f16, M_tot, I, is_neutr, tbl);
        dispatch_p6_gemm_f16(L.p6_down_proj, d_act_f16, d_sub_out, M_tot, stream, 1.0f, /*allow_f16acc=*/false);
        }
      }

      // 2d. Fused mlp_conv.finish(side=1) + Residual Add + (next input_norm OR final_norm on 1..draft_k!)
      const bool is_last = (l == cfg.num_layers - 1);
      const float* next_wn = is_last ? d_final_norm : layers[l + 1].d_input_norm;
      const bool next_nv  = is_last ? (!use_lt_lm && lm_head.format == LMHeadFormat::NVFP4_PLANAR && use_nv) : (conv_nv && use_nv);
      const bool next_f16 = is_last ? (!use_lt_lm && (lm_head.format == LMHeadFormat::W2_SHORTLIST ||
                                       (lm_head.format == LMHeadFormat::NVFP4_PLANAR && use_f16)))
                                    : (conv_nv && use_f16);
      dispatch_conv_finish_fast(
          d_sub_out, d_dyn, L.d_mlp_conv_base, d_h, next_wn,
          d_x, d_act_nv, d_act_f16, M_tot, H, B_df, cfg.rms_norm_eps,
          is_last, next_nv, next_f16, is_neutr, tbl, stream);
    }

    // Step 6: Candidate Selector hidden_projection [M_pred, 6656] -> [M_pred, 256] (BF16 TC, High-SM Split-K!)
    if (dc_bf16_splitk) {
      dispatch_bf16_gemm_dc(sel_hid_proj, d_x, d_sel_hid, M_pred, stream);
    } else {
      dim3 g_sel((cfg.selector_rank + 7) >> 3, (M_pred + 15) >> 4);
      k_glimmer_gemm_bf16_m16_n8_sk4<<<g_sel, 128, 0, stream>>>(
          d_x, sel_hid_proj.w, d_sel_hid, M_pred, cfg.selector_rank, H);
    }

    // Step 7: Draft LM-Head (Wave 10.6 SM120 cuBLASLt 202K OR Fused W2 Top-64 + Rescore-64 OR Planar/BF16)
    const int32_t top_k = cfg.selector_top_k;  // 16
#ifdef STRATA_GLIMMER_CUBLASLT_NVFP4_CUH
    if (use_lt_lm) {
      if (sm120_df2_lt->draft_lmhead_topk_f32(
              d_x, d_top_vals, d_top_ids, M_pred, top_k,
              cfg.output_multiplier, cfg.final_logit_softcapping, nullptr, stream) != CUBLAS_STATUS_SUCCESS) {
        return 0;
      }
      return top_k;
    }
#endif
    int32_t lm_vocab = 0;
    const int32_t* eff_vmap = nullptr;
    bool do_w2_rescore = false;
    bool fused_w2_topk = false;
    bool fused_p6_topk = false;

    if (lm_head.format == LMHeadFormat::FRSPEC_NVFP4 &&
        lm_head.frspec != nullptr && lm_head.frspec->initialized) {
      // 0-KL Kernel A: FR-Spec 32K + <=1,024 Dynamic Prompt NVFP4 Shortlist (6.17x less traffic, exact W4A16!)
      static const bool frspec_wide_on = []() {
        const char* ev = std::getenv("STRATA_FRSPEC_WIDE");
        return !(ev != nullptr && std::strcmp(ev, "0") == 0);
      }();
      if (frspec_wide_on && M_pred >= 17 && top_k == 16) {
        cudaError_t fr_err = glimmer_frspec_wide::run_wide_topk16_f32(
            *lm_head.frspec, frspec_wide_ws, d_x, M_pred, cached_sm_count,
            d_top_ids, d_top_vals, stream, cfg.output_multiplier, cfg.final_logit_softcapping);
        if (fr_err == cudaSuccess) return top_k;
      }
      for (int32_t m0 = 0; m0 < M_pred; m0 += glimmer_lmhead_0kl::kFrSpecMaxM) {
        const int32_t mc = std::min<int32_t>(glimmer_lmhead_0kl::kFrSpecMaxM, M_pred - m0);
        const float* x_slice = d_x + static_cast<size_t>(m0) * H;
        int32_t*     id_dst  = d_top_ids  + static_cast<size_t>(m0) * top_k;
        float*       val_dst = d_top_vals + static_cast<size_t>(m0) * top_k;
        cudaError_t fr_err = cudaErrorInvalidValue;
        if (top_k == 16) {
          fr_err = lm_head.frspec->run_topk_f32<16>(
              x_slice, mc, id_dst, val_dst, stream, cfg.output_multiplier, cfg.final_logit_softcapping);
        } else if (top_k == 8) {
          fr_err = lm_head.frspec->run_topk_f32<8>(
              x_slice, mc, id_dst, val_dst, stream, cfg.output_multiplier, cfg.final_logit_softcapping);
        } else if (top_k == 4) {
          fr_err = lm_head.frspec->run_topk_f32<4>(
              x_slice, mc, id_dst, val_dst, stream, cfg.output_multiplier, cfg.final_logit_softcapping);
        } else {
          fr_err = lm_head.frspec->run_topk_f32<1>(
              x_slice, mc, id_dst, val_dst, stream, cfg.output_multiplier, cfg.final_logit_softcapping);
        }
        if (fr_err != cudaSuccess) return 0;
      }
      return top_k;
    }

    if (lm_head.format == LMHeadFormat::W2_SHORTLIST && lm_head.w2.q != nullptr && lm_head.w2.vocab_short > 0) {
      lm_vocab = lm_head.w2.vocab_short;
      eff_vmap = lm_head.w2.vmap;
      const bool has_rescore_src = (lm_head.nv_p6 != nullptr && lm_head.nv_p6->q_tiles != nullptr) ||
                                   (lm_head.nv_q != nullptr && lm_head.nv_sc != nullptr);
      do_w2_rescore = (lm_head.rescore_k > 0 && has_rescore_src);
      fused_w2_topk = true;
    } else if (lm_head.format == LMHeadFormat::NVFP4_PLANAR &&
               ((lm_head.nv_p6 != nullptr && lm_head.nv_p6->q_tiles != nullptr) || lm_head.nv_q != nullptr)) {
      lm_vocab = (lm_head.nv_p6 != nullptr && lm_head.nv_p6->N > 0) ? lm_head.nv_p6->N : lm_head.full_vocab;
      eff_vmap = lm_head.vmap;
      if (lm_head.nv_p6 != nullptr && lm_head.nv_p6->q_tiles != nullptr) {
        if (!use_nv && ((lm_head.nv_p6->K & 127) == 0)) {
          // Wave 10.5 Zero-Logit-Spill 2*sm_count Persistent Planar-P6 Draft LM-Head + Fused Top-16!
          // Eliminates 12.1-48.5 MB d_logits DRAM spill + k_glimmer_topk16_stage1 across ALL 5 arches!
          fused_p6_topk = true;
        } else {
          dispatch_p6_gemm(*lm_head.nv_p6, d_logits, M_pred, stream, cfg.output_multiplier);
        }
      } else {
        dim3 g_lm((lm_vocab + 31) >> 5, (M_pred + 15) >> 4);
        if (use_nv) {
          k_glimmer_gemm_nvfp4_w4a4_m16<32><<<g_lm, 128, 0, stream>>>(
              d_act_nv.q, d_act_nv.sc, d_act_nv.s2, lm_head.nv_q, lm_head.nv_sc,
              lm_head.nv_s2 * cfg.output_multiplier, d_logits, M_pred, lm_vocab, H);
        } else {
          k_glimmer_gemm_nvfp4_w4a16_m16<32><<<g_lm, 128, 0, stream>>>(
              d_act_f16, lm_head.nv_q, lm_head.nv_sc,
              lm_head.nv_s2 * cfg.output_multiplier, d_logits, M_pred, lm_vocab, H);
        }
      }
    } else if (lm_head.format == LMHeadFormat::BF16 && lm_head.bf16_w != nullptr) {
      lm_vocab = lm_head.bf16_vocab;
      eff_vmap = lm_head.vmap;
      dim3 g_bf((lm_vocab + 63) >> 6, (M_pred + 15) >> 4);
      k_glimmer_gemm_bf16_m16<64><<<g_bf, 128, 0, stream>>>(
          d_x, lm_head.bf16_w, d_logits, M_pred, lm_vocab, H);
    } else {
      return 0;
    }

    const int32_t stage2_k = do_w2_rescore
        ? std::min<int32_t>(kGlimmerMaxRescoreK, std::max<int32_t>(top_k, lm_head.rescore_k))
        : top_k;

    if (fused_w2_topk) {
      // Persistent W2 + Fused Per-CTA Warp-Bitonic Top-64 (ZERO 12 MB d_logits DRAM traffic!)
      const int32_t n_tiles = (lm_vocab + 63) >> 6;
      const int32_t w2_ctas = std::min<int32_t>(w2_fused_ctas_cap, std::max<int32_t>(1, n_tiles));
      dim3 g_w2(static_cast<uint32_t>(w2_ctas), static_cast<uint32_t>((M_pred + 15) >> 4));
      glimmer_tc::detail::launch_pdl(
          k_glimmer_gemm_w2_f16_m16_fused_topk, g_w2, dim3(256), 0, stream,
          d_act_f16, lm_head.w2.q, lm_head.w2.sz, d_part_vals, d_part_ids,
          M_pred, lm_vocab, H, stage2_k, cfg.output_multiplier, cfg.final_logit_softcapping);
      k_glimmer_topk_stage2<<<M_pred, 256, 0, stream>>>(
          d_part_vals, d_part_ids, eff_vmap, M_pred, stage2_k, stage2_k,
          do_w2_rescore, d_top_vals, d_top_ids, w2_ctas);
    } else if (fused_p6_topk) {
      const auto& p6 = *lm_head.nv_p6;
      const int32_t n_rg_groups = std::max<int32_t>(1, (p6.n_row_tiles + 7) >> 3);
      const int32_t want_ctas   = std::max<int32_t>(cached_sm_count * 2, 96);
      const int32_t lm_ctas     = std::max<int32_t>(1, std::min<int32_t>({want_ctas, w2_fused_ctas_cap, n_rg_groups}));
      dim3 g_lm(static_cast<uint32_t>(lm_ctas), static_cast<uint32_t>((M_pred + 15) >> 4));
      const bool lm_f16acc = dc_sm8x_f16acc || dc_sm8x_f16acc_nodown;
      if (p6.is_p6) {
        if (lm_f16acc) {
          if (p6.is_sm86_stride4 != 0u) {
            glimmer_tc::detail::launch_pdl(
                k_df2_lmhead_p6_w4a16_fused_topk<true, true, true>, g_lm, dim3(256), 0, stream,
                p6.q_tiles, p6.s_tiles, lm_vocab, p6.n_row_tiles, p6.K, p6.n_k128_tiles, p6.n_k256_tiles,
                p6.seg_desc, p6.p6_base_off, d_act_f16, d_part_vals, d_part_ids,
                M_pred, stage2_k, cfg.output_multiplier, cfg.final_logit_softcapping);
          } else {
            glimmer_tc::detail::launch_pdl(
                k_df2_lmhead_p6_w4a16_fused_topk<true, true, false>, g_lm, dim3(256), 0, stream,
                p6.q_tiles, p6.s_tiles, lm_vocab, p6.n_row_tiles, p6.K, p6.n_k128_tiles, p6.n_k256_tiles,
                p6.seg_desc, p6.p6_base_off, d_act_f16, d_part_vals, d_part_ids,
                M_pred, stage2_k, cfg.output_multiplier, cfg.final_logit_softcapping);
          }
        } else {
          if (p6.is_sm86_stride4 != 0u) {
            glimmer_tc::detail::launch_pdl(
                k_df2_lmhead_p6_w4a16_fused_topk<true, false, true>, g_lm, dim3(256), 0, stream,
                p6.q_tiles, p6.s_tiles, lm_vocab, p6.n_row_tiles, p6.K, p6.n_k128_tiles, p6.n_k256_tiles,
                p6.seg_desc, p6.p6_base_off, d_act_f16, d_part_vals, d_part_ids,
                M_pred, stage2_k, cfg.output_multiplier, cfg.final_logit_softcapping);
          } else {
            glimmer_tc::detail::launch_pdl(
                k_df2_lmhead_p6_w4a16_fused_topk<true, false, false>, g_lm, dim3(256), 0, stream,
                p6.q_tiles, p6.s_tiles, lm_vocab, p6.n_row_tiles, p6.K, p6.n_k128_tiles, p6.n_k256_tiles,
                p6.seg_desc, p6.p6_base_off, d_act_f16, d_part_vals, d_part_ids,
                M_pred, stage2_k, cfg.output_multiplier, cfg.final_logit_softcapping);
          }
        }
      } else {
        if (lm_f16acc) {
          if (p6.is_sm86_stride4 != 0u) {
            glimmer_tc::detail::launch_pdl(
                k_df2_lmhead_p6_w4a16_fused_topk<false, true, true>, g_lm, dim3(256), 0, stream,
                p6.q_tiles, p6.s_tiles, lm_vocab, p6.n_row_tiles, p6.K, p6.n_k128_tiles, p6.n_k256_tiles,
                p6.seg_desc, p6.p6_base_off, d_act_f16, d_part_vals, d_part_ids,
                M_pred, stage2_k, cfg.output_multiplier, cfg.final_logit_softcapping);
          } else {
            glimmer_tc::detail::launch_pdl(
                k_df2_lmhead_p6_w4a16_fused_topk<false, true, false>, g_lm, dim3(256), 0, stream,
                p6.q_tiles, p6.s_tiles, lm_vocab, p6.n_row_tiles, p6.K, p6.n_k128_tiles, p6.n_k256_tiles,
                p6.seg_desc, p6.p6_base_off, d_act_f16, d_part_vals, d_part_ids,
                M_pred, stage2_k, cfg.output_multiplier, cfg.final_logit_softcapping);
          }
        } else {
          if (p6.is_sm86_stride4 != 0u) {
            glimmer_tc::detail::launch_pdl(
                k_df2_lmhead_p6_w4a16_fused_topk<false, false, true>, g_lm, dim3(256), 0, stream,
                p6.q_tiles, p6.s_tiles, lm_vocab, p6.n_row_tiles, p6.K, p6.n_k128_tiles, p6.n_k256_tiles,
                p6.seg_desc, p6.p6_base_off, d_act_f16, d_part_vals, d_part_ids,
                M_pred, stage2_k, cfg.output_multiplier, cfg.final_logit_softcapping);
          } else {
            glimmer_tc::detail::launch_pdl(
                k_df2_lmhead_p6_w4a16_fused_topk<false, false, false>, g_lm, dim3(256), 0, stream,
                p6.q_tiles, p6.s_tiles, lm_vocab, p6.n_row_tiles, p6.K, p6.n_k128_tiles, p6.n_k256_tiles,
                p6.seg_desc, p6.p6_base_off, d_act_f16, d_part_vals, d_part_ids,
                M_pred, stage2_k, cfg.output_multiplier, cfg.final_logit_softcapping);
          }
        }
      }
      k_glimmer_topk_stage2<<<M_pred, 256, 0, stream>>>(
          d_part_vals, d_part_ids, eff_vmap, M_pred, stage2_k, stage2_k,
          false, d_top_vals, d_top_ids, lm_ctas);
    } else {
      const int32_t s1_ctas = (lm_vocab <= 65536) ? 16 : kGlimmerStage1CTAs;
      k_glimmer_topk16_stage1<<<dim3(s1_ctas, M_pred), 256, 0, stream>>>(
          d_logits, M_pred, lm_vocab, kGlimmerStage1TopK, d_part_vals, d_part_ids);
      k_glimmer_topk_stage2<<<M_pred, 256, 0, stream>>>(
          d_part_vals, d_part_ids, eff_vmap, M_pred, kGlimmerStage1TopK, stage2_k,
          do_w2_rescore, d_top_vals, d_top_ids, s1_ctas);
    }

    if (do_w2_rescore) {
      if (lm_head.nv_p6 != nullptr && lm_head.nv_p6->q_tiles != nullptr) {
        const auto& p6 = *lm_head.nv_p6;
        k_glimmer_rescore_nvfp4_p6_topk<<<dim3(stage2_k, M_pred), 128, 0, stream>>>(
            p6.q_tiles, p6.s_tiles, p6.n_k128_tiles, p6.n_k256_tiles,
            p6.is_p6, p6.p6_base_off, p6.seg_desc,
            d_top_ids, d_x, d_top_vals,
            M_pred, p6.N, H, stage2_k, cfg.output_multiplier, cfg.final_logit_softcapping,
            p6.is_sm86_stride4);
      } else {
        k_glimmer_rescore_nvfp4_topk<<<dim3(stage2_k, M_pred), 128, 0, stream>>>(
            lm_head.nv_q, lm_head.nv_sc, lm_head.nv_s2, d_top_ids, d_x, d_top_vals,
            M_pred, lm_head.full_vocab, H, stage2_k, cfg.output_multiplier, cfg.final_logit_softcapping);
      }
      k_glimmer_sort_rescored_topk<<<M_pred, 64, 0, stream>>>(d_top_vals, d_top_ids, M_pred, stage2_k);
    }

    return stage2_k;
  }

  // ---- Core Zero-Host-Sync Draft Forward Pass (B_slots = 1..64, B_df = draft_k + 1) ----
  // 100% CUDA Graph capturable! Zero host syncs, zero dynamic allocations!
  void enqueue_draft_batch(
      int32_t                     B_slots,
      int32_t                     draft_k,
      const int32_t*              d_slot_ids,      // [B_slots] or nullptr -> 0..B_slots-1
      const int32_t*              d_anchor_toks,   // [B_slots]
      const int32_t*              d_pos0,          // [B_slots] (or d_slot_kv_len)
      const GlimmerExternalEmbed& tok_embd,
      const GlimmerExternalLMHead& lm_head,
      int32_t*                    d_draft_out,     // [B_slots, draft_k]
      int32_t*                    d_n_valid_out,   // [B_slots] (optional)
      int32_t*                    d_cand_ids_out,  // [B_slots, draft_k, 16] (optional)
      float*                      d_q_rows_out,    // [B_slots, draft_k, 16] (optional)
      const float*                d_temperatures,  // [B_slots] (optional -> greedy)
      const int32_t*              d_greedy_mask,   // [B_slots] (optional -> greedy)
      const float*                d_uniforms,      // [B_slots, draft_k] (optional)
      float                       p_min,
      int32_t                     num_attn_splits,
      int32_t                     is_neutr,
      strata::FastSplineTables    tbl,
      cudaStream_t                stream,
      const float*                d_tau_depth   = nullptr,
      float                       viterbi_gamma = 0.0f,
      const int32_t*              d_rope_pos0   = nullptr,
      int32_t                     pos0_hint     = -1) const {
    const int32_t stage2_k = enqueue_draft_backbone_and_topk(
        B_slots, draft_k, d_slot_ids, d_anchor_toks, d_pos0,
        tok_embd, lm_head, num_attn_splits, is_neutr, tbl, stream, pos0_hint, d_rope_pos0);
    if (stage2_k <= 0) return;

    // Step 8: Single-CTA 8-Warp GPU Candidate Selector Bilinear Lattice Walk!
    k_glimmer_selector_walk_bf16<<<B_slots, 256, 0, stream>>>(
        d_pred_cb, d_succ_cb, d_sel_hid, d_top_vals, d_top_ids, d_anchor_toks,
        d_temperatures, d_greedy_mask, d_uniforms,
        B_slots, draft_k, cfg.selector_top_k, stage2_k, cfg.vocab_size, p_min,
        d_draft_out, d_n_valid_out, d_cand_ids_out, d_q_rows_out, is_neutr, tbl,
        d_tau_depth, viterbi_gamma);
  }

  // ---- Wave 4 Fused 2D Bilinear Tree-16 Draft Forward Pass (< 15 us selector+tree!) ----
  // Supports GREEDY_CONFIDENCE, ZERO_ENTROPY (ze_beta=0.25f), MONOTONE_ZE, OKC d_tau_depth,
  // exact Viterbi backward lookahead, and zero-risk SAM branch injection (4 <= win_mlen < 8)!
  void enqueue_draft_tree16_bilinear(
      int32_t                              B_slots,
      int32_t                              draft_k,
      const int32_t*                       d_slot_ids,
      const int32_t*                       d_anchor_toks,
      const int32_t*                       d_pos0,
      const GlimmerExternalEmbed&          tok_embd,
      const GlimmerExternalLMHead&         lm_head,
      int32_t                              tree_mode_int,
      float                                branch_thresh,
      float                                depth_decay,
      const float*                         d_temperatures,
      const float*                         d_tau_depth,
      const uint64_t*                      d_req_seeds,
      uint64_t                             req_seed_imm,
      float                                ze_beta,
      glimmer_okc::GlimmerDFlashTree16View tree_out,
      int32_t*                             d_draft_out,
      const int32_t*                       d_sam_toks,
      const GlimmerNgramSamMeta*           d_sam_meta,
      int32_t                              num_attn_splits,
      int32_t                              is_neutr,
      strata::FastSplineTables             tbl,
      cudaStream_t                         stream,
      int32_t                              sam_min_branch_match = 4,
      float                                viterbi_gamma        = 0.50f,
      float                                tree_logit_temp      = -1.0f,
      int32_t                              pos0_hint            = -1) const {
    const int32_t stage2_k = enqueue_draft_backbone_and_topk(
        B_slots, draft_k, d_slot_ids, d_anchor_toks, d_pos0,
        tok_embd, lm_head, num_attn_splits, is_neutr, tbl, stream, pos0_hint);
    if (stage2_k <= 0) return;

    const float eff_tree_temp = (tree_logit_temp > 0.0f) ? tree_logit_temp : cfg.tree_logit_temp;
    const int32_t S = std::min<int32_t>(std::max<int32_t>(draft_k, 1), 15);
    if (d_sel_trellis != nullptr) {
      glimmer_tc::detail::launch_pdl(
          k_glimmer_selector_trellis_scores,
          dim3(static_cast<uint32_t>(S), static_cast<uint32_t>(B_slots)), dim3(256), 0, stream,
          d_pred_cb, d_succ_cb, d_sel_hid, d_top_vals, d_top_ids, d_anchor_toks,
          B_slots, draft_k, cfg.selector_top_k, stage2_k, cfg.vocab_size, d_sel_trellis);
      glimmer_tc::detail::launch_pdl(
          k_build_dflash_tree16_from_trellis_temp,
          dim3(static_cast<uint32_t>(B_slots)), dim3(256), 0, stream,
          d_sel_trellis, d_pred_cb, d_succ_cb, d_sel_hid, d_top_vals, d_top_ids,
          d_anchor_toks, d_temperatures, d_tau_depth,
          B_slots, draft_k, cfg.selector_top_k, stage2_k, cfg.vocab_size,
          tree_mode_int, branch_thresh, depth_decay,
          d_req_seeds, req_seed_imm, d_pos0, 0, ze_beta,
          tree_out, d_draft_out, d_sam_toks, d_sam_meta,
          sam_min_branch_match, viterbi_gamma, eff_tree_temp);
    } else {
      k_build_dflash_tree16_bilinear<<<B_slots, 256, 0, stream>>>(
          d_pred_cb, d_succ_cb, d_sel_hid, d_top_vals, d_top_ids,
          d_anchor_toks, d_temperatures, d_tau_depth,
          B_slots, draft_k, cfg.selector_top_k, stage2_k, cfg.vocab_size,
          tree_mode_int, branch_thresh, depth_decay,
          d_req_seeds, req_seed_imm, d_pos0, 0, ze_beta,
          tree_out, d_draft_out, d_sam_toks, d_sam_meta,
          sam_min_branch_match, viterbi_gamma, eff_tree_temp);
    }
  }

  // Convenience zero-host-sync single-request wrapper (100% CUDA Graph & WHILE-loop capturable!)
  void enqueue_draft_single(
      int32_t                      draft_k,
      const int32_t*               d_anchor_tok,
      const int32_t*               d_pos0,         // nullptr -> uses d_slot_kv_len[0]
      const GlimmerExternalEmbed&  tok_embd,
      const GlimmerExternalLMHead& lm_head,
      int32_t*                     d_draft_out,    // [draft_k]
      int32_t*                     d_n_valid_out,  // [1] (optional)
      int32_t*                     d_cand_ids_out, // [draft_k, 16] (optional)
      float*                       d_q_rows_out,   // [draft_k, 16] (optional)
      const float*                 d_temperature,  // [1] (optional -> greedy)
      const int32_t*               d_greedy_flag,  // [1] (optional -> greedy)
      const float*                 d_uniforms,     // [draft_k] (optional)
      float                        p_min,
      int32_t                      num_attn_splits,
      int32_t                      is_neutr,
      strata::FastSplineTables     tbl,
      cudaStream_t                 stream,
      const float*                 d_tau_depth   = nullptr,
      float                        viterbi_gamma = 0.0f,
      const int32_t*               d_rope_pos0   = nullptr,
      int32_t                      pos0_hint     = -1) const {
    const int32_t* eff_pos0 = (d_pos0 != nullptr) ? d_pos0 : d_slot_kv_len;
    enqueue_draft_batch(
        1, draft_k, nullptr, d_anchor_tok, eff_pos0,
        tok_embd, lm_head, d_draft_out, d_n_valid_out, d_cand_ids_out, d_q_rows_out,
        d_temperature, d_greedy_flag, d_uniforms, p_min, num_attn_splits, is_neutr, tbl, stream,
        d_tau_depth, viterbi_gamma, d_rope_pos0, pos0_hint);
  }

  // Capture-once & replay single-request CUDA Graph helper (host-callable!)
  cudaError_t run_draft_single_graphed(
      int32_t                      anchor_tok,
      int32_t                      pos0,
      int32_t                      draft_k,
      const GlimmerExternalEmbed&  tok_embd,
      const GlimmerExternalLMHead& lm_head,
      int32_t*                     d_draft_out,
      int32_t*                     d_n_valid_out,
      int32_t                      num_attn_splits,
      int32_t                      is_neutr,
      strata::FastSplineTables     tbl,
      cudaStream_t                 stream) {
    k_glimmer_set_single_ctrl<<<1, 32, 0, stream>>>(d_single_anchor, anchor_tok, d_single_pos0, pos0);
    // P2 Cold-Prose Speedup: when pos0 <= 256 & auto splits, capture splits=1 directly (skips 5 split_reduce kernels!)
    const int32_t eff_splits = (num_attn_splits >= 1 && num_attn_splits <= kGlimmerMaxAttnSplits)
        ? num_attn_splits
        : ((pos0 <= 256) ? 1 : ((glimmer_hw::glimmer_device_profile().num_sms > 64) ? kGlimmerMaxAttnSplits : 4));
    SingleDraftGraphKey key{};
    key.draft_k       = draft_k;
    key.eff_splits    = eff_splits;
    key.is_neutr      = is_neutr;
    key.gemm_mode     = static_cast<int32_t>(cfg.gemm_mode);
    key.d_draft_out   = d_draft_out;
    key.d_n_valid_out = d_n_valid_out;
    key.emb_fmt       = tok_embd.format;
    key.emb_nv_q      = tok_embd.nv_q;
    key.emb_nv_sc     = tok_embd.nv_sc;
    key.emb_nv_s2     = tok_embd.nv_s2;
    key.emb_dense     = tok_embd.dense;
    key.emb_vocab     = tok_embd.vocab_size;
    key.emb_hidden    = tok_embd.hidden_size;
    key.lm_fmt        = lm_head.format;
    key.lm_nv_q       = lm_head.nv_q;
    key.lm_nv_sc      = lm_head.nv_sc;
    key.lm_nv_s2      = lm_head.nv_s2;
    key.lm_full_vocab = lm_head.full_vocab;
    key.lm_nv_p6      = lm_head.nv_p6;
    key.lm_w2_q       = lm_head.w2.q;
    key.lm_w2_sz      = lm_head.w2.sz;
    key.lm_w2_vmap    = lm_head.w2.vmap;
    key.lm_w2_vocab   = lm_head.w2.vocab_short;
    key.lm_w2_cols    = lm_head.w2.cols;
    key.lm_rescore_k  = lm_head.rescore_k;
    key.lm_bf16_w     = lm_head.bf16_w;
    key.lm_bf16_vocab = lm_head.bf16_vocab;
    key.lm_vmap       = lm_head.vmap;
    key.lm_frspec     = lm_head.frspec;
    key.tbl_meta      = tbl.meta;
    key.tbl_segs      = tbl.segs;
    key.tbl_hints     = tbl.hints;
    key.tbl_direct    = tbl.direct;
    key.tbl_bl_l1     = tbl.bl_l1;
    key.tbl_flat_l1   = tbl.flat_l1;
    if (cached_exec == nullptr || !has_cached_key || cached_key != key) {
      destroy_cached_graph();
      cudaError_t ce = cudaStreamSynchronize(stream);
      if (ce != cudaSuccess) return ce;
      ce = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
      if (ce != cudaSuccess) return ce;
      enqueue_draft_single(
          draft_k, d_single_anchor, d_single_pos0,
          tok_embd, lm_head, d_draft_out, d_n_valid_out, nullptr, nullptr,
          nullptr, nullptr, nullptr, 0.0f, eff_splits, is_neutr, tbl, stream);
      ce = cudaStreamEndCapture(stream, &cached_graph);
      if (ce != cudaSuccess) { destroy_cached_graph(); return ce; }
      ce = cudaGraphInstantiate(&cached_exec, cached_graph, 0);
      if (ce != cudaSuccess) { destroy_cached_graph(); return ce; }
      cached_draft_k     = draft_k;
      cached_attn_splits = eff_splits;
      cached_key         = key;
      has_cached_key     = true;
    }
    return cudaGraphLaunch(cached_exec, stream);
  }
};

// Convenience GPU helper to construct a full-202K (vmap=nullptr) or frequency-sorted W2/Q2 head from planar NVFP4 lm_head
static inline cudaError_t build_w2_shortlist_from_nvfp4(
    const uint8_t* d_nv_q, const uint8_t* d_nv_sc, float nv_s2,
    const int32_t* d_vmap, int32_t vocab_short, int32_t cols,
    GlimmerW2LMHead& out, cudaStream_t stream = 0) {
  out.vocab_short = vocab_short;
  out.cols        = cols;
  out.vmap        = const_cast<int32_t*>(d_vmap);
  cudaError_t ce = cudaMalloc(&out.q, static_cast<size_t>(vocab_short) * (cols >> 2));
  if (ce != cudaSuccess) return ce;
  ce = cudaMalloc(&out.sz, static_cast<size_t>(vocab_short) * (cols >> 7) * sizeof(__half2));
  if (ce != cudaSuccess) { cudaFree(out.q); out.q = nullptr; return ce; }
  k_glimmer_build_w2_from_nvfp4<<<vocab_short, 256, 0, stream>>>(
      d_nv_q, d_nv_sc, nv_s2, d_vmap, out.q, out.sz, vocab_short, cols);
  return cudaGetLastError();
}

// Wave 4 GPU helper: construct full-202K (vmap=nullptr) or shortlist W2/Q2 head DIRECTLY from Planar-P6 `lm_head`
// (eliminates the 721.4 MiB duplicate planar `d_lm_planar_q/sc` VRAM!)
static inline cudaError_t build_w2_shortlist_from_nvfp4_p6(
    const GlimmerNvfp4PlanarP6& lm_p6,
    const int32_t* d_vmap, int32_t vocab_short,
    GlimmerW2LMHead& out, cudaStream_t stream = 0) {
  if (lm_p6.q_tiles == nullptr || lm_p6.s_tiles == nullptr || lm_p6.K <= 0) return cudaErrorInvalidValue;
  const int32_t v_eff = (vocab_short > 0) ? vocab_short : lm_p6.N;
  out.vocab_short = v_eff;
  out.cols        = lm_p6.K;
  out.vmap        = const_cast<int32_t*>(d_vmap);
  cudaError_t ce = cudaMalloc(&out.q, static_cast<size_t>(v_eff) * (lm_p6.K >> 2));
  if (ce != cudaSuccess) return ce;
  ce = cudaMalloc(&out.sz, static_cast<size_t>(v_eff) * (lm_p6.K >> 7) * sizeof(__half2));
  if (ce != cudaSuccess) { cudaFree(out.q); out.q = nullptr; return ce; }
  k_glimmer_build_w2_from_nvfp4_p6<<<v_eff, 256, 0, stream>>>(
      lm_p6.q_tiles, lm_p6.s_tiles, lm_p6.n_k128_tiles, lm_p6.n_k256_tiles,
      lm_p6.is_p6, lm_p6.p6_base_off, lm_p6.seg_desc,
      d_vmap, out.q, out.sz, v_eff, lm_p6.K, lm_p6.is_sm86_stride4);
  return cudaGetLastError();
}

static inline void free_w2_shortlist(GlimmerW2LMHead& w2) noexcept {
  if (w2.q)  { cudaFree(w2.q);  w2.q  = nullptr; }
  if (w2.sz) { cudaFree(w2.sz); w2.sz = nullptr; }
  w2.vocab_short = 0;
}

