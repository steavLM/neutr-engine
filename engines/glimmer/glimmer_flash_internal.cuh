// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// glimmer_flash_internal.cuh — Layer Weights, Prefix Cache, Wave 5 Containers & Callbacks
//
// Part of the single-TU modular decomposition of `strata_glimmer_flash.cu`.
// Included strictly in order by `strata_glimmer_flash.cu` so the 42 Glimmer
// kernel headers (non-template __global__) and `neutr_splines.cuh`
// (__constant__ c_spline_meta) keep exact single-TU linkage and 0 B spills.
// =============================================================================
#pragma once

namespace glimmer_engine {

// =============================================================================
// Per-Layer Weights, Prefix Cache, Dream Collector & Engine State
// =============================================================================

struct GlimmerLayerWeights {
  __nv_bfloat16*          d_input_ln_w      = nullptr;  // [6656] centered eps=1e-5
  __nv_bfloat16*          d_post_attn_ln_w  = nullptr;  // [6656] centered eps=1e-8
  __nv_bfloat16*          d_pre_ffn_ln_w    = nullptr;  // [6656] centered eps=1e-5
  __nv_bfloat16*          d_post_ffn_ln_w   = nullptr;  // [6656] centered eps=1e-8
  glimmer_tc::Nvfp4Matrix W_qkvg{};                     // [8704, 6656]  W4A16
  glimmer_tc::Nvfp4Matrix W_o{};                        // [6656, 4096]  W4A16
  glimmer_tc::Nvfp4Matrix W_gateup{};                   // [39936, 6656] W4A4
  glimmer_tc::Nvfp4Matrix W_down{};                     // [6656, 19968] W4A4
  float                   gateup_input_scale = 0.0f;
  float                   down_input_scale   = 0.0f;
};

struct GpuPrefixSlot {
  int32_t seq_len         = 0;
  int32_t df2_toks        = 0;  // P0-2: compact DF2 tokens packed (<= sliding_window)
  size_t  swa_bytes       = 0;
  size_t  global_bytes    = 0;
  size_t  df2_kv_bytes    = 0;
  void*   d_swa           = nullptr;
  void*   d_global        = nullptr;
  void*   d_df2_k         = nullptr;
  void*   d_df2_v         = nullptr;
  void*   d_last_hidden   = nullptr;  // [kHidden] BF16 (13,312 B) for Full-Prompt-Hit Zero-Layer Resume
  int32_t last_argmax_tok = -1;
  bool    has_last_hidden = false;
  std::vector<int32_t> prefix_tokens;  // Audit #7 Bug C: replay into SAM & DynCtx on GPU prefix load!

  size_t total_bytes() const noexcept {
    return swa_bytes + global_bytes + df2_kv_bytes +
           ((has_last_hidden && d_last_hidden != nullptr)
                ? (static_cast<size_t>(kHidden) * sizeof(__nv_bfloat16))
                : 0ull);
  }

  void free_gpu() {
    if (d_swa)         { cudaFree(d_swa);         d_swa         = nullptr; }
    if (d_global)      { cudaFree(d_global);      d_global      = nullptr; }
    if (d_df2_k)       { cudaFree(d_df2_k);       d_df2_k       = nullptr; }
    if (d_df2_v)       { cudaFree(d_df2_v);       d_df2_v       = nullptr; }
    if (d_last_hidden) { cudaFree(d_last_hidden); d_last_hidden = nullptr; }
    prefix_tokens.clear();
    prefix_tokens.shrink_to_fit();
    seq_len = 0;
    df2_toks = 0;
    swa_bytes = global_bytes = df2_kv_bytes = 0;
    last_argmax_tok = -1;
    has_last_hidden = false;
  }
};

struct HostPrefixHeader {
  char     magic[8];        // "GLMRPFX1" / "GLMRPFX2" / "GLMRPFX3"
  int32_t  seq_len;
  int32_t  global_mode;
  int32_t  has_df2;
  int32_t  reserved0;       // df2_toks in GLMRPFX2 / GLMRPFX3
  uint64_t swa_bytes;
  uint64_t global_bytes;
  uint64_t df2_k_bytes;
  uint64_t df2_v_bytes;
};

static constexpr uint32_t kHostPrefixFlagHasLastHidden = 1u << 0;

// 64-byte GLMRPFX3 header: strictly backward-compatible superset of 56-byte GLMRPFX1/GLMRPFX2.
// When `flags & kHostPrefixFlagHasLastHidden` is set, a 13,312-byte [kHidden] BF16 post-RMSNorm
// hidden vector is appended immediately after `df2_v` for Full-Prompt-Hit Zero-Layer Resume.
struct HostPrefixV3Header {
  HostPrefixHeader base;
  uint32_t         flags;
  int32_t          last_argmax_tok;
};

static_assert(sizeof(HostPrefixHeader) == 56, "HostPrefixHeader (GLMRPFX1/2) must remain 56 B");
static_assert(sizeof(HostPrefixV3Header) == 64, "HostPrefixV3Header (GLMRPFX3) must be 64 B");

struct DreamCollectorState {
  bool    initialized   = false;
  bool    finalized     = false;
  int32_t k_canary      = 0;
  int32_t k_subspace    = 0;
  int32_t max_chunk     = 0;
  float   max_grad_norm = 1.0f;
  int32_t canary_tokens = 0;
  int32_t episodes      = 0;
  std::vector<float>   ref_canary_logits;
  std::vector<int32_t> ref_canary_toks;
};


// =============================================================================
// Wave 5 `:8086`-ONLY Runtime Containers (QSA-4M 3-Level VMM + NoPe-Gist Slot)
// NEVER allocated or touched on `:8085` Lossless!
// =============================================================================
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED

struct GlimmerQsa4MRuntime {
  static constexpr int32_t kSel32Cap = 512;  // 512 x 32-tok L1 -> <= 1024 x 16-tok blocks!

  bool    ready            = false;
  bool    vmm_active       = false;
  bool    l1_per_head_vmm  = false;
  bool    l2_per_head_vmm  = false;
  int32_t max_slots        = 0;
  int32_t max_ctx          = 0;
  int32_t max_l1_blks      = 0;
  int32_t max_l2_blks      = 0;
  int32_t max_l3_blks      = 0;

  // Strides in element units (GlimmerQsa4MKey<128> = 256B, GlimmerQsa4MBox<128> = 512B)
  size_t  l1_head_stride   = 0;
  size_t  l1_layer_stride  = 0;
  size_t  l1_slot_stride   = 0;
  size_t  l1_slot_bytes    = 0;

  size_t  l2_head_stride   = 0;
  size_t  l2_layer_stride  = 0;
  size_t  l2_slot_stride   = 0;
  size_t  l2_slot_bytes    = 0;

  size_t  l3_head_stride   = 0;
  size_t  l3_layer_stride  = 0;
  size_t  l3_slot_stride   = 0;
  size_t  l3_slot_bytes    = 0;

  glimmer_qsa4m::GlimmerQsa4MKey<128>* d_l1_flat = nullptr;
  glimmer_qsa4m::GlimmerQsa4MBox<128>* d_l2_flat = nullptr;
  glimmer_qsa4m::GlimmerQsa4MBox<128>* d_l3_flat = nullptr;

  strata::StrataVmmChunkPool vmm_pool;
  strata::StrataVmmSlotSet   l1_vmm;
  strata::StrataVmmSlotSet   l2_vmm;
  strata::StrataVmmSlotSet   l3_vmm;

  uint32_t*                       d_sel_blks_32           = nullptr;  // [2 * kSel32Cap]
  int32_t*                        d_sel_count_32          = nullptr;  // [2]
  glimmer_qsa4m::Qsa4MSelectMeta* d_meta                  = nullptr;  // [2]
  uint64_t*                       d_orbital_injected_total = nullptr; // [1]
  // Opt-in :8086 IR-Band mean-centered head key buffer ([kNumGlobLayers, max_slots, 2]; 0 B when OFF!)
  glimmer_qsa4m::GlimmerQsa4MKey<128>* d_head_mean_k      = nullptr;
  // Opt-in :8086 Zero-Embedder IR key semantic boundary cut hook (0 B when OFF!)
  glimmer_qsa4m::GlimmerQsa4MIrBoundaryHook<128> ir_cut_hook{};

  static size_t round_up(size_t val, size_t gran) {
    return (gran == 0) ? val : ((val + gran - 1) / gran) * gran;
  }

  glimmer_qsa4m::GlimmerQsa4MKey<128>* l1_base_ptr() const noexcept {
    return vmm_active ? reinterpret_cast<glimmer_qsa4m::GlimmerQsa4MKey<128>*>(l1_vmm.va_base) : d_l1_flat;
  }
  glimmer_qsa4m::GlimmerQsa4MBox<128>* l2_base_ptr() const noexcept {
    return vmm_active ? reinterpret_cast<glimmer_qsa4m::GlimmerQsa4MBox<128>*>(l2_vmm.va_base) : d_l2_flat;
  }
  glimmer_qsa4m::GlimmerQsa4MBox<128>* l3_base_ptr() const noexcept {
    return vmm_active ? reinterpret_cast<glimmer_qsa4m::GlimmerQsa4MBox<128>*>(l3_vmm.va_base) : d_l3_flat;
  }

  bool init(int32_t slots, int32_t ctx, bool use_vmm, int32_t device_id = 0) {
    destroy();
    if (slots <= 0 || slots > kMaxSlots || ctx <= 0) return false;
    max_slots   = slots;
    max_ctx     = ctx;
    max_l1_blks = std::max<int32_t>(1, (ctx + glimmer_qsa4m::kQsa4ML1Tokens - 1) >> glimmer_qsa4m::kQsa4ML1Shift);
    max_l2_blks = std::max<int32_t>(1, (max_l1_blks + glimmer_qsa4m::kQsa4ML2GroupL1 - 1) >> glimmer_qsa4m::kQsa4ML2GroupShift);
    max_l3_blks = std::max<int32_t>(1, (max_l2_blks + glimmer_qsa4m::kQsa4ML3GroupL2 - 1) >> glimmer_qsa4m::kQsa4ML3GroupShift);

    constexpr int32_t kHeadsTot = kNumGlobLayers * 2;  // 26
    constexpr size_t  kKeyB     = sizeof(glimmer_qsa4m::GlimmerQsa4MKey<128>);  // 256B
    constexpr size_t  kBoxB     = sizeof(glimmer_qsa4m::GlimmerQsa4MBox<128>);  // 512B

    bool vmm_ok = false;
    if (use_vmm) {
      vmm_ok = vmm_pool.init(device_id, 6ULL << 30, 32ULL << 20);
    }

    if (vmm_ok) {
      const size_t gran = vmm_pool.gran;
      const size_t raw_l1_head = static_cast<size_t>(max_l1_blks) * kKeyB;
      const size_t raw_l2_head = static_cast<size_t>(max_l2_blks) * kBoxB;
      const size_t raw_l3_head = static_cast<size_t>(max_l3_blks) * kBoxB;

      l1_per_head_vmm = (static_cast<size_t>(kHeadsTot) * raw_l1_head > 4u * gran);
      if (l1_per_head_vmm) {
        const size_t hb = round_up(raw_l1_head, gran);
        l1_head_stride  = hb / kKeyB;
        l1_layer_stride = 2u * l1_head_stride;
        l1_slot_stride  = static_cast<size_t>(kNumGlobLayers) * l1_layer_stride;
        l1_slot_bytes   = static_cast<size_t>(kHeadsTot) * hb;
        if (!l1_vmm.init(&vmm_pool, max_slots, kHeadsTot, hb)) { destroy(); return false; }
      } else {
        l1_head_stride  = static_cast<size_t>(max_l1_blks);
        l1_layer_stride = 2u * l1_head_stride;
        l1_slot_bytes   = round_up(static_cast<size_t>(kHeadsTot) * raw_l1_head, gran);
        l1_slot_stride  = l1_slot_bytes / kKeyB;
        if (!l1_vmm.init(&vmm_pool, max_slots, 1, l1_slot_bytes)) { destroy(); return false; }
      }

      l2_per_head_vmm = (static_cast<size_t>(kHeadsTot) * raw_l2_head > 4u * gran);
      if (l2_per_head_vmm) {
        const size_t hb = round_up(raw_l2_head, gran);
        l2_head_stride  = hb / kBoxB;
        l2_layer_stride = 2u * l2_head_stride;
        l2_slot_stride  = static_cast<size_t>(kNumGlobLayers) * l2_layer_stride;
        l2_slot_bytes   = static_cast<size_t>(kHeadsTot) * hb;
        if (!l2_vmm.init(&vmm_pool, max_slots, kHeadsTot, hb)) { destroy(); return false; }
      } else {
        l2_head_stride  = static_cast<size_t>(max_l2_blks);
        l2_layer_stride = 2u * l2_head_stride;
        l2_slot_bytes   = round_up(static_cast<size_t>(kHeadsTot) * raw_l2_head, gran);
        l2_slot_stride  = l2_slot_bytes / kBoxB;
        if (!l2_vmm.init(&vmm_pool, max_slots, 1, l2_slot_bytes)) { destroy(); return false; }
      }

      l3_head_stride  = static_cast<size_t>(max_l3_blks);
      l3_layer_stride = 2u * l3_head_stride;
      l3_slot_bytes   = round_up(static_cast<size_t>(kHeadsTot) * raw_l3_head, gran);
      l3_slot_stride  = l3_slot_bytes / kBoxB;
      if (!l3_vmm.init(&vmm_pool, max_slots, 1, l3_slot_bytes)) { destroy(); return false; }

      vmm_active = true;
    } else {
      l1_head_stride  = static_cast<size_t>(max_l1_blks);
      l1_layer_stride = 2u * l1_head_stride;
      l1_slot_stride  = static_cast<size_t>(kNumGlobLayers) * l1_layer_stride;
      l1_slot_bytes   = l1_slot_stride * kKeyB;

      l2_head_stride  = static_cast<size_t>(max_l2_blks);
      l2_layer_stride = 2u * l2_head_stride;
      l2_slot_stride  = static_cast<size_t>(kNumGlobLayers) * l2_layer_stride;
      l2_slot_bytes   = l2_slot_stride * kBoxB;

      l3_head_stride  = static_cast<size_t>(max_l3_blks);
      l3_layer_stride = 2u * l3_head_stride;
      l3_slot_stride  = static_cast<size_t>(kNumGlobLayers) * l3_layer_stride;
      l3_slot_bytes   = l3_slot_stride * kBoxB;

      if (cudaMalloc(&d_l1_flat, static_cast<size_t>(max_slots) * l1_slot_bytes) != cudaSuccess ||
          cudaMalloc(&d_l2_flat, static_cast<size_t>(max_slots) * l2_slot_bytes) != cudaSuccess ||
          cudaMalloc(&d_l3_flat, static_cast<size_t>(max_slots) * l3_slot_bytes) != cudaSuccess) {
        destroy();
        return false;
      }
      (void)cudaMemset(d_l1_flat, 0, static_cast<size_t>(max_slots) * l1_slot_bytes);
      (void)cudaMemset(d_l2_flat, 0, static_cast<size_t>(max_slots) * l2_slot_bytes);
      (void)cudaMemset(d_l3_flat, 0, static_cast<size_t>(max_slots) * l3_slot_bytes);
    }

    if (cudaMalloc(&d_sel_blks_32, 2u * static_cast<size_t>(kSel32Cap) * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&d_sel_count_32, 2u * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_meta, 2u * sizeof(glimmer_qsa4m::Qsa4MSelectMeta)) != cudaSuccess ||
        cudaMalloc(&d_orbital_injected_total, sizeof(uint64_t)) != cudaSuccess) {
      destroy();
      return false;
    }
    (void)cudaMemset(d_orbital_injected_total, 0, sizeof(uint64_t));
    (void)cudaStreamSynchronize(nullptr);
    ready = true;
    return true;
  }

  void destroy() {
    if (vmm_active) {
      (void)cudaDeviceSynchronize();
    }
    l3_vmm.destroy();
    l2_vmm.destroy();
    l1_vmm.destroy();
    vmm_pool.destroy();
    if (d_l1_flat)                { (void)cudaFree(d_l1_flat);                d_l1_flat                = nullptr; }
    if (d_l2_flat)                { (void)cudaFree(d_l2_flat);                d_l2_flat                = nullptr; }
    if (d_l3_flat)                { (void)cudaFree(d_l3_flat);                d_l3_flat                = nullptr; }
    if (d_sel_blks_32)            { (void)cudaFree(d_sel_blks_32);            d_sel_blks_32            = nullptr; }
    if (d_sel_count_32)           { (void)cudaFree(d_sel_count_32);           d_sel_count_32           = nullptr; }
    if (d_meta)                   { (void)cudaFree(d_meta);                   d_meta                   = nullptr; }
    if (d_orbital_injected_total) { (void)cudaFree(d_orbital_injected_total); d_orbital_injected_total = nullptr; }
    if (d_head_mean_k)            { (void)cudaFree(d_head_mean_k);            d_head_mean_k            = nullptr; }
    ir_cut_hook.destroy();
    ready = false;
    vmm_active = false;
    l1_per_head_vmm = l2_per_head_vmm = false;
  }

  // Opt-in :8086 coherence setup (0 B VRAM when STRATA_QSA_IR_BAND=0 & STRATA_QSA_IR_CUT=0!)
  void configure_coherence_8086(const glimmer_qsa4m::Qsa4MConfig& cfg, cudaStream_t s = nullptr) {
    if (!ready || !cfg.is_superluminal_armed()) return;
    if (cfg.enable_ir_centered != 0 && d_head_mean_k == nullptr && max_slots > 0) {
      const size_t n_mu = static_cast<size_t>(kNumGlobLayers) * static_cast<size_t>(max_slots) * 2u;
      if (cudaMalloc(&d_head_mean_k, n_mu * sizeof(glimmer_qsa4m::GlimmerQsa4MKey<128>)) == cudaSuccess) {
        (void)cudaMemsetAsync(d_head_mean_k, 0, n_mu * sizeof(glimmer_qsa4m::GlimmerQsa4MKey<128>), s);
      } else {
        (void)cudaGetLastError();
        d_head_mean_k = nullptr;
      }
    }
    if (cfg.enable_ir_cut != 0 && !ir_cut_hook.armed) {
      (void)ir_cut_hook.init_from_config(cfg);
    }
  }

  // Export semantic L1 block cut positions for ORB1 / QSA chunking when STRATA_QSA_IR_CUT=1 (:8086 ONLY)
  glimmer_qsa4m::IrBoundaryCutResult export_ir_boundary_cuts(
      int32_t                           slot_id,
      int32_t                           g_idx,
      int32_t                           h_kv,
      int32_t                           seq_len,
      const glimmer_qsa4m::Qsa4MConfig& cfg,
      cudaStream_t                      s = nullptr) {
    glimmer_qsa4m::IrBoundaryCutResult empty{};
    if (!ready || !cfg.is_superluminal_armed() || cfg.enable_ir_cut == 0 ||
        slot_id < 0 || slot_id >= max_slots || g_idx < 0 || g_idx >= kNumGlobLayers ||
        h_kv < 0 || h_kv >= 2 || seq_len <= 0) {
      return empty;
    }
    if (!ir_cut_hook.armed && !ir_cut_hook.init_from_config(cfg)) return empty;
    const int32_t n_l1 = std::min<int32_t>(
        (seq_len + glimmer_qsa4m::kQsa4ML1Tokens - 1) >> glimmer_qsa4m::kQsa4ML1Shift,
        max_l1_blks);
    const auto* l1_h = l1_base_ptr() +
                       static_cast<size_t>(g_idx) * l1_layer_stride +
                       static_cast<size_t>(slot_id) * l1_slot_stride +
                       static_cast<size_t>(h_kv) * l1_head_stride;
    return ir_cut_hook.compute_cuts_from_l1_gpu(l1_h, n_l1, s);
  }

  bool ensure_slot_capacity(int32_t slot, int32_t total_tokens, cudaStream_t stream = nullptr) {
    if (!ready || slot < 0 || slot >= max_slots) return false;
    if (!vmm_active || total_tokens <= 0) return true;
    const size_t n_l1 = static_cast<size_t>((total_tokens + glimmer_qsa4m::kQsa4ML1Tokens - 1) >> glimmer_qsa4m::kQsa4ML1Shift);
    const size_t n_l2 = static_cast<size_t>((n_l1 + glimmer_qsa4m::kQsa4ML2GroupL1 - 1) >> glimmer_qsa4m::kQsa4ML2GroupShift);
    const size_t need_l1 = l1_per_head_vmm ? (n_l1 * sizeof(glimmer_qsa4m::GlimmerQsa4MKey<128>)) : l1_slot_bytes;
    const size_t need_l2 = l2_per_head_vmm ? (n_l2 * sizeof(glimmer_qsa4m::GlimmerQsa4MBox<128>)) : l2_slot_bytes;
    return l1_vmm.ensure_slot_bytes(slot, need_l1, stream) &&
           l2_vmm.ensure_slot_bytes(slot, need_l2, stream) &&
           l3_vmm.ensure_slot_bytes(slot, l3_slot_bytes, stream);
  }

  void release_slot(int32_t slot, size_t keep_pages = 0) {
    if (!ready || !vmm_active || slot < 0 || slot >= max_slots) return;
    (void)cudaDeviceSynchronize();
    l1_vmm.release_slot(slot, keep_pages);
    l2_vmm.release_slot(slot, keep_pages);
    l3_vmm.release_slot(slot, keep_pages);
  }

  size_t physical_bytes() const noexcept {
    if (!ready) return 0ull;
    if (vmm_active) {
      constexpr size_t kHeadsTot = static_cast<size_t>(kNumGlobLayers * 2);
      size_t p1 = 0, p2 = 0, p3 = 0;
      for (auto mp : l1_vmm.mapped_pages) p1 += mp;
      for (auto mp : l2_vmm.mapped_pages) p2 += mp;
      for (auto mp : l3_vmm.mapped_pages) p3 += mp;
      return (p1 * (l1_per_head_vmm ? kHeadsTot : 1u) +
              p2 * (l2_per_head_vmm ? kHeadsTot : 1u) +
              p3) * vmm_pool.gran;
    }
    return static_cast<size_t>(max_slots) * (l1_slot_bytes + l2_slot_bytes + l3_slot_bytes);
  }

  void update_layers(
      const glimmer_attn::GlimmerHybridKVCache& kv,
      int32_t        g_idx_beg,
      int32_t        n_layers,
      int32_t        slot_id,
      const int32_t* d_pos0,
      int32_t        pos0_host,
      int32_t        append_len,
      int32_t        total_seq_len_opt,
      cudaStream_t   s) const {
    if (!ready || n_layers <= 0 || append_len <= 0) return;
    const int32_t l1_cnt = ((append_len + glimmer_qsa4m::kQsa4ML1Tokens - 1) >> glimmer_qsa4m::kQsa4ML1Shift) + 1;
    const int32_t l2_cnt = ((append_len + glimmer_qsa4m::kQsa4ML2Tokens - 1) >> glimmer_qsa4m::kQsa4ML2Shift) + 1;
    const int32_t l3_cnt = ((append_len + glimmer_qsa4m::kQsa4ML3Tokens - 1) >> glimmer_qsa4m::kQsa4ML3Shift) + 1;
    const bool is_nvfp4 = (kv.cfg.global_mode == glimmer_attn::GlobalKVMode::NVFP4_UNIT);

    if (is_nvfp4) {
      k_glimmer_qsa4m_build_l1_from_kv<true><<<dim3(static_cast<unsigned>(l1_cnt), 2u, static_cast<unsigned>(n_layers)), 64u, 0, s>>>(
          kv.global_base_bytes(), kv.global_slot_stride_bytes(), kv.global_layer_bytes,
          l1_base_ptr(), l1_slot_stride, l1_layer_stride, l1_head_stride,
          d_pos0, slot_id, pos0_host, append_len, g_idx_beg, max_l1_blks, total_seq_len_opt);
    } else {
      k_glimmer_qsa4m_build_l1_from_kv<false><<<dim3(static_cast<unsigned>(l1_cnt), 2u, static_cast<unsigned>(n_layers)), 64u, 0, s>>>(
          kv.global_base_bytes(), kv.global_slot_stride_bytes(), kv.global_layer_bytes,
          l1_base_ptr(), l1_slot_stride, l1_layer_stride, l1_head_stride,
          d_pos0, slot_id, pos0_host, append_len, g_idx_beg, max_l1_blks, total_seq_len_opt);
    }

    for (int32_t i = 0; i < n_layers; ++i) {
      const int32_t g_idx = g_idx_beg + i;
      auto* l1_g = l1_base_ptr() + static_cast<size_t>(g_idx) * l1_layer_stride;
      auto* l2_g = l2_base_ptr() + static_cast<size_t>(g_idx) * l2_layer_stride;
      auto* l3_g = l3_base_ptr() + static_cast<size_t>(g_idx) * l3_layer_stride;
      glimmer_qsa4m::k_glimmer_qsa4m_build_l2_summary<128><<<dim3(static_cast<unsigned>(l2_cnt), 2u, 1u), 128u, 0, s>>>(
          l1_g, l1_slot_stride, l1_head_stride,
          l2_g, nullptr, nullptr, l2_slot_stride, l2_head_stride,
          nullptr, d_pos0, slot_id, pos0_host, append_len, max_l1_blks, max_l2_blks, total_seq_len_opt);
      glimmer_qsa4m::k_glimmer_qsa4m_build_l3_summary<128><<<dim3(static_cast<unsigned>(l3_cnt), 2u, 1u), 128u, 0, s>>>(
          l2_g, nullptr, nullptr, l2_slot_stride, l2_head_stride,
          l3_g, nullptr, nullptr, l3_slot_stride, l3_head_stride,
          nullptr, d_pos0, slot_id, pos0_host, append_len, max_l2_blks, max_l3_blks, total_seq_len_opt);
    }
    if (d_head_mean_k != nullptr) {
      glimmer_qsa4m::k_glimmer_qsa4m_update_head_mean_k<128>
          <<<dim3(2u, static_cast<unsigned>(n_layers)), 128u, 0, s>>>(
              l1_base_ptr(), l1_slot_stride, l1_layer_stride, l1_head_stride,
              d_head_mean_k, static_cast<size_t>(max_slots) * 2u, 2,
              g_idx_beg, slot_id, d_pos0, pos0_host, append_len, total_seq_len_opt, max_l1_blks);
    }
  }

  void rebuild_slot(
      const glimmer_attn::GlimmerHybridKVCache& kv,
      int32_t      slot_id,
      int32_t      seq_len,
      cudaStream_t s) {
    if (!ready || seq_len <= 0) return;
    if (!ensure_slot_capacity(slot_id, seq_len, s)) return;
    update_layers(kv, 0, kNumGlobLayers, slot_id, nullptr, 0, seq_len, seq_len, s);
  }

  void select_and_expand_layer(
      const __nv_bfloat16*                            d_q,
      int32_t                                         g_idx,
      int32_t                                         slot_id,
      const int32_t*                                  d_pos0,
      int32_t                                         pos0_host,
      int32_t                                         M,
      const glimmer_qsa4m::Qsa4MConfig&               cfg,
      const glimmer_qsa4m::GlimmerOrbitalForcedBlocks* d_orbital_ring,
      int32_t                                         orbital_ring_slots,
      glimmer_qsa::GlimmerQsaWorkspace&               qsa_ws,
      cudaStream_t                                    s) const {
    if (!ready) return;
    const auto* l1_g = l1_base_ptr() + static_cast<size_t>(g_idx) * l1_layer_stride;
    const auto* l2_g = l2_base_ptr() + static_cast<size_t>(g_idx) * l2_layer_stride;
    const auto* l3_g = l3_base_ptr() + static_cast<size_t>(g_idx) * l3_layer_stride;
    const glimmer_qsa4m::GlimmerQsa4MKey<128>* hm_g =
        (d_head_mean_k != nullptr && cfg.enable_ir_centered != 0)
            ? (d_head_mean_k + static_cast<size_t>(g_idx) * static_cast<size_t>(max_slots) * 2u)
            : nullptr;

    glimmer_qsa4m::k_glimmer_qsa4m_select_3level_with_orbital<__nv_bfloat16, 128>
        <<<dim3(2u, 1u), 256u, 0, s>>>(
            d_q,
            l3_g, nullptr, l3_slot_stride, l3_head_stride,
            l2_g, nullptr, l2_slot_stride, l2_head_stride,
            l1_g, l1_slot_stride, l1_head_stride,
            d_orbital_ring, orbital_ring_slots,
            nullptr, nullptr, d_pos0,
            slot_id, pos0_host, M,
            cfg, kSel32Cap,
            d_sel_blks_32, d_sel_count_32, d_meta, hm_g);

    k_glimmer_qsa4m_expand_l1_to_blk16<<<2u, 256u, 0, s>>>(
        d_sel_blks_32, d_sel_count_32, d_meta, kSel32Cap,
        d_pos0, pos0_host, M,
        qsa_ws.d_sel_blks, qsa_ws.d_n_sel,
        d_orbital_injected_total,
        (g_idx == 0) ? 1 : 0);
  }

  void update_from_kivi2_bf16(
      const __nv_bfloat16* d_tail_k,
      const __nv_bfloat16* d_chunk_k,
      int32_t              tail_len,
      int32_t              chunk_cap,
      int32_t              blk_base,
      int32_t              slot_id,
      int32_t              append_len,
      cudaStream_t         s) const {
    if (!ready || append_len <= 0) return;
    const int32_t old_pos = blk_base * glimmer_kivi2::kBlkTok + tail_len;
    const int32_t l1_cnt  = ((append_len + glimmer_qsa4m::kQsa4ML1Tokens - 1) >> glimmer_qsa4m::kQsa4ML1Shift) + 1;
    const int32_t l2_cnt  = ((append_len + glimmer_qsa4m::kQsa4ML2Tokens - 1) >> glimmer_qsa4m::kQsa4ML2Shift) + 1;
    const int32_t l3_cnt  = ((append_len + glimmer_qsa4m::kQsa4ML3Tokens - 1) >> glimmer_qsa4m::kQsa4ML3Shift) + 1;

    glimmer_kivi2_rt::k_kivi2_rt_build_qsa4m_l1_from_bf16<glimmer_qsa4m::GlimmerQsa4MKey<128>>
        <<<dim3(static_cast<unsigned>(l1_cnt), 2u, static_cast<unsigned>(kNumGlobLayers)), 64u, 0, s>>>(
            d_tail_k, d_chunk_k, tail_len, chunk_cap, blk_base, append_len,
            l1_base_ptr(), l1_slot_stride, l1_layer_stride, l1_head_stride,
            slot_id, max_l1_blks);

    for (int32_t g_idx = 0; g_idx < kNumGlobLayers; ++g_idx) {
      auto* l1_g = l1_base_ptr() + static_cast<size_t>(g_idx) * l1_layer_stride;
      auto* l2_g = l2_base_ptr() + static_cast<size_t>(g_idx) * l2_layer_stride;
      auto* l3_g = l3_base_ptr() + static_cast<size_t>(g_idx) * l3_layer_stride;
      glimmer_qsa4m::k_glimmer_qsa4m_build_l2_summary<128><<<dim3(static_cast<unsigned>(l2_cnt), 2u, 1u), 128u, 0, s>>>(
          l1_g, l1_slot_stride, l1_head_stride,
          l2_g, nullptr, nullptr, l2_slot_stride, l2_head_stride,
          nullptr, nullptr, slot_id, old_pos, append_len, max_l1_blks, max_l2_blks, 0);
      glimmer_qsa4m::k_glimmer_qsa4m_build_l3_summary<128><<<dim3(static_cast<unsigned>(l3_cnt), 2u, 1u), 128u, 0, s>>>(
          l2_g, nullptr, nullptr, l2_slot_stride, l2_head_stride,
          l3_g, nullptr, nullptr, l3_slot_stride, l3_head_stride,
          nullptr, nullptr, slot_id, old_pos, append_len, max_l2_blks, max_l3_blks, 0);
    }
    if (d_head_mean_k != nullptr) {
      glimmer_qsa4m::k_glimmer_qsa4m_update_head_mean_k<128>
          <<<dim3(2u, static_cast<unsigned>(kNumGlobLayers)), 128u, 0, s>>>(
              l1_base_ptr(), l1_slot_stride, l1_layer_stride, l1_head_stride,
              d_head_mean_k, static_cast<size_t>(max_slots) * 2u, 2,
              0, slot_id, nullptr, old_pos, append_len, 0, max_l1_blks);
    }
  }

  void update_layer_from_kivi2_bf16(
      int32_t              g_idx,
      const __nv_bfloat16* d_k_norm,
      int32_t              pos0,
      int32_t              append_len,
      int32_t              slot_id,
      cudaStream_t         s,
      int32_t              total_seq_len_opt = 0) const {
    if (!ready || !d_k_norm || g_idx < 0 || g_idx >= kNumGlobLayers ||
        append_len <= 0 || pos0 < 0 || (pos0 & 31) != 0) return;
    const int32_t l1_cnt = ((append_len + glimmer_qsa4m::kQsa4ML1Tokens - 1) >> glimmer_qsa4m::kQsa4ML1Shift) + 1;
    const int32_t l2_cnt = ((append_len + glimmer_qsa4m::kQsa4ML2Tokens - 1) >> glimmer_qsa4m::kQsa4ML2Shift) + 1;
    const int32_t l3_cnt = ((append_len + glimmer_qsa4m::kQsa4ML3Tokens - 1) >> glimmer_qsa4m::kQsa4ML3Shift) + 1;
    glimmer_kivi2_rt::k_kivi2_rt_build_qsa4m_l1_single_layer_bf16<glimmer_qsa4m::GlimmerQsa4MKey<128>>
        <<<dim3(static_cast<unsigned>(l1_cnt), 2u, 1u), 64u, 0, s>>>(
            d_k_norm, g_idx, pos0, append_len,
            l1_base_ptr(), l1_slot_stride, l1_layer_stride, l1_head_stride,
            slot_id, max_l1_blks);
    auto* l1_g = l1_base_ptr() + static_cast<size_t>(g_idx) * l1_layer_stride;
    auto* l2_g = l2_base_ptr() + static_cast<size_t>(g_idx) * l2_layer_stride;
    auto* l3_g = l3_base_ptr() + static_cast<size_t>(g_idx) * l3_layer_stride;
    glimmer_qsa4m::k_glimmer_qsa4m_build_l2_summary<128><<<dim3(static_cast<unsigned>(l2_cnt), 2u, 1u), 128u, 0, s>>>(
        l1_g, l1_slot_stride, l1_head_stride,
        l2_g, nullptr, nullptr, l2_slot_stride, l2_head_stride,
        nullptr, nullptr, slot_id, pos0, append_len, max_l1_blks, max_l2_blks, total_seq_len_opt);
    glimmer_qsa4m::k_glimmer_qsa4m_build_l3_summary<128><<<dim3(static_cast<unsigned>(l3_cnt), 2u, 1u), 128u, 0, s>>>(
        l2_g, nullptr, nullptr, l2_slot_stride, l2_head_stride,
        l3_g, nullptr, nullptr, l3_slot_stride, l3_head_stride,
        nullptr, nullptr, slot_id, pos0, append_len, max_l2_blks, max_l3_blks, total_seq_len_opt);
    if (d_head_mean_k != nullptr) {
      glimmer_qsa4m::k_glimmer_qsa4m_update_head_mean_k<128>
          <<<dim3(2u, 1u), 128u, 0, s>>>(
              l1_base_ptr(), l1_slot_stride, l1_layer_stride, l1_head_stride,
              d_head_mean_k, static_cast<size_t>(max_slots) * 2u, 2,
              g_idx, slot_id, nullptr, pos0, append_len, total_seq_len_opt, max_l1_blks);
    }
  }

  void select_l1_to_blk64_layer(
      const __nv_bfloat16*                            d_q_sel,
      int32_t                                         g_idx,
      int32_t                                         slot_id,
      int32_t                                         n_sealed_blk,
      int32_t                                         sel_m,
      const glimmer_qsa4m::Qsa4MConfig&               cfg,
      const glimmer_qsa4m::GlimmerOrbitalForcedBlocks* d_orbital_ring,
      int32_t                                         orbital_ring_slots,
      uint32_t*                                       d_sel_64,
      int32_t*                                        d_cnt_64,
      int32_t                                         cap64,
      cudaStream_t                                    s) const {
    if (!ready || n_sealed_blk <= 0 || sel_m <= 0) return;
    // Selector seq_len := eff_pos0 + sel_m == n_sealed_blk * 64 exactly (sealed history only; the
    // BF16 tail + staged chunk are always attended densely by the KIVI-2 kernels).
    sel_m = std::min<int32_t>(sel_m, n_sealed_blk * glimmer_kivi2::kBlkTok);
    const auto* l1_g = l1_base_ptr() + static_cast<size_t>(g_idx) * l1_layer_stride;
    const auto* l2_g = l2_base_ptr() + static_cast<size_t>(g_idx) * l2_layer_stride;
    const auto* l3_g = l3_base_ptr() + static_cast<size_t>(g_idx) * l3_layer_stride;
    const glimmer_qsa4m::GlimmerQsa4MKey<128>* hm_g =
        (d_head_mean_k != nullptr && cfg.enable_ir_centered != 0)
            ? (d_head_mean_k + static_cast<size_t>(g_idx) * static_cast<size_t>(max_slots) * 2u)
            : nullptr;
    const int32_t eff_pos0 = std::max<int32_t>(0, n_sealed_blk * glimmer_kivi2::kBlkTok - sel_m);
    glimmer_qsa4m::k_glimmer_qsa4m_select_3level_with_orbital<__nv_bfloat16, 128>
        <<<dim3(2u, 1u), 256u, 0, s>>>(
            d_q_sel,
            l3_g, nullptr, l3_slot_stride, l3_head_stride,
            l2_g, nullptr, l2_slot_stride, l2_head_stride,
            l1_g, l1_slot_stride, l1_head_stride,
            d_orbital_ring, orbital_ring_slots,
            nullptr, nullptr, nullptr,
            slot_id, eff_pos0, sel_m,
            cfg, kSel32Cap,
            d_sel_blks_32, d_sel_count_32, d_meta, hm_g);
    // Count verified C2C Orbital accepts once per forward (g_idx == 0), matching
    // k_glimmer_qsa4m_expand_l1_to_blk16 so orbital_blocks_injected_total is live in ORBITAL_KIVI2.
    const bool count_orb = (g_idx == 0) && (d_meta != nullptr) && (d_orbital_injected_total != nullptr);
    glimmer_kivi2_rt::k_kivi2_rt_expand_l1_to_blk64<<<2u, 32u, 0, s>>>(
        d_sel_blks_32, d_sel_count_32, kSel32Cap, n_sealed_blk,
        d_sel_64, d_cnt_64, cap64,
        count_orb ? &d_meta[0].n_orbital_accepted : nullptr,
        count_orb ? reinterpret_cast<unsigned long long*>(d_orbital_injected_total) : nullptr);
  }

  ~GlimmerQsa4MRuntime() { destroy(); }
  GlimmerQsa4MRuntime() = default;
  GlimmerQsa4MRuntime(const GlimmerQsa4MRuntime&) = delete;
  GlimmerQsa4MRuntime& operator=(const GlimmerQsa4MRuntime&) = delete;
};

struct GlimmerNoPeGistSlotRuntime {
  glimmer_nope_gist::NoPeGistFrameDevice frame;
  int32_t  anchor_len      = 0;
  int32_t  window_len      = 0;
  int32_t  ingested_pos    = 0;
  uint64_t window_base_pos = 0;
  bool     anchor_sealed   = false;
  uint64_t compactions     = 0;

  void reset_slot(cudaStream_t s = nullptr) {
    if (frame.ready) (void)frame.reset(s);
    anchor_len      = 0;
    window_len      = 0;
    ingested_pos    = 0;
    window_base_pos = 0;
    anchor_sealed   = false;
    compactions     = 0;
  }

  void destroy() {
    frame.destroy();
    anchor_len      = 0;
    window_len      = 0;
    ingested_pos    = 0;
    window_base_pos = 0;
    anchor_sealed   = false;
    compactions     = 0;
  }

  int32_t active_frame_len() const noexcept {
    if (!frame.ready) return 0;
    if (window_len > 0) return frame.cfg.window_offset() + window_len;
    if (frame.gist_active > 0) return frame.cfg.gist_offset() + frame.gist_active;
    return anchor_len;
  }
};
#endif  // STRATA_ENABLE_SUPERLUMINAL_ENABLED

}  // namespace glimmer_engine

// Forward declaration for SpecDevLoop callback functors
struct GlimmerHandle;

namespace glimmer_engine {

struct GlimmerBaseVerifyCallback {
  GlimmerHandle* h = nullptr;
  void operator()(const glimmer::GlimmerVerifyRequest& req, cudaStream_t s) const;
};

struct GlimmerBaseInjectCallback {
  GlimmerHandle* h = nullptr;
  void operator()(const glimmer::GlimmerCommitContext& cctx, cudaStream_t s) const;
};

using GlimmerDevLoopRunnerT = glimmer::GlimmerSpecDevLoopRunner<
    GlimmerBaseVerifyCallback,
    GlimmerBaseInjectCallback,
    glimmer::GlimmerDefaultDFlashDraftFn>;

}  // namespace glimmer_engine

