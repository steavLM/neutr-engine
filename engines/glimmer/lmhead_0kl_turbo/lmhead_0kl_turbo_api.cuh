// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/glimmer/strata_glimmer_lmhead_0kl_turbo.cuh (inside namespace glimmer_lmhead_0kl).
// =============================================================================
// 6. Public Host-Side Structs & Dispatchers (100% CUDA-Graph Safe!)
// =============================================================================

struct CauchySchwarzAuditVerdict {
  static constexpr bool  kRecommendedEnabled       = false;
  static constexpr float kExplainedVarianceR32     = 0.129415f;
  static constexpr float kExplainedVarianceR64     = 0.148417f;
  static constexpr float kExplainedVarianceR128    = 0.173037f;
  static constexpr float kExplainedVarianceR256    = 0.203951f;
  static constexpr float kMedianRowNormL2          = 5.102261f;
  static constexpr float kMedianResidRatioR64      = 0.930485f;
  static constexpr float kMedianResidRatioR256     = 0.900052f;
  static constexpr float kGoldenHPerpRatioR256     = 0.940724f;
  static constexpr float kGoldenPruneRateR256      = 0.010205f;
  static constexpr float kAll100MeanPruneRateR256  = 0.006081f;
  static constexpr float kKmeansK1024MeanPruneRate = 0.005944f;
};

// -----------------------------------------------------------------------------
// Kernel A Handle: FR-Spec DFlash-2 32K + <=1,024 Dynamic Prompt Shortlist
// -----------------------------------------------------------------------------
struct FrSpecShortlist {
  uint8_t*  d_q                  = nullptr;  // [v_cap, K/2] row-major E2M1
  uint8_t*  d_s                  = nullptr;  // [v_cap, K/16] row-major UE4M3
  int32_t*  d_shortlist_to_vocab = nullptr;  // [v_cap] global vocab IDs
  uint32_t* d_static_bitset      = nullptr;  // [ceil(full_V/32)]
  uint32_t* d_seen_bitset        = nullptr;  // [ceil(full_V/32)]
  int32_t*  d_dyn_ids_tmp        = nullptr;  // [max_dyn_cap]
  int32_t*  d_dyn_count          = nullptr;  // [1]
  int32_t*  d_active_vocab       = nullptr;  // [1] = v_static + dyn_count
  __half*   d_x_norm_f16         = nullptr;  // [kFrSpecMaxM, K]
  float*    d_x_row_scale        = nullptr;  // [kFrSpecMaxM]
  ValIdx*   d_partials           = nullptr;  // [kFrSpecMaxM * max_ctas * kFrSpecMaxTopK]

  int32_t   full_V               = 0;
  int32_t   v_static             = 0;
  int32_t   max_dyn_cap          = 0;
  int32_t   v_cap                = 0;
  int32_t   K                    = 0;
  int32_t   max_ctas             = 0;
  float     scale_2              = 1.0f;
  bool      initialized          = false;

  cudaError_t init(
      int32_t full_vocab   = kGlimmerVocab,
      int32_t hidden       = kGlimmerHidden,
      int32_t static_vocab = kFrSpecDefaultStaticVocab,
      int32_t dyn_cap      = kFrSpecMaxDynPromptTokens,
      int32_t sm_count     = 48) {
    destroy();
    full_V      = full_vocab;
    v_static    = static_vocab;
    max_dyn_cap = std::min<int32_t>(dyn_cap, kFrSpecMaxDynPromptTokens);
    v_cap       = v_static + max_dyn_cap;
    K           = hidden;
    max_ctas    = std::max<int32_t>(1, std::min<int32_t>(sm_count * 2, (v_cap + 63) / 64));

    const size_t n_rt     = static_cast<size_t>((v_cap + 15) >> 4);
    const size_t n_k128   = static_cast<size_t>((K + 127) >> 7);
    const size_t n_k256   = static_cast<size_t>((K + 255) >> 8);
    const size_t q_bytes  = n_rt * n_k128 * 1024ull;
    const size_t s_bytes  = n_rt * n_k256 * 256ull;
    const size_t bs_bytes = static_cast<size_t>((full_V + 31) >> 5) * sizeof(uint32_t);
    const size_t p_elems  = static_cast<size_t>(kFrSpecMaxM) * static_cast<size_t>(max_ctas) *
                            static_cast<size_t>(kFrSpecMaxTopK);

    cudaError_t err;
    if ((err = cudaMalloc(&d_q, q_bytes)) != cudaSuccess) { destroy(); return err; }
    if ((err = cudaMalloc(&d_s, s_bytes)) != cudaSuccess) { destroy(); return err; }
    if ((err = cudaMalloc(&d_shortlist_to_vocab, static_cast<size_t>(v_cap) * sizeof(int32_t))) != cudaSuccess) { destroy(); return err; }
    if ((err = cudaMalloc(&d_static_bitset, bs_bytes)) != cudaSuccess) { destroy(); return err; }
    if ((err = cudaMalloc(&d_seen_bitset, bs_bytes)) != cudaSuccess) { destroy(); return err; }
    if ((err = cudaMalloc(&d_dyn_ids_tmp, static_cast<size_t>(std::max<int32_t>(1, max_dyn_cap)) * sizeof(int32_t))) != cudaSuccess) { destroy(); return err; }
    if ((err = cudaMalloc(&d_dyn_count, sizeof(int32_t))) != cudaSuccess) { destroy(); return err; }
    if ((err = cudaMalloc(&d_active_vocab, sizeof(int32_t))) != cudaSuccess) { destroy(); return err; }
    if ((err = cudaMalloc(&d_x_norm_f16, static_cast<size_t>(kFrSpecMaxM) * static_cast<size_t>(K) * sizeof(__half))) != cudaSuccess) { destroy(); return err; }
    if ((err = cudaMalloc(&d_x_row_scale, static_cast<size_t>(kFrSpecMaxM) * sizeof(float))) != cudaSuccess) { destroy(); return err; }
    if ((err = cudaMalloc(&d_partials, p_elems * sizeof(ValIdx))) != cudaSuccess) { destroy(); return err; }
    if ((err = cudaMemset(d_s, 0, s_bytes)) != cudaSuccess) { destroy(); return err; }

    initialized = true;
    return cudaSuccess;
  }

  void destroy() {
    auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    freep(d_q);
    freep(d_s);
    freep(d_shortlist_to_vocab);
    freep(d_static_bitset);
    freep(d_seen_bitset);
    freep(d_dyn_ids_tmp);
    freep(d_dyn_count);
    freep(d_active_vocab);
    freep(d_x_norm_f16);
    freep(d_x_row_scale);
    freep(d_partials);
    initialized = false;
  }

  size_t static_weight_bytes() const noexcept {
    return static_cast<size_t>(v_static) * static_cast<size_t>((K >> 1) + (K >> 4));
  }

  size_t total_weight_bytes() const noexcept {
    return static_cast<size_t>(v_cap) * static_cast<size_t>((K >> 1) + (K >> 4));
  }

  // Load-time / static rebuild: pack top-v_static rows directly from full 202K LmWeightView
  cudaError_t pack_static(
      const LmWeightView& full_w,
      const int32_t*      d_static_ids,
      cudaStream_t        stream) {
    if (!initialized || full_w.K != K || full_w.V != full_V) return cudaErrorInvalidValue;
    scale_2 = full_w.scale_2;
    const size_t bs_bytes = static_cast<size_t>((full_V + 31) >> 5) * sizeof(uint32_t);
    cudaError_t err = cudaMemsetAsync(d_static_bitset, 0, bs_bytes, stream);
    if (err != cudaSuccess) return err;
    err = cudaMemsetAsync(d_dyn_count, 0, sizeof(int32_t), stream);
    if (err != cudaSuccess) return err;
    err = cudaMemcpyAsync(d_active_vocab, &v_static, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    if (err != cudaSuccess) return err;

    auto dispatch = [&](auto layout_tag) -> cudaError_t {
      constexpr WeightLayout L = decltype(layout_tag)::value;
      detail::k_frspec_pack_rows<L><<<static_cast<unsigned>(v_static), 256, 0, stream>>>(
          full_w.q_ptr, full_w.s_ptr, full_w.V, full_w.K,
          full_w.n_k128_tiles, full_w.n_k256_tiles, full_w.p6_base_off,
          d_static_ids, v_static, 0, d_q, d_s, d_shortlist_to_vocab,
          d_static_bitset, nullptr, full_w.is_sm86_stride4);
      return cudaGetLastError();
    };
    if (full_w.layout == WeightLayout::TILED_P6) {
      return dispatch(std::integral_constant<WeightLayout, WeightLayout::TILED_P6>{});
    } else if (full_w.layout == WeightLayout::TILED_P8) {
      return dispatch(std::integral_constant<WeightLayout, WeightLayout::TILED_P8>{});
    }
    return dispatch(std::integral_constant<WeightLayout, WeightLayout::ROW_MAJOR>{});
  }

  // Per-request zero-sync dynamic prompt-token tail update (<= 1,024 unique OOV tokens, < 20 us!)
  // Pass reset_existing=false to accumulate across multi-chunk prefills.
  cudaError_t update_dynamic_prompt_tokens(
      const LmWeightView& full_w,
      const int32_t*      d_prompt_ids,
      int32_t             n_prompt,
      cudaStream_t        stream,
      bool                reset_existing = true) {
    if (!initialized || full_w.K != K || full_w.V != full_V) return cudaErrorInvalidValue;
    cudaError_t err = cudaSuccess;
    if (reset_existing) {
      const size_t bs_bytes = static_cast<size_t>((full_V + 31) >> 5) * sizeof(uint32_t);
      err = cudaMemsetAsync(d_seen_bitset, 0, bs_bytes, stream);
      if (err != cudaSuccess) return err;
      err = cudaMemsetAsync(d_dyn_count, 0, sizeof(int32_t), stream);
      if (err != cudaSuccess) return err;
    }

    if (n_prompt > 0 && max_dyn_cap > 0) {
      const unsigned g = static_cast<unsigned>((n_prompt + 255) / 256);
      detail::k_frspec_dedup_prompt_tokens<<<g, 256, 0, stream>>>(
          d_prompt_ids, n_prompt, full_V, v_static, max_dyn_cap,
          d_static_bitset, d_seen_bitset, d_dyn_ids_tmp, d_dyn_count, d_active_vocab);
      err = cudaGetLastError();
      if (err != cudaSuccess) return err;
    }

    detail::k_frspec_finalize_dyn_count<<<1, 32, 0, stream>>>(
        v_static, max_dyn_cap, d_dyn_count, d_active_vocab);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    if (n_prompt > 0 && max_dyn_cap > 0) {
      auto dispatch = [&](auto layout_tag) -> cudaError_t {
        constexpr WeightLayout L = decltype(layout_tag)::value;
        detail::k_frspec_pack_rows<L><<<static_cast<unsigned>(max_dyn_cap), 256, 0, stream>>>(
            full_w.q_ptr, full_w.s_ptr, full_w.V, full_w.K,
            full_w.n_k128_tiles, full_w.n_k256_tiles, full_w.p6_base_off,
            d_dyn_ids_tmp, max_dyn_cap, v_static, d_q, d_s, d_shortlist_to_vocab,
            nullptr, d_dyn_count, full_w.is_sm86_stride4);
        return cudaGetLastError();
      };
      if (full_w.layout == WeightLayout::TILED_P6) {
        return dispatch(std::integral_constant<WeightLayout, WeightLayout::TILED_P6>{});
      } else if (full_w.layout == WeightLayout::TILED_P8) {
        return dispatch(std::integral_constant<WeightLayout, WeightLayout::TILED_P8>{});
      }
      return dispatch(std::integral_constant<WeightLayout, WeightLayout::ROW_MAJOR>{});
    }
    return cudaSuccess;
  }

  // Launch Wave-Matched FR-Spec Shortlist GEMV/GEMM (M = 1..16) + Inline Top-K (1/4/8/16)
  // Outputs global 0..202047 remapped token IDs + optional raw/softcapped logits!
  template <int TOP_K = 1>
  cudaError_t run_topk(
      const __nv_bfloat16* d_x_bf16,
      int32_t              M,
      int32_t*             d_out_top_ids,      // [M, TOP_K] global 0..202047 IDs
      float*               d_out_top_vals_opt, // [M, TOP_K] or nullptr
      cudaStream_t         stream,
      float                output_multiplier = kGlimmerOutputMultiplier,
      float                softcap           = 0.0f) {  // DFlash-2 default: raw logits (0.0f)
    static_assert(TOP_K == 1 || TOP_K == 4 || TOP_K == 8 || TOP_K == 16,
                  "TOP_K must be 1, 4, 8, or 16");
    if (!initialized || M <= 0 || M > kFrSpecMaxM) return cudaErrorInvalidValue;

    cudaError_t err = detail::launch_pdl(
        detail::k_pow2_norm_bf16_to_f16,
        dim3(static_cast<unsigned>(M)), dim3(256), 0, stream,
        d_x_bf16, d_x_norm_f16, d_x_row_scale, M, K, static_cast<const uint8_t*>(nullptr));
    if (err != cudaSuccess) return err;

    const float scale_mult = scale_2 * output_multiplier;
    const int32_t ctas     = max_ctas;
    if (M <= 8) {
      err = detail::launch_pdl(
          detail::k_frspec_shortlist_mma_stage1<1, TOP_K>,
          dim3(static_cast<unsigned>(ctas)), dim3(128), 0, stream,
          d_q, d_s, d_shortlist_to_vocab, d_active_vocab, v_static, K,
          d_x_norm_f16, d_x_row_scale, M, scale_mult, d_partials);
    } else {
      err = detail::launch_pdl(
          detail::k_frspec_shortlist_mma_stage1<2, TOP_K>,
          dim3(static_cast<unsigned>(ctas)), dim3(128), 0, stream,
          d_q, d_s, d_shortlist_to_vocab, d_active_vocab, v_static, K,
          d_x_norm_f16, d_x_row_scale, M, scale_mult, d_partials);
    }
    if (err != cudaSuccess) return err;

    return detail::launch_pdl(
        detail::k_frspec_topk_finalize_1block<TOP_K>,
        dim3(static_cast<unsigned>(M)), dim3(256), 0, stream,
        d_partials, M, ctas, softcap, d_out_top_ids, d_out_top_vals_opt);
  }

  // FP32-activation overload for DFlash-2 draft hidden states (zero BF16 truncation!)
  template <int TOP_K = 16>
  cudaError_t run_topk_f32(
      const float* d_x_f32,
      int32_t      M,
      int32_t*     d_out_top_ids,
      float*       d_out_top_vals_opt,
      cudaStream_t stream,
      float        output_multiplier = 1.0f,
      float        softcap           = 0.0f) {
    static_assert(TOP_K == 1 || TOP_K == 4 || TOP_K == 8 || TOP_K == 16,
                  "TOP_K must be 1, 4, 8, or 16");
    if (!initialized || M <= 0 || M > kFrSpecMaxM) return cudaErrorInvalidValue;

    cudaError_t err = detail::launch_pdl(
        detail::k_pow2_norm_f32_to_f16,
        dim3(static_cast<unsigned>(M)), dim3(256), 0, stream,
        d_x_f32, d_x_norm_f16, d_x_row_scale, M, K);
    if (err != cudaSuccess) return err;

    const float scale_mult = scale_2 * output_multiplier;
    const int32_t ctas     = max_ctas;
    if (M <= 8) {
      err = detail::launch_pdl(
          detail::k_frspec_shortlist_mma_stage1<1, TOP_K>,
          dim3(static_cast<unsigned>(ctas)), dim3(128), 0, stream,
          d_q, d_s, d_shortlist_to_vocab, d_active_vocab, v_static, K,
          d_x_norm_f16, d_x_row_scale, M, scale_mult, d_partials);
    } else {
      err = detail::launch_pdl(
          detail::k_frspec_shortlist_mma_stage1<2, TOP_K>,
          dim3(static_cast<unsigned>(ctas)), dim3(128), 0, stream,
          d_q, d_s, d_shortlist_to_vocab, d_active_vocab, v_static, K,
          d_x_norm_f16, d_x_row_scale, M, scale_mult, d_partials);
    }
    if (err != cudaSuccess) return err;

    return detail::launch_pdl(
        detail::k_frspec_topk_finalize_1block<TOP_K>,
        dim3(static_cast<unsigned>(M)), dim3(256), 0, stream,
        d_partials, M, ctas, softcap, d_out_top_ids, d_out_top_vals_opt);
  }
};

// -----------------------------------------------------------------------------
// Kernel B Handle: GraphedWarpPDA Sparse Active-Row LMHead (Bit-Exact 0.0 KL!)
// -----------------------------------------------------------------------------
struct WarpPdaSparseLmWorkspace {
  static constexpr int32_t kEagerExecRing = 4;

  int32_t*                 d_active_ids         = nullptr;  // [max_active_rows]
  int32_t*                 d_num_active         = nullptr;  // [1]
  int32_t*                 d_overflow           = nullptr;  // [1]
  int32_t*                 d_meta_pair          = nullptr;  // [2] = {clamped_n, overflow}
  uint32_t*                d_union_cls_mask     = nullptr;  // [8]
  int32_t*                 d_any_stochastic     = nullptr;  // [1]
  ValIdx*                  d_partials           = nullptr;  // [kWarpPdaMaxM * max_ctas]
  __half*                  d_x_norm_f16         = nullptr;  // [kWarpPdaMaxM * fused_K] (213 KiB)
  float*                   d_x_row_scale        = nullptr;  // [kWarpPdaMaxM]
  WarpPdaSampleOut*        d_fused_samp_parts   = nullptr;  // [kWarpPdaMaxM * max_sample_ctas]
  ValIdx*                  d_filter_topk_parts  = nullptr;  // [kWarpPdaMaxM * max_filter_ctas * 64]
  WarpPdaFilterLsePartial* d_filter_lse_parts   = nullptr;  // [kWarpPdaMaxM * max_filter_ctas]
  int32_t*                 d_any_uncertified    = nullptr;  // [1]
  int32_t*                 h_meta_pinned        = nullptr;  // [2] pinned host pair for legacy sync fallback
  int32_t*                 h_uncert_pinned      = nullptr;  // [1] pinned host scalar for eager fallback
  cudaStream_t             cond_cap_stream      = nullptr;  // non-blocking capture stream for Cond-IF
  cudaGraphExec_t          eager_exec_ring[kEagerExecRing]{};
  cudaEvent_t              eager_done_ring[kEagerExecRing]{};
  int32_t                  max_active_rows      = kWarpPdaMaxActiveRows;
  int32_t                  max_ctas             = 0;
  int32_t                  max_sample_ctas      = 0;
  int32_t                  max_filter_ctas      = 0;
  int32_t                  fused_K              = kGlimmerHidden;
  bool                     initialized          = false;

  cudaError_t init(int32_t sm_count = 48, int32_t sparse_cap_override = 0, int32_t hidden = kGlimmerHidden) {
    destroy();
    max_active_rows = resolve_warppda_sparse_cap(sparse_cap_override);
    max_ctas        = std::max<int32_t>(1, std::min<int32_t>(sm_count * 2, 512));
    max_sample_ctas = std::max<int32_t>(1, std::min<int32_t>(sm_count * 2, kWarpPdaSampleMaxCtas));
    max_filter_ctas = std::max<int32_t>(1, std::min<int32_t>(sm_count, kWarpPdaFilterMaxCtas));
    fused_K         = std::max<int32_t>(128, hidden);
    cudaError_t err;
    if ((err = cudaMalloc(&d_active_ids, static_cast<size_t>(max_active_rows) * sizeof(int32_t))) != cudaSuccess) { destroy(); return err; }
    if ((err = cudaMalloc(&d_num_active, sizeof(int32_t))) != cudaSuccess) { destroy(); return err; }
    if ((err = cudaMalloc(&d_overflow, sizeof(int32_t))) != cudaSuccess) { destroy(); return err; }
    if ((err = cudaMalloc(&d_meta_pair, 2 * sizeof(int32_t))) != cudaSuccess) { destroy(); return err; }
    if ((err = cudaMalloc(&d_union_cls_mask, 8 * sizeof(uint32_t))) != cudaSuccess) { destroy(); return err; }
    if ((err = cudaMalloc(&d_any_stochastic, sizeof(int32_t))) != cudaSuccess) { destroy(); return err; }
    if ((err = cudaMalloc(&d_partials, static_cast<size_t>(kWarpPdaMaxM) * static_cast<size_t>(max_ctas) * sizeof(ValIdx))) != cudaSuccess) { destroy(); return err; }
    if ((err = cudaMalloc(&d_x_norm_f16, static_cast<size_t>(kWarpPdaMaxM) * static_cast<size_t>(fused_K) * sizeof(__half))) != cudaSuccess) { destroy(); return err; }
    if ((err = cudaMalloc(&d_x_row_scale, static_cast<size_t>(kWarpPdaMaxM) * sizeof(float))) != cudaSuccess) { destroy(); return err; }
    if ((err = cudaMalloc(&d_fused_samp_parts, static_cast<size_t>(kWarpPdaMaxM) * static_cast<size_t>(max_sample_ctas) * sizeof(WarpPdaSampleOut))) != cudaSuccess) { destroy(); return err; }
    if ((err = cudaMalloc(&d_filter_topk_parts, static_cast<size_t>(kWarpPdaMaxM) * static_cast<size_t>(max_filter_ctas) * static_cast<size_t>(kWarpPdaFilterTopK) * sizeof(ValIdx))) != cudaSuccess) { destroy(); return err; }
    if ((err = cudaMalloc(&d_filter_lse_parts, static_cast<size_t>(kWarpPdaMaxM) * static_cast<size_t>(max_filter_ctas) * sizeof(WarpPdaFilterLsePartial))) != cudaSuccess) { destroy(); return err; }
    if ((err = cudaMalloc(&d_any_uncertified, sizeof(int32_t))) != cudaSuccess) { destroy(); return err; }
    if ((err = cudaMallocHost(&h_meta_pinned, 2 * sizeof(int32_t))) != cudaSuccess) { destroy(); return err; }
    if ((err = cudaMallocHost(&h_uncert_pinned, sizeof(int32_t))) != cudaSuccess) { destroy(); return err; }
    if ((err = cudaStreamCreateWithFlags(&cond_cap_stream, cudaStreamNonBlocking)) != cudaSuccess) { destroy(); return err; }
    for (int32_t i = 0; i < kEagerExecRing; ++i) {
      if ((err = cudaEventCreateWithFlags(&eager_done_ring[i], cudaEventDisableTiming)) != cudaSuccess) { destroy(); return err; }
    }
    initialized = true;
    return cudaSuccess;
  }

  void destroy() {
    auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    for (int32_t i = 0; i < kEagerExecRing; ++i) {
      if (eager_exec_ring[i]) { cudaGraphExecDestroy(eager_exec_ring[i]); eager_exec_ring[i] = nullptr; }
      if (eager_done_ring[i]) { cudaEventDestroy(eager_done_ring[i]); eager_done_ring[i] = nullptr; }
    }
    freep(d_active_ids);
    freep(d_num_active);
    freep(d_overflow);
    freep(d_meta_pair);
    freep(d_union_cls_mask);
    freep(d_any_stochastic);
    freep(d_partials);
    freep(d_x_norm_f16);
    freep(d_x_row_scale);
    freep(d_fused_samp_parts);
    freep(d_filter_topk_parts);
    freep(d_filter_lse_parts);
    freep(d_any_uncertified);
    if (h_meta_pinned) { cudaFreeHost(h_meta_pinned); h_meta_pinned = nullptr; }
    if (h_uncert_pinned) { cudaFreeHost(h_uncert_pinned); h_uncert_pinned = nullptr; }
    if (cond_cap_stream) { cudaStreamDestroy(cond_cap_stream); cond_cap_stream = nullptr; }
    max_active_rows = kWarpPdaMaxActiveRows;
    initialized = false;
  }

  size_t vram_bytes() const noexcept {
    if (!initialized) return 0ull;
    return static_cast<size_t>(max_active_rows + 14) * sizeof(int32_t) +
           static_cast<size_t>(kWarpPdaMaxM) * static_cast<size_t>(max_ctas) * sizeof(ValIdx) +
           static_cast<size_t>(kWarpPdaMaxM) * static_cast<size_t>(fused_K) * sizeof(__half) +
           static_cast<size_t>(kWarpPdaMaxM) * sizeof(float) +
           static_cast<size_t>(kWarpPdaMaxM) * static_cast<size_t>(max_sample_ctas) * sizeof(WarpPdaSampleOut) +
           static_cast<size_t>(kWarpPdaMaxM) * static_cast<size_t>(max_filter_ctas) * static_cast<size_t>(kWarpPdaFilterTopK) * sizeof(ValIdx) +
           static_cast<size_t>(kWarpPdaMaxM) * static_cast<size_t>(max_filter_ctas) * sizeof(WarpPdaFilterLsePartial);
  }

#if GLIMMER_LM0KL_HAS_COND_GRAPH
  // Retire completed eager Cond-IF exec handles without blocking, or store the newly launched one.
  void track_eager_exec(cudaGraphExec_t exec_g, cudaStream_t stream) noexcept {
    if (exec_g == nullptr) return;
    int32_t free_slot = -1;
    for (int32_t i = 0; i < kEagerExecRing; ++i) {
      if (eager_exec_ring[i] != nullptr && eager_done_ring[i] != nullptr) {
        if (cudaEventQuery(eager_done_ring[i]) == cudaSuccess) {
          cudaGraphExecDestroy(eager_exec_ring[i]);
          eager_exec_ring[i] = nullptr;
        }
      }
      if (free_slot < 0 && eager_exec_ring[i] == nullptr) {
        free_slot = i;
      }
    }
    if (free_slot >= 0 && eager_done_ring[free_slot] != nullptr &&
        cudaEventRecord(eager_done_ring[free_slot], stream) == cudaSuccess) {
      eager_exec_ring[free_slot] = exec_g;
    } else {
      cudaGraphExecDestroy(exec_g);
    }
  }

  // Execute setup -> clamp -> IF(h_sparse)/IF(h_full) in a standalone Cond-IF graph
  // on non-capturing streams so the GPU pipeline NEVER drains on a host sync (0.0 KL).
  template <typename BuildSetupFn, typename SparseFn, typename FullFallbackFn>
  cudaError_t try_launch_eager_cond_if_graph(
      cudaStream_t     stream,
      int32_t          fb_empty,
      int32_t          sp_empty,
      BuildSetupFn&&   build_setup_fn,
      SparseFn&&       sparse_fn,
      FullFallbackFn&& full_fallback_fn,
      bool&            out_launched) {
    out_launched = false;
    if (cond_cap_stream == nullptr) return cudaSuccess;

    cudaGraph_t root_g = nullptr;
    cudaError_t ce = cudaGraphCreate(&root_g, 0);
    if (ce != cudaSuccess) return ce;

    cudaGraph_t owned_bodies[2] = {nullptr, nullptr};
    int32_t     n_owned_bodies  = 0;

    auto abort_graph = [&](cudaError_t err) -> cudaError_t {
      cudaStreamCaptureStatus cs_st = cudaStreamCaptureStatusNone;
      if (cudaStreamIsCapturing(cond_cap_stream, &cs_st) == cudaSuccess &&
          cs_st != cudaStreamCaptureStatusNone) {
        cudaGraph_t drop_g = nullptr;
        (void)cudaStreamEndCapture(cond_cap_stream, &drop_g);
        if (drop_g != nullptr && drop_g != root_g &&
            drop_g != owned_bodies[0] && drop_g != owned_bodies[1]) {
          cudaGraphDestroy(drop_g);
        }
      }
      if (root_g != nullptr) cudaGraphDestroy(root_g);
      (void)cudaGetLastError();
      return err;
    };

    CondHandle_t h_sparse = 0, h_full = 0;
    if ((ce = cudaGraphConditionalHandleCreate(&h_sparse, root_g, 0u, 0u)) != cudaSuccess) {
      return abort_graph(ce);
    }
    if ((ce = cudaGraphConditionalHandleCreate(&h_full, root_g, 0u, 0u)) != cudaSuccess) {
      return abort_graph(ce);
    }

    cudaGraphNode_t n_setup_tail = nullptr;
    if ((ce = build_setup_fn(root_g, n_setup_tail)) != cudaSuccess || n_setup_tail == nullptr) {
      return abort_graph((ce != cudaSuccess) ? ce : cudaErrorInvalidValue);
    }

    cudaGraphNode_t n_clamp = nullptr;
    {
      int32_t      a_max  = max_active_rows;
      int32_t      a_fbe  = fb_empty;
      int32_t      a_spe  = sp_empty;
      int32_t*     a_na   = d_num_active;
      int32_t*     a_ov   = d_overflow;
      int32_t*     a_meta = d_meta_pair;
      CondHandle_t a_hs   = h_sparse;
      CondHandle_t a_hf   = h_full;
      void* args[] = {&a_max, &a_fbe, &a_spe, &a_na, &a_ov, &a_meta, &a_hs, &a_hf};
      cudaKernelNodeParams kp{};
      kp.func         = reinterpret_cast<void*>(detail::k_warppda_clamp_and_set_cond);
      kp.gridDim      = dim3(1u, 1u, 1u);
      kp.blockDim     = dim3(32u, 1u, 1u);
      kp.kernelParams = args;
      if ((ce = cudaGraphAddKernelNode(&n_clamp, root_g, &n_setup_tail, 1, &kp)) != cudaSuccess) {
        return abort_graph(ce);
      }
    }

    auto add_if_body = [&](CondHandle_t hc, cudaGraphNode_t dep,
                           cudaGraphNode_t& out_node, auto&& fn) -> cudaError_t {
      cudaGraphNodeParams np{};
      np.type               = cudaGraphNodeTypeConditional;
      np.conditional.handle = hc;
      np.conditional.type   = cudaGraphCondTypeIf;
      np.conditional.size   = 1;
      cudaError_t err = detail::graph_add_node_compat(&out_node, root_g, &dep, 1, &np);
      if (err != cudaSuccess) return err;
      cudaGraph_t body_g = np.conditional.phGraph_out[0];
      if (n_owned_bodies < 2) {
        owned_bodies[n_owned_bodies++] = body_g;
      }
      err = cudaStreamBeginCaptureToGraph(
          cond_cap_stream, body_g, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal);
      if (err != cudaSuccess) return err;
      fn(cond_cap_stream);
      cudaGraph_t cap_out = nullptr;
      err = cudaStreamEndCapture(cond_cap_stream, &cap_out);
      return err;
    };

    cudaGraphNode_t n_if_sparse = nullptr;
    if ((ce = add_if_body(h_sparse, n_clamp, n_if_sparse, sparse_fn)) != cudaSuccess) {
      return abort_graph(ce);
    }
    cudaGraphNode_t n_if_full = nullptr;
    if ((ce = add_if_body(h_full, n_if_sparse, n_if_full, full_fallback_fn)) != cudaSuccess) {
      return abort_graph(ce);
    }

    cudaGraphExec_t exec_g = nullptr;
    if ((ce = cudaGraphInstantiate(&exec_g, root_g, 0)) != cudaSuccess) {
      return abort_graph(ce);
    }
    cudaGraphDestroy(root_g);
    root_g = nullptr;

    ce = cudaGraphLaunch(exec_g, stream);
    if (ce != cudaSuccess) {
      cudaGraphExecDestroy(exec_g);
      return ce;
    }
    track_eager_exec(exec_g, stream);
    out_launched = true;
    return cudaSuccess;
  }
#endif  // GLIMMER_LM0KL_HAS_COND_GRAPH

  // Extract active_token_ids[num_active] from [ceil(V/32)] bitmask (CUDA-Graph safe!)
  cudaError_t compact_from_bitmask(
      const uint32_t* d_valid_bitmask,
      int32_t         V,
      cudaStream_t    stream) {
    if (!initialized) return cudaErrorInvalidValue;
    cudaError_t err = cudaMemsetAsync(d_num_active, 0, sizeof(int32_t), stream);
    if (err != cudaSuccess) return err;
    err = cudaMemsetAsync(d_overflow, 0, sizeof(int32_t), stream);
    if (err != cudaSuccess) return err;
    const int32_t n_words = (V + 31) >> 5;
    const unsigned g = static_cast<unsigned>(std::min<int32_t>((n_words + 255) / 256, 64));
    detail::k_warppda_compact_bitmask<<<g, 256, 0, stream>>>(
        d_valid_bitmask, V, max_active_rows, d_active_ids, d_num_active, d_overflow);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    detail::k_warppda_clamp_active_count<<<1, 32, 0, stream>>>(
        max_active_rows, d_num_active, d_overflow);
    return cudaGetLastError();
  }

  // Run exact W4A16 NVFP4 sparse LMHead over active_token_ids[0..num_active-1]
  // Accepts either device pointer d_num_active_ptr (CUDA-Graph safe) OR host num_active_host!
  cudaError_t run_sparse(
      const LmWeightView&  w,
      const __nv_bfloat16* d_x_bf16,
      int32_t              M,
      const int32_t*       d_active_ids_in,
      const int32_t*       d_num_active_ptr,
      int32_t              num_active_host,
      int32_t*             d_out_argmax_tok,
      float*               d_out_argmax_val_opt,
      float*               d_out_active_logits_opt,
      int32_t              logits_stride,
      cudaStream_t         stream,
      float                output_multiplier = kGlimmerOutputMultiplier,
      float                softcap           = kGlimmerLogitSoftcap) {
    if (!initialized || M <= 0 || M > kWarpPdaMaxM) return cudaErrorInvalidValue;
    const int32_t ctas = (d_num_active_ptr != nullptr)
                             ? max_ctas
                             : std::max<int32_t>(1, std::min<int32_t>(max_ctas, (num_active_host + 3) / 4));
    const float scale_mult = w.scale_2 * output_multiplier;

    auto dispatch = [&](auto layout_tag) -> cudaError_t {
      constexpr WeightLayout L = decltype(layout_tag)::value;
      return detail::launch_pdl(
          detail::k_warppda_sparse_lmhead_stage1<L>,
          dim3(static_cast<unsigned>(ctas)), dim3(128), 0, stream,
          w.q_ptr, w.s_ptr, w.V, w.K, w.n_k128_tiles, w.n_k256_tiles, w.p6_base_off,
          scale_mult, softcap, d_x_bf16, M, d_active_ids_in, d_num_active_ptr, num_active_host,
          d_out_active_logits_opt, logits_stride, d_partials, w.is_sm86_stride4);
    };

    cudaError_t err;
    if (w.layout == WeightLayout::TILED_P6) {
      err = dispatch(std::integral_constant<WeightLayout, WeightLayout::TILED_P6>{});
    } else if (w.layout == WeightLayout::TILED_P8) {
      err = dispatch(std::integral_constant<WeightLayout, WeightLayout::TILED_P8>{});
    } else {
      err = dispatch(std::integral_constant<WeightLayout, WeightLayout::ROW_MAJOR>{});
    }
    if (err != cudaSuccess) return err;

    return detail::launch_pdl(
        detail::k_argmax_finalize,
        dim3(static_cast<unsigned>(M)), dim3(256), 0, stream,
        d_partials, M, ctas, softcap, d_out_argmax_tok, d_out_argmax_val_opt);
  }

  // Launch Kernel B sparse scatter directly into verify logits [M, V] (used by GraphedWarpPDA!)
  cudaError_t launch_sparse_scatter_plan(
      const LmWeightView&  w,
      const __nv_bfloat16* d_x_bf16,
      int32_t              M,
      const uint8_t*       d_row_needs_mask,
      const uint32_t*      d_valid_cls_masks,
      const uint8_t*       d_token_trans_cls,
      float*               d_out_logits_mv,
      int32_t              ctas,
      cudaStream_t         stream,
      float                output_multiplier = kGlimmerOutputMultiplier,
      float                softcap           = kGlimmerLogitSoftcap) const {
    const float scale_mult = w.scale_2 * output_multiplier;
    auto dispatch = [&](auto layout_tag) -> cudaError_t {
      constexpr WeightLayout L = decltype(layout_tag)::value;
      return detail::launch_pdl(
          detail::k_warppda_sparse_scatter_plan_stage1<L>,
          dim3(static_cast<unsigned>(ctas)), dim3(128), 0, stream,
          w.q_ptr, w.s_ptr, w.V, w.K, w.n_k128_tiles, w.n_k256_tiles, w.p6_base_off,
          scale_mult, softcap, d_x_bf16, M,
          d_row_needs_mask, d_valid_cls_masks, d_token_trans_cls,
          d_active_ids, d_num_active, d_out_logits_mv, w.is_sm86_stride4);
    };
    if (w.layout == WeightLayout::TILED_P6) {
      return dispatch(std::integral_constant<WeightLayout, WeightLayout::TILED_P6>{});
    } else if (w.layout == WeightLayout::TILED_P8) {
      return dispatch(std::integral_constant<WeightLayout, WeightLayout::TILED_P8>{});
    }
    return dispatch(std::integral_constant<WeightLayout, WeightLayout::ROW_MAJOR>{});
  }

  // CUDA-Graph-Safe GraphedWarpPDA Sparse LM-Head Dispatcher (0.000000 KL!):
  //   - Computes union of valid classes across stochastic rows of M<=16 plan
  //   - If num_active == 0 (all ForcedSplice): skips LM-Head 100% (0 us!)
  //   - If 1 <= num_active <= max_active_rows: computes ONLY active rows & scatters into d_verify_logits
  //   - If num_active > max_active_rows: automatically invokes full_fallback_fn via Cond-IF (zero host sync!)
  //   - Set NEUTR_LMHEAD_ASYNC_DISPATCH=0 to force legacy D2H sync fallback for A/B benchmarking.
  template <typename FullFallbackFn>
  cudaError_t dispatch_sparse_plan_or_full(
      const LmWeightView&  w,
      const __nv_bfloat16* d_x_bf16,
      int32_t              M,
      const uint8_t*       d_row_needs_mask,
      const uint32_t*      d_valid_cls_masks,
      const uint8_t*       d_token_trans_cls,
      float*               d_verify_logits_mv,
      cudaStream_t         stream,
      FullFallbackFn&&     full_fallback_fn,
      float                output_multiplier = kGlimmerOutputMultiplier,
      float                softcap           = kGlimmerLogitSoftcap) {
    if (!initialized || M <= 0 || M > kWarpPdaMaxM || w.V <= 0) return cudaErrorInvalidValue;

    const int32_t n_v4 = (w.V + 3) >> 2;
    const unsigned g_cmp = static_cast<unsigned>(std::max<int32_t>(1, std::min<int32_t>((n_v4 + 255) / 256, 64)));
    cudaError_t ce = cudaSuccess;

#if GLIMMER_LM0KL_HAS_COND_GRAPH
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    const bool is_capturing =
        (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
         cap_st == cudaStreamCaptureStatusActive);
    if (!is_capturing && cond_cap_stream != nullptr && warppda_async_dispatch_enabled()) {
      bool launched = false;
      auto setup_fn = [&](cudaGraph_t root_g, cudaGraphNode_t& out_tail) -> cudaError_t {
        cudaGraphNode_t n_init = nullptr;
        {
          const uint8_t*  a_rn  = d_row_needs_mask;
          const uint32_t* a_vm  = d_valid_cls_masks;
          int32_t         a_m   = M;
          uint32_t*       a_um  = d_union_cls_mask;
          int32_t*        a_any = d_any_stochastic;
          int32_t*        a_na  = d_num_active;
          int32_t*        a_ov  = d_overflow;
          void* args[] = {&a_rn, &a_vm, &a_m, &a_um, &a_any, &a_na, &a_ov};
          cudaKernelNodeParams kp{};
          kp.func         = reinterpret_cast<void*>(detail::k_warppda_plan_union_init);
          kp.gridDim      = dim3(1u, 1u, 1u);
          kp.blockDim     = dim3(32u, 1u, 1u);
          kp.kernelParams = args;
          cudaError_t err = cudaGraphAddKernelNode(&n_init, root_g, nullptr, 0, &kp);
          if (err != cudaSuccess) return err;
        }
        {
          const uint32_t* a_um  = d_union_cls_mask;
          const int32_t*  a_any = d_any_stochastic;
          const uint8_t*  a_tc  = d_token_trans_cls;
          int32_t         a_v   = w.V;
          int32_t         a_max = max_active_rows;
          int32_t*        a_ids = d_active_ids;
          int32_t*        a_na  = d_num_active;
          int32_t*        a_ov  = d_overflow;
          void* args[] = {&a_um, &a_any, &a_tc, &a_v, &a_max, &a_ids, &a_na, &a_ov};
          cudaKernelNodeParams kp{};
          kp.func         = reinterpret_cast<void*>(detail::k_warppda_compact_from_cls_mask);
          kp.gridDim      = dim3(g_cmp, 1u, 1u);
          kp.blockDim     = dim3(256u, 1u, 1u);
          kp.kernelParams = args;
          return cudaGraphAddKernelNode(&out_tail, root_g, &n_init, 1, &kp);
        }
      };
      auto sparse_fn = [&](cudaStream_t cs) {
        (void)launch_sparse_scatter_plan(
            w, d_x_bf16, M, d_row_needs_mask, d_valid_cls_masks, d_token_trans_cls,
            d_verify_logits_mv, max_ctas, cs, output_multiplier, softcap);
      };
      ce = try_launch_eager_cond_if_graph(
          stream, /*fb_empty=*/0, /*sp_empty=*/0,
          setup_fn, sparse_fn, full_fallback_fn, launched);
      if (ce == cudaSuccess && launched) return cudaSuccess;
      // Fall through cleanly to legacy sync path if standalone graph capture was unavailable.
      (void)cudaGetLastError();
    }
#endif

    detail::k_warppda_plan_union_init<<<1u, 32u, 0, stream>>>(
        d_row_needs_mask, d_valid_cls_masks, M,
        d_union_cls_mask, d_any_stochastic, d_num_active, d_overflow);
    ce = cudaGetLastError();
    if (ce != cudaSuccess) return ce;

    detail::k_warppda_compact_from_cls_mask<<<g_cmp, 256u, 0, stream>>>(
        d_union_cls_mask, d_any_stochastic, d_token_trans_cls, w.V,
        max_active_rows, d_active_ids, d_num_active, d_overflow);
    ce = cudaGetLastError();
    if (ce != cudaSuccess) return ce;

#if GLIMMER_LM0KL_HAS_COND_GRAPH
    if (is_capturing && cond_cap_stream != nullptr) {
      unsigned long long cap_id_tmp = 0;
      cudaGraph_t root_g = nullptr;
      const cudaGraphNode_t* deps_tmp = nullptr;
      size_t nd_tmp = 0;
      ce = detail::stream_get_capture_info_compat(stream, &cap_st, &cap_id_tmp, &root_g, &deps_tmp, &nd_tmp);
      if (ce != cudaSuccess || root_g == nullptr) return (ce != cudaSuccess) ? ce : cudaErrorStreamCaptureInvalidated;

      CondHandle_t h_sparse = 0, h_full = 0;
      if ((ce = cudaGraphConditionalHandleCreate(&h_sparse, root_g, 0u, 0u)) != cudaSuccess) return ce;
      if ((ce = cudaGraphConditionalHandleCreate(&h_full,   root_g, 0u, 0u)) != cudaSuccess) return ce;

      detail::k_warppda_clamp_and_set_cond<<<1u, 32u, 0, stream>>>(
          max_active_rows, /*fallback_on_empty=*/0, /*run_sparse_on_empty=*/0,
          d_num_active, d_overflow, d_meta_pair, h_sparse, h_full);
      if ((ce = cudaGetLastError()) != cudaSuccess) return ce;

      ce = detail::inject_cond_if_node(stream, cond_cap_stream, h_sparse, [&](cudaStream_t cs) {
        (void)launch_sparse_scatter_plan(
            w, d_x_bf16, M, d_row_needs_mask, d_valid_cls_masks, d_token_trans_cls,
            d_verify_logits_mv, max_ctas, cs, output_multiplier, softcap);
      });
      if (ce != cudaSuccess) return ce;

      ce = detail::inject_cond_if_node(stream, cond_cap_stream, h_full, [&](cudaStream_t cs) {
        full_fallback_fn(cs);
      });
      return ce;
    }
#endif

    detail::k_warppda_clamp_and_set_cond<<<1u, 32u, 0, stream>>>(
        max_active_rows, /*fallback_on_empty=*/0, /*run_sparse_on_empty=*/0,
        d_num_active, d_overflow, d_meta_pair, 0, 0);
    if ((ce = cudaGetLastError()) != cudaSuccess) return ce;

    if ((ce = cudaMemcpyAsync(h_meta_pinned, d_meta_pair, 2 * sizeof(int32_t),
                              cudaMemcpyDeviceToHost, stream)) != cudaSuccess) return ce;
    if ((ce = cudaStreamSynchronize(stream)) != cudaSuccess) return ce;

    const int32_t n_act = h_meta_pinned[0];
    const int32_t ov    = h_meta_pinned[1];
    if (ov != 0) {
      full_fallback_fn(stream);
      return cudaGetLastError();
    }
    if (n_act > 0) {
      const int32_t ctas = std::max<int32_t>(1, std::min<int32_t>(max_ctas, (n_act + 3) / 4));
      return launch_sparse_scatter_plan(
          w, d_x_bf16, M, d_row_needs_mask, d_valid_cls_masks, d_token_trans_cls,
          d_verify_logits_mv, ctas, stream, output_multiplier, softcap);
    }
    return cudaSuccess;
  }

  // Single-step / M<=16 Bitmask Sparse LM-Head Dispatcher with Automatic >max_active_rows Fallback (0.000000 KL!)
  template <typename FullFallbackFn>
  cudaError_t dispatch_sparse_bitmask_or_full(
      const LmWeightView&  w,
      const __nv_bfloat16* d_x_bf16,
      int32_t              M,
      const uint32_t*      d_valid_bitmask,
      int32_t              bitmask_V,
      int32_t*             d_out_argmax_tok,
      float*               d_out_argmax_val_opt,
      cudaStream_t         stream,
      FullFallbackFn&&     full_fallback_fn,
      bool                 fallback_on_empty = false,
      float                output_multiplier = kGlimmerOutputMultiplier,
      float                softcap           = kGlimmerLogitSoftcap) {
    if (!initialized || M <= 0 || M > kWarpPdaMaxM || bitmask_V <= 0) return cudaErrorInvalidValue;
    const int32_t n_words = (bitmask_V + 31) >> 5;
    const unsigned g_cmp = static_cast<unsigned>(std::max<int32_t>(1, std::min<int32_t>((n_words + 255) / 256, 64)));
    const int32_t fb_empty = fallback_on_empty ? 1 : 0;
    const int32_t sp_empty = fallback_on_empty ? 0 : 1;
    cudaError_t ce = cudaSuccess;

#if GLIMMER_LM0KL_HAS_COND_GRAPH
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    const bool is_capturing =
        (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
         cap_st == cudaStreamCaptureStatusActive);
    if (!is_capturing && cond_cap_stream != nullptr && warppda_async_dispatch_enabled()) {
      bool launched = false;
      auto setup_fn = [&](cudaGraph_t root_g, cudaGraphNode_t& out_tail) -> cudaError_t {
        cudaGraphNode_t n_rst = nullptr;
        {
          int32_t* a_na = d_num_active;
          int32_t* a_ov = d_overflow;
          void* args[] = {&a_na, &a_ov};
          cudaKernelNodeParams kp{};
          kp.func         = reinterpret_cast<void*>(detail::k_warppda_reset_counts);
          kp.gridDim      = dim3(1u, 1u, 1u);
          kp.blockDim     = dim3(32u, 1u, 1u);
          kp.kernelParams = args;
          cudaError_t err = cudaGraphAddKernelNode(&n_rst, root_g, nullptr, 0, &kp);
          if (err != cudaSuccess) return err;
        }
        {
          const uint32_t* a_bm  = d_valid_bitmask;
          int32_t         a_bv  = bitmask_V;
          int32_t         a_max = max_active_rows;
          int32_t*        a_ids = d_active_ids;
          int32_t*        a_na  = d_num_active;
          int32_t*        a_ov  = d_overflow;
          void* args[] = {&a_bm, &a_bv, &a_max, &a_ids, &a_na, &a_ov};
          cudaKernelNodeParams kp{};
          kp.func         = reinterpret_cast<void*>(detail::k_warppda_compact_bitmask);
          kp.gridDim      = dim3(g_cmp, 1u, 1u);
          kp.blockDim     = dim3(256u, 1u, 1u);
          kp.kernelParams = args;
          return cudaGraphAddKernelNode(&out_tail, root_g, &n_rst, 1, &kp);
        }
      };
      auto sparse_fn = [&](cudaStream_t cs) {
        (void)run_sparse(
            w, d_x_bf16, M, d_active_ids, d_num_active, 0,
            d_out_argmax_tok, d_out_argmax_val_opt, nullptr, 0, cs, output_multiplier, softcap);
      };
      ce = try_launch_eager_cond_if_graph(
          stream, fb_empty, sp_empty,
          setup_fn, sparse_fn, full_fallback_fn, launched);
      if (ce == cudaSuccess && launched) return cudaSuccess;
      (void)cudaGetLastError();
    }
#endif

    ce = cudaMemsetAsync(d_num_active, 0, sizeof(int32_t), stream);
    if (ce != cudaSuccess) return ce;
    ce = cudaMemsetAsync(d_overflow, 0, sizeof(int32_t), stream);
    if (ce != cudaSuccess) return ce;
    detail::k_warppda_compact_bitmask<<<g_cmp, 256u, 0, stream>>>(
        d_valid_bitmask, bitmask_V, max_active_rows, d_active_ids, d_num_active, d_overflow);
    if ((ce = cudaGetLastError()) != cudaSuccess) return ce;

#if GLIMMER_LM0KL_HAS_COND_GRAPH
    if (is_capturing && cond_cap_stream != nullptr) {
      unsigned long long cap_id_tmp = 0;
      cudaGraph_t root_g = nullptr;
      const cudaGraphNode_t* deps_tmp = nullptr;
      size_t nd_tmp = 0;
      ce = detail::stream_get_capture_info_compat(stream, &cap_st, &cap_id_tmp, &root_g, &deps_tmp, &nd_tmp);
      if (ce != cudaSuccess || root_g == nullptr) return (ce != cudaSuccess) ? ce : cudaErrorStreamCaptureInvalidated;

      CondHandle_t h_sparse = 0, h_full = 0;
      if ((ce = cudaGraphConditionalHandleCreate(&h_sparse, root_g, 0u, 0u)) != cudaSuccess) return ce;
      if ((ce = cudaGraphConditionalHandleCreate(&h_full,   root_g, 0u, 0u)) != cudaSuccess) return ce;

      detail::k_warppda_clamp_and_set_cond<<<1u, 32u, 0, stream>>>(
          max_active_rows, fb_empty, sp_empty,
          d_num_active, d_overflow, d_meta_pair, h_sparse, h_full);
      if ((ce = cudaGetLastError()) != cudaSuccess) return ce;

      ce = detail::inject_cond_if_node(stream, cond_cap_stream, h_sparse, [&](cudaStream_t cs) {
        (void)run_sparse(
            w, d_x_bf16, M, d_active_ids, d_num_active, 0,
            d_out_argmax_tok, d_out_argmax_val_opt, nullptr, 0, cs, output_multiplier, softcap);
      });
      if (ce != cudaSuccess) return ce;

      ce = detail::inject_cond_if_node(stream, cond_cap_stream, h_full, [&](cudaStream_t cs) {
        full_fallback_fn(cs);
      });
      return ce;
    }
#endif

    detail::k_warppda_clamp_and_set_cond<<<1u, 32u, 0, stream>>>(
        max_active_rows, fb_empty, sp_empty,
        d_num_active, d_overflow, d_meta_pair, 0, 0);
    if ((ce = cudaGetLastError()) != cudaSuccess) return ce;

    if ((ce = cudaMemcpyAsync(h_meta_pinned, d_meta_pair, 2 * sizeof(int32_t),
                              cudaMemcpyDeviceToHost, stream)) != cudaSuccess) return ce;
    if ((ce = cudaStreamSynchronize(stream)) != cudaSuccess) return ce;

    const int32_t n_act = h_meta_pinned[0];
    const int32_t ov    = h_meta_pinned[1];
    if (ov != 0) {
      full_fallback_fn(stream);
      return cudaGetLastError();
    }
    return run_sparse(
        w, d_x_bf16, M, d_active_ids, nullptr, n_act,
        d_out_argmax_tok, d_out_argmax_val_opt, nullptr, 0, stream, output_multiplier, softcap);
  }

  // Zero-Logit-Spill WarpPDA Greedy Masked Online MMA (M = 1..16, 0B [16, 202048] Spill, 0.0 KL!)
  // Writes WarpPdaGreedyOut[M * partials_stride] directly (NO 4096 cap, NO logit spill, NO Cond-IF!).
  cudaError_t run_fused_masked_greedy_m16(
      const LmWeightView&  w,
      const __nv_bfloat16* d_x_bf16,
      int32_t              M,
      const uint8_t*       d_row_needs_mask,
      const uint32_t*      d_valid_cls_masks,
      const uint8_t*       d_token_trans_cls,
      WarpPdaGreedyOut*    d_out_greedy_partials,
      int32_t              partials_stride,
      cudaStream_t         stream,
      float                output_multiplier = kGlimmerOutputMultiplier,
      float                softcap           = kGlimmerLogitSoftcap) const {
    if (!initialized || M <= 0 || M > kWarpPdaMaxM || w.K <= 0 || w.K > fused_K ||
        (w.K & 127) != 0 || w.is_sm86_stride4 != 0u || d_out_greedy_partials == nullptr ||
        partials_stride <= 0) {
      return cudaErrorInvalidValue;
    }
    const int32_t num_n_tiles = std::max<int32_t>(
        1, std::min<int32_t>(max_ctas, (w.n_row_tiles + 3) / 4));
    const float scale_mult = w.scale_2 * output_multiplier;

    cudaError_t err = detail::launch_pdl(
        detail::k_pow2_norm_bf16_to_f16,
        dim3(static_cast<unsigned>(M)), dim3(256), 0, stream,
        d_x_bf16, d_x_norm_f16, d_x_row_scale, M, w.K, d_row_needs_mask);
    if (err != cudaSuccess) return err;

    auto dispatch = [&](auto layout_tag) -> cudaError_t {
      constexpr WeightLayout L = decltype(layout_tag)::value;
      if (M <= 8) {
        return detail::launch_pdl(
            detail::k_warppda_fused_masked_argmax_mma_stage1<L, 1>,
            dim3(static_cast<unsigned>(num_n_tiles)), dim3(128), 0, stream,
            w.q_ptr, w.s_ptr, w.V, w.K, w.n_row_tiles, w.n_k128_tiles, w.n_k256_tiles,
            w.p6_base_off, scale_mult, d_x_norm_f16, d_x_row_scale, M,
            d_row_needs_mask, d_valid_cls_masks, d_token_trans_cls, d_partials);
      } else if (M <= 16) {
        return detail::launch_pdl(
            detail::k_warppda_fused_masked_argmax_mma_stage1<L, 2>,
            dim3(static_cast<unsigned>(num_n_tiles)), dim3(128), 0, stream,
            w.q_ptr, w.s_ptr, w.V, w.K, w.n_row_tiles, w.n_k128_tiles, w.n_k256_tiles,
            w.p6_base_off, scale_mult, d_x_norm_f16, d_x_row_scale, M,
            d_row_needs_mask, d_valid_cls_masks, d_token_trans_cls, d_partials);
      } else if (M <= 32) {
        return detail::launch_pdl(
            detail::k_warppda_fused_masked_argmax_mma_stage1<L, 4>,
            dim3(static_cast<unsigned>(num_n_tiles)), dim3(128), 0, stream,
            w.q_ptr, w.s_ptr, w.V, w.K, w.n_row_tiles, w.n_k128_tiles, w.n_k256_tiles,
            w.p6_base_off, scale_mult, d_x_norm_f16, d_x_row_scale, M,
            d_row_needs_mask, d_valid_cls_masks, d_token_trans_cls, d_partials);
      } else if (M <= 48) {
        return detail::launch_pdl(
            detail::k_warppda_fused_masked_argmax_mma_stage1<L, 6>,
            dim3(static_cast<unsigned>(num_n_tiles)), dim3(128), 0, stream,
            w.q_ptr, w.s_ptr, w.V, w.K, w.n_row_tiles, w.n_k128_tiles, w.n_k256_tiles,
            w.p6_base_off, scale_mult, d_x_norm_f16, d_x_row_scale, M,
            d_row_needs_mask, d_valid_cls_masks, d_token_trans_cls, d_partials);
      }
      return detail::launch_pdl(
          detail::k_warppda_fused_masked_argmax_mma_stage1<L, 8>,
          dim3(static_cast<unsigned>(num_n_tiles)), dim3(128), 0, stream,
          w.q_ptr, w.s_ptr, w.V, w.K, w.n_row_tiles, w.n_k128_tiles, w.n_k256_tiles,
          w.p6_base_off, scale_mult, d_x_norm_f16, d_x_row_scale, M,
          d_row_needs_mask, d_valid_cls_masks, d_token_trans_cls, d_partials);
    };
    if (w.layout == WeightLayout::TILED_P6) {
      err = dispatch(std::integral_constant<WeightLayout, WeightLayout::TILED_P6>{});
    } else if (w.layout == WeightLayout::TILED_P8) {
      err = dispatch(std::integral_constant<WeightLayout, WeightLayout::TILED_P8>{});
    } else {
      err = dispatch(std::integral_constant<WeightLayout, WeightLayout::ROW_MAJOR>{});
    }
    if (err != cudaSuccess) return err;

    return detail::launch_pdl(
        detail::k_warppda_fused_argmax_finalize_partials,
        dim3(static_cast<unsigned>(M)), dim3(256), 0, stream,
        d_partials, d_row_needs_mask, M, num_n_tiles, softcap, partials_stride,
        d_out_greedy_partials);
  }

  // Zero-Logit-Spill WarpPDA Unfiltered Sampled Masked Online MMA (M = 1..16, 0.000000 KL!)
  // Writes WarpPdaSampleOut[M * partials_stride] directly (NO 4096 cap, NO logit spill!).
  cudaError_t run_fused_masked_sample_m16(
      const LmWeightView&  w,
      const __nv_bfloat16* d_x_bf16,
      int32_t              M,
      const uint8_t*       d_row_needs_mask,
      const uint32_t*      d_valid_cls_masks,
      const int32_t*       d_plan_tokens,
      const uint8_t*       d_token_trans_cls,
      const uint64_t*      d_rng_seed,
      const int32_t*       d_pos0,
      const float*         d_temperature,
      WarpPdaSampleOut*    d_out_sample_partials,
      int32_t              partials_stride,
      cudaStream_t         stream,
      float                output_multiplier = kGlimmerOutputMultiplier,
      float                softcap           = kGlimmerLogitSoftcap,
      const int32_t*       d_row_depth       = nullptr) const {
    if (!initialized || M <= 0 || M > kWarpPdaMaxM || w.K <= 0 || w.K > fused_K ||
        (w.K & 127) != 0 || w.is_sm86_stride4 != 0u || d_out_sample_partials == nullptr ||
        partials_stride <= 0 || partials_stride > 32) {
      return cudaErrorInvalidValue;
    }
    const int32_t num_ctas = std::max<int32_t>(
        1, std::min<int32_t>(max_sample_ctas, (w.n_row_tiles + 3) / 4));
    const float scale_mult = w.scale_2 * output_multiplier;

    cudaError_t err = detail::launch_pdl(
        detail::k_pow2_norm_bf16_to_f16,
        dim3(static_cast<unsigned>(M)), dim3(256), 0, stream,
        d_x_bf16, d_x_norm_f16, d_x_row_scale, M, w.K, d_row_needs_mask);
    if (err != cudaSuccess) return err;

    // Process in 16-row chunks (keeps SMEM <= 42 KiB while supporting full M = 1..64!)
    for (int32_t m0 = 0; m0 < M; m0 += 16) {
      const int32_t mc = std::min<int32_t>(16, M - m0);
      auto dispatch = [&](auto layout_tag) -> cudaError_t {
        constexpr WeightLayout L = decltype(layout_tag)::value;
        if (mc <= 8) {
          return detail::launch_pdl(
              detail::k_warppda_fused_masked_sample_mma_stage1<L, 1>,
              dim3(static_cast<unsigned>(num_ctas)), dim3(128), 0, stream,
              w.q_ptr, w.s_ptr, w.V, w.K, w.n_row_tiles, w.n_k128_tiles, w.n_k256_tiles,
              w.p6_base_off, scale_mult, softcap,
              d_x_norm_f16 + static_cast<size_t>(m0) * static_cast<size_t>(w.K),
              d_x_row_scale + m0, mc,
              d_row_needs_mask + m0, d_valid_cls_masks + static_cast<size_t>(m0) * 8u,
              d_plan_tokens + m0, d_token_trans_cls,
              d_rng_seed, d_pos0, d_temperature,
              d_fused_samp_parts + static_cast<size_t>(m0) * static_cast<size_t>(num_ctas),
              d_row_depth ? (d_row_depth + m0) : nullptr, m0);
        }
        return detail::launch_pdl(
            detail::k_warppda_fused_masked_sample_mma_stage1<L, 2>,
            dim3(static_cast<unsigned>(num_ctas)), dim3(128), 0, stream,
            w.q_ptr, w.s_ptr, w.V, w.K, w.n_row_tiles, w.n_k128_tiles, w.n_k256_tiles,
            w.p6_base_off, scale_mult, softcap,
            d_x_norm_f16 + static_cast<size_t>(m0) * static_cast<size_t>(w.K),
            d_x_row_scale + m0, mc,
            d_row_needs_mask + m0, d_valid_cls_masks + static_cast<size_t>(m0) * 8u,
            d_plan_tokens + m0, d_token_trans_cls,
            d_rng_seed, d_pos0, d_temperature,
            d_fused_samp_parts + static_cast<size_t>(m0) * static_cast<size_t>(num_ctas),
            d_row_depth ? (d_row_depth + m0) : nullptr, m0);
      };
      if (w.layout == WeightLayout::TILED_P6) {
        err = dispatch(std::integral_constant<WeightLayout, WeightLayout::TILED_P6>{});
      } else if (w.layout == WeightLayout::TILED_P8) {
        err = dispatch(std::integral_constant<WeightLayout, WeightLayout::TILED_P8>{});
      } else {
        err = dispatch(std::integral_constant<WeightLayout, WeightLayout::ROW_MAJOR>{});
      }
      if (err != cudaSuccess) return err;
    }

    return detail::launch_pdl(
        detail::k_warppda_fused_sample_reduce_partials,
        dim3(static_cast<unsigned>(M)), dim3(32), 0, stream,
        d_fused_samp_parts, d_row_needs_mask, M, num_ctas, partials_stride,
        d_out_sample_partials);
  }

  // Zero-Logit-Spill WarpPDA Certified Top-64 Filtered Sampled Online MMA (top_k / min_p / top_p, 0.0 KL!)
  //   - Certifies exact filtered support in 1 MMA pass + <5 us Top-64 merge (0B [16,202048] spill!)
  //   - On <0.1% flat-entropy tails where cutoff <= rank-64, invokes exact `fallback_fn(s)` via Cond-IF
  //     (in CUDA Graph / nested WHILE capture) or pinned-flag check (in eager mode).
  template <typename ExactFallbackFn>
  cudaError_t run_fused_masked_filtered_sample_or_fallback(
      const LmWeightView&  w,
      const __nv_bfloat16* d_x_bf16,
      int32_t              M,
      const uint8_t*       d_row_needs_mask,
      const uint32_t*      d_valid_cls_masks,
      const int32_t*       d_plan_tokens,
      const uint8_t*       d_token_trans_cls,
      const uint64_t*      d_rng_seed,
      const int32_t*       d_pos0,
      const float*         d_temperature,
      const float*         d_top_p,
      const float*         d_min_p,
      const int32_t*       d_top_k,
      WarpPdaSampleOut*    d_out_sample_partials,
      int32_t              partials_stride,
      cudaStream_t         stream,
      cudaGraph_t          cond_root_graph_opt,
      ExactFallbackFn&&    exact_fallback_fn,
      float                output_multiplier = kGlimmerOutputMultiplier,
      float                softcap           = kGlimmerLogitSoftcap,
      const int32_t*       d_row_depth       = nullptr) const {
    if (!initialized || M <= 0 || M > kWarpPdaMaxM || w.K <= 0 || w.K > fused_K ||
        (w.K & 127) != 0 || w.is_sm86_stride4 != 0u || d_out_sample_partials == nullptr ||
        partials_stride <= 0 || partials_stride > 32) {
      return cudaErrorInvalidValue;
    }
    const int32_t num_ctas = std::max<int32_t>(
        1, std::min<int32_t>(max_filter_ctas, (w.n_row_tiles + 3) / 4));
    const float scale_mult = w.scale_2 * output_multiplier;

    cudaError_t err = detail::launch_pdl(
        detail::k_pow2_norm_bf16_to_f16,
        dim3(static_cast<unsigned>(M)), dim3(256), 0, stream,
        d_x_bf16, d_x_norm_f16, d_x_row_scale, M, w.K, d_row_needs_mask);
    if (err != cudaSuccess) return err;

    // Process in 16-row chunks (s_wtop[4][16][64] = 32 KiB SMEM, 0 spills across M = 1..64!)
    for (int32_t m0 = 0; m0 < M; m0 += 16) {
      const int32_t mc = std::min<int32_t>(16, M - m0);
      const int32_t reset_uncert = (m0 == 0) ? 1 : 0;
      ValIdx* topk_chunk = d_filter_topk_parts +
          static_cast<size_t>(m0) * static_cast<size_t>(num_ctas) * static_cast<size_t>(kWarpPdaFilterTopK);
      WarpPdaFilterLsePartial* lse_chunk = d_filter_lse_parts +
          static_cast<size_t>(m0) * static_cast<size_t>(num_ctas);

      auto dispatch = [&](auto layout_tag) -> cudaError_t {
        constexpr WeightLayout L = decltype(layout_tag)::value;
        if (mc <= 8) {
          return detail::launch_pdl(
              detail::k_warppda_fused_masked_topk_lse_mma_stage1<L, 1>,
              dim3(static_cast<unsigned>(num_ctas)), dim3(128), 0, stream,
              w.q_ptr, w.s_ptr, w.V, w.K, w.n_row_tiles, w.n_k128_tiles, w.n_k256_tiles,
              w.p6_base_off, scale_mult, softcap,
              d_x_norm_f16 + static_cast<size_t>(m0) * static_cast<size_t>(w.K),
              d_x_row_scale + m0, mc,
              d_row_needs_mask + m0, d_valid_cls_masks + static_cast<size_t>(m0) * 8u,
              d_plan_tokens + m0, d_token_trans_cls,
              d_temperature, topk_chunk, lse_chunk, d_any_uncertified, reset_uncert);
        }
        return detail::launch_pdl(
            detail::k_warppda_fused_masked_topk_lse_mma_stage1<L, 2>,
            dim3(static_cast<unsigned>(num_ctas)), dim3(128), 0, stream,
            w.q_ptr, w.s_ptr, w.V, w.K, w.n_row_tiles, w.n_k128_tiles, w.n_k256_tiles,
            w.p6_base_off, scale_mult, softcap,
            d_x_norm_f16 + static_cast<size_t>(m0) * static_cast<size_t>(w.K),
            d_x_row_scale + m0, mc,
            d_row_needs_mask + m0, d_valid_cls_masks + static_cast<size_t>(m0) * 8u,
            d_plan_tokens + m0, d_token_trans_cls,
            d_temperature, topk_chunk, lse_chunk, d_any_uncertified, reset_uncert);
      };
      if (w.layout == WeightLayout::TILED_P6) {
        err = dispatch(std::integral_constant<WeightLayout, WeightLayout::TILED_P6>{});
      } else if (w.layout == WeightLayout::TILED_P8) {
        err = dispatch(std::integral_constant<WeightLayout, WeightLayout::TILED_P8>{});
      } else {
        err = dispatch(std::integral_constant<WeightLayout, WeightLayout::ROW_MAJOR>{});
      }
      if (err != cudaSuccess) return err;

      err = detail::launch_pdl(
          detail::k_warppda_fused_filter_certify_m16,
          dim3(static_cast<unsigned>(mc)), dim3(256), 0, stream,
          topk_chunk, lse_chunk,
          d_row_needs_mask + m0, d_plan_tokens + m0,
          d_rng_seed, d_pos0, d_temperature, d_top_p, d_min_p, d_top_k,
          mc, num_ctas, partials_stride,
          d_out_sample_partials + static_cast<size_t>(m0) * static_cast<size_t>(partials_stride),
          d_any_uncertified, d_row_depth ? (d_row_depth + m0) : nullptr, m0);
      if (err != cudaSuccess) return err;
    }

#if GLIMMER_LM0KL_HAS_COND_GRAPH
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    const bool is_capturing =
        (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
         cap_st == cudaStreamCaptureStatusActive);
    if (is_capturing && cond_cap_stream != nullptr) {
      cudaGraph_t root_g = cond_root_graph_opt;
      if (root_g == nullptr) {
        unsigned long long cap_id_tmp = 0;
        const cudaGraphNode_t* deps_tmp = nullptr;
        size_t nd_tmp = 0;
        err = detail::stream_get_capture_info_compat(stream, &cap_st, &cap_id_tmp, &root_g, &deps_tmp, &nd_tmp);
        if (err != cudaSuccess || root_g == nullptr) {
          return (err != cudaSuccess) ? err : cudaErrorStreamCaptureInvalidated;
        }
      }
      CondHandle_t h_fb = 0;
      if ((err = cudaGraphConditionalHandleCreate(&h_fb, root_g, 0u, 0u)) != cudaSuccess) return err;
      detail::k_warppda_set_uncertified_cond<<<1u, 32u, 0, stream>>>(d_any_uncertified, h_fb);
      if ((err = cudaGetLastError()) != cudaSuccess) return err;
      return detail::inject_cond_if_node(stream, cond_cap_stream, h_fb, [&](cudaStream_t cs) {
        exact_fallback_fn(cs);
      });
    }
#else
    (void)cond_root_graph_opt;
#endif

    // Non-capturing (eager) stream fallback check (4-byte pinned D2H)
    if ((err = cudaMemcpyAsync(h_uncert_pinned, d_any_uncertified, sizeof(int32_t),
                               cudaMemcpyDeviceToHost, stream)) != cudaSuccess) return err;
    if ((err = cudaStreamSynchronize(stream)) != cudaSuccess) return err;
    if (*h_uncert_pinned != 0) {
      exact_fallback_fn(stream);
      return cudaGetLastError();
    }
    return cudaSuccess;
  }
};

// -----------------------------------------------------------------------------
// Kernel C Handle: Fused Online M=1..64 OmniTrie Argmax/Verify (< 64 KB Partials!)
// -----------------------------------------------------------------------------
struct OnlineVerifyWorkspace {
  ValIdx* d_partials    = nullptr;  // Strictly <= 64 KB (8,192 ValIdx = 65,536 B!)
  __half* d_x_norm_f16  = nullptr;  // [max_M, K] (852 KB at M=64, K=6656; 0 [M, V] allocation!)
  float*  d_x_row_scale = nullptr;  // [max_M]
  int32_t max_M          = 0;
  int32_t K              = 0;
  int32_t sm_count       = 48;
  bool    initialized    = false;

  cudaError_t init(int32_t max_m = kOnlineVerifyMaxM, int32_t hidden = kGlimmerHidden, int32_t sms = 48) {
    destroy();
    max_M    = std::min<int32_t>(max_m, kOnlineVerifyMaxM);
    K        = hidden;
    sm_count = std::max<int32_t>(1, sms);

    cudaError_t err;
    // Strictly cap partial buffer at <= 64 KB (61,440 B for M=64 x 120 tiles!)
    if ((err = cudaMalloc(&d_partials, kOnlineVerifyMaxBytes)) != cudaSuccess) { destroy(); return err; }
    if ((err = cudaMalloc(&d_x_norm_f16, static_cast<size_t>(max_M) * static_cast<size_t>(K) * sizeof(__half))) != cudaSuccess) { destroy(); return err; }
    if ((err = cudaMalloc(&d_x_row_scale, static_cast<size_t>(max_M) * sizeof(float))) != cudaSuccess) { destroy(); return err; }
    initialized = true;
    return cudaSuccess;
  }

  void destroy() {
    auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    freep(d_partials);
    freep(d_x_norm_f16);
    freep(d_x_row_scale);
    initialized = false;
  }

  inline int32_t choose_num_n_tiles(int32_t M, int32_t n_row_tiles) const noexcept {
    // Hard contract: M * num_n_tiles * sizeof(ValIdx) < 64 KB (<= 61,440 B at M=64)
    const int32_t budget_tiles = (kOnlineVerifyMaxBytes - 4096) / (std::max<int32_t>(1, M) * static_cast<int32_t>(sizeof(ValIdx)));
    const int32_t max_work     = std::max<int32_t>(1, (n_row_tiles + 3) / 4);
    const int32_t sm_mult      = (M == 1) ? 4 : 2;
    const int32_t cap          = kOnlineVerifyMaxNTilesCap;
    int32_t want               = sm_count * sm_mult;
    if (want > budget_tiles) want = budget_tiles;
    if (want > cap) want = cap;
    if (want > max_work) want = max_work;
    return std::max<int32_t>(1, want);
  }

  size_t partial_bytes_for_m(int32_t M, int32_t n_row_tiles) const noexcept {
    return static_cast<size_t>(M) * static_cast<size_t>(choose_num_n_tiles(M, n_row_tiles)) * sizeof(ValIdx);
  }

  // Run Zero-Logit-Materialization Fused Online Argmax/Verify for M = 1..64!
  cudaError_t run_greedy_verify(
      const LmWeightView&  w,
      const __nv_bfloat16* d_x_bf16,
      int32_t              M,
      int32_t*             d_out_argmax_tok,       // [M]
      float*               d_out_argmax_val_opt,   // [M] or nullptr
      cudaStream_t         stream,
      float                output_multiplier = kGlimmerOutputMultiplier,
      float                softcap           = kGlimmerLogitSoftcap) {
    if (!initialized || M <= 0 || M > max_M || w.K != K) return cudaErrorInvalidValue;

    const int32_t num_n_tiles = choose_num_n_tiles(M, w.n_row_tiles);
    const float   scale_mult  = w.scale_2 * output_multiplier;

    cudaError_t err = cudaSuccess;

    // M = 1..64: 1-pass power-of-2 row normalization + single-pass Tensor Core MMA online argmax (< 64 KB partials!)
    err = detail::launch_pdl(
        detail::k_pow2_norm_bf16_to_f16,
        dim3(static_cast<unsigned>(M)), dim3(256), 0, stream,
        d_x_bf16, d_x_norm_f16, d_x_row_scale, M, K, static_cast<const uint8_t*>(nullptr));
    if (err != cudaSuccess) return err;

    auto dispatch_mma = [&](auto layout_tag) -> cudaError_t {
      constexpr WeightLayout L = decltype(layout_tag)::value;
      if (M <= 8) {
        return detail::launch_pdl(
            detail::k_fused_online_verify_mma_stage1<L, 1>,
            dim3(static_cast<unsigned>(num_n_tiles)), dim3(128), 0, stream,
            w.q_ptr, w.s_ptr, w.V, w.K, w.n_row_tiles, w.n_k128_tiles, w.n_k256_tiles,
            w.p6_base_off, scale_mult, d_x_norm_f16, d_x_row_scale, M, d_partials);
      } else if (M <= 16) {
        return detail::launch_pdl(
            detail::k_fused_online_verify_mma_stage1<L, 2>,
            dim3(static_cast<unsigned>(num_n_tiles)), dim3(128), 0, stream,
            w.q_ptr, w.s_ptr, w.V, w.K, w.n_row_tiles, w.n_k128_tiles, w.n_k256_tiles,
            w.p6_base_off, scale_mult, d_x_norm_f16, d_x_row_scale, M, d_partials);
      } else if (M <= 32) {
        return detail::launch_pdl(
            detail::k_fused_online_verify_mma_stage1<L, 4>,
            dim3(static_cast<unsigned>(num_n_tiles)), dim3(128), 0, stream,
            w.q_ptr, w.s_ptr, w.V, w.K, w.n_row_tiles, w.n_k128_tiles, w.n_k256_tiles,
            w.p6_base_off, scale_mult, d_x_norm_f16, d_x_row_scale, M, d_partials);
      } else if (M <= 48) {
        return detail::launch_pdl(
            detail::k_fused_online_verify_mma_stage1<L, 6>,
            dim3(static_cast<unsigned>(num_n_tiles)), dim3(128), 0, stream,
            w.q_ptr, w.s_ptr, w.V, w.K, w.n_row_tiles, w.n_k128_tiles, w.n_k256_tiles,
            w.p6_base_off, scale_mult, d_x_norm_f16, d_x_row_scale, M, d_partials);
      }
      return detail::launch_pdl(
          detail::k_fused_online_verify_mma_stage1<L, 8>,
          dim3(static_cast<unsigned>(num_n_tiles)), dim3(128), 0, stream,
          w.q_ptr, w.s_ptr, w.V, w.K, w.n_row_tiles, w.n_k128_tiles, w.n_k256_tiles,
          w.p6_base_off, scale_mult, d_x_norm_f16, d_x_row_scale, M, d_partials);
    };

    if (w.layout == WeightLayout::TILED_P6) {
      err = dispatch_mma(std::integral_constant<WeightLayout, WeightLayout::TILED_P6>{});
    } else if (w.layout == WeightLayout::TILED_P8) {
      err = dispatch_mma(std::integral_constant<WeightLayout, WeightLayout::TILED_P8>{});
    } else {
      err = dispatch_mma(std::integral_constant<WeightLayout, WeightLayout::ROW_MAJOR>{});
    }
    if (err != cudaSuccess) return err;

    return detail::launch_pdl(
        detail::k_argmax_finalize,
        dim3(static_cast<unsigned>(M)), dim3(256), 0, stream,
        d_partials, M, num_n_tiles, softcap, d_out_argmax_tok, d_out_argmax_val_opt);
  }

  // Zero-Logit-Spill Bitmask-Aware Online Argmax for M = 1..16 (eliminates >4,096 FP32 logit spill!)
  cudaError_t run_bitmask_greedy_verify(
      const LmWeightView&  w,
      const __nv_bfloat16* d_x_bf16,
      int32_t              M,
      const uint32_t*      d_valid_bitmask,
      int32_t              bitmask_V,
      int32_t*             d_out_argmax_tok,
      float*               d_out_argmax_val_opt,
      cudaStream_t         stream,
      float                output_multiplier = kGlimmerOutputMultiplier,
      float                softcap           = kGlimmerLogitSoftcap) {
    if (!initialized || M <= 0 || M > kWarpPdaMaxM || M > max_M ||
        w.K != K || w.is_sm86_stride4 != 0u || d_valid_bitmask == nullptr || bitmask_V <= 0) {
      return cudaErrorInvalidValue;
    }
    const int32_t num_n_tiles = choose_num_n_tiles(M, w.n_row_tiles);
    const float   scale_mult  = w.scale_2 * output_multiplier;

    cudaError_t err = detail::launch_pdl(
        detail::k_pow2_norm_bf16_to_f16,
        dim3(static_cast<unsigned>(M)), dim3(256), 0, stream,
        d_x_bf16, d_x_norm_f16, d_x_row_scale, M, K, static_cast<const uint8_t*>(nullptr));
    if (err != cudaSuccess) return err;

    auto dispatch_mma = [&](auto layout_tag) -> cudaError_t {
      constexpr WeightLayout L = decltype(layout_tag)::value;
      if (M <= 8) {
        return detail::launch_pdl(
            detail::k_fused_bitmask_argmax_mma_stage1<L, 1>,
            dim3(static_cast<unsigned>(num_n_tiles)), dim3(128), 0, stream,
            w.q_ptr, w.s_ptr, w.V, w.K, w.n_row_tiles, w.n_k128_tiles, w.n_k256_tiles,
            w.p6_base_off, scale_mult, d_x_norm_f16, d_x_row_scale, M,
            d_valid_bitmask, bitmask_V, d_partials);
      } else if (M <= 16) {
        return detail::launch_pdl(
            detail::k_fused_bitmask_argmax_mma_stage1<L, 2>,
            dim3(static_cast<unsigned>(num_n_tiles)), dim3(128), 0, stream,
            w.q_ptr, w.s_ptr, w.V, w.K, w.n_row_tiles, w.n_k128_tiles, w.n_k256_tiles,
            w.p6_base_off, scale_mult, d_x_norm_f16, d_x_row_scale, M,
            d_valid_bitmask, bitmask_V, d_partials);
      } else if (M <= 32) {
        return detail::launch_pdl(
            detail::k_fused_bitmask_argmax_mma_stage1<L, 4>,
            dim3(static_cast<unsigned>(num_n_tiles)), dim3(128), 0, stream,
            w.q_ptr, w.s_ptr, w.V, w.K, w.n_row_tiles, w.n_k128_tiles, w.n_k256_tiles,
            w.p6_base_off, scale_mult, d_x_norm_f16, d_x_row_scale, M,
            d_valid_bitmask, bitmask_V, d_partials);
      } else if (M <= 48) {
        return detail::launch_pdl(
            detail::k_fused_bitmask_argmax_mma_stage1<L, 6>,
            dim3(static_cast<unsigned>(num_n_tiles)), dim3(128), 0, stream,
            w.q_ptr, w.s_ptr, w.V, w.K, w.n_row_tiles, w.n_k128_tiles, w.n_k256_tiles,
            w.p6_base_off, scale_mult, d_x_norm_f16, d_x_row_scale, M,
            d_valid_bitmask, bitmask_V, d_partials);
      }
      return detail::launch_pdl(
          detail::k_fused_bitmask_argmax_mma_stage1<L, 8>,
          dim3(static_cast<unsigned>(num_n_tiles)), dim3(128), 0, stream,
          w.q_ptr, w.s_ptr, w.V, w.K, w.n_row_tiles, w.n_k128_tiles, w.n_k256_tiles,
          w.p6_base_off, scale_mult, d_x_norm_f16, d_x_row_scale, M,
          d_valid_bitmask, bitmask_V, d_partials);
    };
    if (w.layout == WeightLayout::TILED_P6) {
      err = dispatch_mma(std::integral_constant<WeightLayout, WeightLayout::TILED_P6>{});
    } else if (w.layout == WeightLayout::TILED_P8) {
      err = dispatch_mma(std::integral_constant<WeightLayout, WeightLayout::TILED_P8>{});
    } else {
      err = dispatch_mma(std::integral_constant<WeightLayout, WeightLayout::ROW_MAJOR>{});
    }
    if (err != cudaSuccess) return err;

    return detail::launch_pdl(
        detail::k_argmax_finalize,
        dim3(static_cast<unsigned>(M)), dim3(256), 0, stream,
        d_partials, M, num_n_tiles, softcap, d_out_argmax_tok, d_out_argmax_val_opt);
  }
};
