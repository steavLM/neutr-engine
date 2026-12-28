// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/glimmer/strata_glimmer_nvfp4_tc.cuh (inside namespace glimmer_tc).
// =============================================================================
// Public Compute & Dispatch APIs
// =============================================================================

inline void quantize_bf16_to_nvfp4(
    const __nv_bfloat16* x_bf16,
    int32_t M, int32_t K,
    float static_input_scale,
    Nvfp4ActMatrix dst,
    cudaStream_t stream = nullptr) {
  if (!x_bf16 || !dst.q || !dst.sc || !dst.s2 ||
      M <= 0 || K <= 0 || (K & 15) != 0 || dst.K_pad < K || M > dst.M) return;
  if (static_input_scale > 0.0f) {
    const int32_t total = M * (dst.K_pad >> 4);
    if (total <= 0) return;
    detail::launch_pdl(
        detail::k_quant_act_nvfp4_static<__nv_bfloat16>,
        dim3((total + 255) / 256), dim3(256), 0, stream,
        x_bf16, dst, M, K, static_input_scale);
  } else {
    detail::launch_pdl(
        detail::k_quant_act_nvfp4_dynamic<__nv_bfloat16>,
        dim3(M), dim3(256), 0, stream,
        x_bf16, dst, M, K);
  }
}

inline void quantize_f32_to_nvfp4(
    const float* x_f32,
    int32_t M, int32_t K,
    float static_input_scale,
    Nvfp4ActMatrix dst,
    cudaStream_t stream = nullptr) {
  if (!x_f32 || !dst.q || !dst.sc || !dst.s2 ||
      M <= 0 || K <= 0 || (K & 15) != 0 || dst.K_pad < K || M > dst.M) return;
  if (static_input_scale > 0.0f) {
    const int32_t total = M * (dst.K_pad >> 4);
    if (total <= 0) return;
    detail::launch_pdl(
        detail::k_quant_act_nvfp4_static<float>,
        dim3((total + 255) / 256), dim3(256), 0, stream,
        x_f32, dst, M, K, static_input_scale);
  } else {
    detail::launch_pdl(
        detail::k_quant_act_nvfp4_dynamic<float>,
        dim3(M), dim3(256), 0, stream,
        x_f32, dst, M, K);
  }
}

// W4A4 Native Blackwell m16n8k64 GEMM/GEMV (M=1, M=2..16, M>16)
inline void gemm_nvfp4_w4a4(
    const Nvfp4Matrix& W,
    const Nvfp4ActMatrix& x_nv,
    int32_t M,
    __nv_bfloat16* y_bf16,
    float* y_f32,
    cudaStream_t stream = nullptr,
    float out_scale = 1.0f) {
  if (M <= 0 || W.N <= 0 || W.K <= 0 || W.n_row_tiles <= 0 ||
      !W.q_tiles || !W.s_tiles || !x_nv.q || !x_nv.sc || !x_nv.s2 ||
      (!y_bf16 && !y_f32) || M > x_nv.M) return;
  const bool out_bf16 = (y_bf16 != nullptr);

  auto dispatch = [&](auto p6_tag, auto bf16_tag) {
    constexpr bool P6  = decltype(p6_tag)::value;
    constexpr bool OBF = decltype(bf16_tag)::value;
    if (M == 1 && x_nv.K_pad <= 24576) {
      constexpr int WARPS = 4;
      const int gx = (W.n_row_tiles + WARPS - 1) / WARPS;
      detail::launch_pdl(
          detail::k_nvfp4_w4a4_m1_fast<WARPS, P6, OBF>,
          dim3(gx), dim3(WARPS * 32), 0, stream,
          W.q_tiles, W.s_tiles, W.N, W.n_k128_tiles, W.n_k256_tiles,
          W.seg_desc, W.p6_base_off, x_nv, y_bf16, y_f32, out_scale);
    } else if (M <= 8) {
      constexpr int WARPS = 4;
      const int gx = (W.n_row_tiles + WARPS - 1) / WARPS;
      detail::launch_pdl(
          detail::k_nvfp4_w4a4_mb<1, WARPS, P6, OBF>,
          dim3(gx, 1), dim3(WARPS * 32), 0, stream,
          W.q_tiles, W.s_tiles, W.N, W.n_k128_tiles, W.n_k256_tiles,
          W.seg_desc, W.p6_base_off, x_nv, M, y_bf16, y_f32, out_scale);
    } else if (M <= 16) {
      constexpr int WARPS = 4;
      const int gx = (W.n_row_tiles + WARPS - 1) / WARPS;
      detail::launch_pdl(
          detail::k_nvfp4_w4a4_mb<2, WARPS, P6, OBF>,
          dim3(gx, 1), dim3(WARPS * 32), 0, stream,
          W.q_tiles, W.s_tiles, W.N, W.n_k128_tiles, W.n_k256_tiles,
          W.seg_desc, W.p6_base_off, x_nv, M, y_bf16, y_f32, out_scale);
    } else if (M <= 32) {
      constexpr int WARPS = 4;
      const int gx = (W.n_row_tiles + WARPS - 1) / WARPS;
      detail::launch_pdl(
          detail::k_nvfp4_w4a4_mb<2, WARPS, P6, OBF>,
          dim3(gx, (M + 15) / 16), dim3(WARPS * 32), 0, stream,
          W.q_tiles, W.s_tiles, W.N, W.n_k128_tiles, W.n_k256_tiles,
          W.seg_desc, W.p6_base_off, x_nv, M, y_bf16, y_f32, out_scale);
    } else {
      const int gx = (W.n_row_tiles + 7) / 8;
      const int gy = (M + 127) / 128;
      constexpr size_t smem_b = sizeof(detail::PrefillW4A4Smem<P6>);
      auto kfn = detail::k_nvfp4_w4a4_prefill_128x128_cutlass<P6, OBF>;
      detail::ensure_optin_smem_tc(kfn, static_cast<int>(smem_b), stream);
      detail::launch_pdl(
          kfn, dim3(gy, gx), dim3(256), smem_b, stream,
          W.q_tiles, W.s_tiles, W.N, W.n_k128_tiles, W.n_k256_tiles,
          W.seg_desc, W.p6_base_off, x_nv, M, y_bf16, y_f32, out_scale);
    }
  };

  if (W.is_p6) {
    if (out_bf16) dispatch(std::true_type{}, std::true_type{});
    else          dispatch(std::true_type{}, std::false_type{});
  } else {
    if (out_bf16) dispatch(std::false_type{}, std::true_type{});
    else          dispatch(std::false_type{}, std::false_type{});
  }
}

// Convenience W4A4 wrapper: quantizes BF16 -> NVFP4 into caller scratch then runs W4A4 GEMM
inline void gemm_nvfp4_w4a4_bf16(
    const Nvfp4Matrix& W,
    const __nv_bfloat16* x_bf16,
    int32_t M,
    Nvfp4ActMatrix scratch_nv,
    ActQuantMode qmode,
    __nv_bfloat16* y_bf16,
    float* y_f32,
    cudaStream_t stream = nullptr,
    float out_scale = 1.0f) {
  const float static_s2 = (qmode == ActQuantMode::STATIC_INPUT_SCALE && W.input_scale > 0.0f)
      ? W.input_scale : 0.0f;
  quantize_bf16_to_nvfp4(x_bf16, M, W.K, static_s2, scratch_nv, stream);
  gemm_nvfp4_w4a4(W, scratch_nv, M, y_bf16, y_f32, stream, out_scale);
}

// W4A16 Exact BF16-Activation NVFP4 GEMM/GEMV (M=1..4 SIMT, M=5..16 & M>16 BF16 Tensor Core)
inline void gemm_nvfp4_w4a16_bf16(
    const Nvfp4Matrix& W,
    const __nv_bfloat16* x_bf16,
    int32_t M,
    __nv_bfloat16* y_bf16,
    float* y_f32,
    cudaStream_t stream = nullptr,
    float out_scale = 1.0f) {
  if (M <= 0 || W.N <= 0 || W.K <= 0 || W.n_row_tiles <= 0 ||
      !W.q_tiles || !W.s_tiles || !x_bf16 || (!y_bf16 && !y_f32)) return;
  const bool out_bf16 = (y_bf16 != nullptr);

  auto dispatch = [&](auto p6_tag, auto bf16_tag) {
    constexpr bool P6  = decltype(p6_tag)::value;
    constexpr bool OBF = decltype(bf16_tag)::value;
    if (M <= 4) {
      constexpr int WARPS = 4;
      const int gx = (W.n_row_tiles + WARPS - 1) / WARPS;
      if (M == 1) {
        detail::launch_pdl(
            detail::k_nvfp4_w4a16_simt_bm<1, WARPS, P6, OBF>,
            dim3(gx), dim3(WARPS * 32), 0, stream,
            W.q_tiles, W.s_tiles, W.N, W.K, W.n_k128_tiles, W.n_k256_tiles,
            W.seg_desc, W.p6_base_off, x_bf16, 0, 1, y_bf16, y_f32, out_scale);
      } else if (M == 2) {
        detail::launch_pdl(
            detail::k_nvfp4_w4a16_simt_bm<2, WARPS, P6, OBF>,
            dim3(gx), dim3(WARPS * 32), 0, stream,
            W.q_tiles, W.s_tiles, W.N, W.K, W.n_k128_tiles, W.n_k256_tiles,
            W.seg_desc, W.p6_base_off, x_bf16, 0, 2, y_bf16, y_f32, out_scale);
      } else {
        detail::launch_pdl(
            detail::k_nvfp4_w4a16_simt_bm<4, WARPS, P6, OBF>,
            dim3(gx), dim3(WARPS * 32), 0, stream,
            W.q_tiles, W.s_tiles, W.N, W.K, W.n_k128_tiles, W.n_k256_tiles,
            W.seg_desc, W.p6_base_off, x_bf16, 0, M, y_bf16, y_f32, out_scale);
      }
    } else if (M <= 8) {
      constexpr int WARPS = 4;
      const int gx = (W.n_row_tiles + WARPS - 1) / WARPS;
      auto sm8x = []() -> bool {
        static thread_local int cached_dev = -1;
        static thread_local bool cached_is_sm8x = false;
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return false;
        if (dev != cached_dev) {
          int maj = 0;
          cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
          cached_dev = dev;
          cached_is_sm8x = (maj == 8);
        }
        return cached_is_sm8x;
      };
      auto kfn = sm8x() ? detail::k_nvfp4_w4a16_bf16_mma_mb_cutlass<1, WARPS, P6, OBF>
                        : detail::k_nvfp4_w4a16_bf16_mma_mb<1, WARPS, P6, OBF>;
      detail::launch_pdl(
          kfn,
          dim3(gx, 1), dim3(WARPS * 32), 0, stream,
          W.q_tiles, W.s_tiles, W.N, W.K, W.n_k128_tiles, W.n_k256_tiles,
          W.seg_desc, W.p6_base_off, x_bf16, M, y_bf16, y_f32, out_scale);
    } else if (M <= 16) {
      constexpr int WARPS = 4;
      const int gx = (W.n_row_tiles + WARPS - 1) / WARPS;
      auto sm8x = []() -> bool {
        static thread_local int cached_dev = -1;
        static thread_local bool cached_is_sm8x = false;
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return false;
        if (dev != cached_dev) {
          int maj = 0;
          cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
          cached_dev = dev;
          cached_is_sm8x = (maj == 8);
        }
        return cached_is_sm8x;
      };
      auto kfn = sm8x() ? detail::k_nvfp4_w4a16_bf16_mma_mb_cutlass<2, WARPS, P6, OBF>
                        : detail::k_nvfp4_w4a16_bf16_mma_mb<2, WARPS, P6, OBF>;
      detail::launch_pdl(
          kfn,
          dim3(gx, 1), dim3(WARPS * 32), 0, stream,
          W.q_tiles, W.s_tiles, W.N, W.K, W.n_k128_tiles, W.n_k256_tiles,
          W.seg_desc, W.p6_base_off, x_bf16, M, y_bf16, y_f32, out_scale);
    } else {
      const int gx = (W.n_row_tiles + 7) / 8;
      const int gy = (M + 127) / 128;
      constexpr size_t smem_b = sizeof(detail::PrefillW4A16Smem<P6>);
      auto kfn = detail::k_nvfp4_w4a16_prefill_128x128_cutlass<P6, OBF>;
      detail::ensure_optin_smem_tc(kfn, static_cast<int>(smem_b), stream);
      detail::launch_pdl(
          kfn, dim3(gy, gx), dim3(256), smem_b, stream,
          W.q_tiles, W.s_tiles, W.N, W.K, W.n_k128_tiles, W.n_k256_tiles,
          W.seg_desc, W.p6_base_off, x_bf16, M, y_bf16, y_f32, out_scale);
    }
  };

  if (W.is_p6) {
    if (out_bf16) dispatch(std::true_type{}, std::true_type{});
    else          dispatch(std::true_type{}, std::false_type{});
  } else {
    if (out_bf16) dispatch(std::false_type{}, std::true_type{});
    else          dispatch(std::false_type{}, std::false_type{});
  }
}

// Unified Linear Dispatcher (respects PrecisionMode::W4A16 / W4A4 / MODELOPT_MIXED)
inline void linear_nvfp4(
    const Nvfp4Matrix& W,
    const __nv_bfloat16* x_bf16,
    int32_t M,
    PrecisionMode mode,
    ActQuantMode qmode,
    Nvfp4ActMatrix scratch_nv,
    __nv_bfloat16* y_bf16,
    float* y_f32,
    cudaStream_t stream = nullptr,
    float out_scale = 1.0f) {
  const bool run_w4a4 = (mode == PrecisionMode::W4A4) ||
                        (mode == PrecisionMode::MODELOPT_MIXED && W.is_w4a4_trained != 0u);
  if (run_w4a4) {
    gemm_nvfp4_w4a4_bf16(W, x_bf16, M, scratch_nv, qmode, y_bf16, y_f32, stream, out_scale);
  } else {
    gemm_nvfp4_w4a16_bf16(W, x_bf16, M, y_bf16, y_f32, stream, out_scale);
  }
}

// Fused GateUp + SwiGLU -> NVFP4 (W4A4, zero [M, 19968] BF16 round-trip!)
inline void fused_gate_up_swiglu_w4a4(
    const Nvfp4Matrix& W_gate_up,
    const Nvfp4ActMatrix& x_nv,
    int32_t M,
    float down_input_scale,
    Nvfp4ActMatrix h_nv_out,
    __nv_bfloat16* h_bf16_out = nullptr,
    cudaStream_t stream = nullptr) {
  const bool want_nv = (h_nv_out.q != nullptr && h_nv_out.sc != nullptr && h_nv_out.s2 != nullptr);
  if (M <= 0 || W_gate_up.N <= 0 || W_gate_up.K <= 0 || (W_gate_up.N & 1) != 0 ||
      W_gate_up.n_row_tiles <= 0 || !W_gate_up.q_tiles || !W_gate_up.s_tiles ||
      !x_nv.q || !x_nv.sc || !x_nv.s2 || M > x_nv.M ||
      (!want_nv && h_bf16_out == nullptr) || (want_nv && M > h_nv_out.M)) return;
  if (!want_nv) h_nv_out = Nvfp4ActMatrix{};
  const int32_t inter_N       = W_gate_up.N >> 1;
  const int32_t n_inter_tiles = (inter_N + 15) >> 4;
  if (inter_N <= 0 || n_inter_tiles <= 0) return;

  auto dispatch = [&](auto p6_tag) {
    constexpr bool P6 = decltype(p6_tag)::value;
    if (M == 1 && x_nv.K_pad <= 8192) {
      constexpr int WARPS = 4;
      const int gx = (n_inter_tiles + WARPS - 1) / WARPS;
      detail::launch_pdl(
          detail::k_nvfp4_w4a4_gate_up_swiglu_m1_fast<WARPS, P6>,
          dim3(gx), dim3(WARPS * 32), 0, stream,
          W_gate_up.q_tiles, W_gate_up.s_tiles, inter_N,
          W_gate_up.n_k128_tiles, W_gate_up.n_k256_tiles,
          W_gate_up.seg_desc, W_gate_up.p6_base_off,
          x_nv, down_input_scale, h_nv_out, h_bf16_out);
    } else if (M <= 8) {
      constexpr int WARPS = 4;
      const int gx = (n_inter_tiles + WARPS - 1) / WARPS;
      detail::launch_pdl(
          detail::k_nvfp4_w4a4_gate_up_swiglu_mb<1, WARPS, P6>,
          dim3(gx, 1), dim3(WARPS * 32), 0, stream,
          W_gate_up.q_tiles, W_gate_up.s_tiles, inter_N,
          W_gate_up.n_k128_tiles, W_gate_up.n_k256_tiles,
          W_gate_up.seg_desc, W_gate_up.p6_base_off,
          x_nv, M, down_input_scale, h_nv_out, h_bf16_out);
    } else if (M <= 32) {
      constexpr int WARPS = 4;
      const int gx = (n_inter_tiles + WARPS - 1) / WARPS;
      detail::launch_pdl(
          detail::k_nvfp4_w4a4_gate_up_swiglu_mb<2, WARPS, P6>,
          dim3(gx, (M + 15) / 16), dim3(WARPS * 32), 0, stream,
          W_gate_up.q_tiles, W_gate_up.s_tiles, inter_N,
          W_gate_up.n_k128_tiles, W_gate_up.n_k256_tiles,
          W_gate_up.seg_desc, W_gate_up.p6_base_off,
          x_nv, M, down_input_scale, h_nv_out, h_bf16_out);
    } else {
      const int gx = (n_inter_tiles + 3) / 4;
      const int gy = (M + 127) / 128;
      constexpr size_t smem_b = sizeof(detail::PrefillGateUpSmem<P6>);
      auto kfn = detail::k_nvfp4_w4a4_gate_up_swiglu_prefill_cutlass<P6>;
      detail::ensure_optin_smem_tc(kfn, static_cast<int>(smem_b), stream);
      detail::launch_pdl(
          kfn, dim3(gy, gx), dim3(256), smem_b, stream,
          W_gate_up.q_tiles, W_gate_up.s_tiles, inter_N,
          W_gate_up.n_k128_tiles, W_gate_up.n_k256_tiles,
          W_gate_up.seg_desc, W_gate_up.p6_base_off,
          x_nv, M, down_input_scale, h_nv_out, h_bf16_out);
    }
  };

  if (W_gate_up.is_p6) dispatch(std::true_type{});
  else                 dispatch(std::false_type{});
}

// W4A16 GateUp + SwiGLU helper (requires scratch_gate_up [M, 2*I] BF16)
inline void fused_gate_up_swiglu_w4a16(
    const Nvfp4Matrix& W_gate_up,
    const __nv_bfloat16* x_bf16,
    int32_t M,
    __nv_bfloat16* scratch_gate_up_bf16,
    __nv_bfloat16* h_bf16_out,
    cudaStream_t stream = nullptr) {
  if (M <= 0 || W_gate_up.N <= 0 || W_gate_up.K <= 0 || (W_gate_up.N & 1) != 0 ||
      !W_gate_up.q_tiles || !W_gate_up.s_tiles || !x_bf16 ||
      !scratch_gate_up_bf16 || !h_bf16_out) return;
  const int32_t inter_N = W_gate_up.N >> 1;
  if (inter_N <= 0) return;
  gemm_nvfp4_w4a16_bf16(W_gate_up, x_bf16, M, scratch_gate_up_bf16, nullptr, stream, 1.0f);
  const int64_t total = static_cast<int64_t>(M) * inter_N;
  detail::k_swiglu_bf16_from_gate_up<<<static_cast<uint32_t>((total + 255) / 256), 256, 0, stream>>>(
      scratch_gate_up_bf16, h_bf16_out, M, inter_N);
}

// Fused NVFP4 Embedding Gather -> Raw BF16 (DFlash-2) and/or Unweighted RMSNorm BF16 (Target)
inline void embed_gather_nvfp4(
    const Nvfp4EmbedTable& embed,
    const int32_t* d_token_ids,
    int32_t M,
    __nv_bfloat16* out_raw_bf16,
    __nv_bfloat16* out_norm_bf16,
    float rms_eps = kGlimmerEmbedRmsEps,
    cudaStream_t stream = nullptr) {
  if (M <= 0 || !d_token_ids || (!out_raw_bf16 && !out_norm_bf16)) return;
  const size_t smem = out_norm_bf16 ? (static_cast<size_t>(embed.K) * sizeof(float)) : 0ull;
  detail::k_embed_gather_nvfp4<<<dim3(M), dim3(256), smem, stream>>>(
      embed.q_plane, embed.s_plane, embed.scale_2, embed.V, embed.K,
      d_token_ids, M, out_raw_bf16, out_norm_bf16, rms_eps);
}

// Fused LM-Head (Full V=202,048 OR W2 64K/96K Shortlist) + Optional Softcap + Lock-Free Argmax / Top-K
//   - apply_softcap == true  (default, base model): logit = softcap * tanh(raw_dot * logit_scale / softcap)
//   - apply_softcap == false (DFlash-2 CandidateSelector): raw unscaled, un-softcapped logits = raw_dot
inline void lm_head_nvfp4_bf16(
    const Nvfp4Matrix& W_lm,
    const __nv_bfloat16* hidden_bf16,
    int32_t M,
    float* logits_f32_opt,
    int32_t* argmax_ids_opt,
    float* argmax_vals_opt,
    int32_t* topk_ids_opt,
    float* topk_vals_opt,
    int32_t topk,
    LmHeadWorkspace* ws,
    bool apply_softcap = true,
    float logit_scale = kGlimmerLogitScale,
    float softcap = kGlimmerLogitSoftcap,
    cudaStream_t stream = nullptr) {
  if (M <= 0 || W_lm.N <= 0 || W_lm.K <= 0 || W_lm.n_row_tiles <= 0 ||
      !hidden_bf16 || !W_lm.q_tiles || !W_lm.s_tiles) return;

  constexpr int WARPS      = 4;
  constexpr int WARPS_WIDE = 8;
  const int gx = (W_lm.n_row_tiles + WARPS - 1) / WARPS;
  const int gx_launch = (M > 16) ? ((W_lm.n_row_tiles + WARPS_WIDE - 1) / WARPS_WIDE) : gx;
  if (gx_launch <= 0) return;

  const float eff_softcap    = apply_softcap ? softcap : 0.0f;
  const float eff_scale      = apply_softcap ? logit_scale : 1.0f;
  const float pre_tanh_scale = (eff_softcap > 0.0f) ? (eff_scale / eff_softcap) : eff_scale;
  const bool need_argmax     = (argmax_ids_opt != nullptr || argmax_vals_opt != nullptr);
  const bool need_topk       = (topk > 1 && (topk_ids_opt != nullptr || topk_vals_opt != nullptr));
  uint64_t* d_keys           = (need_argmax && ws && ws->d_argmax_keys && M <= ws->max_M)
                                   ? ws->d_argmax_keys : nullptr;
  uint64_t* d_ptopk          = (need_topk && ws && ws->d_partial_topk &&
                                M <= ws->max_M && gx_launch <= ws->max_grid_x && topk <= ws->max_K)
                                   ? ws->d_partial_topk : nullptr;

  if (d_keys != nullptr) {
    detail::launch_pdl(detail::k_lm_head_init_keys, dim3((M + 31) / 32), dim3(32), 0, stream, d_keys, M);
  }

  auto dispatch = [&](auto p6_tag) {
    constexpr bool P6 = decltype(p6_tag)::value;
    if (M <= 4) {
      if (M == 1) {
        detail::launch_pdl(
            detail::k_lm_head_w4a16_simt<1, WARPS, P6>,
            dim3(gx), dim3(WARPS * 32), 0, stream,
            W_lm.q_tiles, W_lm.s_tiles, W_lm.row_id_map,
            W_lm.N, W_lm.K, W_lm.n_k128_tiles, W_lm.n_k256_tiles,
            W_lm.uniform_scale_2, W_lm.p6_base_off,
            hidden_bf16, 0, 1, pre_tanh_scale, eff_softcap,
            logits_f32_opt, d_keys, d_ptopk, topk);
      } else if (M == 2) {
        detail::launch_pdl(
            detail::k_lm_head_w4a16_simt<2, WARPS, P6>,
            dim3(gx), dim3(WARPS * 32), 0, stream,
            W_lm.q_tiles, W_lm.s_tiles, W_lm.row_id_map,
            W_lm.N, W_lm.K, W_lm.n_k128_tiles, W_lm.n_k256_tiles,
            W_lm.uniform_scale_2, W_lm.p6_base_off,
            hidden_bf16, 0, 2, pre_tanh_scale, eff_softcap,
            logits_f32_opt, d_keys, d_ptopk, topk);
      } else {
        detail::launch_pdl(
            detail::k_lm_head_w4a16_simt<4, WARPS, P6>,
            dim3(gx), dim3(WARPS * 32), 0, stream,
            W_lm.q_tiles, W_lm.s_tiles, W_lm.row_id_map,
            W_lm.N, W_lm.K, W_lm.n_k128_tiles, W_lm.n_k256_tiles,
            W_lm.uniform_scale_2, W_lm.p6_base_off,
            hidden_bf16, 0, M, pre_tanh_scale, eff_softcap,
            logits_f32_opt, d_keys, d_ptopk, topk);
      }
    } else if (M <= 8) {
      detail::launch_pdl(
          detail::k_lm_head_w4a16_bf16_mma<1, WARPS, P6>,
          dim3(gx, 1), dim3(WARPS * 32), 0, stream,
          W_lm.q_tiles, W_lm.s_tiles, W_lm.row_id_map,
          W_lm.N, W_lm.K, W_lm.n_k128_tiles, W_lm.n_k256_tiles,
          W_lm.uniform_scale_2, W_lm.p6_base_off,
          hidden_bf16, M, pre_tanh_scale, eff_softcap,
          logits_f32_opt, d_keys, d_ptopk, topk);
    } else if (M <= 16) {
      detail::launch_pdl(
          detail::k_lm_head_w4a16_bf16_mma<2, WARPS, P6>,
          dim3(gx, 1), dim3(WARPS * 32), 0, stream,
          W_lm.q_tiles, W_lm.s_tiles, W_lm.row_id_map,
          W_lm.N, W_lm.K, W_lm.n_k128_tiles, W_lm.n_k256_tiles,
          W_lm.uniform_scale_2, W_lm.p6_base_off,
          hidden_bf16, M, pre_tanh_scale, eff_softcap,
          logits_f32_opt, d_keys, d_ptopk, topk);
    } else if (M <= 64) {
      detail::launch_pdl(
          detail::k_lm_head_w4a16_bf16_mma_wide<8, WARPS_WIDE, P6>,
          dim3(1, gx_launch), dim3(WARPS_WIDE * 32), 0, stream,
          W_lm.q_tiles, W_lm.s_tiles, W_lm.row_id_map,
          W_lm.N, W_lm.K, W_lm.n_k128_tiles, W_lm.n_k256_tiles,
          W_lm.uniform_scale_2, W_lm.p6_base_off,
          hidden_bf16, M, pre_tanh_scale, eff_softcap,
          logits_f32_opt, d_keys, d_ptopk, topk);
    } else {
      detail::launch_pdl(
          detail::k_lm_head_w4a16_bf16_mma_wide<16, WARPS_WIDE, P6>,
          dim3((M + 127) / 128, gx_launch), dim3(WARPS_WIDE * 32), 0, stream,
          W_lm.q_tiles, W_lm.s_tiles, W_lm.row_id_map,
          W_lm.N, W_lm.K, W_lm.n_k128_tiles, W_lm.n_k256_tiles,
          W_lm.uniform_scale_2, W_lm.p6_base_off,
          hidden_bf16, M, pre_tanh_scale, eff_softcap,
          logits_f32_opt, d_keys, d_ptopk, topk);
    }
  };

  if (W_lm.is_p6) dispatch(std::true_type{});
  else            dispatch(std::false_type{});

  if (d_keys != nullptr) {
    detail::launch_pdl(detail::k_lm_head_unpack_keys, dim3((M + 31) / 32), dim3(32), 0, stream,
                       d_keys, M, argmax_ids_opt, argmax_vals_opt, 0.0f);
  }
  if (d_ptopk != nullptr) {
    detail::k_lm_head_merge_topk<<<dim3(M), dim3(256), 0, stream>>>(
        d_ptopk, M, gx_launch * topk, topk, topk_ids_opt, topk_vals_opt);
  }
}
