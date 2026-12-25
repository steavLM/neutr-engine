// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/glimmer/strata_glimmer_tma_fast.cuh (inside namespace glimmer_tma).
// -----------------------------------------------------------------------------
// 1. W4A4 Persistent / TMA Linear Dispatcher (M=1..64, selectable variant + PDL)
// -----------------------------------------------------------------------------
template <bool USE_PDL = true>
inline void gemm_nvfp4_w4a4_variant(
    const glimmer_tc::Nvfp4Matrix& W,
    const glimmer_tc::Nvfp4ActMatrix& x_nv,
    int32_t M,
    GemmVariant variant,
    __nv_bfloat16* y_bf16,
    float* y_f32,
    cudaStream_t stream = nullptr,
    float out_scale = 1.0f,
    int32_t ctas_override = 0) {
  if (M <= 0 || W.N <= 0 || W.K <= 0 || W.n_row_tiles <= 0 ||
      !W.q_tiles || !W.s_tiles || !x_nv.q || !x_nv.sc || !x_nv.s2 ||
      (!y_bf16 && !y_f32) || M > x_nv.M) return;
  const auto& hw_p = glimmer_hw::glimmer_device_profile();
  if (!hw_p.has_pdl_tma || !hw_p.has_sm12x_fp4_mma) {
    std::fprintf(stderr, "[glimmer_tma] ERROR: gemm_nvfp4_w4a4_variant requires sm_120a/sm_121a (got sm_%d)\n",
                 hw_p.sm_arch_tag);
    return;
  }
  const bool out_bf16 = (y_bf16 != nullptr);

  auto dispatch = [&](auto p6_tag, auto obf_tag) {
    constexpr bool P6  = decltype(p6_tag)::value;
    constexpr bool OBF = decltype(obf_tag)::value;

    if (variant == GemmVariant::VAR_B_TMA) {
      constexpr int C_WARPS = 4;
      const int n_ctas = (ctas_override > 0) ? ctas_override : glimmer_hw::glimmer_device_profile().tma_w4a4_ctas(W.n_row_tiles, M, W.K > 8192);
      auto launch_tma2d = [&](auto nt_tag, auto stg_tag, auto k128pw_tag) {
        constexpr int NT            = decltype(nt_tag)::value;
        constexpr int STAGES        = decltype(stg_tag)::value;
        constexpr int K128_PER_WARP = decltype(k128pw_tag)::value;
        constexpr int M_TILE        = NT * 8;
        constexpr int XQ_ROW_B      = C_WARPS * K128_PER_WARP * 64;
        constexpr int XS_ROW_B      = C_WARPS * K128_PER_WARP * 8;
        constexpr size_t smem_b =
            detail::varB_tma2d_w4a4_smem_bytes<C_WARPS, NT, STAGES, K128_PER_WARP, P6>();
        CUtensorMap tmap_xq{}, tmap_xs{};
        if (!ptx::make_tma2d_u32_desc(&tmap_xq, x_nv.q, static_cast<uint64_t>(M),
                                      static_cast<uint64_t>(x_nv.K_pad >> 1), M_TILE, XQ_ROW_B) ||
            !ptx::make_tma2d_u32_desc(&tmap_xs, x_nv.sc, static_cast<uint64_t>(M),
                                      static_cast<uint64_t>(x_nv.K_pad >> 4), M_TILE, XS_ROW_B)) {
          glimmer_tc::gemm_nvfp4_w4a4(W, x_nv, M, y_bf16, y_f32, stream, out_scale);
          return;
        }
        auto kfn = detail::k_varB_tma2d_w4a4_mb<C_WARPS, NT, P6, OBF, USE_PDL, STAGES, K128_PER_WARP>;
        if (ensure_optin_smem(kfn, static_cast<int>(smem_b)) != cudaSuccess) {
          glimmer_tc::gemm_nvfp4_w4a4(W, x_nv, M, y_bf16, y_f32, stream, out_scale);
          return;
        }
        ptx::launch_maybe_pdl<USE_PDL>(
            kfn, dim3(n_ctas), dim3((C_WARPS + 1) * 32), smem_b, stream,
            W.q_tiles, W.s_tiles, tmap_xq, tmap_xs,
            W.N, W.n_row_tiles, W.n_k128_tiles, W.n_k256_tiles,
            W.seg_desc, W.p6_base_off, x_nv.s2, M, y_bf16, y_f32, out_scale);
      };

      if (M == 1 && x_nv.K_pad <= 24576) {
        ptx::launch_maybe_pdl<USE_PDL>(
            detail::k_varB_tma_w4a4_m1<C_WARPS, P6, OBF, USE_PDL>,
            dim3(n_ctas), dim3((C_WARPS + 1) * 32), 0, stream,
            W.q_tiles, W.s_tiles, W.N, W.n_row_tiles, W.n_k128_tiles, W.n_k256_tiles,
            W.seg_desc, W.p6_base_off, x_nv, y_bf16, y_f32, out_scale);
      } else if (M <= 16) {
        launch_tma2d(std::integral_constant<int, 2>{},
                     std::integral_constant<int, 3>{},
                     std::integral_constant<int, 2>{});
      } else if (M <= 32) {
        // NT=4, STAGES=3, K128_PER_WARP=1 -> 47.4 KiB <= 48 KiB (2 CTAs/SM + FULL PDL!)
        launch_tma2d(std::integral_constant<int, 4>{},
                     std::integral_constant<int, 3>{},
                     std::integral_constant<int, 1>{});
      } else if (M <= 64) {
        // NT=8, STAGES=2, K128_PER_WARP=1 -> 58.4 KiB <= 99 KiB opt-in!
        launch_tma2d(std::integral_constant<int, 8>{},
                     std::integral_constant<int, 2>{},
                     std::integral_constant<int, 1>{});
      } else {
        glimmer_tc::gemm_nvfp4_w4a4(W, x_nv, M, y_bf16, y_f32, stream, out_scale);
      }
      return;
    }

    auto dispatch_v8 = [&](auto v8_tag) {
      constexpr bool USE_V8 = decltype(v8_tag)::value;
      if (M == 1 && x_nv.K_pad <= 24576) {
        if (W.n_k256_tiles >= 48) {
          // Down [6656, 19968]: n_k256 = 78 = 6 * 13 exact!
          constexpr int WARPS = 6;
          const int n_ctas = (ctas_override > 0) ? ctas_override : glimmer_hw::glimmer_device_profile().persistent_ctas(2, W.n_row_tiles);
          ptx::launch_maybe_pdl<USE_PDL>(
              detail::k_varA_w4a4_m1_splitk<WARPS, P6, USE_V8, OBF, USE_PDL>,
              dim3(n_ctas), dim3(WARPS * 32), 0, stream,
              W.q_tiles, W.s_tiles, W.N, W.n_row_tiles, W.n_k128_tiles, W.n_k256_tiles,
              W.seg_desc, W.p6_base_off, x_nv, y_bf16, y_f32, out_scale);
        } else {
          constexpr int WARPS = 4;
          const int n_ctas = (ctas_override > 0) ? ctas_override : glimmer_hw::glimmer_device_profile().persistent_ctas(2, W.n_row_tiles);
          ptx::launch_maybe_pdl<USE_PDL>(
              detail::k_varA_w4a4_m1_splitk<WARPS, P6, USE_V8, OBF, USE_PDL>,
              dim3(n_ctas), dim3(WARPS * 32), 0, stream,
              W.q_tiles, W.s_tiles, W.N, W.n_row_tiles, W.n_k128_tiles, W.n_k256_tiles,
              W.seg_desc, W.p6_base_off, x_nv, y_bf16, y_f32, out_scale);
        }
      } else if (M <= 16 && W.n_k128_tiles <= 56) {
        // Resident K-major SMEM (QKVGate K=6656, O K=4096): ZERO K-loop barriers!
        constexpr int NT = 2;
        const int n_k64 = W.n_k128_tiles << 1;
        const size_t smem_b =
            static_cast<size_t>(n_k64) * NT * (32 * sizeof(uint2) + 8 * sizeof(uint32_t)) +
            2 * 3 * NT * 32 * sizeof(float4) + 64;
        const int n_ctas = (ctas_override > 0) ? ctas_override : glimmer_hw::glimmer_device_profile().persistent_ctas(1, W.n_row_tiles);
        auto kfn = detail::k_varA_w4a4_mb_resident<NT, P6, USE_V8, OBF, USE_PDL>;
        ensure_optin_smem(kfn, static_cast<int>(smem_b));
        ptx::launch_maybe_pdl<USE_PDL>(
            kfn, dim3(n_ctas), dim3(256), smem_b, stream,
            W.q_tiles, W.s_tiles, W.N, W.n_row_tiles, W.n_k128_tiles, W.n_k256_tiles,
            W.seg_desc, W.p6_base_off, x_nv, M, y_bf16, y_f32, out_scale);
      } else if (M <= 16) {
        // Streamed double-buffered cp.async.cg + Split-K=6 (Down K=19968 = 13 * 1536 EXACT!)
        constexpr int NT    = 2;
        constexpr int WARPS = 6;
        const int n_ctas = (ctas_override > 0) ? ctas_override : glimmer_hw::glimmer_device_profile().tma_w4a4_ctas(W.n_row_tiles, M, W.K > 8192);
        ptx::launch_maybe_pdl<USE_PDL>(
            detail::k_varA_w4a4_mb_stream<NT, WARPS, P6, USE_V8, OBF, USE_PDL>,
            dim3(n_ctas), dim3(WARPS * 32), 0, stream,
            W.q_tiles, W.s_tiles, W.N, W.n_row_tiles, W.n_k128_tiles, W.n_k256_tiles,
            W.seg_desc, W.p6_base_off, x_nv, M, y_bf16, y_f32, out_scale);
      } else {
        glimmer_tc::gemm_nvfp4_w4a4(W, x_nv, M, y_bf16, y_f32, stream, out_scale);
      }
    };

    if (variant == GemmVariant::VAR_A_V8) dispatch_v8(std::true_type{});
    else                                  dispatch_v8(std::false_type{});
  };

  if (W.is_p6) {
    if (out_bf16) dispatch(std::true_type{}, std::true_type{});
    else          dispatch(std::true_type{}, std::false_type{});
  } else {
    if (out_bf16) dispatch(std::false_type{}, std::true_type{});
    else          dispatch(std::false_type{}, std::false_type{});
  }
}

// -----------------------------------------------------------------------------
// 2. Variant C: 48-SM Persistent Fused GateUp + SwiGLU -> NVFP4 Dispatcher
// -----------------------------------------------------------------------------
template <bool USE_PDL = true>
inline void fused_gate_up_swiglu_fast(
    const glimmer_tc::Nvfp4Matrix& W_gate_up,
    const glimmer_tc::Nvfp4ActMatrix& x_nv,
    int32_t M,
    float down_input_scale,
    glimmer_tc::Nvfp4ActMatrix h_nv_out,
    __nv_bfloat16* h_bf16_out = nullptr,
    cudaStream_t stream = nullptr,
    bool use_v8 = true,
    int32_t ctas_override = 0) {
  const bool want_nv = (h_nv_out.q != nullptr && h_nv_out.sc != nullptr && h_nv_out.s2 != nullptr);
  if (M <= 0 || W_gate_up.N <= 0 || W_gate_up.K <= 0 || (W_gate_up.N & 1) != 0 ||
      W_gate_up.n_row_tiles <= 0 || !W_gate_up.q_tiles || !W_gate_up.s_tiles ||
      !x_nv.q || !x_nv.sc || !x_nv.s2 || M > x_nv.M ||
      (!want_nv && h_bf16_out == nullptr) || (want_nv && M > h_nv_out.M)) return;
  const auto& hw_p = glimmer_hw::glimmer_device_profile();
  if (!hw_p.has_pdl_tma || !hw_p.has_sm12x_fp4_mma) {
    std::fprintf(stderr, "[glimmer_tma] ERROR: fused_gate_up_swiglu_fast requires sm_120a/sm_121a (got sm_%d)\n",
                 hw_p.sm_arch_tag);
    return;
  }
  if (!want_nv) h_nv_out = glimmer_tc::Nvfp4ActMatrix{};
  const int32_t inter_N = W_gate_up.N >> 1;
  if (inter_N <= 0) return;

  auto dispatch = [&](auto p6_tag, auto v8_tag) {
    constexpr bool P6     = decltype(p6_tag)::value;
    constexpr bool USE_V8 = decltype(v8_tag)::value;
    if (M == 1 && x_nv.K_pad <= 8192) {
      constexpr int WARPS = 4;
      const int n_ctas = (ctas_override > 0) ? ctas_override : glimmer_hw::glimmer_device_profile().persistent_ctas(2, (inter_N + 15) >> 4);
      ptx::launch_maybe_pdl<USE_PDL>(
          detail::k_varC_gate_up_swiglu_m1<WARPS, P6, USE_V8, USE_PDL>,
          dim3(n_ctas), dim3(WARPS * 32), 0, stream,
          W_gate_up.q_tiles, W_gate_up.s_tiles, inter_N,
          W_gate_up.n_k128_tiles, W_gate_up.n_k256_tiles,
          W_gate_up.seg_desc, W_gate_up.p6_base_off,
          x_nv, down_input_scale, h_nv_out, h_bf16_out);
    } else if (M <= 16 && W_gate_up.n_k128_tiles <= 56) {
      constexpr int NT = 2;
      const int n_k64 = W_gate_up.n_k128_tiles << 1;
      const size_t smem_b =
          static_cast<size_t>(n_k64) * NT * (32 * sizeof(uint2) + 8 * sizeof(uint32_t)) +
          2 * 2 * 3 * NT * 32 * sizeof(float4) + 64;
      const int n_ctas = (ctas_override > 0) ? ctas_override : glimmer_hw::glimmer_device_profile().persistent_ctas(1, (inter_N + 15) >> 4);
      auto kfn = detail::k_varC_gate_up_swiglu_persist<NT, P6, USE_V8, USE_PDL>;
      ensure_optin_smem(kfn, static_cast<int>(smem_b));
      ptx::launch_maybe_pdl<USE_PDL>(
          kfn, dim3(n_ctas), dim3(256), smem_b, stream,
          W_gate_up.q_tiles, W_gate_up.s_tiles, inter_N,
          W_gate_up.n_k128_tiles, W_gate_up.n_k256_tiles,
          W_gate_up.seg_desc, W_gate_up.p6_base_off,
          x_nv, M, down_input_scale, h_nv_out, h_bf16_out);
    } else {
      glimmer_tc::fused_gate_up_swiglu_w4a4(
          W_gate_up, x_nv, M, down_input_scale, h_nv_out, h_bf16_out, stream);
    }
  };

  if (W_gate_up.is_p6) {
    if (use_v8) dispatch(std::true_type{}, std::true_type{});
    else        dispatch(std::true_type{}, std::false_type{});
  } else {
    if (use_v8) dispatch(std::false_type{}, std::true_type{});
    else        dispatch(std::false_type{}, std::false_type{});
  }
}

// -----------------------------------------------------------------------------
// 3. Persistent 48-SM W4A16 Dispatcher (QKVGate [8704,6656] & O [6656,4096])
//    Optional pre_x_f16 != nullptr skips k_bf16_to_f16_clamped!
// -----------------------------------------------------------------------------
template <bool USE_PDL = true>
inline void gemm_nvfp4_w4a16_fast(
    const glimmer_tc::Nvfp4Matrix& W,
    const __nv_bfloat16* x_bf16,
    int32_t M,
    W4A16Workspace* ws,
    __nv_bfloat16* y_bf16,
    float* y_f32,
    cudaStream_t stream = nullptr,
    float out_scale = 1.0f,
    int32_t ctas_override = 0,
    const __half* pre_x_f16 = nullptr) {
  if (M <= 0 || W.N <= 0 || W.K <= 0 || W.n_row_tiles <= 0 ||
      !W.q_tiles || !W.s_tiles || (!y_bf16 && !y_f32)) return;
  const int64_t need_elems = static_cast<int64_t>(M) * W.K;
  const bool has_ws_f16 = (ws != nullptr && ws->d_x_f16 != nullptr && ws->cap_elems >= need_elems &&
                           x_bf16 != nullptr && (need_elems >> 3) > 0 && (W.K & 7) == 0);
  if (M <= 4 || M > 16 || (pre_x_f16 == nullptr && !has_ws_f16)) {
    glimmer_tc::gemm_nvfp4_w4a16_bf16(W, x_bf16, M, y_bf16, y_f32, stream, out_scale);
    return;
  }
  const __half* x_f16_ptr = pre_x_f16;
  if (x_f16_ptr == nullptr) {
    const int64_t n_u4 = need_elems >> 3;
    ptx::launch_maybe_pdl<USE_PDL>(
        detail::k_bf16_to_f16_clamped_pdl<USE_PDL>,
        dim3(static_cast<uint32_t>((n_u4 + 255) / 256)), dim3(256), 0, stream,
        x_bf16, ws->d_x_f16, n_u4);
    x_f16_ptr = ws->d_x_f16;
  }

  const bool out_bf16 = (y_bf16 != nullptr);
  auto dispatch = [&](auto p6_tag, auto obf_tag) {
    constexpr bool P6  = decltype(p6_tag)::value;
    constexpr bool OBF = decltype(obf_tag)::value;
    constexpr int NT    = 2;
    constexpr int WARPS = 8;
    const int n_rg_groups = (W.n_row_tiles + WARPS - 1) / WARPS;
    const int n_ctas = (ctas_override > 0) ? ctas_override : glimmer_hw::glimmer_device_profile().persistent_ctas(1, n_rg_groups);
    ptx::launch_maybe_pdl<USE_PDL>(
        detail::k_persist_w4a16_mma_mb<NT, WARPS, P6, OBF, USE_PDL>,
        dim3(n_ctas), dim3(WARPS * 32), 0, stream,
        W.q_tiles, W.s_tiles, W.N, W.n_row_tiles, W.K, W.n_k128_tiles, W.n_k256_tiles,
        W.seg_desc, W.p6_base_off, x_f16_ptr, M, y_bf16, y_f32, out_scale);
  };

  if (W.is_p6) {
    if (out_bf16) dispatch(std::true_type{}, std::true_type{});
    else          dispatch(std::true_type{}, std::false_type{});
  } else {
    if (out_bf16) dispatch(std::false_type{}, std::true_type{});
    else          dispatch(std::false_type{}, std::false_type{});
  }
}

// -----------------------------------------------------------------------------
// 4. Persistent 48-SM LM-Head Dispatcher (Full 202K / 96K / 64K, M=1 & M=16)
//    48 global atomicMaxes vs 3,157; ZERO K-loop barriers at M=1; P1-3 fixed!
// -----------------------------------------------------------------------------
template <bool USE_PDL = true>
inline void lm_head_nvfp4_fast(
    const glimmer_tc::Nvfp4Matrix& W_lm,
    const __nv_bfloat16* hidden_bf16,
    int32_t M,
    W4A16Workspace* f16_ws,
    float* logits_f32_opt,
    int32_t* argmax_ids_opt,
    float* argmax_vals_opt,
    glimmer_tc::LmHeadWorkspace* lm_ws,
    bool apply_softcap = true,
    float logit_scale = glimmer_tc::kGlimmerLogitScale,
    float softcap = glimmer_tc::kGlimmerLogitSoftcap,
    cudaStream_t stream = nullptr,
    int32_t ctas_override = 0,
    const __half* pre_x_f16 = nullptr) {
  if (M <= 0 || W_lm.N <= 0 || W_lm.K <= 0 || W_lm.n_row_tiles <= 0 ||
      !W_lm.q_tiles || !W_lm.s_tiles || (!hidden_bf16 && !pre_x_f16)) return;
  // Ampere/Ada (sm_86 / sm_89): bypass TMA/mbarrier (cc >= 9.0) and execute peak sm_8x W4A16.
  if (!glimmer_hw::glimmer_device_profile().has_pdl_tma) {
    if ((W_lm.K & 7) == 0 && (hidden_bf16 != nullptr || pre_x_f16 != nullptr)) {
      const float eff_softcap_s    = apply_softcap ? softcap : 0.0f;
      const float eff_scale_s      = apply_softcap ? logit_scale : 1.0f;
      const float pre_tanh_scale_s = (eff_softcap_s > 0.0f) ? (eff_scale_s / eff_softcap_s) : eff_scale_s;
      const bool need_argmax_s     = (argmax_ids_opt != nullptr || argmax_vals_opt != nullptr);
      uint64_t* d_keys_s           = (need_argmax_s && lm_ws && lm_ws->d_argmax_keys && M <= lm_ws->max_M)
                                         ? lm_ws->d_argmax_keys : nullptr;
      if (d_keys_s != nullptr) {
        glimmer_tc::detail::k_lm_head_init_keys<<<dim3((M + 31) / 32), dim3(32), 0, stream>>>(d_keys_s, M);
      }
      glimmer_sm8x::dispatch_w4a16_peak<true>(
          W_lm, hidden_bf16, pre_x_f16, M, 0, W_lm.n_row_tiles, pre_tanh_scale_s, eff_softcap_s,
          nullptr, logits_f32_opt, d_keys_s, 1.0f, stream);
      if (d_keys_s != nullptr) {
        glimmer_tc::detail::k_lm_head_unpack_keys<<<dim3((M + 31) / 32), dim3(32), 0, stream>>>(
            d_keys_s, M, argmax_ids_opt, argmax_vals_opt, 0.0f);
      }
      return;
    }
    if (hidden_bf16 != nullptr) {
      glimmer_tc::lm_head_nvfp4_bf16(
          W_lm, hidden_bf16, M, logits_f32_opt, argmax_ids_opt, argmax_vals_opt,
          nullptr, nullptr, 1, lm_ws, apply_softcap, logit_scale, softcap, stream);
    }
    return;
  }

  const bool can_m1 = (M == 1 && W_lm.K <= 8192 && hidden_bf16 != nullptr);
  const int64_t need_elems = static_cast<int64_t>(M) * W_lm.K;
  const bool has_ws_f16 = (f16_ws != nullptr && f16_ws->d_x_f16 != nullptr && f16_ws->cap_elems >= need_elems &&
                           hidden_bf16 != nullptr && (need_elems >> 3) > 0 && (W_lm.K & 7) == 0);
  const bool can_mb = (!can_m1 && M <= 16 && (pre_x_f16 != nullptr || has_ws_f16));

  // Audit #2 P1-3 fix: fallback directly BEFORE launching init/unpack keys!
  if (!can_m1 && !can_mb) {
    glimmer_tc::lm_head_nvfp4_bf16(
        W_lm, hidden_bf16, M, logits_f32_opt, argmax_ids_opt, argmax_vals_opt,
        nullptr, nullptr, 1, lm_ws, apply_softcap, logit_scale, softcap, stream);
    return;
  }

  const float eff_softcap    = apply_softcap ? softcap : 0.0f;
  const float eff_scale      = apply_softcap ? logit_scale : 1.0f;
  const float pre_tanh_scale = (eff_softcap > 0.0f) ? (eff_scale / eff_softcap) : eff_scale;
  const bool need_argmax     = (argmax_ids_opt != nullptr || argmax_vals_opt != nullptr);
  uint64_t* d_keys           = (need_argmax && lm_ws && lm_ws->d_argmax_keys && M <= lm_ws->max_M)
                                   ? lm_ws->d_argmax_keys : nullptr;
  // W10-P1-6 / Cross-Review Sibling #5: Apply softcap BEFORE packing argmax keys for exact
  // post-tanh tie-breaking parity with reference `nvfp4_tc.cuh` and `lmhead_argmax_fused.cuh`!
  const float kernel_softcap   = eff_softcap;
  const float deferred_softcap = 0.0f;

  if (d_keys != nullptr) {
    ptx::launch_maybe_pdl<USE_PDL>(
        glimmer_tc::detail::k_lm_head_init_keys,
        dim3((M + 31) / 32), dim3(32), 0, stream, d_keys, M);
  }

  const __half* x_f16_ptr = pre_x_f16;
  if (can_mb && x_f16_ptr == nullptr) {
    const int64_t n_u4 = need_elems >> 3;
    ptx::launch_maybe_pdl<USE_PDL>(
        detail::k_bf16_to_f16_clamped_pdl<USE_PDL>,
        dim3(static_cast<uint32_t>((n_u4 + 255) / 256)), dim3(256), 0, stream,
        hidden_bf16, f16_ws->d_x_f16, n_u4);
    x_f16_ptr = f16_ws->d_x_f16;
  }

  auto dispatch = [&](auto p6_tag) {
    constexpr bool P6 = decltype(p6_tag)::value;
    constexpr int WARPS = 8;
    const int n_ctas = (ctas_override > 0) ? ctas_override : glimmer_hw::glimmer_device_profile().persistent_ctas(1, (W_lm.n_row_tiles + WARPS - 1) / WARPS);
    if (can_m1) {
      ptx::launch_maybe_pdl<USE_PDL>(
          detail::k_persist_lm_head_m1<WARPS, P6, USE_PDL>,
          dim3(n_ctas), dim3(WARPS * 32), 0, stream,
          W_lm.q_tiles, W_lm.s_tiles, W_lm.row_id_map,
          W_lm.N, W_lm.n_row_tiles, W_lm.K, W_lm.n_k128_tiles, W_lm.n_k256_tiles,
          W_lm.uniform_scale_2, W_lm.p6_base_off, hidden_bf16,
          pre_tanh_scale, kernel_softcap, logits_f32_opt, d_keys);
    } else {
      constexpr int NT = 2;
      ptx::launch_maybe_pdl<USE_PDL>(
          detail::k_persist_lm_head_mma_mb<NT, WARPS, P6, USE_PDL>,
          dim3(n_ctas), dim3(WARPS * 32), 0, stream,
          W_lm.q_tiles, W_lm.s_tiles, W_lm.row_id_map,
          W_lm.N, W_lm.n_row_tiles, W_lm.K, W_lm.n_k128_tiles, W_lm.n_k256_tiles,
          W_lm.uniform_scale_2, W_lm.p6_base_off, x_f16_ptr, M,
          pre_tanh_scale, kernel_softcap, logits_f32_opt, d_keys);
    }
  };

  if (W_lm.is_p6) dispatch(std::true_type{});
  else            dispatch(std::false_type{});

  if (d_keys != nullptr) {
    ptx::launch_maybe_pdl<USE_PDL>(
        glimmer_tc::detail::k_lm_head_unpack_keys,
        dim3((M + 31) / 32), dim3(32), 0, stream,
        d_keys, M, argmax_ids_opt, argmax_vals_opt, deferred_softcap);
  }
}


// -----------------------------------------------------------------------------
// 2b. Variant C-TMA: Warp-Specialized TMA Fused GateUp -> SwiGLU -> NVFP4 (M=1..64)
//     (<= 48 KiB SMEM for M<=32 -> full PDL co-residency with Down!)
// -----------------------------------------------------------------------------
template <bool USE_PDL = true>
inline void fused_gate_up_swiglu_tma(
    const glimmer_tc::Nvfp4Matrix& W_gate_up,
    const glimmer_tc::Nvfp4ActMatrix& x_nv,
    int32_t M,
    float down_input_scale,
    glimmer_tc::Nvfp4ActMatrix h_nv_out,
    __nv_bfloat16* h_bf16_out = nullptr,
    cudaStream_t stream = nullptr,
    int32_t ctas_override = 0,
    float* ksplit_partials = nullptr,
    size_t ksplit_partials_floats = 0,
    uint32_t* ksplit_arr = nullptr) {
  const bool want_nv = (h_nv_out.q != nullptr && h_nv_out.sc != nullptr && h_nv_out.s2 != nullptr);
  if (M <= 0 || W_gate_up.N <= 0 || W_gate_up.K <= 0 || (W_gate_up.N & 1) != 0 ||
      W_gate_up.n_row_tiles <= 0 || !W_gate_up.q_tiles || !W_gate_up.s_tiles ||
      !x_nv.q || !x_nv.sc || !x_nv.s2 || M > x_nv.M ||
      (!want_nv && h_bf16_out == nullptr) || (want_nv && M > h_nv_out.M)) return;
  const auto& hw_p = glimmer_hw::glimmer_device_profile();
  if (!hw_p.has_pdl_tma || !hw_p.has_sm12x_fp4_mma) {
    std::fprintf(stderr, "[glimmer_tma] ERROR: fused_gate_up_swiglu_fast requires sm_120a/sm_121a (got sm_%d)\n",
                 hw_p.sm_arch_tag);
    return;
  }
  if (!want_nv) h_nv_out = glimmer_tc::Nvfp4ActMatrix{};
  const int32_t inter_N = W_gate_up.N >> 1;
  if (inter_N <= 0) return;
  const int32_t n_inter_tiles = (inter_N + 15) >> 4;
  const bool is_high_sm_12x =
      hw_p.has_sm12x_fp4_mma && hw_p.num_sms > 64 && hw_p.smem_per_sm_bytes >= (196ULL << 10);
  static const bool env_gu_m1_s4 = []() {
    const char* ev = std::getenv("NEUTR_TMA_GATEUP_M1_S4");
    return !(ev != nullptr && ev[0] == '0' && ev[1] == '\0');
  }();
  // Default 0 until proven faster than 1 on RTX 5090; safe across M=1..16 (even k_mid >= 4).
  static const bool env_gu_ksplit = []() {
    const char* ev = std::getenv("NEUTR_TMA_GATEUP_KSPLIT");
    return (ev != nullptr && std::atoi(ev) != 0);
  }();
  static const bool env_gu_fused_ks2 = []() {
    const char* ev = std::getenv("NEUTR_5090_GU_FUSED_KS2");
    return (ev != nullptr && std::atoi(ev) != 0);
  }();
  const bool use_ksplit =
      env_gu_ksplit && is_high_sm_12x && (M >= 1 && M <= 16) &&
      (ksplit_partials != nullptr) &&
      (ksplit_partials_floats >= static_cast<size_t>(4) * static_cast<size_t>(M) * static_cast<size_t>(inter_N)) &&
      (W_gate_up.n_k128_tiles >= 8) && ((W_gate_up.n_k128_tiles & 1) == 0) &&
      (W_gate_up.n_k256_tiles == ((W_gate_up.n_k128_tiles + 1) >> 1)) &&
      ((inter_N & 15) == 0) && (!want_nv || h_nv_out.K_pad >= inter_N);
  const bool use_fused_ks2 =
      use_ksplit && env_gu_fused_ks2 && (hw_p.sm_arch_tag == 120) && (M == 1) &&
      (ksplit_arr != nullptr) && (n_inter_tiles <= detail::kMaxGuFusedKs2Tiles);
  const int32_t n_work = use_ksplit ? (n_inter_tiles * 2) : n_inter_tiles;
  const int n_ctas = (ctas_override > 0) ? ctas_override : hw_p.tma_gateup_ctas(n_work, M);
  const bool is_gb10_121 =
      hw_p.has_sm12x_fp4_mma && hw_p.sm_arch_tag == 121 && hw_p.num_sms >= 48 && hw_p.num_sms <= 64;
  // STAGES=4 static SMEM = 41,024 B (40.06 KiB P6) / 42,048 B (41.06 KiB P8): 2x <= 82.13 KiB <= 100 KiB SMEM/SM!
  const bool use_m1_s4 = (is_high_sm_12x || is_gb10_121) && env_gu_m1_s4;

  auto dispatch = [&](auto p6_tag) {
    constexpr bool P6 = decltype(p6_tag)::value;
    auto launch_mb = [&](auto nt_tag, auto stg_tag, auto ks_tag) {
      constexpr int NT     = decltype(nt_tag)::value;
      constexpr int STAGES = decltype(stg_tag)::value;
      constexpr bool KS    = decltype(ks_tag)::value;
      constexpr int M_TILE = NT * 8;
      constexpr size_t smem_b = detail::varC_tma_gate_up_smem_bytes<NT, STAGES, P6>();
      CUtensorMap tmap_xq{}, tmap_xs{};
      if (!ptx::make_tma2d_u32_desc(&tmap_xq, x_nv.q, static_cast<uint64_t>(M),
                                    static_cast<uint64_t>(x_nv.K_pad >> 1), M_TILE, 256u) ||
          !ptx::make_tma2d_u32_desc(&tmap_xs, x_nv.sc, static_cast<uint64_t>(M),
                                    static_cast<uint64_t>(x_nv.K_pad >> 4), M_TILE, 32u)) {
        glimmer_tc::fused_gate_up_swiglu_w4a4(
            W_gate_up, x_nv, M, down_input_scale, h_nv_out, h_bf16_out, stream);
        return;
      }
      auto kfn = detail::k_varC_tma_gate_up_swiglu_mb<NT, P6, USE_PDL, STAGES, KS>;
      if (ensure_optin_smem(kfn, static_cast<int>(smem_b)) != cudaSuccess) {
        glimmer_tc::fused_gate_up_swiglu_w4a4(
            W_gate_up, x_nv, M, down_input_scale, h_nv_out, h_bf16_out, stream);
        return;
      }
      ptx::launch_maybe_pdl<USE_PDL>(
          kfn, dim3(n_ctas), dim3(160), smem_b, stream,
          W_gate_up.q_tiles, W_gate_up.s_tiles, tmap_xq, tmap_xs, inter_N,
          W_gate_up.n_k128_tiles, W_gate_up.n_k256_tiles,
          W_gate_up.seg_desc, W_gate_up.p6_base_off,
          x_nv.s2, M, down_input_scale, h_nv_out, h_bf16_out,
          KS ? ksplit_partials : nullptr);
      if constexpr (KS) {
        ptx::launch_maybe_pdl<USE_PDL>(
            detail::k_varC_gate_up_ksplit_reduce<USE_PDL>,
            dim3((n_inter_tiles + 3) / 4, M), dim3(128), 0, stream,
            ksplit_partials, inter_N, M, W_gate_up.seg_desc,
            x_nv.s2, down_input_scale, h_nv_out, h_bf16_out);
      }
    };

    if (M == 1 && x_nv.K_pad <= 8192) {
      if (use_ksplit) {
        if (use_fused_ks2) {
          if (use_m1_s4) {
            ptx::launch_maybe_pdl<USE_PDL>(
                detail::k_varC_tma_gate_up_swiglu_m1<P6, USE_PDL, 4, true, true>,
                dim3(n_ctas), dim3(160), 0, stream,
                W_gate_up.q_tiles, W_gate_up.s_tiles, inter_N,
                W_gate_up.n_k128_tiles, W_gate_up.n_k256_tiles,
                W_gate_up.seg_desc, W_gate_up.p6_base_off,
                x_nv, down_input_scale, h_nv_out, h_bf16_out, ksplit_partials, ksplit_arr);
          } else {
            ptx::launch_maybe_pdl<USE_PDL>(
                detail::k_varC_tma_gate_up_swiglu_m1<P6, USE_PDL, 3, true, true>,
                dim3(n_ctas), dim3(160), 0, stream,
                W_gate_up.q_tiles, W_gate_up.s_tiles, inter_N,
                W_gate_up.n_k128_tiles, W_gate_up.n_k256_tiles,
                W_gate_up.seg_desc, W_gate_up.p6_base_off,
                x_nv, down_input_scale, h_nv_out, h_bf16_out, ksplit_partials, ksplit_arr);
          }
        } else {
          if (use_m1_s4) {
            ptx::launch_maybe_pdl<USE_PDL>(
                detail::k_varC_tma_gate_up_swiglu_m1<P6, USE_PDL, 4, true, false>,
                dim3(n_ctas), dim3(160), 0, stream,
                W_gate_up.q_tiles, W_gate_up.s_tiles, inter_N,
                W_gate_up.n_k128_tiles, W_gate_up.n_k256_tiles,
                W_gate_up.seg_desc, W_gate_up.p6_base_off,
                x_nv, down_input_scale, h_nv_out, h_bf16_out, ksplit_partials, nullptr);
          } else {
            ptx::launch_maybe_pdl<USE_PDL>(
                detail::k_varC_tma_gate_up_swiglu_m1<P6, USE_PDL, 3, true, false>,
                dim3(n_ctas), dim3(160), 0, stream,
                W_gate_up.q_tiles, W_gate_up.s_tiles, inter_N,
                W_gate_up.n_k128_tiles, W_gate_up.n_k256_tiles,
                W_gate_up.seg_desc, W_gate_up.p6_base_off,
                x_nv, down_input_scale, h_nv_out, h_bf16_out, ksplit_partials, nullptr);
          }
          ptx::launch_maybe_pdl<USE_PDL>(
              detail::k_varC_gate_up_ksplit_reduce<USE_PDL>,
              dim3((n_inter_tiles + 3) / 4, 1), dim3(128), 0, stream,
              ksplit_partials, inter_N, 1, W_gate_up.seg_desc,
              x_nv.s2, down_input_scale, h_nv_out, h_bf16_out);
        }
      } else if (use_m1_s4) {
        ptx::launch_maybe_pdl<USE_PDL>(
            detail::k_varC_tma_gate_up_swiglu_m1<P6, USE_PDL, 4, false, false>,
            dim3(n_ctas), dim3(160), 0, stream,
            W_gate_up.q_tiles, W_gate_up.s_tiles, inter_N,
            W_gate_up.n_k128_tiles, W_gate_up.n_k256_tiles,
            W_gate_up.seg_desc, W_gate_up.p6_base_off,
            x_nv, down_input_scale, h_nv_out, h_bf16_out, nullptr, nullptr);
      } else {
        ptx::launch_maybe_pdl<USE_PDL>(
            detail::k_varC_tma_gate_up_swiglu_m1<P6, USE_PDL, 3, false, false>,
            dim3(n_ctas), dim3(160), 0, stream,
            W_gate_up.q_tiles, W_gate_up.s_tiles, inter_N,
            W_gate_up.n_k128_tiles, W_gate_up.n_k256_tiles,
            W_gate_up.seg_desc, W_gate_up.p6_base_off,
            x_nv, down_input_scale, h_nv_out, h_bf16_out, nullptr, nullptr);
      }
    } else if (M <= 16) {
      if (use_ksplit) {
        launch_mb(std::integral_constant<int, 2>{}, std::integral_constant<int, 3>{}, std::true_type{});
      } else {
        launch_mb(std::integral_constant<int, 2>{}, std::integral_constant<int, 3>{}, std::false_type{});
      }
    } else if (M <= 32) {
      launch_mb(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{}, std::false_type{});
    } else if (M <= 64) {
      launch_mb(std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{}, std::false_type{});
    } else {
      glimmer_tc::fused_gate_up_swiglu_w4a4(
          W_gate_up, x_nv, M, down_input_scale, h_nv_out, h_bf16_out, stream);
    }
  };
  if (W_gate_up.is_p6) dispatch(std::true_type{});
  else                 dispatch(std::false_type{});
}

// -----------------------------------------------------------------------------
// 3b. TMA 1D + SWIZZLE_128B 2D W4A16 Linear Dispatcher (QKVGate & O, M=1..64)
//     <= 48 KiB SMEM (M<=32) -> 2 CTAs/SM + FULL PDL!
//     Optional pre_x_f16 != nullptr skips k_bf16_to_f16_clamped!
// -----------------------------------------------------------------------------
template <bool USE_PDL = true>
inline void gemm_nvfp4_w4a16_tma(
    const glimmer_tc::Nvfp4Matrix& W,
    const __nv_bfloat16* x_bf16,
    int32_t M,
    W4A16Workspace* ws,
    __nv_bfloat16* y_bf16,
    float* y_f32,
    cudaStream_t stream = nullptr,
    float out_scale = 1.0f,
    int32_t ctas_override = 0,
    const __half* pre_x_f16 = nullptr,
    float* part_f32_override = nullptr,
    int64_t part_f32_cap = 0) {
  if (M <= 0 || W.N <= 0 || W.K <= 0 || W.n_row_tiles <= 0 ||
      !W.q_tiles || !W.s_tiles || (!y_bf16 && !y_f32) || (!x_bf16 && !pre_x_f16)) return;
  // Ampere/Ada (sm_86 / sm_89): bypass TMA/mbarrier (cc >= 9.0) and execute peak sm_8x W4A16.
  if (!glimmer_hw::glimmer_device_profile().has_pdl_tma) {
    if ((W.K & 7) == 0 && (x_bf16 != nullptr || pre_x_f16 != nullptr)) {
      glimmer_sm8x::dispatch_w4a16_peak<false>(
          W, x_bf16, pre_x_f16, M, 0, W.n_row_tiles, 1.0f, 0.0f,
          y_bf16, y_f32, nullptr, out_scale, stream, part_f32_override, part_f32_cap);
    } else if (x_bf16 != nullptr) {
      glimmer_tc::gemm_nvfp4_w4a16_bf16(W, x_bf16, M, y_bf16, y_f32, stream, out_scale);
    }
    return;
  }
  const bool out_bf16 = (y_bf16 != nullptr);
  const bool can_m1 = (M == 1 && W.K <= 8192 && x_bf16 != nullptr);
  const int32_t n_work = can_m1 ? W.n_row_tiles : ((W.n_row_tiles + 1) >> 1);
  const int n_ctas = (ctas_override > 0) ? ctas_override : glimmer_hw::glimmer_device_profile().tma_w4a16_ctas(n_work, M);
  const int64_t need_elems = static_cast<int64_t>(M) * W.K;
  const bool has_ws_f16 = (ws != nullptr && ws->d_x_f16 != nullptr && ws->cap_elems >= need_elems &&
                           x_bf16 != nullptr && (need_elems >> 3) > 0 && (W.K & 7) == 0);
  const bool can_mb = (!can_m1 && M <= 64 && (pre_x_f16 != nullptr || has_ws_f16));

  if (!can_m1 && !can_mb) {
    glimmer_tc::gemm_nvfp4_w4a16_bf16(W, x_bf16, M, y_bf16, y_f32, stream, out_scale);
    return;
  }

  const __half* x_f16_ptr = pre_x_f16;
  if (can_mb && x_f16_ptr == nullptr) {
    const int64_t n_u4 = need_elems >> 3;
    ptx::launch_maybe_pdl<USE_PDL>(
        detail::k_bf16_to_f16_clamped_pdl<USE_PDL>,
        dim3(static_cast<uint32_t>((n_u4 + 255) / 256)), dim3(256), 0, stream,
        x_bf16, ws->d_x_f16, n_u4);
    x_f16_ptr = ws->d_x_f16;
  }

  auto dispatch = [&](auto p6_tag, auto obf_tag) {
    constexpr bool P6  = decltype(p6_tag)::value;
    constexpr bool OBF = decltype(obf_tag)::value;
    auto launch_mb = [&](auto nt_tag, auto stg_tag) {
      constexpr int NT     = decltype(nt_tag)::value;
      constexpr int STAGES = decltype(stg_tag)::value;
      constexpr int M_TILE = NT * 8;
      constexpr size_t smem_b = detail::varB_tma_w4a16_smem_bytes<NT, STAGES, P6>();
      CUtensorMap tmap_xf16{};
      if (!ptx::make_tma2d_f16_sw128_desc(&tmap_xf16, x_f16_ptr, static_cast<uint64_t>(M),
                                          static_cast<uint64_t>(W.K), M_TILE)) {
        glimmer_tc::gemm_nvfp4_w4a16_bf16(W, x_bf16, M, y_bf16, y_f32, stream, out_scale);
        return;
      }
      auto kfn = detail::k_varB_tma_w4a16_mb<NT, P6, OBF, false, USE_PDL, STAGES>;
      if (ensure_optin_smem(kfn, static_cast<int>(smem_b)) != cudaSuccess) {
        glimmer_tc::gemm_nvfp4_w4a16_bf16(W, x_bf16, M, y_bf16, y_f32, stream, out_scale);
        return;
      }
      ptx::launch_maybe_pdl<USE_PDL>(
          kfn, dim3(n_ctas), dim3(160), smem_b, stream,
          W.q_tiles, W.s_tiles, nullptr, tmap_xf16,
          W.N, 0, W.n_row_tiles, W.n_k128_tiles, W.n_k256_tiles,
          W.seg_desc, W.uniform_scale_2, W.p6_base_off,
          M, 1.0f, 0.0f, y_bf16, y_f32, nullptr, out_scale);
    };

    if (can_m1) {
      ptx::launch_maybe_pdl<USE_PDL>(
          detail::k_varB_tma_w4a16_m1<P6, OBF, false, USE_PDL>,
          dim3(n_ctas), dim3(160), 0, stream,
          W.q_tiles, W.s_tiles, nullptr,
          W.N, 0, W.n_row_tiles, W.K, W.n_k128_tiles, W.n_k256_tiles,
          W.seg_desc, W.uniform_scale_2, W.p6_base_off, x_bf16,
          1.0f, 0.0f, y_bf16, y_f32, nullptr, out_scale);
    } else if (M <= 16) {
      launch_mb(std::integral_constant<int, 2>{}, std::integral_constant<int, 3>{});
    } else if (M <= 32) {
      launch_mb(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{});
    } else {
      launch_mb(std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{});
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

// -----------------------------------------------------------------------------
// 4b. TMA 1D + SWIZZLE_128B 2D LM-Head Dispatcher (Full 202K / 96K / 64K, M=1..64)
//     - <= 48 KiB SMEM (M<=32) -> 2 CTAs/SM + FULL PDL!
//     - Coalesced 64B FP32 logit epilogue; greedy hoisted softcap!
//     - Optional pre_x_f16 != nullptr skips k_bf16_to_f16_clamped!
//     - P1-3 fixed: fallback returns directly without double init/unpack!
// -----------------------------------------------------------------------------
template <bool USE_PDL = true>
inline void lm_head_nvfp4_tma(
    const glimmer_tc::Nvfp4Matrix& W_lm,
    const __nv_bfloat16* hidden_bf16,
    int32_t M,
    W4A16Workspace* f16_ws,
    float* logits_f32_opt,
    int32_t* argmax_ids_opt,
    float* argmax_vals_opt,
    glimmer_tc::LmHeadWorkspace* lm_ws,
    bool apply_softcap = true,
    float logit_scale = glimmer_tc::kGlimmerLogitScale,
    float softcap = glimmer_tc::kGlimmerLogitSoftcap,
    cudaStream_t stream = nullptr,
    int32_t ctas_override = 0,
    int32_t rg_beg_opt = 0,
    int32_t rg_end_opt = -1,
    bool init_and_unpack = true,
    const __half* pre_x_f16 = nullptr) {
  if (M <= 0 || W_lm.N <= 0 || W_lm.K <= 0 || W_lm.n_row_tiles <= 0 ||
      !W_lm.q_tiles || !W_lm.s_tiles || (!hidden_bf16 && !pre_x_f16)) return;
  // Ampere/Ada (sm_86 / sm_89): bypass TMA/mbarrier (cc >= 9.0) and execute peak sm_8x LM-Head.
  if (!glimmer_hw::glimmer_device_profile().has_pdl_tma) {
    const int32_t rg_beg_s = std::max<int32_t>(0, rg_beg_opt);
    const int32_t rg_end_s = (rg_end_opt < 0 || rg_end_opt > W_lm.n_row_tiles) ? W_lm.n_row_tiles : rg_end_opt;
    if ((W_lm.K & 7) == 0 && (hidden_bf16 != nullptr || pre_x_f16 != nullptr)) {
      const float eff_softcap_s    = apply_softcap ? softcap : 0.0f;
      const float eff_scale_s      = apply_softcap ? logit_scale : 1.0f;
      const float pre_tanh_scale_s = (eff_softcap_s > 0.0f) ? (eff_scale_s / eff_softcap_s) : eff_scale_s;
      const bool need_argmax_s     = (argmax_ids_opt != nullptr || argmax_vals_opt != nullptr);
      uint64_t* d_keys_s           = (need_argmax_s && lm_ws && lm_ws->d_argmax_keys && M <= lm_ws->max_M)
                                         ? lm_ws->d_argmax_keys : nullptr;
      if (d_keys_s != nullptr && init_and_unpack) {
        glimmer_tc::detail::k_lm_head_init_keys<<<dim3((M + 31) / 32), dim3(32), 0, stream>>>(d_keys_s, M);
      }
      glimmer_sm8x::dispatch_w4a16_peak<true>(
          W_lm, hidden_bf16, pre_x_f16, M, rg_beg_s, rg_end_s, pre_tanh_scale_s, eff_softcap_s,
          nullptr, logits_f32_opt, d_keys_s, 1.0f, stream);
      if (d_keys_s != nullptr && init_and_unpack) {
        glimmer_tc::detail::k_lm_head_unpack_keys<<<dim3((M + 31) / 32), dim3(32), 0, stream>>>(
            d_keys_s, M, argmax_ids_opt, argmax_vals_opt, 0.0f);
      }
      return;
    }
    if (hidden_bf16 != nullptr) {
      glimmer_tc::lm_head_nvfp4_bf16(
          W_lm, hidden_bf16, M, logits_f32_opt, argmax_ids_opt, argmax_vals_opt,
          nullptr, nullptr, 1, lm_ws, apply_softcap, logit_scale, softcap, stream);
    }
    return;
  }

  // Safely tile M > 64 into <= 64-row TMA48 slices (strictly 0.000000 KL)
  // instead of falling straight to slow non-TMA `glimmer_tc::lm_head_nvfp4_bf16`.
  const bool need_argmax_pre = (argmax_ids_opt != nullptr || argmax_vals_opt != nullptr);
  const bool can_slice_f16 =
      (hidden_bf16 == nullptr && pre_x_f16 != nullptr) ||
      (hidden_bf16 != nullptr && f16_ws != nullptr && f16_ws->d_x_f16 != nullptr &&
       f16_ws->cap_elems >= static_cast<int64_t>(64) * W_lm.K);
  const bool can_slice_keys =
      !need_argmax_pre || (lm_ws != nullptr && lm_ws->d_argmax_keys != nullptr && M <= lm_ws->max_M);
  if (M > 64 && (W_lm.K & 7) == 0 && can_slice_f16 && can_slice_keys) {
    for (int32_t m0 = 0; m0 < M; m0 += 64) {
      const int32_t mc = std::min<int32_t>(64, M - m0);
      glimmer_tc::LmHeadWorkspace sub_lm_ws{};
      glimmer_tc::LmHeadWorkspace* sub_lm_ws_ptr = nullptr;
      if (lm_ws != nullptr && lm_ws->d_argmax_keys != nullptr && (m0 + mc) <= lm_ws->max_M) {
        sub_lm_ws = *lm_ws;
        sub_lm_ws.d_argmax_keys = lm_ws->d_argmax_keys + m0;
        sub_lm_ws.max_M         = mc;
        sub_lm_ws_ptr           = &sub_lm_ws;
      } else if (lm_ws != nullptr) {
        sub_lm_ws_ptr = lm_ws;
      }
      // When hidden_bf16 != nullptr, avoid indexing past a caller-provided 64-row pre_x_f16 buffer.
      const __half* sub_pre = (hidden_bf16 == nullptr && pre_x_f16 != nullptr)
                                  ? (pre_x_f16 + static_cast<int64_t>(m0) * W_lm.K)
                                  : nullptr;
      lm_head_nvfp4_tma<USE_PDL>(
          W_lm,
          hidden_bf16 ? (hidden_bf16 + static_cast<int64_t>(m0) * W_lm.K) : nullptr,
          mc, f16_ws,
          logits_f32_opt ? (logits_f32_opt + static_cast<int64_t>(m0) * W_lm.N) : nullptr,
          argmax_ids_opt ? (argmax_ids_opt + m0) : nullptr,
          argmax_vals_opt ? (argmax_vals_opt + m0) : nullptr,
          sub_lm_ws_ptr, apply_softcap, logit_scale, softcap, stream,
          ctas_override, rg_beg_opt, rg_end_opt, init_and_unpack, sub_pre);
    }
    return;
  }

  const bool can_m1 = (M == 1 && W_lm.K <= 8192 && hidden_bf16 != nullptr);
  const int64_t need_elems = static_cast<int64_t>(M) * W_lm.K;
  const bool has_ws_f16 = (f16_ws != nullptr && f16_ws->d_x_f16 != nullptr && f16_ws->cap_elems >= need_elems &&
                           hidden_bf16 != nullptr && (need_elems >> 3) > 0 && (W_lm.K & 7) == 0);
  const bool can_mb = (!can_m1 && M <= 64 && (pre_x_f16 != nullptr || has_ws_f16));

  // Audit #2 P1-3 fix: fallback directly BEFORE launching init/unpack keys!
  if (!can_m1 && !can_mb) {
    glimmer_tc::lm_head_nvfp4_bf16(
        W_lm, hidden_bf16, M, logits_f32_opt, argmax_ids_opt, argmax_vals_opt,
        nullptr, nullptr, 1, lm_ws, apply_softcap, logit_scale, softcap, stream);
    return;
  }

  const int32_t rg_beg       = std::max<int32_t>(0, rg_beg_opt);
  const int32_t rg_end       = (rg_end_opt < 0 || rg_end_opt > W_lm.n_row_tiles) ? W_lm.n_row_tiles : rg_end_opt;
  const float eff_softcap    = apply_softcap ? softcap : 0.0f;
  const float eff_scale      = apply_softcap ? logit_scale : 1.0f;
  const float pre_tanh_scale = (eff_softcap > 0.0f) ? (eff_scale / eff_softcap) : eff_scale;
  const bool need_argmax     = (argmax_ids_opt != nullptr || argmax_vals_opt != nullptr);
  uint64_t* d_keys           = (need_argmax && lm_ws && lm_ws->d_argmax_keys && M <= lm_ws->max_M)
                                   ? lm_ws->d_argmax_keys : nullptr;
  const int32_t rg_span      = std::max<int32_t>(1, rg_end - rg_beg);
  const int32_t n_work       = can_m1 ? rg_span : ((rg_span + 1) >> 1);
  const int n_ctas           = (ctas_override > 0) ? ctas_override : glimmer_hw::glimmer_device_profile().tma_w4a16_ctas(n_work, M);
  // W10-P1-6 / Cross-Review Sibling #5: Apply softcap BEFORE packing argmax keys for exact
  // post-tanh tie-breaking parity with reference `nvfp4_tc.cuh` and `lmhead_argmax_fused.cuh`!
  const float kernel_softcap   = eff_softcap;
  const float deferred_softcap = 0.0f;

  if (d_keys != nullptr && init_and_unpack) {
    ptx::launch_maybe_pdl<USE_PDL>(
        glimmer_tc::detail::k_lm_head_init_keys,
        dim3((M + 31) / 32), dim3(32), 0, stream, d_keys, M);
  }

  const __half* x_f16_ptr = pre_x_f16;
  if (can_mb && x_f16_ptr == nullptr) {
    const int64_t n_u4 = need_elems >> 3;
    ptx::launch_maybe_pdl<USE_PDL>(
        detail::k_bf16_to_f16_clamped_pdl<USE_PDL>,
        dim3(static_cast<uint32_t>((n_u4 + 255) / 256)), dim3(256), 0, stream,
        hidden_bf16, f16_ws->d_x_f16, n_u4);
    x_f16_ptr = f16_ws->d_x_f16;
  }

  auto dispatch = [&](auto p6_tag) {
    constexpr bool P6 = decltype(p6_tag)::value;
    auto launch_mb = [&](auto nt_tag, auto stg_tag) {
      constexpr int NT     = decltype(nt_tag)::value;
      constexpr int STAGES = decltype(stg_tag)::value;
      constexpr int M_TILE = NT * 8;
      constexpr size_t smem_b = detail::varB_tma_w4a16_smem_bytes<NT, STAGES, P6>();
      CUtensorMap tmap_xf16{};
      if (!ptx::make_tma2d_f16_sw128_desc(&tmap_xf16, x_f16_ptr, static_cast<uint64_t>(M),
                                          static_cast<uint64_t>(W_lm.K), M_TILE)) {
        glimmer_tc::lm_head_nvfp4_bf16(
            W_lm, hidden_bf16, M, logits_f32_opt, argmax_ids_opt, argmax_vals_opt,
            nullptr, nullptr, 1, lm_ws, apply_softcap, logit_scale, softcap, stream);
        return;
      }
      auto kfn = detail::k_varB_tma_w4a16_mb<NT, P6, false, true, USE_PDL, STAGES>;
      if (ensure_optin_smem(kfn, static_cast<int>(smem_b)) != cudaSuccess) {
        glimmer_tc::lm_head_nvfp4_bf16(
            W_lm, hidden_bf16, M, logits_f32_opt, argmax_ids_opt, argmax_vals_opt,
            nullptr, nullptr, 1, lm_ws, apply_softcap, logit_scale, softcap, stream);
        return;
      }
      ptx::launch_maybe_pdl<USE_PDL>(
          kfn, dim3(n_ctas), dim3(160), smem_b, stream,
          W_lm.q_tiles, W_lm.s_tiles, W_lm.row_id_map, tmap_xf16,
          W_lm.N, rg_beg, rg_end, W_lm.n_k128_tiles, W_lm.n_k256_tiles,
          W_lm.seg_desc, W_lm.uniform_scale_2, W_lm.p6_base_off,
          M, pre_tanh_scale, kernel_softcap, nullptr, logits_f32_opt, d_keys, 1.0f);
    };

    if (can_m1) {
      ptx::launch_maybe_pdl<USE_PDL>(
          detail::k_varB_tma_w4a16_m1<P6, false, true, USE_PDL>,
          dim3(n_ctas), dim3(160), 0, stream,
          W_lm.q_tiles, W_lm.s_tiles, W_lm.row_id_map,
          W_lm.N, rg_beg, rg_end, W_lm.K, W_lm.n_k128_tiles, W_lm.n_k256_tiles,
          W_lm.seg_desc, W_lm.uniform_scale_2, W_lm.p6_base_off, hidden_bf16,
          pre_tanh_scale, kernel_softcap, nullptr, logits_f32_opt, d_keys, 1.0f);
    } else if (M <= 16) {
      launch_mb(std::integral_constant<int, 2>{}, std::integral_constant<int, 3>{});
    } else if (M <= 32) {
      launch_mb(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{});
    } else {
      launch_mb(std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{});
    }
  };
  if (W_lm.is_p6) dispatch(std::true_type{});
  else            dispatch(std::false_type{});

  if (d_keys != nullptr && init_and_unpack) {
    ptx::launch_maybe_pdl<USE_PDL>(
        glimmer_tc::detail::k_lm_head_unpack_keys,
        dim3((M + 31) / 32), dim3(32), 0, stream,
        d_keys, M, argmax_ids_opt, argmax_vals_opt, deferred_softcap);
  }
}

// =============================================================================
// Winning Drop-In Auto-Dispatchers (empirically fastest on DGX Spark GB10 sm_121a!)
//   - W4A4 Linear:   M=1 -> VarB-TMA 48CTA | M=2..16: K<=8192 -> VarB-TMA 96CTA,
//                    K>8192 (Down) -> VarA-v8 48CTA | M=17..64 -> VarB-TMA 48CTA!
//   - Fused GateUp:  VarC-TMA 48CTA (<= 48 KiB SMEM for M<=32, M=1..64, PDL-safe!)
//   - W4A16 Linear:  TMA-W4A16 48CTA (39.4 KiB <= 48 KiB, 2 row-tiles/CTA, PDL-safe, M=1..64!)
//   - LM-Head:       TMA48 (39.4 KiB <= 48 KiB, coalesced y_f32, hoisted greedy softcap, M=1..64!)
// =============================================================================
inline void gemm_nvfp4_w4a4_fast(
    const glimmer_tc::Nvfp4Matrix& W,
    const glimmer_tc::Nvfp4ActMatrix& x_nv,
    int32_t M,
    __nv_bfloat16* y_bf16,
    float* y_f32,
    cudaStream_t stream = nullptr,
    float out_scale = 1.0f) {
  const auto& hw = glimmer_hw::glimmer_device_profile();
  if (M == 1) {
    const int32_t ctas = hw.tma_w4a4_ctas(W.n_row_tiles, 1, W.K > 8192);
    gemm_nvfp4_w4a4_variant<true>(W, x_nv, 1, GemmVariant::VAR_B_TMA, y_bf16, y_f32, stream, out_scale, ctas);
  } else if (M <= 16) {
    if (W.K > 8192) {
      const int32_t ctas = hw.tma_w4a4_ctas(W.n_row_tiles, M, true);
      gemm_nvfp4_w4a4_variant<true>(W, x_nv, M, GemmVariant::VAR_A_V8, y_bf16, y_f32, stream, out_scale, ctas);
    } else {
      const int32_t ctas = hw.tma_w4a4_ctas(W.n_row_tiles, M, false);
      gemm_nvfp4_w4a4_variant<true>(W, x_nv, M, GemmVariant::VAR_B_TMA, y_bf16, y_f32, stream, out_scale, ctas);
    }
  } else if (M <= 64) {
    const int32_t ctas = hw.tma_w4a4_ctas(W.n_row_tiles, M, W.K > 8192);
    gemm_nvfp4_w4a4_variant<true>(W, x_nv, M, GemmVariant::VAR_B_TMA, y_bf16, y_f32, stream, out_scale, ctas);
  } else {
    glimmer_tc::gemm_nvfp4_w4a4(W, x_nv, M, y_bf16, y_f32, stream, out_scale);
  }
}

inline void fused_gate_up_swiglu_best(
    const glimmer_tc::Nvfp4Matrix& W_gate_up,
    const glimmer_tc::Nvfp4ActMatrix& x_nv,
    int32_t M,
    float down_input_scale,
    glimmer_tc::Nvfp4ActMatrix h_nv_out,
    __nv_bfloat16* h_bf16_out = nullptr,
    cudaStream_t stream = nullptr,
    float* ksplit_partials = nullptr,
    size_t ksplit_partials_floats = 0,
    uint32_t* ksplit_arr = nullptr) {
  fused_gate_up_swiglu_tma<true>(
      W_gate_up, x_nv, M, down_input_scale, h_nv_out, h_bf16_out, stream, 0,
      ksplit_partials, ksplit_partials_floats, ksplit_arr);
}

inline void gemm_nvfp4_w4a16_best(
    const glimmer_tc::Nvfp4Matrix& W,
    const __nv_bfloat16* x_bf16,
    int32_t M,
    W4A16Workspace* ws,
    __nv_bfloat16* y_bf16,
    float* y_f32,
    cudaStream_t stream = nullptr,
    float out_scale = 1.0f,
    const __half* pre_x_f16 = nullptr,
    float* part_f32_override = nullptr,
    int64_t part_f32_cap = 0) {
  // Dynamic SM-scaled persistent CTAs (48 on GB10, up to 2*SMs on 170-SM RTX 5090!)
  gemm_nvfp4_w4a16_tma<true>(W, x_bf16, M, ws, y_bf16, y_f32, stream, out_scale, 0, pre_x_f16,
                             part_f32_override, part_f32_cap);
}

inline void lm_head_nvfp4_best(
    const glimmer_tc::Nvfp4Matrix& W_lm,
    const __nv_bfloat16* hidden_bf16,
    int32_t M,
    W4A16Workspace* f16_ws,
    float* logits_f32_opt,
    int32_t* argmax_ids_opt,
    float* argmax_vals_opt,
    glimmer_tc::LmHeadWorkspace* lm_ws,
    bool apply_softcap = true,
    float logit_scale = glimmer_tc::kGlimmerLogitScale,
    float softcap = glimmer_tc::kGlimmerLogitSoftcap,
    cudaStream_t stream = nullptr,
    const __half* pre_x_f16 = nullptr) {
  lm_head_nvfp4_tma<true>(W_lm, hidden_bf16, M, f16_ws, logits_f32_opt,
                          argmax_ids_opt, argmax_vals_opt, lm_ws,
                          apply_softcap, logit_scale, softcap, stream, 0,
                          0, -1, true, pre_x_f16);
}
