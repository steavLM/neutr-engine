// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/glimmer/strata_glimmer_streamk_gemm.cuh (inside namespace glimmer_streamk).
// =============================================================================
// Public High-Level Dispatchers (Mode 1 W4A16-HMMA & Mode 2 W4A4-mxf4nvf4)
// =============================================================================

// Slice a multi-segment SegmentScale2Desc to local row window [row_beg, row_beg + row_cnt)
static inline glimmer_tc::SegmentScale2Desc slice_segment_scale2_desc(
    const glimmer_tc::SegmentScale2Desc& src, int32_t row_beg, int32_t row_cnt) noexcept {
  glimmer_tc::SegmentScale2Desc dst{};
  if (src.num_segments <= 1u || row_cnt <= 0) {
    dst.uniform_s2   = src.uniform_s2;
    dst.num_segments = 1u;
    dst.seg_end[0]   = row_cnt;
    dst.seg_s2[0]    = src.uniform_s2;
    return dst;
  }
  const int32_t win_end = row_beg + row_cnt;
  int32_t prev_end = 0;
  uint8_t out_n = 0u;
  for (uint8_t i = 0u; i < src.num_segments && i < glimmer_tc::kMaxFusedSegments; ++i) {
    const int32_t seg_beg = prev_end;
    const int32_t seg_end = src.seg_end[i];
    prev_end = seg_end;
    const int32_t ov_beg = std::max<int32_t>(row_beg, seg_beg);
    const int32_t ov_end = std::min<int32_t>(win_end, seg_end);
    if (ov_beg < ov_end) {
      dst.seg_end[out_n] = ov_end - row_beg;
      dst.seg_s2[out_n]  = src.seg_s2[i];
      ++out_n;
    }
  }
  if (out_n == 0u) {
    // Fallback if row_beg >= last seg_end: use last segment's scale_2
    const uint8_t last = std::min<uint8_t>(src.num_segments, glimmer_tc::kMaxFusedSegments) - 1u;
    dst.uniform_s2   = src.seg_s2[last];
    dst.num_segments = 1u;
    dst.seg_end[0]   = row_cnt;
    dst.seg_s2[0]    = src.seg_s2[last];
    return dst;
  }
  dst.num_segments = out_n;
  dst.uniform_s2   = dst.seg_s2[0];
  return dst;
}

template <bool USE_PDL = true>
inline cudaError_t gemm_streamk_w4a16(
    const glimmer_tc::Nvfp4Matrix& W,
    const __nv_bfloat16* x_bf16,
    int32_t M,
    const SplitKPlan& plan,
    StreamKWorkspace* ws,
    const GlimmerL2InversionPolicy* l2_policy,
    __nv_bfloat16* y_bf16,
    float* y_f32,
    cudaStream_t stream = nullptr,
    float out_scale = 1.0f,
    int32_t ctas_override = 0,
    bool is_prefetched_next_shard = false) {
  if (M <= 0 || W.N <= 0 || W.K <= 0 || W.q_tiles == nullptr || W.s_tiles == nullptr ||
      x_bf16 == nullptr || ws == nullptr || ws->d_partials == nullptr) {
    return cudaErrorInvalidValue;
  }
  if (y_bf16 == nullptr && y_f32 == nullptr) return cudaSuccess;

  const auto& hw = glimmer_hw::glimmer_device_profile();
  if (hw.sm_arch_tag < 120) {
    std::fprintf(stderr,
                 "[glimmer_streamk] ERROR: gemm_streamk_w4a16 requires sm_120a/sm_121a (Blackwell TMA/mbarrier), got sm_%d!\n",
                 hw.sm_arch_tag);
    return cudaErrorNotSupported;
  }
  if (plan.n_k128 != W.n_k128_tiles || !plan.is_supported_reduction()) {
    std::fprintf(stderr,
                 "[glimmer_streamk] ERROR: invalid SplitKPlan (plan.n_k128=%d vs W.n_k128=%d, G=%d, Q=%d)\n",
                 plan.n_k128, W.n_k128_tiles, plan.num_groups, plan.num_quadrants);
    return cudaErrorInvalidValue;
  }
  const int32_t m_chunk_max = std::min<int32_t>(M, 64);
  const size_t need_floats  = plan.partial_floats_needed(m_chunk_max, W.N);
  if (need_floats > ws->cap_floats) {
    std::fprintf(stderr,
                 "[glimmer_streamk] ERROR: workspace overflow (need %zu floats > cap %zu floats)\n",
                 need_floats, ws->cap_floats);
    return cudaErrorInvalidValue;
  }

  const int32_t n_n_tiles  = (W.n_row_tiles + 3) >> 2;
  const int32_t total_work = n_n_tiles * plan.num_groups;
  const int32_t hw_sms     = hw.num_sms;
  // RTX 5090 (sm_120a, >64 SMs): fix G=8 mod-8 parity bug via BN=32 + alternating g (+2.16% tail!)
  const int32_t qkv_bal_5090 =
      (M == 1 && hw.sm_arch_tag == 120 && hw_sms > 64 && W.K <= 6656 &&
       (W.n_row_tiles & 1) == 0 && plan.num_groups == 8)
          ? sm120_qkv_bal_mode()
          : 0;
  const int32_t total_work_32 = ((W.n_row_tiles + 1) >> 1) * plan.num_groups;
  // Allow 2 CTAs/SM when SMEM capacity exceeds 196 KiB, or on GB10 (sm_121a) with opt-in NEUTR_GB10_SK_S2=1 (P6, K<=6656)
  const bool use_gb10_s2 =
      gb10_sk_s2_enabled() && hw.sm_arch_tag == 121 && hw_sms >= 48 && hw_sms <= 64 &&
      M == 1 && W.is_p6 && W.K <= 6656;
  const int32_t m1_sm_mult =
      (qkv_bal_5090 > 0)
          ? ((qkv_bal_5090 >= 2) ? 2 : 1)
          : ((M == 1 && (hw.smem_per_sm_bytes >= (196ULL << 10) || use_gb10_s2)) ? 2 : 1);
  const int32_t eff_total_work = (qkv_bal_5090 > 0) ? total_work_32 : total_work;
  const int32_t n_ctas         = (ctas_override > 0)
                                     ? std::min<int32_t>(ctas_override, eff_total_work)
                                     : std::min<int32_t>(hw.effective_sms() * m1_sm_mult, eff_total_work);
  const bool l2_normal = (l2_policy != nullptr) && l2_policy->use_weight_l2_normal(is_prefetched_next_shard);
  const float out_scale_eff = out_scale * kW4A16Power2Restore;

  // Non-clobbering, fixed-size L2 window pinning (never evicts caller arena/hot regions
  // and never re-sets stream attribute on shape changes!)
  if (l2_policy != nullptr) {
    (void)l2_policy->ensure_hot_window_for_gemm(stream, ws->d_partials, ws->bytes());
  }

  for (int32_t m_off = 0; m_off < M; m_off += 64) {
    const int32_t m_cur = std::min<int32_t>(64, M - m_off);
    const __nv_bfloat16* x_cur = x_bf16 + static_cast<size_t>(m_off) * W.K;
    __nv_bfloat16* y_bf_cur = y_bf16 ? (y_bf16 + static_cast<size_t>(m_off) * W.N) : nullptr;
    float*         y_f3_cur = y_f32  ? (y_f32  + static_cast<size_t>(m_off) * W.N) : nullptr;

    auto dispatch = [&](auto p6_tag, auto l2n_tag) -> cudaError_t {
      constexpr bool P6  = decltype(p6_tag)::value;
      constexpr bool L2N = decltype(l2n_tag)::value;
      if constexpr (P6) {
        if (m_cur == 1 && use_gb10_s2 && W.K <= 6656) {
          constexpr size_t smem_b = detail::streamk_w4a16_m1_smem_bytes<true, 6656, 2>();
          static_assert(smem_b * 2 <= kMaxOptInSmemBytes, "W4A16 M=1 STAGES=2 2-CTA SMEM exceeds 99 KiB!");
          auto kfn = detail::k_streamk_w4a16_m1<true, L2N, USE_PDL, 6656, 2>;
          cudaError_t err = ptx::ensure_optin_smem(kfn, static_cast<int>(smem_b), stream);
          if (err != cudaSuccess) return err;
          return ptx::launch_maybe_pdl<USE_PDL>(
              kfn, dim3(n_ctas), dim3(kStreamKThreads), smem_b, stream,
              W.q_tiles, W.s_tiles, W.n_row_tiles, W.n_k128_tiles, W.n_k256_tiles,
              W.p6_base_off, x_cur, W.K, plan, ws->d_partials);
        }
      }
      if (m_cur == 1 && qkv_bal_5090 > 0 && W.K <= 6656) {
        constexpr size_t smem_b = detail::streamk_w4a16_m1_bn32_smem_bytes<P6, 6656, 3>();
        static_assert(smem_b * 2 <= kMaxOptInSmemBytes, "W4A16 M=1 BN32 2-CTA SMEM exceeds 99 KiB!");
        auto kfn = detail::k_streamk_w4a16_m1_bn32<P6, L2N, USE_PDL, 6656, 3, true>;
        cudaError_t err = ptx::ensure_optin_smem(kfn, static_cast<int>(smem_b), stream);
        if (err != cudaSuccess) return err;
        return ptx::launch_maybe_pdl<USE_PDL>(
            kfn, dim3(n_ctas), dim3(128), smem_b, stream,
            W.q_tiles, W.s_tiles, W.n_row_tiles, W.n_k128_tiles, W.n_k256_tiles,
            W.p6_base_off, x_cur, W.K, plan, ws->d_partials);
      }
      if (m_cur == 1 && W.K <= 8192) {
        constexpr size_t smem_b = detail::streamk_w4a16_m1_smem_bytes<P6, 8192>();
        static_assert(smem_b <= kMaxOptInSmemBytes, "W4A16 M=1 SMEM exceeds 99 KiB!");
        auto kfn = detail::k_streamk_w4a16_m1<P6, L2N, USE_PDL, 8192>;
        cudaError_t err = ptx::ensure_optin_smem(kfn, static_cast<int>(smem_b), stream);
        if (err != cudaSuccess) return err;
        return ptx::launch_maybe_pdl<USE_PDL>(
            kfn, dim3(n_ctas), dim3(kStreamKThreads), smem_b, stream,
            W.q_tiles, W.s_tiles, W.n_row_tiles, W.n_k128_tiles, W.n_k256_tiles,
            W.p6_base_off, x_cur, W.K, plan, ws->d_partials);
      } else if (m_cur == 1 && W.K <= 20480) {
        constexpr size_t smem_b = detail::streamk_w4a16_m1_smem_bytes<P6, 20480>();
        static_assert(smem_b <= kMaxOptInSmemBytes, "W4A16 M=1 K<=20480 SMEM exceeds 99 KiB!");
        auto kfn = detail::k_streamk_w4a16_m1<P6, L2N, USE_PDL, 20480>;
        cudaError_t err = ptx::ensure_optin_smem(kfn, static_cast<int>(smem_b), stream);
        if (err != cudaSuccess) return err;
        return ptx::launch_maybe_pdl<USE_PDL>(
            kfn, dim3(n_ctas), dim3(kStreamKThreads), smem_b, stream,
            W.q_tiles, W.s_tiles, W.n_row_tiles, W.n_k128_tiles, W.n_k256_tiles,
            W.p6_base_off, x_cur, W.K, plan, ws->d_partials);
      } else if (m_cur <= 16) {
        constexpr size_t smem_b = detail::streamk_w4a16_mb_smem_bytes<2, 2, P6>();
        static_assert(smem_b <= kMaxOptInSmemBytes, "W4A16 M<=16 SMEM exceeds 99 KiB!");
        auto kfn = detail::k_streamk_w4a16_mb<2, 2, P6, L2N, USE_PDL>;
        cudaError_t err = ptx::ensure_optin_smem(kfn, static_cast<int>(smem_b), stream);
        if (err != cudaSuccess) return err;
        return ptx::launch_maybe_pdl<USE_PDL>(
            kfn, dim3(n_ctas), dim3(kStreamKThreads), smem_b, stream,
            W.q_tiles, W.s_tiles, W.n_row_tiles, W.n_k128_tiles, W.n_k256_tiles,
            W.p6_base_off, x_cur, m_cur, W.K, plan, ws->d_partials);
      } else if (m_cur <= 32) {
        constexpr size_t smem_b = detail::streamk_w4a16_mb_smem_bytes<4, 2, P6>();
        static_assert(smem_b <= kMaxOptInSmemBytes, "W4A16 M<=32 SMEM exceeds 99 KiB!");
        auto kfn = detail::k_streamk_w4a16_mb<4, 2, P6, L2N, USE_PDL>;
        cudaError_t err = ptx::ensure_optin_smem(kfn, static_cast<int>(smem_b), stream);
        if (err != cudaSuccess) return err;
        return ptx::launch_maybe_pdl<USE_PDL>(
            kfn, dim3(n_ctas), dim3(kStreamKThreads), smem_b, stream,
            W.q_tiles, W.s_tiles, W.n_row_tiles, W.n_k128_tiles, W.n_k256_tiles,
            W.p6_base_off, x_cur, m_cur, W.K, plan, ws->d_partials);
      } else {
        constexpr size_t smem_b = detail::streamk_w4a16_mb_smem_bytes<8, 1, P6>();
        static_assert(smem_b <= kMaxOptInSmemBytes, "W4A16 M<=64 SMEM exceeds 99 KiB!");
        auto kfn = detail::k_streamk_w4a16_mb<8, 1, P6, L2N, USE_PDL>;
        cudaError_t err = ptx::ensure_optin_smem(kfn, static_cast<int>(smem_b), stream);
        if (err != cudaSuccess) return err;
        return ptx::launch_maybe_pdl<USE_PDL>(
            kfn, dim3(n_ctas), dim3(kStreamKThreads), smem_b, stream,
            W.q_tiles, W.s_tiles, W.n_row_tiles, W.n_k128_tiles, W.n_k256_tiles,
            W.p6_base_off, x_cur, m_cur, W.K, plan, ws->d_partials);
      }
    };

    cudaError_t err = cudaSuccess;
    if (W.is_p6) {
      if (l2_normal) err = dispatch(std::true_type{}, std::true_type{});
      else           err = dispatch(std::true_type{}, std::false_type{});
    } else {
      if (l2_normal) err = dispatch(std::false_type{}, std::true_type{});
      else           err = dispatch(std::false_type{}, std::false_type{});
    }
    if (err != cudaSuccess) return err;

    err = detail::launch_pairwise_reducer<false, USE_PDL>(
        ws->d_partials, m_cur, W.N, n_n_tiles, plan, W.seg_desc, nullptr,
        out_scale_eff, y_bf_cur, y_f3_cur, stream);
    if (err != cudaSuccess) return err;
  }
  return cudaSuccess;
}

template <bool USE_PDL = true>
inline cudaError_t fused_gate_up_swiglu_streamk_w4a16_m1(
    const glimmer_tc::Nvfp4Matrix& W_gate_up,
    const __nv_bfloat16* x_bf16,
    const GlimmerL2InversionPolicy* l2_policy,
    __nv_bfloat16* h_bf16_out,
    cudaStream_t stream = nullptr,
    int32_t ctas_override = 0,
    bool is_prefetched_next_shard = false) {
  if (W_gate_up.N <= 0 || (W_gate_up.N & 31) != 0 || W_gate_up.K <= 0 || W_gate_up.K > 8192 ||
      W_gate_up.q_tiles == nullptr || W_gate_up.s_tiles == nullptr ||
      x_bf16 == nullptr || h_bf16_out == nullptr) {
    return cudaErrorInvalidValue;
  }
  const auto& hw = glimmer_hw::glimmer_device_profile();
  if (hw.sm_arch_tag < 120) {
    return cudaErrorNotSupported;
  }
  const int32_t inter_N       = W_gate_up.N >> 1;
  const int32_t n_inter_tiles = (inter_N + 15) >> 4;
  const int32_t sm_mult       = (hw.num_sms > 64) ? 4 : 2;
  const int32_t n_ctas        = (ctas_override > 0)
                                    ? std::min<int32_t>(ctas_override, n_inter_tiles)
                                    : std::min<int32_t>(hw.effective_sms() * sm_mult, n_inter_tiles);
  const bool l2_normal = (l2_policy != nullptr) && l2_policy->use_weight_l2_normal(is_prefetched_next_shard);

  auto launch = [&](auto p6_tag, auto l2n_tag) -> cudaError_t {
    constexpr bool P6  = decltype(p6_tag)::value;
    constexpr bool L2N = decltype(l2n_tag)::value;
    auto kfn = detail::k_streamk_w4a16_gate_up_swiglu_m1<P6, L2N, USE_PDL>;
    return ptx::launch_maybe_pdl<USE_PDL>(
        kfn, dim3(n_ctas), dim3(128), 0, stream,
        W_gate_up.q_tiles, W_gate_up.s_tiles, inter_N,
        W_gate_up.n_k128_tiles, W_gate_up.n_k256_tiles,
        W_gate_up.seg_desc, W_gate_up.p6_base_off,
        x_bf16, W_gate_up.K, h_bf16_out);
  };
  if (W_gate_up.is_p6) {
    return l2_normal ? launch(std::true_type{}, std::true_type{})
                     : launch(std::true_type{}, std::false_type{});
  } else {
    return l2_normal ? launch(std::false_type{}, std::true_type{})
                     : launch(std::false_type{}, std::false_type{});
  }
}

template <bool USE_PDL = true>
inline cudaError_t gemm_streamk_w4a4(
    const glimmer_tc::Nvfp4Matrix& W,
    const glimmer_tc::Nvfp4ActMatrix& x_nv,
    int32_t M,
    const SplitKPlan& plan,
    StreamKWorkspace* ws,
    const GlimmerL2InversionPolicy* l2_policy,
    __nv_bfloat16* y_bf16,
    float* y_f32,
    cudaStream_t stream = nullptr,
    float out_scale = 1.0f,
    int32_t ctas_override = 0,
    bool is_prefetched_next_shard = false) {
  if (M <= 0 || W.N <= 0 || W.K <= 0 || W.q_tiles == nullptr || W.s_tiles == nullptr ||
      x_nv.q == nullptr || x_nv.sc == nullptr || x_nv.s2 == nullptr ||
      x_nv.K_pad < W.K || (x_nv.K_pad & 127) != 0 ||
      ws == nullptr || ws->d_partials == nullptr) {
    return cudaErrorInvalidValue;
  }
  if (y_bf16 == nullptr && y_f32 == nullptr) return cudaSuccess;

  const auto& hw = glimmer_hw::glimmer_device_profile();
  if (!hw.has_sm12x_fp4_mma) {
    std::fprintf(stderr,
                 "[glimmer_streamk] ERROR: gemm_streamk_w4a4 requires sm_12x warp mma.m16n8k64 (mxf4nvf4), got sm_%d!\n",
                 hw.sm_arch_tag);
    return cudaErrorNotSupported;
  }
  if (plan.n_k128 != W.n_k128_tiles || !plan.is_supported_reduction()) {
    std::fprintf(stderr,
                 "[glimmer_streamk] ERROR: invalid SplitKPlan (plan.n_k128=%d vs W.n_k128=%d, G=%d, Q=%d)\n",
                 plan.n_k128, W.n_k128_tiles, plan.num_groups, plan.num_quadrants);
    return cudaErrorInvalidValue;
  }
  const int32_t m_chunk_max = std::min<int32_t>(M, 64);
  const size_t need_floats  = plan.partial_floats_needed(m_chunk_max, W.N);
  if (need_floats > ws->cap_floats) {
    std::fprintf(stderr,
                 "[glimmer_streamk] ERROR: workspace overflow (need %zu floats > cap %zu floats)\n",
                 need_floats, ws->cap_floats);
    return cudaErrorInvalidValue;
  }

  const int32_t n_n_tiles  = (W.n_row_tiles + 3) >> 2;
  const int32_t total_work = n_n_tiles * plan.num_groups;
  const int32_t hw_sms     = hw.num_sms;
  // RTX 5090 (sm_120a, >64 SMs): BN=32 + MAX_K=20480 -> 3 CTAs/SM (510 CTAs, 2496/510 = +2.16% tail!).
  // Uses STAGES=2 on 100 KiB SMEM/SM (87.3/88.8 KiB <= 100 KiB) and STAGES=3 on >=196 KiB SMEM/SM.
  const bool use_5090_down_fine =
      sm120_down_fine_enabled() && hw.sm_arch_tag == 120 && hw_sms > 64 &&
      M == 1 && x_nv.K_pad <= 20480 && (W.n_row_tiles & 1) == 0;
  const int32_t total_work_32 = ((W.n_row_tiles + 1) >> 1) * plan.num_groups;
  // Allow multi-CTA/SM occupancy on >=196 KiB SMEM high-SM GPUs (RTX 5090: 170 * 2 = 340 CTAs).
  // Strictly bit-exact 0 ULP (SplitKPlan + pairwise reducer are invariant to gridDim.x).
  const bool use_gb10_s2 =
      gb10_sk_s2_enabled() && hw.sm_arch_tag == 121 && hw_sms >= 48 && hw_sms <= 64 &&
      M == 1 && x_nv.K_pad <= 20480;
  int32_t sm_mult = 1;
  if (use_5090_down_fine) {
    static const int32_t env_sk_m1_mult = []() -> int32_t {
      const char* ev = std::getenv("NEUTR_SK_W4A4_M1_MULT");
      if (ev == nullptr || ev[0] == '\0') return 3;
      const int v = std::atoi(ev);
      return std::max<int32_t>(1, std::min<int32_t>(v, 3));
    }();
    sm_mult = env_sk_m1_mult;
  } else if (hw.smem_per_sm_bytes >= (196ULL << 10) && hw_sms > 64) {
    if (M == 1) {
      static const int32_t env_sk_m1_mult = []() -> int32_t {
        const char* ev = std::getenv("NEUTR_SK_W4A4_M1_MULT");
        if (ev == nullptr || ev[0] == '\0') return 2;
        const int v = std::atoi(ev);
        return std::max<int32_t>(1, std::min<int32_t>(v, 4));
      }();
      sm_mult = env_sk_m1_mult;
    } else if (M <= 16) {
      sm_mult = 2;
    }
  } else if (use_gb10_s2) {
    sm_mult = 2;
  }
  const int32_t eff_total_work = use_5090_down_fine ? total_work_32 : total_work;
  const int32_t n_ctas         = (ctas_override > 0)
                                     ? std::min<int32_t>(ctas_override, eff_total_work)
                                     : std::min<int32_t>(hw.effective_sms() * sm_mult, eff_total_work);
  const bool l2_normal = (l2_policy != nullptr) && l2_policy->use_weight_l2_normal(is_prefetched_next_shard);

  if (l2_policy != nullptr) {
    (void)l2_policy->ensure_hot_window_for_gemm(stream, ws->d_partials, ws->bytes());
  }

  for (int32_t m_off = 0; m_off < M; m_off += 64) {
    const int32_t m_cur = std::min<int32_t>(64, M - m_off);
    const uint8_t* xq_cur = x_nv.q  + static_cast<size_t>(m_off) * (x_nv.K_pad >> 1);
    const uint8_t* xs_cur = x_nv.sc + static_cast<size_t>(m_off) * (x_nv.K_pad >> 4);
    const float*   s2_cur = x_nv.s2 + m_off;
    __nv_bfloat16* y_bf_cur = y_bf16 ? (y_bf16 + static_cast<size_t>(m_off) * W.N) : nullptr;
    float*         y_f3_cur = y_f32  ? (y_f32  + static_cast<size_t>(m_off) * W.N) : nullptr;

    auto dispatch = [&](auto p6_tag, auto l2n_tag) -> cudaError_t {
      constexpr bool P6  = decltype(p6_tag)::value;
      constexpr bool L2N = decltype(l2n_tag)::value;
      if (m_cur == 1 && use_5090_down_fine && x_nv.K_pad <= 20480) {
        glimmer_tc::Nvfp4ActMatrix x_sub = x_nv;
        x_sub.q  = const_cast<uint8_t*>(xq_cur);
        x_sub.sc = const_cast<uint8_t*>(xs_cur);
        x_sub.s2 = const_cast<float*>(s2_cur);
        x_sub.M  = 1;
        if (hw.smem_per_sm_bytes >= (196ULL << 10)) {
          constexpr size_t smem_b = detail::streamk_w4a4_m1_bn32_smem_bytes<P6, 3, 20480>();
          static_assert(smem_b * 3 <= 196608, "W4A4 M=1 BN32 STAGES=3 3-CTA SMEM exceeds 192 KiB!");
          auto kfn = detail::k_streamk_w4a4_m1_bn32<P6, L2N, USE_PDL, 3, 20480>;
          cudaError_t err = ptx::ensure_optin_smem(kfn, static_cast<int>(smem_b), stream);
          if (err != cudaSuccess) return err;
          return ptx::launch_maybe_pdl<USE_PDL>(
              kfn, dim3(n_ctas), dim3(128), smem_b, stream,
              W.q_tiles, W.s_tiles, W.n_row_tiles, W.n_k128_tiles, W.n_k256_tiles,
              W.p6_base_off, x_sub, plan, ws->d_partials);
        } else {
          constexpr size_t smem_b = detail::streamk_w4a4_m1_bn32_smem_bytes<P6, 2, 20480>();
          static_assert(smem_b * 3 <= 102400, "W4A4 M=1 BN32 STAGES=2 3-CTA SMEM exceeds 100 KiB!");
          auto kfn = detail::k_streamk_w4a4_m1_bn32<P6, L2N, USE_PDL, 2, 20480>;
          cudaError_t err = ptx::ensure_optin_smem(kfn, static_cast<int>(smem_b), stream);
          if (err != cudaSuccess) return err;
          return ptx::launch_maybe_pdl<USE_PDL>(
              kfn, dim3(n_ctas), dim3(128), smem_b, stream,
              W.q_tiles, W.s_tiles, W.n_row_tiles, W.n_k128_tiles, W.n_k256_tiles,
              W.p6_base_off, x_sub, plan, ws->d_partials);
        }
      }
      if (m_cur == 1 && use_gb10_s2 && x_nv.K_pad <= 20480) {
        constexpr size_t smem_b = detail::streamk_w4a4_m1_smem_bytes<P6, 2, 20480>();
        static_assert(smem_b * 2 <= kMaxOptInSmemBytes, "W4A4 M=1 STAGES=2 2-CTA SMEM exceeds 99 KiB!");
        glimmer_tc::Nvfp4ActMatrix x_sub = x_nv;
        x_sub.q  = const_cast<uint8_t*>(xq_cur);
        x_sub.sc = const_cast<uint8_t*>(xs_cur);
        x_sub.s2 = const_cast<float*>(s2_cur);
        x_sub.M  = 1;
        auto kfn = detail::k_streamk_w4a4_m1<P6, L2N, USE_PDL, 2, 20480>;
        cudaError_t err = ptx::ensure_optin_smem(kfn, static_cast<int>(smem_b), stream);
        if (err != cudaSuccess) return err;
        return ptx::launch_maybe_pdl<USE_PDL>(
            kfn, dim3(n_ctas), dim3(kStreamKThreads), smem_b, stream,
            W.q_tiles, W.s_tiles, W.n_row_tiles, W.n_k128_tiles, W.n_k256_tiles,
            W.p6_base_off, x_sub, plan, ws->d_partials);
      }
      if (m_cur == 1 && x_nv.K_pad <= 24576) {
        constexpr size_t smem_b = detail::streamk_w4a4_m1_smem_bytes<P6>();
        static_assert(smem_b <= kMaxOptInSmemBytes, "W4A4 M=1 SMEM exceeds 99 KiB!");
        glimmer_tc::Nvfp4ActMatrix x_sub = x_nv;
        x_sub.q  = const_cast<uint8_t*>(xq_cur);
        x_sub.sc = const_cast<uint8_t*>(xs_cur);
        x_sub.s2 = const_cast<float*>(s2_cur);
        x_sub.M  = 1;
        auto kfn = detail::k_streamk_w4a4_m1<P6, L2N, USE_PDL>;
        cudaError_t err = ptx::ensure_optin_smem(kfn, static_cast<int>(smem_b), stream);
        if (err != cudaSuccess) return err;
        return ptx::launch_maybe_pdl<USE_PDL>(
            kfn, dim3(n_ctas), dim3(kStreamKThreads), smem_b, stream,
            W.q_tiles, W.s_tiles, W.n_row_tiles, W.n_k128_tiles, W.n_k256_tiles,
            W.p6_base_off, x_sub, plan, ws->d_partials);
      } else if (m_cur <= 16) {
        constexpr size_t smem_b = detail::streamk_w4a4_mb_smem_bytes<2, P6>();
        static_assert(smem_b <= kMaxOptInSmemBytes, "W4A4 M<=16 SMEM exceeds 99 KiB!");
        auto kfn = detail::k_streamk_w4a4_mb<2, P6, L2N, USE_PDL>;
        cudaError_t err = ptx::ensure_optin_smem(kfn, static_cast<int>(smem_b), stream);
        if (err != cudaSuccess) return err;
        return ptx::launch_maybe_pdl<USE_PDL>(
            kfn, dim3(n_ctas), dim3(kStreamKThreads), smem_b, stream,
            W.q_tiles, W.s_tiles, W.n_row_tiles, W.n_k128_tiles, W.n_k256_tiles,
            W.p6_base_off, xq_cur, xs_cur, m_cur, x_nv.K_pad, plan, ws->d_partials);
      } else if (m_cur <= 32) {
        constexpr size_t smem_b = detail::streamk_w4a4_mb_smem_bytes<4, P6>();
        static_assert(smem_b <= kMaxOptInSmemBytes, "W4A4 M<=32 SMEM exceeds 99 KiB!");
        auto kfn = detail::k_streamk_w4a4_mb<4, P6, L2N, USE_PDL>;
        cudaError_t err = ptx::ensure_optin_smem(kfn, static_cast<int>(smem_b), stream);
        if (err != cudaSuccess) return err;
        return ptx::launch_maybe_pdl<USE_PDL>(
            kfn, dim3(n_ctas), dim3(kStreamKThreads), smem_b, stream,
            W.q_tiles, W.s_tiles, W.n_row_tiles, W.n_k128_tiles, W.n_k256_tiles,
            W.p6_base_off, xq_cur, xs_cur, m_cur, x_nv.K_pad, plan, ws->d_partials);
      } else {
        constexpr size_t smem_b = detail::streamk_w4a4_mb_smem_bytes<8, P6>();
        static_assert(smem_b <= kMaxOptInSmemBytes, "W4A4 M<=64 SMEM exceeds 99 KiB!");
        auto kfn = detail::k_streamk_w4a4_mb<8, P6, L2N, USE_PDL>;
        cudaError_t err = ptx::ensure_optin_smem(kfn, static_cast<int>(smem_b), stream);
        if (err != cudaSuccess) return err;
        return ptx::launch_maybe_pdl<USE_PDL>(
            kfn, dim3(n_ctas), dim3(kStreamKThreads), smem_b, stream,
            W.q_tiles, W.s_tiles, W.n_row_tiles, W.n_k128_tiles, W.n_k256_tiles,
            W.p6_base_off, xq_cur, xs_cur, m_cur, x_nv.K_pad, plan, ws->d_partials);
      }
    };

    cudaError_t err = cudaSuccess;
    if (W.is_p6) {
      if (l2_normal) err = dispatch(std::true_type{}, std::true_type{});
      else           err = dispatch(std::true_type{}, std::false_type{});
    } else {
      if (l2_normal) err = dispatch(std::false_type{}, std::true_type{});
      else           err = dispatch(std::false_type{}, std::false_type{});
    }
    if (err != cudaSuccess) return err;

    err = detail::launch_pairwise_reducer<true, USE_PDL>(
        ws->d_partials, m_cur, W.N, n_n_tiles, plan, W.seg_desc, s2_cur,
        out_scale, y_bf_cur, y_f3_cur, stream);
    if (err != cudaSuccess) return err;
  }
  return cudaSuccess;
}

// =============================================================================
// LM-Head Softcap Helper + Chunked Stream-K W4A16 LM-Head Dispatcher
//   Handles V = 202,048 (3,157 x 64) with L2-budget-bounded partial strips!
// =============================================================================
namespace detail {

static __global__ __launch_bounds__(256, 2)
void k_apply_logit_softcap_f32(
    float* __restrict__ logits, size_t n_elems, float pre_tanh_scale, float softcap) {
  const size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
  if (i >= n_elems) return;
  logits[i] = softcap * tanhf(logits[i] * pre_tanh_scale);
}

}  // namespace detail

template <bool USE_PDL = true>
inline cudaError_t lm_head_streamk_w4a16(
    const glimmer_tc::Nvfp4Matrix& W_lm,
    const __nv_bfloat16* hidden_bf16,
    int32_t M,
    StreamKWorkspace* ws,
    const GlimmerL2InversionPolicy* l2_policy,
    float* logits_f32,
    cudaStream_t stream = nullptr,
    bool apply_softcap = false,
    float logit_scale = glimmer_tc::kGlimmerLogitScale,
    float softcap = glimmer_tc::kGlimmerLogitSoftcap,
    int32_t ctas_override = 0) {
  if (M <= 0 || W_lm.N <= 0 || W_lm.K <= 0 || hidden_bf16 == nullptr ||
      logits_f32 == nullptr || ws == nullptr || ws->d_partials == nullptr) {
    return cudaErrorInvalidValue;
  }
  const SplitKPlan plan = SplitKPlan::canonical_for_shape(W_lm.N, W_lm.K, 1, false);
  const int32_t n_n_tiles_total = (W_lm.n_row_tiles + 3) >> 2;
  const int32_t m_chunk_max = std::min<int32_t>(M, 64);
  const bool do_softcap = apply_softcap && (softcap > 0.0f);
  const float raw_scale = do_softcap ? 1.0f : logit_scale;

  const size_t full_need_floats = plan.partial_floats_needed(m_chunk_max, W_lm.N);
  if (full_need_floats <= ws->cap_floats) {
    cudaError_t err = gemm_streamk_w4a16<USE_PDL>(
        W_lm, hidden_bf16, M, plan, ws, l2_policy, nullptr, logits_f32,
        stream, raw_scale, ctas_override, false);
    if (err != cudaSuccess) return err;
  } else {
    // Strip along N in exact BN=64 multiples (each strip runs M=1 per token so
    // each strip requires strictly `strip_ntiles * plan.num_groups * 64` floats!)
    const size_t floats_per_ntile_m1 = static_cast<size_t>(plan.num_groups) * 64ull;
    const size_t strip_ntiles_sz = ws->cap_floats / std::max<size_t>(1ull, floats_per_ntile_m1);
    if (strip_ntiles_sz == 0) {
      std::fprintf(stderr,
                   "[glimmer_streamk] ERROR: lm_head workspace too small even for 1 BN=64 strip "
                   "(need >= %zu floats, cap = %zu)\n",
                   floats_per_ntile_m1, ws->cap_floats);
      return cudaErrorInvalidValue;
    }
    const int32_t strip_ntiles = static_cast<int32_t>(
        std::min<size_t>(strip_ntiles_sz, static_cast<size_t>(n_n_tiles_total)));
    const size_t s_tile_b = W_lm.is_p6 ? 192ull : 256ull;
    for (int32_t nt_beg = 0; nt_beg < n_n_tiles_total; nt_beg += strip_ntiles) {
      const int32_t nt_cur  = std::min<int32_t>(strip_ntiles, n_n_tiles_total - nt_beg);
      const int32_t rg_beg  = nt_beg << 2;
      const int32_t row_beg = rg_beg << 4;
      const int32_t n_cur   = std::min<int32_t>(nt_cur * 64, W_lm.N - row_beg);
      const int32_t rgs_cur = (n_cur + 15) >> 4;

      glimmer_tc::Nvfp4Matrix W_sub = W_lm;
      W_sub.q_tiles     = W_lm.q_tiles + static_cast<size_t>(rg_beg) * W_lm.n_k128_tiles * 1024ull;
      W_sub.s_tiles     = W_lm.s_tiles + static_cast<size_t>(rg_beg) * W_lm.n_k256_tiles * s_tile_b;
      W_sub.N           = n_cur;
      W_sub.n_row_tiles = rgs_cur;
      W_sub.seg_desc    = slice_segment_scale2_desc(W_lm.seg_desc, row_beg, n_cur);

      if (M == 1) {
        cudaError_t err = gemm_streamk_w4a16<USE_PDL>(
            W_sub, hidden_bf16, 1, plan, ws, l2_policy, nullptr, logits_f32 + row_beg,
            stream, raw_scale, ctas_override, false);
        if (err != cudaSuccess) return err;
      } else {
        for (int32_t m = 0; m < M; ++m) {
          cudaError_t err = gemm_streamk_w4a16<USE_PDL>(
              W_sub, hidden_bf16 + static_cast<size_t>(m) * W_lm.K, 1, plan, ws, l2_policy,
              nullptr, logits_f32 + static_cast<size_t>(m) * W_lm.N + row_beg,
              stream, raw_scale, ctas_override, false);
          if (err != cudaSuccess) return err;
        }
      }
    }
  }

  if (do_softcap) {
    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(W_lm.N);
    const dim3 grid(static_cast<uint32_t>((total + 255) / 256));
    detail::k_apply_logit_softcap_f32<<<grid, dim3(256), 0, stream>>>(
        logits_f32, total, logit_scale / softcap, softcap);
    return cudaGetLastError();
  }
  return cudaSuccess;
}

// =============================================================================
// [F5-1] <1.8 s Roofline Hardware Fingerprinter (`GlimmerRooflineProfile`)
// =============================================================================

struct GlimmerRooflineProfile {
  char     gpu_uuid[64]        = {};
  char     device_name[256]    = {};
  int32_t  device_id           = 0;
  int32_t  sm_arch_tag         = 121;
  int32_t  sm_count            = 48;
  size_t   l2_bytes            = 24ULL << 20;
  size_t   l2_persist_budget   = 12ULL << 20;
  double   sustained_bw_gbs    = 0.0;
  double   peak_fp4_tflops     = 0.0;
  double   peak_bf16_tflops    = 0.0;
  int32_t  optimal_splitk_o    = 8;
  int32_t  optimal_splitk_qkv  = 8;
  int32_t  optimal_splitk_down = 12;
  int32_t  optimal_m_ridge     = 16;
  double   probe_elapsed_ms    = 0.0;
  uint32_t schema_version      = 1u;

  inline std::string to_json() const {
    std::ostringstream oss;
    oss << "{\n"
        << "  \"schema_version\": " << schema_version << ",\n"
        << "  \"gpu_uuid\": \"" << gpu_uuid << "\",\n"
        << "  \"device_name\": \"" << device_name << "\",\n"
        << "  \"device_id\": " << device_id << ",\n"
        << "  \"sm_arch_tag\": " << sm_arch_tag << ",\n"
        << "  \"sm_count\": " << sm_count << ",\n"
        << "  \"l2_bytes\": " << l2_bytes << ",\n"
        << "  \"l2_persist_budget\": " << l2_persist_budget << ",\n"
        << "  \"sustained_bw_gbs\": " << sustained_bw_gbs << ",\n"
        << "  \"peak_fp4_tflops\": " << peak_fp4_tflops << ",\n"
        << "  \"peak_bf16_tflops\": " << peak_bf16_tflops << ",\n"
        << "  \"optimal_splitk_o\": " << optimal_splitk_o << ",\n"
        << "  \"optimal_splitk_qkv\": " << optimal_splitk_qkv << ",\n"
        << "  \"optimal_splitk_down\": " << optimal_splitk_down << ",\n"
        << "  \"optimal_m_ridge\": " << optimal_m_ridge << ",\n"
        << "  \"probe_elapsed_ms\": " << probe_elapsed_ms << "\n"
        << "}\n";
    return oss.str();
  }

  static inline bool parse_json_str(const std::string& js, const char* key, char* dst, size_t cap) {
    const std::string pat = std::string("\"") + key + "\"";
    const size_t k = js.find(pat);
    if (k == std::string::npos) return false;
    const size_t colon = js.find(':', k + pat.size());
    if (colon == std::string::npos) return false;
    const size_t q0 = js.find('"', colon + 1);
    if (q0 == std::string::npos) return false;
    const size_t q1 = js.find('"', q0 + 1);
    if (q1 == std::string::npos) return false;
    const size_t len = std::min<size_t>(cap - 1, q1 - (q0 + 1));
    std::memcpy(dst, js.data() + q0 + 1, len);
    dst[len] = '\0';
    return true;
  }

  static inline bool parse_json_num(const std::string& js, const char* key, double& out) {
    const std::string pat = std::string("\"") + key + "\"";
    const size_t k = js.find(pat);
    if (k == std::string::npos) return false;
    const size_t colon = js.find(':', k + pat.size());
    if (colon == std::string::npos) return false;
    char* endp = nullptr;
    out = std::strtod(js.c_str() + colon + 1, &endp);
    return (endp != js.c_str() + colon + 1);
  }

  static inline bool from_json(const std::string& js, GlimmerRooflineProfile* out) {
    if (!out) return false;
    GlimmerRooflineProfile p{};
    if (!parse_json_str(js, "gpu_uuid", p.gpu_uuid, sizeof(p.gpu_uuid))) return false;
    (void)parse_json_str(js, "device_name", p.device_name, sizeof(p.device_name));
    double v = 0.0;
    if (parse_json_num(js, "schema_version", v))      p.schema_version      = static_cast<uint32_t>(v);
    if (parse_json_num(js, "device_id", v))           p.device_id           = static_cast<int32_t>(v);
    if (parse_json_num(js, "sm_arch_tag", v))         p.sm_arch_tag         = static_cast<int32_t>(v);
    if (parse_json_num(js, "sm_count", v))            p.sm_count            = static_cast<int32_t>(v);
    if (parse_json_num(js, "l2_bytes", v))            p.l2_bytes            = static_cast<size_t>(v);
    if (parse_json_num(js, "l2_persist_budget", v))   p.l2_persist_budget   = static_cast<size_t>(v);
    if (parse_json_num(js, "sustained_bw_gbs", v))    p.sustained_bw_gbs    = v;
    if (parse_json_num(js, "peak_fp4_tflops", v))     p.peak_fp4_tflops     = v;
    if (parse_json_num(js, "peak_bf16_tflops", v))    p.peak_bf16_tflops    = v;
    if (parse_json_num(js, "optimal_splitk_o", v))    p.optimal_splitk_o    = static_cast<int32_t>(v);
    if (parse_json_num(js, "optimal_splitk_qkv", v))  p.optimal_splitk_qkv  = static_cast<int32_t>(v);
    if (parse_json_num(js, "optimal_splitk_down", v)) p.optimal_splitk_down = static_cast<int32_t>(v);
    if (parse_json_num(js, "optimal_m_ridge", v))     p.optimal_m_ridge     = static_cast<int32_t>(v);
    if (parse_json_num(js, "probe_elapsed_ms", v))    p.probe_elapsed_ms    = v;
    *out = p;
    return true;
  }

  inline bool save_json(const std::string& path) const {
    std::ofstream ofs(path);
    if (!ofs.is_open()) return false;
    ofs << to_json();
    return ofs.good();
  }

  static inline bool load_json_for_uuid(
      const std::string& path, const char* expected_uuid, GlimmerRooflineProfile* out) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) return false;
    std::ostringstream oss;
    oss << ifs.rdbuf();
    GlimmerRooflineProfile tmp{};
    if (!from_json(oss.str(), &tmp)) return false;
    if (expected_uuid != nullptr && std::strcmp(tmp.gpu_uuid, expected_uuid) != 0) return false;
    *out = tmp;
    return true;
  }
};

inline void format_cuda_uuid(const cudaUUID_t& u, char out[64]) noexcept {
  const uint8_t* b = reinterpret_cast<const uint8_t*>(u.bytes);
  std::snprintf(
      out, 64,
      "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
      b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
      b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]);
}

// Fast (<1.8s, typically ~25-60 ms!) first-boot Roofline Hardware Fingerprinter
inline cudaError_t calibrate_roofline_profile(
    GlimmerRooflineProfile* out,
    int32_t dev_id = -1,
    cudaStream_t stream = nullptr) {
  if (!out) return cudaErrorInvalidValue;
  const auto t0 = std::chrono::steady_clock::now();

  int32_t d = dev_id;
  if (d < 0) {
    if (cudaGetDevice(&d) != cudaSuccess) {
      (void)cudaGetLastError();
      d = 0;
    }
  }
  cudaDeviceProp prop{};
  cudaError_t err = cudaGetDeviceProperties(&prop, d);
  if (err != cudaSuccess) return err;

  GlimmerRooflineProfile p{};
  p.device_id   = d;
  p.sm_count    = std::max<int32_t>(1, prop.multiProcessorCount);
  p.sm_arch_tag = prop.major * 10 + prop.minor;
  p.l2_bytes    = (prop.l2CacheSize > 0) ? static_cast<size_t>(prop.l2CacheSize) : (24ULL << 20);
  format_cuda_uuid(prop.uuid, p.gpu_uuid);
  std::snprintf(p.device_name, sizeof(p.device_name), "%s", prop.name);

  GlimmerL2InversionPolicy l2pol{};
  l2pol.init(d);
  p.l2_persist_budget = l2pol.policy_budget_bytes;

  // 1. Sustained DRAM streaming read bandwidth probe (.L2::evict_first v8.b32)
  //    Buffer = max(64 MiB, 2 * L2) capped at 192 MiB -> guaranteed DRAM-bound
  const size_t probe_bytes = std::min<size_t>(
      192ULL << 20, std::max<size_t>(64ULL << 20, p.l2_bytes * 2ULL));
  const size_t n_v8 = probe_bytes >> 5;  // 32 bytes per v8.b32
  uint4* d_buf = nullptr;
  uint32_t* d_sink = nullptr;
  float* d_fsink = nullptr;
  err = cudaMalloc(&d_buf, probe_bytes);
  if (err != cudaSuccess) return err;
  err = cudaMalloc(&d_sink, 64 * sizeof(uint32_t));
  if (err != cudaSuccess) { cudaFree(d_buf); return err; }
  err = cudaMalloc(&d_fsink, sizeof(float));
  if (err != cudaSuccess) { cudaFree(d_buf); cudaFree(d_sink); return err; }
  cudaMemsetAsync(d_buf, 0x5A, probe_bytes, stream);

  cudaEvent_t e0, e1;
  cudaEventCreate(&e0);
  cudaEventCreate(&e1);

  const dim3 bw_grid(p.sm_count * 2);
  const dim3 bw_blk(256);
  // Warmup
  detail::k_probe_bw_v8_ef<<<bw_grid, bw_blk, 0, stream>>>(d_buf, n_v8, d_sink);
  detail::k_probe_bw_v8_ef<<<bw_grid, bw_blk, 0, stream>>>(d_buf, n_v8, d_sink);
  cudaStreamSynchronize(stream);

  float bw_ms[5] = {};
  for (int i = 0; i < 5; ++i) {
    cudaEventRecord(e0, stream);
    detail::k_probe_bw_v8_ef<<<bw_grid, bw_blk, 0, stream>>>(d_buf, n_v8, d_sink);
    cudaEventRecord(e1, stream);
    cudaEventSynchronize(e1);
    cudaEventElapsedTime(&bw_ms[i], e0, e1);
  }
  std::sort(bw_ms, bw_ms + 5);
  const double med_bw_s = static_cast<double>(bw_ms[2]) * 1e-3;
  p.sustained_bw_gbs = (med_bw_s > 0.0) ? (static_cast<double>(probe_bytes) / (med_bw_s * 1e9)) : 0.0;

  // 2. Register-resident Tensor Core micro-probes (W4A4 m16n8k64 & W4A16 m16n8k16)
  const dim3 tc_grid(p.sm_count * 2);
  const dim3 tc_blk(128);  // 4 warps/CTA
  const int32_t iters = 512;

  if (prop.major >= 12) {
    detail::k_probe_fp4_mma_tflops_cutlass<<<tc_grid, tc_blk, 0, stream>>>(iters, d_fsink);
    cudaStreamSynchronize(stream);
    cudaEventRecord(e0, stream);
    detail::k_probe_fp4_mma_tflops_cutlass<<<tc_grid, tc_blk, 0, stream>>>(iters, d_fsink);
    cudaEventRecord(e1, stream);
    cudaEventSynchronize(e1);
    float fp4_ms = 0.0f;
    cudaEventElapsedTime(&fp4_ms, e0, e1);
    // 4 MMAs/iter * (2 * 16 * 8 * 64 FLOPs) * 4 warps/CTA * (2 * sm_count CTAs)
    const double fp4_flops = static_cast<double>(iters) * 4.0 * (2.0 * 16.0 * 8.0 * 64.0) *
                             4.0 * static_cast<double>(p.sm_count * 2);
    p.peak_fp4_tflops = (fp4_ms > 0.0f) ? (fp4_flops / (static_cast<double>(fp4_ms) * 1e9)) : 0.0;
  }

  {
    detail::k_probe_bf16_mma_tflops_cutlass<<<tc_grid, tc_blk, 0, stream>>>(iters, d_fsink);
    cudaStreamSynchronize(stream);
    cudaEventRecord(e0, stream);
    detail::k_probe_bf16_mma_tflops_cutlass<<<tc_grid, tc_blk, 0, stream>>>(iters, d_fsink);
    cudaEventRecord(e1, stream);
    cudaEventSynchronize(e1);
    float bf16_ms = 0.0f;
    cudaEventElapsedTime(&bf16_ms, e0, e1);
    const double bf16_flops = static_cast<double>(iters) * 4.0 * (2.0 * 16.0 * 8.0 * 16.0) *
                              4.0 * static_cast<double>(p.sm_count * 2);
    p.peak_bf16_tflops = (bf16_ms > 0.0f) ? (bf16_flops / (static_cast<double>(bf16_ms) * 1e9)) : 0.0;
  }

  // 3. Canonical cross-silicon 0-ULP split-K invariants & empirically measured ridge point M*
  //    NOTE: optimal_splitk_{o,qkv,down} are FIXED architectural invariants (NOT empirically
  //    varied by micro-probe timing) because changing (G, Q) alters floating-point tree
  //    reduction order and would violate cross-silicon / cross-TP 0-ULP bitwise parity!
  //    Empirically measured fields: sustained_bw_gbs, peak_fp4_tflops, peak_bf16_tflops, optimal_m_ridge.
  p.optimal_splitk_o    = 8;   // Canonical invariant: 8 x 512 (exact TP=1/2/4 0 ULP + 100% 170-SM)
  p.optimal_splitk_qkv  = 8;   // Canonical invariant: [7,6,7,6,7,6,7,6]*128 (100% 170-SM even at TP=4!)
  p.optimal_splitk_down = 12;  // Canonical invariant: 12 x 1664 (exact TP=4 3x1664=4992, 0 ULP!)

  // Ridge batch size M* for Planar-P6 (4.375 bpw = 0.546875 B/weight, 2 FLOPs/weight/token):
  //   M* = (peak_bf16_tflops * 1e3 / sustained_bw_gbs) * (0.546875 / 2.0)
  const double ref_tflops = (p.peak_bf16_tflops > 0.0) ? p.peak_bf16_tflops : p.peak_fp4_tflops;
  const double ai_ridge = (p.sustained_bw_gbs > 0.0) ? ((ref_tflops * 1000.0) / p.sustained_bw_gbs) : 64.0;
  const int32_t raw_m_ridge = std::max<int32_t>(1, static_cast<int32_t>(std::ceil(ai_ridge * (0.546875 * 0.5))));
  // Round to nearest standard Glimmer execution bucket in {16, 32, 64, 128, 256}
  if (raw_m_ridge <= 24)       p.optimal_m_ridge = 16;
  else if (raw_m_ridge <= 48)  p.optimal_m_ridge = 32;
  else if (raw_m_ridge <= 96)  p.optimal_m_ridge = 64;
  else if (raw_m_ridge <= 192) p.optimal_m_ridge = 128;
  else                         p.optimal_m_ridge = 256;

  cudaEventDestroy(e0);
  cudaEventDestroy(e1);
  cudaFree(d_buf);
  cudaFree(d_sink);
  cudaFree(d_fsink);

  const auto t1 = std::chrono::steady_clock::now();
  p.probe_elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  *out = p;
  return cudaSuccess;
}
