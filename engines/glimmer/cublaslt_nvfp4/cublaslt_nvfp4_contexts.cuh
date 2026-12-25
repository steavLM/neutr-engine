// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/glimmer/strata_glimmer_cublaslt_nvfp4.cuh (inside namespace glimmer_cublaslt_nvfp4).
// =============================================================================
// 6. cuBLASLt NVFP4 Model Context (kept for RTX 5090 sm_120a NEUTR_SM120_CUBLASLT_MLP=1)
//   - Pre-swizzles & owns MLP projections (GateUp, Down) on sm_120a when opted in
//     (and optional attention / LM-head views if requested by caller).
//   - Supports ALL M = 1..max_M (up to M=4096 prefill!) with M_pad = select_m_pad(M)
//     and small-M algo pinning for 64/64 BIT-EXACT M=1 AR vs TREE16 vs OMNI64!
//   - Dedicated per-K activation buffers (`act_h` 6656, `act_q` 4096, `act_i` 19968),
//     `d_row_s2` for 1-pass rowwise dynamic scaling, and `d_lm_logits_bf16` [64, V].
//   - Clean `destroy()` in destructor with zero VRAM leaks.
// =============================================================================

struct Sm120LayerWeights {
  CublasLtNvfp4Weight W_qkvg{};    // [8704, 6656] QKVGate (or [7168, 6656] QKV)
  CublasLtNvfp4Weight W_o{};       // [6656, 4096] O_proj
  CublasLtNvfp4Weight W_gateup{};  // [39936, 6656] Gate+Up
  CublasLtNvfp4Weight W_down{};    // [6656, 19968] Down
};

class Sm120CublasLtContext {
 public:
  Sm120CublasLtContext() = default;
  ~Sm120CublasLtContext() { destroy(); }

  Sm120CublasLtContext(const Sm120CublasLtContext&) = delete;
  Sm120CublasLtContext& operator=(const Sm120CublasLtContext&) = delete;

  cublasStatus_t init(
      int32_t num_layers,
      int32_t max_M             = 1024,
      int32_t hidden_size       = 6656,
      int32_t attn_q_dim        = 4096,
      int32_t inter_size        = 19968,
      int32_t vocab_size        = 202048,
      int32_t max_lm_M          = 64,
      bool    enable_attn       = true,
      bool    enable_lmhead     = true,
      size_t  workspace_bytes   = kSm120WorkspaceBytes,
      float   attn_static_s2    = kDefaultAttnStaticS2,
      bool    pin_small_m_algo  = true) {
    destroy();
    if (num_layers <= 0 || max_M < 16 || (hidden_size & 15) != 0 ||
        (attn_q_dim & 15) != 0 || (inter_size & 15) != 0 || vocab_size <= 0) {
      return CUBLAS_STATUS_INVALID_VALUE;
    }

    cublasStatus_t st = engine_.init(workspace_bytes, /*prewarm_glimmer15=*/true, pin_small_m_algo);
    if (st != CUBLAS_STATUS_SUCCESS) return st;

    const int32_t alloc_M = std::max<int32_t>(16, pad_m_16(max_M));
    if (act_h_.allocate(alloc_M, hidden_size) != cudaSuccess ||
        act_i_.allocate(alloc_M, inter_size)  != cudaSuccess) {
      destroy();
      return CUBLAS_STATUS_ALLOC_FAILED;
    }
    scratch_bytes_ = workspace_bytes +
        static_cast<size_t>(alloc_M) * static_cast<size_t>(hidden_size >> 1) + sf_128x4_bytes(alloc_M, hidden_size) + 8ull +
        static_cast<size_t>(alloc_M) * static_cast<size_t>(inter_size >> 1)  + sf_128x4_bytes(alloc_M, inter_size)  + 8ull;

    if (enable_attn) {
      if (act_q_.allocate(alloc_M, attn_q_dim) != cudaSuccess) {
        destroy();
        return CUBLAS_STATUS_ALLOC_FAILED;
      }
      scratch_bytes_ +=
          static_cast<size_t>(alloc_M) * static_cast<size_t>(attn_q_dim >> 1) +
          sf_128x4_bytes(alloc_M, attn_q_dim) + 8ull;
    }

    if (cudaMalloc(&d_row_s2_, static_cast<size_t>(alloc_M) * sizeof(float)) != cudaSuccess) {
      destroy();
      return CUBLAS_STATUS_ALLOC_FAILED;
    }
    scratch_bytes_ += static_cast<size_t>(alloc_M) * sizeof(float);

    if (enable_lmhead && max_lm_M > 0) {
      const int32_t lm_m = std::max<int32_t>(16, pad_m_16(max_lm_M));
      const size_t  lm_bytes = static_cast<size_t>(lm_m) * static_cast<size_t>(vocab_size) * sizeof(__nv_bfloat16);
      if (cudaMalloc(&d_lm_logits_bf16_, lm_bytes) != cudaSuccess) {
        destroy();
        return CUBLAS_STATUS_ALLOC_FAILED;
      }
      max_lm_M_ = lm_m;
      scratch_bytes_ += lm_bytes;
    }

    layers_.assign(static_cast<size_t>(num_layers), Sm120LayerWeights{});
    num_layers_     = num_layers;
    max_M_          = alloc_M;
    H_              = hidden_size;
    Q_              = attn_q_dim;
    I_              = inter_size;
    V_              = vocab_size;
    enable_attn_    = enable_attn;
    enable_lmhead_  = enable_lmhead;
    attn_static_s2_ = attn_static_s2;
    initialized_    = true;
    return CUBLAS_STATUS_SUCCESS;
  }

  void destroy() {
    for (auto& L : layers_) {
      CublasLtNvfp4Engine::free_weight(L.W_qkvg);
      CublasLtNvfp4Engine::free_weight(L.W_o);
      CublasLtNvfp4Engine::free_weight(L.W_gateup);
      CublasLtNvfp4Engine::free_weight(L.W_down);
    }
    layers_.clear();
    CublasLtNvfp4Engine::free_weight(W_lmhead_);
    act_h_.free_buffers();
    act_q_.free_buffers();
    act_i_.free_buffers();
    if (d_row_s2_)         { cudaFree(d_row_s2_);         d_row_s2_         = nullptr; }
    if (d_lm_logits_bf16_) { cudaFree(d_lm_logits_bf16_); d_lm_logits_bf16_ = nullptr; }
    engine_.destroy();
    num_layers_    = 0;
    max_M_         = 0;
    max_lm_M_      = 0;
    H_ = Q_ = I_ = V_ = 0;
    weight_bytes_  = 0;
    scratch_bytes_ = 0;
    initialized_   = false;
  }

  // ---------------------------------------------------------------------------
  // Weight Pre-Swizzle Helpers (Planar-P6/P8 or Linear NVFP4)
  // ---------------------------------------------------------------------------

  cudaError_t prepare_layer_qkvg_from_planar(
      int32_t il,
      const uint8_t* d_q_tiles, const uint8_t* d_s_tiles,
      int32_t N, int32_t K, uint8_t is_p6, uint8_t p6_base_off,
      uint8_t num_segs, const int32_t* seg_end, const float* seg_s2,
      cudaStream_t stream = nullptr, float input_scale = 0.0f) {
    if (!initialized_ || !enable_attn_ || il < 0 || il >= num_layers_) return cudaErrorInvalidValue;
    const float s0 = (num_segs > 0 && seg_s2) ? seg_s2[0] : 1.0f;
    CublasLtNvfp4Engine::free_weight(layers_[il].W_qkvg);
    cudaError_t err = CublasLtNvfp4Engine::prepare_weight_from_planar(
        d_q_tiles, d_s_tiles, N, K, is_p6, p6_base_off, s0, layers_[il].W_qkvg, stream, input_scale);
    if (err != cudaSuccess) return err;
    layers_[il].W_qkvg.set_segments(num_segs, seg_end, seg_s2);
    weight_bytes_ += layers_[il].W_qkvg.total_bytes();
    return cudaSuccess;
  }

  cudaError_t prepare_layer_o_from_planar(
      int32_t il,
      const uint8_t* d_q_tiles, const uint8_t* d_s_tiles,
      int32_t N, int32_t K, uint8_t is_p6, uint8_t p6_base_off,
      float scale_2, cudaStream_t stream = nullptr, float input_scale = 0.0f) {
    if (!initialized_ || !enable_attn_ || il < 0 || il >= num_layers_) return cudaErrorInvalidValue;
    CublasLtNvfp4Engine::free_weight(layers_[il].W_o);
    cudaError_t err = CublasLtNvfp4Engine::prepare_weight_from_planar(
        d_q_tiles, d_s_tiles, N, K, is_p6, p6_base_off, scale_2, layers_[il].W_o, stream, input_scale);
    if (err != cudaSuccess) return err;
    weight_bytes_ += layers_[il].W_o.total_bytes();
    return cudaSuccess;
  }

  cudaError_t prepare_layer_gateup_from_planar(
      int32_t il,
      const uint8_t* d_q_tiles, const uint8_t* d_s_tiles,
      int32_t N, int32_t K, uint8_t is_p6, uint8_t p6_base_off,
      uint8_t num_segs, const int32_t* seg_end, const float* seg_s2,
      cudaStream_t stream = nullptr, float input_scale = 0.0f) {
    if (!initialized_ || il < 0 || il >= num_layers_) return cudaErrorInvalidValue;
    const float s0 = (num_segs > 0 && seg_s2) ? seg_s2[0] : 1.0f;
    CublasLtNvfp4Engine::free_weight(layers_[il].W_gateup);
    cudaError_t err = CublasLtNvfp4Engine::prepare_weight_from_planar(
        d_q_tiles, d_s_tiles, N, K, is_p6, p6_base_off, s0, layers_[il].W_gateup, stream, input_scale);
    if (err != cudaSuccess) return err;
    layers_[il].W_gateup.set_segments(num_segs, seg_end, seg_s2);
    weight_bytes_ += layers_[il].W_gateup.total_bytes();
    return cudaSuccess;
  }

  cudaError_t prepare_layer_down_from_planar(
      int32_t il,
      const uint8_t* d_q_tiles, const uint8_t* d_s_tiles,
      int32_t N, int32_t K, uint8_t is_p6, uint8_t p6_base_off,
      float scale_2, cudaStream_t stream = nullptr, float input_scale = 0.0f) {
    if (!initialized_ || il < 0 || il >= num_layers_) return cudaErrorInvalidValue;
    CublasLtNvfp4Engine::free_weight(layers_[il].W_down);
    cudaError_t err = CublasLtNvfp4Engine::prepare_weight_from_planar(
        d_q_tiles, d_s_tiles, N, K, is_p6, p6_base_off, scale_2, layers_[il].W_down, stream, input_scale);
    if (err != cudaSuccess) return err;
    weight_bytes_ += layers_[il].W_down.total_bytes();
    return cudaSuccess;
  }

  cudaError_t prepare_lmhead_from_planar(
      const uint8_t* d_q_tiles, const uint8_t* d_s_tiles,
      int32_t N, int32_t K, uint8_t is_p6, uint8_t p6_base_off,
      float scale_2, cudaStream_t stream = nullptr, float input_scale = 0.0f) {
    if (!initialized_ || !enable_lmhead_) return cudaErrorInvalidValue;
    CublasLtNvfp4Engine::free_weight(W_lmhead_);
    cudaError_t err = CublasLtNvfp4Engine::prepare_weight_from_planar(
        d_q_tiles, d_s_tiles, N, K, is_p6, p6_base_off, scale_2, W_lmhead_, stream, input_scale);
    if (err != cudaSuccess) return err;
    weight_bytes_ += W_lmhead_.total_bytes();
    return cudaSuccess;
  }

  // Linear NVFP4 weight prep (for unit tests & direct row-major loaders)
  cudaError_t prepare_layer_from_linear(
      int32_t il,
      const uint8_t* wq_qkv, const uint8_t* ws_qkv, int32_t N_qkv, float s2_qkv,
      const uint8_t* wq_o,   const uint8_t* ws_o,   float s2_o,
      const uint8_t* wq_gu,  const uint8_t* ws_gu,  float s2_gu, float in_s2_gu,
      const uint8_t* wq_dn,  const uint8_t* ws_dn,  float s2_dn, float in_s2_dn,
      cudaStream_t stream = nullptr, bool copy_q = false) {
    if (!initialized_ || il < 0 || il >= num_layers_) return cudaErrorInvalidValue;
    cudaError_t err = cudaSuccess;
    if (enable_attn_ && wq_qkv && ws_qkv) {
      CublasLtNvfp4Engine::free_weight(layers_[il].W_qkvg);
      err = CublasLtNvfp4Engine::prepare_weight_from_linear(
          wq_qkv, ws_qkv, N_qkv, H_, s2_qkv, layers_[il].W_qkvg, stream, 0.0f, copy_q);
      if (err != cudaSuccess) return err;
      weight_bytes_ += layers_[il].W_qkvg.total_bytes();
    }
    if (enable_attn_ && wq_o && ws_o) {
      CublasLtNvfp4Engine::free_weight(layers_[il].W_o);
      err = CublasLtNvfp4Engine::prepare_weight_from_linear(
          wq_o, ws_o, H_, Q_, s2_o, layers_[il].W_o, stream, 0.0f, copy_q);
      if (err != cudaSuccess) return err;
      weight_bytes_ += layers_[il].W_o.total_bytes();
    }
    if (wq_gu && ws_gu) {
      CublasLtNvfp4Engine::free_weight(layers_[il].W_gateup);
      err = CublasLtNvfp4Engine::prepare_weight_from_linear(
          wq_gu, ws_gu, 2 * I_, H_, s2_gu, layers_[il].W_gateup, stream, in_s2_gu, copy_q);
      if (err != cudaSuccess) return err;
      weight_bytes_ += layers_[il].W_gateup.total_bytes();
    }
    if (wq_dn && ws_dn) {
      CublasLtNvfp4Engine::free_weight(layers_[il].W_down);
      err = CublasLtNvfp4Engine::prepare_weight_from_linear(
          wq_dn, ws_dn, H_, I_, s2_dn, layers_[il].W_down, stream, in_s2_dn, copy_q);
      if (err != cudaSuccess) return err;
      weight_bytes_ += layers_[il].W_down.total_bytes();
    }
    return cudaSuccess;
  }

  // One-time live GPU micro-autotune on layer 0 + LMHead (ZERO extra VRAM!)
  // Sweeps up to 32 candidates across M={16, 128, 256, 512, 1024, 2048, 4096}
  // (skipping unreachable >max_M_ buckets and duplicate shapes) while keeping
  // M in {32, 48, 64} pinned to M=16's winning cublasLtMatmulAlgo_t.
  void autotune_layer0(
      __nv_bfloat16* d_qkvg_scratch,
      __nv_bfloat16* d_sub_scratch,
      __nv_bfloat16* d_gateup_scratch,
      cudaStream_t stream = nullptr,
      bool tune_prefill_1024 = true,
      int32_t max_tune_M = 0) {
    if (!initialized_ || num_layers_ <= 0) return;
    static constexpr int32_t kTuneMBuckets[] = {16, 128, 256, 512, 1024, 2048, 4096};
    const int32_t eff_max_M = (max_tune_M > 0) ? std::min<int32_t>(max_tune_M, max_M_) : max_M_;
    const auto t0 = std::chrono::steady_clock::now();
    std::fprintf(stderr, "[sm120-lt] autotune ws=%zu MiB max_M=%d prefill=%d max_cands=32\n",
                 engine_.workspace_bytes() >> 20, eff_max_M, tune_prefill_1024 ? 1 : 0);

    struct TunedKey { int32_t N; int32_t K; int32_t M; };
    std::vector<TunedKey> seen;
    seen.reserve(40);
    int32_t tuned_count = 0;

    auto tune_shape = [&](const char* name, const CublasLtNvfp4Weight& W,
                          const CublasLtNvfp4Act& act, __nv_bfloat16* d_out, int32_t m_cap) {
      if (!W.d_q || !act.d_q || !d_out) return;
      for (int32_t m : kTuneMBuckets) {
        if (m > 16 && !tune_prefill_1024) continue;
        if (m > m_cap || m > act.max_M) continue;
        bool dup = false;
        for (const auto& k : seen) {
          if (k.N == W.N && k.K == W.K && k.M == m) { dup = true; break; }
        }
        if (dup) continue;
        seen.push_back(TunedKey{W.N, W.K, m});
        CublasLtNvfp4Engine::AutotuneStats st{};
        const int32_t iters = (m <= 64) ? 6 : 4;
        (void)engine_.autotune_shape_with_weight(
            W, act, d_out, m, false, stream, 32, iters, &st);
        ++tuned_count;
        if (st.updated) {
          std::fprintf(stderr,
                       "[sm120-lt]   %-7s [%6dx%5d] M=%4d %.4f ms id=%d tile=%u splitk=%d red=%u ws=%zu KiB cands=%d/%d%s\n",
                       name, W.N, W.K, m, st.best_ms, st.algo_id, st.tile_id,
                       st.splitk, st.red_scheme, st.ws_bytes >> 10,
                       st.cands_tested, st.cands_returned,
                       (m == 16 && st.pinned_ok) ? " pinned={32,48,64}" : "");
        } else {
          std::fprintf(stderr,
                       "[sm120-lt]   %-7s [%6dx%5d] M=%4d no-update (cands=%d/%d)\n",
                       name, W.N, W.K, m, st.cands_tested, st.cands_returned);
        }
      }
    };

    const auto& L0 = layers_[0];
    if (enable_attn_ && L0.W_qkvg.d_q && d_qkvg_scratch) {
      tune_shape("QKVGate", L0.W_qkvg, act_h_, d_qkvg_scratch, eff_max_M);
    }
    if (enable_attn_ && L0.W_o.d_q && d_sub_scratch && act_q_.d_q) {
      tune_shape("O", L0.W_o, act_q_, d_sub_scratch, eff_max_M);
    }
    if (L0.W_gateup.d_q && d_gateup_scratch) {
      tune_shape("GateUp", L0.W_gateup, act_h_, d_gateup_scratch, eff_max_M);
    }
    if (L0.W_down.d_q && d_sub_scratch) {
      tune_shape("Down", L0.W_down, act_i_, d_sub_scratch, eff_max_M);
    }
    if (enable_lmhead_ && W_lmhead_.d_q && d_lm_logits_bf16_ && max_lm_M_ >= 16) {
      tune_shape("LMHead", W_lmhead_, act_h_, d_lm_logits_bf16_, 16);
    }
    const double total_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[sm120-lt] autotune done: %d shapes in %.1f ms\n", tuned_count, total_ms);
  }

  // ---------------------------------------------------------------------------
  // Runtime Dispatch (ALL M = 1..max_M, 100% CUDA Graph Capture Safe!)
  // ---------------------------------------------------------------------------

  // QKVGate [8704, 6656] (or QKV [7168, 6656]) for ALL M >= 1.
  // Wave 10.6 default `attn_static_s2_ = 0.0f` uses 1-pass rowwise dynamic `d_row_s2_`
  // (100% row-independent M=1 == M=16 == M=64, zero UE4M3 underflow, zero clipping!).
  // `skip_rowwise_rescale=true` defers `d_row_s2_` + 4-segment rescale into
  // `k_fused_qknorm_rope_kvstore` (including in-place gate slice rescale).
  cublasStatus_t qkvg_bf16(
      int32_t il,
      const __nv_bfloat16* d_x_norm,
      __nv_bfloat16* d_qkvg_out,
      int32_t M,
      int32_t M_out_cap,
      cudaStream_t stream = nullptr,
      bool pre_quantized_act_h = false,
      bool skip_rowwise_rescale = false) {
    if (!initialized_ || !enable_attn_ || il < 0 || il >= num_layers_) return CUBLAS_STATUS_NOT_INITIALIZED;
    const auto& W = layers_[il].W_qkvg;
    if (!W.d_q || !d_qkvg_out || (!d_x_norm && !pre_quantized_act_h) || M <= 0 || M > max_M_) {
      return CUBLAS_STATUS_INVALID_VALUE;
    }
    const int32_t cap   = (M_out_cap > 0) ? std::min<int32_t>(M_out_cap, max_M_) : M;
    const int32_t M_eff = CublasLtNvfp4Engine::select_m_pad(M, cap);
    const float   s2    = (!pre_quantized_act_h && W.input_scale > 0.0f) ? W.input_scale : attn_static_s2_;

    if (s2 > 0.0f) {
      if (!pre_quantized_act_h) {
        if (engine_.quantize_bf16_to_nvfp4_128x4(d_x_norm, act_h_, M, W.K, s2, W.scale_2, stream, M_eff) != cudaSuccess) {
          return CUBLAS_STATUS_EXECUTION_FAILED;
        }
      }
      cublasStatus_t st = engine_.matmul_host_alpha(W, act_h_, d_qkvg_out, M_eff, s2 * W.scale_2, stream);
      if (st != CUBLAS_STATUS_SUCCESS) return st;
      return maybe_rescale_segments(W, d_qkvg_out, M, nullptr, stream);
    }

    // Rowwise dynamic mode (100% row-independent M=1 vs M=16 vs M=64!)
    if (!pre_quantized_act_h) {
      if (engine_.quantize_bf16_to_nvfp4_rowwise_128x4(d_x_norm, act_h_, d_row_s2_, M, W.K, stream, M_eff) != cudaSuccess) {
        return CUBLAS_STATUS_EXECUTION_FAILED;
      }
    }
    cublasStatus_t st = engine_.matmul_host_alpha(W, act_h_, d_qkvg_out, M_eff, W.scale_2, stream);
    if (st != CUBLAS_STATUS_SUCCESS) return st;
    if (skip_rowwise_rescale) {
      return CUBLAS_STATUS_SUCCESS;
    }
    return maybe_rescale_segments(W, d_qkvg_out, M, d_row_s2_, stream);
  }

  // O_proj [6656, 4096] for ALL M >= 1 using dedicated `act_q_` (K=4096).
  // Wave 10.6 P2-4: `skip_rowwise_rescale=true` defers `d_row_s2_` multiply into the immediately
  // following `fused_postnorm_res_prenorm_to_act_h(..., d_row_s2_ptr())` (deletes 52 launches/rd!).
  cublasStatus_t o_proj_bf16(
      int32_t il,
      const __nv_bfloat16* d_attn_out,
      __nv_bfloat16* d_sub_out,
      int32_t M,
      int32_t M_out_cap,
      cudaStream_t stream = nullptr,
      bool skip_rowwise_rescale = false) {
    if (!initialized_ || !enable_attn_ || il < 0 || il >= num_layers_) return CUBLAS_STATUS_NOT_INITIALIZED;
    const auto& W = layers_[il].W_o;
    if (!W.d_q || !act_q_.d_q || !d_attn_out || !d_sub_out || M <= 0 || M > max_M_) {
      return CUBLAS_STATUS_INVALID_VALUE;
    }
    const int32_t cap   = (M_out_cap > 0) ? std::min<int32_t>(M_out_cap, max_M_) : M;
    const int32_t M_eff = CublasLtNvfp4Engine::select_m_pad(M, cap);
    const float   s2    = (W.input_scale > 0.0f) ? W.input_scale : attn_static_s2_;

    if (s2 > 0.0f) {
      if (engine_.quantize_bf16_to_nvfp4_128x4(d_attn_out, act_q_, M, W.K, s2, W.scale_2, stream, M_eff) != cudaSuccess) {
        return CUBLAS_STATUS_EXECUTION_FAILED;
      }
      return engine_.matmul_host_alpha(W, act_q_, d_sub_out, M_eff, s2 * W.scale_2, stream);
    }

    if (engine_.quantize_bf16_to_nvfp4_rowwise_128x4(d_attn_out, act_q_, d_row_s2_, M, W.K, stream, M_eff) != cudaSuccess) {
      return CUBLAS_STATUS_EXECUTION_FAILED;
    }
    cublasStatus_t st = engine_.matmul_host_alpha(W, act_q_, d_sub_out, M_eff, W.scale_2, stream);
    if (st != CUBLAS_STATUS_SUCCESS) return st;
    if (skip_rowwise_rescale && W.num_segments <= 1u && W.has_two_segs == 0u) {
      return CUBLAS_STATUS_SUCCESS;
    }
    return maybe_rescale_segments(W, d_sub_out, M, d_row_s2_, stream);
  }

  // Fused GateUp [39936, 6656] -> SwiGLU+NVFP4 -> Down [6656, 19968] for ALL M >= 1!
  // Wave 10.6: 100% row-independent (Row0Diffs == 0 across M=1, 16, 32, 64) in BOTH
  // QAT static mode AND dynamic per-row A4 mode (`dyn_a4=true` or uncalibrated `input_scale=0`)!
  cublasStatus_t mlp_swiglu_bf16(
      int32_t il,
      const __nv_bfloat16* d_x_norm,
      __nv_bfloat16* d_gateup_buf,
      __nv_bfloat16* d_sub_out,
      int32_t M,
      int32_t M_out_cap,
      bool dyn_a4 = false,
      __nv_bfloat16* d_mlp_act_opt = nullptr,
      cudaStream_t stream = nullptr,
      bool pre_quantized_act_h = false) {
    if (!initialized_ || il < 0 || il >= num_layers_) return CUBLAS_STATUS_NOT_INITIALIZED;
    const auto& W_gu = layers_[il].W_gateup;
    const auto& W_dn = layers_[il].W_down;
    if (!W_gu.d_q || !W_dn.d_q || !d_gateup_buf || !d_sub_out ||
        (!d_x_norm && !pre_quantized_act_h) || M <= 0 || M > max_M_) {
      return CUBLAS_STATUS_INVALID_VALUE;
    }

    const int32_t cap   = (M_out_cap > 0) ? std::min<int32_t>(M_out_cap, max_M_) : M;
    const int32_t M_eff = CublasLtNvfp4Engine::select_m_pad(M, cap);
    const float gu_s2 = (!dyn_a4 && W_gu.input_scale > 0.0f) ? W_gu.input_scale : 0.0f;
    const float dn_s2 = (!dyn_a4 && W_dn.input_scale > 0.0f) ? W_dn.input_scale : 0.0f;
    const float up_ratio =
        ((W_gu.has_two_segs || W_gu.num_segments >= 2u) && W_gu.scale_2 > 0.0f)
            ? (W_gu.scale_2_seg1 / W_gu.scale_2)
            : 1.0f;

    // Fast path: QAT calibrated static scales for BOTH GateUp and Down (0 extra rescale launches!)
    if (gu_s2 > 0.0f && dn_s2 > 0.0f) {
      if (!pre_quantized_act_h) {
        if (engine_.quantize_bf16_to_nvfp4_128x4(d_x_norm, act_h_, M, W_gu.K, gu_s2, W_gu.scale_2, stream, M_eff) != cudaSuccess) {
          return CUBLAS_STATUS_EXECUTION_FAILED;
        }
      }
      cublasStatus_t st = engine_.matmul_host_alpha(W_gu, act_h_, d_gateup_buf, M_eff, gu_s2 * W_gu.scale_2, stream);
      if (st != CUBLAS_STATUS_SUCCESS) return st;
      if (engine_.fused_gate_up_swiglu_to_nvfp4_128x4(
              d_gateup_buf, act_i_, M, W_dn.K, dn_s2, W_dn.scale_2,
              1.0f, up_ratio, stream, M_eff, d_mlp_act_opt) != cudaSuccess) {
        return CUBLAS_STATUS_EXECUTION_FAILED;
      }
      return engine_.matmul_host_alpha(W_dn, act_i_, d_sub_out, M_eff, dn_s2 * W_dn.scale_2, stream);
    }

    // Wave 10.6 Rowwise Dynamic Path: 100% row-independent (M=1 == M=16 == M=32 == M=64 BIT-EXACT!)
    const float* gu_row_s2 = nullptr;
    if (gu_s2 > 0.0f) {
      if (!pre_quantized_act_h) {
        if (engine_.quantize_bf16_to_nvfp4_128x4(d_x_norm, act_h_, M, W_gu.K, gu_s2, W_gu.scale_2, stream, M_eff) != cudaSuccess) {
          return CUBLAS_STATUS_EXECUTION_FAILED;
        }
      }
      cublasStatus_t st = engine_.matmul_host_alpha(W_gu, act_h_, d_gateup_buf, M_eff, gu_s2 * W_gu.scale_2, stream);
      if (st != CUBLAS_STATUS_SUCCESS) return st;
    } else {
      if (!pre_quantized_act_h) {
        if (engine_.quantize_bf16_to_nvfp4_rowwise_128x4(d_x_norm, act_h_, d_row_s2_, M, W_gu.K, stream, M_eff) != cudaSuccess) {
          return CUBLAS_STATUS_EXECUTION_FAILED;
        }
      }
      cublasStatus_t st = engine_.matmul_host_alpha(W_gu, act_h_, d_gateup_buf, M_eff, W_gu.scale_2, stream);
      if (st != CUBLAS_STATUS_SUCCESS) return st;
      gu_row_s2 = d_row_s2_;
    }

    if (engine_.fused_gate_up_swiglu_to_nvfp4_rowwise_128x4(
            d_gateup_buf, act_i_, gu_row_s2, (dn_s2 > 0.0f) ? nullptr : d_row_s2_,
            M, W_dn.K, dn_s2, 1.0f, up_ratio, stream, M_eff, d_mlp_act_opt) != cudaSuccess) {
      return CUBLAS_STATUS_EXECUTION_FAILED;
    }

    if (dn_s2 > 0.0f) {
      return engine_.matmul_host_alpha(W_dn, act_i_, d_sub_out, M_eff, dn_s2 * W_dn.scale_2, stream);
    }
    cublasStatus_t st = engine_.matmul_host_alpha(W_dn, act_i_, d_sub_out, M_eff, W_dn.scale_2, stream);
    if (st != CUBLAS_STATUS_SUCCESS) return st;
    return maybe_rescale_segments(W_dn, d_sub_out, M, d_row_s2_, stream);
  }

  // Fused RMSNorm -> `act_h_` (saves 1 quantize launch before Layer 0 QKVGate!)
  cudaError_t fused_rmsnorm_to_act_h(
      const __nv_bfloat16* d_x,
      const __nv_bfloat16* d_w,
      __nv_bfloat16* d_bf16_opt,
      int32_t M,
      int32_t M_out_cap,
      float eps,
      bool is_centered,
      float static_s2,
      cudaStream_t stream = nullptr) {
    if (!initialized_ || M <= 0 || M > max_M_) return cudaErrorInvalidValue;
    const int32_t cap   = (M_out_cap > 0) ? std::min<int32_t>(M_out_cap, max_M_) : M;
    const int32_t M_eff = CublasLtNvfp4Engine::select_m_pad(M, cap);
    return engine_.fused_rmsnorm_to_nvfp4_128x4(
        d_x, d_w, d_bf16_opt, act_h_, M, H_, eps, is_centered,
        static_s2, (static_s2 > 0.0f) ? nullptr : d_row_s2_, stream, M_eff);
  }

  // Fused PostNorm + Residual + PreNorm -> `act_h_` (saves 104 quantize launches/tok!)
  cudaError_t fused_postnorm_res_prenorm_to_act_h(
      const __nv_bfloat16* d_sub_out,
      const __nv_bfloat16* d_res_in,
      const __nv_bfloat16* d_w_post,
      const __nv_bfloat16* d_w_pre,
      __nv_bfloat16* d_res_out,
      __nv_bfloat16* d_pre_bf16_opt,
      int32_t M,
      int32_t M_out_cap,
      float eps_post,
      float eps_pre,
      bool pre_is_centered,
      float static_s2,
      cudaStream_t stream = nullptr,
      const float* d_sub_row_scale = nullptr) {
    if (!initialized_ || M <= 0 || M > max_M_) return cudaErrorInvalidValue;
    const int32_t cap   = (M_out_cap > 0) ? std::min<int32_t>(M_out_cap, max_M_) : M;
    const int32_t M_eff = CublasLtNvfp4Engine::select_m_pad(M, cap);
    return engine_.fused_postnorm_res_prenorm_to_nvfp4_128x4(
        d_sub_out, d_res_in, d_w_post, d_w_pre, d_res_out, d_pre_bf16_opt,
        act_h_, M, H_, eps_post, eps_pre, pre_is_centered,
        static_s2, (static_s2 > 0.0f) ? nullptr : d_row_s2_, stream, M_eff, d_sub_row_scale);
  }

  // Accessors
  bool                       initialized() const noexcept { return initialized_; }
  bool                       attn_enabled() const noexcept { return enable_attn_; }
  bool                       lmhead_enabled() const noexcept { return enable_lmhead_; }
  int32_t                    max_M() const noexcept { return max_M_; }
  int32_t                    max_lm_M() const noexcept { return max_lm_M_; }
  float                      attn_static_s2() const noexcept { return attn_static_s2_; }
  void                       set_attn_static_s2(float s2) noexcept { attn_static_s2_ = s2; }
  size_t                     weight_vram_bytes() const noexcept { return weight_bytes_; }
  size_t                     scratch_vram_bytes() const noexcept { return scratch_bytes_; }
  CublasLtNvfp4Engine&       engine() noexcept { return engine_; }
  const CublasLtNvfp4Engine& engine() const noexcept { return engine_; }
  Sm120LayerWeights&          layer(int32_t il) noexcept { return layers_[il]; }
  const Sm120LayerWeights&    layer(int32_t il) const noexcept { return layers_[il]; }
  CublasLtNvfp4Weight&       lmhead_weight() noexcept { return W_lmhead_; }
  const CublasLtNvfp4Weight& lmhead_weight() const noexcept { return W_lmhead_; }
  CublasLtNvfp4Act&          act_h() noexcept { return act_h_; }
  CublasLtNvfp4Act&          act_q() noexcept { return act_q_; }
  CublasLtNvfp4Act&          act_i() noexcept { return act_i_; }
  float*                     row_s2_scratch() noexcept { return d_row_s2_; }
  const float*               d_row_s2_ptr() const noexcept { return d_row_s2_; }
  bool                       o_proj_uses_rowwise_s2(int32_t il) const noexcept {
    if (!initialized_ || !enable_attn_ || il < 0 || il >= num_layers_) return false;
    const auto& W = layers_[il].W_o;
    if (!W.d_q || W.num_segments > 1u || W.has_two_segs != 0u) return false;
    const float s2 = (W.input_scale > 0.0f) ? W.input_scale : attn_static_s2_;
    return !(s2 > 0.0f);
  }
  bool                       qkvg_uses_rowwise_s2(int32_t il) const noexcept {
    if (!initialized_ || !enable_attn_ || il < 0 || il >= num_layers_) return false;
    const auto& W = layers_[il].W_qkvg;
    if (!W.d_q) return false;
    const float s2 = (W.input_scale > 0.0f) ? W.input_scale : attn_static_s2_;
    if (s2 > 0.0f) return false;
    if (W.num_segments <= 1u && W.has_two_segs == 0u) return true;
    if (W.num_segments == 4u && W.seg_s2[0] > 0.0f) {
      const int32_t kv_dim = W.seg_end[1] - W.seg_end[0];
      return (W.seg_end[0] == Q_) && (kv_dim > 0) &&
             (W.seg_end[2] - W.seg_end[1] == kv_dim) &&
             (W.seg_end[3] == W.N) && (W.seg_end[3] - W.seg_end[2] == Q_);
    }
    return false;
  }
  bool                       qkvg_seg_ratios(int32_t il, float& r_k, float& r_v, float& r_g) const noexcept {
    r_k = r_v = r_g = 1.0f;
    if (!qkvg_uses_rowwise_s2(il)) return false;
    const auto& W = layers_[il].W_qkvg;
    if (W.num_segments == 4u) {
      const float inv_s0 = 1.0f / W.seg_s2[0];
      r_k = W.seg_s2[1] * inv_s0;
      r_v = W.seg_s2[2] * inv_s0;
      r_g = W.seg_s2[3] * inv_s0;
    }
    return true;
  }
  __nv_bfloat16*             lm_logits_bf16_scratch() noexcept { return d_lm_logits_bf16_; }

 private:
  static cublasStatus_t maybe_rescale_segments(
      const CublasLtNvfp4Weight& W,
      __nv_bfloat16* d_y,
      int32_t M,
      const float* d_row_s2_or_null,
      cudaStream_t stream) {
    return CublasLtNvfp4Engine::rescale_segments_bf16(W, d_y, M, d_row_s2_or_null, stream);
  }

  CublasLtNvfp4Engine           engine_;
  std::vector<Sm120LayerWeights> layers_;
  CublasLtNvfp4Weight           W_lmhead_{};
  CublasLtNvfp4Act              act_h_{};
  CublasLtNvfp4Act              act_q_{};
  CublasLtNvfp4Act              act_i_{};
  float*                        d_row_s2_         = nullptr;
  __nv_bfloat16*                d_lm_logits_bf16_ = nullptr;
  int32_t                       num_layers_       = 0;
  int32_t                       max_M_            = 0;
  int32_t                       max_lm_M_         = 0;
  int32_t                       H_                = 0;
  int32_t                       Q_                = 0;
  int32_t                       I_                = 0;
  int32_t                       V_                = 0;
  bool                          enable_attn_      = true;
  bool                          enable_lmhead_    = true;
  float                         attn_static_s2_   = kDefaultAttnStaticS2;
  size_t                        weight_bytes_     = 0;
  size_t                        scratch_bytes_    = 0;
  bool                          initialized_      = false;
};

// =============================================================================
// 7. Optional DFlash-2 cuBLASLt NVFP4 helper class (referenced as nullable ptr by dflash2.cuh)
//    Scoped inactive on desktop builds; kept for ABI/header compatibility.
//
//   - Owns its own CublasLtNvfp4Engine + scratch buffers so async s_ctx context
//     KV injection NEVER races with target model Sm120CublasLtContext on main stream!
//   - Pre-swizzles Planar-P6 DFlash-2 weights: W_fc [6656, 33280], per-layer
//     W_qkv [6144, 6656] + zero-copy W_kv_view [2048, 6656], W_o [6656, 4096],
//     W_gateup [39936, 6656], W_down [6656, 19968].
//   - Shares target model's W_lmhead [202048, 6656] zero-copy via
//     `attach_shared_lmhead(...)` (ZERO duplicate VRAM!), or prepares its own.
//   - 1-pass FP32 -> NVFP4_128x4 rowwise dynamic quantization + fused conv_prepare
//     + fused GateUp->SwiGLU->NVFP4->Down->FP32 + high-SM L2-resident Top-K (K=1..64)!
//   - 100% CUDA-Graph capture & replay safe, 0B stack/local spills across 5 archs!
// =============================================================================

struct Sm120DFlash2LayerWeights {
  CublasLtNvfp4Weight W_qkv{};      // [6144, 6656] 3 segments: Q(4096), K(1024), V(1024)
  CublasLtNvfp4Weight W_kv_view{};  // [2048, 6656] zero-copy subview of W_qkv (or owned)
  CublasLtNvfp4Weight W_o{};        // [6656, 4096]
  CublasLtNvfp4Weight W_gateup{};   // [39936, 6656] 2 segments: Gate(19968), Up(19968)
  CublasLtNvfp4Weight W_down{};     // [6656, 19968]
};

class Sm120DFlash2CublasLt {
 public:
  static constexpr int32_t kDefaultNumLayers = 5;
  static constexpr int32_t kDefaultMaxTopK   = 64;
  static constexpr int32_t kMaxTopKVSplits   = 64;

  Sm120DFlash2CublasLt() = default;
  ~Sm120DFlash2CublasLt() { destroy(); }

  Sm120DFlash2CublasLt(const Sm120DFlash2CublasLt&) = delete;
  Sm120DFlash2CublasLt& operator=(const Sm120DFlash2CublasLt&) = delete;

  cublasStatus_t init(
      int32_t num_layers       = kDefaultNumLayers,
      int32_t max_M            = 512,
      int32_t max_draft_M      = 64,
      int32_t hidden_size      = 6656,
      int32_t fc_in_size       = 33280,
      int32_t attn_q_dim       = 4096,
      int32_t attn_kv_dim      = 1024,
      int32_t inter_size       = 19968,
      int32_t vocab_size       = 202048,
      int32_t max_lm_M         = 64,
      bool    alloc_lm_logits  = true,
      size_t  workspace_bytes  = kSm120WorkspaceBytes,
      bool    pin_small_m_algo = false) {
    destroy();
    if (num_layers <= 0 || max_M < 16 || max_draft_M < 16 ||
        (hidden_size & 15) != 0 || (fc_in_size & 15) != 0 ||
        (attn_q_dim & 15) != 0 || (attn_kv_dim & 15) != 0 ||
        (inter_size & 15) != 0 || vocab_size <= 0) {
      return CUBLAS_STATUS_INVALID_VALUE;
    }

    cublasStatus_t st = engine_.init(workspace_bytes, /*prewarm_glimmer15=*/false, pin_small_m_algo);
    if (st != CUBLAS_STATUS_SUCCESS) return st;

    const int32_t alloc_M       = std::max<int32_t>(16, pad_m_16(std::max<int32_t>(max_M, max_draft_M)));
    const int32_t alloc_draft_M = std::max<int32_t>(16, pad_m_16(max_draft_M));
    const int32_t lm_m          = (max_lm_M > 0) ? std::max<int32_t>(16, pad_m_16(max_lm_M)) : 64;
    const int32_t max_K         = std::max<int32_t>(fc_in_size, std::max<int32_t>(inter_size, hidden_size));

    if (engine_.prewarm_dflash2_plans(alloc_M, lm_m) <= 0) {
      destroy();
      return CUBLAS_STATUS_NOT_SUPPORTED;
    }

    int dev = 0, sms = 48;
    if (cudaGetDevice(&dev) == cudaSuccess) {
      (void)cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    }
    sm_count_ = std::max<int32_t>(1, sms);

    if (act_max_.allocate(alloc_M, max_K) != cudaSuccess) {
      destroy();
      return CUBLAS_STATUS_ALLOC_FAILED;
    }
    act_h_ = act_max_.view_for_k(hidden_size);
    act_q_ = act_max_.view_for_k(attn_q_dim);
    act_i_ = act_max_.view_for_k(inter_size);

    scratch_bytes_ = workspace_bytes +
        static_cast<size_t>(alloc_M) * static_cast<size_t>(max_K >> 1) +
        sf_128x4_bytes(alloc_M, max_K) + 8ull;

    if (cudaMalloc(&d_row_s2_, static_cast<size_t>(alloc_M) * sizeof(float)) != cudaSuccess) {
      destroy();
      return CUBLAS_STATUS_ALLOC_FAILED;
    }
    (void)cudaMemset(d_row_s2_, 0, static_cast<size_t>(alloc_M) * sizeof(float));
    scratch_bytes_ += static_cast<size_t>(alloc_M) * sizeof(float);

    const size_t gateup_elems = static_cast<size_t>(alloc_draft_M) * static_cast<size_t>(2 * inter_size);
    const size_t ctx_elems    = static_cast<size_t>(alloc_M) *
                                static_cast<size_t>(std::max<int32_t>(hidden_size, attn_q_dim + 2 * attn_kv_dim));
    bf16_out_elems_ = std::max<size_t>(gateup_elems, ctx_elems);
    const size_t bf16_out_bytes = bf16_out_elems_ * sizeof(__nv_bfloat16);
    if (cudaMalloc(&d_bf16_out_, bf16_out_bytes) != cudaSuccess) {
      destroy();
      return CUBLAS_STATUS_ALLOC_FAILED;
    }
    (void)cudaMemset(d_bf16_out_, 0, bf16_out_bytes);
    scratch_bytes_ += bf16_out_bytes;

    if (alloc_lm_logits && max_lm_M > 0) {
      const size_t lm_bytes = static_cast<size_t>(lm_m) * static_cast<size_t>(vocab_size) * sizeof(__nv_bfloat16);
      if (cudaMalloc(&d_lm_logits_bf16_, lm_bytes) != cudaSuccess) {
        destroy();
        return CUBLAS_STATUS_ALLOC_FAILED;
      }
      max_lm_M_ = lm_m;
      scratch_bytes_ += lm_bytes;
    }

    topk_part_max_M_ = lm_m;
    const size_t part_bytes = static_cast<size_t>(topk_part_max_M_) *
                              static_cast<size_t>(kMaxTopKVSplits) *
                              static_cast<size_t>(kDefaultMaxTopK) *
                              sizeof(detail::TopKValIdx);
    if (cudaMalloc(&d_topk_partials_, part_bytes) != cudaSuccess) {
      destroy();
      return CUBLAS_STATUS_ALLOC_FAILED;
    }
    scratch_bytes_ += part_bytes;

    layers_.assign(static_cast<size_t>(num_layers), Sm120DFlash2LayerWeights{});
    num_layers_       = num_layers;
    max_M_            = alloc_M;
    max_draft_M_      = alloc_draft_M;
    H_                = hidden_size;
    FC_IN_            = fc_in_size;
    Q_                = attn_q_dim;
    KV_               = attn_kv_dim;
    I_                = inter_size;
    V_                = vocab_size;
    pin_small_m_algo_ = pin_small_m_algo;
    initialized_      = true;
    return CUBLAS_STATUS_SUCCESS;
  }

  void destroy() {
    CublasLtNvfp4Engine::free_weight(W_fc_);
    for (auto& L : layers_) {
      CublasLtNvfp4Engine::free_weight(L.W_kv_view);
      CublasLtNvfp4Engine::free_weight(L.W_qkv);
      CublasLtNvfp4Engine::free_weight(L.W_o);
      CublasLtNvfp4Engine::free_weight(L.W_gateup);
      CublasLtNvfp4Engine::free_weight(L.W_down);
    }
    layers_.clear();
    CublasLtNvfp4Engine::free_weight(W_lmhead_owned_);
    shared_lmhead_ptr_     = nullptr;
    shared_lm_logits_bf16_ = nullptr;
    shared_lm_max_M_       = 0;

    act_h_ = {};
    act_q_ = {};
    act_i_ = {};
    act_max_.free_buffers();
    if (d_row_s2_)         { cudaFree(d_row_s2_);         d_row_s2_         = nullptr; }
    if (d_bf16_out_)       { cudaFree(d_bf16_out_);       d_bf16_out_       = nullptr; }
    if (d_lm_logits_bf16_) { cudaFree(d_lm_logits_bf16_); d_lm_logits_bf16_ = nullptr; }
    if (d_topk_partials_)  { cudaFree(d_topk_partials_);  d_topk_partials_  = nullptr; }
    engine_.destroy();

    num_layers_      = 0;
    max_M_           = 0;
    max_draft_M_     = 0;
    max_lm_M_        = 0;
    topk_part_max_M_ = 0;
    bf16_out_elems_  = 0;
    H_ = FC_IN_ = Q_ = KV_ = I_ = V_ = 0;
    weight_bytes_    = 0;
    scratch_bytes_   = 0;
    initialized_     = false;
  }

  // ---------------------------------------------------------------------------
  // Weight Pre-Swizzle Helpers (Planar-P6/P8 at Load Time + Zero-Copy Shared LM)
  // ---------------------------------------------------------------------------

  cudaError_t prepare_fc_from_planar(
      const uint8_t* d_q_tiles, const uint8_t* d_s_tiles,
      int32_t N, int32_t K, uint8_t is_p6, uint8_t p6_base_off,
      float scale_2, cudaStream_t stream = nullptr) {
    if (!initialized_) return cudaErrorInvalidValue;
    CublasLtNvfp4Engine::free_weight(W_fc_);
    cudaError_t err = CublasLtNvfp4Engine::prepare_weight_from_planar(
        d_q_tiles, d_s_tiles, N, K, is_p6, p6_base_off, scale_2, W_fc_, stream, 0.0f);
    if (err != cudaSuccess) return err;
    weight_bytes_ += W_fc_.total_bytes();
    return cudaSuccess;
  }

  cudaError_t prepare_layer_qkv_from_planar(
      int32_t il,
      const uint8_t* d_q_tiles, const uint8_t* d_s_tiles,
      int32_t N, int32_t K, uint8_t is_p6, uint8_t p6_base_off,
      uint8_t num_segs, const int32_t* seg_end, const float* seg_s2,
      cudaStream_t stream = nullptr) {
    if (!initialized_ || il < 0 || il >= num_layers_) return cudaErrorInvalidValue;
    auto& L = layers_[il];
    if (L.W_kv_view.owns_q == 0u && L.W_kv_view.owns_sf == 0u) L.W_kv_view = {};
    CublasLtNvfp4Engine::free_weight(L.W_qkv);
    const float s0 = (num_segs > 0u && seg_s2) ? seg_s2[0] : 1.0f;
    cudaError_t err = CublasLtNvfp4Engine::prepare_weight_from_planar(
        d_q_tiles, d_s_tiles, N, K, is_p6, p6_base_off, s0, L.W_qkv, stream, 0.0f);
    if (err != cudaSuccess) return err;
    L.W_qkv.set_segments(num_segs, seg_end, seg_s2);
    weight_bytes_ += L.W_qkv.total_bytes();
    bind_zero_copy_kv_subview(L);
    return cudaSuccess;
  }

  cudaError_t prepare_layer_kv_view_from_planar(
      int32_t il,
      const uint8_t* d_q_tiles, const uint8_t* d_s_tiles,
      int32_t N, int32_t K, uint8_t is_p6, uint8_t p6_base_off,
      uint8_t num_segs, const int32_t* seg_end, const float* seg_s2,
      cudaStream_t stream = nullptr) {
    if (!initialized_ || il < 0 || il >= num_layers_) return cudaErrorInvalidValue;
    auto& L = layers_[il];
    CublasLtNvfp4Engine::free_weight(L.W_kv_view);
    const float s0 = (num_segs > 0u && seg_s2) ? seg_s2[0] : 1.0f;
    cudaError_t err = CublasLtNvfp4Engine::prepare_weight_from_planar(
        d_q_tiles, d_s_tiles, N, K, is_p6, p6_base_off, s0, L.W_kv_view, stream, 0.0f);
    if (err != cudaSuccess) return err;
    L.W_kv_view.set_segments(num_segs, seg_end, seg_s2);
    weight_bytes_ += L.W_kv_view.total_bytes();
    return cudaSuccess;
  }

  cudaError_t prepare_layer_o_from_planar(
      int32_t il,
      const uint8_t* d_q_tiles, const uint8_t* d_s_tiles,
      int32_t N, int32_t K, uint8_t is_p6, uint8_t p6_base_off,
      float scale_2, cudaStream_t stream = nullptr) {
    if (!initialized_ || il < 0 || il >= num_layers_) return cudaErrorInvalidValue;
    auto& L = layers_[il];
    CublasLtNvfp4Engine::free_weight(L.W_o);
    cudaError_t err = CublasLtNvfp4Engine::prepare_weight_from_planar(
        d_q_tiles, d_s_tiles, N, K, is_p6, p6_base_off, scale_2, L.W_o, stream, 0.0f);
    if (err != cudaSuccess) return err;
    weight_bytes_ += L.W_o.total_bytes();
    return cudaSuccess;
  }

  cudaError_t prepare_layer_gateup_from_planar(
      int32_t il,
      const uint8_t* d_q_tiles, const uint8_t* d_s_tiles,
      int32_t N, int32_t K, uint8_t is_p6, uint8_t p6_base_off,
      uint8_t num_segs, const int32_t* seg_end, const float* seg_s2,
      cudaStream_t stream = nullptr) {
    if (!initialized_ || il < 0 || il >= num_layers_) return cudaErrorInvalidValue;
    auto& L = layers_[il];
    CublasLtNvfp4Engine::free_weight(L.W_gateup);
    const float s0 = (num_segs > 0u && seg_s2) ? seg_s2[0] : 1.0f;
    cudaError_t err = CublasLtNvfp4Engine::prepare_weight_from_planar(
        d_q_tiles, d_s_tiles, N, K, is_p6, p6_base_off, s0, L.W_gateup, stream, 0.0f);
    if (err != cudaSuccess) return err;
    L.W_gateup.set_segments(num_segs, seg_end, seg_s2);
    weight_bytes_ += L.W_gateup.total_bytes();
    return cudaSuccess;
  }

  cudaError_t prepare_layer_down_from_planar(
      int32_t il,
      const uint8_t* d_q_tiles, const uint8_t* d_s_tiles,
      int32_t N, int32_t K, uint8_t is_p6, uint8_t p6_base_off,
      float scale_2, cudaStream_t stream = nullptr) {
    if (!initialized_ || il < 0 || il >= num_layers_) return cudaErrorInvalidValue;
    auto& L = layers_[il];
    CublasLtNvfp4Engine::free_weight(L.W_down);
    cudaError_t err = CublasLtNvfp4Engine::prepare_weight_from_planar(
        d_q_tiles, d_s_tiles, N, K, is_p6, p6_base_off, scale_2, L.W_down, stream, 0.0f);
    if (err != cudaSuccess) return err;
    weight_bytes_ += L.W_down.total_bytes();
    return cudaSuccess;
  }

  // Zero-copy share of main Sm120CublasLtContext's already-prepared W_lmhead (ZERO duplicate VRAM!).
  // Optionally also shares external d_lm_logits_bf16 scratch if alloc_lm_logits == false.
  // NOTE: Caller MUST strictly serialize s_ctx (fc_f32/kv_view_f32) via ev_tap49/ev_ctx_done against
  // all main_stream calls on this Sm120DFlash2CublasLt instance, and call sm120_df2.destroy() BEFORE
  // sm120_ctx.destroy().
  bool attach_shared_lmhead(
      const CublasLtNvfp4Weight* shared_w_lmhead,
      __nv_bfloat16* shared_logits_bf16 = nullptr,
      int32_t shared_logits_max_M = 0) noexcept {
    shared_lmhead_ptr_     = nullptr;
    shared_lm_logits_bf16_ = nullptr;
    shared_lm_max_M_       = 0;
    if (shared_w_lmhead == nullptr) return true;
    if (!initialized_ || !shared_w_lmhead->d_q || !shared_w_lmhead->d_sf_128x4 ||
        shared_w_lmhead->K != H_ || shared_w_lmhead->N != V_) {
      return false;
    }
    shared_lmhead_ptr_ = shared_w_lmhead;
    if (shared_logits_bf16 != nullptr && shared_logits_max_M >= 16) {
      shared_lm_logits_bf16_ = shared_logits_bf16;
      shared_lm_max_M_       = shared_logits_max_M;
    }
    return true;
  }

  cudaError_t prepare_lmhead_from_planar(
      const uint8_t* d_q_tiles, const uint8_t* d_s_tiles,
      int32_t N, int32_t K, uint8_t is_p6, uint8_t p6_base_off,
      float scale_2, cudaStream_t stream = nullptr) {
    if (!initialized_) return cudaErrorInvalidValue;
    CublasLtNvfp4Engine::free_weight(W_lmhead_owned_);
    cudaError_t err = CublasLtNvfp4Engine::prepare_weight_from_planar(
        d_q_tiles, d_s_tiles, N, K, is_p6, p6_base_off, scale_2, W_lmhead_owned_, stream, 0.0f);
    if (err != cudaSuccess) return err;
    shared_lmhead_ptr_ = nullptr;
    weight_bytes_ += W_lmhead_owned_.total_bytes();
    return cudaSuccess;
  }

  // Linear NVFP4 prep helpers (unit tests & direct row-major loaders)
  cudaError_t prepare_fc_from_linear(
      const uint8_t* d_wq, const uint8_t* d_ws, int32_t N, int32_t K,
      float scale_2, cudaStream_t stream = nullptr, bool copy_q = false) {
    if (!initialized_) return cudaErrorInvalidValue;
    CublasLtNvfp4Engine::free_weight(W_fc_);
    cudaError_t err = CublasLtNvfp4Engine::prepare_weight_from_linear(
        d_wq, d_ws, N, K, scale_2, W_fc_, stream, 0.0f, copy_q);
    if (err != cudaSuccess) return err;
    weight_bytes_ += W_fc_.total_bytes();
    return cudaSuccess;
  }

  cudaError_t prepare_layer_from_linear(
      int32_t il,
      const uint8_t* wq_qkv, const uint8_t* ws_qkv, uint8_t qkv_segs, const int32_t* qkv_ends, const float* qkv_s2,
      const uint8_t* wq_o,   const uint8_t* ws_o,   float s2_o,
      const uint8_t* wq_gu,  const uint8_t* ws_gu,  uint8_t gu_segs,  const int32_t* gu_ends,  const float* gu_s2,
      const uint8_t* wq_dn,  const uint8_t* ws_dn,  float s2_dn,
      cudaStream_t stream = nullptr, bool copy_q = false) {
    if (!initialized_ || il < 0 || il >= num_layers_) return cudaErrorInvalidValue;
    auto& L = layers_[il];
    cudaError_t err = cudaSuccess;
    if (wq_qkv && ws_qkv) {
      if (L.W_kv_view.owns_q == 0u && L.W_kv_view.owns_sf == 0u) L.W_kv_view = {};
      CublasLtNvfp4Engine::free_weight(L.W_qkv);
      const float s0 = (qkv_segs > 0u && qkv_s2) ? qkv_s2[0] : 1.0f;
      err = CublasLtNvfp4Engine::prepare_weight_from_linear(
          wq_qkv, ws_qkv, Q_ + 2 * KV_, H_, s0, L.W_qkv, stream, 0.0f, copy_q);
      if (err != cudaSuccess) return err;
      L.W_qkv.set_segments(qkv_segs, qkv_ends, qkv_s2);
      weight_bytes_ += L.W_qkv.total_bytes();
      bind_zero_copy_kv_subview(L);
    }
    if (wq_o && ws_o) {
      CublasLtNvfp4Engine::free_weight(L.W_o);
      err = CublasLtNvfp4Engine::prepare_weight_from_linear(
          wq_o, ws_o, H_, Q_, s2_o, L.W_o, stream, 0.0f, copy_q);
      if (err != cudaSuccess) return err;
      weight_bytes_ += L.W_o.total_bytes();
    }
    if (wq_gu && ws_gu) {
      CublasLtNvfp4Engine::free_weight(L.W_gateup);
      const float s0 = (gu_segs > 0u && gu_s2) ? gu_s2[0] : 1.0f;
      err = CublasLtNvfp4Engine::prepare_weight_from_linear(
          wq_gu, ws_gu, 2 * I_, H_, s0, L.W_gateup, stream, 0.0f, copy_q);
      if (err != cudaSuccess) return err;
      L.W_gateup.set_segments(gu_segs, gu_ends, gu_s2);
      weight_bytes_ += L.W_gateup.total_bytes();
    }
    if (wq_dn && ws_dn) {
      CublasLtNvfp4Engine::free_weight(L.W_down);
      err = CublasLtNvfp4Engine::prepare_weight_from_linear(
          wq_dn, ws_dn, H_, I_, s2_dn, L.W_down, stream, 0.0f, copy_q);
      if (err != cudaSuccess) return err;
      weight_bytes_ += L.W_down.total_bytes();
    }
    return cudaSuccess;
  }

  cudaError_t prepare_lmhead_from_linear(
      const uint8_t* d_wq, const uint8_t* d_ws, int32_t N, int32_t K,
      float scale_2, cudaStream_t stream = nullptr, bool copy_q = false) {
    if (!initialized_) return cudaErrorInvalidValue;
    CublasLtNvfp4Engine::free_weight(W_lmhead_owned_);
    cudaError_t err = CublasLtNvfp4Engine::prepare_weight_from_linear(
        d_wq, d_ws, N, K, scale_2, W_lmhead_owned_, stream, 0.0f, copy_q);
    if (err != cudaSuccess) return err;
    shared_lmhead_ptr_ = nullptr;
    weight_bytes_ += W_lmhead_owned_.total_bytes();
    return cudaSuccess;
  }

  // Largest prewarmed kDFlash2MBuckets entry <= raw_cap (prevents un-prewarmed M_eff=80 in graph capture!).
  static int32_t floor_df2_m_bucket(int32_t raw_cap) noexcept {
    int32_t best = 0;
    for (int32_t b : kDFlash2MBuckets) {
      if (b <= raw_cap) best = b;
    }
    return best;
  }

  // One-time live GPU micro-autotune across ALL DFlash-2 shapes for M = {16, 32, 48, 64}
  // (ZERO extra VRAM; runs strictly outside CUDA Graph capture!).
  void autotune(cudaStream_t stream = nullptr) {
    if (!initialized_ || num_layers_ <= 0) return;
    const int32_t tune_ms[] = {16, 32, 48, 64};
    const int32_t n_tune    = pin_small_m_algo_ ? 1 : 4;

    auto tune_w = [&](const CublasLtNvfp4Weight& W, const CublasLtNvfp4Act& act,
                      __nv_bfloat16* d_out, int32_t m_cap) {
      if (!W.d_q || !W.d_sf_128x4 || !act.d_q || !d_out || m_cap < 16) return;
      for (int i = 0; i < n_tune; ++i) {
        const int32_t m = tune_ms[i];
        if (m <= m_cap && m <= act.max_M) {
          (void)engine_.autotune_shape_with_weight(W, act, d_out, m, false, stream, 12, 4);
        }
      }
    };

    const int32_t fc_cap = std::min<int32_t>(max_M_, static_cast<int32_t>(bf16_out_elems_ / std::max<size_t>(1ull, static_cast<size_t>(H_))));
    tune_w(W_fc_, act_max_, d_bf16_out_, fc_cap);
    const auto& L0 = layers_[0];
    if (L0.W_kv_view.d_q) {
      const int32_t kv_cap = std::min<int32_t>(max_M_, static_cast<int32_t>(bf16_out_elems_ / std::max<size_t>(1ull, static_cast<size_t>(L0.W_kv_view.N))));
      tune_w(L0.W_kv_view, act_h_, d_bf16_out_, kv_cap);
    }
    if (L0.W_qkv.d_q) {
      const int32_t qkv_cap = std::min<int32_t>(max_M_, static_cast<int32_t>(bf16_out_elems_ / std::max<size_t>(1ull, static_cast<size_t>(L0.W_qkv.N))));
      tune_w(L0.W_qkv, act_h_, d_bf16_out_, qkv_cap);
    }
    if (L0.W_o.d_q) {
      const int32_t o_cap = std::min<int32_t>(max_M_, static_cast<int32_t>(bf16_out_elems_ / std::max<size_t>(1ull, static_cast<size_t>(L0.W_o.N))));
      tune_w(L0.W_o, act_q_, d_bf16_out_, o_cap);
    }
    if (L0.W_gateup.d_q) {
      const int32_t gu_cap = std::min<int32_t>(max_draft_M_, static_cast<int32_t>(bf16_out_elems_ / std::max<size_t>(1ull, static_cast<size_t>(L0.W_gateup.N))));
      tune_w(L0.W_gateup, act_h_, d_bf16_out_, gu_cap);
    }
    if (L0.W_down.d_q) {
      const int32_t dn_cap = std::min<int32_t>(max_draft_M_, static_cast<int32_t>(bf16_out_elems_ / std::max<size_t>(1ull, static_cast<size_t>(L0.W_down.N))));
      tune_w(L0.W_down, act_i_, d_bf16_out_, dn_cap);
    }
    const CublasLtNvfp4Weight* w_lm = active_lmhead_weight();
    __nv_bfloat16* lm_buf           = active_lm_logits_bf16();
    const int32_t lm_cap            = active_max_lm_M();
    if (w_lm && w_lm->d_q && lm_buf && lm_cap >= 16) {
      tune_w(*w_lm, act_h_, lm_buf, lm_cap);
    }
  }

  // ---------------------------------------------------------------------------
  // Runtime 100% CUDA-Graph-Capturable FP32 Dispatch
  // ---------------------------------------------------------------------------

  cudaError_t quantize_f32_to_act(
      const float* d_x_f32,
      int32_t M,
      int32_t K,
      int32_t M_eff,
      cudaStream_t stream = nullptr) {
    if (!initialized_ || !d_x_f32 || M <= 0 || K <= 0 || (K & 15) != 0 ||
        K > act_max_.K || M_eff < M || M_eff > act_max_.max_M) {
      return cudaErrorInvalidValue;
    }
    CublasLtNvfp4Act act_v = act_max_.view_for_k(K);
    return engine_.quantize_f32_to_nvfp4_rowwise_128x4(d_x_f32, act_v, d_row_s2_, M, K, stream, M_eff);
  }

  // Fused DFlash-2 conv_prepare -> act_h (rowwise dynamic NVFP4_128x4, 0 intermediate DRAM!)
  cudaError_t conv_prepare_to_act_h(
      const float* d_x_f32,
      const float* d_dyn_f32,
      const float* d_base_f32,
      int32_t M,
      int32_t block_stride,
      cudaStream_t stream = nullptr) {
    if (!initialized_ || !d_x_f32 || !d_dyn_f32 || !d_base_f32 || M <= 0 || M > max_M_) {
      return cudaErrorInvalidValue;
    }
    const int32_t M_eff = CublasLtNvfp4Engine::select_m_pad(M, max_M_);
    return engine_.df2_conv_prepare_to_nvfp4_rowwise_128x4(
        d_x_f32, d_dyn_f32, d_base_f32, act_h_, d_row_s2_, M, H_, block_stride, stream, M_eff);
  }

  // Generic FP32 -> NVFP4_128x4 -> cublasLt -> BF16->FP32 rescale projection
  cublasStatus_t linear_f32(
      const CublasLtNvfp4Weight& W,
      const float* d_x_f32,
      float* d_y_f32,
      int32_t M,
      cudaStream_t stream = nullptr,
      float out_scale = 1.0f,
      bool pre_quantized_act = false) {
    if (!initialized_) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!W.d_q || !W.d_sf_128x4 || (!d_x_f32 && !pre_quantized_act) || !d_y_f32 ||
        M <= 0 || W.N <= 0 || W.K <= 0 || (W.K & 15) != 0 || W.K > act_max_.K) {
      return CUBLAS_STATUS_INVALID_VALUE;
    }
    const int32_t max_rows_out = static_cast<int32_t>(bf16_out_elems_ / static_cast<size_t>(W.N));
    const int32_t max_chunk    = floor_df2_m_bucket(std::min<int32_t>(act_max_.max_M, max_rows_out));
    if (max_chunk <= 0) return CUBLAS_STATUS_INVALID_VALUE;
    if (pre_quantized_act && M > max_chunk) return CUBLAS_STATUS_INVALID_VALUE;

    CublasLtNvfp4Act act_v = act_max_.view_for_k(W.K);
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
                            cap_status != cudaStreamCaptureStatusNone);

    for (int32_t m_base = 0; m_base < M; m_base += max_chunk) {
      const int32_t mc    = std::min<int32_t>(max_chunk, M - m_base);
      const int32_t M_eff = CublasLtNvfp4Engine::select_m_pad(mc, max_chunk);
      if (capturing && !engine_.has_plan(W.N, W.K, M_eff, false)) {
        return CUBLAS_STATUS_NOT_INITIALIZED;
      }
      if (!pre_quantized_act) {
        const float* x_slice = d_x_f32 + static_cast<size_t>(m_base) * static_cast<size_t>(W.K);
        if (engine_.quantize_f32_to_nvfp4_rowwise_128x4(x_slice, act_v, d_row_s2_, mc, W.K, stream, M_eff) != cudaSuccess) {
          return CUBLAS_STATUS_EXECUTION_FAILED;
        }
      }
      cublasStatus_t st = engine_.matmul_host_alpha(W, act_v, d_bf16_out_, M_eff, W.scale_2, stream);
      if (st != CUBLAS_STATUS_SUCCESS) return st;

      float* y_slice = d_y_f32 + static_cast<size_t>(m_base) * static_cast<size_t>(W.N);
      st = CublasLtNvfp4Engine::rescale_bf16_to_f32(W, d_bf16_out_, y_slice, mc, d_row_s2_, out_scale, stream);
      if (st != CUBLAS_STATUS_SUCCESS) return st;
    }
    return CUBLAS_STATUS_SUCCESS;
  }

  cublasStatus_t fc_f32(
      const float* d_taps_5xH,
      float* d_h_out,
      int32_t M,
      cudaStream_t stream = nullptr) {
    return linear_f32(W_fc_, d_taps_5xH, d_h_out, M, stream, 1.0f, false);
  }

  cublasStatus_t kv_view_f32(
      int32_t il,
      const float* d_x_f32,
      float* d_kv_out,
      int32_t M,
      cudaStream_t stream = nullptr,
      bool pre_quantized_act_h = false) {
    if (!initialized_ || il < 0 || il >= num_layers_) return CUBLAS_STATUS_NOT_INITIALIZED;
    return linear_f32(layers_[il].W_kv_view, d_x_f32, d_kv_out, M, stream, 1.0f, pre_quantized_act_h);
  }

  cublasStatus_t qkv_f32(
      int32_t il,
      const float* d_x_f32,
      float* d_qkv_out,
      int32_t M,
      cudaStream_t stream = nullptr,
      bool pre_quantized_act_h = false) {
    if (!initialized_ || il < 0 || il >= num_layers_) return CUBLAS_STATUS_NOT_INITIALIZED;
    return linear_f32(layers_[il].W_qkv, d_x_f32, d_qkv_out, M, stream, 1.0f, pre_quantized_act_h);
  }

  cublasStatus_t o_proj_f32(
      int32_t il,
      const float* d_attn_out,
      float* d_sub_out,
      int32_t M,
      cudaStream_t stream = nullptr) {
    if (!initialized_ || il < 0 || il >= num_layers_) return CUBLAS_STATUS_NOT_INITIALIZED;
    return linear_f32(layers_[il].W_o, d_attn_out, d_sub_out, M, stream, 1.0f, false);
  }

  // Fused GateUp [39936, 6656] -> SwiGLU -> NVFP4_128x4 -> Down [6656, 19968] -> FP32!
  // Zero [M, 19968] HBM materialization; supports pre_quantized_act_h from conv_prepare_to_act_h!
  cublasStatus_t mlp_swiglu_f32(
      int32_t il,
      const float* d_x_f32,
      float* d_sub_out_f32,
      int32_t M,
      cudaStream_t stream = nullptr,
      bool pre_quantized_act_h = false) {
    if (!initialized_ || il < 0 || il >= num_layers_) return CUBLAS_STATUS_NOT_INITIALIZED;
    const auto& W_gu = layers_[il].W_gateup;
    const auto& W_dn = layers_[il].W_down;
    if (!W_gu.d_q || !W_dn.d_q || (!d_x_f32 && !pre_quantized_act_h) || !d_sub_out_f32 ||
        M <= 0 || W_gu.N != 2 * W_dn.K) {
      return CUBLAS_STATUS_INVALID_VALUE;
    }

    const int32_t max_gu_rows = static_cast<int32_t>(bf16_out_elems_ / static_cast<size_t>(W_gu.N));
    const int32_t max_chunk   = floor_df2_m_bucket(std::min<int32_t>(act_max_.max_M, max_gu_rows));
    if (max_chunk <= 0) return CUBLAS_STATUS_INVALID_VALUE;
    if (pre_quantized_act_h && M > max_chunk) return CUBLAS_STATUS_INVALID_VALUE;

    const float up_ratio =
        ((W_gu.has_two_segs || W_gu.num_segments >= 2u) && W_gu.scale_2 > 0.0f)
            ? (W_gu.scale_2_seg1 / W_gu.scale_2)
            : 1.0f;

    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
                            cap_status != cudaStreamCaptureStatusNone);

    for (int32_t m_base = 0; m_base < M; m_base += max_chunk) {
      const int32_t mc    = std::min<int32_t>(max_chunk, M - m_base);
      const int32_t M_eff = CublasLtNvfp4Engine::select_m_pad(mc, max_chunk);
      if (capturing &&
          (!engine_.has_plan(W_gu.N, W_gu.K, M_eff, false) ||
           !engine_.has_plan(W_dn.N, W_dn.K, M_eff, false))) {
        return CUBLAS_STATUS_NOT_INITIALIZED;
      }

      if (!pre_quantized_act_h) {
        const float* x_slice = d_x_f32 + static_cast<size_t>(m_base) * static_cast<size_t>(W_gu.K);
        if (engine_.quantize_f32_to_nvfp4_rowwise_128x4(x_slice, act_h_, d_row_s2_, mc, W_gu.K, stream, M_eff) != cudaSuccess) {
          return CUBLAS_STATUS_EXECUTION_FAILED;
        }
      }

      cublasStatus_t st = engine_.matmul_host_alpha(W_gu, act_h_, d_bf16_out_, M_eff, W_gu.scale_2, stream);
      if (st != CUBLAS_STATUS_SUCCESS) return st;

      if (engine_.fused_gate_up_swiglu_to_nvfp4_rowwise_128x4(
              d_bf16_out_, act_i_, d_row_s2_, d_row_s2_, mc, W_dn.K,
              /*static_s2=*/0.0f, 1.0f, up_ratio, stream, M_eff, nullptr) != cudaSuccess) {
        return CUBLAS_STATUS_EXECUTION_FAILED;
      }

      st = engine_.matmul_host_alpha(W_dn, act_i_, d_bf16_out_, M_eff, W_dn.scale_2, stream);
      if (st != CUBLAS_STATUS_SUCCESS) return st;

      float* y_slice = d_sub_out_f32 + static_cast<size_t>(m_base) * static_cast<size_t>(W_dn.N);
      st = CublasLtNvfp4Engine::rescale_bf16_to_f32(W_dn, d_bf16_out_, y_slice, mc, d_row_s2_, 1.0f, stream);
      if (st != CUBLAS_STATUS_SUCCESS) return st;
    }
    return CUBLAS_STATUS_SUCCESS;
  }

  // Fast Draft LM-Head + L2-Resident Fused Top-K (K = 1..64)
  // Exact deterministic tie-break, output_multiplier + softcap support, ZERO W2 shortlist error!
  cublasStatus_t draft_lmhead_topk_f32(
      const float*   d_x_f32,            // [M, H] FP32 post final_norm
      float*         d_top_vals,         // [M, top_k] FP32 descending
      int32_t*       d_top_ids,          // [M, top_k] int32 global token IDs
      int32_t        M,                  // e.g. 15..64 (chunks cleanly if M > max_lm_M)
      int32_t        top_k,              // 1..64 (e.g. 16 or 64)
      float          output_multiplier = 1.0f,
      float          softcap           = 0.0f,
      const int32_t* row_id_map        = nullptr,
      cudaStream_t   stream            = nullptr) {
    if (!initialized_) return CUBLAS_STATUS_NOT_INITIALIZED;
    const CublasLtNvfp4Weight* w_lm = active_lmhead_weight();
    __nv_bfloat16* lm_logits_buf    = active_lm_logits_bf16();
    const int32_t lm_cap            = active_max_lm_M();
    if (!w_lm || !w_lm->d_q || !w_lm->d_sf_128x4 || !lm_logits_buf || lm_cap < 16 ||
        !d_topk_partials_ || !d_x_f32 || !d_top_vals || !d_top_ids ||
        M <= 0 || top_k <= 0 || top_k > kDefaultMaxTopK || w_lm->K > act_h_.K) {
      return CUBLAS_STATUS_INVALID_VALUE;
    }

    const int32_t max_chunk = floor_df2_m_bucket(std::min<int32_t>(std::min<int32_t>(lm_cap, act_h_.max_M), topk_part_max_M_));
    if (max_chunk <= 0) return CUBLAS_STATUS_INVALID_VALUE;

    const float eff_softcap    = (softcap > 0.0f) ? softcap : 0.0f;
    const float pre_tanh_scale = (eff_softcap > 0.0f) ? (output_multiplier / eff_softcap) : output_multiplier;
    const int32_t target_ctas  = std::max<int32_t>(sm_count_ * 2, 64);
    const int32_t max_useful_s = std::max<int32_t>(1, (w_lm->N >> 3) / 256);

    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
                            cap_status != cudaStreamCaptureStatusNone);

    for (int32_t m_base = 0; m_base < M; m_base += max_chunk) {
      const int32_t mc    = std::min<int32_t>(max_chunk, M - m_base);
      const int32_t M_eff = CublasLtNvfp4Engine::select_m_pad(mc, max_chunk);
      if (capturing && !engine_.has_plan(w_lm->N, w_lm->K, M_eff, false)) {
        return CUBLAS_STATUS_NOT_INITIALIZED;
      }

      const float* x_slice = d_x_f32 + static_cast<size_t>(m_base) * static_cast<size_t>(w_lm->K);
      if (engine_.quantize_f32_to_nvfp4_rowwise_128x4(x_slice, act_h_, d_row_s2_, mc, w_lm->K, stream, M_eff) != cudaSuccess) {
        return CUBLAS_STATUS_EXECUTION_FAILED;
      }

      cublasStatus_t st = engine_.matmul_host_alpha(*w_lm, act_h_, lm_logits_buf, M_eff, w_lm->scale_2, stream);
      if (st != CUBLAS_STATUS_SUCCESS) return st;

      int32_t v_splits = (target_ctas + mc - 1) / mc;
      v_splits = std::max<int32_t>(1, std::min<int32_t>(v_splits, std::min<int32_t>(kMaxTopKVSplits, max_useful_s)));

      float*   vals_slice = d_top_vals + static_cast<size_t>(m_base) * static_cast<size_t>(top_k);
      int32_t* ids_slice  = d_top_ids  + static_cast<size_t>(m_base) * static_cast<size_t>(top_k);

      auto dispatch_topk = [&](auto top64_tag) -> cudaError_t {
        constexpr bool TOP64 = decltype(top64_tag)::value;
        cudaError_t err = detail::launch_pdl(
            k_sm120_bf16_logits_topk_stage1<TOP64>,
            dim3(static_cast<uint32_t>(v_splits), static_cast<uint32_t>(mc)),
            dim3(256), 0, stream,
            lm_logits_buf, row_id_map, d_row_s2_,
            mc, w_lm->N, v_splits, top_k, pre_tanh_scale, eff_softcap,
            d_topk_partials_, vals_slice, ids_slice);
        if (err != cudaSuccess || v_splits == 1) return err;
        return detail::launch_pdl(
            k_sm120_bf16_logits_topk_stage2<TOP64>,
            dim3(static_cast<uint32_t>(mc)),
            dim3(256), 0, stream,
            d_topk_partials_, mc, v_splits, top_k, vals_slice, ids_slice);
      };

      const cudaError_t rerr = (top_k > 32) ? dispatch_topk(std::true_type{})
                                            : dispatch_topk(std::false_type{});
      if (rerr != cudaSuccess) return CUBLAS_STATUS_EXECUTION_FAILED;
    }
    return CUBLAS_STATUS_SUCCESS;
  }

  // Accessors
  bool                             initialized() const noexcept { return initialized_; }
  bool                             lmhead_ready() const noexcept {
    const CublasLtNvfp4Weight* w = active_lmhead_weight();
    return initialized_ && w != nullptr && w->d_q != nullptr && w->d_sf_128x4 != nullptr &&
           active_lm_logits_bf16() != nullptr && active_max_lm_M() >= 16;
  }
  int32_t                          num_layers() const noexcept { return num_layers_; }
  int32_t                          max_M() const noexcept { return max_M_; }
  int32_t                          max_draft_M() const noexcept { return max_draft_M_; }
  int32_t                          max_lm_M() const noexcept { return active_max_lm_M(); }
  size_t                           weight_vram_bytes() const noexcept { return weight_bytes_; }
  size_t                           scratch_vram_bytes() const noexcept { return scratch_bytes_; }
  CublasLtNvfp4Engine&             engine() noexcept { return engine_; }
  const CublasLtNvfp4Engine&       engine() const noexcept { return engine_; }
  CublasLtNvfp4Weight&             fc_weight() noexcept { return W_fc_; }
  const CublasLtNvfp4Weight&       fc_weight() const noexcept { return W_fc_; }
  Sm120DFlash2LayerWeights&         layer(int32_t il) noexcept { return layers_[il]; }
  const Sm120DFlash2LayerWeights&   layer(int32_t il) const noexcept { return layers_[il]; }
  const CublasLtNvfp4Weight*       active_lmhead_weight() const noexcept {
    return (shared_lmhead_ptr_ != nullptr) ? shared_lmhead_ptr_ : &W_lmhead_owned_;
  }
  __nv_bfloat16*                   active_lm_logits_bf16() const noexcept {
    return (d_lm_logits_bf16_ != nullptr) ? d_lm_logits_bf16_ : shared_lm_logits_bf16_;
  }
  int32_t                          active_max_lm_M() const noexcept {
    return (d_lm_logits_bf16_ != nullptr) ? max_lm_M_ : shared_lm_max_M_;
  }
  float*                           row_s2_scratch() noexcept { return d_row_s2_; }
  __nv_bfloat16*                   bf16_out_scratch() noexcept { return d_bf16_out_; }
  const CublasLtNvfp4Act&          act_max() const noexcept { return act_max_; }
  const CublasLtNvfp4Act&          act_h() const noexcept { return act_h_; }
  const CublasLtNvfp4Act&          act_q() const noexcept { return act_q_; }
  const CublasLtNvfp4Act&          act_i() const noexcept { return act_i_; }

 private:
  void bind_zero_copy_kv_subview(Sm120DFlash2LayerWeights& L) const noexcept {
    if (!L.W_qkv.d_q || !L.W_qkv.d_sf_128x4) return;
    if (L.W_qkv.N != Q_ + 2 * KV_ || (Q_ & 127) != 0) return;
    const size_t q_row_bytes   = static_cast<size_t>(L.W_qkv.K >> 1);
    const size_t num_k_tiles   = static_cast<size_t>(sf_128x4_k_tiles(L.W_qkv.K));
    const size_t q_sf_byte_off = static_cast<size_t>(Q_ >> 7) * num_k_tiles * 512ull;

    CublasLtNvfp4Weight kv{};
    kv.d_q        = L.W_qkv.d_q + static_cast<size_t>(Q_) * q_row_bytes;
    kv.d_sf_128x4 = L.W_qkv.d_sf_128x4 + q_sf_byte_off;
    kv.N          = 2 * KV_;
    kv.K          = L.W_qkv.K;
    kv.owns_q     = 0u;
    kv.owns_sf    = 0u;
    auto seg_s2_at = [&](int32_t row) -> float {
      if (L.W_qkv.num_segments <= 1u) return L.W_qkv.scale_2;
      float s = L.W_qkv.seg_s2[0];
      if (row >= L.W_qkv.seg_end[0]) s = L.W_qkv.seg_s2[1];
      if (L.W_qkv.num_segments > 2u && row >= L.W_qkv.seg_end[1]) s = L.W_qkv.seg_s2[2];
      if (L.W_qkv.num_segments > 3u && row >= L.W_qkv.seg_end[2]) s = L.W_qkv.seg_s2[3];
      return s;
    };
    const float k_s2 = seg_s2_at(Q_);
    const float v_s2 = seg_s2_at(Q_ + KV_);
    const int32_t kv_ends[2] = {KV_, 2 * KV_};
    const float   kv_s2[2]   = {k_s2, v_s2};
    kv.scale_2 = k_s2;
    kv.set_segments((k_s2 == v_s2) ? 1u : 2u, kv_ends, kv_s2);
    L.W_kv_view = kv;
  }

  CublasLtNvfp4Engine                  engine_;
  CublasLtNvfp4Weight                  W_fc_{};
  std::vector<Sm120DFlash2LayerWeights> layers_;
  CublasLtNvfp4Weight                  W_lmhead_owned_{};
  const CublasLtNvfp4Weight*           shared_lmhead_ptr_     = nullptr;
  __nv_bfloat16*                       shared_lm_logits_bf16_ = nullptr;
  int32_t                              shared_lm_max_M_       = 0;

  CublasLtNvfp4Act                     act_max_{};
  CublasLtNvfp4Act                     act_h_{};  // non-owning view of act_max_ (K=H_)
  CublasLtNvfp4Act                     act_q_{};  // non-owning view of act_max_ (K=Q_)
  CublasLtNvfp4Act                     act_i_{};  // non-owning view of act_max_ (K=I_)
  float*                               d_row_s2_         = nullptr;
  __nv_bfloat16*                       d_bf16_out_       = nullptr;
  __nv_bfloat16*                       d_lm_logits_bf16_ = nullptr;
  detail::TopKValIdx*                  d_topk_partials_  = nullptr;

  int32_t                              num_layers_       = 0;
  int32_t                              max_M_            = 0;
  int32_t                              max_draft_M_      = 0;
  int32_t                              max_lm_M_         = 0;
  int32_t                              topk_part_max_M_  = 0;
  int32_t                              sm_count_         = 48;
  size_t                               bf16_out_elems_   = 0;
  int32_t                              H_                = 0;
  int32_t                              FC_IN_            = 0;
  int32_t                              Q_                = 0;
  int32_t                              KV_               = 0;
  int32_t                              I_                = 0;
  int32_t                              V_                = 0;
  bool                                 pin_small_m_algo_ = false;
  size_t                               weight_bytes_     = 0;
  size_t                               scratch_bytes_    = 0;
  bool                                 initialized_      = false;
};
