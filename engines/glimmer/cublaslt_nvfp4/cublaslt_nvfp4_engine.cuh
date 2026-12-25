// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/glimmer/strata_glimmer_cublaslt_nvfp4.cuh (inside namespace glimmer_cublaslt_nvfp4).
// =============================================================================
// 5. CUDA-Graph Capture-Safe cuBLASLt NVFP4 Engine (Blackwell sm_120a/sm_121a)
// =============================================================================

struct PlanKey {
  int32_t N;
  int32_t K;
  int32_t M;
  uint8_t device_alpha;  // 0 = HOST pointer mode, 1 = DEVICE pointer mode

  bool operator==(const PlanKey& o) const noexcept {
    return N == o.N && K == o.K && M == o.M && device_alpha == o.device_alpha;
  }
};

struct PlanKeyHash {
  size_t operator()(const PlanKey& k) const noexcept {
    uint64_t h = 14695981039346656037ull;
    auto mix = [&](uint64_t x) {
      h ^= x;
      h *= 1099511628211ull;
    };
    mix(static_cast<uint64_t>(k.N));
    mix(static_cast<uint64_t>(k.K));
    mix(static_cast<uint64_t>(k.M));
    mix(static_cast<uint64_t>(k.device_alpha));
    return static_cast<size_t>(h);
  }
};

struct CachedMatmulPlan {
  cublasLtMatmulDesc_t   op_desc = nullptr;
  cublasLtMatrixLayout_t descA   = nullptr;
  cublasLtMatrixLayout_t descB   = nullptr;
  cublasLtMatrixLayout_t descD   = nullptr;
  cublasLtMatmulAlgo_t   algo    = {};
  bool                   valid   = false;

  void destroy() {
    if (descD)   { cublasLtMatrixLayoutDestroy(descD); descD = nullptr; }
    if (descB)   { cublasLtMatrixLayoutDestroy(descB); descB = nullptr; }
    if (descA)   { cublasLtMatrixLayoutDestroy(descA); descA = nullptr; }
    if (op_desc) { cublasLtMatmulDescDestroy(op_desc); op_desc = nullptr; }
    valid = false;
  }
};

class CublasLtNvfp4Engine {
 public:
  CublasLtNvfp4Engine() = default;
  ~CublasLtNvfp4Engine() { destroy(); }

  CublasLtNvfp4Engine(const CublasLtNvfp4Engine&) = delete;
  CublasLtNvfp4Engine& operator=(const CublasLtNvfp4Engine&) = delete;

  // Initialize cuBLASLt handle, fixed workspace, device scratch, and optionally
  // pre-warm ALL exact Glimmer 1.5 shape x M-bucket plans for zero-alloc graph capture.
  // When `pin_small_m_algo == true` (default), M in {32, 48, 64} share M=16's exact
  // `cublasLtMatmulAlgo_t` (via cublasLtMatmulAlgoCheck) so M=1 (M_pad=16), M=16,
  // M=32, M=48, and M=64 produce BIT-IDENTICAL row-0 outputs!
  cublasStatus_t init(
      size_t workspace_bytes = kDefaultWorkspaceBytes,
      bool prewarm_glimmer15 = true,
      bool pin_small_m_algo  = true) {
    std::lock_guard<std::mutex> lk(mu_);
    destroy_locked();
    pin_small_m_algo_ = pin_small_m_algo;

    // Gate NVFP4 cuBLASLt strictly on Blackwell+ (cc >= 10.0)
    int dev = 0, cc_major = 0;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cc_major < 10) {
      return CUBLAS_STATUS_NOT_SUPPORTED;
    }

    cublasStatus_t st = cublasLtCreate(&handle_);
    if (st != CUBLAS_STATUS_SUCCESS) return st;

    st = cublasLtMatmulPreferenceCreate(&pref_);
    if (st != CUBLAS_STATUS_SUCCESS) { destroy_locked(); return st; }

    workspace_bytes_ = workspace_bytes;
    if (workspace_bytes_ > 0) {
      if (cudaMalloc(&d_workspace_, workspace_bytes_) != cudaSuccess) {
        destroy_locked();
        return CUBLAS_STATUS_ALLOC_FAILED;
      }
    }
    st = cublasLtMatmulPreferenceSetAttribute(
        pref_, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
        &workspace_bytes_, sizeof(workspace_bytes_));
    if (st != CUBLAS_STATUS_SUCCESS) { destroy_locked(); return st; }

    if (cudaMalloc(&d_amax_partials_, static_cast<size_t>(kMaxAmaxReduceBlocks) * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_alpha_dev_, sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_beta_zero_dev_, sizeof(float)) != cudaSuccess) {
      destroy_locked();
      return CUBLAS_STATUS_ALLOC_FAILED;
    }
    const float zero_f = 0.0f;
    if (cudaMemcpy(d_beta_zero_dev_, &zero_f, sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
      destroy_locked();
      return CUBLAS_STATUS_INTERNAL_ERROR;
    }

    // Reserve hash table upfront so pre-warming never rehashes mid-capture
    plans_.reserve(256);

    if (prewarm_glimmer15) {
      const int32_t warmed = prewarm_glimmer_15_plans_locked();
      if (warmed <= 0) {
        destroy_locked();
        return CUBLAS_STATUS_NOT_SUPPORTED;
      }
    }
    initialized_ = true;
    return CUBLAS_STATUS_SUCCESS;
  }

  void destroy() {
    std::lock_guard<std::mutex> lk(mu_);
    destroy_locked();
  }

  // Pre-creates and caches cublasLt descriptors & heuristics for all Glimmer 1.5
  // shapes across all M-buckets (both HOST and DEVICE alpha pointer modes).
  int32_t prewarm_glimmer_15_plans() {
    std::lock_guard<std::mutex> lk(mu_);
    return prewarm_glimmer_15_plans_locked();
  }

  // Pre-creates and caches cublasLt descriptors & heuristics for all DFlash-2
  // shapes across kDFlash2MBuckets (up to max_m; LMHead capped at max_lm_m).
  int32_t prewarm_dflash2_plans(int32_t max_m = 512, int32_t max_lm_m = 64) {
    std::lock_guard<std::mutex> lk(mu_);
    return prewarm_dflash2_plans_locked(max_m, max_lm_m);
  }

  // Register a single (N, K, M, device_alpha) plan outside CUDA Graph capture.
  cublasStatus_t register_plan(int32_t N, int32_t K, int32_t M, bool device_alpha) {
    std::lock_guard<std::mutex> lk(mu_);
    return register_plan_locked(N, K, M, device_alpha);
  }

  size_t cached_plan_count() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return plans_.size();
  }

  size_t workspace_bytes() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return workspace_bytes_;
  }

  struct AutotuneStats {
    float    best_ms         = 0.0f;  // per-GEMM latency (ms)
    int32_t  algo_id         = -1;
    uint32_t tile_id         = 0u;
    int32_t  splitk          = 0;
    uint32_t red_scheme      = 0u;
    size_t   ws_bytes        = 0;
    int32_t  cands_returned  = 0;
    int32_t  cands_tested    = 0;
    bool     updated         = false;
    bool     pinned_ok       = false;
  };

  bool has_plan(int32_t N, int32_t K, int32_t M, bool device_alpha) const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    const PlanKey key{N, K, M, device_alpha ? uint8_t(1) : uint8_t(0)};
    auto it = plans_.find(key);
    return (it != plans_.end() && it->second.valid);
  }

  bool has_core_mlp_plans(
      int32_t max_m = 1024,
      bool check_attn = false,
      bool check_lmhead = false) const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    auto check_shape = [&](int32_t N, int32_t K, bool dev_alpha) -> bool {
      for (int32_t m : kGlimmer15MBuckets) {
        if (m > max_m) continue;
        const PlanKey key{N, K, m, dev_alpha ? uint8_t(1) : uint8_t(0)};
        auto it = plans_.find(key);
        if (it == plans_.end() || !it->second.valid) return false;
      }
      return true;
    };
    // RV-F3: Require GateUp (39936, 6656) & Down (6656, 19968) for BOTH HOST (static QAT) and DEVICE (dyn_a4) alpha
    if (!check_shape(39936, 6656, false) || !check_shape(6656, 19968, false) ||
        !check_shape(39936, 6656, true)  || !check_shape(6656, 19968, true)) {
      return false;
    }
    if (check_attn) {
      if (!check_shape(8704, 6656, false) || !check_shape(6656, 4096, false) ||
          !check_shape(8704, 6656, true)  || !check_shape(6656, 4096, true)) {
        return false;
      }
    }
    if (check_lmhead) {
      const int32_t lm_cap = std::min<int32_t>(max_m, 64);
      for (int32_t m : kGlimmer15MBuckets) {
        if (m > lm_cap) continue;
        const PlanKey kh{202048, 6656, m, 0u};
        auto it = plans_.find(kh);
        if (it == plans_.end() || !it->second.valid) return false;
      }
    }
    return true;
  }

  static int32_t next_m_bucket(int32_t M) noexcept {
    for (int32_t b : kGlimmer15MBuckets) {
      if (M <= b) return b;
    }
    return ((M + 127) & ~127);
  }

  // Pick optimal M_pad: prefers a pre-warmed M-bucket (16/32/48/64/128/256/512/1024/2048/4096)
  // whenever `max_buf_M` fits it (zero capture-time heuristics!), else falls back to pad_m_16(M).
  static int32_t select_m_pad(int32_t M, int32_t max_buf_M) noexcept {
    if (M <= 0) return 16;
    const int32_t mb = next_m_bucket(M);
    if (max_buf_M >= mb) return mb;
    const int32_t p16 = pad_m_16(M);
    if (max_buf_M >= p16) return p16;
    return M;
  }

  // Micro-autotune up to `max_cands` cuBLASLt heuristics on the live GPU using an
  // already-loaded weight & scratch buffers (ZERO extra VRAM, ~3-6 ms/shape).
  // When `M == 16 && pin_small_m_algo_`, automatically updates cached M in {32,48,64}
  // plans to share the winning M=16 algo for bit-exact M=1 vs M=16 vs M=64 parity!
  cublasStatus_t autotune_shape_with_weight(
      const CublasLtNvfp4Weight& W,
      const CublasLtNvfp4Act& X,
      __nv_bfloat16* d_Y_bf16,
      int32_t M,
      bool device_alpha = false,
      cudaStream_t stream = nullptr,
      int32_t max_cands = 16,
      int32_t bench_iters = 6,
      AutotuneStats* out_stats = nullptr) {
    if (out_stats) *out_stats = AutotuneStats{};
    std::lock_guard<std::mutex> lk(mu_);
    if (!initialized_) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!W.d_q || !W.d_sf_128x4 || !X.d_q || !X.d_sf_128x4 || !d_Y_bf16 ||
        M <= 0 || M > X.max_M || W.K > X.K || (W.K & 15) != 0) {
      return CUBLAS_STATUS_INVALID_VALUE;
    }
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
        cap_status != cudaStreamCaptureStatusNone) {
      return CUBLAS_STATUS_NOT_SUPPORTED;
    }

    cublasStatus_t reg_st = register_plan_locked(W.N, W.K, M, device_alpha);
    if (reg_st != CUBLAS_STATUS_SUCCESS) return reg_st;
    const PlanKey key{W.N, W.K, M, device_alpha ? uint8_t(1) : uint8_t(0)};
    CachedMatmulPlan& plan = plans_[key];

    const void* a_sf = static_cast<const void*>(W.d_sf_128x4);
    const void* b_sf = static_cast<const void*>(X.d_sf_128x4);
    if (cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_sf, sizeof(a_sf)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_sf, sizeof(b_sf)) != CUBLAS_STATUS_SUCCESS) {
      return CUBLAS_STATUS_INTERNAL_ERROR;
    }

    const int req_n = std::max<int>(1, std::min<int>(max_cands, 32));
    std::vector<cublasLtMatmulHeuristicResult_t> cands(static_cast<size_t>(req_n));
    int returned = 0;
    cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(
        handle_, plan.op_desc, plan.descA, plan.descB, plan.descD, plan.descD,
        pref_, req_n, cands.data(), &returned);
    if (st != CUBLAS_STATUS_SUCCESS || returned <= 0) return CUBLAS_STATUS_SUCCESS;

    const float alpha_host = 1.0f;
    const float beta_host  = 0.0f;
    const void* alpha_ptr  = device_alpha ? static_cast<const void*>(d_alpha_dev_)
                                          : static_cast<const void*>(&alpha_host);
    const void* beta_ptr   = device_alpha ? static_cast<const void*>(d_beta_zero_dev_)
                                          : static_cast<const void*>(&beta_host);
    if (device_alpha) {
      (void)cudaMemcpyAsync(d_alpha_dev_, &alpha_host, sizeof(float), cudaMemcpyHostToDevice, stream);
    }

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    if (cudaEventCreate(&ev0) != cudaSuccess || cudaEventCreate(&ev1) != cudaSuccess) {
      if (ev0) cudaEventDestroy(ev0);
      if (ev1) cudaEventDestroy(ev1);
      return CUBLAS_STATUS_SUCCESS;
    }

    float best_ms = 1e30f;
    cublasLtMatmulAlgo_t best_algo = plan.algo;
    size_t best_ws = 0;
    bool found_any = false;
    float best_pinned_ms = 1e30f;
    cublasLtMatmulAlgo_t best_pinned_algo = plan.algo;
    size_t best_pinned_ws = 0;
    bool found_pinned = false;
    int32_t cands_tested = 0;
    const int iters = std::max<int>(2, bench_iters);

    // Wave 10.6: When M==16 && pin_small_m_algo_, prefer candidates that pass
    // cublasLtMatmulAlgoCheck across ALL cached small-M buckets {32, 48, 64}
    // so autotune never breaks M=1 == M=16 == M=32 == M=48 == M=64 bit-exactness!
    auto algo_compatible_all_small_m = [&](const cublasLtMatmulAlgo_t& cand_algo) -> bool {
      if (!(M == 16 && pin_small_m_algo_)) return true;
      const int32_t small_ms[] = {32, 48, 64};
      const uint8_t da = device_alpha ? uint8_t(1) : uint8_t(0);
      for (int32_t sm : small_ms) {
        const PlanKey km{W.N, W.K, sm, da};
        auto itm = plans_.find(km);
        if (itm == plans_.end() || !itm->second.valid) continue;
        cublasLtMatmulHeuristicResult_t chk{};
        if (cublasLtMatmulAlgoCheck(
                handle_, itm->second.op_desc,
                itm->second.descA, itm->second.descB,
                itm->second.descD, itm->second.descD,
                &cand_algo, &chk) != CUBLAS_STATUS_SUCCESS ||
            chk.state != CUBLAS_STATUS_SUCCESS || chk.workspaceSize > workspace_bytes_) {
          return false;
        }
      }
      return true;
    };

    for (int i = 0; i < returned; ++i) {
      if (cands[i].state != CUBLAS_STATUS_SUCCESS || cands[i].workspaceSize > workspace_bytes_) continue;
      const bool small_m_ok = algo_compatible_all_small_m(cands[i].algo);
      bool ok = true;
      for (int w = 0; w < 2; ++w) {
        if (cublasLtMatmul(handle_, plan.op_desc, alpha_ptr,
                           W.d_q, plan.descA, X.d_q, plan.descB,
                           beta_ptr, d_Y_bf16, plan.descD, d_Y_bf16, plan.descD,
                           &cands[i].algo, d_workspace_, workspace_bytes_, stream) != CUBLAS_STATUS_SUCCESS) {
          ok = false;
          break;
        }
      }
      if (!ok) { (void)cudaGetLastError(); continue; }
      if (cudaEventRecord(ev0, stream) != cudaSuccess) continue;
      for (int it = 0; it < iters; ++it) {
        if (cublasLtMatmul(handle_, plan.op_desc, alpha_ptr,
                           W.d_q, plan.descA, X.d_q, plan.descB,
                           beta_ptr, d_Y_bf16, plan.descD, d_Y_bf16, plan.descD,
                           &cands[i].algo, d_workspace_, workspace_bytes_, stream) != CUBLAS_STATUS_SUCCESS) {
          ok = false;
          break;
        }
      }
      if (!ok || cudaEventRecord(ev1, stream) != cudaSuccess || cudaEventSynchronize(ev1) != cudaSuccess) {
        (void)cudaGetLastError();
        continue;
      }
      float ms = 1e30f;
      if (cudaEventElapsedTime(&ms, ev0, ev1) == cudaSuccess && ms > 0.0f) {
        ++cands_tested;
        if (ms < best_ms) {
          best_ms   = ms;
          best_algo = cands[i].algo;
          best_ws   = cands[i].workspaceSize;
          found_any = true;
        }
        if (small_m_ok && ms < best_pinned_ms) {
          best_pinned_ms   = ms;
          best_pinned_algo = cands[i].algo;
          best_pinned_ws   = cands[i].workspaceSize;
          found_pinned     = true;
        }
      }
    }
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);

    if (found_pinned) {
      best_algo = best_pinned_algo;
      best_ms   = best_pinned_ms;
      best_ws   = best_pinned_ws;
      found_any = true;
    }

    if (found_any) {
      plan.algo = best_algo;
      // Mirror winning algo to the companion pointer mode if valid
      const PlanKey other_key{W.N, W.K, M, device_alpha ? uint8_t(0) : uint8_t(1)};
      auto oit = plans_.find(other_key);
      if (oit != plans_.end() && oit->second.valid) {
        cublasLtMatmulHeuristicResult_t chk{};
        if (cublasLtMatmulAlgoCheck(handle_, oit->second.op_desc,
                                    oit->second.descA, oit->second.descB,
                                    oit->second.descD, oit->second.descD,
                                    &best_algo, &chk) == CUBLAS_STATUS_SUCCESS &&
            chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= workspace_bytes_) {
          oit->second.algo = best_algo;
        }
      }
      // Keep M in {32, 48, 64} pinned to winning M=16 algo for bit-exact small-M parity!
      if (M == 16 && pin_small_m_algo_) {
        repin_small_m_from_m16_locked(W.N, W.K);
      }
    }
    if (out_stats) {
      out_stats->cands_returned = returned;
      out_stats->cands_tested   = cands_tested;
      out_stats->updated        = found_any;
      out_stats->pinned_ok      = found_pinned;
      if (found_any) {
        out_stats->best_ms  = best_ms / static_cast<float>(iters);
        out_stats->ws_bytes = best_ws;
        size_t sz_w = 0;
        (void)cublasLtMatmulAlgoConfigGetAttribute(
            &best_algo, CUBLASLT_ALGO_CONFIG_ID, &out_stats->algo_id, sizeof(out_stats->algo_id), &sz_w);
        (void)cublasLtMatmulAlgoConfigGetAttribute(
            &best_algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &out_stats->tile_id, sizeof(out_stats->tile_id), &sz_w);
        (void)cublasLtMatmulAlgoConfigGetAttribute(
            &best_algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &out_stats->splitk, sizeof(out_stats->splitk), &sz_w);
        (void)cublasLtMatmulAlgoConfigGetAttribute(
            &best_algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &out_stats->red_scheme, sizeof(out_stats->red_scheme), &sz_w);
      }
    }
    return CUBLAS_STATUS_SUCCESS;
  }

  // ---------------------------------------------------------------------------
  // Offline Weight Scale Swizzle & Planar Bridge Helpers
  // ---------------------------------------------------------------------------

  static void swizzle_scales_128x4(
      const uint8_t* d_linear_scales,
      uint8_t* d_swizzled_128x4,
      int32_t rows,
      int32_t K,
      cudaStream_t stream = nullptr) {
    if (!d_linear_scales || !d_swizzled_128x4 || rows <= 0 || K <= 0 || (K & 15) != 0) return;
    const size_t total_words = sf_128x4_bytes(rows, K) >> 2;
    const int32_t grid = static_cast<int32_t>(
        std::min<size_t>((total_words + 255ull) >> 8, 4096ull));
    if (grid > 0) {
      k_swizzle_ue4m3_scales_128x4<<<grid, 256, 0, stream>>>(
          d_linear_scales, reinterpret_cast<uint32_t*>(d_swizzled_128x4), rows, K);
    }
  }

  static cudaError_t prepare_weight_from_linear(
      const uint8_t* d_w_q,
      const uint8_t* d_w_s_linear,
      int32_t N,
      int32_t K,
      float scale_2,
      CublasLtNvfp4Weight& out,
      cudaStream_t stream = nullptr,
      float input_scale = 0.0f,
      bool copy_q = false) {
    out = {};
    if (!d_w_q || !d_w_s_linear || N <= 0 || K <= 0 || (K & 15) != 0) {
      return cudaErrorInvalidValue;
    }
    out.N            = N;
    out.K            = K;
    out.scale_2      = scale_2;
    out.scale_2_seg1 = scale_2;
    out.input_scale  = input_scale;
    out.num_segments = 1u;
    out.seg_end[0]   = N;
    out.seg_s2[0]    = scale_2;

    if (copy_q) {
      cudaError_t err = cudaMalloc(&out.d_q, out.q_bytes());
      if (err != cudaSuccess) { out = {}; return err; }
      err = cudaMemcpyAsync(out.d_q, d_w_q, out.q_bytes(), cudaMemcpyDeviceToDevice, stream);
      if (err != cudaSuccess) { cudaFree(out.d_q); out = {}; return err; }
      out.owns_q = 1u;
    } else {
      out.d_q    = const_cast<uint8_t*>(d_w_q);  // Zero-copy share of [N, K/2]
      out.owns_q = 0u;
    }

    cudaError_t err = cudaMalloc(&out.d_sf_128x4, out.sf_bytes());
    if (err != cudaSuccess) {
      if (out.owns_q && out.d_q) cudaFree(out.d_q);
      out = {};
      return err;
    }
    out.owns_sf = 1u;
    swizzle_scales_128x4(d_w_s_linear, out.d_sf_128x4, N, K, stream);
    return cudaGetLastError();
  }

  static cudaError_t prepare_weight_from_planar(
      const uint8_t* d_q_tiles,
      const uint8_t* d_s_tiles,
      int32_t N,
      int32_t K,
      uint8_t is_p6,
      uint8_t p6_base_off,
      float scale_2,
      CublasLtNvfp4Weight& out,
      cudaStream_t stream = nullptr,
      float input_scale = 0.0f) {
    out = {};
    if (!d_q_tiles || !d_s_tiles || N <= 0 || K <= 0 || (K & 15) != 0) {
      return cudaErrorInvalidValue;
    }
    out.N            = N;
    out.K            = K;
    out.scale_2      = scale_2;
    out.scale_2_seg1 = scale_2;
    out.input_scale  = input_scale;
    out.num_segments = 1u;
    out.seg_end[0]   = N;
    out.seg_s2[0]    = scale_2;

    cudaError_t err = cudaMalloc(&out.d_q, out.q_bytes());
    if (err != cudaSuccess) { out = {}; return err; }
    err = cudaMalloc(&out.d_sf_128x4, out.sf_bytes());
    if (err != cudaSuccess) { cudaFree(out.d_q); out = {}; return err; }
    out.owns_q  = 1u;
    out.owns_sf = 1u;

    const int32_t n_row_tiles = (N + 15) >> 4;
    const int32_t n_k128      = (K + 127) >> 7;
    const int32_t n_k256      = (K + 255) >> 8;
    const int32_t q_tiles_tot = n_row_tiles * n_k128;
    const int32_t q_grid      = (q_tiles_tot + 7) >> 3;
    if (q_grid > 0) {
      k_unpack_planar_q_to_rowmajor<<<q_grid, 256, 0, stream>>>(
          d_q_tiles, out.d_q, N, K, n_row_tiles, n_k128);
    }

    const size_t total_words = out.sf_bytes() >> 2;
    const int32_t s_grid = static_cast<int32_t>(
        std::min<size_t>((total_words + 255ull) >> 8, 4096ull));
    if (s_grid > 0) {
      if (is_p6) {
        k_unpack_planar_s_to_128x4<true><<<s_grid, 256, 0, stream>>>(
            d_s_tiles, reinterpret_cast<uint32_t*>(out.d_sf_128x4), N, K, n_k256, p6_base_off);
      } else {
        k_unpack_planar_s_to_128x4<false><<<s_grid, 256, 0, stream>>>(
            d_s_tiles, reinterpret_cast<uint32_t*>(out.d_sf_128x4), N, K, n_k256, 0u);
      }
    }
    return cudaGetLastError();
  }

  static void free_weight(CublasLtNvfp4Weight& w) {
    if (w.owns_q  && w.d_q)        cudaFree(w.d_q);
    if (w.owns_sf && w.d_sf_128x4) cudaFree(w.d_sf_128x4);
    w = {};
  }

  // ---------------------------------------------------------------------------
  // Activation Quantize-and-Swizzle Launchers (100% CUDA Graph Safe)
  // ---------------------------------------------------------------------------

  // Computes dynamic tensor-wide scale_2 into `d_out_s2` (for M<16 QDQ parity in dyn_a4 mode)
  cudaError_t compute_dynamic_s2_bf16(
      const __nv_bfloat16* d_x_bf16,
      float* d_out_s2,
      int32_t M,
      int32_t K,
      cudaStream_t stream = nullptr,
      float* d_out_alpha = nullptr,
      float weight_scale_2 = 1.0f) {
    if (!initialized_ || !d_x_bf16 || !d_out_s2 || !d_amax_partials_ ||
        M <= 0 || K <= 0 || (K & 7) != 0) {
      return cudaErrorInvalidValue;
    }
    const size_t elems = static_cast<size_t>(M) * static_cast<size_t>(K);
    const size_t n_u4  = elems >> 3;
    if (n_u4 == 0ull) return cudaErrorInvalidValue;
    const int32_t grid = static_cast<int32_t>(
        std::max<size_t>(1ull, std::min<size_t>((n_u4 + 255ull) >> 8,
                                                static_cast<size_t>(kMaxAmaxReduceBlocks))));
    k_reduce_amax_bf16_pass1<<<grid, 256, 0, stream>>>(d_x_bf16, d_amax_partials_, elems);
    k_finalize_amax_to_s2<<<1, 256, 0, stream>>>(
        d_amax_partials_, grid, d_out_s2, d_out_alpha, weight_scale_2);
    return cudaGetLastError();
  }

  cudaError_t quantize_bf16_to_nvfp4_128x4(
      const __nv_bfloat16* d_x_bf16,
      CublasLtNvfp4Act& dst_act,
      int32_t M,
      int32_t K,
      float static_s2,           // > 0.0f: single-pass static; <= 0.0f: dynamic GPU amax
      float weight_scale_2,      // fused into dst_act.d_alpha / d_alpha_dev_ in dynamic mode
      cudaStream_t stream = nullptr,
      int32_t M_q_pad = 0) {
    const int32_t m_pad = (M_q_pad >= M) ? M_q_pad : M;
    if (!d_x_bf16 || !dst_act.d_q || !dst_act.d_sf_128x4 ||
        M <= 0 || K <= 0 || (K & 15) != 0 || K > dst_act.K || m_pad > dst_act.max_M) {
      return cudaErrorInvalidValue;
    }
    const float* s2_ptr = nullptr;

    if (static_s2 <= 0.0f) {
      if (!dst_act.d_s2 || !d_amax_partials_) return cudaErrorInvalidValue;
      const size_t elems = static_cast<size_t>(M) * static_cast<size_t>(K);
      const size_t n_u4  = elems >> 3;
      if (n_u4 == 0ull) return cudaErrorInvalidValue;
      const int32_t grid = static_cast<int32_t>(
          std::max<size_t>(1ull, std::min<size_t>((n_u4 + 255ull) >> 8,
                                                  static_cast<size_t>(kMaxAmaxReduceBlocks))));
      float* alpha_dst = dst_act.d_alpha ? dst_act.d_alpha : d_alpha_dev_;
      k_reduce_amax_bf16_pass1<<<grid, 256, 0, stream>>>(d_x_bf16, d_amax_partials_, elems);
      k_finalize_amax_to_s2<<<1, 256, 0, stream>>>(
          d_amax_partials_, grid, dst_act.d_s2, alpha_dst, weight_scale_2);
      s2_ptr = dst_act.d_s2;
    }

    const int32_t num_k_tiles = sf_128x4_k_tiles(K);
    const size_t  total_quads = static_cast<size_t>(pad_rows_128(m_pad)) *
                                static_cast<size_t>(num_k_tiles);
    const int32_t q_grid = static_cast<int32_t>(
        std::min<size_t>((total_quads + 63ull) >> 6, 4096ull));
    if (q_grid <= 0) return cudaErrorInvalidValue;
    k_quant_bf16_to_nvfp4_swizzle_128x4<<<q_grid, 256, 0, stream>>>(
        d_x_bf16, dst_act.d_q, reinterpret_cast<uint32_t*>(dst_act.d_sf_128x4),
        s2_ptr, static_s2, M, m_pad, K);
    return cudaGetLastError();
  }

  // Wave 10.5/10.6: Single-pass per-row dynamic BF16 -> NVFP4 + F8_128x4 (PDL, 100% row-independent!)
  cudaError_t quantize_bf16_to_nvfp4_rowwise_128x4(
      const __nv_bfloat16* d_x_bf16,
      CublasLtNvfp4Act& dst_act,
      float* d_row_s2,
      int32_t M,
      int32_t K,
      cudaStream_t stream = nullptr,
      int32_t M_q_pad = 0) {
    const int32_t m_pad = (M_q_pad >= M) ? M_q_pad : M;
    if (!d_x_bf16 || !dst_act.d_q || !dst_act.d_sf_128x4 || !d_row_s2 ||
        M <= 0 || K <= 0 || (K & 15) != 0 || K > dst_act.K || m_pad > dst_act.max_M) {
      return cudaErrorInvalidValue;
    }
    const int32_t grid = (m_pad <= 16) ? m_pad : pad_rows_128(m_pad);
    return detail::launch_pdl(
        k_quant_bf16_to_nvfp4_rowwise_128x4,
        dim3(static_cast<uint32_t>(grid)), dim3(256), 0, stream,
        d_x_bf16, dst_act.d_q, reinterpret_cast<uint32_t*>(dst_act.d_sf_128x4),
        d_row_s2, M, m_pad, K);
  }

  // Wave 10.6: Single-pass per-row dynamic FP32 -> NVFP4 + F8_128x4 (PDL, for Sm120DFlash2CublasLt!)
  cudaError_t quantize_f32_to_nvfp4_rowwise_128x4(
      const float* d_x_f32,
      CublasLtNvfp4Act& dst_act,
      float* d_row_s2,
      int32_t M,
      int32_t K,
      cudaStream_t stream = nullptr,
      int32_t M_q_pad = 0) {
    const int32_t m_pad = (M_q_pad >= M) ? M_q_pad : M;
    if (!d_x_f32 || !dst_act.d_q || !dst_act.d_sf_128x4 || !d_row_s2 ||
        M <= 0 || K <= 0 || (K & 15) != 0 || K > dst_act.K || m_pad > dst_act.max_M) {
      return cudaErrorInvalidValue;
    }
    const int32_t grid = pad_rows_128(m_pad);
    return detail::launch_pdl(
        k_quant_f32_to_nvfp4_rowwise_128x4,
        dim3(static_cast<uint32_t>(grid)), dim3(256), 0, stream,
        d_x_f32, dst_act.d_q, reinterpret_cast<uint32_t*>(dst_act.d_sf_128x4),
        d_row_s2, M, m_pad, K);
  }

  // Wave 10.6: Fused DFlash-2 conv_prepare -> per-row dynamic NVFP4 + F8_128x4 (PDL, 0 intermediate DRAM!)
  cudaError_t df2_conv_prepare_to_nvfp4_rowwise_128x4(
      const float* d_x_f32,
      const float* d_dyn_f32,
      const float* d_base_f32,
      CublasLtNvfp4Act& dst_act,
      float* d_row_s2,
      int32_t M,
      int32_t H,
      int32_t block_stride,
      cudaStream_t stream = nullptr,
      int32_t M_q_pad = 0) {
    const int32_t m_pad = (M_q_pad >= M) ? M_q_pad : M;
    if (!d_x_f32 || !d_dyn_f32 || !d_base_f32 || !dst_act.d_q || !dst_act.d_sf_128x4 || !d_row_s2 ||
        M <= 0 || H <= 0 || (H & 15) != 0 || H > dst_act.K || m_pad > dst_act.max_M) {
      return cudaErrorInvalidValue;
    }
    const int32_t grid = pad_rows_128(m_pad);
    const size_t  smem = static_cast<size_t>(H) * sizeof(float);
    return detail::launch_pdl(
        k_df2_conv_prepare_to_nvfp4_rowwise_128x4,
        dim3(static_cast<uint32_t>(grid)), dim3(256), smem, stream,
        d_x_f32, d_dyn_f32, d_base_f32, dst_act.d_q,
        reinterpret_cast<uint32_t*>(dst_act.d_sf_128x4), d_row_s2,
        M, m_pad, H, block_stride);
  }

  // Wave 10.5/10.6: Fused RMSNorm -> NVFP4 + F8_128x4 (PDL, 100% row-independent!)
  cudaError_t fused_rmsnorm_to_nvfp4_128x4(
      const __nv_bfloat16* d_x_bf16,
      const __nv_bfloat16* d_norm_w,
      __nv_bfloat16* d_bf16_opt,
      CublasLtNvfp4Act& dst_act,
      int32_t M,
      int32_t K,
      float eps,
      bool is_centered,
      float static_s2,              // > 0.0f: static; <= 0.0f: 1-pass per-row dynamic into d_row_s2_opt
      float* d_row_s2_opt = nullptr,
      cudaStream_t stream = nullptr,
      int32_t M_q_pad = 0) {
    const int32_t m_pad = (M_q_pad >= M) ? M_q_pad : M;
    if (!d_x_bf16 || !d_norm_w || !dst_act.d_q || !dst_act.d_sf_128x4 ||
        M <= 0 || K <= 0 || (K & 15) != 0 || K > dst_act.K || m_pad > dst_act.max_M) {
      return cudaErrorInvalidValue;
    }
    const int32_t grid = (m_pad <= 16) ? m_pad : pad_rows_128(m_pad);
    const size_t  smem = static_cast<size_t>(K) * sizeof(__nv_bfloat16);
    if (is_centered) {
      return detail::launch_pdl(
          k_fused_rmsnorm_to_nvfp4_swizzle_128x4<true>,
          dim3(static_cast<uint32_t>(grid)), dim3(256), smem, stream,
          d_x_bf16, d_norm_w, d_bf16_opt, dst_act.d_q,
          reinterpret_cast<uint32_t*>(dst_act.d_sf_128x4), d_row_s2_opt,
          static_s2, eps, M, m_pad, K);
    }
    return detail::launch_pdl(
        k_fused_rmsnorm_to_nvfp4_swizzle_128x4<false>,
        dim3(static_cast<uint32_t>(grid)), dim3(256), smem, stream,
        d_x_bf16, d_norm_w, d_bf16_opt, dst_act.d_q,
        reinterpret_cast<uint32_t*>(dst_act.d_sf_128x4), d_row_s2_opt,
        static_s2, eps, M, m_pad, K);
  }

  // Wave 10.5/10.6: Fused PostNorm + Residual + PreNorm -> NVFP4 + F8_128x4 (PDL, 100% row-independent!)
  cudaError_t fused_postnorm_res_prenorm_to_nvfp4_128x4(
      const __nv_bfloat16* d_sub_out,
      const __nv_bfloat16* d_res_in,
      const __nv_bfloat16* d_w_post,
      const __nv_bfloat16* d_w_pre,
      __nv_bfloat16* d_res_out,
      __nv_bfloat16* d_pre_bf16_opt,
      CublasLtNvfp4Act& dst_act,
      int32_t M,
      int32_t K,
      float eps_post,
      float eps_pre,
      bool pre_is_centered,
      float static_s2,
      float* d_row_s2_opt = nullptr,
      cudaStream_t stream = nullptr,
      int32_t M_q_pad = 0,
      const float* d_sub_row_scale = nullptr) {
    const int32_t m_pad = (M_q_pad >= M) ? M_q_pad : M;
    if (!d_sub_out || !d_res_in || !d_w_post || !d_w_pre || !d_res_out ||
        !dst_act.d_q || !dst_act.d_sf_128x4 ||
        M <= 0 || K <= 0 || (K & 15) != 0 || K > dst_act.K || m_pad > dst_act.max_M) {
      return cudaErrorInvalidValue;
    }
    const int32_t grid = (m_pad <= 16) ? m_pad : pad_rows_128(m_pad);
    const size_t  smem = static_cast<size_t>(K) * sizeof(__nv_bfloat16);
    if (pre_is_centered) {
      return detail::launch_pdl(
          k_fused_postnorm_res_prenorm_to_nvfp4_swizzle_128x4<true>,
          dim3(static_cast<uint32_t>(grid)), dim3(256), smem, stream,
          d_sub_out, d_res_in, d_w_post, d_w_pre, d_res_out, d_pre_bf16_opt,
          dst_act.d_q, reinterpret_cast<uint32_t*>(dst_act.d_sf_128x4), d_row_s2_opt,
          static_s2, eps_post, eps_pre, M, m_pad, K, d_sub_row_scale);
    }
    return detail::launch_pdl(
        k_fused_postnorm_res_prenorm_to_nvfp4_swizzle_128x4<false>,
        dim3(static_cast<uint32_t>(grid)), dim3(256), smem, stream,
        d_sub_out, d_res_in, d_w_post, d_w_pre, d_res_out, d_pre_bf16_opt,
        dst_act.d_q, reinterpret_cast<uint32_t*>(dst_act.d_sf_128x4), d_row_s2_opt,
        static_s2, eps_post, eps_pre, M, m_pad, K, d_sub_row_scale);
  }

  // Wave 10.6: 1-pass per-row dynamic (or static) GateUp SwiGLU -> NVFP4 + F8_128x4 (PDL, 100% row-independent!)
  cudaError_t fused_gate_up_swiglu_to_nvfp4_rowwise_128x4(
      const __nv_bfloat16* d_gate_up_bf16,
      CublasLtNvfp4Act& dst_act,
      const float* d_row_s2_in,
      float* d_row_s2_out,
      int32_t M,
      int32_t I,
      float static_s2,
      float gate_post_scale = 1.0f,
      float up_post_scale   = 1.0f,
      cudaStream_t stream   = nullptr,
      int32_t M_q_pad       = 0,
      __nv_bfloat16* d_mlp_act_bf16_opt = nullptr) {
    const int32_t m_pad = (M_q_pad >= M) ? M_q_pad : M;
    if (!d_gate_up_bf16 || !dst_act.d_q || !dst_act.d_sf_128x4 ||
        (!(static_s2 > 0.0f) && !d_row_s2_out) ||
        M <= 0 || I <= 0 || (I & 15) != 0 || I > dst_act.K || m_pad > dst_act.max_M) {
      return cudaErrorInvalidValue;
    }
    const int32_t grid = (m_pad <= 16) ? m_pad : pad_rows_128(m_pad);
    return detail::launch_pdl(
        k_fused_gate_up_swiglu_to_nvfp4_rowwise_128x4,
        dim3(static_cast<uint32_t>(grid)), dim3(256), 0, stream,
        d_gate_up_bf16, dst_act.d_q, reinterpret_cast<uint32_t*>(dst_act.d_sf_128x4),
        d_row_s2_in, d_row_s2_out, static_s2, gate_post_scale, up_post_scale,
        M, m_pad, I, d_mlp_act_bf16_opt);
  }

  // Wave 10.6: Fast 1-launch 2D vectorized PDL segment & rowwise BF16 rescale (no-op if unneeded!)
  static cublasStatus_t rescale_segments_bf16(
      const CublasLtNvfp4Weight& W,
      __nv_bfloat16* d_y,
      int32_t M,
      const float* d_row_s2_or_null,
      cudaStream_t stream) {
    if (M <= 0 || W.N <= 0) return CUBLAS_STATUS_SUCCESS;
    if (d_row_s2_or_null == nullptr && W.num_segments <= 1u && W.has_two_segs == 0u) {
      return CUBLAS_STATUS_SUCCESS;
    }
    int32_t seg0_end = W.N, seg1_end = W.N, seg2_end = W.N;
    float r1 = 1.0f, r2 = 1.0f, r3 = 1.0f;
    if (W.num_segments > 1u || W.has_two_segs != 0u) {
      const float s0 = (W.num_segments > 1u) ? W.seg_s2[0] : W.scale_2;
      if (!(s0 > 0.0f)) return CUBLAS_STATUS_INVALID_VALUE;
      const float inv_s0 = 1.0f / s0;
      if (W.num_segments > 1u) {
        seg0_end = W.seg_end[0];
        seg1_end = (W.num_segments > 2u) ? W.seg_end[1] : W.N;
        seg2_end = (W.num_segments > 3u) ? W.seg_end[2] : W.N;
        r1 = W.seg_s2[1] * inv_s0;
        r2 = ((W.num_segments > 2u) ? W.seg_s2[2] : W.seg_s2[1]) * inv_s0;
        r3 = ((W.num_segments > 3u) ? W.seg_s2[3] : ((W.num_segments > 2u) ? W.seg_s2[2] : W.seg_s2[1])) * inv_s0;
      } else {
        seg0_end = W.N >> 1;
        r1 = r2 = r3 = W.scale_2_seg1 * inv_s0;
      }
    }
    const bool need_seg = (seg0_end < W.N) && (r1 != 1.0f || r2 != 1.0f || r3 != 1.0f);
    if (d_row_s2_or_null == nullptr && !need_seg) {
      return CUBLAS_STATUS_SUCCESS;
    }

    const int32_t by = std::max<int32_t>(1, std::min<int32_t>(M, 65535));
    if (d_row_s2_or_null != nullptr) {
      const int32_t amask = need_seg ? (seg0_end | seg1_end | seg2_end | W.N) : W.N;
      const bool aligned8 = ((amask & 7) == 0) && ((reinterpret_cast<uintptr_t>(d_y) & 15u) == 0u);
      const bool aligned2 = ((amask & 1) == 0) && ((reinterpret_cast<uintptr_t>(d_y) & 3u) == 0u);
      const int32_t items = aligned8 ? (W.N >> 3) : (aligned2 ? (W.N >> 1) : W.N);
      const int32_t bx    = std::max<int32_t>(1, std::min<int32_t>((items + 255) >> 8, 1024));
      const cudaError_t err = need_seg
          ? detail::launch_pdl(
                k_rescale_rowwise_and_seg_bf16<true>,
                dim3(static_cast<uint32_t>(bx), static_cast<uint32_t>(by)), dim3(256), 0, stream,
                d_y, d_row_s2_or_null, M, W.N, seg0_end, seg1_end, seg2_end, r1, r2, r3)
          : detail::launch_pdl(
                k_rescale_rowwise_and_seg_bf16<false>,
                dim3(static_cast<uint32_t>(bx), static_cast<uint32_t>(by)), dim3(256), 0, stream,
                d_y, d_row_s2_or_null, M, W.N, W.N, W.N, W.N, 1.0f, 1.0f, 1.0f);
      return (err == cudaSuccess) ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_EXECUTION_FAILED;
    }

    const int32_t tail_cols = W.N - seg0_end;
    const int32_t amask     = (seg0_end | seg1_end | seg2_end | W.N);
    const bool aligned8     = ((amask & 7) == 0) && ((reinterpret_cast<uintptr_t>(d_y) & 15u) == 0u);
    const bool aligned2     = ((amask & 1) == 0) && ((reinterpret_cast<uintptr_t>(d_y) & 3u) == 0u);
    const int32_t items     = aligned8 ? (tail_cols >> 3) : (aligned2 ? (tail_cols >> 1) : tail_cols);
    const int32_t bx        = std::max<int32_t>(1, std::min<int32_t>((items + 255) >> 8, 1024));
    const cudaError_t err   = detail::launch_pdl(
        k_rescale_multi_seg_bf16,
        dim3(static_cast<uint32_t>(bx), static_cast<uint32_t>(by)), dim3(256), 0, stream,
        d_y, M, W.N, seg0_end, seg1_end, seg2_end, r1, r2, r3);
    return (err == cudaSuccess) ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_EXECUTION_FAILED;
  }

  // Wave 10.6: Fast 1-launch 2D vectorized PDL BF16 -> FP32 rescale (for Sm120DFlash2CublasLt)
  static cublasStatus_t rescale_bf16_to_f32(
      const CublasLtNvfp4Weight& W,
      const __nv_bfloat16* d_src_bf16,
      float* d_dst_f32,
      int32_t M,
      const float* d_row_s2_or_null,
      float out_scale,
      cudaStream_t stream) {
    if (M <= 0 || W.N <= 0) return CUBLAS_STATUS_SUCCESS;
    int32_t seg0_end = W.N, seg1_end = W.N, seg2_end = W.N;
    float r1 = 1.0f, r2 = 1.0f, r3 = 1.0f;
    if (W.num_segments > 1u || W.has_two_segs != 0u) {
      const float s0 = (W.num_segments > 1u) ? W.seg_s2[0] : W.scale_2;
      if (!(s0 > 0.0f)) return CUBLAS_STATUS_INVALID_VALUE;
      const float inv_s0 = 1.0f / s0;
      if (W.num_segments > 1u) {
        seg0_end = W.seg_end[0];
        seg1_end = (W.num_segments > 2u) ? W.seg_end[1] : W.N;
        seg2_end = (W.num_segments > 3u) ? W.seg_end[2] : W.N;
        r1 = W.seg_s2[1] * inv_s0;
        r2 = ((W.num_segments > 2u) ? W.seg_s2[2] : W.seg_s2[1]) * inv_s0;
        r3 = ((W.num_segments > 3u) ? W.seg_s2[3] : ((W.num_segments > 2u) ? W.seg_s2[2] : W.seg_s2[1])) * inv_s0;
      } else {
        seg0_end = W.N >> 1;
        r1 = r2 = r3 = W.scale_2_seg1 * inv_s0;
      }
    }
    const bool need_seg = (seg0_end < W.N) && (r1 != 1.0f || r2 != 1.0f || r3 != 1.0f);
    const int32_t amask = need_seg ? (seg0_end | seg1_end | seg2_end | W.N) : W.N;
    const bool aligned8 = ((amask & 7) == 0) &&
                          ((reinterpret_cast<uintptr_t>(d_src_bf16) & 15u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(d_dst_f32)  & 15u) == 0u);
    const int32_t items = aligned8 ? (W.N >> 3) : W.N;
    const int32_t bx    = std::max<int32_t>(1, std::min<int32_t>((items + 255) >> 8, 1024));
    const int32_t by    = std::max<int32_t>(1, std::min<int32_t>(M, 65535));
    const cudaError_t err = need_seg
        ? detail::launch_pdl(
              k_rescale_bf16_to_f32_rowwise_and_seg<true>,
              dim3(static_cast<uint32_t>(bx), static_cast<uint32_t>(by)), dim3(256), 0, stream,
              d_src_bf16, d_dst_f32, d_row_s2_or_null, M, W.N, seg0_end, seg1_end, seg2_end,
              r1, r2, r3, out_scale)
        : detail::launch_pdl(
              k_rescale_bf16_to_f32_rowwise_and_seg<false>,
              dim3(static_cast<uint32_t>(bx), static_cast<uint32_t>(by)), dim3(256), 0, stream,
              d_src_bf16, d_dst_f32, d_row_s2_or_null, M, W.N, W.N, W.N, W.N,
              1.0f, 1.0f, 1.0f, out_scale);
    return (err == cudaSuccess) ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_EXECUTION_FAILED;
  }

  cudaError_t fused_gate_up_swiglu_to_nvfp4_128x4(
      const __nv_bfloat16* d_gate_up_bf16,  // [M, 2 * I]
      CublasLtNvfp4Act& dst_act,            // [M, I] ready for Down projection
      int32_t M,
      int32_t I,
      float static_s2,                      // > 0.0f: single-pass static; <= 0.0f: dynamic GPU amax
      float down_weight_scale_2,
      float gate_post_scale = 1.0f,
      float up_post_scale   = 1.0f,
      cudaStream_t stream   = nullptr,
      int32_t M_q_pad       = 0,
      __nv_bfloat16* d_mlp_act_bf16_opt = nullptr) {
    const int32_t m_pad = (M_q_pad >= M) ? M_q_pad : M;
    if (!d_gate_up_bf16 || !dst_act.d_q || !dst_act.d_sf_128x4 ||
        M <= 0 || I <= 0 || (I & 15) != 0 || I > dst_act.K || m_pad > dst_act.max_M) {
      return cudaErrorInvalidValue;
    }
    const float* s2_ptr = nullptr;

    if (static_s2 <= 0.0f) {
      if (!dst_act.d_s2 || !d_amax_partials_) return cudaErrorInvalidValue;
      const size_t total_u4 = static_cast<size_t>(M) * static_cast<size_t>(I >> 3);
      if (total_u4 == 0ull) return cudaErrorInvalidValue;
      const int32_t grid = static_cast<int32_t>(
          std::max<size_t>(1ull, std::min<size_t>((total_u4 + 255ull) >> 8,
                                                  static_cast<size_t>(kMaxAmaxReduceBlocks))));
      float* alpha_dst = dst_act.d_alpha ? dst_act.d_alpha : d_alpha_dev_;
      k_reduce_amax_swiglu_bf16_pass1<<<grid, 256, 0, stream>>>(
          d_gate_up_bf16, d_amax_partials_, M, I, gate_post_scale, up_post_scale);
      k_finalize_amax_to_s2<<<1, 256, 0, stream>>>(
          d_amax_partials_, grid, dst_act.d_s2, alpha_dst, down_weight_scale_2);
      s2_ptr = dst_act.d_s2;
    }

    const int32_t num_k_tiles = sf_128x4_k_tiles(I);
    int32_t q_grid = 0;
    if (m_pad <= 16) {
      const size_t  live_quads = static_cast<size_t>(M) * static_cast<size_t>(num_k_tiles);
      const int32_t live_ctas  = static_cast<int32_t>((live_quads + 63ull) >> 6);
      q_grid = std::max<int32_t>(1, std::min<int32_t>(std::max<int32_t>(live_ctas, 16), 4096));
    } else {
      const size_t total_quads = static_cast<size_t>(pad_rows_128(m_pad)) *
                                 static_cast<size_t>(num_k_tiles);
      q_grid = static_cast<int32_t>(
          std::min<size_t>((total_quads + 63ull) >> 6, 4096ull));
    }
    if (q_grid <= 0) return cudaErrorInvalidValue;
    return detail::launch_pdl(
        k_fused_gate_up_swiglu_to_nvfp4_swizzle_128x4,
        dim3(static_cast<uint32_t>(q_grid)), dim3(256), 0, stream,
        d_gate_up_bf16, dst_act.d_q, reinterpret_cast<uint32_t*>(dst_act.d_sf_128x4),
        s2_ptr, static_s2, gate_post_scale, up_post_scale, M, m_pad, I, d_mlp_act_bf16_opt);
  }

  // ---------------------------------------------------------------------------
  // Core CUDA-Graph Capture-Safe NVFP4 Matmul Dispatch
  // Computes: Y_bf16 [M, N] = alpha * (X_nvfp4 [M, K] @ W_nvfp4 [N, K]^T)
  // ---------------------------------------------------------------------------

  cublasStatus_t matmul_host_alpha(
      const CublasLtNvfp4Weight& W,
      const CublasLtNvfp4Act& X,
      __nv_bfloat16* d_Y_bf16,
      int32_t M,
      float alpha_host,
      cudaStream_t stream = nullptr) {
    return matmul_impl(W, X, d_Y_bf16, M, &alpha_host, false, stream);
  }

  cublasStatus_t matmul_device_alpha(
      const CublasLtNvfp4Weight& W,
      const CublasLtNvfp4Act& X,
      __nv_bfloat16* d_Y_bf16,
      int32_t M,
      const float* d_alpha_ptr,  // nullptr -> uses X.d_alpha (or fallback d_alpha_dev_)
      cudaStream_t stream = nullptr) {
    const float* alpha_p = (d_alpha_ptr != nullptr)
                               ? d_alpha_ptr
                               : (X.d_alpha != nullptr ? X.d_alpha : d_alpha_dev_);
    return matmul_impl(W, X, d_Y_bf16, M, alpha_p, true, stream);
  }

  // End-to-end BF16 -> NVFP4+128x4 -> cublasLtMatmul -> BF16 linear projection
  // Automatically rescales segments 1..3 for multi-segment fused weights unless disabled.
  cublasStatus_t linear_bf16(
      const CublasLtNvfp4Weight& W,
      const __nv_bfloat16* d_X_bf16,
      __nv_bfloat16* d_Y_bf16,
      CublasLtNvfp4Act& scratch_act,
      int32_t M,
      cudaStream_t stream = nullptr,
      float override_static_s2 = 0.0f,
      bool apply_seg_rescale = true,
      int32_t M_out_cap = 0) {
    if (!initialized_) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!d_X_bf16 || !d_Y_bf16 || !W.d_q || !W.d_sf_128x4 ||
        M <= 0 || W.N <= 0 || W.K <= 0 || (W.K & 15) != 0 ||
        W.K > scratch_act.K || M > scratch_act.max_M) {
      return CUBLAS_STATUS_INVALID_VALUE;
    }
    const float static_s2 = (override_static_s2 > 0.0f) ? override_static_s2 : W.input_scale;
    const bool dev_alpha  = !(static_s2 > 0.0f);
    // Use prewarmed M-bucket when caller provides M_out_cap >= Mb and scratch fits Mb
    const int32_t M_eff = select_m_pad(M, std::min<int32_t>(M_out_cap > 0 ? M_out_cap : M, scratch_act.max_M));

    // Prevent partial graph capture by verifying plan availability BEFORE launching quantizer
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
        cap_status != cudaStreamCaptureStatusNone &&
        !has_plan(W.N, W.K, M_eff, dev_alpha)) {
      return CUBLAS_STATUS_NOT_INITIALIZED;
    }

    const cudaError_t qerr = quantize_bf16_to_nvfp4_128x4(
        d_X_bf16, scratch_act, M, W.K, static_s2, W.scale_2, stream, M_eff);
    if (qerr != cudaSuccess) return CUBLAS_STATUS_INVALID_VALUE;

    cublasStatus_t st = dev_alpha
        ? matmul_device_alpha(W, scratch_act, d_Y_bf16, M_eff, nullptr, stream)
        : matmul_host_alpha(W, scratch_act, d_Y_bf16, M_eff, static_s2 * W.scale_2, stream);
    if (st != CUBLAS_STATUS_SUCCESS) return st;

    if (apply_seg_rescale && (W.num_segments > 1u || W.has_two_segs != 0u)) {
      return rescale_segments_bf16(W, d_Y_bf16, M, nullptr, stream);
    }
    return CUBLAS_STATUS_SUCCESS;
  }

  // End-to-end Fused MLP: GateUp [2*I, H] -> SwiGLU+NVFP4+128x4 -> Down [H, I]
  cublasStatus_t mlp_swiglu_bf16(
      const CublasLtNvfp4Weight& W_gate_up,
      const CublasLtNvfp4Weight& W_down,
      const __nv_bfloat16* d_X_bf16,       // [M, H]
      __nv_bfloat16* d_gate_up_buf,        // [M, 2 * I] BF16 scratch
      __nv_bfloat16* d_Y_bf16,             // [M, H] output
      CublasLtNvfp4Act& act_h_scratch,     // [max_M, H]
      CublasLtNvfp4Act& act_i_scratch,     // [max_M, I]
      int32_t M,
      cudaStream_t stream = nullptr,
      float gate_up_static_s2 = 0.0f,
      float down_static_s2    = 0.0f,
      int32_t M_out_cap       = 0) {
    if (!initialized_) return CUBLAS_STATUS_NOT_INITIALIZED;
    const int32_t I = W_down.K;
    if (!d_X_bf16 || !d_gate_up_buf || !d_Y_bf16 ||
        M <= 0 || I <= 0 || W_gate_up.N != 2 * I ||
        W_gate_up.K <= 0 || (W_gate_up.K & 15) != 0 || (I & 15) != 0 ||
        W_gate_up.K > act_h_scratch.K || I > act_i_scratch.K ||
        M > act_h_scratch.max_M || M > act_i_scratch.max_M) {
      return CUBLAS_STATUS_INVALID_VALUE;
    }

    const float gu_s2 = (gate_up_static_s2 > 0.0f) ? gate_up_static_s2 : W_gate_up.input_scale;
    const float dn_s2 = (down_static_s2 > 0.0f) ? down_static_s2 : W_down.input_scale;
    const int32_t max_buf = std::min<int32_t>(
        M_out_cap > 0 ? M_out_cap : M,
        std::min<int32_t>(act_h_scratch.max_M, act_i_scratch.max_M));
    const int32_t M_eff = select_m_pad(M, max_buf);

    // Pre-check BOTH plans during capture so we never emit a half-captured graph
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
        cap_status != cudaStreamCaptureStatusNone) {
      if (!has_plan(W_gate_up.N, W_gate_up.K, M_eff, !(gu_s2 > 0.0f)) ||
          !has_plan(W_down.N, W_down.K, M_eff, !(dn_s2 > 0.0f))) {
        return CUBLAS_STATUS_NOT_INITIALIZED;
      }
    }

    // Step 1: GateUp NVFP4 GEMM (skip standalone segment rescale -- fused into Step 2 SwiGLU!)
    cublasStatus_t st = linear_bf16(
        W_gate_up, d_X_bf16, d_gate_up_buf, act_h_scratch, M, stream,
        gate_up_static_s2, /*apply_seg_rescale=*/false, M_out_cap);
    if (st != CUBLAS_STATUS_SUCCESS) return st;

    // Step 2: Fused SwiGLU -> NVFP4 + F8_128x4 (handles distinct s2_gate != s2_up cleanly)
    const float up_ratio =
        ((W_gate_up.has_two_segs || W_gate_up.num_segments >= 2u) && W_gate_up.scale_2 > 0.0f)
            ? (W_gate_up.scale_2_seg1 / W_gate_up.scale_2)
            : 1.0f;
    const cudaError_t qerr = fused_gate_up_swiglu_to_nvfp4_128x4(
        d_gate_up_buf, act_i_scratch, M, I, dn_s2, W_down.scale_2,
        1.0f, up_ratio, stream, M_eff);
    if (qerr != cudaSuccess) return CUBLAS_STATUS_INVALID_VALUE;

    // Step 3: Down NVFP4 GEMM
    if (dn_s2 > 0.0f) {
      return matmul_host_alpha(W_down, act_i_scratch, d_Y_bf16, M_eff, dn_s2 * W_down.scale_2, stream);
    }
    return matmul_device_alpha(W_down, act_i_scratch, d_Y_bf16, M_eff, nullptr, stream);
  }

  float* device_alpha_scratch() noexcept { return d_alpha_dev_; }

 private:
  void destroy_locked() {
    for (auto& kv : plans_) {
      kv.second.destroy();
    }
    plans_.clear();
    if (d_beta_zero_dev_) { cudaFree(d_beta_zero_dev_); d_beta_zero_dev_ = nullptr; }
    if (d_alpha_dev_)     { cudaFree(d_alpha_dev_);     d_alpha_dev_ = nullptr; }
    if (d_amax_partials_) { cudaFree(d_amax_partials_); d_amax_partials_ = nullptr; }
    if (d_workspace_)     { cudaFree(d_workspace_);     d_workspace_ = nullptr; }
    workspace_bytes_ = 0;
    if (pref_)   { cublasLtMatmulPreferenceDestroy(pref_); pref_ = nullptr; }
    if (handle_) { cublasLtDestroy(handle_);               handle_ = nullptr; }
    initialized_ = false;
  }

  int32_t prewarm_glimmer_15_plans_locked() {
    int32_t ok_count = 0;
    for (const auto& s : kGlimmer15Shapes) {
      for (int32_t m : kGlimmer15MBuckets) {
        if (register_plan_locked(s.N, s.K, m, false) == CUBLAS_STATUS_SUCCESS) ++ok_count;
        if (register_plan_locked(s.N, s.K, m, true)  == CUBLAS_STATUS_SUCCESS) ++ok_count;
      }
    }
    return ok_count;
  }

  int32_t prewarm_dflash2_plans_locked(int32_t max_m, int32_t max_lm_m) {
    int32_t ok_count = 0;
    for (const auto& s : kDFlash2Shapes) {
      const bool is_lm = (s.N == 202048);
      const int32_t m_cap = is_lm ? max_lm_m : max_m;
      for (int32_t m : kDFlash2MBuckets) {
        if (m > m_cap) continue;
        if (register_plan_locked(s.N, s.K, m, false) == CUBLAS_STATUS_SUCCESS) ++ok_count;
      }
    }
    return ok_count;
  }

  cublasStatus_t register_plan_locked(int32_t N, int32_t K, int32_t M, bool device_alpha) {
    if (!handle_ || !pref_) return CUBLAS_STATUS_NOT_INITIALIZED;
    if ((K & 15) != 0 || K <= 0 || N <= 0 || M <= 0) return CUBLAS_STATUS_INVALID_VALUE;

    const PlanKey key{N, K, M, device_alpha ? uint8_t(1) : uint8_t(0)};
    auto it = plans_.find(key);
    if (it != plans_.end() && it->second.valid) {
      return CUBLAS_STATUS_SUCCESS;
    }

    CachedMatmulPlan plan{};
    cublasStatus_t st = cublasLtMatmulDescCreate(&plan.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    if (st != CUBLAS_STATUS_SUCCESS) return st;

    const cublasOperation_t opA = CUBLAS_OP_T;
    const cublasOperation_t opB = CUBLAS_OP_N;
    const cublasLtMatmulMatrixScale_t sc_mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    const cublasLtPointerMode_t ptr_mode =
        device_alpha ? CUBLASLT_POINTER_MODE_DEVICE : CUBLASLT_POINTER_MODE_HOST;

    auto set_op_attr = [&](cublasLtMatmulDescAttributes_t attr, const void* buf, size_t sz) {
      return cublasLtMatmulDescSetAttribute(plan.op_desc, attr, buf, sz);
    };

    if ((st = set_op_attr(CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA))) != CUBLAS_STATUS_SUCCESS ||
        (st = set_op_attr(CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB))) != CUBLAS_STATUS_SUCCESS ||
        (st = set_op_attr(CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sc_mode, sizeof(sc_mode))) != CUBLAS_STATUS_SUCCESS ||
        (st = set_op_attr(CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sc_mode, sizeof(sc_mode))) != CUBLAS_STATUS_SUCCESS ||
        (st = set_op_attr(CUBLASLT_MATMUL_DESC_POINTER_MODE, &ptr_mode, sizeof(ptr_mode))) != CUBLAS_STATUS_SUCCESS) {
      plan.destroy();
      return st;
    }

    if ((st = cublasLtMatrixLayoutCreate(&plan.descA, CUDA_R_4F_E2M1, K, N, K)) != CUBLAS_STATUS_SUCCESS ||
        (st = cublasLtMatrixLayoutCreate(&plan.descB, CUDA_R_4F_E2M1, K, M, K)) != CUBLAS_STATUS_SUCCESS ||
        (st = cublasLtMatrixLayoutCreate(&plan.descD, CUDA_R_16BF,    N, M, N)) != CUBLAS_STATUS_SUCCESS) {
      plan.destroy();
      return st;
    }

    const void* dummy_ptr = d_workspace_ ? d_workspace_ : reinterpret_cast<const void*>(d_alpha_dev_);
    if ((st = set_op_attr(CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dummy_ptr, sizeof(dummy_ptr))) != CUBLAS_STATUS_SUCCESS ||
        (st = set_op_attr(CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dummy_ptr, sizeof(dummy_ptr))) != CUBLAS_STATUS_SUCCESS) {
      plan.destroy();
      return st;
    }

    // Wave 10.5 Small-M Canonical Algo Pinning:
    // For M in (16..64], reuse M=16's exact cublasLtMatmulAlgo_t if valid so M=1 (M_pad=16),
    // M=16 (TREE16), M=32, M=48, and M=64 (OMNI64) execute the EXACT same CTA tile & split-K
    // reduction order -> guaranteed 100% BIT-EXACT row-0 parity!
    bool pinned_ok = false;
    if (pin_small_m_algo_ && M > 16 && M <= 64) {
      const PlanKey k16{N, K, 16, device_alpha ? uint8_t(1) : uint8_t(0)};
      auto it16 = plans_.find(k16);
      if (it16 == plans_.end() || !it16->second.valid) {
        (void)register_plan_locked(N, K, 16, device_alpha);
        it16 = plans_.find(k16);
      }
      if (it16 != plans_.end() && it16->second.valid) {
        cublasLtMatmulHeuristicResult_t chk{};
        if (cublasLtMatmulAlgoCheck(
                handle_, plan.op_desc,
                plan.descA, plan.descB, plan.descD, plan.descD,
                &it16->second.algo, &chk) == CUBLAS_STATUS_SUCCESS &&
            chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= workspace_bytes_) {
          plan.algo = it16->second.algo;
          pinned_ok = true;
        }
      }
    }

    if (!pinned_ok) {
      cublasLtMatmulHeuristicResult_t heur{};
      int returned_results = 0;
      st = cublasLtMatmulAlgoGetHeuristic(
          handle_, plan.op_desc,
          plan.descA, plan.descB, plan.descD, plan.descD,
          pref_, 1, &heur, &returned_results);
      if (st != CUBLAS_STATUS_SUCCESS || returned_results <= 0 ||
          heur.state != CUBLAS_STATUS_SUCCESS || heur.workspaceSize > workspace_bytes_) {
        plan.destroy();
        return (st != CUBLAS_STATUS_SUCCESS) ? st : CUBLAS_STATUS_NOT_SUPPORTED;
      }
      plan.algo = heur.algo;
    }

    plan.valid = true;
    if (it != plans_.end()) {
      it->second.destroy();
    }
    plans_[key] = plan;
    return CUBLAS_STATUS_SUCCESS;
  }

  void repin_small_m_from_m16_locked(int32_t N, int32_t K) {
    const int32_t small_ms[] = {32, 48, 64};
    for (uint8_t da = 0u; da <= 1u; ++da) {
      const PlanKey k16{N, K, 16, da};
      auto it16 = plans_.find(k16);
      if (it16 == plans_.end() || !it16->second.valid) continue;
      for (int32_t m : small_ms) {
        const PlanKey km{N, K, m, da};
        auto itm = plans_.find(km);
        if (itm == plans_.end() || !itm->second.valid) continue;
        cublasLtMatmulHeuristicResult_t chk{};
        if (cublasLtMatmulAlgoCheck(
                handle_, itm->second.op_desc,
                itm->second.descA, itm->second.descB, itm->second.descD, itm->second.descD,
                &it16->second.algo, &chk) == CUBLAS_STATUS_SUCCESS &&
            chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= workspace_bytes_) {
          itm->second.algo = it16->second.algo;
        }
      }
    }
  }

  cublasStatus_t matmul_impl(
      const CublasLtNvfp4Weight& W,
      const CublasLtNvfp4Act& X,
      __nv_bfloat16* d_Y_bf16,
      int32_t M,
      const float* alpha_ptr,
      bool device_alpha,
      cudaStream_t stream) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!initialized_) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!W.d_q || !W.d_sf_128x4 || !X.d_q || !X.d_sf_128x4 || !d_Y_bf16 || !alpha_ptr ||
        M <= 0 || W.N <= 0 || W.K <= 0 || (W.K & 15) != 0 || W.K > X.K || M > X.max_M) {
      return CUBLAS_STATUS_INVALID_VALUE;
    }

    const PlanKey key{W.N, W.K, M, device_alpha ? uint8_t(1) : uint8_t(0)};
    auto it = plans_.find(key);
    if (it == plans_.end() || !it->second.valid) {
      // Strictly forbid lazy allocation / heuristic search during CUDA Graph capture!
      cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
      if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
          cap_status != cudaStreamCaptureStatusNone) {
        return CUBLAS_STATUS_NOT_INITIALIZED;
      }
      cublasStatus_t reg_st = register_plan_locked(W.N, W.K, M, device_alpha);
      if (reg_st != CUBLAS_STATUS_SUCCESS) return reg_st;
      it = plans_.find(key);
    }

    CachedMatmulPlan& plan = it->second;
    const void* a_sf = static_cast<const void*>(W.d_sf_128x4);
    const void* b_sf = static_cast<const void*>(X.d_sf_128x4);

    // Updating scale pointers on a pre-created op_desc performs zero heap allocations
    // and embeds the pointer values synchronously into the CUDA Graph launch node.
    cublasStatus_t st = cublasLtMatmulDescSetAttribute(
        plan.op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_sf, sizeof(a_sf));
    if (st != CUBLAS_STATUS_SUCCESS) return st;
    st = cublasLtMatmulDescSetAttribute(
        plan.op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_sf, sizeof(b_sf));
    if (st != CUBLAS_STATUS_SUCCESS) return st;

    const float beta_host = 0.0f;
    const void* beta_ptr = device_alpha
        ? static_cast<const void*>(d_beta_zero_dev_)
        : static_cast<const void*>(&beta_host);

    return cublasLtMatmul(
        handle_,
        plan.op_desc,
        alpha_ptr,
        W.d_q, plan.descA,
        X.d_q, plan.descB,
        beta_ptr,
        d_Y_bf16, plan.descD,
        d_Y_bf16, plan.descD,
        &plan.algo,
        d_workspace_,
        workspace_bytes_,
        stream);
  }

  mutable std::mutex          mu_;
  cublasLtHandle_t            handle_          = nullptr;
  cublasLtMatmulPreference_t  pref_            = nullptr;
  void*                       d_workspace_     = nullptr;
  size_t                      workspace_bytes_ = 0;
  float*                      d_amax_partials_ = nullptr;
  float*                      d_alpha_dev_     = nullptr;
  float*                      d_beta_zero_dev_ = nullptr;
  bool                        initialized_     = false;
  bool                        pin_small_m_algo_= true;
  std::unordered_map<PlanKey, CachedMatmulPlan, PlanKeyHash> plans_;
};

