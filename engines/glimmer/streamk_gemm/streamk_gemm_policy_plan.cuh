// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/glimmer/strata_glimmer_streamk_gemm.cuh (inside namespace glimmer_streamk).
// =============================================================================
// [A2-1] L2 Working-Set Inversion Controller (`GlimmerL2InversionPolicy`)
// =============================================================================

enum class L2HotRegionKind : int32_t {
  ACTIVATIONS         = 0,  // Priority 0: BF16 / NVFP4 activations
  SPLITK_PARTIAL_RING = 1,  // Priority 1: FP32 Split-K partial ring (1.625-3.25 MiB)
  DF2_SNAPSHOT        = 2,  // Priority 2: Compact DFlash-2 snapshot (~2.9 MiB)
  SLOT0_NOPE_KV       = 3,  // Priority 3: Slot-0 Global NoPE KV (pinned only if budget permits)
};

struct L2HotRegion {
  void*           ptr          = nullptr;
  size_t          req_bytes    = 0;
  size_t          pinned_bytes = 0;
  L2HotRegionKind kind         = L2HotRegionKind::ACTIVATIONS;
  bool            admitted     = false;
};

// Lightweight L2 prefetch kernel for next-shard L2 carve-out during TP AllReduce wait
static __global__ __launch_bounds__(256, 2)
void k_l2_prefetch_next_shard(
    const uint8_t* __restrict__ base_ptr, size_t n_lines_256b) {
  const size_t tid    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = tid; i < n_lines_256b; i += stride) {
    ptx::prefetch_l2_normal_256b(base_ptr + (i << 8));
  }
}

struct GlimmerL2InversionPolicy {
  int32_t     device_id                     = 0;
  size_t      l2_total_bytes                = 24ULL << 20;
  size_t      persisting_hw_max_bytes       = 0;
  size_t      access_policy_max_window      = 0;
  size_t      policy_budget_bytes           = kL2PersistCapGb10Bytes;
  bool        enable_tp_next_shard_prefetch = false;  // Next-shard L2 carve-out toggle
  size_t      tp_prefetch_carveout_bytes    = 0;
  L2HotRegion regions[4]                    = {};
  // Optional contiguous hot arena spanning [ACTIVATIONS | SPLITK_PARTIAL_RING | DF2 | NOPE_KV]:
  // CUDA provides ONE hardware accessPolicyWindow per stream; laying hot buffers into one
  // contiguous arena pins ALL hot sets with a single stream attribute and zero clobbering!
  void*       arena_ptr                     = nullptr;
  size_t      arena_bytes                   = 0;
  uint64_t    policy_epoch                  = 1;
  // Cached hardware state keyed by (device_id, policy_epoch, stream, ptr, bytes, hit_ratio)
  // so hot-path GEMM dispatch NEVER re-triggers ~2.3ms L2 flush or clobbers caller windows!
  mutable std::mutex   cache_mu_{};
  mutable int32_t      cached_device_id      = -1;
  mutable uint64_t     cached_policy_epoch   = 0;
  mutable size_t       cached_hw_limit_bytes = 0;
  mutable cudaStream_t cached_stream         = nullptr;
  mutable void*        cached_win_ptr        = nullptr;
  mutable size_t       cached_win_bytes      = 0;
  mutable float        cached_hit_ratio      = -1.0f;
  mutable uint64_t     stat_set_limit_calls  = 0;
  mutable uint64_t     stat_set_attr_calls   = 0;

  GlimmerL2InversionPolicy() = default;

  inline void seed_cached_window(
      int32_t dev_id,
      uint64_t epoch,
      size_t hw_limit_bytes,
      cudaStream_t stream,
      void* win_ptr,
      size_t win_bytes,
      float hit_ratio = 1.0f) const noexcept {
    std::lock_guard<std::mutex> lk(cache_mu_);
    cached_device_id      = dev_id;
    cached_policy_epoch   = epoch;
    cached_hw_limit_bytes = hw_limit_bytes;
    cached_stream         = stream;
    cached_win_ptr        = win_ptr;
    cached_win_bytes      = win_bytes;
    cached_hit_ratio      = hit_ratio;
  }

  inline void init(int32_t dev_id = -1) noexcept {
    int32_t d = dev_id;
    if (d < 0) {
      if (cudaGetDevice(&d) != cudaSuccess) {
        (void)cudaGetLastError();
        d = 0;
      }
    }
    device_id = d;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, d) == cudaSuccess) {
      l2_total_bytes           = (prop.l2CacheSize > 0) ? static_cast<size_t>(prop.l2CacheSize) : (24ULL << 20);
      persisting_hw_max_bytes  = static_cast<size_t>(prop.persistingL2CacheMaxSize);
      access_policy_max_window = static_cast<size_t>(prop.accessPolicyMaxWindowSize);
    } else {
      (void)cudaGetLastError();
    }
    // Per-L2-tier persistence caps:
    //   - RTX 5090 (96 MiB L2):    up to 50% capped at 48 MiB
    //   - GB10 (24 MiB L2):        up to 50% capped at 12 MiB
    const size_t half_l2 = l2_total_bytes >> 1;
    if (l2_total_bytes >= (100ULL << 20)) {
      policy_budget_bytes = std::min<size_t>((l2_total_bytes * 3ULL) >> 2, kL2PersistCap5090Bytes);
    } else if (l2_total_bytes >= (64ULL << 20)) {
      policy_budget_bytes = std::min<size_t>(half_l2, kL2PersistCap5090Bytes);
    } else if (l2_total_bytes >= (40ULL << 20)) {
      policy_budget_bytes = std::min<size_t>(half_l2, kL2PersistCap5090Bytes);
    } else {
      policy_budget_bytes = std::min<size_t>(half_l2, kL2PersistCapGb10Bytes);
    }
    enable_tp_next_shard_prefetch = false;
    tp_prefetch_carveout_bytes    = 0;
    arena_ptr                     = nullptr;
    arena_bytes                   = 0;
    ++policy_epoch;
    {
      std::lock_guard<std::mutex> lk(cache_mu_);
      cached_device_id              = -1;
      cached_policy_epoch           = 0;
      cached_hw_limit_bytes         = 0;
      cached_stream                 = nullptr;
      cached_win_ptr                = nullptr;
      cached_win_bytes              = 0;
      cached_hit_ratio              = -1.0f;
      stat_set_limit_calls          = 0;
      stat_set_attr_calls           = 0;
    }
    for (int i = 0; i < 4; ++i) {
      regions[i]      = L2HotRegion{};
      regions[i].kind = static_cast<L2HotRegionKind>(i);
    }
  }

  // Register a single contiguous hot arena covering all hot working sets (1 hardware window/stream).
  inline void register_contiguous_arena(void* base_ptr, size_t total_bytes) noexcept {
    arena_ptr   = base_ptr;
    arena_bytes = (base_ptr != nullptr) ? total_bytes : 0;
    ++policy_epoch;
  }

  // Next-shard L2 carve-out toggle: reserve L2 space for prefetching next weight shard
  // during TP AllReduce wait (all other streaming weight / LM-Head loads remain L2::evict_first!)
  inline void set_tp_next_shard_prefetch(bool enable, size_t carveout_bytes = 0) noexcept {
    enable_tp_next_shard_prefetch = enable;
    if (!enable) {
      tp_prefetch_carveout_bytes = 0;
    } else {
      const size_t default_co = std::min<size_t>(policy_budget_bytes >> 2, 8ULL << 20);
      const size_t want = (carveout_bytes > 0) ? carveout_bytes : default_co;
      tp_prefetch_carveout_bytes = std::min<size_t>(want, policy_budget_bytes >> 1);
    }
    recompute_admissions();
  }

  inline size_t effective_hot_budget_bytes() const noexcept {
    if (tp_prefetch_carveout_bytes >= policy_budget_bytes) return 0;
    return policy_budget_bytes - tp_prefetch_carveout_bytes;
  }

  // All streaming weight & LM-Head TMA descriptors MUST use L2_PROMOTION_NONE
  // unless explicitly opted into the prefetched next-shard L2 carve-out!
  inline CUtensorMapL2promotion weight_tma_l2_promotion(bool is_prefetched_next_shard = false) const noexcept {
    if (enable_tp_next_shard_prefetch && is_prefetched_next_shard) {
      return CU_TENSOR_MAP_L2_PROMOTION_L2_256B;
    }
    return CU_TENSOR_MAP_L2_PROMOTION_NONE;
  }

  inline bool use_weight_l2_normal(bool is_prefetched_next_shard = false) const noexcept {
    return enable_tp_next_shard_prefetch && is_prefetched_next_shard;
  }

  // Build 2D TMA descriptor honoring L2 Working-Set Inversion (L2_PROMOTION_NONE for weights)
  inline bool make_weight_tma2d_u32_desc(
      CUtensorMap* out,
      const void* global_ptr,
      uint64_t rows,
      uint64_t row_bytes,
      uint32_t box_rows,
      uint32_t box_bytes,
      bool is_prefetched_next_shard = false) const noexcept {
    const uint64_t global_dim[2]     = {row_bytes >> 2, rows};
    const uint64_t global_strides[1] = {row_bytes};
    const uint32_t box_dim[2]        = {box_bytes >> 2, box_rows};
    const uint32_t elem_strides[2]   = {1u, 1u};
    const CUresult res = cuTensorMapEncodeTiled(
        out,
        CU_TENSOR_MAP_DATA_TYPE_UINT32,
        2,
        const_cast<void*>(global_ptr),
        global_dim,
        global_strides,
        box_dim,
        elem_strides,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_NONE,
        weight_tma_l2_promotion(is_prefetched_next_shard),
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    return (res == CUDA_SUCCESS);
  }

  inline void register_region(L2HotRegionKind kind, void* ptr, size_t bytes) noexcept {
    const int idx = static_cast<int>(kind);
    if (idx < 0 || idx >= 4) return;
    regions[idx].ptr       = ptr;
    regions[idx].req_bytes = (ptr != nullptr) ? bytes : 0;
    regions[idx].kind      = kind;
    recompute_admissions();
  }

  inline void recompute_admissions() noexcept {
    size_t remaining = effective_hot_budget_bytes();
    for (int i = 0; i < 4; ++i) {
      regions[i].pinned_bytes = 0;
      regions[i].admitted     = false;
      if (regions[i].ptr == nullptr || regions[i].req_bytes == 0 || remaining == 0) continue;
      if (i == static_cast<int>(L2HotRegionKind::SLOT0_NOPE_KV)) {
        // Slot-0 Global NoPE KV is admitted ONLY when remaining budget permits (>= 1 MiB)
        if (remaining >= (1ULL << 20)) {
          const size_t grant = std::min<size_t>(regions[i].req_bytes, remaining);
          regions[i].pinned_bytes = grant;
          regions[i].admitted     = true;
          remaining -= grant;
        }
      } else {
        size_t req_b = regions[i].req_bytes;
        if (i == static_cast<int>(L2HotRegionKind::SPLITK_PARTIAL_RING) &&
            l2_total_bytes <= (32ULL << 20)) {
          // On <= 32 MiB L2 (e.g. GB10 24 MiB L2), never carve 12 MiB (50% of L2)
          // for the unused M<=64 partial ring; cap at actual M=1 active ring (<= 512 KiB).
          req_b = std::min<size_t>(req_b, kL2SmallL2SplitKPinCapBytes);
        }
        const size_t grant = std::min<size_t>(req_b, remaining);
        regions[i].pinned_bytes = grant;
        regions[i].admitted     = (grant > 0);
        remaining -= grant;
      }
    }
    // Invalidate cached window metadata whenever budget/admissions change
    ++policy_epoch;
  }

  inline size_t total_admitted_bytes() const noexcept {
    size_t sum = 0;
    for (int i = 0; i < 4; ++i) sum += regions[i].pinned_bytes;
    return sum;
  }

  inline bool has_active_window_on_stream(cudaStream_t stream) const noexcept {
    int32_t cur_dev = device_id;
    if (cudaGetDevice(&cur_dev) != cudaSuccess) {
      (void)cudaGetLastError();
      cur_dev = device_id;
    }
    std::lock_guard<std::mutex> lk(cache_mu_);
    return (cached_device_id == cur_dev &&
            cached_policy_epoch == policy_epoch &&
            cached_stream == stream &&
            cached_win_ptr != nullptr &&
            cached_win_bytes > 0);
  }

  // Explicit cudaStreamAttrValue accessPolicyWindow helper.
  // - Right-sizes cudaLimitPersistingL2CacheSize strictly to the active window
  //   `win_bytes = min(num_bytes, effective_hot_budget_bytes(), hw_max, max_win)`
  //   (NEVER over-reserves full 12/48 MiB L2 for a small 1-3 MiB window!).
  // - Keys cache on active (device_id, policy_epoch, stream, base_ptr, win_bytes, hit_ratio)
  //   so hot-path GEMM dispatch NEVER re-triggers ~2.3ms L2 flush or stale multi-GPU state!
  inline size_t apply_window(
      cudaStream_t stream, void* base_ptr, size_t num_bytes, float hit_ratio = 1.0f) const noexcept {
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    const cudaError_t cap_q = cudaStreamIsCapturing(stream, &cs);
    if (cap_q != cudaSuccess) {
      (void)cudaGetLastError();
      return 0;
    }
    if (cs != cudaStreamCaptureStatusNone) return 0;

    if (base_ptr == nullptr || num_bytes == 0) return 0;
    const size_t budget = effective_hot_budget_bytes();
    if (budget == 0 || persisting_hw_max_bytes == 0) return 0;

    int32_t cur_dev = device_id;
    if (cudaGetDevice(&cur_dev) != cudaSuccess) {
      (void)cudaGetLastError();
      cur_dev = device_id;
    }

    const size_t max_persist = std::min<size_t>(budget, persisting_hw_max_bytes);
    const size_t max_win     = (access_policy_max_window > 0) ? access_policy_max_window : max_persist;
    const size_t win_bytes   = std::min<size_t>({num_bytes, max_persist, max_win});
    if (win_bytes == 0) return 0;
    const float hr = std::max<float>(0.0f, std::min<float>(hit_ratio, 1.0f));
    const size_t set_limit_bytes = win_bytes;

    std::lock_guard<std::mutex> lk(cache_mu_);
    if (cached_device_id != cur_dev || cached_hw_limit_bytes != set_limit_bytes) {
      if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, set_limit_bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
      }
      cached_device_id      = cur_dev;
      cached_hw_limit_bytes = set_limit_bytes;
      ++stat_set_limit_calls;
      // Device changed or limit changed -> ensure stream attribute is refreshed below
      cached_win_ptr        = nullptr;
      cached_win_bytes      = 0;
    }

    if (cached_device_id == cur_dev &&
        cached_policy_epoch == policy_epoch &&
        cached_stream == stream &&
        cached_win_ptr == base_ptr &&
        cached_win_bytes == win_bytes &&
        cached_hit_ratio == hr) {
      return win_bytes;
    }

    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr  = base_ptr;
    attr.accessPolicyWindow.num_bytes = win_bytes;
    attr.accessPolicyWindow.hitRatio  = hr;
    attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;
    if (cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr) != cudaSuccess) {
      (void)cudaGetLastError();
      return 0;
    }
    cached_device_id    = cur_dev;
    cached_policy_epoch = policy_epoch;
    cached_stream       = stream;
    cached_win_ptr      = base_ptr;
    cached_win_bytes    = win_bytes;
    cached_hit_ratio    = hr;
    ++stat_set_attr_calls;
    return win_bytes;
  }

  inline size_t apply_arena(cudaStream_t stream, float hit_ratio = 1.0f) const noexcept {
    if (arena_ptr == nullptr || arena_bytes == 0) return 0;
    return apply_window(stream, arena_ptr, arena_bytes, hit_ratio);
  }

  inline size_t apply_region(cudaStream_t stream, L2HotRegionKind kind, float hit_ratio = 1.0f) const noexcept {
    const int idx = static_cast<int>(kind);
    if (idx < 0 || idx >= 4) return 0;
    if (!regions[idx].admitted || regions[idx].pinned_bytes == 0) return 0;
    return apply_window(stream, regions[idx].ptr, regions[idx].pinned_bytes, hit_ratio);
  }

  // Non-clobbering hot-path GEMM helper:
  //   - If a contiguous arena is registered, pins the arena once (never evicts other hot regions).
  //   - If the caller ALREADY pinned an active window on `stream` (e.g. ACTIVATIONS / DF2 / arena),
  //     preserves that window intact instead of clobbering it!
  //   - Otherwise pins the Split-K partial ring ONCE using a fixed shape-invariant window size
  //     (registered SPLITK_PARTIAL_RING size if matching `partials_ptr`, else `ring_cap_bytes`),
  //     so `cudaStreamSetAttribute` & `cudaDeviceSetLimit` hit the cache across ALL GEMM shapes!
  inline size_t ensure_hot_window_for_gemm(
      cudaStream_t stream, void* partials_ptr, size_t ring_cap_bytes) const noexcept {
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    const cudaError_t cap_q = cudaStreamIsCapturing(stream, &cs);
    if (cap_q != cudaSuccess) {
      (void)cudaGetLastError();
      return 0;
    }
    if (cs != cudaStreamCaptureStatusNone) return 0;

    {
      int32_t cur_dev = device_id;
      if (cudaGetDevice(&cur_dev) != cudaSuccess) {
        (void)cudaGetLastError();
        cur_dev = device_id;
      }
      std::lock_guard<std::mutex> lk(cache_mu_);
      if (cached_device_id == cur_dev &&
          cached_policy_epoch == policy_epoch &&
          cached_stream == stream &&
          cached_win_ptr != nullptr &&
          cached_win_bytes > 0) {
        return cached_win_bytes;
      }
    }
    if (arena_ptr != nullptr && arena_bytes > 0) {
      return apply_arena(stream, 1.0f);
    }
    const size_t small_l2_cap = (l2_total_bytes <= (32ULL << 20))
                                    ? kL2SmallL2SplitKPinCapBytes
                                    : ring_cap_bytes;
    const auto& ring = regions[static_cast<int>(L2HotRegionKind::SPLITK_PARTIAL_RING)];
    if (ring.admitted && ring.ptr == partials_ptr && ring.pinned_bytes > 0) {
      const size_t safe_b = std::min<size_t>({ring.pinned_bytes, ring_cap_bytes, small_l2_cap});
      return apply_window(stream, partials_ptr, safe_b, 1.0f);
    }
    if (partials_ptr == nullptr || ring_cap_bytes == 0) return 0;
    return apply_window(stream, partials_ptr, std::min<size_t>(ring_cap_bytes, small_l2_cap), 1.0f);
  }

  inline void reset_window(cudaStream_t stream) const noexcept {
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    const cudaError_t cap_q = cudaStreamIsCapturing(stream, &cs);
    if (cap_q != cudaSuccess) {
      (void)cudaGetLastError();
      return;
    }
    if (cs != cudaStreamCaptureStatusNone) return;

    std::lock_guard<std::mutex> lk(cache_mu_);
    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.num_bytes = 0;
    (void)cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
    (void)cudaCtxResetPersistingL2Cache();
    (void)cudaGetLastError();
    cached_device_id      = -1;
    cached_policy_epoch   = 0;
    cached_hw_limit_bytes = 0;
    cached_stream         = nullptr;
    cached_win_ptr        = nullptr;
    cached_win_bytes      = 0;
    cached_hit_ratio      = -1.0f;
  }

  // Next-shard L2 prefetch helper: issue non-evict-first L2 prefetch of next weight shard
  // while waiting on TP AllReduce (strictly no-op when toggle is disabled!)
  inline size_t prefetch_next_shard_during_allreduce(
      const glimmer_tc::Nvfp4Matrix& W_next, cudaStream_t stream) const noexcept {
    if (!enable_tp_next_shard_prefetch || tp_prefetch_carveout_bytes == 0 || W_next.q_tiles == nullptr) {
      return 0;
    }
    const size_t bytes = std::min<size_t>(W_next.q_bytes(), tp_prefetch_carveout_bytes);
    const size_t n_lines = bytes >> 8;
    if (n_lines == 0) return 0;
    const int32_t ctas = std::min<int32_t>(
        glimmer_hw::glimmer_device_profile(device_id).effective_sms(),
        static_cast<int32_t>((n_lines + 255) >> 8));
    if (ctas > 0) {
      k_l2_prefetch_next_shard<<<dim3(ctas), dim3(256), 0, stream>>>(W_next.q_tiles, n_lines);
    }
    return n_lines << 8;
  }
};

// =============================================================================
// [A1-3] Canonical BK=128 Balanced Pairwise Split-K Plan & Partial Ring
// =============================================================================

struct SplitKPlan {
  int32_t n_k128          = 0;  // K / 128
  int32_t num_groups      = 1;  // G (canonical split-K groups)
  int32_t num_quadrants   = 1;  // Q (TP=4 quadrant scale boundary: 4 for TP=1, 2 for TP=2, 1 for TP=4)
  bool    is_row_parallel = false;

  // Closed-form (0-array, 0-spill) k128 interval [k_beg, k_end) for group g in [0, num_groups)
  __host__ __device__ __forceinline__ void group_k128_range(
      int32_t g, int32_t& k_beg, int32_t& k_end) const {
    if (num_groups <= 1) {
      k_beg = 0;
      k_end = n_k128;
      return;
    }
    if (num_quadrants > 1 && (n_k128 % num_quadrants) == 0 && (num_groups % num_quadrants) == 0) {
      const int32_t g_per_q = num_groups / num_quadrants;
      const int32_t k_per_q = n_k128 / num_quadrants;
      const int32_t q       = g / g_per_q;
      const int32_t lg      = g - q * g_per_q;
      const int32_t base    = k_per_q / g_per_q;
      const int32_t extra   = k_per_q - base * g_per_q;
      k_beg = q * k_per_q + lg * base + (lg < extra ? lg : extra);
      k_end = k_beg + base + (lg < extra ? 1 : 0);
      return;
    }
    const int32_t base  = n_k128 / num_groups;
    const int32_t extra = n_k128 - base * num_groups;
    k_beg = g * base + (g < extra ? g : extra);
    k_end = k_beg + base + (g < extra ? 1 : 0);
  }

  inline size_t partial_floats_needed(int32_t M, int32_t N) const noexcept {
    const int32_t n_row_tiles = (N + 15) >> 4;
    const int32_t n_n_tiles   = (n_row_tiles + 3) >> 2;
    return static_cast<size_t>(M) * static_cast<size_t>(n_n_tiles) *
           static_cast<size_t>(num_groups) * static_cast<size_t>(kStreamKBN);
  }

  inline size_t partial_bytes_needed(int32_t M, int32_t N) const noexcept {
    return partial_floats_needed(M, N) * sizeof(float);
  }

  inline int32_t total_work_tiles(int32_t N) const noexcept {
    const int32_t n_row_tiles = (N + 15) >> 4;
    const int32_t n_n_tiles   = (n_row_tiles + 3) >> 2;
    return n_n_tiles * num_groups;
  }

  inline double projected_sm_occupancy_pct(int32_t N, int32_t sm_count) const noexcept {
    if (sm_count <= 0) return 0.0;
    const int32_t w = total_work_tiles(N);
    const int32_t active = std::min<int32_t>(w, sm_count);
    return (100.0 * static_cast<double>(active)) / static_cast<double>(sm_count);
  }

  inline bool is_supported_reduction() const noexcept {
    if (num_groups <= 0 || num_quadrants <= 0) return false;
    return (num_groups == 12 && num_quadrants == 4) ||
           (num_groups ==  6 && num_quadrants == 2) ||
           (num_groups ==  3 && num_quadrants == 1) ||
           (num_groups ==  8 && num_quadrants == 4) ||
           (num_groups ==  8 && num_quadrants == 2) ||
           (num_groups ==  8 && num_quadrants == 1) ||
           (num_groups ==  4 && num_quadrants == 4) ||
           (num_groups ==  4 && num_quadrants == 2) ||
           (num_groups ==  4 && num_quadrants == 1) ||
           (num_groups ==  2 && num_quadrants == 2) ||
           (num_groups ==  2 && num_quadrants == 1) ||
           (num_groups ==  1 && num_quadrants == 1);
  }

  // Canonical cross-silicon & cross-TP Split-K factory (ONE fixed (G, Q) per projection!):
  //   - Down (K_global=19968):    12x1664 (TP=1, Q=4) / 6x1664 (TP=2, Q=2) / 3x1664=4992 (TP=4, Q=1)
  //       NOTE (0-ULP Contract): Down TP=2/4 bitwise parity requires a shared global `x_s2[m]`
  //       across TP ranks prior to per-rank activation quantization (matching TP=1 global scale_2).
  //   - O    (K_global= 4096):     8x512  (TP=1, Q=4) / 4x512  (TP=2, Q=2) / 2x512 =1024 (TP=4, Q=1)
  //   - QKVGate (K=6656, N<=8704): FIXED canonical (G=8, Q=4) [7,6,7,6,7,6,7,6]*128!
  //       (Never switches between G=8 and G=4, eliminating 8-vs-4 rounding divergence!)
  //   - GateUp/LM-Head (K=6656, N>8704): FIXED canonical (G=4, Q=1) 4x1664.
  static inline SplitKPlan canonical_for_shape(
      int32_t N, int32_t K, int32_t tp_size = 1, bool row_parallel = false,
      int32_t /*deprecated_qkv_groups*/ = 8) noexcept {
    SplitKPlan p{};
    p.n_k128          = (K + 127) >> 7;
    p.is_row_parallel = row_parallel;

    // 1. Down Projection (K_global = 19,968 = 156 * 128 = 12 * 1664)
    if (row_parallel && ((tp_size == 1 && K == 19968) ||
                         (tp_size == 2 && K == 9984) ||
                         (tp_size == 4 && K == 4992))) {
      p.num_groups    = 12 / tp_size;  // 12, 6, 3
      p.num_quadrants = 4 / tp_size;   // 4, 2, 1
      return p;
    }
    if (!row_parallel && K == 19968) {
      p.num_groups    = 12;
      p.num_quadrants = 4;
      p.is_row_parallel = true;
      return p;
    }
    // Catch TP=2/4 Down shards accidentally passed with row_parallel=false (avoids silent G=2 fallback!)
    if (!row_parallel && (K == 9984 || K == 4992) && (tp_size > 1 || N == GLIMMER_HIDDEN_SIZE)) {
      std::fprintf(stderr,
                   "[glimmer_streamk] WARNING: Down TP shard K=%d passed with row_parallel=false; "
                   "enforcing canonical row-parallel tree for 0-ULP parity!\n",
                   K);
      p.num_groups      = (K == 9984) ? 6 : 3;
      p.num_quadrants   = (K == 9984) ? 2 : 1;
      p.is_row_parallel = true;
      return p;
    }

    // 2. O Projection (K_global = 4,096 = 32 * 128 = 8 * 512)
    if (row_parallel && ((tp_size == 1 && K == 4096) ||
                         (tp_size == 2 && K == 2048) ||
                         (tp_size == 4 && K == 1024))) {
      p.num_groups    = 8 / tp_size;   // 8, 4, 2
      p.num_quadrants = 4 / tp_size;   // 4, 2, 1
      return p;
    }
    if (!row_parallel && K == 4096) {
      p.num_groups    = 8;
      p.num_quadrants = 4;
      p.is_row_parallel = true;
      return p;
    }
    // Catch TP=2/4 O shards accidentally passed with row_parallel=false
    if (!row_parallel && (K == 2048 || K == 1024) && (tp_size > 1 || N == GLIMMER_HIDDEN_SIZE)) {
      std::fprintf(stderr,
                   "[glimmer_streamk] WARNING: O TP shard K=%d passed with row_parallel=false; "
                   "enforcing canonical row-parallel tree for 0-ULP parity!\n",
                   K);
      p.num_groups      = (K == 2048) ? 4 : 2;
      p.num_quadrants   = (K == 2048) ? 2 : 1;
      p.is_row_parallel = true;
      return p;
    }

    // 3. Column-Parallel Projections with K = 6,656 = 52 * 128 = 4 * 1664
    //    ONE canonical (G, Q) per projection class (eliminates 8-vs-4 0-ULP divergence):
    //      - QKVGate (N <= 8704): ALWAYS (G=8, Q=4) [7,6]*4 -> 100% 170-SM even at TP=4!
    //      - GateUp / LM-Head (N > 8704): ALWAYS (G=4, Q=1) 4x1664
    if (K == 6656) {
      if (N <= 8704) {
        p.num_groups    = 8;
        p.num_quadrants = 4;
      } else {
        p.num_groups    = 4;
        p.num_quadrants = 1;
      }
      return p;
    }

    // 4. Generic fallback (multiple of BK=128)
    if (p.n_k128 >= 12 && (p.n_k128 % 12) == 0) {
      p.num_groups = 12; p.num_quadrants = 4;
    } else if (p.n_k128 >= 8 && (p.n_k128 % 8) == 0) {
      p.num_groups = 8; p.num_quadrants = 4;
    } else if (p.n_k128 >= 4 && (p.n_k128 % 4) == 0) {
      p.num_groups = 4; p.num_quadrants = 1;
    } else if (p.n_k128 >= 2 && (p.n_k128 % 2) == 0) {
      p.num_groups = 2; p.num_quadrants = 1;
    } else {
      p.num_groups = 1; p.num_quadrants = 1;
    }
    return p;
  }
};

struct StreamKWorkspace {
  float* d_partials = nullptr;  // Contiguous FP32 partial ring: [M, n_n_tiles, G, 64]
  size_t cap_floats = 0;

  inline size_t bytes() const noexcept { return cap_floats * sizeof(float); }
};

inline cudaError_t alloc_streamk_workspace(size_t max_floats, StreamKWorkspace* ws) {
  if (!ws || max_floats == 0) return cudaErrorInvalidValue;
  *ws = StreamKWorkspace{};
  cudaError_t err = cudaMalloc(&ws->d_partials, max_floats * sizeof(float));
  if (err != cudaSuccess) return err;
  ws->cap_floats = max_floats;
  return cudaSuccess;
}

inline void free_streamk_workspace(StreamKWorkspace* ws) {
  if (!ws) return;
  if (ws->d_partials) {
    cudaFree(ws->d_partials);
    ws->d_partials = nullptr;
  }
  ws->cap_floats = 0;
}

