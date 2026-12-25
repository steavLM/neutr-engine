// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/glimmer/strata_glimmer_okc_spec.cuh (inside namespace glimmer_okc).
static constexpr int32_t kMaxDraftK     = 15;
static constexpr int32_t kTreeNodes     = 16;
static constexpr int32_t kMaxCands      = 16;
static constexpr float   kDefaultTauMin = 0.55f;
static constexpr float   kDefaultTauMax = 1.65f;
static constexpr float   kDefaultTreeBranchThresh = 0.80f;  // Wave 4 greedy confidence threshold
static constexpr float   kDefaultTreeDepthDecay   = 0.96f;  // Wave 4 greedy depth decay
static constexpr float   kDefaultZeBeta           = 0.25f;  // arXiv:2612.25280 optimal beta on Muse Glimmer 30B
static constexpr int32_t kVerifySplitMax       = 16; // max CTAs per tree node / row (supports 170-SM RTX 5090: 16*11=176 CTAs!)
static constexpr int32_t kVerifyDefaultSplits  = 3;  // GB10 fallback (live code queries glimmer_device_profile())

struct alignas(16) OkcNodePartial {
  double  best_g;    // max (lv * inv_t + gumbel_noise_f64)
  int32_t best_tok;  // lowest-id tie-broken argmax token id
  float   best_lv;   // raw logit of best_tok
};
static_assert(sizeof(OkcNodePartial) == 16, "OkcNodePartial must be 16 bytes");

struct alignas(16) OkcRowLsePartial {
  double  row_max;   // max raw logit in slice
  double  Z;         // sum exp((lv - row_max) * inv_t) in slice
  int32_t argmax_v;  // lowest-id argmax token in slice
  int32_t pad;
};
static_assert(sizeof(OkcRowLsePartial) == 24 || sizeof(OkcRowLsePartial) == 32, "OkcRowLsePartial alignment");

struct GlimmerFastVerifyScratch {
  OkcNodePartial*   d_node_partials = nullptr;  // [max_batch, 16, kVerifySplitMax]
  uint32_t*         d_tau_keys      = nullptr;  // [max_batch, 16]
  OkcRowLsePartial* d_lse_partials  = nullptr;  // [max_batch, 16, kVerifySplitMax]
  int32_t           max_batch       = 0;

  cudaError_t allocate(int32_t batch_cap = 1) {
    free_buffers();
    max_batch = (batch_cap > 0) ? batch_cap : 1;
    const size_t n_part = static_cast<size_t>(max_batch) * kTreeNodes * kVerifySplitMax;
    const size_t n_node = static_cast<size_t>(max_batch) * kTreeNodes;
    cudaError_t ce;
    if ((ce = cudaMalloc(&d_node_partials, n_part * sizeof(OkcNodePartial)))   != cudaSuccess) { free_buffers(); return ce; }
    if ((ce = cudaMalloc(&d_tau_keys,      n_node * sizeof(uint32_t)))         != cudaSuccess) { free_buffers(); return ce; }
    if ((ce = cudaMalloc(&d_lse_partials,  n_part * sizeof(OkcRowLsePartial))) != cudaSuccess) { free_buffers(); return ce; }
    return cudaSuccess;
  }

  void free_buffers() noexcept {
    if (d_node_partials) { cudaFree(d_node_partials); d_node_partials = nullptr; }
    if (d_tau_keys)      { cudaFree(d_tau_keys);      d_tau_keys      = nullptr; }
    if (d_lse_partials)  { cudaFree(d_lse_partials);  d_lse_partials  = nullptr; }
    max_batch = 0;
  }
};

// =============================================================================
// 0. Stateless Fixed-Randomness PRNG & Device Primitives
// =============================================================================

__host__ __device__ __forceinline__ uint64_t splitmix64(uint64_t x) noexcept {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

__host__ __device__ __forceinline__ uint64_t stateless_hash64(
    uint64_t req_seed, int32_t abs_pos, int32_t tok_id) noexcept {
  uint64_t h = splitmix64(
      req_seed ^ (static_cast<uint64_t>(static_cast<uint32_t>(abs_pos)) * 0x9e3779b97f4a7c15ULL));
  return splitmix64(h ^ (static_cast<uint64_t>(static_cast<uint32_t>(tok_id)) * 0xbf58476d1ce4e5b9ULL));
}

// Exact 52-bit uniform strictly in [2^-53, 1 - 2^-53] -- exact in FP64, NEVER 1.0 (+inf)!
__host__ __device__ __forceinline__ double stateless_u01_f64(
    uint64_t req_seed, int32_t abs_pos, int32_t tok_id) noexcept {
  const uint64_t m = stateless_hash64(req_seed, abs_pos, tok_id) >> 11;
  return (static_cast<double>(m >> 1) + 0.5) * 0x1.0p-52;
}

// FP32 uniform strictly in (0, 1) derived from the exact same hash stream.
__host__ __device__ __forceinline__ float stateless_u01(
    uint64_t req_seed, int32_t abs_pos, int32_t tok_id) noexcept {
  const float u = static_cast<float>(stateless_u01_f64(req_seed, abs_pos, tok_id));
  return (u < 1.0e-7f) ? 1.0e-7f : ((u > 0.99999994f) ? 0.99999994f : u);
}

// Gumbel(0, 1) noise: -log(-log(u)) in FP64.
__host__ __device__ __forceinline__ double gumbel_noise_f64(
    uint64_t req_seed, int32_t abs_pos, int32_t tok_id) noexcept {
  const double u = stateless_u01_f64(req_seed, abs_pos, tok_id);
  return -log(-log(u));
}

namespace okc_detail {

__device__ __forceinline__ uint32_t float_to_ord_u32(float x) noexcept {
  // Fold -0.0f to +0.0f and map IEEE-754 floats monotonically to uint32_t.
  const uint32_t b = __float_as_uint(x + 0.0f);
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__device__ __forceinline__ float ord_u32_to_float(uint32_t k) noexcept {
  const uint32_t b = (k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k;
  return __uint_as_float(b);
}

__device__ __forceinline__ float warp_max_f32(float v) noexcept {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, o));
  }
  return v;
}

__device__ __forceinline__ uint32_t warp_max_u32(uint32_t v) noexcept {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const uint32_t other = __shfl_down_sync(0xFFFFFFFFu, v, o);
    if (other > v) v = other;
  }
  return v;
}

__device__ __forceinline__ uint32_t warp_min_u32(uint32_t v) noexcept {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const uint32_t other = __shfl_down_sync(0xFFFFFFFFu, v, o);
    if (other < v) v = other;
  }
  return v;
}

__device__ __forceinline__ uint32_t warp_sum_u32(uint32_t v) noexcept {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    v += __shfl_down_sync(0xFFFFFFFFu, v, o);
  }
  return v;
}

__device__ __forceinline__ double warp_max_f64(double v) noexcept {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const double other = __shfl_down_sync(0xFFFFFFFFu, v, o);
    if (other > v) v = other;
  }
  return v;
}

// 100% bit-exact Gumbel-Max candidate evaluator with provable upper-bound pruning.
// Guarantees identical (best_g, best_v, best_lv) to unpruned FP64 gumbel_noise_f64
// across all 52-bit u = (m + 0.5)*2^-52 (matching strata_glimmer_cascade_df2.cuh!).
__device__ __forceinline__ void eval_gumbel_pruned(
    float    lv,
    int32_t  v,
    double   inv_t,
    uint64_t req_seed,
    int32_t  abs_pos,
    double   prune_g,
    double&  best_g,
    int32_t& best_v,
    float&   best_lv) noexcept {
  const double base   = static_cast<double>(lv) * inv_t;
  const double thresh = (best_g > prune_g) ? best_g : prune_g;
  const double need_g = thresh - base;
  // Exact max of 52-bit gumbel_noise_f64 is -log(-log(1 - 2^-53)) = 36.73680057 < 38.0
  if (need_g > 38.0) return;
  const uint64_t m = stateless_hash64(req_seed, abs_pos, v) >> 12;
  if (need_g > 0.5) {
    // Exact 1.0 - u without catastrophic cancellation
    const double one_minus_u =
        (static_cast<double>(0x000FFFFFFFFFFFFFULL - m) + 0.5) * 0x1.0p-52;
    // Conservative upper bound y_hi > exp(-need_g) -> 1 - y_hi < exp(-exp(-need_g))
    const float  ng_lo = static_cast<float>(need_g) - 1.0e-3f;
    const double y_hi  = static_cast<double>(__expf(-ng_lo)) * 1.01;
    if (one_minus_u > y_hi) return;
  }
  const double u = (static_cast<double>(m) + 0.5) * 0x1.0p-52;
  const double g = base + (-log(-log(u)));
  if (g > best_g || (g == best_g && v < best_v)) {
    best_g  = g;
    best_v  = v;
    best_lv = lv;
  }
}

__device__ __forceinline__ double warp_sum_f64(double v) noexcept {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    v += __shfl_down_sync(0xFFFFFFFFu, v, o);
  }
  return v;
}

__device__ __forceinline__ double warp_incl_scan_f64(double v, int lane) noexcept {
  #pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const double up = __shfl_up_sync(0xFFFFFFFFu, v, o);
    if (lane >= o) v += up;
  }
  return v;
}

__device__ __forceinline__ uint32_t cta_reduce_max_u32(uint32_t v, uint32_t* s_u32) noexcept {
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  v = warp_max_u32(v);
  if (lane == 0) s_u32[wid] = v;
  __syncthreads();
  if (wid == 0) {
    uint32_t x = (lane < (blockDim.x >> 5)) ? s_u32[lane] : 0u;
    x = warp_max_u32(x);
    if (lane == 0) s_u32[0] = x;
  }
  __syncthreads();
  const uint32_t res = s_u32[0];
  __syncthreads();
  return res;
}

__device__ __forceinline__ uint32_t cta_reduce_min_u32(uint32_t v, uint32_t* s_u32) noexcept {
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  v = warp_min_u32(v);
  if (lane == 0) s_u32[wid] = v;
  __syncthreads();
  if (wid == 0) {
    uint32_t x = (lane < (blockDim.x >> 5)) ? s_u32[lane] : 0xFFFFFFFFu;
    x = warp_min_u32(x);
    if (lane == 0) s_u32[0] = x;
  }
  __syncthreads();
  const uint32_t res = s_u32[0];
  __syncthreads();
  return res;
}

__device__ __forceinline__ uint32_t cta_reduce_sum_u32(uint32_t v, uint32_t* s_u32) noexcept {
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  v = warp_sum_u32(v);
  if (lane == 0) s_u32[wid] = v;
  __syncthreads();
  if (wid == 0) {
    uint32_t x = (lane < (blockDim.x >> 5)) ? s_u32[lane] : 0u;
    x = warp_sum_u32(x);
    if (lane == 0) s_u32[0] = x;
  }
  __syncthreads();
  const uint32_t res = s_u32[0];
  __syncthreads();
  return res;
}

__device__ __forceinline__ double cta_reduce_sum_f64(double v, double* s_f64) noexcept {
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  v = warp_sum_f64(v);
  if (lane == 0) s_f64[wid] = v;
  __syncthreads();
  if (wid == 0) {
    double x = (lane < (blockDim.x >> 5)) ? s_f64[lane] : 0.0;
    x = warp_sum_f64(x);
    if (lane == 0) s_f64[0] = x;
  }
  __syncthreads();
  const double res = s_f64[0];
  __syncthreads();
  return res;
}

struct RowSoftmaxInfo {
  double   row_max;  // max(logit) in FP64 (unscaled)
  double   Z;        // sum_{v in S} exp((logit[v] - row_max) * inv_t)
  uint32_t tau_key;  // ordered uint32 threshold: token v is in support S iff float_to_ord_u32(logit[v]) >= tau_key
  int32_t  argmax_v; // argmax token id (fallback if residual is degenerate)
};

// Order-preserving uint32 threshold for min_p: token v is in support iff
// exp((logit[v] - row_max) * inv_t) >= min_p  <=>  logit[v] >= row_max + log(min_p) / inv_t.
// Clamped <= max_k so argmax is always guaranteed to remain in support.
__device__ __forceinline__ uint32_t min_p_threshold_key(
    uint32_t max_k, double row_max, double inv_t, float min_p) noexcept {
  if (!(min_p > 0.0f)) return 0u;
  if (min_p >= 1.0f) return max_k;
  const float min_p_logit = static_cast<float>(row_max + log(static_cast<double>(min_p)) / inv_t);
  const uint32_t mp_key = float_to_ord_u32(min_p_logit);
  return (mp_key > max_k) ? max_k : mp_key;
}

// Exact CTA-wide softmax + optional top_k / min_p / top_p support computation (0B spills!).
// Order matches target sampler: top_k -> min_p -> top_p.
__device__ __forceinline__ RowSoftmaxInfo cta_compute_row_softmax(
    const float* __restrict__ logits,
    int32_t  V,
    double   inv_t,
    int32_t  top_k,
    float    top_p,
    double*  s_f64,    // [8]
    uint32_t* s_u32,   // [8]
    float    min_p  = 0.0f,
    bool     need_z = true
) noexcept {
  const int tid = threadIdx.x;
  const int bdim = blockDim.x;

  uint32_t local_max_k = 0u;
  uint32_t local_min_k = 0xFFFFFFFFu;
  int32_t  local_arg   = 0;
  for (int32_t v = tid; v < V; v += bdim) {
    const float lv = __ldg(logits + v);
    const uint32_t k = float_to_ord_u32(lv);
    if (k > local_max_k || (k == local_max_k && v < local_arg)) {
      local_max_k = k;
      local_arg   = v;
    }
    if (k < local_min_k) local_min_k = k;
  }
  const uint32_t max_k = cta_reduce_max_u32(local_max_k, s_u32);
  const uint32_t min_k = cta_reduce_min_u32(local_min_k, s_u32);

  // Deterministic lowest-index argmax
  uint32_t arg_cand = (local_max_k == max_k) ? static_cast<uint32_t>(local_arg) : 0xFFFFFFFFu;
  const int32_t argmax_v = static_cast<int32_t>(cta_reduce_min_u32(arg_cand, s_u32));

  const double row_max = static_cast<double>(ord_u32_to_float(max_k));
  uint32_t tau_key = min_k;

  // Optional exact top_k threshold via order-preserving uint32 binary search
  if (top_k > 0 && top_k < V) {
    uint32_t lo = min_k, hi = max_k;
    while (lo < hi) {
      const uint32_t mid = lo + ((hi - lo + 1u) >> 1);
      uint32_t c = 0u;
      for (int32_t v = tid; v < V; v += bdim) {
        if (float_to_ord_u32(__ldg(logits + v)) >= mid) ++c;
      }
      const uint32_t tot = cta_reduce_sum_u32(c, s_u32);
      if (tot >= static_cast<uint32_t>(top_k)) lo = mid;
      else hi = mid - 1u;
    }
    tau_key = lo;
  }

  // Optional exact min_p threshold (merged BEFORE top_p, matching target sampler!)
  if (min_p > 0.0f) {
    const uint32_t mp_key = min_p_threshold_key(max_k, row_max, inv_t, min_p);
    if (mp_key > tau_key) tau_key = mp_key;
  }

  // Compute partition function Z over [tau_key, max_k] only when needed (top_p or caller needs Z)
  double Z = 0.0;
  const bool do_top_p = (top_p > 0.0f && top_p < 1.0f);
  if (need_z || do_top_p) {
    double local_z = 0.0;
    for (int32_t v = tid; v < V; v += bdim) {
      const float lv = __ldg(logits + v);
      if (float_to_ord_u32(lv) >= tau_key) {
        local_z += exp((static_cast<double>(lv) - row_max) * inv_t);
      }
    }
    Z = cta_reduce_sum_f64(local_z, s_f64);

    // Optional exact nucleus (top_p) threshold via binary search
    if (do_top_p && Z > 0.0) {
      const double target_mass = static_cast<double>(top_p) * Z;
      uint32_t lo = tau_key, hi = max_k;
      while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo + 1u) >> 1);
        double m = 0.0;
        for (int32_t v = tid; v < V; v += bdim) {
          const float lv = __ldg(logits + v);
          if (float_to_ord_u32(lv) >= mid) {
            m += exp((static_cast<double>(lv) - row_max) * inv_t);
          }
        }
        const double tot_m = cta_reduce_sum_f64(m, s_f64);
        if (tot_m >= target_mass) lo = mid;
        else hi = mid - 1u;
      }
      tau_key = lo;
      if (need_z) {
        local_z = 0.0;
        for (int32_t v = tid; v < V; v += bdim) {
          const float lv = __ldg(logits + v);
          if (float_to_ord_u32(lv) >= tau_key) {
            local_z += exp((static_cast<double>(lv) - row_max) * inv_t);
          }
        }
        Z = cta_reduce_sum_f64(local_z, s_f64);
      }
    }
  }

  RowSoftmaxInfo info;
  info.row_max  = row_max;
  info.Z        = Z;
  info.tau_key  = tau_key;
  info.argmax_v = argmax_v;
  return info;
}

// Single-CTA exact CDF sampling from unnormalized weights w(v) =
//   if exclude_tok >= 0: (v != exclude_tok && in_support) ? exp((l_v - row_max)*inv_t) : 0
//   else:                in_support ? exp((l_v - row_max)*inv_t) : 0
// Uses CTA-level FP64 prefix sum, zero dynamic memory, zero register spills.
__device__ __forceinline__ int32_t cta_sample_softmax_exclude(
    const float* __restrict__ logits,
    int32_t  V,
    double   inv_t,
    const RowSoftmaxInfo& info,
    int32_t  exclude_tok,
    double   u01,
    double*  s_f64,   // [8]
    uint32_t* s_u32   // [8]
) noexcept {
  const int tid  = threadIdx.x;
  const int lane = tid & 31;
  const int wid  = tid >> 5;
  const int bdim = blockDim.x;
  const int nwarps = bdim >> 5;

  double total_w = info.Z;
  if (exclude_tok >= 0 && exclude_tok < V) {
    const float lx = __ldg(logits + exclude_tok);
    if (float_to_ord_u32(lx) >= info.tau_key) {
      total_w -= exp((static_cast<double>(lx) - info.row_max) * inv_t);
    }
  }
  if (!(total_w > 0.0)) return info.argmax_v;

  const double thresh = u01 * total_w;
  double running = 0.0;
  int32_t picked = -1;
  int32_t last_pos_v = info.argmax_v;

  for (int32_t base = 0; base < V; base += bdim) {
    const int32_t v = base + tid;
    double w = 0.0;
    if (v < V && v != exclude_tok) {
      const float lv = __ldg(logits + v);
      if (float_to_ord_u32(lv) >= info.tau_key) {
        w = exp((static_cast<double>(lv) - info.row_max) * inv_t);
      }
    }
    const uint32_t pos_cand = (w > 0.0) ? (static_cast<uint32_t>(v) + 1u) : 0u;
    const uint32_t chunk_last_p1 = cta_reduce_max_u32(pos_cand, s_u32);
    if (chunk_last_p1 > 0u) last_pos_v = static_cast<int32_t>(chunk_last_p1 - 1u);

    // CTA inclusive prefix sum in FP64
    double wp = warp_incl_scan_f64(w, lane);
    if (lane == 31) s_f64[wid] = wp;
    __syncthreads();
    double warp_off = 0.0;
    double chunk_sum = 0.0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (i < nwarps) {
        const double sw = s_f64[i];
        if (i < wid) warp_off += sw;
        chunk_sum += sw;
      }
    }
    const double incl = running + warp_off + wp;
    if (running + chunk_sum > thresh) {
      const uint32_t hit_cand = (w > 0.0 && incl > thresh)
          ? static_cast<uint32_t>(v) : 0xFFFFFFFFu;
      const uint32_t first_v = cta_reduce_min_u32(hit_cand, s_u32);
      if (first_v != 0xFFFFFFFFu) {
        picked = static_cast<int32_t>(first_v);
        break;
      }
    }
    running += chunk_sum;
    __syncthreads();
  }
  return (picked >= 0) ? picked : last_pos_v;
}

// Single-CTA exact CDF sampling from residual w(v) = max(scale * P(v) - q(v), 0)
// where sparse q is given in shared arrays s_qids[0..n_q-1], s_qprobs[0..n_q-1] (unique ids!).
__device__ __forceinline__ int32_t cta_sample_residual_sparse_q(
    const float* __restrict__ logits,
    int32_t        V,
    double         inv_t,
    const RowSoftmaxInfo& info,
    double         scale,
    const int32_t* s_qids,
    const double*  s_qprobs,
    int32_t        n_q,
    double         u01,
    double*        s_f64,
    uint32_t*      s_u32
) noexcept {
  const int tid    = threadIdx.x;
  const int lane   = tid & 31;
  const int wid    = tid >> 5;
  const int bdim   = blockDim.x;
  const int nwarps = bdim >> 5;

  const double inv_z = (info.Z > 0.0) ? (1.0 / info.Z) : 0.0;

  // Pass 1: exact total residual mass in FP64 (matches pass 2 weights bit-for-bit)
  double local_tot = 0.0;
  for (int32_t v = tid; v < V; v += bdim) {
    const float lv = __ldg(logits + v);
    if (float_to_ord_u32(lv) >= info.tau_key) {
      const double pv = exp((static_cast<double>(lv) - info.row_max) * inv_t) * inv_z;
      double qv = 0.0;
      for (int32_t c = 0; c < n_q; ++c) {
        if (s_qids[c] == v) { qv = s_qprobs[c]; break; }
      }
      const double r = scale * pv - qv;
      if (r > 0.0) local_tot += r;
    }
  }
  const double total_w = cta_reduce_sum_f64(local_tot, s_f64);
  if (!(total_w > 0.0)) return info.argmax_v;

  // Pass 2: exact CTA prefix sum sampling
  const double thresh = u01 * total_w;
  double running = 0.0;
  int32_t picked = -1;
  int32_t last_pos_v = info.argmax_v;

  for (int32_t base = 0; base < V; base += bdim) {
    const int32_t v = base + tid;
    double w = 0.0;
    if (v < V) {
      const float lv = __ldg(logits + v);
      if (float_to_ord_u32(lv) >= info.tau_key) {
        const double pv = exp((static_cast<double>(lv) - info.row_max) * inv_t) * inv_z;
        double qv = 0.0;
        for (int32_t c = 0; c < n_q; ++c) {
          if (s_qids[c] == v) { qv = s_qprobs[c]; break; }
        }
        const double r = scale * pv - qv;
        if (r > 0.0) w = r;
      }
    }
    const uint32_t pos_cand = (w > 0.0) ? (static_cast<uint32_t>(v) + 1u) : 0u;
    const uint32_t chunk_last_p1 = cta_reduce_max_u32(pos_cand, s_u32);
    if (chunk_last_p1 > 0u) last_pos_v = static_cast<int32_t>(chunk_last_p1 - 1u);

    double wp = warp_incl_scan_f64(w, lane);
    if (lane == 31) s_f64[wid] = wp;
    __syncthreads();
    double warp_off = 0.0;
    double chunk_sum = 0.0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (i < nwarps) {
        const double sw = s_f64[i];
        if (i < wid) warp_off += sw;
        chunk_sum += sw;
      }
    }
    const double incl = running + warp_off + wp;
    if (running + chunk_sum > thresh) {
      const uint32_t hit_cand = (w > 0.0 && incl > thresh)
          ? static_cast<uint32_t>(v) : 0xFFFFFFFFu;
      const uint32_t first_v = cta_reduce_min_u32(hit_cand, s_u32);
      if (first_v != 0xFFFFFFFFu) {
        picked = static_cast<int32_t>(first_v);
        break;
      }
    }
    running += chunk_sum;
    __syncthreads();
  }
  return (picked >= 0) ? picked : last_pos_v;
}

// Warp-level exact softmax threshold + Gumbel-Max draw for 1 tree node (1 warp = 32 lanes).
// Supports exact top_k -> min_p -> top_p filtering (0 mismatches vs CTA stage1).
__device__ __forceinline__ void warp_fixed_randomness_gumbel_draw(
    const float* __restrict__ logits,
    int32_t  V,
    double   inv_t,
    int32_t  top_k,
    float    top_p,
    uint64_t req_seed,
    int32_t  abs_pos,
    int32_t& out_tok,
    float&   out_tok_logit,
    uint32_t& out_tau_key,
    float    min_p = 0.0f
) noexcept {
  const int lane = threadIdx.x & 31;
  uint32_t tau_key = 0u;

  if ((top_k > 0 && top_k < V) || (top_p > 0.0f && top_p < 1.0f) || (min_p > 0.0f)) {
    uint32_t lmax = 0u, lmin = 0xFFFFFFFFu;
    for (int32_t v = lane; v < V; v += 32) {
      const uint32_t k = float_to_ord_u32(__ldg(logits + v));
      if (k > lmax) lmax = k;
      if (k < lmin) lmin = k;
    }
    const uint32_t max_k = __shfl_sync(0xFFFFFFFFu, warp_max_u32(lmax), 0);
    const uint32_t min_k = __shfl_sync(0xFFFFFFFFu, warp_min_u32(lmin), 0);
    const double row_max = static_cast<double>(ord_u32_to_float(max_k));
    tau_key = min_k;

    if (top_k > 0 && top_k < V) {
      uint32_t lo = min_k, hi = max_k;
      while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo + 1u) >> 1);
        uint32_t c = 0u;
        for (int32_t v = lane; v < V; v += 32) {
          if (float_to_ord_u32(__ldg(logits + v)) >= mid) ++c;
        }
        const uint32_t tot = __shfl_sync(0xFFFFFFFFu, warp_sum_u32(c), 0);
        if (tot >= static_cast<uint32_t>(top_k)) lo = mid;
        else hi = mid - 1u;
      }
      tau_key = lo;
    }

    if (min_p > 0.0f) {
      const uint32_t mp_key = min_p_threshold_key(max_k, row_max, inv_t, min_p);
      if (mp_key > tau_key) tau_key = mp_key;
    }

    if (top_p > 0.0f && top_p < 1.0f) {
      double lz = 0.0;
      for (int32_t v = lane; v < V; v += 32) {
        const float lv = __ldg(logits + v);
        if (float_to_ord_u32(lv) >= tau_key) {
          lz += exp((static_cast<double>(lv) - row_max) * inv_t);
        }
      }
      const double Z = __shfl_sync(0xFFFFFFFFu, warp_sum_f64(lz), 0);
      if (Z > 0.0) {
        const double target_mass = static_cast<double>(top_p) * Z;
        uint32_t lo = tau_key, hi = max_k;
        while (lo < hi) {
          const uint32_t mid = lo + ((hi - lo + 1u) >> 1);
          double lm = 0.0;
          for (int32_t v = lane; v < V; v += 32) {
            const float lv = __ldg(logits + v);
            if (float_to_ord_u32(lv) >= mid) {
              lm += exp((static_cast<double>(lv) - row_max) * inv_t);
            }
          }
          const double tot_m = __shfl_sync(0xFFFFFFFFu, warp_sum_f64(lm), 0);
          if (tot_m >= target_mass) lo = mid;
          else hi = mid - 1u;
        }
        tau_key = lo;
      }
    }
  }

  // Exact Gumbel-Max draw: argmax_{i in support} (logit_i / T - log(-log(u_{t,i})))
  // Uses provably bit-exact upper-bound pruning (>99% FP64 log skip, 0 bit difference!)
  double  best_s  = -DBL_MAX;
  int32_t best_v  = 0x7FFFFFFF;
  float   best_lv = -FLT_MAX;
  double  prune_g = -DBL_MAX;

  const bool aligned4 = (tau_key == 0u) && ((reinterpret_cast<uintptr_t>(logits) & 15u) == 0u);
  if (aligned4) {
    const int32_t V4 = V >> 2;
    const float4* l4 = reinterpret_cast<const float4*>(logits);
    int32_t iter = 0;
    for (int32_t base4 = 0; base4 < V4; base4 += 32, ++iter) {
      const int32_t idx4 = base4 + lane;
      if (idx4 < V4) {
        const float4 f4 = __ldg(l4 + idx4);
        const int32_t v0 = idx4 << 2;
        eval_gumbel_pruned(f4.x, v0 + 0, inv_t, req_seed, abs_pos, prune_g, best_s, best_v, best_lv);
        eval_gumbel_pruned(f4.y, v0 + 1, inv_t, req_seed, abs_pos, prune_g, best_s, best_v, best_lv);
        eval_gumbel_pruned(f4.z, v0 + 2, inv_t, req_seed, abs_pos, prune_g, best_s, best_v, best_lv);
        eval_gumbel_pruned(f4.w, v0 + 3, inv_t, req_seed, abs_pos, prune_g, best_s, best_v, best_lv);
      }
      if (iter == 0 || iter == 1 || iter == 4 || iter == 16) {
        prune_g = __shfl_sync(0xFFFFFFFFu, warp_max_f64(best_s), 0);
      }
    }
    const int32_t tail_v = (V4 << 2) + lane;
    if (tail_v < V) {
      eval_gumbel_pruned(__ldg(logits + tail_v), tail_v, inv_t, req_seed, abs_pos,
                         prune_g, best_s, best_v, best_lv);
    }
  } else {
    int32_t iter = 0;
    for (int32_t base = 0; base < V; base += 32, ++iter) {
      const int32_t v = base + lane;
      if (v < V) {
        const float lv = __ldg(logits + v);
        if (tau_key == 0u || float_to_ord_u32(lv) >= tau_key) {
          eval_gumbel_pruned(lv, v, inv_t, req_seed, abs_pos, prune_g, best_s, best_v, best_lv);
        }
      }
      if (iter == 0 || iter == 1 || iter == 4 || iter == 16) {
        prune_g = __shfl_sync(0xFFFFFFFFu, warp_max_f64(best_s), 0);
      }
    }
  }

  // Warp-reduce argmax (deterministic lowest-id tie break)
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const double  os  = __shfl_down_sync(0xFFFFFFFFu, best_s, o);
    const int32_t ov  = __shfl_down_sync(0xFFFFFFFFu, best_v, o);
    const float   olv = __shfl_down_sync(0xFFFFFFFFu, best_lv, o);
    if (os > best_s || (os == best_s && ov < best_v)) {
      best_s  = os;
      best_v  = ov;
      best_lv = olv;
    }
  }
  out_tok       = __shfl_sync(0xFFFFFFFFu, best_v, 0);
  out_tok_logit = __shfl_sync(0xFFFFFFFFu, best_lv, 0);
  out_tau_key   = tau_key;
}

// Fast single-row CDF sampling using SFU __expf accumulated in FP64 (matches k_verify_online_lse_stage1!).
__device__ __forceinline__ int32_t cta_sample_softmax_exclude_fast(
    const float* __restrict__ logits,
    int32_t  V,
    float    inv_t_f32,
    const RowSoftmaxInfo& info,
    int32_t  exclude_tok,
    double   u01,
    double*  s_f64,
    uint32_t* s_u32) noexcept {
  const int tid    = threadIdx.x;
  const int lane   = tid & 31;
  const int wid    = tid >> 5;
  const int bdim   = blockDim.x;
  const int nwarps = bdim >> 5;
  const float rmax_f = static_cast<float>(info.row_max);

  double total_w = info.Z;
  if (exclude_tok >= 0 && exclude_tok < V) {
    const float lx = __ldg(logits + exclude_tok);
    total_w -= static_cast<double>(__expf((lx - rmax_f) * inv_t_f32));
  }
  if (!(total_w > 0.0)) return info.argmax_v;

  const double thresh = u01 * total_w;
  double running = 0.0;
  int32_t picked = -1;
  int32_t last_pos_v = info.argmax_v;

  for (int32_t base = 0; base < V; base += bdim) {
    const int32_t v = base + tid;
    double w = 0.0;
    if (v < V && v != exclude_tok) {
      w = static_cast<double>(__expf((__ldg(logits + v) - rmax_f) * inv_t_f32));
    }
    const uint32_t pos_cand = (w > 0.0) ? (static_cast<uint32_t>(v) + 1u) : 0u;
    const uint32_t chunk_last_p1 = cta_reduce_max_u32(pos_cand, s_u32);
    if (chunk_last_p1 > 0u) last_pos_v = static_cast<int32_t>(chunk_last_p1 - 1u);

    double wp = warp_incl_scan_f64(w, lane);
    if (lane == 31) s_f64[wid] = wp;
    __syncthreads();
    double warp_off = 0.0, chunk_sum = 0.0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (i < nwarps) {
        const double sw = s_f64[i];
        if (i < wid) warp_off += sw;
        chunk_sum += sw;
      }
    }
    const double incl = running + warp_off + wp;
    if (running + chunk_sum > thresh) {
      const uint32_t hit_cand = (w > 0.0 && incl > thresh)
          ? static_cast<uint32_t>(v) : 0xFFFFFFFFu;
      const uint32_t first_v = cta_reduce_min_u32(hit_cand, s_u32);
      if (first_v != 0xFFFFFFFFu) {
        picked = static_cast<int32_t>(first_v);
        break;
      }
    }
    running += chunk_sum;
    __syncthreads();
  }
  return (picked >= 0) ? picked : last_pos_v;
}

__device__ __forceinline__ int32_t cta_sample_residual_sparse_q_fast(
    const float* __restrict__ logits,
    int32_t        V,
    float          inv_t_f32,
    const RowSoftmaxInfo& info,
    double         scale,
    const int32_t* s_qids,
    const double*  s_qprobs,
    int32_t        n_q,
    double         u01,
    double*        s_f64,
    uint32_t*      s_u32) noexcept {
  const int tid    = threadIdx.x;
  const int lane   = tid & 31;
  const int wid    = tid >> 5;
  const int bdim   = blockDim.x;
  const int nwarps = bdim >> 5;
  const float rmax_f = static_cast<float>(info.row_max);
  const double inv_z = (info.Z > 0.0) ? (1.0 / info.Z) : 0.0;

  double local_tot = 0.0;
  for (int32_t v = tid; v < V; v += bdim) {
    const double pv = static_cast<double>(__expf((__ldg(logits + v) - rmax_f) * inv_t_f32)) * inv_z;
    double qv = 0.0;
    for (int32_t c = 0; c < n_q; ++c) {
      if (s_qids[c] == v) { qv = s_qprobs[c]; break; }
    }
    const double r = scale * pv - qv;
    if (r > 0.0) local_tot += r;
  }
  const double total_w = cta_reduce_sum_f64(local_tot, s_f64);
  if (!(total_w > 0.0)) return info.argmax_v;

  const double thresh = u01 * total_w;
  double running = 0.0;
  int32_t picked = -1;
  int32_t last_pos_v = info.argmax_v;

  for (int32_t base = 0; base < V; base += bdim) {
    const int32_t v = base + tid;
    double w = 0.0;
    if (v < V) {
      const double pv = static_cast<double>(__expf((__ldg(logits + v) - rmax_f) * inv_t_f32)) * inv_z;
      double qv = 0.0;
      for (int32_t c = 0; c < n_q; ++c) {
        if (s_qids[c] == v) { qv = s_qprobs[c]; break; }
      }
      const double r = scale * pv - qv;
      if (r > 0.0) w = r;
    }
    const uint32_t pos_cand = (w > 0.0) ? (static_cast<uint32_t>(v) + 1u) : 0u;
    const uint32_t chunk_last_p1 = cta_reduce_max_u32(pos_cand, s_u32);
    if (chunk_last_p1 > 0u) last_pos_v = static_cast<int32_t>(chunk_last_p1 - 1u);

    double wp = warp_incl_scan_f64(w, lane);
    if (lane == 31) s_f64[wid] = wp;
    __syncthreads();
    double warp_off = 0.0, chunk_sum = 0.0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (i < nwarps) {
        const double sw = s_f64[i];
        if (i < wid) warp_off += sw;
        chunk_sum += sw;
      }
    }
    const double incl = running + warp_off + wp;
    if (running + chunk_sum > thresh) {
      const uint32_t hit_cand = (w > 0.0 && incl > thresh)
          ? static_cast<uint32_t>(v) : 0xFFFFFFFFu;
      const uint32_t first_v = cta_reduce_min_u32(hit_cand, s_u32);
      if (first_v != 0xFFFFFFFFu) {
        picked = static_cast<int32_t>(first_v);
        break;
      }
    }
    running += chunk_sum;
    __syncthreads();
  }
  return (picked >= 0) ? picked : last_pos_v;
}

__device__ __forceinline__ uint32_t prmt_b32(uint32_t a, uint32_t b, uint32_t sel) noexcept {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}

__device__ __forceinline__ uint4 ldg_cs_u4(const void* p) noexcept {
  uint4 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  uint64_t pol = 0ull;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  asm volatile("ld.global.nc.L1::evict_first.L2::256B.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p), "l"(pol));
#else
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p));
#endif
  return r;
}

__device__ __forceinline__ uint2 ldg_cs_u2(const void* p) noexcept {
  uint2 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  uint64_t pol = 0ull;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  asm volatile("ld.global.nc.L1::evict_first.L2::256B.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
               : "=r"(r.x), "=r"(r.y)
               : "l"(p), "l"(pol));
#else
  asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];"
               : "=r"(r.x), "=r"(r.y)
               : "l"(p));
#endif
  return r;
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) noexcept {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

}  // namespace okc_detail

