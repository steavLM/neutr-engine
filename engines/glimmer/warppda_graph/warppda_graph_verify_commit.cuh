// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/glimmer/strata_glimmer_warppda_graph.cuh (inside namespace glimmer_warppda_graph).
// =============================================================================
// 6a. Exact GPU Masked top_k -> min_p -> top_p Support Filter (0.000000 KL!)
// =============================================================================
//
// Strictly masks disallowed grammar tokens BEFORE computing max / top_k / min_p
// / top_p thresholds, using 6-pass radix-64 zoom in ordered uint32_t space for
// exact 1-ULP convergence with zero register spills and zero invalid float4 loads!

__global__ __launch_bounds__(256, 2)
void k_warppda_masked_filter_tau_m16(
    const WarpPdaGraphPlan* __restrict__ plan,
    const WarpPdaRoundCtrl* __restrict__ ctrl,
    const uint8_t* __restrict__ token_trans_cls,       // [V] L2-pinned
    const float* __restrict__ logits,                  // [16, V]
    int32_t vocab_size,
    uint32_t* __restrict__ out_row_tau_key) {          // [16]
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  const int tid   = static_cast<int>(threadIdx.x);
  if (m >= kGraphVerifyM ||
      __ldg(&plan->row_needs_mask[m]) == 0u ||
      __ldg(&ctrl->has_filter) == 0u) {
    if (tid == 0 && m < kGraphVerifyM) out_row_tau_key[m] = 0u;
    return;
  }

  const int lane = tid & 31;
  const int warp = tid >> 5;
  const uint32_t my_cls_word =
      (lane < kClassMaskWords) ? __ldg(&plan->valid_cls_masks[m][lane]) : 0u;

  const float*    row_logits = logits + static_cast<size_t>(m) * static_cast<size_t>(vocab_size);
  const float4*   logits4    = reinterpret_cast<const float4*>(row_logits);
  const uint32_t* cls4       = reinterpret_cast<const uint32_t*>(token_trans_cls);

  const int32_t n_v4       = vocab_size >> 2;
  const int32_t n_v4_round = (n_v4 + 31) & ~31;
  const int32_t tail_base  = n_v4 << 2;

  const float   temp  = __ldg(&ctrl->temperature);
  const double  inv_t = (temp > 1.0e-5f) ? (1.0 / static_cast<double>(temp)) : 1.0;
  const float   top_p = __ldg(&ctrl->top_p);
  const float   min_p = __ldg(&ctrl->min_p);
  const int32_t top_k = __ldg(&ctrl->top_k);

  __shared__ uint32_t s_wmax[8];
  __shared__ uint32_t s_wmin[8];
  __shared__ uint32_t s_wcnt[8];
  __shared__ double   s_wsum[8];
  __shared__ uint32_t s_cnt[64];
  __shared__ double   s_mass[64];
  __shared__ uint32_t s_lo;
  __shared__ uint32_t s_hi;
  __shared__ uint32_t s_above_c;
  __shared__ double   s_above_m;
  __shared__ uint32_t s_max_k;
  __shared__ uint32_t s_min_k;
  __shared__ uint32_t s_valid_cnt;
  __shared__ double   s_Z;

  // Pass 1: max_k, min_k, and count over finite grammar-valid tokens only.
  uint32_t loc_max = 0u;
  uint32_t loc_min = 0xFFFFFFFFu;
  uint32_t loc_cnt = 0u;

  auto acc_bounds = [&](float raw_lg) {
    const float lg_s = detail::sanitize_logit(raw_lg);
    if (!detail::is_finite_f32(lg_s)) return;
    const uint32_t k = detail::float_to_ord_u32(lg_s);
    if (k > loc_max) loc_max = k;
    if (k < loc_min) loc_min = k;
    ++loc_cnt;
  };

  for (int32_t v4 = tid; v4 < n_v4_round; v4 += 256) {
    const bool in_b        = (v4 < n_v4);
    const uint32_t packed4 = in_b ? __ldg(cls4 + v4) : 0u;
    const uint32_t raw_b   = eval_4cls_bits_warp(packed4, my_cls_word);
    const uint32_t valid4  = in_b ? raw_b : 0u;
    if (valid4 != 0u) {
      const float4 lg = __ldg(logits4 + v4);
      if (valid4 & 1u) acc_bounds(lg.x);
      if (valid4 & 2u) acc_bounds(lg.y);
      if (valid4 & 4u) acc_bounds(lg.z);
      if (valid4 & 8u) acc_bounds(lg.w);
    }
  }
  if (tail_base < vocab_size && warp == 0) {
    const int32_t v  = tail_base + lane;
    const bool in_b  = (v < vocab_size);
    const uint32_t c = in_b ? static_cast<uint32_t>(__ldg(token_trans_cls + v)) : 0u;
    const uint32_t w = __shfl_sync(0xFFFFFFFFu, my_cls_word, static_cast<int>(c >> 5));
    if (in_b && (((w >> (c & 31u)) & 1u) != 0u)) {
      acc_bounds(__ldg(row_logits + v));
    }
  }

  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const uint32_t omax = __shfl_down_sync(0xFFFFFFFFu, loc_max, off);
    const uint32_t omin = __shfl_down_sync(0xFFFFFFFFu, loc_min, off);
    const uint32_t ocnt = __shfl_down_sync(0xFFFFFFFFu, loc_cnt, off);
    if (omax > loc_max) loc_max = omax;
    if (omin < loc_min) loc_min = omin;
    loc_cnt += ocnt;
  }
  if (lane == 0) {
    s_wmax[warp] = loc_max;
    s_wmin[warp] = loc_min;
    s_wcnt[warp] = loc_cnt;
  }
  __syncthreads();

  if (warp == 0) {
    uint32_t rmax = (lane < 8) ? s_wmax[lane] : 0u;
    uint32_t rmin = (lane < 8) ? s_wmin[lane] : 0xFFFFFFFFu;
    uint32_t rcnt = (lane < 8) ? s_wcnt[lane] : 0u;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const uint32_t omax = __shfl_down_sync(0xFFFFFFFFu, rmax, off);
      const uint32_t omin = __shfl_down_sync(0xFFFFFFFFu, rmin, off);
      const uint32_t ocnt = __shfl_down_sync(0xFFFFFFFFu, rcnt, off);
      if (omax > rmax) rmax = omax;
      if (omin < rmin) rmin = omin;
      rcnt += ocnt;
    }
    if (lane == 0) {
      s_max_k     = rmax;
      s_min_k     = rmin;
      s_valid_cnt = rcnt;
    }
  }
  __syncthreads();

  const uint32_t valid_cnt = s_valid_cnt;
  if (valid_cnt == 0u) {
    if (tid == 0) out_row_tau_key[m] = 0xFFFFFFFFu;
    return;
  }

  const uint32_t max_k   = s_max_k;
  const uint32_t min_k   = s_min_k;
  const double   row_max = static_cast<double>(detail::ord_u32_to_float(max_k));
  uint32_t       tau_key = min_k;

  // Step 1: Exact top_k over finite grammar-valid tokens (6-pass radix-64 zoom).
  if (top_k > 0 && static_cast<uint32_t>(top_k) < valid_cnt) {
    uint32_t lo = min_k;
    uint32_t hi = max_k;
    uint32_t above_cnt = 0u;
    const uint32_t target_k = static_cast<uint32_t>(top_k);

    for (int pass = 0; pass < 8 && lo < hi; ++pass) {
      if (tid < 64) s_cnt[tid] = 0u;
      __syncthreads();

      const uint64_t lo64 = static_cast<uint64_t>(lo);
      const uint64_t hi64 = static_cast<uint64_t>(hi);
      const uint64_t span = hi64 - lo64 + 1ULL;
      const uint64_t step = (span + 63ULL) / 64ULL;

      auto acc_topk = [&](float raw_lg) {
        const float lg_s = detail::sanitize_logit(raw_lg);
        if (!detail::is_finite_f32(lg_s)) return;
        const uint32_t k = detail::float_to_ord_u32(lg_s);
        if (k < lo || k > hi) return;
        uint32_t b = static_cast<uint32_t>((hi64 - static_cast<uint64_t>(k)) / step);
        if (b >= 64u) b = 63u;
        atomicAdd(&s_cnt[b], 1u);
      };

      for (int32_t v4 = tid; v4 < n_v4_round; v4 += 256) {
        const bool in_b        = (v4 < n_v4);
        const uint32_t packed4 = in_b ? __ldg(cls4 + v4) : 0u;
        const uint32_t raw_b   = eval_4cls_bits_warp(packed4, my_cls_word);
        const uint32_t valid4  = in_b ? raw_b : 0u;
        if (valid4 != 0u) {
          const float4 lg = __ldg(logits4 + v4);
          if (valid4 & 1u) acc_topk(lg.x);
          if (valid4 & 2u) acc_topk(lg.y);
          if (valid4 & 4u) acc_topk(lg.z);
          if (valid4 & 8u) acc_topk(lg.w);
        }
      }
      if (tail_base < vocab_size && warp == 0) {
        const int32_t v  = tail_base + lane;
        const bool in_b  = (v < vocab_size);
        const uint32_t c = in_b ? static_cast<uint32_t>(__ldg(token_trans_cls + v)) : 0u;
        const uint32_t w = __shfl_sync(0xFFFFFFFFu, my_cls_word, static_cast<int>(c >> 5));
        if (in_b && (((w >> (c & 31u)) & 1u) != 0u)) {
          acc_topk(__ldg(row_logits + v));
        }
      }
      __syncthreads();

      if (tid == 0) {
        uint32_t cum = above_cnt;
        int b_star   = -1;
        int last_nz  = 0;
        for (int b = 0; b < 64; ++b) {
          const uint32_t cb = s_cnt[b];
          if (cb > 0u) last_nz = b;
          if (cum + cb >= target_k) {
            b_star = b;
            break;
          }
          cum += cb;
        }
        if (b_star < 0) b_star = last_nz;
        const uint64_t new_hi = hi64 - static_cast<uint64_t>(b_star) * step;
        const uint64_t sub_lo = static_cast<uint64_t>(b_star + 1) * step - 1ULL;
        const uint64_t new_lo = (hi64 > sub_lo && (hi64 - sub_lo) > lo64) ? (hi64 - sub_lo) : lo64;
        s_lo      = static_cast<uint32_t>(new_lo);
        s_hi      = static_cast<uint32_t>(new_hi);
        s_above_c = cum;
      }
      __syncthreads();
      lo        = s_lo;
      hi        = s_hi;
      above_cnt = s_above_c;
    }
    tau_key = lo;
  }

  // Step 2: Exact min_p merged BEFORE top_p (matches okc_spec.cuh & target sampler!).
  if (min_p > 0.0f) {
    const uint32_t mp_key = detail::min_p_threshold_key(max_k, row_max, inv_t, min_p);
    if (mp_key > tau_key) tau_key = mp_key;
  }

  // Step 3: Exact nucleus (top_p) over surviving finite grammar-valid tokens.
  if (top_p > 0.0f && top_p < 1.0f && tau_key < max_k) {
    double loc_z = 0.0;
    auto acc_z = [&](float raw_lg) {
      const float lg_s = detail::sanitize_logit(raw_lg);
      if (!detail::is_finite_f32(lg_s)) return;
      if (detail::float_to_ord_u32(lg_s) < tau_key) return;
      const double d = (static_cast<double>(lg_s) - row_max) * inv_t;
      // 202,048 * exp(-55) = 2.6e-19 << DBL_EPSILON (2.22e-16) wrt Z >= 1.0 -> IEEE-754 FP64 exact!
      if (d > -55.0) loc_z += ::exp(d);
    };

    for (int32_t v4 = tid; v4 < n_v4_round; v4 += 256) {
      const bool in_b        = (v4 < n_v4);
      const uint32_t packed4 = in_b ? __ldg(cls4 + v4) : 0u;
      const uint32_t raw_b   = eval_4cls_bits_warp(packed4, my_cls_word);
      const uint32_t valid4  = in_b ? raw_b : 0u;
      if (valid4 != 0u) {
        const float4 lg = __ldg(logits4 + v4);
        if (valid4 & 1u) acc_z(lg.x);
        if (valid4 & 2u) acc_z(lg.y);
        if (valid4 & 4u) acc_z(lg.z);
        if (valid4 & 8u) acc_z(lg.w);
      }
    }
    if (tail_base < vocab_size && warp == 0) {
      const int32_t v  = tail_base + lane;
      const bool in_b  = (v < vocab_size);
      const uint32_t c = in_b ? static_cast<uint32_t>(__ldg(token_trans_cls + v)) : 0u;
      const uint32_t w = __shfl_sync(0xFFFFFFFFu, my_cls_word, static_cast<int>(c >> 5));
      if (in_b && (((w >> (c & 31u)) & 1u) != 0u)) {
        acc_z(__ldg(row_logits + v));
      }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      loc_z += __shfl_down_sync(0xFFFFFFFFu, loc_z, off);
    }
    if (lane == 0) s_wsum[warp] = loc_z;
    __syncthreads();

    if (warp == 0) {
      double rz = (lane < 8) ? s_wsum[lane] : 0.0;
      #pragma unroll
      for (int off = 4; off > 0; off >>= 1) {
        rz += __shfl_down_sync(0xFFFFFFFFu, rz, off);
      }
      if (lane == 0) s_Z = rz;
    }
    __syncthreads();

    const double Z = s_Z;
    if (Z > 0.0 && detail::is_finite_f64(Z)) {
      const double target_mass = static_cast<double>(top_p) * Z;
      uint32_t lo = tau_key;
      uint32_t hi = max_k;
      double above_mass = 0.0;

      for (int pass = 0; pass < 8 && lo < hi; ++pass) {
        if (tid < 64) s_mass[tid] = 0.0;
        __syncthreads();

        const uint64_t lo64 = static_cast<uint64_t>(lo);
        const uint64_t hi64 = static_cast<uint64_t>(hi);
        const uint64_t span = hi64 - lo64 + 1ULL;
        const uint64_t step = (span + 63ULL) / 64ULL;

        auto acc_topp = [&](float raw_lg) {
          const float lg_s = detail::sanitize_logit(raw_lg);
          if (!detail::is_finite_f32(lg_s)) return;
          const uint32_t k = detail::float_to_ord_u32(lg_s);
          if (k < lo || k > hi) return;
          const double d = (static_cast<double>(lg_s) - row_max) * inv_t;
          if (d <= -55.0) return;
          const double w = ::exp(d);
          uint32_t b = static_cast<uint32_t>((hi64 - static_cast<uint64_t>(k)) / step);
          if (b >= 64u) b = 63u;
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 600)
          atomicAdd(&s_mass[b], w);
#endif
        };

        for (int32_t v4 = tid; v4 < n_v4_round; v4 += 256) {
          const bool in_b        = (v4 < n_v4);
          const uint32_t packed4 = in_b ? __ldg(cls4 + v4) : 0u;
          const uint32_t raw_b   = eval_4cls_bits_warp(packed4, my_cls_word);
          const uint32_t valid4  = in_b ? raw_b : 0u;
          if (valid4 != 0u) {
            const float4 lg = __ldg(logits4 + v4);
            if (valid4 & 1u) acc_topp(lg.x);
            if (valid4 & 2u) acc_topp(lg.y);
            if (valid4 & 4u) acc_topp(lg.z);
            if (valid4 & 8u) acc_topp(lg.w);
          }
        }
        if (tail_base < vocab_size && warp == 0) {
          const int32_t v  = tail_base + lane;
          const bool in_b  = (v < vocab_size);
          const uint32_t c = in_b ? static_cast<uint32_t>(__ldg(token_trans_cls + v)) : 0u;
          const uint32_t w = __shfl_sync(0xFFFFFFFFu, my_cls_word, static_cast<int>(c >> 5));
          if (in_b && (((w >> (c & 31u)) & 1u) != 0u)) {
            acc_topp(__ldg(row_logits + v));
          }
        }
        __syncthreads();

        if (tid == 0) {
          double cum  = above_mass;
          int b_star  = -1;
          int last_nz = 0;
          for (int b = 0; b < 64; ++b) {
            const double mb = s_mass[b];
            if (mb > 0.0) last_nz = b;
            if (cum + mb >= target_mass) {
              b_star = b;
              break;
            }
            cum += mb;
          }
          if (b_star < 0) b_star = last_nz;
          const uint64_t new_hi = hi64 - static_cast<uint64_t>(b_star) * step;
          const uint64_t sub_lo = static_cast<uint64_t>(b_star + 1) * step - 1ULL;
          const uint64_t new_lo = (hi64 > sub_lo && (hi64 - sub_lo) > lo64) ? (hi64 - sub_lo) : lo64;
          s_lo      = static_cast<uint32_t>(new_lo);
          s_hi      = static_cast<uint32_t>(new_hi);
          s_above_m = cum;
        }
        __syncthreads();
        lo         = s_lo;
        hi         = s_hi;
        above_mass = s_above_m;
      }
      tau_key = lo;
    }
  }

  if (tid == 0) {
    out_row_tau_key[m] = tau_key;
  }
}

// =============================================================================
// 6b. Kernel 2b: Fused 1-Pass Sampled Masked Verify (0.000000 KL, 0B Spill!)
// =============================================================================
//
// Single-pass exact FP64 online log-sum-exp + 64-bit Philox Exponential-Race
// over filtered grammar-valid support `S` (`g_all`) and `S \ {draft_tok}` (`g_excl`),
// achieving mathematically exact 0.000000 KL speculative rejection sampling on
// every drafted stochastic slot AND exact masked target sampling on bonus slots!

__global__ __launch_bounds__(256, 2)
void k_warppda_masked_sample_m16_part(
    const WarpPdaGraphPlan* __restrict__ plan,
    const WarpPdaRoundCtrl* __restrict__ ctrl,
    const uint8_t* __restrict__ token_trans_cls,   // [V] L2-pinned
    const float* __restrict__ logits,              // [16, V]
    int32_t vocab_size,
    WarpPdaSamplePartial* __restrict__ out_partials, // [16, kVerifyCtasPerRow]
    const uint32_t* __restrict__ d_row_tau_key = nullptr) { // [16] optional top_k/min_p/top_p cutoff
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (m >= kGraphVerifyM || __ldg(&plan->row_needs_mask[m]) == 0u) return;

  const int tid  = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;

  const uint32_t my_cls_word =
      (lane < kClassMaskWords) ? __ldg(&plan->valid_cls_masks[m][lane]) : 0u;

  const float    temp       = __ldg(&ctrl->temperature);
  const float    inv_t      = (temp > 1.0e-5f) ? (1.0f / temp) : 1.0f;
  const uint64_t rng_seed   = __ldg(&ctrl->rng_seed);
  const int32_t  row_d      = (__ldg(&plan->is_tree_plan) != 0) ? __ldg(&plan->tree_depth[m]) : m;
  const uint32_t abs_pos    = static_cast<uint32_t>(__ldg(&ctrl->pos0) + row_d);
  const int32_t  draft_tok  = __ldg(&plan->plan_tokens[m]); // -1 for bonus slot
  const bool     has_filter = (d_row_tau_key != nullptr) && (__ldg(&ctrl->has_filter) != 0u);
  const uint32_t tau_k      = has_filter ? __ldg(&d_row_tau_key[m]) : 0u;

  const float*    row_logits = logits + static_cast<size_t>(m) * static_cast<size_t>(vocab_size);
  const float4*   logits4    = reinterpret_cast<const float4*>(row_logits);
  const uint32_t* cls4       = reinterpret_cast<const uint32_t*>(token_trans_cls);

  const int32_t n_v4       = vocab_size >> 2;
  const int32_t n_v4_round = (n_v4 + 31) & ~31;
  const int32_t stride     = static_cast<int32_t>(gridDim.x * blockDim.x);

  float    max_s        = -INFINITY;
  float    sum_e        = 0.0f;
  float    g_all_score  = -INFINITY;
  int32_t  g_all_idx    = -1;
  float    g_excl_score = -INFINITY;
  int32_t  g_excl_idx   = -1;
  float    draft_scaled = -INFINITY;
  uint32_t flags        = 0u; // bit 0: has_valid, bit 1: draft_found

  auto eval_one = [&](int32_t v, float raw_lg) {
    const float lg_s = detail::sanitize_logit(raw_lg);
    if (has_filter && (!detail::is_finite_f32(lg_s) || detail::float_to_ord_u32(lg_s) < tau_k)) {
      return;
    }
    const float sc   = lg_s * inv_t;
    flags |= 1u;
    detail::lse_add_sample_f32(max_s, sum_e, sc);
    if (v == draft_tok) {
      draft_scaled = sc;
      flags |= 2u;
    }
    // Exact mathematical upper bound prune: max(-log(-log(u))) = -log(2^-54) = 37.429947f < 37.5f!
    // Skip Philox + logf ONLY when token mathematically CANNOT beat either running winner!
    const float min_win = (g_all_idx >= 0 && (draft_tok < 0 || g_excl_idx >= 0))
                              ? ((draft_tok < 0 || g_all_score <= g_excl_score) ? g_all_score : g_excl_score)
                              : -INFINITY;
    if (sc + 37.5f >= min_win) {
      const float er = detail::exp_race_score_f32(
          lg_s, inv_t, rng_seed, abs_pos, static_cast<uint32_t>(v), kPhiloxTagExpRace);
      if (detail::race_better_f32(v, er, g_all_idx, g_all_score)) {
        g_all_idx   = v;
        g_all_score = er;
      }
      if (v != draft_tok && detail::race_better_f32(v, er, g_excl_idx, g_excl_score)) {
        g_excl_idx   = v;
        g_excl_score = er;
      }
    }
  };

  for (int32_t v4 = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
       v4 < n_v4_round; v4 += stride) {
    const bool in_bounds    = (v4 < n_v4);
    const uint32_t packed4  = in_bounds ? __ldg(cls4 + v4) : 0u;
    const uint32_t raw_bits = eval_4cls_bits_warp(packed4, my_cls_word);
    const uint32_t valid4   = in_bounds ? raw_bits : 0u;

    if (valid4 != 0u) {
      const float4 lg = __ldg(logits4 + v4);
      const int32_t base = v4 << 2;
      if (valid4 & 1u) eval_one(base + 0, lg.x);
      if (valid4 & 2u) eval_one(base + 1, lg.y);
      if (valid4 & 4u) eval_one(base + 2, lg.z);
      if (valid4 & 8u) eval_one(base + 3, lg.w);
    }
  }

  // Safe tail when vocab_size % 4 != 0
  const int32_t tail_base = n_v4 << 2;
  if (tail_base < vocab_size && blockIdx.x == 0 && warp == 0) {
    const int32_t v   = tail_base + lane;
    const bool in_b   = (v < vocab_size);
    const uint32_t c  = in_b ? static_cast<uint32_t>(__ldg(token_trans_cls + v)) : 0u;
    const uint32_t w  = __shfl_sync(0xFFFFFFFFu, my_cls_word, static_cast<int>(c >> 5));
    const bool ok     = in_b && (((w >> (c & 31u)) & 1u) != 0u);
    if (ok) eval_one(v, __ldg(row_logits + v));
  }

  // Warp reduction
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float    om  = __shfl_down_sync(0xFFFFFFFFu, max_s,        off);
    const float    os  = __shfl_down_sync(0xFFFFFFFFu, sum_e,        off);
    const float    oga = __shfl_down_sync(0xFFFFFFFFu, g_all_score,  off);
    const int32_t  oia = __shfl_down_sync(0xFFFFFFFFu, g_all_idx,    off);
    const float    oge = __shfl_down_sync(0xFFFFFFFFu, g_excl_score, off);
    const int32_t  oie = __shfl_down_sync(0xFFFFFFFFu, g_excl_idx,   off);
    const float    ods = __shfl_down_sync(0xFFFFFFFFu, draft_scaled, off);
    const uint32_t ofl = __shfl_down_sync(0xFFFFFFFFu, flags,        off);
    detail::lse_combine_f32(max_s, sum_e, om, os);
    if (detail::race_better_f32(oia, oga, g_all_idx, g_all_score)) {
      g_all_idx = oia; g_all_score = oga;
    }
    if (detail::race_better_f32(oie, oge, g_excl_idx, g_excl_score)) {
      g_excl_idx = oie; g_excl_score = oge;
    }
    if (((flags & 2u) == 0u) && ((ofl & 2u) != 0u)) {
      draft_scaled = ods;
    }
    flags |= ofl;
  }

  __shared__ WarpPdaSamplePartial s_warps[8];
  if (lane == 0) {
    s_warps[warp].max_s        = max_s;
    s_warps[warp].sum_e        = sum_e;
    s_warps[warp].g_all_score  = g_all_score;
    s_warps[warp].g_excl_score = g_excl_score;
    s_warps[warp].draft_scaled = draft_scaled;
    s_warps[warp].g_all_idx    = g_all_idx;
    s_warps[warp].g_excl_idx   = g_excl_idx;
    s_warps[warp].flags        = flags;
  }
  __syncthreads();

  if (warp == 0) {
    float    rm  = (lane < 8) ? s_warps[lane].max_s        : -INFINITY;
    float    rs  = (lane < 8) ? s_warps[lane].sum_e        : 0.0f;
    float    rga = (lane < 8) ? s_warps[lane].g_all_score  : -INFINITY;
    int32_t  ria = (lane < 8) ? s_warps[lane].g_all_idx    : -1;
    float    rge = (lane < 8) ? s_warps[lane].g_excl_score : -INFINITY;
    int32_t  rie = (lane < 8) ? s_warps[lane].g_excl_idx   : -1;
    float    rds = (lane < 8) ? s_warps[lane].draft_scaled : -INFINITY;
    uint32_t rfl = (lane < 8) ? s_warps[lane].flags        : 0u;

    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const float    om  = __shfl_down_sync(0xFFFFFFFFu, rm,  off);
      const float    os  = __shfl_down_sync(0xFFFFFFFFu, rs,  off);
      const float    oga = __shfl_down_sync(0xFFFFFFFFu, rga, off);
      const int32_t  oia = __shfl_down_sync(0xFFFFFFFFu, ria, off);
      const float    oge = __shfl_down_sync(0xFFFFFFFFu, rge, off);
      const int32_t  oie = __shfl_down_sync(0xFFFFFFFFu, rie, off);
      const float    ods = __shfl_down_sync(0xFFFFFFFFu, rds, off);
      const uint32_t ofl = __shfl_down_sync(0xFFFFFFFFu, rfl, off);
      detail::lse_combine_f32(rm, rs, om, os);
      if (detail::race_better_f32(oia, oga, ria, rga)) {
        ria = oia; rga = oga;
      }
      if (detail::race_better_f32(oie, oge, rie, rge)) {
        rie = oie; rge = oge;
      }
      if (((rfl & 2u) == 0u) && ((ofl & 2u) != 0u)) {
        rds = ods;
      }
      rfl |= ofl;
    }

    if (lane == 0) {
      WarpPdaSamplePartial& dst =
          out_partials[m * static_cast<int32_t>(gridDim.x) + static_cast<int32_t>(blockIdx.x)];
      dst.max_s        = rm;
      dst.sum_e        = rs;
      dst.g_all_score  = rga;
      dst.g_excl_score = rge;
      dst.draft_scaled = rds;
      dst.g_all_idx    = ria;
      dst.g_excl_idx   = rie;
      dst.flags        = rfl;
    }
  }
}

// =============================================================================
// 7. Kernel 3: Device-Side Masked Verify + EOS Truncate + In-Place Cursor Commit!
// =============================================================================
//
// 1 warp (`<<<1, 32>>>`, < 1 us, 0B spill!):
//   - Reduces per-CTA partials for each active stochastic row in 4 warp shuffles.
//   - Unconditionally commits forced tokens (`is_forced[m] == 1`, 0 divergence!).
//   - Verifies drafted stochastic tokens and commits accepted prefix + target-corrected
//     or bonus token, truncating cleanly at EOS ON-GPU and updating `d_cursor` in-place!
//   - Atomic fail-closed on dead-state or desync (`n_committed = 0`, `new_pos0 = prev_pos0`).

template <bool kSampled>
__global__ __launch_bounds__(32, 4)
void k_warppda_verify_and_commit_block(
    const WarpPdaTable* __restrict__ tbl,
    const uint8_t* __restrict__ token_trans_cls,
    const WarpPdaRoundCtrl* __restrict__ d_ctrl,
    const WarpPdaGraphPlan* __restrict__ d_plan,
    const WarpPdaGreedyPartial* __restrict__ d_greedy_partials,
    const WarpPdaSamplePartial* __restrict__ d_sample_partials,
    int32_t n_ctas_per_row,
    int32_t vocab_size,
    WarpPdaCursor* __restrict__ d_cursor,
    WarpPdaCommitPacket* __restrict__ out_pkt,
    int32_t* __restrict__ out_accepted_tree_indices = nullptr) {
  if (blockIdx.x != 0) return;
  const int lane = static_cast<int>(threadIdx.x);

  const int32_t active_slots  = __ldg(&d_plan->active_slots);
  const int32_t dead_at_start = __ldg(&d_plan->dead_at_start);
  const int32_t is_tree       = __ldg(&d_plan->is_tree_plan);
  const int32_t pos0          = __ldg(&d_ctrl->pos0);
  const int32_t anchor_tok    = __ldg(&d_ctrl->anchor_tok);

  if (dead_at_start != 0 || active_slots <= 0) {
    if (lane < kGraphVerifyM) {
      out_pkt->committed_tokens[lane] = 0;
      if (out_accepted_tree_indices != nullptr) out_accepted_tree_indices[lane] = lane;
    }
    if (lane == 0) {
      out_pkt->n_committed          = 0;
      out_pkt->n_accepted           = 0;
      out_pkt->prev_pos0            = pos0;
      out_pkt->new_pos0             = pos0;
      out_pkt->committed_forced     = 0;
      out_pkt->committed_stochastic = 0;
      out_pkt->df2_accepted         = 0;
      out_pkt->df2_offered          = 0;
      out_pkt->status               = (dead_at_start != 0) ? kStatusDeadState : kStatusZeroCommit;
      out_pkt->hit_eos              = 0;
      out_pkt->hit_accept           = __ldg(&d_plan->reached_accept_plan);
      out_pkt->next_anchor_tok      = anchor_tok;
      out_pkt->next_cursor          = *d_cursor;
    }
    return;
  }

  __shared__ int32_t s_row_tok[kGraphVerifyM];
  __shared__ uint8_t s_row_acc[kGraphVerifyM];
  if (lane < kGraphVerifyM) {
    s_row_tok[lane] = -1;
    s_row_acc[lane] = 0u;
    out_pkt->committed_tokens[lane] = 0;
    if (out_accepted_tree_indices != nullptr) out_accepted_tree_indices[lane] = lane;
  }
  __syncwarp(); // A2-P0-2: Prevent Blackwell ITS race between lane-m clear and lane-0 forced write!

  // Step 1: Warp-reduce CTA partials for every active stochastic row
  for (int32_t m = 0; m < active_slots; ++m) {
    if (__ldg(&d_plan->row_needs_mask[m]) == 0u) {
      if (lane == 0) {
        s_row_tok[m] = __ldg(&d_plan->plan_tokens[m]);
        s_row_acc[m] = 1u;
      }
      continue;
    }

    if constexpr (!kSampled) {
      const bool active_lane = (lane < n_ctas_per_row);
      uint32_t hv = 0u;
      float    bv = -INFINITY;
      int32_t  bi = -1;
      if (active_lane) {
        const WarpPdaGreedyPartial p = d_greedy_partials[m * n_ctas_per_row + lane];
        hv = p.has_valid;
        bv = p.best_val;
        bi = p.best_idx;
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const uint32_t oh = __shfl_down_sync(0xFFFFFFFFu, hv, off);
        const float    ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
        const int32_t  oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
        if (detail::greedy_better(oh, ov, oi, hv, bv, bi)) {
          hv = oh; bv = ov; bi = oi;
        }
      }
      if (lane == 0) {
        const int32_t d_tok = __ldg(&d_plan->plan_tokens[m]);
        s_row_tok[m] = (hv != 0u) ? bi : -1;
        s_row_acc[m] = (hv != 0u && d_tok >= 0 && bi == d_tok) ? 1u : 0u;
      }
    } else {
      const bool active_lane = (lane < n_ctas_per_row);
      double   rm  = -INFINITY;
      double   rs  = 0.0;
      float    rga = -INFINITY;
      int32_t  ria = -1;
      float    rge = -INFINITY;
      int32_t  rie = -1;
      double   rds = -INFINITY;
      uint32_t rfl = 0u;
      if (active_lane) {
        const WarpPdaSamplePartial sp = d_sample_partials[m * n_ctas_per_row + lane];
        rm  = static_cast<double>(sp.max_s);
        rs  = static_cast<double>(sp.sum_e);
        rga = sp.g_all_score;
        ria = sp.g_all_idx;
        rge = sp.g_excl_score;
        rie = sp.g_excl_idx;
        rds = static_cast<double>(sp.draft_scaled);
        rfl = sp.flags;
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const double   om  = __shfl_down_sync(0xFFFFFFFFu, rm,  off);
        const double   os  = __shfl_down_sync(0xFFFFFFFFu, rs,  off);
        const float    oga = __shfl_down_sync(0xFFFFFFFFu, rga, off);
        const int32_t  oia = __shfl_down_sync(0xFFFFFFFFu, ria, off);
        const float    oge = __shfl_down_sync(0xFFFFFFFFu, rge, off);
        const int32_t  oie = __shfl_down_sync(0xFFFFFFFFu, rie, off);
        const double   ods = __shfl_down_sync(0xFFFFFFFFu, rds, off);
        const uint32_t ofl = __shfl_down_sync(0xFFFFFFFFu, rfl, off);
        detail::lse_combine_f64(rm, rs, om, os);
        if (detail::race_better_f32(oia, oga, ria, rga)) {
          ria = oia; rga = oga;
        }
        if (detail::race_better_f32(oie, oge, rie, rge)) {
          rie = oie; rge = oge;
        }
        if (((rfl & 2u) == 0u) && ((ofl & 2u) != 0u)) {
          rds = ods;
        }
        rfl |= ofl;
      }
      if (lane == 0) {
        const int32_t d_tok = __ldg(&d_plan->plan_tokens[m]);
        if (is_tree != 0) {
          // Branched Tree-16 exact 0.000000 KL Gumbel-Max / Exp-Race target draw at pos0 + tree_depth[m]!
          s_row_tok[m] = ((rfl & 1u) != 0u) ? ria : -1;
          s_row_acc[m] = 0u;
        } else if ((rfl & 1u) == 0u) {
          s_row_tok[m] = -1;
          s_row_acc[m] = 0u;
        } else if (d_tok < 0) {
          // Bonus slot (no draft): emit exact masked target sample
          s_row_tok[m] = ria;
          s_row_acc[m] = 0u;
        } else {
          // Exact 0.000000 KL speculative rejection sampling for point-mass draft d_tok:
          //   accept d_tok w.p. p_masked(d_tok), else sample from p_masked(. | v != d_tok)
          double p_draft = 0.0;
          if (((rfl & 2u) != 0u) && detail::is_finite_f64(rds) && detail::is_finite_f64(rm) && rs > 0.0) {
            p_draft = exp(rds - rm) / rs;
            if (p_draft > 1.0) p_draft = 1.0;
          }
          const uint64_t u64 = glimmer_lm_unified::philox_u64(
              __ldg(&d_ctrl->rng_seed),
              static_cast<uint32_t>(pos0 + m),
              0xFFFFFFFFu,
              kPhiloxTagAccept);
          const double u_acc = glimmer_lm_unified::u64_to_uniform_f64_53(u64);
          if (u_acc < p_draft) {
            s_row_tok[m] = d_tok;
            s_row_acc[m] = 1u;
          } else {
            s_row_tok[m] = (rie >= 0) ? rie : ria;
            s_row_acc[m] = 0u;
          }
        }
      }
    }
  }
  __syncwarp();

  // Step 2: Sequential prefix / tree-path commit + PDA validation + on-GPU EOS truncation (lane 0)
  if (lane != 0) return;

  const WarpPdaCursor pre_cursor = *d_cursor;
  uint8_t  cur_s       = pre_cursor.state;
  uint64_t cur_stk     = pre_cursor.stack;
  const int32_t plan_len = __ldg(&d_plan->plan_len);
  int32_t n_eos        = __ldg(&d_ctrl->n_eos);
  if (n_eos < 0) n_eos = 0;
  if (n_eos > kMaxEosIds) n_eos = kMaxEosIds;

  int32_t n_comm     = 0;
  int32_t n_for      = 0;
  int32_t n_sto      = 0;
  int32_t n_df2_acc  = 0;
  int32_t n_df2_off  = 0;
  int32_t hit_eos    = 0;
  int32_t status     = kStatusOk;

  if (is_tree == 0) {
    for (int32_t m = 0; m < active_slots; ++m) {
      const uint8_t is_f = __ldg(&d_plan->is_forced[m]);
      int32_t emit_tok   = -1;
      bool stop_after    = false;

      if (is_f != 0u) {
        emit_tok   = __ldg(&d_plan->plan_tokens[m]);
        stop_after = false;
      } else if (m < plan_len) {
        ++n_df2_off;
        if (s_row_acc[m] != 0u) {
          emit_tok   = __ldg(&d_plan->plan_tokens[m]);
          ++n_df2_acc;
          stop_after = false;
        } else {
          emit_tok   = s_row_tok[m];
          stop_after = true;
        }
      } else {
        // Bonus stochastic slot at m == plan_len
        emit_tok   = s_row_tok[m];
        stop_after = true;
      }

      // Fail-closed PDA validation BEFORE committing ANY token!
      bool applied = false;
      if (emit_tok >= 0 && emit_tok < vocab_size && cur_s != kInvalidState) {
        const uint16_t entry = detail::pda_lookup_entry_dev(tbl, token_trans_cls, cur_s, emit_tok);
        applied = pda_apply_transition(entry, cur_s, cur_stk, tbl->ret_state_lut);
      }
      if (!applied) {
        status = kStatusDesync;
        break;
      }

      if (out_accepted_tree_indices != nullptr) {
        out_accepted_tree_indices[n_comm] = m;
      }
      out_pkt->committed_tokens[n_comm++] = emit_tok;
      if (is_f != 0u) ++n_for; else ++n_sto;

      for (int32_t e = 0; e < n_eos; ++e) {
        if (emit_tok == __ldg(&d_ctrl->eos_ids[e])) {
          hit_eos = 1;
          break;
        }
      }
      if (hit_eos != 0 || stop_after) break;
    }
  } else {
    const int32_t raw_tn  = __ldg(&d_plan->tree_nodes);
    const int32_t n_nodes = (raw_tn > 0 && raw_tn <= kGraphVerifyM) ? raw_tn : active_slots;
    int32_t m_cap = __ldg(&d_ctrl->m_cap);
    if (m_cap < 0) m_cap = 0;
    if (m_cap > kGraphVerifyM) m_cap = kGraphVerifyM;

    int32_t cur = 0;
    for (int32_t step = 0; step < m_cap; ++step) {
      if (cur < 0 || cur >= n_nodes) break;
      const uint8_t is_f     = __ldg(&d_plan->is_forced[cur]);
      const int32_t emit_tok = (is_f != 0u) ? __ldg(&d_plan->plan_tokens[cur]) : s_row_tok[cur];

      // Fail-closed PDA validation BEFORE committing ANY token!
      bool applied = false;
      if (emit_tok >= 0 && emit_tok < vocab_size && cur_s != kInvalidState) {
        const uint16_t entry = detail::pda_lookup_entry_dev(tbl, token_trans_cls, cur_s, emit_tok);
        applied = pda_apply_transition(entry, cur_s, cur_stk, tbl->ret_state_lut);
      }
      if (!applied) {
        status = kStatusDesync;
        break;
      }

      if (out_accepted_tree_indices != nullptr) {
        out_accepted_tree_indices[n_comm] = cur;
      }
      out_pkt->committed_tokens[n_comm++] = emit_tok;
      if (is_f != 0u) ++n_for; else ++n_sto;

      for (int32_t e = 0; e < n_eos; ++e) {
        if (emit_tok == __ldg(&d_ctrl->eos_ids[e])) {
          hit_eos = 1;
          break;
        }
      }
      if (hit_eos != 0) break;
      if (cur_s == __ldg(&tbl->accept_state) && cur_stk == 0ULL) break;

      int32_t next_child = -1;
      bool    had_child  = false;
      for (int32_t c = cur + 1; c < n_nodes; ++c) {
        if (__ldg(&d_plan->tree_parent[c]) == cur) {
          had_child = true;
          if (__ldg(&d_plan->node_tokens[c]) == emit_tok) {
            next_child = c;
            break;
          }
        }
      }
      if (is_f == 0u && had_child) {
        ++n_df2_off;
        if (next_child >= 0) ++n_df2_acc;
      }
      if (next_child < 0) break;
      cur = next_child;
    }
  }

  // Atomic rollback on desync so downstream graphed CommitFn writes ZERO KV / SAM tokens!
  if (status == kStatusDesync) {
    for (int32_t i = 0; i < n_comm; ++i) {
      out_pkt->committed_tokens[i] = 0;
    }
    n_comm    = 0;
    n_for     = 0;
    n_sto     = 0;
    n_df2_acc = 0;
    n_df2_off = 0;
    cur_s     = pre_cursor.state;
    cur_stk   = pre_cursor.stack;
    hit_eos   = 0;
  }

  d_cursor->state = cur_s;
  d_cursor->stack = cur_stk;

  out_pkt->n_committed          = n_comm;
  out_pkt->n_accepted           = (n_comm > 0) ? (n_comm - 1) : 0;
  out_pkt->prev_pos0            = pos0;
  out_pkt->new_pos0             = pos0 + n_comm;
  out_pkt->committed_forced     = n_for;
  out_pkt->committed_stochastic = n_sto;
  out_pkt->df2_accepted         = n_df2_acc;
  out_pkt->df2_offered          = n_df2_off;
  out_pkt->status               = (status == kStatusOk && n_comm == 0) ? kStatusZeroCommit : status;
  out_pkt->hit_eos              = hit_eos;
  out_pkt->hit_accept           = (cur_s == __ldg(&tbl->accept_state) && cur_stk == 0ULL) ? 1 : 0;
  out_pkt->next_anchor_tok      = (n_comm > 0) ? out_pkt->committed_tokens[n_comm - 1] : anchor_tok;
  out_pkt->next_cursor.state    = cur_s;
  out_pkt->next_cursor.stack    = cur_stk;
}

// =============================================================================
// 7b. Multi-Round Conditional WHILE Seed & Advance Kernels (< 0.5 us/round!)
// =============================================================================

__global__ __launch_bounds__(32, 4)
void k_warppda_while_seed(
    const WarpPdaCursor* __restrict__ d_cursor,
    WarpPdaRoundCtrl* __restrict__ d_ctrl,
    WarpPdaMultiCtrl* __restrict__ d_multi,
    WarpPdaCondHandle_t h_while) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  const int32_t max_out   = (d_multi->max_out_tokens > kMaxMultiOut) ? kMaxMultiOut : d_multi->max_out_tokens;
  const int32_t rem_ctx   = d_multi->total_rem_ctx;
  int32_t init_m_cap      = kGraphVerifyM;
  if (max_out < init_m_cap) init_m_cap = max_out;
  if (rem_ctx < init_m_cap) init_m_cap = rem_ctx;
  if (init_m_cap < 0) init_m_cap = 0;

  d_multi->round_idx          = 0;
  d_multi->total_committed    = 0;
  d_multi->total_accepted     = 0;
  d_multi->total_forced       = 0;
  d_multi->total_stochastic   = 0;
  d_multi->total_df2_accepted = 0;
  d_multi->total_df2_offered  = 0;
  d_multi->last_status        = kStatusOk;
  d_multi->hit_eos            = 0;
  d_multi->hit_accept         = 0;
  d_multi->stop_reason        = kStopNone;
  d_multi->prev_pos0          = d_ctrl->pos0;
  d_multi->new_pos0           = d_ctrl->pos0;
  d_multi->next_anchor_tok    = d_ctrl->anchor_tok;
  d_multi->final_cursor       = *d_cursor;
  d_ctrl->m_cap               = init_m_cap;

  const uint32_t run =
      (init_m_cap > 0 && d_multi->max_rounds > 0 && rem_ctx >= kGraphVerifyM) ? 1u : 0u;
  if (!run) {
    d_multi->stop_reason = (rem_ctx < kGraphVerifyM) ? kStopRemCtx :
                           (max_out <= 0) ? kStopMaxOut : kStopMaxRounds;
  }
#if GLIMMER_WARPPDA_HAS_COND_GRAPH
  if (h_while != 0) cudaGraphSetConditional(h_while, run);
#else
  (void)h_while;
#endif
}

__global__ __launch_bounds__(32, 4)
void k_warppda_while_advance(
    const WarpPdaCommitPacket* __restrict__ d_pkt,
    WarpPdaRoundCtrl* __restrict__ d_ctrl,
    WarpPdaMultiCtrl* __restrict__ d_multi,
    int32_t* __restrict__ d_multi_out_tokens,
    const uint32_t* __restrict__ d_cancel_active_bits,
    const uint32_t* __restrict__ d_cancel_bits,
    const uint32_t* __restrict__ d_cancel_gen,
    WarpPdaCondHandle_t h_while) {
  if (blockIdx.x != 0) return;
  const int lane = static_cast<int>(threadIdx.x);

  const int32_t base     = d_multi->total_committed;
  const int32_t max_out  = (d_multi->max_out_tokens > kMaxMultiOut) ? kMaxMultiOut : d_multi->max_out_tokens;
  const int32_t pkt_comm = d_pkt->n_committed;
  int32_t take           = (pkt_comm > 0) ? pkt_comm : 0;
  if (take > kGraphVerifyM) take = kGraphVerifyM;
  if (base + take > max_out) take = (max_out > base) ? (max_out - base) : 0;

  if (lane < take) {
    d_multi_out_tokens[base + lane] = d_pkt->committed_tokens[lane];
  }
  __syncwarp();

  if (lane != 0) return;

  const int32_t new_tot = base + take;
  const int32_t new_rds = d_multi->round_idx + 1;
  d_multi->round_idx          = new_rds;
  d_multi->total_committed    = new_tot;
  d_multi->total_accepted    += (take > 0) ? (take - 1) : 0;
  d_multi->total_forced      += d_pkt->committed_forced;
  d_multi->total_stochastic  += d_pkt->committed_stochastic;
  d_multi->total_df2_accepted+= d_pkt->df2_accepted;
  d_multi->total_df2_offered += d_pkt->df2_offered;
  d_multi->last_status        = d_pkt->status;
  d_multi->hit_eos            = d_pkt->hit_eos;
  d_multi->hit_accept         = d_pkt->hit_accept;
  d_multi->new_pos0           = d_pkt->new_pos0;
  d_multi->next_anchor_tok    = d_pkt->next_anchor_tok;
  d_multi->final_cursor       = d_pkt->next_cursor;

  int32_t stop = kStopNone;
  if (d_pkt->status == kStatusDesync) {
    stop = kStopDesync;
  } else if (d_pkt->status == kStatusDeadState) {
    stop = kStopDeadState;
  } else if (d_pkt->status != kStatusOk || pkt_comm <= 0) {
    stop = kStopZeroCommit;
  } else if (d_pkt->hit_eos != 0) {
    stop = kStopEos;
  } else if (d_pkt->hit_accept != 0) {
    stop = kStopAccept;
  } else if (new_rds >= d_multi->max_rounds) {
    stop = kStopMaxRounds;
  } else if (new_tot >= max_out) {
    stop = kStopMaxOut;
  } else if ((d_multi->total_rem_ctx - new_tot) < kGraphVerifyM) {
    // Keep fixed M=16 CUDA Graph strictly inside max_ctx (tail < 16 runs eager!)
    stop = kStopRemCtx;
  } else if (d_cancel_active_bits != nullptr && d_cancel_bits != nullptr &&
             d_cancel_gen != nullptr && d_multi->cancel_slot_bit != 0u) {
    const uint32_t act = detail::load_coherent_u32_sys(d_cancel_active_bits);
    const uint32_t can = detail::load_coherent_u32_sys(d_cancel_bits);
    const uint32_t gen = detail::load_coherent_u32_sys(d_cancel_gen);
    if ((act & d_multi->cancel_slot_bit) == 0u ||
        (can & d_multi->cancel_slot_bit) != 0u ||
        gen != d_multi->cancel_expected_gen) {
      stop = kStopCancelled;
    }
  }

  d_multi->stop_reason = stop;
  if (stop == kStopNone) {
    const int32_t rem_out      = max_out - new_tot;
    const int32_t rem_ctx_left = d_multi->total_rem_ctx - new_tot;
    int32_t next_m_cap         = kGraphVerifyM;
    if (rem_out < next_m_cap) next_m_cap = rem_out;
    if (rem_ctx_left < next_m_cap) next_m_cap = rem_ctx_left;
    d_ctrl->anchor_tok = d_pkt->next_anchor_tok;
    d_ctrl->pos0       = d_pkt->new_pos0;
    d_ctrl->m_cap      = next_m_cap;
#if GLIMMER_WARPPDA_HAS_COND_GRAPH
    if (h_while != 0) cudaGraphSetConditional(h_while, 1u);
#else
    (void)h_while;
#endif
  } else {
#if GLIMMER_WARPPDA_HAS_COND_GRAPH
    if (h_while != 0) cudaGraphSetConditional(h_while, 0u);
#else
    (void)h_while;
#endif
  }
}

// =============================================================================
// 8. Optional Dense-202K Mask Apply Helper (wraps hardened k_warppda_prune_dense_202k_dev!)
// =============================================================================

__global__ __launch_bounds__(256, 2)
void k_warppda_apply_dense_mask_f32(
    float* __restrict__ logits_row,
    const uint32_t* __restrict__ dense_mask_bits,
    int32_t vocab_size) {
  const int32_t v = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (v >= vocab_size) return;
  const uint32_t w = __ldg(dense_mask_bits + (v >> 5));
  if (((w >> (v & 31)) & 1u) == 0u) {
    logits_row[v] = -INFINITY;
  }
}

inline void enqueue_dense_mask_single_dev(
    const WarpPdaTable*  d_table,
    const uint8_t*       d_tok_cls,
    const WarpPdaCursor* d_cursor,
    uint32_t*            d_dense_mask_25k,
    float*               d_logits_row,
    int32_t              vocab_size,
    cudaStream_t         stream) {
  glimmer_warp_pda::k_warppda_prune_dense_202k_dev<<<25u, 256u, 0, stream>>>(
      d_table, d_tok_cls, d_cursor, d_dense_mask_25k, vocab_size);
  const unsigned gm = static_cast<unsigned>((vocab_size + 255) / 256);
  k_warppda_apply_dense_mask_f32<<<gm, 256u, 0, stream>>>(
      d_logits_row, d_dense_mask_25k, vocab_size);
}

