// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Domain 3: qwen_moe.cu — Router softmax/Top-K, singleton tail pruning,
// hybrid CPU+GPU reduction, launch_shexp_batch, launch_w3_moe_layer,
// enqueue_strata_tiered_moe_layer, and routed MoE forward dispatch.
// Original strata_qwen38_flash.cu ranges:
//   L6361-L6908, L8105-L8137, L12496-L13344, L14861-L15514, L21774-L23500.

#ifdef QWEN_FLASH_SEC_MOE_KERNELS
#ifdef STRATA_GPU
// V9.4+Q4 ULTRA-FAST 256/512-Thread (1 exp/thr) SMEM Zero-Spill Top-K Router!
template <int N_THR = 512>
__global__ __launch_bounds__(N_THR)
void k_moe_router_softmax_topk_batch(
    const float* __restrict__ logits,    // [M, n_experts]
    int32_t* __restrict__ sel_ids,       // [M, K]
    float* __restrict__ sel_weights,     // [M, K]
    int32_t n_experts, int32_t K,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    const int32_t* __restrict__ d_tok_bi = nullptr,
    float prune_mass_thresh = 0.0f,
    int32_t prune_min_k = 1,
    int32_t prune_max_k = 0,
    int32_t* __restrict__ out_cand_ids = nullptr,   // Wave V14: [M, cand_C] for k_moe_union_cap_parseval
    float*   __restrict__ out_cand_p   = nullptr,   // Wave V14: [M, cand_C] raw softmax probs
    float*   __restrict__ out_top10_sum = nullptr,  // Wave V14: [M] exact sum of top-K raw softmax probs
    int32_t  cand_C = 20,
    uint32_t* __restrict__ d_grp_coop_cnt = nullptr,// [PR-QWEN4-M8-WAVE2] optional fused M=2..8 grouping rendezvous
    int32_t*  __restrict__ out_n_unique   = nullptr,
    int32_t*  __restrict__ grp_eid        = nullptr,
    int32_t*  __restrict__ grp_off        = nullptr,
    int32_t*  __restrict__ grp_cnt        = nullptr,
    int32_t*  __restrict__ sorted_entry   = nullptr,
    int32_t                grp_max_tile   = 8) {
  const int m = blockIdx.x;
  const float* lm = logits + static_cast<size_t>(m) * n_experts;
  int32_t* sm_ids = sel_ids + static_cast<size_t>(m) * K;
  float* sm_w = sel_weights + static_cast<size_t>(m) * K;

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;

#ifndef STRATA_HIP_AMD
  __shared__ uint32_t s_gcnt[512];
  __shared__ int32_t  s_goff[512];
  __shared__ int32_t  s_sel[64];
  __shared__ int32_t  s_b0[64];
  __shared__ int32_t  s_b1[64];
  __shared__ int32_t  s_b2[64];

  auto maybe_run_fused_group_epilogue = [&]() {
    if (d_grp_coop_cnt == nullptr || out_n_unique == nullptr ||
        grp_eid == nullptr || grp_off == nullptr || grp_cnt == nullptr ||
        sorted_entry == nullptr) {
      return;
    }
    const int total_entries = static_cast<int>(gridDim.x) * K;
    if (total_entries <= 0 || total_entries > 64 || n_experts > 512 ||
        (grp_max_tile != 0 && grp_max_tile < static_cast<int>(gridDim.x))) {
      return;
    }
    __syncwarp();
    int is_last_grp = 0;
    if (lane == 0) {
      const uint32_t prev = p4_atomic_add_acq_rel_u32(d_grp_coop_cnt);
      is_last_grp = (prev == static_cast<uint32_t>(gridDim.x - 1)) ? 1 : 0;
      if (is_last_grp) atomicExch(d_grp_coop_cnt, 0u);
    }
    is_last_grp = __shfl_sync(0xFFFFFFFFu, is_last_grp, 0);
    if (!is_last_grp) return;

    const bool bucket_desc = (grp_max_tile > 0 && total_entries <= 512);
    const uint32_t lt_mask = (1u << lane) - 1u;
    for (int e = lane; e < n_experts; e += 32) s_gcnt[e] = 0u;
    __syncwarp();
    for (int i = lane; i < total_entries; i += 32) {
      const int32_t e = p4_ld_cg_i32(sel_ids + i);
      s_sel[i] = e;
      if (e >= 0 && e < n_experts) atomicAdd(&s_gcnt[e], 1u);
    }
    __syncwarp();
    int run_t0 = 0, run_t1 = 0, run_t2 = 0;
    for (int base = 0; base < n_experts; base += 32) {
      const int e = base + lane;
      const uint32_t c = (e < n_experts) ? s_gcnt[e] : 0u;
      const bool p0 = bucket_desc ? (c >= 5u) : (c > 0u);
      const bool p1 = bucket_desc && (c >= 2u && c <= 4u);
      const bool p2 = bucket_desc && (c == 1u);
      const uint32_t m0 = __ballot_sync(0xFFFFFFFFu, p0);
      const uint32_t m1 = __ballot_sync(0xFFFFFFFFu, p1);
      const uint32_t m2 = __ballot_sync(0xFFFFFFFFu, p2);
      if (p0) s_b0[run_t0 + __popc(m0 & lt_mask)] = e;
      if (p1) s_b1[run_t1 + __popc(m1 & lt_mask)] = e;
      if (p2) s_b2[run_t2 + __popc(m2 & lt_mask)] = e;
      run_t0 += __popc(m0);
      run_t1 += __popc(m1);
      run_t2 += __popc(m2);
    }
    __syncwarp();
    const int nu = run_t0 + run_t1 + run_t2;
    if (lane == 0) *out_n_unique = nu;
    int run_off = 0;
    for (int gbase = 0; gbase < nu; gbase += 32) {
      const int g = gbase + lane;
      int32_t e = -1;
      int32_t c = 0;
      if (g < nu) {
        if (g < run_t0)               e = s_b0[g];
        else if (g < run_t0 + run_t1) e = s_b1[g - run_t0];
        else                          e = s_b2[g - run_t0 - run_t1];
        c = static_cast<int32_t>(s_gcnt[e]);
      }
      int incl = c;
      #pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const int oc = __shfl_up_sync(0xFFFFFFFFu, incl, off);
        if (lane >= off) incl += oc;
      }
      if (g < nu) {
        const int exc = run_off + incl - c;
        grp_eid[g] = e;
        grp_off[g] = exc;
        grp_cnt[g] = c;
        s_goff[e] = exc;
      }
      run_off += __shfl_sync(0xFFFFFFFFu, incl, 31);
    }
    __syncwarp();
    for (int i = lane; i < total_entries; i += 32) {
      const int32_t e = s_sel[i];
      if (e >= 0 && e < n_experts) {
        const int pos = atomicAdd(&s_goff[e], 1);
        sorted_entry[pos] = i;
      }
    }
    for (int i = run_off + lane; i < total_entries; i += 32) {
      sorted_entry[i] = -1;
    }
  };
#endif

  if (d_tok_bi && d_tok_bi[m] < 0) {
    if (tid == 0) {
      for (int k = 0; k < K; ++k) {
        sm_ids[k] = -1;
        sm_w[k] = 0.0f;
      }
    }
    if (out_cand_ids && out_cand_p && tid < cand_C) {
      out_cand_ids[static_cast<size_t>(m) * cand_C + tid] = -1;
      out_cand_p[static_cast<size_t>(m) * cand_C + tid] = 0.0f;
    }
    if (out_top10_sum && tid == 0) out_top10_sum[m] = 0.0f;
#ifndef STRATA_HIP_AMD
    if (wid == 0) maybe_run_fused_group_epilogue();
#endif
    return;
  }

  constexpr int N_WARPS = N_THR >> 5;
  __shared__ uint64_t s_key[N_THR];
  __shared__ float s_wmax[N_WARPS];
  __shared__ float s_wsum[N_WARPS];
  __shared__ float s_inv_den;
  __shared__ float s_top_w[32];
  __shared__ int32_t s_top_i[32];

  const float lv = (tid < n_experts) ? __ldg(lm + tid) : -1e30f;
  float lmax = lv;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, off));
  }
  if (lane == 0) s_wmax[wid] = lmax;
  __syncthreads();  // Barrier 1: max ready

  float max_l = (lane < N_WARPS) ? s_wmax[lane] : -1e30f;
  #pragma unroll
  for (int off = N_WARPS >> 1; off > 0; off >>= 1) {
    max_l = fmaxf(max_l, __shfl_xor_sync(0xFFFFFFFFu, max_l, off));
  }
  max_l = __shfl_sync(0xFFFFFFFFu, max_l, 0);

  float ex = 0.0f, tl = 0.0f;
  float w = 0.0f;
  if (tid < n_experts) {
    w = eval_exp_neg(is_neutr, tbl, TBL_EXP_ATTN, lv - max_l, &ex, &tl);
  }
  const float wsum = warp_reduce_sum(w);
  if (lane == 0) s_wsum[wid] = wsum;
  __syncthreads();  // Barrier 2: warp sums ready

  if (wid == 0) {
    float ws = (lane < N_WARPS) ? s_wsum[lane] : 0.0f;
    #pragma unroll
    for (int off = N_WARPS >> 1; off > 0; off >>= 1) ws += __shfl_xor_sync(0xFFFFFFFFu, ws, off);
    if (lane == 0) {
      float ex_r = 0.0f, tl_r = 0.0f;
      s_inv_den = is_neutr ? eval_fast_softmax_recip(tbl, ws, n_experts, &ex_r, &tl_r) : (1.0f / ws);
      ex += ex_r;
      tl += tl_r;
    }
  }
  __syncthreads();  // Barrier 3: inv_den ready

  // 8/16-warp parallel 256/512-element bitonic top-K (0 idle warps for E<=256!)
  const float p = (tid < n_experts) ? fmaxf(w * s_inv_den, 0.0f) : 0.0f;
  const uint64_t key = (tid < n_experts)
      ? ((static_cast<uint64_t>(__float_as_uint(p)) << 32) | static_cast<uint64_t>(511 - tid))
      : 0ULL;
  s_key[tid] = key;
  if constexpr (N_THR == 256) w3_bitonic_sort_256_desc(s_key, tid);
  else                        w3_bitonic_sort_512_desc(s_key, tid);

  if (wid == 0) {
    const uint64_t kv = s_key[lane];
    float bv = __uint_as_float(static_cast<uint32_t>(kv >> 32));
    int32_t bi = 511 - static_cast<int32_t>(kv & 511ULL);
    if (kv == 0ULL || bi < 0 || bi >= n_experts) {
      bi = lane % n_experts;
      bv = 0.0f;
    }
    s_top_w[lane] = bv;
    s_top_i[lane] = bi;
    __syncwarp();

    const bool emit_cand = (out_cand_ids != nullptr && out_cand_p != nullptr && cand_C > 0 && cand_C <= 32);
    if (emit_cand) {
      if (lane < cand_C) {
        out_cand_ids[static_cast<size_t>(m) * cand_C + lane] = s_top_i[lane];
        out_cand_p[static_cast<size_t>(m) * cand_C + lane]   = s_top_w[lane];
      }
      if (lane == 0 && out_top10_sum != nullptr) {
        float sum_p = 0.0f;
        for (int k = 0; k < K; ++k) sum_p += s_top_w[k];
        out_top10_sum[m] = sum_p;
      }
    } else if (lane == 0) {
      float sum_p = 0.0f;
      for (int k = 0; k < K; ++k) sum_p += s_top_w[k];
      const float clamped_sum = fmaxf(sum_p, 6.103515625e-5f);
      float inv_sum;
      if (is_neutr) {
        const float rs = eval_rsqrt(1, tbl, clamped_sum, &ex, &tl);
        inv_sum = rs * rs;
      } else {
        inv_sum = 1.0f / clamped_sum;
      }
      int keep = K;
      if (prune_max_k > 0 && prune_max_k < keep) keep = prune_max_k;
      if (prune_mass_thresh > 0.0f && prune_mass_thresh < 1.0f) {
        const int min_k = (prune_min_k >= 1) ? ((prune_min_k < keep) ? prune_min_k : keep) : 1;
        float cum = 0.0f;
        int k_need = keep;
        for (int k = 0; k < keep; ++k) {
          cum += s_top_w[k] * inv_sum;
          if (k + 1 >= min_k && cum >= prune_mass_thresh) {
            k_need = k + 1;
            break;
          }
        }
        keep = k_need;
      }
      if (keep < K) {
        float kept_sum = 0.0f;
        for (int k = 0; k < keep; ++k) kept_sum += s_top_w[k];
        const float clamped_kept = fmaxf(kept_sum, 6.103515625e-5f);
        float inv_kept;
        if (is_neutr) {
          const float rs2 = eval_rsqrt(1, tbl, clamped_kept, &ex, &tl);
          inv_kept = rs2 * rs2;
        } else {
          inv_kept = 1.0f / clamped_kept;
        }
        for (int k = 0; k < keep; ++k) {
          sm_ids[k] = s_top_i[k];
          sm_w[k] = s_top_w[k] * inv_kept;
        }
        for (int k = keep; k < K; ++k) {
          sm_ids[k] = -1;
          sm_w[k] = 0.0f;
        }
      } else {
        for (int k = 0; k < K; ++k) {
          sm_ids[k] = s_top_i[k];
          sm_w[k] = s_top_w[k] * inv_sum;
        }
      }
    }
#ifndef STRATA_HIP_AMD
    if (!emit_cand) {
      maybe_run_fused_group_epilogue();
    }
#endif
  }
  if (is_neutr) warp_record_telemetry(ex, tl, d_ex, d_tl, CH_MOE_ROUTER);
}

#ifndef STRATA_HIP_AMD
// [P4b] CUDA M=1 Fused MoE Router BF16/Planar-P5 GEMV + Softmax + Exact Top-K.
// Matches k_gemm_bf16_w64<1, P5> bit-for-bit and kills the 1-CTA k_moe_router_softmax_topk_batch launch
// (-40/-48 launches/tok on Qwen4/Qwen3.8) via spin-wait-free L2-coherent last-CTA epilogue.
template <bool P5>
__global__ __launch_bounds__(64)
void k_moe_router_gemv_softmax_topk_m1(
    const uint8_t* __restrict__ w_ptr,
    int32_t n_experts, int32_t cols, int32_t row_bytes,
    const float* __restrict__ x,
    float* __restrict__ logits,
    int32_t* __restrict__ sel_ids,
    float* __restrict__ sel_weights,
    int32_t K,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    uint32_t* __restrict__ d_coop_cnt,
    uint8_t p5_per_row = 0u, uint8_t p5_base_exp = 0u,
    float prune_mass_thresh = 0.0f,
    int32_t prune_min_k = 1,
    int32_t prune_max_k = 0) {
  const int r = static_cast<int>(blockIdx.x);
  if (r >= n_experts) return;
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;

  float acc[1];
  if constexpr (P5) {
    partial_bf16_p5_row_bm<1>(w_ptr, n_experts, cols, r, x, tid, 64, acc, p5_per_row, p5_base_exp);
  } else {
    partial_fp32_row_bm<GGML_BF16, 1>(
        w_ptr + static_cast<size_t>(r) * row_bytes, x, cols, tid, 64, acc);
  }

  __shared__ float   s_gemv[2];
  __shared__ float   s_wmax[2];
  __shared__ float   s_wsum[2];
  __shared__ float   s_inv_den;
  __shared__ float   s_wmax_k[2][2];
  __shared__ int32_t s_wi_k[2][2];
  __shared__ float   s_top_w[16];
  __shared__ int32_t s_top_i[16];
  __shared__ int32_t s_is_last;

  const float v_red = warp_reduce_sum(acc[0]);
  if (lane == 0) s_gemv[wid] = v_red;
  __syncthreads();

  if (tid == 0) {
    logits[r] = s_gemv[0] + s_gemv[1];
    const int is_last = (p4_atomic_add_acq_rel_u32(d_coop_cnt) == static_cast<uint32_t>(n_experts - 1)) ? 1 : 0;
    s_is_last = is_last;
    if (is_last) atomicExch(d_coop_cnt, 0u);
  }
  __syncthreads();
  if (!s_is_last) return;

  float lv_reg[8];
  float lmax = -1e30f;
  #pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int e = tid + it * 64;
    if (e < n_experts) {
      const float lv = p4_ld_cg_f32(logits + e);
      lv_reg[it] = lv;
      lmax = fmaxf(lmax, lv);
    } else {
      lv_reg[it] = -1e30f;
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, off));
  }
  if (lane == 0) s_wmax[wid] = lmax;
  __syncthreads();

  const float max_l = fmaxf(s_wmax[0], s_wmax[1]);

  float ex = 0.0f, tl = 0.0f;
  float wsum = 0.0f;
  #pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int e = tid + it * 64;
    if (e < n_experts) {
      const float w = eval_exp_neg(is_neutr, tbl, TBL_EXP_ATTN, lv_reg[it] - max_l, &ex, &tl);
      lv_reg[it] = w;
      wsum += w;
    } else {
      lv_reg[it] = 0.0f;
    }
  }
  wsum = warp_reduce_sum(wsum);
  if (lane == 0) s_wsum[wid] = wsum;
  __syncthreads();

  if (tid == 0) {
    const float ws = s_wsum[0] + s_wsum[1];
    float ex_r = 0.0f, tl_r = 0.0f;
    s_inv_den = is_neutr ? eval_fast_softmax_recip(tbl, ws, n_experts, &ex_r, &tl_r) : (1.0f / ws);
    ex += ex_r;
    tl += tl_r;
  }
  __syncthreads();

  const float inv_den = s_inv_den;
  #pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int e = tid + it * 64;
    if (e < n_experts) {
      lv_reg[it] = fmaxf(lv_reg[it] * inv_den, 0.0f);
    }
  }

  // V6-Flash: 2-warp register-resident exact Top-K (0 B s_p SMEM, half the scans, double-buffered 1 barrier/k!).
  uint32_t used_mask = 0u;
  for (int k = 0; k < K; ++k) {
    float bp = -1.0f;
    int32_t bi = 0;
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int e = tid + (it << 6);
      if (e < n_experts && ((used_mask >> it) & 1u) == 0u) {
        const float vp = lv_reg[it];
        if (vp > bp || (vp == bp && e < bi)) {
          bp = vp;
          bi = e;
        }
      }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float op = __shfl_xor_sync(0xFFFFFFFFu, bp, off);
      const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
      if (op > bp || (op == bp && oi < bi)) {
        bp = op;
        bi = oi;
      }
    }
    const int buf = k & 1;
    if (lane == 0) {
      s_wmax_k[buf][wid] = bp;
      s_wi_k[buf][wid] = bi;
    }
    __syncthreads();
    float wp = s_wmax_k[buf][0];
    int32_t wi = s_wi_k[buf][0];
    const float w1p = s_wmax_k[buf][1];
    const int32_t w1i = s_wi_k[buf][1];
    if (w1p > wp || (w1p == wp && w1i < wi)) {
      wp = w1p;
      wi = w1i;
    }
    if (tid == (wi & 63)) used_mask |= (1u << (wi >> 6));
    if (tid == 0) {
      s_top_w[k] = wp;
      s_top_i[k] = wi;
    }
  }
  if (tid == 0) {
    float sum_p = 0.0f;
    for (int k = 0; k < K; ++k) sum_p += s_top_w[k];
    const float clamped_sum = fmaxf(sum_p, 6.103515625e-5f);
    float inv_sum;
    if (is_neutr) {
      const float rs = eval_rsqrt(1, tbl, clamped_sum, &ex, &tl);
      inv_sum = rs * rs;
    } else {
      inv_sum = 1.0f / clamped_sum;
    }
    int keep = K;
    if (prune_max_k > 0 && prune_max_k < keep) keep = prune_max_k;
    if (prune_mass_thresh > 0.0f && prune_mass_thresh < 1.0f) {
      const int min_k = (prune_min_k >= 1) ? ((prune_min_k < keep) ? prune_min_k : keep) : 1;
      float cum = 0.0f;
      int k_need = keep;
      for (int k = 0; k < keep; ++k) {
        cum += s_top_w[k] * inv_sum;
        if (k + 1 >= min_k && cum >= prune_mass_thresh) {
          k_need = k + 1;
          break;
        }
      }
      keep = k_need;
    }
    if (keep < K) {
      float kept_sum = 0.0f;
      for (int k = 0; k < keep; ++k) kept_sum += s_top_w[k];
      const float clamped_kept = fmaxf(kept_sum, 6.103515625e-5f);
      float inv_kept;
      if (is_neutr) {
        const float rs2 = eval_rsqrt(1, tbl, clamped_kept, &ex, &tl);
        inv_kept = rs2 * rs2;
      } else {
        inv_kept = 1.0f / clamped_kept;
      }
      for (int k = 0; k < keep; ++k) {
        sel_ids[k] = s_top_i[k];
        sel_weights[k] = s_top_w[k] * inv_kept;
      }
      for (int k = keep; k < K; ++k) {
        sel_ids[k] = -1;
        sel_weights[k] = 0.0f;
      }
    } else {
      for (int k = 0; k < K; ++k) {
        sel_ids[k] = s_top_i[k];
        sel_weights[k] = s_top_w[k] * inv_sum;
      }
    }
  }
  if (is_neutr) warp_record_telemetry(ex, tl, d_ex, d_tl, CH_MOE_ROUTER);
}

// =============================================================================
// Fix #4B Local CUDA Helpers & Kernels (zero header edits, 0.0 KL, CUDA-graph safe)
// =============================================================================
static inline bool strata_no_hc_fast_bf16() {
  static const bool off = (getenv("STRATA_NO_HC_FAST_BF16") && atoi(getenv("STRATA_NO_HC_FAST_BF16")) != 0);
  return off;
}
static inline bool strata_no_gdn_conv_l2_fuse() {
  static const bool off = (getenv("STRATA_NO_GDN_CONV_L2_FUSE") && atoi(getenv("STRATA_NO_GDN_CONV_L2_FUSE")) != 0);
  return off;
}
static inline bool strata_no_router_fuse_small() {
  static const bool off = (getenv("STRATA_NO_ROUTER_FUSE_SMALL") && atoi(getenv("STRATA_NO_ROUTER_FUSE_SMALL")) != 0);
  return off;
}
static inline bool strata_gdn_fuse_norm_gate() {
  static const bool on = []() {
    const char* ev = getenv("STRATA_GDN_FUSE_NORM_GATE");
    if (ev && ev[0]) return atoi(ev) != 0;
    return false;
  }();
  return on;
}
static inline bool strata_router_fuse_batch() {
  static const bool on = (getenv("STRATA_ROUTER_FUSE_BATCH") && atoi(getenv("STRATA_ROUTER_FUSE_BATCH")) != 0);
  return on;
}
static inline int32_t strata_router_small_blk() {
  static const int32_t blk = []() {
    const char* ev = getenv("STRATA_ROUTER_BLK");
    if (ev && ev[0]) {
      const int v = atoi(ev);
      if (v == 64 || v == 128 || v == 256) return v;
    }
    return 128;
  }();
  return blk;
}
static inline bool strata_fused_combine_enabled() {
  static const bool on = []() {
    if (getenv("STRATA_NO_FUSED_COMBINE") && atoi(getenv("STRATA_NO_FUSED_COMBINE")) != 0) return false;
    const char* ev = getenv("STRATA_FUSED_COMBINE");
    return (ev && ev[0] && atoi(ev) != 0);
  }();
  return on;
}
static inline int32_t strata_wide_hc_split() {
  static const int32_t sp = []() {
    const char* ev = getenv("STRATA_WIDE_HC_SPLIT");
    if (ev && ev[0]) {
      const int v = atoi(ev);
      if (v == 2 || v == 4 || v == 8) return v;
    }
    return 4;
  }();
  return sp;
}

__device__ __forceinline__ uint32_t strata_ld_ef_u32(const void* p, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  uint32_t v;
  asm("ld.global.nc.L1::evict_first.L2::cache_hint.L2::256B.u32 %0, [%1], %2;"
      : "=r"(v) : "l"(p), "l"(pol));
  return v;
#else
  (void)pol;
  return __ldg(reinterpret_cast<const uint32_t*>(p));
#endif
}

template <int BM, int NTHR>
__device__ __forceinline__ void partial_bf16_p5_row_bm_ef_range(
    const uint8_t* __restrict__ w_ptr, int32_t rows, int32_t cols, int32_t r,
    const float* __restrict__ x_f32, int32_t m_cnt,
    int32_t b8_beg, int32_t b8_end,
    int32_t tid, float* acc, uint32_t (*s_e5)[40],
    uint8_t per_row, uint8_t base_exp, uint64_t ef_pol) {
  #pragma unroll
  for (int m = 0; m < BM; ++m) acc[m] = 0.0f;
  const uint32_t be = per_row
      ? static_cast<uint32_t>(__ldg(w_ptr + bf16_p5_row_be_off(rows, cols) + r))
      : static_cast<uint32_t>(base_exp);
  const uint2* sm_u2 = reinterpret_cast<const uint2*>(w_ptr + static_cast<size_t>(r) * cols);
  const uint8_t* e5_row = w_ptr + bf16_p5_e5_plane_off(rows, cols)
                        + static_cast<size_t>(r) * bf16_p5_e5_row_bytes(cols);
  const float4* x4 = reinterpret_cast<const float4*>(x_f32);
  const int cols4 = cols >> 2;
  const uintptr_t e5_addr = reinterpret_cast<uintptr_t>(e5_row);
  const bool e5_aligned8 = ((cols & 63) == 0) && ((e5_addr & 7u) == 0u);
  const bool e5_aligned4 = ((cols & 31) == 0) && ((e5_addr & 3u) == 0u);
  (void)s_e5;

  for (int b8 = b8_beg + tid; b8 < b8_end; b8 += NTHR) {
    uint32_t lo32 = 0u, hi8 = 0u;
    bf16_p5_load_e5_g8_ef(e5_row, b8, e5_aligned8, e5_aligned4, ef_pol, lo32, hi8);
    const uint2 sm8 = ld_global_evict_first_u2(sm_u2 + b8, ef_pol);
    const uint4 wv = bf16_p5_unpack8_u4(sm8, lo32, hi8, be);
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
    const int i4 = b8 << 1;
    if (m_cnt == BM) {
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        const size_t base4 = static_cast<size_t>(m) * cols4 + i4;
        const float4 a0 = __ldg(x4 + base4 + 0);
        const float4 a1 = __ldg(x4 + base4 + 1);
        float d = f0.x * a0.x;
        d = fmaf(f0.y, a0.y, d);
        d = fmaf(f1.x, a0.z, d);
        d = fmaf(f1.y, a0.w, d);
        d = fmaf(f2.x, a1.x, d);
        d = fmaf(f2.y, a1.y, d);
        d = fmaf(f3.x, a1.z, d);
        d = fmaf(f3.y, a1.w, d);
        acc[m] += d;
      }
    } else {
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (m < m_cnt) {
          const size_t base4 = static_cast<size_t>(m) * cols4 + i4;
          const float4 a0 = __ldg(x4 + base4 + 0);
          const float4 a1 = __ldg(x4 + base4 + 1);
          float d = f0.x * a0.x;
          d = fmaf(f0.y, a0.y, d);
          d = fmaf(f1.x, a0.z, d);
          d = fmaf(f1.y, a0.w, d);
          d = fmaf(f2.x, a1.x, d);
          d = fmaf(f2.y, a1.y, d);
          d = fmaf(f3.x, a1.z, d);
          d = fmaf(f3.y, a1.w, d);
          acc[m] += d;
        }
      }
    }
  }
}

template <int BM>
__device__ __forceinline__ void partial_bf16_row_bm_ef_range(
    const uint8_t* __restrict__ row_ptr, int32_t cols,
    const float* __restrict__ x_f32, int32_t m_cnt,
    int32_t b8_beg, int32_t b8_end,
    int32_t tid, int32_t nthr, float* acc, uint64_t ef_pol) {
  #pragma unroll
  for (int m = 0; m < BM; ++m) acc[m] = 0.0f;
  const uint4* w8 = reinterpret_cast<const uint4*>(row_ptr);
  const float4* x4 = reinterpret_cast<const float4*>(x_f32);
  const int cols4 = cols >> 2;
  const int i0 = b8_beg + tid;
  if (i0 < b8_end) {
    uint4 wv = ld_global_evict_first_u4(w8 + i0, ef_pol);
    #pragma unroll 1
    for (int i = i0; i < b8_end; i += nthr) {
      uint4 wn;
      if (i + nthr < b8_end) wn = ld_global_evict_first_u4(w8 + i + nthr, ef_pol);
      const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
      const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
      const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
      const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
      const int i4 = i << 1;
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (m < m_cnt) {
          const size_t base4 = static_cast<size_t>(m) * cols4 + i4;
          const float4 a0 = __ldg(x4 + base4 + 0);
          float d = f0.x * a0.x;
          d = fmaf(f0.y, a0.y, d);
          d = fmaf(f1.x, a0.z, d);
          d = fmaf(f1.y, a0.w, d);
          const float4 a1 = __ldg(x4 + base4 + 1);
          d = fmaf(f2.x, a1.x, d);
          d = fmaf(f2.y, a1.y, d);
          d = fmaf(f3.x, a1.z, d);
          d = fmaf(f3.y, a1.w, d);
          acc[m] += d;
        }
      }
      wv = wn;
    }
  }
}

// Fix #4B: Case A Split-K BF16/Planar-P5 HC_DOWN + HC_INJECT + Fused Last-CTA Reduce/SiLU (0.0 KL).
// Grid: dim3(HC_LR + inj_rows, SK), Block: 256. Last CTA resets d_coop_cnt to 0u before returning (CUDA-graph safe).
template <int BM, int HC_LR, int SK, bool P5>
__global__ __launch_bounds__(256)
void k_hc_down_inject_silu_bf16_sk(
    const uint8_t* __restrict__ w_down_ptr, int32_t down_rb,
    const uint8_t* __restrict__ w_inj_ptr, int32_t inj_qtype, int32_t inj_rows, int32_t inj_rb,
    int32_t cols, const float* __restrict__ x_f32,
    int32_t m_off, int32_t m_cnt,
    float* __restrict__ y_lo_sk, float* __restrict__ y_inj_sk,
    float* __restrict__ y_lo, float* __restrict__ y_inj, float inv_hc,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    uint32_t* __restrict__ d_coop_cnt,
    uint8_t p5_per_row = 0u, uint8_t p5_base_exp = 0u) {
  const int gr = static_cast<int>(blockIdx.x);
  const int sk_id = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const bool has_inj = (w_inj_ptr != nullptr && inj_rows > 0 && y_inj != nullptr && y_inj_sk != nullptr);
  if (gr >= HC_LR + (has_inj ? inj_rows : 0)) return;
  strata_pdl_wait();
  const bool is_down = (gr < HC_LR);
  const int n8 = cols >> 3;
  const int chunk8 = (n8 + SK - 1) / SK;
  const int b8_beg = sk_id * chunk8;
  const int b8_end = min(n8, b8_beg + chunk8);
  const uint64_t ef_pol = strata_l2_evict_first_policy();
  const float* x_base = x_f32 + static_cast<size_t>(m_off) * cols;

  __shared__ float s_red[BM][8];
  __shared__ int32_t s_is_last;

  float acc[BM];
  #pragma unroll
  for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

  if constexpr (!P5) {
    if (is_down || inj_qtype == GGML_BF16) {
      const uint8_t* rp = is_down
          ? (w_down_ptr + static_cast<size_t>(gr) * down_rb)
          : (w_inj_ptr + static_cast<size_t>(gr - HC_LR) * inj_rb);
      partial_bf16_row_bm_ef_range<BM>(rp, cols, x_base, m_cnt, b8_beg, b8_end, tid, 256, acc, ef_pol);
    } else {
      const int lr = gr - HC_LR;
      const float4* wf4 = reinterpret_cast<const float4*>(w_inj_ptr + static_cast<size_t>(lr) * inj_rb);
      const float4* xf4 = reinterpret_cast<const float4*>(x_base);
      const int cols4 = cols >> 2;
      const int i4_beg = b8_beg << 1;
      const int i4_end = b8_end << 1;
      for (int i4 = i4_beg + tid; i4 < i4_end; i4 += 256) {
        const float4 wv = __ldg(wf4 + i4);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          if (m < m_cnt) {
            const float4 xv = __ldg(xf4 + static_cast<size_t>(m) * cols4 + i4);
            acc[m] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[m]))));
          }
        }
      }
    }
  } else {
    if (is_down) {
      partial_bf16_p5_row_bm_ef_range<BM, 256>(
          w_down_ptr, HC_LR, cols, gr, x_base, m_cnt, b8_beg, b8_end,
          tid, acc, nullptr, p5_per_row, p5_base_exp, ef_pol);
    } else {
      const int lr = gr - HC_LR;
      const uint8_t* irp = w_inj_ptr + static_cast<size_t>(lr) * inj_rb;
      if (inj_qtype == GGML_BF16) {
        partial_bf16_row_bm_ef_range<BM>(irp, cols, x_base, m_cnt, b8_beg, b8_end, tid, 256, acc, ef_pol);
      } else {
        const float4* wf4 = reinterpret_cast<const float4*>(irp);
        const float4* xf4 = reinterpret_cast<const float4*>(x_base);
        const int cols4 = cols >> 2;
        const int i4_beg = b8_beg << 1;
        const int i4_end = b8_end << 1;
        for (int i4 = i4_beg + tid; i4 < i4_end; i4 += 256) {
          const float4 wv = __ldg(wf4 + i4);
          #pragma unroll
          for (int m = 0; m < BM; ++m) {
            if (m < m_cnt) {
              const float4 xv = __ldg(xf4 + static_cast<size_t>(m) * cols4 + i4);
              acc[m] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[m]))));
            }
          }
        }
      }
    }
  }

  #pragma unroll
  for (int m = 0; m < BM; ++m) {
    const float v = warp_reduce_sum(acc[m]);
    if (lane == 0) s_red[m][wid] = v;
  }
  __syncthreads();

  const int n_lo = m_cnt * HC_LR;
  const int n_inj = has_inj ? (m_cnt * inj_rows) : 0;
  if (tid < m_cnt) {
    const float tot = (s_red[tid][0] + s_red[tid][1] + s_red[tid][2] + s_red[tid][3] +
                       s_red[tid][4] + s_red[tid][5] + s_red[tid][6] + s_red[tid][7]);
    if (is_down) {
      y_lo_sk[static_cast<size_t>(sk_id) * n_lo + static_cast<size_t>(tid) * HC_LR + gr] = tot;
    } else {
      const int lr = gr - HC_LR;
      y_inj_sk[static_cast<size_t>(sk_id) * n_inj + static_cast<size_t>(tid) * inj_rows + lr] = tot;
    }
  }
  __syncthreads();

  if (tid == 0) {
    const int tot_rows = HC_LR + (has_inj ? inj_rows : 0);
    const uint32_t expected = static_cast<uint32_t>(tot_rows * SK - 1);
    const int is_last = (p4_atomic_add_acq_rel_u32(d_coop_cnt) == expected) ? 1 : 0;
    s_is_last = is_last;
    if (is_last) atomicExch(d_coop_cnt, 0u);
  }
  __syncthreads();
  if (!s_is_last) return;

  const int tot_out = n_lo + n_inj;
  for (int idx = tid; idx < tot_out; idx += 256) {
    if (idx < n_lo) {
      float sum = p4_ld_cg_f32(y_lo_sk + idx);
      #pragma unroll
      for (int k = 1; k < SK; ++k) sum += p4_ld_cg_f32(y_lo_sk + static_cast<size_t>(k) * n_lo + idx);
      float ex = 0.0f, tl = 0.0f;
      const float act = eval_silu(is_neutr, tbl, sum * inv_hc, &ex, &tl);
      if (is_neutr) {
        if (ex != 0.0f) atomicAdd(d_ex + CH_HC_SILU, ex);
        if (tl != 0.0f) atomicAdd(d_tl + CH_HC_SILU, tl);
      }
      y_lo[static_cast<size_t>(m_off) * HC_LR + idx] = act;
    } else {
      const int idx_inj = idx - n_lo;
      float sum = p4_ld_cg_f32(y_inj_sk + idx_inj);
      #pragma unroll
      for (int k = 1; k < SK; ++k) sum += p4_ld_cg_f32(y_inj_sk + static_cast<size_t>(k) * n_inj + idx_inj);
      y_inj[static_cast<size_t>(m_off) * inj_rows + idx_inj] = sum * inv_hc;
    }
  }
}

// Fix #4B: Case A Fast BF16/Planar-P5 HC_UP + Sigmoid + Collapse for HC_LR=16 or 32.
// Grid: dim3((hidden + 15) >> 4), Block: 64 (2 warps, 8 dims x 4 streams per warp).
// Uses wide aligned evict-first loads, PDL wait, optional mixed_h_out (skipping FP32 mixed write when mixed == nullptr).
template <int BM, int HC_LR, bool P5>
__global__ __launch_bounds__(64)
void k_hc_up_gate_collapse_bf16_p5_fast(
    const uint8_t* __restrict__ w_up_ptr, int32_t row_bytes,
    const float* __restrict__ hc_lo_f32, int32_t m_off, int32_t m_cnt,
    const float* __restrict__ xn,
    float* __restrict__ mixed,
    __half* __restrict__ mixed_h,
    int32_t hidden, int32_t hc,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    int32_t w_up_rows = 0, uint8_t p5_per_row = 0u, uint8_t p5_base_exp = 0u) {
  static_assert(HC_LR == 16 || HC_LR == 32, "HC_LR must be 16 or 32");
  alignas(16) __shared__ float s_lo[BM * HC_LR];
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int s_id = lane >> 3;
  const int i_loc = lane & 7;
  const int i = static_cast<int>(blockIdx.x) * 16 + (wid << 3) + i_loc;
  const float inv_hc = 1.0f / static_cast<float>(hc);
  const uint64_t ef_pol = strata_l2_evict_first_policy();

  strata_pdl_wait();
  const int cols4 = HC_LR >> 2;
  const int tot4 = m_cnt * cols4;
  float4* s_lo4 = reinterpret_cast<float4*>(s_lo);
  const float4* g_lo4 = reinterpret_cast<const float4*>(hc_lo_f32 + static_cast<size_t>(m_off) * HC_LR);
  for (int idx = tid; idx < tot4; idx += 64) {
    s_lo4[idx] = __ldg(g_lo4 + idx);
  }
  __syncthreads();

  float p[BM];
  #pragma unroll
  for (int m = 0; m < BM; ++m) p[m] = 0.0f;

  auto dot8_accum = [&](const uint4& wv, int i4) {
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      if (m < m_cnt) {
        const float4 a0 = s_lo4[m * cols4 + i4 + 0];
        const float4 a1 = s_lo4[m * cols4 + i4 + 1];
        float d = f0.x * a0.x;
        d = fmaf(f0.y, a0.y, d);
        d = fmaf(f1.x, a0.z, d);
        d = fmaf(f1.y, a0.w, d);
        d = fmaf(f2.x, a1.x, d);
        d = fmaf(f2.y, a1.y, d);
        d = fmaf(f3.x, a1.z, d);
        d = fmaf(f3.y, a1.w, d);
        p[m] += d;
      }
    }
  };

  if (i < hidden && s_id < hc) {
    const int row = s_id * hidden + i;
    if constexpr (P5) {
      const int32_t tot_r = (w_up_rows > 0) ? w_up_rows : (hc * hidden);
      const uint32_t be = p5_per_row
          ? static_cast<uint32_t>(__ldg(w_up_ptr + bf16_p5_row_be_off(tot_r, HC_LR) + row))
          : static_cast<uint32_t>(p5_base_exp);
      const uint8_t* sm_p = w_up_ptr + static_cast<size_t>(row) * HC_LR;
      const uint8_t* e5_p = w_up_ptr + bf16_p5_e5_plane_off(tot_r, HC_LR)
                          + static_cast<size_t>(row) * bf16_p5_e5_row_bytes(HC_LR);
      if constexpr (HC_LR == 16) {
        const uint4 sm16 = ld_global_evict_first_u4(sm_p, ef_pol);
        const uint16_t* ep16 = reinterpret_cast<const uint16_t*>(e5_p);
        const uint32_t e0 = __ldg(ep16 + 0);
        const uint32_t e1 = __ldg(ep16 + 1);
        const uint32_t e2 = __ldg(ep16 + 2);
        const uint32_t e3 = __ldg(ep16 + 3);
        const uint32_t e4 = __ldg(ep16 + 4);
        const uint4 wv0 = bf16_p5_unpack8_u4(make_uint2(sm16.x, sm16.y),
                                             e0 | (e1 << 16), e2 & 0xFFu, be);
        const uint4 wv1 = bf16_p5_unpack8_u4(make_uint2(sm16.z, sm16.w),
                                             (e2 >> 8) | (e3 << 8) | (e4 << 24), e4 >> 8, be);
        dot8_accum(wv0, 0);
        dot8_accum(wv1, 2);
      } else {
        uint4 sm0, sm1;
        ld_global_evict_first_256b(sm_p, sm0, sm1);
        const uint32_t* ep32 = reinterpret_cast<const uint32_t*>(e5_p);
        const uint32_t q0 = strata_ld_ef_u32(ep32 + 0, ef_pol);
        const uint32_t q1 = strata_ld_ef_u32(ep32 + 1, ef_pol);
        const uint32_t q2 = strata_ld_ef_u32(ep32 + 2, ef_pol);
        const uint32_t q3 = strata_ld_ef_u32(ep32 + 3, ef_pol);
        const uint32_t q4 = strata_ld_ef_u32(ep32 + 4, ef_pol);
        dot8_accum(bf16_p5_unpack8_u4(make_uint2(sm0.x, sm0.y), q0, q1 & 0xFFu, be), 0);
        dot8_accum(bf16_p5_unpack8_u4(make_uint2(sm0.z, sm0.w), (q1 >> 8) | (q2 << 24), (q2 >> 8) & 0xFFu, be), 2);
        dot8_accum(bf16_p5_unpack8_u4(make_uint2(sm1.x, sm1.y), (q2 >> 16) | (q3 << 16), (q3 >> 16) & 0xFFu, be), 4);
        dot8_accum(bf16_p5_unpack8_u4(make_uint2(sm1.z, sm1.w), (q3 >> 24) | (q4 << 8), (q4 >> 24) & 0xFFu, be), 6);
      }
    } else {
      const uint8_t* rp = w_up_ptr + static_cast<size_t>(row) * row_bytes;
      uint4 w0, w1;
      ld_global_evict_first_256b(rp, w0, w1);
      dot8_accum(w0, 0);
      dot8_accum(w1, 2);
      if constexpr (HC_LR == 32) {
        uint4 w2, w3;
        ld_global_evict_first_256b(rp + 32, w2, w3);
        dot8_accum(w2, 4);
        dot8_accum(w3, 6);
      }
    }
  }

  float ex = 0.0f, tl = 0.0f;
  #pragma unroll
  for (int m = 0; m < BM; ++m) {
    if (m < m_cnt) {
      float contrib = 0.0f;
      if (i < hidden && s_id < hc) {
        const float sig = eval_sigmoid(is_neutr, tbl, p[m], &ex, &tl);
        contrib = __ldg(xn + static_cast<size_t>(m_off + m) * (hc * hidden) + s_id * hidden + i) * sig;
      }
      contrib += __shfl_xor_sync(0xFFFFFFFFu, contrib, 16);
      contrib += __shfl_xor_sync(0xFFFFFFFFu, contrib, 8);
      if (s_id == 0 && i < hidden) {
        const float out_v = contrib * inv_hc;
        const size_t out_idx = static_cast<size_t>(m_off + m) * hidden + i;
        if (mixed != nullptr) mixed[out_idx] = out_v;
        if (mixed_h != nullptr) {
          mixed_h[out_idx] = __float2half_rn(fminf(fmaxf(out_v, -65000.0f), 65000.0f));
        }
      }
    }
  }
  if (is_neutr) cta_record_telemetry<2>(ex, tl, d_ex, d_tl, CH_HC_SIG_GATE);
}

// V6-Flash: Multi-warp widened HC Combine + RMSNorm (grid = dim3(hc, S_SPLIT, M), block = NTHR).
// Fixes the v5 1-warp (32-thr) occupancy collapse, serial lane-0 d_sq_part loads, and 16-iter serial Pass 2.
// Default S_SPLIT=4, NTHR=128 -> 128 CTAs at M=8 (1 full wave on 5090 & 4090), 4x parallel MLP Pass 2.
template <int S_SPLIT, int NTHR = 128>
__global__ __launch_bounds__(NTHR)
void k_hc_combine_rmsnorm_f4_wide_batch(
    float* __restrict__ res_hc,
    const float* __restrict__ block_out,
    const float* __restrict__ inject,
    const float* __restrict__ next_gamma,
    float* __restrict__ y_xn,
    __nv_bfloat16* __restrict__ y_bf16,
    int32_t hidden, int32_t hc, float eps,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    uint32_t* __restrict__ d_coop_cnt,
    float* __restrict__ d_sq_part,
    bool y_fp16_only = false,
    __nv_bfloat16* __restrict__ res_hc_bf16 = nullptr,
    const __half* __restrict__ block_out_h = nullptr,
    bool y_fp8_only = false) {
  constexpr int NWARPS = NTHR >> 5;
  const int s = static_cast<int>(blockIdx.x);
  const int p = static_cast<int>(blockIdx.y);
  const int m = static_cast<int>(blockIdx.z);
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int h4 = hidden >> 2;
  const int chunk4 = (h4 + S_SPLIT - 1) / S_SPLIT;
  const int i4_beg = p * chunk4;
  const int i4_end = min(h4, i4_beg + chunk4);
  const int sm_idx = m * hc + s;

  __shared__ float s_sq[NWARPS];
  __shared__ float s_part[S_SPLIT];
  __shared__ float s_ir;
  __shared__ int32_t s_is_last;

  float ws = 0.0f;
  if (lane == 0) {
    float ex_i = 0.0f, tl_i = 0.0f;
    ws = 2.0f * eval_sigmoid(is_neutr, tbl, __ldg(inject + sm_idx), &ex_i, &tl_i);
    if (is_neutr && p == 0 && wid == 0) {
      if (ex_i != 0.0f) atomicAdd(d_ex + CH_HC_SIG_INJECT, ex_i);
      if (tl_i != 0.0f) atomicAdd(d_tl + CH_HC_SIG_INJECT, tl_i);
    }
  }
  ws = __shfl_sync(0xFFFFFFFFu, ws, 0);

  const size_t row4 = static_cast<size_t>(sm_idx) * h4;
  float4* rh4 = res_hc ? (reinterpret_cast<float4*>(res_hc) + row4) : nullptr;
  uint2* rh_bf4 = res_hc_bf16 ? (reinterpret_cast<uint2*>(res_hc_bf16) + row4) : nullptr;
  const float4* bo4 = reinterpret_cast<const float4*>(block_out) + static_cast<size_t>(m) * h4;
  const uint2* bo_h4 = block_out_h ? (reinterpret_cast<const uint2*>(block_out_h) + static_cast<size_t>(m) * h4) : nullptr;
  const float4* gg4 = reinterpret_cast<const float4*>(next_gamma) + static_cast<size_t>(s) * h4;
  float4* yg4 = reinterpret_cast<float4*>(y_xn) + row4;
  uint2* yh4 = reinterpret_cast<uint2*>(y_xn) + row4;
  uint32_t* yf8_4 = reinterpret_cast<uint32_t*>(y_xn) + row4;
  uint2* yb4 = y_bf16 ? (reinterpret_cast<uint2*>(y_bf16) + row4) : nullptr;

  float sq = 0.0f;
  for (int i4 = i4_beg + tid; i4 < i4_end; i4 += NTHR) {
    float4 b;
    if (bo_h4) {
      const uint2 bu = __ldg(bo_h4 + i4);
      const float2 b01 = __half22float2(*reinterpret_cast<const __half2*>(&bu.x));
      const float2 b23 = __half22float2(*reinterpret_cast<const __half2*>(&bu.y));
      b = make_float4(b01.x, b01.y, b23.x, b23.y);
    } else {
      b = __ldg(bo4 + i4);
    }
    float4 r;
    if (rh_bf4) {
      const uint2 ru = rh_bf4[i4];
      const float2 r01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.x));
      const float2 r23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.y));
      r = make_float4(r01.x, r01.y, r23.x, r23.y);
    } else {
      r = rh4[i4];
    }
    float4 v;
    v.x = fmaf(b.x, ws, r.x);
    v.y = fmaf(b.y, ws, r.y);
    v.z = fmaf(b.z, ws, r.z);
    v.w = fmaf(b.w, ws, r.w);
    if (rh_bf4) {
      const __nv_bfloat162 b01 = __floats2bfloat162_rn(v.x, v.y);
      const __nv_bfloat162 b23 = __floats2bfloat162_rn(v.z, v.w);
      rh_bf4[i4] = make_uint2(*reinterpret_cast<const uint32_t*>(&b01), *reinterpret_cast<const uint32_t*>(&b23));
    } else {
      rh4[i4] = v;
    }
    sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
  }
  sq = warp_reduce_sum(sq);
  if (lane == 0) s_sq[wid] = sq;
  __syncthreads();

  if (tid == 0) {
    float cta_sq = 0.0f;
    #pragma unroll
    for (int w = 0; w < NWARPS; ++w) cta_sq += s_sq[w];
    d_sq_part[sm_idx * S_SPLIT + p] = cta_sq;
    const int is_last = (p4_atomic_add_acq_rel_u32(d_coop_cnt + sm_idx) == static_cast<uint32_t>(S_SPLIT - 1)) ? 1 : 0;
    s_is_last = is_last;
    if (is_last) atomicExch(d_coop_cnt + sm_idx, 0u);
  }
  __syncthreads();
  if (!s_is_last) return;

  if (wid == 0 && lane < S_SPLIT) {
    s_part[lane] = p4_ld_cg_f32(d_sq_part + sm_idx * S_SPLIT + lane);
  }
  __syncthreads();
  if (tid == 0) {
    float tot_sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < S_SPLIT; ++k) tot_sq += s_part[k];
    const float mean_sq = tot_sq / static_cast<float>(hidden) + eps;
    float ex_r = 0.0f, tl_r = 0.0f;
    s_ir = eval_rsqrt(is_neutr, tbl, mean_sq, &ex_r, &tl_r);
    if (is_neutr) {
      if (ex_r != 0.0f) atomicAdd(d_ex + CH_RMS_HC, ex_r);
      if (tl_r != 0.0f) atomicAdd(d_tl + CH_RMS_HC, tl_r);
    }
  }
  __syncthreads();
  const float ir = s_ir;

  auto store_out = [&](int i4, const float4& v, const float4& g) {
    float4 o;
    o.x = v.x * ir * g.x;
    o.y = v.y * ir * g.y;
    o.z = v.z * ir * g.z;
    o.w = v.w * ir * g.w;
    if (y_fp8_only) {
      const uint32_t p01 = static_cast<uint32_t>(ggml_f32x2_to_e4m3x2(o.x * kHcXnFp8InvScale, o.y * kHcXnFp8InvScale));
      const uint32_t p23 = static_cast<uint32_t>(ggml_f32x2_to_e4m3x2(o.z * kHcXnFp8InvScale, o.w * kHcXnFp8InvScale));
      yf8_4[i4] = p01 | (p23 << 16);
    } else if (y_fp16_only) {
      const __half2 h01 = __floats2half2_rn(fminf(fmaxf(o.x, -65000.0f), 65000.0f), fminf(fmaxf(o.y, -65000.0f), 65000.0f));
      const __half2 h23 = __floats2half2_rn(fminf(fmaxf(o.z, -65000.0f), 65000.0f), fminf(fmaxf(o.w, -65000.0f), 65000.0f));
      yh4[i4] = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
    } else {
      yg4[i4] = o;
      if (yb4) {
        const __nv_bfloat162 b01 = __floats2bfloat162_rn(o.x, o.y);
        const __nv_bfloat162 b23 = __floats2bfloat162_rn(o.z, o.w);
        yb4[i4] = make_uint2(*reinterpret_cast<const uint32_t*>(&b01), *reinterpret_cast<const uint32_t*>(&b23));
      }
    }
  };

  if (NTHR == 128 && h4 <= 640) {
    float4 rv[5];
    float4 rg[5];
    #pragma unroll
    for (int it = 0; it < 5; ++it) {
      const int i4 = it * 128 + tid;
      if (i4 < h4) {
        if (rh_bf4) {
          const uint2 ru = p4_ld_cg_u2(rh_bf4 + i4);
          const float2 r01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.x));
          const float2 r23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.y));
          rv[it] = make_float4(r01.x, r01.y, r23.x, r23.y);
        } else {
          rv[it] = p4_ld_cg_f4(rh4 + i4);
        }
        rg[it] = __ldg(gg4 + i4);
      } else {
        rv[it] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        rg[it] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      }
    }
    #pragma unroll
    for (int it = 0; it < 5; ++it) {
      const int i4 = it * 128 + tid;
      if (i4 < h4) store_out(i4, rv[it], rg[it]);
    }
  } else {
    for (int i4 = tid; i4 < h4; i4 += NTHR) {
      float4 v;
      if (rh_bf4) {
        const uint2 ru = p4_ld_cg_u2(rh_bf4 + i4);
        const float2 r01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.x));
        const float2 r23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.y));
        v = make_float4(r01.x, r01.y, r23.x, r23.y);
      } else {
        v = p4_ld_cg_f4(rh4 + i4);
      }
      store_out(i4, v, __ldg(gg4 + i4));
    }
  }
}

// V6-Flash: Multi-warp widened MoE + Shexp + HC Combine + RMSNorm (grid = dim3(hc, S_SPLIT, M), block = NTHR).
template <int S_SPLIT, int NTHR = 128>
__global__ __launch_bounds__(NTHR)
void k_moe_shexp_hc_combine_rmsnorm_f4_wide_batch(
    const float* __restrict__ moe_down_tmp,
    const float* __restrict__ sel_weights,
    const float* __restrict__ shexp_out,
    const float* __restrict__ shexp_gate_s,
    const float* __restrict__ inject,
    float* __restrict__ res_hc,
    const float* __restrict__ next_gamma,
    float* __restrict__ y_xn,
    __nv_bfloat16* __restrict__ y_bf16,
    int32_t n_exp_used, int32_t hidden, int32_t hc, float eps,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    uint32_t* __restrict__ d_coop_cnt,
    float* __restrict__ d_sq_part,
    bool y_fp16_only = false,
    __nv_bfloat16* __restrict__ res_hc_bf16 = nullptr,
    const __nv_bfloat16* __restrict__ moe_down_bf16 = nullptr,
    const __half* __restrict__ shexp_out_h = nullptr,
    bool y_fp8_only = false,
    bool moe_down_is_f16 = false) {
  constexpr int NWARPS = NTHR >> 5;
  const int s = static_cast<int>(blockIdx.x);
  const int p = static_cast<int>(blockIdx.y);
  const int m = static_cast<int>(blockIdx.z);
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int h4 = hidden >> 2;
  const int chunk4 = (h4 + S_SPLIT - 1) / S_SPLIT;
  const int i4_beg = p * chunk4;
  const int i4_end = min(h4, i4_beg + chunk4);
  const int sm_idx = m * hc + s;

  __shared__ float s_wrow[16];
  __shared__ float s_ws;
  __shared__ float s_sg;
  __shared__ float s_sq[NWARPS];
  __shared__ float s_part[S_SPLIT];
  __shared__ float s_ir;
  __shared__ int32_t s_is_last;

  if (tid < n_exp_used) s_wrow[tid] = sel_weights ? __ldg(sel_weights + static_cast<size_t>(m) * n_exp_used + tid) : 1.0f;
  if (tid == 0) {
    float ex_i = 0.0f, tl_i = 0.0f;
    s_ws = 2.0f * eval_sigmoid(is_neutr, tbl, __ldg(inject + sm_idx), &ex_i, &tl_i);
    if (is_neutr && p == 0) {
      if (ex_i != 0.0f) atomicAdd(d_ex + CH_HC_SIG_INJECT, ex_i);
      if (tl_i != 0.0f) atomicAdd(d_tl + CH_HC_SIG_INJECT, tl_i);
    }
    s_sg = __ldg(shexp_gate_s + m);
  }
  __syncthreads();
  const float ws = s_ws;
  const float sg = s_sg;

  const float4* d_base4 = moe_down_tmp ? reinterpret_cast<const float4*>(moe_down_tmp + static_cast<size_t>(m * n_exp_used) * hidden) : nullptr;
  const uint2* d_bf4 = moe_down_bf16 ? reinterpret_cast<const uint2*>(moe_down_bf16 + static_cast<size_t>(m) * hidden) : nullptr;
  const float4* so4 = shexp_out ? reinterpret_cast<const float4*>(shexp_out + static_cast<size_t>(m) * hidden) : nullptr;
  const uint2* so_h4 = shexp_out_h ? reinterpret_cast<const uint2*>(shexp_out_h + static_cast<size_t>(m) * hidden) : nullptr;
  const size_t row4 = static_cast<size_t>(sm_idx) * h4;
  float4* rh4 = res_hc ? (reinterpret_cast<float4*>(res_hc) + row4) : nullptr;
  uint2* rh_bf4 = res_hc_bf16 ? (reinterpret_cast<uint2*>(res_hc_bf16) + row4) : nullptr;
  const float4* gg4 = reinterpret_cast<const float4*>(next_gamma + static_cast<size_t>(s) * hidden);
  float4* yg4 = reinterpret_cast<float4*>(y_xn) + row4;
  uint2* yh4 = reinterpret_cast<uint2*>(y_xn) + row4;
  uint32_t* yf8_4 = reinterpret_cast<uint32_t*>(y_xn) + row4;
  uint2* yb4 = y_bf16 ? (reinterpret_cast<uint2*>(y_bf16) + row4) : nullptr;

  float sq = 0.0f;
  for (int i4 = i4_beg + tid; i4 < i4_end; i4 += NTHR) {
    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
    if (d_bf4) {
      const uint2 du = __ldg(d_bf4 + i4);
      const float2 d01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&du.x));
      const float2 d23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&du.y));
      t0 = d01.x; t1 = d01.y; t2 = d23.x; t3 = d23.y;
    } else if (moe_down_is_f16) {
      const uint2* d_h4 = reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(moe_down_tmp) + static_cast<size_t>(m * n_exp_used) * hidden);
      for (int k = 0; k < n_exp_used; ++k) {
        const float wk = s_wrow[k];
        if (wk != 0.0f) {
          const uint2 du = __ldg(d_h4 + static_cast<size_t>(k) * h4 + i4);
          const float2 d01 = __half22float2(*reinterpret_cast<const __half2*>(&du.x));
          const float2 d23 = __half22float2(*reinterpret_cast<const __half2*>(&du.y));
          t0 = fmaf(wk, d01.x, t0);
          t1 = fmaf(wk, d01.y, t1);
          t2 = fmaf(wk, d23.x, t2);
          t3 = fmaf(wk, d23.y, t3);
        }
      }
    } else {
      for (int k = 0; k < n_exp_used; ++k) {
        const float wk = s_wrow[k];
        if (wk != 0.0f) {
          const float4 dv = __ldg(d_base4 + static_cast<size_t>(k) * h4 + i4);
          t0 = fmaf(wk, dv.x, t0);
          t1 = fmaf(wk, dv.y, t1);
          t2 = fmaf(wk, dv.z, t2);
          t3 = fmaf(wk, dv.w, t3);
        }
      }
    }
    float4 sv;
    if (so_h4) {
      const uint2 su = __ldg(so_h4 + i4);
      const float2 s01 = __half22float2(*reinterpret_cast<const __half2*>(&su.x));
      const float2 s23 = __half22float2(*reinterpret_cast<const __half2*>(&su.y));
      sv = make_float4(s01.x, s01.y, s23.x, s23.y);
    } else {
      sv = __ldg(so4 + i4);
    }
    t0 = fmaf(sv.x, sg, t0);
    t1 = fmaf(sv.y, sg, t1);
    t2 = fmaf(sv.z, sg, t2);
    t3 = fmaf(sv.w, sg, t3);
    float4 v;
    if (rh_bf4) {
      const uint2 ru = rh_bf4[i4];
      const float2 r01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.x));
      const float2 r23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.y));
      v = make_float4(r01.x, r01.y, r23.x, r23.y);
    } else {
      v = rh4[i4];
    }
    v.x = fmaf(t0, ws, v.x);
    v.y = fmaf(t1, ws, v.y);
    v.z = fmaf(t2, ws, v.z);
    v.w = fmaf(t3, ws, v.w);
    if (rh_bf4) {
      const __nv_bfloat162 b01 = __floats2bfloat162_rn(v.x, v.y);
      const __nv_bfloat162 b23 = __floats2bfloat162_rn(v.z, v.w);
      rh_bf4[i4] = make_uint2(*reinterpret_cast<const uint32_t*>(&b01), *reinterpret_cast<const uint32_t*>(&b23));
    } else {
      rh4[i4] = v;
    }
    sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
  }
  sq = warp_reduce_sum(sq);
  if (lane == 0) s_sq[wid] = sq;
  __syncthreads();

  if (tid == 0) {
    float cta_sq = 0.0f;
    #pragma unroll
    for (int w = 0; w < NWARPS; ++w) cta_sq += s_sq[w];
    d_sq_part[sm_idx * S_SPLIT + p] = cta_sq;
    const int is_last = (p4_atomic_add_acq_rel_u32(d_coop_cnt + sm_idx) == static_cast<uint32_t>(S_SPLIT - 1)) ? 1 : 0;
    s_is_last = is_last;
    if (is_last) atomicExch(d_coop_cnt + sm_idx, 0u);
  }
  __syncthreads();
  if (!s_is_last) return;

  if (wid == 0 && lane < S_SPLIT) {
    s_part[lane] = p4_ld_cg_f32(d_sq_part + sm_idx * S_SPLIT + lane);
  }
  __syncthreads();
  if (tid == 0) {
    float tot_sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < S_SPLIT; ++k) tot_sq += s_part[k];
    const float mean_sq = tot_sq / static_cast<float>(hidden) + eps;
    float ex_r = 0.0f, tl_r = 0.0f;
    s_ir = eval_rsqrt(is_neutr, tbl, mean_sq, &ex_r, &tl_r);
    if (is_neutr) {
      if (ex_r != 0.0f) atomicAdd(d_ex + CH_RMS_HC, ex_r);
      if (tl_r != 0.0f) atomicAdd(d_tl + CH_RMS_HC, tl_r);
    }
  }
  __syncthreads();
  const float ir = s_ir;

  auto store_out = [&](int i4, const float4& v, const float4& g) {
    float4 o;
    o.x = v.x * ir * g.x;
    o.y = v.y * ir * g.y;
    o.z = v.z * ir * g.z;
    o.w = v.w * ir * g.w;
    if (y_fp8_only) {
      const uint32_t p01 = static_cast<uint32_t>(ggml_f32x2_to_e4m3x2(o.x * kHcXnFp8InvScale, o.y * kHcXnFp8InvScale));
      const uint32_t p23 = static_cast<uint32_t>(ggml_f32x2_to_e4m3x2(o.z * kHcXnFp8InvScale, o.w * kHcXnFp8InvScale));
      yf8_4[i4] = p01 | (p23 << 16);
    } else if (y_fp16_only) {
      const __half2 h01 = __floats2half2_rn(fminf(fmaxf(o.x, -65000.0f), 65000.0f), fminf(fmaxf(o.y, -65000.0f), 65000.0f));
      const __half2 h23 = __floats2half2_rn(fminf(fmaxf(o.z, -65000.0f), 65000.0f), fminf(fmaxf(o.w, -65000.0f), 65000.0f));
      yh4[i4] = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
    } else {
      yg4[i4] = o;
      if (yb4) {
        const __nv_bfloat162 b01 = __floats2bfloat162_rn(o.x, o.y);
        const __nv_bfloat162 b23 = __floats2bfloat162_rn(o.z, o.w);
        yb4[i4] = make_uint2(*reinterpret_cast<const uint32_t*>(&b01), *reinterpret_cast<const uint32_t*>(&b23));
      }
    }
  };

  auto load_pair_wb = [&](int i4, float4& v_out, float4& g_out) {
    if (rh_bf4) {
      const uint2 ru = p4_ld_cg_u2(rh_bf4 + i4);
      const float2 r01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.x));
      const float2 r23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.y));
      v_out = make_float4(r01.x, r01.y, r23.x, r23.y);
    } else {
      v_out = p4_ld_cg_f4(rh4 + i4);
    }
    g_out = __ldg(gg4 + i4);
  };
  bool handled_pipelined = false;
  if constexpr (NTHR == 128) {
    if (h4 <= 640) {
      handled_pipelined = true;
      // 2-stage software pipeline (16 regs vs 40 regs for rv[5]+rg[5]) -> 0B spill on sm_120a/121a!
      float4 rv_c = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 rg_c = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (tid < h4) load_pair_wb(tid, rv_c, rg_c);
      #pragma unroll 1
      for (int it = 0; it < 5; ++it) {
        const int i4 = it * 128 + tid;
        if (i4 >= h4) break;
        float4 rv_n = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 rg_n = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const int i4_n = i4 + 128;
        if (it + 1 < 5 && i4_n < h4) load_pair_wb(i4_n, rv_n, rg_n);
        store_out(i4, rv_c, rg_c);
        rv_c = rv_n;
        rg_c = rg_n;
      }
    }
  }
  if (!handled_pipelined) {
    for (int i4 = tid; i4 < h4; i4 += NTHR) {
      float4 v, g;
      load_pair_wb(i4, v, g);
      store_out(i4, v, g);
    }
  }
}

// V6-Flash: Fused 1-kernel wide MoE weighted-reduce + Shexp + HC combine + RMSNorm.
// Grid: dim3(S_SPLIT, M), Block: NTHR.
// M=2..8: S_SPLIT=16, NTHR=128 (128 CTAs at M=8 -> 1 full wave on 5090 & 4090, 512 floats in d_hc_comb_sq).
// M=1:    S_SPLIT=32, NTHR=64  (32 CTAs at M=1 vs 4 CTAs, 128 floats in d_hc_comb_sq).
// V6-Flash/V15: Fused 1-kernel wide vectorized float4 MoE weighted-reduce + Shexp + HC combine + RMSNorm.
// Grid: dim3(S_SPLIT, M), Block: NTHR.
// M=2..16: S_SPLIT=8,  NTHR=128 (64 CTAs at M=8 / 128 CTAs at M=16, <=512 floats in d_hc_comb_sq).
// M=1:     S_SPLIT=32, NTHR=64  (32 CTAs at M=1 vs 4 CTAs, 128 floats in d_hc_comb_sq).
// Reads moe_down_tmp[m, k=0..K-1, c] and shexp_out[m, c] ONCE via cooperative float4 loads into 8 KiB SMEM,
// skips d_block_out round-trip, uses 1 atomic per CTA (0 cudaMemsetAsync), and runs exact ascending k order.
template <int S_SPLIT, int NTHR>
__global__ __launch_bounds__(NTHR)
void k_moe_weighted_reduce_shexp_hc_combine_rmsnorm_f4(
    const float* __restrict__ moe_down_tmp,
    const float* __restrict__ sel_weights,
    const float* __restrict__ shexp_out,
    const float* __restrict__ shexp_gate_s,
    const float* __restrict__ inject,
    float* __restrict__ res_hc,
    const float* __restrict__ next_gamma,
    float* __restrict__ y_xn,
    __nv_bfloat16* __restrict__ y_bf16,
    int32_t n_exp_used, int32_t hidden, int32_t hc, float eps,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    uint32_t* __restrict__ d_coop_cnt,
    float* __restrict__ d_sq_part,
    bool y_fp16_only = false,
    __nv_bfloat16* __restrict__ res_hc_bf16 = nullptr,
    const __nv_bfloat16* __restrict__ moe_down_bf16 = nullptr,
    const __half* __restrict__ shexp_out_h = nullptr,
    bool y_fp8_only = false,
    bool moe_down_is_f16 = false) {
  constexpr int NWARPS = NTHR >> 5;
  const int p = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int h4 = hidden >> 2;
  const int chunk4 = (h4 + S_SPLIT - 1) / S_SPLIT;
  const int c4_beg = p * chunk4;
  const int c4_end = min(h4, c4_beg + chunk4);

  __shared__ float s_wrow[16];
  __shared__ float s_ws[4];
  __shared__ float s_sg;
  __shared__ float s_sq[4][NWARPS];
  __shared__ float s_part[4][S_SPLIT];
  __shared__ float s_ir[4];
  __shared__ int32_t s_is_last;
  __shared__ float4 s_df[8][64];
  __shared__ float4 s_t[64];

  if (tid < n_exp_used) {
    s_wrow[tid] = sel_weights ? __ldg(sel_weights + static_cast<size_t>(m) * n_exp_used + tid) : 1.0f;
  }
  if (tid < hc) {
    float ex_i = 0.0f, tl_i = 0.0f;
    s_ws[tid] = 2.0f * eval_sigmoid(is_neutr, tbl, __ldg(inject + m * hc + tid), &ex_i, &tl_i);
    if (is_neutr && p == 0) {
      if (ex_i != 0.0f) atomicAdd(d_ex + CH_HC_SIG_INJECT, ex_i);
      if (tl_i != 0.0f) atomicAdd(d_tl + CH_HC_SIG_INJECT, tl_i);
    }
  }
  strata_pdl_wait();
  if (tid == 0) s_sg = __ldg(shexp_gate_s + m);
  __syncthreads();
  const float sg = s_sg;

  const float4* d_f4 = (moe_down_tmp && !moe_down_is_f16)
      ? (reinterpret_cast<const float4*>(moe_down_tmp) + static_cast<size_t>(m * n_exp_used) * h4) : nullptr;
  const uint2* d_h4 = (moe_down_tmp && moe_down_is_f16)
      ? (reinterpret_cast<const uint2*>(moe_down_tmp) + static_cast<size_t>(m * n_exp_used) * h4) : nullptr;
  const uint2* d_bf4 = moe_down_bf16
      ? (reinterpret_cast<const uint2*>(moe_down_bf16) + static_cast<size_t>(m) * h4) : nullptr;
  const float4* so_f4 = shexp_out ? (reinterpret_cast<const float4*>(shexp_out) + static_cast<size_t>(m) * h4) : nullptr;
  const uint2* so_h4 = shexp_out_h ? (reinterpret_cast<const uint2*>(shexp_out_h) + static_cast<size_t>(m) * h4) : nullptr;

  // Scalarized 4-stream accumulators (eliminates 16B local stack spill from dynamically indexed sq_s[s]).
  float sq0 = 0.0f, sq1 = 0.0f, sq2 = 0.0f, sq3 = 0.0f;
  for (int c4_tile = c4_beg; c4_tile < c4_end; c4_tile += 64) {
    const int cnt4 = min(64, c4_end - c4_tile);
    if (d_bf4) {
      if (tid < cnt4) {
        const uint2 du = __ldg(d_bf4 + c4_tile + tid);
        const float2 d01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&du.x));
        const float2 d23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&du.y));
        float4 sv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (so_h4) {
          const uint2 hu = __ldg(so_h4 + c4_tile + tid);
          const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hu.x));
          const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hu.y));
          sv = make_float4(f0.x, f0.y, f1.x, f1.y);
        } else if (so_f4) {
          sv = __ldg(so_f4 + c4_tile + tid);
        }
        s_t[tid] = make_float4(fmaf(sv.x, sg, d01.x), fmaf(sv.y, sg, d01.y),
                               fmaf(sv.z, sg, d23.x), fmaf(sv.w, sg, d23.y));
      }
      __syncthreads();
    } else if ((d_f4 || d_h4) && n_exp_used > 0) {
      for (int k_base = 0; k_base < n_exp_used; k_base += 8) {
        const int k_lim = min(8, n_exp_used - k_base);
        const int tot_loads = k_lim * cnt4;
        for (int idx = tid; idx < tot_loads; idx += NTHR) {
          const int lk  = (cnt4 == 64) ? (idx >> 6) : (idx / cnt4);
          const int loc = (cnt4 == 64) ? (idx & 63) : (idx - lk * cnt4);
          const size_t goff4 = static_cast<size_t>(k_base + lk) * h4 + c4_tile + loc;
          if (d_f4) {
            s_df[lk][loc] = __ldg(d_f4 + goff4);
          } else {
            const uint2 hu = __ldg(d_h4 + goff4);
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hu.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hu.y));
            s_df[lk][loc] = make_float4(f0.x, f0.y, f1.x, f1.y);
          }
        }
        __syncthreads();
        if (tid < cnt4) {
          float4 acc = (k_base == 0) ? make_float4(0.0f, 0.0f, 0.0f, 0.0f) : s_t[tid];
          #pragma unroll 1
          for (int lk = 0; lk < k_lim; ++lk) {
            const float wk = s_wrow[k_base + lk];
            if (wk != 0.0f) {
              const float4 dv = s_df[lk][tid];
              acc.x = fmaf(wk, dv.x, acc.x);
              acc.y = fmaf(wk, dv.y, acc.y);
              acc.z = fmaf(wk, dv.z, acc.z);
              acc.w = fmaf(wk, dv.w, acc.w);
            }
          }
          if (k_base + k_lim >= n_exp_used) {
            float4 sv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (so_h4) {
              const uint2 hu = __ldg(so_h4 + c4_tile + tid);
              const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hu.x));
              const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hu.y));
              sv = make_float4(f0.x, f0.y, f1.x, f1.y);
            } else if (so_f4) {
              sv = __ldg(so_f4 + c4_tile + tid);
            }
            acc.x = fmaf(sv.x, sg, acc.x);
            acc.y = fmaf(sv.y, sg, acc.y);
            acc.z = fmaf(sv.z, sg, acc.z);
            acc.w = fmaf(sv.w, sg, acc.w);
          }
          s_t[tid] = acc;
        }
        __syncthreads();
      }
    } else {
      if (tid < cnt4) {
        float4 sv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (so_h4) {
          const uint2 hu = __ldg(so_h4 + c4_tile + tid);
          const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hu.x));
          const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hu.y));
          sv = make_float4(f0.x, f0.y, f1.x, f1.y);
        } else if (so_f4) {
          sv = __ldg(so_f4 + c4_tile + tid);
        }
        s_t[tid] = make_float4(sv.x * sg, sv.y * sg, sv.z * sg, sv.w * sg);
      }
      __syncthreads();
    }
    const int tot_hc = cnt4 * hc;
    for (int idx = tid; idx < tot_hc; idx += NTHR) {
      const int s   = (cnt4 == 64) ? (idx >> 6) : (idx / cnt4);
      const int loc = (cnt4 == 64) ? (idx & 63) : (idx - s * cnt4);
      const float4 t = s_t[loc];
      const float ws = s_ws[s];
      const size_t idx4 = static_cast<size_t>(m * hc + s) * h4 + c4_tile + loc;
      float4 v;
      if (res_hc_bf16) {
        uint2* rh_bf4_p = reinterpret_cast<uint2*>(res_hc_bf16) + idx4;
        const uint2 ru = *rh_bf4_p;
        const float2 r01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.x));
        const float2 r23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.y));
        v.x = fmaf(t.x, ws, r01.x);
        v.y = fmaf(t.y, ws, r01.y);
        v.z = fmaf(t.z, ws, r23.x);
        v.w = fmaf(t.w, ws, r23.y);
        const __nv_bfloat162 b01 = __floats2bfloat162_rn(v.x, v.y);
        const __nv_bfloat162 b23 = __floats2bfloat162_rn(v.z, v.w);
        *rh_bf4_p = make_uint2(*reinterpret_cast<const uint32_t*>(&b01), *reinterpret_cast<const uint32_t*>(&b23));
      } else {
        float4* rh_f4_p = reinterpret_cast<float4*>(res_hc) + idx4;
        const float4 r = *rh_f4_p;
        v.x = fmaf(t.x, ws, r.x);
        v.y = fmaf(t.y, ws, r.y);
        v.z = fmaf(t.z, ws, r.z);
        v.w = fmaf(t.w, ws, r.w);
        *rh_f4_p = v;
      }
      float sq_cur = (s == 0) ? sq0 : ((s == 1) ? sq1 : ((s == 2) ? sq2 : sq3));
      sq_cur = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq_cur))));
      if (s == 0)      sq0 = sq_cur;
      else if (s == 1) sq1 = sq_cur;
      else if (s == 2) sq2 = sq_cur;
      else             sq3 = sq_cur;
    }
    if (c4_tile + 64 < c4_end) __syncthreads();
  }
  if (hc > 0) { const float w0 = warp_reduce_sum(sq0); if (lane == 0) s_sq[0][wid] = w0; }
  if (hc > 1) { const float w1 = warp_reduce_sum(sq1); if (lane == 0) s_sq[1][wid] = w1; }
  if (hc > 2) { const float w2 = warp_reduce_sum(sq2); if (lane == 0) s_sq[2][wid] = w2; }
  if (hc > 3) { const float w3 = warp_reduce_sum(sq3); if (lane == 0) s_sq[3][wid] = w3; }
  __syncthreads();

  if (tid == 0) {
    for (int s = 0; s < hc; ++s) {
      float cta_sq = 0.0f;
      #pragma unroll
      for (int w = 0; w < NWARPS; ++w) cta_sq += s_sq[s][w];
      d_sq_part[(m * hc + s) * S_SPLIT + p] = cta_sq;
    }
    const int is_last = (p4_atomic_add_acq_rel_u32(d_coop_cnt + m) == static_cast<uint32_t>(S_SPLIT - 1)) ? 1 : 0;
    s_is_last = is_last;
    if (is_last) atomicExch(d_coop_cnt + m, 0u);
  }
  __syncthreads();
  if (!s_is_last) return;

  for (int s = wid; s < hc; s += NWARPS) {
    if (lane < S_SPLIT) {
      s_part[s][lane] = p4_ld_cg_f32(d_sq_part + (m * hc + s) * S_SPLIT + lane);
    }
  }
  __syncthreads();
  if (tid < hc) {
    float tot_sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < S_SPLIT; ++k) tot_sq += s_part[tid][k];
    const float mean_sq = tot_sq / static_cast<float>(hidden) + eps;
    float ex_r = 0.0f, tl_r = 0.0f;
    s_ir[tid] = eval_rsqrt(is_neutr, tbl, mean_sq, &ex_r, &tl_r);
    if (is_neutr) {
      if (ex_r != 0.0f) atomicAdd(d_ex + CH_RMS_HC, ex_r);
      if (tl_r != 0.0f) atomicAdd(d_tl + CH_RMS_HC, tl_r);
    }
  }
  __syncthreads();

  for (int s = 0; s < hc; ++s) {
    const float ir = s_ir[s];
    const size_t row4 = static_cast<size_t>(m * hc + s) * h4;
    const float4* rh4 = res_hc ? (reinterpret_cast<const float4*>(res_hc) + row4) : nullptr;
    const uint2* rh_bf4 = res_hc_bf16 ? (reinterpret_cast<const uint2*>(res_hc_bf16) + row4) : nullptr;
    const float4* gg4 = reinterpret_cast<const float4*>(next_gamma + static_cast<size_t>(s) * hidden);
    float4* yg4 = reinterpret_cast<float4*>(y_xn) + row4;
    uint2* yh4 = reinterpret_cast<uint2*>(y_xn) + row4;
    uint32_t* yf8_4 = reinterpret_cast<uint32_t*>(y_xn) + row4;
    uint2* yb4 = y_bf16 ? (reinterpret_cast<uint2*>(y_bf16) + row4) : nullptr;

    auto store_out = [&](int i4, const float4& v, const float4& g) {
      float4 o;
      o.x = v.x * ir * g.x;
      o.y = v.y * ir * g.y;
      o.z = v.z * ir * g.z;
      o.w = v.w * ir * g.w;
      if (y_fp8_only) {
        const uint32_t p01 = static_cast<uint32_t>(ggml_f32x2_to_e4m3x2(o.x * kHcXnFp8InvScale, o.y * kHcXnFp8InvScale));
        const uint32_t p23 = static_cast<uint32_t>(ggml_f32x2_to_e4m3x2(o.z * kHcXnFp8InvScale, o.w * kHcXnFp8InvScale));
        yf8_4[i4] = p01 | (p23 << 16);
      } else if (y_fp16_only) {
        const __half2 h01 = __floats2half2_rn(fminf(fmaxf(o.x, -65000.0f), 65000.0f), fminf(fmaxf(o.y, -65000.0f), 65000.0f));
        const __half2 h23 = __floats2half2_rn(fminf(fmaxf(o.z, -65000.0f), 65000.0f), fminf(fmaxf(o.w, -65000.0f), 65000.0f));
        yh4[i4] = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
      } else {
        yg4[i4] = o;
        if (yb4) {
          const __nv_bfloat162 b01 = __floats2bfloat162_rn(o.x, o.y);
          const __nv_bfloat162 b23 = __floats2bfloat162_rn(o.z, o.w);
          yb4[i4] = make_uint2(*reinterpret_cast<const uint32_t*>(&b01), *reinterpret_cast<const uint32_t*>(&b23));
        }
      }
    };

    auto load_pair_wr = [&](int i4, float4& v_out, float4& g_out) {
      if (rh_bf4) {
        const uint2 ru = p4_ld_cg_u2(rh_bf4 + i4);
        const float2 r01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.x));
        const float2 r23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.y));
        v_out = make_float4(r01.x, r01.y, r23.x, r23.y);
      } else {
        v_out = p4_ld_cg_f4(rh4 + i4);
      }
      g_out = __ldg(gg4 + i4);
    };
    bool handled_pipelined = false;
    if constexpr (NTHR == 128) {
      if (h4 <= 640) {
        handled_pipelined = true;
        float4 rv_c = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 rg_c = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (tid < h4) load_pair_wr(tid, rv_c, rg_c);
        #pragma unroll 1
        for (int it = 0; it < 5; ++it) {
          const int i4 = it * 128 + tid;
          if (i4 >= h4) break;
          float4 rv_n = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
          float4 rg_n = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
          const int i4_n = i4 + 128;
          if (it + 1 < 5 && i4_n < h4) load_pair_wr(i4_n, rv_n, rg_n);
          store_out(i4, rv_c, rg_c);
          rv_c = rv_n;
          rg_c = rg_n;
        }
      }
    }
    if (!handled_pipelined) {
      for (int i4 = tid; i4 < h4; i4 += NTHR) {
        float4 v, g;
        load_pair_wr(i4, v, g);
        store_out(i4, v, g);
      }
    }
  }
  __syncthreads();
  if (tid == 0) strata_pdl_launch_dependents();
}

// V7-Flash: Fixed M=2..8 Fused MoE Router BF16/Planar-P5 GEMV + Softmax + Exact Top-K + Parallel SMEM Group Epilogue.
// Upgrades vs v6 (256t, 1 iter/thr, serial wid==0 grouping):
//   - NTHR=128 default (or 64 / 256 via STRATA_ROUTER_BLK=64|256):
//     NTHR=128: 2x ILP/thr with raw-load/unpack software pipelining;
//     NTHR=256: 1 load/thr across 8 warps (H=2048) + full parallel BM=8 Phase 2 across wid=0..7 (1 pass).
//   - Zeroes s_gcnt on wid>=1 overlapped with wid==0 s_gemv reduce + logits write (saves 1 Phase-2 CTA barrier).
//   - Fuses histogram atomicAdd into parallel lane<K writes after exact lane-0 inv_sum reduction.
//   - Parallelizes ballot-bucket compaction across ALL warps (register-cached masks, exact ascending expert order),
//     followed by 2-warp prefix scan (nu<=64 in 1 pass) and 1-pass parallel scatter.
template <int BM, bool P5, int MAX_E = 512, int NTHR = 128>
__global__ __launch_bounds__(NTHR, (NTHR == 256) ? 3 : 6)
void k_moe_router_gemv_softmax_topk_group_small(
    const uint8_t* __restrict__ w_ptr,
    int32_t n_experts, int32_t cols, int32_t row_bytes,
    const float* __restrict__ x,
    float* __restrict__ logits,
    int32_t* __restrict__ sel_ids,
    float* __restrict__ sel_weights,
    int32_t K,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    uint32_t* __restrict__ d_coop_cnt,
    uint8_t p5_per_row = 0u, uint8_t p5_base_exp = 0u,
    int32_t* __restrict__ out_n_unique = nullptr,
    int32_t* __restrict__ grp_eid = nullptr,
    int32_t* __restrict__ grp_off = nullptr,
    int32_t* __restrict__ grp_cnt = nullptr,
    int32_t* __restrict__ sorted_entry = nullptr,
    int32_t grp_max_tile = 0) {
  static_assert(NTHR == 64 || NTHR == 128 || NTHR == 256, "NTHR must be 64, 128, or 256");
  constexpr int NWARPS = NTHR >> 5;
  constexpr int NP = MAX_E / 32;
  constexpr int MAX_IT = (MAX_E + (32 * NWARPS) - 1) / (32 * NWARPS);
  constexpr int P2_WARPS = (BM < NWARPS) ? BM : NWARPS;
  constexpr int N_MASK_SLOTS = NWARPS * MAX_IT;
  const int r = static_cast<int>(blockIdx.x);
  if (r >= n_experts) return;
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int n8 = cols >> 3;
  const uint64_t ef_pol = strata_l2_evict_first_policy();

  __shared__ struct {
    struct {
      uint32_t s_gcnt[MAX_E];
      int32_t  s_goff[MAX_E];
    } grp;
  } sm;
  __shared__ union {
    float s_wp[P2_WARPS][MAX_E];  // Phase 2 per-warp softmax probabilities (0 bank conflicts, 0 wp_reg regs!)
    struct {
      uint32_t m0[N_MASK_SLOTS];
      uint32_t m1[N_MASK_SLOTS];
      uint32_t m2[N_MASK_SLOTS];
    } masks;                      // Phase 3 ballot masks (0 m0/m1/m2_arr regs!)
  } p23;
  __shared__ float   s_gemv[BM][NWARPS];
  __shared__ int32_t s_is_last;
  __shared__ float   s_top_w[BM][16];
  __shared__ int32_t s_top_i[BM][16];
  __shared__ int32_t s_sel[64];
  __shared__ int32_t s_b0[64];
  __shared__ int32_t s_b1[64];
  __shared__ int32_t s_b2[64];
  __shared__ int32_t s_wcnt[3][NWARPS];
  __shared__ int32_t s_wsum[2];

  {
    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    uint32_t be = 0u;
    const uint2* sm_u2 = nullptr;
    const uint8_t* e5_row = nullptr;
    const uint4* w8_row = nullptr;
    bool e5_a8 = false;
    bool e5_a4 = false;
    if constexpr (P5) {
      be = p5_per_row ? static_cast<uint32_t>(__ldg(w_ptr + bf16_p5_row_be_off(n_experts, cols) + r))
                      : static_cast<uint32_t>(p5_base_exp);
      sm_u2 = reinterpret_cast<const uint2*>(w_ptr + static_cast<size_t>(r) * cols);
      e5_row = w_ptr + bf16_p5_e5_plane_off(n_experts, cols)
             + static_cast<size_t>(r) * bf16_p5_e5_row_bytes(cols);
      const uintptr_t ea = reinterpret_cast<uintptr_t>(e5_row);
      e5_a8 = ((cols & 63) == 0) && ((ea & 7u) == 0u);
      e5_a4 = ((cols & 31) == 0) && ((ea & 3u) == 0u);
    } else {
      w8_row = reinterpret_cast<const uint4*>(w_ptr + static_cast<size_t>(r) * row_bytes);
    }

    const float4* x4 = reinterpret_cast<const float4*>(x);
    const int cols4 = cols >> 2;
    auto accum_w8 = [&](int b8, const uint4& wv) {
      const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
      const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
      const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
      const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
      const int i4 = b8 << 1;
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        const size_t base4 = static_cast<size_t>(m) * cols4 + i4;
        const float4 a0 = __ldg(x4 + base4 + 0);
        float d = f0.x * a0.x;
        d = fmaf(f0.y, a0.y, d);
        d = fmaf(f1.x, a0.z, d);
        d = fmaf(f1.y, a0.w, d);
        const float4 a1 = __ldg(x4 + base4 + 1);
        d = fmaf(f2.x, a1.x, d);
        d = fmaf(f2.y, a1.y, d);
        d = fmaf(f3.x, a1.z, d);
        d = fmaf(f3.y, a1.w, d);
        acc[m] += d;
      }
    };

    if (tid < n8) {
      if constexpr (P5) {
        if constexpr (NTHR == 256) {
          if (n8 <= 256) {
            uint32_t lo_c = 0u, hi_c = 0u;
            bf16_p5_load_e5_g8_ef(e5_row, tid, e5_a8, e5_a4, ef_pol, lo_c, hi_c);
            const uint2 sm_c = ld_global_evict_first_u2(sm_u2 + tid, ef_pol);
            accum_w8(tid, bf16_p5_unpack8_u4(sm_c, lo_c, hi_c, be));
          } else {
            #pragma unroll 1
            for (int b8 = tid; b8 < n8; b8 += 256) {
              uint32_t lo_c = 0u, hi_c = 0u;
              bf16_p5_load_e5_g8_ef(e5_row, b8, e5_a8, e5_a4, ef_pol, lo_c, hi_c);
              const uint2 sm_c = ld_global_evict_first_u2(sm_u2 + b8, ef_pol);
              accum_w8(b8, bf16_p5_unpack8_u4(sm_c, lo_c, hi_c, be));
            }
          }
        } else {
          // Restore 2-stage software pipelining on NTHR==128/64 (2x ILP/thr, <=80 regs cap -> 0B spill).
          uint32_t lo_c = 0u, hi_c = 0u;
          bf16_p5_load_e5_g8_ef(e5_row, tid, e5_a8, e5_a4, ef_pol, lo_c, hi_c);
          uint2 sm_c = ld_global_evict_first_u2(sm_u2 + tid, ef_pol);
          #pragma unroll 1
          for (int b8 = tid; b8 < n8; b8 += NTHR) {
            const int b8_n = b8 + NTHR;
            uint32_t lo_n = 0u, hi_n = 0u;
            uint2 sm_n = make_uint2(0u, 0u);
            if (b8_n < n8) {
              bf16_p5_load_e5_g8_ef(e5_row, b8_n, e5_a8, e5_a4, ef_pol, lo_n, hi_n);
              sm_n = ld_global_evict_first_u2(sm_u2 + b8_n, ef_pol);
            }
            accum_w8(b8, bf16_p5_unpack8_u4(sm_c, lo_c, hi_c, be));
            lo_c = lo_n;
            hi_c = hi_n;
            sm_c = sm_n;
          }
        }
      } else {
        if constexpr (NTHR == 256) {
          if (n8 <= 256) {
            accum_w8(tid, ld_global_evict_first_u4(w8_row + tid, ef_pol));
          } else {
            #pragma unroll 1
            for (int b8 = tid; b8 < n8; b8 += 256) {
              accum_w8(b8, ld_global_evict_first_u4(w8_row + b8, ef_pol));
            }
          }
        } else {
          uint4 wv_c = ld_global_evict_first_u4(w8_row + tid, ef_pol);
          #pragma unroll 1
          for (int b8 = tid; b8 < n8; b8 += NTHR) {
            const int b8_n = b8 + NTHR;
            uint4 wv_n = make_uint4(0u, 0u, 0u, 0u);
            if (b8_n < n8) wv_n = ld_global_evict_first_u4(w8_row + b8_n, ef_pol);
            accum_w8(b8, wv_c);
            wv_c = wv_n;
          }
        }
      }
    }

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      const float v_red = warp_reduce_sum(acc[m]);
      if (lane == 0) s_gemv[m][wid] = v_red;
    }
  }
  __syncthreads();

  if (wid == 0) {
    if (lane < BM) {
      float s = s_gemv[lane][0];
      #pragma unroll
      for (int w = 1; w < NWARPS; ++w) s += s_gemv[lane][w];
      logits[static_cast<size_t>(lane) * n_experts + r] = s;
    }
  } else {
    for (int e = tid - 32; e < n_experts; e += (NTHR - 32)) {
      sm.grp.s_gcnt[e] = 0u;
    }
  }
  __syncthreads();

  if (tid == 0) {
    const int is_last = (p4_atomic_add_acq_rel_u32(d_coop_cnt) == static_cast<uint32_t>(n_experts - 1)) ? 1 : 0;
    s_is_last = is_last;
    if (is_last) atomicExch(d_coop_cnt, 0u);
  }
  __syncthreads();
  if (!s_is_last) return;

  const int total_entries = BM * K;
  const bool do_grp = (out_n_unique != nullptr && grp_eid != nullptr && grp_off != nullptr &&
                       grp_cnt != nullptr && sorted_entry != nullptr &&
                       total_entries > 0 && total_entries <= 64 && n_experts <= MAX_E &&
                       (grp_max_tile == 0 || grp_max_tile >= BM));

  // Phase 2: BM tokens execute across warps 0..NWARPS-1 (zero-bank-conflict s_wp eliminates wp_reg[NP]
  // and 16x unrolled eval_exp_neg register pressure -> 0B spill across sm_86/sm_89/sm_120a/sm_121a!).
  for (int m = wid; m < BM; m += NWARPS) {
    float ex = 0.0f, tl = 0.0f;
    const float* lm = logits + static_cast<size_t>(m) * n_experts;
    float lmax = -1e30f;
    #pragma unroll 1
    for (int j = 0; j < NP; ++j) {
      const int e = lane + (j << 5);
      const float v = (e < n_experts) ? p4_ld_cg_f32(lm + e) : -1e30f;
      p23.s_wp[wid][e] = v;
      lmax = fmaxf(lmax, v);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, off));
    }

    float wsum = 0.0f;
    #pragma unroll 1
    for (int j = 0; j < NP; ++j) {
      const int e = lane + (j << 5);
      if (e < n_experts) {
        const float w = eval_exp_neg(is_neutr, tbl, TBL_EXP_ATTN, p23.s_wp[wid][e] - lmax, &ex, &tl);
        p23.s_wp[wid][e] = w;
        wsum += w;
      } else {
        p23.s_wp[wid][e] = 0.0f;
      }
    }
    wsum = warp_reduce_sum(wsum);

    float inv_den = 0.0f;
    if (lane == 0) {
      float ex_r = 0.0f, tl_r = 0.0f;
      inv_den = is_neutr ? eval_fast_softmax_recip(tbl, wsum, n_experts, &ex_r, &tl_r) : (1.0f / wsum);
      ex += ex_r;
      tl += tl_r;
    }
    inv_den = __shfl_sync(0xFFFFFFFFu, inv_den, 0);

    #pragma unroll 1
    for (int j = 0; j < NP; ++j) {
      const int e = lane + (j << 5);
      if (e < n_experts) {
        p23.s_wp[wid][e] = fmaxf(p23.s_wp[wid][e] * inv_den, 0.0f);
      }
    }

    uint32_t used_mask = 0u;
    for (int k = 0; k < K; ++k) {
      float bp = -1.0f;
      int32_t bi = 0;
      #pragma unroll 1
      for (int j = 0; j < NP; ++j) {
        const int e = lane + (j << 5);
        if (e < n_experts && ((used_mask >> j) & 1u) == 0u) {
          const float vp = p23.s_wp[wid][e];
          if (vp > bp || (vp == bp && e < bi)) {
            bp = vp;
            bi = e;
          }
        }
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const float op = __shfl_xor_sync(0xFFFFFFFFu, bp, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (op > bp || (op == bp && oi < bi)) {
          bp = op;
          bi = oi;
        }
      }
      if ((bi & 31) == lane) used_mask |= (1u << (bi >> 5));
      if (lane == 0) {
        s_top_w[m][k] = bp;
        s_top_i[m][k] = bi;
      }
    }
    float inv_sum = 0.0f;
    if (lane == 0) {
      float sum_p = 0.0f;
      for (int k = 0; k < K; ++k) sum_p += s_top_w[m][k];
      const float clamped_sum = fmaxf(sum_p, 6.103515625e-5f);
      if (is_neutr) {
        const float rs = eval_rsqrt(1, tbl, clamped_sum, &ex, &tl);
        inv_sum = rs * rs;
      } else {
        inv_sum = 1.0f / clamped_sum;
      }
    }
    inv_sum = __shfl_sync(0xFFFFFFFFu, inv_sum, 0);
    __syncwarp();
    if (lane < K) {
      const int32_t eid = s_top_i[m][lane];
      sel_ids[static_cast<size_t>(m) * K + lane] = eid;
      sel_weights[static_cast<size_t>(m) * K + lane] = s_top_w[m][lane] * inv_sum;
      s_sel[m * K + lane] = eid;
      if (do_grp && eid >= 0 && eid < n_experts) {
        atomicAdd(&sm.grp.s_gcnt[eid], 1u);
      }
    }
    if (is_neutr) warp_record_telemetry(ex, tl, d_ex, d_tl, CH_MOE_ROUTER);
  }

  if (!do_grp) return;
  __syncthreads();

  const bool bucket_desc = (grp_max_tile > 0 && total_entries <= 512);
  const uint32_t lt_mask = (1u << lane) - 1u;
  const int w_beg = wid * (MAX_IT * 32);
  int l0 = 0, l1 = 0, l2 = 0;
  #pragma unroll 1
  for (int it = 0; it < MAX_IT; ++it) {
    const int e = w_beg + (it << 5) + lane;
    const uint32_t c = (e < n_experts) ? sm.grp.s_gcnt[e] : 0u;
    const bool p0 = bucket_desc ? (c >= 5u) : (c > 0u);
    const bool p1 = bucket_desc && (c >= 2u && c <= 4u);
    const bool p2 = bucket_desc && (c == 1u);
    const uint32_t m0 = __ballot_sync(0xFFFFFFFFu, p0);
    const uint32_t m1 = __ballot_sync(0xFFFFFFFFu, p1);
    const uint32_t m2 = __ballot_sync(0xFFFFFFFFu, p2);
    if (lane == 0) {
      const int blk = wid * MAX_IT + it;
      p23.masks.m0[blk] = m0;
      p23.masks.m1[blk] = m1;
      p23.masks.m2[blk] = m2;
    }
    l0 += __popc(m0);
    l1 += __popc(m1);
    l2 += __popc(m2);
  }
  if (lane == 0) {
    s_wcnt[0][wid] = l0;
    s_wcnt[1][wid] = l1;
    s_wcnt[2][wid] = l2;
  }
  __syncthreads();

  int off0 = 0, off1 = 0, off2 = 0;
  int tot0 = 0, tot1 = 0, tot2 = 0;
  #pragma unroll
  for (int w = 0; w < NWARPS; ++w) {
    if (w < wid) {
      off0 += s_wcnt[0][w];
      off1 += s_wcnt[1][w];
      off2 += s_wcnt[2][w];
    }
    tot0 += s_wcnt[0][w];
    tot1 += s_wcnt[1][w];
    tot2 += s_wcnt[2][w];
  }
  #pragma unroll 1
  for (int it = 0; it < MAX_IT; ++it) {
    const int e = w_beg + (it << 5) + lane;
    const int blk = wid * MAX_IT + it;
    const uint32_t m0 = p23.masks.m0[blk];
    const uint32_t m1 = p23.masks.m1[blk];
    const uint32_t m2 = p23.masks.m2[blk];
    if ((m0 >> lane) & 1u) s_b0[off0 + __popc(m0 & lt_mask)] = e;
    if ((m1 >> lane) & 1u) s_b1[off1 + __popc(m1 & lt_mask)] = e;
    if ((m2 >> lane) & 1u) s_b2[off2 + __popc(m2 & lt_mask)] = e;
    off0 += __popc(m0);
    off1 += __popc(m1);
    off2 += __popc(m2);
  }
  __syncthreads();

  const int nu = tot0 + tot1 + tot2;
  if (tid == 0) *out_n_unique = nu;
  int32_t my_e = -1;
  int32_t my_c = 0;
  int my_incl = 0;
  if (wid < 2) {
    const int g = tid;
    if (g < nu) {
      if (g < tot0)             my_e = s_b0[g];
      else if (g < tot0 + tot1) my_e = s_b1[g - tot0];
      else                      my_e = s_b2[g - tot0 - tot1];
      my_c = static_cast<int32_t>(sm.grp.s_gcnt[my_e]);
    }
    my_incl = my_c;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int oc = __shfl_up_sync(0xFFFFFFFFu, my_incl, off);
      if (lane >= off) my_incl += oc;
    }
    if (lane == 31) s_wsum[wid] = my_incl;
    if (wid == 0 && g < nu) {
      const int exc = my_incl - my_c;
      grp_eid[g] = my_e;
      grp_off[g] = exc;
      grp_cnt[g] = my_c;
      sm.grp.s_goff[my_e] = exc;
    }
  }
  __syncthreads();
  if (wid == 1 && tid < nu) {
    const int exc = s_wsum[0] + my_incl - my_c;
    grp_eid[tid] = my_e;
    grp_off[tid] = exc;
    grp_cnt[tid] = my_c;
    sm.grp.s_goff[my_e] = exc;
  }
  const int run_off = s_wsum[0] + s_wsum[1];
  __syncthreads();
  if (tid < total_entries) {
    const int32_t e = s_sel[tid];
    if (e >= 0 && e < n_experts) {
      const int pos = atomicAdd(&sm.grp.s_goff[e], 1);
      sorted_entry[pos] = tid;
    }
  }
  if (tid >= run_off && tid < total_entries) {
    sorted_entry[tid] = -1;
  }
}

// [V5-HC-DISPATCH] Repack Q8_P hc_up (cols=256, rb=272) AoS [rows, (256B q | 16B sc)]
// into zero-extra-VRAM SoA [rows, 256B q] + [rows, 16B sc].
__global__ __launch_bounds__(32)
void k_repack_q8p_256_to_soa(
    const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int32_t rows) {
  const int r = static_cast<int>(blockIdx.x);
  if (r >= rows) return;
  const int tid = static_cast<int>(threadIdx.x);
  const uint8_t* sr = src + static_cast<size_t>(r) * 272;
  uint4* dq = reinterpret_cast<uint4*>(dst + static_cast<size_t>(r) * 256);
  if (tid < 16) {
    dq[tid] = *reinterpret_cast<const uint4*>(sr + (tid << 4));
  } else if (tid == 16) {
    *reinterpret_cast<uint4*>(dst + static_cast<size_t>(rows) * 256 + static_cast<size_t>(r) * 16) =
        *reinterpret_cast<const uint4*>(sr + 256);
  }
}
#endif  // !STRATA_HIP_AMD

// =============================================================================
// Wave-D Idea #4 & #2B: Singleton Tail-Expert Bandwidth Pruning + Adaptive Core p>=2 MoE Depth
// Runs in <1 us (1 CTA SMEM pass on [M, K] router selections, M <= 256):
//   - Protects 100% of every token's top `keep_min` (default 4) experts
//   - Protects 100% of every SHARED expert (cnt[e] >= 2 across the M-token block)
//   - Prunes ONLY singleton tail experts (rank >= k_prot && cnt[e] == 1 && w < eps)
//     OR converged tokens in Core p>=2 (tok_vel[m] < vel_tau -> drop singletons >= vel_keep_min)
//   - Renormalizes surviving weights to exact sum = 1.0f!
// =============================================================================
__global__ __launch_bounds__(256)
void k_moe_prune_singleton_tail(
    int32_t* __restrict__ sel_ids,
    float*   __restrict__ sel_weights,
    int32_t M, int32_t K, int32_t n_experts,
    float eps, int32_t keep_min,
    const float* __restrict__ tok_vel,
    float vel_tau, int32_t vel_keep_min) {
  __shared__ int32_t s_cnt[512];
  if (n_experts <= 0 || n_experts > 512) return;
  const int tid = static_cast<int>(threadIdx.x);
  for (int e = tid; e < n_experts && e < 512; e += 256) s_cnt[e] = 0;
  __syncthreads();
  const int total = M * K;
  for (int i = tid; i < total; i += 256) {
    const int e = sel_ids[i];
    if (e >= 0 && e < n_experts && e < 512) atomicAdd(&s_cnt[e], 1);
  }
  __syncthreads();
  if (tid < M) {
    int32_t* ids = sel_ids + static_cast<size_t>(tid) * K;
    float*   ws  = sel_weights + static_cast<size_t>(tid) * K;
    const bool vel_conv = (tok_vel != nullptr && vel_tau > 0.0f && tok_vel[tid] < vel_tau);
    int k_prot = vel_conv ? vel_keep_min : keep_min;
    if (k_prot < 1) k_prot = 1;
    if (k_prot > K) k_prot = K;
    bool pruned_any = false;
    float sum_kept = 0.0f;
    for (int k = 0; k < K; ++k) {
      const int e = ids[k];
      const float w = ws[k];
      const bool is_singleton = (e >= 0 && e < n_experts && e < 512 && s_cnt[e] == 1);
      const bool drop = (k >= k_prot && is_singleton && (vel_conv || w < eps));
      if (drop) {
        ids[k] = -1;
        ws[k]  = 0.0f;
        pruned_any = true;
      } else if (e >= 0) {
        sum_kept += w;
      }
    }
    if (pruned_any && sum_kept > 1e-6f) {
      const float inv = 1.0f / sum_kept;
      for (int k = 0; k < K; ++k) {
        if (ids[k] >= 0) ws[k] *= inv;
      }
    }
  }
}

#endif  // STRATA_GPU
#endif  // QWEN_FLASH_SEC_MOE_KERNELS

#ifdef QWEN_FLASH_SEC_MOE_HYBRID_REDUCE
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD) && STRATA_HAS_Q38_CPU_MOE
// Combines unweighted GPU-hit expert outputs in moe_down_tmp ([M, K_exp, H])
// with the weighted CPU-cold partial sum in cpu_partial ([M, H]) into out ([M, H]).
// Entries with miss_mask[m * K_exp + k] != 0 are skipped so stale slots are never read.
static __global__ void k_moe_reduce_hits_add_cpu(
    const float* __restrict__ moe_down_tmp,
    const float* __restrict__ sel_weights,
    const uint8_t* __restrict__ miss_mask,
    const float* __restrict__ cpu_partial,
    float* __restrict__ out,
    int32_t K_exp, int32_t H, int32_t M, int32_t has_gpu_hits) {
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  const int32_t i4 = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                     static_cast<int32_t>(threadIdx.x);
  const int32_t h4 = H >> 2;
  if (m >= M || i4 >= h4) return;
  const float4 c = reinterpret_cast<const float4*>(cpu_partial)[static_cast<size_t>(m) * h4 + i4];
  float s0 = c.x, s1 = c.y, s2 = c.z, s3 = c.w;
  if (has_gpu_hits) {
    const size_t base_mk = static_cast<size_t>(m) * K_exp;
    for (int32_t k = 0; k < K_exp; ++k) {
      if (miss_mask[base_mk + k]) continue;
      const float w = sel_weights[base_mk + k];
      const float4 v = reinterpret_cast<const float4*>(moe_down_tmp)[(base_mk + k) * h4 + i4];
      s0 += w * v.x;
      s1 += w * v.y;
      s2 += w * v.z;
      s3 += w * v.w;
    }
  }
  reinterpret_cast<float4*>(out)[static_cast<size_t>(m) * h4 + i4] = make_float4(s0, s1, s2, s3);
}
#endif
#endif  // QWEN_FLASH_SEC_MOE_HYBRID_REDUCE

#ifdef QWEN_FLASH_SEC_MOE_SHEXP_W3
#ifdef STRATA_GPU
  inline bool launch_shexp_batch(const ResolvedLayer& L, int32_t M, cudaStream_t st = nullptr,
                                 bool skip_x_conv = false, bool force_q8_1 = false,
                                 bool mixed_is_bf16 = false, bool want_out_f16 = false,
                                 bool gate_already_done = false,
                                 const __half* mixed_h = nullptr,
                                 int32_t eff_dense_nv_min_m = -1,
                                 float mixed_nv_s2 = 0.0f,
                                 void* hip_ac_scratch = nullptr,
                                 const uint8_t* w3_xq_override = nullptr,
                                 const float*   w3_xs_override = nullptr,
                                 uint8_t*       w3_scratch_override = nullptr,
                                 const LoopLayerLoras* loop_loras = nullptr,
                                 bool shexp_group_stage1_ready = false) {
    cudaStream_t s = st ? st : stream;
    const bool use_s2_lane     = (s != stream);
    cublasHandle_t disp_cublas = use_s2_lane ? nullptr : cublas;
    __half* disp_fp16_w        = use_s2_lane ? nullptr : d_fp16_w;
    __half* disp_fp16_x        = use_s2_lane ? nullptr : d_fp16_x;
#ifndef STRATA_HIP_AMD
    (void)hip_ac_scratch;
#endif
#if (!defined(STRATA_HAS_BLACKWELL_FP4) || (STRATA_HAS_BLACKWELL_FP4 == 0)) && !defined(STRATA_HIP_AMD)
    (void)w3_xq_override; (void)w3_xs_override; (void)w3_scratch_override;
#endif
    const int32_t d_nv_min = (eff_dense_nv_min_m > 0) ? eff_dense_nv_min_m : dense_nvfp4_mma_min_m;
    bool gate_fused = gate_already_done;
    bool out_is_f16 = false;
    // Only route into dispatch_shexp_fast_q8_1_cuda for qtypes it actually implements;
    // otherwise (e.g. BF16/F16/F32 shared experts in plain nvidia-Qwen4-NVFP4) its switch
    // hits default: break and leaves d_shexp_out stale on M=1..11 decode!
    const bool shexp_fast_dp4a_ok =
        ((L.ffn_gate_shexp.qtype == GGML_Q6_K || L.ffn_gate_shexp.qtype == GGML_Q8_0 ||
          L.ffn_gate_shexp.qtype == GGML_Q5_0) &&
         L.ffn_gate_shexp.qtype == L.ffn_up_shexp.qtype &&
         (L.ffn_down_shexp.qtype == GGML_Q6_K || L.ffn_down_shexp.qtype == GGML_Q8_0 ||
          L.ffn_down_shexp.qtype == GGML_Q5_0));
    const bool shexp_fast_nv_ok =
        (L.ffn_gate_shexp.qtype == GGML_NVFP4 && L.ffn_up_shexp.qtype == GGML_NVFP4 &&
         (L.ffn_down_shexp.qtype == GGML_NVFP4 || L.ffn_down_shexp.qtype == GGML_F16 ||
          L.ffn_down_shexp.qtype == GGML_BF16 || L.ffn_down_shexp.qtype == GGML_F32 ||
          (L.ffn_down_shexp.qtype == GGML_Q8_0 && (L.ffn_down_shexp.cols & 31) == 0 &&
           (8u * (2u * static_cast<size_t>(L.ffn_down_shexp.cols) +
                  static_cast<size_t>(L.ffn_down_shexp.cols >> 5) * sizeof(float2))) <= 40960u)));
#ifdef STRATA_HIP_AMD
    const bool shexp_fast_i4h_ok =
        (L.ffn_gate_shexp.qtype == GGML_I4_H && L.ffn_up_shexp.qtype == GGML_I4_H &&
         L.ffn_down_shexp.qtype == GGML_I4_H &&
         (L.ffn_gate_shexp.cols & 127) == 0 && (L.ffn_down_shexp.cols & 127) == 0 &&
         (L.ffn_gate_shexp.row_bytes & 15) == 0 && (L.ffn_up_shexp.row_bytes & 15) == 0 &&
         (L.ffn_down_shexp.row_bytes & 15) == 0 &&
         (reinterpret_cast<uintptr_t>(L.ffn_gate_shexp.ptr) & 15) == 0 &&
         (reinterpret_cast<uintptr_t>(L.ffn_up_shexp.ptr) & 15) == 0 &&
         (reinterpret_cast<uintptr_t>(L.ffn_down_shexp.ptr) & 15) == 0);
#else
    constexpr bool shexp_fast_i4h_ok = false;
#endif
    const bool shexp_fast_unsupported = (!shexp_fast_dp4a_ok && !shexp_fast_nv_ok && !shexp_fast_i4h_ok);
    // [O5b-FIX mirror] Same fused-vs-unfused dispatch cliff exists when loop_loras->any_shexp flips
    // from false (tau=0 / omitted) to true (tau>0). Also note neutr-engine currently lacks NeuTR's
    // [Wave 26] M>=256 cuBLASLt parity block and sh_dn_f16in_ok FP16 down-proj parity path.
    static const bool shexp_force_parity_unfused = []() {
      const char* ev = getenv("STRATA_SHEXP_PARITY_UNFUSED");
      return (ev && atoi(ev) != 0);
    }();
    if ((loop_loras != nullptr && loop_loras->any_shexp) ||
        (shexp_force_parity_unfused && M < 256)) {
      // Exact LoRA-adapted Shared Expert: stacked gate+up LoRA BEFORE SwiGLU, down LoRA AFTER down proj!
      // When s == copy_stream (overlap_shexp), isolates onto Lane-2 (_s2) scratch & cublas_s2 with ZERO races!
      // Defense-in-depth (Q4): never invoke cublas_s2 on copy_stream for M > kLoopSmallMMax during stream capture.
      const bool s2_cublas_blocked = (use_s2_lane && M > kLoopSmallMMax && is_stream_capturing(s));
      cublasHandle_t sh_cublas   = use_s2_lane ? (s2_cublas_blocked ? nullptr : loop_pack.cublas_s2) : cublas;
      const NVFP4Mat nv_in = (!use_s2_lane && has_blackwell_fp4_tc && M >= d_nv_min) ? nv_mixed : NVFP4Mat{};
      const Q8_1Mat q_in = force_q8_1 ? Q8_1Mat{q_mixed.q, nullptr, q_mixed.ds32, q_mixed.cols} : q_mixed;
      const bool sh_g_rb_ok = ((L.ffn_gate_shexp.p6_dense_active != 0u && !strata_no_fp4_prefill())
          ? ((L.ffn_gate_shexp.cols & 255) == 0) : ((L.ffn_gate_shexp.row_bytes & 15) == 0));
      const bool sh_u_rb_ok = ((L.ffn_up_shexp.p6_dense_active != 0u && !strata_no_fp4_prefill())
          ? ((L.ffn_up_shexp.cols & 255) == 0) : ((L.ffn_up_shexp.row_bytes & 15) == 0));
      if (mixed_h != nullptr &&
          L.ffn_gate_shexp.qtype == GGML_NVFP4 && L.ffn_up_shexp.qtype == GGML_NVFP4 &&
          (L.ffn_gate_shexp.cols & 63) == 0 && sh_g_rb_ok && sh_u_rb_ok) {
        dispatch_multi_nvfp4_f16in_cuda(
            &L.ffn_gate_shexp, d_shexp_g, &L.ffn_up_shexp, d_shexp_u,
            nullptr, nullptr, nullptr, nullptr, mixed_h, M, 1.0f, s);
      } else {
        dispatch_dual_gemm_q8_1_cuda(
            L.ffn_gate_shexp, d_shexp_g, L.ffn_up_shexp, d_shexp_u,
            q_in, d_mixed, M, 1.0f, s, disp_cublas, disp_fp16_w, disp_fp16_x,
            skip_x_conv, nv_in, d_nv_min, false, mixed_is_bf16);
      }
      if (shexp_group_stage1_ready && !use_s2_lane && loop_loras->groups[LG_FFN_IN].active()) {
        const auto& grp = loop_loras->groups[LG_FFN_IN];
        loop_pack.apply_lora_group_stage2_proj<0, true>(loop_loras, grp, LP_FFN_GATE_SHEXP, d_shexp_g, M, sh_cublas, s, nullptr, false);
        loop_pack.apply_lora_group_stage2_proj<0, true>(loop_loras, grp, LP_FFN_UP_SHEXP,   d_shexp_u, M, sh_cublas, s, nullptr, false);
      } else {
        if (mixed_is_bf16) loop_pack.apply_lora_pair_shexp<2, 0>(loop_loras, d_mixed, d_shexp_g, d_shexp_u, M, sh_cublas, s, use_s2_lane);
        else               loop_pack.apply_lora_pair_shexp<0, 0>(loop_loras, d_mixed, d_shexp_g, d_shexp_u, M, sh_cublas, s, use_s2_lane);
      }
      k_swiglu_f32_batch<<<dim3((cfg.shexp_inter + 255) / 256, M), 256, 0, s>>>(
          d_shexp_g, d_shexp_u, d_shexp_g, cfg.shexp_inter, M, cfg.is_neutr, d_tbl, d_excess, d_tail);
      NVFP4Mat nv_ac{};
      if (!use_s2_lane && has_blackwell_fp4_tc && M >= d_nv_min && L.ffn_down_shexp.qtype == GGML_NVFP4) {
        launch_quant_nvfp4(d_shexp_g, nv_shexp_act, cfg.shexp_inter, M, s);
        nv_ac = nv_shexp_act;
      } else if ((M < 12 || disp_cublas == nullptr || disp_fp16_w == nullptr || disp_fp16_x == nullptr) &&
                 qtype_supports_dp4a(L.ffn_down_shexp.qtype)) {
        launch_quant_q8_1(d_shexp_g, q_shexp_act, cfg.shexp_inter, M, s);
      }
      dispatch_gemm_q8_1_cuda(L.ffn_down_shexp, q_shexp_act, d_shexp_g, M, d_shexp_out, 1.0f, s, disp_cublas, disp_fp16_w, disp_fp16_x, false, nv_ac, d_nv_min);
      loop_pack.apply_lora<0, 0>(loop_loras, LP_FFN_DOWN_SHEXP, d_shexp_g, d_shexp_out, M, sh_cublas, s, use_s2_lane);
      if (!gate_fused) {
        k_shexp_gate_scalar<<<M, 256, 0, s>>>(
            L.ffn_gate_inp_shexp, d_mixed, cfg.hidden, M, d_shexp_gate_s,
            cfg.is_neutr, d_tbl, d_excess, d_tail,
            mixed_is_bf16 ? reinterpret_cast<const __nv_bfloat16*>(d_mixed) : nullptr);
      }
      return false;
    }
#if (defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0)) || defined(STRATA_HIP_AMD)
    // Wave V14.3: 2-kernel fused W3 Shared Expert (replaces 9 launches/layer -> 2 launches, 100% copy_stream isolated!)
    if (M <= 32 && !mixed_is_bf16 &&
        is_w3_qtype(L.ffn_gate_shexp.qtype) && is_w3_qtype(L.ffn_up_shexp.qtype) && is_w3_qtype(L.ffn_down_shexp.qtype) &&
        L.ffn_gate_shexp.qtype == L.ffn_up_shexp.qtype &&
        L.ffn_gate_shexp.rows == L.ffn_up_shexp.rows && L.ffn_gate_shexp.cols == L.ffn_up_shexp.cols &&
        (L.ffn_gate_shexp.rows & 31) == 0 && (L.ffn_gate_shexp.cols & 127) == 0 &&
        (L.ffn_down_shexp.rows & 31) == 0 && (L.ffn_down_shexp.cols & 127) == 0 &&
        L.ffn_down_shexp.cols == L.ffn_gate_shexp.rows &&
        (w3_scratch_override != nullptr || disp_fp16_x != nullptr)) {
      const int32_t K_in = L.ffn_gate_shexp.cols;
      const int32_t N_sh = L.ffn_gate_shexp.rows;
      auto align256_s = [](size_t v) -> size_t { return (v + 255u) & ~size_t(255u); };
      uint8_t* sc_base = w3_scratch_override ? w3_scratch_override : reinterpret_cast<uint8_t*>(disp_fp16_x);
      const uint8_t* xq_in_p = nullptr;
      const float*   xs_in_p = nullptr;
      size_t off_hq = 0u;
      if (w3_xq_override != nullptr && w3_xs_override != nullptr) {
        xq_in_p = w3_xq_override;
        xs_in_p = w3_xs_override;
        off_hq = 0u;
      } else {
        const size_t xq_b = align256_s(static_cast<size_t>(M) * static_cast<size_t>(K_in));
        const size_t xs_b = align256_s(static_cast<size_t>(M) * static_cast<size_t>(K_in >> 5) * sizeof(float));
        if (skip_x_conv && disp_fp16_x != nullptr) {
          xq_in_p = reinterpret_cast<const uint8_t*>(disp_fp16_x);
          xs_in_p = reinterpret_cast<const float*>(xq_in_p + xq_b);
          off_hq = (sc_base == reinterpret_cast<uint8_t*>(disp_fp16_x)) ? (xq_b + xs_b) : 0u;
        } else {
          uint8_t* xq_w = sc_base;
          float*   xs_w = reinterpret_cast<float*>(sc_base + xq_b);
          launch_quant_f32_to_e4m3_g32(d_mixed, xq_w, xs_w, M, K_in, s);
          xq_in_p = xq_w;
          xs_in_p = xs_w;
          off_hq = xq_b + xs_b;
        }
      }
      const size_t hq_b = align256_s(static_cast<size_t>(M) * static_cast<size_t>(N_sh));
      const size_t hs_b = align256_s(static_cast<size_t>(M) * static_cast<size_t>(N_sh >> 5) * sizeof(float));
      uint8_t* hq_p = sc_base + off_hq;
      float*   hs_p = reinterpret_cast<float*>(hq_p + hq_b);
      __half*  part_p = reinterpret_cast<__half*>(hq_p + hq_b + hs_b);

      const uint32_t *pg = nullptr, *pu = nullptr;
      const uint8_t  *sg = nullptr, *su = nullptr;
      const float    *rg = nullptr, *ru = nullptr;
      int32_t Pg = 3, Pu = 3;
      uint32_t lo_g = kW3LutLoMain, hi_g = kW3LutHiMain, lo_u = kW3LutLoMain, hi_u = kW3LutHiMain;
      w3_mat_ptrs(L.ffn_gate_shexp, pg, sg, rg, Pg, lo_g, hi_g);
      w3_mat_ptrs(L.ffn_up_shexp,   pu, su, ru, Pu, lo_u, hi_u);

      const bool fg = (!gate_already_done && L.ffn_gate_inp_shexp != nullptr && d_shexp_gate_s != nullptr);
      const int gx_gu = (N_sh >> 5) + (fg ? 1 : 0);
      const dim3 g_gu(gx_gu, (M + 15) >> 4);
      if (Pg == 2) {
        k_w3_shexp_gu_swiglu_e4m3<16, 2><<<g_gu, 64, 0, s>>>(
            pg, sg, rg, pu, su, ru, xq_in_p, xs_in_p, hq_p, hs_p, M, N_sh, K_in, lo_g, hi_g,
            fg ? L.ffn_gate_inp_shexp : nullptr, fg ? d_mixed : nullptr, fg ? d_shexp_gate_s : nullptr,
            cfg.is_neutr, d_tbl, d_excess, d_tail);
      } else {
        k_w3_shexp_gu_swiglu_e4m3<16, 3><<<g_gu, 64, 0, s>>>(
            pg, sg, rg, pu, su, ru, xq_in_p, xs_in_p, hq_p, hs_p, M, N_sh, K_in, lo_g, hi_g,
            fg ? L.ffn_gate_inp_shexp : nullptr, fg ? d_mixed : nullptr, fg ? d_shexp_gate_s : nullptr,
            cfg.is_neutr, d_tbl, d_excess, d_tail);
      }
      dispatch_w3_gemm_cuda(L.ffn_down_shexp, nullptr, M, d_shexp_out, 1.0f, s, part_p, true, false, hq_p, hs_p);
      return false;
    }
#endif
#ifdef STRATA_HIP_AMD
    const bool use_nv_mm = (M >= 12 && L.ffn_gate_shexp.qtype == GGML_NVFP4);
#else
    const bool use_nv_mm = (M >= 12 && (L.ffn_gate_shexp.qtype == GGML_NVFP4 || L.ffn_gate_shexp.qtype == GGML_I4_H));
#endif
#ifdef STRATA_HIP_AMD
    const bool use_fused_shexp_mma = false;
#else
    const bool use_fused_shexp_mma =
        (((M >= 12) || (mixed_h != nullptr && M >= (strata_no_f16in_m23() ? 4 : 2))) && M <= 128 && !mixed_is_bf16 &&
         !(has_blackwell_fp4_tc && M >= 64 && M >= d_nv_min) &&
         L.ffn_gate_shexp.qtype == GGML_NVFP4 && L.ffn_up_shexp.qtype == GGML_NVFP4 &&
         L.ffn_down_shexp.qtype == GGML_NVFP4 &&
         L.ffn_gate_shexp.cols <= 2560 && (L.ffn_gate_shexp.cols & 63) == 0 &&
         (L.ffn_gate_shexp.row_bytes & 15) == 0 && (L.ffn_up_shexp.row_bytes & 15) == 0);
#endif
    if (use_fused_shexp_mma) {
      const bool fg = (!gate_already_done && L.ffn_gate_inp_shexp != nullptr && d_shexp_gate_s != nullptr);
      const int n_cta = ((L.ffn_gate_shexp.rows + 15) >> 4) + (fg ? 1 : 0);
      // [LANE-B] Shared-Expert Planar-P6 dispatch flag
      const bool sh_gu_p6 = ((L.ffn_gate_shexp.p6_dense_active | L.ffn_up_shexp.p6_dense_active) != 0u);
#if (defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0))
      if (has_blackwell_fp4_tc && M <= 32 && M >= d_nv_min && nv_mixed.q != nullptr && nv_shexp_act.q != nullptr &&
          L.ffn_down_shexp.qtype == GGML_NVFP4 && (cfg.shexp_inter & 15) == 0) {
        auto launch_sh_nv = [&](auto nt_tag) {
          constexpr int NT = decltype(nt_tag)::value;
          if (sh_gu_p6) {
            k_shexp_gu_swiglu_nvfp4_mma_small<NT, true><<<n_cta, 64, 0, s>>>(
                static_cast<const uint8_t*>(L.ffn_gate_shexp.ptr), L.ffn_gate_shexp.row_bytes,
                static_cast<const uint8_t*>(L.ffn_up_shexp.ptr), L.ffn_up_shexp.row_bytes,
                L.ffn_gate_shexp.rows, L.ffn_gate_shexp.cols,
                nv_mixed, d_mixed, M, d_shexp_g,
                fg ? L.ffn_gate_inp_shexp : nullptr, fg ? d_shexp_gate_s : nullptr,
                cfg.is_neutr, d_tbl, d_excess, d_tail,
                L.ffn_gate_shexp.uniform_s2, L.ffn_up_shexp.uniform_s2,
                L.ffn_gate_shexp.p6_dense_active, L.ffn_gate_shexp.p6_dense_base_off,
                L.ffn_up_shexp.p6_dense_active, L.ffn_up_shexp.p6_dense_base_off);
          } else {
            k_shexp_gu_swiglu_nvfp4_mma_small<NT, false><<<n_cta, 64, 0, s>>>(
                static_cast<const uint8_t*>(L.ffn_gate_shexp.ptr), L.ffn_gate_shexp.row_bytes,
                static_cast<const uint8_t*>(L.ffn_up_shexp.ptr), L.ffn_up_shexp.row_bytes,
                L.ffn_gate_shexp.rows, L.ffn_gate_shexp.cols,
                nv_mixed, d_mixed, M, d_shexp_g,
                fg ? L.ffn_gate_inp_shexp : nullptr, fg ? d_shexp_gate_s : nullptr,
                cfg.is_neutr, d_tbl, d_excess, d_tail,
                L.ffn_gate_shexp.uniform_s2, L.ffn_up_shexp.uniform_s2);
          }
        };
        if (M <= 16)      launch_sh_nv(std::integral_constant<int, 2>{});
        else if (M <= 24) launch_sh_nv(std::integral_constant<int, 3>{});
        else              launch_sh_nv(std::integral_constant<int, 4>{});
        if (fg) gate_fused = true;
        launch_quant_nvfp4(d_shexp_g, nv_shexp_act, cfg.shexp_inter, M, s);
        dispatch_gemm_q8_1_cuda(L.ffn_down_shexp, q_shexp_act, d_shexp_g, M, d_shexp_out, 1.0f, s, disp_cublas, disp_fp16_w, disp_fp16_x, false, nv_shexp_act, d_nv_min);
      } else
#endif
      if (mixed_h != nullptr && M <= 128 && L.ffn_down_shexp.qtype == GGML_NVFP4 &&
          (L.ffn_down_shexp.cols & 63) == 0 && (L.ffn_down_shexp.row_bytes & 15) == 0 && d_shexp_u != nullptr) {
        // V12.7/V12.8/V12.9 Stream-isolated FP16-input K=256 Shared Expert (zero cublas/d_fp16_x touch -> safe for copy_stream overlap!)
        __half* act_h = reinterpret_cast<__half*>(d_shexp_u);
        static const bool s_shexp_ks4_on = []() {
          const char* e = std::getenv("STRATA_SHEXP_KS4");
          return !(e && (e[0] == '0' || e[0] == 'n' || e[0] == 'N'));
        }();
        const int n_gu_ks4 = (L.ffn_gate_shexp.rows + 3) >> 2;
        const int sh_cta_cap = strata_shexp_cta_cap();
        const int n_cta_ks4 = ((sh_cta_cap > 0 && sh_cta_cap < n_gu_ks4) ? sh_cta_cap : n_gu_ks4) + (fg ? 1 : 0);
        const bool use_shexp_ks4 = s_shexp_ks4_on &&
            (L.ffn_gate_shexp.rows > 0) && ((L.ffn_gate_shexp.rows & 3) == 0) &&
            (L.ffn_gate_shexp.cols >= 64) && ((L.ffn_gate_shexp.cols & 63) == 0);
        auto launch_sh_h = [&](auto nt_tag, int gy) {
          constexpr int NT = decltype(nt_tag)::value;
          if (use_shexp_ks4) {
            if (sh_gu_p6) {
              k_shexp_gu_p6_f16in_r8_ks4<NT, true><<<dim3(n_cta_ks4, gy), 128, 0, s>>>(
                  static_cast<const uint8_t*>(L.ffn_gate_shexp.ptr), L.ffn_gate_shexp.row_bytes,
                  static_cast<const uint8_t*>(L.ffn_up_shexp.ptr), L.ffn_up_shexp.row_bytes,
                  L.ffn_gate_shexp.rows, L.ffn_gate_shexp.cols,
                  mixed_h, M, act_h,
                  fg ? L.ffn_gate_inp_shexp : nullptr, fg ? d_shexp_gate_s : nullptr,
                  cfg.is_neutr, d_tbl, d_excess, d_tail,
                  L.ffn_gate_shexp.uniform_s2, L.ffn_up_shexp.uniform_s2,
                  L.ffn_gate_shexp.p6_dense_active, L.ffn_gate_shexp.p6_dense_base_off,
                  L.ffn_up_shexp.p6_dense_active, L.ffn_up_shexp.p6_dense_base_off);
            } else {
              k_shexp_gu_p6_f16in_r8_ks4<NT, false><<<dim3(n_cta_ks4, gy), 128, 0, s>>>(
                  static_cast<const uint8_t*>(L.ffn_gate_shexp.ptr), L.ffn_gate_shexp.row_bytes,
                  static_cast<const uint8_t*>(L.ffn_up_shexp.ptr), L.ffn_up_shexp.row_bytes,
                  L.ffn_gate_shexp.rows, L.ffn_gate_shexp.cols,
                  mixed_h, M, act_h,
                  fg ? L.ffn_gate_inp_shexp : nullptr, fg ? d_shexp_gate_s : nullptr,
                  cfg.is_neutr, d_tbl, d_excess, d_tail,
                  L.ffn_gate_shexp.uniform_s2, L.ffn_up_shexp.uniform_s2);
            }
          } else if (sh_gu_p6) {
            k_shexp_gu_f16in_k256_t<NT, true><<<dim3(n_cta, gy), 64, 0, s>>>(
                static_cast<const uint8_t*>(L.ffn_gate_shexp.ptr), L.ffn_gate_shexp.row_bytes,
                static_cast<const uint8_t*>(L.ffn_up_shexp.ptr), L.ffn_up_shexp.row_bytes,
                L.ffn_gate_shexp.rows, L.ffn_gate_shexp.cols,
                mixed_h, M, act_h,
                fg ? L.ffn_gate_inp_shexp : nullptr, fg ? d_shexp_gate_s : nullptr,
                cfg.is_neutr, d_tbl, d_excess, d_tail,
                L.ffn_gate_shexp.uniform_s2, L.ffn_up_shexp.uniform_s2,
                L.ffn_gate_shexp.p6_dense_active, L.ffn_gate_shexp.p6_dense_base_off,
                L.ffn_up_shexp.p6_dense_active, L.ffn_up_shexp.p6_dense_base_off);
          } else {
            k_shexp_gu_f16in_k256_t<NT, false><<<dim3(n_cta, gy), 64, 0, s>>>(
                static_cast<const uint8_t*>(L.ffn_gate_shexp.ptr), L.ffn_gate_shexp.row_bytes,
                static_cast<const uint8_t*>(L.ffn_up_shexp.ptr), L.ffn_up_shexp.row_bytes,
                L.ffn_gate_shexp.rows, L.ffn_gate_shexp.cols,
                mixed_h, M, act_h,
                fg ? L.ffn_gate_inp_shexp : nullptr, fg ? d_shexp_gate_s : nullptr,
                cfg.is_neutr, d_tbl, d_excess, d_tail,
                L.ffn_gate_shexp.uniform_s2, L.ffn_up_shexp.uniform_s2);
          }
        };
        if (M <= 8)       launch_sh_h(std::integral_constant<int, 1>{}, 1);
        else if (M <= 16) launch_sh_h(std::integral_constant<int, 2>{}, 1);
        else if (M <= 24) launch_sh_h(std::integral_constant<int, 3>{}, 1);
        else if (M <= 32) launch_sh_h(std::integral_constant<int, 4>{}, 1);
        else if (M <= 40) launch_sh_h(std::integral_constant<int, 5>{}, 1);
        else if (strata_qwen_effective_num_sms() >= 80) launch_sh_h(std::integral_constant<int, 4>{}, (M + 31) / 32);
        else              launch_sh_h(std::integral_constant<int, 3>{}, (M + 23) / 24);
        if (fg) gate_fused = true;
        dispatch_multi_nvfp4_f16in_cuda(&L.ffn_down_shexp, d_shexp_out, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, act_h, M, 1.0f, s);
      } else {
        auto launch_sh_mma = [&](auto nt_tag, int gy) {
          constexpr int NT = decltype(nt_tag)::value;
          if (sh_gu_p6) {
            k_shexp_gu_swiglu_nvfp4_f16_mma_t<NT, true><<<dim3(n_cta, gy), 64, 0, s>>>(
                static_cast<const uint8_t*>(L.ffn_gate_shexp.ptr), L.ffn_gate_shexp.row_bytes,
                static_cast<const uint8_t*>(L.ffn_up_shexp.ptr), L.ffn_up_shexp.row_bytes,
                L.ffn_gate_shexp.rows, L.ffn_gate_shexp.cols,
                d_mixed, M, d_shexp_g,
                fg ? L.ffn_gate_inp_shexp : nullptr, fg ? d_shexp_gate_s : nullptr,
                cfg.is_neutr, d_tbl, d_excess, d_tail,
                L.ffn_gate_shexp.uniform_s2, L.ffn_up_shexp.uniform_s2,
                L.ffn_gate_shexp.p6_dense_active, L.ffn_gate_shexp.p6_dense_base_off,
                L.ffn_up_shexp.p6_dense_active, L.ffn_up_shexp.p6_dense_base_off);
          } else {
            k_shexp_gu_swiglu_nvfp4_f16_mma_t<NT, false><<<dim3(n_cta, gy), 64, 0, s>>>(
                static_cast<const uint8_t*>(L.ffn_gate_shexp.ptr), L.ffn_gate_shexp.row_bytes,
                static_cast<const uint8_t*>(L.ffn_up_shexp.ptr), L.ffn_up_shexp.row_bytes,
                L.ffn_gate_shexp.rows, L.ffn_gate_shexp.cols,
                d_mixed, M, d_shexp_g,
                fg ? L.ffn_gate_inp_shexp : nullptr, fg ? d_shexp_gate_s : nullptr,
                cfg.is_neutr, d_tbl, d_excess, d_tail,
                L.ffn_gate_shexp.uniform_s2, L.ffn_up_shexp.uniform_s2);
          }
        };
        if (M <= 16)      launch_sh_mma(std::integral_constant<int, 2>{}, 1);
        else if (M <= 24) launch_sh_mma(std::integral_constant<int, 3>{}, 1);
        else              launch_sh_mma(std::integral_constant<int, 4>{}, (M + 31) / 32);
        if (fg) gate_fused = true;
        dispatch_gemm_q8_1_cuda(L.ffn_down_shexp, q_shexp_act, d_shexp_g, M, d_shexp_out, 1.0f, s, disp_cublas, disp_fp16_w, disp_fp16_x, false, NVFP4Mat{}, d_nv_min);
      }
    } else if (((v135_lt_mask & 16) != 0) && v124_prefill_enabled && has_blackwell_fp4_tc && s == stream &&
               cublas_lt != nullptr && d_cublas_ws != nullptr && d_fp16_w != nullptr && d_fp16_x != nullptr &&
               M >= 256 && (M & 15) == 0 && M >= d_nv_min && mixed_nv_s2 > 0.0f &&
               L.ffn_gate_shexp.qtype == GGML_NVFP4 && L.ffn_up_shexp.qtype == GGML_NVFP4 &&
               L.ffn_down_shexp.qtype == GGML_NVFP4 &&
               L.ffn_gate_shexp.uniform_s2 > 0.0f && L.ffn_up_shexp.uniform_s2 > 0.0f &&
               L.ffn_down_shexp.uniform_s2 > 0.0f && (cfg.shexp_inter & 63) == 0 &&
               nv_mixed.q != nullptr && nv_shexp_act.q != nullptr && d_shexp_g != nullptr && d_shexp_u != nullptr &&
               dispatch_gemm_nvfp4_lt_cuda(cublas_lt, d_cublas_ws, 32ULL << 20, L.ffn_gate_shexp, nv_mixed, mixed_nv_s2, M,
                                           reinterpret_cast<__nv_bfloat16*>(d_shexp_g), CUDA_R_16BF, 1.0f, d_fp16_w, d_fp16_x, s, false) &&
               dispatch_gemm_nvfp4_lt_cuda(cublas_lt, d_cublas_ws, 32ULL << 20, L.ffn_up_shexp, nv_mixed, mixed_nv_s2, M,
                                           reinterpret_cast<__nv_bfloat16*>(d_shexp_u), CUDA_R_16BF, 1.0f, d_fp16_w, d_fp16_x, s, true)) {
#if (defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0))
      const float sh_s2 = strata_v125_moe_nv_s2();
      const size_t n_b16 = static_cast<size_t>(M) * (cfg.shexp_inter >> 4);
      const int g_sw = std::min<int>(384, std::max<int>(48, static_cast<int>((n_b16 + 255u) / 256u)));
      k_swiglu_bf16_to_nvfp4<<<g_sw, 256, 0, s>>>(
          reinterpret_cast<const __nv_bfloat16*>(d_shexp_g), reinterpret_cast<const __nv_bfloat16*>(d_shexp_u),
          nv_shexp_act, cfg.shexp_inter, M, sh_s2, cfg.is_neutr, d_tbl, d_excess, d_tail);
      if (want_out_f16 && dispatch_gemm_nvfp4_lt_cuda(
              cublas_lt, d_cublas_ws, 32ULL << 20, L.ffn_down_shexp, nv_shexp_act, sh_s2, M,
              reinterpret_cast<__half*>(d_shexp_out), CUDA_R_16F, 1.0f, d_fp16_w, d_fp16_x, s, false)) {
        out_is_f16 = true;
      } else if (!want_out_f16 && dispatch_gemm_nvfp4_lt_cuda(
                     cublas_lt, d_cublas_ws, 32ULL << 20, L.ffn_down_shexp, nv_shexp_act, sh_s2, M,
                     d_shexp_out, CUDA_R_32F, 1.0f, d_fp16_w, d_fp16_x, s, false)) {
        out_is_f16 = false;
      } else if (want_out_f16 && dispatch_gemm_nvfp4_f16_out_cuda(
                     L.ffn_down_shexp, nv_shexp_act, M, reinterpret_cast<__half*>(d_shexp_out), 1.0f, s)) {
        out_is_f16 = true;
      } else {
        dispatch_gemm_q8_1_cuda(L.ffn_down_shexp, q_shexp_act, d_shexp_g, M, d_shexp_out, 1.0f, s, disp_cublas, disp_fp16_w, disp_fp16_x, false, nv_shexp_act, d_nv_min);
      }
#endif
    } else if (v124_prefill_enabled && has_blackwell_fp4_tc && M >= 64 && M >= d_nv_min &&
               L.ffn_gate_shexp.qtype == GGML_NVFP4 && L.ffn_up_shexp.qtype == GGML_NVFP4 &&
               L.ffn_down_shexp.qtype == GGML_NVFP4 && (cfg.shexp_inter & 15) == 0 &&
               nv_mixed.q != nullptr && nv_shexp_act.q != nullptr &&
               dispatch_shexp_gu_swiglu_nvfp4_f16_cuda(
                   L.ffn_gate_shexp, L.ffn_up_shexp, nv_mixed, M, reinterpret_cast<__half*>(d_shexp_g),
                   cfg.is_neutr, d_tbl, d_excess, d_tail, s,
                   (v125_fused_moe_nv && strata_v125_moe_nv_s2_explicit() && (cfg.shexp_inter & 63) == 0) ? nv_shexp_act : NVFP4Mat{})) {
#if (defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0))
      if (!(v125_fused_moe_nv && strata_v125_moe_nv_s2_explicit() && (cfg.shexp_inter & 63) == 0)) {
        k_quant_nvfp4_entries_f16_v3<<<(M + 7) / 8, 256, 0, s>>>(
            reinterpret_cast<const __half*>(d_shexp_g), nv_shexp_act, nullptr, cfg.shexp_inter, M);
      }
#endif
      if (want_out_f16 && dispatch_gemm_nvfp4_f16_out_cuda(
              L.ffn_down_shexp, nv_shexp_act, M, reinterpret_cast<__half*>(d_shexp_out), 1.0f, s)) {
        out_is_f16 = true;
      } else {
        dispatch_gemm_q8_1_cuda(L.ffn_down_shexp, q_shexp_act, d_shexp_g, M, d_shexp_out, 1.0f, s, disp_cublas, disp_fp16_w, disp_fp16_x, false, nv_shexp_act, d_nv_min);
      }
#ifdef STRATA_HIP_AMD
    } else if (M >= 12 && L.ffn_gate_shexp.qtype == GGML_I4_H && L.ffn_up_shexp.qtype == GGML_I4_H &&
               L.ffn_down_shexp.qtype == GGML_I4_H && d_fp16_x != nullptr && d_shexp_g != nullptr &&
               (L.ffn_gate_shexp.cols & 255) == 0 && (L.ffn_down_shexp.cols & 127) == 0 &&
               L.ffn_down_shexp.cols <= 1024 && (L.ffn_gate_shexp.row_bytes & 15) == 0 &&
               (L.ffn_up_shexp.row_bytes & 15) == 0 && (L.ffn_down_shexp.row_bytes & 15) == 0) {
      // Stage 6 Wave 2 Fused Shared-Expert Gate+Up+SwiGLU + H128 Quant + Turbo Down (FP16 out!) + Fast Gate Scalar!
      const int K_in = L.ffn_gate_shexp.cols;
      const size_t qx_bytes = ((static_cast<size_t>(M) * K_in >> 1) + 15u) & ~size_t(15u);
      uint32_t* x_q = reinterpret_cast<uint32_t*>(d_fp16_x);
      _Float16* x_s = reinterpret_cast<_Float16*>(reinterpret_cast<uint8_t*>(d_fp16_x) + qx_bytes);
      if (!skip_x_conv) {
        if (mixed_is_bf16) k_rdna35_quant_act_to_i4h_256_1sc<false, true> <<<M, 256, 0, s>>>(d_mixed, x_q, x_s, M, K_in);
        else               k_rdna35_quant_act_to_i4h_256_1sc<false, false><<<M, 256, 0, s>>>(d_mixed, x_q, x_s, M, K_in);
      }
      _Float16* act_h = reinterpret_cast<_Float16*>(d_shexp_g);
      dim3 g_gu((cfg.shexp_inter + 63) >> 6, (M + 95) / 96);
      k_rdna35_shexp_gu_swiglu_i4h_1sc<<<g_gu, 256, 0, s>>>(
          L.ffn_gate_shexp.ptr, L.ffn_gate_shexp.row_bytes,
          L.ffn_up_shexp.ptr, L.ffn_up_shexp.row_bytes,
          cfg.shexp_inter, K_in, x_q, x_s, M, act_h,
          cfg.is_neutr, d_tbl, d_excess, d_tail);
      void* ac_buf = (hip_ac_scratch != nullptr) ? hip_ac_scratch : static_cast<void*>(d_fp16_x);
      const size_t qa_bytes = ((static_cast<size_t>(M) * cfg.shexp_inter >> 1) + 15u) & ~size_t(15u);
      uint32_t* ac_q = reinterpret_cast<uint32_t*>(ac_buf);
      _Float16* ac_s = reinterpret_cast<_Float16*>(reinterpret_cast<uint8_t*>(ac_buf) + qa_bytes);
      if ((cfg.shexp_inter & 255) == 0) {
        k_rdna35_quant_act_to_i4h_256_1sc<true, false><<<M, 256, 0, s>>>(act_h, ac_q, ac_s, M, cfg.shexp_inter);
      } else {
        k_rdna35_quant_act_to_i4h_1sc<true><<<(M + 7) >> 3, 256, 0, s>>>(act_h, ac_q, ac_s, M, cfg.shexp_inter);
      }
      const bool dn_f16 = want_out_f16;
      dispatch_gemm_q8_1_cuda(L.ffn_down_shexp, q_shexp_act, d_shexp_g, M, d_shexp_out, 1.0f, s, cublas, d_fp16_w, reinterpret_cast<__half*>(ac_buf), true, NVFP4Mat{}, d_nv_min, dn_f16);
      out_is_f16 = dn_f16;
      if (!gate_fused && L.ffn_gate_inp_shexp != nullptr && d_shexp_gate_s != nullptr && cfg.hidden <= 2560 && (cfg.hidden & 7) == 0) {
        if (mixed_is_bf16) {
          k_rdna35_shexp_gate_scalar<true><<<(M + 7) >> 3, 256, 0, s>>>(
              L.ffn_gate_inp_shexp, d_mixed, cfg.hidden, M, d_shexp_gate_s, cfg.is_neutr, d_tbl, d_excess, d_tail);
        } else {
          k_rdna35_shexp_gate_scalar<false><<<(M + 7) >> 3, 256, 0, s>>>(
              L.ffn_gate_inp_shexp, d_mixed, cfg.hidden, M, d_shexp_gate_s, cfg.is_neutr, d_tbl, d_excess, d_tail);
        }
        gate_fused = true;
      }
    } else if (M >= 256 && w3_fp4_prefill_enabled() &&
               L.ffn_gate_shexp.qtype == GGML_W3 && L.ffn_up_shexp.qtype == GGML_W3 && L.ffn_down_shexp.qtype == GGML_W3 &&
               d_fp16_w != nullptr && d_fp16_x != nullptr && d_shexp_g != nullptr &&
               (L.ffn_gate_shexp.rows & 31) == 0 && (L.ffn_gate_shexp.cols & 255) == 0 &&
               (L.ffn_up_shexp.rows & 31) == 0 && (L.ffn_up_shexp.cols & 255) == 0 &&
               (L.ffn_down_shexp.rows & 31) == 0 && (L.ffn_down_shexp.cols & 127) == 0 &&
               L.ffn_down_shexp.cols <= 1024 &&
               (static_cast<size_t>(cfg.shexp_inter) * i4h_row_bytes(L.ffn_gate_shexp.cols) * 2u +
                static_cast<size_t>(L.ffn_down_shexp.rows) * i4h_row_bytes(cfg.shexp_inter) + 1024u) <= (8ULL << 20)) {
      // Strix Halo V14.7: On-the-fly W3 -> I4_H Shared Expert in upper 8 MiB of d_fp16_w (64..72 MiB)!
      // 100% isolated from MoE d_fp16_w[0..64 MiB] -> runs overlapped on copy_stream!
      const int32_t K_in = L.ffn_gate_shexp.cols;
      const int32_t N_sh = cfg.shexp_inter;
      const int32_t rb_gu = i4h_row_bytes(K_in);
      const int32_t rb_dn = i4h_row_bytes(N_sh);
      const size_t gu_b = (static_cast<size_t>(N_sh) * rb_gu + 255u) & ~size_t(255u);
      uint8_t* sh_gate_i4h = reinterpret_cast<uint8_t*>(d_fp16_w) + (64ULL << 20);
      uint8_t* sh_up_i4h   = sh_gate_i4h + gu_b;
      uint8_t* sh_dn_i4h   = sh_up_i4h + gu_b;
      launch_rdna35_w3_to_i4h(L.ffn_gate_shexp, sh_gate_i4h, s);
      launch_rdna35_w3_to_i4h(L.ffn_up_shexp,   sh_up_i4h,   s);
      launch_rdna35_w3_to_i4h(L.ffn_down_shexp, sh_dn_i4h,   s);

      const size_t qx_bytes = ((static_cast<size_t>(M) * K_in >> 1) + 15u) & ~size_t(15u);
      uint32_t* x_q = reinterpret_cast<uint32_t*>(d_fp16_x);
      _Float16* x_s = reinterpret_cast<_Float16*>(reinterpret_cast<uint8_t*>(d_fp16_x) + qx_bytes);
      if (!skip_x_conv) {
        if (mixed_is_bf16) k_rdna35_quant_act_to_i4h_256_1sc<false, true> <<<M, 256, 0, s>>>(d_mixed, x_q, x_s, M, K_in);
        else               k_rdna35_quant_act_to_i4h_256_1sc<false, false><<<M, 256, 0, s>>>(d_mixed, x_q, x_s, M, K_in);
      }
      _Float16* act_h = reinterpret_cast<_Float16*>(d_shexp_g);
      dim3 g_gu((N_sh + 63) >> 6, (M + 95) / 96);
      k_rdna35_shexp_gu_swiglu_i4h_1sc<<<g_gu, 256, 0, s>>>(
          sh_gate_i4h, rb_gu, sh_up_i4h, rb_gu, N_sh, K_in, x_q, x_s, M, act_h,
          cfg.is_neutr, d_tbl, d_excess, d_tail);
      void* ac_buf = (hip_ac_scratch != nullptr) ? hip_ac_scratch : static_cast<void*>(d_fp16_x);
      const size_t qa_bytes = ((static_cast<size_t>(M) * N_sh >> 1) + 15u) & ~size_t(15u);
      uint32_t* ac_q = reinterpret_cast<uint32_t*>(ac_buf);
      _Float16* ac_s = reinterpret_cast<_Float16*>(reinterpret_cast<uint8_t*>(ac_buf) + qa_bytes);
      if ((N_sh & 255) == 0) {
        k_rdna35_quant_act_to_i4h_256_1sc<true, false><<<M, 256, 0, s>>>(act_h, ac_q, ac_s, M, N_sh);
      } else {
        k_rdna35_quant_act_to_i4h_1sc<true><<<(M + 7) >> 3, 256, 0, s>>>(act_h, ac_q, ac_s, M, N_sh);
      }
      dim3 g_dn((L.ffn_down_shexp.rows + 255) >> 8, (M + 127) >> 7);
      if (want_out_f16) {
        k_rdna35_gemm_i4h_1sc_turbo<4, true, false><<<g_dn, 256, 0, s>>>(
            sh_dn_i4h, L.ffn_down_shexp.rows, N_sh, rb_dn, ac_q, ac_s, M, d_shexp_out, 1.0f);
      } else {
        k_rdna35_gemm_i4h_1sc_turbo<4, false, false><<<g_dn, 256, 0, s>>>(
            sh_dn_i4h, L.ffn_down_shexp.rows, N_sh, rb_dn, ac_q, ac_s, M, d_shexp_out, 1.0f);
      }
      out_is_f16 = want_out_f16;
      if (!gate_fused && L.ffn_gate_inp_shexp != nullptr && d_shexp_gate_s != nullptr && cfg.hidden <= 2560 && (cfg.hidden & 7) == 0) {
        if (mixed_is_bf16) {
          k_rdna35_shexp_gate_scalar<true><<<(M + 7) >> 3, 256, 0, s>>>(
              L.ffn_gate_inp_shexp, d_mixed, cfg.hidden, M, d_shexp_gate_s, cfg.is_neutr, d_tbl, d_excess, d_tail);
        } else {
          k_rdna35_shexp_gate_scalar<false><<<(M + 7) >> 3, 256, 0, s>>>(
              L.ffn_gate_inp_shexp, d_mixed, cfg.hidden, M, d_shexp_gate_s, cfg.is_neutr, d_tbl, d_excess, d_tail);
        }
        gate_fused = true;
      }
#endif
#if (defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0)) || defined(STRATA_HIP_AMD)
    } else if (M > 32 && !mixed_is_bf16 &&
               is_w3_qtype(L.ffn_gate_shexp.qtype) && is_w3_qtype(L.ffn_up_shexp.qtype) && is_w3_qtype(L.ffn_down_shexp.qtype) &&
               (L.ffn_gate_shexp.rows & 31) == 0 && (L.ffn_gate_shexp.cols & 127) == 0 &&
               (L.ffn_up_shexp.rows & 31) == 0 && (L.ffn_up_shexp.cols & 127) == 0 &&
               (L.ffn_down_shexp.rows & 31) == 0 && (L.ffn_down_shexp.cols & 127) == 0 &&
               disp_fp16_x != nullptr) {
#if (defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0))
      if (w3_fp4_prefill_enabled() && M >= 256 && L.ffn_gate_shexp.qtype == GGML_W3 &&
          L.ffn_up_shexp.qtype == GGML_W3 && L.ffn_down_shexp.qtype == GGML_W3 &&
          nv_mixed.q != nullptr && nv_shexp_act.q != nullptr && w3_xq_override != nullptr) {
        dispatch_w3_gemm_fp4_cuda(L.ffn_gate_shexp, nv_mixed, M, d_shexp_g, s, true);
        dispatch_w3_gemm_fp4_cuda(L.ffn_up_shexp,   nv_mixed, M, d_shexp_u, s, true);
        k_swiglu_f16_to_nvfp4_g16<<<dim3(((cfg.shexp_inter >> 4) + 15) >> 4, M), 256, 0, s>>>(
            reinterpret_cast<const __half*>(d_shexp_g), reinterpret_cast<const __half*>(d_shexp_u),
            nv_shexp_act.q, nv_shexp_act.sc, nv_shexp_act.s2, M, cfg.shexp_inter, strata_v125_moe_nv_s2(),
            cfg.is_neutr, d_tbl, d_excess, d_tail);
        dispatch_w3_gemm_fp4_cuda(L.ffn_down_shexp, nv_shexp_act, M, d_shexp_out, s, want_out_f16);
      } else
#endif
      {
        // Wave V14.6 P5: Wide W3 Shared Expert Prefill — FP16 gate/up + fused SwiGLU->E4M3/I8 + FP16 out
        dispatch_w3_gemm_cuda(L.ffn_gate_shexp, d_mixed, M, d_shexp_g, 1.0f, s, d_fp16_x, skip_x_conv, false, w3_xq_override, w3_xs_override, true);
        dispatch_w3_gemm_cuda(L.ffn_up_shexp,   d_mixed, M, d_shexp_u, 1.0f, s, d_fp16_x, true,        false, w3_xq_override, w3_xs_override, true);
        const size_t sh_xq_b = (static_cast<size_t>(M) * static_cast<size_t>(cfg.shexp_inter) + 255u) & ~size_t(255u);
        uint8_t* sh_xq = reinterpret_cast<uint8_t*>(d_fp16_x);
        float*   sh_xs = reinterpret_cast<float*>(sh_xq + sh_xq_b);
        k_swiglu_f16_to_e4m3_g32<<<dim3(((cfg.shexp_inter >> 5) + 7) >> 3, M), 256, 0, s>>>(
            reinterpret_cast<const __half*>(d_shexp_g), reinterpret_cast<const __half*>(d_shexp_u),
            sh_xq, sh_xs, M, cfg.shexp_inter, cfg.is_neutr, d_tbl, d_excess, d_tail);
        dispatch_w3_gemm_cuda(L.ffn_down_shexp, nullptr, M, d_shexp_out, 1.0f, s, d_fp16_x, true, false, sh_xq, sh_xs, want_out_f16);
      }
      out_is_f16 = want_out_f16;
#endif
#ifdef STRATA_HIP_AMD
    } else if (!mixed_is_bf16 &&
               L.ffn_gate_shexp.qtype == GGML_NVFP4 && L.ffn_up_shexp.qtype == GGML_NVFP4 && L.ffn_down_shexp.qtype == GGML_NVFP4 &&
               M >= strata_hip_v18_nvfp4_min_m() && M <= strata_hip_v18_nvfp4_max_m() && M >= 1 && M <= 8 &&
               (L.ffn_gate_shexp.cols & 31) == 0 && (L.ffn_down_shexp.cols & 31) == 0 &&
               (L.ffn_gate_shexp.row_bytes & 15) == 0 && (L.ffn_up_shexp.row_bytes & 15) == 0 && (L.ffn_down_shexp.row_bytes & 15) == 0 &&
               (reinterpret_cast<uintptr_t>(L.ffn_gate_shexp.ptr) & 15) == 0 &&
               (reinterpret_cast<uintptr_t>(L.ffn_up_shexp.ptr) & 15) == 0 &&
               (reinterpret_cast<uintptr_t>(L.ffn_down_shexp.ptr) & 15) == 0 &&
               (hip_ac_scratch != nullptr || d_hip_shexp_xq != nullptr || d_fp16_x != nullptr)) {
      // Wave V18: Stream-Isolated 0-LDS Q8_B16 Fused ShExp Gate+Up+SwiGLU (+GateScalar) + V18 Down (M=1..5!)
      void* sh_x_raw = (hip_ac_scratch != nullptr) ? hip_ac_scratch
                       : (d_hip_shexp_xq != nullptr ? static_cast<void*>(d_hip_shexp_xq) : static_cast<void*>(d_fp16_x));
      const int32_t K_in = L.ffn_gate_shexp.cols;
      const size_t xq_b = (static_cast<size_t>(M) * static_cast<size_t>(K_in) + 255u) & ~size_t(255u);
      int8_t*   sh_xq = reinterpret_cast<int8_t*>(sh_x_raw);
      _Float16* sh_xs = reinterpret_cast<_Float16*>(reinterpret_cast<uint8_t*>(sh_x_raw) + xq_b);
      if (!skip_x_conv || sh_x_raw != static_cast<void*>(d_fp16_x)) {
        const uint32_t gq = static_cast<uint32_t>((static_cast<int64_t>(M) * (K_in >> 4) + 15) >> 4);
        k_rdna35_quant_to_q8_b16<false, false><<<gq, 256, 0, s>>>(d_mixed, sh_xq, sh_xs, M, K_in);
      }
      const bool fuse_sg = (!gate_fused && L.ffn_gate_inp_shexp != nullptr && d_shexp_gate_s != nullptr);
      const int nblk_gu = ((cfg.shexp_inter + 3) >> 2) + (fuse_sg ? 1 : 0);
      auto run_v18_sh = [&](auto bm_tag) {
        constexpr int BM = decltype(bm_tag)::value;
        k_rdna35_shexp_gu_nvfp4_sudot4_v18<BM><<<nblk_gu, 128, 0, s>>>(
            L.ffn_gate_shexp.ptr, L.ffn_gate_shexp.row_bytes,
            L.ffn_up_shexp.ptr,   L.ffn_up_shexp.row_bytes,
            cfg.shexp_inter, K_in, sh_xq, sh_xs, d_mixed, 0, M, d_shexp_g,
            fuse_sg ? L.ffn_gate_inp_shexp : nullptr, fuse_sg ? d_shexp_gate_s : nullptr,
            cfg.is_neutr, d_tbl, d_excess, d_tail);
      };
      if      (M == 1) run_v18_sh(std::integral_constant<int, 1>{});
      else if (M == 2) run_v18_sh(std::integral_constant<int, 2>{});
      else if (M == 3) run_v18_sh(std::integral_constant<int, 3>{});
      else if (M == 4) run_v18_sh(std::integral_constant<int, 4>{});
      else if (M == 5) run_v18_sh(std::integral_constant<int, 5>{});
      else if (M == 6) run_v18_sh(std::integral_constant<int, 6>{});
      else if (M == 7) run_v18_sh(std::integral_constant<int, 7>{});
      else             run_v18_sh(std::integral_constant<int, 8>{});
      if (fuse_sg) gate_fused = true;
      dispatch_gemm_q8_1_cuda(L.ffn_down_shexp, q_shexp_act, d_shexp_g, M, d_shexp_out, 1.0f, s, cublas,
                              nullptr, reinterpret_cast<__half*>(sh_x_raw), false, NVFP4Mat{}, d_nv_min, false);
#endif
    } else if (shexp_fast_unsupported || is_w3_qtype(L.ffn_gate_shexp.qtype) || use_nv_mm || (M >= 12 && disp_cublas && disp_fp16_w && disp_fp16_x &&
                             !(L.ffn_gate_shexp.qtype == GGML_I4_H && M <= 11)) ||
               (L.ffn_gate_shexp.qtype == GGML_NVFP4 &&
                L.ffn_down_shexp.qtype != GGML_NVFP4 && L.ffn_down_shexp.qtype != GGML_F16 &&
                L.ffn_down_shexp.qtype != GGML_BF16 && L.ffn_down_shexp.qtype != GGML_F32 &&
                !(L.ffn_down_shexp.qtype == GGML_Q8_0 && (L.ffn_down_shexp.cols & 31) == 0 &&
                  (8u * (2u * static_cast<size_t>(L.ffn_down_shexp.cols) +
                         static_cast<size_t>(L.ffn_down_shexp.cols >> 5) * sizeof(float2))) <= 40960u))
#ifdef STRATA_HIP_AMD
               || (hip_ac_scratch != nullptr && L.ffn_gate_shexp.qtype == GGML_NVFP4 && M >= 2)
#endif
    ) {
      const NVFP4Mat nv_in = (!use_s2_lane && has_blackwell_fp4_tc && M >= d_nv_min) ? nv_mixed : NVFP4Mat{};
#ifdef STRATA_HIP_AMD
      const bool sh_iso = (hip_ac_scratch != nullptr &&
                           L.ffn_gate_shexp.qtype == GGML_NVFP4 &&
                           L.ffn_up_shexp.qtype == GGML_NVFP4 &&
                           L.ffn_down_shexp.qtype == GGML_NVFP4);
      __half* sh_x_buf = sh_iso ? reinterpret_cast<__half*>(hip_ac_scratch) : d_fp16_x;
      __half* sh_w_buf = sh_iso ? nullptr : d_fp16_w;
      dispatch_gemm_q8_1_cuda(L.ffn_gate_shexp, q_mixed, d_mixed, M, d_shexp_g, 1.0f, s, cublas, sh_w_buf, sh_x_buf, skip_x_conv, nv_in, d_nv_min, false, mixed_is_bf16);
      const bool skip_up = (L.ffn_gate_shexp.qtype == L.ffn_up_shexp.qtype &&
                            (L.ffn_gate_shexp.q8_prefill_ptr != nullptr) == (L.ffn_up_shexp.q8_prefill_ptr != nullptr) &&
                            L.ffn_gate_shexp.q8_prefill_i4h_blk == L.ffn_up_shexp.q8_prefill_i4h_blk) ? true : skip_x_conv;
      dispatch_gemm_q8_1_cuda(L.ffn_up_shexp,   q_mixed, d_mixed, M, d_shexp_u, 1.0f, s, cublas, sh_w_buf, sh_x_buf, skip_up, nv_in, d_nv_min, false, mixed_is_bf16);
#else
      dispatch_gemm_q8_1_cuda(L.ffn_gate_shexp, q_mixed, d_mixed, M, d_shexp_g, 1.0f, s, disp_cublas, disp_fp16_w, disp_fp16_x, skip_x_conv, nv_in, d_nv_min, false, mixed_is_bf16);
      const bool skip_up = (L.ffn_gate_shexp.qtype == L.ffn_up_shexp.qtype && L.ffn_gate_shexp.qtype != GGML_NVFP4) ? true : skip_x_conv;
      dispatch_gemm_q8_1_cuda(L.ffn_up_shexp,   q_mixed, d_mixed, M, d_shexp_u, 1.0f, s, disp_cublas, disp_fp16_w, disp_fp16_x, skip_up, nv_in, d_nv_min, false, mixed_is_bf16);
#endif
      k_swiglu_f32_batch<<<dim3((cfg.shexp_inter + 255) / 256, M), 256, 0, s>>>(
          d_shexp_g, d_shexp_u, d_shexp_g, cfg.shexp_inter, M, cfg.is_neutr, d_tbl, d_excess, d_tail);
      NVFP4Mat nv_ac{};
      if (!use_s2_lane && has_blackwell_fp4_tc && M >= d_nv_min && L.ffn_down_shexp.qtype == GGML_NVFP4) {
        launch_quant_nvfp4(d_shexp_g, nv_shexp_act, cfg.shexp_inter, M, s);
        nv_ac = nv_shexp_act;
      } else if ((M < 12 || !disp_cublas || !disp_fp16_w || !disp_fp16_x) && qtype_supports_dp4a(L.ffn_down_shexp.qtype)) {
        launch_quant_q8_1(d_shexp_g, q_shexp_act, cfg.shexp_inter, M, s);
      }
#ifdef STRATA_HIP_AMD
      const bool hip_sh_dn_f16 = (want_out_f16 && L.ffn_down_shexp.qtype == GGML_NVFP4 && M >= 48 &&
                                  L.ffn_down_shexp.q8_prefill_ptr != nullptr &&
                                  (L.ffn_down_shexp.cols & 127) == 0 && (L.ffn_down_shexp.rows & 7) == 0);
      dispatch_gemm_q8_1_cuda(L.ffn_down_shexp, q_shexp_act, d_shexp_g, M, d_shexp_out, 1.0f, s, cublas, sh_w_buf, sh_x_buf, false, nv_ac, d_nv_min, hip_sh_dn_f16);
      if (hip_sh_dn_f16) out_is_f16 = true;
#else
      dispatch_gemm_q8_1_cuda(L.ffn_down_shexp, q_shexp_act, d_shexp_g, M, d_shexp_out, 1.0f, s, disp_cublas, disp_fp16_w, disp_fp16_x, false, nv_ac, d_nv_min);
#endif
    } else {
      const Q8_1Mat q_in = force_q8_1 ? Q8_1Mat{q_mixed.q, nullptr, q_mixed.ds32, q_mixed.cols} : q_mixed;
      gate_fused = dispatch_shexp_fast_q8_1_cuda(
          L.ffn_gate_shexp, L.ffn_up_shexp, L.ffn_down_shexp,
          q_in, M, d_shexp_g, d_shexp_out,
          L.ffn_gate_inp_shexp, d_mixed, d_shexp_gate_s,
          cfg.is_neutr, d_tbl, d_excess, d_tail, s);
    }
    if (!gate_fused) {
      k_shexp_gate_scalar<<<M, 256, 0, s>>>(
          L.ffn_gate_inp_shexp, d_mixed, cfg.hidden, M, d_shexp_gate_s,
          cfg.is_neutr, d_tbl, d_excess, d_tail,
          mixed_is_bf16 ? reinterpret_cast<const __nv_bfloat16*>(d_mixed) : nullptr);
    }
    return out_is_f16;
  }

  // Wave V14: Native Blackwell sm_121a W3 MoE (ALL M >= 1: decode, B=1/B=4 verify, prefill, and distilled MTP!)
  // Uses isolated `d_w3_xq/xs/hq/hs` scratch (never touches `d_fp16_x` -> 100% stream-isolated from overlapped W3 shexp!).
  // Returns `true` if fused weighted output was accumulated into `out_tok` (wide prefill M > kMaxBatchVerM),
  // or `false` if deterministic unweighted per-entry output was written to L2-hot `d_moe_down_tmp` (M <= kMaxBatchVerM,
  // 0 atomics, 0 memsets -> 100% bit-exact parity across M=1, B=1 K=8, B=4 K=6, and CUDA Graphs!).
  inline bool launch_w3_moe_layer(
      const ResolvedLayer& L, int32_t M, int32_t K_exp,
      float* out_tok, bool x_is_bf16 = false, int32_t tile_cap_hint = 0, bool e4m3_x_ready = false,
      bool grp_ready = false, bool want_bf16_out = false, bool* out_is_bf16 = nullptr,
      bool allow_fused_atomic_decode = false, cudaEvent_t* prof_ev_a = nullptr, cudaEvent_t* prof_ev_b = nullptr, double* prof_fc1_acc = nullptr) {
    if (out_is_bf16) *out_is_bf16 = false;
    const int32_t H = cfg.hidden;
    const int32_t inter = cfg.moe_inter;
    const int32_t E = cfg.n_experts;
    const uint32_t lut_lo = (L.ffn_gate_exps.qtype == GGML_W3_MTP) ? kW3LutLoMtp : kW3LutLoMain;
    const uint32_t lut_hi = (L.ffn_gate_exps.qtype == GGML_W3_MTP) ? kW3LutHiMtp : kW3LutHiMain;

    // Unpack stacked [E * rows_per_exp, cols] W3 layout: [planes | scales | row_scale]
    const size_t n13_tot = static_cast<size_t>(E) * static_cast<size_t>(L.ffn_gate_exps.rows);
    const size_t k13 = static_cast<size_t>(L.ffn_gate_exps.cols);
    const size_t p13_b = (n13_tot * k13 * 3u) >> 3;
    const size_t s13_b = (n13_tot * k13) >> 5;
    const uint32_t* planes13 = reinterpret_cast<const uint32_t*>(L.ffn_gate_exps.ptr);
    const uint8_t*  scales13 = L.ffn_gate_exps.ptr + p13_b;
    const float*    rs13     = reinterpret_cast<const float*>(L.ffn_gate_exps.ptr + p13_b + s13_b);

    const size_t n2_tot = static_cast<size_t>(E) * static_cast<size_t>(L.ffn_down_exps.rows);
    const size_t k2 = static_cast<size_t>(L.ffn_down_exps.cols);
    const size_t p2_b = (n2_tot * k2 * 3u) >> 3;
    const size_t s2_b = (n2_tot * k2) >> 5;
    const uint32_t* planes2 = reinterpret_cast<const uint32_t*>(L.ffn_down_exps.ptr);
    const uint8_t*  scales2 = L.ffn_down_exps.ptr + p2_b;
    const float*    rs2     = reinterpret_cast<const float*>(L.ffn_down_exps.ptr + p2_b + s2_b);

    if (!e4m3_x_ready) {
      if (x_is_bf16) {
        launch_quant_bf16_to_e4m3_g32(reinterpret_cast<const __nv_bfloat16*>(d_mixed), d_w3_xq, d_w3_xs, M, H, stream);
      } else {
        launch_quant_f32_to_e4m3_g32(d_mixed, d_w3_xq, d_w3_xs, M, H, stream);
      }
    }

    // Wave V14.6 P4: Wide Prefill Grouped W3 MoE (STRATA_W3_MOE_BM=64|128 override, auto: BM=128 for M>=4K, BM=64 below)
    if (M >= 128 && (inter & 63) == 0 && (H & 127) == 0 && (inter & 127) == 0) {
      static const int32_t env_moe_bm = []() {
        const char* ev = getenv("STRATA_W3_MOE_BM");
        return (ev && ev[0]) ? atoi(ev) : 0;
      }();
      const int32_t grp_tile = (env_moe_bm == 64 || env_moe_bm == 128) ? env_moe_bm : 64;
      const int32_t max_tiles = std::min<int32_t>(M * K_exp, E + (M * K_exp) / grp_tile);
      if (M * K_exp >= 4096 && E <= 512 && d_moe_act_f32 != nullptr) {
        int32_t* part_cnt = reinterpret_cast<int32_t*>(d_moe_act_f32);
        k_moe_group_hist_p1<<<kMoeGrpParts, 256, 0, stream>>>(d_sel_ids, M * K_exp, E, part_cnt);
        k_moe_group_prefix_p2<<<1, 256, 0, stream>>>(part_cnt, E, grp_tile, d_n_unique[0], d_grp_eid[0], d_grp_off[0], d_grp_cnt[0]);
        k_moe_group_scatter_p3<<<kMoeGrpParts, 256, 0, stream>>>(d_sel_ids, M * K_exp, E, part_cnt, d_sorted_entry[0]);
      } else {
        k_moe_group_entries<<<1, 256, 0, stream>>>(
            d_sel_ids, M * K_exp, E, d_n_unique[0], d_grp_eid[0], d_grp_off[0], d_grp_cnt[0], d_sorted_entry[0], grp_tile);
      }
      const int gx_fc1 = ((inter >> 5) + 1) >> 1;  // 64 inter ch/CTA (10 CTAs @ inter=640)
      const int gx_fc2 = (H + 127) >> 7;           // 128 H rows/CTA (20 CTAs @ H=2560)
#ifdef STRATA_HIP_AMD
      const bool use_bf16 = false;                 // gfx1151 uses native hardware FP32 atomicAdd!
#else
      const bool use_bf16 = (want_bf16_out && (H & 1) == 0);
#endif
      CUDA_CHECK(cudaMemsetAsync(out_tok, 0, static_cast<size_t>(M) * static_cast<size_t>(H) * (use_bf16 ? sizeof(__nv_bfloat16) : sizeof(float)), stream));
      if (grp_tile == 128) {
        k_moe_w3_fc1_swiglu_wide<128><<<dim3(gx_fc1, max_tiles), 256, 0, stream>>>(
            planes13, scales13, rs13,
            d_n_unique[0], d_grp_eid[0], d_grp_off[0], d_grp_cnt[0], d_sorted_entry[0],
            K_exp, inter, H, d_w3_xq, d_w3_xs, d_w3_hq, d_w3_hs,
            lut_lo, lut_hi, cfg.is_neutr, d_tbl, d_excess, d_tail);
        if (prof_fc1_acc && prof_ev_a && prof_ev_b) {
          CUDA_CHECK(cudaEventRecord(*prof_ev_b, stream));
          CUDA_CHECK(cudaEventSynchronize(*prof_ev_b));
          float ms_fc1 = 0.0f;
          CUDA_CHECK(cudaEventElapsedTime(&ms_fc1, *prof_ev_a, *prof_ev_b));
          *prof_fc1_acc += static_cast<double>(ms_fc1);
          std::swap(*prof_ev_a, *prof_ev_b);
        }
        if (use_bf16) {
          k_moe_w3_fc2_wide<128, true><<<dim3(gx_fc2, max_tiles), 256, 0, stream>>>(
              planes2, scales2, rs2,
              d_n_unique[0], d_grp_eid[0], d_grp_off[0], d_grp_cnt[0], d_sorted_entry[0],
              d_sel_weights, K_exp, H, inter, d_w3_hq, d_w3_hs, out_tok, lut_lo, lut_hi);
        } else {
          k_moe_w3_fc2_wide<128, false><<<dim3(gx_fc2, max_tiles), 256, 0, stream>>>(
              planes2, scales2, rs2,
              d_n_unique[0], d_grp_eid[0], d_grp_off[0], d_grp_cnt[0], d_sorted_entry[0],
              d_sel_weights, K_exp, H, inter, d_w3_hq, d_w3_hs, out_tok, lut_lo, lut_hi);
        }
#if (defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0))
      } else if (w3_fp4_prefill_enabled() && M >= 256 && e4m3_x_ready && nv_mixed.q != nullptr &&
                 L.ffn_gate_exps.qtype == GGML_W3 && (inter == 640 || inter == 512) && (H & 511) == 0) {
        const float moe_s2 = strata_v125_moe_nv_s2();
        uint8_t* hsc_u8 = reinterpret_cast<uint8_t*>(d_w3_hs);
        k_moe_w3_fc1_swiglu_wide_fp4<<<dim3(gx_fc1, max_tiles), 128, 0, stream>>>(
            planes13, scales13, rs13,
            d_n_unique[0], d_grp_eid[0], d_grp_off[0], d_grp_cnt[0], d_sorted_entry[0],
            K_exp, inter, H, nv_mixed.q, nv_mixed.sc, nv_mixed.s2, d_w3_hq, hsc_u8, moe_s2,
            cfg.is_neutr, d_tbl, d_excess, d_tail);
        if (prof_fc1_acc && prof_ev_a && prof_ev_b) {
          CUDA_CHECK(cudaEventRecord(*prof_ev_b, stream));
          CUDA_CHECK(cudaEventSynchronize(*prof_ev_b));
          float ms_fc1 = 0.0f;
          CUDA_CHECK(cudaEventElapsedTime(&ms_fc1, *prof_ev_a, *prof_ev_b));
          *prof_fc1_acc += static_cast<double>(ms_fc1);
          CUDA_CHECK(cudaEventRecord(*prof_ev_a, stream));
        }
        const int gx_s4 = H >> 9;
        // L2-sliced grid dim3(max_tiles, gx_s4): keeps each 8.4MB H-slice 100% L2-resident!
        if (inter == 512) {
          if (use_bf16) {
            k_moe_w3_fc2_wide_fp4<true, 512><<<dim3(max_tiles, gx_s4), 128, 0, stream>>>(
                planes2, scales2, rs2,
                d_n_unique[0], d_grp_eid[0], d_grp_off[0], d_grp_cnt[0], d_sorted_entry[0],
                d_sel_weights, K_exp, H, d_w3_hq, hsc_u8, moe_s2, out_tok);
          } else {
            k_moe_w3_fc2_wide_fp4<false, 512><<<dim3(max_tiles, gx_s4), 128, 0, stream>>>(
                planes2, scales2, rs2,
                d_n_unique[0], d_grp_eid[0], d_grp_off[0], d_grp_cnt[0], d_sorted_entry[0],
                d_sel_weights, K_exp, H, d_w3_hq, hsc_u8, moe_s2, out_tok);
          }
        } else if (use_bf16) {
          k_moe_w3_fc2_wide_fp4<true, 640><<<dim3(max_tiles, gx_s4), 128, 0, stream>>>(
              planes2, scales2, rs2,
              d_n_unique[0], d_grp_eid[0], d_grp_off[0], d_grp_cnt[0], d_sorted_entry[0],
              d_sel_weights, K_exp, H, d_w3_hq, hsc_u8, moe_s2, out_tok);
        } else {
          k_moe_w3_fc2_wide_fp4<false, 640><<<dim3(max_tiles, gx_s4), 128, 0, stream>>>(
              planes2, scales2, rs2,
              d_n_unique[0], d_grp_eid[0], d_grp_off[0], d_grp_cnt[0], d_sorted_entry[0],
              d_sel_weights, K_exp, H, d_w3_hq, hsc_u8, moe_s2, out_tok);
        }
#endif
      } else {
        k_moe_w3_fc1_swiglu_wide<64><<<dim3(gx_fc1, max_tiles), 128, 0, stream>>>(
            planes13, scales13, rs13,
            d_n_unique[0], d_grp_eid[0], d_grp_off[0], d_grp_cnt[0], d_sorted_entry[0],
            K_exp, inter, H, d_w3_xq, d_w3_xs, d_w3_hq, d_w3_hs,
            lut_lo, lut_hi, cfg.is_neutr, d_tbl, d_excess, d_tail);
        if (prof_fc1_acc && prof_ev_a && prof_ev_b) {
          CUDA_CHECK(cudaEventRecord(*prof_ev_b, stream));
          CUDA_CHECK(cudaEventSynchronize(*prof_ev_b));
          float ms_fc1 = 0.0f;
          CUDA_CHECK(cudaEventElapsedTime(&ms_fc1, *prof_ev_a, *prof_ev_b));
          *prof_fc1_acc += static_cast<double>(ms_fc1);
          std::swap(*prof_ev_a, *prof_ev_b);
        }
        static const bool use_fc2_s4 = []() {
          const char* ev = getenv("STRATA_W3_FC2_S4");
#ifdef STRATA_HIP_AMD
          return (ev && ev[0] == '1');  // RDNA 3.5: 9.7 KiB LDS fc2_wide<64> (Occ=9) is 2.23x faster than 46.5 KiB LDS s4 (Occ=2)
#else
          return !(ev && ev[0] == '0');
#endif
        }();
        if (use_fc2_s4 && (inter == 640 || inter == 512) && (H & 511) == 0) {
#ifndef STRATA_HIP_AMD
          static bool s4_carveout_set = false;
          if (!s4_carveout_set) {
            cudaStreamCaptureStatus cs_s4 = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(stream, &cs_s4) == cudaSuccess && cs_s4 == cudaStreamCaptureStatusNone) {
              const cudaError_t e0 = cudaFuncSetAttribute(k_moe_w3_fc2_wide_s4<true,  640>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
              const cudaError_t e1 = cudaFuncSetAttribute(k_moe_w3_fc2_wide_s4<false, 640>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
              const cudaError_t e2 = cudaFuncSetAttribute(k_moe_w3_fc2_wide_s4<true,  512>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
              const cudaError_t e3 = cudaFuncSetAttribute(k_moe_w3_fc2_wide_s4<false, 512>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
              if (e0 == cudaSuccess && e1 == cudaSuccess && e2 == cudaSuccess && e3 == cudaSuccess) {
                s4_carveout_set = true;
              } else {
                (void)cudaGetLastError();
              }
            }
          }
#endif
          const int gx_s4 = H >> 9;  // V14.7 L2-sliced grid dim3(max_tiles, gx_s4) + 256B coalesced BF162 atomics!
          if (inter == 512) {
            if (use_bf16) {
              k_moe_w3_fc2_wide_s4<true, 512><<<dim3(max_tiles, gx_s4), 128, 0, stream>>>(
                  planes2, scales2, rs2,
                  d_n_unique[0], d_grp_eid[0], d_grp_off[0], d_grp_cnt[0], d_sorted_entry[0],
                  d_sel_weights, K_exp, H, d_w3_hq, d_w3_hs, out_tok, lut_lo, lut_hi);
            } else {
              k_moe_w3_fc2_wide_s4<false, 512><<<dim3(max_tiles, gx_s4), 128, 0, stream>>>(
                  planes2, scales2, rs2,
                  d_n_unique[0], d_grp_eid[0], d_grp_off[0], d_grp_cnt[0], d_sorted_entry[0],
                  d_sel_weights, K_exp, H, d_w3_hq, d_w3_hs, out_tok, lut_lo, lut_hi);
            }
          } else if (use_bf16) {
            k_moe_w3_fc2_wide_s4<true, 640><<<dim3(max_tiles, gx_s4), 128, 0, stream>>>(
                planes2, scales2, rs2,
                d_n_unique[0], d_grp_eid[0], d_grp_off[0], d_grp_cnt[0], d_sorted_entry[0],
                d_sel_weights, K_exp, H, d_w3_hq, d_w3_hs, out_tok, lut_lo, lut_hi);
          } else {
            k_moe_w3_fc2_wide_s4<false, 640><<<dim3(max_tiles, gx_s4), 128, 0, stream>>>(
                planes2, scales2, rs2,
                d_n_unique[0], d_grp_eid[0], d_grp_off[0], d_grp_cnt[0], d_sorted_entry[0],
                d_sel_weights, K_exp, H, d_w3_hq, d_w3_hs, out_tok, lut_lo, lut_hi);
          }
        } else if (use_bf16) {
          k_moe_w3_fc2_wide<64, true><<<dim3(gx_fc2, max_tiles), 128, 0, stream>>>(
              planes2, scales2, rs2,
              d_n_unique[0], d_grp_eid[0], d_grp_off[0], d_grp_cnt[0], d_sorted_entry[0],
              d_sel_weights, K_exp, H, inter, d_w3_hq, d_w3_hs, out_tok, lut_lo, lut_hi);
        } else {
          k_moe_w3_fc2_wide<64, false><<<dim3(gx_fc2, max_tiles), 128, 0, stream>>>(
              planes2, scales2, rs2,
              d_n_unique[0], d_grp_eid[0], d_grp_off[0], d_grp_cnt[0], d_sorted_entry[0],
              d_sel_weights, K_exp, H, inter, d_w3_hq, d_w3_hs, out_tok, lut_lo, lut_hi);
        }
      }
      if (out_is_bf16) *out_is_bf16 = use_bf16;
      return true;
    }

    // Wave V14.6 P3: grp_tile=16 for M<=32 -> ALL B=1 & B=4 decode/verify use 128-reg <2,1> (2x occupancy vs 255-reg <2,2>!)
    const int32_t grp_tile = (M <= 32) ? 16 : 32;
    const int32_t raw_tiles = std::min<int32_t>(M * K_exp, E + (M * K_exp) / grp_tile);
    const int32_t max_tiles = (tile_cap_hint > 0) ? std::min<int32_t>(raw_tiles, tile_cap_hint) : raw_tiles;
    if (!grp_ready) {
      if (M * K_exp >= 4096 && E <= 512 && d_moe_act_f32 != nullptr) {
        int32_t* part_cnt = reinterpret_cast<int32_t*>(d_moe_act_f32);
        k_moe_group_hist_p1<<<kMoeGrpParts, 256, 0, stream>>>(d_sel_ids, M * K_exp, E, part_cnt);
        k_moe_group_prefix_p2<<<1, 256, 0, stream>>>(part_cnt, E, grp_tile, d_n_unique[0], d_grp_eid[0], d_grp_off[0], d_grp_cnt[0]);
        k_moe_group_scatter_p3<<<kMoeGrpParts, 256, 0, stream>>>(d_sel_ids, M * K_exp, E, part_cnt, d_sorted_entry[0]);
      } else {
        k_moe_group_entries<<<1, 256, 0, stream>>>(
            d_sel_ids, M * K_exp, E, d_n_unique[0], d_grp_eid[0], d_grp_off[0], d_grp_cnt[0], d_sorted_entry[0], grp_tile);
      }
    }

    const int gx_fc1 = ((inter >> 4) + 1) >> 1;  // NW=2 warps/CTA -> 32 inter channels/CTA (20 CTAs @ inter=640)
    const bool use_det_per_entry = (!allow_fused_atomic_decode && M <= kMaxBatchVerM && d_moe_down_tmp != nullptr);
    const int gx_fc2 = ((H >> 5) + 1) >> 1;      // NW=2 warps/CTA -> 64 H rows/CTA (40 CTAs @ H=2560)
#ifdef STRATA_HIP_AMD
    const bool use_mtb1 = (M <= 8);
#else
    const bool use_mtb1 = (M <= 32);
#endif
    if (use_mtb1) {
      w3_launch_pdl(k_moe_w3_fc1_swiglu_decode<2, 1>, dim3(gx_fc1, max_tiles), dim3(64), 0, stream,
                    planes13, scales13, rs13,
                    d_n_unique[0], d_grp_eid[0], d_grp_off[0], d_grp_cnt[0], d_sorted_entry[0],
                    K_exp, inter, H, d_w3_xq, d_w3_xs, d_w3_hq, d_w3_hs,
                    lut_lo, lut_hi, cfg.is_neutr, d_tbl, d_excess, d_tail);
      if (!use_det_per_entry) {
        CUDA_CHECK(cudaMemsetAsync(out_tok, 0, static_cast<size_t>(M) * static_cast<size_t>(H) * sizeof(float), stream));
      }
      w3_launch_pdl(k_moe_w3_fc2_decode<2, 1>, dim3(gx_fc2, max_tiles), dim3(64), 0, stream,
                    planes2, scales2, rs2,
                    d_n_unique[0], d_grp_eid[0], d_grp_off[0], d_grp_cnt[0], d_sorted_entry[0],
                    d_sel_weights, K_exp, H, inter, d_w3_hq, d_w3_hs, out_tok,
                    lut_lo, lut_hi, use_det_per_entry ? d_moe_down_tmp : nullptr);
    } else {
      w3_launch_pdl(k_moe_w3_fc1_swiglu_decode<2, 2>, dim3(gx_fc1, max_tiles), dim3(64), 0, stream,
                    planes13, scales13, rs13,
                    d_n_unique[0], d_grp_eid[0], d_grp_off[0], d_grp_cnt[0], d_sorted_entry[0],
                    K_exp, inter, H, d_w3_xq, d_w3_xs, d_w3_hq, d_w3_hs,
                    lut_lo, lut_hi, cfg.is_neutr, d_tbl, d_excess, d_tail);
      if (!use_det_per_entry) {
        CUDA_CHECK(cudaMemsetAsync(out_tok, 0, static_cast<size_t>(M) * static_cast<size_t>(H) * sizeof(float), stream));
      }
      w3_launch_pdl(k_moe_w3_fc2_decode<2, 2>, dim3(gx_fc2, max_tiles), dim3(64), 0, stream,
                    planes2, scales2, rs2,
                    d_n_unique[0], d_grp_eid[0], d_grp_off[0], d_grp_cnt[0], d_sorted_entry[0],
                    d_sel_weights, K_exp, H, inter, d_w3_hq, d_w3_hs, out_tok,
                    lut_lo, lut_hi, use_det_per_entry ? d_moe_down_tmp : nullptr);
    }
    return !use_det_per_entry;
  }

  // Wave V13.4 unified producer/consumer check for Native FP8 (E4M3) HC Prefill (M >= 256 on Blackwell sm_121a)
#endif  // STRATA_GPU
#endif  // QWEN_FLASH_SEC_MOE_SHEXP_W3

#ifdef QWEN_FLASH_SEC_MOE_TIERED
#ifdef STRATA_GPU
  bool enqueue_strata_tiered_moe_layer(int il, const ResolvedLayer& L, int32_t M) {
    const int K_exp = cfg.n_experts_used;
    const int total_entries = M * K_exp;
    auto& ec = expert_caches[static_cast<size_t>(il)];

#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD) && STRATA_HAS_Q38_CPU_MOE
    const int H = cfg.hidden;
    const bool use_cpu_moe_layer =
        cpu_moe_enabled && M >= 1 && M <= cpu_moe_max_m && M <= cpu_moe_cap_m &&
        ec.pinned_arena_base != nullptr && d_block_out != nullptr &&
        d_cpu_moe_out != nullptr && d_cpu_miss_mask != nullptr &&
        h_sel_weights_pinned != nullptr && h_cpu_moe_x_pinned != nullptr &&
        h_cpu_moe_out_pinned != nullptr && h_cpu_miss_mask_pinned != nullptr &&
        (H & 15) == 0 && K_exp <= 16 && total_entries <= 512 && cfg.n_experts <= 512 &&
        cfg.n_layers <= kMaxOverlapEvents &&
        L.ffn_gate_exps.qtype == GGML_NVFP4 &&
        L.ffn_up_exps.qtype == GGML_NVFP4 &&
        L.ffn_down_exps.qtype == GGML_NVFP4 &&
        L.ffn_gate_exps.cols == H && L.ffn_down_exps.rows == H &&
        L.ffn_up_exps.cols == H && L.ffn_up_exps.rows == L.ffn_gate_exps.rows &&
        L.ffn_up_exps.row_bytes == L.ffn_gate_exps.row_bytes &&
        L.ffn_gate_exps.rows == L.ffn_down_exps.cols &&
        (L.ffn_gate_exps.rows & 15) == 0 &&
        L.ffn_gate_exps.row_bytes >= strata::q38_cpu_moe::nvfp4_row_bytes(H) &&
        L.ffn_down_exps.row_bytes >= strata::q38_cpu_moe::nvfp4_row_bytes(L.ffn_gate_exps.rows) &&
        ec.aligned_gb >= static_cast<int64_t>(L.ffn_gate_exps.rows) * static_cast<int64_t>(L.ffn_gate_exps.row_bytes) &&
        ec.aligned_ub >= static_cast<int64_t>(L.ffn_up_exps.rows) * static_cast<int64_t>(L.ffn_up_exps.row_bytes);
    if (use_cpu_moe_layer) {
      const int ev_idx = il & (kMaxOverlapEvents - 1);
      auto& pending = cpu_promo_pending[ev_idx];
      if (pending.count > 0 && ev_promo_done_l[ev_idx] != nullptr) {
        cudaError_t pq = cudaEventQuery(ev_promo_done_l[ev_idx]);
        if (pq == cudaSuccess) {
          pending.count = 0;
        } else if (pq != cudaErrorNotReady) {
          CUDA_CHECK(pq);
        }
      }
      auto is_promo_inflight = [&](int32_t slot) -> bool {
        for (int pi = 0; pi < pending.count; ++pi) {
          if (pending.slots[pi] == slot) return true;
        }
        return false;
      };
      auto launch_async_promotions = [&](const int32_t* cand_eids, int n_cand) {
        if (promo_stream == nullptr || cpu_moe_promo_cap <= 0 || pending.count > 0 || n_cand <= 0) return;
        const size_t total_pack = static_cast<size_t>(ec.aligned_gb + ec.aligned_ub + ec.down_exp_bytes);
        bool waited_router = false;
        for (int ci = 0; ci < n_cand; ++ci) {
          if (pending.count >= cpu_moe_promo_cap) break;
          const int32_t eid = cand_eids[ci];
          const int32_t s = ec.resolve_miss(eid, /*allow_bypass=*/true);
          if (s >= 0) {
            if (!waited_router) {
              CUDA_CHECK(cudaStreamWaitEvent(promo_stream, ev_router_done, 0));
              waited_router = true;
            }
            const uint8_t* src = ec.pinned_arena_base + static_cast<size_t>(eid) * static_cast<size_t>(ec.slot_stride);
            CUDA_CHECK(cudaMemcpyAsync(ec.slot_gate(s), src, total_pack, cudaMemcpyHostToDevice, promo_stream));
            pending.slots[pending.count] = s;
            pending.eids[pending.count] = eid;
            pending.count += 1;
            stats.strata_admitted_misses += 1;
            stats.strata_pcie_bytes += static_cast<int64_t>(ec.gate_exp_bytes + ec.up_exp_bytes + ec.down_exp_bytes);
          } else {
            stats.strata_bypass_misses += 1;
          }
        }
        if (pending.count > 0 && ev_promo_done_l[ev_idx] != nullptr) {
          CUDA_CHECK(cudaEventRecord(ev_promo_done_l[ev_idx], promo_stream));
        }
      };

      // 1. Signal router done -> copy_stream fetches ONLY sel_ids, sel_weights, and tiny [M, H] activations D2H!
      CUDA_CHECK(cudaEventRecord(ev_router_done, stream));
      CUDA_CHECK(cudaStreamWaitEvent(copy_stream, ev_router_done, 0));
      CUDA_CHECK(cudaMemcpyAsync(h_sel_ids_pinned, d_sel_ids,
                                 static_cast<size_t>(total_entries) * sizeof(int32_t),
                                 cudaMemcpyDeviceToHost, copy_stream));
      CUDA_CHECK(cudaMemcpyAsync(h_sel_weights_pinned, d_sel_weights,
                                 static_cast<size_t>(total_entries) * sizeof(float),
                                 cudaMemcpyDeviceToHost, copy_stream));
      CUDA_CHECK(cudaMemcpyAsync(h_cpu_moe_x_pinned, d_mixed,
                                 static_cast<size_t>(M) * static_cast<size_t>(H) * sizeof(float),
                                 cudaMemcpyDeviceToHost, copy_stream));
      CUDA_CHECK(cudaEventRecord(ev_sel_d2h_done, copy_stream));

      // 2. CONCURRENTLY on compute_stream: run Shared Expert while tiny D2H completes!
      launch_shexp_batch(L, M);

      // 3. Zero-futex low-latency poll for sel_ids + sel_weights + [M, H] activations
      for (;;) {
        cudaError_t qerr = cudaEventQuery(ev_sel_d2h_done);
        if (qerr == cudaSuccess) break;
        if (qerr != cudaErrorNotReady) CUDA_CHECK(qerr);
      }

      const Q8_1Mat moe_q_in = (cfg.use_q8x2 == 1 && M < 12) ? q_mixed : Q8_1Mat{q_mixed.q, nullptr, q_mixed.ds32, q_mixed.cols};
      const Q8_1Mat moe_q_ac_base = ((cfg.use_q8x2 == 1 || cfg.use_q8x2 == 3) && M < 12) ? q_moe_act : Q8_1Mat{q_moe_act.q, nullptr, q_moe_act.ds32, q_moe_act.cols};
      const Q8_1Mat moe_q_ac = (L.ffn_down_exps.qtype == GGML_NVFP4) ? Q8_1Mat{} : moe_q_ac_base;

      if (M == 1) {
        ec.begin_batch();
        int32_t hit_k[16], miss_k[16], miss_eids_promo[16];
        int n_hits = 0, n_miss = 0;

        for (int k = 0; k < K_exp; ++k) {
          const int32_t eid = h_sel_ids_pinned[k];
          const int32_t s = ec.expert_to_slot[static_cast<size_t>(eid)];
          if (s >= 0) {
            ec.touch_hit(s, eid);
            if (!is_promo_inflight(s)) {
              stats.strata_hits += 1;
              h_slot_ptrs_pinned[0 * K_exp + k] = ec.slot_gate(s);
              h_slot_ptrs_pinned[1 * K_exp + k] = ec.slot_up(s);
              h_slot_ptrs_pinned[2 * K_exp + k] = ec.slot_down(s);
              h_cpu_miss_mask_pinned[k] = 0;
              hit_k[n_hits++] = k;
            } else {
              h_cpu_miss_mask_pinned[k] = 1;
              miss_k[n_miss++] = k;
            }
          } else {
            h_cpu_miss_mask_pinned[k] = 1;
            miss_k[n_miss++] = k;
          }
        }

        // Launch ALL GPU HIT experts asynchronously on compute_stream (0 expert weight DMA!)
        if (n_hits > 0) {
          for (int i = 0; i < n_hits; ++i) h_sub_k_pinned[i] = hit_k[i];
          CUDA_CHECK(cudaMemcpyAsync(d_slot_gate_ptrs, h_slot_ptrs_pinned,
                                     static_cast<size_t>(3 * K_exp) * sizeof(const uint8_t*),
                                     cudaMemcpyHostToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(d_sub_k, h_sub_k_pinned,
                                     static_cast<size_t>(n_hits) * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, stream));
          const uint8_t* const* sg = d_slot_gate_ptrs;
          const uint8_t* const* su = d_slot_gate_ptrs + K_exp;
          const uint8_t* const* sd = d_slot_gate_ptrs + 2 * K_exp;
          dispatch_moe_gate_up_swiglu_m1_cuda(
              L.ffn_gate_exps, L.gate_exp_bytes, L.ffn_up_exps, L.up_exp_bytes,
              sg, su, d_sel_ids, d_sub_k, n_hits, moe_q_in, d_moe_act_f32, moe_q_ac,
              cfg.is_neutr, d_tbl, d_excess, d_tail, stream, d_mixed);
          dispatch_moe_down_m1_cuda(
              L.ffn_down_exps, L.down_exp_bytes, sd, d_sel_ids, d_sub_k, n_hits,
              moe_q_ac, d_moe_down_tmp, stream, d_moe_act_f32);
        }

        if (n_miss > 0) {
          // OVERLAP: CPU computes cold missed experts directly from pinned host RAM while GPU runs hits!
          const auto t_m0 = std::chrono::steady_clock::now();
          cpu_moe_jobs.clear();
          int n_promo_cand = 0;
          for (int mi = 0; mi < n_miss; ++mi) {
            const int k = miss_k[mi];
            const int32_t eid = h_sel_ids_pinned[k];
            stats.strata_misses += 1;
            const uint8_t* exp_ptr = ec.pinned_arena_base + static_cast<size_t>(eid) * static_cast<size_t>(ec.slot_stride);
            cpu_moe_jobs.push_back(neutr_cpu_moe::CpuMoeJob{
                exp_ptr, eid, 0, h_sel_weights_pinned[k]});
            if (ec.expert_to_slot[static_cast<size_t>(eid)] < 0) {
              miss_eids_promo[n_promo_cand++] = eid;
            }
          }
          memset(h_cpu_moe_out_pinned, 0, static_cast<size_t>(H) * sizeof(float));
          const int cpu_rc = cpu_moe_pool.dispatch(
              cpu_moe_jobs.data(), static_cast<int32_t>(cpu_moe_jobs.size()),
              h_cpu_moe_x_pinned, 1, H, static_cast<int32_t>(L.ffn_gate_exps.rows),
              static_cast<size_t>(ec.aligned_gb),
              static_cast<size_t>(ec.aligned_gb + ec.aligned_ub),
              static_cast<size_t>(L.ffn_gate_exps.row_bytes),
              static_cast<size_t>(L.ffn_down_exps.row_bytes),
              h_cpu_moe_out_pinned);
          if (cpu_rc != 0) {
            fprintf(stderr, "[STRATA-CPU-MOE] ERROR: M=1 dispatch failed rc=%d (layer=%d, jobs=%zu)\n",
                    cpu_rc, il, cpu_moe_jobs.size());
            abort();
          }

          CUDA_CHECK(cudaMemcpyAsync(d_cpu_moe_out, h_cpu_moe_out_pinned,
                                     static_cast<size_t>(H) * sizeof(float),
                                     cudaMemcpyHostToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(d_cpu_miss_mask, h_cpu_miss_mask_pinned,
                                     static_cast<size_t>(K_exp) * sizeof(uint8_t),
                                     cudaMemcpyHostToDevice, stream));
          k_moe_reduce_hits_add_cpu<<<dim3(((H >> 2) + 127) / 128, 1), 128, 0, stream>>>(
              d_moe_down_tmp, d_sel_weights, d_cpu_miss_mask, d_cpu_moe_out, d_block_out,
              K_exp, H, 1, n_hits > 0 ? 1 : 0);

          launch_async_promotions(miss_eids_promo, n_promo_cand);
          const auto t_m1 = std::chrono::steady_clock::now();
          stats.strata_miss_copy_ms += std::chrono::duration<double, std::milli>(t_m1 - t_m0).count();
          return true;
        }
        return false;
      }

      // M >= 2 (incl. DFlash-2 M=8 / K=7 batch verify):
      // Group ALL missed (tok, expert) entries by expert_id so each cold expert is read from DDR5 ONCE per wave!
      const int E = cfg.n_experts;
      int32_t cnt[512]{};
      int32_t head[512];
      int32_t next_ent[512];  // M <= 32, K_exp <= 16 -> total_entries <= 512
      memset(head, -1, static_cast<size_t>(E) * sizeof(int32_t));
      for (int i = 0; i < total_entries; ++i) {
        const int eid = h_sel_ids_pinned[i];
        if (eid >= 0 && eid < E) {
          cnt[eid]++;
          next_ent[i] = head[eid];
          head[eid] = i;
        } else {
          next_ent[i] = -1;
        }
      }

      int32_t hit_eids[512], miss_eids[512], promo_eids[512];
      int n_hit_eids = 0, n_miss_eids = 0, n_promo_eids = 0;
      ec.begin_batch();
      for (int e = 0; e < E; ++e) {
        if (cnt[e] == 0) continue;
        const int32_t s = ec.expert_to_slot[static_cast<size_t>(e)];
        if (s >= 0) {
          ec.touch_hit(s, e);
          if (!is_promo_inflight(s)) {
            stats.strata_hits += cnt[e];
            hit_eids[n_hit_eids++] = e;
            for (int idx = head[e]; idx >= 0; idx = next_ent[idx]) h_cpu_miss_mask_pinned[idx] = 0;
          } else {
            stats.strata_misses += cnt[e];
            miss_eids[n_miss_eids++] = e;
            for (int idx = head[e]; idx >= 0; idx = next_ent[idx]) h_cpu_miss_mask_pinned[idx] = 1;
          }
        } else {
          stats.strata_misses += cnt[e];
          miss_eids[n_miss_eids++] = e;
          promo_eids[n_promo_eids++] = e;
          for (int idx = head[e]; idx >= 0; idx = next_ent[idx]) h_cpu_miss_mask_pinned[idx] = 1;
        }
      }

      // Launch ALL GPU HIT experts asynchronously on compute_stream (wave_slot 0)
      if (n_hit_eids > 0) {
        static constexpr int kMaxTile = 8;
        int32_t e2g[512];
        memset(e2g, -1, sizeof(e2g));
        int32_t* h_meta = h_grp_meta_pinned;
        const uint8_t** h_ptrs = h_slot_ptrs_pinned;
        const uint8_t** d_ptrs = d_slot_gate_ptrs;
        int n_tiles = 0;
        for (int gi = 0; gi < n_hit_eids; ++gi) n_tiles += (cnt[hit_eids[gi]] + kMaxTile - 1) / kMaxTile;
        h_meta[0] = n_tiles;
        int32_t* h_eid = h_meta + 1;
        int32_t* h_off = h_eid + n_tiles;
        int32_t* h_cnt = h_off + n_tiles;
        int32_t cur_off[512];
        int run = 0;
        int tidx = 0;
        for (int g = 0; g < n_hit_eids; ++g) {
          const int e = hit_eids[g];
          const int ce = cnt[e];
          const int32_t s = ec.expert_to_slot[static_cast<size_t>(e)];
          e2g[e] = g;
          cur_off[g] = run;
          const int nt = (ce + kMaxTile - 1) / kMaxTile;
          for (int t = 0; t < nt; ++t) {
            h_eid[tidx] = e;
            h_off[tidx] = run + t * kMaxTile;
            h_cnt[tidx] = std::min(kMaxTile, ce - t * kMaxTile);
            h_ptrs[0 * n_tiles + tidx] = ec.slot_gate(s);
            h_ptrs[1 * n_tiles + tidx] = ec.slot_up(s);
            h_ptrs[2 * n_tiles + tidx] = ec.slot_down(s);
            ++tidx;
          }
          run += ce;
        }
        int32_t* h_sorted = h_cnt + n_tiles;
        for (int i = 0; i < total_entries; ++i) {
          const int eid = h_sel_ids_pinned[i];
          const int g = (eid >= 0 && eid < E) ? e2g[eid] : -1;
          if (g >= 0) h_sorted[cur_off[g]++] = i;
        }
        CUDA_CHECK(cudaMemcpyAsync(d_n_unique[0], h_meta, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_grp_eid[0], h_eid, static_cast<size_t>(n_tiles) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_grp_off[0], h_off, static_cast<size_t>(n_tiles) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_grp_cnt[0], h_cnt, static_cast<size_t>(n_tiles) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_sorted_entry[0], h_sorted, static_cast<size_t>(run) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_ptrs, h_ptrs, static_cast<size_t>(3 * n_tiles) * sizeof(const uint8_t*), cudaMemcpyHostToDevice, stream));
        dispatch_moe_gate_up_swiglu_grouped_cuda(
            L.ffn_gate_exps, L.gate_exp_bytes, L.ffn_up_exps, L.up_exp_bytes,
            d_ptrs, d_ptrs + n_tiles,
            d_n_unique[0], n_tiles, d_grp_eid[0], d_grp_off[0],
            d_grp_cnt[0], d_sorted_entry[0],
            K_exp, moe_q_in, d_moe_act_f32, moe_q_ac, run, true,
            cfg.is_neutr, d_tbl, d_excess, d_tail, stream, 0, d_mixed);
        dispatch_moe_down_grouped_cuda(
            L.ffn_down_exps, L.down_exp_bytes, d_ptrs + 2 * n_tiles,
            d_n_unique[0], n_tiles, d_grp_eid[0], d_grp_off[0],
            d_grp_cnt[0], d_sorted_entry[0],
            moe_q_ac, d_moe_down_tmp, stream, 0, d_moe_act_f32);
      }

      if (n_miss_eids > 0) {
        // OVERLAP: CPU computes all grouped cold experts ONCE per expert_id directly from pinned RAM!
        const auto t_m0 = std::chrono::steady_clock::now();
        cpu_moe_jobs.clear();
        cpu_moe_jobs.reserve(static_cast<size_t>(total_entries));
        for (int mi = 0; mi < n_miss_eids; ++mi) {
          const int32_t eid = miss_eids[mi];
          const uint8_t* exp_ptr = ec.pinned_arena_base + static_cast<size_t>(eid) * static_cast<size_t>(ec.slot_stride);
          for (int idx = head[eid]; idx >= 0; idx = next_ent[idx]) {
            const int32_t tok = idx / K_exp;
            cpu_moe_jobs.push_back(neutr_cpu_moe::CpuMoeJob{
                exp_ptr, eid, tok, h_sel_weights_pinned[idx]});
          }
        }
        memset(h_cpu_moe_out_pinned, 0, static_cast<size_t>(M) * static_cast<size_t>(H) * sizeof(float));
        const int cpu_rc = cpu_moe_pool.dispatch(
            cpu_moe_jobs.data(), static_cast<int32_t>(cpu_moe_jobs.size()),
            h_cpu_moe_x_pinned, M, H, static_cast<int32_t>(L.ffn_gate_exps.rows),
            static_cast<size_t>(ec.aligned_gb),
            static_cast<size_t>(ec.aligned_gb + ec.aligned_ub),
            static_cast<size_t>(L.ffn_gate_exps.row_bytes),
            static_cast<size_t>(L.ffn_down_exps.row_bytes),
            h_cpu_moe_out_pinned);
        if (cpu_rc != 0) {
          fprintf(stderr, "[STRATA-CPU-MOE] ERROR: M=%d dispatch failed rc=%d (layer=%d, jobs=%zu)\n",
                  M, cpu_rc, il, cpu_moe_jobs.size());
          abort();
        }

        CUDA_CHECK(cudaMemcpyAsync(d_cpu_moe_out, h_cpu_moe_out_pinned,
                                   static_cast<size_t>(M) * static_cast<size_t>(H) * sizeof(float),
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_cpu_miss_mask, h_cpu_miss_mask_pinned,
                                   static_cast<size_t>(total_entries) * sizeof(uint8_t),
                                   cudaMemcpyHostToDevice, stream));
        k_moe_reduce_hits_add_cpu<<<dim3(((H >> 2) + 127) / 128, M), 128, 0, stream>>>(
            d_moe_down_tmp, d_sel_weights, d_cpu_miss_mask, d_cpu_moe_out, d_block_out,
            K_exp, H, M, n_hit_eids > 0 ? 1 : 0);

        launch_async_promotions(promo_eids, n_promo_eids);
        const auto t_m1 = std::chrono::steady_clock::now();
        stats.strata_miss_copy_ms += std::chrono::duration<double, std::milli>(t_m1 - t_m0).count();
        return true;
      }
      return false;
    }
#endif

    // 1. Signal router done -> copy_stream immediately fetches sel_ids D2H!
    CUDA_CHECK(cudaEventRecord(ev_router_done, stream));
    CUDA_CHECK(cudaStreamWaitEvent(copy_stream, ev_router_done, 0));
    CUDA_CHECK(cudaMemcpyAsync(h_sel_ids_pinned, d_sel_ids,
                               static_cast<size_t>(total_entries) * sizeof(int32_t),
                               cudaMemcpyDeviceToHost, copy_stream));
    CUDA_CHECK(cudaEventRecord(ev_sel_d2h_done, copy_stream));

    // 2. CONCURRENTLY on compute_stream (ZERO stall!): run Shared Expert (completely independent of router!)
    launch_shexp_batch(L, M);

    // 3. Zero-futex low-latency poll for tiny sel_ids D2H (~2 us while GPU runs Shared Expert!)
    for (;;) {
      cudaError_t qerr = cudaEventQuery(ev_sel_d2h_done);
      if (qerr == cudaSuccess) break;
      if (qerr != cudaErrorNotReady) CUDA_CHECK(qerr);
    }

    auto copy_miss_expert_async = [&](int32_t eid, uint8_t* dst_slot, int stage_idx) {
      const size_t gb = static_cast<size_t>(ec.gate_exp_bytes);
      const size_t ub = static_cast<size_t>(ec.up_exp_bytes);
      const size_t db = static_cast<size_t>(ec.down_exp_bytes);
      const size_t a_gb = static_cast<size_t>(ec.aligned_gb);
      const size_t a_ub = static_cast<size_t>(ec.aligned_ub);
      const size_t total_pack = a_gb + a_ub + db;
      if (ec.pinned_arena_base) {
        // ZERO CPU memcpy! Direct PCIe DMA from pinned cold-expert arena!
        const uint8_t* src = ec.pinned_arena_base + static_cast<size_t>(eid) * static_cast<size_t>(ec.slot_stride);
        CUDA_CHECK(cudaMemcpyAsync(dst_slot, src, total_pack, cudaMemcpyHostToDevice, copy_stream));
      } else {
        uint8_t* stage = h_miss_stage_pinned + static_cast<size_t>(stage_idx) * h_miss_stage_bytes;
        memcpy(stage,               ec.host_gate_base + static_cast<size_t>(eid) * gb, gb);
        memcpy(stage + a_gb,        ec.host_up_base   + static_cast<size_t>(eid) * ub, ub);
        memcpy(stage + a_gb + a_ub, ec.host_down_base + static_cast<size_t>(eid) * db, db);
        CUDA_CHECK(cudaMemcpyAsync(dst_slot, stage, total_pack, cudaMemcpyHostToDevice, copy_stream));
      }
      stats.strata_pcie_bytes += static_cast<int64_t>(gb + ub + db);
    };

    if (M == 1) {
      ec.begin_batch();
      int32_t hit_k[16], miss_k[16];
      int n_hits = 0, n_miss = 0;

      // Phase A: touch all hits first (pins them in cur_gen so misses never evict a sibling!)
      for (int k = 0; k < K_exp; ++k) {
        const int32_t eid = h_sel_ids_pinned[k];
        const int32_t s = ec.expert_to_slot[static_cast<size_t>(eid)];
        if (s >= 0) {
          ec.touch_hit(s, eid);
          stats.strata_hits += 1;
          h_slot_ptrs_pinned[0 * K_exp + k] = ec.slot_gate(s);
          h_slot_ptrs_pinned[1 * K_exp + k] = ec.slot_up(s);
          h_slot_ptrs_pinned[2 * K_exp + k] = ec.slot_down(s);
          hit_k[n_hits++] = k;
        } else {
          miss_k[n_miss++] = k;
        }
      }

      // Phase B: resolve misses via W-TinyLFU & fire ALL miss DMAs with per-expert events for pipelining!
      const auto t_m0 = std::chrono::steady_clock::now();
      int bypass_used = 0;
      for (int mi = 0; mi < n_miss; ++mi) {
        const int k = miss_k[mi];
        const int32_t eid = h_sel_ids_pinned[k];
        stats.strata_misses += 1;
        const int32_t s = ec.resolve_miss(eid, bypass_used < kMaxBypassSlots);
        uint8_t* dst_base = nullptr;
        if (s >= 0) {
          stats.strata_admitted_misses += 1;
          dst_base = ec.slot_gate(s);
        } else {
          stats.strata_bypass_misses += 1;
          dst_base = d_bypass_pool + static_cast<size_t>(bypass_used++) * max_slot_stride;
        }
        copy_miss_expert_async(eid, dst_base, mi);
        CUDA_CHECK(cudaEventRecord(ev_miss_dma_k[mi], copy_stream));
        h_slot_ptrs_pinned[0 * K_exp + k] = dst_base;
        h_slot_ptrs_pinned[1 * K_exp + k] = dst_base + ec.aligned_gb;
        h_slot_ptrs_pinned[2 * K_exp + k] = dst_base + ec.aligned_gb + ec.aligned_ub;
      }

      // Upload slot pointers + [hit_k..., miss_k...] onto compute_stream
      for (int i = 0; i < n_hits; ++i) h_sub_k_pinned[i] = hit_k[i];
      for (int i = 0; i < n_miss; ++i) h_sub_k_pinned[n_hits + i] = miss_k[i];
      CUDA_CHECK(cudaMemcpyAsync(d_slot_gate_ptrs, h_slot_ptrs_pinned,
                                 static_cast<size_t>(3 * K_exp) * sizeof(const uint8_t*),
                                 cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_sub_k, h_sub_k_pinned,
                                 static_cast<size_t>(K_exp) * sizeof(int32_t),
                                 cudaMemcpyHostToDevice, stream));
      const uint8_t* const* sg = d_slot_gate_ptrs;
      const uint8_t* const* su = d_slot_gate_ptrs + K_exp;
      const uint8_t* const* sd = d_slot_gate_ptrs + 2 * K_exp;

      // Phase C: OVERLAP! Execute HIT experts on compute_stream WHILE miss DMAs fly on copy_stream!
      const Q8_1Mat moe_q_in = (cfg.use_q8x2 == 1) ? q_mixed : Q8_1Mat{q_mixed.q, nullptr, q_mixed.ds32, q_mixed.cols};
      const Q8_1Mat moe_q_ac_base = (cfg.use_q8x2 == 1 || cfg.use_q8x2 == 3) ? q_moe_act : Q8_1Mat{q_moe_act.q, nullptr, q_moe_act.ds32, q_moe_act.cols};
      const Q8_1Mat moe_q_ac = (L.ffn_down_exps.qtype == GGML_NVFP4) ? Q8_1Mat{} : moe_q_ac_base;
      if (n_hits > 0) {
        dispatch_moe_gate_up_swiglu_m1_cuda(
            L.ffn_gate_exps, L.gate_exp_bytes, L.ffn_up_exps, L.up_exp_bytes,
            sg, su, d_sel_ids, d_sub_k, n_hits, moe_q_in, d_moe_act_f32, moe_q_ac,
            cfg.is_neutr, d_tbl, d_excess, d_tail, stream, d_mixed);
        dispatch_moe_down_m1_cuda(
            L.ffn_down_exps, L.down_exp_bytes, sd, d_sel_ids, d_sub_k, n_hits,
            moe_q_ac, d_moe_down_tmp, stream, d_moe_act_f32);
      }

      // Phase D: Per-miss pipelining! Compute miss mi as soon as its DMA finishes while mi+1 transfers!
      if (n_miss > 0) {
        for (int mi = 0; mi < n_miss; ++mi) {
          CUDA_CHECK(cudaStreamWaitEvent(stream, ev_miss_dma_k[mi], 0));
          dispatch_moe_gate_up_swiglu_m1_cuda(
              L.ffn_gate_exps, L.gate_exp_bytes, L.ffn_up_exps, L.up_exp_bytes,
              sg, su, d_sel_ids, d_sub_k + n_hits + mi, 1, moe_q_in, d_moe_act_f32, moe_q_ac,
              cfg.is_neutr, d_tbl, d_excess, d_tail, stream, d_mixed);
          dispatch_moe_down_m1_cuda(
              L.ffn_down_exps, L.down_exp_bytes, sd, d_sel_ids, d_sub_k + n_hits + mi, 1,
              moe_q_ac, d_moe_down_tmp, stream, d_moe_act_f32);
        }
        const auto t_m1 = std::chrono::steady_clock::now();
        stats.strata_miss_copy_ms += std::chrono::duration<double, std::milli>(t_m1 - t_m0).count();
      }
      return false;
    }

    // M >= 2 (MTP verify M=2..5 & Batched Prefill M=2..32):
    // Double-buffered wave_slot (0 = hits, 1 = miss wave) -> 100% race-free async overlap!
    const int E = cfg.n_experts;
    int32_t cnt[512]{};
    for (int i = 0; i < total_entries; ++i) {
      const int eid = h_sel_ids_pinned[i];
      if (eid >= 0 && eid < E) cnt[eid]++;
    }

    std::vector<int32_t> hit_eids, miss_eids;
    hit_eids.reserve(64);
    miss_eids.reserve(64);
    ec.begin_batch();
    for (int e = 0; e < E; ++e) {
      if (cnt[e] == 0) continue;
      const int32_t s = ec.expert_to_slot[static_cast<size_t>(e)];
      if (s >= 0) {
        ec.touch_hit(s, e);
        stats.strata_hits += cnt[e];
        hit_eids.push_back(e);
      } else {
        stats.strata_misses += cnt[e];
        miss_eids.push_back(e);
      }
    }

    auto launch_group_wave = [&](int wave_slot,
                                 const std::vector<int32_t>& eids,
                                 const std::vector<const uint8_t*>& g_p,
                                 const std::vector<const uint8_t*>& u_p,
                                 const std::vector<const uint8_t*>& d_p) {
      const int n_u = static_cast<int>(eids.size());
      if (n_u == 0) return;
      static constexpr int kMaxTile = 8;
      int32_t e2g[512];
      memset(e2g, -1, sizeof(e2g));
      int32_t* h_meta = h_grp_meta_pinned + static_cast<size_t>(wave_slot) * grp_meta_stride;
      const size_t ptr_slot_stride = 3 * static_cast<size_t>(scratch_max_m) * 16;
      const uint8_t** h_ptrs = h_slot_ptrs_pinned + static_cast<size_t>(wave_slot) * ptr_slot_stride;
      const uint8_t** d_ptrs = d_slot_gate_ptrs + static_cast<size_t>(wave_slot) * ptr_slot_stride;

      int n_tiles = 0;
      for (int g = 0; g < n_u; ++g) n_tiles += (cnt[eids[g]] + kMaxTile - 1) / kMaxTile;

      h_meta[0] = n_tiles;
      int32_t* h_eid = h_meta + 1;
      int32_t* h_off = h_eid + n_tiles;
      int32_t* h_cnt = h_off + n_tiles;
      int32_t cur_off[512];
      int run = 0;
      int tidx = 0;
      for (int g = 0; g < n_u; ++g) {
        const int e = eids[g];
        const int ce = cnt[e];
        e2g[e] = g;
        cur_off[g] = run;
        const int nt = (ce + kMaxTile - 1) / kMaxTile;
        for (int t = 0; t < nt; ++t) {
          h_eid[tidx] = e;
          h_off[tidx] = run + t * kMaxTile;
          h_cnt[tidx] = std::min(kMaxTile, ce - t * kMaxTile);
          h_ptrs[0 * n_tiles + tidx] = g_p[g];
          h_ptrs[1 * n_tiles + tidx] = u_p[g];
          h_ptrs[2 * n_tiles + tidx] = d_p[g];
          ++tidx;
        }
        run += ce;
      }
      int32_t* h_sorted = h_cnt + n_tiles;
      for (int i = 0; i < total_entries; ++i) {
        const int eid = h_sel_ids_pinned[i];
        const int g = (eid >= 0 && eid < E) ? e2g[eid] : -1;
        if (g >= 0) h_sorted[cur_off[g]++] = i;
      }
      CUDA_CHECK(cudaMemcpyAsync(d_n_unique[wave_slot], h_meta, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_grp_eid[wave_slot], h_eid, static_cast<size_t>(n_tiles) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_grp_off[wave_slot], h_off, static_cast<size_t>(n_tiles) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_grp_cnt[wave_slot], h_cnt, static_cast<size_t>(n_tiles) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_sorted_entry[wave_slot], h_sorted, static_cast<size_t>(run) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_ptrs, h_ptrs,
                                 static_cast<size_t>(3 * n_tiles) * sizeof(const uint8_t*),
                                 cudaMemcpyHostToDevice, stream));
      const Q8_1Mat moe_q_in = (cfg.use_q8x2 == 1 && M < 12) ? q_mixed : Q8_1Mat{q_mixed.q, nullptr, q_mixed.ds32, q_mixed.cols};
      const Q8_1Mat moe_q_ac_base = ((cfg.use_q8x2 == 1 || cfg.use_q8x2 == 3) && M < 12) ? q_moe_act : Q8_1Mat{q_moe_act.q, nullptr, q_moe_act.ds32, q_moe_act.cols};
      const Q8_1Mat moe_q_ac = (L.ffn_down_exps.qtype == GGML_NVFP4) ? Q8_1Mat{} : moe_q_ac_base;
      dispatch_moe_gate_up_swiglu_grouped_cuda(
          L.ffn_gate_exps, L.gate_exp_bytes, L.ffn_up_exps, L.up_exp_bytes,
          d_ptrs, d_ptrs + n_tiles,
          d_n_unique[wave_slot], n_tiles, d_grp_eid[wave_slot], d_grp_off[wave_slot],
          d_grp_cnt[wave_slot], d_sorted_entry[wave_slot],
          K_exp, moe_q_in, d_moe_act_f32, moe_q_ac, run, true,
          cfg.is_neutr, d_tbl, d_excess, d_tail, stream, 0, d_mixed);
      dispatch_moe_down_grouped_cuda(
          L.ffn_down_exps, L.down_exp_bytes, d_ptrs + 2 * n_tiles,
          d_n_unique[wave_slot], n_tiles, d_grp_eid[wave_slot], d_grp_off[wave_slot],
          d_grp_cnt[wave_slot], d_sorted_entry[wave_slot],
          moe_q_ac, d_moe_down_tmp, stream, 0, d_moe_act_f32);
    };

    const int n_miss_tot = static_cast<int>(miss_eids.size());
    const int max_wave = ec.pinned_arena_base ? kMaxBypassSlots : std::min(kMaxBypassSlots, K_exp);
    const int first_wave_n = std::min(n_miss_tot, max_wave);
    std::vector<int32_t> w_eids;
    std::vector<const uint8_t*> wg, wu, wd;
    w_eids.reserve(first_wave_n); wg.reserve(first_wave_n); wu.reserve(first_wave_n); wd.reserve(first_wave_n);

    const auto t_m0 = std::chrono::steady_clock::now();
    if (first_wave_n > 0) {
      int bp_used = 0;
      for (int i = 0; i < first_wave_n; ++i) {
        const int32_t eid = miss_eids[i];
        const int32_t s = ec.resolve_miss(eid, bp_used < kMaxBypassSlots);
        uint8_t* dst = nullptr;
        if (s >= 0) { stats.strata_admitted_misses += 1; dst = ec.slot_gate(s); }
        else { stats.strata_bypass_misses += 1; dst = d_bypass_pool + static_cast<size_t>(bp_used++) * max_slot_stride; }
        copy_miss_expert_async(eid, dst, i);
        w_eids.push_back(eid);
        wg.push_back(dst);
        wu.push_back(dst + ec.aligned_gb);
        wd.push_back(dst + ec.aligned_gb + ec.aligned_ub);
      }
      CUDA_CHECK(cudaEventRecord(ev_miss_dma_done, copy_stream));
    }

    // OVERLAP: execute ALL hit experts (slot 0) on compute_stream while first miss wave DMAs over PCIe!
    if (!hit_eids.empty()) {
      std::vector<const uint8_t*> hg, hu, hd_p;
      hg.reserve(hit_eids.size()); hu.reserve(hit_eids.size()); hd_p.reserve(hit_eids.size());
      for (int32_t eid : hit_eids) {
        const int32_t s = ec.expert_to_slot[static_cast<size_t>(eid)];
        hg.push_back(ec.slot_gate(s));
        hu.push_back(ec.slot_up(s));
        hd_p.push_back(ec.slot_down(s));
      }
      launch_group_wave(0, hit_eids, hg, hu, hd_p);
    }

    // Execute first miss wave (slot 1 — completely independent of slot 0!) after GPU-side wait
    if (first_wave_n > 0) {
      CUDA_CHECK(cudaStreamWaitEvent(stream, ev_miss_dma_done, 0));
      launch_group_wave(1, w_eids, wg, wu, wd);
    }

    // Execute any remaining miss waves (only occurs on large cold prefill chunks with > 40 misses)
    for (int base = first_wave_n; base < n_miss_tot; base += max_wave) {
      CUDA_CHECK(cudaStreamSynchronize(stream));
      const int cnt_w = std::min(max_wave, n_miss_tot - base);
      w_eids.clear(); wg.clear(); wu.clear(); wd.clear();
      int bp_used = 0;
      for (int i = 0; i < cnt_w; ++i) {
        const int32_t eid = miss_eids[base + i];
        const int32_t s = ec.resolve_miss(eid, bp_used < kMaxBypassSlots);
        uint8_t* dst = nullptr;
        if (s >= 0) { stats.strata_admitted_misses += 1; dst = ec.slot_gate(s); }
        else { stats.strata_bypass_misses += 1; dst = d_bypass_pool + static_cast<size_t>(bp_used++) * max_slot_stride; }
        copy_miss_expert_async(eid, dst, i);
        w_eids.push_back(eid);
        wg.push_back(dst);
        wu.push_back(dst + ec.aligned_gb);
        wd.push_back(dst + ec.aligned_gb + ec.aligned_ub);
      }
      CUDA_CHECK(cudaEventRecord(ev_miss_dma_done, copy_stream));
      CUDA_CHECK(cudaStreamWaitEvent(stream, ev_miss_dma_done, 0));
      launch_group_wave(1, w_eids, wg, wu, wd);
    }
    if (n_miss_tot > 0) {
      const auto t_m1 = std::chrono::steady_clock::now();
      stats.strata_miss_copy_ms += std::chrono::duration<double, std::milli>(t_m1 - t_m0).count();
    }
    return false;
  }

  // Enqueues all 48 layers + optional save_verify_state + head + argmax onto `stream` for M tokens!
  // lm_mode: 0 = all M tokens (verify/decode), 1 = last token only (prefill last chunk), 2 = skip lm_head (prefill non-last chunk)
  // When batch_seqs == true: B = M / seqs_S active slots x seqs_S tokens/slot (S=1 for normal batch, S=K+1 for batched MTP verify!).
  // Zero host syncs in exec_mode == 0 -> 100% CUDA Graph capturable!
#endif  // STRATA_GPU
#endif  // QWEN_FLASH_SEC_MOE_TIERED

#ifdef QWEN_FLASH_SEC_MOE_FWD_ROUTED
#ifdef STRATA_GPU
#if defined(__CUDACC__) && !defined(STRATA_HIP_AMD)
      // [Wave 11 / H4] GPU Hessian H_gu = X^T X accumulation (0 overhead when moe_hess_d_gu == nullptr)
      if (moe_hess_d_gu != nullptr && cublas != nullptr) {
        const float one = 1.0f;
        const cudaDataType_t xt = ffn_mixed_is_bf16 ? CUDA_R_16BF : CUDA_R_32F;
        const cublasComputeType_t ct = (xt == CUDA_R_32F) ? CUBLAS_COMPUTE_32F_PEDANTIC : CUBLAS_COMPUTE_32F;
        cublasSetStream(cublas, stream);
        cublasGemmEx(cublas, CUBLAS_OP_N, CUBLAS_OP_T, H, H, M, &one,
                     d_mixed, xt, H, d_mixed, xt, H, &one,
                     moe_hess_d_gu + static_cast<size_t>(il) * H * H, CUDA_R_32F, H,
                     ct, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
      }
#endif

      // 6+7. MoE Router + Sparse MoE + Shared Expert
      // V9.2/V12.7 overlap: run Router SOLO at 218 GB/s, then overlap Shared Expert on copy_stream ONLY with Router Top-K
      // (+ k_moe_group_entries) and join BEFORE Sparse MoE so moe_gate_up runs 100% SOLO at 258+ GB/s (0 SM contention!)
      const bool shexp_stream_isolated_f16 =
          (allow_batch_f16in && ffn_mixed_h_ready && ffn_mixed_h_ptr != nullptr &&
           L.ffn_gate_shexp.qtype == GGML_NVFP4 && L.ffn_up_shexp.qtype == GGML_NVFP4 && L.ffn_down_shexp.qtype == GGML_NVFP4 &&
           (L.ffn_gate_shexp.cols & 63) == 0 && (L.ffn_down_shexp.cols & 63) == 0 && d_shexp_u != nullptr);
      const bool is_w3_moe_layer = (ep_size <= 1 && cfg.exec_mode == 0 &&
                                    is_w3_qtype(L.ffn_gate_exps.qtype) && is_w3_qtype(L.ffn_down_exps.qtype) &&
                                    d_w3_xq != nullptr && d_w3_hq != nullptr);
      const bool w3_shexp_iso = (is_w3_moe_layer && is_w3_qtype(L.ffn_gate_shexp.qtype) &&
                                 is_w3_qtype(L.ffn_up_shexp.qtype) && is_w3_qtype(L.ffn_down_shexp.qtype) &&
                                 M <= kMaxBatchVerM);
      bool shexp_group_stage1_ready = false;
#ifdef STRATA_GPU
      // [Wave 11 / H2] Protect PHOTON Stage 1/3/4 (mode != 0 && mode != 2) & L0..L3, L36..L39, Full-Attn layers
      const bool hd_photon_protect =
#ifndef STRATA_HIP_AMD
          (photon_ctx != nullptr && photon_ctx->mode != 0 && photon_ctx->mode != 2);
#else
          false;
#endif
      const bool hd_skip_routed_moe =
          (!hd_photon_protect && cfg.exec_mode == 0 && ep_size <= 1 &&
           !cd_active && !layer_has_lora &&
           hd_sparsity.should_skip_routed_moe(il, L.is_full != 0, cfg.n_layers));
      // Hyper-MoE Mode B (24 audited safe middle GDN layers) & Hyper-Loop LatentLoop early-pass thinning (default OFF).
      // Guarded to cfg.exec_mode == 0 so tiered CPU/GPU offload (exec_mode == 1) never dereferences -1 sentinel IDs.
      const bool hypermoe_mode_b_pre =
          (!hd_photon_protect && cfg.exec_mode == 0 && K_exp <= 16 &&
           hypermoe_cfg.is_mode_b_layer_eligible(il, L.is_full != 0, cfg.n_layers));
      const int32_t hyperloop_eff_k_pre =
          (cfg.exec_mode == 0)
              ? strata::hyperloop::effective_latentloop_topk(
                    loop_pass, eff_loop_T, il,
                    loop_pack.loaded ? loop_pack.core_start : 0,
                    loop_pack.loaded ? loop_pack.core_end : 0,
                    K_exp, hyperloop_cfg)
              : K_exp;
      const bool hyperloop_thin_pre = (!hd_photon_protect && cfg.exec_mode == 0 && hyperloop_eff_k_pre < K_exp);
#else
      constexpr bool hd_photon_protect = false;
      constexpr bool hd_skip_routed_moe = false;
      constexpr bool hypermoe_mode_b_pre = false;
      const int32_t hyperloop_eff_k_pre = K_exp;
      constexpr bool hyperloop_thin_pre = false;
#endif
      bool shexp_forked = false;
      bool shexp_joined = false;
#ifdef STRATA_HIP_AMD
      static const int32_t hip_overlap_shexp_mode = []() {
        const char* ev = getenv("STRATA_HIP_OVERLAP_SHEXP");
        return (ev && ev[0]) ? atoi(ev) : 3;
      }();
      static const bool hip_router_q8_en = []() {
        const char* ev = getenv("STRATA_HIP_ROUTER_Q8");
        return !(ev && ev[0] == '0');
      }();
      static const bool hip_router_i4h_en = (getenv("STRATA_HIP_ROUTER_I4H") && atoi(getenv("STRATA_HIP_ROUTER_I4H")) != 0);
      const bool shexp_has_lora = (cur_loras != nullptr && cur_loras->any_shexp);
      const bool router_has_lora = (layer_has_lora && cur_loras->has(LP_FFN_GATE_INP));
      const bool hip_m1_fused_moe_shexp =
          (!shexp_has_lora && cfg.exec_mode == 0 && ep_size <= 1 && M == 1 && !save_verify_bufs && d_fp16_x != nullptr &&
           (L.ffn_gate_exps.qtype == GGML_I4_H || L.ffn_gate_exps.qtype == GGML_Q3_H || L.ffn_gate_exps.qtype == GGML_Q2_H) &&
           L.ffn_up_exps.qtype == L.ffn_gate_exps.qtype && L.ffn_down_exps.qtype == L.ffn_gate_exps.qtype &&
           L.ffn_gate_shexp.qtype == GGML_I4_H && L.ffn_up_shexp.qtype == GGML_I4_H && L.ffn_down_shexp.qtype == GGML_I4_H &&
           L.ffn_gate_shexp.rows == L.ffn_gate_exps.rows && L.ffn_gate_shexp.cols == L.ffn_gate_exps.cols &&
           L.ffn_down_shexp.rows == L.ffn_down_exps.rows && L.ffn_down_shexp.cols == L.ffn_down_exps.cols &&
           (L.ffn_gate_exps.cols & 127) == 0 && (L.ffn_down_exps.cols & 127) == 0 &&
           (L.ffn_gate_shexp.row_bytes & 15) == 0 && (L.ffn_up_shexp.row_bytes & 15) == 0 && (L.ffn_down_shexp.row_bytes & 15) == 0 &&
           scratch_max_m >= 2);
      const bool hip_small_fused_moe_shexp =
          (!shexp_has_lora && cfg.exec_mode == 0 && ep_size <= 1 && M >= 2 && M <= 8 && d_fp16_x != nullptr &&
           (L.ffn_gate_exps.qtype == GGML_I4_H || L.ffn_gate_exps.qtype == GGML_Q3_H || L.ffn_gate_exps.qtype == GGML_Q2_H) &&
           L.ffn_up_exps.qtype == L.ffn_gate_exps.qtype && L.ffn_down_exps.qtype == L.ffn_gate_exps.qtype &&
           L.ffn_gate_shexp.qtype == GGML_I4_H && L.ffn_up_shexp.qtype == GGML_I4_H && L.ffn_down_shexp.qtype == GGML_I4_H &&
           L.ffn_gate_shexp.rows == L.ffn_gate_exps.rows && L.ffn_gate_shexp.cols == L.ffn_gate_exps.cols &&
           L.ffn_down_shexp.rows == L.ffn_down_exps.rows && L.ffn_down_shexp.cols == L.ffn_down_exps.cols &&
           (L.ffn_gate_exps.cols & 127) == 0 && (L.ffn_down_exps.cols & 127) == 0 &&
           (L.ffn_gate_shexp.row_bytes & 15) == 0 && (L.ffn_up_shexp.row_bytes & 15) == 0 && (L.ffn_down_shexp.row_bytes & 15) == 0 &&
           (L.ffn_gate_exps.row_bytes & 15) == 0 && (L.ffn_up_exps.row_bytes & 15) == 0 && (L.ffn_down_exps.row_bytes & 15) == 0 &&
           (L.gate_exp_bytes & 15) == 0 && (L.up_exp_bytes & 15) == 0 && (L.down_exp_bytes & 15) == 0 &&
           M * K_exp <= 128 && scratch_max_m >= M + 1);
      const bool shexp_v17_dec_iso_hip =
          (!shexp_has_lora && hip_overlap_shexp_mode > 0 && cfg.exec_mode == 0 && copy_stream != nullptr && ep_size <= 1 &&
           M >= 1 && M <= 47 && (M >= strata_hip_v18_nvfp4_min_m() || M >= strata_hip_v17_nvfp4_min_m()) &&
           d_hip_shexp_xq != nullptr && d_shexp_g != nullptr && d_shexp_u != nullptr &&
           L.ffn_gate_shexp.qtype == GGML_NVFP4 && L.ffn_up_shexp.qtype == GGML_NVFP4 && L.ffn_down_shexp.qtype == GGML_NVFP4 &&
           (H & 127) == 0 && (cfg.shexp_inter & 127) == 0);
      const bool shexp_v16_iso_hip =
          shexp_v17_dec_iso_hip ||
          (!shexp_has_lora && hip_overlap_shexp_mode > 0 && cfg.exec_mode == 0 && copy_stream != nullptr && ep_size <= 1 &&
           M >= 128 && d_hip_shexp_xq != nullptr && d_shexp_g != nullptr && d_shexp_u != nullptr &&
           L.ffn_gate_shexp.qtype == GGML_NVFP4 && L.ffn_gate_shexp.q8_prefill_ptr != nullptr &&
           L.ffn_up_shexp.qtype == GGML_NVFP4 && L.ffn_up_shexp.q8_prefill_ptr != nullptr &&
           L.ffn_down_shexp.qtype == GGML_NVFP4 && L.ffn_down_shexp.q8_prefill_ptr != nullptr &&
           (H & 127) == 0 && (cfg.shexp_inter & 127) == 0 && !save_verify_bufs);
      const bool shexp_stream_isolated_hip =
          shexp_v16_iso_hip ||
          (!shexp_has_lora && hip_overlap_shexp_mode > 0 && cfg.exec_mode == 0 && copy_stream != nullptr && ep_size <= 1 &&
           M >= 128 && d_fp16_x != nullptr && d_shexp_g != nullptr && d_shexp_u != nullptr &&
           ((L.ffn_gate_shexp.qtype == GGML_I4_H && L.ffn_up_shexp.qtype == GGML_I4_H && L.ffn_down_shexp.qtype == GGML_I4_H &&
             (L.ffn_gate_exps.qtype == GGML_I4_H || L.ffn_gate_exps.qtype == GGML_Q3_H || L.ffn_gate_exps.qtype == GGML_Q2_H)) ||
            hip_w3_i4h_moe) &&
           (H & 255) == 0 && (cfg.shexp_inter & 127) == 0 && cfg.shexp_inter <= 1024 && !save_verify_bufs);
      const bool use_hip_rt_i4h =
          (hip_router_i4h_en && M >= 128 && L.ffn_gate_inp_i4h.ptr != nullptr && d_fp16_x != nullptr &&
           (H & 255) == 0 && (L.ffn_gate_inp.rows & 127) == 0 && !save_verify_bufs);
      const bool use_hip_rt_q8 =
          (!use_hip_rt_i4h && hip_router_q8_en && M >= 128 && L.ffn_gate_inp_q8 != nullptr && L.ffn_gate_inp_q8s != nullptr &&
           d_moe_down_tmp != nullptr && (H & 63) == 0 && !save_verify_bufs);
      static const bool hip_v18_router_en = !(getenv("STRATA_HIP_V18_ROUTER") && atoi(getenv("STRATA_HIP_V18_ROUTER")) == 0);
      const bool use_hip_rt_v18 =
          (hip_v18_router_en && !use_hip_rt_i4h && !use_hip_rt_q8 && hip_router_q8_en && M >= 1 && M <= 16 &&
           !ffn_mixed_is_bf16 && !hip_m1_ffn_fwht_ready &&
           L.ffn_gate_inp_q8 != nullptr && L.ffn_gate_inp_q8s != nullptr && L.ffn_gate_inp_q8_h256 &&
           d_moe_down_tmp != nullptr && d_fp16_x != nullptr && (H & 255) == 0);
      const bool use_hip_rt_q8_wmma_small =
          (!use_hip_rt_i4h && !use_hip_rt_q8 && !use_hip_rt_v18 && hip_router_q8_en && M >= 2 && M <= 32 && !ffn_mixed_is_bf16 &&
           L.ffn_gate_inp_q8 != nullptr && L.ffn_gate_inp_q8s != nullptr && L.ffn_gate_inp_q8_h256 &&
           d_moe_down_tmp != nullptr && d_fp16_x != nullptr && (H & 255) == 0 && (H >> 8) <= 16 &&
           (L.ffn_gate_inp.rows & 15) == 0);
      const bool use_hip_rt_q8_small =
          (!use_hip_rt_i4h && !use_hip_rt_q8 && !use_hip_rt_v18 && !use_hip_rt_q8_wmma_small && hip_router_q8_en && M >= 1 && M <= 16 && !ffn_mixed_is_bf16 &&
           L.ffn_gate_inp_q8 != nullptr && L.ffn_gate_inp_q8s != nullptr && L.ffn_gate_inp_q8_h256 &&
           d_fp16_x != nullptr && (H & 255) == 0);
      bool hip_pre_x_i4h_done = false;
      bool hip_shexp_ov_f16 = false;
      bool hip_m1_x_fwht_ready = false;
      const int8_t*   hip_rt_x_i8  = nullptr;
      const _Float16* hip_rt_x_i8s = nullptr;
      auto ensure_hip_x_i4h = [&](int8_t* x_i8_out, _Float16* x_i8s_out) {
        if (hip_pre_x_i4h_done) return;
        const size_t q_bytes = ((static_cast<size_t>(M) * H >> 1) + 15u) & ~size_t(15u);
        uint32_t* x_q = reinterpret_cast<uint32_t*>(d_fp16_x);
        _Float16* x_s = reinterpret_cast<_Float16*>(reinterpret_cast<uint8_t*>(d_fp16_x) + q_bytes);
        const bool fuse_sg_now = (!ffn_shexp_gate_done && L.ffn_gate_inp_shexp != nullptr && d_shexp_gate_s != nullptr && (H >> 8) <= 16);
        const float* sg_w_p = fuse_sg_now ? L.ffn_gate_inp_shexp : nullptr;
        float* sg_o_p = fuse_sg_now ? d_shexp_gate_s : nullptr;
        if (strata_hip_i4h_pb_enabled() && !ffn_mixed_is_i8 && (H & 255) == 0 && (H >> 8) <= 16) {
          if (ffn_mixed_is_bf16) {
            k_rdna35_quant_act_pb_and_i8<false, true> <<<M, 256, 0, stream>>>(
                d_mixed, x_q, x_s, x_i8_out, x_i8s_out, M, H, sg_w_p, sg_o_p, cfg.is_neutr, d_tbl, d_excess, d_tail);
          } else {
            k_rdna35_quant_act_pb_and_i8<false, false><<<M, 256, 0, stream>>>(
                d_mixed, x_q, x_s, x_i8_out, x_i8s_out, M, H, sg_w_p, sg_o_p, cfg.is_neutr, d_tbl, d_excess, d_tail);
          }
        } else if (ffn_mixed_is_i8) {
          const _Float16* ffn_mi8_s = reinterpret_cast<const _Float16*>(
              reinterpret_cast<const uint8_t*>(d_mixed) + ((static_cast<size_t>(M) * H + 255u) & ~size_t(255u)));
          k_rdna35_quant_act_to_i4h_256_1sc<false, false, true><<<M, 256, 0, stream>>>(
              d_mixed, x_q, x_s, M, H, x_i8_out, x_i8s_out, sg_w_p, sg_o_p, cfg.is_neutr, d_tbl, d_excess, d_tail, ffn_mi8_s);
        } else if (ffn_mixed_is_bf16) {
          k_rdna35_quant_act_to_i4h_256_1sc<false, true> <<<M, 256, 0, stream>>>(
              d_mixed, x_q, x_s, M, H, x_i8_out, x_i8s_out, sg_w_p, sg_o_p, cfg.is_neutr, d_tbl, d_excess, d_tail);
        } else {
          k_rdna35_quant_act_to_i4h_256_1sc<false, false><<<M, 256, 0, stream>>>(
              d_mixed, x_q, x_s, M, H, x_i8_out, x_i8s_out, sg_w_p, sg_o_p, cfg.is_neutr, d_tbl, d_excess, d_tail);
        }
        if (fuse_sg_now) ffn_shexp_gate_done = true;
        hip_pre_x_i4h_done = true;
      };
      cudaEvent_t ev_rt_cur = ev_router_done_l[il & (kMaxOverlapEvents - 1)];
      cudaEvent_t ev_sh_cur = ev_miss_dma_done_l[il & (kMaxOverlapEvents - 1)];
      auto launch_hip_shexp_ov = [&]() {
        if (!shexp_v16_iso_hip) ensure_hip_x_i4h(nullptr, nullptr);
        CAP_CHECK(cudaEventRecord(ev_rt_cur, stream));
        CAP_CHECK(cudaStreamWaitEvent(copy_stream, ev_rt_cur, 0));
        const bool next_can_f16_sh =
            (!lstep.force_no_fuse_next) &&
            (!shexp_v17_dec_iso_hip && M >= 128 && !save_verify_bufs) &&
            (il + 1 < cfg.n_layers) && !layers[static_cast<size_t>(il + 1)].is_ple && (H & 3) == 0 && hc <= 4 &&
            (use_prefill_hc || (allow_batch_f16in && !v125_hc_s8_mma)) && all_trunk_mixed_nvfp4 && (!batch_seqs || is_batch_prefill);  // [W7-A]
        hip_shexp_ov_f16 = launch_shexp_batch(
            L, M, copy_stream, !shexp_v16_iso_hip, b_fast_q8, ffn_mixed_is_bf16, next_can_f16_sh, ffn_shexp_gate_done,
            nullptr, eff_dense_nv_min_m, ffn_mixed_nv_s2,
            shexp_v16_iso_hip ? static_cast<void*>(d_hip_shexp_xq) : static_cast<void*>(d_shexp_u));
        CAP_CHECK(cudaEventRecord(ev_sh_cur, copy_stream));
        shexp_forked = true;
      };
      if (shexp_stream_isolated_hip && hip_overlap_shexp_mode == 2 && !use_hip_rt_q8 && !use_hip_rt_q8_wmma_small) {
        launch_hip_shexp_ov();
      }
      const bool overlap_shexp = (!shexp_has_lora && !hip_m1_fused_moe_shexp && !hip_small_fused_moe_shexp && cfg.exec_mode == 0 && copy_stream != nullptr && (w3_shexp_iso || M < 12 || shexp_stream_isolated_f16 || shexp_stream_isolated_hip));
      constexpr bool b32_plan_pair_ok = false;
      constexpr bool b32_plan_shexp_ok = false;
      constexpr bool w8_m1_fused_moe_shexp = false;    // [W8-A]
      constexpr bool w8_shexp_stream_iso_nv = false;   // [W8-A]
      bool hip_router_logits_bf16 = false;
      bool hip_m1_router_fused = false;
      const bool prune_router_now = (M <= kMaxVerifyM || moe_prune_all_m) &&
                                    (moe_prune_mass_thresh > 0.0f || (moe_prune_max_k > 0 && moe_prune_max_k < K_exp));
      if (use_hip_rt_i4h) {
        ensure_hip_x_i4h(nullptr, nullptr);
        const size_t q_bytes = ((static_cast<size_t>(M) * H >> 1) + 15u) & ~size_t(15u);
        const uint32_t* x_q = reinterpret_cast<const uint32_t*>(d_fp16_x);
        const _Float16* x_s = reinterpret_cast<const _Float16*>(reinterpret_cast<const uint8_t*>(d_fp16_x) + q_bytes);
        dim3 g_rt((L.ffn_gate_inp.rows + 127) >> 7, (M + 127) >> 7);
        k_rdna35_gemm_i4h_1sc_turbo<2, false><<<g_rt, 256, 0, stream>>>(
            L.ffn_gate_inp_i4h.ptr, L.ffn_gate_inp.rows, H, L.ffn_gate_inp_i4h.row_bytes,
            x_q, x_s, M, d_router_logits, 1.0f);
      } else if (use_hip_rt_q8) {
        const size_t xi8_b = (static_cast<size_t>(M) * H + 255u) & ~size_t(255u);
        int8_t*   x_i8  = reinterpret_cast<int8_t*>(d_moe_down_tmp);
        _Float16* x_i8s = reinterpret_cast<_Float16*>(reinterpret_cast<uint8_t*>(d_moe_down_tmp) + xi8_b);
        if (L.ffn_gate_inp_q8_h256 && d_fp16_x != nullptr && (H & 255) == 0 && (H >> 8) <= 16) {
          // Wave 7F: Single-pass fused H256 quant emits BOTH x_q/x_s (for shexp+moe_gu) AND x_i8/x_i8s (for router)!
          ensure_hip_x_i4h(x_i8, x_i8s);
        } else {
          if (ffn_mixed_is_bf16) k_rdna35_quant_rows_to_i8<true> <<<M, 256, 0, stream>>>(d_mixed, x_i8, x_i8s, M, H);
          else                   k_rdna35_quant_rows_to_i8<false><<<M, 256, 0, stream>>>(d_mixed, x_i8, x_i8s, M, H);
        }
        dim3 g_rt((L.ffn_gate_inp.rows + 127) >> 7, (M + 127) >> 7);
        k_rdna35_router_gemm_iu8_wmma<<<g_rt, 256, 0, stream>>>(
            L.ffn_gate_inp_q8, reinterpret_cast<const _Float16*>(L.ffn_gate_inp_q8s),
            x_i8, x_i8s, d_router_logits, M, L.ffn_gate_inp.rows, H);
      } else if (use_hip_rt_v18) {
        const size_t xi8_b = (static_cast<size_t>(M) * H + 255u) & ~size_t(255u);
        int8_t*   rt_xq = reinterpret_cast<int8_t*>(d_moe_down_tmp);
        _Float16* rt_xs = reinterpret_cast<_Float16*>(reinterpret_cast<uint8_t*>(d_moe_down_tmp) + xi8_b);
        const uint32_t gfw = static_cast<uint32_t>((static_cast<int64_t>(M) * (H >> 8) + 7) >> 3);
        if (M <= 8) {
          k_rdna35_fwht_f32_to_f16_and_q8_b256<<<gfw, 256, 0, stream>>>(d_mixed, d_fp16_x, rt_xq, rt_xs, M, H);
          hip_m1_x_fwht_ready = true;
        } else {
          // Wave V21: M=9..32 single-pass Q8_B256 FWHT feeds BOTH 64-CTA SUDOT4 router AND V21 SUDOT4 MoE GU (0 duplicate FWHT!)
          k_rdna35_fwht_quant_i8_blk<256><<<gfw, 256, 0, stream>>>(d_mixed, rt_xq, rt_xs, M, H);
          hip_m1_x_fwht_ready = false;
        }
        hip_rt_x_i8  = rt_xq;
        hip_rt_x_i8s = rt_xs;
        const int gx = (L.ffn_gate_inp.rows + 3) >> 2;
        static const bool hip_fuse_router_v18 = []() {
          const char* e = getenv("STRATA_HIP_FUSE_ROUTER");
          return !(e && atoi(e) == 0);
        }();
        if (hip_fuse_router_v18 && !router_has_lora && !hypermoe_mode_b_pre && !hyperloop_thin_pre && M == 1 &&
            d_coop_cnt != nullptr && r_tok_bi == nullptr && cfg.n_experts <= 512 && K_exp <= 16) {
          k_rdna35_router_gemv_i8_h256_sudot4_v18<1, true><<<gx, 128, 0, stream>>>(
              L.ffn_gate_inp_q8, reinterpret_cast<const _Float16*>(L.ffn_gate_inp_q8s),
              rt_xq, rt_xs, 0, 1, d_router_logits, L.ffn_gate_inp.rows, H,
              d_coop_cnt + 64, d_sel_ids, d_sel_weights, K_exp,
              cfg.is_neutr, d_tbl, d_excess, d_tail,
              prune_router_now ? moe_prune_mass_thresh : 0.0f,
              prune_router_now ? moe_prune_min_k : 1,
              prune_router_now ? moe_prune_max_k : 0);
          hip_m1_router_fused = true;
        } else {
          auto run_rt_v18 = [&](auto bm_tag, int32_t m_o, int32_t m_c) {
            constexpr int BM = decltype(bm_tag)::value;
            k_rdna35_router_gemv_i8_h256_sudot4_v18<BM, false><<<gx, 128, 0, stream>>>(
                L.ffn_gate_inp_q8, reinterpret_cast<const _Float16*>(L.ffn_gate_inp_q8s),
                rt_xq, rt_xs, m_o, m_c, d_router_logits, L.ffn_gate_inp.rows, H);
          };
          if      (M == 1) run_rt_v18(std::integral_constant<int, 1>{}, 0, 1);
          else if (M == 2) run_rt_v18(std::integral_constant<int, 2>{}, 0, 2);
          else if (M == 3) run_rt_v18(std::integral_constant<int, 3>{}, 0, 3);
          else if (M == 4) run_rt_v18(std::integral_constant<int, 4>{}, 0, 4);
          else if (M == 5) run_rt_v18(std::integral_constant<int, 5>{}, 0, 5);
          else if (M == 6) run_rt_v18(std::integral_constant<int, 6>{}, 0, 6);
          else if (M == 7) run_rt_v18(std::integral_constant<int, 7>{}, 0, 7);
          else if (M == 8) run_rt_v18(std::integral_constant<int, 8>{}, 0, 8);
          else if (M <= 16) run_rt_v18(std::integral_constant<int, 16>{}, 0, M);
          else {
            for (int32_t mo = 0; mo < M; mo += 16) {
              const int32_t mc = std::min<int32_t>(16, M - mo);
              run_rt_v18(std::integral_constant<int, 16>{}, mo, mc);
            }
          }
        }
      } else if (use_hip_rt_q8_wmma_small) {
        const size_t xi8_b = (static_cast<size_t>(M) * H + 255u) & ~size_t(255u);
        int8_t*   x_i8  = reinterpret_cast<int8_t*>(d_moe_down_tmp);
        _Float16* x_i8s = reinterpret_cast<_Float16*>(reinterpret_cast<uint8_t*>(d_moe_down_tmp) + xi8_b);
        ensure_hip_x_i4h(x_i8, x_i8s);
        const dim3 g_rt(L.ffn_gate_inp.rows >> 4, 1);
        if (M <= 16) {
          k_rdna35_router_gemm_iu8_wmma_small<16><<<g_rt, 128, 0, stream>>>(
              L.ffn_gate_inp_q8, reinterpret_cast<const _Float16*>(L.ffn_gate_inp_q8s),
              x_i8, x_i8s, d_router_logits, M, L.ffn_gate_inp.rows, H);
        } else {
          k_rdna35_router_gemm_iu8_wmma_small<32><<<g_rt, 128, 0, stream>>>(
              L.ffn_gate_inp_q8, reinterpret_cast<const _Float16*>(L.ffn_gate_inp_q8s),
              x_i8, x_i8s, d_router_logits, M, L.ffn_gate_inp.rows, H);
        }
      } else if (use_hip_rt_q8_small) {
        if (!(M >= 1 && M <= 9 && hip_m1_ffn_fwht_ready)) {
          const uint32_t gfw = static_cast<uint32_t>((static_cast<int64_t>(M) * (H >> 8) + 7) >> 3);
          k_rdna35_fwht_f32_to_f16_blk<256><<<gfw, 256, 0, stream>>>(d_mixed, d_fp16_x, M, H);
        }
        const int gx = (L.ffn_gate_inp.rows + 7) >> 3;
        auto run_rt_i8 = [&](auto bm_tag, int32_t off, int32_t cnt) {
          constexpr int BM = decltype(bm_tag)::value;
          k_rdna35_router_gemv_i8_h256<BM><<<gx, 256, 0, stream>>>(
              L.ffn_gate_inp_q8, reinterpret_cast<const _Float16*>(L.ffn_gate_inp_q8s),
              d_fp16_x, off, cnt, d_router_logits, L.ffn_gate_inp.rows, H);
        };
        static const bool hip_fuse_router = []() {
          const char* e = getenv("STRATA_HIP_FUSE_ROUTER");
          return !(e && atoi(e) == 0);
        }();
        static const bool hip_rt_flat = []() {
          const char* e = getenv("STRATA_HIP_RT_FLAT");
          return (e && atoi(e) != 0);
        }();
        if (hip_fuse_router && !router_has_lora && !hypermoe_mode_b_pre && !hyperloop_thin_pre && M == 1 &&
            d_coop_cnt != nullptr && r_tok_bi == nullptr && cfg.n_experts <= 512 && K_exp <= 16) {
          // Wave 9L + Wave 11: Cooperative Last-CTA Fused Router GEMV + Softmax + Top-K for M == 1 (M>=2 uses 0-LDS 8.0us GEMV + parallel M-CTA softmax!)
          if (hip_rt_flat) {
            k_rdna35_router_gemv_i8_h256<1, true, true><<<gx, 256, 0, stream>>>(
                L.ffn_gate_inp_q8, reinterpret_cast<const _Float16*>(L.ffn_gate_inp_q8s),
                d_fp16_x, 0, 1, d_router_logits, L.ffn_gate_inp.rows, H,
                d_coop_cnt + 64, d_sel_ids, d_sel_weights, K_exp,
                cfg.is_neutr, d_tbl, d_excess, d_tail,
                prune_router_now ? moe_prune_mass_thresh : 0.0f,
                prune_router_now ? moe_prune_min_k : 1,
                prune_router_now ? moe_prune_max_k : 0);
          } else {
            k_rdna35_router_gemv_i8_h256<1, true, false><<<gx, 256, 0, stream>>>(
                L.ffn_gate_inp_q8, reinterpret_cast<const _Float16*>(L.ffn_gate_inp_q8s),
                d_fp16_x, 0, 1, d_router_logits, L.ffn_gate_inp.rows, H,
                d_coop_cnt + 64, d_sel_ids, d_sel_weights, K_exp,
                cfg.is_neutr, d_tbl, d_excess, d_tail,
                prune_router_now ? moe_prune_mass_thresh : 0.0f,
                prune_router_now ? moe_prune_min_k : 1,
                prune_router_now ? moe_prune_max_k : 0);
          }
          hip_m1_router_fused = true;
        } else if (M == 1) run_rt_i8(std::integral_constant<int, 1>{}, 0, 1);
        else if (M == 2) run_rt_i8(std::integral_constant<int, 2>{}, 0, 2);
        else if (M == 3) run_rt_i8(std::integral_constant<int, 3>{}, 0, 3);
        else if (M == 4) run_rt_i8(std::integral_constant<int, 4>{}, 0, 4);
        else if (M == 5) run_rt_i8(std::integral_constant<int, 5>{}, 0, 5);
        else if (M == 6) run_rt_i8(std::integral_constant<int, 6>{}, 0, 6);
        else if (M == 7) run_rt_i8(std::integral_constant<int, 7>{}, 0, 7);
        else if (M == 8) run_rt_i8(std::integral_constant<int, 8>{}, 0, 8);
        else if (M == 9) run_rt_i8(std::integral_constant<int, 9>{}, 0, 9);
        else {
          for (int32_t off = 0; off < M; off += 8) {
            const int32_t cnt = (M - off < 8) ? (M - off) : 8;
            run_rt_i8(std::integral_constant<int, 8>{}, off, cnt);
          }
        }
        hip_m1_x_fwht_ready = (M >= 1 && M <= 9);
      } else if (!router_has_lora && cublas != nullptr && M >= 16 && cfg.n_experts <= 512 && K_exp <= 16 &&
                 L.ffn_gate_inp.qtype == GGML_BF16 && (ffn_mixed_is_bf16 || hip_ffn_bf16_in_fp16x)) {
        const __nv_bfloat16* x_rt_bf = ffn_mixed_is_bf16
            ? reinterpret_cast<const __nv_bfloat16*>(d_mixed)
            : reinterpret_cast<const __nv_bfloat16*>(d_fp16_x);
        const float alpha_rt = 1.0f, beta_rt = 0.0f;
        cublasSetStream(cublas, stream);
        if (cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                         L.ffn_gate_inp.rows, M, H,
                         &alpha_rt,
                         L.ffn_gate_inp.ptr, CUDA_R_16BF, H,
                         x_rt_bf, CUDA_R_16BF, H,
                         &beta_rt,
                         reinterpret_cast<__nv_bfloat16*>(d_router_logits), CUDA_R_16BF, L.ffn_gate_inp.rows,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS) {
          hip_router_logits_bf16 = true;
        } else {
          dispatch_gemm_q8_1_cuda(L.ffn_gate_inp, q_mix_u, d_mixed, M, d_router_logits, 1.0f, stream, cublas, d_fp16_w,
                                  ffn_mixed_is_bf16 ? reinterpret_cast<__half*>(d_mixed) : d_fp16_x,
                                  (ffn_mixed_is_bf16 || hip_ffn_bf16_in_fp16x), nv_mix_u, nvfp4_mma_min_m);
        }
      } else {
        dispatch_gemm_q8_1_cuda(L.ffn_gate_inp, q_mix_u, d_mixed, M, d_router_logits, 1.0f, stream, cublas, d_fp16_w,
                                ffn_mixed_is_bf16 ? reinterpret_cast<__half*>(d_mixed) : d_fp16_x,
                                (ffn_mixed_is_bf16 || hip_ffn_bf16_in_fp16x), nv_mix_u, nvfp4_mma_min_m);
      }
      if (layer_has_lora) {
        if (!overlap_shexp && cur_loras->groups[LG_FFN_IN].active()) {
          const auto& grp = cur_loras->groups[LG_FFN_IN];
          if (ffn_mixed_is_bf16) loop_pack.apply_lora_group_stage1<2>(grp, d_mixed, M, cublas, stream);
          else                   loop_pack.apply_lora_group_stage1<0>(grp, d_mixed, M, cublas, stream);
          loop_pack.apply_lora_group_stage2_proj<0, true>(cur_loras, grp, LP_FFN_GATE_INP, d_router_logits, M, cublas, stream);
          shexp_group_stage1_ready = true;
        } else if (router_has_lora) {
          if (ffn_mixed_is_bf16) loop_pack.apply_lora<2, 0>(cur_loras, LP_FFN_GATE_INP, d_mixed, d_router_logits, M, cublas, stream);
          else                   loop_pack.apply_lora<0, 0>(cur_loras, LP_FFN_GATE_INP, d_mixed, d_router_logits, M, cublas, stream);
        }
      }
      if (shexp_stream_isolated_hip && (hip_overlap_shexp_mode != 2 || use_hip_rt_q8 || use_hip_rt_q8_wmma_small)) {
        launch_hip_shexp_ov();
      } else if (overlap_shexp && !shexp_stream_isolated_hip) {
        CAP_CHECK(cudaEventRecord(ev_rt_cur, stream));
        CAP_CHECK(cudaStreamWaitEvent(copy_stream, ev_rt_cur, 0));
        launch_shexp_batch(L, M, copy_stream, false, b_fast_q8, false, false, ffn_shexp_gate_done,
                           shexp_stream_isolated_f16 ? ffn_mixed_h_ptr : nullptr, eff_dense_nv_min_m,
                           0.0f, nullptr, nullptr, nullptr, w3_shexp_iso ? d_w3_scratch_s2 : nullptr);
        CAP_CHECK(cudaEventRecord(ev_sh_cur, copy_stream));
        shexp_forked = true;
      }
      constexpr bool cuda_m1_router_fused = false;
      constexpr bool cuda_small_router_fused = false;
      constexpr bool has_mixed_p6_gu_l = false;
      constexpr bool has_mixed_p6_dn_l = false;
      constexpr bool has_mixed_p6_any_l = false;
#else
      cudaEvent_t ev_rt_cur = ev_router_done_l[il & (kMaxOverlapEvents - 1)];
      cudaEvent_t ev_sh_cur = ev_miss_dma_done_l[il & (kMaxOverlapEvents - 1)];
      constexpr bool shexp_stream_isolated_hip = false;
      constexpr int32_t hip_overlap_shexp_mode = 0;
      constexpr bool hip_pre_x_i4h_done = false;
      constexpr bool hip_shexp_ov_f16 = false;
      constexpr bool hip_m1_fused_moe_shexp = false;
      constexpr bool hip_small_fused_moe_shexp = false;
      constexpr bool hip_m1_x_fwht_ready = false;
      constexpr bool hip_m1_router_fused = false;
      bool cuda_m1_router_fused = false;
      bool cuda_small_router_fused = false;
      bool rt_preserves_e4m3_ov = false;
      bool hd_grp_ready_pre = false;
      const bool prune_router_now = (M <= kMaxVerifyM || moe_prune_all_m) &&
                                    (moe_prune_mass_thresh > 0.0f || (moe_prune_max_k > 0 && moe_prune_max_k < K_exp));
      static const bool shexp_parity_env = []() {
        const char* ev = getenv("STRATA_SHEXP_PARITY_UNFUSED");
        return (ev && atoi(ev) != 0);
      }();
      const bool shexp_has_lora = (cur_loras != nullptr && cur_loras->any_shexp);
#if (defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0))
      const bool w3_shexp_early =
          (!hd_skip_routed_moe && !cd_active && !shexp_has_lora && !shexp_parity_env &&
           is_w3_moe_layer && M <= 32 && copy_stream != nullptr && d_w3_scratch_s2 != nullptr &&  // [LANE-F]
           ffn_mixed_w3_e4m3_ready && !ffn_mixed_is_bf16 &&
           is_w3_qtype(L.ffn_gate_shexp.qtype) && is_w3_qtype(L.ffn_up_shexp.qtype) && is_w3_qtype(L.ffn_down_shexp.qtype));
#else
      constexpr bool w3_shexp_early = false;
#endif
      const bool shexp_cap_now = (shexp_has_lora && M > kLoopSmallMMax) ? is_stream_capturing(stream) : false;
      const bool shexp_lora_ov_safe =
          (!shexp_has_lora ||
           (!is_w3_qtype(L.ffn_gate_shexp.qtype) && !is_w3_qtype(L.ffn_up_shexp.qtype) && !is_w3_qtype(L.ffn_down_shexp.qtype) &&
            L.ffn_gate_shexp.qtype != GGML_FP8_MMA && L.ffn_up_shexp.qtype != GGML_FP8_MMA && L.ffn_down_shexp.qtype != GGML_FP8_MMA &&
            (M <= kLoopSmallMMax || (!shexp_cap_now && loop_pack.cublas_s2 != nullptr))));
      // [M9-B1/B2] Opt-in sub-4-bit MIX1/E8P or Shared-Basis MoE active for this layer (default OFF -> 0 overhead)
#if defined(__CUDACC__) && !defined(STRATA_HIP_AMD)
      const bool use_mix1_moe = (cfg.exec_mode == 0 && ep_size <= 1 && !ffn_mixed_is_bf16 && mix1_moe_pack.has_layer(il));
      const bool use_sbm_moe  = (!use_mix1_moe && cfg.exec_mode == 0 && ep_size <= 1 && !ffn_mixed_is_bf16 &&
                                 sbm_pack.active_for_pass(il, loop_pass));
#else
      constexpr bool use_mix1_moe = false;
      constexpr bool use_sbm_moe  = false;
#endif
      // [W8-A] M=1 Fused NVFP4/P6 MoE + Shared Expert + Gate Scalar (kills 80 shexp launches + 80 cross-stream events/step!)
      // and M=2..5 Stream-Isolated NVFP4 Late-Join Shared Expert (overlaps shexp with MoE tail wave!).
      const bool w8_m1_gu_p6 =
          (L.ffn_gate_exps.p6_exp_s2 != nullptr && L.ffn_gate_exps.p6_exp_base_off != nullptr &&
           L.ffn_up_exps.p6_exp_s2 != nullptr && L.ffn_up_exps.p6_exp_base_off != nullptr);
      const bool w8_m1_dn_p6 =
          (L.ffn_down_exps.p6_exp_s2 != nullptr && L.ffn_down_exps.p6_exp_base_off != nullptr);
      const bool has_mixed_p6_gu_l = (L.gate_exp_off_dev != nullptr || L.up_exp_off_dev != nullptr);
      const bool has_mixed_p6_dn_l = (L.down_exp_off_dev != nullptr);
      const bool has_mixed_p6_any_l = (has_mixed_p6_gu_l || has_mixed_p6_dn_l);
      const bool w8_m1_fused_moe_shexp =
          (!hd_skip_routed_moe && !use_mix1_moe && !use_sbm_moe && !strata_no_w8_moe() && cfg.exec_mode == 0 && ep_size <= 1 && M == 1 &&
           !has_mixed_p6_gu_l && !has_mixed_p6_dn_l &&
           !cd_active && !shexp_has_lora && !shexp_parity_env && !is_w3_moe_layer && !ffn_mixed_is_bf16 &&
           d_mixed != nullptr && d_shexp_g != nullptr && d_shexp_out != nullptr &&
           L.ffn_gate_inp_shexp != nullptr && d_shexp_gate_s != nullptr && (H & 3) == 0 &&
           L.ffn_gate_exps.qtype == GGML_NVFP4 && L.ffn_up_exps.qtype == GGML_NVFP4 && L.ffn_down_exps.qtype == GGML_NVFP4 &&
           L.ffn_gate_shexp.qtype == GGML_NVFP4 && L.ffn_up_shexp.qtype == GGML_NVFP4 && L.ffn_down_shexp.qtype == GGML_NVFP4 &&
           L.ffn_gate_shexp.rows == L.ffn_gate_exps.rows && L.ffn_gate_shexp.cols == L.ffn_gate_exps.cols &&
           L.ffn_up_shexp.rows == L.ffn_up_exps.rows && L.ffn_up_shexp.cols == L.ffn_up_exps.cols &&
           L.ffn_down_shexp.rows == L.ffn_down_exps.rows && L.ffn_down_shexp.cols == L.ffn_down_exps.cols &&
           (L.ffn_gate_exps.rows & 3) == 0 && L.ffn_gate_exps.cols <= 2560 &&
           L.ffn_gate_exps.row_bytes <= 1456 && L.ffn_gate_exps.row_bytes == L.ffn_up_exps.row_bytes &&
           (w8_m1_gu_p6 ? ((L.ffn_gate_exps.cols & 255) == 0) : ((L.ffn_gate_exps.row_bytes & 15) == 0)) &&
           (L.gate_exp_bytes & 15) == 0 && (L.up_exp_bytes & 15) == 0 &&
           (reinterpret_cast<uintptr_t>(L.ffn_gate_exps.ptr) & 15) == 0 &&
           (reinterpret_cast<uintptr_t>(L.ffn_up_exps.ptr) & 15) == 0 &&
           (L.ffn_down_exps.rows & 15) == 0 && L.ffn_down_exps.cols <= 768 && L.ffn_down_exps.row_bytes <= 448 &&
           (w8_m1_dn_p6 ? ((L.ffn_down_exps.cols & 255) == 0) : ((L.ffn_down_exps.row_bytes & 15) == 0)) &&
           (L.down_exp_bytes & 15) == 0 && (reinterpret_cast<uintptr_t>(L.ffn_down_exps.ptr) & 15) == 0 &&
           L.ffn_gate_shexp.row_bytes <= 1456 && L.ffn_up_shexp.row_bytes <= 1456 && L.ffn_down_shexp.row_bytes <= 448 &&
           (L.ffn_gate_shexp.p6_dense_active ? ((L.ffn_gate_shexp.cols & 255) == 0) : ((L.ffn_gate_shexp.row_bytes & 15) == 0)) &&
           (L.ffn_up_shexp.p6_dense_active ? ((L.ffn_up_shexp.cols & 255) == 0) : ((L.ffn_up_shexp.row_bytes & 15) == 0)) &&
           (L.ffn_down_shexp.p6_dense_active ? ((L.ffn_down_shexp.cols & 255) == 0) : ((L.ffn_down_shexp.row_bytes & 15) == 0)) &&
           (reinterpret_cast<uintptr_t>(L.ffn_gate_shexp.ptr) & 15) == 0 &&
           (reinterpret_cast<uintptr_t>(L.ffn_up_shexp.ptr) & 15) == 0 &&
           (reinterpret_cast<uintptr_t>(L.ffn_down_shexp.ptr) & 15) == 0);
      const bool w8_shexp_stream_iso_nv =
          (!hd_skip_routed_moe && !use_mix1_moe && !use_sbm_moe && !strata_no_w8_moe() && !shexp_stream_isolated_f16 && M >= 2 && M <= 5 &&
           !cd_active && !shexp_has_lora && !shexp_parity_env && !is_w3_moe_layer && !ffn_mixed_is_bf16 &&
           L.ffn_gate_shexp.qtype == GGML_NVFP4 && L.ffn_up_shexp.qtype == GGML_NVFP4 && L.ffn_down_shexp.qtype == GGML_NVFP4 &&
           L.ffn_gate_exps.qtype == GGML_NVFP4 && L.ffn_down_exps.qtype == GGML_NVFP4 &&
           L.ffn_gate_shexp.cols <= 2560 && L.ffn_down_shexp.cols <= 768);
      const bool b32_plan_allow = (batch_seqs && !is_batch_prefill);
      const int32_t b32_plan_mode =
          (!has_mixed_p6_any_l && has_blackwell_fp4_tc && M >= nvfp4_mma_min_m)
              ? 2
              : ((M >= 12 || (batch_seqs && M >= 2) || (v124_verify_m8_mode1 && M >= 8)) ? 1 : 0);
      const int32_t b32_plan_grp_tile = (b32_plan_mode >= 2) ? v125_moe_grp_tile : ((b32_plan_mode == 1) ? 32 : 8);
      const int32_t b32_plan_max_tiles = (b32_plan_grp_tile > 0)
          ? std::min(M * K_exp, cfg.n_experts + (M * K_exp) / b32_plan_grp_tile)
          : std::min(M * K_exp, cfg.n_experts);
      const bool b32_plan_dn_ok =
          (w8_m1_dn_p6 && L.ffn_down_exps.qtype == GGML_NVFP4 &&
           (L.ffn_down_exps.rows & 15) == 0 && L.ffn_down_exps.cols <= 768 && L.ffn_down_exps.row_bytes <= 448 &&
           (L.ffn_down_exps.cols & 255) == 0 &&
           (has_mixed_p6_dn_l || (L.down_exp_bytes & 15) == 0) &&
           (reinterpret_cast<uintptr_t>(L.ffn_down_exps.ptr) & 15u) == 0u &&
           strata_b32_moe_tc_down_fits(L.ffn_down_exps.cols, L.ffn_down_exps.row_bytes, L.ffn_down_exps.rows));
      const bool b32_plan_gu_common_ok =
          (b32_plan_dn_ok &&
           L.ffn_gate_exps.qtype == GGML_NVFP4 && L.ffn_up_exps.qtype == GGML_NVFP4 &&
           (L.ffn_gate_exps.rows & 3) == 0 && (L.ffn_gate_exps.cols & 255) == 0 &&
           (has_mixed_p6_gu_l || L.ffn_gate_exps.row_bytes == L.ffn_up_exps.row_bytes) &&
           (has_mixed_p6_gu_l || ((L.gate_exp_bytes & 15) == 0 && (L.up_exp_bytes & 15) == 0)) &&
           (reinterpret_cast<uintptr_t>(L.ffn_gate_exps.ptr) & 15u) == 0u &&
           (reinterpret_cast<uintptr_t>(L.ffn_up_exps.ptr) & 15u) == 0u);
      const bool b32_plan_p6_gu_dn =
          (b32_plan_gu_common_ok && w8_m1_gu_p6 &&
           L.ffn_gate_exps.cols <= 2560 && L.ffn_gate_exps.row_bytes <= 1456 && L.ffn_up_exps.row_bytes <= 1456 &&
           strata_b32_moe_tc_gu_fits(L.ffn_gate_exps.cols, L.ffn_gate_exps.row_bytes, L.ffn_gate_exps.rows) &&
           strata_b32_moe_tc_gu_fits(L.ffn_up_exps.cols, L.ffn_up_exps.row_bytes, L.ffn_up_exps.rows));
      const bool b32_plan_raw_gu_p6_dn =
          (b32_plan_gu_common_ok && (has_mixed_p6_gu_l || strata_b32_raw_gu_mixed_p6_enabled()) && !w8_m1_gu_p6 &&
           (has_mixed_p6_gu_l || (L.ffn_gate_exps.p6_exp_s2 == nullptr && L.ffn_up_exps.p6_exp_s2 == nullptr)) &&
           L.ffn_gate_exps.cols <= kB32Qwen4MaxCols &&
           (has_mixed_p6_gu_l || (L.ffn_gate_exps.row_bytes & 15) == 0) &&
           L.ffn_gate_exps.row_bytes <= kB32Qwen4MaxColdRb &&
           L.ffn_up_exps.row_bytes <= kB32Qwen4MaxColdRb &&
           (has_mixed_p6_gu_l || L.ffn_gate_exps.row_bytes >= ((L.ffn_gate_exps.cols >> 1) + (L.ffn_gate_exps.cols >> 4) + 4)) &&
           d_b32_all_raw_bo != nullptr && cfg.n_experts <= 512);
      const bool has_mixed_p6_both = (has_mixed_p6_gu_l && has_mixed_p6_dn_l);
      const bool b32_plan_pair_ok =
          (!hd_skip_routed_moe && !use_mix1_moe && !use_sbm_moe && !cd_active && !is_w3_moe_layer &&
           cfg.exec_mode == 0 && ep_size <= 1 && !ffn_mixed_is_bf16 &&
           (b32_plan_p6_gu_dn || b32_plan_raw_gu_p6_dn) && b32_plan_mode < 2 &&
           !(has_blackwell_fp4_tc && moe_hybrid_fp4 && b32_plan_mode == 1) &&
           strata_b32_moe_tc_enabled() && (b32_plan_allow || strata_b32_moe_tc_prefill()) &&
           ((M >= 2 && M >= strata_moe_tc_min_m()) || (M == 1 && has_mixed_p6_both)) &&
           d_moe_act_f32 != nullptr &&
           strata_b32_direct_kind(M, b32_plan_max_tiles, K_exp, has_mixed_p6_both) > 0 &&
           L.ffn_gate_exps.cols <= kB32Qwen4MaxCols &&
           nvfp4_p6_row_bytes(L.ffn_gate_exps.cols) <= kB32Qwen4MaxColdRb &&
           (L.ffn_gate_exps.rows & 1) == 0 && (L.ffn_gate_exps.cols & 255) == 0 &&
           L.ffn_down_exps.cols <= kB32Qwen4MaxInter && (L.ffn_down_exps.cols & 255) == 0 &&
           (L.ffn_down_exps.rows & 15) == 0);
      const bool b32_plan_shexp_ok =
          (b32_plan_pair_ok && !shexp_has_lora && !shexp_parity_env &&
           L.ffn_gate_shexp.qtype == GGML_NVFP4 && L.ffn_up_shexp.qtype == GGML_NVFP4 && L.ffn_down_shexp.qtype == GGML_NVFP4 &&
           L.ffn_gate_shexp.p6_dense_active != 0u && L.ffn_up_shexp.p6_dense_active != 0u && L.ffn_down_shexp.p6_dense_active != 0u &&
           L.ffn_gate_shexp.uniform_s2 > 0.0f && L.ffn_up_shexp.uniform_s2 > 0.0f && L.ffn_down_shexp.uniform_s2 > 0.0f &&
           (reinterpret_cast<uintptr_t>(L.ffn_gate_shexp.ptr) & 15u) == 0u &&
           (reinterpret_cast<uintptr_t>(L.ffn_up_shexp.ptr) & 15u) == 0u &&
           (reinterpret_cast<uintptr_t>(L.ffn_down_shexp.ptr) & 15u) == 0u &&
           L.ffn_gate_shexp.rows == L.ffn_gate_exps.rows && L.ffn_gate_shexp.cols == L.ffn_gate_exps.cols &&
           L.ffn_up_shexp.rows == L.ffn_up_exps.rows && L.ffn_up_shexp.cols == L.ffn_up_exps.cols &&
           L.ffn_down_shexp.rows == L.ffn_down_exps.rows && L.ffn_down_shexp.cols == L.ffn_down_exps.cols &&
           cfg.shexp_inter == L.ffn_gate_exps.rows &&
           d_shexp_g != nullptr && d_shexp_out != nullptr &&
           (ffn_shexp_gate_done || (L.ffn_gate_inp_shexp != nullptr && d_shexp_gate_s != nullptr)) &&
           (d_mixed != nullptr || (ffn_mixed_h_ready && ffn_mixed_h_ptr != nullptr)) &&
           strata_b32_can_fuse_shexp(M, b32_plan_max_tiles, K_exp, L.ffn_gate_exps.rows, L.ffn_gate_exps.cols, has_mixed_p6_both));
      const bool overlap_shexp =
          (!hd_skip_routed_moe && !w8_m1_fused_moe_shexp && !cd_active && !b32_plan_shexp_ok &&
#ifdef STRATA_GPU
           
#endif
           cfg.exec_mode == 0 && copy_stream != nullptr && shexp_lora_ov_safe && !shexp_parity_env &&  // [LANE-F] [W8-A]
           ((!shexp_has_lora && (w3_shexp_early || w3_shexp_iso)) || M < 12 || shexp_stream_isolated_f16));
      if (!hd_skip_routed_moe) {
      if (w3_shexp_early) {
        // Wave V14.3: Start 2-kernel fused W3 Shared Expert BEFORE router! Reads read-only d_w3_xq/xs + private d_w3_scratch_s2!
        CAP_CHECK(cudaEventRecord(ev_rt_cur, stream));
        CAP_CHECK(cudaStreamWaitEvent(copy_stream, ev_rt_cur, 0));
        launch_shexp_batch(L, M, copy_stream, true, b_fast_q8, false, false, ffn_shexp_gate_done,
                           nullptr, eff_dense_nv_min_m, 0.0f, nullptr, d_w3_xq, d_w3_xs, d_w3_scratch_s2);
        CAP_CHECK(cudaEventRecord(ev_sh_cur, copy_stream));
        shexp_forked = true;
      }
      const bool rt_preserves_e4m3 = (L.ffn_gate_inp.qtype == GGML_FP8_MMA || is_w3_qtype(L.ffn_gate_inp.qtype) || M < 12);
      rt_preserves_e4m3_ov = rt_preserves_e4m3;
      const bool skip_rt_x = (ffn_mixed_is_bf16 || hip_ffn_bf16_in_fp16x || (ffn_mixed_e4m3_ready && L.ffn_gate_inp.qtype == GGML_FP8_MMA));
      const RawMatrixDesc* merged_rt = (layer_has_lora && M <= kLoopSmallMMax)
          ? loop_pack.get_merged_tiny(cur_loras, LP_FFN_GATE_INP) : nullptr;
      if (merged_rt != nullptr) {
        if (ffn_mixed_is_bf16) loop_pack.run_merged_tiny<2>(merged_rt, d_mixed, d_router_logits, M, stream);
        else                   loop_pack.run_merged_tiny<0>(merged_rt, d_mixed, d_router_logits, M, stream);
      } else {
#if (defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0))
        if (L.ffn_gate_inp.qtype == GGML_FP8_MMA && ffn_mixed_w3_e4m3_ready && d_w3_xq != nullptr && d_w3_xs != nullptr &&
            (L.ffn_gate_inp.rows & 15) == 0 && (L.ffn_gate_inp.cols & 127) == 0) {
          dispatch_fp8_mma_gemm_cuda(L.ffn_gate_inp, nullptr, M, d_router_logits, 1.0f, stream, d_fp16_x, true, false, d_w3_xq, d_w3_xs);
        } else
#endif
        {
          // [LANE-B] Opt-in Split-K BF16 / Planar-P5 Tensor Core MoE router (STRATA_FAST_ROUTER=1).
          // Default OFF: exact FP32-activation P5-BF16 router is already DRAM-bound (~0.135ms/40L) with 0.000000e+00 max|dL|,
          // whereas quantizing x_f32 -> BF16 (7-bit mantissa) can perturb borderline Top-8 router logits.
          static const bool use_fast_router = []() {
            const char* ev = getenv("STRATA_FAST_ROUTER");
            return (ev && atoi(ev) != 0);
          }();
          static const bool use_rt_topk_fuse = []() {
            if (getenv("STRATA_NO_ROUTER_TOPK_FUSE") && atoi(getenv("STRATA_NO_ROUTER_TOPK_FUSE")) != 0) return false;
            const char* ev = getenv("STRATA_ROUTER_TOPK_FUSE");
            if (ev && ev[0]) return atoi(ev) != 0;
            return strata_cuda_cc_major_minor() >= 86;
          }();
          static const float rt_singleton_eps_pre = []() {
            const char* ev = getenv("STRATA_MOE_SINGLETON_EPS");
            return (ev && ev[0]) ? static_cast<float>(atof(ev)) : 0.0f;
          }();
          static const float rt_loop_vel_tau_pre = []() {
            const char* ev = getenv("STRATA_LOOP_VEL_TAU");
            return (ev && ev[0]) ? static_cast<float>(atof(ev)) : 0.0f;
          }();
          const bool rt_use_vel_prune_pre =
              (loop_pass >= 2 && rt_loop_vel_tau_pre > 0.0f && loop_pack.loaded && loop_pack.d_tok_vel != nullptr && M <= 256);
          const bool rt_union_or_prune_pre =
              prune_router_now || hypermoe_mode_b_pre || hyperloop_thin_pre ||
              (!hd_photon_protect && hd_sparsity.should_use_union_cap(M, kMaxBatchVerM, cfg.n_experts, K_exp) &&
               d_union_cand_ids != nullptr && d_union_cand_p != nullptr && d_union_top10_sum != nullptr) ||
              (!hd_photon_protect && hd_sparsity.should_prune_mass(M, K_exp)) ||
              (!hd_sparsity.disabled_killswitch && moe_union_cap_per_req > 0 && M >= 2 && M <= kMaxBatchVerM &&
               cfg.n_experts <= 512 && K_exp <= 16 &&
               d_union_cand_ids != nullptr && d_union_cand_p != nullptr && d_union_top10_sum != nullptr) ||
              (rt_singleton_eps_pre > 0.0f) || rt_use_vel_prune_pre;
          const bool rt_bf16_geom_ok =
              (L.ffn_gate_inp.qtype == GGML_BF16 && L.ffn_gate_inp.rows == cfg.n_experts &&
               L.ffn_gate_inp.cols == H && (L.ffn_gate_inp.cols & 511) == 0 &&
               (reinterpret_cast<uintptr_t>(L.ffn_gate_inp.ptr) & 15u) == 0u &&
               (L.ffn_gate_inp.p5_bf16_active != 0u || L.ffn_gate_inp.row_bytes == L.ffn_gate_inp.cols * 2) &&
               d_coop_cnt != nullptr && d_sel_ids != nullptr && d_sel_weights != nullptr &&
               cfg.n_experts >= 1 && cfg.n_experts <= 512 &&
               K_exp >= 1 && K_exp <= 16 && K_exp <= cfg.n_experts);
          if (use_rt_topk_fuse && !batch_seqs && M == 1 && !overlap_shexp && !cd_active && !hd_skip_routed_moe &&
              !hypermoe_mode_b_pre && !hyperloop_thin_pre &&
              !ffn_mixed_is_bf16 && r_tok_bi == nullptr && !(layer_has_lora && cur_loras->has(LP_FFN_GATE_INP)) &&
              rt_bf16_geom_ok) {
            // [P4b] Fused M=1 BF16/Planar-P5 Router GEMV + Softmax + Exact Top-K (-40/-48 launches/tok!)
            const float rt_pmt = prune_router_now ? moe_prune_mass_thresh : 0.0f;
            const int32_t rt_pmn = prune_router_now ? moe_prune_min_k : 1;
            const int32_t rt_pmx = prune_router_now ? moe_prune_max_k : 0;
            if (L.ffn_gate_inp.p5_bf16_active != 0u) {
              k_moe_router_gemv_softmax_topk_m1<true><<<cfg.n_experts, 64, 0, stream>>>(
                  L.ffn_gate_inp.ptr, cfg.n_experts, H, L.ffn_gate_inp.row_bytes,
                  d_mixed, d_router_logits, d_sel_ids, d_sel_weights, K_exp,
                  cfg.is_neutr, d_tbl, d_excess, d_tail, d_coop_cnt + 96,
                  L.ffn_gate_inp.p5_bf16_per_row, L.ffn_gate_inp.p5_bf16_base_exp,
                  rt_pmt, rt_pmn, rt_pmx);
            } else {
              k_moe_router_gemv_softmax_topk_m1<false><<<cfg.n_experts, 64, 0, stream>>>(
                  L.ffn_gate_inp.ptr, cfg.n_experts, H, L.ffn_gate_inp.row_bytes,
                  d_mixed, d_router_logits, d_sel_ids, d_sel_weights, K_exp,
                  cfg.is_neutr, d_tbl, d_excess, d_tail, d_coop_cnt + 96,
                  0u, 0u, rt_pmt, rt_pmn, rt_pmx);
            }
            cuda_m1_router_fused = true;
          } else if (!strata_no_router_fuse_small() && !use_fast_router &&
                     M >= 2 && M <= 16 &&
                     !cd_active && !hd_skip_routed_moe && !ffn_mixed_is_bf16 &&
                     (r_tok_bi == nullptr || ([]() {
                       static const bool on = !(getenv("STRATA_ROUTER_RAGGED_P5") && atoi(getenv("STRATA_ROUTER_RAGGED_P5")) == 0);
                       return on;
                     })()) &&
                     !(layer_has_lora && cur_loras->has(LP_FFN_GATE_INP)) &&
                     !rt_union_or_prune_pre && (M * K_exp) <= ((M <= 8) ? 64 : 256) && rt_bf16_geom_ok &&
                     (strata_router_fuse_gemm_batch_enabled() || ((!batch_seqs || strata_router_fuse_batch()) && M <= 8))) {
            // Fix #4B / v10: Fused M=2..16 BF16/Planar-P5 Router GEMM + Softmax + Exact Top-K + SMEM Group Epilogue.
            int32_t rt_grp_tile = 8;
            bool rt_do_grp = false;
            if (strata_fuse_router_group_enabled() && ep_size <= 1 && cfg.exec_mode == 0 &&
                !use_mix1_moe && !use_sbm_moe && !is_w3_moe_layer) {
              const bool rt_is_nv_moe = (L.ffn_gate_exps.qtype == GGML_NVFP4);
              const bool rt_is_s4_moe = (L.ffn_gate_exps.qtype == GGML_Q3_32 || L.ffn_gate_exps.qtype == GGML_Q2_16 ||
                                         L.ffn_gate_exps.qtype == GGML_I4_H || L.ffn_gate_exps.qtype == GGML_Q3_H ||
                                         L.ffn_gate_exps.qtype == GGML_Q2_H);
              const bool rt_is_q3_nv_tc =
                  (L.ffn_gate_exps.qtype == GGML_Q3_32 && L.ffn_up_exps.qtype == GGML_Q3_32 &&
                   L.ffn_down_exps.qtype == GGML_Q3_32 && has_blackwell_fp4_tc && M >= nvfp4_mma_min_m &&
                   v124_prefill_enabled && v125_fused_moe_nv && nv_moe_act.q != nullptr &&
                   (L.ffn_gate_exps.cols & 63) == 0 && (L.ffn_gate_exps.rows & 63) == 0 &&
                   (L.ffn_down_exps.cols & 63) == 0 && (L.ffn_down_exps.rows & 255) == 0);
              const int32_t rt_prefill_mode = rt_is_q3_nv_tc
                  ? 2
                  : (rt_is_s4_moe
                      ? 0
                      : (rt_is_nv_moe
                          ? ((!has_mixed_p6_any_l && has_blackwell_fp4_tc && M >= nvfp4_mma_min_m) ? 2 : ((M >= 12 || (batch_seqs && M >= 4) || (v124_verify_m8_mode1 && M >= 8)) ? 1 : 0))
                          : ((M >= 192) ? 2 : ((M >= 16) ? 1 : 0))));
              rt_grp_tile = rt_is_q3_nv_tc
                  ? ((!moe_grp_tile_explicit && M >= 1024) ? 128 : v125_moe_grp_tile)
                  : (rt_is_s4_moe
                      ? 32
                      : (rt_is_nv_moe
                          ? ((rt_prefill_mode >= 2) ? v125_moe_grp_tile : ((rt_prefill_mode == 1) ? 32 : 8))
                          : ((rt_prefill_mode >= 2) ? 64 : ((rt_prefill_mode == 1) ? 16 : 8))));
              if (rt_grp_tile == 0 || rt_grp_tile >= M) {
                rt_do_grp = true;
              }
            }
#ifndef STRATA_HIP_AMD
            if (strata_router_v17_2s_enabled() &&
                L.ffn_gate_inp_raw_bf16 != nullptr && d_hc_down_tmp != nullptr &&
                M >= 1 && M <= 16 && cfg.n_experts == 256 && H == 2048 && K_exp == 8 &&
                dispatch_moe_router_v17_2s_bf16_cuda(
                    L.ffn_gate_inp_raw_bf16, d_mixed, M, cfg.n_experts, H, K_exp, 1.0f, 1,
                    cfg.is_neutr, d_tbl, d_excess, d_tail, d_hc_down_tmp, d_coop_cnt + 96,
                    d_router_logits, d_sel_ids, d_sel_weights,
                    rt_do_grp ? d_n_unique[0] : nullptr,
                    rt_do_grp ? d_grp_eid[0] : nullptr,
                    rt_do_grp ? d_grp_off[0] : nullptr,
                    rt_do_grp ? d_grp_cnt[0] : nullptr,
                    rt_do_grp ? d_sorted_entry[0] : nullptr,
                    stream, rt_grp_tile, r_tok_bi)) {
              if (rt_do_grp) hd_grp_ready_pre = true;
              cuda_small_router_fused = true;
            }
            if (!cuda_small_router_fused && strata_router_fuse_gemm_batch_enabled() &&
                dispatch_moe_router_p5_gemm_softmax_topk_group_batch_cuda(
                    L.ffn_gate_inp, d_mixed, M, d_router_logits, d_sel_ids, d_sel_weights, K_exp,
                    cfg.is_neutr, d_tbl, d_excess, d_tail, d_coop_cnt + 96, stream, 1.0f,
                    rt_do_grp ? d_n_unique[0] : nullptr,
                    rt_do_grp ? d_grp_eid[0] : nullptr,
                    rt_do_grp ? d_grp_off[0] : nullptr,
                    rt_do_grp ? d_grp_cnt[0] : nullptr,
                    rt_do_grp ? d_sorted_entry[0] : nullptr,
                    rt_grp_tile, r_tok_bi)) {
              if (rt_do_grp) hd_grp_ready_pre = true;
              cuda_small_router_fused = true;
            }
#endif
            if (!cuda_small_router_fused && (!batch_seqs || strata_router_fuse_batch()) && M <= 8 && r_tok_bi == nullptr) {
              if (rt_do_grp) hd_grp_ready_pre = true;
              const int32_t rt_blk = strata_router_small_blk();
              auto launch_rt_small = [&](auto bm_tag) {
                constexpr int BM = decltype(bm_tag)::value;
                auto launch_rt_me = [&](auto me_tag, auto blk_tag) {
                  constexpr int MAX_E = decltype(me_tag)::value;
                  constexpr int NTHR = decltype(blk_tag)::value;
                  if (L.ffn_gate_inp.p5_bf16_active != 0u) {
                    k_moe_router_gemv_softmax_topk_group_small<BM, true, MAX_E, NTHR><<<cfg.n_experts, NTHR, 0, stream>>>(
                        L.ffn_gate_inp.ptr, cfg.n_experts, H, L.ffn_gate_inp.row_bytes,
                        d_mixed, d_router_logits, d_sel_ids, d_sel_weights, K_exp,
                        cfg.is_neutr, d_tbl, d_excess, d_tail, d_coop_cnt + 96,
                        L.ffn_gate_inp.p5_bf16_per_row, L.ffn_gate_inp.p5_bf16_base_exp,
                        rt_do_grp ? d_n_unique[0] : nullptr,
                        rt_do_grp ? d_grp_eid[0] : nullptr,
                        rt_do_grp ? d_grp_off[0] : nullptr,
                        rt_do_grp ? d_grp_cnt[0] : nullptr,
                        rt_do_grp ? d_sorted_entry[0] : nullptr,
                        rt_grp_tile);
                  } else {
                    k_moe_router_gemv_softmax_topk_group_small<BM, false, MAX_E, NTHR><<<cfg.n_experts, NTHR, 0, stream>>>(
                        L.ffn_gate_inp.ptr, cfg.n_experts, H, L.ffn_gate_inp.row_bytes,
                        d_mixed, d_router_logits, d_sel_ids, d_sel_weights, K_exp,
                        cfg.is_neutr, d_tbl, d_excess, d_tail, d_coop_cnt + 96,
                        uint8_t(0u), uint8_t(0u),
                        rt_do_grp ? d_n_unique[0] : nullptr,
                        rt_do_grp ? d_grp_eid[0] : nullptr,
                        rt_do_grp ? d_grp_off[0] : nullptr,
                        rt_do_grp ? d_grp_cnt[0] : nullptr,
                        rt_do_grp ? d_sorted_entry[0] : nullptr,
                        rt_grp_tile);
                  }
                };
                auto launch_rt_blk = [&](auto me_tag) {
                  if (rt_blk == 64)       launch_rt_me(me_tag, std::integral_constant<int, 64>{});
                  else if (rt_blk == 256) launch_rt_me(me_tag, std::integral_constant<int, 256>{});
                  else                    launch_rt_me(me_tag, std::integral_constant<int, 128>{});
                };
                if (cfg.n_experts <= 256) launch_rt_blk(std::integral_constant<int, 256>{});
                else                      launch_rt_blk(std::integral_constant<int, 512>{});
              };
              if (M == 2)      launch_rt_small(std::integral_constant<int, 2>{});
              else if (M == 3) launch_rt_small(std::integral_constant<int, 3>{});
              else if (M == 4) launch_rt_small(std::integral_constant<int, 4>{});
              else if (M == 5) launch_rt_small(std::integral_constant<int, 5>{});
              else if (M == 6) launch_rt_small(std::integral_constant<int, 6>{});
              else if (M == 7) launch_rt_small(std::integral_constant<int, 7>{});
              else             launch_rt_small(std::integral_constant<int, 8>{});
              cuda_small_router_fused = true;
            } else if (!cuda_small_router_fused) {
              dispatch_gemm_q8_1_cuda(L.ffn_gate_inp, q_mix_u, d_mixed, M, d_router_logits, 1.0f, stream, cublas, d_fp16_w,
                                      ffn_mixed_is_bf16 ? reinterpret_cast<__half*>(d_mixed) : d_fp16_x,
                                      skip_rt_x, nv_mix_u, nvfp4_mma_min_m, /*out_f16=*/false, /*x_is_bf16=*/ffn_mixed_is_bf16);
            }
          } else if (use_fast_router && !ffn_mixed_is_bf16 && L.ffn_gate_inp.qtype == GGML_BF16 &&
              L.ffn_gate_inp.p5_bf16_active == 0u &&
              L.ffn_gate_inp.row_bytes == L.ffn_gate_inp.cols * 2 && (L.ffn_gate_inp.cols % 128) == 0 &&
              M >= 4 && M <= 128 && d_fp16_w != nullptr &&
              static_cast<size_t>(4) * static_cast<size_t>(M) * static_cast<size_t>(L.ffn_gate_inp.rows) * sizeof(float) <=
                  kMaxFp16WeightElems * sizeof(__half)) {
            dispatch_router_bf16_mma_sk_cuda(
                L.ffn_gate_inp, d_mixed, M, d_router_logits, reinterpret_cast<float*>(d_fp16_w), stream);
          } else {
            dispatch_gemm_q8_1_cuda(L.ffn_gate_inp, q_mix_u, d_mixed, M, d_router_logits, 1.0f, stream, cublas, d_fp16_w,
                                    ffn_mixed_is_bf16 ? reinterpret_cast<__half*>(d_mixed) : d_fp16_x,
                                    skip_rt_x, nv_mix_u, nvfp4_mma_min_m, /*out_f16=*/false, /*x_is_bf16=*/ffn_mixed_is_bf16);
          }
        }
        if (layer_has_lora && cur_loras->has(LP_FFN_GATE_INP)) {
          if (!overlap_shexp && cur_loras->groups[LG_FFN_IN].active()) {
            // Prefill (!overlap_shexp): compute Group 2 Stage 1 ONCE for router + shexp_gate + shexp_up!
            // MoE does not touch d_mid_bf16/d_mid_f32, so launch_shexp_batch reuses Stage 1 directly!
            const auto& grp = cur_loras->groups[LG_FFN_IN];
            if (ffn_mixed_is_bf16) loop_pack.apply_lora_group_stage1<2>(grp, d_mixed, M, cublas, stream);
            else                   loop_pack.apply_lora_group_stage1<0>(grp, d_mixed, M, cublas, stream);
            loop_pack.apply_lora_group_stage2_proj<0, true>(cur_loras, grp, LP_FFN_GATE_INP, d_router_logits, M, cublas, stream);
            shexp_group_stage1_ready = true;
          } else {
            if (ffn_mixed_is_bf16) loop_pack.apply_lora<2, 0>(cur_loras, LP_FFN_GATE_INP, d_mixed, d_router_logits, M, cublas, stream);
            else                   loop_pack.apply_lora<0, 0>(cur_loras, LP_FFN_GATE_INP, d_mixed, d_router_logits, M, cublas, stream);
          }
        }
      }
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD) && STRATA_ENABLE_LOOPD_ENABLED
      if (cd_active) {  // [LANE-F] Per-stage Router LoRAs
        loopd_cd_apply_router_loras(*loop_cd_ctx, loop_pack, il, H, cfg.n_experts, d_mixed, d_router_logits, cublas, stream);
      }
#endif
      // Fix #4B: overlap_shexp fork moved after the fused router block so copy_stream does not inject contention mid-router epilogue.
      }  // !hd_skip_routed_moe
#endif
      bool w3_grp_ready = false;
      bool hd_grp_ready = false;
#ifndef STRATA_HIP_AMD
      hd_grp_ready = hd_grp_ready_pre;
#endif
      bool use_hd_union_cap = false;
      bool use_legacy_union_cap = false;
      bool any_union_cap = false;
      bool any_dynamic_neg_sel_ids =
          ((cuda_m1_router_fused || hip_m1_router_fused) && prune_router_now) || hyperloop_thin_pre;
      // [W14-E] Guardrail B: Adaptive high-batch MoE union budget safety floor for B >= 12 / M >= 48
      // Prevents STRATA_MOE_UNION_CAP=20,64,4 from starving 16-32 independent requests to 2-4 experts/user!
      // Set STRATA_MOE_UNION_STRICT=1 to preserve the exact hard cap for extreme pruning experiments.
      static const bool moe_union_strict = []() {
        const char* ev = getenv("STRATA_MOE_UNION_STRICT");
        return (ev && ev[0] && atoi(ev) != 0);
      }();
      const int32_t union_n_reqs = batch_seqs ? B_seqs : 1;
      const bool apply_union_safety_floor = (!moe_union_strict && (M >= 48 || union_n_reqs >= 12));
      const int32_t union_adapt_floor = std::max<int32_t>(M * 2, union_n_reqs * K_exp);
#ifdef STRATA_GPU
      auto eff_hd_sparsity = hd_sparsity;
      bool hd_union_bypassed = false;
      if (apply_union_safety_floor && eff_hd_sparsity.union_cap_per_req > 0) {
        const int32_t eff_cap = std::min<int32_t>(
            cfg.n_experts, std::max<int32_t>(eff_hd_sparsity.union_cap_max, union_adapt_floor));
        if (eff_cap >= cfg.n_experts - 16) {
          hd_union_bypassed = true;
        } else {
          eff_hd_sparsity.union_cap_max = eff_cap;
          const int32_t req_min_per = (eff_cap + union_n_reqs - 1) / std::max<int32_t>(1, union_n_reqs);
          if (eff_hd_sparsity.union_cap_per_req < req_min_per) {
            eff_hd_sparsity.union_cap_per_req = req_min_per;
          }
        }
      }
#endif
      int32_t eff_moe_union_cap_per_req = moe_union_cap_per_req;
      int32_t eff_moe_union_cap_max     = moe_union_cap_max;
      bool moe_union_bypassed = false;
      if (apply_union_safety_floor && eff_moe_union_cap_per_req > 0) {
        const int32_t eff_cap = std::min<int32_t>(
            cfg.n_experts, std::max<int32_t>(eff_moe_union_cap_max, union_adapt_floor));
        if (eff_cap >= cfg.n_experts - 16) {
          moe_union_bypassed = true;
        } else {
          eff_moe_union_cap_max = eff_cap;
          const int32_t req_min_per = (eff_cap + union_n_reqs - 1) / std::max<int32_t>(1, union_n_reqs);
          if (eff_moe_union_cap_per_req < req_min_per) {
            eff_moe_union_cap_per_req = req_min_per;
          }
        }
      }
      if (!hd_skip_routed_moe && !hip_m1_router_fused && !cuda_m1_router_fused && !cuda_small_router_fused) {
#ifdef STRATA_GPU
        use_hd_union_cap =
            (!hd_photon_protect && !hd_union_bypassed &&
             eff_hd_sparsity.should_use_union_cap(M, kMaxBatchVerM, cfg.n_experts, K_exp) &&
             d_union_cand_ids != nullptr && d_union_cand_p != nullptr && d_union_top10_sum != nullptr);
        const bool hd_prune_now =
            (!use_hd_union_cap && !hd_photon_protect && hd_sparsity.should_prune_mass(M, K_exp));
        use_legacy_union_cap =
            (!use_hd_union_cap && !hd_sparsity.disabled_killswitch && !moe_union_bypassed &&
             eff_moe_union_cap_per_req > 0 && M >= 2 && M <= kMaxBatchVerM &&
             cfg.n_experts <= 512 && K_exp <= 16 &&
             d_union_cand_ids != nullptr && d_union_cand_p != nullptr && d_union_top10_sum != nullptr);
        const bool use_union_cap = use_hd_union_cap || use_legacy_union_cap;
        any_union_cap = use_union_cap;
        any_dynamic_neg_sel_ids =
            (!use_union_cap && (hd_prune_now || hypermoe_mode_b_pre || hyperloop_thin_pre || prune_router_now));
#else
        constexpr bool hd_prune_now = false;
        use_legacy_union_cap =
            (!moe_union_bypassed && eff_moe_union_cap_per_req > 0 && M >= 2 && M <= kMaxBatchVerM &&
             cfg.n_experts <= 512 && K_exp <= 16 &&
             d_union_cand_ids != nullptr && d_union_cand_p != nullptr && d_union_top10_sum != nullptr);
        const bool use_union_cap = use_legacy_union_cap;
#endif
#ifdef STRATA_HIP_AMD
      if (!use_union_cap && M >= 1 && M < 8 && !hip_router_logits_bf16 && cfg.n_experts <= 512 && K_exp <= 16) {
        k_rdna35_moe_router_softmax_topk_small<<<M, 512, 0, stream>>>(
            d_router_logits, d_sel_ids, d_sel_weights, cfg.n_experts, K_exp,
            cfg.is_neutr, d_tbl, d_excess, d_tail, r_tok_bi,
            prune_router_now ? moe_prune_mass_thresh : 0.0f,
            prune_router_now ? moe_prune_min_k : 1,
            prune_router_now ? moe_prune_max_k : 0);
      } else if (!use_union_cap && M >= 8 && cfg.n_experts <= 512 && K_exp <= 16) {
        static const int32_t hip_rt_topk_first = []() {
          const char* ev = getenv("STRATA_HIP_ROUTER_TOPK_FIRST");
          return (ev && ev[0]) ? atoi(ev) : 1;  // Wave 11.4: float4 Top-K-first softmax (18.1 -> 3.8 ms, exact!)
        }();
        if (hip_rt_topk_first != 0 && !hip_router_logits_bf16 && cfg.n_experts == 512 && !prune_router_now &&
            r_tok_bi == nullptr && !save_verify_bufs) {
          k_rdna35_moe_router_topk_f4<512><<<(M + 7) >> 3, 256, 0, stream>>>(
              d_router_logits, d_sel_ids, d_sel_weights, cfg.n_experts, K_exp, M,
              cfg.is_neutr, d_tbl, d_excess, d_tail);
        } else {
          const int rt_grid = std::min((M + 7) >> 3, 160);
          if (hip_router_logits_bf16) {
            k_rdna35_moe_router_softmax_topk_batch<true><<<rt_grid, 256, 0, stream>>>(
                d_router_logits, d_sel_ids, d_sel_weights, cfg.n_experts, K_exp, M,
                cfg.is_neutr, d_tbl, d_excess, d_tail, r_tok_bi,
                prune_router_now ? moe_prune_mass_thresh : 0.0f,
                prune_router_now ? moe_prune_min_k : 1,
                prune_router_now ? moe_prune_max_k : 0);
          } else
          k_rdna35_moe_router_softmax_topk_batch<false><<<rt_grid, 256, 0, stream>>>(
              d_router_logits, d_sel_ids, d_sel_weights, cfg.n_experts, K_exp, M,
              cfg.is_neutr, d_tbl, d_excess, d_tail, r_tok_bi,
              prune_router_now ? moe_prune_mass_thresh : 0.0f,
              prune_router_now ? moe_prune_min_k : 1,
              prune_router_now ? moe_prune_max_k : 0);
        }
      } else
#endif
      {
        if (use_union_cap) {
          const int32_t n_reqs = batch_seqs ? B_seqs : 1;
          if (cfg.n_experts <= 256) { k_moe_router_softmax_topk_batch<256><<<M, 256, 0, stream>>>(
              d_router_logits, d_sel_ids, d_sel_weights, cfg.n_experts, K_exp,
              cfg.is_neutr, d_tbl, d_excess, d_tail, r_tok_bi,
              0.0f, 1, 0, d_union_cand_ids, d_union_cand_p, d_union_top10_sum, kUnionCandC); } else { k_moe_router_softmax_topk_batch<512><<<M, 512, 0, stream>>>(
              d_router_logits, d_sel_ids, d_sel_weights, cfg.n_experts, K_exp,
              cfg.is_neutr, d_tbl, d_excess, d_tail, r_tok_bi,
              0.0f, 1, 0, d_union_cand_ids, d_union_cand_p, d_union_top10_sum, kUnionCandC); }
#ifdef STRATA_GPU
          if (use_hd_union_cap) {
            const bool is_nv_pre = (L.ffn_gate_exps.qtype == GGML_NVFP4);
            const bool is_s4_pre = (L.ffn_gate_exps.qtype == GGML_Q3_32 || L.ffn_gate_exps.qtype == GGML_Q2_16 ||
                                    L.ffn_gate_exps.qtype == GGML_I4_H || L.ffn_gate_exps.qtype == GGML_Q3_H || L.ffn_gate_exps.qtype == GGML_Q2_H);
            const bool is_q3_pre =
                (L.ffn_gate_exps.qtype == GGML_Q3_32 && L.ffn_up_exps.qtype == GGML_Q3_32 &&
                 L.ffn_down_exps.qtype == GGML_Q3_32 && has_blackwell_fp4_tc && M >= nvfp4_mma_min_m &&
                 v124_prefill_enabled && v125_fused_moe_nv && nv_moe_act.q != nullptr &&
                 (L.ffn_gate_exps.cols & 63) == 0 && (L.ffn_gate_exps.rows & 63) == 0 &&
                 (L.ffn_down_exps.cols & 63) == 0 && (L.ffn_down_exps.rows & 255) == 0);
            const int32_t m_pre = is_q3_pre ? 2
                : (is_s4_pre ? 0
                   : (is_nv_pre
                      ? ((!has_mixed_p6_any_l && has_blackwell_fp4_tc && M >= nvfp4_mma_min_m) ? 2 : ((M >= 12 || (batch_seqs && M >= 2) || (v124_verify_m8_mode1 && M >= 8)) ? 1 : 0))
                      : ((M >= 192) ? 2 : ((M >= 16) ? 1 : 0))));
#ifdef STRATA_HIP_AMD
            constexpr bool hd_use_mix1_moe = false;
            constexpr bool hd_use_sbm_moe  = false;
#else
            const bool hd_use_mix1_moe = use_mix1_moe;
            const bool hd_use_sbm_moe  = use_sbm_moe;
#endif
            const int32_t hd_union_max_tile =
                (hd_use_mix1_moe || is_w3_moe_layer) ? 0
                : (is_q3_pre ? ((!moe_grp_tile_explicit && M >= 1024) ? 128 : v125_moe_grp_tile)
                   : (is_s4_pre ? 32
                      : (is_nv_pre
                         ? ((m_pre >= 2) ? v125_moe_grp_tile : ((m_pre == 1) ? 32 : 8))
                         : ((m_pre >= 2) ? 64 : ((m_pre == 1) ? 16 : 8)))));
            const bool hd_fuse_grp = (ep_size <= 1 && cfg.exec_mode == 0 && !hd_use_sbm_moe &&
                                      (!is_w3_moe_layer || M <= 32));
            hd_grp_ready = strata::hyperdrive::dispatch_hd_union_cap_and_group(
                d_union_cand_ids, d_union_cand_p, d_union_top10_sum, r_tok_bi,
                d_sel_ids, d_sel_weights,
                d_n_unique[0], d_grp_eid[0], d_grp_off[0], d_grp_cnt[0], d_sorted_entry[0],
                M, n_reqs, cfg.n_experts, kUnionCandC, K_exp,
                eff_hd_sparsity, hd_union_max_tile, hd_fuse_grp, d_hd_sparsity_tel, stream);
            if (is_w3_moe_layer) w3_grp_ready = hd_grp_ready;
          } else
#endif
#if (defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0)) || defined(STRATA_HIP_AMD)
          if (is_w3_moe_layer && M <= 32) {
            // Wave V14.6: Keep parallel M-CTA softmax, fuse Stage 2 union_cap + Stage 3 group_entries (-48 launches/rd!)
            k_moe_union_cap_group_fused<<<1, 512, 0, stream>>>(
                d_union_cand_ids, d_union_cand_p, d_union_top10_sum, r_tok_bi,
                d_sel_ids, d_sel_weights,
                d_n_unique[0], d_grp_eid[0], d_grp_off[0], d_grp_cnt[0], d_sorted_entry[0],
                M, n_reqs, cfg.n_experts, kUnionCandC, K_exp,
                eff_moe_union_cap_per_req, eff_moe_union_cap_max, moe_union_keep, moe_union_beta);
            w3_grp_ready = true;
          } else
#endif
          {
            k_moe_union_cap_parseval<<<1, 512, 0, stream>>>(
                d_union_cand_ids, d_union_cand_p, d_union_top10_sum, r_tok_bi,
                d_sel_ids, d_sel_weights,
                M, n_reqs, cfg.n_experts, kUnionCandC, K_exp,
                eff_moe_union_cap_per_req, eff_moe_union_cap_max, moe_union_keep, moe_union_beta, nullptr);
          }
        } else {
          const bool legacy_rt_prune = (!hd_prune_now && prune_router_now);
          uint32_t* fuse_grp_ctr = nullptr;
          int32_t   fuse_grp_tile = 8;
#ifndef STRATA_HIP_AMD
          static const float rt_singleton_eps = []() {
            const char* ev = getenv("STRATA_MOE_SINGLETON_EPS");
            return (ev && ev[0]) ? static_cast<float>(atof(ev)) : 0.0f;
          }();
          static const float rt_loop_vel_tau = []() {
            const char* ev = getenv("STRATA_LOOP_VEL_TAU");
            return (ev && ev[0]) ? static_cast<float>(atof(ev)) : 0.0f;
          }();
          const bool rt_use_vel_prune =
              (loop_pass >= 2 && rt_loop_vel_tau > 0.0f && loop_pack.loaded && loop_pack.d_tok_vel != nullptr && M <= 256);
          const bool rt_no_post_prune =
              (!hd_prune_now && !hypermoe_mode_b_pre && !hyperloop_thin_pre &&
               !(rt_singleton_eps > 0.0f || rt_use_vel_prune));
          if (strata_fuse_router_group_enabled() && rt_no_post_prune &&
              ep_size <= 1 && cfg.exec_mode == 0 && !use_mix1_moe && !use_sbm_moe && !is_w3_moe_layer &&
              r_tok_bi == nullptr && d_coop_cnt != nullptr &&
              M >= 2 && M <= 8 && K_exp >= 1 && (M * K_exp) <= 64 && cfg.n_experts <= 512) {
            const bool rt_is_nv_moe = (L.ffn_gate_exps.qtype == GGML_NVFP4);
            const bool rt_is_s4_moe = (L.ffn_gate_exps.qtype == GGML_Q3_32 || L.ffn_gate_exps.qtype == GGML_Q2_16 ||
                                       L.ffn_gate_exps.qtype == GGML_I4_H || L.ffn_gate_exps.qtype == GGML_Q3_H ||
                                       L.ffn_gate_exps.qtype == GGML_Q2_H);
            const bool rt_is_q3_nv_tc =
                (L.ffn_gate_exps.qtype == GGML_Q3_32 && L.ffn_up_exps.qtype == GGML_Q3_32 &&
                 L.ffn_down_exps.qtype == GGML_Q3_32 && has_blackwell_fp4_tc && M >= nvfp4_mma_min_m &&
                 v124_prefill_enabled && v125_fused_moe_nv && nv_moe_act.q != nullptr &&
                 (L.ffn_gate_exps.cols & 63) == 0 && (L.ffn_gate_exps.rows & 63) == 0 &&
                 (L.ffn_down_exps.cols & 63) == 0 && (L.ffn_down_exps.rows & 255) == 0);
            const int32_t rt_prefill_mode = rt_is_q3_nv_tc
                ? 2
                : (rt_is_s4_moe
                    ? 0
                    : (rt_is_nv_moe
                        ? ((!has_mixed_p6_any_l && has_blackwell_fp4_tc && M >= nvfp4_mma_min_m) ? 2 : ((M >= 12 || (batch_seqs && M >= 2) || (v124_verify_m8_mode1 && M >= 8)) ? 1 : 0))
                        : ((M >= 192) ? 2 : ((M >= 16) ? 1 : 0))));
            fuse_grp_tile = rt_is_q3_nv_tc
                ? ((!moe_grp_tile_explicit && M >= 1024) ? 128 : v125_moe_grp_tile)
                : (rt_is_s4_moe
                    ? 32
                    : (rt_is_nv_moe
                        ? ((rt_prefill_mode >= 2) ? v125_moe_grp_tile : ((rt_prefill_mode == 1) ? 32 : 8))
                        : ((rt_prefill_mode >= 2) ? 64 : ((rt_prefill_mode == 1) ? 16 : 8))));
            if (fuse_grp_tile == 0 || fuse_grp_tile >= M) {
              fuse_grp_ctr = d_coop_cnt + 120;
              hd_grp_ready = true;
            }
          }
#endif
          if (cfg.n_experts <= 256) { k_moe_router_softmax_topk_batch<256><<<M, 256, 0, stream>>>(
              d_router_logits, d_sel_ids, d_sel_weights, cfg.n_experts, K_exp,
              cfg.is_neutr, d_tbl, d_excess, d_tail, r_tok_bi,
              legacy_rt_prune ? moe_prune_mass_thresh : 0.0f,
              legacy_rt_prune ? moe_prune_min_k : 1,
              legacy_rt_prune ? moe_prune_max_k : 0,
              nullptr, nullptr, nullptr, 20,
              fuse_grp_ctr, fuse_grp_ctr ? d_n_unique[0] : nullptr,
              fuse_grp_ctr ? d_grp_eid[0] : nullptr, fuse_grp_ctr ? d_grp_off[0] : nullptr,
              fuse_grp_ctr ? d_grp_cnt[0] : nullptr, fuse_grp_ctr ? d_sorted_entry[0] : nullptr,
              fuse_grp_tile); } else { k_moe_router_softmax_topk_batch<512><<<M, 512, 0, stream>>>(
              d_router_logits, d_sel_ids, d_sel_weights, cfg.n_experts, K_exp,
              cfg.is_neutr, d_tbl, d_excess, d_tail, r_tok_bi,
              legacy_rt_prune ? moe_prune_mass_thresh : 0.0f,
              legacy_rt_prune ? moe_prune_min_k : 1,
              legacy_rt_prune ? moe_prune_max_k : 0,
              nullptr, nullptr, nullptr, 20,
              fuse_grp_ctr, fuse_grp_ctr ? d_n_unique[0] : nullptr,
              fuse_grp_ctr ? d_grp_eid[0] : nullptr, fuse_grp_ctr ? d_grp_off[0] : nullptr,
              fuse_grp_ctr ? d_grp_cnt[0] : nullptr, fuse_grp_ctr ? d_sorted_entry[0] : nullptr,
              fuse_grp_tile); }
        }
      }
#ifdef STRATA_GPU
      if (!use_union_cap && hd_prune_now) {
        const int32_t eff_max_k = hd_sparsity.effective_max_k(M, K_exp);
        const int32_t eff_min_k = std::min<int32_t>(hd_sparsity.moe_min_k, eff_max_k);
        strata::hyperdrive::dispatch_hd_prune_mass_topk(
            d_sel_ids, d_sel_weights, M, K_exp,
            hd_sparsity.moe_mass_tau, eff_min_k, eff_max_k,
            d_hd_sparsity_tel, stream);
      }
      if (!use_union_cap && hyperloop_thin_pre) {
        strata::hyperloop::dispatch_hyperloop_latent_thin(
            d_sel_ids, d_sel_weights, M, K_exp, hyperloop_eff_k_pre, r_tok_bi, stream);
        hd_grp_ready = false;
        w3_grp_ready = false;
      }
      // [P2-10] Skip Mode B depth-mass pruning on passes already thinned by LatentLoop early_top_k
      // to avoid double-pruning the post-thinning renormalized router distribution!
      if (!use_union_cap && hypermoe_mode_b_pre && !hyperloop_thin_pre) {
        strata::hypermoe::dispatch_hypermoe_depth_mass_prune(
            d_sel_ids, d_sel_weights, M, K_exp, seqs_S,
            r_tok_bi, r_tok_s, tree_alt_start, d_tree_alt_start,
            hypermoe_cfg, stream);
        hd_grp_ready = false;
        w3_grp_ready = false;
      }
#endif
      if (!use_union_cap) {
        static const float moe_singleton_eps = []() {
          const char* ev = getenv("STRATA_MOE_SINGLETON_EPS");
          return (ev && ev[0]) ? static_cast<float>(atof(ev)) : 0.0f;
        }();
        static const int32_t moe_singleton_keep = []() {
          const char* ev = getenv("STRATA_MOE_SINGLETON_KEEP");
          return (ev && ev[0]) ? atoi(ev) : 4;
        }();
        static const float loop_vel_tau_moe = []() {
          const char* ev = getenv("STRATA_LOOP_VEL_TAU");
          return (ev && ev[0]) ? static_cast<float>(atof(ev)) : 0.0f;
        }();
        static const int32_t loop_vel_keep_moe = []() {
          const char* ev = getenv("STRATA_LOOP_VEL_KEEP");
          return (ev && ev[0]) ? atoi(ev) : 2;
        }();
        const bool use_vel_prune = (loop_pass >= 2 && loop_vel_tau_moe > 0.0f && loop_pack.loaded && loop_pack.d_tok_vel != nullptr && M <= 256);
        if ((moe_singleton_eps > 0.0f || use_vel_prune) && M >= 2 && M <= kMaxBatchVerM &&
            (!is_batch_prefill) && cfg.n_experts <= 512 && K_exp <= 16) {
          k_moe_prune_singleton_tail<<<1, 256, 0, stream>>>(
              d_sel_ids, d_sel_weights, M, K_exp, cfg.n_experts,
              moe_singleton_eps, moe_singleton_keep,
              use_vel_prune ? loop_pack.d_tok_vel : nullptr,
              use_vel_prune ? loop_vel_tau_moe : 0.0f, loop_vel_keep_moe);
        }
      }
      }
#ifndef STRATA_HIP_AMD
      if (!hd_skip_routed_moe && overlap_shexp && !w3_shexp_early) {
        CAP_CHECK(cudaEventRecord(ev_rt_cur, stream));
        CAP_CHECK(cudaStreamWaitEvent(copy_stream, ev_rt_cur, 0));
        const bool skip_sh_ov = (ffn_mixed_e4m3_ready && rt_preserves_e4m3_ov && is_w3_qtype(L.ffn_gate_shexp.qtype));
        launch_shexp_batch(L, M, copy_stream, skip_sh_ov, b_fast_q8, ffn_mixed_is_bf16, false, ffn_shexp_gate_done,
                           shexp_stream_isolated_f16 ? ffn_mixed_h_ptr : nullptr, eff_dense_nv_min_m,
                           0.0f, nullptr, nullptr, nullptr, nullptr, cur_loras, false);
        CAP_CHECK(cudaEventRecord(ev_sh_cur, copy_stream));
        shexp_forked = true;
      }
#endif

      bool moe_fused_acc = false;
      bool moe_fused_bf16 = false;
      bool moe_x_i4h_ready = hip_pre_x_i4h_done;
      bool hip_moe_down_f16 = false;
      bool hip_moe_down_i4 = false;
      __half* hip_moe_down_i8_s = nullptr;
      constexpr bool m1_shexp_late = false;
      bool b32_shexp_fused_gu = false;
      bool b32_shexp_fused_dn = false;
      if (hd_skip_routed_moe) {
        // [Wave 11 / H2] GDN-preserving middle-layer routed MoE FFN skip (Shared Expert runs below!)
      } else if (cfg.exec_mode == 1) {
        moe_fused_acc = enqueue_strata_tiered_moe_layer(il, L, M);
      } else {
        const bool is_sub4_moe = (L.ffn_gate_exps.qtype == GGML_Q3_32 || L.ffn_gate_exps.qtype == GGML_Q2_16 ||
                                  L.ffn_gate_exps.qtype == GGML_I4_H || L.ffn_gate_exps.qtype == GGML_Q3_H || L.ffn_gate_exps.qtype == GGML_Q2_H);
        const Q8_1Mat moe_q_in = (cfg.use_q8x2 == 1 && M < 12 && !b_fast_q8) ? q_mixed : Q8_1Mat{q_mixed.q, nullptr, q_mixed.ds32, q_mixed.cols};
        const Q8_1Mat moe_q_ac_base = ((cfg.use_q8x2 == 1 || cfg.use_q8x2 == 3) && M < 12 && !b_fast_q8) ? q_moe_act : Q8_1Mat{q_moe_act.q, nullptr, q_moe_act.ds32, q_moe_act.cols};
        const Q8_1Mat moe_q_ac = (L.ffn_down_exps.qtype == GGML_NVFP4 || is_sub4_moe) ? Q8_1Mat{} : moe_q_ac_base;
#if defined(__CUDACC__) && !defined(STRATA_HIP_AMD)
        if (use_mix1_moe) {
          if (shexp_forked && !shexp_joined && overlap_shexp) {
            CAP_CHECK(cudaStreamWaitEvent(stream, ev_sh_cur, 0));
            shexp_joined = true;
          }
          prof_mark(p_moe_rt);
          const auto& ML = mix1_moe_pack.layers[static_cast<size_t>(il)];
          if (M == 1) {
            const int32_t mix1_m1_k = (!any_union_cap && hyperloop_thin_pre) ? hyperloop_eff_k_pre : K_exp;
            strata::mix1::dispatch_mix1_moe_gate_up_m1(
                ML, mix1_moe_pack.d_e8p_h2, mix1_moe_pack.smask,
                d_sel_ids, mix1_m1_k, d_mixed, nullptr, d_moe_act_f32, stream);
            prof_mark(p_moe_gu);
            CUDA_CHECK(cudaMemsetAsync(d_block_out, 0, static_cast<size_t>(H) * sizeof(float), stream));
            strata::mix1::dispatch_mix1_moe_down_m1(
                ML, mix1_moe_pack.d_e8p_h2, mix1_moe_pack.smask,
                d_sel_ids, d_sel_weights, mix1_m1_k, d_moe_act_f32, nullptr, d_block_out, stream);
            prof_mark(p_moe_dn);
          } else {
            const int32_t E = cfg.n_experts;
            const int32_t n_ent = M * K_exp;
            const int32_t max_u = use_hd_union_cap
                ? eff_hd_sparsity.compute_union_tile_upper_bound(M, batch_seqs ? B_seqs : 1, K_exp, E, 0)
                : std::min<int32_t>(n_ent, E);
            if (!hd_grp_ready) {
              if (n_ent >= 4096 && E <= 512 && d_moe_act_f32 != nullptr) {
                int32_t* part_cnt = reinterpret_cast<int32_t*>(d_moe_act_f32);
                k_moe_group_hist_p1<<<kMoeGrpParts, 256, 0, stream>>>(d_sel_ids, n_ent, E, part_cnt);
                k_moe_group_prefix_p2<<<1, 256, 0, stream>>>(part_cnt, E, 0, d_n_unique[0], d_grp_eid[0], d_grp_off[0], d_grp_cnt[0]);
                k_moe_group_scatter_p3<<<kMoeGrpParts, 256, 0, stream>>>(d_sel_ids, n_ent, E, part_cnt, d_sorted_entry[0]);
              } else {
                k_moe_group_entries<<<1, 256, 0, stream>>>(
                    d_sel_ids, n_ent, E, d_n_unique[0], d_grp_eid[0], d_grp_off[0], d_grp_cnt[0], d_sorted_entry[0], 0);
              }
            }
            CUDA_CHECK(cudaMemsetAsync(d_block_out, 0, static_cast<size_t>(M) * static_cast<size_t>(H) * sizeof(float), stream));
            // [W12-C] Calibrated GB10 MIX1-TC vs Scalar dynamic dispatcher (100% CUDA-Graph safe, 0 host sync):
            //   - Uses 1-warp on-device router (`k_mix1_dynamic_dispatch_nu`) in the ambiguous crossover zone
            //     (reading exact runtime `d_n_unique` & `sum(d_grp_cnt)` — handles Mass0.88 + Union20 dynamically!),
            //     and zero-overhead static `TcOnly`/`ScalarOnly` outside it.
            //   - Automatically uses in-CTA FWHT128 for M < 64 and pre-rotated FWHT128 for M >= 64.
            //   - Env overrides: STRATA_NO_MIX1_TC, STRATA_MIX1_TC_MIN_M, STRATA_MIX1_TC_MIN_AVG_CNT,
            //     STRATA_MIX1_TC_MIN_AVG_CNT_DOWN, STRATA_MIX1_TC_PREROT_MIN_M, STRATA_MIX1_TC_USE_DEVICE_DISPATCH.
            {
              const auto& mix1_cfg = strata::mix1::get_mix1_tc_crossover_config();
              const bool need_rot_buf = (!mix1_cfg.disabled && M >= mix1_cfg.prerot_min_m);
              if (mix1_tc_ws.d_dyn_nu4 == nullptr || (need_rot_buf &&
                  std::max<size_t>(static_cast<size_t>(M) * static_cast<size_t>(H),
                                   static_cast<size_t>(n_ent) * static_cast<size_t>(ML.down.cols)) > mix1_tc_ws.cap_elems)) {
                cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
                if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
                    cap_st == cudaStreamCaptureStatusNone) {
                  const size_t rot_need = need_rot_buf
                      ? std::max<size_t>(static_cast<size_t>(M) * static_cast<size_t>(H),
                                         static_cast<size_t>(n_ent) * static_cast<size_t>(ML.down.cols))
                      : 0;
                  (void)mix1_tc_ws.ensure(rot_need);
                }
              }
              const bool mass_prune_on =
                  (use_hd_union_cap && hd_sparsity.moe_mass_tau > 0.0f && hd_sparsity.moe_mass_tau < 1.0f) ||
                  (!hd_photon_protect && hd_sparsity.should_prune_mass(M, K_exp)) ||
                  (!any_union_cap && (hypermoe_mode_b_pre || hyperloop_thin_pre)) ||
                  (prune_router_now && moe_prune_mass_thresh > 0.0f);
              const float k_eff_ratio = mass_prune_on ? 0.75f : 1.0f;
              strata::mix1::dispatch_mix1_moe_grouped_dynamic(
                  ML, mix1_moe_pack.d_e8p_h2, mix1_moe_pack.smask,
                  d_n_unique[0], max_u, d_grp_eid[0], d_grp_off[0], d_grp_cnt[0], d_sorted_entry[0],
                  M, K_exp, d_mixed, mix1_tc_ws, d_moe_act_f32, d_sel_weights, d_block_out, stream,
                  k_eff_ratio, use_hd_union_cap);
            }
            prof_mark(p_moe_dn);
          }
          moe_fused_acc = true;
        } else if (use_sbm_moe) {
          if (shexp_forked && !shexp_joined && overlap_shexp) {
            CAP_CHECK(cudaStreamWaitEvent(stream, ev_sh_cur, 0));
            shexp_joined = true;
          }
          prof_mark(p_moe_rt);
          bool sbm_ws_ok = (M <= sbm_ws.max_M);
          if (!sbm_ws_ok) {
            if (!is_stream_capturing(stream)) {
              const int32_t new_m = std::max<int32_t>(M, std::max<int32_t>(64, sbm_ws.max_M * 2));
              const int32_t max_r = sbm_pack.max_rank();
              const cudaError_t ae = sbm_ws.allocate(new_m, std::max<int32_t>(K_exp, 8), H, cfg.moe_inter, cfg.n_experts, max_r);
              if (ae == cudaSuccess) {
                sbm_ws_ok = true;
              } else {
                CAP_CHECK(ae);
              }
            } else {
              CAP_CHECK(cudaErrorStreamCaptureUnsupported);
            }
          }
          if (sbm_ws_ok) {
            strata::sbm::strata_sbm_moe_forward_layer(
                sbm_pack, il, loop_pass, M, K_exp, H, cfg.moe_inter, cfg.n_experts,
                d_mixed, d_sel_ids, d_sel_weights, d_block_out, sbm_ws, stream,
                /*use_tc_nvfp4_base=*/(M >= 8));
          }
          prof_mark(p_moe_dn);
          moe_fused_acc = true;
        } else
#endif
        if (is_w3_moe_layer) {
#ifdef STRATA_HIP_AMD
          if (hip_w3_i4h_moe) {
            // Strix Halo V14.8: Direct In-Kernel 4-Tier Bitwise W3 -> IU4 MoE (STRATA_HIP_W3_DIRECT_MOE=0|1|2|3)
            //   1 (default): Both FC1 & FC2 direct fused (0 conversion kernels, 0 I4_H write/read, 1 single 46 GiB pass!)
            //   0: Chunked MALL-resident Parseval W3 -> I4_H (V14.7 fallback)
            //   2: Parseval FC1 + Direct FC2; 3: Direct FC1 + Parseval FC2 (for A/B ablation)
            static const int32_t hip_w3_direct_moe = []() {
              const char* ev = getenv("STRATA_HIP_W3_DIRECT_MOE");
              return (ev && ev[0]) ? atoi(ev) : 1;
            }();
            static const float hip_w3_xclip_fc1 = []() {
              const char* ev = getenv("STRATA_HIP_W3_XCLIP_FC1");
              return (ev && ev[0]) ? static_cast<float>(atof(ev)) : 4.5f;
            }();
            static const float hip_w3_xclip_fc2 = []() {
              const char* ev = getenv("STRATA_HIP_W3_XCLIP_FC2");
              return (ev && ev[0]) ? static_cast<float>(atof(ev)) : 4.5f;
            }();
            static const int32_t hip_w3_grp_tile_env = []() {
              const char* ev = getenv("STRATA_HIP_W3_GRP_TILE");
              return (ev && ev[0]) ? atoi(ev) : -1;
            }();
            const int32_t E = cfg.n_experts;
            const int32_t inter = cfg.moe_inter;
            const int32_t n_ent = M * K_exp;
            const bool use_direct_fc1 = ((hip_w3_direct_moe == 1 || hip_w3_direct_moe == 3) && (inter & 63) == 0 && (H & 127) == 0 &&
                                         (static_cast<size_t>(M) * (H >> 1) + static_cast<size_t>(M) * 2u + 512u <= (64ULL << 20)));
            const bool use_direct_fc2 = ((hip_w3_direct_moe == 1 || hip_w3_direct_moe == 2) && (H & 127) == 0 && (inter & 127) == 0);
            // Default w3_grp_tile=0 avoids splitting & re-reading 46 GiB W3 weights; override via STRATA_HIP_W3_GRP_TILE
            const int32_t w3_grp_tile = (use_direct_fc1 && use_direct_fc2 && hip_w3_grp_tile_env > 0)
                ? hip_w3_grp_tile_env
                : 0;
            const int32_t max_u = (w3_grp_tile > 0)
                ? std::min<int32_t>(n_ent, E + (n_ent + w3_grp_tile - 1) / w3_grp_tile)
                : std::min<int32_t>(n_ent, E);
            if (n_ent >= 4096 && E <= 512 && d_moe_act_f32 != nullptr) {
              int32_t* part_cnt = reinterpret_cast<int32_t*>(d_moe_act_f32);
              k_moe_group_hist_p1<<<kMoeGrpParts, 256, 0, stream>>>(d_sel_ids, n_ent, E, part_cnt);
              k_moe_group_prefix_p2<<<1, 256, 0, stream>>>(part_cnt, E, w3_grp_tile, d_n_unique[0], d_grp_eid[0], d_grp_off[0], d_grp_cnt[0]);
              k_moe_group_scatter_p3<<<kMoeGrpParts, 256, 0, stream>>>(d_sel_ids, n_ent, E, part_cnt, d_sorted_entry[0]);
            } else {
              k_moe_group_entries<<<1, 256, 0, stream>>>(
                  d_sel_ids, n_ent, E, d_n_unique[0], d_grp_eid[0], d_grp_off[0], d_grp_cnt[0], d_sorted_entry[0], w3_grp_tile);
            }
            if (shexp_forked && !shexp_joined && overlap_shexp && !(shexp_stream_isolated_hip && hip_overlap_shexp_mode >= 2)) {
              CAP_CHECK(cudaStreamWaitEvent(stream, ev_sh_cur, 0));
              shexp_joined = true;
            }
            if (!use_direct_fc1) {
              ensure_hip_x_i4h(nullptr, nullptr);
            }
            prof_mark(p_moe_rt);

            const size_t xq_bytes = ((static_cast<size_t>(M) * H >> 1) + 15u) & ~size_t(15u);
            const uint32_t* x_q = reinterpret_cast<const uint32_t*>(d_fp16_x);
            const _Float16* x_s = reinterpret_cast<const _Float16*>(reinterpret_cast<const uint8_t*>(d_fp16_x) + xq_bytes);

            const uint32_t lut_lo = (L.ffn_gate_exps.qtype == GGML_W3_MTP) ? kW3LutLoMtp : kW3LutLoMain;
            const size_t n13_tot = static_cast<size_t>(E) * static_cast<size_t>(L.ffn_gate_exps.rows);
            const size_t k13 = static_cast<size_t>(L.ffn_gate_exps.cols);
            const size_t p13_b = (n13_tot * k13 * 3u) >> 3;
            const size_t s13_b = (n13_tot * k13) >> 5;
            const uint32_t* planes13 = reinterpret_cast<const uint32_t*>(L.ffn_gate_exps.ptr);
            const uint8_t*  scales13 = L.ffn_gate_exps.ptr + p13_b;
            const float*    rs13     = reinterpret_cast<const float*>(L.ffn_gate_exps.ptr + p13_b + s13_b);

            const size_t n2_tot = static_cast<size_t>(E) * static_cast<size_t>(L.ffn_down_exps.rows);
            const size_t k2 = static_cast<size_t>(L.ffn_down_exps.cols);
            const size_t p2_b = (n2_tot * k2 * 3u) >> 3;
            const size_t s2_b = (n2_tot * k2) >> 5;
            const uint32_t* planes2 = reinterpret_cast<const uint32_t*>(L.ffn_down_exps.ptr);
            const uint8_t*  scales2 = L.ffn_down_exps.ptr + p2_b;
            const float*    rs2     = reinterpret_cast<const float*>(L.ffn_down_exps.ptr + p2_b + s2_b);

            const float s0_cb = (L.ffn_gate_exps.qtype == GGML_W3_MTP) ? 0.434524f : 0.475074f;

            const size_t n_act = static_cast<size_t>(n_ent) * inter;
            _Float16* act_h = reinterpret_cast<_Float16*>(d_moe_act_f32);
            _Float16* act_i8_s_p = reinterpret_cast<_Float16*>(reinterpret_cast<uint8_t*>(d_moe_act_f32) + ((n_act + 15u) & ~size_t(15u)));
            const bool gu_rm6 = (M >= 4096);
            static const bool hip_w3_tier3 = []() {
              const char* ev = getenv("STRATA_HIP_W3_TIER3");
              return !(ev && ev[0] == '0');  // 1 (default): shifted-scale 3-tier; 0: 4-tier
            }();
            static const bool hip_w3_wide_bm = []() {
              const char* ev = getenv("STRATA_HIP_W3_WIDE_BM");
              return !(ev && ev[0] == '0');  // 1 (default): RM=7 (BM=224) FC1 / RM=8 (BM=256) FC2 at M>=4096
            }();

            if (use_direct_fc1) {
              // Quantize d_mixed -> direct signed INT4 in d_fp16_w[0..21 MiB] (100% isolated from copy_stream shexp!)
              uint32_t* dx_q = reinterpret_cast<uint32_t*>(d_fp16_w);
              _Float16* dx_s = reinterpret_cast<_Float16*>(reinterpret_cast<uint8_t*>(d_fp16_w) + xq_bytes);
              if (ffn_mixed_is_i8) {
                const _Float16* ffn_mi8_s = reinterpret_cast<const _Float16*>(
                    reinterpret_cast<const uint8_t*>(d_mixed) + ((static_cast<size_t>(M) * H + 255u) & ~size_t(255u)));
                k_rdna35_quant_act_direct_1sc_row<false, false, true><<<M, 256, 0, stream>>>(
                    d_mixed, dx_q, dx_s, M, H, ffn_mi8_s, hip_w3_xclip_fc1);
              } else if (ffn_mixed_is_bf16) {
                k_rdna35_quant_act_direct_1sc_row<false, true, false><<<M, 256, 0, stream>>>(
                    d_mixed, dx_q, dx_s, M, H, nullptr, hip_w3_xclip_fc1);
              } else {
                k_rdna35_quant_act_direct_1sc_row<false, false, false><<<M, 256, 0, stream>>>(
                    d_mixed, dx_q, dx_s, M, H, nullptr, hip_w3_xclip_fc1);
              }
              auto launch_gu_direct = [&](auto rm_tag, auto t3_tag) {
                constexpr int RM = decltype(rm_tag)::value;
                constexpr bool T3 = decltype(t3_tag)::value;
                dim3 g_gu((inter + 63) >> 6, max_u);
                k_rdna35_moe_gu_w3_iu4_allk<RM, true, T3><<<g_gu, 256, 0, stream>>>(
                    planes13, scales13, rs13,
                    d_n_unique[0], d_grp_eid[0], d_grp_off[0], d_grp_cnt[0], d_sorted_entry[0],
                    K_exp, inter, H, dx_q, dx_s, act_h,
                    cfg.is_neutr, d_tbl, d_excess, d_tail, act_i8_s_p, s0_cb);
              };
              if (M >= 8193 && hip_w3_wide_bm) {
                if (hip_w3_tier3) launch_gu_direct(std::integral_constant<int, 7>{}, std::integral_constant<bool, true>{});
                else              launch_gu_direct(std::integral_constant<int, 7>{}, std::integral_constant<bool, false>{});
              } else if (gu_rm6) {
                if (hip_w3_tier3) launch_gu_direct(std::integral_constant<int, 6>{}, std::integral_constant<bool, true>{});
                else              launch_gu_direct(std::integral_constant<int, 6>{}, std::integral_constant<bool, false>{});
              } else {
                if (hip_w3_tier3) launch_gu_direct(std::integral_constant<int, 3>{}, std::integral_constant<bool, true>{});
                else              launch_gu_direct(std::integral_constant<int, 3>{}, std::integral_constant<bool, false>{});
              }
            } else {
              // FC1 Chunked W3 -> I4_H (default E_CHUNK1=8 -> 12.8 MiB leaves 19 MiB MALL headroom for W3 reads!)
              static const int32_t env_ec1 = []() {
                const char* ev = getenv("STRATA_HIP_W3_ECHUNK1");
                return (ev && ev[0]) ? atoi(ev) : 8;
              }();
              const int32_t rb_1 = i4h_row_bytes(H);
              const size_t exp_b_1 = (static_cast<size_t>(inter) * rb_1 + 255u) & ~size_t(255u);
              const int32_t max_ec1 = std::max<int32_t>(1, static_cast<int32_t>((64ULL << 20) / (2u * exp_b_1)));
              const int32_t e_chunk1 = std::max<int32_t>(1, std::min<int32_t>(env_ec1, max_ec1));
              uint8_t* gate_i4h = reinterpret_cast<uint8_t*>(d_fp16_w);
              uint8_t* up_i4h   = gate_i4h + static_cast<size_t>(e_chunk1) * exp_b_1;

              for (int32_t g0 = 0; g0 < max_u; g0 += e_chunk1) {
                const int32_t cnt_c = std::min<int32_t>(e_chunk1, max_u - g0);
                k_rdna35_w3_moe_fc1_chunk_to_i4h_256<<<dim3(inter >> 4, cnt_c), 256, 0, stream>>>(
                    planes13, scales13, rs13, d_n_unique[0], d_grp_eid[0],
                    g0, inter, H, gate_i4h, up_i4h, rb_1, static_cast<int64_t>(exp_b_1), lut_lo);
                dim3 g_gu((inter + 63) >> 6, cnt_c);
                if (gu_rm6) {
                  k_rdna35_moe_gu_i4h_1sc_bn64_wmma<6, 4, true><<<g_gu, 256, 0, stream>>>(
                      gate_i4h, rb_1, static_cast<int64_t>(exp_b_1), up_i4h, rb_1, static_cast<int64_t>(exp_b_1),
                      nullptr, nullptr, d_n_unique[0], d_grp_eid[0], d_grp_off[0], d_grp_cnt[0], d_sorted_entry[0],
                      K_exp, inter, H, x_q, x_s, act_h, cfg.is_neutr, d_tbl, d_excess, d_tail, 1, 0, 1, act_i8_s_p, g0, true);
                } else {
                  k_rdna35_moe_gu_i4h_1sc_bn64_wmma<3, 4, true><<<g_gu, 256, 0, stream>>>(
                      gate_i4h, rb_1, static_cast<int64_t>(exp_b_1), up_i4h, rb_1, static_cast<int64_t>(exp_b_1),
                      nullptr, nullptr, d_n_unique[0], d_grp_eid[0], d_grp_off[0], d_grp_cnt[0], d_sorted_entry[0],
                      K_exp, inter, H, x_q, x_s, act_h, cfg.is_neutr, d_tbl, d_excess, d_tail, 1, 0, 1, act_i8_s_p, g0, true);
                }
              }
            }

            const size_t q_off = (n_act * 2u + 15u) & ~size_t(15u);
            const size_t s_off = (q_off + (n_act >> 1) + 15u) & ~size_t(15u);
            uint32_t* act_q_p = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(d_moe_act_f32) + q_off);
            _Float16* act_s_p = reinterpret_cast<_Float16*>(reinterpret_cast<uint8_t*>(d_moe_act_f32) + s_off);
            if (use_direct_fc2) {
              k_rdna35_quant_act_direct_1sc_warp<true, 64><<<(n_ent + 7) >> 3, 256, 0, stream>>>(
                  act_h, act_q_p, act_s_p, n_ent, inter, act_i8_s_p, hip_w3_xclip_fc2);
            } else {
              k_rdna35_quant_act_to_i4h_1sc<false, true, true, false><<<(n_ent + 7) >> 3, 256, 0, stream>>>(
                  act_h, act_q_p, act_s_p, n_ent, inter, act_i8_s_p);
            }
            prof_mark(p_moe_gu);

            const bool next_can_320 =
                (!lstep.force_no_fuse_next) &&
                (il + 1 < cfg.n_layers) && !layers[static_cast<size_t>(il + 1)].is_ple &&
                (M >= 128 && H == 2560 && hc == 4 && K_exp <= 16 &&
                 (use_prefill_hc || (allow_batch_f16in && !v125_hc_s8_mma)) && all_trunk_mixed_nvfp4 &&  // [W7-A]
                 cublas && d_fp16_w && d_fp16_x && d_hc_gate && (!batch_seqs || is_batch_prefill) && !save_verify_bufs &&
                 layers[static_cast<size_t>(il + 1)].hc_attn_down_i4h.ptr != nullptr &&
                 layers[static_cast<size_t>(il + 1)].hc_attn_up_i4h.ptr != nullptr &&
                 layers[static_cast<size_t>(il + 1)].hc_attn_down.qtype == GGML_Q8_P &&
                 layers[static_cast<size_t>(il + 1)].hc_attn_up.qtype == GGML_Q8_P &&
                 (layers[static_cast<size_t>(il + 1)].hc_attn_down.cols % 32 == 0) &&
                 (layers[static_cast<size_t>(il + 1)].hc_attn_up.cols % 32 == 0) &&
                 (layers[static_cast<size_t>(il + 1)].hc_attn_inject.qtype == GGML_BF16 ||
                  layers[static_cast<size_t>(il + 1)].hc_attn_inject.qtype == GGML_F32));
            const bool next_will_fuse_rms =
                (!lstep.force_no_fuse_next) &&
                (il + 1 < cfg.n_layers) && !layers[static_cast<size_t>(il + 1)].is_ple && (H & 3) == 0 && hc <= 4 &&
                !((!all_trunk_mixed_nvfp4) && M < 12 && (qtype_supports_dp4a(layers[static_cast<size_t>(il + 1)].hc_attn_down.qtype) ||  // [W7-A]
                                                   qtype_supports_dp4a(layers[static_cast<size_t>(il + 1)].hc_attn_inject.qtype)));
            static const bool hip_moe_dn_i4_en = !(getenv("STRATA_HIP_MOE_DN_I4") && atoi(getenv("STRATA_HIP_MOE_DN_I4")) == 0);
            hip_moe_down_f16 = true;
            const bool hip_moe_down_i8_ok = (M >= 512 && !save_verify_bufs && (H & 127) == 0 && (next_can_320 || !next_will_fuse_rms));
            hip_moe_down_i4 = (hip_moe_down_i8_ok && hip_moe_dn_i4_en);
            const size_t moe_i8_s_off = hip_moe_down_i4
                ? ((static_cast<size_t>(n_ent) * (H >> 1) + 255u) & ~size_t(255u))
                : ((static_cast<size_t>(n_ent) * H + 255u) & ~size_t(255u));
            hip_moe_down_i8_s = hip_moe_down_i8_ok
                ? reinterpret_cast<__half*>(reinterpret_cast<uint8_t*>(d_moe_down_tmp) + moe_i8_s_off)
                : nullptr;

            if (use_direct_fc2) {
              auto launch_dn_direct = [&](auto rm_tag, auto t3_tag) {
                constexpr int RM = decltype(rm_tag)::value;
                constexpr bool T3 = decltype(t3_tag)::value;
                dim3 g_dn((H + 127) >> 7, max_u);
                if (hip_moe_down_i8_s != nullptr && hip_moe_down_i4) {
                  k_rdna35_moe_dn_w3_iu4_allk<false, false, true, RM, T3><<<g_dn, 256, 0, stream>>>(
                      planes2, scales2, rs2,
                      d_n_unique[0], d_grp_eid[0], d_grp_off[0], d_grp_cnt[0], d_sorted_entry[0],
                      H, inter, act_q_p, act_s_p, d_moe_down_tmp,
                      reinterpret_cast<_Float16*>(hip_moe_down_i8_s), s0_cb);
                } else if (hip_moe_down_i8_s != nullptr) {
                  k_rdna35_moe_dn_w3_iu4_allk<false, true, false, RM, T3><<<g_dn, 256, 0, stream>>>(
                      planes2, scales2, rs2,
                      d_n_unique[0], d_grp_eid[0], d_grp_off[0], d_grp_cnt[0], d_sorted_entry[0],
                      H, inter, act_q_p, act_s_p, d_moe_down_tmp,
                      reinterpret_cast<_Float16*>(hip_moe_down_i8_s), s0_cb);
                } else {
                  k_rdna35_moe_dn_w3_iu4_allk<true, false, false, RM, T3><<<g_dn, 256, 0, stream>>>(
                      planes2, scales2, rs2,
                      d_n_unique[0], d_grp_eid[0], d_grp_off[0], d_grp_cnt[0], d_sorted_entry[0],
                      H, inter, act_q_p, act_s_p, d_moe_down_tmp, nullptr, s0_cb);
                }
              };
              if (gu_rm6) {
                if (hip_w3_tier3) launch_dn_direct(std::integral_constant<int, 6>{}, std::integral_constant<bool, true>{});
                else              launch_dn_direct(std::integral_constant<int, 6>{}, std::integral_constant<bool, false>{});
              } else {
                if (hip_w3_tier3) launch_dn_direct(std::integral_constant<int, 3>{}, std::integral_constant<bool, true>{});
                else              launch_dn_direct(std::integral_constant<int, 3>{}, std::integral_constant<bool, false>{});
              }
            } else {
              // FC2 Chunked W3 -> I4_H (default E_CHUNK2=16 -> 13.1 MiB leaves 19 MiB MALL headroom for W3 reads!)
              static const int32_t env_ec2 = []() {
                const char* ev = getenv("STRATA_HIP_W3_ECHUNK2");
                return (ev && ev[0]) ? atoi(ev) : 16;
              }();
              const int32_t rb_2 = i4h_row_bytes(inter);
              const size_t exp_b_2 = (static_cast<size_t>(H) * rb_2 + 255u) & ~size_t(255u);
              const int32_t max_ec2 = std::max<int32_t>(1, static_cast<int32_t>((64ULL << 20) / exp_b_2));
              const int32_t e_chunk2 = std::max<int32_t>(1, std::min<int32_t>(env_ec2, max_ec2));
              uint8_t* down_i4h = reinterpret_cast<uint8_t*>(d_fp16_w);

              auto launch_dn_chunk = [&](auto rm_tag, int32_t g0, int32_t cnt_c) {
                constexpr int RM = decltype(rm_tag)::value;
                dim3 g_dn((H + 127) >> 7, cnt_c);
                if (hip_moe_down_i8_s != nullptr && hip_moe_down_i4) {
                  k_rdna35_moe_dn_i4h_1sc_turbo<false, false, true, 4, RM><<<g_dn, 256, 0, stream>>>(
                      down_i4h, rb_2, static_cast<int64_t>(exp_b_2), nullptr,
                      d_n_unique[0], d_grp_eid[0], d_grp_off[0], d_grp_cnt[0], d_sorted_entry[0],
                      H, inter, act_q_p, act_s_p, d_moe_down_tmp, 1,
                      reinterpret_cast<_Float16*>(hip_moe_down_i8_s), g0, true);
                } else if (hip_moe_down_i8_s != nullptr) {
                  k_rdna35_moe_dn_i4h_1sc_turbo<false, true, false, 4, RM><<<g_dn, 256, 0, stream>>>(
                      down_i4h, rb_2, static_cast<int64_t>(exp_b_2), nullptr,
                      d_n_unique[0], d_grp_eid[0], d_grp_off[0], d_grp_cnt[0], d_sorted_entry[0],
                      H, inter, act_q_p, act_s_p, d_moe_down_tmp, 1,
                      reinterpret_cast<_Float16*>(hip_moe_down_i8_s), g0, true);
                } else {
                  k_rdna35_moe_dn_i4h_1sc_turbo<true, false, false, 4, RM><<<g_dn, 256, 0, stream>>>(
                      down_i4h, rb_2, static_cast<int64_t>(exp_b_2), nullptr,
                      d_n_unique[0], d_grp_eid[0], d_grp_off[0], d_grp_cnt[0], d_sorted_entry[0],
                      H, inter, act_q_p, act_s_p, d_moe_down_tmp, 1, nullptr, g0, true);
                }
              };
              for (int32_t g0 = 0; g0 < max_u; g0 += e_chunk2) {
                const int32_t cnt_c = std::min<int32_t>(e_chunk2, max_u - g0);
                k_rdna35_w3_moe_fc2_chunk_to_i4h_128<<<dim3(H >> 5, cnt_c), 256, 0, stream>>>(
                    planes2, scales2, rs2, d_n_unique[0], d_grp_eid[0],
                    g0, H, inter, down_i4h, rb_2, static_cast<int64_t>(exp_b_2), lut_lo);
                if (gu_rm6) launch_dn_chunk(std::integral_constant<int, 6>{}, g0, cnt_c);
                else        launch_dn_chunk(std::integral_constant<int, 3>{}, g0, cnt_c);
              }
            }
            moe_fused_acc = false;
            prof_mark(p_moe_dn);
          } else
#endif
          {
          prof_mark(p_moe_rt);
          int32_t w3_tile_hint = 0;
#ifdef STRATA_GPU
          if (use_hd_union_cap) {
            const int32_t n_reqs = batch_seqs ? B_seqs : 1;
            w3_tile_hint = eff_hd_sparsity.compute_union_tile_upper_bound(
                M, n_reqs, K_exp, cfg.n_experts, (M <= 32) ? 16 : 32);
          } else
#endif
          if (use_legacy_union_cap) {
            const int32_t n_reqs = batch_seqs ? B_seqs : 1;
            const int32_t cap = std::min<int32_t>(eff_moe_union_cap_max, std::max<int32_t>(16, n_reqs * eff_moe_union_cap_per_req));
            int32_t upper_u = cap;
            if (moe_union_keep > 0 && n_reqs <= 1) {
              // Exact upper bound on |U| for B=1 when top-g core experts are protected; B>=2 strictly enforces |U|<=cap!
              const int32_t g_max = std::min<int32_t>(moe_union_keep, K_exp);
              const int32_t core_ub = std::min<int32_t>(M * g_max, std::max<int32_t>(2 * cap, 2 * M));
              upper_u = std::min<int32_t>(cfg.n_experts, std::max<int32_t>(cap, core_ub));
            }
            // Account for built-in grp_tile=16 splitting when M<=32 (never truncates any tile!)
            const int32_t extra_splits = (M <= 32) ? ((M * K_exp) / 16) : ((M * K_exp) / 32);
            w3_tile_hint = std::min<int32_t>(M * K_exp, upper_u + extra_splits);
          }
          const bool w3_can_fuse_next = (!lstep.force_no_fuse_next) && (il + 1 < cfg.n_layers) && !layers[static_cast<size_t>(il + 1)].is_ple && (H & 3) == 0 && hc <= 4;
          const bool want_w3_bf16 = (M >= 128 && w3_can_fuse_next && (!batch_seqs || is_batch_prefill) && !save_verify_bufs);
          // Wave V14.6 P5: Join overlapped W3 shexp BEFORE MoE so fc1/fc2 run 100% SOLO with ZERO SM/L2 contention!
          static const bool join_shexp_pre_moe = []() {
            const char* ev = getenv("STRATA_SHEXP_JOIN_PRE_MOE");
            return (ev && ev[0] == '1');
          }();
          if (shexp_forked && !shexp_joined && overlap_shexp && join_shexp_pre_moe) {
            CAP_CHECK(cudaStreamWaitEvent(stream, ev_sh_cur, 0));
            shexp_joined = true;
            prof_mark(p_shexp);
          }
          // Keep deterministic atomic-free per-entry d_moe_down_tmp for M <= kMaxBatchVerM (-2.8 ms vs atomicAdd on B=4!)
          const double pre_fc1 = p_moe_gu;
          moe_fused_acc = launch_w3_moe_layer(
              L, M, K_exp, d_block_out, ffn_mixed_is_bf16, w3_tile_hint, ffn_mixed_w3_e4m3_ready,
              w3_grp_ready, want_w3_bf16, &moe_fused_bf16, false,
              (prof_on && !prof_async) ? &pev_a : nullptr, (prof_on && !prof_async) ? &pev_b : nullptr, (prof_on && !prof_async) ? &p_moe_gu : nullptr);
          prof_mark((prof_on && p_moe_gu > pre_fc1) ? p_moe_dn : p_moe_gu);
          if (shexp_forked && !shexp_joined && overlap_shexp && !join_shexp_pre_moe) {
            CAP_CHECK(cudaStreamWaitEvent(stream, ev_sh_cur, 0));
            shexp_joined = true;
            prof_mark(p_shexp);
          }
          }
        } else if (ep_size > 1) {
          // Expert Parallelism (EP=2/4/8): filter sel_ids to [ep_e_beg, ep_e_beg+ep_e_local), compute local experts,
          // weighted-reduce partial output -> d_block_out, and deterministic rank-ordered AllReduce across ranks!
          const bool is_nv_moe = (L.ffn_gate_exps.qtype == GGML_NVFP4);
          const int32_t moe_prefill_mode = is_nv_moe
              ? ((!has_mixed_p6_any_l && has_blackwell_fp4_tc && M >= nvfp4_mma_min_m) ? 2 : ((M >= 12 || (batch_seqs && M >= 4) || (v124_verify_m8_mode1 && M >= 8)) ? 1 : 0))
              : ((M >= 192) ? 2 : ((M >= 16) ? 1 : 0));
          const int32_t grp_tile = is_nv_moe
              ? ((moe_prefill_mode >= 2) ? 64 : ((moe_prefill_mode == 1) ? 32 : 8))
              : ((moe_prefill_mode >= 2) ? 64 : ((moe_prefill_mode == 1) ? 16 : 8));
          const int max_tiles = std::max<int>(1, (grp_tile > 0)
              ? std::min(M * K_exp, ep_e_local + (M * K_exp) / grp_tile)
              : std::min(M * K_exp, ep_e_local));
          CUDA_CHECK(cudaMemsetAsync(d_moe_down_tmp, 0, static_cast<size_t>(M) * K_exp * H * sizeof(float), stream));
          k_moe_group_entries_ep<<<1, 256, 0, stream>>>(
              d_sel_ids, M * K_exp, ep_e_beg, ep_e_local,
              d_n_unique[0], d_grp_eid[0], d_grp_off[0], d_grp_cnt[0], d_sorted_entry[0], grp_tile);
          if (shexp_forked && !shexp_joined && overlap_shexp) {
            CAP_CHECK(cudaStreamWaitEvent(stream, ev_sh_cur, 0));
            shexp_joined = true;
          }
          const bool use_moe_nv_fp4 = has_blackwell_fp4_tc && (moe_prefill_mode >= 2 || (moe_hybrid_fp4 && moe_prefill_mode == 1));
          if (use_moe_nv_fp4 && !use_nv_dense) {
            launch_quant_nvfp4(d_mixed, nv_mixed, H, M);
          }
          const NVFP4Mat moe_nv_in = use_moe_nv_fp4 ? nv_mixed : NVFP4Mat{};
          const NVFP4Mat moe_nv_ac = (use_moe_nv_fp4 && L.ffn_down_exps.qtype == GGML_NVFP4) ? nv_moe_act : NVFP4Mat{};
          const __half* ep_moe_x_h = nullptr;
#ifdef STRATA_HIP_AMD
          if ((L.ffn_gate_exps.qtype == GGML_I4_H || L.ffn_gate_exps.qtype == GGML_Q3_H || L.ffn_gate_exps.qtype == GGML_Q2_H) && moe_prefill_mode >= 1 && d_fp16_x != nullptr && (H & 127) == 0) {
            const bool is256 = ((H & 255) == 0);
            const size_t q_bytes = ((static_cast<size_t>(M) * H >> 1) + 15u) & ~size_t(15u);
            uint32_t* x_q = reinterpret_cast<uint32_t*>(d_fp16_x);
            _Float16* x_s = reinterpret_cast<_Float16*>(reinterpret_cast<uint8_t*>(d_fp16_x) + q_bytes);
            if (is256) k_rdna35_quant_act_to_i4h_256_1sc<false><<<M, 256, 0, stream>>>(d_mixed, x_q, x_s, M, H);
            else       k_rdna35_quant_act_to_i4h_1sc<false><<<(M + 7) >> 3, 256, 0, stream>>>(d_mixed, x_q, x_s, M, H);
            ep_moe_x_h = d_fp16_x;
            moe_x_i4h_ready = true;
          } else if ((is_nv_moe || is_sub4_moe) && moe_prefill_mode >= 1 && d_fp16_x != nullptr &&
                     ((static_cast<int64_t>(M) * H) & 3) == 0) {
            const int64_t n_mx = static_cast<int64_t>(M) * H;
            k_f32_to_fp16<<<static_cast<uint32_t>(((n_mx >> 2) + 255) / 256), 256, 0, stream>>>(d_mixed, d_fp16_x, n_mx);
            ep_moe_x_h = d_fp16_x;
          }
#endif
          const int32_t ep_f16_min_cnt =
              (M >= moe_f16_min_cnt &&
               !(M == 8 && moe_f16_min_cnt >= 5 && !strata_force_hybrid_f16_m8()))
                  ? moe_f16_min_cnt
                  : 0;
          dispatch_moe_gate_up_swiglu_grouped_cuda(
              L.ffn_gate_exps, L.gate_exp_bytes, L.ffn_up_exps, L.up_exp_bytes,
              nullptr, nullptr, d_n_unique[0], max_tiles, d_grp_eid[0], d_grp_off[0], d_grp_cnt[0], d_sorted_entry[0],
              K_exp, moe_q_in, d_moe_act_f32, moe_q_ac, M * K_exp, false,
              cfg.is_neutr, d_tbl, d_excess, d_tail, stream, moe_prefill_mode, d_mixed, moe_nv_in, moe_nv_ac, ep_f16_min_cnt,
              false, false, ep_moe_x_h,
              false, nullptr, nullptr, nullptr, nullptr, false, nullptr, nullptr,
              nullptr, 0, nullptr, nullptr, nullptr, nullptr,
              L.gate_exp_off_dev, L.up_exp_off_dev, L.moe_down_input_scale_dev);
          dispatch_moe_down_grouped_cuda(
              L.ffn_down_exps, L.down_exp_bytes, nullptr, d_n_unique[0], max_tiles,
              d_grp_eid[0], d_grp_off[0], d_grp_cnt[0], d_sorted_entry[0], moe_q_ac, d_moe_down_tmp, stream,
              moe_prefill_mode, d_moe_act_f32, moe_nv_ac,
              nullptr, 0, nullptr, ep_f16_min_cnt, false, nullptr, false, M * K_exp, false,
              nullptr, false, nullptr, nullptr, 0, false,
              nullptr, 0, nullptr, nullptr, nullptr,
              L.down_exp_off_dev);
          k_ep_moe_weighted_reduce<<<dim3((H + 255) / 256, M), 256, 0, stream>>>(
              d_moe_down_tmp, d_sel_weights, d_block_out, K_exp, H, M);
          if (dist_group) {
            dist_group->allreduce_sum_cuda(ep_rank, d_block_out, static_cast<size_t>(M) * H, stream);
          }
          moe_fused_acc = true;
        } else if (M == 1 && !has_mixed_p6_gu_l && !has_mixed_p6_dn_l &&
                   (!any_dynamic_neg_sel_ids ||
                    strata::hypermoe::m1_qtype_supports_neg_sel_ids(
                        L.ffn_gate_exps.qtype, L.ffn_up_exps.qtype, L.ffn_down_exps.qtype))) {
          // GGML dp4a M==1 kernels do not guard sel_ids[k] < 0; dynamic pruning on GGML qtypes
          // safely falls through to the grouped path below (k_moe_group_entries skips e < 0).
          // When LatentLoop early-pass thinning compacts active experts into [0..m1_eff_k-1], passing
          // m1_eff_k keeps ALL M==1 kernels (including GGML!) 100% OOB-free and cuts CTAs/DRAM proportionally.
          const int32_t m1_eff_k = (!any_union_cap && hyperloop_thin_pre) ? hyperloop_eff_k_pre : K_exp;
          if (shexp_forked && !shexp_joined && overlap_shexp && !m1_shexp_late && !(shexp_stream_isolated_hip && hip_overlap_shexp_mode >= 2)) {
            CAP_CHECK(cudaStreamWaitEvent(stream, ev_sh_cur, 0));
            shexp_joined = true;
          }
          prof_mark(p_moe_rt);
          // [W8-A] Fused M=1 MoE + Shared Expert + Gate Scalar on CUDA (and HIP I4_H)
          const bool m1_fuse_sh = (hip_m1_fused_moe_shexp || w8_m1_fused_moe_shexp);
          dispatch_moe_gate_up_swiglu_m1_cuda(
              L.ffn_gate_exps, L.gate_exp_bytes, L.ffn_up_exps, L.up_exp_bytes,
              nullptr, nullptr, d_sel_ids, nullptr, m1_eff_k, moe_q_in, d_moe_act_f32, moe_q_ac,
              cfg.is_neutr, d_tbl, d_excess, d_tail, stream, d_mixed, d_fp16_x,
              hip_m1_x_fwht_ready,
              m1_fuse_sh ? &L.ffn_gate_shexp : nullptr,
              m1_fuse_sh ? &L.ffn_up_shexp   : nullptr,
              (m1_fuse_sh && !ffn_shexp_gate_done) ? L.ffn_gate_inp_shexp : nullptr,
              (m1_fuse_sh && !ffn_shexp_gate_done) ? d_shexp_gate_s : nullptr,
              w8_m1_fused_moe_shexp ? d_shexp_g : nullptr);
          prof_mark(p_moe_gu);
#if defined(__CUDACC__) && !defined(STRATA_HIP_AMD)
          if (moe_hess_d_dn != nullptr && cublas != nullptr && d_moe_act_f32 != nullptr) {
            const float one = 1.0f;
            const int32_t I = cfg.moe_inter;
            const int32_t MK = M * m1_eff_k;
            cublasSetStream(cublas, stream);
            cublasGemmEx(cublas, CUBLAS_OP_N, CUBLAS_OP_T, I, I, MK, &one,
                         d_moe_act_f32, CUDA_R_32F, I, d_moe_act_f32, CUDA_R_32F, I, &one,
                         moe_hess_d_dn + static_cast<size_t>(il) * I * I, CUDA_R_32F, I,
                         CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
          }
#endif
          dispatch_moe_down_m1_cuda(
              L.ffn_down_exps, L.down_exp_bytes, nullptr, d_sel_ids, nullptr, m1_eff_k,
              moe_q_ac, d_moe_down_tmp, stream, d_moe_act_f32, d_fp16_x,
              m1_fuse_sh ? &L.ffn_down_shexp : nullptr,
              m1_fuse_sh ? d_shexp_out : nullptr,
              w8_m1_fused_moe_shexp ? d_shexp_g : nullptr);
          prof_mark(p_moe_dn);
        } else {
          bool moe_hop_done = false;
          if (!moe_hop_done) {
          const bool is_nv_moe = (L.ffn_gate_exps.qtype == GGML_NVFP4);
          const bool is_q3_nv_tc =
              (L.ffn_gate_exps.qtype == GGML_Q3_32 && L.ffn_up_exps.qtype == GGML_Q3_32 &&
               L.ffn_down_exps.qtype == GGML_Q3_32 && has_blackwell_fp4_tc && M >= nvfp4_mma_min_m &&
               v124_prefill_enabled && v125_fused_moe_nv && nv_moe_act.q != nullptr &&
               (L.ffn_gate_exps.cols & 63) == 0 && (L.ffn_gate_exps.rows & 63) == 0 &&
               (L.ffn_down_exps.cols & 63) == 0 && (L.ffn_down_exps.rows & 255) == 0);
#ifdef STRATA_HIP_AMD
          const bool is_i4h_moe = ((L.ffn_gate_exps.qtype == GGML_I4_H || L.ffn_gate_exps.qtype == GGML_Q3_H || L.ffn_gate_exps.qtype == GGML_Q2_H) &&
                                   L.ffn_up_exps.qtype == L.ffn_gate_exps.qtype && L.ffn_down_exps.qtype == L.ffn_gate_exps.qtype);
          const int32_t moe_prefill_mode = (is_nv_moe || is_sub4_moe || is_i4h_moe)
              ? ((M >= 12 || (batch_seqs && M >= 4)) ? 1 : 0)
              : ((M >= 192) ? 2 : ((M >= 16) ? 1 : 0));
          static const int32_t hip_moe_grp_tile_4k = []() {
            const char* ev = getenv("STRATA_HIP_MOE_GRP_TILE");
            return (ev && ev[0]) ? atoi(ev) : 192;
          }();
          const int32_t grp_tile = is_i4h_moe
              ? ((M >= 512 && M <= 4096 && cfg.n_experts >= 64) ? 0
                  : ((M > 4096) ? hip_moe_grp_tile_4k : ((M >= 128) ? 96 : ((moe_prefill_mode >= 1) ? 32 : 8))))
              : ((is_nv_moe || is_sub4_moe)
                  ? ((M >= 128) ? 128 : ((moe_prefill_mode >= 1) ? 32 : 8))
                  : ((moe_prefill_mode >= 2) ? 64 : ((moe_prefill_mode == 1) ? 16 : 8)));
          static const int32_t hip_moe_wmma_min_m = []() {
            const char* ev = getenv("STRATA_HIP_MOE_WMMA_MIN_M");
            return (ev && ev[0]) ? atoi(ev) : 128;
          }();
          const int32_t hip_f16_min_cnt = (M >= (is_i4h_moe ? hip_moe_wmma_min_m : 16)) ? moe_f16_min_cnt : 0;
#else
          const int32_t moe_prefill_mode = is_q3_nv_tc
              ? 2
              : (is_sub4_moe
                  ? 0
                  : (is_nv_moe
                      ? ((!has_mixed_p6_any_l && has_blackwell_fp4_tc && M >= nvfp4_mma_min_m) ? 2 : ((M >= 12 || (batch_seqs && M >= 2) || (v124_verify_m8_mode1 && M >= 8)) ? 1 : 0))
                      : ((M >= 192) ? 2 : ((M >= 16) ? 1 : 0))));
          const int32_t grp_tile = is_q3_nv_tc
              ? ((!moe_grp_tile_explicit && M >= 1024) ? 128 : v125_moe_grp_tile)
              : (is_sub4_moe
                  ? 32
                  : (is_nv_moe
                      ? ((moe_prefill_mode >= 2) ? v125_moe_grp_tile : ((moe_prefill_mode == 1) ? 32 : 8))
                      : ((moe_prefill_mode >= 2) ? 64 : ((moe_prefill_mode == 1) ? 16 : 8))));
          const int32_t hip_f16_min_cnt = (M >= 48) ? moe_f16_min_cnt : 0;
#endif
          const int max_tiles =
#ifdef STRATA_GPU
              use_hd_union_cap
                  ? eff_hd_sparsity.compute_union_tile_upper_bound(M, batch_seqs ? B_seqs : 1, K_exp, cfg.n_experts, grp_tile)
                  :
#endif
              ((grp_tile > 0)
                   ? std::min(M * K_exp, cfg.n_experts + (M * K_exp) / grp_tile)
                   : std::min(M * K_exp, cfg.n_experts));
          if (!hd_grp_ready) {
            if (M * K_exp >= 4096 && cfg.n_experts <= 512 && d_moe_act_f32 != nullptr) {
              int32_t* part_cnt = reinterpret_cast<int32_t*>(d_moe_act_f32);
              k_moe_group_hist_p1<<<kMoeGrpParts, 256, 0, stream>>>(d_sel_ids, M * K_exp, cfg.n_experts, part_cnt);
              k_moe_group_prefix_p2<<<1, 256, 0, stream>>>(part_cnt, cfg.n_experts, grp_tile, d_n_unique[0], d_grp_eid[0], d_grp_off[0], d_grp_cnt[0]);
              k_moe_group_scatter_p3<<<kMoeGrpParts, 256, 0, stream>>>(d_sel_ids, M * K_exp, cfg.n_experts, part_cnt, d_sorted_entry[0]);
            } else {
              k_moe_group_entries<<<1, 256, 0, stream>>>(
                  d_sel_ids, M * K_exp, cfg.n_experts, d_n_unique[0], d_grp_eid[0], d_grp_off[0], d_grp_cnt[0], d_sorted_entry[0],
                  grp_tile);
            }
          }
          // Separate router latency from shared-expert event wait in STRATA-PROF.
          prof_mark(p_moe_rt);
          const bool hip_shexp_late = (shexp_stream_isolated_hip && hip_overlap_shexp_mode >= 2);
          // [W8-A] Allow M=2..5 stream-isolated NVFP4 shexp to late-join after MoE!
          if (shexp_forked && !shexp_joined && overlap_shexp && !(shexp_late_join && (shexp_stream_isolated_f16 || w8_shexp_stream_iso_nv)) && !hip_shexp_late) {
            CAP_CHECK(cudaStreamWaitEvent(stream, ev_sh_cur, 0));
            shexp_joined = true;
            prof_mark(p_shexp);
          }
          const bool use_moe_nv_fp4 = (is_q3_nv_tc || (!is_sub4_moe && has_blackwell_fp4_tc && (moe_prefill_mode >= 2 || (moe_hybrid_fp4 && moe_prefill_mode == 1))));
          if (use_moe_nv_fp4 && !use_nv_dense) {
            launch_quant_nvfp4(d_mixed, nv_mixed, H, M);
          }
          const NVFP4Mat moe_nv_in = use_moe_nv_fp4 ? nv_mixed : NVFP4Mat{};
          const NVFP4Mat moe_nv_ac = (use_moe_nv_fp4 && (L.ffn_down_exps.qtype == GGML_NVFP4 || is_q3_nv_tc)) ? nv_moe_act : NVFP4Mat{};
          const bool use_v124_moe_contig =
              (is_q3_nv_tc ||
               (v124_prefill_enabled && is_nv_moe && moe_prefill_mode >= 2 && moe_nv_ac.q != nullptr &&
                L.ffn_down_exps.qtype == GGML_NVFP4 && (L.ffn_gate_exps.rows & 15) == 0 && (L.ffn_down_exps.rows & 255) == 0));
          if (prof_on && b8_prof_force_step && d_prof_stats != nullptr &&
              il >= 0 && il < static_cast<int32_t>(prof_layer_cap.size()) && cfg.n_experts <= 512) {
            const int32_t cap = std::min<int32_t>(512, std::max<int32_t>(0, max_tiles));
            prof_layer_cap[static_cast<size_t>(il)] = cap;
            CUDA_CHECK(cudaMemcpyAsync(d_prof_stats + il, d_n_unique[0], sizeof(int32_t), cudaMemcpyDeviceToDevice, stream));
            if (cap > 0) {
              CUDA_CHECK(cudaMemcpyAsync(
                  d_prof_stats + prof_stats_layers + static_cast<size_t>(il) * 512u,
                  d_grp_cnt[0], static_cast<size_t>(cap) * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream));
            }
          }
          // Wave V13.6 / [M9-1A]: Pin nv_mixed.q in persistent L2 during Q3_32 AND NVFP4 MoE GU so cold expert weights don't evict it!
          const bool pin_moe_x =
              ((is_q3_nv_tc || (is_nv_moe && !strata_no_l2_pin() && !strata_no_fp4_prefill())) &&
               M >= 1024 && moe_nv_in.q != nullptr && persisting_l2_max >= (4ULL << 20));
          if (pin_moe_x) {
            if (l2_pin.active && !strata_no_l2_pin()) {
              l2_pin.pin_moe_prefill_x(stream, moe_nv_in.q, static_cast<size_t>(M) * (H >> 1));
            } else {
              cudaStreamCaptureStatus cs_l2x = cudaStreamCaptureStatusNone;
              if (cudaStreamIsCapturing(stream, &cs_l2x) == cudaSuccess && cs_l2x == cudaStreamCaptureStatusNone) {
                cudaStreamAttrValue xattr{};
                xattr.accessPolicyWindow.base_ptr = const_cast<uint8_t*>(moe_nv_in.q);
                xattr.accessPolicyWindow.num_bytes = std::min<size_t>(persisting_l2_max, static_cast<size_t>(M) * (H >> 1));
                xattr.accessPolicyWindow.hitRatio = 1.0f;
                xattr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
                xattr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
                (void)cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &xattr);
              }
            }
          }
          const __half* moe_x_h_ptr = ffn_mixed_h_ready ? ffn_mixed_h_ptr : nullptr;
#ifdef STRATA_HIP_AMD
          if (is_i4h_moe && moe_prefill_mode >= 1 && hip_f16_min_cnt > 0 &&
              d_fp16_x != nullptr && (H & 127) == 0 &&
              (!overlap_shexp || !shexp_late_join || shexp_stream_isolated_f16 || shexp_stream_isolated_hip)) {
            if (!moe_x_i4h_ready) {
              const bool is256 = ((H & 255) == 0);
              const size_t q_bytes = ((static_cast<size_t>(M) * H >> 1) + 15u) & ~size_t(15u);
              uint32_t* x_q = reinterpret_cast<uint32_t*>(d_fp16_x);
              _Float16* x_s = reinterpret_cast<_Float16*>(reinterpret_cast<uint8_t*>(d_fp16_x) + q_bytes);
              if (strata_hip_i4h_pb_enabled() && !ffn_mixed_is_i8) {
                const int blk = is256 ? 256 : 128;
                const uint32_t qg = static_cast<uint32_t>((static_cast<int64_t>(M) * (H / blk) + 7) >> 3);
                if (is256) {
                  if (ffn_mixed_is_bf16) k_rdna35_quant_act_to_i4h<false, 256, true> <<<qg, 256, 0, stream>>>(d_mixed, x_q, x_s, M, H);
                  else                   k_rdna35_quant_act_to_i4h<false, 256, false><<<qg, 256, 0, stream>>>(d_mixed, x_q, x_s, M, H);
                } else {
                  if (ffn_mixed_is_bf16) k_rdna35_quant_act_to_i4h<false, 128, true> <<<qg, 256, 0, stream>>>(d_mixed, x_q, x_s, M, H);
                  else                   k_rdna35_quant_act_to_i4h<false, 128, false><<<qg, 256, 0, stream>>>(d_mixed, x_q, x_s, M, H);
                }
              } else if (is256) {
                if (ffn_mixed_is_i8) {
                  const _Float16* ffn_mi8_s = reinterpret_cast<const _Float16*>(
                      reinterpret_cast<const uint8_t*>(d_mixed) + ((static_cast<size_t>(M) * H + 255u) & ~size_t(255u)));
                  k_rdna35_quant_act_to_i4h_256_1sc<false, false, true><<<M, 256, 0, stream>>>(
                      d_mixed, x_q, x_s, M, H, nullptr, nullptr, nullptr, nullptr, 0, {}, nullptr, nullptr, ffn_mi8_s);
                } else if (ffn_mixed_is_bf16) {
                  k_rdna35_quant_act_to_i4h_256_1sc<false, true> <<<M, 256, 0, stream>>>(d_mixed, x_q, x_s, M, H);
                } else {
                  k_rdna35_quant_act_to_i4h_256_1sc<false, false><<<M, 256, 0, stream>>>(d_mixed, x_q, x_s, M, H);
                }
              } else {
                k_rdna35_quant_act_to_i4h_1sc<false><<<(M + 7) >> 3, 256, 0, stream>>>(d_mixed, x_q, x_s, M, H);
              }
              moe_x_i4h_ready = true;
            }
            moe_x_h_ptr = d_fp16_x;
          } else if (moe_x_h_ptr == nullptr && !is_i4h_moe && (is_nv_moe || is_sub4_moe) && moe_prefill_mode >= 1 &&
                     d_fp16_x != nullptr && ((static_cast<int64_t>(M) * H) & 3) == 0 &&
                     (!overlap_shexp || !shexp_late_join || shexp_stream_isolated_f16)) {
            const int64_t n_mx = static_cast<int64_t>(M) * H;
            k_f32_to_fp16<<<static_cast<uint32_t>(((n_mx >> 2) + 255) / 256), 256, 0, stream>>>(d_mixed, d_fp16_x, n_mx);
            moe_x_h_ptr = d_fp16_x;
          }
#endif
          const bool moe_is_h_q = (L.ffn_gate_exps.qtype == GGML_I4_H || L.ffn_gate_exps.qtype == GGML_Q3_H || L.ffn_gate_exps.qtype == GGML_Q2_H);
#ifndef STRATA_HIP_AMD
          const bool b32_pair_rt_ok =
              (b32_plan_pair_ok && !is_q3_nv_tc && moe_prefill_mode < 2 &&
               moe_nv_ac.q == nullptr && moe_q_ac.q == nullptr &&
               max_tiles > 0 &&
               (has_mixed_p6_both ? strata_b32_direct_kind(M, max_tiles, K_exp, true)
                                  : strata_b32_eff_direct_kind(M, max_tiles, K_exp)) > 0);
          __half* const b32_routed_act_h =
              (strata_b32_gu_act_f16_enabled() && b32_pair_rt_ok &&
               moe_hess_d_dn == nullptr && d_moe_act_f32 != nullptr &&
               d_moe_down_tmp != nullptr)
                  ? reinterpret_cast<__half*>(d_moe_act_f32) : nullptr;
          const bool b32_use_shexp_now =
              (b32_pair_rt_ok && b32_plan_shexp_ok &&
               strata_b32_can_fuse_shexp(M, max_tiles, K_exp, L.ffn_gate_exps.rows, L.ffn_gate_exps.cols, has_mixed_p6_both));
          const int32_t b32_eff_groups_rt = max_tiles + (b32_use_shexp_now ? 1 : 0);
          uint32_t* const b32_gu_done_ptr =
              (b32_pair_rt_ok && d_b32_gu_done != nullptr && b32_eff_groups_rt <= b32_gu_done_stride &&
               (!strata_b32_gu_2stg_enabled() ||
                (moe_x_h_ptr != nullptr && (reinterpret_cast<uintptr_t>(moe_x_h_ptr) & 15u) == 0u)))
                  ? (d_b32_gu_done + static_cast<size_t>(il & 1) * 2u * static_cast<size_t>(b32_gu_done_stride))
                  : nullptr;
          B32MoeShexpDesc b32_shexp_desc{};
          if (b32_use_shexp_now) {
            b32_shexp_desc.gate_ptr = L.ffn_gate_shexp.ptr;
            b32_shexp_desc.up_ptr   = L.ffn_up_shexp.ptr;
            b32_shexp_desc.down_ptr = L.ffn_down_shexp.ptr;
            b32_shexp_desc.gate_w   = ffn_shexp_gate_done ? nullptr : L.ffn_gate_inp_shexp;
            b32_shexp_desc.gate_s   = d_shexp_gate_s;
            b32_shexp_desc.act_f32  = d_shexp_g;
            b32_shexp_desc.act_h    = (strata_b32_gu_act_f16_enabled() && d_shexp_u != nullptr)
                                          ? reinterpret_cast<__half*>(d_shexp_u) : nullptr;
            b32_shexp_desc.out_f32  = d_shexp_out;
            b32_shexp_desc.gate_s2  = L.ffn_gate_shexp.uniform_s2;
            b32_shexp_desc.up_s2    = L.ffn_up_shexp.uniform_s2;
            b32_shexp_desc.down_s2  = L.ffn_down_shexp.uniform_s2;
            b32_shexp_desc.gate_bo  = L.ffn_gate_shexp.p6_dense_base_off;
            b32_shexp_desc.up_bo    = L.ffn_up_shexp.p6_dense_base_off;
            b32_shexp_desc.down_bo  = L.ffn_down_shexp.p6_dense_base_off;
            b32_shexp_desc.m_tok    = M;
          }
#endif
          dispatch_moe_gate_up_swiglu_grouped_cuda(
              L.ffn_gate_exps, L.gate_exp_bytes, L.ffn_up_exps, L.up_exp_bytes,
              nullptr, nullptr, d_n_unique[0], max_tiles, d_grp_eid[0], d_grp_off[0], d_grp_cnt[0], d_sorted_entry[0],
              K_exp, moe_q_in, d_moe_act_f32, moe_q_ac, M * K_exp, false,
              cfg.is_neutr, d_tbl, d_excess, d_tail, stream, moe_prefill_mode, d_mixed, moe_nv_in, moe_nv_ac,
              hip_f16_min_cnt, use_v124_moe_contig, v125_fused_moe_nv,
              (moe_x_h_ptr != nullptr) ? moe_x_h_ptr : ((moe_is_h_q && (M < 12 || (hip_f16_min_cnt == 0 && M <= 127))) ? d_fp16_x : nullptr),
              hip_m1_x_fwht_ready,
              hip_small_fused_moe_shexp ? &L.ffn_gate_shexp : nullptr,
              hip_small_fused_moe_shexp ? &L.ffn_up_shexp : nullptr,
              (hip_small_fused_moe_shexp && !ffn_shexp_gate_done) ? L.ffn_gate_inp_shexp : nullptr,
              (hip_small_fused_moe_shexp && !ffn_shexp_gate_done) ? d_shexp_gate_s : nullptr,
              (batch_seqs && !is_batch_prefill),
#ifdef STRATA_HIP_AMD
              hip_rt_x_i8, hip_rt_x_i8s
#else
              nullptr, nullptr,
              b32_gu_done_ptr, b32_gu_done_ptr ? b32_gu_done_stride : 0,
              b32_use_shexp_now ? &b32_shexp_desc : nullptr,
              b32_routed_act_h,
              &b32_shexp_fused_gu,
              (!w8_m1_gu_p6 && b32_pair_rt_ok && cfg.n_experts <= 512) ? d_b32_all_raw_bo : nullptr,
              L.gate_exp_off_dev, L.up_exp_off_dev,
              L.moe_down_input_scale_dev
#endif
              );
#if defined(__CUDACC__) && !defined(STRATA_HIP_AMD)
          if (moe_hess_d_dn != nullptr && cublas != nullptr && d_moe_act_f32 != nullptr) {
            const float one = 1.0f;
            const int32_t I = cfg.moe_inter;
            const int32_t MK = M * K_exp;
            const bool act_f16 = (M >= 2 && is_nv_moe && moe_prefill_mode >= 2 && moe_nv_ac.q != nullptr && moe_q_ac.q == nullptr);
            const cudaDataType_t at = act_f16 ? CUDA_R_16F : CUDA_R_32F;
            const cublasComputeType_t ct = act_f16 ? CUBLAS_COMPUTE_32F : CUBLAS_COMPUTE_32F_PEDANTIC;
            cublasSetStream(cublas, stream);
            cublasGemmEx(cublas, CUBLAS_OP_N, CUBLAS_OP_T, I, I, MK, &one,
                         d_moe_act_f32, at, I, d_moe_act_f32, at, I, &one,
                         moe_hess_d_dn + static_cast<size_t>(il) * I * I, CUDA_R_32F, I,
                         ct, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
          }
#endif
          if (pin_moe_x) {
            if (l2_pin.active && !strata_no_l2_pin()) {
              l2_pin.pin_default(stream);
            } else {
              cudaStreamCaptureStatus cs_l2r = cudaStreamCaptureStatusNone;
              if (cudaStreamIsCapturing(stream, &cs_l2r) == cudaSuccess && cs_l2r == cudaStreamCaptureStatusNone) {
                cudaStreamAttrValue rattr{};
                rattr.accessPolicyWindow.base_ptr = d_spline_buf;
                rattr.accessPolicyWindow.num_bytes = d_spline_bytes;
                rattr.accessPolicyWindow.hitRatio = 1.0f;
                rattr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
                rattr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
                (void)cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &rattr);
              }
            }
          }
          prof_mark(p_moe_gu);
          // V12.8 Keep mode==1 100% deterministic via L2-resident d_moe_down_tmp (eliminates atomicAdd nondeterminism on B=4/8!)
          bool can_fuse_m2_acc = false;
          if (v128_moe_atomic_m1 && batch_seqs && is_nv_moe && moe_prefill_mode == 1 && M <= scratch_max_m &&
              L.ffn_down_exps.qtype == GGML_NVFP4 && (L.ffn_down_exps.rows & 15) == 0 &&
              L.ffn_down_exps.cols <= 768 && L.ffn_down_exps.row_bytes <= 448 &&
              (L.ffn_down_exps.p6_exp_s2 != nullptr ? ((L.ffn_down_exps.cols & 255) == 0) : ((L.ffn_down_exps.row_bytes & 15) == 0)) &&
              (L.down_exp_bytes & 15) == 0) {
            can_fuse_m2_acc = true;
          }
#ifdef STRATA_HIP_AMD
          static const bool hip_moe_atomic = (getenv("STRATA_HIP_MOE_ATOMIC") && atoi(getenv("STRATA_HIP_MOE_ATOMIC")) != 0);
          if (hip_moe_atomic && !is_i4h_moe && (is_nv_moe || is_sub4_moe) && moe_prefill_mode >= 1 && M >= 32 && d_block_out != nullptr &&
              (L.ffn_down_exps.cols & 63) == 0 && (L.ffn_down_exps.rows & 63) == 0) {
            can_fuse_m2_acc = true;
          }
#endif
#if (defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0))
          if ((is_nv_moe || is_q3_nv_tc) && moe_prefill_mode >= 2 &&
              (M > det_prefill_max_m || M > scratch_max_m || is_q3_nv_tc) &&
              (L.ffn_down_exps.qtype == GGML_NVFP4 || is_q3_nv_tc) &&
              moe_nv_ac.q != nullptr && (L.ffn_down_exps.cols & 63) == 0) {
            can_fuse_m2_acc = true;
          }
#endif
          const bool next_is_fusible =
              (!lstep.force_no_fuse_next) &&
              (il + 1 < cfg.n_layers) && !layers[static_cast<size_t>(il + 1)].is_ple && (H & 3) == 0 && hc <= 4;
          const bool use_moe_bf16 =
              (!has_mixed_p6_dn_l && moe_bf16_acc_enabled && can_fuse_m2_acc && moe_prefill_mode >= 2 && next_is_fusible && M >= 256 && (!batch_seqs || is_batch_prefill) && (H & 1) == 0);
          if (can_fuse_m2_acc) {
            CUDA_CHECK(cudaMemsetAsync(d_block_out, 0, static_cast<size_t>(M) * H * (use_moe_bf16 ? sizeof(__nv_bfloat16) : sizeof(float)), stream));
            moe_fused_acc = true;
            moe_fused_bf16 = use_moe_bf16;
          }
#ifdef STRATA_HIP_AMD
          const bool next_can_320 =
              (!lstep.force_no_fuse_next) &&
              (il + 1 < cfg.n_layers) && !layers[static_cast<size_t>(il + 1)].is_ple &&
              (M >= 128 && H == 2560 && hc == 4 && K_exp <= 16 &&
               (use_prefill_hc || (allow_batch_f16in && !v125_hc_s8_mma)) && all_trunk_mixed_nvfp4 &&  // [W7-A]
               cublas && d_fp16_w && d_fp16_x && d_hc_gate && (!batch_seqs || is_batch_prefill) && !save_verify_bufs &&
               layers[static_cast<size_t>(il + 1)].hc_attn_down_i4h.ptr != nullptr &&
               layers[static_cast<size_t>(il + 1)].hc_attn_up_i4h.ptr != nullptr &&
               layers[static_cast<size_t>(il + 1)].hc_attn_down.qtype == GGML_Q8_P &&
               layers[static_cast<size_t>(il + 1)].hc_attn_up.qtype == GGML_Q8_P &&
               (layers[static_cast<size_t>(il + 1)].hc_attn_down.cols % 32 == 0) &&
               (layers[static_cast<size_t>(il + 1)].hc_attn_up.cols % 32 == 0) &&
               (layers[static_cast<size_t>(il + 1)].hc_attn_inject.qtype == GGML_BF16 ||
                layers[static_cast<size_t>(il + 1)].hc_attn_inject.qtype == GGML_F32));
          const bool next_will_fuse_rms =
              (!lstep.force_no_fuse_next) &&
              (il + 1 < cfg.n_layers) && !layers[static_cast<size_t>(il + 1)].is_ple && (H & 3) == 0 && hc <= 4 &&
              !((!all_trunk_mixed_nvfp4) && M < 12 && (qtype_supports_dp4a(layers[static_cast<size_t>(il + 1)].hc_attn_down.qtype) ||  // [W7-A]
                                                 qtype_supports_dp4a(layers[static_cast<size_t>(il + 1)].hc_attn_inject.qtype)));
          hip_moe_down_f16 = (is_i4h_moe && moe_prefill_mode >= 1 && hip_f16_min_cnt > 0 &&
                              !moe_fused_acc && (L.ffn_down_exps.cols & 127) == 0 && (L.ffn_down_exps.rows & 63) == 0);
          const bool next_can_v16_q8_320 =
              (!lstep.force_no_fuse_next && !next_can_320 && !moe_fused_acc && (il + 1 < cfg.n_layers) && !layers[static_cast<size_t>(il + 1)].is_ple &&
               M >= 128 && (H == 2560 || H == 2048) && hc == 4 && K_exp <= 16 &&
               (use_prefill_hc || (allow_batch_f16in && !v125_hc_s8_mma)) && all_trunk_mixed_nvfp4 &&  // [W7-A]
               cublas && d_fp16_w && d_fp16_x && d_hc_gate && d_inject_alt != nullptr &&
               (!batch_seqs || is_batch_prefill) && !save_verify_bufs &&
               layers[static_cast<size_t>(il + 1)].hc_attn_down.q8_prefill_ptr != nullptr &&
               layers[static_cast<size_t>(il + 1)].hc_attn_up.q8_prefill_ptr != nullptr &&
               layers[static_cast<size_t>(il + 1)].hc_attn_down.q8_prefill_i4h_blk == 0 &&
               layers[static_cast<size_t>(il + 1)].hc_attn_up.q8_prefill_i4h_blk == 0 &&
               layers[static_cast<size_t>(il + 1)].hc_attn_down.qtype == GGML_Q8_P &&
               layers[static_cast<size_t>(il + 1)].hc_attn_up.qtype == GGML_Q8_P &&
               layers[static_cast<size_t>(il + 1)].hc_attn_inject.qtype == GGML_BF16);
          static const bool hip_moe_dn_i4_en = !(getenv("STRATA_HIP_MOE_DN_I4") && atoi(getenv("STRATA_HIP_MOE_DN_I4")) == 0);
          static const bool hip_v16_moe_dn_i8_en = !(getenv("STRATA_HIP_V16_MOE_DN_I8") && atoi(getenv("STRATA_HIP_V16_MOE_DN_I8")) == 0);
          const bool hip_moe_down_i8_ok =
              (hip_moe_down_f16 && M >= 512 && !save_verify_bufs && (H & 127) == 0 &&
               ((!strata_hip_i4h_pb_enabled() && (L.ffn_down_exps.cols & 255) != 0 && L.ffn_down_exps.cols <= 1024 &&
                 (next_can_320 || !next_will_fuse_rms)) ||
                (strata_hip_i4h_pb_enabled() && hip_v16_moe_dn_i8_en && (L.ffn_down_exps.cols & 127) == 0 &&
                 (next_can_v16_q8_320 || !next_will_fuse_rms))));
          hip_moe_down_i4 = (!strata_hip_i4h_pb_enabled() && hip_moe_down_i8_ok && hip_moe_dn_i4_en);
          const size_t moe_i8_s_off = hip_moe_down_i4
              ? ((static_cast<size_t>(M * K_exp) * (H >> 1) + 255u) & ~size_t(255u))
              : ((static_cast<size_t>(M * K_exp) * H + 255u) & ~size_t(255u));
          hip_moe_down_i8_s = hip_moe_down_i8_ok
              ? reinterpret_cast<__half*>(reinterpret_cast<uint8_t*>(d_moe_down_tmp) + moe_i8_s_off)
              : nullptr;
#else
          hip_moe_down_i8_s = nullptr;
#endif
          const bool moe_dn_is_h_q = (L.ffn_down_exps.qtype == GGML_I4_H || L.ffn_down_exps.qtype == GGML_Q3_H || L.ffn_down_exps.qtype == GGML_Q2_H);
          dispatch_moe_down_grouped_cuda(
              L.ffn_down_exps, L.down_exp_bytes, nullptr, d_n_unique[0], max_tiles,
              d_grp_eid[0], d_grp_off[0], d_grp_cnt[0], d_sorted_entry[0], moe_q_ac, d_moe_down_tmp, stream,
              moe_prefill_mode, d_moe_act_f32, moe_nv_ac,
              moe_fused_acc ? d_sel_weights : nullptr, moe_fused_acc ? K_exp : 0, moe_fused_acc ? d_block_out : nullptr,
              hip_f16_min_cnt, v123_moe_swap_enabled,
              use_moe_bf16 ? reinterpret_cast<__nv_bfloat16*>(d_block_out) : nullptr,
              use_v124_moe_contig, M * K_exp, hip_moe_down_f16,
              (hip_moe_down_i8_s != nullptr) ? hip_moe_down_i8_s : ((moe_dn_is_h_q && (M < 12 || (hip_f16_min_cnt == 0 && M <= 127))) ? reinterpret_cast<__half*>(d_fp16_x) : nullptr),
              hip_moe_down_i4,
              hip_small_fused_moe_shexp ? &L.ffn_down_shexp : nullptr,
              hip_small_fused_moe_shexp ? d_shexp_out : nullptr,
              hip_small_fused_moe_shexp ? M : 0,
              (batch_seqs && !is_batch_prefill)
#ifndef STRATA_HIP_AMD
              , b32_gu_done_ptr, b32_gu_done_ptr ? b32_gu_done_stride : 0,
              b32_use_shexp_now ? &b32_shexp_desc : nullptr,
              b32_routed_act_h,
              &b32_shexp_fused_dn,
              L.down_exp_off_dev
#endif
              );
          if (moe_x_h_ptr == nullptr && (moe_is_h_q || moe_dn_is_h_q) && (M < 12 || (hip_f16_min_cnt == 0 && M <= 127))) {
            // MoE small-M fdot2 kernels reuse d_fp16_x as FP16 FWHT scratch, clobbering any pre-router I4_H x_q/x_s!
            moe_x_i4h_ready = false;
          }
          prof_mark(p_moe_dn);
          }
        }
      }

#endif  // STRATA_GPU
#endif  // QWEN_FLASH_SEC_MOE_FWD_ROUTED
