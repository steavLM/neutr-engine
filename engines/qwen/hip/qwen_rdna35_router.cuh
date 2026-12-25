// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Domain: hip/ — AMD RDNA 3.5 (gfx1151) MoE router kernels.
// Original strata_qwen38_flash.cu range: L6909-L7429 (521 lines).
// Included ONLY when STRATA_HIP_AMD is defined; excluded from NVIDIA CUDA builds.
#ifdef STRATA_GPU
#ifdef STRATA_HIP_AMD
// RDNA 3.5 Warp-Per-Token MoE Router Softmax + Top-K (8 tokens/CTA, register-resident p[16],
// LDS-resident 0-ULP FastSmemSplineBuf exp, CTA-level telemetry -> 128x fewer global atomics, 0 idle warps!)
template <bool LOGITS_BF16 = false>
__global__ __launch_bounds__(256)
void k_rdna35_moe_router_softmax_topk_batch(
    const float* __restrict__ logits,    // [M, n_experts]
    int32_t* __restrict__ sel_ids,       // [M, K]
    float* __restrict__ sel_weights,     // [M, K]
    int32_t n_experts, int32_t K, int32_t M,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    const int32_t* __restrict__ d_tok_bi = nullptr,
    float prune_mass_thresh = 0.0f,
    int32_t prune_min_k = 1,
    int32_t prune_max_k = 0) {
  __shared__ __align__(16) BranchlessL1SplineBuf s_exp;
  __shared__ float s_top_w[8][16];
  __shared__ int32_t s_top_i[8][16];

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const FastSmemSplineRegs exp_r = load_fast_smem_spline_regs(TBL_EXP_ATTN);
  const bool use_bl = (is_neutr && branchless_smem_spline_ok(exp_r) && tbl.bl_l1 != nullptr);
  if (use_bl) {
    const uint4* sp = reinterpret_cast<const uint4*>(
        reinterpret_cast<const BranchlessL1SplineBuf*>(tbl.bl_l1) + TBL_EXP_ATTN);
    uint4* dp = reinterpret_cast<uint4*>(&s_exp);
    constexpr int n_u4 = static_cast<int>(sizeof(BranchlessL1SplineBuf) / 16);
    #pragma unroll 1
    for (int idx = tid; idx < n_u4; idx += 256) dp[idx] = sp[idx];
  }
  __syncthreads();
  const float exp_kmin  = exp_r.k_min;
  const float exp_invbw = exp_r.inv_bw * (static_cast<float>(kBlL1Buckets) / static_cast<float>(kFastHintBuckets));
  const float exp_v0    = exp_r.v_first;
  const float exp_ex_lo = (exp_r.gmask & 1u) ? exp_r.g_ex_lo : -1e38f;
  const float exp_tl_lo = (exp_r.gmask & 4u) ? exp_r.g_tl_lo : -1e38f;
  const bool  span2     = use_bl && (s_exp.max_span >= 2);

  float ex = 0.0f, tl = 0.0f;
  for (int m = static_cast<int>(blockIdx.x) * 8 + wid; m < M; m += static_cast<int>(gridDim.x) * 8) {
    int32_t* sm_ids = sel_ids + static_cast<size_t>(m) * K;
    float* sm_w = sel_weights + static_cast<size_t>(m) * K;
    if (d_tok_bi && d_tok_bi[m] < 0) {
      if (lane < K) {
        sm_ids[lane] = -1;
        sm_w[lane] = 0.0f;
      }
    } else {
      float p[16];
      float lmax = -1e30f;
      if constexpr (LOGITS_BF16) {
        const __nv_bfloat16* lm_bf = reinterpret_cast<const __nv_bfloat16*>(logits) + static_cast<size_t>(m) * n_experts;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
          const int e = i * 32 + lane;
          const float lv = (e < n_experts) ? __bfloat162float(__ldg(lm_bf + e)) : -1e30f;
          p[i] = lv;
          lmax = fmaxf(lmax, lv);
        }
      } else {
        const float* lm = logits + static_cast<size_t>(m) * n_experts;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
          const int e = i * 32 + lane;
          const float lv = (e < n_experts) ? __ldg(lm + e) : -1e30f;
          p[i] = lv;
          lmax = fmaxf(lmax, lv);
        }
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        lmax = fmaxf(lmax, __shfl_xor(lmax, off, 32));
      }
      float wsum = 0.0f;
      if (__builtin_expect(use_bl, 1)) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
          const int e = i * 32 + lane;
          float w = 0.0f;
          if (e < n_experts) {
            const float x = p[i] - lmax;
            if (__builtin_expect(x < exp_tl_lo, 0)) {
              tl += (exp_tl_lo - x);
              if (__builtin_expect(x < exp_ex_lo, 0)) ex += (exp_ex_lo - x);
            }
            if (x <= exp_kmin) {
              w = exp_v0;
            } else {
              const int br = min(max(__float2int_rz((x - exp_kmin) * exp_invbw) + 1, 1), kBlL1Buckets);
              int ix = static_cast<int>(s_exp.lo[br]);
              ix += (x >= s_exp.k1[ix]);
              if (__builtin_expect(span2, 0)) ix += (x >= s_exp.k1[ix]);
              const float2 spv = s_exp.sb[ix];
              w = fmaf(x, spv.x, spv.y);
            }
          }
          p[i] = w;
          wsum += w;
        }
      } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
          const int e = i * 32 + lane;
          float w = 0.0f;
          if (e < n_experts) {
            w = is_neutr ? eval_exp_neg(1, tbl, TBL_EXP_ATTN, p[i] - lmax, &ex, &tl) : expf(p[i] - lmax);
          }
          p[i] = w;
          wsum += w;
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
      inv_den = __shfl(inv_den, 0, 32);
      float v0 = -2.0f, v1 = -2.0f;
      int32_t i0 = 1000000, i1 = 1000000;
      #pragma unroll
      for (int i = 0; i < 16; ++i) {
        const int e = i * 32 + lane;
        const float pv = (e < n_experts) ? (p[i] * inv_den) : -2.0f;
        p[i] = pv;
        if (pv > v0 || (pv == v0 && e < i0)) {
          v1 = v0; i1 = i0;
          v0 = pv; i0 = e;
        } else if (pv > v1 || (pv == v1 && e < i1)) {
          v1 = pv; i1 = e;
        }
      }

      for (int k = 0; k < K; ++k) {
        float bv = v0;
        int32_t bi = i0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          const float ov = __shfl_down(bv, off, 32);
          const int32_t oi = __shfl_down(bi, off, 32);
          if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        const int32_t win_i = __shfl(bi, 0, 32);
        if (lane == 0) {
          float wv = bv;
          int32_t wi = bi;
          if (wi < 0 || wi >= n_experts) {
            wi = k % n_experts;
            wv = 0.0f;
          }
          s_top_w[wid][k] = wv;
          s_top_i[wid][k] = wi;
        }
        if (win_i == i0) {
          const int slot = win_i >> 5;
          #pragma unroll
          for (int i = 0; i < 16; ++i) { if (i == slot) p[i] = -2.0f; }
          if (i1 < 1000000) {
            v0 = v1; i0 = i1;
            v1 = -2.0f; i1 = 1000000;
          } else {
            v0 = -2.0f; i0 = 1000000;
            v1 = -2.0f; i1 = 1000000;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
              const int e = i * 32 + lane;
              const float pv = p[i];
              if (pv > v0 || (pv == v0 && e < i0)) {
                v1 = v0; i1 = i0;
                v0 = pv; i0 = e;
              } else if (pv > v1 || (pv == v1 && e < i1)) {
                v1 = pv; i1 = e;
              }
            }
          }
        }
      }

      if (lane == 0) {
        float sum_p = 0.0f;
        for (int k = 0; k < K; ++k) sum_p += s_top_w[wid][k];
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
            cum += s_top_w[wid][k] * inv_sum;
            if (k + 1 >= min_k && cum >= prune_mass_thresh) {
              k_need = k + 1;
              break;
            }
          }
          keep = k_need;
        }
        if (keep < K) {
          float kept_sum = 0.0f;
          for (int k = 0; k < keep; ++k) kept_sum += s_top_w[wid][k];
          const float clamped_kept = fmaxf(kept_sum, 6.103515625e-5f);
          float inv_kept;
          if (is_neutr) {
            const float rs2 = eval_rsqrt(1, tbl, clamped_kept, &ex, &tl);
            inv_kept = rs2 * rs2;
          } else {
            inv_kept = 1.0f / clamped_kept;
          }
          for (int k = 0; k < keep; ++k) {
            sm_ids[k] = s_top_i[wid][k];
            sm_w[k] = s_top_w[wid][k] * inv_kept;
          }
          for (int k = keep; k < K; ++k) {
            sm_ids[k] = -1;
            sm_w[k] = 0.0f;
          }
        } else {
          for (int k = 0; k < K; ++k) {
            sm_ids[k] = s_top_i[wid][k];
            sm_w[k] = s_top_w[wid][k] * inv_sum;
          }
        }
      }
    }
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_MOE_ROUTER);
}

// Wave 11.4: Vectorized float4 Top-K-First MoE Router Softmax (8 tokens/CTA, 0 LDS spline, 0 B spill!)
// Since Top-K renormalizes weights (renorm(topK(softmax(x))) == softmax(topK(x))), selects exact Top-K on
// raw logits via coalesced float4 loads and evaluates NeuTR exp ONLY on the K winners (32x-51x fewer spline evals!).
// Wave V21: Templated for N_EXP = 256 (NG=2, Qwen4-35B!) & N_EXP = 512 (NG=4), 100% bit-exact!
template <int N_EXP = 512>
__global__ __launch_bounds__(256)
void k_rdna35_moe_router_topk_f4(
    const float* __restrict__ logits,    // [M, N_EXP]
    int32_t* __restrict__ sel_ids,       // [M, K]
    float* __restrict__ sel_weights,     // [M, K]
    int32_t n_experts, int32_t K, int32_t M,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl) {
  constexpr int NG = N_EXP >> 7;  // 2 for 256 experts, 4 for 512 experts
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int m = static_cast<int>(blockIdx.x) * 8 + wid;
  float ex = 0.0f, tl = 0.0f;
  if (m < M) {
    const float4* lm4 = reinterpret_cast<const float4*>(logits + static_cast<size_t>(m) * n_experts);
    float p[NG * 4];
    float v0 = -1e30f, v1 = -1e30f;
    int32_t i0 = 1000000, i1 = 1000000;
    #pragma unroll
    for (int g = 0; g < NG; ++g) {
      const int idx4 = g * 32 + lane;
      const float4 v = __ldg(lm4 + idx4);
      const int base = idx4 << 2;
      const float arr[4] = {v.x, v.y, v.z, v.w};
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float x = arr[j];
        const int e = base + j;
        p[g * 4 + j] = x;
        if (x > v0 || (x == v0 && e < i0)) {
          v1 = v0; i1 = i0;
          v0 = x;  i0 = e;
        } else if (x > v1 || (x == v1 && e < i1)) {
          v1 = x;  i1 = e;
        }
      }
    }
    float top_l[16];
    int32_t top_i[16];
    #pragma unroll 1
    for (int k = 0; k < K; ++k) {
      float bv = v0;
      int32_t bi = i0;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down(bv, off, 32);
        const int32_t oi = __shfl_down(bi, off, 32);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
      }
      const int32_t win_i = __shfl(bi, 0, 32);
      if (lane == 0) {
        top_l[k] = bv;
        top_i[k] = (bi >= 0 && bi < n_experts) ? bi : (k % n_experts);
      }
      if (win_i == i0) {
        const int local_idx = ((win_i >> 7) << 2) + (win_i & 3);
        #pragma unroll
        for (int t = 0; t < NG * 4; ++t) if (t == local_idx) p[t] = -1e30f;
        if (i1 < 1000000) {
          v0 = v1; i0 = i1;
          v1 = -1e30f; i1 = 1000000;
        } else {
          v0 = -1e30f; i0 = 1000000;
          v1 = -1e30f; i1 = 1000000;
          #pragma unroll
          for (int g = 0; g < NG; ++g) {
            const int base = (g * 32 + lane) << 2;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
              const float x = p[g * 4 + j];
              const int e = base + j;
              if (x > v0 || (x == v0 && e < i0)) {
                v1 = v0; i1 = i0;
                v0 = x;  i0 = e;
              } else if (x > v1 || (x == v1 && e < i1)) {
                v1 = x;  i1 = e;
              }
            }
          }
        }
      }
    }
    if (lane == 0) {
      const float lmax = top_l[0];
      float w[16];
      float sum_p = 0.0f;
      #pragma unroll 1
      for (int k = 0; k < K; ++k) {
        const float dx = top_l[k] - lmax;
        const float wk = is_neutr ? eval_exp_neg(1, tbl, TBL_EXP_ATTN, dx, &ex, &tl) : expf(dx);
        w[k] = wk;
        sum_p += wk;
      }
      const float clamped_sum = fmaxf(sum_p, 6.103515625e-5f);
      float inv_sum;
      if (is_neutr) {
        const float rs = eval_rsqrt(1, tbl, clamped_sum, &ex, &tl);
        inv_sum = rs * rs;
      } else {
        inv_sum = 1.0f / clamped_sum;
      }
      int32_t* sm_ids = sel_ids + static_cast<size_t>(m) * K;
      float* sm_w = sel_weights + static_cast<size_t>(m) * K;
      #pragma unroll 1
      for (int k = 0; k < K; ++k) {
        sm_ids[k] = top_i[k];
        sm_w[k] = w[k] * inv_sum;
      }
    }
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_MOE_ROUTER);
}

// Wave 9J: 512-Thread (16-Warp 1-exp/thr L2-hiding!) + 2-Barrier (Warp-0 1-Pass Top-2 Cached Top-K) MoE Router!
__global__ __launch_bounds__(512)
void k_rdna35_moe_router_softmax_topk_small(
    const float* __restrict__ logits,    // [M, n_experts]
    int32_t* __restrict__ sel_ids,       // [M, K]
    float* __restrict__ sel_weights,     // [M, K]
    int32_t n_experts, int32_t K,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    const int32_t* __restrict__ d_tok_bi = nullptr,
    float prune_mass_thresh = 0.0f,
    int32_t prune_min_k = 1,
    int32_t prune_max_k = 0) {
  const int m = static_cast<int>(blockIdx.x);
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  int32_t* sm_ids = sel_ids + static_cast<size_t>(m) * K;
  float* sm_w = sel_weights + static_cast<size_t>(m) * K;
  if (d_tok_bi && d_tok_bi[m] < 0) {
    if (tid < K) { sm_ids[tid] = -1; sm_w[tid] = 0.0f; }
    return;
  }
  __shared__ float s_wmax[16];
  __shared__ float s_wsum[16];
  __shared__ float s_ex[16];
  __shared__ float s_tl[16];
  __shared__ float s_w[512];
  __shared__ float s_top_w[16];
  __shared__ int32_t s_top_i[16];

  const float* lm = logits + static_cast<size_t>(m) * n_experts;
  const float lv = (tid < n_experts) ? __ldg(lm + tid) : -1e30f;
  float lmax = lv;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor(lmax, off, 32));
  if (lane == 0) s_wmax[wid] = lmax;
  __syncthreads();  // Barrier 1

  float max_l = (lane < 16) ? s_wmax[lane] : -1e30f;
  #pragma unroll
  for (int off = 8; off > 0; off >>= 1) max_l = fmaxf(max_l, __shfl_xor(max_l, off, 32));
  max_l = __shfl(max_l, 0, 32);

  float ex = 0.0f, tl = 0.0f;
  float wv = 0.0f;
  const FastSmemSplineRegs exp_r = load_fast_smem_spline_regs(TBL_EXP_ATTN);
  if (tid < n_experts) wv = eval1_exp_bl_l1_nofb(is_neutr, lv - max_l, exp_r, tbl, &ex, &tl);
  s_w[tid] = (tid < n_experts) ? wv : -2.0f;
  const float wsum_w = warp_reduce_sum(wv);
  if (lane == 0) s_wsum[wid] = wsum_w;
  if (is_neutr) {
    ex = warp_reduce_sum(ex);
    tl = warp_reduce_sum(tl);
    if (lane == 0) { s_ex[wid] = ex; s_tl[wid] = tl; }
  }
  __syncthreads();  // Barrier 2

  // Wave 9J: Single-warp 0-barrier reduction + top-2 cached 1-pass K-step Top-K (kills 8-warp pass + Barrier 3!)
  if (wid == 0) {
    float ws = (lane < 16) ? s_wsum[lane] : 0.0f;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) ws += __shfl_xor(ws, off, 32);
    float ex_tot = (is_neutr && lane < 16) ? s_ex[lane] : 0.0f;
    float tl_tot = (is_neutr && lane < 16) ? s_tl[lane] : 0.0f;
    if (is_neutr) {
      #pragma unroll
      for (int off = 8; off > 0; off >>= 1) {
        ex_tot += __shfl_xor(ex_tot, off, 32);
        tl_tot += __shfl_xor(tl_tot, off, 32);
      }
    }
    float inv_den = 0.0f;
    if (lane == 0) {
      float ex_r = 0.0f, tl_r = 0.0f;
      inv_den = is_neutr ? eval_fast_softmax_recip(tbl, ws, n_experts, &ex_r, &tl_r) : (1.0f / ws);
      ex_tot += ex_r;
      tl_tot += tl_r;
    }

    float v0 = -2.0f, v1 = -2.0f;
    int32_t i0 = 1000000, i1 = 1000000;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int e = i * 32 + lane;
      const float w = s_w[e];
      if (w > v0 || (w == v0 && e < i0)) { v1 = v0; i1 = i0; v0 = w; i0 = e; }
      else if (w > v1 || (w == v1 && e < i1)) { v1 = w; i1 = e; }
    }
    #pragma unroll 1
    for (int k = 0; k < K; ++k) {
      float bv = v0; int32_t bi = i0;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down(bv, off, 32);
        const int32_t oi = __shfl_down(bi, off, 32);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
      }
      const int32_t win = __shfl(bi, 0, 32);
      if (lane == 0) {
        float top_v = bv * inv_den; int32_t top_i = bi;
        if (top_i < 0 || top_i >= n_experts) { top_i = k % n_experts; top_v = 0.0f; }
        s_top_w[k] = top_v;
        s_top_i[k] = top_i;
        if (win >= 0 && win < n_experts) s_w[win] = -2.0f;
      }
      __syncwarp();
      if (i0 == win) {
        if (v1 > -1.5f) {
          v0 = v1; i0 = i1; v1 = -2.0f; i1 = 1000000;
        } else {
          v0 = -2.0f; i0 = 1000000;
          #pragma unroll 1
          for (int i = 0; i < 16; ++i) {
            const int e = i * 32 + lane;
            const float pv = s_w[e];
            if (pv > v0 || (pv == v0 && e < i0)) { v1 = v0; i1 = i0; v0 = pv; i0 = e; }
            else if (pv > v1 || (pv == v1 && e < i1)) { v1 = pv; i1 = e; }
          }
        }
      }
    }
    if (lane == 0) {
      int keep = K;
      if (prune_max_k > 0 && prune_max_k < keep) keep = prune_max_k;
      const bool need_prune = (prune_mass_thresh > 0.0f && prune_mass_thresh < 1.0f);
      float sum_cur = 0.0f;
      for (int k = 0; k < K; ++k) sum_cur += s_top_w[k];
      float inv_cur = 1.0f;
      #pragma unroll 1
      for (int pass = 0; pass < 2; ++pass) {
        const float clamped = fmaxf(sum_cur, 6.103515625e-5f);
        if (is_neutr) {
          const float rs = eval_rsqrt(1, tbl, clamped, &ex_tot, &tl_tot);
          inv_cur = rs * rs;
        } else {
          inv_cur = 1.0f / clamped;
        }
        if (pass == 0 && need_prune) {
          const int min_k = (prune_min_k >= 1) ? ((prune_min_k < keep) ? prune_min_k : keep) : 1;
          float cum = 0.0f;
          int k_need = keep;
          for (int k = 0; k < keep; ++k) {
            cum += s_top_w[k] * inv_cur;
            if (k + 1 >= min_k && cum >= prune_mass_thresh) { k_need = k + 1; break; }
          }
          keep = k_need;
        }
        if (pass == 0 && keep < K) {
          sum_cur = 0.0f;
          for (int k = 0; k < keep; ++k) sum_cur += s_top_w[k];
        } else {
          break;
        }
      }
      for (int k = 0; k < keep; ++k) { sm_ids[k] = s_top_i[k]; sm_w[k] = s_top_w[k] * inv_cur; }
      for (int k = keep; k < K; ++k) { sm_ids[k] = -1; sm_w[k] = 0.0f; }
      if (is_neutr) {
        if (ex_tot != 0.0f) atomicAdd(d_ex + CH_MOE_ROUTER, ex_tot);
        if (tl_tot != 0.0f) atomicAdd(d_tl + CH_MOE_ROUTER, tl_tot);
      }
    }
  }
}
#endif  // STRATA_HIP_AMD
#endif  // STRATA_GPU
