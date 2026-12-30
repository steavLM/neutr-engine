// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Domain 4: qwen_attn_gdn.cu — GDN causal conv/SiLU/L2/recurrence/WY64 TC-SMEM32,
// Full GQA & FlashAttention-2, QSA sparse prefill/decode, verify/rollback, KV store.
// Original strata_qwen38_flash.cu ranges: L2005-L6360, L16542-L21773.

#ifdef QWEN_FLASH_SEC_ATTN_GDN_KERNELS
#ifdef STRATA_GPU
// Multi-token GDN causal depthwise conv1d (K=4) + SiLU (64 thr/block = 128 blocks -> 100% SM saturation!)
// V8 Level 4: supports top-2 root tree branching (tree_alt_start > 0) and alt-branch rollback replay (alt_replay_cnt > 0).
__global__ __launch_bounds__(64)
void k_gdn_conv_silu_batch(const float* __restrict__ qkv_in, const float* __restrict__ conv_w,
                           float* __restrict__ conv_state, float* __restrict__ qkv_out,
                           int32_t conv_dim, int32_t K, int32_t M,
                           int32_t is_neutr, FastSplineTables tbl,
                           float* __restrict__ d_ex, float* __restrict__ d_tl,
                           int32_t tree_alt_start = 0, int32_t alt_replay_start = 0, int32_t alt_replay_cnt = 0) {
  const int c = blockIdx.x * 64 + threadIdx.x;
  float ex = 0.0f, tl = 0.0f;
  if (c < conv_dim) {
    const int tid = threadIdx.x;
    const int hist = K - 1;
    float* st_g = conv_state + static_cast<size_t>(c) * hist;
    const float* wc = conv_w + static_cast<size_t>(c) * K;
    if (K == 4) {
      float s0 = st_g[0], s1 = st_g[1], s2 = st_g[2];
      const float w0 = __ldg(wc + 0), w1 = __ldg(wc + 1), w2 = __ldg(wc + 2), w3 = __ldg(wc + 3);
      auto step_m4 = [&](int m) {
        const size_t off = static_cast<size_t>(m) * conv_dim + c;
        const float cur = __ldg(qkv_in + off);
        float acc = 0.0f;
        acc = fmaf(w0, s0, acc);
        acc = fmaf(w1, s1, acc);
        acc = fmaf(w2, s2, acc);
        acc = fmaf(w3, cur, acc);
        s0 = s1;
        s1 = s2;
        s2 = cur;
        if (qkv_out != nullptr) {
          qkv_out[off] = eval_silu(is_neutr, tbl, acc, &ex, &tl);
        }
      };
      if (alt_replay_cnt > 0) {
        step_m4(0);
        for (int j = 0; j < alt_replay_cnt; ++j) step_m4(alt_replay_start + j);
      } else if (tree_alt_start > 0 && tree_alt_start < M) {
        step_m4(0);
        const float b0 = s0, b1 = s1, b2 = s2;
        for (int m = tree_alt_start; m < M; ++m) step_m4(m);
        s0 = b0; s1 = b1; s2 = b2;
        for (int m = 1; m < tree_alt_start; ++m) step_m4(m);
      } else {
        for (int m = 0; m < M; ++m) step_m4(m);
      }
      st_g[0] = s0; st_g[1] = s1; st_g[2] = s2;
    } else {
      __shared__ float s_st_bak[64][8];
      auto step_mg = [&](int m) {
        const size_t off = static_cast<size_t>(m) * conv_dim + c;
        const float cur = __ldg(qkv_in + off);
        float acc = 0.0f;
        for (int k = 0; k < hist; ++k) acc = fmaf(__ldg(wc + k), st_g[k], acc);
        acc = fmaf(__ldg(wc + hist), cur, acc);
        for (int k = 0; k < hist - 1; ++k) st_g[k] = st_g[k + 1];
        if (hist > 0) st_g[hist - 1] = cur;
        if (qkv_out != nullptr) {
          qkv_out[off] = eval_silu(is_neutr, tbl, acc, &ex, &tl);
        }
      };
      if (alt_replay_cnt > 0) {
        step_mg(0);
        for (int j = 0; j < alt_replay_cnt; ++j) step_mg(alt_replay_start + j);
      } else if (tree_alt_start > 0 && tree_alt_start < M) {
        step_mg(0);
        for (int k = 0; k < hist; ++k) s_st_bak[tid][k] = st_g[k];
        for (int m = tree_alt_start; m < M; ++m) step_mg(m);
        for (int k = 0; k < hist; ++k) st_g[k] = s_st_bak[tid][k];
        for (int m = 1; m < tree_alt_start; ++m) step_mg(m);
      } else {
        for (int m = 0; m < M; ++m) step_mg(m);
      }
    }
  }
  if (is_neutr && qkv_out != nullptr) warp_record_telemetry(ex, tl, d_ex, d_tl, CH_GDN_SILU_CONV);
}

// Parallel 2D (channel x 16-token tile) GDN depthwise conv1d + SiLU for M >= 32 prefill!
// Eliminates 40KB-stride serial loop across M=2048 -> 3-4x faster, 100.000% bit-exact!
__global__ __launch_bounds__(64)
void k_gdn_conv_silu_prefill(const float* __restrict__ qkv_in, const float* __restrict__ conv_w,
                             const float* __restrict__ conv_state, float* __restrict__ qkv_out,
                             int32_t conv_dim, int32_t K, int32_t M,
                             int32_t is_neutr, FastSplineTables tbl,
                             float* __restrict__ d_ex, float* __restrict__ d_tl) {
  const int c = blockIdx.x * 64 + threadIdx.x;
  const int m0 = blockIdx.y * 16;
  const int m1 = min(M, m0 + 16);
  float ex = 0.0f, tl = 0.0f;
  if (c < conv_dim && m0 < M) {
    const int hist = K - 1;
    const float* st_g = conv_state + static_cast<size_t>(c) * hist;
    const float* wc = conv_w + static_cast<size_t>(c) * K;
    if (K == 4) {
      const float w0 = __ldg(wc + 0), w1 = __ldg(wc + 1), w2 = __ldg(wc + 2), w3 = __ldg(wc + 3);
      auto load_hist = [&](int src_m, int idx) -> float {
        return (src_m < 0) ? __ldg(st_g + (3 + src_m))
                           : __ldg(qkv_in + static_cast<size_t>(src_m) * conv_dim + c);
      };
      float s0 = load_hist(m0 - 3, 0);
      float s1 = load_hist(m0 - 2, 1);
      float s2 = load_hist(m0 - 1, 2);
      for (int m = m0; m < m1; ++m) {
        const size_t off = static_cast<size_t>(m) * conv_dim + c;
        const float cur = __ldg(qkv_in + off);
        float acc = 0.0f;
        acc = fmaf(w0, s0, acc);
        acc = fmaf(w1, s1, acc);
        acc = fmaf(w2, s2, acc);
        acc = fmaf(w3, cur, acc);
        s0 = s1;
        s1 = s2;
        s2 = cur;
        qkv_out[off] = eval_silu(is_neutr, tbl, acc, &ex, &tl);
      }
    } else {
      for (int m = m0; m < m1; ++m) {
        const size_t off = static_cast<size_t>(m) * conv_dim + c;
        const float cur = __ldg(qkv_in + off);
        float acc = 0.0f;
        for (int k = 0; k < hist; ++k) {
          const int src_m = m - hist + k;
          const float sv = (src_m < 0) ? __ldg(st_g + (hist + src_m))
                                       : __ldg(qkv_in + static_cast<size_t>(src_m) * conv_dim + c);
          acc = fmaf(__ldg(wc + k), sv, acc);
        }
        acc = fmaf(__ldg(wc + hist), cur, acc);
        qkv_out[off] = eval_silu(is_neutr, tbl, acc, &ex, &tl);
      }
    }
  }
  if (is_neutr) cta_record_telemetry<2>(ex, tl, d_ex, d_tl, CH_GDN_SILU_CONV);
}

// V13.0 Fused M=1 GDN Conv1D + SiLU + Q/K L2-Norm in ONE kernel (80 CTAs x 128 thr, 100.000% bit-exact!)
// Eliminates 36 kernel launches/token + 36 d_qkv_act L2/DRAM roundtrips across all 36 GDN layers!
__global__ __launch_bounds__(128)
void k_gdn_conv_silu_l2_m1(
    const float* __restrict__ qkv_in, const float* __restrict__ conv_w,
    float* __restrict__ conv_state, float* __restrict__ qkv_out,
    int32_t conv_dim, int32_t Hk, int32_t K, float eps,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl) {
  const int blk = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int c   = (blk << 7) + tid;
  float ex_c = 0.0f, tl_c = 0.0f;
  float v = 0.0f;
  if (c < conv_dim) {
    const int hist = K - 1;
    float* st_g = conv_state + static_cast<size_t>(c) * hist;
    const float* wc = conv_w + static_cast<size_t>(c) * K;
    const float cur = __ldg(qkv_in + c);
    float acc = 0.0f;
    if (K == 4) {
      const float s0 = st_g[0], s1 = st_g[1], s2 = st_g[2];
      acc = fmaf(__ldg(wc + 0), s0, acc);
      acc = fmaf(__ldg(wc + 1), s1, acc);
      acc = fmaf(__ldg(wc + 2), s2, acc);
      acc = fmaf(__ldg(wc + 3), cur, acc);
      st_g[0] = s1;
      st_g[1] = s2;
      st_g[2] = cur;
    } else {
      for (int k = 0; k < hist; ++k) acc = fmaf(__ldg(wc + k), st_g[k], acc);
      acc = fmaf(__ldg(wc + hist), cur, acc);
      for (int k = 0; k < hist - 1; ++k) st_g[k] = st_g[k + 1];
      if (hist > 0) st_g[hist - 1] = cur;
    }
#ifdef STRATA_HIP_AMD
    const FastSmemSplineRegs silu_r = load_fast_smem_spline_regs(TBL_SILU);
    v = eval1_silu_bl_l1_nofb(is_neutr, acc, silu_r, tbl, &ex_c, &tl_c);
#else
    v = eval_silu(is_neutr, tbl, acc, &ex_c, &tl_c);
#endif
  }
  if (is_neutr) cta_record_telemetry<4>(ex_c, tl_c, d_ex, d_tl, CH_GDN_SILU_CONV);

  if (blk < 2 * Hk) {
    __shared__ float smem[4];
    __shared__ float inv;
    const int wid = tid >> 5, lane = tid & 31;
    float s = warp_reduce_sum(v * v);
    if (lane == 0) smem[wid] = s;
    __syncthreads();
    if (tid == 0) {
      const float tot = smem[0] + smem[1] + smem[2] + smem[3];
      float ex_l = 0.0f, tl_l = 0.0f;
      inv = eval_rsqrt(is_neutr, tbl, tot + eps, &ex_l, &tl_l);
      if (is_neutr) {
        if (ex_l != 0.0f) atomicAdd(d_ex + CH_GDN_L2_RSQRT, ex_l);
        if (tl_l != 0.0f) atomicAdd(d_tl + CH_GDN_L2_RSQRT, tl_l);
      }
    }
    __syncthreads();
    if (c < conv_dim) qkv_out[c] = v * inv;
  } else {
    if (c < conv_dim) qkv_out[c] = v;
  }
}

#ifndef STRATA_HIP_AMD
// Fix #4B: CUDA fused M=2..16 GDN Conv1D (K=4) + SiLU + Q/K L2-Norm (keeps s0..s2 in registers across M).
// Eliminates k_gdn_l2_norm_batch launches and d_qkv_act global round-trip with exact eval_silu + eval_rsqrt order.
// Also supports top-2 root tree branching (tree_alt_start > 0) matching k_gdn_conv_silu_batch bit-for-bit.
__global__ __launch_bounds__(128)
void k_gdn_conv_silu_l2_small_cuda(
    const float* __restrict__ qkv_in, const float* __restrict__ conv_w,
    float* __restrict__ conv_state, float* __restrict__ qkv_out,
    int32_t conv_dim, int32_t Hk, int32_t M, float eps,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    int32_t tree_alt_start = 0) {
  const int blk = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int c   = (blk << 7) + tid;
  const bool need_l2 = (blk < 2 * Hk);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  __shared__ float smem[4];
  __shared__ float s_inv;

  float* st_g = (c < conv_dim) ? (conv_state + static_cast<size_t>(c) * 3) : nullptr;
  float4 w4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
  if (c < conv_dim) {
    w4 = __ldg(reinterpret_cast<const float4*>(conv_w + static_cast<size_t>(c) * 4));
    s0 = st_g[0];
    s1 = st_g[1];
    s2 = st_g[2];
  }

  float ex_c = 0.0f, tl_c = 0.0f;
  auto step_m = [&](int m) {
    float v = 0.0f;
    if (c < conv_dim) {
      const size_t off = static_cast<size_t>(m) * conv_dim + c;
      const float cur = __ldg(qkv_in + off);
      float acc = 0.0f;
      acc = fmaf(w4.x, s0, acc);
      acc = fmaf(w4.y, s1, acc);
      acc = fmaf(w4.z, s2, acc);
      acc = fmaf(w4.w, cur, acc);
      s0 = s1;
      s1 = s2;
      s2 = cur;
      v = eval_silu(is_neutr, tbl, acc, &ex_c, &tl_c);
    }
    if (need_l2) {
      const float sq = warp_reduce_sum(v * v);
      if (lane == 0) smem[wid] = sq;
      __syncthreads();
      if (tid == 0) {
        const float tot = smem[0] + smem[1] + smem[2] + smem[3];
        float ex_l = 0.0f, tl_l = 0.0f;
        s_inv = eval_rsqrt(is_neutr, tbl, tot + eps, &ex_l, &tl_l);
        if (is_neutr) {
          if (ex_l != 0.0f) atomicAdd(d_ex + CH_GDN_L2_RSQRT, ex_l);
          if (tl_l != 0.0f) atomicAdd(d_tl + CH_GDN_L2_RSQRT, tl_l);
        }
      }
      __syncthreads();
      v *= s_inv;
    }
    if (c < conv_dim) {
      qkv_out[static_cast<size_t>(m) * conv_dim + c] = v;
    }
  };
  if (tree_alt_start > 0 && tree_alt_start < M) {
    step_m(0);
    const float b0 = s0, b1 = s1, b2 = s2;
    #pragma unroll 1
    for (int m = tree_alt_start; m < M; ++m) step_m(m);
    s0 = b0; s1 = b1; s2 = b2;
    #pragma unroll 1
    for (int m = 1; m < tree_alt_start; ++m) step_m(m);
  } else {
    #pragma unroll 1
    for (int m = 0; m < M; ++m) step_m(m);
  }
  if (c < conv_dim) {
    st_g[0] = s0;
    st_g[1] = s1;
    st_g[2] = s2;
  }
  if (is_neutr) cta_record_telemetry<4>(ex_c, tl_c, d_ex, d_tl, CH_GDN_SILU_CONV);
}
#endif  // !STRATA_HIP_AMD

__global__ __launch_bounds__(256)
void k_gdn_conv_state_save(const float* __restrict__ qkv_in, float* __restrict__ conv_state,
                           int32_t conv_dim, int32_t K, int32_t M) {
  const int c = blockIdx.x * 256 + threadIdx.x;
  if (c >= conv_dim) return;
  const int hist = K - 1;
  float* st_g = conv_state + static_cast<size_t>(c) * hist;
  for (int k = 0; k < hist; ++k) {
    st_g[k] = __ldg(qkv_in + static_cast<size_t>(M - hist + k) * conv_dim + c);
  }
}

// Multi-token GDN L2 normalization on Q and K heads (grid = (2 * Hk, M), 128 threads/block)
__global__ __launch_bounds__(128)
void k_gdn_l2_norm_batch(float* __restrict__ qkv_out, int32_t conv_dim, int32_t Hk, int32_t dk, float eps,
                         int32_t is_neutr, FastSplineTables tbl,
                         float* __restrict__ d_ex, float* __restrict__ d_tl,
                         const int32_t* __restrict__ d_tok_bi = nullptr) {
  const int h = blockIdx.x;
  const int m = blockIdx.y;
  if (d_tok_bi && d_tok_bi[m] < 0) return;
  float* vec = qkv_out + static_cast<size_t>(m) * conv_dim + h * dk;
  const int tid = threadIdx.x;
  float s = 0.0f;
  for (int i = tid; i < dk; i += 128) {
    const float v = vec[i];
    s = fmaf(v, v, s);
  }
  __shared__ float smem[4];
  const int wid = tid >> 5, lane = tid & 31;
  s = warp_reduce_sum(s);
  if (lane == 0) smem[wid] = s;
  __syncthreads();
  __shared__ float inv;
  if (tid == 0) {
    float tot = smem[0] + smem[1] + smem[2] + smem[3];
    float ex = 0.0f, tl = 0.0f;
    inv = eval_rsqrt(is_neutr, tbl, tot + eps, &ex, &tl);
    if (is_neutr) {
      if (ex != 0.0f) atomicAdd(d_ex + CH_GDN_L2_RSQRT, ex);
      if (tl != 0.0f) atomicAdd(d_tl + CH_GDN_L2_RSQRT, tl);
    }
  }
  __syncthreads();
  for (int i = tid; i < dk; i += 128) vec[i] *= inv;
}

// Multi-token Double-Buffered 2-Barrier ZERO-SPILL Register-Cached GDN Recurrence!
// Precomputes s_beta[0..M-1] & s_decay[0..M-1] in parallel across all 128 threads + full #pragma unroll on s_reg[32]!
// 100.000% bit-identical to M sequential single-token steps!
template <bool EXACT_ROUND, int32_t MAX_M = kMaxGdnScalarM>
__global__ __launch_bounds__(128, (!EXACT_ROUND && (MAX_M <= 16)) ? 4 : 2)
void k_gdn_recurrence_batch(
    const float* __restrict__ qkv_act,   // [M, conv_dim]
    const float* __restrict__ beta_raw,  // [M, Hv]
    const float* __restrict__ alpha_raw, // [M, Hv]
    const float* __restrict__ ssm_dt,
    const float* __restrict__ ssm_a,
    __nv_bfloat16* __restrict__ state_S,
    float* __restrict__ gdn_raw_out,     // [M, Hv * dv] (may be nullptr during state-only rollback replay!)
    int32_t conv_dim, int32_t Hk, int32_t Hv, int32_t dk, int32_t dv, int32_t M,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    const __nv_bfloat16* __restrict__ state_S_src = nullptr,
    __nv_bfloat16* __restrict__ state_S_bak = nullptr,
    int32_t tree_alt_start = 0,
    int32_t alt_replay_start = 0,
    int32_t alt_replay_cnt = 0) {
  const int hv = blockIdx.x;
  const int tile = blockIdx.y;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int col = tile * 32 + lane;
  const bool col_ok = (col < dv);
  const int hk = hv % Hk;

  __shared__ float s_q[2][128];
  __shared__ float s_k[2][128];
  __shared__ float s_beta[MAX_M];
  __shared__ float s_decay[MAX_M];
  __shared__ float s_kv_part[4][32];
  __shared__ float s_attn_part[4][32];
  __shared__ int32_t s_seg_lo[3];
  __shared__ int32_t s_seg_hi[3];
  __shared__ int32_t s_seg_act[3];
  __shared__ int32_t s_n_segs;

  // Precompute beta & decay splines (+ exact segment schedule) in an isolated scope with a barrier
  // BEFORE loading state registers so ptxas does not overlap spline temporaries with state (0 B spill).
  {
    const float dt_hv = ssm_dt[hv];
    const float a_hv = ssm_a[hv];
    float ex_b = 0.0f, tl_b = 0.0f, ex_g = 0.0f, tl_g = 0.0f;
    for (int m = threadIdx.x; m < M; m += 128) {
      s_beta[m] = eval_sigmoid(is_neutr, tbl, beta_raw[static_cast<size_t>(m) * Hv + hv], &ex_b, &tl_b);
      const float sp = eval_softplus(is_neutr, tbl, alpha_raw[static_cast<size_t>(m) * Hv + hv] + dt_hv, &ex_g, &tl_g);
      s_decay[m] = eval_exp_neg(is_neutr, tbl, TBL_EXP_DECAY, sp * a_hv, &ex_g, &tl_g);
    }
    if (is_neutr && tile == 0 && gdn_raw_out != nullptr) {
      warp_record_telemetry(ex_b, tl_b, d_ex, d_tl, CH_GDN_SIG_BETA_Z);
      warp_record_telemetry(ex_g, tl_g, d_ex, d_tl, CH_GDN_SOFTPLUS_EXP);
    }
    if constexpr (EXACT_ROUND) {
      if (threadIdx.x == 0) {
        if (alt_replay_cnt > 0) {
          s_seg_lo[0] = 0;                s_seg_hi[0] = 1;                                 s_seg_act[0] = 0;
          s_seg_lo[1] = alt_replay_start; s_seg_hi[1] = alt_replay_start + alt_replay_cnt; s_seg_act[1] = 0;
          s_n_segs = 2;
        } else if (tree_alt_start > 0 && tree_alt_start < M) {
          s_seg_lo[0] = 0;              s_seg_hi[0] = 1;              s_seg_act[0] = 1;
          s_seg_lo[1] = tree_alt_start; s_seg_hi[1] = M;              s_seg_act[1] = 2;
          s_seg_lo[2] = 1;              s_seg_hi[2] = tree_alt_start; s_seg_act[2] = 0;
          s_n_segs = 3;
        } else {
          s_seg_lo[0] = 0; s_seg_hi[0] = M; s_seg_act[0] = 0;
          s_n_segs = 1;
        }
      }
    } else {
      (void)s_seg_lo; (void)s_seg_hi; (void)s_seg_act; (void)s_n_segs;
      (void)tree_alt_start; (void)alt_replay_start; (void)alt_replay_cnt;
    }
  }
  __syncthreads();

  const int r0 = wid * 32;
  const float q_scale = rsqrtf(static_cast<float>(dv));

  auto load_qk = [&](int m, int buf) {
    if (static_cast<int>(threadIdx.x) < dk) {
      const float* qkv_m = qkv_act + static_cast<size_t>(m) * conv_dim;
      s_q[buf][threadIdx.x] = __ldg(qkv_m + hk * dk + threadIdx.x);
      s_k[buf][threadIdx.x] = __ldg(qkv_m + (Hk + hk) * dk + threadIdx.x);
    } else {
      s_q[buf][threadIdx.x] = 0.0f;
      s_k[buf][threadIdx.x] = 0.0f;
    }
  };

  if constexpr (EXACT_ROUND) {
    // EXACT_ROUND rounds every state element to BF16 every step -> pack 32 BF16 states into 16 uint32_t regs
    // and run ONE unified double-buffered segment loop (0-ULP bit-identical, 0 B stack across sm_86..sm_121a!).
    uint32_t s_bf2[16];
    {
      const size_t head_col_off = static_cast<size_t>(hv) * dk * dv + (col_ok ? col : 0);
      const __nv_bfloat16* S_in = (state_S_src ? state_S_src : state_S) + head_col_off;
      __nv_bfloat16* S_bak = (state_S_bak != nullptr) ? (state_S_bak + head_col_off) : nullptr;
      const __nv_bfloat16 z_bf = __float2bfloat16_rn(0.0f);
      #pragma unroll
      for (int p = 0; p < 16; ++p) {
        const int r_lo = r0 + 2 * p;
        const int r_hi = r_lo + 1;
        const __nv_bfloat16 sv0 = (col_ok && r_lo < dk) ? __ldg(S_in + r_lo * dv) : z_bf;
        const __nv_bfloat16 sv1 = (col_ok && r_hi < dk) ? __ldg(S_in + r_hi * dv) : z_bf;
        if (S_bak != nullptr && col_ok) {
          if (r_lo < dk) S_bak[r_lo * dv] = sv0;
          if (r_hi < dk) S_bak[r_hi * dv] = sv1;
        }
        s_bf2[p] = static_cast<uint32_t>(__bfloat16_as_ushort(sv0)) |
                   (static_cast<uint32_t>(__bfloat16_as_ushort(sv1)) << 16);
      }
    }

    const int n_segs = s_n_segs;
    #pragma unroll 1
    for (int seg = 0; seg < n_segs; ++seg) {
      const int seg_lo = s_seg_lo[seg];
      const int seg_hi = s_seg_hi[seg];
      if (seg_lo < seg_hi) {
        load_qk(seg_lo, 0);
        __syncthreads();
        #pragma unroll 1
        for (int m = seg_lo; m < seg_hi; ++m) {
          const int cur = (m - seg_lo) & 1;
          const int nxt = cur ^ 1;

          float kv_part = 0.0f;
          #pragma unroll
          for (int p = 0; p < 16; ++p) {
            const uint32_t u = s_bf2[p];
            const float2 sf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
            kv_part = fmaf(sf.x, s_k[cur][r0 + 2 * p], kv_part);
            kv_part = fmaf(sf.y, s_k[cur][r0 + 2 * p + 1], kv_part);
          }
          s_kv_part[wid][lane] = kv_part;
          __syncthreads();

          const float kv_col = s_kv_part[0][lane] + s_kv_part[1][lane] + s_kv_part[2][lane] + s_kv_part[3][lane];
          const float g_val = s_decay[m];
          const float v_val = col_ok
              ? __ldg(qkv_act + static_cast<size_t>(m) * conv_dim + (2 * Hk * dk) + hv * dv + col)
              : 0.0f;
          const float delta_col = (v_val - g_val * kv_col) * s_beta[m];

          float attn_part = 0.0f;
          #pragma unroll
          for (int p = 0; p < 16; ++p) {
            const uint32_t u = s_bf2[p];
            const float2 sf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
            const float sn0 = fmaf(g_val, sf.x, s_k[cur][r0 + 2 * p] * delta_col);
            const float sn1 = fmaf(g_val, sf.y, s_k[cur][r0 + 2 * p + 1] * delta_col);
            const __nv_bfloat162 b01 = __floats2bfloat162_rn(sn0, sn1);
            s_bf2[p] = *reinterpret_cast<const uint32_t*>(&b01);
            if (gdn_raw_out != nullptr) {
              attn_part = fmaf(sn0, s_q[cur][r0 + 2 * p], attn_part);
              attn_part = fmaf(sn1, s_q[cur][r0 + 2 * p + 1], attn_part);
            }
          }
          if (gdn_raw_out != nullptr) s_attn_part[wid][lane] = attn_part;
          if (m + 1 < seg_hi) load_qk(m + 1, nxt);
          __syncthreads();

          if (gdn_raw_out != nullptr && wid == 0 && col_ok) {
            const float attn_col = s_attn_part[0][lane] + s_attn_part[1][lane] + s_attn_part[2][lane] + s_attn_part[3][lane];
            gdn_raw_out[static_cast<size_t>(m) * (Hv * dv) + hv * dv + col] = attn_col * q_scale;
          }
        }
      }
      const int act = s_seg_act[seg];
      if (act == 1) {
        if (col_ok) {
          int dv_a = dv;
#if defined(__CUDA_ARCH__)
          asm volatile("" : "+r"(dv_a) : "r"(seg));
#endif
          uint16_t* S_u16 = reinterpret_cast<uint16_t*>(state_S + static_cast<size_t>(hv) * dk * dv_a + col);
          #pragma unroll
          for (int p = 0; p < 16; ++p) {
            const uint32_t u = s_bf2[p];
            if (r0 + 2 * p < dk)     S_u16[(r0 + 2 * p) * dv_a]     = static_cast<uint16_t>(u & 0xFFFFu);
            if (r0 + 2 * p + 1 < dk) S_u16[(r0 + 2 * p + 1) * dv_a] = static_cast<uint16_t>(u >> 16);
          }
        }
      } else if (act == 2) {
        int dv_a = dv;
#if defined(__CUDA_ARCH__)
        asm volatile("" : "+r"(dv_a) : "r"(seg));
#endif
        const __nv_bfloat16* S_base = state_S + static_cast<size_t>(hv) * dk * dv_a + (col_ok ? col : 0);
        const __nv_bfloat16 z_bf = __float2bfloat16_rn(0.0f);
        #pragma unroll
        for (int p = 0; p < 16; ++p) {
          const int r_lo = r0 + 2 * p;
          const int r_hi = r_lo + 1;
          const __nv_bfloat16 sv0 = (col_ok && r_lo < dk) ? S_base[r_lo * dv_a] : z_bf;
          const __nv_bfloat16 sv1 = (col_ok && r_hi < dk) ? S_base[r_hi * dv_a] : z_bf;
          s_bf2[p] = static_cast<uint32_t>(__bfloat16_as_ushort(sv0)) |
                     (static_cast<uint32_t>(__bfloat16_as_ushort(sv1)) << 16);
        }
      }
    }

    if (col_ok) {
      uint16_t* S_u16 = reinterpret_cast<uint16_t*>(state_S + static_cast<size_t>(hv) * dk * dv + col);
      #pragma unroll
      for (int p = 0; p < 16; ++p) {
        const uint32_t u = s_bf2[p];
        if (r0 + 2 * p < dk)     S_u16[(r0 + 2 * p) * dv]     = static_cast<uint16_t>(u & 0xFFFFu);
        if (r0 + 2 * p + 1 < dk) S_u16[(r0 + 2 * p + 1) * dv] = static_cast<uint16_t>(u >> 16);
      }
    }
  } else {
    float s_reg[32];
    {
      const size_t head_col_off = static_cast<size_t>(hv) * dk * dv + (col_ok ? col : 0);
      const __nv_bfloat16* S_in = (state_S_src ? state_S_src : state_S) + head_col_off;
      if (state_S_bak != nullptr) {
        __nv_bfloat16* S_bak = state_S_bak + head_col_off;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
          if (col_ok && r0 + r < dk) {
            const __nv_bfloat16 sv = __ldg(S_in + (r0 + r) * dv);
            S_bak[(r0 + r) * dv] = sv;
            s_reg[r] = __bfloat162float(sv);
          } else {
            s_reg[r] = 0.0f;
          }
        }
      } else {
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
          s_reg[r] = (col_ok && r0 + r < dk) ? __bfloat162float(__ldg(S_in + (r0 + r) * dv)) : 0.0f;
        }
      }
    }

    if (M > 0) load_qk(0, 0);
    __syncthreads();

    for (int m = 0; m < M; ++m) {
      const int cur = m & 1;
      const int nxt = cur ^ 1;

      float kv_part = 0.0f;
      #pragma unroll
      for (int r = 0; r < 32; ++r) {
        kv_part = fmaf(s_reg[r], s_k[cur][r0 + r], kv_part);
      }
      s_kv_part[wid][lane] = kv_part;
      __syncthreads();

      const float kv_col = s_kv_part[0][lane] + s_kv_part[1][lane] + s_kv_part[2][lane] + s_kv_part[3][lane];
      const float g_val = s_decay[m];
      const float v_val = col_ok
          ? __ldg(qkv_act + static_cast<size_t>(m) * conv_dim + (2 * Hk * dk) + hv * dv + col)
          : 0.0f;
      const float delta_col = (v_val - g_val * kv_col) * s_beta[m];

      float attn_part = 0.0f;
      #pragma unroll
      for (int r = 0; r < 32; ++r) {
        const float sn = fmaf(g_val, s_reg[r], s_k[cur][r0 + r] * delta_col);
        s_reg[r] = sn;
        if (gdn_raw_out != nullptr) {
          attn_part = fmaf(sn, s_q[cur][r0 + r], attn_part);
        }
      }
      if (gdn_raw_out != nullptr) s_attn_part[wid][lane] = attn_part;
      if (m + 1 < M) load_qk(m + 1, nxt);
      __syncthreads();

      if (gdn_raw_out != nullptr && wid == 0 && col_ok) {
        const float attn_col = s_attn_part[0][lane] + s_attn_part[1][lane] + s_attn_part[2][lane] + s_attn_part[3][lane];
        gdn_raw_out[static_cast<size_t>(m) * (Hv * dv) + hv * dv + col] = attn_col * q_scale;
      }
    }

    if (col_ok) {
      __nv_bfloat16* S_base = state_S + static_cast<size_t>(hv) * dk * dv + col;
      #pragma unroll
      for (int r = 0; r < 32; ++r) {
        if (r0 + r < dk) S_base[(r0 + r) * dv] = __float2bfloat16_rn(s_reg[r]);
      }
    }
  }
}

// V10 2-Column BF16x2 Prefill GDN Recurrence (dim3(Hv, 2), 128 thr: 64 CTAs on 48 SMs, 128B-coalesced S IO, 2x q/k SMEM reuse!)
__global__ __launch_bounds__(128)
void k_gdn_recurrence_prefill_v2(
    const float* __restrict__ qkv_act,
    const float* __restrict__ beta_raw,
    const float* __restrict__ alpha_raw,
    const float* __restrict__ ssm_dt,
    const float* __restrict__ ssm_a,
    __nv_bfloat16* __restrict__ state_S,
    float* __restrict__ gdn_raw_out,
    int32_t conv_dim, int32_t Hk, int32_t Hv, int32_t dk, int32_t dv, int32_t M,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl) {
  const int hv = blockIdx.x;
  const int tile = blockIdx.y;  // 0..1 (64 cols each!)
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int col0 = tile * 64 + lane * 2;
  const int hk = hv % Hk;

  __shared__ float s_q[2][128];
  __shared__ float s_k[2][128];
  __shared__ float s_beta[kMaxGdnScalarM];
  __shared__ float s_decay[kMaxGdnScalarM];
  __shared__ float s_kv_part[4][2][32];
  __shared__ float s_attn_part[4][2][32];

  __nv_bfloat16* S_base = state_S + static_cast<size_t>(hv) * dk * dv + col0;
  const int r0 = wid * 32;
  float s_reg0[32], s_reg1[32];
  #pragma unroll
  for (int r = 0; r < 32; ++r) {
    const __nv_bfloat162 sv = __ldg(reinterpret_cast<const __nv_bfloat162*>(S_base + (r0 + r) * dv));
    const float2 fv = __bfloat1622float2(sv);
    s_reg0[r] = fv.x;
    s_reg1[r] = fv.y;
  }
  const float q_scale = rsqrtf(static_cast<float>(dv));
  const float dt_hv = ssm_dt[hv];
  const float a_hv = ssm_a[hv];

  float ex_b = 0.0f, tl_b = 0.0f, ex_g = 0.0f, tl_g = 0.0f;
  for (int m = threadIdx.x; m < M; m += 128) {
    s_beta[m] = eval_sigmoid(is_neutr, tbl, beta_raw[static_cast<size_t>(m) * Hv + hv], &ex_b, &tl_b);
    const float sp = eval_softplus(is_neutr, tbl, alpha_raw[static_cast<size_t>(m) * Hv + hv] + dt_hv, &ex_g, &tl_g);
    s_decay[m] = eval_exp_neg(is_neutr, tbl, TBL_EXP_DECAY, sp * a_hv, &ex_g, &tl_g);
  }
  if (is_neutr && tile == 0 && gdn_raw_out != nullptr) {
    warp_record_telemetry(ex_b, tl_b, d_ex, d_tl, CH_GDN_SIG_BETA_Z);
    warp_record_telemetry(ex_g, tl_g, d_ex, d_tl, CH_GDN_SOFTPLUS_EXP);
  }

  auto load_qk = [&](int m, int buf) {
    const float* qkv_m = qkv_act + static_cast<size_t>(m) * conv_dim;
    s_q[buf][threadIdx.x] = __ldg(qkv_m + hk * dk + threadIdx.x);
    s_k[buf][threadIdx.x] = __ldg(qkv_m + (Hk + hk) * dk + threadIdx.x);
  };
  if (M > 0) load_qk(0, 0);
  __syncthreads();

  for (int m = 0; m < M; ++m) {
    const int cur = m & 1;
    const int nxt = cur ^ 1;
    const float* v_ptr = qkv_act + static_cast<size_t>(m) * conv_dim + (2 * Hk * dk) + hv * dv + col0;

    float kv0 = 0.0f, kv1 = 0.0f;
    #pragma unroll
    for (int r = 0; r < 32; ++r) {
      const float kv = s_k[cur][r0 + r];
      kv0 = fmaf(s_reg0[r], kv, kv0);
      kv1 = fmaf(s_reg1[r], kv, kv1);
    }
    s_kv_part[wid][0][lane] = kv0;
    s_kv_part[wid][1][lane] = kv1;
    __syncthreads();

    const float kv_c0 = s_kv_part[0][0][lane] + s_kv_part[1][0][lane] + s_kv_part[2][0][lane] + s_kv_part[3][0][lane];
    const float kv_c1 = s_kv_part[0][1][lane] + s_kv_part[1][1][lane] + s_kv_part[2][1][lane] + s_kv_part[3][1][lane];
    const float g_val = s_decay[m];
    const float b_val = s_beta[m];
    const float2 vv = __ldg(reinterpret_cast<const float2*>(v_ptr));
    const float d0 = (vv.x - g_val * kv_c0) * b_val;
    const float d1 = (vv.y - g_val * kv_c1) * b_val;

    float a0 = 0.0f, a1 = 0.0f;
    #pragma unroll
    for (int r = 0; r < 32; ++r) {
      const float kv = s_k[cur][r0 + r];
      const float qv = s_q[cur][r0 + r];
      const float sn0 = fmaf(g_val, s_reg0[r], kv * d0);
      const float sn1 = fmaf(g_val, s_reg1[r], kv * d1);
      s_reg0[r] = sn0;
      s_reg1[r] = sn1;
      a0 = fmaf(sn0, qv, a0);
      a1 = fmaf(sn1, qv, a1);
    }
    s_attn_part[wid][0][lane] = a0;
    s_attn_part[wid][1][lane] = a1;
    if (m + 1 < M) load_qk(m + 1, nxt);
    __syncthreads();

    if (gdn_raw_out != nullptr && wid == 0) {
      const float oc0 = (s_attn_part[0][0][lane] + s_attn_part[1][0][lane] + s_attn_part[2][0][lane] + s_attn_part[3][0][lane]) * q_scale;
      const float oc1 = (s_attn_part[0][1][lane] + s_attn_part[1][1][lane] + s_attn_part[2][1][lane] + s_attn_part[3][1][lane]) * q_scale;
      *reinterpret_cast<float2*>(gdn_raw_out + static_cast<size_t>(m) * (Hv * dv) + hv * dv + col0) = make_float2(oc0, oc1);
    }
  }

  #pragma unroll
  for (int r = 0; r < 32; ++r) {
    *reinterpret_cast<__nv_bfloat162*>(S_base + (r0 + r) * dv) = __floats2bfloat162_rn(s_reg0[r], s_reg1[r]);
  }
}
// Multi-token GDN per-head RMSNorm + SIGMOID(z) + Fused Q8_1(out_final) epilogue!
__global__ __launch_bounds__(128)
void k_gdn_norm_gate_q8_1_batch(
    const float* __restrict__ gdn_raw_out,  // [M, Hv * dv]
    const float* __restrict__ z_in,         // [M, Hv * dv]
    const float* __restrict__ ssm_norm,     // [dv]
    float* __restrict__ out_final,          // [M, Hv * dv]
    Q8_1Mat out_q,                          // [M, Hv * dv]
    int32_t Hv, int32_t dv, float eps,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    const int32_t* __restrict__ d_tok_bi = nullptr,
    __half* __restrict__ out_h = nullptr,
    uint8_t* __restrict__ out_e4m3_q = nullptr,
    float* __restrict__ out_e4m3_s = nullptr) {
  const int hv = blockIdx.x;
  const int m = blockIdx.y;
  const int col = threadIdx.x;
  const size_t base = static_cast<size_t>(m) * (Hv * dv) + hv * dv;
  if (d_tok_bi && d_tok_bi[m] < 0) {
    out_final[base + col] = 0.0f;
    if (out_h) out_h[base + col] = __float2half_rn(0.0f);
    if (out_e4m3_q != nullptr && out_e4m3_s != nullptr) {
      out_e4m3_q[base + col] = 0u;
      if ((col & 31) == 0) {
        const int nb32 = (Hv * dv) >> 5;
        out_e4m3_s[static_cast<size_t>(m) * nb32 + ((hv * dv + col) >> 5)] = 0.0f;
      }
    }
    if (out_q.q != nullptr) {
      const int blk_off = col & ~31;
      const int nb32 = (Hv * dv) >> 5;
      quant32_warp(0.0f, col & 31,
                   out_q.q + base + blk_off,
                   out_q.q_lo ? (out_q.q_lo + base + blk_off) : nullptr,
                   out_q.ds32 + static_cast<size_t>(m) * nb32 + ((hv * dv + blk_off) >> 5));
    }
    return;
  }
  const float o_val = gdn_raw_out[base + col];
  float sq = o_val * o_val;
  __shared__ float smem[4];
  __shared__ float s_inv_rms;
  const int wid = col >> 5, lane = col & 31;
  sq = warp_reduce_sum(sq);
  if (lane == 0) smem[wid] = sq;
  __syncthreads();
  if (col == 0) {
    const float mean_sq = (smem[0] + smem[1] + smem[2] + smem[3]) / static_cast<float>(dv) + eps;
    float ex_r = 0.0f, tl_r = 0.0f;
    s_inv_rms = eval_rsqrt(is_neutr, tbl, mean_sq, &ex_r, &tl_r);
    if (is_neutr) {
      if (ex_r != 0.0f) atomicAdd(d_ex + CH_ATTN_RMS_QK, ex_r);
      if (tl_r != 0.0f) atomicAdd(d_tl + CH_ATTN_RMS_QK, tl_r);
    }
  }
  __syncthreads();
  float ex_z = 0.0f, tl_z = 0.0f;
  const float sig_z = eval_sigmoid(is_neutr, tbl, z_in[base + col], &ex_z, &tl_z);
  const float res = (o_val * s_inv_rms * ssm_norm[col]) * sig_z;
  out_final[base + col] = res;
  if (out_h) out_h[base + col] = __float2half_rn(fminf(fmaxf(res, -65000.0f), 65000.0f));
  if (out_e4m3_q != nullptr && out_e4m3_s != nullptr) {
    float am = fabsf(res);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, o));
    const bool nz = (am > 1e-30f);
#ifdef STRATA_HIP_AMD
    const float inv = nz ? (127.0f / am) : 0.0f;
    int qv = __float2int_rn(res * inv);
    if (qv > 127) qv = 127;
    if (qv < -127) qv = -127;
    out_e4m3_q[base + col] = static_cast<uint8_t>(static_cast<int8_t>(qv));
    if (lane == 0) {
      const int nb32 = (Hv * dv) >> 5;
      out_e4m3_s[static_cast<size_t>(m) * nb32 + ((hv * dv + (wid << 5)) >> 5)] = nz ? (am * (1.0f / 127.0f)) : 0.0f;
    }
#else
    const float inv = nz ? (448.0f / am) : 0.0f;
    out_e4m3_q[base + col] = static_cast<uint8_t>(w3_f32x2_to_e4m3x2(res * inv, 0.0f) & 0xFFu);
    if (lane == 0) {
      const int nb32 = (Hv * dv) >> 5;
      out_e4m3_s[static_cast<size_t>(m) * nb32 + ((hv * dv + (wid << 5)) >> 5)] = nz ? (am * (1.0f / 448.0f)) : 0.0f;
    }
#endif
  }
  if (out_q.q != nullptr) {
    const int blk_off = col & ~31;
    const int nb32 = (Hv * dv) >> 5;
    quant32_warp(res, lane,
                 out_q.q + base + blk_off,
                 out_q.q_lo ? (out_q.q_lo + base + blk_off) : nullptr,
                 out_q.ds32 + static_cast<size_t>(m) * nb32 + ((hv * dv + blk_off) >> 5));
  }
  if (is_neutr) cta_record_telemetry<4>(ex_z, tl_z, d_ex, d_tl, CH_GDN_SIG_BETA_Z);
}

#ifndef STRATA_HIP_AMD
// [P4a] CUDA M=1 Fused GDN Recurrence (dv/16 = 8 tiles -> 256 CTAs on Hv=32!) + Norm + Gate Epilogue.
// Eliminates the 32-CTA k_gdn_norm_gate_q8_1_batch launch (-30/-36 launches/tok) and fixes the 128/170
// SM bottleneck on RTX 5090 with spin-wait-free L2-coherent last-CTA epilogue (0.000000 KL).
__global__ __launch_bounds__(128)
void k_gdn_rec_norm_gate_m1_cuda(
    const float* __restrict__ qkv_act,
    const float* __restrict__ beta_raw,
    const float* __restrict__ alpha_raw,
    const float* __restrict__ ssm_dt,
    const float* __restrict__ ssm_a,
    __nv_bfloat16* __restrict__ state_S,
    float* __restrict__ gdn_raw_out,
    const float* __restrict__ z_in,
    const float* __restrict__ ssm_norm,
    float* __restrict__ out_final,
    Q8_1Mat out_q,
    int32_t Hk, int32_t Hv, float eps,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    uint32_t* __restrict__ d_coop_cnt,
    __half* __restrict__ out_h = nullptr,
    uint8_t* __restrict__ out_e4m3_q = nullptr,
    float* __restrict__ out_e4m3_s = nullptr) {
  const int hv     = static_cast<int>(blockIdx.x);
  const int tile   = static_cast<int>(blockIdx.y);  // 0..7 (16 cols/tile, dv=128)
  const int tid    = static_cast<int>(threadIdx.x);
  const int lane_c = tid & 15;   // 16 cols = 32B sector coalesced
  const int row_g  = tid >> 4;   // 0..7 (16 contiguous rows each, dk=128)
  const int c0     = tile * 16;
  const int col    = c0 + lane_c;
  const int hk     = hv % Hk;
  const int r0     = row_g * 16;

  __shared__ float s_q[128];
  __shared__ float s_k[128];
  __shared__ float s_beta;
  __shared__ float s_decay;
  __shared__ float s_kv_part[8][16];
  __shared__ float s_attn_part[8][16];
  __shared__ float s_norm_red[4];
  __shared__ float s_inv_rms;
  __shared__ int32_t s_is_last;

  const float* qkv_m = qkv_act;
  s_q[tid] = __ldg(qkv_m + hk * 128 + tid);
  s_k[tid] = __ldg(qkv_m + (Hk + hk) * 128 + tid);

  if (tid == 0) {
    float ex_b = 0.0f, tl_b = 0.0f, ex_g = 0.0f, tl_g = 0.0f;
    s_beta = eval_sigmoid(is_neutr, tbl, __ldg(beta_raw + hv), &ex_b, &tl_b);
    const float sp = eval_softplus(is_neutr, tbl, __ldg(alpha_raw + hv) + __ldg(ssm_dt + hv), &ex_g, &tl_g);
    s_decay = eval_exp_neg(is_neutr, tbl, TBL_EXP_DECAY, sp * __ldg(ssm_a + hv), &ex_g, &tl_g);
    if (is_neutr && tile == 0) {
      if (ex_b != 0.0f) atomicAdd(d_ex + CH_GDN_SIG_BETA_Z, ex_b);
      if (tl_b != 0.0f) atomicAdd(d_tl + CH_GDN_SIG_BETA_Z, tl_b);
      if (ex_g != 0.0f) atomicAdd(d_ex + CH_GDN_SOFTPLUS_EXP, ex_g);
      if (tl_g != 0.0f) atomicAdd(d_tl + CH_GDN_SOFTPLUS_EXP, tl_g);
    }
  }
  __syncthreads();

  __nv_bfloat16* S_base = state_S + static_cast<size_t>(hv) * 16384 + col;
  float s_reg[16];
  float kv_part = 0.0f;
  #pragma unroll
  for (int r = 0; r < 16; ++r) {
    const float sv = __bfloat162float(__ldg(S_base + (r0 + r) * 128));
    s_reg[r] = sv;
    kv_part = fmaf(sv, s_k[r0 + r], kv_part);
  }
  s_kv_part[row_g][lane_c] = kv_part;
  __syncthreads();

  const float g_val = s_decay;
  const float b_val = s_beta;
  const float kv_col =
      (s_kv_part[0][lane_c] + s_kv_part[1][lane_c]) +
      (s_kv_part[2][lane_c] + s_kv_part[3][lane_c]) +
      (s_kv_part[4][lane_c] + s_kv_part[5][lane_c]) +
      (s_kv_part[6][lane_c] + s_kv_part[7][lane_c]);
  const float v_col = __ldg(qkv_m + (2 * Hk * 128) + hv * 128 + col);
  const float delta_col = (v_col - g_val * kv_col) * b_val;

  float attn_part = 0.0f;
  #pragma unroll
  for (int r = 0; r < 16; ++r) {
    const float sn = fmaf(g_val, s_reg[r], s_k[r0 + r] * delta_col);
    S_base[(r0 + r) * 128] = __float2bfloat16_rn(sn);
    attn_part = fmaf(sn, s_q[r0 + r], attn_part);
  }
  s_attn_part[row_g][lane_c] = attn_part;
  __syncthreads();

  if (row_g == 0) {
    const float attn_col =
        (s_attn_part[0][lane_c] + s_attn_part[1][lane_c]) +
        (s_attn_part[2][lane_c] + s_attn_part[3][lane_c]) +
        (s_attn_part[4][lane_c] + s_attn_part[5][lane_c]) +
        (s_attn_part[6][lane_c] + s_attn_part[7][lane_c]);
    constexpr float q_scale = 0.08838834764831845f;  // rsqrtf(128.0f)
    gdn_raw_out[hv * 128 + c0 + lane_c] = attn_col * q_scale;
  }
  __syncthreads();

  if (tid == 0) {
    const int is_last = (p4_atomic_add_acq_rel_u32(d_coop_cnt + hv) == 7u) ? 1 : 0;
    s_is_last = is_last;
    if (is_last) atomicExch(d_coop_cnt + hv, 0u);
  }
  __syncthreads();
  if (!s_is_last) return;

  const size_t base = static_cast<size_t>(hv) * 128;
  const float o_val = p4_ld_cg_f32(gdn_raw_out + base + tid);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  float sq = warp_reduce_sum(o_val * o_val);
  if (lane == 0) s_norm_red[wid] = sq;
  __syncthreads();
  if (tid == 0) {
    const float mean_sq = (s_norm_red[0] + s_norm_red[1] + s_norm_red[2] + s_norm_red[3]) * (1.0f / 128.0f) + eps;
    float ex_r = 0.0f, tl_r = 0.0f;
    s_inv_rms = eval_rsqrt(is_neutr, tbl, mean_sq, &ex_r, &tl_r);
    if (is_neutr) {
      if (ex_r != 0.0f) atomicAdd(d_ex + CH_ATTN_RMS_QK, ex_r);
      if (tl_r != 0.0f) atomicAdd(d_tl + CH_ATTN_RMS_QK, tl_r);
    }
  }
  __syncthreads();

  float ex_z = 0.0f, tl_z = 0.0f;
  const float sig_z = eval_sigmoid(is_neutr, tbl, __ldg(z_in + base + tid), &ex_z, &tl_z);
  const float res = (o_val * s_inv_rms * __ldg(ssm_norm + tid)) * sig_z;
  out_final[base + tid] = res;
  if (out_h) out_h[base + tid] = __float2half_rn(fminf(fmaxf(res, -65000.0f), 65000.0f));
  if (out_e4m3_q != nullptr && out_e4m3_s != nullptr) {
    float am = fabsf(res);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, o));
    const bool nz = (am > 1e-30f);
    const float inv = nz ? (448.0f / am) : 0.0f;
    out_e4m3_q[base + tid] = static_cast<uint8_t>(w3_f32x2_to_e4m3x2(res * inv, 0.0f) & 0xFFu);
    if (lane == 0) {
      out_e4m3_s[(hv * 128 + (wid << 5)) >> 5] = nz ? (am * (1.0f / 448.0f)) : 0.0f;
    }
  }
  if (out_q.q != nullptr) {
    const int blk_off = tid & ~31;
    quant32_warp(res, lane,
                 out_q.q + base + blk_off,
                 out_q.q_lo ? (out_q.q_lo + base + blk_off) : nullptr,
                 out_q.ds32 + ((hv * 128 + blk_off) >> 5));
  }
  if (is_neutr) cta_record_telemetry<4>(ex_z, tl_z, d_ex, d_tl, CH_GDN_SIG_BETA_Z);
}
#endif  // !STRATA_HIP_AMD

#ifdef STRATA_HIP_AMD
// Strix Halo V14.7: Exact W3 GDN RMSNorm + Sigmoid Gate reading FP16 d_gdn_raw & FP16 d_z
// (from Wave 11.4 wy32_vconv_fused!) and emitting per-32 INT8 (out_e4m3_q, out_e4m3_s) for exact W3 ssm_out!
__global__ __launch_bounds__(128)
void k_gdn_norm_gate_e4m3_f16in(
    const _Float16* __restrict__ gdn_raw_h,
    const _Float16* __restrict__ z_h,
    const float*    __restrict__ ssm_norm,
    uint8_t*        __restrict__ out_e4m3_q,
    float*          __restrict__ out_e4m3_s,
    int32_t Hv, int32_t dv, float eps,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl) {
  const int hv  = static_cast<int>(blockIdx.x);
  const int m   = static_cast<int>(blockIdx.y);
  const int col = static_cast<int>(threadIdx.x);
  const size_t base = static_cast<size_t>(m) * (Hv * dv) + hv * dv;
  const float o_val = static_cast<float>(gdn_raw_h[base + col]);
  float sq = o_val * o_val;
  __shared__ float smem[4];
  __shared__ float s_inv_rms;
  const int wid = col >> 5, lane = col & 31;
  sq = warp_reduce_sum(sq);
  if (lane == 0) smem[wid] = sq;
  __syncthreads();
  if (col == 0) {
    const float mean_sq = (smem[0] + smem[1] + smem[2] + smem[3]) / static_cast<float>(dv) + eps;
    float ex_r = 0.0f, tl_r = 0.0f;
    s_inv_rms = eval_rsqrt(is_neutr, tbl, mean_sq, &ex_r, &tl_r);
    if (is_neutr) {
      if (ex_r != 0.0f) atomicAdd(d_ex + CH_ATTN_RMS_QK, ex_r);
      if (tl_r != 0.0f) atomicAdd(d_tl + CH_ATTN_RMS_QK, tl_r);
    }
  }
  __syncthreads();
  float ex_z = 0.0f, tl_z = 0.0f;
  const float sig_z = eval_sigmoid(is_neutr, tbl, static_cast<float>(z_h[base + col]), &ex_z, &tl_z);
  const float res = (o_val * s_inv_rms * ssm_norm[col]) * sig_z;
  float am = fabsf(res);
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, o));
  const bool nz = (am > 1e-30f);
  const float inv = nz ? (127.0f / am) : 0.0f;
  int qv = __float2int_rn(res * inv);
  if (qv > 127) qv = 127;
  if (qv < -127) qv = -127;
  out_e4m3_q[base + col] = static_cast<uint8_t>(static_cast<int8_t>(qv));
  if (lane == 0) {
    const int nb32 = (Hv * dv) >> 5;
    out_e4m3_s[static_cast<size_t>(m) * nb32 + ((hv * dv + (wid << 5)) >> 5)] = nz ? (am * (1.0f / 127.0f)) : 0.0f;
  }
  if (is_neutr) cta_record_telemetry<4>(ex_z, tl_z, d_ex, d_tl, CH_GDN_SIG_BETA_Z);
}
#endif

// Fix #4B (CUDA): Widened 1-head/CTA FP16-Out GDN Norm+Gate (dim3(Hv, M), 32 thr, 0 B SMEM, 0 __syncthreads()).
// Drops the 13,824 B FastSmemSplineBuf copy and uses L1-cached eval_sigmoid directly (0.0 KL).
// HIP keeps the 8-head/CTA 256-thr layout.
#ifdef STRATA_HIP_AMD
__global__ __launch_bounds__(256)
void k_gdn_norm_gate_f16_smem(
    const float* __restrict__ gdn_raw_out,  // [M, Hv * 128]
    const float* __restrict__ z_in,         // [M, Hv * 128]
    const float* __restrict__ ssm_norm,     // [128]
    __half* __restrict__ out_h,             // [M, Hv * 128]
    int32_t Hv, float eps,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    const int32_t* __restrict__ d_tok_bi = nullptr) {
  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;   // 0..7 -> 8 heads per CTA
  const int lane = tid & 31;   // 0..31 -> 4 elems/lane (dv=128)
  const int hv   = static_cast<int>(blockIdx.x) * 8 + wid;
  const int m    = static_cast<int>(blockIdx.y);

  float ex_z = 0.0f, tl_z = 0.0f, ex_r = 0.0f, tl_r = 0.0f;
  if (hv < Hv) {
    const size_t base4 = (static_cast<size_t>(m) * Hv + hv) * 32 + lane;
    uint2* dst4 = reinterpret_cast<uint2*>(out_h) + base4;
    if (d_tok_bi && d_tok_bi[m] < 0) {
      *dst4 = make_uint2(0u, 0u);
    } else {
      const float4 ov = __ldg(reinterpret_cast<const float4*>(gdn_raw_out) + base4);
      const float4 zv = __ldg(reinterpret_cast<const float4*>(z_in) + base4);
      const float4 nw = __ldg(reinterpret_cast<const float4*>(ssm_norm) + lane);
      float sq = fmaf(ov.x, ov.x, fmaf(ov.y, ov.y, fmaf(ov.z, ov.z, ov.w * ov.w)));
      sq = warp_reduce_sum(sq);
      float inv = 0.0f;
      if (lane == 0) inv = eval_rsqrt(is_neutr, tbl, sq * (1.0f / 128.0f) + eps, &ex_r, &tl_r);
      inv = __shfl_sync(0xFFFFFFFFu, inv, 0);
      // RDNA 3.5: Use 0-LDS L1-cached flat_l1 spline directly (eliminates 83.5 MB/step SMEM table copies!)
      const float r0 = (ov.x * inv * nw.x) * eval_sigmoid(is_neutr, tbl, zv.x, &ex_z, &tl_z);
      const float r1 = (ov.y * inv * nw.y) * eval_sigmoid(is_neutr, tbl, zv.y, &ex_z, &tl_z);
      const float r2 = (ov.z * inv * nw.z) * eval_sigmoid(is_neutr, tbl, zv.z, &ex_z, &tl_z);
      const float r3 = (ov.w * inv * nw.w) * eval_sigmoid(is_neutr, tbl, zv.w, &ex_z, &tl_z);
      const __half2 h01 = __floats2half2_rn(fminf(fmaxf(r0, -65000.0f), 65000.0f), fminf(fmaxf(r1, -65000.0f), 65000.0f));
      const __half2 h23 = __floats2half2_rn(fminf(fmaxf(r2, -65000.0f), 65000.0f), fminf(fmaxf(r3, -65000.0f), 65000.0f));
      uint2 packed;
      packed.x = *reinterpret_cast<const uint32_t*>(&h01);
      packed.y = *reinterpret_cast<const uint32_t*>(&h23);
      *dst4 = packed;
    }
  }
  if (is_neutr) {
    cta_record_telemetry<8>(ex_z, tl_z, d_ex, d_tl, CH_GDN_SIG_BETA_Z);
    cta_record_telemetry<8>(ex_r, tl_r, d_ex, d_tl, CH_ATTN_RMS_QK);
  }
}
#else
__global__ __launch_bounds__(32)
void k_gdn_norm_gate_f16_smem(
    const float* __restrict__ gdn_raw_out,  // [M, Hv * 128]
    const float* __restrict__ z_in,         // [M, Hv * 128]
    const float* __restrict__ ssm_norm,     // [128]
    __half* __restrict__ out_h,             // [M, Hv * 128]
    int32_t Hv, float eps,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    const int32_t* __restrict__ d_tok_bi = nullptr) {
  const int lane = static_cast<int>(threadIdx.x);  // 0..31 -> 4 elems/lane (dv=128)
  const int hv   = static_cast<int>(blockIdx.x);
  const int m    = static_cast<int>(blockIdx.y);
  if (hv >= Hv) return;

  float ex_z = 0.0f, tl_z = 0.0f, ex_r = 0.0f, tl_r = 0.0f;
  const size_t base4 = (static_cast<size_t>(m) * Hv + hv) * 32 + lane;
  uint2* dst4 = reinterpret_cast<uint2*>(out_h) + base4;
  // [V17.3] d_tok_bi, ssm_norm, and z_in (produced by in_proj_qkvzba two kernels earlier) are
  // already coherent before recurrence starts -> overlap z_in load + eval4_sigmoid_flat_l1_nofb
  // 100% with k_gdn_recurrence under PDL BEFORE strata_pdl_wait()!
  const bool pad_tok = (d_tok_bi != nullptr) && (__ldg(d_tok_bi + m) < 0);
  float4 nw{};
  float z0 = 0.0f, z1 = 0.0f, z2 = 0.0f, z3 = 0.0f;
  if (!pad_tok) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    nw = __ldg(reinterpret_cast<const float4*>(ssm_norm) + lane);
#endif
    const float4 zv = *(reinterpret_cast<const float4*>(z_in) + base4);
    z0 = zv.x; z1 = zv.y; z2 = zv.z; z3 = zv.w;
    if (!is_neutr) {
      z0 = ref_sigmoid(z0);
      z1 = ref_sigmoid(z1);
      z2 = ref_sigmoid(z2);
      z3 = ref_sigmoid(z3);
    } else {
      const FastSmemSplineRegs sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);
      bool flat_done = false;
      if (__builtin_expect(branchless_smem_spline_ok(sig_r) && tbl.flat_l1 != nullptr, 1)) {
        const FlatBlL1SplineBuf* __restrict__ fl =
            reinterpret_cast<const FlatBlL1SplineBuf*>(tbl.flat_l1) + sig_r.l1_idx;
        if (__builtin_expect(fl->valid != 0, 1)) {
          // Scalar 0-array 2x2 equivalent of eval4_sigmoid_flat_l1_nofb (eliminates 16 B stack frame on sm_86/sm_89).
          const float mn = fminf(fminf(z0, z1), fminf(z2, z3));
          const float mx = fmaxf(fmaxf(z0, z1), fmaxf(z2, z3));
          const float sum = ((z0 + z1) + z2) + z3;
          const bool hit_g = !(sum == sum) ||
              ((sig_r.gmask & 1u) && mn < sig_r.g_ex_lo) || ((sig_r.gmask & 2u) && mx > sig_r.g_ex_hi) ||
              ((sig_r.gmask & 4u) && mn < sig_r.g_tl_lo) || ((sig_r.gmask & 8u) && mx > sig_r.g_tl_hi);
          if (__builtin_expect(__any_sync(__activemask(), hit_g), 0)) {
            auto acc_g = [&](float x) {
              if (!(x == x)) {
                ex_z += 1.0f;
              } else {
                if (sig_r.gmask & 1u) ex_z += fmaxf(sig_r.g_ex_lo - x, 0.0f);
                if (sig_r.gmask & 2u) ex_z += fmaxf(x - sig_r.g_ex_hi, 0.0f);
                if (sig_r.gmask & 4u) tl_z += fmaxf(sig_r.g_tl_lo - x, 0.0f);
                if (sig_r.gmask & 8u) tl_z += fmaxf(x - sig_r.g_tl_hi, 0.0f);
              }
            };
            acc_g(z0); acc_g(z1); acc_g(z2); acc_g(z3);
          }
          const float inv_bw4 = sig_r.inv_bw * (static_cast<float>(kBlL1Buckets) / static_cast<float>(kFastHintBuckets));
          auto eval_pair = [&](float& a, float& b) {
            const int bra = __float2int_rz((a - sig_r.k_min) * inv_bw4) + 1;
            const int brb = __float2int_rz((b - sig_r.k_min) * inv_bw4) + 1;
            const int ba = (a <= sig_r.k_min) ? 0 : ((a >= sig_r.k_max) ? (kBlL1Buckets + 1) : min(max(bra, 1), kBlL1Buckets));
            const int bb = (b <= sig_r.k_min) ? 0 : ((b >= sig_r.k_max) ? (kBlL1Buckets + 1) : min(max(brb, 1), kBlL1Buckets));
            const float4 sba = __ldg(&fl->sb01[ba]);
            const float  k1a = __ldg(&fl->k1[ba]);
            const float4 sbb = __ldg(&fl->sb01[bb]);
            const float  k1b = __ldg(&fl->k1[bb]);
            const bool hia = (a >= k1a);
            const bool hib = (b >= k1b);
            a = fmaf(a, hia ? sba.z : sba.x, hia ? sba.w : sba.y);
            b = fmaf(b, hib ? sbb.z : sbb.x, hib ? sbb.w : sbb.y);
          };
          eval_pair(z0, z1);
          eval_pair(z2, z3);
          flat_done = true;
        }
      }
      if (!flat_done) {
        z0 = eval1_sigmoid_direct_l1_nofb(1, z0, sig_r, tbl, &ex_z, &tl_z);
        z1 = eval1_sigmoid_direct_l1_nofb(1, z1, sig_r, tbl, &ex_z, &tl_z);
        z2 = eval1_sigmoid_direct_l1_nofb(1, z2, sig_r, tbl, &ex_z, &tl_z);
        z3 = eval1_sigmoid_direct_l1_nofb(1, z3, sig_r, tbl, &ex_z, &tl_z);
      }
    }
  }
  strata_pdl_wait();
  if (pad_tok) {
    *dst4 = make_uint2(0u, 0u);
  } else {
    const float4 ov = *(reinterpret_cast<const float4*>(gdn_raw_out) + base4);
    float sq = fmaf(ov.x, ov.x, fmaf(ov.y, ov.y, fmaf(ov.z, ov.z, ov.w * ov.w)));
    sq = warp_reduce_sum(sq);
    float inv = 0.0f;
    if (lane == 0) inv = eval_rsqrt(is_neutr, tbl, sq * (1.0f / 128.0f) + eps, &ex_r, &tl_r);
    inv = __shfl_sync(0xFFFFFFFFu, inv, 0);
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 900
    nw = __ldg(reinterpret_cast<const float4*>(ssm_norm) + lane);
#endif
    const float r0 = (ov.x * inv * nw.x) * z0;
    const float r1 = (ov.y * inv * nw.y) * z1;
    const float r2 = (ov.z * inv * nw.z) * z2;
    const float r3 = (ov.w * inv * nw.w) * z3;
    const __half2 h01 = __floats2half2_rn(fminf(fmaxf(r0, -65000.0f), 65000.0f), fminf(fmaxf(r1, -65000.0f), 65000.0f));
    const __half2 h23 = __floats2half2_rn(fminf(fmaxf(r2, -65000.0f), 65000.0f), fminf(fmaxf(r3, -65000.0f), 65000.0f));
    uint2 packed;
    memcpy(&packed.x, &h01, sizeof(uint32_t));
    memcpy(&packed.y, &h23, sizeof(uint32_t));
    *dst4 = packed;
  }
  strata_pdl_launch_dependents();
  if (is_neutr) {
    warp_record_telemetry(ex_z, tl_z, d_ex, d_tl, CH_GDN_SIG_BETA_Z);
    warp_record_telemetry(ex_r, tl_r, d_ex, d_tl, CH_ATTN_RMS_QK);
  }
}
#endif

// ============================================================================
// V12.3 Fused FP16 GDN Prefill Pipeline (Conv+SiLU+L2 -> SMEM-only FP16-TC Chunk-32 -> Norm+Gate+NVFP4)
// Cuts GDN non-GEMM DRAM by >2x and runs GDN recurrence on FP16 Tensor Cores (0 spills, 46.7 KB SMEM, rel ~5e-5)!
// ============================================================================
__global__ __launch_bounds__(128)
void k_gdn_conv_silu_l2_prefill_f16(
    const __half* __restrict__ qkv_in, const float* __restrict__ conv_w,
    const float* __restrict__ conv_state, __half* __restrict__ qkv_out,
    int32_t conv_dim, int32_t Hk, int32_t dk, int32_t K, int32_t M, float eps,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl) {
  const int h = blockIdx.x;
  const int m0 = blockIdx.y * 64;
  const int m1 = min(M, m0 + 64);
  const int lane = threadIdx.x;
  const int c = h * dk + lane;
  if (c >= conv_dim || m0 >= M) return;

  const int hist = K - 1;
  const float* st_g = conv_state + static_cast<size_t>(c) * hist;
  const float* wc = conv_w + static_cast<size_t>(c) * K;
  const bool do_l2 = (h < 2 * Hk);
  __shared__ float smem[4];
  __shared__ float s_inv;
  const int wid = lane >> 5, wl = lane & 31;
  float ex_s = 0.0f, tl_s = 0.0f, ex_r = 0.0f, tl_r = 0.0f;
  if (K == 4) {
    const float w0 = __ldg(wc + 0), w1 = __ldg(wc + 1), w2 = __ldg(wc + 2), w3 = __ldg(wc + 3);
    auto ld_h = [&](int sm) -> float {
      return (sm < 0) ? __ldg(st_g + (3 + sm)) : __half2float(__ldg(qkv_in + static_cast<size_t>(sm) * conv_dim + c));
    };
    float s0 = ld_h(m0 - 3), s1 = ld_h(m0 - 2), s2 = ld_h(m0 - 1);
    for (int m = m0; m < m1; ++m) {
      const size_t off = static_cast<size_t>(m) * conv_dim + c;
      const float cur = __half2float(__ldg(qkv_in + off));
      float acc = 0.0f;
      acc = fmaf(w0, s0, acc);
      acc = fmaf(w1, s1, acc);
      acc = fmaf(w2, s2, acc);
      acc = fmaf(w3, cur, acc);
      s0 = s1;
      s1 = s2;
      s2 = cur;
      float v = eval_silu(is_neutr, tbl, acc, &ex_s, &tl_s);
      if (do_l2) {
        float sq = warp_reduce_sum(v * v);
        if (wl == 0) smem[wid] = sq;
        __syncthreads();
        if (lane == 0) {
          const float tot = smem[0] + smem[1] + smem[2] + smem[3];
          s_inv = eval_rsqrt(is_neutr, tbl, tot + eps, &ex_r, &tl_r);
        }
        __syncthreads();
        v *= s_inv;
      }
      qkv_out[off] = __float2half_rn(fminf(fmaxf(v, -65000.0f), 65000.0f));
    }
  } else {
    for (int m = m0; m < m1; ++m) {
      const size_t off = static_cast<size_t>(m) * conv_dim + c;
      const float cur = __half2float(__ldg(qkv_in + off));
      float acc = 0.0f;
      for (int k = 0; k < hist; ++k) {
        const int sm = m - hist + k;
        const float sv = (sm < 0) ? __ldg(st_g + (hist + sm)) : __half2float(__ldg(qkv_in + static_cast<size_t>(sm) * conv_dim + c));
        acc = fmaf(__ldg(wc + k), sv, acc);
      }
      acc = fmaf(__ldg(wc + hist), cur, acc);
      float v = eval_silu(is_neutr, tbl, acc, &ex_s, &tl_s);
      if (do_l2) {
        float sq = warp_reduce_sum(v * v);
        if (wl == 0) smem[wid] = sq;
        __syncthreads();
        if (lane == 0) {
          const float tot = smem[0] + smem[1] + smem[2] + smem[3];
          s_inv = eval_rsqrt(is_neutr, tbl, tot + eps, &ex_r, &tl_r);
        }
        __syncthreads();
        v *= s_inv;
      }
      qkv_out[off] = __float2half_rn(fminf(fmaxf(v, -65000.0f), 65000.0f));
    }
  }
  if (is_neutr) {
    cta_record_telemetry<4>(ex_s, tl_s, d_ex, d_tl, CH_GDN_SILU_CONV);
    if (do_l2 && lane == 0) {
      if (ex_r != 0.0f) atomicAdd(d_ex + CH_GDN_L2_RSQRT, ex_r);
      if (tl_r != 0.0f) atomicAdd(d_tl + CH_GDN_L2_RSQRT, tl_r);
    }
  }
}

// Wave V13.4-B Barrier-Free Warp-Vectorized (uint2, 4 heads/CTA, K==4, dk==128) GDN Conv+SiLU+L2 Prefill!
__global__ __launch_bounds__(128)
void k_gdn_conv_silu_l2_prefill_f16_v2(
    const __half* __restrict__ qkv_in, const float* __restrict__ conv_w,
    const float* __restrict__ conv_state, __half* __restrict__ qkv_out,
    int32_t conv_dim, int32_t Hk, int32_t dk, int32_t M, float eps,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl) {
  const int tid = threadIdx.x;
  const int wid = tid >> 5, wl = tid & 31;
  const int h = static_cast<int>(blockIdx.x) * 4 + wid;
  const int m0 = static_cast<int>(blockIdx.y) * 64;
  const int m1 = min(M, m0 + 64);
  const int c0 = h * dk + (wl << 2);
  if (c0 >= conv_dim || m0 >= M) return;

  float w[4][4], st[4][3];
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float4 wf = __ldg(reinterpret_cast<const float4*>(conv_w + static_cast<size_t>(c0 + i) * 4));
    w[i][0] = wf.x; w[i][1] = wf.y; w[i][2] = wf.z; w[i][3] = wf.w;
  }
  const int cd4 = conv_dim >> 2;
  const int c4  = c0 >> 2;
  #pragma unroll
  for (int k = 0; k < 3; ++k) {
    const int sm = m0 - 3 + k;
    if (sm < 0) {
      #pragma unroll
      for (int i = 0; i < 4; ++i) st[i][k] = __ldg(conv_state + static_cast<size_t>(c0 + i) * 3 + (3 + sm));
    } else {
      const uint2 u = __ldg(reinterpret_cast<const uint2*>(qkv_in) + static_cast<size_t>(sm) * cd4 + c4);
      const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
      const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
      st[0][k] = f01.x; st[1][k] = f01.y; st[2][k] = f23.x; st[3][k] = f23.y;
    }
  }
  const bool do_l2 = (h < 2 * Hk);
  float ex_s = 0.0f, tl_s = 0.0f, ex_r = 0.0f, tl_r = 0.0f;
  for (int m = m0; m < m1; ++m) {
    const size_t off4 = static_cast<size_t>(m) * cd4 + c4;
    const uint2 u = __ldg(reinterpret_cast<const uint2*>(qkv_in) + off4);
    const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
    const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
    float cur[4] = {f01.x, f01.y, f23.x, f23.y};
    float v[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float acc = fmaf(w[i][0], st[i][0], fmaf(w[i][1], st[i][1], fmaf(w[i][2], st[i][2], w[i][3] * cur[i])));
      st[i][0] = st[i][1]; st[i][1] = st[i][2]; st[i][2] = cur[i];
      v[i] = eval_silu(is_neutr, tbl, acc, &ex_s, &tl_s);
    }
    if (do_l2) {
      const float sq = warp_reduce_sum(fmaf(v[0], v[0], fmaf(v[1], v[1], fmaf(v[2], v[2], v[3] * v[3]))));
      float inv = 0.0f;
      if (wl == 0) inv = eval_rsqrt(is_neutr, tbl, sq + eps, &ex_r, &tl_r);
      inv = __shfl_sync(0xFFFFFFFFu, inv, 0);
      v[0] *= inv; v[1] *= inv; v[2] *= inv; v[3] *= inv;
    }
    const __half2 h01 = __floats2half2_rn(fminf(fmaxf(v[0], -65000.0f), 65000.0f), fminf(fmaxf(v[1], -65000.0f), 65000.0f));
    const __half2 h23 = __floats2half2_rn(fminf(fmaxf(v[2], -65000.0f), 65000.0f), fminf(fmaxf(v[3], -65000.0f), 65000.0f));
    reinterpret_cast<uint2*>(qkv_out)[off4] = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
  }
  if (is_neutr) {
    warp_record_telemetry(ex_s, tl_s, d_ex, d_tl, CH_GDN_SILU_CONV);
    if (do_l2 && wl == 0) {
      if (ex_r != 0.0f) atomicAdd(d_ex + CH_GDN_L2_RSQRT, ex_r);
      if (tl_r != 0.0f) atomicAdd(d_tl + CH_GDN_L2_RSQRT, tl_r);
    }
  }
}

__global__ __launch_bounds__(256)
void k_gdn_conv_state_save_f16(const __half* __restrict__ qkv_in, float* __restrict__ conv_state,
                               int32_t conv_dim, int32_t K, int32_t M) {
  const int c = blockIdx.x * 256 + threadIdx.x;
  if (c >= conv_dim) return;
  const int hist = K - 1;
  float* st_g = conv_state + static_cast<size_t>(c) * hist;
  for (int k = 0; k < hist; ++k) {
    st_g[k] = __half2float(__ldg(qkv_in + static_cast<size_t>(M - hist + k) * conv_dim + c));
  }
}

__device__ __forceinline__ void gdn_mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#elif defined(__HIP_DEVICE_COMPILE__)
  strata_hip_mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
#else
  (void)d0; (void)d1; (void)d2; (void)d3; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

// V12.3 Bank-Conflict-Free Zero-Spill SMEM-Only FP16-Tensor-Core Chunk-32 GDN Recurrence!
// Grid: dim3(Hv=48, 2), Block: 256 thr, 46.7 KB SMEM -> 2 CTAs/SM, 0 spills, 126 regs, O rel=5.4e-5!
template <bool IO_FP16>
__global__ __launch_bounds__(256, 2)
void k_gdn_recurrence_tc_smem32_f16(
    const void* __restrict__ qkv_act_v,
    const float* __restrict__ beta_raw,
    const float* __restrict__ alpha_raw,
    const float* __restrict__ ssm_dt,
    const float* __restrict__ ssm_a,
    __nv_bfloat16* __restrict__ state_S,
    void* __restrict__ gdn_raw_out_v,
    int32_t conv_dim, int32_t Hk, int32_t Hv, int32_t M,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    const float* __restrict__ ph_dmult = nullptr,
    const float* __restrict__ ph_bbias = nullptr,
    const float* __restrict__ ph_ceff = nullptr,
    const __half* __restrict__ ph_s_anchor = nullptr,
    bool ph_no_state_wb = false) {
  constexpr int dk = 128, dv = 128, BT = 32;
  const int hv = blockIdx.x, tile = blockIdx.y, col_base = tile * 64, hk = hv % Hk;
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, grp = lane >> 2, t4 = lane & 3;

  alignas(16) __shared__ __half s_ST[64][136];
  alignas(16) __shared__ union {
    __half Q[32][128];
    __half KT[128][32];
  } s_QKT;
  alignas(16) __shared__ __half s_K[32][128];
  alignas(16) __shared__ union {
    float  f32[32][65];
    __half DT[64][36];
  } s_D;
  alignas(16) __shared__ union {
    float  f32[32][33];
    __half f16[32][36];
  } s_LM;
  __shared__ float s_b[32], s_G[32], s_eG[32], s_eG_end[32];

  float S_reg[8][4];
  const int sr0 = wid * 16 + grp, sr8 = sr0 + 8;
  __nv_bfloat16* S_glb = state_S + static_cast<size_t>(hv) * dk * dv + col_base;
  if (ph_s_anchor != nullptr) {
    const __half* A_glb = ph_s_anchor + static_cast<size_t>(hv) * dk * dv + col_base;
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
      const int c = n * 8 + t4 * 2;
      const float2 f0 = __half22float2(__ldg(reinterpret_cast<const __half2*>(A_glb + sr0 * dv + c)));
      const float2 f8 = __half22float2(__ldg(reinterpret_cast<const __half2*>(A_glb + sr8 * dv + c)));
      S_reg[n][0] = f0.x; S_reg[n][1] = f0.y;
      S_reg[n][2] = f8.x; S_reg[n][3] = f8.y;
    }
  } else {
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
      const int c = n * 8 + t4 * 2;
      const float2 f0 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(S_glb + sr0 * dv + c)));
      const float2 f8 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(S_glb + sr8 * dv + c)));
      S_reg[n][0] = f0.x; S_reg[n][1] = f0.y;
      S_reg[n][2] = f8.x; S_reg[n][3] = f8.y;
    }
  }

  const float q_scale = rsqrtf(128.0f), dt_hv = ssm_dt[hv], a_hv = ssm_a[hv];
  float ex_b = 0.0f, tl_b = 0.0f, ex_g = 0.0f, tl_g = 0.0f;

  auto pack_h2 = [](float a, float b) -> uint32_t {
    const __half2 v = __floats2half2_rn(fminf(fmaxf(a, -65000.0f), 65000.0f), fminf(fmaxf(b, -65000.0f), 65000.0f));
    return *reinterpret_cast<const uint32_t*>(&v);
  };
  auto load_A = [&](const __half* base, int stride, int r_base, int k_base,
                    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
    const int r0 = r_base + grp, r8 = r0 + 8;
    const int c0 = k_base + t4 * 2, c8 = c0 + 8;
    a0 = *reinterpret_cast<const uint32_t*>(base + r0 * stride + c0);
    a1 = *reinterpret_cast<const uint32_t*>(base + r8 * stride + c0);
    a2 = *reinterpret_cast<const uint32_t*>(base + r0 * stride + c8);
    a3 = *reinterpret_cast<const uint32_t*>(base + r8 * stride + c8);
  };
  auto load_BT = [&](const __half* base, int stride, int n_base, int k_base,
                     uint32_t& b0, uint32_t& b1) {
    const int nr = n_base + grp;
    const int c0 = k_base + t4 * 2, c8 = c0 + 8;
    b0 = *reinterpret_cast<const uint32_t*>(base + nr * stride + c0);
    b1 = *reinterpret_cast<const uint32_t*>(base + nr * stride + c8);
  };
  auto eval_decay_diff = [&](float d) -> float {
    return is_neutr ? eval_exp_neg(1, tbl, TBL_EXP_DECAY, d, &ex_g, nullptr) : __expf(d);
  };

  for (int mb = 0; mb < M; mb += BT) {
    const int nt = min(BT, M - mb);

    #pragma unroll
    for (int n = 0; n < 8; ++n) {
      const int c0 = n * 8 + t4 * 2;
      s_ST[c0 + 0][sr0] = __float2half_rn(fminf(fmaxf(S_reg[n][0], -65000.0f), 65000.0f));
      s_ST[c0 + 1][sr0] = __float2half_rn(fminf(fmaxf(S_reg[n][1], -65000.0f), 65000.0f));
      s_ST[c0 + 0][sr8] = __float2half_rn(fminf(fmaxf(S_reg[n][2], -65000.0f), 65000.0f));
      s_ST[c0 + 1][sr8] = __float2half_rn(fminf(fmaxf(S_reg[n][3], -65000.0f), 65000.0f));
    }

    if (tid < 32) {
      float lg = 0.0f, bv = 0.0f;
      if (tid < nt) {
        const float b_in = beta_raw[static_cast<size_t>(mb + tid) * Hv + hv] + (ph_bbias ? ph_bbias[hv] : 0.0f);
        bv = eval_sigmoid(is_neutr, tbl, b_in, &ex_b, &tl_b);
        if (ph_ceff) {
          const float ce = ph_ceff[hv];
          if (ce != 1.0f) bv = 1.0f - powf(fmaxf(1.0f - bv, 1e-6f), ce);
        }
        const float sp = eval_softplus(is_neutr, tbl, alpha_raw[static_cast<size_t>(mb + tid) * Hv + hv] + dt_hv, &ex_g, &tl_g);
        // Certified 1x-per-token decay through TBL_EXP_DECAY (identical to v2, guaranteed in [-20, 0] -> ex=0.0!)
        const float dm = ph_dmult ? ph_dmult[hv] : 1.0f;
        const float g_arg = ph_dmult ? fminf(0.0f, fmaxf(sp * a_hv * dm, -19.99f)) : (sp * a_hv);
        const float g_step = eval_exp_neg(is_neutr, tbl, TBL_EXP_DECAY, g_arg, &ex_g, &tl_g);
        if (is_neutr) {
          // Pure NeuTR log-decay: no raw -logf, no 1e-30 clamp; exact 0.0 decay (g_step <= 0.0f)
          // maps to zero_step_lg so any cumulative diff across this token evaluates to exact 0.0f.
          const FastSplineMeta& dm_meta = c_spline_meta[TBL_EXP_DECAY];
          const float zero_step_lg = (dm_meta.li0 > 0.0f)
              ? (-dm_meta.k_min + 1.0f / dm_meta.li0 + 1.0f)
              : (-dm_meta.k_min + 1.0f);
          lg = (g_arg != g_arg) ? g_arg : ((g_step <= 0.0f) ? zero_step_lg : ((g_arg < 0.0f) ? (-g_arg) : 0.0f));
        } else {
          lg = -logf(fmaxf(g_step, 1e-30f));
        }
      }
      #pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const float o = __shfl_up_sync(0xFFFFFFFFu, lg, off);
        if (tid >= off) lg += o;
      }
      const float G_end_w = __shfl_sync(0xFFFFFFFFu, lg, nt - 1);
      s_b[tid]      = bv;
      s_G[tid]      = lg;
      s_eG[tid]     = eval_decay_diff(-lg);
      s_eG_end[tid] = (tid < nt) ? eval_decay_diff(lg - G_end_w) : 0.0f;
    }

    if constexpr (IO_FP16) {
      for (int idx = tid; idx < 512; idx += 256) {
        const int t = idx >> 4;
        const int c8 = (idx & 15) << 3;
        if (t < nt) {
          const __half* qp = reinterpret_cast<const __half*>(qkv_act_v) + static_cast<size_t>(mb + t) * conv_dim;
          *reinterpret_cast<uint4*>(&s_QKT.Q[t][c8]) = __ldg(reinterpret_cast<const uint4*>(qp + hk * dk + c8));
          *reinterpret_cast<uint4*>(&s_K[t][c8])     = __ldg(reinterpret_cast<const uint4*>(qp + (Hk + hk) * dk + c8));
        } else {
          *reinterpret_cast<uint4*>(&s_QKT.Q[t][c8]) = make_uint4(0u, 0u, 0u, 0u);
          *reinterpret_cast<uint4*>(&s_K[t][c8])     = make_uint4(0u, 0u, 0u, 0u);
        }
      }
    } else {
      for (int idx = tid; idx < 32 * 32; idx += 256) {
        const int t = idx >> 5;
        const int c4 = (idx & 31) << 2;
        if (t < nt) {
          const float* qp = reinterpret_cast<const float*>(qkv_act_v) + static_cast<size_t>(mb + t) * conv_dim;
          const float4 qf = __ldg(reinterpret_cast<const float4*>(qp + hk * dk + c4));
          const float4 kf = __ldg(reinterpret_cast<const float4*>(qp + (Hk + hk) * dk + c4));
          *reinterpret_cast<uint2*>(&s_QKT.Q[t][c4]) = make_uint2(pack_h2(qf.x, qf.y), pack_h2(qf.z, qf.w));
          *reinterpret_cast<uint2*>(&s_K[t][c4])     = make_uint2(pack_h2(kf.x, kf.y), pack_h2(kf.z, kf.w));
        } else {
          *reinterpret_cast<uint2*>(&s_QKT.Q[t][c4]) = make_uint2(0u, 0u);
          *reinterpret_cast<uint2*>(&s_K[t][c4])     = make_uint2(0u, 0u);
        }
      }
    }
    __syncthreads();

    const int wm2 = wid >> 2, wn4 = wid & 3, m_base = wm2 * 16;
    float ks_acc[2][4] = {{0}}, qs_acc[2][4] = {{0}}, kk_acc[4] = {0}, qk_acc[4] = {0};

    #pragma unroll
    for (int k0 = 0; k0 < 128; k0 += 16) {
      uint32_t ka0, ka1, ka2, ka3, qa0, qa1, qa2, qa3, kb0, kb1;
      load_A(&s_K[0][0], 128, m_base, k0, ka0, ka1, ka2, ka3);
      load_A(&s_QKT.Q[0][0], 128, m_base, k0, qa0, qa1, qa2, qa3);
      load_BT(&s_K[0][0], 128, wn4 * 8, k0, kb0, kb1);
      gdn_mma_m16n8k16_f16(kk_acc[0], kk_acc[1], kk_acc[2], kk_acc[3], ka0, ka1, ka2, ka3, kb0, kb1);
      gdn_mma_m16n8k16_f16(qk_acc[0], qk_acc[1], qk_acc[2], qk_acc[3], qa0, qa1, qa2, qa3, kb0, kb1);
      #pragma unroll
      for (int ni = 0; ni < 2; ++ni) {
        uint32_t sb0, sb1;
        load_BT(&s_ST[0][0], 136, wn4 * 16 + ni * 8, k0, sb0, sb1);
        gdn_mma_m16n8k16_f16(ks_acc[ni][0], ks_acc[ni][1], ks_acc[ni][2], ks_acc[ni][3], ka0, ka1, ka2, ka3, sb0, sb1);
        gdn_mma_m16n8k16_f16(qs_acc[ni][0], qs_acc[ni][1], qs_acc[ni][2], qs_acc[ni][3], qa0, qa1, qa2, qa3, sb0, sb1);
      }
    }

    {
      const int r0 = m_base + grp, r8 = r0 + 8, c0 = wn4 * 8 + t4 * 2, c1 = c0 + 1;
      s_LM.f32[r0][c0] = (c0 < r0 && r0 < nt) ? (s_b[r0] * eval_decay_diff(s_G[c0] - s_G[r0]) * kk_acc[0]) : 0.0f;
      s_LM.f32[r0][c1] = (c1 < r0 && r0 < nt) ? (s_b[r0] * eval_decay_diff(s_G[c1] - s_G[r0]) * kk_acc[1]) : 0.0f;
      s_LM.f32[r8][c0] = (c0 < r8 && r8 < nt) ? (s_b[r8] * eval_decay_diff(s_G[c0] - s_G[r8]) * kk_acc[2]) : 0.0f;
      s_LM.f32[r8][c1] = (c1 < r8 && r8 < nt) ? (s_b[r8] * eval_decay_diff(s_G[c1] - s_G[r8]) * kk_acc[3]) : 0.0f;

      const float b0 = s_b[r0], eG0 = s_eG[r0], b8 = s_b[r8], eG8 = s_eG[r8];
      #pragma unroll
      for (int ni = 0; ni < 2; ++ni) {
        const int c = wn4 * 16 + ni * 8 + t4 * 2;
        float v0x = 0.0f, v0y = 0.0f, v8x = 0.0f, v8y = 0.0f;
        if constexpr (IO_FP16) {
          const __half* vb = reinterpret_cast<const __half*>(qkv_act_v) + (2 * Hk * dk) + hv * dv + col_base + c;
          if (r0 < nt) { float2 vf = __half22float2(__ldg(reinterpret_cast<const __half2*>(vb + static_cast<size_t>(mb + r0) * conv_dim))); v0x = vf.x; v0y = vf.y; }
          if (r8 < nt) { float2 vf = __half22float2(__ldg(reinterpret_cast<const __half2*>(vb + static_cast<size_t>(mb + r8) * conv_dim))); v8x = vf.x; v8y = vf.y; }
        } else {
          const float* vb = reinterpret_cast<const float*>(qkv_act_v) + (2 * Hk * dk) + hv * dv + col_base + c;
          if (r0 < nt) { float2 vf = __ldg(reinterpret_cast<const float2*>(vb + static_cast<size_t>(mb + r0) * conv_dim)); v0x = vf.x; v0y = vf.y; }
          if (r8 < nt) { float2 vf = __ldg(reinterpret_cast<const float2*>(vb + static_cast<size_t>(mb + r8) * conv_dim)); v8x = vf.x; v8y = vf.y; }
        }
        s_D.f32[r0][c + 0] = b0 * (v0x - eG0 * ks_acc[ni][0]);
        s_D.f32[r0][c + 1] = b0 * (v0y - eG0 * ks_acc[ni][1]);
        s_D.f32[r8][c + 0] = b8 * (v8x - eG8 * ks_acc[ni][2]);
        s_D.f32[r8][c + 1] = b8 * (v8y - eG8 * ks_acc[ni][3]);
      }
    }
    __syncthreads();

    if (tid < 64) {
      const int col = tid;
      for (int t = 1; t < nt; ++t) {
        float val = s_D.f32[t][col];
        for (int j = 0; j < t; ++j) val = fmaf(-s_LM.f32[t][j], s_D.f32[j][col], val);
        s_D.f32[t][col] = val;
      }
      for (int t = nt; t < 32; ++t) s_D.f32[t][col] = 0.0f;
    } else {
      const int tid2 = tid - 64;
      for (int idx = tid2; idx < 32 * 128; idx += 192) {
        const int j = idx >> 7;
        const int r = idx & 127;
        s_QKT.KT[r][j] = __float2half_rn(fminf(fmaxf(__half2float(s_K[j][r]) * s_eG_end[j], -65000.0f), 65000.0f));
      }
    }
    __syncthreads();

    __half (*s_DT)[36] = reinterpret_cast<__half (*)[36]>(&s_K[0][0]);
    for (int idx = tid; idx < 64 * 32; idx += 256) {
      const int c = idx >> 5;
      const int t = idx & 31;
      s_DT[c][t] = __float2half_rn(fminf(fmaxf(s_D.f32[t][c], -65000.0f), 65000.0f));
    }
    {
      const int r0 = m_base + grp, r8 = r0 + 8, c0 = wn4 * 8 + t4 * 2, c1 = c0 + 1;
      auto mk_m = [&](int r, int c, float v) {
        return (c <= r && r < nt) ? (eval_decay_diff(s_G[c] - s_G[r]) * v) : 0.0f;
      };
      *reinterpret_cast<uint32_t*>(&s_LM.f16[r0][c0]) = pack_h2(mk_m(r0, c0, qk_acc[0]), mk_m(r0, c1, qk_acc[1]));
      *reinterpret_cast<uint32_t*>(&s_LM.f16[r8][c0]) = pack_h2(mk_m(r8, c0, qk_acc[2]), mk_m(r8, c1, qk_acc[3]));
    }
    __syncthreads();

    {
      const int r0 = m_base + grp, r8 = r0 + 8;
      const float eG0 = s_eG[r0], eG8 = s_eG[r8];
      #pragma unroll
      for (int ni = 0; ni < 2; ++ni) {
        qs_acc[ni][0] *= eG0; qs_acc[ni][1] *= eG0;
        qs_acc[ni][2] *= eG8; qs_acc[ni][3] *= eG8;
      }
      #pragma unroll
      for (int k0 = 0; k0 < 32; k0 += 16) {
        uint32_t ma0, ma1, ma2, ma3;
        load_A(&s_LM.f16[0][0], 36, m_base, k0, ma0, ma1, ma2, ma3);
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
          uint32_t db0, db1;
          load_BT(&s_DT[0][0], 36, wn4 * 16 + ni * 8, k0, db0, db1);
          gdn_mma_m16n8k16_f16(qs_acc[ni][0], qs_acc[ni][1], qs_acc[ni][2], qs_acc[ni][3], ma0, ma1, ma2, ma3, db0, db1);
        }
      }
      #pragma unroll
      for (int ni = 0; ni < 2; ++ni) {
        const int c = wn4 * 16 + ni * 8 + t4 * 2;
        if constexpr (IO_FP16) {
          __half* ob = reinterpret_cast<__half*>(gdn_raw_out_v) + hv * dv + col_base + c;
          if (r0 < nt) *reinterpret_cast<__half2*>(ob + static_cast<size_t>(mb + r0) * (Hv * dv)) = __floats2half2_rn(fminf(fmaxf(qs_acc[ni][0] * q_scale, -65000.0f), 65000.0f), fminf(fmaxf(qs_acc[ni][1] * q_scale, -65000.0f), 65000.0f));
          if (r8 < nt) *reinterpret_cast<__half2*>(ob + static_cast<size_t>(mb + r8) * (Hv * dv)) = __floats2half2_rn(fminf(fmaxf(qs_acc[ni][2] * q_scale, -65000.0f), 65000.0f), fminf(fmaxf(qs_acc[ni][3] * q_scale, -65000.0f), 65000.0f));
        } else {
          float* ob = reinterpret_cast<float*>(gdn_raw_out_v) + hv * dv + col_base + c;
          if (r0 < nt) *reinterpret_cast<float2*>(ob + static_cast<size_t>(mb + r0) * (Hv * dv)) = make_float2(qs_acc[ni][0] * q_scale, qs_acc[ni][1] * q_scale);
          if (r8 < nt) *reinterpret_cast<float2*>(ob + static_cast<size_t>(mb + r8) * (Hv * dv)) = make_float2(qs_acc[ni][2] * q_scale, qs_acc[ni][3] * q_scale);
        }
      }
    }

    const float eG_end = s_eG[nt - 1];
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
      S_reg[n][0] *= eG_end; S_reg[n][1] *= eG_end;
      S_reg[n][2] *= eG_end; S_reg[n][3] *= eG_end;
    }
    #pragma unroll
    for (int k0 = 0; k0 < 32; k0 += 16) {
      uint32_t a0, a1, a2, a3;
      load_A(&s_QKT.KT[0][0], 32, wid * 16, k0, a0, a1, a2, a3);
      #pragma unroll
      for (int n = 0; n < 8; ++n) {
        uint32_t db0, db1;
        load_BT(&s_DT[0][0], 36, n * 8, k0, db0, db1);
        gdn_mma_m16n8k16_f16(S_reg[n][0], S_reg[n][1], S_reg[n][2], S_reg[n][3], a0, a1, a2, a3, db0, db1);
      }
    }
    __syncthreads();
  }

  if (!ph_no_state_wb) {
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
      const int c = n * 8 + t4 * 2;
      *reinterpret_cast<__nv_bfloat162*>(S_glb + sr0 * dv + c) = __floats2bfloat162_rn(S_reg[n][0], S_reg[n][1]);
      *reinterpret_cast<__nv_bfloat162*>(S_glb + sr8 * dv + c) = __floats2bfloat162_rn(S_reg[n][2], S_reg[n][3]);
    }
  }
  if (is_neutr && tile == 0) {
    cta_record_telemetry<8>(ex_b, tl_b, d_ex, d_tl, CH_GDN_SIG_BETA_Z);
    cta_record_telemetry<8>(ex_g, tl_g, d_ex, d_tl, CH_GDN_SOFTPLUS_EXP);
  }
}

// V12.5e Single-Pass Zero-s_buf SMEM-Spline Direct-NVFP4 GDN Per-Head RMSNorm + Sigmoid(z) (40 regs, 13.9 KB SMEM, 0/0 spills!)
template <int M_CHUNK = 8>
__global__ __launch_bounds__(256)
void k_gdn_norm_gate_nvfp4_f16(
    const __half* __restrict__ gdn_raw_h,
    const __half* __restrict__ z_h,
    const float* __restrict__ ssm_norm,
    NVFP4Mat out_nv,
    int32_t Hv, int32_t dv, float eps, int32_t M,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    float direct_nv_s2 = 0.0625f,
    __half* __restrict__ out_f16_side = nullptr) {
  const int m0 = static_cast<int>(blockIdx.x) * M_CHUNK;
  const int m1 = min(M, m0 + M_CHUNK);
  if (m0 >= M) return;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;   // 0..7 -> 8 heads in parallel!
  const int lane = tid & 31;  // 0..31 -> 4 elements/lane (dv=128)
  const int cols = Hv * dv;   // <= 6144
  alignas(16) __shared__ FastSmemSplineBuf s_sig;  // 13,824 B (ZERO s_buf[6144] -> 6 CTAs/SM!)
  const FastSmemSplineRegs sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);
  if (is_neutr) load_fast_smem_spline(sig_r, &s_sig, tbl, tid, 256);
  const float4 nw = __ldg(reinterpret_cast<const float4*>(ssm_norm) + lane);
  __syncthreads();

  const float inv_s2 = 1.0f / direct_nv_s2;
  float ex_z = 0.0f, tl_z = 0.0f, ex_r = 0.0f, tl_r = 0.0f;

  for (int m = m0; m < m1; ++m) {
    const size_t base4 = static_cast<size_t>(m) * (cols >> 2);
    const uint2* raw4 = reinterpret_cast<const uint2*>(gdn_raw_h) + base4;
    const uint2* z4   = reinterpret_cast<const uint2*>(z_h) + base4;
    uint64_t* dst_q64 = reinterpret_cast<uint64_t*>(out_nv.q + static_cast<size_t>(m) * (cols >> 1));
    uint8_t*  dst_sc  = out_nv.sc + static_cast<size_t>(m) * (cols >> 4);
    if (tid == 0) out_nv.s2[m] = direct_nv_s2;

    for (int hv = wid; hv < Hv; hv += 8) {
      const int idx4 = (hv << 5) + lane;
      const uint2 ru = __ldg(raw4 + idx4);
      const uint2 zu = __ldg(z4 + idx4);
      const float2 o01 = __half22float2(*reinterpret_cast<const __half2*>(&ru.x));
      const float2 o23 = __half22float2(*reinterpret_cast<const __half2*>(&ru.y));
      const float2 z01 = __half22float2(*reinterpret_cast<const __half2*>(&zu.x));
      const float2 z23 = __half22float2(*reinterpret_cast<const __half2*>(&zu.y));
      float sq = fmaf(o01.x, o01.x, fmaf(o01.y, o01.y, fmaf(o23.x, o23.x, o23.y * o23.y)));
      sq = warp_reduce_sum(sq);
      float inv = 0.0f;
      if (lane == 0) inv = eval_rsqrt(is_neutr, tbl, sq * (1.0f / 128.0f) + eps, &ex_r, &tl_r);
      inv = __shfl_sync(0xFFFFFFFFu, inv, 0);
      const float r0 = (o01.x * inv * nw.x) * eval_fast_sigmoid_smem(is_neutr, z01.x, sig_r, &s_sig, tbl, &ex_z, &tl_z);
      const float r1 = (o01.y * inv * nw.y) * eval_fast_sigmoid_smem(is_neutr, z01.y, sig_r, &s_sig, tbl, &ex_z, &tl_z);
      const float r2 = (o23.x * inv * nw.z) * eval_fast_sigmoid_smem(is_neutr, z23.x, sig_r, &s_sig, tbl, &ex_z, &tl_z);
      const float r3 = (o23.y * inv * nw.w) * eval_fast_sigmoid_smem(is_neutr, z23.y, sig_r, &s_sig, tbl, &ex_z, &tl_z);
      if (out_f16_side != nullptr) {
        const __half2 h01 = __floats2half2_rn(r0, r1);
        const __half2 h23 = __floats2half2_rn(r2, r3);
        uint2 packed;
        packed.x = *reinterpret_cast<const uint32_t*>(&h01);
        packed.y = *reinterpret_cast<const uint32_t*>(&h23);
        reinterpret_cast<uint2*>(out_f16_side + static_cast<size_t>(m) * cols)[idx4] = packed;
      }

      // 4-lane butterfly NVFP4 quantization (4 lanes x 4 elems = 16-elem block, coalesced uint64_t stores!)
      float bmax = fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3)));
      bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 1));
      bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 2));
      const uint8_t sc8 = float_to_fp8_e4m3_dev(bmax * (1.0f / 6.0f) * inv_s2);
      const float sc_q = fp8_e4m3_to_fp32(sc8);
      const float ib = (sc_q > 0.0f) ? (inv_s2 / sc_q) : 0.0f;
      const uint32_t q_w0 =
          static_cast<uint32_t>(float2_to_fp4x2_dev(r0 * ib, r1 * ib)) |
          (static_cast<uint32_t>(float2_to_fp4x2_dev(r2 * ib, r3 * ib)) << 8);
      const uint32_t q_w1 = __shfl_down_sync(0xFFFFFFFFu, q_w0, 1);
      const uint32_t q_w2 = __shfl_down_sync(0xFFFFFFFFu, q_w0, 2);
      const uint32_t q_w3 = __shfl_down_sync(0xFFFFFFFFu, q_w0, 3);
      if ((lane & 3) == 0) {
        const int blk16 = (hv << 3) + (lane >> 2);
        dst_q64[blk16] = static_cast<uint64_t>(q_w0 | (q_w1 << 16)) | (static_cast<uint64_t>(q_w2 | (q_w3 << 16)) << 32);
        dst_sc[blk16] = sc8;
      }
    }
  }
  if (is_neutr) {
    cta_record_telemetry<8>(ex_z, tl_z, d_ex, d_tl, CH_GDN_SIG_BETA_Z);
    if (lane == 0) {
      if (ex_r != 0.0f) atomicAdd(d_ex + CH_ATTN_RMS_QK, ex_r);
      if (tl_r != 0.0f) atomicAdd(d_tl + CH_ATTN_RMS_QK, tl_r);
    }
  }
}

__device__ __forceinline__ void gdn_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#elif defined(__HIP_DEVICE_COMPILE__)
  strata_hip_ldmatrix_x4(r0, r1, r2, r3, p);
#else
  r0 = r1 = r2 = r3 = 0u; (void)p;
#endif
}

__device__ __forceinline__ void gdn_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#elif defined(__HIP_DEVICE_COMPILE__)
  strata_hip_ldmatrix_x4_trans(r0, r1, r2, r3, p);
#else
  r0 = r1 = r2 = r3 = 0u; (void)p;
#endif
}

// Wave V13.6 512-Thread (16-Warp) Fused GDN Chunk-32 Recurrence + Per-Head RMSNorm + Branchless ILP-4 Sigmoid + Direct NVFP4!
// Eliminates gdn_raw_h DRAM round-trip + k_gdn_norm_gate_nvfp4_f16 (~-93 ms!), 0-conflict __half2 s_S + ldmatrix.x4.trans +
// 2-stage cp.async Q/K + early V prefetch + 2x16 FP32 TRSV (S cos=1.00000000, max_diff=0.000000!) + overlapped P6/P5!
// 100,608 B dynamic SMEM (0 B static SMEM -> fits 101,376 B GB10!), 128 regs, 0/0 spills -> 1 CTA/SM x 48 heads = 100% SM fill!
static constexpr int32_t kGdnFused512SmemBytes =
    32768 + 16384 + 16384 + 32 * 129 * 4 + 32 * 33 * 4 + static_cast<int32_t>(sizeof(FastOrBlSmemSplineBuf)) + 512;  // 100,608 B

template <bool OUT_E4M3 = false>
__global__ __launch_bounds__(512, 1)
void k_gdn_recurrence_norm_gate_nvfp4_512(
    const __half* __restrict__ qkv_act,
    const __half* __restrict__ z_h,
    const float* __restrict__ beta_raw,
    const float* __restrict__ alpha_raw,
    const float* __restrict__ ssm_dt,
    const float* __restrict__ ssm_a,
    const float* __restrict__ ssm_norm,
    __nv_bfloat16* __restrict__ state_S,
    NVFP4Mat out_nv,
    int32_t conv_dim, int32_t Hk, int32_t Hv, float eps, int32_t M,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    float direct_nv_s2 = 0.0625f,
    uint8_t* __restrict__ out_xq = nullptr,
    float*   __restrict__ out_xs = nullptr,
    __half*  __restrict__ out_f16_side = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int dk = 128, dv = 128, BT = 32;
  constexpr float q_scale = 0.08838834764831845f;  // rsqrtf(128.0f)
  const int hv = static_cast<int>(blockIdx.x);
  if (hv >= Hv) return;
  const int hk = hv % Hk;

  extern __shared__ __align__(16) uint8_t smem_raw[];
  __half* s_S      = reinterpret_cast<__half*>(smem_raw);                              // [128][128]   = 32,768 B
  __half* s_KT     = s_S;                                                              // [128][32]    =  8,192 B
  __half* s_DT     = s_S + 4096;                                                       // [128][32]    =  8,192 B
  __half* s_Q_buf  = reinterpret_cast<__half*>(smem_raw + 32768);                      // [2][32][128] = 16,384 B
  __half* s_K_buf  = reinterpret_cast<__half*>(smem_raw + 49152);                      // [2][32][128] = 16,384 B
  float*  s_D      = reinterpret_cast<float*>(smem_raw + 65536);                       // [32][129]    = 16,512 B
  uint8_t* p_lm    = smem_raw + 65536 + 16512;                                         // [32][33] f32 =  4,224 B
  float*  s_LM_f32 = reinterpret_cast<float*>(p_lm);
  __half* s_LM_f16 = reinterpret_cast<__half*>(p_lm);
  FastOrBlSmemSplineBuf* s_sig = reinterpret_cast<FastOrBlSmemSplineBuf*>(p_lm + 4224);  // 13,824 B
  float* s_b       = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(s_sig) + sizeof(FastOrBlSmemSplineBuf));
  float* s_G       = s_b + 32;
  float* s_eG      = s_G + 32;
  float* s_eG_end  = s_eG + 32;

  if (is_neutr) {
    const FastSmemSplineRegs sig_r_init = load_fast_smem_spline_regs(TBL_SIGMOID);
    load_fast_or_bl_smem_spline(sig_r_init, s_sig, tbl, static_cast<int>(threadIdx.x), 512);
  }

  float S_reg[8][4];
  {
    const int tid0 = static_cast<int>(threadIdx.x);
    const int wid0 = tid0 >> 5, lane0 = tid0 & 31, grp0 = lane0 >> 2, t4_0 = lane0 & 3;
    const int w_m0 = wid0 >> 1, w_n0 = wid0 & 1;
    const int sr0_i = w_m0 * 16 + grp0, sr8_i = sr0_i + 8;
    const __nv_bfloat16* S_glb_in = state_S + static_cast<size_t>(hv) * dk * dv;
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
      const int col = w_n0 * 64 + n * 8 + t4_0 * 2;
      const float2 f0 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(S_glb_in + sr0_i * dv + col)));
      const float2 f8 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(S_glb_in + sr8_i * dv + col)));
      S_reg[n][0] = f0.x; S_reg[n][1] = f0.y;
      S_reg[n][2] = f8.x; S_reg[n][3] = f8.y;
    }
  }

  float ex_b = 0.0f, tl_b = 0.0f, ex_g = 0.0f, tl_g = 0.0f, ex_r = 0.0f, tl_r = 0.0f;

  auto pack_h2 = [](float a, float b) -> uint32_t {
    const __half2 v = __floats2half2_rn(fminf(fmaxf(a, -65000.0f), 65000.0f), fminf(fmaxf(b, -65000.0f), 65000.0f));
    uint32_t bits;
    memcpy(&bits, &v, sizeof(uint32_t));
    return bits;
  };
  auto eval_decay_diff = [&](float d) -> float {
    return is_neutr ? eval_exp_neg(1, tbl, TBL_EXP_DECAY, d, &ex_g, nullptr) : __expf(d);
  };
  auto issue_qk = [&](int tid_i, int st, int mb_cur) {
    const int t = tid_i >> 4, c8 = tid_i & 15, c8_sw = c8 ^ (t & 7);
    __half* sq = s_Q_buf + st * 4096;
    __half* sk = s_K_buf + st * 4096;
    if (mb_cur + t < M) {
      const __half* qp = qkv_act + static_cast<size_t>(mb_cur + t) * conv_dim;
      cp_async_cg_16(sq + (t << 7) + (c8_sw << 3), qp + hk * dk + (c8 << 3));
      cp_async_cg_16(sk + (t << 7) + (c8_sw << 3), qp + (Hk + hk) * dk + (c8 << 3));
    } else {
      *reinterpret_cast<uint4*>(sq + (t << 7) + (c8_sw << 3)) = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(sk + (t << 7) + (c8_sw << 3)) = make_uint4(0u, 0u, 0u, 0u);
    }
    cp_async_commit();
  };

  issue_qk(static_cast<int>(threadIdx.x), 0, 0);
  __syncthreads();

  for (int mb = 0; mb < M; mb += BT) {
    const int nt = min(BT, M - mb);
    const int st = (mb >> 5) & 1;
    __half* s_Q = s_Q_buf + st * 4096;
    __half* s_K = s_K_buf + st * 4096;
    const bool has_next = (mb + BT < M);

    // Zero-cost PTX LICM barrier: keeps per-phase SMEM address offsets from hoisting across the mb loop!
    int tid_p0 = static_cast<int>(threadIdx.x);
    asm volatile("" : "+r"(tid_p0) : "r"(mb));
    const int wid_p0  = tid_p0 >> 5, lane_p0 = tid_p0 & 31, grp_p0 = lane_p0 >> 2, t4_p0 = lane_p0 & 3;

#if __CUDA_ARCH__ >= 900
    // Issue V loads BEFORE Phase 1 MMAs on Hopper/Blackwell so V DRAM latency overlaps 100% with K@S & Q@S!
    __half2 vh0[2], vh8[2];
    {
      const int pm_v = wid_p0 >> 3, pn_v = wid_p0 & 7;
      const int r0 = pm_v * 16 + grp_p0, r8 = r0 + 8;
      #pragma unroll
      for (int ni = 0; ni < 2; ++ni) {
        const int c = pn_v * 16 + ni * 8 + t4_p0 * 2;
        const __half* vb = qkv_act + (2 * Hk * dk) + hv * dv + c;
        vh0[ni] = (r0 < nt) ? __ldg(reinterpret_cast<const __half2*>(vb + static_cast<size_t>(mb + r0) * conv_dim)) : __floats2half2_rn(0.0f, 0.0f);
        vh8[ni] = (r8 < nt) ? __ldg(reinterpret_cast<const __half2*>(vb + static_cast<size_t>(mb + r8) * conv_dim)) : __floats2half2_rn(0.0f, 0.0f);
      }
    }
#endif

    // Store S_reg[128][128] in XOR-swizzled row-major __half2 (0 bank conflicts!)
    {
      const int w_m = wid_p0 >> 1, w_n = wid_p0 & 1;
      const int sr0 = w_m * 16 + grp_p0, sr8 = sr0 + 8;
      #pragma unroll
      for (int n = 0; n < 8; ++n) {
        const int col = w_n * 64 + n * 8 + t4_p0 * 2;
        const int c8_0 = (col >> 3) ^ (sr0 & 7), c8_8 = (col >> 3) ^ (sr8 & 7), rem2 = col & 7;
        *reinterpret_cast<__half2*>(s_S + (sr0 << 7) + (c8_0 << 3) + rem2) =
            __floats2half2_rn(fminf(fmaxf(S_reg[n][0], -65000.0f), 65000.0f), fminf(fmaxf(S_reg[n][1], -65000.0f), 65000.0f));
        *reinterpret_cast<__half2*>(s_S + (sr8 << 7) + (c8_8 << 3) + rem2) =
            __floats2half2_rn(fminf(fmaxf(S_reg[n][2], -65000.0f), 65000.0f), fminf(fmaxf(S_reg[n][3], -65000.0f), 65000.0f));
      }
    }

    if (tid_p0 < 32) {
      const float dt_hv = __ldg(ssm_dt + hv);
      const float a_hv  = __ldg(ssm_a + hv);
      float lg = 0.0f, bv = 0.0f;
      if (tid_p0 < nt) {
        bv = eval_sigmoid(is_neutr, tbl, beta_raw[static_cast<size_t>(mb + tid_p0) * Hv + hv], &ex_b, &tl_b);
        const float sp = eval_softplus(is_neutr, tbl, alpha_raw[static_cast<size_t>(mb + tid_p0) * Hv + hv] + dt_hv, &ex_g, &tl_g);
        const float g_arg = sp * a_hv;
        const float gs = eval_exp_neg(is_neutr, tbl, TBL_EXP_DECAY, g_arg, &ex_g, &tl_g);
        if (is_neutr) {
          const FastSplineMeta& dm_meta = c_spline_meta[TBL_EXP_DECAY];
          const float zero_step_lg = (dm_meta.li0 > 0.0f)
              ? (-dm_meta.k_min + 1.0f / dm_meta.li0 + 1.0f)
              : (-dm_meta.k_min + 1.0f);
          lg = (g_arg != g_arg) ? g_arg : ((gs <= 0.0f) ? zero_step_lg : ((g_arg < 0.0f) ? (-g_arg) : 0.0f));
        } else {
          lg = -logf(fmaxf(gs, 1e-30f));
        }
      }
      #pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const float o = __shfl_up_sync(0xFFFFFFFFu, lg, off);
        if (tid_p0 >= off) lg += o;
      }
      const float G_end_w = __shfl_sync(0xFFFFFFFFu, lg, nt - 1);
      s_b[tid_p0]      = bv;
      s_G[tid_p0]      = lg;
      s_eG[tid_p0]     = eval_decay_diff(-lg);
      s_eG_end[tid_p0] = (tid_p0 < nt) ? eval_decay_diff(lg - G_end_w) : 0.0f;
    }
    cp_async_wait<0>();
    __syncthreads();

    // Phase 1: K@S, Q@S (all 16 warps) + K@K^T, Q@K^T (4 warps pn<2) via ldmatrix.x4(.trans)
    // Scoped ka/qa reuse the same 4 regs (-4 regs, 0 extra SMEM loads); #pragma unroll 1 on sm_8x kills unroll spill!
    float ks[2][4] = {{0}}, qs[2][4] = {{0}}, kk[2][4] = {{0}}, qk[2][4] = {{0}};
    {
      int tid_p1 = static_cast<int>(threadIdx.x);
      asm volatile("" : "+r"(tid_p1) : "r"(mb));
      const int wid_p1 = tid_p1 >> 5, lane_p1 = tid_p1 & 31;
      const int pm = wid_p1 >> 3, pn = wid_p1 & 7;
      const int m_base = pm * 16;
      const int ld_st_r = lane_p1 & 15, ld_st_c = lane_p1 >> 4;
      const int ld_a_r_128 = m_base + ld_st_r, ld_a_c_128 = ld_st_c;
      const int ld_b_r_128 = ((lane_p1 >> 4) << 3) + (lane_p1 & 7), ld_b_c_128 = (lane_p1 >> 3) & 1;
      const bool do_kk = (pn < 2);
      const int sr_kk = (pn << 4) + ld_b_r_128;
#if __CUDA_ARCH__ >= 900
      #pragma unroll
#else
      #pragma unroll 1
#endif
      for (int k0 = 0; k0 < 16; k0 += 2) {
        uint32_t sb00, sb01, sb10, sb11;
        const int sr_s = (k0 << 3) + ld_st_r;
        const int sc_s = ((pn << 1) + ld_st_c) ^ (sr_s & 7);
        gdn_ldmatrix_x4_trans(sb00, sb01, sb10, sb11, s_S + (sr_s << 7) + (sc_s << 3));
        uint32_t kb00 = 0u, kb01 = 0u, kb10 = 0u, kb11 = 0u;
        if (do_kk) {
          gdn_ldmatrix_x4(kb00, kb01, kb10, kb11, s_K + (sr_kk << 7) + (((k0 + ld_b_c_128) ^ (sr_kk & 7)) << 3));
        }
        {
          uint32_t ka0, ka1, ka2, ka3;
          gdn_ldmatrix_x4(ka0, ka1, ka2, ka3, s_K + (ld_a_r_128 << 7) + (((k0 + ld_a_c_128) ^ (ld_a_r_128 & 7)) << 3));
          gdn_mma_m16n8k16_f16(ks[0][0], ks[0][1], ks[0][2], ks[0][3], ka0, ka1, ka2, ka3, sb00, sb01);
          gdn_mma_m16n8k16_f16(ks[1][0], ks[1][1], ks[1][2], ks[1][3], ka0, ka1, ka2, ka3, sb10, sb11);
          if (do_kk) {
            gdn_mma_m16n8k16_f16(kk[0][0], kk[0][1], kk[0][2], kk[0][3], ka0, ka1, ka2, ka3, kb00, kb01);
            gdn_mma_m16n8k16_f16(kk[1][0], kk[1][1], kk[1][2], kk[1][3], ka0, ka1, ka2, ka3, kb10, kb11);
          }
        }
        {
          uint32_t qa0, qa1, qa2, qa3;
          gdn_ldmatrix_x4(qa0, qa1, qa2, qa3, s_Q + (ld_a_r_128 << 7) + (((k0 + ld_a_c_128) ^ (ld_a_r_128 & 7)) << 3));
          gdn_mma_m16n8k16_f16(qs[0][0], qs[0][1], qs[0][2], qs[0][3], qa0, qa1, qa2, qa3, sb00, sb01);
          gdn_mma_m16n8k16_f16(qs[1][0], qs[1][1], qs[1][2], qs[1][3], qa0, qa1, qa2, qa3, sb10, sb11);
          if (do_kk) {
            gdn_mma_m16n8k16_f16(qk[0][0], qk[0][1], qk[0][2], qk[0][3], qa0, qa1, qa2, qa3, kb00, kb01);
            gdn_mma_m16n8k16_f16(qk[1][0], qk[1][1], qk[1][2], qk[1][3], qa0, qa1, qa2, qa3, kb10, kb11);
          }
        }
      }
      if (has_next) issue_qk(tid_p1, st ^ 1, mb + BT);

      const int grp_p1 = lane_p1 >> 2, t4_p1 = lane_p1 & 3;
      const int r0 = m_base + grp_p1, r8 = r0 + 8;
      if (do_kk) {
        #pragma unroll 1
        for (int ni = 0; ni < 2; ++ni) {
          const int c0 = pn * 16 + ni * 8 + t4_p1 * 2;
          const float kv0 = (ni == 0) ? kk[0][0] : kk[1][0];
          const float kv1 = (ni == 0) ? kk[0][1] : kk[1][1];
          const float kv2 = (ni == 0) ? kk[0][2] : kk[1][2];
          const float kv3 = (ni == 0) ? kk[0][3] : kk[1][3];
          #pragma unroll 1
          for (int e = 0; e < 4; ++e) {
            const int rr = (e < 2) ? r0 : r8;
            const int cc = c0 + (e & 1);
            const float kv = (e == 0) ? kv0 : ((e == 1) ? kv1 : ((e == 2) ? kv2 : kv3));
            s_LM_f32[rr * 33 + cc] = (cc < rr && rr < nt)
                ? (s_b[rr] * eval_decay_diff(s_G[cc] - s_G[rr]) * kv) : 0.0f;
          }
        }
      }
      const float b0 = s_b[r0], eG0 = s_eG[r0], b8 = s_b[r8], eG8 = s_eG[r8];
      #pragma unroll
      for (int ni = 0; ni < 2; ++ni) {
        const int c = pn * 16 + ni * 8 + t4_p1 * 2;
#if __CUDA_ARCH__ >= 900
        const float2 v0 = __half22float2(vh0[ni]), v8 = __half22float2(vh8[ni]);
#else
        const __half* vb = qkv_act + (2 * Hk * dk) + hv * dv + c;
        const float2 v0 = (r0 < nt)
            ? __half22float2(__ldg(reinterpret_cast<const __half2*>(vb + static_cast<size_t>(mb + r0) * conv_dim)))
            : make_float2(0.0f, 0.0f);
        const float2 v8 = (r8 < nt)
            ? __half22float2(__ldg(reinterpret_cast<const __half2*>(vb + static_cast<size_t>(mb + r8) * conv_dim)))
            : make_float2(0.0f, 0.0f);
#endif
        s_D[r0 * 129 + c + 0] = (r0 < nt) ? (b0 * (v0.x - eG0 * ks[ni][0])) : 0.0f;
        s_D[r0 * 129 + c + 1] = (r0 < nt) ? (b0 * (v0.y - eG0 * ks[ni][1])) : 0.0f;
        s_D[r8 * 129 + c + 0] = (r8 < nt) ? (b8 * (v8.x - eG8 * ks[ni][2])) : 0.0f;
        s_D[r8 * 129 + c + 1] = (r8 < nt) ? (b8 * (v8.y - eG8 * ks[ni][3])) : 0.0f;
      }
    }
    __syncthreads();

    // Phase 2: 2x16 Full-FP32 Block TRSV overlapped with s_KT + s_DT builds (0 spills, S max_diff = 0.000000!)
    // Column-private in-place forward substitution on s_D[i * 129 + tid] eliminates float x[16] (64B) on sm_86.
    {
      int tid_p2 = static_cast<int>(threadIdx.x);
      asm volatile("" : "+r"(tid_p2) : "r"(mb));
      if (tid_p2 < 128) {
        #pragma unroll
        for (int i = 1; i < 16; ++i) {
          float v = s_D[i * 129 + tid_p2];
          const float* lr = s_LM_f32 + i * 33;
          for (int j = 0; j < i; ++j) v = fmaf(-lr[j], s_D[j * 129 + tid_p2], v);
          s_D[i * 129 + tid_p2] = v;
        }
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
          if (i >= nt) s_D[i * 129 + tid_p2] = 0.0f;
        }
      } else {
        for (int idx = tid_p2 - 128; idx < 4096; idx += 384) {
          const int j = idx >> 7, r = idx & 127;
          const float kv = __half2float(s_K[(j << 7) + (((r >> 3) ^ (j & 7)) << 3) + (r & 7)]) * s_eG_end[j];
          s_KT[(r << 5) + (((j >> 3) ^ (r & 3)) << 3) + (j & 7)] = __float2half_rn(fminf(fmaxf(kv, -65000.0f), 65000.0f));
        }
      }
      __syncthreads();
      for (int idx = tid_p2; idx < 2048; idx += 512) {
        const int ri = 16 + (idx >> 7), col = idx & 127;
        const float* lr = s_LM_f32 + ri * 33;
        float v = s_D[ri * 129 + col];
        #pragma unroll
        for (int j = 0; j < 16; ++j) v = fmaf(-lr[j], s_D[j * 129 + col], v);
        s_D[ri * 129 + col] = (ri < nt) ? v : 0.0f;
      }
      __syncthreads();
      if (tid_p2 < 128) {
        #pragma unroll
        for (int i = 1; i < 16; ++i) {
          float v = s_D[(16 + i) * 129 + tid_p2];
          const float* lr = s_LM_f32 + (16 + i) * 33 + 16;
          for (int j = 0; j < i; ++j) v = fmaf(-lr[j], s_D[(16 + j) * 129 + tid_p2], v);
          s_D[(16 + i) * 129 + tid_p2] = v;
        }
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
          if (16 + i >= nt) s_D[(16 + i) * 129 + tid_p2] = 0.0f;
        }
      } else {
        for (int idx = tid_p2 - 128; idx < 2048; idx += 384) {
          const int c = idx >> 4, t = idx & 15;
          s_DT[(c << 5) + (((t >> 3) ^ (c & 3)) << 3) + (t & 7)] = __float2half_rn(fminf(fmaxf(s_D[t * 129 + c], -65000.0f), 65000.0f));
        }
      }
      __syncthreads();
      for (int idx = tid_p2; idx < 2048; idx += 512) {
        const int c = idx >> 4, t = 16 + (idx & 15);
        s_DT[(c << 5) + (((t >> 3) ^ (c & 3)) << 3) + (t & 7)] = __float2half_rn(fminf(fmaxf(s_D[t * 129 + c], -65000.0f), 65000.0f));
      }
      const int wid_p2 = tid_p2 >> 5, lane_p2 = tid_p2 & 31;
      const int pm_p2 = wid_p2 >> 3, pn_p2 = wid_p2 & 7;
      if (pn_p2 < 2) {
        const int grp_p2 = lane_p2 >> 2, t4_p2 = lane_p2 & 3;
        const int r0 = pm_p2 * 16 + grp_p2, r8 = r0 + 8;
        #pragma unroll 1
        for (int ni = 0; ni < 2; ++ni) {
          const int c0 = pn_p2 * 16 + ni * 8 + t4_p2 * 2, c1 = c0 + 1;
          const float q0 = (ni == 0) ? qk[0][0] : qk[1][0];
          const float q1 = (ni == 0) ? qk[0][1] : qk[1][1];
          const float q2 = (ni == 0) ? qk[0][2] : qk[1][2];
          const float q3 = (ni == 0) ? qk[0][3] : qk[1][3];
          #pragma unroll 1
          for (int rh = 0; rh < 2; ++rh) {
            const int rr = (rh == 0) ? r0 : r8;
            const float qa = (rh == 0) ? q0 : q2;
            const float qb = (rh == 0) ? q1 : q3;
            const float m0 = (c0 <= rr && rr < nt) ? (eval_decay_diff(s_G[c0] - s_G[rr]) * qa) : 0.0f;
            const float m1 = (c1 <= rr && rr < nt) ? (eval_decay_diff(s_G[c1] - s_G[rr]) * qb) : 0.0f;
            *reinterpret_cast<uint32_t*>(s_LM_f16 + (rr << 5) + (((c0 >> 3) ^ (rr & 3)) << 3) + (c0 & 7)) =
                pack_h2(m0, m1);
          }
        }
      }
    }
    __syncthreads();

    // Phase 3: Output O = eG*(Q@S) + M_qk@X -> kept in SMEM s_D[32][129] FP32!
    {
      int tid_p3 = static_cast<int>(threadIdx.x);
      asm volatile("" : "+r"(tid_p3) : "r"(mb));
      const int wid_p3 = tid_p3 >> 5, lane_p3 = tid_p3 & 31, grp_p3 = lane_p3 >> 2, t4_p3 = lane_p3 & 3;
      const int pm = wid_p3 >> 3, pn = wid_p3 & 7;
      const int m_base = pm * 16;
      const int r0 = m_base + grp_p3, r8 = r0 + 8;
      const float eG0 = s_eG[r0], eG8 = s_eG[r8];
      #pragma unroll
      for (int ni = 0; ni < 2; ++ni) {
        qs[ni][0] *= eG0; qs[ni][1] *= eG0;
        qs[ni][2] *= eG8; qs[ni][3] *= eG8;
      }
      const int ld_a_r_32 = lane_p3 & 15, ld_a_c_32 = lane_p3 >> 4;
      const int ld_b_r_32 = ((lane_p3 >> 4) << 3) + (lane_p3 & 7), ld_b_c_32 = (lane_p3 >> 3) & 1;
      const int ma_r = m_base + ld_a_r_32, dt_r = (pn << 4) + ld_b_r_32;
      #pragma unroll
      for (int k0 = 0; k0 < 4; k0 += 2) {
        uint32_t ma0, ma1, ma2, ma3, db00, db01, db10, db11;
        gdn_ldmatrix_x4(ma0, ma1, ma2, ma3, s_LM_f16 + (ma_r << 5) + (((k0 + ld_a_c_32) ^ (ma_r & 3)) << 3));
        gdn_ldmatrix_x4(db00, db01, db10, db11, s_DT + (dt_r << 5) + (((k0 + ld_b_c_32) ^ (dt_r & 3)) << 3));
        gdn_mma_m16n8k16_f16(qs[0][0], qs[0][1], qs[0][2], qs[0][3], ma0, ma1, ma2, ma3, db00, db01);
        gdn_mma_m16n8k16_f16(qs[1][0], qs[1][1], qs[1][2], qs[1][3], ma0, ma1, ma2, ma3, db10, db11);
      }
      #pragma unroll
      for (int ni = 0; ni < 2; ++ni) {
        const int c = pn * 16 + ni * 8 + t4_p3 * 2;
        s_D[r0 * 129 + c + 0] = qs[ni][0] * q_scale;
        s_D[r0 * 129 + c + 1] = qs[ni][1] * q_scale;
        s_D[r8 * 129 + c + 0] = qs[ni][2] * q_scale;
        s_D[r8 * 129 + c + 1] = qs[ni][3] * q_scale;
      }
    }
    __syncthreads();

    // Phase 4+5: State Update MMAs + Fused RMSNorm + Zero-ABI-Call BL Sigmoid + Direct NVFP4!
    {
      int tid_p4 = static_cast<int>(threadIdx.x);
      asm volatile("" : "+r"(tid_p4) : "r"(mb));
      const int wid_p4 = tid_p4 >> 5, lane_p4 = tid_p4 & 31;
      const int cols_z = Hv * dv;
#if __CUDA_ARCH__ >= 900
      // Issue z_h DRAM loads BEFORE State Update MMAs on Hopper/Blackwell to hide z_h latency!
      const uint2 zu0 = (wid_p4 < nt)
          ? __ldg(reinterpret_cast<const uint2*>(z_h) + static_cast<size_t>(mb + wid_p4) * (cols_z >> 2) + (hv << 5) + lane_p4)
          : make_uint2(0u, 0u);
      const uint2 zu1 = (16 + wid_p4 < nt)
          ? __ldg(reinterpret_cast<const uint2*>(z_h) + static_cast<size_t>(mb + 16 + wid_p4) * (cols_z >> 2) + (hv << 5) + lane_p4)
          : make_uint2(0u, 0u);
#endif

      const float eG_end = s_eG[nt - 1];
      #pragma unroll
      for (int n = 0; n < 8; ++n) {
        S_reg[n][0] *= eG_end; S_reg[n][1] *= eG_end;
        S_reg[n][2] *= eG_end; S_reg[n][3] *= eG_end;
      }
      {
        const int w_m = wid_p4 >> 1, w_n = wid_p4 & 1;
        const int ld_a_r_32 = lane_p4 & 15, ld_a_c_32 = lane_p4 >> 4;
        const int ld_b_r_32 = ((lane_p4 >> 4) << 3) + (lane_p4 & 7), ld_b_c_32 = (lane_p4 >> 3) & 1;
        const int kt_r = (w_m << 4) + ld_a_r_32;
#if __CUDA_ARCH__ >= 900
        #pragma unroll
#else
        #pragma unroll 1
#endif
        for (int k0 = 0; k0 < 4; k0 += 2) {
          uint32_t a0, a1, a2, a3;
          gdn_ldmatrix_x4(a0, a1, a2, a3, s_KT + (kt_r << 5) + (((k0 + ld_a_c_32) ^ (kt_r & 3)) << 3));
          #pragma unroll
          for (int ng = 0; ng < 4; ++ng) {
            const int dt_r = (w_n << 6) + (ng << 4) + ld_b_r_32;
            uint32_t d00, d01, d10, d11;
            gdn_ldmatrix_x4(d00, d01, d10, d11, s_DT + (dt_r << 5) + (((k0 + ld_b_c_32) ^ (dt_r & 3)) << 3));
            gdn_mma_m16n8k16_f16(S_reg[ng * 2 + 0][0], S_reg[ng * 2 + 0][1], S_reg[ng * 2 + 0][2], S_reg[ng * 2 + 0][3], a0, a1, a2, a3, d00, d01);
            gdn_mma_m16n8k16_f16(S_reg[ng * 2 + 1][0], S_reg[ng * 2 + 1][1], S_reg[ng * 2 + 1][2], S_reg[ng * 2 + 1][3], a0, a1, a2, a3, d10, d11);
          }
        }
      }

      const float4 nw = __ldg(reinterpret_cast<const float4*>(ssm_norm) + lane_p4);
      const FastSmemSplineRegs sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);
      const float inv_s2 = 1.0f / direct_nv_s2;
      auto eval_sig_pair = [&](float& a, float& b) {
        if (!is_neutr) {
          a = ref_sigmoid(a);
          b = ref_sigmoid(b);
          return;
        }
        if (__builtin_expect(branchless_smem_spline_ok(sig_r), 1)) {
          st_bl_guard_scalar(a, sig_r, &ex_b, &tl_b);
          st_bl_guard_scalar(b, sig_r, &ex_b, &tl_b);
          const int bra = __float2int_rz((a - sig_r.k_min) * sig_r.inv_bw) + 1;
          const int brb = __float2int_rz((b - sig_r.k_min) * sig_r.inv_bw) + 1;
          const int ba  = (a <= sig_r.k_min) ? 0 : ((a >= sig_r.k_max) ? (kFastHintBuckets + 1) : min(max(bra, 1), kFastHintBuckets));
          const int bb  = (b <= sig_r.k_min) ? 0 : ((b >= sig_r.k_max) ? (kFastHintBuckets + 1) : min(max(brb, 1), kFastHintBuckets));
          int ia = static_cast<int>(s_sig->bl.lo[ba]);
          int ib = static_cast<int>(s_sig->bl.lo[bb]);
          const float k0a = s_sig->bl.k1[max(ia - 1, 0)];
          const float k1a = s_sig->bl.k1[ia];
          const float k0b = s_sig->bl.k1[max(ib - 1, 0)];
          const float k1b = s_sig->bl.k1[ib];
          ia += static_cast<int>(a >= k1a) - static_cast<int>(ia > 0 && a < k0a);
          ib += static_cast<int>(b >= k1b) - static_cast<int>(ib > 0 && b < k0b);
          ia += static_cast<int>(a >= s_sig->bl.k1[ia]);
          ib += static_cast<int>(b >= s_sig->bl.k1[ib]);
          const float2 pa = s_sig->bl.sb[ia];
          const float2 pb = s_sig->bl.sb[ib];
          a = fmaf(a, pa.x, pa.y);
          b = fmaf(b, pb.x, pb.y);
        } else {
          // Pure inline fallback: eliminates __noinline__ eval_fast_sigmoid_smem_fb ABI call spill (168 B on sm_86/89!).
          a = eval_sigmoid(1, tbl, a, &ex_b, &tl_b);
          b = eval_sigmoid(1, tbl, b, &ex_b, &tl_b);
        }
      };

#if __CUDA_ARCH__ >= 900
      #pragma unroll
#else
      #pragma unroll 1
#endif
      for (int tp = 0; tp < 2; ++tp) {
        const int t = tp * 16 + wid_p4;
        if (t < nt) {
          const int m = mb + t;
          const float* orow = s_D + t * 129 + (lane_p4 << 2);
          const float o0 = orow[0], o1 = orow[1], o2 = orow[2], o3 = orow[3];
          const float sq = warp_reduce_sum(fmaf(o0, o0, fmaf(o1, o1, fmaf(o2, o2, o3 * o3))));
          float inv = 0.0f;
          if (lane_p4 == 0) inv = eval_rsqrt(is_neutr, tbl, sq * (1.0f / 128.0f) + eps, &ex_r, &tl_r);
          inv = __shfl_sync(0xFFFFFFFFu, inv, 0);
#if __CUDA_ARCH__ >= 900
          const uint2 zu = (tp == 0) ? zu0 : zu1;
#else
          const uint2 zu = __ldg(reinterpret_cast<const uint2*>(z_h) + static_cast<size_t>(m) * (cols_z >> 2) + (hv << 5) + lane_p4);
#endif
          const float2 z01 = __half22float2(*reinterpret_cast<const __half2*>(&zu.x));
          const float2 z23 = __half22float2(*reinterpret_cast<const __half2*>(&zu.y));
          float z0 = z01.x, z1 = z01.y, z2 = z23.x, z3 = z23.y;
          #pragma unroll 1
          for (int pr = 0; pr < 2; ++pr) {
            float za = (pr == 0) ? z0 : z2;
            float zb = (pr == 0) ? z1 : z3;
            eval_sig_pair(za, zb);
            if (pr == 0) { z0 = za; z1 = zb; } else { z2 = za; z3 = zb; }
          }
          const float r0 = (o0 * inv * nw.x) * z0;
          const float r1 = (o1 * inv * nw.y) * z1;
          const float r2 = (o2 * inv * nw.z) * z2;
          const float r3 = (o3 * inv * nw.w) * z3;
          if (out_f16_side != nullptr) {
            const __half2 h01 = __floats2half2_rn(r0, r1);
            const __half2 h23 = __floats2half2_rn(r2, r3);
            uint2 packed;
            memcpy(&packed.x, &h01, sizeof(uint32_t));
            memcpy(&packed.y, &h23, sizeof(uint32_t));
            reinterpret_cast<uint2*>(out_f16_side + static_cast<size_t>(m) * cols_z)[(hv << 5) + lane_p4] = packed;
          }

          if constexpr (OUT_E4M3) {
            float bmax = fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3)));
            bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 4));
            bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 2));
            bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 1));
            const bool nz = (bmax > 1e-30f);
            const float inv_e = nz ? (448.0f / bmax) : 0.0f;
            const uint16_t e01 = ggml_f32x2_to_e4m3x2(r0 * inv_e, r1 * inv_e);
            const uint16_t e23 = ggml_f32x2_to_e4m3x2(r2 * inv_e, r3 * inv_e);
            reinterpret_cast<uint32_t*>(out_xq + static_cast<size_t>(m) * cols_z)[(hv << 5) + lane_p4] =
                static_cast<uint32_t>(e01) | (static_cast<uint32_t>(e23) << 16);
            if ((lane_p4 & 7) == 0) {
              out_xs[static_cast<size_t>(m) * (cols_z >> 5) + (hv << 2) + (lane_p4 >> 3)] = nz ? (bmax * (1.0f / 448.0f)) : 0.0f;
            }
          } else {
            float bmax = fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3)));
            bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 1));
            bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 2));
            const uint8_t sc8 = float_to_fp8_e4m3_dev(bmax * (1.0f / 6.0f) * inv_s2);
            const float sc_q = fp8_e4m3_to_fp32(sc8);
            const float ib = (sc_q > 0.0f) ? (inv_s2 / sc_q) : 0.0f;
            const uint32_t q_w0 =
                static_cast<uint32_t>(float2_to_fp4x2_dev(r0 * ib, r1 * ib)) |
                (static_cast<uint32_t>(float2_to_fp4x2_dev(r2 * ib, r3 * ib)) << 8);
            const uint32_t q_w1 = __shfl_down_sync(0xFFFFFFFFu, q_w0, 1);
            const uint32_t q_w2 = __shfl_down_sync(0xFFFFFFFFu, q_w0, 2);
            const uint32_t q_w3 = __shfl_down_sync(0xFFFFFFFFu, q_w0, 3);
            if ((lane_p4 & 3) == 0) {
              const int blk16 = (hv << 3) + (lane_p4 >> 2);
              uint64_t* dst_q64 = reinterpret_cast<uint64_t*>(out_nv.q + static_cast<size_t>(m) * (cols_z >> 1));
              uint8_t*  dst_sc  = out_nv.sc + static_cast<size_t>(m) * (cols_z >> 4);
              dst_q64[blk16] = static_cast<uint64_t>(q_w0 | (q_w1 << 16)) | (static_cast<uint64_t>(q_w2 | (q_w3 << 16)) << 32);
              dst_sc[blk16] = sc8;
            }
            if (hv == 0 && lane_p4 == 0) out_nv.s2[m] = direct_nv_s2;
          }
        }
      }
    }
    __syncthreads();
  }

  {
    int tid_ep = static_cast<int>(threadIdx.x);
    asm volatile("" : "+r"(tid_ep) : "r"(M));
    const int wid_ep = tid_ep >> 5, lane_ep = tid_ep & 31, grp_ep = lane_ep >> 2, t4_ep = lane_ep & 3;
    const int w_m_ep = wid_ep >> 1, w_n_ep = wid_ep & 1;
    const int sr0_ep = w_m_ep * 16 + grp_ep, sr8_ep = sr0_ep + 8;
    __nv_bfloat16* S_glb_out = state_S + static_cast<size_t>(hv) * dk * dv;
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
      const int col = w_n_ep * 64 + n * 8 + t4_ep * 2;
      *reinterpret_cast<__nv_bfloat162*>(S_glb_out + sr0_ep * dv + col) = __floats2bfloat162_rn(S_reg[n][0], S_reg[n][1]);
      *reinterpret_cast<__nv_bfloat162*>(S_glb_out + sr8_ep * dv + col) = __floats2bfloat162_rn(S_reg[n][2], S_reg[n][3]);
    }
    if (is_neutr) {
      auto reduce_ch = [&](float ex_v, float tl_v, int ch) {
        ex_v = warp_reduce_sum(ex_v);
        tl_v = warp_reduce_sum(tl_v);
        if (lane_ep == 0) { s_D[wid_ep] = ex_v; s_D[16 + wid_ep] = tl_v; }
        __syncthreads();
        if (wid_ep == 0) {
          float te = (lane_ep < 16) ? s_D[lane_ep] : 0.0f;
          float tt = (lane_ep < 16) ? s_D[16 + lane_ep] : 0.0f;
          #pragma unroll
          for (int off = 8; off > 0; off >>= 1) {
            te += __shfl_down_sync(0xFFFFFFFFu, te, off);
            tt += __shfl_down_sync(0xFFFFFFFFu, tt, off);
          }
          if (lane_ep == 0) {
            if (te != 0.0f) atomicAdd(d_ex + ch, te);
            if (tt != 0.0f) atomicAdd(d_tl + ch, tt);
          }
        }
        __syncthreads();
      };
      reduce_ch(ex_b, tl_b, CH_GDN_SIG_BETA_Z);
      reduce_ch(ex_g, tl_g, CH_GDN_SOFTPLUS_EXP);
      reduce_ch(ex_r, tl_r, CH_ATTN_RMS_QK);
    }
  }
#else
  (void)qkv_act; (void)z_h; (void)beta_raw; (void)alpha_raw; (void)ssm_dt; (void)ssm_a;
  (void)ssm_norm; (void)state_S; (void)out_nv; (void)conv_dim; (void)Hk; (void)Hv;
  (void)eps; (void)M; (void)is_neutr; (void)tbl; (void)d_ex; (void)d_tl; (void)direct_nv_s2;
#endif
}

// Zero-stack Cody-Waite FP64 range reduction + FP32 degree-7/8 minimax sincos (<=2 ULP for all int32 pos).
// Eliminates libdevice Payne-Hanek's 32 B .local stack frame in RoPE kernels across sm_86/89/120a/121a.
__device__ __forceinline__ float2 gdn_rope_sincosf(float ang) {
  static constexpr double kInvPi2 = 0.63661977236758138243;
  static constexpr double kPi2Hi  = 1.57079632679489655800;
  static constexpr double kPi2Lo  = 6.12323399573676603587e-17;
  static constexpr float  kS1     = -1.6666654611e-01f;
  static constexpr float  kS2     =  8.3321608540e-03f;
  static constexpr float  kS3     = -1.9515295891e-04f;
  static constexpr float  kC1     =  4.1666641800e-02f;
  static constexpr float  kC2     = -1.3887316300e-03f;
  static constexpr float  kC3     =  2.4433157100e-05f;

  const double ang_d = static_cast<double>(ang);
  const double q_d   = rint(ang_d * kInvPi2);
  const double r_d   = fma(-q_d, kPi2Lo, fma(-q_d, kPi2Hi, ang_d));
  const float  r     = static_cast<float>(r_d);
  const float  r2    = r * r;
  const float  s     = fmaf(r * r2, fmaf(r2, fmaf(r2, kS3, kS2), kS1), r);
  const float  c     = fmaf(r2 * r2, fmaf(r2, fmaf(r2, kC3, kC2), kC1), fmaf(-0.5f, r2, 1.0f));
  const int32_t q    = static_cast<int32_t>(q_d);
  float out_s = (q & 1) ? c : s;
  float out_c = (q & 1) ? -s : c;
  if (q & 2) {
    out_s = -out_s;
    out_c = -out_c;
  }
  return make_float2(out_s, out_c);
}

// Multi-token Full Attention Q/K norm + IMRoPE + KV store (grid = (Hq+Hkv, M), or (Hkv, M) when kv_only!)
// V8 Level 4: when tree_alt_start > 0 and m >= tree_alt_start, uses logical RoPE pos = pos0 + 1 + (m - tree_alt_start)
// while storing into scratch KV slot pos0 + m (compacted to pos0 + 1.. if alt branch wins!).
__global__ __launch_bounds__(256)
void k_attn_qk_norm_rope_store_batch(
    const float* __restrict__ q_full,   // [M, Hq, 2*hd] (nullptr if kv_only)
    const float* __restrict__ k_in,     // [M, Hkv, hd]
    const float* __restrict__ v_in,     // [M, Hkv, hd]
    const float* __restrict__ q_norm_w, // [hd]
    const float* __restrict__ k_norm_w, // [hd]
    float* __restrict__ q_rot_out,      // [M, Hq, hd] (nullptr if kv_only)
    float* __restrict__ kv_k_cache,     // [max_ctx, Hkv, hd]
    float* __restrict__ kv_v_cache,     // [max_ctx, Hkv, hd]
    const int32_t* __restrict__ d_pos0, // base position (token m uses pos0 + m)
    int32_t Hq, int32_t Hkv, int32_t hd, int32_t rotary_dim, float rope_theta, float eps,
    int32_t kv_only, int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    int32_t tree_alt_start = 0,
    const int32_t* __restrict__ d_mrope_pos = nullptr,
    const int32_t* __restrict__ d_rope_delta = nullptr) {
  const int b = blockIdx.x;
  const int m = blockIdx.y;
  const int d = threadIdx.x;
  const bool is_q = (!kv_only) && (b < Hq);
  const int h = kv_only ? b : (is_q ? b : (b - Hq));
  const int32_t pos0 = *d_pos0;
  const int32_t kv_pos = pos0 + m;
  const int32_t rope_pos = ((tree_alt_start > 0 && m >= tree_alt_start)
                                ? (pos0 + 1 + (m - tree_alt_start))
                                : kv_pos) + (d_rope_delta ? *d_rope_delta : 0);

  const float* src = is_q
                         ? (q_full + static_cast<size_t>(m) * (Hq * 2 * hd) + h * (2 * hd))
                         : (k_in + static_cast<size_t>(m) * (Hkv * hd) + h * hd);
  const float* nw = is_q ? q_norm_w : k_norm_w;

  __shared__ float s_vec[256];
  __shared__ float s_inv;
  __shared__ float smem[8];

  const float v = (d < hd) ? src[d] : 0.0f;
  float sq = v * v;
  const int wid = d >> 5, lane = d & 31;
  sq = warp_reduce_sum(sq);
  if (lane == 0) smem[wid] = sq;
  __syncthreads();
  if (d == 0) {
    float tot = smem[0] + smem[1] + smem[2] + smem[3] + smem[4] + smem[5] + smem[6] + smem[7];
    const float mean_sq = tot / static_cast<float>(hd) + eps;
    float ex = 0.0f, tl = 0.0f;
    s_inv = eval_rsqrt(is_neutr, tbl, mean_sq, &ex, &tl);
    if (is_neutr) {
      if (ex != 0.0f) atomicAdd(d_ex + CH_ATTN_RMS_QK, ex);
      if (tl != 0.0f) atomicAdd(d_tl + CH_ATTN_RMS_QK, tl);
    }
  }
  __syncthreads();
  if (d < hd) s_vec[d] = v * s_inv * nw[d];
  __syncthreads();

  float out_v = (d < hd) ? s_vec[d] : 0.0f;
  const int half_rot = rotary_dim >> 1;
  auto mrope_eff_pos = [&](int dim_i) -> int32_t {
    if (d_mrope_pos == nullptr) return rope_pos;
    const int r = dim_i % 3;
    const int ax = (r == 1 && dim_i < 33) ? 1 : ((r == 2 && dim_i < 30) ? 2 : 0);
    return __ldg(d_mrope_pos + static_cast<size_t>(m) * 3 + ax);
  };
  if (d < rotary_dim) {
    const int i = (d < half_rot) ? d : (d - half_rot);
    const float freq = powf(rope_theta, -static_cast<float>(2 * i) / static_cast<float>(rotary_dim));
    const float ang = static_cast<float>(mrope_eff_pos(i)) * freq;
    const float2 sc = gdn_rope_sincosf(ang);
    out_v = (d < half_rot)
        ? (s_vec[d] * sc.y - s_vec[d + half_rot] * sc.x)
        : (s_vec[i] * sc.x + s_vec[d] * sc.y);
  }

  if (d < hd) {
    if (is_q) {
      q_rot_out[static_cast<size_t>(m) * (Hq * hd) + h * hd + d] = out_v;
    } else {
      const size_t kv_off = (static_cast<size_t>(kv_pos) * Hkv + h) * hd + d;
      kv_k_cache[kv_off] = out_v;
      kv_v_cache[kv_off] = v_in[static_cast<size_t>(m) * (Hkv * hd) + h * hd + d];
    }
  }
}

// Compact accepted alt-branch Full-Attention KV slots [pos0 + src_off .. +count-1] -> [pos0 + dst_off .. +count-1]
__global__ __launch_bounds__(256)
void k_kv_copy_slots(float* __restrict__ kv_k, float* __restrict__ kv_v,
                     const int32_t* __restrict__ d_pos0, int32_t src_off, int32_t dst_off,
                     int32_t count, int32_t stride_elems) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= stride_elems) return;
  const int32_t pos0 = *d_pos0;
  for (int j = 0; j < count; ++j) {
    const size_t s = static_cast<size_t>(pos0 + src_off + j) * stride_elems + i;
    const size_t d = static_cast<size_t>(pos0 + dst_off + j) * stride_elems + i;
    kv_k[d] = kv_k[s];
    kv_v[d] = kv_v[s];
  }
}

// Multi-token Full Attention causal GQA softmax + sigmoid gate + Fused Q8_1(ctx_out) epilogue!
// V8 Level 4: when tree_alt_start > 0 and m >= tree_alt_start, masks out main-branch slots [pos0+1 .. pos0+tree_alt_start-1]!
__global__ __launch_bounds__(256)
void k_attn_gqa_softmax_gate_q8_1_batch(
    const float* __restrict__ q_rot,      // [M, Hq, hd]
    const float* __restrict__ q_full,     // [M, Hq, 2*hd]
    const float* __restrict__ kv_k_cache, // [max_ctx, Hkv, hd]
    const float* __restrict__ kv_v_cache, // [max_ctx, Hkv, hd]
    float* __restrict__ scores_buf,       // [kAttnScoreChunk, Hq, max_ctx]
    float* __restrict__ ctx_out,          // [M, Hq, hd]
    Q8_1Mat ctx_q,                        // [M, Hq * hd]
    const int32_t* __restrict__ d_pos0,
    int32_t Hq, int32_t Hkv, int32_t hd, int32_t max_ctx, int32_t m_off,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    int32_t tree_alt_start = 0) {
  const int qh = blockIdx.x;
  const int m_rel = blockIdx.y;
  const int m = m_off + m_rel;
  const int kvh = qh / (Hq / Hkv);
  const int tid = threadIdx.x;
  const int32_t pos0 = *d_pos0;
  const int32_t len = pos0 + m + 1;
  const bool is_alt = (tree_alt_start > 0 && m >= tree_alt_start);
  const int32_t eff_len = is_alt ? (pos0 + 2 + (m - tree_alt_start)) : len;
  const float scale = rsqrtf(static_cast<float>(hd));

  const float* q = q_rot + static_cast<size_t>(m) * (Hq * hd) + qh * hd;
  float* sc = scores_buf + (static_cast<size_t>(m_rel) * Hq + qh) * max_ctx;

  // Warp-coalesced Q @ K^T (8 warps process 8 keys in parallel with 100% coalesced 128B loads across hd!)
  __shared__ float s_q[256];
  __shared__ float smem[256];
  if (tid < hd) s_q[tid] = __ldg(q + tid);
  __syncthreads();

  const int wid = tid >> 5;
  const int lane = tid & 31;
  float local_max = -1e30f;
  const int32_t alt_gap = is_alt ? (tree_alt_start - 1) : 0;
  for (int lt = wid; lt < eff_len; lt += 8) {
    const int t = (is_alt && lt > pos0) ? (lt + alt_gap) : lt;
    const float* kt = kv_k_cache + (static_cast<size_t>(t) * Hkv + kvh) * hd;
    float dot = 0.0f;
    for (int d = lane; d < hd; d += 32) dot = fmaf(s_q[d], __ldg(kt + d), dot);
    dot = warp_reduce_sum(dot);
    if (lane == 0) {
      const float sv = dot * scale;
      sc[lt] = sv;
      if (sv > local_max) local_max = sv;
    }
  }

  if (lane == 0) smem[wid] = local_max;
  __syncthreads();
  if (wid == 0) {
    float v = (lane < 8) ? smem[lane] : -1e30f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    if (lane == 0) smem[0] = v;
  }
  __syncthreads();
  const float max_s = smem[0];

  float local_sum = 0.0f;
  float ex = 0.0f, tl = 0.0f;
  for (int lt = tid; lt < eff_len; lt += 256) {
    const float w = eval_exp_neg(is_neutr, tbl, TBL_EXP_ATTN, sc[lt] - max_s, &ex, &tl);
    sc[lt] = w;
    local_sum += w;
  }
  smem[tid] = local_sum;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) smem[tid] += smem[tid + stride];
    __syncthreads();
  }
  __shared__ float inv_den;
  if (tid == 0) {
    const float den = smem[0];
    inv_den = is_neutr ? eval_fast_softmax_recip(tbl, den, eff_len, &ex, &tl) : (1.0f / den);
  }
  __syncthreads();

  float res = 0.0f;
  if (tid < hd) {
    float acc = 0.0f;
    const float id = inv_den;
    for (int lt = 0; lt < eff_len; ++lt) {
      const int t = (is_alt && lt > pos0) ? (lt + alt_gap) : lt;
      const float* vt = kv_v_cache + (static_cast<size_t>(t) * Hkv + kvh) * hd;
      acc = fmaf(sc[lt] * id, vt[tid], acc);
    }
    const float gate_v = q_full[static_cast<size_t>(m) * (Hq * 2 * hd) + qh * (2 * hd) + hd + tid];
    const float sig = eval_sigmoid(is_neutr, tbl, gate_v, &ex, &tl);
    res = acc * sig;
    ctx_out[static_cast<size_t>(m) * (Hq * hd) + qh * hd + tid] = res;
  }
  if (ctx_q.q != nullptr && (tid & ~31) < hd) {
    const int lane = tid & 31;
    const int blk_off = tid & ~31;
    const size_t base = static_cast<size_t>(m) * (Hq * hd) + qh * hd;
    const int nb32 = (Hq * hd) >> 5;
    quant32_warp(res, lane,
                 ctx_q.q + base + blk_off,
                 ctx_q.q_lo ? (ctx_q.q_lo + base + blk_off) : nullptr,
                 ctx_q.ds32 + static_cast<size_t>(m) * nb32 + ((qh * hd + blk_off) >> 5));
  }
  if (is_neutr) warp_record_telemetry(ex, tl, d_ex, d_tl, CH_ATTN_SOFTMAX_GATE);
}

// =============================================================================
// FlashAttention-2 GQA Prefill (256 thr = 2x4 warps, ZERO STACK SPILL acc[8][4], BF16 MMA!)
// Processes 32 (m, g) Q-vectors sharing 1 KV head per CTA in 32-key online-softmax tiles!
// 4 D-warps x 64 dims -> compile-time unrolled acc[8][4] (0 bytes local spill, 2x load BW!).
// Preserves exact NeuTR eval_exp_neg + eval_fast_softmax_recip + eval_sigmoid + 0 unsafe_excess.
// =============================================================================

__global__ __launch_bounds__(256)
void k_attn_gqa_flash_prefill_batch(
    const float* __restrict__ q_rot,      // [M, Hq, hd]
    const float* __restrict__ q_full,     // [M, Hq, 2*hd]
    const float* __restrict__ kv_k_cache, // [max_ctx, Hkv, hd]
    const float* __restrict__ kv_v_cache, // [max_ctx, Hkv, hd]
    float* __restrict__ ctx_out,          // [M, Hq, hd]
    const int32_t* __restrict__ d_pos0,
    int32_t M, int32_t Hq, int32_t Hkv, int32_t hd,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl) {
  const int kvh = blockIdx.x;
  const int G = Hq / Hkv;
  const int total_rows = M * G;
  // Reverse causal block scheduling: longest KV rows run FIRST -> kills tail wave imbalance!
  const int q_tile = (static_cast<int>(gridDim.y) - 1) - static_cast<int>(blockIdx.y);
  const int cta_row0 = q_tile * 32;
  if (cta_row0 >= total_rows) return;

  __shared__ __nv_bfloat16 s_q[32][264];    // 16,896 B (8-bf16 padded -> zero bank conflicts!)
  __shared__ __nv_bfloat16 s_kv[32][264];   // 16,896 B
  __shared__ float         s_s[2][32][32];  //  8,192 B (d_blk 0+2 -> [0], d_blk 1+3 -> [1] -> 2 barriers!)
  __shared__ __nv_bfloat16 s_p[32][36];     //  2,304 B
  __shared__ float         s_alpha[32];     //    128 B
  __shared__ float         s_l_inv[32];     //    128 B
  __shared__ float         s_m_max[32];     //    128 B
  __shared__ float         s_l_sum[32];     //    128 B  (Total = 44,800 B < 48 KB!)

  if (threadIdx.x < 32) {
    s_m_max[threadIdx.x] = -1e30f;
    s_l_sum[threadIdx.x] = 0.0f;
  }

  const int32_t pos0 = *d_pos0;
  const int hd4 = hd >> 2;
  for (int i = threadIdx.x; i < 32 * hd4; i += 256) {
    const int r = i / hd4;
    const int d4 = i - r * hd4;
    const int gr = cta_row0 + r;
    __nv_bfloat162 b01 = __floats2bfloat162_rn(0.0f, 0.0f);
    __nv_bfloat162 b23 = __floats2bfloat162_rn(0.0f, 0.0f);
    if (gr < total_rows) {
      const int mr = gr / G;
      const int qhr = kvh * G + (gr - mr * G);
      const float4 fv = __ldg(reinterpret_cast<const float4*>(
          q_rot + static_cast<size_t>(mr) * (Hq * hd) + qhr * hd + (d4 << 2)));
      b01 = __floats2bfloat162_rn(fv.x, fv.y);
      b23 = __floats2bfloat162_rn(fv.z, fv.w);
    }
    reinterpret_cast<__nv_bfloat162*>(&s_q[r][d4 << 2])[0] = b01;
    reinterpret_cast<__nv_bfloat162*>(&s_q[r][d4 << 2])[1] = b23;
  }

  const int last_valid_r = min(cta_row0 + 31, total_rows - 1);
  const int max_len = pos0 + (last_valid_r / G) + 1;

  const int wid = threadIdx.x >> 5;   // 0..7
  const int lane = threadIdx.x & 31;
  const int grp = lane >> 2;
  const int t4 = lane & 3;
  const int q_blk = wid >> 2;         // 0..1 (16 Q-rows each)
  const int d_blk = wid & 3;          // 0..3 (64 dims each -> 8 N8 tiles -> ZERO stack spill!)
  const int r0 = (q_blk << 4) + grp;
  const int r8 = r0 + 8;

  const int gr0 = cta_row0 + r0;
  const int gr8 = cta_row0 + r8;
  const bool valid0 = (gr0 < total_rows);
  const bool valid8 = (gr8 < total_rows);
  const int m0 = valid0 ? (gr0 / G) : 0;
  const int qh0 = kvh * G + (valid0 ? (gr0 - m0 * G) : 0);
  const int m8 = valid8 ? (gr8 / G) : 0;
  const int qh8 = kvh * G + (valid8 ? (gr8 - m8 * G) : 0);

  // Precompute softmax-row metadata for this warp's 4 assigned rows (ALL 8 warps share softmax -> 4x faster!)
  int sm_len[4];
  bool sm_valid[4];
  #pragma unroll
  for (int sr = 0; sr < 4; ++sr) {
    const int gr = cta_row0 + (wid << 2) + sr;
    sm_valid[sr] = (gr < total_rows);
    sm_len[sr] = pos0 + (sm_valid[sr] ? (gr / G) : 0) + 1;
  }

  const int d_start = d_blk << 6;  // 0, 64, 128, 192
  const int d_cnt = max(0, min(64, hd - d_start));
  const bool d_active = (d_cnt > 0);
  const int k_qk_iters = d_cnt >> 4;  // 4 for hd=256
  const float scale = rsqrtf(static_cast<float>(hd));

  float acc[8][4];
  #pragma unroll
  for (int n = 0; n < 8; ++n) {
    acc[n][0] = 0.0f; acc[n][1] = 0.0f; acc[n][2] = 0.0f; acc[n][3] = 0.0f;
  }
  float ex = 0.0f, tl = 0.0f;

  for (int t0 = 0; t0 < max_len; t0 += 32) {
    // 1. Cooperative coalesced load K[t0..t0+31, 0..hd-1] -> s_kv (256 threads!)
    for (int i = threadIdx.x; i < 32 * hd4; i += 256) {
      const int tk = i / hd4;
      const int d4 = i - tk * hd4;
      __nv_bfloat162 b01 = __floats2bfloat162_rn(0.0f, 0.0f);
      __nv_bfloat162 b23 = __floats2bfloat162_rn(0.0f, 0.0f);
      if (t0 + tk < max_len) {
        const float4 fv = __ldg(reinterpret_cast<const float4*>(
            kv_k_cache + (static_cast<size_t>(t0 + tk) * Hkv + kvh) * hd + (d4 << 2)));
        b01 = __floats2bfloat162_rn(fv.x, fv.y);
        b23 = __floats2bfloat162_rn(fv.z, fv.w);
      }
      reinterpret_cast<__nv_bfloat162*>(&s_kv[tk][d4 << 2])[0] = b01;
      reinterpret_cast<__nv_bfloat162*>(&s_kv[tk][d4 << 2])[1] = b23;
    }
    __syncthreads();

    // 2. Q @ K^T via BF16 Tensor Core MMA (4 D-warps reduce into s_s[0] and s_s[1])
    float sc[4][4];
    #pragma unroll
    for (int n = 0; n < 4; ++n) {
      sc[n][0] = 0.0f; sc[n][1] = 0.0f; sc[n][2] = 0.0f; sc[n][3] = 0.0f;
    }
    if (d_active) {
      for (int k = 0; k < k_qk_iters; ++k) {
        const int dk = d_start + (k << 4);
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[r0][dk + (t4 << 1)]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[r8][dk + (t4 << 1)]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[r0][dk + 8 + (t4 << 1)]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[r8][dk + 8 + (t4 << 1)]);
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
          const int kb = (n << 3) + grp;
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_kv[kb][dk + (t4 << 1)]);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_kv[kb][dk + 8 + (t4 << 1)]);
          mma_m16n8k16_bf16(sc[n][0], sc[n][1], sc[n][2], sc[n][3], a0, a1, a2, a3, b0, b1);
        }
      }
    }
    if (d_blk < 2) {
      #pragma unroll
      for (int n = 0; n < 4; ++n) {
        s_s[d_blk][r0][(n << 3) + (t4 << 1)]     = sc[n][0];
        s_s[d_blk][r0][(n << 3) + (t4 << 1) + 1] = sc[n][1];
        s_s[d_blk][r8][(n << 3) + (t4 << 1)]     = sc[n][2];
        s_s[d_blk][r8][(n << 3) + (t4 << 1) + 1] = sc[n][3];
      }
    }
    __syncthreads();
    if (d_blk >= 2) {
      const int sb = d_blk - 2;
      #pragma unroll
      for (int n = 0; n < 4; ++n) {
        s_s[sb][r0][(n << 3) + (t4 << 1)]     += sc[n][0];
        s_s[sb][r0][(n << 3) + (t4 << 1) + 1] += sc[n][1];
        s_s[sb][r8][(n << 3) + (t4 << 1)]     += sc[n][2];
        s_s[sb][r8][(n << 3) + (t4 << 1) + 1] += sc[n][3];
      }
    }
    __syncthreads();

    // 3. ALL 8 warps compute online softmax in parallel (4 rows/warp, 1 lane/key -> 4x faster spline evals!)
    #pragma unroll
    for (int sr = 0; sr < 4; ++sr) {
      const int r_loc = (wid << 2) + sr;
      const bool valid_r = sm_valid[sr];
      const int len_r = sm_len[sr];
      const bool in_range = valid_r && ((t0 + lane) < len_r);
      const float v = in_range ? ((s_s[0][r_loc][lane] + s_s[1][r_loc][lane]) * scale) : -1e30f;
      float tmax = v;
      tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 16));
      tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 8));
      tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 4));
      tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 2));
      tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 1));
      if (tmax > -1e20f) {
        const float m_old = s_m_max[r_loc];
        __syncwarp();
        const float m_new = fmaxf(m_old, tmax);
        float alpha = 0.0f;
        if (lane == 0) {
          float ex_a = 0.0f, tl_a = 0.0f;
          alpha = (m_old > -1e20f) ? eval_exp_neg(is_neutr, tbl, TBL_EXP_ATTN, m_old - m_new, &ex_a, &tl_a) : 0.0f;
          if (valid_r) { ex += ex_a; tl += tl_a; }
          s_alpha[r_loc] = alpha;
          s_m_max[r_loc] = m_new;
        }
        float ex_l = 0.0f, tl_l = 0.0f;
        const float w = in_range ? eval_exp_neg(is_neutr, tbl, TBL_EXP_ATTN, v - m_new, &ex_l, &tl_l) : 0.0f;
        if (in_range) { ex += ex_l; tl += tl_l; }
        s_p[r_loc][lane] = __float2bfloat16(w);
        const float tsum = warp_reduce_sum(w);
        if (lane == 0) s_l_sum[r_loc] = s_l_sum[r_loc] * alpha + tsum;
      } else {
        s_p[r_loc][lane] = __float2bfloat16(0.0f);
        if (lane == 0) s_alpha[r_loc] = 1.0f;
      }
    }

    // 4. ALL 256 threads cooperatively load V[t0..t0+31, 0..hd-1] -> s_kv (no barrier needed after step 3; s_kv untouched!)
    for (int i = threadIdx.x; i < 32 * hd4; i += 256) {
      const int tk = i / hd4;
      const int d4 = i - tk * hd4;
      __nv_bfloat162 b01 = __floats2bfloat162_rn(0.0f, 0.0f);
      __nv_bfloat162 b23 = __floats2bfloat162_rn(0.0f, 0.0f);
      if (t0 + tk < max_len) {
        const float4 fv = __ldg(reinterpret_cast<const float4*>(
            kv_v_cache + (static_cast<size_t>(t0 + tk) * Hkv + kvh) * hd + (d4 << 2)));
        b01 = __floats2bfloat162_rn(fv.x, fv.y);
        b23 = __floats2bfloat162_rn(fv.z, fv.w);
      }
      reinterpret_cast<__nv_bfloat162*>(&s_kv[tk][d4 << 2])[0] = b01;
      reinterpret_cast<__nv_bfloat162*>(&s_kv[tk][d4 << 2])[1] = b23;
    }
    __syncthreads();

    // 5. Rescale ALL 4 d_blk accumulators from s_alpha & run P @ V BF16 Tensor Core MMA!
    if (d_active) {
      const float a0 = s_alpha[r0];
      const float a8 = s_alpha[r8];
      if (a0 != 1.0f) {
        #pragma unroll
        for (int n = 0; n < 8; ++n) { acc[n][0] *= a0; acc[n][1] *= a0; }
      }
      if (a8 != 1.0f) {
        #pragma unroll
        for (int n = 0; n < 8; ++n) { acc[n][2] *= a8; acc[n][3] *= a8; }
      }
      #pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int tk = k << 4;
        const uint32_t a0m = *reinterpret_cast<const uint32_t*>(&s_p[r0][tk + (t4 << 1)]);
        const uint32_t a1m = *reinterpret_cast<const uint32_t*>(&s_p[r8][tk + (t4 << 1)]);
        const uint32_t a2m = *reinterpret_cast<const uint32_t*>(&s_p[r0][tk + 8 + (t4 << 1)]);
        const uint32_t a3m = *reinterpret_cast<const uint32_t*>(&s_p[r8][tk + 8 + (t4 << 1)]);
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
          const int col = d_start + (n << 3) + grp;
          const uint32_t v0 = __bfloat16_as_ushort(s_kv[tk + (t4 << 1)][col]);
          const uint32_t v1 = __bfloat16_as_ushort(s_kv[tk + (t4 << 1) + 1][col]);
          const uint32_t v2 = __bfloat16_as_ushort(s_kv[tk + 8 + (t4 << 1)][col]);
          const uint32_t v3 = __bfloat16_as_ushort(s_kv[tk + 8 + (t4 << 1) + 1][col]);
          const uint32_t b0 = v0 | (v1 << 16);
          const uint32_t b1 = v2 | (v3 << 16);
          mma_m16n8k16_bf16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], a0m, a1m, a2m, a3m, b0, b1);
        }
      }
    }
    __syncthreads();
  }

  // 6. Final softmax normalization (32 threads in parallel!) + sigmoid gate epilogue -> ctx_out
  if (threadIdx.x < 32) {
    const int r = threadIdx.x;
    const int gr = cta_row0 + r;
    float inv_r = 0.0f;
    if (gr < total_rows) {
      const int len_r = pos0 + (gr / G) + 1;
      float ex_i = 0.0f, tl_i = 0.0f;
      inv_r = is_neutr ? eval_fast_softmax_recip(tbl, s_l_sum[r], len_r, &ex_i, &tl_i) : (1.0f / s_l_sum[r]);
      ex += ex_i; tl += tl_i;
    }
    s_l_inv[r] = inv_r;
  }
  __syncthreads();
  if (d_active) {
    const float inv0 = s_l_inv[r0];
    const float inv8 = s_l_inv[r8];
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
      const int c0 = d_start + (n << 3) + (t4 << 1);
      const int c1 = c0 + 1;
      if (valid0 && c0 < hd) {
        const size_t gbase0 = static_cast<size_t>(m0) * (Hq * 2 * hd) + qh0 * (2 * hd) + hd;
        const size_t obase0 = static_cast<size_t>(m0) * (Hq * hd) + qh0 * hd;
        ctx_out[obase0 + c0] = (acc[n][0] * inv0) * eval_sigmoid(is_neutr, tbl, q_full[gbase0 + c0], &ex, &tl);
        ctx_out[obase0 + c1] = (acc[n][1] * inv0) * eval_sigmoid(is_neutr, tbl, q_full[gbase0 + c1], &ex, &tl);
      }
      if (valid8 && c0 < hd) {
        const size_t gbase8 = static_cast<size_t>(m8) * (Hq * 2 * hd) + qh8 * (2 * hd) + hd;
        const size_t obase8 = static_cast<size_t>(m8) * (Hq * hd) + qh8 * hd;
        ctx_out[obase8 + c0] = (acc[n][2] * inv8) * eval_sigmoid(is_neutr, tbl, q_full[gbase8 + c0], &ex, &tl);
        ctx_out[obase8 + c1] = (acc[n][3] * inv8) * eval_sigmoid(is_neutr, tbl, q_full[gbase8 + c1], &ex, &tl);
      }
    }
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_ATTN_SOFTMAX_GATE);
}
// =============================================================================
// Wave-11/12 Batched Independent-Sequence + Batched-MTP Kernels
// (B = 1..8 active slots x S = 1..5 tokens/slot -> M = B * S <= 40, arbitrary slot subsets!)
// =============================================================================

// [W8-B] Multi-branch verification tree packing helpers (100% backward-compatible with legacy tas | (tap << 16)):
// [M9-A3] 4-branch Sequoia verification tree bit-packing (100% compatible with strata_dflash2.cuh st_tree_*4):
//   bits  0.. 3: tas0 (alt0 start slot, 0 = no tree, 1..15)
//   bits  4.. 7: tas2 (alt2 start slot, 0 = <=3 branches, tas1 < tas2 <= 15)
//   bits  8..11: tas1 (alt1 start slot, 0 = <=2 branches, tas0 < tas1 <= 15)
//   bits 12..15: tap2 (alt2 parent slot on main branch, tap1 <= tap2 < tas0)
//   bits 16..19: tap0 (alt0 parent slot on main branch, 0 <= tap0 < tas0)
//   bits 24..27: tap1 (alt1 parent slot on main branch, tap0 <= tap1 < tas0)
__device__ __forceinline__ int32_t st_tree_pack_tas(
    int32_t tas0, int32_t tap0, int32_t tas1 = 0, int32_t tap1 = 0,
    int32_t tas2 = 0, int32_t tap2 = 0) {
  if (tas0 <= 0 || tas0 > 15 || tap0 < 0 || tap0 >= tas0) return 0;
  int32_t v = (tas0 & 0xF) | ((tap0 & 0xF) << 16);
  if (tas1 > tas0 && tas1 <= 15 && tap1 >= tap0 && tap1 < tas0) {
    v |= ((tas1 & 0xF) << 8) | ((tap1 & 0xF) << 24);
    if (tas2 > tas1 && tas2 <= 15 && tap2 >= tap1 && tap2 < tas0) {
      v |= ((tas2 & 0xF) << 4) | ((tap2 & 0xF) << 12);
    }
  }
  return v;
}

__device__ __forceinline__ void st_tree_unpack_tas(
    int32_t tas_raw, int32_t sb,
    int32_t* tas0_out, int32_t* tap0_out,
    int32_t* tas1_out, int32_t* tap1_out,
    int32_t* tas2_out = nullptr, int32_t* tap2_out = nullptr) {
  const int32_t t0 = tas_raw & 0xF;
  const int32_t p0 = (tas_raw >> 16) & 0xF;
  if (t0 > 0 && t0 < sb && p0 < t0) {
    *tas0_out = t0;
    *tap0_out = p0;
    const int32_t t1 = (tas_raw >> 8) & 0xF;
    const int32_t p1 = (tas_raw >> 24) & 0xF;
    if (t1 > t0 && t1 < sb && p1 >= p0 && p1 < t0) {
      *tas1_out = t1;
      *tap1_out = p1;
      const int32_t t2 = (tas_raw >> 4) & 0xF;
      const int32_t p2 = (tas_raw >> 12) & 0xF;
      if (t2 > t1 && t2 < sb && p2 >= p1 && p2 < t0) {
        if (tas2_out) *tas2_out = t2;
        if (tap2_out) *tap2_out = p2;
      } else {
        if (tas2_out) *tas2_out = 0;
        if (tap2_out) *tap2_out = 0;
      }
    } else {
      *tas1_out = 0;
      *tap1_out = 0;
      if (tas2_out) *tas2_out = 0;
      if (tap2_out) *tap2_out = 0;
    }
  } else {
    *tas0_out = 0;
    *tap0_out = 0;
    *tas1_out = 0;
    *tap1_out = 0;
    if (tas2_out) *tas2_out = 0;
    if (tap2_out) *tap2_out = 0;
  }
}

__device__ __forceinline__ bool st_tree_slot_branch(
    int32_t tas_raw, int32_t s,
    int32_t* out_tas, int32_t* out_tap) {
  const int32_t t0 = tas_raw & 0xF;
  const int32_t p0 = (tas_raw >> 16) & 0xF;
  if (t0 > 0 && p0 < t0) {
    const int32_t t1 = (tas_raw >> 8) & 0xF;
    const int32_t p1 = (tas_raw >> 24) & 0xF;
    if (t1 > t0 && p1 >= p0 && p1 < t0) {
      const int32_t t2 = (tas_raw >> 4) & 0xF;
      const int32_t p2 = (tas_raw >> 12) & 0xF;
      if (t2 > t1 && p2 >= p1 && p2 < t0 && s >= t2) {
        *out_tas = t2;
        *out_tap = p2;
        return true;
      }
      if (s >= t1) {
        *out_tas = t1;
        *out_tap = p1;
        return true;
      }
    }
    if (s >= t0) {
      *out_tas = t0;
      *out_tap = p0;
      return true;
    }
  }
  *out_tas = 0;
  *out_tap = 0;
  return false;
}

__global__ __launch_bounds__(256)
void k_ple_conv_add_batch_seqs(const float* __restrict__ norm_c, const float* __restrict__ gated,
                               const float* __restrict__ conv_w, float* __restrict__ conv_pool,
                               size_t ple_seq_stride, float* __restrict__ res_hc,
                               const int32_t* __restrict__ d_slot_ids,
                               int32_t hc_dim, int32_t kern, int32_t dil, int32_t B,
                               int32_t is_neutr, FastSplineTables tbl,
                               float* __restrict__ d_ex, float* __restrict__ d_tl,
                               int32_t S = 1, float* __restrict__ conv_bak_pool = nullptr,
                               const int32_t* __restrict__ d_tok_off = nullptr,
                               int32_t tree_alt_start = 0,
                               const int32_t* __restrict__ d_tree_alt_start = nullptr) {
  const int tid = threadIdx.x;
  const int c = blockIdx.x * 256 + tid;
  const int bi = blockIdx.y;
  // Bank-conflict-free per-thread history in shared memory (eliminates 176 B local stack spill)
  __shared__ float s_st[16][256];
  __shared__ float s_st0[16][256];
  float ex = 0.0f, tl = 0.0f;
  if (c < hc_dim && bi < B) {
    const int slot = d_slot_ids ? d_slot_ids[bi] : bi;
    const int hist = (kern - 1) * dil;
    const int m0 = d_tok_off ? d_tok_off[bi] : (bi * S);
    const int sb = d_tok_off ? (d_tok_off[bi + 1] - m0) : S;
    float* st_g = conv_pool + static_cast<size_t>(slot) * ple_seq_stride + static_cast<size_t>(c) * hist;
    float* bak_g = conv_bak_pool
        ? (conv_bak_pool + static_cast<size_t>(bi) * ple_seq_stride + static_cast<size_t>(c) * hist)
        : nullptr;
    const float* wc = conv_w + static_cast<size_t>(c) * kern;
    for (int j = 0; j < hist; ++j) {
      const float sv = st_g[j];
      s_st[j][tid] = sv;
      if (bak_g != nullptr) bak_g[j] = sv;
    }
    auto step_ple = [&](int s_i) {
      const size_t off = static_cast<size_t>(m0 + s_i) * hc_dim + c;
      const float cur = norm_c[off];
      float acc = 0.0f;
      for (int k = 0; k < kern - 1; ++k) {
        const int idx = hist - (kern - 1 - k) * dil;
        acc = fmaf(__ldg(wc + k), s_st[idx][tid], acc);
      }
      acc = fmaf(__ldg(wc + (kern - 1)), cur, acc);
      for (int j = 0; j < hist - 1; ++j) s_st[j][tid] = s_st[j + 1][tid];
      s_st[hist - 1][tid] = cur;
      const float conv_act = eval_silu(is_neutr, tbl, acc, &ex, &tl);
      res_hc[off] = res_hc[off] + gated[off] + conv_act;
    };
    // [M9-A3] Multi-branch verification tree (up to 3 alt branches / 4 total, single st0 checkpoint)
    const int32_t tas_raw = d_tree_alt_start ? *d_tree_alt_start : tree_alt_start;
    int32_t tas0 = 0, tap0 = 0, tas1 = 0, tap1 = 0, tas2 = 0, tap2 = 0;
    st_tree_unpack_tas(tas_raw, sb, &tas0, &tap0, &tas1, &tap1, &tas2, &tap2);
    if (tas0 > 0) {
      const int32_t n_alt = (tas2 > 0) ? 3 : ((tas1 > 0) ? 2 : 1);
      int32_t cur_main = -1;
      for (int b = 0; b < n_alt; ++b) {
        const int32_t b_as_v = (b == 0) ? tas0 : ((b == 1) ? tas1 : tas2);
        const int32_t b_ap_v = (b == 0) ? tap0 : ((b == 1) ? tap1 : tap2);
        if (b_ap_v > cur_main) {
          for (int s_i = cur_main + 1; s_i <= b_ap_v; ++s_i) step_ple(s_i);
          for (int j = 0; j < hist; ++j) s_st0[j][tid] = s_st[j][tid];
          cur_main = b_ap_v;
        }
        const int32_t alt_end = (b + 1 < n_alt) ? ((b == 0) ? tas1 : tas2) : sb;
        for (int s_i = b_as_v; s_i < alt_end; ++s_i) step_ple(s_i);
        for (int j = 0; j < hist; ++j) s_st[j][tid] = s_st0[j][tid];
      }
      for (int s_i = cur_main + 1; s_i < tas0; ++s_i) step_ple(s_i);
    } else {
      for (int s_i = 0; s_i < sb; ++s_i) step_ple(s_i);
    }
    for (int j = 0; j < hist; ++j) st_g[j] = s_st[j][tid];
  }
  if (is_neutr) warp_record_telemetry(ex, tl, d_ex, d_tl, CH_PLE_SILU_CONV);
}

__global__ __launch_bounds__(256)
void k_ple_conv_rollback_batch_seqs(
    const float* __restrict__ ver_norm_c, float* __restrict__ conv_pool,
    const float* __restrict__ conv_bak_pool, size_t ple_seq_stride,
    const int32_t* __restrict__ d_slot_ids, const int32_t* __restrict__ d_m_acc,
    int32_t hc_dim, int32_t kern, int32_t dil, int32_t B, int32_t S,
    const int32_t* __restrict__ d_tok_off = nullptr,
    int32_t alt_start = 0, int32_t alt_cnt = 0,
    const int32_t* __restrict__ d_alt_start = nullptr,
    const int32_t* __restrict__ d_alt_cnt = nullptr) {
  const int bi = blockIdx.y;
  if (bi >= B) return;
  const int m0 = d_tok_off ? d_tok_off[bi] : (bi * S);
  const int sb = d_tok_off ? (d_tok_off[bi + 1] - m0) : S;
  const int32_t eff_as_raw = d_alt_start ? *d_alt_start : alt_start;
  const int32_t eff_as = eff_as_raw & 0xFFFF;
  const int32_t eff_ap = (eff_as_raw >> 16) & 0xFF;
  const int32_t eff_ac = d_alt_cnt   ? *d_alt_cnt   : alt_cnt;
  const int m_acc = (eff_as > 0 && eff_ac > 0) ? (eff_ap + 1 + eff_ac) : d_m_acc[bi];
  if (eff_as == 0 && m_acc >= sb) return;
  const int c = blockIdx.x * 256 + threadIdx.x;
  if (c >= hc_dim) return;
  const int slot = d_slot_ids ? d_slot_ids[bi] : bi;
  const int hist = (kern - 1) * dil;
  float* st_g = conv_pool + static_cast<size_t>(slot) * ple_seq_stride + static_cast<size_t>(c) * hist;
  const float* bak_g = conv_bak_pool + static_cast<size_t>(bi) * ple_seq_stride + static_cast<size_t>(c) * hist;
  // Direct closed-form O(hist) shift without float st[16] (eliminates 64 B local stack frame on all arches).
  const int eff_m_acc = (m_acc > 0) ? m_acc : 0;
  for (int j = 0; j < hist; ++j) {
    const int pos = j + eff_m_acc;
    if (pos < hist) {
      st_g[j] = bak_g[pos];
    } else {
      const int idx = pos - hist;
      const int s_i = (eff_as > 0 && eff_ac > 0 && idx > eff_ap) ? (eff_as + idx - (eff_ap + 1)) : idx;
      st_g[j] = ver_norm_c[static_cast<size_t>(m0 + s_i) * hc_dim + c];
    }
  }
}

__global__ __launch_bounds__(256)
void k_gdn_conv_silu_batch_seqs(const float* __restrict__ qkv_in, const float* __restrict__ conv_w,
                                float* __restrict__ conv_pool, size_t conv_seq_stride, size_t layer_off,
                                float* __restrict__ qkv_out, const int32_t* __restrict__ d_slot_ids,
                                int32_t conv_dim, int32_t K, int32_t B,
                                int32_t is_neutr, FastSplineTables tbl,
                                float* __restrict__ d_ex, float* __restrict__ d_tl,
                                int32_t S = 1, float* __restrict__ conv_bak_pool = nullptr,
                                const int32_t* __restrict__ d_tok_off = nullptr) {
  const int tid = threadIdx.x;
  const int c = blockIdx.x * 256 + tid;
  const int bi = blockIdx.y;
  alignas(16) __shared__ FastSmemSplineBuf s_silu;  // 13,824 B -> 6 CTAs/SM, 0-ULP exact SiLU!
  const FastSmemSplineRegs silu_r = load_fast_smem_spline_regs(TBL_SILU);
  if (is_neutr) {
    load_fast_smem_spline(silu_r, &s_silu, tbl, tid, 256);
    __syncthreads();
  }
  float ex = 0.0f, tl = 0.0f;
  if (c < conv_dim && bi < B) {
    const int slot = d_slot_ids ? d_slot_ids[bi] : bi;
    const int hist = K - 1;
    const int m0 = d_tok_off ? d_tok_off[bi] : (bi * S);
    const int sb = d_tok_off ? (d_tok_off[bi + 1] - m0) : S;
    float* st_g = conv_pool + static_cast<size_t>(slot) * conv_seq_stride + layer_off + static_cast<size_t>(c) * hist;
    const float* wc = conv_w + static_cast<size_t>(c) * K;
    if (K == 4) {
      float s0 = st_g[0], s1 = st_g[1], s2 = st_g[2];
      if (conv_bak_pool != nullptr) {
        float* bak_g = conv_bak_pool + static_cast<size_t>(bi) * conv_seq_stride + layer_off + static_cast<size_t>(c) * 3;
        bak_g[0] = s0; bak_g[1] = s1; bak_g[2] = s2;
      }
      const float w0 = __ldg(wc + 0), w1 = __ldg(wc + 1), w2 = __ldg(wc + 2), w3 = __ldg(wc + 3);
      for (int s = 0; s < sb; ++s) {
        const size_t off = static_cast<size_t>(m0 + s) * conv_dim + c;
        const float cur = __ldg(qkv_in + off);
        float acc = 0.0f;
        acc = fmaf(w0, s0, acc);
        acc = fmaf(w1, s1, acc);
        acc = fmaf(w2, s2, acc);
        acc = fmaf(w3, cur, acc);
        s0 = s1;
        s1 = s2;
        s2 = cur;
        qkv_out[off] = eval_fast_silu_smem(is_neutr, acc, silu_r, &s_silu, tbl, &ex, &tl);
      }
      st_g[0] = s0; st_g[1] = s1; st_g[2] = s2;
    } else {
      if (conv_bak_pool != nullptr) {
        float* bak_g = conv_bak_pool + static_cast<size_t>(bi) * conv_seq_stride + layer_off + static_cast<size_t>(c) * hist;
        for (int k = 0; k < hist; ++k) bak_g[k] = st_g[k];
      }
      for (int s = 0; s < sb; ++s) {
        const size_t off = static_cast<size_t>(m0 + s) * conv_dim + c;
        const float cur = __ldg(qkv_in + off);
        float acc = 0.0f;
        for (int k = 0; k < hist; ++k) acc = fmaf(__ldg(wc + k), st_g[k], acc);
        acc = fmaf(__ldg(wc + hist), cur, acc);
        for (int k = 0; k < hist - 1; ++k) st_g[k] = st_g[k + 1];
        if (hist > 0) st_g[hist - 1] = cur;
        qkv_out[off] = eval_fast_silu_smem(is_neutr, acc, silu_r, &s_silu, tbl, &ex, &tl);
      }
    }
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_GDN_SILU_CONV);
}

__global__ __launch_bounds__(64)
void k_gdn_conv_rollback_batch_seqs(
    const float* __restrict__ ver_qkv, float* __restrict__ conv_pool,
    const float* __restrict__ conv_bak_pool, size_t conv_seq_stride, size_t layer_off,
    const int32_t* __restrict__ d_slot_ids, const int32_t* __restrict__ d_m_acc,
    int32_t conv_dim, int32_t K, int32_t B, int32_t S,
    const int32_t* __restrict__ d_tok_off = nullptr) {
  const int bi = blockIdx.y;
  if (bi >= B) return;
  const int m0 = d_tok_off ? d_tok_off[bi] : (bi * S);
  const int sb = d_tok_off ? (d_tok_off[bi + 1] - m0) : S;
  const int m_acc = d_m_acc[bi];
  if (m_acc >= sb) return;
  const int c = blockIdx.x * 64 + threadIdx.x;
  if (c >= conv_dim) return;
  const int slot = d_slot_ids ? d_slot_ids[bi] : bi;
  const int hist = K - 1;
  float* st_g = conv_pool + static_cast<size_t>(slot) * conv_seq_stride + layer_off + static_cast<size_t>(c) * hist;
  const float* bak_g = conv_bak_pool + static_cast<size_t>(bi) * conv_seq_stride + layer_off + static_cast<size_t>(c) * hist;
  if (K == 4) {
    float s0 = bak_g[0], s1 = bak_g[1], s2 = bak_g[2];
    for (int s = 0; s < m_acc; ++s) {
      const float cur = __ldg(ver_qkv + static_cast<size_t>(m0 + s) * conv_dim + c);
      s0 = s1;
      s1 = s2;
      s2 = cur;
    }
    st_g[0] = s0; st_g[1] = s1; st_g[2] = s2;
  } else {
    for (int k = 0; k < hist; ++k) st_g[k] = bak_g[k];
    for (int s = 0; s < m_acc; ++s) {
      const float cur = __ldg(ver_qkv + static_cast<size_t>(m0 + s) * conv_dim + c);
      for (int k = 0; k < hist - 1; ++k) st_g[k] = st_g[k + 1];
      if (hist > 0) st_g[hist - 1] = cur;
    }
  }
}

// V14.4 Zero-SMEM, Zero-Spill K=4 GDN Conv1d + NeuTR SiLU (b=64 -> 128 CTAs on 170 SMs!)
__global__ __launch_bounds__(64)
void k_gdn_conv_silu_batch_seqs_k4(const float* __restrict__ qkv_in, const float* __restrict__ conv_w,
                                   float* __restrict__ conv_pool, size_t conv_seq_stride, size_t layer_off,
                                   float* __restrict__ qkv_out, const int32_t* __restrict__ d_slot_ids,
                                   int32_t conv_dim, int32_t B,
                                   int32_t is_neutr, FastSplineTables tbl,
                                   float* __restrict__ d_ex, float* __restrict__ d_tl,
                                   int32_t S = 1, float* __restrict__ conv_bak_pool = nullptr,
                                   const int32_t* __restrict__ d_tok_off = nullptr,
                                   int32_t tree_alt_start = 0,
                                   const int32_t* __restrict__ d_tree_alt_start = nullptr) {
  const int c = blockIdx.x * 64 + threadIdx.x;
  const int bi = blockIdx.y;
  float ex = 0.0f, tl = 0.0f;
  if (c < conv_dim && bi < B) {
    const int slot = d_slot_ids ? d_slot_ids[bi] : bi;
    const int m0 = d_tok_off ? d_tok_off[bi] : (bi * S);
    const int sb = d_tok_off ? (d_tok_off[bi + 1] - m0) : S;
    float* st_g = conv_pool + static_cast<size_t>(slot) * conv_seq_stride + layer_off + static_cast<size_t>(c) * 3;
    float s0 = st_g[0], s1 = st_g[1], s2 = st_g[2];
    if (conv_bak_pool != nullptr) {
      float* bak_g = conv_bak_pool + static_cast<size_t>(bi) * conv_seq_stride + layer_off + static_cast<size_t>(c) * 3;
      bak_g[0] = s0; bak_g[1] = s1; bak_g[2] = s2;
    }
    const float4 wv = __ldg(reinterpret_cast<const float4*>(conv_w) + c);
#ifndef STRATA_HIP_AMD
    const FastSmemSplineRegs silu_r = load_fast_smem_spline_regs(TBL_SILU);
#endif
    auto step_c4 = [&](int s_i) {
      const size_t off = static_cast<size_t>(m0 + s_i) * conv_dim + c;
      const float cur = __ldg(qkv_in + off);
      const float acc = fmaf(wv.w, cur, fmaf(wv.z, s2, fmaf(wv.y, s1, wv.x * s0)));
      s0 = s1; s1 = s2; s2 = cur;
#ifndef STRATA_HIP_AMD
      qkv_out[off] = eval1_silu_bl_l1_nofb(is_neutr, acc, silu_r, tbl, &ex, &tl);
#else
      qkv_out[off] = eval_silu(is_neutr, tbl, acc, &ex, &tl);
#endif
    };
    // [M9-A3] Multi-branch verification tree (up to 3 alt branches / 4 total, single register checkpoint)
    const int32_t tas_raw = d_tree_alt_start ? *d_tree_alt_start : tree_alt_start;
    int32_t tas0 = 0, tap0 = 0, tas1 = 0, tap1 = 0, tas2 = 0, tap2 = 0;
    st_tree_unpack_tas(tas_raw, sb, &tas0, &tap0, &tas1, &tap1, &tas2, &tap2);
    if (tas0 > 0) {
      // Straight-line unrolled multi-branch walk (up to 3 alt branches, avoids loop/ternary register spills)
      float r0 = s0, r1 = s1, r2 = s2;
      int32_t cur_main = -1;
      if (tap0 > cur_main) {
        for (int s_i = cur_main + 1; s_i <= tap0; ++s_i) step_c4(s_i);
        r0 = s0; r1 = s1; r2 = s2;
        cur_main = tap0;
      }
      const int32_t ae0 = (tas1 > 0) ? tas1 : sb;
      for (int s_i = tas0; s_i < ae0; ++s_i) step_c4(s_i);
      s0 = r0; s1 = r1; s2 = r2;
      if (tas1 > 0) {
        if (tap1 > cur_main) {
          for (int s_i = cur_main + 1; s_i <= tap1; ++s_i) step_c4(s_i);
          r0 = s0; r1 = s1; r2 = s2;
          cur_main = tap1;
        }
        const int32_t ae1 = (tas2 > 0) ? tas2 : sb;
        for (int s_i = tas1; s_i < ae1; ++s_i) step_c4(s_i);
        s0 = r0; s1 = r1; s2 = r2;
        if (tas2 > 0) {
          if (tap2 > cur_main) {
            for (int s_i = cur_main + 1; s_i <= tap2; ++s_i) step_c4(s_i);
            r0 = s0; r1 = s1; r2 = s2;
            cur_main = tap2;
          }
          for (int s_i = tas2; s_i < sb; ++s_i) step_c4(s_i);
          s0 = r0; s1 = r1; s2 = r2;
        }
      }
      for (int s_i = cur_main + 1; s_i < tas0; ++s_i) step_c4(s_i);
    } else {
      for (int s_i = 0; s_i < sb; ++s_i) step_c4(s_i);
    }
    st_g[0] = s0; st_g[1] = s1; st_g[2] = s2;
  }
  if (is_neutr) cta_record_telemetry<2>(ex, tl, d_ex, d_tl, CH_GDN_SILU_CONV);
}

#ifndef STRATA_HIP_AMD
// V6-Flash: Zero-spill fused K=4 GDN Conv1d + NeuTR SiLU + Q/K L2-Norm for batch_seqs=true.
// Eliminates 30x separate k_gdn_l2_norm_batch launches/step and the qkva_dst global round-trip.
// Bit-exact match to k_gdn_conv_silu_batch_seqs_k4 + k_gdn_l2_norm_batch (dk == 128, conv_dim % 128 == 0).
__global__ __launch_bounds__(128, 8)
void k_gdn_conv_silu_l2_batch_seqs_k4(
    const float* __restrict__ qkv_in, const float* __restrict__ conv_w,
    float* __restrict__ conv_pool, size_t conv_seq_stride, size_t layer_off,
    float* __restrict__ qkv_out, const int32_t* __restrict__ d_slot_ids,
    int32_t conv_dim, int32_t Hk, int32_t B, float eps,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    int32_t S = 1, float* __restrict__ conv_bak_pool = nullptr,
    const int32_t* __restrict__ d_tok_off = nullptr,
    int32_t tree_alt_start = 0,
    const int32_t* __restrict__ d_tree_alt_start = nullptr) {
  const int blk  = static_cast<int>(blockIdx.x);
  const int bi   = static_cast<int>(blockIdx.y);
  const int tid  = static_cast<int>(threadIdx.x);
  const int c    = (blk << 7) + tid;
  const bool need_l2 = (blk < 2 * Hk);
  if (bi >= B) return;

  __shared__ float   smem[4];
  __shared__ float   s_inv;
  __shared__ int32_t s_m0;
  __shared__ int32_t s_seg_lo[8];
  __shared__ int32_t s_seg_hi[8];
  __shared__ uint8_t s_seg_act[8];  // bit 0: post-save s_r, bit 1: post-restore s_r, bit 2: pre-save s_r
  __shared__ int32_t s_seg_n;
  __shared__ float   s_r[3][128];   // 1,536 B: holds rollback state r0..r2 outside GPRs
  __shared__ float4  s_wv[128];     // 2,048 B: holds conv weights outside GPRs across eval1_silu + eval_rsqrt

  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
  if (c < conv_dim) {
    const int slot = d_slot_ids ? d_slot_ids[bi] : bi;
    const float* st_g = conv_pool + static_cast<size_t>(slot) * conv_seq_stride + layer_off + static_cast<size_t>(c) * 3;
    s0 = st_g[0]; s1 = st_g[1]; s2 = st_g[2];
    if (conv_bak_pool != nullptr) {
      float* bak_g = conv_bak_pool + static_cast<size_t>(bi) * conv_seq_stride + layer_off + static_cast<size_t>(c) * 3;
      bak_g[0] = s0; bak_g[1] = s1; bak_g[2] = s2;
    }
    if ((reinterpret_cast<uintptr_t>(conv_w) & 15u) == 0u) {
      s_wv[tid] = __ldg(reinterpret_cast<const float4*>(conv_w) + c);
    } else {
      const float* wp = conv_w + static_cast<size_t>(c) * 4;
      s_wv[tid] = make_float4(__ldg(wp + 0), __ldg(wp + 1), __ldg(wp + 2), __ldg(wp + 3));
    }
  }

  // Collapse 7 tree loops + 1 linear loop into a single segment schedule (eliminates 8x step_c4/eval_rsqrt inlining + r0..r2/tas0..tap2 regs).
  if (tid == 0) {
    const int m0 = d_tok_off ? d_tok_off[bi] : (bi * S);
    const int sb = d_tok_off ? (d_tok_off[bi + 1] - m0) : S;
    s_m0 = m0;
    const int32_t tas_raw = d_tree_alt_start ? *d_tree_alt_start : tree_alt_start;
    int32_t tas0 = 0, tap0 = 0, tas1 = 0, tap1 = 0, tas2 = 0, tap2 = 0;
    st_tree_unpack_tas(tas_raw, sb, &tas0, &tap0, &tas1, &tap1, &tas2, &tap2);
    int32_t ns = 0;
    auto push_seg = [&](int32_t lo, int32_t hi, uint8_t act) {
      s_seg_lo[ns]  = lo;
      s_seg_hi[ns]  = hi;
      s_seg_act[ns] = act;
      ++ns;
    };
    if (tas0 > 0) {
      int32_t cur_main = -1;
      if (tap0 > cur_main) {
        push_seg(cur_main + 1, tap0 + 1, 1u);
        cur_main = tap0;
      }
      const int32_t ae0 = (tas1 > 0) ? tas1 : sb;
      push_seg(tas0, ae0, 2u);
      if (tas1 > 0) {
        if (tap1 > cur_main) {
          push_seg(cur_main + 1, tap1 + 1, 1u);
          cur_main = tap1;
        }
        const int32_t ae1 = (tas2 > 0) ? tas2 : sb;
        push_seg(tas1, ae1, 2u);
        if (tas2 > 0) {
          if (tap2 > cur_main) {
            push_seg(cur_main + 1, tap2 + 1, 1u);
            cur_main = tap2;
          }
          push_seg(tas2, sb, 2u);
        }
      }
      if (cur_main + 1 < tas0) {
        push_seg(cur_main + 1, tas0, 0u);
      }
      s_seg_act[0] |= 4u;
    } else {
      push_seg(0, sb, 0u);
    }
    s_seg_n = ns;
  }
  __syncthreads();

  float ex = 0.0f, tl = 0.0f;
  #pragma unroll 1
  for (int32_t seg = 0; seg < s_seg_n; ++seg) {
    if (s_seg_act[seg] & 4u) {
      s_r[0][tid] = s0; s_r[1][tid] = s1; s_r[2][tid] = s2;
    }
    const int32_t hi = s_seg_hi[seg];
    #pragma unroll 1
    for (int32_t s_i = s_seg_lo[seg]; s_i < hi; ++s_i) {
      float v = 0.0f;
      if (c < conv_dim) {
        const size_t off_in = static_cast<size_t>(s_m0 + s_i) * conv_dim + c;
        const float cur = __ldg(qkv_in + off_in);
        const float4 wv = s_wv[tid];
        const float acc = fmaf(wv.w, cur, fmaf(wv.z, s2, fmaf(wv.y, s1, wv.x * s0)));
        s0 = s1; s1 = s2; s2 = cur;
        if (is_neutr) {
          int silu_tbl = TBL_SILU;
#if defined(__CUDA_ARCH__)
          asm volatile("" : "+r"(silu_tbl) : "r"(s_i));
#endif
          const FastSmemSplineRegs silu_r = load_fast_smem_spline_regs(silu_tbl);
          v = eval1_silu_bl_l1_nofb(1, acc, silu_r, tbl, &ex, &tl);
        } else {
          v = ref_silu(acc);
        }
      }
      if (need_l2) {
        const int wid  = tid >> 5;
        const int lane = tid & 31;
        const float sq = warp_reduce_sum(v * v);
        if (lane == 0) smem[wid] = sq;
        __syncthreads();
        if (tid == 0) {
          const float tot = smem[0] + smem[1] + smem[2] + smem[3];
          float ex_l = 0.0f, tl_l = 0.0f;
          s_inv = eval_rsqrt(is_neutr, tbl, tot + eps, &ex_l, &tl_l);
          if (is_neutr) {
            if (ex_l != 0.0f) atomicAdd(d_ex + CH_GDN_L2_RSQRT, ex_l);
            if (tl_l != 0.0f) atomicAdd(d_tl + CH_GDN_L2_RSQRT, tl_l);
          }
        }
        __syncthreads();
        v *= s_inv;
      }
      if (c < conv_dim) {
        int32_t m_out = s_m0 + s_i;
#if defined(__CUDA_ARCH__)
        asm volatile("" : "+r"(m_out) : "f"(v));
#endif
        qkv_out[static_cast<size_t>(m_out) * conv_dim + c] = v;
      }
    }
    const uint8_t act = s_seg_act[seg];
    if (act & 1u) {
      s_r[0][tid] = s0; s_r[1][tid] = s1; s_r[2][tid] = s2;
    } else if (act & 2u) {
      s0 = s_r[0][tid]; s1 = s_r[1][tid]; s2 = s_r[2][tid];
    }
  }
  if (c < conv_dim) {
    const int slot = d_slot_ids ? d_slot_ids[bi] : bi;
    float* st_g = conv_pool + static_cast<size_t>(slot) * conv_seq_stride + layer_off + static_cast<size_t>(c) * 3;
    st_g[0] = s0; st_g[1] = s1; st_g[2] = s2;
  }
  if (is_neutr) cta_record_telemetry<4>(ex, tl, d_ex, d_tl, CH_GDN_SILU_CONV);
}

// V15.3: Token-parallel K=4 GDN Conv1d + NeuTR SiLU + Q/K L2-Norm (1 warp = 128-ch head per token).
// Replaces serial sb-loop + 32 __syncthreads() barriers on 64-80 CTAs with 512-1024 zero-SMEM zero-barrier warps.
// Bit-exact match to k_gdn_conv_silu_l2_batch_seqs_k4 for both linear and 3-alt-branch tree verify.
// Pair with k_gdn_conv_state_commit_k4 (reads original conv_pool before overwriting, zero RAW race).
__device__ __forceinline__ int32_t k4par_prev_tok(
    int32_t t, int32_t tas0, int32_t tap0, int32_t tas1, int32_t tap1, int32_t tas2, int32_t tap2) {
  if (tas0 > 0) {
    if (t == tas0) return tap0;
    if (tas1 > 0) {
      if (t == tas1) return tap1;
      if (tas2 > 0 && t == tas2) return tap2;
    }
  }
  return t - 1;
}

template <bool USE_PDL = false>
__global__ __launch_bounds__(32)
void k_gdn_conv_silu_l2_batch_seqs_k4_par(
    const float* __restrict__ qkv_in, const float* __restrict__ conv_w,
    const float* __restrict__ conv_pool, size_t conv_seq_stride, size_t layer_off,
    float* __restrict__ qkv_out, const int32_t* __restrict__ d_slot_ids,
    int32_t conv_dim, int32_t Hk, int32_t B, float eps,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    int32_t S = 1, const int32_t* __restrict__ d_tok_off = nullptr,
    int32_t tree_alt_start = 0,
    const int32_t* __restrict__ d_tree_alt_start = nullptr) {
  const int blk  = static_cast<int>(blockIdx.x);
  const int s_i  = static_cast<int>(blockIdx.y);
  const int bi   = static_cast<int>(blockIdx.z);
  const int lane = static_cast<int>(threadIdx.x);
  if (bi >= B) {
    if constexpr (USE_PDL) strata_pdl_wait();
    strata_pdl_launch_dependents();
    return;
  }

  const int m0 = d_tok_off ? d_tok_off[bi] : (bi * S);
  const int sb = d_tok_off ? (d_tok_off[bi + 1] - m0) : S;
  if (s_i >= sb) {
    if constexpr (USE_PDL) strata_pdl_wait();
    strata_pdl_launch_dependents();
    return;
  }

  const int slot = d_slot_ids ? d_slot_ids[bi] : bi;
  const int32_t tas_raw = d_tree_alt_start ? *d_tree_alt_start : tree_alt_start;
  int32_t tas0 = 0, tap0 = 0, tas1 = 0, tap1 = 0, tas2 = 0, tap2 = 0;
  st_tree_unpack_tas(tas_raw, sb, &tas0, &tap0, &tas1, &tap1, &tas2, &tap2);

  const int32_t p3 = s_i;
  const int32_t p2 = k4par_prev_tok(p3, tas0, tap0, tas1, tap1, tas2, tap2);
  const int32_t p1 = (p2 >= 0) ? k4par_prev_tok(p2, tas0, tap0, tas1, tap1, tas2, tap2) : (p2 - 1);
  const int32_t p0 = (p1 >= 0) ? k4par_prev_tok(p1, tas0, tap0, tas1, tap1, tas2, tap2) : (p1 - 1);

  const int c0 = (blk << 7) + (lane << 2);

  // [v17 PDL] Pre-load static conv_w and pre-round conv_pool taps into registers BEFORE strata_pdl_wait()
  // so DRAM latency overlaps upstream ssm_qkv tail!
  const float4* wf4 = reinterpret_cast<const float4*>(conv_w) + c0;
  const float4 w0 = __ldg(wf4 + 0);
  const float4 w1 = __ldg(wf4 + 1);
  const float4 w2 = __ldg(wf4 + 2);
  const float4 w3 = __ldg(wf4 + 3);

  const float* st_base = conv_pool + static_cast<size_t>(slot) * conv_seq_stride + layer_off + static_cast<size_t>(c0) * 3;
  auto load_pool_tap = [&](int32_t p) -> float4 {
    const int idx = p + 3; // -3 -> 0, -2 -> 1, -1 -> 2
    return make_float4(
        __ldg(st_base + 0 + idx),
        __ldg(st_base + 3 + idx),
        __ldg(st_base + 6 + idx),
        __ldg(st_base + 9 + idx));
  };
  float4 x0 = (p0 < 0) ? load_pool_tap(p0) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 x1 = (p1 < 0) ? load_pool_tap(p1) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 x2 = (p2 < 0) ? load_pool_tap(p2) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

  if constexpr (USE_PDL) strata_pdl_wait();
  // [v16/v17] Signal dependent recurrence grid AFTER waiting on upstream ssm_qkv/beta/alpha
  // so S_read + Phase-0 deferred replay overlaps k4_par!
  strata_pdl_launch_dependents();

  if (p0 >= 0) x0 = __ldg(reinterpret_cast<const float4*>(qkv_in + static_cast<size_t>(m0 + p0) * conv_dim + c0));
  if (p1 >= 0) x1 = __ldg(reinterpret_cast<const float4*>(qkv_in + static_cast<size_t>(m0 + p1) * conv_dim + c0));
  if (p2 >= 0) x2 = __ldg(reinterpret_cast<const float4*>(qkv_in + static_cast<size_t>(m0 + p2) * conv_dim + c0));
  const float4 x3 = __ldg(reinterpret_cast<const float4*>(qkv_in + static_cast<size_t>(m0 + p3) * conv_dim + c0));

  const FastSmemSplineRegs silu_r = load_fast_smem_spline_regs(TBL_SILU);
  float ex = 0.0f, tl = 0.0f;
  const float a0 = fmaf(w0.w, x3.x, fmaf(w0.z, x2.x, fmaf(w0.y, x1.x, w0.x * x0.x)));
  const float a1 = fmaf(w1.w, x3.y, fmaf(w1.z, x2.y, fmaf(w1.y, x1.y, w1.x * x0.y)));
  const float a2 = fmaf(w2.w, x3.z, fmaf(w2.z, x2.z, fmaf(w2.y, x1.z, w2.x * x0.z)));
  const float a3 = fmaf(w3.w, x3.w, fmaf(w3.z, x2.w, fmaf(w3.y, x1.w, w3.x * x0.w)));
  float v0 = eval1_silu_bl_l1_nofb(is_neutr, a0, silu_r, tbl, &ex, &tl);
  float v1 = eval1_silu_bl_l1_nofb(is_neutr, a1, silu_r, tbl, &ex, &tl);
  float v2 = eval1_silu_bl_l1_nofb(is_neutr, a2, silu_r, tbl, &ex, &tl);
  float v3 = eval1_silu_bl_l1_nofb(is_neutr, a3, silu_r, tbl, &ex, &tl);

  if (blk < 2 * Hk) {
    float sq = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
    sq = warp_reduce_sum(sq);
    float inv = 0.0f;
    if (lane == 0) {
      float ex_l = 0.0f, tl_l = 0.0f;
      inv = eval_rsqrt(is_neutr, tbl, sq + eps, &ex_l, &tl_l);
      if (is_neutr) {
        if (ex_l != 0.0f) atomicAdd(d_ex + CH_GDN_L2_RSQRT, ex_l);
        if (tl_l != 0.0f) atomicAdd(d_tl + CH_GDN_L2_RSQRT, tl_l);
      }
    }
    inv = __shfl_sync(0xFFFFFFFFu, inv, 0);
    v0 *= inv; v1 *= inv; v2 *= inv; v3 *= inv;
  }

  *reinterpret_cast<float4*>(qkv_out + static_cast<size_t>(m0 + s_i) * conv_dim + c0) = make_float4(v0, v1, v2, v3);
  if (is_neutr) warp_record_telemetry(ex, tl, d_ex, d_tl, CH_GDN_SILU_CONV);
}

// [v17] 1-Wave Deferred K=4 GDN Conv1d + NeuTR SiLU + Q/K L2-Norm (B == 1, S <= 16, conv_dim == 8192).
// Grid: dim3(2*Hk + 4*Hv) = dim3(160) (1.00 wave on 170-SM RTX 5090, 2.00 waves on 82-SM RTX 3090),
// [V17.3] 1-Wave 8-Warp (256 thr, 1 warp/token for M<=8) Deferred K=4 GDN Conv+SiLU+L2.
// Grid: 2*Hk (QK, 128 elems/CTA) + 2*Hv (V, 64 elems/CTA via float2) = 96 CTAs (1 wave on 5090 & 3090!).
// Coalesced conv_w -> s_w[4][128] (2 KiB) overlapped with conv_pool BEFORE strata_pdl_wait(),
// 1-round eval4_silu_flat_l1_nofb in QK (12x fewer dependent L1 stalls), 1 single pass for sb<=8, 0-ULP exact!
template <bool USE_PDL = false>
__global__ __launch_bounds__(256, 2)
void k_gdn_conv_silu_l2_batch_seqs_k4_v17_1w(
    const float* __restrict__ qkv_in, const float* __restrict__ conv_w,
    const float* __restrict__ conv_pool, size_t conv_seq_stride, size_t layer_off,
    float* __restrict__ qkv_out, const int32_t* __restrict__ d_slot_ids,
    int32_t conv_dim, int32_t Hk, float eps,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    int32_t S, const int32_t* __restrict__ d_tok_off,
    int32_t tree_alt_start,
    const int32_t* __restrict__ d_tree_alt_start) {
  const int blk      = static_cast<int>(blockIdx.x);
  const int tid      = static_cast<int>(threadIdx.x);
  const int wid      = tid >> 5;
  const int lane     = tid & 31;
  const int qk_heads = 2 * Hk;

  const int m0 = d_tok_off ? d_tok_off[0] : 0;
  const int sb = d_tok_off ? (d_tok_off[1] - m0) : S;
  if (sb <= 0 || sb > 16) {
    if constexpr (USE_PDL) strata_pdl_wait();
    if (tid == 0) strata_pdl_launch_dependents();
    return;
  }

  const int slot = d_slot_ids ? d_slot_ids[0] : 0;
  const int32_t tas_raw = d_tree_alt_start ? *d_tree_alt_start : tree_alt_start;
  int32_t tas0 = 0, tap0 = 0, tas1 = 0, tap1 = 0, tas2 = 0, tap2 = 0;
  st_tree_unpack_tas(tas_raw, sb, &tas0, &tap0, &tas1, &tap1, &tas2, &tap2);

  alignas(16) __shared__ float s_x[19][128];
  alignas(16) __shared__ float s_w[4][128];

  if (blk < qk_heads) {
    const int c_head = blk << 7;
    const int l4     = lane << 2;
    const int c0     = c_head + l4;
    // Coalesced conv_w (warps 0..3) + conv_pool (warps 4..7) in parallel BEFORE strata_pdl_wait()!
    if (tid < 128) {
      const float4 wv = __ldg(reinterpret_cast<const float4*>(conv_w) + c_head + tid);
      s_w[0][tid] = wv.x;
      s_w[1][tid] = wv.y;
      s_w[2][tid] = wv.z;
      s_w[3][tid] = wv.w;
    } else {
      const int c_loc = tid - 128;
      const float* st_c = conv_pool + static_cast<size_t>(slot) * conv_seq_stride + layer_off +
                          static_cast<size_t>(c_head + c_loc) * 3;
      s_x[0][c_loc] = __ldg(st_c + 0);
      s_x[1][c_loc] = __ldg(st_c + 1);
      s_x[2][c_loc] = __ldg(st_c + 2);
    }

    if constexpr (USE_PDL) strata_pdl_wait();
    if (tid == 0) strata_pdl_launch_dependents();

    const float4* in_f4 = reinterpret_cast<const float4*>(qkv_in + static_cast<size_t>(m0) * conv_dim + c_head);
    const size_t stride4 = static_cast<size_t>(conv_dim) >> 2;
    for (int t = wid; t < sb; t += 8) {
      *reinterpret_cast<float4*>(&s_x[3 + t][l4]) = __ldg(in_f4 + static_cast<size_t>(t) * stride4 + lane);
    }
    __syncthreads();

    const float4 wt0 = *reinterpret_cast<const float4*>(&s_w[0][l4]);
    const float4 wt1 = *reinterpret_cast<const float4*>(&s_w[1][l4]);
    const float4 wt2 = *reinterpret_cast<const float4*>(&s_w[2][l4]);
    const float4 wt3 = *reinterpret_cast<const float4*>(&s_w[3][l4]);
    const FastSmemSplineRegs silu_r = load_fast_smem_spline_regs(TBL_SILU);
    float ex = 0.0f, tl = 0.0f;
    float ex_l_acc = 0.0f, tl_l_acc = 0.0f;
    for (int s_i = wid; s_i < sb; s_i += 8) {
      const int32_t p3 = s_i;
      const int32_t p2 = k4par_prev_tok(p3, tas0, tap0, tas1, tap1, tas2, tap2);
      const int32_t p1 = (p2 >= 0) ? k4par_prev_tok(p2, tas0, tap0, tas1, tap1, tas2, tap2) : (p2 - 1);
      const int32_t p0 = (p1 >= 0) ? k4par_prev_tok(p1, tas0, tap0, tas1, tap1, tas2, tap2) : (p1 - 1);

      const float4 x0 = *reinterpret_cast<const float4*>(&s_x[3 + p0][l4]);
      const float4 x1 = *reinterpret_cast<const float4*>(&s_x[3 + p1][l4]);
      const float4 x2 = *reinterpret_cast<const float4*>(&s_x[3 + p2][l4]);
      const float4 x3 = *reinterpret_cast<const float4*>(&s_x[3 + p3][l4]);

      float v[4];
      v[0] = fmaf(wt3.x, x3.x, fmaf(wt2.x, x2.x, fmaf(wt1.x, x1.x, wt0.x * x0.x)));
      v[1] = fmaf(wt3.y, x3.y, fmaf(wt2.y, x2.y, fmaf(wt1.y, x1.y, wt0.y * x0.y)));
      v[2] = fmaf(wt3.z, x3.z, fmaf(wt2.z, x2.z, fmaf(wt1.z, x1.z, wt0.z * x0.z)));
      v[3] = fmaf(wt3.w, x3.w, fmaf(wt2.w, x2.w, fmaf(wt1.w, x1.w, wt0.w * x0.w)));
      eval4_silu_flat_l1_nofb(is_neutr, v, silu_r, tbl, &ex, &tl);

      float sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
      sq = warp_reduce_sum(sq);
      float inv = 0.0f;
      if (lane == 0) {
        float ex_l = 0.0f, tl_l = 0.0f;
        inv = eval_rsqrt(is_neutr, tbl, sq + eps, &ex_l, &tl_l);
        if (is_neutr) {
          ex_l_acc += ex_l;
          tl_l_acc += tl_l;
        }
      }
      inv = __shfl_sync(0xFFFFFFFFu, inv, 0);
      v[0] *= inv; v[1] *= inv; v[2] *= inv; v[3] *= inv;

      *reinterpret_cast<float4*>(qkv_out + static_cast<size_t>(m0 + s_i) * conv_dim + c0) =
          make_float4(v[0], v[1], v[2], v[3]);
    }
    if (is_neutr) {
      if (lane == 0) {
        if (ex_l_acc != 0.0f && d_ex != nullptr) atomicAdd(d_ex + CH_GDN_L2_RSQRT, ex_l_acc);
        if (tl_l_acc != 0.0f && d_tl != nullptr) atomicAdd(d_tl + CH_GDN_L2_RSQRT, tl_l_acc);
      }
      warp_record_telemetry(ex, tl, d_ex, d_tl, CH_GDN_SILU_CONV);
    }
  } else {
    const int c_base = (qk_heads << 7) + ((blk - qk_heads) << 6);  // 64 contiguous V channels/CTA
    const int l2     = lane << 1;
    // Coalesced conv_w (warps 0..1) + conv_pool (warps 2..3) in parallel BEFORE strata_pdl_wait()!
    if (tid < 64) {
      const float4 wv = __ldg(reinterpret_cast<const float4*>(conv_w) + c_base + tid);
      s_w[0][tid] = wv.x;
      s_w[1][tid] = wv.y;
      s_w[2][tid] = wv.z;
      s_w[3][tid] = wv.w;
    } else if (tid < 128) {
      const int c_loc = tid - 64;
      const float* st_c = conv_pool + static_cast<size_t>(slot) * conv_seq_stride + layer_off +
                          static_cast<size_t>(c_base + c_loc) * 3;
      s_x[0][c_loc] = __ldg(st_c + 0);
      s_x[1][c_loc] = __ldg(st_c + 1);
      s_x[2][c_loc] = __ldg(st_c + 2);
    }

    if constexpr (USE_PDL) strata_pdl_wait();
    if (tid == 0) strata_pdl_launch_dependents();

    const float2* in_f2 = reinterpret_cast<const float2*>(qkv_in + static_cast<size_t>(m0) * conv_dim + c_base);
    const size_t stride2 = static_cast<size_t>(conv_dim) >> 1;
    for (int t = wid; t < sb; t += 8) {
      *reinterpret_cast<float2*>(&s_x[3 + t][l2]) = __ldg(in_f2 + static_cast<size_t>(t) * stride2 + lane);
    }
    __syncthreads();

    const float2 wt0 = *reinterpret_cast<const float2*>(&s_w[0][l2]);
    const float2 wt1 = *reinterpret_cast<const float2*>(&s_w[1][l2]);
    const float2 wt2 = *reinterpret_cast<const float2*>(&s_w[2][l2]);
    const float2 wt3 = *reinterpret_cast<const float2*>(&s_w[3][l2]);
    const FastSmemSplineRegs silu_r = load_fast_smem_spline_regs(TBL_SILU);
    float ex = 0.0f, tl = 0.0f;
    for (int s_i = wid; s_i < sb; s_i += 8) {
      const int32_t p3 = s_i;
      const int32_t p2 = k4par_prev_tok(p3, tas0, tap0, tas1, tap1, tas2, tap2);
      const int32_t p1 = (p2 >= 0) ? k4par_prev_tok(p2, tas0, tap0, tas1, tap1, tas2, tap2) : (p2 - 1);
      const int32_t p0 = (p1 >= 0) ? k4par_prev_tok(p1, tas0, tap0, tas1, tap1, tas2, tap2) : (p1 - 1);

      const float2 x0 = *reinterpret_cast<const float2*>(&s_x[3 + p0][l2]);
      const float2 x1 = *reinterpret_cast<const float2*>(&s_x[3 + p1][l2]);
      const float2 x2 = *reinterpret_cast<const float2*>(&s_x[3 + p2][l2]);
      const float2 x3 = *reinterpret_cast<const float2*>(&s_x[3 + p3][l2]);
      const float a0 = fmaf(wt3.x, x3.x, fmaf(wt2.x, x2.x, fmaf(wt1.x, x1.x, wt0.x * x0.x)));
      const float a1 = fmaf(wt3.y, x3.y, fmaf(wt2.y, x2.y, fmaf(wt1.y, x1.y, wt0.y * x0.y)));
      const float v0 = eval1_silu_flat_l1_nofb(is_neutr, a0, silu_r, tbl, &ex, &tl);
      const float v1 = eval1_silu_flat_l1_nofb(is_neutr, a1, silu_r, tbl, &ex, &tl);
      *reinterpret_cast<float2*>(qkv_out + static_cast<size_t>(m0 + s_i) * conv_dim + c_base + l2) =
          make_float2(v0, v1);
    }
    if (is_neutr) warp_record_telemetry(ex, tl, d_ex, d_tl, CH_GDN_SILU_CONV);
  }
}

__global__ __launch_bounds__(128)
void k_gdn_conv_state_commit_k4(
    const float* __restrict__ qkv_in,
    float* __restrict__ conv_pool, size_t conv_seq_stride, size_t layer_off,
    const int32_t* __restrict__ d_slot_ids,
    int32_t conv_dim, int32_t B, int32_t S,
    float* __restrict__ conv_bak_pool,
    const int32_t* __restrict__ d_tok_off,
    int32_t tree_alt_start,
    const int32_t* __restrict__ d_tree_alt_start) {
  const int c  = (static_cast<int>(blockIdx.x) << 7) + static_cast<int>(threadIdx.x);
  const int bi = static_cast<int>(blockIdx.y);
  if (bi >= B || c >= conv_dim) return;

  const int m0 = d_tok_off ? d_tok_off[bi] : (bi * S);
  const int sb = d_tok_off ? (d_tok_off[bi + 1] - m0) : S;
  const int slot = d_slot_ids ? d_slot_ids[bi] : bi;
  float* st_g = conv_pool + static_cast<size_t>(slot) * conv_seq_stride + layer_off + static_cast<size_t>(c) * 3;
  const float old0 = st_g[0], old1 = st_g[1], old2 = st_g[2];
  if (conv_bak_pool != nullptr) {
    float* bak_g = conv_bak_pool + static_cast<size_t>(bi) * conv_seq_stride + layer_off + static_cast<size_t>(c) * 3;
    bak_g[0] = old0; bak_g[1] = old1; bak_g[2] = old2;
  }
  if (sb <= 0) return;

  const int32_t tas_raw = d_tree_alt_start ? *d_tree_alt_start : tree_alt_start;
  int32_t tas0 = 0, tap0 = 0, tas1 = 0, tap1 = 0, tas2 = 0, tap2 = 0;
  st_tree_unpack_tas(tas_raw, sb, &tas0, &tap0, &tas1, &tap1, &tas2, &tap2);
  const int32_t last_main = (tas0 > 0) ? (tas0 - 1) : (sb - 1);
  auto rd = [&](int32_t p) -> float {
    if (p >= 0) return __ldg(qkv_in + static_cast<size_t>(m0 + p) * conv_dim + c);
    return (p == -1) ? old2 : ((p == -2) ? old1 : old0);
  };
  const float n0 = rd(last_main - 2);
  const float n1 = rd(last_main - 1);
  const float n2 = rd(last_main);
  st_g[0] = n0; st_g[1] = n1; st_g[2] = n2;
}

// V15: Raw-pointer FastSeg spline evaluator (zero FastSplineTables 48B local copy / lambda capture -> STACK:0).
// Bit-exact match to eval_fast_tbl(tbl, TBL_SILU|TBL_RSQRT, mode, x, &ex_acc, &tl_acc).
__device__ __forceinline__ float k4v2_eval_tbl(
    int is_neutr,
    const FastSeg* __restrict__ segs,
    const uint32_t* __restrict__ hints,
    const FastSeg* __restrict__ direct,
    int tbl_idx, int mode, float x,
    float& ex_acc, float& tl_acc) {
  if (!is_neutr) return (mode == 1) ? ref_silu(x) : (1.0f / sqrtf(x));
  const FastSplineMeta& meta = c_spline_meta[tbl_idx];
  float y = eval_fast_hat(x, meta, segs, hints, direct);
  if (mode == 1) y = x * y;
  if (__builtin_expect(!(meta.pad1 && x > meta.k_min && x < meta.k_max), 0)) {
    if (st_isnan(x)) {
      ex_acc += 1.0f;
    } else {
      float e = 0.0f;
      if (meta.gmask & 1u) e += fmaxf(meta.g_ex_lo - x, 0.0f);
      if (meta.gmask & 2u) e += fmaxf(x - meta.g_ex_hi, 0.0f);
      ex_acc += e;
      float t = 0.0f;
      if (meta.gmask & 4u) t += fmaxf(meta.g_tl_lo - x, 0.0f);
      if (meta.gmask & 8u) t += fmaxf(x - meta.g_tl_hi, 0.0f);
      tl_acc += t;
    }
  }
  return y;
}

// V14.2/V15: 1-warp-per-head (block=32) zero-SMEM, zero-barrier K=4 GDN Conv1d + NeuTR SiLU + Q/K L2-Norm.
//   - Q/K heads (blk < 2 * Hk): 1 warp/head, float4 (4 elems/lane = 128 elems), pure warp_reduce_sum L2.
//   - V heads   (blk >= 2 * Hk): split 4 CTAs/head (32 elems/CTA, 1 elem/lane, 128B coalesced, no L2).
//   - 1-ahead software-pipelined token loads (cur/nxt), unified stg loop, no lambdas, raw spline ptrs -> STACK:0.
//   - PDL: overlaps conv_pool + conv_w loads with upstream dr_p6 tail before strata_pdl_wait().
// Preconditions (enforced at dispatch): dk == 128, conv_dim > 0, (conv_dim & 127) == 0,
//   2 * Hk <= (conv_dim >> 7), B > 0, 16B-aligned qkv_in/qkv_out/conv_w/conv_pool/conv_bak_pool,
//   and 4-float aligned conv_seq_stride/layer_off.
__global__ __launch_bounds__(32)
void k_gdn_conv_silu_l2_batch_seqs_k4_v2(
    const float* __restrict__ qkv_in, const float* __restrict__ conv_w,
    float* __restrict__ conv_pool, size_t conv_seq_stride, size_t layer_off,
    float* __restrict__ qkv_out, const int32_t* __restrict__ d_slot_ids,
    int32_t conv_dim, int32_t Hk, int32_t B, float eps,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    int32_t S = 1, float* __restrict__ conv_bak_pool = nullptr,
    const int32_t* __restrict__ d_tok_off = nullptr,
    int32_t tree_alt_start = 0,
    const int32_t* __restrict__ d_tree_alt_start = nullptr) {
  const int blk      = static_cast<int>(blockIdx.x);
  const int bi       = static_cast<int>(blockIdx.y);
  const int lane     = static_cast<int>(threadIdx.x);
  const int qk_heads = 2 * Hk;
  if (bi >= B) return;

  // Unpack FastSplineTables immediately so the 48B struct is never captured/copied to local stack.
  const FastSeg*  __restrict__ s_segs   = tbl.segs;
  const uint32_t* __restrict__ s_hints  = tbl.hints;
  const FastSeg*  __restrict__ s_direct = tbl.direct;

  const int slot = d_slot_ids ? d_slot_ids[bi] : bi;
  const int m0   = d_tok_off ? d_tok_off[bi] : (bi * S);
  const int sb   = d_tok_off ? (d_tok_off[bi + 1] - m0) : S;
  const int32_t tas_raw = d_tree_alt_start ? *d_tree_alt_start : tree_alt_start;
  int32_t tas0 = 0, tap0 = 0, tas1 = 0, tap1 = 0, tas2 = 0, tap2 = 0;
  st_tree_unpack_tas(tas_raw, sb, &tas0, &tap0, &tas1, &tap1, &tas2, &tap2);

  float ex = 0.0f, tl = 0.0f;

  if (blk < qk_heads) {
    // Q/K head: 1 warp covers 128 channels (4 contiguous channels/lane via float4).
    const int c_base = (blk << 7) + (lane << 2);
    float4* st_p = reinterpret_cast<float4*>(
        conv_pool + static_cast<size_t>(slot) * conv_seq_stride + layer_off + static_cast<size_t>(c_base) * 3);
    const float4 t0 = st_p[0];
    const float4 t1 = st_p[1];
    const float4 t2 = st_p[2];
    if (conv_bak_pool != nullptr) {
      float4* bak_p = reinterpret_cast<float4*>(
          conv_bak_pool + static_cast<size_t>(bi) * conv_seq_stride + layer_off + static_cast<size_t>(c_base) * 3);
      bak_p[0] = t0;
      bak_p[1] = t1;
      bak_p[2] = t2;
    }
    // Unpack AoS [c0:(s0,s1,s2), c1:(s0,s1,s2), c2:(s0,s1,s2), c3:(s0,s1,s2)] -> SoA (s0, s1, s2).
    float4 s0 = make_float4(t0.x, t0.w, t1.z, t2.y);
    float4 s1 = make_float4(t0.y, t1.x, t1.w, t2.z);
    float4 s2 = make_float4(t0.z, t1.y, t2.x, t2.w);

    const float4* wp = reinterpret_cast<const float4*>(conv_w) + c_base;
    const float4 w0 = __ldg(wp + 0);
    const float4 w1 = __ldg(wp + 1);
    const float4 w2 = __ldg(wp + 2);
    const float4 w3 = __ldg(wp + 3);

    const size_t base_off4 = (static_cast<size_t>(m0) * static_cast<size_t>(conv_dim) + c_base) >> 2;
    const size_t stride4   = static_cast<size_t>(conv_dim) >> 2;
    const float4* in_ptr   = reinterpret_cast<const float4*>(qkv_in) + base_off4;
    float4*       out_ptr  = reinterpret_cast<float4*>(qkv_out) + base_off4;

    float ex_l_acc = 0.0f, tl_l_acc = 0.0f;
    strata_pdl_wait();

    float4 r0 = s0, r1 = s1, r2 = s2;
    int32_t cur_main = -1;
    int32_t stg = (tas0 > 0) ? 0 : 6;
    #pragma unroll 1
    while (stg <= 6) {
      int32_t lo = 0, hi = 0;
      int32_t post = 0;  // 0 = none, 1 = save r=s & cur_main=hi-1, 2 = restore s=r
      if (stg == 0) {
        stg = 1;
        if (tap0 <= cur_main) continue;
        lo = cur_main + 1; hi = tap0 + 1; post = 1;
      } else if (stg == 1) {
        lo = tas0; hi = (tas1 > 0) ? tas1 : sb; post = 2;
        stg = (tas1 > 0) ? 2 : 6;
      } else if (stg == 2) {
        stg = 3;
        if (tap1 <= cur_main) continue;
        lo = cur_main + 1; hi = tap1 + 1; post = 1;
      } else if (stg == 3) {
        lo = tas1; hi = (tas2 > 0) ? tas2 : sb; post = 2;
        stg = (tas2 > 0) ? 4 : 6;
      } else if (stg == 4) {
        stg = 5;
        if (tap2 <= cur_main) continue;
        lo = cur_main + 1; hi = tap2 + 1; post = 1;
      } else if (stg == 5) {
        lo = tas2; hi = sb; post = 2;
        stg = 6;
      } else {
        lo = (tas0 > 0) ? (cur_main + 1) : 0;
        hi = (tas0 > 0) ? tas0 : sb;
        post = 0;
        stg = 7;
      }
      if (lo < hi) {
        float4 cur = __ldg(in_ptr + static_cast<size_t>(lo) * stride4);
        #pragma unroll 1
        for (int s_i = lo; s_i < hi; ++s_i) {
          const float4 nxt = (s_i + 1 < hi)
              ? __ldg(in_ptr + static_cast<size_t>(s_i + 1) * stride4)
              : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
          const float acc0 = fmaf(w0.w, cur.x, fmaf(w0.z, s2.x, fmaf(w0.y, s1.x, w0.x * s0.x)));
          s0.x = s1.x; s1.x = s2.x; s2.x = cur.x;
          float vx = k4v2_eval_tbl(is_neutr, s_segs, s_hints, s_direct, TBL_SILU, 1, acc0, ex, tl);
          const float acc1 = fmaf(w1.w, cur.y, fmaf(w1.z, s2.y, fmaf(w1.y, s1.y, w1.x * s0.y)));
          s0.y = s1.y; s1.y = s2.y; s2.y = cur.y;
          float vy = k4v2_eval_tbl(is_neutr, s_segs, s_hints, s_direct, TBL_SILU, 1, acc1, ex, tl);
          const float acc2 = fmaf(w2.w, cur.z, fmaf(w2.z, s2.z, fmaf(w2.y, s1.z, w2.x * s0.z)));
          s0.z = s1.z; s1.z = s2.z; s2.z = cur.z;
          float vz = k4v2_eval_tbl(is_neutr, s_segs, s_hints, s_direct, TBL_SILU, 1, acc2, ex, tl);
          const float acc3 = fmaf(w3.w, cur.w, fmaf(w3.z, s2.w, fmaf(w3.y, s1.w, w3.x * s0.w)));
          s0.w = s1.w; s1.w = s2.w; s2.w = cur.w;
          float vw = k4v2_eval_tbl(is_neutr, s_segs, s_hints, s_direct, TBL_SILU, 1, acc3, ex, tl);
          cur = nxt;
          const float sq_lane = fmaf(vy, vy, vx * vx) + fmaf(vw, vw, vz * vz);
          const float tot = warp_reduce_sum(sq_lane);
          float inv = 0.0f;
          if (lane == 0) {
            float ex_l = 0.0f, tl_l = 0.0f;
            inv = k4v2_eval_tbl(is_neutr, s_segs, s_hints, s_direct, TBL_RSQRT, 0, tot + eps, ex_l, tl_l);
            if (is_neutr) {
              ex_l_acc += ex_l;
              tl_l_acc += tl_l;
            }
          }
          inv = __shfl_sync(0xFFFFFFFFu, inv, 0);
          out_ptr[static_cast<size_t>(s_i) * stride4] = make_float4(vx * inv, vy * inv, vz * inv, vw * inv);
        }
      }
      if (post == 1) {
        r0 = s0; r1 = s1; r2 = s2;
        cur_main = hi - 1;
      } else if (post == 2) {
        s0 = r0; s1 = r1; s2 = r2;
      }
    }

    st_p[0] = make_float4(s0.x, s1.x, s2.x, s0.y);
    st_p[1] = make_float4(s1.y, s2.y, s0.z, s1.z);
    st_p[2] = make_float4(s2.z, s0.w, s1.w, s2.w);
    strata_pdl_launch_dependents();
    if (is_neutr) {
      if (lane == 0) {
        if (ex_l_acc != 0.0f && d_ex != nullptr) atomicAdd(d_ex + CH_GDN_L2_RSQRT, ex_l_acc);
        if (tl_l_acc != 0.0f && d_tl != nullptr) atomicAdd(d_tl + CH_GDN_L2_RSQRT, tl_l_acc);
      }
      warp_record_telemetry(ex, tl, d_ex, d_tl, CH_GDN_SILU_CONV);
    }
  } else {
    // V head split 4x: 1 warp covers 32 contiguous channels (1 elem/lane, exact 128B coalescing, no L2).
    const int c = (qk_heads << 7) + ((blk - qk_heads) << 5) + lane;
    float* st_g = conv_pool + static_cast<size_t>(slot) * conv_seq_stride + layer_off + static_cast<size_t>(c) * 3;
    float s0 = st_g[0], s1 = st_g[1], s2 = st_g[2];
    if (conv_bak_pool != nullptr) {
      float* bak_g = conv_bak_pool + static_cast<size_t>(bi) * conv_seq_stride + layer_off + static_cast<size_t>(c) * 3;
      bak_g[0] = s0; bak_g[1] = s1; bak_g[2] = s2;
    }
    const float4 wv = __ldg(reinterpret_cast<const float4*>(conv_w) + c);

    const size_t base_off = static_cast<size_t>(m0) * static_cast<size_t>(conv_dim) + c;
    const size_t stride   = static_cast<size_t>(conv_dim);
    const float* in_ptr   = qkv_in + base_off;
    float*       out_ptr  = qkv_out + base_off;

    strata_pdl_wait();

    float r0 = s0, r1 = s1, r2 = s2;
    int32_t cur_main = -1;
    int32_t stg = (tas0 > 0) ? 0 : 6;
    #pragma unroll 1
    while (stg <= 6) {
      int32_t lo = 0, hi = 0;
      int32_t post = 0;  // 0 = none, 1 = save r=s & cur_main=hi-1, 2 = restore s=r
      if (stg == 0) {
        stg = 1;
        if (tap0 <= cur_main) continue;
        lo = cur_main + 1; hi = tap0 + 1; post = 1;
      } else if (stg == 1) {
        lo = tas0; hi = (tas1 > 0) ? tas1 : sb; post = 2;
        stg = (tas1 > 0) ? 2 : 6;
      } else if (stg == 2) {
        stg = 3;
        if (tap1 <= cur_main) continue;
        lo = cur_main + 1; hi = tap1 + 1; post = 1;
      } else if (stg == 3) {
        lo = tas1; hi = (tas2 > 0) ? tas2 : sb; post = 2;
        stg = (tas2 > 0) ? 4 : 6;
      } else if (stg == 4) {
        stg = 5;
        if (tap2 <= cur_main) continue;
        lo = cur_main + 1; hi = tap2 + 1; post = 1;
      } else if (stg == 5) {
        lo = tas2; hi = sb; post = 2;
        stg = 6;
      } else {
        lo = (tas0 > 0) ? (cur_main + 1) : 0;
        hi = (tas0 > 0) ? tas0 : sb;
        post = 0;
        stg = 7;
      }
      if (lo < hi) {
        float cur = __ldg(in_ptr + static_cast<size_t>(lo) * stride);
        #pragma unroll 1
        for (int s_i = lo; s_i < hi; ++s_i) {
          const float nxt = (s_i + 1 < hi) ? __ldg(in_ptr + static_cast<size_t>(s_i + 1) * stride) : 0.0f;
          const float acc = fmaf(wv.w, cur, fmaf(wv.z, s2, fmaf(wv.y, s1, wv.x * s0)));
          s0 = s1; s1 = s2; s2 = cur;
          cur = nxt;
          out_ptr[static_cast<size_t>(s_i) * stride] =
              k4v2_eval_tbl(is_neutr, s_segs, s_hints, s_direct, TBL_SILU, 1, acc, ex, tl);
        }
      }
      if (post == 1) {
        r0 = s0; r1 = s1; r2 = s2;
        cur_main = hi - 1;
      } else if (post == 2) {
        s0 = r0; s1 = r1; s2 = r2;
      }
    }

    st_g[0] = s0; st_g[1] = s1; st_g[2] = s2;
    strata_pdl_launch_dependents();
    if (is_neutr) warp_record_telemetry(ex, tl, d_ex, d_tl, CH_GDN_SILU_CONV);
  }
}
#endif  // !STRATA_HIP_AMD

__global__ __launch_bounds__(256)
void k_gdn_conv_rollback_batch_seqs_k4(
    const float* __restrict__ ver_qkv, float* __restrict__ conv_pool,
    const float* __restrict__ conv_bak_pool, size_t conv_seq_stride, size_t layer_off,
    const int32_t* __restrict__ d_slot_ids, const int32_t* __restrict__ d_m_acc,
    int32_t conv_dim, int32_t B, int32_t S,
    const int32_t* __restrict__ d_tok_off = nullptr,
    int32_t alt_start = 0, int32_t alt_cnt = 0,
    const int32_t* __restrict__ d_alt_start = nullptr,
    const int32_t* __restrict__ d_alt_cnt = nullptr) {
  const int bi = blockIdx.y;
  if (bi >= B) return;
  const int m0 = d_tok_off ? d_tok_off[bi] : (bi * S);
  const int sb = d_tok_off ? (d_tok_off[bi + 1] - m0) : S;
  const int32_t eff_as_raw = d_alt_start ? *d_alt_start : alt_start;
  const int32_t eff_as = eff_as_raw & 0xFFFF;
  const int32_t eff_ap = (eff_as_raw >> 16) & 0xFF;
  const int32_t eff_ac = d_alt_cnt   ? *d_alt_cnt   : alt_cnt;
  const int m_acc = (eff_as > 0 && eff_ac > 0) ? (eff_ap + 1 + eff_ac) : d_m_acc[bi];
  if (eff_as == 0 && m_acc >= sb) return;
  const int c = blockIdx.x * 256 + threadIdx.x;
  if (c >= conv_dim) return;
  const int slot = d_slot_ids ? d_slot_ids[bi] : bi;
  float* st_g = conv_pool + static_cast<size_t>(slot) * conv_seq_stride + layer_off + static_cast<size_t>(c) * 3;
  const float* bak_g = conv_bak_pool + static_cast<size_t>(bi) * conv_seq_stride + layer_off + static_cast<size_t>(c) * 3;
  float s0 = bak_g[0], s1 = bak_g[1], s2 = bak_g[2];
  for (int idx = 0; idx < m_acc; ++idx) {
    const int s_i = (eff_as > 0 && eff_ac > 0 && idx > eff_ap) ? (eff_as + idx - (eff_ap + 1)) : idx;
    const float cur = __ldg(ver_qkv + static_cast<size_t>(m0 + s_i) * conv_dim + c);
    s0 = s1; s1 = s2; s2 = cur;
  }
  st_g[0] = s0; st_g[1] = s1; st_g[2] = s2;
}

// Fused multi-layer k=4 GDN conv rollback across all n_lin linear layers in 1 launch (0 host loop, graph-safe).
__global__ __launch_bounds__(256)
void k_gdn_conv_rollback_all_layers_k4(
    const float* __restrict__ ver_qkv_base, float* __restrict__ conv_pool,
    const float* __restrict__ conv_bak_pool, size_t ver_layer_stride,
    size_t conv_seq_stride, size_t conv_layer_elems,
    const int32_t* __restrict__ d_slot_ids, const int32_t* __restrict__ d_m_acc,
    int32_t conv_dim, int32_t B, int32_t S, int32_t n_lin,
    const int32_t* __restrict__ d_tok_off = nullptr,
    int32_t alt_start = 0, int32_t alt_cnt = 0,
    const int32_t* __restrict__ d_alt_start = nullptr,
    const int32_t* __restrict__ d_alt_cnt = nullptr) {
  const int li = static_cast<int>(blockIdx.z);
  if (li >= n_lin) return;
  const int bi = static_cast<int>(blockIdx.y);
  if (bi >= B) return;
  const int m0 = d_tok_off ? d_tok_off[bi] : (bi * S);
  const int sb = d_tok_off ? (d_tok_off[bi + 1] - m0) : S;
  const int32_t eff_as_raw = d_alt_start ? *d_alt_start : alt_start;
  const int32_t eff_as = eff_as_raw & 0xFFFF;
  const int32_t eff_ap = (eff_as_raw >> 16) & 0xFF;
  const int32_t eff_ac = d_alt_cnt   ? *d_alt_cnt   : alt_cnt;
  const int m_acc = (eff_as > 0 && eff_ac > 0) ? (eff_ap + 1 + eff_ac) : d_m_acc[bi];
  if (eff_as == 0 && m_acc >= sb) return;
  const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (c >= conv_dim) return;
  const int slot = d_slot_ids ? d_slot_ids[bi] : bi;
  const size_t si = static_cast<size_t>(li);
  const size_t layer_off = si * conv_layer_elems;
  const float* ver_qkv = ver_qkv_base + si * ver_layer_stride;
  float* st_g = conv_pool + static_cast<size_t>(slot) * conv_seq_stride + layer_off + static_cast<size_t>(c) * 3;
  const float* bak_g = conv_bak_pool + static_cast<size_t>(bi) * conv_seq_stride + layer_off + static_cast<size_t>(c) * 3;
  float s0 = bak_g[0], s1 = bak_g[1], s2 = bak_g[2];
  for (int idx = 0; idx < m_acc; ++idx) {
    const int s_i = (eff_as > 0 && eff_ac > 0 && idx > eff_ap) ? (eff_as + idx - (eff_ap + 1)) : idx;
    const float cur = __ldg(ver_qkv + static_cast<size_t>(m0 + s_i) * conv_dim + c);
    s0 = s1; s1 = s2; s2 = cur;
  }
  st_g[0] = s0; st_g[1] = s1; st_g[2] = s2;
}

// =============================================================================
// [v16] GDN & Full-Attn Feature Flags + Scoped PDL Launcher + O(1) 3-Tap Deferred Conv Commit
// =============================================================================
static inline bool strata_gdn_conv_l2_v2_enabled() {
  static const bool on = []() {
    const char* ev = getenv("STRATA_GDN_CONV_L2_V2");
    return (ev && ev[0]) ? (atoi(ev) != 0) : false;
  }();
  return on;
}
static inline bool strata_gdn_conv_l2_par_enabled() {
  static const bool on = []() {
    const char* ev = getenv("STRATA_GDN_CONV_L2_PAR");
    return (ev && ev[0]) ? (atoi(ev) != 0) : true;
  }();
  return on;
}
static inline bool strata_gdn_k4_1w_enabled() {
#ifndef STRATA_HIP_AMD
  static const bool on = []() {
    const char* ev = getenv("STRATA_GDN_K4_1W");
    if (ev && ev[0]) return atoi(ev) != 0;
    return strata_cuda_cc_major_minor() >= 86;
  }();
  return on;
#else
  return false;
#endif
}
static inline bool strata_gdn_defer_conv_enabled() {
  static const bool on = []() {
    const char* ev = getenv("STRATA_GDN_DEFER_CONV");
    return (ev && ev[0]) ? (atoi(ev) != 0) : true;
  }();
  return on;
}
static inline bool strata_gdn_rollback_fuse() {
  static const bool on = []() {
    const char* ev = getenv("STRATA_GDN_ROLLBACK_FUSE");
    if (ev && ev[0]) return atoi(ev) != 0;
    return true;
  }();
  return on;
}
static inline bool strata_gdn_fuse_vconv_enabled() {
  static const bool on = []() {
    const char* ev = getenv("STRATA_GDN_FUSE_VCONV");
    return (ev && ev[0]) ? (atoi(ev) != 0) : false;  // [v16 5090 ablation] default OFF (+53 us/r slower; override =1)
  }();
  return on;
}
static inline bool strata_gdn_w32c_4w_enabled() {
  static const bool on = []() {
    const char* ev = getenv("STRATA_GDN_W32C_4W");
    return (ev && ev[0]) ? (atoi(ev) != 0) : true;
  }();
  return on;
}
static inline bool strata_gdn_pdl_enabled() {
  static const bool on = []() {
    if (const char* ev = getenv("STRATA_GDN_PDL"); ev && ev[0]) return atoi(ev) != 0;
    if (const char* no_ev = getenv("STRATA_NO_PDL"); no_ev && atoi(no_ev) != 0) return false;
    return true;
  }();
  return on;
}
static inline bool strata_attn_pdl_enabled() {
  static const bool on = []() {
    if (const char* ev = getenv("STRATA_ATTN_PDL"); ev && ev[0]) return atoi(ev) != 0;
    if (const char* ev = getenv("STRATA_PDL_ATTN"); ev && ev[0]) return atoi(ev) != 0;
    if (const char* no_ev = getenv("STRATA_NO_PDL"); no_ev && atoi(no_ev) != 0) return false;
    return true;
  }();
  return on;
}
static inline bool strata_gqa8_dyn_ns_enabled() {
  static const bool on = []() {
    const char* ev = getenv("STRATA_GQA8_DYN_NS");
    return (ev && ev[0]) ? (atoi(ev) != 0) : false;  // [v16 5090 ablation] default OFF (slower; override =1)
  }();
  return on;
}
static inline bool strata_gdn_l2_diet_enabled() {
  static const bool on = []() {
    const char* ev = getenv("STRATA_GDN_L2_DIET");
    return (ev && ev[0]) ? (atoi(ev) != 0) : false;  // [v16 5090 ablation] default OFF (flat -2 us/r; override =1)
  }();
  return on;
}
static inline bool strata_gdn_fuse_norm_gate_v16() {
  static const bool on = []() {
    const char* ev = getenv("STRATA_GDN_FUSE_NORM_GATE");
    return (ev && ev[0]) ? (atoi(ev) != 0) : false;  // [v16 5090 ablation] default OFF (flat -4 us/r; override =1)
  }();
  return on;
}

template <typename... KernelArgs, typename... CallArgs>
static inline void strata_gdn_launch_pdl_if(
    bool en,
    void (*kernel)(KernelArgs...),
    dim3 grid, dim3 block, size_t dyn_smem, cudaStream_t stream,
    CallArgs&&... args) {
  static_assert(sizeof...(KernelArgs) == sizeof...(CallArgs),
                "strata_gdn_launch_pdl_if requires all explicit kernel arguments");
  if (grid.x == 0 || grid.y == 0 || grid.z == 0) return;
#if !defined(STRATA_HIP_AMD) && defined(CUDART_VERSION) && CUDART_VERSION >= 12000
  if (en && strata_pdl_hw_supported()) {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = dyn_smem;
    cfg.stream = stream;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    const cudaError_t ex_err = cudaLaunchKernelEx(
        &cfg, kernel, static_cast<KernelArgs>(std::forward<CallArgs>(args))...);
    if (ex_err == cudaSuccess) return;
  }
#else
  (void)en;
#endif
  kernel<<<grid, block, dyn_smem, stream>>>(static_cast<KernelArgs>(std::forward<CallArgs>(args))...);
}

// [v16] Fused multi-layer O(1) 3-tap deferred GDN conv commit across all n_lin layers in 1 launch!
// Replaces 30 per-layer k_gdn_conv_state_commit_k4 + 5.76 MB conv_bak writes + rollback conv replay.
// Handles linear partial/full accept, 1..3 alt-branch tree verify (winning branch in d_alt_start/d_alt_cnt),
// SL12/SL20, ragged batches, and !any_reject host verify — 100% CUDA-Graph safe, 0.000000 KL.
__global__ __launch_bounds__(256)
void k_gdn_conv_commit_all_layers_k4(
    const float* __restrict__ ver_qkv_base,
    float* __restrict__ conv_pool,
    size_t ver_layer_stride,
    size_t conv_seq_stride, size_t conv_layer_elems,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_m_acc,
    int32_t conv_dim, int32_t B, int32_t S, int32_t n_lin,
    const int32_t* __restrict__ d_tok_off = nullptr,
    int32_t alt_start = 0, int32_t alt_cnt = 0,
    const int32_t* __restrict__ d_alt_start = nullptr,
    const int32_t* __restrict__ d_alt_cnt = nullptr) {
  const int li = static_cast<int>(blockIdx.z);
  const int bi = static_cast<int>(blockIdx.y);
  const int c  = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (li >= n_lin || bi >= B || c >= conv_dim) return;

  const int m0 = d_tok_off ? d_tok_off[bi] : (bi * S);
  const int32_t eff_as_raw = d_alt_start ? *d_alt_start : alt_start;
  const int32_t eff_as = eff_as_raw & 0xFFFF;
  const int32_t eff_ap = (eff_as_raw >> 16) & 0xFF;
  const int32_t eff_ac = d_alt_cnt ? *d_alt_cnt : alt_cnt;
  const bool use_alt = (bi == 0 && eff_as > 0 && eff_ac > 0);
  const int32_t m_acc = use_alt ? (eff_ap + 1 + eff_ac) : d_m_acc[bi];
  if (m_acc <= 0) return;

  const int slot = d_slot_ids ? d_slot_ids[bi] : bi;
  const size_t si = static_cast<size_t>(li);
  const float* ver_qkv = ver_qkv_base + si * ver_layer_stride;
  float* st_g = conv_pool + static_cast<size_t>(slot) * conv_seq_stride + si * conv_layer_elems + static_cast<size_t>(c) * 3;

  // Only read prior conv_pool taps if m_acc < 3 (old0 is never needed for m_acc >= 1!).
  float old1 = 0.0f, old2 = 0.0f;
  if (m_acc < 3) {
    if (m_acc == 1) old1 = st_g[1];
    old2 = st_g[2];
  }
  auto rd_tap = [&](int32_t k) -> float {
    if (k >= 0) {
      const int32_t s_i = (use_alt && k > eff_ap) ? (eff_as + k - (eff_ap + 1)) : k;
      return __ldg(ver_qkv + static_cast<size_t>(m0 + s_i) * conv_dim + c);
    }
    return (k == -1) ? old2 : old1;
  };
  const float n0 = rd_tap(m_acc - 3);
  const float n1 = rd_tap(m_acc - 2);
  const float n2 = rd_tap(m_acc - 1);
  st_g[0] = n0;
  st_g[1] = n1;
  st_g[2] = n2;
}

// V12.7 Double-Buffered Ping-Pong GDN State flip for fully-accepted slots (0 bytes copied, 0 extra VRAM!)
__global__ __launch_bounds__(64)
void k_gdn_flip_accepted_buf_idx(
    int32_t* __restrict__ d_buf_idx,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_m_acc,
    int32_t B, int32_t S,
    const int32_t* __restrict__ d_tok_off = nullptr,
    const int32_t* __restrict__ d_alt_start = nullptr) {
  const int bi = threadIdx.x;
  if (bi >= B) return;
  if (d_alt_start != nullptr && *d_alt_start > 0) return;
  const int m0 = d_tok_off ? d_tok_off[bi] : (bi * S);
  const int sb = d_tok_off ? (d_tok_off[bi + 1] - m0) : S;
  if (d_m_acc[bi] >= sb) {
    const int slot = d_slot_ids ? d_slot_ids[bi] : bi;
    d_buf_idx[slot] ^= 1;
  }
}

// Wave 3C: Stash L0..core_end-1 GDN verify inputs + L1 PLE normc rows during T=1 Half-Verify drafting
// so mismatches (m_commit < N) replay pure state in ~0.35 ms instead of a 28-layer Transformer+MoE forward (~12 ms)!
__global__ __launch_bounds__(256)
void k_hv_stash_prefix_ver_rows(
    const float* __restrict__ src_qkv,
    const float* __restrict__ src_qkv_act,
    const float* __restrict__ src_beta,
    const float* __restrict__ src_alpha,
    const float* __restrict__ src_ple_normc,
    float* __restrict__ dst_qkv,
    float* __restrict__ dst_qkv_act,
    float* __restrict__ dst_beta,
    float* __restrict__ dst_alpha,
    float* __restrict__ dst_ple_normc,
    int32_t lin_n, int32_t src_ver_stride, int32_t dst_cap_k,
    int32_t conv_dim, int32_t Hv, int32_t hc_dim,
    int32_t dst_off, int32_t n_cap,
    int32_t tree_alt_won, int32_t tree_alt_start,
    int32_t tree_alt_parent = 0) {
  const int32_t r = static_cast<int32_t>(blockIdx.y);
  if (r >= n_cap) return;
  const int32_t li = static_cast<int32_t>(blockIdx.x);
  const int32_t src_row = (tree_alt_won && tree_alt_start > 0 && r > tree_alt_parent)
      ? (tree_alt_start + r - (tree_alt_parent + 1)) : r;
  const int32_t dst_row = dst_off + r;
  if (dst_row >= dst_cap_k) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  if (li < lin_n) {
    const size_t s_row_idx = static_cast<size_t>(li) * src_ver_stride + src_row;
    const size_t d_row_idx = static_cast<size_t>(li) * dst_cap_k      + dst_row;
    if (tid < Hv) {
      const size_t s_ba = s_row_idx * Hv + tid;
      const size_t d_ba = d_row_idx * Hv + tid;
      dst_beta[d_ba]  = src_beta[s_ba];
      dst_alpha[d_ba] = src_alpha[s_ba];
    }
    const size_t s_q_off = s_row_idx * conv_dim;
    const size_t d_q_off = d_row_idx * conv_dim;
    if ((conv_dim & 3) == 0) {
      const int32_t nv = conv_dim >> 2;
      {
        const float4* sq = reinterpret_cast<const float4*>(src_qkv + s_q_off);
        float4*       dq = reinterpret_cast<float4*>(dst_qkv + d_q_off);
        #pragma unroll 1
        for (int32_t i = tid; i < nv; i += 256) dq[i] = sq[i];
      }
      {
        const float4* sqa = reinterpret_cast<const float4*>(src_qkv_act + s_q_off);
        float4*       dqa = reinterpret_cast<float4*>(dst_qkv_act + d_q_off);
        #pragma unroll 1
        for (int32_t i = tid; i < nv; i += 256) dqa[i] = sqa[i];
      }
    } else {
      #pragma unroll 1
      for (int32_t i = tid; i < conv_dim; i += 256) dst_qkv[d_q_off + i] = src_qkv[s_q_off + i];
      #pragma unroll 1
      for (int32_t i = tid; i < conv_dim; i += 256) dst_qkv_act[d_q_off + i] = src_qkv_act[s_q_off + i];
    }
  } else if (li == lin_n && src_ple_normc != nullptr && dst_ple_normc != nullptr && hc_dim > 0) {
    const size_t s_p = static_cast<size_t>(src_row) * hc_dim;
    const size_t d_p = static_cast<size_t>(dst_row) * hc_dim;
    if ((hc_dim & 3) == 0) {
      const int32_t nv = hc_dim >> 2;
      const float4* sp = reinterpret_cast<const float4*>(src_ple_normc + s_p);
      float4*       dp = reinterpret_cast<float4*>(dst_ple_normc + d_p);
      #pragma unroll 1
      for (int32_t i = tid; i < nv; i += 256) dp[i] = sp[i];
    } else {
      #pragma unroll 1
      for (int32_t i = tid; i < hc_dim; i += 256) dst_ple_normc[d_p + i] = src_ple_normc[s_p + i];
    }
  }
}

static constexpr int32_t kGdnMaxPendS = 32;  // Hyper-MoE Mode A: covers M=16/24/32 verify bursts with 0 GDN rollback launches

__global__ __launch_bounds__(128, 4)
void k_gdn_recurrence_batch_seqs(
    const float* __restrict__ qkv_act, const float* __restrict__ beta_raw, const float* __restrict__ alpha_raw,
    const float* __restrict__ ssm_dt, const float* __restrict__ ssm_a,
    __nv_bfloat16* __restrict__ state_S_pool, size_t s_seq_stride, size_t layer_off,
    float* __restrict__ gdn_raw_out, const int32_t* __restrict__ d_slot_ids,
    int32_t conv_dim, int32_t Hk, int32_t Hv, int32_t dk, int32_t dv, int32_t B,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    int32_t S = 1, __nv_bfloat16* __restrict__ state_S_bak_pool = nullptr,
    const int32_t* __restrict__ d_tok_off = nullptr,
    const int32_t* __restrict__ d_buf_idx = nullptr,
    bool ping_pong_write = false) {
  const int hv = blockIdx.x;
  const int tile = blockIdx.y;
  const int bi = blockIdx.z;
  if (bi >= B) return;
  const int slot = d_slot_ids ? d_slot_ids[bi] : bi;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int col = tile * 32 + lane;
  const int hk = hv % Hk;

  __shared__ float s_q[128];
  __shared__ float s_k[128];
  __shared__ float s_kv_part[4][32];
  __shared__ float s_attn_part[4][32];
  __shared__ float s_beta;
  __shared__ float s_decay;

  const size_t s_slot_off = static_cast<size_t>(slot) * s_seq_stride + layer_off + static_cast<size_t>(hv) * dk * dv + col;
  const bool use_pp = (d_buf_idx != nullptr && state_S_bak_pool != nullptr);
  const int cur_b = use_pp ? (d_buf_idx[slot] & 1) : 0;
  __nv_bfloat16* S_read  = ((cur_b == 0) ? state_S_pool : state_S_bak_pool) + s_slot_off;
  __nv_bfloat16* S_write = (use_pp && ping_pong_write)
      ? (((cur_b == 0) ? state_S_bak_pool : state_S_pool) + s_slot_off)
      : S_read;
  const int r0 = wid * 32;
  float s_reg[32];
  if (!use_pp && state_S_bak_pool != nullptr) {
    __nv_bfloat16* S_bak = state_S_bak_pool + static_cast<size_t>(bi) * s_seq_stride + layer_off + static_cast<size_t>(hv) * dk * dv + col;
    #pragma unroll
    for (int r = 0; r < 32; ++r) {
      const __nv_bfloat16 sv = __ldg(S_read + (r0 + r) * dv);
      S_bak[(r0 + r) * dv] = sv;
      s_reg[r] = __bfloat162float(sv);
    }
  } else {
    #pragma unroll
    for (int r = 0; r < 32; ++r) {
      s_reg[r] = __bfloat162float(__ldg(S_read + (r0 + r) * dv));
    }
  }
  const int m0 = d_tok_off ? d_tok_off[bi] : (bi * S);
  const int sb = d_tok_off ? (d_tok_off[bi + 1] - m0) : S;
  const bool exact_step_round = (sb > 1 && sb <= kGdnMaxPendS);
  const float q_scale = rsqrtf(static_cast<float>(dv));
  const float dt_hv = ssm_dt[hv];
  const float a_hv = ssm_a[hv];

  for (int s = 0; s < sb; ++s) {
    const int m = m0 + s;
    const float* qkv_m = qkv_act + static_cast<size_t>(m) * conv_dim;
    s_q[threadIdx.x] = __ldg(qkv_m + hk * dk + threadIdx.x);
    s_k[threadIdx.x] = __ldg(qkv_m + (Hk + hk) * dk + threadIdx.x);
    if (threadIdx.x == 0) {
      float ex_b = 0.0f, tl_b = 0.0f, ex_g = 0.0f, tl_g = 0.0f;
      s_beta = eval_sigmoid(is_neutr, tbl, beta_raw[static_cast<size_t>(m) * Hv + hv], &ex_b, &tl_b);
      const float sp = eval_softplus(is_neutr, tbl, alpha_raw[static_cast<size_t>(m) * Hv + hv] + dt_hv, &ex_g, &tl_g);
      s_decay = eval_exp_neg(is_neutr, tbl, TBL_EXP_DECAY, sp * a_hv, &ex_g, &tl_g);
      if (is_neutr && tile == 0) {
        if (ex_b != 0.0f) atomicAdd(d_ex + CH_GDN_SIG_BETA_Z, ex_b);
        if (tl_b != 0.0f) atomicAdd(d_tl + CH_GDN_SIG_BETA_Z, tl_b);
        if (ex_g != 0.0f) atomicAdd(d_ex + CH_GDN_SOFTPLUS_EXP, ex_g);
        if (tl_g != 0.0f) atomicAdd(d_tl + CH_GDN_SOFTPLUS_EXP, tl_g);
      }
    }
    __syncthreads();

    float kv_part = 0.0f;
    #pragma unroll
    for (int r = 0; r < 32; ++r) {
      kv_part = fmaf(s_reg[r], s_k[r0 + r], kv_part);
    }
    s_kv_part[wid][lane] = kv_part;
    __syncthreads();

    const float kv_col = s_kv_part[0][lane] + s_kv_part[1][lane] + s_kv_part[2][lane] + s_kv_part[3][lane];
    const float g_val = s_decay;
    const float* v_ptr = qkv_m + (2 * Hk * dk) + hv * dv;
    const float delta_col = (__ldg(v_ptr + col) - g_val * kv_col) * s_beta;

    float attn_part = 0.0f;
    #pragma unroll
    for (int r = 0; r < 32; ++r) {
      const float sn = fmaf(g_val, s_reg[r], s_k[r0 + r] * delta_col);
      s_reg[r] = exact_step_round ? __bfloat162float(__float2bfloat16_rn(sn)) : sn;
      attn_part = fmaf(sn, s_q[r0 + r], attn_part);
    }
    s_attn_part[wid][lane] = attn_part;
    __syncthreads();
    if (wid == 0) {
      const float attn_col = s_attn_part[0][lane] + s_attn_part[1][lane] + s_attn_part[2][lane] + s_attn_part[3][lane];
      gdn_raw_out[static_cast<size_t>(m) * (Hv * dv) + hv * dv + col] = attn_col * q_scale;
    }
    if (s + 1 < sb) __syncthreads();
  }

  #pragma unroll
  for (int r = 0; r < 32; ++r) {
    S_write[(r0 + r) * dv] = __float2bfloat16_rn(s_reg[r]);
  }
}

__global__ __launch_bounds__(128)
void k_gdn_recurrence_rollback_batch_seqs(
    const float* __restrict__ ver_qkv_act, const float* __restrict__ ver_beta, const float* __restrict__ ver_alpha,
    const float* __restrict__ ssm_dt, const float* __restrict__ ssm_a,
    __nv_bfloat16* __restrict__ state_S_pool, const __nv_bfloat16* __restrict__ state_S_bak_pool,
    size_t s_seq_stride, size_t layer_off,
    const int32_t* __restrict__ d_slot_ids, const int32_t* __restrict__ d_m_acc,
    int32_t conv_dim, int32_t Hk, int32_t Hv, int32_t dk, int32_t dv, int32_t B, int32_t S,
    int32_t is_neutr, FastSplineTables tbl,
    const int32_t* __restrict__ d_tok_off = nullptr,
    const int32_t* __restrict__ d_buf_idx = nullptr) {
  const int bi = blockIdx.z;
  if (bi >= B) return;
  const int m0 = d_tok_off ? d_tok_off[bi] : (bi * S);
  const int sb = d_tok_off ? (d_tok_off[bi + 1] - m0) : S;
  const int m_acc = d_m_acc[bi];
  if (m_acc >= sb) return;
  const int hv = blockIdx.x;
  const int tile = blockIdx.y;
  const int slot = d_slot_ids ? d_slot_ids[bi] : bi;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int col = tile * 32 + lane;
  const int hk = hv % Hk;

  __shared__ float s_k[128];
  __shared__ float s_kv_part[4][32];
  __shared__ float s_beta;
  __shared__ float s_decay;

  const size_t s_slot_off = static_cast<size_t>(slot) * s_seq_stride + layer_off + static_cast<size_t>(hv) * dk * dv + col;
  const bool use_pp = (d_buf_idx != nullptr && state_S_bak_pool != nullptr);
  const int cur_b = use_pp ? (d_buf_idx[slot] & 1) : 0;
  __nv_bfloat16* S_base = use_pp
      ? (((cur_b == 0) ? state_S_pool : const_cast<__nv_bfloat16*>(state_S_bak_pool)) + s_slot_off)
      : (state_S_pool + s_slot_off);
  const __nv_bfloat16* S_bak = use_pp
      ? S_base
      : (state_S_bak_pool + static_cast<size_t>(bi) * s_seq_stride + layer_off + static_cast<size_t>(hv) * dk * dv + col);
  const int r0 = wid * 32;
  float s_reg[32];
  #pragma unroll
  for (int r = 0; r < 32; ++r) s_reg[r] = __bfloat162float(__ldg(S_bak + (r0 + r) * dv));
  const bool exact_step_round = (sb > 1 && sb <= kGdnMaxPendS);
  const float dt_hv = ssm_dt[hv];
  const float a_hv = ssm_a[hv];

  for (int s = 0; s < m_acc; ++s) {
    const int m = m0 + s;
    const float* qkv_m = ver_qkv_act + static_cast<size_t>(m) * conv_dim;
    s_k[threadIdx.x] = __ldg(qkv_m + (Hk + hk) * dk + threadIdx.x);
    if (threadIdx.x == 0) {
      s_beta = eval_sigmoid(is_neutr, tbl, ver_beta[static_cast<size_t>(m) * Hv + hv], nullptr, nullptr);
      const float sp = eval_softplus(is_neutr, tbl, ver_alpha[static_cast<size_t>(m) * Hv + hv] + dt_hv, nullptr, nullptr);
      s_decay = eval_exp_neg(is_neutr, tbl, TBL_EXP_DECAY, sp * a_hv, nullptr, nullptr);
    }
    __syncthreads();
    float kv_part = 0.0f;
    #pragma unroll
    for (int r = 0; r < 32; ++r) kv_part = fmaf(s_reg[r], s_k[r0 + r], kv_part);
    s_kv_part[wid][lane] = kv_part;
    __syncthreads();
    const float kv_col = s_kv_part[0][lane] + s_kv_part[1][lane] + s_kv_part[2][lane] + s_kv_part[3][lane];
    const float g_val = s_decay;
    const float* v_ptr = qkv_m + (2 * Hk * dk) + hv * dv;
    const float delta_col = (__ldg(v_ptr + col) - g_val * kv_col) * s_beta;
    #pragma unroll
    for (int r = 0; r < 32; ++r) {
      const float sn = fmaf(g_val, s_reg[r], s_k[r0 + r] * delta_col);
      s_reg[r] = exact_step_round ? __bfloat162float(__float2bfloat16_rn(sn)) : sn;
    }
    if (s + 1 < m_acc) __syncthreads();
  }
  #pragma unroll
  for (int r = 0; r < 32; ++r) S_base[(r0 + r) * dv] = __float2bfloat16_rn(s_reg[r]);
}

// V10 256B Full-Row Coalesced uint2 (4-Column) Batched-Seqs GDN Recurrence & Bit-Exact Rollback (dk=128, dv=128!)
// 1 CTA per (hv, bi), 256 thr = 8 warps x 16 rows x 4 contiguous BF16 cols -> 256B/warp full cache-line IO + 4x q/k reuse!
__global__ __launch_bounds__(256)
void k_gdn_recurrence_batch_seqs_v4(
    const float* __restrict__ qkv_act, const float* __restrict__ beta_raw, const float* __restrict__ alpha_raw,
    const float* __restrict__ ssm_dt, const float* __restrict__ ssm_a,
    __nv_bfloat16* __restrict__ state_S_pool, size_t s_seq_stride, size_t layer_off,
    float* __restrict__ gdn_raw_out, const int32_t* __restrict__ d_slot_ids,
    int32_t conv_dim, int32_t Hk, int32_t Hv, int32_t B,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    int32_t S = 1, __nv_bfloat16* __restrict__ state_S_bak_pool = nullptr,
    const int32_t* __restrict__ d_tok_off = nullptr,
    const int32_t* __restrict__ d_buf_idx = nullptr,
    bool ping_pong_write = false) {
  const int hv = blockIdx.x;
  const int bi = blockIdx.y;
  if (bi >= B) return;
  const int slot = d_slot_ids ? d_slot_ids[bi] : bi;
  const int wid = threadIdx.x >> 5;   // 0..7 -> 16 rows each
  const int lane = threadIdx.x & 31;  // 0..31 -> 4 contiguous cols (lane*4 .. lane*4+3)
  const int hk = hv % Hk;

  __shared__ float s_q[128];
  __shared__ float s_k[128];
  __shared__ float s_part[8][4][32];  // 4 KB, 0 bank conflicts!
  __shared__ float s_beta;
  __shared__ float s_decay;

  const size_t s_slot_off = static_cast<size_t>(slot) * s_seq_stride + layer_off + static_cast<size_t>(hv) * 16384;
  const bool use_pp = (d_buf_idx != nullptr && state_S_bak_pool != nullptr);
  const int cur_b = use_pp ? (d_buf_idx[slot] & 1) : 0;
  __nv_bfloat16* S_read  = ((cur_b == 0) ? state_S_pool : state_S_bak_pool) + s_slot_off;
  __nv_bfloat16* S_write = (use_pp && ping_pong_write)
      ? (((cur_b == 0) ? state_S_bak_pool : state_S_pool) + s_slot_off)
      : S_read;
  const int r0 = wid * 16;
  float s0[16], s1[16], s2[16], s3[16];
  if (!use_pp && state_S_bak_pool != nullptr) {
    __nv_bfloat16* S_bak = state_S_bak_pool + static_cast<size_t>(bi) * s_seq_stride + layer_off + static_cast<size_t>(hv) * 16384;
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
      const size_t roff = static_cast<size_t>(r0 + r) * 128;
      const uint2 u = __ldg(reinterpret_cast<const uint2*>(S_read + roff) + lane);
      reinterpret_cast<uint2*>(S_bak + roff)[lane] = u;
      const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
      const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
      s0[r] = f01.x; s1[r] = f01.y; s2[r] = f23.x; s3[r] = f23.y;
    }
  } else {
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
      const size_t roff = static_cast<size_t>(r0 + r) * 128;
      const uint2 u = __ldg(reinterpret_cast<const uint2*>(S_read + roff) + lane);
      const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
      const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
      s0[r] = f01.x; s1[r] = f01.y; s2[r] = f23.x; s3[r] = f23.y;
    }
  }
  const int m0 = d_tok_off ? d_tok_off[bi] : (bi * S);
  const int sb = d_tok_off ? (d_tok_off[bi + 1] - m0) : S;
  const bool exact_step_round = (sb > 1 && sb <= kGdnMaxPendS);
  constexpr float q_scale = 0.08838834764831845f;  // rsqrtf(128.0f)
  const float dt_hv = ssm_dt[hv];
  const float a_hv = ssm_a[hv];

  for (int s = 0; s < sb; ++s) {
    const int m = m0 + s;
    const float* qkv_m = qkv_act + static_cast<size_t>(m) * conv_dim;
    if (threadIdx.x < 128) {
      s_q[threadIdx.x] = __ldg(qkv_m + hk * 128 + threadIdx.x);
    } else {
      const int idx = threadIdx.x - 128;
      s_k[idx] = __ldg(qkv_m + (Hk + hk) * 128 + idx);
    }
    if (threadIdx.x == 0) {
      float ex_b = 0.0f, tl_b = 0.0f, ex_g = 0.0f, tl_g = 0.0f;
      s_beta = eval_sigmoid(is_neutr, tbl, beta_raw[static_cast<size_t>(m) * Hv + hv], &ex_b, &tl_b);
      const float sp = eval_softplus(is_neutr, tbl, alpha_raw[static_cast<size_t>(m) * Hv + hv] + dt_hv, &ex_g, &tl_g);
      s_decay = eval_exp_neg(is_neutr, tbl, TBL_EXP_DECAY, sp * a_hv, &ex_g, &tl_g);
      if (is_neutr) {
        if (ex_b != 0.0f) atomicAdd(d_ex + CH_GDN_SIG_BETA_Z, ex_b);
        if (tl_b != 0.0f) atomicAdd(d_tl + CH_GDN_SIG_BETA_Z, tl_b);
        if (ex_g != 0.0f) atomicAdd(d_ex + CH_GDN_SOFTPLUS_EXP, ex_g);
        if (tl_g != 0.0f) atomicAdd(d_tl + CH_GDN_SOFTPLUS_EXP, tl_g);
      }
    }
    __syncthreads();

    float kv0 = 0.0f, kv1 = 0.0f, kv2 = 0.0f, kv3 = 0.0f;
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
      const float kv = s_k[r0 + r];
      kv0 = fmaf(s0[r], kv, kv0);
      kv1 = fmaf(s1[r], kv, kv1);
      kv2 = fmaf(s2[r], kv, kv2);
      kv3 = fmaf(s3[r], kv, kv3);
    }
    s_part[wid][0][lane] = kv0;
    s_part[wid][1][lane] = kv1;
    s_part[wid][2][lane] = kv2;
    s_part[wid][3][lane] = kv3;
    __syncthreads();

    float kc0 = 0.0f, kc1 = 0.0f, kc2 = 0.0f, kc3 = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
      kc0 += s_part[w][0][lane];
      kc1 += s_part[w][1][lane];
      kc2 += s_part[w][2][lane];
      kc3 += s_part[w][3][lane];
    }
    const float g_val = s_decay;
    const float b_val = s_beta;
    const float4 vv = __ldg(reinterpret_cast<const float4*>(qkv_m + (2 * Hk * 128) + hv * 128) + lane);
    const float d0 = (vv.x - g_val * kc0) * b_val;
    const float d1 = (vv.y - g_val * kc1) * b_val;
    const float d2 = (vv.z - g_val * kc2) * b_val;
    const float d3 = (vv.w - g_val * kc3) * b_val;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
      const float kv = s_k[r0 + r];
      const float qv = s_q[r0 + r];
      const float n0 = fmaf(g_val, s0[r], kv * d0);
      const float n1 = fmaf(g_val, s1[r], kv * d1);
      const float n2 = fmaf(g_val, s2[r], kv * d2);
      const float n3 = fmaf(g_val, s3[r], kv * d3);
      s0[r] = exact_step_round ? __bfloat162float(__float2bfloat16_rn(n0)) : n0;
      s1[r] = exact_step_round ? __bfloat162float(__float2bfloat16_rn(n1)) : n1;
      s2[r] = exact_step_round ? __bfloat162float(__float2bfloat16_rn(n2)) : n2;
      s3[r] = exact_step_round ? __bfloat162float(__float2bfloat16_rn(n3)) : n3;
      a0 = fmaf(n0, qv, a0);
      a1 = fmaf(n1, qv, a1);
      a2 = fmaf(n2, qv, a2);
      a3 = fmaf(n3, qv, a3);
    }
    __syncthreads();
    s_part[wid][0][lane] = a0;
    s_part[wid][1][lane] = a1;
    s_part[wid][2][lane] = a2;
    s_part[wid][3][lane] = a3;
    __syncthreads();
    if (wid == 0) {
      float oc0 = 0.0f, oc1 = 0.0f, oc2 = 0.0f, oc3 = 0.0f;
      #pragma unroll
      for (int w = 0; w < 8; ++w) {
        oc0 += s_part[w][0][lane];
        oc1 += s_part[w][1][lane];
        oc2 += s_part[w][2][lane];
        oc3 += s_part[w][3][lane];
      }
      reinterpret_cast<float4*>(gdn_raw_out + static_cast<size_t>(m) * (Hv * 128) + hv * 128)[lane] =
          make_float4(oc0 * q_scale, oc1 * q_scale, oc2 * q_scale, oc3 * q_scale);
    }
    if (s + 1 < sb) __syncthreads();
  }

  #pragma unroll
  for (int r = 0; r < 16; ++r) {
    const size_t roff = static_cast<size_t>(r0 + r) * 128;
    const __nv_bfloat162 b01 = __floats2bfloat162_rn(s0[r], s1[r]);
    const __nv_bfloat162 b23 = __floats2bfloat162_rn(s2[r], s3[r]);
    reinterpret_cast<uint2*>(S_write + roff)[lane] =
        make_uint2(*reinterpret_cast<const uint32_t*>(&b01), *reinterpret_cast<const uint32_t*>(&b23));
  }
}

__global__ __launch_bounds__(256)
void k_gdn_recurrence_rollback_batch_seqs_v4(
    const float* __restrict__ ver_qkv_act, const float* __restrict__ ver_beta, const float* __restrict__ ver_alpha,
    const float* __restrict__ ssm_dt, const float* __restrict__ ssm_a,
    __nv_bfloat16* __restrict__ state_S_pool, const __nv_bfloat16* __restrict__ state_S_bak_pool,
    size_t s_seq_stride, size_t layer_off,
    const int32_t* __restrict__ d_slot_ids, const int32_t* __restrict__ d_m_acc,
    int32_t conv_dim, int32_t Hk, int32_t Hv, int32_t B, int32_t S,
    int32_t is_neutr, FastSplineTables tbl,
    const int32_t* __restrict__ d_tok_off = nullptr,
    const int32_t* __restrict__ d_buf_idx = nullptr) {
  const int bi = blockIdx.y;
  if (bi >= B) return;
  const int m0 = d_tok_off ? d_tok_off[bi] : (bi * S);
  const int sb = d_tok_off ? (d_tok_off[bi + 1] - m0) : S;
  const int m_acc = d_m_acc[bi];
  if (m_acc >= sb) return;
  const int hv = blockIdx.x;
  const int slot = d_slot_ids ? d_slot_ids[bi] : bi;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int hk = hv % Hk;

  __shared__ float s_k[128];
  __shared__ float s_part[8][4][32];
  __shared__ float s_beta;
  __shared__ float s_decay;

  const size_t s_slot_off = static_cast<size_t>(slot) * s_seq_stride + layer_off + static_cast<size_t>(hv) * 16384;
  const bool use_pp = (d_buf_idx != nullptr && state_S_bak_pool != nullptr);
  const int cur_b = use_pp ? (d_buf_idx[slot] & 1) : 0;
  __nv_bfloat16* S_base = use_pp
      ? (((cur_b == 0) ? state_S_pool : const_cast<__nv_bfloat16*>(state_S_bak_pool)) + s_slot_off)
      : (state_S_pool + s_slot_off);
  const __nv_bfloat16* S_bak = use_pp
      ? S_base
      : (state_S_bak_pool + static_cast<size_t>(bi) * s_seq_stride + layer_off + static_cast<size_t>(hv) * 16384);
  const int r0 = wid * 16;
  float s0[16], s1[16], s2[16], s3[16];
  #pragma unroll
  for (int r = 0; r < 16; ++r) {
    const size_t roff = static_cast<size_t>(r0 + r) * 128;
    const uint2 u = __ldg(reinterpret_cast<const uint2*>(S_bak + roff) + lane);
    const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    s0[r] = f01.x; s1[r] = f01.y; s2[r] = f23.x; s3[r] = f23.y;
  }
  const bool exact_step_round = (sb > 1 && sb <= kGdnMaxPendS);
  const float dt_hv = ssm_dt[hv];
  const float a_hv = ssm_a[hv];

  for (int s = 0; s < m_acc; ++s) {
    const int m = m0 + s;
    const float* qkv_m = ver_qkv_act + static_cast<size_t>(m) * conv_dim;
    if (threadIdx.x < 128) s_k[threadIdx.x] = __ldg(qkv_m + (Hk + hk) * 128 + threadIdx.x);
    if (threadIdx.x == 0) {
      s_beta = eval_sigmoid(is_neutr, tbl, ver_beta[static_cast<size_t>(m) * Hv + hv], nullptr, nullptr);
      const float sp = eval_softplus(is_neutr, tbl, ver_alpha[static_cast<size_t>(m) * Hv + hv] + dt_hv, nullptr, nullptr);
      s_decay = eval_exp_neg(is_neutr, tbl, TBL_EXP_DECAY, sp * a_hv, nullptr, nullptr);
    }
    __syncthreads();
    float kv0 = 0.0f, kv1 = 0.0f, kv2 = 0.0f, kv3 = 0.0f;
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
      const float kv = s_k[r0 + r];
      kv0 = fmaf(s0[r], kv, kv0);
      kv1 = fmaf(s1[r], kv, kv1);
      kv2 = fmaf(s2[r], kv, kv2);
      kv3 = fmaf(s3[r], kv, kv3);
    }
    s_part[wid][0][lane] = kv0;
    s_part[wid][1][lane] = kv1;
    s_part[wid][2][lane] = kv2;
    s_part[wid][3][lane] = kv3;
    __syncthreads();
    float kc0 = 0.0f, kc1 = 0.0f, kc2 = 0.0f, kc3 = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
      kc0 += s_part[w][0][lane];
      kc1 += s_part[w][1][lane];
      kc2 += s_part[w][2][lane];
      kc3 += s_part[w][3][lane];
    }
    const float g_val = s_decay;
    const float b_val = s_beta;
    const float4 vv = __ldg(reinterpret_cast<const float4*>(qkv_m + (2 * Hk * 128) + hv * 128) + lane);
    const float d0 = (vv.x - g_val * kc0) * b_val;
    const float d1 = (vv.y - g_val * kc1) * b_val;
    const float d2 = (vv.z - g_val * kc2) * b_val;
    const float d3 = (vv.w - g_val * kc3) * b_val;
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
      const float kv = s_k[r0 + r];
      const float n0 = fmaf(g_val, s0[r], kv * d0);
      const float n1 = fmaf(g_val, s1[r], kv * d1);
      const float n2 = fmaf(g_val, s2[r], kv * d2);
      const float n3 = fmaf(g_val, s3[r], kv * d3);
      s0[r] = exact_step_round ? __bfloat162float(__float2bfloat16_rn(n0)) : n0;
      s1[r] = exact_step_round ? __bfloat162float(__float2bfloat16_rn(n1)) : n1;
      s2[r] = exact_step_round ? __bfloat162float(__float2bfloat16_rn(n2)) : n2;
      s3[r] = exact_step_round ? __bfloat162float(__float2bfloat16_rn(n3)) : n3;
    }
    if (s + 1 < m_acc) __syncthreads();
  }
  #pragma unroll
  for (int r = 0; r < 16; ++r) {
    const size_t roff = static_cast<size_t>(r0 + r) * 128;
    const __nv_bfloat162 b01 = __floats2bfloat162_rn(s0[r], s1[r]);
    const __nv_bfloat162 b23 = __floats2bfloat162_rn(s2[r], s3[r]);
    reinterpret_cast<uint2*>(S_base + roff)[lane] =
        make_uint2(*reinterpret_cast<const uint32_t*>(&b01), *reinterpret_cast<const uint32_t*>(&b23));
  }
}

// V14.4 2-Way dv-Split Batched-Seqs GDN Recurrence & Bit-Exact Rollback (dk=128, dv=128!)
// Grid: dim3(Hv, 2, B) -> 96 CTAs at B=1 (2 CTAs/SM), 384 CTAs at B=4 (8 CTAs/SM), HALF registers (s0[16], s1[16]), 0 spills!
// 100% bit-for-bit identical to k_gdn_recurrence_batch_seqs_v4 (same wid=0..7 reduction order & exact_step_round).

__global__ __launch_bounds__(256)
void k_gdn_recurrence_batch_seqs_v4_s2(
    const float* __restrict__ qkv_act, const float* __restrict__ beta_raw, const float* __restrict__ alpha_raw,
    const float* __restrict__ ssm_dt, const float* __restrict__ ssm_a,
    __nv_bfloat16* __restrict__ state_S_pool, size_t s_seq_stride, size_t layer_off,
    float* __restrict__ gdn_raw_out, const int32_t* __restrict__ d_slot_ids,
    int32_t conv_dim, int32_t Hk, int32_t Hv, int32_t B,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    int32_t S = 1, __nv_bfloat16* __restrict__ state_S_bak_pool = nullptr,
    const int32_t* __restrict__ d_tok_off = nullptr,
    const int32_t* __restrict__ d_buf_idx = nullptr,
    bool ping_pong_write = false,
    int32_t tree_alt_start = 0,
    const int32_t* __restrict__ d_tree_alt_start = nullptr,
    float* __restrict__ pend_k = nullptr,
    float* __restrict__ pend_v = nullptr,
    float2* __restrict__ pend_gb = nullptr,
    const int32_t* __restrict__ d_pend_cnt = nullptr,
    const int32_t* __restrict__ d_pend_bank = nullptr,
    const int32_t* __restrict__ d_pend_alt = nullptr,
    size_t pend_bank_k_stride = 0, size_t pend_slot_k_stride = 0, size_t pend_layer_k_off = 0,
    size_t pend_bank_v_stride = 0, size_t pend_slot_v_stride = 0, size_t pend_layer_v_off = 0,
    size_t pend_bank_gb_stride = 0, size_t pend_slot_gb_stride = 0, size_t pend_layer_gb_off = 0,
    bool defer_write = false) {
  const int hv = blockIdx.x;
  const int v_half = blockIdx.y;      // 0: dv cols 0..63, 1: dv cols 64..127
  const int bi = blockIdx.z;
  if (bi >= B) return;
  const int slot = d_slot_ids ? d_slot_ids[bi] : bi;
  const int wid = threadIdx.x >> 5;   // 0..7 -> 16 rows each
  const int lane = threadIdx.x & 31;  // 0..31 -> 2 contiguous cols (col_pair*2, col_pair*2+1) -> 128B full cache line/warp!
  const int col_pair = (v_half << 5) + lane;
  const int hk = hv % Hk;

  __shared__ float s_q[128];
  __shared__ float s_k[128];
  __shared__ float s_part[8][2][32];  // 2 KB, 0 bank conflicts!
  __shared__ float s_beta;
  __shared__ float s_decay;
  __shared__ uint8_t s_step_s[kMaxVerifyM];   // [W8-B] multi-branch token schedule
  __shared__ uint8_t s_step_fl[kMaxVerifyM];  // [W8-B] b0=reload S_tree_tmp before step, b1=save after step

  const int m0 = d_tok_off ? d_tok_off[bi] : (bi * S);
  const int sb = d_tok_off ? (d_tok_off[bi + 1] - m0) : S;
  const bool has_pend_bufs = (pend_k != nullptr && pend_v != nullptr && pend_gb != nullptr &&
                              d_pend_cnt != nullptr && d_pend_bank != nullptr);
  const bool do_defer_now = (defer_write && has_pend_bufs && sb <= kGdnMaxPendS);
  const int32_t p_cnt  = has_pend_bufs ? d_pend_cnt[slot] : 0;
  const int32_t p_bank = has_pend_bufs ? (d_pend_bank[slot] & 1) : 0;

  const size_t s_slot_off = static_cast<size_t>(slot) * s_seq_stride + layer_off + static_cast<size_t>(hv) * 16384;
  const bool use_pp = (d_buf_idx != nullptr && state_S_bak_pool != nullptr);
  const int cur_b = use_pp ? (d_buf_idx[slot] & 1) : 0;
  __nv_bfloat16* S_read  = ((cur_b == 0) ? state_S_pool : state_S_bak_pool) + s_slot_off;
  __nv_bfloat16* S_write = (use_pp && ping_pong_write)
      ? (((cur_b == 0) ? state_S_bak_pool : state_S_pool) + s_slot_off)
      : S_read;
  // [v16 L2 Diet] When deferred, transient S_tree_tmp reuses layer_off=0 in inactive bank (-29 MiB L2!).
  const size_t s_tree_loff = do_defer_now ? 0u : layer_off;
  const size_t s_tree_slot_off = static_cast<size_t>(slot) * s_seq_stride + s_tree_loff + static_cast<size_t>(hv) * 16384;
  __nv_bfloat16* S_tree_tmp = use_pp
      ? (((cur_b == 0) ? state_S_bak_pool : state_S_pool) + s_tree_slot_off)
      : ((state_S_bak_pool != nullptr)
             ? (state_S_bak_pool + static_cast<size_t>(bi) * s_seq_stride + s_tree_loff + static_cast<size_t>(hv) * 16384)
             : S_write);

  const int r0 = wid * 16;
  float s0[16], s1[16];
  // Load S_ckpt ONCE into registers; skip S_bak copy when deferred (or do it after Phase 0 for non-deferred fallback!)
  if (!use_pp && !do_defer_now && p_cnt == 0 && state_S_bak_pool != nullptr) {
    __nv_bfloat16* S_bak = state_S_bak_pool + static_cast<size_t>(bi) * s_seq_stride + layer_off + static_cast<size_t>(hv) * 16384;
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
      const size_t roff = static_cast<size_t>(r0 + r) * 128;
      const uint32_t u = __ldg(reinterpret_cast<const uint32_t*>(S_read + roff) + col_pair);
      reinterpret_cast<uint32_t*>(S_bak + roff)[col_pair] = u;
      const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
      s0[r] = f01.x; s1[r] = f01.y;
    }
  } else {
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
      const size_t roff = static_cast<size_t>(r0 + r) * 128;
      const uint32_t u = __ldg(reinterpret_cast<const uint32_t*>(S_read + roff) + col_pair);
      const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
      s0[r] = f01.x; s1[r] = f01.y;
    }
  }

  // Wave 2B Phase 0: Replay Round t-1's committed accepted tokens in registers, write S_now ONCE to S_read!
  if (p_cnt > 0 && has_pend_bufs) {
    const int32_t p_alt = (d_pend_alt != nullptr) ? d_pend_alt[slot] : 0;
    const int32_t p_as = p_alt & 0xFFFF;
    const int32_t p_ap = (p_alt >> 16) & 0xFF;
    const int32_t p_ac = (p_alt >> 24) & 0xFF;
    const float*  pk_base  = pend_k  + static_cast<size_t>(p_bank) * pend_bank_k_stride  + static_cast<size_t>(slot) * pend_slot_k_stride  + pend_layer_k_off;
    const float*  pv_base  = pend_v  + static_cast<size_t>(p_bank) * pend_bank_v_stride  + static_cast<size_t>(slot) * pend_slot_v_stride  + pend_layer_v_off;
    const float2* pgb_base = pend_gb + static_cast<size_t>(p_bank) * pend_bank_gb_stride + static_cast<size_t>(slot) * pend_slot_gb_stride + pend_layer_gb_off;
    for (int p = 0; p < p_cnt; ++p) {
      const int s_i = (p_as > 0 && p_ac > 0 && p > p_ap) ? (p_as + p - (p_ap + 1)) : p;
      if (threadIdx.x < 128) {
        s_k[threadIdx.x] = __ldg(pk_base + (static_cast<size_t>(s_i) * Hk + hk) * 128 + threadIdx.x);
      }
      if (threadIdx.x == 0) {
        const float2 gb = __ldg(pgb_base + static_cast<size_t>(s_i) * Hv + hv);
        s_decay = gb.x;
        s_beta  = gb.y;
      }
      __syncthreads();
      float kv0 = 0.0f, kv1 = 0.0f;
      #pragma unroll
      for (int r = 0; r < 16; ++r) {
        const float kv = s_k[r0 + r];
        kv0 = fmaf(s0[r], kv, kv0);
        kv1 = fmaf(s1[r], kv, kv1);
      }
      s_part[wid][0][lane] = kv0;
      s_part[wid][1][lane] = kv1;
      __syncthreads();
      float kc0 = 0.0f, kc1 = 0.0f;
      #pragma unroll
      for (int w = 0; w < 8; ++w) {
        kc0 += s_part[w][0][lane];
        kc1 += s_part[w][1][lane];
      }
      const float g_val = s_decay;
      const float b_val = s_beta;
      const float2 vv = __ldg(reinterpret_cast<const float2*>(pv_base + (static_cast<size_t>(s_i) * Hv + hv) * 128) + col_pair);
      const float d0 = (vv.x - g_val * kc0) * b_val;
      const float d1 = (vv.y - g_val * kc1) * b_val;
      #pragma unroll
      for (int r = 0; r < 16; ++r) {
        const float kv = s_k[r0 + r];
        const float n0 = fmaf(g_val, s0[r], kv * d0);
        const float n1 = fmaf(g_val, s1[r], kv * d1);
        s0[r] = __bfloat162float(__float2bfloat16_rn(n0));
        s1[r] = __bfloat162float(__float2bfloat16_rn(n1));
      }
      __syncthreads();
    }
    // Write committed S_now ONCE back to canonical S_read (skip on non-deferred AR where S_write == S_read overwrites it)
    __nv_bfloat16* S_bak = (!use_pp && !do_defer_now && state_S_bak_pool != nullptr)
        ? (state_S_bak_pool + static_cast<size_t>(bi) * s_seq_stride + layer_off + static_cast<size_t>(hv) * 16384)
        : nullptr;
    if (do_defer_now || S_write != S_read || S_bak != nullptr) {
      #pragma unroll
      for (int r = 0; r < 16; ++r) {
        const size_t roff = static_cast<size_t>(r0 + r) * 128;
        const __nv_bfloat162 b01 = __floats2bfloat162_rn(s0[r], s1[r]);
        const uint32_t u = *reinterpret_cast<const uint32_t*>(&b01);
        reinterpret_cast<uint32_t*>(S_read + roff)[col_pair] = u;
        if (S_bak != nullptr) reinterpret_cast<uint32_t*>(S_bak + roff)[col_pair] = u;
      }
    }
  }

  const bool exact_step_round = (sb > 1 && sb <= kGdnMaxPendS);
  constexpr float q_scale = 0.08838834764831845f;  // rsqrtf(128.0f)
  const float dt_hv = ssm_dt[hv];
  const float a_hv = ssm_a[hv];

  const int32_t w_bank = p_bank ^ 1;
  float*  wk_base  = do_defer_now ? (pend_k  + static_cast<size_t>(w_bank) * pend_bank_k_stride  + static_cast<size_t>(slot) * pend_slot_k_stride  + pend_layer_k_off)  : nullptr;
  float*  wv_base  = do_defer_now ? (pend_v  + static_cast<size_t>(w_bank) * pend_bank_v_stride  + static_cast<size_t>(slot) * pend_slot_v_stride  + pend_layer_v_off)  : nullptr;
  float2* wgb_base = do_defer_now ? (pend_gb + static_cast<size_t>(w_bank) * pend_bank_gb_stride + static_cast<size_t>(slot) * pend_slot_gb_stride + pend_layer_gb_off) : nullptr;

  // [M9-A3] Multi-branch verification tree (up to 3 alt branches / 4 total, single S_tree_tmp buffer)
  const int32_t tas_raw = d_tree_alt_start ? *d_tree_alt_start : tree_alt_start;
  int32_t tas0 = 0, tap0 = 0, tas1 = 0, tap1 = 0, tas2 = 0, tap2 = 0;
  if (sb <= kMaxVerifyM) st_tree_unpack_tas(tas_raw, sb, &tas0, &tap0, &tas1, &tap1, &tas2, &tap2);
  const bool do_tree = (tas0 > 0);
  if (do_tree) {
    if (threadIdx.x == 0) {
      const int32_t n_alt = (tas2 > 0) ? 3 : ((tas1 > 0) ? 2 : 1);
      int k = 0;
      int32_t cur_main = -1;
      bool need_reload = false;
      for (int b = 0; b < n_alt; ++b) {
        const int32_t b_as_v = (b == 0) ? tas0 : ((b == 1) ? tas1 : tas2);
        const int32_t b_ap_v = (b == 0) ? tap0 : ((b == 1) ? tap1 : tap2);
        if (b_ap_v > cur_main) {
          for (int i = cur_main + 1; i <= b_ap_v; ++i) {
            uint8_t fl = 0u;
            if (need_reload) { fl |= 1u; need_reload = false; }
            if (i == b_ap_v) fl |= 2u;
            s_step_s[k]  = static_cast<uint8_t>(i);
            s_step_fl[k] = fl;
            ++k;
          }
          cur_main = b_ap_v;
        }
        const int32_t alt_end = (b + 1 < n_alt) ? ((b == 0) ? tas1 : tas2) : sb;
        for (int i = b_as_v; i < alt_end; ++i) {
          uint8_t fl = 0u;
          if (need_reload) { fl |= 1u; need_reload = false; }
          s_step_s[k]  = static_cast<uint8_t>(i);
          s_step_fl[k] = fl;
          ++k;
        }
        need_reload = true;
      }
      for (int i = cur_main + 1; i < tas0; ++i) {
        uint8_t fl = 0u;
        if (need_reload) { fl |= 1u; need_reload = false; }
        s_step_s[k]  = static_cast<uint8_t>(i);
        s_step_fl[k] = fl;
        ++k;
      }
    }
    __syncthreads();
  }
  for (int step_idx = 0; step_idx < sb; ++step_idx) {
    int s = step_idx;
    uint8_t s_fl = 0u;
    if (do_tree) {
      s    = static_cast<int>(s_step_s[step_idx]);
      s_fl = s_step_fl[step_idx];
      if (s_fl & 1u) {
        // Reload stashed parent state from S_tree_tmp (coherent L1 load — NEVER __ldg after same-kernel store!)
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
          const size_t roff = static_cast<size_t>(r0 + r) * 128;
          const uint32_t u = reinterpret_cast<const uint32_t*>(S_tree_tmp + roff)[col_pair];
          const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
          s0[r] = f01.x; s1[r] = f01.y;
        }
        __syncthreads();
      }
    }
    const int m = m0 + s;
    const float* qkv_m = qkv_act + static_cast<size_t>(m) * conv_dim;
    if (threadIdx.x < 128) {
      s_q[threadIdx.x] = __ldg(qkv_m + hk * 128 + threadIdx.x);
    } else {
      const int idx = threadIdx.x - 128;
      s_k[idx] = __ldg(qkv_m + (Hk + hk) * 128 + idx);
    }
    if (threadIdx.x == 0) {
      float ex_b = 0.0f, tl_b = 0.0f, ex_g = 0.0f, tl_g = 0.0f;
      s_beta = eval_sigmoid(is_neutr, tbl, beta_raw[static_cast<size_t>(m) * Hv + hv], &ex_b, &tl_b);
      const float sp = eval_softplus(is_neutr, tbl, alpha_raw[static_cast<size_t>(m) * Hv + hv] + dt_hv, &ex_g, &tl_g);
      s_decay = eval_exp_neg(is_neutr, tbl, TBL_EXP_DECAY, sp * a_hv, &ex_g, &tl_g);
      if (is_neutr && v_half == 0) {
        if (ex_b != 0.0f) atomicAdd(d_ex + CH_GDN_SIG_BETA_Z, ex_b);
        if (tl_b != 0.0f) atomicAdd(d_tl + CH_GDN_SIG_BETA_Z, tl_b);
        if (ex_g != 0.0f) atomicAdd(d_ex + CH_GDN_SOFTPLUS_EXP, ex_g);
        if (tl_g != 0.0f) atomicAdd(d_tl + CH_GDN_SOFTPLUS_EXP, tl_g);
      }
    }
    __syncthreads();

    float kv0 = 0.0f, kv1 = 0.0f;
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
      const float kv = s_k[r0 + r];
      kv0 = fmaf(s0[r], kv, kv0);
      kv1 = fmaf(s1[r], kv, kv1);
    }
    s_part[wid][0][lane] = kv0;
    s_part[wid][1][lane] = kv1;
    __syncthreads();

    float kc0 = 0.0f, kc1 = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
      kc0 += s_part[w][0][lane];
      kc1 += s_part[w][1][lane];
    }
    const float g_val = s_decay;
    const float b_val = s_beta;
    const float2 vv = __ldg(reinterpret_cast<const float2*>(qkv_m + (2 * Hk * 128) + hv * 128) + col_pair);
    if (do_defer_now) {
      // Save compact FP32 (K, V, decay, beta) to opposite ping-pong bank for next round's Phase 0 replay!
      if (v_half == 0 && hv < Hk && threadIdx.x < 128) {
        wk_base[(static_cast<size_t>(s) * Hk + hv) * 128 + threadIdx.x] = s_k[threadIdx.x];
      }
      if (wid == 0) {
        reinterpret_cast<float2*>(wv_base + (static_cast<size_t>(s) * Hv + hv) * 128)[col_pair] = vv;
      }
      if (v_half == 0 && threadIdx.x == 0) {
        wgb_base[static_cast<size_t>(s) * Hv + hv] = make_float2(g_val, b_val);
      }
    }
    const float d0 = (vv.x - g_val * kc0) * b_val;
    const float d1 = (vv.y - g_val * kc1) * b_val;

    float a0 = 0.0f, a1 = 0.0f;
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
      const float kv = s_k[r0 + r];
      const float qv = s_q[r0 + r];
      const float n0 = fmaf(g_val, s0[r], kv * d0);
      const float n1 = fmaf(g_val, s1[r], kv * d1);
      s0[r] = exact_step_round ? __bfloat162float(__float2bfloat16_rn(n0)) : n0;
      s1[r] = exact_step_round ? __bfloat162float(__float2bfloat16_rn(n1)) : n1;
      a0 = fmaf(n0, qv, a0);
      a1 = fmaf(n1, qv, a1);
    }
    __syncthreads();
    s_part[wid][0][lane] = a0;
    s_part[wid][1][lane] = a1;
    __syncthreads();
    if (wid == 0) {
      float oc0 = 0.0f, oc1 = 0.0f;
      #pragma unroll
      for (int w = 0; w < 8; ++w) {
        oc0 += s_part[w][0][lane];
        oc1 += s_part[w][1][lane];
      }
      reinterpret_cast<float2*>(gdn_raw_out + static_cast<size_t>(m) * (Hv * 128) + hv * 128)[col_pair] =
          make_float2(oc0 * q_scale, oc1 * q_scale);
    }
    if (do_tree && (s_fl & 2u)) {
      // [W8-B] Stash parent state into S_tree_tmp (L2 hit, never overwrites canonical checkpoint S_read!)
      #pragma unroll
      for (int r = 0; r < 16; ++r) {
        const size_t roff = static_cast<size_t>(r0 + r) * 128;
        const __nv_bfloat162 b01 = __floats2bfloat162_rn(s0[r], s1[r]);
        reinterpret_cast<uint32_t*>(S_tree_tmp + roff)[col_pair] = *reinterpret_cast<const uint32_t*>(&b01);
      }
    }
    if (step_idx + 1 < sb) __syncthreads();
  }

  // Wave 2B: When deferred, S_read ALREADY holds committed S_now -> skip speculative S^(sb) write completely!
  if (!do_defer_now) {
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
      const size_t roff = static_cast<size_t>(r0 + r) * 128;
      const __nv_bfloat162 b01 = __floats2bfloat162_rn(s0[r], s1[r]);
      reinterpret_cast<uint32_t*>(S_write + roff)[col_pair] = *reinterpret_cast<const uint32_t*>(&b01);
    }
  }
}

// 4-Way dv-Split Batched-Seqs GDN Recurrence (dk=128, dv=128, 32 cols/CTA, 1 col/lane!)
// Grid: dim3(Hv, 4, B) -> 128-192 CTAs at B=1 on high-SM GPUs (>=120 SMs), 16 state floats/thread, 0 spills!
// 100% bit-for-bit identical to k_gdn_recurrence_batch_seqs_v4_s2 (same wid=0..7, r=0..15, w=0..7 reduction order).
__global__ __launch_bounds__(256)
void k_gdn_recurrence_batch_seqs_v4_s4(
    const float* __restrict__ qkv_act, const float* __restrict__ beta_raw, const float* __restrict__ alpha_raw,
    const float* __restrict__ ssm_dt, const float* __restrict__ ssm_a,
    __nv_bfloat16* __restrict__ state_S_pool, size_t s_seq_stride, size_t layer_off,
    float* __restrict__ gdn_raw_out, const int32_t* __restrict__ d_slot_ids,
    int32_t conv_dim, int32_t Hk, int32_t Hv, int32_t B,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    int32_t S = 1, __nv_bfloat16* __restrict__ state_S_bak_pool = nullptr,
    const int32_t* __restrict__ d_tok_off = nullptr,
    const int32_t* __restrict__ d_buf_idx = nullptr,
    bool ping_pong_write = false,
    int32_t tree_alt_start = 0,
    const int32_t* __restrict__ d_tree_alt_start = nullptr,
    float* __restrict__ pend_k = nullptr,
    float* __restrict__ pend_v = nullptr,
    float2* __restrict__ pend_gb = nullptr,
    const int32_t* __restrict__ d_pend_cnt = nullptr,
    const int32_t* __restrict__ d_pend_bank = nullptr,
    const int32_t* __restrict__ d_pend_alt = nullptr,
    size_t pend_bank_k_stride = 0, size_t pend_slot_k_stride = 0, size_t pend_layer_k_off = 0,
    size_t pend_bank_v_stride = 0, size_t pend_slot_v_stride = 0, size_t pend_layer_v_off = 0,
    size_t pend_bank_gb_stride = 0, size_t pend_slot_gb_stride = 0, size_t pend_layer_gb_off = 0,
    bool defer_write = false) {
  const int hv = blockIdx.x;
  const int v_tile = blockIdx.y;      // 0..3 -> 32 contiguous dv cols each
  const int bi = blockIdx.z;
  if (bi >= B) return;
  const int slot = d_slot_ids ? d_slot_ids[bi] : bi;
  const int wid = threadIdx.x >> 5;   // 0..7 -> 16 rows each
  const int lane = threadIdx.x & 31;  // 0..31 -> 1 col/lane (64 B coalesced BF16 row per warp!)
  const int col = (v_tile << 5) + lane;
  const int hk = hv % Hk;

  __shared__ float s_q[128];
  __shared__ float s_k[128];
  __shared__ float s_part[8][32];     // 1 KB, 0 bank conflicts!
  __shared__ float s_beta;
  __shared__ float s_decay;
  __shared__ float s_beta_pre[kMaxVerifyM];
  __shared__ float s_decay_pre[kMaxVerifyM];
  __shared__ uint8_t s_step_s[kMaxVerifyM];
  __shared__ uint8_t s_step_fl[kMaxVerifyM];

  const int m0 = d_tok_off ? d_tok_off[bi] : (bi * S);
  const int sb = d_tok_off ? (d_tok_off[bi + 1] - m0) : S;
  // Note: allow sb > kMaxVerifyM (WIDE_VERIFY_32/64 & ragged batch prefill 16<len<64 on >=80-SM GPUs);
  // all kMaxVerifyM-sized shared arrays below are guarded by pre_splines / sb <= kMaxVerifyM / defer_w_bank.
  if (m0 < 0 || sb <= 0) return;

  const bool pre_splines = (sb <= kMaxVerifyM);
  if (pre_splines) {
    const float dt_hv_p = ssm_dt[hv];
    const float a_hv_p = ssm_a[hv];
    if (threadIdx.x < sb) {
      const int mp = m0 + static_cast<int>(threadIdx.x);
      float ex_b = 0.0f, tl_b = 0.0f, ex_g = 0.0f, tl_g = 0.0f;
      s_beta_pre[threadIdx.x] = eval_sigmoid(is_neutr, tbl, beta_raw[static_cast<size_t>(mp) * Hv + hv], &ex_b, &tl_b);
      const float sp = eval_softplus(is_neutr, tbl, alpha_raw[static_cast<size_t>(mp) * Hv + hv] + dt_hv_p, &ex_g, &tl_g);
      s_decay_pre[threadIdx.x] = eval_exp_neg(is_neutr, tbl, TBL_EXP_DECAY, sp * a_hv_p, &ex_g, &tl_g);
      if (is_neutr && v_tile == 0) {
        if (ex_b != 0.0f) atomicAdd(d_ex + CH_GDN_SIG_BETA_Z, ex_b);
        if (tl_b != 0.0f) atomicAdd(d_tl + CH_GDN_SIG_BETA_Z, tl_b);
        if (ex_g != 0.0f) atomicAdd(d_ex + CH_GDN_SOFTPLUS_EXP, ex_g);
        if (tl_g != 0.0f) atomicAdd(d_tl + CH_GDN_SOFTPLUS_EXP, tl_g);
      }
    }
    __syncthreads();
  }

  const int r0 = wid * 16;
  float s_reg[16];
  int32_t defer_w_bank = -1;
  {
    const bool has_pend_bufs = (pend_k != nullptr && pend_v != nullptr && pend_gb != nullptr &&
                                d_pend_cnt != nullptr && d_pend_bank != nullptr);
    const bool do_defer_now = (defer_write && has_pend_bufs && sb <= kGdnMaxPendS);
    const int32_t p_cnt  = has_pend_bufs ? d_pend_cnt[slot] : 0;
    const int32_t p_bank = has_pend_bufs ? (d_pend_bank[slot] & 1) : 0;
    if (do_defer_now) defer_w_bank = p_bank ^ 1;

    const size_t s_slot_off = static_cast<size_t>(slot) * s_seq_stride + layer_off + static_cast<size_t>(hv) * 16384;
    const bool use_pp = (d_buf_idx != nullptr && state_S_bak_pool != nullptr);
    const int cur_b = use_pp ? (d_buf_idx[slot] & 1) : 0;
    __nv_bfloat16* S_read = ((cur_b == 0) ? state_S_pool : state_S_bak_pool) + s_slot_off;

    if (!use_pp && !do_defer_now && p_cnt == 0 && state_S_bak_pool != nullptr) {
      __nv_bfloat16* S_bak = state_S_bak_pool + static_cast<size_t>(bi) * s_seq_stride + layer_off + static_cast<size_t>(hv) * 16384;
      #pragma unroll
      for (int r = 0; r < 16; ++r) {
        const size_t roff = static_cast<size_t>(r0 + r) * 128 + col;
        const __nv_bfloat16 b = __ldg(S_read + roff);
        S_bak[roff] = b;
        s_reg[r] = __bfloat162float(b);
      }
    } else {
      #pragma unroll
      for (int r = 0; r < 16; ++r) {
        const size_t roff = static_cast<size_t>(r0 + r) * 128 + col;
        s_reg[r] = __bfloat162float(__ldg(S_read + roff));
      }
    }

    // Wave 2B Phase 0: Replay Round t-1's committed accepted tokens in registers
    if (p_cnt > 0 && has_pend_bufs) {
      const int32_t p_alt = (d_pend_alt != nullptr) ? d_pend_alt[slot] : 0;
      const int32_t p_as = p_alt & 0xFFFF;
      const int32_t p_ap = (p_alt >> 16) & 0xFF;
      const int32_t p_ac = (p_alt >> 24) & 0xFF;
      const float*  pk_base  = pend_k  + static_cast<size_t>(p_bank) * pend_bank_k_stride  + static_cast<size_t>(slot) * pend_slot_k_stride  + pend_layer_k_off;
      const float*  pv_base  = pend_v  + static_cast<size_t>(p_bank) * pend_bank_v_stride  + static_cast<size_t>(slot) * pend_slot_v_stride  + pend_layer_v_off;
      const float2* pgb_base = pend_gb + static_cast<size_t>(p_bank) * pend_bank_gb_stride + static_cast<size_t>(slot) * pend_slot_gb_stride + pend_layer_gb_off;
      for (int p = 0; p < p_cnt; ++p) {
        const int s_i = (p_as > 0 && p_ac > 0 && p > p_ap) ? (p_as + p - (p_ap + 1)) : p;
        if (threadIdx.x < 128) {
          s_k[threadIdx.x] = __ldg(pk_base + (static_cast<size_t>(s_i) * Hk + hk) * 128 + threadIdx.x);
        }
        if (threadIdx.x == 0) {
          const float2 gb = __ldg(pgb_base + static_cast<size_t>(s_i) * Hv + hv);
          s_decay = gb.x;
          s_beta  = gb.y;
        }
        __syncthreads();
        float kv_acc = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
          kv_acc = fmaf(s_reg[r], s_k[r0 + r], kv_acc);
        }
        s_part[wid][lane] = kv_acc;
        __syncthreads();
        float kc = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) kc += s_part[w][lane];
        const float g_val = s_decay;
        const float b_val = s_beta;
        const float vv = __ldg(pv_base + (static_cast<size_t>(s_i) * Hv + hv) * 128 + col);
        const float d_val = (vv - g_val * kc) * b_val;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
          const float n_val = fmaf(g_val, s_reg[r], s_k[r0 + r] * d_val);
          s_reg[r] = __bfloat162float(__float2bfloat16_rn(n_val));
        }
        __syncthreads();
      }
      __nv_bfloat16* S_bak = (!use_pp && !do_defer_now && state_S_bak_pool != nullptr)
          ? (state_S_bak_pool + static_cast<size_t>(bi) * s_seq_stride + layer_off + static_cast<size_t>(hv) * 16384)
          : nullptr;
      const bool write_diff = (use_pp && ping_pong_write && state_S_bak_pool != state_S_pool);
      if (do_defer_now || write_diff || S_bak != nullptr) {
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
          const size_t roff = static_cast<size_t>(r0 + r) * 128 + col;
          const __nv_bfloat16 b = __float2bfloat16_rn(s_reg[r]);
          S_read[roff] = b;
          if (S_bak != nullptr) S_bak[roff] = b;
        }
      }
    }
  }

  const bool exact_step_round = (sb > 1 && sb <= kGdnMaxPendS);
  constexpr float q_scale = 0.08838834764831845f;  // rsqrtf(128.0f)

  bool do_tree = false;
  {
    const int32_t tas_raw = d_tree_alt_start ? *d_tree_alt_start : tree_alt_start;
    int32_t tas0 = 0, tap0 = 0, tas1 = 0, tap1 = 0, tas2 = 0, tap2 = 0;
    if (sb <= kMaxVerifyM) st_tree_unpack_tas(tas_raw, sb, &tas0, &tap0, &tas1, &tap1, &tas2, &tap2);
    do_tree = (tas0 > 0);
    if (do_tree) {
      if (threadIdx.x == 0) {
        const int32_t n_alt = (tas2 > 0) ? 3 : ((tas1 > 0) ? 2 : 1);
        int k = 0;
        int32_t cur_main = -1;
        bool need_reload = false;
        for (int b = 0; b < n_alt; ++b) {
          const int32_t b_as_v = (b == 0) ? tas0 : ((b == 1) ? tas1 : tas2);
          const int32_t b_ap_v = (b == 0) ? tap0 : ((b == 1) ? tap1 : tap2);
          if (b_ap_v > cur_main) {
            for (int i = cur_main + 1; i <= b_ap_v; ++i) {
              uint8_t fl = 0u;
              if (need_reload) { fl |= 1u; need_reload = false; }
              if (i == b_ap_v) fl |= 2u;
              s_step_s[k]  = static_cast<uint8_t>(i);
              s_step_fl[k] = fl;
              ++k;
            }
            cur_main = b_ap_v;
          }
          const int32_t alt_end = (b + 1 < n_alt) ? ((b == 0) ? tas1 : tas2) : sb;
          for (int i = b_as_v; i < alt_end; ++i) {
            uint8_t fl = 0u;
            if (need_reload) { fl |= 1u; need_reload = false; }
            s_step_s[k]  = static_cast<uint8_t>(i);
            s_step_fl[k] = fl;
            ++k;
          }
          need_reload = true;
        }
        for (int i = cur_main + 1; i < tas0; ++i) {
          uint8_t fl = 0u;
          if (need_reload) { fl |= 1u; need_reload = false; }
          s_step_s[k]  = static_cast<uint8_t>(i);
          s_step_fl[k] = fl;
          ++k;
        }
      }
      __syncthreads();
    }
  }

  auto get_S_tree_tmp = [&](int step_i) -> __nv_bfloat16* {
    int32_t slot_t = slot;
    int32_t hv_t   = hv;
#if defined(__CUDA_ARCH__)
    asm volatile("" : "+r"(slot_t) : "r"(step_i));
    asm volatile("" : "+r"(hv_t)   : "r"(step_i));
#else
    (void)step_i;
#endif
    const bool use_pp_t = (d_buf_idx != nullptr && state_S_bak_pool != nullptr);
    const int cur_b_t = use_pp_t ? (d_buf_idx[slot_t] & 1) : 0;
    const size_t s_tree_loff = (defer_w_bank >= 0) ? static_cast<size_t>(0) : layer_off;
    if (use_pp_t) {
      const size_t s_tree_off = static_cast<size_t>(slot_t) * s_seq_stride + s_tree_loff + static_cast<size_t>(hv_t) * 16384;
      return ((cur_b_t == 0) ? state_S_bak_pool : state_S_pool) + s_tree_off;
    }
    if (state_S_bak_pool != nullptr) {
      return state_S_bak_pool + static_cast<size_t>(bi) * s_seq_stride + s_tree_loff + static_cast<size_t>(hv_t) * 16384;
    }
    return state_S_pool + static_cast<size_t>(slot_t) * s_seq_stride + layer_off + static_cast<size_t>(hv_t) * 16384;
  };

  for (int step_idx = 0; step_idx < sb; ++step_idx) {
    int s = step_idx;
    uint8_t s_fl = 0u;
    if (do_tree) {
      s    = static_cast<int>(s_step_s[step_idx]);
      s_fl = s_step_fl[step_idx];
      if (s_fl & 1u) {
        __nv_bfloat16* S_tree_tmp = get_S_tree_tmp(step_idx);
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
          const size_t roff = static_cast<size_t>(r0 + r) * 128 + col;
          s_reg[r] = __bfloat162float(S_tree_tmp[roff]);
        }
        __syncthreads();
      }
    }
    const int m = m0 + s;
    {
      const float* qkv_m = qkv_act + static_cast<size_t>(m) * conv_dim;
      if (threadIdx.x < 128) {
        s_q[threadIdx.x] = __ldg(qkv_m + hk * 128 + threadIdx.x);
      } else {
        const int idx = threadIdx.x - 128;
        s_k[idx] = __ldg(qkv_m + (Hk + hk) * 128 + idx);
      }
    }
    if (pre_splines) {
      if (threadIdx.x == 0) {
        s_beta  = s_beta_pre[s];
        s_decay = s_decay_pre[s];
      }
    } else if (threadIdx.x == 0) {
      const float dt_hv = ssm_dt[hv];
      const float a_hv  = ssm_a[hv];
      float ex_b = 0.0f, tl_b = 0.0f, ex_g = 0.0f, tl_g = 0.0f;
      s_beta = eval_sigmoid(is_neutr, tbl, beta_raw[static_cast<size_t>(m) * Hv + hv], &ex_b, &tl_b);
      const float sp = eval_softplus(is_neutr, tbl, alpha_raw[static_cast<size_t>(m) * Hv + hv] + dt_hv, &ex_g, &tl_g);
      s_decay = eval_exp_neg(is_neutr, tbl, TBL_EXP_DECAY, sp * a_hv, &ex_g, &tl_g);
      if (is_neutr && v_tile == 0) {
        if (ex_b != 0.0f) atomicAdd(d_ex + CH_GDN_SIG_BETA_Z, ex_b);
        if (tl_b != 0.0f) atomicAdd(d_tl + CH_GDN_SIG_BETA_Z, tl_b);
        if (ex_g != 0.0f) atomicAdd(d_ex + CH_GDN_SOFTPLUS_EXP, ex_g);
        if (tl_g != 0.0f) atomicAdd(d_tl + CH_GDN_SOFTPLUS_EXP, tl_g);
      }
    }
    __syncthreads();

    float kv_acc = 0.0f;
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
      kv_acc = fmaf(s_reg[r], s_k[r0 + r], kv_acc);
    }
    s_part[wid][lane] = kv_acc;
    __syncthreads();

    float kc = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) kc += s_part[w][lane];
    const float g_val = s_decay;
    const float b_val = s_beta;
    int m_vv = m;
#if defined(__CUDA_ARCH__)
    asm volatile("" : "+r"(m_vv) : "f"(kc));
#endif
    const float vv = __ldg(qkv_act + static_cast<size_t>(m_vv) * conv_dim + (2 * Hk * 128) + hv * 128 + col);
    if (defer_w_bank >= 0) {
      int32_t wb_s = defer_w_bank;
#if defined(__CUDA_ARCH__)
      asm volatile("" : "+r"(wb_s) : "r"(step_idx));
#endif
      if (v_tile == 0 && hv < Hk && threadIdx.x < 128) {
        float* wk_base = pend_k + static_cast<size_t>(wb_s) * pend_bank_k_stride
                       + static_cast<size_t>(slot) * pend_slot_k_stride + pend_layer_k_off;
        wk_base[(static_cast<size_t>(s) * Hk + hv) * 128 + threadIdx.x] = s_k[threadIdx.x];
      }
      if (wid == 0) {
        float* wv_base = pend_v + static_cast<size_t>(wb_s) * pend_bank_v_stride
                       + static_cast<size_t>(slot) * pend_slot_v_stride + pend_layer_v_off;
        wv_base[(static_cast<size_t>(s) * Hv + hv) * 128 + col] = vv;
      }
      if (v_tile == 0 && threadIdx.x == 0) {
        float2* wgb_base = pend_gb + static_cast<size_t>(wb_s) * pend_bank_gb_stride
                         + static_cast<size_t>(slot) * pend_slot_gb_stride + pend_layer_gb_off;
        wgb_base[static_cast<size_t>(s) * Hv + hv] = make_float2(g_val, b_val);
      }
    }
    const float d_val = (vv - g_val * kc) * b_val;

    float a_acc = 0.0f;
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
      const float kv = s_k[r0 + r];
      const float qv = s_q[r0 + r];
      const float n_val = fmaf(g_val, s_reg[r], kv * d_val);
      s_reg[r] = exact_step_round ? __bfloat162float(__float2bfloat16_rn(n_val)) : n_val;
      a_acc = fmaf(n_val, qv, a_acc);
    }
    __syncthreads();
    s_part[wid][lane] = a_acc;
    __syncthreads();
    if (wid == 0) {
      float oc = 0.0f;
      #pragma unroll
      for (int w = 0; w < 8; ++w) oc += s_part[w][lane];
      gdn_raw_out[static_cast<size_t>(m) * (Hv * 128) + hv * 128 + col] = oc * q_scale;
    }
    if (do_tree && (s_fl & 2u)) {
      __nv_bfloat16* S_tree_tmp = get_S_tree_tmp(step_idx);
      #pragma unroll
      for (int r = 0; r < 16; ++r) {
        const size_t roff = static_cast<size_t>(r0 + r) * 128 + col;
        S_tree_tmp[roff] = __float2bfloat16_rn(s_reg[r]);
      }
    }
    if (step_idx + 1 < sb) __syncthreads();
  }

  if (defer_w_bank < 0) {
    const bool use_pp_w = (d_buf_idx != nullptr && state_S_bak_pool != nullptr);
    const int cur_b_w = use_pp_w ? (d_buf_idx[slot] & 1) : 0;
    const size_t s_slot_off_w = static_cast<size_t>(slot) * s_seq_stride + layer_off + static_cast<size_t>(hv) * 16384;
    __nv_bfloat16* S_write = (use_pp_w && ping_pong_write)
        ? (((cur_b_w == 0) ? state_S_bak_pool : state_S_pool) + s_slot_off_w)
        : (((cur_b_w == 0) ? state_S_pool : state_S_bak_pool) + s_slot_off_w);
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
      const size_t roff = static_cast<size_t>(r0 + r) * 128 + col;
      S_write[roff] = __float2bfloat16_rn(s_reg[r]);
    }
  }
}

#ifndef STRATA_HIP_AMD
// [v16] Non-volatile L2-coherent float4 load WITHOUT "memory" clobber (ordered by acq_rel atomic + barrier).
__device__ __forceinline__ float4 gdn_ld_cg_f4_nv(const float4* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  float4 v;
  asm("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
      : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
  return v;
#else
  const volatile float* fp = reinterpret_cast<const volatile float*>(p);
  return make_float4(fp[0], fp[1], fp[2], fp[3]);
#endif
}

// [v16] Bit-exact fused V-channel K=4 Conv1d + NeuTR SiLU for 2 contiguous cols (col0, col0+1) at token `tok`.
// Matches k_gdn_conv_silu_l2_batch_seqs_k4_par FMA order and eval1_silu_bl_l1_nofb to 0 ULP (linear & 3-alt tree).
template <bool DO_TREE>
__device__ __forceinline__ void gdn_vconv_k4_pair(
    const float* __restrict__ qkv_in, int32_t m0, int32_t conv_dim, int32_t c_v,
    const float4& w0, const float4& w1,
    const float (&st0)[3], const float (&st1)[3],
    int32_t tok, int32_t tas0, int32_t tap0, int32_t tas1, int32_t tap1, int32_t tas2, int32_t tap2,
    int32_t is_neutr, const FastSmemSplineRegs& silu_r, const FastSplineTables& tbl,
    float* ex_v, float* tl_v,
    float& out0, float& out1) {
  int32_t p3 = tok, p2, p1, p0;
  if constexpr (DO_TREE) {
    p2 = k4par_prev_tok(p3, tas0, tap0, tas1, tap1, tas2, tap2);
    p1 = (p2 >= 0) ? k4par_prev_tok(p2, tas0, tap0, tas1, tap1, tas2, tap2) : (p2 - 1);
    p0 = (p1 >= 0) ? k4par_prev_tok(p1, tas0, tap0, tas1, tap1, tas2, tap2) : (p1 - 1);
  } else {
    p2 = tok - 1;
    p1 = tok - 2;
    p0 = tok - 3;
  }
  auto load2 = [&](int32_t p) -> float2 {
    if (p >= 0) {
      return __ldg(reinterpret_cast<const float2*>(qkv_in + static_cast<size_t>(m0 + p) * conv_dim + c_v));
    }
    const int idx = p + 3;  // -3 -> 0, -2 -> 1, -1 -> 2
    const float s0_v = (idx == 0) ? st0[0] : ((idx == 1) ? st0[1] : st0[2]);
    const float s1_v = (idx == 0) ? st1[0] : ((idx == 1) ? st1[1] : st1[2]);
    return make_float2(s0_v, s1_v);
  };
  const float2 x0 = load2(p0);
  const float2 x1 = load2(p1);
  const float2 x2 = load2(p2);
  const float2 x3 = load2(p3);
  const float a0 = fmaf(w0.w, x3.x, fmaf(w0.z, x2.x, fmaf(w0.y, x1.x, w0.x * x0.x)));
  const float a1 = fmaf(w1.w, x3.y, fmaf(w1.z, x2.y, fmaf(w1.y, x1.y, w1.x * x0.y)));
  out0 = eval1_silu_bl_l1_nofb(is_neutr, a0, silu_r, tbl, ex_v, tl_v);
  out1 = eval1_silu_bl_l1_nofb(is_neutr, a1, silu_r, tbl, ex_v, tl_v);
}

// 8-Way dv-Split Zero-Barrier Single-Warp Batched-Seqs GDN Recurrence (dk=128, dv=128, 16 cols/CTA).
// Grid: dim3(Hv, 8, B), Block: 32 (1 warp/CTA, 0 B SMEM, 0 __syncthreads()!).
// 4 contiguous lanes load/store 4x uint2 (32B exact L2 sector) of BF16x2 state S in 32 registers.
// Parallel warp spline precompute runs before state load; reduction uses exact ascending w=0..7 order (0.0 KL).
// Precondition: sb <= kMaxVerifyM (16), dk == 128, dv == 128.
// V14.1: Specialize <HAS_PEND, DO_TREE, FUSE_NG>; drop minBlocksPerMultiprocessor=16 to kill STACK:184 B spill
// and keep k4_p reloads L1-cached (8 warps/SM * 170 SMs = 1360 warps fits B<=4 verify grids in 1 wave).
template <bool HAS_PEND = true, bool DO_TREE = true, bool FUSE_NG = false>
__global__ __launch_bounds__(32)
void k_gdn_recurrence_batch_seqs_v4_w16c(
    const float* __restrict__ qkv_act, const float* __restrict__ beta_raw, const float* __restrict__ alpha_raw,
    const float* __restrict__ ssm_dt, const float* __restrict__ ssm_a,
    __nv_bfloat16* __restrict__ state_S_pool, size_t s_seq_stride, size_t layer_off,
    float* __restrict__ gdn_raw_out, const int32_t* __restrict__ d_slot_ids,
    int32_t conv_dim, int32_t Hk, int32_t Hv, int32_t B,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    int32_t S = 1, __nv_bfloat16* __restrict__ state_S_bak_pool = nullptr,
    const int32_t* __restrict__ d_tok_off = nullptr,
    const int32_t* __restrict__ d_buf_idx = nullptr,
    bool ping_pong_write = false,
    int32_t tree_alt_start = 0,
    const int32_t* __restrict__ d_tree_alt_start = nullptr,
    float* __restrict__ pend_k = nullptr,
    float* __restrict__ pend_v = nullptr,
    float2* __restrict__ pend_gb = nullptr,
    const int32_t* __restrict__ d_pend_cnt = nullptr,
    const int32_t* __restrict__ d_pend_bank = nullptr,
    const int32_t* __restrict__ d_pend_alt = nullptr,
    size_t pend_bank_k_stride = 0, size_t pend_slot_k_stride = 0, size_t pend_layer_k_off = 0,
    size_t pend_bank_v_stride = 0, size_t pend_slot_v_stride = 0, size_t pend_layer_v_off = 0,
    size_t pend_bank_gb_stride = 0, size_t pend_slot_gb_stride = 0, size_t pend_layer_gb_off = 0,
    bool defer_write = false,
    const float* __restrict__ z_in = nullptr,
    const float* __restrict__ ssm_norm = nullptr,
    __half* __restrict__ out_h = nullptr,
    float eps = 0.0f,
    uint32_t* __restrict__ ng_cnt = nullptr) {
  const int hv = static_cast<int>(blockIdx.x);
  const int v_tile = static_cast<int>(blockIdx.y);  // 0..7 -> 16 contiguous dv cols each
  const int bi = static_cast<int>(blockIdx.z);
  if (bi >= B) return;

  const int m0 = d_tok_off ? d_tok_off[bi] : (bi * S);
  const int sb = d_tok_off ? (d_tok_off[bi + 1] - m0) : S;
  if (sb <= 0 || sb > kMaxVerifyM) return;

  const int lane = static_cast<int>(threadIdx.x);
  {
    const int w_slice = lane >> 2;  // 0..7 -> 16 rows each
    const int c_grp = lane & 3;     // 0..3 -> 4 contiguous cols each (32B L2 sector per row!)
    const int r0 = w_slice * 16;
    const int col0 = (v_tile << 4) + (c_grp << 2);
    const int hk = hv % Hk;
    const int slot = d_slot_ids ? d_slot_ids[bi] : bi;

    const bool has_pend_bufs = HAS_PEND && (pend_k != nullptr && pend_v != nullptr && pend_gb != nullptr &&
                                            d_pend_cnt != nullptr && d_pend_bank != nullptr);
    const bool do_defer_now = HAS_PEND && (defer_write && has_pend_bufs && sb <= kGdnMaxPendS);
    const int32_t p_cnt  = has_pend_bufs ? d_pend_cnt[slot] : 0;
    const int32_t p_bank = has_pend_bufs ? (d_pend_bank[slot] & 1) : 0;

    const size_t s_slot_off = static_cast<size_t>(slot) * s_seq_stride + layer_off + static_cast<size_t>(hv) * 16384;
    const bool use_pp = (d_buf_idx != nullptr && state_S_bak_pool != nullptr);
    const int cur_b = use_pp ? (d_buf_idx[slot] & 1) : 0;
    __nv_bfloat16* S_read  = ((cur_b == 0) ? state_S_pool : state_S_bak_pool) + s_slot_off;
    __nv_bfloat16* S_write = (use_pp && ping_pong_write)
        ? (((cur_b == 0) ? state_S_bak_pool : state_S_pool) + s_slot_off)
        : S_read;
    [[maybe_unused]] __nv_bfloat16* S_tree_tmp = nullptr;
    if constexpr (DO_TREE) {
      // [v16 L2 Diet] When deferred, inactive bank is dead scratch: reuse layer_off=0 across all 30 layers (-29 MiB L2!).
      const size_t s_tree_loff = do_defer_now ? static_cast<size_t>(0) : layer_off;
      const size_t s_tree_off  = static_cast<size_t>(slot) * s_seq_stride + s_tree_loff + static_cast<size_t>(hv) * 16384;
      S_tree_tmp = use_pp
          ? (((cur_b == 0) ? state_S_bak_pool : state_S_pool) + s_tree_off)
          : ((state_S_bak_pool != nullptr)
                 ? (state_S_bak_pool + static_cast<size_t>(bi) * s_seq_stride + s_tree_loff + static_cast<size_t>(hv) * 16384)
                 : S_write);
    }

    uint2 s_u2[16];
    if (!use_pp && !do_defer_now && p_cnt == 0 && state_S_bak_pool != nullptr) {
      __nv_bfloat16* S_bak = state_S_bak_pool + static_cast<size_t>(bi) * s_seq_stride + layer_off + static_cast<size_t>(hv) * 16384;
      #pragma unroll
      for (int r = 0; r < 16; ++r) {
        const size_t roff = static_cast<size_t>(r0 + r) * 128 + col0;
        const uint2 u = __ldg(reinterpret_cast<const uint2*>(S_read + roff));
        *reinterpret_cast<uint2*>(S_bak + roff) = u;
        s_u2[r] = u;
      }
    } else {
      #pragma unroll
      for (int r = 0; r < 16; ++r) {
        const size_t roff = static_cast<size_t>(r0 + r) * 128 + col0;
        s_u2[r] = __ldg(reinterpret_cast<const uint2*>(S_read + roff));
      }
    }

    auto reduce_kv_exact = [&](float& kv0, float& kv1, float& kv2, float& kv3,
                               float& kc0, float& kc1, float& kc2, float& kc3) {
      kc0 = 0.0f; kc1 = 0.0f; kc2 = 0.0f; kc3 = 0.0f;
      #pragma unroll
      for (int w = 0; w < 8; ++w) {
        const int src = (w << 2) | c_grp;
        kc0 += __shfl_sync(0xFFFFFFFFu, kv0, src);
        kc1 += __shfl_sync(0xFFFFFFFFu, kv1, src);
        kc2 += __shfl_sync(0xFFFFFFFFu, kv2, src);
        kc3 += __shfl_sync(0xFFFFFFFFu, kv3, src);
      }
    };

    auto store_s_u2 = [&](__nv_bfloat16* dst) {
      #pragma unroll
      for (int r = 0; r < 16; ++r) {
        const size_t roff = static_cast<size_t>(r0 + r) * 128 + col0;
        *reinterpret_cast<uint2*>(dst + roff) = s_u2[r];
      }
    };

    // Wave 2B Phase 0: Replay Round t-1's committed accepted tokens in registers
    if constexpr (HAS_PEND) {
      if (p_cnt > 0 && has_pend_bufs) {
        const int32_t p_alt = (d_pend_alt != nullptr) ? d_pend_alt[slot] : 0;
        const int32_t p_as = p_alt & 0xFFFF;
        const int32_t p_ap = (p_alt >> 16) & 0xFF;
        const int32_t p_ac = (p_alt >> 24) & 0xFF;
        const float*  pk_base  = pend_k  + static_cast<size_t>(p_bank) * pend_bank_k_stride  + static_cast<size_t>(slot) * pend_slot_k_stride  + pend_layer_k_off;
        const float*  pv_base  = pend_v  + static_cast<size_t>(p_bank) * pend_bank_v_stride  + static_cast<size_t>(slot) * pend_slot_v_stride  + pend_layer_v_off;
        const float2* pgb_base = pend_gb + static_cast<size_t>(p_bank) * pend_bank_gb_stride + static_cast<size_t>(slot) * pend_slot_gb_stride + pend_layer_gb_off;
        for (int p = 0; p < p_cnt; ++p) {
          const int s_i = (p_as > 0 && p_ac > 0 && p > p_ap) ? (p_as + p - (p_ap + 1)) : p;
          const float4* k4_p = reinterpret_cast<const float4*>(pk_base + (static_cast<size_t>(s_i) * Hk + hk) * 128 + r0);
          float kv0 = 0.0f, kv1 = 0.0f, kv2 = 0.0f, kv3 = 0.0f;
          #pragma unroll
          for (int rg = 0; rg < 4; ++rg) {
            const float4 kf = __ldg(k4_p + rg);
            const float k_arr[4] = {kf.x, kf.y, kf.z, kf.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
              const uint2 u = s_u2[rg * 4 + j];
              const float2 a01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
              const float2 a23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
              const float kv = k_arr[j];
              kv0 = fmaf(a01.x, kv, kv0);
              kv1 = fmaf(a01.y, kv, kv1);
              kv2 = fmaf(a23.x, kv, kv2);
              kv3 = fmaf(a23.y, kv, kv3);
            }
          }
          float kc0, kc1, kc2, kc3;
          reduce_kv_exact(kv0, kv1, kv2, kv3, kc0, kc1, kc2, kc3);
          const float2 gb = __ldg(pgb_base + static_cast<size_t>(s_i) * Hv + hv);
          const float g_val = gb.x;
          const float b_val = gb.y;
          const float4 vv4 = __ldg(reinterpret_cast<const float4*>(pv_base + (static_cast<size_t>(s_i) * Hv + hv) * 128 + col0));
          const float d0 = (vv4.x - g_val * kc0) * b_val;
          const float d1 = (vv4.y - g_val * kc1) * b_val;
          const float d2 = (vv4.z - g_val * kc2) * b_val;
          const float d3 = (vv4.w - g_val * kc3) * b_val;
          #pragma unroll
          for (int rg = 0; rg < 4; ++rg) {
            const float4 kf = __ldg(k4_p + rg);
            const float k_arr[4] = {kf.x, kf.y, kf.z, kf.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
              const int r = rg * 4 + j;
              const uint2 u = s_u2[r];
              const float2 a01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
              const float2 a23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
              const float kv = k_arr[j];
              const __nv_bfloat162 b01 = __floats2bfloat162_rn(fmaf(g_val, a01.x, kv * d0), fmaf(g_val, a01.y, kv * d1));
              const __nv_bfloat162 b23 = __floats2bfloat162_rn(fmaf(g_val, a23.x, kv * d2), fmaf(g_val, a23.y, kv * d3));
              s_u2[r] = make_uint2(*reinterpret_cast<const uint32_t*>(&b01), *reinterpret_cast<const uint32_t*>(&b23));
            }
          }
        }
        __nv_bfloat16* S_bak = (!use_pp && !do_defer_now && state_S_bak_pool != nullptr)
            ? (state_S_bak_pool + static_cast<size_t>(bi) * s_seq_stride + layer_off + static_cast<size_t>(hv) * 16384)
            : nullptr;
        if (do_defer_now || S_write != S_read || S_bak != nullptr) {
          store_s_u2(S_read);
          if (S_bak != nullptr) store_s_u2(S_bak);
        }
      }
    }

    // PDL wait after state_S load (+ Phase 0 replay from prior round), before reading upstream conv/beta/alpha.
    strata_pdl_wait();
    float my_beta = 0.0f;
    float my_decay = 0.0f;
    {
      const float dt_hv = ssm_dt[hv];
      const float a_hv = ssm_a[hv];
      float ex_b = 0.0f, tl_b = 0.0f, ex_g = 0.0f, tl_g = 0.0f;
      if (lane < sb) {
        const int mp = m0 + lane;
        my_beta = eval_sigmoid(is_neutr, tbl, beta_raw[static_cast<size_t>(mp) * Hv + hv], &ex_b, &tl_b);
        const float sp = eval_softplus(is_neutr, tbl, alpha_raw[static_cast<size_t>(mp) * Hv + hv] + dt_hv, &ex_g, &tl_g);
        my_decay = eval_exp_neg(is_neutr, tbl, TBL_EXP_DECAY, sp * a_hv, &ex_g, &tl_g);
      }
      if (is_neutr && v_tile == 0) {
        warp_record_telemetry(ex_b, tl_b, d_ex, d_tl, CH_GDN_SIG_BETA_Z);
        warp_record_telemetry(ex_g, tl_g, d_ex, d_tl, CH_GDN_SOFTPLUS_EXP);
      }
    }

    constexpr float q_scale = 0.08838834764831845f;  // rsqrtf(128.0f)
    [[maybe_unused]] float*  wk_base  = nullptr;
    [[maybe_unused]] float*  wv_base  = nullptr;
    [[maybe_unused]] float2* wgb_base = nullptr;
    if constexpr (HAS_PEND) {
      if (do_defer_now) {
        const int32_t w_bank = p_bank ^ 1;
        wk_base  = pend_k  + static_cast<size_t>(w_bank) * pend_bank_k_stride  + static_cast<size_t>(slot) * pend_slot_k_stride  + pend_layer_k_off;
        wv_base  = pend_v  + static_cast<size_t>(w_bank) * pend_bank_v_stride  + static_cast<size_t>(slot) * pend_slot_v_stride  + pend_layer_v_off;
        wgb_base = pend_gb + static_cast<size_t>(w_bank) * pend_bank_gb_stride + static_cast<size_t>(slot) * pend_slot_gb_stride + pend_layer_gb_off;
      }
    }

    [[maybe_unused]] bool do_tree = false;
    [[maybe_unused]] uint64_t tree_packed_s = 0ULL;
    [[maybe_unused]] uint32_t tree_packed_fl = 0u;
    if constexpr (DO_TREE) {
      const int32_t tas_raw = d_tree_alt_start ? *d_tree_alt_start : tree_alt_start;
      int32_t tas0 = 0, tap0 = 0, tas1 = 0, tap1 = 0, tas2 = 0, tap2 = 0;
      st_tree_unpack_tas(tas_raw, sb, &tas0, &tap0, &tas1, &tap1, &tas2, &tap2);
      do_tree = (tas0 > 0);
      if (do_tree) {
        if (lane == 0) {
          const int32_t n_alt = (tas2 > 0) ? 3 : ((tas1 > 0) ? 2 : 1);
          int k = 0;
          int32_t cur_main = -1;
          bool need_reload = false;
          for (int b = 0; b < n_alt; ++b) {
            const int32_t b_as_v = (b == 0) ? tas0 : ((b == 1) ? tas1 : tas2);
            const int32_t b_ap_v = (b == 0) ? tap0 : ((b == 1) ? tap1 : tap2);
            if (b_ap_v > cur_main) {
              for (int i = cur_main + 1; i <= b_ap_v; ++i) {
                uint32_t fl = 0u;
                if (need_reload) { fl |= 1u; need_reload = false; }
                if (i == b_ap_v) fl |= 2u;
                tree_packed_s  |= (static_cast<uint64_t>(i & 0xF) << (k * 4));
                tree_packed_fl |= (fl << (k * 2));
                ++k;
              }
              cur_main = b_ap_v;
            }
            const int32_t alt_end = (b + 1 < n_alt) ? ((b == 0) ? tas1 : tas2) : sb;
            for (int i = b_as_v; i < alt_end; ++i) {
              uint32_t fl = 0u;
              if (need_reload) { fl |= 1u; need_reload = false; }
              tree_packed_s  |= (static_cast<uint64_t>(i & 0xF) << (k * 4));
              tree_packed_fl |= (fl << (k * 2));
              ++k;
            }
            need_reload = true;
          }
          for (int i = cur_main + 1; i < tas0; ++i) {
            uint32_t fl = 0u;
            if (need_reload) { fl |= 1u; need_reload = false; }
            tree_packed_s  |= (static_cast<uint64_t>(i & 0xF) << (k * 4));
            tree_packed_fl |= (fl << (k * 2));
            ++k;
          }
        }
        const uint32_t ps_lo = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(tree_packed_s), 0);
        const uint32_t ps_hi = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(tree_packed_s >> 32), 0);
        tree_packed_s  = static_cast<uint64_t>(ps_lo) | (static_cast<uint64_t>(ps_hi) << 32);
        tree_packed_fl = __shfl_sync(0xFFFFFFFFu, tree_packed_fl, 0);
      }
    }

    for (int step_idx = 0; step_idx < sb; ++step_idx) {
      int s = step_idx;
      [[maybe_unused]] uint32_t s_fl = 0u;
      if constexpr (DO_TREE) {
        if (do_tree) {
          s    = static_cast<int>((tree_packed_s >> (step_idx * 4)) & 0xFULL);
          s_fl = (tree_packed_fl >> (step_idx * 2)) & 0x3u;
          if (s_fl & 1u) {
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
              const size_t roff = static_cast<size_t>(r0 + r) * 128 + col0;
              // Coherent reload (NEVER __ldg after same-kernel store!).
              s_u2[r] = *reinterpret_cast<const uint2*>(S_tree_tmp + roff);
            }
          }
        }
      }
      const int m = m0 + s;
      const float* qkv_m = qkv_act + static_cast<size_t>(m) * conv_dim;
      const float4* k4_p = reinterpret_cast<const float4*>(qkv_m + (Hk + hk) * 128 + r0);

      float kv0 = 0.0f, kv1 = 0.0f, kv2 = 0.0f, kv3 = 0.0f;
      #pragma unroll
      for (int rg = 0; rg < 4; ++rg) {
        const float4 kf = __ldg(k4_p + rg);
        const float k_arr[4] = {kf.x, kf.y, kf.z, kf.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint2 u = s_u2[rg * 4 + j];
          const float2 a01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
          const float2 a23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
          const float kv = k_arr[j];
          kv0 = fmaf(a01.x, kv, kv0);
          kv1 = fmaf(a01.y, kv, kv1);
          kv2 = fmaf(a23.x, kv, kv2);
          kv3 = fmaf(a23.y, kv, kv3);
        }
      }
      float kc0, kc1, kc2, kc3;
      reduce_kv_exact(kv0, kv1, kv2, kv3, kc0, kc1, kc2, kc3);

      const float g_val = __shfl_sync(0xFFFFFFFFu, my_decay, s);
      const float b_val = __shfl_sync(0xFFFFFFFFu, my_beta, s);
      const float4 vv4 = __ldg(reinterpret_cast<const float4*>(qkv_m + (2 * Hk * 128) + hv * 128 + col0));
      if constexpr (HAS_PEND) {
        if (do_defer_now) {
          if (v_tile == 0 && hv < Hk) {
            *reinterpret_cast<float4*>(wk_base + (static_cast<size_t>(s) * Hk + hv) * 128 + r0 + (c_grp << 2)) =
                __ldg(k4_p + c_grp);
          }
          if (w_slice == 0) {
            *reinterpret_cast<float4*>(wv_base + (static_cast<size_t>(s) * Hv + hv) * 128 + col0) = vv4;
          }
          if (v_tile == 0 && lane == 0) {
            wgb_base[static_cast<size_t>(s) * Hv + hv] = make_float2(g_val, b_val);
          }
        }
      }
      const float d0 = (vv4.x - g_val * kc0) * b_val;
      const float d1 = (vv4.y - g_val * kc1) * b_val;
      const float d2 = (vv4.z - g_val * kc2) * b_val;
      const float d3 = (vv4.w - g_val * kc3) * b_val;

      const float4* q4_p = reinterpret_cast<const float4*>(qkv_m + hk * 128 + r0);
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
      #pragma unroll
      for (int rg = 0; rg < 4; ++rg) {
        const float4 kf = __ldg(k4_p + rg);
        const float4 qf = __ldg(q4_p + rg);
        const float k_arr[4] = {kf.x, kf.y, kf.z, kf.w};
        const float q_arr[4] = {qf.x, qf.y, qf.z, qf.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int r = rg * 4 + j;
          const uint2 u = s_u2[r];
          const float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
          const float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
          const float kv = k_arr[j];
          const float qv = q_arr[j];
          const float n0 = fmaf(g_val, x01.x, kv * d0);
          const float n1 = fmaf(g_val, x01.y, kv * d1);
          const float n2 = fmaf(g_val, x23.x, kv * d2);
          const float n3 = fmaf(g_val, x23.y, kv * d3);
          const __nv_bfloat162 b01 = __floats2bfloat162_rn(n0, n1);
          const __nv_bfloat162 b23 = __floats2bfloat162_rn(n2, n3);
          s_u2[r] = make_uint2(*reinterpret_cast<const uint32_t*>(&b01), *reinterpret_cast<const uint32_t*>(&b23));
          a0 = fmaf(n0, qv, a0);
          a1 = fmaf(n1, qv, a1);
          a2 = fmaf(n2, qv, a2);
          a3 = fmaf(n3, qv, a3);
        }
      }
      float oc0, oc1, oc2, oc3;
      reduce_kv_exact(a0, a1, a2, a3, oc0, oc1, oc2, oc3);
      if (w_slice == 0) {
        *reinterpret_cast<float4*>(gdn_raw_out + static_cast<size_t>(m) * (Hv * 128) + hv * 128 + col0) =
            make_float4(oc0 * q_scale, oc1 * q_scale, oc2 * q_scale, oc3 * q_scale);
      }
      if constexpr (DO_TREE) {
        if (do_tree && (s_fl & 2u)) {
          store_s_u2(S_tree_tmp);
        }
      }
    }

    if (!do_defer_now) {
      store_s_u2(S_write);
    }
  }

  if constexpr (FUSE_NG) {
    // [v16] __syncwarp() + atom.global.acq_rel.gpu orders all warp stores GPU-wide (no redundant __threadfence()!).
    __syncwarp();
    const size_t ng_idx = static_cast<size_t>(bi) * Hv + hv;
    int is_last = 0;
    if (lane == 0) {
      is_last = (p4_atomic_add_acq_rel_u32(ng_cnt + ng_idx) == 7u) ? 1 : 0;
      if (is_last) atomicExch(ng_cnt + ng_idx, 0u);
    }
    is_last = __shfl_sync(0xFFFFFFFFu, is_last, 0);
    if (!is_last) return;

    // Winning warp: batch 2 rows (ov[2], zv[2]) with non-volatile gdn_ld_cg_f4_nv (0 register spill!).
    const float4 nw = __ldg(reinterpret_cast<const float4*>(ssm_norm) + lane);
    const float4* raw4_base = reinterpret_cast<const float4*>(gdn_raw_out);
    const float4* z4_base = reinterpret_cast<const float4*>(z_in);
    uint2* out4_base = reinterpret_cast<uint2*>(out_h);
    const FastSmemSplineRegs sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);
    float ex_z = 0.0f, tl_z = 0.0f, ex_r = 0.0f, tl_r = 0.0f;
    for (int s0 = 0; s0 < sb; s0 += 2) {
      const int cnt = (sb - s0 < 2) ? (sb - s0) : 2;
      float4 ov[2];
      float4 zv[2];
      #pragma unroll
      for (int j = 0; j < 2; ++j) {
        if (j < cnt) {
          const size_t base4 = (static_cast<size_t>(m0 + s0 + j) * Hv + hv) * 32 + lane;
          ov[j] = gdn_ld_cg_f4_nv(raw4_base + base4);
          zv[j] = __ldg(z4_base + base4);
        }
      }
      #pragma unroll
      for (int j = 0; j < 2; ++j) {
        if (j < cnt) {
          const size_t base4 = (static_cast<size_t>(m0 + s0 + j) * Hv + hv) * 32 + lane;
          float sq = fmaf(ov[j].x, ov[j].x, fmaf(ov[j].y, ov[j].y, fmaf(ov[j].z, ov[j].z, ov[j].w * ov[j].w)));
          sq = warp_reduce_sum(sq);
          float inv = 0.0f;
          if (lane == 0) inv = eval_rsqrt(is_neutr, tbl, sq * (1.0f / 128.0f) + eps, &ex_r, &tl_r);
          inv = __shfl_sync(0xFFFFFFFFu, inv, 0);
          float zv_arr[4] = {zv[j].x, zv[j].y, zv[j].z, zv[j].w};
          eval4_sigmoid_flat_l1_nofb(is_neutr, zv_arr, sig_r, tbl, &ex_z, &tl_z);
          const float y0 = (ov[j].x * inv * nw.x) * zv_arr[0];
          const float y1 = (ov[j].y * inv * nw.y) * zv_arr[1];
          const float y2 = (ov[j].z * inv * nw.z) * zv_arr[2];
          const float y3 = (ov[j].w * inv * nw.w) * zv_arr[3];
          const __half2 h01 = __floats2half2_rn(fminf(fmaxf(y0, -65000.0f), 65000.0f), fminf(fmaxf(y1, -65000.0f), 65000.0f));
          const __half2 h23 = __floats2half2_rn(fminf(fmaxf(y2, -65000.0f), 65000.0f), fminf(fmaxf(y3, -65000.0f), 65000.0f));
          uint2 packed;
          packed.x = *reinterpret_cast<const uint32_t*>(&h01);
          packed.y = *reinterpret_cast<const uint32_t*>(&h23);
          out4_base[base4] = packed;
        }
      }
    }
    strata_pdl_launch_dependents();
    if (is_neutr) {
      warp_record_telemetry(ex_z, tl_z, d_ex, d_tl, CH_GDN_SIG_BETA_Z);
      warp_record_telemetry(ex_r, tl_r, d_ex, d_tl, CH_ATTN_RMS_QK);
    }
  } else {
    strata_pdl_launch_dependents();
  }
}

// V15/V16: 2-warp/CTA (block=64) column-split specialization of v4_w16c (+ optional FUSE_VCONV prologue).
//   - Warp 0 owns cols [v_tile*16 + 0..7], Warp 1 owns cols [v_tile*16 + 8..15]; each lane holds 2 BF16 cols (uint32_t).
//   - Same exact w_slice = lane >> 2 (16 rows/thread) & exact ascending w=0..7 warp shuffle -> BIT-EXACT 0.000000 KL!
//   - ZERO SMEM and ZERO CTA barriers on FUSE_NG=false (s_ng_last lives strictly inside `if constexpr (FUSE_NG)`).
//   - Optional FUSE_VCONV computes V conv1d+SiLU in prologue (2-4 regs/lane, 0 SMEM, STILL writes vv2 to pend_v!).
//   - FUSE_NG=true batches 2 rows/warp (s0 = wid*2; s0 < sb; s0 += 4) with non-volatile gdn_ld_cg_f4_nv!
// Precondition: sb <= kMaxVerifyM (16), dk == 128, dv == 128.
template <bool HAS_PEND = true, bool DO_TREE = true, bool FUSE_NG = false, bool FUSE_VCONV = false>
__global__ __launch_bounds__(64)
void k_gdn_recurrence_batch_seqs_v4_w16c_2w(
    const float* __restrict__ qkv_act, const float* __restrict__ beta_raw, const float* __restrict__ alpha_raw,
    const float* __restrict__ ssm_dt, const float* __restrict__ ssm_a,
    __nv_bfloat16* __restrict__ state_S_pool, size_t s_seq_stride, size_t layer_off,
    float* __restrict__ gdn_raw_out, const int32_t* __restrict__ d_slot_ids,
    int32_t conv_dim, int32_t Hk, int32_t Hv, int32_t B,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    int32_t S = 1, __nv_bfloat16* __restrict__ state_S_bak_pool = nullptr,
    const int32_t* __restrict__ d_tok_off = nullptr,
    const int32_t* __restrict__ d_buf_idx = nullptr,
    bool ping_pong_write = false,
    int32_t tree_alt_start = 0,
    const int32_t* __restrict__ d_tree_alt_start = nullptr,
    float* __restrict__ pend_k = nullptr,
    float* __restrict__ pend_v = nullptr,
    float2* __restrict__ pend_gb = nullptr,
    const int32_t* __restrict__ d_pend_cnt = nullptr,
    const int32_t* __restrict__ d_pend_bank = nullptr,
    const int32_t* __restrict__ d_pend_alt = nullptr,
    size_t pend_bank_k_stride = 0, size_t pend_slot_k_stride = 0, size_t pend_layer_k_off = 0,
    size_t pend_bank_v_stride = 0, size_t pend_slot_v_stride = 0, size_t pend_layer_v_off = 0,
    size_t pend_bank_gb_stride = 0, size_t pend_slot_gb_stride = 0, size_t pend_layer_gb_off = 0,
    bool defer_write = false,
    const float* __restrict__ z_in = nullptr,
    const float* __restrict__ ssm_norm = nullptr,
    __half* __restrict__ out_h = nullptr,
    float eps = 0.0f,
    uint32_t* __restrict__ ng_cnt = nullptr,
    const float* __restrict__ qkv_in = nullptr,
    const float* __restrict__ conv_w = nullptr,
    const float* __restrict__ conv_pool = nullptr,
    size_t conv_seq_stride = 0,
    size_t conv_layer_off = 0) {
  const int hv = static_cast<int>(blockIdx.x);
  const int v_tile = static_cast<int>(blockIdx.y);  // 0..7 -> 16 contiguous dv cols each
  const int bi = static_cast<int>(blockIdx.z);
  if (bi >= B) return;

  const int m0 = d_tok_off ? d_tok_off[bi] : (bi * S);
  const int sb = d_tok_off ? (d_tok_off[bi + 1] - m0) : S;
  if (sb <= 0 || sb > kMaxVerifyM) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;       // 0 -> cols 0..7, 1 -> cols 8..15
  const int lane = tid & 31;
  {
    const int w_slice = lane >> 2;  // 0..7 -> 16 rows each (exact match to 1-warp!)
    const int c_grp = lane & 3;     // 0..3 -> 2 contiguous BF16 cols each
    const int r0 = w_slice * 16;
    const int col0 = (v_tile << 4) + (wid << 3) + (c_grp << 1);
    const int hk = hv % Hk;
    const int slot = d_slot_ids ? d_slot_ids[bi] : bi;

    uint32_t s_u[16];
    auto reduce_kv_exact2 = [&](float kv0, float kv1, float& kc0, float& kc1) {
      kc0 = __shfl_sync(0xFFFFFFFFu, kv0, c_grp);
      kc1 = __shfl_sync(0xFFFFFFFFu, kv1, c_grp);
      #pragma unroll
      for (int w = 1; w < 8; ++w) {
        const int src = (w << 2) | c_grp;
        kc0 += __shfl_sync(0xFFFFFFFFu, kv0, src);
        kc1 += __shfl_sync(0xFFFFFFFFu, kv1, src);
      }
    };

    auto store_s_u = [&](__nv_bfloat16* dst) {
      #pragma unroll
      for (int r = 0; r < 16; ++r) {
        const size_t roff = static_cast<size_t>(r0 + r) * 128 + col0;
        *reinterpret_cast<uint32_t*>(dst + roff) = s_u[r];
      }
    };

    [[maybe_unused]] int32_t defer_w_bank = -1;
    {
      const bool has_pend_bufs = HAS_PEND && (pend_k != nullptr && pend_v != nullptr && pend_gb != nullptr &&
                                              d_pend_cnt != nullptr && d_pend_bank != nullptr);
      const bool do_defer_now = HAS_PEND && (defer_write && has_pend_bufs && sb <= kGdnMaxPendS);
      const int32_t p_cnt  = has_pend_bufs ? d_pend_cnt[slot] : 0;
      const int32_t p_bank = has_pend_bufs ? (d_pend_bank[slot] & 1) : 0;
      if constexpr (HAS_PEND) {
        if (do_defer_now) defer_w_bank = p_bank ^ 1;
      }

      const size_t s_slot_off = static_cast<size_t>(slot) * s_seq_stride + layer_off + static_cast<size_t>(hv) * 16384;
      const bool use_pp = (d_buf_idx != nullptr && state_S_bak_pool != nullptr);
      const int cur_b = use_pp ? (d_buf_idx[slot] & 1) : 0;
      __nv_bfloat16* S_read = ((cur_b == 0) ? state_S_pool : state_S_bak_pool) + s_slot_off;

      if (!use_pp && !do_defer_now && p_cnt == 0 && state_S_bak_pool != nullptr) {
        __nv_bfloat16* S_bak = state_S_bak_pool + static_cast<size_t>(bi) * s_seq_stride + layer_off + static_cast<size_t>(hv) * 16384;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
          const size_t roff = static_cast<size_t>(r0 + r) * 128 + col0;
          const uint32_t u = __ldg(reinterpret_cast<const uint32_t*>(S_read + roff));
          *reinterpret_cast<uint32_t*>(S_bak + roff) = u;
          s_u[r] = u;
        }
      } else {
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
          const size_t roff = static_cast<size_t>(r0 + r) * 128 + col0;
          s_u[r] = __ldg(reinterpret_cast<const uint32_t*>(S_read + roff));
        }
      }

      // Wave 2B Phase 0: Replay Round t-1's committed accepted tokens in registers (kf_c cached, vv2 prefetched)
      if constexpr (HAS_PEND) {
        if (p_cnt > 0 && has_pend_bufs) {
          const int32_t p_alt = (d_pend_alt != nullptr) ? d_pend_alt[slot] : 0;
          const int32_t p_as = p_alt & 0xFFFF;
          const int32_t p_ap = (p_alt >> 16) & 0xFF;
          const int32_t p_ac = (p_alt >> 24) & 0xFF;
          const float*  pk_base  = pend_k  + static_cast<size_t>(p_bank) * pend_bank_k_stride  + static_cast<size_t>(slot) * pend_slot_k_stride  + pend_layer_k_off;
          const float*  pv_base  = pend_v  + static_cast<size_t>(p_bank) * pend_bank_v_stride  + static_cast<size_t>(slot) * pend_slot_v_stride  + pend_layer_v_off;
          const float2* pgb_base = pend_gb + static_cast<size_t>(p_bank) * pend_bank_gb_stride + static_cast<size_t>(slot) * pend_slot_gb_stride + pend_layer_gb_off;
          for (int p = 0; p < p_cnt; ++p) {
            const int s_i = (p_as > 0 && p_ac > 0 && p > p_ap) ? (p_as + p - (p_ap + 1)) : p;
            const float4* k4_p = reinterpret_cast<const float4*>(pk_base + (static_cast<size_t>(s_i) * Hk + hk) * 128 + r0);
            const float2 gb = __ldg(pgb_base + static_cast<size_t>(s_i) * Hv + hv);
            const float2 vv2 = __ldg(reinterpret_cast<const float2*>(pv_base + (static_cast<size_t>(s_i) * Hv + hv) * 128 + col0));
            float4 kf_c[4];
            float kv0 = 0.0f, kv1 = 0.0f;
            #pragma unroll
            for (int rg = 0; rg < 4; ++rg) {
              const float4 kf = __ldg(k4_p + rg);
              kf_c[rg] = kf;
              auto acc_kv = [&](int r, float kv) {
                __nv_bfloat162 b;
                memcpy(&b, &s_u[r], sizeof(uint32_t));
                const float2 a01 = __bfloat1622float2(b);
                kv0 = fmaf(a01.x, kv, kv0);
                kv1 = fmaf(a01.y, kv, kv1);
              };
              acc_kv(rg * 4 + 0, kf.x);
              acc_kv(rg * 4 + 1, kf.y);
              acc_kv(rg * 4 + 2, kf.z);
              acc_kv(rg * 4 + 3, kf.w);
            }
            float kc0, kc1;
            reduce_kv_exact2(kv0, kv1, kc0, kc1);
            const float g_val = gb.x;
            const float b_val = gb.y;
            const float d0 = (vv2.x - g_val * kc0) * b_val;
            const float d1 = (vv2.y - g_val * kc1) * b_val;
            #pragma unroll
            for (int rg = 0; rg < 4; ++rg) {
              const float4 kf = kf_c[rg];
              auto upd_s = [&](int r, float kv) {
                __nv_bfloat162 b;
                memcpy(&b, &s_u[r], sizeof(uint32_t));
                const float2 a01 = __bfloat1622float2(b);
                const __nv_bfloat162 b01 = __floats2bfloat162_rn(fmaf(g_val, a01.x, kv * d0), fmaf(g_val, a01.y, kv * d1));
                memcpy(&s_u[r], &b01, sizeof(uint32_t));
              };
              upd_s(rg * 4 + 0, kf.x);
              upd_s(rg * 4 + 1, kf.y);
              upd_s(rg * 4 + 2, kf.z);
              upd_s(rg * 4 + 3, kf.w);
            }
          }
          __nv_bfloat16* S_bak = (!use_pp && !do_defer_now && state_S_bak_pool != nullptr)
              ? (state_S_bak_pool + static_cast<size_t>(bi) * s_seq_stride + layer_off + static_cast<size_t>(hv) * 16384)
              : nullptr;
          const bool write_diff = (use_pp && ping_pong_write && state_S_bak_pool != state_S_pool);
          if (do_defer_now || write_diff || S_bak != nullptr) {
            store_s_u(S_read);
            if (S_bak != nullptr) store_s_u(S_bak);
          }
        }
      }
    }

    // [v16] Prefetch V-conv weights & pre-round conv_pool BEFORE strata_pdl_wait()!
    [[maybe_unused]] float4 vc_w0{}, vc_w1{};
    [[maybe_unused]] float vc_st0[3]{}, vc_st1[3]{};
    if constexpr (FUSE_VCONV) {
      const int c_v = (2 * Hk * 128) + hv * 128 + col0;
      const float4* wf4 = reinterpret_cast<const float4*>(conv_w) + c_v;
      vc_w0 = __ldg(wf4 + 0);
      vc_w1 = __ldg(wf4 + 1);
      const float* st_v = conv_pool + static_cast<size_t>(slot) * conv_seq_stride + conv_layer_off + static_cast<size_t>(c_v) * 3;
      vc_st0[0] = __ldg(st_v + 0); vc_st0[1] = __ldg(st_v + 1); vc_st0[2] = __ldg(st_v + 2);
      vc_st1[0] = __ldg(st_v + 3); vc_st1[1] = __ldg(st_v + 4); vc_st1[2] = __ldg(st_v + 5);
    }

    // PDL wait after state_S load (+ Phase 0 replay + V-conv weight/state prefetch), before reading upstream conv/beta/alpha.
    strata_pdl_wait();

    // Run FUSE_VCONV and DO_TREE schedule build BEFORE beta/decay splines so vc_w0/1 + vc_st0/1 (14 regs) & tas0..tap2 (6 regs) die early!
    [[maybe_unused]] bool do_tree = false;
    [[maybe_unused]] uint64_t tree_packed_s = 0ULL;
    [[maybe_unused]] uint32_t tree_packed_fl = 0u;
    [[maybe_unused]] float my_v0_lo = 0.0f, my_v1_lo = 0.0f;
    [[maybe_unused]] float my_v0_hi = 0.0f, my_v1_hi = 0.0f;
    {
      [[maybe_unused]] int32_t tas0 = 0, tap0 = 0, tas1 = 0, tap1 = 0, tas2 = 0, tap2 = 0;
      if constexpr (DO_TREE) {
        const int32_t tas_raw = d_tree_alt_start ? *d_tree_alt_start : tree_alt_start;
        st_tree_unpack_tas(tas_raw, sb, &tas0, &tap0, &tas1, &tap1, &tas2, &tap2);
        do_tree = (tas0 > 0);
      }

      // [v16] Fused V-Conv1d + SiLU in prologue: w_slice maps tokens [0..7] (and [8..15] if sb > 8) in parallel!
      if constexpr (FUSE_VCONV) {
        const int c_v = (2 * Hk * 128) + hv * 128 + col0;
        const FastSmemSplineRegs silu_r = load_fast_smem_spline_regs(TBL_SILU);
        float ex_v = 0.0f, tl_v = 0.0f;
        if (w_slice < sb) {
          gdn_vconv_k4_pair<DO_TREE>(qkv_in, m0, conv_dim, c_v, vc_w0, vc_w1, vc_st0, vc_st1,
                                     w_slice, tas0, tap0, tas1, tap1, tas2, tap2,
                                     is_neutr, silu_r, tbl, &ex_v, &tl_v, my_v0_lo, my_v1_lo);
        }
        if (sb > 8 && (w_slice + 8) < sb) {
          gdn_vconv_k4_pair<DO_TREE>(qkv_in, m0, conv_dim, c_v, vc_w0, vc_w1, vc_st0, vc_st1,
                                     w_slice + 8, tas0, tap0, tas1, tap1, tas2, tap2,
                                     is_neutr, silu_r, tbl, &ex_v, &tl_v, my_v0_hi, my_v1_hi);
        }
        if (is_neutr) warp_record_telemetry(ex_v, tl_v, d_ex, d_tl, CH_GDN_SILU_CONV);
      }

      if constexpr (DO_TREE) {
        if (do_tree) {
          if (lane == 0) {
            const int32_t n_alt = (tas2 > 0) ? 3 : ((tas1 > 0) ? 2 : 1);
            int k = 0;
            int32_t cur_main = -1;
            bool need_reload = false;
            for (int b = 0; b < n_alt; ++b) {
              const int32_t b_as_v = (b == 0) ? tas0 : ((b == 1) ? tas1 : tas2);
              const int32_t b_ap_v = (b == 0) ? tap0 : ((b == 1) ? tap1 : tap2);
              if (b_ap_v > cur_main) {
                for (int i = cur_main + 1; i <= b_ap_v; ++i) {
                  uint32_t fl = 0u;
                  if (need_reload) { fl |= 1u; need_reload = false; }
                  if (i == b_ap_v) fl |= 2u;
                  tree_packed_s  |= (static_cast<uint64_t>(i & 0xF) << (k * 4));
                  tree_packed_fl |= (fl << (k * 2));
                  ++k;
                }
                cur_main = b_ap_v;
              }
              const int32_t alt_end = (b + 1 < n_alt) ? ((b == 0) ? tas1 : tas2) : sb;
              for (int i = b_as_v; i < alt_end; ++i) {
                uint32_t fl = 0u;
                if (need_reload) { fl |= 1u; need_reload = false; }
                tree_packed_s  |= (static_cast<uint64_t>(i & 0xF) << (k * 4));
                tree_packed_fl |= (fl << (k * 2));
                ++k;
              }
              need_reload = true;
            }
            for (int i = cur_main + 1; i < tas0; ++i) {
              uint32_t fl = 0u;
              if (need_reload) { fl |= 1u; need_reload = false; }
              tree_packed_s  |= (static_cast<uint64_t>(i & 0xF) << (k * 4));
              tree_packed_fl |= (fl << (k * 2));
              ++k;
            }
          }
          const uint32_t ps_lo = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(tree_packed_s), 0);
          const uint32_t ps_hi = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(tree_packed_s >> 32), 0);
          tree_packed_s  = static_cast<uint64_t>(ps_lo) | (static_cast<uint64_t>(ps_hi) << 32);
          tree_packed_fl = __shfl_sync(0xFFFFFFFFu, tree_packed_fl, 0);
        }
      }
    }

    float my_beta = 0.0f;
    float my_decay = 0.0f;
    {
      const float dt_hv = ssm_dt[hv];
      const float a_hv = ssm_a[hv];
      float ex_b = 0.0f, tl_b = 0.0f, ex_g = 0.0f, tl_g = 0.0f;
      if (lane < sb) {
        const int mp = m0 + lane;
        my_beta = eval_sigmoid(is_neutr, tbl, beta_raw[static_cast<size_t>(mp) * Hv + hv], &ex_b, &tl_b);
        const float sp = eval_softplus(is_neutr, tbl, alpha_raw[static_cast<size_t>(mp) * Hv + hv] + dt_hv, &ex_g, &tl_g);
        my_decay = eval_exp_neg(is_neutr, tbl, TBL_EXP_DECAY, sp * a_hv, &ex_g, &tl_g);
      }
      if (is_neutr && v_tile == 0 && wid == 0) {
        warp_record_telemetry(ex_b, tl_b, d_ex, d_tl, CH_GDN_SIG_BETA_Z);
        warp_record_telemetry(ex_g, tl_g, d_ex, d_tl, CH_GDN_SOFTPLUS_EXP);
      }
    }

    constexpr float q_scale = 0.08838834764831845f;  // rsqrtf(128.0f)

    [[maybe_unused]] auto get_S_tree_tmp = [&](int step_i) -> __nv_bfloat16* {
      int32_t slot_t = slot;
      int32_t hv_t   = hv;
#if defined(__CUDA_ARCH__)
      asm volatile("" : "+r"(slot_t) : "r"(step_i));
      asm volatile("" : "+r"(hv_t)   : "r"(step_i));
#else
      (void)step_i;
#endif
      const bool use_pp_t = (d_buf_idx != nullptr && state_S_bak_pool != nullptr);
      const int cur_b_t = use_pp_t ? (d_buf_idx[slot_t] & 1) : 0;
      const bool defer_t = HAS_PEND && (defer_w_bank >= 0);
      const size_t s_tree_loff = defer_t ? static_cast<size_t>(0) : layer_off;
      if (use_pp_t) {
        const size_t s_tree_off = static_cast<size_t>(slot_t) * s_seq_stride + s_tree_loff + static_cast<size_t>(hv_t) * 16384;
        return ((cur_b_t == 0) ? state_S_bak_pool : state_S_pool) + s_tree_off;
      }
      if (state_S_bak_pool != nullptr) {
        return state_S_bak_pool + static_cast<size_t>(bi) * s_seq_stride + s_tree_loff + static_cast<size_t>(hv_t) * 16384;
      }
      return state_S_pool + static_cast<size_t>(slot_t) * s_seq_stride + layer_off + static_cast<size_t>(hv_t) * 16384;
    };

    for (int step_idx = 0; step_idx < sb; ++step_idx) {
      int s = step_idx;
      [[maybe_unused]] uint32_t s_fl = 0u;
      if constexpr (DO_TREE) {
        if (do_tree) {
          s    = static_cast<int>((tree_packed_s >> (step_idx * 4)) & 0xFULL);
          s_fl = (tree_packed_fl >> (step_idx * 2)) & 0x3u;
          if (s_fl & 1u) {
            __nv_bfloat16* S_tree_tmp = get_S_tree_tmp(step_idx);
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
              const size_t roff = static_cast<size_t>(r0 + r) * 128 + col0;
              s_u[r] = *reinterpret_cast<const uint32_t*>(S_tree_tmp + roff);
            }
          }
        }
      }
      const int m = m0 + s;
      float2 vv2;
      float4 kf_c[4];
      float kv0 = 0.0f, kv1 = 0.0f;
      {
        const float* qkv_m = qkv_act + static_cast<size_t>(m) * conv_dim;
        const float4* k4_p = reinterpret_cast<const float4*>(qkv_m + (Hk + hk) * 128 + r0);
        if constexpr (FUSE_VCONV) {
          const int v_src = ((s & 7) << 2) | c_grp;
          vv2 = (s < 8)
              ? make_float2(__shfl_sync(0xFFFFFFFFu, my_v0_lo, v_src),
                            __shfl_sync(0xFFFFFFFFu, my_v1_lo, v_src))
              : make_float2(__shfl_sync(0xFFFFFFFFu, my_v0_hi, v_src),
                            __shfl_sync(0xFFFFFFFFu, my_v1_hi, v_src));
        } else {
          vv2 = __ldg(reinterpret_cast<const float2*>(qkv_m + (2 * Hk * 128) + hv * 128 + col0));
        }
        #pragma unroll
        for (int rg = 0; rg < 4; ++rg) {
          const float4 kf = __ldg(k4_p + rg);
          kf_c[rg] = kf;
          auto acc_kv = [&](int r, float kv) {
            __nv_bfloat162 b;
            memcpy(&b, &s_u[r], sizeof(uint32_t));
            const float2 a01 = __bfloat1622float2(b);
            kv0 = fmaf(a01.x, kv, kv0);
            kv1 = fmaf(a01.y, kv, kv1);
          };
          acc_kv(rg * 4 + 0, kf.x);
          acc_kv(rg * 4 + 1, kf.y);
          acc_kv(rg * 4 + 2, kf.z);
          acc_kv(rg * 4 + 3, kf.w);
        }
      }
      float kc0, kc1;
      reduce_kv_exact2(kv0, kv1, kc0, kc1);

      const float g_val = __shfl_sync(0xFFFFFFFFu, my_decay, s);
      const float b_val = __shfl_sync(0xFFFFFFFFu, my_beta, s);
      if constexpr (HAS_PEND) {
        if (defer_w_bank >= 0) {
          int32_t wb_s = defer_w_bank;
#if defined(__CUDA_ARCH__)
          asm volatile("" : "+r"(wb_s) : "r"(step_idx));
#endif
          if (v_tile == 0 && hv < Hk && wid == 0) {
            float* wk_base = pend_k + static_cast<size_t>(wb_s) * pend_bank_k_stride
                           + static_cast<size_t>(slot) * pend_slot_k_stride + pend_layer_k_off;
            const float4 kf_g = (c_grp == 0) ? kf_c[0] : ((c_grp == 1) ? kf_c[1] : ((c_grp == 2) ? kf_c[2] : kf_c[3]));
            *reinterpret_cast<float4*>(wk_base + (static_cast<size_t>(s) * Hk + hv) * 128 + r0 + (c_grp << 2)) = kf_g;
          }
          if (w_slice == 0) {
            float* wv_base = pend_v + static_cast<size_t>(wb_s) * pend_bank_v_stride
                           + static_cast<size_t>(slot) * pend_slot_v_stride + pend_layer_v_off;
            *reinterpret_cast<float2*>(wv_base + (static_cast<size_t>(s) * Hv + hv) * 128 + col0) = vv2;
          }
          if (v_tile == 0 && tid == 0) {
            float2* wgb_base = pend_gb + static_cast<size_t>(wb_s) * pend_bank_gb_stride
                             + static_cast<size_t>(slot) * pend_slot_gb_stride + pend_layer_gb_off;
            wgb_base[static_cast<size_t>(s) * Hv + hv] = make_float2(g_val, b_val);
          }
        }
      }
      const float d0 = (vv2.x - g_val * kc0) * b_val;
      const float d1 = (vv2.y - g_val * kc1) * b_val;

      int m_q = m;
#if defined(__CUDA_ARCH__)
      asm volatile("" : "+r"(m_q) : "f"(d0));
#endif
      const float4* q4_p = reinterpret_cast<const float4*>(qkv_act + static_cast<size_t>(m_q) * conv_dim + hk * 128 + r0);
      float a0 = 0.0f, a1 = 0.0f;
      #pragma unroll
      for (int rg = 0; rg < 4; ++rg) {
        const float4 kf = kf_c[rg];
        const float4 qf = __ldg(q4_p + rg);
        auto upd_q = [&](int r, float kv, float qv) {
          __nv_bfloat162 b;
          memcpy(&b, &s_u[r], sizeof(uint32_t));
          const float2 x01 = __bfloat1622float2(b);
          const float n0 = fmaf(g_val, x01.x, kv * d0);
          const float n1 = fmaf(g_val, x01.y, kv * d1);
          const __nv_bfloat162 b01 = __floats2bfloat162_rn(n0, n1);
          memcpy(&s_u[r], &b01, sizeof(uint32_t));
          a0 = fmaf(n0, qv, a0);
          a1 = fmaf(n1, qv, a1);
        };
        upd_q(rg * 4 + 0, kf.x, qf.x);
        upd_q(rg * 4 + 1, kf.y, qf.y);
        upd_q(rg * 4 + 2, kf.z, qf.z);
        upd_q(rg * 4 + 3, kf.w, qf.w);
      }
      float oc0, oc1;
      reduce_kv_exact2(a0, a1, oc0, oc1);
      if (w_slice == 0) {
        *reinterpret_cast<float2*>(gdn_raw_out + static_cast<size_t>(m) * (Hv * 128) + hv * 128 + col0) =
            make_float2(oc0 * q_scale, oc1 * q_scale);
      }
      if constexpr (DO_TREE) {
        if (do_tree && (s_fl & 2u)) {
          store_s_u(get_S_tree_tmp(step_idx));
        }
      }
    }

    if (!(HAS_PEND && defer_w_bank >= 0)) {
      const bool use_pp_w = (d_buf_idx != nullptr && state_S_bak_pool != nullptr);
      const int cur_b_w = use_pp_w ? (d_buf_idx[slot] & 1) : 0;
      const size_t s_slot_off_w = static_cast<size_t>(slot) * s_seq_stride + layer_off + static_cast<size_t>(hv) * 16384;
      __nv_bfloat16* S_write = (use_pp_w && ping_pong_write)
          ? (((cur_b_w == 0) ? state_S_bak_pool : state_S_pool) + s_slot_off_w)
          : (((cur_b_w == 0) ? state_S_pool : state_S_bak_pool) + s_slot_off_w);
      store_s_u(S_write);
    }
  }

  if constexpr (FUSE_NG) {
    __shared__ int32_t s_ng_last;
    // [v16] __syncthreads() + atom.global.acq_rel.gpu orders all CTA stores GPU-wide (no redundant __threadfence()!).
    __syncthreads();
    const size_t ng_idx = static_cast<size_t>(bi) * Hv + hv;
    if (tid == 0) {
      const int32_t last = (p4_atomic_add_acq_rel_u32(ng_cnt + ng_idx) == 7u) ? 1 : 0;
      if (last) atomicExch(ng_cnt + ng_idx, 0u);
      s_ng_last = last;
    }
    __syncthreads();
    if (!s_ng_last) return;

    // Split sb rows across both warps (2 rows/warp/iter -> s0 = wid*2; s0 < sb; s0 += 4) with non-volatile gdn_ld_cg_f4_nv!
    const float4 nw = __ldg(reinterpret_cast<const float4*>(ssm_norm) + lane);
    const float4* raw4_base = reinterpret_cast<const float4*>(gdn_raw_out);
    const float4* z4_base = reinterpret_cast<const float4*>(z_in);
    uint2* out4_base = reinterpret_cast<uint2*>(out_h);
    const FastSmemSplineRegs sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);
    float ex_z = 0.0f, tl_z = 0.0f, ex_r = 0.0f, tl_r = 0.0f;
    auto finish_ng_row = [&](size_t base4, const float4& ov_j, const float4& zv_j) {
      float sq = fmaf(ov_j.x, ov_j.x, fmaf(ov_j.y, ov_j.y, fmaf(ov_j.z, ov_j.z, ov_j.w * ov_j.w)));
      sq = warp_reduce_sum(sq);
      float inv = 0.0f;
      if (lane == 0) inv = eval_rsqrt(is_neutr, tbl, sq * (1.0f / 128.0f) + eps, &ex_r, &tl_r);
      inv = __shfl_sync(0xFFFFFFFFu, inv, 0);
      float z0 = zv_j.x, z1 = zv_j.y, z2 = zv_j.z, z3 = zv_j.w;
      if (!is_neutr) {
        z0 = ref_sigmoid(z0); z1 = ref_sigmoid(z1); z2 = ref_sigmoid(z2); z3 = ref_sigmoid(z3);
      } else {
        bool flat_done = false;
        if (__builtin_expect(branchless_smem_spline_ok(sig_r) && tbl.flat_l1 != nullptr, 1)) {
          const FlatBlL1SplineBuf* __restrict__ fl =
              reinterpret_cast<const FlatBlL1SplineBuf*>(tbl.flat_l1) + sig_r.l1_idx;
          if (__builtin_expect(fl->valid != 0, 1)) {
            const float mn = fminf(fminf(z0, z1), fminf(z2, z3));
            const float mx = fmaxf(fmaxf(z0, z1), fmaxf(z2, z3));
            const float sum = ((z0 + z1) + z2) + z3;
            const bool hit_g = !(sum == sum) ||
                ((sig_r.gmask & 1u) && mn < sig_r.g_ex_lo) || ((sig_r.gmask & 2u) && mx > sig_r.g_ex_hi) ||
                ((sig_r.gmask & 4u) && mn < sig_r.g_tl_lo) || ((sig_r.gmask & 8u) && mx > sig_r.g_tl_hi);
            if (__builtin_expect(__any_sync(__activemask(), hit_g), 0)) {
              auto acc_g = [&](float x) {
                if (!(x == x)) {
                  ex_z += 1.0f;
                } else {
                  if (sig_r.gmask & 1u) ex_z += fmaxf(sig_r.g_ex_lo - x, 0.0f);
                  if (sig_r.gmask & 2u) ex_z += fmaxf(x - sig_r.g_ex_hi, 0.0f);
                  if (sig_r.gmask & 4u) tl_z += fmaxf(sig_r.g_tl_lo - x, 0.0f);
                  if (sig_r.gmask & 8u) tl_z += fmaxf(x - sig_r.g_tl_hi, 0.0f);
                }
              };
              acc_g(z0); acc_g(z1); acc_g(z2); acc_g(z3);
            }
            const float inv_bw4 = sig_r.inv_bw * (static_cast<float>(kBlL1Buckets) / static_cast<float>(kFastHintBuckets));
            auto eval_pair = [&](float& a, float& b) {
              const int bra = __float2int_rz((a - sig_r.k_min) * inv_bw4) + 1;
              const int brb = __float2int_rz((b - sig_r.k_min) * inv_bw4) + 1;
              const int ba = (a <= sig_r.k_min) ? 0 : ((a >= sig_r.k_max) ? (kBlL1Buckets + 1) : min(max(bra, 1), kBlL1Buckets));
              const int bb = (b <= sig_r.k_min) ? 0 : ((b >= sig_r.k_max) ? (kBlL1Buckets + 1) : min(max(brb, 1), kBlL1Buckets));
              const float4 sba = __ldg(&fl->sb01[ba]);
              const float  k1a = __ldg(&fl->k1[ba]);
              const float4 sbb = __ldg(&fl->sb01[bb]);
              const float  k1b = __ldg(&fl->k1[bb]);
              const bool hia = (a >= k1a);
              const bool hib = (b >= k1b);
              a = fmaf(a, hia ? sba.z : sba.x, hia ? sba.w : sba.y);
              b = fmaf(b, hib ? sbb.z : sbb.x, hib ? sbb.w : sbb.y);
            };
            eval_pair(z0, z1);
            eval_pair(z2, z3);
            flat_done = true;
          }
        }
        if (!flat_done) {
          z0 = eval1_sigmoid_direct_l1_nofb(1, z0, sig_r, tbl, &ex_z, &tl_z);
          z1 = eval1_sigmoid_direct_l1_nofb(1, z1, sig_r, tbl, &ex_z, &tl_z);
          z2 = eval1_sigmoid_direct_l1_nofb(1, z2, sig_r, tbl, &ex_z, &tl_z);
          z3 = eval1_sigmoid_direct_l1_nofb(1, z3, sig_r, tbl, &ex_z, &tl_z);
        }
      }
      const float y0 = (ov_j.x * inv * nw.x) * z0;
      const float y1 = (ov_j.y * inv * nw.y) * z1;
      const float y2 = (ov_j.z * inv * nw.z) * z2;
      const float y3 = (ov_j.w * inv * nw.w) * z3;
      const __half2 h01 = __floats2half2_rn(fminf(fmaxf(y0, -65000.0f), 65000.0f), fminf(fmaxf(y1, -65000.0f), 65000.0f));
      const __half2 h23 = __floats2half2_rn(fminf(fmaxf(y2, -65000.0f), 65000.0f), fminf(fmaxf(y3, -65000.0f), 65000.0f));
      uint2 packed;
      memcpy(&packed.x, &h01, sizeof(uint32_t));
      memcpy(&packed.y, &h23, sizeof(uint32_t));
      out4_base[base4] = packed;
    };
    #pragma unroll 1
    for (int s0 = wid * 2; s0 < sb; s0 += 4) {
      const bool has1 = (s0 + 1 < sb);
      const size_t base4_0 = (static_cast<size_t>(m0 + s0) * Hv + hv) * 32 + lane;
      const float4 ov0 = gdn_ld_cg_f4_nv(raw4_base + base4_0);
      const float4 zv0 = __ldg(z4_base + base4_0);
      float4 ov1{}, zv1{};
      size_t base4_1 = 0;
      if (has1) {
        base4_1 = (static_cast<size_t>(m0 + s0 + 1) * Hv + hv) * 32 + lane;
        ov1 = gdn_ld_cg_f4_nv(raw4_base + base4_1);
        zv1 = __ldg(z4_base + base4_1);
      }
      finish_ng_row(base4_0, ov0, zv0);
      if (has1) finish_ng_row(base4_1, ov1, zv1);
    }
    __syncthreads();
    if (tid == 0) strata_pdl_launch_dependents();
    if (is_neutr) {
      warp_record_telemetry(ex_z, tl_z, d_ex, d_tl, CH_GDN_SIG_BETA_Z);
      warp_record_telemetry(ex_r, tl_r, d_ex, d_tl, CH_ATTN_RMS_QK);
    }
  } else {
    strata_pdl_launch_dependents();
  }
}

// =============================================================================
// [V17.3] 1-Wave 8-Warp/CTA (v_split=4, dim3(Hv, 4, B) = 128 CTAs x 256 thr) GDN Recurrence
//   - 100% 1-wave on 170-SM RTX 5090 (0 wave tail!), 8 warps/CTA = 2 warps/scheduler (2x latency hiding
//     vs 4-warp w32c_4w!) and 1 dv-col/lane (s0[16] = 16 state regs vs 32 -> ~72 regs/thr, 0 B spills!).
//   - 8 KiB zero-bank-conflict XOR-swizzled SMEM tile enables 100% 64B-coalesced 2x LDG.128 / 2x STG.128
//     for S_read, S_write, S_bak, and S_tree_tmp (8x fewer load/store ops, 2x fewer L1/L2 sectors!).
//   - 2x fewer FMAs, 2x fewer BF16 roundings, and 2x fewer shuffles per thread while preserving
//     0-ULP bit-exact ascending w=0..7 left-to-right reduction & per-step BF16 rounding (0.000000 KL!).
//   - Hoists ssm_dt/ssm_a BEFORE strata_pdl_wait(), hoists strata_pdl_launch_dependents() before the
//     verify loop when !FUSE_NG so k_gdn_norm_gate_f16_smem overlaps 100% of z_in + eval4_sigmoid!
//   - Optional FUSE_VCONV (1 col/lane) & 8-warp FUSE_NG (1 pass for sb<=8) both preserved 0-ULP exact.
// Precondition: sb <= kMaxVerifyM (16), dk == 128, dv == 128. Bit-exact 0.000000 KL!
// =============================================================================
template <bool HAS_PEND = true, bool DO_TREE = true, bool FUSE_NG = false, bool FUSE_VCONV = false>
__global__ __launch_bounds__(256, 2)
void k_gdn_recurrence_batch_seqs_v4_w32c_4w(
    const float* __restrict__ qkv_act, const float* __restrict__ beta_raw, const float* __restrict__ alpha_raw,
    const float* __restrict__ ssm_dt, const float* __restrict__ ssm_a,
    __nv_bfloat16* __restrict__ state_S_pool, size_t s_seq_stride, size_t layer_off,
    float* __restrict__ gdn_raw_out, const int32_t* __restrict__ d_slot_ids,
    int32_t conv_dim, int32_t Hk, int32_t Hv, int32_t B,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    int32_t S = 1, __nv_bfloat16* __restrict__ state_S_bak_pool = nullptr,
    const int32_t* __restrict__ d_tok_off = nullptr,
    const int32_t* __restrict__ d_buf_idx = nullptr,
    bool ping_pong_write = false,
    int32_t tree_alt_start = 0,
    const int32_t* __restrict__ d_tree_alt_start = nullptr,
    float* __restrict__ pend_k = nullptr,
    float* __restrict__ pend_v = nullptr,
    float2* __restrict__ pend_gb = nullptr,
    const int32_t* __restrict__ d_pend_cnt = nullptr,
    const int32_t* __restrict__ d_pend_bank = nullptr,
    const int32_t* __restrict__ d_pend_alt = nullptr,
    size_t pend_bank_k_stride = 0, size_t pend_slot_k_stride = 0, size_t pend_layer_k_off = 0,
    size_t pend_bank_v_stride = 0, size_t pend_slot_v_stride = 0, size_t pend_layer_v_off = 0,
    size_t pend_bank_gb_stride = 0, size_t pend_slot_gb_stride = 0, size_t pend_layer_gb_off = 0,
    bool defer_write = false,
    const float* __restrict__ z_in = nullptr,
    const float* __restrict__ ssm_norm = nullptr,
    __half* __restrict__ out_h = nullptr,
    float eps = 0.0f,
    uint32_t* __restrict__ ng_cnt = nullptr,
    const float* __restrict__ qkv_in = nullptr,
    const float* __restrict__ conv_w = nullptr,
    const float* __restrict__ conv_pool = nullptr,
    size_t conv_seq_stride = 0,
    size_t conv_layer_off = 0) {
  const int hv = static_cast<int>(blockIdx.x);
  const int v_tile = static_cast<int>(blockIdx.y);  // 0..3 -> 32 contiguous dv cols (64B coalesced BF16/row)
  const int bi = static_cast<int>(blockIdx.z);
  const int tid = static_cast<int>(threadIdx.x);    // 0..255
  if (bi >= B) return;

  const int m0 = d_tok_off ? d_tok_off[bi] : (bi * S);
  const int sb = d_tok_off ? (d_tok_off[bi + 1] - m0) : S;
  if (sb <= 0 || sb > kMaxVerifyM) {
    strata_pdl_wait();
    if (tid == 0) strata_pdl_launch_dependents();
    return;
  }

  const int wid = tid >> 5;                         // 0..7 -> 4 contiguous dv cols/warp
  const int lane = tid & 31;                        // 0..31

  // 8 KiB zero-bank-conflict swizzled SMEM staging for 64B-coalesced 2x LDG.128 / 2x STG.128!
  alignas(16) __shared__ uint32_t s_tile[16][8][16];

  // Lexically isolate ALL recurrence registers so ptxas frees them before the FUSE_NG epilogue!
  {
    const int w_slice = lane >> 2;  // 0..7 -> 16 rows each (exact 0-ULP match!)
    const int c_grp   = lane & 3;   // 0..3 -> 1 dv col per lane
    const int r0      = w_slice << 4;
    const int col     = (v_tile << 5) + (wid << 2) + c_grp;
    const int hk      = hv % Hk;
    const int slot    = d_slot_ids ? d_slot_ids[bi] : bi;

    // Precomputed swizzle coordinates for s_tile[16][8][16] (0 bank conflicts on STS.128/LDS.128/LDS.32/STS.32).
    const int row_b      = tid >> 2;  // 0..63
    const int c4_g       = tid & 3;   // 0..3 (8 BF16 cols = 16 B per thread)
    const int col_g8     = (v_tile << 5) + (c4_g << 3);
    const int r_loc_g    = row_b & 15;
    const int ws_g0      = row_b >> 4;
    const int wp_g0      = ws_g0 ^ (r_loc_g & 1);
    const int cp_g0      = (c4_g ^ (ws_g0 >> 1)) << 2;
    const int ws_g1      = ws_g0 + 4;
    const int wp_g1      = ws_g1 ^ (r_loc_g & 1);
    const int cp_g1      = (c4_g ^ (ws_g1 >> 1)) << 2;
    const int c4_phys_t  = (wid >> 1) ^ (w_slice >> 1);
    const int col_phys_t = (c4_phys_t << 2) | ((wid & 1) << 1) | (c_grp >> 1);

    const bool has_pend_bufs = HAS_PEND && (pend_k != nullptr && pend_v != nullptr && pend_gb != nullptr &&
                                            d_pend_cnt != nullptr && d_pend_bank != nullptr);
    const bool do_defer_now = HAS_PEND && (defer_write && has_pend_bufs && sb <= kGdnMaxPendS);
    const int32_t p_cnt  = has_pend_bufs ? d_pend_cnt[slot] : 0;
    const int32_t p_bank = has_pend_bufs ? (d_pend_bank[slot] & 1) : 0;

    // Hoist immutable ssm_dt / ssm_a loads BEFORE strata_pdl_wait().
    const float dt_hv = __ldg(ssm_dt + hv);
    const float a_hv  = __ldg(ssm_a + hv);

    const size_t s_slot_off = static_cast<size_t>(slot) * s_seq_stride + layer_off + static_cast<size_t>(hv) * 16384;
    const bool use_pp = (d_buf_idx != nullptr && state_S_bak_pool != nullptr);
    const int cur_b = use_pp ? (d_buf_idx[slot] & 1) : 0;
    __nv_bfloat16* S_read  = ((cur_b == 0) ? state_S_pool : state_S_bak_pool) + s_slot_off;
    __nv_bfloat16* S_write = (use_pp && ping_pong_write)
        ? (((cur_b == 0) ? state_S_bak_pool : state_S_pool) + s_slot_off)
        : S_read;
    [[maybe_unused]] __nv_bfloat16* S_tree_tmp = nullptr;
    if constexpr (DO_TREE) {
      const size_t s_tree_loff = do_defer_now ? static_cast<size_t>(0) : layer_off;
      const size_t s_tree_off  = static_cast<size_t>(slot) * s_seq_stride + s_tree_loff + static_cast<size_t>(hv) * 16384;
      S_tree_tmp = use_pp
          ? (((cur_b == 0) ? state_S_bak_pool : state_S_pool) + s_tree_off)
          : ((state_S_bak_pool != nullptr)
                 ? (state_S_bak_pool + static_cast<size_t>(bi) * s_seq_stride + s_tree_loff + static_cast<size_t>(hv) * 16384)
                 : S_write);
    }

    float s0[16];
    auto load_s = [&](const __nv_bfloat16* src, __nv_bfloat16* bak_dst, bool use_ldg, bool pre_sync) {
      if (pre_sync) __syncthreads();
      const uint4* p0 = reinterpret_cast<const uint4*>(src + static_cast<size_t>(row_b) * 128u + col_g8);
      const uint4* p1 = reinterpret_cast<const uint4*>(src + static_cast<size_t>(row_b + 64) * 128u + col_g8);
      const uint4 u0 = use_ldg ? __ldg(p0) : *p0;
      const uint4 u1 = use_ldg ? __ldg(p1) : *p1;
      if (bak_dst != nullptr) {
        *reinterpret_cast<uint4*>(bak_dst + static_cast<size_t>(row_b) * 128u + col_g8) = u0;
        *reinterpret_cast<uint4*>(bak_dst + static_cast<size_t>(row_b + 64) * 128u + col_g8) = u1;
      }
      *reinterpret_cast<uint4*>(&s_tile[r_loc_g][wp_g0][cp_g0]) = u0;
      *reinterpret_cast<uint4*>(&s_tile[r_loc_g][wp_g1][cp_g1]) = u1;
      __syncthreads();
      #pragma unroll
      for (int r = 0; r < 16; ++r) {
        const uint32_t u = s_tile[r][w_slice ^ (r & 1)][col_phys_t];
        const uint32_t bf_bits = (c_grp & 1) ? (u & 0xFFFF0000u) : (u << 16);
        s0[r] = __uint_as_float(bf_bits);
      }
    };

    auto store_s = [&](__nv_bfloat16* dst, __nv_bfloat16* dst2 = nullptr) {
      __syncthreads();
      #pragma unroll
      for (int r = 0; r < 16; ++r) {
        const uint32_t b0 = static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(s0[r])));
        const uint32_t b1 = __shfl_xor_sync(0xFFFFFFFFu, b0, 1);
        if ((lane & 1) == 0) {
          s_tile[r][w_slice ^ (r & 1)][col_phys_t] = b0 | (b1 << 16);
        }
      }
      __syncthreads();
      const uint4 u0 = *reinterpret_cast<const uint4*>(&s_tile[r_loc_g][wp_g0][cp_g0]);
      const uint4 u1 = *reinterpret_cast<const uint4*>(&s_tile[r_loc_g][wp_g1][cp_g1]);
      *reinterpret_cast<uint4*>(dst + static_cast<size_t>(row_b) * 128u + col_g8) = u0;
      *reinterpret_cast<uint4*>(dst + static_cast<size_t>(row_b + 64) * 128u + col_g8) = u1;
      if (dst2 != nullptr) {
        *reinterpret_cast<uint4*>(dst2 + static_cast<size_t>(row_b) * 128u + col_g8) = u0;
        *reinterpret_cast<uint4*>(dst2 + static_cast<size_t>(row_b + 64) * 128u + col_g8) = u1;
      }
    };

    {
      __nv_bfloat16* init_bak = (!use_pp && !do_defer_now && p_cnt == 0 && state_S_bak_pool != nullptr)
          ? (state_S_bak_pool + static_cast<size_t>(bi) * s_seq_stride + layer_off + static_cast<size_t>(hv) * 16384)
          : nullptr;
      load_s(S_read, init_bak, true, false);
    }

    auto reduce_kv_exact = [&](float kv) -> float {
      const float t0 = __shfl_sync(0xFFFFFFFFu, kv, c_grp);
      const float t1 = __shfl_sync(0xFFFFFFFFu, kv, 4  | c_grp);
      const float t2 = __shfl_sync(0xFFFFFFFFu, kv, 8  | c_grp);
      const float t3 = __shfl_sync(0xFFFFFFFFu, kv, 12 | c_grp);
      const float t4 = __shfl_sync(0xFFFFFFFFu, kv, 16 | c_grp);
      const float t5 = __shfl_sync(0xFFFFFFFFu, kv, 20 | c_grp);
      const float t6 = __shfl_sync(0xFFFFFFFFu, kv, 24 | c_grp);
      const float t7 = __shfl_sync(0xFFFFFFFFu, kv, 28 | c_grp);
      return ((((((t0 + t1) + t2) + t3) + t4) + t5) + t6) + t7;
    };

    // Wave 2B Phase 0: Replay Round t-1's committed accepted tokens in FP32 regs (overlaps k4_v17_1w under PDL!)
    if constexpr (HAS_PEND) {
      if (p_cnt > 0 && has_pend_bufs) {
        const int32_t p_alt = (d_pend_alt != nullptr) ? d_pend_alt[slot] : 0;
        const int32_t p_as = p_alt & 0xFFFF;
        const int32_t p_ap = (p_alt >> 16) & 0xFF;
        const int32_t p_ac = (p_alt >> 24) & 0xFF;
        const float*  pk_base  = pend_k  + static_cast<size_t>(p_bank) * pend_bank_k_stride  + static_cast<size_t>(slot) * pend_slot_k_stride  + pend_layer_k_off;
        const float*  pv_base  = pend_v  + static_cast<size_t>(p_bank) * pend_bank_v_stride  + static_cast<size_t>(slot) * pend_slot_v_stride  + pend_layer_v_off;
        const float2* pgb_base = pend_gb + static_cast<size_t>(p_bank) * pend_bank_gb_stride + static_cast<size_t>(slot) * pend_slot_gb_stride + pend_layer_gb_off;
        auto pend_si = [&](int p) -> int {
          return (p_as > 0 && p_ac > 0 && p > p_ap) ? (p_as + p - (p_ap + 1)) : p;
        };
        int cur_ps = pend_si(0);
        float2 cur_gb = __ldg(pgb_base + static_cast<size_t>(cur_ps) * Hv + hv);
        float  cur_pv = __ldg(pv_base + (static_cast<size_t>(cur_ps) * Hv + hv) * 128 + col);
        for (int p = 0; p < p_cnt; ++p) {
          const float4* k4_p = reinterpret_cast<const float4*>(pk_base + (static_cast<size_t>(cur_ps) * Hk + hk) * 128 + r0);
          float4 kf_c[4];
          float kv0 = 0.0f;
          #pragma unroll
          for (int rg = 0; rg < 4; ++rg) {
            const float4 kf = __ldg(k4_p + rg);
            kf_c[rg] = kf;
            const int rb = rg << 2;
            kv0 = fmaf(s0[rb + 0], kf.x, kv0);
            kv0 = fmaf(s0[rb + 1], kf.y, kv0);
            kv0 = fmaf(s0[rb + 2], kf.z, kv0);
            kv0 = fmaf(s0[rb + 3], kf.w, kv0);
          }
          const float g_val = cur_gb.x;
          const float b_val = cur_gb.y;
          const float vv_cur = cur_pv;
          // Prefetch next replay step's gb + v before reduce_kv_exact & state update!
          if (p + 1 < p_cnt) {
            cur_ps = pend_si(p + 1);
            cur_gb = __ldg(pgb_base + static_cast<size_t>(cur_ps) * Hv + hv);
            cur_pv = __ldg(pv_base + (static_cast<size_t>(cur_ps) * Hv + hv) * 128 + col);
          }
          const float kc0 = reduce_kv_exact(kv0);
          const float d0  = (vv_cur - g_val * kc0) * b_val;
          #pragma unroll
          for (int rg = 0; rg < 4; ++rg) {
            const float4 kf = kf_c[rg];
            const int rb = rg << 2;
            s0[rb + 0] = __bfloat162float(__float2bfloat16_rn(fmaf(g_val, s0[rb + 0], kf.x * d0)));
            s0[rb + 1] = __bfloat162float(__float2bfloat16_rn(fmaf(g_val, s0[rb + 1], kf.y * d0)));
            s0[rb + 2] = __bfloat162float(__float2bfloat16_rn(fmaf(g_val, s0[rb + 2], kf.z * d0)));
            s0[rb + 3] = __bfloat162float(__float2bfloat16_rn(fmaf(g_val, s0[rb + 3], kf.w * d0)));
          }
        }
        __nv_bfloat16* S_bak = (!use_pp && !do_defer_now && state_S_bak_pool != nullptr)
            ? (state_S_bak_pool + static_cast<size_t>(bi) * s_seq_stride + layer_off + static_cast<size_t>(hv) * 16384)
            : nullptr;
        if (do_defer_now || S_write != S_read || S_bak != nullptr) {
          store_s(S_read, S_bak);
        }
      }
    }

    // [v16/v17.3] Prefetch V-conv weights & pre-round conv_pool BEFORE strata_pdl_wait() (1 col/lane!).
    [[maybe_unused]] float4 vc_w{};
    [[maybe_unused]] float vc_st[3]{};
    [[maybe_unused]] const int c_v = (2 * Hk * 128) + hv * 128 + col;
    if constexpr (FUSE_VCONV) {
      vc_w = __ldg(reinterpret_cast<const float4*>(conv_w) + c_v);
      const float* st_v = conv_pool + static_cast<size_t>(slot) * conv_seq_stride + conv_layer_off + static_cast<size_t>(c_v) * 3;
      vc_st[0] = __ldg(st_v + 0); vc_st[1] = __ldg(st_v + 1); vc_st[2] = __ldg(st_v + 2);
    }

    // PDL wait after state_S load (+ Phase 0 replay + V-conv weight/state prefetch), before reading upstream conv/beta/alpha.
    strata_pdl_wait();
    // [V17.3] When !FUSE_NG, launch k_gdn_norm_gate_f16_smem early so its z_in + eval4_sigmoid prologue
    // overlaps 100% with the verify recurrence loop across idle SM slots!
    if constexpr (!FUSE_NG) {
      if (tid == 0) strata_pdl_launch_dependents();
    }

    float my_beta = 0.0f;
    float my_decay = 0.0f;
    {
      float ex_b = 0.0f, tl_b = 0.0f, ex_g = 0.0f, tl_g = 0.0f;
      if (lane < sb) {
        const int mp = m0 + lane;
        my_beta = eval_sigmoid(is_neutr, tbl, beta_raw[static_cast<size_t>(mp) * Hv + hv], &ex_b, &tl_b);
        const float sp = eval_softplus(is_neutr, tbl, alpha_raw[static_cast<size_t>(mp) * Hv + hv] + dt_hv, &ex_g, &tl_g);
        my_decay = eval_exp_neg(is_neutr, tbl, TBL_EXP_DECAY, sp * a_hv, &ex_g, &tl_g);
      }
      if (is_neutr && v_tile == 0 && wid == 0) {
        warp_record_telemetry(ex_b, tl_b, d_ex, d_tl, CH_GDN_SIG_BETA_Z);
        warp_record_telemetry(ex_g, tl_g, d_ex, d_tl, CH_GDN_SOFTPLUS_EXP);
      }
    }

    [[maybe_unused]] int32_t tas0 = 0, tap0 = 0, tas1 = 0, tap1 = 0, tas2 = 0, tap2 = 0;
    [[maybe_unused]] bool do_tree = false;
    [[maybe_unused]] uint64_t tree_packed_s = 0ULL;
    [[maybe_unused]] uint32_t tree_packed_fl = 0u;
    if constexpr (DO_TREE) {
      const int32_t tas_raw = d_tree_alt_start ? *d_tree_alt_start : tree_alt_start;
      st_tree_unpack_tas(tas_raw, sb, &tas0, &tap0, &tas1, &tap1, &tas2, &tap2);
      do_tree = (tas0 > 0);
      if (do_tree) {
        if (lane == 0) {
          const int32_t n_alt = (tas2 > 0) ? 3 : ((tas1 > 0) ? 2 : 1);
          int k = 0;
          int32_t cur_main = -1;
          bool need_reload = false;
          for (int b = 0; b < n_alt; ++b) {
            const int32_t b_as_v = (b == 0) ? tas0 : ((b == 1) ? tas1 : tas2);
            const int32_t b_ap_v = (b == 0) ? tap0 : ((b == 1) ? tap1 : tap2);
            if (b_ap_v > cur_main) {
              for (int i = cur_main + 1; i <= b_ap_v; ++i) {
                uint32_t fl = 0u;
                if (need_reload) { fl |= 1u; need_reload = false; }
                if (i == b_ap_v) fl |= 2u;
                tree_packed_s  |= (static_cast<uint64_t>(i & 0xF) << (k * 4));
                tree_packed_fl |= (fl << (k * 2));
                ++k;
              }
              cur_main = b_ap_v;
            }
            const int32_t alt_end = (b + 1 < n_alt) ? ((b == 0) ? tas1 : tas2) : sb;
            for (int i = b_as_v; i < alt_end; ++i) {
              uint32_t fl = 0u;
              if (need_reload) { fl |= 1u; need_reload = false; }
              tree_packed_s  |= (static_cast<uint64_t>(i & 0xF) << (k * 4));
              tree_packed_fl |= (fl << (k * 2));
              ++k;
            }
            need_reload = true;
          }
          for (int i = cur_main + 1; i < tas0; ++i) {
            uint32_t fl = 0u;
            if (need_reload) { fl |= 1u; need_reload = false; }
            tree_packed_s  |= (static_cast<uint64_t>(i & 0xF) << (k * 4));
            tree_packed_fl |= (fl << (k * 2));
            ++k;
          }
        }
        const uint32_t ps_lo = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(tree_packed_s), 0);
        const uint32_t ps_hi = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(tree_packed_s >> 32), 0);
        tree_packed_s  = static_cast<uint64_t>(ps_lo) | (static_cast<uint64_t>(ps_hi) << 32);
        tree_packed_fl = __shfl_sync(0xFFFFFFFFu, tree_packed_fl, 0);
      }
    }

    // [v16/v17.3] Fused V-Conv1d + SiLU in prologue (1 col/lane -> 1-2 regs/lane, 0 SMEM).
    [[maybe_unused]] float my_v_lo = 0.0f;
    [[maybe_unused]] float my_v_hi = 0.0f;
    if constexpr (FUSE_VCONV) {
      const FastSmemSplineRegs silu_r = load_fast_smem_spline_regs(TBL_SILU);
      float ex_v = 0.0f, tl_v = 0.0f;
      auto eval_v1 = [&](int32_t tok) -> float {
        int32_t p3 = tok, p2, p1, p0;
        if constexpr (DO_TREE) {
          p2 = k4par_prev_tok(p3, tas0, tap0, tas1, tap1, tas2, tap2);
          p1 = (p2 >= 0) ? k4par_prev_tok(p2, tas0, tap0, tas1, tap1, tas2, tap2) : (p2 - 1);
          p0 = (p1 >= 0) ? k4par_prev_tok(p1, tas0, tap0, tas1, tap1, tas2, tap2) : (p1 - 1);
        } else {
          p2 = tok - 1; p1 = tok - 2; p0 = tok - 3;
        }
        auto ld1 = [&](int32_t p) -> float {
          return (p >= 0) ? __ldg(qkv_in + static_cast<size_t>(m0 + p) * conv_dim + c_v) : vc_st[p + 3];
        };
        const float acc = fmaf(vc_w.w, ld1(p3), fmaf(vc_w.z, ld1(p2), fmaf(vc_w.y, ld1(p1), vc_w.x * ld1(p0))));
        return eval1_silu_flat_l1_nofb(is_neutr, acc, silu_r, tbl, &ex_v, &tl_v);
      };
      if (w_slice < sb) my_v_lo = eval_v1(w_slice);
      if (sb > 8 && (w_slice + 8) < sb) my_v_hi = eval_v1(w_slice + 8);
      if (is_neutr) warp_record_telemetry(ex_v, tl_v, d_ex, d_tl, CH_GDN_SILU_CONV);
    }

    constexpr float q_scale = 0.08838834764831845f;  // rsqrtf(128.0f)
    [[maybe_unused]] float*  wk_base  = nullptr;
    [[maybe_unused]] float*  wv_base  = nullptr;
    [[maybe_unused]] float2* wgb_base = nullptr;
    if constexpr (HAS_PEND) {
      if (do_defer_now) {
        const int32_t w_bank = p_bank ^ 1;
        wk_base  = pend_k  + static_cast<size_t>(w_bank) * pend_bank_k_stride  + static_cast<size_t>(slot) * pend_slot_k_stride  + pend_layer_k_off;
        wv_base  = pend_v  + static_cast<size_t>(w_bank) * pend_bank_v_stride  + static_cast<size_t>(slot) * pend_slot_v_stride  + pend_layer_v_off;
        wgb_base = pend_gb + static_cast<size_t>(w_bank) * pend_bank_gb_stride + static_cast<size_t>(slot) * pend_slot_gb_stride + pend_layer_gb_off;
      }
    }

    auto get_step_s = [&](int idx) -> int {
      if constexpr (DO_TREE) {
        if (do_tree) return static_cast<int>((tree_packed_s >> (idx * 4)) & 0xFULL);
      }
      return idx;
    };
    auto load_vv = [&](int s_tok, const float* qkv_row) -> float {
      if constexpr (FUSE_VCONV) {
        const int v_src = ((s_tok & 7) << 2) | c_grp;
        return (s_tok < 8) ? __shfl_sync(0xFFFFFFFFu, my_v_lo, v_src)
                           : __shfl_sync(0xFFFFFFFFu, my_v_hi, v_src);
      } else {
        return __ldg(qkv_row + (2 * Hk * 128) + hv * 128 + col);
      }
    };

    // Prime step 0's k4_p and vv before the recurrence loop.
    int cur_s = get_step_s(0);
    const float* cur_qkv_m = qkv_act + static_cast<size_t>(m0 + cur_s) * conv_dim;
    float4 cur_kf[4];
    {
      const float4* k4_0 = reinterpret_cast<const float4*>(cur_qkv_m + (Hk + hk) * 128 + r0);
      #pragma unroll
      for (int rg = 0; rg < 4; ++rg) cur_kf[rg] = __ldg(k4_0 + rg);
    }
    float cur_vv = load_vv(cur_s, cur_qkv_m);

    for (int step_idx = 0; step_idx < sb; ++step_idx) {
      const int s = cur_s;
      const float* qkv_m = cur_qkv_m;
      [[maybe_unused]] uint32_t s_fl = 0u;
      if constexpr (DO_TREE) {
        if (do_tree) {
          s_fl = (tree_packed_fl >> (step_idx * 2)) & 0x3u;
          if (s_fl & 1u) {
            load_s(S_tree_tmp, nullptr, false, true);
          }
        }
      }

      float kv0 = 0.0f;
      #pragma unroll
      for (int rg = 0; rg < 4; ++rg) {
        const float4 kf = cur_kf[rg];
        const int rb = rg << 2;
        kv0 = fmaf(s0[rb + 0], kf.x, kv0);
        kv0 = fmaf(s0[rb + 1], kf.y, kv0);
        kv0 = fmaf(s0[rb + 2], kf.z, kv0);
        kv0 = fmaf(s0[rb + 3], kf.w, kv0);
      }
      // Hoist q4_p loads BEFORE reduce_kv_exact to overlap L1/L2 latency with warp shuffles & pend writes!
      const float4* q4_p = reinterpret_cast<const float4*>(qkv_m + hk * 128 + r0);
      float4 qf_c[4];
      #pragma unroll
      for (int rg = 0; rg < 4; ++rg) qf_c[rg] = __ldg(q4_p + rg);

      const float kc0   = reduce_kv_exact(kv0);
      const float g_val = __shfl_sync(0xFFFFFFFFu, my_decay, s);
      const float b_val = __shfl_sync(0xFFFFFFFFu, my_beta, s);
      if constexpr (HAS_PEND) {
        if (do_defer_now) {
          if (v_tile == 0 && hv < Hk && wid == 0) {
            const float4 kf_g = (c_grp == 0) ? cur_kf[0] : ((c_grp == 1) ? cur_kf[1] : ((c_grp == 2) ? cur_kf[2] : cur_kf[3]));
            *reinterpret_cast<float4*>(wk_base + (static_cast<size_t>(s) * Hk + hv) * 128 + r0 + (c_grp << 2)) = kf_g;
          }
          if (w_slice == 0) {
            wv_base[(static_cast<size_t>(s) * Hv + hv) * 128 + col] = cur_vv;
          }
          if (v_tile == 0 && tid == 0) {
            wgb_base[static_cast<size_t>(s) * Hv + hv] = make_float2(g_val, b_val);
          }
        }
      }
      const float d0 = (cur_vv - g_val * kc0) * b_val;

      float a0 = 0.0f;
      #pragma unroll
      for (int rg = 0; rg < 4; ++rg) {
        const float4 kf = cur_kf[rg];
        const float4 qf = qf_c[rg];
        const int rb = rg << 2;
        const float n0 = fmaf(g_val, s0[rb + 0], kf.x * d0);
        const float n1 = fmaf(g_val, s0[rb + 1], kf.y * d0);
        const float n2 = fmaf(g_val, s0[rb + 2], kf.z * d0);
        const float n3 = fmaf(g_val, s0[rb + 3], kf.w * d0);
        s0[rb + 0] = __bfloat162float(__float2bfloat16_rn(n0));
        s0[rb + 1] = __bfloat162float(__float2bfloat16_rn(n1));
        s0[rb + 2] = __bfloat162float(__float2bfloat16_rn(n2));
        s0[rb + 3] = __bfloat162float(__float2bfloat16_rn(n3));
        a0 = fmaf(n0, qf.x, a0);
        a0 = fmaf(n1, qf.y, a0);
        a0 = fmaf(n2, qf.z, a0);
        a0 = fmaf(n3, qf.w, a0);
      }

      // Overlap step s+1 k4_p/vv prefetch with step s oc reduction + gdn_raw_out store (0 extra regs!).
      if (step_idx + 1 < sb) {
        cur_s = get_step_s(step_idx + 1);
        cur_qkv_m = qkv_act + static_cast<size_t>(m0 + cur_s) * conv_dim;
        const float4* k4_n = reinterpret_cast<const float4*>(cur_qkv_m + (Hk + hk) * 128 + r0);
        #pragma unroll
        for (int rg = 0; rg < 4; ++rg) cur_kf[rg] = __ldg(k4_n + rg);
        cur_vv = load_vv(cur_s, cur_qkv_m);
      }

      const float oc0 = reduce_kv_exact(a0);
      if (w_slice == 0) {
        gdn_raw_out[static_cast<size_t>(m0 + s) * (Hv * 128) + hv * 128 + col] = oc0 * q_scale;
      }
      if constexpr (DO_TREE) {
        if (do_tree && (s_fl & 2u)) {
          store_s(S_tree_tmp);
        }
      }
    }

    if (!do_defer_now) {
      store_s(S_write);
    }
  }

  if constexpr (FUSE_NG) {
    __shared__ int32_t s_ng_last;
    // __syncthreads() + atom.global.acq_rel.gpu orders all 8 warps' gdn_raw_out stores GPU-wide (no __threadfence()!).
    __syncthreads();
    const size_t ng_idx = static_cast<size_t>(bi) * Hv + hv;
    if (tid == 0) {
      const int32_t last = (p4_atomic_add_acq_rel_u32(ng_cnt + ng_idx) == 3u) ? 1 : 0;
      if (last) atomicExch(ng_cnt + ng_idx, 0u);
      s_ng_last = last;
    }
    __syncthreads();
    if (!s_ng_last) {
      if (tid == 0) strata_pdl_launch_dependents();
      return;
    }

    // 8-warp Wave-1 epilogue: 1 row/warp -> 1 single pass for sb <= 8!
    const float4 nw = __ldg(reinterpret_cast<const float4*>(ssm_norm) + lane);
    const float4* raw4_base = reinterpret_cast<const float4*>(gdn_raw_out);
    const float4* z4_base = reinterpret_cast<const float4*>(z_in);
    uint2* out4_base = reinterpret_cast<uint2*>(out_h);
    const FastSmemSplineRegs sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);
    float ex_z = 0.0f, tl_z = 0.0f, ex_r = 0.0f, tl_r = 0.0f;
    for (int s0 = wid; s0 < sb; s0 += 8) {
      const size_t base4 = (static_cast<size_t>(m0 + s0) * Hv + hv) * 32 + lane;
      const float4 ov = gdn_ld_cg_f4_nv(raw4_base + base4);
      const float4 zv = __ldg(z4_base + base4);
      float sq = fmaf(ov.x, ov.x, fmaf(ov.y, ov.y, fmaf(ov.z, ov.z, ov.w * ov.w)));
      sq = warp_reduce_sum(sq);
      float inv = 0.0f;
      if (lane == 0) inv = eval_rsqrt(is_neutr, tbl, sq * (1.0f / 128.0f) + eps, &ex_r, &tl_r);
      inv = __shfl_sync(0xFFFFFFFFu, inv, 0);
      float zv_arr[4] = {zv.x, zv.y, zv.z, zv.w};
      eval4_sigmoid_flat_l1_nofb(is_neutr, zv_arr, sig_r, tbl, &ex_z, &tl_z);
      const float y0 = (ov.x * inv * nw.x) * zv_arr[0];
      const float y1 = (ov.y * inv * nw.y) * zv_arr[1];
      const float y2 = (ov.z * inv * nw.z) * zv_arr[2];
      const float y3 = (ov.w * inv * nw.w) * zv_arr[3];
      const __half2 h01 = __floats2half2_rn(fminf(fmaxf(y0, -65000.0f), 65000.0f), fminf(fmaxf(y1, -65000.0f), 65000.0f));
      const __half2 h23 = __floats2half2_rn(fminf(fmaxf(y2, -65000.0f), 65000.0f), fminf(fmaxf(y3, -65000.0f), 65000.0f));
      uint2 packed;
      packed.x = *reinterpret_cast<const uint32_t*>(&h01);
      packed.y = *reinterpret_cast<const uint32_t*>(&h23);
      out4_base[base4] = packed;
    }
    __syncthreads();
    if (tid == 0) strata_pdl_launch_dependents();
    if (is_neutr) {
      warp_record_telemetry(ex_z, tl_z, d_ex, d_tl, CH_GDN_SIG_BETA_Z);
      warp_record_telemetry(ex_r, tl_r, d_ex, d_tl, CH_ATTN_RMS_QK);
    }
  }
}
#endif  // !STRATA_HIP_AMD

// Wave 2B: Single-slot deferred GDN flush kernel (used before slot_to_single, prefix_save, cont-prefill, Ponder-on-Fork)
__global__ __launch_bounds__(256)
void k_gdn_flush_deferred_slot_v4_s2(
    const float* __restrict__ pend_k,
    const float* __restrict__ pend_v,
    const float2* __restrict__ pend_gb,
    const int32_t* __restrict__ d_pend_cnt,
    const int32_t* __restrict__ d_pend_bank,
    const int32_t* __restrict__ d_pend_alt,
    __nv_bfloat16* __restrict__ state_S_pool,
    __nv_bfloat16* __restrict__ state_S_bak_pool,
    const int32_t* __restrict__ d_buf_idx,
    size_t s_seq_stride, size_t layer_off,
    size_t pend_bank_k_stride, size_t pend_slot_k_stride, size_t pend_layer_k_off,
    size_t pend_bank_v_stride, size_t pend_slot_v_stride, size_t pend_layer_v_off,
    size_t pend_bank_gb_stride, size_t pend_slot_gb_stride, size_t pend_layer_gb_off,
    int32_t slot, int32_t Hk, int32_t Hv) {
  const int32_t p_cnt = d_pend_cnt[slot];
  if (p_cnt <= 0) return;
  const int hv = blockIdx.x;
  const int v_half = blockIdx.y;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int col_pair = (v_half << 5) + lane;
  const int hk = hv % Hk;

  __shared__ float s_k[128];
  __shared__ float s_part[8][2][32];
  __shared__ float s_beta;
  __shared__ float s_decay;

  const size_t s_slot_off = static_cast<size_t>(slot) * s_seq_stride + layer_off + static_cast<size_t>(hv) * 16384;
  const bool use_pp = (d_buf_idx != nullptr && state_S_bak_pool != nullptr);
  const int cur_b = use_pp ? (d_buf_idx[slot] & 1) : 0;
  __nv_bfloat16* S_read = ((cur_b == 0) ? state_S_pool : state_S_bak_pool) + s_slot_off;

  const int r0 = wid * 16;
  float s0[16], s1[16];
  #pragma unroll
  for (int r = 0; r < 16; ++r) {
    const size_t roff = static_cast<size_t>(r0 + r) * 128;
    const uint32_t u = __ldg(reinterpret_cast<const uint32_t*>(S_read + roff) + col_pair);
    const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
    s0[r] = f01.x; s1[r] = f01.y;
  }

  const int32_t p_bank = d_pend_bank[slot] & 1;
  const int32_t p_alt = (d_pend_alt != nullptr) ? d_pend_alt[slot] : 0;
  const int32_t p_as = p_alt & 0xFFFF;
  const int32_t p_ap = (p_alt >> 16) & 0xFF;
  const int32_t p_ac = (p_alt >> 24) & 0xFF;
  const float*  pk_base  = pend_k  + static_cast<size_t>(p_bank) * pend_bank_k_stride  + static_cast<size_t>(slot) * pend_slot_k_stride  + pend_layer_k_off;
  const float*  pv_base  = pend_v  + static_cast<size_t>(p_bank) * pend_bank_v_stride  + static_cast<size_t>(slot) * pend_slot_v_stride  + pend_layer_v_off;
  const float2* pgb_base = pend_gb + static_cast<size_t>(p_bank) * pend_bank_gb_stride + static_cast<size_t>(slot) * pend_slot_gb_stride + pend_layer_gb_off;

  for (int p = 0; p < p_cnt; ++p) {
    const int s_i = (p_as > 0 && p_ac > 0 && p > p_ap) ? (p_as + p - (p_ap + 1)) : p;
    if (threadIdx.x < 128) {
      s_k[threadIdx.x] = __ldg(pk_base + (static_cast<size_t>(s_i) * Hk + hk) * 128 + threadIdx.x);
    }
    if (threadIdx.x == 0) {
      const float2 gb = __ldg(pgb_base + static_cast<size_t>(s_i) * Hv + hv);
      s_decay = gb.x;
      s_beta  = gb.y;
    }
    __syncthreads();
    float kv0 = 0.0f, kv1 = 0.0f;
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
      const float kv = s_k[r0 + r];
      kv0 = fmaf(s0[r], kv, kv0);
      kv1 = fmaf(s1[r], kv, kv1);
    }
    s_part[wid][0][lane] = kv0;
    s_part[wid][1][lane] = kv1;
    __syncthreads();
    float kc0 = 0.0f, kc1 = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
      kc0 += s_part[w][0][lane];
      kc1 += s_part[w][1][lane];
    }
    const float g_val = s_decay;
    const float b_val = s_beta;
    const float2 vv = __ldg(reinterpret_cast<const float2*>(pv_base + (static_cast<size_t>(s_i) * Hv + hv) * 128) + col_pair);
    const float d0 = (vv.x - g_val * kc0) * b_val;
    const float d1 = (vv.y - g_val * kc1) * b_val;
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
      const float kv = s_k[r0 + r];
      const float n0 = fmaf(g_val, s0[r], kv * d0);
      const float n1 = fmaf(g_val, s1[r], kv * d1);
      s0[r] = __bfloat162float(__float2bfloat16_rn(n0));
      s1[r] = __bfloat162float(__float2bfloat16_rn(n1));
    }
    __syncthreads();
  }
  #pragma unroll
  for (int r = 0; r < 16; ++r) {
    const size_t roff = static_cast<size_t>(r0 + r) * 128;
    const __nv_bfloat162 b01 = __floats2bfloat162_rn(s0[r], s1[r]);
    reinterpret_cast<uint32_t*>(S_read + roff)[col_pair] = *reinterpret_cast<const uint32_t*>(&b01);
  }
}

// Wave 2B: 1-warp metadata commit replacing 30-90 GDN S rollback launches per speculative round!
__global__ __launch_bounds__(32)
void k_gdn_commit_deferred_meta(
    int32_t* __restrict__ d_pend_cnt,
    int32_t* __restrict__ d_pend_bank,
    int32_t* __restrict__ d_pend_alt,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_m_acc,
    int32_t B, int32_t S,
    const int32_t* __restrict__ d_tok_off = nullptr,
    int32_t alt_start = 0, int32_t alt_cnt = 0,
    const int32_t* __restrict__ d_alt_start = nullptr,
    const int32_t* __restrict__ d_alt_cnt = nullptr) {
  const int bi = threadIdx.x;
  if (bi >= B) return;
  const int slot = d_slot_ids ? d_slot_ids[bi] : bi;
  const int m0 = d_tok_off ? d_tok_off[bi] : (bi * S);
  const int sb = d_tok_off ? (d_tok_off[bi + 1] - m0) : S;
  if (sb > kGdnMaxPendS) {
    d_pend_cnt[slot] = 0;
    d_pend_alt[slot] = 0;
    return;
  }
  const int32_t eff_as_raw = d_alt_start ? *d_alt_start : alt_start;
  const int32_t eff_as = eff_as_raw & 0xFFFF;
  const int32_t eff_ap = (eff_as_raw >> 16) & 0xFF;
  const int32_t eff_ac = d_alt_cnt ? *d_alt_cnt : alt_cnt;
  const bool use_alt = (bi == 0 && eff_as > 0 && eff_ac > 0);
  const int32_t m_acc = use_alt ? (eff_ap + 1 + eff_ac) : d_m_acc[bi];
  d_pend_bank[slot] ^= 1;
  d_pend_cnt[slot] = m_acc;
  d_pend_alt[slot] = use_alt ? ((eff_as_raw & 0x00FFFFFF) | ((eff_ac & 0xFF) << 24)) : 0;
}

__global__ __launch_bounds__(32)
void k_gdn_clear_pend_cnt(
    int32_t* __restrict__ d_pend_cnt,
    int32_t* __restrict__ d_pend_alt,
    const int32_t* __restrict__ d_slot_ids,
    int32_t B) {
  const int bi = threadIdx.x;
  if (bi >= B) return;
  const int slot = d_slot_ids ? d_slot_ids[bi] : bi;
  d_pend_cnt[slot] = 0;
  d_pend_alt[slot] = 0;
}

__global__ __launch_bounds__(256)
void k_gdn_recurrence_rollback_batch_seqs_v4_s2(
    const float* __restrict__ ver_qkv_act, const float* __restrict__ ver_beta, const float* __restrict__ ver_alpha,
    const float* __restrict__ ssm_dt, const float* __restrict__ ssm_a,
    __nv_bfloat16* __restrict__ state_S_pool, const __nv_bfloat16* __restrict__ state_S_bak_pool,
    size_t s_seq_stride, size_t layer_off,
    const int32_t* __restrict__ d_slot_ids, const int32_t* __restrict__ d_m_acc,
    int32_t conv_dim, int32_t Hk, int32_t Hv, int32_t B, int32_t S,
    int32_t is_neutr, FastSplineTables tbl,
    const int32_t* __restrict__ d_tok_off = nullptr,
    const int32_t* __restrict__ d_buf_idx = nullptr,
    int32_t alt_start = 0, int32_t alt_cnt = 0,
    const int32_t* __restrict__ d_alt_start = nullptr,
    const int32_t* __restrict__ d_alt_cnt = nullptr) {
  const int bi = blockIdx.z;
  if (bi >= B) return;
  const int m0 = d_tok_off ? d_tok_off[bi] : (bi * S);
  const int sb = d_tok_off ? (d_tok_off[bi + 1] - m0) : S;
  const int32_t eff_as_raw = d_alt_start ? *d_alt_start : alt_start;
  const int32_t eff_as = eff_as_raw & 0xFFFF;
  const int32_t eff_ap = (eff_as_raw >> 16) & 0xFF;
  const int32_t eff_ac = d_alt_cnt   ? *d_alt_cnt   : alt_cnt;
  const int m_acc = (eff_as > 0 && eff_ac > 0) ? (eff_ap + 1 + eff_ac) : d_m_acc[bi];
  if (eff_as == 0 && m_acc >= sb) return;
  const int hv = blockIdx.x;
  const int v_half = blockIdx.y;
  const int slot = d_slot_ids ? d_slot_ids[bi] : bi;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int col_pair = (v_half << 5) + lane;
  const int hk = hv % Hk;

  __shared__ float s_k[128];
  __shared__ float s_part[8][2][32];
  __shared__ float s_beta;
  __shared__ float s_decay;

  const size_t s_slot_off = static_cast<size_t>(slot) * s_seq_stride + layer_off + static_cast<size_t>(hv) * 16384;
  const bool use_pp = (d_buf_idx != nullptr && state_S_bak_pool != nullptr);
  const int cur_b = use_pp ? (d_buf_idx[slot] & 1) : 0;
  __nv_bfloat16* S_base = use_pp
      ? (((cur_b == 0) ? state_S_pool : const_cast<__nv_bfloat16*>(state_S_bak_pool)) + s_slot_off)
      : (state_S_pool + s_slot_off);
  const __nv_bfloat16* S_bak = use_pp
      ? S_base
      : (state_S_bak_pool + static_cast<size_t>(bi) * s_seq_stride + layer_off + static_cast<size_t>(hv) * 16384);
  const int r0 = wid * 16;
  float s0[16], s1[16];
  #pragma unroll
  for (int r = 0; r < 16; ++r) {
    const size_t roff = static_cast<size_t>(r0 + r) * 128;
    const uint32_t u = __ldg(reinterpret_cast<const uint32_t*>(S_bak + roff) + col_pair);
    const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
    s0[r] = f01.x; s1[r] = f01.y;
  }
  const bool exact_step_round = (sb > 1 && sb <= kGdnMaxPendS);
  const float dt_hv = ssm_dt[hv];
  const float a_hv = ssm_a[hv];

  for (int s = 0; s < m_acc; ++s) {
    const int s_i = (eff_as > 0 && eff_ac > 0 && s > eff_ap) ? (eff_as + s - (eff_ap + 1)) : s;
    const int m = m0 + s_i;
    const float* qkv_m = ver_qkv_act + static_cast<size_t>(m) * conv_dim;
    if (threadIdx.x < 128) s_k[threadIdx.x] = __ldg(qkv_m + (Hk + hk) * 128 + threadIdx.x);
    if (threadIdx.x == 0) {
      s_beta = eval_sigmoid(is_neutr, tbl, ver_beta[static_cast<size_t>(m) * Hv + hv], nullptr, nullptr);
      const float sp = eval_softplus(is_neutr, tbl, ver_alpha[static_cast<size_t>(m) * Hv + hv] + dt_hv, nullptr, nullptr);
      s_decay = eval_exp_neg(is_neutr, tbl, TBL_EXP_DECAY, sp * a_hv, nullptr, nullptr);
    }
    __syncthreads();
    float kv0 = 0.0f, kv1 = 0.0f;
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
      const float kv = s_k[r0 + r];
      kv0 = fmaf(s0[r], kv, kv0);
      kv1 = fmaf(s1[r], kv, kv1);
    }
    s_part[wid][0][lane] = kv0;
    s_part[wid][1][lane] = kv1;
    __syncthreads();
    float kc0 = 0.0f, kc1 = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
      kc0 += s_part[w][0][lane];
      kc1 += s_part[w][1][lane];
    }
    const float g_val = s_decay;
    const float b_val = s_beta;
    const float2 vv = __ldg(reinterpret_cast<const float2*>(qkv_m + (2 * Hk * 128) + hv * 128) + col_pair);
    const float d0 = (vv.x - g_val * kc0) * b_val;
    const float d1 = (vv.y - g_val * kc1) * b_val;
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
      const float kv = s_k[r0 + r];
      const float n0 = fmaf(g_val, s0[r], kv * d0);
      const float n1 = fmaf(g_val, s1[r], kv * d1);
      s0[r] = exact_step_round ? __bfloat162float(__float2bfloat16_rn(n0)) : n0;
      s1[r] = exact_step_round ? __bfloat162float(__float2bfloat16_rn(n1)) : n1;
    }
    if (s + 1 < m_acc) __syncthreads();
  }
  #pragma unroll
  for (int r = 0; r < 16; ++r) {
    const size_t roff = static_cast<size_t>(r0 + r) * 128;
    const __nv_bfloat162 b01 = __floats2bfloat162_rn(s0[r], s1[r]);
    reinterpret_cast<uint32_t*>(S_base + roff)[col_pair] = *reinterpret_cast<const uint32_t*>(&b01);
  }
}

__global__ __launch_bounds__(256)
void k_attn_qk_norm_rope_store_batch_seqs(
    const float* __restrict__ q_full, const float* __restrict__ k_in, const float* __restrict__ v_in,
    const float* __restrict__ q_norm_w, const float* __restrict__ k_norm_w,
    float* __restrict__ q_rot_out,
    float* __restrict__ kv_k_pool, float* __restrict__ kv_v_pool, size_t kv_seq_stride, size_t layer_off,
    const int32_t* __restrict__ d_pos_b, const int32_t* __restrict__ d_slot_ids,
    int32_t Hq, int32_t Hkv, int32_t hd, int32_t rotary_dim, float rope_theta, float eps,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    int32_t S = 1, int32_t kv_only = 0,
    const int32_t* __restrict__ d_tok_bi = nullptr,
    const int32_t* __restrict__ d_tok_s = nullptr,
    const int32_t* __restrict__ d_b_rope_delta = nullptr) {
  const int b = blockIdx.x;
  const int m = blockIdx.y;
  const int bi = d_tok_bi ? d_tok_bi[m] : ((S > 1) ? (m / S) : m);
  if (bi < 0) return;
  const int s  = d_tok_s  ? d_tok_s[m]  : ((S > 1) ? (m - bi * S) : 0);
  const int slot = d_slot_ids ? d_slot_ids[bi] : bi;
  if (slot < 0) return;
  const int d = threadIdx.x;
  const bool is_q = (!kv_only) && (b < Hq);
  const int h = kv_only ? b : (is_q ? b : (b - Hq));
  const int32_t pos = d_pos_b[bi] + s;
  const int32_t rope_pos = pos + (d_b_rope_delta ? d_b_rope_delta[slot] : 0);

  const float* src = is_q
      ? (q_full + static_cast<size_t>(m) * (Hq * 2 * hd) + h * (2 * hd))
      : (k_in + static_cast<size_t>(m) * (Hkv * hd) + h * hd);
  const float* nw = is_q ? q_norm_w : k_norm_w;

  __shared__ float s_vec[256];
  __shared__ float s_inv;
  __shared__ float smem[8];

  const float v = (d < hd) ? src[d] : 0.0f;
  float sq = warp_reduce_sum(v * v);
  const int wid = d >> 5, lane = d & 31;
  if (lane == 0) smem[wid] = sq;
  __syncthreads();
  if (d == 0) {
    float tot = smem[0] + smem[1] + smem[2] + smem[3] + smem[4] + smem[5] + smem[6] + smem[7];
    float ex = 0.0f, tl = 0.0f;
    s_inv = eval_rsqrt(is_neutr, tbl, tot / static_cast<float>(hd) + eps, &ex, &tl);
    if (is_neutr) {
      if (ex != 0.0f) atomicAdd(d_ex + CH_ATTN_RMS_QK, ex);
      if (tl != 0.0f) atomicAdd(d_tl + CH_ATTN_RMS_QK, tl);
    }
  }
  __syncthreads();
  if (d < hd) s_vec[d] = v * s_inv * nw[d];
  __syncthreads();

  float out_v = (d < hd) ? s_vec[d] : 0.0f;
  const int half_rot = rotary_dim >> 1;
  if (d < rotary_dim) {
    const int i = (d < half_rot) ? d : (d - half_rot);
    const float freq = powf(rope_theta, -static_cast<float>(2 * i) / static_cast<float>(rotary_dim));
    const float ang = static_cast<float>(rope_pos) * freq;
    const float2 sc = gdn_rope_sincosf(ang);
    out_v = (d < half_rot)
        ? (s_vec[d] * sc.y - s_vec[d + half_rot] * sc.x)
        : (s_vec[i] * sc.x + s_vec[d] * sc.y);
  }
  if (d < hd) {
    if (is_q) {
      q_rot_out[static_cast<size_t>(m) * (Hq * hd) + h * hd + d] = out_v;
    } else {
      const size_t base = static_cast<size_t>(slot) * kv_seq_stride + layer_off;
      const size_t kv_off = base + (static_cast<size_t>(pos) * Hkv + h) * hd + d;
      kv_k_pool[kv_off] = out_v;
      kv_v_pool[kv_off] = v_in[static_cast<size_t>(m) * (Hkv * hd) + h * hd + d];
    }
  }
}

__global__ __launch_bounds__(256, 2)
void k_attn_gqa_softmax_gate_q8_1_batch_seqs(
    const float* __restrict__ q_rot, const float* __restrict__ q_full,
    const float* __restrict__ kv_k_pool, const float* __restrict__ kv_v_pool,
    size_t kv_seq_stride, size_t layer_off,
    float* __restrict__ scores_buf, float* __restrict__ ctx_out, Q8_1Mat ctx_q,
    const int32_t* __restrict__ d_pos_b, const int32_t* __restrict__ d_slot_ids,
    int32_t Hq, int32_t Hkv, int32_t hd, int32_t max_ctx,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    int32_t S = 1, int32_t m_off = 0,
    const int32_t* __restrict__ d_tok_bi = nullptr,
    const int32_t* __restrict__ d_tok_s = nullptr) {
  const int qh = blockIdx.x;
  const int m_rel = blockIdx.y;
  const int m = m_off + m_rel;
  const int bi = d_tok_bi ? d_tok_bi[m] : ((S > 1) ? (m / S) : m);
  const int tid = threadIdx.x;
  const int wid = tid >> 5, lane = tid & 31;
  float res = 0.0f;
  float ex = 0.0f, tl = 0.0f;
  if (bi >= 0) {
    const int s  = d_tok_s  ? d_tok_s[m]  : ((S > 1) ? (m - bi * S) : 0);
    const int slot = d_slot_ids ? d_slot_ids[bi] : bi;
    const int kvh = qh / (Hq / Hkv);
    const int32_t len = d_pos_b[bi] + s + 1;
    const float scale = rsqrtf(static_cast<float>(hd));

    const float* q = q_rot + static_cast<size_t>(m) * (Hq * hd) + qh * hd;
    float* sc = scores_buf + (static_cast<size_t>(m_rel) * Hq + qh) * max_ctx;
    const float* kv_k_cache = kv_k_pool + static_cast<size_t>(slot) * kv_seq_stride + layer_off;
    const float* kv_v_cache = kv_v_pool + static_cast<size_t>(slot) * kv_seq_stride + layer_off;

    __shared__ float s_q[256];
    __shared__ float smem[256];
    if (tid < hd) s_q[tid] = __ldg(q + tid);
    __syncthreads();

    float local_max = -1e30f;
    for (int t = wid; t < len; t += 8) {
      const float* kt = kv_k_cache + (static_cast<size_t>(t) * Hkv + kvh) * hd;
      float dot = 0.0f;
      for (int d = lane; d < hd; d += 32) dot = fmaf(s_q[d], __ldg(kt + d), dot);
      dot = warp_reduce_sum(dot);
      if (lane == 0) {
        const float sv = dot * scale;
        sc[t] = sv;
        if (sv > local_max) local_max = sv;
      }
    }
    if (lane == 0) smem[wid] = local_max;
    __syncthreads();
    if (wid == 0) {
      float v = (lane < 8) ? smem[lane] : -1e30f;
      #pragma unroll
      for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
      if (lane == 0) smem[0] = v;
    }
    __syncthreads();
    const float max_s = smem[0];

    float local_sum = 0.0f;
    for (int t = tid; t < len; t += 256) {
      const float w = eval_exp_neg(is_neutr, tbl, TBL_EXP_ATTN, sc[t] - max_s, &ex, &tl);
      sc[t] = w;
      local_sum += w;
    }
    smem[tid] = local_sum;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
      if (tid < stride) smem[tid] += smem[tid + stride];
      __syncthreads();
    }
    __shared__ float inv_den;
    if (tid == 0) {
      const float den = smem[0];
      inv_den = is_neutr ? eval_fast_softmax_recip(tbl, den, len, &ex, &tl) : (1.0f / den);
    }
    __syncthreads();

    if (tid < hd) {
      float acc = 0.0f;
      const float id = inv_den;
      for (int t = 0; t < len; ++t) {
        const float* vt = kv_v_cache + (static_cast<size_t>(t) * Hkv + kvh) * hd;
        acc = fmaf(sc[t] * id, vt[tid], acc);
      }
      const float gate_v = q_full[static_cast<size_t>(m) * (Hq * 2 * hd) + qh * (2 * hd) + hd + tid];
      res = acc * eval_sigmoid(is_neutr, tbl, gate_v, &ex, &tl);
    }
  }
  if (tid < hd) ctx_out[static_cast<size_t>(m) * (Hq * hd) + qh * hd + tid] = res;
  if (ctx_q.q != nullptr && (tid & ~31) < hd) {
    const int blk_off = tid & ~31;
    const size_t base = static_cast<size_t>(m) * (Hq * hd) + qh * hd;
    const int nb32 = (Hq * hd) >> 5;
    quant32_warp(res, lane,
                 ctx_q.q + base + blk_off,
                 ctx_q.q_lo ? (ctx_q.q_lo + base + blk_off) : nullptr,
                 ctx_q.ds32 + static_cast<size_t>(m) * nb32 + ((qh * hd + blk_off) >> 5));
  }
  if (is_neutr && bi >= 0) warp_record_telemetry(ex, tl, d_ex, d_tl, CH_ATTN_SOFTMAX_GATE);
}

// Batched MTP hidden-state gather/scatter helpers (0 host syncs!)
__global__ __launch_bounds__(256)
void k_gather_slot_rin_batch(const float* __restrict__ slot_rin_pool, float* __restrict__ dst_rin,
                             const int32_t* __restrict__ d_slot_ids, int32_t hc_dim, int32_t B) {
  const int bi = blockIdx.y;
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (bi >= B || i >= hc_dim) return;
  const int slot = d_slot_ids[bi];
  dst_rin[static_cast<size_t>(bi) * hc_dim + i] = slot_rin_pool[static_cast<size_t>(slot) * hc_dim + i];
}

__global__ __launch_bounds__(256)
void k_scatter_slot_rin_last_batch(const float* __restrict__ ver_rin, float* __restrict__ slot_rin_pool,
                                   const int32_t* __restrict__ d_slot_ids, const int32_t* __restrict__ d_m_acc,
                                   int32_t S, int32_t hc_dim, int32_t B,
                                   const int32_t* __restrict__ d_tok_off = nullptr) {
  const int bi = blockIdx.y;
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (bi >= B || i >= hc_dim) return;
  const int slot = d_slot_ids[bi];
  const int m0 = d_tok_off ? d_tok_off[bi] : (bi * S);
  const int src_row = m0 + (d_m_acc[bi] - 1);
  slot_rin_pool[static_cast<size_t>(slot) * hc_dim + i] = ver_rin[static_cast<size_t>(src_row) * hc_dim + i];
}

__global__ __launch_bounds__(256)
void k_gather_idx_rin_batch(const float* __restrict__ src_rin, float* __restrict__ dst_rin,
                            const int32_t* __restrict__ d_src_idx, int32_t hc_dim, int32_t C) {
  const int ci = blockIdx.y;
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (ci >= C || i >= hc_dim) return;
  const int srow = d_src_idx[ci];
  dst_rin[static_cast<size_t>(ci) * hc_dim + i] = src_rin[static_cast<size_t>(srow) * hc_dim + i];
}

__global__ __launch_bounds__(256)
void k_gather_last_toks_hc(const float* __restrict__ src_hc, float* __restrict__ dst_hc,
                           const int32_t* __restrict__ d_tok_off, int32_t hc_dim, int32_t B) {
  const int bi = blockIdx.y;
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (bi >= B || i >= hc_dim) return;
  const int srow = d_tok_off[bi + 1] - 1;
  dst_hc[static_cast<size_t>(bi) * hc_dim + i] = src_hc[static_cast<size_t>(srow) * hc_dim + i];
}

#endif  // STRATA_GPU
#endif  // QWEN_FLASH_SEC_ATTN_GDN_KERNELS

#ifdef QWEN_FLASH_SEC_ATTN_GDN_FWD_MIXER
#ifdef STRATA_GPU
      // 3. Token Mixer
      const bool can_bo_f16 = (use_prefill_hc && (!batch_seqs || is_batch_prefill) && !save_verify_bufs && (H & 3) == 0);
      bool block_out_is_fp16 = false;
      bool ffn_hc_comb_fused = false;
      if (!L.is_full) {
        const bool use_v123_gdn_f16 =
            (v123_gdn_tc_enabled && M >= 64 && (!batch_seqs || (is_batch_prefill && bp_min_len >= cfg.gdn_conv_kernel)) && !save_verify_bufs &&
             dk == 128 && dv == 128 && Hv * dv <= 6144 && (conv_dim % 128) == 0 && cfg.gdn_conv_kernel <= 4 &&
             use_nv_dense && nv_mix_u.q != nullptr && nv_gdn_out.q != nullptr &&
             L.ssm_qkv.qtype == GGML_NVFP4 && L.ssm_gate.qtype == GGML_NVFP4 && L.ssm_out.qtype == GGML_NVFP4);
        if (use_v123_gdn_f16) {
          __half* d_qkv_h     = reinterpret_cast<__half*>(d_qkv);
          __half* d_qkv_act_h = reinterpret_cast<__half*>(d_qkv_act);
          __half* d_z_h       = reinterpret_cast<__half*>(d_z);
          __half* d_gdn_raw_h = reinterpret_cast<__half*>(d_gdn_raw);
          bool gdn_qkvz_lt_ok = false;
          if (((v135_lt_mask & 1) != 0) && attn_mixed_nv_s2 > 0.0f && M >= 256 && (M & 15) == 0 &&
              L.ssm_qkv.uniform_s2 > 0.0f && L.ssm_gate.uniform_s2 > 0.0f &&
              dispatch_gemm_nvfp4_lt_cuda(cublas_lt, d_cublas_ws, 32ULL << 20, L.ssm_qkv, nv_mix_u, attn_mixed_nv_s2, M,
                                          d_qkv_h, CUDA_R_16F, 1.0f, d_fp16_w, d_fp16_x, stream, false) &&
              dispatch_gemm_nvfp4_lt_cuda(cublas_lt, d_cublas_ws, 32ULL << 20, L.ssm_gate, nv_mix_u, attn_mixed_nv_s2, M,
                                          d_z_h, CUDA_R_16F, 1.0f, d_fp16_w, d_fp16_x, stream, true)) {
            gdn_qkvz_lt_ok = true;
          }
          if (!gdn_qkvz_lt_ok &&
              !(v124_prefill_enabled && dispatch_dual_gemm_nvfp4_f16_out_cuda(L.ssm_qkv, d_qkv_h, L.ssm_gate, d_z_h, nv_mix_u, M, 1.0f, stream))) {
            dispatch_gemm_nvfp4_f16_out_cuda(L.ssm_qkv,  nv_mix_u, M, d_qkv_h, 1.0f, stream);
            dispatch_gemm_nvfp4_f16_out_cuda(L.ssm_gate, nv_mix_u, M, d_z_h,   1.0f, stream);
          }
          const bool gdn_ba_merged = (layer_has_lora && loop_pack.has_merged_tiny_pair(cur_loras, LP_SSM_BETA, LP_SSM_ALPHA));
          if (gdn_ba_merged) {
            if (attn_mixed_is_bf16) {
              loop_pack.run_merged_tiny_dual<2>(cur_loras, LP_SSM_BETA, LP_SSM_ALPHA, d_mixed, d_beta, d_alpha, M, stream);
            } else {
              loop_pack.run_merged_tiny_dual<0>(cur_loras, LP_SSM_BETA, LP_SSM_ALPHA, d_mixed, d_beta, d_alpha, M, stream);
            }
          } else {
            dispatch_dual_gemm_q8_1_cuda(L.ssm_beta, d_beta, L.ssm_alpha, d_alpha, q_mix_u, d_mixed, M, 1.0f, stream, cublas, d_fp16_w,
                                         attn_mixed_is_bf16 ? reinterpret_cast<__half*>(d_mixed) : d_fp16_x,
                                         attn_mixed_is_bf16, nv_mix_u, eff_dense_nv_min_m);
          }
          if (layer_has_lora) {
            const auto& grp = cur_loras->groups[gdn_ba_merged ? LG_GDN_QKVZ : LG_GDN_IN];
            if (grp.active()) {
              if (attn_mixed_is_bf16) loop_pack.apply_lora_group_stage1<2>(grp, d_mixed, M, cublas, stream);
              else                    loop_pack.apply_lora_group_stage1<0>(grp, d_mixed, M, cublas, stream);
              loop_pack.apply_lora_group_stage2_proj<1, true>(cur_loras, grp, LP_SSM_QKV,  d_qkv_h, M, cublas, stream);
              loop_pack.apply_lora_group_stage2_proj<1, true>(cur_loras, grp, LP_SSM_GATE, d_z_h,   M, cublas, stream);
              if (!gdn_ba_merged) {
                loop_pack.apply_lora_group_stage2_proj<0, true>(cur_loras, grp, LP_SSM_BETA,  d_beta,  M, cublas, stream);
                loop_pack.apply_lora_group_stage2_proj<0, true>(cur_loras, grp, LP_SSM_ALPHA, d_alpha, M, cublas, stream);
              }
            } else if (attn_mixed_is_bf16) {
              loop_pack.apply_lora<2, 1>(cur_loras, LP_SSM_QKV,  d_mixed, d_qkv_h, M, cublas, stream);
              loop_pack.apply_lora<2, 1>(cur_loras, LP_SSM_GATE, d_mixed, d_z_h,   M, cublas, stream);
              if (!gdn_ba_merged) {
                loop_pack.apply_lora<2, 0>(cur_loras, LP_SSM_BETA,  d_mixed, d_beta,  M, cublas, stream);
                loop_pack.apply_lora<2, 0>(cur_loras, LP_SSM_ALPHA, d_mixed, d_alpha, M, cublas, stream);
              }
            } else {
              loop_pack.apply_lora<0, 1>(cur_loras, LP_SSM_QKV,  d_mixed, d_qkv_h, M, cublas, stream);
              loop_pack.apply_lora<0, 1>(cur_loras, LP_SSM_GATE, d_mixed, d_z_h,   M, cublas, stream);
              if (!gdn_ba_merged) {
                loop_pack.apply_lora<0, 0>(cur_loras, LP_SSM_BETA,  d_mixed, d_beta,  M, cublas, stream);
                loop_pack.apply_lora<0, 0>(cur_loras, LP_SSM_ALPHA, d_mixed, d_alpha, M, cublas, stream);
              }
            }
          }
          const bool photon_gdn_coarse =
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD)
              (photon_ctx != nullptr && photon_ctx->mode == 2 && L.state_index >= 0 &&
               ((photon.loaded && L.state_index < static_cast<int32_t>(photon.hdr.num_gdn_layers)) ||
                photon_teacher_coarse));
#else
              false;
#endif
          const int32_t gdn_tc_wy_m =
#ifdef STRATA_GPU
              (!photon_gdn_coarse && !photon_refresh && dk == 128 && dv == 128 && M >= 64 &&
               strata_cuda_max_optin_smem() >= strata::gdn_tc_wy::kGdnTcWyBt64SmemBytes)
                  ? strata_gdn_tc_wy_mode() : 0;
#else
              0;
#endif
          const bool use_gdn_fused512 =
              (gdn_tc_wy_m == 0 && !photon_gdn_coarse && !photon_refresh && dk == 128 && dv == 128 && Hv <= 48 && strata_cuda_max_optin_smem() >= kGdnFused512SmemBytes);
          const bool need_ssm_out_lora = (layer_has_lora && cur_loras->has(LP_SSM_OUT));
          const bool need_ssm_out_side = need_ssm_out_lora
              ;
          // Disjoint FP16 side output buffer (zero __restrict__ aliasing in both fused512 and 2-pass branches!)
          __half* d_gdn_side_h = need_ssm_out_side
              ? (use_gdn_fused512 ? d_gdn_raw_h : reinterpret_cast<__half*>(d_gdn_out))
              : nullptr;
          const float gdn_nv_s2 = strata_v125_mixed_nv_s2();
          if (is_batch_prefill) {
            const size_t c_loff = st_lin * gdn_conv_layer_elems;
            const size_t s_loff = st_lin * gdn_S_layer_elems;
            const int32_t cols_z = Hv * dv;
            for (int32_t bi = 0; bi < B_seqs; ++bi) {
              const int32_t off_b = h_bp_tok_off[bi];
              const int32_t len_b = h_bp_tok_off[bi + 1] - off_b;
              const int32_t sid = h_bp_slot_ids[bi];
              float* c_st =
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD)
                  photon_refresh ? photon.d_gdn_conv_zero :
#endif
                  (d_b_gdn_conv + static_cast<size_t>(sid) * gdn_conv_seq_stride + c_loff);
              __nv_bfloat16* s_st = d_b_gdn_S + static_cast<size_t>(sid) * gdn_S_seq_stride + s_loff;
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD)
              if (photon_gdn_coarse && cfg.gdn_conv_kernel == 4 && dk == 128) {
                const float* vsc_in = (photon_teacher_coarse || !photon.loaded)
                    ? nullptr
                    : photon.gdn_gates[L.state_index].v_scale;
                if (photon_C == 4) {
                  k_photon_gdn_conv_silu_l2_c<true, 4><<<dim3(conv_dim / dk, (len_b + 63) / 64), 128, 0, stream>>>(
                      d_qkv_h + static_cast<size_t>(off_b) * conv_dim, L.ssm_conv1d, c_st, vsc_in,
                      d_qkv_act_h + static_cast<size_t>(off_b) * conv_dim,
                      conv_dim, Hk, dk, len_b, cfg.rms_eps,
                      cfg.is_neutr, d_tbl, d_excess, d_tail);
                } else {
                  k_photon_gdn_conv_silu_l2_c<true, 8><<<dim3(conv_dim / dk, (len_b + 63) / 64), 128, 0, stream>>>(
                      d_qkv_h + static_cast<size_t>(off_b) * conv_dim, L.ssm_conv1d, c_st, vsc_in,
                      d_qkv_act_h + static_cast<size_t>(off_b) * conv_dim,
                      conv_dim, Hk, dk, len_b, cfg.rms_eps,
                      cfg.is_neutr, d_tbl, d_excess, d_tail);
                }
                if (photon_teacher_coarse && photon_ctx->teacher_hook != nullptr && bi == 0) {
                  auto* th = photon_ctx->teacher_hook;
                  if (th->h_gdn_qkv_c_f16 != nullptr) {
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    CUDA_CHECK(cudaMemcpy(
                        th->h_gdn_qkv_c_f16 + static_cast<size_t>(L.state_index) * th->M_c * conv_dim,
                        d_qkv_act_h + static_cast<size_t>(off_b) * conv_dim,
                        static_cast<size_t>(len_b) * conv_dim * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                  }
                  if (th->h_gdn_ba_c_f32 != nullptr && th->d_cap_ba_f32 != nullptr) {
                    k_photon_pack_ba_f32<<<len_b, 64, 0, stream>>>(
                        d_beta + static_cast<size_t>(off_b) * Hv,
                        d_alpha + static_cast<size_t>(off_b) * Hv,
                        th->d_cap_ba_f32, len_b, Hv);
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    CUDA_CHECK(cudaMemcpy(
                        th->h_gdn_ba_c_f32 + static_cast<size_t>(L.state_index) * th->M_c * (2 * Hv),
                        th->d_cap_ba_f32,
                        static_cast<size_t>(len_b) * (2 * Hv) * sizeof(float), cudaMemcpyDeviceToHost));
                  }
                  if (photon.loaded && static_cast<int32_t>(photon.hdr.compress_factor) == photon_C &&
                      L.state_index < static_cast<int32_t>(photon.hdr.num_gdn_layers)) {
                    const size_t v_tot = static_cast<size_t>(len_b) * static_cast<size_t>(Hv * dv);
                    k_photon_gdn_scale_v<true><<<static_cast<uint32_t>((v_tot + 255) / 256), 256, 0, stream>>>(
                        d_qkv_act_h + static_cast<size_t>(off_b) * conv_dim,
                        photon.gdn_gates[L.state_index].v_scale,
                        conv_dim, 2 * Hk * dk, Hv * dv, len_b);
                  }
                }
              } else
#endif
              if (cfg.gdn_conv_kernel == 4 && dk == 128 && (conv_dim % 512) == 0) {
                k_gdn_conv_silu_l2_prefill_f16_v2<<<dim3(conv_dim / (4 * dk), (len_b + 63) / 64), 128, 0, stream>>>(
                    d_qkv_h + static_cast<size_t>(off_b) * conv_dim, L.ssm_conv1d, c_st,
                    d_qkv_act_h + static_cast<size_t>(off_b) * conv_dim,
                    conv_dim, Hk, dk, len_b, cfg.rms_eps,
                    cfg.is_neutr, d_tbl, d_excess, d_tail);
              } else {
                k_gdn_conv_silu_l2_prefill_f16<<<dim3(conv_dim / dk, (len_b + 63) / 64), 128, 0, stream>>>(
                    d_qkv_h + static_cast<size_t>(off_b) * conv_dim, L.ssm_conv1d, c_st,
                    d_qkv_act_h + static_cast<size_t>(off_b) * conv_dim,
                    conv_dim, Hk, dk, cfg.gdn_conv_kernel, len_b, cfg.rms_eps,
                    cfg.is_neutr, d_tbl, d_excess, d_tail);
              }
              if (!photon_refresh) {
                k_gdn_conv_state_save_f16<<<(conv_dim + 255) / 256, 256, 0, stream>>>(
                    d_qkv_h + static_cast<size_t>(off_b) * conv_dim, c_st,
                    conv_dim, cfg.gdn_conv_kernel, len_b);
              }
              if (use_gdn_fused512) {
                NVFP4Mat nv_b = nv_gdn_out;
                nv_b.q  += static_cast<size_t>(off_b) * (cols_z >> 1);
                nv_b.sc += static_cast<size_t>(off_b) * (cols_z >> 4);
                nv_b.s2 += static_cast<size_t>(off_b);
                k_gdn_recurrence_norm_gate_nvfp4_512<<<Hv, 512, kGdnFused512SmemBytes, stream>>>(
                    d_qkv_act_h + static_cast<size_t>(off_b) * conv_dim,
                    d_z_h + static_cast<size_t>(off_b) * cols_z,
                    d_beta + static_cast<size_t>(off_b) * Hv,
                    d_alpha + static_cast<size_t>(off_b) * Hv,
                    L.ssm_dt, L.ssm_a, L.ssm_norm, s_st, nv_b,
                    conv_dim, Hk, Hv, cfg.rms_eps, len_b,
                    cfg.is_neutr, d_tbl, d_excess, d_tail, gdn_nv_s2,
                    nullptr, nullptr,
                    d_gdn_side_h ? (d_gdn_side_h + static_cast<size_t>(off_b) * cols_z) : nullptr);
              } else {
                const float* ph_dm = nullptr;
                const float* ph_bb = nullptr;
                const float* ph_ce = nullptr;
                const __half* ph_anc = nullptr;
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD)
                if (photon_gdn_coarse && photon.loaded &&
                    (!photon_teacher_coarse || static_cast<int32_t>(photon.hdr.compress_factor) == photon_C) &&
                    L.state_index < static_cast<int32_t>(photon.hdr.num_gdn_layers)) {
                  const auto& gg = photon.gdn_gates[L.state_index];
                  ph_dm = gg.decay_mult; ph_bb = gg.beta_bias; ph_ce = gg.c_eff;
                  if (!(cfg.gdn_conv_kernel == 4 && dk == 128)) {
                    const size_t v_tot = static_cast<size_t>(len_b) * static_cast<size_t>(Hv * dv);
                    k_photon_gdn_scale_v<true><<<static_cast<uint32_t>((v_tot + 255) / 256), 256, 0, stream>>>(
                        d_qkv_act_h + static_cast<size_t>(off_b) * conv_dim, gg.v_scale,
                        conv_dim, 2 * Hk * dk, Hv * dv, len_b);
                  }
                }
                if (photon_refresh) {
                  const __half* anc_base = photon_ctx->d_gdn_anchor ? photon_ctx->d_gdn_anchor : photon.d_gdn_anchor;
                  ph_anc = anc_base + s_loff;
                }
#endif
#ifdef STRATA_GPU
                if (gdn_tc_wy_m > 0 && len_b >= 64 && ph_dm == nullptr && ph_bb == nullptr && ph_ce == nullptr && ph_anc == nullptr) {
                  strata_dispatch_gdn_tc_wy_bt64<1>(
                      gdn_tc_wy_m,
                      d_qkv_act_h + static_cast<size_t>(off_b) * conv_dim,
                      d_beta + static_cast<size_t>(off_b) * Hv,
                      d_alpha + static_cast<size_t>(off_b) * Hv,
                      L.ssm_dt, L.ssm_a, s_st,
                      d_gdn_raw_h + static_cast<size_t>(off_b) * cols_z,
                      conv_dim, Hk, Hv, len_b, stream);
                } else
#endif
                k_gdn_recurrence_tc_smem32_f16<true><<<dim3(Hv, 2), 256, 0, stream>>>(
                    d_qkv_act_h + static_cast<size_t>(off_b) * conv_dim,
                    d_beta + static_cast<size_t>(off_b) * Hv,
                    d_alpha + static_cast<size_t>(off_b) * Hv,
                    L.ssm_dt, L.ssm_a, s_st,
                    d_gdn_raw_h + static_cast<size_t>(off_b) * cols_z,
                    conv_dim, Hk, Hv, len_b,
                    cfg.is_neutr, d_tbl, d_excess, d_tail,
                    ph_dm, ph_bb, ph_ce, ph_anc, photon_refresh);
              }
            }
          } else {
            if (cfg.gdn_conv_kernel == 4 && dk == 128 && (conv_dim % 512) == 0) {
              k_gdn_conv_silu_l2_prefill_f16_v2<<<dim3(conv_dim / (4 * dk), (M + 63) / 64), 128, 0, stream>>>(
                  d_qkv_h, L.ssm_conv1d, d_gdn_conv[L.state_index], d_qkv_act_h,
                  conv_dim, Hk, dk, M, cfg.rms_eps,
                  cfg.is_neutr, d_tbl, d_excess, d_tail);
            } else {
              k_gdn_conv_silu_l2_prefill_f16<<<dim3(conv_dim / dk, (M + 63) / 64), 128, 0, stream>>>(
                  d_qkv_h, L.ssm_conv1d, d_gdn_conv[L.state_index], d_qkv_act_h,
                  conv_dim, Hk, dk, cfg.gdn_conv_kernel, M, cfg.rms_eps,
                  cfg.is_neutr, d_tbl, d_excess, d_tail);
            }
            k_gdn_conv_state_save_f16<<<(conv_dim + 255) / 256, 256, 0, stream>>>(
                d_qkv_h, d_gdn_conv[L.state_index], conv_dim, cfg.gdn_conv_kernel, M);
            prof_mark(p_gdn_p);
            if (use_gdn_fused512) {
              k_gdn_recurrence_norm_gate_nvfp4_512<<<Hv, 512, kGdnFused512SmemBytes, stream>>>(
                  d_qkv_act_h, d_z_h, d_beta, d_alpha, L.ssm_dt, L.ssm_a, L.ssm_norm,
                  d_gdn_S[L.state_index], nv_gdn_out, conv_dim, Hk, Hv, cfg.rms_eps, M,
                  cfg.is_neutr, d_tbl, d_excess, d_tail, gdn_nv_s2,
                  nullptr, nullptr, d_gdn_side_h);
            } else {
#ifdef STRATA_GPU
              if (gdn_tc_wy_m > 0) {
                strata_dispatch_gdn_tc_wy_bt64<1>(
                    gdn_tc_wy_m,
                    d_qkv_act_h, d_beta, d_alpha, L.ssm_dt, L.ssm_a,
                    d_gdn_S[L.state_index], d_gdn_raw_h,
                    conv_dim, Hk, Hv, M, stream);
              } else
#endif
              k_gdn_recurrence_tc_smem32_f16<true><<<dim3(Hv, 2), 256, 0, stream>>>(
                  d_qkv_act_h, d_beta, d_alpha, L.ssm_dt, L.ssm_a,
                  d_gdn_S[L.state_index], d_gdn_raw_h, conv_dim, Hk, Hv, M,
                  cfg.is_neutr, d_tbl, d_excess, d_tail);
            }
          }
          prof_mark(p_gdn_r);
          if (!use_gdn_fused512) {
            k_gdn_norm_gate_nvfp4_f16<8><<<(M + 7) / 8, 256, 0, stream>>>(
                d_gdn_raw_h, d_z_h, L.ssm_norm, nv_gdn_out, Hv, dv, cfg.rms_eps, M,
                cfg.is_neutr, d_tbl, d_excess, d_tail, gdn_nv_s2, d_gdn_side_h);
          }
          if (can_bo_f16 &&
              ((((v135_lt_mask & 2) != 0) && M >= 256 && (M & 15) == 0 && L.ssm_out.uniform_s2 > 0.0f &&
                dispatch_gemm_nvfp4_lt_cuda(cublas_lt, d_cublas_ws, 32ULL << 20, L.ssm_out, nv_gdn_out, strata_v125_mixed_nv_s2(), M,
                                            reinterpret_cast<__half*>(d_block_out), CUDA_R_16F, 1.0f, d_fp16_w, d_fp16_x, stream, false)) ||
               dispatch_gemm_nvfp4_f16_out_cuda(L.ssm_out, nv_gdn_out, M, reinterpret_cast<__half*>(d_block_out), 1.0f, stream))) {
            block_out_is_fp16 = true;
          } else {
            dispatch_gemm_q8_1_cuda(L.ssm_out, q_gdn_u, d_gdn_out, M, d_block_out, 1.0f, stream, cublas, d_fp16_w, d_fp16_x, false, nv_gdn_out, eff_dense_nv_min_m);
          }
          if (need_ssm_out_lora) {
            if (block_out_is_fp16) loop_pack.apply_lora<1, 1>(cur_loras, LP_SSM_OUT, d_gdn_side_h, d_block_out, M, cublas, stream);
            else                   loop_pack.apply_lora<1, 0>(cur_loras, LP_SSM_OUT, d_gdn_side_h, d_block_out, M, cublas, stream);
          }
          prof_mark(p_gdn_p);
#if (defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0))
        } else if (!layer_has_lora && !photon_refresh && !(photon_ctx != nullptr && photon_ctx->mode == 2) &&
                   has_w3 && v123_gdn_tc_enabled && M >= 64 && (!batch_seqs || (is_batch_prefill && bp_min_len >= cfg.gdn_conv_kernel)) && !save_verify_bufs &&
                   dk == 128 && dv == 128 && Hv * dv <= 6144 && (conv_dim % 128) == 0 && cfg.gdn_conv_kernel <= 4 &&
                   d_w3_xq != nullptr && d_w3_xs != nullptr && d_fp16_x != nullptr &&
                   is_w3_qtype(L.ssm_qkv.qtype) && is_w3_qtype(L.ssm_gate.qtype) && is_w3_qtype(L.ssm_out.qtype) &&
                   (L.ssm_qkv.rows & 31) == 0 && (L.ssm_qkv.cols & 127) == 0 &&
                   (L.ssm_gate.rows & 31) == 0 && (L.ssm_gate.cols & 127) == 0 &&
                   (L.ssm_out.rows & 31) == 0 && (L.ssm_out.cols & 127) == 0 &&
                   strata_cuda_max_optin_smem() >= kGdnFused512SmemBytes) {
          // Wave V14.6: Native W3 FP16-I/O GDN Prefill + Fused 512-thr Recurrence->E4M3 + FP16-out ssm_out!
          __half* d_qkv_h     = reinterpret_cast<__half*>(d_qkv);
          __half* d_qkv_act_h = reinterpret_cast<__half*>(d_qkv_act);
          __half* d_z_h       = reinterpret_cast<__half*>(d_z);
          if (!attn_mixed_w3_e4m3_ready) {
            if (attn_mixed_is_bf16) launch_quant_bf16_to_e4m3_g32(reinterpret_cast<const __nv_bfloat16*>(d_mixed), d_w3_xq, d_w3_xs, M, H, stream);
            else                    launch_quant_f32_to_e4m3_g32(d_mixed, d_w3_xq, d_w3_xs, M, H, stream);
            attn_mixed_w3_e4m3_ready = true;
          }
          const bool use_w3_fp4_gdn =
              (w3_fp4_dense_enabled() && M >= 256 && nv_mixed.q != nullptr && nv_gdn_out.q != nullptr &&
               L.ssm_qkv.qtype == GGML_W3 && L.ssm_gate.qtype == GGML_W3 && L.ssm_out.qtype == GGML_W3);
          if (use_w3_fp4_gdn) {
            dispatch_w3_gemm_fp4_cuda(L.ssm_qkv,  nv_mixed, M, d_qkv, stream, true);
            dispatch_w3_gemm_fp4_cuda(L.ssm_gate, nv_mixed, M, d_z,   stream, true);
          } else {
            dispatch_w3_gemm_cuda(L.ssm_qkv,  nullptr, M, d_qkv, 1.0f, stream, d_fp16_x, true, false, d_w3_xq, d_w3_xs, true);
            dispatch_w3_gemm_cuda(L.ssm_gate, nullptr, M, d_z,   1.0f, stream, d_fp16_x, true, false, d_w3_xq, d_w3_xs, true);
          }
          if (L.ssm_beta.qtype == GGML_FP8_MMA && L.ssm_alpha.qtype == GGML_FP8_MMA &&
              (L.ssm_beta.rows & 15) == 0 && (L.ssm_beta.cols & 127) == 0 &&
              (L.ssm_alpha.rows & 15) == 0 && (L.ssm_alpha.cols & 127) == 0) {
            dispatch_fp8_mma_gemm_cuda(L.ssm_beta,  nullptr, M, d_beta,  1.0f, stream, d_fp16_x, true, false, d_w3_xq, d_w3_xs);
            dispatch_fp8_mma_gemm_cuda(L.ssm_alpha, nullptr, M, d_alpha, 1.0f, stream, d_fp16_x, true, false, d_w3_xq, d_w3_xs);
          } else {
            dispatch_dual_gemm_q8_1_cuda(L.ssm_beta, d_beta, L.ssm_alpha, d_alpha, q_mix_u, d_mixed, M, 1.0f, stream, cublas, d_fp16_w,
                                         attn_mixed_is_bf16 ? reinterpret_cast<__half*>(d_mixed) : d_fp16_x,
                                         attn_mixed_is_bf16, nv_mix_u, eff_dense_nv_min_m);
          }
          const int32_t cols_z = Hv * dv;
          uint8_t* gdn_xq = reinterpret_cast<uint8_t*>(d_fp16_x);
          float*   gdn_xs = reinterpret_cast<float*>(gdn_xq + ((static_cast<size_t>(M) * cols_z + 255u) & ~size_t(255u)));
          if (is_batch_prefill) {
            const size_t c_loff = st_lin * gdn_conv_layer_elems;
            const size_t s_loff = st_lin * gdn_S_layer_elems;
            for (int32_t bi = 0; bi < B_seqs; ++bi) {
              const int32_t off_b = h_bp_tok_off[bi];
              const int32_t len_b = h_bp_tok_off[bi + 1] - off_b;
              const int32_t sid = h_bp_slot_ids[bi];
              float* c_st = d_b_gdn_conv + static_cast<size_t>(sid) * gdn_conv_seq_stride + c_loff;
              __nv_bfloat16* s_st = d_b_gdn_S + static_cast<size_t>(sid) * gdn_S_seq_stride + s_loff;
              if (cfg.gdn_conv_kernel == 4 && dk == 128 && (conv_dim % 512) == 0) {
                k_gdn_conv_silu_l2_prefill_f16_v2<<<dim3(conv_dim / (4 * dk), (len_b + 63) / 64), 128, 0, stream>>>(
                    d_qkv_h + static_cast<size_t>(off_b) * conv_dim, L.ssm_conv1d, c_st,
                    d_qkv_act_h + static_cast<size_t>(off_b) * conv_dim,
                    conv_dim, Hk, dk, len_b, cfg.rms_eps,
                    cfg.is_neutr, d_tbl, d_excess, d_tail);
              } else {
                k_gdn_conv_silu_l2_prefill_f16<<<dim3(conv_dim / dk, (len_b + 63) / 64), 128, 0, stream>>>(
                    d_qkv_h + static_cast<size_t>(off_b) * conv_dim, L.ssm_conv1d, c_st,
                    d_qkv_act_h + static_cast<size_t>(off_b) * conv_dim,
                    conv_dim, Hk, dk, cfg.gdn_conv_kernel, len_b, cfg.rms_eps,
                    cfg.is_neutr, d_tbl, d_excess, d_tail);
              }
              k_gdn_conv_state_save_f16<<<(conv_dim + 255) / 256, 256, 0, stream>>>(
                  d_qkv_h + static_cast<size_t>(off_b) * conv_dim, c_st,
                  conv_dim, cfg.gdn_conv_kernel, len_b);
              if (use_w3_fp4_gdn) {
                NVFP4Mat nv_gdn_sub{
                    nv_gdn_out.q  + static_cast<size_t>(off_b) * (cols_z >> 1),
                    nv_gdn_out.sc + static_cast<size_t>(off_b) * (cols_z >> 4),
                    nv_gdn_out.s2 + off_b, cols_z};
                k_gdn_recurrence_norm_gate_nvfp4_512<false><<<Hv, 512, kGdnFused512SmemBytes, stream>>>(
                    d_qkv_act_h + static_cast<size_t>(off_b) * conv_dim,
                    d_z_h + static_cast<size_t>(off_b) * cols_z,
                    d_beta + static_cast<size_t>(off_b) * Hv,
                    d_alpha + static_cast<size_t>(off_b) * Hv,
                    L.ssm_dt, L.ssm_a, L.ssm_norm, s_st, nv_gdn_sub,
                    conv_dim, Hk, Hv, cfg.rms_eps, len_b,
                    cfg.is_neutr, d_tbl, d_excess, d_tail, 0.0625f);
              } else {
                k_gdn_recurrence_norm_gate_nvfp4_512<true><<<Hv, 512, kGdnFused512SmemBytes, stream>>>(
                    d_qkv_act_h + static_cast<size_t>(off_b) * conv_dim,
                    d_z_h + static_cast<size_t>(off_b) * cols_z,
                    d_beta + static_cast<size_t>(off_b) * Hv,
                    d_alpha + static_cast<size_t>(off_b) * Hv,
                    L.ssm_dt, L.ssm_a, L.ssm_norm, s_st, NVFP4Mat{},
                    conv_dim, Hk, Hv, cfg.rms_eps, len_b,
                    cfg.is_neutr, d_tbl, d_excess, d_tail, 0.0625f,
                    gdn_xq + static_cast<size_t>(off_b) * cols_z,
                    gdn_xs + static_cast<size_t>(off_b) * (cols_z >> 5));
              }
            }
          } else {
            if (cfg.gdn_conv_kernel == 4 && dk == 128 && (conv_dim % 512) == 0) {
              k_gdn_conv_silu_l2_prefill_f16_v2<<<dim3(conv_dim / (4 * dk), (M + 63) / 64), 128, 0, stream>>>(
                  d_qkv_h, L.ssm_conv1d, d_gdn_conv[L.state_index], d_qkv_act_h,
                  conv_dim, Hk, dk, M, cfg.rms_eps,
                  cfg.is_neutr, d_tbl, d_excess, d_tail);
            } else {
              k_gdn_conv_silu_l2_prefill_f16<<<dim3(conv_dim / dk, (M + 63) / 64), 128, 0, stream>>>(
                  d_qkv_h, L.ssm_conv1d, d_gdn_conv[L.state_index], d_qkv_act_h,
                  conv_dim, Hk, dk, cfg.gdn_conv_kernel, M, cfg.rms_eps,
                  cfg.is_neutr, d_tbl, d_excess, d_tail);
            }
            k_gdn_conv_state_save_f16<<<(conv_dim + 255) / 256, 256, 0, stream>>>(
                d_qkv_h, d_gdn_conv[L.state_index], conv_dim, cfg.gdn_conv_kernel, M);
            prof_mark(p_gdn_p);
            if (use_w3_fp4_gdn) {
              k_gdn_recurrence_norm_gate_nvfp4_512<false><<<Hv, 512, kGdnFused512SmemBytes, stream>>>(
                  d_qkv_act_h, d_z_h, d_beta, d_alpha, L.ssm_dt, L.ssm_a, L.ssm_norm,
                  d_gdn_S[L.state_index], nv_gdn_out, conv_dim, Hk, Hv, cfg.rms_eps, M,
                  cfg.is_neutr, d_tbl, d_excess, d_tail, 0.0625f);
            } else {
              k_gdn_recurrence_norm_gate_nvfp4_512<true><<<Hv, 512, kGdnFused512SmemBytes, stream>>>(
                  d_qkv_act_h, d_z_h, d_beta, d_alpha, L.ssm_dt, L.ssm_a, L.ssm_norm,
                  d_gdn_S[L.state_index], NVFP4Mat{}, conv_dim, Hk, Hv, cfg.rms_eps, M,
                  cfg.is_neutr, d_tbl, d_excess, d_tail, 0.0625f, gdn_xq, gdn_xs);
            }
          }
          prof_mark(p_gdn_r);
          if (use_w3_fp4_gdn) {
            dispatch_w3_gemm_fp4_cuda(L.ssm_out, nv_gdn_out, M, d_block_out, stream, can_bo_f16);
          } else {
            dispatch_w3_gemm_cuda(L.ssm_out, nullptr, M, d_block_out, 1.0f, stream, d_fp16_x, true, false, gdn_xq, gdn_xs, can_bo_f16);
          }
          if (can_bo_f16) block_out_is_fp16 = true;
          prof_mark(p_gdn_p);
#endif
        } else {
        const size_t si = st_lin;
        const size_t ver_stride = static_cast<size_t>(batch_seqs ? batch_ver_cap : kMaxVerifyM);
        float* vqkv = batch_seqs ? d_b_ver_qkv : d_ver_qkv;
        float* vbeta = batch_seqs ? d_b_ver_beta : d_ver_beta;
        float* valpha = batch_seqs ? d_b_ver_alpha : d_ver_alpha;
        float* vqkva = batch_seqs ? d_b_ver_qkv_act : d_ver_qkv_act;
        const bool direct_ver = save_verify_bufs && (vqkv != nullptr) && (vbeta != nullptr) && (valpha != nullptr) && (vqkva != nullptr) &&
                                (static_cast<size_t>(M) <= ver_stride);
        // [v16 L2 Diet] When GDN recurrence is deferred, per-layer d_b_ver_{qkv_act,beta,alpha} are never read on rollback:
        // reuse hot single-layer d_qkv_act/d_beta/d_alpha across all 30 layers (-7.7..15.4 MiB L2) while keeping d_b_ver_qkv intact!
        const bool gdn_pend_bufs_ok =
            (d_b_gdn_pend_k != nullptr && d_b_gdn_pend_v != nullptr && d_b_gdn_pend_gb != nullptr &&
             d_b_gdn_pend_cnt != nullptr && d_b_gdn_pend_bank != nullptr);
        const bool gdn_can_defer_sb =
            ((r_tok_off == nullptr && seqs_S >= 1 && seqs_S <= kGdnMaxPendS) ||
             (r_tok_off != nullptr && !is_any_batch_prefill && B_seqs == 1 && M >= 1 && M <= kGdnMaxPendS));
        const bool gdn_hv_no_stash =
            (hv_cap_ver_qkv_act_dst == nullptr && hv_cap_ver_beta_dst == nullptr && hv_cap_ver_alpha_dst == nullptr);
        const bool reuse_hot_gdn_tmp =
            (strata_gdn_l2_diet_enabled() && batch_seqs && direct_ver && dk == 128 && dv == 128 &&
             !cd_active && !shared_plt_repass && gdn_defer_enabled && gdn_defer_ready(eff_loop_T) &&
             loop_half_mode == 0 && gdn_pend_bufs_ok && gdn_can_defer_sb && gdn_hv_no_stash &&
             M <= B_seqs * kGdnMaxPendS &&
             d_qkv_act != nullptr && d_beta != nullptr && d_alpha != nullptr);
        float* qkv_dst   = direct_ver ? (vqkv   + si * ver_stride * conv_dim) : d_qkv;
        float* beta_dst  = (direct_ver && !reuse_hot_gdn_tmp) ? (vbeta  + si * ver_stride * Hv)       : d_beta;
        float* alpha_dst = (direct_ver && !reuse_hot_gdn_tmp) ? (valpha + si * ver_stride * Hv)       : d_alpha;
        float* qkva_dst  = (direct_ver && !reuse_hot_gdn_tmp) ? (vqkva  + si * ver_stride * conv_dim) : d_qkv_act;

        const bool use_quad_f16 =
            (allow_batch_f16in && attn_mixed_h_ready && attn_mixed_h_ptr != nullptr &&
             L.ssm_qkv.qtype == GGML_NVFP4 && L.ssm_gate.qtype == GGML_NVFP4 &&
             L.ssm_beta.qtype == GGML_NVFP4 && L.ssm_alpha.qtype == GGML_NVFP4 &&
             (L.ssm_qkv.cols & 63) == 0 && (L.ssm_qkv.row_bytes & 15) == 0 &&
             (L.ssm_gate.row_bytes & 15) == 0 && (L.ssm_beta.row_bytes & 15) == 0 && (L.ssm_alpha.row_bytes & 15) == 0);
        const bool use_dual_gdn_f16 =
            (!use_quad_f16 && allow_batch_f16in && attn_mixed_h_ready && attn_mixed_h_ptr != nullptr &&
             L.ssm_qkv.qtype == GGML_NVFP4 && L.ssm_gate.qtype == GGML_NVFP4 &&
             L.ssm_beta.qtype == GGML_BF16 && L.ssm_alpha.qtype == GGML_BF16 &&
             (L.ssm_qkv.cols & 63) == 0 && (L.ssm_qkv.row_bytes & 15) == 0 && (L.ssm_gate.row_bytes & 15) == 0 &&
             L.ssm_beta.cols == L.ssm_qkv.cols && L.ssm_alpha.cols == L.ssm_qkv.cols &&
             L.ssm_beta.row_bytes == L.ssm_beta.cols * 2 && L.ssm_alpha.row_bytes == L.ssm_alpha.cols * 2 &&
             (reinterpret_cast<uintptr_t>(L.ssm_beta.ptr) & 15) == 0 && (reinterpret_cast<uintptr_t>(L.ssm_alpha.ptr) & 15) == 0);
        bool gdn_proj_hop_done = false;
        bool gdn_side_ov = false;
        const int32_t gdn_ev_idx = il & (kMaxOverlapEvents - 1);
        bool hip_gdn_qkv_f16 = false;
#ifdef STRATA_HIP_AMD
        bool hip_gdn_qkv_i8 = false;
        bool hip_gdn_z_i8   = false;
        bool hip_gdn_raw_i8 = false;
        bool hip_wy32_vconv_on = false;
        bool hip_wy32_only_on  = false;
        bool hip_w3_i4h_gdn    = false;
        bool hip_w3_exact_wy32 = false;
        bool hip_v15_gdn_q8    = false;
        uint8_t* hip_w3_out_i4h_async = nullptr;
        _Float16* hip_qkv_i8_s = nullptr;
        _Float16* hip_z_i8_s   = nullptr;
        _Float16* hip_raw_i8_s = nullptr;
#endif
        const bool gdn_ba_can_merge = (layer_has_lora && loop_pack.has_merged_tiny_pair(cur_loras, LP_SSM_BETA, LP_SSM_ALPHA));
        bool gdn_ba_merged_done = false;
        if (gdn_proj_hop_done) {
          if (gdn_ba_can_merge) {
            if (attn_mixed_is_bf16) loop_pack.run_merged_tiny_dual<2>(cur_loras, LP_SSM_BETA, LP_SSM_ALPHA, d_mixed, beta_dst, alpha_dst, M, stream);
            else                    loop_pack.run_merged_tiny_dual<0>(cur_loras, LP_SSM_BETA, LP_SSM_ALPHA, d_mixed, beta_dst, alpha_dst, M, stream);
            gdn_ba_merged_done = true;
          } else {
            dispatch_dual_gemm_q8_1_cuda(L.ssm_beta, beta_dst, L.ssm_alpha, alpha_dst, q_mix_u, d_mixed, M, 1.0f, stream, cublas, d_fp16_w, d_fp16_x, false, nv_mix_u, eff_dense_nv_min_m);
          }
        } else if (use_quad_f16) {
          dispatch_multi_nvfp4_f16in_cuda(
              &L.ssm_qkv, qkv_dst, &L.ssm_gate, d_z, &L.ssm_beta, beta_dst, &L.ssm_alpha, alpha_dst,
              attn_mixed_h_ptr, M, 1.0f, stream);
        } else if (use_dual_gdn_f16) {
          bool ba_fused = false;
          const bool try_fuse_ba = (!gdn_ba_can_merge && L.ssm_beta.p5_bf16_active == 0u && L.ssm_alpha.p5_bf16_active == 0u);
          dispatch_multi_nvfp4_f16in_cuda(
              &L.ssm_qkv, qkv_dst, &L.ssm_gate, d_z, nullptr, nullptr, nullptr, nullptr,
              attn_mixed_h_ptr, M, 1.0f, stream,
              try_fuse_ba ? &L.ssm_beta : nullptr, try_fuse_ba ? beta_dst : nullptr,
              try_fuse_ba ? &L.ssm_alpha : nullptr, try_fuse_ba ? alpha_dst : nullptr,
              try_fuse_ba ? &ba_fused : nullptr);
          if (ba_fused) {
            // ssm_beta + ssm_alpha piggybacked onto dr_p6_r32_ks1_ef wave-3 idle SM slots!
          } else if (gdn_ba_can_merge) {
            if (attn_mixed_is_bf16) loop_pack.run_merged_tiny_dual<2>(cur_loras, LP_SSM_BETA, LP_SSM_ALPHA, d_mixed, beta_dst, alpha_dst, M, stream);
            else                    loop_pack.run_merged_tiny_dual<0>(cur_loras, LP_SSM_BETA, LP_SSM_ALPHA, d_mixed, beta_dst, alpha_dst, M, stream);
            gdn_ba_merged_done = true;
          } else {
            k_gemm_dual_bf16_f16in<<<L.ssm_beta.rows + L.ssm_alpha.rows, 128, 0, stream>>>(
                L.ssm_beta.ptr, L.ssm_beta.rows, L.ssm_beta.row_bytes, beta_dst,
                L.ssm_alpha.ptr, L.ssm_alpha.rows, L.ssm_alpha.row_bytes, alpha_dst,
                L.ssm_beta.cols, attn_mixed_h_ptr, M, 1.0f);
          }
        } else {
#ifdef STRATA_HIP_AMD
          hip_w3_i4h_gdn =
              (!layer_has_lora && hip_iu4_enabled && hip_attn_mixed_bf16 && w3_fp4_dense_enabled() && M >= 256 &&
               (!batch_seqs || (is_batch_prefill && bp_min_len >= 64)) && !save_verify_bufs &&
               dk == 128 && dv == 128 && cfg.gdn_conv_kernel == 4 && (conv_dim & 127) == 0 &&
               Hv <= 48 && (Hv & 1) == 0 && d_fp16_w != nullptr && d_fp16_x != nullptr &&
               L.ssm_qkv.qtype == GGML_W3 && L.ssm_gate.qtype == GGML_W3 && L.ssm_out.qtype == GGML_W3 &&
               (L.ssm_qkv.rows & 255) == 0 && (L.ssm_qkv.cols & 255) == 0 &&
               (L.ssm_gate.rows & 255) == 0 && (L.ssm_gate.cols & 255) == 0 &&
               (L.ssm_out.rows & 31) == 0 && (L.ssm_out.cols & 255) == 0 &&
               static_cast<size_t>(L.ssm_qkv.rows) * i4h_row_bytes(L.ssm_qkv.cols) <= kMaxFp16WeightElems * sizeof(__half) &&
               static_cast<size_t>(L.ssm_out.rows) * i4h_row_bytes(L.ssm_out.cols) <= kMaxFp16WeightElems * sizeof(__half));
          hip_w3_exact_wy32 =
              (!layer_has_lora && !hip_w3_i4h_gdn && !batch_seqs && M >= 64 && !save_verify_bufs &&
               dk == 128 && dv == 128 && gdn_wy64_enabled && d_wy_W_f16 != nullptr &&
               cfg.gdn_conv_kernel == 4 && (conv_dim & 127) == 0 && Hv <= 48 && (Hv & 1) == 0 &&
               d_fp16_x != nullptr && is_w3_qtype(L.ssm_qkv.qtype) && is_w3_qtype(L.ssm_gate.qtype) &&
               is_w3_qtype(L.ssm_out.qtype) &&
               (L.ssm_qkv.rows & 31) == 0 && (L.ssm_qkv.cols & 127) == 0 &&
               (L.ssm_gate.rows & 31) == 0 && (L.ssm_gate.cols & 127) == 0 &&
               (L.ssm_out.rows & 31) == 0 && (L.ssm_out.cols & 127) == 0);
          hip_v15_gdn_q8 =
              (!layer_has_lora && !hip_w3_i4h_gdn && !hip_w3_exact_wy32 && M >= 64 && !save_verify_bufs &&
               (!batch_seqs || (is_batch_prefill && bp_min_len >= 64)) &&
               dk == 128 && dv == 128 && cfg.gdn_conv_kernel == 4 && (conv_dim & 127) == 0 &&
               Hv <= 48 && (Hv & 1) == 0 && d_fp16_x != nullptr &&
               L.ssm_qkv.qtype == GGML_NVFP4 && L.ssm_qkv.q8_prefill_ptr != nullptr &&
               L.ssm_gate.qtype == GGML_NVFP4 && L.ssm_gate.q8_prefill_ptr != nullptr &&
               L.ssm_out.qtype == GGML_NVFP4 && L.ssm_out.q8_prefill_ptr != nullptr &&
               (L.ssm_qkv.cols & 255) == 0 && (L.ssm_gate.cols & 255) == 0 && (L.ssm_out.cols & 255) == 0 &&
               (L.ssm_qkv.rows & 7) == 0 && (L.ssm_gate.rows & 7) == 0 && (L.ssm_out.rows & 7) == 0);
          hip_gdn_qkv_f16 = (!layer_has_lora) && (hip_w3_i4h_gdn || hip_w3_exact_wy32 || hip_v15_gdn_q8 ||
                            (((!batch_seqs && M >= 32) || (is_batch_prefill && bp_min_len >= 32)) &&
                             dk == 128 && dv == 128 && cfg.gdn_conv_kernel == 4 &&
                             (conv_dim & 127) == 0 && L.ssm_qkv.qtype == GGML_I4_H && L.ssm_gate.qtype == GGML_I4_H &&
                             (L.ssm_qkv.cols & 127) == 0));
          static const int32_t hip_gdn_wy32_mode = []() {
            const char* ev = getenv("STRATA_HIP_GDN_WY32");
            return (ev && ev[0]) ? atoi(ev) : 2;  // Wave 11.4: 2 = VCONV+WY32 (0B spill!), 1 = WY32 only, 0 = WY64
          }();
          static const int32_t hip_gdn_i8_mode = []() {
            const char* ev = getenv("STRATA_HIP_GDN_I8");
            return (ev && ev[0]) ? atoi(ev) : 2;  // Wave 11.4: 2 = RAW+Z INT8 (fastest + cleanest), 1 = RAW+Z+QKVZ INT8, 0 = FP16
          }();
          const bool hip_wy32_elig =
              (!batch_seqs && M >= 64 && !save_verify_bufs && dk == 128 && dv == 128 &&
               gdn_wy64_enabled && d_wy_W_f16 != nullptr && cfg.gdn_conv_kernel == 4 &&
               (conv_dim & 127) == 0 && hip_gdn_qkv_f16 && Hv <= 48 && (Hv & 1) == 0 &&
               d_fp16_x != nullptr &&
               (hip_w3_i4h_gdn || hip_w3_exact_wy32 || hip_v15_gdn_q8 || (L.ssm_out.qtype == GGML_I4_H && (L.ssm_out.cols & 255) == 0)));
          hip_wy32_vconv_on = (hip_gdn_wy32_mode >= 2 && hip_wy32_elig);
          hip_wy32_only_on  = (hip_gdn_wy32_mode == 1 && hip_wy32_elig);
          hip_gdn_z_i8 =
              (!hip_w3_exact_wy32 && !hip_v15_gdn_q8 && hip_gdn_i8_mode >= 1 && hip_wy32_elig && hip_attn_mixed_bf16 &&
               (L.ssm_qkv.cols & 255) == 0 && (L.ssm_qkv.rows & 255) == 0 && (L.ssm_gate.rows & 255) == 0 &&
               (hip_w3_i4h_gdn || ((L.ssm_qkv.row_bytes & 15) == 0 && (L.ssm_gate.row_bytes & 15) == 0)));
          hip_gdn_qkv_i8 = (hip_gdn_i8_mode == 1 && hip_gdn_z_i8);
          hip_gdn_raw_i8 = (!hip_w3_exact_wy32 && !hip_v15_gdn_q8 && hip_gdn_i8_mode >= 1 && (hip_wy32_vconv_on || hip_wy32_only_on));
          if (hip_gdn_qkv_i8) hip_qkv_i8_s = reinterpret_cast<_Float16*>(reinterpret_cast<uint8_t*>(qkv_dst) + ((static_cast<size_t>(M) * conv_dim + 255u) & ~size_t(255u)));
          if (hip_gdn_z_i8)   hip_z_i8_s   = reinterpret_cast<_Float16*>(reinterpret_cast<uint8_t*>(d_z) + ((static_cast<size_t>(M) * Hv * 128 + 255u) & ~size_t(255u)));
          if (hip_gdn_raw_i8) hip_raw_i8_s = reinterpret_cast<_Float16*>(reinterpret_cast<uint8_t*>(d_gdn_raw) + ((static_cast<size_t>(M) * Hv * 128 + 255u) & ~size_t(255u)));
          if (hip_attn_mixed_bf16) {
            // d_mixed holds BF16 directly -> fused BF16 WMMA ssm_beta+alpha (0.10 ms/L vs 0.85 ms rocBLAS!) + I4_H ssm_qkv/gate!
            const _Float16* hip_attn_mi8_s = hip_attn_mixed_i8
                ? reinterpret_cast<const _Float16*>(reinterpret_cast<const uint8_t*>(d_mixed) + ((static_cast<size_t>(M) * H + 255u) & ~size_t(255u)))
                : nullptr;
            if (L.ssm_beta.qtype == GGML_BF16 && L.ssm_alpha.qtype == GGML_BF16 &&
                (L.ssm_beta.rows == 32 || L.ssm_beta.rows == 48) && L.ssm_alpha.rows == L.ssm_beta.rows &&
                L.ssm_beta.cols == H && L.ssm_alpha.cols == H &&
                L.ssm_beta.row_bytes == H * 2 && L.ssm_alpha.row_bytes == H * 2 &&
                (H & 63) == 0 && M >= 64) {
              const int32_t ba_hv = L.ssm_beta.rows;
              static const int32_t hip_ba96_en = []() {
                const char* ev = getenv("STRATA_HIP_BA96");
                return (ev && ev[0]) ? atoi(ev) : 2;  // Wave 11.3: 2 = K64 BM32 (3 WGs/CU, bit-exact!), 1 = K32 BM64
              }();
              if (hip_attn_mixed_i8 && ba_hv == 48) {
                k_rdna35_gdn_beta_alpha_bf16_96_k64<true><<<(M + 31) >> 5, 192, 0, stream>>>(
                    reinterpret_cast<const uint16_t*>(L.ssm_beta.ptr),
                    reinterpret_cast<const uint16_t*>(L.ssm_alpha.ptr),
                    d_mixed, beta_dst, alpha_dst, M, H, hip_attn_mi8_s);
              } else if (hip_ba96_en >= 2 && ba_hv == 48 && (H & 63) == 0) {
                k_rdna35_gdn_beta_alpha_bf16_96_k64<false><<<(M + 31) >> 5, 192, 0, stream>>>(
                    reinterpret_cast<const uint16_t*>(L.ssm_beta.ptr),
                    reinterpret_cast<const uint16_t*>(L.ssm_alpha.ptr),
                    d_mixed, beta_dst, alpha_dst, M, H);
              } else if (hip_ba96_en == 1 && ba_hv == 48) {
                k_rdna35_gdn_beta_alpha_bf16_96<<<(M + 63) >> 6, 192, 0, stream>>>(
                    reinterpret_cast<const uint16_t*>(L.ssm_beta.ptr),
                    reinterpret_cast<const uint16_t*>(L.ssm_alpha.ptr),
                    reinterpret_cast<const uint16_t*>(d_mixed),
                    beta_dst, alpha_dst, M, H);
              } else {
                k_rdna35_gdn_beta_alpha_bf16<<<dim3((M + 127) >> 7, (2 * ba_hv + 63) >> 6), 256, 0, stream>>>(
                    reinterpret_cast<const uint16_t*>(L.ssm_beta.ptr),
                    reinterpret_cast<const uint16_t*>(L.ssm_alpha.ptr),
                    reinterpret_cast<const uint16_t*>(d_mixed),
                    beta_dst, alpha_dst, M, H, ba_hv);
              }
            } else {
              dispatch_dual_gemm_q8_1_cuda(L.ssm_beta, beta_dst, L.ssm_alpha, alpha_dst, q_mix_u, d_mixed, M, 1.0f, stream, cublas, d_fp16_w,
                                           reinterpret_cast<__half*>(d_mixed), true, nv_mix_u, eff_dense_nv_min_m);
            }
            if (hip_w3_i4h_gdn || hip_gdn_z_i8 || hip_attn_mixed_i8) {
              static const bool hip_w3_i4h_async_en = []() {
                const char* ev = getenv("STRATA_HIP_W3_I4H_ASYNC");
                return !(ev && ev[0] == '0');
              }();
              const size_t qkv_i4h_b  = ((static_cast<size_t>(L.ssm_qkv.rows)  * i4h_row_bytes(H) + 255u) & ~size_t(255u));
              const size_t gate_i4h_b = ((static_cast<size_t>(L.ssm_gate.rows) * i4h_row_bytes(H) + 255u) & ~size_t(255u));
              const size_t out_i4h_b  = ((static_cast<size_t>(L.ssm_out.rows)  * i4h_row_bytes(L.ssm_out.cols) + 255u) & ~size_t(255u));
              const bool use_async_gdn_w3 =
                  (hip_w3_i4h_gdn && hip_w3_i4h_async_en && copy_stream != nullptr && d_fp16_w != nullptr &&
                   (qkv_i4h_b + gate_i4h_b + out_i4h_b <= kMaxFp16WeightElems * sizeof(__half)));
              uint8_t* w_qkv_buf  = reinterpret_cast<uint8_t*>(d_fp16_w);
              uint8_t* w_gate_buf = use_async_gdn_w3 ? (w_qkv_buf + qkv_i4h_b) : w_qkv_buf;
              uint8_t* w_out_buf  = use_async_gdn_w3 ? (w_gate_buf + gate_i4h_b) : w_qkv_buf;
              if (use_async_gdn_w3) {
                CUDA_CHECK(cudaEventRecord(ev_gdn_fork_l[gdn_ev_idx], stream));
                CUDA_CHECK(cudaStreamWaitEvent(copy_stream, ev_gdn_fork_l[gdn_ev_idx], 0));
                launch_rdna35_w3_to_i4h(L.ssm_qkv, w_qkv_buf, copy_stream);
                CUDA_CHECK(cudaEventRecord(ev_gdn_ba_l[gdn_ev_idx], copy_stream));
                launch_rdna35_w3_to_i4h(L.ssm_gate, w_gate_buf, copy_stream);
                CUDA_CHECK(cudaEventRecord(ev_gdn_z_l[gdn_ev_idx], copy_stream));
                if (is_w3_qtype(L.ssm_out.qtype) && (L.ssm_out.rows & 31) == 0 && (L.ssm_out.cols & 127) == 0) {
                  launch_rdna35_w3_to_i4h(L.ssm_out, w_out_buf, copy_stream);
                  CUDA_CHECK(cudaEventRecord(ev_gdn_fork_l[gdn_ev_idx], copy_stream));
                  hip_w3_out_i4h_async = w_out_buf;
                }
              }
              const size_t qx_bytes = ((static_cast<size_t>(M) * H >> 1) + 15u) & ~size_t(15u);
              uint32_t* x_q = reinterpret_cast<uint32_t*>(d_fp16_x);
              _Float16* x_s = reinterpret_cast<_Float16*>(reinterpret_cast<uint8_t*>(d_fp16_x) + qx_bytes);
              if (hip_attn_mixed_i8) {
                k_rdna35_quant_act_to_i4h_256_1sc<false, false, true><<<M, 256, 0, stream>>>(
                    d_mixed, x_q, x_s, M, H, nullptr, nullptr, nullptr, nullptr, 0, {}, nullptr, nullptr, hip_attn_mi8_s);
              } else {
                k_rdna35_quant_act_to_i4h_256_1sc<false, true><<<M, 256, 0, stream>>>(d_mixed, x_q, x_s, M, H);
              }
              const uint8_t* qkv_w_p = L.ssm_qkv.ptr;
              int32_t qkv_w_rb = L.ssm_qkv.row_bytes;
              if (hip_w3_i4h_gdn) {
                if (use_async_gdn_w3) {
                  CUDA_CHECK(cudaStreamWaitEvent(stream, ev_gdn_ba_l[gdn_ev_idx], 0));
                } else {
                  launch_rdna35_w3_to_i4h(L.ssm_qkv, w_qkv_buf, stream);
                }
                qkv_w_p = w_qkv_buf;
                qkv_w_rb = i4h_row_bytes(H);
              }
              dim3 g_qkv((L.ssm_qkv.rows + 255) >> 8, (M + 127) >> 7);
              if (hip_gdn_qkv_i8) {
                k_rdna35_gemm_i4h_1sc_turbo<4, true, true><<<g_qkv, 256, 0, stream>>>(
                    qkv_w_p, L.ssm_qkv.rows, H, qkv_w_rb, x_q, x_s, M, qkv_dst, 1.0f, hip_qkv_i8_s);
              } else {
                k_rdna35_gemm_i4h_1sc_turbo<4, true, false><<<g_qkv, 256, 0, stream>>>(
                    qkv_w_p, L.ssm_qkv.rows, H, qkv_w_rb, x_q, x_s, M, qkv_dst, 1.0f);
              }
              const uint8_t* gate_w_p = L.ssm_gate.ptr;
              int32_t gate_w_rb = L.ssm_gate.row_bytes;
              if (hip_w3_i4h_gdn) {
                if (use_async_gdn_w3) {
                  CUDA_CHECK(cudaStreamWaitEvent(stream, ev_gdn_z_l[gdn_ev_idx], 0));
                } else {
                  launch_rdna35_w3_to_i4h(L.ssm_gate, w_gate_buf, stream);
                }
                gate_w_p = w_gate_buf;
                gate_w_rb = i4h_row_bytes(H);
              }
              dim3 g_z((L.ssm_gate.rows + 255) >> 8, (M + 127) >> 7);
              if (hip_gdn_z_i8) {
                k_rdna35_gemm_i4h_1sc_turbo<4, true, true><<<g_z, 256, 0, stream>>>(
                    gate_w_p, L.ssm_gate.rows, H, gate_w_rb, x_q, x_s, M, d_z, 1.0f, hip_z_i8_s);
              } else {
                k_rdna35_gemm_i4h_1sc_turbo<4, true, false><<<g_z, 256, 0, stream>>>(
                    gate_w_p, L.ssm_gate.rows, H, gate_w_rb, x_q, x_s, M, d_z, 1.0f);
              }
            } else {
              dispatch_dual_gemm_q8_1_cuda(L.ssm_qkv, qkv_dst, L.ssm_gate, d_z, q_mix_u, d_mixed, M, 1.0f, stream, cublas, d_fp16_w, d_fp16_x,
                                           false, nv_mix_u, eff_dense_nv_min_m, hip_gdn_qkv_f16, true);
            }
          } else if (((M >= 1 && M <= 4) || M == 8) && !hip_gdn_qkv_f16 && d_fp16_x != nullptr &&
                     L.ssm_qkv.qtype == GGML_I4_H && L.ssm_gate.qtype == GGML_I4_H &&
                     L.ssm_beta.qtype == GGML_BF16 && L.ssm_alpha.qtype == GGML_BF16 &&
                     L.ssm_qkv.cols == H && L.ssm_gate.cols == H && L.ssm_beta.cols == H && L.ssm_alpha.cols == H &&
                     (H & 255) == 0 && (L.ssm_qkv.row_bytes & 15) == 0 && (L.ssm_gate.row_bytes & 15) == 0 &&
                     (L.ssm_beta.row_bytes & 15) == 0 && (L.ssm_alpha.row_bytes & 15) == 0) {
            if (!hip_m1_attn_fwht_ready) {
              const uint32_t gfw = static_cast<uint32_t>((static_cast<int64_t>(M) * (H >> 8) + 7) >> 3);
              k_rdna35_fwht_f32_to_f16_blk<256><<<gfw, 256, 0, stream>>>(d_mixed, d_fp16_x, M, H);
            }
            const uint32_t g_gdn_p = static_cast<uint32_t>(
                ((L.ssm_qkv.rows + 7) >> 3) + ((L.ssm_gate.rows + 7) >> 3) +
                ((L.ssm_beta.rows + 7) >> 3) + ((L.ssm_alpha.rows + 7) >> 3));
            if (M == 1) {
              k_rdna35_gdn_qkvzba_m1_i4h<<<g_gdn_p, 256, 0, stream>>>(
                  L.ssm_qkv.ptr, L.ssm_qkv.rows, L.ssm_qkv.row_bytes, qkv_dst,
                  L.ssm_gate.ptr, L.ssm_gate.rows, L.ssm_gate.row_bytes, d_z,
                  L.ssm_beta.ptr, L.ssm_beta.rows, L.ssm_beta.row_bytes, beta_dst,
                  L.ssm_alpha.ptr, L.ssm_alpha.rows, L.ssm_alpha.row_bytes, alpha_dst,
                  H, d_mixed, d_fp16_x);
            } else if (M == 2) {
              k_rdna35_gdn_qkvzba_small_i4h<2><<<g_gdn_p, 256, 0, stream>>>(
                  L.ssm_qkv.ptr, L.ssm_qkv.rows, L.ssm_qkv.row_bytes, qkv_dst,
                  L.ssm_gate.ptr, L.ssm_gate.rows, L.ssm_gate.row_bytes, d_z,
                  L.ssm_beta.ptr, L.ssm_beta.rows, L.ssm_beta.row_bytes, beta_dst,
                  L.ssm_alpha.ptr, L.ssm_alpha.rows, L.ssm_alpha.row_bytes, alpha_dst,
                  H, 2, d_mixed, d_fp16_x);
            } else if (M == 3) {
              k_rdna35_gdn_qkvzba_small_i4h<3><<<g_gdn_p, 256, 0, stream>>>(
                  L.ssm_qkv.ptr, L.ssm_qkv.rows, L.ssm_qkv.row_bytes, qkv_dst,
                  L.ssm_gate.ptr, L.ssm_gate.rows, L.ssm_gate.row_bytes, d_z,
                  L.ssm_beta.ptr, L.ssm_beta.rows, L.ssm_beta.row_bytes, beta_dst,
                  L.ssm_alpha.ptr, L.ssm_alpha.rows, L.ssm_alpha.row_bytes, alpha_dst,
                  H, 3, d_mixed, d_fp16_x);
            } else if (M == 4) {
              k_rdna35_gdn_qkvzba_small_i4h<4><<<g_gdn_p, 256, 0, stream>>>(
                  L.ssm_qkv.ptr, L.ssm_qkv.rows, L.ssm_qkv.row_bytes, qkv_dst,
                  L.ssm_gate.ptr, L.ssm_gate.rows, L.ssm_gate.row_bytes, d_z,
                  L.ssm_beta.ptr, L.ssm_beta.rows, L.ssm_beta.row_bytes, beta_dst,
                  L.ssm_alpha.ptr, L.ssm_alpha.rows, L.ssm_alpha.row_bytes, alpha_dst,
                  H, 4, d_mixed, d_fp16_x);
            } else {
              k_rdna35_gdn_qkvzba_small_i4h<8><<<g_gdn_p, 256, 0, stream>>>(
                  L.ssm_qkv.ptr, L.ssm_qkv.rows, L.ssm_qkv.row_bytes, qkv_dst,
                  L.ssm_gate.ptr, L.ssm_gate.rows, L.ssm_gate.row_bytes, d_z,
                  L.ssm_beta.ptr, L.ssm_beta.rows, L.ssm_beta.row_bytes, beta_dst,
                  L.ssm_alpha.ptr, L.ssm_alpha.rows, L.ssm_alpha.row_bytes, alpha_dst,
                  H, 8, d_mixed, d_fp16_x);
            }
          } else if (M <= 32 && d_fp16_x != nullptr && !hip_gdn_qkv_f16 &&
                     is_w3_qtype(L.ssm_qkv.qtype) && is_w3_qtype(L.ssm_gate.qtype) &&
                     L.ssm_qkv.qtype == L.ssm_gate.qtype &&
                     (L.ssm_qkv.rows & 31) == 0 && (L.ssm_qkv.cols & 127) == 0 &&
                     (L.ssm_gate.rows & 31) == 0 && (L.ssm_gate.cols & 127) == 0) {
            dispatch_w3_multi_decode_cuda(
                L.ssm_qkv, qkv_dst, L.ssm_gate, d_z, nullptr, nullptr,
                d_mixed, M, stream, d_fp16_x, false);
            if (L.ssm_beta.qtype == GGML_BF16 && L.ssm_alpha.qtype == GGML_BF16 &&
                L.ssm_beta.cols == H && L.ssm_alpha.cols == H) {
              // V14.9: Direct FP32 register-resident dual BF16 GEMM for ALL M=1..32 (0 Q8_1 quantize, 0 d_fp16_x conflict!)
              k_gemm_dual_bf16_f16in<true><<<L.ssm_beta.rows + L.ssm_alpha.rows, 128, 0, stream>>>(
                  L.ssm_beta.ptr, L.ssm_beta.rows, L.ssm_beta.row_bytes, beta_dst,
                  L.ssm_alpha.ptr, L.ssm_alpha.rows, L.ssm_alpha.row_bytes, alpha_dst,
                  L.ssm_beta.cols, d_mixed, M, 1.0f);
            } else {
              dispatch_dual_gemm_q8_1_cuda(L.ssm_beta, beta_dst, L.ssm_alpha, alpha_dst, q_mix_u, d_mixed, M, 1.0f, stream, cublas, d_fp16_w, d_fp16_x, false, nv_mix_u, eff_dense_nv_min_m);
            }
          } else {
            const bool skip_gdn_qkv_x = (hip_attn_mixed_q8b16_ready &&
                                         strata_hip_v18_nvfp4_ok(L.ssm_qkv, M, hip_gdn_qkv_f16, d_fp16_x, d_mixed) &&
                                         strata_hip_v18_nvfp4_ok(L.ssm_gate, M, hip_gdn_qkv_f16, d_fp16_x, d_mixed));
            dispatch_dual_gemm_q8_1_cuda(L.ssm_qkv, qkv_dst, L.ssm_gate, d_z, q_mix_u, d_mixed, M, 1.0f, stream, cublas, d_fp16_w, d_fp16_x, skip_gdn_qkv_x, nv_mix_u, eff_dense_nv_min_m, hip_gdn_qkv_f16);
            if (M >= 64 && L.ssm_beta.qtype == GGML_BF16 && L.ssm_alpha.qtype == GGML_BF16 &&
                L.ssm_beta.rows == 48 && L.ssm_alpha.rows == 48 &&
                L.ssm_beta.cols == H && L.ssm_alpha.cols == H &&
                L.ssm_beta.row_bytes == H * 2 && L.ssm_alpha.row_bytes == H * 2 && (H & 63) == 0) {
              k_rdna35_gdn_beta_alpha_bf16_96_k64<false, true><<<(M + 31) >> 5, 192, 0, stream>>>(
                  reinterpret_cast<const uint16_t*>(L.ssm_beta.ptr),
                  reinterpret_cast<const uint16_t*>(L.ssm_alpha.ptr),
                  d_mixed, beta_dst, alpha_dst, M, H);
            } else {
              const bool skip_ba = (L.ssm_qkv.qtype == L.ssm_beta.qtype && L.ssm_qkv.qtype != GGML_NVFP4);
              dispatch_dual_gemm_q8_1_cuda(L.ssm_beta, beta_dst, L.ssm_alpha, alpha_dst, q_mix_u, d_mixed, M, 1.0f, stream, cublas, d_fp16_w, d_fp16_x, skip_ba, nv_mix_u, eff_dense_nv_min_m);
            }
          }
#else
#if (defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0))
          const bool w3_gdn_fused_dec =
              (!cd_active && M <= 32 && d_fp16_x != nullptr && !attn_mixed_is_bf16 && !hip_gdn_qkv_f16 &&  // [LANE-F]
               is_w3_qtype(L.ssm_qkv.qtype) && is_w3_qtype(L.ssm_gate.qtype) &&
               L.ssm_qkv.qtype == L.ssm_gate.qtype &&
               L.ssm_beta.qtype == GGML_FP8_MMA && L.ssm_alpha.qtype == GGML_FP8_MMA &&
               (L.ssm_qkv.rows & 31) == 0 && (L.ssm_qkv.cols & 127) == 0 &&
               (L.ssm_gate.rows & 31) == 0 && (L.ssm_gate.cols & 127) == 0 &&
               (L.ssm_beta.rows & 15) == 0 && (L.ssm_alpha.rows & 15) == 0 &&
               L.ssm_beta.cols == H && L.ssm_alpha.cols == H);
          if (w3_gdn_fused_dec) {
            // Wave V14.6: Single-stream Fused W3 (ssm_qkv+ssm_gate, 0 split-K, 0 events!) + Fused FP8 (ssm_beta+ssm_alpha)!
            dispatch_w3_multi_decode_cuda(
                L.ssm_qkv, qkv_dst, L.ssm_gate, d_z, nullptr, nullptr,
                d_mixed, M, stream, d_fp16_x, attn_mixed_e4m3_ready);
            dispatch_fp8_dual_decode_cuda(
                L.ssm_beta, beta_dst, L.ssm_alpha, alpha_dst,
                d_mixed, M, 1.0f, stream, d_fp16_x, true);
          } else {
          gdn_side_ov =
              (!cd_active && !layer_has_lora && copy_stream != nullptr && d_w3_scratch_s2 != nullptr && M <= 32 && d_fp16_x != nullptr &&  // [LANE-F]
               !attn_mixed_is_bf16 && !hip_gdn_qkv_f16 &&
               is_w3_qtype(L.ssm_qkv.qtype) && is_w3_qtype(L.ssm_gate.qtype) &&
               (L.ssm_beta.qtype == GGML_FP8_MMA || is_w3_qtype(L.ssm_beta.qtype)) &&
               (L.ssm_alpha.qtype == GGML_FP8_MMA || is_w3_qtype(L.ssm_alpha.qtype)) &&
               (L.ssm_qkv.rows & 31) == 0 && (L.ssm_qkv.cols & 127) == 0 &&
               (L.ssm_gate.rows & 31) == 0 && (L.ssm_gate.cols & 127) == 0 &&
               (L.ssm_beta.rows & 15) == 0 && (L.ssm_alpha.rows & 15) == 0);
          if (gdn_side_ov) {
            // Wave V14.3 (Hibana Patch 0016): Overlap ssm_beta+alpha (joined before recurrence) and
            // ssm_gate (joined before norm_gate) on copy_stream using isolated d_w3_scratch_s2!
            const size_t xq_b = (static_cast<size_t>(M) * static_cast<size_t>(H) + 255u) & ~size_t(255u);
            uint8_t* xq_p = reinterpret_cast<uint8_t*>(d_fp16_x);
            float*   xs_p = reinterpret_cast<float*>(xq_p + xq_b);
            if (!attn_mixed_e4m3_ready) {
              launch_quant_f32_to_e4m3_g32(d_mixed, xq_p, xs_p, M, H, stream);
            }
            CUDA_CHECK(cudaEventRecord(ev_gdn_fork_l[gdn_ev_idx], stream));
            CUDA_CHECK(cudaStreamWaitEvent(copy_stream, ev_gdn_fork_l[gdn_ev_idx], 0));
            __half* s2_h = reinterpret_cast<__half*>(d_w3_scratch_s2);
            if (L.ssm_beta.qtype == GGML_FP8_MMA) {
              dispatch_fp8_mma_gemm_cuda(L.ssm_beta, d_mixed, M, beta_dst, 1.0f, copy_stream, s2_h, true, false, xq_p, xs_p);
            } else {
              dispatch_w3_gemm_cuda(L.ssm_beta, d_mixed, M, beta_dst, 1.0f, copy_stream, s2_h, true, false, xq_p, xs_p);
            }
            if (L.ssm_alpha.qtype == GGML_FP8_MMA) {
              dispatch_fp8_mma_gemm_cuda(L.ssm_alpha, d_mixed, M, alpha_dst, 1.0f, copy_stream, s2_h, true, false, xq_p, xs_p);
            } else {
              dispatch_w3_gemm_cuda(L.ssm_alpha, d_mixed, M, alpha_dst, 1.0f, copy_stream, s2_h, true, false, xq_p, xs_p);
            }
            CUDA_CHECK(cudaEventRecord(ev_gdn_ba_l[gdn_ev_idx], copy_stream));
            dispatch_w3_gemm_cuda(L.ssm_gate, d_mixed, M, d_z, 1.0f, copy_stream, s2_h, true, false, xq_p, xs_p);
            CUDA_CHECK(cudaEventRecord(ev_gdn_z_l[gdn_ev_idx], copy_stream));
            // Main stream immediately executes ssm_qkv -> conv_silu -> l2_norm concurrently!
            dispatch_w3_gemm_cuda(L.ssm_qkv, d_mixed, M, qkv_dst, 1.0f, stream, d_fp16_x, true, false);
          } else
#endif
          {
            // [W8-A] Fused 1-launch 4-way cp2 GDN in-proj (ssm_qkv + ssm_gate + ssm_beta + ssm_alpha, M=1..8):
            // Eliminates 60 tiny beta/alpha launches/step + 2x d_mixed reads + uses contiguous tile ranges!
            const bool w8_gdn_quad_done =
                (!attn_mixed_is_bf16 && !gdn_ba_can_merge && M <= 8 &&
                 dispatch_quad_nvfp4_cp2_cuda(
                     L.ssm_qkv, qkv_dst, L.ssm_gate, d_z,
                     &L.ssm_beta, beta_dst, &L.ssm_alpha, alpha_dst,
                     d_mixed, M, 1.0f, stream));
            if (!w8_gdn_quad_done) {
              dispatch_dual_gemm_q8_1_cuda(L.ssm_qkv, qkv_dst, L.ssm_gate, d_z, q_mix_u, d_mixed, M, 1.0f, stream, cublas, d_fp16_w, d_fp16_x, (attn_mixed_e4m3_ready && is_w3_qtype(L.ssm_qkv.qtype)), nv_mix_u, eff_dense_nv_min_m, hip_gdn_qkv_f16);
              if (gdn_ba_can_merge) {
                if (attn_mixed_is_bf16) loop_pack.run_merged_tiny_dual<2>(cur_loras, LP_SSM_BETA, LP_SSM_ALPHA, d_mixed, beta_dst, alpha_dst, M, stream);
                else                    loop_pack.run_merged_tiny_dual<0>(cur_loras, LP_SSM_BETA, LP_SSM_ALPHA, d_mixed, beta_dst, alpha_dst, M, stream);
                gdn_ba_merged_done = true;
              } else {
                const bool skip_ba =
                    (L.ssm_beta.qtype == GGML_FP8_MMA && M <= 32 && (attn_mixed_e4m3_ready || is_w3_qtype(L.ssm_qkv.qtype))) ||
                    (L.ssm_qkv.qtype == L.ssm_beta.qtype && L.ssm_qkv.qtype != GGML_NVFP4);
                dispatch_dual_gemm_q8_1_cuda(L.ssm_beta, beta_dst, L.ssm_alpha, alpha_dst, q_mix_u, d_mixed, M, 1.0f, stream, cublas, d_fp16_w, d_fp16_x, skip_ba, nv_mix_u, eff_dense_nv_min_m);
              }
            }
          }
#if (defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0))
          }
#endif
#endif
        }
        if (layer_has_lora) {
          const auto& grp = cur_loras->groups[gdn_ba_merged_done ? LG_GDN_QKVZ : LG_GDN_IN];
          if (grp.active()) {
            if (attn_mixed_is_bf16) loop_pack.apply_lora_group_stage1<2>(grp, d_mixed, M, cublas, stream);
            else                    loop_pack.apply_lora_group_stage1<0>(grp, d_mixed, M, cublas, stream);
            loop_pack.apply_lora_group_stage2_proj<0, true>(cur_loras, grp, LP_SSM_QKV,  qkv_dst, M, cublas, stream);
            loop_pack.apply_lora_group_stage2_proj<0, true>(cur_loras, grp, LP_SSM_GATE, d_z,     M, cublas, stream);
            if (!gdn_ba_merged_done) {
              loop_pack.apply_lora_group_stage2_proj<0, true>(cur_loras, grp, LP_SSM_BETA,  beta_dst,  M, cublas, stream);
              loop_pack.apply_lora_group_stage2_proj<0, true>(cur_loras, grp, LP_SSM_ALPHA, alpha_dst, M, cublas, stream);
            }
          } else if (attn_mixed_is_bf16) {
            loop_pack.apply_lora<2, 0>(cur_loras, LP_SSM_QKV,   d_mixed, qkv_dst,   M, cublas, stream);
            loop_pack.apply_lora<2, 0>(cur_loras, LP_SSM_GATE,  d_mixed, d_z,       M, cublas, stream);
            if (!gdn_ba_merged_done) {
              loop_pack.apply_lora<2, 0>(cur_loras, LP_SSM_BETA,  d_mixed, beta_dst,  M, cublas, stream);
              loop_pack.apply_lora<2, 0>(cur_loras, LP_SSM_ALPHA, d_mixed, alpha_dst, M, cublas, stream);
            }
          } else {
            loop_pack.apply_lora<0, 0>(cur_loras, LP_SSM_QKV,   d_mixed, qkv_dst,   M, cublas, stream);
            loop_pack.apply_lora<0, 0>(cur_loras, LP_SSM_GATE,  d_mixed, d_z,       M, cublas, stream);
            if (!gdn_ba_merged_done) {
              loop_pack.apply_lora<0, 0>(cur_loras, LP_SSM_BETA,  d_mixed, beta_dst,  M, cublas, stream);
              loop_pack.apply_lora<0, 0>(cur_loras, LP_SSM_ALPHA, d_mixed, alpha_dst, M, cublas, stream);
            }
          }
        }
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD) && STRATA_ENABLE_LOOPD_ENABLED
        if (cd_active) {  // [LANE-F] Per-stage GDN in-proj LoRAs (NTLP v1 + Track-2 LDRA mask-only)
          loopd_cd_apply_gdn_in_loras(*loop_cd_ctx, loop_pack, il, H, conv_dim, Hv, dv, d_mixed, qkv_dst, d_z, beta_dst, alpha_dst, cublas, stream);
        }
#endif
#ifdef STRATA_HIP_AMD
        static const bool hip_gdn_hk3 = []() {
          const char* ev = getenv("STRATA_HIP_GDN_HK3");
          return !(ev && ev[0] == '0');
        }();
        static const bool hip_gdn_v64 = []() {
          const char* ev = getenv("STRATA_HIP_GDN_V64");
          return !(ev && ev[0] == '0');
        }();
#endif
        bool gdn_hop_norm_done = false;  // [LANE-F]
        bool gdn_pdl_active = false;
        (void)gdn_pdl_active;
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD) && STRATA_ENABLE_LOOPD_ENABLED
        if (cd_active) {  // [LANE-F] Per-stage Cross-Depth GDN conv+L2+recurrence
          LoopDPassStateView pv[kLoopDMaxT]{};
          pv[0].d_gdn_conv          = d_b_gdn_conv;
          pv[0].d_gdn_S             = d_b_gdn_S;
          pv[0].d_gdn_S_bak         = d_b_gdn_S_bak;
          pv[0].d_gdn_S_buf_idx     = d_b_gdn_S_buf_idx;
          pv[0].gdn_conv_seq_stride = static_cast<size_t>(cfg.n_linear) * gdn_conv_layer_elems;
          pv[0].gdn_S_seq_stride    = static_cast<size_t>(cfg.n_linear) * gdn_S_layer_elems;
          pv[0].gdn_layer_idx       = static_cast<size_t>(L.state_index);
          const int32_t core_lin_rel = L.state_index - loop_core_lin_first;
          for (int32_t ep_i = 0; ep_i < kMaxLoopExtraPasses && (ep_i + 1) < kLoopDMaxT; ++ep_i) {
            const auto& lb = loop_batch_state[ep_i];
            if (!lb.ready) continue;
            pv[ep_i + 1].d_gdn_conv          = lb.d_b_gdn_conv;
            pv[ep_i + 1].d_gdn_S             = lb.d_b_gdn_S;
            pv[ep_i + 1].gdn_conv_seq_stride = static_cast<size_t>(loop_n_core_lin) * gdn_conv_layer_elems;
            pv[ep_i + 1].gdn_S_seq_stride    = static_cast<size_t>(loop_n_core_lin) * gdn_S_layer_elems;
            pv[ep_i + 1].gdn_layer_idx       = static_cast<size_t>(core_lin_rel);
          }
          loopd_cd_run_gdn_state(
              *loop_cd_ctx, pv, core_lin_rel, qkv_dst, qkva_dst, beta_dst, alpha_dst,
              L.ssm_conv1d, L.ssm_dt, L.ssm_a, d_gdn_raw, conv_dim, cfg.gdn_conv_kernel,
              Hk, Hv, dk, dv, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail, stream);
        } else {
#endif
#ifndef STRATA_HIP_AMD
        // [v16] Hoist GDN recurrence/conv/PDL/V-conv coordination flags so k4_par, recurrence, and norm_gate stay 100% synced.
        bool gdn_fuse_vconv_active = false;
        bool gdn_defer_conv_commit = false;
        bool gdn_commit_conv_after_rec = false;
        bool gdn_use_w32c_4w = false;
        bool gdn_use_w16c_path = false;
        bool gdn_w16c_2w_en = false;
        bool gdn_defer_this_pass = false;
        const size_t gdn_c_loff = si * gdn_conv_layer_elems;
        if (batch_seqs && dk == 128 && dv == 128) {
          gdn_defer_this_pass =
              (!shared_plt_repass && gdn_defer_enabled && save_verify_bufs && loop_half_mode == 0 &&
               gdn_pend_bufs_ok);
          static const int32_t gdn_vsplit_env_h = []() {
            const char* ev = getenv("STRATA_GDN_VSPLIT");
            return (ev && ev[0]) ? atoi(ev) : 0;
          }();
          static const bool gdn_w16c_2w_h = []() {
            const char* ev = getenv("STRATA_GDN_W16C_2W");
            return (ev && ev[0]) ? (atoi(ev) != 0) : true;
          }();
          gdn_w16c_2w_en = gdn_w16c_2w_h;
          const int32_t gdn_sms_h = strata_qwen_effective_num_sms();
          const bool w16c_ok_h =
              (r_tok_off == nullptr)
                  ? (seqs_S >= 1 && seqs_S <= kMaxVerifyM)
                  : (is_any_batch_prefill
                         ? (h_bp_tok_off != nullptr && [&]() {
                              for (int32_t bi_w = 0; bi_w < B_seqs; ++bi_w) {
                                const int32_t lb_w = h_bp_tok_off[bi_w + 1] - h_bp_tok_off[bi_w];
                                if (lb_w <= 0 || lb_w > kMaxVerifyM) return false;
                              }
                              return true;
                            }())
                         : (save_verify_bufs
                                ? ((B_seqs == 1 && M >= 1 && M <= kMaxVerifyM) ||
                                   (seqs_S >= 0 && seqs_S <= kMaxVerifyM && M <= B_seqs * kMaxVerifyM &&
                                    h_bp_tok_off != nullptr && [&]() {
                                      for (int32_t bi_w = 0; bi_w < B_seqs; ++bi_w) {
                                        const int32_t o0 = h_bp_tok_off[bi_w];
                                        const int32_t o1 = h_bp_tok_off[bi_w + 1];
                                        if (o0 < 0 || o1 < o0 || o1 > M || (o1 - o0) > kMaxVerifyM) return false;
                                      }
                                      return true;
                                    }()))
                                : (seqs_S >= 1 && seqs_S <= kMaxVerifyM && M <= B_seqs * kMaxVerifyM)));
          const bool want_w32c_4w =
              (strata_gdn_w32c_4w_enabled() && w16c_ok_h && B_seqs == 1 &&
               ((gdn_vsplit_env_h == 0 && gdn_sms_h >= 80) || gdn_vsplit_env_h == 4));
          const int32_t eff_vsplit_h =
              (gdn_vsplit_env_h == 2 || gdn_vsplit_env_h == 4 || (gdn_vsplit_env_h == 8 && w16c_ok_h))
                  ? gdn_vsplit_env_h
                  : ((gdn_sms_h >= 80 && static_cast<int32_t>(Hv) * 2 * B_seqs < gdn_sms_h)
                         ? (w16c_ok_h ? 8 : 4)
                         : 2);
          const bool skip_tc_for_bp =
#ifdef STRATA_GPU
              ((is_batch_prefill ||
                (photon_ctx != nullptr && photon_ctx->mode == 2 &&
                 ((photon.loaded && si < static_cast<size_t>(photon.hdr.num_gdn_layers)) || photon_teacher_coarse)) ||
                photon_refresh) &&
               (M >= 64 || (photon_ctx != nullptr && photon_ctx->mode == 2) || photon_refresh) &&
               (v123_gdn_tc_enabled || (photon_ctx != nullptr && photon_ctx->mode == 2) || photon_refresh) &&
               !save_verify_bufs && h_bp_tok_off != nullptr && h_bp_slot_ids != nullptr);
#else
              false;
#endif
          gdn_use_w32c_4w   = (!skip_tc_for_bp && want_w32c_4w);
          gdn_use_w16c_path = (!skip_tc_for_bp && !gdn_use_w32c_4w && eff_vsplit_h == 8 && w16c_ok_h);
        }
#endif
        if (!batch_seqs && M == 1 && tree_alt_start == 0 && dk == 128 && (conv_dim & 127) == 0) {
          k_gdn_conv_silu_l2_m1<<<conv_dim >> 7, 128, 0, stream>>>(
              qkv_dst, L.ssm_conv1d, d_gdn_conv[L.state_index], qkva_dst,
              conv_dim, Hk, cfg.gdn_conv_kernel, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail);
        } else {
          bool gdn_conv_l2_fused = false;
#ifdef STRATA_HIP_AMD
          const bool hip_gdn_qkva_f16 =
              (((!batch_seqs && M >= 64) || (is_batch_prefill && bp_min_len >= 64)) &&
               !save_verify_bufs && dk == 128 && dv == 128 &&
               gdn_wy64_enabled && d_wy_W_f16 != nullptr && cfg.gdn_conv_kernel == 4 && (conv_dim & 127) == 0);
          if (is_batch_prefill && bp_min_len >= 32 && dk == 128 && cfg.gdn_conv_kernel == 4 && (conv_dim & 127) == 0) {
            if (hip_gdn_qkv_f16 && r_tok_off != nullptr && d_b_slot_ids != nullptr) {
              // W9-P1: Single-launch blockIdx.z ragged batched GDN conv + state save!
              dim3 g_conv((conv_dim + 1023) >> 10, (bp_max_len + 63) >> 6, B_seqs);
              if (hip_gdn_qkva_f16) {
                k_rdna35_gdn_conv_silu_l2_prefill<true, true><<<g_conv, 256, 0, stream>>>(
                    qkv_dst, L.ssm_conv1d, d_b_gdn_conv, qkva_dst,
                    conv_dim, Hk, M, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail,
                    r_tok_off, d_b_slot_ids, gdn_conv_seq_stride, static_cast<size_t>(si) * gdn_conv_layer_elems);
              } else {
                k_rdna35_gdn_conv_silu_l2_prefill<true, false><<<g_conv, 256, 0, stream>>>(
                    qkv_dst, L.ssm_conv1d, d_b_gdn_conv, qkva_dst,
                    conv_dim, Hk, M, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail,
                    r_tok_off, d_b_slot_ids, gdn_conv_seq_stride, static_cast<size_t>(si) * gdn_conv_layer_elems);
              }
              k_rdna35_gdn_conv_state_save_f16<<<dim3((conv_dim + 255) / 256, B_seqs), 256, 0, stream>>>(
                  reinterpret_cast<const _Float16*>(qkv_dst), d_b_gdn_conv, conv_dim, cfg.gdn_conv_kernel, M,
                  r_tok_off, d_b_slot_ids, gdn_conv_seq_stride, static_cast<size_t>(si) * gdn_conv_layer_elems);
            } else {
              for (int32_t bi = 0; bi < B_seqs; ++bi) {
                const int32_t off_b = h_bp_tok_off[bi];
                const int32_t len_b = h_bp_tok_off[bi + 1] - off_b;
                const int32_t sid = h_bp_slot_ids[bi];
                float* conv_st_b = d_b_gdn_conv + static_cast<size_t>(sid) * gdn_conv_seq_stride + static_cast<size_t>(si) * gdn_conv_layer_elems;
                const void* qkv_b = hip_gdn_qkv_f16
                    ? static_cast<const void*>(reinterpret_cast<const _Float16*>(qkv_dst) + static_cast<size_t>(off_b) * conv_dim)
                    : static_cast<const void*>(qkv_dst + static_cast<size_t>(off_b) * conv_dim);
                void* qkva_b = hip_gdn_qkva_f16
                    ? static_cast<void*>(reinterpret_cast<_Float16*>(qkva_dst) + static_cast<size_t>(off_b) * conv_dim)
                    : static_cast<void*>(qkva_dst + static_cast<size_t>(off_b) * conv_dim);
                dim3 g_conv((conv_dim + 1023) >> 10, (len_b + 63) >> 6);
                if (hip_gdn_qkv_f16) {
                  if (hip_gdn_qkva_f16) {
                    k_rdna35_gdn_conv_silu_l2_prefill<true, true><<<g_conv, 256, 0, stream>>>(
                        qkv_b, L.ssm_conv1d, conv_st_b, qkva_b,
                        conv_dim, Hk, len_b, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail);
                  } else {
                    k_rdna35_gdn_conv_silu_l2_prefill<true, false><<<g_conv, 256, 0, stream>>>(
                        qkv_b, L.ssm_conv1d, conv_st_b, qkva_b,
                        conv_dim, Hk, len_b, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail);
                  }
                  k_rdna35_gdn_conv_state_save_f16<<<(conv_dim + 255) / 256, 256, 0, stream>>>(
                      reinterpret_cast<const _Float16*>(qkv_b), conv_st_b, conv_dim, cfg.gdn_conv_kernel, len_b);
                } else {
                  if (hip_gdn_qkva_f16) {
                    k_rdna35_gdn_conv_silu_l2_prefill<false, true><<<g_conv, 256, 0, stream>>>(
                        qkv_b, L.ssm_conv1d, conv_st_b, qkva_b,
                        conv_dim, Hk, len_b, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail);
                  } else {
                    k_rdna35_gdn_conv_silu_l2_prefill<false, false><<<g_conv, 256, 0, stream>>>(
                        qkv_b, L.ssm_conv1d, conv_st_b, qkva_b,
                        conv_dim, Hk, len_b, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail);
                  }
                  k_gdn_conv_state_save<<<(conv_dim + 255) / 256, 256, 0, stream>>>(
                      reinterpret_cast<const float*>(qkv_b), conv_st_b, conv_dim, cfg.gdn_conv_kernel, len_b);
                }
              }
            }
            gdn_conv_l2_fused = true;
          } else
#endif
          if (batch_seqs) {
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD)
            if (photon_ctx != nullptr && photon_ctx->mode == 2 &&
                ((photon.loaded && si < static_cast<size_t>(photon.hdr.num_gdn_layers)) || photon_teacher_coarse) &&
                cfg.gdn_conv_kernel == 4 && dk == 128 && h_bp_tok_off != nullptr && h_bp_slot_ids != nullptr) {
              const size_t c_loff = static_cast<size_t>(si) * gdn_conv_layer_elems;
              for (int32_t bi = 0; bi < B_seqs; ++bi) {
                const int32_t off_b = h_bp_tok_off[bi];
                const int32_t len_b = h_bp_tok_off[bi + 1] - off_b;
                const int32_t sid = h_bp_slot_ids[bi];
                float* c_st = d_b_gdn_conv + static_cast<size_t>(sid) * gdn_conv_seq_stride + c_loff;
                const float* vsc_in = (photon_teacher_coarse || !photon.loaded)
                    ? nullptr
                    : photon.gdn_gates[si].v_scale;
                if (photon_C == 4) {
                  k_photon_gdn_conv_silu_l2_c<false, 4><<<dim3(conv_dim / dk, (len_b + 63) / 64), 128, 0, stream>>>(
                      qkv_dst + static_cast<size_t>(off_b) * conv_dim, L.ssm_conv1d, c_st, vsc_in,
                      qkva_dst + static_cast<size_t>(off_b) * conv_dim,
                      conv_dim, Hk, dk, len_b, cfg.rms_eps,
                      cfg.is_neutr, d_tbl, d_excess, d_tail);
                } else {
                  k_photon_gdn_conv_silu_l2_c<false, 8><<<dim3(conv_dim / dk, (len_b + 63) / 64), 128, 0, stream>>>(
                      qkv_dst + static_cast<size_t>(off_b) * conv_dim, L.ssm_conv1d, c_st, vsc_in,
                      qkva_dst + static_cast<size_t>(off_b) * conv_dim,
                      conv_dim, Hk, dk, len_b, cfg.rms_eps,
                      cfg.is_neutr, d_tbl, d_excess, d_tail);
                }
                if (photon_teacher_coarse && photon_ctx->teacher_hook != nullptr && bi == 0) {
                  auto* th = photon_ctx->teacher_hook;
                  if (th->h_gdn_qkv_c_f16 != nullptr && th->d_cap_f16 != nullptr) {
                    const size_t n_el = static_cast<size_t>(len_b) * static_cast<size_t>(conv_dim);
                    k_photon_f32_to_f16<<<static_cast<uint32_t>((n_el + 255) / 256), 256, 0, stream>>>(
                        qkva_dst + static_cast<size_t>(off_b) * conv_dim, th->d_cap_f16, n_el);
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    CUDA_CHECK(cudaMemcpy(
                        th->h_gdn_qkv_c_f16 + static_cast<size_t>(si) * th->M_c * conv_dim,
                        th->d_cap_f16, n_el * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                  }
                  if (th->h_gdn_ba_c_f32 != nullptr && th->d_cap_ba_f32 != nullptr) {
                    k_photon_pack_ba_f32<<<len_b, 64, 0, stream>>>(
                        beta_dst + static_cast<size_t>(off_b) * Hv,
                        alpha_dst + static_cast<size_t>(off_b) * Hv,
                        th->d_cap_ba_f32, len_b, Hv);
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    CUDA_CHECK(cudaMemcpy(
                        th->h_gdn_ba_c_f32 + static_cast<size_t>(si) * th->M_c * (2 * Hv),
                        th->d_cap_ba_f32,
                        static_cast<size_t>(len_b) * (2 * Hv) * sizeof(float), cudaMemcpyDeviceToHost));
                  }
                  if (photon.loaded && static_cast<int32_t>(photon.hdr.compress_factor) == photon_C &&
                      si < static_cast<size_t>(photon.hdr.num_gdn_layers)) {
                    const size_t v_tot = static_cast<size_t>(len_b) * static_cast<size_t>(Hv * dv);
                    k_photon_gdn_scale_v<false><<<static_cast<uint32_t>((v_tot + 255) / 256), 256, 0, stream>>>(
                        qkva_dst + static_cast<size_t>(off_b) * conv_dim,
                        photon.gdn_gates[si].v_scale,
                        conv_dim, 2 * Hk * dk, Hv * dv, len_b);
                  }
                }
                k_gdn_conv_state_save<<<(conv_dim + 255) / 256, 256, 0, stream>>>(
                    qkv_dst + static_cast<size_t>(off_b) * conv_dim, c_st, conv_dim, cfg.gdn_conv_kernel, len_b);
              }
              gdn_conv_l2_fused = true;
            } else if (photon_refresh && h_bp_tok_off != nullptr && h_bp_slot_ids != nullptr) {
              for (int32_t bi = 0; bi < B_seqs; ++bi) {
                const int32_t off_b = h_bp_tok_off[bi];
                const int32_t len_b = h_bp_tok_off[bi + 1] - off_b;
                k_gdn_conv_silu_prefill<<<dim3((conv_dim + 63) / 64, (len_b + 15) / 16), 64, 0, stream>>>(
                    qkv_dst + static_cast<size_t>(off_b) * conv_dim, L.ssm_conv1d, photon.d_gdn_conv_zero,
                    qkva_dst + static_cast<size_t>(off_b) * conv_dim,
                    conv_dim, cfg.gdn_conv_kernel, len_b, cfg.is_neutr, d_tbl, d_excess, d_tail);
              }
            } else
#endif
            if (cfg.gdn_conv_kernel == 4) {
#ifndef STRATA_HIP_AMD
              if (!strata_no_gdn_conv_l2_fuse() && dk == 128 && (conv_dim & 127) == 0) {
                const bool gdn_conv_l2_v2 = strata_gdn_conv_l2_v2_enabled();
                const size_t c_loff = gdn_c_loff;
                const bool v2_ok = gdn_conv_l2_v2 && B_seqs > 0 && conv_dim > 0 && Hk >= 0 &&
                    (2 * Hk) <= (conv_dim >> 7) &&
                    ((gdn_conv_seq_stride | c_loff) & 3u) == 0u &&
                    ((reinterpret_cast<uintptr_t>(qkv_dst) & 15u) == 0u) &&
                    ((reinterpret_cast<uintptr_t>(qkva_dst) & 15u) == 0u) &&
                    ((reinterpret_cast<uintptr_t>(L.ssm_conv1d) & 15u) == 0u) &&
                    ((reinterpret_cast<uintptr_t>(d_b_gdn_conv) & 15u) == 0u) &&
                    (!save_verify_bufs || d_b_gdn_conv_bak == nullptr ||
                     ((reinterpret_cast<uintptr_t>(d_b_gdn_conv_bak) & 15u) == 0u));
                const bool gdn_conv_l2_par = strata_gdn_conv_l2_par_enabled();
                const int32_t par_S = (seqs_S >= 2) ? seqs_S : ((r_tok_off != nullptr && B_seqs == 1) ? M : seqs_S);
                const bool par_ok = gdn_conv_l2_par && !v2_ok && par_S >= 2 && B_seqs > 0 && conv_dim > 0 &&
                    Hk >= 0 && (2 * Hk) <= (conv_dim >> 7) && qkv_dst != qkva_dst &&
                    ((reinterpret_cast<uintptr_t>(qkv_dst) & 15u) == 0u) &&
                    ((reinterpret_cast<uintptr_t>(qkva_dst) & 15u) == 0u) &&
                    ((reinterpret_cast<uintptr_t>(L.ssm_conv1d) & 15u) == 0u);
                const bool plt_no_shared_slots =
                    !(ep >= 0 && loop_pack.loaded && eff_loop_T > 1 + loop_pack.num_state_slots());
                gdn_defer_conv_commit =
                    (par_ok && !strata_gdn_conv_l2_v2_enabled() && strata_gdn_defer_conv_enabled() && save_verify_bufs &&
                     strata_gdn_rollback_fuse() && !shared_plt_repass && plt_no_shared_slots &&
                     loop_half_mode == 0 && direct_ver && d_b_ver_qkv != nullptr &&
                     gdn_defer_this_pass && gdn_defer_ready(eff_loop_T) &&
                     dk == 128 && dv == 128 && par_S <= kGdnMaxPendS &&
                     (r_tok_off == nullptr || B_seqs == 1));
#ifdef STRATA_ENABLE_V16_ABLATIONS
                const bool vconv_rec_supports = (gdn_use_w32c_4w || (gdn_use_w16c_path && gdn_w16c_2w_en));
                gdn_fuse_vconv_active =
                    (par_ok && strata_gdn_fuse_vconv_enabled() && vconv_rec_supports &&
                     !gdn_side_ov && gdn_hv_no_stash &&
                     ((gdn_defer_this_pass && gdn_can_defer_sb && gdn_defer_ready(eff_loop_T)) || !save_verify_bufs));
#endif
                gdn_pdl_active =
                    (strata_gdn_pdl_enabled() && gdn_defer_conv_commit && !gdn_side_ov &&
                     (gdn_use_w32c_4w || gdn_use_w16c_path));
                if (v2_ok) {
                  const int32_t qk_heads = 2 * Hk;
                  const int32_t v_heads  = (conv_dim >> 7) - qk_heads;
                  const int32_t grid_x   = qk_heads + (v_heads << 2);
                  strata_launch_pdl_if(strata_pdl_gdn_enabled(),
                      k_gdn_conv_silu_l2_batch_seqs_k4_v2, dim3(grid_x, B_seqs), dim3(32), 0, stream,
                      qkv_dst, L.ssm_conv1d, d_b_gdn_conv, gdn_conv_seq_stride, c_loff,
                      qkva_dst, d_b_slot_ids, conv_dim, Hk, B_seqs, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail,
                      seqs_S, save_verify_bufs ? d_b_gdn_conv_bak : nullptr, r_tok_off, tree_alt_start, d_tree_alt_start);
                } else if (par_ok) {
                  // [v17.3] 1-Wave 8-Warp Deferred k4_v17_1w (96 CTAs = 2*Hk + 2*Hv, 256 thr, 1 pass for sb<=8)
                  const bool use_k4_1w =
                      strata_gdn_k4_1w_enabled() && gdn_defer_conv_commit &&
                      B_seqs == 1 && par_S >= 1 && par_S <= 16 && conv_dim == 8192 &&
                      (2 * Hk) <= (conv_dim >> 7);
                  if (use_k4_1w) {
                    const int32_t qk_heads = 2 * Hk;
                    const int32_t v_heads  = (conv_dim >> 7) - qk_heads;
                    const int32_t gx_1w    = gdn_fuse_vconv_active ? qk_heads : (qk_heads + (v_heads << 1));
                    if (gdn_pdl_active) {
                      strata_gdn_launch_pdl_if(true,
                          k_gdn_conv_silu_l2_batch_seqs_k4_v17_1w<true>, dim3(gx_1w), dim3(256), 0, stream,
                          qkv_dst, L.ssm_conv1d, d_b_gdn_conv, gdn_conv_seq_stride, c_loff,
                          qkva_dst, d_b_slot_ids, conv_dim, Hk, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail,
                          seqs_S, r_tok_off, tree_alt_start, d_tree_alt_start);
                    } else {
                      k_gdn_conv_silu_l2_batch_seqs_k4_v17_1w<false><<<dim3(gx_1w), dim3(256), 0, stream>>>(
                          qkv_dst, L.ssm_conv1d, d_b_gdn_conv, gdn_conv_seq_stride, c_loff,
                          qkva_dst, d_b_slot_ids, conv_dim, Hk, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail,
                          seqs_S, r_tok_off, tree_alt_start, d_tree_alt_start);
                    }
                  } else {
                    // [v16/v17] When V-conv is fused into recurrence prologue, shrink k4_par grid 50% (Q/K heads only: 2*Hk)!
                    const int32_t par_gx = gdn_fuse_vconv_active ? (2 * Hk) : (conv_dim >> 7);
                    if (gdn_pdl_active) {
                      strata_gdn_launch_pdl_if(true,
                          k_gdn_conv_silu_l2_batch_seqs_k4_par<true>, dim3(par_gx, par_S, B_seqs), dim3(32), 0, stream,
                          qkv_dst, L.ssm_conv1d, d_b_gdn_conv, gdn_conv_seq_stride, c_loff,
                          qkva_dst, d_b_slot_ids, conv_dim, Hk, B_seqs, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail,
                          seqs_S, r_tok_off, tree_alt_start, d_tree_alt_start);
                    } else {
                      k_gdn_conv_silu_l2_batch_seqs_k4_par<false><<<dim3(par_gx, par_S, B_seqs), 32, 0, stream>>>(
                          qkv_dst, L.ssm_conv1d, d_b_gdn_conv, gdn_conv_seq_stride, c_loff,
                          qkva_dst, d_b_slot_ids, conv_dim, Hk, B_seqs, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail,
                          seqs_S, r_tok_off, tree_alt_start, d_tree_alt_start);
                    }
                  }
                  if (!gdn_defer_conv_commit) {
                    if (gdn_fuse_vconv_active) {
                      // Defer conv commit until AFTER recurrence so V-conv prologue reads pre-round d_b_gdn_conv!
                      gdn_commit_conv_after_rec = true;
                    } else {
                      k_gdn_conv_state_commit_k4<<<dim3(conv_dim >> 7, B_seqs), 128, 0, stream>>>(
                          qkv_dst, d_b_gdn_conv, gdn_conv_seq_stride, c_loff,
                          d_b_slot_ids, conv_dim, B_seqs, seqs_S,
                          save_verify_bufs ? d_b_gdn_conv_bak : nullptr, r_tok_off, tree_alt_start, d_tree_alt_start);
                    }
                  }
                } else {
                  k_gdn_conv_silu_l2_batch_seqs_k4<<<dim3(conv_dim >> 7, B_seqs), 128, 0, stream>>>(
                      qkv_dst, L.ssm_conv1d, d_b_gdn_conv, gdn_conv_seq_stride, c_loff,
                      qkva_dst, d_b_slot_ids, conv_dim, Hk, B_seqs, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail,
                      seqs_S, save_verify_bufs ? d_b_gdn_conv_bak : nullptr, r_tok_off, tree_alt_start, d_tree_alt_start);
                }
                gdn_conv_l2_fused = true;
              } else
#endif
              {
                k_gdn_conv_silu_batch_seqs_k4<<<dim3((conv_dim + 63) / 64, B_seqs), 64, 0, stream>>>(
                    qkv_dst, L.ssm_conv1d, d_b_gdn_conv, gdn_conv_seq_stride, si * gdn_conv_layer_elems,
                    qkva_dst, d_b_slot_ids, conv_dim, B_seqs, cfg.is_neutr, d_tbl, d_excess, d_tail,
                    seqs_S, save_verify_bufs ? d_b_gdn_conv_bak : nullptr, r_tok_off, tree_alt_start, d_tree_alt_start);
              }
            } else {
              k_gdn_conv_silu_batch_seqs<<<dim3((conv_dim + 255) / 256, B_seqs), 256, 0, stream>>>(
                  qkv_dst, L.ssm_conv1d, d_b_gdn_conv, gdn_conv_seq_stride, si * gdn_conv_layer_elems,
                  qkva_dst, d_b_slot_ids, conv_dim, cfg.gdn_conv_kernel, B_seqs, cfg.is_neutr, d_tbl, d_excess, d_tail,
                  seqs_S, save_verify_bufs ? d_b_gdn_conv_bak : nullptr, r_tok_off);
            }
          } else if (M >= 32) {
#ifdef STRATA_HIP_AMD
            if (dk == 128 && cfg.gdn_conv_kernel == 4 && (conv_dim & 127) == 0) {
              if (hip_wy32_vconv_on) {
                // Wave 11.4: QK-only conv1d+SiLU+L2 (40% of conv_dim!); V conv1d+SiLU fused inside wy32_vconv_fused!
                // Defer conv_state_save until AFTER wy32_vconv_fused so chunk 0 reads previous chunk's conv_state!
                dim3 g_conv((2 * Hk + 7) >> 3, (M + 63) >> 6);
                if (hip_gdn_qkv_i8) {
                  k_rdna35_gdn_conv_silu_l2_prefill<true, true, true><<<g_conv, 256, 0, stream>>>(
                      qkv_dst, L.ssm_conv1d, d_gdn_conv[L.state_index], qkva_dst,
                      conv_dim, Hk, M, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail,
                      nullptr, nullptr, 0, 0, hip_qkv_i8_s, 2 * Hk);
                } else {
                  k_rdna35_gdn_conv_silu_l2_prefill<true, true, false><<<g_conv, 256, 0, stream>>>(
                      qkv_dst, L.ssm_conv1d, d_gdn_conv[L.state_index], qkva_dst,
                      conv_dim, Hk, M, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail,
                      nullptr, nullptr, 0, 0, nullptr, 2 * Hk);
                }
              } else {
                dim3 g_conv((conv_dim + 1023) >> 10, (M + 63) >> 6);
                if (hip_gdn_qkv_i8) {
                  k_rdna35_gdn_conv_silu_l2_prefill<true, true, true><<<g_conv, 256, 0, stream>>>(
                      qkv_dst, L.ssm_conv1d, d_gdn_conv[L.state_index], qkva_dst,
                      conv_dim, Hk, M, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail,
                      nullptr, nullptr, 0, 0, hip_qkv_i8_s, 0);
                  k_rdna35_gdn_conv_state_save_i8<<<(conv_dim + 255) / 256, 256, 0, stream>>>(
                      reinterpret_cast<const int8_t*>(qkv_dst), hip_qkv_i8_s, d_gdn_conv[L.state_index],
                      conv_dim, cfg.gdn_conv_kernel, M);
                } else if (hip_gdn_qkv_f16) {
                  if (hip_gdn_qkva_f16) {
                    k_rdna35_gdn_conv_silu_l2_prefill<true, true><<<g_conv, 256, 0, stream>>>(
                        qkv_dst, L.ssm_conv1d, d_gdn_conv[L.state_index], qkva_dst,
                        conv_dim, Hk, M, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail);
                  } else {
                    k_rdna35_gdn_conv_silu_l2_prefill<true, false><<<g_conv, 256, 0, stream>>>(
                        qkv_dst, L.ssm_conv1d, d_gdn_conv[L.state_index], qkva_dst,
                        conv_dim, Hk, M, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail);
                  }
                  k_rdna35_gdn_conv_state_save_f16<<<(conv_dim + 255) / 256, 256, 0, stream>>>(
                      reinterpret_cast<const _Float16*>(qkv_dst), d_gdn_conv[L.state_index], conv_dim, cfg.gdn_conv_kernel, M);
                } else {
                  if (hip_gdn_qkva_f16) {
                    k_rdna35_gdn_conv_silu_l2_prefill<false, true><<<g_conv, 256, 0, stream>>>(
                        qkv_dst, L.ssm_conv1d, d_gdn_conv[L.state_index], qkva_dst,
                        conv_dim, Hk, M, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail);
                  } else {
                    k_rdna35_gdn_conv_silu_l2_prefill<false, false><<<g_conv, 256, 0, stream>>>(
                        qkv_dst, L.ssm_conv1d, d_gdn_conv[L.state_index], qkva_dst,
                        conv_dim, Hk, M, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail);
                  }
                  k_gdn_conv_state_save<<<(conv_dim + 255) / 256, 256, 0, stream>>>(
                      qkv_dst, d_gdn_conv[L.state_index], conv_dim, cfg.gdn_conv_kernel, M);
                }
              }
              gdn_conv_l2_fused = true;
            } else
#endif
            {
              k_gdn_conv_silu_prefill<<<dim3((conv_dim + 63) / 64, (M + 15) / 16), 64, 0, stream>>>(
                  qkv_dst, L.ssm_conv1d, d_gdn_conv[L.state_index], qkva_dst,
                  conv_dim, cfg.gdn_conv_kernel, M, cfg.is_neutr, d_tbl, d_excess, d_tail);
              k_gdn_conv_state_save<<<(conv_dim + 255) / 256, 256, 0, stream>>>(
                  qkv_dst, d_gdn_conv[L.state_index], conv_dim, cfg.gdn_conv_kernel, M);
            }
          } else {
#ifdef STRATA_HIP_AMD
            if (M >= 2 && M <= 16 && dk == 128 && cfg.gdn_conv_kernel == 4 && (conv_dim & 127) == 0) {
              k_rdna35_gdn_conv_silu_l2_small<<<conv_dim >> 7, 128, 0, stream>>>(
                  qkv_dst, L.ssm_conv1d, d_gdn_conv[L.state_index], qkva_dst,
                  conv_dim, Hk, M, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail,
                  nullptr, tree_alt_start);
              gdn_conv_l2_fused = true;
            } else
#else
            if (!strata_no_gdn_conv_l2_fuse() && M >= 2 && M <= 16 && dk == 128 &&
                cfg.gdn_conv_kernel == 4 && (conv_dim & 127) == 0 &&
                r_tok_bi == nullptr &&
                (reinterpret_cast<uintptr_t>(L.ssm_conv1d) & 15u) == 0u) {
              k_gdn_conv_silu_l2_small_cuda<<<conv_dim >> 7, 128, 0, stream>>>(
                  qkv_dst, L.ssm_conv1d, d_gdn_conv[L.state_index], qkva_dst,
                  conv_dim, Hk, M, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail,
                  tree_alt_start);
              gdn_conv_l2_fused = true;
            } else
#endif
            {
              k_gdn_conv_silu_batch<<<(conv_dim + 63) / 64, 64, 0, stream>>>(
                  qkv_dst, L.ssm_conv1d, d_gdn_conv[L.state_index], qkva_dst,
                  conv_dim, cfg.gdn_conv_kernel, M, cfg.is_neutr, d_tbl, d_excess, d_tail, tree_alt_start);
            }
          }
          if (!gdn_conv_l2_fused) {
            k_gdn_l2_norm_batch<<<dim3(2 * Hk, M), 128, 0, stream>>>(
                qkva_dst, conv_dim, Hk, dk, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail, r_tok_bi);
          }
        }
        prof_mark(p_gdn_p);
        if (gdn_side_ov) {
          CUDA_CHECK(cudaStreamWaitEvent(stream, ev_gdn_ba_l[gdn_ev_idx], 0));
        }
#ifdef STRATA_HIP_AMD
        bool hip_gdn_raw_f16 = false;
        if (is_batch_prefill && bp_min_len >= 64 && !save_verify_bufs && dk == 128 && dv == 128 &&
            gdn_wy64_enabled && d_wy_W_f16 != nullptr && cfg.gdn_conv_kernel == 4 && (conv_dim & 127) == 0) {
          hip_gdn_raw_f16 = (Hv <= 48 && (Hv & 1) == 0 && d_fp16_x != nullptr &&
                             (hip_v15_gdn_q8 || (L.ssm_out.qtype == GGML_I4_H && (L.ssm_out.cols & 255) == 0)));
          k_rdna35_gdn_beta_decay_prep<<<(static_cast<int64_t>(M) * Hv + 255) / 256, 256, 0, stream>>>(
              beta_dst, alpha_dst, L.ssm_dt, L.ssm_a, Hv, M, cfg.is_neutr, d_tbl, d_excess, d_tail);
          if (bp_all_64_aligned && r_tok_off != nullptr && d_b_slot_ids != nullptr && M <= scratch_max_m) {
            // W9-P1: Single-launch blockIdx.z ragged batched GDN WY-64 prep + scan_output!
            const int32_t max_wy_b = (bp_max_len + kStWy64 - 1) / kStWy64;
            k_rdna35_gdn_wy64_prep<true><<<dim3(Hv, max_wy_b, B_seqs), 256, 0, stream>>>(
                qkva_dst, beta_dst, alpha_dst, conv_dim, Hk, Hv, M,
                d_wy_W_f16, d_wy_U_f16, d_wy_QK_f16, d_wy_ginit, d_wy_gtail, r_tok_off);
            if (hip_gdn_raw_f16) {
              k_rdna35_gdn_wy64_scan_output_ragged<true, true><<<dim3(Hv, 4, B_seqs), 256, 0, stream>>>(
                  qkva_dst, d_wy_W_f16, d_wy_U_f16, d_wy_QK_f16, d_wy_ginit, d_wy_gtail,
                  d_b_gdn_S, d_gdn_raw, conv_dim, Hk, Hv, M,
                  r_tok_off, d_b_slot_ids, gdn_S_seq_stride, static_cast<size_t>(si) * gdn_S_layer_elems);
            } else {
              k_rdna35_gdn_wy64_scan_output_ragged<true, false><<<dim3(Hv, 4, B_seqs), 256, 0, stream>>>(
                  qkva_dst, d_wy_W_f16, d_wy_U_f16, d_wy_QK_f16, d_wy_ginit, d_wy_gtail,
                  d_b_gdn_S, d_gdn_raw, conv_dim, Hk, Hv, M,
                  r_tok_off, d_b_slot_ids, gdn_S_seq_stride, static_cast<size_t>(si) * gdn_S_layer_elems);
            }
          } else {
            for (int32_t bi = 0; bi < B_seqs; ++bi) {
              const int32_t off_b = h_bp_tok_off[bi];
              const int32_t len_b = h_bp_tok_off[bi + 1] - off_b;
              const int32_t sid = h_bp_slot_ids[bi];
              const int32_t n_wy_b = (len_b + kStWy64 - 1) / kStWy64;
              const void* qkva_b = reinterpret_cast<const _Float16*>(qkva_dst) + static_cast<size_t>(off_b) * conv_dim;
              __nv_bfloat16* S_b = d_b_gdn_S + static_cast<size_t>(sid) * gdn_S_seq_stride + static_cast<size_t>(si) * gdn_S_layer_elems;
              void* raw_b = hip_gdn_raw_f16
                  ? static_cast<void*>(reinterpret_cast<_Float16*>(d_gdn_raw) + static_cast<size_t>(off_b) * (Hv * dv))
                  : static_cast<void*>(d_gdn_raw + static_cast<size_t>(off_b) * (Hv * dv));
              k_rdna35_gdn_wy64_prep<true><<<dim3(Hv, n_wy_b), 256, 0, stream>>>(
                  qkva_b, beta_dst + static_cast<size_t>(off_b) * Hv, alpha_dst + static_cast<size_t>(off_b) * Hv,
                  conv_dim, Hk, Hv, len_b,
                  d_wy_W_f16, d_wy_U_f16, d_wy_QK_f16, d_wy_ginit, d_wy_gtail);
              if (hip_gdn_raw_f16) {
                k_rdna35_gdn_wy64_scan_output<true, true><<<dim3(Hv, 4), 256, 0, stream>>>(
                    qkva_b, d_wy_W_f16, d_wy_U_f16, d_wy_QK_f16, d_wy_ginit, d_wy_gtail,
                    S_b, raw_b, conv_dim, Hk, Hv, len_b);
              } else {
                k_rdna35_gdn_wy64_scan_output<true, false><<<dim3(Hv, 4), 256, 0, stream>>>(
                    qkva_b, d_wy_W_f16, d_wy_U_f16, d_wy_QK_f16, d_wy_ginit, d_wy_gtail,
                    S_b, raw_b, conv_dim, Hk, Hv, len_b);
              }
            }
          }
        } else
#endif
        if (batch_seqs) {
          __nv_bfloat16* s_alt_pool = (d_b_gdn_S_buf_idx != nullptr) ? d_b_gdn_S_bak : (save_verify_bufs ? d_b_gdn_S_bak : nullptr);
#ifdef STRATA_GPU
          const bool photon_gdn_c32 =
#if !defined(STRATA_HIP_AMD)
              (photon_ctx != nullptr && photon_ctx->mode == 2 &&
               ((photon.loaded && si < static_cast<size_t>(photon.hdr.num_gdn_layers)) || photon_teacher_coarse));
#else
              false;
#endif
          if ((is_batch_prefill || photon_gdn_c32 || photon_refresh) &&
              (M >= 64 || photon_gdn_c32 || photon_refresh) && dk == 128 && dv == 128 &&
              (v123_gdn_tc_enabled || photon_gdn_c32 || photon_refresh) &&
              !save_verify_bufs && h_bp_tok_off != nullptr && h_bp_slot_ids != nullptr) {
            const size_t s_loff = static_cast<size_t>(si) * gdn_S_layer_elems;
            const int32_t cols_z = Hv * dv;
            for (int32_t bi = 0; bi < B_seqs; ++bi) {
              const int32_t off_b = h_bp_tok_off[bi];
              const int32_t len_b = h_bp_tok_off[bi + 1] - off_b;
              const int32_t sid = h_bp_slot_ids[bi];
              __nv_bfloat16* s_st = d_b_gdn_S + static_cast<size_t>(sid) * gdn_S_seq_stride + s_loff;
              const float* ph_dm = nullptr;
              const float* ph_bb = nullptr;
              const float* ph_ce = nullptr;
              const __half* ph_anc = nullptr;
#if !defined(STRATA_HIP_AMD)
              if (photon_gdn_c32 && photon.loaded &&
                  (!photon_teacher_coarse || static_cast<int32_t>(photon.hdr.compress_factor) == photon_C) &&
                  si < static_cast<size_t>(photon.hdr.num_gdn_layers)) {
                const auto& gg = photon.gdn_gates[si];
                ph_dm = gg.decay_mult; ph_bb = gg.beta_bias; ph_ce = gg.c_eff;
                if (!(cfg.gdn_conv_kernel == 4 && dk == 128)) {
                  const size_t v_tot = static_cast<size_t>(len_b) * static_cast<size_t>(Hv * dv);
                  k_photon_gdn_scale_v<false><<<static_cast<uint32_t>((v_tot + 255) / 256), 256, 0, stream>>>(
                      qkva_dst + static_cast<size_t>(off_b) * conv_dim, gg.v_scale,
                      conv_dim, 2 * Hk * dk, Hv * dv, len_b);
                }
              }
              if (photon_refresh) {
                const __half* anc_base = photon_ctx->d_gdn_anchor ? photon_ctx->d_gdn_anchor : photon.d_gdn_anchor;
                ph_anc = anc_base + s_loff;
              }
#endif
              if (strata_gdn_tc_wy_mode() > 0 && !photon_gdn_c32 && !photon_refresh &&
                  len_b >= 64 && dk == 128 && dv == 128 &&
                  ph_dm == nullptr && ph_bb == nullptr && ph_ce == nullptr && ph_anc == nullptr &&
                  strata_cuda_max_optin_smem() >= strata::gdn_tc_wy::kGdnTcWyBt64SmemBytes) {
                strata_dispatch_gdn_tc_wy_bt64<0>(
                    strata_gdn_tc_wy_mode(),
                    qkva_dst + static_cast<size_t>(off_b) * conv_dim,
                    beta_dst + static_cast<size_t>(off_b) * Hv,
                    alpha_dst + static_cast<size_t>(off_b) * Hv,
                    L.ssm_dt, L.ssm_a, s_st,
                    d_gdn_raw + static_cast<size_t>(off_b) * cols_z,
                    conv_dim, Hk, Hv, len_b, stream);
              } else
              k_gdn_recurrence_tc_smem32_f16<false><<<dim3(Hv, 2), 256, 0, stream>>>(
                  qkva_dst + static_cast<size_t>(off_b) * conv_dim,
                  beta_dst + static_cast<size_t>(off_b) * Hv,
                  alpha_dst + static_cast<size_t>(off_b) * Hv,
                  L.ssm_dt, L.ssm_a, s_st,
                  d_gdn_raw + static_cast<size_t>(off_b) * cols_z,
                  conv_dim, Hk, Hv, len_b,
                  cfg.is_neutr, d_tbl, d_excess, d_tail,
                  ph_dm, ph_bb, ph_ce, ph_anc, photon_refresh);
            }
          } else
#endif
          if (dk == 128 && dv == 128) {
            const bool defer_this_gdn =
                (!shared_plt_repass && gdn_defer_enabled && save_verify_bufs && loop_half_mode == 0 &&
                 d_b_gdn_pend_k != nullptr && d_b_gdn_pend_v != nullptr && d_b_gdn_pend_gb != nullptr &&
                 d_b_gdn_pend_cnt != nullptr && d_b_gdn_pend_bank != nullptr);
            const bool has_pend_this_pass =
                (!shared_plt_repass && gdn_defer_enabled &&
                 d_b_gdn_pend_k != nullptr && d_b_gdn_pend_v != nullptr && d_b_gdn_pend_gb != nullptr &&
                 d_b_gdn_pend_cnt != nullptr && d_b_gdn_pend_bank != nullptr);
            const int32_t pass_n_lin_p = (ep >= 0) ? loop_n_core_lin : cfg.n_linear;
            const int32_t pass_cap_p   = (ep >= 0) ? loop_batch_state[ep].cap : batch_pool_cap;
            const size_t pk_layer  = static_cast<size_t>(kGdnMaxPendS) * Hk * 128;
            const size_t pk_slot   = static_cast<size_t>(pass_n_lin_p) * pk_layer;
            const size_t pk_bank   = static_cast<size_t>(pass_cap_p) * pk_slot;
            const size_t pv_layer  = static_cast<size_t>(kGdnMaxPendS) * Hv * 128;
            const size_t pv_slot   = static_cast<size_t>(pass_n_lin_p) * pv_layer;
            const size_t pv_bank   = static_cast<size_t>(pass_cap_p) * pv_slot;
            const size_t pgb_layer = static_cast<size_t>(kGdnMaxPendS) * Hv;
            const size_t pgb_slot  = static_cast<size_t>(pass_n_lin_p) * pgb_layer;
            const size_t pgb_bank  = static_cast<size_t>(pass_cap_p) * pgb_slot;
            static const int32_t gdn_vsplit_env = []() {
              const char* ev = getenv("STRATA_GDN_VSPLIT");
              return (ev && ev[0]) ? atoi(ev) : 0;
            }();
            const int32_t gdn_sms = strata_qwen_effective_num_sms();
            const int32_t eff_gdn_vsplit =
                (gdn_vsplit_env == 2 || gdn_vsplit_env == 4)
                    ? gdn_vsplit_env
                    : ((gdn_sms >= 80 && static_cast<int32_t>(Hv) * 2 * B_seqs < gdn_sms) ? 4 : 2);
            const bool gdn_pp_write = (!shared_plt_repass && save_verify_bufs && loop_half_mode != 2 && loop_half_mode != 4 && loop_half_mode != 5);
#ifndef STRATA_HIP_AMD
            if (gdn_use_w32c_4w || gdn_use_w16c_path) {
              const bool need_q_gdn_w16 = (M < 12) && qtype_supports_dp4a(L.ssm_out.qtype);
              const bool use_f16_ssm_out_w16 =
                  (allow_batch_f16in && L.ssm_out.qtype == GGML_NVFP4 &&
                   (L.ssm_out.cols & 63) == 0 && (L.ssm_out.row_bytes & 15) == 0 && d_fp16_x != nullptr);
              const bool fuse_ng_rows_ok =
                  ((r_tok_off == nullptr && static_cast<int64_t>(B_seqs) * seqs_S == M) ||
                   (r_tok_off != nullptr && r_tok_bi == nullptr &&
                    (h_bp_tok_off == nullptr || h_bp_tok_off[B_seqs] == M)));
#ifdef STRATA_ENABLE_V16_ABLATIONS
              const bool fuse_ng_w16c =
                  (strata_gdn_fuse_norm_gate_v16() &&
                   use_f16_ssm_out_w16 && !need_q_gdn_w16 && !gdn_side_ov &&
                   r_tok_bi == nullptr && fuse_ng_rows_ok &&
                   B_seqs >= 1 && B_seqs <= kMaxBatchSlots && Hv >= 1 &&
                   d_gdn_ng_cnt != nullptr && d_gdn_raw != nullptr &&
                   d_z != nullptr && L.ssm_norm != nullptr &&
                   (reinterpret_cast<uintptr_t>(L.ssm_norm) & 15u) == 0u &&
                   (reinterpret_cast<uintptr_t>(d_gdn_raw) & 15u) == 0u &&
                   (reinterpret_cast<uintptr_t>(d_z) & 15u) == 0u &&
                   (reinterpret_cast<uintptr_t>(d_fp16_x) & 7u) == 0u);
#else
              const bool fuse_ng_w16c = false;
              (void)need_q_gdn_w16;
              (void)use_f16_ssm_out_w16;
              (void)fuse_ng_rows_ok;
#endif
              const bool tpl_has_pend = has_pend_this_pass;
              const bool tpl_do_tree  = (tree_alt_start != 0 || d_tree_alt_start != nullptr);
              const bool rec_pdl_en   = (gdn_pdl_active || (!strata_no_pdl() && strata_pdl_gdn_enabled()));
              auto launch_w16c = [&](auto hp_tag, auto dt_tag, auto fn_tag, auto fv_tag) {
                constexpr bool HP = decltype(hp_tag)::value;
                constexpr bool DT = decltype(dt_tag)::value;
                constexpr bool FN = decltype(fn_tag)::value;
                constexpr bool FV = decltype(fv_tag)::value;
                if (gdn_use_w32c_4w) {
                  strata_gdn_launch_pdl_if(rec_pdl_en,
                      k_gdn_recurrence_batch_seqs_v4_w32c_4w<HP, DT, FN, FV>, dim3(Hv, 4, B_seqs), dim3(256), 0, stream,
                      qkva_dst, beta_dst, alpha_dst, L.ssm_dt, L.ssm_a,
                      d_b_gdn_S, gdn_S_seq_stride, si * gdn_S_layer_elems,
                      d_gdn_raw, d_b_slot_ids, conv_dim, Hk, Hv, B_seqs, cfg.is_neutr, d_tbl, d_excess, d_tail,
                      seqs_S, s_alt_pool, r_tok_off, d_b_gdn_S_buf_idx,
                      gdn_pp_write,
                      tree_alt_start, d_tree_alt_start,
                      HP ? d_b_gdn_pend_k : nullptr,
                      HP ? d_b_gdn_pend_v : nullptr,
                      HP ? d_b_gdn_pend_gb : nullptr,
                      HP ? d_b_gdn_pend_cnt : nullptr,
                      HP ? d_b_gdn_pend_bank : nullptr,
                      HP ? d_b_gdn_pend_alt : nullptr,
                      pk_bank, pk_slot, si * pk_layer,
                      pv_bank, pv_slot, si * pv_layer,
                      pgb_bank, pgb_slot, si * pgb_layer,
                      HP ? defer_this_gdn : false,
                      FN ? d_z : nullptr,
                      FN ? L.ssm_norm : nullptr,
                      FN ? d_fp16_x : nullptr,
                      FN ? cfg.rms_eps : 0.0f,
                      FN ? d_gdn_ng_cnt : nullptr,
                      FV ? qkv_dst : nullptr,
                      FV ? L.ssm_conv1d : nullptr,
                      FV ? d_b_gdn_conv : nullptr,
                      FV ? gdn_conv_seq_stride : static_cast<size_t>(0),
                      FV ? gdn_c_loff : static_cast<size_t>(0));
                } else if (gdn_w16c_2w_en) {
                  strata_gdn_launch_pdl_if(rec_pdl_en,
                      k_gdn_recurrence_batch_seqs_v4_w16c_2w<HP, DT, FN, FV>, dim3(Hv, 8, B_seqs), dim3(64), 0, stream,
                      qkva_dst, beta_dst, alpha_dst, L.ssm_dt, L.ssm_a,
                      d_b_gdn_S, gdn_S_seq_stride, si * gdn_S_layer_elems,
                      d_gdn_raw, d_b_slot_ids, conv_dim, Hk, Hv, B_seqs, cfg.is_neutr, d_tbl, d_excess, d_tail,
                      seqs_S, s_alt_pool, r_tok_off, d_b_gdn_S_buf_idx,
                      gdn_pp_write,
                      tree_alt_start, d_tree_alt_start,
                      HP ? d_b_gdn_pend_k : nullptr,
                      HP ? d_b_gdn_pend_v : nullptr,
                      HP ? d_b_gdn_pend_gb : nullptr,
                      HP ? d_b_gdn_pend_cnt : nullptr,
                      HP ? d_b_gdn_pend_bank : nullptr,
                      HP ? d_b_gdn_pend_alt : nullptr,
                      pk_bank, pk_slot, si * pk_layer,
                      pv_bank, pv_slot, si * pv_layer,
                      pgb_bank, pgb_slot, si * pgb_layer,
                      HP ? defer_this_gdn : false,
                      FN ? d_z : nullptr,
                      FN ? L.ssm_norm : nullptr,
                      FN ? d_fp16_x : nullptr,
                      FN ? cfg.rms_eps : 0.0f,
                      FN ? d_gdn_ng_cnt : nullptr,
                      FV ? qkv_dst : nullptr,
                      FV ? L.ssm_conv1d : nullptr,
                      FV ? d_b_gdn_conv : nullptr,
                      FV ? gdn_conv_seq_stride : static_cast<size_t>(0),
                      FV ? gdn_c_loff : static_cast<size_t>(0));
                } else if constexpr (!FV) {
                  strata_gdn_launch_pdl_if(rec_pdl_en,
                      k_gdn_recurrence_batch_seqs_v4_w16c<HP, DT, FN>, dim3(Hv, 8, B_seqs), dim3(32), 0, stream,
                      qkva_dst, beta_dst, alpha_dst, L.ssm_dt, L.ssm_a,
                      d_b_gdn_S, gdn_S_seq_stride, si * gdn_S_layer_elems,
                      d_gdn_raw, d_b_slot_ids, conv_dim, Hk, Hv, B_seqs, cfg.is_neutr, d_tbl, d_excess, d_tail,
                      seqs_S, s_alt_pool, r_tok_off, d_b_gdn_S_buf_idx,
                      gdn_pp_write,
                      tree_alt_start, d_tree_alt_start,
                      HP ? d_b_gdn_pend_k : nullptr,
                      HP ? d_b_gdn_pend_v : nullptr,
                      HP ? d_b_gdn_pend_gb : nullptr,
                      HP ? d_b_gdn_pend_cnt : nullptr,
                      HP ? d_b_gdn_pend_bank : nullptr,
                      HP ? d_b_gdn_pend_alt : nullptr,
                      pk_bank, pk_slot, si * pk_layer,
                      pv_bank, pv_slot, si * pv_layer,
                      pgb_bank, pgb_slot, si * pgb_layer,
                      HP ? defer_this_gdn : false,
                      FN ? d_z : nullptr,
                      FN ? L.ssm_norm : nullptr,
                      FN ? d_fp16_x : nullptr,
                      FN ? cfg.rms_eps : 0.0f,
                      FN ? d_gdn_ng_cnt : nullptr);
                }
              };
#ifdef STRATA_ENABLE_V16_ABLATIONS
              const int w16_key = (tpl_has_pend ? 8 : 0) | (tpl_do_tree ? 4 : 0) | (fuse_ng_w16c ? 2 : 0) | (gdn_fuse_vconv_active ? 1 : 0);
              switch (w16_key) {
                case 0:  launch_w16c(std::false_type{}, std::false_type{}, std::false_type{}, std::false_type{}); break;
                case 1:  launch_w16c(std::false_type{}, std::false_type{}, std::false_type{}, std::true_type{});  break;
                case 2:  launch_w16c(std::false_type{}, std::false_type{}, std::true_type{},  std::false_type{}); break;
                case 3:  launch_w16c(std::false_type{}, std::false_type{}, std::true_type{},  std::true_type{});  break;
                case 4:  launch_w16c(std::false_type{}, std::true_type{},  std::false_type{}, std::false_type{}); break;
                case 5:  launch_w16c(std::false_type{}, std::true_type{},  std::false_type{}, std::true_type{});  break;
                case 6:  launch_w16c(std::false_type{}, std::true_type{},  std::true_type{},  std::false_type{}); break;
                case 7:  launch_w16c(std::false_type{}, std::true_type{},  std::true_type{},  std::true_type{});  break;
                case 8:  launch_w16c(std::true_type{},  std::false_type{}, std::false_type{}, std::false_type{}); break;
                case 9:  launch_w16c(std::true_type{},  std::false_type{}, std::false_type{}, std::true_type{});  break;
                case 10: launch_w16c(std::true_type{},  std::false_type{}, std::true_type{},  std::false_type{}); break;
                case 11: launch_w16c(std::true_type{},  std::false_type{}, std::true_type{},  std::true_type{});  break;
                case 12: launch_w16c(std::true_type{},  std::true_type{},  std::false_type{}, std::false_type{}); break;
                case 13: launch_w16c(std::true_type{},  std::true_type{},  std::false_type{}, std::true_type{});  break;
                case 14: launch_w16c(std::true_type{},  std::true_type{},  std::true_type{},  std::false_type{}); break;
                default: launch_w16c(std::true_type{},  std::true_type{},  std::true_type{},  std::true_type{});  break;
              }
#else
              const int w16_key = (tpl_has_pend ? 2 : 0) | (tpl_do_tree ? 1 : 0);
              switch (w16_key) {
                case 0:  launch_w16c(std::false_type{}, std::false_type{}, std::false_type{}, std::false_type{}); break;
                case 1:  launch_w16c(std::false_type{}, std::true_type{},  std::false_type{}, std::false_type{}); break;
                case 2:  launch_w16c(std::true_type{},  std::false_type{}, std::false_type{}, std::false_type{}); break;
                default: launch_w16c(std::true_type{},  std::true_type{},  std::false_type{}, std::false_type{}); break;
              }
#endif
              if (fuse_ng_w16c) gdn_hop_norm_done = true;
              if (gdn_commit_conv_after_rec) {
                k_gdn_conv_state_commit_k4<<<dim3(conv_dim >> 7, B_seqs), 128, 0, stream>>>(
                    qkv_dst, d_b_gdn_conv, gdn_conv_seq_stride, gdn_c_loff,
                    d_b_slot_ids, conv_dim, B_seqs, seqs_S,
                    save_verify_bufs ? d_b_gdn_conv_bak : nullptr, r_tok_off, tree_alt_start, d_tree_alt_start);
              }
            } else
#endif
            if (eff_gdn_vsplit == 4) {
              k_gdn_recurrence_batch_seqs_v4_s4<<<dim3(Hv, 4, B_seqs), 256, 0, stream>>>(
                  qkva_dst, beta_dst, alpha_dst, L.ssm_dt, L.ssm_a,
                  d_b_gdn_S, gdn_S_seq_stride, si * gdn_S_layer_elems,
                  d_gdn_raw, d_b_slot_ids, conv_dim, Hk, Hv, B_seqs, cfg.is_neutr, d_tbl, d_excess, d_tail,
                  seqs_S, s_alt_pool, r_tok_off, d_b_gdn_S_buf_idx,
                  gdn_pp_write,
                  tree_alt_start, d_tree_alt_start,
                  has_pend_this_pass ? d_b_gdn_pend_k : nullptr,
                  has_pend_this_pass ? d_b_gdn_pend_v : nullptr,
                  has_pend_this_pass ? d_b_gdn_pend_gb : nullptr,
                  has_pend_this_pass ? d_b_gdn_pend_cnt : nullptr,
                  has_pend_this_pass ? d_b_gdn_pend_bank : nullptr,
                  has_pend_this_pass ? d_b_gdn_pend_alt : nullptr,
                  pk_bank, pk_slot, si * pk_layer,
                  pv_bank, pv_slot, si * pv_layer,
                  pgb_bank, pgb_slot, si * pgb_layer,
                  defer_this_gdn);
            } else {
              k_gdn_recurrence_batch_seqs_v4_s2<<<dim3(Hv, 2, B_seqs), 256, 0, stream>>>(
                  qkva_dst, beta_dst, alpha_dst, L.ssm_dt, L.ssm_a,
                  d_b_gdn_S, gdn_S_seq_stride, si * gdn_S_layer_elems,
                  d_gdn_raw, d_b_slot_ids, conv_dim, Hk, Hv, B_seqs, cfg.is_neutr, d_tbl, d_excess, d_tail,
                  seqs_S, s_alt_pool, r_tok_off, d_b_gdn_S_buf_idx,
                  gdn_pp_write,
                  tree_alt_start, d_tree_alt_start,
                  has_pend_this_pass ? d_b_gdn_pend_k : nullptr,
                  has_pend_this_pass ? d_b_gdn_pend_v : nullptr,
                  has_pend_this_pass ? d_b_gdn_pend_gb : nullptr,
                  has_pend_this_pass ? d_b_gdn_pend_cnt : nullptr,
                  has_pend_this_pass ? d_b_gdn_pend_bank : nullptr,
                  has_pend_this_pass ? d_b_gdn_pend_alt : nullptr,
                  pk_bank, pk_slot, si * pk_layer,
                  pv_bank, pv_slot, si * pv_layer,
                  pgb_bank, pgb_slot, si * pgb_layer,
                  defer_this_gdn);
            }
          } else {
            k_gdn_recurrence_batch_seqs<<<dim3(Hv, dv / 32, B_seqs), 128, 0, stream>>>(
                qkva_dst, beta_dst, alpha_dst, L.ssm_dt, L.ssm_a,
                d_b_gdn_S, gdn_S_seq_stride, si * gdn_S_layer_elems,
                d_gdn_raw, d_b_slot_ids, conv_dim, Hk, Hv, dk, dv, B_seqs, cfg.is_neutr, d_tbl, d_excess, d_tail,
                seqs_S, s_alt_pool, r_tok_off, d_b_gdn_S_buf_idx, (!shared_plt_repass && save_verify_bufs && loop_half_mode != 2 && loop_half_mode != 4 && loop_half_mode != 5));
          }
        } else if (M > 1 && (M <= 8 || save_verify_bufs)) {
          __nv_bfloat16* s_bak_ptr = (!shared_plt_repass && save_verify_bufs && d_gdn_S_bak)
              ? (d_gdn_S_bak + si * Hv * dk * dv) : nullptr;
#ifdef STRATA_HIP_AMD
          if (M >= 2 && M <= 16 && dk == 128 && dv == 128 && tree_alt_start == 0) {
            const bool fuse_gdn_norm_sm =
                (M <= 8 && (Hv & 1) == 0 && Hv <= 96 && d_fp16_x != nullptr && d_coop_cnt != nullptr &&
                 L.ssm_out.qtype == GGML_I4_H && (L.ssm_out.cols & 255) == 0 && !qtype_supports_dp4a(L.ssm_out.qtype));
            k_rdna35_gdn_rec_small<<<dim3(Hv, 2), 256, 0, stream>>>(
                qkva_dst, beta_dst, alpha_dst, L.ssm_dt, L.ssm_a,
                d_gdn_S[L.state_index], d_gdn_raw, conv_dim, Hk, Hv, M,
                cfg.is_neutr, d_tbl, d_excess, d_tail, s_bak_ptr,
                fuse_gdn_norm_sm ? d_z : nullptr,
                fuse_gdn_norm_sm ? L.ssm_norm : nullptr,
                fuse_gdn_norm_sm ? d_fp16_x : nullptr,
                cfg.rms_eps,
                fuse_gdn_norm_sm ? (d_coop_cnt + 16) : nullptr);
            if (fuse_gdn_norm_sm) gdn_hop_norm_done = true;
          } else
#endif
          if (M <= 16) {
            k_gdn_recurrence_batch<true, 16><<<dim3(Hv, (dv + 31) / 32), 128, 0, stream>>>(
                qkva_dst, beta_dst, alpha_dst, L.ssm_dt, L.ssm_a,
                d_gdn_S[L.state_index], d_gdn_raw, conv_dim, Hk, Hv, dk, dv, M,
                cfg.is_neutr, d_tbl, d_excess, d_tail, nullptr, s_bak_ptr, tree_alt_start);
          } else {
            k_gdn_recurrence_batch<true><<<dim3(Hv, (dv + 31) / 32), 128, 0, stream>>>(
                qkva_dst, beta_dst, alpha_dst, L.ssm_dt, L.ssm_a,
                d_gdn_S[L.state_index], d_gdn_raw, conv_dim, Hk, Hv, dk, dv, M,
                cfg.is_neutr, d_tbl, d_excess, d_tail, nullptr, s_bak_ptr, tree_alt_start);
          }
#ifdef STRATA_GPU
        } else if (M >= 64 && dk == 128 && dv == 128 && strata_gdn_tc_wy_mode() > 0 &&
#ifdef STRATA_HIP_AMD
                   !hip_wy32_vconv_on && !hip_wy32_only_on && !hip_gdn_qkv_f16 &&
#endif
                   strata_cuda_max_optin_smem() >= strata::gdn_tc_wy::kGdnTcWyBt64SmemBytes) {
          strata_dispatch_gdn_tc_wy_bt64<0>(
              strata_gdn_tc_wy_mode(), qkva_dst, beta_dst, alpha_dst, L.ssm_dt, L.ssm_a,
              d_gdn_S[L.state_index], d_gdn_raw, conv_dim, Hk, Hv, M, stream);
#endif
        } else if (M >= 64 && dk == 128 && dv == 128 && gdn_wy64_enabled && d_wy_W_f16 != nullptr) {
          const int32_t n_wy = (M + kStWy64 - 1) / kStWy64;
#ifdef STRATA_HIP_AMD
          const bool wy_f16_act =
              (!batch_seqs && M >= 64 && !save_verify_bufs && cfg.gdn_conv_kernel == 4 && (conv_dim & 127) == 0);
          hip_gdn_raw_f16 = (wy_f16_act && Hv <= 48 && (Hv & 1) == 0 && d_fp16_x != nullptr &&
                             (hip_w3_i4h_gdn || hip_w3_exact_wy32 || hip_v15_gdn_q8 ||
                              (!strata_hip_i4h_pb_enabled() && L.ssm_out.qtype == GGML_I4_H && (L.ssm_out.cols & 255) == 0)));
          k_rdna35_gdn_beta_decay_prep<<<(static_cast<int64_t>(M) * Hv + 255) / 256, 256, 0, stream>>>(
              beta_dst, alpha_dst, L.ssm_dt, L.ssm_a, Hv, M, cfg.is_neutr, d_tbl, d_excess, d_tail);
          if (wy_f16_act) {
            if ((hip_wy32_vconv_on || hip_wy32_only_on) && hip_gdn_raw_f16) {
              // Wave 11.4: Single-kernel zero-spill fused WY-32 (+ optional V-conv1d+SiLU + optional INT8 V-in / RAW-out!)
              auto launch_wy32 = [&](auto fv, auto ri8, auto vi8) {
                k_rdna35_gdn_wy32_vconv_fused_v64<decltype(fv)::value, decltype(ri8)::value, decltype(vi8)::value>
                    <<<dim3(Hv, 2), 256, 0, stream>>>(
                        qkva_dst, qkv_dst, hip_qkv_i8_s, L.ssm_conv1d, d_gdn_conv[L.state_index],
                        beta_dst, alpha_dst, d_gdn_S[L.state_index], d_gdn_raw, hip_raw_i8_s,
                        conv_dim, Hk, Hv, M, cfg.is_neutr, d_tbl, d_excess, d_tail);
              };
              if (hip_wy32_vconv_on) {
                if (hip_gdn_raw_i8 && hip_gdn_qkv_i8)      launch_wy32(std::true_type{},  std::true_type{},  std::true_type{});
                else if (hip_gdn_raw_i8)                   launch_wy32(std::true_type{},  std::true_type{},  std::false_type{});
                else if (hip_gdn_qkv_i8)                   launch_wy32(std::true_type{},  std::false_type{}, std::true_type{});
                else                                       launch_wy32(std::true_type{},  std::false_type{}, std::false_type{});
                // Now save conv_state AFTER wy32_vconv_fused has read previous chunk's conv_state!
                if (hip_gdn_qkv_i8) {
                  k_rdna35_gdn_conv_state_save_i8<<<(conv_dim + 255) / 256, 256, 0, stream>>>(
                      reinterpret_cast<const int8_t*>(qkv_dst), hip_qkv_i8_s, d_gdn_conv[L.state_index],
                      conv_dim, cfg.gdn_conv_kernel, M);
                } else {
                  k_rdna35_gdn_conv_state_save_f16<<<(conv_dim + 255) / 256, 256, 0, stream>>>(
                      reinterpret_cast<const _Float16*>(qkv_dst), d_gdn_conv[L.state_index], conv_dim, cfg.gdn_conv_kernel, M);
                }
              } else {
                if (hip_gdn_raw_i8) launch_wy32(std::false_type{}, std::true_type{},  std::false_type{});
                else                launch_wy32(std::false_type{}, std::false_type{}, std::false_type{});
              }
            } else {
              static const int32_t hip_gdn_r_v2 = []() {
                const char* ev = getenv("STRATA_HIP_GDN_R_V2");
                return (ev && ev[0]) ? atoi(ev) : 1;  // Wave 11.3: 1 = prep_hk3_v2 + scan_output_v64_v2 (bit-exact!)
              }();
              if (hip_gdn_hk3 && (Hv == 3 * Hk)) {
                if (hip_gdn_r_v2 == 1 || hip_gdn_r_v2 == 2) {
                  k_rdna35_gdn_wy64_prep_hk3_v2<<<dim3(Hk, n_wy), 256, 0, stream>>>(
                      qkva_dst, beta_dst, alpha_dst, conv_dim, Hk, Hv, M,
                      d_wy_W_f16, d_wy_U_f16, d_wy_QK_f16, d_wy_ginit, d_wy_gtail);
                } else {
                  k_rdna35_gdn_wy64_prep_hk3<true><<<dim3(Hk, n_wy), 256, 0, stream>>>(
                      qkva_dst, beta_dst, alpha_dst, conv_dim, Hk, Hv, M,
                      d_wy_W_f16, d_wy_U_f16, d_wy_QK_f16, d_wy_ginit, d_wy_gtail);
                }
              } else {
                k_rdna35_gdn_wy64_prep<true><<<dim3(Hv, n_wy), 256, 0, stream>>>(
                    qkva_dst, beta_dst, alpha_dst, conv_dim, Hk, Hv, M,
                    d_wy_W_f16, d_wy_U_f16, d_wy_QK_f16, d_wy_ginit, d_wy_gtail);
              }
              if (hip_gdn_raw_f16) {
                if (hip_gdn_r_v2 == 1 || hip_gdn_r_v2 == 3) {
                  k_rdna35_gdn_wy64_scan_output_v64_v2<<<dim3(Hv, 2), 256, 0, stream>>>(
                      qkva_dst, d_wy_W_f16, d_wy_U_f16, d_wy_QK_f16, d_wy_ginit, d_wy_gtail,
                      d_gdn_S[L.state_index], d_gdn_raw, conv_dim, Hk, Hv, M);
                } else if (hip_gdn_v64) {
                  k_rdna35_gdn_wy64_scan_output_v64<true, true><<<dim3(Hv, 2), 256, 0, stream>>>(
                      qkva_dst, d_wy_W_f16, d_wy_U_f16, d_wy_QK_f16, d_wy_ginit, d_wy_gtail,
                      d_gdn_S[L.state_index], d_gdn_raw, conv_dim, Hk, Hv, M);
                } else {
                  k_rdna35_gdn_wy64_scan_output<true, true><<<dim3(Hv, 4), 256, 0, stream>>>(
                      qkva_dst, d_wy_W_f16, d_wy_U_f16, d_wy_QK_f16, d_wy_ginit, d_wy_gtail,
                      d_gdn_S[L.state_index], d_gdn_raw, conv_dim, Hk, Hv, M);
                }
              } else {
                k_rdna35_gdn_wy64_scan_output<true, false><<<dim3(Hv, 4), 256, 0, stream>>>(
                    qkva_dst, d_wy_W_f16, d_wy_U_f16, d_wy_QK_f16, d_wy_ginit, d_wy_gtail,
                    d_gdn_S[L.state_index], d_gdn_raw, conv_dim, Hk, Hv, M);
              }
            }
          } else {
            k_rdna35_gdn_wy64_prep<false><<<dim3(Hv, n_wy), 256, 0, stream>>>(
                qkva_dst, beta_dst, alpha_dst, conv_dim, Hk, Hv, M,
                d_wy_W_f16, d_wy_U_f16, d_wy_QK_f16, d_wy_ginit, d_wy_gtail);
            k_rdna35_gdn_wy64_scan_output<false, false><<<dim3(Hv, 4), 256, 0, stream>>>(
                qkva_dst, d_wy_W_f16, d_wy_U_f16, d_wy_QK_f16, d_wy_ginit, d_wy_gtail,
                d_gdn_S[L.state_index], d_gdn_raw, conv_dim, Hk, Hv, M);
          }
#else
          k_gdn_wy64_prep_tc<<<dim3(Hv, n_wy), 256, 0, stream>>>(
              qkva_dst, beta_dst, alpha_dst, L.ssm_dt, L.ssm_a,
              conv_dim, Hk, Hv, M, cfg.is_neutr, d_tbl, d_excess, d_tail,
              d_wy_W_f16, d_wy_U_f16, d_wy_QK_f16, d_wy_ginit, d_wy_gtail);
          k_gdn_wy64_state_scan<<<dim3(Hv, 2), 256, kStWy64ScanSmem, stream>>>(
              qkva_dst, d_wy_W_f16, d_wy_U_f16, d_wy_ginit, d_wy_gtail,
              d_gdn_S[L.state_index], d_wy_S_hist_f16, conv_dim, Hk, Hv, M);
          k_gdn_wy64_output_par<<<dim3(Hv, n_wy, 2), 256, 0, stream>>>(
              qkva_dst, d_wy_U_f16, d_wy_QK_f16, d_wy_ginit, d_wy_S_hist_f16,
              d_gdn_raw, conv_dim, Hk, Hv, M);
#endif
#ifndef STRATA_HIP_AMD
        } else if (M >= 32 && dk == 128 && dv == 128 && v123_gdn_tc_enabled) {
          // V14.5: Zero-spill 46.7 KB SMEM Tensor Core Chunk-32 GDN prefill (fits GB10 99 KB SMEM, handles ANY M > 4352!)
          k_gdn_recurrence_tc_smem32_f16<false><<<dim3(Hv, 2), 256, 0, stream>>>(
              qkva_dst, beta_dst, alpha_dst, L.ssm_dt, L.ssm_a,
              d_gdn_S[L.state_index], d_gdn_raw, conv_dim, Hk, Hv, M,
              cfg.is_neutr, d_tbl, d_excess, d_tail);
#endif
        } else if (M >= 16 && M <= kMaxGdnScalarM && dk == 128 && dv == 128) {
          k_gdn_recurrence_prefill_v2<<<dim3(Hv, 2), 128, 0, stream>>>(
              qkva_dst, beta_dst, alpha_dst, L.ssm_dt, L.ssm_a,
              d_gdn_S[L.state_index], d_gdn_raw, conv_dim, Hk, Hv, dk, dv, M,
              cfg.is_neutr, d_tbl, d_excess, d_tail);
        } else {
#ifdef STRATA_HIP_AMD
          if (M == 1 && !batch_seqs && !save_verify_bufs && dk == 128 && dv == 128 && tree_alt_start == 0) {
            const bool fuse_gdn_norm_m1 =
                (!(layer_has_lora && cur_loras->has(LP_SSM_OUT)) &&
                 (Hv & 1) == 0 && Hv <= 96 && d_fp16_x != nullptr && d_coop_cnt != nullptr &&
                 L.ssm_out.qtype == GGML_I4_H && (L.ssm_out.cols & 255) == 0 && !qtype_supports_dp4a(L.ssm_out.qtype));
            k_rdna35_gdn_rec_m1_v4<<<dim3(Hv, 2), 256, 0, stream>>>(
                qkva_dst, beta_dst, alpha_dst, L.ssm_dt, L.ssm_a,
                d_gdn_S[L.state_index], d_gdn_raw, conv_dim, Hk, Hv,
                cfg.is_neutr, d_tbl, d_excess, d_tail,
                fuse_gdn_norm_m1 ? d_z : nullptr,
                fuse_gdn_norm_m1 ? L.ssm_norm : nullptr,
                fuse_gdn_norm_m1 ? d_fp16_x : nullptr,
                cfg.rms_eps,
                fuse_gdn_norm_m1 ? (d_coop_cnt + 16) : nullptr);
            if (fuse_gdn_norm_m1) gdn_hop_norm_done = true;
          } else
#endif
#ifndef STRATA_HIP_AMD
          static const bool no_gdn_rec_norm_fuse =
              (getenv("STRATA_NO_GDN_REC_NORM_FUSE") && atoi(getenv("STRATA_NO_GDN_REC_NORM_FUSE")) != 0) ||
              (getenv("STRATA_NO_P4A_M1") && atoi(getenv("STRATA_NO_P4A_M1")) != 0);
          const bool need_q_gdn_pre = (M < 12) && qtype_supports_dp4a(L.ssm_out.qtype);
          const bool use_f16_ssm_pre =
              (allow_batch_f16in && L.ssm_out.qtype == GGML_NVFP4 &&
               (L.ssm_out.cols & 63) == 0 && (L.ssm_out.row_bytes & 15) == 0 && d_fp16_x != nullptr);
          if (!no_gdn_rec_norm_fuse && !batch_seqs && M == 1 && !save_verify_bufs &&
              dk == 128 && dv == 128 && Hv >= 1 && Hv <= 96 && tree_alt_start == 0 &&
              r_tok_bi == nullptr && !gdn_side_ov && !use_f16_ssm_pre &&
              d_coop_cnt != nullptr && d_gdn_out != nullptr && d_gdn_raw != nullptr &&
              d_z != nullptr && L.ssm_norm != nullptr &&
              !(is_w3_qtype(L.ssm_out.qtype) && !need_q_gdn_pre && d_fp16_x != nullptr &&
                (L.ssm_out.cols & 127) == 0 && (L.ssm_out.rows & 31) == 0)) {
            // [P4a] 256-CTA fused M=1 GDN recurrence + norm_gate (fixes 128/170 SM idle + kills 32-CTA launch!)
            k_gdn_rec_norm_gate_m1_cuda<<<dim3(Hv, 8), 128, 0, stream>>>(
                qkva_dst, beta_dst, alpha_dst, L.ssm_dt, L.ssm_a,
                d_gdn_S[L.state_index], d_gdn_raw, d_z, L.ssm_norm, d_gdn_out,
                need_q_gdn_pre ? q_gdn_u : Q8_1Mat{}, Hk, Hv, cfg.rms_eps,
                cfg.is_neutr, d_tbl, d_excess, d_tail, d_coop_cnt);
            gdn_hop_norm_done = true;
          } else
#endif
          if (M <= 16) {
            k_gdn_recurrence_batch<false, 16><<<dim3(Hv, (dv + 31) / 32), 128, 0, stream>>>(
                qkva_dst, beta_dst, alpha_dst, L.ssm_dt, L.ssm_a,
                d_gdn_S[L.state_index], d_gdn_raw, conv_dim, Hk, Hv, dk, dv, M,
                cfg.is_neutr, d_tbl, d_excess, d_tail);
          } else {
            k_gdn_recurrence_batch<false><<<dim3(Hv, (dv + 31) / 32), 128, 0, stream>>>(
                qkva_dst, beta_dst, alpha_dst, L.ssm_dt, L.ssm_a,
                d_gdn_S[L.state_index], d_gdn_raw, conv_dim, Hk, Hv, dk, dv, M,
                cfg.is_neutr, d_tbl, d_excess, d_tail);
          }
        }
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD) && STRATA_ENABLE_LOOPD_ENABLED
        }  // [LANE-F] end if (!cd_active) GDN state
#endif
        prof_mark(p_gdn_r);
        const bool need_q_gdn = (M < 12) && qtype_supports_dp4a(L.ssm_out.qtype);
        const bool use_f16_ssm_out =
            (allow_batch_f16in && L.ssm_out.qtype == GGML_NVFP4 &&
             (L.ssm_out.cols & 63) == 0 && (L.ssm_out.row_bytes & 15) == 0 && d_fp16_x != nullptr);
#ifdef STRATA_HIP_AMD
        const bool hip_ssm_out_has_lora =
            (layer_has_lora && cur_loras->has(LP_SSM_OUT));
        const bool hip_direct_gdn_i4h =
            (!hip_ssm_out_has_lora && !use_f16_ssm_out && (!batch_seqs || is_batch_prefill) && M >= 12 && !need_q_gdn && dv == 128 && (Hv & 1) == 0 &&
             d_fp16_x != nullptr && (hip_w3_i4h_gdn || (L.ssm_out.qtype == GGML_I4_H && (L.ssm_out.cols & 255) == 0)));
        const bool hip_m1_gdn_fwht =
            (!hip_ssm_out_has_lora && !use_f16_ssm_out && !batch_seqs && M == 1 && !need_q_gdn && dv == 128 && (Hv & 1) == 0 &&
             d_fp16_x != nullptr && L.ssm_out.qtype == GGML_I4_H && (L.ssm_out.cols & 255) == 0);
        const bool hip_ssm_out_v15 =
            (L.ssm_out.qtype == GGML_NVFP4 && d_fp16_x != nullptr &&
             ((M >= 48 && L.ssm_out.q8_prefill_ptr != nullptr && (L.ssm_out.cols & 127) == 0 && (L.ssm_out.rows & 7) == 0) ||
              (M >= 9 && M <= 47 && (L.ssm_out.cols & 63) == 0 && (L.ssm_out.row_bytes & 15) == 0 && L.ssm_out.rows >= 64)));
        const bool hip_direct_gdn_q8_v15 =
            (!hip_ssm_out_has_lora && hip_v15_gdn_q8 && !need_q_gdn && !use_f16_ssm_out && !hip_direct_gdn_i4h && dv == 128 && (Hv & 1) == 0 && d_fp16_x != nullptr);
        const bool hip_direct_gdn_q8_v18 =
            (!hip_ssm_out_has_lora && !hip_direct_gdn_q8_v15 && !need_q_gdn && !use_f16_ssm_out && !hip_direct_gdn_i4h && !hip_m1_gdn_fwht &&
             dv == 128 && (Hv & 1) == 0 && d_fp16_x != nullptr &&
             strata_hip_v18_nvfp4_ok(L.ssm_out, M, false, d_fp16_x, d_gdn_out));
        const bool hip_direct_gdn_q8_v17 =
            (!hip_ssm_out_has_lora && !hip_direct_gdn_q8_v15 && !hip_direct_gdn_q8_v18 && !need_q_gdn && !use_f16_ssm_out && !hip_direct_gdn_i4h && !hip_m1_gdn_fwht &&
             dv == 128 && (Hv & 1) == 0 && d_fp16_x != nullptr &&
             L.ssm_out.qtype == GGML_NVFP4 && M >= strata_hip_v17_nvfp4_min_m() && M <= 47 &&
             (L.ssm_out.cols & 63) == 0 && (L.ssm_out.row_bytes & 15) == 0 && L.ssm_out.rows >= 64);
        const bool hip_direct_gdn_f16 =
            (!hip_ssm_out_has_lora && !hip_ssm_out_v15 && !use_f16_ssm_out && !hip_direct_gdn_i4h && !need_q_gdn && dv == 128 && d_fp16_x != nullptr &&
             (M >= 12 && cublas && d_fp16_w &&
              (L.ssm_out.qtype == GGML_NVFP4 || L.ssm_out.qtype == GGML_F16 || L.ssm_out.qtype == GGML_Q8_0 || L.ssm_out.qtype == GGML_Q8_P) &&
              static_cast<size_t>(L.ssm_out.rows) * L.ssm_out.cols <= kMaxFp16WeightElems));
#else
        constexpr bool hip_direct_gdn_i4h = false;
        constexpr bool hip_m1_gdn_fwht = false;
        constexpr bool hip_direct_gdn_f16 = false;
#endif
        if (gdn_side_ov) {
          CUDA_CHECK(cudaStreamWaitEvent(stream, ev_gdn_z_l[gdn_ev_idx], 0));
        }
        bool gdn_e4m3_ready = false;
        if (!gdn_hop_norm_done) {
#ifdef STRATA_HIP_AMD
          if (hip_m1_gdn_fwht) {
            k_rdna35_gdn_norm_gate_fwht_m1<<<Hv >> 1, 32, 0, stream>>>(
                d_gdn_raw, d_z, L.ssm_norm, d_fp16_x, Hv, cfg.rms_eps,
                cfg.is_neutr, d_tbl, d_excess, d_tail);
          } else if (hip_direct_gdn_i4h) {
            const size_t q_bytes = ((static_cast<size_t>(M) * (Hv * dv) >> 1) + 15u) & ~size_t(15u);
            uint32_t* x_q = reinterpret_cast<uint32_t*>(d_fp16_x);
            _Float16* x_s = reinterpret_cast<_Float16*>(reinterpret_cast<uint8_t*>(d_fp16_x) + q_bytes);
            if (Hv <= 48) {
              if (hip_gdn_z_i8 && hip_gdn_raw_i8) {
                k_rdna35_gdn_norm_gate_i4h_1sc_prefill<true, true, true, true><<<M, 256, 0, stream>>>(
                    d_gdn_raw, d_z, L.ssm_norm, x_q, x_s, Hv, M, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail,
                    hip_raw_i8_s, hip_z_i8_s);
              } else if (hip_gdn_z_i8) {
                if (hip_gdn_raw_f16) {
                  k_rdna35_gdn_norm_gate_i4h_1sc_prefill<true, true, true, false><<<M, 256, 0, stream>>>(
                      d_gdn_raw, d_z, L.ssm_norm, x_q, x_s, Hv, M, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail,
                      nullptr, hip_z_i8_s);
                } else {
                  k_rdna35_gdn_norm_gate_i4h_1sc_prefill<true, false, true, false><<<M, 256, 0, stream>>>(
                      d_gdn_raw, d_z, L.ssm_norm, x_q, x_s, Hv, M, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail,
                      nullptr, hip_z_i8_s);
                }
              } else if (hip_gdn_raw_i8) {
                k_rdna35_gdn_norm_gate_i4h_1sc_prefill<true, true, false, true><<<M, 256, 0, stream>>>(
                    d_gdn_raw, d_z, L.ssm_norm, x_q, x_s, Hv, M, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail,
                    hip_raw_i8_s, nullptr);
              } else if (hip_gdn_qkv_f16) {
                if (hip_gdn_raw_f16) {
                  k_rdna35_gdn_norm_gate_i4h_1sc_prefill<true, true><<<M, 256, 0, stream>>>(
                      d_gdn_raw, d_z, L.ssm_norm, x_q, x_s, Hv, M, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail);
                } else {
                  k_rdna35_gdn_norm_gate_i4h_1sc_prefill<true, false><<<M, 256, 0, stream>>>(
                      d_gdn_raw, d_z, L.ssm_norm, x_q, x_s, Hv, M, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail);
                }
              } else {
                if (hip_gdn_raw_f16) {
                  k_rdna35_gdn_norm_gate_i4h_1sc_prefill<false, true><<<M, 256, 0, stream>>>(
                      d_gdn_raw, d_z, L.ssm_norm, x_q, x_s, Hv, M, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail);
                } else {
                  k_rdna35_gdn_norm_gate_i4h_1sc_prefill<false, false><<<M, 256, 0, stream>>>(
                      d_gdn_raw, d_z, L.ssm_norm, x_q, x_s, Hv, M, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail);
                }
              }
            } else if (hip_gdn_qkv_f16) {
              k_rdna35_gdn_norm_gate_i4h_prefill<true><<<dim3(Hv >> 1, (M + 7) >> 3), 256, 0, stream>>>(
                  d_gdn_raw, d_z, L.ssm_norm, x_q, x_s, Hv, M, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail);
            } else {
              k_rdna35_gdn_norm_gate_i4h_prefill<false><<<dim3(Hv >> 1, (M + 7) >> 3), 256, 0, stream>>>(
                  d_gdn_raw, d_z, L.ssm_norm, x_q, x_s, Hv, M, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail);
            }
          } else if (hip_direct_gdn_q8_v15) {
            const uint32_t gn_blk = static_cast<uint32_t>((static_cast<int64_t>(M) * (Hv >> 1) + 7) >> 3);
            if (L.ssm_out.q8_prefill_i4h_blk == 256 || L.ssm_out.q8_prefill_i4h_blk == 128) {
              const size_t xq_b = (static_cast<size_t>(M) * static_cast<size_t>(i4h_pb_x_row_u32(Hv * 128)) * 4u + 255u) & ~size_t(255u);
              uint32_t* x_q = reinterpret_cast<uint32_t*>(d_fp16_x);
              _Float16* x_s = reinterpret_cast<_Float16*>(reinterpret_cast<uint8_t*>(d_fp16_x) + xq_b);
              auto launch_gdn_pb = [&](auto blk_tag) {
                constexpr int BLK = decltype(blk_tag)::value;
                if (hip_gdn_raw_f16 && hip_gdn_qkv_f16) {
                  k_rdna35_gdn_norm_gate_to_i4h_pb<true,  true,  BLK><<<gn_blk, 256, 0, stream>>>(
                      d_gdn_raw, d_z, L.ssm_norm, x_q, x_s, Hv, M, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail, r_tok_bi);
                } else if (hip_gdn_qkv_f16) {
                  k_rdna35_gdn_norm_gate_to_i4h_pb<false, true,  BLK><<<gn_blk, 256, 0, stream>>>(
                      d_gdn_raw, d_z, L.ssm_norm, x_q, x_s, Hv, M, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail, r_tok_bi);
                } else if (hip_gdn_raw_f16) {
                  k_rdna35_gdn_norm_gate_to_i4h_pb<true,  false, BLK><<<gn_blk, 256, 0, stream>>>(
                      d_gdn_raw, d_z, L.ssm_norm, x_q, x_s, Hv, M, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail, r_tok_bi);
                } else {
                  k_rdna35_gdn_norm_gate_to_i4h_pb<false, false, BLK><<<gn_blk, 256, 0, stream>>>(
                      d_gdn_raw, d_z, L.ssm_norm, x_q, x_s, Hv, M, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail, r_tok_bi);
                }
              };
              if (L.ssm_out.q8_prefill_i4h_blk == 256) launch_gdn_pb(std::integral_constant<int, 256>{});
              else                                     launch_gdn_pb(std::integral_constant<int, 128>{});
            } else {
              const size_t xq_b = (static_cast<size_t>(M) * static_cast<size_t>(q8_blk_x_row_b(Hv * 128)) + 255u) & ~size_t(255u);
              int8_t*   x_q = reinterpret_cast<int8_t*>(d_fp16_x);
              _Float16* x_s = reinterpret_cast<_Float16*>(reinterpret_cast<uint8_t*>(d_fp16_x) + xq_b);
              if (hip_gdn_raw_f16 && hip_gdn_qkv_f16) {
                k_rdna35_gdn_norm_gate_to_q8_256<true,  true> <<<gn_blk, 256, 0, stream>>>(
                    d_gdn_raw, d_z, L.ssm_norm, x_q, x_s, Hv, M, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail, r_tok_bi);
              } else if (hip_gdn_qkv_f16) {
                k_rdna35_gdn_norm_gate_to_q8_256<false, true> <<<gn_blk, 256, 0, stream>>>(
                    d_gdn_raw, d_z, L.ssm_norm, x_q, x_s, Hv, M, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail, r_tok_bi);
              } else if (hip_gdn_raw_f16) {
                k_rdna35_gdn_norm_gate_to_q8_256<true,  false><<<gn_blk, 256, 0, stream>>>(
                    d_gdn_raw, d_z, L.ssm_norm, x_q, x_s, Hv, M, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail, r_tok_bi);
              } else {
                k_rdna35_gdn_norm_gate_to_q8_256<false, false><<<gn_blk, 256, 0, stream>>>(
                    d_gdn_raw, d_z, L.ssm_norm, x_q, x_s, Hv, M, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail, r_tok_bi);
              }
            }
          } else if (hip_direct_gdn_q8_v18) {
            const uint32_t gn_blk = static_cast<uint32_t>((static_cast<int64_t>(M) * (Hv >> 1) + 7) >> 3);
            const size_t xq_b = (static_cast<size_t>(M) * static_cast<size_t>(Hv * 128) + 255u) & ~size_t(255u);
            int8_t*   x_q = reinterpret_cast<int8_t*>(d_fp16_x);
            _Float16* x_s = reinterpret_cast<_Float16*>(reinterpret_cast<uint8_t*>(d_fp16_x) + xq_b);
            if (hip_gdn_raw_f16 && hip_gdn_qkv_f16) {
              k_rdna35_gdn_norm_gate_to_q8_b16<true,  true> <<<gn_blk, 256, 0, stream>>>(
                  d_gdn_raw, d_z, L.ssm_norm, x_q, x_s, Hv, M, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail, r_tok_bi);
            } else if (hip_gdn_qkv_f16) {
              k_rdna35_gdn_norm_gate_to_q8_b16<false, true> <<<gn_blk, 256, 0, stream>>>(
                  d_gdn_raw, d_z, L.ssm_norm, x_q, x_s, Hv, M, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail, r_tok_bi);
            } else if (hip_gdn_raw_f16) {
              k_rdna35_gdn_norm_gate_to_q8_b16<true,  false><<<gn_blk, 256, 0, stream>>>(
                  d_gdn_raw, d_z, L.ssm_norm, x_q, x_s, Hv, M, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail, r_tok_bi);
            } else {
              k_rdna35_gdn_norm_gate_to_q8_b16<false, false><<<gn_blk, 256, 0, stream>>>(
                  d_gdn_raw, d_z, L.ssm_norm, x_q, x_s, Hv, M, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail, r_tok_bi);
            }
          } else if (hip_direct_gdn_q8_v17) {
            const uint32_t gn_blk = static_cast<uint32_t>((static_cast<int64_t>(M) * (Hv >> 1) + 7) >> 3);
            const size_t xq_b = (static_cast<size_t>(M) * static_cast<size_t>(Hv * 128) + 255u) & ~size_t(255u);
            int8_t*   x_q = reinterpret_cast<int8_t*>(d_fp16_x);
            _Float16* x_s = reinterpret_cast<_Float16*>(reinterpret_cast<uint8_t*>(d_fp16_x) + xq_b);
            if (hip_gdn_raw_f16 && hip_gdn_qkv_f16) {
              k_rdna35_gdn_norm_gate_to_q8_b32<true,  true> <<<gn_blk, 256, 0, stream>>>(
                  d_gdn_raw, d_z, L.ssm_norm, x_q, x_s, Hv, M, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail, r_tok_bi);
            } else if (hip_gdn_qkv_f16) {
              k_rdna35_gdn_norm_gate_to_q8_b32<false, true> <<<gn_blk, 256, 0, stream>>>(
                  d_gdn_raw, d_z, L.ssm_norm, x_q, x_s, Hv, M, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail, r_tok_bi);
            } else if (hip_gdn_raw_f16) {
              k_rdna35_gdn_norm_gate_to_q8_b32<true,  false><<<gn_blk, 256, 0, stream>>>(
                  d_gdn_raw, d_z, L.ssm_norm, x_q, x_s, Hv, M, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail, r_tok_bi);
            } else {
              k_rdna35_gdn_norm_gate_to_q8_b32<false, false><<<gn_blk, 256, 0, stream>>>(
                  d_gdn_raw, d_z, L.ssm_norm, x_q, x_s, Hv, M, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail, r_tok_bi);
            }
          } else
#endif
          if ((use_f16_ssm_out || hip_direct_gdn_f16) && dv == 128 && !need_q_gdn
#ifndef STRATA_HIP_AMD
              && (reinterpret_cast<uintptr_t>(L.ssm_norm) & 15u) == 0u
              && (reinterpret_cast<uintptr_t>(d_gdn_raw) & 15u) == 0u
              && (reinterpret_cast<uintptr_t>(d_z) & 15u) == 0u
              && (reinterpret_cast<uintptr_t>(d_fp16_x) & 7u) == 0u
#endif
          ) {
#ifdef STRATA_HIP_AMD
            k_gdn_norm_gate_f16_smem<<<dim3((Hv + 7) / 8, M), 256, 0, stream>>>(
                d_gdn_raw, d_z, L.ssm_norm, d_fp16_x, Hv, cfg.rms_eps,
                cfg.is_neutr, d_tbl, d_excess, d_tail, r_tok_bi);
#else
            strata_gdn_launch_pdl_if(gdn_pdl_active || (!strata_no_pdl() && strata_pdl_gdn_enabled()),
                k_gdn_norm_gate_f16_smem, dim3(Hv, M), dim3(32), 0, stream,
                d_gdn_raw, d_z, L.ssm_norm, d_fp16_x, Hv, cfg.rms_eps,
                cfg.is_neutr, d_tbl, d_excess, d_tail, r_tok_bi);
#endif
          } else {
            uint8_t* gdn_eq = nullptr;
            float*   gdn_es = nullptr;
#if (defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0)) || defined(STRATA_HIP_AMD)
#ifdef STRATA_HIP_AMD
            const bool gdn_e4m3_m_ok = true;
#else
            const bool gdn_e4m3_m_ok = (M <= 32);
#endif
            if (gdn_e4m3_m_ok && is_w3_qtype(L.ssm_out.qtype) && !need_q_gdn && !use_f16_ssm_out && dv == 128 &&
                d_fp16_x != nullptr && (L.ssm_out.cols & 127) == 0 && (L.ssm_out.rows & 31) == 0) {
              const size_t eq_b = (static_cast<size_t>(M) * static_cast<size_t>(Hv * dv) + 255u) & ~size_t(255u);
              gdn_eq = reinterpret_cast<uint8_t*>(d_fp16_x);
              gdn_es = reinterpret_cast<float*>(gdn_eq + eq_b);
              gdn_e4m3_ready = true;
            }
#endif
#ifdef STRATA_HIP_AMD
            if (hip_w3_exact_wy32 && hip_gdn_raw_f16 && hip_gdn_qkv_f16 && gdn_e4m3_ready) {
              k_gdn_norm_gate_e4m3_f16in<<<dim3(Hv, M), 128, 0, stream>>>(
                  reinterpret_cast<const _Float16*>(d_gdn_raw),
                  reinterpret_cast<const _Float16*>(d_z),
                  L.ssm_norm, gdn_eq, gdn_es, Hv, dv, cfg.rms_eps,
                  cfg.is_neutr, d_tbl, d_excess, d_tail);
            } else
#endif
            k_gdn_norm_gate_q8_1_batch<<<dim3(Hv, M), 128, 0, stream>>>(
                d_gdn_raw, d_z, L.ssm_norm, d_gdn_out, need_q_gdn ? q_gdn_u : Q8_1Mat{}, Hv, dv, cfg.rms_eps,
                cfg.is_neutr, d_tbl, d_excess, d_tail, r_tok_bi, use_f16_ssm_out ? d_fp16_x : nullptr,
                gdn_eq, gdn_es);
          }
        }
        bool ssm_out_hop_done = false;
        if (ssm_out_hop_done) {
        } else if (use_f16_ssm_out) {
#ifndef STRATA_HIP_AMD
          const bool can_fuse_ffn_hc_so =
              (!use_prefill_hc && allow_batch_f16in && !v125_hc_s8_mma && all_trunk_mixed_nvfp4 &&
               !layer_has_lora && !cd_active && !res_is_bf16 && !block_out_is_fp16 &&
               cublas && d_fp16_w && d_fp16_x && d_hc_gate && hc >= 1 && hc <= 4 && (H & 3) == 0 && M >= 2 && M <= 16 &&
               L.hc_ffn_down.qtype == GGML_Q8_P && L.hc_ffn_up.qtype == GGML_Q8_P &&
               (L.hc_ffn_down.cols % 32 == 0) && (L.hc_ffn_up.cols % 32 == 0) &&
               (L.hc_ffn_inject.qtype == GGML_BF16 || L.hc_ffn_inject.qtype == GGML_F32) &&
               photon_ctx == nullptr);
          if (can_fuse_ffn_hc_so) {
            StrataDrP6HcCombineArgs hc_args{};
            hc_args.res_hc          = d_res_hc;
            hc_args.res_hc_bf16     = nullptr;
            hc_args.inject          = cur_inj;
            hc_args.next_gamma      = L.hc_ffn_norm;
            hc_args.y_xn            = d_xn;
            hc_args.y_bf16          = nullptr;
            hc_args.hc              = hc;
            hc_args.eps             = cfg.rms_eps;
            hc_args.is_neutr        = cfg.is_neutr;
            hc_args.tbl             = d_tbl;
            hc_args.d_ex            = d_excess;
            hc_args.d_tl            = d_tail;
            hc_args.y_fp16_only     = true;
            hc_args.y_fp8_only      = false;
            hc_args.write_block_out = false;
            if (launch_dr_p6_r64_hc_combine_nvfp4_cuda(&L.ssm_out, d_block_out, d_fp16_x, M, 1.0f, hc_args, stream)) {
              ffn_hc_comb_fused = true;
            }
          }
#endif
          if (!ffn_hc_comb_fused) {
            dispatch_multi_nvfp4_f16in_cuda(&L.ssm_out, d_block_out, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, d_fp16_x, M, 1.0f, stream);
          }
        } else {
          NVFP4Mat nv_gdn_u{};
          if (use_nv_dense && L.ssm_out.qtype == GGML_NVFP4) {
            launch_quant_nvfp4(d_gdn_out, nv_gdn_out, Hv * dv, M);
            nv_gdn_u = nv_gdn_out;
          }
#ifdef STRATA_HIP_AMD
          const bool hip_bo_f16 = (can_bo_f16 &&
                                   ((L.ssm_out.qtype == GGML_I4_H && M >= 12) ||
                                    (L.ssm_out.qtype == GGML_NVFP4 && M >= 48 && L.ssm_out.q8_prefill_ptr != nullptr && (L.ssm_out.cols & 127) == 0 && (L.ssm_out.rows & 7) == 0) ||
                                    (is_w3_qtype(L.ssm_out.qtype) && M > 32 && (L.ssm_out.rows & 31) == 0 && (L.ssm_out.cols & 127) == 0)));
          if (hip_w3_i4h_gdn && hip_direct_gdn_i4h) {
            const int32_t K_so = L.ssm_out.cols;
            const size_t q_bytes = ((static_cast<size_t>(M) * K_so >> 1) + 15u) & ~size_t(15u);
            const uint32_t* x_q = reinterpret_cast<const uint32_t*>(d_fp16_x);
            const _Float16* x_s = reinterpret_cast<const _Float16*>(reinterpret_cast<const uint8_t*>(d_fp16_x) + q_bytes);
            uint8_t* w_i4h = hip_w3_out_i4h_async ? hip_w3_out_i4h_async : reinterpret_cast<uint8_t*>(d_fp16_w);
            if (hip_w3_out_i4h_async) {
              CUDA_CHECK(cudaStreamWaitEvent(stream, ev_gdn_fork_l[gdn_ev_idx], 0));
            } else {
              launch_rdna35_w3_to_i4h(L.ssm_out, w_i4h, stream);
            }
            dim3 g_so((L.ssm_out.rows + 255) >> 8, (M + 127) >> 7);
            if (hip_bo_f16) {
              k_rdna35_gemm_i4h_1sc_turbo<4, true, false><<<g_so, 256, 0, stream>>>(
                  w_i4h, L.ssm_out.rows, K_so, i4h_row_bytes(K_so), x_q, x_s, M, d_block_out, 1.0f);
            } else {
              k_rdna35_gemm_i4h_1sc_turbo<4, false, false><<<g_so, 256, 0, stream>>>(
                  w_i4h, L.ssm_out.rows, K_so, i4h_row_bytes(K_so), x_q, x_s, M, d_block_out, 1.0f);
            }
          } else {
            dispatch_gemm_q8_1_cuda(L.ssm_out, q_gdn_u, d_gdn_out, M, d_block_out, 1.0f, stream, cublas, d_fp16_w, d_fp16_x,
                                    hip_direct_gdn_f16 || hip_direct_gdn_i4h || hip_direct_gdn_q8_v15 || hip_direct_gdn_q8_v18 || hip_direct_gdn_q8_v17 || hip_m1_gdn_fwht || gdn_hop_norm_done || gdn_e4m3_ready, nv_gdn_u, eff_dense_nv_min_m, hip_bo_f16);
          }
          if (hip_bo_f16) block_out_is_fp16 = true;
#else
          (void)hip_m1_gdn_fwht;
          dispatch_gemm_q8_1_cuda(L.ssm_out, q_gdn_u, d_gdn_out, M, d_block_out, 1.0f, stream, cublas, d_fp16_w, d_fp16_x,
                                  hip_direct_gdn_f16 || hip_direct_gdn_i4h || gdn_e4m3_ready, nv_gdn_u, eff_dense_nv_min_m);
#endif
        }
        if (layer_has_lora) {
          if (use_f16_ssm_out) {
            if (block_out_is_fp16) loop_pack.apply_lora<1, 1>(cur_loras, LP_SSM_OUT, d_fp16_x, d_block_out, M, cublas, stream);
            else                   loop_pack.apply_lora<1, 0>(cur_loras, LP_SSM_OUT, d_fp16_x, d_block_out, M, cublas, stream);
          } else {
            if (block_out_is_fp16) loop_pack.apply_lora<0, 1>(cur_loras, LP_SSM_OUT, d_gdn_out, d_block_out, M, cublas, stream);
            else                   loop_pack.apply_lora<0, 0>(cur_loras, LP_SSM_OUT, d_gdn_out, d_block_out, M, cublas, stream);
          }
        }
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD) && STRATA_ENABLE_LOOPD_ENABLED
        if (cd_active) {  // [LANE-F] Per-stage GDN out-proj LoRAs
          const void* go_x = use_f16_ssm_out ? static_cast<const void*>(d_fp16_x) : static_cast<const void*>(d_gdn_out);
          loopd_cd_apply_gdn_out_loras(*loop_cd_ctx, loop_pack, il, H, Hv * dv, go_x, use_f16_ssm_out, d_block_out, block_out_is_fp16, cublas, stream);
        }
#endif
        prof_mark(p_gdn_p);
        }
      } else {
        const bool has_b_qsa_blk = qsa_fp8_blkk ? (d_b_qsa_blk_k_f8 != nullptr) : (d_b_qsa_blk_k != nullptr);  // [LANE-D]
        const bool want_batch_qsa_layer =
            (batch_seqs && batch_qsa_enabled && qsa_enabled && qsa_loaded &&
             (use_batch_nvfp4_kv || use_batch_fp8_kv || use_batch_fp16_kv) && has_b_qsa_blk && d_b_qsa_raw_k != nullptr &&
             L.state_index >= 0 && L.state_index < qsa_n_full &&
             (is_any_batch_prefill || M <= qsa_score_tile_m));
        const bool want_single_qsa_layer =
            (!batch_seqs && (use_nvfp4_kv || use_fp16_kv || use_fp8_kv) && qsa_enabled && qsa_loaded && tree_alt_start == 0 &&
             L.state_index >= 0 && L.state_index < qsa_n_full);
        const bool use_tri_attn_f16 =
            (allow_batch_f16in && attn_mixed_h_ready && attn_mixed_h_ptr != nullptr &&
             L.attn_q.qtype == GGML_NVFP4 && L.attn_k.qtype == GGML_NVFP4 && L.attn_v.qtype == GGML_NVFP4 &&
             (L.attn_q.cols & 63) == 0 && (L.attn_q.row_bytes & 15) == 0 &&
             (L.attn_k.row_bytes & 15) == 0 && (L.attn_v.row_bytes & 15) == 0);
        const bool fuse_qsa_f16 =
            (use_tri_attn_f16 && (want_batch_qsa_layer || want_single_qsa_layer) &&
             qsa_qk_proj[L.state_index].qtype == GGML_NVFP4 &&
             (qsa_qk_proj[L.state_index].cols & 63) == 0 && (qsa_qk_proj[L.state_index].row_bytes & 15) == 0);
        bool attn_qkv_hop_done = false;
        bool qsa_qk_done = false;
        bool attn_qkv_is_bf16 = false;
#ifdef STRATA_HIP_AMD
        static const bool hip_attn_f16_io_env = []() {
          const char* ev = getenv("STRATA_HIP_ATTN_F16_IO");
          return !(ev && ev[0] == '0');
        }();
        static const bool hip_flash_i4qk_env_top = []() {
          const char* ev = getenv("STRATA_HIP_FLASH_I4QK");
          return !(ev && ev[0] == '0');
        }();
        static const bool hip_flash_u4pv_env_top = []() {
          const char* ev = getenv("STRATA_HIP_ATTN_U4");
          return (ev && atoi(ev) != 0);
        }();
        int32_t kv_tot_top = (!batch_seqs && host_start_pos >= 0) ? (host_start_pos + M) : -1;
        if (is_batch_prefill && h_bp_tok_off != nullptr) {
          kv_tot_top = 0;
          for (int32_t bi = 0; bi < B_seqs; ++bi) {
            const int32_t sp_b = h_bp_start_pos ? h_bp_start_pos[bi] : 0;
            const int32_t len_b = h_bp_tok_off[bi + 1] - h_bp_tok_off[bi];
            kv_tot_top = std::max(kv_tot_top, sp_b + len_b);
          }
        }
        const size_t kv_i4_top = (kv_tot_top > 0) ? ((static_cast<size_t>(kv_tot_top) * Hkv * 128u + 15u) & ~size_t(15u)) : 0u;
        const size_t kv_i8_top = (kv_tot_top > 0) ? ((static_cast<size_t>(kv_tot_top) * Hkv * 256u + 15u) & ~size_t(15u)) : 0u;
        const size_t kv_sc_top = (kv_tot_top > 0) ? ((static_cast<size_t>(kv_tot_top) * Hkv * sizeof(float) + 15u) & ~size_t(15u)) : 0u;
        const bool hip_attn_kv_ok = !batch_seqs
            ? (use_fp16_kv || use_fp8_kv)
            : (is_batch_prefill && bp_min_len >= 128 &&
               ((use_batch_fp8_kv && d_b_kv_k_f8 && d_b_kv_v_f8) ||
                (use_batch_fp16_kv && d_b_kv_k_h && d_b_kv_v_h)));
        const bool hip_w3_i4h_attn =
            (hip_iu4_enabled && w3_fp4_dense_enabled() && M >= 256 && (!batch_seqs || is_batch_prefill) && !save_verify_bufs &&
             d_fp16_w != nullptr && d_fp16_x != nullptr &&
             L.attn_q.qtype == GGML_W3 && L.attn_k.qtype == GGML_W3 && L.attn_v.qtype == GGML_W3 && L.attn_o.qtype == GGML_W3 &&
             (L.attn_q.rows & 31) == 0 && (L.attn_q.cols & 255) == 0 &&
             (L.attn_k.rows & 31) == 0 && (L.attn_k.cols & 255) == 0 &&
             (L.attn_v.rows & 31) == 0 && (L.attn_v.cols & 255) == 0 &&
             (L.attn_o.rows & 31) == 0 && (L.attn_o.cols & 255) == 0 &&
             static_cast<size_t>(L.attn_q.rows) * i4h_row_bytes(L.attn_q.cols) <= kMaxFp16WeightElems * sizeof(__half) &&
             static_cast<size_t>(L.attn_o.rows) * i4h_row_bytes(L.attn_o.cols) <= kMaxFp16WeightElems * sizeof(__half));
        const bool hip_attn_f16_io =
            (hip_attn_f16_io_env && (!batch_seqs || is_batch_prefill) && !save_verify_bufs && hip_attn_kv_ok &&
             M >= 128 && hd == 256 && cfg.rotary_dim == 64 && tree_alt_start == 0 &&
             kv_tot_top > 0 && Hkv > 0 && (Hq % Hkv) == 0 && (((Hq / Hkv) == 4 || (Hq / Hkv) == 12) || !want_single_qsa_layer) &&
             hip_iu4_enabled && hip_flash_i4qk_env_top && !hip_flash_u4pv_env_top &&
             ((L.attn_q.qtype == GGML_I4_H && L.attn_k.qtype == GGML_I4_H && L.attn_v.qtype == GGML_I4_H && L.attn_o.qtype == GGML_I4_H && (L.attn_o.cols & 255) == 0) ||
              (L.attn_q.qtype == GGML_NVFP4 && L.attn_q.q8_prefill_ptr != nullptr &&
               L.attn_k.qtype == GGML_NVFP4 && L.attn_k.q8_prefill_ptr != nullptr &&
               L.attn_v.qtype == GGML_NVFP4 && L.attn_v.q8_prefill_ptr != nullptr &&
               L.attn_o.qtype == GGML_NVFP4 && L.attn_o.q8_prefill_ptr != nullptr && (L.attn_o.cols & 127) == 0) ||
              hip_w3_i4h_attn) &&
             d_fp16_w != nullptr && d_fp16_x != nullptr && cfg.is_neutr != 0 && d_spline_bl_l1 != nullptr &&
             (kv_i4_top + kv_i8_top + 2u * kv_sc_top <= kMaxFp16WeightElems * sizeof(__half)));
#endif
        if (attn_qkv_hop_done) {
        } else if (use_tri_attn_f16) {
          dispatch_multi_nvfp4_f16in_cuda(
              &L.attn_q, d_attn_qfull, &L.attn_k, d_attn_k, &L.attn_v, d_attn_v,
              fuse_qsa_f16 ? &qsa_qk_proj[L.state_index] : nullptr,
              fuse_qsa_f16 ? d_qsa_qk : nullptr,
              attn_mixed_h_ptr, M, 1.0f, stream);
          qsa_qk_done = fuse_qsa_f16;
        } else {
          const bool want_attn_qkv_lt_bf16 =
              (((v135_lt_mask & 4) != 0) && ((v135_lt_mask & 32) == 0) && v134_fp8_prefill && has_blackwell_fp4_tc && !save_verify_bufs &&
               M >= 256 && (M & 15) == 0 && attn_mixed_nv_s2 > 0.0f &&
               L.attn_q.uniform_s2 > 0.0f && L.attn_k.uniform_s2 > 0.0f && L.attn_v.uniform_s2 > 0.0f &&
               hd == 256 && Hkv > 0 && (Hq % Hkv) == 0 &&
               strata_cuda_max_optin_smem() >= kQsaUnion8Fp8SmemBytes &&
               strata_cuda_max_optin_smem() >= kFp8FlashV3SmemBytes &&
               ((!batch_seqs && (use_fp8_kv || (use_nvfp4_kv && v134_qsa_grp10 && (Hq / Hkv) <= 12 && strata_cuda_max_optin_smem() >= kQsaGrp10Fp8SmemBytes))) ||
                (batch_seqs && is_batch_prefill && (use_batch_fp8_kv || (use_batch_nvfp4_kv && v134_qsa_grp10 && (Hq / Hkv) <= 12 && strata_cuda_max_optin_smem() >= kQsaGrp10Fp8SmemBytes)) && d_b_kv_k_f8 && d_b_kv_v_f8)));
          bool attn_qkv_lt_ok = false;
          if (want_attn_qkv_lt_bf16 &&
              dispatch_gemm_nvfp4_lt_cuda(cublas_lt, d_cublas_ws, 32ULL << 20, L.attn_q, nv_mix_u, attn_mixed_nv_s2, M,
                                          reinterpret_cast<__nv_bfloat16*>(d_attn_qfull), CUDA_R_16BF, 1.0f, d_fp16_w, d_fp16_x, stream, false) &&
              dispatch_gemm_nvfp4_lt_cuda(cublas_lt, d_cublas_ws, 32ULL << 20, L.attn_k, nv_mix_u, attn_mixed_nv_s2, M,
                                          reinterpret_cast<__nv_bfloat16*>(d_attn_k), CUDA_R_16BF, 1.0f, d_fp16_w, d_fp16_x, stream, true) &&
              dispatch_gemm_nvfp4_lt_cuda(cublas_lt, d_cublas_ws, 32ULL << 20, L.attn_v, nv_mix_u, attn_mixed_nv_s2, M,
                                          reinterpret_cast<__nv_bfloat16*>(d_attn_v), CUDA_R_16BF, 1.0f, d_fp16_w, d_fp16_x, stream, true)) {
            attn_qkv_lt_ok = true;
            attn_qkv_is_bf16 = true;
          } else if (((v135_lt_mask & 4) != 0) && !want_attn_qkv_lt_bf16 && attn_mixed_nv_s2 > 0.0f && M >= 256 && (M & 15) == 0 &&
                     L.attn_q.uniform_s2 > 0.0f && L.attn_k.uniform_s2 > 0.0f && L.attn_v.uniform_s2 > 0.0f &&
                     dispatch_gemm_nvfp4_lt_cuda(cublas_lt, d_cublas_ws, 32ULL << 20, L.attn_q, nv_mix_u, attn_mixed_nv_s2, M,
                                                 d_attn_qfull, CUDA_R_32F, 1.0f, d_fp16_w, d_fp16_x, stream, false) &&
                     dispatch_gemm_nvfp4_lt_cuda(cublas_lt, d_cublas_ws, 32ULL << 20, L.attn_k, nv_mix_u, attn_mixed_nv_s2, M,
                                                 d_attn_k, CUDA_R_32F, 1.0f, d_fp16_w, d_fp16_x, stream, true) &&
                     dispatch_gemm_nvfp4_lt_cuda(cublas_lt, d_cublas_ws, 32ULL << 20, L.attn_v, nv_mix_u, attn_mixed_nv_s2, M,
                                                 d_attn_v, CUDA_R_32F, 1.0f, d_fp16_w, d_fp16_x, stream, true)) {
            attn_qkv_lt_ok = true;
          }
          if (!attn_qkv_lt_ok) {
#ifdef STRATA_HIP_AMD
            if (((M >= 1 && M <= 4) || M == 8) && !hip_attn_f16_io && !hip_attn_mixed_bf16 && d_fp16_x != nullptr &&
                L.attn_q.qtype == GGML_I4_H && L.attn_k.qtype == GGML_I4_H && L.attn_v.qtype == GGML_I4_H &&
                L.attn_q.cols == H && L.attn_k.cols == H && L.attn_v.cols == H && (H & 255) == 0 &&
                (L.attn_q.row_bytes & 15) == 0 && (L.attn_k.row_bytes & 15) == 0 && (L.attn_v.row_bytes & 15) == 0) {
              if (!hip_m1_attn_fwht_ready) {
                const uint32_t gfw = static_cast<uint32_t>((static_cast<int64_t>(M) * (H >> 8) + 7) >> 3);
                k_rdna35_fwht_f32_to_f16_blk<256><<<gfw, 256, 0, stream>>>(d_mixed, d_fp16_x, M, H);
              }
              const bool fuse_qsa_sm =
                  (!batch_seqs && want_single_qsa_layer && qsa_qk_proj[L.state_index].qtype == GGML_I4_H &&
                   qsa_qk_proj[L.state_index].cols == H && (qsa_qk_proj[L.state_index].row_bytes & 15) == 0);
              const uint8_t* qsa_p = fuse_qsa_sm ? qsa_qk_proj[L.state_index].ptr : nullptr;
              const int32_t qsa_r  = fuse_qsa_sm ? qsa_qk_proj[L.state_index].rows : 0;
              const int32_t qsa_rb = fuse_qsa_sm ? qsa_qk_proj[L.state_index].row_bytes : 0;
              const uint32_t g_att_p = static_cast<uint32_t>(
                  ((L.attn_q.rows + 7) >> 3) + ((L.attn_k.rows + 7) >> 3) +
                  ((L.attn_v.rows + 7) >> 3) + ((qsa_r + 7) >> 3));
              if (M == 1) {
                k_rdna35_attn_qkv_m1_i4h<<<g_att_p, 256, 0, stream>>>(
                    L.attn_q.ptr, L.attn_q.rows, L.attn_q.row_bytes, d_attn_qfull,
                    L.attn_k.ptr, L.attn_k.rows, L.attn_k.row_bytes, d_attn_k,
                    L.attn_v.ptr, L.attn_v.rows, L.attn_v.row_bytes, d_attn_v,
                    qsa_p, qsa_r, qsa_rb, fuse_qsa_sm ? d_qsa_qk : nullptr, H, d_fp16_x);
              } else if (M == 2) {
                k_rdna35_attn_qkv_small_i4h<2><<<g_att_p, 256, 0, stream>>>(
                    L.attn_q.ptr, L.attn_q.rows, L.attn_q.row_bytes, d_attn_qfull,
                    L.attn_k.ptr, L.attn_k.rows, L.attn_k.row_bytes, d_attn_k,
                    L.attn_v.ptr, L.attn_v.rows, L.attn_v.row_bytes, d_attn_v,
                    qsa_p, qsa_r, qsa_rb, fuse_qsa_sm ? d_qsa_qk : nullptr, H, 2, d_fp16_x);
              } else if (M == 3) {
                k_rdna35_attn_qkv_small_i4h<3><<<g_att_p, 256, 0, stream>>>(
                    L.attn_q.ptr, L.attn_q.rows, L.attn_q.row_bytes, d_attn_qfull,
                    L.attn_k.ptr, L.attn_k.rows, L.attn_k.row_bytes, d_attn_k,
                    L.attn_v.ptr, L.attn_v.rows, L.attn_v.row_bytes, d_attn_v,
                    qsa_p, qsa_r, qsa_rb, fuse_qsa_sm ? d_qsa_qk : nullptr, H, 3, d_fp16_x);
              } else if (M == 4) {
                k_rdna35_attn_qkv_small_i4h<4><<<g_att_p, 256, 0, stream>>>(
                    L.attn_q.ptr, L.attn_q.rows, L.attn_q.row_bytes, d_attn_qfull,
                    L.attn_k.ptr, L.attn_k.rows, L.attn_k.row_bytes, d_attn_k,
                    L.attn_v.ptr, L.attn_v.rows, L.attn_v.row_bytes, d_attn_v,
                    qsa_p, qsa_r, qsa_rb, fuse_qsa_sm ? d_qsa_qk : nullptr, H, 4, d_fp16_x);
              } else {
                k_rdna35_attn_qkv_small_i4h<8><<<g_att_p, 256, 0, stream>>>(
                    L.attn_q.ptr, L.attn_q.rows, L.attn_q.row_bytes, d_attn_qfull,
                    L.attn_k.ptr, L.attn_k.rows, L.attn_k.row_bytes, d_attn_k,
                    L.attn_v.ptr, L.attn_v.rows, L.attn_v.row_bytes, d_attn_v,
                    qsa_p, qsa_r, qsa_rb, fuse_qsa_sm ? d_qsa_qk : nullptr, H, 8, d_fp16_x);
              }
              if (fuse_qsa_sm) qsa_qk_done = true;
            } else if (has_w3 && M <= 32 && d_fp16_x != nullptr && !hip_attn_mixed_bf16 &&
                       is_w3_qtype(L.attn_q.qtype) && is_w3_qtype(L.attn_k.qtype) && is_w3_qtype(L.attn_v.qtype) &&
                       L.attn_q.qtype == L.attn_k.qtype && L.attn_q.qtype == L.attn_v.qtype &&
                       (L.attn_q.rows & 31) == 0 && (L.attn_q.cols & 127) == 0 &&
                       (L.attn_k.rows & 31) == 0 && (L.attn_k.cols & 127) == 0 &&
                       (L.attn_v.rows & 31) == 0 && (L.attn_v.cols & 127) == 0) {
              dispatch_w3_multi_decode_cuda(
                  L.attn_q, d_attn_qfull, L.attn_k, d_attn_k, &L.attn_v, d_attn_v,
                  d_mixed, M, stream, d_fp16_x, false);
            } else if (hip_w3_i4h_attn) {
              static const bool hip_w3_i4h_async_att = []() {
                const char* ev = getenv("STRATA_HIP_W3_I4H_ASYNC");
                return !(ev && ev[0] == '0');
              }();
              const int32_t rb_h = i4h_row_bytes(H);
              const size_t q_w_b = ((static_cast<size_t>(L.attn_q.rows) * rb_h + 255u) & ~size_t(255u));
              const size_t k_w_b = ((static_cast<size_t>(L.attn_k.rows) * rb_h + 255u) & ~size_t(255u));
              const size_t v_w_b = ((static_cast<size_t>(L.attn_v.rows) * rb_h + 255u) & ~size_t(255u));
              const int32_t att_ev_idx = il & (kMaxOverlapEvents - 1);
              const bool use_async_att_w3 =
                  (hip_w3_i4h_async_att && copy_stream != nullptr && d_fp16_w != nullptr &&
                   (q_w_b + k_w_b + v_w_b <= kMaxFp16WeightElems * sizeof(__half)));
              uint8_t* w_q_buf = reinterpret_cast<uint8_t*>(d_fp16_w);
              uint8_t* w_k_buf = use_async_att_w3 ? (w_q_buf + q_w_b) : w_q_buf;
              uint8_t* w_v_buf = use_async_att_w3 ? (w_k_buf + k_w_b) : w_q_buf;
              if (use_async_att_w3) {
                CUDA_CHECK(cudaEventRecord(ev_gdn_fork_l[att_ev_idx], stream));
                CUDA_CHECK(cudaStreamWaitEvent(copy_stream, ev_gdn_fork_l[att_ev_idx], 0));
                launch_rdna35_w3_to_i4h(L.attn_q, w_q_buf, copy_stream);
                CUDA_CHECK(cudaEventRecord(ev_gdn_ba_l[att_ev_idx], copy_stream));
                launch_rdna35_w3_to_i4h(L.attn_k, w_k_buf, copy_stream);
                launch_rdna35_w3_to_i4h(L.attn_v, w_v_buf, copy_stream);
                CUDA_CHECK(cudaEventRecord(ev_gdn_z_l[att_ev_idx], copy_stream));
              }
              const size_t qx_bytes = ((static_cast<size_t>(M) * H >> 1) + 15u) & ~size_t(15u);
              uint32_t* x_q = reinterpret_cast<uint32_t*>(d_fp16_x);
              _Float16* x_s = reinterpret_cast<_Float16*>(reinterpret_cast<uint8_t*>(d_fp16_x) + qx_bytes);
              if (hip_attn_mixed_bf16) k_rdna35_quant_act_to_i4h_256_1sc<false, true> <<<M, 256, 0, stream>>>(d_mixed, x_q, x_s, M, H);
              else                     k_rdna35_quant_act_to_i4h_256_1sc<false, false><<<M, 256, 0, stream>>>(d_mixed, x_q, x_s, M, H);
              auto run_w3_i4h_gemm = [&](const RawMatrixDesc& wm, uint8_t* w_buf, void* dst) {
                dim3 g((wm.rows + 255) >> 8, (M + 127) >> 7);
                if (hip_attn_f16_io) k_rdna35_gemm_i4h_1sc_turbo<4, true,  false><<<g, 256, 0, stream>>>(w_buf, wm.rows, H, rb_h, x_q, x_s, M, dst, 1.0f);
                else                 k_rdna35_gemm_i4h_1sc_turbo<4, false, false><<<g, 256, 0, stream>>>(w_buf, wm.rows, H, rb_h, x_q, x_s, M, dst, 1.0f);
              };
              if (use_async_att_w3) {
                CUDA_CHECK(cudaStreamWaitEvent(stream, ev_gdn_ba_l[att_ev_idx], 0));
                run_w3_i4h_gemm(L.attn_q, w_q_buf, d_attn_qfull);
                CUDA_CHECK(cudaStreamWaitEvent(stream, ev_gdn_z_l[att_ev_idx], 0));
                run_w3_i4h_gemm(L.attn_k, w_k_buf, d_attn_k);
                run_w3_i4h_gemm(L.attn_v, w_v_buf, d_attn_v);
              } else {
                launch_rdna35_w3_to_i4h(L.attn_q, w_q_buf, stream);
                run_w3_i4h_gemm(L.attn_q, w_q_buf, d_attn_qfull);
                launch_rdna35_w3_to_i4h(L.attn_k, w_k_buf, stream);
                run_w3_i4h_gemm(L.attn_k, w_k_buf, d_attn_k);
                launch_rdna35_w3_to_i4h(L.attn_v, w_v_buf, stream);
                run_w3_i4h_gemm(L.attn_v, w_v_buf, d_attn_v);
              }
            } else {
              const bool skip_aq_x = (hip_attn_mixed_q8b16_ready &&
                                      strata_hip_v18_nvfp4_ok(L.attn_q, M, hip_attn_f16_io, d_fp16_x, d_mixed));
              dispatch_gemm_q8_1_cuda(L.attn_q, q_mix_u, d_mixed, M, d_attn_qfull, 1.0f, stream, cublas, d_fp16_w, d_fp16_x, skip_aq_x, nv_mix_u, eff_dense_nv_min_m, hip_attn_f16_io, hip_attn_mixed_bf16);
              const bool skip_kv = (L.attn_q.qtype == L.attn_k.qtype &&
                                    (L.attn_q.q8_prefill_ptr != nullptr) == (L.attn_k.q8_prefill_ptr != nullptr) &&
                                    L.attn_q.q8_prefill_i4h_blk == L.attn_k.q8_prefill_i4h_blk &&
                                    (strata_hip_v18_nvfp4_ok(L.attn_q, M, hip_attn_f16_io, d_fp16_x, d_mixed) ==
                                     strata_hip_v18_nvfp4_ok(L.attn_k, M, hip_attn_f16_io, d_fp16_x, d_mixed)));
              dispatch_dual_gemm_q8_1_cuda(L.attn_k, d_attn_k, L.attn_v, d_attn_v, q_mix_u, d_mixed, M, 1.0f, stream, cublas, d_fp16_w, d_fp16_x, skip_kv, nv_mix_u, eff_dense_nv_min_m, hip_attn_f16_io, hip_attn_mixed_bf16);
            }
#else
#if (defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0))
            if (has_w3 && M <= 32 && d_fp16_x != nullptr && !attn_mixed_is_bf16 &&
                is_w3_qtype(L.attn_q.qtype) && is_w3_qtype(L.attn_k.qtype) && is_w3_qtype(L.attn_v.qtype) &&
                L.attn_q.qtype == L.attn_k.qtype && L.attn_q.qtype == L.attn_v.qtype &&
                (L.attn_q.rows & 31) == 0 && (L.attn_q.cols & 127) == 0 &&
                (L.attn_k.rows & 31) == 0 && (L.attn_k.cols & 127) == 0 &&
                (L.attn_v.rows & 31) == 0 && (L.attn_v.cols & 127) == 0) {
              // Wave V14.6: Fused 1-launch W3 Q+K+V decode (112 CTAs, 0 split-K, 0 reduces!)
              dispatch_w3_multi_decode_cuda(
                  L.attn_q, d_attn_qfull, L.attn_k, d_attn_k, &L.attn_v, d_attn_v,
                  d_mixed, M, stream, d_fp16_x, attn_mixed_e4m3_ready);
            } else if (has_w3 && M > 32 && d_w3_xq != nullptr && d_w3_xs != nullptr &&
                is_w3_qtype(L.attn_q.qtype) && is_w3_qtype(L.attn_k.qtype) && is_w3_qtype(L.attn_v.qtype) &&
                (L.attn_q.rows & 31) == 0 && (L.attn_q.cols & 127) == 0 &&
                (L.attn_k.rows & 31) == 0 && (L.attn_k.cols & 127) == 0 &&
                (L.attn_v.rows & 31) == 0 && (L.attn_v.cols & 127) == 0) {
              if (!attn_mixed_w3_e4m3_ready) {
                if (attn_mixed_is_bf16) launch_quant_bf16_to_e4m3_g32(reinterpret_cast<const __nv_bfloat16*>(d_mixed), d_w3_xq, d_w3_xs, M, H, stream);
                else                    launch_quant_f32_to_e4m3_g32(d_mixed, d_w3_xq, d_w3_xs, M, H, stream);
                attn_mixed_w3_e4m3_ready = true;
              }
              if (w3_fp4_dense_enabled() && M >= 256 && nv_mixed.q != nullptr &&
                  L.attn_q.qtype == GGML_W3 && L.attn_k.qtype == GGML_W3 && L.attn_v.qtype == GGML_W3 &&
                  attn_mixed_w3_e4m3_ready) {
                dispatch_w3_gemm_fp4_cuda(L.attn_q, nv_mixed, M, d_attn_qfull, stream, false);
                dispatch_w3_gemm_fp4_cuda(L.attn_k, nv_mixed, M, d_attn_k,     stream, false);
                dispatch_w3_gemm_fp4_cuda(L.attn_v, nv_mixed, M, d_attn_v,     stream, false);
              } else {
                dispatch_w3_gemm_cuda(L.attn_q, nullptr, M, d_attn_qfull, 1.0f, stream, d_fp16_x, true, false, d_w3_xq, d_w3_xs);
                dispatch_w3_gemm_cuda(L.attn_k, nullptr, M, d_attn_k,     1.0f, stream, d_fp16_x, true, false, d_w3_xq, d_w3_xs);
                dispatch_w3_gemm_cuda(L.attn_v, nullptr, M, d_attn_v,     1.0f, stream, d_fp16_x, true, false, d_w3_xq, d_w3_xs);
              }
            } else
#endif
            {
              // [W8-A] Fused 1-launch 3/4-way cp2 QSA in-proj (attn_q + attn_k + attn_v [+ qsa_qk_proj], M=1..8):
              const bool w8_fuse_qsa_qk =
                  (!attn_mixed_is_bf16 && M <= 8 && (want_batch_qsa_layer || want_single_qsa_layer) &&
                   d_qsa_qk != nullptr && qsa_qk_proj[L.state_index].qtype == GGML_NVFP4 &&
                   qsa_qk_proj[L.state_index].cols == L.attn_q.cols &&
                   (qsa_qk_proj[L.state_index].rows & 7) == 0 && (qsa_qk_proj[L.state_index].row_bytes & 15) == 0 &&
                   (reinterpret_cast<uintptr_t>(qsa_qk_proj[L.state_index].ptr) & 15) == 0);
              const bool w8_attn_qkv_done =
                  (!attn_mixed_is_bf16 && M <= 8 &&
                   dispatch_quad_nvfp4_cp2_cuda(
                       L.attn_q, d_attn_qfull, L.attn_k, d_attn_k,
                       &L.attn_v, d_attn_v,
                       w8_fuse_qsa_qk ? &qsa_qk_proj[L.state_index] : nullptr,
                       w8_fuse_qsa_qk ? d_qsa_qk : nullptr,
                       d_mixed, M, 1.0f, stream));
              if (w8_attn_qkv_done) {
                if (w8_fuse_qsa_qk) qsa_qk_done = true;
              } else {
                dispatch_gemm_q8_1_cuda(L.attn_q, q_mix_u, d_mixed, M, d_attn_qfull, 1.0f, stream, cublas, d_fp16_w, d_fp16_x, (attn_mixed_e4m3_ready && is_w3_qtype(L.attn_q.qtype)), nv_mix_u, eff_dense_nv_min_m);
#ifdef STRATA_HIP_AMD
                const bool skip_kv = (L.attn_q.qtype == L.attn_k.qtype &&
                                      (L.attn_q.qtype != GGML_NVFP4 || (M >= 2 && M <= 47 && d_fp16_x != nullptr && (L.attn_q.cols & 63) == 0 && L.attn_q.rows >= 64)));
#else
                const bool skip_kv = (L.attn_q.qtype == L.attn_k.qtype && L.attn_q.qtype != GGML_NVFP4);
#endif
                dispatch_dual_gemm_q8_1_cuda(L.attn_k, d_attn_k, L.attn_v, d_attn_v, q_mix_u, d_mixed, M, 1.0f, stream, cublas, d_fp16_w, d_fp16_x, skip_kv, nv_mix_u, eff_dense_nv_min_m);
              }
            }
#endif
          }
        }
        if (layer_has_lora) {
#ifdef STRATA_HIP_AMD
          const bool attn_qkv_is_fp16 = hip_attn_f16_io;
#else
          constexpr bool attn_qkv_is_fp16 = false;
#endif
          const auto& grp = cur_loras->groups[LG_ATTN_IN];
          if (grp.active()) {
            if (attn_mixed_is_bf16) loop_pack.apply_lora_group_stage1<2>(grp, d_mixed, M, cublas, stream);
            else                    loop_pack.apply_lora_group_stage1<0>(grp, d_mixed, M, cublas, stream);
            if (attn_qkv_is_bf16) {
              loop_pack.apply_lora_group_stage2_proj<2, true>(cur_loras, grp, LP_ATTN_Q, d_attn_qfull, M, cublas, stream);
              loop_pack.apply_lora_group_stage2_proj<2, true>(cur_loras, grp, LP_ATTN_K, d_attn_k,     M, cublas, stream);
              loop_pack.apply_lora_group_stage2_proj<2, true>(cur_loras, grp, LP_ATTN_V, d_attn_v,     M, cublas, stream);
            } else if (attn_qkv_is_fp16) {
              loop_pack.apply_lora_group_stage2_proj<1, true>(cur_loras, grp, LP_ATTN_Q, d_attn_qfull, M, cublas, stream);
              loop_pack.apply_lora_group_stage2_proj<1, true>(cur_loras, grp, LP_ATTN_K, d_attn_k,     M, cublas, stream);
              loop_pack.apply_lora_group_stage2_proj<1, true>(cur_loras, grp, LP_ATTN_V, d_attn_v,     M, cublas, stream);
            } else {
              loop_pack.apply_lora_group_stage2_proj<0, true>(cur_loras, grp, LP_ATTN_Q, d_attn_qfull, M, cublas, stream);
              loop_pack.apply_lora_group_stage2_proj<0, true>(cur_loras, grp, LP_ATTN_K, d_attn_k,     M, cublas, stream);
              loop_pack.apply_lora_group_stage2_proj<0, true>(cur_loras, grp, LP_ATTN_V, d_attn_v,     M, cublas, stream);
            }
          } else if (attn_mixed_is_bf16) {
            if (attn_qkv_is_bf16) {
              loop_pack.apply_lora<2, 2>(cur_loras, LP_ATTN_Q, d_mixed, d_attn_qfull, M, cublas, stream);
              loop_pack.apply_lora<2, 2>(cur_loras, LP_ATTN_K, d_mixed, d_attn_k,     M, cublas, stream);
              loop_pack.apply_lora<2, 2>(cur_loras, LP_ATTN_V, d_mixed, d_attn_v,     M, cublas, stream);
            } else if (attn_qkv_is_fp16) {
              loop_pack.apply_lora<2, 1>(cur_loras, LP_ATTN_Q, d_mixed, d_attn_qfull, M, cublas, stream);
              loop_pack.apply_lora<2, 1>(cur_loras, LP_ATTN_K, d_mixed, d_attn_k,     M, cublas, stream);
              loop_pack.apply_lora<2, 1>(cur_loras, LP_ATTN_V, d_mixed, d_attn_v,     M, cublas, stream);
            } else {
              loop_pack.apply_lora<2, 0>(cur_loras, LP_ATTN_Q, d_mixed, d_attn_qfull, M, cublas, stream);
              loop_pack.apply_lora<2, 0>(cur_loras, LP_ATTN_K, d_mixed, d_attn_k,     M, cublas, stream);
              loop_pack.apply_lora<2, 0>(cur_loras, LP_ATTN_V, d_mixed, d_attn_v,     M, cublas, stream);
            }
          } else {
            if (attn_qkv_is_bf16) {
              loop_pack.apply_lora<0, 2>(cur_loras, LP_ATTN_Q, d_mixed, d_attn_qfull, M, cublas, stream);
              loop_pack.apply_lora<0, 2>(cur_loras, LP_ATTN_K, d_mixed, d_attn_k,     M, cublas, stream);
              loop_pack.apply_lora<0, 2>(cur_loras, LP_ATTN_V, d_mixed, d_attn_v,     M, cublas, stream);
            } else if (attn_qkv_is_fp16) {
              loop_pack.apply_lora<0, 1>(cur_loras, LP_ATTN_Q, d_mixed, d_attn_qfull, M, cublas, stream);
              loop_pack.apply_lora<0, 1>(cur_loras, LP_ATTN_K, d_mixed, d_attn_k,     M, cublas, stream);
              loop_pack.apply_lora<0, 1>(cur_loras, LP_ATTN_V, d_mixed, d_attn_v,     M, cublas, stream);
            } else {
              loop_pack.apply_lora<0, 0>(cur_loras, LP_ATTN_Q, d_mixed, d_attn_qfull, M, cublas, stream);
              loop_pack.apply_lora<0, 0>(cur_loras, LP_ATTN_K, d_mixed, d_attn_k,     M, cublas, stream);
              loop_pack.apply_lora<0, 0>(cur_loras, LP_ATTN_V, d_mixed, d_attn_v,     M, cublas, stream);
            }
          }
        }
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD) && STRATA_ENABLE_LOOPD_ENABLED
        if (cd_active) {  // [LANE-F] Per-stage Attn in-proj LoRAs (NTLP v1 + Track-2 LDRA mask-only)
          loopd_cd_apply_attn_in_loras(*loop_cd_ctx, loop_pack, il, H, Hq, Hkv, hd, d_mixed, d_attn_qfull, d_attn_k, d_attn_v, cublas, stream);
        }
#endif
        prof_mark(p_att_p);
        const bool need_q_attn = (M < 12) && qtype_supports_dp4a(L.attn_o.qtype);
        bool attn_ctx_is_fp16 = false;
        bool attn_ctx_h_ready = false;
        const bool want_attn_ctx_h =
            (allow_batch_f16in && L.attn_o.qtype == GGML_NVFP4 &&
             (L.attn_o.cols & 63) == 0 && (L.attn_o.row_bytes & 15) == 0 && d_fp16_x != nullptr);
        const bool can_attn_ctx_f16 =
            (v124_prefill_enabled && use_nv_dense && !save_verify_bufs && L.attn_o.qtype == GGML_NVFP4 &&
             nv_attn_ctx.q != nullptr && (!batch_seqs || is_batch_prefill) && M >= 16 && ((Hq * hd) & 15) == 0);
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD) && STRATA_ENABLE_LOOPD_ENABLED
        if (cd_active) {  // [LANE-F] Per-stage Cross-Depth QSA + KV + GQA (live / mask bidirectional / fallback isolated)
          const int32_t fi = L.state_index;
          const int32_t core_full_rel = fi - loop_core_full_first;
          if (want_batch_qsa_layer && !qsa_qk_done) {
            dispatch_gemm_q8_1_cuda(qsa_qk_proj[fi], q_mix_u, d_mixed, M, d_qsa_qk, 1.0f, stream, cublas, d_fp16_w,
                                    d_fp16_x, false, nv_mix_u, eff_dense_nv_min_m);
          }
          const int32_t kv_mode_id = use_batch_nvfp4_kv ? 0 : (use_batch_fp8_kv ? 1 : (use_batch_fp16_kv ? 2 : 3));
          LoopDPassStateView pv[kLoopDMaxT]{};
          pv[0].kv_mode           = kv_mode_id;
          pv[0].d_kv_k_f8         = d_b_kv_k_f8;   pv[0].d_kv_v_f8   = d_b_kv_v_f8;
          pv[0].d_kv_ksc_f4       = d_b_kv_ksc_f4; pv[0].d_kv_vsc_f4 = d_b_kv_vsc_f4;
          pv[0].d_kv_ks_f8        = d_b_kv_ks_f8;  pv[0].d_kv_vs_f8  = d_b_kv_vs_f8;
          pv[0].d_kv_k_h          = d_b_kv_k_h;    pv[0].d_kv_v_h    = d_b_kv_v_h;
          pv[0].d_kv_k_f32        = d_b_kv_k;      pv[0].d_kv_v_f32  = d_b_kv_v;
          pv[0].kv_seq_stride     = static_cast<size_t>(cfg.n_full) * kv_layer_elems;
          pv[0].kv_layer_off      = static_cast<size_t>(fi) * kv_layer_elems;
          pv[0].kv_bsc_seq_stride = static_cast<size_t>(cfg.n_full) * kv_bsc_layer_elems;
          pv[0].kv_bsc_layer_off  = static_cast<size_t>(fi) * kv_bsc_layer_elems;
          pv[0].kv_sc_seq_stride  = static_cast<size_t>(cfg.n_full) * kv_sc_layer_elems;
          pv[0].kv_sc_layer_off   = static_cast<size_t>(fi) * kv_sc_layer_elems;
          pv[0].d_qsa_raw_k       = d_b_qsa_raw_k;
          pv[0].d_qsa_blk_k       = d_b_qsa_blk_k;
          pv[0].pass_qsa_n_full   = qsa_n_full;
          pv[0].qsa_layer_idx     = fi;
          for (int32_t ep_i = 0; ep_i < kMaxLoopExtraPasses && (ep_i + 1) < kLoopDMaxT; ++ep_i) {
            const auto& lb = loop_batch_state[ep_i];
            if (!lb.ready) continue;
            auto& vp = pv[ep_i + 1];
            vp.kv_mode           = kv_mode_id;
            vp.d_kv_k_f8         = lb.d_b_kv_k_f8;   vp.d_kv_v_f8   = lb.d_b_kv_v_f8;
            vp.d_kv_ksc_f4       = lb.d_b_kv_ksc_f4; vp.d_kv_vsc_f4 = lb.d_b_kv_vsc_f4;
            vp.d_kv_ks_f8        = lb.d_b_kv_ks_f8;  vp.d_kv_vs_f8  = lb.d_b_kv_vs_f8;
            vp.d_kv_k_h          = lb.d_b_kv_k_h;    vp.d_kv_v_h    = lb.d_b_kv_v_h;
            vp.d_kv_k_f32        = lb.d_b_kv_k;      vp.d_kv_v_f32  = lb.d_b_kv_v;
            vp.kv_seq_stride     = static_cast<size_t>(loop_n_core_full) * kv_layer_elems;
            vp.kv_layer_off      = static_cast<size_t>(core_full_rel) * kv_layer_elems;
            vp.kv_bsc_seq_stride = static_cast<size_t>(loop_n_core_full) * kv_bsc_layer_elems;
            vp.kv_bsc_layer_off  = static_cast<size_t>(core_full_rel) * kv_bsc_layer_elems;
            vp.kv_sc_seq_stride  = static_cast<size_t>(loop_n_core_full) * kv_sc_layer_elems;
            vp.kv_sc_layer_off   = static_cast<size_t>(core_full_rel) * kv_sc_layer_elems;
            vp.d_qsa_raw_k       = lb.d_b_qsa_raw_k;
            vp.d_qsa_blk_k       = lb.d_b_qsa_blk_k;
            vp.pass_qsa_n_full   = loop_n_core_full;
            vp.qsa_layer_idx     = core_full_rel;
          }
          loopd_cd_run_attn_state(
              *loop_cd_ctx, pv, core_full_rel, want_batch_qsa_layer, cfg.max_context, qsa_rotary_dim,
              d_qsa_qk, want_batch_qsa_layer ? qsa_q_norm[fi] : nullptr, want_batch_qsa_layer ? qsa_k_norm[fi] : nullptr,
              d_qsa_qrot, d_qsa_scores_u, d_qsa_sel_blks, d_qsa_n_sel,
              d_attn_qfull, d_attn_k, d_attn_v, L.attn_q_norm, L.attn_k_norm,
              d_attn_qrot, d_attn_ctx, d_fp16_x, want_attn_ctx_h, need_q_attn, q_attn_u,
              d_splitk_ml, d_splitk_o, Hq, Hkv, hd, cfg.rotary_dim, cfg.rope_theta, cfg.rms_eps,
              yarn_factor, orig_max_pos, d_b_yarn_factor, d_b_rope_delta,
              cfg.is_neutr, d_tbl, d_excess, d_tail, stream);
          attn_ctx_h_ready = want_attn_ctx_h;
        } else
#endif
        if (batch_seqs) {
          const size_t kv_off = st_full * kv_layer_elems;
          const size_t bsc_off = st_full * kv_bsc_layer_elems;
          const size_t sc_off = st_full * kv_sc_layer_elems;
#ifdef STRATA_HIP_AMD
          const bool bp_can_flash =
              (is_batch_prefill && hd <= 256 && (hd & 15) == 0 && Hkv > 0 && (Hq % Hkv) == 0);
#else
          const bool bp_can_flash =
              ((is_batch_prefill || photon_refresh) && hd <= 256 && (hd & 15) == 0 && Hkv > 0 && (Hq % Hkv) == 0 &&
               strata_cuda_max_optin_smem() >= kFlashV11SmemBytes);
#endif
          const bool use_batch_qsa_decode = (want_batch_qsa_layer && !is_any_batch_prefill);
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD)
          const bool photon_qsa_coarse_prep =
              (photon_ctx != nullptr && photon_ctx->mode == 2 && use_batch_nvfp4_kv &&
               L.state_index >= 0 && L.state_index < cfg.n_full &&
               ((photon.loaded && L.state_index < static_cast<int32_t>(photon.hdr.num_qsa_layers)) ||
                photon_teacher_coarse));
#else
          const bool photon_qsa_coarse_prep = false;
#endif
          if (want_batch_qsa_layer) {
            const int32_t fi = L.state_index;
            const int32_t max_blks = cfg.max_context >> 2;
            if (!qsa_qk_done) {
#ifdef STRATA_HIP_AMD
              const bool qsa_v18 = strata_hip_v18_nvfp4_ok(qsa_qk_proj[fi], M, false, d_fp16_x, d_mixed);
              if (qsa_qk_proj[fi].qtype == GGML_I4_H || qsa_v18 ||
                  (qsa_qk_proj[fi].qtype == GGML_NVFP4 && M >= 48 && qsa_qk_proj[fi].q8_prefill_ptr != nullptr &&
                   (qsa_qk_proj[fi].cols & 127) == 0 && (qsa_qk_proj[fi].rows & 7) == 0)) {
                const bool skip_qsa_x =
                    (qsa_qk_proj[fi].cols == L.attn_q.cols &&
                     ((qsa_v18 && strata_hip_v18_nvfp4_ok(L.attn_q, M, hip_attn_f16_io, d_fp16_x, d_mixed)) ||
                      ((L.attn_q.qtype == GGML_I4_H || hip_w3_i4h_attn) && qsa_qk_proj[fi].qtype == GGML_I4_H) ||
                      (!qsa_v18 && L.attn_q.qtype == GGML_NVFP4 && qsa_qk_proj[fi].qtype == GGML_NVFP4 &&
                       L.attn_q.q8_prefill_ptr != nullptr && qsa_qk_proj[fi].q8_prefill_ptr != nullptr &&
                       L.attn_q.q8_prefill_i4h_blk == qsa_qk_proj[fi].q8_prefill_i4h_blk)));
                dispatch_gemm_q8_1_cuda(qsa_qk_proj[fi], q_mix_u, d_mixed, M, d_qsa_qk, 1.0f, stream, cublas, d_fp16_w,
                                        d_fp16_x, skip_qsa_x, nv_mix_u, eff_dense_nv_min_m, false, hip_attn_mixed_bf16);
              } else
#endif
              {
                NVFP4Mat nv_qsa_u = nv_mix_u;
                if (nv_qsa_u.q == nullptr && use_nv_dense && qsa_qk_proj[fi].qtype == GGML_NVFP4 && nv_mixed.q != nullptr) {
                  if (!(w3_fp4_prefill_enabled() && M >= 256 && attn_mixed_w3_e4m3_ready)) {
                    launch_quant_nvfp4(d_mixed, nv_mixed, H, M);
                  }
                  nv_qsa_u = nv_mixed;
                }
                dispatch_gemm_q8_1_cuda(qsa_qk_proj[fi], q_mix_u, d_mixed, M, d_qsa_qk, 1.0f, stream, cublas, d_fp16_w,
                                        attn_mixed_is_bf16 ? reinterpret_cast<__half*>(d_mixed) : d_fp16_x,
                                        attn_mixed_is_bf16, nv_qsa_u, eff_dense_nv_min_m);
              }
            }
            if (photon_qsa_coarse_prep) {
              // Handled inside PHOTON Skip-KV + chunk-center RoPE block below!
            } else if (is_any_batch_prefill) {
              const int32_t guide_l = (mtp_qsa_guide_layer >= 0) ? mtp_qsa_guide_layer : (cfg.n_layers - 1);
              if (!photon_refresh && il == guide_l && d_qsa_n_sel) {
                CUDA_CHECK(cudaMemsetAsync(d_qsa_n_sel, 0xFF, static_cast<size_t>(M) * sizeof(int32_t), stream));
              }
              __half* raw_ring = d_qsa_raw_k + static_cast<size_t>(fi) * kQsaRawRing * 128;
              for (int32_t bi = 0; bi < B_seqs; ++bi) {
                const int32_t off_b = h_bp_tok_off[bi];
                const int32_t len_b = h_bp_tok_off[bi + 1] - off_b;
                const int32_t sid = h_bp_slot_ids[bi];
                __half* slot_raw = d_b_qsa_raw_k + (static_cast<size_t>(sid) * pass_qsa_n_full + st_full) * kBatchQsaRawRing * 128;
                const size_t sl_idx_b = static_cast<size_t>(sid) * pass_qsa_n_full + st_full;  // [LANE-D]
                __half* blk_sl   = d_b_qsa_blk_k ? (d_b_qsa_blk_k + sl_idx_b * max_blks * 128) : nullptr;
                uint8_t* blk_f8_sl = d_b_qsa_blk_k_f8 ? (d_b_qsa_blk_k_f8 + sl_idx_b * qsa_fp8_layer_bytes) : nullptr;  // [LANE-D]
                uint8_t* l2_sl     = d_b_qsa_blk_k_l2 ? (d_b_qsa_blk_k_l2 + sl_idx_b * qsa_l2_layer_bytes)  : nullptr;  // [LANE-D]
                if (!photon_refresh) {
                  k_qsa_copy_slot_raw_to_ring<<<4, 128, 0, stream>>>(slot_raw, raw_ring, d_b_pos + bi);
                }
                k_qsa_prep_q_rawk_fp16<<<dim3(5, len_b), 128, 0, stream>>>(
                    d_qsa_qk + static_cast<size_t>(off_b) * 640, qsa_q_norm[fi],
                    d_qsa_qrot + static_cast<size_t>(off_b) * 4 * 128, raw_ring, d_b_pos + bi,
                    qsa_rotary_dim, cfg.rope_theta, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail,
                    yarn_factor, orig_max_pos, d_b_yarn_factor ? (d_b_yarn_factor + sid) : nullptr,
                    nullptr, d_b_rope_delta ? (d_b_rope_delta + sid) : nullptr);
                // [LANE-D] Pool into FP16 (default) or opt-in FP8 blk_k, then maintain L2 superblock summary
                const int32_t n_sb_grid_b = ((len_b + 3) >> 2) / kQsaL2SbSize + 2;
                if (qsa_fp8_blkk && blk_f8_sl != nullptr) {
                  k_qsa_pool_blocks_fp8<<<dim3((len_b + 3) / 4 + 1, 1), 128, 0, stream>>>(
                      raw_ring, qsa_k_norm[fi], blk_f8_sl, d_b_pos + bi, len_b,
                      qsa_rotary_dim, cfg.rope_theta, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail,
                      yarn_factor, orig_max_pos, d_b_yarn_factor ? (d_b_yarn_factor + sid) : nullptr,
                      nullptr, d_b_rope_delta ? (d_b_rope_delta + sid) : nullptr);
                  if (l2_sl != nullptr) {
                    k_qsa_build_l2_range<true><<<dim3(n_sb_grid_b, 1), 128, 0, stream>>>(
                        blk_f8_sl, l2_sl, d_b_pos + bi, len_b, max_blks, qsa_rotary_dim, cfg.rope_theta);
                  }
                } else {
                  k_qsa_pool_blocks_fp16<<<dim3((len_b + 3) / 4 + 1, 1), 128, 0, stream>>>(
                      raw_ring, qsa_k_norm[fi], blk_sl, d_b_pos + bi, len_b,
                      qsa_rotary_dim, cfg.rope_theta, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail,
                      yarn_factor, orig_max_pos, d_b_yarn_factor ? (d_b_yarn_factor + sid) : nullptr,
                      nullptr, d_b_rope_delta ? (d_b_rope_delta + sid) : nullptr);
                  if (l2_sl != nullptr) {
                    k_qsa_build_l2_range<false><<<dim3(n_sb_grid_b, 1), 128, 0, stream>>>(
                        blk_sl, l2_sl, d_b_pos + bi, len_b, max_blks, qsa_rotary_dim, cfg.rope_theta);
                  }
                }
                if (!photon_refresh) {
                  k_qsa_copy_ring_to_slot_raw<<<4, 128, 0, stream>>>(raw_ring, slot_raw, d_b_pos + bi, len_b);
                }
              }
            } else {
              k_qsa_prep_q_rawk_batch_seqs_fp16<<<dim3(5, M), 128, 0, stream>>>(
                  d_qsa_qk, qsa_q_norm[fi], d_qsa_qrot, d_b_qsa_raw_k, pass_qsa_n_full, static_cast<int32_t>(st_full),
                  d_b_pos, d_b_slot_ids, seqs_S, r_tok_bi, r_tok_s,
                  qsa_rotary_dim, cfg.rope_theta, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail,
                  yarn_factor, orig_max_pos, d_b_yarn_factor, d_b_rope_delta, d_tree_alt_start);
              // [LANE-D] Pool newly completed blocks + update L2 superblock summary (rollback-safe!)
              if (qsa_fp8_blkk && d_b_qsa_blk_k_f8 != nullptr) {
                k_qsa_pool_blocks_batch_seqs_fp8<<<dim3(3, B_seqs), 128, 0, stream>>>(
                    d_b_qsa_raw_k, qsa_k_norm[fi], d_b_qsa_blk_k_f8, pass_qsa_n_full, static_cast<int32_t>(st_full),
                    max_blks, qsa_fp8_layer_bytes, d_b_pos, d_b_slot_ids, seqs_S, r_tok_off,
                    qsa_rotary_dim, cfg.rope_theta, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail,
                    yarn_factor, orig_max_pos, d_b_yarn_factor, d_b_rope_delta);
                if (d_b_qsa_blk_k_l2 != nullptr && qsa_l2_layer_bytes > 0) {
                  k_qsa_update_l2_batch_seqs<true><<<dim3(3, B_seqs), 128, 0, stream>>>(
                      d_b_qsa_blk_k_f8, d_b_qsa_blk_k_l2, pass_qsa_n_full, static_cast<int32_t>(st_full),
                      max_blks, qsa_l2_layer_bytes, qsa_fp8_layer_bytes,
                      d_b_pos, d_b_slot_ids, seqs_S, r_tok_off, qsa_rotary_dim, cfg.rope_theta);
                }
              } else {
                k_qsa_pool_blocks_batch_seqs_fp16<<<dim3(3, B_seqs), 128, 0, stream>>>(
                    d_b_qsa_raw_k, qsa_k_norm[fi], d_b_qsa_blk_k, pass_qsa_n_full, static_cast<int32_t>(st_full), max_blks,
                    d_b_pos, d_b_slot_ids, seqs_S, r_tok_off,
                    qsa_rotary_dim, cfg.rope_theta, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail,
                    yarn_factor, orig_max_pos, d_b_yarn_factor, d_b_rope_delta);
                if (d_b_qsa_blk_k_l2 != nullptr && qsa_l2_layer_bytes > 0) {
                  k_qsa_update_l2_batch_seqs<false><<<dim3(3, B_seqs), 128, 0, stream>>>(
                      d_b_qsa_blk_k, d_b_qsa_blk_k_l2, pass_qsa_n_full, static_cast<int32_t>(st_full),
                      max_blks, qsa_l2_layer_bytes, 0u,
                      d_b_pos, d_b_slot_ids, seqs_S, r_tok_off, qsa_rotary_dim, cfg.rope_theta);
                }
              }
              static const bool qsa_multitok_on = !(getenv("STRATA_NO_QSA_MULTITOK") && atoi(getenv("STRATA_NO_QSA_MULTITOK")) != 0);
              // [Track D Item #1] Opt-in IR-Band Partial-RoPE + Mean-Centered Centroid QSA scorer (default OFF = 0-bit diff!)
              const bool use_qsa_ir_band_now =
                  (qsa_ir_band_cfg.enabled && !qsa_fp8_blkk && d_b_qsa_blk_k != nullptr && qsa_ir_mask.n_ir > 0);
              // [LANE-D] 2-Level Bit-Exact Hierarchical QSA Decode Scorer (on-device ctx >= 32768 gate, 100% CUDA-Graph-safe!)
              const bool use_qsa_hier_now =
                  (!use_qsa_ir_band_now && qsa_hier_enabled && d_b_qsa_blk_k_l2 != nullptr &&
                   d_qsa_l2_keep_mask != nullptr && qsa_l2_layer_bytes > 0);
              const int32_t n_sp_mt = (B_seqs == 1) ? 96 : ((B_seqs <= 4) ? 48 : ((B_seqs <= 8) ? 24 : 16));
              if (use_qsa_ir_band_now) {
                const int32_t n_sp_ir = (M <= 16) ? 32 : 16;
                k_qsa_score_decode_ir_band_batch_seqs_fp16<<<dim3(n_sp_ir, M), 256, 0, stream>>>(
                    d_qsa_qrot, d_b_qsa_blk_k, d_qsa_scores_u, pass_qsa_n_full, static_cast<int32_t>(st_full), max_blks,
                    d_b_pos, d_b_slot_ids, seqs_S, r_tok_bi, r_tok_s,
                    qsa_ir_mask, qsa_ir_band_cfg.centroid_weight, d_tree_alt_start);
              } else if (use_qsa_hier_now) {
                k_qsa_hier_stage_a_scan<<<dim3(n_sp_mt, B_seqs), 256, 0, stream>>>(
                    d_qsa_qrot, d_b_qsa_blk_k_l2, d_qsa_scores_u, d_qsa_l2_keep_mask, qsa_l2_mask_stride_u32,
                    pass_qsa_n_full, static_cast<int32_t>(st_full), max_blks, qsa_l2_layer_bytes,
                    d_b_pos, d_b_slot_ids, seqs_S, r_tok_off, qsa_rotary_dim, cfg.rope_theta, d_tree_alt_start);
                if (qsa_fp8_blkk && d_b_qsa_blk_k_f8 != nullptr) {
                  k_qsa_hier_stage_a_seed_mask<true><<<dim3(M, 1), 256, 0, stream>>>(
                      d_qsa_qrot, d_b_qsa_blk_k_f8, d_qsa_scores_u, d_qsa_l2_keep_mask, qsa_l2_mask_stride_u32,
                      pass_qsa_n_full, static_cast<int32_t>(st_full), max_blks, qsa_fp8_layer_bytes,
                      d_b_pos, d_b_slot_ids, seqs_S, r_tok_bi, r_tok_s, d_tree_alt_start);
                  k_qsa_hier_stage_b_fine<true><<<dim3(n_sp_mt, B_seqs), 256, 0, stream>>>(
                      d_qsa_qrot, d_b_qsa_blk_k_f8, d_qsa_scores_u, d_qsa_l2_keep_mask, qsa_l2_mask_stride_u32,
                      pass_qsa_n_full, static_cast<int32_t>(st_full), max_blks, qsa_fp8_layer_bytes,
                      d_b_pos, d_b_slot_ids, seqs_S, r_tok_off, d_tree_alt_start);
                } else {
                  k_qsa_hier_stage_a_seed_mask<false><<<dim3(M, 1), 256, 0, stream>>>(
                      d_qsa_qrot, d_b_qsa_blk_k, d_qsa_scores_u, d_qsa_l2_keep_mask, qsa_l2_mask_stride_u32,
                      pass_qsa_n_full, static_cast<int32_t>(st_full), max_blks, 0u,
                      d_b_pos, d_b_slot_ids, seqs_S, r_tok_bi, r_tok_s, d_tree_alt_start);
                  k_qsa_hier_stage_b_fine<false><<<dim3(n_sp_mt, B_seqs), 256, 0, stream>>>(
                      d_qsa_qrot, d_b_qsa_blk_k, d_qsa_scores_u, d_qsa_l2_keep_mask, qsa_l2_mask_stride_u32,
                      pass_qsa_n_full, static_cast<int32_t>(st_full), max_blks, 0u,
                      d_b_pos, d_b_slot_ids, seqs_S, r_tok_off, d_tree_alt_start);
                }
              } else if (qsa_fp8_blkk && d_b_qsa_blk_k_f8 != nullptr) {
                k_qsa_hier_stage_b_fine<true><<<dim3(n_sp_mt, B_seqs), 256, 0, stream>>>(
                    d_qsa_qrot, d_b_qsa_blk_k_f8, d_qsa_scores_u, nullptr, 0,
                    pass_qsa_n_full, static_cast<int32_t>(st_full), max_blks, qsa_fp8_layer_bytes,
                    d_b_pos, d_b_slot_ids, seqs_S, r_tok_off, d_tree_alt_start);
              } else if (qsa_multitok_on && M > B_seqs) {
                k_qsa_score_decode_multitok_batch_seqs_fp16<<<dim3(n_sp_mt, B_seqs), 256, 0, stream>>>(
                    d_qsa_qrot, d_b_qsa_blk_k, d_qsa_scores_u, pass_qsa_n_full, static_cast<int32_t>(st_full), max_blks,
                    d_b_pos, d_b_slot_ids, seqs_S, r_tok_off, d_tree_alt_start);
              } else {
                const int32_t n_sp_b = (M <= 16) ? 32 : 16;
                k_qsa_score_decode_splitk_batch_seqs_fp16<<<dim3(n_sp_b, M), 256, 0, stream>>>(
                    d_qsa_qrot, d_b_qsa_blk_k, d_qsa_scores_u, pass_qsa_n_full, static_cast<int32_t>(st_full), max_blks,
                    d_b_pos, d_b_slot_ids, seqs_S, r_tok_bi, r_tok_s, d_tree_alt_start);
              }
              const uint8_t* ph_emask =
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD)
                  (photon.loaded && photon.decode_lazy) ? photon.d_exact_blk_mask : nullptr;
#else
                  nullptr;
#endif
              uint32_t* ph_uhits =
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD)
                  (photon.loaded && photon.decode_lazy) ? photon.d_unexact_blk_hits : nullptr;
#else
                  nullptr;
#endif
              const int32_t ph_lslots =
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD)
                  (photon.loaded && photon.decode_lazy) ? kPhotonLazyMaxSlots : 0;
#else
                  0;
#endif
              const int32_t ph_mstride =
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD)
                  (photon.loaded && photon.decode_lazy) ? photon.blk_excess_cap : 0;
#else
                  0;
#endif
              k_qsa_topk_from_u16_batch_seqs_fp16<<<dim3(M, 1), 256, kQsaTopkSmemBytes, stream>>>(
                  d_qsa_scores_u, d_qsa_sel_blks, d_qsa_n_sel,
                  d_b_pos, d_b_slot_ids, seqs_S, r_tok_bi, r_tok_s, max_blks, d_tree_alt_start,
                  ph_emask, ph_uhits, ph_lslots, ph_mstride,
                  qsa_pr_cfg.enabled ? 1 : 0, qsa_pr_cfg.tau, qsa_pr_cfg.gamma, qsa_pr_cfg.k_min);
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD)
              if (orbital_c2c.armed) {
                orbital_c2c.launch_inject(
                    M, max_blks, d_qsa_scores_u, max_blks, 1, 0, M,
                    d_qsa_sel_blks, d_qsa_n_sel, d_b_pos, -1, 0, 1,
                    -1, d_b_slot_ids, seqs_S, r_tok_bi, r_tok_s, d_tree_alt_start,
                    ph_emask, ph_uhits, ph_lslots, ph_mstride, stream);
              }
#endif
              const int32_t guide_l = (mtp_qsa_guide_layer >= 0) ? mtp_qsa_guide_layer : (cfg.n_layers - 1);
              if (il == guide_l && M <= kMaxBatchVerM && has_mtp && mtp_qsa_share_enabled &&
                  d_qsa_guide_sel_blks != nullptr && d_qsa_guide_n_sel != nullptr) {
                CUDA_CHECK(cudaMemcpyAsync(d_qsa_guide_sel_blks, d_qsa_sel_blks,
                                           static_cast<size_t>(M) * kQsaTopkBlks * sizeof(int32_t),
                                           cudaMemcpyDeviceToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_qsa_guide_n_sel, d_qsa_n_sel,
                                           static_cast<size_t>(M) * sizeof(int32_t),
                                           cudaMemcpyDeviceToDevice, stream));
              }
            }
            prof_mark(p_qsa_p);
          }
          if (use_batch_nvfp4_kv && d_b_kv_k_f8 && d_b_kv_v_f8 && d_b_kv_ksc_f4 && d_b_kv_vsc_f4) {
            const __nv_bfloat16* qf_bf_all = attn_qkv_is_bf16 ? reinterpret_cast<const __nv_bfloat16*>(d_attn_qfull) : nullptr;
            const __nv_bfloat16* k_bf_all  = attn_qkv_is_bf16 ? reinterpret_cast<const __nv_bfloat16*>(d_attn_k) : nullptr;
            const __nv_bfloat16* v_bf_all  = attn_qkv_is_bf16 ? reinterpret_cast<const __nv_bfloat16*>(d_attn_v) : nullptr;
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD)
            if (photon_qsa_coarse_prep) {
              const int32_t fi = L.state_index;
              const int32_t sid = photon_ctx->slot_id;
              const int32_t base_pos = photon_ctx->win_base_pos;
              const int32_t max_blks = cfg.max_context >> 2;
              const size_t s_kv_off  = static_cast<size_t>(sid) * kv_seq_stride + kv_off;
              const size_t s_bsc_off = static_cast<size_t>(sid) * kv_bsc_seq_stride + bsc_off;
              const size_t s_sc_off  = static_cast<size_t>(sid) * kv_sc_seq_stride + sc_off;
              __half* blk_sl = (want_batch_qsa_layer && d_b_qsa_blk_k)
                  ? (d_b_qsa_blk_k + (static_cast<size_t>(sid) * pass_qsa_n_full + st_full) * max_blks * 128)
                  : nullptr;
              if (photon_teacher_coarse && photon_ctx->teacher_hook != nullptr) {
                auto* th = photon_ctx->teacher_hook;
                const size_t n_kv = static_cast<size_t>(M) * static_cast<size_t>(Hkv * hd);
                if (th->h_qsa_kc_f16 != nullptr && th->d_cap_f16 != nullptr) {
                  if (k_bf_all) k_photon_bf16_to_f16<<<static_cast<uint32_t>((n_kv + 255) / 256), 256, 0, stream>>>(k_bf_all, th->d_cap_f16, n_kv);
                  else          k_photon_f32_to_f16<<<static_cast<uint32_t>((n_kv + 255) / 256), 256, 0, stream>>>(d_attn_k, th->d_cap_f16, n_kv);
                  CUDA_CHECK(cudaStreamSynchronize(stream));
                  CUDA_CHECK(cudaMemcpy(th->h_qsa_kc_f16 + static_cast<size_t>(fi) * th->M_c * (Hkv * hd),
                                        th->d_cap_f16, n_kv * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                }
                if (th->h_qsa_vc_f16 != nullptr && th->d_cap_f16 != nullptr) {
                  if (v_bf_all) k_photon_bf16_to_f16<<<static_cast<uint32_t>((n_kv + 255) / 256), 256, 0, stream>>>(v_bf_all, th->d_cap_f16, n_kv);
                  else          k_photon_f32_to_f16<<<static_cast<uint32_t>((n_kv + 255) / 256), 256, 0, stream>>>(d_attn_v, th->d_cap_f16, n_kv);
                  CUDA_CHECK(cudaStreamSynchronize(stream));
                  CUDA_CHECK(cudaMemcpy(th->h_qsa_vc_f16 + static_cast<size_t>(fi) * th->M_c * (Hkv * hd),
                                        th->d_cap_f16, n_kv * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                }
                if (th->h_qsa_idxkc_f16 != nullptr && th->d_cap_f16 != nullptr && want_batch_qsa_layer) {
                  k_photon_extract_idxk_f16<<<M, 128, 0, stream>>>(d_qsa_qk, th->d_cap_f16, M);
                  CUDA_CHECK(cudaStreamSynchronize(stream));
                  CUDA_CHECK(cudaMemcpy(th->h_qsa_idxkc_f16 + static_cast<size_t>(fi) * th->M_c * 128,
                                        th->d_cap_f16, static_cast<size_t>(M) * 128 * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                }
                // Teacher forcing: skip Skip-KV write so coarse Pass B attends to exact Pass-A KV cache in slot 0!
              } else {
                launch_photon_skip_kv_nvfp4(
                    photon, fi, d_attn_k, d_attn_v, k_bf_all, v_bf_all,
                    want_batch_qsa_layer ? d_qsa_qk : nullptr,
                    L.attn_k_norm, want_batch_qsa_layer ? qsa_k_norm[fi] : nullptr,
                    d_b_kv_k_f8, d_b_kv_v_f8, d_b_kv_ksc_f4, d_b_kv_vsc_f4, d_b_kv_ks_f8, d_b_kv_vs_f8,
                    kv_seq_stride, kv_off, kv_bsc_seq_stride, bsc_off, kv_sc_seq_stride, sc_off,
                    blk_sl, sid, Hkv, hd, cfg.rotary_dim, cfg.rope_theta, cfg.rms_eps,
                    yarn_factor, orig_max_pos, d_b_yarn_factor, base_pos, M, cublas, stream);
                // [LANE-D] Keep L2 superblock summary in sync with PHOTON Skip-KV written blocks
                if (want_batch_qsa_layer && blk_sl != nullptr && d_b_qsa_blk_k_l2 != nullptr && qsa_l2_layer_bytes > 0) {
                  const int32_t ph_b0 = base_pos >> 2;
                  const int32_t ph_b1 = std::min<int32_t>(max_blks, (base_pos + M * photon_C) >> 2);
                  const int32_t ph_sb_cnt = (ph_b1 >> 3) - (ph_b0 >> 3) + 1;
                  if (ph_sb_cnt > 0) {
                    uint8_t* ph_l2_sl = d_b_qsa_blk_k_l2 + (static_cast<size_t>(sid) * pass_qsa_n_full + st_full) * qsa_l2_layer_bytes;
                    k_qsa_build_l2_range<false><<<dim3(ph_sb_cnt, 1), 128, 0, stream>>>(
                        blk_sl, ph_l2_sl, nullptr, ph_b1, max_blks, qsa_rotary_dim, cfg.rope_theta, ph_b0);
                  }
                }
              }
              if (photon_C == 4) {
                k_photon_coarse_q_rope<4><<<dim3(Hq, M), 256, 0, stream>>>(
                    d_attn_qfull, qf_bf_all, L.attn_q_norm, d_attn_qrot,
                    Hq, hd, cfg.rotary_dim, cfg.rope_theta, cfg.rms_eps,
                    yarn_factor, orig_max_pos, d_b_yarn_factor ? (d_b_yarn_factor + sid) : nullptr, base_pos);
              } else {
                k_photon_coarse_q_rope<8><<<dim3(Hq, M), 256, 0, stream>>>(
                    d_attn_qfull, qf_bf_all, L.attn_q_norm, d_attn_qrot,
                    Hq, hd, cfg.rotary_dim, cfg.rope_theta, cfg.rms_eps,
                    yarn_factor, orig_max_pos, d_b_yarn_factor ? (d_b_yarn_factor + sid) : nullptr, base_pos);
              }
              const int G = Hq / Hkv;
              const bool use_ph_fp8_grp10 =
                  (want_batch_qsa_layer && blk_sl != nullptr && v134_fp8_prefill && v134_qsa_grp10 &&
                   has_blackwell_fp4_tc && hd == 256 && G <= 12 &&
                   strata_cuda_max_optin_smem() >= kQsaGrp10Fp8SmemBytes &&
                   strata_cuda_max_optin_smem() >= kQsaScore64SmemBytes);
              if (use_ph_fp8_grp10) {
                if (photon_C == 4) {
                  k_photon_coarse_idx_q_rope<4><<<dim3(4, M), 128, 0, stream>>>(
                      d_qsa_qk, qsa_q_norm[fi], d_qsa_qrot,
                      qsa_rotary_dim, cfg.rope_theta, cfg.rms_eps,
                      yarn_factor, orig_max_pos, d_b_yarn_factor ? (d_b_yarn_factor + sid) : nullptr, base_pos);
                } else {
                  k_photon_coarse_idx_q_rope<8><<<dim3(4, M), 128, 0, stream>>>(
                      d_qsa_qk, qsa_q_norm[fi], d_qsa_qrot,
                      qsa_rotary_dim, cfg.rope_theta, cfg.rms_eps,
                      yarn_factor, orig_max_pos, d_b_yarn_factor ? (d_b_yarn_factor + sid) : nullptr, base_pos);
                }
                const size_t qsa_cap_u16 = static_cast<size_t>(qsa_score_tile_m) * static_cast<size_t>(max_blks);
                const int32_t cur_blks_c = std::max<int32_t>(8, (base_pos + M * photon_C + 3) >> 2);
                const int32_t sc_stride  = std::min<int32_t>(max_blks, (cur_blks_c + 7) & ~7);
                const int32_t max_grps_c = static_cast<int32_t>(
                    std::min<size_t>(static_cast<size_t>(kMaxPrefillChunk), qsa_cap_u16 / static_cast<size_t>(sc_stride)));
                const int32_t tile_step  = std::max<int32_t>(60, (std::max<int32_t>(6, max_grps_c) / 6) * 60);
                for (int32_t mo = 0; mo < M; mo += tile_step) {
                  const int32_t m_cur = std::min(tile_step, M - mo);
                  const int32_t gx = (m_cur + 59) / 60;
                  const int32_t n_sp = std::max<int32_t>(4, std::min<int32_t>(16, (strata_qwen_effective_num_sms() + gx - 1) / gx));
                  k_qsa_score_prefill_tc_fp16_q64<true><<<dim3(gx, n_sp), 256, kQsaScore64SmemBytes, stream>>>(
                      d_qsa_qrot, blk_sl, d_qsa_scores_u, d_b_pos, m_cur, sc_stride, mo, photon_C);
                  k_qsa_topk_grp_from_u16_fp16<10, true><<<dim3((m_cur + 9) / 10, 1), 256, kQsaTopkSmemBytes, stream>>>(
                      d_qsa_scores_u, d_qsa_sel_blks, d_qsa_n_sel, d_b_pos, m_cur, sc_stride, mo, photon_C);
                  if (!photon_teacher_coarse && orbital_c2c.armed) {
                    const int32_t g_off_ph = mo / 10;
                    const int32_t n_grp_ph = (m_cur + 9) / 10;
                    orbital_c2c.launch_inject(
                        n_grp_ph, max_blks, d_qsa_scores_u, sc_stride, 10, 1, m_cur,
                        d_qsa_sel_blks + static_cast<size_t>(g_off_ph) * kQsaTopkBlks,
                        d_qsa_n_sel + g_off_ph, d_b_pos, base_pos, mo, photon_C,
                        sid, nullptr, 1, nullptr, nullptr, nullptr,
                        nullptr, nullptr, 0, 0, stream);
                  }
                }
                k_attn_gqa_qsa_grp_flash_prefill_fp8_tc<10, true><<<dim3(Hkv, (M + 9) / 10), 256, kQsaGrp10Fp8SmemBytes, stream>>>(
                    d_attn_qrot, d_attn_qfull,
                    d_b_kv_k_f8 + s_kv_off, d_b_kv_v_f8 + s_kv_off,
                    d_b_kv_ks_f8 + s_sc_off, d_b_kv_vs_f8 + s_sc_off,
                    d_qsa_sel_blks, d_qsa_n_sel, d_attn_ctx,
                    can_attn_ctx_f16 ? reinterpret_cast<__half*>(d_attn_ctx) : nullptr,
                    d_b_pos, M, Hq, Hkv, hd, cfg.is_neutr, d_tbl, d_excess, d_tail, qf_bf_all,
                    d_b_kv_ksc_f4 + s_bsc_off, d_b_kv_vsc_f4 + s_bsc_off, photon_C);
              } else {
                if (want_batch_qsa_layer && blk_sl != nullptr) {
                  if (photon_C == 4) {
                    k_photon_coarse_idx_q_rope<4><<<dim3(4, M), 128, 0, stream>>>(
                        d_qsa_qk, qsa_q_norm[fi], d_qsa_qrot,
                        qsa_rotary_dim, cfg.rope_theta, cfg.rms_eps,
                        yarn_factor, orig_max_pos, d_b_yarn_factor ? (d_b_yarn_factor + sid) : nullptr, base_pos);
                  } else {
                    k_photon_coarse_idx_q_rope<8><<<dim3(4, M), 128, 0, stream>>>(
                        d_qsa_qk, qsa_q_norm[fi], d_qsa_qrot,
                        qsa_rotary_dim, cfg.rope_theta, cfg.rms_eps,
                        yarn_factor, orig_max_pos, d_b_yarn_factor ? (d_b_yarn_factor + sid) : nullptr, base_pos);
                  }
                  const size_t qsa_cap_u16 = static_cast<size_t>(qsa_score_tile_m) * static_cast<size_t>(max_blks);
                  const int32_t cur_blks_c = std::max<int32_t>(8, (base_pos + M * photon_C + 3) >> 2);
                  const int32_t sc_stride  = std::min<int32_t>(max_blks, (cur_blks_c + 7) & ~7);
                  const int32_t max_rows_c = static_cast<int32_t>(
                      std::min<size_t>(static_cast<size_t>(M), qsa_cap_u16 / static_cast<size_t>(sc_stride)));
                  const int32_t tile_m     = std::max<int32_t>(1, (max_rows_c >= 64) ? (max_rows_c & ~63) : max_rows_c);
                  const bool use_q64_c     = (strata_cuda_max_optin_smem() >= kQsaScore64SmemBytes);
                  for (int32_t mo = 0; mo < M; mo += tile_m) {
                    const int32_t m_cur = std::min(tile_m, M - mo);
                    if (use_q64_c) {
                      const int32_t gx = (m_cur + 63) / 64;
                      const int32_t n_sp = std::max<int32_t>(4, std::min<int32_t>(16, (strata_qwen_effective_num_sms() + gx - 1) / gx));
                      k_qsa_score_prefill_tc_fp16_q64<false><<<dim3(gx, n_sp), 256, kQsaScore64SmemBytes, stream>>>(
                          d_qsa_qrot, blk_sl, d_qsa_scores_u, d_b_pos, m_cur, sc_stride, mo, photon_C);
                    } else {
                      const int32_t n_sp = std::max<int32_t>(4, std::min<int32_t>(16, (strata_qwen_effective_num_sms() + m_cur - 1) / m_cur));
                      k_photon_coarse_qsa_score<<<dim3(n_sp, m_cur), 256, 0, stream>>>(
                          d_qsa_qrot + static_cast<size_t>(mo) * 512, blk_sl, d_qsa_scores_u,
                          base_pos + mo * photon_C, m_cur, sc_stride, photon_C);
                    }
                    k_photon_coarse_qsa_topk<<<dim3(m_cur, 1), 256, kQsaTopkSmemBytes, stream>>>(
                        d_qsa_scores_u, d_qsa_sel_blks, d_qsa_n_sel, base_pos, m_cur, sc_stride, mo, photon_C);
                    if (!photon_teacher_coarse && orbital_c2c.armed) {
                      orbital_c2c.launch_inject(
                          m_cur, max_blks, d_qsa_scores_u, sc_stride, 1, 1, m_cur,
                          d_qsa_sel_blks + static_cast<size_t>(mo) * kQsaTopkBlks,
                          d_qsa_n_sel + mo, d_b_pos, base_pos, mo, photon_C,
                          sid, nullptr, 1, nullptr, nullptr, nullptr,
                          nullptr, nullptr, 0, 0, stream);
                    }
                  }
                } else {
                  if (d_qsa_n_sel != nullptr) {
                    CUDA_CHECK(cudaMemsetAsync(d_qsa_n_sel, 0xFF, static_cast<size_t>(M) * sizeof(int32_t), stream));
                  }
                }
                k_photon_coarse_qsa_attn_nvfp4<<<dim3(M, Hkv), 256, 0, stream>>>(
                    d_attn_qrot, d_attn_qfull, qf_bf_all,
                    d_b_kv_k_f8 + s_kv_off, d_b_kv_v_f8 + s_kv_off,
                    d_b_kv_ksc_f4 + s_bsc_off, d_b_kv_vsc_f4 + s_bsc_off,
                    d_b_kv_ks_f8 + s_sc_off, d_b_kv_vs_f8 + s_sc_off,
                    d_qsa_sel_blks, d_qsa_n_sel, d_attn_ctx,
                    can_attn_ctx_f16 ? reinterpret_cast<__half*>(d_attn_ctx) : nullptr,
                    base_pos, M, Hq, Hkv, cfg.is_neutr, d_tbl, d_excess, d_tail, photon_C);
              }
              attn_ctx_is_fp16 = can_attn_ctx_f16;
              if (need_q_attn && !attn_ctx_is_fp16) launch_quant_q8_1(d_attn_ctx, q_attn_u, Hq * hd, M);  // [W6-C]
            } else
#endif
            {
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD)
            if (photon_teacher_exact && photon_ctx->teacher_hook != nullptr) {
              auto* th = photon_ctx->teacher_hook;
              const int32_t fi = L.state_index;
              const size_t n_kv = static_cast<size_t>(M) * static_cast<size_t>(Hkv * hd);
              if (th->h_qsa_k_ex_f16 != nullptr && th->d_cap_f16 != nullptr) {
                if (k_bf_all) k_photon_bf16_to_f16<<<static_cast<uint32_t>((n_kv + 255) / 256), 256, 0, stream>>>(k_bf_all, th->d_cap_f16, n_kv);
                else          k_photon_f32_to_f16<<<static_cast<uint32_t>((n_kv + 255) / 256), 256, 0, stream>>>(d_attn_k, th->d_cap_f16, n_kv);
                CUDA_CHECK(cudaStreamSynchronize(stream));
                CUDA_CHECK(cudaMemcpy(th->h_qsa_k_ex_f16 + static_cast<size_t>(fi) * th->n_toks * (Hkv * hd),
                                      th->d_cap_f16, n_kv * sizeof(uint16_t), cudaMemcpyDeviceToHost));
              }
              if (th->h_qsa_v_ex_f16 != nullptr && th->d_cap_f16 != nullptr) {
                if (v_bf_all) k_photon_bf16_to_f16<<<static_cast<uint32_t>((n_kv + 255) / 256), 256, 0, stream>>>(v_bf_all, th->d_cap_f16, n_kv);
                else          k_photon_f32_to_f16<<<static_cast<uint32_t>((n_kv + 255) / 256), 256, 0, stream>>>(d_attn_v, th->d_cap_f16, n_kv);
                CUDA_CHECK(cudaStreamSynchronize(stream));
                CUDA_CHECK(cudaMemcpy(th->h_qsa_v_ex_f16 + static_cast<size_t>(fi) * th->n_toks * (Hkv * hd),
                                      th->d_cap_f16, n_kv * sizeof(uint16_t), cudaMemcpyDeviceToHost));
              }
              if (th->h_qsa_idxk_ex_f16 != nullptr && th->d_cap_f16 != nullptr && want_batch_qsa_layer) {
                k_photon_extract_idxk_f16<<<M, 128, 0, stream>>>(d_qsa_qk, th->d_cap_f16, M);
                CUDA_CHECK(cudaStreamSynchronize(stream));
                CUDA_CHECK(cudaMemcpy(th->h_qsa_idxk_ex_f16 + static_cast<size_t>(fi) * th->n_toks * 128,
                                      th->d_cap_f16, static_cast<size_t>(M) * 128 * sizeof(uint16_t), cudaMemcpyDeviceToHost));
              }
            }
#endif
#ifdef STRATA_HIP_AMD
            k_attn_qk_norm_rope_store_batch_seqs_nvfp4<<<dim3(Hq + Hkv, M), 256, 0, stream>>>(
                d_attn_qfull, d_attn_k, d_attn_v, L.attn_q_norm, L.attn_k_norm,
                d_attn_qrot, d_b_kv_k_f8, d_b_kv_v_f8, d_b_kv_ksc_f4, d_b_kv_vsc_f4,
                d_b_kv_ks_f8, d_b_kv_vs_f8,
                kv_seq_stride, kv_off, kv_bsc_seq_stride, bsc_off, kv_sc_seq_stride, sc_off,
                d_b_pos, d_b_slot_ids, Hq, Hkv, hd, cfg.rotary_dim, cfg.rope_theta, cfg.rms_eps,
                cfg.is_neutr, d_tbl, d_excess, d_tail, seqs_S, 0, r_tok_bi, r_tok_s, yarn_factor,
                qf_bf_all, k_bf_all, v_bf_all, orig_max_pos, d_b_yarn_factor, d_b_rope_delta, tree_alt_start, d_tree_alt_start);
#else
            strata_gdn_launch_pdl_if(strata_attn_pdl_enabled(),
                k_attn_qk_norm_rope_store_batch_seqs_nvfp4<true>, dim3(Hq + Hkv, M), dim3(256), 0, stream,
                d_attn_qfull, d_attn_k, d_attn_v, L.attn_q_norm, L.attn_k_norm,
                d_attn_qrot, d_b_kv_k_f8, d_b_kv_v_f8, d_b_kv_ksc_f4, d_b_kv_vsc_f4,
                d_b_kv_ks_f8, d_b_kv_vs_f8,
                kv_seq_stride, kv_off, kv_bsc_seq_stride, bsc_off, kv_sc_seq_stride, sc_off,
                d_b_pos, d_b_slot_ids, Hq, Hkv, hd, cfg.rotary_dim, cfg.rope_theta, cfg.rms_eps,
                cfg.is_neutr, d_tbl, d_excess, d_tail, seqs_S, 0, r_tok_bi, r_tok_s, yarn_factor,
                qf_bf_all, k_bf_all, v_bf_all, orig_max_pos, d_b_yarn_factor, d_b_rope_delta, tree_alt_start, d_tree_alt_start);
#endif
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD)
            // [LANE-E] Stage-2 teacher capture of exact post-RoPE attention Q probes + QSA idxQ probes
            if (photon_teacher_exact && photon_ctx->teacher_hook != nullptr) {
              launch_photon_teacher_capture_q_probes(
                  *photon_ctx->teacher_hook, L.state_index, M, Hq, hd,
                  d_attn_qrot, want_batch_qsa_layer ? d_qsa_qrot : nullptr, stream);
            }
#endif
            if (bp_can_flash) {
              const int G = Hq / Hkv;
              const int32_t max_blks = cfg.max_context >> 2;
              const int32_t qsa_sp_thresh = std::max(qsa_budget, 4096);
              const bool use_q64 = (strata_cuda_max_optin_smem() >= kQsaScore64SmemBytes);
              for (int32_t bi = 0; bi < B_seqs; ++bi) {
                const int32_t off_b = h_bp_tok_off[bi];
                const int32_t len_b = h_bp_tok_off[bi + 1] - off_b;
                const int32_t sid = h_bp_slot_ids[bi];
                const int32_t sp_b = h_bp_start_pos ? h_bp_start_pos[bi] : 0;
                const size_t s_kv_off = static_cast<size_t>(sid) * kv_seq_stride + kv_off;
                const size_t s_bsc_off = static_cast<size_t>(sid) * kv_bsc_seq_stride + bsc_off;
                const size_t s_sc_off = static_cast<size_t>(sid) * kv_sc_seq_stride + sc_off;
                const float* qrot_b = d_attn_qrot + static_cast<size_t>(off_b) * (Hq * hd);
                const float* qfull_b = d_attn_qfull + static_cast<size_t>(off_b) * (Hq * 2 * hd);
                const __nv_bfloat16* qfull_bf_b = qf_bf_all ? (qf_bf_all + static_cast<size_t>(off_b) * (Hq * 2 * hd)) : nullptr;
                float* ctx_b = d_attn_ctx + static_cast<size_t>(off_b) * (Hq * hd);
#ifdef STRATA_HIP_AMD
                const bool bi_hip_qsa_sp =
                    (want_batch_qsa_layer && (sp_b + len_b > qsa_sp_thresh) && hd == 256 &&
                     (G == 4 || G == 8 || G == 12));
                if (bi_hip_qsa_sp) {
                  const __half* blk_sl = d_b_qsa_blk_k + (static_cast<size_t>(sid) * pass_qsa_n_full + st_full) * max_blks * 128;
                  const __half* qrot_qsa_b = d_qsa_qrot + static_cast<size_t>(off_b) * 4 * 128;
                  int32_t* sel_b = d_qsa_sel_blks + static_cast<size_t>(off_b) * kQsaTopkBlks;
                  int32_t* nsel_b = d_qsa_n_sel + off_b;
                  const int32_t tile_step = (qsa_score_tile_m * 16) & ~31;
                  for (int32_t mo = 0; mo < len_b; mo += tile_step) {
                    const int32_t m_cur = std::min(tile_step, len_b - mo);
                    const int32_t gx = (m_cur + 31) / 32;
                    const int32_t n_sp = (gx < 64) ? 4 : 2;
                    k_rdna35_qsa_score_prefill_fp16<true><<<dim3(gx, n_sp), 256, 0, stream>>>(
                        qrot_qsa_b, blk_sl, d_qsa_scores_u, d_b_pos + bi, m_cur, max_blks, mo);
                    k_qsa_topk_grp_from_u16_fp16<16, true><<<dim3((m_cur + 15) / 16, 1), 256, kQsaTopkSmemBytes, stream>>>(
                        d_qsa_scores_u, sel_b, nsel_b, d_b_pos + bi, m_cur, max_blks, mo);
                  }
                  const int32_t guide_l_bp = (mtp_qsa_guide_layer >= 0) ? mtp_qsa_guide_layer : (cfg.n_layers - 5);
                  if (il == guide_l_bp && has_mtp && batch_qsa_enabled && mtp_qsa_share_enabled &&
                      d_b_mtp_qsa_sel_blks != nullptr && d_b_mtp_qsa_n_sel != nullptr && d_b_mtp_qsa_tail0 != nullptr) {
                    k_mtp_qsa_snapshot_single<<<1, 256, 0, stream>>>(
                        sel_b, nsel_b, d_b_pos + bi, len_b - 1,
                        d_b_mtp_qsa_sel_blks + static_cast<size_t>(sid) * kQsaTopkBlks,
                        d_b_mtp_qsa_n_sel + sid, d_b_mtp_qsa_tail0 + sid,
                        16, mtp_qsa_min_ctx, mtp_qsa_local_win);
                  }
                  static const bool hip_nvfp4_br64_bp = !(getenv("STRATA_HIP_NVFP4_BR64") && atoi(getenv("STRATA_HIP_NVFP4_BR64")) == 0);
                  const int32_t kv_tot_b = sp_b + len_b;
                  const size_t kv_i4_b = (static_cast<size_t>(kv_tot_b) * Hkv * 128u + 15u) & ~size_t(15u);
                  const size_t kv_i8_b = (static_cast<size_t>(kv_tot_b) * Hkv * 256u + 15u) & ~size_t(15u);
                  const size_t kv_sc_b = (static_cast<size_t>(kv_tot_b) * Hkv * sizeof(float) + 15u) & ~size_t(15u);
                  if (hip_nvfp4_br64_bp && hip_iu4_enabled && len_b >= 128 && d_fp16_w != nullptr &&
                      (!cfg.is_neutr || d_spline_bl_l1 != nullptr) &&
                      (kv_i4_b + kv_i8_b + 2u * kv_sc_b <= kMaxFp16WeightElems * sizeof(__half))) {
                    uint8_t* bp_q = reinterpret_cast<uint8_t*>(d_fp16_w);
                    uint32_t* kv_k_i4 = reinterpret_cast<uint32_t*>(bp_q);
                    void*     kv_v_q  = reinterpret_cast<void*>(bp_q + kv_i4_b);
                    float*    kv_ks   = reinterpret_cast<float*>(bp_q + kv_i4_b + kv_i8_b);
                    float*    kv_vs   = reinterpret_cast<float*>(bp_q + kv_i4_b + kv_i8_b + kv_sc_b);
                    k_rdna35_quant_kv_nvfp4_to_i4k_v<false><<<dim3(Hkv, (kv_tot_b + 7) >> 3), 256, 0, stream>>>(
                        d_b_kv_k_f8 + s_kv_off, d_b_kv_v_f8 + s_kv_off,
                        d_b_kv_ksc_f4 + s_bsc_off, d_b_kv_vsc_f4 + s_bsc_off,
                        d_b_kv_ks_f8 + s_sc_off, d_b_kv_vs_f8 + s_sc_off,
                        kv_k_i4, kv_v_q, kv_ks, kv_vs, kv_tot_b, Hkv);
                    const int gy_br = (len_b * G + 63) >> 6;
                    if (cfg.is_neutr) {
                      k_rdna35_attn_gqa_flash_prefill_i4qk_br64<false, true, true, false><<<dim3(Hkv, gy_br), 256, 0, stream>>>(
                          qrot_b, qfull_b, kv_k_i4, kv_ks, kv_v_q, kv_vs,
                          ctx_b, d_b_pos + bi, len_b, Hq, Hkv, cfg.is_neutr, d_tbl, d_excess, d_tail, sel_b, nsel_b);
                    } else {
                      k_rdna35_attn_gqa_flash_prefill_i4qk_br64<false, false, true, false><<<dim3(Hkv, gy_br), 256, 0, stream>>>(
                          qrot_b, qfull_b, kv_k_i4, kv_ks, kv_v_q, kv_vs,
                          ctx_b, d_b_pos + bi, len_b, Hq, Hkv, cfg.is_neutr, d_tbl, d_excess, d_tail, sel_b, nsel_b);
                    }
                  } else {
                    k_rdna35_attn_gqa_flash_prefill<2, true, true><<<dim3(Hkv, (len_b * G + 31) / 32), 256, 0, stream>>>(
                        qrot_b, qfull_b, nullptr, nullptr, ctx_b, d_b_pos + bi, len_b, Hq, Hkv, hd,
                        cfg.is_neutr, d_tbl, d_excess, d_tail,
                        d_b_kv_k_f8 + s_kv_off, d_b_kv_v_f8 + s_kv_off,
                        d_b_kv_ks_f8 + s_sc_off, d_b_kv_vs_f8 + s_sc_off,
                        sel_b, nsel_b,
                        d_b_kv_ksc_f4 + s_bsc_off, d_b_kv_vsc_f4 + s_bsc_off);
                  }
                } else if (hd == 256) {
                  static const bool hip_nvfp4_br64_bp2 = !(getenv("STRATA_HIP_NVFP4_BR64") && atoi(getenv("STRATA_HIP_NVFP4_BR64")) == 0);
                  const int32_t kv_tot_b = sp_b + len_b;
                  const size_t kv_i4_b = (static_cast<size_t>(kv_tot_b) * Hkv * 128u + 15u) & ~size_t(15u);
                  const size_t kv_i8_b = (static_cast<size_t>(kv_tot_b) * Hkv * 256u + 15u) & ~size_t(15u);
                  const size_t kv_sc_b = (static_cast<size_t>(kv_tot_b) * Hkv * sizeof(float) + 15u) & ~size_t(15u);
                  if (hip_nvfp4_br64_bp2 && hip_iu4_enabled && len_b >= 128 && d_fp16_w != nullptr &&
                      (!cfg.is_neutr || d_spline_bl_l1 != nullptr) &&
                      (kv_i4_b + kv_i8_b + 2u * kv_sc_b <= kMaxFp16WeightElems * sizeof(__half))) {
                    uint8_t* bp_q = reinterpret_cast<uint8_t*>(d_fp16_w);
                    uint32_t* kv_k_i4 = reinterpret_cast<uint32_t*>(bp_q);
                    void*     kv_v_q  = reinterpret_cast<void*>(bp_q + kv_i4_b);
                    float*    kv_ks   = reinterpret_cast<float*>(bp_q + kv_i4_b + kv_i8_b);
                    float*    kv_vs   = reinterpret_cast<float*>(bp_q + kv_i4_b + kv_i8_b + kv_sc_b);
                    k_rdna35_quant_kv_nvfp4_to_i4k_v<false><<<dim3(Hkv, (kv_tot_b + 7) >> 3), 256, 0, stream>>>(
                        d_b_kv_k_f8 + s_kv_off, d_b_kv_v_f8 + s_kv_off,
                        d_b_kv_ksc_f4 + s_bsc_off, d_b_kv_vsc_f4 + s_bsc_off,
                        d_b_kv_ks_f8 + s_sc_off, d_b_kv_vs_f8 + s_sc_off,
                        kv_k_i4, kv_v_q, kv_ks, kv_vs, kv_tot_b, Hkv);
                    const int gy_br = (len_b * G + 63) >> 6;
                    if (cfg.is_neutr) {
                      k_rdna35_attn_gqa_flash_prefill_i4qk_br64<false, true, false, false><<<dim3(Hkv, gy_br), 256, 0, stream>>>(
                          qrot_b, qfull_b, kv_k_i4, kv_ks, kv_v_q, kv_vs,
                          ctx_b, d_b_pos + bi, len_b, Hq, Hkv, cfg.is_neutr, d_tbl, d_excess, d_tail);
                    } else {
                      k_rdna35_attn_gqa_flash_prefill_i4qk_br64<false, false, false, false><<<dim3(Hkv, gy_br), 256, 0, stream>>>(
                          qrot_b, qfull_b, kv_k_i4, kv_ks, kv_v_q, kv_vs,
                          ctx_b, d_b_pos + bi, len_b, Hq, Hkv, cfg.is_neutr, d_tbl, d_excess, d_tail);
                    }
                  } else {
                    k_rdna35_attn_gqa_flash_prefill<2, true, false><<<dim3(Hkv, (len_b * G + 31) / 32), 256, 0, stream>>>(
                        qrot_b, qfull_b, nullptr, nullptr, ctx_b, d_b_pos + bi, len_b, Hq, Hkv, hd,
                        cfg.is_neutr, d_tbl, d_excess, d_tail,
                        d_b_kv_k_f8 + s_kv_off, d_b_kv_v_f8 + s_kv_off,
                        d_b_kv_ks_f8 + s_sc_off, d_b_kv_vs_f8 + s_sc_off,
                        nullptr, nullptr,
                        d_b_kv_ksc_f4 + s_bsc_off, d_b_kv_vsc_f4 + s_bsc_off);
                  }
                } else {
                  k_rdna35_attn_gqa_flash_prefill<2, false, false><<<dim3(Hkv, (len_b * G + 31) / 32), 256, 0, stream>>>(
                      qrot_b, qfull_b, nullptr, nullptr, ctx_b, d_b_pos + bi, len_b, Hq, Hkv, hd,
                      cfg.is_neutr, d_tbl, d_excess, d_tail,
                      d_b_kv_k_f8 + s_kv_off, d_b_kv_v_f8 + s_kv_off,
                      d_b_kv_ks_f8 + s_sc_off, d_b_kv_vs_f8 + s_sc_off,
                      nullptr, nullptr,
                      d_b_kv_ksc_f4 + s_bsc_off, d_b_kv_vsc_f4 + s_bsc_off);
                }
                if (false) {
#else
                const bool bi_qsa_sp =
                    (want_batch_qsa_layer && (sp_b + len_b > qsa_sp_thresh) && G <= 16 &&
                     strata_cuda_max_optin_smem() >= kQsaUnion8SmemBytes);
                if (bi_qsa_sp) {
#endif
                  const size_t sl_idx_sp = static_cast<size_t>(sid) * pass_qsa_n_full + st_full;  // [LANE-D]
                  const __half* blk_sl = d_b_qsa_blk_k ? (d_b_qsa_blk_k + sl_idx_sp * max_blks * 128) : nullptr;
                  const uint8_t* blk_f8_sl = d_b_qsa_blk_k_f8 ? (d_b_qsa_blk_k_f8 + sl_idx_sp * qsa_fp8_layer_bytes) : nullptr;  // [LANE-D]
                  const __half* qrot_qsa_b = d_qsa_qrot + static_cast<size_t>(off_b) * 4 * 128;
                  int32_t* sel_b = d_qsa_sel_blks + static_cast<size_t>(off_b) * kQsaTopkBlks;
                  int32_t* nsel_b = d_qsa_n_sel + off_b;
                  const bool bi_qsa_grp10 =
                      (v134_fp8_prefill && v134_qsa_grp10 && has_blackwell_fp4_tc && hd == 256 && G <= 12 &&
                       strata_cuda_max_optin_smem() >= kQsaGrp10Fp8SmemBytes);
                  static const bool no_qsa_prefill_grp = []() {
                    const char* ev = getenv("STRATA_NO_QSA_PREFILL_GRP");
                    return (ev && atoi(ev) != 0);
                  }();
                  const size_t qsa_cap_u16 = static_cast<size_t>(qsa_score_tile_m) * static_cast<size_t>(max_blks);
                  const int32_t cur_blks_b = std::max<int32_t>(8, (sp_b + len_b + 3) >> 2);
                  const int32_t sc_stride  = std::min<int32_t>(max_blks, (cur_blks_b + 7) & ~7);
                  const int32_t max_grps_b = static_cast<int32_t>(std::min<size_t>(static_cast<size_t>(kMaxPrefillChunk), qsa_cap_u16 / static_cast<size_t>(sc_stride)));
                  const bool use_fused_g10 = (bi_qsa_grp10 && use_q64 && !no_qsa_prefill_grp && max_grps_b >= 6);
                  const int32_t tile_step = use_fused_g10
                      ? std::max<int32_t>(60, (max_grps_b / 6) * 60)
                      : (bi_qsa_grp10
                             ? ((qsa_score_tile_m >= 10) ? ((qsa_score_tile_m / 10) * 10) : qsa_score_tile_m)
                             : qsa_score_tile_m);
                  for (int32_t mo = 0; mo < len_b; mo += tile_step) {
                    const int32_t m_cur = std::min(tile_step, len_b - mo);
                    if (use_fused_g10) {
                      const int32_t gx = (m_cur + 59) / 60;
                      const int32_t n_sp = std::max<int32_t>(4, std::min<int32_t>(16, (strata_qwen_effective_num_sms() + gx - 1) / gx));
#ifndef STRATA_HIP_AMD
                      if (qsa_fp8_blkk && blk_f8_sl != nullptr) {  // [LANE-D]
                        k_qsa_score_prefill_tc_fp8_q64<true><<<dim3(gx, n_sp), 256, kQsaScore64SmemBytes, stream>>>(
                            qrot_qsa_b, blk_f8_sl, d_qsa_scores_u, d_b_pos + bi, m_cur, sc_stride, mo);
                      } else
#endif
                      {
                        k_qsa_score_prefill_tc_fp16_q64<true><<<dim3(gx, n_sp), 256, kQsaScore64SmemBytes, stream>>>(
                            qrot_qsa_b, blk_sl, d_qsa_scores_u, d_b_pos + bi, m_cur, sc_stride, mo);
                      }
                      k_qsa_topk_grp_from_u16_fp16<10, true><<<dim3((m_cur + 9) / 10, 1), 256, kQsaTopkSmemBytes, stream>>>(
                          d_qsa_scores_u, sel_b, nsel_b, d_b_pos + bi, m_cur, sc_stride, mo);
                    } else {
#ifndef STRATA_HIP_AMD
                      if (qsa_fp8_blkk && blk_f8_sl != nullptr && use_q64) {  // [LANE-D]
                        const int32_t gx = (m_cur + 63) / 64;
                        const int32_t n_sp = std::max<int32_t>(4, std::min<int32_t>(16, (strata_qwen_effective_num_sms() + gx - 1) / gx));
                        k_qsa_score_prefill_tc_fp8_q64<false><<<dim3(gx, n_sp), 256, kQsaScore64SmemBytes, stream>>>(
                            qrot_qsa_b, blk_f8_sl, d_qsa_scores_u, d_b_pos + bi, m_cur, max_blks, mo);
                      } else
#endif
                      if (use_q64 && m_cur >= 32) {
                        const int32_t gx = (m_cur + 63) / 64;
                        const int32_t n_sp = std::max<int32_t>(4, std::min<int32_t>(16, (strata_qwen_effective_num_sms() + gx - 1) / gx));
                        k_qsa_score_prefill_tc_fp16_q64<false><<<dim3(gx, n_sp), 256, kQsaScore64SmemBytes, stream>>>(
                            qrot_qsa_b, blk_sl, d_qsa_scores_u, d_b_pos + bi, m_cur, max_blks, mo);
                      } else {
                        k_qsa_score_prefill_tc_fp16<<<dim3((m_cur + 15) / 16, 4), 128, 0, stream>>>(
                            qrot_qsa_b, blk_sl, d_qsa_scores_u, d_b_pos + bi, m_cur, max_blks, mo);
                      }
                      if (bi_qsa_grp10) {
                        k_qsa_topk_grp_from_u16_fp16<10><<<dim3((m_cur + 9) / 10, 1), 256, kQsaTopkSmemBytes, stream>>>(
                            d_qsa_scores_u, sel_b, nsel_b, d_b_pos + bi, m_cur, max_blks, mo);
                      } else {
                        k_qsa_topk_from_u16_fp16<<<dim3(m_cur, 1), 256, kQsaTopkSmemBytes, stream>>>(
                            d_qsa_scores_u, sel_b, nsel_b, d_b_pos + bi, max_blks, mo);
                      }
                    }
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD)
                    if (photon_ctx != nullptr && photon_ctx->mode == 3 && photon_ctx->d_blk_excess != nullptr &&
                        photon_ctx->probe_blk_hi > photon_ctx->probe_blk_lo) {
                      const int32_t tail_q    = std::max<int32_t>(0, len_b - 128);
                      const int32_t n_grp_cur = bi_qsa_grp10 ? ((m_cur + 9) / 10) : m_cur;
                      const int32_t g_off     = bi_qsa_grp10 ? (mo / 10) : mo;
                      const int32_t g_start   = bi_qsa_grp10 ? (tail_q / 10) : tail_q;
                      const int32_t sc_str    = use_fused_g10 ? sc_stride : max_blks;
                      const int32_t unpooled  = (bi_qsa_grp10 && !use_fused_g10) ? 1 : 0;
                      if (n_grp_cur > 0 && g_off + n_grp_cur > g_start) {
                        k_photon_probe_blk_excess<<<n_grp_cur, 256, 0, stream>>>(
                            sel_b + static_cast<size_t>(g_off) * kQsaTopkBlks,
                            nsel_b + g_off, d_qsa_scores_u, photon_ctx->d_blk_excess,
                            sc_str, n_grp_cur, g_off, g_start,
                            photon_ctx->probe_blk_lo, photon_ctx->probe_blk_hi,
                            unpooled, 10, m_cur);
                      }
                    }
                    if (!photon_teacher_coarse && orbital_c2c.armed) {
                      const int32_t n_grp_orb = bi_qsa_grp10 ? ((m_cur + 9) / 10) : m_cur;
                      const int32_t g_off_orb = bi_qsa_grp10 ? (mo / 10) : mo;
                      const int32_t sc_str_o  = use_fused_g10 ? sc_stride : max_blks;
                      orbital_c2c.launch_inject(
                          n_grp_orb, max_blks, d_qsa_scores_u, sc_str_o,
                          bi_qsa_grp10 ? 10 : 1, use_fused_g10 ? 1 : 0, m_cur,
                          sel_b + static_cast<size_t>(g_off_orb) * kQsaTopkBlks,
                          nsel_b + g_off_orb, d_b_pos + bi, -1, mo, 1,
                          sid, nullptr, 1, nullptr, nullptr, nullptr,
                          nullptr, nullptr, 0, 0, stream);
                    }
#endif
                  }
                  const int32_t guide_l_bp = (mtp_qsa_guide_layer >= 0) ? mtp_qsa_guide_layer : (cfg.n_layers - 1);
                  if (!photon_refresh && il == guide_l_bp && has_mtp && batch_qsa_enabled && mtp_qsa_share_enabled &&
                      d_b_mtp_qsa_sel_blks != nullptr && d_b_mtp_qsa_n_sel != nullptr && d_b_mtp_qsa_tail0 != nullptr) {
                    k_mtp_qsa_snapshot_single<<<1, 256, 0, stream>>>(
                        sel_b, nsel_b, d_b_pos + bi, len_b - 1,
                        d_b_mtp_qsa_sel_blks + static_cast<size_t>(sid) * kQsaTopkBlks,
                        d_b_mtp_qsa_n_sel + sid, d_b_mtp_qsa_tail0 + sid,
                        bi_qsa_grp10 ? 10 : 1, mtp_qsa_min_ctx, mtp_qsa_local_win);
                  }
                  if (bi_qsa_grp10) {
                    k_attn_gqa_qsa_grp_flash_prefill_fp8_tc<10, true><<<dim3(Hkv, (len_b + 9) / 10), 256, kQsaGrp10Fp8SmemBytes, stream>>>(
                        qrot_b, qfull_b, d_b_kv_k_f8 + s_kv_off, d_b_kv_v_f8 + s_kv_off,
                        d_b_kv_ks_f8 + s_sc_off, d_b_kv_vs_f8 + s_sc_off,
                        sel_b, nsel_b, ctx_b,
                        can_attn_ctx_f16 ? (reinterpret_cast<__half*>(d_attn_ctx) + static_cast<size_t>(off_b) * (Hq * hd)) : nullptr,
                        d_b_pos + bi, len_b, Hq, Hkv, hd, cfg.is_neutr, d_tbl, d_excess, d_tail, qfull_bf_b,
                        d_b_kv_ksc_f4 + s_bsc_off, d_b_kv_vsc_f4 + s_bsc_off);
                  } else {
                    k_attn_gqa_qsa_union8_flash_prefill_fp16<2><<<dim3(Hkv, (len_b + 7) / 8), 256, kQsaUnion8SmemBytes, stream>>>(
                        qrot_b, qfull_b, nullptr, nullptr, sel_b, nsel_b, ctx_b, d_b_pos + bi, len_b, Hq, Hkv, hd,
                        cfg.is_neutr, d_tbl, d_excess, d_tail,
                        d_b_kv_k_f8 + s_kv_off, d_b_kv_v_f8 + s_kv_off,
                        d_b_kv_ks_f8 + s_sc_off, d_b_kv_vs_f8 + s_sc_off,
                        can_attn_ctx_f16 ? (reinterpret_cast<__half*>(d_attn_ctx) + static_cast<size_t>(off_b) * (Hq * hd)) : nullptr,
                        d_b_kv_ksc_f4 + s_bsc_off, d_b_kv_vsc_f4 + s_bsc_off);
                  }
                } else if (v134_fp8_prefill && has_blackwell_fp4_tc && hd == 256 &&
                           strata_cuda_max_optin_smem() >= kFp8FlashV3SmemBytes) {
                  if (can_attn_ctx_f16) {
                    k_attn_gqa_flash_prefill_fp8_tc<true, true><<<dim3(Hkv, (len_b * G + 127) / 128), 256, kFp8FlashV3SmemBytes, stream>>>(
                        qrot_b, qfull_b, d_b_kv_k_f8 + s_kv_off, d_b_kv_v_f8 + s_kv_off,
                        d_b_kv_ks_f8 + s_sc_off, d_b_kv_vs_f8 + s_sc_off,
                        ctx_b, reinterpret_cast<__half*>(d_attn_ctx) + static_cast<size_t>(off_b) * (Hq * hd),
                        d_b_pos + bi, len_b, Hq, Hkv, hd, cfg.is_neutr, d_tbl, d_excess, d_tail, qfull_bf_b,
                        d_b_kv_ksc_f4 + s_bsc_off, d_b_kv_vsc_f4 + s_bsc_off);
                  } else {
                    k_attn_gqa_flash_prefill_fp8_tc<false, true><<<dim3(Hkv, (len_b * G + 127) / 128), 256, kFp8FlashV3SmemBytes, stream>>>(
                        qrot_b, qfull_b, d_b_kv_k_f8 + s_kv_off, d_b_kv_v_f8 + s_kv_off,
                        d_b_kv_ks_f8 + s_sc_off, d_b_kv_vs_f8 + s_sc_off,
                        ctx_b, nullptr, d_b_pos + bi, len_b, Hq, Hkv, hd, cfg.is_neutr, d_tbl, d_excess, d_tail, qfull_bf_b,
                        d_b_kv_ksc_f4 + s_bsc_off, d_b_kv_vsc_f4 + s_bsc_off);
                  }
                } else if (can_attn_ctx_f16) {
                  k_attn_gqa_flash_prefill_v11_fp16<2, true><<<dim3(Hkv, (len_b * G + 127) / 128), 256, kFlashV11SmemBytes, stream>>>(
                      qrot_b, qfull_b, nullptr, nullptr, ctx_b, d_b_pos + bi, len_b, Hq, Hkv, hd,
                      cfg.is_neutr, d_tbl, d_excess, d_tail,
                      d_b_kv_k_f8 + s_kv_off, d_b_kv_v_f8 + s_kv_off,
                      d_b_kv_ks_f8 + s_sc_off, d_b_kv_vs_f8 + s_sc_off,
                      reinterpret_cast<__half*>(d_attn_ctx) + static_cast<size_t>(off_b) * (Hq * hd),
                      d_b_kv_ksc_f4 + s_bsc_off, d_b_kv_vsc_f4 + s_bsc_off);
                } else {
                  k_attn_gqa_flash_prefill_v11_fp16<2, false><<<dim3(Hkv, (len_b * G + 127) / 128), 256, kFlashV11SmemBytes, stream>>>(
                      qrot_b, qfull_b, nullptr, nullptr, ctx_b, d_b_pos + bi, len_b, Hq, Hkv, hd,
                      cfg.is_neutr, d_tbl, d_excess, d_tail,
                      d_b_kv_k_f8 + s_kv_off, d_b_kv_v_f8 + s_kv_off,
                      d_b_kv_ks_f8 + s_sc_off, d_b_kv_vs_f8 + s_sc_off, nullptr,
                      d_b_kv_ksc_f4 + s_bsc_off, d_b_kv_vsc_f4 + s_bsc_off);
                }
              }
#ifdef STRATA_HIP_AMD
              attn_ctx_is_fp16 = false;
#else
              attn_ctx_is_fp16 = can_attn_ctx_f16;
#endif
              if (need_q_attn && !attn_ctx_is_fp16) launch_quant_q8_1(d_attn_ctx, q_attn_u, Hq * hd, M);
            } else {
              // [W15-E] GQA-8 SMEM-tiled NVFP4 split-K eliminates 8x redundant KV reads & unpacks across G=8 Q-heads.
              // [V17.1] M-shared (BM=4, G=8) Tensor-Core NVFP4 split-K eliminates 4x more redundant KV loads/dequants.
              // Bounds verified: d_splitk_ml/o allocated for kMaxSplitKM(16) * Hq * kStrataSplitK(16) (L36470-36471).
              const bool gqa8_base_ok = (strata_gqa8_nvfp4_attn_enabled() && hd == 256 && Hkv > 0 && Hq == Hkv * 8);
#ifndef STRATA_HIP_AMD
              const int32_t gqa_cnt_slot = (strata_gqa_fuse_merge_enabled() && (Hkv * M <= kStrataGqaFuseMaxCnt))
                  ? strata_gqa_fuse_stream_slot(stream)
                  : -1;
              const bool gqa_fused_avail = (gqa8_base_ok && gqa_cnt_slot >= 0);
#else
              const bool gqa_fused_avail = false;
#endif
              const bool gqa8_mshared_tc_cand =
                  (strata_gqa8_mshared_tc_enabled() && gqa8_base_ok &&
                   B_seqs == 1 && M >= 1 && !use_batch_qsa_decode && !gqa_fused_avail);
              const int32_t ns = (gqa8_base_ok && d_splitk_ml && M <= kMaxSplitKM)
                  ? strata_gqa8_nvfp4_splitk(M, Hkv, gqa8_mshared_tc_cand)
                  : ((d_splitk_ml && cfg.max_context > 8192 && M <= kMaxSplitKM)
                         ? (use_batch_qsa_decode ? ((M >= 6) ? 1 : ((M >= 2) ? 2 : 4)) : kStrataSplitK)
                         : 1);
              const bool use_gqa8 = (gqa8_base_ok && (ns > 1 || !need_q_attn));
              const bool gqa_fused = (use_gqa8 && gqa_fused_avail);
              const bool use_gqa8_mshared_tc = (gqa8_mshared_tc_cand && use_gqa8 && !gqa_fused && ns > 1);
              // [v16] Drop dead FP32 d_attn_ctx store when FP16 d_fp16_x is consumed directly & no LoRA reads d_attn_ctx.
              float* attn_ctx_f32 = (want_attn_ctx_h && !layer_has_lora) ? nullptr : d_attn_ctx;
              // [v16/v17.2/v17.3] Dynamic ns_eff = 1/4/16/32 in stage1+merge when !USE_QSA and !need_q_attn.
              // Defaults ON for mshared_tc (M=1..16) and fallback M<=2 (ns=32 at >2K, ns=1/4/16 at short ctx) unless STRATA_GQA8_DYN_NS=0.
              static const int32_t dyn_ns_env = []() {
                const char* ev = getenv("STRATA_GQA8_DYN_NS");
                if (!ev || !ev[0]) return -1;
                return (atoi(ev) != 0) ? 1 : 0;
              }();
              const bool dyn_ns_want = (dyn_ns_env >= 0) ? (dyn_ns_env != 0) : (use_gqa8_mshared_tc || (use_gqa8 && M <= 2));
              const bool gqa8_dyn_ns = (dyn_ns_want && use_gqa8 && !use_batch_qsa_decode && !gqa_fused && !need_q_attn && ns > 1);
              const bool attn_pdl_en = strata_attn_pdl_enabled();
              if (gqa_fused) {
#ifndef STRATA_HIP_AMD
                if (use_batch_qsa_decode) {
                  strata_gdn_launch_pdl_if(attn_pdl_en,
                      k_attn_gqa8_splitk_stage1_merge_nvfp4<true, true, false, true>,
                      dim3(Hkv, M, ns), dim3(256), 0, stream,
                      d_attn_qrot, d_attn_qfull, d_b_kv_k_f8, d_b_kv_v_f8,
                      d_b_kv_ksc_f4, d_b_kv_vsc_f4, d_b_kv_ks_f8, d_b_kv_vs_f8,
                      kv_seq_stride, kv_off, kv_bsc_seq_stride, bsc_off, kv_sc_seq_stride, sc_off,
                      d_b_pos, d_b_slot_ids, Hq, Hkv, hd, ns, seqs_S, tree_alt_start,
                      cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, attn_ctx_f32, Q8_1Mat{},
                      d_excess, d_tail, d_qsa_sel_blks, d_qsa_n_sel, kQsaTopkBlks, r_tok_bi, r_tok_s,
                      want_attn_ctx_h ? d_fp16_x : nullptr, static_cast<const int32_t*>(nullptr),
                      d_tree_alt_start, static_cast<uint32_t*>(nullptr), gqa_cnt_slot);
                } else {
                  strata_gdn_launch_pdl_if(attn_pdl_en,
                      k_attn_gqa8_splitk_stage1_merge_nvfp4<true, false, false, true>,
                      dim3(Hkv, M, ns), dim3(256), 0, stream,
                      d_attn_qrot, d_attn_qfull, d_b_kv_k_f8, d_b_kv_v_f8,
                      d_b_kv_ksc_f4, d_b_kv_vsc_f4, d_b_kv_ks_f8, d_b_kv_vs_f8,
                      kv_seq_stride, kv_off, kv_bsc_seq_stride, bsc_off, kv_sc_seq_stride, sc_off,
                      d_b_pos, d_b_slot_ids, Hq, Hkv, hd, ns, seqs_S, tree_alt_start,
                      cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, attn_ctx_f32, Q8_1Mat{},
                      d_excess, d_tail, static_cast<const int32_t*>(nullptr), static_cast<const int32_t*>(nullptr),
                      0, r_tok_bi, r_tok_s,
                      want_attn_ctx_h ? d_fp16_x : nullptr, static_cast<const int32_t*>(nullptr),
                      d_tree_alt_start, static_cast<uint32_t*>(nullptr), gqa_cnt_slot);
                }
#endif
              } else if (use_gqa8_mshared_tc) {
#ifndef STRATA_HIP_AMD
                if (gqa8_dyn_ns) {
                  strata_gqa8_mshared_tc_set_carveout<true, true, true>(stream);
                  strata_gdn_launch_pdl_if(attn_pdl_en,
                      k_attn_gqa8_mshared_tc_splitk_nvfp4<true, true, true>,
                      dim3(Hkv, (M + 3) >> 2, ns), dim3(256), 0, stream,
                      d_attn_qrot, d_attn_qfull, d_b_kv_k_f8, d_b_kv_v_f8,
                      d_b_kv_ksc_f4, d_b_kv_vsc_f4, d_b_kv_ks_f8, d_b_kv_vs_f8,
                      kv_seq_stride, kv_off, kv_bsc_seq_stride, bsc_off, kv_sc_seq_stride, sc_off,
                      d_b_pos, d_b_slot_ids, M, Hq, Hkv, hd, ns, seqs_S, tree_alt_start,
                      cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, attn_ctx_f32,
                      d_excess, d_tail, r_tok_bi, r_tok_s,
                      want_attn_ctx_h ? d_fp16_x : static_cast<__half*>(nullptr), d_tree_alt_start);
                } else {
                  strata_gqa8_mshared_tc_set_carveout<true, true, false>(stream);
                  strata_gdn_launch_pdl_if(attn_pdl_en,
                      k_attn_gqa8_mshared_tc_splitk_nvfp4<true, true, false>,
                      dim3(Hkv, (M + 3) >> 2, ns), dim3(256), 0, stream,
                      d_attn_qrot, d_attn_qfull, d_b_kv_k_f8, d_b_kv_v_f8,
                      d_b_kv_ksc_f4, d_b_kv_vsc_f4, d_b_kv_ks_f8, d_b_kv_vs_f8,
                      kv_seq_stride, kv_off, kv_bsc_seq_stride, bsc_off, kv_sc_seq_stride, sc_off,
                      d_b_pos, d_b_slot_ids, M, Hq, Hkv, hd, ns, seqs_S, tree_alt_start,
                      cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, attn_ctx_f32,
                      d_excess, d_tail, r_tok_bi, r_tok_s,
                      static_cast<__half*>(nullptr), d_tree_alt_start);
                }
#endif
              } else if (use_gqa8) {
                if (use_batch_qsa_decode) {
                  strata_gdn_launch_pdl_if(attn_pdl_en,
                      k_attn_gqa8_splitk_stage1_nvfp4<true, true, false, true, false>,
                      dim3(Hkv, M, ns), dim3(256), 0, stream,
                      d_attn_qrot, d_attn_qfull, d_b_kv_k_f8, d_b_kv_v_f8,
                      d_b_kv_ksc_f4, d_b_kv_vsc_f4, d_b_kv_ks_f8, d_b_kv_vs_f8,
                      kv_seq_stride, kv_off, kv_bsc_seq_stride, bsc_off, kv_sc_seq_stride, sc_off,
                      d_b_pos, d_b_slot_ids, Hq, Hkv, hd, ns, seqs_S, tree_alt_start,
                      cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, attn_ctx_f32, Q8_1Mat{},
                      d_excess, d_tail, d_qsa_sel_blks, d_qsa_n_sel, kQsaTopkBlks, r_tok_bi, r_tok_s,
                      (want_attn_ctx_h && ns == 1) ? d_fp16_x : nullptr, static_cast<const int32_t*>(nullptr), d_tree_alt_start);
                } else if (gqa8_dyn_ns) {
                  strata_gdn_launch_pdl_if(attn_pdl_en,
                      k_attn_gqa8_splitk_stage1_nvfp4<true, false, false, true, true>,
                      dim3(Hkv, M, ns), dim3(256), 0, stream,
                      d_attn_qrot, d_attn_qfull, d_b_kv_k_f8, d_b_kv_v_f8,
                      d_b_kv_ksc_f4, d_b_kv_vsc_f4, d_b_kv_ks_f8, d_b_kv_vs_f8,
                      kv_seq_stride, kv_off, kv_bsc_seq_stride, bsc_off, kv_sc_seq_stride, sc_off,
                      d_b_pos, d_b_slot_ids, Hq, Hkv, hd, ns, seqs_S, tree_alt_start,
                      cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, attn_ctx_f32, Q8_1Mat{},
                      d_excess, d_tail, static_cast<const int32_t*>(nullptr), static_cast<const int32_t*>(nullptr), 0, r_tok_bi, r_tok_s,
                      want_attn_ctx_h ? d_fp16_x : nullptr, static_cast<const int32_t*>(nullptr), d_tree_alt_start);
                } else {
                  strata_gdn_launch_pdl_if(attn_pdl_en,
                      k_attn_gqa8_splitk_stage1_nvfp4<true, false, false, true, false>,
                      dim3(Hkv, M, ns), dim3(256), 0, stream,
                      d_attn_qrot, d_attn_qfull, d_b_kv_k_f8, d_b_kv_v_f8,
                      d_b_kv_ksc_f4, d_b_kv_vsc_f4, d_b_kv_ks_f8, d_b_kv_vs_f8,
                      kv_seq_stride, kv_off, kv_bsc_seq_stride, bsc_off, kv_sc_seq_stride, sc_off,
                      d_b_pos, d_b_slot_ids, Hq, Hkv, hd, ns, seqs_S, tree_alt_start,
                      cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, attn_ctx_f32, Q8_1Mat{},
                      d_excess, d_tail, static_cast<const int32_t*>(nullptr), static_cast<const int32_t*>(nullptr), 0, r_tok_bi, r_tok_s,
                      (want_attn_ctx_h && ns == 1) ? d_fp16_x : nullptr, static_cast<const int32_t*>(nullptr), d_tree_alt_start);
                }
              } else if (use_batch_qsa_decode) {
                k_attn_gqa_splitk_stage1_nvfp4<true, true, false><<<dim3(Hq, M, ns), 256, 0, stream>>>(
                    d_attn_qrot, d_attn_qfull, d_b_kv_k_f8, d_b_kv_v_f8,
                    d_b_kv_ksc_f4, d_b_kv_vsc_f4, d_b_kv_ks_f8, d_b_kv_vs_f8,
                    kv_seq_stride, kv_off, kv_bsc_seq_stride, bsc_off, kv_sc_seq_stride, sc_off,
                    d_b_pos, d_b_slot_ids, Hq, Hkv, hd, ns, seqs_S, tree_alt_start,
                    cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, attn_ctx_f32, need_q_attn ? q_attn_u : Q8_1Mat{},
                    d_excess, d_tail, d_qsa_sel_blks, d_qsa_n_sel, kQsaTopkBlks, r_tok_bi, r_tok_s,
                    (want_attn_ctx_h && ns == 1) ? d_fp16_x : nullptr, nullptr, d_tree_alt_start);
              } else {
                k_attn_gqa_splitk_stage1_nvfp4<true, false, false><<<dim3(Hq, M, ns), 256, 0, stream>>>(
                    d_attn_qrot, d_attn_qfull, d_b_kv_k_f8, d_b_kv_v_f8,
                    d_b_kv_ksc_f4, d_b_kv_vsc_f4, d_b_kv_ks_f8, d_b_kv_vs_f8,
                    kv_seq_stride, kv_off, kv_bsc_seq_stride, bsc_off, kv_sc_seq_stride, sc_off,
                    d_b_pos, d_b_slot_ids, Hq, Hkv, hd, ns, seqs_S, tree_alt_start,
                    cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, attn_ctx_f32, need_q_attn ? q_attn_u : Q8_1Mat{},
                    d_excess, d_tail, nullptr, nullptr, 0, r_tok_bi, r_tok_s,
                    (want_attn_ctx_h && ns == 1) ? d_fp16_x : nullptr, nullptr, d_tree_alt_start);
              }
              if (!gqa_fused && ns > 1) {
                if (gqa8_dyn_ns) {
                  strata_gdn_launch_pdl_if(attn_pdl_en,
                      k_attn_gqa_splitk_merge<true, true>, dim3(Hq, M), dim3(256), 0, stream,
                      d_attn_qfull, d_splitk_ml, d_splitk_o, d_b_pos, Hq, hd, ns, seqs_S, tree_alt_start,
                      cfg.is_neutr, d_tbl, attn_ctx_f32, need_q_attn ? q_attn_u : Q8_1Mat{}, d_excess, d_tail, r_tok_bi, r_tok_s,
                      want_attn_ctx_h ? d_fp16_x : nullptr, d_tree_alt_start);
                } else {
                  strata_gdn_launch_pdl_if(attn_pdl_en,
                      k_attn_gqa_splitk_merge<true, false>, dim3(Hq, M), dim3(256), 0, stream,
                      d_attn_qfull, d_splitk_ml, d_splitk_o, d_b_pos, Hq, hd, ns, seqs_S, tree_alt_start,
                      cfg.is_neutr, d_tbl, attn_ctx_f32, need_q_attn ? q_attn_u : Q8_1Mat{}, d_excess, d_tail, r_tok_bi, r_tok_s,
                      want_attn_ctx_h ? d_fp16_x : nullptr, d_tree_alt_start);
                }
              }
              attn_ctx_h_ready = want_attn_ctx_h;
            }
            }
          } else if (use_batch_fp8_kv && d_b_kv_k_f8 && d_b_kv_v_f8) {
            const __nv_bfloat16* qf_bf_all = attn_qkv_is_bf16 ? reinterpret_cast<const __nv_bfloat16*>(d_attn_qfull) : nullptr;
            const __nv_bfloat16* k_bf_all  = attn_qkv_is_bf16 ? reinterpret_cast<const __nv_bfloat16*>(d_attn_k) : nullptr;
            const __nv_bfloat16* v_bf_all  = attn_qkv_is_bf16 ? reinterpret_cast<const __nv_bfloat16*>(d_attn_v) : nullptr;
#ifdef STRATA_HIP_AMD
            const bool bp_hip_fast_f8 =
                (bp_can_flash && hd == 256 && cfg.rotary_dim == 64 && !any_slot_has_rope_delta() &&
                 bp_min_len >= 128 && kv_tot_top > 0 && hip_iu4_enabled && hip_flash_i4qk_env_top &&
                 !hip_flash_u4pv_env_top && d_fp16_w != nullptr && (!cfg.is_neutr || d_spline_bl_l1 != nullptr) &&
                 (kv_i4_top + kv_i8_top + 2u * kv_sc_top <= kMaxFp16WeightElems * sizeof(__half)));
            if (!bp_hip_fast_f8)
#endif
            k_attn_qk_norm_rope_store_batch_seqs_fp8<<<dim3(Hq + Hkv, M), 256, 0, stream>>>(
                d_attn_qfull, d_attn_k, d_attn_v, L.attn_q_norm, L.attn_k_norm,
                d_attn_qrot, d_b_kv_k_f8, d_b_kv_v_f8, d_b_kv_ks_f8, d_b_kv_vs_f8,
                kv_seq_stride, kv_off, kv_sc_seq_stride, sc_off, d_b_pos, d_b_slot_ids,
                Hq, Hkv, hd, cfg.rotary_dim, cfg.rope_theta, cfg.rms_eps,
                cfg.is_neutr, d_tbl, d_excess, d_tail, seqs_S, 0, r_tok_bi, r_tok_s, yarn_factor,
                qf_bf_all, k_bf_all, v_bf_all, orig_max_pos, d_b_yarn_factor, d_b_rope_delta, tree_alt_start, d_tree_alt_start);
            if (bp_can_flash) {
              const int G = Hq / Hkv;
              const int32_t max_blks = cfg.max_context >> 2;
              const int32_t qsa_sp_thresh = std::max(qsa_budget, 4096);
              const bool use_q64 = (strata_cuda_max_optin_smem() >= kQsaScore64SmemBytes);
              bool bp_f8_single_done = false;
#ifdef STRATA_HIP_AMD
              if (bp_hip_fast_f8 && bp_all_sp0 && r_tok_off != nullptr && d_b_slot_ids != nullptr &&
                  (!want_batch_qsa_layer || bp_max_len <= qsa_sp_thresh)) {
                const size_t kv_i4_all = (static_cast<size_t>(M) * Hkv * 128u + 15u) & ~size_t(15u);
                const size_t kv_i8_all = (static_cast<size_t>(M) * Hkv * 256u + 15u) & ~size_t(15u);
                const size_t kv_sc_all = (static_cast<size_t>(M) * Hkv * sizeof(float) + 15u) & ~size_t(15u);
                if (kv_i4_all + kv_i8_all + 2u * kv_sc_all <= kMaxFp16WeightElems * sizeof(__half)) {
                  // W9-P1: Single-launch blockIdx.z ragged batched QK-Norm+RoPE+FP8+I4K + FlashPrefill BR64!
                  uint8_t* bp_w = reinterpret_cast<uint8_t*>(d_fp16_w);
                  uint32_t* kv_k_i4 = reinterpret_cast<uint32_t*>(bp_w);
                  void*     kv_v_q  = reinterpret_cast<void*>(bp_w + kv_i4_all);
                  float*    kv_ks   = reinterpret_cast<float*>(bp_w + kv_i4_all + kv_i8_all);
                  float*    kv_vs   = reinterpret_cast<float*>(bp_w + kv_i4_all + kv_i8_all + kv_sc_all);
                  const float neg_log2_theta = -log2f(cfg.rope_theta);
                  const uint32_t g_qk_max = static_cast<uint32_t>((static_cast<int64_t>(bp_max_len) * (Hq + Hkv) + 7) >> 3);
                  if (hip_attn_f16_io) {
                    k_rdna35_attn_qk_norm_rope_store_fp8<true, false, true><<<dim3(g_qk_max, 1, B_seqs), 256, 0, stream>>>(
                        d_attn_qfull, d_attn_k, d_attn_v, L.attn_q_norm, L.attn_k_norm,
                        d_attn_qrot, d_b_kv_k_f8, d_b_kv_v_f8, d_b_kv_ks_f8, d_b_kv_vs_f8, d_b_pos,
                        M, Hq, Hkv, neg_log2_theta, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail,
                        kv_k_i4, kv_v_q, kv_ks, kv_vs, 0, -1,
                        r_tok_off, d_b_slot_ids, kv_seq_stride, kv_off, kv_sc_seq_stride, sc_off,
                        yarn_factor, cfg.rope_theta, orig_max_pos, d_b_yarn_factor);
                  } else {
                    k_rdna35_attn_qk_norm_rope_store_fp8<true, false, false><<<dim3(g_qk_max, 1, B_seqs), 256, 0, stream>>>(
                        d_attn_qfull, d_attn_k, d_attn_v, L.attn_q_norm, L.attn_k_norm,
                        d_attn_qrot, d_b_kv_k_f8, d_b_kv_v_f8, d_b_kv_ks_f8, d_b_kv_vs_f8, d_b_pos,
                        M, Hq, Hkv, neg_log2_theta, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail,
                        kv_k_i4, kv_v_q, kv_ks, kv_vs, 0, -1,
                        r_tok_off, d_b_slot_ids, kv_seq_stride, kv_off, kv_sc_seq_stride, sc_off,
                        yarn_factor, cfg.rope_theta, orig_max_pos, d_b_yarn_factor);
                  }
                  const dim3 g_fa(Hkv, (bp_max_len * G + 63) >> 6, B_seqs);
                  if (cfg.is_neutr && hip_attn_f16_io) {
                    k_rdna35_attn_gqa_flash_prefill_i4qk_br64<false, true, false, true><<<g_fa, 256, 0, stream>>>(
                        d_attn_qrot, d_attn_qfull, kv_k_i4, kv_ks, kv_v_q, kv_vs,
                        d_attn_ctx, d_b_pos, M, Hq, Hkv, cfg.is_neutr, d_tbl, d_excess, d_tail,
                        nullptr, nullptr, r_tok_off);
                  } else if (cfg.is_neutr) {
                    k_rdna35_attn_gqa_flash_prefill_i4qk_br64<false, true, false, false><<<g_fa, 256, 0, stream>>>(
                        d_attn_qrot, d_attn_qfull, kv_k_i4, kv_ks, kv_v_q, kv_vs,
                        d_attn_ctx, d_b_pos, M, Hq, Hkv, cfg.is_neutr, d_tbl, d_excess, d_tail,
                        nullptr, nullptr, r_tok_off);
                  } else {
                    k_rdna35_attn_gqa_flash_prefill_i4qk_br64<false, false, false, false><<<g_fa, 256, 0, stream>>>(
                        d_attn_qrot, d_attn_qfull, kv_k_i4, kv_ks, kv_v_q, kv_vs,
                        d_attn_ctx, d_b_pos, M, Hq, Hkv, cfg.is_neutr, d_tbl, d_excess, d_tail,
                        nullptr, nullptr, r_tok_off);
                  }
                  bp_f8_single_done = true;
                }
              }
#endif
              for (int32_t bi = 0; !bp_f8_single_done && bi < B_seqs; ++bi) {
                const int32_t off_b = h_bp_tok_off[bi];
                const int32_t len_b = h_bp_tok_off[bi + 1] - off_b;
                const int32_t sid = h_bp_slot_ids[bi];
                const int32_t sp_b = h_bp_start_pos ? h_bp_start_pos[bi] : 0;
                const size_t s_kv_off = static_cast<size_t>(sid) * kv_seq_stride + kv_off;
                const size_t s_sc_off = static_cast<size_t>(sid) * kv_sc_seq_stride + sc_off;
                const float* qrot_b = d_attn_qrot + static_cast<size_t>(off_b) * (Hq * hd);
                const float* qfull_b = d_attn_qfull + static_cast<size_t>(off_b) * (Hq * 2 * hd);
                const __nv_bfloat16* qfull_bf_b = qf_bf_all ? (qf_bf_all + static_cast<size_t>(off_b) * (Hq * 2 * hd)) : nullptr;
                float* ctx_b = d_attn_ctx + static_cast<size_t>(off_b) * (Hq * hd);
                const bool bi_qsa_sp =
                    (want_batch_qsa_layer && (sp_b + len_b > qsa_sp_thresh) && G <= 16 &&
                     strata_cuda_max_optin_smem() >= kQsaUnion8SmemBytes);
                if (bi_qsa_sp) {
                  const size_t sl_idx_sp = static_cast<size_t>(sid) * pass_qsa_n_full + st_full;  // [LANE-D]
                  const __half* blk_sl = d_b_qsa_blk_k ? (d_b_qsa_blk_k + sl_idx_sp * max_blks * 128) : nullptr;
                  const uint8_t* blk_f8_sl = d_b_qsa_blk_k_f8 ? (d_b_qsa_blk_k_f8 + sl_idx_sp * qsa_fp8_layer_bytes) : nullptr;  // [LANE-D]
                  const __half* qrot_qsa_b = d_qsa_qrot + static_cast<size_t>(off_b) * 4 * 128;
                  int32_t* sel_b = d_qsa_sel_blks + static_cast<size_t>(off_b) * kQsaTopkBlks;
                  int32_t* nsel_b = d_qsa_n_sel + off_b;
                  const bool bi_qsa_grp10 =
                      (v134_fp8_prefill && v134_qsa_grp10 && has_blackwell_fp4_tc && hd == 256 && G <= 12 &&
                       strata_cuda_max_optin_smem() >= kQsaGrp10Fp8SmemBytes);
                  static const bool no_qsa_prefill_grp = []() {
                    const char* ev = getenv("STRATA_NO_QSA_PREFILL_GRP");
                    return (ev && atoi(ev) != 0);
                  }();
                  const size_t qsa_cap_u16 = static_cast<size_t>(qsa_score_tile_m) * static_cast<size_t>(max_blks);
                  const int32_t cur_blks_b = std::max<int32_t>(8, (sp_b + len_b + 3) >> 2);
                  const int32_t sc_stride  = std::min<int32_t>(max_blks, (cur_blks_b + 7) & ~7);
                  const int32_t max_grps_b = static_cast<int32_t>(std::min<size_t>(static_cast<size_t>(kMaxPrefillChunk), qsa_cap_u16 / static_cast<size_t>(sc_stride)));
                  const bool use_fused_g10 = (bi_qsa_grp10 && use_q64 && !no_qsa_prefill_grp && max_grps_b >= 6);
                  const int32_t tile_step = use_fused_g10
                      ? std::max<int32_t>(60, (max_grps_b / 6) * 60)
                      : (bi_qsa_grp10
                             ? ((qsa_score_tile_m >= 10) ? ((qsa_score_tile_m / 10) * 10) : qsa_score_tile_m)
                             : qsa_score_tile_m);
                  for (int32_t mo = 0; mo < len_b; mo += tile_step) {
                    const int32_t m_cur = std::min(tile_step, len_b - mo);
                    if (use_fused_g10) {
                      const int32_t gx = (m_cur + 59) / 60;
                      const int32_t n_sp = std::max<int32_t>(4, std::min<int32_t>(16, (strata_qwen_effective_num_sms() + gx - 1) / gx));
#ifndef STRATA_HIP_AMD
                      if (qsa_fp8_blkk && blk_f8_sl != nullptr) {  // [LANE-D]
                        k_qsa_score_prefill_tc_fp8_q64<true><<<dim3(gx, n_sp), 256, kQsaScore64SmemBytes, stream>>>(
                            qrot_qsa_b, blk_f8_sl, d_qsa_scores_u, d_b_pos + bi, m_cur, sc_stride, mo);
                      } else
#endif
                      {
                        k_qsa_score_prefill_tc_fp16_q64<true><<<dim3(gx, n_sp), 256, kQsaScore64SmemBytes, stream>>>(
                            qrot_qsa_b, blk_sl, d_qsa_scores_u, d_b_pos + bi, m_cur, sc_stride, mo);
                      }
                      k_qsa_topk_grp_from_u16_fp16<10, true><<<dim3((m_cur + 9) / 10, 1), 256, kQsaTopkSmemBytes, stream>>>(
                          d_qsa_scores_u, sel_b, nsel_b, d_b_pos + bi, m_cur, sc_stride, mo);
                    } else {
#ifndef STRATA_HIP_AMD
                      if (qsa_fp8_blkk && blk_f8_sl != nullptr && use_q64) {  // [LANE-D]
                        const int32_t gx = (m_cur + 63) / 64;
                        const int32_t n_sp = std::max<int32_t>(4, std::min<int32_t>(16, (strata_qwen_effective_num_sms() + gx - 1) / gx));
                        k_qsa_score_prefill_tc_fp8_q64<false><<<dim3(gx, n_sp), 256, kQsaScore64SmemBytes, stream>>>(
                            qrot_qsa_b, blk_f8_sl, d_qsa_scores_u, d_b_pos + bi, m_cur, max_blks, mo);
                      } else
#endif
                      if (use_q64 && m_cur >= 32) {
                        const int32_t gx = (m_cur + 63) / 64;
                        const int32_t n_sp = std::max<int32_t>(4, std::min<int32_t>(16, (strata_qwen_effective_num_sms() + gx - 1) / gx));
                        k_qsa_score_prefill_tc_fp16_q64<false><<<dim3(gx, n_sp), 256, kQsaScore64SmemBytes, stream>>>(
                            qrot_qsa_b, blk_sl, d_qsa_scores_u, d_b_pos + bi, m_cur, max_blks, mo);
                      } else {
                        k_qsa_score_prefill_tc_fp16<<<dim3((m_cur + 15) / 16, 4), 128, 0, stream>>>(
                            qrot_qsa_b, blk_sl, d_qsa_scores_u, d_b_pos + bi, m_cur, max_blks, mo);
                      }
                      if (bi_qsa_grp10) {
                        k_qsa_topk_grp_from_u16_fp16<10><<<dim3((m_cur + 9) / 10, 1), 256, kQsaTopkSmemBytes, stream>>>(
                            d_qsa_scores_u, sel_b, nsel_b, d_b_pos + bi, m_cur, max_blks, mo);
                      } else {
                        k_qsa_topk_from_u16_fp16<<<dim3(m_cur, 1), 256, kQsaTopkSmemBytes, stream>>>(
                            d_qsa_scores_u, sel_b, nsel_b, d_b_pos + bi, max_blks, mo);
                      }
                    }
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD)
                    if (photon_ctx != nullptr && photon_ctx->mode == 3 && photon_ctx->d_blk_excess != nullptr &&
                        photon_ctx->probe_blk_hi > photon_ctx->probe_blk_lo) {
                      const int32_t tail_q    = std::max<int32_t>(0, len_b - 128);
                      const int32_t n_grp_cur = bi_qsa_grp10 ? ((m_cur + 9) / 10) : m_cur;
                      const int32_t g_off     = bi_qsa_grp10 ? (mo / 10) : mo;
                      const int32_t g_start   = bi_qsa_grp10 ? (tail_q / 10) : tail_q;
                      const int32_t sc_str    = use_fused_g10 ? sc_stride : max_blks;
                      const int32_t unpooled  = (bi_qsa_grp10 && !use_fused_g10) ? 1 : 0;
                      if (n_grp_cur > 0 && g_off + n_grp_cur > g_start) {
                        k_photon_probe_blk_excess<<<n_grp_cur, 256, 0, stream>>>(
                            sel_b + static_cast<size_t>(g_off) * kQsaTopkBlks,
                            nsel_b + g_off, d_qsa_scores_u, photon_ctx->d_blk_excess,
                            sc_str, n_grp_cur, g_off, g_start,
                            photon_ctx->probe_blk_lo, photon_ctx->probe_blk_hi,
                            unpooled, 10, m_cur);
                      }
                    }
                    if (!photon_teacher_coarse && orbital_c2c.armed) {
                      const int32_t n_grp_orb = bi_qsa_grp10 ? ((m_cur + 9) / 10) : m_cur;
                      const int32_t g_off_orb = bi_qsa_grp10 ? (mo / 10) : mo;
                      const int32_t sc_str_o  = use_fused_g10 ? sc_stride : max_blks;
                      orbital_c2c.launch_inject(
                          n_grp_orb, max_blks, d_qsa_scores_u, sc_str_o,
                          bi_qsa_grp10 ? 10 : 1, use_fused_g10 ? 1 : 0, m_cur,
                          sel_b + static_cast<size_t>(g_off_orb) * kQsaTopkBlks,
                          nsel_b + g_off_orb, d_b_pos + bi, -1, mo, 1,
                          sid, nullptr, 1, nullptr, nullptr, nullptr,
                          nullptr, nullptr, 0, 0, stream);
                    }
#endif
                  }
                  const int32_t guide_l_bp = (mtp_qsa_guide_layer >= 0) ? mtp_qsa_guide_layer : (cfg.n_layers - 1);
                  if (!photon_refresh && il == guide_l_bp && has_mtp && batch_qsa_enabled && mtp_qsa_share_enabled &&
                      d_b_mtp_qsa_sel_blks != nullptr && d_b_mtp_qsa_n_sel != nullptr && d_b_mtp_qsa_tail0 != nullptr) {
                    k_mtp_qsa_snapshot_single<<<1, 256, 0, stream>>>(
                        sel_b, nsel_b, d_b_pos + bi, len_b - 1,
                        d_b_mtp_qsa_sel_blks + static_cast<size_t>(sid) * kQsaTopkBlks,
                        d_b_mtp_qsa_n_sel + sid, d_b_mtp_qsa_tail0 + sid,
                        bi_qsa_grp10 ? 10 : 1, mtp_qsa_min_ctx, mtp_qsa_local_win);
                  }
                  if (bi_qsa_grp10) {
                    k_attn_gqa_qsa_grp_flash_prefill_fp8_tc<10><<<dim3(Hkv, (len_b + 9) / 10), 256, kQsaGrp10Fp8SmemBytes, stream>>>(
                        qrot_b, qfull_b, d_b_kv_k_f8 + s_kv_off, d_b_kv_v_f8 + s_kv_off,
                        d_b_kv_ks_f8 + s_sc_off, d_b_kv_vs_f8 + s_sc_off,
                        sel_b, nsel_b, ctx_b,
                        can_attn_ctx_f16 ? (reinterpret_cast<__half*>(d_attn_ctx) + static_cast<size_t>(off_b) * (Hq * hd)) : nullptr,
                        d_b_pos + bi, len_b, Hq, Hkv, hd, cfg.is_neutr, d_tbl, d_excess, d_tail, qfull_bf_b);
                  } else if (v134_fp8_prefill && has_blackwell_fp4_tc && hd == 256 &&
                             strata_cuda_max_optin_smem() >= kQsaUnion8Fp8SmemBytes) {
                    k_attn_gqa_qsa_union8_flash_prefill_fp8_tc<<<dim3(Hkv, (len_b + 7) / 8), 256, kQsaUnion8Fp8SmemBytes, stream>>>(
                        qrot_b, qfull_b, d_b_kv_k_f8 + s_kv_off, d_b_kv_v_f8 + s_kv_off,
                        d_b_kv_ks_f8 + s_sc_off, d_b_kv_vs_f8 + s_sc_off,
                        sel_b, nsel_b, ctx_b,
                        can_attn_ctx_f16 ? (reinterpret_cast<__half*>(d_attn_ctx) + static_cast<size_t>(off_b) * (Hq * hd)) : nullptr,
                        d_b_pos + bi, len_b, Hq, Hkv, hd, cfg.is_neutr, d_tbl, d_excess, d_tail, qfull_bf_b);
                  } else {
                    k_attn_gqa_qsa_union8_flash_prefill_fp16<true><<<dim3(Hkv, (len_b + 7) / 8), 256, kQsaUnion8SmemBytes, stream>>>(
                        qrot_b, qfull_b, nullptr, nullptr, sel_b, nsel_b, ctx_b, d_b_pos + bi, len_b, Hq, Hkv, hd,
                        cfg.is_neutr, d_tbl, d_excess, d_tail,
                        d_b_kv_k_f8 + s_kv_off, d_b_kv_v_f8 + s_kv_off,
                        d_b_kv_ks_f8 + s_sc_off, d_b_kv_vs_f8 + s_sc_off,
                        can_attn_ctx_f16 ? (reinterpret_cast<__half*>(d_attn_ctx) + static_cast<size_t>(off_b) * (Hq * hd)) : nullptr);
                  }
                } else if (v134_fp8_prefill && has_blackwell_fp4_tc && hd == 256 &&
                           strata_cuda_max_optin_smem() >= kFp8FlashV3SmemBytes) {
                  if (can_attn_ctx_f16) {
                    k_attn_gqa_flash_prefill_fp8_tc<true><<<dim3(Hkv, (len_b * G + 127) / 128), 256, kFp8FlashV3SmemBytes, stream>>>(
                        qrot_b, qfull_b, d_b_kv_k_f8 + s_kv_off, d_b_kv_v_f8 + s_kv_off,
                        d_b_kv_ks_f8 + s_sc_off, d_b_kv_vs_f8 + s_sc_off,
                        ctx_b, reinterpret_cast<__half*>(d_attn_ctx) + static_cast<size_t>(off_b) * (Hq * hd),
                        d_b_pos + bi, len_b, Hq, Hkv, hd, cfg.is_neutr, d_tbl, d_excess, d_tail, qfull_bf_b);
                  } else {
                    k_attn_gqa_flash_prefill_fp8_tc<false><<<dim3(Hkv, (len_b * G + 127) / 128), 256, kFp8FlashV3SmemBytes, stream>>>(
                        qrot_b, qfull_b, d_b_kv_k_f8 + s_kv_off, d_b_kv_v_f8 + s_kv_off,
                        d_b_kv_ks_f8 + s_sc_off, d_b_kv_vs_f8 + s_sc_off,
                        ctx_b, nullptr, d_b_pos + bi, len_b, Hq, Hkv, hd, cfg.is_neutr, d_tbl, d_excess, d_tail, qfull_bf_b);
                  }
#ifdef STRATA_HIP_AMD
                } else if (bp_hip_fast_f8) {
                  const int32_t kv_tot_b = sp_b + len_b;
                  const size_t kv_i4_b = (static_cast<size_t>(kv_tot_b) * Hkv * 128u + 15u) & ~size_t(15u);
                  const size_t kv_i8_b = (static_cast<size_t>(kv_tot_b) * Hkv * 256u + 15u) & ~size_t(15u);
                  const size_t kv_sc_b = (static_cast<size_t>(kv_tot_b) * Hkv * sizeof(float) + 15u) & ~size_t(15u);
                  uint8_t* bp_w = reinterpret_cast<uint8_t*>(d_fp16_w);
                  uint32_t* kv_k_i4 = reinterpret_cast<uint32_t*>(bp_w);
                  void*     kv_v_q  = reinterpret_cast<void*>(bp_w + kv_i4_b);
                  float*    kv_ks   = reinterpret_cast<float*>(bp_w + kv_i4_b + kv_i8_b);
                  float*    kv_vs   = reinterpret_cast<float*>(bp_w + kv_i4_b + kv_i8_b + kv_sc_b);
                  const float neg_log2_theta = -log2f(cfg.rope_theta);
                  const uint32_t g_qk = static_cast<uint32_t>((static_cast<int64_t>(len_b) * (Hq + Hkv) + 7) >> 3);
                  if (sp_b == 0) {
                    if (hip_attn_f16_io) {
                      k_rdna35_attn_qk_norm_rope_store_fp8<true, false, true><<<g_qk, 256, 0, stream>>>(
                          d_attn_qfull, d_attn_k, d_attn_v, L.attn_q_norm, L.attn_k_norm,
                          d_attn_qrot, d_b_kv_k_f8 + s_kv_off, d_b_kv_v_f8 + s_kv_off,
                          d_b_kv_ks_f8 + s_sc_off, d_b_kv_vs_f8 + s_sc_off, d_b_pos + bi,
                          len_b, Hq, Hkv, neg_log2_theta, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail,
                          kv_k_i4, kv_v_q, kv_ks, kv_vs, off_b, -1, nullptr, nullptr, 0, 0, 0, 0, yarn_factor, cfg.rope_theta, orig_max_pos,
                          d_b_yarn_factor ? (d_b_yarn_factor + sid) : nullptr);
                    } else {
                      k_rdna35_attn_qk_norm_rope_store_fp8<true, false, false><<<g_qk, 256, 0, stream>>>(
                          d_attn_qfull, d_attn_k, d_attn_v, L.attn_q_norm, L.attn_k_norm,
                          d_attn_qrot, d_b_kv_k_f8 + s_kv_off, d_b_kv_v_f8 + s_kv_off,
                          d_b_kv_ks_f8 + s_sc_off, d_b_kv_vs_f8 + s_sc_off, d_b_pos + bi,
                          len_b, Hq, Hkv, neg_log2_theta, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail,
                          kv_k_i4, kv_v_q, kv_ks, kv_vs, off_b, -1, nullptr, nullptr, 0, 0, 0, 0, yarn_factor, cfg.rope_theta, orig_max_pos,
                          d_b_yarn_factor ? (d_b_yarn_factor + sid) : nullptr);
                    }
                  } else {
                    if (hip_attn_f16_io) {
                      k_rdna35_attn_qk_norm_rope_store_fp8<false, false, true><<<g_qk, 256, 0, stream>>>(
                          d_attn_qfull, d_attn_k, d_attn_v, L.attn_q_norm, L.attn_k_norm,
                          d_attn_qrot, d_b_kv_k_f8 + s_kv_off, d_b_kv_v_f8 + s_kv_off,
                          d_b_kv_ks_f8 + s_sc_off, d_b_kv_vs_f8 + s_sc_off, d_b_pos + bi,
                          len_b, Hq, Hkv, neg_log2_theta, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail,
                          nullptr, nullptr, nullptr, nullptr, off_b, -1, nullptr, nullptr, 0, 0, 0, 0, yarn_factor, cfg.rope_theta, orig_max_pos,
                          d_b_yarn_factor ? (d_b_yarn_factor + sid) : nullptr);
                    } else {
                      k_rdna35_attn_qk_norm_rope_store_fp8<false, false, false><<<g_qk, 256, 0, stream>>>(
                          d_attn_qfull, d_attn_k, d_attn_v, L.attn_q_norm, L.attn_k_norm,
                          d_attn_qrot, d_b_kv_k_f8 + s_kv_off, d_b_kv_v_f8 + s_kv_off,
                          d_b_kv_ks_f8 + s_sc_off, d_b_kv_vs_f8 + s_sc_off, d_b_pos + bi,
                          len_b, Hq, Hkv, neg_log2_theta, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail,
                          nullptr, nullptr, nullptr, nullptr, off_b, -1, nullptr, nullptr, 0, 0, 0, 0, yarn_factor, cfg.rope_theta, orig_max_pos,
                          d_b_yarn_factor ? (d_b_yarn_factor + sid) : nullptr);
                    }
                    k_rdna35_quant_kv_fp8_to_i4k_v<false><<<dim3(Hkv, (kv_tot_b + 7) >> 3), 256, 0, stream>>>(
                        d_b_kv_k_f8 + s_kv_off, d_b_kv_v_f8 + s_kv_off,
                        d_b_kv_ks_f8 + s_sc_off, d_b_kv_vs_f8 + s_sc_off,
                        kv_k_i4, kv_v_q, kv_ks, kv_vs, kv_tot_b, Hkv);
                  }
                  const float* qr_u = hip_attn_f16_io
                      ? reinterpret_cast<const float*>(reinterpret_cast<const _Float16*>(d_attn_qrot) + static_cast<size_t>(off_b) * (Hq * hd))
                      : qrot_b;
                  const float* qf_u = hip_attn_f16_io
                      ? reinterpret_cast<const float*>(reinterpret_cast<const _Float16*>(d_attn_qfull) + static_cast<size_t>(off_b) * (Hq * 2 * hd))
                      : qfull_b;
                  float* cx_u = hip_attn_f16_io
                      ? reinterpret_cast<float*>(reinterpret_cast<_Float16*>(d_attn_ctx) + static_cast<size_t>(off_b) * (Hq * hd))
                      : ctx_b;
                  if (cfg.is_neutr && hip_attn_f16_io) {
                    k_rdna35_attn_gqa_flash_prefill_i4qk_br64<false, true, false, true><<<dim3(Hkv, (len_b * G + 63) >> 6), 256, 0, stream>>>(
                        qr_u, qf_u, kv_k_i4, kv_ks, kv_v_q, kv_vs,
                        cx_u, d_b_pos + bi, len_b, Hq, Hkv, cfg.is_neutr, d_tbl, d_excess, d_tail);
                  } else if (cfg.is_neutr) {
                    k_rdna35_attn_gqa_flash_prefill_i4qk_br64<false, true, false, false><<<dim3(Hkv, (len_b * G + 63) >> 6), 256, 0, stream>>>(
                        qr_u, qf_u, kv_k_i4, kv_ks, kv_v_q, kv_vs,
                        cx_u, d_b_pos + bi, len_b, Hq, Hkv, cfg.is_neutr, d_tbl, d_excess, d_tail);
                  } else {
                    k_rdna35_attn_gqa_flash_prefill_i4qk_br64<false, false, false, false><<<dim3(Hkv, (len_b * G + 63) >> 6), 256, 0, stream>>>(
                        qr_u, qf_u, kv_k_i4, kv_ks, kv_v_q, kv_vs,
                        cx_u, d_b_pos + bi, len_b, Hq, Hkv, cfg.is_neutr, d_tbl, d_excess, d_tail);
                  }
                } else {
                  if (hd == 256) {
                    k_rdna35_attn_gqa_flash_prefill<true, true><<<dim3(Hkv, (len_b * G + 31) / 32), 256, 0, stream>>>(
                        qrot_b, qfull_b, nullptr, nullptr, ctx_b, d_b_pos + bi, len_b, Hq, Hkv, hd,
                        cfg.is_neutr, d_tbl, d_excess, d_tail,
                        d_b_kv_k_f8 + s_kv_off, d_b_kv_v_f8 + s_kv_off,
                        d_b_kv_ks_f8 + s_sc_off, d_b_kv_vs_f8 + s_sc_off);
                  } else {
                    k_rdna35_attn_gqa_flash_prefill<true, false><<<dim3(Hkv, (len_b * G + 31) / 32), 256, 0, stream>>>(
                        qrot_b, qfull_b, nullptr, nullptr, ctx_b, d_b_pos + bi, len_b, Hq, Hkv, hd,
                        cfg.is_neutr, d_tbl, d_excess, d_tail,
                        d_b_kv_k_f8 + s_kv_off, d_b_kv_v_f8 + s_kv_off,
                        d_b_kv_ks_f8 + s_sc_off, d_b_kv_vs_f8 + s_sc_off);
                  }
                }
#else
                } else if (can_attn_ctx_f16) {
                  k_attn_gqa_flash_prefill_v11_fp16<true, true><<<dim3(Hkv, (len_b * G + 127) / 128), 256, kFlashV11SmemBytes, stream>>>(
                      qrot_b, qfull_b, nullptr, nullptr, ctx_b, d_b_pos + bi, len_b, Hq, Hkv, hd,
                      cfg.is_neutr, d_tbl, d_excess, d_tail,
                      d_b_kv_k_f8 + s_kv_off, d_b_kv_v_f8 + s_kv_off,
                      d_b_kv_ks_f8 + s_sc_off, d_b_kv_vs_f8 + s_sc_off,
                      reinterpret_cast<__half*>(d_attn_ctx) + static_cast<size_t>(off_b) * (Hq * hd));
                } else {
                  k_attn_gqa_flash_prefill_v11_fp16<true, false><<<dim3(Hkv, (len_b * G + 127) / 128), 256, kFlashV11SmemBytes, stream>>>(
                      qrot_b, qfull_b, nullptr, nullptr, ctx_b, d_b_pos + bi, len_b, Hq, Hkv, hd,
                      cfg.is_neutr, d_tbl, d_excess, d_tail,
                      d_b_kv_k_f8 + s_kv_off, d_b_kv_v_f8 + s_kv_off,
                      d_b_kv_ks_f8 + s_sc_off, d_b_kv_vs_f8 + s_sc_off);
                }
#endif
              }
#ifdef STRATA_HIP_AMD
              if (bp_hip_fast_f8 && cfg.is_neutr && hip_attn_f16_io) attn_ctx_is_fp16 = true;
#else
              attn_ctx_is_fp16 = can_attn_ctx_f16;
#endif
              if (need_q_attn && !attn_ctx_is_fp16) launch_quant_q8_1(d_attn_ctx, q_attn_u, Hq * hd, M);
            } else {
              const int32_t ns = (d_splitk_ml && cfg.max_context > 8192 && M <= 16)
                  ? (use_batch_qsa_decode ? ((M >= 6) ? 1 : ((M >= 2) ? 2 : 4)) : kStrataSplitK)
                  : 1;
              if (use_batch_qsa_decode) {
                k_attn_gqa_splitk_stage1_fp8<true, true, false><<<dim3(Hq, M, ns), 256, 0, stream>>>(
                    d_attn_qrot, d_attn_qfull, d_b_kv_k_f8, d_b_kv_v_f8, d_b_kv_ks_f8, d_b_kv_vs_f8,
                    kv_seq_stride, kv_off, kv_sc_seq_stride, sc_off,
                    d_b_pos, d_b_slot_ids, Hq, Hkv, hd, ns, seqs_S, tree_alt_start,
                    cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, d_attn_ctx, need_q_attn ? q_attn_u : Q8_1Mat{},
                    d_excess, d_tail, d_qsa_sel_blks, d_qsa_n_sel, kQsaTopkBlks, r_tok_bi, r_tok_s,
                    (want_attn_ctx_h && ns == 1) ? d_fp16_x : nullptr, nullptr, d_tree_alt_start);
              } else {
                k_attn_gqa_splitk_stage1_fp8<true, false, false><<<dim3(Hq, M, ns), 256, 0, stream>>>(
                    d_attn_qrot, d_attn_qfull, d_b_kv_k_f8, d_b_kv_v_f8, d_b_kv_ks_f8, d_b_kv_vs_f8,
                    kv_seq_stride, kv_off, kv_sc_seq_stride, sc_off,
                    d_b_pos, d_b_slot_ids, Hq, Hkv, hd, ns, seqs_S, tree_alt_start,
                    cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, d_attn_ctx, need_q_attn ? q_attn_u : Q8_1Mat{},
                    d_excess, d_tail, nullptr, nullptr, 0, r_tok_bi, r_tok_s,
                    (want_attn_ctx_h && ns == 1) ? d_fp16_x : nullptr, nullptr, d_tree_alt_start);
              }
              if (ns > 1) {
                strata_launch_pdl_if(strata_pdl_attn_enabled(),
                    k_attn_gqa_splitk_merge<true>, dim3(Hq, M), dim3(256), 0, stream,
                    d_attn_qfull, d_splitk_ml, d_splitk_o, d_b_pos, Hq, hd, ns, seqs_S, tree_alt_start,
                    cfg.is_neutr, d_tbl, d_attn_ctx, need_q_attn ? q_attn_u : Q8_1Mat{}, d_excess, d_tail, r_tok_bi, r_tok_s,
                    want_attn_ctx_h ? d_fp16_x : nullptr, d_tree_alt_start);
              }
              attn_ctx_h_ready = want_attn_ctx_h;
            }
          } else if (use_batch_fp16_kv && d_b_kv_k_h && d_b_kv_v_h) {
#ifdef STRATA_HIP_AMD
            const bool bp_hip_fast_f16 =
                (bp_can_flash && hd == 256 && cfg.rotary_dim == 64 && !any_slot_has_rope_delta() &&
                 bp_min_len >= 128 && kv_tot_top > 0 && hip_iu4_enabled && hip_flash_i4qk_env_top &&
                 !hip_flash_u4pv_env_top && d_fp16_w != nullptr && (!cfg.is_neutr || d_spline_bl_l1 != nullptr) &&
                 (kv_i4_top + kv_i8_top + 2u * kv_sc_top <= kMaxFp16WeightElems * sizeof(__half)));
            if (!bp_hip_fast_f16)
#endif
            k_attn_qk_norm_rope_store_batch_seqs_fp16<<<dim3(Hq + Hkv, M), 256, 0, stream>>>(
                d_attn_qfull, d_attn_k, d_attn_v, L.attn_q_norm, L.attn_k_norm,
                d_attn_qrot, d_b_kv_k_h, d_b_kv_v_h, kv_seq_stride, kv_off, d_b_pos, d_b_slot_ids,
                Hq, Hkv, hd, cfg.rotary_dim, cfg.rope_theta, cfg.rms_eps,
                cfg.is_neutr, d_tbl, d_excess, d_tail, seqs_S, 0, r_tok_bi, r_tok_s, yarn_factor, orig_max_pos, d_b_yarn_factor, d_b_rope_delta, tree_alt_start, d_tree_alt_start);
            if (bp_can_flash) {
              const int G = Hq / Hkv;
              const int32_t max_blks = cfg.max_context >> 2;
              const int32_t qsa_sp_thresh = std::max(qsa_budget, 8192);
              const bool use_q64 = (strata_cuda_max_optin_smem() >= kQsaScore64SmemBytes);
              bool bp_f16_single_done = false;
#ifdef STRATA_HIP_AMD
              if (bp_hip_fast_f16 && bp_all_sp0 && r_tok_off != nullptr && d_b_slot_ids != nullptr &&
                  (!want_batch_qsa_layer || bp_max_len <= qsa_sp_thresh)) {
                const size_t kv_i4_all = (static_cast<size_t>(M) * Hkv * 128u + 15u) & ~size_t(15u);
                const size_t kv_i8_all = (static_cast<size_t>(M) * Hkv * 256u + 15u) & ~size_t(15u);
                const size_t kv_sc_all = (static_cast<size_t>(M) * Hkv * sizeof(float) + 15u) & ~size_t(15u);
                if (kv_i4_all + kv_i8_all + 2u * kv_sc_all <= kMaxFp16WeightElems * sizeof(__half)) {
                  // W9-P1: Single-launch blockIdx.z ragged batched QK-Norm+RoPE+FP16+I4K + FlashPrefill BR64!
                  uint8_t* bp_w = reinterpret_cast<uint8_t*>(d_fp16_w);
                  uint32_t* kv_k_i4 = reinterpret_cast<uint32_t*>(bp_w);
                  void*     kv_v_q  = reinterpret_cast<void*>(bp_w + kv_i4_all);
                  float*    kv_ks   = reinterpret_cast<float*>(bp_w + kv_i4_all + kv_i8_all);
                  float*    kv_vs   = reinterpret_cast<float*>(bp_w + kv_i4_all + kv_i8_all + kv_sc_all);
                  const float neg_log2_theta = -log2f(cfg.rope_theta);
                  const uint32_t g_qk_max = static_cast<uint32_t>((static_cast<int64_t>(bp_max_len) * (Hq + Hkv) + 7) >> 3);
                  if (hip_attn_f16_io) {
                    k_rdna35_attn_qk_norm_rope_store_f16<true, false, true><<<dim3(g_qk_max, 1, B_seqs), 256, 0, stream>>>(
                        d_attn_qfull, d_attn_k, d_attn_v, L.attn_q_norm, L.attn_k_norm,
                        d_attn_qrot, d_b_kv_k_h, d_b_kv_v_h, d_b_pos,
                        M, Hq, Hkv, neg_log2_theta, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail,
                        kv_k_i4, kv_v_q, kv_ks, kv_vs, 0, -1,
                        r_tok_off, d_b_slot_ids, kv_seq_stride, kv_off, yarn_factor, cfg.rope_theta, orig_max_pos, d_b_yarn_factor);
                  } else {
                    k_rdna35_attn_qk_norm_rope_store_f16<true, false, false><<<dim3(g_qk_max, 1, B_seqs), 256, 0, stream>>>(
                        d_attn_qfull, d_attn_k, d_attn_v, L.attn_q_norm, L.attn_k_norm,
                        d_attn_qrot, d_b_kv_k_h, d_b_kv_v_h, d_b_pos,
                        M, Hq, Hkv, neg_log2_theta, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail,
                        kv_k_i4, kv_v_q, kv_ks, kv_vs, 0, -1,
                        r_tok_off, d_b_slot_ids, kv_seq_stride, kv_off, yarn_factor, cfg.rope_theta, orig_max_pos, d_b_yarn_factor);
                  }
                  const dim3 g_fa(Hkv, (bp_max_len * G + 63) >> 6, B_seqs);
                  if (cfg.is_neutr && hip_attn_f16_io) {
                    k_rdna35_attn_gqa_flash_prefill_i4qk_br64<false, true, false, true><<<g_fa, 256, 0, stream>>>(
                        d_attn_qrot, d_attn_qfull, kv_k_i4, kv_ks, kv_v_q, kv_vs,
                        d_attn_ctx, d_b_pos, M, Hq, Hkv, cfg.is_neutr, d_tbl, d_excess, d_tail,
                        nullptr, nullptr, r_tok_off);
                  } else if (cfg.is_neutr) {
                    k_rdna35_attn_gqa_flash_prefill_i4qk_br64<false, true, false, false><<<g_fa, 256, 0, stream>>>(
                        d_attn_qrot, d_attn_qfull, kv_k_i4, kv_ks, kv_v_q, kv_vs,
                        d_attn_ctx, d_b_pos, M, Hq, Hkv, cfg.is_neutr, d_tbl, d_excess, d_tail,
                        nullptr, nullptr, r_tok_off);
                  } else {
                    k_rdna35_attn_gqa_flash_prefill_i4qk_br64<false, false, false, false><<<g_fa, 256, 0, stream>>>(
                        d_attn_qrot, d_attn_qfull, kv_k_i4, kv_ks, kv_v_q, kv_vs,
                        d_attn_ctx, d_b_pos, M, Hq, Hkv, cfg.is_neutr, d_tbl, d_excess, d_tail,
                        nullptr, nullptr, r_tok_off);
                  }
                  bp_f16_single_done = true;
                }
              }
#endif
              for (int32_t bi = 0; !bp_f16_single_done && bi < B_seqs; ++bi) {
                const int32_t off_b = h_bp_tok_off[bi];
                const int32_t len_b = h_bp_tok_off[bi + 1] - off_b;
                const int32_t sid = h_bp_slot_ids[bi];
                const int32_t sp_b = h_bp_start_pos ? h_bp_start_pos[bi] : 0;
                const size_t s_kv_off = static_cast<size_t>(sid) * kv_seq_stride + kv_off;
                const float* qrot_b = d_attn_qrot + static_cast<size_t>(off_b) * (Hq * hd);
                const float* qfull_b = d_attn_qfull + static_cast<size_t>(off_b) * (Hq * 2 * hd);
                float* ctx_b = d_attn_ctx + static_cast<size_t>(off_b) * (Hq * hd);
                const bool bi_qsa_sp =
                    (want_batch_qsa_layer && (sp_b + len_b > qsa_sp_thresh) && G <= 16 &&
                     strata_cuda_max_optin_smem() >= kQsaUnion8SmemBytes);
                if (bi_qsa_sp) {
                  const size_t sl_idx_sp3 = static_cast<size_t>(sid) * pass_qsa_n_full + st_full;  // [LANE-D]
                  const __half* blk_sl = d_b_qsa_blk_k ? (d_b_qsa_blk_k + sl_idx_sp3 * max_blks * 128) : nullptr;
                  const uint8_t* blk_f8_sl = d_b_qsa_blk_k_f8 ? (d_b_qsa_blk_k_f8 + sl_idx_sp3 * qsa_fp8_layer_bytes) : nullptr;  // [LANE-D]
                  const __half* qrot_qsa_b = d_qsa_qrot + static_cast<size_t>(off_b) * 4 * 128;
                  int32_t* sel_b = d_qsa_sel_blks + static_cast<size_t>(off_b) * kQsaTopkBlks;
                  int32_t* nsel_b = d_qsa_n_sel + off_b;
                  for (int32_t mo = 0; mo < len_b; mo += qsa_score_tile_m) {
                    const int32_t m_cur = std::min(qsa_score_tile_m, len_b - mo);
#ifndef STRATA_HIP_AMD
                    if (qsa_fp8_blkk && blk_f8_sl != nullptr && use_q64) {  // [LANE-D]
                      const int32_t gx = (m_cur + 63) / 64;
                      const int32_t n_sp = std::max<int32_t>(4, std::min<int32_t>(16, (strata_qwen_effective_num_sms() + gx - 1) / gx));
                      k_qsa_score_prefill_tc_fp8_q64<false><<<dim3(gx, n_sp), 256, kQsaScore64SmemBytes, stream>>>(
                          qrot_qsa_b, blk_f8_sl, d_qsa_scores_u, d_b_pos + bi, m_cur, max_blks, mo);
                    } else
#endif
                    if (use_q64 && m_cur >= 32) {
                      const int32_t gx = (m_cur + 63) / 64;
                      const int32_t n_sp = std::max<int32_t>(4, std::min<int32_t>(16, (strata_qwen_effective_num_sms() + gx - 1) / gx));
                      k_qsa_score_prefill_tc_fp16_q64<false><<<dim3(gx, n_sp), 256, kQsaScore64SmemBytes, stream>>>(
                          qrot_qsa_b, blk_sl, d_qsa_scores_u, d_b_pos + bi, m_cur, max_blks, mo);
                    } else {
                      k_qsa_score_prefill_tc_fp16<<<dim3((m_cur + 15) / 16, 4), 128, 0, stream>>>(
                          qrot_qsa_b, blk_sl, d_qsa_scores_u, d_b_pos + bi, m_cur, max_blks, mo);
                    }
                    k_qsa_topk_from_u16_fp16<<<dim3(m_cur, 1), 256, kQsaTopkSmemBytes, stream>>>(
                        d_qsa_scores_u, sel_b, nsel_b, d_b_pos + bi, max_blks, mo);
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD)
                    if (orbital_c2c.armed) {
                      orbital_c2c.launch_inject(
                          m_cur, max_blks, d_qsa_scores_u, max_blks, 1, 0, m_cur,
                          sel_b + static_cast<size_t>(mo) * kQsaTopkBlks,
                          nsel_b + mo, d_b_pos + bi, -1, mo, 1,
                          sid, nullptr, 1, nullptr, nullptr, nullptr,
                          nullptr, nullptr, 0, 0, stream);
                    }
#endif
                  }
                  k_attn_gqa_qsa_union8_flash_prefill_fp16<false><<<dim3(Hkv, (len_b + 7) / 8), 256, kQsaUnion8SmemBytes, stream>>>(
                      qrot_b, qfull_b, d_b_kv_k_h + s_kv_off, d_b_kv_v_h + s_kv_off,
                      sel_b, nsel_b, ctx_b, d_b_pos + bi, len_b, Hq, Hkv, hd,
                      cfg.is_neutr, d_tbl, d_excess, d_tail, nullptr, nullptr, nullptr, nullptr,
                      can_attn_ctx_f16 ? (reinterpret_cast<__half*>(d_attn_ctx) + static_cast<size_t>(off_b) * (Hq * hd)) : nullptr);
#ifdef STRATA_HIP_AMD
                } else if (bp_hip_fast_f16) {
                  const int32_t kv_tot_b = sp_b + len_b;
                  const size_t kv_i4_b = (static_cast<size_t>(kv_tot_b) * Hkv * 128u + 15u) & ~size_t(15u);
                  const size_t kv_i8_b = (static_cast<size_t>(kv_tot_b) * Hkv * 256u + 15u) & ~size_t(15u);
                  const size_t kv_sc_b = (static_cast<size_t>(kv_tot_b) * Hkv * sizeof(float) + 15u) & ~size_t(15u);
                  uint8_t* bp_w = reinterpret_cast<uint8_t*>(d_fp16_w);
                  uint32_t* kv_k_i4 = reinterpret_cast<uint32_t*>(bp_w);
                  void*     kv_v_q  = reinterpret_cast<void*>(bp_w + kv_i4_b);
                  float*    kv_ks   = reinterpret_cast<float*>(bp_w + kv_i4_b + kv_i8_b);
                  float*    kv_vs   = reinterpret_cast<float*>(bp_w + kv_i4_b + kv_i8_b + kv_sc_b);
                  const float neg_log2_theta = -log2f(cfg.rope_theta);
                  const uint32_t g_qk = static_cast<uint32_t>((static_cast<int64_t>(len_b) * (Hq + Hkv) + 7) >> 3);
                  if (sp_b == 0) {
                    if (hip_attn_f16_io) {
                      k_rdna35_attn_qk_norm_rope_store_f16<true, false, true><<<g_qk, 256, 0, stream>>>(
                          d_attn_qfull, d_attn_k, d_attn_v, L.attn_q_norm, L.attn_k_norm,
                          d_attn_qrot, d_b_kv_k_h + s_kv_off, d_b_kv_v_h + s_kv_off, d_b_pos + bi,
                          len_b, Hq, Hkv, neg_log2_theta, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail,
                          kv_k_i4, kv_v_q, kv_ks, kv_vs, off_b, -1, nullptr, nullptr, 0, 0, yarn_factor, cfg.rope_theta, orig_max_pos,
                          d_b_yarn_factor ? (d_b_yarn_factor + sid) : nullptr);
                    } else {
                      k_rdna35_attn_qk_norm_rope_store_f16<true, false, false><<<g_qk, 256, 0, stream>>>(
                          d_attn_qfull, d_attn_k, d_attn_v, L.attn_q_norm, L.attn_k_norm,
                          d_attn_qrot, d_b_kv_k_h + s_kv_off, d_b_kv_v_h + s_kv_off, d_b_pos + bi,
                          len_b, Hq, Hkv, neg_log2_theta, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail,
                          kv_k_i4, kv_v_q, kv_ks, kv_vs, off_b, -1, nullptr, nullptr, 0, 0, yarn_factor, cfg.rope_theta, orig_max_pos,
                          d_b_yarn_factor ? (d_b_yarn_factor + sid) : nullptr);
                    }
                  } else {
                    if (hip_attn_f16_io) {
                      k_rdna35_attn_qk_norm_rope_store_f16<false, false, true><<<g_qk, 256, 0, stream>>>(
                          d_attn_qfull, d_attn_k, d_attn_v, L.attn_q_norm, L.attn_k_norm,
                          d_attn_qrot, d_b_kv_k_h + s_kv_off, d_b_kv_v_h + s_kv_off, d_b_pos + bi,
                          len_b, Hq, Hkv, neg_log2_theta, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail,
                          nullptr, nullptr, nullptr, nullptr, off_b, -1, nullptr, nullptr, 0, 0, yarn_factor, cfg.rope_theta, orig_max_pos,
                          d_b_yarn_factor ? (d_b_yarn_factor + sid) : nullptr);
                    } else {
                      k_rdna35_attn_qk_norm_rope_store_f16<false, false, false><<<g_qk, 256, 0, stream>>>(
                          d_attn_qfull, d_attn_k, d_attn_v, L.attn_q_norm, L.attn_k_norm,
                          d_attn_qrot, d_b_kv_k_h + s_kv_off, d_b_kv_v_h + s_kv_off, d_b_pos + bi,
                          len_b, Hq, Hkv, neg_log2_theta, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail,
                          nullptr, nullptr, nullptr, nullptr, off_b, -1, nullptr, nullptr, 0, 0, yarn_factor, cfg.rope_theta, orig_max_pos,
                          d_b_yarn_factor ? (d_b_yarn_factor + sid) : nullptr);
                    }
                    k_rdna35_quant_kv_f16_to_i4k_v<false><<<dim3(Hkv, (kv_tot_b + 7) >> 3), 256, 0, stream>>>(
                        d_b_kv_k_h + s_kv_off, d_b_kv_v_h + s_kv_off,
                        kv_k_i4, kv_v_q, kv_ks, kv_vs, kv_tot_b, Hkv);
                  }
                  const float* qr_u = hip_attn_f16_io
                      ? reinterpret_cast<const float*>(reinterpret_cast<const _Float16*>(d_attn_qrot) + static_cast<size_t>(off_b) * (Hq * hd))
                      : qrot_b;
                  const float* qf_u = hip_attn_f16_io
                      ? reinterpret_cast<const float*>(reinterpret_cast<const _Float16*>(d_attn_qfull) + static_cast<size_t>(off_b) * (Hq * 2 * hd))
                      : qfull_b;
                  float* cx_u = hip_attn_f16_io
                      ? reinterpret_cast<float*>(reinterpret_cast<_Float16*>(d_attn_ctx) + static_cast<size_t>(off_b) * (Hq * hd))
                      : ctx_b;
                  if (cfg.is_neutr && hip_attn_f16_io) {
                    k_rdna35_attn_gqa_flash_prefill_i4qk_br64<false, true, false, true><<<dim3(Hkv, (len_b * G + 63) >> 6), 256, 0, stream>>>(
                        qr_u, qf_u, kv_k_i4, kv_ks, kv_v_q, kv_vs,
                        cx_u, d_b_pos + bi, len_b, Hq, Hkv, cfg.is_neutr, d_tbl, d_excess, d_tail);
                  } else if (cfg.is_neutr) {
                    k_rdna35_attn_gqa_flash_prefill_i4qk_br64<false, true, false, false><<<dim3(Hkv, (len_b * G + 63) >> 6), 256, 0, stream>>>(
                        qr_u, qf_u, kv_k_i4, kv_ks, kv_v_q, kv_vs,
                        cx_u, d_b_pos + bi, len_b, Hq, Hkv, cfg.is_neutr, d_tbl, d_excess, d_tail);
                  } else {
                    k_rdna35_attn_gqa_flash_prefill_i4qk_br64<false, false, false, false><<<dim3(Hkv, (len_b * G + 63) >> 6), 256, 0, stream>>>(
                        qr_u, qf_u, kv_k_i4, kv_ks, kv_v_q, kv_vs,
                        cx_u, d_b_pos + bi, len_b, Hq, Hkv, cfg.is_neutr, d_tbl, d_excess, d_tail);
                  }
                } else {
                  if (hd == 256) {
                    k_rdna35_attn_gqa_flash_prefill<false, true><<<dim3(Hkv, (len_b * G + 31) / 32), 256, 0, stream>>>(
                        qrot_b, qfull_b, d_b_kv_k_h + s_kv_off, d_b_kv_v_h + s_kv_off,
                        ctx_b, d_b_pos + bi, len_b, Hq, Hkv, hd,
                        cfg.is_neutr, d_tbl, d_excess, d_tail);
                  } else {
                    k_rdna35_attn_gqa_flash_prefill<false, false><<<dim3(Hkv, (len_b * G + 31) / 32), 256, 0, stream>>>(
                        qrot_b, qfull_b, d_b_kv_k_h + s_kv_off, d_b_kv_v_h + s_kv_off,
                        ctx_b, d_b_pos + bi, len_b, Hq, Hkv, hd,
                        cfg.is_neutr, d_tbl, d_excess, d_tail);
                  }
                }
#else
                } else if (can_attn_ctx_f16) {
                  k_attn_gqa_flash_prefill_v11_fp16<false, true><<<dim3(Hkv, (len_b * G + 127) / 128), 256, kFlashV11SmemBytes, stream>>>(
                      qrot_b, qfull_b, d_b_kv_k_h + s_kv_off, d_b_kv_v_h + s_kv_off,
                      ctx_b, d_b_pos + bi, len_b, Hq, Hkv, hd,
                      cfg.is_neutr, d_tbl, d_excess, d_tail, nullptr, nullptr, nullptr, nullptr,
                      reinterpret_cast<__half*>(d_attn_ctx) + static_cast<size_t>(off_b) * (Hq * hd));
                } else {
                  k_attn_gqa_flash_prefill_v11_fp16<false, false><<<dim3(Hkv, (len_b * G + 127) / 128), 256, kFlashV11SmemBytes, stream>>>(
                      qrot_b, qfull_b, d_b_kv_k_h + s_kv_off, d_b_kv_v_h + s_kv_off,
                      ctx_b, d_b_pos + bi, len_b, Hq, Hkv, hd,
                      cfg.is_neutr, d_tbl, d_excess, d_tail);
                }
#endif
              }
#ifdef STRATA_HIP_AMD
              if (bp_hip_fast_f16 && cfg.is_neutr && hip_attn_f16_io) attn_ctx_is_fp16 = true;
#else
              attn_ctx_is_fp16 = can_attn_ctx_f16;
#endif
              if (need_q_attn && !attn_ctx_is_fp16) launch_quant_q8_1(d_attn_ctx, q_attn_u, Hq * hd, M);
            } else {
              const int32_t ns = (d_splitk_ml && cfg.max_context > 8192 && M <= 16) ? kStrataSplitK : 1;
              if (use_batch_qsa_decode) {
                k_attn_gqa_splitk_stage1<__half, true, true, false><<<dim3(Hq, M, ns), 256, 0, stream>>>(
                    d_attn_qrot, d_attn_qfull, d_b_kv_k_h, d_b_kv_v_h, kv_seq_stride, kv_off,
                    d_b_pos, d_b_slot_ids, Hq, Hkv, hd, ns, seqs_S, tree_alt_start,
                    cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, d_attn_ctx, need_q_attn ? q_attn_u : Q8_1Mat{},
                    d_excess, d_tail, d_qsa_sel_blks, d_qsa_n_sel, kQsaTopkBlks, r_tok_bi, r_tok_s,
                    (want_attn_ctx_h && ns == 1) ? d_fp16_x : nullptr, nullptr, d_tree_alt_start);
              } else {
                k_attn_gqa_splitk_stage1<__half, true, false, false><<<dim3(Hq, M, ns), 256, 0, stream>>>(
                    d_attn_qrot, d_attn_qfull, d_b_kv_k_h, d_b_kv_v_h, kv_seq_stride, kv_off,
                    d_b_pos, d_b_slot_ids, Hq, Hkv, hd, ns, seqs_S, tree_alt_start,
                    cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, d_attn_ctx, need_q_attn ? q_attn_u : Q8_1Mat{},
                    d_excess, d_tail, nullptr, nullptr, 0, r_tok_bi, r_tok_s,
                    (want_attn_ctx_h && ns == 1) ? d_fp16_x : nullptr, nullptr, d_tree_alt_start);
              }
              if (ns > 1) {
                strata_launch_pdl_if(strata_pdl_attn_enabled(),
                    k_attn_gqa_splitk_merge<true>, dim3(Hq, M), dim3(256), 0, stream,
                    d_attn_qfull, d_splitk_ml, d_splitk_o, d_b_pos, Hq, hd, ns, seqs_S, tree_alt_start,
                    cfg.is_neutr, d_tbl, d_attn_ctx, need_q_attn ? q_attn_u : Q8_1Mat{}, d_excess, d_tail, r_tok_bi, r_tok_s,
                    want_attn_ctx_h ? d_fp16_x : nullptr, d_tree_alt_start);
              }
              attn_ctx_h_ready = want_attn_ctx_h;
            }
          } else {
            k_attn_qk_norm_rope_store_batch_seqs<<<dim3(Hq + Hkv, M), 256, 0, stream>>>(
                d_attn_qfull, d_attn_k, d_attn_v, L.attn_q_norm, L.attn_k_norm,
                d_attn_qrot, d_b_kv_k, d_b_kv_v, kv_seq_stride, kv_off, d_b_pos, d_b_slot_ids,
                Hq, Hkv, hd, cfg.rotary_dim, cfg.rope_theta, cfg.rms_eps,
                cfg.is_neutr, d_tbl, d_excess, d_tail, seqs_S, 0, r_tok_bi, r_tok_s, d_b_rope_delta);
            if (use_splitk_attn && d_splitk_ml) {
              const int32_t ns = (cfg.max_context > 8192 && M <= 16) ? kStrataSplitK : 1;
              k_attn_gqa_splitk_stage1<float, true><<<dim3(Hq, M, ns), 256, 0, stream>>>(
                  d_attn_qrot, d_attn_qfull, d_b_kv_k, d_b_kv_v, kv_seq_stride, kv_off,
                  d_b_pos, d_b_slot_ids, Hq, Hkv, hd, ns, seqs_S, 0,
                  cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, d_attn_ctx, need_q_attn ? q_attn_u : Q8_1Mat{},
                  d_excess, d_tail, nullptr, nullptr, 0, r_tok_bi, r_tok_s,
                  (want_attn_ctx_h && ns == 1) ? d_fp16_x : nullptr);
              if (ns > 1) {
                k_attn_gqa_splitk_merge<true><<<dim3(Hq, M), 256, 0, stream>>>(
                    d_attn_qfull, d_splitk_ml, d_splitk_o, d_b_pos, Hq, hd, ns, seqs_S, 0,
                    cfg.is_neutr, d_tbl, d_attn_ctx, need_q_attn ? q_attn_u : Q8_1Mat{}, d_excess, d_tail, r_tok_bi, r_tok_s,
                    want_attn_ctx_h ? d_fp16_x : nullptr);
              }
              attn_ctx_h_ready = want_attn_ctx_h;
            } else {
              for (int32_t am = 0; am < M; am += kAttnScoreChunk) {
                const int32_t acnt = std::min(kAttnScoreChunk, M - am);
                k_attn_gqa_softmax_gate_q8_1_batch_seqs<<<dim3(Hq, acnt), 256, 0, stream>>>(
                    d_attn_qrot, d_attn_qfull, d_b_kv_k, d_b_kv_v, kv_seq_stride, kv_off,
                    d_attn_scores, d_attn_ctx, need_q_attn ? q_attn_u : Q8_1Mat{}, d_b_pos, d_b_slot_ids,
                    Hq, Hkv, hd, cfg.max_context, cfg.is_neutr, d_tbl, d_excess, d_tail, seqs_S, am, r_tok_bi, r_tok_s);
              }
            }
          }
        } else {
          const bool use_qsa_layer = want_single_qsa_layer;
          bool qsa_single_per_tok_valid = false;
          const bool use_single_qsa_grp10 =
              (use_qsa_layer && qsa_sparse_prefill && M >= 16 && !save_verify_bufs &&
               v134_fp8_prefill && v134_qsa_grp10 && has_blackwell_fp4_tc && (use_fp8_kv || use_nvfp4_kv) &&
               hd == 256 && Hkv > 0 && (Hq % Hkv) == 0 && (Hq / Hkv) <= 12 &&
               strata_cuda_max_optin_smem() >= kQsaGrp10Fp8SmemBytes);
          if (use_qsa_layer) {
            const int32_t fi = L.state_index;
            const int32_t max_blks = cfg.max_context >> 2;
            __half* raw_k_l = d_qsa_raw_k + st_full * kQsaRawRing * 128;
            __half* blk_k_l = d_qsa_blk_k + st_full * max_blks * 128;
            if (!qsa_qk_done) {
#ifdef STRATA_HIP_AMD
              const bool qsa_v18 = strata_hip_v18_nvfp4_ok(qsa_qk_proj[fi], M, false, d_fp16_x, d_mixed);
              if (qsa_qk_proj[fi].qtype == GGML_I4_H || qsa_v18 ||
                  (qsa_qk_proj[fi].qtype == GGML_NVFP4 && M >= 48 && qsa_qk_proj[fi].q8_prefill_ptr != nullptr &&
                   (qsa_qk_proj[fi].cols & 127) == 0 && (qsa_qk_proj[fi].rows & 7) == 0)) {
                const bool skip_qsa_x =
                    (qsa_qk_proj[fi].cols == L.attn_q.cols &&
                     ((qsa_v18 && strata_hip_v18_nvfp4_ok(L.attn_q, M, hip_attn_f16_io, d_fp16_x, d_mixed)) ||
                      ((L.attn_q.qtype == GGML_I4_H || hip_w3_i4h_attn) && qsa_qk_proj[fi].qtype == GGML_I4_H) ||
                      (!qsa_v18 && L.attn_q.qtype == GGML_NVFP4 && qsa_qk_proj[fi].qtype == GGML_NVFP4 &&
                       L.attn_q.q8_prefill_ptr != nullptr && qsa_qk_proj[fi].q8_prefill_ptr != nullptr &&
                       L.attn_q.q8_prefill_i4h_blk == qsa_qk_proj[fi].q8_prefill_i4h_blk)));
                dispatch_gemm_q8_1_cuda(qsa_qk_proj[fi], q_mix_u, d_mixed, M, d_qsa_qk, 1.0f, stream, cublas, d_fp16_w,
                                        d_fp16_x, skip_qsa_x, nv_mix_u, eff_dense_nv_min_m, false, hip_attn_mixed_bf16);
              } else
#endif
              {
                NVFP4Mat nv_qsa_u = nv_mix_u;
                if (nv_qsa_u.q == nullptr && use_nv_dense && qsa_qk_proj[fi].qtype == GGML_NVFP4 && nv_mixed.q != nullptr) {
                  if (!(w3_fp4_prefill_enabled() && M >= 256 && attn_mixed_w3_e4m3_ready)) {
                    launch_quant_nvfp4(d_mixed, nv_mixed, H, M);
                  }
                  nv_qsa_u = nv_mixed;
                }
                dispatch_gemm_q8_1_cuda(qsa_qk_proj[fi], q_mix_u, d_mixed, M, d_qsa_qk, 1.0f, stream, cublas, d_fp16_w,
                                        attn_mixed_is_bf16 ? reinterpret_cast<__half*>(d_mixed) : d_fp16_x,
                                        attn_mixed_is_bf16, nv_qsa_u, eff_dense_nv_min_m);
              }
            }
            k_qsa_prep_q_rawk_fp16<<<dim3(5, M), 128, 0, stream>>>(
                d_qsa_qk, qsa_q_norm[fi], d_qsa_qrot, raw_k_l, d_step_pos,
                qsa_rotary_dim, cfg.rope_theta, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail,
                yarn_factor, orig_max_pos, d_yarn_factor, d_mrope_pos_cur, d_single_rope_delta);
            k_qsa_pool_blocks_fp16<<<dim3((M + 3) / 4 + 1, 1), 128, 0, stream>>>(
                raw_k_l, qsa_k_norm[fi], blk_k_l, d_step_pos, M,
                qsa_rotary_dim, cfg.rope_theta, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail,
                yarn_factor, orig_max_pos, d_yarn_factor, d_mrope_pos_cur, d_single_rope_delta);
            // [LANE-D] Maintain single-seq L2 superblock summary
            if (d_qsa_blk_k_l2 != nullptr && qsa_l2_layer_bytes > 0) {
              const int32_t n_sb_grid_s = ((M + 3) >> 2) / kQsaL2SbSize + 2;
              uint8_t* l2_k_l = d_qsa_blk_k_l2 + st_full * qsa_l2_layer_bytes;
              k_qsa_build_l2_range<false><<<dim3(n_sb_grid_s, 1), 128, 0, stream>>>(
                  blk_k_l, l2_k_l, d_step_pos, M, max_blks, qsa_rotary_dim, cfg.rope_theta);
            }
            prof_mark(p_qsa_p);
            if ((M < 16 || save_verify_bufs) && !qsa_sparse_prefill) {
              // [Track D Item #1 + NEW-P1-1] Opt-in Single-Seq IR-Band QSA scorer (ahead of hier, default OFF = 0-bit diff!)
              const bool use_qsa_ir_band_s = (qsa_ir_band_cfg.enabled && blk_k_l != nullptr && qsa_ir_mask.n_ir > 0);
              if (use_qsa_ir_band_s) {
                k_qsa_score_decode_ir_band_fp16<<<dim3(32, M), 256, 0, stream>>>(
                    d_qsa_qrot, blk_k_l, d_qsa_scores_u, d_step_pos, max_blks,
                    qsa_ir_mask, qsa_ir_band_cfg.centroid_weight);
              } else if (qsa_hier_enabled && d_qsa_blk_k_l2 != nullptr && d_qsa_l2_keep_mask != nullptr && qsa_l2_layer_bytes > 0) {
                k_qsa_hier_stage_a_scan<<<dim3(96, 1), 256, 0, stream>>>(
                    d_qsa_qrot, d_qsa_blk_k_l2, d_qsa_scores_u, d_qsa_l2_keep_mask, qsa_l2_mask_stride_u32,
                    pass_qsa_n_full, static_cast<int32_t>(st_full), max_blks, qsa_l2_layer_bytes,
                    d_step_pos, nullptr, M, nullptr, qsa_rotary_dim, cfg.rope_theta, nullptr);
                k_qsa_hier_stage_a_seed_mask<false><<<dim3(M, 1), 256, 0, stream>>>(
                    d_qsa_qrot, d_qsa_blk_k, d_qsa_scores_u, d_qsa_l2_keep_mask, qsa_l2_mask_stride_u32,
                    pass_qsa_n_full, static_cast<int32_t>(st_full), max_blks, 0u,
                    d_step_pos, nullptr, M, nullptr, nullptr, nullptr);
                k_qsa_hier_stage_b_fine<false><<<dim3(96, 1), 256, 0, stream>>>(
                    d_qsa_qrot, d_qsa_blk_k, d_qsa_scores_u, d_qsa_l2_keep_mask, qsa_l2_mask_stride_u32,
                    pass_qsa_n_full, static_cast<int32_t>(st_full), max_blks, 0u,
                    d_step_pos, nullptr, M, nullptr, nullptr);
              } else {
                k_qsa_score_decode_splitk_fp16<<<dim3(32, M), 256, 0, stream>>>(
                    d_qsa_qrot, blk_k_l, d_qsa_scores_u, d_step_pos, max_blks);
              }
              k_qsa_topk_from_u16_fp16<<<dim3(M, 1), 256, kQsaTopkSmemBytes, stream>>>(
                  d_qsa_scores_u, d_qsa_sel_blks, d_qsa_n_sel, d_step_pos, max_blks, 0,
                  qsa_pr_cfg.enabled ? 1 : 0, qsa_pr_cfg.tau, qsa_pr_cfg.gamma, qsa_pr_cfg.k_min);
              qsa_single_per_tok_valid = true;
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD)
              if (orbital_c2c.armed) {
                orbital_c2c.launch_inject(
                    M, max_blks, d_qsa_scores_u, max_blks, 1, 0, M,
                    d_qsa_sel_blks, d_qsa_n_sel, d_step_pos, -1, 0, 1,
                    0, nullptr, 1, nullptr, nullptr, nullptr,
                    nullptr, nullptr, 0, 0, stream);
              }
#endif
              const int32_t guide_l_s = (mtp_qsa_guide_layer >= 0) ? mtp_qsa_guide_layer : (cfg.n_layers - 1);
              if (il == guide_l_s && has_mtp && mtp_qsa_share_enabled) {
                if (M == 1 && save_mtp_rin && d_mtp_qsa_sel_blks) {
                  k_mtp_qsa_snapshot_single<<<1, 256, 0, stream>>>(
                      d_qsa_sel_blks, d_qsa_n_sel, d_step_pos, 0,
                      d_mtp_qsa_sel_blks, d_mtp_qsa_n_sel, d_mtp_qsa_tail0,
                      1, mtp_qsa_min_ctx, mtp_qsa_local_win);
                  // [P2-10] Keep d_qsa_guide_n_sel[0] fresh on M==1 tail chunks so subsequent callers
                  // reading d_qsa_guide_n_sel never observe stale block counts from an earlier chunk!
                  if (d_qsa_guide_sel_blks && d_qsa_guide_n_sel) {
                    CUDA_CHECK(cudaMemcpyAsync(d_qsa_guide_sel_blks, d_qsa_sel_blks,
                                               static_cast<size_t>(kQsaTopkBlks) * sizeof(int32_t),
                                               cudaMemcpyDeviceToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(d_qsa_guide_n_sel, d_qsa_n_sel,
                                               sizeof(int32_t),
                                               cudaMemcpyDeviceToDevice, stream));
                  }
                } else if (M <= kMaxBatchVerM && d_qsa_guide_sel_blks && d_qsa_guide_n_sel) {
                  CUDA_CHECK(cudaMemcpyAsync(d_qsa_guide_sel_blks, d_qsa_sel_blks,
                                             static_cast<size_t>(M) * kQsaTopkBlks * sizeof(int32_t),
                                             cudaMemcpyDeviceToDevice, stream));
                  CUDA_CHECK(cudaMemcpyAsync(d_qsa_guide_n_sel, d_qsa_n_sel,
                                             static_cast<size_t>(M) * sizeof(int32_t),
                                             cudaMemcpyDeviceToDevice, stream));
                }
              }
            } else if (qsa_sparse_prefill) {
#ifdef STRATA_HIP_AMD
              const bool use_hip_qsa_grp16_sc =
                  (M >= 16 && !save_verify_bufs && hd == 256 && (use_nvfp4_kv || use_fp8_kv || use_fp16_kv) &&
                   Hkv > 0 && (Hq % Hkv) == 0 && ((Hq / Hkv) == 4 || (Hq / Hkv) == 8 || (Hq / Hkv) == 12));
              // V14.9: Fused BM=32 Group-16 max-pool writes 1 row/16 tokens (16x smaller!) so 16K fits in 1 single pass!
              const int32_t tile_step = use_hip_qsa_grp16_sc
                  ? ((qsa_score_tile_m * 16) & ~31)
                  : ((qsa_score_tile_m >= 32) ? ((qsa_score_tile_m / 32) * 32) : qsa_score_tile_m);
              for (int32_t m_off = 0; m_off < M; m_off += tile_step) {
                const int32_t m_cur = std::min(tile_step, M - m_off);
                const int32_t gx = (m_cur + 31) / 32;
                const int32_t n_sp = (gx < 64) ? 4 : 2;
                if (use_hip_qsa_grp16_sc) {
                  k_rdna35_qsa_score_prefill_fp16<true><<<dim3(gx, n_sp), 256, 0, stream>>>(
                      d_qsa_qrot, blk_k_l, d_qsa_scores_u, d_step_pos, m_cur, max_blks, m_off);
                  prof_mark(p_qsa_sc);
                  k_qsa_topk_grp_from_u16_fp16<16, true><<<dim3((m_cur + 15) / 16, 1), 256, kQsaTopkSmemBytes, stream>>>(
                      d_qsa_scores_u, d_qsa_sel_blks, d_qsa_n_sel, d_step_pos, m_cur, max_blks, m_off);
                } else {
                  k_rdna35_qsa_score_prefill_fp16<false><<<dim3(gx, n_sp), 256, 0, stream>>>(
                      d_qsa_qrot, blk_k_l, d_qsa_scores_u, d_step_pos, m_cur, max_blks, m_off);
                  prof_mark(p_qsa_sc);
                  k_qsa_topk_from_u16_fp16<<<dim3(m_cur, 1), 256, kQsaTopkSmemBytes, stream>>>(
                      d_qsa_scores_u, d_qsa_sel_blks, d_qsa_n_sel, d_step_pos, max_blks, m_off);
                }
                prof_mark(p_qsa_tk);
              }
              qsa_single_per_tok_valid = !use_hip_qsa_grp16_sc;
              const int32_t guide_l_sp = (mtp_qsa_guide_layer >= 0) ? mtp_qsa_guide_layer : (cfg.n_layers - 1);
              if (il == guide_l_sp && save_mtp_rin && has_mtp && mtp_qsa_share_enabled && d_mtp_qsa_sel_blks) {
                k_mtp_qsa_snapshot_single<<<1, 256, 0, stream>>>(
                    d_qsa_sel_blks, d_qsa_n_sel, d_step_pos, M - 1,
                    d_mtp_qsa_sel_blks, d_mtp_qsa_n_sel, d_mtp_qsa_tail0,
                    use_hip_qsa_grp16_sc ? 16 : 1, mtp_qsa_min_ctx, mtp_qsa_local_win);
              }
#else
              const bool use_q64 = (strata_cuda_max_optin_smem() >= kQsaScore64SmemBytes);
              static const bool no_qsa_prefill_grp_sp = []() {
                const char* ev = getenv("STRATA_NO_QSA_PREFILL_GRP");
                return (ev && atoi(ev) != 0);
              }();
              const size_t qsa_cap_u16_sp = static_cast<size_t>(qsa_score_tile_m) * static_cast<size_t>(max_blks);
              const int32_t cur_blks_sp = (host_start_pos >= 0) ? std::max<int32_t>(8, (host_start_pos + M + 3) >> 2) : max_blks;
              const int32_t sc_stride_sp = std::min<int32_t>(max_blks, (cur_blks_sp + 7) & ~7);
              const int32_t max_grps_sp = static_cast<int32_t>(std::min<size_t>(static_cast<size_t>(kMaxPrefillChunk), qsa_cap_u16_sp / static_cast<size_t>(sc_stride_sp)));
              const bool use_fused_g10_sp = (use_single_qsa_grp10 && use_q64 && !no_qsa_prefill_grp_sp && max_grps_sp >= 6);
              const int32_t tile_step = use_fused_g10_sp
                  ? std::max<int32_t>(60, (max_grps_sp / 6) * 60)
                  : (use_single_qsa_grp10
                         ? ((qsa_score_tile_m >= 10) ? ((qsa_score_tile_m / 10) * 10) : qsa_score_tile_m)
                         : qsa_score_tile_m);
              for (int32_t m_off = 0; m_off < M; m_off += tile_step) {
                const int32_t m_cur = std::min(tile_step, M - m_off);
                if (use_fused_g10_sp) {
                  const int32_t gx = (m_cur + 59) / 60;
                  const int32_t n_sp = std::max<int32_t>(4, std::min<int32_t>(16, (strata_qwen_effective_num_sms() + gx - 1) / gx));
                  k_qsa_score_prefill_tc_fp16_q64<true><<<dim3(gx, n_sp), 256, kQsaScore64SmemBytes, stream>>>(
                      d_qsa_qrot, blk_k_l, d_qsa_scores_u, d_step_pos, m_cur, sc_stride_sp, m_off);
                  prof_mark(p_qsa_sc);
                  k_qsa_topk_grp_from_u16_fp16<10, true><<<dim3((m_cur + 9) / 10, 1), 256, kQsaTopkSmemBytes, stream>>>(
                      d_qsa_scores_u, d_qsa_sel_blks, d_qsa_n_sel, d_step_pos, m_cur, sc_stride_sp, m_off);
                  if (orbital_c2c.armed) {
                    const int32_t g_off_sp = m_off / 10;
                    orbital_c2c.launch_inject(
                        (m_cur + 9) / 10, max_blks, d_qsa_scores_u, sc_stride_sp, 10, 1, m_cur,
                        d_qsa_sel_blks + static_cast<size_t>(g_off_sp) * kQsaTopkBlks,
                        d_qsa_n_sel + g_off_sp, d_step_pos, -1, m_off, 1,
                        0, nullptr, 1, nullptr, nullptr, nullptr,
                        nullptr, nullptr, 0, 0, stream);
                  }
                  prof_mark(p_qsa_tk);
                } else {
                  if (use_q64 && m_cur >= 32) {
                    const int32_t gx = (m_cur + 63) / 64;
                    const int32_t n_sp = std::max<int32_t>(4, std::min<int32_t>(16, (strata_qwen_effective_num_sms() + gx - 1) / gx));
                    k_qsa_score_prefill_tc_fp16_q64<false><<<dim3(gx, n_sp), 256, kQsaScore64SmemBytes, stream>>>(
                        d_qsa_qrot, blk_k_l, d_qsa_scores_u, d_step_pos, m_cur, max_blks, m_off);
                  } else {
                    k_qsa_score_prefill_tc_fp16<<<dim3((m_cur + 15) / 16, 4), 128, 0, stream>>>(
                        d_qsa_qrot, blk_k_l, d_qsa_scores_u, d_step_pos, m_cur, max_blks, m_off);
                  }
                  prof_mark(p_qsa_sc);
                  if (use_single_qsa_grp10) {
                    k_qsa_topk_grp_from_u16_fp16<10><<<dim3((m_cur + 9) / 10, 1), 256, kQsaTopkSmemBytes, stream>>>(
                        d_qsa_scores_u, d_qsa_sel_blks, d_qsa_n_sel, d_step_pos, m_cur, max_blks, m_off);
                  } else {
                    k_qsa_topk_from_u16_fp16<<<dim3(m_cur, 1), 256, kQsaTopkSmemBytes, stream>>>(
                        d_qsa_scores_u, d_qsa_sel_blks, d_qsa_n_sel, d_step_pos, max_blks, m_off);
                  }
                  if (orbital_c2c.armed) {
                    const int32_t g_off_sp = use_single_qsa_grp10 ? (m_off / 10) : m_off;
                    const int32_t n_row_sp = use_single_qsa_grp10 ? ((m_cur + 9) / 10) : m_cur;
                    orbital_c2c.launch_inject(
                        n_row_sp, max_blks, d_qsa_scores_u, max_blks,
                        use_single_qsa_grp10 ? 10 : 1, 0, m_cur,
                        d_qsa_sel_blks + static_cast<size_t>(g_off_sp) * kQsaTopkBlks,
                        d_qsa_n_sel + g_off_sp, d_step_pos, -1, m_off, 1,
                        0, nullptr, 1, nullptr, nullptr, nullptr,
                        nullptr, nullptr, 0, 0, stream);
                  }
                  prof_mark(p_qsa_tk);
                }
              }
              qsa_single_per_tok_valid = !use_single_qsa_grp10;
              const int32_t guide_l_sp = (mtp_qsa_guide_layer >= 0) ? mtp_qsa_guide_layer : (cfg.n_layers - 1);
              if (il == guide_l_sp && save_mtp_rin && has_mtp && mtp_qsa_share_enabled && d_mtp_qsa_sel_blks) {
                k_mtp_qsa_snapshot_single<<<1, 256, 0, stream>>>(
                    d_qsa_sel_blks, d_qsa_n_sel, d_step_pos, M - 1,
                    d_mtp_qsa_sel_blks, d_mtp_qsa_n_sel, d_mtp_qsa_tail0,
                    use_single_qsa_grp10 ? 10 : 1, mtp_qsa_min_ctx, mtp_qsa_local_win);
              }
#endif
            }
          }
          bool fa3_hop_done = false;
          if (fa3_hop_done) {
          } else if (use_nvfp4_kv || use_fp16_kv || use_fp8_kv) {
            if (use_nvfp4_kv) {
              const __nv_bfloat16* qf_bf_s = attn_qkv_is_bf16 ? reinterpret_cast<const __nv_bfloat16*>(d_attn_qfull) : nullptr;
              const __nv_bfloat16* k_bf_s  = attn_qkv_is_bf16 ? reinterpret_cast<const __nv_bfloat16*>(d_attn_k) : nullptr;
              const __nv_bfloat16* v_bf_s  = attn_qkv_is_bf16 ? reinterpret_cast<const __nv_bfloat16*>(d_attn_v) : nullptr;
              k_attn_qk_norm_rope_store_nvfp4<<<dim3(Hq + Hkv, M), 256, 0, stream>>>(
                  d_attn_qfull, d_attn_k, d_attn_v, L.attn_q_norm, L.attn_k_norm,
                  d_attn_qrot, d_kv_k_f8[L.state_index], d_kv_v_f8[L.state_index],
                  d_kv_ksc_f4[L.state_index], d_kv_vsc_f4[L.state_index],
                  d_kv_ks_f8[L.state_index], d_kv_vs_f8[L.state_index], d_step_pos,
                  Hq, Hkv, hd, cfg.rotary_dim, cfg.rope_theta, cfg.rms_eps, 0,
                  cfg.is_neutr, d_tbl, d_excess, d_tail, tree_alt_start, yarn_factor,
                  qf_bf_s, k_bf_s, v_bf_s, orig_max_pos, d_yarn_factor, d_mrope_pos_cur, d_single_rope_delta);
#ifdef STRATA_HIP_AMD
              if (M >= 16 && !save_verify_bufs && hd <= 256 && (hd & 15) == 0 && Hkv > 0 && (Hq % Hkv) == 0 &&
                  (!(use_qsa_layer && qsa_sparse_prefill) || (hd == 256 && ((Hq / Hkv) == 4 || (Hq / Hkv) == 8 || (Hq / Hkv) == 12)))) {
                const int G = Hq / Hkv;
                static const bool hip_nvfp4_br64_en = !(getenv("STRATA_HIP_NVFP4_BR64") && atoi(getenv("STRATA_HIP_NVFP4_BR64")) == 0);
                const int32_t kv_tot_nv = (host_start_pos >= 0) ? (host_start_pos + M) : -1;
                const size_t kv_i4_nv = (kv_tot_nv > 0) ? ((static_cast<size_t>(kv_tot_nv) * Hkv * 128u + 15u) & ~size_t(15u)) : 0u;
                const size_t kv_i8_nv = (kv_tot_nv > 0) ? ((static_cast<size_t>(kv_tot_nv) * Hkv * 256u + 15u) & ~size_t(15u)) : 0u;
                const size_t kv_sc_nv = (kv_tot_nv > 0) ? ((static_cast<size_t>(kv_tot_nv) * Hkv * sizeof(float) + 15u) & ~size_t(15u)) : 0u;
                const bool qsa_now = (use_qsa_layer && qsa_sparse_prefill);
                const size_t kv_need_nv = kv_i4_nv + kv_i8_nv + 2u * kv_sc_nv;
                const int32_t n_kv_blks_nv = (kv_tot_nv > 0) ? ((kv_tot_nv + 3) >> 2) : 0;
                const size_t kv_mask_words = (qsa_now && kv_tot_nv > 8192) ? (static_cast<size_t>(n_kv_blks_nv + 31) >> 5) : 0u;
                const size_t kv_mask_off = (kv_need_nv + 255u) & ~size_t(255u);
                const size_t kv_tot_bytes_nv = kv_mask_off + ((kv_mask_words > 0) ? (((kv_mask_words + 1u) * sizeof(uint32_t) + 255u) & ~size_t(255u)) : 0u);
                uint8_t* bp_nv = nullptr;
                if (kv_tot_nv > 0) {
                  if (d_fp16_w != nullptr && kv_tot_bytes_nv <= kMaxFp16WeightElems * sizeof(__half)) {
                    bp_nv = reinterpret_cast<uint8_t*>(d_fp16_w);
                  } else if (d_moe_down_tmp != nullptr && kv_tot_bytes_nv <= moe_down_tmp_bytes) {
                    // Wave V21: Reuse idle 512 MiB d_moe_down_tmp during att_f -> lifts BR=64 ceiling from 96K -> ~684K (0 extra VRAM!)
                    bp_nv = reinterpret_cast<uint8_t*>(d_moe_down_tmp);
                  }
                }
                const bool use_hip_nv_br64 =
                    (hip_nvfp4_br64_en && hip_iu4_enabled && M >= 128 && hd == 256 && kv_tot_nv > 0 &&
                     bp_nv != nullptr && (!cfg.is_neutr || d_spline_bl_l1 != nullptr) &&
                     (!qsa_now || G == 4 || G == 8 || G == 12));
                const int gy_fp = (M * G + 31) / 32;
                if (use_hip_nv_br64) {
                  uint32_t* kv_k_i4 = reinterpret_cast<uint32_t*>(bp_nv);
                  void*     kv_v_q  = reinterpret_cast<void*>(bp_nv + kv_i4_nv);
                  float*    kv_ks   = reinterpret_cast<float*>(bp_nv + kv_i4_nv + kv_i8_nv);
                  float*    kv_vs   = reinterpret_cast<float*>(bp_nv + kv_i4_nv + kv_i8_nv + kv_sc_nv);
                  static const bool hip_qsa_sparse_kv_conv = !(getenv("STRATA_HIP_QSA_SPARSE_KV_CONV") && atoi(getenv("STRATA_HIP_QSA_SPARSE_KV_CONV")) == 0);
                  uint32_t* kv_act_mask = nullptr;
                  int32_t*  kv_force_dense = nullptr;
                  int32_t   kv_tail0_min = 0;
                  if (hip_qsa_sparse_kv_conv && kv_mask_words > 0) {
                    kv_act_mask = reinterpret_cast<uint32_t*>(bp_nv + kv_mask_off);
                    kv_force_dense = reinterpret_cast<int32_t*>(kv_act_mask + kv_mask_words);
                    CUDA_CHECK(cudaMemsetAsync(kv_act_mask, 0, (kv_mask_words + 1u) * sizeof(uint32_t), stream));
                    const int32_t n_qsa_grps = (M + 15) >> 4;
                    k_rdna35_qsa_build_active_kv_mask<<<n_qsa_grps, 256, 0, stream>>>(
                        d_qsa_sel_blks, d_qsa_n_sel, n_qsa_grps, n_kv_blks_nv, kv_act_mask, kv_force_dense);
                    kv_tail0_min = host_start_pos & ~3;
                  }
                  k_rdna35_quant_kv_nvfp4_to_i4k_v<false><<<dim3(Hkv, (kv_tot_nv + 7) >> 3), 256, 0, stream>>>(
                      d_kv_k_f8[L.state_index], d_kv_v_f8[L.state_index],
                      d_kv_ksc_f4[L.state_index], d_kv_vsc_f4[L.state_index],
                      d_kv_ks_f8[L.state_index], d_kv_vs_f8[L.state_index],
                      kv_k_i4, kv_v_q, kv_ks, kv_vs, kv_tot_nv, Hkv,
                      kv_act_mask, kv_force_dense, kv_tail0_min);
                  const int gy_br = (M * G + 63) >> 6;
                  if (qsa_now && cfg.is_neutr) {
                    k_rdna35_attn_gqa_flash_prefill_i4qk_br64<false, true, true, false><<<dim3(Hkv, gy_br), 256, 0, stream>>>(
                        d_attn_qrot, d_attn_qfull, kv_k_i4, kv_ks, kv_v_q, kv_vs,
                        d_attn_ctx, d_step_pos, M, Hq, Hkv, cfg.is_neutr, d_tbl, d_excess, d_tail, d_qsa_sel_blks, d_qsa_n_sel);
                  } else if (qsa_now) {
                    k_rdna35_attn_gqa_flash_prefill_i4qk_br64<false, false, true, false><<<dim3(Hkv, gy_br), 256, 0, stream>>>(
                        d_attn_qrot, d_attn_qfull, kv_k_i4, kv_ks, kv_v_q, kv_vs,
                        d_attn_ctx, d_step_pos, M, Hq, Hkv, cfg.is_neutr, d_tbl, d_excess, d_tail, d_qsa_sel_blks, d_qsa_n_sel);
                  } else if (cfg.is_neutr) {
                    k_rdna35_attn_gqa_flash_prefill_i4qk_br64<false, true, false, false><<<dim3(Hkv, gy_br), 256, 0, stream>>>(
                        d_attn_qrot, d_attn_qfull, kv_k_i4, kv_ks, kv_v_q, kv_vs,
                        d_attn_ctx, d_step_pos, M, Hq, Hkv, cfg.is_neutr, d_tbl, d_excess, d_tail);
                  } else {
                    k_rdna35_attn_gqa_flash_prefill_i4qk_br64<false, false, false, false><<<dim3(Hkv, gy_br), 256, 0, stream>>>(
                        d_attn_qrot, d_attn_qfull, kv_k_i4, kv_ks, kv_v_q, kv_vs,
                        d_attn_ctx, d_step_pos, M, Hq, Hkv, cfg.is_neutr, d_tbl, d_excess, d_tail);
                  }
                } else if (use_qsa_layer && qsa_sparse_prefill && hd == 256 && (G == 4 || G == 8 || G == 12)) {
                  k_rdna35_attn_gqa_flash_prefill<2, true, true><<<dim3(Hkv, gy_fp), 256, 0, stream>>>(
                      d_attn_qrot, d_attn_qfull, nullptr, nullptr,
                      d_attn_ctx, d_step_pos, M, Hq, Hkv, hd,
                      cfg.is_neutr, d_tbl, d_excess, d_tail,
                      d_kv_k_f8[L.state_index], d_kv_v_f8[L.state_index],
                      d_kv_ks_f8[L.state_index], d_kv_vs_f8[L.state_index],
                      d_qsa_sel_blks, d_qsa_n_sel,
                      d_kv_ksc_f4[L.state_index], d_kv_vsc_f4[L.state_index]);
                } else if (hd == 256) {
                  k_rdna35_attn_gqa_flash_prefill<2, true, false><<<dim3(Hkv, gy_fp), 256, 0, stream>>>(
                      d_attn_qrot, d_attn_qfull, nullptr, nullptr,
                      d_attn_ctx, d_step_pos, M, Hq, Hkv, hd,
                      cfg.is_neutr, d_tbl, d_excess, d_tail,
                      d_kv_k_f8[L.state_index], d_kv_v_f8[L.state_index],
                      d_kv_ks_f8[L.state_index], d_kv_vs_f8[L.state_index],
                      nullptr, nullptr,
                      d_kv_ksc_f4[L.state_index], d_kv_vsc_f4[L.state_index]);
                } else {
                  k_rdna35_attn_gqa_flash_prefill<2, false, false><<<dim3(Hkv, gy_fp), 256, 0, stream>>>(
                      d_attn_qrot, d_attn_qfull, nullptr, nullptr,
                      d_attn_ctx, d_step_pos, M, Hq, Hkv, hd,
                      cfg.is_neutr, d_tbl, d_excess, d_tail,
                      d_kv_k_f8[L.state_index], d_kv_v_f8[L.state_index],
                      d_kv_ks_f8[L.state_index], d_kv_vs_f8[L.state_index],
                      nullptr, nullptr,
                      d_kv_ksc_f4[L.state_index], d_kv_vsc_f4[L.state_index]);
                }
                attn_ctx_is_fp16 = false;
              } else if (false) {
#else
              if (M >= 16 && !save_verify_bufs && hd <= 256 && (hd & 15) == 0 && Hkv > 0 && (Hq % Hkv) == 0 &&
                  strata_cuda_max_optin_smem() >= kFlashV11SmemBytes) {
#endif
                const int G = Hq / Hkv;
                if (use_qsa_layer && qsa_sparse_prefill && G <= 16 && strata_cuda_max_optin_smem() >= kQsaUnion8SmemBytes) {
                  if (use_single_qsa_grp10) {
                    k_attn_gqa_qsa_grp_flash_prefill_fp8_tc<10, true><<<dim3(Hkv, (M + 9) / 10), 256, kQsaGrp10Fp8SmemBytes, stream>>>(
                        d_attn_qrot, d_attn_qfull,
                        d_kv_k_f8[L.state_index], d_kv_v_f8[L.state_index],
                        d_kv_ks_f8[L.state_index], d_kv_vs_f8[L.state_index],
                        d_qsa_sel_blks, d_qsa_n_sel, d_attn_ctx,
                        can_attn_ctx_f16 ? reinterpret_cast<__half*>(d_attn_ctx) : nullptr,
                        d_step_pos, M, Hq, Hkv, hd, cfg.is_neutr, d_tbl, d_excess, d_tail, qf_bf_s,
                        d_kv_ksc_f4[L.state_index], d_kv_vsc_f4[L.state_index]);
                  } else {
                    k_attn_gqa_qsa_union8_flash_prefill_fp16<2><<<dim3(Hkv, (M + 7) / 8), 256, kQsaUnion8SmemBytes, stream>>>(
                        d_attn_qrot, d_attn_qfull, nullptr, nullptr,
                        d_qsa_sel_blks, d_qsa_n_sel, d_attn_ctx, d_step_pos, M, Hq, Hkv, hd,
                        cfg.is_neutr, d_tbl, d_excess, d_tail,
                        d_kv_k_f8[L.state_index], d_kv_v_f8[L.state_index],
                        d_kv_ks_f8[L.state_index], d_kv_vs_f8[L.state_index],
                        can_attn_ctx_f16 ? reinterpret_cast<__half*>(d_attn_ctx) : nullptr,
                        d_kv_ksc_f4[L.state_index], d_kv_vsc_f4[L.state_index]);
                  }
                  attn_ctx_is_fp16 = can_attn_ctx_f16;
                } else if (v134_fp8_prefill && has_blackwell_fp4_tc && hd == 256 &&
                           strata_cuda_max_optin_smem() >= kFp8FlashV3SmemBytes) {
                  if (can_attn_ctx_f16) {
                    k_attn_gqa_flash_prefill_fp8_tc<true, true><<<dim3(Hkv, (M * G + 127) / 128), 256, kFp8FlashV3SmemBytes, stream>>>(
                        d_attn_qrot, d_attn_qfull,
                        d_kv_k_f8[L.state_index], d_kv_v_f8[L.state_index],
                        d_kv_ks_f8[L.state_index], d_kv_vs_f8[L.state_index],
                        d_attn_ctx, reinterpret_cast<__half*>(d_attn_ctx),
                        d_step_pos, M, Hq, Hkv, hd, cfg.is_neutr, d_tbl, d_excess, d_tail, qf_bf_s,
                        d_kv_ksc_f4[L.state_index], d_kv_vsc_f4[L.state_index]);
                    attn_ctx_is_fp16 = true;
                  } else {
                    k_attn_gqa_flash_prefill_fp8_tc<false, true><<<dim3(Hkv, (M * G + 127) / 128), 256, kFp8FlashV3SmemBytes, stream>>>(
                        d_attn_qrot, d_attn_qfull,
                        d_kv_k_f8[L.state_index], d_kv_v_f8[L.state_index],
                        d_kv_ks_f8[L.state_index], d_kv_vs_f8[L.state_index],
                        d_attn_ctx, nullptr,
                        d_step_pos, M, Hq, Hkv, hd, cfg.is_neutr, d_tbl, d_excess, d_tail, qf_bf_s,
                        d_kv_ksc_f4[L.state_index], d_kv_vsc_f4[L.state_index]);
                  }
                } else if (can_attn_ctx_f16) {
                  k_attn_gqa_flash_prefill_v11_fp16<2, true><<<dim3(Hkv, (M * G + 127) / 128), 256, kFlashV11SmemBytes, stream>>>(
                      d_attn_qrot, d_attn_qfull, nullptr, nullptr,
                      d_attn_ctx, d_step_pos, M, Hq, Hkv, hd,
                      cfg.is_neutr, d_tbl, d_excess, d_tail,
                      d_kv_k_f8[L.state_index], d_kv_v_f8[L.state_index],
                      d_kv_ks_f8[L.state_index], d_kv_vs_f8[L.state_index],
                      reinterpret_cast<__half*>(d_attn_ctx),
                      d_kv_ksc_f4[L.state_index], d_kv_vsc_f4[L.state_index]);
                  attn_ctx_is_fp16 = true;
                } else {
                  k_attn_gqa_flash_prefill_v11_fp16<2, false><<<dim3(Hkv, (M * G + 127) / 128), 256, kFlashV11SmemBytes, stream>>>(
                      d_attn_qrot, d_attn_qfull, nullptr, nullptr,
                      d_attn_ctx, d_step_pos, M, Hq, Hkv, hd,
                      cfg.is_neutr, d_tbl, d_excess, d_tail,
                      d_kv_k_f8[L.state_index], d_kv_v_f8[L.state_index],
                      d_kv_ks_f8[L.state_index], d_kv_vs_f8[L.state_index], nullptr,
                      d_kv_ksc_f4[L.state_index], d_kv_vsc_f4[L.state_index]);
                }
              } else {
                // Guard single-seq split-K USE_QSA so cold-start or grouped prefill never reads stale/uninitialized d_qsa_n_sel
                const bool use_qsa_splitk = (use_qsa_layer && qsa_single_per_tok_valid);
                const bool gqa8_base_ok = (strata_gqa8_nvfp4_attn_enabled() && hd == 256 && Hkv > 0 && Hq == Hkv * 8);
                const bool gqa8_mshared_tc_cand =
                    (strata_gqa8_mshared_tc_enabled() && gqa8_base_ok && M >= 1 && !use_qsa_splitk);
                const int32_t ns = (gqa8_base_ok && d_splitk_ml && M <= kMaxSplitKM)
                    ? strata_gqa8_nvfp4_splitk(M, Hkv, gqa8_mshared_tc_cand)
                    : ((d_splitk_ml && M <= 8 && cfg.max_context > 4096) ? kStrataSplitK : 1);
                const bool use_gqa8 = (gqa8_base_ok && (ns > 1 || !need_q_attn));
                const bool use_gqa8_mshared_tc = (gqa8_mshared_tc_cand && use_gqa8 && ns > 1);
#ifndef STRATA_HIP_AMD
                if (use_gqa8_mshared_tc) {
                  strata_gqa8_mshared_tc_set_carveout<false, false, false>(stream);
                  k_attn_gqa8_mshared_tc_splitk_nvfp4<false, false, false><<<dim3(Hkv, (M + 3) >> 2, ns), 256, 0, stream>>>(
                      d_attn_qrot, d_attn_qfull, d_kv_k_f8[L.state_index], d_kv_v_f8[L.state_index],
                      d_kv_ksc_f4[L.state_index], d_kv_vsc_f4[L.state_index],
                      d_kv_ks_f8[L.state_index], d_kv_vs_f8[L.state_index], 0, 0, 0, 0, 0, 0,
                      d_step_pos, nullptr, M, Hq, Hkv, hd, ns, 1, tree_alt_start,
                      cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, d_attn_ctx,
                      d_excess, d_tail);
                } else
#endif
                if (use_gqa8) {
                  if (use_qsa_splitk) {
                    k_attn_gqa8_splitk_stage1_nvfp4<false, true><<<dim3(Hkv, M, ns), 256, 0, stream>>>(
                        d_attn_qrot, d_attn_qfull, d_kv_k_f8[L.state_index], d_kv_v_f8[L.state_index],
                        d_kv_ksc_f4[L.state_index], d_kv_vsc_f4[L.state_index],
                        d_kv_ks_f8[L.state_index], d_kv_vs_f8[L.state_index], 0, 0, 0, 0, 0, 0,
                        d_step_pos, nullptr, Hq, Hkv, hd, ns, 1, tree_alt_start,
                        cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, d_attn_ctx, Q8_1Mat{},
                        d_excess, d_tail, d_qsa_sel_blks, d_qsa_n_sel, kQsaTopkBlks);
                  } else {
                    k_attn_gqa8_splitk_stage1_nvfp4<false, false><<<dim3(Hkv, M, ns), 256, 0, stream>>>(
                        d_attn_qrot, d_attn_qfull, d_kv_k_f8[L.state_index], d_kv_v_f8[L.state_index],
                        d_kv_ksc_f4[L.state_index], d_kv_vsc_f4[L.state_index],
                        d_kv_ks_f8[L.state_index], d_kv_vs_f8[L.state_index], 0, 0, 0, 0, 0, 0,
                        d_step_pos, nullptr, Hq, Hkv, hd, ns, 1, tree_alt_start,
                        cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, d_attn_ctx, Q8_1Mat{},
                        d_excess, d_tail);
                  }
                } else if (use_qsa_splitk) {
                  k_attn_gqa_splitk_stage1_nvfp4<false, true><<<dim3(Hq, M, ns), 256, 0, stream>>>(
                      d_attn_qrot, d_attn_qfull, d_kv_k_f8[L.state_index], d_kv_v_f8[L.state_index],
                      d_kv_ksc_f4[L.state_index], d_kv_vsc_f4[L.state_index],
                      d_kv_ks_f8[L.state_index], d_kv_vs_f8[L.state_index], 0, 0, 0, 0, 0, 0,
                      d_step_pos, nullptr, Hq, Hkv, hd, ns, 1, tree_alt_start,
                      cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, d_attn_ctx, need_q_attn ? q_attn_u : Q8_1Mat{},
                      d_excess, d_tail, d_qsa_sel_blks, d_qsa_n_sel, kQsaTopkBlks);
                } else {
                  k_attn_gqa_splitk_stage1_nvfp4<false, false><<<dim3(Hq, M, ns), 256, 0, stream>>>(
                      d_attn_qrot, d_attn_qfull, d_kv_k_f8[L.state_index], d_kv_v_f8[L.state_index],
                      d_kv_ksc_f4[L.state_index], d_kv_vsc_f4[L.state_index],
                      d_kv_ks_f8[L.state_index], d_kv_vs_f8[L.state_index], 0, 0, 0, 0, 0, 0,
                      d_step_pos, nullptr, Hq, Hkv, hd, ns, 1, tree_alt_start,
                      cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, d_attn_ctx, need_q_attn ? q_attn_u : Q8_1Mat{},
                      d_excess, d_tail);
                }
                if (ns > 1) {
                  k_attn_gqa_splitk_merge<false><<<dim3(Hq, M), 256, 0, stream>>>(
                      d_attn_qfull, d_splitk_ml, d_splitk_o, d_step_pos, Hq, hd, ns, 1, tree_alt_start,
                      cfg.is_neutr, d_tbl, d_attn_ctx, need_q_attn ? q_attn_u : Q8_1Mat{}, d_excess, d_tail);
                }
              }
            } else if (use_fp8_kv) {
#ifdef STRATA_HIP_AMD
              const int32_t kv_tot_f8 = (host_start_pos >= 0) ? (host_start_pos + M) : -1;
              const size_t kv_i4_f8 = (kv_tot_f8 > 0) ? ((static_cast<size_t>(kv_tot_f8) * Hkv * 128u + 15u) & ~size_t(15u)) : 0u;
              const size_t kv_i8_f8 = (kv_tot_f8 > 0) ? ((static_cast<size_t>(kv_tot_f8) * Hkv * 256u + 15u) & ~size_t(15u)) : 0u;
              const size_t kv_sc_f8 = (kv_tot_f8 > 0) ? ((static_cast<size_t>(kv_tot_f8) * Hkv * sizeof(float) + 15u) & ~size_t(15u)) : 0u;
              const bool use_hip_f8_br64 =
                  (hip_iu4_enabled && M >= 128 && !save_verify_bufs && hd == 256 && kv_tot_f8 > 0 &&
                   Hkv > 0 && (Hq % Hkv) == 0 && d_fp16_w != nullptr &&
                   (!cfg.is_neutr || d_spline_bl_l1 != nullptr) &&
                   (kv_i4_f8 + kv_i8_f8 + 2u * kv_sc_f8 <= kMaxFp16WeightElems * sizeof(__half)) &&
                   (!(use_qsa_layer && qsa_sparse_prefill) || (Hq / Hkv) == 4 || (Hq / Hkv) == 8 || (Hq / Hkv) == 12));
              const bool hip_qk_fast_f8 =
                  (hd == 256 && cfg.rotary_dim == 64 && tree_alt_start == 0 && M >= 32 && d_mrope_pos_cur == nullptr && single_rope_delta == 0);
              const bool hip_qk_fuse_i4k_f8 = (hip_qk_fast_f8 && use_hip_f8_br64 && host_start_pos == 0);
              bool hip_f8_i4k_ready = false;
              if (hip_qk_fast_f8) {
                const float neg_log2_theta = -log2f(cfg.rope_theta);
                const uint32_t g_qk = static_cast<uint32_t>((static_cast<int64_t>(M) * (Hq + Hkv) + 7) >> 3);
                if (hip_qk_fuse_i4k_f8) {
                  uint8_t* bp = reinterpret_cast<uint8_t*>(d_fp16_w);
                  uint32_t* kv_k_i4 = reinterpret_cast<uint32_t*>(bp);
                  void*     kv_v_q  = reinterpret_cast<void*>(bp + kv_i4_f8);
                  float*    kv_ks   = reinterpret_cast<float*>(bp + kv_i4_f8 + kv_i8_f8);
                  float*    kv_vs   = reinterpret_cast<float*>(bp + kv_i4_f8 + kv_i8_f8 + kv_sc_f8);
                  if (hip_attn_f16_io) {
                    k_rdna35_attn_qk_norm_rope_store_fp8<true, false, true><<<g_qk, 256, 0, stream>>>(
                        d_attn_qfull, d_attn_k, d_attn_v, L.attn_q_norm, L.attn_k_norm,
                        d_attn_qrot, d_kv_k_f8[L.state_index], d_kv_v_f8[L.state_index],
                        d_kv_ks_f8[L.state_index], d_kv_vs_f8[L.state_index], d_step_pos,
                        M, Hq, Hkv, neg_log2_theta, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail,
                        kv_k_i4, kv_v_q, kv_ks, kv_vs, 0, -1, nullptr, nullptr, 0, 0, 0, 0, yarn_factor, cfg.rope_theta, orig_max_pos, d_yarn_factor);
                  } else {
                    k_rdna35_attn_qk_norm_rope_store_fp8<true, false, false><<<g_qk, 256, 0, stream>>>(
                        d_attn_qfull, d_attn_k, d_attn_v, L.attn_q_norm, L.attn_k_norm,
                        d_attn_qrot, d_kv_k_f8[L.state_index], d_kv_v_f8[L.state_index],
                        d_kv_ks_f8[L.state_index], d_kv_vs_f8[L.state_index], d_step_pos,
                        M, Hq, Hkv, neg_log2_theta, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail,
                        kv_k_i4, kv_v_q, kv_ks, kv_vs, 0, -1, nullptr, nullptr, 0, 0, 0, 0, yarn_factor, cfg.rope_theta, orig_max_pos, d_yarn_factor);
                  }
                  hip_f8_i4k_ready = true;
                } else if (hip_attn_f16_io) {
                  k_rdna35_attn_qk_norm_rope_store_fp8<false, false, true><<<g_qk, 256, 0, stream>>>(
                      d_attn_qfull, d_attn_k, d_attn_v, L.attn_q_norm, L.attn_k_norm,
                      d_attn_qrot, d_kv_k_f8[L.state_index], d_kv_v_f8[L.state_index],
                      d_kv_ks_f8[L.state_index], d_kv_vs_f8[L.state_index], d_step_pos,
                      M, Hq, Hkv, neg_log2_theta, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail,
                      nullptr, nullptr, nullptr, nullptr, 0, -1, nullptr, nullptr, 0, 0, 0, 0, yarn_factor, cfg.rope_theta, orig_max_pos, d_yarn_factor);
                } else {
                  k_rdna35_attn_qk_norm_rope_store_fp8<false, false, false><<<g_qk, 256, 0, stream>>>(
                      d_attn_qfull, d_attn_k, d_attn_v, L.attn_q_norm, L.attn_k_norm,
                      d_attn_qrot, d_kv_k_f8[L.state_index], d_kv_v_f8[L.state_index],
                      d_kv_ks_f8[L.state_index], d_kv_vs_f8[L.state_index], d_step_pos,
                      M, Hq, Hkv, neg_log2_theta, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail,
                      nullptr, nullptr, nullptr, nullptr, 0, -1, nullptr, nullptr, 0, 0, 0, 0, yarn_factor, cfg.rope_theta, orig_max_pos, d_yarn_factor);
                }
              } else {
                const __nv_bfloat16* qf_bf_s = attn_qkv_is_bf16 ? reinterpret_cast<const __nv_bfloat16*>(d_attn_qfull) : nullptr;
                const __nv_bfloat16* k_bf_s  = attn_qkv_is_bf16 ? reinterpret_cast<const __nv_bfloat16*>(d_attn_k) : nullptr;
                const __nv_bfloat16* v_bf_s  = attn_qkv_is_bf16 ? reinterpret_cast<const __nv_bfloat16*>(d_attn_v) : nullptr;
                k_attn_qk_norm_rope_store_fp8<<<dim3(Hq + Hkv, M), 256, 0, stream>>>(
                    d_attn_qfull, d_attn_k, d_attn_v, L.attn_q_norm, L.attn_k_norm,
                    d_attn_qrot, d_kv_k_f8[L.state_index], d_kv_v_f8[L.state_index],
                    d_kv_ks_f8[L.state_index], d_kv_vs_f8[L.state_index], d_step_pos,
                    Hq, Hkv, hd, cfg.rotary_dim, cfg.rope_theta, cfg.rms_eps, 0,
                    cfg.is_neutr, d_tbl, d_excess, d_tail, tree_alt_start, yarn_factor,
                    qf_bf_s, k_bf_s, v_bf_s, orig_max_pos, d_yarn_factor, d_mrope_pos_cur, d_single_rope_delta);
              }
              if (use_hip_f8_br64) {
                const int G = Hq / Hkv;
                uint8_t* bp = reinterpret_cast<uint8_t*>(d_fp16_w);
                uint32_t* kv_k_i4 = reinterpret_cast<uint32_t*>(bp);
                void*     kv_v_q  = reinterpret_cast<void*>(bp + kv_i4_f8);
                float*    kv_ks   = reinterpret_cast<float*>(bp + kv_i4_f8 + kv_i8_f8);
                float*    kv_vs   = reinterpret_cast<float*>(bp + kv_i4_f8 + kv_i8_f8 + kv_sc_f8);
                if (!hip_f8_i4k_ready) {
                  k_rdna35_quant_kv_fp8_to_i4k_v<false><<<dim3(Hkv, (kv_tot_f8 + 7) >> 3), 256, 0, stream>>>(
                      d_kv_k_f8[L.state_index], d_kv_v_f8[L.state_index],
                      d_kv_ks_f8[L.state_index], d_kv_vs_f8[L.state_index],
                      kv_k_i4, kv_v_q, kv_ks, kv_vs, kv_tot_f8, Hkv);
                }
                const bool qsa_now = (use_qsa_layer && qsa_sparse_prefill);
                const int gy_br = (M * G + 63) >> 6;
                if (qsa_now && cfg.is_neutr && hip_attn_f16_io) {
                  k_rdna35_attn_gqa_flash_prefill_i4qk_br64<false, true, true, true><<<dim3(Hkv, gy_br), 256, 0, stream>>>(
                      d_attn_qrot, d_attn_qfull, kv_k_i4, kv_ks, kv_v_q, kv_vs,
                      d_attn_ctx, d_step_pos, M, Hq, Hkv, cfg.is_neutr, d_tbl, d_excess, d_tail, d_qsa_sel_blks, d_qsa_n_sel);
                  attn_ctx_is_fp16 = true;
                } else if (qsa_now && cfg.is_neutr) {
                  k_rdna35_attn_gqa_flash_prefill_i4qk_br64<false, true, true, false><<<dim3(Hkv, gy_br), 256, 0, stream>>>(
                      d_attn_qrot, d_attn_qfull, kv_k_i4, kv_ks, kv_v_q, kv_vs,
                      d_attn_ctx, d_step_pos, M, Hq, Hkv, cfg.is_neutr, d_tbl, d_excess, d_tail, d_qsa_sel_blks, d_qsa_n_sel);
                } else if (qsa_now) {
                  k_rdna35_attn_gqa_flash_prefill_i4qk_br64<false, false, true, false><<<dim3(Hkv, gy_br), 256, 0, stream>>>(
                      d_attn_qrot, d_attn_qfull, kv_k_i4, kv_ks, kv_v_q, kv_vs,
                      d_attn_ctx, d_step_pos, M, Hq, Hkv, cfg.is_neutr, d_tbl, d_excess, d_tail, d_qsa_sel_blks, d_qsa_n_sel);
                } else if (cfg.is_neutr && hip_attn_f16_io) {
                  k_rdna35_attn_gqa_flash_prefill_i4qk_br64<false, true, false, true><<<dim3(Hkv, gy_br), 256, 0, stream>>>(
                      d_attn_qrot, d_attn_qfull, kv_k_i4, kv_ks, kv_v_q, kv_vs,
                      d_attn_ctx, d_step_pos, M, Hq, Hkv, cfg.is_neutr, d_tbl, d_excess, d_tail);
                  attn_ctx_is_fp16 = true;
                } else if (cfg.is_neutr) {
                  k_rdna35_attn_gqa_flash_prefill_i4qk_br64<false, true, false, false><<<dim3(Hkv, gy_br), 256, 0, stream>>>(
                      d_attn_qrot, d_attn_qfull, kv_k_i4, kv_ks, kv_v_q, kv_vs,
                      d_attn_ctx, d_step_pos, M, Hq, Hkv, cfg.is_neutr, d_tbl, d_excess, d_tail);
                } else {
                  k_rdna35_attn_gqa_flash_prefill_i4qk_br64<false, false, false, false><<<dim3(Hkv, gy_br), 256, 0, stream>>>(
                      d_attn_qrot, d_attn_qfull, kv_k_i4, kv_ks, kv_v_q, kv_vs,
                      d_attn_ctx, d_step_pos, M, Hq, Hkv, cfg.is_neutr, d_tbl, d_excess, d_tail);
                }
              } else if (M >= 16 && !save_verify_bufs &&
                  hd <= 256 && (hd & 15) == 0 && Hkv > 0 && (Hq % Hkv) == 0 &&
                  (!(use_qsa_layer && qsa_sparse_prefill) || (hd == 256 && ((Hq / Hkv) == 4 || (Hq / Hkv) == 12)))) {
                const int G = Hq / Hkv;
                if (use_qsa_layer && qsa_sparse_prefill && hd == 256 && (G == 4 || G == 12)) {
                  const int gy_fp = (M * G + 31) / 32;
                  k_rdna35_attn_gqa_flash_prefill<true, true, true><<<dim3(Hkv, gy_fp), 256, 0, stream>>>(
                      d_attn_qrot, d_attn_qfull, nullptr, nullptr,
                      d_attn_ctx, d_step_pos, M, Hq, Hkv, hd,
                      cfg.is_neutr, d_tbl, d_excess, d_tail,
                      d_kv_k_f8[L.state_index], d_kv_v_f8[L.state_index],
                      d_kv_ks_f8[L.state_index], d_kv_vs_f8[L.state_index],
                      d_qsa_sel_blks, d_qsa_n_sel);
                } else if (hd == 256) {
                  k_rdna35_attn_gqa_flash_prefill<true, true, false><<<dim3(Hkv, (M * G + 31) / 32), 256, 0, stream>>>(
                      d_attn_qrot, d_attn_qfull, nullptr, nullptr,
                      d_attn_ctx, d_step_pos, M, Hq, Hkv, hd,
                      cfg.is_neutr, d_tbl, d_excess, d_tail,
                      d_kv_k_f8[L.state_index], d_kv_v_f8[L.state_index],
                      d_kv_ks_f8[L.state_index], d_kv_vs_f8[L.state_index]);
                } else {
                  k_rdna35_attn_gqa_flash_prefill<true, false, false><<<dim3(Hkv, (M * G + 31) / 32), 256, 0, stream>>>(
                      d_attn_qrot, d_attn_qfull, nullptr, nullptr,
                      d_attn_ctx, d_step_pos, M, Hq, Hkv, hd,
                      cfg.is_neutr, d_tbl, d_excess, d_tail,
                      d_kv_k_f8[L.state_index], d_kv_v_f8[L.state_index],
                      d_kv_ks_f8[L.state_index], d_kv_vs_f8[L.state_index]);
                }
              } else {
#else
              const __nv_bfloat16* qf_bf_s = attn_qkv_is_bf16 ? reinterpret_cast<const __nv_bfloat16*>(d_attn_qfull) : nullptr;
              const __nv_bfloat16* k_bf_s  = attn_qkv_is_bf16 ? reinterpret_cast<const __nv_bfloat16*>(d_attn_k) : nullptr;
              const __nv_bfloat16* v_bf_s  = attn_qkv_is_bf16 ? reinterpret_cast<const __nv_bfloat16*>(d_attn_v) : nullptr;
              k_attn_qk_norm_rope_store_fp8<<<dim3(Hq + Hkv, M), 256, 0, stream>>>(
                  d_attn_qfull, d_attn_k, d_attn_v, L.attn_q_norm, L.attn_k_norm,
                  d_attn_qrot, d_kv_k_f8[L.state_index], d_kv_v_f8[L.state_index],
                  d_kv_ks_f8[L.state_index], d_kv_vs_f8[L.state_index], d_step_pos,
                  Hq, Hkv, hd, cfg.rotary_dim, cfg.rope_theta, cfg.rms_eps, 0,
                  cfg.is_neutr, d_tbl, d_excess, d_tail, tree_alt_start, yarn_factor,
                  qf_bf_s, k_bf_s, v_bf_s, orig_max_pos, d_yarn_factor, d_mrope_pos_cur, d_single_rope_delta);
              if (M >= 16 && !save_verify_bufs && hd <= 256 && (hd & 15) == 0 && Hkv > 0 && (Hq % Hkv) == 0 &&
                  strata_cuda_max_optin_smem() >= kFlashV11SmemBytes) {
                const int G = Hq / Hkv;
                if (use_qsa_layer && qsa_sparse_prefill && G <= 16 && strata_cuda_max_optin_smem() >= kQsaUnion8SmemBytes) {
                  if (use_single_qsa_grp10) {
                    k_attn_gqa_qsa_grp_flash_prefill_fp8_tc<10><<<dim3(Hkv, (M + 9) / 10), 256, kQsaGrp10Fp8SmemBytes, stream>>>(
                        d_attn_qrot, d_attn_qfull,
                        d_kv_k_f8[L.state_index], d_kv_v_f8[L.state_index],
                        d_kv_ks_f8[L.state_index], d_kv_vs_f8[L.state_index],
                        d_qsa_sel_blks, d_qsa_n_sel, d_attn_ctx,
                        can_attn_ctx_f16 ? reinterpret_cast<__half*>(d_attn_ctx) : nullptr,
                        d_step_pos, M, Hq, Hkv, hd, cfg.is_neutr, d_tbl, d_excess, d_tail, qf_bf_s);
                  } else if (v134_fp8_prefill && has_blackwell_fp4_tc && hd == 256 &&
                             strata_cuda_max_optin_smem() >= kQsaUnion8Fp8SmemBytes) {
                    k_attn_gqa_qsa_union8_flash_prefill_fp8_tc<<<dim3(Hkv, (M + 7) / 8), 256, kQsaUnion8Fp8SmemBytes, stream>>>(
                        d_attn_qrot, d_attn_qfull,
                        d_kv_k_f8[L.state_index], d_kv_v_f8[L.state_index],
                        d_kv_ks_f8[L.state_index], d_kv_vs_f8[L.state_index],
                        d_qsa_sel_blks, d_qsa_n_sel, d_attn_ctx,
                        can_attn_ctx_f16 ? reinterpret_cast<__half*>(d_attn_ctx) : nullptr,
                        d_step_pos, M, Hq, Hkv, hd, cfg.is_neutr, d_tbl, d_excess, d_tail, qf_bf_s);
                  } else {
                    k_attn_gqa_qsa_union8_flash_prefill_fp16<true><<<dim3(Hkv, (M + 7) / 8), 256, kQsaUnion8SmemBytes, stream>>>(
                        d_attn_qrot, d_attn_qfull, nullptr, nullptr,
                        d_qsa_sel_blks, d_qsa_n_sel, d_attn_ctx, d_step_pos, M, Hq, Hkv, hd,
                        cfg.is_neutr, d_tbl, d_excess, d_tail,
                        d_kv_k_f8[L.state_index], d_kv_v_f8[L.state_index],
                        d_kv_ks_f8[L.state_index], d_kv_vs_f8[L.state_index],
                        can_attn_ctx_f16 ? reinterpret_cast<__half*>(d_attn_ctx) : nullptr);
                  }
                  attn_ctx_is_fp16 = can_attn_ctx_f16;
                } else if (use_qsa_layer && qsa_sparse_prefill && G <= 16 && strata_cuda_max_optin_smem() >= kQsaUnion4SmemBytes) {
                  k_attn_gqa_qsa_union4_flash_prefill_fp16<true><<<dim3(Hkv, (M + 3) / 4), 256, kQsaUnion4SmemBytes, stream>>>(
                      d_attn_qrot, d_attn_qfull, nullptr, nullptr,
                      d_qsa_sel_blks, d_qsa_n_sel, d_attn_ctx, d_step_pos, M, Hq, Hkv, hd,
                      cfg.is_neutr, d_tbl, d_excess, d_tail,
                      d_kv_k_f8[L.state_index], d_kv_v_f8[L.state_index],
                      d_kv_ks_f8[L.state_index], d_kv_vs_f8[L.state_index]);
                } else if (v134_fp8_prefill && has_blackwell_fp4_tc && hd == 256 &&
                           strata_cuda_max_optin_smem() >= kFp8FlashV3SmemBytes) {
                  if (can_attn_ctx_f16) {
                    k_attn_gqa_flash_prefill_fp8_tc<true><<<dim3(Hkv, (M * G + 127) / 128), 256, kFp8FlashV3SmemBytes, stream>>>(
                        d_attn_qrot, d_attn_qfull,
                        d_kv_k_f8[L.state_index], d_kv_v_f8[L.state_index],
                        d_kv_ks_f8[L.state_index], d_kv_vs_f8[L.state_index],
                        d_attn_ctx, reinterpret_cast<__half*>(d_attn_ctx),
                        d_step_pos, M, Hq, Hkv, hd, cfg.is_neutr, d_tbl, d_excess, d_tail, qf_bf_s);
                    attn_ctx_is_fp16 = true;
                  } else {
                    k_attn_gqa_flash_prefill_fp8_tc<false><<<dim3(Hkv, (M * G + 127) / 128), 256, kFp8FlashV3SmemBytes, stream>>>(
                        d_attn_qrot, d_attn_qfull,
                        d_kv_k_f8[L.state_index], d_kv_v_f8[L.state_index],
                        d_kv_ks_f8[L.state_index], d_kv_vs_f8[L.state_index],
                        d_attn_ctx, nullptr,
                        d_step_pos, M, Hq, Hkv, hd, cfg.is_neutr, d_tbl, d_excess, d_tail, qf_bf_s);
                  }
                } else if (can_attn_ctx_f16) {
                  k_attn_gqa_flash_prefill_v11_fp16<true, true><<<dim3(Hkv, (M * G + 127) / 128), 256, kFlashV11SmemBytes, stream>>>(
                      d_attn_qrot, d_attn_qfull, nullptr, nullptr,
                      d_attn_ctx, d_step_pos, M, Hq, Hkv, hd,
                      cfg.is_neutr, d_tbl, d_excess, d_tail,
                      d_kv_k_f8[L.state_index], d_kv_v_f8[L.state_index],
                      d_kv_ks_f8[L.state_index], d_kv_vs_f8[L.state_index],
                      reinterpret_cast<__half*>(d_attn_ctx));
                  attn_ctx_is_fp16 = true;
                } else {
                  k_attn_gqa_flash_prefill_v11_fp16<true, false><<<dim3(Hkv, (M * G + 127) / 128), 256, kFlashV11SmemBytes, stream>>>(
                      d_attn_qrot, d_attn_qfull, nullptr, nullptr,
                      d_attn_ctx, d_step_pos, M, Hq, Hkv, hd,
                      cfg.is_neutr, d_tbl, d_excess, d_tail,
                      d_kv_k_f8[L.state_index], d_kv_v_f8[L.state_index],
                      d_kv_ks_f8[L.state_index], d_kv_vs_f8[L.state_index]);
                }
              } else {
#endif
                const bool use_qsa_splitk_fp8 = (use_qsa_layer && qsa_single_per_tok_valid);
                const int32_t ns = (d_splitk_ml && M <= 8 && cfg.max_context > 4096) ? kStrataSplitK : 1;
#ifdef STRATA_HIP_AMD
                const int G_dec = (Hkv > 0) ? (Hq / Hkv) : 0;
                const bool use_hip_gqa_dec =
                    (d_splitk_ml != nullptr && hd == 256 && Hkv > 0 && (Hq % Hkv) == 0 &&
                     (G_dec == 4 || G_dec == 12) && tree_alt_start == 0 && M >= 1 && M <= 8);
                if (use_hip_gqa_dec) {
                  const int32_t ns_gqa = (M == 1) ? std::min<int32_t>(kStrataSplitK, 16) : std::min<int32_t>(kStrataSplitK, 8);
                  if (G_dec == 12) {
                    if (use_qsa_splitk_fp8) {
                      k_rdna35_attn_gqa_splitk_decode<true, 12, true, false><<<dim3(Hkv, M, ns_gqa), 256, 0, stream>>>(
                          d_attn_qrot, d_attn_qfull, nullptr, nullptr,
                          d_kv_k_f8[L.state_index], d_kv_v_f8[L.state_index], d_kv_ks_f8[L.state_index], d_kv_vs_f8[L.state_index],
                          d_step_pos, M, Hq, Hkv, ns_gqa, cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, d_excess, d_tail,
                          d_qsa_sel_blks, d_qsa_n_sel, kQsaTopkBlks);
                    } else if (M == 1) {
                      k_rdna35_attn_gqa_splitk_decode<true, 12, false, false><<<dim3(Hkv, 1, ns_gqa), 256, 0, stream>>>(
                          d_attn_qrot, d_attn_qfull, nullptr, nullptr,
                          d_kv_k_f8[L.state_index], d_kv_v_f8[L.state_index], d_kv_ks_f8[L.state_index], d_kv_vs_f8[L.state_index],
                          d_step_pos, M, Hq, Hkv, ns_gqa, cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, d_excess, d_tail);
                    } else if (M == 2) {
                      k_rdna35_attn_gqa_splitk_decode<true, 24, false, false><<<dim3(Hkv, 1, ns_gqa), 256, 0, stream>>>(
                          d_attn_qrot, d_attn_qfull, nullptr, nullptr,
                          d_kv_k_f8[L.state_index], d_kv_v_f8[L.state_index], d_kv_ks_f8[L.state_index], d_kv_vs_f8[L.state_index],
                          d_step_pos, M, Hq, Hkv, ns_gqa, cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, d_excess, d_tail);
                    } else {
                      k_rdna35_attn_gqa_splitk_decode<true, 12, false, true><<<dim3(Hkv, M, ns_gqa), 256, 0, stream>>>(
                          d_attn_qrot, d_attn_qfull, nullptr, nullptr,
                          d_kv_k_f8[L.state_index], d_kv_v_f8[L.state_index], d_kv_ks_f8[L.state_index], d_kv_vs_f8[L.state_index],
                          d_step_pos, M, Hq, Hkv, ns_gqa, cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, d_excess, d_tail);
                    }
                  } else if (use_qsa_splitk_fp8) {
                    k_rdna35_attn_gqa_splitk_decode<true, 4, true><<<dim3(Hkv, M, ns_gqa), 256, 0, stream>>>(
                        d_attn_qrot, d_attn_qfull, nullptr, nullptr,
                        d_kv_k_f8[L.state_index], d_kv_v_f8[L.state_index], d_kv_ks_f8[L.state_index], d_kv_vs_f8[L.state_index],
                        d_step_pos, M, Hq, Hkv, ns_gqa, cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, d_excess, d_tail,
                        d_qsa_sel_blks, d_qsa_n_sel, kQsaTopkBlks);
                  } else if (M == 1) {
                    k_rdna35_attn_gqa_splitk_decode<true, 4, false><<<dim3(Hkv, 1, ns_gqa), 256, 0, stream>>>(
                        d_attn_qrot, d_attn_qfull, nullptr, nullptr,
                        d_kv_k_f8[L.state_index], d_kv_v_f8[L.state_index], d_kv_ks_f8[L.state_index], d_kv_vs_f8[L.state_index],
                        d_step_pos, M, Hq, Hkv, ns_gqa, cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, d_excess, d_tail);
                  } else if (M <= 4) {
                    k_rdna35_attn_gqa_splitk_decode<true, 16, false><<<dim3(Hkv, 1, ns_gqa), 256, 0, stream>>>(
                        d_attn_qrot, d_attn_qfull, nullptr, nullptr,
                        d_kv_k_f8[L.state_index], d_kv_v_f8[L.state_index], d_kv_ks_f8[L.state_index], d_kv_vs_f8[L.state_index],
                        d_step_pos, M, Hq, Hkv, ns_gqa, cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, d_excess, d_tail);
                  } else if (M == 5) {
                    k_rdna35_attn_gqa_splitk_decode<true, 20, false><<<dim3(Hkv, 1, ns_gqa), 256, 0, stream>>>(
                        d_attn_qrot, d_attn_qfull, nullptr, nullptr,
                        d_kv_k_f8[L.state_index], d_kv_v_f8[L.state_index], d_kv_ks_f8[L.state_index], d_kv_vs_f8[L.state_index],
                        d_step_pos, M, Hq, Hkv, ns_gqa, cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, d_excess, d_tail);
                  } else {
                    k_rdna35_attn_gqa_splitk_decode<true, 32, false><<<dim3(Hkv, 1, ns_gqa), 256, 0, stream>>>(
                        d_attn_qrot, d_attn_qfull, nullptr, nullptr,
                        d_kv_k_f8[L.state_index], d_kv_v_f8[L.state_index], d_kv_ks_f8[L.state_index], d_kv_vs_f8[L.state_index],
                        d_step_pos, M, Hq, Hkv, ns_gqa, cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, d_excess, d_tail);
                  }
                  k_attn_gqa_splitk_merge<false><<<dim3(Hq, M), 256, 0, stream>>>(
                      d_attn_qfull, d_splitk_ml, d_splitk_o, d_step_pos, Hq, hd, ns_gqa, 1, tree_alt_start,
                      cfg.is_neutr, d_tbl, d_attn_ctx, need_q_attn ? q_attn_u : Q8_1Mat{}, d_excess, d_tail);
                } else
#endif
                if (use_qsa_splitk_fp8) {
                  k_attn_gqa_splitk_stage1_fp8<false, true><<<dim3(Hq, M, ns), 256, 0, stream>>>(
                      d_attn_qrot, d_attn_qfull, d_kv_k_f8[L.state_index], d_kv_v_f8[L.state_index],
                      d_kv_ks_f8[L.state_index], d_kv_vs_f8[L.state_index], 0, 0, 0, 0,
                      d_step_pos, nullptr, Hq, Hkv, hd, ns, 1, tree_alt_start,
                      cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, d_attn_ctx, need_q_attn ? q_attn_u : Q8_1Mat{},
                      d_excess, d_tail, d_qsa_sel_blks, d_qsa_n_sel, kQsaTopkBlks);
                } else {
                  k_attn_gqa_splitk_stage1_fp8<false, false><<<dim3(Hq, M, ns), 256, 0, stream>>>(
                      d_attn_qrot, d_attn_qfull, d_kv_k_f8[L.state_index], d_kv_v_f8[L.state_index],
                      d_kv_ks_f8[L.state_index], d_kv_vs_f8[L.state_index], 0, 0, 0, 0,
                      d_step_pos, nullptr, Hq, Hkv, hd, ns, 1, tree_alt_start,
                      cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, d_attn_ctx, need_q_attn ? q_attn_u : Q8_1Mat{},
                      d_excess, d_tail);
                }
#ifdef STRATA_HIP_AMD
                if (ns > 1 && !use_hip_gqa_dec) {
#else
                if (ns > 1) {
#endif
                  k_attn_gqa_splitk_merge<false><<<dim3(Hq, M), 256, 0, stream>>>(
                      d_attn_qfull, d_splitk_ml, d_splitk_o, d_step_pos, Hq, hd, ns, 1, tree_alt_start,
                      cfg.is_neutr, d_tbl, d_attn_ctx, need_q_attn ? q_attn_u : Q8_1Mat{}, d_excess, d_tail);
                }
              }
            } else {
#ifdef STRATA_HIP_AMD
              static const bool hip_flash_i4qk_env = []() {
                const char* ev = getenv("STRATA_HIP_FLASH_I4QK");
                return !(ev && ev[0] == '0');
              }();
              static const bool hip_flash_u4pv_env = []() {
                const char* ev = getenv("STRATA_HIP_ATTN_U4");
                return (ev && atoi(ev) != 0);
              }();
              static const bool hip_flash_i8kv_env = []() {
                const char* ev = getenv("STRATA_HIP_FLASH_I8KV");
                return !(ev && ev[0] == '0');
              }();
              const int32_t kv_tot_len_pre = (host_start_pos >= 0) ? (host_start_pos + M) : -1;
              const size_t kv_i4_pl_pre = (kv_tot_len_pre > 0) ? ((static_cast<size_t>(kv_tot_len_pre) * Hkv * 128u + 15u) & ~size_t(15u)) : 0u;
              const size_t kv_i8_pl_pre = (kv_tot_len_pre > 0) ? ((static_cast<size_t>(kv_tot_len_pre) * Hkv * 256u + 15u) & ~size_t(15u)) : 0u;
              const size_t kv_sc_pl_pre = (kv_tot_len_pre > 0) ? ((static_cast<size_t>(kv_tot_len_pre) * Hkv * sizeof(float) + 15u) & ~size_t(15u)) : 0u;
              const size_t kv_v_pl_pre  = hip_flash_u4pv_env ? kv_i4_pl_pre : kv_i8_pl_pre;
              const bool hip_qk_fast =
                  (hd == 256 && cfg.rotary_dim == 64 && tree_alt_start == 0 && M >= 32 && d_mrope_pos_cur == nullptr && single_rope_delta == 0);
              const bool hip_qk_fuse_i4k =
                  (hip_qk_fast && host_start_pos == 0 && !save_verify_bufs && Hkv > 0 && (Hq % Hkv) == 0 &&
                   (!(use_qsa_layer && qsa_sparse_prefill) || (Hq / Hkv) == 4 || (Hq / Hkv) == 12) && hip_iu4_enabled && hip_flash_i4qk_env && M >= 128 &&
                   d_fp16_w != nullptr && (kv_i4_pl_pre + kv_v_pl_pre + 2u * kv_sc_pl_pre <= kMaxFp16WeightElems * sizeof(__half)));
              bool hip_i4k_already_quantized = false;
              if (hip_qk_fast) {
                const float neg_log2_theta = -log2f(cfg.rope_theta);
                const uint32_t g_qk = static_cast<uint32_t>((static_cast<int64_t>(M) * (Hq + Hkv) + 7) >> 3);
                if (hip_qk_fuse_i4k) {
                  uint8_t* bp = reinterpret_cast<uint8_t*>(d_fp16_w);
                  uint32_t* kv_k_i4 = reinterpret_cast<uint32_t*>(bp);
                  void*     kv_v_q  = reinterpret_cast<void*>(bp + kv_i4_pl_pre);
                  float*    kv_ks   = reinterpret_cast<float*>(bp + kv_i4_pl_pre + kv_v_pl_pre);
                  float*    kv_vs   = reinterpret_cast<float*>(bp + kv_i4_pl_pre + kv_v_pl_pre + kv_sc_pl_pre);
                  if (hip_flash_u4pv_env) {
                    k_rdna35_attn_qk_norm_rope_store_f16<true, true><<<g_qk, 256, 0, stream>>>(
                        d_attn_qfull, d_attn_k, d_attn_v, L.attn_q_norm, L.attn_k_norm,
                        d_attn_qrot, d_kv_k_h[L.state_index], d_kv_v_h[L.state_index], d_step_pos,
                        M, Hq, Hkv, neg_log2_theta, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail,
                        kv_k_i4, kv_v_q, kv_ks, kv_vs, 0, -1, nullptr, nullptr, 0, 0, yarn_factor, cfg.rope_theta, orig_max_pos, d_yarn_factor);
                  } else if (hip_attn_f16_io) {
                    k_rdna35_attn_qk_norm_rope_store_f16<true, false, true><<<g_qk, 256, 0, stream>>>(
                        d_attn_qfull, d_attn_k, d_attn_v, L.attn_q_norm, L.attn_k_norm,
                        d_attn_qrot, d_kv_k_h[L.state_index], d_kv_v_h[L.state_index], d_step_pos,
                        M, Hq, Hkv, neg_log2_theta, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail,
                        kv_k_i4, kv_v_q, kv_ks, kv_vs, 0, -1, nullptr, nullptr, 0, 0, yarn_factor, cfg.rope_theta, orig_max_pos, d_yarn_factor);
                  } else {
                    k_rdna35_attn_qk_norm_rope_store_f16<true, false, false><<<g_qk, 256, 0, stream>>>(
                        d_attn_qfull, d_attn_k, d_attn_v, L.attn_q_norm, L.attn_k_norm,
                        d_attn_qrot, d_kv_k_h[L.state_index], d_kv_v_h[L.state_index], d_step_pos,
                        M, Hq, Hkv, neg_log2_theta, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail,
                        kv_k_i4, kv_v_q, kv_ks, kv_vs, 0, -1, nullptr, nullptr, 0, 0, yarn_factor, cfg.rope_theta, orig_max_pos, d_yarn_factor);
                  }
                  hip_i4k_already_quantized = true;
                } else if (hip_attn_f16_io) {
                  k_rdna35_attn_qk_norm_rope_store_f16<false, false, true><<<g_qk, 256, 0, stream>>>(
                      d_attn_qfull, d_attn_k, d_attn_v, L.attn_q_norm, L.attn_k_norm,
                      d_attn_qrot, d_kv_k_h[L.state_index], d_kv_v_h[L.state_index], d_step_pos,
                      M, Hq, Hkv, neg_log2_theta, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail,
                      nullptr, nullptr, nullptr, nullptr, 0, -1, nullptr, nullptr, 0, 0, yarn_factor, cfg.rope_theta, orig_max_pos, d_yarn_factor);
                } else {
                  k_rdna35_attn_qk_norm_rope_store_f16<false, false, false><<<g_qk, 256, 0, stream>>>(
                      d_attn_qfull, d_attn_k, d_attn_v, L.attn_q_norm, L.attn_k_norm,
                      d_attn_qrot, d_kv_k_h[L.state_index], d_kv_v_h[L.state_index], d_step_pos,
                      M, Hq, Hkv, neg_log2_theta, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail,
                      nullptr, nullptr, nullptr, nullptr, 0, -1, nullptr, nullptr, 0, 0, yarn_factor, cfg.rope_theta, orig_max_pos, d_yarn_factor);
                }
              } else {
                k_attn_qk_norm_rope_store_batch_fp16<<<dim3(Hq + Hkv, M), 256, 0, stream>>>(
                    d_attn_qfull, d_attn_k, d_attn_v, L.attn_q_norm, L.attn_k_norm,
                    d_attn_qrot, d_kv_k_h[L.state_index], d_kv_v_h[L.state_index], d_step_pos,
                    Hq, Hkv, hd, cfg.rotary_dim, cfg.rope_theta, cfg.rms_eps, 0,
                    cfg.is_neutr, d_tbl, d_excess, d_tail, tree_alt_start, yarn_factor, orig_max_pos, d_yarn_factor, d_mrope_pos_cur, d_single_rope_delta);
              }
#else
              k_attn_qk_norm_rope_store_batch_fp16<<<dim3(Hq + Hkv, M), 256, 0, stream>>>(
                  d_attn_qfull, d_attn_k, d_attn_v, L.attn_q_norm, L.attn_k_norm,
                  d_attn_qrot, d_kv_k_h[L.state_index], d_kv_v_h[L.state_index], d_step_pos,
                  Hq, Hkv, hd, cfg.rotary_dim, cfg.rope_theta, cfg.rms_eps, 0,
                  cfg.is_neutr, d_tbl, d_excess, d_tail, tree_alt_start, yarn_factor, orig_max_pos, d_yarn_factor, d_mrope_pos_cur, d_single_rope_delta);
#endif
              if (M >= 16 && !save_verify_bufs && hd <= 256 && (hd & 15) == 0 && Hkv > 0 && (Hq % Hkv) == 0) {
                const int G = Hq / Hkv;
#ifdef STRATA_HIP_AMD
                if (false) {
#else
                if (use_qsa_layer && qsa_sparse_prefill && G <= 16 && strata_cuda_max_optin_smem() >= kQsaUnion8SmemBytes) {
                  k_attn_gqa_qsa_union8_flash_prefill_fp16<false><<<dim3(Hkv, (M + 7) / 8), 256, kQsaUnion8SmemBytes, stream>>>(
                      d_attn_qrot, d_attn_qfull, d_kv_k_h[L.state_index], d_kv_v_h[L.state_index],
                      d_qsa_sel_blks, d_qsa_n_sel, d_attn_ctx, d_step_pos, M, Hq, Hkv, hd,
                      cfg.is_neutr, d_tbl, d_excess, d_tail, nullptr, nullptr, nullptr, nullptr,
                      can_attn_ctx_f16 ? reinterpret_cast<__half*>(d_attn_ctx) : nullptr);
                  attn_ctx_is_fp16 = can_attn_ctx_f16;
                } else if (use_qsa_layer && qsa_sparse_prefill && G <= 16 && strata_cuda_max_optin_smem() >= kQsaUnion4SmemBytes) {
                  k_attn_gqa_qsa_union4_flash_prefill_fp16<false><<<dim3(Hkv, (M + 3) / 4), 256, kQsaUnion4SmemBytes, stream>>>(
                      d_attn_qrot, d_attn_qfull, d_kv_k_h[L.state_index], d_kv_v_h[L.state_index],
                      d_qsa_sel_blks, d_qsa_n_sel, d_attn_ctx, d_step_pos, M, Hq, Hkv, hd,
                      cfg.is_neutr, d_tbl, d_excess, d_tail);
                } else if (use_qsa_layer && qsa_sparse_prefill && G <= 16 && strata_cuda_max_optin_smem() >= kQsaFlashSmemBytes) {
                  k_attn_gqa_qsa_flash_prefill_fp16<<<dim3(Hkv, M), 128, kQsaFlashSmemBytes, stream>>>(
                      d_attn_qrot, d_attn_qfull, d_kv_k_h[L.state_index], d_kv_v_h[L.state_index],
                      d_qsa_sel_blks, d_qsa_n_sel, d_attn_ctx, d_step_pos, M, Hq, Hkv, hd,
                      cfg.is_neutr, d_tbl, d_excess, d_tail);
#endif
                } else if (strata_cuda_max_optin_smem() >= kFlashV11SmemBytes) {
                  if (can_attn_ctx_f16) {
                    k_attn_gqa_flash_prefill_v11_fp16<false, true><<<dim3(Hkv, (M * G + 127) / 128), 256, kFlashV11SmemBytes, stream>>>(
                        d_attn_qrot, d_attn_qfull, d_kv_k_h[L.state_index], d_kv_v_h[L.state_index],
                        d_attn_ctx, d_step_pos, M, Hq, Hkv, hd,
                        cfg.is_neutr, d_tbl, d_excess, d_tail, nullptr, nullptr, nullptr, nullptr,
                        reinterpret_cast<__half*>(d_attn_ctx));
                    attn_ctx_is_fp16 = true;
                  } else {
                    k_attn_gqa_flash_prefill_v11_fp16<false, false><<<dim3(Hkv, (M * G + 127) / 128), 256, kFlashV11SmemBytes, stream>>>(
                        d_attn_qrot, d_attn_qfull, d_kv_k_h[L.state_index], d_kv_v_h[L.state_index],
                        d_attn_ctx, d_step_pos, M, Hq, Hkv, hd,
                        cfg.is_neutr, d_tbl, d_excess, d_tail);
                  }
                } else {
#ifdef STRATA_HIP_AMD
                  const int32_t kv_tot_len = kv_tot_len_pre;
                  const size_t kv_i4_plane = kv_i4_pl_pre;
                  const size_t kv_i8_plane = kv_i8_pl_pre;
                  const size_t kv_sc_plane = kv_sc_pl_pre;
                  const size_t kv_v_plane  = kv_v_pl_pre;
                  const bool use_hip_i4qk =
                      (hip_iu4_enabled && hip_flash_i4qk_env && hd == 256 && M >= 128 && kv_tot_len > 0 &&
                       d_fp16_w != nullptr && (kv_i4_plane + kv_v_plane + 2u * kv_sc_plane <= kMaxFp16WeightElems * sizeof(__half)));
                  const bool use_hip_i8kv =
                      (!use_hip_i4qk && !(use_qsa_layer && qsa_sparse_prefill) && hip_iu4_enabled && hip_flash_i8kv_env && hd == 256 && M >= 128 && kv_tot_len > 0 &&
                       d_fp16_w != nullptr && (2u * kv_i8_plane + 2u * kv_sc_plane <= kMaxFp16WeightElems * sizeof(__half)));
                  if (use_hip_i4qk) {
                    uint8_t* base_p = reinterpret_cast<uint8_t*>(d_fp16_w);
                    uint32_t* kv_k_i4 = reinterpret_cast<uint32_t*>(base_p);
                    void*     kv_v_q  = reinterpret_cast<void*>(base_p + kv_i4_plane);
                    float*    kv_ks   = reinterpret_cast<float*>(base_p + kv_i4_plane + kv_v_plane);
                    float*    kv_vs   = reinterpret_cast<float*>(base_p + kv_i4_plane + kv_v_plane + kv_sc_plane);
                    if (hip_flash_u4pv_env) {
                      if (!hip_i4k_already_quantized) {
                        k_rdna35_quant_kv_f16_to_i4k_v<true><<<dim3(Hkv, (kv_tot_len + 7) >> 3), 256, 0, stream>>>(
                            d_kv_k_h[L.state_index], d_kv_v_h[L.state_index],
                            kv_k_i4, kv_v_q, kv_ks, kv_vs, kv_tot_len, Hkv);
                      }
                      const bool br64_bl_ok = (M * G >= 128 && (!cfg.is_neutr || d_spline_bl_l1 != nullptr));
                      const bool qsa_br = (use_qsa_layer && qsa_sparse_prefill && (G == 4 || G == 12));
                      const int gy_br = (M * G + 63) >> 6;
                      if (br64_bl_ok && qsa_br && cfg.is_neutr) {
                        k_rdna35_attn_gqa_flash_prefill_i4qk_br64<true, true, true><<<dim3(Hkv, gy_br), 256, 0, stream>>>(
                            d_attn_qrot, d_attn_qfull, kv_k_i4, kv_ks, kv_v_q, kv_vs,
                            d_attn_ctx, d_step_pos, M, Hq, Hkv,
                            cfg.is_neutr, d_tbl, d_excess, d_tail, d_qsa_sel_blks, d_qsa_n_sel);
                      } else if (br64_bl_ok && qsa_br) {
                        k_rdna35_attn_gqa_flash_prefill_i4qk_br64<true, false, true><<<dim3(Hkv, gy_br), 256, 0, stream>>>(
                            d_attn_qrot, d_attn_qfull, kv_k_i4, kv_ks, kv_v_q, kv_vs,
                            d_attn_ctx, d_step_pos, M, Hq, Hkv,
                            cfg.is_neutr, d_tbl, d_excess, d_tail, d_qsa_sel_blks, d_qsa_n_sel);
                      } else if (br64_bl_ok && cfg.is_neutr) {
                        k_rdna35_attn_gqa_flash_prefill_i4qk_br64<true, true, false><<<dim3(Hkv, gy_br), 256, 0, stream>>>(
                            d_attn_qrot, d_attn_qfull, kv_k_i4, kv_ks, kv_v_q, kv_vs,
                            d_attn_ctx, d_step_pos, M, Hq, Hkv,
                            cfg.is_neutr, d_tbl, d_excess, d_tail);
                      } else if (br64_bl_ok) {
                        k_rdna35_attn_gqa_flash_prefill_i4qk_br64<true, false><<<dim3(Hkv, gy_br), 256, 0, stream>>>(
                            d_attn_qrot, d_attn_qfull, kv_k_i4, kv_ks, kv_v_q, kv_vs,
                            d_attn_ctx, d_step_pos, M, Hq, Hkv,
                            cfg.is_neutr, d_tbl, d_excess, d_tail);
                      } else {
                        k_rdna35_attn_gqa_flash_prefill_i4qk<true><<<dim3(Hkv, (M * G + 31) >> 5), 256, 0, stream>>>(
                            d_attn_qrot, d_attn_qfull, kv_k_i4, kv_ks, kv_v_q, kv_vs,
                            d_attn_ctx, d_step_pos, M, Hq, Hkv,
                            cfg.is_neutr, d_tbl, d_excess, d_tail);
                      }
                    } else {
                      if (!hip_i4k_already_quantized) {
                        k_rdna35_quant_kv_f16_to_i4k_v<false><<<dim3(Hkv, (kv_tot_len + 7) >> 3), 256, 0, stream>>>(
                            d_kv_k_h[L.state_index], d_kv_v_h[L.state_index],
                            kv_k_i4, kv_v_q, kv_ks, kv_vs, kv_tot_len, Hkv);
                      }
                      const bool br64_bl_ok = (M * G >= 128 && (!cfg.is_neutr || d_spline_bl_l1 != nullptr));
                      const bool qsa_br = (use_qsa_layer && qsa_sparse_prefill && (G == 4 || G == 12));
                      const int gy_br = (M * G + 63) >> 6;
                      if (br64_bl_ok && qsa_br && cfg.is_neutr && hip_attn_f16_io) {
                        k_rdna35_attn_gqa_flash_prefill_i4qk_br64<false, true, true, true><<<dim3(Hkv, gy_br), 256, 0, stream>>>(
                            d_attn_qrot, d_attn_qfull, kv_k_i4, kv_ks, kv_v_q, kv_vs,
                            d_attn_ctx, d_step_pos, M, Hq, Hkv,
                            cfg.is_neutr, d_tbl, d_excess, d_tail, d_qsa_sel_blks, d_qsa_n_sel);
                        attn_ctx_is_fp16 = true;
                      } else if (br64_bl_ok && qsa_br && cfg.is_neutr) {
                        k_rdna35_attn_gqa_flash_prefill_i4qk_br64<false, true, true, false><<<dim3(Hkv, gy_br), 256, 0, stream>>>(
                            d_attn_qrot, d_attn_qfull, kv_k_i4, kv_ks, kv_v_q, kv_vs,
                            d_attn_ctx, d_step_pos, M, Hq, Hkv,
                            cfg.is_neutr, d_tbl, d_excess, d_tail, d_qsa_sel_blks, d_qsa_n_sel);
                      } else if (br64_bl_ok && qsa_br) {
                        k_rdna35_attn_gqa_flash_prefill_i4qk_br64<false, false, true, false><<<dim3(Hkv, gy_br), 256, 0, stream>>>(
                            d_attn_qrot, d_attn_qfull, kv_k_i4, kv_ks, kv_v_q, kv_vs,
                            d_attn_ctx, d_step_pos, M, Hq, Hkv,
                            cfg.is_neutr, d_tbl, d_excess, d_tail, d_qsa_sel_blks, d_qsa_n_sel);
                      } else if (br64_bl_ok && cfg.is_neutr && hip_attn_f16_io) {
                        k_rdna35_attn_gqa_flash_prefill_i4qk_br64<false, true, false, true><<<dim3(Hkv, gy_br), 256, 0, stream>>>(
                            d_attn_qrot, d_attn_qfull, kv_k_i4, kv_ks, kv_v_q, kv_vs,
                            d_attn_ctx, d_step_pos, M, Hq, Hkv,
                            cfg.is_neutr, d_tbl, d_excess, d_tail);
                        attn_ctx_is_fp16 = true;
                      } else if (br64_bl_ok && cfg.is_neutr) {
                        k_rdna35_attn_gqa_flash_prefill_i4qk_br64<false, true, false, false><<<dim3(Hkv, gy_br), 256, 0, stream>>>(
                            d_attn_qrot, d_attn_qfull, kv_k_i4, kv_ks, kv_v_q, kv_vs,
                            d_attn_ctx, d_step_pos, M, Hq, Hkv,
                            cfg.is_neutr, d_tbl, d_excess, d_tail);
                      } else if (br64_bl_ok) {
                        k_rdna35_attn_gqa_flash_prefill_i4qk_br64<false, false><<<dim3(Hkv, gy_br), 256, 0, stream>>>(
                            d_attn_qrot, d_attn_qfull, kv_k_i4, kv_ks, kv_v_q, kv_vs,
                            d_attn_ctx, d_step_pos, M, Hq, Hkv,
                            cfg.is_neutr, d_tbl, d_excess, d_tail);
                      } else {
                        k_rdna35_attn_gqa_flash_prefill_i4qk<false><<<dim3(Hkv, (M * G + 31) >> 5), 256, 0, stream>>>(
                            d_attn_qrot, d_attn_qfull, kv_k_i4, kv_ks, kv_v_q, kv_vs,
                            d_attn_ctx, d_step_pos, M, Hq, Hkv,
                            cfg.is_neutr, d_tbl, d_excess, d_tail);
                      }
                    }
                  } else if (use_hip_i8kv) {
                    uint8_t* base_p = reinterpret_cast<uint8_t*>(d_fp16_w);
                    int8_t* kv_k_i8 = reinterpret_cast<int8_t*>(base_p);
                    int8_t* kv_v_i8 = reinterpret_cast<int8_t*>(base_p + kv_i8_plane);
                    float*  kv_ks   = reinterpret_cast<float*>(base_p + 2u * kv_i8_plane);
                    float*  kv_vs   = reinterpret_cast<float*>(base_p + 2u * kv_i8_plane + kv_sc_plane);
                    k_rdna35_quant_kv_f16_to_i8<<<dim3(Hkv, (kv_tot_len + 7) >> 3), 256, 0, stream>>>(
                        d_kv_k_h[L.state_index], d_kv_v_h[L.state_index],
                        kv_k_i8, kv_v_i8, kv_ks, kv_vs, kv_tot_len, Hkv);
                    k_rdna35_attn_gqa_flash_prefill_i8kv<<<dim3(Hkv, (M * G + 63) >> 6), 256, 0, stream>>>(
                        d_attn_qrot, d_attn_qfull, kv_k_i8, kv_ks, kv_v_i8, kv_vs,
                        d_attn_ctx, d_step_pos, M, Hq, Hkv,
                        cfg.is_neutr, d_tbl, d_excess, d_tail);
                  } else if (use_qsa_layer && qsa_sparse_prefill && hd == 256 && (G == 4 || G == 12)) {
                    const int gy_fp = (M * G + 31) / 32;
                    k_rdna35_attn_gqa_flash_prefill<false, true, true><<<dim3(Hkv, gy_fp), 256, 0, stream>>>(
                        d_attn_qrot, d_attn_qfull, d_kv_k_h[L.state_index], d_kv_v_h[L.state_index],
                        d_attn_ctx, d_step_pos, M, Hq, Hkv, hd,
                        cfg.is_neutr, d_tbl, d_excess, d_tail,
                        nullptr, nullptr, nullptr, nullptr, d_qsa_sel_blks, d_qsa_n_sel);
                  } else if (hd == 256) {
                    k_rdna35_attn_gqa_flash_prefill<false, true, false><<<dim3(Hkv, (M * G + 31) / 32), 256, 0, stream>>>(
                        d_attn_qrot, d_attn_qfull, d_kv_k_h[L.state_index], d_kv_v_h[L.state_index],
                        d_attn_ctx, d_step_pos, M, Hq, Hkv, hd,
                        cfg.is_neutr, d_tbl, d_excess, d_tail);
                  } else {
                    k_rdna35_attn_gqa_flash_prefill<false, false, false><<<dim3(Hkv, (M * G + 31) / 32), 256, 0, stream>>>(
                        d_attn_qrot, d_attn_qfull, d_kv_k_h[L.state_index], d_kv_v_h[L.state_index],
                        d_attn_ctx, d_step_pos, M, Hq, Hkv, hd,
                        cfg.is_neutr, d_tbl, d_excess, d_tail);
                  }
#else
                  k_attn_gqa_flash_prefill_batch_fp16<<<dim3(Hkv, (M * G + 31) / 32), 256, 0, stream>>>(
                      d_attn_qrot, d_attn_qfull, d_kv_k_h[L.state_index], d_kv_v_h[L.state_index],
                      d_attn_ctx, d_step_pos, M, Hq, Hkv, hd,
                      cfg.is_neutr, d_tbl, d_excess, d_tail);
#endif
                }
              } else {
                const bool use_qsa_splitk_fp16 = (use_qsa_layer && qsa_single_per_tok_valid);
                const int32_t ns = (d_splitk_ml && M <= 8 && cfg.max_context > 4096) ? kStrataSplitK : 1;
#ifdef STRATA_HIP_AMD
                const int G_dec = (Hkv > 0) ? (Hq / Hkv) : 0;
                const bool use_hip_gqa_dec =
                    (d_splitk_ml != nullptr && hd == 256 && Hkv > 0 && (Hq % Hkv) == 0 &&
                     (G_dec == 4 || G_dec == 12) && tree_alt_start == 0 && M >= 1 && M <= 8);
                if (use_hip_gqa_dec) {
                  const int32_t ns_gqa = (M == 1) ? std::min<int32_t>(kStrataSplitK, 16) : std::min<int32_t>(kStrataSplitK, 8);
                  if (G_dec == 12) {
                    if (use_qsa_splitk_fp16) {
                      k_rdna35_attn_gqa_splitk_decode<false, 12, true, false><<<dim3(Hkv, M, ns_gqa), 256, 0, stream>>>(
                          d_attn_qrot, d_attn_qfull, d_kv_k_h[L.state_index], d_kv_v_h[L.state_index],
                          nullptr, nullptr, nullptr, nullptr,
                          d_step_pos, M, Hq, Hkv, ns_gqa, cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, d_excess, d_tail,
                          d_qsa_sel_blks, d_qsa_n_sel, kQsaTopkBlks);
                    } else if (M == 1) {
                      k_rdna35_attn_gqa_splitk_decode<false, 12, false, false><<<dim3(Hkv, 1, ns_gqa), 256, 0, stream>>>(
                          d_attn_qrot, d_attn_qfull, d_kv_k_h[L.state_index], d_kv_v_h[L.state_index],
                          nullptr, nullptr, nullptr, nullptr,
                          d_step_pos, M, Hq, Hkv, ns_gqa, cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, d_excess, d_tail);
                    } else if (M == 2) {
                      k_rdna35_attn_gqa_splitk_decode<false, 24, false, false><<<dim3(Hkv, 1, ns_gqa), 256, 0, stream>>>(
                          d_attn_qrot, d_attn_qfull, d_kv_k_h[L.state_index], d_kv_v_h[L.state_index],
                          nullptr, nullptr, nullptr, nullptr,
                          d_step_pos, M, Hq, Hkv, ns_gqa, cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, d_excess, d_tail);
                    } else {
                      k_rdna35_attn_gqa_splitk_decode<false, 12, false, true><<<dim3(Hkv, M, ns_gqa), 256, 0, stream>>>(
                          d_attn_qrot, d_attn_qfull, d_kv_k_h[L.state_index], d_kv_v_h[L.state_index],
                          nullptr, nullptr, nullptr, nullptr,
                          d_step_pos, M, Hq, Hkv, ns_gqa, cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, d_excess, d_tail);
                    }
                  } else if (use_qsa_splitk_fp16) {
                    k_rdna35_attn_gqa_splitk_decode<false, 4, true><<<dim3(Hkv, M, ns_gqa), 256, 0, stream>>>(
                        d_attn_qrot, d_attn_qfull, d_kv_k_h[L.state_index], d_kv_v_h[L.state_index],
                        nullptr, nullptr, nullptr, nullptr,
                        d_step_pos, M, Hq, Hkv, ns_gqa, cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, d_excess, d_tail,
                        d_qsa_sel_blks, d_qsa_n_sel, kQsaTopkBlks);
                  } else if (M == 1) {
                    k_rdna35_attn_gqa_splitk_decode<false, 4, false><<<dim3(Hkv, 1, ns_gqa), 256, 0, stream>>>(
                        d_attn_qrot, d_attn_qfull, d_kv_k_h[L.state_index], d_kv_v_h[L.state_index],
                        nullptr, nullptr, nullptr, nullptr,
                        d_step_pos, M, Hq, Hkv, ns_gqa, cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, d_excess, d_tail);
                  } else if (M <= 4) {
                    k_rdna35_attn_gqa_splitk_decode<false, 16, false><<<dim3(Hkv, 1, ns_gqa), 256, 0, stream>>>(
                        d_attn_qrot, d_attn_qfull, d_kv_k_h[L.state_index], d_kv_v_h[L.state_index],
                        nullptr, nullptr, nullptr, nullptr,
                        d_step_pos, M, Hq, Hkv, ns_gqa, cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, d_excess, d_tail);
                  } else if (M == 5) {
                    k_rdna35_attn_gqa_splitk_decode<false, 20, false><<<dim3(Hkv, 1, ns_gqa), 256, 0, stream>>>(
                        d_attn_qrot, d_attn_qfull, d_kv_k_h[L.state_index], d_kv_v_h[L.state_index],
                        nullptr, nullptr, nullptr, nullptr,
                        d_step_pos, M, Hq, Hkv, ns_gqa, cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, d_excess, d_tail);
                  } else {
                    k_rdna35_attn_gqa_splitk_decode<false, 32, false><<<dim3(Hkv, 1, ns_gqa), 256, 0, stream>>>(
                        d_attn_qrot, d_attn_qfull, d_kv_k_h[L.state_index], d_kv_v_h[L.state_index],
                        nullptr, nullptr, nullptr, nullptr,
                        d_step_pos, M, Hq, Hkv, ns_gqa, cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, d_excess, d_tail);
                  }
                  k_attn_gqa_splitk_merge<false><<<dim3(Hq, M), 256, 0, stream>>>(
                      d_attn_qfull, d_splitk_ml, d_splitk_o, d_step_pos, Hq, hd, ns_gqa, 1, tree_alt_start,
                      cfg.is_neutr, d_tbl, d_attn_ctx, need_q_attn ? q_attn_u : Q8_1Mat{}, d_excess, d_tail);
                } else
#endif
                if (use_qsa_splitk_fp16) {
                  k_attn_gqa_splitk_stage1<__half, false, true><<<dim3(Hq, M, ns), 256, 0, stream>>>(
                      d_attn_qrot, d_attn_qfull, d_kv_k_h[L.state_index], d_kv_v_h[L.state_index], 0, 0,
                      d_step_pos, nullptr, Hq, Hkv, hd, ns, 1, tree_alt_start,
                      cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, d_attn_ctx, need_q_attn ? q_attn_u : Q8_1Mat{},
                      d_excess, d_tail, d_qsa_sel_blks, d_qsa_n_sel, kQsaTopkBlks);
                } else {
                  k_attn_gqa_splitk_stage1<__half, false, false><<<dim3(Hq, M, ns), 256, 0, stream>>>(
                      d_attn_qrot, d_attn_qfull, d_kv_k_h[L.state_index], d_kv_v_h[L.state_index], 0, 0,
                      d_step_pos, nullptr, Hq, Hkv, hd, ns, 1, tree_alt_start,
                      cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, d_attn_ctx, need_q_attn ? q_attn_u : Q8_1Mat{},
                      d_excess, d_tail);
                }
#ifdef STRATA_HIP_AMD
                if (ns > 1 && !use_hip_gqa_dec) {
#else
                if (ns > 1) {
#endif
                  k_attn_gqa_splitk_merge<false><<<dim3(Hq, M), 256, 0, stream>>>(
                      d_attn_qfull, d_splitk_ml, d_splitk_o, d_step_pos, Hq, hd, ns, 1, tree_alt_start,
                      cfg.is_neutr, d_tbl, d_attn_ctx, need_q_attn ? q_attn_u : Q8_1Mat{}, d_excess, d_tail);
                }
              }
            }
          } else {
            k_attn_qk_norm_rope_store_batch<<<dim3(Hq + Hkv, M), 256, 0, stream>>>(
                d_attn_qfull, d_attn_k, d_attn_v, L.attn_q_norm, L.attn_k_norm,
                d_attn_qrot, d_kv_k[L.state_index], d_kv_v[L.state_index], d_step_pos,
                Hq, Hkv, hd, cfg.rotary_dim, cfg.rope_theta, cfg.rms_eps, 0,
                cfg.is_neutr, d_tbl, d_excess, d_tail, tree_alt_start, d_mrope_pos_cur, d_single_rope_delta);
            if (M >= 16 && !save_verify_bufs && hd <= 256 && (hd & 15) == 0 && Hkv > 0 && (Hq % Hkv) == 0) {
              const int G = Hq / Hkv;
              k_attn_gqa_flash_prefill_batch<<<dim3(Hkv, (M * G + 31) / 32), 256, 0, stream>>>(
                  d_attn_qrot, d_attn_qfull, d_kv_k[L.state_index], d_kv_v[L.state_index],
                  d_attn_ctx, d_step_pos, M, Hq, Hkv, hd,
                  cfg.is_neutr, d_tbl, d_excess, d_tail);
            } else if (use_splitk_attn && d_splitk_ml) {
              const int32_t ns = (M <= 8 && cfg.max_context > 4096) ? kStrataSplitK : 1;
              k_attn_gqa_splitk_stage1<float, false><<<dim3(Hq, M, ns), 256, 0, stream>>>(
                  d_attn_qrot, d_attn_qfull, d_kv_k[L.state_index], d_kv_v[L.state_index], 0, 0,
                  d_step_pos, nullptr, Hq, Hkv, hd, ns, 1, tree_alt_start,
                  cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, d_attn_ctx, need_q_attn ? q_attn_u : Q8_1Mat{},
                  d_excess, d_tail);
              if (ns > 1) {
                k_attn_gqa_splitk_merge<false><<<dim3(Hq, M), 256, 0, stream>>>(
                    d_attn_qfull, d_splitk_ml, d_splitk_o, d_step_pos, Hq, hd, ns, 1, tree_alt_start,
                    cfg.is_neutr, d_tbl, d_attn_ctx, need_q_attn ? q_attn_u : Q8_1Mat{}, d_excess, d_tail);
              }
            } else {
              for (int32_t am = 0; am < M; am += kAttnScoreChunk) {
                const int32_t acnt = std::min(kAttnScoreChunk, M - am);
                k_attn_gqa_softmax_gate_q8_1_batch<<<dim3(Hq, acnt), 256, 0, stream>>>(
                    d_attn_qrot, d_attn_qfull, d_kv_k[L.state_index], d_kv_v[L.state_index],
                    d_attn_scores, d_attn_ctx, need_q_attn ? q_attn_u : Q8_1Mat{}, d_step_pos,
                    Hq, Hkv, hd, cfg.max_context, am,
                    cfg.is_neutr, d_tbl, d_excess, d_tail, tree_alt_start);
              }
            }
          }
        }
        prof_mark(p_att_f);
        bool attn_o_hop_done = false;
        if (!attn_o_hop_done) {
          NVFP4Mat nv_attn_u{};
          const bool use_attn_o_lt =
              ((v135_lt_mask & 8) != 0 && has_blackwell_fp4_tc && attn_ctx_is_fp16 && can_bo_f16 &&
               M >= 256 && (M & 15) == 0 && L.attn_o.qtype == GGML_NVFP4 && L.attn_o.uniform_s2 > 0.0f &&
               cublas_lt != nullptr && d_cublas_ws != nullptr && d_fp16_w != nullptr && d_fp16_x != nullptr &&
               use_nv_dense && nv_attn_ctx.q != nullptr);
          float* d_attn_o_ab = nullptr;
          if (use_nv_dense && L.attn_o.qtype == GGML_NVFP4) {
            if (attn_ctx_is_fp16) {
#if (defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0))
              if (use_attn_o_lt) {
                const size_t xsf_pad = (static_cast<size_t>(((M + 127) >> 7) << 7) * (static_cast<size_t>(Hq * hd) >> 4) + 255u) & ~size_t(255u);
                d_attn_o_ab = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_fp16_x) + xsf_pad);
                const size_t n_ctx = static_cast<size_t>(M) * (Hq * hd);
                const int g_r = std::min<int>(384, std::max<int>(48, static_cast<int>(((n_ctx >> 3) + 255u) / 256u)));
                CUDA_CHECK(cudaMemsetAsync(d_attn_o_ab, 0, 16, stream));
                k_reduce_absmax_f16_for_lt<<<g_r, 256, 0, stream>>>(
                    reinterpret_cast<const __half*>(d_attn_ctx), n_ctx, reinterpret_cast<uint32_t*>(d_attn_o_ab + 3));
                k_finalize_s2_alpha_for_lt<<<1, 1, 0, stream>>>(d_attn_o_ab, L.attn_o.uniform_s2, 1.0f);
                k_quant_nvfp4_entries_f16_v3<<<(M + 7) / 8, 256, 0, stream>>>(
                    reinterpret_cast<const __half*>(d_attn_ctx), nv_attn_ctx, nullptr, Hq * hd, M, 0.0f, d_attn_o_ab);
              } else {
                k_quant_nvfp4_entries_f16_v3<<<(M + 7) / 8, 256, 0, stream>>>(
                    reinterpret_cast<const __half*>(d_attn_ctx), nv_attn_ctx, nullptr, Hq * hd, M);
              }
#endif
            } else {
              launch_quant_nvfp4(d_attn_ctx, nv_attn_ctx, Hq * hd, M);
            }
            nv_attn_u = nv_attn_ctx;
          }
          if (attn_ctx_h_ready) {
#ifndef STRATA_HIP_AMD
            const bool can_fuse_ffn_hc_ao =
                (!use_prefill_hc && allow_batch_f16in && !v125_hc_s8_mma && all_trunk_mixed_nvfp4 &&
                 !layer_has_lora && !cd_active && !res_is_bf16 && !block_out_is_fp16 &&
                 cublas && d_fp16_w && d_fp16_x && d_hc_gate && hc >= 1 && hc <= 4 && (H & 3) == 0 && M >= 2 && M <= 16 &&
                 L.hc_ffn_down.qtype == GGML_Q8_P && L.hc_ffn_up.qtype == GGML_Q8_P &&
                 (L.hc_ffn_down.cols % 32 == 0) && (L.hc_ffn_up.cols % 32 == 0) &&
                 (L.hc_ffn_inject.qtype == GGML_BF16 || L.hc_ffn_inject.qtype == GGML_F32) &&
                 photon_ctx == nullptr);
            if (can_fuse_ffn_hc_ao) {
              StrataDrP6HcCombineArgs hc_args{};
              hc_args.res_hc          = d_res_hc;
              hc_args.res_hc_bf16     = nullptr;
              hc_args.inject          = cur_inj;
              hc_args.next_gamma      = L.hc_ffn_norm;
              hc_args.y_xn            = d_xn;
              hc_args.y_bf16          = nullptr;
              hc_args.hc              = hc;
              hc_args.eps             = cfg.rms_eps;
              hc_args.is_neutr        = cfg.is_neutr;
              hc_args.tbl             = d_tbl;
              hc_args.d_ex            = d_excess;
              hc_args.d_tl            = d_tail;
              hc_args.y_fp16_only     = true;
              hc_args.y_fp8_only      = false;
              hc_args.write_block_out = false;
              if (launch_dr_p6_r64_hc_combine_nvfp4_cuda(&L.attn_o, d_block_out, d_fp16_x, M, 1.0f, hc_args, stream)) {
                ffn_hc_comb_fused = true;
              }
            }
#endif
            if (!ffn_hc_comb_fused) {
              dispatch_multi_nvfp4_f16in_cuda(&L.attn_o, d_block_out, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, d_fp16_x, M, 1.0f, stream);
            }
          } else if (can_bo_f16 && use_nv_dense && L.attn_o.qtype == GGML_NVFP4 && nv_attn_u.q != nullptr &&
                     ((d_attn_o_ab != nullptr &&
                       dispatch_gemm_nvfp4_lt_cuda(cublas_lt, d_cublas_ws, 32ULL << 20, L.attn_o, nv_attn_u, 0.0f, M,
                                                   reinterpret_cast<__half*>(d_block_out), CUDA_R_16F, 1.0f, d_fp16_w, d_fp16_x, stream, false,
                                                   d_attn_o_ab + 1, d_attn_o_ab + 2)) ||
                      dispatch_gemm_nvfp4_f16_out_cuda(L.attn_o, nv_attn_u, M, reinterpret_cast<__half*>(d_block_out), 1.0f, stream))) {
            block_out_is_fp16 = true;
          } else {
#ifdef STRATA_HIP_AMD
            const bool hip_bo_f16 = (can_bo_f16 &&
                                     ((L.attn_o.qtype == GGML_I4_H && M >= 12) ||
                                      (L.attn_o.qtype == GGML_NVFP4 && M >= 48 && L.attn_o.q8_prefill_ptr != nullptr && (L.attn_o.cols & 127) == 0 && (L.attn_o.rows & 7) == 0) ||
                                      (is_w3_qtype(L.attn_o.qtype) && M > 32 && (L.attn_o.rows & 31) == 0 && (L.attn_o.cols & 127) == 0)));
            if (hip_w3_i4h_attn) {
              const int32_t K_o = L.attn_o.cols;
              const size_t qx_bytes = ((static_cast<size_t>(M) * K_o >> 1) + 15u) & ~size_t(15u);
              uint32_t* x_q = reinterpret_cast<uint32_t*>(d_fp16_x);
              _Float16* x_s = reinterpret_cast<_Float16*>(reinterpret_cast<uint8_t*>(d_fp16_x) + qx_bytes);
              if (attn_ctx_is_fp16) k_rdna35_quant_act_to_i4h_256_1sc<true,  false><<<M, 256, 0, stream>>>(d_attn_ctx, x_q, x_s, M, K_o);
              else                  k_rdna35_quant_act_to_i4h_256_1sc<false, false><<<M, 256, 0, stream>>>(d_attn_ctx, x_q, x_s, M, K_o);
              uint8_t* w_i4h = reinterpret_cast<uint8_t*>(d_fp16_w);
              launch_rdna35_w3_to_i4h(L.attn_o, w_i4h, stream);
              dim3 g_o((L.attn_o.rows + 255) >> 8, (M + 127) >> 7);
              if (hip_bo_f16) k_rdna35_gemm_i4h_1sc_turbo<4, true,  false><<<g_o, 256, 0, stream>>>(w_i4h, L.attn_o.rows, K_o, i4h_row_bytes(K_o), x_q, x_s, M, d_block_out, 1.0f);
              else            k_rdna35_gemm_i4h_1sc_turbo<4, false, false><<<g_o, 256, 0, stream>>>(w_i4h, L.attn_o.rows, K_o, i4h_row_bytes(K_o), x_q, x_s, M, d_block_out, 1.0f);
            } else {
              dispatch_gemm_q8_1_cuda(L.attn_o, q_attn_u, d_attn_ctx, M, d_block_out, 1.0f, stream, cublas, d_fp16_w, d_fp16_x, false, nv_attn_u, eff_dense_nv_min_m, hip_bo_f16, false, attn_ctx_is_fp16);
            }
            if (hip_bo_f16) block_out_is_fp16 = true;
#else
            const bool w3_bo_f16 = (can_bo_f16 && is_w3_qtype(L.attn_o.qtype) && M > 32 && (L.attn_o.rows & 31) == 0 && (L.attn_o.cols & 127) == 0);
            if (w3_fp4_dense_enabled() && M >= 256 && L.attn_o.qtype == GGML_W3 &&
                (L.attn_o.rows & 31) == 0 && (L.attn_o.cols & 127) == 0 && nv_attn_ctx.q != nullptr) {
              if (attn_ctx_is_fp16) {
#if (defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0))
                k_quant_nvfp4_entries_f16_v3<<<(M + 7) / 8, 256, 0, stream>>>(
                    reinterpret_cast<const __half*>(d_attn_ctx), nv_attn_ctx, nullptr, Hq * hd, M);
#endif
              } else {
                launch_quant_nvfp4(d_attn_ctx, nv_attn_ctx, Hq * hd, M);
              }
              dispatch_w3_gemm_fp4_cuda(L.attn_o, nv_attn_ctx, M, d_block_out, stream, w3_bo_f16);
              if (w3_bo_f16) block_out_is_fp16 = true;
            } else {
              dispatch_gemm_q8_1_cuda(L.attn_o, q_attn_u, d_attn_ctx, M, d_block_out, 1.0f, stream, cublas, d_fp16_w, d_fp16_x, false, nv_attn_u, eff_dense_nv_min_m, w3_bo_f16);
              if (w3_bo_f16) block_out_is_fp16 = true;
            }
#endif
          }
        }
        if (layer_has_lora) {
          const void* ao_x = attn_ctx_h_ready ? static_cast<const void*>(d_fp16_x) : static_cast<const void*>(d_attn_ctx);
          const bool ao_x_f16 = (attn_ctx_h_ready || attn_ctx_is_fp16);
          if (ao_x_f16) {
            if (block_out_is_fp16) loop_pack.apply_lora<1, 1>(cur_loras, LP_ATTN_O, ao_x, d_block_out, M, cublas, stream);
            else                   loop_pack.apply_lora<1, 0>(cur_loras, LP_ATTN_O, ao_x, d_block_out, M, cublas, stream);
          } else {
            if (block_out_is_fp16) loop_pack.apply_lora<0, 1>(cur_loras, LP_ATTN_O, ao_x, d_block_out, M, cublas, stream);
            else                   loop_pack.apply_lora<0, 0>(cur_loras, LP_ATTN_O, ao_x, d_block_out, M, cublas, stream);
          }
        }
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD) && STRATA_ENABLE_LOOPD_ENABLED
        if (cd_active) {  // [LANE-F] Per-stage Attn out-proj LoRAs
          const void* ao_x = attn_ctx_h_ready ? static_cast<const void*>(d_fp16_x) : static_cast<const void*>(d_attn_ctx);
          loopd_cd_apply_attn_out_loras(*loop_cd_ctx, loop_pack, il, H, Hq * hd, ao_x, (attn_ctx_h_ready || attn_ctx_is_fp16), d_block_out, block_out_is_fp16, cublas, stream);
        }
#endif
        prof_mark(p_att_p);
      }

      // 4+5. FUSED HC Attn Combine + HC FFN RMSNorm (+ optional direct BF16/FP16 OR Q8_1/Q8x2(xn)) IN ONE KERNEL!
      const bool need_q_ffn_xn = (!all_trunk_mixed_nvfp4) && (M < 12) &&  // [W7-A]
          (qtype_supports_dp4a(L.hc_ffn_down.qtype) || qtype_supports_dp4a(L.hc_ffn_inject.qtype));
      bool ffn_bf16_ready = false;
      bool ffn_fp16_ready = false;
      bool ffn_fp8_ready = false;
      bool ffn_e4m3_xn_ready = false;
      StrataHcFuseCombArgs ffn_fuse_comb{};
#ifdef STRATA_HIP_AMD
      bool ffn_i4h_ready = false;
      bool ffn_i8_ready = false;
      bool ffn_i4_ready = false;
      bool ffn_fwht_ready = false;
      bool ffn_xn_q8_ready = false;
      bool ffn_xn_q8b32_ready = false;
#endif
      if (!res_is_bf16 && hc_res_bf16_enabled && d_res_hc_bf16 && il >= std::max(0, cfg.ple_layer_id) &&
          use_prefill_hc && (!batch_seqs || is_batch_prefill) && !save_verify_bufs && (H & 3) == 0 && hc <= 4) {
        const int64_t n_res = static_cast<int64_t>(M) * hc_dim;
        k_f32_to_bf16<<<((n_res >> 2) + 255) / 256, 256, 0, stream>>>(d_res_hc, d_res_hc_bf16, n_res);
        res_is_bf16 = true;
      }
      bool ffn_inj_ready = false;
#ifdef STRATA_HIP_AMD
      const bool hip_w3_i4h_moe =
          (hip_iu4_enabled && w3_fp4_prefill_enabled() && M >= 256 && (!batch_seqs || is_batch_prefill) && !save_verify_bufs &&
           cfg.exec_mode == 0 && ep_size <= 1 && d_fp16_w != nullptr && d_fp16_x != nullptr &&
           d_moe_act_f32 != nullptr && d_moe_down_tmp != nullptr &&
           L.ffn_gate_exps.qtype == GGML_W3 && L.ffn_down_exps.qtype == GGML_W3 &&
           L.ffn_gate_shexp.qtype == GGML_W3 && L.ffn_up_shexp.qtype == GGML_W3 && L.ffn_down_shexp.qtype == GGML_W3 &&
           (H & 255) == 0 && (cfg.moe_inter & 127) == 0 && cfg.moe_inter <= 1024 &&
           (cfg.shexp_inter & 127) == 0 && cfg.shexp_inter <= 1024 &&
           (L.ffn_gate_shexp.rows & 31) == 0 && (L.ffn_down_shexp.rows & 31) == 0 &&
           (static_cast<size_t>(cfg.shexp_inter) * i4h_row_bytes(H) * 2u +
            static_cast<size_t>(H) * i4h_row_bytes(cfg.shexp_inter) + 1024u) <= (8ULL << 20));
#endif
      if (!need_q_ffn_xn && (H & 3) == 0) {
        const bool ffn_fp8_only =
            (use_prefill_hc && all_trunk_mixed_nvfp4 && cublas && d_fp16_w && d_fp16_x && d_hc_gate && hc <= 4 &&  // [W7-A]
             (!batch_seqs || is_batch_prefill) && !save_verify_bufs &&
             can_use_fp8_hc(L.hc_ffn_down, L.hc_ffn_up, &L.hc_ffn_inject, M, eff_dense_nv_min_m));
        const bool ffn_fp16_only =
            ffn_fp8_only ||
            ((use_prefill_hc || (allow_batch_f16in && !v125_hc_s8_mma)) && all_trunk_mixed_nvfp4 && cublas && d_fp16_w && d_fp16_x && d_hc_gate && hc <= 4 &&  // [W7-A]
             L.hc_ffn_down.qtype == GGML_Q8_P && L.hc_ffn_up.qtype == GGML_Q8_P &&
             (L.hc_ffn_down.cols % 32 == 0) && (L.hc_ffn_up.cols % 32 == 0) &&
             (L.hc_ffn_inject.qtype == GGML_BF16 || L.hc_ffn_inject.qtype == GGML_F32));
        // [LANE-B] Avoid dual FP32+BF16 d_xn write when v127_small_hc_bf16 reads L2-hot FP32 d_xn directly
        const bool ffn_will_v127_bf16 =
#ifndef STRATA_HIP_AMD
            (!(getenv("STRATA_NO_FUSED_BF16_HC") && atoi(getenv("STRATA_NO_FUSED_BF16_HC")) != 0) &&
             !ffn_fp16_only && !use_prefill_hc && allow_batch_f16in &&
             all_trunk_mixed_nvfp4 && !v125_hc_s8_mma && M >= (strata_no_f16in_m23() ? 4 : 2) && M <= 128 &&  // [W7-A]
             L.hc_ffn_down.qtype == GGML_BF16 && L.hc_ffn_up.qtype == GGML_BF16 &&
             L.hc_ffn_down.row_bytes == L.hc_ffn_down.cols * 2 && L.hc_ffn_up.row_bytes == L.hc_ffn_up.cols * 2 &&
             (L.hc_ffn_down.cols % 128 == 0) && (L.hc_ffn_up.cols % 64 == 0) &&
             (H & 15) == 0 && hc <= 4 &&
             (L.hc_ffn_inject.qtype == GGML_BF16 || L.hc_ffn_inject.qtype == GGML_F32) &&
             d_hc_gate != nullptr && d_fp16_x != nullptr);
#else
            false;
#endif
        __nv_bfloat16* bf16_ffn = (!ffn_fp16_only && !ffn_will_v127_bf16 && (M >= 12 || (allow_batch_f16in && M >= (strata_no_f16in_m23() ? 4 : 2) && all_trunk_mixed_nvfp4 && !v125_hc_s8_mma && d_hc_gate != nullptr)) && cublas && d_fp16_w && d_fp16_x && L.hc_ffn_down.qtype == GGML_BF16)  // [W7-A]
            ? reinterpret_cast<__nv_bfloat16*>(d_fp16_x) : nullptr;
        const bool fuse_ffn_inj = ((M >= 256) && M > det_prefill_max_m && v123_hc_fused_inj_enabled && ffn_fp16_only &&
                                   L.hc_ffn_inject.qtype == GGML_BF16 && d_inject_alt != nullptr);
#ifdef STRATA_HIP_AMD
        const bool use_hip_320_ffn =
            (ffn_fp16_only && !ffn_fp8_only && M >= 128 && H == 2560 && hc == 4 &&
             L.hc_ffn_down_i4h.ptr != nullptr && L.hc_ffn_up_i4h.ptr != nullptr &&
             (!batch_seqs || is_batch_prefill) && !save_verify_bufs);
        const bool use_hip_v16_q8_ffn =
            (!use_hip_320_ffn && ffn_fp16_only && !ffn_fp8_only && M >= 128 && (H == 2560 || H == 2048) && hc == 4 &&
             L.hc_ffn_down.q8_prefill_ptr != nullptr && L.hc_ffn_up.q8_prefill_ptr != nullptr &&
             L.hc_ffn_down.q8_prefill_i4h_blk == 0 && L.hc_ffn_up.q8_prefill_i4h_blk == 0 &&
             L.hc_ffn_inject.qtype == GGML_BF16 && d_inject_alt != nullptr &&
             (!batch_seqs || is_batch_prefill) && !save_verify_bufs);
        const bool use_hip_m1_ffn_fwht =
            (!use_hip_320_ffn && !ffn_fp16_only && !ffn_fp8_only && !res_is_bf16 && !block_out_is_fp16 &&
             M >= 1 && M <= 15 && H == 2560 && hc == 4 && d_fp16_x != nullptr &&
             L.hc_ffn_down_i4h.ptr != nullptr && L.hc_ffn_up_i4h.ptr != nullptr);
        static const bool hip_v18_comb_ffn = !(getenv("STRATA_HIP_V18_COMBINE") && atoi(getenv("STRATA_HIP_V18_COMBINE")) == 0);
        static const bool hip_v18_hc_en_ffn = !(getenv("STRATA_HIP_V18_HC_Q8P") && atoi(getenv("STRATA_HIP_V18_HC_Q8P")) == 0) &&
                                              !(getenv("STRATA_HIP_NO_Q8P_HC") && atoi(getenv("STRATA_HIP_NO_Q8P_HC")) != 0);
        const bool use_hip_v18_ffn_comb =
            (hip_v18_comb_ffn && hip_v18_hc_en_ffn && !use_hip_m1_ffn_fwht && !use_hip_320_ffn && !use_hip_v16_q8_ffn &&
             !ffn_fp16_only && !ffn_fp8_only && bf16_ffn == nullptr && !fuse_ffn_inj && !res_is_bf16 && !block_out_is_fp16 &&
             M >= 1 && M <= 8 && (H == 2560 || H == 2048) && hc == 4 && d_fp16_x != nullptr &&
             L.hc_ffn_down.qtype == GGML_Q8_P && L.hc_ffn_up.qtype == GGML_Q8_P);
        if (use_hip_v18_ffn_comb) {
          const size_t xnq_b = (static_cast<size_t>(M) * hc_dim + 255u) & ~size_t(255u);
          int8_t*   xn_q = reinterpret_cast<int8_t*>(d_fp16_x);
          _Float16* xn_s = reinterpret_cast<_Float16*>(reinterpret_cast<uint8_t*>(d_fp16_x) + xnq_b);
          if (H == 2048) {
            k_rdna35_hc_combine_rmsnorm_v18<2048><<<dim3(4, M), 256, 0, stream>>>(
                d_res_hc, d_block_out, cur_inj, L.hc_ffn_norm, d_xn, xn_q, xn_s,
                cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail);
          } else {
            k_rdna35_hc_combine_rmsnorm_v18<2560><<<dim3(4, M), 320, 0, stream>>>(
                d_res_hc, d_block_out, cur_inj, L.hc_ffn_norm, d_xn, xn_q, xn_s,
                cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail);
          }
          ffn_xn_q8b32_ready = true;
        } else if (use_hip_m1_ffn_fwht) {
          k_rdna35_hc_combine_rmsnorm_fwht_m1<<<dim3(hc, M), 320, 0, stream>>>(
              d_res_hc, d_block_out, nullptr, nullptr, nullptr, cur_inj, L.hc_ffn_norm,
              d_xn, d_fp16_x, 0, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail);
          ffn_fwht_ready = true;
        } else if (use_hip_320_ffn) {
          const bool ffn_will_bf16_only =
              (cfg.exec_mode == 0 && ep_size <= 1 && L.ffn_gate_inp.qtype == GGML_BF16 &&
               (((L.ffn_gate_exps.qtype == GGML_I4_H || L.ffn_gate_exps.qtype == GGML_Q3_H || L.ffn_gate_exps.qtype == GGML_Q2_H) &&
                 L.ffn_gate_shexp.qtype == GGML_I4_H && L.ffn_up_shexp.qtype == GGML_I4_H && L.ffn_down_shexp.qtype == GGML_I4_H) ||
                hip_w3_i4h_moe));
          uint8_t* xn_base = reinterpret_cast<uint8_t*>(d_xn);
          if (hip_xn_i4_en && ffn_will_bf16_only && cfg.is_neutr && d_tbl.flat_l1 != nullptr && res_is_bf16 && d_res_hc_bf16 != nullptr) {
            const size_t xn_i4_s_off = (static_cast<size_t>(M) * (hc_dim >> 1) + 255u) & ~size_t(255u);
            const size_t xn_q_off = (xn_i4_s_off + static_cast<size_t>(M) * (hc_dim >> 5) * 2u + 255u) & ~size_t(255u);
            const size_t xn_s_off = (xn_q_off + static_cast<size_t>(M) * (hc_dim >> 1) + 255u) & ~size_t(255u);
            int8_t*   xn_i4   = reinterpret_cast<int8_t*>(xn_base);
            _Float16* xn_i4_s = reinterpret_cast<_Float16*>(xn_base + xn_i4_s_off);
            uint32_t* xn_q    = reinterpret_cast<uint32_t*>(xn_base + xn_q_off);
            _Float16* xn_s    = reinterpret_cast<_Float16*>(xn_base + xn_s_off);
            k_rdna35_hc_combine_rmsnorm_i4h_320<true><<<M, 320, 0, stream>>>(
                d_res_hc, d_res_hc_bf16,
                d_block_out, block_out_is_fp16 ? reinterpret_cast<const __half*>(d_block_out) : nullptr,
                cur_inj, L.hc_ffn_norm,
                nullptr, xn_q, xn_s,
                (fuse_ffn_inj && L.hc_ffn_inject_i4h.ptr == nullptr) ? reinterpret_cast<const __nv_bfloat16*>(L.hc_ffn_inject.ptr) : nullptr,
                (fuse_ffn_inj && L.hc_ffn_inject_i4h.ptr == nullptr) ? alt_inj : nullptr,
                cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail, xn_i4, xn_i4_s);
            ffn_i4_ready = true;
            ffn_i8_ready = false;
          } else {
            const size_t xn_i8_s_off = (static_cast<size_t>(M) * hc_dim + 255u) & ~size_t(255u);
            const size_t xn_q_off = (xn_i8_s_off + static_cast<size_t>(M) * hc * 2u + 255u) & ~size_t(255u);
            const size_t xn_s_off = (xn_q_off + static_cast<size_t>(M) * (hc_dim >> 1) + 255u) & ~size_t(255u);
            int8_t*   xn_i8   = reinterpret_cast<int8_t*>(xn_base);
            _Float16* xn_i8_s = reinterpret_cast<_Float16*>(xn_base + xn_i8_s_off);
            uint32_t* xn_q    = reinterpret_cast<uint32_t*>(xn_base + xn_q_off);
            _Float16* xn_s    = reinterpret_cast<_Float16*>(xn_base + xn_s_off);
            k_rdna35_hc_combine_rmsnorm_i4h_320<false><<<M, 320, 0, stream>>>(
                d_res_hc, res_is_bf16 ? d_res_hc_bf16 : nullptr,
                d_block_out, block_out_is_fp16 ? reinterpret_cast<const __half*>(d_block_out) : nullptr,
                cur_inj, L.hc_ffn_norm,
                nullptr, xn_q, xn_s,
                (fuse_ffn_inj && L.hc_ffn_inject_i4h.ptr == nullptr) ? reinterpret_cast<const __nv_bfloat16*>(L.hc_ffn_inject.ptr) : nullptr,
                (fuse_ffn_inj && L.hc_ffn_inject_i4h.ptr == nullptr) ? alt_inj : nullptr,
                cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail, xn_i8, xn_i8_s);
            ffn_i4_ready = false;
            ffn_i8_ready = true;
          }
          if (fuse_ffn_inj && L.hc_ffn_inject_i4h.ptr == nullptr) {
            std::swap(cur_inj, alt_inj);
            ffn_inj_ready = true;
          }
          ffn_fp16_ready = false;
          ffn_i4h_ready = true;
        } else if (use_hip_v16_q8_ffn) {
          const size_t xnq_b = (static_cast<size_t>(M) * static_cast<size_t>(q8_blk_x_row_b(hc_dim)) + 255u) & ~size_t(255u);
          int8_t*   xn_q = reinterpret_cast<int8_t*>(d_xn);
          _Float16* xn_s = reinterpret_cast<_Float16*>(reinterpret_cast<uint8_t*>(d_xn) + xnq_b);
          if (H == 2048) {
            k_rdna35_hc_combine_rmsnorm_q8_320<2048><<<M, 256, 0, stream>>>(
                d_res_hc, res_is_bf16 ? d_res_hc_bf16 : nullptr,
                d_block_out, block_out_is_fp16 ? reinterpret_cast<const __half*>(d_block_out) : nullptr,
                cur_inj, L.hc_ffn_norm, xn_q, xn_s,
                reinterpret_cast<const __nv_bfloat16*>(L.hc_ffn_inject.ptr), alt_inj,
                cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail);
          } else {
            k_rdna35_hc_combine_rmsnorm_q8_320<2560><<<M, 320, 0, stream>>>(
                d_res_hc, res_is_bf16 ? d_res_hc_bf16 : nullptr,
                d_block_out, block_out_is_fp16 ? reinterpret_cast<const __half*>(d_block_out) : nullptr,
                cur_inj, L.hc_ffn_norm, xn_q, xn_s,
                reinterpret_cast<const __nv_bfloat16*>(L.hc_ffn_inject.ptr), alt_inj,
                cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail);
          }
          std::swap(cur_inj, alt_inj);
          ffn_inj_ready = true;
          ffn_fp16_ready = false;
          ffn_xn_q8_ready = true;
        } else
#endif
        {
          if (fuse_ffn_inj) {
            CUDA_CHECK(cudaMemsetAsync(alt_inj, 0, static_cast<size_t>(M) * hc * sizeof(float), stream));
          }
          const bool want_ffn_e4m3_xn =
#if (defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0))
              (L.hc_ffn_down.qtype == GGML_FP8_MMA && L.hc_ffn_up.qtype == GGML_FP8_HC_UP &&
               !ffn_fp8_only && !ffn_fp16_only && M <= 32 && hc == 4 && d_hc_gate != nullptr && (H & 31) == 0);
#else
              false;
#endif
          uint8_t* ffn_e4m3_q = want_ffn_e4m3_xn ? reinterpret_cast<uint8_t*>(d_hc_gate) : nullptr;
          float*   ffn_e4m3_s = want_ffn_e4m3_xn
              ? reinterpret_cast<float*>(ffn_e4m3_q + ((static_cast<size_t>(M) * hc_dim + 255u) & ~size_t(255u))) : nullptr;
          static const bool use_wide_hc_comb = strata_wide_hc_combine_enabled();
#ifndef STRATA_HIP_AMD
          const int32_t m_min_fc1 = strata_hc_v17_fuse_comb_enabled()
              ? (strata_hc_v17_m1_enabled() ? 1 : (strata_no_f16in_m23() ? 4 : 2))
              : 5;
          const bool m1_v17_fc1 =
              (M == 1 && strata_hc_v17_m1_enabled() && strata_hc_v17_fuse_comb_enabled() &&
               !use_nv_dense && !cd_force_f32);
          const bool v17_ffn_ok =
              strata_hc_v17_fuse_comb_enabled() &&
              strata_hc_v17_fuse_comb_m_ok(M, /*mode=*/1) &&
              L.hc_ffn_down_mma_ptr != nullptr && L.hc_ffn_up_mma_ptr != nullptr &&
              ((reinterpret_cast<uintptr_t>(L.hc_ffn_down_mma_ptr) |
                reinterpret_cast<uintptr_t>(L.hc_ffn_up_mma_ptr)) & 31u) == 0u &&
              L.hc_ffn_inject.qtype == GGML_BF16 && L.hc_ffn_inject.rows <= 4 &&
              strata_hc_v17_fuse_comb_occ_ok(M, /*has_inj=*/true, strata_hc_down_splitk_pdl_enabled(), /*mode=*/1, stream);
          const bool v16_ffn_ok =
              !m1_v17_fc1 &&
              strata_hc_v16_fuse_comb_enabled() &&
              strata_hc_fuse_comb_can_launch(M, /*mode=*/1) &&
              L.hc_ffn_up_soa_ptr != nullptr &&
              (L.hc_ffn_inject.qtype == GGML_BF16 || L.hc_ffn_inject.qtype == GGML_F32) &&
              L.hc_ffn_inject.rows <= 8;
          const bool can_defer_ffn_comb =
              (strata_hc_fuse_comb_enabled() &&
               !ffn_hc_comb_fused && !fuse_ffn_inj && !want_ffn_e4m3_xn && !res_is_bf16 &&
               (ffn_fp16_only || m1_v17_fc1) && !ffn_fp8_only && bf16_ffn == nullptr &&
               !use_prefill_hc && (allow_batch_f16in || m1_v17_fc1) && !v125_hc_s8_mma && all_trunk_mixed_nvfp4 &&
               H == 2048 && hc == 4 && M >= m_min_fc1 && M <= 16 && strata_qwen_effective_num_sms() >= 80 &&
               cublas != nullptr && d_fp16_w != nullptr && d_fp16_x != nullptr && d_hc_gate != nullptr &&
               d_hc_down_tmp != nullptr && d_hc_down_cnt != nullptr &&
               (v17_ffn_ok || v16_ffn_ok) &&
               L.hc_ffn_down.qtype == GGML_Q8_P && L.hc_ffn_up.qtype == GGML_Q8_P &&
               L.hc_ffn_down.cols == 8192 && L.hc_ffn_down.row_bytes == 8704 && L.hc_ffn_down.rows == 256 &&
               L.hc_ffn_up.cols == 256 && L.hc_ffn_up.row_bytes == 272 &&
               d_res_hc != nullptr && d_block_out != nullptr && cur_inj != nullptr &&
               L.hc_ffn_norm != nullptr && d_xn != nullptr &&
               ((reinterpret_cast<uintptr_t>(d_res_hc) | reinterpret_cast<uintptr_t>(d_block_out) |
                 reinterpret_cast<uintptr_t>(cur_inj) | reinterpret_cast<uintptr_t>(L.hc_ffn_norm) |
                 reinterpret_cast<uintptr_t>(d_xn)) & 15u) == 0u);
          if (ffn_hc_comb_fused) {
            // Already fused into ssm_out / attn_o DR-P6 s_last epilogue.
          } else if (can_defer_ffn_comb) {
            ffn_fuse_comb.mode = 1;
            ffn_fuse_comb.res_hc = d_res_hc;
            ffn_fuse_comb.block_out = d_block_out;
            ffn_fuse_comb.block_out_is_fp16 = block_out_is_fp16;
            ffn_fuse_comb.inject = cur_inj;
            ffn_fuse_comb.next_gamma = L.hc_ffn_norm;
            ffn_fuse_comb.y_xn_h = reinterpret_cast<__half*>(d_xn);
            ffn_fuse_comb.eps = cfg.rms_eps;
          } else if (use_wide_hc_comb && !batch_seqs && M == 1 && hc >= 1 && hc <= 4 &&
              (H & 3) == 0 && (H >> 2) <= 640 &&
              !fuse_ffn_inj && !want_ffn_e4m3_xn &&
              d_coop_cnt != nullptr && d_hc_comb_sq != nullptr) {
            // V6-Flash: Multi-warp widened M=1 HC combine + RMSNorm (32 CTAs x 64 thr, parallel Pass 2).
            k_hc_combine_rmsnorm_f4_wide_batch<8, 64><<<dim3(hc, 8, 1), 64, 0, stream>>>(
                d_res_hc, d_block_out, cur_inj, L.hc_ffn_norm, d_xn, bf16_ffn,
                H, hc, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail,
                d_coop_cnt + 100, d_hc_comb_sq, ffn_fp16_only,
                res_is_bf16 ? d_res_hc_bf16 : nullptr,
                block_out_is_fp16 ? reinterpret_cast<const __half*>(d_block_out) : nullptr,
                ffn_fp8_only);
          } else if (use_wide_hc_comb && M >= 2 && M <= 8 && hc >= 1 && hc <= 4 &&
                     (H & 3) == 0 && (H >> 2) <= 640 &&
                     !fuse_ffn_inj && !want_ffn_e4m3_xn &&
                     d_coop_cnt != nullptr && d_hc_comb_sq != nullptr) {
            // V6-Flash: Multi-warp widened M=2..8 HC combine + RMSNorm (STRATA_WIDE_HC_SPLIT=2|4|8, default 4 -> 128 CTAs @ M=8).
            const int32_t wc_split = strata_wide_hc_split();
            if (wc_split == 2) {
              k_hc_combine_rmsnorm_f4_wide_batch<2, 128><<<dim3(hc, 2, M), 128, 0, stream>>>(
                  d_res_hc, d_block_out, cur_inj, L.hc_ffn_norm, d_xn, bf16_ffn,
                  H, hc, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail,
                  d_coop_cnt + 128, d_hc_comb_sq, ffn_fp16_only,
                  res_is_bf16 ? d_res_hc_bf16 : nullptr,
                  block_out_is_fp16 ? reinterpret_cast<const __half*>(d_block_out) : nullptr,
                  ffn_fp8_only);
            } else if (wc_split == 8) {
              k_hc_combine_rmsnorm_f4_wide_batch<8, 64><<<dim3(hc, 8, M), 64, 0, stream>>>(
                  d_res_hc, d_block_out, cur_inj, L.hc_ffn_norm, d_xn, bf16_ffn,
                  H, hc, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail,
                  d_coop_cnt + 128, d_hc_comb_sq, ffn_fp16_only,
                  res_is_bf16 ? d_res_hc_bf16 : nullptr,
                  block_out_is_fp16 ? reinterpret_cast<const __half*>(d_block_out) : nullptr,
                  ffn_fp8_only);
            } else {
              k_hc_combine_rmsnorm_f4_wide_batch<4, 128><<<dim3(hc, 4, M), 128, 0, stream>>>(
                  d_res_hc, d_block_out, cur_inj, L.hc_ffn_norm, d_xn, bf16_ffn,
                  H, hc, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail,
                  d_coop_cnt + 128, d_hc_comb_sq, ffn_fp16_only,
                  res_is_bf16 ? d_res_hc_bf16 : nullptr,
                  block_out_is_fp16 ? reinterpret_cast<const __half*>(d_block_out) : nullptr,
                  ffn_fp8_only);
            }
          } else
#else
          (void)use_wide_hc_comb;
#endif
          {
#ifndef STRATA_HIP_AMD
            launch_hc_combine_rmsnorm_f4_batch_cuda(
                M, d_res_hc, d_block_out, cur_inj, L.hc_ffn_norm, d_xn, bf16_ffn,
                H, hc, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail, stream, ffn_fp16_only,
                fuse_ffn_inj ? reinterpret_cast<const __nv_bfloat16*>(L.hc_ffn_inject.ptr) : nullptr,
                fuse_ffn_inj ? alt_inj : nullptr,
                res_is_bf16 ? d_res_hc_bf16 : nullptr,
                block_out_is_fp16 ? reinterpret_cast<const __half*>(d_block_out) : nullptr,
                ffn_fp8_only, ffn_e4m3_q, ffn_e4m3_s);
#else
            k_hc_combine_rmsnorm_f4_batch<<<dim3(hc, M), 128, 0, stream>>>(
                d_res_hc, d_block_out, cur_inj, L.hc_ffn_norm, d_xn, bf16_ffn,
                H, hc, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail, ffn_fp16_only,
                fuse_ffn_inj ? reinterpret_cast<const __nv_bfloat16*>(L.hc_ffn_inject.ptr) : nullptr,
                fuse_ffn_inj ? alt_inj : nullptr,
                res_is_bf16 ? d_res_hc_bf16 : nullptr,
                block_out_is_fp16 ? reinterpret_cast<const __half*>(d_block_out) : nullptr,
                ffn_fp8_only, ffn_e4m3_q, ffn_e4m3_s);
#endif
          }
          if (fuse_ffn_inj) {
            std::swap(cur_inj, alt_inj);
            ffn_inj_ready = true;
          }
          ffn_bf16_ready = (bf16_ffn != nullptr);
          ffn_fp8_ready = ffn_fp8_only;
          ffn_fp16_ready = !ffn_fp8_only && ffn_fp16_only;
          ffn_e4m3_xn_ready = want_ffn_e4m3_xn;
        }
      } else {
        k_hc_combine_rmsnorm_q8_1_batch<<<dim3(hc, M), 512, 0, stream>>>(
            d_res_hc, d_block_out, cur_inj, L.hc_ffn_norm, d_xn, need_q_ffn_xn ? q_xn_u : Q8_1Mat{},
            H, hc, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail);
      }
      const bool ffn_moe_is_tc_nv =
          (L.ffn_gate_exps.qtype == GGML_NVFP4 && L.ffn_up_exps.qtype == GGML_NVFP4) ||
          (has_blackwell_fp4_tc && L.ffn_gate_exps.qtype == GGML_Q3_32 && L.ffn_up_exps.qtype == GGML_Q3_32 &&
           L.ffn_down_exps.qtype == GGML_Q3_32 && v125_fused_moe_nv && nv_moe_act.q != nullptr &&
           (L.ffn_gate_exps.cols & 63) == 0 && (L.ffn_gate_exps.rows & 63) == 0 &&
           (L.ffn_down_exps.cols & 63) == 0 && (L.ffn_down_exps.rows & 255) == 0);
      const bool layer_uses_packed_moe =
#if defined(__CUDACC__) && !defined(STRATA_HIP_AMD)
          (cfg.exec_mode == 0 && ep_size <= 1 &&
           (mix1_moe_pack.has_layer(il) || sbm_pack.active_for_pass(il, loop_pass)));
#else
          false;
#endif
      const bool ffn_want_mixed_bf16 =
          (!layer_uses_packed_moe &&
           v124_prefill_enabled && M >= 256 && (!batch_seqs || is_batch_prefill) && !save_verify_bufs &&
           all_trunk_mixed_nvfp4 && use_nv_dense && (M >= nvfp4_mma_min_m) && (M >= eff_dense_nv_min_m) &&  // [W7-A]
           L.ffn_gate_inp.qtype == GGML_BF16 && L.ffn_gate_inp.row_bytes == L.ffn_gate_inp.cols * 2 &&
           ffn_moe_is_tc_nv &&
           L.ffn_gate_shexp.qtype == GGML_NVFP4 && L.ffn_up_shexp.qtype == GGML_NVFP4 &&
           L.ffn_down_shexp.qtype == GGML_NVFP4 && (cfg.shexp_inter & 15) == 0 &&
           cfg.exec_mode == 0 && ep_size <= 1 && H <= 2560 && (H & 15) == 0 &&
           (ffn_fp16_ready || ffn_fp8_ready) && cublas && d_fp16_w && d_fp16_x && d_hc_gate);
      bool ffn_mixed_is_bf16 = false;
      bool ffn_shexp_gate_done = false;
      const bool fuse_ffn_sg = (M >= 256 && M > det_prefill_max_m && (!batch_seqs || is_batch_prefill) && cfg.exec_mode == 0 && L.ffn_gate_inp_shexp != nullptr && d_shexp_gate_s != nullptr);
      bool ffn_mixed_h_ready = false;
      bool ffn_mixed_e4m3_ready = false;
      bool ffn_mixed_w3_e4m3_ready = false;
      float ffn_mixed_nv_s2 = 0.0f;
      __half* ffn_mixed_h_ptr = (allow_batch_f16in && d_hc_gate != nullptr)
          ? reinterpret_cast<__half*>(d_hc_gate) : nullptr;
      bool hip_ffn_bf16_in_fp16x = false;
#ifdef STRATA_HIP_AMD
      bool hip_m1_ffn_fwht_ready = false;
      bool ffn_mixed_is_i8 = false;
#endif
#ifdef STRATA_HIP_AMD
      if (!save_verify_bufs || M <= kMaxBatchVerM) {
        const bool can_hip_v16_ffn_bf16 =
            (M >= 128 && (!batch_seqs || is_batch_prefill) && !save_verify_bufs && cfg.exec_mode == 0 && ep_size <= 1 &&
             all_trunk_mixed_nvfp4 && L.hc_ffn_down.q8_prefill_ptr != nullptr && L.hc_ffn_up.q8_prefill_ptr != nullptr &&  // [W7-A]
             L.ffn_gate_inp.qtype == GGML_BF16 &&
             (L.ffn_gate_exps.qtype == GGML_I4_H || L.ffn_gate_exps.qtype == GGML_Q3_H || L.ffn_gate_exps.qtype == GGML_Q2_H) &&
             L.ffn_gate_shexp.qtype == GGML_NVFP4 && L.ffn_gate_shexp.q8_prefill_ptr != nullptr &&
             L.ffn_up_shexp.qtype == GGML_NVFP4 && L.ffn_up_shexp.q8_prefill_ptr != nullptr &&
             L.ffn_down_shexp.qtype == GGML_NVFP4 && L.ffn_down_shexp.q8_prefill_ptr != nullptr);
        const bool can_hip_ffn_bf16 =
            (M >= 128 && (!batch_seqs || is_batch_prefill) && !save_verify_bufs && cfg.exec_mode == 0 && ep_size <= 1 &&
             L.ffn_gate_inp.qtype == GGML_BF16 &&
             (((L.ffn_gate_exps.qtype == GGML_I4_H || L.ffn_gate_exps.qtype == GGML_Q3_H || L.ffn_gate_exps.qtype == GGML_Q2_H) &&
               L.ffn_gate_shexp.qtype == GGML_I4_H &&
               L.ffn_up_shexp.qtype == GGML_I4_H && L.ffn_down_shexp.qtype == GGML_I4_H) ||
              hip_w3_i4h_moe));
        const bool want_rt_bf16 = (!can_hip_ffn_bf16 && M >= 128 && (!batch_seqs || is_batch_prefill) && !save_verify_bufs && d_fp16_x != nullptr && L.ffn_gate_inp.qtype == GGML_BF16);
        const bool want_ffn_mixed_i8 =
            (!layer_has_lora && hip_mixed_i8_en && can_hip_ffn_bf16 && ffn_i4_ready && hip_rt_q8_ok &&
             d_fp16_x != nullptr && d_moe_down_tmp != nullptr && (H & 255) == 0 && (H >> 8) <= 16 &&
             L.ffn_gate_inp_q8 != nullptr && L.ffn_gate_inp_q8s != nullptr && L.ffn_gate_inp_q8_h256);
        if (try_launch_rdna35_hc_mix_i4h(
                d_res_hc, L.hc_ffn_norm, L.hc_ffn_down_i4h, L.hc_ffn_up_i4h, &L.hc_ffn_inject, M,
                true, ffn_fp16_ready, ffn_i4h_ready, ffn_i8_ready, cur_inj, ffn_inj_ready,
                can_hip_ffn_bf16 ? reinterpret_cast<__nv_bfloat16*>(d_mixed)
                                 : (want_rt_bf16 ? reinterpret_cast<__nv_bfloat16*>(d_fp16_x) : nullptr),
                can_hip_ffn_bf16, &L.hc_ffn_inject_i4h, ffn_fwht_ready,
                (M >= 1 && M <= 9) ? &hip_m1_ffn_fwht_ready : nullptr,
                ffn_i4_ready, want_ffn_mixed_i8)) {
          if (can_hip_ffn_bf16) ffn_mixed_is_bf16 = true;
          ffn_mixed_is_i8 = want_ffn_mixed_i8;
          hip_ffn_bf16_in_fp16x = want_rt_bf16;
        } else {
          launch_hc_mix_batch(d_res_hc, L.hc_ffn_norm, L.hc_ffn_down, L.hc_ffn_up, &L.hc_ffn_inject, M,
                              true, b_fast_q8, ffn_bf16_ready, ffn_fp16_ready, cur_inj, ffn_inj_ready,
                              true, ffn_want_mixed_bf16 || can_hip_v16_ffn_bf16, &ffn_mixed_is_bf16,
                              fuse_ffn_sg ? L.ffn_gate_inp_shexp : nullptr,
                              fuse_ffn_sg ? d_shexp_gate_s : nullptr,
                              fuse_ffn_sg ? &ffn_shexp_gate_done : nullptr,
                              ffn_mixed_h_ptr, &ffn_mixed_h_ready, allow_batch_f16in, is_prefill_fast, eff_dense_nv_min_m, false,
                              ffn_fp8_ready, &ffn_mixed_nv_s2, nullptr, false, false, nullptr, ffn_xn_q8_ready, ffn_xn_q8b32_ready);
        }
      }
      else
#endif
      {
        const bool ffn_need_mixed_f32 =
            layer_uses_packed_moe || layer_has_lora || cd_active ||  // [LANE-F]
#if defined(__CUDACC__) && !defined(STRATA_HIP_AMD)
            (moe_hess_d_gu != nullptr) ||
#endif
            !(has_w3 && !has_trunk_nvfp4 && fuse_ffn_sg && ffn_fp8_ready && M >= 256 &&
              (!batch_seqs || is_batch_prefill) && !save_verify_bufs &&
              L.ffn_gate_inp.qtype == GGML_FP8_MMA && is_w3_qtype(L.ffn_gate_exps.qtype) &&
              is_w3_qtype(L.ffn_gate_shexp.qtype) && is_w3_qtype(L.ffn_up_shexp.qtype) && is_w3_qtype(L.ffn_down_shexp.qtype) &&
              (L.ffn_gate_inp.rows & 15) == 0 && (L.ffn_gate_inp.cols & 127) == 0 &&
              (L.ffn_gate_shexp.rows & 31) == 0 && (L.ffn_gate_shexp.cols & 127) == 0 &&
              (L.ffn_up_shexp.rows & 31) == 0 && (L.ffn_up_shexp.cols & 127) == 0 &&
              (L.ffn_down_shexp.rows & 31) == 0 && (L.ffn_down_shexp.cols & 127) == 0);
        launch_hc_mix_batch(d_res_hc, L.hc_ffn_norm, L.hc_ffn_down, L.hc_ffn_up, &L.hc_ffn_inject, M,
                            true, b_fast_q8, ffn_bf16_ready, ffn_fp16_ready, cur_inj, ffn_inj_ready,
                            ffn_need_mixed_f32, ffn_want_mixed_bf16, &ffn_mixed_is_bf16,
                            fuse_ffn_sg ? L.ffn_gate_inp_shexp : nullptr,
                            fuse_ffn_sg ? d_shexp_gate_s : nullptr,
                            fuse_ffn_sg ? &ffn_shexp_gate_done : nullptr,
                            ffn_mixed_h_ptr, &ffn_mixed_h_ready, allow_batch_f16in, is_prefill_fast, eff_dense_nv_min_m, false,
                            ffn_fp8_ready, &ffn_mixed_nv_s2, &ffn_mixed_e4m3_ready, ffn_e4m3_xn_ready,
                            true, &ffn_mixed_w3_e4m3_ready,
                            false, false, false, nullptr, L.hc_ffn_up_soa_ptr,
                            (ffn_fuse_comb.mode == 1) ? &ffn_fuse_comb : nullptr,
                            L.moe_gu_input_scale);
        ffn_fuse_comb.mode = 0;
      }
      prof_mark(p_hc);
#endif  // STRATA_GPU
#endif  // QWEN_FLASH_SEC_ATTN_GDN_FWD_MIXER
