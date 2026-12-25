// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/glimmer/strata_glimmer_attn_kv.cuh (inside namespace glimmer_attn).
// =============================================================================
// 4. Exact Muse Glimmer 1.5 Norm Kernels & Fused PostNorm+Res+PreNorm(+NVFP4)
// =============================================================================

enum class NormMode : int32_t {
  UNWEIGHTED   = 0,  // y = bf16(x * rsqrt(mean(x^2) + eps))            [embed_norm, q/k_norm]
  CENTERED     = 1,  // y = bf16(x * rsqrt(mean(x^2) + eps) * (1 + w))  [all 4 per-layer norms]
  NON_CENTERED = 2,  // y = bf16(x * rsqrt(mean(x^2) + eps) * w)        [final model.norm]
};

template <NormMode MODE>
__global__ __launch_bounds__(256, 4)
void k_glimmer_rmsnorm(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int32_t M,
    int32_t D,
    float eps,
    __half* __restrict__ pre_f16_out = nullptr) {
  const int32_t row = blockIdx.x;
  if (row >= M) return;
  const int32_t tid = threadIdx.x;
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const __nv_bfloat16* x_row = x + static_cast<int64_t>(row) * D;
  __nv_bfloat16* y_row = y + static_cast<int64_t>(row) * D;
  __half* f16_row = pre_f16_out ? (pre_f16_out + static_cast<int64_t>(row) * D) : nullptr;

  pdl_wait_prior();

  float sum_sq = 0.0f;
  const int32_t n_vec = D >> 3;
  const uint4* x4 = reinterpret_cast<const uint4*>(x_row);
  for (int32_t i = tid; i < n_vec; i += 256) {
    const uint4 v = __ldg(x4 + i);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 f = __bfloat1622float2(b2[k]);
      sum_sq = fmaf(f.x, f.x, sum_sq);
      sum_sq = fmaf(f.y, f.y, sum_sq);
    }
  }
  for (int32_t i = (n_vec << 3) + tid; i < D; i += 256) {
    const float fv = bf16_to_f32(__ldg(x_row + i));
    sum_sq = fmaf(fv, fv, sum_sq);
  }

  __shared__ float s_red[8];
  sum_sq = warp_reduce_sum(sum_sq);
  if (lane == 0) s_red[warp] = sum_sq;
  __syncthreads();
  float tot = (tid < 8) ? s_red[tid] : 0.0f;
  tot = warp_reduce_sum(tot);
  __shared__ float s_inv;
  if (tid == 0) s_inv = rsqrtf(tot / static_cast<float>(D) + eps);
  __syncthreads();
  const float inv = s_inv;

  uint4* y4 = reinterpret_cast<uint4*>(y_row);
  uint4* f16_4 = reinterpret_cast<uint4*>(f16_row);
  const uint4* w4 = reinterpret_cast<const uint4*>(w);
  for (int32_t i = tid; i < n_vec; i += 256) {
    const uint4 xv = __ldg(x4 + i);
    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
    uint4 wv;
    if constexpr (MODE != NormMode::UNWEIGHTED) {
      wv = __ldg(w4 + i);
    }
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
    uint4 yv;
    __nv_bfloat162* yb = reinterpret_cast<__nv_bfloat162*>(&yv);
    uint4 f16v;
    __half2* f16b = reinterpret_cast<__half2*>(&f16v);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      float2 fx = __bfloat1622float2(xb[k]);
      if constexpr (MODE == NormMode::UNWEIGHTED) {
        fx.x *= inv;
        fx.y *= inv;
      } else if constexpr (MODE == NormMode::CENTERED) {
        const float2 fw = __bfloat1622float2(wb[k]);
        fx.x = (fx.x * inv) * (1.0f + fw.x);
        fx.y = (fx.y * inv) * (1.0f + fw.y);
      } else {
        const float2 fw = __bfloat1622float2(wb[k]);
        fx.x = (fx.x * inv) * fw.x;
        fx.y = (fx.y * inv) * fw.y;
      }
      const __nv_bfloat162 b2 = __float22bfloat162_rn(fx);
      yb[k] = b2;
      if (f16_4) f16b[k] = bf16x2_to_f16x2_clamped(b2);
    }
    y4[i] = yv;
    if (f16_4) f16_4[i] = f16v;
  }
  for (int32_t i = (n_vec << 3) + tid; i < D; i += 256) {
    float fv = bf16_to_f32(__ldg(x_row + i)) * inv;
    if constexpr (MODE == NormMode::CENTERED) {
      fv *= (1.0f + bf16_to_f32(__ldg(w + i)));
    } else if constexpr (MODE == NormMode::NON_CENTERED) {
      fv *= bf16_to_f32(__ldg(w + i));
    }
    const __nv_bfloat16 bv = f32_to_bf16(fv);
    y_row[i] = bv;
    if (f16_row) f16_row[i] = bf16_to_f16_clamped(bv);
  }

  pdl_launch_dependents();
}

template <bool PRE_IS_CENTERED, bool EMIT_NVFP4>
__global__ __launch_bounds__(256, 3)
void k_fused_postnorm_res_prenorm(
    const __nv_bfloat16* __restrict__ sub_out,
    const __nv_bfloat16* __restrict__ res_in,
    const __nv_bfloat16* __restrict__ w_post,
    const __nv_bfloat16* __restrict__ w_pre,
    __nv_bfloat16* __restrict__ res_out,
    __nv_bfloat16* __restrict__ pre_bf16_out,
    uint8_t* __restrict__ nvfp4_q_out,
    uint8_t* __restrict__ nvfp4_sc_out,
    float* __restrict__ nvfp4_s2_out,
    int32_t M,
    int32_t D,
    float eps_post,
    float eps_pre,
    float static_input_scale,
    const float* __restrict__ d_static_input_scale,
    __half* __restrict__ pre_f16_out = nullptr,
    __nv_bfloat16* __restrict__ tap_out_bf16 = nullptr,
    int32_t tap_row_stride = 0) {
  const int32_t row = blockIdx.x;
  if (row >= M) return;
  const int32_t tid = threadIdx.x;
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  extern __shared__ __nv_bfloat16 s_buf[];
  __shared__ float s_red[8];
  __shared__ float s_scalar;

  const __nv_bfloat16* sub_row = sub_out + static_cast<int64_t>(row) * D;
  const __nv_bfloat16* rin_row = res_in  + static_cast<int64_t>(row) * D;
  __nv_bfloat16*       rout_row = res_out + static_cast<int64_t>(row) * D;
  const int64_t        tap_stride = (tap_row_stride > 0) ? static_cast<int64_t>(tap_row_stride)
                                                         : static_cast<int64_t>(D);
  uint4*               tap4 = tap_out_bf16
                                  ? reinterpret_cast<uint4*>(tap_out_bf16 + static_cast<int64_t>(row) * tap_stride)
                                  : nullptr;

  const int32_t n_vec = D >> 3;
  const uint4* sub4  = reinterpret_cast<const uint4*>(sub_row);
  const uint4* rin4  = reinterpret_cast<const uint4*>(rin_row);
  const uint4* wp4   = reinterpret_cast<const uint4*>(w_post);
  const uint4* wpre4 = reinterpret_cast<const uint4*>(w_pre);
  uint4*       rout4 = reinterpret_cast<uint4*>(rout_row);
  uint4*       sbuf4 = reinterpret_cast<uint4*>(s_buf);

  pdl_wait_prior();

  float sum_sq_post = 0.0f;
  for (int32_t i = tid; i < n_vec; i += 256) {
    const uint4 sv = __ldg(sub4 + i);
    sbuf4[i] = sv;
    const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&sv);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 f = __bfloat1622float2(sb[k]);
      sum_sq_post = fmaf(f.x, f.x, sum_sq_post);
      sum_sq_post = fmaf(f.y, f.y, sum_sq_post);
    }
  }
  sum_sq_post = warp_reduce_sum(sum_sq_post);
  if (lane == 0) s_red[warp] = sum_sq_post;
  __syncthreads();
  float tot_post = (tid < 8) ? s_red[tid] : 0.0f;
  tot_post = warp_reduce_sum(tot_post);
  if (tid == 0) s_scalar = rsqrtf(tot_post / static_cast<float>(D) + eps_post);
  __syncthreads();
  const float inv_post = s_scalar;

  float sum_sq_pre = 0.0f;
  for (int32_t i = tid; i < n_vec; i += 256) {
    const uint4 sv  = sbuf4[i];
    const uint4 wpv = __ldg(wp4 + i);
    const uint4 rv  = __ldg(rin4 + i);
    const __nv_bfloat162* sb  = reinterpret_cast<const __nv_bfloat162*>(&sv);
    const __nv_bfloat162* wpb = reinterpret_cast<const __nv_bfloat162*>(&wpv);
    const __nv_bfloat162* rb  = reinterpret_cast<const __nv_bfloat162*>(&rv);
    uint4 out_rv;
    __nv_bfloat162* orb = reinterpret_cast<__nv_bfloat162*>(&out_rv);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 fs = __bfloat1622float2(sb[k]);
      const float2 fw = __bfloat1622float2(wpb[k]);
      const float2 fr = __bfloat1622float2(rb[k]);
      const __nv_bfloat162 post_b2 = __floats2bfloat162_rn(
          (fs.x * inv_post) * (1.0f + fw.x),
          (fs.y * inv_post) * (1.0f + fw.y));
      const float2 fp = __bfloat1622float2(post_b2);
      const __nv_bfloat162 res_b2 = __floats2bfloat162_rn(fr.x + fp.x, fr.y + fp.y);
      orb[k] = res_b2;
      const float2 fn = __bfloat1622float2(res_b2);
      sum_sq_pre = fmaf(fn.x, fn.x, sum_sq_pre);
      sum_sq_pre = fmaf(fn.y, fn.y, sum_sq_pre);
    }
    rout4[i] = out_rv;
    if (tap4) tap4[i] = out_rv;
    sbuf4[i] = out_rv;
  }
  sum_sq_pre = warp_reduce_sum(sum_sq_pre);
  if (lane == 0) s_red[warp] = sum_sq_pre;
  __syncthreads();
  float tot_pre = (tid < 8) ? s_red[tid] : 0.0f;
  tot_pre = warp_reduce_sum(tot_pre);
  if (tid == 0) s_scalar = rsqrtf(tot_pre / static_cast<float>(D) + eps_pre);
  __syncthreads();
  const float inv_pre = s_scalar;

  uint4* pre4 = pre_bf16_out ? reinterpret_cast<uint4*>(pre_bf16_out + static_cast<int64_t>(row) * D)
                             : nullptr;
  uint4* pref164 = pre_f16_out ? reinterpret_cast<uint4*>(pre_f16_out + static_cast<int64_t>(row) * D)
                               : nullptr;
  float row_amax = 0.0f;
  for (int32_t i = tid; i < n_vec; i += 256) {
    const uint4 rv = sbuf4[i];
    const uint4 wv = __ldg(wpre4 + i);
    const __nv_bfloat162* rb = reinterpret_cast<const __nv_bfloat162*>(&rv);
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
    uint4 pv;
    __nv_bfloat162* pb = reinterpret_cast<__nv_bfloat162*>(&pv);
    uint4 f16v;
    __half2* f16b = reinterpret_cast<__half2*>(&f16v);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 fr = __bfloat1622float2(rb[k]);
      const float2 fw = __bfloat1622float2(wb[k]);
      float vx, vy;
      if constexpr (PRE_IS_CENTERED) {
        vx = (fr.x * inv_pre) * (1.0f + fw.x);
        vy = (fr.y * inv_pre) * (1.0f + fw.y);
      } else {
        vx = (fr.x * inv_pre) * fw.x;
        vy = (fr.y * inv_pre) * fw.y;
      }
      const __nv_bfloat162 b2 = __floats2bfloat162_rn(vx, vy);
      pb[k] = b2;
      if (pref164) {
        f16b[k] = bf16x2_to_f16x2_clamped(b2);
      }
      if constexpr (EMIT_NVFP4) {
        const float2 fb = __bfloat1622float2(b2);
        row_amax = fmaxf(row_amax, fmaxf(fabsf(fb.x), fabsf(fb.y)));
      }
    }
    if (pre4) pre4[i] = pv;
    if (pref164) pref164[i] = f16v;
    if constexpr (EMIT_NVFP4) sbuf4[i] = pv;
  }

  if constexpr (EMIT_NVFP4) {
    float s2_val = static_input_scale;
    if (d_static_input_scale != nullptr) {
      s2_val = __ldg(d_static_input_scale);
    }
    if (!(s2_val > 0.0f)) {
      row_amax = warp_reduce_max(row_amax);
      if (lane == 0) s_red[warp] = row_amax;
      __syncthreads();
      float tot_am = (tid < 8) ? s_red[tid] : 0.0f;
      tot_am = warp_reduce_max(tot_am);
      if (tid == 0) {
        s_scalar = __fdiv_rn(fmaxf(tot_am, 1.0e-12f), kNvfp4Denom);
        nvfp4_s2_out[row] = s_scalar;
      }
      __syncthreads();
      s2_val = s_scalar;
    } else {
      __syncthreads();
      if (tid == 0) nvfp4_s2_out[row] = s2_val;
    }
    const float inv_s2 = __fdiv_rn(1.0f, s2_val);

    const int32_t n_blk16 = D >> 4;
    uint2* q_row = reinterpret_cast<uint2*>(nvfp4_q_out + static_cast<int64_t>(row) * (D >> 1));
    uint8_t* sc_row = nvfp4_sc_out + static_cast<int64_t>(row) * n_blk16;
    for (int32_t b = tid; b < n_blk16; b += 256) {
      const uint4 u0 = sbuf4[b * 2 + 0];
      const uint4 u1 = sbuf4[b * 2 + 1];
      const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
      const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
      float v[16];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 f0 = __bfloat1622float2(b0[k]);
        const float2 f1 = __bfloat1622float2(b1[k]);
        v[k * 2 + 0]     = f0.x;
        v[k * 2 + 1]     = f0.y;
        v[8 + k * 2 + 0] = f1.x;
        v[8 + k * 2 + 1] = f1.y;
      }
      uint2 q_blk;
      uint8_t sc_blk;
      quant_block16_nvfp4<false>(v, inv_s2, q_blk, sc_blk);
      q_row[b] = q_blk;
      sc_row[b] = sc_blk;
    }
  }

  pdl_launch_dependents();
}

static inline void launch_rmsnorm_unweighted(
    const __nv_bfloat16* x, __nv_bfloat16* y,
    int32_t M, int32_t D = kHidden, float eps = kRmsEps, cudaStream_t stream = nullptr,
    __half* pre_f16_out = nullptr) {
  if (M <= 0) return;
  launch_kernel_pdl(
      k_glimmer_rmsnorm<NormMode::UNWEIGHTED>, dim3(M), dim3(256), 0, stream,
      x, static_cast<const __nv_bfloat16*>(nullptr), y, M, D, eps, pre_f16_out);
}

static inline void launch_rmsnorm_centered(
    const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* y,
    int32_t M, int32_t D = kHidden, float eps = kRmsEps, cudaStream_t stream = nullptr,
    __half* pre_f16_out = nullptr) {
  if (M <= 0) return;
  launch_kernel_pdl(
      k_glimmer_rmsnorm<NormMode::CENTERED>, dim3(M), dim3(256), 0, stream,
      x, w, y, M, D, eps, pre_f16_out);
}

static inline void launch_rmsnorm_final(
    const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* y,
    int32_t M, int32_t D = kHidden, float eps = kRmsEps, cudaStream_t stream = nullptr,
    __half* pre_f16_out = nullptr) {
  if (M <= 0) return;
  launch_kernel_pdl(
      k_glimmer_rmsnorm<NormMode::NON_CENTERED>, dim3(M), dim3(256), 0, stream,
      x, w, y, M, D, eps, pre_f16_out);
}

static inline void launch_fused_postnorm_res_prenorm(
    const __nv_bfloat16* sublayer_out,
    const __nv_bfloat16* res_in,
    const __nv_bfloat16* w_post,
    const __nv_bfloat16* w_pre,
    __nv_bfloat16* res_out,
    __nv_bfloat16* pre_out,
    int32_t M,
    int32_t D = kHidden,
    float eps_post = kPostNormEps,
    float eps_pre = kRmsEps,
    bool pre_is_centered = true,
    cudaStream_t stream = nullptr,
    __half* pre_f16_out = nullptr,
    __nv_bfloat16* tap_out_bf16 = nullptr,
    int32_t tap_row_stride = 0) {
  if (M <= 0) return;
  const size_t smem = static_cast<size_t>(D) * sizeof(__nv_bfloat16);
  if (pre_is_centered) {
    launch_kernel_pdl(
        k_fused_postnorm_res_prenorm<true, false>, dim3(M), dim3(256), smem, stream,
        sublayer_out, res_in, w_post, w_pre, res_out, pre_out,
        static_cast<uint8_t*>(nullptr), static_cast<uint8_t*>(nullptr), static_cast<float*>(nullptr),
        M, D, eps_post, eps_pre, 0.0f, static_cast<const float*>(nullptr),
        pre_f16_out, tap_out_bf16, tap_row_stride);
  } else {
    launch_kernel_pdl(
        k_fused_postnorm_res_prenorm<false, false>, dim3(M), dim3(256), smem, stream,
        sublayer_out, res_in, w_post, w_pre, res_out, pre_out,
        static_cast<uint8_t*>(nullptr), static_cast<uint8_t*>(nullptr), static_cast<float*>(nullptr),
        M, D, eps_post, eps_pre, 0.0f, static_cast<const float*>(nullptr),
        pre_f16_out, tap_out_bf16, tap_row_stride);
  }
}

static inline void launch_fused_postnorm_res_prenorm_nvfp4(
    const __nv_bfloat16* sublayer_out,
    const __nv_bfloat16* res_in,
    const __nv_bfloat16* w_post,
    const __nv_bfloat16* w_pre,
    __nv_bfloat16* res_out,
    NVFP4ActView pre_nvfp4_out,
    __nv_bfloat16* pre_bf16_opt,
    int32_t M,
    int32_t D = kHidden,
    float eps_post = kPostNormEps,
    float eps_pre = kRmsEps,
    float static_input_scale = 0.0f,
    const float* d_static_input_scale = nullptr,
    cudaStream_t stream = nullptr,
    __half* pre_f16_out = nullptr,
    __nv_bfloat16* tap_out_bf16 = nullptr,
    int32_t tap_row_stride = 0) {
  if (M <= 0) return;
  const size_t smem = static_cast<size_t>(D) * sizeof(__nv_bfloat16);
  launch_kernel_pdl(
      k_fused_postnorm_res_prenorm<true, true>, dim3(M), dim3(256), smem, stream,
      sublayer_out, res_in, w_post, w_pre, res_out, pre_bf16_opt,
      pre_nvfp4_out.q, pre_nvfp4_out.sc, pre_nvfp4_out.s2,
      M, D, eps_post, eps_pre, static_input_scale, d_static_input_scale,
      pre_f16_out, tap_out_bf16, tap_row_stride);
}

// =============================================================================
// 5. Fused QK-Norm (unweighted 1e-5) + NeoX RoPE/NoPE + Head-Grouped KV Store
// =============================================================================

__device__ __forceinline__ void compute_rope_cos_sin_f64(
    int32_t pos, int32_t pair_idx, float rope_theta, float& c_out, float& s_out) {
  constexpr double kTwoPi    = 6.283185307179586476925286766559;
  constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
  static constexpr double kRopeInvFreq500k[64] = {
      1.00000000000000000e+00, 8.14617233856544720e-01, 6.63601237696088475e-01, 5.40581004635766971e-01,
      4.40366602671780516e-01, 3.58730223751289878e-01, 2.92227822573015106e-01, 2.38053820480350731e-01,
      1.93922744748685788e-01, 1.57972809909043194e-01, 1.28687373432650493e-01, 1.04830952177969963e-01,
      8.53971002857656092e-02, 6.95659496141603217e-02, 5.66696214452910504e-02, 4.61640502654605198e-02,
      3.76060309308639401e-02, 3.06345208932240452e-02, 2.49554086705586972e-02, 2.03291059809701594e-02,
      1.65604400809944430e-02, 1.34904198902267465e-02, 1.09895285345398240e-02, 8.95225933619439931e-03,
      7.29266473721710932e-03, 5.94073037567496680e-03, 4.83942134571989369e-03, 3.94227603011665720e-03,
      3.21144599475259133e-03, 2.61609925292503572e-03, 2.13111953691196574e-03, 1.73604670217686612e-03,
      1.41421356237309546e-03, 1.15204274026278102e-03, 9.38473870357380566e-04, 7.64496988317174987e-04,
      6.22772421914596203e-04, 5.07321147662209422e-04, 4.13272549985516666e-04, 3.36658941498042222e-04,
      2.74248175676207245e-04, 2.23407290259555660e-04, 1.81991428814625437e-04, 1.48253354326570436e-04,
      1.20769737411465016e-04, 9.83811094237088961e-05, 8.01429472224797935e-05, 6.52858259794875340e-05,
      5.31829589694498832e-05, 4.33237549239993830e-05, 3.52922773964672333e-05, 2.87496973892079957e-05,
      2.34199989614093449e-05, 1.90783347708664297e-05, 1.55415402976323475e-05, 1.26604065671272842e-05,
      1.03133853772124613e-05, 8.40146146768135334e-06, 6.84397530115493007e-06, 5.57522022840934191e-06,
      4.54167048060787121e-06, 3.69972304400070862e-06, 3.01385815213917247e-06, 2.45514079113161014e-06
  };
  const double inv_freq = (rope_theta == 500000.0f && static_cast<uint32_t>(pair_idx) < 64u)
                              ? kRopeInvFreq500k[pair_idx]
                              : exp(-log(static_cast<double>(rope_theta)) *
                                    (static_cast<double>(2 * pair_idx) / static_cast<double>(kHd)));
  double ang = static_cast<double>(pos) * inv_freq;
  ang -= kTwoPi * rint(ang * kInvTwoPi);
  sincosf(static_cast<float>(ang), &s_out, &c_out);
}

template <bool IS_GLOBAL, bool GLOBAL_IS_NVFP4, bool IS_NEOX>
__global__ __launch_bounds__(64, 8)
void k_fused_qknorm_rope_kvstore(
    const __nv_bfloat16* __restrict__ q_in, int32_t q_stride,
    const __nv_bfloat16* __restrict__ k_in, int32_t k_stride,
    const __nv_bfloat16* __restrict__ v_in, int32_t v_stride,
    __nv_bfloat16* __restrict__ q_out,
    BF16Block16KV* __restrict__ swa_base,
    uint8_t* __restrict__ global_base_bytes,
    size_t kv_slot_stride_bytes,
    BF16TokenKV* __restrict__ swa_stage_opt,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_pos0,
    int32_t pos0_host,
    int32_t M,
    float rope_theta,
    float eps,
    const float* __restrict__ d_row_s2_opt = nullptr,
    float seg_r_k = 1.0f,
    float seg_r_v = 1.0f,
    float seg_r_g = 1.0f,
    __nv_bfloat16* __restrict__ gate_inout_opt = nullptr,
    int32_t gate_stride = 0) {
  const int32_t t = blockIdx.x;
  const int32_t by = blockIdx.y;
  const int32_t tid = threadIdx.x;  // 0..63
  if (t >= M) return;

  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t d0 = IS_NEOX ? tid : (tid * 2);
  const int32_t d1 = IS_NEOX ? (tid + 64) : (tid * 2 + 1);

  pdl_wait_prior();

  const int32_t pos = (d_slot_ids != nullptr)
                          ? d_pos0[t]
                          : ((d_pos0 != nullptr ? *d_pos0 : pos0_host) + t);
  const int32_t slot = (d_slot_ids != nullptr) ? d_slot_ids[t] : 0;
  const float row_s2 = (d_row_s2_opt != nullptr) ? __ldg(d_row_s2_opt + t) : 1.0f;

  __shared__ float s_w[2];

  if (by < kHq) {
    const __nv_bfloat16* src = q_in + static_cast<int64_t>(t) * q_stride + by * kHd;
    __nv_bfloat16* dst = q_out + (static_cast<int64_t>(t) * kHq + by) * kHd;

    float x0 = bf16_to_f32(__ldg(src + d0));
    float x1 = bf16_to_f32(__ldg(src + d1));
    if (d_row_s2_opt != nullptr) {
      x0 = bf16_to_f32(f32_to_bf16(x0 * row_s2));
      x1 = bf16_to_f32(f32_to_bf16(x1 * row_s2));
    }
    float sq = warp_reduce_sum(x0 * x0 + x1 * x1);
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    const float inv = rsqrtf((s_w[0] + s_w[1]) * (1.0f / static_cast<float>(kHd)) + eps);

    const float q0 = x0 * inv;
    const float q1 = x1 * inv;

    if constexpr (!IS_GLOBAL) {
      float c, s;
      compute_rope_cos_sin_f64(pos, tid, rope_theta, c, s);
      dst[d0] = f32_to_bf16(q0 * c - q1 * s);
      dst[d1] = f32_to_bf16(q1 * c + q0 * s);
    } else {
      dst[d0] = f32_to_bf16(q0);
      dst[d1] = f32_to_bf16(q1);
    }
    if (d_row_s2_opt != nullptr && gate_inout_opt != nullptr) {
      __nv_bfloat16* g_ptr = gate_inout_opt + static_cast<int64_t>(t) * gate_stride + by * kHd;
      const float g_scale = row_s2 * seg_r_g;
      g_ptr[d0] = f32_to_bf16(bf16_to_f32(g_ptr[d0]) * g_scale);
      g_ptr[d1] = f32_to_bf16(bf16_to_f32(g_ptr[d1]) * g_scale);
    }
  } else {
    const int32_t h_kv = by - kHq;
    const __nv_bfloat16* k_src = k_in + static_cast<int64_t>(t) * k_stride + h_kv * kHd;
    const __nv_bfloat16* v_src = v_in + static_cast<int64_t>(t) * v_stride + h_kv * kHd;

    float kx0 = bf16_to_f32(__ldg(k_src + d0));
    float kx1 = bf16_to_f32(__ldg(k_src + d1));
    __nv_bfloat16 vb0 = __ldg(v_src + d0);
    __nv_bfloat16 vb1 = __ldg(v_src + d1);
    if (d_row_s2_opt != nullptr) {
      const float k_scale = row_s2 * seg_r_k;
      const float v_scale = row_s2 * seg_r_v;
      kx0 = bf16_to_f32(f32_to_bf16(kx0 * k_scale));
      kx1 = bf16_to_f32(f32_to_bf16(kx1 * k_scale));
      vb0 = f32_to_bf16(bf16_to_f32(vb0) * v_scale);
      vb1 = f32_to_bf16(bf16_to_f32(vb1) * v_scale);
    }

    float ksq = warp_reduce_sum(kx0 * kx0 + kx1 * kx1);
    if (lane == 0) s_w[warp] = ksq;
    __syncthreads();
    const float kinv = rsqrtf((s_w[0] + s_w[1]) * (1.0f / static_cast<float>(kHd)) + eps);

    const float k0 = kx0 * kinv;
    const float k1 = kx1 * kinv;

    if constexpr (!IS_GLOBAL) {
      float c, s;
      compute_rope_cos_sin_f64(pos, tid, rope_theta, c, s);
      const __nv_bfloat16 kb0 = f32_to_bf16(k0 * c - k1 * s);
      const __nv_bfloat16 kb1 = f32_to_bf16(k1 * c + k0 * s);

      if (swa_stage_opt != nullptr) {
        BF16TokenKV* dst_tok = swa_stage_opt + t;
        dst_tok->k[h_kv][d0] = kb0;
        dst_tok->k[h_kv][d1] = kb1;
        dst_tok->v[h_kv][d0] = vb0;
        dst_tok->v[h_kv][d1] = vb1;
      } else {
        BF16Block16KV* slot_ptr = reinterpret_cast<BF16Block16KV*>(
            reinterpret_cast<uint8_t*>(swa_base) + static_cast<size_t>(slot) * kv_slot_stride_bytes);
        const int32_t blk = (pos >> 4) & kSwaBlockMask;
        const int32_t tr  = pos & 15;
        slot_ptr[blk].head[h_kv].k[tr][d0] = kb0;
        slot_ptr[blk].head[h_kv].k[tr][d1] = kb1;
        slot_ptr[blk].head[h_kv].v[tr][d0] = vb0;
        slot_ptr[blk].head[h_kv].v[tr][d1] = vb1;
      }
    } else if constexpr (!GLOBAL_IS_NVFP4) {
      BF16Block16KV* slot_ptr = reinterpret_cast<BF16Block16KV*>(
          global_base_bytes + static_cast<size_t>(slot) * kv_slot_stride_bytes);
      const int32_t blk = pos >> 4;
      const int32_t tr  = pos & 15;
      slot_ptr[blk].head[h_kv].k[tr][d0] = f32_to_bf16(k0);
      slot_ptr[blk].head[h_kv].k[tr][d1] = f32_to_bf16(k1);
      slot_ptr[blk].head[h_kv].v[tr][d0] = vb0;
      slot_ptr[blk].head[h_kv].v[tr][d1] = vb1;
    } else {
      __shared__ float s_k[kHd];
      __shared__ float s_v[kHd];
      s_k[d0] = bf16_to_f32(f32_to_bf16(k0));
      s_k[d1] = bf16_to_f32(f32_to_bf16(k1));
      s_v[d0] = bf16_to_f32(vb0);
      s_v[d1] = bf16_to_f32(vb1);
      __syncthreads();

      if (tid < 16) {
        const bool is_v = (tid >= 8);
        const int32_t b16 = tid & 7;
        const float* src_blk = (is_v ? s_v : s_k) + b16 * 16;
        float vals[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) vals[i] = src_blk[i];
        uint2 q_blk;
        uint8_t sc_blk;
        quant_block16_nvfp4<false>(vals, 1.0f, q_blk, sc_blk);

        NVFP4Block16KV* slot_ptr = reinterpret_cast<NVFP4Block16KV*>(
            global_base_bytes + static_cast<size_t>(slot) * kv_slot_stride_bytes);
        const int32_t blk = pos >> 4;
        const int32_t tr  = pos & 15;
        auto& ht = slot_ptr[blk].head[h_kv];
        if (!is_v) {
          reinterpret_cast<uint2*>(ht.k_q[tr])[b16] = q_blk;
          ht.k_sc[tr][b16] = sc_blk;
        } else {
          reinterpret_cast<uint2*>(ht.v_q[tr])[b16] = q_blk;
          ht.v_sc[tr][b16] = sc_blk;
        }
      }
    }
  }

  pdl_launch_dependents();
}

__global__ __launch_bounds__(64, 8)
void k_commit_swa_staged_kv(
    const BF16TokenKV* __restrict__ stage_kv,
    BF16Block16KV* __restrict__ swa_ring,
    const int32_t* __restrict__ d_pos0,
    int32_t pos0_host,
    const int32_t* __restrict__ d_n_commit,
    int32_t n_commit_host) {
  const int32_t pos0 = (d_pos0 != nullptr) ? *d_pos0 : pos0_host;
  const int32_t n_commit = (d_n_commit != nullptr) ? *d_n_commit : n_commit_host;
  const int32_t start_t = max(0, n_commit - kSwaWindow);
  const int32_t t = start_t + static_cast<int32_t>(blockIdx.x);
  if (t >= n_commit) return;

  const int32_t pos = pos0 + t;
  const int32_t blk = (pos >> 4) & kSwaBlockMask;
  const int32_t tr  = pos & 15;
  const int32_t tid = threadIdx.x;  // 0..63 (16 uint4s per head x 2 heads x 2 KV = 64 uint4s!)
  const int32_t is_v = tid >> 5;    // 0 or 1
  const int32_t h_kv = (tid >> 4) & 1;
  const int32_t c    = tid & 15;    // 0..15 (x8 BF16s)

  const uint4* src = reinterpret_cast<const uint4*>(
      is_v ? stage_kv[t].v[h_kv] : stage_kv[t].k[h_kv]);
  uint4* dst = reinterpret_cast<uint4*>(
      is_v ? swa_ring[blk].head[h_kv].v[tr] : swa_ring[blk].head[h_kv].k[tr]);
  dst[c] = __ldg(src + c);
}

static inline void launch_commit_swa_staged_kv(
    const BF16TokenKV* swa_stage,
    GlimmerHybridKVCache& kv,
    int32_t layer_id,
    int32_t slot_id,
    const int32_t* d_pos0,
    int32_t pos0_host,
    const int32_t* d_n_commit,
    int32_t n_commit_host,
    cudaStream_t stream = nullptr) {
  if (!swa_stage || !kv.ready || is_global_layer(layer_id) ||
      layer_id < 0 || layer_id >= kNumLayers ||
      slot_id < 0 || slot_id >= kv.cfg.max_slots) return;
  // Cross-Review Sibling #8: When d_n_commit != nullptr (e.g. dynamic Graph replay),
  // launch full kSwaWindow blocks so dynamic *d_n_commit > n_commit_host is never truncated.
  const int32_t grid_x = (d_n_commit != nullptr)
      ? kSwaWindow
      : std::min<int32_t>(std::max<int32_t>(1, n_commit_host), kSwaWindow);
  BF16Block16KV* swa_ring = kv.swa_layer_ptr(slot_id, layer_id);
  k_commit_swa_staged_kv<<<dim3(grid_x), dim3(64), 0, stream>>>(
      swa_stage, swa_ring, d_pos0, pos0_host, d_n_commit, n_commit_host);
}

static inline void launch_fused_qknorm_rope_kvstore(
    const __nv_bfloat16* q_in, int32_t q_stride,
    const __nv_bfloat16* k_in, int32_t k_stride,
    const __nv_bfloat16* v_in, int32_t v_stride,
    __nv_bfloat16* q_out,
    GlimmerHybridKVCache& kv,
    int32_t layer_id,
    int32_t slot_id,
    const int32_t* d_pos0,
    int32_t pos0_host,
    int32_t M,
    BF16TokenKV* swa_stage_opt = nullptr,
    float rope_theta = kRopeTheta,
    float eps = kRmsEps,
    bool is_neox_style = true,
    cudaStream_t stream = nullptr,
    const float* d_row_s2_opt = nullptr,
    float seg_r_k = 1.0f,
    float seg_r_v = 1.0f,
    float seg_r_g = 1.0f,
    __nv_bfloat16* gate_inout_opt = nullptr,
    int32_t gate_stride = 0) {
  if (M <= 0) return;
  const dim3 grid(M, kHq + kHkv);
  const dim3 block(64);
  if (!is_global_layer(layer_id)) {
    BF16Block16KV* swa_ptr = kv.swa_layer_ptr(slot_id, layer_id);
    BF16TokenKV* eff_stage = (M > 1) ? swa_stage_opt : nullptr;
    if (is_neox_style) {
      launch_kernel_pdl(
          k_fused_qknorm_rope_kvstore<false, false, true>, grid, block, 0, stream,
          q_in, q_stride, k_in, k_stride, v_in, v_stride, q_out,
          swa_ptr, static_cast<uint8_t*>(nullptr), size_t(0), eff_stage,
          static_cast<const int32_t*>(nullptr), d_pos0, pos0_host, M, rope_theta, eps,
          d_row_s2_opt, seg_r_k, seg_r_v, seg_r_g, gate_inout_opt, gate_stride);
    } else {
      launch_kernel_pdl(
          k_fused_qknorm_rope_kvstore<false, false, false>, grid, block, 0, stream,
          q_in, q_stride, k_in, k_stride, v_in, v_stride, q_out,
          swa_ptr, static_cast<uint8_t*>(nullptr), size_t(0), eff_stage,
          static_cast<const int32_t*>(nullptr), d_pos0, pos0_host, M, rope_theta, eps,
          d_row_s2_opt, seg_r_k, seg_r_v, seg_r_g, gate_inout_opt, gate_stride);
    }
  } else if (kv.cfg.global_mode == GlobalKVMode::NVFP4_UNIT) {
    uint8_t* g_ptr = reinterpret_cast<uint8_t*>(kv.global_nvfp4_ptr(slot_id, layer_id));
    launch_kernel_pdl(
        k_fused_qknorm_rope_kvstore<true, true, true>, grid, block, 0, stream,
        q_in, q_stride, k_in, k_stride, v_in, v_stride, q_out,
        static_cast<BF16Block16KV*>(nullptr), g_ptr, size_t(0), static_cast<BF16TokenKV*>(nullptr),
        static_cast<const int32_t*>(nullptr), d_pos0, pos0_host, M, rope_theta, eps,
        d_row_s2_opt, seg_r_k, seg_r_v, seg_r_g, gate_inout_opt, gate_stride);
  } else {
    uint8_t* g_ptr = reinterpret_cast<uint8_t*>(kv.global_bf16_ptr(slot_id, layer_id));
    launch_kernel_pdl(
        k_fused_qknorm_rope_kvstore<true, false, true>, grid, block, 0, stream,
        q_in, q_stride, k_in, k_stride, v_in, v_stride, q_out,
        static_cast<BF16Block16KV*>(nullptr), g_ptr, size_t(0), static_cast<BF16TokenKV*>(nullptr),
        static_cast<const int32_t*>(nullptr), d_pos0, pos0_host, M, rope_theta, eps,
        d_row_s2_opt, seg_r_k, seg_r_v, seg_r_g, gate_inout_opt, gate_stride);
  }
}

static inline void launch_fused_qknorm_rope_kvstore_packed(
    const __nv_bfloat16* qkvg_in,
    __nv_bfloat16* q_out,
    GlimmerHybridKVCache& kv,
    int32_t layer_id,
    int32_t slot_id,
    const int32_t* d_pos0,
    int32_t pos0_host,
    int32_t M,
    BF16TokenKV* swa_stage_opt = nullptr,
    cudaStream_t stream = nullptr) {
  launch_fused_qknorm_rope_kvstore(
      qkvg_in, kQkvGateDim,
      qkvg_in + kQDim, kQkvGateDim,
      qkvg_in + kQDim + kKvDim, kQkvGateDim,
      q_out, kv, layer_id, slot_id, d_pos0, pos0_host, M, swa_stage_opt,
      kRopeTheta, kRmsEps, true, stream);
}

static inline void launch_fused_qknorm_rope_kvstore_packed_scaled(
    __nv_bfloat16* qkvg_inout,
    __nv_bfloat16* q_out,
    GlimmerHybridKVCache& kv,
    int32_t layer_id,
    int32_t slot_id,
    const int32_t* d_pos0,
    int32_t pos0_host,
    int32_t M,
    BF16TokenKV* swa_stage_opt,
    const float* d_row_s2,
    float seg_r_k,
    float seg_r_v,
    float seg_r_g,
    cudaStream_t stream = nullptr) {
  launch_fused_qknorm_rope_kvstore(
      qkvg_inout, kQkvGateDim,
      qkvg_inout + kQDim, kQkvGateDim,
      qkvg_inout + kQDim + kKvDim, kQkvGateDim,
      q_out, kv, layer_id, slot_id, d_pos0, pos0_host, M, swa_stage_opt,
      kRopeTheta, kRmsEps, true, stream,
      d_row_s2, seg_r_k, seg_r_v, seg_r_g,
      qkvg_inout + (kQDim + 2 * kKvDim), kQkvGateDim);
}

static inline void launch_fused_qknorm_rope_kvstore_batched(
    const __nv_bfloat16* qkvg_in,
    __nv_bfloat16* q_out,
    GlimmerHybridKVCache& kv,
    int32_t layer_id,
    const int32_t* d_slot_ids,
    const int32_t* d_pos_ids,
    int32_t B,
    cudaStream_t stream = nullptr) {
  if (B <= 0) return;
  const dim3 grid(B, kHq + kHkv);
  const dim3 block(64);
  if (!is_global_layer(layer_id)) {
    BF16Block16KV* swa_slot0 = kv.swa_layer_ptr(0, layer_id);
    launch_kernel_pdl(
        k_fused_qknorm_rope_kvstore<false, false, true>, grid, block, 0, stream,
        qkvg_in, kQkvGateDim,
        qkvg_in + kQDim, kQkvGateDim,
        qkvg_in + kQDim + kKvDim, kQkvGateDim,
        q_out, swa_slot0, static_cast<uint8_t*>(nullptr), kv.swa_slot_stride_bytes(),
        static_cast<BF16TokenKV*>(nullptr), d_slot_ids, d_pos_ids, 0, B, kRopeTheta, kRmsEps,
        static_cast<const float*>(nullptr), 1.0f, 1.0f, 1.0f,
        static_cast<__nv_bfloat16*>(nullptr), 0);
  } else if (kv.cfg.global_mode == GlobalKVMode::NVFP4_UNIT) {
    uint8_t* g_slot0 = reinterpret_cast<uint8_t*>(kv.global_nvfp4_ptr(0, layer_id));
    launch_kernel_pdl(
        k_fused_qknorm_rope_kvstore<true, true, true>, grid, block, 0, stream,
        qkvg_in, kQkvGateDim,
        qkvg_in + kQDim, kQkvGateDim,
        qkvg_in + kQDim + kKvDim, kQkvGateDim,
        q_out, static_cast<BF16Block16KV*>(nullptr), g_slot0, kv.global_slot_stride_bytes(),
        static_cast<BF16TokenKV*>(nullptr), d_slot_ids, d_pos_ids, 0, B, kRopeTheta, kRmsEps,
        static_cast<const float*>(nullptr), 1.0f, 1.0f, 1.0f,
        static_cast<__nv_bfloat16*>(nullptr), 0);
  } else {
    uint8_t* g_slot0 = reinterpret_cast<uint8_t*>(kv.global_bf16_ptr(0, layer_id));
    launch_kernel_pdl(
        k_fused_qknorm_rope_kvstore<true, false, true>, grid, block, 0, stream,
        qkvg_in, kQkvGateDim,
        qkvg_in + kQDim, kQkvGateDim,
        qkvg_in + kQDim + kKvDim, kQkvGateDim,
        q_out, static_cast<BF16Block16KV*>(nullptr), g_slot0, kv.global_slot_stride_bytes(),
        static_cast<BF16TokenKV*>(nullptr), d_slot_ids, d_pos_ids, 0, B, kRopeTheta, kRmsEps,
        static_cast<const float*>(nullptr), 1.0f, 1.0f, 1.0f,
        static_cast<__nv_bfloat16*>(nullptr), 0);
  }
}

static inline void launch_fused_qknorm_rope_kvstore_batched_scaled(
    __nv_bfloat16* qkvg_inout,
    __nv_bfloat16* q_out,
    GlimmerHybridKVCache& kv,
    int32_t layer_id,
    const int32_t* d_slot_ids,
    const int32_t* d_pos_ids,
    int32_t B,
    const float* d_row_s2,
    float seg_r_k,
    float seg_r_v,
    float seg_r_g,
    cudaStream_t stream = nullptr) {
  if (B <= 0) return;
  const dim3 grid(B, kHq + kHkv);
  const dim3 block(64);
  __nv_bfloat16* const gate_ptr = (d_row_s2 != nullptr) ? (qkvg_inout + (kQDim + 2 * kKvDim)) : nullptr;
  const int32_t gate_stride     = (d_row_s2 != nullptr) ? kQkvGateDim : 0;
  if (!is_global_layer(layer_id)) {
    BF16Block16KV* swa_slot0 = kv.swa_layer_ptr(0, layer_id);
    launch_kernel_pdl(
        k_fused_qknorm_rope_kvstore<false, false, true>, grid, block, 0, stream,
        qkvg_inout, kQkvGateDim,
        qkvg_inout + kQDim, kQkvGateDim,
        qkvg_inout + kQDim + kKvDim, kQkvGateDim,
        q_out, swa_slot0, static_cast<uint8_t*>(nullptr), kv.swa_slot_stride_bytes(),
        static_cast<BF16TokenKV*>(nullptr), d_slot_ids, d_pos_ids, 0, B, kRopeTheta, kRmsEps,
        d_row_s2, seg_r_k, seg_r_v, seg_r_g, gate_ptr, gate_stride);
  } else if (kv.cfg.global_mode == GlobalKVMode::NVFP4_UNIT) {
    uint8_t* g_slot0 = reinterpret_cast<uint8_t*>(kv.global_nvfp4_ptr(0, layer_id));
    launch_kernel_pdl(
        k_fused_qknorm_rope_kvstore<true, true, true>, grid, block, 0, stream,
        qkvg_inout, kQkvGateDim,
        qkvg_inout + kQDim, kQkvGateDim,
        qkvg_inout + kQDim + kKvDim, kQkvGateDim,
        q_out, static_cast<BF16Block16KV*>(nullptr), g_slot0, kv.global_slot_stride_bytes(),
        static_cast<BF16TokenKV*>(nullptr), d_slot_ids, d_pos_ids, 0, B, kRopeTheta, kRmsEps,
        d_row_s2, seg_r_k, seg_r_v, seg_r_g, gate_ptr, gate_stride);
  } else {
    uint8_t* g_slot0 = reinterpret_cast<uint8_t*>(kv.global_bf16_ptr(0, layer_id));
    launch_kernel_pdl(
        k_fused_qknorm_rope_kvstore<true, false, true>, grid, block, 0, stream,
        qkvg_inout, kQkvGateDim,
        qkvg_inout + kQDim, kQkvGateDim,
        qkvg_inout + kQDim + kKvDim, kQkvGateDim,
        q_out, static_cast<BF16Block16KV*>(nullptr), g_slot0, kv.global_slot_stride_bytes(),
        static_cast<BF16TokenKV*>(nullptr), d_slot_ids, d_pos_ids, 0, B, kRopeTheta, kRmsEps,
        d_row_s2, seg_r_k, seg_r_v, seg_r_g, gate_ptr, gate_stride);
  }
}

