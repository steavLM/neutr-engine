// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/glimmer/strata_glimmer_dflash2.cuh (inside namespace glimmer).
// =============================================================================
// 6. Quantization, Embedding, RMSNorm & Fused Dynamic Grouped Conv Kernels
// =============================================================================

// Quantize BF16 weight matrix [N, K] -> Planar NVFP4 (optional load-time conv_proj compression)
__global__ __launch_bounds__(256)
void k_glimmer_quant_bf16_weights_to_nvfp4(
    const uint16_t* __restrict__ w_bf16,
    uint8_t*        __restrict__ w_q,
    uint8_t*        __restrict__ w_sc,
    float                        s2,
    int32_t N, int32_t K) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= N) return;
  const int tid  = threadIdx.x;
  const int hw   = tid >> 4;   // 0..15 (16 half-warps)
  const int l16  = tid & 15;   // 0..15
  const int nb16 = K >> 4;
  const float inv_s2 = (s2 > 0.0f) ? (1.0f / s2) : 0.0f;

  const uint16_t* src = w_bf16 + static_cast<size_t>(row) * K;
  uint8_t* dq  = w_q  + static_cast<size_t>(row) * (K >> 1);
  uint8_t* dsc = w_sc + static_cast<size_t>(row) * nb16;

  for (int b0 = 0; b0 < nb16; b0 += 16) {
    const int b16 = b0 + hw;
    const bool ok = (b16 < nb16);
    const float v = ok ? df2_detail::bf16_u16_to_f32(__ldg(src + (b16 << 4) + l16)) : 0.0f;
    float bm = fabsf(v);
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) bm = fmaxf(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, off));
    const uint8_t sc8 = ok ? df2_detail::f32_to_ue4m3(bm * (1.0f / 6.0f) * inv_s2) : 0u;
    const float sc_q  = df2_detail::ue4m3_to_f32(sc8);
    const float inv_b = (sc_q > 0.0f) ? (inv_s2 / sc_q) : 0.0f;
    const float vs    = v * inv_b;
    const float vs_hi = __shfl_down_sync(0xFFFFFFFFu, vs, 1);
    if (ok) {
      if ((l16 & 1) == 0) dq[(b16 << 3) + (l16 >> 1)] = df2_detail::f32x2_to_e2m1x2(vs, vs_hi);
      if (l16 == 0)       dsc[b16] = sc8;
    }
  }
}

// Quantize FP32 activations [M, K] -> NVFP4Act + optional FP16 mirror (1 CTA/row, 256 thr)
__global__ __launch_bounds__(256)
void k_glimmer_quant_f32_to_nvfp4_and_f16(
    const float* __restrict__ src,
    GlimmerNVFP4Act           dst_nv,
    __half*      __restrict__ dst_f16,
    int32_t M, int32_t K, bool write_nv, bool write_f16) {
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M) return;
  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const float* row = src + static_cast<size_t>(m) * K;

  if (write_f16 && dst_f16 != nullptr) {
    __half* hrow = dst_f16 + static_cast<size_t>(m) * K;
    for (int c = tid; c < K; c += 256) {
      const float v = __ldg(row + c);
      hrow[c] = __float2half_rn(fminf(fmaxf(v, -65000.0f), 65000.0f));
    }
  }
  if (!write_nv || dst_nv.q == nullptr) return;

  float amax = 0.0f;
  for (int c = tid; c < K; c += 256) {
    amax = fmaxf(amax, fabsf(__ldg(row + c)));
  }
  amax = df2_detail::warp_max(amax);
  __shared__ float s_wm[8];
  __shared__ float s_inv_s2;
  if (lane == 0) s_wm[wid] = amax;
  __syncthreads();
  if (wid == 0) {
    float v = (lane < 8) ? s_wm[lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    if (lane == 0) {
      const float s2 = (v > 0.0f) ? (v * (1.0f / (6.0f * 448.0f))) : 0.0f;
      dst_nv.s2[m] = s2;
      s_inv_s2 = (v > 0.0f) ? ((6.0f * 448.0f) / v) : 0.0f;
    }
  }
  __syncthreads();
  const float inv_s2 = s_inv_s2;
  const int nb16 = K >> 4;
  const int hw   = tid >> 4;
  const int l16  = tid & 15;
  uint8_t* dq  = dst_nv.q  + static_cast<size_t>(m) * (K >> 1);
  uint8_t* dsc = dst_nv.sc + static_cast<size_t>(m) * nb16;
  for (int b0 = 0; b0 < nb16; b0 += 16) {
    const int b16 = b0 + hw;
    const bool ok = (b16 < nb16);
    const float v = ok ? __ldg(row + (b16 << 4) + l16) : 0.0f;
    float bm = fabsf(v);
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) bm = fmaxf(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, off));
    const uint8_t sc8 = ok ? df2_detail::f32_to_ue4m3(bm * (1.0f / 6.0f) * inv_s2) : 0u;
    const float sc_q  = df2_detail::ue4m3_to_f32(sc8);
    const float inv_b = (sc_q > 0.0f) ? (inv_s2 / sc_q) : 0.0f;
    const float vs    = v * inv_b;
    const float vs_hi = __shfl_down_sync(0xFFFFFFFFu, vs, 1);
    if (ok) {
      if ((l16 & 1) == 0) dq[(b16 << 3) + (l16 >> 1)] = df2_detail::f32x2_to_e2m1x2(vs, vs_hi);
      if (l16 == 0)       dsc[b16] = sc8;
    }
  }
}

// Setup draft block token IDs [anchor, mask x draft_k] & positions [pos0..pos0+draft_k] for B_slots
__global__ __launch_bounds__(256)
void k_glimmer_setup_block_inputs(
    const int32_t* __restrict__ d_anchor_toks,           // [B_slots]
    const int32_t* __restrict__ d_pos0,                  // [B_slots]
    int32_t                     B_slots,
    int32_t                     B_df,
    int32_t                     mask_token_id,
    int32_t*       __restrict__ d_df_toks,               // [B_slots * B_df]
    int32_t*       __restrict__ d_df_pos,                // [B_slots * B_df]
    const int32_t* __restrict__ d_rope_pos0 = nullptr) { // optional [B_slots] RoPE-only offset (CascadeDF2 Hop-2!)
  const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int tot = B_slots * B_df;
  if (idx >= tot) return;
  const int b = idx / B_df;
  const int t = idx % B_df;
  const int32_t rope_p0 = (d_rope_pos0 != nullptr) ? d_rope_pos0[b] : d_pos0[b];
  d_df_toks[idx] = (t == 0) ? d_anchor_toks[b] : mask_token_id;
  d_df_pos[idx]  = rope_p0 + t;
}

// RAW UN-NORMED Target Embed Lookup (CRITICAL: NEVER applies target embed_norm!)
// Supports NVFP4_PLANAR (target checkpoint native), BF16, FP16, and FP32.
__global__ __launch_bounds__(256)
void k_glimmer_raw_embed_lookup(
    GlimmerExternalEmbed        emb,
    const int32_t* __restrict__ d_toks,  // [M]
    float*         __restrict__ d_h_out, // [M, H] FP32
    int32_t M) {
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M) return;
  const int tid = threadIdx.x;
  const int H   = emb.hidden_size;
  int32_t tok   = d_toks[m];
  if (tok < 0 || tok >= emb.vocab_size) tok = 0;
  float* dst = d_h_out + static_cast<size_t>(m) * H;

  if (emb.format == EmbedFormat::NVFP4_PLANAR) {
    const uint8_t* rq  = emb.nv_q  + static_cast<size_t>(tok) * (H >> 1);
    const uint8_t* rsc = emb.nv_sc + static_cast<size_t>(tok) * (H >> 4);
    const float s2     = emb.nv_s2;
    const int half_H   = H >> 1;
    for (int i = tid; i < half_H; i += 256) {
      const float sc = df2_detail::ue4m3_to_f32(__ldg(rsc + (i >> 3))) * s2;
      const float2 f = df2_detail::e2m1x2_to_f2(__ldg(rq + i));
      dst[(i << 1) + 0] = f.x * sc;
      dst[(i << 1) + 1] = f.y * sc;
    }
  } else if (emb.format == EmbedFormat::BF16) {
    const uint16_t* src = reinterpret_cast<const uint16_t*>(emb.dense) + static_cast<size_t>(tok) * H;
    for (int c = tid; c < H; c += 256) dst[c] = df2_detail::bf16_u16_to_f32(__ldg(src + c));
  } else if (emb.format == EmbedFormat::FP16) {
    const __half* src = reinterpret_cast<const __half*>(emb.dense) + static_cast<size_t>(tok) * H;
    for (int c = tid; c < H; c += 256) dst[c] = __half2float(__ldg(src + c));
  } else {
    const float* src = reinterpret_cast<const float*>(emb.dense) + static_cast<size_t>(tok) * H;
    for (int c = tid; c < H; c += 256) dst[c] = __ldg(src + c);
  }
}

// Wide 0-SMEM RAW UN-NORMED Target Embed Lookup (13x-26x more CTAs than 1-CTA/row!)
// Grid: dim3(n_tx, M), Block: 256 (0B SMEM, exact bit-for-bit match to k_glimmer_raw_embed_lookup!)
__global__ __launch_bounds__(256)
void k_df2_raw_embed_lookup_wide(
    GlimmerExternalEmbed        emb,
    const int32_t* __restrict__ d_toks,  // [M]
    float*         __restrict__ d_h_out, // [M, H] FP32
    int32_t M) {
  GLIMMER_PDL_WAIT();
  const int m = static_cast<int>(blockIdx.y);
  if (m < M) {
    const int H = emb.hidden_size;
    int32_t tok = d_toks[m];
    if (tok < 0 || tok >= emb.vocab_size) tok = 0;
    float* dst = d_h_out + static_cast<size_t>(m) * H;
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (emb.format == EmbedFormat::NVFP4_PLANAR) {
      const int half_H = H >> 1;
      if (idx < half_H) {
        const uint8_t* rq  = emb.nv_q  + static_cast<size_t>(tok) * half_H;
        const uint8_t* rsc = emb.nv_sc + static_cast<size_t>(tok) * (H >> 4);
        const float sc     = df2_detail::ue4m3_to_f32(__ldg(rsc + (idx >> 3))) * emb.nv_s2;
        const float2 f     = df2_detail::e2m1x2_to_f2(__ldg(rq + idx));
        dst[(idx << 1) + 0] = f.x * sc;
        dst[(idx << 1) + 1] = f.y * sc;
      }
    } else if (idx < H) {
      if (emb.format == EmbedFormat::BF16) {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(emb.dense) + static_cast<size_t>(tok) * H;
        dst[idx] = df2_detail::bf16_u16_to_f32(__ldg(src + idx));
      } else if (emb.format == EmbedFormat::FP16) {
        const __half* src = reinterpret_cast<const __half*>(emb.dense) + static_cast<size_t>(tok) * H;
        dst[idx] = __half2float(__ldg(src + idx));
      } else {
        const float* src = reinterpret_cast<const float*>(emb.dense) + static_cast<size_t>(tok) * H;
        dst[idx] = __ldg(src + idx);
      }
    }
  }
  GLIMMER_PDL_LAUNCH_DEPENDENTS();
}

// Wide deterministic 2-pass RMSNorm (0 dyn SMEM, 26*M CTAs vs M CTAs; opt-in via NEUTR_DF2_WIDE_NORM)
// Pass 1: per-tile sum-of-squares into blk_ss[M, n_tx]
__global__ __launch_bounds__(256)
void k_df2_rmsnorm_ss_wide(
    const float* __restrict__ src,     // [M, H]
    float*       __restrict__ blk_ss,  // [M, gridDim.x]
    int32_t M, int32_t H) {
  GLIMMER_PDL_WAIT();
  const int c    = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int m    = static_cast<int>(blockIdx.y);
  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  float ss = 0.0f;
  if (c < H && m < M) {
    const float v = __ldg(src + static_cast<size_t>(m) * H + c);
    ss = v * v;
  }
  ss = df2_detail::warp_sum(ss);
  __shared__ float s_red[8];
  if (lane == 0) s_red[wid] = ss;
  __syncthreads();
  if (tid == 0 && m < M) {
    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_red[w];
    blk_ss[static_cast<size_t>(m) * gridDim.x + blockIdx.x] = tot;
  }
  GLIMMER_PDL_LAUNCH_DEPENDENTS();
}

// Pass 2: deterministic fixed-order sum over blk_ss[m, 0..n_tx-1] + RMSNorm apply (+ optional FP16/amax)
__global__ __launch_bounds__(256)
void k_df2_rmsnorm_apply_wide(
    const float* __restrict__ src,      // [M, H]
    const float* __restrict__ w_norm,   // [H]
    const float* __restrict__ blk_ss,   // [M, n_tx]
    float*       __restrict__ dst_f32,  // [M, H]
    __half*      __restrict__ dst_f16,  // optional
    float*       __restrict__ blk_amax, // optional [M, n_tx]
    int32_t M, int32_t H, int32_t n_tx, float eps,
    bool write_f16, bool write_amax,
    int32_t is_neutr, strata::FastSplineTables tbl) {
  GLIMMER_PDL_WAIT();
  const int m    = static_cast<int>(blockIdx.y);
  const int c    = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  __shared__ float s_inv_rms;
  __shared__ float s_wm[8];
  if (tid == 0 && m < M) {
    const float* row_ss = blk_ss + static_cast<size_t>(m) * n_tx;
    float tot = 0.0f;
    for (int i = 0; i < n_tx; ++i) tot += __ldg(row_ss + i);
    float ex = 0.0f, tl = 0.0f;
    s_inv_rms = df2_detail::fast_rsqrt(tot / static_cast<float>(H) + eps, is_neutr, tbl, &ex, &tl);
  }
  __syncthreads();
  float amax = 0.0f;
  if (c < H && m < M) {
    const float v = (__ldg(src + static_cast<size_t>(m) * H + c) * s_inv_rms) * __ldg(w_norm + c);
    dst_f32[static_cast<size_t>(m) * H + c] = v;
    if (write_f16 && dst_f16 != nullptr) {
      dst_f16[static_cast<size_t>(m) * H + c] = __float2half_rn(fminf(fmaxf(v, -65000.0f), 65000.0f));
    }
    if (write_amax) amax = fabsf(v);
  }
  if (write_amax && blk_amax != nullptr) {
    amax = df2_detail::warp_max(amax);
    if (lane == 0) s_wm[wid] = amax;
    __syncthreads();
    if (tid == 0 && m < M) {
      float mx = 0.0f;
      #pragma unroll
      for (int w = 0; w < 8; ++w) mx = fmaxf(mx, s_wm[w]);
      blk_amax[static_cast<size_t>(m) * n_tx + blockIdx.x] = mx;
    }
  }
  GLIMMER_PDL_LAUNCH_DEPENDENTS();
}

// Standalone RMSNorm [M, H] -> FP32 + optional NVFP4/FP16 quant (SMEM-resident for H=6656!)
__global__ __launch_bounds__(256)
void k_glimmer_rmsnorm_quant(
    const float* __restrict__ src,       // [M, H]
    const float* __restrict__ w_norm,    // [H] FP32
    float*       __restrict__ dst_f32,   // [M, H] FP32 (optional)
    GlimmerNVFP4Act           dst_nv,    // optional
    __half*      __restrict__ dst_f16,   // optional
    int32_t M, int32_t H, float eps,
    bool write_nv, bool write_f16,
    int32_t is_neutr, strata::FastSplineTables tbl) {
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M) return;
  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;

  extern __shared__ float s_row[];  // [H] = 26,624 B for H=6656
  __shared__ float s_red[8];
  __shared__ float s_inv_rms;
  __shared__ float s_inv_s2;

  const float* rp = src + static_cast<size_t>(m) * H;
  float ss = 0.0f;
  for (int c = tid; c < H; c += 256) {
    const float v = __ldg(rp + c);
    s_row[c] = v;
    ss = fmaf(v, v, ss);
  }
  ss = df2_detail::warp_sum(ss);
  if (lane == 0) s_red[wid] = ss;
  __syncthreads();
  if (tid == 0) {
    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_red[w];
    float ex = 0.0f, tl = 0.0f;
    s_inv_rms = df2_detail::fast_rsqrt(tot / static_cast<float>(H) + eps, is_neutr, tbl, &ex, &tl);
  }
  __syncthreads();

  const float inv = s_inv_rms;
  float amax = 0.0f;
  float* out_f = (dst_f32 != nullptr) ? (dst_f32 + static_cast<size_t>(m) * H) : nullptr;
  __half* out_h = (write_f16 && dst_f16 != nullptr) ? (dst_f16 + static_cast<size_t>(m) * H) : nullptr;
  for (int c = tid; c < H; c += 256) {
    const float v = (s_row[c] * inv) * __ldg(w_norm + c);
    s_row[c] = v;
    if (out_f) out_f[c] = v;
    if (out_h) out_h[c] = __float2half_rn(fminf(fmaxf(v, -65000.0f), 65000.0f));
    if (write_nv) amax = fmaxf(amax, fabsf(v));
  }
  if (!write_nv || dst_nv.q == nullptr) return;

  amax = df2_detail::warp_max(amax);
  if (lane == 0) s_red[wid] = amax;
  __syncthreads();
  if (tid == 0) {
    float mx = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) mx = fmaxf(mx, s_red[w]);
    dst_nv.s2[m] = (mx > 0.0f) ? (mx * (1.0f / (6.0f * 448.0f))) : 0.0f;
    s_inv_s2     = (mx > 0.0f) ? ((6.0f * 448.0f) / mx) : 0.0f;
  }
  __syncthreads();

  const float inv_s2 = s_inv_s2;
  const int nb16 = H >> 4;
  const int hw   = tid >> 4;
  const int l16  = tid & 15;
  uint8_t* dq  = dst_nv.q  + static_cast<size_t>(m) * (H >> 1);
  uint8_t* dsc = dst_nv.sc + static_cast<size_t>(m) * nb16;
  for (int b0 = 0; b0 < nb16; b0 += 16) {
    const int b16 = b0 + hw;
    const bool ok = (b16 < nb16);
    const float v = ok ? s_row[(b16 << 4) + l16] : 0.0f;
    float bm = fabsf(v);
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) bm = fmaxf(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, off));
    const uint8_t sc8 = ok ? df2_detail::f32_to_ue4m3(bm * (1.0f / 6.0f) * inv_s2) : 0u;
    const float sc_q  = df2_detail::ue4m3_to_f32(sc8);
    const float inv_b = (sc_q > 0.0f) ? (inv_s2 / sc_q) : 0.0f;
    const float vs    = v * inv_b;
    const float vs_hi = __shfl_down_sync(0xFFFFFFFFu, vs, 1);
    if (ok) {
      if ((l16 & 1) == 0) dq[(b16 << 3) + (l16 >> 1)] = df2_detail::f32x2_to_e2m1x2(vs, vs_hi);
      if (l16 == 0)       dsc[b16] = sc8;
    }
  }
}

// Fused SMEM Dynamic Grouped Depthwise Conv Prepare (side = 0) + NVFP4/FP16 Quant!
// Exact SGLang formula:
//   coef0 = base[0, 0, c] + dyn[m, 0, 0, c/16]
//   coef1 = base[0, 1, c] + dyn[m, 0, 1, c/16]
//   out[m, c] = coef0 * x[m, c] + ((m % block_stride > 0) ? coef1 * x[m-1, c] : 0)
// Zero intermediate DRAM writes: quantizes directly from SMEM into NVFP4Act / FP16!
__global__ __launch_bounds__(256)
void k_glimmer_conv_prepare_quant(
    const float* __restrict__ x_in,      // [M_tot, H]
    const float* __restrict__ dyn,       // [M_tot, 1664] = [M_tot, 2, 2, 416]
    const float* __restrict__ base,      // [2, 2, H] FP32
    GlimmerNVFP4Act           dst_nv,
    __half*      __restrict__ dst_f16,
    int32_t M_tot, int32_t H, int32_t block_stride,
    bool write_nv, bool write_f16) {
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M_tot) return;
  const int local_t  = m % block_stride;
  const int tid      = threadIdx.x;
  const int wid      = tid >> 5;
  const int lane     = tid & 31;
  const int n_groups = H >> 4;  // group_size = 16 -> 416
  const size_t dyn_b = (static_cast<size_t>(m) * 4 + 0) * n_groups;

  extern __shared__ float s_row[];  // [H]
  __shared__ float s_wm[8];
  __shared__ float s_inv_s2;

  const float* xm  = x_in + static_cast<size_t>(m) * H;
  const float* xm1 = (local_t > 0) ? (x_in + static_cast<size_t>(m - 1) * H) : nullptr;
  __half* out_h    = (write_f16 && dst_f16 != nullptr) ? (dst_f16 + static_cast<size_t>(m) * H) : nullptr;

  float amax = 0.0f;
  for (int c = tid; c < H; c += 256) {
    const int g = c >> 4;
    const float w0 = __ldg(base + 0 * H + c) + __ldg(dyn + dyn_b + g);
    float v = w0 * __ldg(xm + c);
    if (xm1 != nullptr) {
      const float w1 = __ldg(base + 1 * H + c) + __ldg(dyn + dyn_b + n_groups + g);
      v = fmaf(w1, __ldg(xm1 + c), v);
    }
    s_row[c] = v;
    if (out_h) out_h[c] = __float2half_rn(fminf(fmaxf(v, -65000.0f), 65000.0f));
    if (write_nv) amax = fmaxf(amax, fabsf(v));
  }
  if (!write_nv || dst_nv.q == nullptr) return;

  amax = df2_detail::warp_max(amax);
  if (lane == 0) s_wm[wid] = amax;
  __syncthreads();
  if (tid == 0) {
    float mx = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) mx = fmaxf(mx, s_wm[w]);
    dst_nv.s2[m] = (mx > 0.0f) ? (mx * (1.0f / (6.0f * 448.0f))) : 0.0f;
    s_inv_s2     = (mx > 0.0f) ? ((6.0f * 448.0f) / mx) : 0.0f;
  }
  __syncthreads();

  const float inv_s2 = s_inv_s2;
  const int nb16 = H >> 4;
  const int hw   = tid >> 4;
  const int l16  = tid & 15;
  uint8_t* dq  = dst_nv.q  + static_cast<size_t>(m) * (H >> 1);
  uint8_t* dsc = dst_nv.sc + static_cast<size_t>(m) * nb16;
  for (int b0 = 0; b0 < nb16; b0 += 16) {
    const int b16 = b0 + hw;
    const bool ok = (b16 < nb16);
    const float v = ok ? s_row[(b16 << 4) + l16] : 0.0f;
    float bm = fabsf(v);
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) bm = fmaxf(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, off));
    const uint8_t sc8 = ok ? df2_detail::f32_to_ue4m3(bm * (1.0f / 6.0f) * inv_s2) : 0u;
    const float sc_q  = df2_detail::ue4m3_to_f32(sc8);
    const float inv_b = (sc_q > 0.0f) ? (inv_s2 / sc_q) : 0.0f;
    const float vs    = v * inv_b;
    const float vs_hi = __shfl_down_sync(0xFFFFFFFFu, vs, 1);
    if (ok) {
      if ((l16 & 1) == 0) dq[(b16 << 3) + (l16 >> 1)] = df2_detail::f32x2_to_e2m1x2(vs, vs_hi);
      if (l16 == 0)       dsc[b16] = sc8;
    }
  }
}

// Wave 10.5 Wide 0-SMEM Dynamic Conv Prepare -> FP16 (416 CTAs vs 16 CTAs on >=100-SM GPUs!)
// Exact match for k_glimmer_conv_prepare_quant when write_nv == false && write_f16 == true.
// Grid: dim3((H + 255) / 256, M_tot), Block: 256 (0B SMEM, 0B spills!)
__global__ __launch_bounds__(256)
void k_df2_conv_prepare_f16_wide(
    const float* __restrict__ x_in,      // [M_tot, H]
    const float* __restrict__ dyn,       // [M_tot, 1664] = [M_tot, 2, 2, 416]
    const float* __restrict__ base,      // [2, 2, H] FP32
    __half*      __restrict__ dst_f16,   // [M_tot, H]
    int32_t M_tot, int32_t H, int32_t block_stride) {
  GLIMMER_PDL_WAIT();
  const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  if (c < H && m < M_tot) {
    const int local_t  = m % block_stride;
    const int n_groups = H >> 4;
    const size_t dyn_b = (static_cast<size_t>(m) * 4 + 0) * n_groups;
    const int g        = c >> 4;
    const float w0     = __ldg(base + c) + __ldg(dyn + dyn_b + g);
    float v = w0 * __ldg(x_in + static_cast<size_t>(m) * H + c);
    if (local_t > 0) {
      const float w1 = __ldg(base + H + c) + __ldg(dyn + dyn_b + n_groups + g);
      v = fmaf(w1, __ldg(x_in + static_cast<size_t>(m - 1) * H + c), v);
    }
    dst_f16[static_cast<size_t>(m) * H + c] = __float2half_rn(fminf(fmaxf(v, -65000.0f), 65000.0f));
  }
  GLIMMER_PDL_LAUNCH_DEPENDENTS();
}

// Wide 0-dyn-SMEM Dynamic Conv Prepare -> FP32 + per-tile amax (pairs with k_df2_quant_f32_to_nvfp4_wide).
// Bit-identical to k_glimmer_conv_prepare_quant when write_nv == true && write_f16 == false.
// Grid: dim3((H + 255) / 256, M_tot), Block: 256
__global__ __launch_bounds__(256)
void k_df2_conv_prepare_f32_amax_wide(
    const float* __restrict__ x_in,      // [M_tot, H]
    const float* __restrict__ dyn,       // [M_tot, 1664] = [M_tot, 2, 2, 416]
    const float* __restrict__ base,      // [2, 2, H] FP32
    float*       __restrict__ dst_f32,   // [M_tot, H]
    float*       __restrict__ blk_amax,  // [M_tot, gridDim.x]
    int32_t M_tot, int32_t H, int32_t block_stride) {
  GLIMMER_PDL_WAIT();
  const int c    = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int m    = static_cast<int>(blockIdx.y);
  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  float amax = 0.0f;
  if (c < H && m < M_tot) {
    const int local_t  = m % block_stride;
    const int n_groups = H >> 4;
    const size_t dyn_b = (static_cast<size_t>(m) * 4 + 0) * n_groups;
    const int g        = c >> 4;
    const float w0     = __ldg(base + c) + __ldg(dyn + dyn_b + g);
    float v = w0 * __ldg(x_in + static_cast<size_t>(m) * H + c);
    if (local_t > 0) {
      const float w1 = __ldg(base + H + c) + __ldg(dyn + dyn_b + n_groups + g);
      v = fmaf(w1, __ldg(x_in + static_cast<size_t>(m - 1) * H + c), v);
    }
    dst_f32[static_cast<size_t>(m) * H + c] = v;
    amax = fabsf(v);
  }
  amax = df2_detail::warp_max(amax);
  __shared__ float s_wm[8];
  if (lane == 0) s_wm[wid] = amax;
  __syncthreads();
  if (tid == 0 && m < M_tot) {
    float mx = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) mx = fmaxf(mx, s_wm[w]);
    blk_amax[static_cast<size_t>(m) * gridDim.x + blockIdx.x] = mx;
  }
  GLIMMER_PDL_LAUNCH_DEPENDENTS();
}

// Wide 0-dyn-SMEM Row Tile-Amax Pass for FP32 -> NVFP4 (pairs with k_df2_quant_f32_to_nvfp4_wide).
// Grid: dim3((K + 255) / 256, M), Block: 256
__global__ __launch_bounds__(256)
void k_df2_f32_row_amax_wide(
    const float* __restrict__ src,       // [M, K]
    float*       __restrict__ blk_amax,  // [M, gridDim.x]
    int32_t M, int32_t K) {
  GLIMMER_PDL_WAIT();
  const int c    = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int m    = static_cast<int>(blockIdx.y);
  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  float amax = (c < K && m < M) ? fabsf(__ldg(src + static_cast<size_t>(m) * K + c)) : 0.0f;
  amax = df2_detail::warp_max(amax);
  __shared__ float s_wm[8];
  if (lane == 0) s_wm[wid] = amax;
  __syncthreads();
  if (tid == 0 && m < M) {
    float mx = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) mx = fmaxf(mx, s_wm[w]);
    blk_amax[static_cast<size_t>(m) * gridDim.x + blockIdx.x] = mx;
  }
  GLIMMER_PDL_LAUNCH_DEPENDENTS();
}

// Wide 0-SMEM, 0-syncthreads FP32 -> NVFP4 Quantizer (bit-identical to k_glimmer_quant_f32_to_nvfp4_and_f16
// and k_glimmer_conv_prepare_quant when write_nv == true && write_f16 == false).
// Grid: dim3((K + 255) / 256, M), Block: 256
__global__ __launch_bounds__(256)
void k_df2_quant_f32_to_nvfp4_wide(
    const float* __restrict__ src,       // [M, K]
    const float* __restrict__ blk_amax,  // [M, n_tiles_x]
    GlimmerNVFP4Act           dst_nv,
    int32_t M, int32_t K, int32_t n_tiles_x) {
  GLIMMER_PDL_WAIT();
  const int m = static_cast<int>(blockIdx.y);
  if (m < M) {
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const float* row_am = blk_amax + static_cast<size_t>(m) * n_tiles_x;
    float lm = 0.0f;
    for (int i = lane; i < n_tiles_x; i += 32) {
      lm = fmaxf(lm, __ldg(row_am + i));
    }
    const float mx = df2_detail::warp_max(lm);
    if (blockIdx.x == 0 && tid == 0) {
      dst_nv.s2[m] = (mx > 0.0f) ? (mx * (1.0f / (6.0f * 448.0f))) : 0.0f;
    }
    const float inv_s2 = (mx > 0.0f) ? ((6.0f * 448.0f) / mx) : 0.0f;
    const int nb16 = K >> 4;
    const int b16  = static_cast<int>(blockIdx.x) * 16 + (tid >> 4);
    const int l16  = tid & 15;
    const bool ok  = (b16 < nb16);
    const float v  = ok ? __ldg(src + static_cast<size_t>(m) * K + (b16 << 4) + l16) : 0.0f;
    float bm = fabsf(v);
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      bm = fmaxf(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, off));
    }
    const uint8_t sc8 = ok ? df2_detail::f32_to_ue4m3(bm * (1.0f / 6.0f) * inv_s2) : 0u;
    const float sc_q  = df2_detail::ue4m3_to_f32(sc8);
    const float inv_b = (sc_q > 0.0f) ? (inv_s2 / sc_q) : 0.0f;
    const float vs    = v * inv_b;
    const float vs_hi = __shfl_down_sync(0xFFFFFFFFu, vs, 1);
    if (ok) {
      uint8_t* dq  = dst_nv.q  + static_cast<size_t>(m) * (K >> 1);
      uint8_t* dsc = dst_nv.sc + static_cast<size_t>(m) * nb16;
      if ((l16 & 1) == 0) dq[(b16 << 3) + (l16 >> 1)] = df2_detail::f32x2_to_e2m1x2(vs, vs_hi);
      if (l16 == 0)       dsc[b16] = sc8;
    }
  }
  GLIMMER_PDL_LAUNCH_DEPENDENTS();
}

// Wave 10.5 Wide Vectorized float4 -> clamped FP16x4 converter (saturates high-SM GPUs!)
// Exact match for k_glimmer_quant_f32_to_nvfp4_and_f16 when write_nv == false && write_f16 == true.
__global__ __launch_bounds__(256)
void k_df2_f32_to_f16_clamped_wide(
    const float* __restrict__ src,
    __half*      __restrict__ dst,
    size_t n_f4) {
  GLIMMER_PDL_WAIT();
  const size_t idx    = static_cast<size_t>(blockIdx.x) * 256ull + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * 256ull;
  const float4* s4 = reinterpret_cast<const float4*>(src);
  uint2*        d4 = reinterpret_cast<uint2*>(dst);
  for (size_t i = idx; i < n_f4; i += stride) {
    const float4 v = __ldg(s4 + i);
    const __half2 h0 = __floats2half2_rn(
        fminf(fmaxf(v.x, -65000.0f), 65000.0f),
        fminf(fmaxf(v.y, -65000.0f), 65000.0f));
    const __half2 h1 = __floats2half2_rn(
        fminf(fmaxf(v.z, -65000.0f), 65000.0f),
        fminf(fmaxf(v.w, -65000.0f), 65000.0f));
    d4[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                       *reinterpret_cast<const uint32_t*>(&h1));
  }
  GLIMMER_PDL_LAUNCH_DEPENDENTS();
}

// Fused SMEM Dynamic Conv Finish (side = 1) + Residual Add + Next RMSNorm + Quant!
// Replaces 5 kernels with 1 SMEM-resident pass (zero redundant DRAM round-trips!).
// When `only_draft_rows == true` (final layer norm!): writes normalized output ONLY for
// local_t in [1 .. block_stride-1], compacted directly into [B_slots * (block_stride-1), H]!
__global__ __launch_bounds__(256)
void k_glimmer_conv_finish_add_rmsnorm_quant(
    const float* __restrict__ sub_out,   // [M_tot, H] (attn_out or mlp_out)
    const float* __restrict__ dyn,       // [M_tot, 1664]
    const float* __restrict__ base,      // [2, 2, H]
    float*       __restrict__ resid_io,  // [M_tot, H] updated in-place
    const float* __restrict__ w_norm,    // [H] next RMSNorm weight
    float*       __restrict__ dst_f32,   // [M_out, H]
    GlimmerNVFP4Act           dst_nv,
    __half*      __restrict__ dst_f16,
    int32_t M_tot, int32_t H, int32_t block_stride, float eps,
    bool only_draft_rows, bool write_nv, bool write_f16,
    int32_t is_neutr, strata::FastSplineTables tbl) {
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M_tot) return;
  const int b        = m / block_stride;
  const int local_t  = m % block_stride;
  const int tid      = threadIdx.x;
  const int wid      = tid >> 5;
  const int lane     = tid & 31;
  const int n_groups = H >> 4;
  const size_t dyn_b = (static_cast<size_t>(m) * 4 + 2) * n_groups;  // side = 1

  extern __shared__ float s_row[];  // [H]
  __shared__ float s_red[8];
  __shared__ float s_inv_rms;
  __shared__ float s_inv_s2;

  const float* sm  = sub_out + static_cast<size_t>(m) * H;
  const float* sm1 = (local_t > 0) ? (sub_out + static_cast<size_t>(m - 1) * H) : nullptr;
  float* res_p     = resid_io + static_cast<size_t>(m) * H;

  const bool skip_norm = only_draft_rows && (local_t == 0);
  float ss = 0.0f;
  for (int c = tid; c < H; c += 256) {
    const int g = c >> 4;
    const float w0 = __ldg(base + 2 * H + c) + __ldg(dyn + dyn_b + g);
    float v = w0 * __ldg(sm + c);
    if (sm1 != nullptr) {
      const float w1 = __ldg(base + 3 * H + c) + __ldg(dyn + dyn_b + n_groups + g);
      v = fmaf(w1, __ldg(sm1 + c), v);
    }
    const float r_new = res_p[c] + v;
    res_p[c] = r_new;
    if (!skip_norm) {
      s_row[c] = r_new;
      ss = fmaf(r_new, r_new, ss);
    }
  }
  if (skip_norm) return;

  ss = df2_detail::warp_sum(ss);
  if (lane == 0) s_red[wid] = ss;
  __syncthreads();
  if (tid == 0) {
    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_red[w];
    float ex = 0.0f, tl = 0.0f;
    s_inv_rms = df2_detail::fast_rsqrt(tot / static_cast<float>(H) + eps, is_neutr, tbl, &ex, &tl);
  }
  __syncthreads();

  const int out_m = only_draft_rows ? (b * (block_stride - 1) + (local_t - 1)) : m;
  const float inv = s_inv_rms;
  float* out_f    = (dst_f32 != nullptr) ? (dst_f32 + static_cast<size_t>(out_m) * H) : nullptr;
  __half* out_h   = (write_f16 && dst_f16 != nullptr) ? (dst_f16 + static_cast<size_t>(out_m) * H) : nullptr;

  float amax = 0.0f;
  for (int c = tid; c < H; c += 256) {
    const float v = (s_row[c] * inv) * __ldg(w_norm + c);
    s_row[c] = v;
    if (out_f) out_f[c] = v;
    if (out_h) out_h[c] = __float2half_rn(fminf(fmaxf(v, -65000.0f), 65000.0f));
    if (write_nv) amax = fmaxf(amax, fabsf(v));
  }
  if (!write_nv || dst_nv.q == nullptr) return;

  amax = df2_detail::warp_max(amax);
  if (lane == 0) s_red[wid] = amax;
  __syncthreads();
  if (tid == 0) {
    float mx = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) mx = fmaxf(mx, s_red[w]);
    dst_nv.s2[out_m] = (mx > 0.0f) ? (mx * (1.0f / (6.0f * 448.0f))) : 0.0f;
    s_inv_s2         = (mx > 0.0f) ? ((6.0f * 448.0f) / mx) : 0.0f;
  }
  __syncthreads();

  const float inv_s2 = s_inv_s2;
  const int nb16 = H >> 4;
  const int hw   = tid >> 4;
  const int l16  = tid & 15;
  uint8_t* dq  = dst_nv.q  + static_cast<size_t>(out_m) * (H >> 1);
  uint8_t* dsc = dst_nv.sc + static_cast<size_t>(out_m) * nb16;
  for (int b0 = 0; b0 < nb16; b0 += 16) {
    const int b16 = b0 + hw;
    const bool ok = (b16 < nb16);
    const float v = ok ? s_row[(b16 << 4) + l16] : 0.0f;
    float bm = fabsf(v);
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) bm = fmaxf(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, off));
    const uint8_t sc8 = ok ? df2_detail::f32_to_ue4m3(bm * (1.0f / 6.0f) * inv_s2) : 0u;
    const float sc_q  = df2_detail::ue4m3_to_f32(sc8);
    const float inv_b = (sc_q > 0.0f) ? (inv_s2 / sc_q) : 0.0f;
    const float vs    = v * inv_b;
    const float vs_hi = __shfl_down_sync(0xFFFFFFFFu, vs, 1);
    if (ok) {
      if ((l16 & 1) == 0) dq[(b16 << 3) + (l16 >> 1)] = df2_detail::f32x2_to_e2m1x2(vs, vs_hi);
      if (l16 == 0)       dsc[b16] = sc8;
    }
  }
}

// Wide deterministic 2-pass conv_finish + residual add + RMSNorm (0 dyn SMEM, 26*M CTAs vs M CTAs; opt-in via NEUTR_DF2_WIDE_NORM)
// Pass 1: updates resid_io in-place and writes partial sum-of-squares into blk_ss[M_tot, n_tx]
__global__ __launch_bounds__(256)
void k_df2_conv_finish_ss_wide(
    const float* __restrict__ sub_out,   // [M_tot, H]
    const float* __restrict__ dyn,       // [M_tot, 1664]
    const float* __restrict__ base,      // [2, 2, H]
    float*       __restrict__ resid_io,  // [M_tot, H] updated in-place
    float*       __restrict__ blk_ss,    // [M_tot, n_tx]
    int32_t M_tot, int32_t H, int32_t block_stride,
    bool only_draft_rows) {
  GLIMMER_PDL_WAIT();
  const int c    = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int m    = static_cast<int>(blockIdx.y);
  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  float ss = 0.0f;
  if (m < M_tot) {
    const int local_t   = m % block_stride;
    const bool skip_nrm = only_draft_rows && (local_t == 0);
    if (c < H) {
      const int n_groups = H >> 4;
      const size_t dyn_b = (static_cast<size_t>(m) * 4 + 2) * n_groups;
      const int g        = c >> 4;
      const float w0     = __ldg(base + 2 * H + c) + __ldg(dyn + dyn_b + g);
      float v = w0 * __ldg(sub_out + static_cast<size_t>(m) * H + c);
      if (local_t > 0) {
        const float w1 = __ldg(base + 3 * H + c) + __ldg(dyn + dyn_b + n_groups + g);
        v = fmaf(w1, __ldg(sub_out + static_cast<size_t>(m - 1) * H + c), v);
      }
      const float r_new = resid_io[static_cast<size_t>(m) * H + c] + v;
      resid_io[static_cast<size_t>(m) * H + c] = r_new;
      if (!skip_nrm) ss = r_new * r_new;
    }
    if (!skip_nrm) {
      ss = df2_detail::warp_sum(ss);
      __shared__ float s_red[8];
      if (lane == 0) s_red[wid] = ss;
      __syncthreads();
      if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_red[w];
        blk_ss[static_cast<size_t>(m) * gridDim.x + blockIdx.x] = tot;
      }
    }
  }
  GLIMMER_PDL_LAUNCH_DEPENDENTS();
}

// Pass 2: deterministic fixed-order sum over blk_ss[m, 0..n_tx-1] + RMSNorm apply (+ optional FP16/amax)
__global__ __launch_bounds__(256)
void k_df2_conv_finish_apply_wide(
    const float* __restrict__ resid_io,  // [M_tot, H]
    const float* __restrict__ w_norm,    // [H]
    const float* __restrict__ blk_ss,    // [M_tot, n_tx]
    float*       __restrict__ dst_f32,   // [M_out, H]
    __half*      __restrict__ dst_f16,   // optional
    float*       __restrict__ blk_amax,  // optional [M_out, n_tx]
    int32_t M_tot, int32_t H, int32_t block_stride, int32_t n_tx, float eps,
    bool only_draft_rows, bool write_f16, bool write_amax,
    int32_t is_neutr, strata::FastSplineTables tbl) {
  GLIMMER_PDL_WAIT();
  const int m = static_cast<int>(blockIdx.y);
  if (m < M_tot) {
    const int b       = m / block_stride;
    const int local_t = m % block_stride;
    if (!(only_draft_rows && local_t == 0)) {
      const int out_m = only_draft_rows ? (b * (block_stride - 1) + (local_t - 1)) : m;
      const int c     = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
      const int tid   = threadIdx.x;
      const int wid   = tid >> 5;
      const int lane  = tid & 31;
      __shared__ float s_inv_rms;
      __shared__ float s_wm[8];
      if (tid == 0) {
        const float* row_ss = blk_ss + static_cast<size_t>(m) * n_tx;
        float tot = 0.0f;
        for (int i = 0; i < n_tx; ++i) tot += __ldg(row_ss + i);
        float ex = 0.0f, tl = 0.0f;
        s_inv_rms = df2_detail::fast_rsqrt(tot / static_cast<float>(H) + eps, is_neutr, tbl, &ex, &tl);
      }
      __syncthreads();
      float amax = 0.0f;
      if (c < H) {
        const float v = (__ldg(resid_io + static_cast<size_t>(m) * H + c) * s_inv_rms) * __ldg(w_norm + c);
        dst_f32[static_cast<size_t>(out_m) * H + c] = v;
        if (write_f16 && dst_f16 != nullptr) {
          dst_f16[static_cast<size_t>(out_m) * H + c] = __float2half_rn(fminf(fmaxf(v, -65000.0f), 65000.0f));
        }
        if (write_amax) amax = fabsf(v);
      }
      if (write_amax && blk_amax != nullptr) {
        amax = df2_detail::warp_max(amax);
        if (lane == 0) s_wm[wid] = amax;
        __syncthreads();
        if (tid == 0) {
          float mx = 0.0f;
          #pragma unroll
          for (int w = 0; w < 8; ++w) mx = fmaxf(mx, s_wm[w]);
          blk_amax[static_cast<size_t>(out_m) * n_tx + blockIdx.x] = mx;
        }
      }
    }
  }
  GLIMMER_PDL_LAUNCH_DEPENDENTS();
}

// =============================================================================
// 7. Fused Q/K RMSNorm + NeoX RoPE (theta=500000) & Context KV Injection
// =============================================================================

// Single-launch Q/K Norm + NeoX RoPE + FP16 block KV pack from fused QKV [M_tot, 6144]
// Grid: dim3(nh + nkv = 40, M_tot), Block: 128 (= head_dim)
__global__ __launch_bounds__(128)
void k_glimmer_qkv_norm_rope_pack(
    const float*   __restrict__ qkv_in,    // [M_tot, 6144] = [Q(4096), K(1024), V(1024)]
    const float*   __restrict__ q_norm,    // [128]
    const float*   __restrict__ k_norm,    // [128]
    const float*   __restrict__ inv_freq,  // [64]
    const int32_t* __restrict__ d_pos,     // [M_tot]
    float*         __restrict__ q_out,     // [M_tot, 32, 128] FP32
    __half*        __restrict__ tmp_k_out, // [M_tot, 8, 128] FP16
    __half*        __restrict__ tmp_v_out, // [M_tot, 8, 128] FP16
    int32_t M_tot, int32_t nh, int32_t nkv, float eps,
    int32_t is_neutr, strata::FastSplineTables tbl) {
  const int h_idx = static_cast<int>(blockIdx.x);
  const int m     = static_cast<int>(blockIdx.y);
  if (h_idx >= nh + nkv || m >= M_tot) return;

  const int tid  = threadIdx.x;  // 0..127
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int q_dim  = nh * 128;
  const int kv_dim = nkv * 128;
  const int qkv_w  = q_dim + 2 * kv_dim;
  const int32_t pos = d_pos[m];

  const bool is_q = (h_idx < nh);
  const int  h    = is_q ? h_idx : (h_idx - nh);
  const float* row = qkv_in + static_cast<size_t>(m) * qkv_w;
  const float* src = is_q ? (row + h * 128) : (row + q_dim + h * 128);

  if (!is_q) {
    // Also pack V -> tmp_v_out in parallel!
    const float vv = __ldg(row + q_dim + kv_dim + h * 128 + tid);
    tmp_v_out[(static_cast<size_t>(m) * nkv + h) * 128 + tid] =
        __float2half_rn(fminf(fmaxf(vv, -65000.0f), 65000.0f));
  }

  __shared__ float s_vec[128];
  __shared__ float s_red[4];

  const float v = __ldg(src + tid);
  float sq = df2_detail::warp_sum(v * v);
  if (lane == 0) s_red[wid] = sq;
  __syncthreads();
  if (tid == 0) {
    float ex = 0.0f, tl = 0.0f;
    const float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
    s_red[0] = df2_detail::fast_rsqrt(tot * (1.0f / 128.0f) + eps, is_neutr, tbl, &ex, &tl);
  }
  __syncthreads();
  const float* wn = is_q ? q_norm : k_norm;
  s_vec[tid] = (v * s_red[0]) * __ldg(wn + tid);
  __syncthreads();

  // NeoX RoPE (rotary_dim = 128, pairs (tid, tid + 64)) — FP64 range-reduced (0 drift at 100K-1M ctx!)
  if (tid < 64) {
    float sa, ca;
    df2_detail::rope_sincos_f64(pos, __ldg(inv_freq + tid), sa, ca);
    const float a = s_vec[tid], b = s_vec[tid + 64];
    s_vec[tid]      = a * ca - b * sa;
    s_vec[tid + 64] = b * ca + a * sa;
  }
  __syncthreads();

  if (is_q) {
    q_out[(static_cast<size_t>(m) * nh + h) * 128 + tid] = s_vec[tid];
  } else {
    tmp_k_out[(static_cast<size_t>(m) * nkv + h) * 128 + tid] =
        __float2half_rn(fminf(fmaxf(s_vec[tid], -65000.0f), 65000.0f));
  }
}

// Context KV Injection into SWA-2048 Ring Buffer from fused KV [M, 2048]
// Grid: dim3(nkv = 8, M), Block: 128
__global__ __launch_bounds__(128)
void k_glimmer_inject_ctx_kv_fp16(
    const float*   __restrict__ kv_in,         // [M, 2048] = [K(1024), V(1024)]
    __half*        __restrict__ kc_layer,      // [nkv, swa, 128]
    __half*        __restrict__ vc_layer,      // [nkv, swa, 128]
    const float*   __restrict__ k_norm,        // [128]
    const float*   __restrict__ inv_freq,      // [64]
    const int32_t* __restrict__ d_start_pos,   // optional device start_pos
    int32_t                     start_pos_imm, // used if d_start_pos == nullptr
    int32_t M, int32_t nkv, int32_t swa, float eps,
    int32_t is_neutr, strata::FastSplineTables tbl,
    int32_t pos_offset = 0) {
  const int kv = static_cast<int>(blockIdx.x);
  const int mi = static_cast<int>(blockIdx.y);
  if (kv >= nkv || mi >= M) return;

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int32_t pos  = (d_start_pos != nullptr ? *d_start_pos : start_pos_imm) + pos_offset + mi;
  const int32_t slot = pos % swa;

  const int kv_dim = nkv * 128;
  const float* row = kv_in + static_cast<size_t>(mi) * (2 * kv_dim);
  const float* ki  = row + kv * 128;
  const float* vi  = row + kv_dim + kv * 128;

  __half* kd = kc_layer + (static_cast<size_t>(kv) * swa + slot) * 128;
  __half* vd = vc_layer + (static_cast<size_t>(kv) * swa + slot) * 128;

  vd[tid] = __float2half_rn(fminf(fmaxf(__ldg(vi + tid), -65000.0f), 65000.0f));

  __shared__ float s_k[128];
  __shared__ float s_red[4];
  const float kv_v = __ldg(ki + tid);
  float sq = df2_detail::warp_sum(kv_v * kv_v);
  if (lane == 0) s_red[wid] = sq;
  __syncthreads();
  if (tid == 0) {
    float ex = 0.0f, tl = 0.0f;
    const float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
    s_red[0] = df2_detail::fast_rsqrt(tot * (1.0f / 128.0f) + eps, is_neutr, tbl, &ex, &tl);
  }
  __syncthreads();
  s_k[tid] = (kv_v * s_red[0]) * __ldg(k_norm + tid);
  __syncthreads();

  if (tid < 64) {
    float sa, ca;
    df2_detail::rope_sincos_f64(pos, __ldg(inv_freq + tid), sa, ca);
    const float a = s_k[tid], b = s_k[tid + 64];
    s_k[tid]      = a * ca - b * sa;
    s_k[tid + 64] = b * ca + a * sa;
  }
  __syncthreads();
  kd[tid] = __float2half_rn(fminf(fmaxf(s_k[tid], -65000.0f), 65000.0f));
}

// P1-1: Batched multi-slot Context KV Injection (writes row mi -> d_kc_pool[slot_id[mi], layer, kv, pos[mi] % swa])
// Grid: dim3(nkv = 8, total_rows), Block: 128 (0B spills!)
__global__ __launch_bounds__(128)
void k_glimmer_inject_ctx_kv_fp16_batched(
    const float*   __restrict__ kv_in,         // [total_rows, 2048]
    __half*        __restrict__ d_kc_pool,     // [max_slots, n_layers, nkv, swa, 128]
    __half*        __restrict__ d_vc_pool,
    size_t                      kv_slot_stride,
    size_t                      kv_layer_off,
    const float*   __restrict__ k_norm,        // [128]
    const float*   __restrict__ inv_freq,      // [64]
    const int32_t* __restrict__ d_row_slot,    // [total_rows]
    const int32_t* __restrict__ d_row_pos,     // [total_rows]
    int32_t total_rows, int32_t nkv, int32_t swa, float eps,
    int32_t is_neutr, strata::FastSplineTables tbl) {
  const int kv = static_cast<int>(blockIdx.x);
  const int mi = static_cast<int>(blockIdx.y);
  if (kv >= nkv || mi >= total_rows) return;

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int32_t sid  = __ldg(d_row_slot + mi);
  const int32_t pos  = __ldg(d_row_pos + mi);
  if (sid < 0 || pos < 0) return;
  const int32_t slot = pos % swa;

  const int kv_dim = nkv * 128;
  const float* row = kv_in + static_cast<size_t>(mi) * (2 * kv_dim);
  const float* ki  = row + kv * 128;
  const float* vi  = row + kv_dim + kv * 128;

  const size_t base_off = static_cast<size_t>(sid) * kv_slot_stride + kv_layer_off +
                          (static_cast<size_t>(kv) * swa + slot) * 128;
  __half* kd = d_kc_pool + base_off;
  __half* vd = d_vc_pool + base_off;

  vd[tid] = __float2half_rn(fminf(fmaxf(__ldg(vi + tid), -65000.0f), 65000.0f));

  __shared__ float s_k[128];
  __shared__ float s_red[4];
  const float kv_v = __ldg(ki + tid);
  float sq = df2_detail::warp_sum(kv_v * kv_v);
  if (lane == 0) s_red[wid] = sq;
  __syncthreads();
  if (tid == 0) {
    float ex = 0.0f, tl = 0.0f;
    const float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
    s_red[0] = df2_detail::fast_rsqrt(tot * (1.0f / 128.0f) + eps, is_neutr, tbl, &ex, &tl);
  }
  __syncthreads();
  s_k[tid] = (kv_v * s_red[0]) * __ldg(k_norm + tid);
  __syncthreads();

  if (tid < 64) {
    float sa, ca;
    df2_detail::rope_sincos_f64(pos, __ldg(inv_freq + tid), sa, ca);
    const float a = s_k[tid], b = s_k[tid + 64];
    s_k[tid]      = a * ca - b * sa;
    s_k[tid + 64] = b * ca + a * sa;
  }
  __syncthreads();
  kd[tid] = __float2half_rn(fminf(fmaxf(s_k[tid], -65000.0f), 65000.0f));
}

__global__ __launch_bounds__(64)
void k_glimmer_rollback_kv_batch(
    int32_t*       __restrict__ d_slot_kv_len,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_new_lens,
    int32_t                     n_active) {
  for (int32_t i = static_cast<int32_t>(threadIdx.x); i < n_active; i += static_cast<int32_t>(blockDim.x)) {
    const int32_t sid = d_slot_ids[i];
    if (sid >= 0) d_slot_kv_len[sid] = d_new_lens[i];
  }
}

// =============================================================================
// 8. Non-Causal GQA-4 Split-KV FlashAttention-2 (is_causal=false, SWA=2048)
//    32 Q heads / 8 KV heads = EXACT GQA-4! Uses NeuTR certified exp spline!
//    Attends over [ctx_kv (max(0, pos_t+1-2048)..pos0-1), block_kv (0..B_df-1)]!
// =============================================================================
template <int MODE>
__device__ __forceinline__ void glimmer_gqa4_attend_subtile8(
    const __half (&s_k)[16][128],
    const __half (&s_v)[16][128],
    int u0, int n_sub, int32_t base_pos, int32_t bound,
    const float4 q0, const float4 q1, const float4 q2, const float4 q3,
    float inv_sqrt_hd, int lane, int hg,
    int32_t is_neutr, const strata::FastSplineTables& tbl,
    float4& o0, float4& o1, float4& o2, float4& o3,
    float& m_h, float& l_h, bool& has_val,
    float& ex_s, float& tl_s) noexcept {
  if (n_sub <= 0) return;
  if constexpr (MODE == 0) {
    if (base_pos + n_sub - 1 < bound) return;
  }

  float my_sc = -3.402823466e+38f;
  uint32_t valid_bits = 0u;
  const int tk = lane & 7;

  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    if (k >= n_sub) break;
    if constexpr (MODE == 0) {
      if ((base_pos + k) < bound) continue;
    }
    valid_bits |= (1u << k);
    const uint2 kh   = reinterpret_cast<const uint2*>(s_k[u0 + k])[lane];
    const float2 k01 = __half22float2(*reinterpret_cast<const __half2*>(&kh.x));
    const float2 k23 = __half22float2(*reinterpret_cast<const __half2*>(&kh.y));
    float d0 = fmaf(q0.x, k01.x, fmaf(q0.y, k01.y, fmaf(q0.z, k23.x, q0.w * k23.y)));
    float d1 = fmaf(q1.x, k01.x, fmaf(q1.y, k01.y, fmaf(q1.z, k23.x, q1.w * k23.y)));
    float d2 = fmaf(q2.x, k01.x, fmaf(q2.y, k01.y, fmaf(q2.z, k23.x, q2.w * k23.y)));
    float d3 = fmaf(q3.x, k01.x, fmaf(q3.y, k01.y, fmaf(q3.z, k23.x, q3.w * k23.y)));
    d0 = df2_detail::warp_sum(d0) * inv_sqrt_hd;
    d1 = df2_detail::warp_sum(d1) * inv_sqrt_hd;
    d2 = df2_detail::warp_sum(d2) * inv_sqrt_hd;
    d3 = df2_detail::warp_sum(d3) * inv_sqrt_hd;
    if (tk == k) {
      my_sc = (hg == 0) ? d0 : ((hg == 1) ? d1 : ((hg == 2) ? d2 : d3));
    }
  }
  if (valid_bits == 0u) return;

  const bool my_valid = (((valid_bits >> tk) & 1u) != 0u);
  float m_blk = my_valid ? my_sc : -3.402823466e+38f;
  m_blk = fmaxf(m_blk, __shfl_xor_sync(0xFFFFFFFFu, m_blk, 4));
  m_blk = fmaxf(m_blk, __shfl_xor_sync(0xFFFFFFFFu, m_blk, 2));
  m_blk = fmaxf(m_blk, __shfl_xor_sync(0xFFFFFFFFu, m_blk, 1));

  const float m_new = has_val ? fmaxf(m_h, m_blk) : m_blk;
  float alpha_my = 1.0f;
  if (has_val) {
    const float a_head = (m_new > m_h)
        ? df2_detail::fast_exp_neg(m_h - m_new, is_neutr, tbl, &ex_s, &tl_s) : 1.0f;
    const float a0 = __shfl_sync(0xFFFFFFFFu, a_head,  0);
    const float a1 = __shfl_sync(0xFFFFFFFFu, a_head,  8);
    const float a2 = __shfl_sync(0xFFFFFFFFu, a_head, 16);
    const float a3 = __shfl_sync(0xFFFFFFFFu, a_head, 24);
    if (a0 != 1.0f) { o0.x *= a0; o0.y *= a0; o0.z *= a0; o0.w *= a0; }
    if (a1 != 1.0f) { o1.x *= a1; o1.y *= a1; o1.z *= a1; o1.w *= a1; }
    if (a2 != 1.0f) { o2.x *= a2; o2.y *= a2; o2.z *= a2; o2.w *= a2; }
    if (a3 != 1.0f) { o3.x *= a3; o3.y *= a3; o3.z *= a3; o3.w *= a3; }
    alpha_my = (hg == 0) ? a0 : ((hg == 1) ? a1 : ((hg == 2) ? a2 : a3));
  }

  const float p_my = my_valid
      ? ((my_sc == m_new) ? 1.0f : df2_detail::fast_exp_neg(my_sc - m_new, is_neutr, tbl, &ex_s, &tl_s))
      : 0.0f;
  float l_blk = p_my;
  l_blk += __shfl_xor_sync(0xFFFFFFFFu, l_blk, 4);
  l_blk += __shfl_xor_sync(0xFFFFFFFFu, l_blk, 2);
  l_blk += __shfl_xor_sync(0xFFFFFFFFu, l_blk, 1);
  l_h = has_val ? fmaf(l_h, alpha_my, l_blk) : l_blk;
  m_h = m_new;
  has_val = true;

  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    if (k >= n_sub) break;
    if (!((valid_bits >> k) & 1u)) continue;
    const uint2 vh   = reinterpret_cast<const uint2*>(s_v[u0 + k])[lane];
    const float2 v01 = __half22float2(*reinterpret_cast<const __half2*>(&vh.x));
    const float2 v23 = __half22float2(*reinterpret_cast<const __half2*>(&vh.y));
    const float p0 = __shfl_sync(0xFFFFFFFFu, p_my,  0 + k);
    const float p1 = __shfl_sync(0xFFFFFFFFu, p_my,  8 + k);
    const float p2 = __shfl_sync(0xFFFFFFFFu, p_my, 16 + k);
    const float p3 = __shfl_sync(0xFFFFFFFFu, p_my, 24 + k);
    o0.x = fmaf(p0, v01.x, o0.x); o0.y = fmaf(p0, v01.y, o0.y);
    o0.z = fmaf(p0, v23.x, o0.z); o0.w = fmaf(p0, v23.y, o0.w);
    o1.x = fmaf(p1, v01.x, o1.x); o1.y = fmaf(p1, v01.y, o1.y);
    o1.z = fmaf(p1, v23.x, o1.z); o1.w = fmaf(p1, v23.y, o1.w);
    o2.x = fmaf(p2, v01.x, o2.x); o2.y = fmaf(p2, v01.y, o2.y);
    o2.z = fmaf(p2, v23.x, o2.z); o2.w = fmaf(p2, v23.y, o2.w);
    o3.x = fmaf(p3, v01.x, o3.x); o3.y = fmaf(p3, v01.y, o3.y);
    o3.z = fmaf(p3, v23.x, o3.z); o3.w = fmaf(p3, v23.y, o3.w);
  }
}

// Grid: dim3(nkv = 8, num_splits, B_slots * ((B_df + 7) / 8)), Block: 256 (8 warps x 32 lanes)
__global__ __launch_bounds__(256, 2)
void k_glimmer_attn_noncausal_gqa4_split(
    const float*   __restrict__ q_in,       // [B_slots * B_df, 32, 128]
    const __half*  __restrict__ d_kc_pool,  // [max_slots, n_layers, nkv, swa, 128]
    const __half*  __restrict__ d_vc_pool,
    const __half*  __restrict__ tmp_k,      // [B_slots * B_df, nkv, 128]
    const __half*  __restrict__ tmp_v,
    const int32_t* __restrict__ d_slot_ids, // [B_slots] or nullptr -> sid=b
    const int32_t* __restrict__ d_pos0,     // [B_slots]
    int32_t layer_idx, int32_t n_layers,
    int32_t B_slots, int32_t B_df, int32_t nh, int32_t nkv, int32_t swa,
    int32_t num_splits,
    float*         __restrict__ out_f32,    // [B_slots * B_df, 32, 128] (written directly if num_splits == 1)
    float*         __restrict__ part_o,     // [B_slots * B_df, 32, num_splits, 128]
    float*         __restrict__ part_m,     // [B_slots * B_df, 32, num_splits]
    float*         __restrict__ part_l,     // [B_slots * B_df, 32, num_splits]
    int32_t is_neutr, strata::FastSplineTables tbl) {
  const int kv      = static_cast<int>(blockIdx.x);
  const int sp      = static_cast<int>(blockIdx.y);
  const int n_rblks = (B_df + 7) >> 3;
  const int b       = static_cast<int>(blockIdx.z) / n_rblks;
  const int r_blk   = static_cast<int>(blockIdx.z) % n_rblks;
  if (kv >= nkv || sp >= num_splits || b >= B_slots) {
    GLIMMER_PDL_LAUNCH_DEPENDENTS();
    return;
  }

  const int qh0  = kv * 4;
  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;   // 0..7 -> row offset inside 8-row block
  const int lane = tid & 31;   // 0..31 -> float4 dims [lane*4 .. lane*4+3]
  const int hg   = lane >> 3;  // 0..3 -> head within GQA-4 group
  const int lt   = tid >> 4;   // 0..15 cooperative SMEM row
  const int lw   = tid & 15;   // 0..15 cooperative uint4 (8 halfs)

  const int r_base    = r_blk * 8;
  const int t         = r_base + wid;
  const bool valid_r  = (t < B_df);
  const int m         = b * B_df + t;
  const int32_t sid   = (d_slot_ids != nullptr) ? d_slot_ids[b] : b;
  const int32_t pos0  = d_pos0[b];
  // Wave 9 Track 14: Context-adaptive active split count (1 for pos<=256, up to 8 for >64-SM at ctx>=512!)
  const int32_t adapt_sp   = df2_detail::adaptive_dflash_attn_splits(pos0, num_splits);
  const int32_t eff_splits = (num_splits < adapt_sp) ? num_splits : adapt_sp;
  if (sp >= eff_splits) {
    if (eff_splits > 1 && valid_r && num_splits > 1 && (lane & 7) == 0) {
      const size_t o_row  = static_cast<size_t>(m) * nh;
      const size_t ml_idx = (o_row + (qh0 + hg)) * static_cast<size_t>(num_splits) + sp;
      part_m[ml_idx] = -1e30f;
      part_l[ml_idx] = 0.0f;
    }
    GLIMMER_PDL_LAUNCH_DEPENDENTS();
    return;
  }
  const int32_t pos_t = pos0 + t;
  const int32_t k_beg_t = (pos_t + 1 > swa) ? (pos_t + 1 - swa) : 0;
  const int32_t lo      = (pos0 + r_base + 1 > swa) ? (pos0 + r_base + 1 - swa) : 0;
  const float inv_sqrt_hd = rsqrtf(128.0f);

  GLIMMER_PDL_WAIT();

  float4 q0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 q1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 q2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 q3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (valid_r) {
    const float* qb = q_in + static_cast<size_t>(m) * nh * 128;
    q0 = *reinterpret_cast<const float4*>(qb + (qh0 + 0) * 128 + lane * 4);
    q1 = *reinterpret_cast<const float4*>(qb + (qh0 + 1) * 128 + lane * 4);
    q2 = *reinterpret_cast<const float4*>(qb + (qh0 + 2) * 128 + lane * 4);
    q3 = *reinterpret_cast<const float4*>(qb + (qh0 + 3) * 128 + lane * 4);
  }

  float4 o0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 o1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 o2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 o3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float m_h = -3.402823466e+38f;
  float l_h = 0.0f;
  bool has_val = false;
  float ex_s = 0.0f, tl_s = 0.0f;

  alignas(16) __shared__ __half s_k[16][128];
  alignas(16) __shared__ __half s_v[16][128];

  // Partition cached context [lo .. pos0-1] across eff_splits
  const int32_t ctx_cnt = (pos0 > lo) ? (pos0 - lo) : 0;
  const int32_t per_sp  = (ctx_cnt + eff_splits - 1) / eff_splits;
  const int32_t sp_beg  = lo + sp * per_sp;
  const int32_t sp_end  = min(pos0, sp_beg + per_sp);

  const size_t kv_layer_stride = static_cast<size_t>(nkv) * swa * 128;
  const size_t kv_slot_stride  = static_cast<size_t>(n_layers) * kv_layer_stride;
  const size_t kv_head_off     = static_cast<size_t>(sid) * kv_slot_stride +
                                 static_cast<size_t>(layer_idx) * kv_layer_stride +
                                 static_cast<size_t>(kv) * swa * 128;
  const __half* kc_head = d_kc_pool + kv_head_off;
  const __half* vc_head = d_vc_pool + kv_head_off;
  const uint64_t kv_ef_pol = df2_detail::kv_evict_first_policy();

  for (int32_t p0 = sp_beg; p0 < sp_end; p0 += 16) {
    const int n_tok = min(16, sp_end - p0);
    if (lt < n_tok) {
      const int32_t slot = (p0 + lt) % swa;
      *reinterpret_cast<uint4*>(&s_k[lt][lw * 8]) =
          df2_detail::ld_kv_ef_u4(reinterpret_cast<const uint4*>(kc_head + static_cast<size_t>(slot) * 128) + lw, kv_ef_pol);
      *reinterpret_cast<uint4*>(&s_v[lt][lw * 8]) =
          df2_detail::ld_kv_ef_u4(reinterpret_cast<const uint4*>(vc_head + static_cast<size_t>(slot) * 128) + lw, kv_ef_pol);
    }
    __syncthreads();
    if (valid_r) {
      glimmer_gqa4_attend_subtile8<0>(
          s_k, s_v, 0, min(8, n_tok), p0, k_beg_t,
          q0, q1, q2, q3, inv_sqrt_hd, lane, hg, is_neutr, tbl,
          o0, o1, o2, o3, m_h, l_h, has_val, ex_s, tl_s);
      if (n_tok > 8) {
        glimmer_gqa4_attend_subtile8<0>(
            s_k, s_v, 8, n_tok - 8, p0 + 8, k_beg_t,
            q0, q1, q2, q3, inv_sqrt_hd, lane, hg, is_neutr, tbl,
            o0, o1, o2, o3, m_h, l_h, has_val, ex_s, tl_s);
      }
    }
    __syncthreads();
  }

  // Last active split ALSO attends to ALL B_df transient block keys (NON-CAUSAL: is_causal = false!)
  if (sp == eff_splits - 1) {
    for (int j0 = 0; j0 < B_df; j0 += 16) {
      const int n_tok = min(16, B_df - j0);
      if (lt < n_tok) {
        const size_t tm_off = (static_cast<size_t>(b * B_df + j0 + lt) * nkv + kv) * 128;
        *reinterpret_cast<uint4*>(&s_k[lt][lw * 8]) =
            __ldg(reinterpret_cast<const uint4*>(tmp_k + tm_off) + lw);
        *reinterpret_cast<uint4*>(&s_v[lt][lw * 8]) =
            __ldg(reinterpret_cast<const uint4*>(tmp_v + tm_off) + lw);
      }
      __syncthreads();
      if (valid_r) {
        glimmer_gqa4_attend_subtile8<1>(
            s_k, s_v, 0, min(8, n_tok), j0, B_df,
            q0, q1, q2, q3, inv_sqrt_hd, lane, hg, is_neutr, tbl,
            o0, o1, o2, o3, m_h, l_h, has_val, ex_s, tl_s);
        if (n_tok > 8) {
          glimmer_gqa4_attend_subtile8<1>(
              s_k, s_v, 8, n_tok - 8, j0 + 8, B_df,
              q0, q1, q2, q3, inv_sqrt_hd, lane, hg, is_neutr, tbl,
              o0, o1, o2, o3, m_h, l_h, has_val, ex_s, tl_s);
        }
      }
      __syncthreads();
    }
  }

  if (valid_r) {
    if (eff_splits == 1) {
      const float inv0 = __shfl_sync(0xFFFFFFFFu, (l_h > 0.0f) ? (1.0f / l_h) : 0.0f,  0);
      const float inv1 = __shfl_sync(0xFFFFFFFFu, (l_h > 0.0f) ? (1.0f / l_h) : 0.0f,  8);
      const float inv2 = __shfl_sync(0xFFFFFFFFu, (l_h > 0.0f) ? (1.0f / l_h) : 0.0f, 16);
      const float inv3 = __shfl_sync(0xFFFFFFFFu, (l_h > 0.0f) ? (1.0f / l_h) : 0.0f, 24);
      float* ob = out_f32 + static_cast<size_t>(m) * nh * 128;
      *reinterpret_cast<float4*>(ob + (qh0 + 0) * 128 + lane * 4) =
          make_float4(o0.x * inv0, o0.y * inv0, o0.z * inv0, o0.w * inv0);
      *reinterpret_cast<float4*>(ob + (qh0 + 1) * 128 + lane * 4) =
          make_float4(o1.x * inv1, o1.y * inv1, o1.z * inv1, o1.w * inv1);
      *reinterpret_cast<float4*>(ob + (qh0 + 2) * 128 + lane * 4) =
          make_float4(o2.x * inv2, o2.y * inv2, o2.z * inv2, o2.w * inv2);
      *reinterpret_cast<float4*>(ob + (qh0 + 3) * 128 + lane * 4) =
          make_float4(o3.x * inv3, o3.y * inv3, o3.z * inv3, o3.w * inv3);
    } else {
      const size_t o_row = static_cast<size_t>(m) * nh;
      if ((lane & 7) == 0) {
        const size_t ml_idx = (o_row + (qh0 + hg)) * static_cast<size_t>(num_splits) + sp;
        part_m[ml_idx] = has_val ? m_h : -1e30f;
        part_l[ml_idx] = has_val ? l_h : 0.0f;
      }
      *reinterpret_cast<float4*>(part_o + ((o_row + (qh0 + 0)) * num_splits + sp) * 128 + lane * 4) = o0;
      *reinterpret_cast<float4*>(part_o + ((o_row + (qh0 + 1)) * num_splits + sp) * 128 + lane * 4) = o1;
      *reinterpret_cast<float4*>(part_o + ((o_row + (qh0 + 2)) * num_splits + sp) * 128 + lane * 4) = o2;
      *reinterpret_cast<float4*>(part_o + ((o_row + (qh0 + 3)) * num_splits + sp) * 128 + lane * 4) = o3;
    }
  }
  GLIMMER_PDL_LAUNCH_DEPENDENTS();
}

// Split-KV online-softmax reduce (Grid: dim3(nh = 32, M_tot), Block: 128)
__global__ __launch_bounds__(128)
void k_glimmer_attn_split_reduce(
    const float*   __restrict__ part_o,
    const float*   __restrict__ part_m,
    const float*   __restrict__ part_l,
    float*         __restrict__ out_f32,
    int32_t M_tot, int32_t nh, int32_t num_splits,
    int32_t is_neutr, strata::FastSplineTables tbl,
    const int32_t* __restrict__ d_pos0 = nullptr,
    int32_t B_df = 0) {
  const int h = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  if (h >= nh || m >= M_tot) {
    GLIMMER_PDL_LAUNCH_DEPENDENTS();
    return;
  }
  int32_t eff_splits = num_splits;
  if (d_pos0 != nullptr && B_df > 0) {
    const int32_t b = m / B_df;
    const int32_t adapt_sp = df2_detail::adaptive_dflash_attn_splits(__ldg(d_pos0 + b), num_splits);
    eff_splits = (num_splits < adapt_sp) ? num_splits : adapt_sp;
    if (eff_splits <= 1) {
      GLIMMER_PDL_LAUNCH_DEPENDENTS();
      return;  // Short/cold prompt (pos0 <= 256): split 0 wrote out_f32 directly!
    }
  }
  const int tid = threadIdx.x;
  const size_t base = (static_cast<size_t>(m) * nh + h) * static_cast<size_t>(num_splits);

  __shared__ float s_w[kGlimmerMaxAttnSplits];
  __shared__ float s_inv_l;

  GLIMMER_PDL_WAIT();

  if (tid == 0) {
    float m_glob = -1e30f;
    bool any_v = false;
    for (int sp = 0; sp < eff_splits; ++sp) {
      if (part_l[base + sp] > 0.0f) {
        const float ms = part_m[base + sp];
        if (!any_v || ms > m_glob) { m_glob = ms; any_v = true; }
      }
    }
    float l_glob = 0.0f, ex = 0.0f, tl = 0.0f;
    for (int sp = 0; sp < eff_splits; ++sp) {
      const float ls = part_l[base + sp];
      if (any_v && ls > 0.0f) {
        const float ms = part_m[base + sp];
        const float ws = (ms == m_glob) ? 1.0f : df2_detail::fast_exp_neg(ms - m_glob, is_neutr, tbl, &ex, &tl);
        s_w[sp] = ws;
        l_glob = fmaf(ws, ls, l_glob);
      } else {
        s_w[sp] = 0.0f;
      }
    }
    s_inv_l = (l_glob > 0.0f) ? (1.0f / l_glob) : 0.0f;
  }
  __syncthreads();

  const uint64_t ef_pol = df2_detail::kv_evict_first_policy();
  float acc = 0.0f;
  for (int sp = 0; sp < eff_splits; ++sp) {
    const float ws = s_w[sp];
    if (ws > 0.0f) acc = fmaf(ws, df2_detail::ld_kv_ef_f32(part_o + (base + sp) * 128 + tid, ef_pol), acc);
  }
  out_f32[(static_cast<size_t>(m) * nh + h) * 128 + tid] = acc * s_inv_l;
  GLIMMER_PDL_LAUNCH_DEPENDENTS();
}

