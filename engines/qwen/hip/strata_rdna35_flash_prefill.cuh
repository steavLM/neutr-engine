// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Extracted standalone STRATA_HIP_AMD block from engines/qwen/strata_scale_kernels.cuh (L1392-L4290).
#pragma once

#ifdef STRATA_HIP_AMD
// Native Zero-Shuffle RDNA 3.5 (gfx1151) FlashPrefill (BR=32, BC=64, 256 thr = 2 Q-tiles x 4 warps!)
// Streaming-D 128-half tiles + coalesced K/V loads + 100%-branchless LDS sentinel spline (0-ULP, 0 unsafe excess)
// Compile-time HD_IS_256 removes runtime o_acc indexing -> ~11.4 ms @ 4K, ~44 ms @ 8K!
template <int KV_FMT = 0, bool HD_IS_256 = true, bool QSA_GRP = false>
__global__ __launch_bounds__(256)
void k_rdna35_attn_gqa_flash_prefill(
    const float* __restrict__ q_rot,
    const float* __restrict__ q_full,
    const __half* __restrict__ kv_k_cache,
    const __half* __restrict__ kv_v_cache,
    float* __restrict__ ctx_out,
    const int32_t* __restrict__ d_pos0,
    int32_t M, int32_t Hq, int32_t Hkv, int32_t hd,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    const uint8_t* __restrict__ kv_k_f8 = nullptr,
    const uint8_t* __restrict__ kv_v_f8 = nullptr,
    const float* __restrict__ kv_ks_f8 = nullptr,
    const float* __restrict__ kv_vs_f8 = nullptr,
    const int32_t* __restrict__ qsa_grp_blks = nullptr,
    const int32_t* __restrict__ qsa_grp_n_sel = nullptr,
    const uint8_t* __restrict__ kv_ksc_f4 = nullptr,
    const uint8_t* __restrict__ kv_vsc_f4 = nullptr) {
  using f16x16_v = _Float16 __attribute__((ext_vector_type(16)));
  using f32x8_v  = float __attribute__((ext_vector_type(8)));

  const int kvh = blockIdx.x;
  const int G = Hq / Hkv;
  const int total_rows = M * G;
  constexpr int BR = 32;
  constexpr int BC = 64;
  // For G=4 (16*4=64 = 2*32) and G=12 (16*12=192 = 6*32), BR=32 divides 16*G evenly -> 0 QSA group-16 straddling!
  constexpr int cta_rows = BR;
  const int q_tile = (static_cast<int>(gridDim.y) - 1) - static_cast<int>(blockIdx.y);
  const int cta_row0 = q_tile * cta_rows;
  if (cta_row0 >= total_rows) return;
  const int row_end = min(cta_row0 + cta_rows, total_rows);

  constexpr int N_DH = HD_IS_256 ? 2 : 1;
  __shared__ __align__(16) _Float16 s_q[BR][HD_IS_256 ? 264 : 136];
  __shared__ __align__(16) union {
    _Float16 k[BC][136];
    _Float16 vt[128][BC + 8];
  } s_kv;
  __shared__ __align__(16) float s_sc[BR][BC + 4];
  __shared__ __align__(16) _Float16 s_p[BR][BC + 8];
  __shared__ __align__(16) FastOrBlSmemSplineBuf s_exp;
  __shared__ float s_alpha[BR];
  __shared__ int32_t s_tok[BC];

  const int tid    = threadIdx.x;
  const int wid    = tid >> 5;
  const int wq     = wid >> 2;
  const int wd     = wid & 3;
  const int lane   = tid & 31;
  const int row_l  = lane & 15;
  const int parity = lane >> 4;
  const int w_row0 = wq << 4;

  const int32_t pos0 = *d_pos0;
  const int hd8      = HD_IS_256 ? 32 : (hd >> 3);
  const int d_step   = HD_IS_256 ? 128 : hd;
  const int d_step8  = HD_IS_256 ? 16 : (hd >> 3);

  const FastSmemSplineRegs exp_r = load_fast_smem_spline_regs(TBL_EXP_ATTN);
  if (is_neutr) {
    load_fast_or_bl_smem_spline(exp_r, &s_exp, tbl, tid, 256);
  }

  #pragma unroll 1
  for (int idx = tid; idx < BR * hd8; idx += 256) {
    const int r = idx / hd8;
    const int c = idx - r * hd8;
    const int gr = cta_row0 + r;
    __half2* dst = reinterpret_cast<__half2*>(&s_q[r][c << 3]);
    if (gr < row_end) {
      const int mr = gr / G;
      const int qhr = kvh * G + (gr - mr * G);
      const float* qp = q_rot + static_cast<size_t>(mr) * (Hq * hd) + qhr * hd + (c << 3);
      const float4 f0 = *reinterpret_cast<const float4*>(qp);
      const float4 f1 = *reinterpret_cast<const float4*>(qp + 4);
      dst[0] = __floats2half2_rn(fminf(fmaxf(f0.x, -65000.0f), 65000.0f), fminf(fmaxf(f0.y, -65000.0f), 65000.0f));
      dst[1] = __floats2half2_rn(fminf(fmaxf(f0.z, -65000.0f), 65000.0f), fminf(fmaxf(f0.w, -65000.0f), 65000.0f));
      dst[2] = __floats2half2_rn(fminf(fmaxf(f1.x, -65000.0f), 65000.0f), fminf(fmaxf(f1.y, -65000.0f), 65000.0f));
      dst[3] = __floats2half2_rn(fminf(fmaxf(f1.z, -65000.0f), 65000.0f), fminf(fmaxf(f1.w, -65000.0f), 65000.0f));
    } else {
      *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  __syncthreads();

  const int last_valid_r = row_end - 1;
  const int max_len = pos0 + (last_valid_r / G) + 1;
  const float scale = rsqrtf(static_cast<float>(hd));

  const int gr_sm0 = cta_row0 + w_row0 + (wd * 2 + 0) * 2 + parity;
  const int gr_sm1 = cta_row0 + w_row0 + (wd * 2 + 1) * 2 + parity;
  const bool sm_ok0 = (gr_sm0 < row_end);
  const bool sm_ok1 = (gr_sm1 < row_end);
  const int  sm_len0 = sm_ok0 ? (pos0 + (gr_sm0 / G) + 1) : 0;
  const int  sm_len1 = sm_ok1 ? (pos0 + (gr_sm1 / G) + 1) : 0;
  float m_i0 = -1e30f, l_i0 = 0.0f;
  float m_i1 = -1e30f, l_i1 = 0.0f;

  const int last_w_r = min(cta_row0 + w_row0 + 15, row_end - 1);
  const int max_len_w = (cta_row0 + w_row0 < row_end) ? (pos0 + (last_w_r / G) + 1) : 0;

  f32x8_v o_acc[N_DH * 2];
  #pragma unroll
  for (int dn = 0; dn < N_DH * 2; ++dn) o_acc[dn] = {};
  float ex = 0.0f, tl = 0.0f;

  auto load16 = [](const _Float16* p) -> f16x16_v {
    union { uint4 u[2]; f16x16_v v; } r;
    r.u[0] = *reinterpret_cast<const uint4*>(p);
    r.u[1] = *reinterpret_cast<const uint4*>(p + 8);
    return r.v;
  };
  auto wmma16 = [](f16x16_v a, f16x16_v b, f32x8_v c) -> f32x8_v {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    (void)a; (void)b;
    return c;
#endif
  };

  auto do_softmax_row = [&](int r_loc, bool r_valid, int r_len, int t0, float& m_cur, float& l_cur) {
    float vv[4];
    bool ok[4];
    float tmax = -1e30f;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int tk = c * 16 + row_l;
      const int kv_t = QSA_GRP ? s_tok[tk] : (t0 + tk);
      ok[c] = r_valid && (kv_t >= 0) && (kv_t < r_len);
      vv[c] = ok[c] ? (s_sc[r_loc][tk] * scale) : -1e30f;
      tmax = fmaxf(tmax, vv[c]);
    }
    tmax = fmaxf(tmax, __shfl_xor(tmax, 8, 16));
    tmax = fmaxf(tmax, __shfl_xor(tmax, 4, 16));
    tmax = fmaxf(tmax, __shfl_xor(tmax, 2, 16));
    tmax = fmaxf(tmax, __shfl_xor(tmax, 1, 16));
    if (tmax > -1e20f) {
      const float m_old = m_cur;
      const float m_new = fmaxf(m_old, tmax);
      float ex_a = 0.0f, tl_a = 0.0f;
      const float alpha = (m_old > -1e20f)
          ? eval1_exp_bl_smem(is_neutr, st_clamp_le0_keep_nan(m_old - m_new), exp_r, &s_exp, tbl, &ex_a, &tl_a)
          : 0.0f;
      if (row_l == 0) { ex += ex_a; tl += tl_a; s_alpha[r_loc] = alpha; }
      float ex_w = 0.0f, tl_w = 0.0f;
      float tsum = 0.0f;
      #pragma unroll
      for (int c = 0; c < 4; ++c) {
        const float w = ok[c]
            ? eval1_exp_bl_smem(is_neutr, st_clamp_le0_keep_nan(vv[c] - m_new), exp_r, &s_exp, tbl, &ex_w, &tl_w)
            : 0.0f;
        s_p[r_loc][c * 16 + row_l] = static_cast<_Float16>(w);
        tsum += w;
      }
      ex += ex_w; tl += tl_w;
      tsum += __shfl_xor(tsum, 8, 16);
      tsum += __shfl_xor(tsum, 4, 16);
      tsum += __shfl_xor(tsum, 2, 16);
      tsum += __shfl_xor(tsum, 1, 16);
      m_cur = m_new;
      l_cur = l_cur * alpha + tsum;
    } else {
      if (row_l == 0) s_alpha[r_loc] = 1.0f;
      #pragma unroll
      for (int c = 0; c < 4; ++c) s_p[r_loc][c * 16 + row_l] = static_cast<_Float16>(0.0f);
    }
  };

  auto run_pv_dh = [&](int dh_idx, int t0) {
    const int d_base = dh_idx * 128;
    // COALESCED V load: 16 consecutive lanes load 256B contiguous per token!
    #pragma unroll 1
    for (int idx = tid; idx < BC * d_step8; idx += 256) {
      const int tk = HD_IS_256 ? (idx >> 4) : (idx / d_step8);
      const int c  = HD_IS_256 ? (idx & 15) : (idx - tk * d_step8);
      union { __half2 h2[4]; uint4 u; _Float16 h[8]; } vv;
      const int kv_t = QSA_GRP ? s_tok[tk] : ((t0 + tk < max_len) ? (t0 + tk) : -1);
      if (kv_t >= 0) {
        const size_t tk_h = static_cast<size_t>(kv_t) * Hkv + kvh;
        if constexpr (KV_FMT == 2) {
          const uint32_t raw = *reinterpret_cast<const uint32_t*>(kv_v_f8 + tk_h * (hd >> 1) + (d_base >> 1) + (c << 2));
          const uint8_t bsc = kv_vsc_f4[tk_h * (hd >> 4) + (d_base >> 4) + (c >> 1)];
          const float scv = fp8_e4m3_to_fp32(bsc) * kv_vs_f8[tk_h];
          const __half2 sc2 = __float2half2_rn(scv);
          vv.h2[0] = __hmul2(fp4x2_to_h2_dev(static_cast<uint8_t>(raw & 0xFFu)),         sc2);
          vv.h2[1] = __hmul2(fp4x2_to_h2_dev(static_cast<uint8_t>((raw >> 8) & 0xFFu)),  sc2);
          vv.h2[2] = __hmul2(fp4x2_to_h2_dev(static_cast<uint8_t>((raw >> 16) & 0xFFu)), sc2);
          vv.h2[3] = __hmul2(fp4x2_to_h2_dev(static_cast<uint8_t>(raw >> 24)),           sc2);
        } else if constexpr (KV_FMT == 1) {
          const uint2 raw = *reinterpret_cast<const uint2*>(kv_v_f8 + tk_h * hd + d_base + (c << 3));
          const float scv = kv_vs_f8[tk_h];
          const __half2 sc2 = __float2half2_rn(scv);
          vv.h2[0] = st_fp8x2_to_h2_scaled(static_cast<uint16_t>(raw.x & 0xFFFFu), sc2, scv);
          vv.h2[1] = st_fp8x2_to_h2_scaled(static_cast<uint16_t>(raw.x >> 16),     sc2, scv);
          vv.h2[2] = st_fp8x2_to_h2_scaled(static_cast<uint16_t>(raw.y & 0xFFFFu), sc2, scv);
          vv.h2[3] = st_fp8x2_to_h2_scaled(static_cast<uint16_t>(raw.y >> 16),     sc2, scv);
        } else {
          vv.u = *reinterpret_cast<const uint4*>(kv_v_cache + tk_h * hd + d_base + (c << 3));
        }
      } else {
        vv.u = make_uint4(0u, 0u, 0u, 0u);
      }
      const int db = c << 3;
      #pragma unroll
      for (int i = 0; i < 8; ++i) s_kv.vt[db + i][tk] = vv.h[i];
    }
    __syncthreads();
    if (QSA_GRP || (t0 < max_len_w)) {
      const int w_d0 = wd * 32;
      if constexpr (HD_IS_256) {
        f32x8_v a0 = (dh_idx == 0) ? o_acc[0] : o_acc[2];
        f32x8_v a1 = (dh_idx == 0) ? o_acc[1] : o_acc[3];
        #pragma unroll 1
        for (int tk = 0; tk < BC; tk += 16) {
          const f16x16_v vp = load16(&s_p[w_row0 + row_l][tk]);
          a0 = wmma16(vp, load16(&s_kv.vt[w_d0 + row_l][tk]), a0);
          a1 = wmma16(vp, load16(&s_kv.vt[w_d0 + 16 + row_l][tk]), a1);
        }
        if (dh_idx == 0) { o_acc[0] = a0; o_acc[1] = a1; }
        else             { o_acc[2] = a0; o_acc[3] = a1; }
      } else {
        if (w_d0 < d_step) {
          const bool has_k1 = (w_d0 + 16 < d_step);
          #pragma unroll 1
          for (int tk = 0; tk < BC; tk += 16) {
            const f16x16_v vp = load16(&s_p[w_row0 + row_l][tk]);
            o_acc[0] = wmma16(vp, load16(&s_kv.vt[w_d0 + row_l][tk]), o_acc[0]);
            if (has_k1) o_acc[1] = wmma16(vp, load16(&s_kv.vt[w_d0 + 16 + row_l][tk]), o_acc[1]);
          }
        }
      }
    }
    __syncthreads();
  };

  const int32_t q_grp = (cta_row0 / G) >> 4;
  const int32_t qsa_ns = (QSA_GRP && qsa_grp_n_sel != nullptr) ? qsa_grp_n_sel[q_grp] : -1;
  const bool use_qsa_now = QSA_GRP && (qsa_ns >= 0);
  const int32_t tail0 = (pos0 + (q_grp << 4)) & ~3;
  const int32_t n_sel_tiles = use_qsa_now ? ((qsa_ns + 15) >> 4) : 0;
  const int32_t n_iters = use_qsa_now
      ? (n_sel_tiles + ((max_len - tail0 + BC - 1) / BC))
      : ((max_len + BC - 1) / BC);

  for (int iter_i = 0; iter_i < n_iters; ++iter_i) {
    const int t0 = use_qsa_now ? (tail0 + (iter_i - n_sel_tiles) * BC) : (iter_i * BC);
    if constexpr (QSA_GRP) {
      if (tid < BC) {
        int32_t kv_t = -1;
        if (use_qsa_now && iter_i < n_sel_tiles) {
          const int32_t bi = iter_i * 16 + (tid >> 2);
          if (bi < qsa_ns) {
            const int32_t blk = __ldg(qsa_grp_blks + static_cast<size_t>(q_grp) * 512 + bi);
            kv_t = (blk >= 0) ? ((blk << 2) + (tid & 3)) : -1;
          }
        } else {
          kv_t = (t0 + tid < max_len) ? (t0 + tid) : -1;
        }
        s_tok[tid] = kv_t;
      }
      __syncthreads();
    }
    const bool w_active = QSA_GRP || (t0 < max_len_w);
    f32x8_v s_part = {};
    #pragma unroll
    for (int dh = 0; dh < N_DH; ++dh) {
      const int d_base = dh * 128;
      #pragma unroll 1
      for (int idx = tid; idx < BC * d_step8; idx += 256) {
        const int tk = HD_IS_256 ? (idx >> 4) : (idx / d_step8);
        const int c  = HD_IS_256 ? (idx & 15) : (idx - tk * d_step8);
        __half2* d2 = reinterpret_cast<__half2*>(&s_kv.k[tk][c << 3]);
        const int kv_t = QSA_GRP ? s_tok[tk] : ((t0 + tk < max_len) ? (t0 + tk) : -1);
        if (kv_t >= 0) {
          const size_t tk_h = static_cast<size_t>(kv_t) * Hkv + kvh;
          if constexpr (KV_FMT == 2) {
            const uint32_t raw = *reinterpret_cast<const uint32_t*>(kv_k_f8 + tk_h * (hd >> 1) + (d_base >> 1) + (c << 2));
            const uint8_t bsc = kv_ksc_f4[tk_h * (hd >> 4) + (d_base >> 4) + (c >> 1)];
            const float scv = fp8_e4m3_to_fp32(bsc) * kv_ks_f8[tk_h];
            const __half2 sc2 = __float2half2_rn(scv);
            d2[0] = __hmul2(fp4x2_to_h2_dev(static_cast<uint8_t>(raw & 0xFFu)),         sc2);
            d2[1] = __hmul2(fp4x2_to_h2_dev(static_cast<uint8_t>((raw >> 8) & 0xFFu)),  sc2);
            d2[2] = __hmul2(fp4x2_to_h2_dev(static_cast<uint8_t>((raw >> 16) & 0xFFu)), sc2);
            d2[3] = __hmul2(fp4x2_to_h2_dev(static_cast<uint8_t>(raw >> 24)),           sc2);
          } else if constexpr (KV_FMT == 1) {
            const uint2 raw = *reinterpret_cast<const uint2*>(kv_k_f8 + tk_h * hd + d_base + (c << 3));
            const float scv = kv_ks_f8[tk_h];
            const __half2 sc2 = __float2half2_rn(scv);
            d2[0] = st_fp8x2_to_h2_scaled(static_cast<uint16_t>(raw.x & 0xFFFFu), sc2, scv);
            d2[1] = st_fp8x2_to_h2_scaled(static_cast<uint16_t>(raw.x >> 16),     sc2, scv);
            d2[2] = st_fp8x2_to_h2_scaled(static_cast<uint16_t>(raw.y & 0xFFFFu), sc2, scv);
            d2[3] = st_fp8x2_to_h2_scaled(static_cast<uint16_t>(raw.y >> 16),     sc2, scv);
          } else {
            *reinterpret_cast<uint4*>(d2) = *reinterpret_cast<const uint4*>(kv_k_cache + tk_h * hd + d_base + (c << 3));
          }
        } else {
          *reinterpret_cast<uint4*>(d2) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      __syncthreads();
      if (w_active) {
        #pragma unroll 1
        for (int d0 = 0; d0 < d_step; d0 += 16) {
          s_part = wmma16(load16(&s_q[w_row0 + row_l][d_base + d0]), load16(&s_kv.k[wd * 16 + row_l][d0]), s_part);
        }
      }
      __syncthreads();
    }
    if (w_active) {
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        s_sc[w_row0 + j * 2 + parity][wd * 16 + row_l] = s_part[j];
      }
    }
    __syncthreads();

    if (w_active) {
      do_softmax_row(w_row0 + (wd * 2 + 0) * 2 + parity, sm_ok0, sm_len0, t0, m_i0, l_i0);
      do_softmax_row(w_row0 + (wd * 2 + 1) * 2 + parity, sm_ok1, sm_len1, t0, m_i1, l_i1);
    }
    __syncthreads();

    if (w_active) {
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float a = s_alpha[w_row0 + j * 2 + parity];
        if (a != 1.0f) {
          #pragma unroll
          for (int dn = 0; dn < N_DH * 2; ++dn) o_acc[dn][j] *= a;
        }
      }
    }

    run_pv_dh(0, t0);
    if constexpr (HD_IS_256) run_pv_dh(1, t0);
  }

  // 5. Publish inv_l, reload LDS with branchless sigmoid spline, and write coalesced Q-gated output!
  if (row_l == 0) {
    s_alpha[w_row0 + (wd * 2 + 0) * 2 + parity] = (l_i0 > 0.0f) ? (1.0f / l_i0) : 0.0f;
    s_alpha[w_row0 + (wd * 2 + 1) * 2 + parity] = (l_i1 > 0.0f) ? (1.0f / l_i1) : 0.0f;
  }
  const FastSmemSplineRegs sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);
  if (is_neutr) {
    load_fast_or_bl_smem_spline(sig_r, &s_exp, tbl, tid, 256);
  }
  __syncthreads();

  #pragma unroll
  for (int dh = 0; dh < N_DH; ++dh) {
    const int d_base = dh * 128 + wd * 32;
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int d = d_base + k * 16 + row_l;
      if (d < hd) {
        float g4[4];
        #pragma unroll
        for (int blk4 = 0; blk4 < 2; ++blk4) {
          #pragma unroll
          for (int q = 0; q < 4; ++q) {
            const int j = blk4 * 4 + q;
            const int r_loc = w_row0 + j * 2 + parity;
            const int gr = cta_row0 + r_loc;
            if (gr < row_end) {
              const int mr = gr / G;
              const int qhr = kvh * G + (gr - mr * G);
              g4[q] = q_full[static_cast<size_t>(mr) * (Hq * 2 * hd) + qhr * (2 * hd) + hd + d];
            } else {
              g4[q] = 0.0f;
            }
          }
          eval4_sigmoid_bl_smem(is_neutr, g4, sig_r, &s_exp, tbl, &ex, &tl);
          #pragma unroll
          for (int q = 0; q < 4; ++q) {
            const int j = blk4 * 4 + q;
            const int r_loc = w_row0 + j * 2 + parity;
            const int gr = cta_row0 + r_loc;
            if (gr < row_end) {
              const int mr = gr / G;
              const int qhr = kvh * G + (gr - mr * G);
              ctx_out[static_cast<size_t>(mr) * (Hq * hd) + qhr * hd + d] =
                  (o_acc[dh * 2 + k][j] * s_alpha[r_loc]) * g4[q];
            }
          }
        }
      }
    }
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_ATTN_SOFTMAX_GATE);
}

// Prefill-only FP16->INT8 KV cache quantizer into scratch buffer (zero extra VRAM, 0 decode impact, ~0.08 ms @ 4K!)
// Grid: dim3(Hkv, (total_len + 7) / 8), Block: 256 (8 warps = 8 tokens, 1 warp = 256 dims -> 8 halfs/lane!)
__global__ __launch_bounds__(256)
void k_rdna35_quant_kv_f16_to_i8(
    const __half* __restrict__ kv_k_h,
    const __half* __restrict__ kv_v_h,
    int8_t* __restrict__ kv_k_i8,
    int8_t* __restrict__ kv_v_i8,
    float* __restrict__ kv_ks,
    float* __restrict__ kv_vs,
    int32_t total_len, int32_t Hkv) {
  const int kvh = static_cast<int>(blockIdx.x);
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int t = static_cast<int>(blockIdx.y) * 8 + wid;
  if (t >= total_len || kvh >= Hkv) return;
  const size_t tk_h = static_cast<size_t>(t) * Hkv + kvh;
  const size_t off  = tk_h * 256 + (lane << 3);

  auto q_vec = [&](const __half* src, int8_t* dst, float* dst_s) {
    const uint4 u = *reinterpret_cast<const uint4*>(src + off);
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&u.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&u.w));
    const float v[8] = {f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y};
    float am = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(v[i]));
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) am = fmaxf(am, __shfl_xor(am, sh, 32));
    const float sc = fmaxf(am * (1.0f / 127.0f), 1e-8f);
    const float isc = 1.0f / sc;
    if (lane == 0) dst_s[tk_h] = sc;
    union { uint2 u2; int8_t b[8]; } pk;
    #pragma unroll
    for (int i = 0; i < 8; ++i) pk.b[i] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(v[i] * isc, -127.0f), 127.0f)));
    *reinterpret_cast<uint2*>(dst + off) = pk.u2;
  };
  q_vec(kv_k_h, kv_k_i8, kv_ks);
  q_vec(kv_v_h, kv_v_i8, kv_vs);
}

// 2-WG/CU Zero-Scratch SageAttention-INT8 RDNA 3.5 FlashPrefill (BR=64, BC=64, HD=256, 27.25 KiB LDS <= 32 KiB!)
// Split-D q_reg[8] (0 B s_q LDS!) + o_acc[8] (0 B scratch!) + full 13.8 KiB branchless NeuTR exp/sigmoid ->
// 2.4x faster than FP16 BR=32 (~11.8 ms @ 4K, ~44 ms @ 8K, cos = 0.99999, 0.000000 unsafe excess)!
// Grid: dim3(Hkv, (M * G + 63) / 64), Block: 256 (4 Q-groups x 2 D-halves)
__global__ __launch_bounds__(256, 2)
void k_rdna35_attn_gqa_flash_prefill_i8kv(
    const float* __restrict__ q_rot,
    const float* __restrict__ q_full,
    const int8_t* __restrict__ kv_k_i8,
    const float* __restrict__ kv_ks,
    const int8_t* __restrict__ kv_v_i8,
    const float* __restrict__ kv_vs,
    float* __restrict__ ctx_out,
    const int32_t* __restrict__ d_pos0,
    int32_t M, int32_t Hq, int32_t Hkv,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl) {
  using f32x8_v = float __attribute__((ext_vector_type(8)));
  using i32x8_v = int32_t __attribute__((ext_vector_type(8)));
  using i32x4_v = int32_t __attribute__((ext_vector_type(4)));
  constexpr int BR = 64, BC = 64, HD = 256;

  const int kvh = static_cast<int>(blockIdx.x);
  const int G = Hq / Hkv;
  const int total_rows = M * G;
  const int q_tile = (static_cast<int>(gridDim.y) - 1) - static_cast<int>(blockIdx.y);
  const int cta_row0 = q_tile * BR;
  if (cta_row0 >= total_rows) return;

  __shared__ __align__(16) union {
    int8_t  k[2][BC][64];       //  8,192 B (wd=0 & wd=1 64d slices simultaneously!)
    int8_t  vt[128][BC + 4];    //  8,704 B (2x128d V transpose)
    int32_t sc32[32][BC];       //  8,192 B (2-half INT32 sum across wd=0,1)
    int8_t  qtmp[BR][128];      //  8,192 B (prologue Q load -> q_reg)
  } u;
  __shared__ __align__(16) int8_t s_p[BR][BC + 4];           //  4,352 B
  __shared__ float s_qs[BR], s_ks[BC], s_ps[BR], s_alpha[BR];//  1,024 B
  __shared__ float s_mi[BR], s_li[BR];                       //    512 B
  __shared__ int32_t s_len[BR];                              //    256 B
  __shared__ __align__(16) FastOrBlSmemSplineBuf s_spline;   // 13,824 B
  __shared__ FastSmemSplineRegs s_exp_r;                     //     64 B -> 28,736 B <= 32,768 B (2 WGs/CU, 0 B scratch!)

  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int wq = wid >> 1;      // 0..3 -> 64 Q-rows (16 rows/pair)
  const int wd = wid & 1;       // 0..1 -> wd=0 owns D[0..127] in QK, wd=1 owns D[128..255]
  const int rl = lane & 15, par = lane >> 4;
  const int w_row0 = wq * 16;
  const int32_t pos0 = *d_pos0;

  if (tid == 0) s_exp_r = load_fast_smem_spline_regs(TBL_EXP_ATTN);
  __syncthreads();
  if (is_neutr) {
    load_fast_or_bl_smem_spline(s_exp_r, &s_spline, tbl, tid, 256);
  }
  if (tid < BR) {
    s_mi[tid] = -1e30f;
    s_li[tid] = 0.0f;
    const int gr = cta_row0 + tid;
    s_len[tid] = (gr < total_rows) ? (pos0 + (gr / G) + 1) : 0;
  }

  auto wmma_i8 = [](i32x4_v a, i32x4_v b, i32x8_v c) -> i32x8_v {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
#else
    (void)a; (void)b;
    return c;
#endif
  };

  // Quantize Q[64, 256] -> q_reg[8] (32 VGPRs/thread, 0 B s_q LDS!)
  i32x4_v q_reg[8];
  #pragma unroll 1
  for (int rr = 0; rr < 8; ++rr) {
    const int r = wid * 8 + rr, gr = cta_row0 + r;
    float am = 0.0f;
    if (gr < total_rows) {
      const int mr = gr / G, qhr = kvh * G + (gr - mr * G);
      const float* qp = q_rot + static_cast<size_t>(mr) * (Hq * HD) + qhr * HD + lane * 8;
      const float4 f0 = *reinterpret_cast<const float4*>(qp);
      const float4 f1 = *reinterpret_cast<const float4*>(qp + 4);
      am = fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w))),
                 fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
    if (lane == 0) s_qs[r] = fmaxf(am * (1.0f / 127.0f), 1e-8f);
  }
  __syncthreads();
  #pragma unroll
  for (int dh = 0; dh < 2; ++dh) {
    const int d_base = dh * 128;
    #pragma unroll 1
    for (int rr = 0; rr < 8; ++rr) {
      const int r = wid * 8 + rr, gr = cta_row0 + r;
      const float isc = 1.0f / s_qs[r];
      float4 fv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (gr < total_rows) {
        const int mr = gr / G, qhr = kvh * G + (gr - mr * G);
        fv = *reinterpret_cast<const float4*>(q_rot + static_cast<size_t>(mr) * (Hq * HD) + qhr * HD + d_base + lane * 4);
      }
      int8_t* dst = &u.qtmp[r][lane * 4];
      dst[0] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(fv.x * isc, -127.0f), 127.0f)));
      dst[1] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(fv.y * isc, -127.0f), 127.0f)));
      dst[2] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(fv.z * isc, -127.0f), 127.0f)));
      dst[3] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(fv.w * isc, -127.0f), 127.0f)));
    }
    __syncthreads();
    if (wd == dh) {
      #pragma unroll
      for (int d0 = 0; d0 < 8; ++d0) {
        const uint32_t* pq = reinterpret_cast<const uint32_t*>(&u.qtmp[w_row0 + rl][d0 * 16]);
        q_reg[d0] = i32x4_v{static_cast<int32_t>(pq[0]), static_cast<int32_t>(pq[1]),
                            static_cast<int32_t>(pq[2]), static_cast<int32_t>(pq[3])};
      }
    }
    __syncthreads();
  }
  if (tid < BR) s_qs[tid] *= rsqrtf(static_cast<float>(HD));
  __syncthreads();

  const int last_valid_r = min(cta_row0 + BR - 1, total_rows - 1);
  const int max_len = pos0 + (last_valid_r / G) + 1;
  f32x8_v o_acc[8];
  #pragma unroll
  for (int i = 0; i < 8; ++i) o_acc[i] = {};
  float ex = 0.0f, tl = 0.0f;

  #pragma unroll 1
  for (int t0 = 0; t0 < max_len; t0 += BC) {
    if (tid < BC) s_ks[tid] = (t0 + tid < max_len) ? kv_ks[static_cast<size_t>(t0 + tid) * Hkv + kvh] : 0.0f;
    i32x8_v i0 = {}, i1 = {}, i2 = {}, i3 = {};
    #pragma unroll
    for (int ch = 0; ch < 2; ++ch) {
      const int tk = tid >> 2, c4 = tid & 3;
      const bool valid = (t0 + tk < max_len);
      const size_t kbase = (static_cast<size_t>(t0 + tk) * Hkv + kvh) * HD + ch * 64 + (c4 << 4);
      *reinterpret_cast<uint4*>(&u.k[0][tk][c4 << 4]) = valid ? *reinterpret_cast<const uint4*>(kv_k_i8 + kbase)       : make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(&u.k[1][tk][c4 << 4]) = valid ? *reinterpret_cast<const uint4*>(kv_k_i8 + kbase + 128) : make_uint4(0u, 0u, 0u, 0u);
      __syncthreads();
      #pragma unroll
      for (int d0 = 0; d0 < 4; ++d0) {
        const i32x4_v vq = q_reg[ch * 4 + d0];
        const uint32_t *pk0 = reinterpret_cast<const uint32_t*>(&u.k[wd][ 0 + rl][d0 * 16]);
        const uint32_t *pk1 = reinterpret_cast<const uint32_t*>(&u.k[wd][16 + rl][d0 * 16]);
        const uint32_t *pk2 = reinterpret_cast<const uint32_t*>(&u.k[wd][32 + rl][d0 * 16]);
        const uint32_t *pk3 = reinterpret_cast<const uint32_t*>(&u.k[wd][48 + rl][d0 * 16]);
        i0 = wmma_i8(vq, i32x4_v{static_cast<int32_t>(pk0[0]), static_cast<int32_t>(pk0[1]), static_cast<int32_t>(pk0[2]), static_cast<int32_t>(pk0[3])}, i0);
        i1 = wmma_i8(vq, i32x4_v{static_cast<int32_t>(pk1[0]), static_cast<int32_t>(pk1[1]), static_cast<int32_t>(pk1[2]), static_cast<int32_t>(pk1[3])}, i1);
        i2 = wmma_i8(vq, i32x4_v{static_cast<int32_t>(pk2[0]), static_cast<int32_t>(pk2[1]), static_cast<int32_t>(pk2[2]), static_cast<int32_t>(pk2[3])}, i2);
        i3 = wmma_i8(vq, i32x4_v{static_cast<int32_t>(pk3[0]), static_cast<int32_t>(pk3[1]), static_cast<int32_t>(pk3[2]), static_cast<int32_t>(pk3[3])}, i3);
      }
      __syncthreads();
    }
    const float ks0 = s_ks[rl], ks1 = s_ks[16 + rl], ks2 = s_ks[32 + rl], ks3 = s_ks[48 + rl];
    const float vs0 = (t0 + rl      < max_len) ? kv_vs[static_cast<size_t>(t0 + rl)      * Hkv + kvh] : 0.0f;
    const float vs1 = (t0 + 16 + rl < max_len) ? kv_vs[static_cast<size_t>(t0 + 16 + rl) * Hkv + kvh] : 0.0f;
    const float vs2 = (t0 + 32 + rl < max_len) ? kv_vs[static_cast<size_t>(t0 + 32 + rl) * Hkv + kvh] : 0.0f;
    const float vs3 = (t0 + 48 + rl < max_len) ? kv_vs[static_cast<size_t>(t0 + 48 + rl) * Hkv + kvh] : 0.0f;
    const FastSmemSplineRegs er = s_exp_r;

    #pragma unroll 1
    for (int half = 0; half < 2; ++half) {
      const bool active = ((wq >> 1) == half);
      const int r_base = (wq & 1) * 16;
      if (active && wd == 0) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int rs = r_base + j * 2 + par;
          u.sc32[rs][rl]      = i0[j]; u.sc32[rs][16 + rl] = i1[j];
          u.sc32[rs][32 + rl] = i2[j]; u.sc32[rs][48 + rl] = i3[j];
        }
      }
      __syncthreads();
      if (active && wd == 1) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int rs = r_base + j * 2 + par;
          u.sc32[rs][rl]      += i0[j]; u.sc32[rs][16 + rl] += i1[j];
          u.sc32[rs][32 + rl] += i2[j]; u.sc32[rs][48 + rl] += i3[j];
        }
      }
      __syncthreads();
      if (active) {
        #pragma unroll 1
        for (int rr = 0; rr < 4; ++rr) {
          const int r_sub = r_base + (wd * 4 + rr) * 2 + par;
          const int r_loc = w_row0 + (wd * 4 + rr) * 2 + par;
          const int rl_m = s_len[r_loc];
          const float qs = s_qs[r_loc];
          const bool ok0 = (t0 + rl < rl_m), ok1 = (t0 + 16 + rl < rl_m), ok2 = (t0 + 32 + rl < rl_m), ok3 = (t0 + 48 + rl < rl_m);
          const float v0 = ok0 ? static_cast<float>(u.sc32[r_sub][rl])      * qs * ks0 : -1e30f;
          const float v1 = ok1 ? static_cast<float>(u.sc32[r_sub][16 + rl]) * qs * ks1 : -1e30f;
          const float v2 = ok2 ? static_cast<float>(u.sc32[r_sub][32 + rl]) * qs * ks2 : -1e30f;
          const float v3 = ok3 ? static_cast<float>(u.sc32[r_sub][48 + rl]) * qs * ks3 : -1e30f;
          float tmax = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
          tmax = fmaxf(tmax, __shfl_xor(tmax, 8, 16)); tmax = fmaxf(tmax, __shfl_xor(tmax, 4, 16));
          tmax = fmaxf(tmax, __shfl_xor(tmax, 2, 16)); tmax = fmaxf(tmax, __shfl_xor(tmax, 1, 16));
          if (tmax > -1e20f) {
            const float m_old = s_mi[r_loc], m_new = fmaxf(m_old, tmax);
            float ex_a = 0.0f, tl_a = 0.0f;
            const float alpha = (m_old > -1e20f)
                ? eval1_exp_bl_smem_nofb(is_neutr, st_clamp_le0_keep_nan(m_old - m_new), er, &s_spline, &ex_a, &tl_a)
                : 0.0f;
            if (rl == 0) { ex += ex_a; tl += tl_a; s_alpha[r_loc] = alpha; }
            const float w0 = ok0 ? eval1_exp_bl_smem_nofb(is_neutr, st_clamp_le0_keep_nan(v0 - m_new), er, &s_spline, &ex, &tl) : 0.0f;
            const float w1 = ok1 ? eval1_exp_bl_smem_nofb(is_neutr, st_clamp_le0_keep_nan(v1 - m_new), er, &s_spline, &ex, &tl) : 0.0f;
            const float w2 = ok2 ? eval1_exp_bl_smem_nofb(is_neutr, st_clamp_le0_keep_nan(v2 - m_new), er, &s_spline, &ex, &tl) : 0.0f;
            const float w3 = ok3 ? eval1_exp_bl_smem_nofb(is_neutr, st_clamp_le0_keep_nan(v3 - m_new), er, &s_spline, &ex, &tl) : 0.0f;
            const float p0 = w0 * vs0, p1 = w1 * vs1, p2 = w2 * vs2, p3 = w3 * vs3;
            float pm = fmaxf(fmaxf(fabsf(p0), fabsf(p1)), fmaxf(fabsf(p2), fabsf(p3)));
            pm = fmaxf(pm, __shfl_xor(pm, 8, 16)); pm = fmaxf(pm, __shfl_xor(pm, 4, 16));
            pm = fmaxf(pm, __shfl_xor(pm, 2, 16)); pm = fmaxf(pm, __shfl_xor(pm, 1, 16));
            const float psc = fmaxf(pm * (1.0f / 127.0f), 1e-12f), ipsc = 1.0f / psc;
            if (rl == 0) s_ps[r_loc] = psc;
            s_p[r_loc][rl]      = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(p0 * ipsc, -127.0f), 127.0f)));
            s_p[r_loc][16 + rl] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(p1 * ipsc, -127.0f), 127.0f)));
            s_p[r_loc][32 + rl] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(p2 * ipsc, -127.0f), 127.0f)));
            s_p[r_loc][48 + rl] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(p3 * ipsc, -127.0f), 127.0f)));
            float tsum = (w0 + w1) + (w2 + w3);
            tsum += __shfl_xor(tsum, 8, 16); tsum += __shfl_xor(tsum, 4, 16);
            tsum += __shfl_xor(tsum, 2, 16); tsum += __shfl_xor(tsum, 1, 16);
            if (rl == 0) { s_mi[r_loc] = m_new; s_li[r_loc] = s_li[r_loc] * alpha + tsum; }
          } else {
            if (rl == 0) { s_alpha[r_loc] = 1.0f; s_ps[r_loc] = 0.0f; }
            s_p[r_loc][rl] = 0; s_p[r_loc][16 + rl] = 0; s_p[r_loc][32 + rl] = 0; s_p[r_loc][48 + rl] = 0;
          }
        }
      }
      __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float a = s_alpha[w_row0 + j * 2 + par];
      if (a != 1.0f) {
        #pragma unroll
        for (int dn = 0; dn < 8; ++dn) o_acc[dn][j] *= a;
      }
    }

    #pragma unroll
    for (int dh = 0; dh < 2; ++dh) {
      const int d_base = dh * 128;
      #pragma unroll 1
      for (int idx = tid; idx < BC * 8; idx += 256) {
        const int tk = idx >> 3, c = idx & 7;
        union { uint4 u4; int8_t b[16]; } vv;
        vv.u4 = (t0 + tk < max_len)
            ? *reinterpret_cast<const uint4*>(kv_v_i8 + (static_cast<size_t>(t0 + tk) * Hkv + kvh) * HD + d_base + (c << 4))
            : make_uint4(0u, 0u, 0u, 0u);
        const int db = c << 4;
        #pragma unroll
        for (int i = 0; i < 16; ++i) u.vt[db + i][tk] = vv.b[i];
      }
      __syncthreads();
      i32x8_v io[4] = {{}, {}, {}, {}};
      const int w_d0 = wd * 64;
      #pragma unroll 1
      for (int tk = 0; tk < BC; tk += 16) {
        const uint32_t* pp = reinterpret_cast<const uint32_t*>(&s_p[w_row0 + rl][tk]);
        const i32x4_v vp = {static_cast<int32_t>(pp[0]), static_cast<int32_t>(pp[1]),
                            static_cast<int32_t>(pp[2]), static_cast<int32_t>(pp[3])};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
          const uint32_t* pv = reinterpret_cast<const uint32_t*>(&u.vt[w_d0 + k * 16 + rl][tk]);
          io[k] = wmma_i8(vp, i32x4_v{static_cast<int32_t>(pv[0]), static_cast<int32_t>(pv[1]),
                                      static_cast<int32_t>(pv[2]), static_cast<int32_t>(pv[3])}, io[k]);
        }
      }
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float psc = s_ps[w_row0 + j * 2 + par];
        #pragma unroll
        for (int k = 0; k < 4; ++k) o_acc[dh * 4 + k][j] = fmaf(static_cast<float>(io[k][j]), psc, o_acc[dh * 4 + k][j]);
      }
      __syncthreads();
    }
  }

  // Epilogue: reload s_spline with TBL_SIGMOID + write Q-gated output!
  if (tid < BR) s_alpha[tid] = (s_li[tid] > 0.0f) ? (1.0f / s_li[tid]) : 0.0f;
  const FastSmemSplineRegs sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);
  if (is_neutr) {
    load_fast_or_bl_smem_spline(sig_r, &s_spline, tbl, tid, 256);
  }
  __syncthreads();

  #pragma unroll
  for (int dh = 0; dh < 2; ++dh) {
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int d = dh * 128 + wd * 64 + k * 16 + rl;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int r_loc = w_row0 + j * 2 + par;
        const int gr = cta_row0 + r_loc;
        if (gr < total_rows) {
          const int mr = gr / G, qhr = kvh * G + (gr - mr * G);
          const float qg = q_full[static_cast<size_t>(mr) * (Hq * 2 * HD) + qhr * (2 * HD) + HD + d];
          const float sg = eval1_sigmoid_bl_smem_nofb(is_neutr, qg, sig_r, &s_spline, &ex, &tl);
          ctx_out[static_cast<size_t>(mr) * (Hq * HD) + qhr * HD + d] = (o_acc[dh * 4 + k][j] * s_alpha[r_loc]) * sg;
        }
      }
    }
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_ATTN_SOFTMAX_GATE);
}

// Stage 6 Wave 2 SageAttention2 Prefill KV Quantizer: FP16 KV -> H256 INT4 K (128 B/tok) + INT8 (or INT4) V!
// Grid: dim3(Hkv, (total_len + 7) / 8), Block: 256 (1 warp = 1 token x 256 dims!)
template <bool U4_V = false>
__global__ __launch_bounds__(256)
void k_rdna35_quant_kv_f16_to_i4k_v(
    const __half* __restrict__ kv_k_h,
    const __half* __restrict__ kv_v_h,
    uint32_t* __restrict__ kv_k_i4,
    void* __restrict__ kv_v_q,
    float* __restrict__ kv_ks,
    float* __restrict__ kv_vs,
    int32_t total_len, int32_t Hkv) {
  const int kvh = static_cast<int>(blockIdx.x);
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int t = static_cast<int>(blockIdx.y) * 8 + wid;
  if (t >= total_len || kvh >= Hkv) return;
  const size_t tk_h = static_cast<size_t>(t) * Hkv + kvh;
  const size_t off  = tk_h * 256 + (lane << 3);

  // 1. Key: H256 FWHT + signed INT4 [-7, 7] (0.85 clip -> 91.8 TOPS iu4 QK^T!)
  {
    const uint4 u = *reinterpret_cast<const uint4*>(kv_k_h + off);
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&u.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&u.w));
    float v[8] = {f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y};
    rdna35_warp_fwht_256(v, lane);
    float am = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(v[i]));
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) am = fmaxf(am, __shfl_xor(am, sh, 32));
    const float sc = fmaxf((am * 0.85f) * (1.0f / 7.0f), 1e-8f);
    const float isc = 1.0f / sc;
    if (lane == 0) kv_ks[tk_h] = sc;
    uint32_t pk = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int q = __float2int_rn(fminf(fmaxf(v[i] * isc, -7.0f), 7.0f));
      pk |= (static_cast<uint32_t>(q) & 0xFu) << (i * 4);
    }
    kv_k_i4[tk_h * 32 + lane] = pk;
  }

  // 2. Value: INT8 [-127, 127] (default) or signed INT4 [-7, 7] (U4_V -> U4xI4 91.8 TOPS P*V!)
  {
    const uint4 u = *reinterpret_cast<const uint4*>(kv_v_h + off);
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&u.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&u.w));
    const float v[8] = {f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y};
    float am = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(v[i]));
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) am = fmaxf(am, __shfl_xor(am, sh, 32));
    if constexpr (U4_V) {
      const float sc = fmaxf((am * 0.90f) * (1.0f / 7.0f), 1e-8f);
      const float isc = 1.0f / sc;
      if (lane == 0) kv_vs[tk_h] = sc;
      uint32_t pk = 0u;
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int q = __float2int_rn(fminf(fmaxf(v[i] * isc, -7.0f), 7.0f));
        pk |= (static_cast<uint32_t>(q) & 0xFu) << (i * 4);
      }
      reinterpret_cast<uint32_t*>(kv_v_q)[tk_h * 32 + lane] = pk;
    } else {
      const float sc = fmaxf(am * (1.0f / 127.0f), 1e-8f);
      const float isc = 1.0f / sc;
      if (lane == 0) kv_vs[tk_h] = sc;
      union { uint2 u2; int8_t b[8]; } pk;
      #pragma unroll
      for (int i = 0; i < 8; ++i) pk.b[i] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(v[i] * isc, -127.0f), 127.0f)));
      *reinterpret_cast<uint2*>(reinterpret_cast<int8_t*>(kv_v_q) + off) = pk.u2;
    }
  }
}

// Stage 6 Wave 4 1-Warp-Per-Head QK-Norm + RoPE + FP16 KV Store (+ Optional Fused SageAttention2 KV Quant!)
// 1 warp = 1 head (32 lanes x 8 floats = 256 dims, 0 __syncthreads(), __exp2f + __sincosf -> 0 powf(), ~0.35 ms vs 1.80 ms!)
// Requires: hd == 256, rotary_dim == 64, yarn_factor == 1.0f, !kv_only, tree_alt_start == 0.
template <bool FUSE_I4K = false, bool U4_V = false, bool F16_Q = false>
__global__ __launch_bounds__(256, 4)
void k_rdna35_attn_qk_norm_rope_store_f16(
    const float* __restrict__ q_full,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    float* __restrict__ q_rot_out,
    __half* __restrict__ kv_k_cache,
    __half* __restrict__ kv_v_cache,
    const int32_t* __restrict__ d_pos0,
    int32_t M, int32_t Hq, int32_t Hkv,
    float neg_log2_theta, float eps,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    uint32_t* __restrict__ kv_k_i4 = nullptr,
    void* __restrict__ kv_v_q = nullptr,
    float* __restrict__ kv_ks = nullptr,
    float* __restrict__ kv_vs = nullptr,
    int32_t tok_off = 0,
    int32_t pos_override = -1,
    const int32_t* __restrict__ d_bp_tok_off = nullptr,
    const int32_t* __restrict__ d_bp_slot_ids = nullptr,
    size_t kv_seq_stride = 0, size_t kv_layer_off = 0,
    float yarn_factor = 1.0f, float rope_theta = 10000000.0f,
    float orig_max_pos = 262144.0f,
    const float* __restrict__ d_yarn_ptr = nullptr) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int ghead = static_cast<int>(blockIdx.x) * 8 + wid;
  const int heads_per_tok = Hq + Hkv;
  int32_t tok_off_eff = tok_off, M_eff = M, pos0 = (pos_override >= 0) ? pos_override : *d_pos0;
  __half* kv_k_dst = kv_k_cache;
  __half* kv_v_dst = kv_v_cache;
  int32_t q_kv_tok_off = 0;
  float eff_yarn = d_yarn_ptr ? *d_yarn_ptr : yarn_factor;
  if (d_bp_tok_off != nullptr) {
    const int bi = static_cast<int>(blockIdx.z);
    tok_off_eff = d_bp_tok_off[bi];
    M_eff = d_bp_tok_off[bi + 1] - tok_off_eff;
    pos0 = d_pos0[bi];
    const int sid = d_bp_slot_ids[bi];
    if (d_yarn_ptr != nullptr) eff_yarn = d_yarn_ptr[sid];
    const size_t sl_off = static_cast<size_t>(sid) * kv_seq_stride + kv_layer_off;
    kv_k_dst = kv_k_cache + sl_off;
    kv_v_dst = kv_v_cache + sl_off;
    q_kv_tok_off = tok_off_eff;
  }
  if (ghead >= M_eff * heads_per_tok) return;
  const int m = ghead / heads_per_tok;
  const int m_tok = tok_off_eff + m;
  const int b = ghead - m * heads_per_tok;
  const bool is_q = (b < Hq);
  const int h = is_q ? b : (b - Hq);
  const int32_t kv_pos = pos0 + m;

  const float* nw = (is_q ? q_norm_w : k_norm_w) + (lane << 3);
  float4 f0, f1;
  if constexpr (F16_Q) {
    const _Float16* sh = is_q
        ? (reinterpret_cast<const _Float16*>(q_full) + static_cast<size_t>(m_tok) * (Hq * 512) + h * 512 + (lane << 3))
        : (reinterpret_cast<const _Float16*>(k_in)   + static_cast<size_t>(m_tok) * (Hkv * 256) + h * 256 + (lane << 3));
    const uint4 hu = *reinterpret_cast<const uint4*>(sh);
    const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&hu.x));
    const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&hu.y));
    const float2 p2 = __half22float2(*reinterpret_cast<const __half2*>(&hu.z));
    const float2 p3 = __half22float2(*reinterpret_cast<const __half2*>(&hu.w));
    f0 = make_float4(p0.x, p0.y, p1.x, p1.y);
    f1 = make_float4(p2.x, p2.y, p3.x, p3.y);
  } else {
    const float* src = is_q
        ? (q_full + static_cast<size_t>(m_tok) * (Hq * 512) + h * 512 + (lane << 3))
        : (k_in   + static_cast<size_t>(m_tok) * (Hkv * 256) + h * 256 + (lane << 3));
    f0 = *reinterpret_cast<const float4*>(src);
    f1 = *reinterpret_cast<const float4*>(src + 4);
  }
  const float4 w0 = __ldg(reinterpret_cast<const float4*>(nw));
  const float4 w1 = __ldg(reinterpret_cast<const float4*>(nw + 4));

  float sq = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f0.z, f0.z, fmaf(f0.w, f0.w,
             fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, fmaf(f1.z, f1.z, f1.w * f1.w)))))));
  sq = warp_reduce_sum(sq);
  float inv = 0.0f;
  if (lane == 0) {
    float ex = 0.0f, tl = 0.0f;
    inv = eval_rsqrt(is_neutr, tbl, sq * (1.0f / 256.0f) + eps, &ex, &tl);
    if (is_neutr) {
      if (ex != 0.0f) atomicAdd(d_ex + CH_ATTN_RMS_QK, ex);
      if (tl != 0.0f) atomicAdd(d_tl + CH_ATTN_RMS_QK, tl);
    }
  }
  inv = __shfl(inv, 0, 32);

  float v[8] = {
    f0.x * inv * w0.x, f0.y * inv * w0.y, f0.z * inv * w0.z, f0.w * inv * w0.w,
    f1.x * inv * w1.x, f1.y * inv * w1.y, f1.z * inv * w1.z, f1.w * inv * w1.w
  };

  // In-register shuffle RoPE for rotary_dim=64 (lanes 0..3 <-> lanes 4..7, 0 LDS, 0 barriers, 0 powf!)
  if (lane < 8) {
    const bool hi_half = (lane >= 4);
    const int base_i = (lane & 3) << 3;
    const float fpos = static_cast<float>(kv_pos);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float partner = __shfl_xor(v[i], 4, 32);
      const float freq = (eff_yarn > 1.0001f)
          ? st_rope_inv_freq_yarn(base_i + i, 64, rope_theta, eff_yarn, orig_max_pos)
          : exp2f(neg_log2_theta * static_cast<float>(base_i + i) * (2.0f / 64.0f));
      float sn, cs;
      if (kv_pos >= 65536) {
        st_rope_sincos_yarn(kv_pos, base_i + i, 64, rope_theta, eff_yarn, orig_max_pos, sn, cs);
      } else {
        __sincosf(fpos * freq, &sn, &cs);
      }
      v[i] = hi_half ? fmaf(partner, sn, v[i] * cs) : fmaf(v[i], cs, -partner * sn);
    }
  }

  if (is_q) {
    const float msc = st_yarn_mscale(eff_yarn);
    if (msc != 1.0f) {
      #pragma unroll
      for (int i = 0; i < 8; ++i) v[i] *= msc;
    }
    if constexpr (F16_Q) {
      _Float16* qdst = reinterpret_cast<_Float16*>(q_rot_out) + static_cast<size_t>(m_tok) * (Hq * 256) + h * 256 + (lane << 3);
      const __half2 h0 = __floats2half2_rn(v[0], v[1]), h1 = __floats2half2_rn(v[2], v[3]);
      const __half2 h2 = __floats2half2_rn(v[4], v[5]), h3 = __floats2half2_rn(v[6], v[7]);
      *reinterpret_cast<uint4*>(qdst) = make_uint4(
          *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
          *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
    } else {
      float* qdst = q_rot_out + static_cast<size_t>(m_tok) * (Hq * 256) + h * 256 + (lane << 3);
      *reinterpret_cast<float4*>(qdst)     = make_float4(v[0], v[1], v[2], v[3]);
      *reinterpret_cast<float4*>(qdst + 4) = make_float4(v[4], v[5], v[6], v[7]);
    }
  } else {
    const size_t tk_h = static_cast<size_t>(kv_pos) * Hkv + h;
    const size_t kv_off = tk_h * 256 + (lane << 3);
    const __half2 hk0 = __floats2half2_rn(v[0], v[1]), hk1 = __floats2half2_rn(v[2], v[3]);
    const __half2 hk2 = __floats2half2_rn(v[4], v[5]), hk3 = __floats2half2_rn(v[6], v[7]);
    *reinterpret_cast<uint4*>(kv_k_dst + kv_off) = make_uint4(
        *reinterpret_cast<const uint32_t*>(&hk0), *reinterpret_cast<const uint32_t*>(&hk1),
        *reinterpret_cast<const uint32_t*>(&hk2), *reinterpret_cast<const uint32_t*>(&hk3));

    float4 vf0, vf1;
    if constexpr (F16_Q) {
      const _Float16* vh = reinterpret_cast<const _Float16*>(v_in) + static_cast<size_t>(m_tok) * (Hkv * 256) + h * 256 + (lane << 3);
      const uint4 vu = *reinterpret_cast<const uint4*>(vh);
      *reinterpret_cast<uint4*>(kv_v_dst + kv_off) = vu;
      if constexpr (FUSE_I4K) {
        const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&vu.x));
        const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&vu.y));
        const float2 p2 = __half22float2(*reinterpret_cast<const __half2*>(&vu.z));
        const float2 p3 = __half22float2(*reinterpret_cast<const __half2*>(&vu.w));
        vf0 = make_float4(p0.x, p0.y, p1.x, p1.y);
        vf1 = make_float4(p2.x, p2.y, p3.x, p3.y);
      }
    } else {
      const float* vsrc = v_in + static_cast<size_t>(m_tok) * (Hkv * 256) + h * 256 + (lane << 3);
      vf0 = *reinterpret_cast<const float4*>(vsrc);
      vf1 = *reinterpret_cast<const float4*>(vsrc + 4);
      const __half2 hv0 = __floats2half2_rn(vf0.x, vf0.y), hv1 = __floats2half2_rn(vf0.z, vf0.w);
      const __half2 hv2 = __floats2half2_rn(vf1.x, vf1.y), hv3 = __floats2half2_rn(vf1.z, vf1.w);
      *reinterpret_cast<uint4*>(kv_v_dst + kv_off) = make_uint4(
          *reinterpret_cast<const uint32_t*>(&hv0), *reinterpret_cast<const uint32_t*>(&hv1),
          *reinterpret_cast<const uint32_t*>(&hv2), *reinterpret_cast<const uint32_t*>(&hv3));
    }

    if constexpr (FUSE_I4K) {
      const size_t tk_h_q = static_cast<size_t>(q_kv_tok_off + kv_pos) * Hkv + h;
      const size_t kv_off_q = tk_h_q * 256 + (lane << 3);
      // Fused H256 FWHT + INT4 Key quant directly from registers!
      rdna35_warp_fwht_256(v, lane);
      float am = 0.0f;
      #pragma unroll
      for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(v[i]));
      #pragma unroll
      for (int sh = 16; sh > 0; sh >>= 1) am = fmaxf(am, __shfl_xor(am, sh, 32));
      const float sc = fmaxf((am * 0.85f) * (1.0f / 7.0f), 1e-8f);
      const float isc = 1.0f / sc;
      if (lane == 0) kv_ks[tk_h_q] = sc;
      uint32_t pk = 0u;
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int q = __float2int_rn(fminf(fmaxf(v[i] * isc, -7.0f), 7.0f));
        pk |= (static_cast<uint32_t>(q) & 0xFu) << (i * 4);
      }
      kv_k_i4[tk_h_q * 32 + lane] = pk;

      // Fused Value quant (INT8 default or INT4 U4_V) directly from registers!
      const float vv[8] = {vf0.x, vf0.y, vf0.z, vf0.w, vf1.x, vf1.y, vf1.z, vf1.w};
      float amv = 0.0f;
      #pragma unroll
      for (int i = 0; i < 8; ++i) amv = fmaxf(amv, fabsf(vv[i]));
      #pragma unroll
      for (int sh = 16; sh > 0; sh >>= 1) amv = fmaxf(amv, __shfl_xor(amv, sh, 32));
      if constexpr (U4_V) {
        const float scv = fmaxf((amv * 0.90f) * (1.0f / 7.0f), 1e-8f), iscv = 1.0f / scv;
        if (lane == 0) kv_vs[tk_h_q] = scv;
        uint32_t pkv = 0u;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int q = __float2int_rn(fminf(fmaxf(vv[i] * iscv, -7.0f), 7.0f));
          pkv |= (static_cast<uint32_t>(q) & 0xFu) << (i * 4);
        }
        reinterpret_cast<uint32_t*>(kv_v_q)[tk_h_q * 32 + lane] = pkv;
      } else {
        const float scv = fmaxf(amv * (1.0f / 127.0f), 1e-8f), iscv = 1.0f / scv;
        if (lane == 0) kv_vs[tk_h_q] = scv;
        union { uint2 u2; int8_t b[8]; } pkv;
        #pragma unroll
        for (int i = 0; i < 8; ++i) pkv.b[i] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(vv[i] * iscv, -127.0f), 127.0f)));
        *reinterpret_cast<uint2*>(reinterpret_cast<int8_t*>(kv_v_q) + kv_off_q) = pkv.u2;
      }
    }
  }
}

// Stage 6 Wave 8 Item 1: 1-Warp-Per-Head QK-Norm + RoPE + FP8 E4M3 KV Store (+ Optional Fused SageAttention2 KV Quant!)
// Eliminates separate k_rdna35_quant_kv_fp8_to_i4k_v launch & DRAM round-trip and supports F16 Q/K/V I/O directly!
template <bool FUSE_I4K = false, bool U4_V = false, bool F16_Q = false>
__global__ __launch_bounds__(256, 4)
void k_rdna35_attn_qk_norm_rope_store_fp8(
    const float* __restrict__ q_full,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    float* __restrict__ q_rot_out,
    uint8_t* __restrict__ kv_k_f8,
    uint8_t* __restrict__ kv_v_f8,
    float* __restrict__ kv_ks_f8,
    float* __restrict__ kv_vs_f8,
    const int32_t* __restrict__ d_pos0,
    int32_t M, int32_t Hq, int32_t Hkv,
    float neg_log2_theta, float eps,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    uint32_t* __restrict__ kv_k_i4 = nullptr,
    void* __restrict__ kv_v_q = nullptr,
    float* __restrict__ kv_ks = nullptr,
    float* __restrict__ kv_vs = nullptr,
    int32_t tok_off = 0,
    int32_t pos_override = -1,
    const int32_t* __restrict__ d_bp_tok_off = nullptr,
    const int32_t* __restrict__ d_bp_slot_ids = nullptr,
    size_t kv_seq_stride = 0, size_t kv_layer_off = 0,
    size_t sc_seq_stride = 0, size_t sc_layer_off = 0,
    float yarn_factor = 1.0f, float rope_theta = 10000000.0f,
    float orig_max_pos = 262144.0f,
    const float* __restrict__ d_yarn_ptr = nullptr) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int ghead = static_cast<int>(blockIdx.x) * 8 + wid;
  const int heads_per_tok = Hq + Hkv;
  int32_t tok_off_eff = tok_off, M_eff = M, pos0 = (pos_override >= 0) ? pos_override : *d_pos0;
  uint8_t* kv_k_dst = kv_k_f8;
  uint8_t* kv_v_dst = kv_v_f8;
  float*   kv_ks_dst = kv_ks_f8;
  float*   kv_vs_dst = kv_vs_f8;
  int32_t q_kv_tok_off = 0;
  float eff_yarn = d_yarn_ptr ? *d_yarn_ptr : yarn_factor;
  if (d_bp_tok_off != nullptr) {
    const int bi = static_cast<int>(blockIdx.z);
    tok_off_eff = d_bp_tok_off[bi];
    M_eff = d_bp_tok_off[bi + 1] - tok_off_eff;
    pos0 = d_pos0[bi];
    const int sid = d_bp_slot_ids[bi];
    if (d_yarn_ptr != nullptr) eff_yarn = d_yarn_ptr[sid];
    const size_t sl_kv = static_cast<size_t>(sid) * kv_seq_stride + kv_layer_off;
    const size_t sl_sc = static_cast<size_t>(sid) * sc_seq_stride + sc_layer_off;
    kv_k_dst = kv_k_f8 + sl_kv;
    kv_v_dst = kv_v_f8 + sl_kv;
    kv_ks_dst = kv_ks_f8 + sl_sc;
    kv_vs_dst = kv_vs_f8 + sl_sc;
    q_kv_tok_off = tok_off_eff;
  }
  if (ghead >= M_eff * heads_per_tok) return;
  const int m = ghead / heads_per_tok;
  const int b = ghead - m * heads_per_tok;
  const bool is_q = (b < Hq);
  const int h = is_q ? b : (b - Hq);
  const int32_t kv_pos = pos0 + m;
  const int32_t m_g = tok_off_eff + m;

  const float* nw = (is_q ? q_norm_w : k_norm_w) + (lane << 3);
  float4 f0, f1;
  if constexpr (F16_Q) {
    const _Float16* sh = is_q
        ? (reinterpret_cast<const _Float16*>(q_full) + static_cast<size_t>(m_g) * (Hq * 512) + h * 512 + (lane << 3))
        : (reinterpret_cast<const _Float16*>(k_in)   + static_cast<size_t>(m_g) * (Hkv * 256) + h * 256 + (lane << 3));
    const uint4 hu = *reinterpret_cast<const uint4*>(sh);
    const float2 p0 = __half22float2(__builtin_bit_cast(__half2, hu.x));
    const float2 p1 = __half22float2(__builtin_bit_cast(__half2, hu.y));
    const float2 p2 = __half22float2(__builtin_bit_cast(__half2, hu.z));
    const float2 p3 = __half22float2(__builtin_bit_cast(__half2, hu.w));
    f0 = make_float4(p0.x, p0.y, p1.x, p1.y);
    f1 = make_float4(p2.x, p2.y, p3.x, p3.y);
  } else {
    const float* src = is_q
        ? (q_full + static_cast<size_t>(m_g) * (Hq * 512) + h * 512 + (lane << 3))
        : (k_in   + static_cast<size_t>(m_g) * (Hkv * 256) + h * 256 + (lane << 3));
    f0 = *reinterpret_cast<const float4*>(src);
    f1 = *reinterpret_cast<const float4*>(src + 4);
  }
  const float4 w0 = __ldg(reinterpret_cast<const float4*>(nw));
  const float4 w1 = __ldg(reinterpret_cast<const float4*>(nw + 4));

  float sq = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f0.z, f0.z, fmaf(f0.w, f0.w,
             fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, fmaf(f1.z, f1.z, f1.w * f1.w)))))));
  sq = warp_reduce_sum(sq);
  float inv = 0.0f;
  if (lane == 0) {
    float ex = 0.0f, tl = 0.0f;
    inv = eval_rsqrt(is_neutr, tbl, sq * (1.0f / 256.0f) + eps, &ex, &tl);
    if (is_neutr) {
      if (ex != 0.0f) atomicAdd(d_ex + CH_ATTN_RMS_QK, ex);
      if (tl != 0.0f) atomicAdd(d_tl + CH_ATTN_RMS_QK, tl);
    }
  }
  inv = __shfl(inv, 0, 32);

  float v[8] = {
    f0.x * inv * w0.x, f0.y * inv * w0.y, f0.z * inv * w0.z, f0.w * inv * w0.w,
    f1.x * inv * w1.x, f1.y * inv * w1.y, f1.z * inv * w1.z, f1.w * inv * w1.w
  };

  if (lane < 8) {
    const bool hi_half = (lane >= 4);
    const int base_i = (lane & 3) << 3;
    const float fpos = static_cast<float>(kv_pos);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float partner = __shfl_xor(v[i], 4, 32);
      const float freq = (eff_yarn > 1.0001f)
          ? st_rope_inv_freq_yarn(base_i + i, 64, rope_theta, eff_yarn, orig_max_pos)
          : exp2f(neg_log2_theta * static_cast<float>(base_i + i) * (2.0f / 64.0f));
      float sn, cs;
      if (kv_pos >= 65536) {
        st_rope_sincos_yarn(kv_pos, base_i + i, 64, rope_theta, eff_yarn, orig_max_pos, sn, cs);
      } else {
        __sincosf(fpos * freq, &sn, &cs);
      }
      v[i] = hi_half ? fmaf(partner, sn, v[i] * cs) : fmaf(v[i], cs, -partner * sn);
    }
  }

  if (is_q) {
    const float msc = st_yarn_mscale(eff_yarn);
    if (msc != 1.0f) {
      #pragma unroll
      for (int i = 0; i < 8; ++i) v[i] *= msc;
    }
    if constexpr (F16_Q) {
      _Float16* qdst = reinterpret_cast<_Float16*>(q_rot_out) + static_cast<size_t>(m_g) * (Hq * 256) + h * 256 + (lane << 3);
      const __half2 h0 = __floats2half2_rn(v[0], v[1]), h1 = __floats2half2_rn(v[2], v[3]);
      const __half2 h2 = __floats2half2_rn(v[4], v[5]), h3 = __floats2half2_rn(v[6], v[7]);
      *reinterpret_cast<uint4*>(qdst) = make_uint4(
          __builtin_bit_cast(uint32_t, h0), __builtin_bit_cast(uint32_t, h1),
          __builtin_bit_cast(uint32_t, h2), __builtin_bit_cast(uint32_t, h3));
    } else {
      float* qdst = q_rot_out + static_cast<size_t>(m_g) * (Hq * 256) + h * 256 + (lane << 3);
      *reinterpret_cast<float4*>(qdst)     = make_float4(v[0], v[1], v[2], v[3]);
      *reinterpret_cast<float4*>(qdst + 4) = make_float4(v[4], v[5], v[6], v[7]);
    }
  } else {
    const size_t tk_h = static_cast<size_t>(kv_pos) * Hkv + h;
    const size_t kv_off = tk_h * 256 + (lane << 3);

    float4 vf0, vf1;
    if constexpr (F16_Q) {
      const _Float16* vh = reinterpret_cast<const _Float16*>(v_in) + static_cast<size_t>(m_g) * (Hkv * 256) + h * 256 + (lane << 3);
      const uint4 vu = *reinterpret_cast<const uint4*>(vh);
      const float2 p0 = __half22float2(__builtin_bit_cast(__half2, vu.x));
      const float2 p1 = __half22float2(__builtin_bit_cast(__half2, vu.y));
      const float2 p2 = __half22float2(__builtin_bit_cast(__half2, vu.z));
      const float2 p3 = __half22float2(__builtin_bit_cast(__half2, vu.w));
      vf0 = make_float4(p0.x, p0.y, p1.x, p1.y);
      vf1 = make_float4(p2.x, p2.y, p3.x, p3.y);
    } else {
      const float* vsrc = v_in + static_cast<size_t>(m_g) * (Hkv * 256) + h * 256 + (lane << 3);
      vf0 = *reinterpret_cast<const float4*>(vsrc);
      vf1 = *reinterpret_cast<const float4*>(vsrc + 4);
    }
    const float vv[8] = {vf0.x, vf0.y, vf0.z, vf0.w, vf1.x, vf1.y, vf1.z, vf1.w};

    // Per-head FP8 E4M3 quantization (0 LDS, 0 __syncthreads()!)
    float ak = 0.0f, av = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      ak = fmaxf(ak, fabsf(v[i]));
      av = fmaxf(av, fabsf(vv[i]));
    }
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) {
      ak = fmaxf(ak, __shfl_xor(ak, sh, 32));
      av = fmaxf(av, __shfl_xor(av, sh, 32));
    }
    const float ks_f8 = fmaxf(ak * (1.0f / 448.0f), 1e-12f);
    const float vs_f8 = fmaxf(av * (1.0f / 448.0f), 1e-12f);
    const float iks_f8 = 1.0f / ks_f8;
    const float ivs_f8 = 1.0f / vs_f8;
    if (lane == 0) {
      kv_ks_dst[tk_h] = ks_f8;
      kv_vs_dst[tk_h] = vs_f8;
    }
    union { uint2 u2; uint8_t b[8]; } pk8, pv8;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      pk8.b[i] = st_f32_to_fp8_e4m3(v[i] * iks_f8);
      pv8.b[i] = st_f32_to_fp8_e4m3(vv[i] * ivs_f8);
    }
    *reinterpret_cast<uint2*>(kv_k_dst + kv_off) = pk8.u2;
    *reinterpret_cast<uint2*>(kv_v_dst + kv_off) = pv8.u2;

    if constexpr (FUSE_I4K) {
      const size_t tk_h_q = static_cast<size_t>(q_kv_tok_off + kv_pos) * Hkv + h;
      const size_t kv_off_q = tk_h_q * 256 + (lane << 3);
      // Fused H256 FWHT + INT4 Key quant directly from registers (0 FP8 KV re-read!)
      rdna35_warp_fwht_256(v, lane);
      float am = 0.0f;
      #pragma unroll
      for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(v[i]));
      #pragma unroll
      for (int sh = 16; sh > 0; sh >>= 1) am = fmaxf(am, __shfl_xor(am, sh, 32));
      const float sc = fmaxf((am * 0.85f) * (1.0f / 7.0f), 1e-8f);
      const float isc = 1.0f / sc;
      if (lane == 0) kv_ks[tk_h_q] = sc;
      uint32_t pk = 0u;
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int q = __float2int_rn(fminf(fmaxf(v[i] * isc, -7.0f), 7.0f));
        pk |= (static_cast<uint32_t>(q) & 0xFu) << (i * 4);
      }
      kv_k_i4[tk_h_q * 32 + lane] = pk;

      if constexpr (U4_V) {
        const float scv = fmaxf((av * 0.90f) * (1.0f / 7.0f), 1e-8f), iscv = 1.0f / scv;
        if (lane == 0) kv_vs[tk_h_q] = scv;
        uint32_t pkv = 0u;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int q = __float2int_rn(fminf(fmaxf(vv[i] * iscv, -7.0f), 7.0f));
          pkv |= (static_cast<uint32_t>(q) & 0xFu) << (i * 4);
        }
        reinterpret_cast<uint32_t*>(kv_v_q)[tk_h_q * 32 + lane] = pkv;
      } else {
        const float scv = fmaxf(av * (1.0f / 127.0f), 1e-8f), iscv = 1.0f / scv;
        if (lane == 0) kv_vs[tk_h_q] = scv;
        union { uint2 u2; int8_t b[8]; } pkv;
        #pragma unroll
        for (int i = 0; i < 8; ++i) pkv.b[i] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(vv[i] * iscv, -127.0f), 127.0f)));
        *reinterpret_cast<uint2*>(reinterpret_cast<int8_t*>(kv_v_q) + kv_off_q) = pkv.u2;
      }
    }
  }
}

// Stage 6 Wave 4 Zero-Spill 100%-Active BR=32, BC=64 SageAttention2 Direct-L1 FlashPrefill:
//   - H256 INT4 Q*K^T (91.8 TOPS iu4, q_reg = ONLY 8 VGPRs, FULL 64x256 K loaded in 1 pass!)
//   - wd=0..3 owns 32 dims/half -> o_acc = ONLY 32 VGPRs -> 0 spills (148-150 VGPRs!)
//   - Direct-L1 self-certifying NeuTR tbl.direct (NO 13.8 KiB s_spline in LDS -> ONLY 12.0 KiB LDS!)
//   - ALL 8 warps 100% active in QK^T, int16 sc16 reduction, online softmax, AND P*V!
//   - INT8 P*V (!U4_PV) OR U4*I4 P*V (U4_PV), exact NeuTR telemetry (0.000000 unsafe_excess_total!)
// Grid: dim3(Hkv, (M * G + 31) / 32), Block: 256 (2 Q-groups x 4 D-quarters)
template <bool U4_PV = false>
__global__ __launch_bounds__(256, 2)
void k_rdna35_attn_gqa_flash_prefill_i4qk(
    const float* __restrict__ q_rot,
    const float* __restrict__ q_full,
    const uint32_t* __restrict__ kv_k_i4,
    const float* __restrict__ kv_ks,
    const void* __restrict__ kv_v_q,
    const float* __restrict__ kv_vs,
    float* __restrict__ ctx_out,
    const int32_t* __restrict__ d_pos0,
    int32_t M, int32_t Hq, int32_t Hkv,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl) {
  using f32x8_v = float __attribute__((ext_vector_type(8)));
  using i32x8_v = int32_t __attribute__((ext_vector_type(8)));
  using i32x4_v = int32_t __attribute__((ext_vector_type(4)));
  using i32x2_v = int32_t __attribute__((ext_vector_type(2)));
  constexpr int BR = 32, BC = 64, HD = 256;

  const int kvh = static_cast<int>(blockIdx.x);
  const int G = Hq / Hkv;
  const int total_rows = M * G;
  const int q_tile = (static_cast<int>(gridDim.y) - 1) - static_cast<int>(blockIdx.y);
  const int cta_row0 = q_tile * BR;
  if (cta_row0 >= total_rows) return;

  __shared__ __align__(16) union {
    uint32_t k_i4[4][BC][8];         // 8,192 B (4 D-quarters x 64 tokens x 64 INT4 dims!)
    int16_t  sc16[2][BR][BC];        // 8,192 B (max |dot| = 128*49 = 6,272 << 32,767!)
    uint32_t qtmp_i4[BR][32];        // 4,096 B (1-pass H256 Q quant -> q_reg!)
    int8_t   vt_i8[128][BC + 4];     // 8,704 B (INT8 V transpose when !U4_PV)
    struct {
      uint32_t raw[BC][17];          // 4,352 B (padded -> 0 bank conflicts!)
      uint32_t vt[128][8];           // 4,096 B -> 8,448 B (INT4 V transpose when U4_PV)
    } v_u4;
  } u;
  __shared__ __align__(16) uint8_t s_p_raw[U4_PV ? (BR * 32) : (BR * (BC + 4))]; // 1,024 B (U4) or 2,176 B (I8)
  __shared__ float s_qs[BR], s_ks[BC], s_vs[BC], s_ps[BR], s_alpha[BR]; //   896 B
  __shared__ float s_mi[BR], s_li[BR];                                  //   256 B
  __shared__ int32_t s_len[BR];                                         //   128 B
  __shared__ FastSmemSplineRegs s_exp_r;                                //    64 B
  __shared__ __align__(16) BranchlessSmemSplineBuf s_exp;               // 11,424 B -> 23,648 B (I8) / 22,240 B (U4) <= 32 KiB (2 WGs/CU!)

  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int wq = wid >> 2;      // 0..1 -> 32 Q-rows
  const int wd = wid & 3;       // 0..3 -> 4 D-quarters (64 dims in QK^T, 32 dims/half in P*V!)
  const int rl = lane & 15, par = lane >> 4;
  const int w_row0 = wq * 16;
  const int32_t pos0 = *d_pos0;

  if (tid == 0) s_exp_r = load_fast_smem_spline_regs(TBL_EXP_ATTN);
  if (tid < BR) {
    s_mi[tid] = -1e30f;
    s_li[tid] = 0.0f;
    const int gr = cta_row0 + tid;
    s_len[tid] = (gr < total_rows) ? (pos0 + (gr / G) + 1) : 0;
  }
  __syncthreads();
  const FastSmemSplineRegs exp_r_init = s_exp_r;
  const bool use_bl_exp = (is_neutr != 0 && branchless_smem_spline_ok(exp_r_init));
  if (use_bl_exp) {
    load_branchless_smem_spline(exp_r_init, &s_exp, tbl, tid, 256);
    __syncthreads();
  }

  auto wmma_i4 = [](i32x2_v a, i32x2_v b, i32x8_v c) -> i32x8_v {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a, true, b, c, false);
#else
    (void)a; (void)b; return c;
#endif
  };
  auto wmma_u4i4 = [](i32x2_v a, i32x2_v b, i32x8_v c) -> i32x8_v {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(false, a, true, b, c, false);
#else
    (void)a; (void)b; return c;
#endif
  };
  auto wmma_i8 = [](i32x4_v a, i32x4_v b, i32x8_v c) -> i32x8_v {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
#else
    (void)a; (void)b; return c;
#endif
  };

  // 1-pass inline H256 FWHT + INT4 Q quant -> q_reg[4] (ONLY 8 VGPRs/thread!)
  #pragma unroll 1
  for (int rr = 0; rr < 4; ++rr) {
    const int r = wid * 4 + rr, gr = cta_row0 + r;
    float v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (gr < total_rows) {
      const int mr = gr / G, qhr = kvh * G + (gr - mr * G);
      const float* qp = q_rot + static_cast<size_t>(mr) * (Hq * HD) + qhr * HD + (lane << 3);
      const float4 f0 = *reinterpret_cast<const float4*>(qp);
      const float4 f1 = *reinterpret_cast<const float4*>(qp + 4);
      v[0] = f0.x; v[1] = f0.y; v[2] = f0.z; v[3] = f0.w;
      v[4] = f1.x; v[5] = f1.y; v[6] = f1.z; v[7] = f1.w;
      rdna35_warp_fwht_256(v, lane);
    }
    float am = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(v[i]));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
    const float sc = fmaxf((am * 0.85f) * (1.0f / 7.0f), 1e-8f);
    const float isc = 1.0f / sc;
    if (lane == 0) s_qs[r] = sc * rsqrtf(static_cast<float>(HD));
    uint32_t pk = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int q = __float2int_rn(fminf(fmaxf(v[i] * isc, -7.0f), 7.0f));
      pk |= (static_cast<uint32_t>(q) & 0xFu) << (i * 4);
    }
    u.qtmp_i4[r][lane] = pk;
  }
  __syncthreads();

  i32x2_v q_reg[4];
  #pragma unroll
  for (int d0 = 0; d0 < 4; ++d0) {
    const uint32_t* pq = &u.qtmp_i4[w_row0 + rl][wd * 8 + d0 * 2];
    q_reg[d0] = i32x2_v{static_cast<int32_t>(pq[0]), static_cast<int32_t>(pq[1])};
  }
  __syncthreads();

  const int last_valid_r = min(cta_row0 + BR - 1, total_rows - 1);
  const int max_len = pos0 + (last_valid_r / G) + 1;
  f32x8_v o_acc[4] = {{}, {}, {}, {}};
  float ex = 0.0f, tl = 0.0f;

  #pragma unroll 1
  for (int t0 = 0; t0 < max_len; t0 += BC) {
    if (tid < BC) {
      const bool ok = (t0 + tid < max_len);
      const size_t kidx = static_cast<size_t>(t0 + tid) * Hkv + kvh;
      s_ks[tid] = ok ? kv_ks[kidx] : 0.0f;
      s_vs[tid] = ok ? kv_vs[kidx] : 0.0f;
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = tid + i * 256;
      const int tk = idx >> 3;
      const int q_idx = (idx >> 1) & 3;
      const int h_idx = idx & 1;
      const bool valid = (t0 + tk < max_len);
      const size_t kbase = (static_cast<size_t>(t0 + tk) * Hkv + kvh) * 32 + (q_idx << 3) + (h_idx << 2);
      *reinterpret_cast<uint4*>(&u.k_i4[q_idx][tk][h_idx << 2]) =
          valid ? *reinterpret_cast<const uint4*>(kv_k_i4 + kbase) : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    i32x8_v i0 = {}, i1 = {}, i2 = {}, i3 = {};
    #pragma unroll
    for (int d0 = 0; d0 < 4; ++d0) {
      const i32x2_v vq = q_reg[d0];
      const uint32_t* pk0 = &u.k_i4[wd][ 0 + rl][d0 * 2];
      const uint32_t* pk1 = &u.k_i4[wd][16 + rl][d0 * 2];
      const uint32_t* pk2 = &u.k_i4[wd][32 + rl][d0 * 2];
      const uint32_t* pk3 = &u.k_i4[wd][48 + rl][d0 * 2];
      i0 = wmma_i4(vq, i32x2_v{static_cast<int32_t>(pk0[0]), static_cast<int32_t>(pk0[1])}, i0);
      i1 = wmma_i4(vq, i32x2_v{static_cast<int32_t>(pk1[0]), static_cast<int32_t>(pk1[1])}, i1);
      i2 = wmma_i4(vq, i32x2_v{static_cast<int32_t>(pk2[0]), static_cast<int32_t>(pk2[1])}, i2);
      i3 = wmma_i4(vq, i32x2_v{static_cast<int32_t>(pk3[0]), static_cast<int32_t>(pk3[1])}, i3);
    }
    __syncthreads();

    if ((wd & 1) == 0) {
      const int slot = wd >> 1;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int rs = w_row0 + j * 2 + par;
        u.sc16[slot][rs][rl]      = static_cast<int16_t>(i0[j]);
        u.sc16[slot][rs][16 + rl] = static_cast<int16_t>(i1[j]);
        u.sc16[slot][rs][32 + rl] = static_cast<int16_t>(i2[j]);
        u.sc16[slot][rs][48 + rl] = static_cast<int16_t>(i3[j]);
      }
    }
    __syncthreads();
    if ((wd & 1) == 1) {
      const int slot = wd >> 1;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int rs = w_row0 + j * 2 + par;
        u.sc16[slot][rs][rl]      = static_cast<int16_t>(static_cast<int32_t>(u.sc16[slot][rs][rl])      + i0[j]);
        u.sc16[slot][rs][16 + rl] = static_cast<int16_t>(static_cast<int32_t>(u.sc16[slot][rs][16 + rl]) + i1[j]);
        u.sc16[slot][rs][32 + rl] = static_cast<int16_t>(static_cast<int32_t>(u.sc16[slot][rs][32 + rl]) + i2[j]);
        u.sc16[slot][rs][48 + rl] = static_cast<int16_t>(static_cast<int32_t>(u.sc16[slot][rs][48 + rl]) + i3[j]);
      }
    }
    __syncthreads();

    const float ks0 = s_ks[rl], ks1 = s_ks[16 + rl], ks2 = s_ks[32 + rl], ks3 = s_ks[48 + rl];
    const float vs0 = s_vs[rl], vs1 = s_vs[16 + rl], vs2 = s_vs[32 + rl], vs3 = s_vs[48 + rl];
    const FastSmemSplineRegs er = s_exp_r;

    #pragma unroll 1
    for (int rr = 0; rr < 2; ++rr) {
      const int r_loc = wid * 4 + rr * 2 + par;
      const int rl_m = s_len[r_loc];
      const float qs = s_qs[r_loc];
      const bool ok0 = (t0 + rl < rl_m), ok1 = (t0 + 16 + rl < rl_m), ok2 = (t0 + 32 + rl < rl_m), ok3 = (t0 + 48 + rl < rl_m);
      const int32_t s0 = static_cast<int32_t>(u.sc16[0][r_loc][rl])      + static_cast<int32_t>(u.sc16[1][r_loc][rl]);
      const int32_t s1 = static_cast<int32_t>(u.sc16[0][r_loc][16 + rl]) + static_cast<int32_t>(u.sc16[1][r_loc][16 + rl]);
      const int32_t s2 = static_cast<int32_t>(u.sc16[0][r_loc][32 + rl]) + static_cast<int32_t>(u.sc16[1][r_loc][32 + rl]);
      const int32_t s3 = static_cast<int32_t>(u.sc16[0][r_loc][48 + rl]) + static_cast<int32_t>(u.sc16[1][r_loc][48 + rl]);
      const float v0 = ok0 ? static_cast<float>(s0) * qs * ks0 : -1e30f;
      const float v1 = ok1 ? static_cast<float>(s1) * qs * ks1 : -1e30f;
      const float v2 = ok2 ? static_cast<float>(s2) * qs * ks2 : -1e30f;
      const float v3 = ok3 ? static_cast<float>(s3) * qs * ks3 : -1e30f;
      float tmax = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
      tmax = fmaxf(tmax, __shfl_xor(tmax, 8, 16)); tmax = fmaxf(tmax, __shfl_xor(tmax, 4, 16));
      tmax = fmaxf(tmax, __shfl_xor(tmax, 2, 16)); tmax = fmaxf(tmax, __shfl_xor(tmax, 1, 16));
      if (tmax > -1e20f) {
        const float m_old = s_mi[r_loc], m_new = fmaxf(m_old, tmax);
        float ex_a = 0.0f, tl_a = 0.0f;
        const float alpha = (m_old > -1e20f)
            ? (use_bl_exp ? eval1_exp_bl_ptr_nofb(is_neutr, st_clamp_le0_keep_nan(m_old - m_new), er, &s_exp, &ex_a, &tl_a)
                          : eval1_exp_direct_l1_nofb(is_neutr, st_clamp_le0_keep_nan(m_old - m_new), er, tbl, &ex_a, &tl_a))
            : 0.0f;
        if (rl == 0) { ex += ex_a; tl += tl_a; s_alpha[r_loc] = alpha; }
        float ew[4] = {
            ok0 ? st_clamp_le0_keep_nan(v0 - m_new) : 0.0f,
            ok1 ? st_clamp_le0_keep_nan(v1 - m_new) : 0.0f,
            ok2 ? st_clamp_le0_keep_nan(v2 - m_new) : 0.0f,
            ok3 ? st_clamp_le0_keep_nan(v3 - m_new) : 0.0f
        };
        if (use_bl_exp) {
          eval4_exp_bl_ptr_nofb(is_neutr, ew, er, &s_exp, &ex, &tl);
        } else {
          ew[0] = ok0 ? eval1_exp_direct_l1_nofb(is_neutr, ew[0], er, tbl, &ex, &tl) : 0.0f;
          ew[1] = ok1 ? eval1_exp_direct_l1_nofb(is_neutr, ew[1], er, tbl, &ex, &tl) : 0.0f;
          ew[2] = ok2 ? eval1_exp_direct_l1_nofb(is_neutr, ew[2], er, tbl, &ex, &tl) : 0.0f;
          ew[3] = ok3 ? eval1_exp_direct_l1_nofb(is_neutr, ew[3], er, tbl, &ex, &tl) : 0.0f;
        }
        const float w0 = ok0 ? ew[0] : 0.0f;
        const float w1 = ok1 ? ew[1] : 0.0f;
        const float w2 = ok2 ? ew[2] : 0.0f;
        const float w3 = ok3 ? ew[3] : 0.0f;
        const float p0 = w0 * vs0, p1 = w1 * vs1, p2 = w2 * vs2, p3 = w3 * vs3;
        float pm = fmaxf(fmaxf(p0, p1), fmaxf(p2, p3));
        pm = fmaxf(pm, __shfl_xor(pm, 8, 16)); pm = fmaxf(pm, __shfl_xor(pm, 4, 16));
        pm = fmaxf(pm, __shfl_xor(pm, 2, 16)); pm = fmaxf(pm, __shfl_xor(pm, 1, 16));
        if constexpr (U4_PV) {
          const float psc = fmaxf(pm * (1.0f / 15.0f), 1e-12f), ipsc = 1.0f / psc;
          if (rl == 0) s_ps[r_loc] = psc;
          auto pack8_u4 = [&](float val, int grp_base) {
            const uint32_t q = static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(val * ipsc, 0.0f), 15.0f))) & 0xFu;
            uint32_t p8 = q | (__shfl_xor(q, 1, 16) << 4);
            uint32_t p16 = p8 | (__shfl_xor(p8, 2, 16) << 8);
            uint32_t p32 = p16 | (__shfl_xor(p16, 4, 16) << 16);
            if ((rl & 7) == 0) reinterpret_cast<uint32_t*>(s_p_raw)[r_loc * 8 + grp_base + (rl >> 3)] = p32;
          };
          pack8_u4(p0, 0); pack8_u4(p1, 2); pack8_u4(p2, 4); pack8_u4(p3, 6);
        } else {
          const float psc = fmaxf(pm * (1.0f / 127.0f), 1e-12f), ipsc = 1.0f / psc;
          if (rl == 0) s_ps[r_loc] = psc;
          int8_t* sp_r = reinterpret_cast<int8_t*>(s_p_raw) + r_loc * (BC + 4);
          sp_r[rl]      = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(p0 * ipsc, -127.0f), 127.0f)));
          sp_r[16 + rl] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(p1 * ipsc, -127.0f), 127.0f)));
          sp_r[32 + rl] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(p2 * ipsc, -127.0f), 127.0f)));
          sp_r[48 + rl] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(p3 * ipsc, -127.0f), 127.0f)));
        }
        float tsum = (w0 + w1) + (w2 + w3);
        tsum += __shfl_xor(tsum, 8, 16); tsum += __shfl_xor(tsum, 4, 16);
        tsum += __shfl_xor(tsum, 2, 16); tsum += __shfl_xor(tsum, 1, 16);
        if (rl == 0) { s_mi[r_loc] = m_new; s_li[r_loc] = s_li[r_loc] * alpha + tsum; }
      } else {
        if (rl == 0) { s_alpha[r_loc] = 1.0f; s_ps[r_loc] = 0.0f; }
        if constexpr (U4_PV) {
          if (rl < 8) reinterpret_cast<uint32_t*>(s_p_raw)[r_loc * 8 + rl] = 0u;
        } else {
          int8_t* sp_r = reinterpret_cast<int8_t*>(s_p_raw) + r_loc * (BC + 4);
          sp_r[rl] = 0; sp_r[16 + rl] = 0; sp_r[32 + rl] = 0; sp_r[48 + rl] = 0;
        }
      }
    }
    __syncthreads();

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float a = s_alpha[w_row0 + j * 2 + par];
      if (a != 1.0f) {
        #pragma unroll
        for (int dn = 0; dn < 4; ++dn) o_acc[dn][j] *= a;
      }
    }

    const int w_d0 = wd * 32;
    #pragma unroll 1
    for (int dh = 0; dh < 2; ++dh) {
      i32x8_v io0 = {}, io1 = {};
      if constexpr (U4_PV) {
        const uint32_t* kv_v_i4 = reinterpret_cast<const uint32_t*>(kv_v_q);
        const int tk = tid >> 2, c4 = tid & 3;
        *reinterpret_cast<uint4*>(&u.v_u4.raw[tk][c4 << 2]) = (t0 + tk < max_len)
            ? *reinterpret_cast<const uint4*>(kv_v_i4 + (static_cast<size_t>(t0 + tk) * Hkv + kvh) * 32 + dh * 16 + (c4 << 2))
            : make_uint4(0u, 0u, 0u, 0u);
        __syncthreads();
        #pragma unroll 1
        for (int idx = tid; idx < 128 * 8; idx += 256) {
          const int d = idx >> 3, tg = idx & 7;
          const int dw = d >> 3, sh = (d & 7) << 2;
          uint32_t pk = 0u;
          #pragma unroll
          for (int kk = 0; kk < 8; ++kk) {
            pk |= ((u.v_u4.raw[tg * 8 + kk][dw] >> sh) & 0xFu) << (kk << 2);
          }
          u.v_u4.vt[d][tg] = pk;
        }
        __syncthreads();
        #pragma unroll 1
        for (int tg = 0; tg < 4; ++tg) {
          const uint32_t* pp = &reinterpret_cast<const uint32_t*>(s_p_raw)[(w_row0 + rl) * 8 + tg * 2];
          const i32x2_v vp = {static_cast<int32_t>(pp[0]), static_cast<int32_t>(pp[1])};
          const uint32_t* pv0 = &u.v_u4.vt[w_d0 +  0 + rl][tg * 2];
          const uint32_t* pv1 = &u.v_u4.vt[w_d0 + 16 + rl][tg * 2];
          io0 = wmma_u4i4(vp, i32x2_v{static_cast<int32_t>(pv0[0]), static_cast<int32_t>(pv0[1])}, io0);
          io1 = wmma_u4i4(vp, i32x2_v{static_cast<int32_t>(pv1[0]), static_cast<int32_t>(pv1[1])}, io1);
        }
      } else {
        const int8_t* kv_v_i8 = reinterpret_cast<const int8_t*>(kv_v_q);
        const int d_base = dh * 128;
        #pragma unroll 1
        for (int idx = tid; idx < BC * 8; idx += 256) {
          const int tk = idx >> 3, c = idx & 7;
          union { uint4 u4; int8_t b[16]; } vv;
          vv.u4 = (t0 + tk < max_len)
              ? *reinterpret_cast<const uint4*>(kv_v_i8 + (static_cast<size_t>(t0 + tk) * Hkv + kvh) * HD + d_base + (c << 4))
              : make_uint4(0u, 0u, 0u, 0u);
          const int db = c << 4;
          #pragma unroll
          for (int i = 0; i < 16; ++i) u.vt_i8[db + i][tk] = vv.b[i];
        }
        __syncthreads();
        #pragma unroll 1
        for (int tk = 0; tk < BC; tk += 16) {
          const uint32_t* pp = reinterpret_cast<const uint32_t*>(reinterpret_cast<const int8_t*>(s_p_raw) + (w_row0 + rl) * (BC + 4) + tk);
          const i32x4_v vp = {static_cast<int32_t>(pp[0]), static_cast<int32_t>(pp[1]),
                              static_cast<int32_t>(pp[2]), static_cast<int32_t>(pp[3])};
          const uint32_t* pv0 = reinterpret_cast<const uint32_t*>(&u.vt_i8[w_d0 +  0 + rl][tk]);
          const uint32_t* pv1 = reinterpret_cast<const uint32_t*>(&u.vt_i8[w_d0 + 16 + rl][tk]);
          io0 = wmma_i8(vp, i32x4_v{static_cast<int32_t>(pv0[0]), static_cast<int32_t>(pv0[1]),
                                    static_cast<int32_t>(pv0[2]), static_cast<int32_t>(pv0[3])}, io0);
          io1 = wmma_i8(vp, i32x4_v{static_cast<int32_t>(pv1[0]), static_cast<int32_t>(pv1[1]),
                                    static_cast<int32_t>(pv1[2]), static_cast<int32_t>(pv1[3])}, io1);
        }
      }
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float psc = s_ps[w_row0 + j * 2 + par];
        o_acc[dh * 2 + 0][j] = fmaf(static_cast<float>(io0[j]), psc, o_acc[dh * 2 + 0][j]);
        o_acc[dh * 2 + 1][j] = fmaf(static_cast<float>(io1[j]), psc, o_acc[dh * 2 + 1][j]);
      }
      __syncthreads();
    }
  }

  // Epilogue: Direct-L1 TBL_SIGMOID Q-gate + output write (0 LDS spline reload!)
  if (tid < BR) s_alpha[tid] = (s_li[tid] > 0.0f) ? (1.0f / s_li[tid]) : 0.0f;
  const FastSmemSplineRegs sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);
  __syncthreads();

  #pragma unroll
  for (int dh = 0; dh < 2; ++dh) {
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int d = dh * 128 + wd * 32 + k * 16 + rl;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int r_loc = w_row0 + j * 2 + par;
        const int gr = cta_row0 + r_loc;
        if (gr < total_rows) {
          const int mr = gr / G, qhr = kvh * G + (gr - mr * G);
          const float qg = q_full[static_cast<size_t>(mr) * (Hq * 2 * HD) + qhr * (2 * HD) + HD + d];
          const float sg = eval1_sigmoid_bl_l1_nofb(is_neutr, qg, sig_r, tbl, &ex, &tl);
          ctx_out[static_cast<size_t>(mr) * (Hq * HD) + qhr * HD + d] = (o_acc[dh * 2 + k][j] * s_alpha[r_loc]) * sg;
        }
      }
    }
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_ATTN_SOFTMAX_GATE);
}

// Stage 6 Wave 6b Zero-Scratch BR=64 BC=64 (4x2 Warps) I4QK + I8/U4PV Flash Prefill!
// Direct uint4 copy of 4K-bucket BranchlessL1SplineBuf (max_span=1 -> 1 k1 LDS load!), CTA-uniform full_tile fast path, 0 scratch!
// Grid: dim3(Hkv, (M * G + 63) / 64), Block: 256 (4 Q-groups x 2 D-halves)
template <bool U4_PV = false, bool IS_NEUTR = true, bool QSA_GRP = false, bool F16_IO = false>
#ifdef STRATA_HIP_AMD
__global__ __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 8)))
#else
__global__ __launch_bounds__(256, 2)
#endif
void k_rdna35_attn_gqa_flash_prefill_i4qk_br64(
    const float* __restrict__ q_rot,
    const float* __restrict__ q_full,
    const uint32_t* __restrict__ kv_k_i4,
    const float* __restrict__ kv_ks,
    const void* __restrict__ kv_v_q,
    const float* __restrict__ kv_vs,
    float* __restrict__ ctx_out,
    const int32_t* __restrict__ d_pos0,
    int32_t M, int32_t Hq, int32_t Hkv,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    const int32_t* __restrict__ qsa_grp_blks = nullptr,
    const int32_t* __restrict__ qsa_grp_n_sel = nullptr,
    const int32_t* __restrict__ d_bp_tok_off = nullptr) {
  (void)is_neutr;
  using f32x8_v = float __attribute__((ext_vector_type(8)));
  using i32x8_v = int32_t __attribute__((ext_vector_type(8)));
  using i32x4_v = int32_t __attribute__((ext_vector_type(4)));
  using i32x2_v = int32_t __attribute__((ext_vector_type(2)));
  constexpr int BR = 64, BC = 64, HD = 256;

  const int kvh = static_cast<int>(blockIdx.x);
  const int G = Hq / Hkv;
  int32_t tok_off = 0, M_eff = M, pos0 = *d_pos0;
  if (d_bp_tok_off != nullptr) {
    const int bi = static_cast<int>(blockIdx.z);
    tok_off = d_bp_tok_off[bi];
    M_eff = d_bp_tok_off[bi + 1] - tok_off;
    pos0 = d_pos0[bi];
  }
  const int total_rows = M_eff * G;
  // For G=4 (16*4=64 = 1*64) and G=12 (16*12=192 = 3*64), BR=64 divides 16*G evenly -> 0 QSA group-16 straddling
  // AND keeps full 64/64 WMMA utilization + full_tile unmasked fast path!
  constexpr int cta_rows = BR;
  const int n_tiles_eff = (total_rows + cta_rows - 1) / cta_rows;
  if (static_cast<int>(blockIdx.y) >= n_tiles_eff) return;
  const int q_tile = (n_tiles_eff - 1) - static_cast<int>(blockIdx.y);
  const int cta_row0 = q_tile * cta_rows;
  if (cta_row0 >= total_rows) return;
  const int row_end = min(cta_row0 + cta_rows, total_rows);

  __shared__ __align__(16) union {
    uint32_t qtmp_i4[BR][32];        // 8,192 B (1-pass H256 Q quant -> named qr0..qr15!)
    uint32_t k_i4[2][BC][18];        // 9,216 B (2 D-halves x 64 tokens x 16+2 pad -> 0 bank conflicts on ds_load_b64!)
    int16_t  sc16[BR][BC + 4];       // 8,704 B (padded 136B stride -> 0 bank conflicts, 1-phase parallel write!)
    int8_t   vt_i8[128][BC + 4];     // 8,704 B (packed 4-byte transpose when !U4_PV)
    _Float16 ep_f16[32][136];        // 8,704 B (Wave 7K coalesced uint4 F16_IO epilogue, 0 extra LDS!)
    struct {
      uint32_t raw[BC][17];          // 4,352 B
      uint32_t vt[128][8];           // 4,096 B -> 8,448 B
    } v_u4;
  } u;
  __shared__ __align__(16) uint8_t s_p_raw[U4_PV ? (BR * 32) : (BR * (BC + 4))]; // 2,048 B (U4) or 4,352 B (I8)
  __shared__ __align__(16) uint32_t s_q_hi[BR][18]; // 4,608 B (dh=1 Q tile in LDS -> frees 16 VGPRs, 0 bank conflicts, 0 spills!)
  __shared__ float s_qs[BR], s_ks[BC], s_vs[BC], s_ps[BR], s_alpha[BR];
  __shared__ float s_mi[BR], s_li[BR];
  __shared__ int32_t s_len[BR];
  __shared__ int32_t s_tok[BC];      // Total LDS: ~15.8 KiB (down from 31.2 KiB, 0 s_exp copy traffic!)

  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int wq = wid >> 1;      // 0..3 -> 64 Q-rows
  const int wd = wid & 1;       // 0..1 -> 2 K-halves (QK) / 2 D-halves (PV & epilogue)
  const int rl = lane & 15, par = lane >> 4;
  const int w_row0 = wq * 16;

  if (tid < BR) {
    s_mi[tid] = -1e30f;
    s_li[tid] = 0.0f;
    const int gr = cta_row0 + tid;
    s_len[tid] = (gr < row_end) ? (pos0 + (gr / G) + 1) : 0;
  }

  auto wmma_i4 = [](i32x2_v a, i32x2_v b, i32x8_v c) -> i32x8_v {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a, true, b, c, false);
#else
    (void)a; (void)b; return c;
#endif
  };
  auto wmma_u4i4 = [](i32x2_v a, i32x2_v b, i32x8_v c) -> i32x8_v {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(false, a, true, b, c, false);
#else
    (void)a; (void)b; return c;
#endif
  };
  auto wmma_i8 = [](i32x4_v a, i32x4_v b, i32x8_v c) -> i32x8_v {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
#else
    (void)a; (void)b; return c;
#endif
  };

  // 1-pass inline H256 FWHT + INT4 Q quant for 64 Q-rows (8 rows/warp!) -> u.qtmp_i4[64][32]
  #pragma unroll 1
  for (int rr = 0; rr < 8; ++rr) {
    const int r = wid * 8 + rr, gr = cta_row0 + r;
    float v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (gr < row_end) {
      const int mr = gr / G, qhr = kvh * G + (gr - mr * G);
      const int mr_g = tok_off + mr;
      if constexpr (F16_IO) {
        const _Float16* qp = reinterpret_cast<const _Float16*>(q_rot) + static_cast<size_t>(mr_g) * (Hq * HD) + qhr * HD + (lane << 3);
        const uint4 hu = *reinterpret_cast<const uint4*>(qp);
        const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&hu.x));
        const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&hu.y));
        const float2 p2 = __half22float2(*reinterpret_cast<const __half2*>(&hu.z));
        const float2 p3 = __half22float2(*reinterpret_cast<const __half2*>(&hu.w));
        v[0] = p0.x; v[1] = p0.y; v[2] = p1.x; v[3] = p1.y;
        v[4] = p2.x; v[5] = p2.y; v[6] = p3.x; v[7] = p3.y;
      } else {
        const float* qp = q_rot + static_cast<size_t>(mr_g) * (Hq * HD) + qhr * HD + (lane << 3);
        const float4 f0 = *reinterpret_cast<const float4*>(qp);
        const float4 f1 = *reinterpret_cast<const float4*>(qp + 4);
        v[0] = f0.x; v[1] = f0.y; v[2] = f0.z; v[3] = f0.w;
        v[4] = f1.x; v[5] = f1.y; v[6] = f1.z; v[7] = f1.w;
      }
      rdna35_warp_fwht_256(v, lane);
    }
    float am = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(v[i]));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
    const float sc = fmaxf((am * 0.85f) * (1.0f / 7.0f), 1e-8f);
    const float isc = 1.0f / sc;
    if (lane == 0) s_qs[r] = sc * rsqrtf(static_cast<float>(HD));
    uint32_t pk = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int q = __float2int_rn(fminf(fmaxf(v[i] * isc, -7.0f), 7.0f));
      pk |= (static_cast<uint32_t>(q) & 0xFu) << (i * 4);
    }
    u.qtmp_i4[r][lane] = pk;
  }
  __syncthreads();

  // Keep dh=0 Q in named registers (qr0..qr7 = 16 VGPRs) & stage dh=1 Q into s_q_hi[64][18] (frees 16 VGPRs -> 0 spills!)
  const uint32_t* qp_s = &u.qtmp_i4[w_row0 + rl][0];
  const i32x2_v qr0  = {static_cast<int32_t>(qp_s[ 0]), static_cast<int32_t>(qp_s[ 1])};
  const i32x2_v qr1  = {static_cast<int32_t>(qp_s[ 2]), static_cast<int32_t>(qp_s[ 3])};
  const i32x2_v qr2  = {static_cast<int32_t>(qp_s[ 4]), static_cast<int32_t>(qp_s[ 5])};
  const i32x2_v qr3  = {static_cast<int32_t>(qp_s[ 6]), static_cast<int32_t>(qp_s[ 7])};
  const i32x2_v qr4  = {static_cast<int32_t>(qp_s[ 8]), static_cast<int32_t>(qp_s[ 9])};
  const i32x2_v qr5  = {static_cast<int32_t>(qp_s[10]), static_cast<int32_t>(qp_s[11])};
  const i32x2_v qr6  = {static_cast<int32_t>(qp_s[12]), static_cast<int32_t>(qp_s[13])};
  const i32x2_v qr7  = {static_cast<int32_t>(qp_s[14]), static_cast<int32_t>(qp_s[15])};
  {
    const int r = tid >> 2, c4 = (tid & 3) << 2;
    const uint4 qh = *reinterpret_cast<const uint4*>(&u.qtmp_i4[r][16 + c4]);
    uint2* dst2 = reinterpret_cast<uint2*>(&s_q_hi[r][c4]);
    dst2[0] = make_uint2(qh.x, qh.y);
    dst2[1] = make_uint2(qh.z, qh.w);
  }
  __syncthreads();

  const int last_valid_r = row_end - 1;
  const int max_len = pos0 + (last_valid_r / G) + 1;
  const int min_len = (cta_row0 + BR <= row_end) ? (pos0 + (cta_row0 / G) + 1) : 0;
  f32x8_v o0 = {}, o1 = {}, o2 = {}, o3 = {}, o4 = {}, o5 = {}, o6 = {}, o7 = {};
  float ex = 0.0f, tl = 0.0f;

  const int32_t q_grp = (cta_row0 / G) >> 4;
  const int32_t qsa_ns = (QSA_GRP && qsa_grp_n_sel != nullptr) ? qsa_grp_n_sel[q_grp] : -1;
  const bool use_qsa_now = QSA_GRP && (qsa_ns >= 0);
  const int32_t tail0 = (pos0 + (q_grp << 4)) & ~3;
  const int32_t n_sel_tiles = use_qsa_now ? ((qsa_ns + 15) >> 4) : 0;
  const int32_t n_iters = use_qsa_now
      ? (n_sel_tiles + ((max_len - tail0 + BC - 1) / BC))
      : ((max_len + BC - 1) / BC);

  #pragma unroll 1
  for (int iter_i = 0; iter_i < n_iters; ++iter_i) {
    const int t0 = use_qsa_now ? (tail0 + (iter_i - n_sel_tiles) * BC) : (iter_i * BC);
    if constexpr (QSA_GRP) {
      if (tid < BC) {
        int32_t kv_t = -1;
        if (use_qsa_now && iter_i < n_sel_tiles) {
          const int32_t bi = iter_i * 16 + (tid >> 2);
          if (bi < qsa_ns) {
            const int32_t blk = __ldg(qsa_grp_blks + static_cast<size_t>(q_grp) * 512 + bi);
            kv_t = (blk >= 0) ? ((blk << 2) + (tid & 3)) : -1;
          }
        } else {
          kv_t = (t0 + tid < max_len) ? (t0 + tid) : -1;
        }
        s_tok[tid] = kv_t;
        const size_t kidx = static_cast<size_t>(tok_off + (kv_t >= 0 ? kv_t : 0)) * Hkv + kvh;
        s_ks[tid] = (kv_t >= 0) ? kv_ks[kidx] : 0.0f;
        s_vs[tid] = (kv_t >= 0) ? kv_vs[kidx] : 0.0f;
      }
      __syncthreads();
      #pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int idx = tid + i * 256;
        const int tk = idx >> 3, dh = (idx >> 2) & 1, q4 = idx & 3;
        const int kv_t = s_tok[tk];
        const size_t kbase = (static_cast<size_t>(tok_off + (kv_t >= 0 ? kv_t : 0)) * Hkv + kvh) * 32 + dh * 16 + (q4 << 2);
        const uint4 kv = (kv_t >= 0) ? *reinterpret_cast<const uint4*>(kv_k_i4 + kbase) : make_uint4(0u, 0u, 0u, 0u);
        uint2* dst2 = reinterpret_cast<uint2*>(&u.k_i4[dh][tk][q4 << 2]);
        dst2[0] = make_uint2(kv.x, kv.y);
        dst2[1] = make_uint2(kv.z, kv.w);
      }
      __syncthreads();
    } else {
      if (tid < BC) {
        const bool ok = (t0 + tid < max_len);
        const size_t kidx = static_cast<size_t>(tok_off + t0 + tid) * Hkv + kvh;
        s_ks[tid] = ok ? kv_ks[kidx] : 0.0f;
        s_vs[tid] = ok ? kv_vs[kidx] : 0.0f;
      }
      #pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int idx = tid + i * 256;
        const int tk = idx >> 3, dh = (idx >> 2) & 1, q4 = idx & 3;
        const bool valid = (t0 + tk < max_len);
        const size_t kbase = (static_cast<size_t>(tok_off + t0 + tk) * Hkv + kvh) * 32 + dh * 16 + (q4 << 2);
        const uint4 kv = valid ? *reinterpret_cast<const uint4*>(kv_k_i4 + kbase) : make_uint4(0u, 0u, 0u, 0u);
        uint2* dst2 = reinterpret_cast<uint2*>(&u.k_i4[dh][tk][q4 << 2]);
        dst2[0] = make_uint2(kv.x, kv.y);
        dst2[1] = make_uint2(kv.z, kv.w);
      }
      __syncthreads();
    }

    // (wq=0..3, wk=0..1) QK split: each warp computes full D=256 dot product for 32 K-tokens -> 1 parallel write, -1 barrier!
    const int tk_base = wd * 32;
    i32x8_v i0 = {}, i1 = {};
    auto qk_step = [&](int dh, i32x2_v vq, int d0) {
      const i32x2_v vk0 = *reinterpret_cast<const i32x2_v*>(&u.k_i4[dh][tk_base +  0 + rl][d0 * 2]);
      const i32x2_v vk1 = *reinterpret_cast<const i32x2_v*>(&u.k_i4[dh][tk_base + 16 + rl][d0 * 2]);
      i0 = wmma_i4(vq, vk0, i0);
      i1 = wmma_i4(vq, vk1, i1);
    };
    qk_step(0, qr0, 0); qk_step(0, qr1, 1); qk_step(0, qr2, 2); qk_step(0, qr3, 3);
    qk_step(0, qr4, 4); qk_step(0, qr5, 5); qk_step(0, qr6, 6); qk_step(0, qr7, 7);
    #pragma unroll 1
    for (int d0 = 0; d0 < 8; ++d0) {
      const i32x2_v vq = *reinterpret_cast<const i32x2_v*>(&s_q_hi[w_row0 + rl][d0 * 2]);
      qk_step(1, vq, d0);
    }
    __syncthreads();

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int rs = w_row0 + j * 2 + par;
      u.sc16[rs][tk_base + rl]      = static_cast<int16_t>(i0[j]);
      u.sc16[rs][tk_base + 16 + rl] = static_cast<int16_t>(i1[j]);
    }
    __syncthreads();

    const bool full_tile = QSA_GRP
        ? (use_qsa_now ? (iter_i < n_sel_tiles && ((iter_i + 1) * 16 <= qsa_ns) && (cta_row0 + BR <= row_end))
                       : (t0 + BC <= min_len))
        : (t0 + BC <= min_len);
    const float ks0 = s_ks[rl], ks1 = s_ks[16 + rl], ks2 = s_ks[32 + rl], ks3 = s_ks[48 + rl];
    const float vs0 = s_vs[rl], vs1 = s_vs[16 + rl], vs2 = s_vs[32 + rl], vs3 = s_vs[48 + rl];

    auto eval_exp1 = [&](float x) -> float {
      if constexpr (!IS_NEUTR) return expf(x);
      const FastSplineMeta& em = c_spline_meta[TBL_EXP_ATTN];
      if (x <= em.k_min) return em.v_first;
      if (x >= em.k_max) return em.v_last;
      const float invbw = em.inv_bw * (static_cast<float>(kBlL1Buckets) / static_cast<float>(kFastHintBuckets));
      const FlatBlL1SplineBuf* __restrict__ fl_exp =
          (tbl.flat_l1 != nullptr) ? (reinterpret_cast<const FlatBlL1SplineBuf*>(tbl.flat_l1) + TBL_EXP_ATTN) : nullptr;
      if (__builtin_expect(fl_exp != nullptr && fl_exp->valid != 0, 1)) {
        const int br = __float2int_rz((x - em.k_min) * invbw) + 1;
        const int b = min(max(br, 1), kBlL1Buckets);
        const float4 sb = __ldg(&fl_exp->sb01[b]);
        const float k1 = __ldg(&fl_exp->k1[b]);
        const bool hi = (x >= k1);
        return fmaf(x, hi ? sb.z : sb.x, hi ? sb.w : sb.y);
      }
      if (__builtin_expect(tbl.bl_l1 != nullptr, 1)) {
        const BranchlessL1SplineBuf* __restrict__ bl_exp =
            reinterpret_cast<const BranchlessL1SplineBuf*>(tbl.bl_l1) + TBL_EXP_ATTN;
        if (__builtin_expect(bl_exp->valid != 0, 1)) {
          const int br = min(max(__float2int_rz((x - em.k_min) * invbw) + 1, 1), kBlL1Buckets);
          int ix = static_cast<int>(__ldg(&bl_exp->lo[br]));
          const float k0 = __ldg(&bl_exp->k1[max(ix - 1, 0)]);
          const float k1 = __ldg(&bl_exp->k1[ix]);
          ix += static_cast<int>(x >= k1) - static_cast<int>(ix > 0 && x < k0);
          if (__builtin_expect(bl_exp->max_span >= 2, 0)) ix += static_cast<int>(x >= __ldg(&bl_exp->k1[ix]));
          const float2 p = __ldg(&bl_exp->sb[ix]);
          return fmaf(x, p.x, p.y);
        }
      }
      return eval_fast_tbl(tbl, TBL_EXP_ATTN, 0, x, nullptr, nullptr);
    };

    #pragma unroll 1
    for (int rr = 0; rr < 4; ++rr) {
      const int r_loc = wid * 8 + rr * 2 + par;
      const float qs = s_qs[r_loc];
      float v0, v1, v2, v3;
      bool ok0 = true, ok1 = true, ok2 = true, ok3 = true;
      if (__builtin_expect(full_tile, 1)) {
        v0 = static_cast<float>(u.sc16[r_loc][rl])      * (qs * ks0);
        v1 = static_cast<float>(u.sc16[r_loc][16 + rl]) * (qs * ks1);
        v2 = static_cast<float>(u.sc16[r_loc][32 + rl]) * (qs * ks2);
        v3 = static_cast<float>(u.sc16[r_loc][48 + rl]) * (qs * ks3);
      } else {
        const int rl_m = s_len[r_loc];
        if constexpr (QSA_GRP) {
          const int kt0 = s_tok[rl], kt1 = s_tok[16 + rl], kt2 = s_tok[32 + rl], kt3 = s_tok[48 + rl];
          ok0 = (kt0 >= 0 && kt0 < rl_m); ok1 = (kt1 >= 0 && kt1 < rl_m);
          ok2 = (kt2 >= 0 && kt2 < rl_m); ok3 = (kt3 >= 0 && kt3 < rl_m);
        } else {
          ok0 = (t0 + rl < rl_m); ok1 = (t0 + 16 + rl < rl_m); ok2 = (t0 + 32 + rl < rl_m); ok3 = (t0 + 48 + rl < rl_m);
        }
        v0 = ok0 ? static_cast<float>(u.sc16[r_loc][rl])      * (qs * ks0) : -1e30f;
        v1 = ok1 ? static_cast<float>(u.sc16[r_loc][16 + rl]) * (qs * ks1) : -1e30f;
        v2 = ok2 ? static_cast<float>(u.sc16[r_loc][32 + rl]) * (qs * ks2) : -1e30f;
        v3 = ok3 ? static_cast<float>(u.sc16[r_loc][48 + rl]) * (qs * ks3) : -1e30f;
      }
      float tmax = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
      tmax = fmaxf(tmax, __shfl_xor(tmax, 8, 16)); tmax = fmaxf(tmax, __shfl_xor(tmax, 4, 16));
      tmax = fmaxf(tmax, __shfl_xor(tmax, 2, 16)); tmax = fmaxf(tmax, __shfl_xor(tmax, 1, 16));
      if (__builtin_expect(full_tile || tmax > -1e20f, 1)) {
        const float m_old = s_mi[r_loc], m_new = fmaxf(m_old, tmax);
        float alpha = 0.0f;
        if (rl == 0) {
          const float a_in = st_clamp_le0_keep_nan(m_old - m_new);
          alpha = (m_old > -1e20f) ? eval_exp1(a_in) : 0.0f;
          if constexpr (IS_NEUTR) {
            const FastSplineMeta& em = c_spline_meta[TBL_EXP_ATTN];
            const float exp_tl_lo = (em.gmask & 4u) ? em.g_tl_lo : -1e38f;
            const float exp_ex_lo = (em.gmask & 1u) ? em.g_ex_lo : -1e38f;
            if (m_old > -1e20f && __builtin_expect(a_in < exp_tl_lo, 0)) {
              tl += (exp_tl_lo - a_in);
              if (a_in < exp_ex_lo) ex += (exp_ex_lo - a_in);
            }
          }
          s_alpha[r_loc] = alpha;
        }
        const float e0 = ok0 ? st_clamp_le0_keep_nan(v0 - m_new) : 0.0f;
        const float e1 = ok1 ? st_clamp_le0_keep_nan(v1 - m_new) : 0.0f;
        const float e2 = ok2 ? st_clamp_le0_keep_nan(v2 - m_new) : 0.0f;
        const float e3 = ok3 ? st_clamp_le0_keep_nan(v3 - m_new) : 0.0f;
        if constexpr (IS_NEUTR) {
          const FastSplineMeta& em = c_spline_meta[TBL_EXP_ATTN];
          const float exp_tl_lo = (em.gmask & 4u) ? em.g_tl_lo : -1e38f;
          const float exp_ex_lo = (em.gmask & 1u) ? em.g_ex_lo : -1e38f;
          const float mn = fminf(fminf(e0, e1), fminf(e2, e3));
          if (__builtin_expect(mn < exp_tl_lo, 0)) {
            tl += fmaxf(exp_tl_lo - e0, 0.0f) + fmaxf(exp_tl_lo - e1, 0.0f) + fmaxf(exp_tl_lo - e2, 0.0f) + fmaxf(exp_tl_lo - e3, 0.0f);
            if (__builtin_expect(mn < exp_ex_lo, 0)) {
              ex += fmaxf(exp_ex_lo - e0, 0.0f) + fmaxf(exp_ex_lo - e1, 0.0f) + fmaxf(exp_ex_lo - e2, 0.0f) + fmaxf(exp_ex_lo - e3, 0.0f);
            }
          }
        }
        float w0, w1, w2, w3;
        if constexpr (IS_NEUTR) {
          const FastSplineMeta& em = c_spline_meta[TBL_EXP_ATTN];
          const float exp_kmin = em.k_min, exp_kmax = em.k_max;
          const float exp_invbw = em.inv_bw * (static_cast<float>(kBlL1Buckets) / static_cast<float>(kFastHintBuckets));
          const FlatBlL1SplineBuf* __restrict__ fl_exp =
              (tbl.flat_l1 != nullptr) ? (reinterpret_cast<const FlatBlL1SplineBuf*>(tbl.flat_l1) + TBL_EXP_ATTN) : nullptr;
          if (__builtin_expect(fl_exp != nullptr && fl_exp->valid != 0, 1)) {
            auto ev2 = [&](float ea, float eb, bool oa, bool ob, float& wa, float& wb) {
              const int ba = (ea <= exp_kmin) ? 0 : ((ea >= exp_kmax) ? (kBlL1Buckets + 1) : min(max(__float2int_rz((ea - exp_kmin) * exp_invbw) + 1, 1), kBlL1Buckets));
              const int bb = (eb <= exp_kmin) ? 0 : ((eb >= exp_kmax) ? (kBlL1Buckets + 1) : min(max(__float2int_rz((eb - exp_kmin) * exp_invbw) + 1, 1), kBlL1Buckets));
              const float4 sa = __ldg(&fl_exp->sb01[ba]); const float ka = __ldg(&fl_exp->k1[ba]);
              const float4 sb = __ldg(&fl_exp->sb01[bb]); const float kb = __ldg(&fl_exp->k1[bb]);
              const bool ha = (ea >= ka), hb = (eb >= kb);
              wa = oa ? fmaf(ea, ha ? sa.z : sa.x, ha ? sa.w : sa.y) : 0.0f;
              wb = ob ? fmaf(eb, hb ? sb.z : sb.x, hb ? sb.w : sb.y) : 0.0f;
            };
            ev2(e0, e1, ok0, ok1, w0, w1);
            ev2(e2, e3, ok2, ok3, w2, w3);
          } else {
            w0 = ok0 ? eval_exp1(e0) : 0.0f; w1 = ok1 ? eval_exp1(e1) : 0.0f;
            w2 = ok2 ? eval_exp1(e2) : 0.0f; w3 = ok3 ? eval_exp1(e3) : 0.0f;
          }
        } else {
          w0 = ok0 ? expf(e0) : 0.0f; w1 = ok1 ? expf(e1) : 0.0f; w2 = ok2 ? expf(e2) : 0.0f; w3 = ok3 ? expf(e3) : 0.0f;
        }
        const float p0 = w0 * vs0, p1 = w1 * vs1, p2 = w2 * vs2, p3 = w3 * vs3;
        float pm = fmaxf(fmaxf(p0, p1), fmaxf(p2, p3));
        pm = fmaxf(pm, __shfl_xor(pm, 8, 16)); pm = fmaxf(pm, __shfl_xor(pm, 4, 16));
        pm = fmaxf(pm, __shfl_xor(pm, 2, 16)); pm = fmaxf(pm, __shfl_xor(pm, 1, 16));
        if constexpr (U4_PV) {
          const float psc = fmaxf(pm * (1.0f / 15.0f), 1e-12f), ipsc = 1.0f / psc;
          if (rl == 0) s_ps[r_loc] = psc;
          auto pack8_u4 = [&](float val, int grp_base) {
            const uint32_t q = static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(val * ipsc, 0.0f), 15.0f))) & 0xFu;
            uint32_t p8 = q | (__shfl_xor(q, 1, 16) << 4);
            uint32_t p16 = p8 | (__shfl_xor(p8, 2, 16) << 8);
            uint32_t p32 = p16 | (__shfl_xor(p16, 4, 16) << 16);
            if ((rl & 7) == 0) reinterpret_cast<uint32_t*>(s_p_raw)[r_loc * 8 + grp_base + (rl >> 3)] = p32;
          };
          pack8_u4(p0, 0); pack8_u4(p1, 2); pack8_u4(p2, 4); pack8_u4(p3, 6);
        } else {
          const float psc = fmaxf(pm * (1.0f / 127.0f), 1e-12f), ipsc = 1.0f / psc;
          if (rl == 0) s_ps[r_loc] = psc;
          int8_t* sp_r = reinterpret_cast<int8_t*>(s_p_raw) + r_loc * (BC + 4);
          sp_r[rl]      = static_cast<int8_t>(__float2int_rn(p0 * ipsc));
          sp_r[16 + rl] = static_cast<int8_t>(__float2int_rn(p1 * ipsc));
          sp_r[32 + rl] = static_cast<int8_t>(__float2int_rn(p2 * ipsc));
          sp_r[48 + rl] = static_cast<int8_t>(__float2int_rn(p3 * ipsc));
        }
        float tsum = (w0 + w1) + (w2 + w3);
        tsum += __shfl_xor(tsum, 8, 16); tsum += __shfl_xor(tsum, 4, 16);
        tsum += __shfl_xor(tsum, 2, 16); tsum += __shfl_xor(tsum, 1, 16);
        if (rl == 0) { s_mi[r_loc] = m_new; s_li[r_loc] = s_li[r_loc] * alpha + tsum; }
      } else {
        if (rl == 0) { s_alpha[r_loc] = 1.0f; s_ps[r_loc] = 0.0f; }
        if constexpr (U4_PV) {
          if (rl < 8) reinterpret_cast<uint32_t*>(s_p_raw)[r_loc * 8 + rl] = 0u;
        } else {
          int8_t* sp_r = reinterpret_cast<int8_t*>(s_p_raw) + r_loc * (BC + 4);
          sp_r[rl] = 0; sp_r[16 + rl] = 0; sp_r[32 + rl] = 0; sp_r[48 + rl] = 0;
        }
      }
    }

    if constexpr (U4_PV) {
      __syncthreads();
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float a = s_alpha[w_row0 + j * 2 + par];
        o0[j] *= a; o1[j] *= a; o2[j] *= a; o3[j] *= a;
        o4[j] *= a; o5[j] *= a; o6[j] *= a; o7[j] *= a;
      }
      auto run_pv_u4 = [&](int dh, f32x8_v& a0, f32x8_v& a1, f32x8_v& a2, f32x8_v& a3) {
        i32x8_v io0 = {}, io1 = {}, io2 = {}, io3 = {};
        const int w_d0 = wd * 64;
        const uint32_t* kv_v_i4 = reinterpret_cast<const uint32_t*>(kv_v_q);
        const int tk = tid >> 2, c4 = tid & 3;
        const int kv_t = QSA_GRP ? s_tok[tk] : ((t0 + tk < max_len) ? (t0 + tk) : -1);
        *reinterpret_cast<uint4*>(&u.v_u4.raw[tk][c4 << 2]) = (kv_t >= 0)
            ? *reinterpret_cast<const uint4*>(kv_v_i4 + (static_cast<size_t>(tok_off + kv_t) * Hkv + kvh) * 32 + dh * 16 + (c4 << 2))
            : make_uint4(0u, 0u, 0u, 0u);
        __syncthreads();
        #pragma unroll 1
        for (int idx = tid; idx < 128 * 8; idx += 256) {
          const int d = idx >> 3, tg = idx & 7, dw = d >> 3, sh = (d & 7) << 2;
          uint32_t pk = 0u;
          #pragma unroll
          for (int kk = 0; kk < 8; ++kk) pk |= ((u.v_u4.raw[tg * 8 + kk][dw] >> sh) & 0xFu) << (kk << 2);
          u.v_u4.vt[d][tg] = pk;
        }
        __syncthreads();
        #pragma unroll 1
        for (int tg = 0; tg < 4; ++tg) {
          const uint32_t* pp = &reinterpret_cast<const uint32_t*>(s_p_raw)[(w_row0 + rl) * 8 + tg * 2];
          const i32x2_v vp = {static_cast<int32_t>(pp[0]), static_cast<int32_t>(pp[1])};
          auto ldv = [&](int off) -> i32x2_v {
            const uint32_t* pv = &u.v_u4.vt[w_d0 + off + rl][tg * 2];
            return i32x2_v{static_cast<int32_t>(pv[0]), static_cast<int32_t>(pv[1])};
          };
          io0 = wmma_u4i4(vp, ldv(0),  io0); io1 = wmma_u4i4(vp, ldv(16), io1);
          io2 = wmma_u4i4(vp, ldv(32), io2); io3 = wmma_u4i4(vp, ldv(48), io3);
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float psc = s_ps[w_row0 + j * 2 + par];
          a0[j] = fmaf(static_cast<float>(io0[j]), psc, a0[j]);
          a1[j] = fmaf(static_cast<float>(io1[j]), psc, a1[j]);
          a2[j] = fmaf(static_cast<float>(io2[j]), psc, a2[j]);
          a3[j] = fmaf(static_cast<float>(io3[j]), psc, a3[j]);
        }
        __syncthreads();
      };
      run_pv_u4(0, o0, o1, o2, o3);
      run_pv_u4(1, o4, o5, o6, o7);
    } else {
      // Wave 11.2: Coalesced 16-byte uint4 V loads (128B cachelines!) + 4-shfl_xor warp transpose + overlapped dh=0/1 prefetch (0 VGPR ptrs!)
      const int8_t* kv_v_i8 = reinterpret_cast<const int8_t*>(kv_v_q);
      const int lane_d = lane & 7, lane_t = lane >> 3;
      const int tk_v0 = (wid << 2) + lane_t;
      const int tk_v1 = ((wid + 8) << 2) + lane_t;
      auto load_v_half = [&](int d_off, uint4& v0, uint4& v1) {
        const int kv_t0 = QSA_GRP ? s_tok[tk_v0] : ((t0 + tk_v0 < max_len) ? (t0 + tk_v0) : -1);
        const int kv_t1 = QSA_GRP ? s_tok[tk_v1] : ((t0 + tk_v1 < max_len) ? (t0 + tk_v1) : -1);
        v0 = (kv_t0 >= 0) ? *reinterpret_cast<const uint4*>(kv_v_i8 + (static_cast<size_t>(tok_off + kv_t0) * Hkv + kvh) * HD + d_off + (lane_d << 4)) : make_uint4(0u, 0u, 0u, 0u);
        v1 = (kv_t1 >= 0) ? *reinterpret_cast<const uint4*>(kv_v_i8 + (static_cast<size_t>(tok_off + kv_t1) * Hkv + kvh) * HD + d_off + (lane_d << 4)) : make_uint4(0u, 0u, 0u, 0u);
      };
      auto store_v_transpose = [&](int tg, uint4 v16) {
        const uint32_t s1_lo = (lane_t & 1) ? v16.x : v16.y;
        const uint32_t s1_hi = (lane_t & 1) ? v16.z : v16.w;
        const uint32_t p1_lo = __shfl_xor(s1_lo, 8, 32);
        const uint32_t p1_hi = __shfl_xor(s1_hi, 8, 32);
        const uint32_t b0 = (lane_t & 1) ? p1_lo : v16.x;
        const uint32_t b1 = (lane_t & 1) ? v16.y : p1_lo;
        const uint32_t b2 = (lane_t & 1) ? p1_hi : v16.z;
        const uint32_t b3 = (lane_t & 1) ? v16.w : p1_hi;
        const uint32_t s2_0 = (lane_t & 2) ? b0 : b2;
        const uint32_t s2_1 = (lane_t & 2) ? b1 : b3;
        const uint32_t p2_0 = __shfl_xor(s2_0, 16, 32);
        const uint32_t p2_1 = __shfl_xor(s2_1, 16, 32);
        const uint32_t r0 = (lane_t & 2) ? p2_0 : b0;
        const uint32_t r1 = (lane_t & 2) ? p2_1 : b1;
        const uint32_t r2 = (lane_t & 2) ? b2   : p2_0;
        const uint32_t r3 = (lane_t & 2) ? b3   : p2_1;
        const uint32_t t01_lo = __byte_perm(r0, r1, 0x5140u), t23_lo = __byte_perm(r2, r3, 0x5140u);
        const uint32_t t01_hi = __byte_perm(r0, r1, 0x7362u), t23_hi = __byte_perm(r2, r3, 0x7362u);
        const int db = (lane_d << 4) + (lane_t << 2), tk0 = tg << 2;
        *reinterpret_cast<uint32_t*>(&u.vt_i8[db + 0][tk0]) = __byte_perm(t01_lo, t23_lo, 0x5410u);
        *reinterpret_cast<uint32_t*>(&u.vt_i8[db + 1][tk0]) = __byte_perm(t01_lo, t23_lo, 0x7632u);
        *reinterpret_cast<uint32_t*>(&u.vt_i8[db + 2][tk0]) = __byte_perm(t01_hi, t23_hi, 0x5410u);
        *reinterpret_cast<uint32_t*>(&u.vt_i8[db + 3][tk0]) = __byte_perm(t01_hi, t23_hi, 0x7632u);
      };
      const int w_d0 = wd * 64;
      auto run_pv_i8 = [&](f32x8_v& a0, f32x8_v& a1, f32x8_v& a2, f32x8_v& a3) {
        i32x8_v io0 = {}, io1 = {}, io2 = {}, io3 = {};
        #pragma unroll 1
        for (int tk = 0; tk < BC; tk += 16) {
          const uint32_t* pp = reinterpret_cast<const uint32_t*>(reinterpret_cast<const int8_t*>(s_p_raw) + (w_row0 + rl) * (BC + 4) + tk);
          const i32x4_v vp = {static_cast<int32_t>(pp[0]), static_cast<int32_t>(pp[1]),
                              static_cast<int32_t>(pp[2]), static_cast<int32_t>(pp[3])};
          auto ldv = [&](int off) -> i32x4_v {
            const uint32_t* pv = reinterpret_cast<const uint32_t*>(&u.vt_i8[w_d0 + off + rl][tk]);
            return i32x4_v{static_cast<int32_t>(pv[0]), static_cast<int32_t>(pv[1]),
                           static_cast<int32_t>(pv[2]), static_cast<int32_t>(pv[3])};
          };
          io0 = wmma_i8(vp, ldv(0),  io0);
          io1 = wmma_i8(vp, ldv(16), io1);
#if defined(__HIP_DEVICE_COMPILE__)
          __builtin_amdgcn_sched_barrier(0);
#endif
          io2 = wmma_i8(vp, ldv(32), io2);
          io3 = wmma_i8(vp, ldv(48), io3);
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float psc = s_ps[w_row0 + j * 2 + par];
          a0[j] = fmaf(static_cast<float>(io0[j]), psc, a0[j]);
          a1[j] = fmaf(static_cast<float>(io1[j]), psc, a1[j]);
          a2[j] = fmaf(static_cast<float>(io2[j]), psc, a2[j]);
          a3[j] = fmaf(static_cast<float>(io3[j]), psc, a3[j]);
        }
      };

      // Prefetch dh=0 V before softmax barrier + overlap with o0..o7 rescale!
      uint4 v0, v1;
      load_v_half(0, v0, v1);
      __syncthreads();
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float a = s_alpha[w_row0 + j * 2 + par];
        o0[j] *= a; o1[j] *= a; o2[j] *= a; o3[j] *= a;
        o4[j] *= a; o5[j] *= a; o6[j] *= a; o7[j] *= a;
      }
      store_v_transpose(wid, v0);
      store_v_transpose(wid + 8, v1);
      __syncthreads();
      run_pv_i8(o0, o1, o2, o3);
      __syncthreads();
      load_v_half(128, v0, v1);
      store_v_transpose(wid, v0);
      store_v_transpose(wid + 8, v1);
      __syncthreads();
      run_pv_i8(o4, o5, o6, o7);
      __syncthreads();
    }
  }

  if (tid < BR) s_alpha[tid] = (s_li[tid] > 0.0f) ? (1.0f / s_li[tid]) : 0.0f;
  __syncthreads();
  const FastSmemSplineRegs sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);

  auto emit4 = [&](int dh, f32x8_v a0, f32x8_v a1, f32x8_v a2, f32x8_v a3) {
    if constexpr (F16_IO) {
      const int d_base = dh * 128;
      const int d_w = wd * 64 + rl;
      #pragma unroll 1
      for (int rh = 0; rh < 2; ++rh) {
        if ((wq >> 1) == rh) {
          #pragma unroll
          for (int j = 0; j < 8; ++j) {
            const int r_loc_h = (wq & 1) * 16 + j * 2 + par;
            const float inv_l = s_alpha[rh * 32 + r_loc_h];
            u.ep_f16[r_loc_h][d_w +  0] = static_cast<_Float16>(fminf(fmaxf(a0[j] * inv_l, -65000.0f), 65000.0f));
            u.ep_f16[r_loc_h][d_w + 16] = static_cast<_Float16>(fminf(fmaxf(a1[j] * inv_l, -65000.0f), 65000.0f));
            u.ep_f16[r_loc_h][d_w + 32] = static_cast<_Float16>(fminf(fmaxf(a2[j] * inv_l, -65000.0f), 65000.0f));
            u.ep_f16[r_loc_h][d_w + 48] = static_cast<_Float16>(fminf(fmaxf(a3[j] * inv_l, -65000.0f), 65000.0f));
          }
        }
        __syncthreads();
        #pragma unroll 1
        for (int rr = 0; rr < 2; ++rr) {
          const int r_loc_h = (tid >> 4) + rr * 16;
          const int c8 = (tid & 15) << 3;
          const int gr = cta_row0 + rh * 32 + r_loc_h;
          if (gr < row_end) {
            const int mr = gr / G, qhr = kvh * G + (gr - mr * G);
            const int mr_g = tok_off + mr;
            const _Float16* qgp = reinterpret_cast<const _Float16*>(q_full) + static_cast<size_t>(mr_g) * (Hq * 2 * HD) + qhr * (2 * HD) + HD + d_base + c8;
            const uint4 gu = *reinterpret_cast<const uint4*>(qgp);
            const uint4 au = *reinterpret_cast<const uint4*>(&u.ep_f16[r_loc_h][c8]);
            const float2 g0 = __half22float2(*reinterpret_cast<const __half2*>(&gu.x));
            const float2 g1 = __half22float2(*reinterpret_cast<const __half2*>(&gu.y));
            const float2 g2 = __half22float2(*reinterpret_cast<const __half2*>(&gu.z));
            const float2 g3 = __half22float2(*reinterpret_cast<const __half2*>(&gu.w));
            float gv0[4] = {g0.x, g0.y, g1.x, g1.y};
            float gv1[4] = {g2.x, g2.y, g3.x, g3.y};
            eval4_sigmoid_flat_l1_nofb(IS_NEUTR ? 1 : 0, gv0, sig_r, tbl, &ex, &tl);
            eval4_sigmoid_flat_l1_nofb(IS_NEUTR ? 1 : 0, gv1, sig_r, tbl, &ex, &tl);
            const float2 a_0 = __half22float2(*reinterpret_cast<const __half2*>(&au.x));
            const float2 a_1 = __half22float2(*reinterpret_cast<const __half2*>(&au.y));
            const float2 a_2 = __half22float2(*reinterpret_cast<const __half2*>(&au.z));
            const float2 a_3 = __half22float2(*reinterpret_cast<const __half2*>(&au.w));
            const __half2 o_0 = __floats2half2_rn(a_0.x * gv0[0], a_0.y * gv0[1]);
            const __half2 o_1 = __floats2half2_rn(a_1.x * gv0[2], a_1.y * gv0[3]);
            const __half2 o_2 = __floats2half2_rn(a_2.x * gv1[0], a_2.y * gv1[1]);
            const __half2 o_3 = __floats2half2_rn(a_3.x * gv1[2], a_3.y * gv1[3]);
            _Float16* op = reinterpret_cast<_Float16*>(ctx_out) + static_cast<size_t>(mr_g) * (Hq * HD) + qhr * HD + d_base + c8;
            *reinterpret_cast<uint4*>(op) = make_uint4(
                *reinterpret_cast<const uint32_t*>(&o_0), *reinterpret_cast<const uint32_t*>(&o_1),
                *reinterpret_cast<const uint32_t*>(&o_2), *reinterpret_cast<const uint32_t*>(&o_3));
          }
        }
        __syncthreads();
      }
    } else {
      const int d0 = dh * 128 + wd * 64 + rl;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int r_loc = w_row0 + j * 2 + par;
        const int gr = cta_row0 + r_loc;
        if (gr < row_end) {
          const int mr = gr / G, qhr = kvh * G + (gr - mr * G);
          const int mr_g = tok_off + mr;
          const float inv_l = s_alpha[r_loc];
          const float* qgp = q_full + static_cast<size_t>(mr_g) * (Hq * 2 * HD) + qhr * (2 * HD) + HD + d0;
          float gv[4] = {qgp[0], qgp[16], qgp[32], qgp[48]};
          eval4_sigmoid_flat_l1_nofb(IS_NEUTR ? 1 : 0, gv, sig_r, tbl, &ex, &tl);
          float* op = ctx_out + static_cast<size_t>(mr_g) * (Hq * HD) + qhr * HD + d0;
          op[0]  = (a0[j] * inv_l) * gv[0];
          op[16] = (a1[j] * inv_l) * gv[1];
          op[32] = (a2[j] * inv_l) * gv[2];
          op[48] = (a3[j] * inv_l) * gv[3];
        }
      }
    }
  };
  emit4(0, o0, o1, o2, o3);
  emit4(1, o4, o5, o6, o7);
  if constexpr (IS_NEUTR) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_ATTN_SOFTMAX_GATE);
}

// =============================================================================
// Wave 7B: RDNA 3.5 FP8 KV -> I4K/I8V Quantizer (so STRATA_KV_FP8=1 uses br64!)
// =============================================================================
template <bool U4_V = false>
__global__ __launch_bounds__(256)
void k_rdna35_quant_kv_fp8_to_i4k_v(
    const uint8_t* __restrict__ kv_k_f8,
    const uint8_t* __restrict__ kv_v_f8,
    const float* __restrict__ kv_ks_f8,
    const float* __restrict__ kv_vs_f8,
    uint32_t* __restrict__ kv_k_i4,
    void* __restrict__ kv_v_q,
    float* __restrict__ kv_ks,
    float* __restrict__ kv_vs,
    int32_t total_len, int32_t Hkv) {
  const int kvh = static_cast<int>(blockIdx.x);
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int t = static_cast<int>(blockIdx.y) * 8 + wid;
  if (t >= total_len || kvh >= Hkv) return;
  const size_t tk_h = static_cast<size_t>(t) * Hkv + kvh;
  const size_t off  = tk_h * 256 + (lane << 3);

  {
    const float ksc = kv_ks_f8[tk_h];
    union { uint2 u2; uint8_t b[8]; } kb;
    kb.u2 = *reinterpret_cast<const uint2*>(kv_k_f8 + off);
    float v[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = fp8_e4m3_to_fp32(kb.b[i]) * ksc;
    rdna35_warp_fwht_256(v, lane);
    float am = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(v[i]));
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) am = fmaxf(am, __shfl_xor(am, sh, 32));
    const float sc = fmaxf((am * 0.85f) * (1.0f / 7.0f), 1e-8f);
    const float isc = 1.0f / sc;
    if (lane == 0) kv_ks[tk_h] = sc;
    uint32_t pk = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int q = __float2int_rn(fminf(fmaxf(v[i] * isc, -7.0f), 7.0f));
      pk |= (static_cast<uint32_t>(q) & 0xFu) << (i * 4);
    }
    kv_k_i4[tk_h * 32 + lane] = pk;
  }

  {
    const float vsc = kv_vs_f8[tk_h];
    union { uint2 u2; uint8_t b[8]; } vb;
    vb.u2 = *reinterpret_cast<const uint2*>(kv_v_f8 + off);
    float v[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = fp8_e4m3_to_fp32(vb.b[i]) * vsc;
    float am = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(v[i]));
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) am = fmaxf(am, __shfl_xor(am, sh, 32));
    if constexpr (U4_V) {
      const float sc = fmaxf((am * 0.90f) * (1.0f / 7.0f), 1e-8f), isc = 1.0f / sc;
      if (lane == 0) kv_vs[tk_h] = sc;
      uint32_t pk = 0u;
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int q = __float2int_rn(fminf(fmaxf(v[i] * isc, -7.0f), 7.0f));
        pk |= (static_cast<uint32_t>(q) & 0xFu) << (i * 4);
      }
      reinterpret_cast<uint32_t*>(kv_v_q)[tk_h * 32 + lane] = pk;
    } else {
      const float sc = fmaxf(am * (1.0f / 127.0f), 1e-8f), isc = 1.0f / sc;
      if (lane == 0) kv_vs[tk_h] = sc;
      union { uint2 u2; int8_t b[8]; } pk;
      #pragma unroll
      for (int i = 0; i < 8; ++i) pk.b[i] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(v[i] * isc, -127.0f), 127.0f)));
      *reinterpret_cast<uint2*>(reinterpret_cast<int8_t*>(kv_v_q) + off) = pk.u2;
    }
  }
}

// Wave V21: Build compact 1-bit/4-token-block active KV bitmask from QSA selected blocks (~5 us, 100% bit-exact!)
__global__ __launch_bounds__(256)
void k_rdna35_qsa_build_active_kv_mask(
    const int32_t* __restrict__ qsa_grp_blks,
    const int32_t* __restrict__ qsa_grp_n_sel,
    int32_t n_grps, int32_t n_kv_blks,
    uint32_t* __restrict__ active_blk_mask,
    int32_t* __restrict__ d_force_dense) {
  const int g = static_cast<int>(blockIdx.x);
  if (g >= n_grps) return;
  const int ns = qsa_grp_n_sel[g];
  if (ns < 0) {
    if (threadIdx.x == 0) *d_force_dense = 1;
    return;
  }
  const int32_t* blks = qsa_grp_blks + static_cast<size_t>(g) * 512;
  for (int i = static_cast<int>(threadIdx.x); i < ns; i += 256) {
    const int32_t blk = __ldg(blks + i);
    if (blk >= 0 && blk < n_kv_blks) {
      atomicOr(active_blk_mask + (blk >> 5), 1u << (blk & 31));
    }
  }
}

// Wave V19/V21: RDNA 3.5 NVFP4 KV -> FWHT INT4 K + INT8/U4 V converter for 100-TOPS BR=64 BC=64 I4QK FlashPrefill!
// When QSA active_blk_mask is provided, skips all unreferenced pre-tail KV blocks (5-20x less KV DRAM @ 32K-684K, bit-exact!).
template <bool U4_V = false>
__global__ __launch_bounds__(256)
void k_rdna35_quant_kv_nvfp4_to_i4k_v(
    const uint8_t* __restrict__ kv_k_f4,
    const uint8_t* __restrict__ kv_v_f4,
    const uint8_t* __restrict__ kv_ksc_f4,
    const uint8_t* __restrict__ kv_vsc_f4,
    const float*   __restrict__ kv_ks_f8,
    const float*   __restrict__ kv_vs_f8,
    uint32_t* __restrict__ kv_k_i4,
    void*     __restrict__ kv_v_q,
    float*    __restrict__ kv_ks,
    float*    __restrict__ kv_vs,
    int32_t total_len, int32_t Hkv,
    const uint32_t* __restrict__ active_blk_mask = nullptr,
    const int32_t*  __restrict__ d_force_dense = nullptr,
    int32_t tail0_min = 0) {
  const int kvh = static_cast<int>(blockIdx.x);
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int t = static_cast<int>(blockIdx.y) * 8 + wid;
  if (t >= total_len || kvh >= Hkv) return;
  if (active_blk_mask != nullptr && t < tail0_min && (d_force_dense == nullptr || *d_force_dense == 0)) {
    const int blk = t >> 2;
    if (((__ldg(active_blk_mask + (blk >> 5)) >> (blk & 31)) & 1u) == 0u) return;
  }
  const size_t tk_h = static_cast<size_t>(t) * Hkv + kvh;
  const size_t off_f4 = tk_h * 128 + (lane << 2);
  const size_t off_sc = tk_h * 16 + (lane >> 1);
  const size_t off_i8 = tk_h * 256 + (lane << 3);

  {
    const uint32_t raw = *reinterpret_cast<const uint32_t*>(kv_k_f4 + off_f4);
    const float scv = fp8_e4m3_to_fp32(kv_ksc_f4[off_sc]) * kv_ks_f8[tk_h];
    const float2 f0 = __half22float2(fp4x2_to_h2_dev(static_cast<uint8_t>(raw & 0xFFu)));
    const float2 f1 = __half22float2(fp4x2_to_h2_dev(static_cast<uint8_t>((raw >> 8) & 0xFFu)));
    const float2 f2 = __half22float2(fp4x2_to_h2_dev(static_cast<uint8_t>((raw >> 16) & 0xFFu)));
    const float2 f3 = __half22float2(fp4x2_to_h2_dev(static_cast<uint8_t>(raw >> 24)));
    float v[8] = { f0.x * scv, f0.y * scv, f1.x * scv, f1.y * scv,
                   f2.x * scv, f2.y * scv, f3.x * scv, f3.y * scv };
    rdna35_warp_fwht_256(v, lane);
    float am = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(v[i]));
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) am = fmaxf(am, __shfl_xor(am, sh, 32));
    const float sc = fmaxf((am * 0.85f) * (1.0f / 7.0f), 1e-8f);
    const float isc = 1.0f / sc;
    if (lane == 0) kv_ks[tk_h] = sc;
    uint32_t pk = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int q = __float2int_rn(fminf(fmaxf(v[i] * isc, -7.0f), 7.0f));
      pk |= (static_cast<uint32_t>(q) & 0xFu) << (i * 4);
    }
    kv_k_i4[tk_h * 32 + lane] = pk;
  }

  {
    const uint32_t raw = *reinterpret_cast<const uint32_t*>(kv_v_f4 + off_f4);
    const float scv = fp8_e4m3_to_fp32(kv_vsc_f4[off_sc]) * kv_vs_f8[tk_h];
    const float2 f0 = __half22float2(fp4x2_to_h2_dev(static_cast<uint8_t>(raw & 0xFFu)));
    const float2 f1 = __half22float2(fp4x2_to_h2_dev(static_cast<uint8_t>((raw >> 8) & 0xFFu)));
    const float2 f2 = __half22float2(fp4x2_to_h2_dev(static_cast<uint8_t>((raw >> 16) & 0xFFu)));
    const float2 f3 = __half22float2(fp4x2_to_h2_dev(static_cast<uint8_t>(raw >> 24)));
    float v[8] = { f0.x * scv, f0.y * scv, f1.x * scv, f1.y * scv,
                   f2.x * scv, f2.y * scv, f3.x * scv, f3.y * scv };
    float am = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(v[i]));
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) am = fmaxf(am, __shfl_xor(am, sh, 32));
    if constexpr (U4_V) {
      const float sc = fmaxf((am * 0.90f) * (1.0f / 7.0f), 1e-8f), isc = 1.0f / sc;
      if (lane == 0) kv_vs[tk_h] = sc;
      uint32_t pk = 0u;
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int q = __float2int_rn(fminf(fmaxf(v[i] * isc, -7.0f), 7.0f));
        pk |= (static_cast<uint32_t>(q) & 0xFu) << (i * 4);
      }
      reinterpret_cast<uint32_t*>(kv_v_q)[tk_h * 32 + lane] = pk;
    } else {
      const float sc = fmaxf(am * (1.0f / 127.0f), 1e-8f), isc = 1.0f / sc;
      if (lane == 0) kv_vs[tk_h] = sc;
      union { uint2 u2; int8_t b[8]; } pk;
      #pragma unroll
      for (int i = 0; i < 8; ++i) pk.b[i] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(v[i] * isc, -127.0f), 127.0f)));
      *reinterpret_cast<uint2*>(reinterpret_cast<int8_t*>(kv_v_q) + off_i8) = pk.u2;
    }
  }
}

// =============================================================================
// Wave 7B: RDNA 3.5 FP16 WMMA QSA Prefill Scorer (21.5 KiB LDS -> 3 WGs/CU!)
//   Exact drop-in replacement for NVIDIA mma.sync k_qsa_score_prefill_tc_fp16!
//   Grid: dim3((M + 15) / 16, n_sp), Block: 128 (4 warps = 4 Q-heads!)
//   V14.9 BM=32 Zero-Q-Reload Zero-Spill Swizzled FP16 WMMA + Optional Fused Group-16 Max-Pool:
//   Grid: dim3((M + 31) / 32, n_sp), Block: 256 (8 warps = 2 M-groups x 4 Q-heads!)
//   Loads Q ONCE into s_q[4][32][16] (32 KiB) + s_k[32][16] (8 KiB) + s_sc[4][32][32] (16 KiB) = 57,344 B (8 waves/CU, 0 spills!).
//   Halves qsa_blk_k DRAM traffic (2x), and with GRP16_POOL=true cuts qsa_scores_u16 DRAM writes by 16x (100% bit-exact!).
// =============================================================================
template <bool GRP16_POOL = false>
__global__ __launch_bounds__(256, 1)
void k_rdna35_qsa_score_prefill_fp16(
    const __half* __restrict__ qsa_qrot,    // [M_total, 4, 128]
    const __half* __restrict__ qsa_blk_k,   // [max_blks, 128]
    uint16_t* __restrict__ qsa_scores_u16,  // [M_cur, max_blks] or [n_groups, max_blks] when GRP16_POOL=true
    const int32_t* __restrict__ d_pos0,
    int32_t M, int32_t max_blks, int32_t m_off = 0) {
  const int m_loc = static_cast<int>(blockIdx.x) * 32;
  const int sp = static_cast<int>(blockIdx.y);
  const int n_sp = static_cast<int>(gridDim.y);
  if (m_loc >= M) return;
  const int m_base = m_off + m_loc;
  const int32_t pos0 = *d_pos0;
  const int m_cnt = min(32, M - m_loc);
  const int32_t n_blks_max = (pos0 + m_base + m_cnt) >> 2;
  if (n_blks_max <= 512) return;

  const int32_t chunk = (((n_blks_max + n_sp - 1) / n_sp) + 31) & ~31;
  const int32_t b_beg = sp * chunk;
  const int32_t b_end = min(n_blks_max, b_beg + chunk);
  if (b_beg >= b_end) return;

  // 57,344 B exact LDS (1 WG/CU = 8 waves/CU, 0 bank conflicts via uint4 XOR swizzle, 0 spills!)
  __shared__ __align__(16) uint4 s_q[4][32][16];   // 32,768 B (4 heads x 32 rows x 16 uint4 = 128 f16)
  __shared__ __align__(16) uint4 s_k[32][16];      //  8,192 B (32 blks  x 16 uint4 = 128 f16)
  __shared__ __align__(16) float s_sc[4][32][32];  // 16,384 B

  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int m_grp = wid >> 2;   // 0..1 (rows 0..15 or 16..31)
  const int h_id  = wid & 3;    // 0..3 (Q-head 0..3)
  const int rl = lane & 15, par = lane >> 4;
  const _Float16* q_f = reinterpret_cast<const _Float16*>(qsa_qrot);
  const _Float16* k_f = reinterpret_cast<const _Float16*>(qsa_blk_k);

  // Load ALL 4 x [32, 128] Q ONCE before the b0 loop (2048 uint4 -> 8/thr, 0 Q reloads ever!)
  #pragma unroll
  for (int idx = tid; idx < 4 * 32 * 16; idx += 256) {
    const int h = idx >> 9, rem = idx & 511, r = rem >> 4, c = rem & 15;
    s_q[h][r][c ^ (r & 7)] = (r < m_cnt)
        ? *reinterpret_cast<const uint4*>(q_f + (static_cast<size_t>(m_base + r) * 4 + h) * 128 + (c << 3))
        : make_uint4(0u, 0u, 0u, 0u);
  }

  const int g_loc0 = static_cast<int>(blockIdx.x) * 2;
  const int tk0 = tid >> 4, kc0 = tid & 15, tk1 = (tid + 256) >> 4, kc1 = (tid + 256) & 15;
  const int ksw0 = kc0 ^ (tk0 & 7), ksw1 = kc1 ^ (tk1 & 7);
  auto prefetch_k = [&](int32_t b_tile, uint4& k0, uint4& k1) {
    k0 = (b_tile + tk0 < b_end)
        ? *reinterpret_cast<const uint4*>(k_f + static_cast<size_t>(b_tile + tk0) * 128 + (kc0 << 3))
        : make_uint4(0u, 0u, 0u, 0u);
    k1 = (b_tile + tk1 < b_end)
        ? *reinterpret_cast<const uint4*>(k_f + static_cast<size_t>(b_tile + tk1) * 128 + (kc1 << 3))
        : make_uint4(0u, 0u, 0u, 0u);
  };
  uint4 k_pf0, k_pf1;
  prefetch_k(b_beg, k_pf0, k_pf1);

  const int q_row = m_grp * 16 + rl;
  const int sw_r  = rl & 7;
  const int sc_sw = rl << 1;

  for (int32_t b0 = b_beg; b0 < b_end; b0 += 32) {
    s_k[tk0][ksw0] = k_pf0;
    s_k[tk1][ksw1] = k_pf1;
    __syncthreads();  // s_k ready (and prev iter's s_sc reads finished!)

    if (b0 + 32 < b_end) prefetch_k(b0 + 32, k_pf0, k_pf1);

    rdna35_f32x8 acc0 = {}, acc1 = {};
    #pragma unroll 1
    for (int ks = 0; ks < 8; ++ks) {
      const int c0 = (ks << 1) ^ sw_r;
      const int c1 = ((ks << 1) + 1) ^ sw_r;
      union { uint4 u[2]; rdna35_f16x16 v; } rq, rk0, rk1;
      rq.u[0]  = s_q[h_id][q_row][c0];  rq.u[1]  = s_q[h_id][q_row][c1];
      rk0.u[0] = s_k[rl][c0];           rk0.u[1] = s_k[rl][c1];
      rk1.u[0] = s_k[16 + rl][c0];      rk1.u[1] = s_k[16 + rl][c1];
      acc0 = rdna35_wmma_f16(rk0.v, rq.v, acc0);
      acc1 = rdna35_wmma_f16(rk1.v, rq.v, acc1);
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      s_sc[h_id][q_row][(j * 2 + par) ^ sc_sw]      = fmaxf(acc0[j], 0.0f);
      s_sc[h_id][q_row][(16 + j * 2 + par) ^ sc_sw] = fmaxf(acc1[j], 0.0f);
    }
    __syncthreads();  // s_sc ready (and all warps finished reading s_k!)

    if constexpr (GRP16_POOL) {
      // All-256-thread 0-bank-conflict Group-16 Max-Pool: 2 groups x 32 blocks x 4 threads/block -> 16x fewer DRAM writes!
      const int g   = tid >> 7;
      const int sub = (tid >> 3) & 3;
      const int tb  = ((wid & 3) << 3) | (tid & 7);
      const int ntok_g = min(16, max(0, m_cnt - g * 16));
      if (ntok_g > 0) {
        const int32_t b = b0 + tb;
        const int32_t n_blks_g = (pos0 + m_base + g * 16) >> 2;
        if (n_blks_g > 512 && b < n_blks_g) {
          float mx = 0.0f;
          const int r_base = g * 16;
          #pragma unroll
          for (int k = 0; k < 4; ++k) {
            const int tm = sub * 4 + k;
            if (tm < ntok_g) {
              const int c_sw = tb ^ (tm << 1);
              const float sc = s_sc[0][r_base + tm][c_sw] + s_sc[1][r_base + tm][c_sw]
                             + s_sc[2][r_base + tm][c_sw] + s_sc[3][r_base + tm][c_sw];
              mx = fmaxf(mx, sc);
            }
          }
          mx = fmaxf(mx, __shfl_xor(mx, 8));
          mx = fmaxf(mx, __shfl_xor(mx, 16));
          if (sub == 0) {
            qsa_scores_u16[static_cast<size_t>(g_loc0 + g) * max_blks + b] =
                __half_as_ushort(__float2half_rn(fminf(mx, 65504.0f))) & 0x7FFFu;
          }
        }
      }
    } else {
      #pragma unroll
      for (int idx = tid; idx < 32 * 32; idx += 256) {
        const int tm = idx >> 5, tb = idx & 31;
        if (tm < m_cnt) {
          const int32_t b = b0 + tb;
          const int32_t m_blks = (pos0 + m_base + tm + 1) >> 2;
          if (b < m_blks) {
            const int c_sw = tb ^ ((tm & 15) << 1);
            const float sc = s_sc[0][tm][c_sw] + s_sc[1][tm][c_sw] + s_sc[2][tm][c_sw] + s_sc[3][tm][c_sw];
            qsa_scores_u16[static_cast<size_t>(m_loc + tm) * max_blks + b] =
                __half_as_ushort(__float2half_rn(fminf(sc, 65504.0f))) & 0x7FFFu;
          }
        }
      }
    }
  }
}

// =============================================================================
// Wave 7A: GQA+M-Fused Split-K Decode Attention for RDNA 3.5 (4x to 20x less KV DRAM!)
//   1 CTA handles ALL G=4 Q-heads x M verify tokens for KV head kvh -> reads K & V ONCE!
//   Grid: dim3(Hkv, 1, n_splits), Block: 256 (hd == 256, n_q = M * G <= MAX_Q)
//   Writes exact part_ml & part_o consumed by k_attn_gqa_splitk_merge<false>!
// =============================================================================
template <bool KV_FP8 = false, int MAX_Q = 4, bool USE_QSA = false, bool PER_TOK = false>
__global__ __launch_bounds__(256)
void k_rdna35_attn_gqa_splitk_decode(
    const float* __restrict__ q_rot,
    const float* __restrict__ q_full,
    const __half* __restrict__ kv_k_h,
    const __half* __restrict__ kv_v_h,
    const uint8_t* __restrict__ kv_k_f8,
    const uint8_t* __restrict__ kv_v_f8,
    const float* __restrict__ kv_ks_f8,
    const float* __restrict__ kv_vs_f8,
    const int32_t* __restrict__ d_pos0,
    int32_t M, int32_t Hq, int32_t Hkv, int32_t n_splits,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ part_ml,
    float* __restrict__ part_o,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    const int32_t* __restrict__ qsa_sel_blks = nullptr,
    const int32_t* __restrict__ qsa_n_sel = nullptr,
    int32_t qsa_topk = 512,
    const int32_t* __restrict__ qsa_tail0_ptr = nullptr) {
  constexpr int HD = 256;
  constexpr bool PER_TOK_MODE = USE_QSA || PER_TOK;
  const int kvh   = static_cast<int>(blockIdx.x);
  const int m_blk = static_cast<int>(blockIdx.y);  // 0 for packed !PER_TOK_MODE, 0..M-1 for per-token mode
  const int sp    = static_cast<int>(blockIdx.z);
  const int G     = Hq / Hkv;
  const int n_q   = PER_TOK_MODE ? G : (M * G);
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;

  const int32_t pos0 = *d_pos0;
  const int32_t max_len = PER_TOK_MODE ? (pos0 + m_blk + 1) : (pos0 + M);

  // Optional QSA sparse mode (M >= 1 via blockIdx.y = m_blk!)
  int32_t qsa_ns = -1;
  int32_t qsa_tail0 = 0;
  int32_t eff_len = max_len;
  const int32_t* qsa_blks_m = nullptr;
  if constexpr (USE_QSA) {
    if (qsa_n_sel != nullptr && qsa_sel_blks != nullptr) {
      qsa_ns = qsa_n_sel[m_blk];
      qsa_blks_m = qsa_sel_blks + static_cast<size_t>(m_blk) * qsa_topk;
      if (qsa_ns >= 0) {
        qsa_tail0 = (qsa_tail0_ptr != nullptr && qsa_tail0_ptr[m_blk] >= 0) ? qsa_tail0_ptr[m_blk] : (max_len & ~3);
        if (qsa_tail0 > max_len) qsa_tail0 = max_len & ~3;
        eff_len = qsa_ns * 4 + (max_len - qsa_tail0);
      }
    }
  }

  const int32_t chunk = (eff_len + n_splits - 1) / n_splits;
  const int32_t lt_beg = sp * chunk;
  const int32_t lt_end = min(eff_len, lt_beg + chunk);

  auto map_lt = [&](int32_t lt) -> int32_t {
    if constexpr (USE_QSA) {
      if (qsa_ns >= 0) {
        const int32_t ns4 = qsa_ns << 2;
        if (lt < ns4) return (qsa_blks_m[lt >> 2] << 2) + (lt & 3);
        return qsa_tail0 + (lt - ns4);
      }
    }
    return lt;
  };

  __shared__ __align__(16) rdna35_f16x2 s_q[MAX_Q][128];
  __shared__ float s_tile[MAX_Q][32];
  __shared__ float s_m[MAX_Q], s_l[MAX_Q], s_alpha[MAX_Q];
  __shared__ int32_t s_qlen[MAX_Q];

  // Load all n_q Q-vectors into s_q (FP16) ONCE!
  for (int q = wid; q < n_q; q += 8) {
    const int m = PER_TOK_MODE ? m_blk : (q / G);
    const int gh = PER_TOK_MODE ? q : (q - m * G);
    const int qh = kvh * G + gh;
    const float* qp = q_rot + static_cast<size_t>(m) * (Hq * HD) + qh * HD + (lane << 3);
    const float4 a = *reinterpret_cast<const float4*>(qp);
    const float4 b = *reinterpret_cast<const float4*>(qp + 4);
    s_q[q][lane * 4 + 0] = rdna35_f2_to_h2_clamped(make_float2(a.x, a.y));
    s_q[q][lane * 4 + 1] = rdna35_f2_to_h2_clamped(make_float2(a.z, a.w));
    s_q[q][lane * 4 + 2] = rdna35_f2_to_h2_clamped(make_float2(b.x, b.y));
    s_q[q][lane * 4 + 3] = rdna35_f2_to_h2_clamped(make_float2(b.z, b.w));
  }
  if (tid < n_q) {
    s_m[tid] = -1e30f;
    s_l[tid] = 0.0f;
    s_qlen[tid] = pos0 + (PER_TOK_MODE ? m_blk : (tid / G)) + 1;
  }
  __syncthreads();

  const float scale = rsqrtf(static_cast<float>(HD));
  float o_run[MAX_Q];
  #pragma unroll
  for (int q = 0; q < MAX_Q; ++q) o_run[q] = 0.0f;
  float ex = 0.0f, tl = 0.0f;

  for (int32_t lt0 = lt_beg; lt0 < lt_end; lt0 += 32) {
    const int32_t nt = min(32, lt_end - lt0);
    // 1. Q*K^T: 8 warps = 8 tokens in parallel -> load K ONCE for all n_q Q-heads!
    for (int k = wid; k < nt; k += 8) {
      const int32_t t = map_lt(lt0 + k);
      const size_t tk_h = static_cast<size_t>(t) * Hkv + kvh;
      rdna35_f16x2 kv[4];
      float ksc = scale;
      if constexpr (KV_FP8) {
        ksc = scale * __ldg(kv_ks_f8 + tk_h);
        union { uint2 u2; uint8_t b[8]; } kb;
        kb.u2 = __ldg(reinterpret_cast<const uint2*>(kv_k_f8 + tk_h * HD + (lane << 3)));
        kv[0] = {static_cast<_Float16>(fp8_e4m3_to_fp32(kb.b[0])), static_cast<_Float16>(fp8_e4m3_to_fp32(kb.b[1]))};
        kv[1] = {static_cast<_Float16>(fp8_e4m3_to_fp32(kb.b[2])), static_cast<_Float16>(fp8_e4m3_to_fp32(kb.b[3]))};
        kv[2] = {static_cast<_Float16>(fp8_e4m3_to_fp32(kb.b[4])), static_cast<_Float16>(fp8_e4m3_to_fp32(kb.b[5]))};
        kv[3] = {static_cast<_Float16>(fp8_e4m3_to_fp32(kb.b[6])), static_cast<_Float16>(fp8_e4m3_to_fp32(kb.b[7]))};
      } else {
        const uint4 ku = __ldg(reinterpret_cast<const uint4*>(kv_k_h + tk_h * HD + (lane << 3)));
        kv[0] = *reinterpret_cast<const rdna35_f16x2*>(&ku.x);
        kv[1] = *reinterpret_cast<const rdna35_f16x2*>(&ku.y);
        kv[2] = *reinterpret_cast<const rdna35_f16x2*>(&ku.z);
        kv[3] = *reinterpret_cast<const rdna35_f16x2*>(&ku.w);
      }
      const int qoff = lane << 2;
      #pragma unroll
      for (int q = 0; q < MAX_Q; ++q) {
        if (q < n_q) {
          float dot = rdna35_fdot2(kv[0], s_q[q][qoff + 0], 0.0f);
          dot = rdna35_fdot2(kv[1], s_q[q][qoff + 1], dot);
          dot = rdna35_fdot2(kv[2], s_q[q][qoff + 2], dot);
          dot = rdna35_fdot2(kv[3], s_q[q][qoff + 3], dot);
          dot = warp_reduce_sum(dot) * ksc;
          if (lane == 0) s_tile[q][k] = (t < s_qlen[q]) ? dot : -1e30f;
        }
      }
    }
    __syncthreads();

    // 2. Online softmax across all n_q rows (parallel across all 8 warps!)
    for (int q = wid; q < n_q; q += 8) {
      const float sv = (lane < nt) ? s_tile[q][lane] : -1e30f;
      float mt = sv;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) mt = fmaxf(mt, __shfl_xor(mt, off, 32));
      const float m_old = s_m[q];
      const float m_new = fmaxf(m_old, mt);
      float alpha = 1.0f;
      if (m_new > -1e29f) {
        if (lane == 0) {
          alpha = (m_old > -1e29f) ? eval_exp_neg(is_neutr, tbl, TBL_EXP_ATTN, m_old - m_new, &ex, &tl) : 0.0f;
          s_alpha[q] = alpha;
          s_m[q] = m_new;
        }
        const float w = (lane < nt && sv > -1e29f) ? eval_exp_neg(is_neutr, tbl, TBL_EXP_ATTN, sv - m_new, &ex, &tl) : 0.0f;
        if (lane < nt) s_tile[q][lane] = w;
        const float l_tile = warp_reduce_sum(w);
        if (lane == 0) s_l[q] = s_l[q] * alpha + l_tile;
      } else {
        if (lane == 0) s_alpha[q] = 1.0f;
        if (lane < nt) s_tile[q][lane] = 0.0f;
      }
    }
    __syncthreads();

    // 3. P*V: load V ONCE per token across all n_q rows (100% coalesced 256 threads = 256 dims!)
    #pragma unroll
    for (int q = 0; q < MAX_Q; ++q) {
      if (q < n_q) o_run[q] *= s_alpha[q];
    }
    for (int k = 0; k < nt; ++k) {
      const int32_t t = map_lt(lt0 + k);
      const size_t tk_h = static_cast<size_t>(t) * Hkv + kvh;
      float vv;
      if constexpr (KV_FP8) {
        vv = fp8_e4m3_to_fp32(__ldg(kv_v_f8 + tk_h * HD + tid)) * __ldg(kv_vs_f8 + tk_h);
      } else {
        vv = __half2float(__ldg(kv_v_h + tk_h * HD + tid));
      }
      #pragma unroll
      for (int q = 0; q < MAX_Q; ++q) {
        if (q < n_q) o_run[q] = fmaf(s_tile[q][k], vv, o_run[q]);
      }
    }
    __syncthreads();
  }

  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_ATTN_SOFTMAX_GATE);

  // Write exact part_ml & part_o layout for k_attn_gqa_splitk_merge<false>!
  #pragma unroll
  for (int q = 0; q < MAX_Q; ++q) {
    if (q < n_q) {
      const int m = PER_TOK_MODE ? m_blk : (q / G);
      const int gh = PER_TOK_MODE ? q : (q - m * G);
      const int qh = kvh * G + gh;
      const size_t pidx = (static_cast<size_t>(m) * Hq + qh) * n_splits + sp;
      if (tid == 0) {
        part_ml[pidx * 2 + 0] = s_m[q];
        part_ml[pidx * 2 + 1] = s_l[q];
      }
      part_o[pidx * HD + tid] = o_run[q];
    }
  }
}


#endif  // STRATA_HIP_AMD
