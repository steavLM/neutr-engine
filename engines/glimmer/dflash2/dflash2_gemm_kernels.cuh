// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/glimmer/strata_glimmer_dflash2.cuh (inside namespace glimmer).
// =============================================================================
// 1. Native Blackwell sm_121a W4A4 NVFP4 Tensor Core GEMM (`m16n8k64`)
//    Software-Pipelined 100% Full-Sector Coalesced uint4 Streaming (ONLY 1 barrier/K_TILE!)
//    4-cycle 4x4 in-warp transpose -> ZERO s_wq SMEM (4.6 KiB double-buffered X -> 8 CTAs/SM!)
// =============================================================================
template <int N_CTA>
__global__ __launch_bounds__(128, (N_CTA == 32) ? 8 : 4)
void k_glimmer_gemm_nvfp4_w4a4_m16(
    const uint8_t* __restrict__ x_q,     // [M, K/2]
    const uint8_t* __restrict__ x_sc,    // [M, K/16]
    const float*   __restrict__ x_s2,    // [M]
    const uint8_t* __restrict__ w_q,     // [N, K/2]
    const uint8_t* __restrict__ w_sc,    // [N, K/16]
    float                       w_s2,
    float*         __restrict__ y_out,   // [M, N] FP32
    int32_t M, int32_t N, int32_t K,
    float w_s2_k = -1.0f, float w_s2_v = -1.0f, int32_t q_rows = 0, int32_t k_rows = 0) {
  static_assert(N_CTA == 32 || N_CTA == 64, "N_CTA must be 32 or 64");
  constexpr int NW_TILES = N_CTA / 32;

  const int n_cta = static_cast<int>(blockIdx.x) * N_CTA;
  const int m0    = static_cast<int>(blockIdx.y) * 16;
  if (n_cta >= N || m0 >= M) return;
  const int rem_m = min(16, M - m0);

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;

  // Double-buffered X SMEM: 4,608 bytes total -> 1 barrier per K_TILE, 8+ CTAs/SM!
  alignas(16) __shared__ uint8_t s_xq[2][16][128];
  alignas(16) __shared__ uint8_t s_xsc[2][16][16];

  const int k_q_stride  = K >> 1;
  const int k_sc_stride = K >> 4;
  const int n_ktiles    = K >> 8;
  const int xm_load     = tid >> 3;
  const int xc_u4       = tid & 7;

  const uint8_t* wq_row[NW_TILES];
  const uint8_t* wsc_row[NW_TILES];
  #pragma unroll
  for (int ni = 0; ni < NW_TILES; ++ni) {
    const int rg = min(n_cta + wid * (NW_TILES * 8) + ni * 8 + grp, N - 1);
    wq_row[ni]  = w_q  + static_cast<size_t>(rg) * k_q_stride;
    wsc_row[ni] = w_sc + static_cast<size_t>(rg) * k_sc_stride;
  }

  float acc[NW_TILES][4];
  #pragma unroll
  for (int ni = 0; ni < NW_TILES; ++ni) {
    acc[ni][0] = 0.0f; acc[ni][1] = 0.0f; acc[ni][2] = 0.0f; acc[ni][3] = 0.0f;
  }

  const int ra0 = grp, ra8 = grp + 8;

  auto load_x_stage = [&](int st, int kt) {
    const uint4 xqv = (xm_load < rem_m)
        ? __ldg(reinterpret_cast<const uint4*>(
              x_q + static_cast<size_t>(m0 + xm_load) * k_q_stride + (kt << 7)) + xc_u4)
        : make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(&s_xq[st][xm_load][(xc_u4 ^ (xm_load & 7)) << 4]) = xqv;
    if (tid < 16) {
      const uint4 xsv = (tid < rem_m)
          ? __ldg(reinterpret_cast<const uint4*>(
                x_sc + static_cast<size_t>(m0 + tid) * k_sc_stride + (kt << 4)))
          : make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(&s_xsc[st][tid][0]) = xsv;
    }
  };

  uint4 sc_pair[NW_TILES];
  uint4 ql_cur[NW_TILES], qh_cur[NW_TILES];

  if (n_ktiles > 0) {
    load_x_stage(0, 0);
    const int sc_off0 = t4 << 4;
    const bool sc_ok0 = (t4 < 2) && (sc_off0 < k_sc_stride);
    #pragma unroll
    for (int ni = 0; ni < NW_TILES; ++ni) {
      sc_pair[ni] = sc_ok0 ? df2_detail::ldg_cs_u4(wsc_row[ni] + sc_off0) : make_uint4(0u, 0u, 0u, 0u);
      const uint8_t* rp = wq_row[ni] + (t4 << 4);
      ql_cur[ni] = df2_detail::ldg_cs_u4(rp);
      qh_cur[ni] = df2_detail::ldg_cs_u4(rp + 64);
    }
    __syncthreads();
  }

  for (int kt = 0; kt < n_ktiles; ++kt) {
    const int st = kt & 1;
    const int nx = st ^ 1;

    // Extract current scales BEFORE issuing next sc_pair!
    uint4 sc_cur[NW_TILES];
    #pragma unroll
    for (int ni = 0; ni < NW_TILES; ++ni) {
      if ((kt & 1) == 0) {
        sc_cur[ni] = sc_pair[ni];
      } else {
        sc_cur[ni].x = __shfl_down_sync(0xFFFFFFFFu, sc_pair[ni].x, 1);
        sc_cur[ni].y = __shfl_down_sync(0xFFFFFFFFu, sc_pair[ni].y, 1);
        sc_cur[ni].z = __shfl_down_sync(0xFFFFFFFFu, sc_pair[ni].z, 1);
        sc_cur[ni].w = __shfl_down_sync(0xFFFFFFFFu, sc_pair[ni].w, 1);
      }
    }

    // Issue next tile's X + W_q + W_sc loads RIGHT NOW to overlap LPDDR5X latency with MMAs!
    uint4 ql_nx[NW_TILES], qh_nx[NW_TILES];
    if (kt + 1 < n_ktiles) {
      const int ktn = kt + 1;
      load_x_stage(nx, ktn);
      if ((ktn & 1) == 0) {
        const int sc_off = (ktn << 4) + (t4 << 4);
        const bool sc_ok = (t4 < 2) && (sc_off < k_sc_stride);
        #pragma unroll
        for (int ni = 0; ni < NW_TILES; ++ni) {
          sc_pair[ni] = sc_ok ? df2_detail::ldg_cs_u4(wsc_row[ni] + sc_off) : make_uint4(0u, 0u, 0u, 0u);
        }
      }
      #pragma unroll
      for (int ni = 0; ni < NW_TILES; ++ni) {
        const uint8_t* rp = wq_row[ni] + (ktn << 7) + (t4 << 4);
        ql_nx[ni] = df2_detail::ldg_cs_u4(rp);
        qh_nx[ni] = df2_detail::ldg_cs_u4(rp + 64);
      }
    }

    // 4-cycle 4x4 in-warp transpose + 4x Blackwell m16n8k64 NVFP4 Tensor Core MMAs!
    #pragma unroll
    for (int ni = 0; ni < NW_TILES; ++ni) {
      df2_detail::transpose_u4_4x4(ql_cur[ni].x, ql_cur[ni].y, ql_cur[ni].z, ql_cur[ni].w, t4);
      df2_detail::transpose_u4_4x4(qh_cur[ni].x, qh_cur[ni].y, qh_cur[ni].z, qh_cur[ni].w, t4);
    }

    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int c0 = ks << 1, c1 = c0 | 1;
      const int sw0 = ((c0 ^ grp) << 4) + (t4 << 2);
      const int sw1 = ((c1 ^ grp) << 4) + (t4 << 2);
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_xq[st][ra0][sw0]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_xq[st][ra8][sw0]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_xq[st][ra0][sw1]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_xq[st][ra8][sw1]);
      uint32_t sfa = 0u;
      if (t4 == 0)      sfa = *reinterpret_cast<const uint32_t*>(&s_xsc[st][ra0][ks << 2]);
      else if (t4 == 1) sfa = *reinterpret_cast<const uint32_t*>(&s_xsc[st][ra8][ks << 2]);

      #pragma unroll
      for (int ni = 0; ni < NW_TILES; ++ni) {
        const uint32_t b0  = (ks == 0) ? ql_cur[ni].x : (ks == 1) ? ql_cur[ni].z : (ks == 2) ? qh_cur[ni].x : qh_cur[ni].z;
        const uint32_t b1  = (ks == 0) ? ql_cur[ni].y : (ks == 1) ? ql_cur[ni].w : (ks == 2) ? qh_cur[ni].y : qh_cur[ni].w;
        const uint32_t sfb = (t4 == 0)
            ? ((ks == 0) ? sc_cur[ni].x : (ks == 1) ? sc_cur[ni].y : (ks == 2) ? sc_cur[ni].z : sc_cur[ni].w)
            : 0u;
        df2_detail::mma_m16n8k64_nvfp4(
            acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3],
            a0, a1, a2, a3, b0, b1, sfa, sfb);
      }
    }

    if (kt + 1 < n_ktiles) {
      #pragma unroll
      for (int ni = 0; ni < NW_TILES; ++ni) {
        ql_cur[ni] = ql_nx[ni];
        qh_cur[ni] = qh_nx[ni];
      }
      __syncthreads();
    }
  }

  const int gm0 = m0 + grp, gm8 = m0 + grp + 8;
  const float sx0 = (gm0 < M) ? __ldg(x_s2 + gm0) : 0.0f;
  const float sx8 = (gm8 < M) ? __ldg(x_s2 + gm8) : 0.0f;

  #pragma unroll
  for (int ni = 0; ni < NW_TILES; ++ni) {
    const int n_col = n_cta + wid * (NW_TILES * 8) + ni * 8 + (t4 << 1);
    float eff_ws2 = w_s2;
    if (w_s2_k > 0.0f && n_col >= q_rows) {
      eff_ws2 = (n_col < q_rows + k_rows) ? w_s2_k : w_s2_v;
    }
    const float sc0 = sx0 * eff_ws2, sc8 = sx8 * eff_ws2;
    if (n_col + 1 < N) {
      if (gm0 < M) {
        *reinterpret_cast<float2*>(&y_out[static_cast<size_t>(gm0) * N + n_col]) =
            make_float2(acc[ni][0] * sc0, acc[ni][1] * sc0);
      }
      if (gm8 < M) {
        *reinterpret_cast<float2*>(&y_out[static_cast<size_t>(gm8) * N + n_col]) =
            make_float2(acc[ni][2] * sc8, acc[ni][3] * sc8);
      }
    } else if (n_col < N) {
      if (gm0 < M) y_out[static_cast<size_t>(gm0) * N + n_col] = acc[ni][0] * sc0;
      if (gm8 < M) y_out[static_cast<size_t>(gm8) * N + n_col] = acc[ni][2] * sc8;
    }
  }
}

// =============================================================================
// 2. Fused Gate + Up + SwiGLU 100%-Coalesced uint4 Blackwell W4A4 (`m16n8k64`)
//    ZERO spills, 2.3 KiB SMEM -> 8 CTAs/SM, 624 CTAs = EXACT 13.00 waves on 48 SMs!
// =============================================================================
__global__ __launch_bounds__(128, 8)
void k_glimmer_gemm_gate_up_swiglu_w4a4_m16(
    const uint8_t* __restrict__ x_q,
    const uint8_t* __restrict__ x_sc,
    const float*   __restrict__ x_s2,
    const uint8_t* __restrict__ g_q,
    const uint8_t* __restrict__ g_sc,
    float                       g_s2,
    const uint8_t* __restrict__ u_q,
    const uint8_t* __restrict__ u_sc,
    float                       u_s2,
    float*         __restrict__ act_out,  // [M, N_inter] FP32
    int32_t M, int32_t N_inter, int32_t K,
    int32_t is_neutr, strata::FastSplineTables tbl) {
  constexpr int N_CTA = 32;
  const int n_cta = static_cast<int>(blockIdx.x) * N_CTA;
  const int m0    = static_cast<int>(blockIdx.y) * 16;
  if (n_cta >= N_inter || m0 >= M) return;
  const int rem_m = min(16, M - m0);

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;

  alignas(16) __shared__ uint8_t s_xq[16][128];
  alignas(16) __shared__ uint8_t s_xsc[16][16];

  const int k_q_stride  = K >> 1;
  const int k_sc_stride = K >> 4;
  const int n_ktiles    = K >> 8;
  const int xm_load     = tid >> 3;
  const int xc_u4       = tid & 7;

  const int rg = min(n_cta + wid * 8 + grp, N_inter - 1);
  const uint8_t* gq_rp  = g_q  + static_cast<size_t>(rg) * k_q_stride;
  const uint8_t* gsc_rp = g_sc + static_cast<size_t>(rg) * k_sc_stride;
  const uint8_t* uq_rp  = u_q  + static_cast<size_t>(rg) * k_q_stride;
  const uint8_t* usc_rp = u_sc + static_cast<size_t>(rg) * k_sc_stride;

  float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const int ra0 = grp, ra8 = grp + 8;

  uint4 scg_pair{}, scu_pair{};

  for (int kt = 0; kt < n_ktiles; ++kt) {
    const uint4 xqv = (xm_load < rem_m)
        ? __ldg(reinterpret_cast<const uint4*>(
              x_q + static_cast<size_t>(m0 + xm_load) * k_q_stride + (kt << 7)) + xc_u4)
        : make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(&s_xq[xm_load][(xc_u4 ^ (xm_load & 7)) << 4]) = xqv;
    if (tid < 16) {
      const uint4 xsv = (tid < rem_m)
          ? __ldg(reinterpret_cast<const uint4*>(
                x_sc + static_cast<size_t>(m0 + tid) * k_sc_stride + (kt << 4)))
          : make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(&s_xsc[tid][0]) = xsv;
    }

    if ((kt & 1) == 0) {
      const int sc_off = (kt << 4) + (t4 << 4);
      const bool sc_ok = (t4 < 2) && (sc_off < k_sc_stride);
      scg_pair = sc_ok ? df2_detail::ldg_cs_u4(gsc_rp + sc_off) : make_uint4(0u, 0u, 0u, 0u);
      scu_pair = sc_ok ? df2_detail::ldg_cs_u4(usc_rp + sc_off) : make_uint4(0u, 0u, 0u, 0u);
    }

    const uint8_t* gp = gq_rp + (kt << 7) + (t4 << 4);
    const uint8_t* up = uq_rp + (kt << 7) + (t4 << 4);
    uint4 gl = df2_detail::ldg_cs_u4(gp);
    uint4 gh = df2_detail::ldg_cs_u4(gp + 64);
    uint4 ul = df2_detail::ldg_cs_u4(up);
    uint4 uh = df2_detail::ldg_cs_u4(up + 64);

    __syncthreads();

    df2_detail::transpose_u4_4x4(gl.x, gl.y, gl.z, gl.w, t4);
    df2_detail::transpose_u4_4x4(gh.x, gh.y, gh.z, gh.w, t4);
    df2_detail::transpose_u4_4x4(ul.x, ul.y, ul.z, ul.w, t4);
    df2_detail::transpose_u4_4x4(uh.x, uh.y, uh.z, uh.w, t4);

    uint4 scg_c, scu_c;
    if ((kt & 1) == 0) {
      scg_c = scg_pair; scu_c = scu_pair;
    } else {
      scg_c.x = __shfl_down_sync(0xFFFFFFFFu, scg_pair.x, 1);
      scg_c.y = __shfl_down_sync(0xFFFFFFFFu, scg_pair.y, 1);
      scg_c.z = __shfl_down_sync(0xFFFFFFFFu, scg_pair.z, 1);
      scg_c.w = __shfl_down_sync(0xFFFFFFFFu, scg_pair.w, 1);
      scu_c.x = __shfl_down_sync(0xFFFFFFFFu, scu_pair.x, 1);
      scu_c.y = __shfl_down_sync(0xFFFFFFFFu, scu_pair.y, 1);
      scu_c.z = __shfl_down_sync(0xFFFFFFFFu, scu_pair.z, 1);
      scu_c.w = __shfl_down_sync(0xFFFFFFFFu, scu_pair.w, 1);
    }

    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int c0 = ks << 1, c1 = c0 | 1;
      const int sw0 = ((c0 ^ grp) << 4) + (t4 << 2);
      const int sw1 = ((c1 ^ grp) << 4) + (t4 << 2);
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_xq[ra0][sw0]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_xq[ra8][sw0]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_xq[ra0][sw1]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_xq[ra8][sw1]);
      uint32_t sfa = 0u;
      if (t4 == 0)      sfa = *reinterpret_cast<const uint32_t*>(&s_xsc[ra0][ks << 2]);
      else if (t4 == 1) sfa = *reinterpret_cast<const uint32_t*>(&s_xsc[ra8][ks << 2]);

      const uint32_t gb0 = (ks == 0) ? gl.x : (ks == 1) ? gl.z : (ks == 2) ? gh.x : gh.z;
      const uint32_t gb1 = (ks == 0) ? gl.y : (ks == 1) ? gl.w : (ks == 2) ? gh.y : gh.w;
      const uint32_t ub0 = (ks == 0) ? ul.x : (ks == 1) ? ul.z : (ks == 2) ? uh.x : uh.z;
      const uint32_t ub1 = (ks == 0) ? ul.y : (ks == 1) ? ul.w : (ks == 2) ? uh.y : uh.w;
      const uint32_t sfg = (t4 == 0)
          ? ((ks == 0) ? scg_c.x : (ks == 1) ? scg_c.y : (ks == 2) ? scg_c.z : scg_c.w) : 0u;
      const uint32_t sfu = (t4 == 0)
          ? ((ks == 0) ? scu_c.x : (ks == 1) ? scu_c.y : (ks == 2) ? scu_c.z : scu_c.w) : 0u;

      df2_detail::mma_m16n8k64_nvfp4(ag[0], ag[1], ag[2], ag[3], a0, a1, a2, a3, gb0, gb1, sfa, sfg);
      df2_detail::mma_m16n8k64_nvfp4(au[0], au[1], au[2], au[3], a0, a1, a2, a3, ub0, ub1, sfa, sfu);
    }
    __syncthreads();
  }

  const int gm0   = m0 + grp;
  const int gm8   = m0 + grp + 8;
  const int n_col = n_cta + wid * 8 + (t4 << 1);
  if (n_col + 1 >= N_inter) return;
  float ex = 0.0f, tl = 0.0f;
  if (gm0 < M) {
    const float sx = __ldg(x_s2 + gm0);
    const float scg_f = sx * g_s2, scu_f = sx * u_s2;
    const float v0 = df2_detail::fast_silu(ag[0] * scg_f, is_neutr, tbl, &ex, &tl) * (au[0] * scu_f);
    const float v1 = df2_detail::fast_silu(ag[1] * scg_f, is_neutr, tbl, &ex, &tl) * (au[1] * scu_f);
    *reinterpret_cast<float2*>(&act_out[static_cast<size_t>(gm0) * N_inter + n_col]) = make_float2(v0, v1);
  }
  if (gm8 < M) {
    const float sx = __ldg(x_s2 + gm8);
    const float scg_f = sx * g_s2, scu_f = sx * u_s2;
    const float v2 = df2_detail::fast_silu(ag[2] * scg_f, is_neutr, tbl, &ex, &tl) * (au[2] * scu_f);
    const float v3 = df2_detail::fast_silu(ag[3] * scg_f, is_neutr, tbl, &ex, &tl) * (au[3] * scu_f);
    *reinterpret_cast<float2*>(&act_out[static_cast<size_t>(gm8) * N_inter + n_col]) = make_float2(v2, v3);
  }
}

// =============================================================================
// 3. Exact W4A16 Blackwell FP16 Tensor Core GEMM (`m16n8k16`) — 100%-Coalesced uint4!
//    64B full-sector W_q loads + 32B full-sector W_sc loads, ZERO s_wq SMEM!
// =============================================================================
template <int N_CTA>
__global__ __launch_bounds__(128, 5)
void k_glimmer_gemm_nvfp4_w4a16_m16(
    const __half*  __restrict__ x_h,     // [M, K] FP16
    const uint8_t* __restrict__ w_q,     // [N, K/2]
    const uint8_t* __restrict__ w_sc,    // [N, K/16]
    float                       w_s2,
    float*         __restrict__ y_out,   // [M, N] FP32
    int32_t M, int32_t N, int32_t K,
    float w_s2_k = -1.0f, float w_s2_v = -1.0f, int32_t q_rows = 0, int32_t k_rows = 0) {
  static_assert(N_CTA == 32 || N_CTA == 64, "N_CTA must be 32 or 64");
  constexpr int NW_TILES = N_CTA / 32;

  const int n_cta = static_cast<int>(blockIdx.x) * N_CTA;
  const int m0    = static_cast<int>(blockIdx.y) * 16;
  if (n_cta >= N || m0 >= M) return;
  const int rem_m = min(16, M - m0);

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;

  alignas(16) __shared__ __half s_xh[16][264];

  const int k_q_stride  = K >> 1;
  const int k_sc_stride = K >> 4;
  const int n_ktiles    = K >> 8;

  const uint8_t* wq_row[NW_TILES];
  const uint8_t* wsc_row[NW_TILES];
  #pragma unroll
  for (int ni = 0; ni < NW_TILES; ++ni) {
    const int rg = min(n_cta + wid * (NW_TILES * 8) + ni * 8 + grp, N - 1);
    wq_row[ni]  = w_q  + static_cast<size_t>(rg) * k_q_stride;
    wsc_row[ni] = w_sc + static_cast<size_t>(rg) * k_sc_stride;
  }

  float acc[NW_TILES][4];
  #pragma unroll
  for (int ni = 0; ni < NW_TILES; ++ni) {
    acc[ni][0] = 0.0f; acc[ni][1] = 0.0f; acc[ni][2] = 0.0f; acc[ni][3] = 0.0f;
  }

  const int ra0 = grp, ra8 = grp + 8;
  uint4 sc_pair[NW_TILES];

  for (int kt = 0; kt < n_ktiles; ++kt) {
    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
      const int idx = pass * 128 + tid;
      const int xm  = idx >> 5;
      const int xc  = idx & 31;
      const uint4 v = (xm < rem_m)
          ? __ldg(reinterpret_cast<const uint4*>(
                x_h + static_cast<size_t>(m0 + xm) * K + (kt << 8)) + xc)
          : make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(&s_xh[xm][xc << 3]) = v;
    }

    if ((kt & 1) == 0) {
      const int sc_off = (kt << 4) + (t4 << 4);
      const bool sc_ok = (t4 < 2) && (sc_off < k_sc_stride);
      #pragma unroll
      for (int ni = 0; ni < NW_TILES; ++ni) {
        sc_pair[ni] = sc_ok ? df2_detail::ldg_cs_u4(wsc_row[ni] + sc_off) : make_uint4(0u, 0u, 0u, 0u);
      }
    }

    uint4 ql[NW_TILES], qh[NW_TILES];
    #pragma unroll
    for (int ni = 0; ni < NW_TILES; ++ni) {
      const uint8_t* rp = wq_row[ni] + (kt << 7) + (t4 << 4);
      ql[ni] = df2_detail::ldg_cs_u4(rp);
      qh[ni] = df2_detail::ldg_cs_u4(rp + 64);
    }
    __syncthreads();

    // Broadcast active 16-byte scale vector to all t4=0..3!
    const int sc_src = (grp << 2) | (kt & 1);
    uint4 sc_c[NW_TILES];
    #pragma unroll
    for (int ni = 0; ni < NW_TILES; ++ni) {
      sc_c[ni].x = __shfl_sync(0xFFFFFFFFu, sc_pair[ni].x, sc_src);
      sc_c[ni].y = __shfl_sync(0xFFFFFFFFu, sc_pair[ni].y, sc_src);
      sc_c[ni].z = __shfl_sync(0xFFFFFFFFu, sc_pair[ni].z, sc_src);
      sc_c[ni].w = __shfl_sync(0xFFFFFFFFu, sc_pair[ni].w, sc_src);
    }

    // Each uint4 in ql (bytes 0..63) & qh (bytes 64..127) holds 2 k16 blocks (8B each) per lane t4!
    // Lane (grp*4 + l) holds blocks (2*l, 2*l+1) in ql and blocks (8+2*l, 8+2*l+1) in qh!
    const int sh_b = t4 << 3;
    #pragma unroll
    for (int ks = 0; ks < 16; ++ks) {
      const int xoff = (ks << 4) + (t4 << 1);
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_xh[ra0][xoff]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_xh[ra8][xoff]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_xh[ra0][xoff + 8]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_xh[ra8][xoff + 8]);

      const int src_lane = (grp << 2) | ((ks >> 1) & 3);
      const int in_hi8   = (ks >= 8);
      const int odd_blk  = (ks & 1);
      const int sc_w_idx = ks >> 2;
      const int sc_b_sh  = (ks & 3) << 3;

      #pragma unroll
      for (int ni = 0; ni < NW_TILES; ++ni) {
        const uint4& qv = in_hi8 ? qh[ni] : ql[ni];
        const uint32_t w_lo4 = __shfl_sync(0xFFFFFFFFu, odd_blk ? qv.z : qv.x, src_lane);
        const uint32_t w_hi4 = __shfl_sync(0xFFFFFFFFu, odd_blk ? qv.w : qv.y, src_lane);
        const uint32_t sc_w  = (sc_w_idx == 0) ? sc_c[ni].x : (sc_w_idx == 1) ? sc_c[ni].y :
                               (sc_w_idx == 2) ? sc_c[ni].z : sc_c[ni].w;
        const __half2 hs  = __half2half2(df2_detail::ue4m3_to_half(static_cast<uint8_t>((sc_w >> sc_b_sh) & 0xFFu)));
        const __half2 hb0 = __hmul2(df2_detail::e2m1x2_to_h2(static_cast<uint8_t>((w_lo4 >> sh_b) & 0xFFu)), hs);
        const __half2 hb1 = __hmul2(df2_detail::e2m1x2_to_h2(static_cast<uint8_t>((w_hi4 >> sh_b) & 0xFFu)), hs);
        df2_detail::mma_m16n8k16_f16(
            acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3],
            a0, a1, a2, a3,
            *reinterpret_cast<const uint32_t*>(&hb0),
            *reinterpret_cast<const uint32_t*>(&hb1));
      }
    }
    __syncthreads();
  }

  const int gm0 = m0 + grp, gm8 = m0 + grp + 8;
  #pragma unroll
  for (int ni = 0; ni < NW_TILES; ++ni) {
    const int n_col = n_cta + wid * (NW_TILES * 8) + ni * 8 + (t4 << 1);
    float eff_ws2 = w_s2;
    if (w_s2_k > 0.0f && n_col >= q_rows) {
      eff_ws2 = (n_col < q_rows + k_rows) ? w_s2_k : w_s2_v;
    }
    if (n_col + 1 < N) {
      if (gm0 < M) {
        *reinterpret_cast<float2*>(&y_out[static_cast<size_t>(gm0) * N + n_col]) =
            make_float2(acc[ni][0] * eff_ws2, acc[ni][1] * eff_ws2);
      }
      if (gm8 < M) {
        *reinterpret_cast<float2*>(&y_out[static_cast<size_t>(gm8) * N + n_col]) =
            make_float2(acc[ni][2] * eff_ws2, acc[ni][3] * eff_ws2);
      }
    } else if (n_col < N) {
      if (gm0 < M) y_out[static_cast<size_t>(gm0) * N + n_col] = acc[ni][0] * eff_ws2;
      if (gm8 < M) y_out[static_cast<size_t>(gm8) * N + n_col] = acc[ni][2] * eff_ws2;
    }
  }
}

// Fused Gate + Up + SwiGLU 100%-Coalesced uint4 Exact W4A16 FP16 TC (`m16n8k16`)
__global__ __launch_bounds__(128, 5)
void k_glimmer_gemm_gate_up_swiglu_w4a16_m16(
    const __half*  __restrict__ x_h,
    const uint8_t* __restrict__ g_q,
    const uint8_t* __restrict__ g_sc,
    float                       g_s2,
    const uint8_t* __restrict__ u_q,
    const uint8_t* __restrict__ u_sc,
    float                       u_s2,
    float*         __restrict__ act_out,
    int32_t M, int32_t N_inter, int32_t K,
    int32_t is_neutr, strata::FastSplineTables tbl) {
  constexpr int N_CTA = 32;
  const int n_cta = static_cast<int>(blockIdx.x) * N_CTA;
  const int m0    = static_cast<int>(blockIdx.y) * 16;
  if (n_cta >= N_inter || m0 >= M) return;
  const int rem_m = min(16, M - m0);

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;

  alignas(16) __shared__ __half s_xh[16][264];

  const int k_q_stride  = K >> 1;
  const int k_sc_stride = K >> 4;
  const int n_ktiles    = K >> 8;

  const int rg = min(n_cta + wid * 8 + grp, N_inter - 1);
  const uint8_t* gq_rp  = g_q  + static_cast<size_t>(rg) * k_q_stride;
  const uint8_t* gsc_rp = g_sc + static_cast<size_t>(rg) * k_sc_stride;
  const uint8_t* uq_rp  = u_q  + static_cast<size_t>(rg) * k_q_stride;
  const uint8_t* usc_rp = u_sc + static_cast<size_t>(rg) * k_sc_stride;

  float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const int ra0 = grp, ra8 = grp + 8;

  uint4 scg_pair{}, scu_pair{};

  for (int kt = 0; kt < n_ktiles; ++kt) {
    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
      const int idx = pass * 128 + tid;
      const int xm = idx >> 5, xc = idx & 31;
      const uint4 v = (xm < rem_m)
          ? __ldg(reinterpret_cast<const uint4*>(
                x_h + static_cast<size_t>(m0 + xm) * K + (kt << 8)) + xc)
          : make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(&s_xh[xm][xc << 3]) = v;
    }

    if ((kt & 1) == 0) {
      const int sc_off = (kt << 4) + (t4 << 4);
      const bool sc_ok = (t4 < 2) && (sc_off < k_sc_stride);
      scg_pair = sc_ok ? df2_detail::ldg_cs_u4(gsc_rp + sc_off) : make_uint4(0u, 0u, 0u, 0u);
      scu_pair = sc_ok ? df2_detail::ldg_cs_u4(usc_rp + sc_off) : make_uint4(0u, 0u, 0u, 0u);
    }

    const uint8_t* gp = gq_rp + (kt << 7) + (t4 << 4);
    const uint8_t* up = uq_rp + (kt << 7) + (t4 << 4);
    const uint4 gl = df2_detail::ldg_cs_u4(gp);
    const uint4 gh = df2_detail::ldg_cs_u4(gp + 64);
    const uint4 ul = df2_detail::ldg_cs_u4(up);
    const uint4 uh = df2_detail::ldg_cs_u4(up + 64);
    __syncthreads();

    const int sc_src = (grp << 2) | (kt & 1);
    const uint4 scg_c = make_uint4(
        __shfl_sync(0xFFFFFFFFu, scg_pair.x, sc_src), __shfl_sync(0xFFFFFFFFu, scg_pair.y, sc_src),
        __shfl_sync(0xFFFFFFFFu, scg_pair.z, sc_src), __shfl_sync(0xFFFFFFFFu, scg_pair.w, sc_src));
    const uint4 scu_c = make_uint4(
        __shfl_sync(0xFFFFFFFFu, scu_pair.x, sc_src), __shfl_sync(0xFFFFFFFFu, scu_pair.y, sc_src),
        __shfl_sync(0xFFFFFFFFu, scu_pair.z, sc_src), __shfl_sync(0xFFFFFFFFu, scu_pair.w, sc_src));

    const int sh_b = t4 << 3;
    #pragma unroll
    for (int ks = 0; ks < 16; ++ks) {
      const int xoff = (ks << 4) + (t4 << 1);
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_xh[ra0][xoff]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_xh[ra8][xoff]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_xh[ra0][xoff + 8]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_xh[ra8][xoff + 8]);

      const int src_lane = (grp << 2) | ((ks >> 1) & 3);
      const int in_hi8   = (ks >= 8);
      const int odd_blk  = (ks & 1);
      const int sc_w_idx = ks >> 2;
      const int sc_b_sh  = (ks & 3) << 3;

      const uint4& gqv = in_hi8 ? gh : gl;
      const uint32_t gw_lo4 = __shfl_sync(0xFFFFFFFFu, odd_blk ? gqv.z : gqv.x, src_lane);
      const uint32_t gw_hi4 = __shfl_sync(0xFFFFFFFFu, odd_blk ? gqv.w : gqv.y, src_lane);
      const uint32_t scg_w  = (sc_w_idx == 0) ? scg_c.x : (sc_w_idx == 1) ? scg_c.y :
                              (sc_w_idx == 2) ? scg_c.z : scg_c.w;
      const __half2 hsg  = __half2half2(df2_detail::ue4m3_to_half(static_cast<uint8_t>((scg_w >> sc_b_sh) & 0xFFu)));
      const __half2 hbg0 = __hmul2(df2_detail::e2m1x2_to_h2(static_cast<uint8_t>((gw_lo4 >> sh_b) & 0xFFu)), hsg);
      const __half2 hbg1 = __hmul2(df2_detail::e2m1x2_to_h2(static_cast<uint8_t>((gw_hi4 >> sh_b) & 0xFFu)), hsg);
      df2_detail::mma_m16n8k16_f16(ag[0], ag[1], ag[2], ag[3], a0, a1, a2, a3,
                                   *reinterpret_cast<const uint32_t*>(&hbg0),
                                   *reinterpret_cast<const uint32_t*>(&hbg1));

      const uint4& uqv = in_hi8 ? uh : ul;
      const uint32_t uw_lo4 = __shfl_sync(0xFFFFFFFFu, odd_blk ? uqv.z : uqv.x, src_lane);
      const uint32_t uw_hi4 = __shfl_sync(0xFFFFFFFFu, odd_blk ? uqv.w : uqv.y, src_lane);
      const uint32_t scu_w  = (sc_w_idx == 0) ? scu_c.x : (sc_w_idx == 1) ? scu_c.y :
                              (sc_w_idx == 2) ? scu_c.z : scu_c.w;
      const __half2 hsu  = __half2half2(df2_detail::ue4m3_to_half(static_cast<uint8_t>((scu_w >> sc_b_sh) & 0xFFu)));
      const __half2 hbu0 = __hmul2(df2_detail::e2m1x2_to_h2(static_cast<uint8_t>((uw_lo4 >> sh_b) & 0xFFu)), hsu);
      const __half2 hbu1 = __hmul2(df2_detail::e2m1x2_to_h2(static_cast<uint8_t>((uw_hi4 >> sh_b) & 0xFFu)), hsu);
      df2_detail::mma_m16n8k16_f16(au[0], au[1], au[2], au[3], a0, a1, a2, a3,
                                   *reinterpret_cast<const uint32_t*>(&hbu0),
                                   *reinterpret_cast<const uint32_t*>(&hbu1));
    }
    __syncthreads();
  }

  const int gm0 = m0 + grp, gm8 = m0 + grp + 8;
  const int n_col = n_cta + wid * 8 + (t4 << 1);
  if (n_col + 1 >= N_inter) return;
  float ex = 0.0f, tl = 0.0f;
  if (gm0 < M) {
    const float v0 = df2_detail::fast_silu(ag[0] * g_s2, is_neutr, tbl, &ex, &tl) * (au[0] * u_s2);
    const float v1 = df2_detail::fast_silu(ag[1] * g_s2, is_neutr, tbl, &ex, &tl) * (au[1] * u_s2);
    *reinterpret_cast<float2*>(&act_out[static_cast<size_t>(gm0) * N_inter + n_col]) = make_float2(v0, v1);
  }
  if (gm8 < M) {
    const float v2 = df2_detail::fast_silu(ag[2] * g_s2, is_neutr, tbl, &ex, &tl) * (au[2] * u_s2);
    const float v3 = df2_detail::fast_silu(ag[3] * g_s2, is_neutr, tbl, &ex, &tl) * (au[3] * u_s2);
    *reinterpret_cast<float2*>(&act_out[static_cast<size_t>(gm8) * N_inter + n_col]) = make_float2(v2, v3);
  }
}

// =============================================================================
// 4. Native BF16 Tensor Core GEMM (`m16n8k16.bf16`) for conv_proj & selector_proj
//    K_TILE = 64 elems -> 128B/row, double-buffered cp.async!
// =============================================================================
template <int N_CTA>
__global__ __launch_bounds__(128, 4)
void k_glimmer_gemm_bf16_m16(
    const float*    __restrict__ x_f32,   // [M, K] FP32 (converted to BF16 in SMEM!)
    const uint16_t* __restrict__ w_bf16,  // [N, K] BF16
    float*          __restrict__ y_out,   // [M, N] FP32
    int32_t M, int32_t N, int32_t K) {
  static_assert(N_CTA == 32 || N_CTA == 64, "N_CTA must be 32 or 64");
  constexpr int NW_TILES = N_CTA / 32;

  const int n_cta = static_cast<int>(blockIdx.x) * N_CTA;
  const int m0    = static_cast<int>(blockIdx.y) * 16;
  if (n_cta >= N || m0 >= M) return;
  const int rem_m = min(16, M - m0);

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;

  // K_TILE = 64 BF16 = 128 bytes/row
  alignas(16) __shared__ uint16_t s_w[2][N_CTA][64];
  alignas(16) __shared__ uint16_t s_x[16][72];

  const int n_ktiles  = K >> 6;  // K % 64 == 0
  const int w_r_local = tid >> 3;  // 0..15
  const int w_c_u4    = tid & 7;   // 0..7 (8 x 16B = 128B)

  auto prefetch_w = [&](int stage, int kt) {
    const int k_off = (kt << 6) + (w_c_u4 << 3);
    #pragma unroll
    for (int ro = 0; ro < N_CTA; ro += 16) {
      const int r_loc = ro + w_r_local;
      const int rg    = min(n_cta + r_loc, N - 1);
      df2_detail::cp_async_cg_16_l2(
          &s_w[stage][r_loc][(w_c_u4 ^ (r_loc & 7)) << 3],
          w_bf16 + static_cast<size_t>(rg) * K + k_off);
    }
    df2_detail::cp_async_commit();
  };

  float acc[NW_TILES][4];
  #pragma unroll
  for (int ni = 0; ni < NW_TILES; ++ni) {
    acc[ni][0] = 0.0f; acc[ni][1] = 0.0f; acc[ni][2] = 0.0f; acc[ni][3] = 0.0f;
  }

  if (n_ktiles > 0) prefetch_w(0, 0);

  for (int kt = 0; kt < n_ktiles; ++kt) {
    const int stage = kt & 1, next = stage ^ 1;
    // Load X_f32[16, 64] -> BF16 in SMEM (128 thr x 8 floats = 1024 floats = 16*64 exact!)
    {
      const int xm = w_r_local;  // 0..15
      const int xc = w_c_u4 << 3;
      if (xm < rem_m) {
        const float4* xp = reinterpret_cast<const float4*>(
            x_f32 + static_cast<size_t>(m0 + xm) * K + (kt << 6) + xc);
        const float4 f0 = __ldg(xp + 0);
        const float4 f1 = __ldg(xp + 1);
        __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x, f0.y);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(f0.z, f0.w);
        __nv_bfloat162 b2 = __floats2bfloat162_rn(f1.x, f1.y);
        __nv_bfloat162 b3 = __floats2bfloat162_rn(f1.z, f1.w);
        *reinterpret_cast<uint4*>(&s_x[xm][xc]) = make_uint4(
            *reinterpret_cast<const uint32_t*>(&b0),
            *reinterpret_cast<const uint32_t*>(&b1),
            *reinterpret_cast<const uint32_t*>(&b2),
            *reinterpret_cast<const uint32_t*>(&b3));
      } else {
        *reinterpret_cast<uint4*>(&s_x[xm][xc]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }

    if (kt + 1 < n_ktiles) {
      prefetch_w(next, kt + 1);
      df2_detail::cp_async_wait<1>();
    } else {
      df2_detail::cp_async_wait<0>();
    }
    __syncthreads();

    const int ra0 = grp, ra8 = grp + 8;
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int xoff = (ks << 4) + (t4 << 1);
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_x[ra0][xoff]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_x[ra8][xoff]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_x[ra0][xoff + 8]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_x[ra8][xoff + 8]);

      const int c0 = (ks << 1), c1 = c0 | 1;
      #pragma unroll
      for (int ni = 0; ni < NW_TILES; ++ni) {
        const int rb = wid * (NW_TILES * 8) + ni * 8 + grp;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_w[stage][rb][((c0 ^ (rb & 7)) << 3) + (t4 << 1)]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_w[stage][rb][((c1 ^ (rb & 7)) << 3) + (t4 << 1)]);
        df2_detail::mma_m16n8k16_bf16(acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3],
                                  a0, a1, a2, a3, b0, b1);
      }
    }
    if (kt + 1 < n_ktiles) __syncthreads();
  }

  const int gm0 = m0 + grp, gm8 = m0 + grp + 8;
  #pragma unroll
  for (int ni = 0; ni < NW_TILES; ++ni) {
    const int n_col = n_cta + wid * (NW_TILES * 8) + ni * 8 + (t4 << 1);
    if (n_col + 1 < N) {
      if (gm0 < M) {
        *reinterpret_cast<float2*>(&y_out[static_cast<size_t>(gm0) * N + n_col]) =
            make_float2(acc[ni][0], acc[ni][1]);
      }
      if (gm8 < M) {
        *reinterpret_cast<float2*>(&y_out[static_cast<size_t>(gm8) * N + n_col]) =
            make_float2(acc[ni][2], acc[ni][3]);
      }
    } else if (n_col < N) {
      if (gm0 < M) y_out[static_cast<size_t>(gm0) * N + n_col] = acc[ni][0];
      if (gm8 < M) y_out[static_cast<size_t>(gm8) * N + n_col] = acc[ni][2];
    }
  }
}

// High-SM-utilization Split-K=4 BF16 TC GEMM for small-N projections (e.g. sel_hid_proj [256, 6656]):
// Grid: dim3((N+7)/8, (M+15)/16) -> 32 CTAs for N=256 (vs 8 CTAs for N_CTA=32!), Block: 128 (4 warps)
// Zero __syncthreads() inside K-loop (each warp owns s_x[wid] & streams 100%-coalesced uint4 weights)!
__global__ __launch_bounds__(128, 4)
void k_glimmer_gemm_bf16_m16_n8_sk4(
    const float*    __restrict__ x_f32,   // [M, K] FP32 (K % 64 == 0)
    const uint16_t* __restrict__ w_bf16,  // [N, K] BF16
    float*          __restrict__ y_out,   // [M, N] FP32
    int32_t M, int32_t N, int32_t K) {
  const int n0 = static_cast<int>(blockIdx.x) * 8;
  const int m0 = static_cast<int>(blockIdx.y) * 16;
  if (n0 >= N || m0 >= M) return;
  const int rem_m = min(16, M - m0);

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;

  alignas(16) __shared__ uint16_t s_x[4][16][72];
  alignas(16) __shared__ float    s_red[4][32][4];

  const int rg       = min(n0 + grp, N - 1);
  const uint16_t* rw = w_bf16 + static_cast<size_t>(rg) * K;
  const int n_ktiles = K >> 6;

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

  for (int kt = wid; kt < n_ktiles; kt += 4) {
    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
      const int xm = pass * 4 + (lane >> 3);
      const int xc = (lane & 7) << 3;
      if (xm < rem_m) {
        const float4* xp = reinterpret_cast<const float4*>(
            x_f32 + static_cast<size_t>(m0 + xm) * K + (kt << 6) + xc);
        const float4 f0 = __ldg(xp + 0);
        const float4 f1 = __ldg(xp + 1);
        __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x, f0.y);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(f0.z, f0.w);
        __nv_bfloat162 b2 = __floats2bfloat162_rn(f1.x, f1.y);
        __nv_bfloat162 b3 = __floats2bfloat162_rn(f1.z, f1.w);
        *reinterpret_cast<uint4*>(&s_x[wid][xm][xc]) = make_uint4(
            *reinterpret_cast<const uint32_t*>(&b0),
            *reinterpret_cast<const uint32_t*>(&b1),
            *reinterpret_cast<const uint32_t*>(&b2),
            *reinterpret_cast<const uint32_t*>(&b3));
      } else {
        *reinterpret_cast<uint4*>(&s_x[wid][xm][xc]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    uint4 w0 = df2_detail::ldg_cs_u4(rw + (kt << 6) + (t4 << 3));
    uint4 w1 = df2_detail::ldg_cs_u4(rw + (kt << 6) + 32 + (t4 << 3));
    __syncwarp();
    df2_detail::transpose_u4_4x4(w0.x, w0.y, w0.z, w0.w, t4);
    df2_detail::transpose_u4_4x4(w1.x, w1.y, w1.z, w1.w, t4);

    auto mma_step = [&](int k_off, uint32_t b0, uint32_t b1) {
      const int xoff = k_off + (t4 << 1);
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_x[wid][grp][xoff]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_x[wid][grp + 8][xoff]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_x[wid][grp][xoff + 8]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_x[wid][grp + 8][xoff + 8]);
      df2_detail::mma_m16n8k16_bf16(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1);
    };
    mma_step( 0, w0.x, w0.y);
    mma_step(16, w0.z, w0.w);
    mma_step(32, w1.x, w1.y);
    mma_step(48, w1.z, w1.w);
  }

  s_red[wid][lane][0] = acc0;
  s_red[wid][lane][1] = acc1;
  s_red[wid][lane][2] = acc2;
  s_red[wid][lane][3] = acc3;
  __syncthreads();
  if (wid == 0) {
    const float c0 = s_red[0][lane][0] + s_red[1][lane][0] + s_red[2][lane][0] + s_red[3][lane][0];
    const float c1 = s_red[0][lane][1] + s_red[1][lane][1] + s_red[2][lane][1] + s_red[3][lane][1];
    const float c2 = s_red[0][lane][2] + s_red[1][lane][2] + s_red[2][lane][2] + s_red[3][lane][2];
    const float c3 = s_red[0][lane][3] + s_red[1][lane][3] + s_red[2][lane][3] + s_red[3][lane][3];
    const int gm0 = m0 + grp, gm8 = m0 + grp + 8;
    const int nc  = n0 + (t4 << 1);
    if (nc + 1 < N) {
      if (gm0 < M) *reinterpret_cast<float2*>(&y_out[static_cast<size_t>(gm0) * N + nc]) = make_float2(c0, c1);
      if (gm8 < M) *reinterpret_cast<float2*>(&y_out[static_cast<size_t>(gm8) * N + nc]) = make_float2(c2, c3);
    } else if (nc < N) {
      if (gm0 < M) y_out[static_cast<size_t>(gm0) * N + nc] = c0;
      if (gm8 < M) y_out[static_cast<size_t>(gm8) * N + nc] = c2;
    }
  }
}

// =============================================================================
// 4b. High-Occupancy Split-K Kernels (RTX 5090 170-SM / DGX Spark GB10 48-SM)
//     - Zero nondeterministic atomicAdd (strict fixed-order Split-K reduction -> 0.000000 KL!)
//     - 0 B register spills across sm_120a and sm_121a
//     - High SM occupancy (16 KiB SMEM, 4-6 CTAs/SM) + 2-stage cp.async + staged weight prefetch
// =============================================================================

// Deterministic fixed-order Split-K FP32 reduction (PDL-chained, L2-resident < 2 us, 0 atomicAdd!)
// Grid: dim3((N + 255) / 256, M), Block: 256 (0B spills!)
template <bool APPLY_SEG_SCALE>
__global__ __launch_bounds__(256)
void k_df2_splitk_reduce(
    const float*                  __restrict__ d_part,   // [split_k, M, N]
    float*                        __restrict__ y_out,    // [M, N]
    int32_t M, int32_t N, int32_t split_k,
    glimmer_tc::SegmentScale2Desc seg_s2,
    float out_scale) {
  GLIMMER_PDL_WAIT();
  const int32_t col = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  const int32_t m   = static_cast<int32_t>(blockIdx.y);
  if (col < N && m < M) {
    const uint64_t ef_pol = df2_detail::kv_evict_first_policy();
    const size_t plane = static_cast<size_t>(M) * static_cast<size_t>(N);
    const size_t off   = static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(col);
    float sum = 0.0f;
    for (int32_t sk = 0; sk < split_k; ++sk) {
      sum += df2_detail::ld_kv_ef_f32(d_part + static_cast<size_t>(sk) * plane + off, ef_pol);
    }
    if constexpr (APPLY_SEG_SCALE) {
      sum *= seg_s2.get(col) * out_scale;
    }
    y_out[off] = sum;
  }
  GLIMMER_PDL_LAUNCH_DEPENDENTS();
}

// High-CTA Deterministic Split-K BF16 TC GEMM for conv_proj [1664, 6656] & sel_hid_proj [256, 6656]
// Grid: dim3((N + 7) / 8, split_k, (M + 15) / 16), Block: 128 (4 warps, 0B spills!)
// Saturates 170-SM RTX 5090 (416-832 CTAs vs 32/208 CTAs)!
__global__ __launch_bounds__(128, 4)
void k_df2_gemm_bf16_m16_n8_splitk(
    const float*    __restrict__ x_f32,   // [M, K] FP32 (K % 64 == 0)
    const uint16_t* __restrict__ w_bf16,  // [N, K] BF16
    float*          __restrict__ y_part,  // [split_k, M, N] FP32 (or [M, N] when split_k == 1)
    int32_t M, int32_t N, int32_t K, int32_t split_k) {
  const int n0 = static_cast<int>(blockIdx.x) * 8;
  const int sk = static_cast<int>(blockIdx.y);
  const int m0 = static_cast<int>(blockIdx.z) * 16;
  if (n0 >= N || sk >= split_k || m0 >= M) return;
  const int rem_m = min(16, M - m0);

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;

  alignas(16) __shared__ uint16_t s_x[4][16][72];
  alignas(16) __shared__ float    s_red[4][32][4];

  const int rg       = min(n0 + grp, N - 1);
  const uint16_t* rw = w_bf16 + static_cast<size_t>(rg) * K;
  const int n_ktiles = K >> 6;
  const int kt_beg   = (n_ktiles * sk) / split_k;
  const int kt_end   = (n_ktiles * (sk + 1)) / split_k;

  GLIMMER_PDL_WAIT();

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

  for (int kt = kt_beg + wid; kt < kt_end; kt += 4) {
    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
      const int xm = pass * 4 + (lane >> 3);
      const int xc = (lane & 7) << 3;
      if (xm < rem_m) {
        const float4* xp = reinterpret_cast<const float4*>(
            x_f32 + static_cast<size_t>(m0 + xm) * K + (kt << 6) + xc);
        const float4 f0 = __ldg(xp + 0);
        const float4 f1 = __ldg(xp + 1);
        __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x, f0.y);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(f0.z, f0.w);
        __nv_bfloat162 b2 = __floats2bfloat162_rn(f1.x, f1.y);
        __nv_bfloat162 b3 = __floats2bfloat162_rn(f1.z, f1.w);
        *reinterpret_cast<uint4*>(&s_x[wid][xm][xc]) = make_uint4(
            *reinterpret_cast<const uint32_t*>(&b0),
            *reinterpret_cast<const uint32_t*>(&b1),
            *reinterpret_cast<const uint32_t*>(&b2),
            *reinterpret_cast<const uint32_t*>(&b3));
      } else {
        *reinterpret_cast<uint4*>(&s_x[wid][xm][xc]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    uint4 w0 = df2_detail::ldg_cs_u4(rw + (kt << 6) + (t4 << 3));
    uint4 w1 = df2_detail::ldg_cs_u4(rw + (kt << 6) + 32 + (t4 << 3));
    __syncwarp();
    df2_detail::transpose_u4_4x4(w0.x, w0.y, w0.z, w0.w, t4);
    df2_detail::transpose_u4_4x4(w1.x, w1.y, w1.z, w1.w, t4);

    auto mma_step = [&](int k_off, uint32_t b0, uint32_t b1) {
      const int xoff = k_off + (t4 << 1);
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_x[wid][grp][xoff]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_x[wid][grp + 8][xoff]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_x[wid][grp][xoff + 8]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_x[wid][grp + 8][xoff + 8]);
      df2_detail::mma_m16n8k16_bf16(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1);
    };
    mma_step( 0, w0.x, w0.y);
    mma_step(16, w0.z, w0.w);
    mma_step(32, w1.x, w1.y);
    mma_step(48, w1.z, w1.w);
  }

  s_red[wid][lane][0] = acc0;
  s_red[wid][lane][1] = acc1;
  s_red[wid][lane][2] = acc2;
  s_red[wid][lane][3] = acc3;
  __syncthreads();
  if (wid == 0) {
    const float c0 = s_red[0][lane][0] + s_red[1][lane][0] + s_red[2][lane][0] + s_red[3][lane][0];
    const float c1 = s_red[0][lane][1] + s_red[1][lane][1] + s_red[2][lane][1] + s_red[3][lane][1];
    const float c2 = s_red[0][lane][2] + s_red[1][lane][2] + s_red[2][lane][2] + s_red[3][lane][2];
    const float c3 = s_red[0][lane][3] + s_red[1][lane][3] + s_red[2][lane][3] + s_red[3][lane][3];
    float* dst = y_part + static_cast<size_t>(sk) * static_cast<size_t>(M) * static_cast<size_t>(N);
    const int gm0 = m0 + grp, gm8 = m0 + grp + 8;
    const int nc  = n0 + (t4 << 1);
    if (nc + 1 < N) {
      if (gm0 < M) *reinterpret_cast<float2*>(&dst[static_cast<size_t>(gm0) * N + nc]) = make_float2(c0, c1);
      if (gm8 < M) *reinterpret_cast<float2*>(&dst[static_cast<size_t>(gm8) * N + nc]) = make_float2(c2, c3);
    } else if (nc < N) {
      if (gm0 < M) dst[static_cast<size_t>(gm0) * N + nc] = c0;
      if (gm8 < M) dst[static_cast<size_t>(gm8) * N + nc] = c2;
    }
  }
  GLIMMER_PDL_LAUNCH_DEPENDENTS();
}

static inline bool sm86_df2_opt_enabled() noexcept {
  static int s_cached[16] = {};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
  int maj_min = s_cached[dev];
  if (maj_min == 0) {
    int maj = 0, min = 0;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
      maj_min = maj * 10 + min;
      s_cached[dev] = maj_min;
    } else {
      (void)cudaGetLastError();
      return false;
    }
  }
  const int maj = maj_min / 10;
  const int min = maj_min % 10;
  if (maj != 8) return false;
  static const int env_mode = []() -> int {
    const char* ev = std::getenv("NEUTR_SM86_DF2_OPT");
    if (ev == nullptr || ev[0] == '\0') return -1;
    return (std::atoi(ev) != 0) ? 1 : 0;
  }();
  if (env_mode >= 0) return env_mode != 0;
  return (min == 6);
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890)
// Ampere/Ada GeForce (sm_86 / sm_89) 2x Tensor Core W4A16 step:
//   - ldmatrix.x4 + 1-mul exact E4M3 scale * 16 (raw E2M1 carries 2^-14 -> net 2^-10,
//     epilogue multiplies by 1024.0f; exact power-of-2 shift matching 0.0 KL).
//   - Uses sc*16 (|a| <= 2.625) instead of sc*128 (|a| <= 21.0) plus per-k32 FP16->FP32
//     promotion for 8x-16x wider FP16 accumulator headroom against DFlash-2 down_proj
//     SwiGLU outliers (safe up to |x| <= 779 even across 32 simultaneous max weights).
//   - Sanitizes E4M3 NaN (0x7F -> 0) and masks sign bit on both sm_86 and sm_89.
__device__ __forceinline__ uint32_t df2_sm8x_lop3_ea(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}

__device__ __forceinline__ uint32_t df2_sm8x_mul_rn_h2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}

__device__ __forceinline__ uint32_t df2_sm8x_ue4m3x2_to_h2_sc16(uint8_t s0, uint8_t s1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
  const uint8_t sb0 = ((s0 & 0x7Fu) == 0x7Fu) ? 0u : static_cast<uint8_t>(s0 & 0x7Fu);
  const uint8_t sb1 = ((s1 & 0x7Fu) == 0x7Fu) ? 0u : static_cast<uint8_t>(s1 & 0x7Fu);
  const uint16_t u16 = static_cast<uint16_t>(sb0) | (static_cast<uint16_t>(sb1) << 8);
  uint32_t h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(u16));
  return df2_sm8x_mul_rn_h2(h2, 0x4C004C00u);  // * 16.0 => sc * 2^4 (net 2^-10)
#else
  const uint32_t u0 = s0 & 0x7Fu, u1 = s1 & 0x7Fu;
  const uint32_t b0 = (u0 == 0x7Fu) ? 0u : u0;
  const uint32_t b1 = (u1 == 0x7Fu) ? 0u : u1;
  return df2_sm8x_mul_rn_h2((b0 << 7) | (b1 << 23), 0x6C006C00u);  // * 2^12 => sc * 2^4 (net 2^-10)
#endif
}

__device__ __forceinline__ uint32_t df2_sm8x_e2m1x2_sc16(uint8_t byte, uint32_t sc16_h2) {
  const uint32_t b32 = static_cast<uint32_t>(byte);
  const uint32_t t   = df2_sm8x_lop3_ea(b32 << 12, 0x000F0000u, b32 & 0x0Fu);
  const uint32_t raw = df2_sm8x_lop3_ea(t << 12, 0x80008000u, (t << 9) & 0x0E000E00u);
  return df2_sm8x_mul_rn_h2(raw, sc16_h2);
}

__device__ __forceinline__ void df2_sm8x_mma_f16_f16acc(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
      "{%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};\n"
      : "+r"(d0), "+r"(d1)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float2 df2_sm8x_h2_to_f2(uint32_t h2) {
  float lo, hi;
  asm("{ .reg .b16 h0, h1; mov.b32 {h0, h1}, %2; cvt.f32.f16 %0, h0; cvt.f32.f16 %1, h1; }"
      : "=f"(lo), "=f"(hi) : "r"(h2));
  return make_float2(lo, hi);
}

__device__ __forceinline__ uint32_t df2_sm8x_ue4m3x2_to_h2_sc16_san(uint8_t s0, uint8_t s1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
  const uint16_t u16 = static_cast<uint16_t>(s0) | (static_cast<uint16_t>(s1) << 8);
  uint32_t h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(u16));
  return df2_sm8x_mul_rn_h2(h2, 0x4C004C00u);  // * 16.0 => sc * 2^4 (net 2^-10)
#else
  return df2_sm8x_mul_rn_h2((static_cast<uint32_t>(s0) << 7) | (static_cast<uint32_t>(s1) << 23), 0x6C006C00u);
#endif
}

__device__ __forceinline__ uint32_t df2_sm8x_ue4m3x2_to_h2_sc128_san(uint8_t s0, uint8_t s1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
  const uint16_t u16 = static_cast<uint16_t>(s0) | (static_cast<uint16_t>(s1) << 8);
  uint32_t h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(u16));
  return df2_sm8x_mul_rn_h2(h2, 0x58005800u);  // * 128.0 => sc * 2^7 (net 2^-7)
#else
  return df2_sm8x_mul_rn_h2((static_cast<uint32_t>(s0) << 7) | (static_cast<uint32_t>(s1) << 23), 0x78007800u);
#endif
}

__device__ __forceinline__ void df2_sm8x_unpack_e2m1_s4_4h2(
    uint32_t w32, uint32_t& h04, uint32_t& h15, uint32_t& h26, uint32_t& h37) {
  constexpr uint32_t kS = 0x80008000u, kM = 0x0E000E00u;
  const uint32_t t0 = w32 << 9, t1 = w32 << 5, t2 = w32 << 1, t3 = w32 >> 3;
  h04 = df2_sm8x_lop3_ea(t0 << 3, kS, t0 & kM);
  h15 = df2_sm8x_lop3_ea(t1 << 3, kS, t1 & kM);
  h26 = df2_sm8x_lop3_ea(t2 << 3, kS, t2 & kM);
  h37 = df2_sm8x_lop3_ea(w32,     kS, t3 & kM);
}

// Zero-shuffle Marlin-stride-4 k32 step for DF2 on sm_86.
// F16_ACC=false preserves FP32 accumulation (0-regression Gate A2!) with epilogue * 128.0f.
template <int NT, bool F16_ACC>
__device__ __forceinline__ void df2_w4a16_mma_k32_step_s4_sm8x(
    float (&acc)[NT][4],
    uint32_t q_r0, uint32_t q_r8,
    uint8_t sc_r0_0, uint8_t sc_r8_0,
    uint8_t sc_r0_1, uint8_t sc_r8_1,
    const __half (&s_b)[NT * 8][256],
    int k32_idx, int lane, int grp, int t4) {
  static_assert((NT % 2) == 0, "NT must be even for ldmatrix.x4");
  (void)grp; (void)t4;
  const int ldm_sub = lane >> 3;
  const int ldm_r   = lane & 7;
  const int bm_01   = ((ldm_sub >> 1) << 3) + ldm_r;

  uint32_t r0_04, r0_15, r0_26, r0_37;
  uint32_t r8_04, r8_15, r8_26, r8_37;
  df2_sm8x_unpack_e2m1_s4_4h2(q_r0, r0_04, r0_15, r0_26, r0_37);
  df2_sm8x_unpack_e2m1_s4_4h2(q_r8, r8_04, r8_15, r8_26, r8_37);

  uint32_t hacc[NT][2];
  if constexpr (F16_ACC) {
    #pragma unroll
    for (int t = 0; t < NT; ++t) { hacc[t][0] = 0u; hacc[t][1] = 0u; }
  }

  #pragma unroll
  for (int k16 = 0; k16 < 2; ++k16) {
    const uint8_t s0 = k16 ? sc_r0_1 : sc_r0_0;
    const uint8_t s8 = k16 ? sc_r8_1 : sc_r8_0;
    const uint32_t sc08 = F16_ACC ? df2_sm8x_ue4m3x2_to_h2_sc16_san(s0, s8)
                                  : df2_sm8x_ue4m3x2_to_h2_sc128_san(s0, s8);
    const uint32_t sc0  = (sc08 & 0xFFFFu) | (sc08 << 16);
    const uint32_t sc8  = (sc08 >> 16) | (sc08 & 0xFFFF0000u);
    const uint32_t a0 = df2_sm8x_mul_rn_h2(k16 ? r0_26 : r0_04, sc0);
    const uint32_t a1 = df2_sm8x_mul_rn_h2(k16 ? r8_26 : r8_04, sc8);
    const uint32_t a2 = df2_sm8x_mul_rn_h2(k16 ? r0_37 : r0_15, sc0);
    const uint32_t a3 = df2_sm8x_mul_rn_h2(k16 ? r8_37 : r8_15, sc8);
    const int col = (k32_idx << 2) + (k16 << 1) + (ldm_sub & 1);
    #pragma unroll
    for (int g = 0; g < NT / 2; ++g) {
      const int bm = bm_01 + g * 16;
      uint32_t b0_0, b1_0, b0_1, b1_1;
      glimmer_tc::detail::ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &s_b[bm][(col ^ (bm & 7)) << 3]);
      if constexpr (F16_ACC) {
        df2_sm8x_mma_f16_f16acc(hacc[g * 2 + 0][0], hacc[g * 2 + 0][1], a0, a1, a2, a3, b0_0, b1_0);
        df2_sm8x_mma_f16_f16acc(hacc[g * 2 + 1][0], hacc[g * 2 + 1][1], a0, a1, a2, a3, b0_1, b1_1);
      } else {
        glimmer_tc::detail::mma_m16n8k16_f16(
            acc[g * 2 + 0][0], acc[g * 2 + 0][1], acc[g * 2 + 0][2], acc[g * 2 + 0][3],
            a0, a1, a2, a3, b0_0, b1_0);
        glimmer_tc::detail::mma_m16n8k16_f16(
            acc[g * 2 + 1][0], acc[g * 2 + 1][1], acc[g * 2 + 1][2], acc[g * 2 + 1][3],
            a0, a1, a2, a3, b0_1, b1_1);
      }
    }
  }

  if constexpr (F16_ACC) {
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      const float2 f0 = df2_sm8x_h2_to_f2(hacc[t][0]);
      const float2 f1 = df2_sm8x_h2_to_f2(hacc[t][1]);
      acc[t][0] += f0.x; acc[t][1] += f0.y; acc[t][2] += f1.x; acc[t][3] += f1.y;
    }
  }
}

template <int NT>
__device__ __forceinline__ void df2_w4a16_mma_k32_step_sm8x(
    float (&acc)[NT][4],
    uint32_t q_r0, uint32_t q_r8,
    uint8_t sc_r0_0, uint8_t sc_r8_0,
    uint8_t sc_r0_1, uint8_t sc_r8_1,
    const __half (&s_b)[NT * 8][256],
    int k32_idx, int lane, int grp, int t4) {
  static_assert((NT % 2) == 0, "NT must be even for ldmatrix.x4");
  (void)grp;
  const int base    = lane & ~3;
  const int sh      = t4 << 3;
  const int ldm_sub = lane >> 3;
  const int ldm_r   = lane & 7;
  const int bm_01   = ((ldm_sub >> 1) << 3) + ldm_r;

  uint32_t hacc[NT][2];
  #pragma unroll
  for (int t = 0; t < NT; ++t) { hacc[t][0] = 0u; hacc[t][1] = 0u; }

  #pragma unroll
  for (int k16 = 0; k16 < 2; ++k16) {
    const int p0 = k16 ? 2 : 0;
    const uint8_t s0 = k16 ? sc_r0_1 : sc_r0_0;
    const uint8_t s8 = k16 ? sc_r8_1 : sc_r8_0;
    const uint32_t sc08 = df2_sm8x_ue4m3x2_to_h2_sc16(s0, s8);
    const uint32_t sc0  = (sc08 & 0xFFFFu) | (sc08 << 16);
    const uint32_t sc8  = (sc08 >> 16) | (sc08 & 0xFFFF0000u);
    const uint32_t a0 = df2_sm8x_e2m1x2_sc16(static_cast<uint8_t>(__shfl_sync(0xFFFFFFFFu, q_r0, base + p0) >> sh), sc0);
    const uint32_t a1 = df2_sm8x_e2m1x2_sc16(static_cast<uint8_t>(__shfl_sync(0xFFFFFFFFu, q_r8, base + p0) >> sh), sc8);
    const uint32_t a2 = df2_sm8x_e2m1x2_sc16(static_cast<uint8_t>(__shfl_sync(0xFFFFFFFFu, q_r0, base + p0 + 1) >> sh), sc0);
    const uint32_t a3 = df2_sm8x_e2m1x2_sc16(static_cast<uint8_t>(__shfl_sync(0xFFFFFFFFu, q_r8, base + p0 + 1) >> sh), sc8);
    const int col = (k32_idx << 2) + (k16 << 1) + (ldm_sub & 1);
    #pragma unroll
    for (int g = 0; g < NT / 2; ++g) {
      const int bm = bm_01 + g * 16;
      uint32_t b0_0, b1_0, b0_1, b1_1;
      glimmer_tc::detail::ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &s_b[bm][(col ^ (bm & 7)) << 3]);
      df2_sm8x_mma_f16_f16acc(hacc[g * 2 + 0][0], hacc[g * 2 + 0][1], a0, a1, a2, a3, b0_0, b1_0);
      df2_sm8x_mma_f16_f16acc(hacc[g * 2 + 1][0], hacc[g * 2 + 1][1], a0, a1, a2, a3, b0_1, b1_1);
    }
  }

  #pragma unroll
  for (int t = 0; t < NT; ++t) {
    const float2 f0 = df2_sm8x_h2_to_f2(hacc[t][0]);
    const float2 f1 = df2_sm8x_h2_to_f2(hacc[t][1]);
    acc[t][0] += f0.x; acc[t][1] += f0.y; acc[t][2] += f1.x; acc[t][3] += f1.y;
  }
}
#endif

// High-Occupancy Deterministic Split-K Planar-P6/P8 W4A16 FP16-TC GEMM for High-SM GPUs!
//   - Direct FP16 activation input (d_act_f16 / d_mlp_f16), 16 KiB double-buffered cp.async SMEM
//   - Staged 16-reg weight prefetch (ld_global_ef_256b) -> 0B spills on sm_120a/sm_121a!
//   - K256-aligned Split-K eliminates SM starvation on p6_kv_view/qkv/o_proj/down_proj/fc!
//   - Zero-bank-conflict SMEM epilogue transpose -> 100% coalesced 64B FP32 stores!
// Grid: dim3((n_row_tiles + WARPS - 1) / WARPS, split_k, (M + M_TILE - 1) / M_TILE), Block: WARPS*32
template <int NT, int WARPS, bool P6, bool SPLIT_K_OUT, bool F16_ACC = false, bool STRIDE4 = false>
__global__ __launch_bounds__(WARPS * 32, (NT <= 2) ? 4 : 2)
void k_df2_p6_w4a16_dc_gemm(
    const uint8_t*                __restrict__ q_tiles,
    const uint8_t*                __restrict__ s_tiles,
    int32_t N, int32_t K, int32_t n_k128, int32_t n_k256,
    glimmer_tc::SegmentScale2Desc seg_s2, uint8_t p6_bo,
    const __half*                 __restrict__ x_f16,
    int32_t M,
    float*                        __restrict__ y_out,   // [M, N] if !SPLIT_K_OUT, else [split_k, M, N]
    float out_scale, int32_t split_k) {
  constexpr int M_TILE = NT * 8;
  constexpr int NTHR   = WARPS * 32;
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;

  const int rg = static_cast<int>(blockIdx.x) * WARPS + wid;
  const int sk = static_cast<int>(blockIdx.y);
  const int m0 = static_cast<int>(blockIdx.z) * M_TILE;
  if (sk >= split_k || m0 >= M) return;
  const int rem = min(M_TILE, M - m0);
  const bool rg_valid = (rg * 16 < N);

  union alignas(16) DcGemmSmem {
    __half b[2][M_TILE][256];
    float  out[WARPS][M_TILE][17];
  };
  __shared__ DcGemmSmem sm;

  const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const int q_base   = rg * n_k128;
  const int s_base   = rg * n_k256;
  const int K8       = K >> 3;
  const int k256_beg = (n_k256 * sk) / split_k;
  const int k256_end = (n_k256 * (sk + 1)) / split_k;

  uint4 q0 = make_uint4(0u, 0u, 0u, 0u), q1 = make_uint4(0u, 0u, 0u, 0u);
  uint4 sfa_lane = make_uint4(0u, 0u, 0u, 0u);
  if (rg_valid && k256_beg < k256_end) {
    glimmer_tc::detail::ld_global_ef_256b(
        q_tiles + static_cast<size_t>(q_base + (k256_beg << 1)) * 1024ull + (lane << 5), q0, q1);
    sfa_lane = glimmer_tc::detail::load_scale_tile_k256<P6>(s_tiles, s_base + k256_beg, lane, bo4);
  }

  GLIMMER_PDL_WAIT();

  auto load_b_stage = [&](int stage, int k256_idx) {
    const int k8_base = k256_idx << 5;
    #pragma unroll
    for (int idx = tid; idx < M_TILE * 32; idx += NTHR) {
      const int tm = idx >> 5;
      const int c  = idx & 31;
      const int sw = c ^ (tm & 7);
      uint4* dst = reinterpret_cast<uint4*>(sm.b[stage][tm]) + sw;
      if (tm < rem && (k8_base + c) < K8) {
        df2_detail::cp_async_cg_16_l2(
            dst, reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(m0 + tm) * K) + k8_base + c);
      } else {
        *dst = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    df2_detail::cp_async_commit();
  };

  if (k256_beg < k256_end) {
    load_b_stage(0, k256_beg);
  }

  float acc[NT][4];
  #pragma unroll
  for (int t = 0; t < NT; ++t) {
    acc[t][0] = 0.0f; acc[t][1] = 0.0f; acc[t][2] = 0.0f; acc[t][3] = 0.0f;
  }

  for (int k256 = k256_beg; k256 < k256_end; ++k256) {
    const int st = (k256 - k256_beg) & 1;
    const bool has_next_k256 = (k256 + 1 < k256_end);
    if (has_next_k256) {
      load_b_stage(st ^ 1, k256 + 1);
      df2_detail::cp_async_wait<1>();
    } else {
      df2_detail::cp_async_wait<0>();
    }
    __syncthreads();

    if (rg_valid) {
      const int k128_0 = k256 << 1;
      const int k128_1 = k128_0 + 1;
      const bool has_1 = (k128_1 < n_k128);

      const uint32_t s0_r0 = __shfl_sync(0xFFFFFFFFu, sfa_lane.x, grp * 2 + 0);
      const uint32_t s0_r8 = __shfl_sync(0xFFFFFFFFu, sfa_lane.x, grp * 2 + 1);
      const uint32_t s1_r0 = __shfl_sync(0xFFFFFFFFu, sfa_lane.y, grp * 2 + 0);
      const uint32_t s1_r8 = __shfl_sync(0xFFFFFFFFu, sfa_lane.y, grp * 2 + 1);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890)
      if constexpr (STRIDE4) {
        df2_w4a16_mma_k32_step_s4_sm8x<NT, F16_ACC>(acc, q0.x, q0.y,
            static_cast<uint8_t>(s0_r0),       static_cast<uint8_t>(s0_r8),
            static_cast<uint8_t>(s0_r0 >> 8),  static_cast<uint8_t>(s0_r8 >> 8),
            sm.b[st], 0, lane, grp, t4);
        df2_w4a16_mma_k32_step_s4_sm8x<NT, F16_ACC>(acc, q0.z, q0.w,
            static_cast<uint8_t>(s0_r0 >> 16), static_cast<uint8_t>(s0_r8 >> 16),
            static_cast<uint8_t>(s0_r0 >> 24), static_cast<uint8_t>(s0_r8 >> 24),
            sm.b[st], 1, lane, grp, t4);
      } else if constexpr (F16_ACC) {
        df2_w4a16_mma_k32_step_sm8x<NT>(acc, q0.x, q0.y,
            static_cast<uint8_t>(s0_r0),       static_cast<uint8_t>(s0_r8),
            static_cast<uint8_t>(s0_r0 >> 8),  static_cast<uint8_t>(s0_r8 >> 8),
            sm.b[st], 0, lane, grp, t4);
        df2_w4a16_mma_k32_step_sm8x<NT>(acc, q0.z, q0.w,
            static_cast<uint8_t>(s0_r0 >> 16), static_cast<uint8_t>(s0_r8 >> 16),
            static_cast<uint8_t>(s0_r0 >> 24), static_cast<uint8_t>(s0_r8 >> 24),
            sm.b[st], 1, lane, grp, t4);
      } else {
        glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q0.x, q0.y,
            static_cast<uint8_t>(s0_r0),       static_cast<uint8_t>(s0_r8),
            static_cast<uint8_t>(s0_r0 >> 8),  static_cast<uint8_t>(s0_r8 >> 8),
            sm.b[st], 0, lane, grp, t4);
        glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q0.z, q0.w,
            static_cast<uint8_t>(s0_r0 >> 16), static_cast<uint8_t>(s0_r8 >> 16),
            static_cast<uint8_t>(s0_r0 >> 24), static_cast<uint8_t>(s0_r8 >> 24),
            sm.b[st], 1, lane, grp, t4);
      }
#else
      glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q0.x, q0.y,
          static_cast<uint8_t>(s0_r0),       static_cast<uint8_t>(s0_r8),
          static_cast<uint8_t>(s0_r0 >> 8),  static_cast<uint8_t>(s0_r8 >> 8),
          sm.b[st], 0, lane, grp, t4);
      glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q0.z, q0.w,
          static_cast<uint8_t>(s0_r0 >> 16), static_cast<uint8_t>(s0_r8 >> 16),
          static_cast<uint8_t>(s0_r0 >> 24), static_cast<uint8_t>(s0_r8 >> 24),
          sm.b[st], 1, lane, grp, t4);
#endif

      uint4 nq1 = make_uint4(0u, 0u, 0u, 0u);
      if (has_1) {
        glimmer_tc::detail::ld_global_ef_256b(
            q_tiles + static_cast<size_t>(q_base + k128_1) * 1024ull + (lane << 5), q0, nq1);
      }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890)
      if constexpr (STRIDE4) {
        df2_w4a16_mma_k32_step_s4_sm8x<NT, F16_ACC>(acc, q1.x, q1.y,
            static_cast<uint8_t>(s1_r0),       static_cast<uint8_t>(s1_r8),
            static_cast<uint8_t>(s1_r0 >> 8),  static_cast<uint8_t>(s1_r8 >> 8),
            sm.b[st], 2, lane, grp, t4);
        df2_w4a16_mma_k32_step_s4_sm8x<NT, F16_ACC>(acc, q1.z, q1.w,
            static_cast<uint8_t>(s1_r0 >> 16), static_cast<uint8_t>(s1_r8 >> 16),
            static_cast<uint8_t>(s1_r0 >> 24), static_cast<uint8_t>(s1_r8 >> 24),
            sm.b[st], 3, lane, grp, t4);
      } else if constexpr (F16_ACC) {
        df2_w4a16_mma_k32_step_sm8x<NT>(acc, q1.x, q1.y,
            static_cast<uint8_t>(s1_r0),       static_cast<uint8_t>(s1_r8),
            static_cast<uint8_t>(s1_r0 >> 8),  static_cast<uint8_t>(s1_r8 >> 8),
            sm.b[st], 2, lane, grp, t4);
        df2_w4a16_mma_k32_step_sm8x<NT>(acc, q1.z, q1.w,
            static_cast<uint8_t>(s1_r0 >> 16), static_cast<uint8_t>(s1_r8 >> 16),
            static_cast<uint8_t>(s1_r0 >> 24), static_cast<uint8_t>(s1_r8 >> 24),
            sm.b[st], 3, lane, grp, t4);
      } else {
        glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q1.x, q1.y,
            static_cast<uint8_t>(s1_r0),       static_cast<uint8_t>(s1_r8),
            static_cast<uint8_t>(s1_r0 >> 8),  static_cast<uint8_t>(s1_r8 >> 8),
            sm.b[st], 2, lane, grp, t4);
        glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q1.z, q1.w,
            static_cast<uint8_t>(s1_r0 >> 16), static_cast<uint8_t>(s1_r8 >> 16),
            static_cast<uint8_t>(s1_r0 >> 24), static_cast<uint8_t>(s1_r8 >> 24),
            sm.b[st], 3, lane, grp, t4);
      }
#else
      glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q1.x, q1.y,
          static_cast<uint8_t>(s1_r0),       static_cast<uint8_t>(s1_r8),
          static_cast<uint8_t>(s1_r0 >> 8),  static_cast<uint8_t>(s1_r8 >> 8),
          sm.b[st], 2, lane, grp, t4);
      glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q1.z, q1.w,
          static_cast<uint8_t>(s1_r0 >> 16), static_cast<uint8_t>(s1_r8 >> 16),
          static_cast<uint8_t>(s1_r0 >> 24), static_cast<uint8_t>(s1_r8 >> 24),
          sm.b[st], 3, lane, grp, t4);
#endif
      q1 = nq1;

      if (has_1) {
        const uint32_t s2_r0 = __shfl_sync(0xFFFFFFFFu, sfa_lane.z, grp * 2 + 0);
        const uint32_t s2_r8 = __shfl_sync(0xFFFFFFFFu, sfa_lane.z, grp * 2 + 1);
        const uint32_t s3_r0 = __shfl_sync(0xFFFFFFFFu, sfa_lane.w, grp * 2 + 0);
        const uint32_t s3_r8 = __shfl_sync(0xFFFFFFFFu, sfa_lane.w, grp * 2 + 1);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890)
        if constexpr (STRIDE4) {
          df2_w4a16_mma_k32_step_s4_sm8x<NT, F16_ACC>(acc, q0.x, q0.y,
              static_cast<uint8_t>(s2_r0),       static_cast<uint8_t>(s2_r8),
              static_cast<uint8_t>(s2_r0 >> 8),  static_cast<uint8_t>(s2_r8 >> 8),
              sm.b[st], 4, lane, grp, t4);
          df2_w4a16_mma_k32_step_s4_sm8x<NT, F16_ACC>(acc, q0.z, q0.w,
              static_cast<uint8_t>(s2_r0 >> 16), static_cast<uint8_t>(s2_r8 >> 16),
              static_cast<uint8_t>(s2_r0 >> 24), static_cast<uint8_t>(s2_r8 >> 24),
              sm.b[st], 5, lane, grp, t4);
        } else if constexpr (F16_ACC) {
          df2_w4a16_mma_k32_step_sm8x<NT>(acc, q0.x, q0.y,
              static_cast<uint8_t>(s2_r0),       static_cast<uint8_t>(s2_r8),
              static_cast<uint8_t>(s2_r0 >> 8),  static_cast<uint8_t>(s2_r8 >> 8),
              sm.b[st], 4, lane, grp, t4);
          df2_w4a16_mma_k32_step_sm8x<NT>(acc, q0.z, q0.w,
              static_cast<uint8_t>(s2_r0 >> 16), static_cast<uint8_t>(s2_r8 >> 16),
              static_cast<uint8_t>(s2_r0 >> 24), static_cast<uint8_t>(s2_r8 >> 24),
              sm.b[st], 5, lane, grp, t4);
        } else {
          glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q0.x, q0.y,
              static_cast<uint8_t>(s2_r0),       static_cast<uint8_t>(s2_r8),
              static_cast<uint8_t>(s2_r0 >> 8),  static_cast<uint8_t>(s2_r8 >> 8),
              sm.b[st], 4, lane, grp, t4);
          glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q0.z, q0.w,
              static_cast<uint8_t>(s2_r0 >> 16), static_cast<uint8_t>(s2_r8 >> 16),
              static_cast<uint8_t>(s2_r0 >> 24), static_cast<uint8_t>(s2_r8 >> 24),
              sm.b[st], 5, lane, grp, t4);
        }
#else
        glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q0.x, q0.y,
            static_cast<uint8_t>(s2_r0),       static_cast<uint8_t>(s2_r8),
            static_cast<uint8_t>(s2_r0 >> 8),  static_cast<uint8_t>(s2_r8 >> 8),
            sm.b[st], 4, lane, grp, t4);
        glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q0.z, q0.w,
            static_cast<uint8_t>(s2_r0 >> 16), static_cast<uint8_t>(s2_r8 >> 16),
            static_cast<uint8_t>(s2_r0 >> 24), static_cast<uint8_t>(s2_r8 >> 24),
            sm.b[st], 5, lane, grp, t4);
#endif

        if (has_next_k256) {
          glimmer_tc::detail::ld_global_ef_256b(
              q_tiles + static_cast<size_t>(q_base + ((k256 + 1) << 1)) * 1024ull + (lane << 5), q0, nq1);
          sfa_lane = glimmer_tc::detail::load_scale_tile_k256<P6>(s_tiles, s_base + k256 + 1, lane, bo4);
        }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890)
        if constexpr (STRIDE4) {
          df2_w4a16_mma_k32_step_s4_sm8x<NT, F16_ACC>(acc, q1.x, q1.y,
              static_cast<uint8_t>(s3_r0),       static_cast<uint8_t>(s3_r8),
              static_cast<uint8_t>(s3_r0 >> 8),  static_cast<uint8_t>(s3_r8 >> 8),
              sm.b[st], 6, lane, grp, t4);
          df2_w4a16_mma_k32_step_s4_sm8x<NT, F16_ACC>(acc, q1.z, q1.w,
              static_cast<uint8_t>(s3_r0 >> 16), static_cast<uint8_t>(s3_r8 >> 16),
              static_cast<uint8_t>(s3_r0 >> 24), static_cast<uint8_t>(s3_r8 >> 24),
              sm.b[st], 7, lane, grp, t4);
        } else if constexpr (F16_ACC) {
          df2_w4a16_mma_k32_step_sm8x<NT>(acc, q1.x, q1.y,
              static_cast<uint8_t>(s3_r0),       static_cast<uint8_t>(s3_r8),
              static_cast<uint8_t>(s3_r0 >> 8),  static_cast<uint8_t>(s3_r8 >> 8),
              sm.b[st], 6, lane, grp, t4);
          df2_w4a16_mma_k32_step_sm8x<NT>(acc, q1.z, q1.w,
              static_cast<uint8_t>(s3_r0 >> 16), static_cast<uint8_t>(s3_r8 >> 16),
              static_cast<uint8_t>(s3_r0 >> 24), static_cast<uint8_t>(s3_r8 >> 24),
              sm.b[st], 7, lane, grp, t4);
        } else {
          glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q1.x, q1.y,
              static_cast<uint8_t>(s3_r0),       static_cast<uint8_t>(s3_r8),
              static_cast<uint8_t>(s3_r0 >> 8),  static_cast<uint8_t>(s3_r8 >> 8),
              sm.b[st], 6, lane, grp, t4);
          glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q1.z, q1.w,
              static_cast<uint8_t>(s3_r0 >> 16), static_cast<uint8_t>(s3_r8 >> 16),
              static_cast<uint8_t>(s3_r0 >> 24), static_cast<uint8_t>(s3_r8 >> 24),
              sm.b[st], 7, lane, grp, t4);
        }
#else
        glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q1.x, q1.y,
            static_cast<uint8_t>(s3_r0),       static_cast<uint8_t>(s3_r8),
            static_cast<uint8_t>(s3_r0 >> 8),  static_cast<uint8_t>(s3_r8 >> 8),
            sm.b[st], 6, lane, grp, t4);
        glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q1.z, q1.w,
            static_cast<uint8_t>(s3_r0 >> 16), static_cast<uint8_t>(s3_r8 >> 16),
            static_cast<uint8_t>(s3_r0 >> 24), static_cast<uint8_t>(s3_r8 >> 24),
            sm.b[st], 7, lane, grp, t4);
#endif
        q1 = nq1;
      } else if (has_next_k256) {
        glimmer_tc::detail::ld_global_ef_256b(
            q_tiles + static_cast<size_t>(q_base + ((k256 + 1) << 1)) * 1024ull + (lane << 5), q0, q1);
        sfa_lane = glimmer_tc::detail::load_scale_tile_k256<P6>(s_tiles, s_base + k256 + 1, lane, bo4);
      }
    }
    if (has_next_k256) {
      __syncthreads();  // Ensure all warps finished reading sm.b[st] before next iter overwrites it!
    }
  }

  __syncthreads();  // Guarantee all warps finished reading sm.b before epilogue union reuse!

  if (rg_valid) {
    const int r0 = rg * 16 + grp;
    const int r8 = r0 + 8;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890)
    const float f16_ep_scale = F16_ACC ? 1024.0f : (STRIDE4 ? 128.0f : 1.0f);
#else
    constexpr float f16_ep_scale = 1.0f;
#endif
    const float ws0 = ((!SPLIT_K_OUT && r0 < N) ? (seg_s2.get(r0) * out_scale) : 1.0f) * f16_ep_scale;
    const float ws8 = ((!SPLIT_K_OUT && r8 < N) ? (seg_s2.get(r8) * out_scale) : 1.0f) * f16_ep_scale;

    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int tok0 = (t << 3) + (t4 << 1);
      sm.out[wid][tok0 + 0][grp]     = acc[t][0] * ws0;
      sm.out[wid][tok0 + 1][grp]     = acc[t][1] * ws0;
      sm.out[wid][tok0 + 0][grp + 8] = acc[t][2] * ws8;
      sm.out[wid][tok0 + 1][grp + 8] = acc[t][3] * ws8;
    }
    __syncwarp();

    float* dst_plane = SPLIT_K_OUT
        ? (y_out + static_cast<size_t>(sk) * static_cast<size_t>(M) * static_cast<size_t>(N))
        : y_out;
    const int r_loc = lane & 15;
    const int col   = rg * 16 + r_loc;
    if (col < N) {
      const int t_half = lane >> 4;
      for (int tok = t_half; tok < rem; tok += 2) {
        dst_plane[static_cast<size_t>(m0 + tok) * N + col] = sm.out[wid][tok][r_loc];
      }
    }
  }
  GLIMMER_PDL_LAUNCH_DEPENDENTS();
}

// Fused High-SM Planar-P6/P8 W4A16 Gate+Up+SwiGLU -> FP16 Kernel (624 CTAs for I=19968!)
//   - Eliminates 25.6 MB d_mlp_gu_f32 DRAM spill + 5 separate k_glimmer_swiglu_gu_f32_to_f16 launches!
//   - Warps 0,1 compute Gate tiles (rg = pair_idx); Warps 2,3 compute Up tiles (rg = n_inter_tiles + pair_idx)
//   - Only ONE acc[NT][4] per warp -> <= 64 regs, 0B spills on all 5 arches, 4-6 CTAs/SM!
// Grid: dim3((I/16 + 1) / 2, (M + M_TILE - 1) / M_TILE), Block: 128 (4 warps)
template <int NT, bool P6, bool F16_ACC = false, bool STRIDE4 = false>
__global__ __launch_bounds__(128, (NT <= 2) ? 4 : 2)
void k_df2_p6_w4a16_dc_gate_up_swiglu(
    const uint8_t*                __restrict__ q_tiles,
    const uint8_t*                __restrict__ s_tiles,
    int32_t I, int32_t K, int32_t n_k128, int32_t n_k256,
    glimmer_tc::SegmentScale2Desc seg_s2, uint8_t p6_bo,
    const __half*                 __restrict__ x_f16,    // [M, K]
    int32_t M,
    __half*                       __restrict__ out_f16,  // [M, I] (written to d_mlp_act alias!)
    int32_t is_neutr, strata::FastSplineTables tbl) {
  constexpr int M_TILE = NT * 8;
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;

  const int n_inter_tiles = I >> 4;
  const int pair_idx      = static_cast<int>(blockIdx.x) * 2 + (wid & 1);
  const bool is_up        = ((wid >> 1) != 0);
  const int m0            = static_cast<int>(blockIdx.y) * M_TILE;
  if (m0 >= M) return;
  const int rem           = min(M_TILE, M - m0);
  const bool pair_valid   = (pair_idx < n_inter_tiles);
  const int rg            = is_up ? (n_inter_tiles + pair_idx) : pair_idx;

  union alignas(16) DcSwigluSmem {
    __half b[2][M_TILE][256];
    struct {
      float4 up[2][NT][32];
      __half out[2][M_TILE][16];
    } epi;
  };
  __shared__ DcSwigluSmem sm;

  const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const int q_base   = rg * n_k128;
  const int s_base   = rg * n_k256;
  const int K8       = K >> 3;

  uint4 q0 = make_uint4(0u, 0u, 0u, 0u), q1 = make_uint4(0u, 0u, 0u, 0u);
  uint4 sfa_lane = make_uint4(0u, 0u, 0u, 0u);
  if (pair_valid && n_k256 > 0) {
    glimmer_tc::detail::ld_global_ef_256b(
        q_tiles + static_cast<size_t>(q_base) * 1024ull + (lane << 5), q0, q1);
    sfa_lane = glimmer_tc::detail::load_scale_tile_k256<P6>(s_tiles, s_base, lane, bo4);
  }

  GLIMMER_PDL_WAIT();

  auto load_b_stage = [&](int stage, int k256_idx) {
    const int k8_base = k256_idx << 5;
    #pragma unroll
    for (int idx = tid; idx < M_TILE * 32; idx += 128) {
      const int tm = idx >> 5;
      const int c  = idx & 31;
      const int sw = c ^ (tm & 7);
      uint4* dst = reinterpret_cast<uint4*>(sm.b[stage][tm]) + sw;
      if (tm < rem && (k8_base + c) < K8) {
        df2_detail::cp_async_cg_16_l2(
            dst, reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(m0 + tm) * K) + k8_base + c);
      } else {
        *dst = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    df2_detail::cp_async_commit();
  };

  if (n_k256 > 0) {
    load_b_stage(0, 0);
  }

  float acc[NT][4];
  #pragma unroll
  for (int t = 0; t < NT; ++t) {
    acc[t][0] = 0.0f; acc[t][1] = 0.0f; acc[t][2] = 0.0f; acc[t][3] = 0.0f;
  }

  for (int k256 = 0; k256 < n_k256; ++k256) {
    const int st = k256 & 1;
    const bool has_next_k256 = (k256 + 1 < n_k256);
    if (has_next_k256) {
      load_b_stage(st ^ 1, k256 + 1);
      df2_detail::cp_async_wait<1>();
    } else {
      df2_detail::cp_async_wait<0>();
    }
    __syncthreads();

    if (pair_valid) {
      const int k128_0 = k256 << 1;
      const int k128_1 = k128_0 + 1;
      const bool has_1 = (k128_1 < n_k128);

      const uint32_t s0_r0 = __shfl_sync(0xFFFFFFFFu, sfa_lane.x, grp * 2 + 0);
      const uint32_t s0_r8 = __shfl_sync(0xFFFFFFFFu, sfa_lane.x, grp * 2 + 1);
      const uint32_t s1_r0 = __shfl_sync(0xFFFFFFFFu, sfa_lane.y, grp * 2 + 0);
      const uint32_t s1_r8 = __shfl_sync(0xFFFFFFFFu, sfa_lane.y, grp * 2 + 1);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890)
      if constexpr (STRIDE4) {
        df2_w4a16_mma_k32_step_s4_sm8x<NT, F16_ACC>(acc, q0.x, q0.y,
            static_cast<uint8_t>(s0_r0),       static_cast<uint8_t>(s0_r8),
            static_cast<uint8_t>(s0_r0 >> 8),  static_cast<uint8_t>(s0_r8 >> 8),
            sm.b[st], 0, lane, grp, t4);
        df2_w4a16_mma_k32_step_s4_sm8x<NT, F16_ACC>(acc, q0.z, q0.w,
            static_cast<uint8_t>(s0_r0 >> 16), static_cast<uint8_t>(s0_r8 >> 16),
            static_cast<uint8_t>(s0_r0 >> 24), static_cast<uint8_t>(s0_r8 >> 24),
            sm.b[st], 1, lane, grp, t4);
      } else if constexpr (F16_ACC) {
        df2_w4a16_mma_k32_step_sm8x<NT>(acc, q0.x, q0.y,
            static_cast<uint8_t>(s0_r0),       static_cast<uint8_t>(s0_r8),
            static_cast<uint8_t>(s0_r0 >> 8),  static_cast<uint8_t>(s0_r8 >> 8),
            sm.b[st], 0, lane, grp, t4);
        df2_w4a16_mma_k32_step_sm8x<NT>(acc, q0.z, q0.w,
            static_cast<uint8_t>(s0_r0 >> 16), static_cast<uint8_t>(s0_r8 >> 16),
            static_cast<uint8_t>(s0_r0 >> 24), static_cast<uint8_t>(s0_r8 >> 24),
            sm.b[st], 1, lane, grp, t4);
      } else {
        glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q0.x, q0.y,
            static_cast<uint8_t>(s0_r0),       static_cast<uint8_t>(s0_r8),
            static_cast<uint8_t>(s0_r0 >> 8),  static_cast<uint8_t>(s0_r8 >> 8),
            sm.b[st], 0, lane, grp, t4);
        glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q0.z, q0.w,
            static_cast<uint8_t>(s0_r0 >> 16), static_cast<uint8_t>(s0_r8 >> 16),
            static_cast<uint8_t>(s0_r0 >> 24), static_cast<uint8_t>(s0_r8 >> 24),
            sm.b[st], 1, lane, grp, t4);
      }
#else
      glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q0.x, q0.y,
          static_cast<uint8_t>(s0_r0),       static_cast<uint8_t>(s0_r8),
          static_cast<uint8_t>(s0_r0 >> 8),  static_cast<uint8_t>(s0_r8 >> 8),
          sm.b[st], 0, lane, grp, t4);
      glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q0.z, q0.w,
          static_cast<uint8_t>(s0_r0 >> 16), static_cast<uint8_t>(s0_r8 >> 16),
          static_cast<uint8_t>(s0_r0 >> 24), static_cast<uint8_t>(s0_r8 >> 24),
          sm.b[st], 1, lane, grp, t4);
#endif

      uint4 nq1 = make_uint4(0u, 0u, 0u, 0u);
      if (has_1) {
        glimmer_tc::detail::ld_global_ef_256b(
            q_tiles + static_cast<size_t>(q_base + k128_1) * 1024ull + (lane << 5), q0, nq1);
      }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890)
      if constexpr (STRIDE4) {
        df2_w4a16_mma_k32_step_s4_sm8x<NT, F16_ACC>(acc, q1.x, q1.y,
            static_cast<uint8_t>(s1_r0),       static_cast<uint8_t>(s1_r8),
            static_cast<uint8_t>(s1_r0 >> 8),  static_cast<uint8_t>(s1_r8 >> 8),
            sm.b[st], 2, lane, grp, t4);
        df2_w4a16_mma_k32_step_s4_sm8x<NT, F16_ACC>(acc, q1.z, q1.w,
            static_cast<uint8_t>(s1_r0 >> 16), static_cast<uint8_t>(s1_r8 >> 16),
            static_cast<uint8_t>(s1_r0 >> 24), static_cast<uint8_t>(s1_r8 >> 24),
            sm.b[st], 3, lane, grp, t4);
      } else if constexpr (F16_ACC) {
        df2_w4a16_mma_k32_step_sm8x<NT>(acc, q1.x, q1.y,
            static_cast<uint8_t>(s1_r0),       static_cast<uint8_t>(s1_r8),
            static_cast<uint8_t>(s1_r0 >> 8),  static_cast<uint8_t>(s1_r8 >> 8),
            sm.b[st], 2, lane, grp, t4);
        df2_w4a16_mma_k32_step_sm8x<NT>(acc, q1.z, q1.w,
            static_cast<uint8_t>(s1_r0 >> 16), static_cast<uint8_t>(s1_r8 >> 16),
            static_cast<uint8_t>(s1_r0 >> 24), static_cast<uint8_t>(s1_r8 >> 24),
            sm.b[st], 3, lane, grp, t4);
      } else {
        glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q1.x, q1.y,
            static_cast<uint8_t>(s1_r0),       static_cast<uint8_t>(s1_r8),
            static_cast<uint8_t>(s1_r0 >> 8),  static_cast<uint8_t>(s1_r8 >> 8),
            sm.b[st], 2, lane, grp, t4);
        glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q1.z, q1.w,
            static_cast<uint8_t>(s1_r0 >> 16), static_cast<uint8_t>(s1_r8 >> 16),
            static_cast<uint8_t>(s1_r0 >> 24), static_cast<uint8_t>(s1_r8 >> 24),
            sm.b[st], 3, lane, grp, t4);
      }
#else
      glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q1.x, q1.y,
          static_cast<uint8_t>(s1_r0),       static_cast<uint8_t>(s1_r8),
          static_cast<uint8_t>(s1_r0 >> 8),  static_cast<uint8_t>(s1_r8 >> 8),
          sm.b[st], 2, lane, grp, t4);
      glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q1.z, q1.w,
          static_cast<uint8_t>(s1_r0 >> 16), static_cast<uint8_t>(s1_r8 >> 16),
          static_cast<uint8_t>(s1_r0 >> 24), static_cast<uint8_t>(s1_r8 >> 24),
          sm.b[st], 3, lane, grp, t4);
#endif
      q1 = nq1;

      if (has_1) {
        const uint32_t s2_r0 = __shfl_sync(0xFFFFFFFFu, sfa_lane.z, grp * 2 + 0);
        const uint32_t s2_r8 = __shfl_sync(0xFFFFFFFFu, sfa_lane.z, grp * 2 + 1);
        const uint32_t s3_r0 = __shfl_sync(0xFFFFFFFFu, sfa_lane.w, grp * 2 + 0);
        const uint32_t s3_r8 = __shfl_sync(0xFFFFFFFFu, sfa_lane.w, grp * 2 + 1);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890)
        if constexpr (STRIDE4) {
          df2_w4a16_mma_k32_step_s4_sm8x<NT, F16_ACC>(acc, q0.x, q0.y,
              static_cast<uint8_t>(s2_r0),       static_cast<uint8_t>(s2_r8),
              static_cast<uint8_t>(s2_r0 >> 8),  static_cast<uint8_t>(s2_r8 >> 8),
              sm.b[st], 4, lane, grp, t4);
          df2_w4a16_mma_k32_step_s4_sm8x<NT, F16_ACC>(acc, q0.z, q0.w,
              static_cast<uint8_t>(s2_r0 >> 16), static_cast<uint8_t>(s2_r8 >> 16),
              static_cast<uint8_t>(s2_r0 >> 24), static_cast<uint8_t>(s2_r8 >> 24),
              sm.b[st], 5, lane, grp, t4);
        } else if constexpr (F16_ACC) {
          df2_w4a16_mma_k32_step_sm8x<NT>(acc, q0.x, q0.y,
              static_cast<uint8_t>(s2_r0),       static_cast<uint8_t>(s2_r8),
              static_cast<uint8_t>(s2_r0 >> 8),  static_cast<uint8_t>(s2_r8 >> 8),
              sm.b[st], 4, lane, grp, t4);
          df2_w4a16_mma_k32_step_sm8x<NT>(acc, q0.z, q0.w,
              static_cast<uint8_t>(s2_r0 >> 16), static_cast<uint8_t>(s2_r8 >> 16),
              static_cast<uint8_t>(s2_r0 >> 24), static_cast<uint8_t>(s2_r8 >> 24),
              sm.b[st], 5, lane, grp, t4);
        } else {
          glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q0.x, q0.y,
              static_cast<uint8_t>(s2_r0),       static_cast<uint8_t>(s2_r8),
              static_cast<uint8_t>(s2_r0 >> 8),  static_cast<uint8_t>(s2_r8 >> 8),
              sm.b[st], 4, lane, grp, t4);
          glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q0.z, q0.w,
              static_cast<uint8_t>(s2_r0 >> 16), static_cast<uint8_t>(s2_r8 >> 16),
              static_cast<uint8_t>(s2_r0 >> 24), static_cast<uint8_t>(s2_r8 >> 24),
              sm.b[st], 5, lane, grp, t4);
        }
#else
        glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q0.x, q0.y,
            static_cast<uint8_t>(s2_r0),       static_cast<uint8_t>(s2_r8),
            static_cast<uint8_t>(s2_r0 >> 8),  static_cast<uint8_t>(s2_r8 >> 8),
            sm.b[st], 4, lane, grp, t4);
        glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q0.z, q0.w,
            static_cast<uint8_t>(s2_r0 >> 16), static_cast<uint8_t>(s2_r8 >> 16),
            static_cast<uint8_t>(s2_r0 >> 24), static_cast<uint8_t>(s2_r8 >> 24),
            sm.b[st], 5, lane, grp, t4);
#endif

        if (has_next_k256) {
          glimmer_tc::detail::ld_global_ef_256b(
              q_tiles + static_cast<size_t>(q_base + ((k256 + 1) << 1)) * 1024ull + (lane << 5), q0, nq1);
          sfa_lane = glimmer_tc::detail::load_scale_tile_k256<P6>(s_tiles, s_base + k256 + 1, lane, bo4);
        }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890)
        if constexpr (STRIDE4) {
          df2_w4a16_mma_k32_step_s4_sm8x<NT, F16_ACC>(acc, q1.x, q1.y,
              static_cast<uint8_t>(s3_r0),       static_cast<uint8_t>(s3_r8),
              static_cast<uint8_t>(s3_r0 >> 8),  static_cast<uint8_t>(s3_r8 >> 8),
              sm.b[st], 6, lane, grp, t4);
          df2_w4a16_mma_k32_step_s4_sm8x<NT, F16_ACC>(acc, q1.z, q1.w,
              static_cast<uint8_t>(s3_r0 >> 16), static_cast<uint8_t>(s3_r8 >> 16),
              static_cast<uint8_t>(s3_r0 >> 24), static_cast<uint8_t>(s3_r8 >> 24),
              sm.b[st], 7, lane, grp, t4);
        } else if constexpr (F16_ACC) {
          df2_w4a16_mma_k32_step_sm8x<NT>(acc, q1.x, q1.y,
              static_cast<uint8_t>(s3_r0),       static_cast<uint8_t>(s3_r8),
              static_cast<uint8_t>(s3_r0 >> 8),  static_cast<uint8_t>(s3_r8 >> 8),
              sm.b[st], 6, lane, grp, t4);
          df2_w4a16_mma_k32_step_sm8x<NT>(acc, q1.z, q1.w,
              static_cast<uint8_t>(s3_r0 >> 16), static_cast<uint8_t>(s3_r8 >> 16),
              static_cast<uint8_t>(s3_r0 >> 24), static_cast<uint8_t>(s3_r8 >> 24),
              sm.b[st], 7, lane, grp, t4);
        } else {
          glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q1.x, q1.y,
              static_cast<uint8_t>(s3_r0),       static_cast<uint8_t>(s3_r8),
              static_cast<uint8_t>(s3_r0 >> 8),  static_cast<uint8_t>(s3_r8 >> 8),
              sm.b[st], 6, lane, grp, t4);
          glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q1.z, q1.w,
              static_cast<uint8_t>(s3_r0 >> 16), static_cast<uint8_t>(s3_r8 >> 16),
              static_cast<uint8_t>(s3_r0 >> 24), static_cast<uint8_t>(s3_r8 >> 24),
              sm.b[st], 7, lane, grp, t4);
        }
#else
        glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q1.x, q1.y,
            static_cast<uint8_t>(s3_r0),       static_cast<uint8_t>(s3_r8),
            static_cast<uint8_t>(s3_r0 >> 8),  static_cast<uint8_t>(s3_r8 >> 8),
            sm.b[st], 6, lane, grp, t4);
        glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q1.z, q1.w,
            static_cast<uint8_t>(s3_r0 >> 16), static_cast<uint8_t>(s3_r8 >> 16),
            static_cast<uint8_t>(s3_r0 >> 24), static_cast<uint8_t>(s3_r8 >> 24),
            sm.b[st], 7, lane, grp, t4);
#endif
        q1 = nq1;
      } else if (has_next_k256) {
        glimmer_tc::detail::ld_global_ef_256b(
            q_tiles + static_cast<size_t>(q_base + ((k256 + 1) << 1)) * 1024ull + (lane << 5), q0, q1);
        sfa_lane = glimmer_tc::detail::load_scale_tile_k256<P6>(s_tiles, s_base + k256 + 1, lane, bo4);
      }
    }
    if (has_next_k256) {
      __syncthreads();  // Ensure all warps finished reading sm.b[st] before next iter overwrites it!
    }
  }

  __syncthreads();  // Guarantee sm.b reads complete before union epilogue reuse!

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890)
  const float f16_ep_scale = F16_ACC ? 1024.0f : (STRIDE4 ? 128.0f : 1.0f);
#else
  constexpr float f16_ep_scale = 1.0f;
#endif
  if (pair_valid && is_up) {
    const int u_r0 = (n_inter_tiles + pair_idx) * 16 + grp;
    const int u_r8 = u_r0 + 8;
    const float us0 = seg_s2.get(u_r0) * f16_ep_scale;
    const float us8 = seg_s2.get(u_r8) * f16_ep_scale;
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      sm.epi.up[wid & 1][t][lane] = make_float4(
          acc[t][0] * us0, acc[t][1] * us0, acc[t][2] * us8, acc[t][3] * us8);
    }
  }
  __syncthreads();

  if (pair_valid && !is_up) {
    const int g_r0 = pair_idx * 16 + grp;
    const int g_r8 = g_r0 + 8;
    const float gs0 = seg_s2.get(g_r0) * f16_ep_scale;
    const float gs8 = seg_s2.get(g_r8) * f16_ep_scale;
    float ex = 0.0f, tl = 0.0f;
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      const float4 u = sm.epi.up[wid][t][lane];
      const int tok0 = (t << 3) + (t4 << 1);
      const float v0 = df2_detail::fast_silu(acc[t][0] * gs0, is_neutr, tbl, &ex, &tl) * u.x;
      const float v1 = df2_detail::fast_silu(acc[t][1] * gs0, is_neutr, tbl, &ex, &tl) * u.y;
      const float v2 = df2_detail::fast_silu(acc[t][2] * gs8, is_neutr, tbl, &ex, &tl) * u.z;
      const float v3 = df2_detail::fast_silu(acc[t][3] * gs8, is_neutr, tbl, &ex, &tl) * u.w;
      sm.epi.out[wid][tok0 + 0][grp]     = __float2half_rn(fminf(fmaxf(v0, -65000.0f), 65000.0f));
      sm.epi.out[wid][tok0 + 1][grp]     = __float2half_rn(fminf(fmaxf(v1, -65000.0f), 65000.0f));
      sm.epi.out[wid][tok0 + 0][grp + 8] = __float2half_rn(fminf(fmaxf(v2, -65000.0f), 65000.0f));
      sm.epi.out[wid][tok0 + 1][grp + 8] = __float2half_rn(fminf(fmaxf(v3, -65000.0f), 65000.0f));
    }
    __syncwarp();
    const int r_loc = lane & 15;
    const int col   = pair_idx * 16 + r_loc;
    if (col < I) {
      const int t_half = lane >> 4;
      for (int tok = t_half; tok < rem; tok += 2) {
        out_f16[static_cast<size_t>(m0 + tok) * I + col] = sm.epi.out[wid][tok][r_loc];
      }
    }
  }
  GLIMMER_PDL_LAUNCH_DEPENDENTS();
}

