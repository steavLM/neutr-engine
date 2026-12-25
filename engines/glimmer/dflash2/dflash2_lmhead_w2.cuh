// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/glimmer/strata_glimmer_dflash2.cuh (inside namespace glimmer).
// =============================================================================
// 5. W2/Q2 Full-202K & Shortlist LM-Head Kernels (`m16n8k16`) + Fused Top-64
//    Zero-I2F IEEE-754 FP16 Bit-Unpack (0x3C003C00u) + L2::evict_first Prefetch!
// =============================================================================
namespace w2_topk_detail {

__device__ __forceinline__ bool cand_better(
    float va, int32_t ia, float vb, int32_t ib) noexcept {
  return ::strata::dflash2_core::cand_better(va, ia, vb, ib);
}

__device__ __forceinline__ void warp_bitonic_merge32_desc(
    float& v, int32_t& id, int lane) noexcept {
  #pragma unroll
  for (int j = 16; j > 0; j >>= 1) {
    const float   ov = __shfl_xor_sync(0xFFFFFFFFu, v,  j);
    const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, id, j);
    const bool want_better = ((lane & j) == 0);
    const bool take_o = want_better
        ? cand_better(ov, oi, v, id)
        : cand_better(v, id, ov, oi);
    if (take_o) { v = ov; id = oi; }
  }
}

__device__ __forceinline__ void warp_bitonic_sort32_desc(
    float& v, int32_t& id, int lane) noexcept {
  #pragma unroll
  for (int k = 2; k <= 32; k <<= 1) {
    const bool dir_desc = ((lane & k) == 0);
    #pragma unroll
    for (int j = k >> 1; j > 0; j >>= 1) {
      const float   ov = __shfl_xor_sync(0xFFFFFFFFu, v,  j);
      const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, id, j);
      const bool want_better = (((lane & j) == 0) == dir_desc);
      const bool take_o = want_better
          ? cand_better(ov, oi, v, id)
          : cand_better(v, id, ov, oi);
      if (take_o) { v = ov; id = oi; }
    }
  }
}

// Exact 64-element warp-bitonic DESC sort: [v0(0..31), v1(32..63)]
__device__ __forceinline__ void warp_bitonic_sort64_desc(
    float& v0, int32_t& i0, float& v1, int32_t& i1, int lane) noexcept {
  warp_bitonic_sort32_desc(v0, i0, lane);
  warp_bitonic_sort32_desc(v1, i1, lane);
  const float   r1 = __shfl_sync(0xFFFFFFFFu, v1, 31 - lane);
  const int32_t j1 = __shfl_sync(0xFFFFFFFFu, i1, 31 - lane);
  if (cand_better(r1, j1, v0, i0)) {
    v1 = v0; i1 = i0;
    v0 = r1; i0 = j1;
  } else {
    v1 = r1; i1 = j1;
  }
  warp_bitonic_merge32_desc(v0, i0, lane);
  warp_bitonic_merge32_desc(v1, i1, lane);
}

// Exact 128->64 Batcher bitonic top-K merge with 1-cycle threshold early-out!
__device__ __forceinline__ void warp_top64_merge_unsorted(
    float& a0, int32_t& ia0, float& a1, int32_t& ia1,
    float nv0, int32_t ni0, float nv1, int32_t ni1,
    int k_emit, int lane) noexcept {
  const float   tv = (k_emit <= 32) ? __shfl_sync(0xFFFFFFFFu, a0, k_emit - 1)
                                    : __shfl_sync(0xFFFFFFFFu, a1, k_emit - 33);
  const int32_t ti = (k_emit <= 32) ? __shfl_sync(0xFFFFFFFFu, ia0, k_emit - 1)
                                    : __shfl_sync(0xFFFFFFFFu, ia1, k_emit - 33);
  const uint32_t hit = __ballot_sync(
      0xFFFFFFFFu, cand_better(nv0, ni0, tv, ti) || cand_better(nv1, ni1, tv, ti));
  if (hit == 0u) return;

  warp_bitonic_sort64_desc(nv0, ni0, nv1, ni1, lane);
  const float   b0  = __shfl_sync(0xFFFFFFFFu, nv1, 31 - lane);
  const int32_t ib0 = __shfl_sync(0xFFFFFFFFu, ni1, 31 - lane);
  const float   b1  = __shfl_sync(0xFFFFFFFFu, nv0, 31 - lane);
  const int32_t ib1 = __shfl_sync(0xFFFFFFFFu, ni0, 31 - lane);
  if (cand_better(b0, ib0, a0, ia0)) { a0 = b0; ia0 = ib0; }
  if (cand_better(b1, ib1, a1, ia1)) { a1 = b1; ia1 = ib1; }
  if (cand_better(a1, ia1, a0, ia0)) {
    const float   tf  = a0;  a0  = a1;  a1  = tf;
    const int32_t ti2 = ia0; ia0 = ia1; ia1 = ti2;
  }
  warp_bitonic_merge32_desc(a0, ia0, lane);
  warp_bitonic_merge32_desc(a1, ia1, lane);
}

// Exact 128->64 merge when both [a0,a1] and [nv0,nv1] are already sorted DESC!
__device__ __forceinline__ void warp_top64_merge_sorted(
    float& a0, int32_t& ia0, float& a1, int32_t& ia1,
    float nv0, int32_t ni0, float nv1, int32_t ni1, int lane) noexcept {
  const float   b0  = __shfl_sync(0xFFFFFFFFu, nv1, 31 - lane);
  const int32_t ib0 = __shfl_sync(0xFFFFFFFFu, ni1, 31 - lane);
  const float   b1  = __shfl_sync(0xFFFFFFFFu, nv0, 31 - lane);
  const int32_t ib1 = __shfl_sync(0xFFFFFFFFu, ni0, 31 - lane);
  if (cand_better(b0, ib0, a0, ia0)) { a0 = b0; ia0 = ib0; }
  if (cand_better(b1, ib1, a1, ia1)) { a1 = b1; ia1 = ib1; }
  if (cand_better(a1, ia1, a0, ia0)) {
    const float   tf  = a0;  a0  = a1;  a1  = tf;
    const int32_t ti2 = ia0; ia0 = ia1; ia1 = ti2;
  }
  warp_bitonic_merge32_desc(a0, ia0, lane);
  warp_bitonic_merge32_desc(a1, ia1, lane);
}

}  // namespace w2_topk_detail

__global__ __launch_bounds__(256, 3)
void k_glimmer_gemm_w2_f16_m16(
    const __half*  __restrict__ x_h,       // [M, K] FP16
    const uint8_t* __restrict__ w2_q,      // [V_short, K/4]
    const __half2* __restrict__ w2_sz,     // [V_short, K/128] (.x=scale, .y=zero)
    float*         __restrict__ logits,    // [M, V_short] FP32
    int32_t M, int32_t V_short, int32_t K,
    float out_mul = 1.0f, float softcap = 0.0f) {
  GLIMMER_PDL_WAIT();
  constexpr int N_CTA = 64;
  const int n_cta = static_cast<int>(blockIdx.x) * N_CTA;
  const int m0    = static_cast<int>(blockIdx.y) * 16;
  if (n_cta >= V_short || m0 >= M) return;
  const int rem_m = min(16, M - m0);

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;

  alignas(16) __shared__ __half s_xh[2][16][264];

  const int q_stride  = K >> 2;
  const int sz_stride = K >> 7;
  const int n_ktiles  = K >> 8;

  const int rg = min(n_cta + wid * 8 + grp, V_short - 1);
  const uint8_t* rq  = w2_q  + static_cast<size_t>(rg) * q_stride;
  const __half2* rsz = w2_sz + static_cast<size_t>(rg) * sz_stride;

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const int ra0 = grp, ra8 = grp + 8;
  const int sh0 = t4 << 2;
  const int sh1 = 16 + (t4 << 2);
  const __half2 h4 = __float2half2_rn(4.0f);

  auto load_xh = [&](int stage, int kt_load) {
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int idx = pass * 256 + tid;
      const int xm = idx >> 5, xc = idx & 31;
      const uint4 v = (xm < rem_m)
          ? __ldg(reinterpret_cast<const uint4*>(
                x_h + static_cast<size_t>(m0 + xm) * K + (kt_load << 8)) + xc)
          : make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(&s_xh[stage][xm][xc << 3]) = v;
    }
  };

  uint4 q_cur  = (n_ktiles > 0) ? glimmer_tc::detail::ld_global_ef_u4(rq + (t4 << 4)) : make_uint4(0u, 0u, 0u, 0u);
  uint4 sz_pack = (n_ktiles > 0 && t4 < 2 && (t4 << 2) < sz_stride)
      ? glimmer_tc::detail::ld_global_ef_u4(rsz + (t4 << 2)) : make_uint4(0u, 0u, 0u, 0u);
  if (n_ktiles > 0) load_xh(0, 0);
  __syncthreads();

  for (int kt = 0; kt < n_ktiles; ++kt) {
    const int stage = kt & 1;
    const int next  = stage ^ 1;

    uint4 q_next = make_uint4(0u, 0u, 0u, 0u);
    if (kt + 1 < n_ktiles) {
      q_next = glimmer_tc::detail::ld_global_ef_u4(rq + ((kt + 1) << 6) + (t4 << 4));
      load_xh(next, kt + 1);
    }

    const int sz_src_lane = (grp << 2) | ((kt >> 1) & 1);
    const int sz_hi_half  = (kt & 1);
    const uint32_t sz_a = __shfl_sync(0xFFFFFFFFu, sz_hi_half ? sz_pack.z : sz_pack.x, sz_src_lane);
    const uint32_t sz_b = __shfl_sync(0xFFFFFFFFu, sz_hi_half ? sz_pack.w : sz_pack.y, sz_src_lane);

    uint4 sz_next = sz_pack;
    if ((kt & 3) == 3 && kt + 1 < n_ktiles) {
      const int sz_idx = ((kt + 1) << 1) + (t4 << 2);
      const bool sz_ok = (t4 < 2) && (sz_idx < sz_stride);
      sz_next = sz_ok ? glimmer_tc::detail::ld_global_ef_u4(rsz + sz_idx) : make_uint4(0u, 0u, 0u, 0u);
    }

    const __half2 hsz_0 = *reinterpret_cast<const __half2*>(&sz_a);
    const __half2 hsz_1 = *reinterpret_cast<const __half2*>(&sz_b);
    const __half2 s4_0 = __hmul2(__half2half2(__low2half(hsz_0)), h4);
    const __half2 z4_0 = __hsub2(__half2half2(__high2half(hsz_0)), s4_0);
    const __half2 s4_1 = __hmul2(__half2half2(__low2half(hsz_1)), h4);
    const __half2 z4_1 = __hsub2(__half2half2(__high2half(hsz_1)), s4_1);

    #pragma unroll
    for (int ks = 0; ks < 16; ++ks) {
      const int xoff = (ks << 4) + (t4 << 1);
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_xh[stage][ra0][xoff]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_xh[stage][ra8][xoff]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_xh[stage][ra0][xoff + 8]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_xh[stage][ra8][xoff + 8]);

      const int src_lane = (grp << 2) | (ks >> 2);
      const int word_idx = ks & 3;
      const uint32_t w_raw = (word_idx == 0) ? q_cur.x : (word_idx == 1) ? q_cur.y : (word_idx == 2) ? q_cur.z : q_cur.w;
      const uint32_t w = __shfl_sync(0xFFFFFFFFu, w_raw, src_lane);

      const uint32_t u0 = w >> sh0;
      const uint32_t u1 = w >> sh1;
      const uint32_t bits0 = 0x3C003C00u | ((u0 & 3u) << 8) | ((u0 & 12u) << 22);
      const uint32_t bits1 = 0x3C003C00u | ((u1 & 3u) << 8) | ((u1 & 12u) << 22);
      const __half2 hs = (ks < 8) ? s4_0 : s4_1;
      const __half2 hz = (ks < 8) ? z4_0 : z4_1;
      const __half2 hb0 = __hfma2(*reinterpret_cast<const __half2*>(&bits0), hs, hz);
      const __half2 hb1 = __hfma2(*reinterpret_cast<const __half2*>(&bits1), hs, hz);

      df2_detail::mma_m16n8k16_f16(acc[0], acc[1], acc[2], acc[3], a0, a1, a2, a3,
                                   *reinterpret_cast<const uint32_t*>(&hb0),
                                   *reinterpret_cast<const uint32_t*>(&hb1));
    }
    q_cur   = q_next;
    sz_pack = sz_next;
    __syncthreads();
  }

  auto post = [&](float v) -> float {
    v *= out_mul;
    if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
    return v;
  };
  const int gm0 = m0 + grp, gm8 = m0 + grp + 8;
  const int n_col = n_cta + wid * 8 + (t4 << 1);
  if (n_col + 1 < V_short) {
    if (gm0 < M) {
      *reinterpret_cast<float2*>(&logits[static_cast<size_t>(gm0) * V_short + n_col]) =
          make_float2(post(acc[0]), post(acc[1]));
    }
    if (gm8 < M) {
      *reinterpret_cast<float2*>(&logits[static_cast<size_t>(gm8) * V_short + n_col]) =
          make_float2(post(acc[2]), post(acc[3]));
    }
  }
  GLIMMER_PDL_LAUNCH_DEPENDENTS();
}

// Persistent W2-202K/96K/64K LM-Head with FUSED Per-CTA Warp-Bitonic Top-64 Epilogue!
// Eliminates the 12.1 MB d_logits DRAM write + reread -> runs near the 1.38 ms byte floor!
// Grid: dim3(n_w2_ctas, (M + 15) / 16), Block: 256 (<= 25 KiB SMEM -> 3 CTAs/SM, 0B spills!)
__global__ __launch_bounds__(256, 3)
void k_glimmer_gemm_w2_f16_m16_fused_topk(
    const __half*  __restrict__ x_h,       // [M, K] FP16
    const uint8_t* __restrict__ w2_q,      // [V_short, K/4]
    const __half2* __restrict__ w2_sz,     // [V_short, K/128]
    float*         __restrict__ part_vals, // [M, gridDim.x * out_k]
    int32_t*       __restrict__ part_ids,  // [M, gridDim.x * out_k]
    int32_t M, int32_t V_short, int32_t K, int32_t out_k,
    float out_mul = 1.0f, float softcap = 0.0f) {
  GLIMMER_PDL_WAIT();
  constexpr int N_CTA = 64;
  const int m0 = static_cast<int>(blockIdx.y) * 16;
  if (m0 >= M) return;
  const int rem_m  = min(16, M - m0);
  const int k_emit = min(max(out_k, 1), kGlimmerMaxRescoreK);
  const int n_ctas = static_cast<int>(gridDim.x);
  const int cta_x  = static_cast<int>(blockIdx.x);

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;

  // Union s_xh (16,896 B) and s_tile_v (4,096 B) -> total SMEM = 25,088 B (<= 48 KiB, 3 CTAs/SM!)
  union alignas(16) W2Smem {
    __half xh[2][16][264];
    float  tile_v[16][64];
  };
  __shared__ W2Smem  sm;
  __shared__ float   s_top_v[16][64];
  __shared__ int32_t s_top_i[16][64];

  const int q_stride  = K >> 2;
  const int sz_stride = K >> 7;
  const int n_ktiles  = K >> 8;
  const int ra0 = grp, ra8 = grp + 8;
  const int sh0 = t4 << 2;
  const int sh1 = 16 + (t4 << 2);
  const __half2 h4 = __float2half2_rn(4.0f);

  // Initialize per-CTA running top-64 buffers
  #pragma unroll
  for (int idx = tid; idx < 16 * 64; idx += 256) {
    const int rm = idx >> 6, c = idx & 63;
    s_top_v[rm][c] = -1e30f;
    s_top_i[rm][c] = -1;
  }
  __syncthreads();

  auto load_xh = [&](int stage, int kt_load) {
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int idx = pass * 256 + tid;
      const int xm = idx >> 5, xc = idx & 31;
      uint4* dst = reinterpret_cast<uint4*>(&sm.xh[stage][xm][xc << 3]);
      if (xm < rem_m) {
        df2_detail::cp_async_cg_16_l2(
            dst,
            reinterpret_cast<const uint4*>(
                x_h + static_cast<size_t>(m0 + xm) * K + (kt_load << 8)) + xc);
      } else {
        *dst = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    df2_detail::cp_async_commit();
  };

  auto post = [&](float v) -> float {
    v *= out_mul;
    if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
    return v;
  };

  bool first_tile = true;
  for (int n_cta = cta_x * N_CTA; n_cta < V_short; n_cta += n_ctas * N_CTA) {
    const int rg = min(n_cta + wid * 8 + grp, V_short - 1);
    const uint8_t* rq  = w2_q  + static_cast<size_t>(rg) * q_stride;
    const __half2* rsz = w2_sz + static_cast<size_t>(rg) * sz_stride;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint4 q_cur = (n_ktiles > 0) ? glimmer_tc::detail::ld_global_ef_u4(rq + (t4 << 4))
                                 : make_uint4(0u, 0u, 0u, 0u);
    uint4 sz_pack = (n_ktiles > 0 && t4 < 2 && (t4 << 2) < sz_stride)
        ? glimmer_tc::detail::ld_global_ef_u4(rsz + (t4 << 2)) : make_uint4(0u, 0u, 0u, 0u);
    if (n_ktiles > 0) load_xh(0, 0);

    for (int kt = 0; kt < n_ktiles; ++kt) {
      const int stage = kt & 1;
      const int next  = stage ^ 1;

      if (kt + 1 < n_ktiles) {
        load_xh(next, kt + 1);
        df2_detail::cp_async_wait<1>();
      } else {
        df2_detail::cp_async_wait<0>();
      }
      __syncthreads();

      uint4 q_next = make_uint4(0u, 0u, 0u, 0u);
      if (kt + 1 < n_ktiles) {
        q_next = glimmer_tc::detail::ld_global_ef_u4(rq + ((kt + 1) << 6) + (t4 << 4));
      }

      const int sz_src_lane = (grp << 2) | ((kt >> 1) & 1);
      const int sz_hi_half  = (kt & 1);
      const uint32_t sz_a = __shfl_sync(0xFFFFFFFFu, sz_hi_half ? sz_pack.z : sz_pack.x, sz_src_lane);
      const uint32_t sz_b = __shfl_sync(0xFFFFFFFFu, sz_hi_half ? sz_pack.w : sz_pack.y, sz_src_lane);

      uint4 sz_next = sz_pack;
      if ((kt & 3) == 3 && kt + 1 < n_ktiles) {
        const int sz_idx = ((kt + 1) << 1) + (t4 << 2);
        const bool sz_ok = (t4 < 2) && (sz_idx < sz_stride);
        sz_next = sz_ok ? glimmer_tc::detail::ld_global_ef_u4(rsz + sz_idx) : make_uint4(0u, 0u, 0u, 0u);
      }

      const __half2 hsz_0 = *reinterpret_cast<const __half2*>(&sz_a);
      const __half2 hsz_1 = *reinterpret_cast<const __half2*>(&sz_b);
      const __half2 s4_0 = __hmul2(__half2half2(__low2half(hsz_0)), h4);
      const __half2 z4_0 = __hsub2(__half2half2(__high2half(hsz_0)), s4_0);
      const __half2 s4_1 = __hmul2(__half2half2(__low2half(hsz_1)), h4);
      const __half2 z4_1 = __hsub2(__half2half2(__high2half(hsz_1)), s4_1);

      #pragma unroll
      for (int ks = 0; ks < 16; ++ks) {
        const int xoff = (ks << 4) + (t4 << 1);
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.xh[stage][ra0][xoff]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.xh[stage][ra8][xoff]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.xh[stage][ra0][xoff + 8]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.xh[stage][ra8][xoff + 8]);

        const int src_lane = (grp << 2) | (ks >> 2);
        const int word_idx = ks & 3;
        const uint32_t w_raw = (word_idx == 0) ? q_cur.x : (word_idx == 1) ? q_cur.y : (word_idx == 2) ? q_cur.z : q_cur.w;
        const uint32_t w = __shfl_sync(0xFFFFFFFFu, w_raw, src_lane);

        const uint32_t u0 = w >> sh0;
        const uint32_t u1 = w >> sh1;
        const uint32_t bits0 = 0x3C003C00u | ((u0 & 3u) << 8) | ((u0 & 12u) << 22);
        const uint32_t bits1 = 0x3C003C00u | ((u1 & 3u) << 8) | ((u1 & 12u) << 22);
        const __half2 hs = (ks < 8) ? s4_0 : s4_1;
        const __half2 hz = (ks < 8) ? z4_0 : z4_1;
        const __half2 hb0 = __hfma2(*reinterpret_cast<const __half2*>(&bits0), hs, hz);
        const __half2 hb1 = __hfma2(*reinterpret_cast<const __half2*>(&bits1), hs, hz);

        df2_detail::mma_m16n8k16_f16(acc[0], acc[1], acc[2], acc[3], a0, a1, a2, a3,
                                     *reinterpret_cast<const uint32_t*>(&hb0),
                                     *reinterpret_cast<const uint32_t*>(&hb1));
      }
      q_cur   = q_next;
      sz_pack = sz_next;
      if (kt + 1 < n_ktiles) {
        __syncthreads();
      }
    }

    // Stage 16x64 tile scores into unioned SMEM (s_xh is dead after kt-loop barrier!)
    __syncthreads();
    const int c_loc = wid * 8 + (t4 << 1);
    sm.tile_v[grp][c_loc + 0]     = post(acc[0]);
    sm.tile_v[grp][c_loc + 1]     = post(acc[1]);
    sm.tile_v[grp + 8][c_loc + 0] = post(acc[2]);
    sm.tile_v[grp + 8][c_loc + 1] = post(acc[3]);
    __syncthreads();

    // 8 warps merge 2 rows each into s_top_v/s_top_i with 1-cycle threshold skip!
    #pragma unroll
    for (int rp = 0; rp < 2; ++rp) {
      const int rm = wid + rp * 8;
      if (rm < rem_m) {
        const int id0 = n_cta + lane;
        const int id1 = n_cta + 32 + lane;
        float   nv0 = (id0 < V_short) ? sm.tile_v[rm][lane]      : -1e30f;
        int32_t ni0 = (id0 < V_short) ? id0                      : -1;
        float   nv1 = (id1 < V_short) ? sm.tile_v[rm][32 + lane] : -1e30f;
        int32_t ni1 = (id1 < V_short) ? id1                      : -1;
        if (first_tile) {
          w2_topk_detail::warp_bitonic_sort64_desc(nv0, ni0, nv1, ni1, lane);
          s_top_v[rm][lane]      = nv0;
          s_top_i[rm][lane]      = ni0;
          s_top_v[rm][32 + lane] = nv1;
          s_top_i[rm][32 + lane] = ni1;
        } else {
          const float   tv = s_top_v[rm][k_emit - 1];
          const int32_t ti = s_top_i[rm][k_emit - 1];
          const uint32_t hit = __ballot_sync(
              0xFFFFFFFFu,
              w2_topk_detail::cand_better(nv0, ni0, tv, ti) ||
              w2_topk_detail::cand_better(nv1, ni1, tv, ti));
          if (hit != 0u) {
            float   a0  = s_top_v[rm][lane];
            int32_t ia0 = s_top_i[rm][lane];
            float   a1  = s_top_v[rm][32 + lane];
            int32_t ia1 = s_top_i[rm][32 + lane];
            w2_topk_detail::warp_top64_merge_unsorted(a0, ia0, a1, ia1, nv0, ni0, nv1, ni1, k_emit, lane);
            s_top_v[rm][lane]      = a0;
            s_top_i[rm][lane]      = ia0;
            s_top_v[rm][32 + lane] = a1;
            s_top_i[rm][32 + lane] = ia1;
          }
        }
      }
    }
    first_tile = false;
    __syncthreads();
  }

  // Emit exact sorted top-k_emit partials per row directly to compact L2 buffer!
  for (int rm = wid; rm < rem_m; rm += 8) {
    const size_t dst_off = (static_cast<size_t>(m0 + rm) * n_ctas + cta_x) * k_emit;
    if (lane < k_emit) {
      part_vals[dst_off + lane] = s_top_v[rm][lane];
      part_ids[dst_off + lane]  = s_top_i[rm][lane];
    }
    if (32 + lane < k_emit) {
      part_vals[dst_off + 32 + lane] = s_top_v[rm][32 + lane];
      part_ids[dst_off + 32 + lane]  = s_top_i[rm][32 + lane];
    }
  }
  GLIMMER_PDL_LAUNCH_DEPENDENTS();
}

// Wave 10.5 Zero-Logit-Spill Persistent Planar-P6/P8 W4A16 Draft LM-Head + Fused Top-K!
//   - Matches W10-L1 2*sm_count high-CTA persistent grid (340 on RTX 5090, 96 on DGX Spark GB10!)
//   - Eliminates 12.1-48.5 MB d_logits DRAM spill + k_glimmer_topk16_stage1 launch!
//   - 8 warps (128 vocab rows/step), 24 KiB SMEM (<=48 KiB, 2-3 CTAs/SM), 0B spills!
//   - Exact deterministic tie-breaking via w2_topk_detail::cand_better -> 0.000000 KL!
// Grid: dim3(lm_ctas, (M + 15) / 16), Block: 256
template <bool P6, bool F16_ACC = false, bool STRIDE4 = false>
__global__ __launch_bounds__(256, 2)
void k_df2_lmhead_p6_w4a16_fused_topk(
    const uint8_t*                __restrict__ q_tiles,
    const uint8_t*                __restrict__ s_tiles,
    int32_t V, int32_t n_row_tiles, int32_t K, int32_t n_k128, int32_t n_k256,
    glimmer_tc::SegmentScale2Desc seg_s2, uint8_t p6_bo,
    const __half*                 __restrict__ x_f16,      // [M, K]
    float*                        __restrict__ part_vals,  // [M, gridDim.x * k_emit]
    int32_t*                      __restrict__ part_ids,   // [M, gridDim.x * k_emit]
    int32_t M, int32_t out_k,
    float out_mul = 1.0f, float softcap = 0.0f) {
  GLIMMER_PDL_WAIT();
  constexpr int NT = 2;
  constexpr int M_TILE = 16;
  const int m0 = static_cast<int>(blockIdx.y) * M_TILE;
  if (m0 >= M) return;
  const int rem_m  = min(M_TILE, M - m0);
  const int k_emit = min(max(out_k, 1), kGlimmerMaxRescoreK);
  const int n_ctas = static_cast<int>(gridDim.x);
  const int cta_x  = static_cast<int>(blockIdx.x);

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;

  union alignas(16) P6LmSmem {
    __half b[2][M_TILE][256];
    float  tile_v[M_TILE][64];
  };
  __shared__ P6LmSmem sm;
  __shared__ float    s_top_v[M_TILE][64];
  __shared__ int32_t  s_top_i[M_TILE][64];

  #pragma unroll
  for (int idx = tid; idx < M_TILE * 64; idx += 256) {
    const int rm = idx >> 6, c = idx & 63;
    s_top_v[rm][c] = -1e30f;
    s_top_i[rm][c] = -1;
  }
  __syncthreads();

  const uint32_t bo4    = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const int K8          = K >> 3;
  const int n_rg_groups = (n_row_tiles + 7) >> 3;

  auto load_b_stage = [&](int stage, int k256_idx) {
    const int k8_base = k256_idx << 5;
    #pragma unroll
    for (int idx = tid; idx < M_TILE * 32; idx += 256) {
      const int tm = idx >> 5;
      const int c  = idx & 31;
      const int sw = c ^ (tm & 7);
      uint4* dst = reinterpret_cast<uint4*>(sm.b[stage][tm]) + sw;
      if (tm < rem_m && (k8_base + c) < K8) {
        df2_detail::cp_async_cg_16_l2(
            dst, reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(m0 + tm) * K) + k8_base + c);
      } else {
        *dst = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    df2_detail::cp_async_commit();
  };

  auto post = [&](float v) -> float {
    if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
    return v;
  };

  auto merge_tile64 = [&](int v_base, bool& first_tile_flag) {
    #pragma unroll
    for (int rp = 0; rp < 2; ++rp) {
      const int rm = wid + rp * 8;
      if (rm < rem_m) {
        const int id0 = v_base + lane;
        const int id1 = v_base + 32 + lane;
        float   nv0 = (id0 < V) ? sm.tile_v[rm][lane]      : -1e30f;
        int32_t ni0 = (id0 < V) ? id0                      : -1;
        float   nv1 = (id1 < V) ? sm.tile_v[rm][32 + lane] : -1e30f;
        int32_t ni1 = (id1 < V) ? id1                      : -1;
        if (first_tile_flag) {
          w2_topk_detail::warp_bitonic_sort64_desc(nv0, ni0, nv1, ni1, lane);
          s_top_v[rm][lane]      = nv0;
          s_top_i[rm][lane]      = ni0;
          s_top_v[rm][32 + lane] = nv1;
          s_top_i[rm][32 + lane] = ni1;
        } else {
          const float   tv = s_top_v[rm][k_emit - 1];
          const int32_t ti = s_top_i[rm][k_emit - 1];
          const uint32_t hit = __ballot_sync(
              0xFFFFFFFFu,
              w2_topk_detail::cand_better(nv0, ni0, tv, ti) ||
              w2_topk_detail::cand_better(nv1, ni1, tv, ti));
          if (hit != 0u) {
            float   a0  = s_top_v[rm][lane];
            int32_t ia0 = s_top_i[rm][lane];
            float   a1  = s_top_v[rm][32 + lane];
            int32_t ia1 = s_top_i[rm][32 + lane];
            w2_topk_detail::warp_top64_merge_unsorted(a0, ia0, a1, ia1, nv0, ni0, nv1, ni1, k_emit, lane);
            s_top_v[rm][lane]      = a0;
            s_top_i[rm][lane]      = ia0;
            s_top_v[rm][32 + lane] = a1;
            s_top_i[rm][32 + lane] = ia1;
          }
        }
      }
    }
    first_tile_flag = false;
  };

  bool first_tile = true;
  for (int rg_g = cta_x; rg_g < n_rg_groups; rg_g += n_ctas) {
    const int  rg       = rg_g * 8 + wid;
    const bool rg_valid = (rg < n_row_tiles);
    const int  q_base   = rg * n_k128;
    const int  s_base   = rg * n_k256;

    uint4 q0 = make_uint4(0u, 0u, 0u, 0u), q1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 sfa_lane = make_uint4(0u, 0u, 0u, 0u);
    if (rg_valid && n_k256 > 0) {
      glimmer_tc::detail::ld_global_ef_256b(
          q_tiles + static_cast<size_t>(q_base) * 1024ull + (lane << 5), q0, q1);
      sfa_lane = glimmer_tc::detail::load_scale_tile_k256<P6>(s_tiles, s_base, lane, bo4);
    }
    if (n_k256 > 0) load_b_stage(0, 0);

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
        __syncthreads();
      }
    }

    __syncthreads();  // Done reading sm.b; reuse union for sm.tile_v

    const int r0 = rg * 16 + grp;
    const int r8 = r0 + 8;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890)
    const float f16_ep_scale = F16_ACC ? 1024.0f : (STRIDE4 ? 128.0f : 1.0f);
#else
    constexpr float f16_ep_scale = 1.0f;
#endif
    const float ws0 = (rg_valid && r0 < V) ? (seg_s2.get(r0) * out_mul * f16_ep_scale) : 0.0f;
    const float ws8 = (rg_valid && r8 < V) ? (seg_s2.get(r8) * out_mul * f16_ep_scale) : 0.0f;

    // Half 0: warps 0..3 -> vocab [rg_g * 128 .. +63]
    if (wid < 4) {
      const int c0 = wid * 16 + grp;
      const int c8 = c0 + 8;
      #pragma unroll
      for (int t = 0; t < NT; ++t) {
        const int tok0 = (t << 3) + (t4 << 1);
        sm.tile_v[tok0 + 0][c0] = (rg_valid && r0 < V) ? post(acc[t][0] * ws0) : -1e30f;
        sm.tile_v[tok0 + 1][c0] = (rg_valid && r0 < V) ? post(acc[t][1] * ws0) : -1e30f;
        sm.tile_v[tok0 + 0][c8] = (rg_valid && r8 < V) ? post(acc[t][2] * ws8) : -1e30f;
        sm.tile_v[tok0 + 1][c8] = (rg_valid && r8 < V) ? post(acc[t][3] * ws8) : -1e30f;
      }
    }
    __syncthreads();
    merge_tile64(rg_g * 128, first_tile);
    __syncthreads();

    // Half 1: warps 4..7 -> vocab [rg_g * 128 + 64 .. +127]
    if (rg_g * 128 + 64 < V) {
      if (wid >= 4) {
        const int c0 = (wid - 4) * 16 + grp;
        const int c8 = c0 + 8;
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
          const int tok0 = (t << 3) + (t4 << 1);
          sm.tile_v[tok0 + 0][c0] = (rg_valid && r0 < V) ? post(acc[t][0] * ws0) : -1e30f;
          sm.tile_v[tok0 + 1][c0] = (rg_valid && r0 < V) ? post(acc[t][1] * ws0) : -1e30f;
          sm.tile_v[tok0 + 0][c8] = (rg_valid && r8 < V) ? post(acc[t][2] * ws8) : -1e30f;
          sm.tile_v[tok0 + 1][c8] = (rg_valid && r8 < V) ? post(acc[t][3] * ws8) : -1e30f;
        }
      }
      __syncthreads();
      merge_tile64(rg_g * 128 + 64, first_tile);
      __syncthreads();
    }
  }

  for (int rm = wid; rm < rem_m; rm += 8) {
    const size_t dst_off = (static_cast<size_t>(m0 + rm) * n_ctas + cta_x) * k_emit;
    if (lane < k_emit) {
      part_vals[dst_off + lane] = s_top_v[rm][lane];
      part_ids[dst_off + lane]  = s_top_i[rm][lane];
    }
    if (32 + lane < k_emit) {
      part_vals[dst_off + 32 + lane] = s_top_v[rm][32 + lane];
      part_ids[dst_off + 32 + lane]  = s_top_i[rm][32 + lane];
    }
  }
  GLIMMER_PDL_LAUNCH_DEPENDENTS();
}

// GPU builder: quantizes frequency-sorted subset `vmap[V_short]` of NVFP4 lm_head -> W2/Q2 (2.25 bpw)
__global__ __launch_bounds__(256)
void k_glimmer_build_w2_from_nvfp4(
    const uint8_t* __restrict__ nv_q,
    const uint8_t* __restrict__ nv_sc,
    float                       nv_s2,
    const int32_t* __restrict__ vmap,       // [V_short] or nullptr (identity)
    uint8_t*       __restrict__ w2_q,       // [V_short, cols/4]
    __half2*       __restrict__ w2_sz,      // [V_short, cols/128]
    int32_t V_short, int32_t cols,
    uint8_t is_sm86_stride4 = 0u) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= V_short) return;
  const int src_row = (vmap != nullptr) ? __ldg(vmap + row) : row;
  const int tid = threadIdx.x;
  const int n_blk128 = cols >> 7;
  const uint8_t* rq  = nv_q  + static_cast<size_t>(src_row) * (cols >> 1);
  const uint8_t* rsc = nv_sc + static_cast<size_t>(src_row) * (cols >> 4);
  uint8_t*       dq  = w2_q  + static_cast<size_t>(row) * (cols >> 2);
  __half2*       dsz = w2_sz + static_cast<size_t>(row) * n_blk128;

  const int wid  = tid >> 5;  // 0..7
  const int lane = tid & 31;  // 0..31 (4 elems/lane -> 128 elems/warp!)
  for (int b = wid; b < n_blk128; b += 8) {
    const int col0 = (b << 7) + (lane << 2);
    const float sc = df2_detail::ue4m3_to_f32(__ldg(rsc + (col0 >> 4))) * nv_s2;
    const float2 f01 = df2_detail::e2m1x2_to_f2(__ldg(rq + (col0 >> 1)));
    const float2 f23 = df2_detail::e2m1x2_to_f2(__ldg(rq + (col0 >> 1) + 1));
    const float v0 = f01.x * sc, v1 = f01.y * sc, v2 = f23.x * sc, v3 = f23.y * sc;
    float mn = fminf(fminf(v0, v1), fminf(v2, v3));
    float mx = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      mn = fminf(mn, __shfl_xor_sync(0xFFFFFFFFu, mn, off));
      mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    }
    const float span = mx - mn;
    const float scale = (span > 1e-12f) ? (span / 3.0f) : 0.0f;
    const float inv_s = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    auto q2 = [&](float v) -> uint8_t {
      int q = __float2int_rn((v - mn) * inv_s);
      return static_cast<uint8_t>(q < 0 ? 0 : (q > 3 ? 3 : q));
    };
    dq[(b << 5) + lane] = static_cast<uint8_t>(q2(v0) | (q2(v1) << 2) | (q2(v2) << 4) | (q2(v3) << 6));
    if (lane == 0) {
      dsz[b] = __floats2half2_rn(scale, mn);
    }
  }
}

// Helper: exact Planar-P6 / Planar-8 NVFP4 row-block access (block-16 `b` of row `tok`)
__device__ __forceinline__ void read_nvfp4_p6_block16(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    int32_t n_k128, int32_t n_k256,
    uint8_t is_p6, uint8_t p6_base_off,
    int32_t tok, int32_t b,
    uint2& out_qw, uint8_t& out_sc,
    uint8_t is_sm86_stride4 = 0u) noexcept {
  const int rg     = tok >> 4;
  const int r_loc  = tok & 15;
  const int r_half = r_loc >> 3;
  const int grp    = r_loc & 7;

  const int k128   = b >> 3;
  const int sub16  = b & 7;
  const int q_half = sub16 >> 2;
  const int hi_pr  = (sub16 >> 1) & 1;
  const int fld    = (hi_pr << 1) | r_half;

  const uint32_t* qp = reinterpret_cast<const uint32_t*>(
      q_tiles + static_cast<size_t>(rg * n_k128 + k128) * 1024ull);
  if (is_sm86_stride4 != 0u) {
    const int k16_hi   = sub16 & 1;
    const int u32_off  = (q_half << 2) | fld;
    const int base_l   = grp << 2;
    uint32_t b_lo = 0u, b_hi = 0u;
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
      const uint32_t w = __ldg(qp + (((base_l | t) << 3) | u32_off));
      const uint32_t p0 = (w & 0x0Fu) | ((w >> 12) & 0xF0u);
      const uint32_t p1 = ((w >> 4) & 0x0Fu) | ((w >> 16) & 0xF0u);
      const uint32_t p2 = ((w >> 8) & 0x0Fu) | ((w >> 20) & 0xF0u);
      const uint32_t p3 = ((w >> 12) & 0x0Fu) | ((w >> 24) & 0xF0u);
      b_lo |= (k16_hi ? p2 : p0) << (t * 8);
      b_hi |= (k16_hi ? p3 : p1) << (t * 8);
    }
    out_qw.x = b_lo;
    out_qw.y = b_hi;
  } else {
    const int t4_0  = (sub16 & 1) << 1;
    const int lane0 = (grp << 2) | t4_0;
    const int lane1 = lane0 | 1;
    out_qw.x = __ldg(qp + (((lane0 << 1) + q_half) << 2) + fld);
    out_qw.y = __ldg(qp + (((lane1 << 1) + q_half) << 2) + fld);
  }

  const int k256  = b >> 4;
  const int sub_s = b & 15;
  const int s_idx = (grp << 1) | r_half;
  const size_t st = static_cast<size_t>(rg) * n_k256 + k256;
  if (is_p6 != 0u) {
    const uint32_t* sp = reinterpret_cast<const uint32_t*>(s_tiles + st * 192ull);
    const uint32_t w0  = __ldg(sp + s_idx);
    const uint32_t w1  = __ldg(sp + 16 + s_idx);
    const uint32_t w2  = __ldg(sp + 32 + s_idx);
    const uint32_t bo4 = static_cast<uint32_t>(p6_base_off) * 0x01010101u;
    const uint4    u   = glimmer_tc::detail::nvfp4_p6_unpack16(w0, w1, w2, bo4);
    const uint32_t sw  = (sub_s < 4) ? u.x : ((sub_s < 8) ? u.y : ((sub_s < 12) ? u.z : u.w));
    out_sc = static_cast<uint8_t>((sw >> ((sub_s & 3) << 3)) & 0xFFu);
  } else {
    out_sc = __ldg(s_tiles + st * 256ull + (s_idx << 4) + sub_s);
  }
}

// GPU builder: quantizes W2/Q2 (full 202K or shortlist) directly from Planar-P6 `lm_head`
// (eliminates the 721.4 MiB duplicate planar `d_lm_planar_q/sc` VRAM!)
__global__ __launch_bounds__(256)
void k_glimmer_build_w2_from_nvfp4_p6(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    int32_t n_k128, int32_t n_k256,
    uint8_t is_p6, uint8_t p6_base_off,
    glimmer_tc::SegmentScale2Desc seg_desc,
    const int32_t* __restrict__ vmap,       // [V_short] or nullptr (identity -> full 202K!)
    uint8_t*       __restrict__ w2_q,       // [V_short, cols/4]
    __half2*       __restrict__ w2_sz,      // [V_short, cols/128]
    int32_t V_short, int32_t cols,
    uint8_t is_sm86_stride4 = 0u) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= V_short) return;
  const int src_row = (vmap != nullptr) ? __ldg(vmap + row) : row;
  const float nv_s2 = seg_desc.get(src_row);
  const int tid = threadIdx.x;
  const int n_blk128 = cols >> 7;
  uint8_t* dq  = w2_q  + static_cast<size_t>(row) * (cols >> 2);
  __half2* dsz = w2_sz + static_cast<size_t>(row) * n_blk128;

  const int wid  = tid >> 5;  // 0..7
  const int lane = tid & 31;  // 0..31 (4 elems/lane -> 128 elems/warp!)
  for (int b128 = wid; b128 < n_blk128; b128 += 8) {
    const int b16  = (b128 << 3) + (lane >> 2);  // 8 blocks of 16 per 128-elem block
    const int qsub = lane & 3;                   // 4 elems (2 bytes) within 16-elem block
    uint2 qw;
    uint8_t sc8;
    read_nvfp4_p6_block16(q_tiles, s_tiles, n_k128, n_k256, is_p6, p6_base_off, src_row, b16, qw, sc8, is_sm86_stride4);
    const float sc = df2_detail::ue4m3_to_f32(sc8) * nv_s2;
    const uint32_t w = (qsub < 2) ? qw.x : qw.y;
    const uint32_t sh = (qsub & 1) ? 16u : 0u;
    const float2 f01 = df2_detail::e2m1x2_to_f2(static_cast<uint8_t>((w >> sh) & 0xFFu));
    const float2 f23 = df2_detail::e2m1x2_to_f2(static_cast<uint8_t>((w >> (sh + 8u)) & 0xFFu));
    const float v0 = f01.x * sc, v1 = f01.y * sc, v2 = f23.x * sc, v3 = f23.y * sc;
    float mn = fminf(fminf(v0, v1), fminf(v2, v3));
    float mx = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      mn = fminf(mn, __shfl_xor_sync(0xFFFFFFFFu, mn, off));
      mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    }
    const float span = mx - mn;
    const float scale = (span > 1e-12f) ? (span / 3.0f) : 0.0f;
    const float inv_s = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    auto q2 = [&](float v) -> uint8_t {
      int q = __float2int_rn((v - mn) * inv_s);
      return static_cast<uint8_t>(q < 0 ? 0 : (q > 3 ? 3 : q));
    };
    dq[(b128 << 5) + lane] = static_cast<uint8_t>(q2(v0) | (q2(v1) << 2) | (q2(v2) << 4) | (q2(v3) << 6));
    if (lane == 0) {
      dsz[b128] = __floats2half2_rn(scale, mn);
    }
  }
}

// Exact NVFP4 rescore of top-rescore_k candidates directly from Planar-P6 `lm_head`!
// Grid: dim3(rescore_k, n_pos), Block: 128 (0B register spills, saves 721.4 MiB VRAM!)
__global__ __launch_bounds__(128)
void k_glimmer_rescore_nvfp4_p6_topk(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    int32_t n_k128, int32_t n_k256,
    uint8_t is_p6, uint8_t p6_base_off,
    glimmer_tc::SegmentScale2Desc seg_desc,
    const int32_t* __restrict__ top_ids,   // [n_pos, rescore_k]
    const float*   __restrict__ x_f32,     // [n_pos, H]
    float*         __restrict__ top_vals,  // [n_pos, rescore_k]
    int32_t n_pos, int32_t full_vocab, int32_t H, int32_t rescore_k,
    float out_mul = 1.0f, float softcap = 0.0f,
    uint8_t is_sm86_stride4 = 0u) {
  const int c = static_cast<int>(blockIdx.x);
  const int p = static_cast<int>(blockIdx.y);
  if (c >= rescore_k || p >= n_pos) return;
  const int tid = threadIdx.x;
  const int wid = tid >> 5, lane = tid & 31;

  const int32_t tok = __ldg(top_ids + static_cast<size_t>(p) * rescore_k + c);
  if (tok < 0 || tok >= full_vocab) {
    if (tid == 0) top_vals[static_cast<size_t>(p) * rescore_k + c] = -1e30f;
    return;
  }

  const float* xp = x_f32 + static_cast<size_t>(p) * H;
  const int nb16  = H >> 4;

  float acc = 0.0f;
  for (int b = tid; b < nb16; b += 128) {
    uint2 qw;
    uint8_t sc8;
    read_nvfp4_p6_block16(q_tiles, s_tiles, n_k128, n_k256, is_p6, p6_base_off, tok, b, qw, sc8, is_sm86_stride4);
    const float sc = df2_detail::ue4m3_to_f32(sc8);
    const float4* xf = reinterpret_cast<const float4*>(xp + (b << 4));
    float blk = 0.0f;
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
      const uint32_t word = (u == 0) ? qw.x : qw.y;
      const float4 x0 = __ldg(xf + u * 2 + 0);
      const float4 x1 = __ldg(xf + u * 2 + 1);
      const float2 w0 = df2_detail::e2m1x2_to_f2(static_cast<uint8_t>(word));
      const float2 w1 = df2_detail::e2m1x2_to_f2(static_cast<uint8_t>(word >> 8));
      const float2 w2 = df2_detail::e2m1x2_to_f2(static_cast<uint8_t>(word >> 16));
      const float2 w3 = df2_detail::e2m1x2_to_f2(static_cast<uint8_t>(word >> 24));
      blk = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, fmaf(w1.y, x0.w, blk))));
      blk = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, blk))));
    }
    acc = fmaf(blk, sc, acc);
  }
  acc = df2_detail::warp_sum(acc);
  __shared__ float s_w[4];
  if (lane == 0) s_w[wid] = acc;
  __syncthreads();
  if (tid == 0) {
    float v = (s_w[0] + s_w[1] + s_w[2] + s_w[3]) * seg_desc.get(tok) * out_mul;
    if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
    top_vals[static_cast<size_t>(p) * rescore_k + c] = v;
  }
}

// Exact FP32 Gate+Up SwiGLU -> clamped FP16 (for Planar-P6 W4A16 MLP, 0B spills, PDL!)
__global__ __launch_bounds__(256)
void k_glimmer_swiglu_gu_f32_to_f16(
    const float* __restrict__ gu_f32,  // [M, 2 * I] = [Gate(I), Up(I)]
    __half*      __restrict__ out_f16, // [M, I]
    int32_t M, int32_t I,
    int32_t is_neutr, strata::FastSplineTables tbl) {
  GLIMMER_PDL_WAIT();
  const int col = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int m   = static_cast<int>(blockIdx.y);
  if (col >= I || m >= M) return;
  const float* row = gu_f32 + static_cast<size_t>(m) * (2 * I);
  float ex = 0.0f, tl = 0.0f;
  const float g = __ldg(row + col);
  const float u = __ldg(row + I + col);
  const float v = df2_detail::fast_silu(g, is_neutr, tbl, &ex, &tl) * u;
  out_f16[static_cast<size_t>(m) * I + col] =
      __float2half_rn(fminf(fmaxf(v, -65000.0f), 65000.0f));
  GLIMMER_PDL_LAUNCH_DEPENDENTS();
}

// Fast FP32 -> BF16 converter (used for weight-stationary M > 64 prefill CtxInj!)
__global__ __launch_bounds__(256)
void k_glimmer_f32_to_bf16(
    const float*   __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    size_t n_elems) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * 256;
  for (size_t i = idx; i < n_elems; i += stride) {
    dst[i] = __float2bfloat16_rn(__ldg(src + i));
  }
}

// Exact NVFP4 rescore of top-rescore_k candidates per position (Grid: dim3(rescore_k, n_pos), Block: 128)
__global__ __launch_bounds__(128, 4)
void k_glimmer_rescore_nvfp4_topk(
    const uint8_t* __restrict__ nv_q,
    const uint8_t* __restrict__ nv_sc,
    float                       nv_s2,
    const int32_t* __restrict__ top_ids,   // [n_pos, rescore_k]
    const float*   __restrict__ x_f32,     // [n_pos, H]
    float*         __restrict__ top_vals,  // [n_pos, rescore_k]
    int32_t n_pos, int32_t full_vocab, int32_t H, int32_t rescore_k,
    float out_mul = 1.0f, float softcap = 0.0f,
    uint8_t is_sm86_stride4 = 0u) {
  const int c = static_cast<int>(blockIdx.x);
  const int p = static_cast<int>(blockIdx.y);
  if (c >= rescore_k || p >= n_pos) return;
  const int tid = threadIdx.x;
  const int wid = tid >> 5, lane = tid & 31;

  const int32_t tok = __ldg(top_ids + static_cast<size_t>(p) * rescore_k + c);
  if (tok < 0 || tok >= full_vocab) {
    if (tid == 0) top_vals[static_cast<size_t>(p) * rescore_k + c] = -1e30f;
    return;
  }

  const uint8_t* rq  = nv_q  + static_cast<size_t>(tok) * (H >> 1);
  const uint8_t* rsc = nv_sc + static_cast<size_t>(tok) * (H >> 4);
  const float*   xp  = x_f32 + static_cast<size_t>(p) * H;
  const int nb16     = H >> 4;

  float acc = 0.0f;
  for (int b = tid; b < nb16; b += 128) {
    const float sc = df2_detail::ue4m3_to_f32(__ldg(rsc + b));
    const uint2 qw = __ldg(reinterpret_cast<const uint2*>(rq + (b << 3)));
    const float4* xf = reinterpret_cast<const float4*>(xp + (b << 4));
    float blk = 0.0f;
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
      const uint32_t word = (u == 0) ? qw.x : qw.y;
      const float4 x0 = __ldg(xf + u * 2 + 0);
      const float4 x1 = __ldg(xf + u * 2 + 1);
      const float2 w0 = df2_detail::e2m1x2_to_f2(static_cast<uint8_t>(word));
      const float2 w1 = df2_detail::e2m1x2_to_f2(static_cast<uint8_t>(word >> 8));
      const float2 w2 = df2_detail::e2m1x2_to_f2(static_cast<uint8_t>(word >> 16));
      const float2 w3 = df2_detail::e2m1x2_to_f2(static_cast<uint8_t>(word >> 24));
      blk = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, fmaf(w1.y, x0.w, blk))));
      blk = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, blk))));
    }
    acc = fmaf(blk, sc, acc);
  }
  acc = df2_detail::warp_sum(acc);
  __shared__ float s_w[4];
  if (lane == 0) s_w[wid] = acc;
  __syncthreads();
  if (tid == 0) {
    float v = (s_w[0] + s_w[1] + s_w[2] + s_w[3]) * nv_s2 * out_mul;
    if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
    top_vals[static_cast<size_t>(p) * rescore_k + c] = v;
  }
}

