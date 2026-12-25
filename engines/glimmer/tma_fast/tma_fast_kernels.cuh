// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/glimmer/strata_glimmer_tma_fast.cuh (inside namespace glimmer_tma).
// =============================================================================
// VARIANT A: 48-SM Persistent CTA + L2::evict_first (v4/v8) + 2-Stage Register
//            Prefetch + In-CTA Split-K + Resident / Double-Buffered SMEM
// =============================================================================
namespace detail {

// -----------------------------------------------------------------------------
// A1. M=1 Persistent CTA W4A4 with In-CTA Split-K (K_pad <= 24576 in SMEM ONCE)
//     Zero tail waves across 48 SMs; every warp streams contiguous K slice!
// -----------------------------------------------------------------------------
template <int WARPS, bool P6, bool USE_V8, bool OUT_BF16, bool USE_PDL>
__global__ __launch_bounds__(WARPS * 32, 2)
void k_varA_w4a4_m1_splitk(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    int32_t N, int32_t n_row_tiles, int32_t n_k128, int32_t n_k256,
    glimmer_tc::SegmentScale2Desc seg_s2, uint8_t p6_bo,
    glimmer_tc::Nvfp4ActMatrix x_nv,
    __nv_bfloat16* __restrict__ y_bf16,
    float* __restrict__ y_f32,
    float out_scale) {
  constexpr int NTHR = WARPS * 32;
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const int src_a = (grp << 1) | (t4 & 1);

  // Contiguous k256 partition per warp -> 100% sequential DRAM streaming!
  const int k256_beg = (wid * n_k256) / WARPS;
  const int k256_end = ((wid + 1) * n_k256) / WARPS;
  const int k128_beg = k256_beg << 1;
  const int k128_end = min(n_k128, k256_end << 1);

  // Prefetch tile-0 weights of first rg BEFORE PDL wait!
  const int rg0 = static_cast<int>(blockIdx.x);
  uint4 q0 = make_uint4(0u, 0u, 0u, 0u), q1 = make_uint4(0u, 0u, 0u, 0u);
  uint4 sfa_lane = make_uint4(0u, 0u, 0u, 0u);
  if (rg0 < n_row_tiles && k128_beg < k128_end) {
    ptx::ld_ef_256b<USE_V8>(
        q_tiles + static_cast<size_t>(rg0 * n_k128 + k128_beg) * 1024ull + (lane << 5), q0, q1);
    sfa_lane = ptx::load_scale_tile_ef<P6>(s_tiles, rg0 * n_k256 + k256_beg, lane, bo4);
  }

  if constexpr (USE_PDL) ptx::pdl_wait();

  // Stage full M=1 x_nv (up to K=24576 -> 13.8 KB) ONCE for the entire persistent CTA!
  alignas(16) __shared__ uint8_t s_bq[12288];
  alignas(16) __shared__ uint8_t s_bs[1536];
  alignas(16) __shared__ float   s_red[WARPS][16];

  const int q_u4 = x_nv.K_pad >> 5;
  const int s_u4 = x_nv.K_pad >> 8;
  const uint4* xq4 = reinterpret_cast<const uint4*>(x_nv.q);
  const uint4* xs4 = reinterpret_cast<const uint4*>(x_nv.sc);
  uint4* sq4 = reinterpret_cast<uint4*>(s_bq);
  uint4* ss4 = reinterpret_cast<uint4*>(s_bs);
  for (int i = tid; i < q_u4; i += NTHR) sq4[i] = __ldg(xq4 + i);
  for (int i = tid; i < s_u4; i += NTHR) ss4[i] = __ldg(xs4 + i);
  const float xs = __ldg(x_nv.s2) * out_scale;
  __syncthreads();

  for (int rg = rg0; rg < n_row_tiles; rg += static_cast<int>(gridDim.x)) {
    const int q_base = rg * n_k128;
    const int s_base = rg * n_k256;
    const int next_rg = rg + static_cast<int>(gridDim.x);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    for (int k128 = k128_beg; k128 < k128_end; ++k128) {
      const bool has_next_k = (k128 + 1 < k128_end);
      uint4 nq0 = make_uint4(0u, 0u, 0u, 0u), nq1 = make_uint4(0u, 0u, 0u, 0u);
      if (has_next_k) {
        ptx::ld_ef_256b<USE_V8>(
            q_tiles + static_cast<size_t>(q_base + k128 + 1) * 1024ull + (lane << 5), nq0, nq1);
      } else if (next_rg < n_row_tiles) {
        // Cross-rg prefetch! Overlap next rg tile-0 load with last MMA + reduction!
        ptx::ld_ef_256b<USE_V8>(
            q_tiles + static_cast<size_t>(next_rg * n_k128 + k128_beg) * 1024ull + (lane << 5),
            nq0, nq1);
      }

      const uint32_t sfa0_sh = __shfl_sync(0xFFFFFFFFu, (k128 & 1) ? sfa_lane.z : sfa_lane.x, src_a);
      const uint32_t sfa1_sh = __shfl_sync(0xFFFFFFFFu, (k128 & 1) ? sfa_lane.w : sfa_lane.y, src_a);
      const uint32_t sfa0 = (t4 < 2) ? sfa0_sh : 0u;
      const uint32_t sfa1 = (t4 < 2) ? sfa1_sh : 0u;

      uint4 next_sfa = sfa_lane;
      if ((k128 & 1) == 1 && has_next_k) {
        next_sfa = ptx::load_scale_tile_ef<P6>(s_tiles, s_base + ((k128 + 1) >> 1), lane, bo4);
      } else if (!has_next_k && next_rg < n_row_tiles) {
        next_sfa = ptx::load_scale_tile_ef<P6>(s_tiles, next_rg * n_k256 + k256_beg, lane, bo4);
      }

      const int kb = k128 * 64;
      const int sb = k128 * 8;
      const uint32_t b0_0 = (grp == 0) ? *reinterpret_cast<const uint32_t*>(&s_bq[kb +  0 + (t4 << 2)]) : 0u;
      const uint32_t b1_0 = (grp == 0) ? *reinterpret_cast<const uint32_t*>(&s_bq[kb + 16 + (t4 << 2)]) : 0u;
      const uint32_t sfb0 = (lane == 0) ? *reinterpret_cast<const uint32_t*>(&s_bs[sb + 0]) : 0u;
      glimmer_tc::detail::mma_m16n8k64_nvfp4(d0, d1, d2, d3, q0.x, q0.y, q0.z, q0.w, b0_0, b1_0, sfa0, sfb0);

      const uint32_t b0_1 = (grp == 0) ? *reinterpret_cast<const uint32_t*>(&s_bq[kb + 32 + (t4 << 2)]) : 0u;
      const uint32_t b1_1 = (grp == 0) ? *reinterpret_cast<const uint32_t*>(&s_bq[kb + 48 + (t4 << 2)]) : 0u;
      const uint32_t sfb1 = (lane == 0) ? *reinterpret_cast<const uint32_t*>(&s_bs[sb + 4]) : 0u;
      glimmer_tc::detail::mma_m16n8k64_nvfp4(d0, d1, d2, d3, q1.x, q1.y, q1.z, q1.w, b0_1, b1_1, sfa1, sfb1);

      q0 = nq0;
      q1 = nq1;
      if (((k128 & 1) == 1) || !has_next_k) sfa_lane = next_sfa;
    }

    if (t4 == 0) {
      s_red[wid][grp]     = d0;
      s_red[wid][grp + 8] = d2;
    }
    __syncthreads();

    if (wid == 0 && lane < 16) {
      float sum = 0.0f;
      #pragma unroll
      for (int w = 0; w < WARPS; ++w) sum += s_red[w][lane];
      const int row = rg * 16 + lane;
      if (row < N) {
        const float v = sum * (seg_s2.get(row) * xs);
        if constexpr (OUT_BF16) { if (y_bf16) y_bf16[row] = __float2bfloat16_rn(v); }
        if (y_f32) y_f32[row] = v;
      }
    }
    if (next_rg < n_row_tiles) __syncthreads();
  }

  if constexpr (USE_PDL) ptx::pdl_launch_dependents();
}

// -----------------------------------------------------------------------------
// A2. M=16 Persistent 48-SM CTA W4A4 with FULL Resident K-Major SMEM x_nv
//     (K_pad <= 6656: QKVGate [8704,6656] & O [6656,4096])
//     - Loads entire [16, K] x_nv into bank-conflict-free uint2 s_bq2 ONCE!
//     - 1 single LDS.64 loads (b0, b1) per k64 (zero XOR swizzle!)
//     - 8 warps = 2 independent 4-warp Split-K groups (bar.sync 1/2, 128)!
//     - ZERO K-loop barriers, exact k128 partition (52/4=13, 32/4=8 exact)!
// -----------------------------------------------------------------------------
template <int NT, bool P6, bool USE_V8, bool OUT_BF16, bool USE_PDL>
__global__ __launch_bounds__(256, 1)
void k_varA_w4a4_mb_resident(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    int32_t N, int32_t n_row_tiles, int32_t n_k128, int32_t n_k256,
    glimmer_tc::SegmentScale2Desc seg_s2, uint8_t p6_bo,
    glimmer_tc::Nvfp4ActMatrix x_nv, int32_t M,
    __nv_bfloat16* __restrict__ y_bf16,
    float* __restrict__ y_f32,
    float out_scale) {
  constexpr int M_TILE = NT * 8;
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;       // 0..7
  const int gid  = wid >> 2;       // 0 or 1 (two independent 4-warp Split-K groups!)
  const int swid = wid & 3;        // 0..3 within group
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const int rem  = min(M_TILE, M);
  const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const int src_a = (grp << 1) | (t4 & 1);

  // Exact k128 partition across 4 warps in each group (52->13 each, 32->8 each!)
  const int k128_beg = (swid * n_k128) / 4;
  const int k128_end = ((swid + 1) * n_k128) / 4;

  // Dynamic SMEM layout:
  //   s_bq2 : [n_k64][NT][32] of uint2   (n_k64 * NT * 256 B; K=6656,NT=2 -> 53,248 B)
  //   s_bs  : [n_k64][NT][8]  of uint32  (n_k64 * NT *  32 B; K=6656,NT=2 ->  6,656 B)
  //   s_red : [2][3][NT][32]  of float4  (2 * 3 * 2 * 512 B = 6,144 B)
  //   s_xs2 : [16]            of float   (64 B)
  // Total for K=6656, NT=2 = 66,112 B (64.6 KB <= 99 KB opt-in!)
  extern __shared__ uint8_t dyn_smem[];
  const int n_k64 = n_k128 << 1;
  uint2*    s_bq2 = reinterpret_cast<uint2*>(dyn_smem);
  uint32_t* s_bs  = reinterpret_cast<uint32_t*>(s_bq2 + static_cast<size_t>(n_k64) * NT * 32);
  float4*   s_red = reinterpret_cast<float4*>(
      reinterpret_cast<uint8_t*>(s_bs + static_cast<size_t>(n_k64) * NT * 8));
  float*    s_xs2 = reinterpret_cast<float*>(s_red + 2 * 3 * NT * 32);

  // Prefetch tile-0 weights for first rg BEFORE PDL wait!
  const int rg_stride = static_cast<int>(gridDim.x) * 2;
  const int rg0       = static_cast<int>(blockIdx.x) * 2 + gid;
  uint4 q0 = make_uint4(0u, 0u, 0u, 0u), q1 = make_uint4(0u, 0u, 0u, 0u);
  uint4 sfa_lane = make_uint4(0u, 0u, 0u, 0u);
  if (rg0 < n_row_tiles && k128_beg < k128_end) {
    ptx::ld_ef_256b<USE_V8>(
        q_tiles + static_cast<size_t>(rg0 * n_k128 + k128_beg) * 1024ull + (lane << 5), q0, q1);
    sfa_lane = ptx::load_scale_tile_ef<P6>(s_tiles, rg0 * n_k256 + (k128_beg >> 1), lane, bo4);
  }

  if constexpr (USE_PDL) ptx::pdl_wait();

  // Cooperatively load & transpose ENTIRE [M, K] x_nv into zero-conflict K-major SMEM ONCE!
  const int q_stride = x_nv.K_pad >> 1;
  const int s_stride = x_nv.K_pad >> 4;
  if (tid < M_TILE) {
    s_xs2[tid] = (tid < rem) ? (__ldg(x_nv.s2 + tid) * out_scale) : 0.0f;
  }
  const int total_qk64 = M_TILE * n_k64;
  for (int idx = tid; idx < total_qk64; idx += 256) {
    const int k64 = idx / M_TILE;
    const int tm  = idx - k64 * M_TILE;
    const int t   = tm >> 3;
    const int g   = tm & 7;
    uint4 lo = make_uint4(0u, 0u, 0u, 0u), hi = make_uint4(0u, 0u, 0u, 0u);
    uint32_t scv = 0u;
    if (tm < rem) {
      const uint8_t* qp = x_nv.q + static_cast<size_t>(tm) * q_stride + (k64 << 5);
      lo  = __ldg(reinterpret_cast<const uint4*>(qp));
      hi  = __ldg(reinterpret_cast<const uint4*>(qp + 16));
      scv = __ldg(reinterpret_cast<const uint32_t*>(
          x_nv.sc + static_cast<size_t>(tm) * s_stride + (k64 << 2)));
    }
    const size_t base_q = (static_cast<size_t>(k64) * NT + t) * 32 + (g << 2);
    s_bq2[base_q + 0] = make_uint2(lo.x, hi.x);
    s_bq2[base_q + 1] = make_uint2(lo.y, hi.y);
    s_bq2[base_q + 2] = make_uint2(lo.z, hi.z);
    s_bq2[base_q + 3] = make_uint2(lo.w, hi.w);
    s_bs[(static_cast<size_t>(k64) * NT + t) * 8 + g] = scv;
  }
  __syncthreads();

  for (int rg = rg0; rg < n_row_tiles; rg += rg_stride) {
    const int q_base  = rg * n_k128;
    const int s_base  = rg * n_k256;
    const int next_rg = rg + rg_stride;

    float acc[NT][4];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      acc[t][0] = 0.0f; acc[t][1] = 0.0f; acc[t][2] = 0.0f; acc[t][3] = 0.0f;
    }

    for (int k128 = k128_beg; k128 < k128_end; ++k128) {
      const bool has_next_k = (k128 + 1 < k128_end);
      uint4 nq0 = make_uint4(0u, 0u, 0u, 0u), nq1 = make_uint4(0u, 0u, 0u, 0u);
      if (has_next_k) {
        ptx::ld_ef_256b<USE_V8>(
            q_tiles + static_cast<size_t>(q_base + k128 + 1) * 1024ull + (lane << 5), nq0, nq1);
      } else if (next_rg < n_row_tiles) {
        ptx::ld_ef_256b<USE_V8>(
            q_tiles + static_cast<size_t>(next_rg * n_k128 + k128_beg) * 1024ull + (lane << 5),
            nq0, nq1);
      }

      const uint32_t sfa0_sh = __shfl_sync(0xFFFFFFFFu, (k128 & 1) ? sfa_lane.z : sfa_lane.x, src_a);
      const uint32_t sfa1_sh = __shfl_sync(0xFFFFFFFFu, (k128 & 1) ? sfa_lane.w : sfa_lane.y, src_a);
      const uint32_t sfa0 = (t4 < 2) ? sfa0_sh : 0u;
      const uint32_t sfa1 = (t4 < 2) ? sfa1_sh : 0u;

      uint4 next_sfa = sfa_lane;
      const bool need_new_s = ((k128 & 1) == 1) && has_next_k;
      if (need_new_s) {
        next_sfa = ptx::load_scale_tile_ef<P6>(s_tiles, s_base + ((k128 + 1) >> 1), lane, bo4);
      } else if (!has_next_k && next_rg < n_row_tiles) {
        next_sfa = ptx::load_scale_tile_ef<P6>(s_tiles, next_rg * n_k256 + (k128_beg >> 1), lane, bo4);
      }

      // K=64 half 0 (1 single bank-conflict-free LDS.64 per token-tile!)
      {
        const int k64 = k128 << 1;
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
          const uint2 b01 = s_bq2[(static_cast<size_t>(k64) * NT + t) * 32 + lane];
          const uint32_t sfb = (t4 == 0) ? s_bs[(static_cast<size_t>(k64) * NT + t) * 8 + grp] : 0u;
          glimmer_tc::detail::mma_m16n8k64_nvfp4(
              acc[t][0], acc[t][1], acc[t][2], acc[t][3],
              q0.x, q0.y, q0.z, q0.w, b01.x, b01.y, sfa0, sfb);
        }
      }
      // K=64 half 1
      {
        const int k64 = (k128 << 1) | 1;
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
          const uint2 b01 = s_bq2[(static_cast<size_t>(k64) * NT + t) * 32 + lane];
          const uint32_t sfb = (t4 == 0) ? s_bs[(static_cast<size_t>(k64) * NT + t) * 8 + grp] : 0u;
          glimmer_tc::detail::mma_m16n8k64_nvfp4(
              acc[t][0], acc[t][1], acc[t][2], acc[t][3],
              q1.x, q1.y, q1.z, q1.w, b01.x, b01.y, sfa1, sfb);
        }
      }

      q0 = nq0;
      q1 = nq1;
      if (need_new_s || !has_next_k) sfa_lane = next_sfa;
    }

    // Group-local 4-warp reduction using named barrier (group 0 & group 1 NEVER stall each other!)
    float4* g_red = s_red + gid * (3 * NT * 32);
    if (swid > 0) {
      #pragma unroll
      for (int t = 0; t < NT; ++t) {
        g_red[((swid - 1) * NT + t) * 32 + lane] =
            make_float4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
      }
    }
    if (gid == 0) ptx::bar_sync_named<1, 128>();
    else          ptx::bar_sync_named<2, 128>();

    if (swid == 0) {
      const int r0 = rg * 16 + grp;
      const int r8 = r0 + 8;
      const float ws0 = (r0 < N) ? seg_s2.get(r0) : 0.0f;
      const float ws8 = (r8 < N) ? seg_s2.get(r8) : 0.0f;
      #pragma unroll
      for (int t = 0; t < NT; ++t) {
        float a0 = acc[t][0], a1 = acc[t][1], a2 = acc[t][2], a3 = acc[t][3];
        #pragma unroll
        for (int w = 0; w < 3; ++w) {
          const float4 p = g_red[(w * NT + t) * 32 + lane];
          a0 += p.x; a1 += p.y; a2 += p.z; a3 += p.w;
        }
        const int tok0 = (t << 3) + (t4 << 1);
        const int tok1 = tok0 + 1;
        const float xs0 = s_xs2[tok0];
        const float xs1 = s_xs2[tok1];
        if (r0 < N) {
          if (tok0 < rem) {
            const float v = a0 * (ws0 * xs0);
            if constexpr (OUT_BF16) { if (y_bf16) y_bf16[static_cast<size_t>(tok0) * N + r0] = __float2bfloat16_rn(v); }
            if (y_f32) y_f32[static_cast<size_t>(tok0) * N + r0] = v;
          }
          if (tok1 < rem) {
            const float v = a1 * (ws0 * xs1);
            if constexpr (OUT_BF16) { if (y_bf16) y_bf16[static_cast<size_t>(tok1) * N + r0] = __float2bfloat16_rn(v); }
            if (y_f32) y_f32[static_cast<size_t>(tok1) * N + r0] = v;
          }
        }
        if (r8 < N) {
          if (tok0 < rem) {
            const float v = a2 * (ws8 * xs0);
            if constexpr (OUT_BF16) { if (y_bf16) y_bf16[static_cast<size_t>(tok0) * N + r8] = __float2bfloat16_rn(v); }
            if (y_f32) y_f32[static_cast<size_t>(tok0) * N + r8] = v;
          }
          if (tok1 < rem) {
            const float v = a3 * (ws8 * xs1);
            if constexpr (OUT_BF16) { if (y_bf16) y_bf16[static_cast<size_t>(tok1) * N + r8] = __float2bfloat16_rn(v); }
            if (y_f32) y_f32[static_cast<size_t>(tok1) * N + r8] = v;
          }
        }
      }
    }
    if (next_rg < n_row_tiles) {
      if (gid == 0) ptx::bar_sync_named<1, 128>();
      else          ptx::bar_sync_named<2, 128>();
    }
  }

  if constexpr (USE_PDL) ptx::pdl_launch_dependents();
}

// -----------------------------------------------------------------------------
// Clean parity-exact version of A3 with tracked stage index `cur_st`!
template <int NT, int WARPS, bool P6, bool USE_V8, bool OUT_BF16, bool USE_PDL>
__global__ __launch_bounds__(WARPS * 32, (NT <= 2 ? 3 : 2))
void k_varA_w4a4_mb_stream(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    int32_t N, int32_t n_row_tiles, int32_t n_k128, int32_t n_k256,
    glimmer_tc::SegmentScale2Desc seg_s2, uint8_t p6_bo,
    glimmer_tc::Nvfp4ActMatrix x_nv, int32_t M,
    __nv_bfloat16* __restrict__ y_bf16,
    float* __restrict__ y_f32,
    float out_scale) {
  constexpr int M_TILE  = NT * 8;
  constexpr int NTHR    = WARPS * 32;
  constexpr int K_CHUNK = WARPS * 256;
  constexpr int QB_TOK  = K_CHUNK >> 1;
  constexpr int SB_TOK  = K_CHUNK >> 4;
  constexpr int Q16_TOK = QB_TOK >> 4;
  constexpr int S16_TOK = SB_TOK >> 4;

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const int rem  = min(M_TILE, M);
  const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const int src_a = (grp << 1) | (t4 & 1);
  const int q_stride = x_nv.K_pad >> 1;
  const int s_stride = x_nv.K_pad >> 4;

  alignas(16) __shared__ uint8_t s_bq[2][M_TILE][QB_TOK];
  alignas(16) __shared__ uint8_t s_bs[2][M_TILE][SB_TOK];
  alignas(16) __shared__ float4  s_red[WARPS - 1][NT][32];
  __shared__ float s_xs2[M_TILE];

  const int rg0 = static_cast<int>(blockIdx.x);
  const int n_chunks = (n_k256 + WARPS - 1) / WARPS;

  uint4 q0 = make_uint4(0u, 0u, 0u, 0u), q1 = make_uint4(0u, 0u, 0u, 0u);
  uint4 sfa_lane = make_uint4(0u, 0u, 0u, 0u);
  if (rg0 < n_row_tiles && wid < n_k256) {
    ptx::ld_ef_256b<USE_V8>(
        q_tiles + static_cast<size_t>(rg0 * n_k128 + (wid << 1)) * 1024ull + (lane << 5), q0, q1);
    sfa_lane = ptx::load_scale_tile_ef<P6>(s_tiles, rg0 * n_k256 + wid, lane, bo4);
  }

  if constexpr (USE_PDL) ptx::pdl_wait();

  if (tid < M_TILE) {
    s_xs2[tid] = (tid < rem) ? (__ldg(x_nv.s2 + tid) * out_scale) : 0.0f;
  }

  auto load_x_chunk = [&](int stage, int ch) {
    const int k256_base  = ch * WARPS;
    const int valid_k256 = min(WARPS, n_k256 - k256_base);
    const int valid_q16  = valid_k256 << 3;
    const int valid_s16  = valid_k256;
    const size_t q_off_b = static_cast<size_t>(k256_base) * 128ull;
    const size_t s_off_b = static_cast<size_t>(k256_base) * 16ull;

    for (int idx = tid; idx < M_TILE * Q16_TOK; idx += NTHR) {
      const int tm = idx / Q16_TOK;
      const int c  = idx - tm * Q16_TOK;
      const int sw = c ^ (tm & 7);
      uint4* dst = reinterpret_cast<uint4*>(s_bq[stage][tm]) + sw;
      if (tm < rem && c < valid_q16) {
        ptx::cp_async_cg_16(dst, x_nv.q + static_cast<size_t>(tm) * q_stride + q_off_b + (c << 4));
      } else {
        *dst = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    for (int idx = tid; idx < M_TILE * S16_TOK; idx += NTHR) {
      const int tm = idx / S16_TOK;
      const int c  = idx - tm * S16_TOK;
      uint4* dst = reinterpret_cast<uint4*>(s_bs[stage][tm]) + c;
      if (tm < rem && c < valid_s16) {
        ptx::cp_async_cg_16(dst, x_nv.sc + static_cast<size_t>(tm) * s_stride + s_off_b + (c << 4));
      } else {
        *dst = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    ptx::cp_async_commit();
  };

  int cur_st = 0;
  if (rg0 < n_row_tiles && n_chunks > 0) {
    load_x_chunk(cur_st, 0);
  }

  for (int rg = rg0; rg < n_row_tiles; rg += static_cast<int>(gridDim.x)) {
    const int q_base  = rg * n_k128;
    const int s_base  = rg * n_k256;
    const int next_rg = rg + static_cast<int>(gridDim.x);

    float acc[NT][4];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      acc[t][0] = 0.0f; acc[t][1] = 0.0f; acc[t][2] = 0.0f; acc[t][3] = 0.0f;
    }

    for (int ch = 0; ch < n_chunks; ++ch) {
      const int st = cur_st;
      const bool has_next_ch = (ch + 1 < n_chunks);
      const bool has_next_any = has_next_ch || (next_rg < n_row_tiles);
      if (has_next_ch) {
        load_x_chunk(st ^ 1, ch + 1);
        ptx::cp_async_wait<1>();
      } else if (next_rg < n_row_tiles) {
        load_x_chunk(st ^ 1, 0);
        ptx::cp_async_wait<1>();
      } else {
        ptx::cp_async_wait<0>();
      }
      __syncthreads();

      const int k256 = ch * WARPS + wid;
      if (k256 < n_k256) {
        const int k128_0 = k256 << 1;
        const int k128_1 = k128_0 + 1;
        const bool has_k128_1 = (k128_1 < n_k128);

        uint4 q2 = make_uint4(0u, 0u, 0u, 0u), q3 = make_uint4(0u, 0u, 0u, 0u);
        if (has_k128_1) {
          ptx::ld_ef_256b<USE_V8>(
              q_tiles + static_cast<size_t>(q_base + k128_1) * 1024ull + (lane << 5), q2, q3);
        }

        const uint32_t sfa0_sh = __shfl_sync(0xFFFFFFFFu, sfa_lane.x, src_a); const uint32_t sfa0 = (t4 < 2) ? sfa0_sh : 0u;
        const uint32_t sfa1_sh = __shfl_sync(0xFFFFFFFFu, sfa_lane.y, src_a); const uint32_t sfa1 = (t4 < 2) ? sfa1_sh : 0u;
        const uint32_t sfa2_sh = __shfl_sync(0xFFFFFFFFu, sfa_lane.z, src_a); const uint32_t sfa2 = (t4 < 2) ? sfa2_sh : 0u;
        const uint32_t sfa3_sh = __shfl_sync(0xFFFFFFFFu, sfa_lane.w, src_a); const uint32_t sfa3 = (t4 < 2) ? sfa3_sh : 0u;

        // First k128 (s64 = wid*4 + 0, + 1)
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int s64 = (wid << 2) + h;
          const int c0  = (s64 << 1) ^ grp;
          const int c1  = ((s64 << 1) | 1) ^ grp;
          const int sb  = s64 << 2;
          const uint4 qv = (h == 0) ? q0 : q1;
          const uint32_t sf = (h == 0) ? sfa0 : sfa1;
          #pragma unroll
          for (int t = 0; t < NT; ++t) {
            const int tok = (t << 3) + grp;
            const uint32_t b0  = *reinterpret_cast<const uint32_t*>(&s_bq[st][tok][(c0 << 4) + (t4 << 2)]);
            const uint32_t b1  = *reinterpret_cast<const uint32_t*>(&s_bq[st][tok][(c1 << 4) + (t4 << 2)]);
            const uint32_t sfb = (t4 == 0) ? *reinterpret_cast<const uint32_t*>(&s_bs[st][tok][sb]) : 0u;
            glimmer_tc::detail::mma_m16n8k64_nvfp4(
                acc[t][0], acc[t][1], acc[t][2], acc[t][3],
                qv.x, qv.y, qv.z, qv.w, b0, b1, sf, sfb);
          }
        }

        // Prefetch next chunk/rg weights while running second k128
        uint4 nq0 = make_uint4(0u, 0u, 0u, 0u), nq1 = make_uint4(0u, 0u, 0u, 0u);
        uint4 next_sfa = make_uint4(0u, 0u, 0u, 0u);
        const int next_k256 = (ch + 1) * WARPS + wid;
        if (has_next_ch && next_k256 < n_k256) {
          ptx::ld_ef_256b<USE_V8>(
              q_tiles + static_cast<size_t>(q_base + (next_k256 << 1)) * 1024ull + (lane << 5),
              nq0, nq1);
          next_sfa = ptx::load_scale_tile_ef<P6>(s_tiles, s_base + next_k256, lane, bo4);
        } else if (!has_next_ch && next_rg < n_row_tiles && wid < n_k256) {
          ptx::ld_ef_256b<USE_V8>(
              q_tiles + static_cast<size_t>(next_rg * n_k128 + (wid << 1)) * 1024ull + (lane << 5),
              nq0, nq1);
          next_sfa = ptx::load_scale_tile_ef<P6>(s_tiles, next_rg * n_k256 + wid, lane, bo4);
        }

        if (has_k128_1) {
          #pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int s64 = (wid << 2) + 2 + h;
            const int c0  = (s64 << 1) ^ grp;
            const int c1  = ((s64 << 1) | 1) ^ grp;
            const int sb  = s64 << 2;
            const uint4 qv = (h == 0) ? q2 : q3;
            const uint32_t sf = (h == 0) ? sfa2 : sfa3;
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
              const int tok = (t << 3) + grp;
              const uint32_t b0  = *reinterpret_cast<const uint32_t*>(&s_bq[st][tok][(c0 << 4) + (t4 << 2)]);
              const uint32_t b1  = *reinterpret_cast<const uint32_t*>(&s_bq[st][tok][(c1 << 4) + (t4 << 2)]);
              const uint32_t sfb = (t4 == 0) ? *reinterpret_cast<const uint32_t*>(&s_bs[st][tok][sb]) : 0u;
              glimmer_tc::detail::mma_m16n8k64_nvfp4(
                  acc[t][0], acc[t][1], acc[t][2], acc[t][3],
                  qv.x, qv.y, qv.z, qv.w, b0, b1, sf, sfb);
            }
          }
        }
        q0 = nq0;
        q1 = nq1;
        sfa_lane = next_sfa;
      } else if (!has_next_ch && next_rg < n_row_tiles && wid < n_k256) {
        ptx::ld_ef_256b<USE_V8>(
            q_tiles + static_cast<size_t>(next_rg * n_k128 + (wid << 1)) * 1024ull + (lane << 5),
            q0, q1);
        sfa_lane = ptx::load_scale_tile_ef<P6>(s_tiles, next_rg * n_k256 + wid, lane, bo4);
      }

      if (has_next_any) cur_st ^= 1;
      if (has_next_ch) __syncthreads();
    }

    if (wid > 0) {
      #pragma unroll
      for (int t = 0; t < NT; ++t) {
        s_red[wid - 1][t][lane] = make_float4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
      }
    }
    __syncthreads();

    if (wid == 0) {
      const int r0 = rg * 16 + grp;
      const int r8 = r0 + 8;
      const float ws0 = (r0 < N) ? seg_s2.get(r0) : 0.0f;
      const float ws8 = (r8 < N) ? seg_s2.get(r8) : 0.0f;
      #pragma unroll
      for (int t = 0; t < NT; ++t) {
        float a0 = acc[t][0], a1 = acc[t][1], a2 = acc[t][2], a3 = acc[t][3];
        #pragma unroll
        for (int w = 0; w < WARPS - 1; ++w) {
          const float4 p = s_red[w][t][lane];
          a0 += p.x; a1 += p.y; a2 += p.z; a3 += p.w;
        }
        const int tok0 = (t << 3) + (t4 << 1);
        const int tok1 = tok0 + 1;
        const float xs0 = s_xs2[tok0];
        const float xs1 = s_xs2[tok1];
        if (r0 < N) {
          if (tok0 < rem) {
            const float v = a0 * (ws0 * xs0);
            if constexpr (OUT_BF16) { if (y_bf16) y_bf16[static_cast<size_t>(tok0) * N + r0] = __float2bfloat16_rn(v); }
            if (y_f32) y_f32[static_cast<size_t>(tok0) * N + r0] = v;
          }
          if (tok1 < rem) {
            const float v = a1 * (ws0 * xs1);
            if constexpr (OUT_BF16) { if (y_bf16) y_bf16[static_cast<size_t>(tok1) * N + r0] = __float2bfloat16_rn(v); }
            if (y_f32) y_f32[static_cast<size_t>(tok1) * N + r0] = v;
          }
        }
        if (r8 < N) {
          if (tok0 < rem) {
            const float v = a2 * (ws8 * xs0);
            if constexpr (OUT_BF16) { if (y_bf16) y_bf16[static_cast<size_t>(tok0) * N + r8] = __float2bfloat16_rn(v); }
            if (y_f32) y_f32[static_cast<size_t>(tok0) * N + r8] = v;
          }
          if (tok1 < rem) {
            const float v = a3 * (ws8 * xs1);
            if constexpr (OUT_BF16) { if (y_bf16) y_bf16[static_cast<size_t>(tok1) * N + r8] = __float2bfloat16_rn(v); }
            if (y_f32) y_f32[static_cast<size_t>(tok1) * N + r8] = v;
          }
        }
      }
    }
    if (next_rg < n_row_tiles) __syncthreads();
  }

  if constexpr (USE_PDL) ptx::pdl_launch_dependents();
}

// =============================================================================
// VARIANT B: TMA 1D/2D cp.async.bulk...L2::cache_hint (L2_EVICT_FIRST) +
//            Warp-Specialized 3-Stage SMEM Producer/Consumer + m16n8k64
// =============================================================================

// -----------------------------------------------------------------------------
// B1. M=1 Warp-Specialized 3-Stage TMA 1D Producer/Consumer (all 4 shapes!)
//     - 4 consumer warps (wid 0..3) + 1 dedicated TMA producer warp (wid 4)
//     - Producer streams contiguous 8 KB q_tiles + 768 B s_tiles per stage
//       across ALL rgs without EVER stopping at consumer rg reductions!
// -----------------------------------------------------------------------------
template <int C_WARPS, bool P6, bool OUT_BF16, bool USE_PDL>
__global__ __launch_bounds__((C_WARPS + 1) * 32, 2)
void k_varB_tma_w4a4_m1(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    int32_t N, int32_t n_row_tiles, int32_t n_k128, int32_t n_k256,
    glimmer_tc::SegmentScale2Desc seg_s2, uint8_t p6_bo,
    glimmer_tc::Nvfp4ActMatrix x_nv,
    __nv_bfloat16* __restrict__ y_bf16,
    float* __restrict__ y_f32,
    float out_scale) {
  constexpr int STAGES   = 3;
  constexpr int NTHR     = (C_WARPS + 1) * 32;
  constexpr int S_TILE_B = P6 ? 192 : 256;
  constexpr int Q_STG_B  = C_WARPS * 2048;      // 8192 B for C_WARPS=4
  constexpr int S_STG_B  = C_WARPS * S_TILE_B;  // 768 B (P6) / 1024 B (P8)

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const int src_a = (grp << 1) | (t4 & 1);

  __shared__ alignas(128) uint8_t s_q[STAGES][Q_STG_B];
  __shared__ alignas(128) uint8_t s_s[STAGES][S_STG_B];
  __shared__ alignas(16)  uint8_t s_bq[12288];
  __shared__ alignas(16)  uint8_t s_bs[1536];
  __shared__ alignas(16)  float   s_red[C_WARPS][16];
  __shared__ alignas(8)   uint64_t mbar_full[STAGES];
  __shared__ alignas(8)   uint64_t mbar_empty[STAGES];

  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      ptx::mbarrier_init(&mbar_full[s], 1u);
      ptx::mbarrier_init(&mbar_empty[s], static_cast<uint32_t>(C_WARPS));
    }
    ptx::fence_proxy_async_shared_cta();
  }
  __syncthreads();

  if constexpr (USE_PDL) ptx::pdl_wait();

  const int q_u4 = x_nv.K_pad >> 5;
  const int s_u4 = x_nv.K_pad >> 8;
  const uint4* xq4 = reinterpret_cast<const uint4*>(x_nv.q);
  const uint4* xs4 = reinterpret_cast<const uint4*>(x_nv.sc);
  uint4* sq4 = reinterpret_cast<uint4*>(s_bq);
  uint4* ss4 = reinterpret_cast<uint4*>(s_bs);
  for (int i = tid; i < q_u4; i += NTHR) sq4[i] = __ldg(xq4 + i);
  for (int i = tid; i < s_u4; i += NTHR) ss4[i] = __ldg(xs4 + i);
  const float xs = __ldg(x_nv.s2) * out_scale;
  __syncthreads();

  const int n_chunks = (n_k256 + C_WARPS - 1) / C_WARPS;

  if (wid == C_WARPS) {
    // Dedicated TMA Producer Warp: streams 8KB+768B bulk DMA continuously across all rgs!
    if (lane == 0) {
      int stg = 0;
      uint32_t empty_par = 0u;
      int issued = 0;
      for (int rg = static_cast<int>(blockIdx.x); rg < n_row_tiles; rg += static_cast<int>(gridDim.x)) {
        const size_t q_rg_off = static_cast<size_t>(rg) * n_k128 * 1024ull;
        const size_t s_rg_off = static_cast<size_t>(rg) * n_k256 * S_TILE_B;
        for (int ch = 0; ch < n_chunks; ++ch) {
          if (issued >= STAGES) {
            ptx::mbarrier_wait_parity(&mbar_empty[stg], (empty_par >> stg) & 1u);
            empty_par ^= (1u << stg);
          }
          const int k256_base = ch * C_WARPS;
          const int k128_base = k256_base << 1;
          const int cnt_k256  = min(C_WARPS, n_k256 - k256_base);
          const int cnt_k128  = min(C_WARPS * 2, n_k128 - k128_base);
          const uint32_t qb   = static_cast<uint32_t>(cnt_k128) * 1024u;
          const uint32_t sb   = static_cast<uint32_t>(cnt_k256) * S_TILE_B;
          ptx::mbarrier_expect_tx(&mbar_full[stg], qb + sb);
          ptx::tma1d_ef(s_q[stg], q_tiles + q_rg_off + static_cast<size_t>(k128_base) * 1024ull,
                        qb, &mbar_full[stg]);
          ptx::tma1d_ef(s_s[stg], s_tiles + s_rg_off + static_cast<size_t>(k256_base) * S_TILE_B,
                        sb, &mbar_full[stg]);
          ++issued;
          if (++stg == STAGES) stg = 0;
        }
      }
    }
  } else {
    // Consumer Warps (wid 0..C_WARPS-1): zero global loads, pure SMEM -> m16n8k64!
    int stg = 0;
    uint32_t full_par = 0u;
    for (int rg = static_cast<int>(blockIdx.x); rg < n_row_tiles; rg += static_cast<int>(gridDim.x)) {
      float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
      for (int ch = 0; ch < n_chunks; ++ch) {
        ptx::mbarrier_wait_parity(&mbar_full[stg], (full_par >> stg) & 1u);
        full_par ^= (1u << stg);

        const int k256 = ch * C_WARPS + wid;
        if (k256 < n_k256) {
          const int k128_0 = k256 << 1;
          const int k128_1 = k128_0 + 1;
          const uint4* qp = reinterpret_cast<const uint4*>(s_q[stg] + wid * 2048);
          const uint4 q0 = qp[lane * 2 + 0];
          const uint4 q1 = qp[lane * 2 + 1];
          const uint4 sfa = ptx::unpack_scale_tile_smem<P6>(s_s[stg] + wid * S_TILE_B, lane, bo4);

          const uint32_t sfa0_sh = __shfl_sync(0xFFFFFFFFu, sfa.x, src_a); const uint32_t sfa0 = (t4 < 2) ? sfa0_sh : 0u;
          const uint32_t sfa1_sh = __shfl_sync(0xFFFFFFFFu, sfa.y, src_a); const uint32_t sfa1 = (t4 < 2) ? sfa1_sh : 0u;
          const uint32_t sfa2_sh = __shfl_sync(0xFFFFFFFFu, sfa.z, src_a); const uint32_t sfa2 = (t4 < 2) ? sfa2_sh : 0u;
          const uint32_t sfa3_sh = __shfl_sync(0xFFFFFFFFu, sfa.w, src_a); const uint32_t sfa3 = (t4 < 2) ? sfa3_sh : 0u;

          const int kb0 = k128_0 * 64;
          const int sb0 = k128_0 * 8;
          {
            const uint32_t b0 = (grp == 0) ? *reinterpret_cast<const uint32_t*>(&s_bq[kb0 +  0 + (t4 << 2)]) : 0u;
            const uint32_t b1 = (grp == 0) ? *reinterpret_cast<const uint32_t*>(&s_bq[kb0 + 16 + (t4 << 2)]) : 0u;
            const uint32_t sf = (lane == 0) ? *reinterpret_cast<const uint32_t*>(&s_bs[sb0 + 0]) : 0u;
            glimmer_tc::detail::mma_m16n8k64_nvfp4(d0, d1, d2, d3, q0.x, q0.y, q0.z, q0.w, b0, b1, sfa0, sf);
          }
          {
            const uint32_t b0 = (grp == 0) ? *reinterpret_cast<const uint32_t*>(&s_bq[kb0 + 32 + (t4 << 2)]) : 0u;
            const uint32_t b1 = (grp == 0) ? *reinterpret_cast<const uint32_t*>(&s_bq[kb0 + 48 + (t4 << 2)]) : 0u;
            const uint32_t sf = (lane == 0) ? *reinterpret_cast<const uint32_t*>(&s_bs[sb0 + 4]) : 0u;
            glimmer_tc::detail::mma_m16n8k64_nvfp4(d0, d1, d2, d3, q1.x, q1.y, q1.z, q1.w, b0, b1, sfa1, sf);
          }
          if (k128_1 < n_k128) {
            const uint4 q2 = qp[64 + lane * 2 + 0];
            const uint4 q3 = qp[64 + lane * 2 + 1];
            const int kb1 = k128_1 * 64;
            const int sb1 = k128_1 * 8;
            {
              const uint32_t b0 = (grp == 0) ? *reinterpret_cast<const uint32_t*>(&s_bq[kb1 +  0 + (t4 << 2)]) : 0u;
              const uint32_t b1 = (grp == 0) ? *reinterpret_cast<const uint32_t*>(&s_bq[kb1 + 16 + (t4 << 2)]) : 0u;
              const uint32_t sf = (lane == 0) ? *reinterpret_cast<const uint32_t*>(&s_bs[sb1 + 0]) : 0u;
              glimmer_tc::detail::mma_m16n8k64_nvfp4(d0, d1, d2, d3, q2.x, q2.y, q2.z, q2.w, b0, b1, sfa2, sf);
            }
            {
              const uint32_t b0 = (grp == 0) ? *reinterpret_cast<const uint32_t*>(&s_bq[kb1 + 32 + (t4 << 2)]) : 0u;
              const uint32_t b1 = (grp == 0) ? *reinterpret_cast<const uint32_t*>(&s_bq[kb1 + 48 + (t4 << 2)]) : 0u;
              const uint32_t sf = (lane == 0) ? *reinterpret_cast<const uint32_t*>(&s_bs[sb1 + 4]) : 0u;
              glimmer_tc::detail::mma_m16n8k64_nvfp4(d0, d1, d2, d3, q3.x, q3.y, q3.z, q3.w, b0, b1, sfa3, sf);
            }
          }
        }

        // Release stage back to TMA producer warp!
        __syncwarp();
        if (lane == 0) ptx::mbarrier_arrive(&mbar_empty[stg]);
        if (++stg == STAGES) stg = 0;
      }

      // Reduce across consumer warps ONLY (producer warp keeps streaming next rg!)
      if (t4 == 0) {
        s_red[wid][grp]     = d0;
        s_red[wid][grp + 8] = d2;
      }
      ptx::bar_sync_named<1, C_WARPS * 32>();
      if (wid == 0 && lane < 16) {
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < C_WARPS; ++w) sum += s_red[w][lane];
        const int row = rg * 16 + lane;
        if (row < N) {
          const float v = sum * (seg_s2.get(row) * xs);
          if constexpr (OUT_BF16) { if (y_bf16) y_bf16[row] = __float2bfloat16_rn(v); }
          if (y_f32) y_f32[row] = v;
        }
      }
      ptx::bar_sync_named<1, C_WARPS * 32>();
    }
  }

  __syncthreads();
  if constexpr (USE_PDL) ptx::pdl_launch_dependents();
}

// -----------------------------------------------------------------------------
// B2. M=2..64 Warp-Specialized TMA 1D + 2D (tma2d_normal + prefetch.tensormap)
//     Works for ALL 4 shapes including Down [6656, 19968] (0 global loads in
//     consumer warps; producer issues TMA1D for W + TMA2D for X on 1 mbarrier!)
//     - NT=2 (M<=16), STAGES=3, K128_PER_WARP=2 -> K_STAGE=1024
//     - NT=4 (M<=32), STAGES=3, K128_PER_WARP=1 -> 47.6 KiB <= 48 KiB (PDL!)
//     - NT=8 (M<=64), STAGES=2, K128_PER_WARP=1 -> 58.4 KiB <= 99 KiB
// -----------------------------------------------------------------------------
template <int C_WARPS, int NT, int STAGES, int K128_PER_WARP, bool P6>
static constexpr size_t varB_tma2d_w4a4_smem_bytes() {
  constexpr int M_TILE   = NT * 8;
  constexpr int S_TILE_B = P6 ? 192 : 256;
  constexpr int Q_STG_B  = C_WARPS * K128_PER_WARP * 1024;
  constexpr int S_STG_B  = ((C_WARPS * K128_PER_WARP) / 2) * S_TILE_B;
  constexpr int XQ_ROW_B = C_WARPS * K128_PER_WARP * 64;
  constexpr int XS_ROW_B = C_WARPS * K128_PER_WARP * 8;
  constexpr size_t off_xq = (static_cast<size_t>(STAGES * (Q_STG_B + S_STG_B)) + 127ull) & ~127ull;
  constexpr size_t off_red = (off_xq + static_cast<size_t>(STAGES * (M_TILE * XQ_ROW_B + M_TILE * XS_ROW_B)) + 15ull) & ~15ull;
  constexpr size_t off_mbar = (off_red + static_cast<size_t>((C_WARPS - 1) * NT * 32) * sizeof(float4) +
                               static_cast<size_t>(M_TILE) * sizeof(float) + 7ull) & ~7ull;
  return off_mbar + static_cast<size_t>(2 * STAGES) * sizeof(uint64_t);
}

template <int C_WARPS, int NT, bool P6, bool OUT_BF16, bool USE_PDL,
          int STAGES = (NT <= 4 ? 3 : 2), int K128_PER_WARP = (NT <= 2 ? 2 : 1)>
__global__ __launch_bounds__((C_WARPS + 1) * 32, (NT <= 4 && K128_PER_WARP == 1) ? 2 : 1)
void k_varB_tma2d_w4a4_mb(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    const __grid_constant__ CUtensorMap tmap_xq,
    const __grid_constant__ CUtensorMap tmap_xs,
    int32_t N, int32_t n_row_tiles, int32_t n_k128, int32_t n_k256,
    glimmer_tc::SegmentScale2Desc seg_s2, uint8_t p6_bo,
    const float* __restrict__ x_s2, int32_t M,
    __nv_bfloat16* __restrict__ y_bf16,
    float* __restrict__ y_f32,
    float out_scale) {
  static_assert(K128_PER_WARP == 1 || K128_PER_WARP == 2, "K128_PER_WARP must be 1 or 2");
  constexpr int M_TILE   = NT * 8;
  constexpr int S_TILE_B = P6 ? 192 : 256;
  constexpr int Q_STG_B  = C_WARPS * K128_PER_WARP * 1024;
  constexpr int S_STG_B  = ((C_WARPS * K128_PER_WARP) / 2) * S_TILE_B;
  constexpr int XQ_ROW_B = C_WARPS * K128_PER_WARP * 64;
  constexpr int XS_ROW_B = C_WARPS * K128_PER_WARP * 8;
  constexpr int XQ_STG_B = M_TILE * XQ_ROW_B;
  constexpr int XS_STG_B = M_TILE * XS_ROW_B;

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const int rem  = min(M_TILE, M);
  const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const int src_a = (grp << 1) | (t4 & 1);

  extern __shared__ uint8_t dyn_smem[];
  uint8_t*  s_q_base   = dyn_smem;
  uint8_t*  s_s_base   = s_q_base + STAGES * Q_STG_B;
  constexpr size_t off_xq = (static_cast<size_t>(STAGES * (Q_STG_B + S_STG_B)) + 127ull) & ~127ull;
  uint8_t*  s_xq_base  = dyn_smem + off_xq;
  uint8_t*  s_xs_base  = s_xq_base + STAGES * XQ_STG_B;
  constexpr size_t off_red = (off_xq + static_cast<size_t>(STAGES * (XQ_STG_B + XS_STG_B)) + 15ull) & ~15ull;
  float4*   s_red      = reinterpret_cast<float4*>(dyn_smem + off_red);
  float*    s_xs2      = reinterpret_cast<float*>(s_red + (C_WARPS - 1) * NT * 32);
  constexpr size_t off_mbar = (off_red + static_cast<size_t>((C_WARPS - 1) * NT * 32) * sizeof(float4) +
                               static_cast<size_t>(M_TILE) * sizeof(float) + 7ull) & ~7ull;
  uint64_t* mbar_full  = reinterpret_cast<uint64_t*>(dyn_smem + off_mbar);
  uint64_t* mbar_empty = mbar_full + STAGES;

  if (tid == 0) {
    ptx::prefetch_tensormap(&tmap_xq);
    ptx::prefetch_tensormap(&tmap_xs);
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      ptx::mbarrier_init(&mbar_full[s], 1u);
      ptx::mbarrier_init(&mbar_empty[s], static_cast<uint32_t>(C_WARPS));
    }
    ptx::fence_proxy_async_shared_cta();
  }
  __syncthreads();

  if constexpr (USE_PDL) ptx::pdl_wait();

  if (tid < M_TILE) {
    s_xs2[tid] = (tid < rem) ? (__ldg(x_s2 + tid) * out_scale) : 0.0f;
  }
  __syncthreads();

  const int n_chunks = (K128_PER_WARP == 2)
      ? ((n_k256 + C_WARPS - 1) / C_WARPS)
      : ((n_k128 + C_WARPS - 1) / C_WARPS);

  if (wid == C_WARPS) {
    if (lane == 0) {
      int stg = 0;
      uint32_t empty_par = 0u;
      int issued = 0;
      for (int rg = static_cast<int>(blockIdx.x); rg < n_row_tiles; rg += static_cast<int>(gridDim.x)) {
        const size_t q_rg_off = static_cast<size_t>(rg) * n_k128 * 1024ull;
        const size_t s_rg_off = static_cast<size_t>(rg) * n_k256 * S_TILE_B;
        for (int ch = 0; ch < n_chunks; ++ch) {
          if (issued >= STAGES) {
            ptx::mbarrier_wait_parity(&mbar_empty[stg], (empty_par >> stg) & 1u);
            empty_par ^= (1u << stg);
          }
          const int k128_base = ch * (C_WARPS * K128_PER_WARP);
          const int k256_base = k128_base >> 1;
          const int cnt_k128  = min(C_WARPS * K128_PER_WARP, n_k128 - k128_base);
          const int cnt_k256  = min((C_WARPS * K128_PER_WARP) / 2, n_k256 - k256_base);
          const uint32_t qb   = static_cast<uint32_t>(cnt_k128) * 1024u;
          const uint32_t sb   = static_cast<uint32_t>(cnt_k256) * S_TILE_B;

          const uint32_t tx_total = qb + sb + XQ_STG_B + XS_STG_B;
          ptx::mbarrier_expect_tx(&mbar_full[stg], tx_total);
          ptx::tma1d_ef(s_q_base + stg * Q_STG_B,
                        q_tiles + q_rg_off + static_cast<size_t>(k128_base) * 1024ull,
                        qb, &mbar_full[stg]);
          ptx::tma1d_ef(s_s_base + stg * S_STG_B,
                        s_tiles + s_rg_off + static_cast<size_t>(k256_base) * S_TILE_B,
                        sb, &mbar_full[stg]);
          ptx::tma2d_normal(s_xq_base + stg * XQ_STG_B, &tmap_xq,
                            (k128_base * 64) >> 2, 0, &mbar_full[stg]);
          ptx::tma2d_normal(s_xs_base + stg * XS_STG_B, &tmap_xs,
                            (k128_base * 8) >> 2, 0, &mbar_full[stg]);
          ++issued;
          if (++stg == STAGES) stg = 0;
        }
      }
    }
  } else {
    int stg = 0;
    uint32_t full_par = 0u;
    for (int rg = static_cast<int>(blockIdx.x); rg < n_row_tiles; rg += static_cast<int>(gridDim.x)) {
      float acc[NT][4];
      #pragma unroll
      for (int t = 0; t < NT; ++t) {
        acc[t][0] = 0.0f; acc[t][1] = 0.0f; acc[t][2] = 0.0f; acc[t][3] = 0.0f;
      }

      for (int ch = 0; ch < n_chunks; ++ch) {
        ptx::mbarrier_wait_parity(&mbar_full[stg], (full_par >> stg) & 1u);
        full_par ^= (1u << stg);

        if constexpr (K128_PER_WARP == 2) {
          const int k256 = ch * C_WARPS + wid;
          if (k256 < n_k256) {
            const int k128_0 = k256 << 1;
            const int k128_1 = k128_0 + 1;
            const uint4* qp = reinterpret_cast<const uint4*>(s_q_base + stg * Q_STG_B + wid * 2048);
            const uint4 sfa = ptx::unpack_scale_tile_smem<P6>(
                s_s_base + stg * S_STG_B + wid * S_TILE_B, lane, bo4);

            const uint32_t sfa0_sh = __shfl_sync(0xFFFFFFFFu, sfa.x, src_a); const uint32_t sfa0 = (t4 < 2) ? sfa0_sh : 0u;
            const uint32_t sfa1_sh = __shfl_sync(0xFFFFFFFFu, sfa.y, src_a); const uint32_t sfa1 = (t4 < 2) ? sfa1_sh : 0u;
            const uint32_t sfa2_sh = __shfl_sync(0xFFFFFFFFu, sfa.z, src_a); const uint32_t sfa2 = (t4 < 2) ? sfa2_sh : 0u;
            const uint32_t sfa3_sh = __shfl_sync(0xFFFFFFFFu, sfa.w, src_a); const uint32_t sfa3 = (t4 < 2) ? sfa3_sh : 0u;

            const uint8_t* xq_stg = s_xq_base + stg * XQ_STG_B;
            const uint8_t* xs_stg = s_xs_base + stg * XS_STG_B;

            const uint4 q0 = qp[lane * 2 + 0];
            const uint4 q1 = qp[lane * 2 + 1];
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
              const int xq_col = wid * 128 + h * 32 + (t4 << 2);
              const int xs_col = wid * 16 + h * 4;
              const uint4 qv = (h == 0) ? q0 : q1;
              const uint32_t sf = (h == 0) ? sfa0 : sfa1;
              #pragma unroll
              for (int t = 0; t < NT; ++t) {
                const int tok = (t << 3) + grp;
                const uint32_t b0  = *reinterpret_cast<const uint32_t*>(xq_stg + tok * XQ_ROW_B + xq_col);
                const uint32_t b1  = *reinterpret_cast<const uint32_t*>(xq_stg + tok * XQ_ROW_B + xq_col + 16);
                const uint32_t sfb = (t4 == 0) ? *reinterpret_cast<const uint32_t*>(xs_stg + tok * XS_ROW_B + xs_col) : 0u;
                glimmer_tc::detail::mma_m16n8k64_nvfp4(
                    acc[t][0], acc[t][1], acc[t][2], acc[t][3],
                    qv.x, qv.y, qv.z, qv.w, b0, b1, sf, sfb);
              }
            }
            if (k128_1 < n_k128) {
              const uint4 q2 = qp[64 + lane * 2 + 0];
              const uint4 q3 = qp[64 + lane * 2 + 1];
              #pragma unroll
              for (int h = 0; h < 2; ++h) {
                const int xq_col = wid * 128 + 64 + h * 32 + (t4 << 2);
                const int xs_col = wid * 16 + 8 + h * 4;
                const uint4 qv = (h == 0) ? q2 : q3;
                const uint32_t sf = (h == 0) ? sfa2 : sfa3;
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                  const int tok = (t << 3) + grp;
                  const uint32_t b0  = *reinterpret_cast<const uint32_t*>(xq_stg + tok * XQ_ROW_B + xq_col);
                  const uint32_t b1  = *reinterpret_cast<const uint32_t*>(xq_stg + tok * XQ_ROW_B + xq_col + 16);
                  const uint32_t sfb = (t4 == 0) ? *reinterpret_cast<const uint32_t*>(xs_stg + tok * XS_ROW_B + xs_col) : 0u;
                  glimmer_tc::detail::mma_m16n8k64_nvfp4(
                      acc[t][0], acc[t][1], acc[t][2], acc[t][3],
                      qv.x, qv.y, qv.z, qv.w, b0, b1, sf, sfb);
                }
              }
            }
          }
        } else {
          const int k128 = ch * C_WARPS + wid;
          if (k128 < n_k128) {
            const int s_loc = wid >> 1;
            const int s_odd = wid & 1;
            const uint4* qp = reinterpret_cast<const uint4*>(s_q_base + stg * Q_STG_B + wid * 1024);
            const uint4 q0 = qp[lane * 2 + 0];
            const uint4 q1 = qp[lane * 2 + 1];
            const uint4 sfa = ptx::unpack_scale_tile_smem<P6>(
                s_s_base + stg * S_STG_B + s_loc * S_TILE_B, lane, bo4);
            const uint32_t sfa0_sh = __shfl_sync(0xFFFFFFFFu, s_odd ? sfa.z : sfa.x, src_a);
            const uint32_t sfa1_sh = __shfl_sync(0xFFFFFFFFu, s_odd ? sfa.w : sfa.y, src_a);
            const uint32_t sfa0 = (t4 < 2) ? sfa0_sh : 0u;
            const uint32_t sfa1 = (t4 < 2) ? sfa1_sh : 0u;
            const uint8_t* xq_stg = s_xq_base + stg * XQ_STG_B;
            const uint8_t* xs_stg = s_xs_base + stg * XS_STG_B;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
              const int xq_col = wid * 64 + h * 32 + (t4 << 2);
              const int xs_col = wid * 8 + h * 4;
              const uint4 qv = (h == 0) ? q0 : q1;
              const uint32_t sf = (h == 0) ? sfa0 : sfa1;
              #pragma unroll
              for (int t = 0; t < NT; ++t) {
                const int tok = (t << 3) + grp;
                const uint32_t b0  = *reinterpret_cast<const uint32_t*>(xq_stg + tok * XQ_ROW_B + xq_col);
                const uint32_t b1  = *reinterpret_cast<const uint32_t*>(xq_stg + tok * XQ_ROW_B + xq_col + 16);
                const uint32_t sfb = (t4 == 0) ? *reinterpret_cast<const uint32_t*>(xs_stg + tok * XS_ROW_B + xs_col) : 0u;
                glimmer_tc::detail::mma_m16n8k64_nvfp4(
                    acc[t][0], acc[t][1], acc[t][2], acc[t][3],
                    qv.x, qv.y, qv.z, qv.w, b0, b1, sf, sfb);
              }
            }
          }
        }

        __syncwarp();
        if (lane == 0) ptx::mbarrier_arrive(&mbar_empty[stg]);
        if (++stg == STAGES) stg = 0;
      }

      if (wid > 0) {
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
          s_red[((wid - 1) * NT + t) * 32 + lane] =
              make_float4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
        }
      }
      ptx::bar_sync_named<1, C_WARPS * 32>();
      if (wid == 0) {
        const int r0 = rg * 16 + grp;
        const int r8 = r0 + 8;
        const float ws0 = (r0 < N) ? seg_s2.get(r0) : 0.0f;
        const float ws8 = (r8 < N) ? seg_s2.get(r8) : 0.0f;
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
          float a0 = acc[t][0], a1 = acc[t][1], a2 = acc[t][2], a3 = acc[t][3];
          #pragma unroll
          for (int w = 0; w < C_WARPS - 1; ++w) {
            const float4 p = s_red[(w * NT + t) * 32 + lane];
            a0 += p.x; a1 += p.y; a2 += p.z; a3 += p.w;
          }
          const int tok0 = (t << 3) + (t4 << 1);
          const int tok1 = tok0 + 1;
          const float xs0 = s_xs2[tok0];
          const float xs1 = s_xs2[tok1];
          if (r0 < N) {
            if (tok0 < rem) {
              const float v = a0 * (ws0 * xs0);
              if constexpr (OUT_BF16) { if (y_bf16) y_bf16[static_cast<size_t>(tok0) * N + r0] = __float2bfloat16_rn(v); }
              if (y_f32) y_f32[static_cast<size_t>(tok0) * N + r0] = v;
            }
            if (tok1 < rem) {
              const float v = a1 * (ws0 * xs1);
              if constexpr (OUT_BF16) { if (y_bf16) y_bf16[static_cast<size_t>(tok1) * N + r0] = __float2bfloat16_rn(v); }
              if (y_f32) y_f32[static_cast<size_t>(tok1) * N + r0] = v;
            }
          }
          if (r8 < N) {
            if (tok0 < rem) {
              const float v = a2 * (ws8 * xs0);
              if constexpr (OUT_BF16) { if (y_bf16) y_bf16[static_cast<size_t>(tok0) * N + r8] = __float2bfloat16_rn(v); }
              if (y_f32) y_f32[static_cast<size_t>(tok0) * N + r8] = v;
            }
            if (tok1 < rem) {
              const float v = a3 * (ws8 * xs1);
              if constexpr (OUT_BF16) { if (y_bf16) y_bf16[static_cast<size_t>(tok1) * N + r8] = __float2bfloat16_rn(v); }
              if (y_f32) y_f32[static_cast<size_t>(tok1) * N + r8] = v;
            }
          }
        }
      }
      ptx::bar_sync_named<1, C_WARPS * 32>();
    }
  }

  __syncthreads();
  if constexpr (USE_PDL) ptx::pdl_launch_dependents();
}

// =============================================================================
// VARIANT C: 48-SM Persistent Fused GateUp [39936,6656] -> Inline SwiGLU ->
//            Inline NVFP4 (cvt.rn.satfinite.e2m1x2.f32) Epilogue
//            1248 inter-tiles / 48 SMs = 26.000 EXACT tiles/SM!
//            52 k128 tiles / 4 warps = 13.000 EXACT tiles/warp!
//            ZERO [M, 19968] BF16 DRAM round-trip, ZERO K-loop barriers!
// =============================================================================
template <int NT, bool P6, bool USE_V8, bool USE_PDL>
__global__ __launch_bounds__(256, 1)
void k_varC_gate_up_swiglu_persist(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    int32_t inter_N, int32_t n_k128, int32_t n_k256,
    glimmer_tc::SegmentScale2Desc seg_s2, uint8_t p6_bo,
    glimmer_tc::Nvfp4ActMatrix x_nv, int32_t M,
    float down_input_scale,
    glimmer_tc::Nvfp4ActMatrix h_nv_out,
    __nv_bfloat16* __restrict__ h_bf16_out) {
  constexpr int M_TILE = NT * 8;
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;   // 0..7
  const int gid  = wid >> 2;   // 0 or 1
  const int swid = wid & 3;    // 0..3
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const int rem  = min(M_TILE, M);
  const int n_inter_tiles = (inter_N + 15) >> 4;
  const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const int src_a = (grp << 1) | (t4 & 1);

  const int k128_beg = (swid * n_k128) / 4;
  const int k128_end = ((swid + 1) * n_k128) / 4;

  // Dynamic SMEM:
  //   s_bq2 : [n_k64][NT][32] uint2  (53,248 B for K=6656, NT=2)
  //   s_bs  : [n_k64][NT][8]  uint32 ( 6,656 B)
  //   s_red : [2][2][3][NT][32] float4 (Gate+Up -> 12,288 B)
  //   s_xs2 : [16] float (64 B)
  // Total = 72,256 B (70.6 KB <= 99 KB opt-in!)
  extern __shared__ uint8_t dyn_smem[];
  const int n_k64 = n_k128 << 1;
  uint2*    s_bq2 = reinterpret_cast<uint2*>(dyn_smem);
  uint32_t* s_bs  = reinterpret_cast<uint32_t*>(s_bq2 + static_cast<size_t>(n_k64) * NT * 32);
  float4*   s_red = reinterpret_cast<float4*>(
      reinterpret_cast<uint8_t*>(s_bs + static_cast<size_t>(n_k64) * NT * 8));
  float*    s_xs2 = reinterpret_cast<float*>(s_red + 2 * 2 * 3 * NT * 32);

  const int rg_stride = static_cast<int>(gridDim.x) * 2;
  const int rg0       = static_cast<int>(blockIdx.x) * 2 + gid;

  // Prefetch tile-0 Gate & Up BEFORE PDL wait!
  uint4 gq0 = make_uint4(0u, 0u, 0u, 0u), gq1 = make_uint4(0u, 0u, 0u, 0u);
  uint4 uq0 = make_uint4(0u, 0u, 0u, 0u), uq1 = make_uint4(0u, 0u, 0u, 0u);
  uint4 g_sfa = make_uint4(0u, 0u, 0u, 0u), u_sfa = make_uint4(0u, 0u, 0u, 0u);
  if (rg0 < n_inter_tiles && k128_beg < k128_end) {
    const int rg0_up = rg0 + n_inter_tiles;
    ptx::ld_ef_256b<USE_V8>(
        q_tiles + static_cast<size_t>(rg0 * n_k128 + k128_beg) * 1024ull + (lane << 5), gq0, gq1);
    ptx::ld_ef_256b<USE_V8>(
        q_tiles + static_cast<size_t>(rg0_up * n_k128 + k128_beg) * 1024ull + (lane << 5), uq0, uq1);
    g_sfa = ptx::load_scale_tile_ef<P6>(s_tiles, rg0 * n_k256 + (k128_beg >> 1), lane, bo4);
    u_sfa = ptx::load_scale_tile_ef<P6>(s_tiles, rg0_up * n_k256 + (k128_beg >> 1), lane, bo4);
  }

  if constexpr (USE_PDL) ptx::pdl_wait();

  const int q_stride = x_nv.K_pad >> 1;
  const int s_stride = x_nv.K_pad >> 4;
  if (tid < M_TILE) {
    s_xs2[tid] = (tid < rem) ? __ldg(x_nv.s2 + tid) : 0.0f;
    if (blockIdx.x == 0 && tid < rem && h_nv_out.s2 != nullptr && down_input_scale > 0.0f) {
      h_nv_out.s2[tid] = down_input_scale;
    }
  }
  const int total_qk64 = M_TILE * n_k64;
  for (int idx = tid; idx < total_qk64; idx += 256) {
    const int k64 = idx / M_TILE;
    const int tm  = idx - k64 * M_TILE;
    const int t   = tm >> 3;
    const int g   = tm & 7;
    uint4 lo = make_uint4(0u, 0u, 0u, 0u), hi = make_uint4(0u, 0u, 0u, 0u);
    uint32_t scv = 0u;
    if (tm < rem) {
      const uint8_t* qp = x_nv.q + static_cast<size_t>(tm) * q_stride + (k64 << 5);
      lo  = __ldg(reinterpret_cast<const uint4*>(qp));
      hi  = __ldg(reinterpret_cast<const uint4*>(qp + 16));
      scv = __ldg(reinterpret_cast<const uint32_t*>(
          x_nv.sc + static_cast<size_t>(tm) * s_stride + (k64 << 2)));
    }
    const size_t base_q = (static_cast<size_t>(k64) * NT + t) * 32 + (g << 2);
    s_bq2[base_q + 0] = make_uint2(lo.x, hi.x);
    s_bq2[base_q + 1] = make_uint2(lo.y, hi.y);
    s_bq2[base_q + 2] = make_uint2(lo.z, hi.z);
    s_bq2[base_q + 3] = make_uint2(lo.w, hi.w);
    s_bs[(static_cast<size_t>(k64) * NT + t) * 8 + g] = scv;
  }
  __syncthreads();

  const float inv_dn_s2 = (down_input_scale > 0.0f) ? (1.0f / down_input_scale) : 0.0f;
  const bool emit_nv    = (h_nv_out.q != nullptr && down_input_scale > 0.0f);
  const int h_q_stride  = h_nv_out.K_pad >> 1;
  const int h_s_stride  = h_nv_out.K_pad >> 4;

  for (int rg = rg0; rg < n_inter_tiles; rg += rg_stride) {
    const int rg_up   = rg + n_inter_tiles;
    const int g_q_b   = rg * n_k128;
    const int u_q_b   = rg_up * n_k128;
    const int g_s_b   = rg * n_k256;
    const int u_s_b   = rg_up * n_k256;
    const int next_rg = rg + rg_stride;

    float acc_g[NT][4], acc_u[NT][4];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      acc_g[t][0] = 0.0f; acc_g[t][1] = 0.0f; acc_g[t][2] = 0.0f; acc_g[t][3] = 0.0f;
      acc_u[t][0] = 0.0f; acc_u[t][1] = 0.0f; acc_u[t][2] = 0.0f; acc_u[t][3] = 0.0f;
    }

    // Ping-pong Gate/Up register reuse: cuts peak register count by ~32 regs (0B spills!)
    for (int k128 = k128_beg; k128 < k128_end; ++k128) {
      const bool has_next_k = (k128 + 1 < k128_end);
      const bool need_new_s = ((k128 & 1) == 1) && has_next_k;

      const uint32_t gsfa0_sh = __shfl_sync(0xFFFFFFFFu, (k128 & 1) ? g_sfa.z : g_sfa.x, src_a); const uint32_t gsfa0 = (t4 < 2) ? gsfa0_sh : 0u;
      const uint32_t gsfa1_sh = __shfl_sync(0xFFFFFFFFu, (k128 & 1) ? g_sfa.w : g_sfa.y, src_a); const uint32_t gsfa1 = (t4 < 2) ? gsfa1_sh : 0u;
      const uint32_t usfa0_sh = __shfl_sync(0xFFFFFFFFu, (k128 & 1) ? u_sfa.z : u_sfa.x, src_a); const uint32_t usfa0 = (t4 < 2) ? usfa0_sh : 0u;
      const uint32_t usfa1_sh = __shfl_sync(0xFFFFFFFFu, (k128 & 1) ? u_sfa.w : u_sfa.y, src_a); const uint32_t usfa1 = (t4 < 2) ? usfa1_sh : 0u;

      const int k64_0 = k128 << 1;
      const int k64_1 = k64_0 | 1;

      // Load activations for k64_0 & k64_1 once into regs, feed BOTH Gate & Up MMAs!
      uint2 b0[NT], b1[NT];
      uint32_t sfb0[NT], sfb1[NT];
      #pragma unroll
      for (int t = 0; t < NT; ++t) {
        b0[t]   = s_bq2[(static_cast<size_t>(k64_0) * NT + t) * 32 + lane];
        b1[t]   = s_bq2[(static_cast<size_t>(k64_1) * NT + t) * 32 + lane];
        sfb0[t] = (t4 == 0) ? s_bs[(static_cast<size_t>(k64_0) * NT + t) * 8 + grp] : 0u;
        sfb1[t] = (t4 == 0) ? s_bs[(static_cast<size_t>(k64_1) * NT + t) * 8 + grp] : 0u;
      }

      // Gate MMAs -> immediately prefetch next Gate into gq0/gq1!
      #pragma unroll
      for (int t = 0; t < NT; ++t) {
        glimmer_tc::detail::mma_m16n8k64_nvfp4(
            acc_g[t][0], acc_g[t][1], acc_g[t][2], acc_g[t][3],
            gq0.x, gq0.y, gq0.z, gq0.w, b0[t].x, b0[t].y, gsfa0, sfb0[t]);
        glimmer_tc::detail::mma_m16n8k64_nvfp4(
            acc_g[t][0], acc_g[t][1], acc_g[t][2], acc_g[t][3],
            gq1.x, gq1.y, gq1.z, gq1.w, b1[t].x, b1[t].y, gsfa1, sfb1[t]);
      }
      if (has_next_k) {
        ptx::ld_ef_256b<USE_V8>(
            q_tiles + static_cast<size_t>(g_q_b + k128 + 1) * 1024ull + (lane << 5), gq0, gq1);
      } else if (next_rg < n_inter_tiles) {
        ptx::ld_ef_256b<USE_V8>(
            q_tiles + static_cast<size_t>(next_rg * n_k128 + k128_beg) * 1024ull + (lane << 5), gq0, gq1);
      }
      if (need_new_s) {
        g_sfa = ptx::load_scale_tile_ef<P6>(s_tiles, g_s_b + ((k128 + 1) >> 1), lane, bo4);
      } else if (!has_next_k && next_rg < n_inter_tiles) {
        g_sfa = ptx::load_scale_tile_ef<P6>(s_tiles, next_rg * n_k256 + (k128_beg >> 1), lane, bo4);
      }

      // Up MMAs -> immediately prefetch next Up into uq0/uq1!
      #pragma unroll
      for (int t = 0; t < NT; ++t) {
        glimmer_tc::detail::mma_m16n8k64_nvfp4(
            acc_u[t][0], acc_u[t][1], acc_u[t][2], acc_u[t][3],
            uq0.x, uq0.y, uq0.z, uq0.w, b0[t].x, b0[t].y, usfa0, sfb0[t]);
        glimmer_tc::detail::mma_m16n8k64_nvfp4(
            acc_u[t][0], acc_u[t][1], acc_u[t][2], acc_u[t][3],
            uq1.x, uq1.y, uq1.z, uq1.w, b1[t].x, b1[t].y, usfa1, sfb1[t]);
      }
      if (has_next_k) {
        ptx::ld_ef_256b<USE_V8>(
            q_tiles + static_cast<size_t>(u_q_b + k128 + 1) * 1024ull + (lane << 5), uq0, uq1);
      } else if (next_rg < n_inter_tiles) {
        ptx::ld_ef_256b<USE_V8>(
            q_tiles + static_cast<size_t>((next_rg + n_inter_tiles) * n_k128 + k128_beg) * 1024ull + (lane << 5),
            uq0, uq1);
      }
      if (need_new_s) {
        u_sfa = ptx::load_scale_tile_ef<P6>(s_tiles, u_s_b + ((k128 + 1) >> 1), lane, bo4);
      } else if (!has_next_k && next_rg < n_inter_tiles) {
        u_sfa = ptx::load_scale_tile_ef<P6>(
            s_tiles, (next_rg + n_inter_tiles) * n_k256 + (k128_beg >> 1), lane, bo4);
      }
    }

    // Group-local reduction for Gate & Up
    float4* g_red = s_red + gid * (2 * 3 * NT * 32);
    if (swid > 0) {
      #pragma unroll
      for (int t = 0; t < NT; ++t) {
        g_red[((0 * 3 + (swid - 1)) * NT + t) * 32 + lane] =
            make_float4(acc_g[t][0], acc_g[t][1], acc_g[t][2], acc_g[t][3]);
        g_red[((1 * 3 + (swid - 1)) * NT + t) * 32 + lane] =
            make_float4(acc_u[t][0], acc_u[t][1], acc_u[t][2], acc_u[t][3]);
      }
    }
    if (gid == 0) ptx::bar_sync_named<1, 128>();
    else          ptx::bar_sync_named<2, 128>();

    if (swid == 0) {
      const int r0 = rg * 16 + grp;
      const int r8 = r0 + 8;
      const float ws_g0 = (r0 < inter_N) ? seg_s2.get(r0) : 0.0f;
      const float ws_g8 = (r8 < inter_N) ? seg_s2.get(r8) : 0.0f;
      const float ws_u0 = (r0 < inter_N) ? seg_s2.get(inter_N + r0) : 0.0f;
      const float ws_u8 = (r8 < inter_N) ? seg_s2.get(inter_N + r8) : 0.0f;

      #pragma unroll
      for (int t = 0; t < NT; ++t) {
        float g0 = acc_g[t][0], g1 = acc_g[t][1], g2 = acc_g[t][2], g3 = acc_g[t][3];
        float u0 = acc_u[t][0], u1 = acc_u[t][1], u2 = acc_u[t][2], u3 = acc_u[t][3];
        #pragma unroll
        for (int w = 0; w < 3; ++w) {
          const float4 pg = g_red[((0 * 3 + w) * NT + t) * 32 + lane];
          const float4 pu = g_red[((1 * 3 + w) * NT + t) * 32 + lane];
          g0 += pg.x; g1 += pg.y; g2 += pg.z; g3 += pg.w;
          u0 += pu.x; u1 += pu.y; u2 += pu.z; u3 += pu.w;
        }
        const int tok0 = (t << 3) + (t4 << 1);
        const int tok1 = tok0 + 1;
        const float xs0 = s_xs2[tok0];
        const float xs1 = s_xs2[tok1];

        const float h0_r0 = (tok0 < rem && r0 < inter_N)
            ? glimmer_tc::detail::silu_mul_f32(g0 * (ws_g0 * xs0), u0 * (ws_u0 * xs0)) : 0.0f;
        const float h0_r8 = (tok0 < rem && r8 < inter_N)
            ? glimmer_tc::detail::silu_mul_f32(g2 * (ws_g8 * xs0), u2 * (ws_u8 * xs0)) : 0.0f;
        const float h1_r0 = (tok1 < rem && r0 < inter_N)
            ? glimmer_tc::detail::silu_mul_f32(g1 * (ws_g0 * xs1), u1 * (ws_u0 * xs1)) : 0.0f;
        const float h1_r8 = (tok1 < rem && r8 < inter_N)
            ? glimmer_tc::detail::silu_mul_f32(g3 * (ws_g8 * xs1), u3 * (ws_u8 * xs1)) : 0.0f;

        if (h_bf16_out != nullptr) {
          if (tok0 < rem) {
            if (r0 < inter_N) h_bf16_out[static_cast<size_t>(tok0) * inter_N + r0] = __float2bfloat16_rn(h0_r0);
            if (r8 < inter_N) h_bf16_out[static_cast<size_t>(tok0) * inter_N + r8] = __float2bfloat16_rn(h0_r8);
          }
          if (tok1 < rem) {
            if (r0 < inter_N) h_bf16_out[static_cast<size_t>(tok1) * inter_N + r0] = __float2bfloat16_rn(h1_r0);
            if (r8 < inter_N) h_bf16_out[static_cast<size_t>(tok1) * inter_N + r8] = __float2bfloat16_rn(h1_r8);
          }
        }
        if (emit_nv) {
          glimmer_tc::detail::warp_quant16_rows_to_nvfp4(
              h0_r0, h0_r8, inv_dn_s2, grp, (tok0 < rem), true,
              h_nv_out.q + static_cast<size_t>(tok0) * h_q_stride,
              h_nv_out.sc + static_cast<size_t>(tok0) * h_s_stride, rg);
          glimmer_tc::detail::warp_quant16_rows_to_nvfp4(
              h1_r0, h1_r8, inv_dn_s2, grp, (tok1 < rem), true,
              h_nv_out.q + static_cast<size_t>(tok1) * h_q_stride,
              h_nv_out.sc + static_cast<size_t>(tok1) * h_s_stride, rg);
        }
      }
    }
    if (next_rg < n_inter_tiles) {
      if (gid == 0) ptx::bar_sync_named<1, 128>();
      else          ptx::bar_sync_named<2, 128>();
    }
  }

  if constexpr (USE_PDL) ptx::pdl_launch_dependents();
}

// Variant C-M1: Ultra-lean M=1 48-SM Persistent Fused GateUp -> SwiGLU -> NVFP4
template <int WARPS, bool P6, bool USE_V8, bool USE_PDL>
__global__ __launch_bounds__(WARPS * 32, 2)
void k_varC_gate_up_swiglu_m1(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    int32_t inter_N, int32_t n_k128, int32_t n_k256,
    glimmer_tc::SegmentScale2Desc seg_s2, uint8_t p6_bo,
    glimmer_tc::Nvfp4ActMatrix x_nv,
    float down_input_scale,
    glimmer_tc::Nvfp4ActMatrix h_nv_out,
    __nv_bfloat16* __restrict__ h_bf16_out) {
  constexpr int NTHR = WARPS * 32;
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const int n_inter_tiles = (inter_N + 15) >> 4;
  const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const int src_a = (grp << 1) | (t4 & 1);

  const int k128_beg = (wid * n_k128) / WARPS;
  const int k128_end = ((wid + 1) * n_k128) / WARPS;

  const int rg0 = static_cast<int>(blockIdx.x);
  uint4 gq0 = make_uint4(0u, 0u, 0u, 0u), gq1 = make_uint4(0u, 0u, 0u, 0u);
  uint4 uq0 = make_uint4(0u, 0u, 0u, 0u), uq1 = make_uint4(0u, 0u, 0u, 0u);
  uint4 g_sfa = make_uint4(0u, 0u, 0u, 0u), u_sfa = make_uint4(0u, 0u, 0u, 0u);
  if (rg0 < n_inter_tiles && k128_beg < k128_end) {
    const int rg0_up = rg0 + n_inter_tiles;
    ptx::ld_ef_256b<USE_V8>(
        q_tiles + static_cast<size_t>(rg0 * n_k128 + k128_beg) * 1024ull + (lane << 5), gq0, gq1);
    ptx::ld_ef_256b<USE_V8>(
        q_tiles + static_cast<size_t>(rg0_up * n_k128 + k128_beg) * 1024ull + (lane << 5), uq0, uq1);
    g_sfa = ptx::load_scale_tile_ef<P6>(s_tiles, rg0 * n_k256 + (k128_beg >> 1), lane, bo4);
    u_sfa = ptx::load_scale_tile_ef<P6>(s_tiles, rg0_up * n_k256 + (k128_beg >> 1), lane, bo4);
  }

  if constexpr (USE_PDL) ptx::pdl_wait();

  alignas(16) __shared__ uint8_t s_bq[4096];
  alignas(16) __shared__ uint8_t s_bs[512];
  alignas(16) __shared__ float   s_red_g[WARPS][16];
  alignas(16) __shared__ float   s_red_u[WARPS][16];

  const int q_u4 = x_nv.K_pad >> 5;
  const int s_u4 = x_nv.K_pad >> 8;
  const uint4* xq4 = reinterpret_cast<const uint4*>(x_nv.q);
  const uint4* xs4 = reinterpret_cast<const uint4*>(x_nv.sc);
  for (int i = tid; i < q_u4; i += NTHR) reinterpret_cast<uint4*>(s_bq)[i] = __ldg(xq4 + i);
  for (int i = tid; i < s_u4; i += NTHR) reinterpret_cast<uint4*>(s_bs)[i] = __ldg(xs4 + i);
  if (blockIdx.x == 0 && tid == 0 && h_nv_out.s2 != nullptr && down_input_scale > 0.0f) {
    h_nv_out.s2[0] = down_input_scale;
  }
  const float xs = __ldg(x_nv.s2);
  __syncthreads();

  const float inv_dn_s2 = (down_input_scale > 0.0f) ? (1.0f / down_input_scale) : 0.0f;
  const bool emit_nv    = (h_nv_out.q != nullptr && down_input_scale > 0.0f);

  for (int rg = rg0; rg < n_inter_tiles; rg += static_cast<int>(gridDim.x)) {
    const int rg_up   = rg + n_inter_tiles;
    const int g_q_b   = rg * n_k128;
    const int u_q_b   = rg_up * n_k128;
    const int g_s_b   = rg * n_k256;
    const int u_s_b   = rg_up * n_k256;
    const int next_rg = rg + static_cast<int>(gridDim.x);

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

    for (int k128 = k128_beg; k128 < k128_end; ++k128) {
      const bool has_next_k = (k128 + 1 < k128_end);
      const bool need_new_s = ((k128 & 1) == 1) && has_next_k;

      const uint32_t gsfa0_sh = __shfl_sync(0xFFFFFFFFu, (k128 & 1) ? g_sfa.z : g_sfa.x, src_a); const uint32_t gsfa0 = (t4 < 2) ? gsfa0_sh : 0u;
      const uint32_t gsfa1_sh = __shfl_sync(0xFFFFFFFFu, (k128 & 1) ? g_sfa.w : g_sfa.y, src_a); const uint32_t gsfa1 = (t4 < 2) ? gsfa1_sh : 0u;
      const uint32_t usfa0_sh = __shfl_sync(0xFFFFFFFFu, (k128 & 1) ? u_sfa.z : u_sfa.x, src_a); const uint32_t usfa0 = (t4 < 2) ? usfa0_sh : 0u;
      const uint32_t usfa1_sh = __shfl_sync(0xFFFFFFFFu, (k128 & 1) ? u_sfa.w : u_sfa.y, src_a); const uint32_t usfa1 = (t4 < 2) ? usfa1_sh : 0u;

      const int kb = k128 * 64;
      const int sb = k128 * 8;
      const uint32_t b0_0 = (grp == 0) ? *reinterpret_cast<const uint32_t*>(&s_bq[kb +  0 + (t4 << 2)]) : 0u;
      const uint32_t b1_0 = (grp == 0) ? *reinterpret_cast<const uint32_t*>(&s_bq[kb + 16 + (t4 << 2)]) : 0u;
      const uint32_t sfb0 = (lane == 0) ? *reinterpret_cast<const uint32_t*>(&s_bs[sb + 0]) : 0u;
      const uint32_t b0_1 = (grp == 0) ? *reinterpret_cast<const uint32_t*>(&s_bq[kb + 32 + (t4 << 2)]) : 0u;
      const uint32_t b1_1 = (grp == 0) ? *reinterpret_cast<const uint32_t*>(&s_bq[kb + 48 + (t4 << 2)]) : 0u;
      const uint32_t sfb1 = (lane == 0) ? *reinterpret_cast<const uint32_t*>(&s_bs[sb + 4]) : 0u;

      glimmer_tc::detail::mma_m16n8k64_nvfp4(g0, g1, g2, g3, gq0.x, gq0.y, gq0.z, gq0.w, b0_0, b1_0, gsfa0, sfb0);
      glimmer_tc::detail::mma_m16n8k64_nvfp4(g0, g1, g2, g3, gq1.x, gq1.y, gq1.z, gq1.w, b0_1, b1_1, gsfa1, sfb1);
      if (has_next_k) {
        ptx::ld_ef_256b<USE_V8>(q_tiles + static_cast<size_t>(g_q_b + k128 + 1) * 1024ull + (lane << 5), gq0, gq1);
      } else if (next_rg < n_inter_tiles) {
        ptx::ld_ef_256b<USE_V8>(q_tiles + static_cast<size_t>(next_rg * n_k128 + k128_beg) * 1024ull + (lane << 5), gq0, gq1);
      }
      if (need_new_s) {
        g_sfa = ptx::load_scale_tile_ef<P6>(s_tiles, g_s_b + ((k128 + 1) >> 1), lane, bo4);
      } else if (!has_next_k && next_rg < n_inter_tiles) {
        g_sfa = ptx::load_scale_tile_ef<P6>(s_tiles, next_rg * n_k256 + (k128_beg >> 1), lane, bo4);
      }

      glimmer_tc::detail::mma_m16n8k64_nvfp4(u0, u1, u2, u3, uq0.x, uq0.y, uq0.z, uq0.w, b0_0, b1_0, usfa0, sfb0);
      glimmer_tc::detail::mma_m16n8k64_nvfp4(u0, u1, u2, u3, uq1.x, uq1.y, uq1.z, uq1.w, b0_1, b1_1, usfa1, sfb1);
      if (has_next_k) {
        ptx::ld_ef_256b<USE_V8>(q_tiles + static_cast<size_t>(u_q_b + k128 + 1) * 1024ull + (lane << 5), uq0, uq1);
      } else if (next_rg < n_inter_tiles) {
        ptx::ld_ef_256b<USE_V8>(
            q_tiles + static_cast<size_t>((next_rg + n_inter_tiles) * n_k128 + k128_beg) * 1024ull + (lane << 5),
            uq0, uq1);
      }
      if (need_new_s) {
        u_sfa = ptx::load_scale_tile_ef<P6>(s_tiles, u_s_b + ((k128 + 1) >> 1), lane, bo4);
      } else if (!has_next_k && next_rg < n_inter_tiles) {
        u_sfa = ptx::load_scale_tile_ef<P6>(
            s_tiles, (next_rg + n_inter_tiles) * n_k256 + (k128_beg >> 1), lane, bo4);
      }
    }

    if (t4 == 0) {
      s_red_g[wid][grp]     = g0;
      s_red_g[wid][grp + 8] = g2;
      s_red_u[wid][grp]     = u0;
      s_red_u[wid][grp + 8] = u2;
    }
    __syncthreads();

    if (wid == 0) {
      const int r0 = rg * 16 + grp;
      const int r8 = r0 + 8;
      float sg0 = 0.0f, sg8 = 0.0f, su0 = 0.0f, su8 = 0.0f;
      #pragma unroll
      for (int w = 0; w < WARPS; ++w) {
        sg0 += s_red_g[w][grp];
        sg8 += s_red_g[w][grp + 8];
        su0 += s_red_u[w][grp];
        su8 += s_red_u[w][grp + 8];
      }
      const float ws_g0 = (r0 < inter_N) ? (seg_s2.get(r0) * xs) : 0.0f;
      const float ws_g8 = (r8 < inter_N) ? (seg_s2.get(r8) * xs) : 0.0f;
      const float ws_u0 = (r0 < inter_N) ? (seg_s2.get(inter_N + r0) * xs) : 0.0f;
      const float ws_u8 = (r8 < inter_N) ? (seg_s2.get(inter_N + r8) * xs) : 0.0f;
      const float h_r0 = (r0 < inter_N) ? glimmer_tc::detail::silu_mul_f32(sg0 * ws_g0, su0 * ws_u0) : 0.0f;
      const float h_r8 = (r8 < inter_N) ? glimmer_tc::detail::silu_mul_f32(sg8 * ws_g8, su8 * ws_u8) : 0.0f;
      if (h_bf16_out != nullptr && t4 == 0) {
        if (r0 < inter_N) h_bf16_out[r0] = __float2bfloat16_rn(h_r0);
        if (r8 < inter_N) h_bf16_out[r8] = __float2bfloat16_rn(h_r8);
      }
      if (emit_nv) {
        glimmer_tc::detail::warp_quant16_rows_to_nvfp4(
            h_r0, h_r8, inv_dn_s2, grp, (t4 == 0), true, h_nv_out.q, h_nv_out.sc, rg);
      }
    }
    if (next_rg < n_inter_tiles) __syncthreads();
  }

  if constexpr (USE_PDL) ptx::pdl_launch_dependents();
}

// =============================================================================
// HIGH-VALUE BONUS:
//   1. Fast Pre-Convert BF16 -> Clamped FP16 (eliminates 136x / 3,157x work!)
//   2. 48-SM Persistent W4A16 (M=1 & M=16) for QKVGate [8704,6656] & O [6656,4096]
//   3. 48-SM Persistent LM-Head (M=1 & M=16) for Full 202K / 96K / 64K
//      (ZERO K-loop barriers at M=1, 48 global atomicMaxes vs 3,157!)
// =============================================================================

template <bool USE_PDL>
__global__ __launch_bounds__(256)
void k_bf16_to_f16_clamped_pdl(
    const __nv_bfloat16* __restrict__ src,
    __half* __restrict__ dst,
    int64_t n_u4) {
  if constexpr (USE_PDL) ptx::pdl_wait();
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx < n_u4) {
    const uint4 v = __ldg(reinterpret_cast<const uint4*>(src) + idx);
    reinterpret_cast<uint4*>(dst)[idx] = glimmer_tc::detail::bf16x8_to_f16x8_clamped(v);
  }
  if constexpr (USE_PDL) ptx::pdl_launch_dependents();
}

__global__ __launch_bounds__(256)
void k_bf16_to_f16_clamped(
    const __nv_bfloat16* __restrict__ src,
    __half* __restrict__ dst,
    int64_t n_u4) {
  ptx::pdl_wait();
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx < n_u4) {
    const uint4 v = __ldg(reinterpret_cast<const uint4*>(src) + idx);
    reinterpret_cast<uint4*>(dst)[idx] = glimmer_tc::detail::bf16x8_to_f16x8_clamped(v);
  }
  ptx::pdl_launch_dependents();
}

// Persistent 48-SM W4A16 M=16 Linear (takes pre-converted FP16 x_f16 -> cp.async.cg 2-stage!)
// WARPS=8 -> 8 row-groups share 1 s_b[2][16][256] load (2x less SMEM traffic & barriers vs baseline!)
template <int NT, int WARPS, bool P6, bool OUT_BF16, bool USE_PDL>
__global__ __launch_bounds__(WARPS * 32, 2)
void k_persist_w4a16_mma_mb(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    int32_t N, int32_t n_row_tiles, int32_t K, int32_t n_k128, int32_t n_k256,
    glimmer_tc::SegmentScale2Desc seg_s2, uint8_t p6_bo,
    const __half* __restrict__ x_f16, int32_t M,
    __nv_bfloat16* __restrict__ y_bf16,
    float* __restrict__ y_f32,
    float out_scale) {
  constexpr int M_TILE = NT * 8;
  constexpr int NTHR   = WARPS * 32;
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const int rem  = min(M_TILE, M);
  const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const int K8 = K >> 3;

  // 2-stage double-buffered FP16 activations (16 KB SMEM -> fits 2+ CTAs/SM!)
  alignas(16) __shared__ __half s_b[2][M_TILE][256];

  const int n_rg_groups = (n_row_tiles + WARPS - 1) / WARPS;
  const int rg_g0 = static_cast<int>(blockIdx.x);

  // Prefetch tile-0 weights of first rg BEFORE PDL wait!
  const int rg_init = rg_g0 * WARPS + wid;
  uint4 q0 = make_uint4(0u, 0u, 0u, 0u), q1 = make_uint4(0u, 0u, 0u, 0u);
  uint4 sfa_lane = make_uint4(0u, 0u, 0u, 0u);
  if (rg_init < n_row_tiles && n_k128 > 0) {
    ptx::ld_ef_256b_v8(q_tiles + static_cast<size_t>(rg_init * n_k128) * 1024ull + (lane << 5), q0, q1);
    sfa_lane = ptx::load_scale_tile_ef<P6>(s_tiles, rg_init * n_k256, lane, bo4);
  }

  if constexpr (USE_PDL) ptx::pdl_wait();

  auto load_b_stage = [&](int stage, int k256) {
    const int k8_base = k256 << 5;
    for (int idx = tid; idx < M_TILE * 32; idx += NTHR) {
      const int tm = idx >> 5;
      const int c  = idx & 31;
      const int sw = c ^ (tm & 7);
      uint4* dst = reinterpret_cast<uint4*>(s_b[stage][tm]) + sw;
      if (tm < rem && (k8_base + c) < K8) {
        ptx::cp_async_cg_16(dst, reinterpret_cast<const uint4*>(
            x_f16 + static_cast<size_t>(tm) * K) + k8_base + c);
      } else {
        *dst = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    ptx::cp_async_commit();
  };

  int cur_st = 0;
  if (rg_g0 < n_rg_groups && n_k256 > 0) {
    load_b_stage(cur_st, 0);
  }

  for (int rg_g = rg_g0; rg_g < n_rg_groups; rg_g += static_cast<int>(gridDim.x)) {
    const int rg      = rg_g * WARPS + wid;
    const int next_rg_g = rg_g + static_cast<int>(gridDim.x);
    const int next_rg = next_rg_g * WARPS + wid;
    const bool rg_valid = (rg < n_row_tiles);
    const int q_base = rg * n_k128;
    const int s_base = rg * n_k256;

    float acc[NT][4];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      acc[t][0] = 0.0f; acc[t][1] = 0.0f; acc[t][2] = 0.0f; acc[t][3] = 0.0f;
    }

    for (int k256 = 0; k256 < n_k256; ++k256) {
      const int st = cur_st;
      const bool has_next_k   = (k256 + 1 < n_k256);
      const bool has_next_any = has_next_k || (next_rg_g < n_rg_groups);
      if (has_next_k) {
        load_b_stage(st ^ 1, k256 + 1);
        ptx::cp_async_wait<1>();
      } else if (next_rg_g < n_rg_groups) {
        load_b_stage(st ^ 1, 0);
        ptx::cp_async_wait<1>();
      } else {
        ptx::cp_async_wait<0>();
      }
      __syncthreads();

      if (rg_valid) {
        const int k128_0 = k256 << 1;
        const int k128_1 = k128_0 + 1;
        const bool has_1 = (k128_1 < n_k128);

        uint4 q2 = make_uint4(0u, 0u, 0u, 0u), q3 = make_uint4(0u, 0u, 0u, 0u);
        if (has_1) {
          ptx::ld_ef_256b_v8(q_tiles + static_cast<size_t>(q_base + k128_1) * 1024ull + (lane << 5), q2, q3);
        }

        const uint32_t s0_r0 = __shfl_sync(0xFFFFFFFFu, sfa_lane.x, grp * 2 + 0);
        const uint32_t s0_r8 = __shfl_sync(0xFFFFFFFFu, sfa_lane.x, grp * 2 + 1);
        const uint32_t s1_r0 = __shfl_sync(0xFFFFFFFFu, sfa_lane.y, grp * 2 + 0);
        const uint32_t s1_r8 = __shfl_sync(0xFFFFFFFFu, sfa_lane.y, grp * 2 + 1);
        const uint32_t s2_r0 = __shfl_sync(0xFFFFFFFFu, sfa_lane.z, grp * 2 + 0);
        const uint32_t s2_r8 = __shfl_sync(0xFFFFFFFFu, sfa_lane.z, grp * 2 + 1);
        const uint32_t s3_r0 = __shfl_sync(0xFFFFFFFFu, sfa_lane.w, grp * 2 + 0);
        const uint32_t s3_r8 = __shfl_sync(0xFFFFFFFFu, sfa_lane.w, grp * 2 + 1);

        glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q0.x, q0.y,
            static_cast<uint8_t>(s0_r0),       static_cast<uint8_t>(s0_r8),
            static_cast<uint8_t>(s0_r0 >> 8),  static_cast<uint8_t>(s0_r8 >> 8),
            s_b[st], 0, lane, grp, t4);
        glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q0.z, q0.w,
            static_cast<uint8_t>(s0_r0 >> 16), static_cast<uint8_t>(s0_r8 >> 16),
            static_cast<uint8_t>(s0_r0 >> 24), static_cast<uint8_t>(s0_r8 >> 24),
            s_b[st], 1, lane, grp, t4);
        glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q1.x, q1.y,
            static_cast<uint8_t>(s1_r0),       static_cast<uint8_t>(s1_r8),
            static_cast<uint8_t>(s1_r0 >> 8),  static_cast<uint8_t>(s1_r8 >> 8),
            s_b[st], 2, lane, grp, t4);
        glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q1.z, q1.w,
            static_cast<uint8_t>(s1_r0 >> 16), static_cast<uint8_t>(s1_r8 >> 16),
            static_cast<uint8_t>(s1_r0 >> 24), static_cast<uint8_t>(s1_r8 >> 24),
            s_b[st], 3, lane, grp, t4);

        uint4 nq0 = make_uint4(0u, 0u, 0u, 0u), nq1 = make_uint4(0u, 0u, 0u, 0u);
        uint4 next_sfa = make_uint4(0u, 0u, 0u, 0u);
        if (has_next_k) {
          ptx::ld_ef_256b_v8(
              q_tiles + static_cast<size_t>(q_base + (k256 + 1) * 2) * 1024ull + (lane << 5), nq0, nq1);
          next_sfa = ptx::load_scale_tile_ef<P6>(s_tiles, s_base + k256 + 1, lane, bo4);
        } else if (next_rg < n_row_tiles) {
          ptx::ld_ef_256b_v8(
              q_tiles + static_cast<size_t>(next_rg * n_k128) * 1024ull + (lane << 5), nq0, nq1);
          next_sfa = ptx::load_scale_tile_ef<P6>(s_tiles, next_rg * n_k256, lane, bo4);
        }

        if (has_1) {
          glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q2.x, q2.y,
              static_cast<uint8_t>(s2_r0),       static_cast<uint8_t>(s2_r8),
              static_cast<uint8_t>(s2_r0 >> 8),  static_cast<uint8_t>(s2_r8 >> 8),
              s_b[st], 4, lane, grp, t4);
          glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q2.z, q2.w,
              static_cast<uint8_t>(s2_r0 >> 16), static_cast<uint8_t>(s2_r8 >> 16),
              static_cast<uint8_t>(s2_r0 >> 24), static_cast<uint8_t>(s2_r8 >> 24),
              s_b[st], 5, lane, grp, t4);
          glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q3.x, q3.y,
              static_cast<uint8_t>(s3_r0),       static_cast<uint8_t>(s3_r8),
              static_cast<uint8_t>(s3_r0 >> 8),  static_cast<uint8_t>(s3_r8 >> 8),
              s_b[st], 6, lane, grp, t4);
          glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q3.z, q3.w,
              static_cast<uint8_t>(s3_r0 >> 16), static_cast<uint8_t>(s3_r8 >> 16),
              static_cast<uint8_t>(s3_r0 >> 24), static_cast<uint8_t>(s3_r8 >> 24),
              s_b[st], 7, lane, grp, t4);
        }
        q0 = nq0; q1 = nq1; sfa_lane = next_sfa;
      }
      if (has_next_any) cur_st ^= 1;
      if (has_next_k) __syncthreads();
    }

    if (rg_valid) {
      const int r0 = rg * 16 + grp;
      const int r8 = r0 + 8;
      const float ws0 = (r0 < N) ? (seg_s2.get(r0) * out_scale) : 0.0f;
      const float ws8 = (r8 < N) ? (seg_s2.get(r8) * out_scale) : 0.0f;
      #pragma unroll
      for (int t = 0; t < NT; ++t) {
        const int tok0 = (t << 3) + (t4 << 1);
        const int tok1 = tok0 + 1;
        if (r0 < N) {
          if (tok0 < rem) {
            const float v = acc[t][0] * ws0;
            if constexpr (OUT_BF16) { if (y_bf16) y_bf16[static_cast<size_t>(tok0) * N + r0] = __float2bfloat16_rn(v); }
            if (y_f32) y_f32[static_cast<size_t>(tok0) * N + r0] = v;
          }
          if (tok1 < rem) {
            const float v = acc[t][1] * ws0;
            if constexpr (OUT_BF16) { if (y_bf16) y_bf16[static_cast<size_t>(tok1) * N + r0] = __float2bfloat16_rn(v); }
            if (y_f32) y_f32[static_cast<size_t>(tok1) * N + r0] = v;
          }
        }
        if (r8 < N) {
          if (tok0 < rem) {
            const float v = acc[t][2] * ws8;
            if constexpr (OUT_BF16) { if (y_bf16) y_bf16[static_cast<size_t>(tok0) * N + r8] = __float2bfloat16_rn(v); }
            if (y_f32) y_f32[static_cast<size_t>(tok0) * N + r8] = v;
          }
          if (tok1 < rem) {
            const float v = acc[t][3] * ws8;
            if constexpr (OUT_BF16) { if (y_bf16) y_bf16[static_cast<size_t>(tok1) * N + r8] = __float2bfloat16_rn(v); }
            if (y_f32) y_f32[static_cast<size_t>(tok1) * N + r8] = v;
          }
        }
      }
    }
    if (next_rg_g < n_rg_groups) __syncthreads();
  }

  if constexpr (USE_PDL) ptx::pdl_launch_dependents();
}

// Persistent 48-SM LM-Head M=1 (loads ALL 6656 BF16 = 13.3 KB ONCE! ZERO K-loop barriers!
// ONLY 48 global atomicMaxes instead of 3,157!)
template <int WARPS, bool P6, bool USE_PDL>
__global__ __launch_bounds__(WARPS * 32, 2)
void k_persist_lm_head_m1(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    const int32_t* __restrict__ row_id_map,
    int32_t V, int32_t n_row_tiles, int32_t K, int32_t n_k128, int32_t n_k256,
    float uniform_s2, uint8_t p6_bo,
    const __nv_bfloat16* __restrict__ x_bf16,
    float pre_tanh_scale, float softcap,
    float* __restrict__ logits_f32,
    uint64_t* __restrict__ d_argmax_keys) {
  constexpr int NTHR = WARPS * 32;
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const int b16_hi = t4 >> 1;

  // Full K<=8192 BF16 resident in SMEM ONCE (13.3 KB for K=6656!) -> ZERO K-loop barriers!
  alignas(16) __shared__ __nv_bfloat16 s_x[8192];
  __shared__ uint64_t s_wbest[WARPS];

  const int g_warps = static_cast<int>(gridDim.x) * WARPS;
  const int rg0     = static_cast<int>(blockIdx.x) * WARPS + wid;

  uint4 q0 = make_uint4(0u, 0u, 0u, 0u), q1 = make_uint4(0u, 0u, 0u, 0u);
  uint4 sfa_lane = make_uint4(0u, 0u, 0u, 0u);
  if (rg0 < n_row_tiles && n_k128 > 0) {
    ptx::ld_ef_256b_v8(q_tiles + static_cast<size_t>(rg0 * n_k128) * 1024ull + (lane << 5), q0, q1);
    sfa_lane = ptx::load_scale_tile_ef<P6>(s_tiles, rg0 * n_k256, lane, bo4);
  }

  if constexpr (USE_PDL) ptx::pdl_wait();

  const int K8 = K >> 3;
  for (int i = tid; i < K8; i += NTHR) {
    reinterpret_cast<uint4*>(s_x)[i] = __ldg(reinterpret_cast<const uint4*>(x_bf16) + i);
  }
  __syncthreads();

  const float full_scale = uniform_s2 * pre_tanh_scale;
  uint64_t warp_best = 0ull;

  // Completely barrier-free persistent loop across ALL ~263 row-tiles per warp!
  for (int rg = rg0; rg < n_row_tiles; rg += g_warps) {
    const int q_base  = rg * n_k128;
    const int s_base  = rg * n_k256;
    const int next_rg = rg + g_warps;

    float acc0 = 0.0f, acc8 = 0.0f;

    for (int k128 = 0; k128 < n_k128; ++k128) {
      const bool has_next_k = (k128 + 1 < n_k128);
      uint4 nq0 = make_uint4(0u, 0u, 0u, 0u), nq1 = make_uint4(0u, 0u, 0u, 0u);
      if (has_next_k) {
        ptx::ld_ef_256b_v8(
            q_tiles + static_cast<size_t>(q_base + k128 + 1) * 1024ull + (lane << 5), nq0, nq1);
      } else if (next_rg < n_row_tiles) {
        ptx::ld_ef_256b_v8(
            q_tiles + static_cast<size_t>(next_rg * n_k128) * 1024ull + (lane << 5), nq0, nq1);
      }

      const uint32_t sc_r0_0 = __shfl_sync(0xFFFFFFFFu, (k128 & 1) ? sfa_lane.z : sfa_lane.x, grp * 2 + 0);
      const uint32_t sc_r8_0 = __shfl_sync(0xFFFFFFFFu, (k128 & 1) ? sfa_lane.z : sfa_lane.x, grp * 2 + 1);
      const uint32_t sc_r0_1 = __shfl_sync(0xFFFFFFFFu, (k128 & 1) ? sfa_lane.w : sfa_lane.y, grp * 2 + 0);
      const uint32_t sc_r8_1 = __shfl_sync(0xFFFFFFFFu, (k128 & 1) ? sfa_lane.w : sfa_lane.y, grp * 2 + 1);

      uint4 next_sfa = sfa_lane;
      if ((k128 & 1) == 1 && has_next_k) {
        next_sfa = ptx::load_scale_tile_ef<P6>(s_tiles, s_base + ((k128 + 1) >> 1), lane, bo4);
      } else if (!has_next_k && next_rg < n_row_tiles) {
        next_sfa = ptx::load_scale_tile_ef<P6>(s_tiles, next_rg * n_k256, lane, bo4);
      }

      const int sh_lo = b16_hi * 8;
      const int sh_hi = (b16_hi + 2) * 8;
      const float s0_a = glimmer_tc::detail::ue4m3_to_f32(static_cast<uint8_t>(sc_r0_0 >> sh_lo));
      const float s8_a = glimmer_tc::detail::ue4m3_to_f32(static_cast<uint8_t>(sc_r8_0 >> sh_lo));
      const float s0_b = glimmer_tc::detail::ue4m3_to_f32(static_cast<uint8_t>(sc_r0_0 >> sh_hi));
      const float s8_b = glimmer_tc::detail::ue4m3_to_f32(static_cast<uint8_t>(sc_r8_0 >> sh_hi));
      const float s0_c = glimmer_tc::detail::ue4m3_to_f32(static_cast<uint8_t>(sc_r0_1 >> sh_lo));
      const float s8_c = glimmer_tc::detail::ue4m3_to_f32(static_cast<uint8_t>(sc_r8_1 >> sh_lo));
      const float s0_d = glimmer_tc::detail::ue4m3_to_f32(static_cast<uint8_t>(sc_r0_1 >> sh_hi));
      const float s8_d = glimmer_tc::detail::ue4m3_to_f32(static_cast<uint8_t>(sc_r8_1 >> sh_hi));

      const int k_loc = k128 * 128 + (t4 << 3);
      float2 xv[4];
      glimmer_tc::detail::load8_bf16_f2(&s_x[k_loc +  0], xv);
      acc0 = fmaf(glimmer_tc::detail::dot8_fp4_bf16(q0.x, xv), s0_a, acc0);
      acc8 = fmaf(glimmer_tc::detail::dot8_fp4_bf16(q0.y, xv), s8_a, acc8);

      glimmer_tc::detail::load8_bf16_f2(&s_x[k_loc + 32], xv);
      acc0 = fmaf(glimmer_tc::detail::dot8_fp4_bf16(q0.z, xv), s0_b, acc0);
      acc8 = fmaf(glimmer_tc::detail::dot8_fp4_bf16(q0.w, xv), s8_b, acc8);

      glimmer_tc::detail::load8_bf16_f2(&s_x[k_loc + 64], xv);
      acc0 = fmaf(glimmer_tc::detail::dot8_fp4_bf16(q1.x, xv), s0_c, acc0);
      acc8 = fmaf(glimmer_tc::detail::dot8_fp4_bf16(q1.y, xv), s8_c, acc8);

      glimmer_tc::detail::load8_bf16_f2(&s_x[k_loc + 96], xv);
      acc0 = fmaf(glimmer_tc::detail::dot8_fp4_bf16(q1.z, xv), s0_d, acc0);
      acc8 = fmaf(glimmer_tc::detail::dot8_fp4_bf16(q1.w, xv), s8_d, acc8);

      q0 = nq0; q1 = nq1;
      if (((k128 & 1) == 1) || !has_next_k) sfa_lane = next_sfa;
    }

    // Reduce t4=0..3
    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);
    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
    acc8 += __shfl_xor_sync(0xFFFFFFFFu, acc8, 1);
    acc8 += __shfl_xor_sync(0xFFFFFFFFu, acc8, 2);

    if (t4 == 0) {
      const int r0 = rg * 16 + grp;
      const int r8 = r0 + 8;
      if (r0 < V) {
        const float l0 = glimmer_tc::detail::apply_softcap(acc0 * full_scale, softcap);
        if (logits_f32) logits_f32[r0] = l0;
        if (d_argmax_keys) {
          const uint32_t gid0 = static_cast<uint32_t>(row_id_map ? __ldg(row_id_map + r0) : r0);
          const uint64_t k0   = glimmer_tc::detail::mk_argmax_key(l0, gid0);
          if (k0 > warp_best) warp_best = k0;
        }
      }
      if (r8 < V) {
        const float l8 = glimmer_tc::detail::apply_softcap(acc8 * full_scale, softcap);
        if (logits_f32) logits_f32[r8] = l8;
        if (d_argmax_keys) {
          const uint32_t gid8 = static_cast<uint32_t>(row_id_map ? __ldg(row_id_map + r8) : r8);
          const uint64_t k8   = glimmer_tc::detail::mk_argmax_key(l8, gid8);
          if (k8 > warp_best) warp_best = k8;
        }
      }
    }
  }

  // Only 1 warp reduction + 1 CTA reduction + 1 global atomicMax per persistent CTA (48 total vs 3,157!)
  if (d_argmax_keys != nullptr) {
    const uint64_t wb = glimmer_tc::detail::warp_reduce_max_u64(warp_best);
    if (lane == 0) s_wbest[wid] = wb;
    __syncthreads();
    if (tid == 0) {
      uint64_t best = 0ull;
      #pragma unroll
      for (int w = 0; w < WARPS; ++w) {
        if (s_wbest[w] > best) best = s_wbest[w];
      }
      if (best > 0ull) {
        atomicMax(reinterpret_cast<unsigned long long*>(d_argmax_keys),
                  static_cast<unsigned long long>(best));
      }
    }
  }

  if constexpr (USE_PDL) ptx::pdl_launch_dependents();
}

// Persistent 48-SM LM-Head M=16 (takes pre-converted FP16 x_f16 -> cp.async.cg 2-stage!
// WARPS=8 -> 128 rows share 1 s_b load, running SMEM cta_best[16] -> ONLY 48 atomics/tok!)
template <int NT, int WARPS, bool P6, bool USE_PDL>
__global__ __launch_bounds__(WARPS * 32, 2)
void k_persist_lm_head_mma_mb(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    const int32_t* __restrict__ row_id_map,
    int32_t V, int32_t n_row_tiles, int32_t K, int32_t n_k128, int32_t n_k256,
    float uniform_s2, uint8_t p6_bo,
    const __half* __restrict__ x_f16, int32_t M,
    float pre_tanh_scale, float softcap,
    float* __restrict__ logits_f32,
    uint64_t* __restrict__ d_argmax_keys) {
  constexpr int M_TILE = NT * 8;
  constexpr int NTHR   = WARPS * 32;
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const int rem  = min(M_TILE, M);
  const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const int K8 = K >> 3;

  alignas(16) __shared__ __half s_b[2][M_TILE][256];
  __shared__ uint64_t s_cta_best[M_TILE];

  if (tid < M_TILE) s_cta_best[tid] = 0ull;

  const int n_rg_groups = (n_row_tiles + WARPS - 1) / WARPS;
  const int rg_g0       = static_cast<int>(blockIdx.x);
  const int rg_init     = rg_g0 * WARPS + wid;

  uint4 q0 = make_uint4(0u, 0u, 0u, 0u), q1 = make_uint4(0u, 0u, 0u, 0u);
  uint4 sfa_lane = make_uint4(0u, 0u, 0u, 0u);
  if (rg_init < n_row_tiles && n_k128 > 0) {
    ptx::ld_ef_256b_v8(q_tiles + static_cast<size_t>(rg_init * n_k128) * 1024ull + (lane << 5), q0, q1);
    sfa_lane = ptx::load_scale_tile_ef<P6>(s_tiles, rg_init * n_k256, lane, bo4);
  }

  if constexpr (USE_PDL) ptx::pdl_wait();

  auto load_b_stage = [&](int stage, int k256) {
    const int k8_base = k256 << 5;
    for (int idx = tid; idx < M_TILE * 32; idx += NTHR) {
      const int tm = idx >> 5;
      const int c  = idx & 31;
      const int sw = c ^ (tm & 7);
      uint4* dst = reinterpret_cast<uint4*>(s_b[stage][tm]) + sw;
      if (tm < rem && (k8_base + c) < K8) {
        ptx::cp_async_cg_16(dst, reinterpret_cast<const uint4*>(
            x_f16 + static_cast<size_t>(tm) * K) + k8_base + c);
      } else {
        *dst = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    ptx::cp_async_commit();
  };

  int cur_st = 0;
  if (rg_g0 < n_rg_groups && n_k256 > 0) load_b_stage(cur_st, 0);

  const float full_scale = uniform_s2 * pre_tanh_scale;

  for (int rg_g = rg_g0; rg_g < n_rg_groups; rg_g += static_cast<int>(gridDim.x)) {
    const int rg        = rg_g * WARPS + wid;
    const int next_rg_g = rg_g + static_cast<int>(gridDim.x);
    const int next_rg   = next_rg_g * WARPS + wid;
    const bool rg_valid = (rg < n_row_tiles);
    const int q_base    = rg * n_k128;
    const int s_base    = rg * n_k256;

    float acc[NT][4];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      acc[t][0] = 0.0f; acc[t][1] = 0.0f; acc[t][2] = 0.0f; acc[t][3] = 0.0f;
    }

    for (int k256 = 0; k256 < n_k256; ++k256) {
      const int st = cur_st;
      const bool has_next_k   = (k256 + 1 < n_k256);
      const bool has_next_any = has_next_k || (next_rg_g < n_rg_groups);
      if (has_next_k) {
        load_b_stage(st ^ 1, k256 + 1);
        ptx::cp_async_wait<1>();
      } else if (next_rg_g < n_rg_groups) {
        load_b_stage(st ^ 1, 0);
        ptx::cp_async_wait<1>();
      } else {
        ptx::cp_async_wait<0>();
      }
      __syncthreads();

      if (rg_valid) {
        const int k128_0 = k256 << 1;
        const int k128_1 = k128_0 + 1;
        const bool has_1 = (k128_1 < n_k128);

        uint4 q2 = make_uint4(0u, 0u, 0u, 0u), q3 = make_uint4(0u, 0u, 0u, 0u);
        if (has_1) {
          ptx::ld_ef_256b_v8(q_tiles + static_cast<size_t>(q_base + k128_1) * 1024ull + (lane << 5), q2, q3);
        }

        const uint32_t s0_r0 = __shfl_sync(0xFFFFFFFFu, sfa_lane.x, grp * 2 + 0);
        const uint32_t s0_r8 = __shfl_sync(0xFFFFFFFFu, sfa_lane.x, grp * 2 + 1);
        const uint32_t s1_r0 = __shfl_sync(0xFFFFFFFFu, sfa_lane.y, grp * 2 + 0);
        const uint32_t s1_r8 = __shfl_sync(0xFFFFFFFFu, sfa_lane.y, grp * 2 + 1);
        const uint32_t s2_r0 = __shfl_sync(0xFFFFFFFFu, sfa_lane.z, grp * 2 + 0);
        const uint32_t s2_r8 = __shfl_sync(0xFFFFFFFFu, sfa_lane.z, grp * 2 + 1);
        const uint32_t s3_r0 = __shfl_sync(0xFFFFFFFFu, sfa_lane.w, grp * 2 + 0);
        const uint32_t s3_r8 = __shfl_sync(0xFFFFFFFFu, sfa_lane.w, grp * 2 + 1);

        glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q0.x, q0.y,
            static_cast<uint8_t>(s0_r0),       static_cast<uint8_t>(s0_r8),
            static_cast<uint8_t>(s0_r0 >> 8),  static_cast<uint8_t>(s0_r8 >> 8),
            s_b[st], 0, lane, grp, t4);
        glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q0.z, q0.w,
            static_cast<uint8_t>(s0_r0 >> 16), static_cast<uint8_t>(s0_r8 >> 16),
            static_cast<uint8_t>(s0_r0 >> 24), static_cast<uint8_t>(s0_r8 >> 24),
            s_b[st], 1, lane, grp, t4);
        glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q1.x, q1.y,
            static_cast<uint8_t>(s1_r0),       static_cast<uint8_t>(s1_r8),
            static_cast<uint8_t>(s1_r0 >> 8),  static_cast<uint8_t>(s1_r8 >> 8),
            s_b[st], 2, lane, grp, t4);
        glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q1.z, q1.w,
            static_cast<uint8_t>(s1_r0 >> 16), static_cast<uint8_t>(s1_r8 >> 16),
            static_cast<uint8_t>(s1_r0 >> 24), static_cast<uint8_t>(s1_r8 >> 24),
            s_b[st], 3, lane, grp, t4);

        uint4 nq0 = make_uint4(0u, 0u, 0u, 0u), nq1 = make_uint4(0u, 0u, 0u, 0u);
        uint4 next_sfa = make_uint4(0u, 0u, 0u, 0u);
        if (has_next_k) {
          ptx::ld_ef_256b_v8(
              q_tiles + static_cast<size_t>(q_base + (k256 + 1) * 2) * 1024ull + (lane << 5), nq0, nq1);
          next_sfa = ptx::load_scale_tile_ef<P6>(s_tiles, s_base + k256 + 1, lane, bo4);
        } else if (next_rg < n_row_tiles) {
          ptx::ld_ef_256b_v8(
              q_tiles + static_cast<size_t>(next_rg * n_k128) * 1024ull + (lane << 5), nq0, nq1);
          next_sfa = ptx::load_scale_tile_ef<P6>(s_tiles, next_rg * n_k256, lane, bo4);
        }

        if (has_1) {
          glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q2.x, q2.y,
              static_cast<uint8_t>(s2_r0),       static_cast<uint8_t>(s2_r8),
              static_cast<uint8_t>(s2_r0 >> 8),  static_cast<uint8_t>(s2_r8 >> 8),
              s_b[st], 4, lane, grp, t4);
          glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q2.z, q2.w,
              static_cast<uint8_t>(s2_r0 >> 16), static_cast<uint8_t>(s2_r8 >> 16),
              static_cast<uint8_t>(s2_r0 >> 24), static_cast<uint8_t>(s2_r8 >> 24),
              s_b[st], 5, lane, grp, t4);
          glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q3.x, q3.y,
              static_cast<uint8_t>(s3_r0),       static_cast<uint8_t>(s3_r8),
              static_cast<uint8_t>(s3_r0 >> 8),  static_cast<uint8_t>(s3_r8 >> 8),
              s_b[st], 6, lane, grp, t4);
          glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q3.z, q3.w,
              static_cast<uint8_t>(s3_r0 >> 16), static_cast<uint8_t>(s3_r8 >> 16),
              static_cast<uint8_t>(s3_r0 >> 24), static_cast<uint8_t>(s3_r8 >> 24),
              s_b[st], 7, lane, grp, t4);
        }
        q0 = nq0; q1 = nq1; sfa_lane = next_sfa;
      }
      if (has_next_any) cur_st ^= 1;
      if (has_next_k) __syncthreads();
    }

    if (rg_valid) {
      const int r0 = rg * 16 + grp;
      const int r8 = r0 + 8;
      const uint32_t gid0 = (r0 < V) ? static_cast<uint32_t>(row_id_map ? __ldg(row_id_map + r0) : r0) : 0u;
      const uint32_t gid8 = (r8 < V) ? static_cast<uint32_t>(row_id_map ? __ldg(row_id_map + r8) : r8) : 0u;

      #pragma unroll
      for (int t = 0; t < NT; ++t) {
        const int tok0 = (t << 3) + (t4 << 1);
        const int tok1 = tok0 + 1;
        uint64_t k0_best = 0ull, k1_best = 0ull;
        if (r0 < V) {
          if (tok0 < rem) {
            const float l = glimmer_tc::detail::apply_softcap(acc[t][0] * full_scale, softcap);
            if (logits_f32) logits_f32[static_cast<size_t>(tok0) * V + r0] = l;
            if (d_argmax_keys) k0_best = glimmer_tc::detail::mk_argmax_key(l, gid0);
          }
          if (tok1 < rem) {
            const float l = glimmer_tc::detail::apply_softcap(acc[t][1] * full_scale, softcap);
            if (logits_f32) logits_f32[static_cast<size_t>(tok1) * V + r0] = l;
            if (d_argmax_keys) k1_best = glimmer_tc::detail::mk_argmax_key(l, gid0);
          }
        }
        if (r8 < V) {
          if (tok0 < rem) {
            const float l = glimmer_tc::detail::apply_softcap(acc[t][2] * full_scale, softcap);
            if (logits_f32) logits_f32[static_cast<size_t>(tok0) * V + r8] = l;
            if (d_argmax_keys) {
              const uint64_t k = glimmer_tc::detail::mk_argmax_key(l, gid8);
              if (k > k0_best) k0_best = k;
            }
          }
          if (tok1 < rem) {
            const float l = glimmer_tc::detail::apply_softcap(acc[t][3] * full_scale, softcap);
            if (logits_f32) logits_f32[static_cast<size_t>(tok1) * V + r8] = l;
            if (d_argmax_keys) {
              const uint64_t k = glimmer_tc::detail::mk_argmax_key(l, gid8);
              if (k > k1_best) k1_best = k;
            }
          }
        }
        if (d_argmax_keys != nullptr) {
          // Reduce across grp=0..7 at fixed t4 (masks 4, 8, 16 keep t4 invariant!)
          #pragma unroll
          for (int off = 4; off <= 16; off <<= 1) {
            const uint64_t o0 = __shfl_xor_sync(0xFFFFFFFFu, k0_best, off);
            const uint64_t o1 = __shfl_xor_sync(0xFFFFFFFFu, k1_best, off);
            if (o0 > k0_best) k0_best = o0;
            if (o1 > k1_best) k1_best = o1;
          }
          if (grp == 0) {
            if (tok0 < rem && k0_best > 0ull) {
              atomicMax(reinterpret_cast<unsigned long long*>(&s_cta_best[tok0]),
                        static_cast<unsigned long long>(k0_best));
            }
            if (tok1 < rem && k1_best > 0ull) {
              atomicMax(reinterpret_cast<unsigned long long*>(&s_cta_best[tok1]),
                        static_cast<unsigned long long>(k1_best));
            }
          }
        }
      }
    }
    if (next_rg_g < n_rg_groups) __syncthreads();
  }

  // Only 48 global atomicMaxes per token at the very end!
  if (d_argmax_keys != nullptr) {
    __syncthreads();
    if (tid < rem && s_cta_best[tid] > 0ull) {
      atomicMax(reinterpret_cast<unsigned long long*>(d_argmax_keys + tid),
                static_cast<unsigned long long>(s_cta_best[tid]));
    }
  }

  if constexpr (USE_PDL) ptx::pdl_launch_dependents();
}


// =============================================================================
// VARIANT C-TMA: Warp-Specialized 3-Stage TMA 1D+2D Fused GateUp [39936,6656]
//                -> Inline SwiGLU -> Inline NVFP4 (cvt.rn.satfinite.e2m1x2.f32)
//   - C_WARPS = 4 consumers + 1 TMA producer = 160 thr/CTA, 48 persistent CTAs
//   - K_STAGE = 512 (4 k128 = 2 k256 -> 52 = 13*4 EXACT, 1248/48 = 26 EXACT!)
//   - M=1 SMEM = 31.4 KB, M=16 SMEM = 46.7 KB <= 48 KB -> FULL PDL CO-RESIDENCY!
// =============================================================================

static constexpr int32_t kMaxGuFusedKs2Tiles = 2048;

template <bool P6, bool USE_PDL, int STAGES = 3, bool KSPLIT = false, bool FUSED_KS2 = false>
__global__ __launch_bounds__(160, 4)
void k_varC_tma_gate_up_swiglu_m1(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    int32_t inter_N, int32_t n_k128, int32_t n_k256,
    glimmer_tc::SegmentScale2Desc seg_s2, uint8_t p6_bo,
    glimmer_tc::Nvfp4ActMatrix x_nv,
    float down_input_scale,
    glimmer_tc::Nvfp4ActMatrix h_nv_out,
    __nv_bfloat16* __restrict__ h_bf16_out,
    float* __restrict__ ksplit_partials = nullptr,
    uint32_t* __restrict__ ksplit_arr = nullptr) {
  static_assert(STAGES >= 2 && STAGES <= 4, "STAGES must be 2..4");
  static_assert(!FUSED_KS2 || KSPLIT, "FUSED_KS2 requires KSPLIT");
  constexpr int C_WARPS  = 4;
  constexpr int S_TILE_B = P6 ? 192 : 256;
  constexpr int Q_HALF_B = C_WARPS * 1024;       // 4096 B Gate + 4096 B Up = 8192 B/stage
  constexpr int S_HALF_B = (C_WARPS / 2) * S_TILE_B;  // 384 B (P6) / 512 B (P8) each

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const int n_inter_tiles = (inter_N + 15) >> 4;
  const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const int src_a = (grp << 1) | (t4 & 1);

  __shared__ alignas(128) uint8_t s_gq[STAGES][Q_HALF_B];
  __shared__ alignas(128) uint8_t s_uq[STAGES][Q_HALF_B];
  __shared__ alignas(128) uint8_t s_gs[STAGES][S_HALF_B];
  __shared__ alignas(128) uint8_t s_us[STAGES][S_HALF_B];
  __shared__ alignas(16)  uint8_t s_bq[4096];
  __shared__ alignas(16)  uint8_t s_bs[512];
  __shared__ alignas(16)  float   s_red_g[C_WARPS][16];
  __shared__ alignas(16)  float   s_red_u[C_WARPS][16];
  __shared__ alignas(8)   uint64_t mbar_full[STAGES];
  __shared__ alignas(8)   uint64_t mbar_empty[STAGES];

  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      ptx::mbarrier_init(&mbar_full[s], 1u);
      ptx::mbarrier_init(&mbar_empty[s], static_cast<uint32_t>(C_WARPS));
    }
    ptx::fence_proxy_async_shared_cta();
  }
  __syncthreads();

  if constexpr (USE_PDL) ptx::pdl_wait();

  const int q_u4 = x_nv.K_pad >> 5;
  const int s_u4 = x_nv.K_pad >> 8;
  for (int i = tid; i < q_u4; i += 160) reinterpret_cast<uint4*>(s_bq)[i] = __ldg(reinterpret_cast<const uint4*>(x_nv.q) + i);
  for (int i = tid; i < s_u4; i += 160) reinterpret_cast<uint4*>(s_bs)[i] = __ldg(reinterpret_cast<const uint4*>(x_nv.sc) + i);
  if constexpr (!KSPLIT) {
    if (blockIdx.x == 0 && tid == 0 && h_nv_out.s2 != nullptr && down_input_scale > 0.0f) {
      h_nv_out.s2[0] = down_input_scale;
    }
  }
  const float xs = __ldg(x_nv.s2);
  __syncthreads();

  const int k_mid      = KSPLIT ? (((n_k128 + 1) >> 1) & ~1) : n_k128;
  const int total_work = KSPLIT ? (n_inter_tiles * 2) : n_inter_tiles;
  const float inv_dn   = (down_input_scale > 0.0f) ? (1.0f / down_input_scale) : 0.0f;
  const bool emit_nv   = (h_nv_out.q != nullptr && down_input_scale > 0.0f);

  if (wid == C_WARPS) {
    if (lane == 0) {
      int stg = 0;
      uint32_t empty_par = 0u;
      int issued = 0;
      for (int w = static_cast<int>(blockIdx.x); w < total_work; w += static_cast<int>(gridDim.x)) {
        const int rg        = KSPLIT ? (w >> 1) : w;
        const int split     = KSPLIT ? (w & 1) : 0;
        const int k_beg     = (KSPLIT && split != 0) ? k_mid : 0;
        const int k_end     = (KSPLIT && split == 0) ? k_mid : n_k128;
        const int n_chunks  = ((k_end - k_beg) + C_WARPS - 1) / C_WARPS;
        const int k256_end  = (k_end + 1) >> 1;
        const int rg_up     = rg + n_inter_tiles;
        const size_t gq_off = static_cast<size_t>(rg) * n_k128 * 1024ull;
        const size_t uq_off = static_cast<size_t>(rg_up) * n_k128 * 1024ull;
        const size_t gs_off = static_cast<size_t>(rg) * n_k256 * S_TILE_B;
        const size_t us_off = static_cast<size_t>(rg_up) * n_k256 * S_TILE_B;
        for (int ch = 0; ch < n_chunks; ++ch) {
          if (issued >= STAGES) {
            ptx::mbarrier_wait_parity(&mbar_empty[stg], (empty_par >> stg) & 1u);
            empty_par ^= (1u << stg);
          }
          const int k128_base = k_beg + ch * C_WARPS;
          const int k256_base = k128_base >> 1;
          const int cnt_k128  = min(C_WARPS, k_end - k128_base);
          const int cnt_k256  = min(C_WARPS / 2, k256_end - k256_base);
          const uint32_t qb   = static_cast<uint32_t>(cnt_k128) * 1024u;
          const uint32_t sb   = static_cast<uint32_t>(cnt_k256) * S_TILE_B;
          ptx::mbarrier_expect_tx(&mbar_full[stg], (qb + sb) * 2u);
          ptx::tma1d_ef(s_gq[stg], q_tiles + gq_off + static_cast<size_t>(k128_base) * 1024ull, qb, &mbar_full[stg]);
          ptx::tma1d_ef(s_uq[stg], q_tiles + uq_off + static_cast<size_t>(k128_base) * 1024ull, qb, &mbar_full[stg]);
          ptx::tma1d_ef(s_gs[stg], s_tiles + gs_off + static_cast<size_t>(k256_base) * S_TILE_B, sb, &mbar_full[stg]);
          ptx::tma1d_ef(s_us[stg], s_tiles + us_off + static_cast<size_t>(k256_base) * S_TILE_B, sb, &mbar_full[stg]);
          ++issued;
          if (++stg == STAGES) stg = 0;
        }
      }
    }
  } else {
    int stg = 0;
    uint32_t full_par = 0u;
    for (int w = static_cast<int>(blockIdx.x); w < total_work; w += static_cast<int>(gridDim.x)) {
      const int rg       = KSPLIT ? (w >> 1) : w;
      const int split    = KSPLIT ? (w & 1) : 0;
      const int k_beg    = (KSPLIT && split != 0) ? k_mid : 0;
      const int k_end    = (KSPLIT && split == 0) ? k_mid : n_k128;
      const int n_chunks = ((k_end - k_beg) + C_WARPS - 1) / C_WARPS;
      float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
      float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
      for (int ch = 0; ch < n_chunks; ++ch) {
        ptx::mbarrier_wait_parity(&mbar_full[stg], (full_par >> stg) & 1u);
        full_par ^= (1u << stg);

        const int k128 = k_beg + ch * C_WARPS + wid;
        if (k128 < k_end) {
          const int s_loc = wid >> 1;
          const int s_odd = wid & 1;
          const uint4* gqp = reinterpret_cast<const uint4*>(s_gq[stg] + wid * 1024);
          const uint4* uqp = reinterpret_cast<const uint4*>(s_uq[stg] + wid * 1024);
          const uint4 gq0 = gqp[lane * 2 + 0], gq1 = gqp[lane * 2 + 1];
          const uint4 uq0 = uqp[lane * 2 + 0], uq1 = uqp[lane * 2 + 1];
          const uint4 gsfa = ptx::unpack_scale_tile_smem<P6>(s_gs[stg] + s_loc * S_TILE_B, lane, bo4);
          const uint4 usfa = ptx::unpack_scale_tile_smem<P6>(s_us[stg] + s_loc * S_TILE_B, lane, bo4);

          const uint32_t gsfa0_sh = __shfl_sync(0xFFFFFFFFu, s_odd ? gsfa.z : gsfa.x, src_a);
          const uint32_t gsfa1_sh = __shfl_sync(0xFFFFFFFFu, s_odd ? gsfa.w : gsfa.y, src_a);
          const uint32_t usfa0_sh = __shfl_sync(0xFFFFFFFFu, s_odd ? usfa.z : usfa.x, src_a);
          const uint32_t usfa1_sh = __shfl_sync(0xFFFFFFFFu, s_odd ? usfa.w : usfa.y, src_a);
          const uint32_t gsfa0 = (t4 < 2) ? gsfa0_sh : 0u;
          const uint32_t gsfa1 = (t4 < 2) ? gsfa1_sh : 0u;
          const uint32_t usfa0 = (t4 < 2) ? usfa0_sh : 0u;
          const uint32_t usfa1 = (t4 < 2) ? usfa1_sh : 0u;

          const int kb = k128 * 64;
          const int sb = k128 * 8;
          const uint32_t b0_0 = (grp == 0) ? *reinterpret_cast<const uint32_t*>(&s_bq[kb +  0 + (t4 << 2)]) : 0u;
          const uint32_t b1_0 = (grp == 0) ? *reinterpret_cast<const uint32_t*>(&s_bq[kb + 16 + (t4 << 2)]) : 0u;
          const uint32_t sfb0 = (lane == 0) ? *reinterpret_cast<const uint32_t*>(&s_bs[sb + 0]) : 0u;
          const uint32_t b0_1 = (grp == 0) ? *reinterpret_cast<const uint32_t*>(&s_bq[kb + 32 + (t4 << 2)]) : 0u;
          const uint32_t b1_1 = (grp == 0) ? *reinterpret_cast<const uint32_t*>(&s_bq[kb + 48 + (t4 << 2)]) : 0u;
          const uint32_t sfb1 = (lane == 0) ? *reinterpret_cast<const uint32_t*>(&s_bs[sb + 4]) : 0u;

          glimmer_tc::detail::mma_m16n8k64_nvfp4(g0, g1, g2, g3, gq0.x, gq0.y, gq0.z, gq0.w, b0_0, b1_0, gsfa0, sfb0);
          glimmer_tc::detail::mma_m16n8k64_nvfp4(g0, g1, g2, g3, gq1.x, gq1.y, gq1.z, gq1.w, b0_1, b1_1, gsfa1, sfb1);
          glimmer_tc::detail::mma_m16n8k64_nvfp4(u0, u1, u2, u3, uq0.x, uq0.y, uq0.z, uq0.w, b0_0, b1_0, usfa0, sfb0);
          glimmer_tc::detail::mma_m16n8k64_nvfp4(u0, u1, u2, u3, uq1.x, uq1.y, uq1.z, uq1.w, b0_1, b1_1, usfa1, sfb1);
        }
        __syncwarp();
        if (lane == 0) ptx::mbarrier_arrive(&mbar_empty[stg]);
        if (++stg == STAGES) stg = 0;
      }

      if (t4 == 0) {
        s_red_g[wid][grp]     = g0;
        s_red_g[wid][grp + 8] = g2;
        s_red_u[wid][grp]     = u0;
        s_red_u[wid][grp + 8] = u2;
      }
      ptx::bar_sync_named<1, 128>();
      if (wid == 0) {
        const int r0 = rg * 16 + grp;
        const int r8 = r0 + 8;
        float sg0 = 0.0f, sg8 = 0.0f, su0 = 0.0f, su8 = 0.0f;
        #pragma unroll
        for (int w_i = 0; w_i < C_WARPS; ++w_i) {
          sg0 += s_red_g[w_i][grp];     sg8 += s_red_g[w_i][grp + 8];
          su0 += s_red_u[w_i][grp];     su8 += s_red_u[w_i][grp + 8];
        }
        if constexpr (KSPLIT && FUSED_KS2) {
          __syncwarp();
          if (t4 == 0) {
            s_red_g[0][grp]     = sg0;
            s_red_g[0][grp + 8] = sg8;
            s_red_u[0][grp]     = su0;
            s_red_u[0][grp + 8] = su8;
          }
          __syncwarp();
          int is_last = 0;
          if (lane == 0) {
            const size_t sp_stride = 2ull * static_cast<size_t>(inter_N);
            float4* my_g4 = reinterpret_cast<float4*>(
                ksplit_partials + static_cast<size_t>(split) * sp_stride + static_cast<size_t>(rg) * 16ull);
            float4* my_u4 = reinterpret_cast<float4*>(
                ksplit_partials + static_cast<size_t>(split) * sp_stride + static_cast<size_t>(inter_N) +
                static_cast<size_t>(rg) * 16ull);
            const float4* sg4 = reinterpret_cast<const float4*>(s_red_g[0]);
            const float4* su4 = reinterpret_cast<const float4*>(s_red_u[0]);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
              const float4 gv = sg4[i];
              const float4 uv = su4[i];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
              asm volatile("st.global.cg.v4.f32 [%0], {%1,%2,%3,%4};\n"
                           :: "l"(my_g4 + i), "f"(gv.x), "f"(gv.y), "f"(gv.z), "f"(gv.w) : "memory");
              asm volatile("st.global.cg.v4.f32 [%0], {%1,%2,%3,%4};\n"
                           :: "l"(my_u4 + i), "f"(uv.x), "f"(uv.y), "f"(uv.z), "f"(uv.w) : "memory");
#else
              my_g4[i] = gv;
              my_u4[i] = uv;
#endif
            }
            uint32_t old = 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            asm volatile("atom.global.acq_rel.gpu.add.u32 %0, [%1], 1;\n"
                         : "=r"(old) : "l"(ksplit_arr + rg) : "memory");
#else
            old = atomicAdd(ksplit_arr + rg, 1u);
#endif
            if (old == 1u) {
              is_last = 1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
              asm volatile("st.global.relaxed.gpu.u32 [%0], 0;\n" :: "l"(ksplit_arr + rg) : "memory");
#else
              ksplit_arr[rg] = 0u;
#endif
              const int other = split ^ 1;
              float4* ot_g4 = reinterpret_cast<float4*>(
                  ksplit_partials + static_cast<size_t>(other) * sp_stride + static_cast<size_t>(rg) * 16ull);
              float4* ot_u4 = reinterpret_cast<float4*>(
                  ksplit_partials + static_cast<size_t>(other) * sp_stride + static_cast<size_t>(inter_N) +
                  static_cast<size_t>(rg) * 16ull);
              float4* dg4 = reinterpret_cast<float4*>(s_red_g[1]);
              float4* du4 = reinterpret_cast<float4*>(s_red_u[1]);
              #pragma unroll
              for (int i = 0; i < 4; ++i) {
                float4 gv, uv;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];\n"
                             : "=f"(gv.x), "=f"(gv.y), "=f"(gv.z), "=f"(gv.w) : "l"(ot_g4 + i) : "memory");
                asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];\n"
                             : "=f"(uv.x), "=f"(uv.y), "=f"(uv.z), "=f"(uv.w) : "l"(ot_u4 + i) : "memory");
#else
                gv = ot_g4[i];
                uv = ot_u4[i];
#endif
                dg4[i] = gv;
                du4[i] = uv;
              }
            }
          }
          is_last = __shfl_sync(0xFFFFFFFFu, is_last, 0);
          if (is_last) {
            __syncwarp();
            const float g_s0_r0 = (split == 0) ? s_red_g[0][grp]     : s_red_g[1][grp];
            const float g_s1_r0 = (split == 0) ? s_red_g[1][grp]     : s_red_g[0][grp];
            const float g_s0_r8 = (split == 0) ? s_red_g[0][grp + 8] : s_red_g[1][grp + 8];
            const float g_s1_r8 = (split == 0) ? s_red_g[1][grp + 8] : s_red_g[0][grp + 8];
            const float u_s0_r0 = (split == 0) ? s_red_u[0][grp]     : s_red_u[1][grp];
            const float u_s1_r0 = (split == 0) ? s_red_u[1][grp]     : s_red_u[0][grp];
            const float u_s0_r8 = (split == 0) ? s_red_u[0][grp + 8] : s_red_u[1][grp + 8];
            const float u_s1_r8 = (split == 0) ? s_red_u[1][grp + 8] : s_red_u[0][grp + 8];
            const float fg0 = (r0 < inter_N) ? __fadd_rn(g_s0_r0, g_s1_r0) : 0.0f;
            const float fg8 = (r8 < inter_N) ? __fadd_rn(g_s0_r8, g_s1_r8) : 0.0f;
            const float fu0 = (r0 < inter_N) ? __fadd_rn(u_s0_r0, u_s1_r0) : 0.0f;
            const float fu8 = (r8 < inter_N) ? __fadd_rn(u_s0_r8, u_s1_r8) : 0.0f;
            const float ws_g0 = (r0 < inter_N) ? (seg_s2.get(r0) * xs) : 0.0f;
            const float ws_g8 = (r8 < inter_N) ? (seg_s2.get(r8) * xs) : 0.0f;
            const float ws_u0 = (r0 < inter_N) ? (seg_s2.get(inter_N + r0) * xs) : 0.0f;
            const float ws_u8 = (r8 < inter_N) ? (seg_s2.get(inter_N + r8) * xs) : 0.0f;
            const float h_r0  = (r0 < inter_N) ? glimmer_tc::detail::silu_mul_f32(fg0 * ws_g0, fu0 * ws_u0) : 0.0f;
            const float h_r8  = (r8 < inter_N) ? glimmer_tc::detail::silu_mul_f32(fg8 * ws_g8, fu8 * ws_u8) : 0.0f;
            if (h_bf16_out != nullptr && t4 == 0) {
              if (r0 < inter_N) h_bf16_out[r0] = __float2bfloat16_rn(h_r0);
              if (r8 < inter_N) h_bf16_out[r8] = __float2bfloat16_rn(h_r8);
            }
            if (emit_nv) {
              glimmer_tc::detail::warp_quant16_rows_to_nvfp4(
                  h_r0, h_r8, inv_dn, grp, (t4 == 0), true, h_nv_out.q, h_nv_out.sc, rg);
            }
            if (rg == 0 && lane == 0 && h_nv_out.s2 != nullptr && down_input_scale > 0.0f) {
              h_nv_out.s2[0] = down_input_scale;
            }
          }
        } else if constexpr (KSPLIT) {
          if (t4 == 0) {
            float* g_dst = ksplit_partials + static_cast<size_t>(split) * 2ull * inter_N;
            float* u_dst = g_dst + inter_N;
            if (r0 < inter_N) { g_dst[r0] = sg0; u_dst[r0] = su0; }
            if (r8 < inter_N) { g_dst[r8] = sg8; u_dst[r8] = su8; }
          }
        } else {
          const float ws_g0 = (r0 < inter_N) ? (seg_s2.get(r0) * xs) : 0.0f;
          const float ws_g8 = (r8 < inter_N) ? (seg_s2.get(r8) * xs) : 0.0f;
          const float ws_u0 = (r0 < inter_N) ? (seg_s2.get(inter_N + r0) * xs) : 0.0f;
          const float ws_u8 = (r8 < inter_N) ? (seg_s2.get(inter_N + r8) * xs) : 0.0f;
          const float h_r0  = (r0 < inter_N) ? glimmer_tc::detail::silu_mul_f32(sg0 * ws_g0, su0 * ws_u0) : 0.0f;
          const float h_r8  = (r8 < inter_N) ? glimmer_tc::detail::silu_mul_f32(sg8 * ws_g8, su8 * ws_u8) : 0.0f;
          if (h_bf16_out != nullptr && t4 == 0) {
            if (r0 < inter_N) h_bf16_out[r0] = __float2bfloat16_rn(h_r0);
            if (r8 < inter_N) h_bf16_out[r8] = __float2bfloat16_rn(h_r8);
          }
          if (emit_nv) {
            glimmer_tc::detail::warp_quant16_rows_to_nvfp4(
                h_r0, h_r8, inv_dn, grp, (t4 == 0), true, h_nv_out.q, h_nv_out.sc, rg);
          }
        }
      }
      ptx::bar_sync_named<1, 128>();
    }
  }
  __syncthreads();
  if constexpr (USE_PDL) ptx::pdl_launch_dependents();
}

template <int NT, int STAGES, bool P6>
static constexpr size_t varC_tma_gate_up_smem_bytes() {
  constexpr int C_WARPS  = 4;
  constexpr int M_TILE   = NT * 8;
  constexpr int S_TILE_B = P6 ? 192 : 256;
  constexpr int Q_HALF_B = C_WARPS * 1024;
  constexpr int S_HALF_B = (C_WARPS / 2) * S_TILE_B;
  constexpr int XQ_STG_B = M_TILE * (C_WARPS * 64);
  constexpr int XS_STG_B = M_TILE * (C_WARPS * 8);
  constexpr size_t off_xq = (static_cast<size_t>(STAGES * (2 * Q_HALF_B + 2 * S_HALF_B)) + 127ull) & ~127ull;
  constexpr size_t off_red = (off_xq + static_cast<size_t>(STAGES * (XQ_STG_B + XS_STG_B)) + 15ull) & ~15ull;
  constexpr size_t off_mbar = (off_red + static_cast<size_t>(2 * (C_WARPS - 1) * NT * 32) * sizeof(float4) +
                               static_cast<size_t>(M_TILE) * sizeof(float) + 7ull) & ~7ull;
  return off_mbar + static_cast<size_t>(2 * STAGES) * sizeof(uint64_t);
}

template <int NT, bool P6, bool USE_PDL, int STAGES = (NT <= 2 ? 3 : 2), bool KSPLIT = false>
__global__ __launch_bounds__(160, (NT <= 2 ? 4 : (NT <= 4 ? 2 : 1)))
void k_varC_tma_gate_up_swiglu_mb(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    const __grid_constant__ CUtensorMap tmap_xq,
    const __grid_constant__ CUtensorMap tmap_xs,
    int32_t inter_N, int32_t n_k128, int32_t n_k256,
    glimmer_tc::SegmentScale2Desc seg_s2, uint8_t p6_bo,
    const float* __restrict__ x_s2, int32_t M,
    float down_input_scale,
    glimmer_tc::Nvfp4ActMatrix h_nv_out,
    __nv_bfloat16* __restrict__ h_bf16_out,
    float* __restrict__ ksplit_partials = nullptr) {
  constexpr int C_WARPS  = 4;
  constexpr int M_TILE   = NT * 8;
  constexpr int S_TILE_B = P6 ? 192 : 256;
  constexpr int Q_HALF_B = C_WARPS * 1024;            // 4096 B each (Gate + Up = 8192 B)
  constexpr int S_HALF_B = (C_WARPS / 2) * S_TILE_B;  // 384 B / 512 B each
  constexpr int XQ_ROW_B = C_WARPS * 64;              // 256 B/tok (K_STAGE=512)
  constexpr int XS_ROW_B = C_WARPS * 8;               // 32 B/tok
  constexpr int XQ_STG_B = M_TILE * XQ_ROW_B;
  constexpr int XS_STG_B = M_TILE * XS_ROW_B;

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const int rem  = min(M_TILE, M);
  const int n_inter_tiles = (inter_N + 15) >> 4;
  const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const int src_a = (grp << 1) | (t4 & 1);

  extern __shared__ uint8_t dyn_smem[];
  uint8_t*  s_gq_base  = dyn_smem;
  uint8_t*  s_uq_base  = s_gq_base + STAGES * Q_HALF_B;
  uint8_t*  s_gs_base  = s_uq_base + STAGES * Q_HALF_B;
  uint8_t*  s_us_base  = s_gs_base + STAGES * S_HALF_B;
  constexpr size_t off_xq = (static_cast<size_t>(STAGES * (2 * Q_HALF_B + 2 * S_HALF_B)) + 127ull) & ~127ull;
  uint8_t*  s_xq_base  = dyn_smem + off_xq;
  uint8_t*  s_xs_base  = s_xq_base + STAGES * XQ_STG_B;
  constexpr size_t off_red = (off_xq + static_cast<size_t>(STAGES * (XQ_STG_B + XS_STG_B)) + 15ull) & ~15ull;
  float4*   s_red      = reinterpret_cast<float4*>(dyn_smem + off_red);
  float*    s_xs2      = reinterpret_cast<float*>(s_red + 2 * (C_WARPS - 1) * NT * 32);
  constexpr size_t off_mbar = (off_red + static_cast<size_t>(2 * (C_WARPS - 1) * NT * 32) * sizeof(float4) +
                               static_cast<size_t>(M_TILE) * sizeof(float) + 7ull) & ~7ull;
  uint64_t* mbar_full  = reinterpret_cast<uint64_t*>(dyn_smem + off_mbar);
  uint64_t* mbar_empty = mbar_full + STAGES;

  if (tid == 0) {
    ptx::prefetch_tensormap(&tmap_xq);
    ptx::prefetch_tensormap(&tmap_xs);
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      ptx::mbarrier_init(&mbar_full[s], 1u);
      ptx::mbarrier_init(&mbar_empty[s], static_cast<uint32_t>(C_WARPS));
    }
    ptx::fence_proxy_async_shared_cta();
  }
  __syncthreads();

  if constexpr (USE_PDL) ptx::pdl_wait();

  if (tid < M_TILE) {
    s_xs2[tid] = (tid < rem) ? __ldg(x_s2 + tid) : 0.0f;
    if constexpr (!KSPLIT) {
      if (blockIdx.x == 0 && tid < rem && h_nv_out.s2 != nullptr && down_input_scale > 0.0f) {
        h_nv_out.s2[tid] = down_input_scale;
      }
    }
  }
  __syncthreads();

  const int k_mid      = KSPLIT ? (((n_k128 + 1) >> 1) & ~1) : n_k128;
  const int total_work = KSPLIT ? (n_inter_tiles * 2) : n_inter_tiles;
  const float inv_dn   = (down_input_scale > 0.0f) ? (1.0f / down_input_scale) : 0.0f;
  const bool emit_nv   = (h_nv_out.q != nullptr && down_input_scale > 0.0f);
  const int h_q_stride = h_nv_out.K_pad >> 1;
  const int h_s_stride = h_nv_out.K_pad >> 4;

  if (wid == C_WARPS) {
    if (lane == 0) {
      int stg = 0;
      uint32_t empty_par = 0u;
      int issued = 0;
      for (int w = static_cast<int>(blockIdx.x); w < total_work; w += static_cast<int>(gridDim.x)) {
        const int rg        = KSPLIT ? (w >> 1) : w;
        const int split     = KSPLIT ? (w & 1) : 0;
        const int k_beg     = (KSPLIT && split != 0) ? k_mid : 0;
        const int k_end     = (KSPLIT && split == 0) ? k_mid : n_k128;
        const int n_chunks  = ((k_end - k_beg) + C_WARPS - 1) / C_WARPS;
        const int k256_end  = (k_end + 1) >> 1;
        const int rg_up     = rg + n_inter_tiles;
        const size_t gq_off = static_cast<size_t>(rg) * n_k128 * 1024ull;
        const size_t uq_off = static_cast<size_t>(rg_up) * n_k128 * 1024ull;
        const size_t gs_off = static_cast<size_t>(rg) * n_k256 * S_TILE_B;
        const size_t us_off = static_cast<size_t>(rg_up) * n_k256 * S_TILE_B;
        for (int ch = 0; ch < n_chunks; ++ch) {
          if (issued >= STAGES) {
            ptx::mbarrier_wait_parity(&mbar_empty[stg], (empty_par >> stg) & 1u);
            empty_par ^= (1u << stg);
          }
          const int k128_base = k_beg + ch * C_WARPS;
          const int k256_base = k128_base >> 1;
          const int cnt_k128  = min(C_WARPS, k_end - k128_base);
          const int cnt_k256  = min(C_WARPS / 2, k256_end - k256_base);
          const uint32_t qb   = static_cast<uint32_t>(cnt_k128) * 1024u;
          const uint32_t sb   = static_cast<uint32_t>(cnt_k256) * S_TILE_B;
          ptx::mbarrier_expect_tx(&mbar_full[stg], (qb + sb) * 2u + XQ_STG_B + XS_STG_B);
          ptx::tma1d_ef(s_gq_base + stg * Q_HALF_B, q_tiles + gq_off + static_cast<size_t>(k128_base) * 1024ull, qb, &mbar_full[stg]);
          ptx::tma1d_ef(s_uq_base + stg * Q_HALF_B, q_tiles + uq_off + static_cast<size_t>(k128_base) * 1024ull, qb, &mbar_full[stg]);
          ptx::tma1d_ef(s_gs_base + stg * S_HALF_B, s_tiles + gs_off + static_cast<size_t>(k256_base) * S_TILE_B, sb, &mbar_full[stg]);
          ptx::tma1d_ef(s_us_base + stg * S_HALF_B, s_tiles + us_off + static_cast<size_t>(k256_base) * S_TILE_B, sb, &mbar_full[stg]);
          ptx::tma2d_normal(s_xq_base + stg * XQ_STG_B, &tmap_xq, (k128_base * 64) >> 2, 0, &mbar_full[stg]);
          ptx::tma2d_normal(s_xs_base + stg * XS_STG_B, &tmap_xs, (k128_base * 8) >> 2,  0, &mbar_full[stg]);
          ++issued;
          if (++stg == STAGES) stg = 0;
        }
      }
    }
  } else {
    int stg = 0;
    uint32_t full_par = 0u;
    for (int w = static_cast<int>(blockIdx.x); w < total_work; w += static_cast<int>(gridDim.x)) {
      const int rg       = KSPLIT ? (w >> 1) : w;
      const int split    = KSPLIT ? (w & 1) : 0;
      const int k_beg    = (KSPLIT && split != 0) ? k_mid : 0;
      const int k_end    = (KSPLIT && split == 0) ? k_mid : n_k128;
      const int n_chunks = ((k_end - k_beg) + C_WARPS - 1) / C_WARPS;
      float acc_g[NT][4], acc_u[NT][4];
      #pragma unroll
      for (int t = 0; t < NT; ++t) {
        acc_g[t][0] = 0.0f; acc_g[t][1] = 0.0f; acc_g[t][2] = 0.0f; acc_g[t][3] = 0.0f;
        acc_u[t][0] = 0.0f; acc_u[t][1] = 0.0f; acc_u[t][2] = 0.0f; acc_u[t][3] = 0.0f;
      }

      for (int ch = 0; ch < n_chunks; ++ch) {
        ptx::mbarrier_wait_parity(&mbar_full[stg], (full_par >> stg) & 1u);
        full_par ^= (1u << stg);

        const int k128 = k_beg + ch * C_WARPS + wid;
        if (k128 < k_end) {
          const int s_loc = wid >> 1;
          const int s_odd = wid & 1;
          const uint4* gqp = reinterpret_cast<const uint4*>(s_gq_base + stg * Q_HALF_B + wid * 1024);
          const uint4* uqp = reinterpret_cast<const uint4*>(s_uq_base + stg * Q_HALF_B + wid * 1024);
          const uint4 gq0 = gqp[lane * 2 + 0], gq1 = gqp[lane * 2 + 1];
          const uint4 uq0 = uqp[lane * 2 + 0], uq1 = uqp[lane * 2 + 1];
          const uint4 gsfa = ptx::unpack_scale_tile_smem<P6>(s_gs_base + stg * S_HALF_B + s_loc * S_TILE_B, lane, bo4);
          const uint4 usfa = ptx::unpack_scale_tile_smem<P6>(s_us_base + stg * S_HALF_B + s_loc * S_TILE_B, lane, bo4);

          const uint32_t gsfa0_sh = __shfl_sync(0xFFFFFFFFu, s_odd ? gsfa.z : gsfa.x, src_a);
          const uint32_t gsfa1_sh = __shfl_sync(0xFFFFFFFFu, s_odd ? gsfa.w : gsfa.y, src_a);
          const uint32_t usfa0_sh = __shfl_sync(0xFFFFFFFFu, s_odd ? usfa.z : usfa.x, src_a);
          const uint32_t usfa1_sh = __shfl_sync(0xFFFFFFFFu, s_odd ? usfa.w : usfa.y, src_a);
          const uint32_t gsfa0 = (t4 < 2) ? gsfa0_sh : 0u;
          const uint32_t gsfa1 = (t4 < 2) ? gsfa1_sh : 0u;
          const uint32_t usfa0 = (t4 < 2) ? usfa0_sh : 0u;
          const uint32_t usfa1 = (t4 < 2) ? usfa1_sh : 0u;

          const uint8_t* xq_stg = s_xq_base + stg * XQ_STG_B;
          const uint8_t* xs_stg = s_xs_base + stg * XS_STG_B;
          #pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int xq_col = wid * 64 + h * 32 + (t4 << 2);
            const int xs_col = wid * 8 + h * 4;
            const uint4 gqv = (h == 0) ? gq0 : gq1;
            const uint4 uqv = (h == 0) ? uq0 : uq1;
            const uint32_t gsf = (h == 0) ? gsfa0 : gsfa1;
            const uint32_t usf = (h == 0) ? usfa0 : usfa1;
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
              const int tok = (t << 3) + grp;
              const uint32_t b0  = *reinterpret_cast<const uint32_t*>(xq_stg + tok * XQ_ROW_B + xq_col);
              const uint32_t b1  = *reinterpret_cast<const uint32_t*>(xq_stg + tok * XQ_ROW_B + xq_col + 16);
              const uint32_t sfb = (t4 == 0) ? *reinterpret_cast<const uint32_t*>(xs_stg + tok * XS_ROW_B + xs_col) : 0u;
              glimmer_tc::detail::mma_m16n8k64_nvfp4(
                  acc_g[t][0], acc_g[t][1], acc_g[t][2], acc_g[t][3],
                  gqv.x, gqv.y, gqv.z, gqv.w, b0, b1, gsf, sfb);
              glimmer_tc::detail::mma_m16n8k64_nvfp4(
                  acc_u[t][0], acc_u[t][1], acc_u[t][2], acc_u[t][3],
                  uqv.x, uqv.y, uqv.z, uqv.w, b0, b1, usf, sfb);
            }
          }
        }
        __syncwarp();
        if (lane == 0) ptx::mbarrier_arrive(&mbar_empty[stg]);
        if (++stg == STAGES) stg = 0;
      }

      if (wid > 0) {
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
          s_red[((0 * (C_WARPS - 1) + (wid - 1)) * NT + t) * 32 + lane] =
              make_float4(acc_g[t][0], acc_g[t][1], acc_g[t][2], acc_g[t][3]);
          s_red[((1 * (C_WARPS - 1) + (wid - 1)) * NT + t) * 32 + lane] =
              make_float4(acc_u[t][0], acc_u[t][1], acc_u[t][2], acc_u[t][3]);
        }
      }
      ptx::bar_sync_named<1, 128>();

      if (wid == 0) {
        const int r0 = rg * 16 + grp;
        const int r8 = r0 + 8;
        const float ws_g0 = (r0 < inter_N) ? seg_s2.get(r0) : 0.0f;
        const float ws_g8 = (r8 < inter_N) ? seg_s2.get(r8) : 0.0f;
        const float ws_u0 = (r0 < inter_N) ? seg_s2.get(inter_N + r0) : 0.0f;
        const float ws_u8 = (r8 < inter_N) ? seg_s2.get(inter_N + r8) : 0.0f;

        #pragma unroll
        for (int t = 0; t < NT; ++t) {
          float g0 = acc_g[t][0], g1 = acc_g[t][1], g2 = acc_g[t][2], g3 = acc_g[t][3];
          float u0 = acc_u[t][0], u1 = acc_u[t][1], u2 = acc_u[t][2], u3 = acc_u[t][3];
          #pragma unroll
          for (int w = 0; w < C_WARPS - 1; ++w) {
            const float4 pg = s_red[((0 * (C_WARPS - 1) + w) * NT + t) * 32 + lane];
            const float4 pu = s_red[((1 * (C_WARPS - 1) + w) * NT + t) * 32 + lane];
            g0 += pg.x; g1 += pg.y; g2 += pg.z; g3 += pg.w;
            u0 += pu.x; u1 += pu.y; u2 += pu.z; u3 += pu.w;
          }
          const int tok0 = (t << 3) + (t4 << 1);
          const int tok1 = tok0 + 1;
          if constexpr (KSPLIT) {
            const size_t sp_off = static_cast<size_t>(split) * static_cast<size_t>(M) * 2ull * static_cast<size_t>(inter_N);
            if (tok0 < rem) {
              float* g_dst = ksplit_partials + sp_off + static_cast<size_t>(tok0) * 2ull * static_cast<size_t>(inter_N);
              float* u_dst = g_dst + inter_N;
              if (r0 < inter_N) { g_dst[r0] = g0; u_dst[r0] = u0; }
              if (r8 < inter_N) { g_dst[r8] = g2; u_dst[r8] = u2; }
            }
            if (tok1 < rem) {
              float* g_dst = ksplit_partials + sp_off + static_cast<size_t>(tok1) * 2ull * static_cast<size_t>(inter_N);
              float* u_dst = g_dst + inter_N;
              if (r0 < inter_N) { g_dst[r0] = g1; u_dst[r0] = u1; }
              if (r8 < inter_N) { g_dst[r8] = g3; u_dst[r8] = u3; }
            }
          } else {
            const float xs0 = s_xs2[tok0];
            const float xs1 = s_xs2[tok1];
            const float h0_r0 = (tok0 < rem && r0 < inter_N)
                ? glimmer_tc::detail::silu_mul_f32(g0 * (ws_g0 * xs0), u0 * (ws_u0 * xs0)) : 0.0f;
            const float h0_r8 = (tok0 < rem && r8 < inter_N)
                ? glimmer_tc::detail::silu_mul_f32(g2 * (ws_g8 * xs0), u2 * (ws_u8 * xs0)) : 0.0f;
            const float h1_r0 = (tok1 < rem && r0 < inter_N)
                ? glimmer_tc::detail::silu_mul_f32(g1 * (ws_g0 * xs1), u1 * (ws_u0 * xs1)) : 0.0f;
            const float h1_r8 = (tok1 < rem && r8 < inter_N)
                ? glimmer_tc::detail::silu_mul_f32(g3 * (ws_g8 * xs1), u3 * (ws_u8 * xs1)) : 0.0f;

            if (h_bf16_out != nullptr) {
              if (tok0 < rem) {
                if (r0 < inter_N) h_bf16_out[static_cast<size_t>(tok0) * inter_N + r0] = __float2bfloat16_rn(h0_r0);
                if (r8 < inter_N) h_bf16_out[static_cast<size_t>(tok0) * inter_N + r8] = __float2bfloat16_rn(h0_r8);
              }
              if (tok1 < rem) {
                if (r0 < inter_N) h_bf16_out[static_cast<size_t>(tok1) * inter_N + r0] = __float2bfloat16_rn(h1_r0);
                if (r8 < inter_N) h_bf16_out[static_cast<size_t>(tok1) * inter_N + r8] = __float2bfloat16_rn(h1_r8);
              }
            }
            if (emit_nv) {
              glimmer_tc::detail::warp_quant16_rows_to_nvfp4(
                  h0_r0, h0_r8, inv_dn, grp, (tok0 < rem), true,
                  h_nv_out.q + static_cast<size_t>(min(tok0, M - 1)) * h_q_stride,
                  h_nv_out.sc + static_cast<size_t>(min(tok0, M - 1)) * h_s_stride, rg);
              glimmer_tc::detail::warp_quant16_rows_to_nvfp4(
                  h1_r0, h1_r8, inv_dn, grp, (tok1 < rem), true,
                  h_nv_out.q + static_cast<size_t>(min(tok1, M - 1)) * h_q_stride,
                  h_nv_out.sc + static_cast<size_t>(min(tok1, M - 1)) * h_s_stride, rg);
            }
          }
        }
      }
      ptx::bar_sync_named<1, 128>();
    }
  }
  __syncthreads();
  if constexpr (USE_PDL) ptx::pdl_launch_dependents();
}

// Canonical 2-way K-split reducer for GateUp+SwiGLU -> inline NVFP4/BF16 (M=1..16)
template <bool USE_PDL>
__global__ __launch_bounds__(128, 4)
void k_varC_gate_up_ksplit_reduce(
    const float* __restrict__ ksplit_partials,
    int32_t inter_N, int32_t M,
    glimmer_tc::SegmentScale2Desc seg_s2,
    const float* __restrict__ x_s2,
    float down_input_scale,
    glimmer_tc::Nvfp4ActMatrix h_nv_out,
    __nv_bfloat16* __restrict__ h_bf16_out) {
  const int wid  = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const int n_inter_tiles = (inter_N + 15) >> 4;
  const int rg = static_cast<int>(blockIdx.x) * 4 + wid;
  const int m  = static_cast<int>(blockIdx.y);
  if constexpr (USE_PDL) ptx::pdl_wait();
  if (m < M && rg < n_inter_tiles) {
    const float xs = __ldg(x_s2 + m);
    const float inv_dn = (down_input_scale > 0.0f) ? (1.0f / down_input_scale) : 0.0f;
    const bool emit_nv = (h_nv_out.q != nullptr && down_input_scale > 0.0f);
    const size_t sp_stride = static_cast<size_t>(M) * 2ull * static_cast<size_t>(inter_N);
    const size_t m_off     = static_cast<size_t>(m) * 2ull * static_cast<size_t>(inter_N);
    const float* g_s0 = ksplit_partials + m_off;
    const float* u_s0 = g_s0 + inter_N;
    const float* g_s1 = g_s0 + sp_stride;
    const float* u_s1 = u_s0 + sp_stride;
    const int r0 = rg * 16 + grp;
    const int r8 = r0 + 8;
    const float g0 = (r0 < inter_N) ? __fadd_rn(g_s0[r0], g_s1[r0]) : 0.0f;
    const float g8 = (r8 < inter_N) ? __fadd_rn(g_s0[r8], g_s1[r8]) : 0.0f;
    const float u0 = (r0 < inter_N) ? __fadd_rn(u_s0[r0], u_s1[r0]) : 0.0f;
    const float u8 = (r8 < inter_N) ? __fadd_rn(u_s0[r8], u_s1[r8]) : 0.0f;
    const float ws_g0 = (r0 < inter_N) ? (seg_s2.get(r0) * xs) : 0.0f;
    const float ws_g8 = (r8 < inter_N) ? (seg_s2.get(r8) * xs) : 0.0f;
    const float ws_u0 = (r0 < inter_N) ? (seg_s2.get(inter_N + r0) * xs) : 0.0f;
    const float ws_u8 = (r8 < inter_N) ? (seg_s2.get(inter_N + r8) * xs) : 0.0f;
    const float h_r0 = (r0 < inter_N) ? glimmer_tc::detail::silu_mul_f32(g0 * ws_g0, u0 * ws_u0) : 0.0f;
    const float h_r8 = (r8 < inter_N) ? glimmer_tc::detail::silu_mul_f32(g8 * ws_g8, u8 * ws_u8) : 0.0f;
    if (h_bf16_out != nullptr && t4 == 0) {
      if (r0 < inter_N) h_bf16_out[static_cast<size_t>(m) * inter_N + r0] = __float2bfloat16_rn(h_r0);
      if (r8 < inter_N) h_bf16_out[static_cast<size_t>(m) * inter_N + r8] = __float2bfloat16_rn(h_r8);
    }
    if (emit_nv) {
      glimmer_tc::detail::warp_quant16_rows_to_nvfp4(
          h_r0, h_r8, inv_dn, grp, (t4 == 0), true,
          h_nv_out.q + static_cast<size_t>(m) * (h_nv_out.K_pad >> 1),
          h_nv_out.sc + static_cast<size_t>(m) * (h_nv_out.K_pad >> 4),
          rg);
    }
    if (rg == 0 && lane == 0 && h_nv_out.s2 != nullptr && down_input_scale > 0.0f) {
      h_nv_out.s2[m] = down_input_scale;
    }
  }
  if constexpr (USE_PDL) ptx::pdl_launch_dependents();
}

// =============================================================================
// TMA 1D + SWIZZLE_128B 2D W4A16 Kernels (QKVGate, O-Proj, AND LM-Head 202K!)
//   - Zero bank conflicts via hardware CU_TENSOR_MAP_SWIZZLE_128B!
//   - Zero wave tail (1 rg per persistent CTA, 416/48 = 8.67, 544/48 = 11.33)!
//   - Zero global loads in consumer warps!
// =============================================================================

template <int NT>
__device__ __forceinline__ void w4a16_mma_k32_sw128(
    float (&acc)[NT][4],
    uint32_t q_r0, uint32_t q_r8,
    uint8_t sc_r0_0, uint8_t sc_r8_0,
    uint8_t sc_r0_1, uint8_t sc_r8_1,
    const uint8_t* __restrict__ s_box64,  // [16, 128B] SWIZZLE_128B box for 64 __half
    int k32_half, int lane, int grp, int t4) {
  const int base = lane & ~3;
  const int sh   = t4 << 3;
  // First k16 (atoms k32_half*4 + 0, + 1)
  {
    const uint32_t w0_lo = __shfl_sync(0xFFFFFFFFu, q_r0, base + 0);
    const uint32_t w0_hi = __shfl_sync(0xFFFFFFFFu, q_r0, base + 1);
    const uint32_t w8_lo = __shfl_sync(0xFFFFFFFFu, q_r8, base + 0);
    const uint32_t w8_hi = __shfl_sync(0xFFFFFFFFu, q_r8, base + 1);
    const __half2 sc08 = glimmer_tc::detail::fp8x2_e4m3_to_h2(
        static_cast<uint16_t>(sc_r0_0) | (static_cast<uint16_t>(sc_r8_0) << 8));
    const __half2 sc0_h2 = __low2half2(sc08);
    const __half2 sc8_h2 = __high2half2(sc08);
    const uint32_t a0 = glimmer_tc::detail::fp4x2_scaled_to_f16x2_bits(static_cast<uint8_t>(w0_lo >> sh), sc0_h2);
    const uint32_t a1 = glimmer_tc::detail::fp4x2_scaled_to_f16x2_bits(static_cast<uint8_t>(w8_lo >> sh), sc8_h2);
    const uint32_t a2 = glimmer_tc::detail::fp4x2_scaled_to_f16x2_bits(static_cast<uint8_t>(w0_hi >> sh), sc0_h2);
    const uint32_t a3 = glimmer_tc::detail::fp4x2_scaled_to_f16x2_bits(static_cast<uint8_t>(w8_hi >> sh), sc8_h2);
    const int c0 = ((k32_half << 2) + 0) ^ grp;
    const int c1 = ((k32_half << 2) + 1) ^ grp;
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int tok = (t << 3) + grp;
      const uint8_t* rp = s_box64 + tok * 128;
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(rp + (c0 << 4) + (t4 << 2));
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(rp + (c1 << 4) + (t4 << 2));
      glimmer_tc::detail::mma_m16n8k16_f16(acc[t][0], acc[t][1], acc[t][2], acc[t][3], a0, a1, a2, a3, b0, b1);
    }
  }
  // Second k16 (atoms k32_half*4 + 2, + 3)
  {
    const uint32_t w0_lo = __shfl_sync(0xFFFFFFFFu, q_r0, base + 2);
    const uint32_t w0_hi = __shfl_sync(0xFFFFFFFFu, q_r0, base + 3);
    const uint32_t w8_lo = __shfl_sync(0xFFFFFFFFu, q_r8, base + 2);
    const uint32_t w8_hi = __shfl_sync(0xFFFFFFFFu, q_r8, base + 3);
    const __half2 sc08 = glimmer_tc::detail::fp8x2_e4m3_to_h2(
        static_cast<uint16_t>(sc_r0_1) | (static_cast<uint16_t>(sc_r8_1) << 8));
    const __half2 sc0_h2 = __low2half2(sc08);
    const __half2 sc8_h2 = __high2half2(sc08);
    const uint32_t a0 = glimmer_tc::detail::fp4x2_scaled_to_f16x2_bits(static_cast<uint8_t>(w0_lo >> sh), sc0_h2);
    const uint32_t a1 = glimmer_tc::detail::fp4x2_scaled_to_f16x2_bits(static_cast<uint8_t>(w8_lo >> sh), sc8_h2);
    const uint32_t a2 = glimmer_tc::detail::fp4x2_scaled_to_f16x2_bits(static_cast<uint8_t>(w0_hi >> sh), sc0_h2);
    const uint32_t a3 = glimmer_tc::detail::fp4x2_scaled_to_f16x2_bits(static_cast<uint8_t>(w8_hi >> sh), sc8_h2);
    const int c0 = ((k32_half << 2) + 2) ^ grp;
    const int c1 = ((k32_half << 2) + 3) ^ grp;
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int tok = (t << 3) + grp;
      const uint8_t* rp = s_box64 + tok * 128;
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(rp + (c0 << 4) + (t4 << 2));
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(rp + (c1 << 4) + (t4 << 2));
      glimmer_tc::detail::mma_m16n8k16_f16(acc[t][0], acc[t][1], acc[t][2], acc[t][3], a0, a1, a2, a3, b0, b1);
    }
  }
}

// Exact dynamic SMEM footprint for 2-row-tile (32 rows/CTA) TMA W4A16 kernel:
//   NT=2, STAGES=3: 40,368 B (39.42 KiB) P6 / 40,752 B (39.80 KiB) P8 <= 48 KiB (2 CTAs/SM + FULL PDL!)
//   NT=4, STAGES=2: 46,368 B (45.28 KiB) P6 / 46,624 B (45.53 KiB) P8 <= 48 KiB (2 CTAs/SM + FULL PDL!)
//   NT=8, STAGES=2: 83,744 B (81.78 KiB) P6 / 84,000 B (82.03 KiB) P8 <= 99 KiB opt-in!
template <int NT, int STAGES, bool P6>
static constexpr size_t varB_tma_w4a16_smem_bytes() {
  constexpr int M_TILE   = NT * 8;
  constexpr int S_TILE_B = P6 ? 192 : 256;
  constexpr int Q_STG_B  = 2 * 2048;         // 4096 B (2 row-tiles x k256)
  constexpr int S_STG_B  = 2 * S_TILE_B;     // 384 B (P6) / 512 B (P8)
  constexpr int BOX64_B  = M_TILE * 128;     // 2048/4096/8192 B (SWIZZLE_128B, 1024B-aligned)
  constexpr int XF_STG_B = 4 * BOX64_B;      // 8192/16384/32768 B (K_STAGE=256)
  constexpr size_t off_red = (static_cast<size_t>(STAGES * (XF_STG_B + Q_STG_B + S_STG_B)) + 15ull) & ~15ull;
  return off_red + static_cast<size_t>(2 * NT * 32) * sizeof(float4) +
         static_cast<size_t>(2 * M_TILE + 2 * STAGES) * sizeof(uint64_t);
}

// Unified Warp-Specialized TMA 1D + SWIZZLE_128B 2D W4A16 Kernel (Wave 4-CoreA <= 48 KiB!):
//   - Tiles 2 row-tiles (32 rows) per persistent CTA sharing 1 s_xf (2x fewer TMA-2D L2 ops!)
//   - K_STAGE=256, C_WARPS=4 (2 row-subtiles x 2 k128-halves), STAGES=3 (NT=2) or 2 (NT=4,8)
//   - <= 48 KiB SMEM for M<=32 -> 2 CTAs/SM & 100% FULL PDL co-residency across 48 SMs!
//   - 0-bank-conflict 512B/tile warp transpose in s_red -> 100% coalesced 64B FP32 / 32B BF16 stores!
//   - IS_LM_HEAD == false -> Linear (QKVGate, O-Proj)
//   - IS_LM_HEAD == true  -> LM-Head (Full 202K / 96K / 64K) with lock-free s_cta_best + 48 atomics!
template <int NT, bool P6, bool OUT_BF16, bool IS_LM_HEAD, bool USE_PDL, int STAGES = (NT <= 2 ? 3 : 2)>
__global__ __launch_bounds__(160, NT <= 4 ? 2 : 1)
void k_varB_tma_w4a16_mb(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    const int32_t* __restrict__ row_id_map,
    const __grid_constant__ CUtensorMap tmap_xf16,
    int32_t N, int32_t rg_beg, int32_t rg_end, int32_t n_k128, int32_t n_k256,
    glimmer_tc::SegmentScale2Desc seg_s2, float uniform_s2, uint8_t p6_bo,
    int32_t M, float pre_tanh_scale, float softcap,
    __nv_bfloat16* __restrict__ y_bf16,
    float* __restrict__ y_f32,
    uint64_t* __restrict__ d_argmax_keys,
    float out_scale) {
  constexpr int C_WARPS  = 4;
  constexpr int M_TILE   = NT * 8;
  constexpr int S_TILE_B = P6 ? 192 : 256;
  constexpr int Q_STG_B  = 2 * 2048;         // 4096 B (2 row-tiles x 2 k128 tiles = K_STAGE=256)
  constexpr int S_STG_B  = 2 * S_TILE_B;     // 384 B / 512 B (2 row-tiles x 1 k256 scale tile)
  constexpr int BOX64_B  = M_TILE * 128;     // 2048/4096/8192 B per k64 box (SWIZZLE_128B)
  constexpr int XF_STG_B = 4 * BOX64_B;      // 4 x k64 = K_STAGE=256!

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const int rem  = min(M_TILE, M);
  const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;

  // Put SWIZZLE_128B s_xf_base at offset 0 -> guaranteed 1024B-aligned so HW swizzle matches tok & 7!
  extern __shared__ uint8_t dyn_smem[];
  uint8_t*  s_xf_base  = dyn_smem;
  uint8_t*  s_q_base   = s_xf_base + STAGES * XF_STG_B;
  uint8_t*  s_s_base   = s_q_base  + STAGES * Q_STG_B;
  constexpr size_t off_red = (static_cast<size_t>(STAGES * (XF_STG_B + Q_STG_B + S_STG_B)) + 15ull) & ~15ull;
  float4*   s_red      = reinterpret_cast<float4*>(dyn_smem + off_red);
  uint64_t* s_cta_best = reinterpret_cast<uint64_t*>(s_red + 2 * NT * 32);
  uint64_t* mbar_full  = s_cta_best + 2 * M_TILE;
  uint64_t* mbar_empty = mbar_full + STAGES;

  if constexpr (IS_LM_HEAD) {
    if (tid < 2 * M_TILE) s_cta_best[tid] = 0ull;
  }
  if (tid == 0) {
    ptx::prefetch_tensormap(&tmap_xf16);
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      ptx::mbarrier_init(&mbar_full[s], 1u);
      ptx::mbarrier_init(&mbar_empty[s], static_cast<uint32_t>(C_WARPS));
    }
  }
  __syncthreads();

  if constexpr (USE_PDL) ptx::pdl_wait();

  const int n_rg_pairs = ((rg_end - rg_beg) + 1) >> 1;

  if (wid == C_WARPS) {
    if (lane == 0) {
      int stg = 0;
      uint32_t empty_par = 0u;
      int issued = 0;
      for (int rp = static_cast<int>(blockIdx.x); rp < n_rg_pairs; rp += static_cast<int>(gridDim.x)) {
        const int rg0 = rg_beg + (rp << 1);
        const int rg1 = rg0 + 1;
        const bool has_rg1 = (rg1 < rg_end);
        const size_t q_off0 = static_cast<size_t>(rg0) * n_k128 * 1024ull;
        const size_t s_off0 = static_cast<size_t>(rg0) * n_k256 * S_TILE_B;
        const size_t q_off1 = static_cast<size_t>(rg1) * n_k128 * 1024ull;
        const size_t s_off1 = static_cast<size_t>(rg1) * n_k256 * S_TILE_B;
        for (int ch = 0; ch < n_k256; ++ch) {
          if (issued >= STAGES) {
            ptx::mbarrier_wait_parity(&mbar_empty[stg], (empty_par >> stg) & 1u);
            empty_par ^= (1u << stg);
          }
          const int k128_base = ch << 1;
          const int cnt_k128  = min(2, n_k128 - k128_base);
          const uint32_t qb   = static_cast<uint32_t>(cnt_k128) * 1024u;
          const uint32_t sb   = static_cast<uint32_t>(S_TILE_B);
          const uint32_t tx_b = qb + sb + (has_rg1 ? (qb + sb) : 0u) + XF_STG_B;
          ptx::mbarrier_expect_tx(&mbar_full[stg], tx_b);
          uint8_t* q_dst = s_q_base + stg * Q_STG_B;
          uint8_t* s_dst = s_s_base + stg * S_STG_B;
          ptx::tma1d_ef(q_dst, q_tiles + q_off0 + static_cast<size_t>(k128_base) * 1024ull,
                        qb, &mbar_full[stg]);
          ptx::tma1d_ef(s_dst, s_tiles + s_off0 + static_cast<size_t>(ch) * S_TILE_B,
                        sb, &mbar_full[stg]);
          if (has_rg1) {
            ptx::tma1d_ef(q_dst + 2048, q_tiles + q_off1 + static_cast<size_t>(k128_base) * 1024ull,
                          qb, &mbar_full[stg]);
            ptx::tma1d_ef(s_dst + S_TILE_B, s_tiles + s_off1 + static_cast<size_t>(ch) * S_TILE_B,
                          sb, &mbar_full[stg]);
          }
          uint8_t* xf_dst = s_xf_base + stg * XF_STG_B;
          const int k_elem_base = ch << 8;
          #pragma unroll
          for (int b = 0; b < 4; ++b) {
            ptx::tma2d_normal(xf_dst + b * BOX64_B, &tmap_xf16, k_elem_base + b * 64, 0, &mbar_full[stg]);
          }
          ++issued;
          if (++stg == STAGES) stg = 0;
        }
      }
    }
  } else {
    const int r_sub = wid >> 1;  // 0 -> rg0, 1 -> rg1
    const int k_sub = wid & 1;   // 0 -> first k128, 1 -> second k128
    int stg = 0;
    uint32_t full_par = 0u;
    const float full_lm_scale = uniform_s2 * pre_tanh_scale;

    for (int rp = static_cast<int>(blockIdx.x); rp < n_rg_pairs; rp += static_cast<int>(gridDim.x)) {
      const int my_rg = rg_beg + (rp << 1) + r_sub;
      const bool rg_valid = (my_rg < rg_end);

      float acc[NT][4];
      #pragma unroll
      for (int t = 0; t < NT; ++t) {
        acc[t][0] = 0.0f; acc[t][1] = 0.0f; acc[t][2] = 0.0f; acc[t][3] = 0.0f;
      }

      for (int ch = 0; ch < n_k256; ++ch) {
        ptx::mbarrier_wait_parity(&mbar_full[stg], (full_par >> stg) & 1u);
        full_par ^= (1u << stg);

        const int k128 = (ch << 1) + k_sub;
        if (rg_valid && k128 < n_k128) {
          const uint4* qp = reinterpret_cast<const uint4*>(
              s_q_base + stg * Q_STG_B + r_sub * 2048 + k_sub * 1024);
          const uint4 q0 = qp[lane * 2 + 0], q1 = qp[lane * 2 + 1];
          const uint4 sfa = ptx::unpack_scale_tile_smem<P6>(
              s_s_base + stg * S_STG_B + r_sub * S_TILE_B, lane, bo4);

          const uint32_t s0_r0 = __shfl_sync(0xFFFFFFFFu, k_sub ? sfa.z : sfa.x, grp * 2 + 0);
          const uint32_t s0_r8 = __shfl_sync(0xFFFFFFFFu, k_sub ? sfa.z : sfa.x, grp * 2 + 1);
          const uint32_t s1_r0 = __shfl_sync(0xFFFFFFFFu, k_sub ? sfa.w : sfa.y, grp * 2 + 0);
          const uint32_t s1_r8 = __shfl_sync(0xFFFFFFFFu, k_sub ? sfa.w : sfa.y, grp * 2 + 1);

          const uint8_t* box0 = s_xf_base + stg * XF_STG_B + (k_sub * 2 + 0) * BOX64_B;
          const uint8_t* box1 = s_xf_base + stg * XF_STG_B + (k_sub * 2 + 1) * BOX64_B;

          w4a16_mma_k32_sw128<NT>(acc, q0.x, q0.y,
              static_cast<uint8_t>(s0_r0),       static_cast<uint8_t>(s0_r8),
              static_cast<uint8_t>(s0_r0 >> 8),  static_cast<uint8_t>(s0_r8 >> 8),
              box0, 0, lane, grp, t4);
          w4a16_mma_k32_sw128<NT>(acc, q0.z, q0.w,
              static_cast<uint8_t>(s0_r0 >> 16), static_cast<uint8_t>(s0_r8 >> 16),
              static_cast<uint8_t>(s0_r0 >> 24), static_cast<uint8_t>(s0_r8 >> 24),
              box0, 1, lane, grp, t4);
          w4a16_mma_k32_sw128<NT>(acc, q1.x, q1.y,
              static_cast<uint8_t>(s1_r0),       static_cast<uint8_t>(s1_r8),
              static_cast<uint8_t>(s1_r0 >> 8),  static_cast<uint8_t>(s1_r8 >> 8),
              box1, 0, lane, grp, t4);
          w4a16_mma_k32_sw128<NT>(acc, q1.z, q1.w,
              static_cast<uint8_t>(s1_r0 >> 16), static_cast<uint8_t>(s1_r8 >> 16),
              static_cast<uint8_t>(s1_r0 >> 24), static_cast<uint8_t>(s1_r8 >> 24),
              box1, 1, lane, grp, t4);
        }
        __syncwarp();
        if (lane == 0) ptx::mbarrier_arrive(&mbar_empty[stg]);
        if (++stg == STAGES) stg = 0;
      }

      if (k_sub == 1 && rg_valid) {
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
          s_red[(r_sub * NT + t) * 32 + lane] =
              make_float4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
        }
      }
      ptx::bar_sync_named<1, 128>();

      if (k_sub == 0 && rg_valid) {
        const int r0 = my_rg * 16 + grp;
        const int r8 = r0 + 8;
        // Private NT * 512B warp transpose buffer (0 bank conflicts!) inside s_red[r_sub * NT * 32]
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
          const float4 p = s_red[(r_sub * NT + t) * 32 + lane];
          acc[t][0] += p.x;
          acc[t][1] += p.y;
          acc[t][2] += p.z;
          acc[t][3] += p.w;
        }
        __syncwarp();
        float* s_tr_base = reinterpret_cast<float*>(s_red + r_sub * NT * 32);

        if constexpr (!IS_LM_HEAD) {
          const float ws0 = (r0 < N) ? (seg_s2.get(r0) * out_scale) : 0.0f;
          const float ws8 = (r8 < N) ? (seg_s2.get(r8) * out_scale) : 0.0f;
          #pragma unroll
          for (int t = 0; t < NT; ++t) {
            float* s_tr = s_tr_base + t * 128;
            const int row_base = t4 << 5;
            const int xor_m    = t4 << 3;
            s_tr[row_base + (( 0 | grp)       ^ xor_m)] = acc[t][0] * ws0;
            s_tr[row_base + ((16 | grp)       ^ xor_m)] = acc[t][1] * ws0;
            s_tr[row_base + (( 0 | (grp + 8)) ^ xor_m)] = acc[t][2] * ws8;
            s_tr[row_base + ((16 | (grp + 8)) ^ xor_m)] = acc[t][3] * ws8;
          }
          __syncwarp();
          const int o     = lane >> 4;
          const int r_loc = lane & 15;
          const int col   = my_rg * 16 + r_loc;
          if (col < N) {
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
              const float* s_tr = s_tr_base + t * 128;
              #pragma unroll
              for (int p = 0; p < 4; ++p) {
                const int tok = (t << 3) + (p << 1) + o;
                if (tok < rem) {
                  const float v = s_tr[(p << 5) + (lane ^ (p << 3))];
                  const size_t idx = static_cast<size_t>(tok) * N + col;
                  if constexpr (OUT_BF16) {
                    if (y_bf16) y_bf16[idx] = __float2bfloat16_rn(v);
                  }
                  if (y_f32) y_f32[idx] = v;
                }
              }
            }
          }
        } else {
          const uint32_t gid0 = (r0 < N) ? static_cast<uint32_t>(row_id_map ? __ldg(row_id_map + r0) : r0) : 0u;
          const uint32_t gid8 = (r8 < N) ? static_cast<uint32_t>(row_id_map ? __ldg(row_id_map + r8) : r8) : 0u;
          const bool write_logits = (y_f32 != nullptr);
          uint64_t* my_best = s_cta_best + r_sub * M_TILE;

          #pragma unroll
          for (int t = 0; t < NT; ++t) {
            const float l0 = glimmer_tc::detail::apply_softcap(acc[t][0] * full_lm_scale, softcap);
            const float l1 = glimmer_tc::detail::apply_softcap(acc[t][1] * full_lm_scale, softcap);
            const float l2 = glimmer_tc::detail::apply_softcap(acc[t][2] * full_lm_scale, softcap);
            const float l3 = glimmer_tc::detail::apply_softcap(acc[t][3] * full_lm_scale, softcap);

            if (write_logits) {
              float* s_tr = s_tr_base + t * 128;
              const int row_base = t4 << 5;
              const int xor_m    = t4 << 3;
              s_tr[row_base + (( 0 | grp)       ^ xor_m)] = l0;
              s_tr[row_base + ((16 | grp)       ^ xor_m)] = l1;
              s_tr[row_base + (( 0 | (grp + 8)) ^ xor_m)] = l2;
              s_tr[row_base + ((16 | (grp + 8)) ^ xor_m)] = l3;
            }
            if (d_argmax_keys != nullptr) {
              const int tok0 = (t << 3) + (t4 << 1);
              const int tok1 = tok0 + 1;
              uint64_t k0_best = 0ull, k1_best = 0ull;
              if (r0 < N) {
                if (tok0 < rem) k0_best = glimmer_tc::detail::mk_argmax_key(l0, gid0);
                if (tok1 < rem) k1_best = glimmer_tc::detail::mk_argmax_key(l1, gid0);
              }
              if (r8 < N) {
                if (tok0 < rem) {
                  const uint64_t k = glimmer_tc::detail::mk_argmax_key(l2, gid8);
                  if (k > k0_best) k0_best = k;
                }
                if (tok1 < rem) {
                  const uint64_t k = glimmer_tc::detail::mk_argmax_key(l3, gid8);
                  if (k > k1_best) k1_best = k;
                }
              }
              #pragma unroll
              for (int off = 4; off <= 16; off <<= 1) {
                const uint64_t o0 = __shfl_xor_sync(0xFFFFFFFFu, k0_best, off);
                const uint64_t o1 = __shfl_xor_sync(0xFFFFFFFFu, k1_best, off);
                if (o0 > k0_best) k0_best = o0;
                if (o1 > k1_best) k1_best = o1;
              }
              if (grp == 0) {
                if (tok0 < rem && k0_best > my_best[tok0]) my_best[tok0] = k0_best;
                if (tok1 < rem && k1_best > my_best[tok1]) my_best[tok1] = k1_best;
              }
            }
          }

          if (write_logits) {
            __syncwarp();
            const int o     = lane >> 4;
            const int r_loc = lane & 15;
            const int col   = my_rg * 16 + r_loc;
            if (col < N) {
              #pragma unroll
              for (int t = 0; t < NT; ++t) {
                const float* s_tr = s_tr_base + t * 128;
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                  const int tok = (t << 3) + (p << 1) + o;
                  if (tok < rem) {
                    y_f32[static_cast<size_t>(tok) * N + col] = s_tr[(p << 5) + (lane ^ (p << 3))];
                  }
                }
              }
            }
          }
        }
      }
      ptx::bar_sync_named<1, 128>();
    }
  }

  __syncthreads();
  if constexpr (IS_LM_HEAD) {
    if (d_argmax_keys != nullptr && tid < rem) {
      const uint64_t b0 = s_cta_best[tid];
      const uint64_t b1 = s_cta_best[M_TILE + tid];
      const uint64_t best = (b1 > b0) ? b1 : b0;
      if (best > 0ull) {
        atomicMax(reinterpret_cast<unsigned long long*>(d_argmax_keys + tid),
                  static_cast<unsigned long long>(best));
      }
    }
  }
  if constexpr (USE_PDL) ptx::pdl_launch_dependents();
}

// Warp-Specialized 3-Stage TMA 1D W4A16 M=1 Kernel (for QKVGate, O-Proj, AND LM-Head 202K!)
// Full K<=8192 BF16 loaded ONCE into SMEM (13.3 KB), 0 K-loop barriers, 48 global atomicMaxes!
template <bool P6, bool OUT_BF16, bool IS_LM_HEAD, bool USE_PDL>
__global__ __launch_bounds__(160, 2)
void k_varB_tma_w4a16_m1(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    const int32_t* __restrict__ row_id_map,
    int32_t N, int32_t rg_beg, int32_t rg_end, int32_t K, int32_t n_k128, int32_t n_k256,
    glimmer_tc::SegmentScale2Desc seg_s2, float uniform_s2, uint8_t p6_bo,
    const __nv_bfloat16* __restrict__ x_bf16,
    float pre_tanh_scale, float softcap,
    __nv_bfloat16* __restrict__ y_bf16,
    float* __restrict__ y_f32,
    uint64_t* __restrict__ d_argmax_keys,
    float out_scale) {
  constexpr int C_WARPS  = 4;
  constexpr int STAGES   = 3;
  constexpr int S_TILE_B = P6 ? 192 : 256;
  constexpr int Q_STG_B  = C_WARPS * 2048;      // 8192 B (4 k256 tiles!)
  constexpr int S_STG_B  = C_WARPS * S_TILE_B;  // 768 B / 1024 B

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const int b16_hi = t4 >> 1;
  const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;

  __shared__ alignas(128) uint8_t s_q[STAGES][Q_STG_B];
  __shared__ alignas(128) uint8_t s_s[STAGES][S_STG_B];
  __shared__ alignas(16)  __nv_bfloat16 s_x[8192];
  __shared__ alignas(16)  float s_red[C_WARPS][16];
  __shared__ alignas(8)   uint64_t mbar_full[STAGES];
  __shared__ alignas(8)   uint64_t mbar_empty[STAGES];

  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      ptx::mbarrier_init(&mbar_full[s], 1u);
      ptx::mbarrier_init(&mbar_empty[s], static_cast<uint32_t>(C_WARPS));
    }
    ptx::fence_proxy_async_shared_cta();
  }
  __syncthreads();

  if constexpr (USE_PDL) ptx::pdl_wait();

  const int K8 = K >> 3;
  for (int i = tid; i < K8; i += 160) {
    reinterpret_cast<uint4*>(s_x)[i] = __ldg(reinterpret_cast<const uint4*>(x_bf16) + i);
  }
  __syncthreads();

  const int n_chunks = (n_k256 + C_WARPS - 1) / C_WARPS;

  if (wid == C_WARPS) {
    if (lane == 0) {
      int stg = 0;
      uint32_t empty_par = 0u;
      int issued = 0;
      for (int rg = rg_beg + static_cast<int>(blockIdx.x); rg < rg_end; rg += static_cast<int>(gridDim.x)) {
        const size_t q_off = static_cast<size_t>(rg) * n_k128 * 1024ull;
        const size_t s_off = static_cast<size_t>(rg) * n_k256 * S_TILE_B;
        for (int ch = 0; ch < n_chunks; ++ch) {
          if (issued >= STAGES) {
            ptx::mbarrier_wait_parity(&mbar_empty[stg], (empty_par >> stg) & 1u);
            empty_par ^= (1u << stg);
          }
          const int k256_base = ch * C_WARPS;
          const int k128_base = k256_base << 1;
          const int cnt_k256  = min(C_WARPS, n_k256 - k256_base);
          const int cnt_k128  = min(C_WARPS * 2, n_k128 - k128_base);
          const uint32_t qb   = static_cast<uint32_t>(cnt_k128) * 1024u;
          const uint32_t sb   = static_cast<uint32_t>(cnt_k256) * S_TILE_B;
          ptx::mbarrier_expect_tx(&mbar_full[stg], qb + sb);
          ptx::tma1d_ef(s_q[stg], q_tiles + q_off + static_cast<size_t>(k128_base) * 1024ull, qb, &mbar_full[stg]);
          ptx::tma1d_ef(s_s[stg], s_tiles + s_off + static_cast<size_t>(k256_base) * S_TILE_B, sb, &mbar_full[stg]);
          ++issued;
          if (++stg == STAGES) stg = 0;
        }
      }
    }
  } else {
    int stg = 0;
    uint32_t full_par = 0u;
    const float full_lm_scale = uniform_s2 * pre_tanh_scale;
    uint64_t cta_best = 0ull;

    for (int rg = rg_beg + static_cast<int>(blockIdx.x); rg < rg_end; rg += static_cast<int>(gridDim.x)) {
      float acc0 = 0.0f, acc8 = 0.0f;
      for (int ch = 0; ch < n_chunks; ++ch) {
        ptx::mbarrier_wait_parity(&mbar_full[stg], (full_par >> stg) & 1u);
        full_par ^= (1u << stg);

        const int k256 = ch * C_WARPS + wid;
        if (k256 < n_k256) {
          const uint4* qp = reinterpret_cast<const uint4*>(s_q[stg] + wid * 2048);
          const uint4 sfa = ptx::unpack_scale_tile_smem<P6>(s_s[stg] + wid * S_TILE_B, lane, bo4);
          const int sh_lo = b16_hi * 8;
          const int sh_hi = (b16_hi + 2) * 8;

          #pragma unroll
          for (int sub = 0; sub < 2; ++sub) {
            const int k128 = (k256 << 1) + sub;
            if (k128 < n_k128) {
              const uint4 q0 = qp[sub * 64 + lane * 2 + 0];
              const uint4 q1 = qp[sub * 64 + lane * 2 + 1];
              const uint32_t sc_r0_0 = __shfl_sync(0xFFFFFFFFu, sub ? sfa.z : sfa.x, grp * 2 + 0);
              const uint32_t sc_r8_0 = __shfl_sync(0xFFFFFFFFu, sub ? sfa.z : sfa.x, grp * 2 + 1);
              const uint32_t sc_r0_1 = __shfl_sync(0xFFFFFFFFu, sub ? sfa.w : sfa.y, grp * 2 + 0);
              const uint32_t sc_r8_1 = __shfl_sync(0xFFFFFFFFu, sub ? sfa.w : sfa.y, grp * 2 + 1);

              const float s0_a = glimmer_tc::detail::ue4m3_to_f32(static_cast<uint8_t>(sc_r0_0 >> sh_lo));
              const float s8_a = glimmer_tc::detail::ue4m3_to_f32(static_cast<uint8_t>(sc_r8_0 >> sh_lo));
              const float s0_b = glimmer_tc::detail::ue4m3_to_f32(static_cast<uint8_t>(sc_r0_0 >> sh_hi));
              const float s8_b = glimmer_tc::detail::ue4m3_to_f32(static_cast<uint8_t>(sc_r8_0 >> sh_hi));
              const float s0_c = glimmer_tc::detail::ue4m3_to_f32(static_cast<uint8_t>(sc_r0_1 >> sh_lo));
              const float s8_c = glimmer_tc::detail::ue4m3_to_f32(static_cast<uint8_t>(sc_r8_1 >> sh_lo));
              const float s0_d = glimmer_tc::detail::ue4m3_to_f32(static_cast<uint8_t>(sc_r0_1 >> sh_hi));
              const float s8_d = glimmer_tc::detail::ue4m3_to_f32(static_cast<uint8_t>(sc_r8_1 >> sh_hi));

              const int k_loc = k128 * 128 + (t4 << 3);
              float2 xv[4];
              glimmer_tc::detail::load8_bf16_f2(&s_x[k_loc +  0], xv);
              acc0 = fmaf(glimmer_tc::detail::dot8_fp4_bf16(q0.x, xv), s0_a, acc0);
              acc8 = fmaf(glimmer_tc::detail::dot8_fp4_bf16(q0.y, xv), s8_a, acc8);
              glimmer_tc::detail::load8_bf16_f2(&s_x[k_loc + 32], xv);
              acc0 = fmaf(glimmer_tc::detail::dot8_fp4_bf16(q0.z, xv), s0_b, acc0);
              acc8 = fmaf(glimmer_tc::detail::dot8_fp4_bf16(q0.w, xv), s8_b, acc8);
              glimmer_tc::detail::load8_bf16_f2(&s_x[k_loc + 64], xv);
              acc0 = fmaf(glimmer_tc::detail::dot8_fp4_bf16(q1.x, xv), s0_c, acc0);
              acc8 = fmaf(glimmer_tc::detail::dot8_fp4_bf16(q1.y, xv), s8_c, acc8);
              glimmer_tc::detail::load8_bf16_f2(&s_x[k_loc + 96], xv);
              acc0 = fmaf(glimmer_tc::detail::dot8_fp4_bf16(q1.z, xv), s0_d, acc0);
              acc8 = fmaf(glimmer_tc::detail::dot8_fp4_bf16(q1.w, xv), s8_d, acc8);
            }
          }
        }
        __syncwarp();
        if (lane == 0) ptx::mbarrier_arrive(&mbar_empty[stg]);
        if (++stg == STAGES) stg = 0;
      }

      acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);
      acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
      acc8 += __shfl_xor_sync(0xFFFFFFFFu, acc8, 1);
      acc8 += __shfl_xor_sync(0xFFFFFFFFu, acc8, 2);
      if (t4 == 0) {
        s_red[wid][grp]     = acc0;
        s_red[wid][grp + 8] = acc8;
      }
      ptx::bar_sync_named<1, 128>();

      if (wid == 0 && lane < 16) {
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < C_WARPS; ++w) sum += s_red[w][lane];
        const int row = rg * 16 + lane;
        if (row < N) {
          if constexpr (!IS_LM_HEAD) {
            const float v = sum * (seg_s2.get(row) * out_scale);
            if constexpr (OUT_BF16) { if (y_bf16) y_bf16[row] = __float2bfloat16_rn(v); }
            if (y_f32) y_f32[row] = v;
          } else {
            const float l = glimmer_tc::detail::apply_softcap(sum * full_lm_scale, softcap);
            if (y_f32) y_f32[row] = l;
            if (d_argmax_keys) {
              const uint32_t gid = static_cast<uint32_t>(row_id_map ? __ldg(row_id_map + row) : row);
              const uint64_t k   = glimmer_tc::detail::mk_argmax_key(l, gid);
              if (k > cta_best) cta_best = k;
            }
          }
        }
      }
      ptx::bar_sync_named<1, 128>();
    }

    if constexpr (IS_LM_HEAD) {
      if (wid == 0 && d_argmax_keys != nullptr) {
        const uint64_t best = glimmer_tc::detail::warp_reduce_max_u64(cta_best);
        if (lane == 0 && best > 0ull) {
          atomicMax(reinterpret_cast<unsigned long long*>(d_argmax_keys),
                    static_cast<unsigned long long>(best));
        }
      }
    }
  }
  __syncthreads();
  if constexpr (USE_PDL) ptx::pdl_launch_dependents();
}

}  // namespace detail

