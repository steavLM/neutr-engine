// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/common/ggml_quant_kernels.cuh.
#pragma once

#ifdef STRATA_GPU
namespace strata {

// Native Blackwell sm_121a Dense NVFP4 MMA Prefill (256 thr = 128x64 CTA, K_TILE=256 -> 128B full L2 cache line!)
__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s_addr), "l"(gmem_ptr));
#else
  *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

template <bool OUT_FP16 = false, bool SWIZZLE_L2 = false, bool P6 = false>
__global__ __launch_bounds__(256, 2)
void k_gemm_nvfp4_mma(
    const uint8_t* __restrict__ w_ptr, int32_t rows, int32_t cols, int32_t row_bytes,
    NVFP4Mat x_nv, int32_t M, float* __restrict__ y, float scale, __half* __restrict__ y_f16 = nullptr,
    float us2 = 0.0f, uint8_t p6_bo = 0u) {
  int bx = blockIdx.x;
  int by = blockIdx.y;
  if constexpr (SWIZZLE_L2) {
    constexpr int GROUP_M = 8;
    const int n_tiles = gridDim.y;
    const int r_tiles = gridDim.x;
    const int linear = by * r_tiles + bx;
    const int grp_sz = GROUP_M * r_tiles;
    const int gid = linear / grp_sz;
    const int rem_in_grp = linear - gid * grp_sz;
    const int m_in_grp = min(GROUP_M, n_tiles - gid * GROUP_M);
    bx = rem_in_grp / m_in_grp;
    by = gid * GROUP_M + (rem_in_grp - bx * m_in_grp);
  }
  const int r_cta = bx * 128;
  const int m0    = by * 64;
  if (m0 >= M || r_cta >= rows) return;
  const int rem = min(64, M - m0);

  alignas(16) __shared__ union {
    uint8_t aq[2][128][128];  // 32,768 B (2-stage cp.async XOR-swizzled 128B full cache lines!)
    float   out[64][128];     // 32,768 B (exact-fit 128B-coalesced store epilogue!)
  } smem;
  alignas(16) __shared__ uint8_t s_as[128][32];   //  4,096 B (32B exact DRAM sector burst every K=512!)
  alignas(16) __shared__ uint8_t s_bq[64][128];   //  8,192 B
  alignas(16) __shared__ uint8_t s_bs[64][16];    //  1,024 B
  __shared__ float s_as2[128];
  __shared__ float s_bs2[64];

  const int tid    = threadIdx.x;
  const int q_rb   = cols >> 1;
  const int s6_rb  = nvfp4_p6_s6_row_bytes(cols);
  const int eff_rb = P6 ? q_rb : row_bytes;
  const int sc_off = nvfp4_scale_off(cols);
  const int s2_off = nvfp4_s2_off(cols);
  const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  if (tid < 128) {
    if (P6 || us2 > 0.0f) {
      s_as2[tid] = us2 * scale;
    } else {
      const int rg = min(r_cta + tid, rows - 1);
      s_as2[tid] = __ldg(reinterpret_cast<const float*>(w_ptr + static_cast<size_t>(rg) * row_bytes + s2_off)) * scale;
    }
  } else if (tid < 192) {
    const int ti = tid - 128;
    s_bs2[ti] = (ti < rem) ? __ldg(x_nv.s2 + (m0 + ti)) : 0.0f;
  }

  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const int wm   = wid >> 1;   // 0..3 (32 rows/warp = 2 M16 tiles)
  const int wn   = wid & 1;    // 0..1 (32 toks/warp = 4 N8 tiles)

  const int nb64      = cols >> 6;
  const int q_stride  = cols >> 1;
  const int sc_stride = cols >> 4;
  const int l_row  = tid >> 3;  // 0..31
  const int l_col  = tid & 7;   // 0..7
  const int sc_row = tid >> 1;  // 0..127 (all 128 rows in 1 pass!)
  const int sc_col = tid & 1;   // 0..1   (2 x uint4 = 32B exact DRAM sector!)
  const int sc_rg  = min(r_cta + sc_row, rows - 1);
  const uint8_t* sc_rp = P6
      ? (w_ptr + static_cast<size_t>(rows) * q_rb + static_cast<size_t>(sc_rg) * s6_rb)
      : (w_ptr + static_cast<size_t>(sc_rg) * row_bytes + sc_off);

  auto prefetch_aq = [&](int stage, int k0) {
    const int n_sub = (k0 + 4 <= nb64) ? 4 : (nb64 - k0);
    if (l_col < (n_sub << 1)) {
      #pragma unroll
      for (int ro = 0; ro < 128; ro += 32) {
        const int r_loc = ro + l_row;
        const uint8_t* rp = w_ptr + static_cast<size_t>(min(r_cta + r_loc, rows - 1)) * eff_rb;
        cp_async_cg_16(&smem.aq[stage][r_loc][(l_col ^ (r_loc & 7)) << 4], rp + (k0 << 5) + (l_col << 4));
      }
    }
    cp_async_commit();
  };

  float acc[2][16];
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    #pragma unroll
    for (int i = 0; i < 16; ++i) acc[mi][i] = 0.0f;
  }

  if (nb64 > 0) prefetch_aq(0, 0);

  for (int k0 = 0; k0 < nb64; k0 += 4) {
    const int stage = (k0 >> 2) & 1;
    const int next  = stage ^ 1;
    const int n_sub = (k0 + 4 <= nb64) ? 4 : (nb64 - k0);
    const bool col_ok = (l_col < (n_sub << 1));
    const bool sc_ok  = (l_col < n_sub);
    if ((k0 & 7) == 0) {
      const int n_sc_u4 = (min(8, nb64 - k0) + 3) >> 2;
      if (sc_col < n_sc_u4) {
        if constexpr (P6) {
          const uint32_t* sp3 = reinterpret_cast<const uint32_t*>(sc_rp + k0 * 3 + sc_col * 12);
          reinterpret_cast<uint4*>(s_as[sc_row])[sc_col ^ ((sc_row >> 2) & 1)] =
              nvfp4_p6_unpack16(__ldg(sp3), __ldg(sp3 + 1), __ldg(sp3 + 2), bo4);
        } else {
          reinterpret_cast<uint4*>(s_as[sc_row])[sc_col ^ ((sc_row >> 2) & 1)] =
              ldg_cs_u4(reinterpret_cast<const uint4*>(sc_rp + (k0 << 2)) + sc_col);
        }
      }
    }
    #pragma unroll
    for (int to = 0; to < 64; to += 32) {
      const int t_loc = to + l_row;
      const bool t_valid = (t_loc < rem);
      const size_t mi = static_cast<size_t>(m0 + t_loc);
      if (col_ok) {
        reinterpret_cast<uint4*>(s_bq[t_loc])[l_col ^ (t_loc & 7)] = t_valid
            ? __ldg(reinterpret_cast<const uint4*>(x_nv.q + mi * q_stride + (k0 << 5)) + l_col)
            : make_uint4(0u, 0u, 0u, 0u);
      }
      if (sc_ok) {
        reinterpret_cast<uint32_t*>(s_bs[t_loc])[l_col ^ (t_loc & 3)] = t_valid
            ? __ldg(reinterpret_cast<const uint32_t*>(x_nv.sc + mi * sc_stride + (k0 << 2)) + l_col)
            : 0u;
      }
    }
    cp_async_wait<0>();
    __syncthreads();
    if (k0 + 4 < nb64) prefetch_aq(next, k0 + 4);

    const int sc_a_base = (((k0 >> 2) & 1) ^ ((grp >> 2) & 1)) << 4;
    for (int s = 0; s < n_sub; ++s) {
      const int sw_c0 = (((s << 1)     ^ grp) << 4) + (t4 << 2);
      const int sw_c1 = ((((s << 1)|1) ^ grp) << 4) + (t4 << 2);
      const int sw_sc = (s ^ (grp & 3)) << 2;
      const int sw_sa = sc_a_base + (s << 2);
      uint32_t fb0[4], fb1[4], fsfb[4];
      #pragma unroll
      for (int t = 0; t < 4; ++t) {
        const int tok_b = wn * 32 + (t << 3) + grp;
        fb0[t]  = *reinterpret_cast<const uint32_t*>(&s_bq[tok_b][sw_c0]);
        fb1[t]  = *reinterpret_cast<const uint32_t*>(&s_bq[tok_b][sw_c1]);
        fsfb[t] = (t4 == 0) ? *reinterpret_cast<const uint32_t*>(&s_bs[tok_b][sw_sc]) : 0u;
      }
      #pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const int ra0 = wm * 32 + mi * 16 + grp;
        const int ra8 = ra0 + 8;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.aq[stage][ra0][sw_c0]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.aq[stage][ra8][sw_c0]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.aq[stage][ra0][sw_c1]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.aq[stage][ra8][sw_c1]);
        uint32_t sfa = 0u;
        if (t4 == 0)      sfa = *reinterpret_cast<const uint32_t*>(&s_as[ra0][sw_sa]);
        else if (t4 == 1) sfa = *reinterpret_cast<const uint32_t*>(&s_as[ra8][sw_sa]);
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
          mma_m16n8k64_nvfp4(acc[mi][4 * t + 0], acc[mi][4 * t + 1], acc[mi][4 * t + 2], acc[mi][4 * t + 3],
                             a0, a1, a2, a3, fb0[t], fb1[t], sfa, fsfb[t]);
        }
      }
    }
    if (k0 + 4 < nb64) __syncthreads();
  }

  __syncthreads();
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const int ra0 = wm * 32 + mi * 16 + grp;
    const int ra8 = ra0 + 8;
    const float ws2_0 = s_as2[ra0];
    const float ws2_8 = s_as2[ra8];
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int tok0 = wn * 32 + (t << 3) + (t4 << 1);
      const int tok1 = tok0 + 1;
      const float xs0 = s_bs2[tok0];
      const float xs1 = s_bs2[tok1];
      smem.out[tok0][ra0] = acc[mi][4 * t + 0] * (ws2_0 * xs0);
      smem.out[tok1][ra0] = acc[mi][4 * t + 1] * (ws2_0 * xs1);
      smem.out[tok0][ra8] = acc[mi][4 * t + 2] * (ws2_8 * xs0);
      smem.out[tok1][ra8] = acc[mi][4 * t + 3] * (ws2_8 * xs1);
    }
  }
  __syncthreads();
  if constexpr (OUT_FP16) {
    const int c2 = tid & 63;
    const int gr2 = r_cta + (c2 << 1);
    if (gr2 + 1 < rows) {
      for (int t = (tid >> 6); t < rem; t += 4) {
        const float v0 = fminf(fmaxf(smem.out[t][c2 << 1], -65000.0f), 65000.0f);
        const float v1 = fminf(fmaxf(smem.out[t][(c2 << 1) + 1], -65000.0f), 65000.0f);
        *reinterpret_cast<__half2*>(&y_f16[static_cast<size_t>(m0 + t) * rows + gr2]) = __floats2half2_rn(v0, v1);
      }
    } else if (gr2 < rows) {
      for (int t = (tid >> 6); t < rem; t += 4) {
        y_f16[static_cast<size_t>(m0 + t) * rows + gr2] = __float2half_rn(fminf(fmaxf(smem.out[t][c2 << 1], -65000.0f), 65000.0f));
      }
    }
  } else {
    const int c_loc = tid & 127;
    const int gr = r_cta + c_loc;
    if (gr < rows) {
      for (int t = (tid >> 7); t < rem; t += 2) {
        y[static_cast<size_t>(m0 + t) * rows + gr] = smem.out[t][c_loc];
      }
    }
  }
}

// V12.3.1 Dual Small-Row NVFP4 MMA: fuses two <=64-row NVFP4 GEMMs (e.g. ssm_beta[48] + ssm_alpha[48])
// into 1 single 128-row CTA, reading x_nv once instead of twice (~4.8x faster than 2 padded launches!).
template <bool P6 = false>
__global__ __launch_bounds__(256, 2)
void k_gemm_dual64_nvfp4_mma(
    const uint8_t* __restrict__ w0_ptr, int32_t rows0, int32_t rb0, float* __restrict__ y0,
    const uint8_t* __restrict__ w1_ptr, int32_t rows1, int32_t rb1, float* __restrict__ y1,
    int32_t cols, NVFP4Mat x_nv, int32_t M, float scale,
    uint8_t p6_act0 = 0u, uint8_t p6_bo0 = 0u, float us2_0 = 0.0f,
    uint8_t p6_act1 = 0u, uint8_t p6_bo1 = 0u, float us2_1 = 0.0f) {
  const int m0 = blockIdx.x * 64;
  if (m0 >= M) return;
  const int rem = min(64, M - m0);

  alignas(16) __shared__ union {
    uint8_t aq[2][128][128];
    float   out[64][128];
  } smem;
  alignas(16) __shared__ uint8_t s_as[128][32];
  alignas(16) __shared__ uint8_t s_bq[64][128];
  alignas(16) __shared__ uint8_t s_bs[64][16];
  __shared__ float s_as2[128];
  __shared__ float s_bs2[64];

  const int tid    = threadIdx.x;
  const int q_rb   = cols >> 1;
  const int s6_rb  = nvfp4_p6_s6_row_bytes(cols);
  const bool p6_0  = P6 && (p6_act0 != 0u);
  const bool p6_1  = P6 && (p6_act1 != 0u);
  const int eff_rb0 = p6_0 ? q_rb : rb0;
  const int eff_rb1 = p6_1 ? q_rb : rb1;
  const int sc_off = nvfp4_scale_off(cols);
  const int s2_off = nvfp4_s2_off(cols);
  if (tid < 64) {
    if (p6_0 || us2_0 > 0.0f) {
      s_as2[tid] = us2_0 * scale;
    } else {
      const int rg = min(tid, rows0 - 1);
      s_as2[tid] = __ldg(reinterpret_cast<const float*>(w0_ptr + static_cast<size_t>(rg) * rb0 + s2_off)) * scale;
    }
  } else if (tid < 128) {
    if (p6_1 || us2_1 > 0.0f) {
      s_as2[tid] = us2_1 * scale;
    } else {
      const int rg = min(tid - 64, rows1 - 1);
      s_as2[tid] = __ldg(reinterpret_cast<const float*>(w1_ptr + static_cast<size_t>(rg) * rb1 + s2_off)) * scale;
    }
  } else if (tid < 192) {
    const int ti = tid - 128;
    s_bs2[ti] = (ti < rem) ? __ldg(x_nv.s2 + (m0 + ti)) : 0.0f;
  }

  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const int wm   = wid >> 1;
  const int wn   = wid & 1;

  const int nb64      = cols >> 6;
  const int q_stride  = cols >> 1;
  const int sc_stride = cols >> 4;
  const int l_row  = tid >> 3;
  const int l_col  = tid & 7;
  const int sc_row = tid >> 1;
  const int sc_col = tid & 1;
  const bool sc_is1 = (sc_row >= 64);
  const bool sc_p6  = sc_is1 ? p6_1 : p6_0;
  const uint32_t sc_bo4 = sc_p6 ? (static_cast<uint32_t>(sc_is1 ? p6_bo1 : p6_bo0) * 0x01010101u) : 0u;
  const int sc_rg = sc_is1 ? min(sc_row - 64, rows1 - 1) : min(sc_row, rows0 - 1);
  const uint8_t* sc_rp = sc_is1
      ? (sc_p6 ? (w1_ptr + static_cast<size_t>(rows1) * q_rb + static_cast<size_t>(sc_rg) * s6_rb)
               : (w1_ptr + static_cast<size_t>(sc_rg) * rb1 + sc_off))
      : (sc_p6 ? (w0_ptr + static_cast<size_t>(rows0) * q_rb + static_cast<size_t>(sc_rg) * s6_rb)
               : (w0_ptr + static_cast<size_t>(sc_rg) * rb0 + sc_off));

  auto prefetch_aq = [&](int stage, int k0) {
    const int n_sub = (k0 + 4 <= nb64) ? 4 : (nb64 - k0);
    if (l_col < (n_sub << 1)) {
      #pragma unroll
      for (int ro = 0; ro < 64; ro += 32) {
        const int r_loc = ro + l_row;
        const uint8_t* rp = w0_ptr + static_cast<size_t>(min(r_loc, rows0 - 1)) * eff_rb0;
        cp_async_cg_16(&smem.aq[stage][r_loc][(l_col ^ (r_loc & 7)) << 4], rp + (k0 << 5) + (l_col << 4));
      }
      #pragma unroll
      for (int ro = 64; ro < 128; ro += 32) {
        const int r_loc = ro + l_row;
        const uint8_t* rp = w1_ptr + static_cast<size_t>(min(r_loc - 64, rows1 - 1)) * eff_rb1;
        cp_async_cg_16(&smem.aq[stage][r_loc][(l_col ^ (r_loc & 7)) << 4], rp + (k0 << 5) + (l_col << 4));
      }
    }
    cp_async_commit();
  };

  float acc[2][16];
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    #pragma unroll
    for (int i = 0; i < 16; ++i) acc[mi][i] = 0.0f;
  }

  if (nb64 > 0) prefetch_aq(0, 0);

  for (int k0 = 0; k0 < nb64; k0 += 4) {
    const int stage = (k0 >> 2) & 1;
    const int next  = stage ^ 1;
    const int n_sub = (k0 + 4 <= nb64) ? 4 : (nb64 - k0);
    const bool col_ok = (l_col < (n_sub << 1));
    const bool sc_ok  = (l_col < n_sub);
    if ((k0 & 7) == 0) {
      const int n_sc_u4 = (min(8, nb64 - k0) + 3) >> 2;
      if (sc_col < n_sc_u4) {
        if (sc_p6) {
          const uint32_t* sp3 = reinterpret_cast<const uint32_t*>(sc_rp + k0 * 3 + sc_col * 12);
          reinterpret_cast<uint4*>(s_as[sc_row])[sc_col ^ ((sc_row >> 2) & 1)] =
              nvfp4_p6_unpack16(__ldg(sp3), __ldg(sp3 + 1), __ldg(sp3 + 2), sc_bo4);
        } else {
          reinterpret_cast<uint4*>(s_as[sc_row])[sc_col ^ ((sc_row >> 2) & 1)] =
              __ldg(reinterpret_cast<const uint4*>(sc_rp + (k0 << 2)) + sc_col);
        }
      }
    }
    #pragma unroll
    for (int to = 0; to < 64; to += 32) {
      const int t_loc = to + l_row;
      const bool t_valid = (t_loc < rem);
      const size_t mi = static_cast<size_t>(m0 + t_loc);
      if (col_ok) {
        reinterpret_cast<uint4*>(s_bq[t_loc])[l_col ^ (t_loc & 7)] = t_valid
            ? __ldg(reinterpret_cast<const uint4*>(x_nv.q + mi * q_stride + (k0 << 5)) + l_col)
            : make_uint4(0u, 0u, 0u, 0u);
      }
      if (sc_ok) {
        reinterpret_cast<uint32_t*>(s_bs[t_loc])[l_col ^ (t_loc & 3)] = t_valid
            ? __ldg(reinterpret_cast<const uint32_t*>(x_nv.sc + mi * sc_stride + (k0 << 2)) + l_col)
            : 0u;
      }
    }
    cp_async_wait<0>();
    __syncthreads();
    if (k0 + 4 < nb64) prefetch_aq(next, k0 + 4);

    const int sc_a_base = (((k0 >> 2) & 1) ^ ((grp >> 2) & 1)) << 4;
    for (int s = 0; s < n_sub; ++s) {
      const int sw_c0 = (((s << 1)     ^ grp) << 4) + (t4 << 2);
      const int sw_c1 = ((((s << 1)|1) ^ grp) << 4) + (t4 << 2);
      const int sw_sc = (s ^ (grp & 3)) << 2;
      const int sw_sa = sc_a_base + (s << 2);
      uint32_t fb0[4], fb1[4], fsfb[4];
      #pragma unroll
      for (int t = 0; t < 4; ++t) {
        const int tok_b = wn * 32 + (t << 3) + grp;
        fb0[t]  = *reinterpret_cast<const uint32_t*>(&s_bq[tok_b][sw_c0]);
        fb1[t]  = *reinterpret_cast<const uint32_t*>(&s_bq[tok_b][sw_c1]);
        fsfb[t] = (t4 == 0) ? *reinterpret_cast<const uint32_t*>(&s_bs[tok_b][sw_sc]) : 0u;
      }
      #pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const int ra0 = wm * 32 + mi * 16 + grp;
        const int ra8 = ra0 + 8;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.aq[stage][ra0][sw_c0]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.aq[stage][ra8][sw_c0]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.aq[stage][ra0][sw_c1]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.aq[stage][ra8][sw_c1]);
        uint32_t sfa = 0u;
        if (t4 == 0)      sfa = *reinterpret_cast<const uint32_t*>(&s_as[ra0][sw_sa]);
        else if (t4 == 1) sfa = *reinterpret_cast<const uint32_t*>(&s_as[ra8][sw_sa]);
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
          mma_m16n8k64_nvfp4(acc[mi][4 * t + 0], acc[mi][4 * t + 1], acc[mi][4 * t + 2], acc[mi][4 * t + 3],
                             a0, a1, a2, a3, fb0[t], fb1[t], sfa, fsfb[t]);
        }
      }
    }
    if (k0 + 4 < nb64) __syncthreads();
  }

  __syncthreads();
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const int ra0 = wm * 32 + mi * 16 + grp;
    const int ra8 = ra0 + 8;
    const float ws2_0 = s_as2[ra0];
    const float ws2_8 = s_as2[ra8];
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int tok0 = wn * 32 + (t << 3) + (t4 << 1);
      const int tok1 = tok0 + 1;
      const float xs0 = s_bs2[tok0];
      const float xs1 = s_bs2[tok1];
      smem.out[tok0][ra0] = acc[mi][4 * t + 0] * (ws2_0 * xs0);
      smem.out[tok1][ra0] = acc[mi][4 * t + 1] * (ws2_0 * xs1);
      smem.out[tok0][ra8] = acc[mi][4 * t + 2] * (ws2_8 * xs0);
      smem.out[tok1][ra8] = acc[mi][4 * t + 3] * (ws2_8 * xs1);
    }
  }
  __syncthreads();
  const int c_loc = tid & 127;
  if (c_loc < 64) {
    if (c_loc < rows0) {
      for (int t = (tid >> 7); t < rem; t += 2) {
        y0[static_cast<size_t>(m0 + t) * rows0 + c_loc] = smem.out[t][c_loc];
      }
    }
  } else {
    const int r1 = c_loc - 64;
    if (r1 < rows1) {
      for (int t = (tid >> 7); t < rem; t += 2) {
        y1[static_cast<size_t>(m0 + t) * rows1 + r1] = smem.out[t][c_loc];
      }
    }
  }
}

// Native Blackwell sm_121a Small-Batch (M=4..64) Dense NVFP4 MMA: 2-stage cp.async.cg, WARPS=2/4/8 (32/64/128 rows/CTA)!
// ZERO software dequant, XOR-swizzled 0 bank conflicts, 100% SM saturation on 2560/6144/8192/248320 rows -> 220+ GB/s!
template <int NT, int WARPS = 8, bool P6 = false>
__global__ __launch_bounds__(WARPS * 32, (WARPS == 8) ? 2 : ((WARPS == 4) ? 4 : 6))
void k_gemm_nvfp4_mma_small(
    const uint8_t* __restrict__ w_ptr, int32_t rows, int32_t cols, int32_t row_bytes,
    NVFP4Mat x_nv, int32_t M, float* __restrict__ y, float scale,
    float us2 = 0.0f, uint8_t p6_bo = 0u) {
  constexpr int M_TILE = NT * 8;
  constexpr int R_CTA  = WARPS * 16;
  constexpr int NTHR   = WARPS * 32;
  constexpr int L_ROWS = WARPS * 4;
  const int r_cta = blockIdx.x * R_CTA;
  const int m0    = blockIdx.y * M_TILE;
  if (m0 >= M || r_cta >= rows) return;
  const int rem = min(M_TILE, M - m0);

  alignas(16) __shared__ uint8_t s_aq[2][R_CTA][128]; // 8 / 16 / 32 KB (2-stage cp.async XOR-swizzled 128B cache lines!)
  alignas(16) __shared__ uint8_t s_as[R_CTA][32];     // 1 /  2 /  4 KB (32B exact DRAM sector burst every K=512!)
  alignas(16) __shared__ uint8_t s_bq[M_TILE][128];   // 1..4 KB
  alignas(16) __shared__ uint8_t s_bs[M_TILE][16];    // 128..512 B
  __shared__ float s_as2[R_CTA];
  __shared__ float s_bs2[M_TILE];

  const int tid    = threadIdx.x;
  const int q_rb   = cols >> 1;
  const int s6_rb  = nvfp4_p6_s6_row_bytes(cols);
  const int eff_rb = P6 ? q_rb : row_bytes;
  const int sc_off = nvfp4_scale_off(cols);
  const int s2_off = nvfp4_s2_off(cols);
  const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  if (tid < R_CTA) {
    if (P6 || us2 > 0.0f) {
      s_as2[tid] = us2 * scale;
    } else {
      const int rg = min(r_cta + tid, rows - 1);
      s_as2[tid] = __ldg(reinterpret_cast<const float*>(w_ptr + static_cast<size_t>(rg) * row_bytes + s2_off)) * scale;
    }
  }
  for (int ti = tid; ti < M_TILE; ti += NTHR) {
    s_bs2[ti] = (ti < rem) ? __ldg(x_nv.s2 + (m0 + ti)) : 0.0f;
  }

  const int wid  = tid >> 5;   // 0..WARPS-1
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const int ra0  = wid * 16 + grp;
  const int ra8  = ra0 + 8;
  const int gr0  = r_cta + ra0;
  const int gr8  = r_cta + ra8;

  const int nb64      = cols >> 6;
  const int q_stride  = cols >> 1;
  const int sc_stride = cols >> 4;
  const int l_row     = tid >> 3;  // 0 .. L_ROWS-1
  const int l_col     = tid & 7;   // 0..7 (8 x uint4 = 128B full cache line!)
  const int sc_row    = tid >> 1;  // 0 .. R_CTA-1 (all R_CTA rows in 1 pass!)
  const int sc_col    = tid & 1;   // 0..1 (2 x uint4 = 32B exact DRAM sector!)
  const int sc_rg     = min(r_cta + sc_row, rows - 1);
  const uint8_t* sc_rp = P6
      ? (w_ptr + static_cast<size_t>(rows) * q_rb + static_cast<size_t>(sc_rg) * s6_rb)
      : (w_ptr + static_cast<size_t>(sc_rg) * row_bytes + sc_off);

  auto prefetch_aq = [&](int stage, int k0) {
    const int n_sub = (k0 + 4 <= nb64) ? 4 : (nb64 - k0);
    if (l_col < (n_sub << 1)) {
      #pragma unroll
      for (int ro = 0; ro < R_CTA; ro += L_ROWS) {
        const int r_loc = ro + l_row;
        const uint8_t* rp = w_ptr + static_cast<size_t>(min(r_cta + r_loc, rows - 1)) * eff_rb;
        cp_async_cg_16_l2(&s_aq[stage][r_loc][(l_col ^ (r_loc & 7)) << 4], rp + (k0 << 5) + (l_col << 4));
      }
    }
    cp_async_commit();
  };

  float acc[NT * 4];
  #pragma unroll
  for (int i = 0; i < NT * 4; ++i) acc[i] = 0.0f;

  if (nb64 > 0) prefetch_aq(0, 0);

  for (int k0 = 0; k0 < nb64; k0 += 4) {
    const int stage = (k0 >> 2) & 1;
    const int next  = stage ^ 1;
    const int n_sub = (k0 + 4 <= nb64) ? 4 : (nb64 - k0);
    const bool col_ok = (l_col < (n_sub << 1));
    const bool sc_ok  = (l_col < n_sub);
    if ((k0 & 7) == 0) {
      const int n_sc_u4 = (min(8, nb64 - k0) + 3) >> 2;
      if (sc_col < n_sc_u4) {
        if constexpr (P6) {
          const uint32_t* sp3 = reinterpret_cast<const uint32_t*>(sc_rp + k0 * 3 + sc_col * 12);
          reinterpret_cast<uint4*>(s_as[sc_row])[sc_col ^ ((sc_row >> 2) & 1)] =
              nvfp4_p6_unpack16(__ldg(sp3), __ldg(sp3 + 1), __ldg(sp3 + 2), bo4);
        } else {
          reinterpret_cast<uint4*>(s_as[sc_row])[sc_col ^ ((sc_row >> 2) & 1)] =
              ldg_cs_u4(reinterpret_cast<const uint4*>(sc_rp + (k0 << 2)) + sc_col);
        }
      }
    }
    #pragma unroll
    for (int to = 0; to < M_TILE; to += L_ROWS) {
      const int t_loc = to + l_row;
      if (t_loc < M_TILE) {
        const bool t_valid = (t_loc < rem);
        const size_t mi = static_cast<size_t>(m0 + t_loc);
        if (col_ok) {
          reinterpret_cast<uint4*>(s_bq[t_loc])[l_col ^ (t_loc & 7)] = t_valid
              ? __ldg(reinterpret_cast<const uint4*>(x_nv.q + mi * q_stride + (k0 << 5)) + l_col)
              : make_uint4(0u, 0u, 0u, 0u);
        }
        if (sc_ok) {
          reinterpret_cast<uint32_t*>(s_bs[t_loc])[l_col ^ (t_loc & 3)] = t_valid
              ? __ldg(reinterpret_cast<const uint32_t*>(x_nv.sc + mi * sc_stride + (k0 << 2)) + l_col)
              : 0u;
        }
      }
    }
    cp_async_wait<0>();
    __syncthreads();
    if (k0 + 4 < nb64) prefetch_aq(next, k0 + 4);

    const int sc_a_base = (((k0 >> 2) & 1) ^ ((grp >> 2) & 1)) << 4;
    for (int s = 0; s < n_sub; ++s) {
      const int sw_c0 = (((s << 1)     ^ grp) << 4) + (t4 << 2);
      const int sw_c1 = ((((s << 1)|1) ^ grp) << 4) + (t4 << 2);
      const int sw_sb = (s ^ (grp & 3)) << 2;
      const int sw_sa = sc_a_base + (s << 2);
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_aq[stage][ra0][sw_c0]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_aq[stage][ra8][sw_c0]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_aq[stage][ra0][sw_c1]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_aq[stage][ra8][sw_c1]);
      uint32_t sfa = 0u;
      if (t4 == 0)      sfa = *reinterpret_cast<const uint32_t*>(&s_as[ra0][sw_sa]);
      else if (t4 == 1) sfa = *reinterpret_cast<const uint32_t*>(&s_as[ra8][sw_sa]);
      #pragma unroll
      for (int t = 0; t < NT; ++t) {
        const int tok_b = (t << 3) + grp;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_bq[tok_b][sw_c0]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_bq[tok_b][sw_c1]);
        const uint32_t sfb = (t4 == 0) ? *reinterpret_cast<const uint32_t*>(&s_bs[tok_b][sw_sb]) : 0u;
        mma_m16n8k64_nvfp4(acc[4 * t + 0], acc[4 * t + 1], acc[4 * t + 2], acc[4 * t + 3],
                           a0, a1, a2, a3, b0, b1, sfa, sfb);
      }
    }
    if (k0 + 4 < nb64) __syncthreads();
  }

  const float ws2_0 = s_as2[ra0];
  const float ws2_8 = s_as2[ra8];
  #pragma unroll
  for (int t = 0; t < NT; ++t) {
    const int tok0 = (t << 3) + (t4 << 1);
    const int tok1 = tok0 + 1;
    const float xs0 = s_bs2[tok0];
    const float xs1 = s_bs2[tok1];
    if (gr0 < rows) {
      if (tok0 < rem) y[static_cast<size_t>(m0 + tok0) * rows + gr0] = acc[4 * t + 0] * (ws2_0 * xs0);
      if (tok1 < rem) y[static_cast<size_t>(m0 + tok1) * rows + gr0] = acc[4 * t + 1] * (ws2_0 * xs1);
    }
    if (gr8 < rows) {
      if (tok0 < rem) y[static_cast<size_t>(m0 + tok0) * rows + gr8] = acc[4 * t + 2] * (ws2_8 * xs0);
      if (tok1 < rem) y[static_cast<size_t>(m0 + tok1) * rows + gr8] = acc[4 * t + 3] * (ws2_8 * xs1);
    }
  }
}

// V12.5 Native Blackwell sm_121a Small-Batch (M=12..32) Shared Expert Gate||Up + SwiGLU + Fused Gate Scalar!
// 64 threads (Warp 0 = 16 Gate rows, Warp 1 = 16 Up rows -> 41 CTAs for shexp_inter=640), ZERO software FP4 dequant!
template <int NT, bool P6 = false>
__global__ __launch_bounds__(64, 6)
void k_shexp_gu_swiglu_nvfp4_mma_small(
    const uint8_t* __restrict__ gate_ptr, int32_t gate_rb,
    const uint8_t* __restrict__ up_ptr,   int32_t up_rb,
    int32_t inter, int32_t hidden,
    NVFP4Mat x_nv, const float* __restrict__ x_f32, int32_t M,
    float* __restrict__ out_act_f32,
    const float* __restrict__ shexp_gate_w,
    float* __restrict__ shexp_gate_s,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    float gate_us2 = 0.0f, float up_us2 = 0.0f,
    uint8_t gate_p6 = 0u, uint8_t gate_bo = 0u,
    uint8_t up_p6 = 0u,   uint8_t up_bo = 0u) {
  const int n_gu = (inter + 15) >> 4;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;

  if (static_cast<int>(blockIdx.x) == n_gu) {
    if (!shexp_gate_w || !shexp_gate_s || !x_f32) return;
    __shared__ float s_w[2560];
    for (int j = tid; j < hidden; j += 64) s_w[j] = __ldg(shexp_gate_w + j);
    __syncthreads();
    float ex = 0.0f, tl = 0.0f;
    for (int m = wid; m < M; m += 2) {
      const float* xm = x_f32 + static_cast<size_t>(m) * hidden;
      float acc = 0.0f;
      for (int j = lane; j < hidden; j += 32) acc = fmaf(__ldg(xm + j), s_w[j], acc);
      acc = warp_reduce_sum(acc);
      if (lane == 0) shexp_gate_s[m] = eval_sigmoid(is_neutr, tbl, acc, &ex, &tl);
    }
    if (is_neutr) cta_record_telemetry<2>(ex, tl, d_ex, d_tl, CH_MOE_MLP);
    return;
  }

  const int r_cta = static_cast<int>(blockIdx.x) * 16;
  if (r_cta >= inter) return;

  constexpr int M_TILE = NT * 8;
  alignas(16) __shared__ uint8_t s_aq[2][32][128];   //  8,192 B (0..15=Gate, 16..31=Up, K=256!)
  alignas(16) __shared__ uint8_t s_as[32][32];       //  1,024 B
  alignas(16) __shared__ uint8_t s_bq[M_TILE][128];  //  <= 4,096 B
  alignas(16) __shared__ uint8_t s_bs[M_TILE][16];   //  <= 512 B
  __shared__ float s_s2[32];
  __shared__ float s_bs2[M_TILE];
  __shared__ float s_up_out[M_TILE][16];             //  <= 2,048 B

  const int q_rb   = hidden >> 1;
  const int s6_rb  = nvfp4_p6_s6_row_bytes(hidden);
  const bool g_p6  = P6 && (gate_p6 != 0u);
  const bool u_p6  = P6 && (up_p6 != 0u);
  const int g_erb  = g_p6 ? q_rb : gate_rb;
  const int u_erb  = u_p6 ? q_rb : up_rb;
  const int sc_off = nvfp4_scale_off(hidden);
  const int s2_off = nvfp4_s2_off(hidden);
  if (tid < 16) {
    const int rg = min(r_cta + tid, inter - 1);
    s_s2[tid]      = (g_p6 || gate_us2 > 0.0f) ? gate_us2 : __ldg(reinterpret_cast<const float*>(gate_ptr + static_cast<size_t>(rg) * gate_rb + s2_off));
    s_s2[tid + 16] = (u_p6 || up_us2   > 0.0f) ? up_us2   : __ldg(reinterpret_cast<const float*>(up_ptr   + static_cast<size_t>(rg) * up_rb   + s2_off));
  }
  if (tid < M_TILE) {
    s_bs2[tid] = (tid < M) ? __ldg(x_nv.s2 + tid) : 0.0f;
  }

  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const int ra0  = wid * 16 + grp;
  const int ra8  = ra0 + 8;

  const int nb64      = hidden >> 6;
  const int q_stride  = hidden >> 1;
  const int sc_stride = hidden >> 4;
  const int l_row     = tid >> 3;  // 0..7
  const int l_col     = tid & 7;   // 0..7
  const int sc_row    = tid >> 1;  // 0..31
  const int sc_col    = tid & 1;   // 0..1
  const bool sc_is_up = (sc_row >= 16);
  const bool sc_p6    = sc_is_up ? u_p6 : g_p6;
  const uint32_t sc_bo4 = sc_p6 ? (static_cast<uint32_t>(sc_is_up ? up_bo : gate_bo) * 0x01010101u) : 0u;
  const int sc_rg     = min(r_cta + (sc_row & 15), inter - 1);
  const uint8_t* sc_rp = sc_is_up
      ? (sc_p6 ? (up_ptr   + static_cast<size_t>(inter) * q_rb + static_cast<size_t>(sc_rg) * s6_rb)
               : (up_ptr   + static_cast<size_t>(sc_rg) * up_rb   + sc_off))
      : (sc_p6 ? (gate_ptr + static_cast<size_t>(inter) * q_rb + static_cast<size_t>(sc_rg) * s6_rb)
               : (gate_ptr + static_cast<size_t>(sc_rg) * gate_rb + sc_off));

  auto prefetch_gu = [&](int stage, int k0) {
    const int n_sub = (k0 + 4 <= nb64) ? 4 : (nb64 - k0);
    if (l_col < (n_sub << 1)) {
      #pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int r_loc = (p << 3) + l_row;
        const int rg = min(r_cta + r_loc, inter - 1);
        const int sw = (l_col ^ (r_loc & 7)) << 4;
        cp_async_cg_16(&s_aq[stage][r_loc][sw],      gate_ptr + static_cast<size_t>(rg) * g_erb + (k0 << 5) + (l_col << 4));
        cp_async_cg_16(&s_aq[stage][r_loc + 16][sw], up_ptr   + static_cast<size_t>(rg) * u_erb + (k0 << 5) + (l_col << 4));
      }
    }
    cp_async_commit();
  };

  float acc[NT * 4];
  #pragma unroll
  for (int i = 0; i < NT * 4; ++i) acc[i] = 0.0f;

  if (nb64 > 0) prefetch_gu(0, 0);

  for (int k0 = 0; k0 < nb64; k0 += 4) {
    const int stage = (k0 >> 2) & 1;
    const int next  = stage ^ 1;
    const int n_sub = (k0 + 4 <= nb64) ? 4 : (nb64 - k0);
    const bool col_ok = (l_col < (n_sub << 1));
    const bool sc_ok  = (l_col < n_sub);
    if ((k0 & 7) == 0) {
      const int n_sc_u4 = (min(8, nb64 - k0) + 3) >> 2;
      if (sc_col < n_sc_u4) {
        if (sc_p6) {
          const uint32_t* sp3 = reinterpret_cast<const uint32_t*>(sc_rp + k0 * 3 + sc_col * 12);
          reinterpret_cast<uint4*>(s_as[sc_row])[sc_col ^ ((sc_row >> 2) & 1)] =
              nvfp4_p6_unpack16(__ldg(sp3), __ldg(sp3 + 1), __ldg(sp3 + 2), sc_bo4);
        } else {
          reinterpret_cast<uint4*>(s_as[sc_row])[sc_col ^ ((sc_row >> 2) & 1)] =
              ldg_cs_u4(reinterpret_cast<const uint4*>(sc_rp + (k0 << 2)) + sc_col);
        }
      }
    }
    #pragma unroll
    for (int to = 0; to < M_TILE; to += 8) {
      const int t_loc = to + l_row;
      const bool t_valid = (t_loc < M);
      const size_t mi = static_cast<size_t>(t_loc);
      if (col_ok) {
        reinterpret_cast<uint4*>(s_bq[t_loc])[l_col ^ (t_loc & 7)] = t_valid
            ? __ldg(reinterpret_cast<const uint4*>(x_nv.q + mi * q_stride + (k0 << 5)) + l_col)
            : make_uint4(0u, 0u, 0u, 0u);
      }
      if (sc_ok) {
        reinterpret_cast<uint32_t*>(s_bs[t_loc])[l_col ^ (t_loc & 3)] = t_valid
            ? __ldg(reinterpret_cast<const uint32_t*>(x_nv.sc + mi * sc_stride + (k0 << 2)) + l_col)
            : 0u;
      }
    }
    cp_async_wait<0>();
    __syncthreads();
    if (k0 + 4 < nb64) prefetch_gu(next, k0 + 4);

    const int sc_a_base = (((k0 >> 2) & 1) ^ ((grp >> 2) & 1)) << 4;
    for (int s = 0; s < n_sub; ++s) {
      const int sw_c0 = (((s << 1)     ^ grp) << 4) + (t4 << 2);
      const int sw_c1 = ((((s << 1)|1) ^ grp) << 4) + (t4 << 2);
      const int sw_sb = (s ^ (grp & 3)) << 2;
      const int sw_sa = sc_a_base + (s << 2);
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_aq[stage][ra0][sw_c0]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_aq[stage][ra8][sw_c0]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_aq[stage][ra0][sw_c1]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_aq[stage][ra8][sw_c1]);
      uint32_t sfa = 0u;
      if (t4 == 0)      sfa = *reinterpret_cast<const uint32_t*>(&s_as[ra0][sw_sa]);
      else if (t4 == 1) sfa = *reinterpret_cast<const uint32_t*>(&s_as[ra8][sw_sa]);
      #pragma unroll
      for (int t = 0; t < NT; ++t) {
        const int tok_b = (t << 3) + grp;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_bq[tok_b][sw_c0]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_bq[tok_b][sw_c1]);
        const uint32_t sfb = (t4 == 0) ? *reinterpret_cast<const uint32_t*>(&s_bs[tok_b][sw_sb]) : 0u;
        mma_m16n8k64_nvfp4(acc[4 * t + 0], acc[4 * t + 1], acc[4 * t + 2], acc[4 * t + 3],
                           a0, a1, a2, a3, b0, b1, sfa, sfb);
      }
    }
    if (k0 + 4 < nb64) __syncthreads();
  }

  const float s2_0 = s_s2[ra0], s2_8 = s_s2[ra8];
  if (wid == 1) {
    const int ru0 = ra0 - 16, ru8 = ra8 - 16;
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int tok0 = (t << 3) + (t4 << 1);
      const int tok1 = tok0 + 1;
      if (tok0 < M) {
        const float xs0 = s_bs2[tok0];
        s_up_out[tok0][ru0] = acc[4 * t + 0] * (s2_0 * xs0);
        s_up_out[tok0][ru8] = acc[4 * t + 2] * (s2_8 * xs0);
      }
      if (tok1 < M) {
        const float xs1 = s_bs2[tok1];
        s_up_out[tok1][ru0] = acc[4 * t + 1] * (s2_0 * xs1);
        s_up_out[tok1][ru8] = acc[4 * t + 3] * (s2_8 * xs1);
      }
    }
  }
  __syncthreads();

  float ex = 0.0f, tl = 0.0f;
  if (wid == 0) {
    const int r0 = r_cta + ra0, r8 = r_cta + ra8;
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int tok0 = (t << 3) + (t4 << 1);
      const int tok1 = tok0 + 1;
      const float xs0 = s_bs2[tok0], xs1 = s_bs2[tok1];
      if (r0 < inter) {
        if (tok0 < M) out_act_f32[static_cast<size_t>(tok0) * inter + r0] =
            eval_silu(is_neutr, tbl, acc[4 * t + 0] * (s2_0 * xs0), &ex, &tl) * s_up_out[tok0][ra0];
        if (tok1 < M) out_act_f32[static_cast<size_t>(tok1) * inter + r0] =
            eval_silu(is_neutr, tbl, acc[4 * t + 1] * (s2_0 * xs1), &ex, &tl) * s_up_out[tok1][ra0];
      }
      if (r8 < inter) {
        if (tok0 < M) out_act_f32[static_cast<size_t>(tok0) * inter + r8] =
            eval_silu(is_neutr, tbl, acc[4 * t + 2] * (s2_8 * xs0), &ex, &tl) * s_up_out[tok0][ra8];
        if (tok1 < M) out_act_f32[static_cast<size_t>(tok1) * inter + r8] =
            eval_silu(is_neutr, tbl, acc[4 * t + 3] * (s2_8 * xs1), &ex, &tl) * s_up_out[tok1][ra8];
      }
    }
  }
  if (is_neutr) cta_record_telemetry<2>(ex, tl, d_ex, d_tl, CH_MOE_MLP);
}

// Native Blackwell sm_121a MoE Gate||Up + SwiGLU NVFP4 MMA Prefill (256 thr = 64x64 2-stage cp.async + 128B-coalesced store epilogue, 46.2 KB -> 2 CTAs/SM!)

// V12.4 Fused Dual Dense NVFP4 MMA -> FP16 (single launch for ssm_qkv + ssm_gate sharing L2-cached nv_mixed!)
template <bool P6 = false>
__global__ __launch_bounds__(256)
void k_gemm_dual_nvfp4_f16_mma(
    const uint8_t* __restrict__ w0_ptr, int32_t r0, int32_t rb0, __half* __restrict__ y0_f16,
    const uint8_t* __restrict__ w1_ptr, int32_t r1, int32_t rb1, __half* __restrict__ y1_f16,
    int32_t cols, NVFP4Mat x_nv, int32_t M, float scale,
    uint8_t p6_act0 = 0u, uint8_t p6_bo0 = 0u, float us2_0 = 0.0f,
    uint8_t p6_act1 = 0u, uint8_t p6_bo1 = 0u, float us2_1 = 0.0f) {
  constexpr int GROUP_M = 8;
  const int n_tiles = gridDim.y;
  const int r_tiles = gridDim.x;
  const int linear = static_cast<int>(blockIdx.y) * r_tiles + static_cast<int>(blockIdx.x);
  const int grp_sz = GROUP_M * r_tiles;
  const int gid = linear / grp_sz;
  const int rem_in_grp = linear - gid * grp_sz;
  const int m_in_grp = min(GROUP_M, n_tiles - gid * GROUP_M);
  int bx = rem_in_grp / m_in_grp;
  const int by = gid * GROUP_M + (rem_in_grp - bx * m_in_grp);

  const int gx0 = (r0 + 127) >> 7;
  const bool is_w1 = (bx >= gx0);
  const uint8_t* w_ptr = is_w1 ? w1_ptr : w0_ptr;
  const int32_t rows   = is_w1 ? r1 : r0;
  const int32_t rb     = is_w1 ? rb1 : rb0;
  __half* y_f16        = is_w1 ? y1_f16 : y0_f16;
  const int r_cta      = (is_w1 ? (bx - gx0) : bx) * 128;
  const int m0         = by * 64;
  if (m0 >= M || r_cta >= rows) return;
  const int rem = min(64, M - m0);

  alignas(16) __shared__ union {
    uint8_t aq[2][128][128];
    float   out[64][128];
  } smem;
  alignas(16) __shared__ uint8_t s_as[128][32];
  alignas(16) __shared__ uint8_t s_bq[64][128];
  alignas(16) __shared__ uint8_t s_bs[64][16];
  __shared__ float s_as2[128];
  __shared__ float s_bs2[64];

  const int tid    = threadIdx.x;
  const int q_rb   = cols >> 1;
  const int s6_rb  = nvfp4_p6_s6_row_bytes(cols);
  const bool cur_p6 = P6 && ((is_w1 ? p6_act1 : p6_act0) != 0u);
  const float cur_us2 = is_w1 ? us2_1 : us2_0;
  const uint32_t cur_bo4 = cur_p6 ? (static_cast<uint32_t>(is_w1 ? p6_bo1 : p6_bo0) * 0x01010101u) : 0u;
  const int eff_rb = cur_p6 ? q_rb : rb;
  const int sc_off = nvfp4_scale_off(cols);
  const int s2_off = nvfp4_s2_off(cols);
  if (tid < 128) {
    if (cur_p6 || cur_us2 > 0.0f) {
      s_as2[tid] = cur_us2 * scale;
    } else {
      const int rg = min(r_cta + tid, rows - 1);
      s_as2[tid] = __ldg(reinterpret_cast<const float*>(w_ptr + static_cast<size_t>(rg) * rb + s2_off)) * scale;
    }
  } else if (tid < 192) {
    const int ti = tid - 128;
    s_bs2[ti] = (ti < rem) ? __ldg(x_nv.s2 + (m0 + ti)) : 0.0f;
  }

  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const int wm   = wid >> 1;
  const int wn   = wid & 1;

  const int nb64      = cols >> 6;
  const int q_stride  = cols >> 1;
  const int sc_stride = cols >> 4;
  const int l_row  = tid >> 3;
  const int l_col  = tid & 7;
  const int sc_row = tid >> 1;
  const int sc_col = tid & 1;
  const int sc_rg  = min(r_cta + sc_row, rows - 1);
  const uint8_t* sc_rp = cur_p6
      ? (w_ptr + static_cast<size_t>(rows) * q_rb + static_cast<size_t>(sc_rg) * s6_rb)
      : (w_ptr + static_cast<size_t>(sc_rg) * rb + sc_off);

  auto prefetch_aq = [&](int stage, int k0) {
    const int n_sub = (k0 + 4 <= nb64) ? 4 : (nb64 - k0);
    if (l_col < (n_sub << 1)) {
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        const int r_loc = (p << 5) + l_row;
        const uint8_t* rp = w_ptr + static_cast<size_t>(min(r_cta + r_loc, rows - 1)) * eff_rb;
        cp_async_cg_16(&smem.aq[stage][r_loc][(l_col ^ (r_loc & 7)) << 4], rp + (k0 << 5) + (l_col << 4));
      }
    }
    cp_async_commit();
  };

  float fd[2][16];
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    #pragma unroll
    for (int i = 0; i < 16; ++i) fd[mi][i] = 0.0f;
  }

  if (nb64 > 0) prefetch_aq(0, 0);
  for (int k0 = 0; k0 < nb64; k0 += 4) {
    const int stage = (k0 >> 2) & 1;
    const int next  = stage ^ 1;
    const int n_sub = (k0 + 4 <= nb64) ? 4 : (nb64 - k0);
    const bool col_ok = (l_col < (n_sub << 1));
    const bool sc_ok  = (l_col < n_sub);
    if ((k0 & 7) == 0) {
      const int n_sc_u4 = (min(8, nb64 - k0) + 3) >> 2;
      if (sc_col < n_sc_u4) {
        if (cur_p6) {
          const uint32_t* sp3 = reinterpret_cast<const uint32_t*>(sc_rp + k0 * 3 + sc_col * 12);
          reinterpret_cast<uint4*>(s_as[sc_row])[sc_col ^ ((sc_row >> 2) & 1)] =
              nvfp4_p6_unpack16(__ldg(sp3), __ldg(sp3 + 1), __ldg(sp3 + 2), cur_bo4);
        } else {
          reinterpret_cast<uint4*>(s_as[sc_row])[sc_col ^ ((sc_row >> 2) & 1)] =
              ldg_cs_u4(reinterpret_cast<const uint4*>(sc_rp + (k0 << 2)) + sc_col);
        }
      }
    }
    #pragma unroll
    for (int to = 0; to < 64; to += 32) {
      const int t_loc = to + l_row;
      const bool t_valid = (t_loc < rem);
      const size_t tm = static_cast<size_t>(m0 + t_loc);
      if (col_ok) {
        reinterpret_cast<uint4*>(s_bq[t_loc])[l_col ^ (t_loc & 7)] = t_valid
            ? __ldg(reinterpret_cast<const uint4*>(x_nv.q + tm * q_stride + (k0 << 5)) + l_col)
            : make_uint4(0u, 0u, 0u, 0u);
      }
      if (sc_ok) {
        reinterpret_cast<uint32_t*>(s_bs[t_loc])[l_col ^ (t_loc & 3)] = t_valid
            ? __ldg(reinterpret_cast<const uint32_t*>(x_nv.sc + tm * sc_stride + (k0 << 2)) + l_col)
            : 0u;
      }
    }
    cp_async_wait<0>();
    __syncthreads();
    if (k0 + 4 < nb64) prefetch_aq(next, k0 + 4);

    const int sc_a_base = (((k0 >> 2) & 1) ^ ((grp >> 2) & 1)) << 4;
    for (int s = 0; s < n_sub; ++s) {
      const int sw_c0 = (((s << 1)     ^ grp) << 4) + (t4 << 2);
      const int sw_c1 = ((((s << 1)|1) ^ grp) << 4) + (t4 << 2);
      const int sw_sb = (s ^ (grp & 3)) << 2;
      const int sw_sa = sc_a_base + (s << 2);
      uint32_t fb0[4], fb1[4], fsfb[4];
      #pragma unroll
      for (int t = 0; t < 4; ++t) {
        const int tok_b = wn * 32 + (t << 3) + grp;
        fb0[t]  = *reinterpret_cast<const uint32_t*>(&s_bq[tok_b][sw_c0]);
        fb1[t]  = *reinterpret_cast<const uint32_t*>(&s_bq[tok_b][sw_c1]);
        fsfb[t] = (t4 == 0) ? *reinterpret_cast<const uint32_t*>(&s_bs[tok_b][sw_sb]) : 0u;
      }
      #pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const int ra0 = wm * 32 + mi * 16 + grp;
        const int ra8 = ra0 + 8;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.aq[stage][ra0][sw_c0]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.aq[stage][ra8][sw_c0]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.aq[stage][ra0][sw_c1]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.aq[stage][ra8][sw_c1]);
        uint32_t sfa = 0u;
        if (t4 == 0)      sfa = *reinterpret_cast<const uint32_t*>(&s_as[ra0][sw_sa]);
        else if (t4 == 1) sfa = *reinterpret_cast<const uint32_t*>(&s_as[ra8][sw_sa]);
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
          mma_m16n8k64_nvfp4(fd[mi][4 * t + 0], fd[mi][4 * t + 1], fd[mi][4 * t + 2], fd[mi][4 * t + 3],
                             a0, a1, a2, a3, fb0[t], fb1[t], sfa, fsfb[t]);
        }
      }
    }
    if (k0 + 4 < nb64) __syncthreads();
  }

  __syncthreads();
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const int ra0 = wm * 32 + mi * 16 + grp;
    const int ra8 = ra0 + 8;
    const float as2_0 = s_as2[ra0];
    const float as2_8 = s_as2[ra8];
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int tok0 = wn * 32 + (t << 3) + (t4 << 1);
      const int tok1 = tok0 + 1;
      const float xs0 = s_bs2[tok0];
      const float xs1 = s_bs2[tok1];
      smem.out[tok0][ra0] = fd[mi][4 * t + 0] * (as2_0 * xs0);
      smem.out[tok1][ra0] = fd[mi][4 * t + 1] * (as2_0 * xs1);
      smem.out[tok0][ra8] = fd[mi][4 * t + 2] * (as2_8 * xs0);
      smem.out[tok1][ra8] = fd[mi][4 * t + 3] * (as2_8 * xs1);
    }
  }
  __syncthreads();

  const int c4 = tid & 31;
  const int gr = r_cta + (c4 << 2);
  if (gr + 3 < rows) {
    for (int t = (tid >> 5); t < rem; t += 8) {
      const __half2 h01 = __floats2half2_rn(fminf(fmaxf(smem.out[t][(c4 << 2) + 0], -65000.0f), 65000.0f),
                                            fminf(fmaxf(smem.out[t][(c4 << 2) + 1], -65000.0f), 65000.0f));
      const __half2 h23 = __floats2half2_rn(fminf(fmaxf(smem.out[t][(c4 << 2) + 2], -65000.0f), 65000.0f),
                                            fminf(fmaxf(smem.out[t][(c4 << 2) + 3], -65000.0f), 65000.0f));
      *reinterpret_cast<uint2*>(&y_f16[static_cast<size_t>(m0 + t) * rows + gr]) =
          make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
    }
  }
}

// V12.5e 128x128 2-Stage Double-Buffered cp.async (BOTH A & B!) Blackwell NVFP4 MMA GEMM (Single/Dual, FP16/FP32 Out)!
// Pure M-major L2-resident scheduling, 41,984 B SMEM, 127-128 regs, 0/0 spills -> 2 CTAs/SM, 0.000000e+00 bit-identical!
template <bool DUAL, bool OUT_FP16, bool P6 = false>
__global__ __launch_bounds__(256, 2)
void k_gemm_nvfp4_128x128(
    const uint8_t* __restrict__ w0_ptr, int32_t r0, int32_t rb0, float* __restrict__ y0_f32, __half* __restrict__ y0_f16,
    const uint8_t* __restrict__ w1_ptr, int32_t r1, int32_t rb1, float* __restrict__ y1_f32, __half* __restrict__ y1_f16,
    int32_t cols, NVFP4Mat x_nv, int32_t M, float scale,
    uint8_t p6_act0 = 0u, uint8_t p6_bo0 = 0u, float us2_0 = 0.0f,
    uint8_t p6_act1 = 0u, uint8_t p6_bo1 = 0u, float us2_1 = 0.0f) {
  const int n_tiles = gridDim.y;
  const int r_tiles = gridDim.x;
  const int linear = static_cast<int>(blockIdx.y) * r_tiles + static_cast<int>(blockIdx.x);
  const int bx = linear / n_tiles;
  const int by = linear - bx * n_tiles;

  const int gx0 = (r0 + 127) >> 7;
  const bool is_w1 = DUAL && (bx >= gx0);
  const uint8_t* w_ptr = is_w1 ? w1_ptr : w0_ptr;
  const int32_t rows   = is_w1 ? r1 : r0;
  const int32_t rb     = is_w1 ? rb1 : rb0;
  float* y_f32         = is_w1 ? y1_f32 : y0_f32;
  __half* y_f16        = is_w1 ? y1_f16 : y0_f16;
  const int r_cta      = (is_w1 ? (bx - gx0) : bx) * 128;
  const int m0         = by * 128;
  if (m0 >= M || r_cta >= rows) return;
  const int rem = min(128, M - m0);

  alignas(16) __shared__ union {
    struct {
      uint8_t aq[2][128][64];  // 16,384 B (XOR-swizzled 16B chunks: col ^ (row & 3))
      uint8_t bq[2][128][64];  // 16,384 B (XOR-swizzled 16B chunks: col ^ (row & 3))
    } ab;                      // 32,768 B
    __half out_h[128][128];    // 32,768 B (16B coalesced FP16 stores)
    float  out_f[64][128];     // 32,768 B (2-half 16B coalesced FP32 stores)
  } smem;
  alignas(16) __shared__ uint8_t s_as[128][32];  // 4,096 B
  alignas(16) __shared__ uint8_t s_bs[128][32];  // 4,096 B
  __shared__ float s_as2[128];                   //   512 B
  __shared__ float s_bs2[128];                   //   512 B

  const int tid    = threadIdx.x;
  const int q_rb   = cols >> 1;
  const int s6_rb  = nvfp4_p6_s6_row_bytes(cols);
  const bool cur_p6 = P6 && ((is_w1 ? p6_act1 : p6_act0) != 0u);
  const float cur_us2 = is_w1 ? us2_1 : us2_0;
  const uint32_t cur_bo4 = cur_p6 ? (static_cast<uint32_t>(is_w1 ? p6_bo1 : p6_bo0) * 0x01010101u) : 0u;
  const int eff_rb = cur_p6 ? q_rb : rb;
  const int sc_off = nvfp4_scale_off(cols);
  const int s2_off = nvfp4_s2_off(cols);
  if (tid < 128) {
    if (cur_p6 || cur_us2 > 0.0f) {
      s_as2[tid] = cur_us2 * scale;
    } else {
      const int rg = min(r_cta + tid, rows - 1);
      s_as2[tid] = __ldg(reinterpret_cast<const float*>(w_ptr + static_cast<size_t>(rg) * rb + s2_off)) * scale;
    }
  } else {
    const int ti = tid - 128;
    s_bs2[ti] = (ti < rem) ? __ldg(x_nv.s2 + (m0 + ti)) : 0.0f;
  }

  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const int wm   = wid >> 1;   // 0..3 (32 rows/warp = 2 M16)
  const int wn   = wid & 1;    // 0..1 (64 toks/warp = 8 N8)

  const int nb64      = cols >> 6;
  const int q_stride  = cols >> 1;
  const int sc_stride = cols >> 4;
  const int l_row  = tid >> 2; // 0..63
  const int l_col  = tid & 3;  // 0..3
  const int sc_row = tid >> 1; // 0..127
  const int sc_col = tid & 1;  // 0..1
  const int sc_rg  = min(r_cta + sc_row, rows - 1);
  const uint8_t* sc_rp = cur_p6
      ? (w_ptr + static_cast<size_t>(rows) * q_rb + static_cast<size_t>(sc_rg) * s6_rb)
      : (w_ptr + static_cast<size_t>(sc_rg) * rb + sc_off);
  const bool sc_b_valid = (sc_row < rem);
  const uint8_t* sc_bp = sc_b_valid ? (x_nv.sc + static_cast<size_t>(m0 + sc_row) * sc_stride) : nullptr;

  auto prefetch_ab = [&](int stage, int k0) {
    const int n_sub = min(2, nb64 - k0);
    if (l_col < (n_sub << 1)) {
      #pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int r_loc = (p << 6) + l_row;
        const uint8_t* rp = w_ptr + static_cast<size_t>(min(r_cta + r_loc, rows - 1)) * eff_rb;
        cp_async_cg_16_l2(&smem.ab.aq[stage][r_loc][(l_col ^ (r_loc & 3)) << 4], rp + (k0 << 5) + (l_col << 4));
        if (r_loc < rem) {
          const size_t tm = static_cast<size_t>(m0 + r_loc);
          cp_async_cg_16_l2(&smem.ab.bq[stage][r_loc][(l_col ^ (r_loc & 3)) << 4], x_nv.q + tm * q_stride + (k0 << 5) + (l_col << 4));
        } else {
          *reinterpret_cast<uint4*>(&smem.ab.bq[stage][r_loc][(l_col ^ (r_loc & 3)) << 4]) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
    }
    cp_async_commit();
  };

  float acc[2][32];
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    #pragma unroll
    for (int i = 0; i < 32; ++i) acc[mi][i] = 0.0f;
  }

  if (nb64 > 0) {
    prefetch_ab(0, 0);
    const int n_sc_u4 = (min(8, nb64) + 3) >> 2;
    if (sc_col < n_sc_u4) {
      if (cur_p6) {
        const uint32_t* sp3 = reinterpret_cast<const uint32_t*>(sc_rp + sc_col * 12);
        reinterpret_cast<uint4*>(s_as[sc_row])[sc_col ^ ((sc_row >> 2) & 1)] =
            nvfp4_p6_unpack16(__ldg(sp3), __ldg(sp3 + 1), __ldg(sp3 + 2), cur_bo4);
      } else {
        reinterpret_cast<uint4*>(s_as[sc_row])[sc_col ^ ((sc_row >> 2) & 1)] = __ldg(reinterpret_cast<const uint4*>(sc_rp) + sc_col);
      }
      reinterpret_cast<uint4*>(s_bs[sc_row])[sc_col ^ ((sc_row >> 2) & 1)] =
          sc_b_valid ? __ldg(reinterpret_cast<const uint4*>(sc_bp) + sc_col) : make_uint4(0u, 0u, 0u, 0u);
    }
  }

  for (int k0 = 0; k0 < nb64; k0 += 2) {
    const int stage = (k0 >> 1) & 1;
    const int next  = stage ^ 1;
    const int n_sub = min(2, nb64 - k0);

    if (k0 + 2 < nb64) prefetch_ab(next, k0 + 2);
    if (k0 > 0 && (k0 & 7) == 0) {
      const int n_sc_u4 = (min(8, nb64 - k0) + 3) >> 2;
      if (sc_col < n_sc_u4) {
        if (cur_p6) {
          const uint32_t* sp3 = reinterpret_cast<const uint32_t*>(sc_rp + k0 * 3 + sc_col * 12);
          reinterpret_cast<uint4*>(s_as[sc_row])[sc_col ^ ((sc_row >> 2) & 1)] =
              nvfp4_p6_unpack16(__ldg(sp3), __ldg(sp3 + 1), __ldg(sp3 + 2), cur_bo4);
        } else {
          reinterpret_cast<uint4*>(s_as[sc_row])[sc_col ^ ((sc_row >> 2) & 1)] = __ldg(reinterpret_cast<const uint4*>(sc_rp + (k0 << 2)) + sc_col);
        }
        reinterpret_cast<uint4*>(s_bs[sc_row])[sc_col ^ ((sc_row >> 2) & 1)] =
            sc_b_valid ? __ldg(reinterpret_cast<const uint4*>(sc_bp + (k0 << 2)) + sc_col) : make_uint4(0u, 0u, 0u, 0u);
      }
    }

    if (k0 + 2 < nb64) cp_async_wait<1>();
    else cp_async_wait<0>();
    __syncthreads();

    const int sc_chunk = (k0 >> 2) & 1;
    const int sc_sub_off = (k0 & 2) << 2;

    for (int s = 0; s < n_sub; ++s) {
      const int sw_c0 = (((s << 1)     ^ (grp & 3)) << 4) + (t4 << 2);
      const int sw_c1 = ((((s << 1)|1) ^ (grp & 3)) << 4) + (t4 << 2);
      const int sw_sc = ((sc_chunk ^ ((grp >> 2) & 1)) << 4) + sc_sub_off + (s << 2);

      uint32_t fa0[2], fa1[2], fa2[2], fa3[2], fsfa[2];
      #pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const int ra0 = wm * 32 + mi * 16 + grp;
        const int ra8 = ra0 + 8;
        fa0[mi] = *reinterpret_cast<const uint32_t*>(&smem.ab.aq[stage][ra0][sw_c0]);
        fa1[mi] = *reinterpret_cast<const uint32_t*>(&smem.ab.aq[stage][ra8][sw_c0]);
        fa2[mi] = *reinterpret_cast<const uint32_t*>(&smem.ab.aq[stage][ra0][sw_c1]);
        fa3[mi] = *reinterpret_cast<const uint32_t*>(&smem.ab.aq[stage][ra8][sw_c1]);
        uint32_t sfa = 0u;
        if (t4 == 0)      sfa = *reinterpret_cast<const uint32_t*>(&s_as[ra0][sw_sc]);
        else if (t4 == 1) sfa = *reinterpret_cast<const uint32_t*>(&s_as[ra8][sw_sc]);
        fsfa[mi] = sfa;
      }
      #pragma unroll
      for (int t = 0; t < 8; ++t) {
        const int tok_b = wn * 64 + (t << 3) + grp;
        const uint32_t b0  = *reinterpret_cast<const uint32_t*>(&smem.ab.bq[stage][tok_b][sw_c0]);
        const uint32_t b1  = *reinterpret_cast<const uint32_t*>(&smem.ab.bq[stage][tok_b][sw_c1]);
        const uint32_t sfb = (t4 == 0) ? *reinterpret_cast<const uint32_t*>(&s_bs[tok_b][sw_sc]) : 0u;
        mma_m16n8k64_nvfp4(acc[0][4 * t + 0], acc[0][4 * t + 1], acc[0][4 * t + 2], acc[0][4 * t + 3],
                           fa0[0], fa1[0], fa2[0], fa3[0], b0, b1, fsfa[0], sfb);
        mma_m16n8k64_nvfp4(acc[1][4 * t + 0], acc[1][4 * t + 1], acc[1][4 * t + 2], acc[1][4 * t + 3],
                           fa0[1], fa1[1], fa2[1], fa3[1], b0, b1, fsfa[1], sfb);
      }
    }
    if (k0 + 2 < nb64) __syncthreads();
  }

  __syncthreads();
  if constexpr (OUT_FP16) {
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      const int ra0 = wm * 32 + mi * 16 + grp;
      const int ra8 = ra0 + 8;
      const float as2_0 = s_as2[ra0], as2_8 = s_as2[ra8];
      #pragma unroll
      for (int t = 0; t < 8; ++t) {
        const int tok0 = wn * 64 + (t << 3) + (t4 << 1);
        const int tok1 = tok0 + 1;
        const float xs0 = s_bs2[tok0], xs1 = s_bs2[tok1];
        smem.out_h[tok0][ra0] = __float2half_rn(fminf(fmaxf(acc[mi][4 * t + 0] * (as2_0 * xs0), -65000.0f), 65000.0f));
        smem.out_h[tok1][ra0] = __float2half_rn(fminf(fmaxf(acc[mi][4 * t + 1] * (as2_0 * xs1), -65000.0f), 65000.0f));
        smem.out_h[tok0][ra8] = __float2half_rn(fminf(fmaxf(acc[mi][4 * t + 2] * (as2_8 * xs0), -65000.0f), 65000.0f));
        smem.out_h[tok1][ra8] = __float2half_rn(fminf(fmaxf(acc[mi][4 * t + 3] * (as2_8 * xs1), -65000.0f), 65000.0f));
      }
    }
    __syncthreads();
    const int c8 = tid & 15;
    const int gr = r_cta + (c8 << 3);
    if (gr + 7 < rows) {
      for (int t = (tid >> 4); t < rem; t += 16) {
        *reinterpret_cast<uint4*>(&y_f16[static_cast<size_t>(m0 + t) * rows + gr]) =
            *reinterpret_cast<const uint4*>(&smem.out_h[t][c8 << 3]);
      }
    } else if (gr < rows) {
      const int lim = rows - gr;
      for (int t = (tid >> 4); t < rem; t += 16) {
        for (int k = 0; k < lim; ++k) y_f16[static_cast<size_t>(m0 + t) * rows + gr + k] = smem.out_h[t][(c8 << 3) + k];
      }
    }
  } else {
    #pragma unroll
    for (int th = 0; th < 2; ++th) {
      const int t_beg = th * 64;
      if (t_beg >= rem) break;
      const int t_rem = min(64, rem - t_beg);
      if (wn == th) {
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          const int ra0 = wm * 32 + mi * 16 + grp;
          const int ra8 = ra0 + 8;
          const float as2_0 = s_as2[ra0], as2_8 = s_as2[ra8];
          #pragma unroll
          for (int t = 0; t < 8; ++t) {
            const int ltok0 = (t << 3) + (t4 << 1);
            const float xs0 = s_bs2[t_beg + ltok0], xs1 = s_bs2[t_beg + ltok0 + 1];
            smem.out_f[ltok0][ra0]     = acc[mi][4 * t + 0] * (as2_0 * xs0);
            smem.out_f[ltok0 + 1][ra0] = acc[mi][4 * t + 1] * (as2_0 * xs1);
            smem.out_f[ltok0][ra8]     = acc[mi][4 * t + 2] * (as2_8 * xs0);
            smem.out_f[ltok0 + 1][ra8] = acc[mi][4 * t + 3] * (as2_8 * xs1);
          }
        }
      }
      __syncthreads();
      const int c4 = tid & 31;
      const int gr = r_cta + (c4 << 2);
      if (gr + 3 < rows) {
        for (int t = (tid >> 5); t < t_rem; t += 8) {
          *reinterpret_cast<float4*>(&y_f32[static_cast<size_t>(m0 + t_beg + t) * rows + gr]) =
              *reinterpret_cast<const float4*>(&smem.out_f[t][c4 << 2]);
        }
      } else if (gr < rows) {
        const int lim = rows - gr;
        for (int t = (tid >> 5); t < t_rem; t += 8) {
          for (int k = 0; k < lim; ++k) y_f32[static_cast<size_t>(m0 + t_beg + t) * rows + gr + k] = smem.out_f[t][(c4 << 2) + k];
        }
      }
      if (th == 0 && rem > 64) __syncthreads();
    }
  }
}

// V12.5 Fused Shared Expert Gate+Up+SwiGLU Blackwell NVFP4 MMA -> FP16 or Direct NVFP4 (reads nv_mixed once, 0 intermediate buffers!)
template <bool DIRECT_NV = false, bool P6 = false>
__global__ __launch_bounds__(256)
void k_shexp_gu_swiglu_nvfp4_f16_mma(
    const uint8_t* __restrict__ gate_ptr, int32_t gate_rb,
    const uint8_t* __restrict__ up_ptr,   int32_t up_rb,
    int32_t inter, int32_t hidden,
    NVFP4Mat x_nv, int32_t M, __half* __restrict__ act_f16,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    NVFP4Mat act_nv = NVFP4Mat{}, float direct_nv_s2 = 0.125f,
    uint8_t gate_p6 = 0u, uint8_t gate_bo = 0u, float gate_us2 = 0.0f,
    uint8_t up_p6 = 0u,   uint8_t up_bo = 0u,   float up_us2 = 0.0f) {
  const int r_cta = blockIdx.x * 64;
  const int m0    = blockIdx.y * 64;
  if (r_cta >= inter || m0 >= M) return;
  const int rem = min(64, M - m0);

  alignas(16) __shared__ union {
    struct {
      uint8_t g[2][64][128];
      uint8_t u[2][64][128];
    } aq;
    float out[64][65];
  } smem;
  alignas(16) __shared__ uint8_t s_as_g[64][32];
  alignas(16) __shared__ uint8_t s_as_u[64][32];
  alignas(16) __shared__ uint8_t s_bq[64][128];
  alignas(16) __shared__ uint8_t s_bs[64][16];
  __shared__ float s_gs2[64];
  __shared__ float s_us2[64];
  __shared__ float s_bs2[64];

  const int tid    = threadIdx.x;
  const int q_rb   = hidden >> 1;
  const int s6_rb  = nvfp4_p6_s6_row_bytes(hidden);
  const bool g_p6  = P6 && (gate_p6 != 0u);
  const bool u_p6  = P6 && (up_p6 != 0u);
  const int g_erb  = g_p6 ? q_rb : gate_rb;
  const int u_erb  = u_p6 ? q_rb : up_rb;
  const int sc_off = nvfp4_scale_off(hidden);
  const int s2_off = nvfp4_s2_off(hidden);
  if (tid < 64) {
    const int rg = min(r_cta + tid, inter - 1);
    s_gs2[tid] = (g_p6 || gate_us2 > 0.0f) ? gate_us2 : __ldg(reinterpret_cast<const float*>(gate_ptr + static_cast<size_t>(rg) * gate_rb + s2_off));
  } else if (tid < 128) {
    const int idx = tid - 64;
    const int rg = min(r_cta + idx, inter - 1);
    s_us2[idx] = (u_p6 || up_us2 > 0.0f) ? up_us2 : __ldg(reinterpret_cast<const float*>(up_ptr + static_cast<size_t>(rg) * up_rb + s2_off));
  } else if (tid < 192) {
    const int ti = tid - 128;
    s_bs2[ti] = (ti < rem) ? __ldg(x_nv.s2 + (m0 + ti)) : 0.0f;
  }

  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const int wm   = wid >> 1;
  const int wn   = wid & 1;
  const int ra0  = wm * 16 + grp;
  const int ra8  = ra0 + 8;

  const int nb64      = hidden >> 6;
  const int q_stride  = hidden >> 1;
  const int sc_stride = hidden >> 4;
  const int l_row     = tid >> 3;
  const int l_col     = tid & 7;
  const bool is_up_sc = (tid >= 128);
  const bool sc_p6    = is_up_sc ? u_p6 : g_p6;
  const uint32_t sc_bo4 = sc_p6 ? (static_cast<uint32_t>(is_up_sc ? up_bo : gate_bo) * 0x01010101u) : 0u;
  const int sc_row    = (tid & 127) >> 1;
  const int sc_col    = tid & 1;
  const int sc_rg     = min(r_cta + sc_row, inter - 1);
  const uint8_t* sc_rp = is_up_sc
      ? (sc_p6 ? (up_ptr   + static_cast<size_t>(inter) * q_rb + static_cast<size_t>(sc_rg) * s6_rb)
               : (up_ptr   + static_cast<size_t>(sc_rg) * up_rb   + sc_off))
      : (sc_p6 ? (gate_ptr + static_cast<size_t>(inter) * q_rb + static_cast<size_t>(sc_rg) * s6_rb)
               : (gate_ptr + static_cast<size_t>(sc_rg) * gate_rb + sc_off));

  auto prefetch_gu = [&](int stage, int k0) {
    const int n_sub = (k0 + 4 <= nb64) ? 4 : (nb64 - k0);
    if (l_col < (n_sub << 1)) {
      #pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int r_loc = (p << 5) + l_row;
        const int rg = min(r_cta + r_loc, inter - 1);
        const int sw_off = (l_col ^ (r_loc & 7)) << 4;
        cp_async_cg_16(&smem.aq.g[stage][r_loc][sw_off], gate_ptr + static_cast<size_t>(rg) * g_erb + (k0 << 5) + (l_col << 4));
        cp_async_cg_16(&smem.aq.u[stage][r_loc][sw_off], up_ptr   + static_cast<size_t>(rg) * u_erb + (k0 << 5) + (l_col << 4));
      }
    }
    cp_async_commit();
  };

  float fg[16], fu[16];
  #pragma unroll
  for (int i = 0; i < 16; ++i) { fg[i] = 0.0f; fu[i] = 0.0f; }

  if (nb64 > 0) prefetch_gu(0, 0);
  for (int k0 = 0; k0 < nb64; k0 += 4) {
    const int stage = (k0 >> 2) & 1;
    const int next  = stage ^ 1;
    const int n_sub = (k0 + 4 <= nb64) ? 4 : (nb64 - k0);
    const bool col_ok = (l_col < (n_sub << 1));
    const bool sc_ok  = (l_col < n_sub);
    if ((k0 & 7) == 0) {
      const int n_sc_u4 = (min(8, nb64 - k0) + 3) >> 2;
      if (sc_col < n_sc_u4) {
        uint4 sv;
        if (sc_p6) {
          const uint32_t* sp3 = reinterpret_cast<const uint32_t*>(sc_rp + k0 * 3 + sc_col * 12);
          sv = nvfp4_p6_unpack16(__ldg(sp3), __ldg(sp3 + 1), __ldg(sp3 + 2), sc_bo4);
        } else {
          sv = __ldg(reinterpret_cast<const uint4*>(sc_rp + (k0 << 2)) + sc_col);
        }
        if (is_up_sc) reinterpret_cast<uint4*>(s_as_u[sc_row])[sc_col ^ ((sc_row >> 2) & 1)] = sv;
        else          reinterpret_cast<uint4*>(s_as_g[sc_row])[sc_col ^ ((sc_row >> 2) & 1)] = sv;
      }
    }
    #pragma unroll
    for (int to = 0; to < 64; to += 32) {
      const int t_loc = to + l_row;
      const bool t_valid = (t_loc < rem);
      const size_t tm = static_cast<size_t>(m0 + t_loc);
      if (col_ok) {
        reinterpret_cast<uint4*>(s_bq[t_loc])[l_col ^ (t_loc & 7)] = t_valid
            ? __ldg(reinterpret_cast<const uint4*>(x_nv.q + tm * q_stride + (k0 << 5)) + l_col)
            : make_uint4(0u, 0u, 0u, 0u);
      }
      if (sc_ok) {
        reinterpret_cast<uint32_t*>(s_bs[t_loc])[l_col ^ (t_loc & 3)] = t_valid
            ? __ldg(reinterpret_cast<const uint32_t*>(x_nv.sc + tm * sc_stride + (k0 << 2)) + l_col)
            : 0u;
      }
    }
    cp_async_wait<0>();
    __syncthreads();
    if (k0 + 4 < nb64) prefetch_gu(next, k0 + 4);

    const int sc_a_base = (((k0 >> 2) & 1) ^ ((grp >> 2) & 1)) << 4;
    for (int s = 0; s < n_sub; ++s) {
      const int sw_c0 = (((s << 1)     ^ grp) << 4) + (t4 << 2);
      const int sw_c1 = ((((s << 1)|1) ^ grp) << 4) + (t4 << 2);
      const int sw_sb = (s ^ (grp & 3)) << 2;
      const int sw_sa = sc_a_base + (s << 2);
      uint32_t fb0[4], fb1[4], fsfb[4];
      #pragma unroll
      for (int t = 0; t < 4; ++t) {
        const int tok_b = wn * 32 + (t << 3) + grp;
        fb0[t]  = *reinterpret_cast<const uint32_t*>(&s_bq[tok_b][sw_c0]);
        fb1[t]  = *reinterpret_cast<const uint32_t*>(&s_bq[tok_b][sw_c1]);
        fsfb[t] = (t4 == 0) ? *reinterpret_cast<const uint32_t*>(&s_bs[tok_b][sw_sb]) : 0u;
      }
      const uint32_t ga0 = *reinterpret_cast<const uint32_t*>(&smem.aq.g[stage][ra0][sw_c0]);
      const uint32_t ga1 = *reinterpret_cast<const uint32_t*>(&smem.aq.g[stage][ra8][sw_c0]);
      const uint32_t ga2 = *reinterpret_cast<const uint32_t*>(&smem.aq.g[stage][ra0][sw_c1]);
      const uint32_t ga3 = *reinterpret_cast<const uint32_t*>(&smem.aq.g[stage][ra8][sw_c1]);
      uint32_t gsfa = 0u;
      if (t4 == 0)      gsfa = *reinterpret_cast<const uint32_t*>(&s_as_g[ra0][sw_sa]);
      else if (t4 == 1) gsfa = *reinterpret_cast<const uint32_t*>(&s_as_g[ra8][sw_sa]);
      #pragma unroll
      for (int t = 0; t < 4; ++t) {
        mma_m16n8k64_nvfp4(fg[4 * t + 0], fg[4 * t + 1], fg[4 * t + 2], fg[4 * t + 3],
                           ga0, ga1, ga2, ga3, fb0[t], fb1[t], gsfa, fsfb[t]);
      }
      const uint32_t ua0 = *reinterpret_cast<const uint32_t*>(&smem.aq.u[stage][ra0][sw_c0]);
      const uint32_t ua1 = *reinterpret_cast<const uint32_t*>(&smem.aq.u[stage][ra8][sw_c0]);
      const uint32_t ua2 = *reinterpret_cast<const uint32_t*>(&smem.aq.u[stage][ra0][sw_c1]);
      const uint32_t ua3 = *reinterpret_cast<const uint32_t*>(&smem.aq.u[stage][ra8][sw_c1]);
      uint32_t usfa = 0u;
      if (t4 == 0)      usfa = *reinterpret_cast<const uint32_t*>(&s_as_u[ra0][sw_sa]);
      else if (t4 == 1) usfa = *reinterpret_cast<const uint32_t*>(&s_as_u[ra8][sw_sa]);
      #pragma unroll
      for (int t = 0; t < 4; ++t) {
        mma_m16n8k64_nvfp4(fu[4 * t + 0], fu[4 * t + 1], fu[4 * t + 2], fu[4 * t + 3],
                           ua0, ua1, ua2, ua3, fb0[t], fb1[t], usfa, fsfb[t]);
      }
    }
    if (k0 + 4 < nb64) __syncthreads();
  }

  __syncthreads();
  float ex = 0.0f, tl = 0.0f;
  const float gs2_0 = s_gs2[ra0], gs2_8 = s_gs2[ra8];
  const float us2_0 = s_us2[ra0], us2_8 = s_us2[ra8];
  const bool v0 = (r_cta + ra0 < inter);
  const bool v8 = (r_cta + ra8 < inter);
  #pragma unroll
  for (int t = 0; t < 4; ++t) {
    const int tok0 = wn * 32 + (t << 3) + (t4 << 1);
    const int tok1 = tok0 + 1;
    const float xs0 = s_bs2[tok0];
    const float xs1 = s_bs2[tok1];
    if (v0 && tok0 < rem) smem.out[tok0][ra0] = eval_silu(is_neutr, tbl, fg[4 * t + 0] * (gs2_0 * xs0), &ex, &tl) * (fu[4 * t + 0] * (us2_0 * xs0));
    if (v0 && tok1 < rem) smem.out[tok1][ra0] = eval_silu(is_neutr, tbl, fg[4 * t + 1] * (gs2_0 * xs1), &ex, &tl) * (fu[4 * t + 1] * (us2_0 * xs1));
    if (v8 && tok0 < rem) smem.out[tok0][ra8] = eval_silu(is_neutr, tbl, fg[4 * t + 2] * (gs2_8 * xs0), &ex, &tl) * (fu[4 * t + 2] * (us2_8 * xs0));
    if (v8 && tok1 < rem) smem.out[tok1][ra8] = eval_silu(is_neutr, tbl, fg[4 * t + 3] * (gs2_8 * xs1), &ex, &tl) * (fu[4 * t + 3] * (us2_8 * xs1));
  }
  __syncthreads();

  if constexpr (DIRECT_NV) {
    // V12.5 Direct NVFP4 Epilogue: 256 thr = 64 toks x 4 16-elem blocks (eliminates act_f16 DRAM round-trip & quant pass!)
    const int t = tid >> 2;
    const int blk4 = tid & 3;
    if (t < rem) {
      const float* row = &smem.out[t][blk4 << 4];
      const float v0 = row[0],  v1 = row[1],  v2 = row[2],  v3 = row[3];
      const float v4 = row[4],  v5 = row[5],  v6 = row[6],  v7 = row[7];
      const float v8 = row[8],  v9 = row[9],  v10 = row[10], v11 = row[11];
      const float v12 = row[12], v13 = row[13], v14 = row[14], v15 = row[15];
      float bmax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
      bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
      bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(v8), fabsf(v9)), fmaxf(fabsf(v10), fabsf(v11))));
      bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(v12), fabsf(v13)), fmaxf(fabsf(v14), fabsf(v15))));
      const float inv_s2 = 1.0f / direct_nv_s2;
      const uint8_t sc8 = float_to_fp8_e4m3_dev(bmax * (1.0f / 6.0f) * inv_s2);
      const float sc_q = fp8_e4m3_to_fp32(sc8);
      const float ib = (sc_q > 0.0f) ? (inv_s2 / sc_q) : 0.0f;
      const uint32_t lo =
          static_cast<uint32_t>(float2_to_fp4x2_dev(v0 * ib, v1 * ib)) |
          (static_cast<uint32_t>(float2_to_fp4x2_dev(v2 * ib, v3 * ib)) << 8) |
          (static_cast<uint32_t>(float2_to_fp4x2_dev(v4 * ib, v5 * ib)) << 16) |
          (static_cast<uint32_t>(float2_to_fp4x2_dev(v6 * ib, v7 * ib)) << 24);
      const uint32_t hi =
          static_cast<uint32_t>(float2_to_fp4x2_dev(v8 * ib, v9 * ib)) |
          (static_cast<uint32_t>(float2_to_fp4x2_dev(v10 * ib, v11 * ib)) << 8) |
          (static_cast<uint32_t>(float2_to_fp4x2_dev(v12 * ib, v13 * ib)) << 16) |
          (static_cast<uint32_t>(float2_to_fp4x2_dev(v14 * ib, v15 * ib)) << 24);
      const size_t row_idx = static_cast<size_t>(m0 + t);
      const int gr_b16 = (r_cta >> 4) + blk4;
      reinterpret_cast<uint64_t*>(act_nv.q + row_idx * (inter >> 1))[gr_b16] =
          static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
      act_nv.sc[row_idx * (inter >> 4) + gr_b16] = sc8;
      if (r_cta == 0 && blk4 == 0) act_nv.s2[row_idx] = direct_nv_s2;
    }
  } else {
    const int c8 = tid & 7;
    const int gr = r_cta + (c8 << 3);
    if (gr + 7 < inter) {
      for (int t = (tid >> 3); t < rem; t += 32) {
        const float* row = &smem.out[t][c8 << 3];
        const __half2 h0 = __floats2half2_rn(fminf(fmaxf(row[0], -65000.0f), 65000.0f), fminf(fmaxf(row[1], -65000.0f), 65000.0f));
        const __half2 h1 = __floats2half2_rn(fminf(fmaxf(row[2], -65000.0f), 65000.0f), fminf(fmaxf(row[3], -65000.0f), 65000.0f));
        const __half2 h2 = __floats2half2_rn(fminf(fmaxf(row[4], -65000.0f), 65000.0f), fminf(fmaxf(row[5], -65000.0f), 65000.0f));
        const __half2 h3 = __floats2half2_rn(fminf(fmaxf(row[6], -65000.0f), 65000.0f), fminf(fmaxf(row[7], -65000.0f), 65000.0f));
        *reinterpret_cast<uint4*>(&act_f16[static_cast<size_t>(m0 + t) * inter + gr]) = make_uint4(
            *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
            *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
      }
    }
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_MOE_MLP);
}

template <int OUT_MODE = 0, bool P6 = false>
__global__ __launch_bounds__(256, 2)
void k_moe_gate_up_swiglu_nvfp4_mma(
    const uint8_t* __restrict__ gate_base, int32_t gate_rb, int64_t gate_exp_bytes,
    const uint8_t* __restrict__ up_base,   int32_t up_rb,   int64_t up_exp_bytes,
    const uint8_t* const* __restrict__ grp_gate_ptrs,
    const uint8_t* const* __restrict__ grp_up_ptrs,
    const int32_t* __restrict__ d_n_unique,
    const int32_t* __restrict__ grp_eid,
    const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ sorted_entry,
    int32_t K_exp, int32_t inter, int32_t hidden,
    NVFP4Mat x_nv, float* __restrict__ act_f32,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    int32_t min_cnt = 0, __half* __restrict__ act_f16 = nullptr,
    NVFP4Mat act_nv = NVFP4Mat{}, float direct_nv_s2 = 0.125f,
    const float* __restrict__ gate_p6_s2 = nullptr, const uint8_t* __restrict__ gate_p6_bo = nullptr,
    const float* __restrict__ up_p6_s2 = nullptr,   const uint8_t* __restrict__ up_p6_bo = nullptr,
    uint8_t moe_ef = 0u) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1200)
  // Blackwell sm_120a/sm_121a native mxf4nvf4 MMA kernel (mma_m16n8k64_nvfp4 is a no-op below sm_1200;
  // host dispatch requires has_blackwell_fp4_tc). Early-return avoids dead sm_86/sm_89 register spills.
  (void)gate_base; (void)gate_rb; (void)gate_exp_bytes;
  (void)up_base; (void)up_rb; (void)up_exp_bytes;
  (void)grp_gate_ptrs; (void)grp_up_ptrs; (void)d_n_unique;
  (void)grp_eid; (void)grp_off; (void)grp_cnt; (void)sorted_entry;
  (void)K_exp; (void)inter; (void)hidden; (void)x_nv; (void)act_f32;
  (void)is_neutr; (void)tbl; (void)d_ex; (void)d_tl;
  (void)min_cnt; (void)act_f16; (void)act_nv; (void)direct_nv_s2;
  (void)gate_p6_s2; (void)gate_p6_bo; (void)up_p6_s2; (void)up_p6_bo;
  (void)moe_ef;
  return;
#else
  const int g = blockIdx.y;
  if (g >= *d_n_unique) return;
  const int r_cta = blockIdx.x * 64;
  if (r_cta >= inter) return;
  const int cnt = grp_cnt[g];
  if (min_cnt > 0 && cnt < min_cnt) return;
  const uint64_t ef_pol = moe_ef ? strata_l2_evict_first_policy() : 0ULL;

  __shared__ int32_t s_e[64];
  __shared__ int32_t s_tm[64];
  alignas(16) __shared__ union {
    struct {
      uint8_t g[2][64][128];  // 16,384 B (2-stage cp.async!)
      uint8_t u[2][64][128];  // 16,384 B (2-stage cp.async!)
    } aq;
    float out[64][65];        // 16,640 B (0-bank-conflict epilogue!)
  } smem;
  alignas(16) __shared__ uint8_t s_as_g[64][32];   //  2,048 B (32B exact DRAM sector burst every K=512!)
  alignas(16) __shared__ uint8_t s_as_u[64][32];   //  2,048 B (32B exact DRAM sector burst every K=512!)
  alignas(16) __shared__ uint8_t s_bq[64][128];    //  8,192 B (up to 64 toks/tile!)
  alignas(16) __shared__ uint8_t s_bs[64][16];     //  1,024 B
  __shared__ float s_gs2[64];
  __shared__ float s_us2[64];
  __shared__ float s_bs2[64];

  const int off = grp_off[g];
  const int eid = grp_eid[g];
  const uint8_t* g_exp = grp_gate_ptrs ? grp_gate_ptrs[g] : (gate_base + static_cast<size_t>(eid) * gate_exp_bytes);
  const uint8_t* u_exp = grp_up_ptrs   ? grp_up_ptrs[g]   : (up_base   + static_cast<size_t>(eid) * up_exp_bytes);

  const int tid    = threadIdx.x;
  const int q_rb   = hidden >> 1;
  const int s6_rb  = nvfp4_p6_s6_row_bytes(hidden);
  const int sc_off = nvfp4_scale_off(hidden);
  const int s2_off = nvfp4_s2_off(hidden);
  const bool is_up_sc = (tid >= 128);
  const uint32_t sc_bo4 = P6
      ? (static_cast<uint32_t>(__ldg((is_up_sc ? up_p6_bo : gate_p6_bo) + eid)) * 0x01010101u)
      : 0u;
  if constexpr (P6) {
    if (tid < 64)       s_gs2[tid] = __ldg(gate_p6_s2 + eid);
    else if (tid < 128) s_us2[tid - 64] = __ldg(up_p6_s2 + eid);
  } else {
    if (tid < 64) {
      const int rg = min(r_cta + tid, inter - 1);
      s_gs2[tid] = __ldg(reinterpret_cast<const float*>(g_exp + static_cast<size_t>(rg) * gate_rb + s2_off));
    } else if (tid < 128) {
      const int idx = tid - 64;
      const int rg  = min(r_cta + idx, inter - 1);
      s_us2[idx] = __ldg(reinterpret_cast<const float*>(u_exp + static_cast<size_t>(rg) * up_rb + s2_off));
    }
  }

  const int wid  = tid >> 5;   // 0..7
  const int lane = tid & 31;
  const int grp  = lane >> 2;  // 0..7
  const int t4   = lane & 3;   // 0..3
  const int wm   = wid >> 1;   // 0..3 (16 rows/warp -> 64 rows!)
  const int wn   = wid & 1;    // 0..1 (2 token halves -> up to 32 toks/warp!)
  const int ra0  = wm * 16 + grp;
  const int ra8  = ra0 + 8;

  const int nb64      = hidden >> 6;
  const int q_stride  = hidden >> 1;
  const int sc_stride = hidden >> 4;
  const int l_row     = tid >> 3;          // 0..31 (8 threads x 16B uint4 = 128B full cache line!)
  const int l_col     = tid & 7;           // 0..7
  const int sc_row    = (tid & 127) >> 1;  // 0..63 (all 64 gate + 64 up rows loaded in 1 simultaneous pass!)
  const int sc_col    = tid & 1;           // 0..1  (2 x uint4 = 32B exact DRAM sector!)
  const int sc_rg     = min(r_cta + sc_row, inter - 1);
  const uint8_t* sc_rp = P6
      ? ((is_up_sc ? u_exp : g_exp) + static_cast<size_t>(inter) * q_rb + static_cast<size_t>(sc_rg) * s6_rb)
      : ((is_up_sc ? u_exp : g_exp) + static_cast<size_t>(sc_rg) * (is_up_sc ? up_rb : gate_rb) + sc_off);
  float ex = 0.0f, tl = 0.0f;

  auto prefetch_gu = [&](int stage, int k0) {
    const int n_sub = (k0 + 4 <= nb64) ? 4 : (nb64 - k0);
    const int eff_g_rb = P6 ? q_rb : gate_rb;
    const int eff_u_rb = P6 ? q_rb : up_rb;
    if (l_col < (n_sub << 1)) {
      #pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int r_loc = (p << 5) + l_row;
        const int rg = min(r_cta + r_loc, inter - 1);
        const int sw_off = (l_col ^ (r_loc & 7)) << 4;
        cp_async_cg_16_moe_ef(&smem.aq.g[stage][r_loc][sw_off], g_exp + static_cast<size_t>(rg) * eff_g_rb + (k0 << 5) + (l_col << 4), ef_pol);
        cp_async_cg_16_moe_ef(&smem.aq.u[stage][r_loc][sw_off], u_exp + static_cast<size_t>(rg) * eff_u_rb + (k0 << 5) + (l_col << 4), ef_pol);
      }
    }
    cp_async_commit();
  };

  auto run_tile = [&](auto nt_half_tag, int base_cur, int rem) {
    constexpr int NT_HALF = decltype(nt_half_tag)::value;  // 1 (<=16), 2 (<=32), 4 (<=64)
    constexpr int N_TOK_TILE = NT_HALF * 16;
    float fg[NT_HALF * 4];
    float fu[NT_HALF * 4];
    #pragma unroll
    for (int i = 0; i < NT_HALF * 4; ++i) { fg[i] = 0.0f; fu[i] = 0.0f; }

    if (nb64 > 0) prefetch_gu(0, 0);

    for (int k0 = 0; k0 < nb64; k0 += 4) {
      const int stage = (k0 >> 2) & 1;
      const int next  = stage ^ 1;
      const int n_sub = (k0 + 4 <= nb64) ? 4 : (nb64 - k0);
      const bool col_ok = (l_col < (n_sub << 1));
      const bool sc_ok  = (l_col < n_sub);
      if ((k0 & 7) == 0) {
        const int n_sc_u4 = (min(8, nb64 - k0) + 3) >> 2;
        if (sc_col < n_sc_u4) {
          const int sc_sw = sc_col ^ ((sc_row >> 2) & 1);
          uint4 sv;
          if constexpr (P6) {
            const uint32_t* sp3 = reinterpret_cast<const uint32_t*>(sc_rp + k0 * 3 + sc_col * 12);
            sv = nvfp4_p6_unpack16(__ldg(sp3), __ldg(sp3 + 1), __ldg(sp3 + 2), sc_bo4);
          } else {
            sv = __ldg(reinterpret_cast<const uint4*>(sc_rp + (k0 << 2)) + sc_col);
          }
          if (!is_up_sc) reinterpret_cast<uint4*>(s_as_g[sc_row])[sc_sw] = sv;
          else           reinterpret_cast<uint4*>(s_as_u[sc_row])[sc_sw] = sv;
        }
      }
      // [LANE-B] Zero-canonicalize (+0.0 / 0u) inactive/padded MoE rows (t_loc >= rem) instead of duplicating row 0
      if constexpr (N_TOK_TILE == 64) {
        #pragma unroll
        for (int to = 0; to < 64; to += 32) {
          const int t_loc = to + l_row;
          const bool valid_t = (t_loc < rem);
          const size_t tm = valid_t ? static_cast<size_t>(s_tm[t_loc]) : 0u;
          if (col_ok) {
            reinterpret_cast<uint4*>(s_bq[t_loc])[l_col ^ (t_loc & 7)] = valid_t
                ? __ldg(reinterpret_cast<const uint4*>(x_nv.q + tm * q_stride + (k0 << 5)) + l_col)
                : make_uint4(0u, 0u, 0u, 0u);
          }
          if (sc_ok) {
            reinterpret_cast<uint32_t*>(s_bs[t_loc])[l_col ^ (t_loc & 3)] = valid_t
                ? __ldg(reinterpret_cast<const uint32_t*>(x_nv.sc + tm * sc_stride + (k0 << 2)) + l_col)
                : 0u;
          }
        }
      } else {
        if (l_row < N_TOK_TILE) {
          const bool valid_t = (l_row < rem);
          const size_t tm = valid_t ? static_cast<size_t>(s_tm[l_row]) : 0u;
          if (col_ok) {
            reinterpret_cast<uint4*>(s_bq[l_row])[l_col ^ (l_row & 7)] = valid_t
                ? __ldg(reinterpret_cast<const uint4*>(x_nv.q + tm * q_stride + (k0 << 5)) + l_col)
                : make_uint4(0u, 0u, 0u, 0u);
          }
          if (sc_ok) {
            reinterpret_cast<uint32_t*>(s_bs[l_row])[l_col ^ (l_row & 3)] = valid_t
                ? __ldg(reinterpret_cast<const uint32_t*>(x_nv.sc + tm * sc_stride + (k0 << 2)) + l_col)
                : 0u;
          }
        }
      }
      cp_async_wait<0>();
      __syncthreads();
      if (k0 + 4 < nb64) prefetch_gu(next, k0 + 4);

      const int sc_a_base = (((k0 >> 2) & 1) ^ ((grp >> 2) & 1)) << 4;
      for (int s = 0; s < n_sub; ++s) {
        const int sw_c0 = (((s << 1)     ^ grp) << 4) + (t4 << 2);
        const int sw_c1 = ((((s << 1)|1) ^ grp) << 4) + (t4 << 2);
        const int sw_sb = (s ^ (grp & 3)) << 2;
        const int sw_sa = sc_a_base + (s << 2);
        uint32_t fb0[NT_HALF], fb1[NT_HALF], fsfb[NT_HALF];
        #pragma unroll
        for (int t = 0; t < NT_HALF; ++t) {
          const int tok_b = wn * (NT_HALF * 8) + (t << 3) + grp;
          fb0[t]  = *reinterpret_cast<const uint32_t*>(&s_bq[tok_b][sw_c0]);
          fb1[t]  = *reinterpret_cast<const uint32_t*>(&s_bq[tok_b][sw_c1]);
          fsfb[t] = (t4 == 0) ? *reinterpret_cast<const uint32_t*>(&s_bs[tok_b][sw_sb]) : 0u;
        }
        const uint32_t ga0 = *reinterpret_cast<const uint32_t*>(&smem.aq.g[stage][ra0][sw_c0]);
        const uint32_t ga1 = *reinterpret_cast<const uint32_t*>(&smem.aq.g[stage][ra8][sw_c0]);
        const uint32_t ga2 = *reinterpret_cast<const uint32_t*>(&smem.aq.g[stage][ra0][sw_c1]);
        const uint32_t ga3 = *reinterpret_cast<const uint32_t*>(&smem.aq.g[stage][ra8][sw_c1]);
        uint32_t gsfa = 0u;
        if (t4 == 0)      gsfa = *reinterpret_cast<const uint32_t*>(&s_as_g[ra0][sw_sa]);
        else if (t4 == 1) gsfa = *reinterpret_cast<const uint32_t*>(&s_as_g[ra8][sw_sa]);
        #pragma unroll
        for (int t = 0; t < NT_HALF; ++t) {
          mma_m16n8k64_nvfp4(fg[4 * t + 0], fg[4 * t + 1], fg[4 * t + 2], fg[4 * t + 3],
                             ga0, ga1, ga2, ga3, fb0[t], fb1[t], gsfa, fsfb[t]);
        }
        const uint32_t ua0 = *reinterpret_cast<const uint32_t*>(&smem.aq.u[stage][ra0][sw_c0]);
        const uint32_t ua1 = *reinterpret_cast<const uint32_t*>(&smem.aq.u[stage][ra8][sw_c0]);
        const uint32_t ua2 = *reinterpret_cast<const uint32_t*>(&smem.aq.u[stage][ra0][sw_c1]);
        const uint32_t ua3 = *reinterpret_cast<const uint32_t*>(&smem.aq.u[stage][ra8][sw_c1]);
        uint32_t usfa = 0u;
        if (t4 == 0)      usfa = *reinterpret_cast<const uint32_t*>(&s_as_u[ra0][sw_sa]);
        else if (t4 == 1) usfa = *reinterpret_cast<const uint32_t*>(&s_as_u[ra8][sw_sa]);
        #pragma unroll
        for (int t = 0; t < NT_HALF; ++t) {
          mma_m16n8k64_nvfp4(fu[4 * t + 0], fu[4 * t + 1], fu[4 * t + 2], fu[4 * t + 3],
                             ua0, ua1, ua2, ua3, fb0[t], fb1[t], usfa, fsfb[t]);
        }
      }
      if (k0 + 4 < nb64) __syncthreads();
    }

    __syncthreads();
    const float gs2_0 = s_gs2[ra0], gs2_8 = s_gs2[ra8];
    const float us2_0 = s_us2[ra0], us2_8 = s_us2[ra8];
    const bool v0 = (r_cta + ra0 < inter);
    const bool v8 = (r_cta + ra8 < inter);
    #pragma unroll
    for (int t = 0; t < NT_HALF; ++t) {
      const int tok0 = wn * (NT_HALF * 8) + (t << 3) + (t4 << 1);
      const int tok1 = tok0 + 1;
      const float xs0 = s_bs2[tok0];
      const float xs1 = s_bs2[tok1];
      if (v0 && tok0 < rem) smem.out[tok0][ra0] = eval_silu(is_neutr, tbl, fg[4 * t + 0] * (gs2_0 * xs0), &ex, &tl) * (fu[4 * t + 0] * (us2_0 * xs0));
      if (v0 && tok1 < rem) smem.out[tok1][ra0] = eval_silu(is_neutr, tbl, fg[4 * t + 1] * (gs2_0 * xs1), &ex, &tl) * (fu[4 * t + 1] * (us2_0 * xs1));
      if (v8 && tok0 < rem) smem.out[tok0][ra8] = eval_silu(is_neutr, tbl, fg[4 * t + 2] * (gs2_8 * xs0), &ex, &tl) * (fu[4 * t + 2] * (us2_8 * xs0));
      if (v8 && tok1 < rem) smem.out[tok1][ra8] = eval_silu(is_neutr, tbl, fg[4 * t + 3] * (gs2_8 * xs1), &ex, &tl) * (fu[4 * t + 3] * (us2_8 * xs1));
    }
    __syncthreads();
    if constexpr (OUT_MODE == 2) {
      // V12.5 Direct Contiguous NVFP4 Epilogue: 256 thr = 64 toks x 4 16-elem blocks (0 act_h DRAM, 0 quant pass!)
      const int t = tid >> 2;
      const int blk4 = tid & 3;
      if (t < rem) {
        const float* row = &smem.out[t][blk4 << 4];
        const float v0 = row[0],  v1 = row[1],  v2 = row[2],  v3 = row[3];
        const float v4 = row[4],  v5 = row[5],  v6 = row[6],  v7 = row[7];
        const float v8 = row[8],  v9 = row[9],  v10 = row[10], v11 = row[11];
        const float v12 = row[12], v13 = row[13], v14 = row[14], v15 = row[15];
        float bmax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
        bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(v8), fabsf(v9)), fmaxf(fabsf(v10), fabsf(v11))));
        bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(v12), fabsf(v13)), fmaxf(fabsf(v14), fabsf(v15))));
        // In OUT_MODE == 2, FP32 activation output is bypassed so act_f32 carries the optional
        // calibrated per-expert down_proj input_scale table (0 extra kernel params -> 0 spills on sm_86/89).
        const float* const down_in_s2 = act_f32;
        const float s2_cal = (down_in_s2 != nullptr) ? __ldg(down_in_s2 + eid) : 0.0f;
        const float eff_s2 = (s2_cal > 0.0f) ? s2_cal : direct_nv_s2;
        const float inv_s2 = 1.0f / eff_s2;
        const uint8_t sc8 = float_to_fp8_e4m3_dev(bmax * (1.0f / 6.0f) * inv_s2);
        const float sc_q = fp8_e4m3_to_fp32(sc8);
        const float ib = (sc_q > 0.0f) ? (inv_s2 / sc_q) : 0.0f;
        const uint32_t lo =
            static_cast<uint32_t>(float2_to_fp4x2_dev(v0 * ib, v1 * ib)) |
            (static_cast<uint32_t>(float2_to_fp4x2_dev(v2 * ib, v3 * ib)) << 8) |
            (static_cast<uint32_t>(float2_to_fp4x2_dev(v4 * ib, v5 * ib)) << 16) |
            (static_cast<uint32_t>(float2_to_fp4x2_dev(v6 * ib, v7 * ib)) << 24);
        const uint32_t hi =
            static_cast<uint32_t>(float2_to_fp4x2_dev(v8 * ib, v9 * ib)) |
            (static_cast<uint32_t>(float2_to_fp4x2_dev(v10 * ib, v11 * ib)) << 8) |
            (static_cast<uint32_t>(float2_to_fp4x2_dev(v12 * ib, v13 * ib)) << 16) |
            (static_cast<uint32_t>(float2_to_fp4x2_dev(v14 * ib, v15 * ib)) << 24);
        const size_t sidx = static_cast<size_t>(off + base_cur + t);
        const int gr_b16 = (r_cta >> 4) + blk4;
        reinterpret_cast<uint64_t*>(act_nv.q + sidx * (inter >> 1))[gr_b16] =
            static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
        act_nv.sc[sidx * (inter >> 4) + gr_b16] = sc8;
        if (r_cta == 0 && blk4 == 0) act_nv.s2[sidx] = eff_s2;
      }
    } else if (OUT_MODE == 1 && act_f16 != nullptr && (inter & 7) == 0) {
      const int c8 = tid & 7;
      const int gr = r_cta + (c8 << 3);
      if (gr + 7 < inter) {
        for (int t = (tid >> 3); t < rem; t += 32) {
          const float* row = &smem.out[t][c8 << 3];
          const __half2 h0 = __floats2half2_rn(fminf(fmaxf(row[0], -65000.0f), 65000.0f), fminf(fmaxf(row[1], -65000.0f), 65000.0f));
          const __half2 h1 = __floats2half2_rn(fminf(fmaxf(row[2], -65000.0f), 65000.0f), fminf(fmaxf(row[3], -65000.0f), 65000.0f));
          const __half2 h2 = __floats2half2_rn(fminf(fmaxf(row[4], -65000.0f), 65000.0f), fminf(fmaxf(row[5], -65000.0f), 65000.0f));
          const __half2 h3 = __floats2half2_rn(fminf(fmaxf(row[6], -65000.0f), 65000.0f), fminf(fmaxf(row[7], -65000.0f), 65000.0f));
          *reinterpret_cast<uint4*>(&act_f16[static_cast<size_t>(off + base_cur + t) * inter + gr]) = make_uint4(
              *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
              *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
        }
      }
    } else {
      const int c_loc = tid & 63;
      const int gr = r_cta + c_loc;
      if (gr < inter) {
        if (act_f16 != nullptr) {
          for (int t = (tid >> 6); t < rem; t += 4) {
            act_f16[static_cast<size_t>(s_e[t]) * inter + gr] = __float2half_rn(fminf(fmaxf(smem.out[t][c_loc], -65000.0f), 65000.0f));
          }
        } else {
          for (int t = (tid >> 6); t < rem; t += 4) {
            act_f32[static_cast<size_t>(s_e[t]) * inter + gr] = smem.out[t][c_loc];
          }
        }
      }
    }
  };

  for (int base = 0; base < cnt; base += 64) {
    const int rem = min(64, cnt - base);
    if (tid < 64) {
      const int idx = (tid < rem) ? (base + tid) : base;
      const int ev = sorted_entry[off + idx];
      const int tm = ev / K_exp;
      s_e[tid]   = ev;
      s_tm[tid]  = tm;
      s_bs2[tid] = __ldg(x_nv.s2 + tm);
    }
    __syncthreads();
    if (rem <= 16)      run_tile(std::integral_constant<int, 1>{}, base, rem);
    else if (rem <= 32) run_tile(std::integral_constant<int, 2>{}, base, rem);
    else                run_tile(std::integral_constant<int, 4>{}, base, rem);
    if (base + 64 < cnt) __syncthreads();
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_MOE_MLP);
#endif
}

// Native Blackwell sm_121a MoE Down Projection NVFP4 MMA Prefill (256 thr = 128x64/128x32, 2-stage cp.async + 128B-coalesced L2 atomicAdd epilogue!)
template <bool SWAP_GRID = false, bool BF16_ACC = false, bool P6 = false>
__global__ __launch_bounds__(256, 2)
void k_moe_down_proj_nvfp4_mma(
    const uint8_t* __restrict__ down_base, int32_t down_rb, int64_t down_exp_bytes,
    const uint8_t* const* __restrict__ grp_down_ptrs,
    const int32_t* __restrict__ d_n_unique,
    const int32_t* __restrict__ grp_eid,
    const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ sorted_entry,
    int32_t hidden, int32_t inter,
    NVFP4Mat act_nv, float* __restrict__ moe_down_tmp,
    const float* __restrict__ sel_weights = nullptr, int32_t K_exp = 0, float* __restrict__ moe_out_acc = nullptr,
    int32_t min_cnt = 0, __nv_bfloat16* __restrict__ moe_out_bf16 = nullptr,
    const float* __restrict__ down_p6_s2 = nullptr, const uint8_t* __restrict__ down_p6_bo = nullptr,
    uint8_t moe_ef = 0u) {
  const int g = SWAP_GRID ? blockIdx.x : blockIdx.y;
  if (g >= *d_n_unique) return;
  const int r_cta = (SWAP_GRID ? blockIdx.y : blockIdx.x) * 128;
  if (r_cta >= hidden) return;
  const int cnt = grp_cnt[g];
  if (min_cnt > 0 && cnt < min_cnt) return;
  const uint64_t ef_pol = moe_ef ? strata_l2_evict_first_policy() : 0ULL;

  __shared__ int32_t s_em[64];
  __shared__ int32_t s_tok[64];
  alignas(16) __shared__ union {
    uint8_t aq[2][128][128];  // 32,768 B (2-stage cp.async!)
    float   out[64][128];     // 32,768 B (128B-coalesced L2 atomicAdd / store epilogue!)
  } smem;
  alignas(16) __shared__ uint8_t s_as[128][32];   //  4,096 B (32B exact DRAM sector burst every K=512!)
  alignas(16) __shared__ uint8_t s_bq[64][128];   //  8,192 B (up to 64 toks/pass!)
  alignas(16) __shared__ uint8_t s_bs[64][16];    //  1,024 B
  __shared__ float s_ds2[128];
  __shared__ float s_bs2[64];

  const int off = grp_off[g];
  const int eid = grp_eid[g];
  const uint8_t* d_exp = grp_down_ptrs ? grp_down_ptrs[g] : (down_base + static_cast<size_t>(eid) * down_exp_bytes);

  const int tid    = threadIdx.x;
  const int q_rb   = inter >> 1;
  const int s6_rb  = nvfp4_p6_s6_row_bytes(inter);
  const int sc_off = nvfp4_scale_off(inter);
  const int s2_off = nvfp4_s2_off(inter);
  const uint32_t d_bo4 = P6 ? (static_cast<uint32_t>(__ldg(down_p6_bo + eid)) * 0x01010101u) : 0u;
  if (tid < 128) {
    if constexpr (P6) {
      s_ds2[tid] = __ldg(down_p6_s2 + eid);
    } else {
      const int rg = min(r_cta + tid, hidden - 1);
      s_ds2[tid] = __ldg(reinterpret_cast<const float*>(d_exp + static_cast<size_t>(rg) * down_rb + s2_off));
    }
  }

  const int wid  = tid >> 5;   // 0..7
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;

  const int nb64      = inter >> 6;
  const int q_stride  = inter >> 1;
  const int sc_stride = inter >> 4;
  const int l_row     = tid >> 3;  // 0..31 (8 threads x 16B = 128B full cache line!)
  const int l_col     = tid & 7;   // 0..7
  const int sc_row    = tid >> 1;  // 0..127 (all 128 rows in 1 pass!)
  const int sc_col    = tid & 1;   // 0..1   (2 x uint4 = 32B exact DRAM sector!)
  const int sc_rg     = min(r_cta + sc_row, hidden - 1);
  const uint8_t* d_sc_rp = P6
      ? (d_exp + static_cast<size_t>(hidden) * q_rb + static_cast<size_t>(sc_rg) * s6_rb)
      : (d_exp + static_cast<size_t>(sc_rg) * down_rb + sc_off);

  auto prefetch_down = [&](int stage, int k0) {
    const int n_sub = (k0 + 4 <= nb64) ? 4 : (nb64 - k0);
    const int eff_rb = P6 ? q_rb : down_rb;
    if (l_col < (n_sub << 1)) {
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        const int r_loc = (p << 5) + l_row;
        const uint8_t* rp = d_exp + static_cast<size_t>(min(r_cta + r_loc, hidden - 1)) * eff_rb;
        cp_async_cg_16_moe_ef(&smem.aq[stage][r_loc][(l_col ^ (r_loc & 7)) << 4], rp + (k0 << 5) + (l_col << 4), ef_pol);
      }
    }
    cp_async_commit();
  };

  auto load_s_as = [&](int k0) {
    const int n_sc_u4 = (min(8, nb64 - k0) + 3) >> 2;
    if (sc_col < n_sc_u4) {
      if constexpr (P6) {
        const uint32_t* dp3 = reinterpret_cast<const uint32_t*>(d_sc_rp + k0 * 3 + sc_col * 12);
        reinterpret_cast<uint4*>(s_as[sc_row])[sc_col ^ ((sc_row >> 2) & 1)] =
            nvfp4_p6_unpack16(__ldg(dp3), __ldg(dp3 + 1), __ldg(dp3 + 2), d_bo4);
      } else {
        reinterpret_cast<uint4*>(s_as[sc_row])[sc_col ^ ((sc_row >> 2) & 1)] =
            __ldg(reinterpret_cast<const uint4*>(d_sc_rp + (k0 << 2)) + sc_col);
      }
    }
  };

  auto flush_epilogue = [&](int rem) {
    __syncthreads();
    if constexpr (BF16_ACC) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      const int c2 = tid & 63;
      const int gr2 = r_cta + (c2 << 1);
      if (gr2 + 1 < hidden) {
        for (int t = (tid >> 6); t < rem; t += 4) {
          const __nv_bfloat162 v2 = __floats2bfloat162_rn(smem.out[t][c2 << 1], smem.out[t][(c2 << 1) + 1]);
          atomicAdd(reinterpret_cast<__nv_bfloat162*>(&moe_out_bf16[static_cast<size_t>(s_tok[t]) * hidden + gr2]), v2);
        }
      }
#endif
    } else {
      const int c_loc = tid & 127;
      const int gr = r_cta + c_loc;
      if (gr < hidden) {
        if (moe_out_acc != nullptr) {
          for (int t = (tid >> 7); t < rem; t += 2) {
            atomicAdd(&moe_out_acc[static_cast<size_t>(s_tok[t]) * hidden + gr], smem.out[t][c_loc]);
          }
        } else {
          for (int t = (tid >> 7); t < rem; t += 2) {
            moe_down_tmp[static_cast<size_t>(s_em[t]) * hidden + gr] = smem.out[t][c_loc];
          }
        }
      }
    }
  };

  auto run_tiles_32 = [&](auto nt_tag, int rem) {
    constexpr int NT = decltype(nt_tag)::value;
    const int n_tok_load = NT * 8;
    const int ra0 = wid * 16 + grp;
    const int ra8 = ra0 + 8;
    float fd[NT * 4];
    #pragma unroll
    for (int i = 0; i < NT * 4; ++i) fd[i] = 0.0f;

    if (nb64 > 0) prefetch_down(0, 0);

    for (int k0 = 0; k0 < nb64; k0 += 4) {
      const int stage = (k0 >> 2) & 1;
      const int next  = stage ^ 1;
      const int n_sub = (k0 + 4 <= nb64) ? 4 : (nb64 - k0);
      const bool col_ok = (l_col < (n_sub << 1));
      const bool sc_ok  = (l_col < n_sub);
      if ((k0 & 7) == 0) {
        load_s_as(k0);
      }
      if (l_row < n_tok_load) {
        // [LANE-B] Zero-canonicalize (+0.0 / 0u) inactive/padded MoE rows (l_row >= rem)
        const bool valid_t = (l_row < rem);
        const size_t em = valid_t ? static_cast<size_t>(s_em[l_row]) : 0u;
        if (col_ok) {
          reinterpret_cast<uint4*>(s_bq[l_row])[l_col ^ (l_row & 7)] = valid_t
              ? __ldg(reinterpret_cast<const uint4*>(act_nv.q + em * q_stride + (k0 << 5)) + l_col)
              : make_uint4(0u, 0u, 0u, 0u);
        }
        if (sc_ok) {
          reinterpret_cast<uint32_t*>(s_bs[l_row])[l_col ^ (l_row & 3)] = valid_t
              ? __ldg(reinterpret_cast<const uint32_t*>(act_nv.sc + em * sc_stride + (k0 << 2)) + l_col)
              : 0u;
        }
      }
      cp_async_wait<0>();
      __syncthreads();
      if (k0 + 4 < nb64) prefetch_down(next, k0 + 4);

      const int sc_a_base = (((k0 >> 2) & 1) ^ ((grp >> 2) & 1)) << 4;
      for (int s = 0; s < n_sub; ++s) {
        const int sw_c0 = (((s << 1)     ^ grp) << 4) + (t4 << 2);
        const int sw_c1 = ((((s << 1)|1) ^ grp) << 4) + (t4 << 2);
        const int sw_sb = (s ^ (grp & 3)) << 2;
        const int sw_sa = sc_a_base + (s << 2);
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.aq[stage][ra0][sw_c0]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.aq[stage][ra8][sw_c0]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.aq[stage][ra0][sw_c1]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.aq[stage][ra8][sw_c1]);
        uint32_t sfa = 0u;
        if (t4 == 0)      sfa = *reinterpret_cast<const uint32_t*>(&s_as[ra0][sw_sa]);
        else if (t4 == 1) sfa = *reinterpret_cast<const uint32_t*>(&s_as[ra8][sw_sa]);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
          const int tok_b = (t << 3) + grp;
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_bq[tok_b][sw_c0]);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_bq[tok_b][sw_c1]);
          const uint32_t sfb = (t4 == 0) ? *reinterpret_cast<const uint32_t*>(&s_bs[tok_b][sw_sb]) : 0u;
          mma_m16n8k64_nvfp4(fd[4 * t + 0], fd[4 * t + 1], fd[4 * t + 2], fd[4 * t + 3],
                             a0, a1, a2, a3, b0, b1, sfa, sfb);
        }
      }
      if (k0 + 4 < nb64) __syncthreads();
    }

    __syncthreads();
    const float ds2_0 = s_ds2[ra0], ds2_8 = s_ds2[ra8];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int tok0 = (t << 3) + (t4 << 1);
      const int tok1 = tok0 + 1;
      const float xs0 = s_bs2[tok0];
      const float xs1 = s_bs2[tok1];
      smem.out[tok0][ra0] = fd[4 * t + 0] * (ds2_0 * xs0);
      smem.out[tok1][ra0] = fd[4 * t + 1] * (ds2_0 * xs1);
      smem.out[tok0][ra8] = fd[4 * t + 2] * (ds2_8 * xs0);
      smem.out[tok1][ra8] = fd[4 * t + 3] * (ds2_8 * xs1);
    }
    flush_epilogue(rem);
  };

  auto run_tile_64 = [&](int rem) {
    const int wm = wid >> 1;  // 0..3 (32 rows/warp = 2 M16 tiles)
    const int wn = wid & 1;   // 0..1 (32 toks/warp = 4 N8 tiles)
    float fd[2][16];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      #pragma unroll
      for (int i = 0; i < 16; ++i) fd[mi][i] = 0.0f;
    }

    if (nb64 > 0) prefetch_down(0, 0);

    for (int k0 = 0; k0 < nb64; k0 += 4) {
      const int stage = (k0 >> 2) & 1;
      const int next  = stage ^ 1;
      const int n_sub = (k0 + 4 <= nb64) ? 4 : (nb64 - k0);
      const bool col_ok = (l_col < (n_sub << 1));
      const bool sc_ok  = (l_col < n_sub);
      if ((k0 & 7) == 0) {
        load_s_as(k0);
      }
      #pragma unroll
      for (int to = 0; to < 64; to += 32) {
        // [LANE-B] Zero-canonicalize (+0.0 / 0u) inactive/padded MoE rows (t_loc >= rem)
        const int t_loc = to + l_row;
        const bool valid_t = (t_loc < rem);
        const size_t em = valid_t ? static_cast<size_t>(s_em[t_loc]) : 0u;
        if (col_ok) {
          reinterpret_cast<uint4*>(s_bq[t_loc])[l_col ^ (t_loc & 7)] = valid_t
              ? __ldg(reinterpret_cast<const uint4*>(act_nv.q + em * q_stride + (k0 << 5)) + l_col)
              : make_uint4(0u, 0u, 0u, 0u);
        }
        if (sc_ok) {
          reinterpret_cast<uint32_t*>(s_bs[t_loc])[l_col ^ (t_loc & 3)] = valid_t
              ? __ldg(reinterpret_cast<const uint32_t*>(act_nv.sc + em * sc_stride + (k0 << 2)) + l_col)
              : 0u;
        }
      }
      cp_async_wait<0>();
      __syncthreads();
      if (k0 + 4 < nb64) prefetch_down(next, k0 + 4);

      const int sc_a_base = (((k0 >> 2) & 1) ^ ((grp >> 2) & 1)) << 4;
      for (int s = 0; s < n_sub; ++s) {
        const int sw_c0 = (((s << 1)     ^ grp) << 4) + (t4 << 2);
        const int sw_c1 = ((((s << 1)|1) ^ grp) << 4) + (t4 << 2);
        const int sw_sb = (s ^ (grp & 3)) << 2;
        const int sw_sa = sc_a_base + (s << 2);
        uint32_t fb0[4], fb1[4], fsfb[4];
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
          const int tok_b = wn * 32 + (t << 3) + grp;
          fb0[t]  = *reinterpret_cast<const uint32_t*>(&s_bq[tok_b][sw_c0]);
          fb1[t]  = *reinterpret_cast<const uint32_t*>(&s_bq[tok_b][sw_c1]);
          fsfb[t] = (t4 == 0) ? *reinterpret_cast<const uint32_t*>(&s_bs[tok_b][sw_sb]) : 0u;
        }
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          const int ra0 = wm * 32 + mi * 16 + grp;
          const int ra8 = ra0 + 8;
          const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.aq[stage][ra0][sw_c0]);
          const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.aq[stage][ra8][sw_c0]);
          const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.aq[stage][ra0][sw_c1]);
          const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.aq[stage][ra8][sw_c1]);
          uint32_t sfa = 0u;
          if (t4 == 0)      sfa = *reinterpret_cast<const uint32_t*>(&s_as[ra0][sw_sa]);
          else if (t4 == 1) sfa = *reinterpret_cast<const uint32_t*>(&s_as[ra8][sw_sa]);
          #pragma unroll
          for (int t = 0; t < 4; ++t) {
            mma_m16n8k64_nvfp4(fd[mi][4 * t + 0], fd[mi][4 * t + 1], fd[mi][4 * t + 2], fd[mi][4 * t + 3],
                               a0, a1, a2, a3, fb0[t], fb1[t], sfa, fsfb[t]);
          }
        }
      }
      if (k0 + 4 < nb64) __syncthreads();
    }

    __syncthreads();
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      const int ra0 = wm * 32 + mi * 16 + grp;
      const int ra8 = ra0 + 8;
      const float ds2_0 = s_ds2[ra0], ds2_8 = s_ds2[ra8];
      #pragma unroll
      for (int t = 0; t < 4; ++t) {
        const int tok0 = wn * 32 + (t << 3) + (t4 << 1);
        const int tok1 = tok0 + 1;
        const float xs0 = s_bs2[tok0];
        const float xs1 = s_bs2[tok1];
        smem.out[tok0][ra0] = fd[mi][4 * t + 0] * (ds2_0 * xs0);
        smem.out[tok1][ra0] = fd[mi][4 * t + 1] * (ds2_0 * xs1);
        smem.out[tok0][ra8] = fd[mi][4 * t + 2] * (ds2_8 * xs0);
        smem.out[tok1][ra8] = fd[mi][4 * t + 3] * (ds2_8 * xs1);
      }
    }
    flush_epilogue(rem);
  };

  for (int base = 0; base < cnt; base += 64) {
    const int rem = min(64, cnt - base);
    if (tid < 64) {
      const int idx = (tid < rem) ? (base + tid) : base;
      const int em = sorted_entry[off + idx];
      s_em[tid] = em;
      float bs2 = __ldg(act_nv.s2 + em);
      if (moe_out_acc != nullptr || moe_out_bf16 != nullptr) {
        s_tok[tid] = em / K_exp;
        if (sel_weights != nullptr) bs2 *= __ldg(sel_weights + em);
      }
      s_bs2[tid] = bs2;
    }
    __syncthreads();
    if (rem <= 8)       run_tiles_32(std::integral_constant<int, 1>{}, rem);
    else if (rem <= 16) run_tiles_32(std::integral_constant<int, 2>{}, rem);
    else if (rem <= 32) run_tiles_32(std::integral_constant<int, 4>{}, rem);
    else                run_tile_64(rem);
    if (base + 64 < cnt) __syncthreads();
  }
}

// Shared sm_80+ BF16 & FP16 Tensor Core MMA (used by FlashAttention-2, W4A16 NVFP4 MMA, and Fused Q8_0 HC MMA!)
__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#elif defined(__HIP_DEVICE_COMPILE__)
  strata_hip_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

// V12.4 256-Row/CTA Contiguous Blackwell NVFP4 MoE Down Proj (2x fewer s_em/s_tok/act_nv loads -> 158.8->155.1 ms!)
template <bool SWAP_GRID = false, bool BF16_ACC = false, bool P6 = false>
__global__ __launch_bounds__(256)
void k_moe_down_proj_nvfp4_mma_slab2(
    const uint8_t* __restrict__ down_base, int32_t down_rb, int64_t down_exp_bytes,
    const uint8_t* const* __restrict__ grp_down_ptrs,
    const int32_t* __restrict__ d_n_unique,
    const int32_t* __restrict__ grp_eid,
    const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ sorted_entry,
    int32_t hidden, int32_t inter,
    NVFP4Mat act_nv, float* __restrict__ moe_down_tmp,
    const float* __restrict__ sel_weights = nullptr, int32_t K_exp = 0, float* __restrict__ moe_out_acc = nullptr,
    __nv_bfloat16* __restrict__ moe_out_bf16 = nullptr,
    const float* __restrict__ down_p6_s2 = nullptr, const uint8_t* __restrict__ down_p6_bo = nullptr,
    uint8_t moe_ef = 0u) {
  const int g = SWAP_GRID ? blockIdx.x : blockIdx.y;
  if (g >= *d_n_unique) return;
  const int r_cta0 = (SWAP_GRID ? blockIdx.y : blockIdx.x) * 256;
  if (r_cta0 >= hidden) return;
  const int cnt = grp_cnt[g];
  const uint64_t ef_pol = moe_ef ? strata_l2_evict_first_policy() : 0ULL;

  __shared__ int32_t s_em[64];
  __shared__ int32_t s_tok[64];
  alignas(16) __shared__ union {
    uint8_t aq[2][128][128];
    float   out[64][128];
  } smem;
  alignas(16) __shared__ uint8_t s_as[128][32];
  alignas(16) __shared__ uint8_t s_bq[64][128];
  alignas(16) __shared__ uint8_t s_bs[64][16];
  __shared__ float s_ds2[256];
  __shared__ float s_bs2[64];

  const int off = grp_off[g];
  const int eid = grp_eid[g];
  const uint8_t* d_exp = grp_down_ptrs ? grp_down_ptrs[g] : (down_base + static_cast<size_t>(eid) * down_exp_bytes);

  const int tid    = threadIdx.x;
  const int q_rb   = inter >> 1;
  const int s6_rb  = nvfp4_p6_s6_row_bytes(inter);
  const int sc_off = nvfp4_scale_off(inter);
  const int s2_off = nvfp4_s2_off(inter);
  const uint32_t d_bo4 = P6 ? (static_cast<uint32_t>(__ldg(down_p6_bo + eid)) * 0x01010101u) : 0u;
  if constexpr (P6) {
    s_ds2[tid] = __ldg(down_p6_s2 + eid);
  } else {
    const int rg = min(r_cta0 + tid, hidden - 1);
    s_ds2[tid] = __ldg(reinterpret_cast<const float*>(d_exp + static_cast<size_t>(rg) * down_rb + s2_off));
  }

  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const int wm   = wid >> 1;
  const int wn   = wid & 1;

  const int nb64      = inter >> 6;
  const int q_stride  = inter >> 1;
  const int sc_stride = inter >> 4;
  const int l_row     = tid >> 3;
  const int l_col     = tid & 7;
  const int sc_row    = tid >> 1;
  const int sc_col    = tid & 1;

  for (int base = 0; base < cnt; base += 64) {
    const int rem = min(64, cnt - base);
    if (tid < 64) {
      const int sidx = off + base + ((tid < rem) ? tid : 0);
      const int em = sorted_entry[sidx];
      s_em[tid] = em;
      s_tok[tid] = (K_exp > 0) ? (em / K_exp) : 0;
      const float bw = (sel_weights != nullptr) ? __ldg(sel_weights + em) : 1.0f;
      s_bs2[tid] = __ldg(act_nv.s2 + sidx) * bw;
    }
    __syncthreads();

    #pragma unroll
    for (int sl = 0; sl < 2; ++sl) {
      const int r_cta = r_cta0 + sl * 128;
      if (r_cta >= hidden) break;
      const int sc_rg = min(r_cta + sc_row, hidden - 1);
      const uint8_t* d_sc_rp = P6
          ? (d_exp + static_cast<size_t>(hidden) * q_rb + static_cast<size_t>(sc_rg) * s6_rb)
          : (d_exp + static_cast<size_t>(sc_rg) * down_rb + sc_off);

      auto prefetch_down = [&](int stage, int k0) {
        const int n_sub = (k0 + 4 <= nb64) ? 4 : (nb64 - k0);
        const int eff_rb = P6 ? q_rb : down_rb;
        if (l_col < (n_sub << 1)) {
          #pragma unroll
          for (int p = 0; p < 4; ++p) {
            const int r_loc = (p << 5) + l_row;
            const uint8_t* rp = d_exp + static_cast<size_t>(min(r_cta + r_loc, hidden - 1)) * eff_rb;
            cp_async_cg_16_moe_ef(&smem.aq[stage][r_loc][(l_col ^ (r_loc & 7)) << 4], rp + (k0 << 5) + (l_col << 4), ef_pol);
          }
        }
        cp_async_commit();
      };

      float fd[2][16];
      #pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) fd[mi][i] = 0.0f;
      }

      if (nb64 > 0) prefetch_down(0, 0);
      for (int k0 = 0; k0 < nb64; k0 += 4) {
        const int stage = (k0 >> 2) & 1;
        const int next  = stage ^ 1;
        const int n_sub = (k0 + 4 <= nb64) ? 4 : (nb64 - k0);
        const bool col_ok = (l_col < (n_sub << 1));
        const bool sc_ok  = (l_col < n_sub);
        if ((k0 & 7) == 0) {
          const int n_sc_u4 = (min(8, nb64 - k0) + 3) >> 2;
          if (sc_col < n_sc_u4) {
            if constexpr (P6) {
              const uint32_t* dp3 = reinterpret_cast<const uint32_t*>(d_sc_rp + k0 * 3 + sc_col * 12);
              reinterpret_cast<uint4*>(s_as[sc_row])[sc_col ^ ((sc_row >> 2) & 1)] =
                  nvfp4_p6_unpack16(__ldg(dp3), __ldg(dp3 + 1), __ldg(dp3 + 2), d_bo4);
            } else {
              reinterpret_cast<uint4*>(s_as[sc_row])[sc_col ^ ((sc_row >> 2) & 1)] =
                  ldg_cs_u4(reinterpret_cast<const uint4*>(d_sc_rp + (k0 << 2)) + sc_col);
            }
          }
        }
        #pragma unroll
        for (int to = 0; to < 64; to += 32) {
          // [LANE-B] Zero-canonicalize (+0.0 / 0u) inactive/padded MoE rows (t_loc >= rem)
          const int t_loc = to + l_row;
          const bool valid_t = (t_loc < rem);
          const size_t sidx = valid_t ? static_cast<size_t>(off + base + t_loc) : 0u;
          if (col_ok) {
            reinterpret_cast<uint4*>(s_bq[t_loc])[l_col ^ (t_loc & 7)] = valid_t
                ? __ldg(reinterpret_cast<const uint4*>(act_nv.q + sidx * q_stride + (k0 << 5)) + l_col)
                : make_uint4(0u, 0u, 0u, 0u);
          }
          if (sc_ok) {
            reinterpret_cast<uint32_t*>(s_bs[t_loc])[l_col ^ (t_loc & 3)] = valid_t
                ? __ldg(reinterpret_cast<const uint32_t*>(act_nv.sc + sidx * sc_stride + (k0 << 2)) + l_col)
                : 0u;
          }
        }
        cp_async_wait<0>();
        __syncthreads();
        if (k0 + 4 < nb64) prefetch_down(next, k0 + 4);

        const int sc_a_base = (((k0 >> 2) & 1) ^ ((grp >> 2) & 1)) << 4;
        for (int s = 0; s < n_sub; ++s) {
          const int sw_c0 = (((s << 1)     ^ grp) << 4) + (t4 << 2);
          const int sw_c1 = ((((s << 1)|1) ^ grp) << 4) + (t4 << 2);
          const int sw_sb = (s ^ (grp & 3)) << 2;
          const int sw_sa = sc_a_base + (s << 2);
          uint32_t fb0[4], fb1[4], fsfb[4];
          #pragma unroll
          for (int t = 0; t < 4; ++t) {
            const int tok_b = wn * 32 + (t << 3) + grp;
            fb0[t]  = *reinterpret_cast<const uint32_t*>(&s_bq[tok_b][sw_c0]);
            fb1[t]  = *reinterpret_cast<const uint32_t*>(&s_bq[tok_b][sw_c1]);
            fsfb[t] = (t4 == 0) ? *reinterpret_cast<const uint32_t*>(&s_bs[tok_b][sw_sb]) : 0u;
          }
          #pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            const int ra0 = wm * 32 + mi * 16 + grp;
            const int ra8 = ra0 + 8;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.aq[stage][ra0][sw_c0]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.aq[stage][ra8][sw_c0]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.aq[stage][ra0][sw_c1]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.aq[stage][ra8][sw_c1]);
            uint32_t sfa = 0u;
            if (t4 == 0)      sfa = *reinterpret_cast<const uint32_t*>(&s_as[ra0][sw_sa]);
            else if (t4 == 1) sfa = *reinterpret_cast<const uint32_t*>(&s_as[ra8][sw_sa]);
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
              mma_m16n8k64_nvfp4(fd[mi][4 * t + 0], fd[mi][4 * t + 1], fd[mi][4 * t + 2], fd[mi][4 * t + 3],
                                 a0, a1, a2, a3, fb0[t], fb1[t], sfa, fsfb[t]);
            }
          }
        }
        if (k0 + 4 < nb64) __syncthreads();
      }

      __syncthreads();
      const float* ds2_sl = s_ds2 + sl * 128;
      #pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const int ra0 = wm * 32 + mi * 16 + grp;
        const int ra8 = ra0 + 8;
        const float ds2_0 = ds2_sl[ra0], ds2_8 = ds2_sl[ra8];
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
          const int tok0 = wn * 32 + (t << 3) + (t4 << 1);
          const int tok1 = tok0 + 1;
          const float xs0 = s_bs2[tok0];
          const float xs1 = s_bs2[tok1];
          smem.out[tok0][ra0] = fd[mi][4 * t + 0] * (ds2_0 * xs0);
          smem.out[tok1][ra0] = fd[mi][4 * t + 1] * (ds2_0 * xs1);
          smem.out[tok0][ra8] = fd[mi][4 * t + 2] * (ds2_8 * xs0);
          smem.out[tok1][ra8] = fd[mi][4 * t + 3] * (ds2_8 * xs1);
        }
      }
      __syncthreads();

      if constexpr (BF16_ACC) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        const int c2 = tid & 63;
        const int gr2 = r_cta + (c2 << 1);
        if (gr2 + 1 < hidden) {
          for (int t = (tid >> 6); t < rem; t += 4) {
            const __nv_bfloat162 v2 = __floats2bfloat162_rn(smem.out[t][c2 << 1], smem.out[t][(c2 << 1) + 1]);
            atomicAdd(reinterpret_cast<__nv_bfloat162*>(&moe_out_bf16[static_cast<size_t>(s_tok[t]) * hidden + gr2]), v2);
          }
        }
#endif
      } else {
        const int c_loc = tid & 127;
        const int gr = r_cta + c_loc;
        if (gr < hidden) {
          if (moe_out_acc != nullptr) {
            for (int t = (tid >> 7); t < rem; t += 2) {
              atomicAdd(&moe_out_acc[static_cast<size_t>(s_tok[t]) * hidden + gr], smem.out[t][c_loc]);
            }
          } else {
            for (int t = (tid >> 7); t < rem; t += 2) {
              moe_down_tmp[static_cast<size_t>(s_em[t]) * hidden + gr] = smem.out[t][c_loc];
            }
          }
        }
      }
      __syncthreads();
    }
  }
}


__device__ __forceinline__ void mma_m16n8k16_f16(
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
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}


}  // namespace strata
#endif  // STRATA_GPU
