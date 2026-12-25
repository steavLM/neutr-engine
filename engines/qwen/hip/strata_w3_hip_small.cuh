// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Extracted standalone STRATA_HIP_AMD block from engines/qwen/strata_w3_kernels.cuh (L1409-L1762).
#pragma once

#ifdef STRATA_HIP_AMD
// Wave V14.9 RDNA 3.5 Small-Batch Native IU8 WMMA Multi-Output W3/W2 Kernel (M = 5..32, BM = 16 or 32, 128 thr = 64 cols/WG!)
// - 2x WMMA throughput vs FP16, 1/2 LDS (double-buffered XOR-swizzled sX4[2]), 1 barrier/kb, prefetched W3+scales,
//   hoisted w3_hip_bfi unpack + 1-perm INT8 LUT -> ZERO FP16 conversion, ZERO per-elem scale mul, 0 VGPR spills!
template <int BM, int P = 3>
__global__ __launch_bounds__(128)
void k_w3_gemm_multi_wmma_small(
    const uint32_t* __restrict__ p0, const uint8_t* __restrict__ s0, const float* __restrict__ rs0, float* __restrict__ out0, int32_t N0,
    const uint32_t* __restrict__ p1, const uint8_t* __restrict__ s1, const float* __restrict__ rs1, float* __restrict__ out1, int32_t N1,
    const uint32_t* __restrict__ p2, const uint8_t* __restrict__ s2, const float* __restrict__ rs2, float* __restrict__ out2, int32_t N2,
    const uint8_t*  __restrict__ xq,
    const float*    __restrict__ xs,
    int32_t M, int32_t K,
    uint32_t lut_lo, uint32_t lut_hi,
    const _Float16* __restrict__ x_f16 = nullptr) {
  static_assert(BM == 8 || BM == 16 || BM == 32, "BM must be 8, 16, or 32");
  static_assert(P == 2 || P == 3, "P must be 2 or 3");
  (void)lut_hi; (void)x_f16;
  constexpr int kRM = (BM == 32) ? 2 : 1;
  constexpr int kNI = (BM == 8) ? 4 : 8;
  const int tid   = threadIdx.x;
  const int wid   = tid >> 5;   // 0..3 -> 2 nb tiles x 2 halves (total 64 N-rows/WG)
  const int wg_nb = wid >> 1;   // 0..1
  const int half  = wid & 1;    // 0..1 -> lower 16 or upper 16 N-rows of nb tile
  const int lane  = tid & 31;

  const int nb0 = N0 >> 5;
  const int nb1 = (p1 != nullptr) ? (N1 >> 5) : 0;
  const int nb2 = (p2 != nullptr && N2 > 0) ? (N2 >> 5) : 0;
  const int nb_g = static_cast<int>(blockIdx.x) * 2 + wg_nb;
  const bool valid_nb = (nb_g < nb0 + nb1 + nb2);

  const uint32_t* planes = nullptr;
  const uint8_t*  scales = nullptr;
  const float*    row_scale = nullptr;
  float*          out = nullptr;
  int32_t         N_loc = 0;
  int             nb_loc = 0;
  if (nb_g < nb0) {
    planes = p0; scales = s0; row_scale = rs0; out = out0; N_loc = N0; nb_loc = nb_g;
  } else if (nb_g < nb0 + nb1) {
    planes = p1; scales = s1; row_scale = rs1; out = out1; N_loc = N1; nb_loc = nb_g - nb0;
  } else if (valid_nb) {
    planes = p2; scales = s2; row_scale = rs2; out = out2; N_loc = N2; nb_loc = nb_g - nb0 - nb1;
  }

  uint32_t i8_lo, i8_hi;
  w3_hip_i8_luts(lut_lo, i8_lo, i8_hi);

  // Double-buffered XOR-swizzled INT8 activations: BM=16 -> 4.3 KiB, BM=32 -> 8.7 KiB (1 barrier/kb, 0 bank conflicts!)
  __shared__ __align__(16) uint4 sX4[2][BM][8];
  __shared__ __align__(16) float sXs[2][BM][4];

  const int r_out    = (lane >> 4);
  const int c_out    = (lane & 15);
  const int src_base = (lane & 7) << 2;
  const int hi_sh    = ((lane >> 3) & 1) << 4;
  const int sc_a     = (lane & 7) >> 1;
  const int sc_pair  = (lane & 1);
  const int sc_base8 = sc_a * 32 + (half * 2 + ((lane >> 3) & 1)) * 8;
  const uint32_t sc_perm = sc_pair ? 0x07050301u : 0x06040200u;

  const int kb_tot = K >> 7;
  const int kg_tot = K >> 5;
  const size_t tile_stride = static_cast<size_t>(P) * 128ULL;
  const uint32_t* p_row = valid_nb ? (planes + static_cast<size_t>(nb_loc) * kb_tot * tile_stride) : nullptr;
  const uint8_t*  s_row = valid_nb ? (scales + static_cast<size_t>(nb_loc) * kb_tot * 128ULL) : nullptr;

  auto load_x_stage = [&](int kb, int st) {
    #pragma unroll
    for (int idx = tid; idx < BM * 8; idx += 128) {
      const int rm_i = idx >> 3;
      const int c4   = idx & 7;
      sX4[st][rm_i][c4 ^ (rm_i & 7)] = (rm_i < M)
          ? *reinterpret_cast<const uint4*>(xq + static_cast<size_t>(rm_i) * K + kb * 128 + (c4 << 4))
          : make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid < BM * 4) {
      const int rm_i = tid >> 2;
      const int kg_i = tid & 3;
      sXs[st][rm_i][kg_i] = (rm_i < M) ? xs[static_cast<size_t>(rm_i) * kg_tot + kb * 4 + kg_i] : 0.0f;
    }
  };
  auto load_w = [&](int kb, uint32_t pw[6], uint32_t& sc4) {
    if (!valid_nb) return;
    const uint32_t* pb = p_row + static_cast<size_t>(kb) * tile_stride;
    if constexpr (P == 3) {
      if (half == 0) {
        const uint4 v0 = *reinterpret_cast<const uint4*>(pb + (0 * 32 + lane) * 4);
        const uint2 v1 = *reinterpret_cast<const uint2*>(pb + (1 * 32 + lane) * 4);
        pw[0] = v0.x; pw[1] = v0.y; pw[2] = v0.z; pw[3] = v0.w; pw[4] = v1.x; pw[5] = v1.y;
      } else {
        const uint2 v1 = *reinterpret_cast<const uint2*>(pb + (1 * 32 + lane) * 4 + 2);
        const uint4 v2 = *reinterpret_cast<const uint4*>(pb + (2 * 32 + lane) * 4);
        pw[0] = v1.x; pw[1] = v1.y; pw[2] = v2.x; pw[3] = v2.y; pw[4] = v2.z; pw[5] = v2.w;
      }
    } else {
      const uint4 v = *reinterpret_cast<const uint4*>(pb + (half * 32 + lane) * 4);
      pw[0] = v.x; pw[1] = v.y; pw[2] = 0u; pw[3] = v.z; pw[4] = v.w; pw[5] = 0u;
    }
    const uint2 s2v = *reinterpret_cast<const uint2*>(s_row + static_cast<size_t>(kb) * 128ULL + sc_base8);
    sc4 = w3_hip_perm(s2v.y, s2v.x, sc_perm);
  };

  float acc[kRM][kNI];
  #pragma unroll
  for (int rm = 0; rm < kRM; ++rm)
    #pragma unroll
    for (int i = 0; i < kNI; ++i) acc[rm][i] = 0.0f;

  uint32_t pw_cur[6] = {0u,0u,0u,0u,0u,0u}, pw_nxt[6] = {0u,0u,0u,0u,0u,0u};
  uint32_t sc4_cur = 0u, sc4_nxt = 0u;
  load_x_stage(0, 0);
  load_w(0, pw_cur, sc4_cur);
  __syncthreads();

  int st = 0;
  #pragma nounroll
  for (int kb = 0; kb < kb_tot; ++kb) {
    const int nxt = st ^ 1;
    if (kb + 1 < kb_tot) {
      load_x_stage(kb + 1, nxt);
      load_w(kb + 1, pw_nxt, sc4_nxt);
    }

    if (valid_nb) {
      uint32_t a02, ao02, a13, ao13, b02, bo02, b13, bo13;
      w3_hip_unpack_4pairs<P>(pw_cur[0], pw_cur[1], pw_cur[2], a02, ao02, a13, ao13);
      w3_hip_unpack_4pairs<P>(pw_cur[3], pw_cur[4], pw_cur[5], b02, bo02, b13, bo13);
      const uint32_t pk_lo[4] = {
        w3_hip_perm(b02, a02, 0x05040100u), w3_hip_perm(b13, a13, 0x05040100u),
        w3_hip_perm(b02, a02, 0x07060302u), w3_hip_perm(b13, a13, 0x07060302u),
      };
      const uint32_t pk_hi[4] = {
        w3_hip_perm(bo02, ao02, 0x05040100u), w3_hip_perm(bo13, ao13, 0x05040100u),
        w3_hip_perm(bo02, ao02, 0x07060302u), w3_hip_perm(bo13, ao13, 0x07060302u),
      };
      #pragma nounroll
      for (int kg = 0; kg < 4; ++kg) {
        const float ws = w3_hip_e4m3_pos_f32_div32(static_cast<uint8_t>((sc4_cur >> (kg * 8)) & 0xFFu));
        const w3_hip_i32x4 b0 = w3_hip_build_iu8_b(pk_lo[kg], src_base, hi_sh, i8_lo, i8_hi);
        const w3_hip_i32x4 b1 = w3_hip_build_iu8_b(pk_hi[kg], src_base, hi_sh, i8_lo, i8_hi);
        const int c4_0 = (kg * 2 + 0) ^ (c_out & 7);
        const int c4_1 = (kg * 2 + 1) ^ (c_out & 7);
        #pragma unroll
        for (int rm = 0; rm < kRM; ++rm) {
          uint4 u0 = {0u, 0u, 0u, 0u}, u1 = {0u, 0u, 0u, 0u};
          if (BM > 8 || c_out < 8) {
            u0 = sX4[st][rm * 16 + c_out][c4_0];
            u1 = sX4[st][rm * 16 + c_out][c4_1];
          }
          const w3_hip_i32x4 a0 = {static_cast<int32_t>(u0.x), static_cast<int32_t>(u0.y), static_cast<int32_t>(u0.z), static_cast<int32_t>(u0.w)};
          const w3_hip_i32x4 a1 = {static_cast<int32_t>(u1.x), static_cast<int32_t>(u1.y), static_cast<int32_t>(u1.z), static_cast<int32_t>(u1.w)};
          w3_hip_i32x8 d = {0, 0, 0, 0, 0, 0, 0, 0};
          d = w3_hip_wmma_iu8(a0, b0, d);
          d = w3_hip_wmma_iu8(a1, b1, d);
          #pragma unroll
          for (int i = 0; i < kNI; ++i) {
            acc[rm][i] = fmaf(static_cast<float>(d[i]), ws * sXs[st][rm * 16 + r_out + 2 * i][kg], acc[rm][i]);
          }
        }
      }
    }
    if (kb + 1 < kb_tot) {
      __syncthreads();
      #pragma unroll
      for (int j = 0; j < 6; ++j) pw_cur[j] = pw_nxt[j];
      sc4_cur = sc4_nxt;
      st = nxt;
    }
  }

  if (valid_nb) {
    const int col = nb_loc * 32 + half * 16 + c_out;
    const float rs = row_scale[col];
    #pragma unroll
    for (int rm = 0; rm < kRM; ++rm) {
      #pragma unroll
      for (int i = 0; i < kNI; ++i) {
        const int gm = rm * 16 + r_out + 2 * i;
        if (gm < M) {
          out[static_cast<size_t>(gm) * N_loc + col] = acc[rm][i] * rs;
        }
      }
    }
  }
}

// Strix Halo V14.9: 64-thread (1 nb = 32 cols/WG) Split-K Native IU8 WMMA for narrow-N (N <= 4096, K >= 4096)
// small-batch M=5..32 projections (ssm_out 2560x4096, attn_o 2560x4096): double-buffered sX4[2], 1 barrier/kb, 0 spills!
template <int BM, int P = 3>
__global__ __launch_bounds__(64)
void k_w3_gemm_small_sk(
    const uint32_t* __restrict__ planes,
    const uint8_t*  __restrict__ scales,
    const float*    __restrict__ row_scale,
    float*          __restrict__ out,
    int32_t N, const uint8_t* __restrict__ xq, const float* __restrict__ xs,
    int32_t M, int32_t K, int32_t splits,
    uint32_t lut_lo) {
  static_assert(BM == 8 || BM == 16 || BM == 32, "BM must be 8, 16, or 32");
  static_assert(P == 2 || P == 3, "P must be 2 or 3");
  constexpr int kRM = (BM == 32) ? 2 : 1;
  constexpr int kNI = (BM == 8) ? 4 : 8;
  const int tid    = threadIdx.x;
  const int half   = tid >> 5;
  const int lane   = tid & 31;
  const int nb     = static_cast<int>(blockIdx.x);
  const int sp_idx = static_cast<int>(blockIdx.y);
  const int nb_tot = N >> 5;
  if (nb >= nb_tot) return;

  const int kb_tot = K >> 7;
  const int kg_tot = K >> 5;
  const int kb_beg = (sp_idx * kb_tot) / splits;
  const int kb_end = ((sp_idx + 1) * kb_tot) / splits;
  if (kb_beg >= kb_end) return;

  uint32_t i8_lo, i8_hi;
  w3_hip_i8_luts(lut_lo, i8_lo, i8_hi);

  __shared__ __align__(16) uint4 sX4[2][BM][8];
  __shared__ __align__(16) float sXs[2][BM][4];

  const int r_out    = (lane >> 4);
  const int c_out    = (lane & 15);
  const int src_base = (lane & 7) << 2;
  const int hi_sh    = ((lane >> 3) & 1) << 4;
  const int sc_a     = (lane & 7) >> 1;
  const int sc_pair  = (lane & 1);
  const int sc_base8 = sc_a * 32 + (half * 2 + ((lane >> 3) & 1)) * 8;
  const uint32_t sc_perm = sc_pair ? 0x07050301u : 0x06040200u;

  const size_t tile_stride = static_cast<size_t>(P) * 128ULL;
  const uint32_t* p_row = planes + static_cast<size_t>(nb) * kb_tot * tile_stride;
  const uint8_t*  s_row = scales + static_cast<size_t>(nb) * kb_tot * 128ULL;

  auto load_x_stage = [&](int kb, int st) {
    #pragma unroll
    for (int idx = tid; idx < BM * 8; idx += 64) {
      const int rm_i = idx >> 3;
      const int c4   = idx & 7;
      sX4[st][rm_i][c4 ^ (rm_i & 7)] = (rm_i < M)
          ? *reinterpret_cast<const uint4*>(xq + static_cast<size_t>(rm_i) * K + kb * 128 + (c4 << 4))
          : make_uint4(0u, 0u, 0u, 0u);
    }
    #pragma unroll
    for (int idx = tid; idx < BM * 4; idx += 64) {
      const int rm_i = idx >> 2;
      const int kg_i = idx & 3;
      sXs[st][rm_i][kg_i] = (rm_i < M) ? xs[static_cast<size_t>(rm_i) * kg_tot + kb * 4 + kg_i] : 0.0f;
    }
  };
  auto load_w = [&](int kb, uint32_t pw[6], uint32_t& sc4) {
    const uint32_t* pb = p_row + static_cast<size_t>(kb) * tile_stride;
    if constexpr (P == 3) {
      if (half == 0) {
        const uint4 v0 = *reinterpret_cast<const uint4*>(pb + (0 * 32 + lane) * 4);
        const uint2 v1 = *reinterpret_cast<const uint2*>(pb + (1 * 32 + lane) * 4);
        pw[0] = v0.x; pw[1] = v0.y; pw[2] = v0.z; pw[3] = v0.w; pw[4] = v1.x; pw[5] = v1.y;
      } else {
        const uint2 v1 = *reinterpret_cast<const uint2*>(pb + (1 * 32 + lane) * 4 + 2);
        const uint4 v2 = *reinterpret_cast<const uint4*>(pb + (2 * 32 + lane) * 4);
        pw[0] = v1.x; pw[1] = v1.y; pw[2] = v2.x; pw[3] = v2.y; pw[4] = v2.z; pw[5] = v2.w;
      }
    } else {
      const uint4 v = *reinterpret_cast<const uint4*>(pb + (half * 32 + lane) * 4);
      pw[0] = v.x; pw[1] = v.y; pw[2] = 0u; pw[3] = v.z; pw[4] = v.w; pw[5] = 0u;
    }
    const uint2 s2v = *reinterpret_cast<const uint2*>(s_row + static_cast<size_t>(kb) * 128ULL + sc_base8);
    sc4 = w3_hip_perm(s2v.y, s2v.x, sc_perm);
  };

  float acc[kRM][kNI];
  #pragma unroll
  for (int rm = 0; rm < kRM; ++rm)
    #pragma unroll
    for (int i = 0; i < kNI; ++i) acc[rm][i] = 0.0f;

  uint32_t pw_cur[6], pw_nxt[6];
  uint32_t sc4_cur = 0u, sc4_nxt = 0u;
  load_x_stage(kb_beg, 0);
  load_w(kb_beg, pw_cur, sc4_cur);
  __syncthreads();

  int st = 0;
  #pragma nounroll
  for (int kb = kb_beg; kb < kb_end; ++kb) {
    const int nxt = st ^ 1;
    if (kb + 1 < kb_end) {
      load_x_stage(kb + 1, nxt);
      load_w(kb + 1, pw_nxt, sc4_nxt);
    }

    uint32_t a02, ao02, a13, ao13, b02, bo02, b13, bo13;
    w3_hip_unpack_4pairs<P>(pw_cur[0], pw_cur[1], pw_cur[2], a02, ao02, a13, ao13);
    w3_hip_unpack_4pairs<P>(pw_cur[3], pw_cur[4], pw_cur[5], b02, bo02, b13, bo13);
    const uint32_t pk_lo[4] = {
      w3_hip_perm(b02, a02, 0x05040100u), w3_hip_perm(b13, a13, 0x05040100u),
      w3_hip_perm(b02, a02, 0x07060302u), w3_hip_perm(b13, a13, 0x07060302u),
    };
    const uint32_t pk_hi[4] = {
      w3_hip_perm(bo02, ao02, 0x05040100u), w3_hip_perm(bo13, ao13, 0x05040100u),
      w3_hip_perm(bo02, ao02, 0x07060302u), w3_hip_perm(bo13, ao13, 0x07060302u),
    };
    #pragma nounroll
    for (int kg = 0; kg < 4; ++kg) {
      const float ws = w3_hip_e4m3_pos_f32_div32(static_cast<uint8_t>((sc4_cur >> (kg * 8)) & 0xFFu));
      const w3_hip_i32x4 b0 = w3_hip_build_iu8_b(pk_lo[kg], src_base, hi_sh, i8_lo, i8_hi);
      const w3_hip_i32x4 b1 = w3_hip_build_iu8_b(pk_hi[kg], src_base, hi_sh, i8_lo, i8_hi);
      const int c4_0 = (kg * 2 + 0) ^ (c_out & 7);
      const int c4_1 = (kg * 2 + 1) ^ (c_out & 7);
      #pragma unroll
      for (int rm = 0; rm < kRM; ++rm) {
        uint4 u0 = {0u, 0u, 0u, 0u}, u1 = {0u, 0u, 0u, 0u};
        if (BM > 8 || c_out < 8) {
          u0 = sX4[st][rm * 16 + c_out][c4_0];
          u1 = sX4[st][rm * 16 + c_out][c4_1];
        }
        const w3_hip_i32x4 a0 = {static_cast<int32_t>(u0.x), static_cast<int32_t>(u0.y), static_cast<int32_t>(u0.z), static_cast<int32_t>(u0.w)};
        const w3_hip_i32x4 a1 = {static_cast<int32_t>(u1.x), static_cast<int32_t>(u1.y), static_cast<int32_t>(u1.z), static_cast<int32_t>(u1.w)};
        w3_hip_i32x8 d = {0, 0, 0, 0, 0, 0, 0, 0};
        d = w3_hip_wmma_iu8(a0, b0, d);
        d = w3_hip_wmma_iu8(a1, b1, d);
        #pragma unroll
        for (int i = 0; i < kNI; ++i) {
          acc[rm][i] = fmaf(static_cast<float>(d[i]), ws * sXs[st][rm * 16 + r_out + 2 * i][kg], acc[rm][i]);
        }
      }
    }
    if (kb + 1 < kb_end) {
      __syncthreads();
      #pragma unroll
      for (int j = 0; j < 6; ++j) pw_cur[j] = pw_nxt[j];
      sc4_cur = sc4_nxt;
      st = nxt;
    }
  }

  const int col = nb * 32 + half * 16 + c_out;
  const float rs = row_scale[col];
  #pragma unroll
  for (int rm = 0; rm < kRM; ++rm) {
    #pragma unroll
    for (int i = 0; i < kNI; ++i) {
      const int gm = rm * 16 + r_out + 2 * i;
      if (gm < M) {
        if (splits > 1) atomicAdd(out + static_cast<size_t>(gm) * N + col, acc[rm][i] * rs);
        else            out[static_cast<size_t>(gm) * N + col] = acc[rm][i] * rs;
      }
    }
  }
}
#endif  // STRATA_HIP_AMD
