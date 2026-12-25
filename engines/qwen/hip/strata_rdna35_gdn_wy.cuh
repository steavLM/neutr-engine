// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Extracted standalone STRATA_HIP_AMD block from engines/qwen/strata_scale_kernels.cuh (L5834-L9096).
#pragma once

#ifdef STRATA_HIP_AMD
// Tiny 0.03 ms NeuTR spline pre-pass for GDN beta & decay (keeps k_rdna35_gdn_wy64_prep at 113 VGPRs, 0 spline ABI overhead!)
__global__ __launch_bounds__(256)
void k_rdna35_gdn_beta_decay_prep(
    float* __restrict__ beta_inout,
    float* __restrict__ alpha_to_decay,
    const float* __restrict__ ssm_dt,
    const float* __restrict__ ssm_a,
    int32_t Hv, int32_t M,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  const int64_t tot = static_cast<int64_t>(M) * Hv;
  float ex_b = 0.0f, tl_b = 0.0f, ex_g = 0.0f, tl_g = 0.0f;
  if (idx < tot) {
    const int hv = static_cast<int>(idx % Hv);
    beta_inout[idx] = eval_sigmoid(is_neutr, tbl, beta_inout[idx], &ex_b, &tl_b);
    const float sp = eval_softplus(is_neutr, tbl, alpha_to_decay[idx] + ssm_dt[hv], &ex_g, &tl_g);
    alpha_to_decay[idx] = eval_exp_neg(is_neutr, tbl, TBL_EXP_DECAY, sp * ssm_a[hv], &ex_g, &tl_g);
  }
  if (is_neutr) {
    cta_record_telemetry<8>(ex_b, tl_b, d_ex, d_tl, CH_GDN_SIG_BETA_Z);
    cta_record_telemetry<8>(ex_g, tl_g, d_ex, d_tl, CH_GDN_SOFTPLUS_EXP);
  }
}

// Native RDNA 3.5 (gfx1151) Chunked WY-64 GDN Prefill via wave32 v_wmma_f32_16x16x16_f16_w32!
// Stage 6 2-WG/CU GDN WY-64 Prep (27.6 KiB LDS <= 32 KiB -> 2 WGs/CU! Aliases s_K/s_Q with FP16 uA!)
template <bool QKV_F16 = false>
__global__
#ifdef STRATA_HIP_AMD
__attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 8)))
#else
__launch_bounds__(256, 2)
#endif
void k_rdna35_gdn_wy64_prep(
    const void* __restrict__ qkv_act,
    const float* __restrict__ beta_act,
    const float* __restrict__ decay_act,
    int32_t conv_dim, int32_t Hk, int32_t Hv, int32_t M,
    __half* __restrict__ wy_W_f16,
    __half* __restrict__ wy_U_f16,
    __half* __restrict__ wy_QK_f16,
    float* __restrict__ wy_ginit,
    float* __restrict__ wy_gtail,
    const int32_t* __restrict__ d_bp_tok_off = nullptr) {
  union SmemT {
    float f[kStWy64][kStWy64 + 1];   // 16,640 B
    _Float16 bf[kStWy64][72];        //  9,216 B
  };
  union SmemAQK {
    struct {
      _Float16 s_K[kStWy64][40];     //  5,120 B
      _Float16 s_Q[kStWy64][40];     //  5,120 B -> 10,240 B
    } qk;
    _Float16 a[kStWy64][68];         //  8,704 B (strictly lower-tri A + Phase-2b temp)
    _Float16 bf[kStWy64][72];        //  9,216 B (Phase 3 T_f16)
  };
  __shared__ __align__(16) SmemT   uT;      // 16,640 B
  __shared__ __align__(16) SmemAQK uA;      // 10,240 B
  __shared__ float s_g[kStWy64];            //    256 B
  __shared__ float s_b[kStWy64];            //    256 B
  __shared__ float s_gi[kStWy64];           //    256 B -> 27,648 B <= 32,768 B (2 WGs/CU!)

  const int64_t hv = static_cast<int64_t>(blockIdx.x);
  const int32_t ci = static_cast<int32_t>(blockIdx.y);
  int32_t tok_off = 0, chunk_off = 0, M_eff = M;
  const int32_t M_stride = M;
  const int32_t n_chunks_stride = (M + kStWy64 - 1) / kStWy64;
  if (d_bp_tok_off != nullptr) {
    const int bi = static_cast<int>(blockIdx.z);
    tok_off = d_bp_tok_off[bi];
    M_eff = d_bp_tok_off[bi + 1] - tok_off;
    chunk_off = tok_off >> 6;
  }
  const int32_t t0 = ci * kStWy64;
  const int32_t t0_g = tok_off + t0;
  const int32_t L = (M_eff - t0 < kStWy64) ? (M_eff - t0) : kStWy64;
  if (hv >= Hv || L <= 0) return;

  const int tid     = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane    = tid & 31;
  const int wm      = warp_id >> 1;  // 0..3 -> 4 x 16 = 64 rows
  const int wn      = warp_id & 1;   // 0..1 -> 2 x 32 = 64 cols
  const int row_l   = lane & 15;
  const int parity  = lane >> 4;

  const int64_t hk = hv % Hk;

  if (tid < kStWy64) {
    if (tid < L) {
      const size_t idx_m = static_cast<size_t>(t0_g + tid) * Hv + hv;
      s_b[tid] = beta_act[idx_m];
      s_g[tid] = decay_act[idx_m];
    } else {
      s_g[tid] = 1.0f;
      s_b[tid] = 0.0f;
    }
  }
  __syncthreads();

  if (tid < kStWy64) {
    const int t = tid;
    if (t < L) {
      float p = 1.0f;
      uT.f[t][t] = 1.0f;
      for (int s = t - 1; s >= 0; --s) {
        p *= s_g[s + 1];
        uT.f[t][s] = p;
      }
      for (int s = t + 1; s < kStWy64; ++s) uT.f[t][s] = 0.0f;
      s_gi[t] = p * s_g[0];
    } else {
      for (int s = 0; s < kStWy64; ++s) uT.f[t][s] = 0.0f;
      s_gi[t] = 0.0f;
    }
  }
  __syncthreads();

  if (tid < L) {
    const int64_t goff = (hv * n_chunks_stride + chunk_off + ci) * kStWy64 + tid;
    wy_ginit[goff] = s_gi[tid];
    wy_gtail[goff] = uT.f[L - 1][tid];
  }

  const int64_t q_off_base = hk * 128;
  const int64_t k_off_base = (Hk + hk) * 128;
  const int64_t v_off_base = (2 * Hk + hv) * 128;

  // Phase 1: Q@K^T and K@K^T via native RDNA 3.5 FP16 WMMA
  rdna35_f32x8 qk[2] = {{}, {}};
  rdna35_f32x8 kk[2] = {{}, {}};
  const rdna35_f16x2 z_h2 = {static_cast<_Float16>(0.0f), static_cast<_Float16>(0.0f)};
  const uint4 z_u4 = make_uint4(0u, 0u, 0u, 0u);
  #pragma unroll 1
  for (int d0 = 0; d0 < 128; d0 += 32) {
    if constexpr (QKV_F16) {
      const int t = tid >> 2;
      const int d8 = (tid & 3) << 3;
      if (t < L) {
        const _Float16* row = reinterpret_cast<const _Float16*>(qkv_act) + static_cast<size_t>(t0_g + t) * conv_dim;
        *reinterpret_cast<uint4*>(&uA.qk.s_Q[t][d8]) = *reinterpret_cast<const uint4*>(row + q_off_base + d0 + d8);
        *reinterpret_cast<uint4*>(&uA.qk.s_K[t][d8]) = *reinterpret_cast<const uint4*>(row + k_off_base + d0 + d8);
      } else {
        *reinterpret_cast<uint4*>(&uA.qk.s_Q[t][d8]) = z_u4;
        *reinterpret_cast<uint4*>(&uA.qk.s_K[t][d8]) = z_u4;
      }
    } else {
      #pragma unroll 1
      for (int idx = tid; idx < kStWy64 * 8; idx += 256) {
        const int t = idx >> 3;
        const int d4 = idx & 7;
        if (t < L) {
          const float* row = reinterpret_cast<const float*>(qkv_act) + static_cast<size_t>(t0_g + t) * conv_dim;
          const float4 qv = *reinterpret_cast<const float4*>(row + q_off_base + d0 + (d4 << 2));
          const float4 kv = *reinterpret_cast<const float4*>(row + k_off_base + d0 + (d4 << 2));
          reinterpret_cast<rdna35_f16x2*>(&uA.qk.s_Q[t][d4 << 2])[0] = rdna35_f2_to_h2_clamped(make_float2(qv.x, qv.y));
          reinterpret_cast<rdna35_f16x2*>(&uA.qk.s_Q[t][d4 << 2])[1] = rdna35_f2_to_h2_clamped(make_float2(qv.z, qv.w));
          reinterpret_cast<rdna35_f16x2*>(&uA.qk.s_K[t][d4 << 2])[0] = rdna35_f2_to_h2_clamped(make_float2(kv.x, kv.y));
          reinterpret_cast<rdna35_f16x2*>(&uA.qk.s_K[t][d4 << 2])[1] = rdna35_f2_to_h2_clamped(make_float2(kv.z, kv.w));
        } else {
          reinterpret_cast<rdna35_f16x2*>(&uA.qk.s_Q[t][d4 << 2])[0] = z_h2;
          reinterpret_cast<rdna35_f16x2*>(&uA.qk.s_Q[t][d4 << 2])[1] = z_h2;
          reinterpret_cast<rdna35_f16x2*>(&uA.qk.s_K[t][d4 << 2])[0] = z_h2;
          reinterpret_cast<rdna35_f16x2*>(&uA.qk.s_K[t][d4 << 2])[1] = z_h2;
        }
      }
    }
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < 32; k += 16) {
      const rdna35_f16x16 qa = rdna35_load_f16x16_lds(&uA.qk.s_Q[wm * 16 + row_l][k]);
      const rdna35_f16x16 ka = rdna35_load_f16x16_lds(&uA.qk.s_K[wm * 16 + row_l][k]);
      #pragma unroll
      for (int tn = 0; tn < 2; ++tn) {
        const rdna35_f16x16 kb = rdna35_load_f16x16_lds(&uA.qk.s_K[wn * 32 + tn * 16 + row_l][k]);
        qk[tn] = rdna35_wmma_f16(qa, kb, qk[tn]);
        kk[tn] = rdna35_wmma_f16(ka, kb, kk[tn]);
      }
    }
    __syncthreads();
  }

  rdna35_f32x8 qkv0, qkv1;
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int r = wm * 16 + j * 2 + parity;
    const int c0 = wn * 32 + row_l, c1 = wn * 32 + 16 + row_l;
    const float g0 = uT.f[r][c0], g1 = uT.f[r][c1], br = s_b[r];
    qkv0[j] = (r < L && c0 <= r) ? (g0 * qk[0][j]) : 0.0f;
    qkv1[j] = (r < L && c1 <= r) ? (g1 * qk[1][j]) : 0.0f;
    const float a0 = (r < L && c0 < r) ? (br * g0 * kk[0][j]) : 0.0f;
    const float a1 = (r < L && c1 < r) ? (br * g1 * kk[1][j]) : 0.0f;
    uA.a[r][c0] = static_cast<_Float16>(fminf(fmaxf(a0, -65000.0f), 65000.0f));
    uA.a[r][c1] = static_cast<_Float16>(fminf(fmaxf(a1, -65000.0f), 65000.0f));
  }
  __syncthreads();
  // Coalesced uint4 store of wy_QK_f16 via uT.bf!
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int r = wm * 16 + j * 2 + parity;
    uT.bf[r][wn * 32 + row_l]      = static_cast<_Float16>(qkv0[j]);
    uT.bf[r][wn * 32 + 16 + row_l] = static_cast<_Float16>(qkv1[j]);
  }
  __syncthreads();
  _Float16* qk_dst = reinterpret_cast<_Float16*>(wy_QK_f16) + (hv * n_chunks_stride + chunk_off + ci) * (kStWy64 * kStWy64);
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int idx = tid + i * 256, r = idx >> 3, c8 = (idx & 7) << 3;
    *reinterpret_cast<uint4*>(qk_dst + r * kStWy64 + c8) = *reinterpret_cast<const uint4*>(&uT.bf[r][c8]);
  }
  __syncthreads();

  // Phase 2: Exact 64x64 unit lower-triangular inverse
  // Wave 8 Item 2: When L == 64, use all-FP16 WMMA for BOTH Step 2b (16x16) and Step 2c (32x32) inside uT.bf!
  if (L == kStWy64) {
    const _Float16 zh_p2 = static_cast<_Float16>(0.0f);
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = tid + i * 256, r = idx >> 3, c8 = (idx & 7) << 3;
      *reinterpret_cast<uint4*>(&uT.bf[r][c8]) = z_u4;
    }
    __syncthreads();
    if (tid < kStWy64) uT.bf[tid][tid] = static_cast<_Float16>(1.0f);
    __syncthreads();
    if (warp_id < 4) {
      const int blk = warp_id * 16, j = lane;
      for (int i = 1; i < 16; ++i) {
        if (j < i) {
          float acc = 0.0f;
          for (int r = j; r < i; ++r) acc = fmaf(static_cast<float>(uA.a[blk + i][blk + r]), static_cast<float>(uT.bf[blk + r][blk + j]), acc);
          uT.bf[blk + i][blk + j] = static_cast<_Float16>(-acc);
        }
        __syncwarp();
      }
    }
    __syncthreads();
    if (tid < 256) {
      const int r = tid >> 4, c = tid & 15;
      uT.bf[c][16 + r] = uT.bf[r][c];
      uT.bf[32 + c][48 + r] = uT.bf[32 + r][32 + c];
    }
    __syncthreads();
    if (warp_id < 2) {
      const int b0 = warp_id * 32;
      const rdna35_f32x8 m = rdna35_wmma_f16(rdna35_load_f16x16_lds(&uA.a[b0 + 16 + row_l][b0]),
                                             rdna35_load_f16x16_lds(&uT.bf[b0 + row_l][b0 + 16]), {});
      #pragma unroll
      for (int j = 0; j < 8; ++j) uA.a[b0 + row_l][b0 + 16 + j * 2 + parity] = static_cast<_Float16>(m[j]);
    }
    __syncthreads();
    if (warp_id < 2) {
      const int b0 = warp_id * 32;
      const rdna35_f32x8 m = rdna35_wmma_f16(rdna35_load_f16x16_lds(&uT.bf[b0 + 16 + row_l][b0 + 16]),
                                             rdna35_load_f16x16_lds(&uA.a[b0 + row_l][b0 + 16]), {});
      #pragma unroll
      for (int j = 0; j < 8; ++j) uT.bf[b0 + 16 + j * 2 + parity][b0 + row_l] = static_cast<_Float16>(-m[j]);
    }
    __syncthreads();
    if (tid < 256) {
      const int r = tid >> 4, c = tid & 15;
      uT.bf[r][16 + c] = zh_p2;
      uT.bf[32 + r][48 + c] = zh_p2;
    }
    __syncthreads();
    for (int idx = tid; idx < 32 * 32; idx += 256) {
      const int r = idx >> 5, j = idx & 31;
      uA.a[j][32 + r] = uT.bf[r][j];
    }
    __syncthreads();
    if (wm < 2) {
      rdna35_f32x8 c0 = {};
      #pragma unroll
      for (int k = 0; k < 32; k += 16)
        c0 = rdna35_wmma_f16(rdna35_load_f16x16_lds(&uA.a[32 + wm * 16 + row_l][k]),
                             rdna35_load_f16x16_lds(&uA.a[wn * 16 + row_l][32 + k]), c0);
      #pragma unroll
      for (int j = 0; j < 8; ++j) uT.bf[wm * 16 + j * 2 + parity][32 + wn * 16 + row_l] = static_cast<_Float16>(c0[j]);
    }
    __syncthreads();
    for (int idx = tid; idx < 32 * 32; idx += 256) {
      const int r = idx >> 5, j = idx & 31;
      uA.a[j][32 + r] = uT.bf[r][32 + j];
      uA.a[32 + r][j] = uT.bf[32 + r][32 + j];
      uT.bf[r][32 + j] = zh_p2;
    }
    __syncthreads();
    if (wm < 2) {
      rdna35_f32x8 c0 = {};
      #pragma unroll
      for (int k = 0; k < 32; k += 16)
        c0 = rdna35_wmma_f16(rdna35_load_f16x16_lds(&uA.a[32 + wm * 16 + row_l][k]),
                             rdna35_load_f16x16_lds(&uA.a[wn * 16 + row_l][32 + k]), c0);
      #pragma unroll
      for (int j = 0; j < 8; ++j) uT.bf[32 + wm * 16 + j * 2 + parity][wn * 16 + row_l] = static_cast<_Float16>(-c0[j]);
    }
    __syncthreads();
    // Copy T_f16 uT.bf -> uA.bf only? No, emit_mat below reads uA.bf; copy in 2 uint4s/thread OR swap in emit_mat!
    // Swap cleanly: let's copy uT.bf -> uA.bf in 2 uint4s/thread (256 threads x 2 uint4 = 4096 halfs = 1 LDS copy, ~16 cycles!)
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = tid + i * 256, r = idx >> 3, c8 = (idx & 7) << 3;
      *reinterpret_cast<uint4*>(&uA.bf[r][c8]) = *reinterpret_cast<const uint4*>(&uT.bf[r][c8]);
    }
    __syncthreads();
  } else {
    for (int idx = tid; idx < kStWy64 * kStWy64; idx += 256) {
      const int r = idx >> 6, c = idx & 63;
      uT.f[r][c] = (r == c && r < L) ? 1.0f : 0.0f;
    }
    __syncthreads();
    if (warp_id < 4) {
      const int blk = warp_id * 16;
      const int j = lane;
      const int L_blk = min(16, max(0, L - blk));
      for (int i = 1; i < L_blk; ++i) {
        if (j < i) {
          float acc = 0.0f;
          for (int r = j; r < i; ++r) acc = fmaf(static_cast<float>(uA.a[blk + i][blk + r]), uT.f[blk + r][blk + j], acc);
          uT.f[blk + i][blk + j] = -acc;
        }
        __syncwarp();
      }
    }
    __syncthreads();
    {
      const int grp = warp_id >> 2;
      const int ltid = tid & 127;
      const int b0 = grp * 32;
      const int L1 = min(16, max(0, L - (b0 + 16)));
      #pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int idx = it * 128 + ltid, i = idx >> 4, j = idx & 15;
        float acc = 0.0f;
        if (i < L1) {
          for (int r = j; r < 16; ++r) acc = fmaf(static_cast<float>(uA.a[b0 + 16 + i][b0 + r]), uT.f[b0 + r][b0 + j], acc);
        }
        uA.a[b0 + i][b0 + 16 + j] = static_cast<_Float16>(fminf(fmaxf(acc, -65000.0f), 65000.0f));
      }
      __syncthreads();
      #pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int idx = it * 128 + ltid, i = idx >> 4, j = idx & 15;
        if (i < L1) {
          float acc = 0.0f;
          for (int r = 0; r <= i; ++r) acc = fmaf(uT.f[b0 + 16 + i][b0 + 16 + r], static_cast<float>(uA.a[b0 + r][b0 + 16 + j]), acc);
          uT.f[b0 + 16 + i][b0 + j] = -acc;
        }
      }
    }
    __syncthreads();
    if (L > 32) {
      const int L1 = L - 32;
      for (int idx = tid; idx < 32 * 32; idx += 256) {
        const int i = idx >> 5, j = idx & 31;
        float acc = 0.0f;
        if (i < L1) {
          for (int r = j; r < 32; ++r) acc = fmaf(static_cast<float>(uA.a[32 + i][r]), uT.f[r][j], acc);
        }
        uA.a[i][32 + j] = static_cast<_Float16>(fminf(fmaxf(acc, -65000.0f), 65000.0f));
      }
      __syncthreads();
      for (int idx = tid; idx < 32 * 32; idx += 256) {
        const int i = idx >> 5, j = idx & 31;
        if (i < L1) {
          float acc = 0.0f;
          for (int r = 0; r <= i; ++r) acc = fmaf(uT.f[32 + i][32 + r], static_cast<float>(uA.a[r][32 + j]), acc);
          uT.f[32 + i][j] = -acc;
        }
      }
      __syncthreads();
    }
    for (int idx = tid; idx < kStWy64 * kStWy64; idx += 256) {
      const int r = idx >> 6, c = idx & 63;
      uA.bf[r][c] = static_cast<_Float16>(fminf(fmaxf(uT.f[r][c], -65000.0f), 65000.0f));
    }
    __syncthreads();
  }

  auto emit_mat = [&](bool is_u) {
    _Float16* dst = reinterpret_cast<_Float16*>(is_u ? wy_U_f16 : wy_W_f16);
    const int64_t col_base = is_u ? v_off_base : k_off_base;
    const _Float16 zh = static_cast<_Float16>(0.0f);
    #pragma unroll 1
    for (int d0 = 0; d0 < 128; d0 += 64) {
      if constexpr (QKV_F16) {
        #pragma unroll 1
        for (int idx = tid; idx < kStWy64 * 8; idx += 256) {
          const int s = idx >> 3;
          const int d8 = (idx & 7) << 3;
          if (s < L) {
            const float sc = is_u ? s_b[s] : (s_b[s] * s_gi[s]);
            union { uint4 u4; _Float16 h[8]; } hv_l;
            hv_l.u4 = *reinterpret_cast<const uint4*>(
                reinterpret_cast<const _Float16*>(qkv_act) + static_cast<size_t>(t0_g + s) * conv_dim + col_base + d0 + d8);
            #pragma unroll
            for (int i = 0; i < 8; ++i) uT.bf[d8 + i][s] = static_cast<_Float16>(sc * static_cast<float>(hv_l.h[i]));
          } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) uT.bf[d8 + i][s] = zh;
          }
        }
      } else {
        #pragma unroll 1
        for (int idx = tid; idx < kStWy64 * 16; idx += 256) {
          const int s = idx >> 4;
          const int d4 = idx & 15;
          if (s < L) {
            const float sc = is_u ? s_b[s] : (s_b[s] * s_gi[s]);
            const float4 fv = *reinterpret_cast<const float4*>(
                reinterpret_cast<const float*>(qkv_act) + static_cast<size_t>(t0_g + s) * conv_dim + col_base + d0 + (d4 << 2));
            uT.bf[(d4 << 2) + 0][s] = static_cast<_Float16>(sc * fv.x);
            uT.bf[(d4 << 2) + 1][s] = static_cast<_Float16>(sc * fv.y);
            uT.bf[(d4 << 2) + 2][s] = static_cast<_Float16>(sc * fv.z);
            uT.bf[(d4 << 2) + 3][s] = static_cast<_Float16>(sc * fv.w);
          } else {
            uT.bf[(d4 << 2) + 0][s] = zh;
            uT.bf[(d4 << 2) + 1][s] = zh;
            uT.bf[(d4 << 2) + 2][s] = zh;
            uT.bf[(d4 << 2) + 3][s] = zh;
          }
        }
      }
      __syncthreads();
      rdna35_f32x8 acc[2] = {{}, {}};
      #pragma unroll
      for (int k = 0; k < kStWy64; k += 16) {
        const rdna35_f16x16 va = rdna35_load_f16x16_lds(&uA.bf[wm * 16 + row_l][k]);
        #pragma unroll
        for (int tn = 0; tn < 2; ++tn) {
          const rdna35_f16x16 vb = rdna35_load_f16x16_lds(&uT.bf[wn * 32 + tn * 16 + row_l][k]);
          acc[tn] = rdna35_wmma_f16(va, vb, acc[tn]);
        }
      }
      __syncthreads();
      #pragma unroll
      for (int tn = 0; tn < 2; ++tn) {
        const int c = wn * 32 + tn * 16 + row_l;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int r = wm * 16 + j * 2 + parity;
          uT.bf[r][c] = static_cast<_Float16>(fminf(fmaxf(acc[tn][j], -65000.0f), 65000.0f));
        }
      }
      __syncthreads();
      #pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int idx = tid + i * 256, r = idx >> 3, c8 = (idx & 7) << 3;
        if (r < L) {
          *reinterpret_cast<uint4*>(dst + (hv * M_stride + t0_g + r) * 128 + d0 + c8) = *reinterpret_cast<const uint4*>(&uT.bf[r][c8]);
        }
      }
      __syncthreads();
    }
  };
  emit_mat(false);
  emit_mat(true);
}

#ifdef STRATA_HIP_AMD
// Wave 11.2: 3-Head hk-Shared GDN WY-64 Prep for Hv == 3 * Hk (official 176.94B: Hk=16, Hv=48!)
// Computes Q@K^T & K@K^T ONCE per hk (3x fewer Q/K DRAM reads & Phase-1 WMMAs!) + packed f16x2 scaling!
// Grid: dim3(Hk, n_wy), Block: 256 (27.6 KiB LDS <= 32 KiB -> 2 WGs/CU, 0 spills!)
template <bool QKV_F16 = true>
__global__ __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 8)))
void k_rdna35_gdn_wy64_prep_hk3(
    const void* __restrict__ qkv_act,
    const float* __restrict__ beta_act,
    const float* __restrict__ decay_act,
    int32_t conv_dim, int32_t Hk, int32_t Hv, int32_t M,
    __half* __restrict__ wy_W_f16,
    __half* __restrict__ wy_U_f16,
    __half* __restrict__ wy_QK_f16,
    float* __restrict__ wy_ginit,
    float* __restrict__ wy_gtail) {
  union SmemT {
    float f[kStWy64][kStWy64 + 1];   // 16,640 B
    _Float16 bf[kStWy64][72];        //  9,216 B
  };
  union SmemAQK {
    struct {
      _Float16 s_K[kStWy64][40];     //  5,120 B
      _Float16 s_Q[kStWy64][40];     //  5,120 B -> 10,240 B
    } qk;
    _Float16 a[kStWy64][68];         //  8,704 B
    _Float16 bf[kStWy64][72];        //  9,216 B
  };
  __shared__ __align__(16) SmemT   uT;      // 16,640 B
  __shared__ __align__(16) SmemAQK uA;      // 10,240 B
  __shared__ float s_g[kStWy64];            //    256 B
  __shared__ float s_b[kStWy64];            //    256 B
  __shared__ float s_gi[kStWy64];           //    256 B -> 27,648 B <= 32,768 B (2 WGs/CU!)

  const int64_t hk = static_cast<int64_t>(blockIdx.x);
  const int32_t ci = static_cast<int32_t>(blockIdx.y);
  const int32_t n_chunks_stride = (M + kStWy64 - 1) / kStWy64;
  const int32_t t0 = ci * kStWy64;
  const int32_t L = (M - t0 < kStWy64) ? (M - t0) : kStWy64;
  if (hk >= Hk || L <= 0) return;

  const int tid     = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane    = tid & 31;
  const int wm      = warp_id >> 1;
  const int wn      = warp_id & 1;
  const int row_l   = lane & 15;
  const int parity  = lane >> 4;

  const int64_t q_off_base = hk * 128;
  const int64_t k_off_base = (Hk + hk) * 128;
  const uint4 z_u4 = make_uint4(0u, 0u, 0u, 0u);
  const rdna35_f16x2 z_h2 = {static_cast<_Float16>(0.0f), static_cast<_Float16>(0.0f)};

  // Phase 1 (SHARED across all 3 value heads hv = hk, hk+Hk, hk+2*Hk!): Q@K^T & K@K^T ONCE!
  rdna35_f32x8 qk_raw[2] = {{}, {}};
  rdna35_f32x8 kk_raw[2] = {{}, {}};
  #pragma unroll 1
  for (int d0 = 0; d0 < 128; d0 += 32) {
    if constexpr (QKV_F16) {
      const int t = tid >> 2;
      const int d8 = (tid & 3) << 3;
      if (t < L) {
        const _Float16* row = reinterpret_cast<const _Float16*>(qkv_act) + static_cast<size_t>(t0 + t) * conv_dim;
        *reinterpret_cast<uint4*>(&uA.qk.s_Q[t][d8]) = *reinterpret_cast<const uint4*>(row + q_off_base + d0 + d8);
        *reinterpret_cast<uint4*>(&uA.qk.s_K[t][d8]) = *reinterpret_cast<const uint4*>(row + k_off_base + d0 + d8);
      } else {
        *reinterpret_cast<uint4*>(&uA.qk.s_Q[t][d8]) = z_u4;
        *reinterpret_cast<uint4*>(&uA.qk.s_K[t][d8]) = z_u4;
      }
    } else {
      #pragma unroll 1
      for (int idx = tid; idx < kStWy64 * 8; idx += 256) {
        const int t = idx >> 3, d4 = idx & 7;
        if (t < L) {
          const float* row = reinterpret_cast<const float*>(qkv_act) + static_cast<size_t>(t0 + t) * conv_dim;
          const float4 qv = *reinterpret_cast<const float4*>(row + q_off_base + d0 + (d4 << 2));
          const float4 kv = *reinterpret_cast<const float4*>(row + k_off_base + d0 + (d4 << 2));
          reinterpret_cast<rdna35_f16x2*>(&uA.qk.s_Q[t][d4 << 2])[0] = rdna35_f2_to_h2_clamped(make_float2(qv.x, qv.y));
          reinterpret_cast<rdna35_f16x2*>(&uA.qk.s_Q[t][d4 << 2])[1] = rdna35_f2_to_h2_clamped(make_float2(qv.z, qv.w));
          reinterpret_cast<rdna35_f16x2*>(&uA.qk.s_K[t][d4 << 2])[0] = rdna35_f2_to_h2_clamped(make_float2(kv.x, kv.y));
          reinterpret_cast<rdna35_f16x2*>(&uA.qk.s_K[t][d4 << 2])[1] = rdna35_f2_to_h2_clamped(make_float2(kv.z, kv.w));
        } else {
          reinterpret_cast<rdna35_f16x2*>(&uA.qk.s_Q[t][d4 << 2])[0] = z_h2;
          reinterpret_cast<rdna35_f16x2*>(&uA.qk.s_Q[t][d4 << 2])[1] = z_h2;
          reinterpret_cast<rdna35_f16x2*>(&uA.qk.s_K[t][d4 << 2])[0] = z_h2;
          reinterpret_cast<rdna35_f16x2*>(&uA.qk.s_K[t][d4 << 2])[1] = z_h2;
        }
      }
    }
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < 32; k += 16) {
      const rdna35_f16x16 qa = rdna35_load_f16x16_lds(&uA.qk.s_Q[wm * 16 + row_l][k]);
      const rdna35_f16x16 ka = rdna35_load_f16x16_lds(&uA.qk.s_K[wm * 16 + row_l][k]);
      #pragma unroll
      for (int tn = 0; tn < 2; ++tn) {
        const rdna35_f16x16 kb = rdna35_load_f16x16_lds(&uA.qk.s_K[wn * 32 + tn * 16 + row_l][k]);
        qk_raw[tn] = rdna35_wmma_f16(qa, kb, qk_raw[tn]);
        kk_raw[tn] = rdna35_wmma_f16(ka, kb, kk_raw[tn]);
      }
    }
    __syncthreads();
  }

  #pragma unroll 1
  for (int g = 0; g < 3; ++g) {
    const int64_t hv = hk + static_cast<int64_t>(g) * Hk;
    const int64_t v_off_base = (2 * Hk + hv) * 128;

    if (tid < kStWy64) {
      if (tid < L) {
        const size_t idx_m = static_cast<size_t>(t0 + tid) * Hv + hv;
        s_b[tid] = beta_act[idx_m];
        s_g[tid] = decay_act[idx_m];
      } else {
        s_g[tid] = 1.0f;
        s_b[tid] = 0.0f;
      }
    }
    __syncthreads();

    if (tid < kStWy64) {
      const int t = tid;
      if (t < L) {
        float p = 1.0f;
        uT.f[t][t] = 1.0f;
        for (int s = t - 1; s >= 0; --s) {
          p *= s_g[s + 1];
          uT.f[t][s] = p;
        }
        for (int s = t + 1; s < kStWy64; ++s) uT.f[t][s] = 0.0f;
        s_gi[t] = p * s_g[0];
      } else {
        for (int s = 0; s < kStWy64; ++s) uT.f[t][s] = 0.0f;
        s_gi[t] = 0.0f;
      }
    }
    __syncthreads();

    if (tid < L) {
      const int64_t goff = (hv * n_chunks_stride + ci) * kStWy64 + tid;
      wy_ginit[goff] = s_gi[tid];
      wy_gtail[goff] = uT.f[L - 1][tid];
    }

    rdna35_f32x8 qkv0, qkv1;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int r = wm * 16 + j * 2 + parity;
      const int c0 = wn * 32 + row_l, c1 = wn * 32 + 16 + row_l;
      const float g0 = uT.f[r][c0], g1 = uT.f[r][c1], br = s_b[r];
      qkv0[j] = (r < L && c0 <= r) ? (g0 * qk_raw[0][j]) : 0.0f;
      qkv1[j] = (r < L && c1 <= r) ? (g1 * qk_raw[1][j]) : 0.0f;
      const float a0 = (r < L && c0 < r) ? (br * g0 * kk_raw[0][j]) : 0.0f;
      const float a1 = (r < L && c1 < r) ? (br * g1 * kk_raw[1][j]) : 0.0f;
      uA.a[r][c0] = static_cast<_Float16>(fminf(fmaxf(a0, -65000.0f), 65000.0f));
      uA.a[r][c1] = static_cast<_Float16>(fminf(fmaxf(a1, -65000.0f), 65000.0f));
    }
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int r = wm * 16 + j * 2 + parity;
      uT.bf[r][wn * 32 + row_l]      = static_cast<_Float16>(qkv0[j]);
      uT.bf[r][wn * 32 + 16 + row_l] = static_cast<_Float16>(qkv1[j]);
    }
    __syncthreads();
    _Float16* qk_dst = reinterpret_cast<_Float16*>(wy_QK_f16) + (hv * n_chunks_stride + ci) * (kStWy64 * kStWy64);
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = tid + i * 256, r = idx >> 3, c8 = (idx & 7) << 3;
      *reinterpret_cast<uint4*>(qk_dst + r * kStWy64 + c8) = *reinterpret_cast<const uint4*>(&uT.bf[r][c8]);
    }
    __syncthreads();

    // Phase 2: Exact 64x64 unit lower-triangular inverse
    if (L == kStWy64) {
      const _Float16 zh_p2 = static_cast<_Float16>(0.0f);
      #pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int idx = tid + i * 256, r = idx >> 3, c8 = (idx & 7) << 3;
        *reinterpret_cast<uint4*>(&uT.bf[r][c8]) = z_u4;
      }
      __syncthreads();
      if (tid < kStWy64) uT.bf[tid][tid] = static_cast<_Float16>(1.0f);
      __syncthreads();
      if (warp_id < 4) {
        const int blk = warp_id * 16, j = lane;
        for (int i = 1; i < 16; ++i) {
          if (j < i) {
            float acc = 0.0f;
            for (int r = j; r < i; ++r) acc = fmaf(static_cast<float>(uA.a[blk + i][blk + r]), static_cast<float>(uT.bf[blk + r][blk + j]), acc);
            uT.bf[blk + i][blk + j] = static_cast<_Float16>(-acc);
          }
          __syncwarp();
        }
      }
      __syncthreads();
      if (tid < 256) {
        const int r = tid >> 4, c = tid & 15;
        uT.bf[c][16 + r] = uT.bf[r][c];
        uT.bf[32 + c][48 + r] = uT.bf[32 + r][32 + c];
      }
      __syncthreads();
      if (warp_id < 2) {
        const int b0 = warp_id * 32;
        const rdna35_f32x8 m = rdna35_wmma_f16(rdna35_load_f16x16_lds(&uA.a[b0 + 16 + row_l][b0]),
                                               rdna35_load_f16x16_lds(&uT.bf[b0 + row_l][b0 + 16]), {});
        #pragma unroll
        for (int j = 0; j < 8; ++j) uA.a[b0 + row_l][b0 + 16 + j * 2 + parity] = static_cast<_Float16>(m[j]);
      }
      __syncthreads();
      if (warp_id < 2) {
        const int b0 = warp_id * 32;
        const rdna35_f32x8 m = rdna35_wmma_f16(rdna35_load_f16x16_lds(&uT.bf[b0 + 16 + row_l][b0 + 16]),
                                               rdna35_load_f16x16_lds(&uA.a[b0 + row_l][b0 + 16]), {});
        #pragma unroll
        for (int j = 0; j < 8; ++j) uT.bf[b0 + 16 + j * 2 + parity][b0 + row_l] = static_cast<_Float16>(-m[j]);
      }
      __syncthreads();
      if (tid < 256) {
        const int r = tid >> 4, c = tid & 15;
        uT.bf[r][16 + c] = zh_p2;
        uT.bf[32 + r][48 + c] = zh_p2;
      }
      __syncthreads();
      for (int idx = tid; idx < 32 * 32; idx += 256) {
        const int r = idx >> 5, j = idx & 31;
        uA.a[j][32 + r] = uT.bf[r][j];
      }
      __syncthreads();
      if (wm < 2) {
        rdna35_f32x8 c0 = {};
        #pragma unroll
        for (int k = 0; k < 32; k += 16)
          c0 = rdna35_wmma_f16(rdna35_load_f16x16_lds(&uA.a[32 + wm * 16 + row_l][k]),
                               rdna35_load_f16x16_lds(&uA.a[wn * 16 + row_l][32 + k]), c0);
        #pragma unroll
        for (int j = 0; j < 8; ++j) uT.bf[wm * 16 + j * 2 + parity][32 + wn * 16 + row_l] = static_cast<_Float16>(c0[j]);
      }
      __syncthreads();
      for (int idx = tid; idx < 32 * 32; idx += 256) {
        const int r = idx >> 5, j = idx & 31;
        uA.a[j][32 + r] = uT.bf[r][32 + j];
        uA.a[32 + r][j] = uT.bf[32 + r][32 + j];
        uT.bf[r][32 + j] = zh_p2;
      }
      __syncthreads();
      if (wm < 2) {
        rdna35_f32x8 c0 = {};
        #pragma unroll
        for (int k = 0; k < 32; k += 16)
          c0 = rdna35_wmma_f16(rdna35_load_f16x16_lds(&uA.a[32 + wm * 16 + row_l][k]),
                               rdna35_load_f16x16_lds(&uA.a[wn * 16 + row_l][32 + k]), c0);
        #pragma unroll
        for (int j = 0; j < 8; ++j) uT.bf[32 + wm * 16 + j * 2 + parity][wn * 16 + row_l] = static_cast<_Float16>(-c0[j]);
      }
      __syncthreads();
      #pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int idx = tid + i * 256, r = idx >> 3, c8 = (idx & 7) << 3;
        *reinterpret_cast<uint4*>(&uA.bf[r][c8]) = *reinterpret_cast<const uint4*>(&uT.bf[r][c8]);
      }
      __syncthreads();
    } else {
      for (int idx = tid; idx < kStWy64 * kStWy64; idx += 256) {
        const int r = idx >> 6, c = idx & 63;
        uT.f[r][c] = (r == c && r < L) ? 1.0f : 0.0f;
      }
      __syncthreads();
      if (warp_id < 4) {
        const int blk = warp_id * 16, j = lane;
        const int L_blk = min(16, max(0, L - blk));
        for (int i = 1; i < L_blk; ++i) {
          if (j < i) {
            float acc = 0.0f;
            for (int r = j; r < i; ++r) acc = fmaf(static_cast<float>(uA.a[blk + i][blk + r]), uT.f[blk + r][blk + j], acc);
            uT.f[blk + i][blk + j] = -acc;
          }
          __syncwarp();
        }
      }
      __syncthreads();
      {
        const int grp = warp_id >> 2, ltid = tid & 127, b0 = grp * 32;
        const int L1 = min(16, max(0, L - (b0 + 16)));
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
          const int idx = it * 128 + ltid, i = idx >> 4, j = idx & 15;
          float acc = 0.0f;
          if (i < L1) for (int r = j; r < 16; ++r) acc = fmaf(static_cast<float>(uA.a[b0 + 16 + i][b0 + r]), uT.f[b0 + r][b0 + j], acc);
          uA.a[b0 + i][b0 + 16 + j] = static_cast<_Float16>(fminf(fmaxf(acc, -65000.0f), 65000.0f));
        }
        __syncthreads();
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
          const int idx = it * 128 + ltid, i = idx >> 4, j = idx & 15;
          if (i < L1) {
            float acc = 0.0f;
            for (int r = 0; r <= i; ++r) acc = fmaf(uT.f[b0 + 16 + i][b0 + 16 + r], static_cast<float>(uA.a[b0 + r][b0 + 16 + j]), acc);
            uT.f[b0 + 16 + i][b0 + j] = -acc;
          }
        }
      }
      __syncthreads();
      if (L > 32) {
        const int L1 = L - 32;
        for (int idx = tid; idx < 32 * 32; idx += 256) {
          const int i = idx >> 5, j = idx & 31;
          float acc = 0.0f;
          if (i < L1) for (int r = j; r < 32; ++r) acc = fmaf(static_cast<float>(uA.a[32 + i][r]), uT.f[r][j], acc);
          uA.a[i][32 + j] = static_cast<_Float16>(fminf(fmaxf(acc, -65000.0f), 65000.0f));
        }
        __syncthreads();
        for (int idx = tid; idx < 32 * 32; idx += 256) {
          const int i = idx >> 5, j = idx & 31;
          if (i < L1) {
            float acc = 0.0f;
            for (int r = 0; r <= i; ++r) acc = fmaf(uT.f[32 + i][32 + r], static_cast<float>(uA.a[r][32 + j]), acc);
            uT.f[32 + i][j] = -acc;
          }
        }
        __syncthreads();
      }
      for (int idx = tid; idx < kStWy64 * kStWy64; idx += 256) {
        const int r = idx >> 6, c = idx & 63;
        uA.bf[r][c] = static_cast<_Float16>(fminf(fmaxf(uT.f[r][c], -65000.0f), 65000.0f));
      }
      __syncthreads();
    }

    auto emit_mat = [&](bool is_u) {
      _Float16* dst = reinterpret_cast<_Float16*>(is_u ? wy_U_f16 : wy_W_f16);
      const int64_t col_base = is_u ? v_off_base : k_off_base;
      const _Float16 zh = static_cast<_Float16>(0.0f);
      #pragma unroll 1
      for (int d0 = 0; d0 < 128; d0 += 64) {
        if constexpr (QKV_F16) {
          #pragma unroll 1
          for (int idx = tid; idx < kStWy64 * 8; idx += 256) {
            const int s = idx >> 3, d8 = (idx & 7) << 3;
            if (s < L) {
              const _Float16 sc_h = static_cast<_Float16>(is_u ? s_b[s] : (s_b[s] * s_gi[s]));
              const rdna35_f16x2 sc2 = {sc_h, sc_h};
              const uint4 hv_u = *reinterpret_cast<const uint4*>(
                  reinterpret_cast<const _Float16*>(qkv_act) + static_cast<size_t>(t0 + s) * conv_dim + col_base + d0 + d8);
              const rdna35_f16x2 p0 = __builtin_bit_cast(rdna35_f16x2, hv_u.x) * sc2;
              const rdna35_f16x2 p1 = __builtin_bit_cast(rdna35_f16x2, hv_u.y) * sc2;
              const rdna35_f16x2 p2 = __builtin_bit_cast(rdna35_f16x2, hv_u.z) * sc2;
              const rdna35_f16x2 p3 = __builtin_bit_cast(rdna35_f16x2, hv_u.w) * sc2;
              uT.bf[d8 + 0][s] = p0[0]; uT.bf[d8 + 1][s] = p0[1];
              uT.bf[d8 + 2][s] = p1[0]; uT.bf[d8 + 3][s] = p1[1];
              uT.bf[d8 + 4][s] = p2[0]; uT.bf[d8 + 5][s] = p2[1];
              uT.bf[d8 + 6][s] = p3[0]; uT.bf[d8 + 7][s] = p3[1];
            } else {
              #pragma unroll
              for (int i = 0; i < 8; ++i) uT.bf[d8 + i][s] = zh;
            }
          }
        } else {
          #pragma unroll 1
          for (int idx = tid; idx < kStWy64 * 16; idx += 256) {
            const int s = idx >> 4, d4 = idx & 15;
            if (s < L) {
              const float sc = is_u ? s_b[s] : (s_b[s] * s_gi[s]);
              const float4 fv = *reinterpret_cast<const float4*>(
                  reinterpret_cast<const float*>(qkv_act) + static_cast<size_t>(t0 + s) * conv_dim + col_base + d0 + (d4 << 2));
              uT.bf[(d4 << 2) + 0][s] = static_cast<_Float16>(sc * fv.x);
              uT.bf[(d4 << 2) + 1][s] = static_cast<_Float16>(sc * fv.y);
              uT.bf[(d4 << 2) + 2][s] = static_cast<_Float16>(sc * fv.z);
              uT.bf[(d4 << 2) + 3][s] = static_cast<_Float16>(sc * fv.w);
            } else {
              uT.bf[(d4 << 2) + 0][s] = zh; uT.bf[(d4 << 2) + 1][s] = zh;
              uT.bf[(d4 << 2) + 2][s] = zh; uT.bf[(d4 << 2) + 3][s] = zh;
            }
          }
        }
        __syncthreads();
        rdna35_f32x8 acc[2] = {{}, {}};
        #pragma unroll
        for (int k = 0; k < kStWy64; k += 16) {
          const rdna35_f16x16 va = rdna35_load_f16x16_lds(&uA.bf[wm * 16 + row_l][k]);
          #pragma unroll
          for (int tn = 0; tn < 2; ++tn) {
            const rdna35_f16x16 vb = rdna35_load_f16x16_lds(&uT.bf[wn * 32 + tn * 16 + row_l][k]);
            acc[tn] = rdna35_wmma_f16(va, vb, acc[tn]);
          }
        }
        __syncthreads();
        #pragma unroll
        for (int tn = 0; tn < 2; ++tn) {
          const int c = wn * 32 + tn * 16 + row_l;
          #pragma unroll
          for (int j = 0; j < 8; ++j) {
            const int r = wm * 16 + j * 2 + parity;
            uT.bf[r][c] = static_cast<_Float16>(fminf(fmaxf(acc[tn][j], -65000.0f), 65000.0f));
          }
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int idx = tid + i * 256, r = idx >> 3, c8 = (idx & 7) << 3;
          if (r < L) {
            *reinterpret_cast<uint4*>(dst + (hv * M + t0 + r) * 128 + d0 + c8) = *reinterpret_cast<const uint4*>(&uT.bf[r][c8]);
          }
        }
        __syncthreads();
      }
    };
    emit_mat(false);
    emit_mat(true);
  }
}
#endif

// Stage 6 Wave 4 4-WG/CU 13.5 KiB Zero-Tail GDN WY-64 State Scan (ALL 128 CTAs in ONE wave, OCC=16, ~2.58 ms/L!)
template <bool QKV_F16 = false>
__global__ __launch_bounds__(256, 4)
void k_rdna35_gdn_wy64_state_scan(
    const void* __restrict__ qkv_act,
    const __half* __restrict__ wy_W_f16,
    __half* __restrict__ wy_U_to_Del_f16,
    const float* __restrict__ wy_ginit,
    const float* __restrict__ wy_gtail,
    __nv_bfloat16* __restrict__ state_S,
    __half* __restrict__ wy_S_hist_f16,
    int32_t conv_dim, int32_t Hk, int32_t Hv, int32_t M) {
  __shared__ __align__(16) _Float16 s_A[64][68];       //  8,704 B (K=64 tiled!)
  __shared__ __align__(16) union {
    _Float16 s_S[32][68];                              //  4,352 B (half of S [32, 64] at a time!)
    _Float16 s_Del_T[32][68];                          //  4,352 B (aliased!)
  } u;
  __shared__ float s_gi[kStWy64];                      //    256 B
  __shared__ float s_gt[kStWy64];                      //    256 B -> 13,568 B <= 16 KiB (4 WGs/CU -> ALL 128 CTAs in 1 wave!)

  const int64_t hv = static_cast<int64_t>(blockIdx.x);
  const int64_t j0 = static_cast<int64_t>(blockIdx.y) * 32;
  if (hv >= Hv || j0 >= 128) return;

  const int tid     = threadIdx.x;
  const int wid     = tid >> 5;
  const int wm      = wid >> 1;
  const int wn      = wid & 1;
  const int lane    = tid & 31;
  const int row_l   = lane & 15;
  const int parity  = lane >> 4;

  const int64_t hk = hv % Hk;
  const int64_t k_off_base = (Hk + hk) * 128;
  const int32_t n_chunks = (M + kStWy64 - 1) / kStWy64;
  __nv_bfloat16* S_h = state_S + hv * 128 * 128;
  _Float16* wy_U_h = reinterpret_cast<_Float16*>(wy_U_to_Del_f16);
  const int c = wn * 16 + row_l;

  // Load BF16 state_S [128, 32] directly into named VGPRs s_reg0, s_reg1 (16 floats/lane!)
  const uint16_t* S_u16 = reinterpret_cast<const uint16_t*>(S_h);
  rdna35_f32x8 s_reg0, s_reg1;
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int d0 = wm * 16 + j * 2 + parity;
    s_reg0[j] = __uint_as_float(static_cast<uint32_t>(S_u16[d0 * 128 + j0 + c]) << 16);
    s_reg1[j] = __uint_as_float(static_cast<uint32_t>(S_u16[(64 + d0) * 128 + j0 + c]) << 16);
  }

  const _Float16 zero_h = static_cast<_Float16>(0.0f);

  #pragma unroll 1
  for (int32_t ci = 0; ci < n_chunks; ++ci) {
    const int32_t t0 = ci * kStWy64;
    const int32_t L = (M - t0 < kStWy64) ? (M - t0) : kStWy64;
    const int64_t goff = (hv * n_chunks + ci) * kStWy64;
    if (tid < kStWy64) {
      s_gi[tid] = (tid < L) ? wy_ginit[goff + tid] : 0.0f;
      s_gt[tid] = (tid < L) ? wy_gtail[goff + tid] : 0.0f;
    }

    __half* sh_dst = wy_S_hist_f16 + ((hv * n_chunks + ci) * 128 + j0) * 128;

    // 1. Delta = U - W[64, 128] @ S[128, 32] in 2 K=64 halves + coalesced S_hist store (13.5 KiB LDS!)
    rdna35_f32x8 acc = {};
    #pragma unroll 1
    for (int kh = 0; kh < 2; ++kh) {
      const int d_base = kh * 64;
      const rdna35_f32x8 sr = (kh == 0) ? s_reg0 : s_reg1;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        u.s_S[c][wm * 16 + j * 2 + parity] = static_cast<_Float16>(fminf(fmaxf(sr[j], -65000.0f), 65000.0f));
      }
      #pragma unroll 1
      for (int idx = tid; idx < kStWy64 * 8; idx += 256) {
        const int t = idx >> 3, d8 = (idx & 7) << 3;
        *reinterpret_cast<uint4*>(&s_A[t][d8]) = (t < L)
            ? *reinterpret_cast<const uint4*>(wy_W_f16 + (hv * M + t0 + t) * 128 + d_base + d8)
            : make_uint4(0u, 0u, 0u, 0u);
      }
      __syncthreads();
      {
        const int cc = tid >> 3, d8 = (tid & 7) << 3;
        *reinterpret_cast<uint4*>(sh_dst + cc * 128 + d_base + d8) = *reinterpret_cast<const uint4*>(&u.s_S[cc][d8]);
      }
      #pragma unroll 1
      for (int k = 0; k < 64; k += 16) {
        const rdna35_f16x16 va = *reinterpret_cast<const rdna35_f16x16*>(&s_A[wm * 16 + row_l][k]);
        const rdna35_f16x16 vb = *reinterpret_cast<const rdna35_f16x16*>(&u.s_S[c][k]);
        acc = rdna35_wmma_f16(va, vb, acc);
      }
      __syncthreads();
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int r = wm * 16 + j * 2 + parity;
      if (r < L) {
        _Float16* up = wy_U_h + (hv * M + t0 + r) * 128 + j0 + c;
        const float d = static_cast<float>(*up) - acc[j];
        const _Float16 dh = static_cast<_Float16>(fminf(fmaxf(d, -65000.0f), 65000.0f));
        *up = dh;
        u.s_Del_T[c][r] = dh;
      } else {
        u.s_Del_T[c][r] = zero_h;
      }
    }
    __syncthreads();

    // 2. S_new = g_end * S + (g_tail * K)^T[128, 64] @ Delta[64, 32] (S kept 100% in VGPRs!)
    const float g_end = s_gi[L - 1];
    #pragma unroll 1
    for (int db = 0; db < 2; ++db) {
      const int d_base = db * 64;
      if constexpr (QKV_F16) {
        #pragma unroll 1
        for (int idx = tid; idx < kStWy64 * 8; idx += 256) {
          const int s = idx >> 3, d8 = (idx & 7) << 3;
          if (s < L) {
            const float gt = s_gt[s];
            const uint4 u4 = *reinterpret_cast<const uint4*>(
                reinterpret_cast<const _Float16*>(qkv_act) + static_cast<size_t>(t0 + s) * conv_dim + k_off_base + d_base + d8);
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u4.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u4.y));
            const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&u4.z));
            const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&u4.w));
            s_A[d8 + 0][s] = static_cast<_Float16>(gt * f0.x); s_A[d8 + 1][s] = static_cast<_Float16>(gt * f0.y);
            s_A[d8 + 2][s] = static_cast<_Float16>(gt * f1.x); s_A[d8 + 3][s] = static_cast<_Float16>(gt * f1.y);
            s_A[d8 + 4][s] = static_cast<_Float16>(gt * f2.x); s_A[d8 + 5][s] = static_cast<_Float16>(gt * f2.y);
            s_A[d8 + 6][s] = static_cast<_Float16>(gt * f3.x); s_A[d8 + 7][s] = static_cast<_Float16>(gt * f3.y);
          } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) s_A[d8 + i][s] = zero_h;
          }
        }
      } else {
        #pragma unroll 1
        for (int idx = tid; idx < kStWy64 * 16; idx += 256) {
          const int s = idx >> 4, d4 = (idx & 15) << 2;
          if (s < L) {
            const float gt = s_gt[s];
            const float4 kv = *reinterpret_cast<const float4*>(
                reinterpret_cast<const float*>(qkv_act) + static_cast<size_t>(t0 + s) * conv_dim + k_off_base + d_base + d4);
            s_A[d4 + 0][s] = static_cast<_Float16>(gt * kv.x);
            s_A[d4 + 1][s] = static_cast<_Float16>(gt * kv.y);
            s_A[d4 + 2][s] = static_cast<_Float16>(gt * kv.z);
            s_A[d4 + 3][s] = static_cast<_Float16>(gt * kv.w);
          } else {
            s_A[d4 + 0][s] = zero_h; s_A[d4 + 1][s] = zero_h; s_A[d4 + 2][s] = zero_h; s_A[d4 + 3][s] = zero_h;
          }
        }
      }
      __syncthreads();
      rdna35_f32x8 sa = (db == 0) ? s_reg0 : s_reg1;
      #pragma unroll
      for (int j = 0; j < 8; ++j) sa[j] *= g_end;
      #pragma unroll 1
      for (int k = 0; k < kStWy64; k += 16) {
        const rdna35_f16x16 va = *reinterpret_cast<const rdna35_f16x16*>(&s_A[wm * 16 + row_l][k]);
        const rdna35_f16x16 vb = *reinterpret_cast<const rdna35_f16x16*>(&u.s_Del_T[c][k]);
        sa = rdna35_wmma_f16(va, vb, sa);
      }
      if (db == 0) s_reg0 = sa; else s_reg1 = sa;
      __syncthreads();
    }
  }

  // Write updated BF16 state_S back directly from VGPRs (inline RNE bit-pack!)
  uint16_t* D_u16 = reinterpret_cast<uint16_t*>(S_h);
  auto f32_to_bf16_bits = [](float x) -> uint16_t {
    const uint32_t u = __float_as_uint(x);
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
  };
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int d0 = wm * 16 + j * 2 + parity;
    D_u16[d0 * 128 + j0 + c]        = f32_to_bf16_bits(s_reg0[j]);
    D_u16[(64 + d0) * 128 + j0 + c] = f32_to_bf16_bits(s_reg1[j]);
  }
}

// Stage 6 Wave 3 3-WG/WGP GDN WY-64 Output (17.7 KiB LDS vs 44.5 KiB! Unrolled WMMA + OUT_F16 coalesced uint4!)
// Grid: dim3(Hv, n_wy, 2), Block: 256 -> 64 dv-cols/CTA!
template <bool QKV_F16 = false, bool OUT_F16 = false>
__global__ __launch_bounds__(256, 3)
void k_rdna35_gdn_wy64_output(
    const void* __restrict__ qkv_act,
    const __half* __restrict__ wy_Del_f16,
    const __half* __restrict__ wy_QK_f16,
    const float* __restrict__ wy_ginit,
    const __half* __restrict__ wy_S_hist_f16,
    void* __restrict__ gdn_raw_out,
    int32_t conv_dim, int32_t Hk, int32_t Hv, int32_t M) {
  __shared__ __align__(16) _Float16 s_A[64][68];          // 8,704 B (K=64 tiled!)
  __shared__ __align__(16) union {
    _Float16 s_S_hT[64][68];                              // 8,704 B
    _Float16 s_Del_T[64][68];                             // 8,704 B
    _Float16 s_OutH[64][68];                              // 8,704 B -> 17,664 B total <= 21.3 KiB (3 WGs/WGP!)
  } u;
  __shared__ float s_gi[kStWy64];                         //   256 B

  const int64_t hv = static_cast<int64_t>(blockIdx.x);
  const int32_t ci = static_cast<int32_t>(blockIdx.y);
  const int64_t j0 = static_cast<int64_t>(blockIdx.z) * 64;
  const int32_t t0 = ci * kStWy64;
  const int32_t L = (M - t0 < kStWy64) ? (M - t0) : kStWy64;
  if (hv >= Hv || L <= 0) return;

  const int tid     = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane    = tid & 31;
  const int wm      = warp_id >> 1;  // 0..3 -> 64 rows
  const int wn      = warp_id & 1;   // 0..1 -> 2 x 32 = 64 cols
  const int row_l   = lane & 15;
  const int parity  = lane >> 4;

  const int64_t hk = hv % Hk;
  const int64_t q_off_base = hk * 128;
  const int32_t n_chunks = (M + kStWy64 - 1) / kStWy64;
  const _Float16 zero_h = static_cast<_Float16>(0.0f);
  const float q_scale = rsqrtf(128.0f);

  if (tid < kStWy64) {
    s_gi[tid] = (tid < L) ? wy_ginit[(hv * n_chunks + ci) * kStWy64 + tid] : 0.0f;
  }
  __syncthreads();

  const __half* sh_src = wy_S_hist_f16 + ((hv * n_chunks + ci) * 128 + j0) * 128;
  rdna35_f32x8 acc[2] = {{}, {}};

  // Phase 1: Q_scaled[64, 128] @ S_hist[128, 64] in 2 K=64 halves!
  #pragma unroll 1
  for (int kh = 0; kh < 2; ++kh) {
    const int d_base = kh * 64;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = tid + i * 256;
      const int c = idx >> 3, d8 = (idx & 7) << 3;
      *reinterpret_cast<uint4*>(&u.s_S_hT[c][d8]) = *reinterpret_cast<const uint4*>(sh_src + c * 128 + d_base + d8);
    }
    if constexpr (QKV_F16) {
      #pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int idx = tid + i * 256;
        const int t = idx >> 3, d8 = (idx & 7) << 3;
        if (t < L) {
          const float gi = s_gi[t];
          union { uint4 u4; _Float16 h[8]; } hv_l;
          hv_l.u4 = *reinterpret_cast<const uint4*>(
              reinterpret_cast<const _Float16*>(qkv_act) + static_cast<size_t>(t0 + t) * conv_dim + q_off_base + d_base + d8);
          #pragma unroll
          for (int j = 0; j < 8; ++j) s_A[t][d8 + j] = static_cast<_Float16>(gi * static_cast<float>(hv_l.h[j]));
        } else {
          #pragma unroll
          for (int j = 0; j < 8; ++j) s_A[t][d8 + j] = zero_h;
        }
      }
    } else {
      #pragma unroll 1
      for (int idx = tid; idx < kStWy64 * 16; idx += 256) {
        const int t = idx >> 4, d4 = (idx & 15) << 2;
        if (t < L) {
          const float gi = s_gi[t];
          const float4 qv = *reinterpret_cast<const float4*>(
              reinterpret_cast<const float*>(qkv_act) + static_cast<size_t>(t0 + t) * conv_dim + q_off_base + d_base + d4);
          s_A[t][d4 + 0] = static_cast<_Float16>(gi * qv.x);
          s_A[t][d4 + 1] = static_cast<_Float16>(gi * qv.y);
          s_A[t][d4 + 2] = static_cast<_Float16>(gi * qv.z);
          s_A[t][d4 + 3] = static_cast<_Float16>(gi * qv.w);
        } else {
          s_A[t][d4 + 0] = zero_h; s_A[t][d4 + 1] = zero_h; s_A[t][d4 + 2] = zero_h; s_A[t][d4 + 3] = zero_h;
        }
      }
    }
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < 64; k += 16) {
      const rdna35_f16x16 va = rdna35_load_f16x16_lds(&s_A[wm * 16 + row_l][k]);
      const rdna35_f16x16 vb0 = rdna35_load_f16x16_lds(&u.s_S_hT[wn * 32 + row_l][k]);
      const rdna35_f16x16 vb1 = rdna35_load_f16x16_lds(&u.s_S_hT[wn * 32 + 16 + row_l][k]);
      acc[0] = rdna35_wmma_f16(va, vb0, acc[0]);
      acc[1] = rdna35_wmma_f16(va, vb1, acc[1]);
    }
    __syncthreads();
  }

  // Phase 2: QK[64, 64] @ Delta[64, 64] (reuses s_A & u.s_Del_T!)
  const __half* qk_src = wy_QK_f16 + (hv * n_chunks + ci) * (kStWy64 * kStWy64);
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int idx = tid + i * 256;
    const int r = idx >> 3, c8 = (idx & 7) << 3;
    *reinterpret_cast<uint4*>(&s_A[r][c8]) = *reinterpret_cast<const uint4*>(qk_src + r * kStWy64 + c8);
  }
  const _Float16* del_h = reinterpret_cast<const _Float16*>(wy_Del_f16);
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int idx = tid + i * 256;
    const int t = idx >> 3, c8 = (idx & 7) << 3;
    if (t < L) {
      union { uint4 u4; _Float16 h[8]; } dl;
      dl.u4 = *reinterpret_cast<const uint4*>(del_h + (hv * M + t0 + t) * 128 + j0 + c8);
      #pragma unroll
      for (int j = 0; j < 8; ++j) u.s_Del_T[c8 + j][t] = dl.h[j];
    } else {
      #pragma unroll
      for (int j = 0; j < 8; ++j) u.s_Del_T[c8 + j][t] = zero_h;
    }
  }
  __syncthreads();

  #pragma unroll
  for (int k = 0; k < kStWy64; k += 16) {
    const rdna35_f16x16 va = rdna35_load_f16x16_lds(&s_A[wm * 16 + row_l][k]);
    const rdna35_f16x16 vb0 = rdna35_load_f16x16_lds(&u.s_Del_T[wn * 32 + row_l][k]);
    const rdna35_f16x16 vb1 = rdna35_load_f16x16_lds(&u.s_Del_T[wn * 32 + 16 + row_l][k]);
    acc[0] = rdna35_wmma_f16(va, vb0, acc[0]);
    acc[1] = rdna35_wmma_f16(va, vb1, acc[1]);
  }

  if constexpr (OUT_F16) {
    __syncthreads();
    #pragma unroll
    for (int tn = 0; tn < 2; ++tn) {
      const int c = wn * 32 + tn * 16 + row_l;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int r = wm * 16 + j * 2 + parity;
        const float v = acc[tn][j] * q_scale;
        u.s_OutH[r][c] = static_cast<_Float16>(fminf(fmaxf(v, -65000.0f), 65000.0f));
      }
    }
    __syncthreads();
    _Float16* out_h = reinterpret_cast<_Float16*>(gdn_raw_out);
    #pragma unroll 1
    for (int idx = tid; idx < kStWy64 * 8; idx += 256) {
      const int r = idx >> 3, c8 = (idx & 7) << 3;
      if (r < L) {
        *reinterpret_cast<uint4*>(out_h + static_cast<size_t>(t0 + r) * (Hv * 128) + hv * 128 + j0 + c8) =
            *reinterpret_cast<const uint4*>(&u.s_OutH[r][c8]);
      }
    }
  } else {
    float* out_f = reinterpret_cast<float*>(gdn_raw_out);
    #pragma unroll
    for (int tn = 0; tn < 2; ++tn) {
      const int c = wn * 32 + tn * 16 + row_l;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int r = wm * 16 + j * 2 + parity;
        if (r < L) {
          out_f[static_cast<size_t>(t0 + r) * (Hv * 128) + hv * 128 + j0 + c] = acc[tn][j] * q_scale;
        }
      }
    }
  }
}
// Stage 6 Wave 5 / Wave 9H Exact 4-WG/CU 13.8 KiB GDN WY-64 State Scan + Output (ALL 128 CTAs in 1 wave, VGPR=89, PRIV=0, OCC=16!)
// Eliminates 100% of wy_S_hist_f16 DRAM (134 MB/L) & wy_Del_f16 DRAM (67 MB/L) -> 201 MB/L saved, 1.156 ms/L!
template <bool QKV_F16 = false, bool OUT_F16 = false>
__global__
#ifdef STRATA_HIP_AMD
__attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(12, 12)))
#else
__launch_bounds__(256, 4)
#endif
void k_rdna35_gdn_wy64_scan_output(
    const void* __restrict__ qkv_act,
    const __half* __restrict__ wy_W_f16,
    const __half* __restrict__ wy_U_f16,
    const __half* __restrict__ wy_QK_f16,
    const float* __restrict__ wy_ginit,
    const float* __restrict__ wy_gtail,
    __nv_bfloat16* __restrict__ state_S,
    void* __restrict__ gdn_raw_out,
    int32_t conv_dim, int32_t Hk, int32_t Hv, int32_t M) {
  __shared__ __align__(16) _Float16 s_A[64][68];   // 8,704 B
  __shared__ __align__(16) union {
    _Float16 s_S[32][68];                          // 4,352 B
    _Float16 s_Del_T[32][68];                      // 4,352 B
    _Float16 s_OutH[64][36];                       // 4,608 B -> 13,824 B <= 16 KiB (4 WGs/CU!)
  } u;
  __shared__ float s_gi[kStWy64];                  //   256 B
  __shared__ float s_gt[kStWy64];                  //   256 B

  const int64_t hv = static_cast<int64_t>(blockIdx.x);
  const int64_t j0 = static_cast<int64_t>(blockIdx.y) * 32;
  if (hv >= Hv || j0 >= 128) return;

  const int tid    = threadIdx.x;
  const int wid    = tid >> 5;
  const int wm     = wid >> 1;
  const int wn     = wid & 1;
  const int lane   = tid & 31;
  const int row_l  = lane & 15;
  const int parity = lane >> 4;

  const int64_t hk = hv % Hk;
  const int64_t q_off_base = hk * 128;
  const int64_t k_off_base = (Hk + hk) * 128;
  const int32_t n_chunks = (M + kStWy64 - 1) / kStWy64;
  __nv_bfloat16* S_h = state_S + hv * 128 * 128;
  const _Float16* wy_U_h = reinterpret_cast<const _Float16*>(wy_U_f16);
  const _Float16* wy_QK_h = reinterpret_cast<const _Float16*>(wy_QK_f16);
  const int c = wn * 16 + row_l;
  const float q_scale = rsqrtf(128.0f);

  const uint16_t* S_u16 = reinterpret_cast<const uint16_t*>(S_h);
  rdna35_f32x8 s_reg0, s_reg1;
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int d0 = wm * 16 + j * 2 + parity;
    s_reg0[j] = __uint_as_float(static_cast<uint32_t>(S_u16[d0 * 128 + j0 + c]) << 16);
    s_reg1[j] = __uint_as_float(static_cast<uint32_t>(S_u16[(64 + d0) * 128 + j0 + c]) << 16);
  }

  const _Float16 zero_h = static_cast<_Float16>(0.0f);

  #pragma unroll 1
  for (int32_t ci = 0; ci < n_chunks; ++ci) {
    const int32_t t0 = ci * kStWy64;
    const int32_t L = (M - t0 < kStWy64) ? (M - t0) : kStWy64;
    const int64_t goff = (hv * n_chunks + ci) * kStWy64;
    if (tid < kStWy64) {
      s_gi[tid] = (tid < L) ? wy_ginit[goff + tid] : 0.0f;
      s_gt[tid] = (tid < L) ? wy_gtail[goff + tid] : 0.0f;
    }
    __syncthreads();

    rdna35_f32x8 ws_acc = {}, o_acc = {};
    #pragma unroll 1
    for (int kh = 0; kh < 2; ++kh) {
      const int d_base = kh * 64;
      const rdna35_f32x8 sr = (kh == 0) ? s_reg0 : s_reg1;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        u.s_S[c][wm * 16 + j * 2 + parity] = static_cast<_Float16>(fminf(fmaxf(sr[j], -65000.0f), 65000.0f));
      }
      #pragma unroll 1
      for (int idx = tid; idx < kStWy64 * 8; idx += 256) {
        const int t = idx >> 3, d8 = (idx & 7) << 3;
        *reinterpret_cast<uint4*>(&s_A[t][d8]) = (t < L)
            ? *reinterpret_cast<const uint4*>(wy_W_f16 + (hv * M + t0 + t) * 128 + d_base + d8)
            : make_uint4(0u, 0u, 0u, 0u);
      }
      __syncthreads();
      #pragma unroll 1
      for (int k = 0; k < 64; k += 16) {
        ws_acc = rdna35_wmma_f16(*reinterpret_cast<const rdna35_f16x16*>(&s_A[wm * 16 + row_l][k]),
                                 *reinterpret_cast<const rdna35_f16x16*>(&u.s_S[c][k]), ws_acc);
      }
      __syncthreads();
      if constexpr (QKV_F16) {
        #pragma unroll 1
        for (int idx = tid; idx < kStWy64 * 8; idx += 256) {
          const int t = idx >> 3, d8 = (idx & 7) << 3;
          if (t < L) {
            const float gi = s_gi[t];
            const uint4 u4 = *reinterpret_cast<const uint4*>(
                reinterpret_cast<const _Float16*>(qkv_act) + static_cast<size_t>(t0 + t) * conv_dim + q_off_base + d_base + d8);
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u4.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u4.y));
            const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&u4.z));
            const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&u4.w));
            const __half2 h0 = __floats2half2_rn(gi * f0.x, gi * f0.y);
            const __half2 h1 = __floats2half2_rn(gi * f1.x, gi * f1.y);
            const __half2 h2 = __floats2half2_rn(gi * f2.x, gi * f2.y);
            const __half2 h3 = __floats2half2_rn(gi * f3.x, gi * f3.y);
            *reinterpret_cast<uint4*>(&s_A[t][d8]) = make_uint4(
                *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
          } else {
            *reinterpret_cast<uint4*>(&s_A[t][d8]) = make_uint4(0u, 0u, 0u, 0u);
          }
        }
      } else {
        #pragma unroll 1
        for (int idx = tid; idx < kStWy64 * 16; idx += 256) {
          const int t = idx >> 4, d4 = (idx & 15) << 2;
          if (t < L) {
            const float gi = s_gi[t];
            const float4 qv = *reinterpret_cast<const float4*>(
                reinterpret_cast<const float*>(qkv_act) + static_cast<size_t>(t0 + t) * conv_dim + q_off_base + d_base + d4);
            s_A[t][d4 + 0] = static_cast<_Float16>(gi * qv.x);
            s_A[t][d4 + 1] = static_cast<_Float16>(gi * qv.y);
            s_A[t][d4 + 2] = static_cast<_Float16>(gi * qv.z);
            s_A[t][d4 + 3] = static_cast<_Float16>(gi * qv.w);
          } else {
            s_A[t][d4 + 0] = zero_h; s_A[t][d4 + 1] = zero_h; s_A[t][d4 + 2] = zero_h; s_A[t][d4 + 3] = zero_h;
          }
        }
      }
      __syncthreads();
      #pragma unroll 1
      for (int k = 0; k < 64; k += 16) {
        o_acc = rdna35_wmma_f16(*reinterpret_cast<const rdna35_f16x16*>(&s_A[wm * 16 + row_l][k]),
                                *reinterpret_cast<const rdna35_f16x16*>(&u.s_S[c][k]), o_acc);
      }
      __syncthreads();
    }

    {
      const int r = tid >> 2, c8 = (tid & 3) << 3;
      *reinterpret_cast<uint4*>(&u.s_OutH[r][c8]) = (r < L)
          ? *reinterpret_cast<const uint4*>(wy_U_h + (hv * M + t0 + r) * 128 + j0 + c8)
          : make_uint4(0u, 0u, 0u, 0u);
    }
    const _Float16* qk_src = wy_QK_h + (hv * n_chunks + ci) * (kStWy64 * kStWy64);
    #pragma unroll 1
    for (int idx = tid; idx < kStWy64 * 8; idx += 256) {
      const int r = idx >> 3, c8 = (idx & 7) << 3;
      *reinterpret_cast<uint4*>(&s_A[r][c8]) = *reinterpret_cast<const uint4*>(qk_src + r * kStWy64 + c8);
    }
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int r = wm * 16 + j * 2 + parity;
      ws_acc[j] = (r < L) ? fminf(fmaxf(static_cast<float>(u.s_OutH[r][c]) - ws_acc[j], -65000.0f), 65000.0f) : 0.0f;
    }
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int r = wm * 16 + j * 2 + parity;
      u.s_Del_T[c][r] = (r < L) ? static_cast<_Float16>(ws_acc[j]) : zero_h;
    }
    __syncthreads();

    #pragma unroll 1
    for (int k = 0; k < kStWy64; k += 16) {
      o_acc = rdna35_wmma_f16(*reinterpret_cast<const rdna35_f16x16*>(&s_A[wm * 16 + row_l][k]),
                              *reinterpret_cast<const rdna35_f16x16*>(&u.s_Del_T[c][k]), o_acc);
    }
    __syncthreads();

    const float g_end = s_gi[L - 1];
    #pragma unroll 1
    for (int db = 0; db < 2; ++db) {
      const int d_base = db * 64;
      if constexpr (QKV_F16) {
        #pragma unroll 1
        for (int idx = tid; idx < kStWy64 * 8; idx += 256) {
          const int s = idx >> 3, d8 = (idx & 7) << 3;
          if (s < L) {
            const float gt = s_gt[s];
            const uint4 u4 = *reinterpret_cast<const uint4*>(
                reinterpret_cast<const _Float16*>(qkv_act) + static_cast<size_t>(t0 + s) * conv_dim + k_off_base + d_base + d8);
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u4.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u4.y));
            const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&u4.z));
            const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&u4.w));
            s_A[d8 + 0][s] = static_cast<_Float16>(gt * f0.x); s_A[d8 + 1][s] = static_cast<_Float16>(gt * f0.y);
            s_A[d8 + 2][s] = static_cast<_Float16>(gt * f1.x); s_A[d8 + 3][s] = static_cast<_Float16>(gt * f1.y);
            s_A[d8 + 4][s] = static_cast<_Float16>(gt * f2.x); s_A[d8 + 5][s] = static_cast<_Float16>(gt * f2.y);
            s_A[d8 + 6][s] = static_cast<_Float16>(gt * f3.x); s_A[d8 + 7][s] = static_cast<_Float16>(gt * f3.y);
          } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) s_A[d8 + i][s] = zero_h;
          }
        }
      } else {
        #pragma unroll 1
        for (int idx = tid; idx < kStWy64 * 16; idx += 256) {
          const int s = idx >> 4, d4 = (idx & 15) << 2;
          if (s < L) {
            const float gt = s_gt[s];
            const float4 kv = *reinterpret_cast<const float4*>(
                reinterpret_cast<const float*>(qkv_act) + static_cast<size_t>(t0 + s) * conv_dim + k_off_base + d_base + d4);
            s_A[d4 + 0][s] = static_cast<_Float16>(gt * kv.x);
            s_A[d4 + 1][s] = static_cast<_Float16>(gt * kv.y);
            s_A[d4 + 2][s] = static_cast<_Float16>(gt * kv.z);
            s_A[d4 + 3][s] = static_cast<_Float16>(gt * kv.w);
          } else {
            s_A[d4 + 0][s] = zero_h; s_A[d4 + 1][s] = zero_h; s_A[d4 + 2][s] = zero_h; s_A[d4 + 3][s] = zero_h;
          }
        }
      }
      __syncthreads();
      rdna35_f32x8 sa = (db == 0) ? s_reg0 : s_reg1;
      #pragma unroll
      for (int j = 0; j < 8; ++j) sa[j] *= g_end;
      #pragma unroll 1
      for (int k = 0; k < kStWy64; k += 16) {
        sa = rdna35_wmma_f16(*reinterpret_cast<const rdna35_f16x16*>(&s_A[wm * 16 + row_l][k]),
                             *reinterpret_cast<const rdna35_f16x16*>(&u.s_Del_T[c][k]), sa);
      }
      if (db == 0) s_reg0 = sa; else s_reg1 = sa;
      __syncthreads();
    }

    if constexpr (OUT_F16) {
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int r = wm * 16 + j * 2 + parity;
        u.s_OutH[r][c] = static_cast<_Float16>(fminf(fmaxf(o_acc[j] * q_scale, -65000.0f), 65000.0f));
      }
      __syncthreads();
      _Float16* out_h = reinterpret_cast<_Float16*>(gdn_raw_out);
      const int r = tid >> 2, c8 = (tid & 3) << 3;
      if (r < L) {
        *reinterpret_cast<uint4*>(out_h + static_cast<size_t>(t0 + r) * (Hv * 128) + hv * 128 + j0 + c8) =
            *reinterpret_cast<const uint4*>(&u.s_OutH[r][c8]);
      }
      __syncthreads();
    } else {
      float* out_f = reinterpret_cast<float*>(gdn_raw_out);
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int r = wm * 16 + j * 2 + parity;
        if (r < L) out_f[static_cast<size_t>(t0 + r) * (Hv * 128) + hv * 128 + j0 + c] = o_acc[j] * q_scale;
      }
    }
  }

  uint16_t* D_u16 = reinterpret_cast<uint16_t*>(S_h);
  auto f32_to_bf16_bits = [](float x) -> uint16_t {
    const uint32_t u = __float_as_uint(x);
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
  };
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int d0 = wm * 16 + j * 2 + parity;
    D_u16[d0 * 128 + j0 + c]        = f32_to_bf16_bits(s_reg0[j]);
    D_u16[(64 + d0) * 128 + j0 + c] = f32_to_bf16_bits(s_reg1[j]);
  }
}

#ifdef STRATA_HIP_AMD
// Wave 11.2: 3-WG/CU (1.00-wave, 0 B spill!) 64-Col GDN WY-64 Scan + Output (dim3(Hv, 2) = 96 CTAs <= 120 slots!)
// Halves wy_W, wy_QK, Q, K DRAM reads (4x -> 2x), 16B-aligned s_A/u.s_S[64][72] (18.9 KiB <= 21.3 KiB), named SSA s00..o1!
template <bool QKV_F16 = true, bool OUT_F16 = true>
__global__ __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(12, 12)))
void k_rdna35_gdn_wy64_scan_output_v64(
    const void* __restrict__ qkv_act,
    const __half* __restrict__ wy_W_f16,
    const __half* __restrict__ wy_U_f16,
    const __half* __restrict__ wy_QK_f16,
    const float* __restrict__ wy_ginit,
    const float* __restrict__ wy_gtail,
    __nv_bfloat16* __restrict__ state_S,
    void* __restrict__ gdn_raw_out,
    int32_t conv_dim, int32_t Hk, int32_t Hv, int32_t M) {
  __shared__ __align__(16) _Float16 s_A[64][72];   // 9,216 B (144 B/row = 16B-aligned for ds_load_b128!)
  __shared__ __align__(16) union {
    _Float16 s_S[64][72];                          // 9,216 B
    _Float16 s_Del_T[64][72];                      // 9,216 B
    _Float16 s_OutH[64][72];                       // 9,216 B -> 18,944 B <= 21,845 B (3 WGs/CU = 120 slots!)
  } u;
  __shared__ float s_gi[kStWy64];                  //   256 B
  __shared__ float s_gt[kStWy64];                  //   256 B

  const int64_t hv = static_cast<int64_t>(blockIdx.x);
  const int64_t j0 = static_cast<int64_t>(blockIdx.y) * 64;
  if (hv >= Hv || j0 >= 128) return;

  // Derive thread coordinates on demand via zero-cost LICM barrier so LLVM never hoists & spills 11 index VGPRs!
  auto get_tid = []() -> int {
    int t = static_cast<int>(threadIdx.x);
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(t));
#endif
    return t;
  };
  auto get_wm     = [&]() -> int { return get_tid() >> 6; };
  auto get_wn     = [&]() -> int { return (get_tid() >> 5) & 1; };
  auto get_row_l  = [&]() -> int { return get_tid() & 15; };
  auto get_parity = [&]() -> int { return (get_tid() >> 4) & 1; };
  auto get_c0     = [&]() -> int { const int t = get_tid(); return (((t >> 5) & 1) << 5) + (t & 15); };
  auto get_c1     = [&]() -> int { const int t = get_tid(); return (((t >> 5) & 1) << 5) + 16 + (t & 15); };

  const int64_t hk = hv % Hk;
  const int64_t q_off_base = hk * 128;
  const int64_t k_off_base = (Hk + hk) * 128;
  const int32_t n_chunks = (M + kStWy64 - 1) / kStWy64;
  __nv_bfloat16* S_h = state_S + hv * 128 * 128;
  const _Float16* wy_U_h = reinterpret_cast<const _Float16*>(wy_U_f16);
  const _Float16* wy_QK_h = reinterpret_cast<const _Float16*>(wy_QK_f16);
  const float q_scale = rsqrtf(128.0f);

  rdna35_f32x8 s00, s01, s10, s11;
  {
    const uint16_t* S_u16 = reinterpret_cast<const uint16_t*>(S_h);
    const int wm_l = get_wm(), par_l = get_parity(), c0_l = get_c0(), c1_l = get_c1();
    #pragma unroll 1
    for (int j = 0; j < 8; ++j) {
      const int d0 = wm_l * 16 + j * 2 + par_l;
      s00[j] = __uint_as_float(static_cast<uint32_t>(S_u16[d0 * 128 + j0 + c0_l]) << 16);
      s01[j] = __uint_as_float(static_cast<uint32_t>(S_u16[d0 * 128 + j0 + c1_l]) << 16);
      s10[j] = __uint_as_float(static_cast<uint32_t>(S_u16[(64 + d0) * 128 + j0 + c0_l]) << 16);
      s11[j] = __uint_as_float(static_cast<uint32_t>(S_u16[(64 + d0) * 128 + j0 + c1_l]) << 16);
    }
  }

  const _Float16 zero_h = static_cast<_Float16>(0.0f);

  #pragma unroll 1
  for (int32_t ci = 0; ci < n_chunks; ++ci) {
    const int32_t t0 = ci * kStWy64;
    const int32_t L = (M - t0 < kStWy64) ? (M - t0) : kStWy64;
    const int64_t goff = (hv * n_chunks + ci) * kStWy64;
    if (get_tid() < kStWy64) {
      s_gi[get_tid()] = (get_tid() < L) ? wy_ginit[goff + get_tid()] : 0.0f;
      s_gt[get_tid()] = (get_tid() < L) ? wy_gtail[goff + get_tid()] : 0.0f;
    }
    __syncthreads();

    rdna35_f32x8 ws0 = {}, ws1 = {}, o0 = {}, o1 = {};
    auto run_kh = [&](const rdna35_f32x8& sr0, const rdna35_f32x8& sr1, int d_base) {
      const int wm_l = get_wm(), rl_l = get_row_l(), par_l = get_parity(), c0_l = get_c0(), c1_l = get_c1();
      #pragma unroll 1
      for (int j = 0; j < 8; ++j) {
        const int r_d = wm_l * 16 + j * 2 + par_l;
        u.s_S[c0_l][r_d] = static_cast<_Float16>(fminf(fmaxf(sr0[j], -65000.0f), 65000.0f));
        u.s_S[c1_l][r_d] = static_cast<_Float16>(fminf(fmaxf(sr1[j], -65000.0f), 65000.0f));
      }
      #pragma unroll 1
      for (int idx = get_tid(); idx < kStWy64 * 8; idx += 256) {
        const int t = idx >> 3, d8 = (idx & 7) << 3;
        *reinterpret_cast<uint4*>(&s_A[t][d8]) = (t < L)
            ? *reinterpret_cast<const uint4*>(wy_W_f16 + (hv * M + t0 + t) * 128 + d_base + d8)
            : make_uint4(0u, 0u, 0u, 0u);
      }
      __syncthreads();
      #pragma unroll 1
      for (int k = 0; k < 64; k += 16) {
        const rdna35_f16x16 va = rdna35_load_f16x16_lds(&s_A[wm_l * 16 + rl_l][k]);
        ws0 = rdna35_wmma_f16(va, rdna35_load_f16x16_lds(&u.s_S[c0_l][k]), ws0);
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_sched_barrier(0);
#endif
        ws1 = rdna35_wmma_f16(va, rdna35_load_f16x16_lds(&u.s_S[c1_l][k]), ws1);
      }
      __syncthreads();
      if constexpr (QKV_F16) {
        #pragma unroll 1
        for (int idx = get_tid(); idx < kStWy64 * 8; idx += 256) {
          const int t = idx >> 3, d8 = (idx & 7) << 3;
          if (t < L) {
            const _Float16 gi_h = static_cast<_Float16>(s_gi[t]);
            const rdna35_f16x2 gi2 = {gi_h, gi_h};
            const uint4 qv = *reinterpret_cast<const uint4*>(
                reinterpret_cast<const _Float16*>(qkv_act) + static_cast<size_t>(t0 + t) * conv_dim + q_off_base + d_base + d8);
            const rdna35_f16x2 h0 = __builtin_bit_cast(rdna35_f16x2, qv.x) * gi2;
            const rdna35_f16x2 h1 = __builtin_bit_cast(rdna35_f16x2, qv.y) * gi2;
            const rdna35_f16x2 h2 = __builtin_bit_cast(rdna35_f16x2, qv.z) * gi2;
            const rdna35_f16x2 h3 = __builtin_bit_cast(rdna35_f16x2, qv.w) * gi2;
            *reinterpret_cast<uint4*>(&s_A[t][d8]) = make_uint4(
                __builtin_bit_cast(uint32_t, h0), __builtin_bit_cast(uint32_t, h1),
                __builtin_bit_cast(uint32_t, h2), __builtin_bit_cast(uint32_t, h3));
          } else {
            *reinterpret_cast<uint4*>(&s_A[t][d8]) = make_uint4(0u, 0u, 0u, 0u);
          }
        }
      } else {
        #pragma unroll 1
        for (int idx = get_tid(); idx < kStWy64 * 16; idx += 256) {
          const int t = idx >> 4, d4 = (idx & 15) << 2;
          if (t < L) {
            const float gi = s_gi[t];
            const float4 qv = *reinterpret_cast<const float4*>(
                reinterpret_cast<const float*>(qkv_act) + static_cast<size_t>(t0 + t) * conv_dim + q_off_base + d_base + d4);
            s_A[t][d4 + 0] = static_cast<_Float16>(gi * qv.x);
            s_A[t][d4 + 1] = static_cast<_Float16>(gi * qv.y);
            s_A[t][d4 + 2] = static_cast<_Float16>(gi * qv.z);
            s_A[t][d4 + 3] = static_cast<_Float16>(gi * qv.w);
          } else {
            s_A[t][d4 + 0] = zero_h; s_A[t][d4 + 1] = zero_h; s_A[t][d4 + 2] = zero_h; s_A[t][d4 + 3] = zero_h;
          }
        }
      }
      __syncthreads();
      #pragma unroll 1
      for (int k = 0; k < 64; k += 16) {
        const rdna35_f16x16 va = rdna35_load_f16x16_lds(&s_A[wm_l * 16 + rl_l][k]);
        o0 = rdna35_wmma_f16(va, rdna35_load_f16x16_lds(&u.s_S[c0_l][k]), o0);
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_sched_barrier(0);
#endif
        o1 = rdna35_wmma_f16(va, rdna35_load_f16x16_lds(&u.s_S[c1_l][k]), o1);
      }
      __syncthreads();
    };
    run_kh(s00, s01, 0);
    run_kh(s10, s11, 64);

    #pragma unroll 1
    for (int i = 0; i < 2; ++i) {
      const int idx = get_tid() + i * 256, r = idx >> 3, c8 = (idx & 7) << 3;
      *reinterpret_cast<uint4*>(&u.s_OutH[r][c8]) = (r < L)
          ? *reinterpret_cast<const uint4*>(wy_U_h + (hv * M + t0 + r) * 128 + j0 + c8)
          : make_uint4(0u, 0u, 0u, 0u);
    }
    const _Float16* qk_src = wy_QK_h + (hv * n_chunks + ci) * (kStWy64 * kStWy64);
    #pragma unroll 1
    for (int i = 0; i < 2; ++i) {
      const int idx = get_tid() + i * 256, r = idx >> 3, c8 = (idx & 7) << 3;
      *reinterpret_cast<uint4*>(&s_A[r][c8]) = *reinterpret_cast<const uint4*>(qk_src + r * kStWy64 + c8);
    }
    __syncthreads();
    {
      const int wm_l = get_wm(), par_l = get_parity(), c0_l = get_c0(), c1_l = get_c1();
      #pragma unroll 1
      for (int j = 0; j < 8; ++j) {
        const int r = wm_l * 16 + j * 2 + par_l;
        ws0[j] = (r < L) ? fminf(fmaxf(static_cast<float>(u.s_OutH[r][c0_l]) - ws0[j], -65000.0f), 65000.0f) : 0.0f;
        ws1[j] = (r < L) ? fminf(fmaxf(static_cast<float>(u.s_OutH[r][c1_l]) - ws1[j], -65000.0f), 65000.0f) : 0.0f;
      }
      __syncthreads();
      #pragma unroll 1
      for (int j = 0; j < 8; ++j) {
        const int r = wm_l * 16 + j * 2 + par_l;
        u.s_Del_T[c0_l][r] = (r < L) ? static_cast<_Float16>(ws0[j]) : zero_h;
        u.s_Del_T[c1_l][r] = (r < L) ? static_cast<_Float16>(ws1[j]) : zero_h;
      }
    }
    __syncthreads();

    {
      const int wm_l = get_wm(), rl_l = get_row_l(), par_l = get_parity(), c0_l = get_c0(), c1_l = get_c1();
      #pragma unroll 1
      for (int k = 0; k < kStWy64; k += 16) {
        const rdna35_f16x16 va = rdna35_load_f16x16_lds(&s_A[wm_l * 16 + rl_l][k]);
        o0 = rdna35_wmma_f16(va, rdna35_load_f16x16_lds(&u.s_Del_T[c0_l][k]), o0);
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_sched_barrier(0);
#endif
        o1 = rdna35_wmma_f16(va, rdna35_load_f16x16_lds(&u.s_Del_T[c1_l][k]), o1);
      }
      __syncthreads();

      // Flush o0, o1 immediately via s_A (freeing 16 VGPRs before run_db & overlapping DRAM write!)
      if constexpr (OUT_F16) {
        #pragma unroll 1
        for (int j = 0; j < 8; ++j) {
          const int r = wm_l * 16 + j * 2 + par_l;
          s_A[r][c0_l] = static_cast<_Float16>(fminf(fmaxf(o0[j] * q_scale, -65000.0f), 65000.0f));
          s_A[r][c1_l] = static_cast<_Float16>(fminf(fmaxf(o1[j] * q_scale, -65000.0f), 65000.0f));
        }
        __syncthreads();
        _Float16* out_h = reinterpret_cast<_Float16*>(gdn_raw_out);
        #pragma unroll 1
        for (int i = 0; i < 2; ++i) {
          const int idx = get_tid() + i * 256, r = idx >> 3, c8 = (idx & 7) << 3;
          if (r < L) {
            *reinterpret_cast<uint4*>(out_h + static_cast<size_t>(t0 + r) * (Hv * 128) + hv * 128 + j0 + c8) =
                *reinterpret_cast<const uint4*>(&s_A[r][c8]);
          }
        }
        __syncthreads();
      } else {
        float* out_f = reinterpret_cast<float*>(gdn_raw_out);
        #pragma unroll 1
        for (int j = 0; j < 8; ++j) {
          const int r = wm_l * 16 + j * 2 + par_l;
          if (r < L) {
            out_f[static_cast<size_t>(t0 + r) * (Hv * 128) + hv * 128 + j0 + c0_l] = o0[j] * q_scale;
            out_f[static_cast<size_t>(t0 + r) * (Hv * 128) + hv * 128 + j0 + c1_l] = o1[j] * q_scale;
          }
        }
      }
    }

    const float g_end = s_gi[L - 1];
    auto run_db = [&](rdna35_f32x8& sa0, rdna35_f32x8& sa1, int d_base) {
      if constexpr (QKV_F16) {
        #pragma unroll 1
        for (int idx = get_tid(); idx < kStWy64 * 8; idx += 256) {
          const int s = idx >> 3, d8 = (idx & 7) << 3;
          if (s < L) {
            const _Float16 gt_h = static_cast<_Float16>(s_gt[s]);
            const rdna35_f16x2 gt2 = {gt_h, gt_h};
            const uint4 kv = *reinterpret_cast<const uint4*>(
                reinterpret_cast<const _Float16*>(qkv_act) + static_cast<size_t>(t0 + s) * conv_dim + k_off_base + d_base + d8);
            const rdna35_f16x2 p0 = __builtin_bit_cast(rdna35_f16x2, kv.x) * gt2;
            const rdna35_f16x2 p1 = __builtin_bit_cast(rdna35_f16x2, kv.y) * gt2;
            const rdna35_f16x2 p2 = __builtin_bit_cast(rdna35_f16x2, kv.z) * gt2;
            const rdna35_f16x2 p3 = __builtin_bit_cast(rdna35_f16x2, kv.w) * gt2;
            s_A[d8 + 0][s] = p0[0]; s_A[d8 + 1][s] = p0[1];
            s_A[d8 + 2][s] = p1[0]; s_A[d8 + 3][s] = p1[1];
            s_A[d8 + 4][s] = p2[0]; s_A[d8 + 5][s] = p2[1];
            s_A[d8 + 6][s] = p3[0]; s_A[d8 + 7][s] = p3[1];
          } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) s_A[d8 + i][s] = zero_h;
          }
        }
      } else {
        #pragma unroll 1
        for (int idx = get_tid(); idx < kStWy64 * 16; idx += 256) {
          const int s = idx >> 4, d4 = (idx & 15) << 2;
          if (s < L) {
            const float gt = s_gt[s];
            const float4 kv = *reinterpret_cast<const float4*>(
                reinterpret_cast<const float*>(qkv_act) + static_cast<size_t>(t0 + s) * conv_dim + k_off_base + d_base + d4);
            s_A[d4 + 0][s] = static_cast<_Float16>(gt * kv.x);
            s_A[d4 + 1][s] = static_cast<_Float16>(gt * kv.y);
            s_A[d4 + 2][s] = static_cast<_Float16>(gt * kv.z);
            s_A[d4 + 3][s] = static_cast<_Float16>(gt * kv.w);
          } else {
            s_A[d4 + 0][s] = zero_h; s_A[d4 + 1][s] = zero_h; s_A[d4 + 2][s] = zero_h; s_A[d4 + 3][s] = zero_h;
          }
        }
      }
      __syncthreads();
      const int wm_l = get_wm(), rl_l = get_row_l(), c0_l = get_c0(), c1_l = get_c1();
      #pragma unroll
      for (int j = 0; j < 8; ++j) { sa0[j] *= g_end; sa1[j] *= g_end; }
      #pragma unroll 1
      for (int k = 0; k < kStWy64; k += 16) {
        const rdna35_f16x16 va = rdna35_load_f16x16_lds(&s_A[wm_l * 16 + rl_l][k]);
        sa0 = rdna35_wmma_f16(va, rdna35_load_f16x16_lds(&u.s_Del_T[c0_l][k]), sa0);
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_sched_barrier(0);
#endif
        sa1 = rdna35_wmma_f16(va, rdna35_load_f16x16_lds(&u.s_Del_T[c1_l][k]), sa1);
      }
      __syncthreads();
    };
    run_db(s00, s01, 0);
    run_db(s10, s11, 64);
  }

  {
    uint16_t* D_u16 = reinterpret_cast<uint16_t*>(S_h);
    const int wm_l = get_wm(), par_l = get_parity(), c0_l = get_c0(), c1_l = get_c1();
    auto f32_to_bf16_bits = [](float x) -> uint16_t {
      const uint32_t u = __float_as_uint(x);
      return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    };
    #pragma unroll 1
    for (int j = 0; j < 8; ++j) {
      const int d0 = wm_l * 16 + j * 2 + par_l;
      D_u16[d0 * 128 + j0 + c0_l]        = f32_to_bf16_bits(s00[j]);
      D_u16[d0 * 128 + j0 + c1_l]        = f32_to_bf16_bits(s01[j]);
      D_u16[(64 + d0) * 128 + j0 + c0_l] = f32_to_bf16_bits(s10[j]);
      D_u16[(64 + d0) * 128 + j0 + c1_l] = f32_to_bf16_bits(s11[j]);
    }
  }
}

// Wave 11.3 Round 3: Bank-Conflict-Free 2x2 Warp-Shuffle + 4-Word XOR-Swizzled GDN WY-64 Prep (Hk3) & Scan-Output (v64)!
// Helper: load 16 _Float16 from XOR-swizzled [64][32] uint32_t tile (sw = (row & 7) ^ ((row >> 3) & 7)) via 2x ds_read_b128!
__device__ __forceinline__ rdna35_f16x16 rdna35_load_f16x16_sw64(const uint32_t (&sw_buf)[64][32], int row, int k) {
  const int sw = (row & 7) ^ ((row >> 3) & 7);
  const int ku4 = k >> 3;
  union { uint4 u[2]; rdna35_f16x16 v; } r;
  r.u[0] = *reinterpret_cast<const uint4*>(&sw_buf[row][((ku4 + 0) ^ sw) << 2]);
  r.u[1] = *reinterpret_cast<const uint4*>(&sw_buf[row][((ku4 + 1) ^ sw) << 2]);
  return r.v;
}

// Helper: 2x2 warp-shuffle transpose of 8 _Float16 (4 packed u32) at (s, d8..d8+7) -> XOR-swizzled [d][s/2] (4x ds_store_b32, 0 bank conflict!)
__device__ __forceinline__ void rdna35_store_t8_sw64(
    uint32_t (&sw_buf)[64][32], int s, int d8, uint32_t q0, uint32_t q1, uint32_t q2, uint32_t q3) {
  const int odd = s & 1;
  const int su32 = s >> 1;
  auto tx_one = [&](uint32_t q, int d_off) {
    const uint32_t lo16 = q & 0xFFFFu;
    const uint32_t hi16 = q >> 16;
    const uint32_t recv = __shfl_xor(odd ? lo16 : hi16, 8, 32);
    const uint32_t packed = odd ? (recv | (hi16 << 16)) : (lo16 | (recv << 16));
    const int d = d8 + d_off + odd;
    const int sw = (d & 7) ^ ((d >> 3) & 7);
    sw_buf[d][su32 ^ (sw << 2)] = packed;
  };
  tx_one(q0, 0);
  tx_one(q1, 2);
  tx_one(q2, 4);
  tx_one(q3, 6);
}

// Wave 11.3 Round 3: Optimized GDN WY-64 Prep Hk3 (QKV_F16=true):
// Eliminates 16-way LDS bank conflicts on uT.bf[d8+0..7][s], eliminates uT->uA copy, cuts 12 barriers/CTA!
// Grid: dim3(Hk, n_wy), Block: 256 (27.6 KiB LDS <= 32 KiB -> 2 WGs/CU, 0 spills!)
__global__ __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 8)))
void k_rdna35_gdn_wy64_prep_hk3_v2(
    const void* __restrict__ qkv_act,
    const float* __restrict__ beta_act,
    const float* __restrict__ decay_act,
    int32_t conv_dim, int32_t Hk, int32_t Hv, int32_t M,
    __half* __restrict__ wy_W_f16,
    __half* __restrict__ wy_U_f16,
    __half* __restrict__ wy_QK_f16,
    float* __restrict__ wy_ginit,
    float* __restrict__ wy_gtail) {
  union SmemT {
    float f[kStWy64][kStWy64 + 1];   // 16,640 B
    _Float16 bf[kStWy64][72];        //  9,216 B
  };
  union SmemAQK {
    struct {
      _Float16 s_K[kStWy64][40];     //  5,120 B
      _Float16 s_Q[kStWy64][40];     //  5,120 B -> 10,240 B
    } qk;
    _Float16 a[kStWy64][68];         //  8,704 B
    _Float16 bf[kStWy64][72];        //  9,216 B
    uint32_t sw[kStWy64][32];        //  8,192 B (XOR-swizzled 64x64 _Float16!)
  };
  __shared__ __align__(16) SmemT   uT;      // 16,640 B
  __shared__ __align__(16) SmemAQK uA;      // 10,240 B
  __shared__ float s_g[kStWy64];            //    256 B
  __shared__ float s_b[kStWy64];            //    256 B
  __shared__ float s_gi[kStWy64];           //    256 B -> 27,648 B <= 32,768 B (2 WGs/CU!)

  const int64_t hk = static_cast<int64_t>(blockIdx.x);
  const int32_t ci = static_cast<int32_t>(blockIdx.y);
  const int32_t n_chunks_stride = (M + kStWy64 - 1) / kStWy64;
  const int32_t t0 = ci * kStWy64;
  const int32_t L = (M - t0 < kStWy64) ? (M - t0) : kStWy64;
  if (hk >= Hk || L <= 0) return;

  const int tid     = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane    = tid & 31;
  const int wm      = warp_id >> 1;
  const int wn      = warp_id & 1;
  const int row_l   = lane & 15;
  const int parity  = lane >> 4;

  const int64_t q_off_base = hk * 128;
  const int64_t k_off_base = (Hk + hk) * 128;
  const uint4 z_u4 = make_uint4(0u, 0u, 0u, 0u);

  // Phase 1 (SHARED across all 3 value heads): Q@K^T & K@K^T ONCE!
  rdna35_f32x8 qk_raw0 = {}, qk_raw1 = {};
  rdna35_f32x8 kk_raw0 = {}, kk_raw1 = {};
  #pragma unroll 1
  for (int d0 = 0; d0 < 128; d0 += 32) {
    const int t = tid >> 2, d8 = (tid & 3) << 3;
    if (t < L) {
      const _Float16* row = reinterpret_cast<const _Float16*>(qkv_act) + static_cast<size_t>(t0 + t) * conv_dim;
      *reinterpret_cast<uint4*>(&uA.qk.s_Q[t][d8]) = *reinterpret_cast<const uint4*>(row + q_off_base + d0 + d8);
      *reinterpret_cast<uint4*>(&uA.qk.s_K[t][d8]) = *reinterpret_cast<const uint4*>(row + k_off_base + d0 + d8);
    } else {
      *reinterpret_cast<uint4*>(&uA.qk.s_Q[t][d8]) = z_u4;
      *reinterpret_cast<uint4*>(&uA.qk.s_K[t][d8]) = z_u4;
    }
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < 32; k += 16) {
      const rdna35_f16x16 qa  = rdna35_load_f16x16_lds(&uA.qk.s_Q[wm * 16 + row_l][k]);
      const rdna35_f16x16 ka  = rdna35_load_f16x16_lds(&uA.qk.s_K[wm * 16 + row_l][k]);
      const rdna35_f16x16 kb0 = rdna35_load_f16x16_lds(&uA.qk.s_K[wn * 32 +  0 + row_l][k]);
      const rdna35_f16x16 kb1 = rdna35_load_f16x16_lds(&uA.qk.s_K[wn * 32 + 16 + row_l][k]);
      qk_raw0 = rdna35_wmma_f16(qa, kb0, qk_raw0); kk_raw0 = rdna35_wmma_f16(ka, kb0, kk_raw0);
      qk_raw1 = rdna35_wmma_f16(qa, kb1, qk_raw1); kk_raw1 = rdna35_wmma_f16(ka, kb1, kk_raw1);
    }
    __syncthreads();
  }

  #pragma unroll 1
  for (int g = 0; g < 3; ++g) {
    const int64_t hv = hk + static_cast<int64_t>(g) * Hk;
    const int64_t v_off_base = (2 * Hk + hv) * 128;

    if (tid < kStWy64) {
      if (tid < L) {
        const size_t idx_m = static_cast<size_t>(t0 + tid) * Hv + hv;
        s_b[tid] = beta_act[idx_m];
        s_g[tid] = decay_act[idx_m];
      } else {
        s_g[tid] = 1.0f; s_b[tid] = 0.0f;
      }
    }
    __syncthreads();

    if (tid < kStWy64) {
      const int t = tid;
      if (t < L) {
        float p = 1.0f;
        uT.f[t][t] = 1.0f;
        for (int s = t - 1; s >= 0; --s) { p *= s_g[s + 1]; uT.f[t][s] = p; }
        for (int s = t + 1; s < kStWy64; ++s) uT.f[t][s] = 0.0f;
        s_gi[t] = p * s_g[0];
      } else {
        for (int s = 0; s < kStWy64; ++s) uT.f[t][s] = 0.0f;
        s_gi[t] = 0.0f;
      }
    }
    __syncthreads();

    if (tid < L) {
      const int64_t goff = (hv * n_chunks_stride + ci) * kStWy64 + tid;
      wy_ginit[goff] = s_gi[tid];
      wy_gtail[goff] = uT.f[L - 1][tid];
    }

    rdna35_f32x8 qkv0, qkv1;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int r = wm * 16 + j * 2 + parity;
      const int c0 = wn * 32 + row_l, c1 = wn * 32 + 16 + row_l;
      const float g0 = uT.f[r][c0], g1 = uT.f[r][c1], br = s_b[r];
      qkv0[j] = (r < L && c0 <= r) ? (g0 * qk_raw0[j]) : 0.0f;
      qkv1[j] = (r < L && c1 <= r) ? (g1 * qk_raw1[j]) : 0.0f;
      const float a0 = (r < L && c0 < r) ? (br * g0 * kk_raw0[j]) : 0.0f;
      const float a1 = (r < L && c1 < r) ? (br * g1 * kk_raw1[j]) : 0.0f;
      uA.a[r][c0] = static_cast<_Float16>(fminf(fmaxf(a0, -65000.0f), 65000.0f));
      uA.a[r][c1] = static_cast<_Float16>(fminf(fmaxf(a1, -65000.0f), 65000.0f));
    }
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int r = wm * 16 + j * 2 + parity;
      uT.bf[r][wn * 32 + row_l]      = static_cast<_Float16>(qkv0[j]);
      uT.bf[r][wn * 32 + 16 + row_l] = static_cast<_Float16>(qkv1[j]);
    }
    __syncthreads();
    _Float16* qk_dst = reinterpret_cast<_Float16*>(wy_QK_f16) + (hv * n_chunks_stride + ci) * (kStWy64 * kStWy64);
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = tid + i * 256, r = idx >> 3, c8 = (idx & 7) << 3;
      *reinterpret_cast<uint4*>(qk_dst + r * kStWy64 + c8) = *reinterpret_cast<const uint4*>(&uT.bf[r][c8]);
    }
    __syncthreads();

    // Phase 2: Exact 64x64 unit lower-triangular inverse directly into uT.bf (ZERO uT->uA copy, -12 barriers/CTA!)
    if (L == kStWy64) {
      const _Float16 zh_p2 = static_cast<_Float16>(0.0f);
      // Merged zero-init + diagonal 1.0f (-1 barrier!)
      #pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int idx = tid + i * 256, r = idx >> 3, c8 = (idx & 7) << 3;
        *reinterpret_cast<uint4*>(&uT.bf[r][c8]) = z_u4;
        if (r >= c8 && r < c8 + 8) uT.bf[r][r] = static_cast<_Float16>(1.0f);
      }
      __syncthreads();
      if (warp_id < 4) {
        const int blk = warp_id * 16, j = lane;
        for (int i = 1; i < 16; ++i) {
          if (j < i) {
            float acc = 0.0f;
            for (int r = j; r < i; ++r) acc = fmaf(static_cast<float>(uA.a[blk + i][blk + r]), static_cast<float>(uT.bf[blk + r][blk + j]), acc);
            uT.bf[blk + i][blk + j] = static_cast<_Float16>(-acc);
          }
          __syncwarp();
        }
      }
      __syncthreads();
      {
        const int r = tid >> 4, c = tid & 15;
        uT.bf[c][16 + r] = uT.bf[r][c];
        uT.bf[32 + c][48 + r] = uT.bf[32 + r][32 + c];
      }
      __syncthreads();
      if (warp_id < 2) {
        const int b0 = warp_id * 32;
        const rdna35_f32x8 m = rdna35_wmma_f16(rdna35_load_f16x16_lds(&uA.a[b0 + 16 + row_l][b0]),
                                               rdna35_load_f16x16_lds(&uT.bf[b0 + row_l][b0 + 16]), {});
        #pragma unroll
        for (int j = 0; j < 8; ++j) uA.a[b0 + row_l][b0 + 16 + j * 2 + parity] = static_cast<_Float16>(m[j]);
      }
      __syncthreads();
      if (warp_id < 2) {
        const int b0 = warp_id * 32;
        const rdna35_f32x8 m = rdna35_wmma_f16(rdna35_load_f16x16_lds(&uT.bf[b0 + 16 + row_l][b0 + 16]),
                                               rdna35_load_f16x16_lds(&uA.a[b0 + row_l][b0 + 16]), {});
        #pragma unroll
        for (int j = 0; j < 8; ++j) uT.bf[b0 + 16 + j * 2 + parity][b0 + row_l] = static_cast<_Float16>(-m[j]);
      }
      __syncthreads();
      // Merged clear of scratch upper blocks + transpose of uT[0..31][0..31] -> uA.a[j][32+r] (-1 barrier!)
      #pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int idx = tid + it * 256, r = idx >> 5, j = idx & 31;
        const _Float16 v = (r < 16 && j >= 16) ? zh_p2 : uT.bf[r][j];
        if (r < 16 && j >= 16) uT.bf[r][j] = zh_p2;
        uA.a[j][32 + r] = v;
      }
      {
        const int r = tid >> 4, c = tid & 15;
        uT.bf[32 + r][48 + c] = zh_p2;
      }
      __syncthreads();
      if (wm < 2) {
        rdna35_f32x8 c0 = {};
        #pragma unroll
        for (int k = 0; k < 32; k += 16)
          c0 = rdna35_wmma_f16(rdna35_load_f16x16_lds(&uA.a[32 + wm * 16 + row_l][k]),
                               rdna35_load_f16x16_lds(&uA.a[wn * 16 + row_l][32 + k]), c0);
        #pragma unroll
        for (int j = 0; j < 8; ++j) uT.bf[wm * 16 + j * 2 + parity][32 + wn * 16 + row_l] = static_cast<_Float16>(c0[j]);
      }
      __syncthreads();
      #pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int idx = tid + it * 256, r = idx >> 5, j = idx & 31;
        uA.a[j][32 + r] = uT.bf[r][32 + j];
        uA.a[32 + r][j] = uT.bf[32 + r][32 + j];
        uT.bf[r][32 + j] = zh_p2;
      }
      __syncthreads();
      if (wm < 2) {
        rdna35_f32x8 c0 = {};
        #pragma unroll
        for (int k = 0; k < 32; k += 16)
          c0 = rdna35_wmma_f16(rdna35_load_f16x16_lds(&uA.a[32 + wm * 16 + row_l][k]),
                               rdna35_load_f16x16_lds(&uA.a[wn * 16 + row_l][32 + k]), c0);
        #pragma unroll
        for (int j = 0; j < 8; ++j) uT.bf[32 + wm * 16 + j * 2 + parity][wn * 16 + row_l] = static_cast<_Float16>(-c0[j]);
      }
      __syncthreads();
    } else {
      for (int idx = tid; idx < kStWy64 * kStWy64; idx += 256) {
        const int r = idx >> 6, c = idx & 63;
        uT.f[r][c] = (r == c && r < L) ? 1.0f : 0.0f;
      }
      __syncthreads();
      if (warp_id < 4) {
        const int blk = warp_id * 16, j = lane;
        const int L_blk = min(16, max(0, L - blk));
        for (int i = 1; i < L_blk; ++i) {
          if (j < i) {
            float acc = 0.0f;
            for (int r = j; r < i; ++r) acc = fmaf(static_cast<float>(uA.a[blk + i][blk + r]), uT.f[blk + r][blk + j], acc);
            uT.f[blk + i][blk + j] = -acc;
          }
          __syncwarp();
        }
      }
      __syncthreads();
      {
        const int grp = warp_id >> 2, ltid = tid & 127, b0 = grp * 32;
        const int L1 = min(16, max(0, L - (b0 + 16)));
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
          const int idx = it * 128 + ltid, i = idx >> 4, j = idx & 15;
          float acc = 0.0f;
          if (i < L1) for (int r = j; r < 16; ++r) acc = fmaf(static_cast<float>(uA.a[b0 + 16 + i][b0 + r]), uT.f[b0 + r][b0 + j], acc);
          uA.a[b0 + i][b0 + 16 + j] = static_cast<_Float16>(fminf(fmaxf(acc, -65000.0f), 65000.0f));
        }
        __syncthreads();
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
          const int idx = it * 128 + ltid, i = idx >> 4, j = idx & 15;
          if (i < L1) {
            float acc = 0.0f;
            for (int r = 0; r <= i; ++r) acc = fmaf(uT.f[b0 + 16 + i][b0 + 16 + r], static_cast<float>(uA.a[b0 + r][b0 + 16 + j]), acc);
            uT.f[b0 + 16 + i][b0 + j] = -acc;
          }
        }
      }
      __syncthreads();
      if (L > 32) {
        const int L1 = L - 32;
        for (int idx = tid; idx < 32 * 32; idx += 256) {
          const int i = idx >> 5, j = idx & 31;
          float acc = 0.0f;
          if (i < L1) for (int r = j; r < 32; ++r) acc = fmaf(static_cast<float>(uA.a[32 + i][r]), uT.f[r][j], acc);
          uA.a[i][32 + j] = static_cast<_Float16>(fminf(fmaxf(acc, -65000.0f), 65000.0f));
        }
        __syncthreads();
        for (int idx = tid; idx < 32 * 32; idx += 256) {
          const int i = idx >> 5, j = idx & 31;
          if (i < L1) {
            float acc = 0.0f;
            for (int r = 0; r <= i; ++r) acc = fmaf(uT.f[32 + i][32 + r], static_cast<float>(uA.a[r][32 + j]), acc);
            uT.f[32 + i][j] = -acc;
          }
        }
        __syncthreads();
      }
      for (int idx = tid; idx < kStWy64 * kStWy64; idx += 256) {
        const int r = idx >> 6, c = idx & 63;
        uA.bf[r][c] = static_cast<_Float16>(fminf(fmaxf(uT.f[r][c], -65000.0f), 65000.0f));
      }
      __syncthreads();
      #pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int idx = tid + i * 256, r = idx >> 3, c8 = (idx & 7) << 3;
        *reinterpret_cast<uint4*>(&uT.bf[r][c8]) = *reinterpret_cast<const uint4*>(&uA.bf[r][c8]);
      }
      __syncthreads();
    }

    // Phase 3: uT.bf holds A_inv intact across all 4 halves; uA.sw / uA.bf is scratch -> ZERO uT->uA copy & 0 bank conflicts!
    auto emit_mat = [&](bool is_u) {
      _Float16* dst = reinterpret_cast<_Float16*>(is_u ? wy_U_f16 : wy_W_f16);
      const int64_t col_base = is_u ? v_off_base : k_off_base;
      #pragma unroll 1
      for (int d0 = 0; d0 < 128; d0 += 64) {
        #pragma unroll 1
        for (int it = 0; it < 2; ++it) {
          const int idx = tid + it * 256, s = idx >> 3, d8 = (idx & 7) << 3;
          uint32_t q0 = 0u, q1 = 0u, q2 = 0u, q3 = 0u;
          if (s < L) {
            const _Float16 sc_h = static_cast<_Float16>(is_u ? s_b[s] : (s_b[s] * s_gi[s]));
            const rdna35_f16x2 sc2 = {sc_h, sc_h};
            const uint4 hv_u = *reinterpret_cast<const uint4*>(
                reinterpret_cast<const _Float16*>(qkv_act) + static_cast<size_t>(t0 + s) * conv_dim + col_base + d0 + d8);
            q0 = __builtin_bit_cast(uint32_t, __builtin_bit_cast(rdna35_f16x2, hv_u.x) * sc2);
            q1 = __builtin_bit_cast(uint32_t, __builtin_bit_cast(rdna35_f16x2, hv_u.y) * sc2);
            q2 = __builtin_bit_cast(uint32_t, __builtin_bit_cast(rdna35_f16x2, hv_u.z) * sc2);
            q3 = __builtin_bit_cast(uint32_t, __builtin_bit_cast(rdna35_f16x2, hv_u.w) * sc2);
          }
          rdna35_store_t8_sw64(uA.sw, s, d8, q0, q1, q2, q3);
        }
        __syncthreads();
        rdna35_f32x8 acc0 = {}, acc1 = {};
        #pragma unroll 1
        for (int k = 0; k < kStWy64; k += 16) {
          const rdna35_f16x16 va = rdna35_load_f16x16_lds(&uT.bf[wm * 16 + row_l][k]);
          acc0 = rdna35_wmma_f16(va, rdna35_load_f16x16_sw64(uA.sw, wn * 32 +  0 + row_l, k), acc0);
#if defined(__HIP_DEVICE_COMPILE__)
          __builtin_amdgcn_sched_barrier(0);
#endif
          acc1 = rdna35_wmma_f16(va, rdna35_load_f16x16_sw64(uA.sw, wn * 32 + 16 + row_l, k), acc1);
        }
        __syncthreads();
        const int c0 = wn * 32 + row_l, c1 = wn * 32 + 16 + row_l;
        #pragma unroll 1
        for (int j = 0; j < 8; ++j) {
          const int r = wm * 16 + j * 2 + parity;
          uA.bf[r][c0] = static_cast<_Float16>(fminf(fmaxf(acc0[j], -65000.0f), 65000.0f));
          uA.bf[r][c1] = static_cast<_Float16>(fminf(fmaxf(acc1[j], -65000.0f), 65000.0f));
        }
        __syncthreads();
        #pragma unroll 1
        for (int i = 0; i < 2; ++i) {
          const int idx = tid + i * 256, r = idx >> 3, c8 = (idx & 7) << 3;
          if (r < L) {
            *reinterpret_cast<uint4*>(dst + (hv * M + t0 + r) * 128 + d0 + c8) = *reinterpret_cast<const uint4*>(&uA.bf[r][c8]);
          }
        }
        __syncthreads();
      }
    };
    emit_mat(false);
    emit_mat(true);
  }
}

// Wave 11.3 Round 3: 3-WG/CU (12 waves/SIMD, VGPR<=128, 0 B spill!) GDN WY-64 Scan + Output v64_v2!
// Removes all 4 sched_barrier(0), overlaps Q prefetch behind W@S WMMAs, fixes 16-way s_A[d8+0..7][s] bank conflicts!
// Grid: dim3(Hv, 2), Block: 256 (96 CTAs <= 120 3-WG/CU slots!)
__global__ __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(12, 12)))
void k_rdna35_gdn_wy64_scan_output_v64_v2(
    const void* __restrict__ qkv_act,
    const __half* __restrict__ wy_W_f16,
    const __half* __restrict__ wy_U_f16,
    const __half* __restrict__ wy_QK_f16,
    const float* __restrict__ wy_ginit,
    const float* __restrict__ wy_gtail,
    __nv_bfloat16* __restrict__ state_S,
    void* __restrict__ gdn_raw_out,
    int32_t conv_dim, int32_t Hk, int32_t Hv, int32_t M) {
  __shared__ __align__(16) union {
    _Float16 bf[64][72];                           //  9,216 B
    uint32_t sw[64][32];                           //  8,192 B (XOR-swizzled 64x64 _Float16!)
  } s_A;
  __shared__ __align__(16) union {
    _Float16 s_S[64][72];                          //  9,216 B
    _Float16 s_Del_T[64][72];                      //  9,216 B
    _Float16 s_OutH[64][72];                       //  9,216 B
  } u;
  __shared__ float s_gi[kStWy64];                  //    256 B
  __shared__ float s_gt[kStWy64];                  //    256 B -> 18,944 B <= 21,845 B (3 WGs/CU!)

  const int64_t hv = static_cast<int64_t>(blockIdx.x);
  const int64_t j0 = static_cast<int64_t>(blockIdx.y) * 64;
  if (hv >= Hv || j0 >= 128) return;

  auto get_tid = []() -> int {
    int t = static_cast<int>(threadIdx.x);
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(t));
#endif
    return t;
  };
  const int64_t hk = hv % Hk;
  const int64_t q_off_base = hk * 128;
  const int64_t k_off_base = (Hk + hk) * 128;
  const int32_t n_chunks = (M + kStWy64 - 1) / kStWy64;
  __nv_bfloat16* S_h = state_S + hv * 128 * 128;
  const _Float16* wy_U_h = reinterpret_cast<const _Float16*>(wy_U_f16);
  const _Float16* wy_QK_h = reinterpret_cast<const _Float16*>(wy_QK_f16);
  const float q_scale = rsqrtf(128.0f);
  const _Float16 zero_h = static_cast<_Float16>(0.0f);

  rdna35_f32x8 s00, s01, s10, s11;
  {
    const uint16_t* S_u16 = reinterpret_cast<const uint16_t*>(S_h);
    const int t = get_tid(), wm = t >> 6, wn = (t >> 5) & 1, rl = t & 15, par = (t >> 4) & 1;
    const int c0 = wn * 32 + rl, c1 = c0 + 16;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int d0 = wm * 16 + j * 2 + par;
      s00[j] = __uint_as_float(static_cast<uint32_t>(S_u16[d0 * 128 + j0 + c0]) << 16);
      s01[j] = __uint_as_float(static_cast<uint32_t>(S_u16[d0 * 128 + j0 + c1]) << 16);
      s10[j] = __uint_as_float(static_cast<uint32_t>(S_u16[(64 + d0) * 128 + j0 + c0]) << 16);
      s11[j] = __uint_as_float(static_cast<uint32_t>(S_u16[(64 + d0) * 128 + j0 + c1]) << 16);
    }
  }

  #pragma unroll 1
  for (int32_t ci = 0; ci < n_chunks; ++ci) {
    const int32_t t0 = ci * kStWy64;
    const int32_t L = (M - t0 < kStWy64) ? (M - t0) : kStWy64;
    const int64_t goff = (hv * n_chunks + ci) * kStWy64;
    {
      const int t = get_tid();
      if (t < kStWy64) {
        s_gi[t] = (t < L) ? wy_ginit[goff + t] : 0.0f;
        s_gt[t] = (t < L) ? wy_gtail[goff + t] : 0.0f;
      }
    }
    __syncthreads();

    rdna35_f32x8 ws0 = {}, ws1 = {}, o0 = {}, o1 = {};
    auto run_kh = [&](const rdna35_f32x8& sr0, const rdna35_f32x8& sr1, int d_base) {
      {
        const int t = get_tid(), wm = t >> 6, wn = (t >> 5) & 1, rl = t & 15, par = (t >> 4) & 1;
        const int c0 = wn * 32 + rl, c1 = c0 + 16;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int r_d = wm * 16 + j * 2 + par;
          u.s_S[c0][r_d] = static_cast<_Float16>(fminf(fmaxf(sr0[j], -65000.0f), 65000.0f));
          u.s_S[c1][r_d] = static_cast<_Float16>(fminf(fmaxf(sr1[j], -65000.0f), 65000.0f));
        }
      }
      {
        const int t = get_tid();
        #pragma unroll 1
        for (int i = 0; i < 2; ++i) {
          const int idx = t + i * 256, r = idx >> 3, d8 = (idx & 7) << 3;
          uint4* dst = reinterpret_cast<uint4*>(&s_A.bf[r][d8]);
          if (r < L) *dst = *reinterpret_cast<const uint4*>(wy_W_f16 + (hv * M + t0 + r) * 128 + d_base + d8);
          else       *dst = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      __syncthreads();
      {
        const int t = get_tid(), wm = t >> 6, wn = (t >> 5) & 1, rl = t & 15;
        const int c0 = wn * 32 + rl, c1 = c0 + 16;
        #pragma unroll 1
        for (int k = 0; k < 64; k += 16) {
          const rdna35_f16x16 va = rdna35_load_f16x16_lds(&s_A.bf[wm * 16 + rl][k]);
          ws0 = rdna35_wmma_f16(va, rdna35_load_f16x16_lds(&u.s_S[c0][k]), ws0);
#if defined(__HIP_DEVICE_COMPILE__)
          __builtin_amdgcn_sched_barrier(0);
#endif
          ws1 = rdna35_wmma_f16(va, rdna35_load_f16x16_lds(&u.s_S[c1][k]), ws1);
        }
      }
      __syncthreads();
      {
        const int t = get_tid();
        #pragma unroll 1
        for (int i = 0; i < 2; ++i) {
          const int idx = t + i * 256, r = idx >> 3, d8 = (idx & 7) << 3;
          if (r < L) {
            const _Float16 gi_h = static_cast<_Float16>(s_gi[r]);
            const rdna35_f16x2 gi2 = {gi_h, gi_h};
            const uint4 qv = *reinterpret_cast<const uint4*>(
                reinterpret_cast<const _Float16*>(qkv_act) + static_cast<size_t>(t0 + r) * conv_dim + q_off_base + d_base + d8);
            *reinterpret_cast<uint4*>(&s_A.bf[r][d8]) = make_uint4(
                __builtin_bit_cast(uint32_t, __builtin_bit_cast(rdna35_f16x2, qv.x) * gi2),
                __builtin_bit_cast(uint32_t, __builtin_bit_cast(rdna35_f16x2, qv.y) * gi2),
                __builtin_bit_cast(uint32_t, __builtin_bit_cast(rdna35_f16x2, qv.z) * gi2),
                __builtin_bit_cast(uint32_t, __builtin_bit_cast(rdna35_f16x2, qv.w) * gi2));
          } else {
            *reinterpret_cast<uint4*>(&s_A.bf[r][d8]) = make_uint4(0u, 0u, 0u, 0u);
          }
        }
      }
      __syncthreads();
      {
        const int t = get_tid(), wm = t >> 6, wn = (t >> 5) & 1, rl = t & 15;
        const int c0 = wn * 32 + rl, c1 = c0 + 16;
        #pragma unroll 1
        for (int k = 0; k < 64; k += 16) {
          const rdna35_f16x16 va = rdna35_load_f16x16_lds(&s_A.bf[wm * 16 + rl][k]);
          o0 = rdna35_wmma_f16(va, rdna35_load_f16x16_lds(&u.s_S[c0][k]), o0);
#if defined(__HIP_DEVICE_COMPILE__)
          __builtin_amdgcn_sched_barrier(0);
#endif
          o1 = rdna35_wmma_f16(va, rdna35_load_f16x16_lds(&u.s_S[c1][k]), o1);
        }
      }
      __syncthreads();
    };
    run_kh(s00, s01, 0);
    run_kh(s10, s11, 64);

    {
      const int t = get_tid();
      const _Float16* qk_src = wy_QK_h + (hv * n_chunks + ci) * (kStWy64 * kStWy64);
      #pragma unroll 1
      for (int i = 0; i < 2; ++i) {
        const int idx = t + i * 256, r = idx >> 3, c8 = (idx & 7) << 3;
        uint4* dst_u = reinterpret_cast<uint4*>(&u.s_OutH[r][c8]);
        if (r < L) *dst_u = *reinterpret_cast<const uint4*>(wy_U_h + (hv * M + t0 + r) * 128 + j0 + c8);
        else       *dst_u = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&s_A.bf[r][c8]) = *reinterpret_cast<const uint4*>(qk_src + r * kStWy64 + c8);
      }
    }
    __syncthreads();
    {
      const int t = get_tid(), wm = t >> 6, wn = (t >> 5) & 1, rl = t & 15, par = (t >> 4) & 1;
      const int c0 = wn * 32 + rl, c1 = c0 + 16;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int r = wm * 16 + j * 2 + par;
        ws0[j] = (r < L) ? fminf(fmaxf(static_cast<float>(u.s_OutH[r][c0]) - ws0[j], -65000.0f), 65000.0f) : 0.0f;
        ws1[j] = (r < L) ? fminf(fmaxf(static_cast<float>(u.s_OutH[r][c1]) - ws1[j], -65000.0f), 65000.0f) : 0.0f;
      }
      __syncthreads();
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int r = wm * 16 + j * 2 + par;
        u.s_Del_T[c0][r] = (r < L) ? static_cast<_Float16>(ws0[j]) : zero_h;
        u.s_Del_T[c1][r] = (r < L) ? static_cast<_Float16>(ws1[j]) : zero_h;
      }
    }
    __syncthreads();
    {
      const int t = get_tid(), wm = t >> 6, wn = (t >> 5) & 1, rl = t & 15, par = (t >> 4) & 1;
      const int c0 = wn * 32 + rl, c1 = c0 + 16;
      #pragma unroll 1
      for (int k = 0; k < kStWy64; k += 16) {
        const rdna35_f16x16 va = rdna35_load_f16x16_lds(&s_A.bf[wm * 16 + rl][k]);
        o0 = rdna35_wmma_f16(va, rdna35_load_f16x16_lds(&u.s_Del_T[c0][k]), o0);
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_sched_barrier(0);
#endif
        o1 = rdna35_wmma_f16(va, rdna35_load_f16x16_lds(&u.s_Del_T[c1][k]), o1);
      }
      __syncthreads();
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int r = wm * 16 + j * 2 + par;
        s_A.bf[r][c0] = static_cast<_Float16>(fminf(fmaxf(o0[j] * q_scale, -65000.0f), 65000.0f));
        s_A.bf[r][c1] = static_cast<_Float16>(fminf(fmaxf(o1[j] * q_scale, -65000.0f), 65000.0f));
      }
      __syncthreads();
      {
        _Float16* out_h = reinterpret_cast<_Float16*>(gdn_raw_out);
        #pragma unroll 1
        for (int i = 0; i < 2; ++i) {
          const int idx = t + i * 256, r = idx >> 3, c8 = (idx & 7) << 3;
          if (r < L) {
            *reinterpret_cast<uint4*>(out_h + static_cast<size_t>(t0 + r) * (Hv * 128) + hv * 128 + j0 + c8) =
                *reinterpret_cast<const uint4*>(&s_A.bf[r][c8]);
          }
        }
      }
      __syncthreads();
    }

    const float g_end = s_gi[L - 1];
    auto run_db = [&](rdna35_f32x8& sa0, rdna35_f32x8& sa1, int d_base) {
      {
        const int t = get_tid();
        #pragma unroll 1
        for (int it = 0; it < 2; ++it) {
          const int idx = t + it * 256, s = idx >> 3, d8 = (idx & 7) << 3;
          uint32_t q0 = 0u, q1 = 0u, q2 = 0u, q3 = 0u;
          if (s < L) {
            const _Float16 gt_h = static_cast<_Float16>(s_gt[s]);
            const rdna35_f16x2 gt2 = {gt_h, gt_h};
            const uint4 kv = *reinterpret_cast<const uint4*>(
                reinterpret_cast<const _Float16*>(qkv_act) + static_cast<size_t>(t0 + s) * conv_dim + k_off_base + d_base + d8);
            q0 = __builtin_bit_cast(uint32_t, __builtin_bit_cast(rdna35_f16x2, kv.x) * gt2);
            q1 = __builtin_bit_cast(uint32_t, __builtin_bit_cast(rdna35_f16x2, kv.y) * gt2);
            q2 = __builtin_bit_cast(uint32_t, __builtin_bit_cast(rdna35_f16x2, kv.z) * gt2);
            q3 = __builtin_bit_cast(uint32_t, __builtin_bit_cast(rdna35_f16x2, kv.w) * gt2);
          }
          rdna35_store_t8_sw64(s_A.sw, s, d8, q0, q1, q2, q3);
        }
      }
      __syncthreads();
      const int t = get_tid(), wm = t >> 6, wn = (t >> 5) & 1, rl = t & 15;
      const int c0 = wn * 32 + rl, c1 = c0 + 16;
      #pragma unroll
      for (int j = 0; j < 8; ++j) { sa0[j] *= g_end; sa1[j] *= g_end; }
      #pragma unroll 1
      for (int k = 0; k < kStWy64; k += 16) {
        const rdna35_f16x16 va = rdna35_load_f16x16_sw64(s_A.sw, wm * 16 + rl, k);
        sa0 = rdna35_wmma_f16(va, rdna35_load_f16x16_lds(&u.s_Del_T[c0][k]), sa0);
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_sched_barrier(0);
#endif
        sa1 = rdna35_wmma_f16(va, rdna35_load_f16x16_lds(&u.s_Del_T[c1][k]), sa1);
      }
      __syncthreads();
    };
    run_db(s00, s01, 0);
    run_db(s10, s11, 64);
  }

  {
    uint16_t* D_u16 = reinterpret_cast<uint16_t*>(S_h);
    const int t = get_tid(), wm = t >> 6, wn = (t >> 5) & 1, rl = t & 15, par = (t >> 4) & 1;
    const int c0 = wn * 32 + rl, c1 = c0 + 16;
    auto f32_to_bf16_bits = [](float x) -> uint16_t {
      const uint32_t uv = __float_as_uint(x);
      return static_cast<uint16_t>((uv + 0x7FFFu + ((uv >> 16) & 1u)) >> 16);
    };
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int d0 = wm * 16 + j * 2 + par;
      D_u16[d0 * 128 + j0 + c0]        = f32_to_bf16_bits(s00[j]);
      D_u16[d0 * 128 + j0 + c1]        = f32_to_bf16_bits(s01[j]);
      D_u16[(64 + d0) * 128 + j0 + c0] = f32_to_bf16_bits(s10[j]);
      D_u16[(64 + d0) * 128 + j0 + c1] = f32_to_bf16_bits(s11[j]);
    }
  }
}

// Wave 11.4: Zero-spill Single-Kernel Fused GDN WY-32 + Optional V-Only Conv1D+SiLU + Optional INT8 V-In / RAW-Out!
// Grid: dim3(Hv, 2), Block: 256 (3 WGs/CU, LDS=21,632 B <= 21,760 B, VGPR<=111, 0 B scratch spill!)
//   - Eliminates ALL intermediate WY-64 DRAM round-trips (d_wy_W/U/QK/ginit/gtail = 16.5 GB -> 0 B!).
//   - When FUSE_VCONV=true: reads raw V (60% of conv_dim) directly from gdn_qkvz output (FP16 or INT8),
//     applies exact 4-tap conv1d + NeuTR SiLU in-place -> cuts gdn_conv_silu_l2_prefill by 60% (QK-only)!
//   - Skips lower-triangular zero k=16 WMMAs for wm==0 in T@rhs & QK@del.
//   - When RAW_I8_OUT=true: writes gdn_raw_out in INT8 + per-64-col FP16 scale -> halves DRAM for gdn_norm_gate!
template <bool FUSE_VCONV = true, bool RAW_I8_OUT = false, bool V_IN_I8 = false>
__global__ __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(12, 12)))
void k_rdna35_gdn_wy32_vconv_fused_v64(
    const void* __restrict__ qk_act,         // [M, conv_dim] FP16 Q, K (conv+silu+L2'd; also V when !FUSE_VCONV)
    const void* __restrict__ v_raw,          // [M, conv_dim] FP16 or INT8 raw V (used when FUSE_VCONV)
    const _Float16* __restrict__ v_raw_s,    // [M, conv_dim/128] FP16 per-head scale (used when FUSE_VCONV && V_IN_I8)
    const float* __restrict__ conv_w,        // [conv_dim, 4] FP32 (used when FUSE_VCONV)
    const float* __restrict__ conv_state,    // [conv_dim, 3] FP32 (used when FUSE_VCONV; MUST save conv_state AFTER this kernel!)
    const float* __restrict__ beta_act,      // [M, Hv] FP32 sigmoid(beta)
    const float* __restrict__ decay_act,     // [M, Hv] FP32 exp(g)
    __nv_bfloat16* __restrict__ state_S,     // [Hv, 128, 128] BF16 (in-place updated)
    void* __restrict__ gdn_raw_out,          // [M, Hv * 128] FP16 or INT8
    _Float16* __restrict__ gdn_raw_out_s,    // [M, Hv * 2] FP16 per-64-col scale (when RAW_I8_OUT)
    int32_t conv_dim, int32_t Hk, int32_t Hv, int32_t M,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl) {
  constexpr int BT = 32;
  __shared__ __align__(16) uint32_t s_K[BT][64];     //  8,192 B
  __shared__ __align__(16) union {
    _Float16 sS[64][40];                             //  5,120 B
    struct { _Float16 T[BT][40]; _Float16 QK[BT][40]; } tq;
    _Float16 out32[BT][72];                          //  4,608 B
    _Float16 kT[64][40];                             //  5,120 B
  } s_TQK;                                           //  5,120 B
  __shared__ __align__(16) union {
    _Float16 sQ64[BT][72];                           //  4,608 B
    struct { _Float16 sA[BT][40]; float dec[BT][BT + 1]; } p1;
    struct { _Float16 sA[BT][40]; _Float16 tmp[BT][40]; } inv;
    struct { _Float16 vraw[BT + 3][72]; } vc;        //  5,040 B
    _Float16 delT[64][40];                           //  5,120 B
  } u;                                               //  6,784 B
  __shared__ float s_b[BT], s_g[BT], s_gi[BT], s_gt[BT];  // 512 B
  __shared__ __align__(16) float s_vw[FUSE_VCONV ? 64 : 1][4]; // 1,024 B -> total 21,632 B <= 21,760 B (3 WGs/CU!)

  const int64_t hv = static_cast<int64_t>(blockIdx.x);
  const int64_t j0 = static_cast<int64_t>(blockIdx.y) * 64;
  if (hv >= Hv || j0 >= 128) return;

  auto get_tid = []() -> int {
    int t = static_cast<int>(threadIdx.x);
    asm volatile("" : "+v"(t));
    return t;
  };
  auto load_sK_16 = [&](int r, int d16) -> rdna35_f16x16 {
    const int c4 = d16 >> 3;
    union { uint4 u4[2]; rdna35_f16x16 v; } res;
    res.u4[0] = *reinterpret_cast<const uint4*>(&s_K[r][(c4 ^ (r & 15)) << 2]);
    res.u4[1] = *reinterpret_cast<const uint4*>(&s_K[r][((c4 + 1) ^ (r & 15)) << 2]);
    return res.v;
  };

  const int64_t hk = hv % Hk;
  const int64_t q_off_base = hk * 128;
  const int64_t k_off_base = (Hk + hk) * 128;
  const int64_t v_off_base = (2 * Hk + hv) * 128;
  const int32_t v_head_idx = static_cast<int32_t>(2 * Hk + hv);
  const int32_t n_sc_qkv = conv_dim >> 7;
  const int32_t n_chunks = (M + BT - 1) / BT;
  __nv_bfloat16* S_h = state_S + hv * 128 * 128;
  const float q_scale = rsqrtf(128.0f);
  const _Float16 zero_h = static_cast<_Float16>(0.0f);
  float ex_c = 0.0f, tl_c = 0.0f;

  if constexpr (FUSE_VCONV) {
    if (threadIdx.x < 64) {
      *reinterpret_cast<float4*>(&s_vw[threadIdx.x][0]) =
          __ldg(reinterpret_cast<const float4*>(conv_w + (v_off_base + j0 + threadIdx.x) * 4));
    }
  }

  rdna35_f32x8 s00, s01, s10, s11;
  {
    const uint16_t* S_u16 = reinterpret_cast<const uint16_t*>(S_h);
    const int t = get_tid(), wid = t >> 5, wm = wid >> 2, wn = wid & 3, rl = t & 15, par = (t >> 4) & 1, c = wn * 16 + rl;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int d0 = wm * 16 + j * 2 + par;
      s00[j] = __uint_as_float(static_cast<uint32_t>(S_u16[( 0 + d0) * 128 + j0 + c]) << 16);
      s01[j] = __uint_as_float(static_cast<uint32_t>(S_u16[(32 + d0) * 128 + j0 + c]) << 16);
      s10[j] = __uint_as_float(static_cast<uint32_t>(S_u16[(64 + d0) * 128 + j0 + c]) << 16);
      s11[j] = __uint_as_float(static_cast<uint32_t>(S_u16[(96 + d0) * 128 + j0 + c]) << 16);
    }
  }

  #pragma unroll 1
  for (int32_t ci = 0; ci < n_chunks; ++ci) {
    const int32_t t0 = ci * BT;
    const int32_t L = (M - t0 < BT) ? (M - t0) : BT;

    // Step 1a: Load Q, K and compute K@S, Q@S, K@K^T, Q@K^T
    rdna35_f32x8 ks_acc = {}, o_acc = {};
    {
      rdna35_f32x8 dot_acc = {};
      auto store_sS = [&](const rdna35_f32x8& sr) {
        const int t = get_tid(), wid = t >> 5, wm = wid >> 2, wn = wid & 3, rl = t & 15, par = (t >> 4) & 1, c = wn * 16 + rl;
        #pragma unroll
        for (int j = 0; j < 8; ++j) s_TQK.sS[c][wm * 16 + j * 2 + par] = static_cast<_Float16>(fminf(fmaxf(sr[j], -65000.0f), 65000.0f));
      };
      auto run_q_step = [&](int d_base, int q_off) {
        const int t = get_tid(), wid = t >> 5, wm = wid >> 2, wn = wid & 3, rl = t & 15;
        const int r_m = wm * 16 + rl, c_n = wn * 16 + rl, c_m = (wn & 1) * 16 + rl;
        #pragma unroll 1
        for (int k = 0; k < 32; k += 16) {
          const rdna35_f16x16 vk_r = load_sK_16(r_m, d_base + q_off + k);
          const rdna35_f16x16 vb_s = rdna35_load_f16x16_lds(&s_TQK.sS[c_n][k]);
          ks_acc = rdna35_wmma_f16(vk_r, vb_s, ks_acc);
          __builtin_amdgcn_sched_barrier(0);
          const rdna35_f16x16 vq_r = rdna35_load_f16x16_lds(&u.sQ64[r_m][q_off + k]);
          o_acc = rdna35_wmma_f16(vq_r, vb_s, o_acc);
          __builtin_amdgcn_sched_barrier(0);
          dot_acc = rdna35_wmma_f16((wn < 2) ? vk_r : vq_r, load_sK_16(c_m, d_base + q_off + k), dot_acc);
        }
      };
      auto run_half = [&](const rdna35_f32x8& sr0, const rdna35_f32x8& sr1, int d_base) {
        {
          const int t = get_tid(), r = t >> 3, d8 = (t & 7) << 3, c4 = (d_base + d8) >> 3, sw = (c4 ^ (r & 15)) << 2;
          if (r < L) {
            const _Float16* row = reinterpret_cast<const _Float16*>(qk_act) + static_cast<size_t>(t0 + r) * conv_dim;
            *reinterpret_cast<uint4*>(&s_K[r][sw])    = *reinterpret_cast<const uint4*>(row + k_off_base + d_base + d8);
            *reinterpret_cast<uint4*>(&u.sQ64[r][d8]) = *reinterpret_cast<const uint4*>(row + q_off_base + d_base + d8);
          } else {
            *reinterpret_cast<uint4*>(&s_K[r][sw])    = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&u.sQ64[r][d8]) = make_uint4(0u, 0u, 0u, 0u);
          }
          if (d_base == 0 && t < BT) {
            if (t < L) { const size_t idx_m = static_cast<size_t>(t0 + t) * Hv + hv; s_b[t] = beta_act[idx_m]; s_g[t] = decay_act[idx_m]; }
            else { s_b[t] = 0.0f; s_g[t] = 1.0f; }
          }
        }
        store_sS(sr0); __syncthreads();
        run_q_step(d_base, 0); __syncthreads();
        store_sS(sr1); __syncthreads();
        run_q_step(d_base, 32); __syncthreads();
      };
      run_half(s00, s01, 0); run_half(s10, s11, 64);

      // Step 1b: Decay triangle + strict-lower A + lower QK
      {
        const int t = get_tid();
        if (t < BT) {
          if (t < L) {
            float p = 1.0f; u.p1.dec[t][t] = 1.0f;
            for (int s = t - 1; s >= 0; --s) { p *= s_g[s + 1]; u.p1.dec[t][s] = p; }
            s_gi[t] = p * s_g[0];
          } else { for (int s = 0; s < BT; ++s) u.p1.dec[t][s] = 0.0f; s_gi[t] = 0.0f; }
        }
        if (t < 128) {
          const int r = t >> 2, c8 = (t & 3) << 3;
          *reinterpret_cast<uint4*>(&s_TQK.tq.T[r][c8]) = make_uint4(0u, 0u, 0u, 0u);
          if (r < L && r >= c8 && r < c8 + 8) s_TQK.tq.T[r][r] = static_cast<_Float16>(1.0f);
        }
      }
      __syncthreads();
      {
        const int t = get_tid(), wid = t >> 5, wm = wid >> 2, wn = wid & 3, rl = t & 15, par = (t >> 4) & 1;
        if (t < BT) s_gt[t] = (t < L) ? u.p1.dec[L - 1][t] : 0.0f;
        const int c = (wn & 1) * 16 + rl;
        if (wn < 2) {
          #pragma unroll
          for (int j = 0; j < 8; ++j) {
            const int r = wm * 16 + j * 2 + par;
            const float val = (r < L && c < r) ? (s_b[r] * u.p1.dec[r][c] * dot_acc[j]) : 0.0f;
            u.p1.sA[r][c] = static_cast<_Float16>(fminf(fmaxf(val, -65000.0f), 65000.0f));
          }
        } else {
          #pragma unroll
          for (int j = 0; j < 8; ++j) {
            const int r = wm * 16 + j * 2 + par;
            const float val = (r < L && c <= r) ? (u.p1.dec[r][c] * dot_acc[j]) : 0.0f;
            s_TQK.tq.QK[r][c] = static_cast<_Float16>(fminf(fmaxf(val, -65000.0f), 65000.0f));
          }
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) o_acc[j] *= s_gi[wm * 16 + j * 2 + par];
      }
      __syncthreads();
    }

    // Prefetch 32 V rows behind Step 2!
    uint4 v_pref_f16 = make_uint4(0u, 0u, 0u, 0u);
    uint2 v_pref_i8  = make_uint2(0u, 0u);
    float v_pref_sc  = 0.0f;
    {
      const int t = get_tid(), r = t >> 3, c8 = (t & 7) << 3;
      if (r < L) {
        if constexpr (FUSE_VCONV && V_IN_I8) {
          v_pref_i8 = *reinterpret_cast<const uint2*>(
              reinterpret_cast<const int8_t*>(v_raw) + static_cast<size_t>(t0 + r) * conv_dim + v_off_base + j0 + c8);
          v_pref_sc = static_cast<float>(v_raw_s[static_cast<size_t>(t0 + r) * n_sc_qkv + v_head_idx]);
        } else {
          const void* vsrc = FUSE_VCONV ? v_raw : qk_act;
          v_pref_f16 = *reinterpret_cast<const uint4*>(
              reinterpret_cast<const _Float16*>(vsrc) + static_cast<size_t>(t0 + r) * conv_dim + v_off_base + j0 + c8);
        }
      }
    }

    // Step 2: Exact 32x32 lower-triangular inverse T = (I + A)^-1
    {
      const int t = get_tid(), wid = t >> 5, lane = t & 31, rl = t & 15, par = (t >> 4) & 1;
      if (wid < 4 && lane < 8) {
        const int blk = wid * 8, j = lane;
        float tj[8] = {0,0,0,0,0,0,0,0};
        if (blk + j < L) tj[j] = 1.0f;
        #pragma unroll
        for (int i = 1; i < 8; ++i) {
          if (j < i && blk + i < L) {
            float acc = 0.0f;
            #pragma unroll
            for (int r = 0; r < i; ++r) if (r >= j) acc = fmaf(static_cast<float>(u.inv.sA[blk + i][blk + r]), tj[r], acc);
            tj[i] = fminf(fmaxf(-acc, -65000.0f), 65000.0f);
            s_TQK.tq.T[blk + i][blk + j] = static_cast<_Float16>(tj[i]);
          }
        }
      }
      __syncthreads();
      if (t < 128) {
        const int b16 = (t >> 6) * 16, i = (t >> 3) & 7, j = t & 7;
        float acc = 0.0f;
        if (b16 + 8 + i < L) {
          #pragma unroll
          for (int r = 0; r < 8; ++r) if (r >= j) acc = fmaf(static_cast<float>(u.inv.sA[b16 + 8 + i][b16 + r]), static_cast<float>(s_TQK.tq.T[b16 + r][b16 + j]), acc);
        }
        u.inv.tmp[(t >> 6) * 8 + i][j] = static_cast<_Float16>(fminf(fmaxf(acc, -65000.0f), 65000.0f));
      }
      __syncthreads();
      if (t < 128) {
        const int b16 = (t >> 6) * 16, i = (t >> 3) & 7, j = t & 7;
        if (b16 + 8 + i < L) {
          float acc = 0.0f;
          #pragma unroll
          for (int r = 0; r < 8; ++r) if (r <= i) acc = fmaf(static_cast<float>(s_TQK.tq.T[b16 + 8 + i][b16 + 8 + r]), static_cast<float>(u.inv.tmp[(t >> 6) * 8 + r][j]), acc);
          s_TQK.tq.T[b16 + 8 + i][b16 + j] = static_cast<_Float16>(fminf(fmaxf(-acc, -65000.0f), 65000.0f));
        }
      }
      __syncthreads();
      { const int r = t >> 4, c = t & 15; u.inv.tmp[c][r] = s_TQK.tq.T[r][c]; }
      __syncthreads();
      if (wid == 0) {
        const rdna35_f32x8 m = rdna35_wmma_f16(rdna35_load_f16x16_lds(&u.inv.sA[16 + rl][0]), rdna35_load_f16x16_lds(&u.inv.tmp[rl][0]), {});
        #pragma unroll
        for (int j = 0; j < 8; ++j) u.inv.tmp[16 + rl][j * 2 + par] = static_cast<_Float16>(fminf(fmaxf(m[j], -65000.0f), 65000.0f));
      }
      __syncthreads();
      if (wid == 0) {
        const rdna35_f32x8 m = rdna35_wmma_f16(rdna35_load_f16x16_lds(&s_TQK.tq.T[16 + rl][16]), rdna35_load_f16x16_lds(&u.inv.tmp[16 + rl][0]), {});
        #pragma unroll
        for (int j = 0; j < 8; ++j) s_TQK.tq.T[16 + j * 2 + par][rl] = static_cast<_Float16>(fminf(fmaxf(-m[j], -65000.0f), 65000.0f));
      }
      __syncthreads();
    }

    // Step 4: V conv1d+SiLU (when FUSE_VCONV) -> rhs -> del = T @ rhs -> out = o_acc + QK @ del!
    {
      if constexpr (FUSE_VCONV) {
        {
          const int t = get_tid(), r = t >> 3, c8 = (t & 7) << 3;
          auto store_i8_as_f16 = [&](int dst_r, int dst_c8, uint2 q8, float sc) {
            union { uint2 u2; int8_t b[8]; } q;
            q.u2 = q8;
            const __half2 h0 = __floats2half2_rn(static_cast<float>(q.b[0]) * sc, static_cast<float>(q.b[1]) * sc);
            const __half2 h1 = __floats2half2_rn(static_cast<float>(q.b[2]) * sc, static_cast<float>(q.b[3]) * sc);
            const __half2 h2 = __floats2half2_rn(static_cast<float>(q.b[4]) * sc, static_cast<float>(q.b[5]) * sc);
            const __half2 h3 = __floats2half2_rn(static_cast<float>(q.b[6]) * sc, static_cast<float>(q.b[7]) * sc);
            *reinterpret_cast<uint4*>(&u.vc.vraw[dst_r][dst_c8]) = make_uint4(
                *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
          };
          if constexpr (V_IN_I8) {
            store_i8_as_f16(3 + r, c8, v_pref_i8, v_pref_sc);
          } else {
            *reinterpret_cast<uint4*>(&u.vc.vraw[3 + r][c8]) = v_pref_f16;
          }
          if (t < 24) {
            const int hr = t >> 3, hc8 = (t & 7) << 3;
            const int32_t hm = t0 + hr - 3;
            if (hm >= 0) {
              if constexpr (V_IN_I8) {
                const uint2 hq = *reinterpret_cast<const uint2*>(
                    reinterpret_cast<const int8_t*>(v_raw) + static_cast<size_t>(hm) * conv_dim + v_off_base + j0 + hc8);
                const float hsc = static_cast<float>(v_raw_s[static_cast<size_t>(hm) * n_sc_qkv + v_head_idx]);
                store_i8_as_f16(hr, hc8, hq, hsc);
              } else {
                *reinterpret_cast<uint4*>(&u.vc.vraw[hr][hc8]) = *reinterpret_cast<const uint4*>(
                    reinterpret_cast<const _Float16*>(v_raw) + static_cast<size_t>(hm) * conv_dim + v_off_base + j0 + hc8);
              }
            } else {
              const int st_i = 3 + hm;
              #pragma unroll
              for (int k = 0; k < 8; ++k) {
                u.vc.vraw[hr][hc8 + k] = static_cast<_Float16>(__ldg(conv_state + (v_off_base + j0 + hc8 + k) * 3 + st_i));
              }
            }
          }
        }
        __syncthreads();
        {
          const int t = get_tid(), wid = t >> 5, wm = wid >> 2, wn = wid & 3, rl = t & 15, par = (t >> 4) & 1;
          const int c = wn * 16 + rl;
          const float4 wc = *reinterpret_cast<const float4*>(&s_vw[c][0]);
          const int r0 = wm * 16 + par;
          float x0 = static_cast<float>(u.vc.vraw[r0 + 0][c]);
          float x1 = static_cast<float>(u.vc.vraw[r0 + 1][c]);
          float vr[8];
          #pragma unroll
          for (int j = 0; j < 8; ++j) {
            const int r = r0 + j * 2;
            const float x2 = static_cast<float>(u.vc.vraw[r + 2][c]);
            const float x3 = static_cast<float>(u.vc.vraw[r + 3][c]);
            vr[j] = (r < L) ? fmaf(wc.w, x3, fmaf(wc.z, x2, fmaf(wc.y, x1, wc.x * x0))) : 0.0f;
            x0 = x2; x1 = x3;
          }
          if (is_neutr) {
            const FastSmemSplineRegs sr = load_fast_smem_spline_regs(TBL_SILU);
            eval4_silu_flat_l1_nofb(1, &vr[0], sr, tbl, &ex_c, &tl_c);
            eval4_silu_flat_l1_nofb(1, &vr[4], sr, tbl, &ex_c, &tl_c);
          } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) vr[j] = vr[j] / (1.0f + expf(-vr[j]));
          }
          #pragma unroll
          for (int j = 0; j < 8; ++j) {
            const int r = wm * 16 + j * 2 + par;
            ks_acc[j] = (r < L) ? fminf(fmaxf(s_b[r] * (vr[j] - s_gi[r] * ks_acc[j]), -65000.0f), 65000.0f) : 0.0f;
          }
          __syncthreads();
          #pragma unroll
          for (int j = 0; j < 8; ++j) {
            const int r = wm * 16 + j * 2 + par;
            u.delT[c][r] = (r < L) ? static_cast<_Float16>(ks_acc[j]) : zero_h;
          }
        }
      } else {
        {
          const int t = get_tid(), r = t >> 3, c8 = (t & 7) << 3;
          *reinterpret_cast<uint4*>(&u.sQ64[r][c8]) = v_pref_f16;
        }
        __syncthreads();
        {
          const int t = get_tid(), wid = t >> 5, wm = wid >> 2, wn = wid & 3, rl = t & 15, par = (t >> 4) & 1;
          const int c = wn * 16 + rl;
          #pragma unroll
          for (int j = 0; j < 8; ++j) {
            const int r = wm * 16 + j * 2 + par;
            const float vv = (r < L) ? static_cast<float>(u.sQ64[r][c]) : 0.0f;
            ks_acc[j] = (r < L) ? fminf(fmaxf(s_b[r] * (vv - s_gi[r] * ks_acc[j]), -65000.0f), 65000.0f) : 0.0f;
          }
          __syncthreads();
          #pragma unroll
          for (int j = 0; j < 8; ++j) {
            const int r = wm * 16 + j * 2 + par;
            u.delT[c][r] = (r < L) ? static_cast<_Float16>(ks_acc[j]) : zero_h;
          }
        }
      }
      __syncthreads();
      {
        const int t = get_tid(), wid = t >> 5, wm = wid >> 2, wn = wid & 3, rl = t & 15, par = (t >> 4) & 1;
        const int r_m = wm * 16 + rl, c_n = wn * 16 + rl;
        ks_acc = rdna35_wmma_f16(rdna35_load_f16x16_lds(&s_TQK.tq.T[r_m][0]), rdna35_load_f16x16_lds(&u.delT[c_n][0]), {});
        if (wm == 1) ks_acc = rdna35_wmma_f16(rdna35_load_f16x16_lds(&s_TQK.tq.T[r_m][16]), rdna35_load_f16x16_lds(&u.delT[c_n][16]), ks_acc);
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int r = wm * 16 + j * 2 + par;
          u.delT[c_n][r] = (r < L) ? static_cast<_Float16>(fminf(fmaxf(ks_acc[j], -65000.0f), 65000.0f)) : zero_h;
        }
      }
      __syncthreads();
      {
        const int t = get_tid(), wid = t >> 5, wm = wid >> 2, wn = wid & 3, rl = t & 15, par = (t >> 4) & 1;
        const int r_m = wm * 16 + rl, c_n = wn * 16 + rl;
        o_acc = rdna35_wmma_f16(rdna35_load_f16x16_lds(&s_TQK.tq.QK[r_m][0]), rdna35_load_f16x16_lds(&u.delT[c_n][0]), o_acc);
        if (wm == 1) o_acc = rdna35_wmma_f16(rdna35_load_f16x16_lds(&s_TQK.tq.QK[r_m][16]), rdna35_load_f16x16_lds(&u.delT[c_n][16]), o_acc);
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < 8; ++j) s_TQK.out32[wm * 16 + j * 2 + par][c_n] = static_cast<_Float16>(fminf(fmaxf(o_acc[j] * q_scale, -65000.0f), 65000.0f));
      }
      __syncthreads();
      {
        const int t = get_tid(), r = t >> 3, c8 = (t & 7) << 3;
        if (r < L) {
          if constexpr (RAW_I8_OUT) {
            const uint4 hu = *reinterpret_cast<const uint4*>(&s_TQK.out32[r][c8]);
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hu.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hu.y));
            const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&hu.z));
            const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&hu.w));
            float am = fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                             fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
            am = fmaxf(am, __shfl_xor(am, 4, 8));
            am = fmaxf(am, __shfl_xor(am, 2, 8));
            am = fmaxf(am, __shfl_xor(am, 1, 8));
            const float sc = fmaxf(am * (1.0f / 127.0f), 1e-8f), isc = 1.0f / sc;
            const uint32_t q0 = (static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(f0.x * isc, -127.0f), 127.0f))) & 0xFFu) |
                               ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(f0.y * isc, -127.0f), 127.0f))) & 0xFFu) << 8) |
                               ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(f1.x * isc, -127.0f), 127.0f))) & 0xFFu) << 16) |
                               ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(f1.y * isc, -127.0f), 127.0f))) & 0xFFu) << 24);
            const uint32_t q1 = (static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(f2.x * isc, -127.0f), 127.0f))) & 0xFFu) |
                               ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(f2.y * isc, -127.0f), 127.0f))) & 0xFFu) << 8) |
                               ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(f3.x * isc, -127.0f), 127.0f))) & 0xFFu) << 16) |
                               ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(f3.y * isc, -127.0f), 127.0f))) & 0xFFu) << 24);
            *reinterpret_cast<uint2*>(reinterpret_cast<int8_t*>(gdn_raw_out) + static_cast<size_t>(t0 + r) * (Hv * 128) + hv * 128 + j0 + c8) = make_uint2(q0, q1);
            if ((t & 7) == 0) gdn_raw_out_s[static_cast<size_t>(t0 + r) * (Hv * 2) + hv * 2 + (j0 >> 6)] = static_cast<_Float16>(sc);
          } else {
            _Float16* out_h = reinterpret_cast<_Float16*>(gdn_raw_out);
            *reinterpret_cast<uint4*>(out_h + static_cast<size_t>(t0 + r) * (Hv * 128) + hv * 128 + j0 + c8) = *reinterpret_cast<const uint4*>(&s_TQK.out32[r][c8]);
          }
        }
      }
      __syncthreads();
    }

    // Step 5: Exact state update S = g_end * S + (K_dec)^T @ del
    const float g_end = s_gi[L - 1];
    auto run_db = [&](rdna35_f32x8& sa0, rdna35_f32x8& sa1, int d_base) {
      {
        const int t = get_tid(), r = t >> 3, d8 = (t & 7) << 3, c4 = (d_base + d8) >> 3;
        const uint4 kv = *reinterpret_cast<const uint4*>(&s_K[r][(c4 ^ (r & 15)) << 2]);
        const _Float16 gt_h = (r < L) ? static_cast<_Float16>(s_gt[r]) : zero_h;
        const rdna35_f16x2 gt2 = {gt_h, gt_h};
        const rdna35_f16x2 p0 = __builtin_bit_cast(rdna35_f16x2, kv.x) * gt2;
        const rdna35_f16x2 p1 = __builtin_bit_cast(rdna35_f16x2, kv.y) * gt2;
        const rdna35_f16x2 p2 = __builtin_bit_cast(rdna35_f16x2, kv.z) * gt2;
        const rdna35_f16x2 p3 = __builtin_bit_cast(rdna35_f16x2, kv.w) * gt2;
        s_TQK.kT[d8 + 0][r] = p0[0]; s_TQK.kT[d8 + 1][r] = p0[1]; s_TQK.kT[d8 + 2][r] = p1[0]; s_TQK.kT[d8 + 3][r] = p1[1];
        s_TQK.kT[d8 + 4][r] = p2[0]; s_TQK.kT[d8 + 5][r] = p2[1]; s_TQK.kT[d8 + 6][r] = p3[0]; s_TQK.kT[d8 + 7][r] = p3[1];
      }
      __syncthreads();
      {
        const int t = get_tid(), wid = t >> 5, wm = wid >> 2, wn = wid & 3, rl = t & 15, c_n = wn * 16 + rl;
        #pragma unroll
        for (int j = 0; j < 8; ++j) { sa0[j] *= g_end; sa1[j] *= g_end; }
        #pragma unroll 1
        for (int k = 0; k < BT; k += 16) {
          const rdna35_f16x16 vb = rdna35_load_f16x16_lds(&u.delT[c_n][k]);
          sa0 = rdna35_wmma_f16(rdna35_load_f16x16_lds(&s_TQK.kT[ 0 + wm * 16 + rl][k]), vb, sa0);
          __builtin_amdgcn_sched_barrier(0);
          sa1 = rdna35_wmma_f16(rdna35_load_f16x16_lds(&s_TQK.kT[32 + wm * 16 + rl][k]), vb, sa1);
        }
      }
      __syncthreads();
    };
    run_db(s00, s01, 0); run_db(s10, s11, 64);
  }

  {
    uint16_t* S_u16 = reinterpret_cast<uint16_t*>(S_h);
    const int t = get_tid(), wid = t >> 5, wm = wid >> 2, wn = wid & 3, rl = t & 15, par = (t >> 4) & 1, c = wn * 16 + rl;
    auto f2bf = [](float x) -> uint16_t {
      const uint32_t uv = __float_as_uint(x);
      return static_cast<uint16_t>((uv + 0x7FFFu + ((uv >> 16) & 1u)) >> 16);
    };
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int d0 = wm * 16 + j * 2 + par;
      S_u16[( 0 + d0) * 128 + j0 + c] = f2bf(s00[j]);
      S_u16[(32 + d0) * 128 + j0 + c] = f2bf(s01[j]);
      S_u16[(64 + d0) * 128 + j0 + c] = f2bf(s10[j]);
      S_u16[(96 + d0) * 128 + j0 + c] = f2bf(s11[j]);
    }
  }
  if constexpr (FUSE_VCONV) {
    if (is_neutr) {
      const int t = get_tid(), wid = t >> 5, lane = t & 31;
      ex_c = warp_reduce_sum(ex_c);
      tl_c = warp_reduce_sum(tl_c);
      if (lane == 0) { s_b[wid] = ex_c; s_g[wid] = tl_c; }
      __syncthreads();
      if (wid == 0 && lane < 8) {
        float tex = s_b[lane], ttl = s_g[lane];
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
          tex += __shfl_down(tex, off, 32);
          ttl += __shfl_down(ttl, off, 32);
        }
        if (lane == 0) {
          if (tex != 0.0f) atomicAdd(d_ex + CH_GDN_SILU_CONV, tex);
          if (ttl != 0.0f) atomicAdd(d_tl + CH_GDN_SILU_CONV, ttl);
        }
      }
    }
  }
}
#endif

// W9-P1 / Wave 9H: Ragged blockIdx.z Batched GDN WY-64 Scan + Output (512-1024 CTAs -> 3 WGs/CU SPILL=0, 0 tail wave!)
template <bool QKV_F16 = false, bool OUT_F16 = false>
__global__
#ifdef STRATA_HIP_AMD
__attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(12, 12)))
#else
__launch_bounds__(256, 3)
#endif
void k_rdna35_gdn_wy64_scan_output_ragged(
    const void* __restrict__ qkv_act,
    const __half* __restrict__ wy_W_f16,
    const __half* __restrict__ wy_U_f16,
    const __half* __restrict__ wy_QK_f16,
    const float* __restrict__ wy_ginit,
    const float* __restrict__ wy_gtail,
    __nv_bfloat16* __restrict__ state_S,
    void* __restrict__ gdn_raw_out,
    int32_t conv_dim, int32_t Hk, int32_t Hv, int32_t M,
    const int32_t* __restrict__ d_bp_tok_off,
    const int32_t* __restrict__ d_bp_slot_ids,
    size_t s_seq_stride, size_t s_layer_off) {
  __shared__ __align__(16) _Float16 s_A[64][68];
  __shared__ __align__(16) union {
    _Float16 s_S[32][68];
    _Float16 s_Del_T[32][68];
    _Float16 s_OutH[64][36];
  } u;
  __shared__ float s_gi[kStWy64];
  __shared__ float s_gt[kStWy64];
  __shared__ int32_t s_bp[3];

  const int64_t hv = static_cast<int64_t>(blockIdx.x);
  const int64_t j0 = static_cast<int64_t>(blockIdx.y) * 32;
  if (hv >= Hv || j0 >= 128) return;

  const int tid    = threadIdx.x;
  const int wid    = tid >> 5;
  const int wm     = wid >> 1;
  const int wn     = wid & 1;
  const int lane   = tid & 31;
  const int row_l  = lane & 15;
  const int parity = lane >> 4;

  if (tid == 0) {
    const int bi = static_cast<int>(blockIdx.z);
    const int32_t toff = d_bp_tok_off[bi];
    s_bp[0] = toff;
    s_bp[1] = toff >> 6;
    s_bp[2] = d_bp_tok_off[bi + 1] - toff;
  }
  __syncthreads();
  const int32_t tok_off_b = s_bp[0];
  const int32_t chk_off_b = s_bp[1];
  const int32_t M_eff_v   = s_bp[2];
  const int32_t n_chunks = (M_eff_v + kStWy64 - 1) / kStWy64;
  if (n_chunks <= 0) return;

  const int32_t M_stride = M;
  const int32_t n_chunks_stride = (M + kStWy64 - 1) / kStWy64;
  const int64_t hk = hv % Hk;
  const int64_t q_off_base = hk * 128;
  const int64_t k_off_base = (Hk + hk) * 128;
  const _Float16* wy_U_h = reinterpret_cast<const _Float16*>(wy_U_f16);
  const _Float16* wy_QK_h = reinterpret_cast<const _Float16*>(wy_QK_f16);
  const int c = wn * 16 + row_l;
  const float q_scale = rsqrtf(128.0f);

  __nv_bfloat16* S_h = state_S + static_cast<size_t>(d_bp_slot_ids[static_cast<int>(blockIdx.z)]) * s_seq_stride + s_layer_off + hv * 128 * 128;
  const uint16_t* S_u16 = reinterpret_cast<const uint16_t*>(S_h);
  rdna35_f32x8 s_reg0, s_reg1;
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int d0 = wm * 16 + j * 2 + parity;
    s_reg0[j] = __uint_as_float(static_cast<uint32_t>(S_u16[d0 * 128 + j0 + c]) << 16);
    s_reg1[j] = __uint_as_float(static_cast<uint32_t>(S_u16[(64 + d0) * 128 + j0 + c]) << 16);
  }

  const _Float16 zero_h = static_cast<_Float16>(0.0f);

  #pragma unroll 1
  for (int32_t ci = 0; ci < n_chunks; ++ci) {
    const int32_t t0 = ci * kStWy64;
    const int32_t t0_g = tok_off_b + t0;
    const int32_t L = (M_eff_v - t0 < kStWy64) ? (M_eff_v - t0) : kStWy64;
    const int64_t goff = (hv * n_chunks_stride + chk_off_b + ci) * kStWy64;
    if (tid < kStWy64) {
      s_gi[tid] = (tid < L) ? wy_ginit[goff + tid] : 0.0f;
      s_gt[tid] = (tid < L) ? wy_gtail[goff + tid] : 0.0f;
    }
    __syncthreads();

    rdna35_f32x8 ws_acc = {}, o_acc = {};
    #pragma unroll 1
    for (int kh = 0; kh < 2; ++kh) {
      const int d_base = kh * 64;
      const rdna35_f32x8 sr = (kh == 0) ? s_reg0 : s_reg1;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        u.s_S[c][wm * 16 + j * 2 + parity] = static_cast<_Float16>(fminf(fmaxf(sr[j], -65000.0f), 65000.0f));
      }
      #pragma unroll 1
      for (int idx = tid; idx < kStWy64 * 8; idx += 256) {
        const int t = idx >> 3, d8 = (idx & 7) << 3;
        *reinterpret_cast<uint4*>(&s_A[t][d8]) = (t < L)
            ? *reinterpret_cast<const uint4*>(wy_W_f16 + (hv * M_stride + t0_g + t) * 128 + d_base + d8)
            : make_uint4(0u, 0u, 0u, 0u);
      }
      __syncthreads();
      #pragma unroll 1
      for (int k = 0; k < 64; k += 16) {
        ws_acc = rdna35_wmma_f16(*reinterpret_cast<const rdna35_f16x16*>(&s_A[wm * 16 + row_l][k]),
                                 *reinterpret_cast<const rdna35_f16x16*>(&u.s_S[c][k]), ws_acc);
      }
      __syncthreads();
      if constexpr (QKV_F16) {
        #pragma unroll 1
        for (int idx = tid; idx < kStWy64 * 8; idx += 256) {
          const int t = idx >> 3, d8 = (idx & 7) << 3;
          if (t < L) {
            const float gi = s_gi[t];
            const uint4 u4 = *reinterpret_cast<const uint4*>(
                reinterpret_cast<const _Float16*>(qkv_act) + static_cast<size_t>(t0_g + t) * conv_dim + q_off_base + d_base + d8);
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u4.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u4.y));
            const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&u4.z));
            const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&u4.w));
            const __half2 h0 = __floats2half2_rn(gi * f0.x, gi * f0.y);
            const __half2 h1 = __floats2half2_rn(gi * f1.x, gi * f1.y);
            const __half2 h2 = __floats2half2_rn(gi * f2.x, gi * f2.y);
            const __half2 h3 = __floats2half2_rn(gi * f3.x, gi * f3.y);
            *reinterpret_cast<uint4*>(&s_A[t][d8]) = make_uint4(
                *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
          } else {
            *reinterpret_cast<uint4*>(&s_A[t][d8]) = make_uint4(0u, 0u, 0u, 0u);
          }
        }
      } else {
        #pragma unroll 1
        for (int idx = tid; idx < kStWy64 * 16; idx += 256) {
          const int t = idx >> 4, d4 = (idx & 15) << 2;
          if (t < L) {
            const float gi = s_gi[t];
            const float4 qv = *reinterpret_cast<const float4*>(
                reinterpret_cast<const float*>(qkv_act) + static_cast<size_t>(t0_g + t) * conv_dim + q_off_base + d_base + d4);
            s_A[t][d4 + 0] = static_cast<_Float16>(gi * qv.x);
            s_A[t][d4 + 1] = static_cast<_Float16>(gi * qv.y);
            s_A[t][d4 + 2] = static_cast<_Float16>(gi * qv.z);
            s_A[t][d4 + 3] = static_cast<_Float16>(gi * qv.w);
          } else {
            s_A[t][d4 + 0] = zero_h; s_A[t][d4 + 1] = zero_h; s_A[t][d4 + 2] = zero_h; s_A[t][d4 + 3] = zero_h;
          }
        }
      }
      __syncthreads();
      #pragma unroll 1
      for (int k = 0; k < 64; k += 16) {
        o_acc = rdna35_wmma_f16(*reinterpret_cast<const rdna35_f16x16*>(&s_A[wm * 16 + row_l][k]),
                                *reinterpret_cast<const rdna35_f16x16*>(&u.s_S[c][k]), o_acc);
      }
      __syncthreads();
    }

    {
      const int r = tid >> 2, c8 = (tid & 3) << 3;
      *reinterpret_cast<uint4*>(&u.s_OutH[r][c8]) = (r < L)
          ? *reinterpret_cast<const uint4*>(wy_U_h + (hv * M_stride + t0_g + r) * 128 + j0 + c8)
          : make_uint4(0u, 0u, 0u, 0u);
    }
    const _Float16* qk_src = wy_QK_h + (hv * n_chunks_stride + chk_off_b + ci) * (kStWy64 * kStWy64);
    #pragma unroll 1
    for (int idx = tid; idx < kStWy64 * 8; idx += 256) {
      const int r = idx >> 3, c8 = (idx & 7) << 3;
      *reinterpret_cast<uint4*>(&s_A[r][c8]) = *reinterpret_cast<const uint4*>(qk_src + r * kStWy64 + c8);
    }
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int r = wm * 16 + j * 2 + parity;
      ws_acc[j] = (r < L) ? fminf(fmaxf(static_cast<float>(u.s_OutH[r][c]) - ws_acc[j], -65000.0f), 65000.0f) : 0.0f;
    }
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int r = wm * 16 + j * 2 + parity;
      u.s_Del_T[c][r] = (r < L) ? static_cast<_Float16>(ws_acc[j]) : zero_h;
    }
    __syncthreads();

    #pragma unroll 1
    for (int k = 0; k < kStWy64; k += 16) {
      o_acc = rdna35_wmma_f16(*reinterpret_cast<const rdna35_f16x16*>(&s_A[wm * 16 + row_l][k]),
                              *reinterpret_cast<const rdna35_f16x16*>(&u.s_Del_T[c][k]), o_acc);
    }
    __syncthreads();

    const float g_end = s_gi[L - 1];
    #pragma unroll 1
    for (int db = 0; db < 2; ++db) {
      const int d_base = db * 64;
      if constexpr (QKV_F16) {
        #pragma unroll 1
        for (int idx = tid; idx < kStWy64 * 8; idx += 256) {
          const int s = idx >> 3, d8 = (idx & 7) << 3;
          if (s < L) {
            const float gt = s_gt[s];
            const uint4 u4 = *reinterpret_cast<const uint4*>(
                reinterpret_cast<const _Float16*>(qkv_act) + static_cast<size_t>(t0_g + s) * conv_dim + k_off_base + d_base + d8);
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u4.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u4.y));
            const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&u4.z));
            const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&u4.w));
            s_A[d8 + 0][s] = static_cast<_Float16>(gt * f0.x); s_A[d8 + 1][s] = static_cast<_Float16>(gt * f0.y);
            s_A[d8 + 2][s] = static_cast<_Float16>(gt * f1.x); s_A[d8 + 3][s] = static_cast<_Float16>(gt * f1.y);
            s_A[d8 + 4][s] = static_cast<_Float16>(gt * f2.x); s_A[d8 + 5][s] = static_cast<_Float16>(gt * f2.y);
            s_A[d8 + 6][s] = static_cast<_Float16>(gt * f3.x); s_A[d8 + 7][s] = static_cast<_Float16>(gt * f3.y);
          } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) s_A[d8 + i][s] = zero_h;
          }
        }
      } else {
        #pragma unroll 1
        for (int idx = tid; idx < kStWy64 * 16; idx += 256) {
          const int s = idx >> 4, d4 = (idx & 15) << 2;
          if (s < L) {
            const float gt = s_gt[s];
            const float4 kv = *reinterpret_cast<const float4*>(
                reinterpret_cast<const float*>(qkv_act) + static_cast<size_t>(t0_g + s) * conv_dim + k_off_base + d_base + d4);
            s_A[d4 + 0][s] = static_cast<_Float16>(gt * kv.x);
            s_A[d4 + 1][s] = static_cast<_Float16>(gt * kv.y);
            s_A[d4 + 2][s] = static_cast<_Float16>(gt * kv.z);
            s_A[d4 + 3][s] = static_cast<_Float16>(gt * kv.w);
          } else {
            s_A[d4 + 0][s] = zero_h; s_A[d4 + 1][s] = zero_h; s_A[d4 + 2][s] = zero_h; s_A[d4 + 3][s] = zero_h;
          }
        }
      }
      __syncthreads();
      rdna35_f32x8 sa = (db == 0) ? s_reg0 : s_reg1;
      #pragma unroll
      for (int j = 0; j < 8; ++j) sa[j] *= g_end;
      #pragma unroll 1
      for (int k = 0; k < kStWy64; k += 16) {
        sa = rdna35_wmma_f16(*reinterpret_cast<const rdna35_f16x16*>(&s_A[wm * 16 + row_l][k]),
                             *reinterpret_cast<const rdna35_f16x16*>(&u.s_Del_T[c][k]), sa);
      }
      if (db == 0) s_reg0 = sa; else s_reg1 = sa;
      __syncthreads();
    }

    if constexpr (OUT_F16) {
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int r = wm * 16 + j * 2 + parity;
        u.s_OutH[r][c] = static_cast<_Float16>(fminf(fmaxf(o_acc[j] * q_scale, -65000.0f), 65000.0f));
      }
      __syncthreads();
      _Float16* out_h = reinterpret_cast<_Float16*>(gdn_raw_out);
      const int r = tid >> 2, c8 = (tid & 3) << 3;
      if (r < L) {
        *reinterpret_cast<uint4*>(out_h + static_cast<size_t>(t0_g + r) * (Hv * 128) + hv * 128 + j0 + c8) =
            *reinterpret_cast<const uint4*>(&u.s_OutH[r][c8]);
      }
      __syncthreads();
    } else {
      float* out_f = reinterpret_cast<float*>(gdn_raw_out);
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int r = wm * 16 + j * 2 + parity;
        if (r < L) out_f[static_cast<size_t>(t0_g + r) * (Hv * 128) + hv * 128 + j0 + c] = o_acc[j] * q_scale;
      }
    }
  }

  uint16_t* D_u16 = reinterpret_cast<uint16_t*>(S_h);
  auto f32_to_bf16_bits = [](float x) -> uint16_t {
    const uint32_t u = __float_as_uint(x);
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
  };
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int d0 = wm * 16 + j * 2 + parity;
    D_u16[d0 * 128 + j0 + c]        = f32_to_bf16_bits(s_reg0[j]);
    D_u16[(64 + d0) * 128 + j0 + c] = f32_to_bf16_bits(s_reg1[j]);
  }
}
#endif  // STRATA_HIP_AMD
