// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/common/ggml_quant_kernels.cuh.
#pragma once

#ifdef STRATA_GPU
namespace strata {

// V12.5 Native INT8 Tensor Core (m16n8k32.s8) Q8_P HC_DOWN + Direct-FP32 HC_INJECT + SiLU (ZERO int8->fp16 dequant!)
template <int NT>
__global__ __launch_bounds__(256, 3)
void k_hc_down_inject_silu_q8p_s8_mma_r16_t(
    const uint8_t* __restrict__ w_down_ptr, int32_t down_rows, int32_t down_rb,
    const uint8_t* __restrict__ w_inj_ptr,  int32_t inj_qtype, int32_t inj_rows, int32_t inj_rb,
    int32_t cols, const float* __restrict__ x_f32, int32_t M,
    float* __restrict__ y_lo, float* __restrict__ y_inj, float inv_hc,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl) {
  constexpr int M_TILE = NT * 8;
  const int n_down_blocks = (down_rows + 15) >> 4;
  const bool is_inj = (static_cast<int>(blockIdx.x) == n_down_blocks);
  if (is_inj && (!w_inj_ptr || inj_rows <= 0)) return;
  const int m0 = static_cast<int>(blockIdx.y) * M_TILE;
  if (m0 >= M) return;
  const int rem = min(M_TILE, M - m0);

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;   // 0..7
  const int lane = tid & 31;

  if (is_inj) {
    for (int r = 0; r < inj_rows; ++r) {
      const uint8_t* rp = w_inj_ptr + static_cast<size_t>(r) * inj_rb;
      for (int ti = wid; ti < rem; ti += 8) {
        const float* xm = x_f32 + static_cast<size_t>(m0 + ti) * cols;
        float sum = 0.0f;
        if (inj_qtype == GGML_BF16) {
          for (int j4 = lane; j4 < (cols >> 2); j4 += 32) {
            const uint2 bu = __ldg(reinterpret_cast<const uint2*>(rp) + j4);
            const float4 xv = __ldg(reinterpret_cast<const float4*>(xm) + j4);
            const float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bu.x));
            const float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bu.y));
            sum = fmaf(w01.x, xv.x, fmaf(w01.y, xv.y, fmaf(w23.x, xv.z, fmaf(w23.y, xv.w, sum))));
          }
        } else {
          for (int j4 = lane; j4 < (cols >> 2); j4 += 32) {
            const float4 wv = __ldg(reinterpret_cast<const float4*>(rp) + j4);
            const float4 xv = __ldg(reinterpret_cast<const float4*>(xm) + j4);
            sum = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, sum))));
          }
        }
        sum = warp_reduce_sum(sum);
        if (lane == 0) y_inj[static_cast<size_t>(m0 + ti) * inj_rows + r] = sum * inv_hc;
      }
    }
    return;
  }

  alignas(16) __shared__ uint8_t  s_aq[2][16][256];   //  8,192 B (2-stage cp.async.cg.L2::256B!)
  alignas(16) __shared__ uint16_t s_as[16][16];       //    512 B (32B exact sector burst every K=512!)
  alignas(16) __shared__ union {
    struct {
      int8_t bq[M_TILE][272];                         // max 32 * 272 = 8,704 B (0 bank conflicts!)
      float  bs[M_TILE][8];                           // max 32 * 32  = 1,024 B
    } act;
    float s_red[8][16][M_TILE];                       // max 16,384 B
  } smem;

  const int grp    = lane >> 2;  // 0..7
  const int t4     = lane & 3;   // 0..3
  const int nb32   = cols >> 5;
  const int sc_off = q8p_scale_off(cols);
  const int r_base = static_cast<int>(blockIdx.x) * 16;
  const int r0     = r_base + grp;
  const int r8     = r0 + 8;
  const bool v0    = (r0 < down_rows);
  const bool v8    = (r8 < down_rows);

  const int l_row  = tid >> 4;  // 0..15
  const int l_col  = tid & 15;  // 0..15
  const int sc_row = tid >> 1;  // 0..127 (first 16 rows)
  const int sc_col = tid & 1;   // 0..1
  const uint8_t* dn_load_rp = w_down_ptr + static_cast<size_t>(min(r_base + l_row, down_rows - 1)) * down_rb;
  const uint8_t* dn_sc_rp   = (sc_row < 16) ? (w_down_ptr + static_cast<size_t>(min(r_base + sc_row, down_rows - 1)) * down_rb + sc_off) : nullptr;

  auto prefetch_aq = [&](int stage, int k0) {
    const int n_blk = min(8, nb32 - k0);
    if (l_col < (n_blk << 1)) {
      cp_async_cg_16_l2(&s_aq[stage][l_row][(l_col ^ (l_row & 7)) << 4], dn_load_rp + (k0 << 5) + (l_col << 4));
    }
    cp_async_commit();
  };

  float acc[NT * 4];
  #pragma unroll
  for (int i = 0; i < NT * 4; ++i) acc[i] = 0.0f;

  if (nb32 > 0) prefetch_aq(0, 0);

  for (int k0 = 0; k0 < nb32; k0 += 8) {
    const int stage = (k0 >> 3) & 1;
    const int next  = stage ^ 1;
    const int n_blk = min(8, nb32 - k0);
    if ((k0 & 15) == 0 && sc_row < 16) {
      const int n_sc_u4 = (min(16, nb32 - k0) + 7) >> 3;
      if (sc_col < n_sc_u4) {
        reinterpret_cast<uint4*>(s_as[sc_row])[sc_col ^ ((sc_row >> 2) & 1)] =
            ldg_cs_u4(reinterpret_cast<const uint4*>(dn_sc_rp + (k0 << 1)) + sc_col);
      }
    }
    // 1 warp per 32-elem block: coalesced 128B FP32 load + online symmetric INT8 quantization!
    #pragma unroll 1
    for (int tb = wid; tb < M_TILE * 8; tb += 8) {
      const int ti = tb >> 3;
      const int b  = tb & 7;
      float v = 0.0f;
      if (ti < rem && b < n_blk) {
        v = __ldg(x_f32 + static_cast<size_t>(m0 + ti) * cols + ((k0 + b) << 5) + lane);
      }
      float amax = fabsf(v);
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
      const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
      smem.act.bq[ti][(b << 5) + lane] = static_cast<int8_t>(__float2int_rn(v * inv));
      if (lane == 0) smem.act.bs[ti][b] = amax * (1.0f / 127.0f);
    }
    if (k0 + 8 < nb32) { prefetch_aq(next, k0 + 8); cp_async_wait<1>(); }
    else               { cp_async_wait<0>(); }
    __syncthreads();

    const int b_idx = k0 + wid;
    if (b_idx < nb32) {
      const int sc_u4 = (k0 >> 3) & 1;
      const int sc_idx = ((sc_u4 ^ ((grp >> 2) & 1)) << 3) + wid;
      const float sa0 = v0 ? __half2float(*reinterpret_cast<const __half*>(&s_as[grp][sc_idx]))     : 0.0f;
      const float sa8 = v8 ? __half2float(*reinterpret_cast<const __half*>(&s_as[grp + 8][sc_idx])) : 0.0f;
      const int sw_lo = (((wid << 1)     ^ grp) << 4) + (t4 << 2);
      const int sw_hi = ((((wid << 1)|1) ^ grp) << 4) + (t4 << 2);
      const uint32_t a0 = v0 ? *reinterpret_cast<const uint32_t*>(&s_aq[stage][grp][sw_lo])     : 0u;
      const uint32_t a1 = v8 ? *reinterpret_cast<const uint32_t*>(&s_aq[stage][grp + 8][sw_lo]) : 0u;
      const uint32_t a2 = v0 ? *reinterpret_cast<const uint32_t*>(&s_aq[stage][grp][sw_hi])     : 0u;
      const uint32_t a3 = v8 ? *reinterpret_cast<const uint32_t*>(&s_aq[stage][grp + 8][sw_hi]) : 0u;
      const int sb_off = (wid << 5) + (t4 << 2);
      #pragma unroll
      for (int t = 0; t < NT; ++t) {
        const int tok_b = (t << 3) + grp;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem.act.bq[tok_b][sb_off]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem.act.bq[tok_b][sb_off + 16]);
        int32_t id0 = 0, id1 = 0, id2 = 0, id3 = 0;
        mma_m16n8k32_s8(id0, id1, id2, id3, a0, a1, a2, a3, b0, b1);
        const int tok0 = (t << 3) + (t4 << 1);
        const int tok1 = tok0 + 1;
        const float sb0 = smem.act.bs[tok0][wid];
        const float sb1 = smem.act.bs[tok1][wid];
        acc[4 * t + 0] = fmaf(static_cast<float>(id0), sa0 * sb0, acc[4 * t + 0]);
        acc[4 * t + 1] = fmaf(static_cast<float>(id1), sa0 * sb1, acc[4 * t + 1]);
        acc[4 * t + 2] = fmaf(static_cast<float>(id2), sa8 * sb0, acc[4 * t + 2]);
        acc[4 * t + 3] = fmaf(static_cast<float>(id3), sa8 * sb1, acc[4 * t + 3]);
      }
    }
    if (k0 + 8 < nb32) __syncthreads();
  }

  __syncthreads();
  #pragma unroll
  for (int t = 0; t < NT; ++t) {
    const int tok0 = (t << 3) + (t4 << 1);
    const int tok1 = tok0 + 1;
    smem.s_red[wid][grp][tok0]     = acc[4 * t + 0];
    smem.s_red[wid][grp][tok1]     = acc[4 * t + 1];
    smem.s_red[wid][grp + 8][tok0] = acc[4 * t + 2];
    smem.s_red[wid][grp + 8][tok1] = acc[4 * t + 3];
  }
  __syncthreads();

  float ex = 0.0f, tl = 0.0f;
  const int tot_out = 16 * M_TILE;
  for (int idx = tid; idx < tot_out; idx += 256) {
    const int r_loc = idx / M_TILE;
    const int tok   = idx - r_loc * M_TILE;
    const int gr    = r_base + r_loc;
    if (gr < down_rows && tok < rem) {
      float sum = smem.s_red[0][r_loc][tok] + smem.s_red[1][r_loc][tok] +
                  smem.s_red[2][r_loc][tok] + smem.s_red[3][r_loc][tok] +
                  smem.s_red[4][r_loc][tok] + smem.s_red[5][r_loc][tok] +
                  smem.s_red[6][r_loc][tok] + smem.s_red[7][r_loc][tok];
      y_lo[static_cast<size_t>(m0 + tok) * down_rows + gr] = eval_silu(is_neutr, tbl, sum * inv_hc, &ex, &tl);
    }
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_HC_SILU);
}

// V12.5 Native INT8 Tensor Core (m16n8k32.s8) Q8_P HC_UP + Sigmoid + xn*sig + 4-Stream Collapse (ZERO int8->fp16 dequant!)
template <int NT>
__global__ __launch_bounds__(256, (NT <= 4) ? 2 : 1)
void k_hc_up_gate_collapse_q8p_s8_mma_t(
    const uint8_t* __restrict__ w_up_ptr, int32_t row_bytes, int32_t cols,
    const float* __restrict__ hc_lo_f32, const float* __restrict__ xn_f32,
    float* __restrict__ mixed, int32_t hidden, int32_t hc, int32_t M,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl) {
  constexpr int M_TILE = NT * 8;
  const int i0 = static_cast<int>(blockIdx.x) * 32;
  const int m0 = static_cast<int>(blockIdx.y) * M_TILE;
  if (i0 >= hidden || m0 >= M) return;
  const int rem = min(M_TILE, M - m0);

  extern __shared__ uint8_t s_hc_dyn[];
  uint8_t (*s_aq)[128][128] = reinterpret_cast<uint8_t (*)[128][128]>(s_hc_dyn);
  float (*s_red)[M_TILE][33] = reinterpret_cast<float (*)[M_TILE][33]>(s_hc_dyn);
  alignas(16) __shared__ uint16_t s_as[128][16];    //  4,096 B
  alignas(16) __shared__ int8_t   s_bq[M_TILE][144];//  max 4,608 B (36 words -> 0 bank conflicts!)
  alignas(16) __shared__ float    s_bs[M_TILE][4];  //  max   512 B

  const int tid    = threadIdx.x;
  const int wid    = tid >> 5;
  const int lane   = tid & 31;
  const int grp    = lane >> 2;
  const int t4     = lane & 3;
  const int s_id   = wid >> 1;
  const int d_tile = wid & 1;
  const int d0     = (d_tile << 4) + grp;
  const int d8     = d0 + 8;
  const int ra0    = wid * 16 + grp;
  const int ra8    = ra0 + 8;

  const int nb32   = cols >> 5;
  const int sc_off = q8p_scale_off(cols);
  const int l_row  = tid >> 3;
  const int l_col  = tid & 7;
  const int sc_row = tid >> 1;
  const int sc_col = tid & 1;

  const int sc_s  = sc_row >> 5;
  const int sc_d  = sc_row & 31;
  const int sc_gr = (sc_s < hc) ? (sc_s * hidden + min(i0 + sc_d, hidden - 1)) : 0;
  const uint8_t* sc_rp = w_up_ptr + static_cast<size_t>(sc_gr) * row_bytes + sc_off;

  auto prefetch_aq = [&](int stage, int k0) {
    const int n_blk = min(4, nb32 - k0);
    if (l_col < (n_blk << 1)) {
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        const int r_loc = (p << 5) + l_row;
        const int gr = (p < hc) ? (p * hidden + min(i0 + l_row, hidden - 1)) : 0;
        const uint8_t* rp = w_up_ptr + static_cast<size_t>(gr) * row_bytes;
        cp_async_cg_16_l2(&s_aq[stage][r_loc][(l_col ^ (r_loc & 7)) << 4], rp + (k0 << 5) + (l_col << 4));
      }
    }
    cp_async_commit();
  };

  float acc[NT * 4];
  #pragma unroll
  for (int i = 0; i < NT * 4; ++i) acc[i] = 0.0f;

  const bool vs = (s_id < hc);
  const bool v0 = vs && (i0 + d0 < hidden);
  const bool v8 = vs && (i0 + d8 < hidden);

  if (nb32 > 0) prefetch_aq(0, 0);

  for (int k0 = 0; k0 < nb32; k0 += 4) {
    const int stage = (k0 >> 2) & 1;
    const int next  = stage ^ 1;
    const int n_blk = min(4, nb32 - k0);
    if ((k0 & 15) == 0) {
      const int n_sc_u4 = (min(16, nb32 - k0) + 7) >> 3;
      if (sc_col < n_sc_u4) {
        reinterpret_cast<uint4*>(s_as[sc_row])[sc_col ^ ((sc_row >> 2) & 1)] =
            ldg_cs_u4(reinterpret_cast<const uint4*>(sc_rp + (k0 << 1)) + sc_col);
      }
    }
    for (int tb = wid; tb < M_TILE * 4; tb += 8) {
      const int ti = tb >> 2;
      const int b  = tb & 3;
      float v = 0.0f;
      if (ti < rem && b < n_blk) {
        v = __ldg(hc_lo_f32 + static_cast<size_t>(m0 + ti) * cols + ((k0 + b) << 5) + lane);
      }
      float amax = fabsf(v);
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
      const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
      s_bq[ti][(b << 5) + lane] = static_cast<int8_t>(__float2int_rn(v * inv));
      if (lane == 0) s_bs[ti][b] = amax * (1.0f / 127.0f);
    }
    if (k0 + 4 < nb32) { prefetch_aq(next, k0 + 4); cp_async_wait<1>(); }
    else               { cp_async_wait<0>(); }
    __syncthreads();

    if (vs) {
      for (int b = 0; b < n_blk; ++b) {
        const int blk16 = (k0 & 15) + b;
        const int sc_idx = (((blk16 >> 3) ^ ((grp >> 2) & 1)) << 3) + (blk16 & 7);
        const float sa0 = v0 ? __half2float(*reinterpret_cast<const __half*>(&s_as[ra0][sc_idx])) : 0.0f;
        const float sa8 = v8 ? __half2float(*reinterpret_cast<const __half*>(&s_as[ra8][sc_idx])) : 0.0f;
        const int sw_lo = (((b << 1)     ^ grp) << 4) + (t4 << 2);
        const int sw_hi = ((((b << 1)|1) ^ grp) << 4) + (t4 << 2);
        const uint32_t a0 = v0 ? *reinterpret_cast<const uint32_t*>(&s_aq[stage][ra0][sw_lo]) : 0u;
        const uint32_t a1 = v8 ? *reinterpret_cast<const uint32_t*>(&s_aq[stage][ra8][sw_lo]) : 0u;
        const uint32_t a2 = v0 ? *reinterpret_cast<const uint32_t*>(&s_aq[stage][ra0][sw_hi]) : 0u;
        const uint32_t a3 = v8 ? *reinterpret_cast<const uint32_t*>(&s_aq[stage][ra8][sw_hi]) : 0u;
        const int sb_off = (b << 5) + (t4 << 2);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
          const int tok_b = (t << 3) + grp;
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_bq[tok_b][sb_off]);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_bq[tok_b][sb_off + 16]);
          int32_t id0 = 0, id1 = 0, id2 = 0, id3 = 0;
          mma_m16n8k32_s8(id0, id1, id2, id3, a0, a1, a2, a3, b0, b1);
          const int tok0 = (t << 3) + (t4 << 1);
          const int tok1 = tok0 + 1;
          const float sb0 = s_bs[tok0][b];
          const float sb1 = s_bs[tok1][b];
          acc[4 * t + 0] = fmaf(static_cast<float>(id0), sa0 * sb0, acc[4 * t + 0]);
          acc[4 * t + 1] = fmaf(static_cast<float>(id1), sa0 * sb1, acc[4 * t + 1]);
          acc[4 * t + 2] = fmaf(static_cast<float>(id2), sa8 * sb0, acc[4 * t + 2]);
          acc[4 * t + 3] = fmaf(static_cast<float>(id3), sa8 * sb1, acc[4 * t + 3]);
        }
      }
    }
    if (k0 + 4 < nb32) __syncthreads();
  }

  __syncthreads();
  float ex = 0.0f, tl = 0.0f;
  const size_t hc_dim = static_cast<size_t>(hc) * hidden;
  if (vs) {
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int tok0 = (t << 3) + (t4 << 1);
      const int tok1 = tok0 + 1;
      if (v0) {
        if (tok0 < rem) s_red[s_id][tok0][d0] = eval_sigmoid(is_neutr, tbl, acc[4 * t + 0], &ex, &tl);
        if (tok1 < rem) s_red[s_id][tok1][d0] = eval_sigmoid(is_neutr, tbl, acc[4 * t + 1], &ex, &tl);
      }
      if (v8) {
        if (tok0 < rem) s_red[s_id][tok0][d8] = eval_sigmoid(is_neutr, tbl, acc[4 * t + 2], &ex, &tl);
        if (tok1 < rem) s_red[s_id][tok1][d8] = eval_sigmoid(is_neutr, tbl, acc[4 * t + 3], &ex, &tl);
      }
    }
  }
  __syncthreads();

  const float inv_hc = 1.0f / static_cast<float>(hc);
  const int tot_out = M_TILE * 32;
  for (int idx = tid; idx < tot_out; idx += 256) {
    const int tok   = idx >> 5;
    const int d_loc = idx & 31;
    if (tok < rem && i0 + d_loc < hidden) {
      const float* xn_tok = xn_f32 + static_cast<size_t>(m0 + tok) * hc_dim + i0 + d_loc;
      float sum = __ldg(xn_tok) * s_red[0][tok][d_loc];
      if (hc > 1) sum = fmaf(__ldg(xn_tok + hidden),     s_red[1][tok][d_loc], sum);
      if (hc > 2) sum = fmaf(__ldg(xn_tok + 2 * hidden), s_red[2][tok][d_loc], sum);
      if (hc > 3) sum = fmaf(__ldg(xn_tok + 3 * hidden), s_red[3][tok][d_loc], sum);
      mixed[static_cast<size_t>(m0 + tok) * hidden + i0 + d_loc] = sum * inv_hc;
    }
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_HC_SIG_GATE);
}

// V12.5b Fused SiLU + Per-32-Block Symmetric INT8 Quantization for HC_LO [M, hc_lr] (feeds zero-d_gate_h HC_UP prefill!)
__global__ __launch_bounds__(256)
void k_silu_quant_q8_hc_lo(
    const float* __restrict__ hc_lo_f32,
    int8_t* __restrict__ lo_q,
    float* __restrict__ lo_s,
    int32_t cols, int32_t M,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl, int32_t ch) {
  const int nb32 = cols >> 5;
  const int wb = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  float ex = 0.0f, tl = 0.0f;
  if (wb < M * nb32) {
    const int m = wb / nb32;
    const int b = wb - m * nb32;
    const size_t off = static_cast<size_t>(m) * cols + (b << 5) + lane;
    const float v = eval_silu(is_neutr, tbl, __ldg(hc_lo_f32 + off), &ex, &tl);
    float amax = fabsf(v);
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, s));
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    lo_q[off] = static_cast<int8_t>(__float2int_rn(v * inv));
    if (lane == 0) lo_s[static_cast<size_t>(m) * nb32 + b] = amax * (1.0f / 127.0f);
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, ch);
}

// Wave V13.6b 3-CTA/SM M-Tile-Persistent Native FP8-F32acc (m16n8k32.e4m3.f32) HC_UP + Branchless ILP-4 Compact Sigmoid + Direct NVFP4!
// Full FP8 range (448.0) + FP32 accumulation (0 KL loss!) at 64 regs, 30.7 KB SMEM, 0/0 spills -> 3 CTAs/SM with Carveout=100!
template <int MIXED_MODE, bool DO_SG = false, bool OUT_E4M3 = false, bool OUT_BOTH = false>
__global__ __launch_bounds__(256, 3)
void k_hc_up_gate_collapse_fp8_prefill(
    const uint8_t* __restrict__ w_up_f8,   // [hc*H, cols] FP8 E4M3 (full range 448.0)
    const float* __restrict__ w_up_sc,     // [hc*H] per-row scale
    int32_t cols,
    const uint8_t* __restrict__ lo_f8,     // [M, cols] FP8 E4M3 (full range 448.0)
    const float* __restrict__ lo_sc,       // [M] per-token scale
    const uint8_t* __restrict__ xn_f8,     // [M, 4, H] FP8 E4M3 (fixed scale kHcXnFp8Scale=2.0f!)
    float* __restrict__ mixed_f32, __nv_bfloat16* __restrict__ mixed_bf16,
    NVFP4Mat nv_out, int32_t hidden, int32_t M, float direct_nv_s2,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    const float* __restrict__ shexp_gate_w = nullptr, float* __restrict__ shexp_gate_out = nullptr,
    uint8_t* __restrict__ out_e4m3_q = nullptr, float* __restrict__ out_e4m3_s = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  const int i0 = static_cast<int>(blockIdx.y) * 64;
  if (i0 >= hidden) return;
  const int n_mt = (M + 63) >> 6;

  alignas(16) __shared__ float s_wsc[64];
  alignas(16) __shared__ float s_lsc[64];
  alignas(16) __shared__ FastOrBlSmemSplineBuf s_sig;
  alignas(16) __shared__ union {
    struct {
      uint8_t aq[2][64][64];  // 8,192 B
      uint8_t bq[2][64][64];  // 8,192 B
    } m;
    __half g[64][68];         // 8,704 B (+4 half pad kills 4-way SMEM bank conflicts!)
  } smem;

  const int tid    = threadIdx.x;
  const int wid    = tid >> 5;
  const int lane   = tid & 31;
  const int grp    = lane >> 2;
  const int t4     = lane & 3;
  const int wm     = wid >> 1;
  const int wn     = wid & 1;
  const int ra0    = wm * 16 + grp;
  const int ra8    = ra0 + 8;
  const int tok_w0 = wn * 32;

  const int nb32   = cols >> 5;
  const int l_row  = tid >> 2;
  const int l_col  = tid & 3;
  const int t_sub  = tid >> 4;
  const int d4     = tid & 15;
  const int h4     = hidden >> 2;
  const int i4_b   = i0 >> 2;
  const float inv_s2 = 1.0f / direct_nv_s2;

  // ldmatrix.x4 lane-invariant row/col offsets for m16n8k32 FP8
  const int a_ld_r = wm * 16 + (lane & 15);
  const int a_ld_c = lane >> 4;
  const int b_ld_r_off = ((lane >> 4) << 3) + (lane & 7);
  const int b_ld_c_off = (lane >> 3) & 1;

  const FastSmemSplineRegs sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);
  if (is_neutr) load_fast_or_bl_smem_spline(sig_r, &s_sig, tbl, tid, 256);

  float ex = 0.0f, tl = 0.0f;

  for (int m_tile = static_cast<int>(blockIdx.x); m_tile < n_mt; m_tile += static_cast<int>(gridDim.x)) {
    const int m0  = m_tile * 64;
    const int rem = min(64, M - m0);
    if (tid < 64) s_lsc[tid] = __ldg(lo_sc + m0 + ((tid < rem) ? tid : 0));

    float mx0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float mx1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float mx2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float mx3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int s = 0; s < 4; ++s) {
      const int row_base = s * hidden + i0;
      if (tid < 64) s_wsc[tid] = __ldg(w_up_sc + row_base + tid);
      auto prefetch_ab = [&](int stage, int k0) {
        const int n_blk = min(2, nb32 - k0);
        if (l_col < (n_blk << 1)) {
          cp_async_cg_16(&smem.m.aq[stage][l_row][(l_col ^ (l_row & 3)) << 4],
                         w_up_f8 + static_cast<size_t>(row_base + l_row) * cols + (k0 << 5) + (l_col << 4));
          const size_t tm = static_cast<size_t>(m0 + ((l_row < rem) ? l_row : 0));
          cp_async_cg_16(&smem.m.bq[stage][l_row][(l_col ^ (l_row & 3)) << 4],
                         lo_f8 + tm * cols + (k0 << 5) + (l_col << 4));
        }
        cp_async_commit();
      };
      float acc[16];
      #pragma unroll
      for (int i = 0; i < 16; ++i) acc[i] = 0.0f;

      prefetch_ab(0, 0);
      for (int k0 = 0; k0 < nb32; k0 += 2) {
        const int stage = (k0 >> 1) & 1;
        const int next  = stage ^ 1;
        const int n_blk = min(2, nb32 - k0);
        cp_async_wait<0>();
        __syncthreads();
        if (k0 + 2 < nb32) prefetch_ab(next, k0 + 2);

        #pragma unroll
        for (int b = 0; b < n_blk; ++b) {
          const int c0 = b << 1;
          uint32_t a0, a1, a2, a3;
          ggml_ldmatrix_x4(a0, a1, a2, a3, &smem.m.aq[stage][a_ld_r][((c0 + a_ld_c) ^ (a_ld_r & 3)) << 4]);
          #pragma unroll
          for (int bg = 0; bg < 2; ++bg) {
            const int br = tok_w0 + (bg << 4) + b_ld_r_off;
            uint32_t b00, b01, b10, b11;
            ggml_ldmatrix_x4(b00, b01, b10, b11, &smem.m.bq[stage][br][((c0 + b_ld_c_off) ^ (br & 3)) << 4]);
            const int t0 = bg << 1;
            ggml_mma_m16n8k32_e4m3_f32(acc[4 * t0 + 0], acc[4 * t0 + 1], acc[4 * t0 + 2], acc[4 * t0 + 3],
                                       a0, a1, a2, a3, b00, b01);
            ggml_mma_m16n8k32_e4m3_f32(acc[4 * (t0 + 1) + 0], acc[4 * (t0 + 1) + 1],
                                       acc[4 * (t0 + 1) + 2], acc[4 * (t0 + 1) + 3],
                                       a0, a1, a2, a3, b10, b11);
          }
        }
        __syncthreads();
      }
      const float ws0 = s_wsc[ra0], ws8 = s_wsc[ra8];
      #pragma unroll
      for (int t = 0; t < 4; ++t) {
        const int tok0 = tok_w0 + (t << 3) + (t4 << 1);
        const float ls0 = s_lsc[tok0], ls1 = s_lsc[tok0 + 1];
        smem.g[tok0][ra0]     = __float2half_rn(fminf(fmaxf(acc[4 * t + 0] * (ws0 * ls0), -65000.0f), 65000.0f));
        smem.g[tok0 + 1][ra0] = __float2half_rn(fminf(fmaxf(acc[4 * t + 1] * (ws0 * ls1), -65000.0f), 65000.0f));
        smem.g[tok0][ra8]     = __float2half_rn(fminf(fmaxf(acc[4 * t + 2] * (ws8 * ls0), -65000.0f), 65000.0f));
        smem.g[tok0 + 1][ra8] = __float2half_rn(fminf(fmaxf(acc[4 * t + 3] * (ws8 * ls1), -65000.0f), 65000.0f));
      }
      __syncthreads();

      const int d_off = d4 << 2;
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        const int t_loc = (p << 4) + t_sub;
        if (t_loc < rem) {
          const uint32_t xu = __ldg(reinterpret_cast<const uint32_t*>(xn_f8) + (static_cast<size_t>(m0 + t_loc) * 4 + s) * h4 + i4_b + d4);
          const float2 x01 = ggml_e4m3x2_to_f32x2(static_cast<uint16_t>(xu & 0xFFFFu), kHcXnFp8Scale);
          const float2 x23 = ggml_e4m3x2_to_f32x2(static_cast<uint16_t>(xu >> 16),     kHcXnFp8Scale);
          const uint2 gu = *reinterpret_cast<const uint2*>(&smem.g[t_loc][d_off]);
          const float2 g01 = __half22float2(*reinterpret_cast<const __half2*>(&gu.x));
          const float2 g23 = __half22float2(*reinterpret_cast<const __half2*>(&gu.y));
          float gv[4] = {g01.x, g01.y, g23.x, g23.y};
          eval4_sigmoid_bl_smem(is_neutr, gv, sig_r, &s_sig, tbl, &ex, &tl);
          mx0[p] = fmaf(x01.x, gv[0], mx0[p]);
          mx1[p] = fmaf(x01.y, gv[1], mx1[p]);
          mx2[p] = fmaf(x23.x, gv[2], mx2[p]);
          mx3[p] = fmaf(x23.y, gv[3], mx3[p]);
        }
      }
      __syncthreads();
    }

    // Load sg_w after MMA loop -> keeps DO_SG=true at <=80 regs (3 CTAs/SM instead of 2!)
    const float4 sg_w = DO_SG ? __ldg(reinterpret_cast<const float4*>(shexp_gate_w) + i4_b + d4)
                              : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int t_loc = (p << 4) + t_sub;
      const float a0 = mx0[p] * 0.25f, a1 = mx1[p] * 0.25f, a2 = mx2[p] * 0.25f, a3 = mx3[p] * 0.25f;
      if (t_loc < rem) {
        if constexpr (MIXED_MODE == 1) {
          reinterpret_cast<float4*>(mixed_f32)[static_cast<size_t>(m0 + t_loc) * h4 + i4_b + d4] = make_float4(a0, a1, a2, a3);
        } else if constexpr (MIXED_MODE == 2) {
          const __nv_bfloat162 b01 = __floats2bfloat162_rn(a0, a1);
          const __nv_bfloat162 b23 = __floats2bfloat162_rn(a2, a3);
          reinterpret_cast<uint2*>(mixed_bf16)[static_cast<size_t>(m0 + t_loc) * h4 + i4_b + d4] =
              make_uint2(*reinterpret_cast<const uint32_t*>(&b01), *reinterpret_cast<const uint32_t*>(&b23));
        }
      }
      if constexpr (OUT_E4M3) {
        float bmax = fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3)));
        bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 4));
        bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 2));
        bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 1));
        if constexpr (DO_SG) {
          float sg = fmaf(sg_w.x, a0, fmaf(sg_w.y, a1, fmaf(sg_w.z, a2, sg_w.w * a3)));
          sg += __shfl_xor_sync(0xFFFFFFFFu, sg, 8);
          sg += __shfl_xor_sync(0xFFFFFFFFu, sg, 4);
          sg += __shfl_xor_sync(0xFFFFFFFFu, sg, 2);
          sg += __shfl_xor_sync(0xFFFFFFFFu, sg, 1);
          if (t_loc < rem && d4 == 0) atomicAdd(&shexp_gate_out[m0 + t_loc], sg);
        }
        if (t_loc < rem) {
          const size_t m_idx = static_cast<size_t>(m0 + t_loc);
          const bool nz = (bmax > 1e-30f);
          const float inv_e = nz ? (448.0f / bmax) : 0.0f;
          const uint16_t e01 = ggml_f32x2_to_e4m3x2(a0 * inv_e, a1 * inv_e);
          const uint16_t e23 = ggml_f32x2_to_e4m3x2(a2 * inv_e, a3 * inv_e);
          reinterpret_cast<uint32_t*>(out_e4m3_q + m_idx * hidden)[i4_b + d4] =
              static_cast<uint32_t>(e01) | (static_cast<uint32_t>(e23) << 16);
          if ((d4 & 7) == 0) {
            out_e4m3_s[m_idx * (hidden >> 5) + (i0 >> 5) + (d4 >> 3)] = nz ? (bmax * (1.0f / 448.0f)) : 0.0f;
          }
        }
      } else {
        float bmax = fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3)));
        bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 1));
        bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 2));
        const uint8_t sc8 = float_to_fp8_e4m3_dev(bmax * (1.0f / 6.0f) * inv_s2);
        const float sc_q = fp8_e4m3_to_fp32(sc8);
        const float ib = (sc_q > 0.0f) ? (inv_s2 / sc_q) : 0.0f;
        const uint32_t q_w0 =
            static_cast<uint32_t>(float2_to_fp4x2_dev(a0 * ib, a1 * ib)) |
            (static_cast<uint32_t>(float2_to_fp4x2_dev(a2 * ib, a3 * ib)) << 8);
        const uint32_t q_w1 = __shfl_down_sync(0xFFFFFFFFu, q_w0, 1);
        const uint32_t q_w2 = __shfl_down_sync(0xFFFFFFFFu, q_w0, 2);
        const uint32_t q_w3 = __shfl_down_sync(0xFFFFFFFFu, q_w0, 3);
        if constexpr (DO_SG) {
          float sg = fmaf(sg_w.x, a0, fmaf(sg_w.y, a1, fmaf(sg_w.z, a2, sg_w.w * a3)));
          sg += __shfl_xor_sync(0xFFFFFFFFu, sg, 8);
          sg += __shfl_xor_sync(0xFFFFFFFFu, sg, 4);
          sg += __shfl_xor_sync(0xFFFFFFFFu, sg, 2);
          sg += __shfl_xor_sync(0xFFFFFFFFu, sg, 1);
          if (t_loc < rem && d4 == 0) atomicAdd(&shexp_gate_out[m0 + t_loc], sg);
        }
        if (t_loc < rem && (d4 & 3) == 0) {
          const size_t m_idx = static_cast<size_t>(m0 + t_loc);
          const int blk16 = (i0 >> 4) + (d4 >> 2);
          const uint32_t lo = q_w0 | (q_w1 << 16);
          const uint32_t hi = q_w2 | (q_w3 << 16);
          reinterpret_cast<uint64_t*>(nv_out.q + m_idx * (hidden >> 1))[blk16] =
              static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
          nv_out.sc[m_idx * (hidden >> 4) + blk16] = sc8;
          if (i0 == 0 && d4 == 0) nv_out.s2[m_idx] = direct_nv_s2;
        }
        if constexpr (OUT_BOTH) {
          const float bmax32 = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 4));
          if (t_loc < rem) {
            const size_t m_idx = static_cast<size_t>(m0 + t_loc);
            const bool nz = (bmax32 > 1e-30f);
            const float inv_e = nz ? (448.0f / bmax32) : 0.0f;
            const uint16_t e01 = ggml_f32x2_to_e4m3x2(a0 * inv_e, a1 * inv_e);
            const uint16_t e23 = ggml_f32x2_to_e4m3x2(a2 * inv_e, a3 * inv_e);
            reinterpret_cast<uint32_t*>(out_e4m3_q + m_idx * hidden)[i4_b + d4] =
                static_cast<uint32_t>(e01) | (static_cast<uint32_t>(e23) << 16);
            if ((d4 & 7) == 0) {
              out_e4m3_s[m_idx * (hidden >> 5) + (i0 >> 5) + (d4 >> 3)] = nz ? (bmax32 * (1.0f / 448.0f)) : 0.0f;
            }
          }
        }
      }
    }
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_HC_SIG_GATE);
#else
  (void)w_up_f8; (void)w_up_sc; (void)cols; (void)lo_f8; (void)lo_sc; (void)xn_f8;
  (void)mixed_f32; (void)mixed_bf16; (void)nv_out; (void)hidden; (void)M; (void)direct_nv_s2;
  (void)is_neutr; (void)tbl; (void)d_ex; (void)d_tl; (void)shexp_gate_w; (void)shexp_gate_out;
  (void)out_e4m3_q; (void)out_e4m3_s;
#endif
}

// V12.5e 2-CTA/SM M-Tile-Persistent 64-Dim x 64-Token Coalesced Stream-Sequential INT8 TC (m16n8k32.s8) Q8_P HC_UP + 0-ULP SMEM Sigmoid + Collapse + Direct NVFP4 + Fused Shexp Gate!
// Grid: dim3(gx_mt, H>>6) where gx_mt = min((M+63)>>6, 16) -> 16 concurrent CTAs share 82 KB of w_up in L2 synchronously, loading 13.8 KB s_sig ONCE per 4 M-tiles!
// 64 dims = exact 128B L2 cache line on xn_h/mixed_bf16 & exact 32B L2 sector on nv_out.q (ZERO write amplification!)
// Static SMEM = 34,880 B, ~80 regs, 0/0 spills -> 2 CTAs/SM with PreferredSharedMemoryCarveout=100!
template <int MIXED_MODE, bool DO_SG = false>
__global__ __launch_bounds__(256, 2)
void k_hc_up_gate_collapse_q8p_s8_prefill(
    const uint8_t* __restrict__ w_up_ptr, int32_t row_bytes, int32_t cols,
    const int8_t* __restrict__ lo_q, const float* __restrict__ lo_s,
    const __half* __restrict__ xn_h,
    float* __restrict__ mixed_f32, __nv_bfloat16* __restrict__ mixed_bf16,
    NVFP4Mat nv_out, int32_t hidden, int32_t M, float direct_nv_s2,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    const float* __restrict__ shexp_gate_w = nullptr, float* __restrict__ shexp_gate_out = nullptr) {
  const int i0 = static_cast<int>(blockIdx.y) * 64;
  if (i0 >= hidden) return;
  const int n_mt = (M + 63) >> 6;

  alignas(16) __shared__ uint16_t s_as[64][12];      //  1,536 B
  alignas(16) __shared__ float    s_bs[64][12];      //  3,072 B
  alignas(16) __shared__ FastSmemSplineBuf s_sig;    // 13,824 B (0-ULP SMEM spline, loaded once per CTA!)
  alignas(16) __shared__ union {
    struct {
      uint8_t aq[2][64][64];                         //  8,192 B (2-stage cp.async K=64)
      int8_t  bq[2][64][64];                         //  8,192 B (2-stage cp.async K=64)
    } m;                                             // 16,384 B
    __half g[64][64];                                //  8,192 B
  } smem;

  const int tid    = threadIdx.x;
  const int wid    = tid >> 5;   // 0..7
  const int lane   = tid & 31;
  const int grp    = lane >> 2;  // 0..7
  const int t4     = lane & 3;   // 0..3
  const int wm     = wid >> 1;   // 0..3 (16 dims each -> 64 dims!)
  const int wn     = wid & 1;    // 0..1 (32 toks each -> 64 toks!)
  const int ra0    = wm * 16 + grp;
  const int ra8    = ra0 + 8;
  const int tok_w0 = wn * 32;

  const int nb32   = cols >> 5;
  const int sc_off = q8p_scale_off(cols);
  const int l_row  = tid >> 2;   // 0..63
  const int l_col  = tid & 3;    // 0..3 (4 x uint4 = 64B = 2 blocks)

  const int t_sub  = tid >> 4;   // 0..15 (16 toks/pass x 4 passes = 64 toks)
  const int d4     = tid & 15;   // 0..15 (4 dims/thr -> 64 dims = 128B coalesced!)
  const int h4     = hidden >> 2;
  const int i4_b   = i0 >> 2;
  const float inv_s2 = 1.0f / direct_nv_s2;

  const FastSmemSplineRegs sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);
  if (is_neutr) load_fast_smem_spline(sig_r, &s_sig, tbl, tid, 256);

  float ex = 0.0f, tl = 0.0f;

  for (int m_tile = static_cast<int>(blockIdx.x); m_tile < n_mt; m_tile += static_cast<int>(gridDim.x)) {
    const int m0  = m_tile * 64;
    const int rem = min(64, M - m0);

    for (int idx = tid; idx < 64 * nb32; idx += 256) {
      const int ti = idx / nb32;
      const int b  = idx - ti * nb32;
      const size_t tm = static_cast<size_t>(m0 + ((ti < rem) ? ti : 0));
      s_bs[ti][b] = __ldg(lo_s + tm * nb32 + b);
    }

    float mx0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float mx1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float mx2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float mx3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int s = 0; s < 4; ++s) {
      const int row_base = s * hidden + i0;
      for (int idx = tid; idx < 64 * nb32; idx += 256) {
        const int r_l = idx / nb32;
        const int b_l = idx - r_l * nb32;
        s_as[r_l][b_l] = __ldg(reinterpret_cast<const uint16_t*>(
            w_up_ptr + static_cast<size_t>(row_base + r_l) * row_bytes + sc_off) + b_l);
      }
      auto prefetch_ab = [&](int stage, int k0) {
        const int n_blk = min(2, nb32 - k0);
        if (l_col < (n_blk << 1)) {
          const uint8_t* rp = w_up_ptr + static_cast<size_t>(row_base + l_row) * row_bytes;
          cp_async_cg_16(&smem.m.aq[stage][l_row][(l_col ^ (l_row & 3)) << 4], rp + (k0 << 5) + (l_col << 4));
          const size_t tm = static_cast<size_t>(m0 + ((l_row < rem) ? l_row : 0));
          cp_async_cg_16(&smem.m.bq[stage][l_row][(l_col ^ (l_row & 3)) << 4], lo_q + tm * cols + (k0 << 5) + (l_col << 4));
        }
        cp_async_commit();
      };
      float acc[16];
      #pragma unroll
      for (int i = 0; i < 16; ++i) acc[i] = 0.0f;

      prefetch_ab(0, 0);
      for (int k0 = 0; k0 < nb32; k0 += 2) {
        const int stage = (k0 >> 1) & 1;
        const int next  = stage ^ 1;
        const int n_blk = min(2, nb32 - k0);
        cp_async_wait<0>();
        __syncthreads();
        if (k0 + 2 < nb32) prefetch_ab(next, k0 + 2);

        for (int b = 0; b < n_blk; ++b) {
          const int blk = k0 + b;
          const float sa0 = __half2float(*reinterpret_cast<const __half*>(&s_as[ra0][blk]));
          const float sa8 = __half2float(*reinterpret_cast<const __half*>(&s_as[ra8][blk]));
          const int c0_0 = ((b << 1) ^ (ra0 & 3)) << 4;
          const int c1_0 = (((b << 1) | 1) ^ (ra0 & 3)) << 4;
          const int c0_8 = ((b << 1) ^ (ra8 & 3)) << 4;
          const int c1_8 = (((b << 1) | 1) ^ (ra8 & 3)) << 4;
          const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.m.aq[stage][ra0][c0_0 + (t4 << 2)]);
          const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.m.aq[stage][ra8][c0_8 + (t4 << 2)]);
          const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.m.aq[stage][ra0][c1_0 + (t4 << 2)]);
          const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.m.aq[stage][ra8][c1_8 + (t4 << 2)]);
          #pragma unroll
          for (int t = 0; t < 4; ++t) {
            const int tok_b = tok_w0 + (t << 3) + grp;
            const int cb0 = ((b << 1) ^ (tok_b & 3)) << 4;
            const int cb1 = (((b << 1) | 1) ^ (tok_b & 3)) << 4;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem.m.bq[stage][tok_b][cb0 + (t4 << 2)]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem.m.bq[stage][tok_b][cb1 + (t4 << 2)]);
            int32_t id0, id1, id2, id3;
            mma_m16n8k32_s8(id0, id1, id2, id3, a0, a1, a2, a3, b0, b1);
            const int tok0 = tok_w0 + (t << 3) + (t4 << 1);
            const float sb0 = s_bs[tok0][blk];
            const float sb1 = s_bs[tok0 + 1][blk];
            acc[4 * t + 0] = fmaf(static_cast<float>(id0), sa0 * sb0, acc[4 * t + 0]);
            acc[4 * t + 1] = fmaf(static_cast<float>(id1), sa0 * sb1, acc[4 * t + 1]);
            acc[4 * t + 2] = fmaf(static_cast<float>(id2), sa8 * sb0, acc[4 * t + 2]);
            acc[4 * t + 3] = fmaf(static_cast<float>(id3), sa8 * sb1, acc[4 * t + 3]);
          }
        }
        __syncthreads();
      }

      #pragma unroll
      for (int t = 0; t < 4; ++t) {
        const int tok0 = tok_w0 + (t << 3) + (t4 << 1);
        smem.g[tok0][ra0]     = __float2half_rn(fminf(fmaxf(acc[4 * t + 0], -65000.0f), 65000.0f));
        smem.g[tok0 + 1][ra0] = __float2half_rn(fminf(fmaxf(acc[4 * t + 1], -65000.0f), 65000.0f));
        smem.g[tok0][ra8]     = __float2half_rn(fminf(fmaxf(acc[4 * t + 2], -65000.0f), 65000.0f));
        smem.g[tok0 + 1][ra8] = __float2half_rn(fminf(fmaxf(acc[4 * t + 3], -65000.0f), 65000.0f));
      }
      __syncthreads();

      const int d_off = d4 << 2;
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        const int t_loc = (p << 4) + t_sub;
        if (t_loc < rem) {
          const uint2 xu = __ldg(reinterpret_cast<const uint2*>(xn_h) + (static_cast<size_t>(m0 + t_loc) * 4 + s) * h4 + i4_b + d4);
          const float2 x01 = __half22float2(*reinterpret_cast<const __half2*>(&xu.x));
          const float2 x23 = __half22float2(*reinterpret_cast<const __half2*>(&xu.y));
          const uint2 gu = *reinterpret_cast<const uint2*>(&smem.g[t_loc][d_off]);
          const float2 g01 = __half22float2(*reinterpret_cast<const __half2*>(&gu.x));
          const float2 g23 = __half22float2(*reinterpret_cast<const __half2*>(&gu.y));
          mx0[p] = fmaf(x01.x, eval_fast_sigmoid_smem(is_neutr, g01.x, sig_r, &s_sig, tbl, &ex, &tl), mx0[p]);
          mx1[p] = fmaf(x01.y, eval_fast_sigmoid_smem(is_neutr, g01.y, sig_r, &s_sig, tbl, &ex, &tl), mx1[p]);
          mx2[p] = fmaf(x23.x, eval_fast_sigmoid_smem(is_neutr, g23.x, sig_r, &s_sig, tbl, &ex, &tl), mx2[p]);
          mx3[p] = fmaf(x23.y, eval_fast_sigmoid_smem(is_neutr, g23.y, sig_r, &s_sig, tbl, &ex, &tl), mx3[p]);
        }
      }
      __syncthreads();
    }

    // Load sg_w after MMA loop -> keeps DO_SG=true at <=80 regs (3 CTAs/SM instead of 2!)
    const float4 sg_w = DO_SG ? __ldg(reinterpret_cast<const float4*>(shexp_gate_w) + i4_b + d4)
                              : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int t_loc = (p << 4) + t_sub;
      const float a0 = mx0[p] * 0.25f, a1 = mx1[p] * 0.25f, a2 = mx2[p] * 0.25f, a3 = mx3[p] * 0.25f;
      if (t_loc < rem) {
        if constexpr (MIXED_MODE == 1) {
          reinterpret_cast<float4*>(mixed_f32)[static_cast<size_t>(m0 + t_loc) * h4 + i4_b + d4] = make_float4(a0, a1, a2, a3);
        } else if constexpr (MIXED_MODE == 2) {
          const __nv_bfloat162 b01 = __floats2bfloat162_rn(a0, a1);
          const __nv_bfloat162 b23 = __floats2bfloat162_rn(a2, a3);
          reinterpret_cast<uint2*>(mixed_bf16)[static_cast<size_t>(m0 + t_loc) * h4 + i4_b + d4] =
              make_uint2(*reinterpret_cast<const uint32_t*>(&b01), *reinterpret_cast<const uint32_t*>(&b23));
        }
      }
      float bmax = fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3)));
      bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 1));
      bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 2));
      const uint8_t sc8 = float_to_fp8_e4m3_dev(bmax * (1.0f / 6.0f) * inv_s2);
      const float sc_q = fp8_e4m3_to_fp32(sc8);
      const float ib = (sc_q > 0.0f) ? (inv_s2 / sc_q) : 0.0f;
      const uint32_t q_w0 =
          static_cast<uint32_t>(float2_to_fp4x2_dev(a0 * ib, a1 * ib)) |
          (static_cast<uint32_t>(float2_to_fp4x2_dev(a2 * ib, a3 * ib)) << 8);
      const uint32_t q_w1 = __shfl_down_sync(0xFFFFFFFFu, q_w0, 1);
      const uint32_t q_w2 = __shfl_down_sync(0xFFFFFFFFu, q_w0, 2);
      const uint32_t q_w3 = __shfl_down_sync(0xFFFFFFFFu, q_w0, 3);
      if constexpr (DO_SG) {
        float sg = fmaf(sg_w.x, a0, fmaf(sg_w.y, a1, fmaf(sg_w.z, a2, sg_w.w * a3)));
        sg += __shfl_xor_sync(0xFFFFFFFFu, sg, 8);
        sg += __shfl_xor_sync(0xFFFFFFFFu, sg, 4);
        sg += __shfl_xor_sync(0xFFFFFFFFu, sg, 2);
        sg += __shfl_xor_sync(0xFFFFFFFFu, sg, 1);
        if (t_loc < rem && d4 == 0) atomicAdd(&shexp_gate_out[m0 + t_loc], sg);
      }
      if (t_loc < rem && (d4 & 3) == 0) {
        const size_t m_idx = static_cast<size_t>(m0 + t_loc);
        const int blk16 = (i0 >> 4) + (d4 >> 2);
        const uint32_t lo = q_w0 | (q_w1 << 16);
        const uint32_t hi = q_w2 | (q_w3 << 16);
        reinterpret_cast<uint64_t*>(nv_out.q + m_idx * (hidden >> 1))[blk16] =
            static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
        nv_out.sc[m_idx * (hidden >> 4) + blk16] = sc8;
        if (i0 == 0 && d4 == 0) nv_out.s2[m_idx] = direct_nv_s2;
      }
    }
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_HC_SIG_GATE);
}

__global__ __launch_bounds__(256)
void k_sigmoid_inplace_f32(
    float* __restrict__ x, int32_t M,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl, int32_t ch) {
  const int m = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  float ex = 0.0f, tl = 0.0f;
  if (m < M) x[m] = eval_sigmoid(is_neutr, tbl, x[m], &ex, &tl);
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, ch);
}

__device__ __forceinline__ uint32_t i8x2_to_h2_scaled_u32(uint16_t q2, __half2 hs) {
  // Exact 100% bit-identical int8x2 -> half2 via 0x6400 (1024.0) IEEE-FP16 bias: (s^0x80) in [0..255], minus 1152.0 = s!
  const uint32_t lo = (static_cast<uint32_t>(q2 & 0xFFu) ^ 0x80u) | 0x6400u;
  const uint32_t hi = (static_cast<uint32_t>(q2 >> 8)    ^ 0x80u) | 0x6400u;
  const uint32_t raw = lo | (hi << 16);
  const __half2 h = __hsub2(*reinterpret_cast<const __half2*>(&raw), __floats2half2_rn(1152.0f, 1152.0f));
  const __half2 v = __hmul2(h, hs);
  return *reinterpret_cast<const uint32_t*>(&v);
}

// FUSED M=12..47 W8A16 2-Stage cp.async.cg.L2::256B Split-K-in-CTA 16B-Aligned Q8_P HC_DOWN + BF16/F32 HC_INJECT + SiLU!
template <int NT>
__global__ __launch_bounds__(256, 3)
void k_hc_down_inject_silu_q8p_mma_r16_t(
    const uint8_t* __restrict__ w_down_ptr, int32_t down_rows, int32_t down_rb,
    const uint8_t* __restrict__ w_inj_ptr,  int32_t inj_qtype, int32_t inj_rows, int32_t inj_rb,
    int32_t cols, const float* __restrict__ x_f32, int32_t M,
    float* __restrict__ y_lo, float* __restrict__ y_inj, float inv_hc,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl) {
  constexpr int M_TILE = NT * 8;
  const int n_down_blocks = (down_rows + 15) >> 4;
  const bool is_inj = (blockIdx.x == n_down_blocks);
  if (is_inj && (!w_inj_ptr || inj_rows <= 0)) return;
  const int m0 = blockIdx.y * M_TILE;
  if (m0 >= M) return;
  const int rem = min(M_TILE, M - m0);

  alignas(16) __shared__ uint8_t  s_aq[2][16][256];   //  8,192 B (2-stage cp.async.cg.L2::256B!)
  alignas(16) __shared__ uint16_t s_as[16][16];       //    512 B (32B exact sector burst every K=512!)
  alignas(16) __shared__ union {
    __half s_b[M_TILE][264];                          // max 32 * 264 * 2 = 16,896 B (0 bank conflicts!)
    float  s_red[8][16][M_TILE];                      // max 8 * 16 * 32 * 4 = 16,384 B
  } smem;

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;   // 0..7 (8 warps split K=256 into 8 x 32-elem Q8_P blocks!)
  const int lane = tid & 31;
  const int grp  = lane >> 2;  // 0..7
  const int t4   = lane & 3;   // 0..3
  const int b_ti = tid >> 6;   // 0..3
  const int b_tj = tid & 63;   // 0..63 (64 x float4 = 256 floats!)
  const int nb32 = cols >> 5;
  const int sc_off = q8p_scale_off(cols);

  const int r_base = is_inj ? 0 : (blockIdx.x * 16);
  const int max_r  = is_inj ? inj_rows : down_rows;
  const int r0     = r_base + grp;
  const int r8     = r0 + 8;
  const bool v0    = (r0 < max_r);
  const bool v8    = (r8 < max_r);
  const uint8_t* inj_rp0 = (is_inj && v0) ? (w_inj_ptr + static_cast<size_t>(r0) * inj_rb) : nullptr;
  const uint8_t* inj_rp8 = (is_inj && v8) ? (w_inj_ptr + static_cast<size_t>(r8) * inj_rb) : nullptr;

  const int l_row  = tid >> 4;  // 0..15 (16 rows!)
  const int l_col  = tid & 15;  // 0..15 (16 x uint4 = 256B = 2x 128B full L2 cache lines!)
  const int sc_row = tid >> 1;  // 0..127 (first 16 rows load 32B scale burst!)
  const int sc_col = tid & 1;   // 0..1
  const uint8_t* dn_load_rp = (!is_inj) ? (w_down_ptr + static_cast<size_t>(min(r_base + l_row, down_rows - 1)) * down_rb) : nullptr;
  const uint8_t* dn_sc_rp   = (!is_inj && sc_row < 16) ? (w_down_ptr + static_cast<size_t>(min(r_base + sc_row, down_rows - 1)) * down_rb + sc_off) : nullptr;

  auto prefetch_aq = [&](int stage, int k0) {
    if (!is_inj) {
      const int n_blk = min(8, nb32 - k0);
      if (l_col < (n_blk << 1)) {
        cp_async_cg_16(&s_aq[stage][l_row][(l_col ^ (l_row & 7)) << 4], dn_load_rp + (k0 << 5) + (l_col << 4));
      }
      cp_async_commit();
    }
  };

  float acc[NT * 4];
  #pragma unroll
  for (int i = 0; i < NT * 4; ++i) acc[i] = 0.0f;

  if (nb32 > 0) prefetch_aq(0, 0);

  for (int k0 = 0; k0 < nb32; k0 += 8) {
    const int stage = (k0 >> 3) & 1;
    const int next  = stage ^ 1;
    const int n_blk = min(8, nb32 - k0);
    if (!is_inj) {
      if ((k0 & 15) == 0 && sc_row < 16) {
        const int n_sc_u4 = (min(16, nb32 - k0) + 7) >> 3;
        if (sc_col < n_sc_u4) {
          reinterpret_cast<uint4*>(s_as[sc_row])[sc_col ^ ((sc_row >> 2) & 1)] =
              ldg_cs_u4(reinterpret_cast<const uint4*>(dn_sc_rp + (k0 << 1)) + sc_col);
        }
      }
    }
    const bool b_ok = (b_tj < (n_blk << 3));
    #pragma unroll
    for (int to = 0; to < M_TILE; to += 4) {
      const int ti = to + b_ti;
      __half2 h01 = __floats2half2_rn(0.0f, 0.0f);
      __half2 h23 = __floats2half2_rn(0.0f, 0.0f);
      if (ti < rem && b_ok) {
        const float4 fv = __ldg(reinterpret_cast<const float4*>(
            x_f32 + static_cast<size_t>(m0 + ti) * cols + (k0 << 5) + (b_tj << 2)));
        h01 = __floats2half2_rn(fminf(fmaxf(fv.x, -65000.0f), 65000.0f), fminf(fmaxf(fv.y, -65000.0f), 65000.0f));
        h23 = __floats2half2_rn(fminf(fmaxf(fv.z, -65000.0f), 65000.0f), fminf(fmaxf(fv.w, -65000.0f), 65000.0f));
      }
      reinterpret_cast<__half2*>(&smem.s_b[ti][b_tj << 2])[0] = h01;
      reinterpret_cast<__half2*>(&smem.s_b[ti][b_tj << 2])[1] = h23;
    }
    if (!is_inj) cp_async_wait<0>();
    __syncthreads();
    if (k0 + 8 < nb32) prefetch_aq(next, k0 + 8);

    const int b_idx = k0 + wid;
    if (b_idx < nb32) {
      if (!is_inj) {
        const int sc_u4 = (k0 >> 3) & 1;
        const int sc_idx = ((sc_u4 ^ ((grp >> 2) & 1)) << 3) + wid;
        const __half2 hs0 = v0 ? __half2half2(*reinterpret_cast<const __half*>(&s_as[grp][sc_idx]))     : __floats2half2_rn(0.0f, 0.0f);
        const __half2 hs8 = v8 ? __half2half2(*reinterpret_cast<const __half*>(&s_as[grp + 8][sc_idx])) : __floats2half2_rn(0.0f, 0.0f);
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int sw_base = ((((wid << 1) | h) ^ grp) << 4) + (t4 << 1);
          const uint32_t a0 = v0 ? i8x2_to_h2_scaled_u32(*reinterpret_cast<const uint16_t*>(&s_aq[stage][grp][sw_base]),         hs0) : 0u;
          const uint32_t a1 = v8 ? i8x2_to_h2_scaled_u32(*reinterpret_cast<const uint16_t*>(&s_aq[stage][grp + 8][sw_base]),     hs8) : 0u;
          const uint32_t a2 = v0 ? i8x2_to_h2_scaled_u32(*reinterpret_cast<const uint16_t*>(&s_aq[stage][grp][sw_base + 8]),     hs0) : 0u;
          const uint32_t a3 = v8 ? i8x2_to_h2_scaled_u32(*reinterpret_cast<const uint16_t*>(&s_aq[stage][grp + 8][sw_base + 8]), hs8) : 0u;
          const int sb_off = (wid << 5) + (h << 4) + (t4 << 1);
          #pragma unroll
          for (int t = 0; t < NT; ++t) {
            const int tok_b = (t << 3) + grp;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem.s_b[tok_b][sb_off]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem.s_b[tok_b][sb_off + 8]);
            mma_m16n8k16_f16(acc[4 * t + 0], acc[4 * t + 1], acc[4 * t + 2], acc[4 * t + 3],
                             a0, a1, a2, a3, b0, b1);
          }
        }
      } else {
        auto load_inj_h2 = [inj_qtype](const uint8_t* p, int el) -> uint32_t {
          float f0, f1;
          if (inj_qtype == GGML_BF16) {
            const uint32_t u = ldg_u32(p + static_cast<size_t>(el) * 2);
            const float2 ff = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
            f0 = ff.x; f1 = ff.y;
          } else {
            const float2 ff = __ldg(reinterpret_cast<const float2*>(p + static_cast<size_t>(el) * 4));
            f0 = ff.x; f1 = ff.y;
          }
          const __half2 h = __floats2half2_rn(fminf(fmaxf(f0, -65000.0f), 65000.0f), fminf(fmaxf(f1, -65000.0f), 65000.0f));
          return *reinterpret_cast<const uint32_t*>(&h);
        };
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int elem0 = (b_idx << 5) + (h << 4) + (t4 << 1);
          const uint32_t a0 = v0 ? load_inj_h2(inj_rp0, elem0)     : 0u;
          const uint32_t a1 = v8 ? load_inj_h2(inj_rp8, elem0)     : 0u;
          const uint32_t a2 = v0 ? load_inj_h2(inj_rp0, elem0 + 8) : 0u;
          const uint32_t a3 = v8 ? load_inj_h2(inj_rp8, elem0 + 8) : 0u;
          const int sb_off = (wid << 5) + (h << 4) + (t4 << 1);
          #pragma unroll
          for (int t = 0; t < NT; ++t) {
            const int tok_b = (t << 3) + grp;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem.s_b[tok_b][sb_off]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem.s_b[tok_b][sb_off + 8]);
            mma_m16n8k16_f16(acc[4 * t + 0], acc[4 * t + 1], acc[4 * t + 2], acc[4 * t + 3],
                             a0, a1, a2, a3, b0, b1);
          }
        }
      }
    }
    if (k0 + 8 < nb32) __syncthreads();
  }

  __syncthreads();
  #pragma unroll
  for (int t = 0; t < NT; ++t) {
    const int tok0 = (t << 3) + (t4 << 1);
    const int tok1 = tok0 + 1;
    smem.s_red[wid][grp][tok0]     = acc[4 * t + 0];
    smem.s_red[wid][grp][tok1]     = acc[4 * t + 1];
    smem.s_red[wid][grp + 8][tok0] = acc[4 * t + 2];
    smem.s_red[wid][grp + 8][tok1] = acc[4 * t + 3];
  }
  __syncthreads();

  float ex = 0.0f, tl = 0.0f;
  const int tot_out = 16 * M_TILE;
  for (int idx = tid; idx < tot_out; idx += 256) {
    const int r_loc = idx / M_TILE;
    const int tok   = idx - r_loc * M_TILE;
    const int gr    = r_base + r_loc;
    if (gr < max_r && tok < rem) {
      float sum = smem.s_red[0][r_loc][tok] + smem.s_red[1][r_loc][tok] +
                  smem.s_red[2][r_loc][tok] + smem.s_red[3][r_loc][tok] +
                  smem.s_red[4][r_loc][tok] + smem.s_red[5][r_loc][tok] +
                  smem.s_red[6][r_loc][tok] + smem.s_red[7][r_loc][tok];
      sum *= inv_hc;
      if (!is_inj) {
        sum = eval_silu(is_neutr, tbl, sum, &ex, &tl);
        y_lo[static_cast<size_t>(m0 + tok) * down_rows + gr] = sum;
      } else {
        y_inj[static_cast<size_t>(m0 + tok) * inj_rows + gr] = sum;
      }
    }
  }
  if (is_neutr && !is_inj) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_HC_SILU);
}
// FUSED M>=48 W8A16 2-Stage cp.async.cg.L2::256B 64-Row/CTA 16B-Aligned Q8_P HC_DOWN + BF16/F32 HC_INJECT + SiLU!
template <int NT>
__global__ __launch_bounds__(256, 2)
void k_hc_down_inject_silu_q8p_mma_r64_t(
    const uint8_t* __restrict__ w_down_ptr, int32_t down_rows, int32_t down_rb,
    const uint8_t* __restrict__ w_inj_ptr,  int32_t inj_qtype, int32_t inj_rows, int32_t inj_rb,
    int32_t cols, const float* __restrict__ x_f32, int32_t M,
    float* __restrict__ y_lo, float* __restrict__ y_inj, float inv_hc,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl) {
  static_assert((NT & 1) == 0, "k_hc_down_inject_silu_q8p_mma_r64_t requires even NT (4 or 8)");
  constexpr int M_TILE = NT * 8;
  constexpr int NT_W   = NT >> 1;  // 2 warps split M_TILE -> 16 or 32 toks/warp!
  const int n_down_blocks = (down_rows + 63) >> 6;
  const bool is_inj = (blockIdx.x == n_down_blocks);
  if (is_inj && (!w_inj_ptr || inj_rows <= 0)) return;
  const int m0 = blockIdx.y * M_TILE;
  if (m0 >= M) return;
  const int rem = min(M_TILE, M - m0);

  alignas(16) __shared__ uint8_t  s_aq[2][64][128];  // 16,384 B (2-stage cp.async.cg.L2::256B!)
  alignas(16) __shared__ uint16_t s_as[64][16];      //  2,048 B (32B exact sector burst every K=512!)
  alignas(16) __shared__ __half   s_b[M_TILE][136];  //  8,704 B (NT=4) or 17,408 B (NT=8) -> 0 bank conflicts!

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;   // 0..7
  const int lane = tid & 31;
  const int grp  = lane >> 2;  // 0..7
  const int t4   = lane & 3;   // 0..3
  const int wm   = wid >> 1;   // 0..3 (4 x 16 = 64 rows!)
  const int wn   = wid & 1;    // 0..1 (2 halves of M_TILE!)
  const int ra0  = wm * 16 + grp;
  const int ra8  = ra0 + 8;

  const int r_base = is_inj ? 0 : (blockIdx.x * 64);
  const int max_r  = is_inj ? inj_rows : down_rows;
  const int gr0    = r_base + ra0;
  const int gr8    = r_base + ra8;
  const bool v0    = (gr0 < max_r);
  const bool v8    = (gr8 < max_r);
  const uint8_t* inj_rp0 = (is_inj && v0) ? (w_inj_ptr + static_cast<size_t>(gr0) * inj_rb) : nullptr;
  const uint8_t* inj_rp8 = (is_inj && v8) ? (w_inj_ptr + static_cast<size_t>(gr8) * inj_rb) : nullptr;

  const int nb32   = cols >> 5;
  const int sc_off = q8p_scale_off(cols);
  const int l_row  = tid >> 3;  // 0..31 (2 passes -> 64 rows!)
  const int l_col  = tid & 7;   // 0..7  (8 x uint4 = 128B full cache line!)
  const int sc_row = tid >> 1;  // 0..127 (first 64 rows!)
  const int sc_col = tid & 1;   // 0..1   (2 x uint4 = 32B exact sector!)
  const int b_ti   = tid >> 5;  // 0..7   (8 tokens/pass!)
  const int b_tj   = tid & 31;  // 0..31  (32 x float4 = 128 floats!)
  const uint8_t* dn_sc_rp = (!is_inj && sc_row < 64) ? (w_down_ptr + static_cast<size_t>(min(r_base + sc_row, down_rows - 1)) * down_rb + sc_off) : nullptr;

  auto prefetch_aq = [&](int stage, int k0) {
    if (!is_inj) {
      const int n_blk = min(4, nb32 - k0);
      if (l_col < (n_blk << 1)) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
          const int r_loc = (p << 5) + l_row;
          const uint8_t* rp = w_down_ptr + static_cast<size_t>(min(r_base + r_loc, down_rows - 1)) * down_rb;
          cp_async_cg_16_l2(&s_aq[stage][r_loc][(l_col ^ (r_loc & 7)) << 4], rp + (k0 << 5) + (l_col << 4));
        }
      }
      cp_async_commit();
    }
  };

  float acc[NT_W * 4];
  #pragma unroll
  for (int i = 0; i < NT_W * 4; ++i) acc[i] = 0.0f;

  const int tok_w0 = wn * (NT_W * 8);
  if (nb32 > 0) prefetch_aq(0, 0);

  for (int k0 = 0; k0 < nb32; k0 += 4) {
    const int stage = (k0 >> 2) & 1;
    const int next  = stage ^ 1;
    const int n_blk = min(4, nb32 - k0);
    if (!is_inj) {
      if ((k0 & 15) == 0 && sc_row < 64) {
        const int n_sc_u4 = (min(16, nb32 - k0) + 7) >> 3;
        if (sc_col < n_sc_u4) {
          reinterpret_cast<uint4*>(s_as[sc_row])[sc_col ^ ((sc_row >> 2) & 1)] =
              __ldg(reinterpret_cast<const uint4*>(dn_sc_rp + (k0 << 1)) + sc_col);
        }
      }
    }
    const bool b_ok = (b_tj < (n_blk << 3));
    #pragma unroll
    for (int to = 0; to < M_TILE; to += 8) {
      const int ti = to + b_ti;
      __half2 h01 = __floats2half2_rn(0.0f, 0.0f);
      __half2 h23 = __floats2half2_rn(0.0f, 0.0f);
      if (ti < rem && b_ok) {
        const float4 fv = __ldg(reinterpret_cast<const float4*>(
            x_f32 + static_cast<size_t>(m0 + ti) * cols + (k0 << 5) + (b_tj << 2)));
        h01 = __floats2half2_rn(fminf(fmaxf(fv.x, -65000.0f), 65000.0f), fminf(fmaxf(fv.y, -65000.0f), 65000.0f));
        h23 = __floats2half2_rn(fminf(fmaxf(fv.z, -65000.0f), 65000.0f), fminf(fmaxf(fv.w, -65000.0f), 65000.0f));
      }
      reinterpret_cast<__half2*>(&s_b[ti][b_tj << 2])[0] = h01;
      reinterpret_cast<__half2*>(&s_b[ti][b_tj << 2])[1] = h23;
    }
    if (!is_inj) cp_async_wait<0>();
    __syncthreads();
    if (k0 + 4 < nb32) prefetch_aq(next, k0 + 4);

    if (!is_inj) {
      for (int b = 0; b < n_blk; ++b) {
        const int blk16 = (k0 & 15) + b;
        const int sc_idx = (((blk16 >> 3) ^ ((grp >> 2) & 1)) << 3) + (blk16 & 7);
        const __half2 hs0 = v0 ? __half2half2(*reinterpret_cast<const __half*>(&s_as[ra0][sc_idx])) : __floats2half2_rn(0.0f, 0.0f);
        const __half2 hs8 = v8 ? __half2half2(*reinterpret_cast<const __half*>(&s_as[ra8][sc_idx])) : __floats2half2_rn(0.0f, 0.0f);
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int sw_base = ((((b << 1) | h) ^ grp) << 4) + (t4 << 1);
          const uint32_t a0 = v0 ? i8x2_to_h2_scaled_u32(*reinterpret_cast<const uint16_t*>(&s_aq[stage][ra0][sw_base]),     hs0) : 0u;
          const uint32_t a1 = v8 ? i8x2_to_h2_scaled_u32(*reinterpret_cast<const uint16_t*>(&s_aq[stage][ra8][sw_base]),     hs8) : 0u;
          const uint32_t a2 = v0 ? i8x2_to_h2_scaled_u32(*reinterpret_cast<const uint16_t*>(&s_aq[stage][ra0][sw_base + 8]), hs0) : 0u;
          const uint32_t a3 = v8 ? i8x2_to_h2_scaled_u32(*reinterpret_cast<const uint16_t*>(&s_aq[stage][ra8][sw_base + 8]), hs8) : 0u;
          const int sb_off = (b << 5) + (h << 4) + (t4 << 1);
          #pragma unroll
          for (int t = 0; t < NT_W; ++t) {
            const int tok_b = tok_w0 + (t << 3) + grp;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_b[tok_b][sb_off]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_b[tok_b][sb_off + 8]);
            mma_m16n8k16_f16(acc[4 * t + 0], acc[4 * t + 1], acc[4 * t + 2], acc[4 * t + 3],
                             a0, a1, a2, a3, b0, b1);
          }
        }
      }
    } else if (wm * 16 < inj_rows) {
      auto load_inj_h2 = [inj_qtype](const uint8_t* p, int el) -> uint32_t {
        float f0, f1;
        if (inj_qtype == GGML_BF16) {
          const uint32_t u = ldg_u32(p + static_cast<size_t>(el) * 2);
          const float2 ff = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
          f0 = ff.x; f1 = ff.y;
        } else {
          const float2 ff = __ldg(reinterpret_cast<const float2*>(p + static_cast<size_t>(el) * 4));
          f0 = ff.x; f1 = ff.y;
        }
        const __half2 h = __floats2half2_rn(fminf(fmaxf(f0, -65000.0f), 65000.0f), fminf(fmaxf(f1, -65000.0f), 65000.0f));
        return *reinterpret_cast<const uint32_t*>(&h);
      };
      for (int b = 0; b < n_blk; ++b) {
        const int b_idx = k0 + b;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int elem0 = (b_idx << 5) + (h << 4) + (t4 << 1);
          const uint32_t a0 = v0 ? load_inj_h2(inj_rp0, elem0)     : 0u;
          const uint32_t a1 = v8 ? load_inj_h2(inj_rp8, elem0)     : 0u;
          const uint32_t a2 = v0 ? load_inj_h2(inj_rp0, elem0 + 8) : 0u;
          const uint32_t a3 = v8 ? load_inj_h2(inj_rp8, elem0 + 8) : 0u;
          const int sb_off = (b << 5) + (h << 4) + (t4 << 1);
          #pragma unroll
          for (int t = 0; t < NT_W; ++t) {
            const int tok_b = tok_w0 + (t << 3) + grp;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_b[tok_b][sb_off]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_b[tok_b][sb_off + 8]);
            mma_m16n8k16_f16(acc[4 * t + 0], acc[4 * t + 1], acc[4 * t + 2], acc[4 * t + 3],
                             a0, a1, a2, a3, b0, b1);
          }
        }
      }
    }
    if (k0 + 4 < nb32) __syncthreads();
  }

  float ex = 0.0f, tl = 0.0f;
  #pragma unroll
  for (int t = 0; t < NT_W; ++t) {
    const int tok0 = tok_w0 + (t << 3) + (t4 << 1);
    const int tok1 = tok0 + 1;
    if (v0) {
      if (tok0 < rem) {
        float val = acc[4 * t + 0] * inv_hc;
        if (!is_inj) y_lo[static_cast<size_t>(m0 + tok0) * down_rows + gr0] = eval_silu(is_neutr, tbl, val, &ex, &tl);
        else         y_inj[static_cast<size_t>(m0 + tok0) * inj_rows + gr0] = val;
      }
      if (tok1 < rem) {
        float val = acc[4 * t + 1] * inv_hc;
        if (!is_inj) y_lo[static_cast<size_t>(m0 + tok1) * down_rows + gr0] = eval_silu(is_neutr, tbl, val, &ex, &tl);
        else         y_inj[static_cast<size_t>(m0 + tok1) * inj_rows + gr0] = val;
      }
    }
    if (v8) {
      if (tok0 < rem) {
        float val = acc[4 * t + 2] * inv_hc;
        if (!is_inj) y_lo[static_cast<size_t>(m0 + tok0) * down_rows + gr8] = eval_silu(is_neutr, tbl, val, &ex, &tl);
        else         y_inj[static_cast<size_t>(m0 + tok0) * inj_rows + gr8] = val;
      }
      if (tok1 < rem) {
        float val = acc[4 * t + 3] * inv_hc;
        if (!is_inj) y_lo[static_cast<size_t>(m0 + tok1) * down_rows + gr8] = eval_silu(is_neutr, tbl, val, &ex, &tl);
        else         y_inj[static_cast<size_t>(m0 + tok1) * inj_rows + gr8] = val;
      }
    }
  }
  if (is_neutr && !is_inj) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_HC_SILU);
}
// FUSED M>=12 W8A16 2-Stage cp.async.cg.L2::256B 128B-Coalesced Q8_P HC_UP + Sigmoid + xn*sig + 4-Stream Collapse!
// Uses 32 KB dynamic SMEM for 2-stage s_aq (or red[4][M_TILE][33] at epilogue) -> 2 CTAs/SM for NT=2..4, 1 CTA/SM for NT=8!
template <int NT>
__global__ __launch_bounds__(256, (NT <= 4) ? 2 : 1)
void k_hc_up_gate_collapse_q8p_mma_t(
    const uint8_t* __restrict__ w_up_ptr, int32_t row_bytes, int32_t cols,
    const float* __restrict__ hc_lo_f32, const float* __restrict__ xn_f32,
    float* __restrict__ mixed, int32_t hidden, int32_t hc, int32_t M,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl) {
  constexpr int M_TILE = NT * 8;
  const int i0 = blockIdx.x * 32;
  const int m0 = blockIdx.y * M_TILE;
  if (i0 >= hidden || m0 >= M) return;
  const int rem = min(M_TILE, M - m0);

  extern __shared__ uint8_t s_hc_dyn[];
  uint8_t (*s_aq)[128][128] = reinterpret_cast<uint8_t (*)[128][128]>(s_hc_dyn);       // 32,768 B (2-stage cp.async!)
  float (*s_red)[M_TILE][33] = reinterpret_cast<float (*)[M_TILE][33]>(s_hc_dyn);      // max 33,792 B (NT=8), reuses s_aq!
  alignas(16) __shared__ uint16_t s_as[128][16];    //  4,096 B
  alignas(16) __shared__ __half   s_b[M_TILE][136]; //  4.35..17.4 KB (0 bank conflicts!)

  const int tid    = threadIdx.x;
  const int wid    = tid >> 5;   // 0..7
  const int lane   = tid & 31;
  const int grp    = lane >> 2;  // 0..7
  const int t4     = lane & 3;   // 0..3
  const int s_id   = wid >> 1;   // 0..3 (HC stream!)
  const int d_tile = wid & 1;    // 0..1 (dims 0..15 or 16..31)
  const int d0     = (d_tile << 4) + grp;
  const int d8     = d0 + 8;
  const int ra0    = wid * 16 + grp;
  const int ra8    = ra0 + 8;

  const int nb32   = cols >> 5;
  const int sc_off = q8p_scale_off(cols);
  const int l_row  = tid >> 3;  // 0..31 (4 passes -> 128 rows!)
  const int l_col  = tid & 7;   // 0..7  (8 x uint4 = 128B full cache line!)
  const int sc_row = tid >> 1;  // 0..127 (all 128 rows in 1 pass!)
  const int sc_col = tid & 1;   // 0..1   (2 x uint4 = 32B exact sector!)
  const int b_ti   = tid >> 5;  // 0..7   (8 tokens/pass!)
  const int b_tj   = tid & 31;  // 0..31  (32 x float4 = 128 floats!)

  const int sc_s  = sc_row >> 5;
  const int sc_d  = sc_row & 31;
  const int sc_gr = (sc_s < hc) ? (sc_s * hidden + min(i0 + sc_d, hidden - 1)) : 0;
  const uint8_t* sc_rp = w_up_ptr + static_cast<size_t>(sc_gr) * row_bytes + sc_off;

  auto prefetch_aq = [&](int stage, int k0) {
    const int n_blk = min(4, nb32 - k0);
    if (l_col < (n_blk << 1)) {
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        const int r_loc = (p << 5) + l_row;
        const int gr = (p < hc) ? (p * hidden + min(i0 + l_row, hidden - 1)) : 0;
        const uint8_t* rp = w_up_ptr + static_cast<size_t>(gr) * row_bytes;
        cp_async_cg_16_l2(&s_aq[stage][r_loc][(l_col ^ (r_loc & 7)) << 4], rp + (k0 << 5) + (l_col << 4));
      }
    }
    cp_async_commit();
  };

  float acc[NT * 4];
  #pragma unroll
  for (int i = 0; i < NT * 4; ++i) acc[i] = 0.0f;

  const bool vs = (s_id < hc);
  const bool v0 = vs && (i0 + d0 < hidden);
  const bool v8 = vs && (i0 + d8 < hidden);

  if (nb32 > 0) prefetch_aq(0, 0);

  for (int k0 = 0; k0 < nb32; k0 += 4) {
    const int stage = (k0 >> 2) & 1;
    const int next  = stage ^ 1;
    const int n_blk = min(4, nb32 - k0);
    if ((k0 & 15) == 0) {
      const int n_sc_u4 = (min(16, nb32 - k0) + 7) >> 3;
      if (sc_col < n_sc_u4) {
        reinterpret_cast<uint4*>(s_as[sc_row])[sc_col ^ ((sc_row >> 2) & 1)] =
            __ldg(reinterpret_cast<const uint4*>(sc_rp + (k0 << 1)) + sc_col);
      }
    }
    const bool b_ok = (b_tj < (n_blk << 3));
    #pragma unroll
    for (int to = 0; to < M_TILE; to += 8) {
      const int ti = to + b_ti;
      __half2 h01 = __floats2half2_rn(0.0f, 0.0f);
      __half2 h23 = __floats2half2_rn(0.0f, 0.0f);
      if (ti < rem && b_ok) {
        const float4 fv = __ldg(reinterpret_cast<const float4*>(
            hc_lo_f32 + static_cast<size_t>(m0 + ti) * cols + (k0 << 5) + (b_tj << 2)));
        h01 = __floats2half2_rn(fminf(fmaxf(fv.x, -65000.0f), 65000.0f), fminf(fmaxf(fv.y, -65000.0f), 65000.0f));
        h23 = __floats2half2_rn(fminf(fmaxf(fv.z, -65000.0f), 65000.0f), fminf(fmaxf(fv.w, -65000.0f), 65000.0f));
      }
      reinterpret_cast<__half2*>(&s_b[ti][b_tj << 2])[0] = h01;
      reinterpret_cast<__half2*>(&s_b[ti][b_tj << 2])[1] = h23;
    }
    cp_async_wait<0>();
    __syncthreads();
    if (k0 + 4 < nb32) prefetch_aq(next, k0 + 4);

    if (vs) {
      for (int b = 0; b < n_blk; ++b) {
        const int blk16 = (k0 & 15) + b;
        const int sc_idx = (((blk16 >> 3) ^ ((grp >> 2) & 1)) << 3) + (blk16 & 7);
        const __half2 hs0 = v0 ? __half2half2(*reinterpret_cast<const __half*>(&s_as[ra0][sc_idx])) : __floats2half2_rn(0.0f, 0.0f);
        const __half2 hs8 = v8 ? __half2half2(*reinterpret_cast<const __half*>(&s_as[ra8][sc_idx])) : __floats2half2_rn(0.0f, 0.0f);
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int sw_base = ((((b << 1) | h) ^ grp) << 4) + (t4 << 1);
          const uint32_t a0 = v0 ? i8x2_to_h2_scaled_u32(*reinterpret_cast<const uint16_t*>(&s_aq[stage][ra0][sw_base]),     hs0) : 0u;
          const uint32_t a1 = v8 ? i8x2_to_h2_scaled_u32(*reinterpret_cast<const uint16_t*>(&s_aq[stage][ra8][sw_base]),     hs8) : 0u;
          const uint32_t a2 = v0 ? i8x2_to_h2_scaled_u32(*reinterpret_cast<const uint16_t*>(&s_aq[stage][ra0][sw_base + 8]), hs0) : 0u;
          const uint32_t a3 = v8 ? i8x2_to_h2_scaled_u32(*reinterpret_cast<const uint16_t*>(&s_aq[stage][ra8][sw_base + 8]), hs8) : 0u;
          const int sb_off = (b << 5) + (h << 4) + (t4 << 1);
          #pragma unroll
          for (int t = 0; t < NT; ++t) {
            const int tok_b = (t << 3) + grp;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_b[tok_b][sb_off]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_b[tok_b][sb_off + 8]);
            mma_m16n8k16_f16(acc[4 * t + 0], acc[4 * t + 1], acc[4 * t + 2], acc[4 * t + 3],
                             a0, a1, a2, a3, b0, b1);
          }
        }
      }
    }
    if (k0 + 4 < nb32) __syncthreads();
  }

  // Step 3: Sigmoid -> stage into s_red -> 100% COALESCED 128B xn_f32 reads + 4-stream collapse -> write d_mixed!
  __syncthreads();
  float ex = 0.0f, tl = 0.0f;
  const size_t hc_dim = static_cast<size_t>(hc) * hidden;
  if (vs) {
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int tok0 = (t << 3) + (t4 << 1);
      const int tok1 = tok0 + 1;
      if (v0) {
        if (tok0 < rem) s_red[s_id][tok0][d0] = eval_sigmoid(is_neutr, tbl, acc[4 * t + 0], &ex, &tl);
        if (tok1 < rem) s_red[s_id][tok1][d0] = eval_sigmoid(is_neutr, tbl, acc[4 * t + 1], &ex, &tl);
      }
      if (v8) {
        if (tok0 < rem) s_red[s_id][tok0][d8] = eval_sigmoid(is_neutr, tbl, acc[4 * t + 2], &ex, &tl);
        if (tok1 < rem) s_red[s_id][tok1][d8] = eval_sigmoid(is_neutr, tbl, acc[4 * t + 3], &ex, &tl);
      }
    }
  }
  __syncthreads();

  const float inv_hc = 1.0f / static_cast<float>(hc);
  const int tot_out = M_TILE * 32;
  for (int idx = tid; idx < tot_out; idx += 256) {
    const int tok   = idx >> 5;
    const int d_loc = idx & 31;
    if (tok < rem && i0 + d_loc < hidden) {
      const float* xn_tok = xn_f32 + static_cast<size_t>(m0 + tok) * hc_dim + i0 + d_loc;
      float sum = __ldg(xn_tok) * s_red[0][tok][d_loc];
      if (hc > 1) sum = fmaf(__ldg(xn_tok + hidden),     s_red[1][tok][d_loc], sum);
      if (hc > 2) sum = fmaf(__ldg(xn_tok + 2 * hidden), s_red[2][tok][d_loc], sum);
      if (hc > 3) sum = fmaf(__ldg(xn_tok + 3 * hidden), s_red[3][tok][d_loc], sum);
      mixed[static_cast<size_t>(m0 + tok) * hidden + i0 + d_loc] = sum * inv_hc;
    }
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_HC_SIG_GATE);
}

// =============================================================================
// V12.7 Small-Batch (M=12..48) Split-K FP16-Input Q8_P HC_DOWN + Deterministic Reduce/SiLU + d16 HC_UP
//   - Eliminates gy=2 double-weight-read & per-CTA FP32->FP16 conversion on M=12..48!
//   - Deterministic SK reduction (0 atomicAdd nondeterminism) -> writes __half hc_lo_h directly!
//   - d16 HC_UP (160 CTAs, 3 CTAs/SM via union SMEM) outputs BOTH d_mixed (FP32) AND d_mixed_h (FP16)!
// =============================================================================
template <int NT, int SK>
__global__ __launch_bounds__(256, 2)
void k_hc_down_f16in_sk_t(
    const uint8_t* __restrict__ w_down_ptr, int32_t down_rows, int32_t down_rb,
    const uint8_t* __restrict__ w_inj_ptr,  int32_t inj_qtype, int32_t inj_rows, int32_t inj_rb,
    int32_t cols, const __half* __restrict__ x_h, int32_t M,
    float* __restrict__ y_lo_sk, float* __restrict__ y_inj_sk, float inv_hc) {
  constexpr int M_TILE = NT * 8;
  const int n_down_blocks = (down_rows + 15) >> 4;
  const bool is_inj = (static_cast<int>(blockIdx.x) == n_down_blocks);
  if (is_inj && (!w_inj_ptr || inj_rows <= 0 || !y_inj_sk)) return;
  const int m0 = static_cast<int>(blockIdx.y) * M_TILE;
  if (m0 >= M) return;
  const int rem = min(M_TILE, M - m0);

  alignas(16) __shared__ uint8_t  s_aq[2][16][256];   //  8,192 B
  alignas(16) __shared__ uint16_t s_as[16][16];       //    512 B
  alignas(16) __shared__ union {
    __half s_b[M_TILE][264];                          // <= 21,120 B (NT=5)
    float  s_red[8][16][M_TILE];                      // <= 20,480 B (NT=5)
  } smem;

  const int tid    = threadIdx.x;
  const int wid    = tid >> 5;
  const int lane   = tid & 31;
  const int grp    = lane >> 2;
  const int t4     = lane & 3;
  const int nb32   = cols >> 5;
  const int sc_off = q8p_scale_off(cols);
  const uint64_t ef_pol = strata_l2_evict_first_policy();

  const int sk_id = static_cast<int>(blockIdx.z);
  const int nb32_per_sk = (((nb32 + SK - 1) / SK) + 15) & ~15;
  const int k_beg = min(sk_id * nb32_per_sk, nb32);
  const int k_end = min(k_beg + nb32_per_sk, nb32);

  const int r_base = is_inj ? 0 : (static_cast<int>(blockIdx.x) * 16);
  const int max_r  = is_inj ? inj_rows : down_rows;
  const int r0     = r_base + grp;
  const int r8     = r0 + 8;
  const bool v0    = (r0 < max_r);
  const bool v8    = (r8 < max_r);
  const uint8_t* inj_rp0 = (is_inj && v0) ? (w_inj_ptr + static_cast<size_t>(r0) * inj_rb) : nullptr;
  const uint8_t* inj_rp8 = (is_inj && v8) ? (w_inj_ptr + static_cast<size_t>(r8) * inj_rb) : nullptr;
  const bool dn_a16 = (!is_inj) && (((reinterpret_cast<uintptr_t>(w_down_ptr) | static_cast<uintptr_t>(down_rb) |
                                      static_cast<uintptr_t>(sc_off)) & 15u) == 0u) && ((cols & 31) == 0);
  const bool x_a16  = (((reinterpret_cast<uintptr_t>(x_h) | (static_cast<uintptr_t>(cols) << 1)) & 15u) == 0u);
  const bool inj_a8 = is_inj && (((reinterpret_cast<uintptr_t>(w_inj_ptr) | static_cast<uintptr_t>(inj_rb)) & 7u) == 0u);
  const bool inj_a4 = is_inj && (((reinterpret_cast<uintptr_t>(w_inj_ptr) | static_cast<uintptr_t>(inj_rb)) & 3u) == 0u);

  const int l_row  = tid >> 4;
  const int l_col  = tid & 15;
  const int sc_row = tid >> 1;
  const int sc_col = tid & 1;
  const uint8_t* dn_load_rp = (!is_inj) ? (w_down_ptr + static_cast<size_t>(min(r_base + l_row, down_rows - 1)) * down_rb) : nullptr;
  const uint8_t* dn_sc_rp   = (!is_inj && sc_row < 16) ? (w_down_ptr + static_cast<size_t>(min(r_base + sc_row, down_rows - 1)) * down_rb + sc_off) : nullptr;

  auto prefetch_aq = [&](int stage, int k0) {
    if (!is_inj) {
      const int n_blk = min(8, k_end - k0);
      if (dn_a16) {
        if (l_col < (n_blk << 1)) {
          cp_async_cg_evict_first_16(&s_aq[stage][l_row][(l_col ^ (l_row & 7)) << 4],
                                     dn_load_rp + (k0 << 5) + (l_col << 4), ef_pol);
        }
        cp_async_commit();
      } else if (l_col < (n_blk << 1)) {
        uint8_t* dst = &s_aq[stage][l_row][(l_col ^ (l_row & 7)) << 4];
        const uint8_t* src = dn_load_rp + (k0 << 5) + (l_col << 4);
        #pragma unroll
        for (int b = 0; b < 16; ++b) dst[b] = __ldg(src + b);
      }
    }
  };

  float acc[NT * 4];
  #pragma unroll
  for (int i = 0; i < NT * 4; ++i) acc[i] = 0.0f;

  if (k_beg < k_end) {
    prefetch_aq(0, k_beg);
    for (int k0 = k_beg; k0 < k_end; k0 += 8) {
      const int stage = ((k0 - k_beg) >> 3) & 1;
      const int next  = stage ^ 1;
      const int n_blk = min(8, k_end - k0);
      const bool has_next = (k0 + 8 < k_end);
      if (has_next && dn_a16) prefetch_aq(next, k0 + 8);
      if (!is_inj) {
        if ((k0 & 15) == 0 && sc_row < 16) {
          const int n_sc_u4 = (min(16, k_end - k0) + 7) >> 3;
          if (sc_col < n_sc_u4) {
            if (dn_a16) {
              reinterpret_cast<uint4*>(s_as[sc_row])[sc_col ^ ((sc_row >> 2) & 1)] =
                  ld_global_evict_first_u4(reinterpret_cast<const uint4*>(dn_sc_rp + (k0 << 1)) + sc_col, ef_pol);
            } else {
              uint16_t* dst = &s_as[sc_row][(sc_col ^ ((sc_row >> 2) & 1)) << 3];
              const uint16_t* src = reinterpret_cast<const uint16_t*>(dn_sc_rp + (k0 << 1)) + (sc_col << 3);
              const int rem_sc = min(8, max(0, (k_end - k0) - (sc_col << 3)));
              #pragma unroll
              for (int si = 0; si < 8; ++si) dst[si] = (si < rem_sc) ? __ldg(src + si) : uint16_t(0u);
            }
          }
        }
      }
      const int b_lim_u4 = n_blk << 2;
      #pragma unroll
      for (int idx = tid; idx < M_TILE * 32; idx += 256) {
        const int ti   = idx >> 5;
        const int b_tj = idx & 31;
        if (x_a16) {
          uint4 v = make_uint4(0u, 0u, 0u, 0u);
          if (ti < rem && b_tj < b_lim_u4) {
            v = __ldg(reinterpret_cast<const uint4*>(
                x_h + static_cast<size_t>(m0 + ti) * cols + (k0 << 5) + (b_tj << 3)));
          }
          reinterpret_cast<uint4*>(&smem.s_b[ti][b_tj << 3])[0] = v;
        } else {
          #pragma unroll
          for (int e = 0; e < 8; ++e) {
            const int col = (k0 << 5) + (b_tj << 3) + e;
            smem.s_b[ti][(b_tj << 3) + e] = (ti < rem && b_tj < b_lim_u4 && col < cols)
                ? __ldg(x_h + static_cast<size_t>(m0 + ti) * cols + col) : __float2half_rn(0.0f);
          }
        }
      }
      if (!is_inj && dn_a16) {
        if (has_next) cp_async_wait<1>();
        else          cp_async_wait<0>();
      }
      __syncthreads();
      if (has_next && !is_inj && !dn_a16) prefetch_aq(next, k0 + 8);

      const int b_idx = k0 + wid;
      if (b_idx < k_end) {
        if (!is_inj) {
          const int sc_u4 = (k0 >> 3) & 1;
          const int sc_idx = ((sc_u4 ^ ((grp >> 2) & 1)) << 3) + wid;
          const __half2 hs0 = v0 ? __half2half2(*reinterpret_cast<const __half*>(&s_as[grp][sc_idx]))     : __floats2half2_rn(0.0f, 0.0f);
          const __half2 hs8 = v8 ? __half2half2(*reinterpret_cast<const __half*>(&s_as[grp + 8][sc_idx])) : __floats2half2_rn(0.0f, 0.0f);
          #pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int sw_base = ((((wid << 1) | h) ^ grp) << 4) + (t4 << 1);
            const uint32_t a0 = v0 ? i8x2_to_h2_scaled_u32(*reinterpret_cast<const uint16_t*>(&s_aq[stage][grp][sw_base]),         hs0) : 0u;
            const uint32_t a1 = v8 ? i8x2_to_h2_scaled_u32(*reinterpret_cast<const uint16_t*>(&s_aq[stage][grp + 8][sw_base]),     hs8) : 0u;
            const uint32_t a2 = v0 ? i8x2_to_h2_scaled_u32(*reinterpret_cast<const uint16_t*>(&s_aq[stage][grp][sw_base + 8]),     hs0) : 0u;
            const uint32_t a3 = v8 ? i8x2_to_h2_scaled_u32(*reinterpret_cast<const uint16_t*>(&s_aq[stage][grp + 8][sw_base + 8]), hs8) : 0u;
            const int sb_off = (wid << 5) + (h << 4) + (t4 << 1);
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
              const int tok_b = (t << 3) + grp;
              const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem.s_b[tok_b][sb_off]);
              const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem.s_b[tok_b][sb_off + 8]);
              mma_m16n8k16_f16(acc[4 * t + 0], acc[4 * t + 1], acc[4 * t + 2], acc[4 * t + 3],
                               a0, a1, a2, a3, b0, b1);
            }
          }
        } else {
          auto load_inj_h2 = [inj_qtype, inj_a4, inj_a8](const uint8_t* p, int el) -> uint32_t {
            float f0, f1;
            if (inj_qtype == GGML_BF16) {
              const uint8_t* bp = p + static_cast<size_t>(el) * 2;
              const uint32_t u = inj_a4 ? ldg_u32(bp)
                  : (static_cast<uint32_t>(__ldg(bp + 0)) | (static_cast<uint32_t>(__ldg(bp + 1)) << 8) |
                     (static_cast<uint32_t>(__ldg(bp + 2)) << 16) | (static_cast<uint32_t>(__ldg(bp + 3)) << 24));
              const float2 ff = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
              f0 = ff.x; f1 = ff.y;
            } else {
              const float* fp = reinterpret_cast<const float*>(p + static_cast<size_t>(el) * 4);
              const float2 ff = inj_a8 ? __ldg(reinterpret_cast<const float2*>(fp))
                  : make_float2(__ldg(fp + 0), __ldg(fp + 1));
              f0 = ff.x; f1 = ff.y;
            }
            const __half2 h = __floats2half2_rn(fminf(fmaxf(f0, -65000.0f), 65000.0f), fminf(fmaxf(f1, -65000.0f), 65000.0f));
            return *reinterpret_cast<const uint32_t*>(&h);
          };
          #pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int elem0 = (b_idx << 5) + (h << 4) + (t4 << 1);
            const uint32_t a0 = v0 ? load_inj_h2(inj_rp0, elem0)     : 0u;
            const uint32_t a1 = v8 ? load_inj_h2(inj_rp8, elem0)     : 0u;
            const uint32_t a2 = v0 ? load_inj_h2(inj_rp0, elem0 + 8) : 0u;
            const uint32_t a3 = v8 ? load_inj_h2(inj_rp8, elem0 + 8) : 0u;
            const int sb_off = (wid << 5) + (h << 4) + (t4 << 1);
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
              const int tok_b = (t << 3) + grp;
              const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem.s_b[tok_b][sb_off]);
              const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem.s_b[tok_b][sb_off + 8]);
              mma_m16n8k16_f16(acc[4 * t + 0], acc[4 * t + 1], acc[4 * t + 2], acc[4 * t + 3],
                               a0, a1, a2, a3, b0, b1);
            }
          }
        }
      }
      if (k0 + 8 < k_end) __syncthreads();
    }
  }

  __syncthreads();
  #pragma unroll
  for (int t = 0; t < NT; ++t) {
    const int tok0 = (t << 3) + (t4 << 1);
    const int tok1 = tok0 + 1;
    smem.s_red[wid][grp][tok0]     = acc[4 * t + 0];
    smem.s_red[wid][grp][tok1]     = acc[4 * t + 1];
    smem.s_red[wid][grp + 8][tok0] = acc[4 * t + 2];
    smem.s_red[wid][grp + 8][tok1] = acc[4 * t + 3];
  }
  __syncthreads();
  strata_pdl_launch_dependents();

  const int tot_out = 16 * M_TILE;
  const size_t lo_plane  = static_cast<size_t>(M) * down_rows;
  const size_t inj_plane = static_cast<size_t>(M) * inj_rows;
  for (int idx = tid; idx < tot_out; idx += 256) {
    const int r_loc = idx / M_TILE;
    const int tok   = idx - r_loc * M_TILE;
    const int gr    = r_base + r_loc;
    if (gr < max_r && tok < rem) {
      const float sum = (smem.s_red[0][r_loc][tok] + smem.s_red[1][r_loc][tok] +
                         smem.s_red[2][r_loc][tok] + smem.s_red[3][r_loc][tok] +
                         smem.s_red[4][r_loc][tok] + smem.s_red[5][r_loc][tok] +
                         smem.s_red[6][r_loc][tok] + smem.s_red[7][r_loc][tok]) * inv_hc;
      if (!is_inj) y_lo_sk[static_cast<size_t>(sk_id) * lo_plane + static_cast<size_t>(m0 + tok) * down_rows + gr] = sum;
      else         y_inj_sk[static_cast<size_t>(sk_id) * inj_plane + static_cast<size_t>(m0 + tok) * inj_rows + gr] = sum;
    }
  }
}

template <int SK>
__global__ __launch_bounds__(256)
void k_hc_down_sk_reduce_silu(
    const float* __restrict__ y_lo_sk, __half* __restrict__ y_lo_h, int32_t n_lo,
    const float* __restrict__ y_inj_sk, float* __restrict__ y_inj, int32_t n_inj,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl) {
  const int idx = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
  float ex = 0.0f, tl = 0.0f;
  if (idx < n_lo) {
    float s = y_lo_sk[idx];
    #pragma unroll
    for (int k = 1; k < SK; ++k) s += y_lo_sk[static_cast<size_t>(k) * n_lo + idx];
    const float act = eval_silu(is_neutr, tbl, s, &ex, &tl);
    y_lo_h[idx] = __float2half_rn(fminf(fmaxf(act, -65000.0f), 65000.0f));
  }
  if (y_inj_sk && y_inj && idx < n_inj) {
    float s = y_inj_sk[idx];
    #pragma unroll
    for (int k = 1; k < SK; ++k) s += y_inj_sk[static_cast<size_t>(k) * n_inj + idx];
    y_inj[idx] = s;
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_HC_SILU);
}

template <bool USE_SMEM> struct HcUpSigSmem { FastSmemSplineBuf buf; };
template <> struct HcUpSigSmem<false> { uint32_t pad; };

template <int NT>
__global__ __launch_bounds__(128, (NT >= 5) ? 3 : ((NT <= 2) ? 6 : 4))
void k_hc_up_f16in_d16_t(
    const uint8_t* __restrict__ w_up_ptr, int32_t row_bytes, int32_t cols,
    const __half* __restrict__ hc_lo_h, const __half* __restrict__ xn_h,
    float* __restrict__ mixed_f32, __half* __restrict__ mixed_h,
    int32_t hidden, int32_t hc, int32_t M,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl) {
  constexpr int M_TILE = NT * 8;
  const int i0 = static_cast<int>(blockIdx.x) * 16;
  const int m0 = static_cast<int>(blockIdx.y) * M_TILE;
  if (i0 >= hidden || m0 >= M) return;
  const int rem = min(M_TILE, M - m0);

  alignas(16) __shared__ union {
    struct {
      uint8_t  s_aq[2][64][64];        //  8,192 B (K_TILE=64 = 2 Q8_P blocks)
      uint16_t s_as[64][16];           //  2,048 B
      __half   s_b[M_TILE][72];        // <= 5,760 B (total <= 16,000 B)
    } main;
    struct {
      float s_red[4][M_TILE][17];      // <= 13,056 B (NT=6)
      HcUpSigSmem<(NT > 2)> s_sig;     // 0 B for NT<=2 (L1-cached 0-ULP eval_sigmoid -> 6 CTAs/SM!), 13,824 B for NT>=3
    } ep;
  } sm;

  const int tid    = threadIdx.x;
  const int wid    = tid >> 5;   // 0..3 -> HC stream!
  const int lane   = tid & 31;
  const int grp    = lane >> 2;  // 0..7
  const int t4     = lane & 3;   // 0..3
  const int s_id   = wid;
  const int ra0    = wid * 16 + grp;
  const int ra8    = ra0 + 8;

  const int nb32   = cols >> 5;
  const int sc_off = q8p_scale_off(cols);
  const uint64_t ef_pol = strata_l2_evict_first_policy();
  const bool up_a16 = (((reinterpret_cast<uintptr_t>(w_up_ptr) | static_cast<uintptr_t>(row_bytes) |
                         static_cast<uintptr_t>(sc_off)) & 15u) == 0u) && ((cols & 31) == 0);
  const bool lo_a16 = (((reinterpret_cast<uintptr_t>(hc_lo_h) | (static_cast<uintptr_t>(cols) << 1)) & 15u) == 0u);
  const int l_row  = tid >> 2;  // 0..31 (4 x 16B = 64B!)
  const int l_col  = tid & 3;   // 0..3
  const int sc_row = tid >> 1;  // 0..63
  const int sc_col = tid & 1;

  const int sc_s  = sc_row >> 4;
  const int sc_d  = sc_row & 15;
  const int sc_gr = (sc_s < hc) ? (sc_s * hidden + min(i0 + sc_d, hidden - 1)) : 0;
  const uint8_t* sc_rp = w_up_ptr + static_cast<size_t>(sc_gr) * row_bytes + sc_off;

  auto prefetch_aq = [&](int stage, int k0) {
    const int n_blk = min(2, nb32 - k0);
    if (up_a16) {
      if (l_col < (n_blk << 1)) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
          const int r_loc = (p << 5) + l_row;
          const int s_p = r_loc >> 4;
          const int d_p = r_loc & 15;
          const int gr = (s_p < hc) ? (s_p * hidden + min(i0 + d_p, hidden - 1)) : 0;
          const uint8_t* rp = w_up_ptr + static_cast<size_t>(gr) * row_bytes;
          cp_async_cg_evict_first_16(&sm.main.s_aq[stage][r_loc][(l_col ^ (r_loc & 3)) << 4],
                                     rp + (k0 << 5) + (l_col << 4), ef_pol);
        }
      }
      cp_async_commit();
    } else if (l_col < (n_blk << 1)) {
      #pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int r_loc = (p << 5) + l_row;
        const int s_p = r_loc >> 4;
        const int d_p = r_loc & 15;
        const int gr = (s_p < hc) ? (s_p * hidden + min(i0 + d_p, hidden - 1)) : 0;
        const uint8_t* rp = w_up_ptr + static_cast<size_t>(gr) * row_bytes + (k0 << 5) + (l_col << 4);
        uint8_t* dst = &sm.main.s_aq[stage][r_loc][(l_col ^ (r_loc & 3)) << 4];
        #pragma unroll
        for (int b = 0; b < 16; ++b) dst[b] = __ldg(rp + b);
      }
    }
  };

  float acc[NT * 4];
  #pragma unroll
  for (int i = 0; i < NT * 4; ++i) acc[i] = 0.0f;

  const bool vs = (s_id < hc);
  const bool v0 = vs && (i0 + grp < hidden);
  const bool v8 = vs && (i0 + grp + 8 < hidden);

  if (nb32 > 0) prefetch_aq(0, 0);

  for (int k0 = 0; k0 < nb32; k0 += 2) {
    const int stage = (k0 >> 1) & 1;
    const int next  = stage ^ 1;
    const int n_blk = min(2, nb32 - k0);
    const bool has_next = (k0 + 2 < nb32);
    if (has_next && up_a16) prefetch_aq(next, k0 + 2);
    if ((k0 & 15) == 0) {
      const int n_sc_u4 = (min(16, nb32 - k0) + 7) >> 3;
      if (sc_col < n_sc_u4) {
        if (up_a16) {
          reinterpret_cast<uint4*>(sm.main.s_as[sc_row])[sc_col ^ ((sc_row >> 2) & 1)] =
              ld_global_evict_first_u4(reinterpret_cast<const uint4*>(sc_rp + (k0 << 1)) + sc_col, ef_pol);
        } else {
          uint16_t* dst = &sm.main.s_as[sc_row][(sc_col ^ ((sc_row >> 2) & 1)) << 3];
          const uint16_t* src = reinterpret_cast<const uint16_t*>(sc_rp + (k0 << 1)) + (sc_col << 3);
          const int rem_sc = min(8, max(0, (nb32 - k0) - (sc_col << 3)));
          #pragma unroll
          for (int si = 0; si < 8; ++si) dst[si] = (si < rem_sc) ? __ldg(src + si) : uint16_t(0u);
        }
      }
    }
    const int b_lim_u4 = n_blk << 2;
    #pragma unroll
    for (int idx = tid; idx < M_TILE * 8; idx += 128) {
      const int ti   = idx >> 3;
      const int b_tj = idx & 7;
      if (lo_a16) {
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (ti < rem && b_tj < b_lim_u4) {
          v = __ldg(reinterpret_cast<const uint4*>(
              hc_lo_h + static_cast<size_t>(m0 + ti) * cols + (k0 << 5) + (b_tj << 3)));
        }
        reinterpret_cast<uint4*>(&sm.main.s_b[ti][b_tj << 3])[0] = v;
      } else {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int col = (k0 << 5) + (b_tj << 3) + e;
          sm.main.s_b[ti][(b_tj << 3) + e] = (ti < rem && b_tj < b_lim_u4 && col < cols)
              ? __ldg(hc_lo_h + static_cast<size_t>(m0 + ti) * cols + col) : __float2half_rn(0.0f);
        }
      }
    }
    if (up_a16) {
      if (has_next) cp_async_wait<1>();
      else          cp_async_wait<0>();
    }
    __syncthreads();
    if (has_next && !up_a16) prefetch_aq(next, k0 + 2);

    if (vs) {
      for (int b = 0; b < n_blk; ++b) {
        const int blk16 = (k0 & 15) + b;
        const int sc_idx = (((blk16 >> 3) ^ ((grp >> 2) & 1)) << 3) + (blk16 & 7);
        const __half2 hs0 = v0 ? __half2half2(*reinterpret_cast<const __half*>(&sm.main.s_as[ra0][sc_idx])) : __floats2half2_rn(0.0f, 0.0f);
        const __half2 hs8 = v8 ? __half2half2(*reinterpret_cast<const __half*>(&sm.main.s_as[ra8][sc_idx])) : __floats2half2_rn(0.0f, 0.0f);
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int sw_base = ((((b << 1) | h) ^ (grp & 3)) << 4) + (t4 << 1);
          const uint32_t a0 = v0 ? i8x2_to_h2_scaled_u32(*reinterpret_cast<const uint16_t*>(&sm.main.s_aq[stage][ra0][sw_base]),     hs0) : 0u;
          const uint32_t a1 = v8 ? i8x2_to_h2_scaled_u32(*reinterpret_cast<const uint16_t*>(&sm.main.s_aq[stage][ra8][sw_base]),     hs8) : 0u;
          const uint32_t a2 = v0 ? i8x2_to_h2_scaled_u32(*reinterpret_cast<const uint16_t*>(&sm.main.s_aq[stage][ra0][sw_base + 8]), hs0) : 0u;
          const uint32_t a3 = v8 ? i8x2_to_h2_scaled_u32(*reinterpret_cast<const uint16_t*>(&sm.main.s_aq[stage][ra8][sw_base + 8]), hs8) : 0u;
          const int sb_off = (b << 5) + (h << 4) + (t4 << 1);
          #pragma unroll
          for (int t = 0; t < NT; ++t) {
            const int tok_b = (t << 3) + grp;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.main.s_b[tok_b][sb_off]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.main.s_b[tok_b][sb_off + 8]);
            mma_m16n8k16_f16(acc[4 * t + 0], acc[4 * t + 1], acc[4 * t + 2], acc[4 * t + 3],
                             a0, a1, a2, a3, b0, b1);
          }
        }
      }
    }
    if (k0 + 2 < nb32) __syncthreads();
  }

  __syncthreads();
  FastSmemSplineRegs sig_r{};
  if constexpr (NT > 2) {
    if (is_neutr) {
      sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);
      load_fast_smem_spline(sig_r, &sm.ep.s_sig.buf, tbl, tid, 128);
      __syncthreads();
    }
  }
  float ex = 0.0f, tl = 0.0f;
  auto eval_hc_sig = [&](float x) -> float {
    if constexpr (NT > 2) {
      return eval_fast_sigmoid_smem(is_neutr, x, sig_r, &sm.ep.s_sig.buf, tbl, &ex, &tl);
    } else {
      return eval_sigmoid(is_neutr, tbl, x, &ex, &tl);
    }
  };
  const size_t hc_dim = static_cast<size_t>(hc) * hidden;
  if (vs) {
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int tok0 = (t << 3) + (t4 << 1);
      const int tok1 = tok0 + 1;
      if (v0) {
        if (tok0 < rem) sm.ep.s_red[s_id][tok0][grp]     = eval_hc_sig(acc[4 * t + 0]);
        if (tok1 < rem) sm.ep.s_red[s_id][tok1][grp]     = eval_hc_sig(acc[4 * t + 1]);
      }
      if (v8) {
        if (tok0 < rem) sm.ep.s_red[s_id][tok0][grp + 8] = eval_hc_sig(acc[4 * t + 2]);
        if (tok1 < rem) sm.ep.s_red[s_id][tok1][grp + 8] = eval_hc_sig(acc[4 * t + 3]);
      }
    }
  }
  __syncthreads();
  strata_pdl_launch_dependents();

  const float inv_hc = 1.0f / static_cast<float>(hc);
  const int tot_out = M_TILE * 16;
  for (int idx = tid; idx < tot_out; idx += 128) {
    const int tok   = idx >> 4;
    const int d_loc = idx & 15;
    if (tok < rem && i0 + d_loc < hidden) {
      const __half* xn_tok = xn_h + static_cast<size_t>(m0 + tok) * hc_dim + i0 + d_loc;
      float sum = __half2float(__ldg(xn_tok)) * sm.ep.s_red[0][tok][d_loc];
      if (hc > 1) sum = fmaf(__half2float(__ldg(xn_tok + hidden)),     sm.ep.s_red[1][tok][d_loc], sum);
      if (hc > 2) sum = fmaf(__half2float(__ldg(xn_tok + 2 * hidden)), sm.ep.s_red[2][tok][d_loc], sum);
      if (hc > 3) sum = fmaf(__half2float(__ldg(xn_tok + 3 * hidden)), sm.ep.s_red[3][tok][d_loc], sum);
      const float val = sum * inv_hc;
      if (mixed_f32) mixed_f32[static_cast<size_t>(m0 + tok) * hidden + i0 + d_loc] = val;
      if (mixed_h)   mixed_h[static_cast<size_t>(m0 + tok) * hidden + i0 + d_loc]   = __float2half_rn(fminf(fmaxf(val, -65000.0f), 65000.0f));
    }
  }
  if (is_neutr) cta_record_telemetry<4>(ex, tl, d_ex, d_tl, CH_HC_SIG_GATE);
}

// W4A16 2-Stage cp.async.cg.L2::256B Native FP16 Tensor Core MoE Gate||Up + SwiGLU for Hot Experts (cnt >= min_cnt)!
// K_TILE=128 (s_aq[2][128][64] = 16 KB static -> 34.3 KB total SMEM -> 2 CTAs/SM, 0 bank conflicts, Gate/Up overlapped!)
template <bool P6 = false>
__global__ __launch_bounds__(256, 2)
void k_moe_gate_up_swiglu_nvfp4_f16_mma(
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
    const float* __restrict__ x_f32, float* __restrict__ act_f32,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    int32_t min_cnt = 5,
    const float* __restrict__ gate_p6_s2 = nullptr, const uint8_t* __restrict__ gate_p6_bo = nullptr,
    const float* __restrict__ up_p6_s2 = nullptr,   const uint8_t* __restrict__ up_p6_bo = nullptr) {
  const int g = blockIdx.y;
  if (g >= *d_n_unique) return;
  const int r_cta = blockIdx.x * 128;
  if (r_cta >= inter) return;
  const int cnt = grp_cnt[g];
  if (cnt < min_cnt) return;

  alignas(16) __shared__ uint8_t s_aq[2][128][64];   // 16,384 B (stage 0=Gate, stage 1=Up, K=128 -> 2 CTAs/SM!)
  __shared__ int32_t s_e[32];
  __shared__ int32_t s_tm[32];
  alignas(16) __shared__ uint8_t s_as_g[128][32];    //  4,096 B (32B sector burst every K=512!)
  alignas(16) __shared__ uint8_t s_as_u[128][32];    //  4,096 B (32B sector burst every K=512!)
  alignas(16) __shared__ __half  s_b[32][136];       //  8,704 B (0 bank conflicts!)
  __shared__ float s_gs2[128];
  __shared__ float s_us2[128];

  const int off = grp_off[g];
  const int eid = grp_eid[g];
  const uint8_t* g_exp = grp_gate_ptrs ? grp_gate_ptrs[g] : (gate_base + static_cast<size_t>(eid) * gate_exp_bytes);
  const uint8_t* u_exp = grp_up_ptrs   ? grp_up_ptrs[g]   : (up_base   + static_cast<size_t>(eid) * up_exp_bytes);

  const int q_rb   = hidden >> 1;
  const int s6_rb  = nvfp4_p6_s6_row_bytes(hidden);
  const int sc_off = nvfp4_scale_off(hidden);
  const int s2_off = nvfp4_s2_off(hidden);
  const uint32_t g_bo4 = P6 ? (static_cast<uint32_t>(__ldg(gate_p6_bo + eid)) * 0x01010101u) : 0u;
  const uint32_t u_bo4 = P6 ? (static_cast<uint32_t>(__ldg(up_p6_bo + eid)) * 0x01010101u) : 0u;
  if constexpr (P6) {
    if (threadIdx.x < 128) s_gs2[threadIdx.x] = __ldg(gate_p6_s2 + eid);
    else                   s_us2[static_cast<int>(threadIdx.x) - 128] = __ldg(up_p6_s2 + eid);
  } else {
    if (threadIdx.x < 128) {
      const int rg = min(r_cta + static_cast<int>(threadIdx.x), inter - 1);
      s_gs2[threadIdx.x] = __ldg(reinterpret_cast<const float*>(g_exp + static_cast<size_t>(rg) * gate_rb + s2_off));
    } else {
      const int idx = static_cast<int>(threadIdx.x) - 128;
      const int rg = min(r_cta + idx, inter - 1);
      s_us2[idx] = __ldg(reinterpret_cast<const float*>(u_exp + static_cast<size_t>(rg) * up_rb + s2_off));
    }
  }

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const int ra0  = wid * 16 + grp;
  const int ra8  = ra0 + 8;
  const int r0   = r_cta + ra0;
  const int r8   = r0 + 8;

  const int nb64   = hidden >> 6;
  const int l_row  = tid >> 2;  // 0..63 (2 passes -> 128 rows!)
  const int l_col  = tid & 3;   // 0..3  (4 x uint4 = 64B = 2 exact 32B sectors!)
  const int sc_row = tid >> 1;  // 0..127
  const int sc_col = tid & 1;   // 0..1
  const int b_ti   = tid >> 5;  // 0..7  (8 tokens/pass!)
  const int b_tj   = tid & 31;  // 0..31 (32 x float4 = 128 floats!)
  const int sc_rg  = min(r_cta + sc_row, inter - 1);
  const uint8_t* g_sc_rp = P6
      ? (g_exp + static_cast<size_t>(inter) * q_rb + static_cast<size_t>(sc_rg) * s6_rb)
      : (g_exp + static_cast<size_t>(sc_rg) * gate_rb + sc_off);
  const uint8_t* u_sc_rp = P6
      ? (u_exp + static_cast<size_t>(inter) * q_rb + static_cast<size_t>(sc_rg) * s6_rb)
      : (u_exp + static_cast<size_t>(sc_rg) * up_rb   + sc_off);
  float ex = 0.0f, tl = 0.0f;

  auto prefetch_w = [&](int stage, const uint8_t* w_exp, int32_t w_rb, int k0) {
    const int n_sub = (k0 + 2 <= nb64) ? 2 : (nb64 - k0);
    const int eff_rb = P6 ? q_rb : w_rb;
    if (l_col < (n_sub << 1)) {
      #pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int r_loc = (p << 6) + l_row;
        const uint8_t* rp = w_exp + static_cast<size_t>(min(r_cta + r_loc, inter - 1)) * eff_rb;
        cp_async_cg_16_l2(&s_aq[stage][r_loc][(l_col ^ ((r_loc >> 1) & 3)) << 4], rp + (k0 << 5) + (l_col << 4));
      }
    }
    cp_async_commit();
  };

  auto run_tiles = [&](auto nt_tag, int rem) {
    constexpr int NT = decltype(nt_tag)::value;  // 1 (<=8), 2 (<=16), 3 (<=24), 4 (<=32)
    constexpr int M_TILE = NT * 8;
    float fg[NT * 4];
    float fu[NT * 4];
    #pragma unroll
    for (int i = 0; i < NT * 4; ++i) { fg[i] = 0.0f; fu[i] = 0.0f; }

    if (nb64 > 0) prefetch_w(0, g_exp, gate_rb, 0);

    for (int k0 = 0; k0 < nb64; k0 += 2) {
      const int n_sub = (k0 + 2 <= nb64) ? 2 : (nb64 - k0);
      if ((k0 & 7) == 0) {
        const int n_sc_u4 = (min(8, nb64 - k0) + 3) >> 2;
        if (sc_col < n_sc_u4) {
          const int sc_sw = sc_col ^ ((sc_row >> 2) & 1);
          if constexpr (P6) {
            const uint32_t* gp3 = reinterpret_cast<const uint32_t*>(g_sc_rp + k0 * 3 + sc_col * 12);
            const uint32_t* up3 = reinterpret_cast<const uint32_t*>(u_sc_rp + k0 * 3 + sc_col * 12);
            reinterpret_cast<uint4*>(s_as_g[sc_row])[sc_sw] = nvfp4_p6_unpack16(__ldg(gp3), __ldg(gp3 + 1), __ldg(gp3 + 2), g_bo4);
            reinterpret_cast<uint4*>(s_as_u[sc_row])[sc_sw] = nvfp4_p6_unpack16(__ldg(up3), __ldg(up3 + 1), __ldg(up3 + 2), u_bo4);
          } else {
            reinterpret_cast<uint4*>(s_as_g[sc_row])[sc_sw] =
                ldg_cs_u4(reinterpret_cast<const uint4*>(g_sc_rp + (k0 << 2)) + sc_col);
            reinterpret_cast<uint4*>(s_as_u[sc_row])[sc_sw] =
                ldg_cs_u4(reinterpret_cast<const uint4*>(u_sc_rp + (k0 << 2)) + sc_col);
          }
        }
      }
      const bool b_ok = (b_tj < (n_sub << 4));
      #pragma unroll
      for (int to = 0; to < M_TILE; to += 8) {
        const int ti = to + b_ti;
        __half2 h01 = __floats2half2_rn(0.0f, 0.0f);
        __half2 h23 = __floats2half2_rn(0.0f, 0.0f);
        if (ti < rem && b_ok) {
          const float4 fv = __ldg(reinterpret_cast<const float4*>(
              x_f32 + static_cast<size_t>(s_tm[ti]) * hidden + (k0 << 6) + (b_tj << 2)));
          h01 = __floats2half2_rn(fminf(fmaxf(fv.x, -65000.0f), 65000.0f), fminf(fmaxf(fv.y, -65000.0f), 65000.0f));
          h23 = __floats2half2_rn(fminf(fmaxf(fv.z, -65000.0f), 65000.0f), fminf(fmaxf(fv.w, -65000.0f), 65000.0f));
        }
        reinterpret_cast<__half2*>(&s_b[ti][b_tj << 2])[0] = h01;
        reinterpret_cast<__half2*>(&s_b[ti][b_tj << 2])[1] = h23;
      }
      cp_async_wait<0>();
      __syncthreads();
      prefetch_w(1, u_exp, up_rb, k0);

      const int n_k16 = n_sub << 2;
      const int sc_a_base = ((((k0 & 7) >> 2) ^ ((grp >> 2) & 1)) << 4) + ((k0 & 2) << 2);
      for (int s = 0; s < n_k16; ++s) {
        const int sc_sw = sc_a_base + s;
        const __half2 hs0 = fp8_scale_to_h2_for_fp4(s_as_g[ra0][sc_sw]);
        const __half2 hs8 = fp8_scale_to_h2_for_fp4(s_as_g[ra8][sc_sw]);
        const int q_sw  = (((s >> 1) ^ ((grp >> 1) & 3)) << 4) + ((s & 1) << 3) + t4;
        const __half2 ha0 = __hmul2(fp4x2_to_h2_for_scale(s_aq[0][ra0][q_sw]),     hs0);
        const __half2 ha1 = __hmul2(fp4x2_to_h2_for_scale(s_aq[0][ra8][q_sw]),     hs8);
        const __half2 ha2 = __hmul2(fp4x2_to_h2_for_scale(s_aq[0][ra0][q_sw + 4]), hs0);
        const __half2 ha3 = __hmul2(fp4x2_to_h2_for_scale(s_aq[0][ra8][q_sw + 4]), hs8);
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&ha0);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&ha1);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&ha2);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&ha3);
        const int sb_off = (s << 4) + (t4 << 1);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
          const int tok_b = (t << 3) + grp;
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_b[tok_b][sb_off]);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_b[tok_b][sb_off + 8]);
          mma_m16n8k16_f16(fg[4 * t + 0], fg[4 * t + 1], fg[4 * t + 2], fg[4 * t + 3],
                           a0, a1, a2, a3, b0, b1);
        }
      }
      cp_async_wait<0>();
      __syncthreads();
      if (k0 + 2 < nb64) prefetch_w(0, g_exp, gate_rb, k0 + 2);

      for (int s = 0; s < n_k16; ++s) {
        const int sc_sw = sc_a_base + s;
        const __half2 hs0 = fp8_scale_to_h2_for_fp4(s_as_u[ra0][sc_sw]);
        const __half2 hs8 = fp8_scale_to_h2_for_fp4(s_as_u[ra8][sc_sw]);
        const int q_sw  = (((s >> 1) ^ ((grp >> 1) & 3)) << 4) + ((s & 1) << 3) + t4;
        const __half2 ha0 = __hmul2(fp4x2_to_h2_for_scale(s_aq[1][ra0][q_sw]),     hs0);
        const __half2 ha1 = __hmul2(fp4x2_to_h2_for_scale(s_aq[1][ra8][q_sw]),     hs8);
        const __half2 ha2 = __hmul2(fp4x2_to_h2_for_scale(s_aq[1][ra0][q_sw + 4]), hs0);
        const __half2 ha3 = __hmul2(fp4x2_to_h2_for_scale(s_aq[1][ra8][q_sw + 4]), hs8);
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&ha0);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&ha1);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&ha2);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&ha3);
        const int sb_off = (s << 4) + (t4 << 1);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
          const int tok_b = (t << 3) + grp;
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_b[tok_b][sb_off]);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_b[tok_b][sb_off + 8]);
          mma_m16n8k16_f16(fu[4 * t + 0], fu[4 * t + 1], fu[4 * t + 2], fu[4 * t + 3],
                           a0, a1, a2, a3, b0, b1);
        }
      }
      if (k0 + 2 < nb64) __syncthreads();
    }

    const float gs2_0 = s_gs2[ra0], gs2_8 = s_gs2[ra8];
    const float us2_0 = s_us2[ra0], us2_8 = s_us2[ra8];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int tok0 = (t << 3) + (t4 << 1);
      const int tok1 = tok0 + 1;
      if (r0 < inter) {
        if (tok0 < rem) act_f32[static_cast<size_t>(s_e[tok0]) * inter + r0] =
            eval_silu(is_neutr, tbl, fg[4 * t + 0] * gs2_0, &ex, &tl) * (fu[4 * t + 0] * us2_0);
        if (tok1 < rem) act_f32[static_cast<size_t>(s_e[tok1]) * inter + r0] =
            eval_silu(is_neutr, tbl, fg[4 * t + 1] * gs2_0, &ex, &tl) * (fu[4 * t + 1] * us2_0);
      }
      if (r8 < inter) {
        if (tok0 < rem) act_f32[static_cast<size_t>(s_e[tok0]) * inter + r8] =
            eval_silu(is_neutr, tbl, fg[4 * t + 2] * gs2_8, &ex, &tl) * (fu[4 * t + 2] * us2_8);
        if (tok1 < rem) act_f32[static_cast<size_t>(s_e[tok1]) * inter + r8] =
            eval_silu(is_neutr, tbl, fg[4 * t + 3] * gs2_8, &ex, &tl) * (fu[4 * t + 3] * us2_8);
      }
    }
  };

  for (int base = 0; base < cnt; base += 32) {
    const int rem = min(32, cnt - base);
    if (tid < 32) {
      const int idx = (tid < rem) ? (base + tid) : base;
      const int ev = sorted_entry[off + idx];
      s_e[tid] = ev;
      s_tm[tid] = ev / K_exp;
    }
    __syncthreads();
    if (rem <= 8)       run_tiles(std::integral_constant<int, 1>{}, rem);
    else if (rem <= 16) run_tiles(std::integral_constant<int, 2>{}, rem);
    else if (rem <= 24) run_tiles(std::integral_constant<int, 3>{}, rem);
    else                run_tiles(std::integral_constant<int, 4>{}, rem);
    if (base + 32 < cnt) __syncthreads();
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_MOE_MLP);
}

// W4A16 2-Stage cp.async.cg.L2::256B Native FP16 Tensor Core MoE Down Projection!
// K_TILE=128 (29.7 KB static SMEM -> 3 CTAs/SM, 0 bank conflicts!)
template <bool P6 = false>
__global__ __launch_bounds__(256, 3)
void k_moe_down_proj_nvfp4_f16_mma(
    const uint8_t* __restrict__ down_base, int32_t down_rb, int64_t down_exp_bytes,
    const uint8_t* const* __restrict__ grp_down_ptrs,
    const int32_t* __restrict__ d_n_unique,
    const int32_t* __restrict__ grp_eid,
    const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ sorted_entry,
    int32_t hidden, int32_t inter,
    const float* __restrict__ act_f32, float* __restrict__ moe_down_tmp,
    int32_t min_cnt = 5,
    const float* __restrict__ sel_weights = nullptr, int32_t K_exp = 0, float* __restrict__ moe_out_acc = nullptr,
    const float* __restrict__ down_p6_s2 = nullptr, const uint8_t* __restrict__ down_p6_bo = nullptr) {
  const int g = blockIdx.y;
  if (g >= *d_n_unique) return;
  const int r_cta = blockIdx.x * 128;
  if (r_cta >= hidden) return;
  const int cnt = grp_cnt[g];
  if (cnt < min_cnt) return;

  alignas(16) __shared__ uint8_t s_aq[2][128][64];  // 16,384 B (2-stage cp.async, K=128 -> 3 CTAs/SM!)
  __shared__ int32_t s_em[32];
  __shared__ int32_t s_tok[32];
  __shared__ float   s_sw[32];
  alignas(16) __shared__ uint8_t s_as[128][32];     //  4,096 B
  alignas(16) __shared__ __half  s_b[32][136];      //  8,704 B
  __shared__ float s_ds2[128];

  const int off = grp_off[g];
  const int eid = grp_eid[g];
  const uint8_t* d_exp = grp_down_ptrs ? grp_down_ptrs[g] : (down_base + static_cast<size_t>(eid) * down_exp_bytes);

  const int q_rb   = inter >> 1;
  const int s6_rb  = nvfp4_p6_s6_row_bytes(inter);
  const int sc_off = nvfp4_scale_off(inter);
  const int s2_off = nvfp4_s2_off(inter);
  const uint32_t d_bo4 = P6 ? (static_cast<uint32_t>(__ldg(down_p6_bo + eid)) * 0x01010101u) : 0u;
  if (threadIdx.x < 128) {
    if constexpr (P6) {
      s_ds2[threadIdx.x] = __ldg(down_p6_s2 + eid);
    } else {
      const int rg = min(r_cta + static_cast<int>(threadIdx.x), hidden - 1);
      s_ds2[threadIdx.x] = __ldg(reinterpret_cast<const float*>(d_exp + static_cast<size_t>(rg) * down_rb + s2_off));
    }
  }

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const int ra0  = wid * 16 + grp;
  const int ra8  = ra0 + 8;
  const int r0   = r_cta + ra0;
  const int r8   = r0 + 8;

  const int nb64   = inter >> 6;
  const int l_row  = tid >> 2;  // 0..63
  const int l_col  = tid & 3;   // 0..3
  const int sc_row = tid >> 1;  // 0..127
  const int sc_col = tid & 1;   // 0..1
  const int b_ti   = tid >> 5;  // 0..7
  const int b_tj   = tid & 31;  // 0..31
  const int sc_rg  = min(r_cta + sc_row, hidden - 1);
  const uint8_t* d_sc_rp = P6
      ? (d_exp + static_cast<size_t>(hidden) * q_rb + static_cast<size_t>(sc_rg) * s6_rb)
      : (d_exp + static_cast<size_t>(sc_rg) * down_rb + sc_off);

  auto prefetch_stage = [&](int stage, int k0) {
    const int n_sub = (k0 + 2 <= nb64) ? 2 : (nb64 - k0);
    const int eff_rb = P6 ? q_rb : down_rb;
    if (l_col < (n_sub << 1)) {
      #pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int r_loc = (p << 6) + l_row;
        const uint8_t* rp = d_exp + static_cast<size_t>(min(r_cta + r_loc, hidden - 1)) * eff_rb;
        cp_async_cg_16_l2(&s_aq[stage][r_loc][(l_col ^ ((r_loc >> 1) & 3)) << 4], rp + (k0 << 5) + (l_col << 4));
      }
    }
    cp_async_commit();
  };

  auto run_tiles = [&](auto nt_tag, int rem) {
    constexpr int NT = decltype(nt_tag)::value;
    constexpr int M_TILE = NT * 8;
    float fd[NT * 4];
    #pragma unroll
    for (int i = 0; i < NT * 4; ++i) fd[i] = 0.0f;

    if (nb64 > 0) prefetch_stage(0, 0);

    for (int k0 = 0; k0 < nb64; k0 += 2) {
      const int stage = (k0 >> 1) & 1;
      const int next  = stage ^ 1;
      const int n_sub = (k0 + 2 <= nb64) ? 2 : (nb64 - k0);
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
      const bool b_ok = (b_tj < (n_sub << 4));
      #pragma unroll
      for (int to = 0; to < M_TILE; to += 8) {
        const int ti = to + b_ti;
        __half2 h01 = __floats2half2_rn(0.0f, 0.0f);
        __half2 h23 = __floats2half2_rn(0.0f, 0.0f);
        if (ti < rem && b_ok) {
          const float4 fv = __ldg(reinterpret_cast<const float4*>(
              act_f32 + static_cast<size_t>(s_em[ti]) * inter + (k0 << 6) + (b_tj << 2)));
          h01 = __floats2half2_rn(fminf(fmaxf(fv.x, -65000.0f), 65000.0f), fminf(fmaxf(fv.y, -65000.0f), 65000.0f));
          h23 = __floats2half2_rn(fminf(fmaxf(fv.z, -65000.0f), 65000.0f), fminf(fmaxf(fv.w, -65000.0f), 65000.0f));
        }
        reinterpret_cast<__half2*>(&s_b[ti][b_tj << 2])[0] = h01;
        reinterpret_cast<__half2*>(&s_b[ti][b_tj << 2])[1] = h23;
      }
      cp_async_wait<0>();
      __syncthreads();
      if (k0 + 2 < nb64) prefetch_stage(next, k0 + 2);

      const int n_k16 = n_sub << 2;
      const int sc_a_base = ((((k0 & 7) >> 2) ^ ((grp >> 2) & 1)) << 4) + ((k0 & 2) << 2);
      for (int s = 0; s < n_k16; ++s) {
        const int sc_sw = sc_a_base + s;
        const __half2 hs0 = fp8_scale_to_h2_for_fp4(s_as[ra0][sc_sw]);
        const __half2 hs8 = fp8_scale_to_h2_for_fp4(s_as[ra8][sc_sw]);
        const int q_sw  = (((s >> 1) ^ ((grp >> 1) & 3)) << 4) + ((s & 1) << 3) + t4;
        const __half2 ha0 = __hmul2(fp4x2_to_h2_for_scale(s_aq[stage][ra0][q_sw]),     hs0);
        const __half2 ha1 = __hmul2(fp4x2_to_h2_for_scale(s_aq[stage][ra8][q_sw]),     hs8);
        const __half2 ha2 = __hmul2(fp4x2_to_h2_for_scale(s_aq[stage][ra0][q_sw + 4]), hs0);
        const __half2 ha3 = __hmul2(fp4x2_to_h2_for_scale(s_aq[stage][ra8][q_sw + 4]), hs8);
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&ha0);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&ha1);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&ha2);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&ha3);
        const int sb_off = (s << 4) + (t4 << 1);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
          const int tok_b = (t << 3) + grp;
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_b[tok_b][sb_off]);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_b[tok_b][sb_off + 8]);
          mma_m16n8k16_f16(fd[4 * t + 0], fd[4 * t + 1], fd[4 * t + 2], fd[4 * t + 3],
                           a0, a1, a2, a3, b0, b1);
        }
      }
      if (k0 + 2 < nb64) __syncthreads();
    }

    const float ds2_0 = s_ds2[ra0], ds2_8 = s_ds2[ra8];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int tok0 = (t << 3) + (t4 << 1);
      const int tok1 = tok0 + 1;
      if (moe_out_acc != nullptr) {
        const float sw0 = s_sw[tok0], sw1 = s_sw[tok1];
        if (r0 < hidden) {
          if (tok0 < rem) atomicAdd(&moe_out_acc[static_cast<size_t>(s_tok[tok0]) * hidden + r0], fd[4 * t + 0] * (ds2_0 * sw0));
          if (tok1 < rem) atomicAdd(&moe_out_acc[static_cast<size_t>(s_tok[tok1]) * hidden + r0], fd[4 * t + 1] * (ds2_0 * sw1));
        }
        if (r8 < hidden) {
          if (tok0 < rem) atomicAdd(&moe_out_acc[static_cast<size_t>(s_tok[tok0]) * hidden + r8], fd[4 * t + 2] * (ds2_8 * sw0));
          if (tok1 < rem) atomicAdd(&moe_out_acc[static_cast<size_t>(s_tok[tok1]) * hidden + r8], fd[4 * t + 3] * (ds2_8 * sw1));
        }
      } else {
        if (r0 < hidden) {
          if (tok0 < rem) moe_down_tmp[static_cast<size_t>(s_em[tok0]) * hidden + r0] = fd[4 * t + 0] * ds2_0;
          if (tok1 < rem) moe_down_tmp[static_cast<size_t>(s_em[tok1]) * hidden + r0] = fd[4 * t + 1] * ds2_0;
        }
        if (r8 < hidden) {
          if (tok0 < rem) moe_down_tmp[static_cast<size_t>(s_em[tok0]) * hidden + r8] = fd[4 * t + 2] * ds2_8;
          if (tok1 < rem) moe_down_tmp[static_cast<size_t>(s_em[tok1]) * hidden + r8] = fd[4 * t + 3] * ds2_8;
        }
      }
    }
  };

  for (int base = 0; base < cnt; base += 32) {
    const int rem = min(32, cnt - base);
    if (tid < 32) {
      const int idx = (tid < rem) ? (base + tid) : base;
      const int em = sorted_entry[off + idx];
      s_em[tid] = em;
      if (moe_out_acc != nullptr) {
        s_tok[tid] = em / K_exp;
        s_sw[tid] = sel_weights ? __ldg(sel_weights + em) : 1.0f;
      }
    }
    __syncthreads();
    if (rem <= 8)       run_tiles(std::integral_constant<int, 1>{}, rem);
    else if (rem <= 16) run_tiles(std::integral_constant<int, 2>{}, rem);
    else if (rem <= 24) run_tiles(std::integral_constant<int, 3>{}, rem);
    else                run_tiles(std::integral_constant<int, 4>{}, rem);
    if (base + 32 < cnt) __syncthreads();
  }
}

// Fused W4A16 2-Stage cp.async.cg.L2::256B Zero-Bank-Conflict NVFP4 -> Native Blackwell FP16 Tensor Core MMA!
// K_TILE=128 (20..29.7 KB static SMEM -> 3 CTAs/SM for ALL NT=1..4 -> 3x DRAM latency hiding!)
template <int NT, int WARPS = 8, bool P6 = false>
__global__ __launch_bounds__(WARPS * 32, (WARPS == 8) ? 3 : ((WARPS == 4) ? 4 : ((NT >= 5) ? 4 : 6)))
void k_gemm_nvfp4_bf16_mma_t(
    const uint8_t* __restrict__ w_ptr, int32_t rows, int32_t cols, int32_t row_bytes,
    const float* __restrict__ x_f32, int32_t M, float* __restrict__ y, float scale,
    float us2 = 0.0f, uint8_t p6_bo = 0u) {
  constexpr int M_TILE = NT * 8;
  constexpr int R_CTA  = WARPS * 16;
  constexpr int NTHR   = WARPS * 32;
  const int r_cta = blockIdx.x * R_CTA;
  const int m0 = blockIdx.y * M_TILE;
  if (m0 >= M || r_cta >= rows) return;
  const int rem = min(M_TILE, M - m0);

  alignas(16) __shared__ uint8_t s_aq[2][R_CTA][64]; // 16 / 8 / 4 KB (2-stage cp.async, K=128)
  alignas(16) __shared__ uint8_t s_as[R_CTA][32];    //  4 / 2 / 1 KB (32B exact DRAM sector every K=512)
  alignas(16) __shared__ __half  s_b[M_TILE][136];   //  2.18 / 4.35 / 6.53 / 8.70 KB
  __shared__ float s_as2[R_CTA];

  const int q_rb   = cols >> 1;
  const int s6_rb  = nvfp4_p6_s6_row_bytes(cols);
  const int sc_off = nvfp4_scale_off(cols);
  const int s2_off = nvfp4_s2_off(cols);
  const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  if (threadIdx.x < R_CTA) {
    if (P6 || us2 > 0.0f) {
      s_as2[threadIdx.x] = us2 * scale;
    } else {
      const int rg = min(r_cta + static_cast<int>(threadIdx.x), rows - 1);
      s_as2[threadIdx.x] = __ldg(reinterpret_cast<const float*>(w_ptr + static_cast<size_t>(rg) * row_bytes + s2_off)) * scale;
    }
  }

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const int ra0  = wid * 16 + grp;
  const int ra8  = ra0 + 8;
  const int r0   = r_cta + ra0;
  const int r8   = r_cta + ra8;

  const int l_row  = tid >> 2;  // 0 .. R_CTA/2 - 1 (2 passes -> R_CTA rows!)
  const int l_col  = tid & 3;   // 0..3  (4 x uint4 = 64B = 2 exact 32B sectors!)
  const int sc_row = tid >> 1;  // 0 .. R_CTA - 1 (all R_CTA rows in 1 pass!)
  const int sc_col = tid & 1;   // 0..1   (2 x uint4 = 32B exact DRAM sector!)
  const int nb64   = cols >> 6;
  const int sc_rg  = min(r_cta + sc_row, rows - 1);
  const uint8_t* sc_rp = P6
      ? (w_ptr + static_cast<size_t>(rows) * q_rb + static_cast<size_t>(sc_rg) * s6_rb)
      : (w_ptr + static_cast<size_t>(sc_rg) * row_bytes + sc_off);

  auto prefetch_stage = [&](int stage, int k0) {
    const int n_sub = (k0 + 2 <= nb64) ? 2 : (nb64 - k0);
    const int eff_rb = P6 ? q_rb : row_bytes;
    if (l_col < (n_sub << 1)) {
      #pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int r_loc = p * (R_CTA >> 1) + l_row;
        const uint8_t* rp = w_ptr + static_cast<size_t>(min(r_cta + r_loc, rows - 1)) * eff_rb;
        cp_async_cg_16_l2(&s_aq[stage][r_loc][(l_col ^ ((r_loc >> 1) & 3)) << 4], rp + (k0 << 5) + (l_col << 4));
      }
    }
    cp_async_commit();
  };

  float acc[NT * 4];
  #pragma unroll
  for (int i = 0; i < NT * 4; ++i) acc[i] = 0.0f;

  if (nb64 > 0) prefetch_stage(0, 0);

  for (int k0 = 0; k0 < nb64; k0 += 2) {
    const int stage = (k0 >> 1) & 1;
    const int next  = stage ^ 1;
    const int n_sub = (k0 + 2 <= nb64) ? 2 : (nb64 - k0);
    // Load 32B exact-sector scales every K=512 + activation tile k0 while s_aq cp.async is completing!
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
    const int b_lim = n_sub << 4;
    #pragma unroll
    for (int idx = tid; idx < M_TILE * 32; idx += NTHR) {
      const int ti   = idx >> 5;
      const int b_tj = idx & 31;
      __half2 h01 = __floats2half2_rn(0.0f, 0.0f);
      __half2 h23 = __floats2half2_rn(0.0f, 0.0f);
      if (ti < rem && b_tj < b_lim) {
        const float4 fv = __ldg(reinterpret_cast<const float4*>(
            x_f32 + static_cast<size_t>(m0 + ti) * cols + (k0 << 6) + (b_tj << 2)));
        h01 = __floats2half2_rn(fminf(fmaxf(fv.x, -65000.0f), 65000.0f), fminf(fmaxf(fv.y, -65000.0f), 65000.0f));
        h23 = __floats2half2_rn(fminf(fmaxf(fv.z, -65000.0f), 65000.0f), fminf(fmaxf(fv.w, -65000.0f), 65000.0f));
      }
      reinterpret_cast<__half2*>(&s_b[ti][b_tj << 2])[0] = h01;
      reinterpret_cast<__half2*>(&s_b[ti][b_tj << 2])[1] = h23;
    }
    cp_async_wait<0>();
    __syncthreads();
    if (k0 + 2 < nb64) prefetch_stage(next, k0 + 2);

    // Up to 8x K=16 Native Blackwell FP4->FP16x2 + FP16 Tensor Core MMA sub-steps (0 bank conflicts!)
    const int n_k16 = n_sub << 2;
    const int sc_a_base = ((((k0 & 7) >> 2) ^ ((grp >> 2) & 1)) << 4) + ((k0 & 2) << 2);
    for (int s = 0; s < n_k16; ++s) {
      const __half2 hs0 = fp8_scale_to_h2_for_fp4(s_as[ra0][sc_a_base + s]);
      const __half2 hs8 = fp8_scale_to_h2_for_fp4(s_as[ra8][sc_a_base + s]);
      const int q_sw  = (((s >> 1) ^ ((grp >> 1) & 3)) << 4) + ((s & 1) << 3) + t4;
      const __half2 ha0 = __hmul2(fp4x2_to_h2_for_scale(s_aq[stage][ra0][q_sw]),     hs0);
      const __half2 ha1 = __hmul2(fp4x2_to_h2_for_scale(s_aq[stage][ra8][q_sw]),     hs8);
      const __half2 ha2 = __hmul2(fp4x2_to_h2_for_scale(s_aq[stage][ra0][q_sw + 4]), hs0);
      const __half2 ha3 = __hmul2(fp4x2_to_h2_for_scale(s_aq[stage][ra8][q_sw + 4]), hs8);
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&ha0);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&ha1);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&ha2);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&ha3);
      const int sb_off = (s << 4) + (t4 << 1);
      #pragma unroll
      for (int t = 0; t < NT; ++t) {
        const int tok_b = (t << 3) + grp;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_b[tok_b][sb_off]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_b[tok_b][sb_off + 8]);
        mma_m16n8k16_f16(acc[4 * t + 0], acc[4 * t + 1], acc[4 * t + 2], acc[4 * t + 3],
                         a0, a1, a2, a3, b0, b1);
      }
    }
    if (k0 + 2 < nb64) __syncthreads();
  }

  const float ws2_0 = s_as2[ra0];
  const float ws2_8 = s_as2[ra8];
  #pragma unroll
  for (int t = 0; t < NT; ++t) {
    const int tok0 = (t << 3) + (t4 << 1);
    const int tok1 = tok0 + 1;
    if (r0 < rows) {
      if (tok0 < rem) y[static_cast<size_t>(m0 + tok0) * rows + r0] = acc[4 * t + 0] * ws2_0;
      if (tok1 < rem) y[static_cast<size_t>(m0 + tok1) * rows + r0] = acc[4 * t + 1] * ws2_0;
    }
    if (r8 < rows) {
      if (tok0 < rem) y[static_cast<size_t>(m0 + tok0) * rows + r8] = acc[4 * t + 2] * ws2_8;
      if (tok1 < rem) y[static_cast<size_t>(m0 + tok1) * rows + r8] = acc[4 * t + 3] * ws2_8;
    }
  }
}

// =============================================================================
// V12.7 Fused Multi-Matrix (1..4) W4A16 FP16-Input K=256 NVFP4 MMA (128B full-line cp.async!)
//   - Fuses GDN (qkv+gate+beta+alpha -> 1 launch!), ATTN (q+k+v -> 1 launch!), and fast ssm_out/attn_o/shexp_dn!
//   - Pre-converted __half x_h eliminates 80..258x redundant FP32->FP16 conversions + NT=5 eliminates gy=2 at M=40!
// =============================================================================
template <int NT, int WARPS = 4, bool P6 = false, bool HALF_R = false>
__global__ __launch_bounds__(WARPS * 32, (WARPS == 8) ? 2 : ((WARPS == 4) ? 3 : ((WARPS == 2) ? ((NT == 1) ? 7 : 6) : 8)))
void k_gemm_multi_nvfp4_f16in_t(
    const uint8_t* __restrict__ w0, int32_t r0_tot, int32_t rb0, float* __restrict__ y0,
    const uint8_t* __restrict__ w1, int32_t r1_tot, int32_t rb1, float* __restrict__ y1,
    const uint8_t* __restrict__ w2, int32_t r2_tot, int32_t rb2, float* __restrict__ y2,
    const uint8_t* __restrict__ w3, int32_t r3_tot, int32_t rb3, float* __restrict__ y3,
    int32_t cols, const __half* __restrict__ x_h, int32_t M, float scale,
    float us2_0 = 0.0f, float us2_1 = 0.0f, float us2_2 = 0.0f, float us2_3 = 0.0f,
    uint8_t p6_act0 = 0u, uint8_t p6_bo0 = 0u,
    uint8_t p6_act1 = 0u, uint8_t p6_bo1 = 0u,
    uint8_t p6_act2 = 0u, uint8_t p6_bo2 = 0u,
    uint8_t p6_act3 = 0u, uint8_t p6_bo3 = 0u, uint8_t moe_ef = 0u) {
  static_assert(!HALF_R || WARPS == 1, "HALF_R requires WARPS == 1");
  constexpr int M_TILE = NT * 8;
  constexpr int R_CTA  = HALF_R ? 8 : (WARPS * 16);
  constexpr int NTHR   = WARPS * 32;
  constexpr int L_ROWS = WARPS * 4;
  const int b0 = (r0_tot + R_CTA - 1) / R_CTA;
  const int b1 = w1 ? ((r1_tot + R_CTA - 1) / R_CTA) : 0;
  const int b2 = w2 ? ((r2_tot + R_CTA - 1) / R_CTA) : 0;
  const int b3 = w3 ? ((r3_tot + R_CTA - 1) / R_CTA) : 0;
  const int bx = static_cast<int>(blockIdx.x);
  const uint8_t* w_ptr = nullptr;
  float* y = nullptr;
  int32_t rows = 0, row_bytes = 0, r_cta = 0;
  float us2 = 0.0f;
  uint8_t p6_act = 0u, p6_bo = 0u;
  if (bx < b0)                { w_ptr = w0; rows = r0_tot; row_bytes = rb0; y = y0; r_cta = bx * R_CTA; us2 = us2_0; p6_act = p6_act0; p6_bo = p6_bo0; }
  else if (bx < b0 + b1)      { w_ptr = w1; rows = r1_tot; row_bytes = rb1; y = y1; r_cta = (bx - b0) * R_CTA; us2 = us2_1; p6_act = p6_act1; p6_bo = p6_bo1; }
  else if (bx < b0 + b1 + b2) { w_ptr = w2; rows = r2_tot; row_bytes = rb2; y = y2; r_cta = (bx - b0 - b1) * R_CTA; us2 = us2_2; p6_act = p6_act2; p6_bo = p6_bo2; }
  else if (bx < b0 + b1 + b2 + b3) { w_ptr = w3; rows = r3_tot; row_bytes = rb3; y = y3; r_cta = (bx - b0 - b1 - b2) * R_CTA; us2 = us2_3; p6_act = p6_act3; p6_bo = p6_bo3; }
  else return;

  const int m0 = static_cast<int>(blockIdx.y) * M_TILE;
  if (m0 >= M || r_cta >= rows) return;
  const int rem = min(M_TILE, M - m0);

  alignas(16) __shared__ uint8_t s_aq[2][R_CTA][128];
  alignas(16) __shared__ uint8_t s_as[R_CTA][32];
  alignas(16) __shared__ __half  s_b[M_TILE][264];
  __shared__ float s_as2[R_CTA];

  const int tid    = threadIdx.x;
  const int wid    = tid >> 5;
  const int lane   = tid & 31;
  const int grp    = lane >> 2;
  const int t4     = lane & 3;
  const int ra0    = wid * 16 + grp;
  const int ra8    = ra0 + 8;
  const int gr0    = r_cta + ra0;
  const int gr8    = r_cta + ra8;

  const int q_rb   = cols >> 1;
  const int s6_rb  = nvfp4_p6_s6_row_bytes(cols);
  const int sc_off = nvfp4_scale_off(cols);
  const int s2_off = nvfp4_s2_off(cols);
  const bool mat_p6  = P6 && (p6_act != 0u);
  const uint32_t bo4 = mat_p6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  if (tid < R_CTA) {
    if (mat_p6 || us2 > 0.0f) {
      s_as2[tid] = us2 * scale;
    } else {
      const int rg = min(r_cta + tid, rows - 1);
      s_as2[tid] = __ldg(reinterpret_cast<const float*>(w_ptr + static_cast<size_t>(rg) * row_bytes + s2_off)) * scale;
    }
  }

  const int nb64   = cols >> 6;
  const int l_row  = tid >> 3;
  const int l_col  = tid & 7;
  const int sc_row = tid >> 1;
  const int sc_col = tid & 1;
  const int sc_rg  = min(r_cta + sc_row, rows - 1);
  const uint8_t* sc_rp = mat_p6
      ? (w_ptr + static_cast<size_t>(rows) * q_rb + static_cast<size_t>(sc_rg) * s6_rb)
      : (w_ptr + static_cast<size_t>(sc_rg) * row_bytes + sc_off);

  auto prefetch_stage = [&](int stage, int k0) {
    const int n_sub = min(4, nb64 - k0);
    const int eff_rb = mat_p6 ? q_rb : row_bytes;
    if (l_col < (n_sub << 1)) {
      // Optional L2::evict_first (STRATA_DENSE_EVICT_FIRST=1); default plain cp.async.cg.L2::256B.
      const uint64_t pol = (cols >= 512 && ((k0 & 4) != 0 || k0 + 4 >= nb64) && moe_ef != 0u)
          ? strata_l2_evict_first_policy() : 0ULL;
      if (pol != 0ULL) {
        #pragma unroll
        for (int ro = 0; ro < R_CTA; ro += L_ROWS) {
          const int r_loc = ro + l_row;
          const uint8_t* rp = w_ptr + static_cast<size_t>(min(r_cta + r_loc, rows - 1)) * eff_rb;
          cp_async_cg_16_moe_ef(&s_aq[stage][r_loc][(l_col ^ (r_loc & 7)) << 4], rp + (k0 << 5) + (l_col << 4), pol);
        }
      } else {
        #pragma unroll
        for (int ro = 0; ro < R_CTA; ro += L_ROWS) {
          const int r_loc = ro + l_row;
          const uint8_t* rp = w_ptr + static_cast<size_t>(min(r_cta + r_loc, rows - 1)) * eff_rb;
          cp_async_cg_16_l2(&s_aq[stage][r_loc][(l_col ^ (r_loc & 7)) << 4], rp + (k0 << 5) + (l_col << 4));
        }
      }
    }
    cp_async_commit();
  };

  float acc[NT * 4];
  #pragma unroll
  for (int i = 0; i < NT * 4; ++i) acc[i] = 0.0f;
  if (nb64 > 0) prefetch_stage(0, 0);

  for (int k0 = 0; k0 < nb64; k0 += 4) {
    const int stage = (k0 >> 2) & 1;
    const int next  = stage ^ 1;
    const int n_sub = min(4, nb64 - k0);
    const bool has_next = (k0 + 4 < nb64);
    if (has_next) prefetch_stage(next, k0 + 4);
    if ((k0 & 7) == 0) {
      const int n_sc_u4 = (min(8, nb64 - k0) + 3) >> 2;
      const bool p6_u2_ok = mat_p6 && n_sc_u4 == 2 && ((s6_rb & 7) == 0) &&
                            ((cols & 511) == 0) &&
                            ((reinterpret_cast<uintptr_t>(w_ptr) & 7u) == 0u);
      if (p6_u2_ok) {
        const uint8_t* const s6_base = w_ptr + static_cast<size_t>(rows) * q_rb + k0 * 3;
        const int c_s  = lane & 3;
        const int grp4 = lane & ~3;
        // Coalesced 4-lane uint2 + __shfl_sync P6 scale unpack (1 LDG.E.64/8 rows vs 3 unaligned LDG.E.32!).
        #pragma unroll
        for (int r_off = wid * 8; r_off < R_CTA; r_off += WARPS * 8) {
          const int r_s = r_off + (lane >> 2);
          const uint2 w = (r_s < R_CTA && c_s < 3)
              ? __ldg(reinterpret_cast<const uint2*>(
                    s6_base + static_cast<size_t>(min(r_cta + r_s, rows - 1)) * s6_rb) + c_s)
              : make_uint2(0u, 0u);
          const uint32_t a0 = __shfl_sync(0xFFFFFFFFu, w.x, grp4 + 0);
          const uint32_t a1 = __shfl_sync(0xFFFFFFFFu, w.y, grp4 + 0);
          const uint32_t a2 = __shfl_sync(0xFFFFFFFFu, w.x, grp4 + 1);
          const uint32_t b0 = __shfl_sync(0xFFFFFFFFu, w.y, grp4 + 1);
          const uint32_t b1 = __shfl_sync(0xFFFFFFFFu, w.x, grp4 + 2);
          const uint32_t b2 = __shfl_sync(0xFFFFFFFFu, w.y, grp4 + 2);
          if (r_s < R_CTA) {
            if (c_s == 0) {
              reinterpret_cast<uint4*>(s_as[r_s])[0 ^ ((r_s >> 2) & 1)] =
                  nvfp4_p6_unpack16(a0, a1, a2, bo4);
            } else if (c_s == 1) {
              reinterpret_cast<uint4*>(s_as[r_s])[1 ^ ((r_s >> 2) & 1)] =
                  nvfp4_p6_unpack16(b0, b1, b2, bo4);
            }
          }
        }
      } else if (sc_row < R_CTA && sc_col < n_sc_u4) {
        if (mat_p6) {
          const uint32_t* sp3 = reinterpret_cast<const uint32_t*>(sc_rp + k0 * 3 + sc_col * 12);
          reinterpret_cast<uint4*>(s_as[sc_row])[sc_col ^ ((sc_row >> 2) & 1)] =
              nvfp4_p6_unpack16(__ldg(sp3), __ldg(sp3 + 1), __ldg(sp3 + 2), bo4);
        } else {
          reinterpret_cast<uint4*>(s_as[sc_row])[sc_col ^ ((sc_row >> 2) & 1)] =
              ldg_cs_u4(reinterpret_cast<const uint4*>(sc_rp + (k0 << 2)) + sc_col);
        }
      }
    }
    const int b_lim_u4 = n_sub << 3;
    // [M9-1A] Weight tile-0 prefetch & s_as scale fetch overlap with upstream kernel tail via PDL!
    if (k0 == 0) strata_pdl_wait();
    #pragma unroll
    for (int idx = tid; idx < M_TILE * 32; idx += NTHR) {
      const int ti   = idx >> 5;
      const int b_tj = idx & 31;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (ti < rem && b_tj < b_lim_u4) {
        v = __ldg(reinterpret_cast<const uint4*>(
            x_h + static_cast<size_t>(m0 + ti) * cols + (k0 << 6) + (b_tj << 3)));
      }
      reinterpret_cast<uint4*>(&s_b[ti][b_tj << 3])[0] = v;
    }
    if (has_next) cp_async_wait<1>();
    else          cp_async_wait<0>();
    __syncthreads();

    const int n_k16 = n_sub << 2;
    const int sc_a_base = (((k0 >> 2) & 1) ^ ((grp >> 2) & 1)) << 4;
    auto exec_k16 = [&](int s) {
      const __half2 hs0 = fp8_scale_to_h2_for_fp4(s_as[ra0][sc_a_base + s]);
      const int q_sw = ((((s >> 1) ^ (grp & 7)) << 4) + ((s & 1) << 3) + t4);
      const __half2 ha0 = __hmul2(fp4x2_to_h2_for_scale(s_aq[stage][ra0][q_sw]),     hs0);
      const __half2 ha2 = __hmul2(fp4x2_to_h2_for_scale(s_aq[stage][ra0][q_sw + 4]), hs0);
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&ha0);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&ha2);
      uint32_t a1 = a0;
      uint32_t a3 = a2;
      if constexpr (!HALF_R) {
        const __half2 hs8 = fp8_scale_to_h2_for_fp4(s_as[ra8][sc_a_base + s]);
        const __half2 ha1 = __hmul2(fp4x2_to_h2_for_scale(s_aq[stage][ra8][q_sw]),     hs8);
        const __half2 ha3 = __hmul2(fp4x2_to_h2_for_scale(s_aq[stage][ra8][q_sw + 4]), hs8);
        a1 = *reinterpret_cast<const uint32_t*>(&ha1);
        a3 = *reinterpret_cast<const uint32_t*>(&ha3);
      }
      const int sb_off = (s << 4) + (t4 << 1);
      #pragma unroll
      for (int t = 0; t < NT; ++t) {
        const int tok_b = (t << 3) + grp;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_b[tok_b][sb_off]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_b[tok_b][sb_off + 8]);
        mma_m16n8k16_f16(acc[4 * t + 0], acc[4 * t + 1], acc[4 * t + 2], acc[4 * t + 3],
                         a0, a1, a2, a3, b0, b1);
      }
    };
    if (n_sub == 4) {
      if constexpr (NT == 1) {
        #pragma unroll
        for (int s = 0; s < 16; ++s) exec_k16(s);
      } else {
        #pragma unroll 4
        for (int s = 0; s < 16; ++s) exec_k16(s);
      }
    } else {
      for (int s = 0; s < n_k16; ++s) exec_k16(s);
    }
    if (k0 + 4 < nb64) __syncthreads();
  }

  const float ws2_0 = s_as2[ra0];
  strata_pdl_launch_dependents();
  #pragma unroll
  for (int t = 0; t < NT; ++t) {
    const int tok0 = (t << 3) + (t4 << 1);
    const int tok1 = tok0 + 1;
    if (gr0 < rows) {
      if (tok0 < rem) y[static_cast<size_t>(m0 + tok0) * rows + gr0] = acc[4 * t + 0] * ws2_0;
      if (tok1 < rem) y[static_cast<size_t>(m0 + tok1) * rows + gr0] = acc[4 * t + 1] * ws2_0;
    }
    if constexpr (!HALF_R) {
      const float ws2_8 = s_as2[ra8];
      if (gr8 < rows) {
        if (tok0 < rem) y[static_cast<size_t>(m0 + tok0) * rows + gr8] = acc[4 * t + 2] * ws2_8;
        if (tok1 < rem) y[static_cast<size_t>(m0 + tok1) * rows + gr8] = acc[4 * t + 3] * ws2_8;
      }
    }
  }
}

// 4-Warp Cooperative K-Split R<=8 NVFP4 (Planar-P6 or per-row s2) W4A16 FP16-Input MMA for M<=16 (NT in {1, 2}).
// Balanced exact-row grid eliminates wave tails (e.g. 340 CTAs on 170 SMs, 328 on 82 SMs, 256 on 128 SMs).
// Double-buffered s_aq/s_as/s_b (11,024-11,040 B at NT=1; 19,728-19,744 B at NT=2), async cp.async.ca_16_z s_b
// prefetch overlapped with MMA, coalesced uint2+__shfl_sync P6 / uint4 non-P6 scale loads, 1 __syncthreads()/step,
// deterministic wid=0..3 FP32 reduction. Safe for cols >= 512 && (cols & 255) == 0.
template <bool P6, int NT, bool USE_PDL = true>
__global__ __launch_bounds__(128, (NT == 1) ? 6 : 4)
void k_gemm_nvfp4_f16in_r8_ks4_t(
    const uint8_t* __restrict__ w_ptr, int32_t rows, int32_t cols, int32_t row_bytes,
    float* __restrict__ y, const __half* __restrict__ x_h, int32_t M,
    float scale, float us2, uint8_t p6_bo, uint8_t moe_ef = 0u) {
  static_assert(NT == 1 || NT == 2, "k_gemm_nvfp4_f16in_r8_ks4_t supports NT in {1, 2}");
  constexpr int M_TILE = NT * 8;
  const int G      = static_cast<int>(gridDim.x);
  const int base_r = rows / G;
  const int rem_r  = rows - base_r * G;
  const int bx     = static_cast<int>(blockIdx.x);
  const int r_rows = (base_r == 8 && rem_r == 0) ? 8 : (base_r + ((bx < rem_r) ? 1 : 0));
  const int r_cta  = (base_r == 8 && rem_r == 0) ? (bx * 8) : (bx * base_r + ((bx < rem_r) ? bx : rem_r));
  if (r_rows <= 0 || r_cta >= rows) return;

  alignas(16) __shared__ union {
    uint8_t s_aq[2][8][128];          //  2,048 B (double-buffered 8 rows x 128B full cache line -> 1 sync/step)
    float   s_red[4][M_TILE][9];      //  1,152 B (NT=1) / 2,304 B (NT=2) fixed-order 4-warp FP32 reduction
  } buf;
  alignas(16) __shared__ uint8_t s_as[2][8][32];        //    512 B (double-buffered 8 rows x 8 nb64 scales)
  alignas(16) __shared__ __half  s_b[2][M_TILE][264];   //  8,448 B (NT=1) / 16,896 B (NT=2)
  alignas(16) __shared__ float   s_as2[P6 ? 1 : 8];     //     16 B (P6) / 32 B (!P6)

  const int tid    = threadIdx.x;
  const int wid    = tid >> 5;
  const int lane   = tid & 31;
  const int grp    = lane >> 2;
  const int t4     = lane & 3;
  const int gr0    = r_cta + grp;
  const int q_rb   = cols >> 1;
  const int eff_rb = P6 ? q_rb : row_bytes;
  const int s6_rb  = nvfp4_p6_s6_row_bytes(cols);
  const int sc_off = nvfp4_scale_off(cols);
  const int s2_off = nvfp4_s2_off(cols);
  const int nb64   = cols >> 6;   // cols % 256 == 0 => exact multiple of 4!

  const float us2_scale = us2 * scale;
  const uint32_t bo4    = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const int l_row       = tid >> 3;   // 0..7 when tid < 64
  const int l_col       = tid & 7;    // 0..7 (8 x uint4 = 128B full cache line)
  const uint64_t ef_pol = (moe_ef != 0u) ? strata_l2_evict_first_policy() : 0ULL;
  (void)q_rb; (void)s6_rb; (void)sc_off; (void)s2_off; (void)bo4; (void)p6_bo; (void)row_bytes;

  auto prefetch_aq = [&](int st, int k0) {
    if (tid < 64 && l_row < r_rows) {
      const uint8_t* rp = w_ptr + static_cast<size_t>(r_cta + l_row) * eff_rb;
      void* sm_dst = &buf.s_aq[st][l_row][(l_col ^ (l_row & 7)) << 4];
      const void* gm_src = rp + (k0 << 5) + (l_col << 4);
      const uint64_t pol = ((k0 & 4) != 0) ? ef_pol : 0ULL;
      if (pol != 0ULL) cp_async_cg_16_moe_ef(sm_dst, gm_src, pol);
      else             cp_async_cg_16_l2(sm_dst, gm_src);
    }
  };
  auto prefetch_sb = [&](int st, int k0) {
    #pragma unroll
    for (int idx = tid; idx < M_TILE * 32; idx += 128) {
      const int ti   = idx >> 5;
      const int b_tj = idx & 31;
      const bool ok  = (ti < M);
      const void* src = ok ? (x_h + static_cast<size_t>(ti) * cols + (k0 << 6) + (b_tj << 3)) : x_h;
      cp_async_ca_16_z(&s_b[st][ti][b_tj << 3], src, ok ? 16 : 0);
    }
  };
  auto unpack_s_as = [&](int sc_buf, int k0) {
    if (wid == 0) {
      const int n_sc_u4 = (min(8, nb64 - k0) + 3) >> 2;
      if constexpr (P6) {
        const bool p6_u2_ok = (n_sc_u4 == 2) && ((s6_rb & 7) == 0) &&
                              ((cols & 511) == 0) &&
                              ((reinterpret_cast<uintptr_t>(w_ptr) & 7u) == 0u);
        if (p6_u2_ok) {
          const int r_s  = lane >> 2;
          const int c_s  = lane & 3;
          const uint2* sp2 = reinterpret_cast<const uint2*>(
              w_ptr + static_cast<size_t>(rows) * q_rb +
              static_cast<size_t>(min(r_cta + r_s, rows - 1)) * s6_rb + k0 * 3);
          const uint2 w = (r_s < r_rows && c_s < 3) ? __ldg(sp2 + c_s) : make_uint2(0u, 0u);
          const int grp4 = lane & ~3;
          const uint32_t a0 = __shfl_sync(0xFFFFFFFFu, w.x, grp4 + 0);
          const uint32_t a1 = __shfl_sync(0xFFFFFFFFu, w.y, grp4 + 0);
          const uint32_t a2 = __shfl_sync(0xFFFFFFFFu, w.x, grp4 + 1);
          const uint32_t b0 = __shfl_sync(0xFFFFFFFFu, w.y, grp4 + 1);
          const uint32_t b1 = __shfl_sync(0xFFFFFFFFu, w.x, grp4 + 2);
          const uint32_t b2 = __shfl_sync(0xFFFFFFFFu, w.y, grp4 + 2);
          if (r_s < r_rows) {
            if (c_s == 0) {
              reinterpret_cast<uint4*>(s_as[sc_buf][r_s])[0 ^ ((r_s >> 2) & 1)] =
                  nvfp4_p6_unpack16(a0, a1, a2, bo4);
            } else if (c_s == 1) {
              reinterpret_cast<uint4*>(s_as[sc_buf][r_s])[1 ^ ((r_s >> 2) & 1)] =
                  nvfp4_p6_unpack16(b0, b1, b2, bo4);
            }
          }
        } else {
          const int r_s = lane >> 1;
          const int c_s = lane & 1;
          if (r_s < r_rows && c_s < n_sc_u4) {
            const uint32_t* sp3 = reinterpret_cast<const uint32_t*>(
                w_ptr + static_cast<size_t>(rows) * q_rb +
                static_cast<size_t>(r_cta + r_s) * s6_rb + k0 * 3 + c_s * 12);
            reinterpret_cast<uint4*>(s_as[sc_buf][r_s])[c_s ^ ((r_s >> 2) & 1)] =
                nvfp4_p6_unpack16(__ldg(sp3), __ldg(sp3 + 1), __ldg(sp3 + 2), bo4);
          }
        }
      } else {
        const int r_s = lane >> 1;
        const int c_s = lane & 1;
        if (r_s < r_rows && c_s < n_sc_u4) {
          const uint4* sp4 = reinterpret_cast<const uint4*>(
              w_ptr + static_cast<size_t>(r_cta + r_s) * row_bytes + sc_off + (k0 << 2));
          reinterpret_cast<uint4*>(s_as[sc_buf][r_s])[c_s ^ ((r_s >> 2) & 1)] =
              ldg_cs_u4(sp4 + c_s);
        }
      }
    }
  };

  float acc[NT * 4];
  #pragma unroll
  for (int i = 0; i < NT * 4; ++i) acc[i] = 0.0f;
  if (nb64 > 0) {
    prefetch_aq(0, 0);
    unpack_s_as(0, 0);
  }
  if constexpr (!P6) {
    if (tid < r_rows) {
      if (us2 > 0.0f) {
        s_as2[tid] = us2_scale;
      } else {
        const int rg = r_cta + tid;
        s_as2[tid] = __ldg(reinterpret_cast<const float*>(
            w_ptr + static_cast<size_t>(rg) * row_bytes + s2_off)) * scale;
      }
    }
  }
  if constexpr (USE_PDL) strata_pdl_wait();
  if (nb64 > 0) {
    prefetch_sb(0, 0);
    cp_async_commit_v9();
  }

  int st = 0;
  for (int k0 = 0; k0 < nb64; k0 += 4) {
    const int sc_buf   = (k0 >> 3) & 1;
    const bool has_nxt = (k0 + 4 < nb64);
    cp_async_wait_v9<0>();
    __syncthreads();
    if (has_nxt) {
      prefetch_aq(st ^ 1, k0 + 4);
      prefetch_sb(st ^ 1, k0 + 4);
      cp_async_commit_v9();
      if (((k0 + 4) & 7) == 0) unpack_s_as(sc_buf ^ 1, k0 + 4);
    }

    const int sc_a_base = (((k0 >> 2) & 1) ^ ((grp >> 2) & 1)) << 4;
    const int s_base    = wid << 2;
    #pragma unroll
    for (int ls = 0; ls < 4; ++ls) {
      const int s = s_base + ls;
      const __half2 hs0 = fp8_scale_to_h2_for_fp4(s_as[sc_buf][grp][sc_a_base + s]);
      const int q_sw = (((s >> 1) ^ grp) << 4) + ((s & 1) << 3) + t4;
      const __half2 ha0 = __hmul2(fp4x2_to_h2_for_scale(buf.s_aq[st][grp][q_sw]),     hs0);
      const __half2 ha2 = __hmul2(fp4x2_to_h2_for_scale(buf.s_aq[st][grp][q_sw + 4]), hs0);
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&ha0);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&ha2);
      const int sb_off = (s << 4) + (t4 << 1);
      #pragma unroll
      for (int t = 0; t < NT; ++t) {
        const int tok_b = (t << 3) + grp;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_b[st][tok_b][sb_off]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_b[st][tok_b][sb_off + 8]);
        mma_m16n8k16_f16(acc[4 * t + 0], acc[4 * t + 1], acc[4 * t + 2], acc[4 * t + 3],
                         a0, a0, a2, a2, b0, b1);
      }
    }
    st ^= 1;
  }

  __syncthreads();
  #pragma unroll
  for (int t = 0; t < NT; ++t) {
    const int tok0 = (t << 3) + (t4 << 1);
    const int tok1 = tok0 + 1;
    buf.s_red[wid][tok0][grp] = acc[4 * t + 0];
    buf.s_red[wid][tok1][grp] = acc[4 * t + 1];
  }
  __syncthreads();
  if constexpr (USE_PDL) strata_pdl_launch_dependents();
  if (wid == 0 && grp < r_rows && gr0 < rows) {
    const float ws2 = P6 ? us2_scale : s_as2[grp];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int tok0 = (t << 3) + (t4 << 1);
      const int tok1 = tok0 + 1;
      if (tok0 < M) {
        const float s0 = (buf.s_red[0][tok0][grp] + buf.s_red[1][tok0][grp]) +
                         (buf.s_red[2][tok0][grp] + buf.s_red[3][tok0][grp]);
        y[static_cast<size_t>(tok0) * rows + gr0] = s0 * ws2;
      }
      if (tok1 < M) {
        const float s1 = (buf.s_red[0][tok1][grp] + buf.s_red[1][tok1][grp]) +
                         (buf.s_red[2][tok1][grp] + buf.s_red[3][tok1][grp]);
        y[static_cast<size_t>(tok1) * rows + gr0] = s1 * ws2;
      }
    }
  }
}

// 4-Warp Cooperative K-Split R=16 Multi-Matrix (1..4) NVFP4 (Planar-P6 or per-row s2) W4A16 FP16-Input MMA for M<=16.
// 13,584-13,632 B SMEM (NT=1) / 22,288-22,336 B SMEM (NT=2), async cp.async.ca_16_z s_b prefetch,
// coalesced uint2+__shfl_sync P6 / uint4 non-P6 scale loads, 1 __syncthreads()/step, deterministic reduction.
template <bool P6, int NT, bool MIXED_P6 = false>
__global__ __launch_bounds__(128, (NT == 1) ? 6 : 4)
void k_gemm_multi_nvfp4_f16in_r16_ks4_t(
    const uint8_t* __restrict__ w0, int32_t r0_tot, int32_t rb0, float* __restrict__ y0,
    const uint8_t* __restrict__ w1, int32_t r1_tot, int32_t rb1, float* __restrict__ y1,
    const uint8_t* __restrict__ w2, int32_t r2_tot, int32_t rb2, float* __restrict__ y2,
    const uint8_t* __restrict__ w3, int32_t r3_tot, int32_t rb3, float* __restrict__ y3,
    int32_t cols, const __half* __restrict__ x_h, int32_t M, float scale,
    float us2_0, float us2_1, float us2_2, float us2_3,
    uint8_t p6_bo0, uint8_t p6_bo1, uint8_t p6_bo2, uint8_t p6_bo3, uint8_t moe_ef = 0u,
    uint8_t p6_a0 = 1u, uint8_t p6_a1 = 1u, uint8_t p6_a2 = 1u, uint8_t p6_a3 = 1u) {
  static_assert(NT == 1 || NT == 2, "k_gemm_multi_nvfp4_f16in_r16_ks4_t supports NT in {1, 2}");
  constexpr int M_TILE = NT * 8;
  const int b0 = (r0_tot + 15) >> 4;
  const int b1 = w1 ? ((r1_tot + 15) >> 4) : 0;
  const int b2 = w2 ? ((r2_tot + 15) >> 4) : 0;
  const int b3 = w3 ? ((r3_tot + 15) >> 4) : 0;
  const int bx = static_cast<int>(blockIdx.x);
  const uint8_t* w_ptr = nullptr;
  float* y = nullptr;
  int32_t rows = 0, row_bytes = 0, r_cta = 0;
  float us2 = 0.0f;
  uint8_t p6_bo = 0u;
  uint8_t p6_act = 0u;
  if (bx < b0)                     { w_ptr = w0; rows = r0_tot; row_bytes = rb0; y = y0; r_cta = bx << 4;                  us2 = us2_0; p6_bo = p6_bo0; p6_act = p6_a0; }
  else if (bx < b0 + b1)           { w_ptr = w1; rows = r1_tot; row_bytes = rb1; y = y1; r_cta = (bx - b0) << 4;           us2 = us2_1; p6_bo = p6_bo1; p6_act = p6_a1; }
  else if (bx < b0 + b1 + b2)      { w_ptr = w2; rows = r2_tot; row_bytes = rb2; y = y2; r_cta = (bx - b0 - b1) << 4;      us2 = us2_2; p6_bo = p6_bo2; p6_act = p6_a2; }
  else if (bx < b0 + b1 + b2 + b3) { w_ptr = w3; rows = r3_tot; row_bytes = rb3; y = y3; r_cta = (bx - b0 - b1 - b2) << 4; us2 = us2_3; p6_bo = p6_bo3; p6_act = p6_a3; }
  else return;
  if (r_cta >= rows) return;

  alignas(16) __shared__ union {
    uint8_t s_aq[2][16][128];         //  4,096 B (double-buffered 16 rows x 128B full cache line -> 1 sync/step)
    float   s_red[4][M_TILE][17];     //  2,176 B (NT=1) / 4,352 B (NT=2) 0-bank-conflict fixed-order reduction
  } buf;
  alignas(16) __shared__ uint8_t s_as[2][16][32];       //  1,024 B (double-buffered 16 rows x 8 nb64 scales)
  alignas(16) __shared__ __half  s_b[2][M_TILE][264];   //  8,448 B (NT=1) / 16,896 B (NT=2)
  alignas(16) __shared__ float   s_as2[(P6 && !MIXED_P6) ? 1 : 16];    //     16 B (uniform P6) / 64 B (!P6 or MIXED_P6)

  const int tid    = threadIdx.x;
  const int wid    = tid >> 5;
  const int lane   = tid & 31;
  const int grp    = lane >> 2;
  const int t4     = lane & 3;
  const int ra0    = grp;
  const int ra8    = grp + 8;
  const int gr0    = r_cta + ra0;
  const int gr8    = r_cta + ra8;
  const int q_rb   = cols >> 1;
  const bool mat_p6 = MIXED_P6 ? (p6_act != 0u) : P6;
  const int eff_rb = mat_p6 ? q_rb : row_bytes;
  const int s6_rb  = nvfp4_p6_s6_row_bytes(cols);
  const int sc_off = nvfp4_scale_off(cols);
  const int s2_off = nvfp4_s2_off(cols);
  const int nb64   = cols >> 6;   // cols % 256 == 0 => exact multiple of 4!

  const uint32_t bo4    = mat_p6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const int l_row       = tid >> 3;   // 0..15 (16 rows x 128B in 1 pass!)
  const int l_col       = tid & 7;    // 0..7  (8 x uint4 = 128B full cache line)
  const uint64_t ef_pol = (moe_ef != 0u) ? strata_l2_evict_first_policy() : 0ULL;
  (void)q_rb; (void)s6_rb; (void)sc_off; (void)s2_off; (void)bo4; (void)p6_bo; (void)row_bytes; (void)p6_act;

  auto prefetch_aq = [&](int st, int k0) {
    const uint8_t* rp = w_ptr + static_cast<size_t>(min(r_cta + l_row, rows - 1)) * eff_rb;
    void* sm_dst = &buf.s_aq[st][l_row][(l_col ^ (l_row & 7)) << 4];
    const void* gm_src = rp + (k0 << 5) + (l_col << 4);
    const uint64_t pol = ((k0 & 4) != 0) ? ef_pol : 0ULL;
    if (pol != 0ULL) cp_async_cg_16_moe_ef(sm_dst, gm_src, pol);
    else             cp_async_cg_16_l2(sm_dst, gm_src);
  };
  auto prefetch_sb = [&](int st, int k0) {
    #pragma unroll
    for (int idx = tid; idx < M_TILE * 32; idx += 128) {
      const int ti   = idx >> 5;
      const int b_tj = idx & 31;
      const bool ok  = (ti < M);
      const void* src = ok ? (x_h + static_cast<size_t>(ti) * cols + (k0 << 6) + (b_tj << 3)) : x_h;
      cp_async_ca_16_z(&s_b[st][ti][b_tj << 3], src, ok ? 16 : 0);
    }
  };
  auto unpack_s_as = [&](int sc_buf, int k0) {
    const int n_sc_u4 = (min(8, nb64 - k0) + 3) >> 2;
    auto unpack_p6 = [&]() {
      if (wid < 2) {
        const bool p6_u2_ok = (n_sc_u4 == 2) && ((s6_rb & 7) == 0) &&
                              ((cols & 511) == 0) &&
                              ((reinterpret_cast<uintptr_t>(w_ptr) & 7u) == 0u);
        if (p6_u2_ok) {
          const int r_s  = (wid << 3) + (lane >> 2);  // 0..15 across warps 0..1
          const int c_s  = lane & 3;
          const uint2* sp2 = reinterpret_cast<const uint2*>(
              w_ptr + static_cast<size_t>(rows) * q_rb +
              static_cast<size_t>(min(r_cta + r_s, rows - 1)) * s6_rb + k0 * 3);
          const uint2 w = (c_s < 3) ? __ldg(sp2 + c_s) : make_uint2(0u, 0u);
          const int grp4 = lane & ~3;
          const uint32_t a0 = __shfl_sync(0xFFFFFFFFu, w.x, grp4 + 0);
          const uint32_t a1 = __shfl_sync(0xFFFFFFFFu, w.y, grp4 + 0);
          const uint32_t a2 = __shfl_sync(0xFFFFFFFFu, w.x, grp4 + 1);
          const uint32_t b0 = __shfl_sync(0xFFFFFFFFu, w.y, grp4 + 1);
          const uint32_t b1 = __shfl_sync(0xFFFFFFFFu, w.x, grp4 + 2);
          const uint32_t b2 = __shfl_sync(0xFFFFFFFFu, w.y, grp4 + 2);
          if (c_s == 0) {
            reinterpret_cast<uint4*>(s_as[sc_buf][r_s])[0 ^ ((r_s >> 2) & 1)] =
                nvfp4_p6_unpack16(a0, a1, a2, bo4);
          } else if (c_s == 1) {
            reinterpret_cast<uint4*>(s_as[sc_buf][r_s])[1 ^ ((r_s >> 2) & 1)] =
                nvfp4_p6_unpack16(b0, b1, b2, bo4);
          }
        } else {
          const int r_s = (wid << 3) + (lane >> 2);
          const int c_s = lane & 3;
          if (c_s < n_sc_u4) {
            const uint32_t* sp3 = reinterpret_cast<const uint32_t*>(
                w_ptr + static_cast<size_t>(rows) * q_rb +
                static_cast<size_t>(min(r_cta + r_s, rows - 1)) * s6_rb + k0 * 3 + c_s * 12);
            reinterpret_cast<uint4*>(s_as[sc_buf][r_s])[c_s ^ ((r_s >> 2) & 1)] =
                nvfp4_p6_unpack16(__ldg(sp3), __ldg(sp3 + 1), __ldg(sp3 + 2), bo4);
          }
        }
      }
    };
    auto unpack_raw = [&]() {
      if (wid == 0) {
        const int r_s = lane >> 1;
        const int c_s = lane & 1;
        if (c_s < n_sc_u4) {
          const uint4* sp4 = reinterpret_cast<const uint4*>(
              w_ptr + static_cast<size_t>(min(r_cta + r_s, rows - 1)) * row_bytes + sc_off + (k0 << 2));
          reinterpret_cast<uint4*>(s_as[sc_buf][r_s])[c_s ^ ((r_s >> 2) & 1)] =
              ldg_cs_u4(sp4 + c_s);
        }
      }
    };
    if constexpr (MIXED_P6) {
      if (mat_p6) unpack_p6();
      else        unpack_raw();
    } else if constexpr (P6) {
      unpack_p6();
    } else {
      unpack_raw();
    }
  };

  float acc[NT * 4];
  #pragma unroll
  for (int i = 0; i < NT * 4; ++i) acc[i] = 0.0f;
  if (nb64 > 0) {
    prefetch_aq(0, 0);
    unpack_s_as(0, 0);
  }
  if constexpr (!P6 || MIXED_P6) {
    if (!mat_p6 && tid < 16) {
      if (us2 > 0.0f) {
        s_as2[tid] = us2 * scale;
      } else {
        const int rg = min(r_cta + tid, rows - 1);
        s_as2[tid] = __ldg(reinterpret_cast<const float*>(
            w_ptr + static_cast<size_t>(rg) * row_bytes + s2_off)) * scale;
      }
    }
  }
  strata_pdl_wait();
  if (nb64 > 0) {
    prefetch_sb(0, 0);
    cp_async_commit_v9();
  }

  int st = 0;
  for (int k0 = 0; k0 < nb64; k0 += 4) {
    const int sc_buf   = (k0 >> 3) & 1;
    const bool has_nxt = (k0 + 4 < nb64);
    cp_async_wait_v9<0>();
    __syncthreads();
    if (has_nxt) {
      prefetch_aq(st ^ 1, k0 + 4);
      prefetch_sb(st ^ 1, k0 + 4);
      cp_async_commit_v9();
      if (((k0 + 4) & 7) == 0) unpack_s_as(sc_buf ^ 1, k0 + 4);
    }

    const int sc_a_base = (((k0 >> 2) & 1) ^ ((grp >> 2) & 1)) << 4;
    const int s_base    = wid << 2;
    #pragma unroll
    for (int ls = 0; ls < 4; ++ls) {
      const int s = s_base + ls;
      const __half2 hs0 = fp8_scale_to_h2_for_fp4(s_as[sc_buf][ra0][sc_a_base + s]);
      const __half2 hs8 = fp8_scale_to_h2_for_fp4(s_as[sc_buf][ra8][sc_a_base + s]);
      const int q_sw = (((s >> 1) ^ grp) << 4) + ((s & 1) << 3) + t4;
      const __half2 ha0 = __hmul2(fp4x2_to_h2_for_scale(buf.s_aq[st][ra0][q_sw]),     hs0);
      const __half2 ha1 = __hmul2(fp4x2_to_h2_for_scale(buf.s_aq[st][ra8][q_sw]),     hs8);
      const __half2 ha2 = __hmul2(fp4x2_to_h2_for_scale(buf.s_aq[st][ra0][q_sw + 4]), hs0);
      const __half2 ha3 = __hmul2(fp4x2_to_h2_for_scale(buf.s_aq[st][ra8][q_sw + 4]), hs8);
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&ha0);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&ha1);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&ha2);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&ha3);
      const int sb_off = (s << 4) + (t4 << 1);
      #pragma unroll
      for (int t = 0; t < NT; ++t) {
        const int tok_b = (t << 3) + grp;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_b[st][tok_b][sb_off]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_b[st][tok_b][sb_off + 8]);
        mma_m16n8k16_f16(acc[4 * t + 0], acc[4 * t + 1], acc[4 * t + 2], acc[4 * t + 3],
                         a0, a1, a2, a3, b0, b1);
      }
    }
    st ^= 1;
  }

  __syncthreads();
  #pragma unroll
  for (int t = 0; t < NT; ++t) {
    const int tok0 = (t << 3) + (t4 << 1);
    const int tok1 = tok0 + 1;
    buf.s_red[wid][tok0][ra0] = acc[4 * t + 0];
    buf.s_red[wid][tok1][ra0] = acc[4 * t + 1];
    buf.s_red[wid][tok0][ra8] = acc[4 * t + 2];
    buf.s_red[wid][tok1][ra8] = acc[4 * t + 3];
  }
  __syncthreads();
  strata_pdl_launch_dependents();
  if (wid == 0) {
    const float us2_scale = us2 * scale;
    const float ws2_0 = mat_p6 ? us2_scale : s_as2[ra0];
    const float ws2_8 = mat_p6 ? us2_scale : s_as2[ra8];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int tok0 = (t << 3) + (t4 << 1);
      const int tok1 = tok0 + 1;
      if (gr0 < rows) {
        if (tok0 < M) {
          const float s0 = (buf.s_red[0][tok0][ra0] + buf.s_red[1][tok0][ra0]) +
                           (buf.s_red[2][tok0][ra0] + buf.s_red[3][tok0][ra0]);
          y[static_cast<size_t>(tok0) * rows + gr0] = s0 * ws2_0;
        }
        if (tok1 < M) {
          const float s1 = (buf.s_red[0][tok1][ra0] + buf.s_red[1][tok1][ra0]) +
                           (buf.s_red[2][tok1][ra0] + buf.s_red[3][tok1][ra0]);
          y[static_cast<size_t>(tok1) * rows + gr0] = s1 * ws2_0;
        }
      }
      if (gr8 < rows) {
        if (tok0 < M) {
          const float s0 = (buf.s_red[0][tok0][ra8] + buf.s_red[1][tok0][ra8]) +
                           (buf.s_red[2][tok0][ra8] + buf.s_red[3][tok0][ra8]);
          y[static_cast<size_t>(tok0) * rows + gr8] = s0 * ws2_8;
        }
        if (tok1 < M) {
          const float s1 = (buf.s_red[0][tok1][ra8] + buf.s_red[1][tok1][ra8]) +
                           (buf.s_red[2][tok1][ra8] + buf.s_red[3][tok1][ra8]);
          y[static_cast<size_t>(tok1) * rows + gr8] = s1 * ws2_8;
        }
      }
    }
  }
}

// V15: Optional fused HC Combine + RMSNorm epilogue arguments for DR-P6 (ssm_out / attn_o).
// Kills k_hc_combine_rmsnorm_f4_batch (-40 launches/r) and eliminates the d_block_out FP32 round-trip.
struct StrataDrP6HcCombineArgs {
  float* res_hc = nullptr;
  __nv_bfloat16* res_hc_bf16 = nullptr;
  const float* inject = nullptr;
  const float* next_gamma = nullptr;
  float* y_xn = nullptr;
  __nv_bfloat16* y_bf16 = nullptr;
  int32_t hc = 0;
  float eps = 0.0f;
  int32_t is_neutr = 0;
  FastSplineTables tbl{};
  float* d_ex = nullptr;
  float* d_tl = nullptr;
  bool y_fp16_only = false;
  bool y_fp8_only = false;
  bool write_block_out = false;
};

#ifndef STRATA_HIP_AMD
// Per-stream zero-initialized BSS scratch (4 slots), 100% CUDA-Graph safe and self-resetting.
//   g_strata_dr_y:      used only by opt-in STRATA_DR_P6_R64_RED=1 (red.relaxed + plain 0.0f store)
//   g_strata_dr_yk:     non-atomic per-KS partial buffer for default deterministic reduction (0.000000 KL, 0 zeroing)
//   g_strata_dr_cnt:    widened to 256 counters/slot to support R=64 (32), R=32 (64), R=16 (128), R=12 (171)
//   g_strata_dr_hc_sq:  deterministic partial sq_part[sm * n_rg + rg] for fused HC combine
//   g_strata_dr_hc_cnt: per-(m, s) rendezvous counter for fused HC combine
// Opt-in multi-TU guard: share one BSS scratch across RDC TUs instead of per-TU static copies.
#if defined(STRATA_QUANT_GLOBALS_EXTERN)
extern __device__ float    g_strata_dr_y[4][16 * 2048];
extern __device__ float    g_strata_dr_yk[4][8 * 16 * 2048];
extern __device__ uint32_t g_strata_dr_cnt[4][256];
extern __device__ float    g_strata_dr_hc_sq[4][64 * 128];
extern __device__ uint32_t g_strata_dr_hc_cnt[4][64];
#elif defined(STRATA_QUANT_GLOBALS_DEFINE)
alignas(16) __device__ float    g_strata_dr_y[4][16 * 2048];
alignas(16) __device__ float    g_strata_dr_yk[4][8 * 16 * 2048];
alignas(16) __device__ uint32_t g_strata_dr_cnt[4][256];
alignas(16) __device__ float    g_strata_dr_hc_sq[4][64 * 128];
alignas(16) __device__ uint32_t g_strata_dr_hc_cnt[4][64];
#else
alignas(16) static __device__ float    g_strata_dr_y[4][16 * 2048];
alignas(16) static __device__ float    g_strata_dr_yk[4][8 * 16 * 2048];
alignas(16) static __device__ uint32_t g_strata_dr_cnt[4][256];
alignas(16) static __device__ float    g_strata_dr_hc_sq[4][64 * 128];
alignas(16) static __device__ uint32_t g_strata_dr_hc_cnt[4][64];
#endif

static inline int strata_dr_p6_stream_slot(cudaStream_t stream) {
  const uintptr_t tag = reinterpret_cast<uintptr_t>(stream) + 1u;
  if (tag == 0u) return -1;
  static std::atomic<uintptr_t> s_tags[4]{};
  for (int i = 0; i < 4; ++i) {
    uintptr_t cur = s_tags[i].load(std::memory_order_acquire);
    if (cur == tag) return i;
    if (cur == 0u && s_tags[i].compare_exchange_strong(cur, tag, std::memory_order_acq_rel)) return i;
    if (cur == tag) return i;
  }
  return -1;
}

__device__ __forceinline__ void strata_dr_red_relaxed_add_f32(float* p, float val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" :: "l"(p), "f"(val) : "memory");
#else
  atomicAdd(p, val);
#endif
}

// Fast 4-byte SIMD NVFP4 -> 4x __half2 unpack matching fp4x2_to_h2_for_scale bit-for-bit across all archs:
// - sm_120a/sm_121a:         4x native cvt.rn.f16x2.e2m1x2
// - sm_89:                   dequant_nvfp4_u32_to_h2x4_for_scale (2x PRMT + 4x cvt.rn.f16x2.e4m3x2, *2^-6 in scale)
// - sm_80..sm_88 (3090):     4-byte SIMD bit-placement + 6x PRMT + 4x mul.rn.f16x2(2^14) (19 ops vs 48 scalar ops)
__device__ __forceinline__ void dr_p6_dequant_u32_to_h2x4_for_scale(
    uint32_t q, __half2& h0, __half2& h1, __half2& h2, __half2& h3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890 && __CUDA_ARCH__ < 1000
  dequant_nvfp4_u32_to_h2x4_for_scale(q, h0, h1, h2, h3);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  // Every 4-bit E2M1 nibble n = [s,e1,e0,m0] maps to FP16 (val * 2^-14) with low byte 0x00 and high byte ((n&8)<<4)|((n&7)<<1).
  const uint32_t e   = ((q & 0x08080808u) << 4) | ((q & 0x07070707u) << 1);
  const uint32_t o   = (q & 0x80808080u)        | ((q & 0x70707070u) >> 3);
  const uint32_t p01 = __byte_perm(e, o, 0x5140u);  // [o1, e1, o0, e0]
  const uint32_t p23 = __byte_perm(e, o, 0x7362u);  // [o3, e3, o2, e2]
  const uint32_t r0  = __byte_perm(p01, 0u, 0x1404u);
  const uint32_t r1  = __byte_perm(p01, 0u, 0x3424u);
  const uint32_t r2  = __byte_perm(p23, 0u, 0x1404u);
  const uint32_t r3  = __byte_perm(p23, 0u, 0x3424u);
  uint32_t o0, o1, o2, o3;
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(o0) : "r"(r0), "r"(0x74007400u));
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(o1) : "r"(r1), "r"(0x74007400u));
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(o2) : "r"(r2), "r"(0x74007400u));
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(o3) : "r"(r3), "r"(0x74007400u));
  h0 = *reinterpret_cast<const __half2*>(&o0);
  h1 = *reinterpret_cast<const __half2*>(&o1);
  h2 = *reinterpret_cast<const __half2*>(&o2);
  h3 = *reinterpret_cast<const __half2*>(&o3);
#else
  h0 = fp4x2_to_h2_for_scale(static_cast<uint8_t>(q));
  h1 = fp4x2_to_h2_for_scale(static_cast<uint8_t>(q >> 8));
  h2 = fp4x2_to_h2_for_scale(static_cast<uint8_t>(q >> 16));
  h3 = fp4x2_to_h2_for_scale(static_cast<uint8_t>(q >> 24));
#endif
}

template <bool HC_FUSE>
struct StrataDrP6Smem {
  int s_last;
};

template <>
struct StrataDrP6Smem<true> {
  int s_last;
  int s_nwon;
  float s_ir;
  int32_t s_won[64];
  float s_sq_tmp[128];
};

// V15 Direct-Register Row-Parallel Exact W4A16 m16n8k16 GEMM (M=2..16, NT in {1, 2}, cols==4096, rows<=2048).
// Parameterized across (R_CTA, K_SPLITS): (64,8), (32,8), (16,4), (16,2), (16,1), (12,2).
// - Pre-issues k_abs+128 q0/q8 loads before run_k128 (and before strata_pdl_wait() at k_loc==0).
// - Default RED=false writes non-atomic y_tmp[ks] and sums ascending ks=0..KS-1 (0.000000 KL, 0 atomics, 0 zeroing).
// - Opt-in RED=true uses red.relaxed.gpu.global.add.f32 + plain 0.0f store (no atomicExch(0.0f)).
// - Optional HC_FUSE=true fuses k_hc_combine_rmsnorm_f4_batch into s_last (deterministic ascending rg=0..n_rg-1 sq_part sum).
template <bool P6, int NT, int R_CTA, int K_SPLITS, bool HC_FUSE = false, bool RED = false>
__device__ __forceinline__ void gemm_nvfp4_dr_p6_impl(
    const uint8_t* __restrict__ w_ptr, int32_t rows, int32_t cols, int32_t row_bytes,
    float* __restrict__ y, const __half* __restrict__ x_h, int32_t M,
    float scale, float us2, uint8_t p6_bo, uint8_t moe_ef, int32_t slot,
    const StrataDrP6HcCombineArgs& hc_args = StrataDrP6HcCombineArgs{}) {
  static_assert(NT == 1 || NT == 2, "gemm_nvfp4_dr_p6_impl supports NT in {1, 2}");
  static_assert(R_CTA == 12 || R_CTA == 16 || R_CTA == 32 || R_CTA == 64, "invalid R_CTA");
  static_assert(K_SPLITS == 1 || K_SPLITS == 2 || K_SPLITS == 4 || K_SPLITS == 8, "invalid K_SPLITS");
  static_assert(!HC_FUSE || (!RED && (R_CTA == 16 || R_CTA == 32 || R_CTA == 64)),
                "HC_FUSE requires deterministic y_tmp[ks] and R_CTA in {16,32,64}");
  constexpr int NTHR = (R_CTA <= 16) ? 32 : (R_CTA * 2);
  constexpr int R_STRIDE = (R_CTA == 12) ? 16 : R_CTA;

  const int rg = static_cast<int>(blockIdx.x);
  const int ks = static_cast<int>(blockIdx.y);
  const int r_cta = rg * R_CTA;
  if (r_cta >= rows) return;
  const int r_end = (R_CTA == 12) ? min(r_cta + 12, rows) : rows;
  const int n_rg = (rows + R_CTA - 1) / R_CTA;

  const int k_elems = cols / K_SPLITS;
  const int k_start = ks * k_elems;
  const int q_rb    = cols >> 1;
  const int eff_rb  = P6 ? q_rb : row_bytes;
  const int s6_rb   = nvfp4_p6_s6_row_bytes(cols);
  const int sc_off  = nvfp4_scale_off(cols);
  const int s2_off  = nvfp4_s2_off(cols);
  const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const float us2_scale = us2 * scale;
  const uint64_t pol = (moe_ef != 0u) ? strata_l2_evict_first_policy() : 0ULL;
  const uint8_t* s6_mat = P6 ? (w_ptr + static_cast<size_t>(rows) * q_rb) : nullptr;
  (void)row_bytes; (void)s6_rb; (void)sc_off; (void)s2_off; (void)bo4; (void)p6_bo; (void)s6_mat; (void)n_rg;

  const int tid   = threadIdx.x;
  const int wid   = (NTHR == 32) ? 0 : (tid >> 5);
  const int lane  = tid & 31;
  const int grp   = lane >> 2;
  const int t4    = lane & 3;
  const int g4    = lane & ~3;
  const int ra0   = (NTHR == 32) ? grp : (wid * 16 + grp);
  const int r0_cl = min(r_cta + ra0, r_end - 1);
  const int r8_cl = min(r_cta + ra0 + 8, r_end - 1);
  const int sc_shift = (t4 & 1) * 16;

  float acc[NT * 4];
  #pragma unroll
  for (int i = 0; i < NT * 4; ++i) acc[i] = 0.0f;

  {
    auto load_w = [&](const void* p) -> uint4 {
      return (pol != 0ULL) ? ld_global_evict_first_u4(p, pol) : ldg_cs_u4(p);
    };
    auto issue_s16_p6 = [&](int r_cl, int k_abs) -> uint32_t {
      const int s6_off = ((k_abs >> 4) * 3) >> 2;
      const uint32_t* sp3 = reinterpret_cast<const uint32_t*>(s6_mat + static_cast<size_t>(r_cl) * s6_rb + s6_off);
      return (t4 < 3) ? __ldg(sp3 + t4) : 0u;
    };
    auto unpack_s16_p6 = [&](uint32_t sw, uint32_t& u_lo, uint32_t& u_hi) {
      const uint32_t w0 = __shfl_sync(0xFFFFFFFFu, sw, g4 + 0);
      const uint32_t w1 = __shfl_sync(0xFFFFFFFFu, sw, g4 + 1);
      const uint32_t w2 = __shfl_sync(0xFFFFFFFFu, sw, g4 + 2);
      const uint4 s16 = nvfp4_p6_unpack16(w0, w1, w2, bo4);
      u_lo = (t4 & 2) ? s16.y : s16.x;
      u_hi = (t4 & 2) ? s16.w : s16.z;
    };

    const __half* x_tok[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      x_tok[t] = x_h + static_cast<size_t>(min((t << 3) + grp, M - 1)) * cols;
    }

    const int sc_hi = (t4 & 2) ? 1 : 0;
    (void)g4; (void)sc_hi;
    const uint8_t* wp0 = w_ptr + static_cast<size_t>(r0_cl) * eff_rb + (t4 << 4);
    const uint8_t* wp8 = w_ptr + static_cast<size_t>(r8_cl) * eff_rb + (t4 << 4);
    for (int k_loc = 0; k_loc < k_elems; k_loc += 256) {
      const int k_abs = k_start + k_loc;
      const uint4 q0 = load_w(wp0 + (k_abs >> 1));
      const uint4 q8 = load_w(wp8 + (k_abs >> 1));
      uint32_t sw0 = 0u, sw8 = 0u;
      uint32_t u0_lo = 0u, u0_hi = 0u, u8_lo = 0u, u8_hi = 0u;
      if constexpr (P6) {
        sw0 = issue_s16_p6(r0_cl, k_abs);
        sw8 = issue_s16_p6(r8_cl, k_abs);
      } else {
        const uint32_t* sp0 = reinterpret_cast<const uint32_t*>(
            w_ptr + static_cast<size_t>(r0_cl) * row_bytes + sc_off + (k_abs >> 4)) + sc_hi;
        const uint32_t* sp8 = reinterpret_cast<const uint32_t*>(
            w_ptr + static_cast<size_t>(r8_cl) * row_bytes + sc_off + (k_abs >> 4)) + sc_hi;
        u0_lo = __ldg(sp0);     u0_hi = __ldg(sp0 + 2);
        u8_lo = __ldg(sp8);     u8_hi = __ldg(sp8 + 2);
      }
      // V15: Pre-issue k_abs+128 weight loads ahead of run_k128 (and ahead of strata_pdl_wait() on k_loc==0).
      const uint4 q0_n = load_w(wp0 + ((k_abs + 128) >> 1));
      const uint4 q8_n = load_w(wp8 + ((k_abs + 128) >> 1));
      if (k_loc == 0) strata_pdl_wait();
      if constexpr (P6) {
        unpack_s16_p6(sw0, u0_lo, u0_hi);
        unpack_s16_p6(sw8, u8_lo, u8_hi);
      }

      auto run_k128 = [&](uint4 w0v, uint4 w8v, uint32_t u0, uint32_t u8, int k_off) {
        __half2 h0a, h0b, h8a, h8b;
        b32_fp8x2_scale_to_h2_pair(static_cast<uint16_t>(u0 >> sc_shift), h0a, h0b);
        b32_fp8x2_scale_to_h2_pair(static_cast<uint16_t>(u8 >> sc_shift), h8a, h8b);
        auto do_w = [&](uint32_t w0, uint32_t w8, __half2 h0, __half2 h8, int j) {
          const int xk = k_off + (t4 << 5) + (j << 3);
          if constexpr (NT == 1) {
            const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_tok[0] + xk));
            {
              const __half2 ha0 = __hmul2(fp4x2_to_h2_for_scale(static_cast<uint8_t>(w0)),      h0);
              const __half2 ha1 = __hmul2(fp4x2_to_h2_for_scale(static_cast<uint8_t>(w8)),      h8);
              const __half2 ha2 = __hmul2(fp4x2_to_h2_for_scale(static_cast<uint8_t>(w0 >> 8)), h0);
              const __half2 ha3 = __hmul2(fp4x2_to_h2_for_scale(static_cast<uint8_t>(w8 >> 8)), h8);
              mma_m16n8k16_f16(acc[0], acc[1], acc[2], acc[3],
                               *reinterpret_cast<const uint32_t*>(&ha0),
                               *reinterpret_cast<const uint32_t*>(&ha1),
                               *reinterpret_cast<const uint32_t*>(&ha2),
                               *reinterpret_cast<const uint32_t*>(&ha3), xv.x, xv.y);
            }
            {
              const __half2 hb0 = __hmul2(fp4x2_to_h2_for_scale(static_cast<uint8_t>(w0 >> 16)), h0);
              const __half2 hb1 = __hmul2(fp4x2_to_h2_for_scale(static_cast<uint8_t>(w8 >> 16)), h8);
              const __half2 hb2 = __hmul2(fp4x2_to_h2_for_scale(static_cast<uint8_t>(w0 >> 24)), h0);
              const __half2 hb3 = __hmul2(fp4x2_to_h2_for_scale(static_cast<uint8_t>(w8 >> 24)), h8);
              mma_m16n8k16_f16(acc[0], acc[1], acc[2], acc[3],
                               *reinterpret_cast<const uint32_t*>(&hb0),
                               *reinterpret_cast<const uint32_t*>(&hb1),
                               *reinterpret_cast<const uint32_t*>(&hb2),
                               *reinterpret_cast<const uint32_t*>(&hb3), xv.z, xv.w);
            }
            return;
          }
          const __half2 ha0 = __hmul2(fp4x2_to_h2_for_scale(static_cast<uint8_t>(w0)),       h0);
          const __half2 ha1 = __hmul2(fp4x2_to_h2_for_scale(static_cast<uint8_t>(w8)),       h8);
          const __half2 ha2 = __hmul2(fp4x2_to_h2_for_scale(static_cast<uint8_t>(w0 >> 8)),  h0);
          const __half2 ha3 = __hmul2(fp4x2_to_h2_for_scale(static_cast<uint8_t>(w8 >> 8)),  h8);
          const __half2 hb0 = __hmul2(fp4x2_to_h2_for_scale(static_cast<uint8_t>(w0 >> 16)), h0);
          const __half2 hb1 = __hmul2(fp4x2_to_h2_for_scale(static_cast<uint8_t>(w8 >> 16)), h8);
          const __half2 hb2 = __hmul2(fp4x2_to_h2_for_scale(static_cast<uint8_t>(w0 >> 24)), h0);
          const __half2 hb3 = __hmul2(fp4x2_to_h2_for_scale(static_cast<uint8_t>(w8 >> 24)), h8);
          const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&ha0);
          const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&ha1);
          const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&ha2);
          const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&ha3);
          const uint32_t c0 = *reinterpret_cast<const uint32_t*>(&hb0);
          const uint32_t c1 = *reinterpret_cast<const uint32_t*>(&hb1);
          const uint32_t c2 = *reinterpret_cast<const uint32_t*>(&hb2);
          const uint32_t c3 = *reinterpret_cast<const uint32_t*>(&hb3);
          #pragma unroll
          for (int t = 0; t < NT; ++t) {
            const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_tok[t] + xk));
            mma_m16n8k16_f16(acc[4 * t + 0], acc[4 * t + 1], acc[4 * t + 2], acc[4 * t + 3],
                             a0, a1, a2, a3, xv.x, xv.y);
            mma_m16n8k16_f16(acc[4 * t + 0], acc[4 * t + 1], acc[4 * t + 2], acc[4 * t + 3],
                             c0, c1, c2, c3, xv.z, xv.w);
          }
        };
        do_w(w0v.x, w8v.x, h0a, h8a, 0);
        do_w(w0v.y, w8v.y, h0a, h8a, 1);
        do_w(w0v.z, w8v.z, h0b, h8b, 2);
        do_w(w0v.w, w8v.w, h0b, h8b, 3);
      };
      run_k128(q0,   q8,   u0_lo, u8_lo, k_abs);
      run_k128(q0_n, q8_n, u0_hi, u8_hi, k_abs + 128);
    }
  }

  const int gr0 = r_cta + ra0;
  const int gr8 = gr0 + 8;

  if constexpr (K_SPLITS == 1 && !HC_FUSE) {
    const float ws2_0 = P6 ? us2_scale
                           : ((us2 > 0.0f) ? us2_scale
                                           : (__ldg(reinterpret_cast<const float*>(
                                                  w_ptr + static_cast<size_t>(r0_cl) * row_bytes + s2_off)) * scale));
    const float ws2_8 = P6 ? us2_scale
                           : ((us2 > 0.0f) ? us2_scale
                                           : (__ldg(reinterpret_cast<const float*>(
                                                  w_ptr + static_cast<size_t>(r8_cl) * row_bytes + s2_off)) * scale));
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int tok0 = (t << 3) + (t4 << 1);
      const int tok1 = tok0 + 1;
      if (gr0 < r_end) {
        if (tok0 < M) y[static_cast<size_t>(tok0) * rows + gr0] = acc[4 * t + 0] * ws2_0;
        if (tok1 < M) y[static_cast<size_t>(tok1) * rows + gr0] = acc[4 * t + 1] * ws2_0;
      }
      if (gr8 < r_end) {
        if (tok0 < M) y[static_cast<size_t>(tok0) * rows + gr8] = acc[4 * t + 2] * ws2_8;
        if (tok1 < M) y[static_cast<size_t>(tok1) * rows + gr8] = acc[4 * t + 3] * ws2_8;
      }
    }
    if constexpr (NTHR == 32) __syncwarp();
    else                      __syncthreads();
    strata_pdl_launch_dependents();
    return;
  }

  float* const y_tmp_red = RED ? g_strata_dr_y[slot] : nullptr;
  float* const y_tmp_det = RED ? nullptr : g_strata_dr_yk[slot];
  uint32_t* const cnt = g_strata_dr_cnt[slot];

  #pragma unroll
  for (int t = 0; t < NT; ++t) {
    const int tok0 = (t << 3) + (t4 << 1);
    const int tok1 = tok0 + 1;
    if constexpr (RED) {
      if (gr0 < r_end) {
        if (tok0 < M) strata_dr_red_relaxed_add_f32(&y_tmp_red[(tok0 << 11) + gr0], acc[4 * t + 0]);
        if (tok1 < M) strata_dr_red_relaxed_add_f32(&y_tmp_red[(tok1 << 11) + gr0], acc[4 * t + 1]);
      }
      if (gr8 < r_end) {
        if (tok0 < M) strata_dr_red_relaxed_add_f32(&y_tmp_red[(tok0 << 11) + gr8], acc[4 * t + 2]);
        if (tok1 < M) strata_dr_red_relaxed_add_f32(&y_tmp_red[(tok1 << 11) + gr8], acc[4 * t + 3]);
      }
    } else {
      const size_t yk_base = static_cast<size_t>(rg * K_SPLITS + ks) * (16 * R_STRIDE);
      if (gr0 < r_end) {
        if (tok0 < M) y_tmp_det[yk_base + tok0 * R_STRIDE + ra0] = acc[4 * t + 0];
        if (tok1 < M) y_tmp_det[yk_base + tok1 * R_STRIDE + ra0] = acc[4 * t + 1];
      }
      if (gr8 < r_end) {
        if (tok0 < M) y_tmp_det[yk_base + tok0 * R_STRIDE + (ra0 + 8)] = acc[4 * t + 2];
        if (tok1 < M) y_tmp_det[yk_base + tok1 * R_STRIDE + (ra0 + 8)] = acc[4 * t + 3];
      }
    }
  }

  __shared__ StrataDrP6Smem<HC_FUSE> sm;
  int is_last = 1;
  if constexpr (K_SPLITS > 1) {
    if constexpr (NTHR == 32) __syncwarp();
    else                      __syncthreads();
    if (tid == 0) {
      const uint32_t old = p4_atomic_add_acq_rel_u32(&cnt[rg]);
      const int last = (old == static_cast<uint32_t>(K_SPLITS - 1)) ? 1 : 0;
      if (last) atomicExch(&cnt[rg], 0u);
      sm.s_last = last;
    }
    if constexpr (NTHR == 32) {
      is_last = __shfl_sync(0xFFFFFFFFu, sm.s_last, 0);
    } else {
      __syncthreads();
      is_last = sm.s_last;
    }
    if (!is_last) {
      strata_pdl_launch_dependents();
      return;
    }
  } else {
    __syncwarp();
  }

  if constexpr (!HC_FUSE) {
    for (int i = tid; i < M * R_CTA; i += NTHR) {
      int m, rl;
      if constexpr (R_CTA == 16)      { m = i >> 4; rl = i & 15; }
      else if constexpr (R_CTA == 32) { m = i >> 5; rl = i & 31; }
      else if constexpr (R_CTA == 64) { m = i >> 6; rl = i & 63; }
      else                            { m = i / R_CTA; rl = i - m * R_CTA; }
      const int gr = r_cta + rl;
      if (gr < r_end) {
        float sum = 0.0f;
        if constexpr (RED) {
          const size_t y_idx = (static_cast<size_t>(m) << 11) + gr;
          sum = p4_ld_cg_f32(&y_tmp_red[y_idx]);
          y_tmp_red[y_idx] = 0.0f;
        } else {
          const float* p_yk = y_tmp_det + (static_cast<size_t>(rg * K_SPLITS) * 16 + m) * R_STRIDE + rl;
          #pragma unroll
          for (int ks_i = 0; ks_i < K_SPLITS; ++ks_i) {
            sum += p4_ld_cg_f32(p_yk + ks_i * (16 * R_STRIDE));
          }
        }
        const float ws2 = P6 ? us2_scale
                             : ((us2 > 0.0f) ? us2_scale
                                             : (__ldg(reinterpret_cast<const float*>(
                                                    w_ptr + static_cast<size_t>(gr) * row_bytes + s2_off)) * scale));
        y[static_cast<size_t>(m) * rows + gr] = sum * ws2;
      }
    }
    if constexpr (NTHR == 32) __syncwarp();
    else                      __syncthreads();
    strata_pdl_launch_dependents();
  } else {
    // V15 Fused k_hc_combine_rmsnorm_f4_batch epilogue:
    // - F4_PER_CTA = R_CTA/4 in {4, 8, 16}; NTHR = R_CTA*2 -> always 8 tokens/pass.
    // - Deterministic ascending ks=0..K_SPLITS-1 and ascending rg=0..n_rg-1 sq_part sum (0.000000 KL).
    constexpr int F4_PER_CTA = R_CTA >> 2;
    const int ml = tid / F4_PER_CTA;
    const int i4l = tid & (F4_PER_CTA - 1);
    const int gr_base = r_cta + (i4l << 2);
    const int h4 = rows >> 2;
    const int i4 = (r_cta >> 2) + i4l;
    const int hc = hc_args.hc;
    float* const hc_sq = g_strata_dr_hc_sq[slot];
    uint32_t* const hc_cnt = g_strata_dr_hc_cnt[slot];
    const int sh_base = lane & ~(F4_PER_CTA - 1);

    // Pass 1: reduce b from y_tmp[ks] in registers (NO d_block_out round-trip), update res_hc, store sq_part[sm][rg].
    for (int m_base = 0; m_base < M; m_base += 8) {
      const int m = m_base + ml;
      float4 b = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (m < M && i4 < h4) {
        const float* p_yk = y_tmp_det + (static_cast<size_t>(rg * K_SPLITS) * 16 + m) * R_STRIDE + (i4l << 2);
        float4 s4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if constexpr (K_SPLITS == 1) {
          s4 = *reinterpret_cast<const float4*>(p_yk);
        } else {
          #pragma unroll
          for (int ks_i = 0; ks_i < K_SPLITS; ++ks_i) {
            const float4 pv = p4_ld_cg_f4(reinterpret_cast<const float4*>(p_yk + ks_i * (16 * R_STRIDE)));
            s4.x += pv.x; s4.y += pv.y; s4.z += pv.z; s4.w += pv.w;
          }
        }
        if constexpr (P6) {
          b.x = s4.x * us2_scale; b.y = s4.y * us2_scale; b.z = s4.z * us2_scale; b.w = s4.w * us2_scale;
        } else {
          if (us2 > 0.0f) {
            b.x = s4.x * us2_scale; b.y = s4.y * us2_scale; b.z = s4.z * us2_scale; b.w = s4.w * us2_scale;
          } else {
            b.x = s4.x * (__ldg(reinterpret_cast<const float*>(w_ptr + static_cast<size_t>(gr_base + 0) * row_bytes + s2_off)) * scale);
            b.y = s4.y * (__ldg(reinterpret_cast<const float*>(w_ptr + static_cast<size_t>(gr_base + 1) * row_bytes + s2_off)) * scale);
            b.z = s4.z * (__ldg(reinterpret_cast<const float*>(w_ptr + static_cast<size_t>(gr_base + 2) * row_bytes + s2_off)) * scale);
            b.w = s4.w * (__ldg(reinterpret_cast<const float*>(w_ptr + static_cast<size_t>(gr_base + 3) * row_bytes + s2_off)) * scale);
          }
        }
        if (hc_args.write_block_out && y != nullptr) {
          *reinterpret_cast<float4*>(y + static_cast<size_t>(m) * rows + gr_base) = b;
        }
      }
      for (int s = 0; s < hc; ++s) {
        float ws = 0.0f;
        if (i4l == 0 && m < M) {
          float ex_i = 0.0f, tl_i = 0.0f;
          ws = 2.0f * eval_sigmoid(hc_args.is_neutr, hc_args.tbl, __ldg(hc_args.inject + m * hc + s), &ex_i, &tl_i);
          if (hc_args.is_neutr && rg == 0) {
            if (ex_i != 0.0f) atomicAdd(hc_args.d_ex + CH_HC_SIG_INJECT, ex_i);
            if (tl_i != 0.0f) atomicAdd(hc_args.d_tl + CH_HC_SIG_INJECT, tl_i);
          }
        }
        ws = __shfl_sync(0xFFFFFFFFu, ws, sh_base);
        float sq = 0.0f;
        if (m < M && i4 < h4) {
          const size_t row4 = (static_cast<size_t>(m) * hc + s) * h4;
          float4 r;
          if (hc_args.res_hc_bf16) {
            const uint2 ru = (reinterpret_cast<uint2*>(hc_args.res_hc_bf16) + row4)[i4];
            const float2 r01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.x));
            const float2 r23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.y));
            r = make_float4(r01.x, r01.y, r23.x, r23.y);
          } else {
            r = (reinterpret_cast<float4*>(hc_args.res_hc) + row4)[i4];
          }
          float4 v;
          v.x = fmaf(b.x, ws, r.x);
          v.y = fmaf(b.y, ws, r.y);
          v.z = fmaf(b.z, ws, r.z);
          v.w = fmaf(b.w, ws, r.w);
          if (hc_args.res_hc_bf16) {
            const __nv_bfloat162 b01 = __floats2bfloat162_rn(v.x, v.y);
            const __nv_bfloat162 b23 = __floats2bfloat162_rn(v.z, v.w);
            (reinterpret_cast<uint2*>(hc_args.res_hc_bf16) + row4)[i4] =
                make_uint2(*reinterpret_cast<const uint32_t*>(&b01), *reinterpret_cast<const uint32_t*>(&b23));
          } else {
            (reinterpret_cast<float4*>(hc_args.res_hc) + row4)[i4] = v;
          }
          sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, 0.0f))));
        }
        #pragma unroll
        for (int off = (F4_PER_CTA >> 1); off > 0; off >>= 1) {
          sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
        }
        if (i4l == 0 && m < M) {
          hc_sq[(m * hc + s) * n_rg + rg] = sq;
        }
      }
    }
    if (tid == 0) sm.s_nwon = 0;
    __syncthreads();

    // Claim completed (m, s) rows (last finishing rg runs Pass 2 for that row in parallel across SMs).
    const int tot_sm = M * hc;
    for (int sm_i = tid; sm_i < tot_sm; sm_i += NTHR) {
      if (p4_atomic_add_acq_rel_u32(&hc_cnt[sm_i]) == static_cast<uint32_t>(n_rg - 1)) {
        atomicExch(&hc_cnt[sm_i], 0u);
        sm.s_won[atomicAdd(&sm.s_nwon, 1)] = sm_i;
      }
    }
    __syncthreads();

    // Pass 2: deterministic ascending g=0..n_rg-1 sq_part sum -> eval_rsqrt -> normalize & store y_xn.
    const int nwon = sm.s_nwon;
    for (int wi = 0; wi < nwon; ++wi) {
      const int sm_i = sm.s_won[wi];
      const int m = (hc == 4) ? (sm_i >> 2) : (sm_i / hc);
      const int s = (hc == 4) ? (sm_i & 3)  : (sm_i - m * hc);
      for (int g = tid; g < n_rg; g += NTHR) {
        sm.s_sq_tmp[g] = p4_ld_cg_f32(&hc_sq[sm_i * n_rg + g]);
      }
      __syncthreads();
      if (tid == 0) {
        float tot_sq = 0.0f;
        for (int g = 0; g < n_rg; ++g) tot_sq += sm.s_sq_tmp[g];
        const float mean_sq = tot_sq / static_cast<float>(rows) + hc_args.eps;
        float ex_r = 0.0f, tl_r = 0.0f;
        sm.s_ir = eval_rsqrt(hc_args.is_neutr, hc_args.tbl, mean_sq, &ex_r, &tl_r);
        if (hc_args.is_neutr) {
          if (ex_r != 0.0f) atomicAdd(hc_args.d_ex + CH_RMS_HC, ex_r);
          if (tl_r != 0.0f) atomicAdd(hc_args.d_tl + CH_RMS_HC, tl_r);
        }
      }
      __syncthreads();
      const float ir = sm.s_ir;
      const size_t row4 = static_cast<size_t>(sm_i) * h4;
      const float4* gg4 = reinterpret_cast<const float4*>(hc_args.next_gamma) + static_cast<size_t>(s) * h4;
      for (int k4 = tid; k4 < h4; k4 += NTHR) {
        float4 v;
        if (hc_args.res_hc_bf16) {
          const uint2 ru = p4_ld_cg_u2(reinterpret_cast<const uint2*>(hc_args.res_hc_bf16) + row4 + k4);
          const float2 r01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.x));
          const float2 r23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.y));
          v = make_float4(r01.x, r01.y, r23.x, r23.y);
        } else {
          v = p4_ld_cg_f4(reinterpret_cast<const float4*>(hc_args.res_hc) + row4 + k4);
        }
        const float4 g = __ldg(gg4 + k4);
        float4 o;
        o.x = v.x * ir * g.x;
        o.y = v.y * ir * g.y;
        o.z = v.z * ir * g.z;
        o.w = v.w * ir * g.w;
        if (hc_args.y_fp8_only) {
          const uint32_t p01 = static_cast<uint32_t>(ggml_f32x2_to_e4m3x2(o.x * kHcXnFp8InvScale, o.y * kHcXnFp8InvScale));
          const uint32_t p23 = static_cast<uint32_t>(ggml_f32x2_to_e4m3x2(o.z * kHcXnFp8InvScale, o.w * kHcXnFp8InvScale));
          (reinterpret_cast<uint32_t*>(hc_args.y_xn) + row4)[k4] = p01 | (p23 << 16);
        } else if (hc_args.y_fp16_only) {
          const __half2 h01 = __floats2half2_rn(fminf(fmaxf(o.x, -65000.0f), 65000.0f), fminf(fmaxf(o.y, -65000.0f), 65000.0f));
          const __half2 h23 = __floats2half2_rn(fminf(fmaxf(o.z, -65000.0f), 65000.0f), fminf(fmaxf(o.w, -65000.0f), 65000.0f));
          (reinterpret_cast<uint2*>(hc_args.y_xn) + row4)[k4] = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
        } else {
          (reinterpret_cast<float4*>(hc_args.y_xn) + row4)[k4] = o;
          if (hc_args.y_bf16) {
            const __nv_bfloat162 b01 = __floats2bfloat162_rn(o.x, o.y);
            const __nv_bfloat162 b23 = __floats2bfloat162_rn(o.z, o.w);
            (reinterpret_cast<uint2*>(hc_args.y_bf16) + row4)[k4] = make_uint2(*reinterpret_cast<const uint32_t*>(&b01), *reinterpret_cast<const uint32_t*>(&b23));
          }
        }
      }
      __syncthreads();
    }
    strata_pdl_launch_dependents();
  }
}

template <bool P6, int NT, int R_CTA, int K_SPLITS, bool RED = false>
__global__ __launch_bounds__((R_CTA <= 16) ? 32 : (R_CTA * 2),
                             (R_CTA <= 16) ? 16 : ((R_CTA == 32) ? 8 : 4))
void k_gemm_nvfp4_dr_p6_t(
    const uint8_t* __restrict__ w_ptr, int32_t rows, int32_t cols, int32_t row_bytes,
    float* __restrict__ y, const __half* __restrict__ x_h, int32_t M,
    float scale, float us2, uint8_t p6_bo, uint8_t moe_ef, int32_t slot) {
  gemm_nvfp4_dr_p6_impl<P6, NT, R_CTA, K_SPLITS, false, RED>(
      w_ptr, rows, cols, row_bytes, y, x_h, M, scale, us2, p6_bo, moe_ef, slot);
}

template <bool P6, int NT, int R_CTA, int K_SPLITS>
__global__ __launch_bounds__((R_CTA <= 16) ? 32 : (R_CTA * 2),
                             (R_CTA <= 16) ? 16 : ((R_CTA == 32) ? 8 : 4))
void k_gemm_nvfp4_dr_p6_hc_combine_t(
    const uint8_t* __restrict__ w_ptr, int32_t rows, int32_t cols, int32_t row_bytes,
    float* __restrict__ y, const __half* __restrict__ x_h, int32_t M,
    float scale, float us2, uint8_t p6_bo, uint8_t moe_ef, int32_t slot,
    StrataDrP6HcCombineArgs hc_args) {
  gemm_nvfp4_dr_p6_impl<P6, NT, R_CTA, K_SPLITS, true, false>(
      w_ptr, rows, cols, row_bytes, y, x_h, M, scale, us2, p6_bo, moe_ef, slot, hc_args);
}

// V16 Dense Win #1: In-CTA 8-Warp K-Split Direct-Register Exact W4A16 m16n8k16 GEMM (N=2048, K=4096, M=2..16).
// - Grid: dim3(n_ctas) balanced 12-13 rows/CTA on 170 SMs (16 rows/CTA on 128 SMs) -> 1.000 wave, 0% tail!
// - Block: dim3(256) = 8 warps/CTA (each warp owns 1/8 of K = 512 cols).
// - ZERO g_strata_dr_yk global writes/reads, ZERO global atomics, deterministic ascending w=0..7 SMEM reduction
//   in 4 KiB (NT=1) / 8 KiB (NT=2) s_red[8][M_MAX][16] (0-ULP exact match to k_gemm_nvfp4_dr_p6_t KS=8!).
// - Pre-issues k_loc=0,128 weight + scale loads BEFORE strata_pdl_wait(), sliding 256-col prefetch, and 2x b32_fp8x2_scale_to_h2_pair.
#ifdef STRATA_ENABLE_V16_ABLATIONS
template <bool P6, int NT, bool USE_PDL = true>
__global__ __launch_bounds__(256)
void k_gemm_nvfp4_dr_p6_incta_ks8(
    const uint8_t* __restrict__ w_ptr, int32_t rows, int32_t cols, int32_t row_bytes,
    float* __restrict__ y, const __half* __restrict__ x_h, int32_t M,
    float scale, float us2, uint8_t p6_bo, uint8_t moe_ef) {
  static_assert(NT == 1 || NT == 2, "k_gemm_nvfp4_dr_p6_incta_ks8 supports NT in {1, 2}");
  constexpr int M_MAX = NT * 8;
  const int bx     = static_cast<int>(blockIdx.x);
  const int n_ctas = static_cast<int>(gridDim.x);
  const int q_rows = rows / n_ctas;
  const int rem_r  = rows - q_rows * n_ctas;
  const int r_beg  = bx * q_rows + ((bx < rem_r) ? bx : rem_r);
  const int r_cnt  = q_rows + ((bx < rem_r) ? 1 : 0);
  if (r_cnt <= 0 || r_beg >= rows) {
    if constexpr (USE_PDL) {
      strata_pdl_wait();
      strata_pdl_launch_dependents();
    }
    return;
  }
  const int r_end = r_beg + r_cnt;

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;   // 0..7 -> K-split index
  const int lane = tid & 31;
  const int grp  = lane >> 2;  // 0..7 -> row offset within 16-row tile
  const int t4   = lane & 3;
  const int g4   = lane & ~3;
  const int r0_cl = min(r_beg + grp,     r_end - 1);
  const int r8_cl = min(r_beg + grp + 8, r_end - 1);
  const int sc_shift = (t4 & 1) * 16;

  const int k_elems = cols >> 3;  // cols / 8 (512 for cols == 4096)
  const int k_start = wid * k_elems;
  const int q_rb    = cols >> 1;
  const int eff_rb  = P6 ? q_rb : row_bytes;
  const int s6_rb   = nvfp4_p6_s6_row_bytes(cols);
  const int sc_off  = nvfp4_scale_off(cols);
  const int s2_off  = nvfp4_s2_off(cols);
  const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const float us2_scale = us2 * scale;
  const uint64_t pol = (moe_ef != 0u) ? strata_l2_evict_first_policy() : 0ULL;
  const uint8_t* s6_mat = P6 ? (w_ptr + static_cast<size_t>(rows) * q_rb) : nullptr;
  (void)row_bytes; (void)s6_rb; (void)sc_off; (void)s2_off; (void)bo4; (void)p6_bo; (void)s6_mat;

  auto load_w = [&](const void* p) -> uint4 {
    return (pol != 0ULL) ? ld_global_evict_first_u4(p, pol) : ldg_cs_u4(p);
  };
  auto fetch_s16 = [&](int r_cl, int k_abs) -> uint4 {
    if constexpr (P6) {
      const int s6_off = ((k_abs >> 4) * 3) >> 2;
      const uint32_t* sp3 = reinterpret_cast<const uint32_t*>(s6_mat + static_cast<size_t>(r_cl) * s6_rb + s6_off);
      const uint32_t sw = (t4 < 3) ? __ldg(sp3 + t4) : 0u;
      const uint32_t w0 = __shfl_sync(0xFFFFFFFFu, sw, g4 + 0);
      const uint32_t w1 = __shfl_sync(0xFFFFFFFFu, sw, g4 + 1);
      const uint32_t w2 = __shfl_sync(0xFFFFFFFFu, sw, g4 + 2);
      return nvfp4_p6_unpack16(w0, w1, w2, bo4);
    } else {
      return __ldg(reinterpret_cast<const uint4*>(
          w_ptr + static_cast<size_t>(r_cl) * row_bytes + sc_off + (k_abs >> 4)));
    }
  };

  const uint8_t* wp0 = w_ptr + static_cast<size_t>(r0_cl) * eff_rb + (t4 << 4);
  const uint8_t* wp8 = w_ptr + static_cast<size_t>(r8_cl) * eff_rb + (t4 << 4);

  // Pre-issue k_loc=0 and k_loc=128 weight + scale loads BEFORE strata_pdl_wait()!
  uint4 q0_cur    = load_w(wp0 + (k_start >> 1));
  uint4 q8_cur    = load_w(wp8 + (k_start >> 1));
  uint4 s16_0_cur = fetch_s16(r0_cl, k_start);
  uint4 s16_8_cur = fetch_s16(r8_cl, k_start);
  uint4 q0_nxt    = load_w(wp0 + ((k_start + 128) >> 1));
  uint4 q8_nxt    = load_w(wp8 + ((k_start + 128) >> 1));

  if constexpr (USE_PDL) strata_pdl_wait();

  float acc[NT * 4];
  #pragma unroll
  for (int i = 0; i < NT * 4; ++i) acc[i] = 0.0f;

  const __half* x_tok[NT];
  #pragma unroll
  for (int t = 0; t < NT; ++t) {
    x_tok[t] = x_h + static_cast<size_t>(min((t << 3) + grp, M - 1)) * cols;
  }

  auto run_k128 = [&](uint4 w0v, uint4 w8v, uint32_t u0, uint32_t u8, int k_off) {
    __half2 h0a, h0b, h8a, h8b;
    b32_fp8x2_scale_to_h2_pair(static_cast<uint16_t>(u0 >> sc_shift), h0a, h0b);
    b32_fp8x2_scale_to_h2_pair(static_cast<uint16_t>(u8 >> sc_shift), h8a, h8b);
    auto do_w = [&](uint32_t w0, uint32_t w8, __half2 h0, __half2 h8, int j) {
      const __half2 ha0 = __hmul2(fp4x2_to_h2_for_scale(static_cast<uint8_t>(w0)),       h0);
      const __half2 ha1 = __hmul2(fp4x2_to_h2_for_scale(static_cast<uint8_t>(w8)),       h8);
      const __half2 ha2 = __hmul2(fp4x2_to_h2_for_scale(static_cast<uint8_t>(w0 >> 8)),  h0);
      const __half2 ha3 = __hmul2(fp4x2_to_h2_for_scale(static_cast<uint8_t>(w8 >> 8)),  h8);
      const __half2 hb0 = __hmul2(fp4x2_to_h2_for_scale(static_cast<uint8_t>(w0 >> 16)), h0);
      const __half2 hb1 = __hmul2(fp4x2_to_h2_for_scale(static_cast<uint8_t>(w8 >> 16)), h8);
      const __half2 hb2 = __hmul2(fp4x2_to_h2_for_scale(static_cast<uint8_t>(w0 >> 24)), h0);
      const __half2 hb3 = __hmul2(fp4x2_to_h2_for_scale(static_cast<uint8_t>(w8 >> 24)), h8);
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&ha0);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&ha1);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&ha2);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&ha3);
      const uint32_t c0 = *reinterpret_cast<const uint32_t*>(&hb0);
      const uint32_t c1 = *reinterpret_cast<const uint32_t*>(&hb1);
      const uint32_t c2 = *reinterpret_cast<const uint32_t*>(&hb2);
      const uint32_t c3 = *reinterpret_cast<const uint32_t*>(&hb3);
      const int xk = k_off + (t4 << 5) + (j << 3);
      #pragma unroll
      for (int t = 0; t < NT; ++t) {
        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_tok[t] + xk));
        mma_m16n8k16_f16(acc[4 * t + 0], acc[4 * t + 1], acc[4 * t + 2], acc[4 * t + 3],
                         a0, a1, a2, a3, xv.x, xv.y);
        mma_m16n8k16_f16(acc[4 * t + 0], acc[4 * t + 1], acc[4 * t + 2], acc[4 * t + 3],
                         c0, c1, c2, c3, xv.z, xv.w);
      }
    };
    do_w(w0v.x, w8v.x, h0a, h8a, 0);
    do_w(w0v.y, w8v.y, h0a, h8a, 1);
    do_w(w0v.z, w8v.z, h0b, h8b, 2);
    do_w(w0v.w, w8v.w, h0b, h8b, 3);
  };

  for (int k_loc = 0; k_loc < k_elems; k_loc += 256) {
    const int k_abs = k_start + k_loc;
    const bool has_next = (k_loc + 256 < k_elems);
    run_k128(q0_cur, q8_cur, (t4 & 2) ? s16_0_cur.y : s16_0_cur.x,
             (t4 & 2) ? s16_8_cur.y : s16_8_cur.x, k_abs);
    uint4 s16_0_nxt{}, s16_8_nxt{};
    if (has_next) {
      q0_cur    = load_w(wp0 + ((k_abs + 256) >> 1));
      q8_cur    = load_w(wp8 + ((k_abs + 256) >> 1));
      s16_0_nxt = fetch_s16(r0_cl, k_abs + 256);
      s16_8_nxt = fetch_s16(r8_cl, k_abs + 256);
    }
    run_k128(q0_nxt, q8_nxt, (t4 & 2) ? s16_0_cur.w : s16_0_cur.z,
             (t4 & 2) ? s16_8_cur.w : s16_8_cur.z, k_abs + 128);
    if (has_next) {
      q0_nxt    = load_w(wp0 + ((k_abs + 384) >> 1));
      q8_nxt    = load_w(wp8 + ((k_abs + 384) >> 1));
      s16_0_cur = s16_0_nxt;
      s16_8_cur = s16_8_nxt;
    }
  }

  __shared__ float s_red[8][M_MAX][16];  // 4 KiB (NT=1) | 8 KiB (NT=2)
  #pragma unroll
  for (int t = 0; t < NT; ++t) {
    const int tok0 = (t << 3) + (t4 << 1);
    const int tok1 = tok0 + 1;
    if (tok0 < M) {
      s_red[wid][tok0][grp]     = acc[4 * t + 0];
      s_red[wid][tok0][grp + 8] = acc[4 * t + 2];
    }
    if (tok1 < M) {
      s_red[wid][tok1][grp]     = acc[4 * t + 1];
      s_red[wid][tok1][grp + 8] = acc[4 * t + 3];
    }
  }
  __syncthreads();

  if (tid < M * 16) {
    const int m  = tid >> 4;
    const int rl = tid & 15;
    const int gr = r_beg + rl;
    if (gr < r_end) {
      float sum = s_red[0][m][rl];
      sum += s_red[1][m][rl];
      sum += s_red[2][m][rl];
      sum += s_red[3][m][rl];
      sum += s_red[4][m][rl];
      sum += s_red[5][m][rl];
      sum += s_red[6][m][rl];
      sum += s_red[7][m][rl];
      const float ws2 = P6 ? us2_scale
                           : ((us2 > 0.0f) ? us2_scale
                                           : (__ldg(reinterpret_cast<const float*>(
                                                  w_ptr + static_cast<size_t>(gr) * row_bytes + s2_off)) * scale));
      y[static_cast<size_t>(m) * rows + gr] = sum * ws2;
    }
  }
  if constexpr (USE_PDL) {
    __syncthreads();
    strata_pdl_launch_dependents();
  }
}
#endif  // STRATA_ENABLE_V16_ABLATIONS

// V17 / V17.3 Dense Win: Unified Wave-Balanced In-CTA KS={2,4,8} Single-Row (R<=8) Direct-Register Exact W4A16 m16n8k16 GEMM (M=1..16).
// - Grid: dim3(n_ctas) where n_ctas = ceil((rows+7)/8 / sms) * sms -> 340 CTAs (rows=2048) / 170 CTAs (rows=256..512) on 170-SM 5090,
//   256 on 128-SM 4090, 328 on 82-SM 3090, 288 on 48-SM GB10 (0% wave tail, r_cnt <= 8 guaranteed on all GPUs!).
// - KS=8 (256 thr, 16 warps/SM on 5090 @ N=2048): cols>=2048 && (cols&2047)==0 -> 50% (K=4096) to 100% (K=2048) pre-PDL weight fetch,
//   ascending 0..7 SMEM reduction (0-ULP exact match to v16.2 dr_p6_t KS=8!), 2,304 B (NT=1) / 4,608 B (NT=2) bank-conflict-free SMEM.
// - KS=4 (128 thr): cols>=1024 && (cols&1023)==0 (e.g. 1024/3072/5120/7168), 1,152 B / 2,304 B SMEM.
// - KS=2 (64 thr):  cols>=512  && (cols&511)==0  (e.g. 512 shexp_down, 100% pre-PDL weight fetch!), 288 B / 576 B SMEM.
// - V17.3 micro-opts: 4-byte SIMD sm_86/sm_89 NVFP4 dequant, predicated tok_v[t] x_h loads (50-87.5% less L1TEX traffic at M<=4),
//   early strata_pdl_launch_dependents() right after reduction __syncthreads() (eliminates redundant 2nd barrier & overlaps y stores).
template <bool P6, int NT, bool USE_PDL, int KS>
__device__ __forceinline__ void gemm_nvfp4_dr_p6_incta_r8_impl(
    const uint8_t* __restrict__ w_ptr, int32_t rows, int32_t cols, int32_t row_bytes,
    float* __restrict__ y, const __half* __restrict__ x_h, int32_t M,
    float scale, float us2, uint8_t p6_bo, uint8_t moe_ef) {
  static_assert(NT == 1 || NT == 2, "gemm_nvfp4_dr_p6_incta_r8_impl supports NT in {1, 2}");
  static_assert(KS == 2 || KS == 4 || KS == 8, "gemm_nvfp4_dr_p6_incta_r8_impl supports KS in {2, 4, 8}");
  constexpr int M_MAX    = NT * 8;
  constexpr int KS_SHIFT = (KS == 8) ? 3 : ((KS == 4) ? 2 : 1);
  const int bx     = static_cast<int>(blockIdx.x);
  const int n_ctas = static_cast<int>(gridDim.x);
  const int q_rows = rows / n_ctas;
  const int rem_r  = rows - q_rows * n_ctas;
  const int r_beg  = bx * q_rows + ((bx < rem_r) ? bx : rem_r);
  const int r_cnt  = q_rows + ((bx < rem_r) ? 1 : 0);
  if (r_cnt <= 0 || r_beg >= rows) {
    if constexpr (USE_PDL) {
      strata_pdl_wait();
      strata_pdl_launch_dependents();
    }
    return;
  }
  const int r_end = r_beg + r_cnt;

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;   // 0..KS-1 -> K-split index
  const int lane = tid & 31;
  const int grp  = lane >> 2;  // 0..7 -> row offset within <=8-row tile
  const int t4   = lane & 3;
  const int g4   = lane & ~3;
  const int r0_cl = min(r_beg + grp, r_end - 1);
  const int sc_shift = (t4 & 1) * 16;

  const int k_elems = cols >> KS_SHIFT;  // multiple of 256, >= 256
  const int k_start = wid * k_elems;
  const int q_rb    = cols >> 1;
  const int eff_rb  = P6 ? q_rb : row_bytes;
  const int s6_rb   = nvfp4_p6_s6_row_bytes(cols);
  const int sc_off  = nvfp4_scale_off(cols);
  const int s2_off  = nvfp4_s2_off(cols);
  const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const float us2_scale = us2 * scale;
  const uint64_t pol = (moe_ef != 0u) ? strata_l2_evict_first_policy() : 0ULL;
  const uint8_t* s6_mat = P6 ? (w_ptr + static_cast<size_t>(rows) * q_rb) : nullptr;
  (void)row_bytes; (void)s6_rb; (void)sc_off; (void)s2_off; (void)bo4; (void)p6_bo; (void)s6_mat;

  auto load_w = [&](const void* p) -> uint4 {
    return (pol != 0ULL) ? ld_global_evict_first_u4(p, pol) : ldg_cs_u4(p);
  };
  auto issue_s16_p6 = [&](int r_cl, int k_abs) -> uint32_t {
    const int s6_off = ((k_abs >> 4) * 3) >> 2;
    const uint32_t* sp3 = reinterpret_cast<const uint32_t*>(s6_mat + static_cast<size_t>(r_cl) * s6_rb + s6_off);
    return (t4 < 3) ? __ldg(sp3 + t4) : 0u;
  };
  auto unpack_s16_p6 = [&](uint32_t sw, uint32_t& u_lo, uint32_t& u_hi) {
    const uint32_t w0 = __shfl_sync(0xFFFFFFFFu, sw, g4 + 0);
    const uint32_t w1 = __shfl_sync(0xFFFFFFFFu, sw, g4 + 1);
    const uint32_t w2 = __shfl_sync(0xFFFFFFFFu, sw, g4 + 2);
    const uint4 s16 = nvfp4_p6_unpack16(w0, w1, w2, bo4);
    u_lo = (t4 & 2) ? s16.y : s16.x;
    u_hi = (t4 & 2) ? s16.w : s16.z;
  };
  auto issue_s16_raw = [&](int r_cl, int k_abs) -> uint4 {
    return __ldg(reinterpret_cast<const uint4*>(
        w_ptr + static_cast<size_t>(r_cl) * row_bytes + sc_off + (k_abs >> 4)));
  };

  const uint8_t* wp0 = w_ptr + static_cast<size_t>(r0_cl) * eff_rb + (t4 << 4);

  // Pre-issue k_loc=0 and k_loc=128 weight + non-blocking scale loads BEFORE strata_pdl_wait()!
  uint4 q0_cur = load_w(wp0 + (k_start >> 1));
  uint32_t sw0 = 0u;
  uint4 sr0{};
  if constexpr (P6) sw0 = issue_s16_p6(r0_cl, k_start);
  else              sr0 = issue_s16_raw(r0_cl, k_start);
  uint4 q0_nxt = load_w(wp0 + ((k_start + 128) >> 1));

  if constexpr (USE_PDL) strata_pdl_wait();

  uint32_t u0_lo, u0_hi;
  if constexpr (P6) {
    unpack_s16_p6(sw0, u0_lo, u0_hi);
  } else {
    u0_lo = (t4 & 2) ? sr0.y : sr0.x;
    u0_hi = (t4 & 2) ? sr0.w : sr0.z;
  }

  float acc[NT * 4];
  #pragma unroll
  for (int i = 0; i < NT * 4; ++i) acc[i] = 0.0f;

  const __half* x_tok[NT];
  bool tok_v[NT];
  #pragma unroll
  for (int t = 0; t < NT; ++t) {
    const int tok_idx = (t << 3) + grp;
    tok_v[t] = (tok_idx < M);
    x_tok[t] = x_h + static_cast<size_t>(tok_v[t] ? tok_idx : 0) * cols;
  }

  auto run_k128 = [&](uint4 w0v, uint32_t u0, int k_off) {
    __half2 h0a, h0b;
    b32_fp8x2_scale_to_h2_pair(static_cast<uint16_t>(u0 >> sc_shift), h0a, h0b);
    auto do_w = [&](uint32_t w0, __half2 h0, int j) {
      __half2 d0, d1, d2, d3;
      dr_p6_dequant_u32_to_h2x4_for_scale(w0, d0, d1, d2, d3);
      const __half2 ha0 = __hmul2(d0, h0);
      const __half2 ha2 = __hmul2(d1, h0);
      const __half2 hb0 = __hmul2(d2, h0);
      const __half2 hb2 = __hmul2(d3, h0);
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&ha0);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&ha2);
      const uint32_t c0 = *reinterpret_cast<const uint32_t*>(&hb0);
      const uint32_t c2 = *reinterpret_cast<const uint32_t*>(&hb2);
      const int xk = k_off + (t4 << 5) + (j << 3);
      #pragma unroll
      for (int t = 0; t < NT; ++t) {
        const uint4 xv = tok_v[t]
            ? __ldg(reinterpret_cast<const uint4*>(x_tok[t] + xk))
            : make_uint4(0u, 0u, 0u, 0u);
        mma_m16n8k16_f16(acc[4 * t + 0], acc[4 * t + 1], acc[4 * t + 2], acc[4 * t + 3],
                         a0, a0, a2, a2, xv.x, xv.y);
        mma_m16n8k16_f16(acc[4 * t + 0], acc[4 * t + 1], acc[4 * t + 2], acc[4 * t + 3],
                         c0, c0, c2, c2, xv.z, xv.w);
      }
    };
    do_w(w0v.x, h0a, 0);
    do_w(w0v.y, h0a, 1);
    do_w(w0v.z, h0b, 2);
    do_w(w0v.w, h0b, 3);
  };

  for (int k_loc = 0; k_loc < k_elems; k_loc += 256) {
    const int k_abs = k_start + k_loc;
    const bool has_next = (k_loc + 256 < k_elems);
    run_k128(q0_cur, u0_lo, k_abs);
    if (has_next) {
      q0_cur = load_w(wp0 + ((k_abs + 256) >> 1));
      if constexpr (P6) sw0 = issue_s16_p6(r0_cl, k_abs + 256);
      else              sr0 = issue_s16_raw(r0_cl, k_abs + 256);
    }
    run_k128(q0_nxt, u0_hi, k_abs + 128);
    if (has_next) {
      q0_nxt = load_w(wp0 + ((k_abs + 384) >> 1));
      if constexpr (P6) {
        unpack_s16_p6(sw0, u0_lo, u0_hi);
      } else {
        u0_lo = (t4 & 2) ? sr0.y : sr0.x;
        u0_hi = (t4 & 2) ? sr0.w : sr0.z;
      }
    }
  }

  if constexpr (KS == 2) {
    __shared__ float s_red2[M_MAX][9];  // 288 B (NT=1) | 576 B (NT=2), stride 9 = 0 bank conflicts
    if (wid == 1) {
      #pragma unroll
      for (int t = 0; t < NT; ++t) {
        const int tok0 = (t << 3) + (t4 << 1);
        const int tok1 = tok0 + 1;
        if (tok0 < M) s_red2[tok0][grp] = acc[4 * t + 0];
        if (tok1 < M) s_red2[tok1][grp] = acc[4 * t + 1];
      }
    }
    __syncthreads();
    if constexpr (USE_PDL) strata_pdl_launch_dependents();
    if (wid == 0) {
      const int gr0 = r_beg + grp;
      if (gr0 < r_end) {
        const float ws2 = P6 ? us2_scale
                             : ((us2 > 0.0f) ? us2_scale
                                             : (__ldg(reinterpret_cast<const float*>(
                                                    w_ptr + static_cast<size_t>(r0_cl) * row_bytes + s2_off)) * scale));
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
          const int tok0 = (t << 3) + (t4 << 1);
          const int tok1 = tok0 + 1;
          if (tok0 < M) y[static_cast<size_t>(tok0) * rows + gr0] = (acc[4 * t + 0] + s_red2[tok0][grp]) * ws2;
          if (tok1 < M) y[static_cast<size_t>(tok1) * rows + gr0] = (acc[4 * t + 1] + s_red2[tok1][grp]) * ws2;
        }
      }
    }
  } else {
    __shared__ float s_red[KS][M_MAX][9];  // 1,152-2,304 B (NT=1) | 2,304-4,608 B (NT=2), stride 9 = 0 bank conflicts
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int tok0 = (t << 3) + (t4 << 1);
      const int tok1 = tok0 + 1;
      if (tok0 < M) s_red[wid][tok0][grp] = acc[4 * t + 0];
      if (tok1 < M) s_red[wid][tok1][grp] = acc[4 * t + 1];
    }
    __syncthreads();
    if constexpr (USE_PDL) strata_pdl_launch_dependents();

    if (tid < M * 8) {
      const int m  = tid >> 3;
      const int rl = tid & 7;
      const int gr = r_beg + rl;
      if (gr < r_end) {
        float sum;
        if constexpr (KS == 4) {
          sum = (s_red[0][m][rl] + s_red[1][m][rl]) +
                (s_red[2][m][rl] + s_red[3][m][rl]);
        } else {
          sum = s_red[0][m][rl];
          #pragma unroll
          for (int w = 1; w < KS; ++w) sum += s_red[w][m][rl];
        }
        const float ws2 = P6 ? us2_scale
                             : ((us2 > 0.0f) ? us2_scale
                                             : (__ldg(reinterpret_cast<const float*>(
                                                    w_ptr + static_cast<size_t>(gr) * row_bytes + s2_off)) * scale));
        y[static_cast<size_t>(m) * rows + gr] = sum * ws2;
      }
    }
  }
}

template <bool P6, int NT, bool USE_PDL = true>
__global__ __launch_bounds__(256, 2)
void k_gemm_nvfp4_dr_p6_incta_ks8_r8(
    const uint8_t* __restrict__ w_ptr, int32_t rows, int32_t cols, int32_t row_bytes,
    float* __restrict__ y, const __half* __restrict__ x_h, int32_t M,
    float scale, float us2, uint8_t p6_bo, uint8_t moe_ef) {
  gemm_nvfp4_dr_p6_incta_r8_impl<P6, NT, USE_PDL, 8>(
      w_ptr, rows, cols, row_bytes, y, x_h, M, scale, us2, p6_bo, moe_ef);
}

template <bool P6, int NT, bool USE_PDL = true>
__global__ __launch_bounds__(128, 4)
void k_gemm_nvfp4_dr_p6_incta_ks4(
    const uint8_t* __restrict__ w_ptr, int32_t rows, int32_t cols, int32_t row_bytes,
    float* __restrict__ y, const __half* __restrict__ x_h, int32_t M,
    float scale, float us2, uint8_t p6_bo, uint8_t moe_ef) {
  gemm_nvfp4_dr_p6_incta_r8_impl<P6, NT, USE_PDL, 4>(
      w_ptr, rows, cols, row_bytes, y, x_h, M, scale, us2, p6_bo, moe_ef);
}

template <bool P6, int NT, bool USE_PDL = true>
__global__ __launch_bounds__(64, 8)
void k_gemm_nvfp4_dr_p6_incta_ks2(
    const uint8_t* __restrict__ w_ptr, int32_t rows, int32_t cols, int32_t row_bytes,
    float* __restrict__ y, const __half* __restrict__ x_h, int32_t M,
    float scale, float us2, uint8_t p6_bo, uint8_t moe_ef) {
  gemm_nvfp4_dr_p6_incta_r8_impl<P6, NT, USE_PDL, 2>(
      w_ptr, rows, cols, row_bytes, y, x_h, M, scale, us2, p6_bo, moe_ef);
}

// Backward-compatible entry point (R=64, KS=8, b=128) forwarding to V15 pre-issued deterministic impl.
template <bool P6, int NT>
__global__ __launch_bounds__(128)
void k_gemm_nvfp4_dr_p6_r64_ks8(
    const uint8_t* __restrict__ w_ptr, int32_t rows, int32_t cols, int32_t row_bytes,
    float* __restrict__ y, const __half* __restrict__ x_h, int32_t M,
    float scale, float us2, uint8_t p6_bo, uint8_t moe_ef, int32_t slot) {
  gemm_nvfp4_dr_p6_impl<P6, NT, 64, 8, false, false>(
      w_ptr, rows, cols, row_bytes, y, x_h, M, scale, us2, p6_bo, moe_ef, slot);
}

// Launcher helper for DR-P6 R64/R32/R16/R12 with optional fused HC Combine + RMSNorm (honors STRATA_DR_P6_R64_CFG, STRATA_DR_P6_R64_RED & STRATA_DR_P6_WIDE_KS).
template <bool P6, int NT>
static inline bool launch_dr_p6_r64_hc_combine_nvfp4_cuda_t(
    const uint8_t* w_ptr, int32_t rows, int32_t cols, int32_t row_bytes,
    float* y, const __half* x_h, int32_t M,
    float scale, float us2, uint8_t p6_bo, uint8_t moe_ef, cudaStream_t stream,
    const StrataDrP6HcCombineArgs* hc_comb) {
  if (w_ptr == nullptr || x_h == nullptr || M < 1 || M > NT * 8 || M > 16 || rows < 256 || rows > 2560) {
    return false;
  }
  const bool cols_ok = (cols == 4096) ||
                       (strata_dr_p6_wide_ks_enabled() && hc_comb == nullptr && cols >= 512 && (cols & 511) == 0);
  if (!cols_ok) return false;
  const bool do_hc = (cols == 4096 && hc_comb != nullptr && strata_dr_p6_hc_fuse_enabled());
  if (do_hc) {
    if (M < 2 || rows < 1024 || rows > 2048 ||
        (rows & 3) != 0 || hc_comb->hc < 1 || hc_comb->hc > 4 ||
        (hc_comb->res_hc == nullptr && hc_comb->res_hc_bf16 == nullptr) ||
        hc_comb->inject == nullptr || hc_comb->next_gamma == nullptr || hc_comb->y_xn == nullptr ||
        (hc_comb->write_block_out && y == nullptr) ||
        (hc_comb->res_hc != nullptr && (reinterpret_cast<uintptr_t>(hc_comb->res_hc) & 15u) != 0u) ||
        (hc_comb->res_hc_bf16 != nullptr && (reinterpret_cast<uintptr_t>(hc_comb->res_hc_bf16) & 7u) != 0u) ||
        (reinterpret_cast<uintptr_t>(hc_comb->next_gamma) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(hc_comb->y_xn) & 15u) != 0u ||
        (hc_comb->y_bf16 != nullptr && (reinterpret_cast<uintptr_t>(hc_comb->y_bf16) & 7u) != 0u)) {
      return false;
    }
  } else if (y == nullptr) {
    return false;
  }
#ifdef STRATA_ENABLE_V16_ABLATIONS
  // V16 opt-in: In-CTA 8-warp K-split R=16 (explicit STRATA_DR_P6_INCTA_KS=1).
  if (!do_hc && M >= 2 && rows == 2048 && cols == 4096 && strata_dr_p6_incta_ks_enabled()) {
    const int32_t sms = strata_cuda_num_sms();
    if (sms > 0) {
      const int32_t min_ctas = (rows + 15) >> 4;
      const int32_t mult     = (min_ctas + sms - 1) / sms;
      const int32_t n_ctas   = (mult * sms <= rows) ? (mult * sms) : min_ctas;
      if (strata_dr_p6_pdl_enabled()) {
        strata_dr_p6_launch_pdl(k_gemm_nvfp4_dr_p6_incta_ks8<P6, NT, true>,
            dim3(n_ctas), dim3(256), 0, stream,
            w_ptr, rows, cols, row_bytes, y, x_h, M, scale, us2, p6_bo, moe_ef);
      } else {
        strata_dr_p6_launch_pdl(k_gemm_nvfp4_dr_p6_incta_ks8<P6, NT, false>,
            dim3(n_ctas), dim3(256), 0, stream,
            w_ptr, rows, cols, row_bytes, y, x_h, M, scale, us2, p6_bo, moe_ef);
      }
      return true;
    }
  }
#endif
  // V17.3 Dense Win: Wave-balanced In-CTA R<=8 KS={8,4,2} covering ALL single-matrix dense shapes:
  //   KS=8 (256 thr, 16 warps/SM on 5090): cols>=2048 && (cols&2047)==0 (ssm_out 4096, attn_o 4096, DF2 down 6144, fc 10240, wo/conv_proj/sel_hid_w 2048)
  //   KS=4 (128 thr):                      cols>=1024 && (cols&1023)==0 (1024, 3072, 5120, 7168)
  //   KS=2 (64 thr, 288 B SMEM):           cols>=512  && (cols&511)==0  (ffn_down_shexp 512, 1536, 2560)
  if (!do_hc && rows >= 256 && rows <= 2560 &&
      (cols == 4096 || (strata_dr_p6_wide_ks_enabled() && cols >= 512 && (cols & 511) == 0)) &&
      strata_dr_p6_incta_ks4_enabled()) {
    const int32_t sms = strata_cuda_num_sms();
    if (sms > 0) {
      const int32_t min_ctas = (rows + 7) >> 3;
      const int32_t mult     = (min_ctas + sms - 1) / sms;
      const int32_t n_ctas   = (mult * sms <= rows) ? (mult * sms) : min_ctas;
      const bool use_pdl     = strata_dr_p6_pdl_enabled();
      if (cols >= 2048 && (cols & 2047) == 0) {
        if (use_pdl) {
          strata_dr_p6_launch_pdl(k_gemm_nvfp4_dr_p6_incta_ks8_r8<P6, NT, true>,
              dim3(n_ctas), dim3(256), 0, stream,
              w_ptr, rows, cols, row_bytes, y, x_h, M, scale, us2, p6_bo, moe_ef);
        } else {
          strata_dr_p6_launch_pdl(k_gemm_nvfp4_dr_p6_incta_ks8_r8<P6, NT, false>,
              dim3(n_ctas), dim3(256), 0, stream,
              w_ptr, rows, cols, row_bytes, y, x_h, M, scale, us2, p6_bo, moe_ef);
        }
      } else if (cols >= 1024 && (cols & 1023) == 0) {
        if (use_pdl) {
          strata_dr_p6_launch_pdl(k_gemm_nvfp4_dr_p6_incta_ks4<P6, NT, true>,
              dim3(n_ctas), dim3(128), 0, stream,
              w_ptr, rows, cols, row_bytes, y, x_h, M, scale, us2, p6_bo, moe_ef);
        } else {
          strata_dr_p6_launch_pdl(k_gemm_nvfp4_dr_p6_incta_ks4<P6, NT, false>,
              dim3(n_ctas), dim3(128), 0, stream,
              w_ptr, rows, cols, row_bytes, y, x_h, M, scale, us2, p6_bo, moe_ef);
        }
      } else {
        if (use_pdl) {
          strata_dr_p6_launch_pdl(k_gemm_nvfp4_dr_p6_incta_ks2<P6, NT, true>,
              dim3(n_ctas), dim3(64), 0, stream,
              w_ptr, rows, cols, row_bytes, y, x_h, M, scale, us2, p6_bo, moe_ef);
        } else {
          strata_dr_p6_launch_pdl(k_gemm_nvfp4_dr_p6_incta_ks2<P6, NT, false>,
              dim3(n_ctas), dim3(64), 0, stream,
              w_ptr, rows, cols, row_bytes, y, x_h, M, scale, us2, p6_bo, moe_ef);
        }
      }
      return true;
    }
  }
  // Legacy g_strata_dr_yk / g_strata_dr_y scratch bounds guard (rows <= 2048, M >= 2, cols >= 2048).
  if (M < 2 || rows < 1024 || rows > 2048 || cols < 2048) return false;
  const int dr_slot = strata_dr_p6_stream_slot(stream);
  if (dr_slot < 0) return false;
  int cfg = strata_dr_p6_r64_cfg();
  if (!do_hc && cols != 4096) {
    if (cols == 2048) {
      if (M <= 8 || strata_v7_dense_ks4_enabled()) return false; // Route to k_gemm_nvfp4_f16in_r8_ks4_t (0 y_tmp, 0 atomics, balanced grid)
      cfg = 3; // R_CTA=16, K_SPLITS=2, b=32 (256 CTAs @ rows=2048)
    } else if (cols >= 4096 && (cols & 2047) == 0) {
      cfg = 1; // R_CTA=32, K_SPLITS=8, b=64 (512 CTAs @ rows=2048: 6144, 8192, 10240)
    } else if (cols >= 3072 && (cols & 1023) == 0) {
      cfg = 2; // R_CTA=16, K_SPLITS=4, b=32 (512 CTAs @ rows=2048: 3072, 5120, 7168)
    } else {
      cfg = 3; // R_CTA=16, K_SPLITS=2, b=32 (256 CTAs @ rows=2048: remaining (cols & 511) == 0)
    }
  }
  if (do_hc) {
    const StrataDrP6HcCombineArgs hc_val = *hc_comb;
    switch (cfg) {
      case 0:
        strata_dr_p6_launch_pdl(k_gemm_nvfp4_dr_p6_hc_combine_t<P6, NT, 64, 8>,
            dim3((rows + 63) >> 6, 8), dim3(128), 0, stream,
            w_ptr, rows, cols, row_bytes, y, x_h, M, scale, us2, p6_bo, moe_ef, dr_slot, hc_val);
        return true;
      case 2:
        strata_dr_p6_launch_pdl(k_gemm_nvfp4_dr_p6_hc_combine_t<P6, NT, 16, 4>,
            dim3((rows + 15) >> 4, 4), dim3(32), 0, stream,
            w_ptr, rows, cols, row_bytes, y, x_h, M, scale, us2, p6_bo, moe_ef, dr_slot, hc_val);
        return true;
      case 3:
        strata_dr_p6_launch_pdl(k_gemm_nvfp4_dr_p6_hc_combine_t<P6, NT, 16, 2>,
            dim3((rows + 15) >> 4, 2), dim3(32), 0, stream,
            w_ptr, rows, cols, row_bytes, y, x_h, M, scale, us2, p6_bo, moe_ef, dr_slot, hc_val);
        return true;
      case 4:
        strata_dr_p6_launch_pdl(k_gemm_nvfp4_dr_p6_hc_combine_t<P6, NT, 16, 1>,
            dim3((rows + 15) >> 4, 1), dim3(32), 0, stream,
            w_ptr, rows, cols, row_bytes, y, x_h, M, scale, us2, p6_bo, moe_ef, dr_slot, hc_val);
        return true;
      case 1:
      case 5:
      default:
        strata_dr_p6_launch_pdl(k_gemm_nvfp4_dr_p6_hc_combine_t<P6, NT, 32, 8>,
            dim3((rows + 31) >> 5, 8), dim3(64), 0, stream,
            w_ptr, rows, cols, row_bytes, y, x_h, M, scale, us2, p6_bo, moe_ef, dr_slot, hc_val);
        return true;
    }
  }
  const bool use_red = strata_dr_p6_r64_red_enabled();
  auto launch_cfg = [&](auto red_tag) {
    constexpr bool RED = decltype(red_tag)::value;
    switch (cfg) {
      case 0:
        strata_dr_p6_launch_pdl(k_gemm_nvfp4_dr_p6_t<P6, NT, 64, 8, RED>,
            dim3((rows + 63) >> 6, 8), dim3(128), 0, stream,
            w_ptr, rows, cols, row_bytes, y, x_h, M, scale, us2, p6_bo, moe_ef, dr_slot);
        return true;
      case 2:
        strata_dr_p6_launch_pdl(k_gemm_nvfp4_dr_p6_t<P6, NT, 16, 4, RED>,
            dim3((rows + 15) >> 4, 4), dim3(32), 0, stream,
            w_ptr, rows, cols, row_bytes, y, x_h, M, scale, us2, p6_bo, moe_ef, dr_slot);
        return true;
      case 3:
        strata_dr_p6_launch_pdl(k_gemm_nvfp4_dr_p6_t<P6, NT, 16, 2, RED>,
            dim3((rows + 15) >> 4, 2), dim3(32), 0, stream,
            w_ptr, rows, cols, row_bytes, y, x_h, M, scale, us2, p6_bo, moe_ef, dr_slot);
        return true;
      case 4:
        strata_dr_p6_launch_pdl(k_gemm_nvfp4_dr_p6_t<P6, NT, 16, 1, false>,
            dim3((rows + 15) >> 4, 1), dim3(32), 0, stream,
            w_ptr, rows, cols, row_bytes, y, x_h, M, scale, us2, p6_bo, moe_ef, dr_slot);
        return true;
      case 5:
        strata_dr_p6_launch_pdl(k_gemm_nvfp4_dr_p6_t<P6, NT, 12, 2, RED>,
            dim3((rows + 11) / 12, 2), dim3(32), 0, stream,
            w_ptr, rows, cols, row_bytes, y, x_h, M, scale, us2, p6_bo, moe_ef, dr_slot);
        return true;
      case 1:
      default:
        strata_dr_p6_launch_pdl(k_gemm_nvfp4_dr_p6_t<P6, NT, 32, 8, RED>,
            dim3((rows + 31) >> 5, 8), dim3(64), 0, stream,
            w_ptr, rows, cols, row_bytes, y, x_h, M, scale, us2, p6_bo, moe_ef, dr_slot);
        return true;
    }
  };
  return use_red ? launch_cfg(std::integral_constant<bool, true>{})
                 : launch_cfg(std::integral_constant<bool, false>{});
}

// Public entry point for flash.cu (ssm_out / attn_o -> fused k_hc_combine_rmsnorm_f4_batch epilogue).
// Returns false if unsupported/disabled so caller falls back cleanly to unfused GEMM + combine.
static inline bool launch_dr_p6_r64_hc_combine_nvfp4_cuda(
    const RawMatrixDesc* m0, float* d_block_out,
    const __half* x_h, int32_t M, float scale,
    const StrataDrP6HcCombineArgs& hc_comb, cudaStream_t stream) {
  if (!m0 || m0->ptr == nullptr || x_h == nullptr || !strata_dense_dr_p6_enabled() ||
      !strata_dr_p6_hc_fuse_enabled() || !strata_dense_8row_enabled() || !strata_dense_ks4_enabled()) {
    return false;
  }
  if (M < 2 || M > 16 || m0->cols != 4096 || m0->rows < 1024 || m0->rows > 2048 ||
      (reinterpret_cast<uintptr_t>(m0->ptr) & 15u) != 0u ||
      (reinterpret_cast<uintptr_t>(x_h) & 15u) != 0u) {
    return false;
  }
  const bool is_p6 = (m0->p6_dense_active != 0u);
  if (!is_p6 && (!strata_v7_dense_ks4_enabled() || (m0->row_bytes & 15) != 0)) return false;
  const uint8_t dr_ef = (!strata_no_moe_evict_first()) ? 1u : 0u;
  if (M <= 8) {
    return is_p6
        ? launch_dr_p6_r64_hc_combine_nvfp4_cuda_t<true,  1>(m0->ptr, m0->rows, m0->cols, m0->row_bytes, d_block_out, x_h, M, scale, m0->uniform_s2, m0->p6_dense_base_off, dr_ef, stream, &hc_comb)
        : launch_dr_p6_r64_hc_combine_nvfp4_cuda_t<false, 1>(m0->ptr, m0->rows, m0->cols, m0->row_bytes, d_block_out, x_h, M, scale, m0->uniform_s2, m0->p6_dense_base_off, dr_ef, stream, &hc_comb);
  }
  return is_p6
      ? launch_dr_p6_r64_hc_combine_nvfp4_cuda_t<true,  2>(m0->ptr, m0->rows, m0->cols, m0->row_bytes, d_block_out, x_h, M, scale, m0->uniform_s2, m0->p6_dense_base_off, dr_ef, stream, &hc_comb)
      : launch_dr_p6_r64_hc_combine_nvfp4_cuda_t<false, 2>(m0->ptr, m0->rows, m0->cols, m0->row_bytes, d_block_out, x_h, M, scale, m0->uniform_s2, m0->p6_dense_base_off, dr_ef, stream, &hc_comb);
}

// Direct-Register Row-Parallel R=32 (b=64) or R=16 (b=32) K-Split=1 Multi-Matrix (1..4) Exact W4A16 m16n8k16 GEMM (M=2..16, cols==2048).
// ZERO SMEM, ZERO __syncthreads(), ZERO atomics, ZERO scratch. Supports P6, non-P6, and hoisted MIXED_P6 (CTA-uniform p6_act).
// V14-B / v14.1: R=32 b=64 default (R=16 b=32 opt-in), single q0/q8 load (v13 reg footprint),
//        hoisted MIXED_P6 branch, and HAS_BA extended to NT<=2 (M<=16) with m0+=8 loop (unrolled acc_b[8], evict_first on last pass only).
// Benchmarked on RTX 5090 sm_120a:
//   ssm_qkv+gate (2048->8192+4096): 12.37 us -> 9.88 us (1,378.5 GB/s, -0.083 ms/r over 35x)
//   attn_576     (2048->9216):      10.05 us -> 8.56 us (1,204.6 GB/s, -0.015 ms/r over 10x)
template <bool P6, int NT, bool MIXED_P6 = false, bool HAS_BA = false, int R_CTA = 32, bool V2 = false, bool W1_BA = false, bool SLIDE = false>
__global__ __launch_bounds__((R_CTA == 16) ? 32 : 64,
                             (R_CTA == 16) ? ((NT == 1) ? 16 : 12) : ((NT == 1) ? 8 : 6))
void k_gemm_multi_nvfp4_dr_p6_r32_ks1_ef(
    const uint8_t* __restrict__ w0, int32_t r0_tot, int32_t rb0, float* __restrict__ y0,
    const uint8_t* __restrict__ w1, int32_t r1_tot, int32_t rb1, float* __restrict__ y1,
    const uint8_t* __restrict__ w2, int32_t r2_tot, int32_t rb2, float* __restrict__ y2,
    const uint8_t* __restrict__ w3, int32_t r3_tot, int32_t rb3, float* __restrict__ y3,
    int32_t cols, const __half* __restrict__ x_h, int32_t M, float scale,
    float us2_0, float us2_1, float us2_2, float us2_3,
    uint8_t p6_bo0, uint8_t p6_bo1, uint8_t p6_bo2, uint8_t p6_bo3, uint8_t moe_ef,
    uint8_t p6_a0, uint8_t p6_a1, uint8_t p6_a2, uint8_t p6_a3,
    const uint8_t* __restrict__ ba0 = nullptr, int32_t bar0 = 0, int32_t barb0 = 0, float* __restrict__ bay0 = nullptr,
    const uint8_t* __restrict__ ba1 = nullptr, int32_t bar1 = 0, int32_t barb1 = 0, float* __restrict__ bay1 = nullptr) {
  static_assert(NT >= 1 && NT <= 4, "k_gemm_multi_nvfp4_dr_p6_r32_ks1_ef supports NT in {1, 2, 3, 4}");
  static_assert(R_CTA == 16 || R_CTA == 32, "k_gemm_multi_nvfp4_dr_p6_r32_ks1_ef supports R_CTA in {16, 32}");
  constexpr int R_SHIFT = (R_CTA == 16) ? 4 : 5;
  constexpr int R_MASK  = R_CTA - 1;
  const int b0 = (r0_tot + R_MASK) >> R_SHIFT;
  const int b1 = w1 ? ((r1_tot + R_MASK) >> R_SHIFT) : 0;
  const int b2 = w2 ? ((r2_tot + R_MASK) >> R_SHIFT) : 0;
  const int b3 = w3 ? ((r3_tot + R_MASK) >> R_SHIFT) : 0;
  const int b_nv = b0 + b1 + b2 + b3;
  // v15.4: R_CTA==16 uses 1 row/CTA for HAS_BA (acc_b[8] only; 768+64=832 CTAs = 4.89 waves on 170 SMs, 2.1% tail).
  const int b_ba0 = (HAS_BA && ba0 && bar0 > 0) ? ((R_CTA == 16) ? bar0 : ((bar0 + 1) >> 1)) : 0;
  const int b_ba1 = (HAS_BA && ba1 && bar1 > 0) ? ((R_CTA == 16) ? bar1 : ((bar1 + 1) >> 1)) : 0;
  const int b_ba  = b_ba0 + b_ba1;
  const int raw_bx = static_cast<int>(blockIdx.x);
  int bx = raw_bx;
  const uint64_t pol = (moe_ef != 0u) ? strata_l2_evict_first_policy() : 0ULL;
  if constexpr (HAS_BA && NT <= 2) {
    // V15 (V2=true) / v15.4 (W1_BA=true): place HAS_BA at bx=0..b_ba-1 (Wave 1 instead of Wave 3!).
    constexpr bool BA_WAVE1 = (V2 || W1_BA);
    const bool is_ba = BA_WAVE1 ? (raw_bx < b_ba) : (raw_bx >= b_nv);
    if (is_ba) {
      const int tid_b = threadIdx.x;
      const int lane_b = tid_b & 31;
      const int wid_b = (R_CTA == 16) ? 0 : (tid_b >> 5);
      const int bi_b = BA_WAVE1 ? raw_bx : (raw_bx - b_nv);
      const bool is1 = (bi_b >= b_ba0);
      const int rows_b = is1 ? bar1 : bar0;
      const uint8_t* wp_b = is1 ? ba1 : ba0;
      float* yb_b = is1 ? bay1 : bay0;
      const int rb_b = is1 ? barb1 : barb0;
      const int r_base = (R_CTA == 16) ? (is1 ? (bi_b - b_ba0) : bi_b)
                                       : ((is1 ? (bi_b - b_ba0) : bi_b) << 1);
      const int r_b = r_base + wid_b;
      if (!wp_b || !yb_b || r_b >= rows_b) {
        strata_pdl_wait();
        strata_pdl_launch_dependents();
        return;
      }
      const uint4* x8 = reinterpret_cast<const uint4*>(x_h);
      const int cols8 = cols >> 3;
      const uint4* w8 = reinterpret_cast<const uint4*>(wp_b + static_cast<size_t>(r_b) * rb_b);
      strata_pdl_wait();
      if constexpr (V2) {
        float acc_b[NT * 8];
        #pragma unroll
        for (int i = 0; i < NT * 8; ++i) acc_b[i] = 0.0f;
        for (int j = lane_b; j < cols8; j += 32) {
          const uint4 wv = (pol != 0ULL) ? ld_global_evict_first_u4(w8 + j, pol) : ldg_cs_u4(w8 + j);
          const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
          const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
          const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
          const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
          #pragma unroll
          for (int dm = 0; dm < NT * 8; ++dm) {
            if (dm < M) {
              const uint4 xv = __ldg(x8 + static_cast<size_t>(dm) * cols8 + j);
              const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
              const float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
              const float2 a2 = __half22float2(*reinterpret_cast<const __half2*>(&xv.z));
              const float2 a3 = __half22float2(*reinterpret_cast<const __half2*>(&xv.w));
              acc_b[dm] = fmaf(f0.x, a0.x, fmaf(f0.y, a0.y, fmaf(f1.x, a1.x, fmaf(f1.y, a1.y,
                          fmaf(f2.x, a2.x, fmaf(f2.y, a2.y, fmaf(f3.x, a3.x, fmaf(f3.y, a3.y, acc_b[dm]))))))));
            }
          }
        }
        #pragma unroll
        for (int dm = 0; dm < NT * 8; ++dm) {
          if (dm < M) {
            const float v = warp_reduce_sum(acc_b[dm]);
            if (lane_b == 0) yb_b[static_cast<size_t>(dm) * rows_b + r_b] = v * scale;
          }
        }
        strata_pdl_launch_dependents();
      } else {
        for (int m0 = 0; m0 < M; m0 += 8) {
          const int mc = min(8, M - m0);
          bool is_last_m;
          if constexpr (NT == 1) is_last_m = true;
          else                   is_last_m = (m0 + 8 >= M);
          float acc_b[8];
          #pragma unroll
          for (int i = 0; i < 8; ++i) acc_b[i] = 0.0f;
          for (int j = lane_b; j < cols8; j += 32) {
            const uint4 wv = is_last_m
                ? ((pol != 0ULL) ? ld_global_evict_first_u4(w8 + j, pol) : ldg_cs_u4(w8 + j))
                : __ldg(w8 + j);
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
            #pragma unroll
            for (int dm = 0; dm < 8; ++dm) {
              if (dm < mc) {
                const uint4 xv = __ldg(x8 + static_cast<size_t>(m0 + dm) * cols8 + j);
                const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
                const float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
                const float2 a2 = __half22float2(*reinterpret_cast<const __half2*>(&xv.z));
                const float2 a3 = __half22float2(*reinterpret_cast<const __half2*>(&xv.w));
                acc_b[dm] = fmaf(f0.x, a0.x, fmaf(f0.y, a0.y, fmaf(f1.x, a1.x, fmaf(f1.y, a1.y,
                            fmaf(f2.x, a2.x, fmaf(f2.y, a2.y, fmaf(f3.x, a3.x, fmaf(f3.y, a3.y, acc_b[dm]))))))));
              }
            }
          }
          #pragma unroll
          for (int dm = 0; dm < 8; ++dm) {
            if (dm < mc) {
              const float v = warp_reduce_sum(acc_b[dm]);
              if (lane_b == 0) yb_b[static_cast<size_t>(m0 + dm) * rows_b + r_b] = v * scale;
            }
          }
          if (is_last_m) strata_pdl_launch_dependents();
        }
      }
      return;
    }
    if constexpr (BA_WAVE1) bx = raw_bx - b_ba;
  }
  const uint8_t* w_ptr = nullptr;
  float* y = nullptr;
  int32_t rows = 0, row_bytes = 0, r_cta = 0;
  float us2 = 0.0f;
  uint8_t p6_bo = 0u, p6_act = 0u;
  if (bx < b0)                     { w_ptr = w0; rows = r0_tot; row_bytes = rb0; y = y0; r_cta = bx << R_SHIFT;                  us2 = us2_0; p6_bo = p6_bo0; p6_act = p6_a0; }
  else if (bx < b0 + b1)           { w_ptr = w1; rows = r1_tot; row_bytes = rb1; y = y1; r_cta = (bx - b0) << R_SHIFT;           us2 = us2_1; p6_bo = p6_bo1; p6_act = p6_a1; }
  else if (bx < b0 + b1 + b2)      { w_ptr = w2; rows = r2_tot; row_bytes = rb2; y = y2; r_cta = (bx - b0 - b1) << R_SHIFT;      us2 = us2_2; p6_bo = p6_bo2; p6_act = p6_a2; }
  else if (bx < b_nv)              { w_ptr = w3; rows = r3_tot; row_bytes = rb3; y = y3; r_cta = (bx - b0 - b1 - b2) << R_SHIFT; us2 = us2_3; p6_bo = p6_bo3; p6_act = p6_a3; }
  else return;
  if (r_cta >= rows) return;
  if (cols <= 0 || M <= 0) {
    strata_pdl_wait();
    strata_pdl_launch_dependents();
    return;
  }

  const int q_rb    = cols >> 1;
  const int tid     = threadIdx.x;
  const int wid     = (R_CTA == 16) ? 0 : (tid >> 5);
  const int lane    = tid & 31;
  const int grp     = lane >> 2;
  const int t4      = lane & 3;
  const int g4      = lane & ~3;
  const int ra0     = (R_CTA == 16) ? grp : (wid * 16 + grp);
  const int r0_cl   = min(r_cta + ra0, rows - 1);
  const int r8_cl   = min(r_cta + ra0 + 8, rows - 1);
  const int sc_shift = (t4 & 1) * 16;
  (void)row_bytes; (void)p6_bo; (void)p6_act;

  auto load_w = [&](const void* p) -> uint4 {
    return (pol != 0ULL) ? ld_global_evict_first_u4(p, pol) : ldg_cs_u4(p);
  };

  auto run_mat = [&](auto is_p6_tag) {
    constexpr bool IS_P6 = decltype(is_p6_tag)::value;
    const int eff_rb = IS_P6 ? q_rb : row_bytes;
    const int s6_rb  = IS_P6 ? nvfp4_p6_s6_row_bytes(cols) : 0;
    const int sc_off = IS_P6 ? 0 : nvfp4_scale_off(cols);
    const int s2_off = IS_P6 ? 0 : nvfp4_s2_off(cols);
    const uint32_t bo4 = IS_P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
    const uint8_t* s6_mat = IS_P6 ? (w_ptr + static_cast<size_t>(rows) * q_rb) : nullptr;
    (void)s6_rb; (void)sc_off; (void)s2_off; (void)bo4; (void)s6_mat;

    auto issue_s16_p6 = [&](int r_cl, int k_abs) -> uint32_t {
      const int s6_off = ((k_abs >> 4) * 3) >> 2;
      const uint32_t* sp3 = reinterpret_cast<const uint32_t*>(s6_mat + static_cast<size_t>(r_cl) * s6_rb + s6_off);
      return (t4 < 3) ? __ldg(sp3 + t4) : 0u;
    };
    auto unpack_s16_p6 = [&](uint32_t sw, uint32_t& u_lo, uint32_t& u_hi) {
      const uint32_t w0_s = __shfl_sync(0xFFFFFFFFu, sw, g4 + 0);
      const uint32_t w1_s = __shfl_sync(0xFFFFFFFFu, sw, g4 + 1);
      const uint32_t w2_s = __shfl_sync(0xFFFFFFFFu, sw, g4 + 2);
      const uint4 s16 = nvfp4_p6_unpack16(w0_s, w1_s, w2_s, bo4);
      u_lo = (t4 & 2) ? s16.y : s16.x;
      u_hi = (t4 & 2) ? s16.w : s16.z;
    };

    float acc[NT * 4];
    #pragma unroll
    for (int i = 0; i < NT * 4; ++i) acc[i] = 0.0f;

    const __half* x_tok[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      x_tok[t] = x_h + static_cast<size_t>(min((t << 3) + grp, M - 1)) * cols;
    }

    auto run_k128 = [&](uint4 w0v, uint4 w8v, uint32_t u0, uint32_t u8, int k_off) {
      __half2 h0a, h0b, h8a, h8b;
      b32_fp8x2_scale_to_h2_pair(static_cast<uint16_t>(u0 >> sc_shift), h0a, h0b);
      b32_fp8x2_scale_to_h2_pair(static_cast<uint16_t>(u8 >> sc_shift), h8a, h8b);
      auto do_w = [&](uint32_t w0, uint32_t w8, __half2 h0, __half2 h8, int j) {
        if constexpr (NT == 1) {
          const int xk = k_off + (t4 << 5) + (j << 3);
          if constexpr (R_CTA == 16) {
            {
              const uint2 xv0 = __ldg(reinterpret_cast<const uint2*>(x_tok[0] + xk));
              const __half2 ha0 = __hmul2(fp4x2_to_h2_for_scale(static_cast<uint8_t>(w0)),      h0);
              const __half2 ha1 = __hmul2(fp4x2_to_h2_for_scale(static_cast<uint8_t>(w8)),      h8);
              const __half2 ha2 = __hmul2(fp4x2_to_h2_for_scale(static_cast<uint8_t>(w0 >> 8)), h0);
              const __half2 ha3 = __hmul2(fp4x2_to_h2_for_scale(static_cast<uint8_t>(w8 >> 8)), h8);
              mma_m16n8k16_f16(acc[0], acc[1], acc[2], acc[3],
                               *reinterpret_cast<const uint32_t*>(&ha0),
                               *reinterpret_cast<const uint32_t*>(&ha1),
                               *reinterpret_cast<const uint32_t*>(&ha2),
                               *reinterpret_cast<const uint32_t*>(&ha3), xv0.x, xv0.y);
            }
            {
              const uint2 xv1 = __ldg(reinterpret_cast<const uint2*>(x_tok[0] + xk + 4));
              const __half2 hb0 = __hmul2(fp4x2_to_h2_for_scale(static_cast<uint8_t>(w0 >> 16)), h0);
              const __half2 hb1 = __hmul2(fp4x2_to_h2_for_scale(static_cast<uint8_t>(w8 >> 16)), h8);
              const __half2 hb2 = __hmul2(fp4x2_to_h2_for_scale(static_cast<uint8_t>(w0 >> 24)), h0);
              const __half2 hb3 = __hmul2(fp4x2_to_h2_for_scale(static_cast<uint8_t>(w8 >> 24)), h8);
              mma_m16n8k16_f16(acc[0], acc[1], acc[2], acc[3],
                               *reinterpret_cast<const uint32_t*>(&hb0),
                               *reinterpret_cast<const uint32_t*>(&hb1),
                               *reinterpret_cast<const uint32_t*>(&hb2),
                               *reinterpret_cast<const uint32_t*>(&hb3), xv1.x, xv1.y);
            }
          } else {
            const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_tok[0] + xk));
            {
              const __half2 ha0 = __hmul2(fp4x2_to_h2_for_scale(static_cast<uint8_t>(w0)),      h0);
              const __half2 ha1 = __hmul2(fp4x2_to_h2_for_scale(static_cast<uint8_t>(w8)),      h8);
              const __half2 ha2 = __hmul2(fp4x2_to_h2_for_scale(static_cast<uint8_t>(w0 >> 8)), h0);
              const __half2 ha3 = __hmul2(fp4x2_to_h2_for_scale(static_cast<uint8_t>(w8 >> 8)), h8);
              mma_m16n8k16_f16(acc[0], acc[1], acc[2], acc[3],
                               *reinterpret_cast<const uint32_t*>(&ha0),
                               *reinterpret_cast<const uint32_t*>(&ha1),
                               *reinterpret_cast<const uint32_t*>(&ha2),
                               *reinterpret_cast<const uint32_t*>(&ha3), xv.x, xv.y);
            }
            {
              const __half2 hb0 = __hmul2(fp4x2_to_h2_for_scale(static_cast<uint8_t>(w0 >> 16)), h0);
              const __half2 hb1 = __hmul2(fp4x2_to_h2_for_scale(static_cast<uint8_t>(w8 >> 16)), h8);
              const __half2 hb2 = __hmul2(fp4x2_to_h2_for_scale(static_cast<uint8_t>(w0 >> 24)), h0);
              const __half2 hb3 = __hmul2(fp4x2_to_h2_for_scale(static_cast<uint8_t>(w8 >> 24)), h8);
              mma_m16n8k16_f16(acc[0], acc[1], acc[2], acc[3],
                               *reinterpret_cast<const uint32_t*>(&hb0),
                               *reinterpret_cast<const uint32_t*>(&hb1),
                               *reinterpret_cast<const uint32_t*>(&hb2),
                               *reinterpret_cast<const uint32_t*>(&hb3), xv.z, xv.w);
            }
          }
          return;
        }
        const __half2 ha0 = __hmul2(fp4x2_to_h2_for_scale(static_cast<uint8_t>(w0)),       h0);
        const __half2 ha1 = __hmul2(fp4x2_to_h2_for_scale(static_cast<uint8_t>(w8)),       h8);
        const __half2 ha2 = __hmul2(fp4x2_to_h2_for_scale(static_cast<uint8_t>(w0 >> 8)),  h0);
        const __half2 ha3 = __hmul2(fp4x2_to_h2_for_scale(static_cast<uint8_t>(w8 >> 8)),  h8);
        const __half2 hb0 = __hmul2(fp4x2_to_h2_for_scale(static_cast<uint8_t>(w0 >> 16)), h0);
        const __half2 hb1 = __hmul2(fp4x2_to_h2_for_scale(static_cast<uint8_t>(w8 >> 16)), h8);
        const __half2 hb2 = __hmul2(fp4x2_to_h2_for_scale(static_cast<uint8_t>(w0 >> 24)), h0);
        const __half2 hb3 = __hmul2(fp4x2_to_h2_for_scale(static_cast<uint8_t>(w8 >> 24)), h8);
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&ha0);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&ha1);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&ha2);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&ha3);
        const uint32_t c0 = *reinterpret_cast<const uint32_t*>(&hb0);
        const uint32_t c1 = *reinterpret_cast<const uint32_t*>(&hb1);
        const uint32_t c2 = *reinterpret_cast<const uint32_t*>(&hb2);
        const uint32_t c3 = *reinterpret_cast<const uint32_t*>(&hb3);
        const int xk = k_off + (t4 << 5) + (j << 3);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
          const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_tok[t] + xk));
          mma_m16n8k16_f16(acc[4 * t + 0], acc[4 * t + 1], acc[4 * t + 2], acc[4 * t + 3],
                           a0, a1, a2, a3, xv.x, xv.y);
          mma_m16n8k16_f16(acc[4 * t + 0], acc[4 * t + 1], acc[4 * t + 2], acc[4 * t + 3],
                           c0, c1, c2, c3, xv.z, xv.w);
        }
      };
      do_w(w0v.x, w8v.x, h0a, h8a, 0);
      do_w(w0v.y, w8v.y, h0a, h8a, 1);
      do_w(w0v.z, w8v.z, h0b, h8b, 2);
      do_w(w0v.w, w8v.w, h0b, h8b, 3);
    };

    // V16 (SLIDE=true): 1-step sliding 128-col q0/q8 + compressed 4-reg scale buffer with pre-PDL k_abs=0,128 loads.
    // V15 (V2=true): k_abs+128 q0/q8 prefetch ahead of run_k128 (and ahead of strata_pdl_wait() on k_abs==0).
    // Requires cols >= 256 && (cols & 255) == 0 (enforced by dispatcher).
    const int sc_hi = (t4 & 2) ? 1 : 0;
    (void)g4; (void)sc_hi;
    const uint8_t* wp0 = w_ptr + static_cast<size_t>(r0_cl) * eff_rb + (t4 << 4);
    const uint8_t* wp8 = w_ptr + static_cast<size_t>(r8_cl) * eff_rb + (t4 << 4);
    if constexpr (SLIDE) {
      uint4 q0_cur = load_w(wp0);
      uint4 q8_cur = load_w(wp8);
      uint32_t sw0 = 0u, sw8 = 0u;
      uint32_t u0_lo = 0u, u0_hi = 0u, u8_lo = 0u, u8_hi = 0u;
      if constexpr (IS_P6) {
        sw0 = issue_s16_p6(r0_cl, 0);
        sw8 = issue_s16_p6(r8_cl, 0);
      } else {
        const uint32_t* sp0 = reinterpret_cast<const uint32_t*>(
            w_ptr + static_cast<size_t>(r0_cl) * row_bytes + sc_off) + sc_hi;
        const uint32_t* sp8 = reinterpret_cast<const uint32_t*>(
            w_ptr + static_cast<size_t>(r8_cl) * row_bytes + sc_off) + sc_hi;
        u0_lo = __ldg(sp0); u0_hi = __ldg(sp0 + 2);
        u8_lo = __ldg(sp8); u8_hi = __ldg(sp8 + 2);
      }
      uint4 q0_nxt = load_w(wp0 + (128 >> 1));
      uint4 q8_nxt = load_w(wp8 + (128 >> 1));
      strata_pdl_wait();
      if constexpr (IS_P6) {
        unpack_s16_p6(sw0, u0_lo, u0_hi);
        unpack_s16_p6(sw8, u8_lo, u8_hi);
      }
      for (int k_abs = 0; k_abs < cols; k_abs += 256) {
        const bool has_next = (k_abs + 256 < cols);
        run_k128(q0_cur, q8_cur, u0_lo, u8_lo, k_abs);
        uint32_t u0_lo_n = 0u, u0_hi_n = 0u, u8_lo_n = 0u, u8_hi_n = 0u;
        if (has_next) {
          q0_cur = load_w(wp0 + ((k_abs + 256) >> 1));
          q8_cur = load_w(wp8 + ((k_abs + 256) >> 1));
          if constexpr (IS_P6) {
            sw0 = issue_s16_p6(r0_cl, k_abs + 256);
            sw8 = issue_s16_p6(r8_cl, k_abs + 256);
          } else {
            const uint32_t* sp0 = reinterpret_cast<const uint32_t*>(
                w_ptr + static_cast<size_t>(r0_cl) * row_bytes + sc_off + ((k_abs + 256) >> 4)) + sc_hi;
            const uint32_t* sp8 = reinterpret_cast<const uint32_t*>(
                w_ptr + static_cast<size_t>(r8_cl) * row_bytes + sc_off + ((k_abs + 256) >> 4)) + sc_hi;
            u0_lo_n = __ldg(sp0); u0_hi_n = __ldg(sp0 + 2);
            u8_lo_n = __ldg(sp8); u8_hi_n = __ldg(sp8 + 2);
          }
        }
        run_k128(q0_nxt, q8_nxt, u0_hi, u8_hi, k_abs + 128);
        if (has_next) {
          q0_nxt = load_w(wp0 + ((k_abs + 384) >> 1));
          q8_nxt = load_w(wp8 + ((k_abs + 384) >> 1));
          if constexpr (IS_P6) {
            unpack_s16_p6(sw0, u0_lo, u0_hi);
            unpack_s16_p6(sw8, u8_lo, u8_hi);
          } else {
            u0_lo = u0_lo_n; u0_hi = u0_hi_n;
            u8_lo = u8_lo_n; u8_hi = u8_hi_n;
          }
        }
      }
    } else {
      for (int k_abs = 0; k_abs < cols; k_abs += 256) {
        if constexpr (V2) {
          const uint4 q0 = load_w(wp0 + (k_abs >> 1));
          const uint4 q8 = load_w(wp8 + (k_abs >> 1));
          uint32_t sw0 = 0u, sw8 = 0u;
          uint32_t u0_lo = 0u, u0_hi = 0u, u8_lo = 0u, u8_hi = 0u;
          if constexpr (IS_P6) {
            sw0 = issue_s16_p6(r0_cl, k_abs);
            sw8 = issue_s16_p6(r8_cl, k_abs);
          } else {
            const uint32_t* sp0 = reinterpret_cast<const uint32_t*>(
                w_ptr + static_cast<size_t>(r0_cl) * row_bytes + sc_off + (k_abs >> 4)) + sc_hi;
            const uint32_t* sp8 = reinterpret_cast<const uint32_t*>(
                w_ptr + static_cast<size_t>(r8_cl) * row_bytes + sc_off + (k_abs >> 4)) + sc_hi;
            u0_lo = __ldg(sp0); u0_hi = __ldg(sp0 + 2);
            u8_lo = __ldg(sp8); u8_hi = __ldg(sp8 + 2);
          }
          const uint4 q0_n = load_w(wp0 + ((k_abs + 128) >> 1));
          const uint4 q8_n = load_w(wp8 + ((k_abs + 128) >> 1));
          if (k_abs == 0) strata_pdl_wait();
          if constexpr (IS_P6) {
            unpack_s16_p6(sw0, u0_lo, u0_hi);
            unpack_s16_p6(sw8, u8_lo, u8_hi);
          }
          run_k128(q0,   q8,   u0_lo, u8_lo, k_abs);
          run_k128(q0_n, q8_n, u0_hi, u8_hi, k_abs + 128);
        } else {
          uint4 q0 = load_w(wp0 + (k_abs >> 1));
          uint4 q8 = load_w(wp8 + (k_abs >> 1));
          uint32_t sw0 = 0u, sw8 = 0u;
          uint32_t u0_lo = 0u, u0_hi = 0u, u8_lo = 0u, u8_hi = 0u;
          if constexpr (IS_P6) {
            sw0 = issue_s16_p6(r0_cl, k_abs);
            sw8 = issue_s16_p6(r8_cl, k_abs);
          } else {
            const uint32_t* sp0 = reinterpret_cast<const uint32_t*>(
                w_ptr + static_cast<size_t>(r0_cl) * row_bytes + sc_off + (k_abs >> 4)) + sc_hi;
            const uint32_t* sp8 = reinterpret_cast<const uint32_t*>(
                w_ptr + static_cast<size_t>(r8_cl) * row_bytes + sc_off + (k_abs >> 4)) + sc_hi;
            u0_lo = __ldg(sp0); u0_hi = __ldg(sp0 + 2);
            u8_lo = __ldg(sp8); u8_hi = __ldg(sp8 + 2);
          }
          if (k_abs == 0) strata_pdl_wait();
          if constexpr (IS_P6) {
            unpack_s16_p6(sw0, u0_lo, u0_hi);
            unpack_s16_p6(sw8, u8_lo, u8_hi);
          }
          run_k128(q0, q8, u0_lo, u8_lo, k_abs);
          q0 = load_w(wp0 + ((k_abs + 128) >> 1));
          q8 = load_w(wp8 + ((k_abs + 128) >> 1));
          run_k128(q0, q8, u0_hi, u8_hi, k_abs + 128);
        }
      }
    }

    const float us2_scale = us2 * scale;
    const float ws2_0 = (IS_P6 || us2 > 0.0f)
        ? us2_scale
        : (__ldg(reinterpret_cast<const float*>(w_ptr + static_cast<size_t>(r0_cl) * row_bytes + s2_off)) * scale);
    const float ws2_8 = (IS_P6 || us2 > 0.0f)
        ? us2_scale
        : (__ldg(reinterpret_cast<const float*>(w_ptr + static_cast<size_t>(r8_cl) * row_bytes + s2_off)) * scale);
    const int gr0 = r_cta + ra0;
    const int gr8 = gr0 + 8;
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int tok0 = (t << 3) + (t4 << 1);
      const int tok1 = tok0 + 1;
      if (gr0 < rows) {
        if (tok0 < M) y[static_cast<size_t>(tok0) * rows + gr0] = acc[4 * t + 0] * ws2_0;
        if (tok1 < M) y[static_cast<size_t>(tok1) * rows + gr0] = acc[4 * t + 1] * ws2_0;
      }
      if (gr8 < rows) {
        if (tok0 < M) y[static_cast<size_t>(tok0) * rows + gr8] = acc[4 * t + 2] * ws2_8;
        if (tok1 < M) y[static_cast<size_t>(tok1) * rows + gr8] = acc[4 * t + 3] * ws2_8;
      }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if constexpr (R_CTA == 32) __syncthreads();
    strata_pdl_launch_dependents();
#endif
  };
  if constexpr (MIXED_P6) {
    if (p6_act != 0u) run_mat(std::integral_constant<bool, true>{});
    else              run_mat(std::integral_constant<bool, false>{});
  } else {
    run_mat(std::integral_constant<bool, P6>{});
  }
}

// =============================================================================
// [V17.3] Wave-Balanced Multi-Matrix Direct-Register 0-ULP Bit-Exact KS=1 Kernel (`wb_r8_ks1`)
// - Grid: exact mult*sms CTAs via strata_apportion_multi_ctas(r_arr, 16, c_ba, sms, c_mat) -> 0% wave tail!
//   GDN (8192+4096+BA): 850 CTAs (5.0/SM, 10 warps/SM) on 5090, 820 (10.0/SM) on 3090, 896 on 4090.
//   GQA (8192+512+512): 680 CTAs (4.0/SM, 8 warps/SM)  on 5090, 656 (8.0/SM)  on 3090, 640 on 4090.
//   DF2 QKV (5120):     340 CTAs (2.0/SM, 4 warps/SM)  on 5090, 328 (4.0/SM)  on 3090, 384 on 4090.
// - Block: dim3(64) (2 warps/CTA); each warp owns <=8 rows (`w0_cnt=(r_cnt+1)>>1`) with KS=1:
//   * 0-ULP BIT-EXACT to k_gemm_multi_nvfp4_dr_p6_r32_ks1_ef (identical KS=1 FP32 sum order -> identical greedy SHA, 0.000000 KL!).
//   * 0 B SMEM, 0 reduction barriers (0 barriers total on sm_86/sm_89!), HALF live weight/scale/dequant regs vs dual-row r32/wb_ks2.
//   * Wave-1 HAS_BA with pre-PDL + 1-step pipelined BF16 weight loads.
//   * Pre-PDL 256-col weight + non-blocking P6 scale prefetch, 1-half-step sliding weight prefetch, SIMD sm_86/sm_89 dequant,
//     predicated tok_v[t] x_h loads for M<=4 fast path.
// =============================================================================
template <bool P6, int NT, bool MIXED_P6 = false, bool HAS_BA = false, bool USE_PDL = true>
__global__ __launch_bounds__(64, (NT == 1) ? 8 : 6)
void k_gemm_multi_nvfp4_dr_p6_wb_r8_ks1(
    const uint8_t* __restrict__ w0, int32_t r0_tot, int32_t rb0, int32_t c0, float* __restrict__ y0,
    const uint8_t* __restrict__ w1, int32_t r1_tot, int32_t rb1, int32_t c1, float* __restrict__ y1,
    const uint8_t* __restrict__ w2, int32_t r2_tot, int32_t rb2, int32_t c2, float* __restrict__ y2,
    const uint8_t* __restrict__ w3, int32_t r3_tot, int32_t rb3, int32_t c3, float* __restrict__ y3,
    int32_t cols, const __half* __restrict__ x_h, int32_t M, float scale,
    float us2_0, float us2_1, float us2_2, float us2_3,
    uint8_t p6_bo0, uint8_t p6_bo1, uint8_t p6_bo2, uint8_t p6_bo3, uint8_t moe_ef,
    uint8_t p6_a0, uint8_t p6_a1, uint8_t p6_a2, uint8_t p6_a3,
    const uint8_t* __restrict__ ba0 = nullptr, int32_t bar0 = 0, int32_t barb0 = 0, float* __restrict__ bay0 = nullptr,
    const uint8_t* __restrict__ ba1 = nullptr, int32_t bar1 = 0, int32_t barb1 = 0, float* __restrict__ bay1 = nullptr) {
  static_assert(NT == 1 || NT == 2, "k_gemm_multi_nvfp4_dr_p6_wb_r8_ks1 supports NT in {1, 2}");
  const int raw_bx = static_cast<int>(blockIdx.x);
  const uint64_t pol = (moe_ef != 0u) ? strata_l2_evict_first_policy() : 0ULL;

  int bx = raw_bx;
  if constexpr (HAS_BA) {
    const int c_ba0 = (ba0 != nullptr && bar0 > 0) ? ((bar0 + 1) >> 1) : 0;
    const int c_ba1 = (ba1 != nullptr && bar1 > 0) ? ((bar1 + 1) >> 1) : 0;
    const int c_ba  = c_ba0 + c_ba1;
    if (raw_bx < c_ba) {
      const int tid_b  = static_cast<int>(threadIdx.x);
      const int lane_b = tid_b & 31;
      const int wid_b  = tid_b >> 5;  // 0 or 1 -> 2 BF16 rows per CTA
      const bool is1   = (raw_bx >= c_ba0);
      const int rows_b = is1 ? bar1 : bar0;
      const uint8_t* wp_b = is1 ? ba1 : ba0;
      float* yb_b = is1 ? bay1 : bay0;
      const int rb_b = is1 ? barb1 : barb0;
      const int r_b = ((is1 ? (raw_bx - c_ba0) : raw_bx) << 1) + wid_b;
      const bool row_ok = (wp_b != nullptr && yb_b != nullptr && r_b < rows_b);
      const int cols8 = cols >> 3;
      const uint4* w8 = row_ok ? reinterpret_cast<const uint4*>(wp_b + static_cast<size_t>(r_b) * rb_b) : nullptr;
      uint4 wv0{};
      if (row_ok && lane_b < cols8) {
        if constexpr (NT == 1) {
          wv0 = (pol != 0ULL) ? ld_global_evict_first_u4(w8 + lane_b, pol) : ldg_cs_u4(w8 + lane_b);
        } else {
          wv0 = (M <= 8)
              ? ((pol != 0ULL) ? ld_global_evict_first_u4(w8 + lane_b, pol) : ldg_cs_u4(w8 + lane_b))
              : __ldg(w8 + lane_b);
        }
      }
      if constexpr (USE_PDL) strata_pdl_wait();
      if (row_ok) {
        const uint4* x8 = reinterpret_cast<const uint4*>(x_h);
        for (int m0 = 0; m0 < M; m0 += 8) {
          const int mc = min(8, M - m0);
          const bool is_last_m = (NT == 1) ? true : (m0 + 8 >= M);
          auto load_ba = [&](int idx) -> uint4 {
            return is_last_m
                ? ((pol != 0ULL) ? ld_global_evict_first_u4(w8 + idx, pol) : ldg_cs_u4(w8 + idx))
                : __ldg(w8 + idx);
          };
          float acc_b[8];
          #pragma unroll
          for (int i = 0; i < 8; ++i) acc_b[i] = 0.0f;
          if (lane_b < cols8) {
            uint4 wv = (m0 == 0) ? wv0 : load_ba(lane_b);
            for (int j = lane_b; j < cols8; j += 32) {
              uint4 wv_nxt{};
              const int j_nxt = j + 32;
              if (j_nxt < cols8) wv_nxt = load_ba(j_nxt);
              const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
              const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
              const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
              const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
              #pragma unroll
              for (int dm = 0; dm < 8; ++dm) {
                if (dm < mc) {
                  const uint4 xv = __ldg(x8 + static_cast<size_t>(m0 + dm) * cols8 + j);
                  const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
                  const float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
                  const float2 a2 = __half22float2(*reinterpret_cast<const __half2*>(&xv.z));
                  const float2 a3 = __half22float2(*reinterpret_cast<const __half2*>(&xv.w));
                  acc_b[dm] = fmaf(f0.x, a0.x, fmaf(f0.y, a0.y, fmaf(f1.x, a1.x, fmaf(f1.y, a1.y,
                              fmaf(f2.x, a2.x, fmaf(f2.y, a2.y, fmaf(f3.x, a3.x, fmaf(f3.y, a3.y, acc_b[dm]))))))));
                }
              }
              wv = wv_nxt;
            }
          }
          #pragma unroll
          for (int dm = 0; dm < 8; ++dm) {
            if (dm < mc) {
              const float v = warp_reduce_sum(acc_b[dm]);
              if (lane_b == 0) yb_b[static_cast<size_t>(m0 + dm) * rows_b + r_b] = v * scale;
            }
          }
        }
      }
      if constexpr (USE_PDL) {
        __syncthreads();
        strata_pdl_launch_dependents();
      }
      return;
    }
    bx = raw_bx - c_ba;
  }

  const uint8_t* w_ptr = nullptr;
  float* y = nullptr;
  int32_t rows = 0, row_bytes = 0, mat_ctas = 0, local_bx = 0;
  float us2 = 0.0f;
  uint8_t p6_bo = 0u, p6_act = 0u;
  if (bx < c0)                     { w_ptr = w0; rows = r0_tot; row_bytes = rb0; y = y0; mat_ctas = c0; local_bx = bx;              us2 = us2_0; p6_bo = p6_bo0; p6_act = p6_a0; }
  else if (bx < c0 + c1)           { w_ptr = w1; rows = r1_tot; row_bytes = rb1; y = y1; mat_ctas = c1; local_bx = bx - c0;         us2 = us2_1; p6_bo = p6_bo1; p6_act = p6_a1; }
  else if (bx < c0 + c1 + c2)      { w_ptr = w2; rows = r2_tot; row_bytes = rb2; y = y2; mat_ctas = c2; local_bx = bx - c0 - c1;    us2 = us2_2; p6_bo = p6_bo2; p6_act = p6_a2; }
  else if (bx < c0 + c1 + c2 + c3) { w_ptr = w3; rows = r3_tot; row_bytes = rb3; y = y3; mat_ctas = c3; local_bx = bx - c0 - c1 - c2; us2 = us2_3; p6_bo = p6_bo3; p6_act = p6_a3; }
  else {
    if constexpr (USE_PDL) {
      strata_pdl_wait();
      strata_pdl_launch_dependents();
    }
    return;
  }

  const int q_rows = rows / mat_ctas;
  const int rem_r  = rows - q_rows * mat_ctas;
  const int r_beg  = local_bx * q_rows + ((local_bx < rem_r) ? local_bx : rem_r);
  const int r_cnt  = q_rows + ((local_bx < rem_r) ? 1 : 0);
  if (r_cnt <= 0 || r_beg >= rows || cols <= 0) {
    if constexpr (USE_PDL) {
      strata_pdl_wait();
      strata_pdl_launch_dependents();
    }
    return;
  }
  const int r_end = r_beg + r_cnt;

  const int tid   = static_cast<int>(threadIdx.x);
  const int wid   = tid >> 5;   // 0 or 1 -> split <=16 CTA rows evenly into <=8 rows/warp
  const int lane  = tid & 31;
  const int grp   = lane >> 2;  // 0..7
  const int t4    = lane & 3;
  const int g4    = lane & ~3;
  const int w0_cnt = (r_cnt + 1) >> 1;
  const int w_beg  = (wid == 0) ? r_beg : (r_beg + w0_cnt);
  const int w_end  = (wid == 0) ? (r_beg + w0_cnt) : r_end;
  const bool warp_active = (w_beg < w_end);
  const int r0_cl  = warp_active ? min(w_beg + grp, w_end - 1) : r_beg;
  const int sc_shift = (t4 & 1) * 16;
  const int q_rb     = cols >> 1;
  (void)row_bytes; (void)p6_bo; (void)p6_act;

  auto load_w = [&](const void* p) -> uint4 {
    return (pol != 0ULL) ? ld_global_evict_first_u4(p, pol) : ldg_cs_u4(p);
  };

  auto run_mat = [&](auto is_p6_tag) {
    constexpr bool IS_P6 = decltype(is_p6_tag)::value;
    const int eff_rb = IS_P6 ? q_rb : row_bytes;
    const int s6_rb  = IS_P6 ? nvfp4_p6_s6_row_bytes(cols) : 0;
    const int sc_off = IS_P6 ? 0 : nvfp4_scale_off(cols);
    const int s2_off = IS_P6 ? 0 : nvfp4_s2_off(cols);
    const uint32_t bo4 = IS_P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
    const uint8_t* s6_mat = IS_P6 ? (w_ptr + static_cast<size_t>(rows) * q_rb) : nullptr;
    (void)s6_rb; (void)sc_off; (void)s2_off; (void)bo4; (void)s6_mat;

    auto issue_s16_p6 = [&](int r_cl, int k_abs) -> uint32_t {
      const int s6_off = ((k_abs >> 4) * 3) >> 2;
      const uint32_t* sp3 = reinterpret_cast<const uint32_t*>(s6_mat + static_cast<size_t>(r_cl) * s6_rb + s6_off);
      return (t4 < 3) ? __ldg(sp3 + t4) : 0u;
    };
    auto unpack_s16_p6 = [&](uint32_t sw, uint32_t& u_lo, uint32_t& u_hi) {
      const uint32_t w0_s = __shfl_sync(0xFFFFFFFFu, sw, g4 + 0);
      const uint32_t w1_s = __shfl_sync(0xFFFFFFFFu, sw, g4 + 1);
      const uint32_t w2_s = __shfl_sync(0xFFFFFFFFu, sw, g4 + 2);
      const uint4 s16 = nvfp4_p6_unpack16(w0_s, w1_s, w2_s, bo4);
      u_lo = (t4 & 2) ? s16.y : s16.x;
      u_hi = (t4 & 2) ? s16.w : s16.z;
    };
    auto issue_s16_raw = [&](int r_cl, int k_abs) -> uint4 {
      return __ldg(reinterpret_cast<const uint4*>(
          w_ptr + static_cast<size_t>(r_cl) * row_bytes + sc_off + (k_abs >> 4)));
    };

    const uint8_t* wp0 = w_ptr + static_cast<size_t>(r0_cl) * eff_rb + (t4 << 4);

    // Pre-issue k_abs=0 and k_abs=128 weight + non-blocking scale loads BEFORE strata_pdl_wait()!
    uint4 q0_cur{}, q0_nxt{}, sr0{};
    uint32_t sw0 = 0u;
    if (warp_active) {
      q0_cur = load_w(wp0);
      if constexpr (IS_P6) sw0 = issue_s16_p6(r0_cl, 0);
      else                 sr0 = issue_s16_raw(r0_cl, 0);
      q0_nxt = load_w(wp0 + (128 >> 1));
    }

    if constexpr (USE_PDL) strata_pdl_wait();

    float acc[NT * 4];
    #pragma unroll
    for (int i = 0; i < NT * 4; ++i) acc[i] = 0.0f;

    if (warp_active) {
      uint32_t u0_lo, u0_hi;
      if constexpr (IS_P6) {
        unpack_s16_p6(sw0, u0_lo, u0_hi);
      } else {
        u0_lo = (t4 & 2) ? sr0.y : sr0.x;
        u0_hi = (t4 & 2) ? sr0.w : sr0.z;
      }

      const __half* x_tok[NT];
      bool tok_v[NT];
      #pragma unroll
      for (int t = 0; t < NT; ++t) {
        const int tok_idx = (t << 3) + grp;
        tok_v[t] = (tok_idx < M);
        x_tok[t] = x_h + static_cast<size_t>(tok_v[t] ? tok_idx : 0) * cols;
      }

      auto run_k128 = [&](uint4 w0v, uint32_t u0, int k_off) {
        __half2 h0a, h0b;
        b32_fp8x2_scale_to_h2_pair(static_cast<uint16_t>(u0 >> sc_shift), h0a, h0b);
        auto do_w = [&](uint32_t w0_b, __half2 h0, int j) {
          __half2 d0, d1, d2, d3;
          dr_p6_dequant_u32_to_h2x4_for_scale(w0_b, d0, d1, d2, d3);
          const __half2 ha0 = __hmul2(d0, h0);
          const __half2 ha2 = __hmul2(d1, h0);
          const __half2 hb0 = __hmul2(d2, h0);
          const __half2 hb2 = __hmul2(d3, h0);
          const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&ha0);
          const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&ha2);
          const uint32_t c0_r = *reinterpret_cast<const uint32_t*>(&hb0);
          const uint32_t c2_r = *reinterpret_cast<const uint32_t*>(&hb2);
          const int xk = k_off + (t4 << 5) + (j << 3);
          #pragma unroll
          for (int t = 0; t < NT; ++t) {
            const uint4 xv = tok_v[t]
                ? __ldg(reinterpret_cast<const uint4*>(x_tok[t] + xk))
                : make_uint4(0u, 0u, 0u, 0u);
            mma_m16n8k16_f16(acc[4 * t + 0], acc[4 * t + 1], acc[4 * t + 2], acc[4 * t + 3],
                             a0, a0, a2, a2, xv.x, xv.y);
            mma_m16n8k16_f16(acc[4 * t + 0], acc[4 * t + 1], acc[4 * t + 2], acc[4 * t + 3],
                             c0_r, c0_r, c2_r, c2_r, xv.z, xv.w);
          }
        };
        do_w(w0v.x, h0a, 0);
        do_w(w0v.y, h0a, 1);
        do_w(w0v.z, h0b, 2);
        do_w(w0v.w, h0b, 3);
      };

      for (int k_abs = 0; k_abs < cols; k_abs += 256) {
        const bool has_next = (k_abs + 256 < cols);
        run_k128(q0_cur, u0_lo, k_abs);
        if (has_next) {
          q0_cur = load_w(wp0 + ((k_abs + 256) >> 1));
          if constexpr (IS_P6) sw0 = issue_s16_p6(r0_cl, k_abs + 256);
          else                 sr0 = issue_s16_raw(r0_cl, k_abs + 256);
        }
        run_k128(q0_nxt, u0_hi, k_abs + 128);
        if (has_next) {
          q0_nxt = load_w(wp0 + ((k_abs + 384) >> 1));
          if constexpr (IS_P6) {
            unpack_s16_p6(sw0, u0_lo, u0_hi);
          } else {
            u0_lo = (t4 & 2) ? sr0.y : sr0.x;
            u0_hi = (t4 & 2) ? sr0.w : sr0.z;
          }
        }
      }
    }

    if constexpr (USE_PDL) {
      __syncthreads();
      strata_pdl_launch_dependents();
    }

    if (warp_active) {
      const int gr0 = w_beg + grp;
      if (gr0 < w_end) {
        const float us2_scale = us2 * scale;
        const float ws2_0 = (IS_P6 || us2 > 0.0f)
            ? us2_scale
            : (__ldg(reinterpret_cast<const float*>(w_ptr + static_cast<size_t>(r0_cl) * row_bytes + s2_off)) * scale);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
          const int tok0 = (t << 3) + (t4 << 1);
          const int tok1 = tok0 + 1;
          if (tok0 < M) y[static_cast<size_t>(tok0) * rows + gr0] = acc[4 * t + 0] * ws2_0;
          if (tok1 < M) y[static_cast<size_t>(tok1) * rows + gr0] = acc[4 * t + 1] * ws2_0;
        }
      }
    }
  };
  if constexpr (MIXED_P6) {
    if (p6_act != 0u) run_mat(std::integral_constant<bool, true>{});
    else              run_mat(std::integral_constant<bool, false>{});
  } else {
    run_mat(std::integral_constant<bool, P6>{});
  }
}

// =============================================================================
// [V17.1 / V17.3] Wave-Balanced Multi-Matrix Direct-Register In-CTA K-Split NVFP4 Kernels
// - `k_gemm_multi_nvfp4_dr_p6_wb_ks2`: opt-in (STRATA_DR_P6_MULTI_WB=1) R<=16 rows/CTA, KS=2 in-CTA (block=64, 2 warps/CTA).
// - `k_gemm_multi_nvfp4_dr_p6_wb_ks4<..., KS={4,8}>`: R<=8 rows/CTA, KS=8 (256 thr, cols%2048==0) or KS=4 (128 thr),
//   1,152-2,304 B (NT=1) / 2,304-4,608 B (NT=2) bank-conflict-free SMEM reduction, exact mult*sms CTAs (0% tail!),
//   split-issue non-blocking scale prefetch, 0 global atomics, 0 global scratch, 100% deterministic.
//   Targets multi-matrix tot_rows in [512, 3072] (DF2 KV 2048/1024, unfused Shexp Gate+Up 512+512).
// =============================================================================
template <bool P6, int NT, bool MIXED_P6 = false, bool HAS_BA = false, bool USE_PDL = true>
__global__ __launch_bounds__(64, (NT == 1) ? 8 : 6)
void k_gemm_multi_nvfp4_dr_p6_wb_ks2(
    const uint8_t* __restrict__ w0, int32_t r0_tot, int32_t rb0, int32_t c0, float* __restrict__ y0,
    const uint8_t* __restrict__ w1, int32_t r1_tot, int32_t rb1, int32_t c1, float* __restrict__ y1,
    const uint8_t* __restrict__ w2, int32_t r2_tot, int32_t rb2, int32_t c2, float* __restrict__ y2,
    const uint8_t* __restrict__ w3, int32_t r3_tot, int32_t rb3, int32_t c3, float* __restrict__ y3,
    int32_t cols, const __half* __restrict__ x_h, int32_t M, float scale,
    float us2_0, float us2_1, float us2_2, float us2_3,
    uint8_t p6_bo0, uint8_t p6_bo1, uint8_t p6_bo2, uint8_t p6_bo3, uint8_t moe_ef,
    uint8_t p6_a0, uint8_t p6_a1, uint8_t p6_a2, uint8_t p6_a3,
    const uint8_t* __restrict__ ba0 = nullptr, int32_t bar0 = 0, int32_t barb0 = 0, float* __restrict__ bay0 = nullptr,
    const uint8_t* __restrict__ ba1 = nullptr, int32_t bar1 = 0, int32_t barb1 = 0, float* __restrict__ bay1 = nullptr) {
  static_assert(NT == 1 || NT == 2, "k_gemm_multi_nvfp4_dr_p6_wb_ks2 supports NT in {1, 2}");
  constexpr int M_MAX = NT * 8;
  const int raw_bx = static_cast<int>(blockIdx.x);
  const uint64_t pol = (moe_ef != 0u) ? strata_l2_evict_first_policy() : 0ULL;

  int bx = raw_bx;
  if constexpr (HAS_BA) {
    const int c_ba0 = (ba0 != nullptr && bar0 > 0) ? ((bar0 + 1) >> 1) : 0;
    const int c_ba1 = (ba1 != nullptr && bar1 > 0) ? ((bar1 + 1) >> 1) : 0;
    const int c_ba  = c_ba0 + c_ba1;
    if (raw_bx < c_ba) {
      const int tid_b  = static_cast<int>(threadIdx.x);
      const int lane_b = tid_b & 31;
      const int wid_b  = tid_b >> 5;  // 0 or 1 -> 2 BF16 rows per CTA
      const bool is1   = (raw_bx >= c_ba0);
      const int rows_b = is1 ? bar1 : bar0;
      const uint8_t* wp_b = is1 ? ba1 : ba0;
      float* yb_b = is1 ? bay1 : bay0;
      const int rb_b = is1 ? barb1 : barb0;
      const int r_b = ((is1 ? (raw_bx - c_ba0) : raw_bx) << 1) + wid_b;
      const bool row_ok = (wp_b != nullptr && yb_b != nullptr && r_b < rows_b);
      const int cols8 = cols >> 3;
      const uint4* w8 = row_ok ? reinterpret_cast<const uint4*>(wp_b + static_cast<size_t>(r_b) * rb_b) : nullptr;
      // Pre-issue first 16B BF16 weight chunk BEFORE strata_pdl_wait().
      uint4 wv0{};
      if (row_ok && lane_b < cols8) {
        if constexpr (NT == 1) {
          wv0 = (pol != 0ULL) ? ld_global_evict_first_u4(w8 + lane_b, pol) : ldg_cs_u4(w8 + lane_b);
        } else {
          wv0 = (M <= 8)
              ? ((pol != 0ULL) ? ld_global_evict_first_u4(w8 + lane_b, pol) : ldg_cs_u4(w8 + lane_b))
              : __ldg(w8 + lane_b);
        }
      }
      if constexpr (USE_PDL) strata_pdl_wait();
      if (row_ok) {
        const uint4* x8 = reinterpret_cast<const uint4*>(x_h);
        for (int m0 = 0; m0 < M; m0 += 8) {
          const int mc = min(8, M - m0);
          const bool is_last_m = (NT == 1) ? true : (m0 + 8 >= M);
          float acc_b[8];
          #pragma unroll
          for (int i = 0; i < 8; ++i) acc_b[i] = 0.0f;
          for (int j = lane_b; j < cols8; j += 32) {
            const uint4 wv = (m0 == 0 && j == lane_b)
                ? wv0
                : (is_last_m
                       ? ((pol != 0ULL) ? ld_global_evict_first_u4(w8 + j, pol) : ldg_cs_u4(w8 + j))
                       : __ldg(w8 + j));
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
            #pragma unroll
            for (int dm = 0; dm < 8; ++dm) {
              if (dm < mc) {
                const uint4 xv = __ldg(x8 + static_cast<size_t>(m0 + dm) * cols8 + j);
                const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
                const float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
                const float2 a2 = __half22float2(*reinterpret_cast<const __half2*>(&xv.z));
                const float2 a3 = __half22float2(*reinterpret_cast<const __half2*>(&xv.w));
                acc_b[dm] = fmaf(f0.x, a0.x, fmaf(f0.y, a0.y, fmaf(f1.x, a1.x, fmaf(f1.y, a1.y,
                            fmaf(f2.x, a2.x, fmaf(f2.y, a2.y, fmaf(f3.x, a3.x, fmaf(f3.y, a3.y, acc_b[dm]))))))));
              }
            }
          }
          #pragma unroll
          for (int dm = 0; dm < 8; ++dm) {
            if (dm < mc) {
              const float v = warp_reduce_sum(acc_b[dm]);
              if (lane_b == 0) yb_b[static_cast<size_t>(m0 + dm) * rows_b + r_b] = v * scale;
            }
          }
        }
      }
      if constexpr (USE_PDL) {
        __syncthreads();
        strata_pdl_launch_dependents();
      }
      return;
    }
    bx = raw_bx - c_ba;
  }

  const uint8_t* w_ptr = nullptr;
  float* y = nullptr;
  int32_t rows = 0, row_bytes = 0, mat_ctas = 0, local_bx = 0;
  float us2 = 0.0f;
  uint8_t p6_bo = 0u, p6_act = 0u;
  if (bx < c0)                   { w_ptr = w0; rows = r0_tot; row_bytes = rb0; y = y0; mat_ctas = c0; local_bx = bx;              us2 = us2_0; p6_bo = p6_bo0; p6_act = p6_a0; }
  else if (bx < c0 + c1)         { w_ptr = w1; rows = r1_tot; row_bytes = rb1; y = y1; mat_ctas = c1; local_bx = bx - c0;         us2 = us2_1; p6_bo = p6_bo1; p6_act = p6_a1; }
  else if (bx < c0 + c1 + c2)    { w_ptr = w2; rows = r2_tot; row_bytes = rb2; y = y2; mat_ctas = c2; local_bx = bx - c0 - c1;    us2 = us2_2; p6_bo = p6_bo2; p6_act = p6_a2; }
  else if (bx < c0 + c1 + c2 + c3) { w_ptr = w3; rows = r3_tot; row_bytes = rb3; y = y3; mat_ctas = c3; local_bx = bx - c0 - c1 - c2; us2 = us2_3; p6_bo = p6_bo3; p6_act = p6_a3; }
  else {
    if constexpr (USE_PDL) {
      strata_pdl_wait();
      strata_pdl_launch_dependents();
    }
    return;
  }

  const int q_rows = rows / mat_ctas;
  const int rem_r  = rows - q_rows * mat_ctas;
  const int r_beg  = local_bx * q_rows + ((local_bx < rem_r) ? local_bx : rem_r);
  const int r_cnt  = q_rows + ((local_bx < rem_r) ? 1 : 0);
  if (r_cnt <= 0 || r_beg >= rows || cols <= 0) {
    if constexpr (USE_PDL) {
      strata_pdl_wait();
      strata_pdl_launch_dependents();
    }
    return;
  }
  const int r_end = r_beg + r_cnt;

  const int tid   = static_cast<int>(threadIdx.x);
  const int wid   = tid >> 5;   // 0 or 1 -> K-split index
  const int lane  = tid & 31;
  const int grp   = lane >> 2;  // 0..7
  const int t4    = lane & 3;
  const int g4    = lane & ~3;
  const int r0_cl = min(r_beg + grp,     r_end - 1);
  const int r8_cl = min(r_beg + grp + 8, r_end - 1);
  const int sc_shift = (t4 & 1) * 16;

  const int k_elems = cols >> 1;  // cols / 2 (multiple of 256, >= 256)
  const int k_start = wid * k_elems;
  const int q_rb    = cols >> 1;
  (void)row_bytes; (void)p6_bo; (void)p6_act;

  auto load_w = [&](const void* p) -> uint4 {
    return (pol != 0ULL) ? ld_global_evict_first_u4(p, pol) : ldg_cs_u4(p);
  };

  __shared__ float s_red[M_MAX][17];  // 544 B (NT=1) | 1,088 B (NT=2), stride 17 = 0 bank conflicts

  auto run_mat = [&](auto is_p6_tag) {
    constexpr bool IS_P6 = decltype(is_p6_tag)::value;
    const int eff_rb = IS_P6 ? q_rb : row_bytes;
    const int s6_rb  = IS_P6 ? nvfp4_p6_s6_row_bytes(cols) : 0;
    const int sc_off = IS_P6 ? 0 : nvfp4_scale_off(cols);
    const int s2_off = IS_P6 ? 0 : nvfp4_s2_off(cols);
    const uint32_t bo4 = IS_P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
    const uint8_t* s6_mat = IS_P6 ? (w_ptr + static_cast<size_t>(rows) * q_rb) : nullptr;
    (void)s6_rb; (void)sc_off; (void)s2_off; (void)bo4; (void)s6_mat;

    auto issue_s16_p6 = [&](int r_cl, int k_abs) -> uint32_t {
      const int s6_off = ((k_abs >> 4) * 3) >> 2;
      const uint32_t* sp3 = reinterpret_cast<const uint32_t*>(s6_mat + static_cast<size_t>(r_cl) * s6_rb + s6_off);
      return (t4 < 3) ? __ldg(sp3 + t4) : 0u;
    };
    auto unpack_s16_p6 = [&](uint32_t sw, uint32_t& u_lo, uint32_t& u_hi) {
      const uint32_t w0_s = __shfl_sync(0xFFFFFFFFu, sw, g4 + 0);
      const uint32_t w1_s = __shfl_sync(0xFFFFFFFFu, sw, g4 + 1);
      const uint32_t w2_s = __shfl_sync(0xFFFFFFFFu, sw, g4 + 2);
      const uint4 s16 = nvfp4_p6_unpack16(w0_s, w1_s, w2_s, bo4);
      u_lo = (t4 & 2) ? s16.y : s16.x;
      u_hi = (t4 & 2) ? s16.w : s16.z;
    };
    auto issue_s16_raw = [&](int r_cl, int k_abs) -> uint4 {
      return __ldg(reinterpret_cast<const uint4*>(
          w_ptr + static_cast<size_t>(r_cl) * row_bytes + sc_off + (k_abs >> 4)));
    };

    const uint8_t* wp0 = w_ptr + static_cast<size_t>(r0_cl) * eff_rb + (t4 << 4);
    const uint8_t* wp8 = w_ptr + static_cast<size_t>(r8_cl) * eff_rb + (t4 << 4);

    // Pre-issue k_loc=0 and k_loc=128 weight + non-blocking scale loads BEFORE strata_pdl_wait()!
    uint4 q0 = load_w(wp0 + (k_start >> 1));
    uint4 q8 = load_w(wp8 + (k_start >> 1));
    uint32_t sw0 = 0u, sw8 = 0u;
    uint4 sr0{}, sr8{};
    if constexpr (IS_P6) {
      sw0 = issue_s16_p6(r0_cl, k_start);
      sw8 = issue_s16_p6(r8_cl, k_start);
    } else {
      sr0 = issue_s16_raw(r0_cl, k_start);
      sr8 = issue_s16_raw(r8_cl, k_start);
    }
    uint4 q0_n = load_w(wp0 + ((k_start + 128) >> 1));
    uint4 q8_n = load_w(wp8 + ((k_start + 128) >> 1));

    if constexpr (USE_PDL) strata_pdl_wait();

    uint32_t u0_lo, u0_hi, u8_lo, u8_hi;
    if constexpr (IS_P6) {
      unpack_s16_p6(sw0, u0_lo, u0_hi);
      unpack_s16_p6(sw8, u8_lo, u8_hi);
    } else {
      u0_lo = (t4 & 2) ? sr0.y : sr0.x;
      u0_hi = (t4 & 2) ? sr0.w : sr0.z;
      u8_lo = (t4 & 2) ? sr8.y : sr8.x;
      u8_hi = (t4 & 2) ? sr8.w : sr8.z;
    }

    float acc[NT * 4];
    #pragma unroll
    for (int i = 0; i < NT * 4; ++i) acc[i] = 0.0f;

    const __half* x_tok[NT];
    bool tok_v[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int tok_idx = (t << 3) + grp;
      tok_v[t] = (tok_idx < M);
      x_tok[t] = x_h + static_cast<size_t>(tok_v[t] ? tok_idx : 0) * cols;
    }

    auto run_k128 = [&](uint4 w0v, uint4 w8v, uint32_t u0, uint32_t u8, int k_off) {
      __half2 h0a, h0b, h8a, h8b;
      b32_fp8x2_scale_to_h2_pair(static_cast<uint16_t>(u0 >> sc_shift), h0a, h0b);
      b32_fp8x2_scale_to_h2_pair(static_cast<uint16_t>(u8 >> sc_shift), h8a, h8b);
      auto do_w = [&](uint32_t w0_b, uint32_t w8_b, __half2 h0, __half2 h8, int j) {
        __half2 d0_0, d0_1, d0_2, d0_3, d8_0, d8_1, d8_2, d8_3;
        dr_p6_dequant_u32_to_h2x4_for_scale(w0_b, d0_0, d0_1, d0_2, d0_3);
        dr_p6_dequant_u32_to_h2x4_for_scale(w8_b, d8_0, d8_1, d8_2, d8_3);
        const __half2 ha0 = __hmul2(d0_0, h0);
        const __half2 ha1 = __hmul2(d8_0, h8);
        const __half2 ha2 = __hmul2(d0_1, h0);
        const __half2 ha3 = __hmul2(d8_1, h8);
        const __half2 hb0 = __hmul2(d0_2, h0);
        const __half2 hb1 = __hmul2(d8_2, h8);
        const __half2 hb2 = __hmul2(d0_3, h0);
        const __half2 hb3 = __hmul2(d8_3, h8);
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&ha0);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&ha1);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&ha2);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&ha3);
        const uint32_t c0_r = *reinterpret_cast<const uint32_t*>(&hb0);
        const uint32_t c1_r = *reinterpret_cast<const uint32_t*>(&hb1);
        const uint32_t c2_r = *reinterpret_cast<const uint32_t*>(&hb2);
        const uint32_t c3_r = *reinterpret_cast<const uint32_t*>(&hb3);
        const int xk = k_off + (t4 << 5) + (j << 3);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
          const uint4 xv = tok_v[t]
              ? __ldg(reinterpret_cast<const uint4*>(x_tok[t] + xk))
              : make_uint4(0u, 0u, 0u, 0u);
          mma_m16n8k16_f16(acc[4 * t + 0], acc[4 * t + 1], acc[4 * t + 2], acc[4 * t + 3],
                           a0, a1, a2, a3, xv.x, xv.y);
          mma_m16n8k16_f16(acc[4 * t + 0], acc[4 * t + 1], acc[4 * t + 2], acc[4 * t + 3],
                           c0_r, c1_r, c2_r, c3_r, xv.z, xv.w);
        }
      };
      do_w(w0v.x, w8v.x, h0a, h8a, 0);
      do_w(w0v.y, w8v.y, h0a, h8a, 1);
      do_w(w0v.z, w8v.z, h0b, h8b, 2);
      do_w(w0v.w, w8v.w, h0b, h8b, 3);
    };

    for (int k_loc = 0; k_loc < k_elems; k_loc += 256) {
      const int k_abs = k_start + k_loc;
      const bool has_next = (k_loc + 256 < k_elems);
      run_k128(q0, q8, u0_lo, u8_lo, k_abs);
      if (has_next) {
        q0 = load_w(wp0 + ((k_abs + 256) >> 1));
        q8 = load_w(wp8 + ((k_abs + 256) >> 1));
        if constexpr (IS_P6) {
          sw0 = issue_s16_p6(r0_cl, k_abs + 256);
          sw8 = issue_s16_p6(r8_cl, k_abs + 256);
        } else {
          sr0 = issue_s16_raw(r0_cl, k_abs + 256);
          sr8 = issue_s16_raw(r8_cl, k_abs + 256);
        }
      }
      run_k128(q0_n, q8_n, u0_hi, u8_hi, k_abs + 128);
      if (has_next) {
        q0_n = load_w(wp0 + ((k_abs + 384) >> 1));
        q8_n = load_w(wp8 + ((k_abs + 384) >> 1));
        if constexpr (IS_P6) {
          unpack_s16_p6(sw0, u0_lo, u0_hi);
          unpack_s16_p6(sw8, u8_lo, u8_hi);
        } else {
          u0_lo = (t4 & 2) ? sr0.y : sr0.x;
          u0_hi = (t4 & 2) ? sr0.w : sr0.z;
          u8_lo = (t4 & 2) ? sr8.y : sr8.x;
          u8_hi = (t4 & 2) ? sr8.w : sr8.z;
        }
      }
    }

    // In-CTA KS=2 reduction: Warp 1 publishes to 544B/1088B SMEM, 1 __syncthreads(), Warp 0 sums & stores.
    if (wid == 1) {
      #pragma unroll
      for (int t = 0; t < NT; ++t) {
        const int tok0 = (t << 3) + (t4 << 1);
        const int tok1 = tok0 + 1;
        if (tok0 < M) {
          s_red[tok0][grp]     = acc[4 * t + 0];
          s_red[tok0][grp + 8] = acc[4 * t + 2];
        }
        if (tok1 < M) {
          s_red[tok1][grp]     = acc[4 * t + 1];
          s_red[tok1][grp + 8] = acc[4 * t + 3];
        }
      }
    }
    __syncthreads();
    if constexpr (USE_PDL) strata_pdl_launch_dependents();

    if (wid == 0) {
      const float us2_scale = us2 * scale;
      const float ws2_0 = (IS_P6 || us2 > 0.0f)
          ? us2_scale
          : (__ldg(reinterpret_cast<const float*>(w_ptr + static_cast<size_t>(r0_cl) * row_bytes + s2_off)) * scale);
      const float ws2_8 = (IS_P6 || us2 > 0.0f)
          ? us2_scale
          : (__ldg(reinterpret_cast<const float*>(w_ptr + static_cast<size_t>(r8_cl) * row_bytes + s2_off)) * scale);
      const int gr0 = r_beg + grp;
      const int gr8 = gr0 + 8;
      #pragma unroll
      for (int t = 0; t < NT; ++t) {
        const int tok0 = (t << 3) + (t4 << 1);
        const int tok1 = tok0 + 1;
        if (gr0 < r_end) {
          if (tok0 < M) y[static_cast<size_t>(tok0) * rows + gr0] = (acc[4 * t + 0] + s_red[tok0][grp]) * ws2_0;
          if (tok1 < M) y[static_cast<size_t>(tok1) * rows + gr0] = (acc[4 * t + 1] + s_red[tok1][grp]) * ws2_0;
        }
        if (gr8 < r_end) {
          if (tok0 < M) y[static_cast<size_t>(tok0) * rows + gr8] = (acc[4 * t + 2] + s_red[tok0][grp + 8]) * ws2_8;
          if (tok1 < M) y[static_cast<size_t>(tok1) * rows + gr8] = (acc[4 * t + 3] + s_red[tok1][grp + 8]) * ws2_8;
        }
      }
    }
  };
  if constexpr (MIXED_P6) {
    if (p6_act != 0u) run_mat(std::integral_constant<bool, true>{});
    else              run_mat(std::integral_constant<bool, false>{});
  } else {
    run_mat(std::integral_constant<bool, P6>{});
  }
}

template <bool P6, int NT, bool MIXED_P6 = false, bool USE_PDL = true, int KS = 4>
__global__ __launch_bounds__(KS * 32, (KS == 8) ? 2 : 4)
void k_gemm_multi_nvfp4_dr_p6_wb_ks4(
    const uint8_t* __restrict__ w0, int32_t r0_tot, int32_t rb0, int32_t c0, float* __restrict__ y0,
    const uint8_t* __restrict__ w1, int32_t r1_tot, int32_t rb1, int32_t c1, float* __restrict__ y1,
    const uint8_t* __restrict__ w2, int32_t r2_tot, int32_t rb2, int32_t c2, float* __restrict__ y2,
    const uint8_t* __restrict__ w3, int32_t r3_tot, int32_t rb3, int32_t c3, float* __restrict__ y3,
    int32_t cols, const __half* __restrict__ x_h, int32_t M, float scale,
    float us2_0, float us2_1, float us2_2, float us2_3,
    uint8_t p6_bo0, uint8_t p6_bo1, uint8_t p6_bo2, uint8_t p6_bo3, uint8_t moe_ef,
    uint8_t p6_a0, uint8_t p6_a1, uint8_t p6_a2, uint8_t p6_a3) {
  static_assert(NT == 1 || NT == 2, "k_gemm_multi_nvfp4_dr_p6_wb_ks4 supports NT in {1, 2}");
  static_assert(KS == 4 || KS == 8, "k_gemm_multi_nvfp4_dr_p6_wb_ks4 supports KS in {4, 8}");
  constexpr int M_MAX    = NT * 8;
  constexpr int KS_SHIFT = (KS == 8) ? 3 : 2;
  const int bx = static_cast<int>(blockIdx.x);
  const uint8_t* w_ptr = nullptr;
  float* y = nullptr;
  int32_t rows = 0, row_bytes = 0, mat_ctas = 0, local_bx = 0;
  float us2 = 0.0f;
  uint8_t p6_bo = 0u, p6_act = 0u;
  if (bx < c0)                   { w_ptr = w0; rows = r0_tot; row_bytes = rb0; y = y0; mat_ctas = c0; local_bx = bx;              us2 = us2_0; p6_bo = p6_bo0; p6_act = p6_a0; }
  else if (bx < c0 + c1)         { w_ptr = w1; rows = r1_tot; row_bytes = rb1; y = y1; mat_ctas = c1; local_bx = bx - c0;         us2 = us2_1; p6_bo = p6_bo1; p6_act = p6_a1; }
  else if (bx < c0 + c1 + c2)    { w_ptr = w2; rows = r2_tot; row_bytes = rb2; y = y2; mat_ctas = c2; local_bx = bx - c0 - c1;    us2 = us2_2; p6_bo = p6_bo2; p6_act = p6_a2; }
  else if (bx < c0 + c1 + c2 + c3) { w_ptr = w3; rows = r3_tot; row_bytes = rb3; y = y3; mat_ctas = c3; local_bx = bx - c0 - c1 - c2; us2 = us2_3; p6_bo = p6_bo3; p6_act = p6_a3; }
  else {
    if constexpr (USE_PDL) {
      strata_pdl_wait();
      strata_pdl_launch_dependents();
    }
    return;
  }

  const int q_rows = rows / mat_ctas;
  const int rem_r  = rows - q_rows * mat_ctas;
  const int r_beg  = local_bx * q_rows + ((local_bx < rem_r) ? local_bx : rem_r);
  const int r_cnt  = q_rows + ((local_bx < rem_r) ? 1 : 0);
  if (r_cnt <= 0 || r_beg >= rows || cols <= 0) {
    if constexpr (USE_PDL) {
      strata_pdl_wait();
      strata_pdl_launch_dependents();
    }
    return;
  }
  const int r_end = r_beg + r_cnt;

  const int tid   = static_cast<int>(threadIdx.x);
  const int wid   = tid >> 5;   // 0..KS-1 -> K-split index
  const int lane  = tid & 31;
  const int grp   = lane >> 2;  // 0..7
  const int t4    = lane & 3;
  const int g4    = lane & ~3;
  const int r0_cl = min(r_beg + grp, r_end - 1);
  const int sc_shift = (t4 & 1) * 16;

  const int k_elems = cols >> KS_SHIFT;  // multiple of 256, >= 256
  const int k_start = wid * k_elems;
  const int q_rb    = cols >> 1;
  const uint64_t pol = (moe_ef != 0u) ? strata_l2_evict_first_policy() : 0ULL;
  (void)row_bytes; (void)p6_bo; (void)p6_act;

  auto load_w = [&](const void* p) -> uint4 {
    return (pol != 0ULL) ? ld_global_evict_first_u4(p, pol) : ldg_cs_u4(p);
  };

  __shared__ float s_red[KS][M_MAX][9];  // 1,152-2,304 B (NT=1) | 2,304-4,608 B (NT=2), stride 9 = 0 bank conflicts

  auto run_mat = [&](auto is_p6_tag) {
    constexpr bool IS_P6 = decltype(is_p6_tag)::value;
    const int eff_rb = IS_P6 ? q_rb : row_bytes;
    const int s6_rb  = IS_P6 ? nvfp4_p6_s6_row_bytes(cols) : 0;
    const int sc_off = IS_P6 ? 0 : nvfp4_scale_off(cols);
    const int s2_off = IS_P6 ? 0 : nvfp4_s2_off(cols);
    const uint32_t bo4 = IS_P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
    const uint8_t* s6_mat = IS_P6 ? (w_ptr + static_cast<size_t>(rows) * q_rb) : nullptr;
    (void)s6_rb; (void)sc_off; (void)s2_off; (void)bo4; (void)s6_mat;

    auto issue_s16_p6 = [&](int r_cl, int k_abs) -> uint32_t {
      const int s6_off = ((k_abs >> 4) * 3) >> 2;
      const uint32_t* sp3 = reinterpret_cast<const uint32_t*>(s6_mat + static_cast<size_t>(r_cl) * s6_rb + s6_off);
      return (t4 < 3) ? __ldg(sp3 + t4) : 0u;
    };
    auto unpack_s16_p6 = [&](uint32_t sw, uint32_t& u_lo, uint32_t& u_hi) {
      const uint32_t w0_s = __shfl_sync(0xFFFFFFFFu, sw, g4 + 0);
      const uint32_t w1_s = __shfl_sync(0xFFFFFFFFu, sw, g4 + 1);
      const uint32_t w2_s = __shfl_sync(0xFFFFFFFFu, sw, g4 + 2);
      const uint4 s16 = nvfp4_p6_unpack16(w0_s, w1_s, w2_s, bo4);
      u_lo = (t4 & 2) ? s16.y : s16.x;
      u_hi = (t4 & 2) ? s16.w : s16.z;
    };
    auto issue_s16_raw = [&](int r_cl, int k_abs) -> uint4 {
      return __ldg(reinterpret_cast<const uint4*>(
          w_ptr + static_cast<size_t>(r_cl) * row_bytes + sc_off + (k_abs >> 4)));
    };

    const uint8_t* wp0 = w_ptr + static_cast<size_t>(r0_cl) * eff_rb + (t4 << 4);

    // Pre-issue k_loc=0 and k_loc=128 weight + non-blocking scale loads BEFORE strata_pdl_wait()!
    uint4 q0_cur = load_w(wp0 + (k_start >> 1));
    uint32_t sw0 = 0u;
    uint4 sr0{};
    if constexpr (IS_P6) sw0 = issue_s16_p6(r0_cl, k_start);
    else                 sr0 = issue_s16_raw(r0_cl, k_start);
    uint4 q0_nxt = load_w(wp0 + ((k_start + 128) >> 1));

    if constexpr (USE_PDL) strata_pdl_wait();

    uint32_t u0_lo, u0_hi;
    if constexpr (IS_P6) {
      unpack_s16_p6(sw0, u0_lo, u0_hi);
    } else {
      u0_lo = (t4 & 2) ? sr0.y : sr0.x;
      u0_hi = (t4 & 2) ? sr0.w : sr0.z;
    }

    float acc[NT * 4];
    #pragma unroll
    for (int i = 0; i < NT * 4; ++i) acc[i] = 0.0f;

    const __half* x_tok[NT];
    bool tok_v[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int tok_idx = (t << 3) + grp;
      tok_v[t] = (tok_idx < M);
      x_tok[t] = x_h + static_cast<size_t>(tok_v[t] ? tok_idx : 0) * cols;
    }

    auto run_k128 = [&](uint4 w0v, uint32_t u0, int k_off) {
      __half2 h0a, h0b;
      b32_fp8x2_scale_to_h2_pair(static_cast<uint16_t>(u0 >> sc_shift), h0a, h0b);
      auto do_w = [&](uint32_t w0_b, __half2 h0, int j) {
        __half2 d0, d1, d2, d3;
        dr_p6_dequant_u32_to_h2x4_for_scale(w0_b, d0, d1, d2, d3);
        const __half2 ha0 = __hmul2(d0, h0);
        const __half2 ha2 = __hmul2(d1, h0);
        const __half2 hb0 = __hmul2(d2, h0);
        const __half2 hb2 = __hmul2(d3, h0);
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&ha0);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&ha2);
        const uint32_t c0_r = *reinterpret_cast<const uint32_t*>(&hb0);
        const uint32_t c2_r = *reinterpret_cast<const uint32_t*>(&hb2);
        const int xk = k_off + (t4 << 5) + (j << 3);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
          const uint4 xv = tok_v[t]
              ? __ldg(reinterpret_cast<const uint4*>(x_tok[t] + xk))
              : make_uint4(0u, 0u, 0u, 0u);
          mma_m16n8k16_f16(acc[4 * t + 0], acc[4 * t + 1], acc[4 * t + 2], acc[4 * t + 3],
                           a0, a0, a2, a2, xv.x, xv.y);
          mma_m16n8k16_f16(acc[4 * t + 0], acc[4 * t + 1], acc[4 * t + 2], acc[4 * t + 3],
                           c0_r, c0_r, c2_r, c2_r, xv.z, xv.w);
        }
      };
      do_w(w0v.x, h0a, 0);
      do_w(w0v.y, h0a, 1);
      do_w(w0v.z, h0b, 2);
      do_w(w0v.w, h0b, 3);
    };

    for (int k_loc = 0; k_loc < k_elems; k_loc += 256) {
      const int k_abs = k_start + k_loc;
      const bool has_next = (k_loc + 256 < k_elems);
      run_k128(q0_cur, u0_lo, k_abs);
      if (has_next) {
        q0_cur = load_w(wp0 + ((k_abs + 256) >> 1));
        if constexpr (IS_P6) sw0 = issue_s16_p6(r0_cl, k_abs + 256);
        else                 sr0 = issue_s16_raw(r0_cl, k_abs + 256);
      }
      run_k128(q0_nxt, u0_hi, k_abs + 128);
      if (has_next) {
        q0_nxt = load_w(wp0 + ((k_abs + 384) >> 1));
        if constexpr (IS_P6) {
          unpack_s16_p6(sw0, u0_lo, u0_hi);
        } else {
          u0_lo = (t4 & 2) ? sr0.y : sr0.x;
          u0_hi = (t4 & 2) ? sr0.w : sr0.z;
        }
      }
    }

    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int tok0 = (t << 3) + (t4 << 1);
      const int tok1 = tok0 + 1;
      if (tok0 < M) s_red[wid][tok0][grp] = acc[4 * t + 0];
      if (tok1 < M) s_red[wid][tok1][grp] = acc[4 * t + 1];
    }
    __syncthreads();
    if constexpr (USE_PDL) strata_pdl_launch_dependents();

    if (tid < M * 8) {
      const int m  = tid >> 3;
      const int rl = tid & 7;
      const int gr = r_beg + rl;
      if (gr < r_end) {
        float sum;
        if constexpr (KS == 4) {
          sum = (s_red[0][m][rl] + s_red[1][m][rl]) +
                (s_red[2][m][rl] + s_red[3][m][rl]);
        } else {
          sum = s_red[0][m][rl];
          #pragma unroll
          for (int w = 1; w < KS; ++w) sum += s_red[w][m][rl];
        }
        const float us2_scale = us2 * scale;
        const float ws2 = (IS_P6 || us2 > 0.0f)
            ? us2_scale
            : (__ldg(reinterpret_cast<const float*>(
                   w_ptr + static_cast<size_t>(gr) * row_bytes + s2_off)) * scale);
        y[static_cast<size_t>(m) * rows + gr] = sum * ws2;
      }
    }
  };
  if constexpr (MIXED_P6) {
    if (p6_act != 0u) run_mat(std::integral_constant<bool, true>{});
    else              run_mat(std::integral_constant<bool, false>{});
  } else {
    run_mat(std::integral_constant<bool, P6>{});
  }
}

// Host helper: apportion `nv_ctas` proportionally across up to 4 matrices so every active matrix
// satisfies ceil(r_i / r_max) <= c_out[i] <= r_i and sum(c_out) == nv_ctas (0% wave tail!).
static inline int32_t strata_apportion_multi_ctas(
    const int32_t r_arr[4], int32_t r_max, int32_t c_ba, int32_t sms, int32_t c_out[4]) {
  int32_t min_nv = 0;
  int32_t tot_rows = 0;
  for (int i = 0; i < 4; ++i) {
    c_out[i] = (r_arr[i] > 0) ? ((r_arr[i] + r_max - 1) / r_max) : 0;
    min_nv += c_out[i];
    tot_rows += r_arr[i];
  }
  if (min_nv <= 0 || sms <= 0) return min_nv + c_ba;
  const int32_t min_tot = min_nv + c_ba;
  const int32_t mult    = (min_tot + sms - 1) / sms;
  int32_t nv_ctas       = mult * sms - c_ba;
  if (nv_ctas < min_nv || nv_ctas > tot_rows) nv_ctas = min_nv;
  const int32_t extra = nv_ctas - min_nv;
  if (extra > 0) {
    int32_t assigned = 0;
    for (int i = 0; i < 4; ++i) {
      if (r_arr[i] > 0) {
        int32_t add = static_cast<int32_t>((static_cast<int64_t>(extra) * r_arr[i]) / tot_rows);
        const int32_t max_add = r_arr[i] - c_out[i];
        if (add > max_add) add = max_add;
        c_out[i] += add;
        assigned += add;
      }
    }
    int32_t rem = extra - assigned;
    while (rem > 0) {
      int best = -1;
      for (int i = 0; i < 4; ++i) {
        if (r_arr[i] > c_out[i]) {
          if (best < 0 ||
              static_cast<int64_t>(r_arr[i]) * c_out[best] > static_cast<int64_t>(r_arr[best]) * c_out[i]) {
            best = i;
          }
        }
      }
      if (best < 0) break;
      c_out[best] += 1;
      --rem;
    }
  }
  return c_out[0] + c_out[1] + c_out[2] + c_out[3] + c_ba;
}
#endif

// V15 standalone helper for DF2 & general NVFP4 multi-matrix shapes (cols>=2048, (cols&255)==0, tot_rows>=1024, M=1..32).
// Returns false if unsupported/disabled so caller can fall back to dispatch_multi_nvfp4_f16in_cuda.
static inline bool launch_multi_nvfp4_dr_p6_r32_ks1_cuda(
    const RawMatrixDesc* m0, float* y0,
    const RawMatrixDesc* m1, float* y1,
    const RawMatrixDesc* m2, float* y2,
    const RawMatrixDesc* m3, float* y3,
    const __half* x_h, int32_t M, float scale, cudaStream_t stream,
    const RawMatrixDesc* ba0 = nullptr, float* bay0 = nullptr,
    const RawMatrixDesc* ba1 = nullptr, float* bay1 = nullptr,
    bool* out_ba_fused = nullptr) {
  if (out_ba_fused) *out_ba_fused = false;
#ifdef STRATA_HIP_AMD
  (void)m0; (void)y0; (void)m1; (void)y1; (void)m2; (void)y2; (void)m3; (void)y3;
  (void)x_h; (void)M; (void)scale; (void)stream;
  (void)ba0; (void)bay0; (void)ba1; (void)bay1;
  return false;
#else
  if (!m0 || m0->ptr == nullptr || x_h == nullptr || M < 1 || M > 32) return false;
  if (!strata_dense_dr_p6_enabled() || !strata_dense_8row_enabled() ||
      !strata_dense_ks4_enabled() || !strata_dense_multi_ks4_enabled()) {
    return false;
  }
  const int32_t cols = m0->cols;
  if (cols < 1024 || (cols & 255) != 0 || (reinterpret_cast<uintptr_t>(x_h) & 15u) != 0u) return false;
  const int32_t r0 = m0->rows, rb0 = m0->row_bytes;
  const int32_t r1 = m1 ? m1->rows : 0, rb1 = m1 ? m1->row_bytes : 0;
  const int32_t r2 = m2 ? m2->rows : 0, rb2 = m2 ? m2->row_bytes : 0;
  const int32_t r3 = m3 ? m3->rows : 0, rb3 = m3 ? m3->row_bytes : 0;
  const uint8_t* w0 = m0->ptr;
  const uint8_t* w1 = m1 ? m1->ptr : nullptr;
  const uint8_t* w2 = m2 ? m2->ptr : nullptr;
  const uint8_t* w3 = m3 ? m3->ptr : nullptr;
  if ((w1 && m1->cols != cols) || (w2 && m2->cols != cols) || (w3 && m3->cols != cols)) return false;
  const int32_t tot_rows = r0 + r1 + r2 + r3;
  if (tot_rows < 512) return false;
  const bool legacy_r32_override =
      strata_dense_dr_p6_r16_enabled() || strata_dr_p6_r32_v2_enabled() ||
      strata_dr_p6_v2_noba_enabled() || strata_dr_p6_w1_ba_enabled() ||
      strata_dr_p6_r16_slide_enabled();
  const bool wb_en = strata_dr_p6_multi_wb_enabled() && !legacy_r32_override;
  const bool wb_ks4_ok = !legacy_r32_override && (wb_en || strata_dr_p6_incta_ks4_enabled()) &&
                         (w1 != nullptr) && (M >= 1 && M <= 16) &&
                         (cols >= 1024 && (cols & 1023) == 0) &&
                         (tot_rows >= 512 && tot_rows <= 3072);
  const bool wb_ks2_ok = wb_en && (M >= 1 && M <= 16) &&
                         (cols >= 2048 && (cols & 511) == 0) &&
                         (tot_rows > 3072 && tot_rows <= 16384);
  // V17.3: Default wave-balanced 0-ULP bit-exact KS=1 (R<=16, b=64, <=8 rows/warp, 0 SMEM, Wave-1 HAS_BA)
  // for tot_rows in (3072, 16384] (GDN 12288+BA, GQA 9216, DF2 QKV 5120, standalone 4096..16384).
  const bool wb_r8_ks1_ok = !legacy_r32_override && !wb_ks2_ok && (M >= 1 && M <= 16) &&
                            (cols >= 2048 && (cols & 255) == 0) &&
                            (tot_rows > 3072 && tot_rows <= 16384);
  const bool wide = strata_dr_p6_r32_wide_enabled();
  const bool classic_ok = (M >= 2 && M <= 16 && cols == 2048 && tot_rows >= 8192 && tot_rows <= 16384);
  const bool wide_ok = wide && ((M >= 1 && cols == 2048 && tot_rows >= 8192) ||
                                (M >= 2 && cols == 2048 && tot_rows >= 2048) ||
                                (M >= 2 && cols > 2048  && tot_rows >= 1024));
  if (!wb_ks4_ok && !wb_ks2_ok && !wb_r8_ks1_ok && !classic_ok && !wide_ok) return false;
  const uint8_t p6_a0 = m0->p6_dense_active, p6_b0 = m0->p6_dense_base_off;
  const uint8_t p6_a1 = m1 ? m1->p6_dense_active : 0u, p6_b1 = m1 ? m1->p6_dense_base_off : 0u;
  const uint8_t p6_a2 = m2 ? m2->p6_dense_active : 0u, p6_b2 = m2 ? m2->p6_dense_base_off : 0u;
  const uint8_t p6_a3 = m3 ? m3->p6_dense_active : 0u, p6_b3 = m3 ? m3->p6_dense_base_off : 0u;
  const bool is_p6 = ((p6_a0 | p6_a1 | p6_a2 | p6_a3) != 0u);
  const bool all_p6 = (p6_a0 != 0u) && (!w1 || p6_a1 != 0u) && (!w2 || p6_a2 != 0u) && (!w3 || p6_a3 != 0u);
  const bool mat0_ok = ((reinterpret_cast<uintptr_t>(w0) & 15u) == 0u) && (p6_a0 != 0u || (rb0 & 15) == 0);
  const bool mat1_ok = !w1 || (((reinterpret_cast<uintptr_t>(w1) & 15u) == 0u) && (p6_a1 != 0u || (rb1 & 15) == 0));
  const bool mat2_ok = !w2 || (((reinterpret_cast<uintptr_t>(w2) & 15u) == 0u) && (p6_a2 != 0u || (rb2 & 15) == 0));
  const bool mat3_ok = !w3 || (((reinterpret_cast<uintptr_t>(w3) & 15u) == 0u) && (p6_a3 != 0u || (rb3 & 15) == 0));
  if (!mat0_ok || !mat1_ok || !mat2_ok || !mat3_ok) return false;
  if (!is_p6 && !strata_v7_dense_ks4_enabled()) return false;
  const float us2_0 = m0->uniform_s2;
  const float us2_1 = m1 ? m1->uniform_s2 : 0.0f;
  const float us2_2 = m2 ? m2->uniform_s2 : 0.0f;
  const float us2_3 = m3 ? m3->uniform_s2 : 0.0f;
  const uint8_t dr_ef = (!strata_no_moe_evict_first()) ? 1u : 0u;
  const bool do_ba = (M >= 2 && M <= 16 && cols == 2048 && tot_rows >= 8192 && tot_rows <= 16384 &&
                      strata_gdn_fuse_ba_dr_enabled() &&
                      ba0 != nullptr && bay0 != nullptr && ba1 != nullptr && bay1 != nullptr &&
                      ba0->qtype == GGML_BF16 && ba1->qtype == GGML_BF16 &&
                      ba0->p5_bf16_active == 0u && ba1->p5_bf16_active == 0u &&
                      ba0->cols == cols && ba1->cols == cols &&
                      ba0->row_bytes == cols * 2 && ba1->row_bytes == cols * 2 &&
                      ba0->ptr != nullptr && ba1->ptr != nullptr &&
                      ((reinterpret_cast<uintptr_t>(ba0->ptr) | reinterpret_cast<uintptr_t>(ba1->ptr)) & 15u) == 0u);
  const uint8_t* ba0_p = do_ba ? ba0->ptr : nullptr;
  const int32_t bar0_v = do_ba ? ba0->rows : 0, barb0_v = do_ba ? ba0->row_bytes : 0;
  const uint8_t* ba1_p = do_ba ? ba1->ptr : nullptr;
  const int32_t bar1_v = do_ba ? ba1->rows : 0, barb1_v = do_ba ? ba1->row_bytes : 0;

  // V17.3: Wave-balanced multi-matrix in-CTA KS={8,4} (DF2 KV 2048/1024, unfused Shexp Gate+Up 512+512; 0% wave tail!).
  if (wb_ks4_ok && !do_ba) {
    const int32_t sms = strata_cuda_num_sms();
    if (sms > 0) {
      const int32_t r_arr[4] = {r0, w1 ? r1 : 0, w2 ? r2 : 0, w3 ? r3 : 0};
      int32_t c_mat[4] = {0, 0, 0, 0};
      const int32_t gx_wb = strata_apportion_multi_ctas(r_arr, 8, 0, sms, c_mat);
      const bool use_pdl  = strata_dr_p6_pdl_enabled();
      const bool use_ks8  = (cols >= 2048 && (cols & 2047) == 0);
      auto launch_wb4 = [&](auto nt_tag, auto p6_tag, auto mix_tag, auto pdl_tag, auto ks_tag) {
        constexpr int NT   = decltype(nt_tag)::value;
        constexpr bool P6  = decltype(p6_tag)::value;
        constexpr bool MIX = decltype(mix_tag)::value;
        constexpr bool PDL = decltype(pdl_tag)::value;
        constexpr int KS   = decltype(ks_tag)::value;
        strata_dr_p6_launch_pdl(
            k_gemm_multi_nvfp4_dr_p6_wb_ks4<P6, NT, MIX, PDL, KS>,
            dim3(static_cast<unsigned>(gx_wb)), dim3(KS * 32), 0, stream,
            w0, r0, rb0, c_mat[0], y0,
            w1, r1, rb1, c_mat[1], y1,
            w2, r2, rb2, c_mat[2], y2,
            w3, r3, rb3, c_mat[3], y3,
            cols, x_h, M, scale, us2_0, us2_1, us2_2, us2_3,
            p6_b0, p6_b1, p6_b2, p6_b3, dr_ef,
            p6_a0, p6_a1, p6_a2, p6_a3);
      };
      auto run_wb4_ks = [&](auto nt_tag, auto p6_tag, auto mix_tag, auto pdl_tag) {
        if (use_ks8) launch_wb4(nt_tag, p6_tag, mix_tag, pdl_tag, std::integral_constant<int, 8>{});
        else         launch_wb4(nt_tag, p6_tag, mix_tag, pdl_tag, std::integral_constant<int, 4>{});
      };
      auto run_wb4_pdl = [&](auto nt_tag, auto p6_tag, auto mix_tag) {
        if (use_pdl) run_wb4_ks(nt_tag, p6_tag, mix_tag, std::integral_constant<bool, true>{});
        else         run_wb4_ks(nt_tag, p6_tag, mix_tag, std::integral_constant<bool, false>{});
      };
      auto run_wb4_p6 = [&](auto nt_tag) {
        if (is_p6) {
          if (!all_p6) run_wb4_pdl(nt_tag, std::integral_constant<bool, true>{},  std::integral_constant<bool, true>{});
          else         run_wb4_pdl(nt_tag, std::integral_constant<bool, true>{},  std::integral_constant<bool, false>{});
        } else {
          run_wb4_pdl(nt_tag, std::integral_constant<bool, false>{}, std::integral_constant<bool, false>{});
        }
      };
      if (M <= 8) run_wb4_p6(std::integral_constant<int, 1>{});
      else        run_wb4_p6(std::integral_constant<int, 2>{});
      return true;
    }
  }

  // V17.3: Default wave-balanced 0-ULP bit-exact KS=1 (GDN 12288+BA, Attn 9216, DF2 QKV 5120, standalone 4096..16384).
  if (wb_r8_ks1_ok) {
    const int32_t sms = strata_cuda_num_sms();
    if (sms > 0) {
      const int32_t c_ba = do_ba
          ? (((bar0_v > 0) ? ((bar0_v + 1) >> 1) : 0) + ((bar1_v > 0) ? ((bar1_v + 1) >> 1) : 0))
          : 0;
      const int32_t r_arr[4] = {r0, w1 ? r1 : 0, w2 ? r2 : 0, w3 ? r3 : 0};
      int32_t c_mat[4] = {0, 0, 0, 0};
      const int32_t gx_wb = strata_apportion_multi_ctas(r_arr, 16, c_ba, sms, c_mat);
      if (do_ba && out_ba_fused) *out_ba_fused = true;
      const bool use_pdl = strata_dr_p6_pdl_enabled();
      auto launch_wb1 = [&](auto nt_tag, auto p6_tag, auto mix_tag, auto ba_tag, auto pdl_tag) {
        constexpr int NT   = decltype(nt_tag)::value;
        constexpr bool P6  = decltype(p6_tag)::value;
        constexpr bool MIX = decltype(mix_tag)::value;
        constexpr bool BA  = decltype(ba_tag)::value;
        constexpr bool PDL = decltype(pdl_tag)::value;
        strata_dr_p6_launch_pdl(
            k_gemm_multi_nvfp4_dr_p6_wb_r8_ks1<P6, NT, MIX, BA, PDL>,
            dim3(static_cast<unsigned>(gx_wb)), dim3(64), 0, stream,
            w0, r0, rb0, c_mat[0], y0,
            w1, r1, rb1, c_mat[1], y1,
            w2, r2, rb2, c_mat[2], y2,
            w3, r3, rb3, c_mat[3], y3,
            cols, x_h, M, scale, us2_0, us2_1, us2_2, us2_3,
            p6_b0, p6_b1, p6_b2, p6_b3, dr_ef,
            p6_a0, p6_a1, p6_a2, p6_a3,
            BA ? ba0_p : static_cast<const uint8_t*>(nullptr), BA ? bar0_v : int32_t(0), BA ? barb0_v : int32_t(0), BA ? bay0 : static_cast<float*>(nullptr),
            BA ? ba1_p : static_cast<const uint8_t*>(nullptr), BA ? bar1_v : int32_t(0), BA ? barb1_v : int32_t(0), BA ? bay1 : static_cast<float*>(nullptr));
      };
      auto run_wb1_pdl = [&](auto nt_tag, auto p6_tag, auto mix_tag, auto ba_tag) {
        if (use_pdl) launch_wb1(nt_tag, p6_tag, mix_tag, ba_tag, std::integral_constant<bool, true>{});
        else         launch_wb1(nt_tag, p6_tag, mix_tag, ba_tag, std::integral_constant<bool, false>{});
      };
      auto run_wb1_ba = [&](auto nt_tag, auto p6_tag, auto mix_tag) {
        if (do_ba) run_wb1_pdl(nt_tag, p6_tag, mix_tag, std::integral_constant<bool, true>{});
        else       run_wb1_pdl(nt_tag, p6_tag, mix_tag, std::integral_constant<bool, false>{});
      };
      auto run_wb1_p6 = [&](auto nt_tag) {
        if (is_p6) {
          if (!all_p6) run_wb1_ba(nt_tag, std::integral_constant<bool, true>{},  std::integral_constant<bool, true>{});
          else         run_wb1_ba(nt_tag, std::integral_constant<bool, true>{},  std::integral_constant<bool, false>{});
        } else {
          run_wb1_ba(nt_tag, std::integral_constant<bool, false>{}, std::integral_constant<bool, false>{});
        }
      };
      if (M <= 8) run_wb1_p6(std::integral_constant<int, 1>{});
      else        run_wb1_p6(std::integral_constant<int, 2>{});
      return true;
    }
  }

  // V17.1 opt-in (STRATA_DR_P6_MULTI_WB=1): Wave-balanced multi-matrix in-CTA KS=2.
  if (wb_ks2_ok) {
    const int32_t sms = strata_cuda_num_sms();
    if (sms > 0) {
      const int32_t c_ba = do_ba
          ? (((bar0_v > 0) ? ((bar0_v + 1) >> 1) : 0) + ((bar1_v > 0) ? ((bar1_v + 1) >> 1) : 0))
          : 0;
      const int32_t r_arr[4] = {r0, w1 ? r1 : 0, w2 ? r2 : 0, w3 ? r3 : 0};
      int32_t c_mat[4] = {0, 0, 0, 0};
      const int32_t gx_wb = strata_apportion_multi_ctas(r_arr, 16, c_ba, sms, c_mat);
      if (do_ba && out_ba_fused) *out_ba_fused = true;
      const bool use_pdl = strata_dr_p6_pdl_enabled();
      auto launch_wb2 = [&](auto nt_tag, auto p6_tag, auto mix_tag, auto ba_tag, auto pdl_tag) {
        constexpr int NT = decltype(nt_tag)::value;
        constexpr bool P6 = decltype(p6_tag)::value;
        constexpr bool MIX = decltype(mix_tag)::value;
        constexpr bool BA = decltype(ba_tag)::value;
        constexpr bool PDL = decltype(pdl_tag)::value;
        strata_dr_p6_launch_pdl(
            k_gemm_multi_nvfp4_dr_p6_wb_ks2<P6, NT, MIX, BA, PDL>,
            dim3(static_cast<unsigned>(gx_wb)), dim3(64), 0, stream,
            w0, r0, rb0, c_mat[0], y0,
            w1, r1, rb1, c_mat[1], y1,
            w2, r2, rb2, c_mat[2], y2,
            w3, r3, rb3, c_mat[3], y3,
            cols, x_h, M, scale, us2_0, us2_1, us2_2, us2_3,
            p6_b0, p6_b1, p6_b2, p6_b3, dr_ef,
            p6_a0, p6_a1, p6_a2, p6_a3,
            BA ? ba0_p : static_cast<const uint8_t*>(nullptr), BA ? bar0_v : int32_t(0), BA ? barb0_v : int32_t(0), BA ? bay0 : static_cast<float*>(nullptr),
            BA ? ba1_p : static_cast<const uint8_t*>(nullptr), BA ? bar1_v : int32_t(0), BA ? barb1_v : int32_t(0), BA ? bay1 : static_cast<float*>(nullptr));
      };
      auto run_wb2_pdl = [&](auto nt_tag, auto p6_tag, auto mix_tag, auto ba_tag) {
        if (use_pdl) launch_wb2(nt_tag, p6_tag, mix_tag, ba_tag, std::integral_constant<bool, true>{});
        else         launch_wb2(nt_tag, p6_tag, mix_tag, ba_tag, std::integral_constant<bool, false>{});
      };
      auto run_wb2_ba = [&](auto nt_tag, auto p6_tag, auto mix_tag) {
        if (do_ba) run_wb2_pdl(nt_tag, p6_tag, mix_tag, std::integral_constant<bool, true>{});
        else       run_wb2_pdl(nt_tag, p6_tag, mix_tag, std::integral_constant<bool, false>{});
      };
      auto run_wb2_p6 = [&](auto nt_tag) {
        if (is_p6) {
          if (!all_p6) run_wb2_ba(nt_tag, std::integral_constant<bool, true>{},  std::integral_constant<bool, true>{});
          else         run_wb2_ba(nt_tag, std::integral_constant<bool, true>{},  std::integral_constant<bool, false>{});
        } else {
          run_wb2_ba(nt_tag, std::integral_constant<bool, false>{}, std::integral_constant<bool, false>{});
        }
      };
      if (M <= 8) run_wb2_p6(std::integral_constant<int, 1>{});
      else        run_wb2_p6(std::integral_constant<int, 2>{});
      return true;
    }
  }

  if (cols < 2048 || tot_rows < 1024 || (!classic_ok && !wide_ok)) return false;
  // V15.5: Route small non-BA shapes (e.g. wk0/wv0/wk1/wv1 tot_rows=2048, cols=2048, or single-matrix cols=2048)
  // to cp.async b=128 k_gemm_multi_nvfp4_f16in_r16_ks4_t / k_gemm_nvfp4_f16in_r8_ks4_t instead of KS=1 b=32.
  if (strata_dr_p6_wide_ks_enabled() && !do_ba && tot_rows <= 3072 &&
      M >= 2 && M <= 16 && (M <= 8 || strata_v7_dense_ks4_enabled())) {
    const bool v7_ks4 = strata_v7_dense_ks4_enabled();
    const int32_t min_ks4_cols = v7_ks4 ? 512 : 2048;
    const int32_t ks4_cols_mask = v7_ks4 ? 255 : 1023;
    const int32_t min_multi_ks4_rows = v7_ks4 ? 1024 : 2561;
    const bool ks4_fmt_ok = is_p6 ? (all_p6 || v7_ks4) : v7_ks4;
    if (ks4_fmt_ok && cols >= min_ks4_cols && (cols & ks4_cols_mask) == 0 &&
        ((w1 == nullptr && r0 <= 2560) || (tot_rows >= min_multi_ks4_rows))) {
      return false;
    }
  }
  if (do_ba && out_ba_fused) *out_ba_fused = true;
  const bool use_v2 = strata_dr_p6_r32_v2_enabled() || (!do_ba && strata_dr_p6_v2_noba_enabled());
#ifdef STRATA_ENABLE_V16_ABLATIONS
  const bool use_slide = !use_v2 && strata_dr_p6_r16_slide_enabled();
#else
  const bool use_slide = false;
#endif
  const bool use_w1_ba = !use_v2 && do_ba && (use_slide || strata_dr_p6_w1_ba_enabled());
  const bool use_r16 = use_slide || strata_dense_dr_p6_r16_enabled() || (!do_ba && tot_rows <= 3072);
  auto launch_nt_p6_r_v2 = [&](auto nt_tag, auto p6_tag, auto r_tag, auto v2_tag) {
    constexpr int NT = decltype(nt_tag)::value;
    constexpr bool P6 = decltype(p6_tag)::value;
    constexpr int R_CTA = decltype(r_tag)::value;
    constexpr bool V2 = decltype(v2_tag)::value;
    constexpr int R_SHIFT = (R_CTA == 16) ? 4 : 5;
    constexpr int R_MASK  = R_CTA - 1;
    constexpr int B_DIM   = (R_CTA == 16) ? 32 : 64;
    const int gx_nv = ((r0 + R_MASK) >> R_SHIFT) + (w1 ? ((r1 + R_MASK) >> R_SHIFT) : 0) +
                      (w2 ? ((r2 + R_MASK) >> R_SHIFT) : 0) + (w3 ? ((r3 + R_MASK) >> R_SHIFT) : 0);
    const int gx_ba = do_ba
        ? ((R_CTA == 16)
               ? (((ba0->rows > 0) ? ba0->rows : 0) + ((ba1->rows > 0) ? ba1->rows : 0))
               : (((ba0->rows > 0) ? ((ba0->rows + 1) >> 1) : 0) + ((ba1->rows > 0) ? ((ba1->rows + 1) >> 1) : 0)))
        : 0;
    const int gx = gx_nv + gx_ba;
    // V17: Decode-path (NT <= 2, M <= 16) uses decoupled strata_dr_p6_launch_pdl; prefill (NT > 2) stays on strata_launch_pdl.
    auto launch_dr = [&](auto fn, dim3 grid, dim3 block, auto&&... args) {
      if constexpr (NT <= 2) {
        strata_dr_p6_launch_pdl(fn, grid, block, 0, stream, std::forward<decltype(args)>(args)...);
      } else {
        strata_launch_pdl(fn, grid, block, 0, stream, std::forward<decltype(args)>(args)...);
      }
    };
    if constexpr (P6) {
      if (!all_p6) {
        if constexpr (NT <= 2) {
          if (do_ba) {
#ifdef STRATA_ENABLE_V16_ABLATIONS
            if constexpr (!V2 && R_CTA == 16) {
              if (use_slide) {
                launch_dr(
                    k_gemm_multi_nvfp4_dr_p6_r32_ks1_ef<true, NT, true, true, 16, false, true, true>, dim3(gx), dim3(32),
                    w0, r0, rb0, y0, w1, r1, rb1, y1, w2, r2, rb2, y2, w3, r3, rb3, y3,
                    cols, x_h, M, scale, us2_0, us2_1, us2_2, us2_3, p6_b0, p6_b1, p6_b2, p6_b3, dr_ef,
                    p6_a0, p6_a1, p6_a2, p6_a3,
                    ba0_p, bar0_v, barb0_v, bay0, ba1_p, bar1_v, barb1_v, bay1);
                return;
              }
            }
#endif
            if constexpr (!V2) {
              if (use_w1_ba) {
                launch_dr(
                    k_gemm_multi_nvfp4_dr_p6_r32_ks1_ef<true, NT, true, true, R_CTA, false, true, false>, dim3(gx), dim3(B_DIM),
                    w0, r0, rb0, y0, w1, r1, rb1, y1, w2, r2, rb2, y2, w3, r3, rb3, y3,
                    cols, x_h, M, scale, us2_0, us2_1, us2_2, us2_3, p6_b0, p6_b1, p6_b2, p6_b3, dr_ef,
                    p6_a0, p6_a1, p6_a2, p6_a3,
                    ba0_p, bar0_v, barb0_v, bay0, ba1_p, bar1_v, barb1_v, bay1);
                return;
              }
            }
            launch_dr(
                k_gemm_multi_nvfp4_dr_p6_r32_ks1_ef<true, NT, true, true, R_CTA, V2, false, false>, dim3(gx), dim3(B_DIM),
                w0, r0, rb0, y0, w1, r1, rb1, y1, w2, r2, rb2, y2, w3, r3, rb3, y3,
                cols, x_h, M, scale, us2_0, us2_1, us2_2, us2_3, p6_b0, p6_b1, p6_b2, p6_b3, dr_ef,
                p6_a0, p6_a1, p6_a2, p6_a3,
                ba0_p, bar0_v, barb0_v, bay0, ba1_p, bar1_v, barb1_v, bay1);
            return;
          }
        }
#ifdef STRATA_ENABLE_V16_ABLATIONS
        if constexpr (!V2 && R_CTA == 16) {
          if (use_slide) {
            launch_dr(
                k_gemm_multi_nvfp4_dr_p6_r32_ks1_ef<true, NT, true, false, 16, false, false, true>, dim3(gx_nv), dim3(32),
                w0, r0, rb0, y0, w1, r1, rb1, y1, w2, r2, rb2, y2, w3, r3, rb3, y3,
                cols, x_h, M, scale, us2_0, us2_1, us2_2, us2_3, p6_b0, p6_b1, p6_b2, p6_b3, dr_ef,
                p6_a0, p6_a1, p6_a2, p6_a3,
                static_cast<const uint8_t*>(nullptr), int32_t(0), int32_t(0), static_cast<float*>(nullptr),
                static_cast<const uint8_t*>(nullptr), int32_t(0), int32_t(0), static_cast<float*>(nullptr));
            return;
          }
        }
#endif
        launch_dr(
            k_gemm_multi_nvfp4_dr_p6_r32_ks1_ef<true, NT, true, false, R_CTA, V2, false, false>, dim3(gx_nv), dim3(B_DIM),
            w0, r0, rb0, y0, w1, r1, rb1, y1, w2, r2, rb2, y2, w3, r3, rb3, y3,
            cols, x_h, M, scale, us2_0, us2_1, us2_2, us2_3, p6_b0, p6_b1, p6_b2, p6_b3, dr_ef,
            p6_a0, p6_a1, p6_a2, p6_a3,
            static_cast<const uint8_t*>(nullptr), int32_t(0), int32_t(0), static_cast<float*>(nullptr),
            static_cast<const uint8_t*>(nullptr), int32_t(0), int32_t(0), static_cast<float*>(nullptr));
        return;
      }
    }
    if constexpr (NT <= 2) {
      if (do_ba) {
#ifdef STRATA_ENABLE_V16_ABLATIONS
        if constexpr (!V2 && R_CTA == 16) {
          if (use_slide) {
            launch_dr(
                k_gemm_multi_nvfp4_dr_p6_r32_ks1_ef<P6, NT, false, true, 16, false, true, true>, dim3(gx), dim3(32),
                w0, r0, rb0, y0, w1, r1, rb1, y1, w2, r2, rb2, y2, w3, r3, rb3, y3,
                cols, x_h, M, scale, us2_0, us2_1, us2_2, us2_3, p6_b0, p6_b1, p6_b2, p6_b3, dr_ef,
                p6_a0, p6_a1, p6_a2, p6_a3,
                ba0_p, bar0_v, barb0_v, bay0, ba1_p, bar1_v, barb1_v, bay1);
            return;
          }
        }
#endif
        if constexpr (!V2) {
          if (use_w1_ba) {
            launch_dr(
                k_gemm_multi_nvfp4_dr_p6_r32_ks1_ef<P6, NT, false, true, R_CTA, false, true, false>, dim3(gx), dim3(B_DIM),
                w0, r0, rb0, y0, w1, r1, rb1, y1, w2, r2, rb2, y2, w3, r3, rb3, y3,
                cols, x_h, M, scale, us2_0, us2_1, us2_2, us2_3, p6_b0, p6_b1, p6_b2, p6_b3, dr_ef,
                p6_a0, p6_a1, p6_a2, p6_a3,
                ba0_p, bar0_v, barb0_v, bay0, ba1_p, bar1_v, barb1_v, bay1);
            return;
          }
        }
        launch_dr(
            k_gemm_multi_nvfp4_dr_p6_r32_ks1_ef<P6, NT, false, true, R_CTA, V2, false, false>, dim3(gx), dim3(B_DIM),
            w0, r0, rb0, y0, w1, r1, rb1, y1, w2, r2, rb2, y2, w3, r3, rb3, y3,
            cols, x_h, M, scale, us2_0, us2_1, us2_2, us2_3, p6_b0, p6_b1, p6_b2, p6_b3, dr_ef,
            p6_a0, p6_a1, p6_a2, p6_a3,
            ba0_p, bar0_v, barb0_v, bay0, ba1_p, bar1_v, barb1_v, bay1);
        return;
      }
    }
#ifdef STRATA_ENABLE_V16_ABLATIONS
    if constexpr (!V2 && R_CTA == 16) {
      if (use_slide) {
        launch_dr(
            k_gemm_multi_nvfp4_dr_p6_r32_ks1_ef<P6, NT, false, false, 16, false, false, true>, dim3(gx_nv), dim3(32),
            w0, r0, rb0, y0, w1, r1, rb1, y1, w2, r2, rb2, y2, w3, r3, rb3, y3,
            cols, x_h, M, scale, us2_0, us2_1, us2_2, us2_3, p6_b0, p6_b1, p6_b2, p6_b3, dr_ef,
            p6_a0, p6_a1, p6_a2, p6_a3,
            static_cast<const uint8_t*>(nullptr), int32_t(0), int32_t(0), static_cast<float*>(nullptr),
            static_cast<const uint8_t*>(nullptr), int32_t(0), int32_t(0), static_cast<float*>(nullptr));
        return;
      }
    }
#endif
    launch_dr(
        k_gemm_multi_nvfp4_dr_p6_r32_ks1_ef<P6, NT, false, false, R_CTA, V2, false, false>, dim3(gx_nv), dim3(B_DIM),
        w0, r0, rb0, y0, w1, r1, rb1, y1, w2, r2, rb2, y2, w3, r3, rb3, y3,
        cols, x_h, M, scale, us2_0, us2_1, us2_2, us2_3, p6_b0, p6_b1, p6_b2, p6_b3, dr_ef,
        p6_a0, p6_a1, p6_a2, p6_a3,
        static_cast<const uint8_t*>(nullptr), int32_t(0), int32_t(0), static_cast<float*>(nullptr),
        static_cast<const uint8_t*>(nullptr), int32_t(0), int32_t(0), static_cast<float*>(nullptr));
  };
  auto run_v2 = [&](auto nt_tag, auto p6_tag, auto r_tag) {
    if (use_v2) launch_nt_p6_r_v2(nt_tag, p6_tag, r_tag, std::integral_constant<bool, true>{});
    else        launch_nt_p6_r_v2(nt_tag, p6_tag, r_tag, std::integral_constant<bool, false>{});
  };
  auto run_r = [&](auto nt_tag, auto p6_tag) {
    if (use_r16) run_v2(nt_tag, p6_tag, std::integral_constant<int, 16>{});
    else         run_v2(nt_tag, p6_tag, std::integral_constant<int, 32>{});
  };
  auto run_p6 = [&](auto nt_tag) {
    if (is_p6) run_r(nt_tag, std::integral_constant<bool, true>{});
    else       run_r(nt_tag, std::integral_constant<bool, false>{});
  };
  if (M <= 8)       run_p6(std::integral_constant<int, 1>{});
  else if (M <= 16) run_p6(std::integral_constant<int, 2>{});
  else if (M <= 24) run_p6(std::integral_constant<int, 3>{});
  else              run_p6(std::integral_constant<int, 4>{});
  return true;
#endif
}

static inline void dispatch_multi_nvfp4_f16in_cuda(
    const RawMatrixDesc* m0, float* y0,
    const RawMatrixDesc* m1, float* y1,
    const RawMatrixDesc* m2, float* y2,
    const RawMatrixDesc* m3, float* y3,
    const __half* x_h, int32_t M, float scale, cudaStream_t stream,
    const RawMatrixDesc* ba0 = nullptr, float* bay0 = nullptr,
    const RawMatrixDesc* ba1 = nullptr, float* bay1 = nullptr,
    bool* out_ba_fused = nullptr,
    const StrataDrP6HcCombineArgs* hc_comb = nullptr) {
  if (out_ba_fused) *out_ba_fused = false;
  strata_sync_shexp_cta_cap(stream);
  const int32_t cols = m0->cols;
  const int32_t tot_rows = m0->rows + (m1 ? m1->rows : 0) + (m2 ? m2->rows : 0) + (m3 ? m3->rows : 0);
  const uint8_t* w0 = m0->ptr;       const int32_t r0 = m0->rows,       rb0 = m0->row_bytes;
  const uint8_t* w1 = m1 ? m1->ptr : nullptr; const int32_t r1 = m1 ? m1->rows : 0, rb1 = m1 ? m1->row_bytes : 0;
  const uint8_t* w2 = m2 ? m2->ptr : nullptr; const int32_t r2 = m2 ? m2->rows : 0, rb2 = m2 ? m2->row_bytes : 0;
  const uint8_t* w3 = m3 ? m3->ptr : nullptr; const int32_t r3 = m3 ? m3->rows : 0, rb3 = m3 ? m3->row_bytes : 0;
  const float us2_0 = m0->uniform_s2;
  const float us2_1 = m1 ? m1->uniform_s2 : 0.0f;
  const float us2_2 = m2 ? m2->uniform_s2 : 0.0f;
  const float us2_3 = m3 ? m3->uniform_s2 : 0.0f;
  const uint8_t p6_a0 = m0->p6_dense_active, p6_b0 = m0->p6_dense_base_off;
  const uint8_t p6_a1 = m1 ? m1->p6_dense_active : 0u, p6_b1 = m1 ? m1->p6_dense_base_off : 0u;
  const uint8_t p6_a2 = m2 ? m2->p6_dense_active : 0u, p6_b2 = m2 ? m2->p6_dense_base_off : 0u;
  const uint8_t p6_a3 = m3 ? m3->p6_dense_active : 0u, p6_b3 = m3 ? m3->p6_dense_base_off : 0u;
  const bool is_p6 = ((p6_a0 | p6_a1 | p6_a2 | p6_a3) != 0u);
  auto launch = [&](auto nt_tag, auto p6_tag, int gy) {
    constexpr int NT = decltype(nt_tag)::value;
    constexpr bool P6 = decltype(p6_tag)::value;
    // [W8-A] On 48-SM GB10, tot_rows=2048 (ssm_out, attn_o, shexp_down) with WARPS=2 launches 64 CTAs (2x wave imbalance!).
    // WARPS=1 launches 128 CTAs (2.67 CTAs/SM, 8.7 KB SMEM). On sms >= 120 (170 SMs), HALF_R=true (8 rows/CTA) launches
    // 256 CTAs (1.51 waves, 6.4 KB SMEM) at M<=8 with exact per-row reduction order (STRATA_DENSE_8ROW=0 opt-out).
    const uint8_t dense_ef = (strata_dense_evict_first_enabled() && !strata_no_moe_evict_first()) ? 1u : 0u;
#ifndef STRATA_HIP_AMD
    // V15: DR-P6 R64/R32/R16/R12 (cols==4096, NT<=2, optional fused HC combine) & widened DR-P6 R32/R16 KS=1 (NT<=4, M>=1, tot_rows>16384, DF2 shapes).
    if constexpr (NT <= 4) {
      if (gy == 1 && strata_dense_dr_p6_enabled() && strata_dense_8row_enabled() && strata_dense_ks4_enabled() &&
          (reinterpret_cast<uintptr_t>(x_h) & 15u) == 0u) {
        const bool all_p6 = (p6_a0 != 0u) && (!w1 || p6_a1 != 0u) && (!w2 || p6_a2 != 0u) && (!w3 || p6_a3 != 0u);
        const bool mat0_ok = ((reinterpret_cast<uintptr_t>(w0) & 15u) == 0u) && (p6_a0 != 0u || (rb0 & 15) == 0);
        const bool mat1_ok = !w1 || (((reinterpret_cast<uintptr_t>(w1) & 15u) == 0u) && (p6_a1 != 0u || (rb1 & 15) == 0));
        const bool mat2_ok = !w2 || (((reinterpret_cast<uintptr_t>(w2) & 15u) == 0u) && (p6_a2 != 0u || (rb2 & 15) == 0));
        const bool mat3_ok = !w3 || (((reinterpret_cast<uintptr_t>(w3) & 15u) == 0u) && (p6_a3 != 0u || (rb3 & 15) == 0));
        const bool v7_ks4 = strata_v7_dense_ks4_enabled();
        const bool fmt_ok = P6 ? ((all_p6 || v7_ks4) && mat0_ok && mat1_ok && mat2_ok && mat3_ok)
                               : (v7_ks4 && mat0_ok && mat1_ok && mat2_ok && mat3_ok);
        const uint8_t dr_ef = (!strata_no_moe_evict_first()) ? 1u : 0u;
        if constexpr (NT <= 2) {
          const bool wide_ks_cols = (cols == 4096) ||
              (strata_dr_p6_wide_ks_enabled() && hc_comb == nullptr && cols >= 512 && (cols & 511) == 0);
          if (fmt_ok && w1 == nullptr && M >= 1 && wide_ks_cols && r0 >= 256 && r0 <= 2560) {
            if (launch_dr_p6_r64_hc_combine_nvfp4_cuda_t<P6, NT>(
                    w0, r0, cols, rb0, y0, x_h, M, scale, us2_0, p6_b0, dr_ef, stream, hc_comb)) {
              return;
            }
          }
        }
        if (fmt_ok && launch_multi_nvfp4_dr_p6_r32_ks1_cuda(
                m0, y0, m1, y1, m2, y2, m3, y3, x_h, M, scale, stream,
                ba0, bay0, ba1, bay1, out_ba_fused)) {
          return;
        }
      }
    }
#else
    (void)hc_comb;
#endif
    if constexpr (NT <= 2) {
      const bool v7_ks4 = strata_v7_dense_ks4_enabled();
      const bool allow_nt = (NT == 1) || (NT == 2 && v7_ks4);
      if (allow_nt) {
        // On sm_86+ >=80-SM GPUs (3090/4090/5090), M<=8 (and M=9..16 when STRATA_V7_DENSE_KS4=1) use 4-warp cooperative
        // K-split for both Planar-P6 and non-P6 (per-row s2, DF2) with balanced exact-row grid on single matrices.
        const int32_t min_ks4_cols = v7_ks4 ? 512 : 2048;
        const int32_t ks4_cols_mask = v7_ks4 ? 255 : 1023;
        const int32_t min_multi_ks4_rows = v7_ks4 ? 1024 : 2561;
        const bool all_p6 = (p6_a0 != 0u) && (!w1 || p6_a1 != 0u) && (!w2 || p6_a2 != 0u) && (!w3 || p6_a3 != 0u);
        const bool mat0_ok = ((reinterpret_cast<uintptr_t>(w0) & 15u) == 0u) && (p6_a0 != 0u || (rb0 & 15) == 0);
        const bool mat1_ok = !w1 || (((reinterpret_cast<uintptr_t>(w1) & 15u) == 0u) && (p6_a1 != 0u || (rb1 & 15) == 0));
        const bool mat2_ok = !w2 || (((reinterpret_cast<uintptr_t>(w2) & 15u) == 0u) && (p6_a2 != 0u || (rb2 & 15) == 0));
        const bool mat3_ok = !w3 || (((reinterpret_cast<uintptr_t>(w3) & 15u) == 0u) && (p6_a3 != 0u || (rb3 & 15) == 0));
        const bool ks4_fmt_ok = P6
            ? ((all_p6 || v7_ks4) && mat0_ok && mat1_ok && mat2_ok && mat3_ok)
            : (v7_ks4 && mat0_ok && mat1_ok && mat2_ok && mat3_ok);
        if (gy == 1 && ks4_fmt_ok && cols >= min_ks4_cols && (cols & ks4_cols_mask) == 0 &&
            (reinterpret_cast<uintptr_t>(x_h) & 15u) == 0u &&
            strata_dense_8row_enabled() && strata_dense_ks4_enabled()) {
          if (w1 == nullptr && r0 <= 2560) {
            int gx = (r0 + 7) / 8;
            const int32_t min_bal_r = strata_dr_bal_small_enabled() ? 256 : 1024;
            if (r0 >= min_bal_r && strata_dense_ks4_bal_enabled()) {
              const int32_t sms = strata_cuda_num_sms();
              if (sms > 0) {
                const int min_g = gx;
                const int mult  = (min_g + sms - 1) / sms;
                const int bal_g = mult * sms;
                if (bal_g >= min_g && bal_g <= r0) gx = bal_g;
              }
            }
            if (strata_dr_p6_pdl_enabled()) {
              strata_dr_p6_launch_pdl(
                  k_gemm_nvfp4_f16in_r8_ks4_t<P6, NT, true>, dim3(gx), dim3(128), 0, stream,
                  w0, r0, cols, rb0, y0, x_h, M, scale, us2_0, p6_b0, dense_ef);
            } else {
              strata_dr_p6_launch_pdl(
                  k_gemm_nvfp4_f16in_r8_ks4_t<P6, NT, false>, dim3(gx), dim3(128), 0, stream,
                  w0, r0, cols, rb0, y0, x_h, M, scale, us2_0, p6_b0, dense_ef);
            }
            return;
          }
          if (tot_rows >= min_multi_ks4_rows && tot_rows <= 16384 && strata_dense_multi_ks4_enabled()) {
            const int gx = ((r0 + 15) / 16) + (w1 ? ((r1 + 15) / 16) : 0) + (w2 ? ((r2 + 15) / 16) : 0) + (w3 ? ((r3 + 15) / 16) : 0);
            if constexpr (P6) {
              if (!all_p6) {
                strata_dr_p6_launch_pdl(
                    k_gemm_multi_nvfp4_f16in_r16_ks4_t<true, NT, true>, dim3(gx), dim3(128), 0, stream,
                    w0, r0, rb0, y0, w1, r1, rb1, y1, w2, r2, rb2, y2, w3, r3, rb3, y3,
                    cols, x_h, M, scale, us2_0, us2_1, us2_2, us2_3, p6_b0, p6_b1, p6_b2, p6_b3, dense_ef,
                    p6_a0, p6_a1, p6_a2, p6_a3);
                return;
              }
            }
            strata_dr_p6_launch_pdl(
                k_gemm_multi_nvfp4_f16in_r16_ks4_t<P6, NT, false>, dim3(gx), dim3(128), 0, stream,
                w0, r0, rb0, y0, w1, r1, rb1, y1, w2, r2, rb2, y2, w3, r3, rb3, y3,
                cols, x_h, M, scale, us2_0, us2_1, us2_2, us2_3, p6_b0, p6_b1, p6_b2, p6_b3, dense_ef,
                p6_a0, p6_a1, p6_a2, p6_a3);
            return;
          }
        }
        if (tot_rows <= 2560 && gy == 1 && strata_dense_8row_enabled()) {
          const int gx = ((r0 + 7) / 8) + (w1 ? ((r1 + 7) / 8) : 0) + (w2 ? ((r2 + 7) / 8) : 0) + (w3 ? ((r3 + 7) / 8) : 0);
          strata_launch_pdl(
              k_gemm_multi_nvfp4_f16in_t<NT, 1, P6, true>, dim3(gx, gy), dim3(32), 0, stream,
              w0, r0, rb0, y0, w1, r1, rb1, y1, w2, r2, rb2, y2, w3, r3, rb3, y3, cols, x_h, M, scale,
              us2_0, us2_1, us2_2, us2_3, p6_a0, p6_b0, p6_a1, p6_b1, p6_a2, p6_b2, p6_a3, p6_b3, dense_ef);
          return;
        }
        // On sms >= 120 (170 SMs), ssm_qkv+gate (~12352 rows) & attn_q+k+v (~5120 rows) underfill with WARPS=4
        // (194 / 80 CTAs). WARPS=2 (R_CTA=32, NTHR=64, 13.25 KiB SMEM -> 6 CTAs/SM = 79.5 KiB <= 100 KiB) launches
        // 386 / 160 CTAs, halving x_h load/SMEM write amplification vs WARPS=1 while doubling SM fill vs WARPS=4.
        if (tot_rows > 2560 && tot_rows <= 16384 && gy == 1 && strata_dense_8row_enabled()) {
          const int gx = ((r0 + 31) / 32) + (w1 ? ((r1 + 31) / 32) : 0) + (w2 ? ((r2 + 31) / 32) : 0) + (w3 ? ((r3 + 31) / 32) : 0);
          strata_launch_pdl(
              k_gemm_multi_nvfp4_f16in_t<NT, 2, P6, false>, dim3(gx, gy), dim3(64), 0, stream,
              w0, r0, rb0, y0, w1, r1, rb1, y1, w2, r2, rb2, y2, w3, r3, rb3, y3, cols, x_h, M, scale,
              us2_0, us2_1, us2_2, us2_3, p6_a0, p6_b0, p6_a1, p6_b1, p6_a2, p6_b2, p6_a3, p6_b3, dense_ef);
          return;
        }
      }
    }
    if (tot_rows <= 2560 && gy == 1 && (strata_cuda_num_sms() >= 80 || (!strata_no_w8_gdn_fuse() && tot_rows <= 2048))) {
      const int gx = ((r0 + 15) / 16) + (w1 ? ((r1 + 15) / 16) : 0) + (w2 ? ((r2 + 15) / 16) : 0) + (w3 ? ((r3 + 15) / 16) : 0);
      strata_launch_pdl(
          k_gemm_multi_nvfp4_f16in_t<NT, 1, P6>, dim3(gx, gy), dim3(32), 0, stream,
          w0, r0, rb0, y0, w1, r1, rb1, y1, w2, r2, rb2, y2, w3, r3, rb3, y3, cols, x_h, M, scale,
          us2_0, us2_1, us2_2, us2_3, p6_a0, p6_b0, p6_a1, p6_b1, p6_a2, p6_b2, p6_a3, p6_b3, dense_ef);
    } else if (tot_rows <= 2560) {
      const int gx = ((r0 + 31) / 32) + (w1 ? ((r1 + 31) / 32) : 0) + (w2 ? ((r2 + 31) / 32) : 0) + (w3 ? ((r3 + 31) / 32) : 0);
      strata_launch_pdl(
          k_gemm_multi_nvfp4_f16in_t<NT, 2, P6>, dim3(gx, gy), dim3(64), 0, stream,
          w0, r0, rb0, y0, w1, r1, rb1, y1, w2, r2, rb2, y2, w3, r3, rb3, y3, cols, x_h, M, scale,
          us2_0, us2_1, us2_2, us2_3, p6_a0, p6_b0, p6_a1, p6_b1, p6_a2, p6_b2, p6_a3, p6_b3, dense_ef);
    } else {
      const int gx = ((r0 + 63) / 64) + (w1 ? ((r1 + 63) / 64) : 0) + (w2 ? ((r2 + 63) / 64) : 0) + (w3 ? ((r3 + 63) / 64) : 0);
      strata_launch_pdl(
          k_gemm_multi_nvfp4_f16in_t<NT, 4, P6>, dim3(gx, gy), dim3(128), 0, stream,
          w0, r0, rb0, y0, w1, r1, rb1, y1, w2, r2, rb2, y2, w3, r3, rb3, y3, cols, x_h, M, scale,
          us2_0, us2_1, us2_2, us2_3, p6_a0, p6_b0, p6_a1, p6_b1, p6_a2, p6_b2, p6_a3, p6_b3, dense_ef);
    }
  };
  auto run_p6 = [&](auto p6_tag) {
    if (M <= 8)       launch(std::integral_constant<int, 1>{}, p6_tag, 1);
    else if (M <= 16) launch(std::integral_constant<int, 2>{}, p6_tag, 1);
    else if (M <= 24) launch(std::integral_constant<int, 3>{}, p6_tag, 1);
    else if (M <= 32) launch(std::integral_constant<int, 4>{}, p6_tag, 1);
    else if (M <= 40) launch(std::integral_constant<int, 5>{}, p6_tag, 1);
    else if (M <= 48) launch(std::integral_constant<int, 6>{}, p6_tag, 1);
    else              launch(std::integral_constant<int, 4>{}, p6_tag, (M + 31) / 32);
  };
  if (is_p6) run_p6(std::integral_constant<bool, true>{});
  else       run_p6(std::integral_constant<bool, false>{});
}

// V12.7.2 / V14.9 Register-Resident Dual BF16 GEMM (GDN beta + alpha, 96 rows x 2560) reading L2-hot __half* OR float*!
// 1 CTA per row (96 CTAs), 128 thr, weights read ONCE into registers -> ~6 us/layer, 0/0 spills!
template <bool X_F32 = false>
__global__ __launch_bounds__(128, 4)
void k_gemm_dual_bf16_f16in(
    const uint8_t* __restrict__ w0, int32_t r0, int32_t rb0, float* __restrict__ y0,
    const uint8_t* __restrict__ w1, int32_t r1, int32_t rb1, float* __restrict__ y1,
    int32_t cols, const void* __restrict__ x_in, int32_t M, float scale) {
  const int bx = static_cast<int>(blockIdx.x);
  const bool is1 = (bx >= r0);
  const int r = is1 ? (bx - r0) : bx;
  if (is1 ? (!w1 || r >= r1) : (r >= r0)) return;
  const uint8_t* rp = (is1 ? w1 : w0) + static_cast<size_t>(r) * (is1 ? rb1 : rb0);
  float* y = is1 ? y1 : y0;
  const int32_t y_stride = is1 ? r1 : r0;

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int cols8 = cols >> 3;
  const uint4*  w8 = reinterpret_cast<const uint4*>(rp);
  const uint4*  x8 = reinterpret_cast<const uint4*>(x_in);
  const float4* xf = reinterpret_cast<const float4*>(x_in);
  __shared__ float s_w[4];

  if (cols8 <= 384) {
    float wf[3][8];
    #pragma unroll
    for (int p = 0; p < 3; ++p) {
      const int j = (p << 7) + tid;
      if (j < cols8) {
        const uint4 wv = ldg_cs_u4(w8 + j);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
        wf[p][0] = f0.x; wf[p][1] = f0.y; wf[p][2] = f1.x; wf[p][3] = f1.y;
        wf[p][4] = f2.x; wf[p][5] = f2.y; wf[p][6] = f3.x; wf[p][7] = f3.y;
      } else {
        #pragma unroll
        for (int k = 0; k < 8; ++k) wf[p][k] = 0.0f;
      }
    }
    for (int m0 = 0; m0 < M; m0 += 4) {
      float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      #pragma unroll
      for (int p = 0; p < 3; ++p) {
        const int j = (p << 7) + tid;
        if (j < cols8) {
          #pragma unroll
          for (int dm = 0; dm < 4; ++dm) {
            if (m0 + dm < M) {
              if constexpr (X_F32) {
                const size_t base4 = (static_cast<size_t>(m0 + dm) * cols8 + j) * 2;
                const float4 a = __ldg(xf + base4);
                const float4 b = __ldg(xf + base4 + 1);
                acc[dm] = fmaf(wf[p][0], a.x, fmaf(wf[p][1], a.y, fmaf(wf[p][2], a.z, fmaf(wf[p][3], a.w, acc[dm]))));
                acc[dm] = fmaf(wf[p][4], b.x, fmaf(wf[p][5], b.y, fmaf(wf[p][6], b.z, fmaf(wf[p][7], b.w, acc[dm]))));
              } else {
                const uint4 xv = __ldg(x8 + static_cast<size_t>(m0 + dm) * cols8 + j);
                const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
                const float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
                const float2 a2 = __half22float2(*reinterpret_cast<const __half2*>(&xv.z));
                const float2 a3 = __half22float2(*reinterpret_cast<const __half2*>(&xv.w));
                acc[dm] = fmaf(wf[p][0], a0.x, fmaf(wf[p][1], a0.y, fmaf(wf[p][2], a1.x, fmaf(wf[p][3], a1.y, acc[dm]))));
                acc[dm] = fmaf(wf[p][4], a2.x, fmaf(wf[p][5], a2.y, fmaf(wf[p][6], a3.x, fmaf(wf[p][7], a3.y, acc[dm]))));
              }
            }
          }
        }
      }
      __shared__ float s_w4[4][4];
      #pragma unroll
      for (int dm = 0; dm < 4; ++dm) {
        const float vr = warp_reduce_sum(acc[dm]);
        if (lane == 0) s_w4[dm][wid] = vr;
      }
      __syncthreads();
      if (tid < 4 && m0 + tid < M) {
        y[static_cast<size_t>(m0 + tid) * y_stride + r] =
            (s_w4[tid][0] + s_w4[tid][1] + s_w4[tid][2] + s_w4[tid][3]) * scale;
      }
      if (m0 + 4 < M) __syncthreads();
    }
  } else {
    for (int m = 0; m < M; ++m) {
      float acc = 0.0f;
      for (int j = tid; j < cols8; j += 128) {
        const uint4 wv = __ldg(w8 + j);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
        if constexpr (X_F32) {
          const size_t base4 = (static_cast<size_t>(m) * cols8 + j) * 2;
          const float4 a = __ldg(xf + base4);
          const float4 b = __ldg(xf + base4 + 1);
          acc = fmaf(f0.x, a.x, fmaf(f0.y, a.y, fmaf(f1.x, a.z, fmaf(f1.y, a.w, acc))));
          acc = fmaf(f2.x, b.x, fmaf(f2.y, b.y, fmaf(f3.x, b.z, fmaf(f3.y, b.w, acc))));
        } else {
          const uint4 xv = __ldg(x8 + static_cast<size_t>(m) * cols8 + j);
          const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
          const float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
          const float2 a2 = __half22float2(*reinterpret_cast<const __half2*>(&xv.z));
          const float2 a3 = __half22float2(*reinterpret_cast<const __half2*>(&xv.w));
          acc = fmaf(f0.x, a0.x, fmaf(f0.y, a0.y, fmaf(f1.x, a1.x, fmaf(f1.y, a1.y, acc))));
          acc = fmaf(f2.x, a2.x, fmaf(f2.y, a2.y, fmaf(f3.x, a3.x, fmaf(f3.y, a3.y, acc))));
        }
      }
      acc = warp_reduce_sum(acc);
      if (lane == 0) s_w[wid] = acc;
      __syncthreads();
      if (tid == 0) y[static_cast<size_t>(m) * y_stride + r] = (s_w[0] + s_w[1] + s_w[2] + s_w[3]) * scale;
      if (m + 1 < M) __syncthreads();
    }
  }
}


}  // namespace strata
#endif  // STRATA_GPU
