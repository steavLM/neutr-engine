// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/common/ggml_quant_kernels.cuh.
#pragma once

#ifdef STRATA_GPU
namespace strata {

// =============================================================================
// V13.1 Spark 100+ tok/s Kernels:
//   - Path 2: Native On-Load Sub-4-Bit Routed MoE (GGML_Q3_32 3.30 bpw & GGML_Q2_16 2.55 bpw)
//   - Path 4: Fused NVFP4 Hyper-Connections (HC_DOWN+Inject+SiLU & HC_UP+Gate+Collapse)
// =============================================================================

template <int BM, int NTHR = 128>
__global__ __launch_bounds__(NTHR)
void k_hc_down_inject_silu_nvfp4_f32(
    const uint8_t* __restrict__ w_down_ptr, int32_t down_rows, int32_t down_rb,
    const uint8_t* __restrict__ w_inj_ptr,  int32_t inj_qtype, int32_t inj_rows, int32_t inj_rb,
    int32_t cols, const float* __restrict__ x_f32,
    int32_t m_off, int32_t m_cnt,
    float* __restrict__ y_lo, float* __restrict__ y_inj, float inv_hc,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl) {
  constexpr int NWARP = NTHR >> 5;
  const int gr = blockIdx.x;
  float acc[BM];
  #pragma unroll
  for (int m = 0; m < BM; ++m) acc[m] = 0.0f;
  const bool is_down = (gr < down_rows);
  if (is_down) {
    const uint8_t* row_ptr = w_down_ptr + static_cast<size_t>(gr) * down_rb;
    const uint8_t* sc_ptr  = row_ptr + nvfp4_scale_off(cols);
    const float s2 = __ldg(reinterpret_cast<const float*>(row_ptr + nvfp4_s2_off(cols)));
    const int nb16  = cols >> 4;
    const int cols4 = cols >> 2;
    const uint2* w8 = reinterpret_cast<const uint2*>(row_ptr);
    const float4* x4 = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(m_off) * cols);
    for (int b16 = threadIdx.x; b16 < nb16; b16 += NTHR) {
      const uint2 qw = __ldg(w8 + b16);
      const float bs = fp8_e4m3_to_fp32(__ldg(sc_ptr + b16)) * s2;
      float2 w[8];
      dequant_nvfp4_u2_f2(qw, w);
      const int c4 = b16 << 2;
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (m < m_cnt) {
          const size_t base4 = static_cast<size_t>(m) * cols4 + c4;
          const float4 a0 = __ldg(x4 + base4 + 0);
          const float4 a1 = __ldg(x4 + base4 + 1);
          const float4 a2 = __ldg(x4 + base4 + 2);
          const float4 a3 = __ldg(x4 + base4 + 3);
          float dot = w[0].x * a0.x;
          dot = fmaf(w[0].y, a0.y, dot); dot = fmaf(w[1].x, a0.z, dot); dot = fmaf(w[1].y, a0.w, dot);
          dot = fmaf(w[2].x, a1.x, dot); dot = fmaf(w[2].y, a1.y, dot); dot = fmaf(w[3].x, a1.z, dot); dot = fmaf(w[3].y, a1.w, dot);
          dot = fmaf(w[4].x, a2.x, dot); dot = fmaf(w[4].y, a2.y, dot); dot = fmaf(w[5].x, a2.z, dot); dot = fmaf(w[5].y, a2.w, dot);
          dot = fmaf(w[6].x, a3.x, dot); dot = fmaf(w[6].y, a3.y, dot); dot = fmaf(w[7].x, a3.z, dot); dot = fmaf(w[7].y, a3.w, dot);
          acc[m] = fmaf(dot, bs, acc[m]);
        }
      }
    }
  } else {
    const int lr = gr - down_rows;
    if (lr >= inj_rows) return;
    if (inj_qtype == GGML_BF16) {
      partial_fp32_row_bm<GGML_BF16, BM>(
          w_inj_ptr + static_cast<size_t>(lr) * inj_rb,
          x_f32 + static_cast<size_t>(m_off) * cols, cols, threadIdx.x, NTHR, acc);
    } else {
      partial_fp32_row_bm<GGML_F32, BM>(
          w_inj_ptr + static_cast<size_t>(lr) * inj_rb,
          x_f32 + static_cast<size_t>(m_off) * cols, cols, threadIdx.x, NTHR, acc);
    }
  }
  __shared__ float smem[BM][NWARP];
  const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
  #pragma unroll
  for (int m = 0; m < BM; ++m) {
    const float v = warp_reduce_sum(acc[m]);
    if (lane == 0) smem[m][wid] = v;
  }
  __syncthreads();
  if (static_cast<int>(threadIdx.x) < m_cnt) {
    const int m = threadIdx.x;
    float tot = smem[m][0];
    #pragma unroll
    for (int w = 1; w < NWARP; ++w) tot += smem[m][w];
    tot *= inv_hc;
    if (is_down) {
      float ex = 0.0f, tl = 0.0f;
      tot = eval_silu(is_neutr, tbl, tot, &ex, &tl);
      if (is_neutr) {
        if (ex != 0.0f) atomicAdd(d_ex + CH_HC_SILU, ex);
        if (tl != 0.0f) atomicAdd(d_tl + CH_HC_SILU, tl);
      }
      y_lo[static_cast<size_t>(m_off + m) * down_rows + gr] = tot;
    } else {
      const int lr = gr - down_rows;
      y_inj[static_cast<size_t>(m_off + m) * inj_rows + lr] = tot;
    }
  }
}

template <int BM>
__global__ __launch_bounds__(256)
void k_hc_up_gate_collapse_nvfp4_f32(
    const uint8_t* __restrict__ w_up_ptr, int32_t row_bytes, int32_t cols,
    const float* __restrict__ hc_lo_f32, int32_t m_off, int32_t m_cnt,
    const float* __restrict__ xn,
    float* __restrict__ mixed,
    int32_t hidden, int32_t hc,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl) {
  __shared__ float s_lo[BM * 512];
  const int cols4 = cols >> 2;
  const int tot4 = m_cnt * cols4;
  float4* s_lo4 = reinterpret_cast<float4*>(s_lo);
  const float4* g_lo4 = reinterpret_cast<const float4*>(hc_lo_f32 + static_cast<size_t>(m_off) * cols);
  for (int i = threadIdx.x; i < tot4; i += 256) s_lo4[i] = __ldg(g_lo4 + i);
  __syncthreads();

  const int hw     = threadIdx.x >> 4;
  const int lane16 = threadIdx.x & 15;
  const int s_id   = lane16 >> 2;
  const int l4     = lane16 & 3;
  const int i      = blockIdx.x * 16 + hw;
  const float inv_hc = 1.0f / static_cast<float>(hc);
  const int nb16   = cols >> 4;
  const int sc_off = nvfp4_scale_off(cols);
  const int s2_off = nvfp4_s2_off(cols);
  float ex = 0.0f, tl = 0.0f;

  if (i < hidden) {
    float p[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) p[m] = 0.0f;
    if (s_id < hc) {
      const int row = s_id * hidden + i;
      const uint8_t* rp = w_up_ptr + static_cast<size_t>(row) * row_bytes;
      const uint2* w8 = reinterpret_cast<const uint2*>(rp);
      const float s2 = __ldg(reinterpret_cast<const float*>(rp + s2_off));
      for (int b16 = l4; b16 < nb16; b16 += 4) {
        const uint2 qw = __ldg(w8 + b16);
        const float bs = fp8_e4m3_to_fp32(__ldg(rp + sc_off + b16)) * s2;
        float2 w[8];
        dequant_nvfp4_u2_f2(qw, w);
        const int c4 = b16 << 2;
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          if (m < m_cnt) {
            const float4 a0 = s_lo4[m * cols4 + c4 + 0];
            const float4 a1 = s_lo4[m * cols4 + c4 + 1];
            const float4 a2 = s_lo4[m * cols4 + c4 + 2];
            const float4 a3 = s_lo4[m * cols4 + c4 + 3];
            float dot = w[0].x * a0.x;
            dot = fmaf(w[0].y, a0.y, dot); dot = fmaf(w[1].x, a0.z, dot); dot = fmaf(w[1].y, a0.w, dot);
            dot = fmaf(w[2].x, a1.x, dot); dot = fmaf(w[2].y, a1.y, dot); dot = fmaf(w[3].x, a1.z, dot); dot = fmaf(w[3].y, a1.w, dot);
            dot = fmaf(w[4].x, a2.x, dot); dot = fmaf(w[4].y, a2.y, dot); dot = fmaf(w[5].x, a2.z, dot); dot = fmaf(w[5].y, a2.w, dot);
            dot = fmaf(w[6].x, a3.x, dot); dot = fmaf(w[6].y, a3.y, dot); dot = fmaf(w[7].x, a3.z, dot); dot = fmaf(w[7].y, a3.w, dot);
            p[m] = fmaf(dot, bs, p[m]);
          }
        }
      }
    }
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      p[m] += __shfl_xor_sync(0xFFFFFFFFu, p[m], 2);
      p[m] += __shfl_xor_sync(0xFFFFFFFFu, p[m], 1);
    }
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      float contrib = 0.0f;
      if (l4 == 0 && s_id < hc && m < m_cnt) {
        const float sig = eval_sigmoid(is_neutr, tbl, p[m], &ex, &tl);
        contrib = __ldg(xn + static_cast<size_t>(m_off + m) * (hc * hidden) + s_id * hidden + i) * sig;
      }
      contrib += __shfl_xor_sync(0xFFFFFFFFu, contrib, 8);
      contrib += __shfl_xor_sync(0xFFFFFFFFu, contrib, 4);
      if (lane16 == 0 && m < m_cnt) {
        mixed[static_cast<size_t>(m_off + m) * hidden + i] = contrib * inv_hc;
      }
    }
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_HC_SIG_GATE);
}

// Zero-stack-frame 16-element-per-lane decoders for GGML_Q3_32 (3.30 bpw) and GGML_Q2_16 (2.55 bpw)
// Reads bank-conflict-free SMEM directly at constant stride (33 or 17) -> 0 bytes stack frame, 0 spills!
// CUDA: zero-inclusive symmetric E2M1 codebook {0.0, 1.0, 2.0, 4.0} (eliminates +0.5*sc DC bias on exact zeros,
//   0-op e0=0u bitplane unpack to native Blackwell m16n8k64 NVFP4 Tensor Cores!).
// HIP: retains {0.5, 1.0, 2.0, 4.0} to match strata_rdna35_kernels.cuh 0x30003000u OR trick.
__device__ __forceinline__ float q3_decode_elem(uint32_t b0, uint32_t b1, uint32_t b2, uint32_t bit) {
  const bool l = (b0 & bit) != 0u;
#ifdef STRATA_HIP_AMD
  const float lo = l ? 1.0f : 0.5f;
#else
  const float lo = l ? 1.0f : 0.0f;
#endif
  const float hi = l ? 4.0f : 2.0f;
  const float m  = (b1 & bit) ? hi : lo;
  return (b2 & bit) ? -m : m;
}

__device__ __forceinline__ float q2_decode_elem(uint32_t w32, int q) {
  const float m = (w32 & (1u << q)) ? 1.000f : 0.300f;
  return (w32 & (1u << (16 + q))) ? -m : m;
}

template <int STRIDE>
__device__ __forceinline__ float dot_q3_u16_smem(
    uint32_t b0, uint32_t b1, uint32_t b2, const float* __restrict__ sx_col) {
  float dot = 0.0f;
  #pragma unroll
  for (int q = 0; q < 16; ++q) {
    dot = fmaf(q3_decode_elem(b0, b1, b2, 1u << q), sx_col[q * STRIDE], dot);
  }
  return dot;
}

template <int STRIDE>
__device__ __forceinline__ float dot_q2_u32_smem(
    uint32_t w32, const float* __restrict__ sx_col) {
  float sum_all = 0.0f;
  float sum_hi  = 0.0f;
  #pragma unroll
  for (int q = 0; q < 16; ++q) {
    const float x  = sx_col[q * STRIDE];
    const float sx = (w32 & (1u << (16 + q))) ? -x : x;
    sum_all += sx;
    sum_hi  += (w32 & (1u << q)) ? sx : 0.0f;
  }
  return fmaf(0.700f, sum_hi, 0.300f * sum_all);
}

// On-load GPU Converter: GGML_NVFP4 [rows, src_rb] -> GGML_Q3_32 or GGML_Q2_16 [rows, dst_rb]
// 1 warp per row (8 rows/CTA, 3-iter Lloyd-Max scale refinement, __ballot_sync bit-plane packing!)
template <int QT>
__global__ __launch_bounds__(256)
void k_quant_nvfp4_to_sub4_rows(
    const uint8_t* __restrict__ src_nvfp4, int32_t src_rb,
    uint8_t* __restrict__ dst_sub4, int32_t dst_rb,
    int32_t rows, int32_t cols) {
  const int wid  = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r    = static_cast<int>(blockIdx.x) * 8 + wid;
  if (r >= rows) return;

  __shared__ float s_sc[8][160];  // up to 160 blocks/row (cols<=5120 Q3_32, cols<=2560 Q2_16)

  const uint8_t* srow = src_nvfp4 + static_cast<size_t>(r) * src_rb;
  uint8_t* drow       = dst_sub4 + static_cast<size_t>(r) * dst_rb;
  const int s_sc_off  = nvfp4_scale_off(cols);
  const float src_s2  = __ldg(reinterpret_cast<const float*>(srow + nvfp4_s2_off(cols)));
  const int nb32      = cols >> 5;

  float row_max_sc = 0.0f;
  if constexpr (QT == GGML_Q3_32) {
    uint32_t* bp = reinterpret_cast<uint32_t*>(drow);
#ifdef STRATA_HIP_AMD
    constexpr float kQ3Mid0 = 0.1875f;
    constexpr float kQ3Lvl0 = 0.125f;
#else
    // Zero-inclusive E2M1 levels {0.0, 1.0, 2.0, 4.0} / 4.0 = {0.0, 0.25, 0.5, 1.0} (midpoints {0.125, 0.375, 0.750})
    constexpr float kQ3Mid0 = 0.125f;
    constexpr float kQ3Lvl0 = 0.0f;
#endif
    // Pass 1: 3-iter Lloyd-Max scale search per 32-elem block -> find row_max_sc for E4M3 scale quantization
    for (int b = 0; b < nb32; ++b) {
      const int b16 = (b << 1) + (lane >> 4);
      const float sc_nv = fp8_e4m3_to_fp32(__ldg(srow + s_sc_off + b16)) * src_s2;
      const uint8_t packed = __ldg(srow + (b << 4) + (lane >> 1));
      const uint8_t nib = (lane & 1) ? (packed >> 4) : (packed & 0x0Fu);
      const float v = e2m1_nibble_to_fp32(nib) * sc_nv;

      float amax = fabsf(v);
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
      float sc = fmaxf(amax, 1e-12f);
      #pragma unroll
      for (int it = 0; it < 3; ++it) {
        const float av = fabsf(v) / sc;
        float qm;
        if (av < kQ3Mid0)      { qm = kQ3Lvl0; }
        else if (av < 0.3750f) { qm = 0.250f; }
        else if (av < 0.7500f) { qm = 0.500f; }
        else                   { qm = 1.000f; }
        const float qv = (v < 0.0f) ? -qm : qm;
        float num = v * qv;
        float den = qv * qv;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          num += __shfl_xor_sync(0xFFFFFFFFu, num, off);
          den += __shfl_xor_sync(0xFFFFFFFFu, den, off);
        }
        if (den > 1e-12f && num > 0.0f) sc = num / den;
      }
      if (lane == 0) {
        const float bsc = (amax > 0.0f) ? sc : 0.0f;
        s_sc[wid][b] = bsc;
        row_max_sc = fmaxf(row_max_sc, bsc);
      }
    }
    row_max_sc = __shfl_sync(0xFFFFFFFFu, row_max_sc, 0);
    const float s2 = (row_max_sc > 0.0f) ? (row_max_sc * (1.0f / 448.0f)) : 0.0f;
    const float inv_s2 = (s2 > 0.0f) ? (1.0f / s2) : 0.0f;
    const int d_sc_off = q3_32_scale_off(cols);
    for (int b = lane; b < nb32; b += 32) {
      const uint8_t sc_u8 = float_to_fp8_e4m3_dev(s_sc[wid][b] * inv_s2);
      drow[d_sc_off + b] = sc_u8;
      s_sc[wid][b] = fp8_e4m3_to_fp32(sc_u8) * s2;
    }
    __syncwarp();
    // Pass 2: Re-assign exact nearest codes against the ACTUAL quantized FP8 E4M3 scale sc_q!
    for (int b = 0; b < nb32; ++b) {
      const int b16 = (b << 1) + (lane >> 4);
      const float sc_nv = fp8_e4m3_to_fp32(__ldg(srow + s_sc_off + b16)) * src_s2;
      const uint8_t packed = __ldg(srow + (b << 4) + (lane >> 1));
      const uint8_t nib = (lane & 1) ? (packed >> 4) : (packed & 0x0Fu);
      const float v = e2m1_nibble_to_fp32(nib) * sc_nv;
      const float sc_q = s_sc[wid][b];
      uint32_t code = 0u;
      if (sc_q > 0.0f) {
        const float av = fabsf(v) / sc_q;
        uint32_t m_idx;
        if (av < kQ3Mid0)      m_idx = 0u;
        else if (av < 0.3750f) m_idx = 1u;
        else if (av < 0.7500f) m_idx = 2u;
        else                   m_idx = 3u;
#ifdef STRATA_HIP_AMD
        const uint32_t sg = (v < 0.0f) ? 1u : 0u;
#else
        // Canonicalize exact 0.0 (m_idx == 0) to positive zero (+0.0, sg = 0)
        const uint32_t sg = (m_idx > 0u && v < 0.0f) ? 1u : 0u;
#endif
        code = m_idx | (sg << 2);
      }
      const uint32_t b0 = __ballot_sync(0xFFFFFFFFu, (code & 1u) != 0u);
      const uint32_t b1 = __ballot_sync(0xFFFFFFFFu, (code & 2u) != 0u);
      const uint32_t b2 = __ballot_sync(0xFFFFFFFFu, (code & 4u) != 0u);
      if (lane == 0) {
        bp[b * 3 + 0] = b0;
        bp[b * 3 + 1] = b1;
        bp[b * 3 + 2] = b2;
      }
    }
    // Store s2 * 0.25f so both q3_decode_elem ({0.0, 1.0, 2.0, 4.0}) and native Blackwell E2M1 MMA match bit-exactly!
    if (lane == 0) *reinterpret_cast<float*>(drow + q3_32_s2_off(cols)) = s2 * 0.25f;
  } else {
    // GGML_Q2_16: 2 blocks of 16 elements processed per warp iteration!
    uint32_t* bp = reinterpret_cast<uint32_t*>(drow);
    const int nb16 = cols >> 4;
    const int half_id = lane >> 4;  // 0 or 1
    for (int b = 0; b < nb32; ++b) {
      const int b16 = (b << 1) + half_id;
      const float sc_nv = fp8_e4m3_to_fp32(__ldg(srow + s_sc_off + b16)) * src_s2;
      const uint8_t packed = __ldg(srow + (b << 4) + (lane >> 1));
      const uint8_t nib = (lane & 1) ? (packed >> 4) : (packed & 0x0Fu);
      const float v = e2m1_nibble_to_fp32(nib) * sc_nv;

      float amax = fabsf(v);
      #pragma unroll
      for (int off = 8; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
      float sc = fmaxf(amax, 1e-12f);
      uint32_t m_bit = 0u, s_bit = 0u;
      #pragma unroll
      for (int it = 0; it < 3; ++it) {
        const float av = fabsf(v) / sc;
        // Midpoint of Lloyd-Max 2-bit levels {0.300, 1.000}: 0.650
        m_bit = (av >= 0.650f) ? 1u : 0u;
        s_bit = (v < 0.0f) ? 1u : 0u;
        const float qm = m_bit ? 1.000f : 0.300f;
        const float qv = s_bit ? -qm : qm;
        float num = v * qv;
        float den = qv * qv;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
          num += __shfl_xor_sync(0xFFFFFFFFu, num, off);
          den += __shfl_xor_sync(0xFFFFFFFFu, den, off);
        }
        if (den > 1e-12f && num > 0.0f) sc = num / den;
      }
      const uint32_t m_mask = __ballot_sync(0xFFFFFFFFu, m_bit != 0u);
      const uint32_t s_mask = __ballot_sync(0xFFFFFFFFu, s_bit != 0u);
      if (lane == 0) {
        bp[b * 2 + 0] = (m_mask & 0xFFFFu) | ((s_mask & 0xFFFFu) << 16);
        const float bsc = (amax > 0.0f) ? sc : 0.0f;
        s_sc[wid][b * 2 + 0] = bsc;
        row_max_sc = fmaxf(row_max_sc, bsc);
      } else if (lane == 16) {
        bp[b * 2 + 1] = (m_mask >> 16) | (s_mask & 0xFFFF0000u);
        const float bsc = (amax > 0.0f) ? sc : 0.0f;
        s_sc[wid][b * 2 + 1] = bsc;
        row_max_sc = fmaxf(row_max_sc, bsc);
      }
    }
    const float sc16 = __shfl_sync(0xFFFFFFFFu, row_max_sc, 16);
    row_max_sc = fmaxf(__shfl_sync(0xFFFFFFFFu, row_max_sc, 0), sc16);
    const float s2 = (row_max_sc > 0.0f) ? (row_max_sc * (1.0f / 448.0f)) : 0.0f;
    const float inv_s2 = (s2 > 0.0f) ? (1.0f / s2) : 0.0f;
    const int d_sc_off = q2_16_scale_off(cols);
    for (int b = lane; b < nb16; b += 32) {
      drow[d_sc_off + b] = float_to_fp8_e4m3_dev(s_sc[wid][b] * inv_s2);
    }
    if (lane == 0) *reinterpret_cast<float*>(drow + q2_16_s2_off(cols)) = s2;
  }
}

// Sub-4-Bit Single-Token (M=1) 2-Stage cp.async.cg Gate+Up+SiLU MoE (Q3_32 3.30 bpw & Q2_16 2.55 bpw)
// 16-elem/lane zero-bank-conflict s_x_full[5][16][33] pipeline (exact mirror of NVFP4 cp2, 1.38x/1.78x less DRAM!)
// Dynamically skips pruned experts (sel_ids[k] < 0) with ZERO DRAM traffic inside CUDA Graphs!
template <int QT, bool USE_STATIC = false>
__global__ __launch_bounds__(256, 2)
void k_moe_gate_up_swiglu_sub4_m1_cp2(
    const uint8_t* __restrict__ gate_base, int32_t gate_rb, int64_t gate_exp_bytes,
    const uint8_t* __restrict__ up_base,   int32_t up_rb,   int64_t up_exp_bytes,
    const uint8_t* const* __restrict__ slot_gate_ptrs,
    const uint8_t* const* __restrict__ slot_up_ptrs,
    const int32_t* __restrict__ sel_ids, const int32_t* __restrict__ subset_k,
    int32_t n_sub, int32_t inter, int32_t hidden,
    const float* __restrict__ x_f32, float* __restrict__ act_f32,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    int32_t ws_slot = 0) {
  int32_t* const ws_ctr = g_strata_ws_ctr + ((ws_slot & 7) << 3);
  constexpr int kMaxRowB = (QT == GGML_Q3_32) ? 1056 : 816;
  alignas(16) __shared__ uint8_t s_gu[2][8 * kMaxRowB];
  __shared__ float s_x_full[5][16][33];
  __shared__ float s_up[4];
  __shared__ int s_tile;

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int nb16   = hidden >> 4;
  const int cols4  = hidden >> 2;
  const int sc_off = (QT == GGML_Q3_32) ? q3_32_scale_off(hidden) : q2_16_scale_off(hidden);
  const int s2_off = (QT == GGML_Q3_32) ? q3_32_s2_off(hidden)    : q2_16_s2_off(hidden);
  const float4* x4 = reinterpret_cast<const float4*>(x_f32);

  for (int j = tid; j < cols4; j += 256) {
    const int blk16 = j >> 2;
    const int t_idx = blk16 >> 5;
    const int sl    = blk16 & 31;
    const int sq    = (j & 3) << 2;
    const float4 xv = __ldg(x4 + j);
    s_x_full[t_idx][sq + 0][sl] = xv.x;
    s_x_full[t_idx][sq + 1][sl] = xv.y;
    s_x_full[t_idx][sq + 2][sl] = xv.z;
    s_x_full[t_idx][sq + 3][sl] = xv.w;
  }

  const int r_tiles = inter >> 2;
  int active_sub = n_sub;
  if (!slot_gate_ptrs && !slot_up_ptrs) {
    int c = 0;
    for (int i = 0; i < n_sub; ++i) {
      const int kk = subset_k ? subset_k[i] : i;
      if (sel_ids[kk] >= 0) ++c;
      else break;
    }
    active_sub = c;
  }
  const int tot_tiles = active_sub * r_tiles;
  const int u4_half   = (4 * gate_rb) >> 4;
  const bool is_u     = (tid >= 128);
  const int t128      = tid & 127;
  const int n_k_tiles = (nb16 + 31) >> 5;
  float ex = 0.0f, tl = 0.0f;

  auto issue_tile = [&](int tile, int st) {
    const int ki = tile / r_tiles;
    const int rt = tile - ki * r_tiles;
    const int k  = subset_k ? subset_k[ki] : ki;
    const uint8_t* exp_p = is_u
        ? (slot_up_ptrs   ? slot_up_ptrs[k]   : (up_base   + static_cast<size_t>(sel_ids[k]) * up_exp_bytes))
        : (slot_gate_ptrs ? slot_gate_ptrs[k] : (gate_base + static_cast<size_t>(sel_ids[k]) * gate_exp_bytes));
    const uint8_t* src = exp_p + static_cast<size_t>(rt << 2) * gate_rb;
    uint8_t* dst = s_gu[st] + (is_u ? (4 * gate_rb) : 0);
    for (int i = t128; i < u4_half; i += 128) cp_async_cg_16_l2(dst + (i << 4), src + (i << 4));
    cp_async_commit_v9();
  };

  int tile = USE_STATIC ? static_cast<int>(blockIdx.x) : grab_ws_tile(ws_ctr, &s_tile);
  if (tile < tot_tiles) {
    issue_tile(tile, 0);
    int st = 0;
    for (;;) {
      const int nxt = USE_STATIC ? (tile + static_cast<int>(gridDim.x)) : grab_ws_tile(ws_ctr, &s_tile);
      if (nxt < tot_tiles) { issue_tile(nxt, st ^ 1); cp_async_wait_v9<1>(); }
      else                 { cp_async_wait_v9<0>(); }
      __syncthreads();

      const uint8_t* rp = s_gu[st] + wid * gate_rb;
      const uint32_t* bp = reinterpret_cast<const uint32_t*>(rp);
      const float s2 = *reinterpret_cast<const float*>(rp + s2_off);
      float acc = 0.0f;
      for (int t = 0; t < n_k_tiles; ++t) {
        const int k_blk = (t << 5) + lane;
        if (k_blk < nb16) {
          const float* sx_col = &s_x_full[t][0][lane];
          if constexpr (QT == GGML_Q3_32) {
            const int b32 = k_blk >> 1;
            const int sh  = (k_blk & 1) << 4;
            const uint32_t b0 = bp[b32 * 3 + 0] >> sh;
            const uint32_t b1 = bp[b32 * 3 + 1] >> sh;
            const uint32_t b2 = bp[b32 * 3 + 2] >> sh;
            const float bs = fp8_e4m3_to_fp32(rp[sc_off + b32]);
            acc = fmaf(dot_q3_u16_smem<33>(b0, b1, b2, sx_col), bs, acc);
          } else {
            const uint32_t w32 = bp[k_blk];
            const float bs = fp8_e4m3_to_fp32(rp[sc_off + k_blk]);
            acc = fmaf(dot_q2_u32_smem<33>(w32, sx_col), bs, acc);
          }
        }
      }
      const float v = warp_reduce_sum(acc) * s2;
      if (lane == 0 && wid >= 4) s_up[wid - 4] = v;
      __syncthreads();
      if (lane == 0 && wid < 4) {
        const int ki = tile / r_tiles;
        const int rt = tile - ki * r_tiles;
        const int k  = subset_k ? subset_k[ki] : ki;
        act_f32[static_cast<size_t>(k) * inter + (rt << 2) + wid] =
            eval_silu(is_neutr, tbl, v, &ex, &tl) * s_up[wid];
      }
      if (nxt >= tot_tiles) break;
      if constexpr (USE_STATIC) __syncthreads();
      tile = nxt;
      st ^= 1;
    }
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_MOE_MLP);
  if constexpr (!USE_STATIC) finish_ws_tile(ws_ctr);
}

// Sub-4-Bit Single-Token (M=1) 2-Stage cp.async.cg MoE Down Projection (16 rows/tile = 1 half-warp/row, ~13 KiB SMEM!)
template <int QT, bool USE_STATIC = false>
__global__ __launch_bounds__(256, 3)
void k_moe_down_proj_sub4_m1_cp2(
    const uint8_t* __restrict__ down_base, int32_t down_rb, int64_t down_exp_bytes,
    const uint8_t* const* __restrict__ slot_down_ptrs,
    const int32_t* __restrict__ sel_ids, const int32_t* __restrict__ subset_k,
    int32_t n_sub, int32_t hidden, int32_t inter,
    const float* __restrict__ act_f32, float* __restrict__ moe_down_tmp,
    int32_t ws_slot = 0) {
  int32_t* const ws_ctr = g_strata_ws_ctr + ((ws_slot & 7) << 3);
  constexpr int kMaxRowB = (QT == GGML_Q3_32) ? 320 : 256;
  alignas(16) __shared__ uint8_t s_w[2][16 * kMaxRowB];
  __shared__ float s_xa[3][16][17];
  __shared__ int s_tile;

  const int tid    = threadIdx.x;
  const int hw     = tid >> 4;
  const int lane16 = tid & 15;
  const int nb16   = inter >> 4;
  const int inter4 = inter >> 2;
  const int sc_off = (QT == GGML_Q3_32) ? q3_32_scale_off(inter) : q2_16_scale_off(inter);
  const int s2_off = (QT == GGML_Q3_32) ? q3_32_s2_off(inter)    : q2_16_s2_off(inter);
  const int r_tiles = hidden >> 4;
  int active_sub = n_sub;
  if (!slot_down_ptrs) {
    int c = 0;
    for (int i = 0; i < n_sub; ++i) {
      const int kk = subset_k ? subset_k[i] : i;
      if (sel_ids[kk] >= 0) ++c;
      else break;
    }
    active_sub = c;
  }
  const int tot_tiles = active_sub * r_tiles;
  const int u4_cnt    = (16 * down_rb) >> 4;

  auto issue_w = [&](int tile, int st) {
    const int ki = tile / r_tiles;
    const int rt = tile - ki * r_tiles;
    const int k  = subset_k ? subset_k[ki] : ki;
    const uint8_t* d_exp = slot_down_ptrs ? slot_down_ptrs[k] : (down_base + static_cast<size_t>(sel_ids[k]) * down_exp_bytes);
    const uint8_t* src = d_exp + static_cast<size_t>(rt << 4) * down_rb;
    uint8_t* dst = s_w[st];
    for (int i = tid; i < u4_cnt; i += 256) cp_async_cg_16_l2(dst + (i << 4), src + (i << 4));
    cp_async_commit_v9();
  };

  int tile = USE_STATIC ? static_cast<int>(blockIdx.x) : grab_ws_tile(ws_ctr, &s_tile);
  if (tile < tot_tiles) {
    issue_w(tile, 0);
    int st = 0;
    int last_k = -1;
    for (;;) {
      const int nxt = USE_STATIC ? (tile + static_cast<int>(gridDim.x)) : grab_ws_tile(ws_ctr, &s_tile);
      if (nxt < tot_tiles) { issue_w(nxt, st ^ 1); cp_async_wait_v9<1>(); }
      else                 { cp_async_wait_v9<0>(); }

      const int ki = tile / r_tiles;
      const int rt = tile - ki * r_tiles;
      const int k  = subset_k ? subset_k[ki] : ki;
      if (k != last_k) {
        const float4* x4 = reinterpret_cast<const float4*>(act_f32 + static_cast<size_t>(k) * inter);
        if (tid < inter4) {
          const int blk16  = tid >> 2;
          const int t_idx  = blk16 >> 4;
          const int s_lane = blk16 & 15;
          const int s_q4   = (tid & 3) << 2;
          const float4 xv  = __ldg(x4 + tid);
          s_xa[t_idx][s_q4 + 0][s_lane] = xv.x;
          s_xa[t_idx][s_q4 + 1][s_lane] = xv.y;
          s_xa[t_idx][s_q4 + 2][s_lane] = xv.z;
          s_xa[t_idx][s_q4 + 3][s_lane] = xv.w;
        }
        last_k = k;
      }
      __syncthreads();

      const uint8_t* rp = s_w[st] + hw * down_rb;
      const uint32_t* bp = reinterpret_cast<const uint32_t*>(rp);
      const float s2 = *reinterpret_cast<const float*>(rp + s2_off);
      float acc = 0.0f;
      #pragma unroll
      for (int ti = 0; ti < 3; ++ti) {
        const int k_blk = (ti << 4) + lane16;
        if (k_blk < nb16) {
          const float* sx_col = &s_xa[ti][0][lane16];
          if constexpr (QT == GGML_Q3_32) {
            const int b32 = k_blk >> 1;
            const int sh  = (k_blk & 1) << 4;
            const uint32_t b0 = bp[b32 * 3 + 0] >> sh;
            const uint32_t b1 = bp[b32 * 3 + 1] >> sh;
            const uint32_t b2 = bp[b32 * 3 + 2] >> sh;
            const float bs = fp8_e4m3_to_fp32(rp[sc_off + b32]);
            acc = fmaf(dot_q3_u16_smem<17>(b0, b1, b2, sx_col), bs, acc);
          } else {
            const uint32_t w32 = bp[k_blk];
            const float bs = fp8_e4m3_to_fp32(rp[sc_off + k_blk]);
            acc = fmaf(dot_q2_u32_smem<17>(w32, sx_col), bs, acc);
          }
        }
      }
      acc += __shfl_down_sync(0xFFFFFFFFu, acc, 8);
      acc += __shfl_down_sync(0xFFFFFFFFu, acc, 4);
      acc += __shfl_down_sync(0xFFFFFFFFu, acc, 2);
      acc += __shfl_down_sync(0xFFFFFFFFu, acc, 1);
      if (lane16 == 0) {
        moe_down_tmp[static_cast<size_t>(k) * hidden + (rt << 4) + hw] = acc * s2;
      }
      if (nxt >= tot_tiles) break;
      if constexpr (USE_STATIC) __syncthreads();
      tile = nxt;
      st ^= 1;
    }
  }
  if constexpr (!USE_STATIC) finish_ws_tile(ws_ctr);
}

// Sub-4-Bit Grouped Multi-Token (M>=2 verify, batch, & prefill) Gate+Up+SiLU MoE
// High-occupancy dim3((inter+7)/8, max_groups), 4 CTAs/SM, 1 warp/row Gate+Up together, 16-elem/lane bank-free sx!
template <int QT>
__global__ __launch_bounds__(256, 4)
void k_moe_gate_up_swiglu_sub4_grouped_cp2(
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
    int32_t /*ws_slot*/ = 0) {
  const int g = blockIdx.y;
  if (g >= *d_n_unique) return;
  if (blockIdx.x * 8 >= inter) return;
  const int cnt = grp_cnt[g];

  __shared__ int32_t s_e[4];
  __shared__ int32_t s_tm[4];
  __shared__ union {
    float full[5][16][33];  // 10,560 B -> single-barrier fast path for rem==1 && hidden<=2560!
    float tile[4][16][33];  //  8,448 B -> zero-bank-conflict path for rem=2..4!
  } sx;

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int r    = blockIdx.x * 8 + wid;
  const bool valid_r = (r < inter);

  const int off = grp_off[g];
  const int eid = grp_eid[g];
  const uint8_t* g_exp = grp_gate_ptrs ? grp_gate_ptrs[g] : (gate_base + static_cast<size_t>(eid) * gate_exp_bytes);
  const uint8_t* u_exp = grp_up_ptrs   ? grp_up_ptrs[g]   : (up_base   + static_cast<size_t>(eid) * up_exp_bytes);
  const int sc_off = (QT == GGML_Q3_32) ? q3_32_scale_off(hidden) : q2_16_scale_off(hidden);
  const int s2_off = (QT == GGML_Q3_32) ? q3_32_s2_off(hidden)    : q2_16_s2_off(hidden);
  const uint8_t* gp = valid_r ? (g_exp + static_cast<size_t>(r) * gate_rb) : nullptr;
  const uint8_t* up = valid_r ? (u_exp + static_cast<size_t>(r) * up_rb)   : nullptr;
  const uint32_t* gbp = reinterpret_cast<const uint32_t*>(gp);
  const uint32_t* ubp = reinterpret_cast<const uint32_t*>(up);
  const float gs2 = valid_r ? __ldg(reinterpret_cast<const float*>(gp + s2_off)) : 0.0f;
  const float us2 = valid_r ? __ldg(reinterpret_cast<const float*>(up + s2_off)) : 0.0f;

  const int nb16   = hidden >> 4;
  const int cols4  = hidden >> 2;
  const int t128   = tid & 127;
  const int s_lane = t128 >> 2;
  const int s_q4   = (t128 & 3) << 2;
  const float4* x4 = reinterpret_cast<const float4*>(x_f32);
  float ex = 0.0f, tl = 0.0f;

  auto run_bm = [&](auto bm_tag, int rem) {
    constexpr int BM = decltype(bm_tag)::value;
    if constexpr (BM == 1) {
      if (hidden <= 2560) {
        const float4* xrow = x4 + static_cast<size_t>(s_tm[0]) * cols4;
        for (int j = tid; j < cols4; j += 256) {
          const int blk16 = j >> 2;
          const int t_idx = blk16 >> 5;
          const int sl    = blk16 & 31;
          const int sq    = (j & 3) << 2;
          const float4 xv = __ldg(xrow + j);
          sx.full[t_idx][sq + 0][sl] = xv.x;
          sx.full[t_idx][sq + 1][sl] = xv.y;
          sx.full[t_idx][sq + 2][sl] = xv.z;
          sx.full[t_idx][sq + 3][sl] = xv.w;
        }
        __syncthreads();
        float acc_g = 0.0f, acc_u = 0.0f;
        const int n_tiles = (nb16 + 31) >> 5;
        for (int t = 0; t < n_tiles; ++t) {
          const int k_blk = (t << 5) + lane;
          if (valid_r && k_blk < nb16) {
            const float* sx_col = &sx.full[t][0][lane];
            if constexpr (QT == GGML_Q3_32) {
              const int b32 = k_blk >> 1;
              const int sh  = (k_blk & 1) << 4;
              const float bsg = fp8_e4m3_to_fp32(ldg_cs_u8(gp + sc_off + b32));
              const float bsu = fp8_e4m3_to_fp32(ldg_cs_u8(up + sc_off + b32));
              const uint32_t g0 = __ldg(gbp + b32 * 3 + 0) >> sh;
              const uint32_t g1 = __ldg(gbp + b32 * 3 + 1) >> sh;
              const uint32_t g2 = __ldg(gbp + b32 * 3 + 2) >> sh;
              const uint32_t u0 = __ldg(ubp + b32 * 3 + 0) >> sh;
              const uint32_t u1 = __ldg(ubp + b32 * 3 + 1) >> sh;
              const uint32_t u2 = __ldg(ubp + b32 * 3 + 2) >> sh;
              acc_g = fmaf(dot_q3_u16_smem<33>(g0, g1, g2, sx_col), bsg, acc_g);
              acc_u = fmaf(dot_q3_u16_smem<33>(u0, u1, u2, sx_col), bsu, acc_u);
            } else {
              const float bsg = fp8_e4m3_to_fp32(ldg_cs_u8(gp + sc_off + k_blk));
              const float bsu = fp8_e4m3_to_fp32(ldg_cs_u8(up + sc_off + k_blk));
              const uint32_t gw = __ldg(gbp + k_blk);
              const uint32_t uw = __ldg(ubp + k_blk);
              acc_g = fmaf(dot_q2_u32_smem<33>(gw, sx_col), bsg, acc_g);
              acc_u = fmaf(dot_q2_u32_smem<33>(uw, sx_col), bsu, acc_u);
            }
          }
        }
        const float gv = warp_reduce_sum(acc_g) * gs2;
        const float uv = warp_reduce_sum(acc_u) * us2;
        if (lane == 0 && valid_r) {
          act_f32[static_cast<size_t>(s_e[0]) * inter + r] = eval_silu(is_neutr, tbl, gv, &ex, &tl) * uv;
        }
        return;
      }
    }

    float acc_g[BM], acc_u[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) { acc_g[m] = 0.0f; acc_u[m] = 0.0f; }

    for (int k_tile = 0; k_tile < nb16; k_tile += 32) {
      const int elem_off = (k_tile << 4) + (t128 << 2);
      const bool x_ok = (elem_off < hidden);
      #pragma unroll
      for (int m = (tid >> 7); m < BM; m += 2) {
        if (m < rem && x_ok) {
          const float4 xv = __ldg(x4 + static_cast<size_t>(s_tm[m]) * cols4 + (elem_off >> 2));
          sx.tile[m][s_q4 + 0][s_lane] = xv.x;
          sx.tile[m][s_q4 + 1][s_lane] = xv.y;
          sx.tile[m][s_q4 + 2][s_lane] = xv.z;
          sx.tile[m][s_q4 + 3][s_lane] = xv.w;
        }
      }
      __syncthreads();
      const int k_blk = k_tile + lane;
      if (valid_r && k_blk < nb16) {
        float dg[BM], du[BM];
        #pragma unroll
        for (int m = 0; m < BM; ++m) { dg[m] = 0.0f; du[m] = 0.0f; }
        float bsg, bsu;
        if constexpr (QT == GGML_Q3_32) {
          const int b32 = k_blk >> 1;
          const int sh  = (k_blk & 1) << 4;
          bsg = fp8_e4m3_to_fp32(ldg_cs_u8(gp + sc_off + b32));
          bsu = fp8_e4m3_to_fp32(ldg_cs_u8(up + sc_off + b32));
          const uint32_t g0 = __ldg(gbp + b32 * 3 + 0) >> sh;
          const uint32_t g1 = __ldg(gbp + b32 * 3 + 1) >> sh;
          const uint32_t g2 = __ldg(gbp + b32 * 3 + 2) >> sh;
          const uint32_t u0 = __ldg(ubp + b32 * 3 + 0) >> sh;
          const uint32_t u1 = __ldg(ubp + b32 * 3 + 1) >> sh;
          const uint32_t u2 = __ldg(ubp + b32 * 3 + 2) >> sh;
          #pragma unroll
          for (int q = 0; q < 16; ++q) {
            const uint32_t bit = 1u << q;
            const float wg = q3_decode_elem(g0, g1, g2, bit);
            const float wu = q3_decode_elem(u0, u1, u2, bit);
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
              const float xq = sx.tile[m][q][lane];
              dg[m] = fmaf(wg, xq, dg[m]);
              du[m] = fmaf(wu, xq, du[m]);
            }
          }
        } else {
          bsg = fp8_e4m3_to_fp32(ldg_cs_u8(gp + sc_off + k_blk));
          bsu = fp8_e4m3_to_fp32(ldg_cs_u8(up + sc_off + k_blk));
          const uint32_t gw = __ldg(gbp + k_blk);
          const uint32_t uw = __ldg(ubp + k_blk);
          #pragma unroll
          for (int q = 0; q < 16; ++q) {
            const float wg = q2_decode_elem(gw, q);
            const float wu = q2_decode_elem(uw, q);
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
              const float xq = sx.tile[m][q][lane];
              dg[m] = fmaf(wg, xq, dg[m]);
              du[m] = fmaf(wu, xq, du[m]);
            }
          }
        }
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          acc_g[m] = fmaf(dg[m], bsg, acc_g[m]);
          acc_u[m] = fmaf(du[m], bsu, acc_u[m]);
        }
      }
      if (k_tile + 32 < nb16) __syncthreads();
    }
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      const float gv = warp_reduce_sum(acc_g[m]) * gs2;
      const float uv = warp_reduce_sum(acc_u[m]) * us2;
      if (lane == 0 && valid_r && m < rem) {
        act_f32[static_cast<size_t>(s_e[m]) * inter + r] = eval_silu(is_neutr, tbl, gv, &ex, &tl) * uv;
      }
    }
  };

  for (int base = 0; base < cnt; base += 4) {
    const int rem = min(4, cnt - base);
    if (tid < 4) {
      const int idx = (tid < rem) ? (base + tid) : base;
      const int ev  = sorted_entry[off + idx];
      s_e[tid]  = ev;
      s_tm[tid] = ev / K_exp;
    }
    __syncthreads();
    if (rem == 1) {
      run_bm(std::integral_constant<int, 1>{}, 1);
    } else {
      run_bm(std::integral_constant<int, 4>{}, rem);
    }
    if (base + 4 < cnt) __syncthreads();
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_MOE_MLP);
}

// Sub-4-Bit Grouped Multi-Token (M>=2 verify, batch, & prefill) MoE Down Projection
// High-occupancy dim3((hidden+15)/16, max_groups), 4 CTAs/SM, 16 rows/CTA (half-warp/row), 16-elem/lane bank-free s_xa!
template <int QT>
__global__ __launch_bounds__(256, 4)
void k_moe_down_proj_sub4_grouped_cp2(
    const uint8_t* __restrict__ down_base, int32_t down_rb, int64_t down_exp_bytes,
    const uint8_t* const* __restrict__ grp_down_ptrs,
    const int32_t* __restrict__ d_n_unique,
    const int32_t* __restrict__ grp_eid,
    const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ sorted_entry,
    int32_t hidden, int32_t inter,
    const float* __restrict__ act_f32, float* __restrict__ moe_down_tmp,
    int32_t /*ws_slot*/ = 0) {
  const int g = blockIdx.y;
  if (g >= *d_n_unique) return;
  if (blockIdx.x * 16 >= hidden) return;
  const int cnt = grp_cnt[g];

  __shared__ int32_t s_em[4];
  __shared__ float s_xa[4][3][16][17];  // 13,056 B -> 4 CTAs/SM, 0 bank conflicts!

  const int tid    = threadIdx.x;
  const int hw     = tid >> 4;
  const int lane16 = tid & 15;
  const int r      = blockIdx.x * 16 + hw;
  const bool vr    = (r < hidden);
  const int nb16   = inter >> 4;
  const int inter4 = inter >> 2;
  const int sc_off = (QT == GGML_Q3_32) ? q3_32_scale_off(inter) : q2_16_scale_off(inter);
  const int s2_off = (QT == GGML_Q3_32) ? q3_32_s2_off(inter)    : q2_16_s2_off(inter);

  const int off = grp_off[g];
  const int eid = grp_eid[g];
  const uint8_t* d_exp = grp_down_ptrs ? grp_down_ptrs[g] : (down_base + static_cast<size_t>(eid) * down_exp_bytes);
  const uint8_t* rp = vr ? (d_exp + static_cast<size_t>(r) * down_rb) : nullptr;
  const uint32_t* bp = reinterpret_cast<const uint32_t*>(rp);
  const float s2 = vr ? __ldg(reinterpret_cast<const float*>(rp + s2_off)) : 0.0f;
  const float4* x4 = reinterpret_cast<const float4*>(act_f32);

  auto run_dn = [&](auto bm_tag, int rem) {
    constexpr int BM = decltype(bm_tag)::value;
    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    for (int t0 = 0; t0 < nb16; t0 += 48) {
      const int rem_b16 = min(48, nb16 - t0);
      const int rem_f4  = rem_b16 << 2;
      const int base_f4 = t0 << 2;
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (m < rem && tid < rem_f4) {
          const int blk16  = tid >> 2;
          const int ti     = blk16 >> 4;
          const int s_lane = blk16 & 15;
          const int s_q4   = (tid & 3) << 2;
          const float4 xv  = __ldg(x4 + static_cast<size_t>(s_em[m]) * inter4 + base_f4 + tid);
          s_xa[m][ti][s_q4 + 0][s_lane] = xv.x;
          s_xa[m][ti][s_q4 + 1][s_lane] = xv.y;
          s_xa[m][ti][s_q4 + 2][s_lane] = xv.z;
          s_xa[m][ti][s_q4 + 3][s_lane] = xv.w;
        }
      }
      __syncthreads();
      #pragma unroll
      for (int ti = 0; ti < 3; ++ti) {
        const int k_loc = (ti << 4) + lane16;
        const int k_blk = t0 + k_loc;
        if (vr && k_blk < nb16) {
          if constexpr (BM == 1) {
            const float* sx_col = &s_xa[0][ti][0][lane16];
            if constexpr (QT == GGML_Q3_32) {
              const int b32 = k_blk >> 1;
              const int sh  = (k_blk & 1) << 4;
              const float bs = fp8_e4m3_to_fp32(ldg_cs_u8(rp + sc_off + b32));
              acc[0] = fmaf(dot_q3_u16_smem<17>(__ldg(bp + b32 * 3 + 0) >> sh, __ldg(bp + b32 * 3 + 1) >> sh, __ldg(bp + b32 * 3 + 2) >> sh, sx_col), bs, acc[0]);
            } else {
              const float bs = fp8_e4m3_to_fp32(ldg_cs_u8(rp + sc_off + k_blk));
              acc[0] = fmaf(dot_q2_u32_smem<17>(__ldg(bp + k_blk), sx_col), bs, acc[0]);
            }
          } else {
            float d[BM];
            #pragma unroll
            for (int m = 0; m < BM; ++m) d[m] = 0.0f;
            float bs;
            if constexpr (QT == GGML_Q3_32) {
              const int b32 = k_blk >> 1;
              const int sh  = (k_blk & 1) << 4;
              bs = fp8_e4m3_to_fp32(ldg_cs_u8(rp + sc_off + b32));
              const uint32_t b0 = __ldg(bp + b32 * 3 + 0) >> sh;
              const uint32_t b1 = __ldg(bp + b32 * 3 + 1) >> sh;
              const uint32_t b2 = __ldg(bp + b32 * 3 + 2) >> sh;
              #pragma unroll
              for (int q = 0; q < 16; ++q) {
                const float w = q3_decode_elem(b0, b1, b2, 1u << q);
                #pragma unroll
                for (int m = 0; m < BM; ++m) d[m] = fmaf(w, s_xa[m][ti][q][lane16], d[m]);
              }
            } else {
              bs = fp8_e4m3_to_fp32(ldg_cs_u8(rp + sc_off + k_blk));
              const uint32_t w32 = __ldg(bp + k_blk);
              #pragma unroll
              for (int q = 0; q < 16; ++q) {
                const float w = q2_decode_elem(w32, q);
                #pragma unroll
                for (int m = 0; m < BM; ++m) d[m] = fmaf(w, s_xa[m][ti][q][lane16], d[m]);
              }
            }
            #pragma unroll
            for (int m = 0; m < BM; ++m) acc[m] = fmaf(d[m], bs, acc[m]);
          }
        }
      }
      if (t0 + 48 < nb16) __syncthreads();
    }
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      float v = acc[m];
      v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
      v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
      v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
      v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
      if (lane16 == 0 && vr && m < rem) {
        moe_down_tmp[static_cast<size_t>(s_em[m]) * hidden + r] = v * s2;
      }
    }
  };

  for (int base = 0; base < cnt; base += 4) {
    const int rem = min(4, cnt - base);
    if (tid < 4) s_em[tid] = sorted_entry[off + ((tid < rem) ? (base + tid) : base)];
    __syncthreads();
    if (rem == 1) {
      run_dn(std::integral_constant<int, 1>{}, 1);
    } else {
      run_dn(std::integral_constant<int, 4>{}, rem);
    }
    if (base + 4 < cnt) __syncthreads();
  }
}

static inline void dispatch_moe_gate_up_swiglu_m1_cuda(
    const RawMatrixDesc& gate, int64_t gate_eb,
    const RawMatrixDesc& up,   int64_t up_eb,
    const uint8_t* const* slot_g, const uint8_t* const* slot_u,
    const int32_t* d_sel_ids, const int32_t* d_subset_k, int32_t n_sub,
    Q8_1Mat xq, float* act_f32, Q8_1Mat act_q,
    int32_t is_neutr, FastSplineTables tbl, float* d_ex, float* d_tl, cudaStream_t stream,
    const float* x_f32 = nullptr, __half* scratch_h = nullptr,
    bool skip_x_fwht = false,
    const RawMatrixDesc* shexp_gate = nullptr,
    const RawMatrixDesc* shexp_up   = nullptr,
    const float* shexp_gate_w = nullptr,
    float* shexp_gate_s = nullptr,
    float* shexp_act_f32 = nullptr) {
  if (n_sub <= 0) return;
#ifdef STRATA_HIP_AMD
  (void)shexp_act_f32;
  if ((gate.qtype == GGML_I4_H || gate.qtype == GGML_Q3_H || gate.qtype == GGML_Q2_H) && up.qtype == gate.qtype && x_f32 != nullptr &&
      (gate.cols & 127) == 0 && (gate.row_bytes & 15) == 0 && (up.row_bytes & 15) == 0 &&
      (gate_eb & 15) == 0 && (up_eb & 15) == 0) {
    if (scratch_h != nullptr && !skip_x_fwht) {
      if ((gate.cols & 255) == 0) k_rdna35_fwht_f32_to_f16_blk<256><<<((gate.cols >> 8) + 7) >> 3, 256, 0, stream>>>(x_f32, scratch_h, 1, gate.cols);
      else                        k_rdna35_fwht_f32_to_f16_blk<128><<<((gate.cols >> 7) + 7) >> 3, 256, 0, stream>>>(x_f32, scratch_h, 1, gate.cols);
    }
    const bool fuse_sh = (shexp_gate != nullptr && shexp_up != nullptr &&
                          shexp_gate->ptr != nullptr && shexp_up->ptr != nullptr &&
                          shexp_gate->qtype == GGML_I4_H && shexp_up->qtype == GGML_I4_H &&
                          shexp_gate->rows == gate.rows && shexp_gate->cols == gate.cols &&
                          d_subset_k == nullptr);
    const int n_row_blks = (gate.rows + 7) >> 3;
    const int gx = n_row_blks;
    const int gy = n_sub + (fuse_sh ? 1 : 0);
    dim3 grid(gx, gy);
    const uint8_t* sg_p = fuse_sh ? shexp_gate->ptr : nullptr;
    const int32_t sg_rb = fuse_sh ? shexp_gate->row_bytes : 0;
    const uint8_t* su_p = fuse_sh ? shexp_up->ptr : nullptr;
    const int32_t su_rb = fuse_sh ? shexp_up->row_bytes : 0;
    auto launch_gu = [&](auto qb_tag) {
      constexpr int QB = decltype(qb_tag)::value;
      if (scratch_h != nullptr) {
        k_rdna35_moe_gu_m1_i4h_fdot2<QB, false><<<grid, 256, 0, stream>>>(
            gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
            slot_g, slot_u, d_sel_ids, d_subset_k, gate.rows, gate.cols,
            x_f32, act_f32, is_neutr, tbl, d_ex, d_tl, scratch_h,
            sg_p, sg_rb, su_p, su_rb, fuse_sh ? shexp_gate_w : nullptr, fuse_sh ? shexp_gate_s : nullptr, n_sub);
      } else {
        k_rdna35_moe_gu_m1_i4h_fdot2<QB, true><<<grid, 256, 0, stream>>>(
            gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
            slot_g, slot_u, d_sel_ids, d_subset_k, gate.rows, gate.cols,
            x_f32, act_f32, is_neutr, tbl, d_ex, d_tl, nullptr,
            sg_p, sg_rb, su_p, su_rb, fuse_sh ? shexp_gate_w : nullptr, fuse_sh ? shexp_gate_s : nullptr, n_sub);
      }
    };
    if (gate.qtype == GGML_Q2_H)      launch_gu(std::integral_constant<int, 2>{});
    else if (gate.qtype == GGML_Q3_H) launch_gu(std::integral_constant<int, 3>{});
    else                              launch_gu(std::integral_constant<int, 4>{});
    return;
  }
#else
  (void)scratch_h; (void)skip_x_fwht;
#endif
  if ((gate.qtype == GGML_Q3_32 || gate.qtype == GGML_Q2_16) && up.qtype == gate.qtype && x_f32 != nullptr) {
#ifdef STRATA_HIP_AMD
    if ((gate.cols & 31) == 0) {
      dim3 grid((gate.rows + 7) / 8, n_sub);
      if (gate.qtype == GGML_Q3_32) {
        k_rdna35_moe_gu_m1_fdot2<GGML_Q3_32><<<grid, 256, 0, stream>>>(
            gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
            slot_g, slot_u, d_sel_ids, d_subset_k, gate.rows, gate.cols,
            x_f32, act_f32, is_neutr, tbl, d_ex, d_tl);
      } else {
        k_rdna35_moe_gu_m1_fdot2<GGML_Q2_16><<<grid, 256, 0, stream>>>(
            gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
            slot_g, slot_u, d_sel_ids, d_subset_k, gate.rows, gate.cols,
            x_f32, act_f32, is_neutr, tbl, d_ex, d_tl);
      }
      return;
    }
#endif
    const int tot_tiles = n_sub * (gate.rows >> 2);
    const int32_t sms = strata_cuda_num_sms();
    auto run_s4 = [&](auto qt_tag) {
      constexpr int QT = decltype(qt_tag)::value;
      if (sms >= 80) {
        const int g = strata_balanced_grid(tot_tiles, 3 * sms);
        k_moe_gate_up_swiglu_sub4_m1_cp2<QT, true><<<g, 256, 0, stream>>>(
            gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
            slot_g, slot_u, d_sel_ids, d_subset_k, n_sub, gate.rows, gate.cols,
            x_f32, act_f32, is_neutr, tbl, d_ex, d_tl, strata_ws_rank_slot());
      } else {
        const int g = (tot_tiles < 2 * sms) ? tot_tiles : (2 * sms);
        k_moe_gate_up_swiglu_sub4_m1_cp2<QT, false><<<g, 256, 0, stream>>>(
            gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
            slot_g, slot_u, d_sel_ids, d_subset_k, n_sub, gate.rows, gate.cols,
            x_f32, act_f32, is_neutr, tbl, d_ex, d_tl, strata_ws_rank_slot());
      }
    };
    if (gate.qtype == GGML_Q3_32) run_s4(std::integral_constant<int, GGML_Q3_32>{});
    else                          run_s4(std::integral_constant<int, GGML_Q2_16>{});
    return;
  }
  if (gate.qtype == GGML_NVFP4 && up.qtype == GGML_NVFP4 && x_f32 != nullptr) {
    const bool is_p6 = (gate.p6_exp_s2 != nullptr && gate.p6_exp_base_off != nullptr &&
                        up.p6_exp_s2 != nullptr && up.p6_exp_base_off != nullptr &&
                        slot_g == nullptr && slot_u == nullptr);
#ifdef STRATA_HIP_AMD
    if ((gate.cols & 31) == 0 && (gate.row_bytes & 15) == 0 && (up.row_bytes & 15) == 0 &&
        (gate_eb & 15) == 0 && (up_eb & 15) == 0) {
      dim3 grid((gate.rows + 7) / 8, n_sub);
      k_rdna35_moe_gu_m1_fdot2<GGML_NVFP4><<<grid, 256, 0, stream>>>(
          gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
          slot_g, slot_u, d_sel_ids, d_subset_k, gate.rows, gate.cols,
          x_f32, act_f32, is_neutr, tbl, d_ex, d_tl);
    } else
#endif
    if ((gate.rows & 3) == 0 && gate.cols <= 2560 && gate.row_bytes <= 1456 &&
        gate.row_bytes == up.row_bytes && (is_p6 ? ((gate.cols & 255) == 0) : ((gate.row_bytes & 15) == 0)) &&
        (gate_eb & 15) == 0 && (up_eb & 15) == 0 &&
        (slot_g != nullptr || (reinterpret_cast<uintptr_t>(gate.ptr) & 15) == 0) &&
        (slot_u != nullptr || (reinterpret_cast<uintptr_t>(up.ptr) & 15) == 0)) {
      const int tot_tiles = n_sub * (gate.rows >> 2);
      const int32_t sms = strata_cuda_num_sms();
#ifndef STRATA_HIP_AMD
      // [W8-A] Zero-atomic contiguous-range M=1 MoE GU + optional fused Shared Expert & Gate Scalar!
      if (!strata_no_w8_moe()) {
        const bool fuse_sh =
            (shexp_gate != nullptr && shexp_up != nullptr && shexp_act_f32 != nullptr &&
             d_subset_k == nullptr && slot_g == nullptr && slot_u == nullptr &&
             shexp_gate->qtype == GGML_NVFP4 && shexp_up->qtype == GGML_NVFP4 &&
             shexp_gate->rows == gate.rows && shexp_gate->cols == gate.cols &&
             shexp_up->rows == up.rows && shexp_up->cols == up.cols &&
             shexp_gate->row_bytes <= 1456 && shexp_up->row_bytes <= 1456 &&
             (shexp_gate->p6_dense_active ? ((shexp_gate->cols & 255) == 0) : ((shexp_gate->row_bytes & 15) == 0)) &&
             (shexp_up->p6_dense_active ? ((shexp_up->cols & 255) == 0) : ((shexp_up->row_bytes & 15) == 0)) &&
             (reinterpret_cast<uintptr_t>(shexp_gate->ptr) & 15) == 0 &&
             (reinterpret_cast<uintptr_t>(shexp_up->ptr) & 15) == 0);
        const bool is_2k =
            (gate.cols <= 2048 && gate.row_bytes <= 1168 &&
             (!fuse_sh || (shexp_gate->row_bytes <= 1168 && shexp_up->row_bytes <= 1168)));
        const int tot_w8 = (n_sub + (fuse_sh ? 1 : 0)) * (gate.rows >> 2);
        const int max_g = (is_2k ? 3 : 2) * sms;
        const int g = (sms >= 80) ? strata_balanced_grid(tot_w8, max_g)
                                  : ((tot_w8 < max_g) ? tot_w8 : max_g);
        const uint8_t* sg_p = fuse_sh ? shexp_gate->ptr : nullptr;
        const int32_t  sg_rb = fuse_sh ? shexp_gate->row_bytes : 0;
        const uint8_t  sg_p6 = fuse_sh ? shexp_gate->p6_dense_active : 0u;
        const uint8_t  sg_bo = fuse_sh ? shexp_gate->p6_dense_base_off : 0u;
        const float    sg_s2 = fuse_sh ? shexp_gate->uniform_s2 : 0.0f;
        const uint8_t* su_p = fuse_sh ? shexp_up->ptr : nullptr;
        const int32_t  su_rb = fuse_sh ? shexp_up->row_bytes : 0;
        const uint8_t  su_p6 = fuse_sh ? shexp_up->p6_dense_active : 0u;
        const uint8_t  su_bo = fuse_sh ? shexp_up->p6_dense_base_off : 0u;
        const float    su_s2 = fuse_sh ? shexp_up->uniform_s2 : 0.0f;
        float* sh_ac = fuse_sh ? shexp_act_f32 : nullptr;
        const float* sh_gw = fuse_sh ? shexp_gate_w : nullptr;
        float* sh_gs = fuse_sh ? shexp_gate_s : nullptr;
        const uint8_t moe_ef = strata_moe_ef_flag();
        const uint8_t sh_first = strata_qwen_moe_m1_fine() ? 1u : 0u;
        auto launch_m1_gu_w8 = [&](auto p6_tag) {
          constexpr bool P6 = decltype(p6_tag)::value;
          if (is_2k) {
            strata_launch_pdl(
                k_moe_gate_up_swiglu_nvfp4_m1_cp2_w8<P6, 1168, 4>, dim3(g), dim3(256), 0, stream,
                gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
                slot_g, slot_u, d_sel_ids, d_subset_k, n_sub, gate.rows, gate.cols,
                x_f32, act_f32, is_neutr, tbl, d_ex, d_tl,
                gate.p6_exp_s2, gate.p6_exp_base_off, up.p6_exp_s2, up.p6_exp_base_off,
                sg_p, sg_rb, sg_p6, sg_bo, sg_s2, su_p, su_rb, su_p6, su_bo, su_s2,
                sh_ac, sh_gw, sh_gs, moe_ef, sh_first);
          } else {
            strata_launch_pdl(
                k_moe_gate_up_swiglu_nvfp4_m1_cp2_w8<P6, 1456, 5>, dim3(g), dim3(256), 0, stream,
                gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
                slot_g, slot_u, d_sel_ids, d_subset_k, n_sub, gate.rows, gate.cols,
                x_f32, act_f32, is_neutr, tbl, d_ex, d_tl,
                gate.p6_exp_s2, gate.p6_exp_base_off, up.p6_exp_s2, up.p6_exp_base_off,
                sg_p, sg_rb, sg_p6, sg_bo, sg_s2, su_p, su_rb, su_p6, su_bo, su_s2,
                sh_ac, sh_gw, sh_gs, moe_ef, sh_first);
          }
        };
        if (is_p6) launch_m1_gu_w8(std::integral_constant<bool, true>{});
        else       launch_m1_gu_w8(std::integral_constant<bool, false>{});
      } else
#endif
      {
      auto launch_m1_gu = [&](auto p6_tag) {
        constexpr bool P6 = decltype(p6_tag)::value;
        if (sms >= 80) {
          const int g = strata_balanced_grid(tot_tiles, 3 * sms);
          k_moe_gate_up_swiglu_nvfp4_m1_cp2<true, P6><<<g, 256, 0, stream>>>(
              gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
              slot_g, slot_u, d_sel_ids, d_subset_k, n_sub, gate.rows, gate.cols,
              x_f32, act_f32, is_neutr, tbl, d_ex, d_tl, strata_ws_rank_slot(),
              gate.p6_exp_s2, gate.p6_exp_base_off, up.p6_exp_s2, up.p6_exp_base_off);
        } else {
          const int g = (tot_tiles < 2 * sms) ? tot_tiles : (2 * sms);
          k_moe_gate_up_swiglu_nvfp4_m1_cp2<false, P6><<<g, 256, 0, stream>>>(
              gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
              slot_g, slot_u, d_sel_ids, d_subset_k, n_sub, gate.rows, gate.cols,
              x_f32, act_f32, is_neutr, tbl, d_ex, d_tl, strata_ws_rank_slot(),
              gate.p6_exp_s2, gate.p6_exp_base_off, up.p6_exp_s2, up.p6_exp_base_off);
        }
      };
      if (is_p6) launch_m1_gu(std::integral_constant<bool, true>{});
      else       launch_m1_gu(std::integral_constant<bool, false>{});
      }
    } else {
      dim3 grid((gate.rows + 7) / 8, n_sub);
      k_moe_gate_up_swiglu_nvfp4_m1<<<grid, 256, 0, stream>>>(
          gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
          slot_g, slot_u, d_sel_ids, d_subset_k, gate.rows, gate.cols,
          x_f32, act_f32, is_neutr, tbl, d_ex, d_tl);
    }
    if (act_q.q != nullptr) {
      k_quant_q8_1_entries<<<dim3((gate.rows + 255) / 256, n_sub), 256, 0, stream>>>(
          act_f32, act_q, d_subset_k, gate.rows, n_sub);
    }
    return;
  }
  if ((gate.qtype == GGML_IQ3_XXS || gate.qtype == GGML_IQ3_S || gate.qtype == GGML_IQ4_XS || gate.qtype == GGML_IQ2_S) && (gate.cols & 255) == 0) {
    dim3 g8((gate.rows + 7) / 8, n_sub);
    auto run_m1_w8 = [&](auto q8x2_tag) {
      constexpr bool UQ = decltype(q8x2_tag)::value;
      if (gate.qtype == GGML_IQ3_XXS) {
        k_moe_gate_up_swiglu_m1_w8<GGML_IQ3_XXS, UQ><<<g8, 128, 0, stream>>>(
            gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
            slot_g, slot_u, d_sel_ids, d_subset_k, gate.rows, gate.cols,
            xq, act_f32, is_neutr, tbl, d_ex, d_tl);
      } else if (gate.qtype == GGML_IQ3_S) {
        k_moe_gate_up_swiglu_m1_w8<GGML_IQ3_S, UQ><<<g8, 128, 0, stream>>>(
            gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
            slot_g, slot_u, d_sel_ids, d_subset_k, gate.rows, gate.cols,
            xq, act_f32, is_neutr, tbl, d_ex, d_tl);
      } else if (gate.qtype == GGML_IQ4_XS) {
        k_moe_gate_up_swiglu_m1_w8<GGML_IQ4_XS, UQ><<<g8, 128, 0, stream>>>(
            gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
            slot_g, slot_u, d_sel_ids, d_subset_k, gate.rows, gate.cols,
            xq, act_f32, is_neutr, tbl, d_ex, d_tl);
      } else {
        k_moe_gate_up_swiglu_m1_w8<GGML_IQ2_S, UQ><<<g8, 128, 0, stream>>>(
            gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
            slot_g, slot_u, d_sel_ids, d_subset_k, gate.rows, gate.cols,
            xq, act_f32, is_neutr, tbl, d_ex, d_tl);
      }
    };
    if (xq.q_lo != nullptr) run_m1_w8(std::integral_constant<bool, true>{});
    else                    run_m1_w8(std::integral_constant<bool, false>{});
    if (act_q.q != nullptr) {
      k_quant_q8_1_entries<<<dim3((gate.rows + 255) / 256, n_sub), 256, 0, stream>>>(
          act_f32, act_q, d_subset_k, gate.rows, n_sub);
    }
    return;
  }
  dim3 grid((gate.rows + 3) / 4, n_sub);
  auto run = [&](auto tag) {
    constexpr int32_t QT = decltype(tag)::value;
    k_moe_gate_up_swiglu_m1_f32<QT><<<grid, 128, 0, stream>>>(
        gate.ptr, gate.row_bytes, gate_eb, up.ptr, up.row_bytes, up_eb,
        slot_g, slot_u, d_sel_ids, d_subset_k, gate.rows, gate.cols,
        xq, act_f32, is_neutr, tbl, d_ex, d_tl);
  };
  switch (gate.qtype) {
    case GGML_IQ3_XXS: run(std::integral_constant<int32_t, GGML_IQ3_XXS>{}); break;
    case GGML_IQ3_S:   run(std::integral_constant<int32_t, GGML_IQ3_S>{}); break;
    case GGML_IQ4_XS:  run(std::integral_constant<int32_t, GGML_IQ4_XS>{}); break;
    case GGML_IQ2_S:   run(std::integral_constant<int32_t, GGML_IQ2_S>{}); break;
    case GGML_IQ4_NL:  run(std::integral_constant<int32_t, GGML_IQ4_NL>{}); break;
    case GGML_Q5_0:    run(std::integral_constant<int32_t, GGML_Q5_0>{}); break;
    case GGML_Q8_0:    run(std::integral_constant<int32_t, GGML_Q8_0>{}); break;
    case GGML_Q4_0:    run(std::integral_constant<int32_t, GGML_Q4_0>{}); break;
    case GGML_Q4_K:    run(std::integral_constant<int32_t, GGML_Q4_K>{}); break;
    case GGML_Q6_K:    run(std::integral_constant<int32_t, GGML_Q6_K>{}); break;
    default: break;
  }
  if (act_q.q != nullptr) {
    k_quant_q8_1_entries<<<dim3((gate.rows + 255) / 256, n_sub), 256, 0, stream>>>(
        act_f32, act_q, d_subset_k, gate.rows, n_sub);
  }
}

static inline void dispatch_moe_down_m1_cuda(
    const RawMatrixDesc& down, int64_t down_eb,
    const uint8_t* const* slot_d,
    const int32_t* d_sel_ids, const int32_t* d_subset_k, int32_t n_sub,
    Q8_1Mat act_q, float* moe_down_tmp, cudaStream_t stream,
    const float* act_f32 = nullptr, __half* scratch_h = nullptr,
    const RawMatrixDesc* shexp_down = nullptr,
    float* shexp_out = nullptr,
    const float* shexp_act_f32 = nullptr) {
  if (n_sub <= 0) return;
#ifdef STRATA_HIP_AMD
  (void)shexp_act_f32;
  if ((down.qtype == GGML_I4_H || down.qtype == GGML_Q3_H || down.qtype == GGML_Q2_H) && act_f32 != nullptr && (down.cols & 127) == 0 &&
      (down.row_bytes & 15) == 0 && (down_eb & 15) == 0) {
    const bool fuse_sh = (shexp_down != nullptr && shexp_down->ptr != nullptr && shexp_out != nullptr &&
                          shexp_down->qtype == GGML_I4_H && shexp_down->rows == down.rows && shexp_down->cols == down.cols &&
                          d_subset_k == nullptr);
    const int32_t tot_rows = n_sub + (fuse_sh ? 1 : 0);
    // Wave 9I: Fuse H128 FWHT into k_rdna35_moe_dn_m1_i4h_fdot2 s_x prologue when cols <= 1024 (kills 48 fwht<128> launches!)
    static const bool hip_moe_dn_lds = (getenv("STRATA_HIP_MOE_DN_LDS") && atoi(getenv("STRATA_HIP_MOE_DN_LDS")) != 0);
    const bool use_fused_lds = (d_subset_k != nullptr) || (hip_moe_dn_lds && down.cols <= 1024);
    __half* dn_scratch_h = use_fused_lds ? nullptr : scratch_h;
    if (dn_scratch_h != nullptr) {
      if ((down.cols & 255) == 0) k_rdna35_fwht_f32_to_f16_blk<256><<<(tot_rows * (down.cols >> 8) + 7) >> 3, 256, 0, stream>>>(act_f32, dn_scratch_h, tot_rows, down.cols);
      else                        k_rdna35_fwht_f32_to_f16_blk<128><<<(tot_rows * (down.cols >> 7) + 7) >> 3, 256, 0, stream>>>(act_f32, dn_scratch_h, tot_rows, down.cols);
    }
    const uint8_t* sd_p = fuse_sh ? shexp_down->ptr : nullptr;
    const int32_t sd_rb = fuse_sh ? shexp_down->row_bytes : 0;
    auto launch_dn = [&](auto qb_tag) {
      constexpr int QB = decltype(qb_tag)::value;
      if (dn_scratch_h != nullptr) {
        constexpr int LPR = (QB == 2) ? 8 : 32;
        constexpr int RPC = 256 / LPR;
        dim3 grid((down.rows + RPC - 1) / RPC, tot_rows);
        k_rdna35_moe_dn_m1_i4h_fdot2<QB, false, LPR><<<grid, 256, 0, stream>>>(
            down.ptr, down.row_bytes, down_eb, slot_d, d_sel_ids, d_subset_k,
            down.rows, down.cols, act_f32, moe_down_tmp, dn_scratch_h,
            sd_p, sd_rb, fuse_sh ? shexp_out : nullptr, n_sub);
      } else {
        constexpr int LPR = (QB == 2) ? 8 : 16;
        constexpr int RPC = 256 / LPR;
        dim3 grid((down.rows + RPC - 1) / RPC, tot_rows);
        k_rdna35_moe_dn_m1_i4h_fdot2<QB, true, LPR><<<grid, 256, 0, stream>>>(
            down.ptr, down.row_bytes, down_eb, slot_d, d_sel_ids, d_subset_k,
            down.rows, down.cols, act_f32, moe_down_tmp, nullptr,
            sd_p, sd_rb, fuse_sh ? shexp_out : nullptr, n_sub);
      }
    };
    if (down.qtype == GGML_Q2_H)      launch_dn(std::integral_constant<int, 2>{});
    else if (down.qtype == GGML_Q3_H) launch_dn(std::integral_constant<int, 3>{});
    else                              launch_dn(std::integral_constant<int, 4>{});
    return;
  }
#else
  (void)scratch_h;
#endif
  if ((down.qtype == GGML_Q3_32 || down.qtype == GGML_Q2_16) && act_f32 != nullptr) {
#ifdef STRATA_HIP_AMD
    if ((down.cols & 31) == 0) {
      dim3 grid((down.rows + 15) / 16, n_sub);
      if (down.qtype == GGML_Q3_32) {
        k_rdna35_moe_dn_m1_fdot2<GGML_Q3_32><<<grid, 256, 0, stream>>>(
            down.ptr, down.row_bytes, down_eb, slot_d, d_sel_ids, d_subset_k,
            down.rows, down.cols, act_f32, moe_down_tmp);
      } else {
        k_rdna35_moe_dn_m1_fdot2<GGML_Q2_16><<<grid, 256, 0, stream>>>(
            down.ptr, down.row_bytes, down_eb, slot_d, d_sel_ids, d_subset_k,
            down.rows, down.cols, act_f32, moe_down_tmp);
      }
      return;
    }
#endif
    const int tot_tiles = n_sub * (down.rows >> 4);
    const int32_t sms = strata_cuda_num_sms();
    auto run_s4 = [&](auto qt_tag) {
      constexpr int QT = decltype(qt_tag)::value;
      if (sms >= 80) {
        const int g = strata_balanced_grid(tot_tiles, 3 * sms);
        k_moe_down_proj_sub4_m1_cp2<QT, true><<<g, 256, 0, stream>>>(
            down.ptr, down.row_bytes, down_eb, slot_d, d_sel_ids, d_subset_k,
            n_sub, down.rows, down.cols, act_f32, moe_down_tmp, strata_ws_rank_slot());
      } else {
        const int g = (tot_tiles < 2 * sms) ? tot_tiles : (2 * sms);
        k_moe_down_proj_sub4_m1_cp2<QT, false><<<g, 256, 0, stream>>>(
            down.ptr, down.row_bytes, down_eb, slot_d, d_sel_ids, d_subset_k,
            n_sub, down.rows, down.cols, act_f32, moe_down_tmp, strata_ws_rank_slot());
      }
    };
    if (down.qtype == GGML_Q3_32) run_s4(std::integral_constant<int, GGML_Q3_32>{});
    else                          run_s4(std::integral_constant<int, GGML_Q2_16>{});
    return;
  }
  if (down.qtype == GGML_NVFP4 && act_f32 != nullptr) {
#ifdef STRATA_HIP_AMD
    if ((down.cols & 31) == 0 && (down.row_bytes & 15) == 0 && (down_eb & 15) == 0) {
      dim3 grid((down.rows + 15) / 16, n_sub);
      k_rdna35_moe_dn_m1_fdot2<GGML_NVFP4><<<grid, 256, 0, stream>>>(
          down.ptr, down.row_bytes, down_eb, slot_d, d_sel_ids, d_subset_k,
          down.rows, down.cols, act_f32, moe_down_tmp);
      return;
    }
#endif
    const bool is_p6 = (down.p6_exp_s2 != nullptr && down.p6_exp_base_off != nullptr && slot_d == nullptr);
    if ((down.rows & 15) == 0 && down.cols <= 768 && down.row_bytes <= 448 &&
        (is_p6 ? ((down.cols & 255) == 0) : ((down.row_bytes & 15) == 0)) && (down_eb & 15) == 0 &&
        (slot_d != nullptr || (reinterpret_cast<uintptr_t>(down.ptr) & 15) == 0)) {
      const int tot_tiles = n_sub * (down.rows >> 4);
      const int32_t sms = strata_cuda_num_sms();
#ifndef STRATA_HIP_AMD
      // [W8-A] Zero-atomic contiguous-range M=1 MoE Down + optional fused Shared Expert Down (3 CTAs/SM = 144 CTAs on GB10)!
      if (!strata_no_w8_moe()) {
        const bool fuse_sh =
            (shexp_down != nullptr && shexp_act_f32 != nullptr && shexp_out != nullptr &&
             d_subset_k == nullptr && slot_d == nullptr &&
             shexp_down->qtype == GGML_NVFP4 &&
             shexp_down->rows == down.rows && shexp_down->cols == down.cols &&
             shexp_down->row_bytes <= 448 &&
             (shexp_down->p6_dense_active ? ((shexp_down->cols & 255) == 0) : ((shexp_down->row_bytes & 15) == 0)) &&
             (reinterpret_cast<uintptr_t>(shexp_down->ptr) & 15) == 0);
        const bool is_512 =
            (down.cols <= 512 && down.row_bytes <= 320 &&
             (!fuse_sh || shexp_down->row_bytes <= 320));
        const bool use_fine = strata_qwen_moe_m1_fine();
        const int tot_w8 = (n_sub + (fuse_sh ? 1 : 0)) * (down.rows >> (use_fine ? 3 : 4));
        const int max_g = (use_fine ? 6 : 3) * sms;
        const int g = (sms >= 80 || use_fine) ? strata_balanced_grid(tot_w8, max_g)
                                              : ((tot_w8 < max_g) ? tot_w8 : max_g);
        const uint8_t* sd_p = fuse_sh ? shexp_down->ptr : nullptr;
        const int32_t  sd_rb = fuse_sh ? shexp_down->row_bytes : 0;
        const uint8_t  sd_p6 = fuse_sh ? shexp_down->p6_dense_active : 0u;
        const uint8_t  sd_bo = fuse_sh ? shexp_down->p6_dense_base_off : 0u;
        const float    sd_s2 = fuse_sh ? shexp_down->uniform_s2 : 0.0f;
        const float*   sh_ac = fuse_sh ? shexp_act_f32 : nullptr;
        float*         sh_o  = fuse_sh ? shexp_out : nullptr;
        const uint8_t moe_ef = strata_moe_ef_flag();
        auto launch_m1_dn_w8 = [&](auto p6_tag) {
          constexpr bool P6 = decltype(p6_tag)::value;
          if (use_fine) {
            if (is_512) {
              strata_launch_pdl(
                  k_moe_down_proj_nvfp4_m1_cp2_w8_r8<P6, 2>, dim3(g), dim3(256), 0, stream,
                  down.ptr, down.row_bytes, down_eb, slot_d, d_sel_ids, d_subset_k,
                  n_sub, down.rows, down.cols, act_f32, moe_down_tmp,
                  down.p6_exp_s2, down.p6_exp_base_off,
                  sd_p, sd_rb, sd_p6, sd_bo, sd_s2, sh_ac, sh_o, moe_ef, 1u);
            } else {
              strata_launch_pdl(
                  k_moe_down_proj_nvfp4_m1_cp2_w8_r8<P6, 3>, dim3(g), dim3(256), 0, stream,
                  down.ptr, down.row_bytes, down_eb, slot_d, d_sel_ids, d_subset_k,
                  n_sub, down.rows, down.cols, act_f32, moe_down_tmp,
                  down.p6_exp_s2, down.p6_exp_base_off,
                  sd_p, sd_rb, sd_p6, sd_bo, sd_s2, sh_ac, sh_o, moe_ef, 1u);
            }
          } else if (is_512) {
            strata_launch_pdl(
                k_moe_down_proj_nvfp4_m1_cp2_w8<P6, 2>, dim3(g), dim3(256), 0, stream,
                down.ptr, down.row_bytes, down_eb, slot_d, d_sel_ids, d_subset_k,
                n_sub, down.rows, down.cols, act_f32, moe_down_tmp,
                down.p6_exp_s2, down.p6_exp_base_off,
                sd_p, sd_rb, sd_p6, sd_bo, sd_s2, sh_ac, sh_o, moe_ef);
          } else {
            strata_launch_pdl(
                k_moe_down_proj_nvfp4_m1_cp2_w8<P6, 3>, dim3(g), dim3(256), 0, stream,
                down.ptr, down.row_bytes, down_eb, slot_d, d_sel_ids, d_subset_k,
                n_sub, down.rows, down.cols, act_f32, moe_down_tmp,
                down.p6_exp_s2, down.p6_exp_base_off,
                sd_p, sd_rb, sd_p6, sd_bo, sd_s2, sh_ac, sh_o, moe_ef);
          }
        };
        if (is_p6) launch_m1_dn_w8(std::integral_constant<bool, true>{});
        else       launch_m1_dn_w8(std::integral_constant<bool, false>{});
      } else
#endif
      {
      auto launch_m1_dn = [&](auto p6_tag) {
        constexpr bool P6 = decltype(p6_tag)::value;
        if (sms >= 80) {
          const int g = strata_balanced_grid(tot_tiles, 3 * sms);
          k_moe_down_proj_nvfp4_m1_cp2<true, P6><<<g, 256, 0, stream>>>(
              down.ptr, down.row_bytes, down_eb, slot_d, d_sel_ids, d_subset_k,
              n_sub, down.rows, down.cols, act_f32, moe_down_tmp, strata_ws_rank_slot(),
              down.p6_exp_s2, down.p6_exp_base_off);
        } else {
          const int g = (tot_tiles < 2 * sms) ? tot_tiles : (2 * sms);
          k_moe_down_proj_nvfp4_m1_cp2<false, P6><<<g, 256, 0, stream>>>(
              down.ptr, down.row_bytes, down_eb, slot_d, d_sel_ids, d_subset_k,
              n_sub, down.rows, down.cols, act_f32, moe_down_tmp, strata_ws_rank_slot(),
              down.p6_exp_s2, down.p6_exp_base_off);
        }
      };
      if (is_p6) launch_m1_dn(std::integral_constant<bool, true>{});
      else       launch_m1_dn(std::integral_constant<bool, false>{});
      }
      return;
    }
    const int r_cta = (down.cols <= 768) ? 64 : 16;
    dim3 grid((down.rows + r_cta - 1) / r_cta, n_sub);
    k_moe_down_proj_nvfp4_m1<<<grid, 256, 0, stream>>>(
        down.ptr, down.row_bytes, down_eb, slot_d, d_sel_ids, d_subset_k,
        down.rows, down.cols, act_f32, moe_down_tmp);
    return;
  }
  if ((down.qtype == GGML_Q5_0 || down.qtype == GGML_IQ4_NL) && (down.cols & 31) == 0) {
    dim3 g4((down.rows + 31) / 32, n_sub);
    auto run_dn_m1 = [&](auto q8x2_tag) {
      constexpr bool UQ = decltype(q8x2_tag)::value;
      if (down.qtype == GGML_Q5_0) {
        k_moe_down_proj_q8_1_m1_w4<GGML_Q5_0, UQ><<<g4, 128, 0, stream>>>(
            down.ptr, down.row_bytes, down_eb, slot_d, d_sel_ids, d_subset_k,
            down.rows, down.cols, act_q, moe_down_tmp);
      } else {
        k_moe_down_proj_q8_1_m1_w4<GGML_IQ4_NL, UQ><<<g4, 128, 0, stream>>>(
            down.ptr, down.row_bytes, down_eb, slot_d, d_sel_ids, d_subset_k,
            down.rows, down.cols, act_q, moe_down_tmp);
      }
    };
    if (act_q.q_lo != nullptr) run_dn_m1(std::integral_constant<bool, true>{});
    else                       run_dn_m1(std::integral_constant<bool, false>{});
    return;
  }
  dim3 grid((down.rows + 7) / 8, n_sub);
  auto run = [&](auto tag) {
    constexpr int32_t QT = decltype(tag)::value;
    k_moe_down_proj_q8_1_m1<QT><<<grid, 128, 0, stream>>>(
        down.ptr, down.row_bytes, down_eb, slot_d, d_sel_ids, d_subset_k,
        down.rows, down.cols, act_q, moe_down_tmp);
  };
  switch (down.qtype) {
    case GGML_Q5_0:    run(std::integral_constant<int32_t, GGML_Q5_0>{}); break;
    case GGML_IQ4_NL:  run(std::integral_constant<int32_t, GGML_IQ4_NL>{}); break;
    case GGML_Q2_0:    run(std::integral_constant<int32_t, GGML_Q2_0>{}); break;
    case GGML_Q8_0:    run(std::integral_constant<int32_t, GGML_Q8_0>{}); break;
    case GGML_Q4_0:    run(std::integral_constant<int32_t, GGML_Q4_0>{}); break;
    case GGML_Q4_K:    run(std::integral_constant<int32_t, GGML_Q4_K>{}); break;
    case GGML_Q6_K:    run(std::integral_constant<int32_t, GGML_Q6_K>{}); break;
    case GGML_IQ3_S:   run(std::integral_constant<int32_t, GGML_IQ3_S>{}); break;
    default: break;
  }
}

// =============================================================================
// Wave V13.3+: Native Blackwell sm_121a m16n8k64 NVFP4 Tensor Core Prefill for GGML_Q3_32!
//   * Zero-error bitplane-to-E2M1 register unpack ({0.5, 2.0, 4.0, 6.0} = exact E2M1 codes {1, 4, 6, 7})!
//   * 25% less DRAM weight traffic than NVFP4 (96B vs 128B per K=256 tile -> 46.88 GiB MoE total)!
//   * Single-buffer SMEM (31.2 KiB Gate+Up -> 3 CTAs/SM!) + direct contiguous NVFP4 epilogue + slab2 BF16 atomicAdd!
// =============================================================================
#if (defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0))
// Exact 4x8 -> 8x4 bit-matrix transpose in 4 delta_swaps (3.4x fewer unpack ALU ops than spread8!)
__device__ __forceinline__ uint32_t q3_transpose_4x8(uint32_t v) {
  uint32_t t;
  t = ((v ^ (v >> 12)) & 0x0000F0F0u); v ^= t ^ (t << 12);
  t = ((v ^ (v >>  6)) & 0x00CC00CCu); v ^= t ^ (t <<  6);
  t = ((v ^ (v >>  3)) & 0x0A0A0A0Au); v ^= t ^ (t <<  3);
  t = ((v ^ (v >>  1)) & 0x22222222u); v ^= t ^ (t <<  1);
  return v;
}

__device__ __forceinline__ uint4 q3_blk32_to_e2m1_u4(uint32_t b0, uint32_t b1, uint32_t b2) {
  // Exact 4-plane E2M1 codes for zero-inclusive codebook {0.0, 1.0, 2.0, 4.0} -> E2M1 {0, 2, 4, 6}:
  // e0 = 0u (0 ops!), e1 = b0, e2 = b1, e3 = b2 (sign).
  const uint32_t e0 = 0u;
  const uint32_t e1 = b0;
  const uint32_t e2 = b1;
  const uint32_t e3 = b2;
  const uint32_t v0 = __byte_perm(__byte_perm(e0, e1, 0x0040u), __byte_perm(e2, e3, 0x0040u), 0x5410u);
  const uint32_t v1 = __byte_perm(__byte_perm(e0, e1, 0x0051u), __byte_perm(e2, e3, 0x0051u), 0x5410u);
  const uint32_t v2 = __byte_perm(__byte_perm(e0, e1, 0x0062u), __byte_perm(e2, e3, 0x0062u), 0x5410u);
  const uint32_t v3 = __byte_perm(__byte_perm(e0, e1, 0x0073u), __byte_perm(e2, e3, 0x0073u), 0x5410u);
  return make_uint4(q3_transpose_4x8(v0), q3_transpose_4x8(v1), q3_transpose_4x8(v2), q3_transpose_4x8(v3));
}

__device__ __forceinline__ uint4 q3_dup_scales_u2_to_u4(uint2 w) {
  return make_uint4(
      __byte_perm(w.x, 0u, 0x1100u),
      __byte_perm(w.x, 0u, 0x3322u),
      __byte_perm(w.y, 0u, 0x1100u),
      __byte_perm(w.y, 0u, 0x3322u));
}

// Wave V13.6 Q3_32 MoE Gate+Up+SwiGLU: Adaptive N_TOK_TILE<=128 + __ldcs Streaming Q3 Weights + Branchless SMEM s_silu (in dead s_bq!)
// 127 regs, 41.2 KB SMEM, 0/0 spills -> 2 CTAs/SM, pairs with 12 MiB L2 persistence on x_nv.q!
template <int OUT_MODE = 2>
__global__ __launch_bounds__(256, 2)
void k_moe_gate_up_swiglu_q3_nvfp4_mma(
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
    NVFP4Mat act_nv = NVFP4Mat{}, float direct_nv_s2 = 0.125f) {
  const int g = blockIdx.y;
  if (g >= *d_n_unique) return;
  const int r_cta = blockIdx.x * 64;
  if (r_cta >= inter) return;
  const int cnt = grp_cnt[g];
  if (min_cnt > 0 && cnt < min_cnt) return;

  __shared__ int32_t s_e[128];
  __shared__ int32_t s_tm[128];
  alignas(16) __shared__ union {
    struct {
      uint8_t g[64][128];   // 8,192 B (unpacked E2M1!)
      uint8_t u[64][128];   // 8,192 B (unpacked E2M1!)
    } aq;
    float out[64][65];      // 16,640 B (0-bank-conflict epilogue!)
  } smem;
  alignas(16) __shared__ uint8_t s_as_g[64][32];   // 2,048 B
  alignas(16) __shared__ uint8_t s_as_u[64][32];   // 2,048 B
  alignas(16) __shared__ union {
    struct {
      uint8_t q[128][128];  // 16,384 B
      uint8_t sc[128][16];  //  2,048 B
    } b;                    // 18,432 B
    FastOrBlSmemSplineBuf silu;  // 13,824 B (overlaid on dead s_bq during epilogue -> 0 extra SMEM!)
  } sb;
  __shared__ float s_gs2[64];
  __shared__ float s_us2[64];
  __shared__ float s_bs2[128];

  const int off = grp_off[g];
  const int eid = grp_eid[g];
  const uint8_t* g_exp = grp_gate_ptrs ? grp_gate_ptrs[g] : (gate_base + static_cast<size_t>(eid) * gate_exp_bytes);
  const uint8_t* u_exp = grp_up_ptrs   ? grp_up_ptrs[g]   : (up_base   + static_cast<size_t>(eid) * up_exp_bytes);

  const int tid    = threadIdx.x;
  const int sc_off = q3_32_scale_off(hidden);
  const int s2_off = q3_32_s2_off(hidden);
  if (tid < 64) {
    const int rg = min(r_cta + tid, inter - 1);
    s_gs2[tid] = __ldg(reinterpret_cast<const float*>(g_exp + static_cast<size_t>(rg) * gate_rb + s2_off));
  } else if (tid < 128) {
    const int idx = tid - 64;
    const int rg  = min(r_cta + idx, inter - 1);
    s_us2[idx] = __ldg(reinterpret_cast<const float*>(u_exp + static_cast<size_t>(rg) * up_rb + s2_off));
  }

  const int wid  = tid >> 5;   // 0..7
  const int lane = tid & 31;
  const int grp  = lane >> 2;  // 0..7
  const int t4   = lane & 3;   // 0..3
  const int wm   = wid >> 1;   // 0..3
  const int wn   = wid & 1;    // 0..1
  const int ra0  = wm * 16 + grp;
  const int ra8  = ra0 + 8;

  const int nb64      = hidden >> 6;
  const int q_stride  = hidden >> 1;
  const int sc_stride = hidden >> 4;
  const int l_row     = tid >> 3;          // 0..31
  const int l_col     = tid & 7;           // 0..7 (8 blocks of 32 = K_TILE=256!)
  const bool is_up_sc = (tid >= 128);
  const int sc_row    = (tid & 127) >> 1;  // 0..63
  const int sc_col    = tid & 1;           // 0..1 (each uint2 = 8 Q3 scales -> 16 NVFP4 scales!)
  const int sc_rg     = min(r_cta + sc_row, inter - 1);
  const uint8_t* sc_rp = (is_up_sc ? u_exp : g_exp) +
                         static_cast<size_t>(sc_rg) * (is_up_sc ? up_rb : gate_rb) + sc_off;
  const FastSmemSplineRegs silu_r = load_fast_smem_spline_regs(TBL_SILU);
  float ex = 0.0f, tl = 0.0f;

  auto emit_half = [&](int base_cur, int h_t0, int h_rem) {
    if constexpr (OUT_MODE == 2) {
      const int t = tid >> 2;
      const int blk4 = tid & 3;
      if (t < h_rem) {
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
        const size_t sidx = static_cast<size_t>(off + base_cur + h_t0 + t);
        const int gr_b16 = (r_cta >> 4) + blk4;
        reinterpret_cast<uint64_t*>(act_nv.q + sidx * (inter >> 1))[gr_b16] =
            static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
        act_nv.sc[sidx * (inter >> 4) + gr_b16] = sc8;
        if (r_cta == 0 && blk4 == 0) act_nv.s2[sidx] = direct_nv_s2;
      }
    } else {
      const int c_loc = tid & 63;
      const int gr = r_cta + c_loc;
      if (gr < inter) {
        if (act_f16 != nullptr) {
          for (int t = (tid >> 6); t < h_rem; t += 4) {
            act_f16[static_cast<size_t>(s_e[h_t0 + t]) * inter + gr] = __float2half_rn(fminf(fmaxf(smem.out[t][c_loc], -65000.0f), 65000.0f));
          }
        } else {
          for (int t = (tid >> 6); t < h_rem; t += 4) {
            act_f32[static_cast<size_t>(s_e[h_t0 + t]) * inter + gr] = smem.out[t][c_loc];
          }
        }
      }
    }
  };

  auto run_tile = [&](auto nt_half_tag, int base_cur, int rem) {
    constexpr int NT_HALF = decltype(nt_half_tag)::value;
    constexpr int N_TOK_TILE = NT_HALF * 16;
    float fg[NT_HALF * 4];
    float fu[NT_HALF * 4];
    #pragma unroll
    for (int i = 0; i < NT_HALF * 4; ++i) { fg[i] = 0.0f; fu[i] = 0.0f; }

    for (int k0 = 0; k0 < nb64; k0 += 4) {
      const int n_sub = (k0 + 4 <= nb64) ? 4 : (nb64 - k0);
      const bool col_ok = (l_col < (n_sub << 1));
      const bool sc_ok  = (l_col < n_sub);
      if ((k0 & 7) == 0) {
        const int n_sc_u4 = (min(8, nb64 - k0) + 3) >> 2;
        if (sc_col < n_sc_u4) {
          const int sc_sw = sc_col ^ ((sc_row >> 2) & 1);
          const uint2 raw_sc = __ldg(reinterpret_cast<const uint2*>(sc_rp + (k0 << 1)) + sc_col);
          const uint4 sv = q3_dup_scales_u2_to_u4(raw_sc);
          if (!is_up_sc) reinterpret_cast<uint4*>(s_as_g[sc_row])[sc_sw] = sv;
          else           reinterpret_cast<uint4*>(s_as_u[sc_row])[sc_sw] = sv;
        }
      }
      if (col_ok) {
        const int b32 = (k0 << 1) + l_col;
        const size_t q3_off = static_cast<size_t>(b32) * 12;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
          const int r_loc = (p << 5) + l_row;
          const int rg = min(r_cta + r_loc, inter - 1);
          const uint32_t* gbp = reinterpret_cast<const uint32_t*>(g_exp + static_cast<size_t>(rg) * gate_rb + q3_off);
          const uint32_t* ubp = reinterpret_cast<const uint32_t*>(u_exp + static_cast<size_t>(rg) * up_rb   + q3_off);
          // Cache-streaming loads (__ldcs) prevent 660 MiB cold Q3 weights from evicting L2-pinned x_nv.q!
          const uint32_t gb0 = __ldcs(gbp + 0), gb1 = __ldcs(gbp + 1), gb2 = __ldcs(gbp + 2);
          const uint32_t ub0 = __ldcs(ubp + 0), ub1 = __ldcs(ubp + 1), ub2 = __ldcs(ubp + 2);
          const int sw_off = (l_col ^ (r_loc & 7)) << 4;
          *reinterpret_cast<uint4*>(&smem.aq.g[r_loc][sw_off]) = q3_blk32_to_e2m1_u4(gb0, gb1, gb2);
          *reinterpret_cast<uint4*>(&smem.aq.u[r_loc][sw_off]) = q3_blk32_to_e2m1_u4(ub0, ub1, ub2);
        }
      }
      // [LANE-B] Zero-canonicalize (+0.0 / 0u) inactive/padded MoE rows (t_loc >= rem)
      if constexpr (N_TOK_TILE >= 64) {
        #pragma unroll
        for (int to = 0; to < N_TOK_TILE; to += 32) {
          const int t_loc = to + l_row;
          const bool valid_t = (t_loc < rem);
          const size_t tm = valid_t ? static_cast<size_t>(s_tm[t_loc]) : 0u;
          if (col_ok) {
            reinterpret_cast<uint4*>(sb.b.q[t_loc])[l_col ^ (t_loc & 7)] = valid_t
                ? __ldg(reinterpret_cast<const uint4*>(x_nv.q + tm * q_stride + (k0 << 5)) + l_col)
                : make_uint4(0u, 0u, 0u, 0u);
          }
          if (sc_ok) {
            reinterpret_cast<uint32_t*>(sb.b.sc[t_loc])[l_col ^ (t_loc & 3)] = valid_t
                ? __ldg(reinterpret_cast<const uint32_t*>(x_nv.sc + tm * sc_stride + (k0 << 2)) + l_col)
                : 0u;
          }
        }
      } else {
        if (l_row < N_TOK_TILE) {
          const bool valid_t = (l_row < rem);
          const size_t tm = valid_t ? static_cast<size_t>(s_tm[l_row]) : 0u;
          if (col_ok) {
            reinterpret_cast<uint4*>(sb.b.q[l_row])[l_col ^ (l_row & 7)] = valid_t
                ? __ldg(reinterpret_cast<const uint4*>(x_nv.q + tm * q_stride + (k0 << 5)) + l_col)
                : make_uint4(0u, 0u, 0u, 0u);
          }
          if (sc_ok) {
            reinterpret_cast<uint32_t*>(sb.b.sc[l_row])[l_col ^ (l_row & 3)] = valid_t
                ? __ldg(reinterpret_cast<const uint32_t*>(x_nv.sc + tm * sc_stride + (k0 << 2)) + l_col)
                : 0u;
          }
        }
      }
      __syncthreads();

      const int sc_a_base = (((k0 >> 2) & 1) ^ ((grp >> 2) & 1)) << 4;
      for (int s = 0; s < n_sub; ++s) {
        const int sw_c0 = (((s << 1)     ^ grp) << 4) + (t4 << 2);
        const int sw_c1 = ((((s << 1)|1) ^ grp) << 4) + (t4 << 2);
        const int sw_sb = (s ^ (grp & 3)) << 2;
        const int sw_sa = sc_a_base + (s << 2);
        // A-FIRST inner loop: holds only 10 A regs + 3 streaming B regs (instead of 24 B regs) -> 0 B spills!
        const uint32_t ga0 = *reinterpret_cast<const uint32_t*>(&smem.aq.g[ra0][sw_c0]);
        const uint32_t ga1 = *reinterpret_cast<const uint32_t*>(&smem.aq.g[ra8][sw_c0]);
        const uint32_t ga2 = *reinterpret_cast<const uint32_t*>(&smem.aq.g[ra0][sw_c1]);
        const uint32_t ga3 = *reinterpret_cast<const uint32_t*>(&smem.aq.g[ra8][sw_c1]);
        const uint32_t ua0 = *reinterpret_cast<const uint32_t*>(&smem.aq.u[ra0][sw_c0]);
        const uint32_t ua1 = *reinterpret_cast<const uint32_t*>(&smem.aq.u[ra8][sw_c0]);
        const uint32_t ua2 = *reinterpret_cast<const uint32_t*>(&smem.aq.u[ra0][sw_c1]);
        const uint32_t ua3 = *reinterpret_cast<const uint32_t*>(&smem.aq.u[ra8][sw_c1]);
        uint32_t gsfa = 0u, usfa = 0u;
        if (t4 == 0) {
          gsfa = *reinterpret_cast<const uint32_t*>(&s_as_g[ra0][sw_sa]);
          usfa = *reinterpret_cast<const uint32_t*>(&s_as_u[ra0][sw_sa]);
        } else if (t4 == 1) {
          gsfa = *reinterpret_cast<const uint32_t*>(&s_as_g[ra8][sw_sa]);
          usfa = *reinterpret_cast<const uint32_t*>(&s_as_u[ra8][sw_sa]);
        }
        #pragma unroll
        for (int t = 0; t < NT_HALF; ++t) {
          const int tok_b = wn * (NT_HALF * 8) + (t << 3) + grp;
          const uint32_t fb0  = *reinterpret_cast<const uint32_t*>(&sb.b.q[tok_b][sw_c0]);
          const uint32_t fb1  = *reinterpret_cast<const uint32_t*>(&sb.b.q[tok_b][sw_c1]);
          const uint32_t fsfb = (t4 == 0) ? *reinterpret_cast<const uint32_t*>(&sb.b.sc[tok_b][sw_sb]) : 0u;
          mma_m16n8k64_nvfp4(fg[4 * t + 0], fg[4 * t + 1], fg[4 * t + 2], fg[4 * t + 3],
                             ga0, ga1, ga2, ga3, fb0, fb1, gsfa, fsfb);
          mma_m16n8k64_nvfp4(fu[4 * t + 0], fu[4 * t + 1], fu[4 * t + 2], fu[4 * t + 3],
                             ua0, ua1, ua2, ua3, fb0, fb1, usfa, fsfb);
        }
      }
      if (k0 + 4 < nb64) __syncthreads();
    }

    __syncthreads();
    if (is_neutr) {
      load_fast_or_bl_smem_spline(silu_r, &sb.silu, tbl, tid, 256);
      __syncthreads();
    }

    const float gs2_0 = s_gs2[ra0], gs2_8 = s_gs2[ra8];
    const float us2_0 = s_us2[ra0], us2_8 = s_us2[ra8];
    const bool v0 = (r_cta + ra0 < inter);
    const bool v8 = (r_cta + ra8 < inter);
    if constexpr (NT_HALF <= 4) {
      #pragma unroll
      for (int t = 0; t < NT_HALF; ++t) {
        const int tok0 = wn * (NT_HALF * 8) + (t << 3) + (t4 << 1);
        const int tok1 = tok0 + 1;
        const float xs0 = s_bs2[tok0];
        const float xs1 = s_bs2[tok1];
        const bool ok00 = (v0 && tok0 < rem), ok01 = (v0 && tok1 < rem);
        const bool ok80 = (v8 && tok0 < rem), ok81 = (v8 && tok1 < rem);
        float sv[4] = {
          ok00 ? (fg[4 * t + 0] * (gs2_0 * xs0)) : 0.0f,
          ok01 ? (fg[4 * t + 1] * (gs2_0 * xs1)) : 0.0f,
          ok80 ? (fg[4 * t + 2] * (gs2_8 * xs0)) : 0.0f,
          ok81 ? (fg[4 * t + 3] * (gs2_8 * xs1)) : 0.0f
        };
        eval4_silu_bl_smem(is_neutr, sv, silu_r, &sb.silu, tbl, &ex, &tl);
        if (ok00) smem.out[tok0][ra0] = sv[0] * (fu[4 * t + 0] * (us2_0 * xs0));
        if (ok01) smem.out[tok1][ra0] = sv[1] * (fu[4 * t + 1] * (us2_0 * xs1));
        if (ok80) smem.out[tok0][ra8] = sv[2] * (fu[4 * t + 2] * (us2_8 * xs0));
        if (ok81) smem.out[tok1][ra8] = sv[3] * (fu[4 * t + 3] * (us2_8 * xs1));
      }
      __syncthreads();
      emit_half(base_cur, 0, rem);
    } else {
      constexpr int HALF_TOK = NT_HALF * 8;
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int h_t0 = h * HALF_TOK;
        const int h_rem = min(HALF_TOK, max(0, rem - h_t0));
        if (wn == h) {
          #pragma unroll
          for (int t = 0; t < NT_HALF; ++t) {
            const int tl0 = (t << 3) + (t4 << 1);
            const int tl1 = tl0 + 1;
            const float xs0 = s_bs2[h_t0 + tl0];
            const float xs1 = s_bs2[h_t0 + tl1];
            const bool ok00 = (v0 && tl0 < h_rem), ok01 = (v0 && tl1 < h_rem);
            const bool ok80 = (v8 && tl0 < h_rem), ok81 = (v8 && tl1 < h_rem);
            float sv[4] = {
              ok00 ? (fg[4 * t + 0] * (gs2_0 * xs0)) : 0.0f,
              ok01 ? (fg[4 * t + 1] * (gs2_0 * xs1)) : 0.0f,
              ok80 ? (fg[4 * t + 2] * (gs2_8 * xs0)) : 0.0f,
              ok81 ? (fg[4 * t + 3] * (gs2_8 * xs1)) : 0.0f
            };
            eval4_silu_bl_smem(is_neutr, sv, silu_r, &sb.silu, tbl, &ex, &tl);
            if (ok00) smem.out[tl0][ra0] = sv[0] * (fu[4 * t + 0] * (us2_0 * xs0));
            if (ok01) smem.out[tl1][ra0] = sv[1] * (fu[4 * t + 1] * (us2_0 * xs1));
            if (ok80) smem.out[tl0][ra8] = sv[2] * (fu[4 * t + 2] * (us2_8 * xs0));
            if (ok81) smem.out[tl1][ra8] = sv[3] * (fu[4 * t + 3] * (us2_8 * xs1));
          }
        }
        __syncthreads();
        if (h_rem > 0) emit_half(base_cur, h_t0, h_rem);
        if (h == 0) __syncthreads();
      }
    }
  };

  for (int base = 0; base < cnt; base += 128) {
    const int rem = min(128, cnt - base);
    if (tid < 128) {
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
    else if (rem <= 64) run_tile(std::integral_constant<int, 4>{}, base, rem);
    else if (rem <= 96) run_tile(std::integral_constant<int, 6>{}, base, rem);
    else                run_tile(std::integral_constant<int, 8>{}, base, rem);
    if (base + 128 < cnt) __syncthreads();
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_MOE_MLP);
}

// Wave V13.6c Q3_32 MoE Down Proj Multi-Slab (n_slab=5 -> 640r/CTA = 2.5x fewer act_nv reads + 10 MiB L2-hot atomicAdd!):
// Adaptive N_TOK_TILE in {16,32,64,96,128} + A-FIRST + Union 32 KB BF16 Epilogue (0/0 spills, 40.4 KB SMEM -> 2 CTAs/SM!)
template <bool SWAP_GRID = false, bool BF16_ACC = false>
__global__ __launch_bounds__(256, 2)
void k_moe_down_proj_q3_nvfp4_mma_slab2(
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
    __nv_bfloat16* __restrict__ moe_out_bf16 = nullptr, int32_t n_slab = 2) {
  const int g = SWAP_GRID ? blockIdx.x : blockIdx.y;
  if (g >= *d_n_unique) return;
  const int r_cta0 = (SWAP_GRID ? blockIdx.y : blockIdx.x) * (n_slab * 128);
  if (r_cta0 >= hidden) return;
  const int cnt = grp_cnt[g];

  __shared__ int32_t s_em[128];
  __shared__ int32_t s_tok[128];
  alignas(16) __shared__ union {
    struct {
      uint8_t aq[128][128];     // 16,384 B (unpacked E2M1!)
      uint8_t bq[128][128];     // 16,384 B
      uint8_t bs[128][16];      //  2,048 B
    } m;                        // 34,816 B
    __nv_bfloat16 out_bf[128][128];  // 32,768 B (1-pass 128-tok BF16 epilogue!)
    float         out_f32[64][128];  // 32,768 B (FP32 fallback epilogue!)
  } smem;
  alignas(16) __shared__ uint8_t s_as[128][32];
  __shared__ float s_ds2[128];
  __shared__ float s_bs2[128];

  const int off = grp_off[g];
  const int eid = grp_eid[g];
  const uint8_t* d_exp = grp_down_ptrs ? grp_down_ptrs[g] : (down_base + static_cast<size_t>(eid) * down_exp_bytes);

  const int tid    = threadIdx.x;
  const int sc_off = q3_32_scale_off(inter);
  const int s2_off = q3_32_s2_off(inter);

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

  auto run_slab_tile = [&](auto nt_half_tag, int base, int rem) {
    constexpr int NT_HALF = decltype(nt_half_tag)::value;
    constexpr int N_TOK_TILE = NT_HALF * 16;
    #pragma unroll 1
    for (int sl = 0; sl < n_slab; ++sl) {
      const int r_cta = r_cta0 + sl * 128;
      if (r_cta >= hidden) break;
      if (tid < 128) {
        const int rg = min(r_cta + tid, hidden - 1);
        s_ds2[tid] = __ldg(reinterpret_cast<const float*>(d_exp + static_cast<size_t>(rg) * down_rb + s2_off));
      }
      const uint8_t* d_sc_rp = d_exp + static_cast<size_t>(min(r_cta + sc_row, hidden - 1)) * down_rb + sc_off;

      float fd[2][NT_HALF * 4];
      #pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int i = 0; i < NT_HALF * 4; ++i) fd[mi][i] = 0.0f;
      }

      for (int k0 = 0; k0 < nb64; k0 += 4) {
        const int n_sub = (k0 + 4 <= nb64) ? 4 : (nb64 - k0);
        const bool col_ok = (l_col < (n_sub << 1));
        const bool sc_ok  = (l_col < n_sub);
        if ((k0 & 7) == 0) {
          const int n_sc_u4 = (min(8, nb64 - k0) + 3) >> 2;
          if (sc_col < n_sc_u4) {
            const uint2 raw_sc = __ldg(reinterpret_cast<const uint2*>(d_sc_rp + (k0 << 1)) + sc_col);
            reinterpret_cast<uint4*>(s_as[sc_row])[sc_col ^ ((sc_row >> 2) & 1)] = q3_dup_scales_u2_to_u4(raw_sc);
          }
        }
        if (col_ok) {
          const int b32 = (k0 << 1) + l_col;
          const size_t q3_off = static_cast<size_t>(b32) * 12;
          #pragma unroll
          for (int p = 0; p < 4; ++p) {
            const int r_loc = (p << 5) + l_row;
            const uint32_t* dbp = reinterpret_cast<const uint32_t*>(
                d_exp + static_cast<size_t>(min(r_cta + r_loc, hidden - 1)) * down_rb + q3_off);
            const uint32_t db0 = __ldg(dbp + 0), db1 = __ldg(dbp + 1), db2 = __ldg(dbp + 2);
            *reinterpret_cast<uint4*>(&smem.m.aq[r_loc][(l_col ^ (r_loc & 7)) << 4]) = q3_blk32_to_e2m1_u4(db0, db1, db2);
          }
        }
        // [LANE-B] Zero-canonicalize (+0.0 / 0u) inactive/padded MoE rows (t_loc >= rem)
        if constexpr (N_TOK_TILE >= 64) {
          #pragma unroll
          for (int to = 0; to < N_TOK_TILE; to += 32) {
            const int t_loc = to + l_row;
            const bool valid_t = (t_loc < rem);
            const size_t sidx = valid_t ? static_cast<size_t>(off + base + t_loc) : 0u;
            if (col_ok) {
              reinterpret_cast<uint4*>(smem.m.bq[t_loc])[l_col ^ (t_loc & 7)] = valid_t
                  ? __ldg(reinterpret_cast<const uint4*>(act_nv.q + sidx * q_stride + (k0 << 5)) + l_col)
                  : make_uint4(0u, 0u, 0u, 0u);
            }
            if (sc_ok) {
              reinterpret_cast<uint32_t*>(smem.m.bs[t_loc])[l_col ^ (t_loc & 3)] = valid_t
                  ? __ldg(reinterpret_cast<const uint32_t*>(act_nv.sc + sidx * sc_stride + (k0 << 2)) + l_col)
                  : 0u;
            }
          }
        } else {
          if (l_row < N_TOK_TILE) {
            const bool valid_t = (l_row < rem);
            const size_t sidx = valid_t ? static_cast<size_t>(off + base + l_row) : 0u;
            if (col_ok) {
              reinterpret_cast<uint4*>(smem.m.bq[l_row])[l_col ^ (l_row & 7)] = valid_t
                  ? __ldg(reinterpret_cast<const uint4*>(act_nv.q + sidx * q_stride + (k0 << 5)) + l_col)
                  : make_uint4(0u, 0u, 0u, 0u);
            }
            if (sc_ok) {
              reinterpret_cast<uint32_t*>(smem.m.bs[l_row])[l_col ^ (l_row & 3)] = valid_t
                  ? __ldg(reinterpret_cast<const uint32_t*>(act_nv.sc + sidx * sc_stride + (k0 << 2)) + l_col)
                  : 0u;
            }
          }
        }
        __syncthreads();

        const int sc_a_base = (((k0 >> 2) & 1) ^ ((grp >> 2) & 1)) << 4;
        for (int s = 0; s < n_sub; ++s) {
          const int sw_c0 = (((s << 1)     ^ grp) << 4) + (t4 << 2);
          const int sw_c1 = ((((s << 1)|1) ^ grp) << 4) + (t4 << 2);
          const int sw_sb = (s ^ (grp & 3)) << 2;
          const int sw_sa = sc_a_base + (s << 2);
          // A-FIRST inner loop: 10 A regs + 3 streaming B regs -> 0 B spills across all 4 variants!
          uint32_t a0[2], a1[2], a2[2], a3[2], sfa[2];
          #pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            const int ra0 = wm * 32 + mi * 16 + grp;
            const int ra8 = ra0 + 8;
            a0[mi] = *reinterpret_cast<const uint32_t*>(&smem.m.aq[ra0][sw_c0]);
            a1[mi] = *reinterpret_cast<const uint32_t*>(&smem.m.aq[ra8][sw_c0]);
            a2[mi] = *reinterpret_cast<const uint32_t*>(&smem.m.aq[ra0][sw_c1]);
            a3[mi] = *reinterpret_cast<const uint32_t*>(&smem.m.aq[ra8][sw_c1]);
            sfa[mi] = 0u;
            if (t4 == 0)      sfa[mi] = *reinterpret_cast<const uint32_t*>(&s_as[ra0][sw_sa]);
            else if (t4 == 1) sfa[mi] = *reinterpret_cast<const uint32_t*>(&s_as[ra8][sw_sa]);
          }
          #pragma unroll
          for (int t = 0; t < NT_HALF; ++t) {
            const int tok_b = wn * (NT_HALF * 8) + (t << 3) + grp;
            const uint32_t fb0  = *reinterpret_cast<const uint32_t*>(&smem.m.bq[tok_b][sw_c0]);
            const uint32_t fb1  = *reinterpret_cast<const uint32_t*>(&smem.m.bq[tok_b][sw_c1]);
            const uint32_t fsfb = (t4 == 0) ? *reinterpret_cast<const uint32_t*>(&smem.m.bs[tok_b][sw_sb]) : 0u;
            mma_m16n8k64_nvfp4(fd[0][4 * t + 0], fd[0][4 * t + 1], fd[0][4 * t + 2], fd[0][4 * t + 3],
                               a0[0], a1[0], a2[0], a3[0], fb0, fb1, sfa[0], fsfb);
            mma_m16n8k64_nvfp4(fd[1][4 * t + 0], fd[1][4 * t + 1], fd[1][4 * t + 2], fd[1][4 * t + 3],
                               a0[1], a1[1], a2[1], a3[1], fb0, fb1, sfa[1], fsfb);
          }
        }
        if (k0 + 4 < nb64) __syncthreads();
      }

      __syncthreads();
      const float* ds2_sl = s_ds2;
      if constexpr (BF16_ACC) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          const int ra0 = wm * 32 + mi * 16 + grp;
          const int ra8 = ra0 + 8;
          const float ds2_0 = ds2_sl[ra0], ds2_8 = ds2_sl[ra8];
          #pragma unroll
          for (int t = 0; t < NT_HALF; ++t) {
            const int tok0 = wn * (NT_HALF * 8) + (t << 3) + (t4 << 1);
            const int tok1 = tok0 + 1;
            const float xs0 = s_bs2[tok0];
            const float xs1 = s_bs2[tok1];
            smem.out_bf[tok0][ra0] = __float2bfloat16_rn(fd[mi][4 * t + 0] * (ds2_0 * xs0));
            smem.out_bf[tok1][ra0] = __float2bfloat16_rn(fd[mi][4 * t + 1] * (ds2_0 * xs1));
            smem.out_bf[tok0][ra8] = __float2bfloat16_rn(fd[mi][4 * t + 2] * (ds2_8 * xs0));
            smem.out_bf[tok1][ra8] = __float2bfloat16_rn(fd[mi][4 * t + 3] * (ds2_8 * xs1));
          }
        }
        __syncthreads();
        const int c2 = tid & 63;
        const int gr2 = r_cta + (c2 << 1);
        if (gr2 + 1 < hidden) {
          for (int t = (tid >> 6); t < rem; t += 4) {
            const __nv_bfloat162 v2 = *reinterpret_cast<const __nv_bfloat162*>(&smem.out_bf[t][c2 << 1]);
            atomicAdd(reinterpret_cast<__nv_bfloat162*>(&moe_out_bf16[static_cast<size_t>(s_tok[t]) * hidden + gr2]), v2);
          }
        }
        __syncthreads();
#endif
      } else {
        auto emit_f32_half = [&](int h_t0, int h_rem) {
          const int c_loc = tid & 127;
          const int gr = r_cta + c_loc;
          if (gr < hidden) {
            if (moe_out_acc != nullptr) {
              for (int t = (tid >> 7); t < h_rem; t += 2) {
                atomicAdd(&moe_out_acc[static_cast<size_t>(s_tok[h_t0 + t]) * hidden + gr], smem.out_f32[t][c_loc]);
              }
            } else {
              for (int t = (tid >> 7); t < h_rem; t += 2) {
                moe_down_tmp[static_cast<size_t>(s_em[h_t0 + t]) * hidden + gr] = smem.out_f32[t][c_loc];
              }
            }
          }
        };
        if constexpr (NT_HALF <= 4) {
          #pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            const int ra0 = wm * 32 + mi * 16 + grp;
            const int ra8 = ra0 + 8;
            const float ds2_0 = ds2_sl[ra0], ds2_8 = ds2_sl[ra8];
            #pragma unroll
            for (int t = 0; t < NT_HALF; ++t) {
              const int tok0 = wn * (NT_HALF * 8) + (t << 3) + (t4 << 1);
              const int tok1 = tok0 + 1;
              const float xs0 = s_bs2[tok0];
              const float xs1 = s_bs2[tok1];
              smem.out_f32[tok0][ra0] = fd[mi][4 * t + 0] * (ds2_0 * xs0);
              smem.out_f32[tok1][ra0] = fd[mi][4 * t + 1] * (ds2_0 * xs1);
              smem.out_f32[tok0][ra8] = fd[mi][4 * t + 2] * (ds2_8 * xs0);
              smem.out_f32[tok1][ra8] = fd[mi][4 * t + 3] * (ds2_8 * xs1);
            }
          }
          __syncthreads();
          emit_f32_half(0, rem);
          __syncthreads();
        } else {
          constexpr int HALF_TOK = NT_HALF * 8;
          #pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int h_t0 = h * HALF_TOK;
            const int h_rem = min(HALF_TOK, max(0, rem - h_t0));
            if (wn == h) {
              #pragma unroll
              for (int mi = 0; mi < 2; ++mi) {
                const int ra0 = wm * 32 + mi * 16 + grp;
                const int ra8 = ra0 + 8;
                const float ds2_0 = ds2_sl[ra0], ds2_8 = ds2_sl[ra8];
                #pragma unroll
                for (int t = 0; t < NT_HALF; ++t) {
                  const int tl0 = (t << 3) + (t4 << 1);
                  const int tl1 = tl0 + 1;
                  const float xs0 = s_bs2[h_t0 + tl0];
                  const float xs1 = s_bs2[h_t0 + tl1];
                  smem.out_f32[tl0][ra0] = fd[mi][4 * t + 0] * (ds2_0 * xs0);
                  smem.out_f32[tl1][ra0] = fd[mi][4 * t + 1] * (ds2_0 * xs1);
                  smem.out_f32[tl0][ra8] = fd[mi][4 * t + 2] * (ds2_8 * xs0);
                  smem.out_f32[tl1][ra8] = fd[mi][4 * t + 3] * (ds2_8 * xs1);
                }
              }
            }
            __syncthreads();
            if (h_rem > 0) emit_f32_half(h_t0, h_rem);
            __syncthreads();
          }
        }
      }
    }
  };

  for (int base = 0; base < cnt; base += 128) {
    const int rem = min(128, cnt - base);
    if (tid < 128) {
      const int sidx = off + base + ((tid < rem) ? tid : 0);
      const int em = sorted_entry[sidx];
      s_em[tid] = em;
      s_tok[tid] = (K_exp > 0) ? (em / K_exp) : 0;
      const float bw = (sel_weights != nullptr) ? __ldg(sel_weights + em) : 1.0f;
      s_bs2[tid] = __ldg(act_nv.s2 + sidx) * bw;
    }
    __syncthreads();
    if (rem <= 16)      run_slab_tile(std::integral_constant<int, 1>{}, base, rem);
    else if (rem <= 32) run_slab_tile(std::integral_constant<int, 2>{}, base, rem);
    else if (rem <= 64) run_slab_tile(std::integral_constant<int, 4>{}, base, rem);
    else if (rem <= 96) run_slab_tile(std::integral_constant<int, 6>{}, base, rem);
    else                run_slab_tile(std::integral_constant<int, 8>{}, base, rem);
  }
}
#endif  // STRATA_HAS_BLACKWELL_FP4


}  // namespace strata
#endif  // STRATA_GPU
