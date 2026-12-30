// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/common/ggml_quant_kernels.cuh.
#pragma once

#ifdef STRATA_GPU
namespace strata {

// =============================================================================
// Native Blackwell (sm_121a) NVFP4 (W4A32 Decode GEMV + Hardware W4A4 m16n8k64 MMA Prefill)
// =============================================================================

// Online dynamic FP32 [M, cols] -> NVFP4Mat (1 CTA = 256 thr per row, 100% converged warps!)
__global__ __launch_bounds__(256)
void k_quant_nvfp4_mat(const float* __restrict__ src, NVFP4Mat dst, int32_t cols, int32_t M) {
  const int m = blockIdx.x;
  if (m >= M) return;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const float* row = src + static_cast<size_t>(m) * cols;

  // Pass 1: per-row amax -> s2 = amax / (6.0 * 448.0)
  float amax = 0.0f;
  for (int i = tid; i < cols; i += 256) {
    amax = fmaxf(amax, fabsf(__ldg(row + i)));
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
  }
  __shared__ float s_wmax[8];
  if (lane == 0) s_wmax[wid] = amax;
  __syncthreads();
  __shared__ float s_inv_s2;
  if (wid == 0) {
    float v = (lane < 8) ? s_wmax[lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    if (lane == 0) {
      const float s2 = (v > 0.0f) ? (v * (1.0f / (6.0f * 448.0f))) : 0.0f;
      dst.s2[m] = s2;
      s_inv_s2 = (v > 0.0f) ? ((6.0f * 448.0f) / v) : 0.0f;
    }
  }
  __syncthreads();
  const float inv_s2 = s_inv_s2;

  // Pass 2: 16 half-warps quantize 16-elem NVFP4 blocks (unconditional warp shuffles!)
  const int nb16 = cols >> 4;
  const int hw = tid >> 4;   // 0..15
  const int l16 = tid & 15;  // 0..15
  uint8_t* dst_q = dst.q + static_cast<size_t>(m) * (cols >> 1);
  uint8_t* dst_sc = dst.sc + static_cast<size_t>(m) * nb16;
  for (int b0 = 0; b0 < nb16; b0 += 16) {
    const int b16 = b0 + hw;
    const bool ok = (b16 < nb16);
    const float v = ok ? __ldg(row + (b16 << 4) + l16) : 0.0f;
    float bmax = fabsf(v);
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, off));
    }
    const uint8_t sc8 = ok ? float_to_fp8_e4m3_dev(bmax * (1.0f / 6.0f) * inv_s2) : 0u;
    const float sc_q = fp8_e4m3_to_fp32(sc8);
    const float inv_blk = (sc_q > 0.0f) ? (inv_s2 / sc_q) : 0.0f;
    const float vs = v * inv_blk;
    const float vs_hi = __shfl_down_sync(0xFFFFFFFFu, vs, 1);
    if (ok) {
      if ((l16 & 1) == 0) {
        dst_q[(b16 << 3) + (l16 >> 1)] = float2_to_fp4x2_dev(vs, vs_hi);
      }
      if (l16 == 0) {
        dst_sc[b16] = sc8;
      }
    }
  }
}

// Indexed variant for MoE intermediate activations
__global__ __launch_bounds__(256)
void k_quant_nvfp4_entries(
    const float* __restrict__ src, NVFP4Mat dst,
    const int32_t* __restrict__ sorted_entry, int32_t cols, int32_t n_entries) {
  const int idx = blockIdx.x;
  if (idx >= n_entries) return;
  const int m = sorted_entry ? sorted_entry[idx] : idx;
  if (m < 0) return;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const float* row = src + static_cast<size_t>(m) * cols;

  float amax = 0.0f;
  for (int i = tid; i < cols; i += 256) {
    amax = fmaxf(amax, fabsf(__ldg(row + i)));
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
  }
  __shared__ float s_wmax[8];
  if (lane == 0) s_wmax[wid] = amax;
  __syncthreads();
  __shared__ float s_inv_s2;
  if (wid == 0) {
    float v = (lane < 8) ? s_wmax[lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    if (lane == 0) {
      const float s2 = (v > 0.0f) ? (v * (1.0f / (6.0f * 448.0f))) : 0.0f;
      dst.s2[m] = s2;
      s_inv_s2 = (v > 0.0f) ? ((6.0f * 448.0f) / v) : 0.0f;
    }
  }
  __syncthreads();
  const float inv_s2 = s_inv_s2;

  const int nb16 = cols >> 4;
  const int hw = tid >> 4;
  const int l16 = tid & 15;
  uint8_t* dst_q = dst.q + static_cast<size_t>(m) * (cols >> 1);
  uint8_t* dst_sc = dst.sc + static_cast<size_t>(m) * nb16;
  for (int b0 = 0; b0 < nb16; b0 += 16) {
    const int b16 = b0 + hw;
    const bool ok = (b16 < nb16);
    const float v = ok ? __ldg(row + (b16 << 4) + l16) : 0.0f;
    float bmax = fabsf(v);
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, off));
    }
    const uint8_t sc8 = ok ? float_to_fp8_e4m3_dev(bmax * (1.0f / 6.0f) * inv_s2) : 0u;
    const float sc_q = fp8_e4m3_to_fp32(sc8);
    const float inv_blk = (sc_q > 0.0f) ? (inv_s2 / sc_q) : 0.0f;
    const float vs = v * inv_blk;
    const float vs_hi = __shfl_down_sync(0xFFFFFFFFu, vs, 1);
    if (ok) {
      if ((l16 & 1) == 0) {
        dst_q[(b16 << 3) + (l16 >> 1)] = float2_to_fp4x2_dev(vs, vs_hi);
      }
      if (l16 == 0) {
        dst_sc[b16] = sc8;
      }
    }
  }
}

// V12.3 FP16-input variant for MoE intermediate activations (halves act DRAM traffic -> -22 ms!)
__global__ __launch_bounds__(256)
void k_quant_nvfp4_entries_f16(
    const __half* __restrict__ src, NVFP4Mat dst,
    const int32_t* __restrict__ sorted_entry, int32_t cols, int32_t n_entries) {
  const int idx = blockIdx.x;
  if (idx >= n_entries) return;
  const int m = sorted_entry ? sorted_entry[idx] : idx;
  if (m < 0) return;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const __half* row = src + static_cast<size_t>(m) * cols;

  float amax = 0.0f;
  for (int i = tid; i < cols; i += 256) {
    amax = fmaxf(amax, fabsf(__half2float(__ldg(row + i))));
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
  __shared__ float s_wmax[8];
  if (lane == 0) s_wmax[wid] = amax;
  __syncthreads();
  __shared__ float s_inv_s2;
  if (wid == 0) {
    float v = (lane < 8) ? s_wmax[lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    if (lane == 0) {
      const float s2 = (v > 0.0f) ? (v * (1.0f / (6.0f * 448.0f))) : 0.0f;
      dst.s2[m] = s2;
      s_inv_s2 = (v > 0.0f) ? ((6.0f * 448.0f) / v) : 0.0f;
    }
  }
  __syncthreads();
  const float inv_s2 = s_inv_s2;

  const int nb16 = cols >> 4;
  const int hw = tid >> 4;
  const int l16 = tid & 15;
  uint8_t* dst_q = dst.q + static_cast<size_t>(m) * (cols >> 1);
  uint8_t* dst_sc = dst.sc + static_cast<size_t>(m) * nb16;
  for (int b0 = 0; b0 < nb16; b0 += 16) {
    const int b16 = b0 + hw;
    const bool ok = (b16 < nb16);
    const float v = ok ? __half2float(__ldg(row + (b16 << 4) + l16)) : 0.0f;
    float bmax = fabsf(v);
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, off));
    const uint8_t sc8 = ok ? float_to_fp8_e4m3_dev(bmax * (1.0f / 6.0f) * inv_s2) : 0u;
    const float sc_q = fp8_e4m3_to_fp32(sc8);
    const float inv_blk = (sc_q > 0.0f) ? (inv_s2 / sc_q) : 0.0f;
    const float vs = v * inv_blk;
    const float vs_hi = __shfl_down_sync(0xFFFFFFFFu, vs, 1);
    if (ok) {
      if ((l16 & 1) == 0) dst_q[(b16 << 3) + (l16 >> 1)] = float2_to_fp4x2_dev(vs, vs_hi);
      if (l16 == 0) dst_sc[b16] = sc8;
    }
  }
}


// V12.4/V13.5 Warp-Per-Row Zero-Barrier Vectorized FP16 -> NVFP4 Quantizer (8 warps/CTA, uint4 loads/stores; 1-pass when direct_nv_s2 > 0 or d_direct_s2 != nullptr!)
__global__ __launch_bounds__(256)
void k_quant_nvfp4_entries_f16_v3(
    const __half* __restrict__ src, NVFP4Mat dst,
    const int32_t* __restrict__ sorted_entry, int32_t cols, int32_t n_entries,
    float direct_nv_s2 = 0.0f, const float* __restrict__ d_direct_s2 = nullptr) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int idx = blockIdx.x * 8 + wid;
  if (idx >= n_entries) return;
  const int m = sorted_entry ? sorted_entry[idx] : idx;
  if (m < 0) return;
  const uint4* row8 = reinterpret_cast<const uint4*>(src + static_cast<size_t>(m) * cols);

  const float eff_direct_s2 = (d_direct_s2 != nullptr) ? __ldg(d_direct_s2) : direct_nv_s2;
  float inv_s2 = 0.0f;
  if (eff_direct_s2 > 0.0f) {
    if (lane == 0) dst.s2[m] = eff_direct_s2;
    inv_s2 = 1.0f / eff_direct_s2;
  } else {
    const int n8 = cols >> 3;
    float amax = 0.0f;
    for (int i = lane; i < n8; i += 32) {
      const uint4 u = __ldg(row8 + i);
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
      const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&u.z));
      const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&u.w));
      amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
      amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    if (lane == 0) dst.s2[m] = (amax > 0.0f) ? (amax * (1.0f / (6.0f * 448.0f))) : 0.0f;
    inv_s2 = (amax > 0.0f) ? ((6.0f * 448.0f) / amax) : 0.0f;
  }

  const int nb16 = cols >> 4;
  uint64_t* dst_q8 = reinterpret_cast<uint64_t*>(dst.q + static_cast<size_t>(m) * (cols >> 1));
  uint8_t* dst_sc = dst.sc + static_cast<size_t>(m) * nb16;
  for (int b16 = lane; b16 < nb16; b16 += 32) {
    const uint4 u0 = __ldg(row8 + (b16 << 1));
    const uint4 u1 = __ldg(row8 + (b16 << 1) + 1);
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u0.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u0.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&u0.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&u0.w));
    const float2 f4 = __half22float2(*reinterpret_cast<const __half2*>(&u1.x));
    const float2 f5 = __half22float2(*reinterpret_cast<const __half2*>(&u1.y));
    const float2 f6 = __half22float2(*reinterpret_cast<const __half2*>(&u1.z));
    const float2 f7 = __half22float2(*reinterpret_cast<const __half2*>(&u1.w));
    float bmax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
    bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
    bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(f4.x), fabsf(f4.y)), fmaxf(fabsf(f5.x), fabsf(f5.y))));
    bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(f6.x), fabsf(f6.y)), fmaxf(fabsf(f7.x), fabsf(f7.y))));
    const uint8_t sc8 = float_to_fp8_e4m3_dev(bmax * (1.0f / 6.0f) * inv_s2);
    const float sc_q = fp8_e4m3_to_fp32(sc8);
    const float ib = (sc_q > 0.0f) ? (inv_s2 / sc_q) : 0.0f;
    const uint32_t lo =
        static_cast<uint32_t>(float2_to_fp4x2_dev(f0.x * ib, f0.y * ib)) |
        (static_cast<uint32_t>(float2_to_fp4x2_dev(f1.x * ib, f1.y * ib)) << 8) |
        (static_cast<uint32_t>(float2_to_fp4x2_dev(f2.x * ib, f2.y * ib)) << 16) |
        (static_cast<uint32_t>(float2_to_fp4x2_dev(f3.x * ib, f3.y * ib)) << 24);
    const uint32_t hi =
        static_cast<uint32_t>(float2_to_fp4x2_dev(f4.x * ib, f4.y * ib)) |
        (static_cast<uint32_t>(float2_to_fp4x2_dev(f5.x * ib, f5.y * ib)) << 8) |
        (static_cast<uint32_t>(float2_to_fp4x2_dev(f6.x * ib, f6.y * ib)) << 16) |
        (static_cast<uint32_t>(float2_to_fp4x2_dev(f7.x * ib, f7.y * ib)) << 24);
    dst_q8[b16] = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
    dst_sc[b16] = sc8;
  }
}

// V12.5 SMEM-Spline 4-Tok/CTA Zero-Bank-Conflict Vectorized FP16 HC Gate Collapse + NVFP4 + Optional Fused Shexp Gate!
// 24.8 KB SMEM (13.8 KB TBL_SIGMOID + 10.9 KB s_mix[160][17]) -> 4 CTAs/SM, 0 global spline loads, 1-pass uint64_t stores!
template <int MIXED_MODE>
__global__ __launch_bounds__(256)
void k_hc_gate_collapse_f16_nvfp4(
    const __half* __restrict__ xn_h,
    const __half* __restrict__ gate_h,
    float* __restrict__ mixed,
    NVFP4Mat nv_out,
    int32_t hidden, int32_t hc, int32_t mc,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    __nv_bfloat16* __restrict__ mixed_bf16,
    const float* __restrict__ shexp_gate_w,
    float* __restrict__ shexp_gate_out) {
  const int m_base = blockIdx.x * 4;
  if (m_base >= mc) return;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int h4 = hidden >> 2;
  const int nb16 = hidden >> 4;

  __shared__ FastSmemSplineBuf s_sig;
  __shared__ float s_mix[160][17];
  __shared__ float s_wmax[8];
  __shared__ float s_sg_part[8];
  __shared__ float s_inv_s2;

  const FastSmemSplineRegs sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);
  if (is_neutr) {
    load_fast_smem_spline(sig_r, &s_sig, tbl, tid, 256);
    __syncthreads();
  }

  const float inv_hc = 1.0f / static_cast<float>(hc);
  const float4* sg_w4 = (shexp_gate_w != nullptr && shexp_gate_out != nullptr)
      ? reinterpret_cast<const float4*>(shexp_gate_w) : nullptr;
  float ex = 0.0f, tl = 0.0f;
  float ex_sg = 0.0f, tl_sg = 0.0f;

  for (int mt = 0; mt < 4; ++mt) {
    const int m = m_base + mt;
    if (m >= mc) break;

    const size_t base4 = static_cast<size_t>(m) * (hc * h4);
    const uint2* xn4 = reinterpret_cast<const uint2*>(xn_h) + base4;
    const uint2* gt4 = reinterpret_cast<const uint2*>(gate_h) + base4;
    float amax = 0.0f;
    float sg_dot = 0.0f;
    for (int i4 = tid; i4 < h4; i4 += 256) {
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
      for (int s = 0; s < hc; ++s) {
        const size_t idx4 = static_cast<size_t>(s) * h4 + i4;
        const uint2 xu = __ldg(xn4 + idx4);
        const uint2 gu = __ldg(gt4 + idx4);
        const float2 x01 = __half22float2(*reinterpret_cast<const __half2*>(&xu.x));
        const float2 x23 = __half22float2(*reinterpret_cast<const __half2*>(&xu.y));
        const float2 g01 = __half22float2(*reinterpret_cast<const __half2*>(&gu.x));
        const float2 g23 = __half22float2(*reinterpret_cast<const __half2*>(&gu.y));
        a0 = fmaf(x01.x, eval_fast_sigmoid_smem(is_neutr, g01.x, sig_r, &s_sig, tbl, &ex, &tl), a0);
        a1 = fmaf(x01.y, eval_fast_sigmoid_smem(is_neutr, g01.y, sig_r, &s_sig, tbl, &ex, &tl), a1);
        a2 = fmaf(x23.x, eval_fast_sigmoid_smem(is_neutr, g23.x, sig_r, &s_sig, tbl, &ex, &tl), a2);
        a3 = fmaf(x23.y, eval_fast_sigmoid_smem(is_neutr, g23.y, sig_r, &s_sig, tbl, &ex, &tl), a3);
      }
      a0 *= inv_hc; a1 *= inv_hc; a2 *= inv_hc; a3 *= inv_hc;
      if constexpr (MIXED_MODE == 1) {
        reinterpret_cast<float4*>(mixed)[static_cast<size_t>(m) * h4 + i4] = make_float4(a0, a1, a2, a3);
      } else if constexpr (MIXED_MODE == 2) {
        const __nv_bfloat162 b01 = __floats2bfloat162_rn(a0, a1);
        const __nv_bfloat162 b23 = __floats2bfloat162_rn(a2, a3);
        reinterpret_cast<uint2*>(mixed_bf16)[static_cast<size_t>(m) * h4 + i4] =
            make_uint2(*reinterpret_cast<const uint32_t*>(&b01), *reinterpret_cast<const uint32_t*>(&b23));
      }
      if (sg_w4 != nullptr) {
        const float4 wv = __ldg(sg_w4 + i4);
        sg_dot = fmaf(wv.x, a0, fmaf(wv.y, a1, fmaf(wv.z, a2, fmaf(wv.w, a3, sg_dot))));
      }
      const int b16 = i4 >> 2;
      const int k0 = (i4 & 3) << 2;
      s_mix[b16][k0 + 0] = a0;
      s_mix[b16][k0 + 1] = a1;
      s_mix[b16][k0 + 2] = a2;
      s_mix[b16][k0 + 3] = a3;
      amax = fmaxf(amax, fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    if (lane == 0) s_wmax[wid] = amax;
    if (sg_w4 != nullptr) {
      sg_dot = warp_reduce_sum(sg_dot);
      if (lane == 0) s_sg_part[wid] = sg_dot;
    }
    __syncthreads();
    if (wid == 0) {
      float v = (lane < 8) ? s_wmax[lane] : 0.0f;
      #pragma unroll
      for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
      if (lane == 0) {
        nv_out.s2[m] = (v > 0.0f) ? (v * (1.0f / (6.0f * 448.0f))) : 0.0f;
        s_inv_s2 = (v > 0.0f) ? ((6.0f * 448.0f) / v) : 0.0f;
      }
      if (sg_w4 != nullptr) {
        float stot = (lane < 8) ? s_sg_part[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) stot += __shfl_down_sync(0xFFFFFFFFu, stot, off);
        if (lane == 0) {
          shexp_gate_out[m] = eval_fast_sigmoid_smem(is_neutr, stot, sig_r, &s_sig, tbl, &ex_sg, &tl_sg);
        }
      }
    }
    __syncthreads();
    const float inv_s2 = s_inv_s2;
    uint64_t* dst_q8 = reinterpret_cast<uint64_t*>(nv_out.q + static_cast<size_t>(m) * (hidden >> 1));
    uint8_t* dst_sc = nv_out.sc + static_cast<size_t>(m) * nb16;
    for (int b16 = tid; b16 < nb16; b16 += 256) {
      const float* row = s_mix[b16];
      const float v0 = row[0],  v1 = row[1],  v2 = row[2],  v3 = row[3];
      const float v4 = row[4],  v5 = row[5],  v6 = row[6],  v7 = row[7];
      const float v8 = row[8],  v9 = row[9],  v10 = row[10], v11 = row[11];
      const float v12 = row[12], v13 = row[13], v14 = row[14], v15 = row[15];
      float bmax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
      bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
      bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(v8), fabsf(v9)), fmaxf(fabsf(v10), fabsf(v11))));
      bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(v12), fabsf(v13)), fmaxf(fabsf(v14), fabsf(v15))));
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
      dst_q8[b16] = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
      dst_sc[b16] = sc8;
    }
    if (mt + 1 < 4 && m_base + mt + 1 < mc) __syncthreads();
  }
  if (is_neutr) {
    cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_HC_SIG_GATE);
    if (tid == 0 && sg_w4 != nullptr) {
      if (ex_sg != 0.0f) atomicAdd(d_ex + CH_MOE_MLP, ex_sg);
      if (tl_sg != 0.0f) atomicAdd(d_tl + CH_MOE_MLP, tl_sg);
    }
  }
}

// Startup GPU quantizer: BF16 weight matrix [rows, cols] -> packed GGML_NVFP4 [rows, row_bytes]
// Used to create a 0.35 GiB NVFP4 MTP-draft-only copy of BF16 lm_head (target verify stays 100% exact BF16!).
__global__ __launch_bounds__(256)
void k_quant_bf16_to_nvfp4_rows(
    const uint16_t* __restrict__ src_bf16, uint8_t* __restrict__ dst_nvfp4,
    int32_t rows, int32_t cols, int32_t dst_row_bytes) {
  const int r = blockIdx.x;
  if (r >= rows) return;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const uint16_t* row = src_bf16 + static_cast<size_t>(r) * cols;
  uint8_t* dst_row = dst_nvfp4 + static_cast<size_t>(r) * dst_row_bytes;
  uint8_t* dst_sc = dst_row + nvfp4_scale_off(cols);
  float* dst_s2 = reinterpret_cast<float*>(dst_row + nvfp4_s2_off(cols));

  float amax = 0.0f;
  for (int i = tid; i < cols; i += 256) {
    amax = fmaxf(amax, fabsf(bf16_bits_to_fp32(__ldg(row + i))));
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
  __shared__ float s_wmax[8];
  if (lane == 0) s_wmax[wid] = amax;
  __syncthreads();
  __shared__ float s_inv_s2;
  if (wid == 0) {
    float v = (lane < 8) ? s_wmax[lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    if (lane == 0) {
      *dst_s2 = (v > 0.0f) ? (v * (1.0f / (6.0f * 448.0f))) : 0.0f;
      s_inv_s2 = (v > 0.0f) ? ((6.0f * 448.0f) / v) : 0.0f;
    }
  }
  __syncthreads();
  const float inv_s2 = s_inv_s2;

  const int nb16 = cols >> 4;
  const int hw = tid >> 4;
  const int l16 = tid & 15;
  for (int b0 = 0; b0 < nb16; b0 += 16) {
    const int b16 = b0 + hw;
    const bool ok = (b16 < nb16);
    const float v = ok ? bf16_bits_to_fp32(__ldg(row + (b16 << 4) + l16)) : 0.0f;
    float bmax = fabsf(v);
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, off));
    const uint8_t sc8 = ok ? float_to_fp8_e4m3_dev(bmax * (1.0f / 6.0f) * inv_s2) : 0u;
    const float sc_q = fp8_e4m3_to_fp32(sc8);
    const float inv_blk = (sc_q > 0.0f) ? (inv_s2 / sc_q) : 0.0f;
    const float vs = v * inv_blk;
    const float vs_hi = __shfl_down_sync(0xFFFFFFFFu, vs, 1);
    if (ok) {
      if ((l16 & 1) == 0) dst_row[(b16 << 3) + (l16 >> 1)] = float2_to_fp4x2_dev(vs, vs_hi);
      if (l16 == 0) dst_sc[b16] = sc8;
    }
  }
}

// =============================================================================
// Wave 2E / 3A: 100% Bit-Exact Planar 6-Bit Offset-Exponent Scale NVFP4 (4.375 bpw)
//   - Eliminates per-row s2 + 12B zero padding AND compresses 8-bit E4M3 scales -> 6-bit
//     (exact unsigned byte range [base_off, base_off + 63] <= 127; decode = code6 + base_off, 0.0 bit error!)
// =============================================================================
// Delegate unpack4/unpack16 to canonical engines/common/strata_p6_format.h.
__device__ __forceinline__ uint32_t nvfp4_p6_unpack4(uint32_t w24, uint32_t base_off_x4) {
  return p6::p6_unpack4(w24, base_off_x4);
}

__device__ __forceinline__ uint4 nvfp4_p6_unpack16(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t base_off_x4) {
  uint32_t u[4];
  p6::p6_unpack16(w0, w1, w2, base_off_x4, u);
  return make_uint4(u[0], u[1], u[2], u[3]);
}

// CUDA __funnelshift_r fast-path equivalents of strata::p6::p6_get_scale_u8.
__device__ __forceinline__ uint8_t nvfp4_p6_get_u8(const uint32_t* __restrict__ s32, int k_blk, uint8_t base_off) {
  const int bit = k_blk * 6;
  const int w_idx = bit >> 5;
  const int sh = bit & 31;
  const uint32_t lo = s32[w_idx];
  const uint32_t hi = (sh > 26) ? s32[w_idx + 1] : 0u;
  const uint32_t code6 = __funnelshift_r(lo, hi, sh) & static_cast<uint32_t>(p6::kP6MaxCode);
  return static_cast<uint8_t>(code6 + static_cast<uint32_t>(base_off));
}

__device__ __forceinline__ uint8_t nvfp4_p6_get_u8_ldg(const uint32_t* __restrict__ s32, int k_blk, uint8_t base_off) {
  const int bit = k_blk * 6;
  const int w_idx = bit >> 5;
  const int sh = bit & 31;
  const uint32_t lo = __ldg(s32 + w_idx);
  const uint32_t hi = (sh > 26) ? __ldg(s32 + w_idx + 1) : 0u;
  const uint32_t code6 = __funnelshift_r(lo, hi, sh) & static_cast<uint32_t>(p6::kP6MaxCode);
  return static_cast<uint8_t>(code6 + static_cast<uint32_t>(base_off));
}

// W4A32 Exact-FP32 NVFP4 row dot-product across BM contiguous tokens (zero activation quant error!)
// Vectorized 128-bit uint4 (32 FP4 weights = 2 blocks) + uint16_t (2 FP8 scales) fast path!
template <int BM>
__device__ __forceinline__ void partial_nvfp4_f32_row_bm(
    const uint8_t* __restrict__ row_ptr,
    const float* __restrict__ x_base,
    int32_t cols, int32_t tid, int32_t n_lanes,
    float (&acc)[BM],
    uint8_t p6_act = 0u, const uint32_t* __restrict__ s6_row = nullptr,
    uint8_t p6_bo = 0u, float us2 = 0.0f) {
  #pragma unroll
  for (int m = 0; m < BM; ++m) acc[m] = 0.0f;
  const uint8_t* sc_ptr = p6_act ? nullptr : (row_ptr + nvfp4_scale_off(cols));
  const float s2 = p6_act ? us2 : __ldg(reinterpret_cast<const float*>(row_ptr + nvfp4_s2_off(cols)));
  const int cols4 = cols >> 2;
  const float4* x4 = reinterpret_cast<const float4*>(x_base);

  if ((cols & 31) == 0 && (reinterpret_cast<uintptr_t>(row_ptr) & 15) == 0) {
    const int nb32 = cols >> 5;
    const uint4* w16 = reinterpret_cast<const uint4*>(row_ptr);
    const uint16_t* sc2_p = p6_act ? nullptr : reinterpret_cast<const uint16_t*>(sc_ptr);
    for (int b2 = tid; b2 < nb32; b2 += n_lanes) {
      const uint4 q16 = __ldg(w16 + b2);
      uint8_t sc_b0, sc_b1;
      if (p6_act) {
        sc_b0 = nvfp4_p6_get_u8_ldg(s6_row, (b2 << 1),     p6_bo);
        sc_b1 = nvfp4_p6_get_u8_ldg(s6_row, (b2 << 1) + 1, p6_bo);
      } else {
        const uint16_t sc2 = __ldg(sc2_p + b2);
        sc_b0 = static_cast<uint8_t>(sc2);
        sc_b1 = static_cast<uint8_t>(sc2 >> 8);
      }
      const float bs0 = fp8_e4m3_to_fp32(sc_b0) * s2;
      const float bs1 = fp8_e4m3_to_fp32(sc_b1) * s2;
      const int b8 = b2 << 3;
      {
        const float2 w0 = fp4x2_to_f2_dev(static_cast<uint8_t>(q16.x));
        const float2 w1 = fp4x2_to_f2_dev(static_cast<uint8_t>(q16.x >> 8));
        const float2 w2 = fp4x2_to_f2_dev(static_cast<uint8_t>(q16.x >> 16));
        const float2 w3 = fp4x2_to_f2_dev(static_cast<uint8_t>(q16.x >> 24));
        const float2 w4 = fp4x2_to_f2_dev(static_cast<uint8_t>(q16.y));
        const float2 w5 = fp4x2_to_f2_dev(static_cast<uint8_t>(q16.y >> 8));
        const float2 w6 = fp4x2_to_f2_dev(static_cast<uint8_t>(q16.y >> 16));
        const float2 w7 = fp4x2_to_f2_dev(static_cast<uint8_t>(q16.y >> 24));
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          const float4 a0 = __ldg(x4 + m * cols4 + b8 + 0);
          const float4 a1 = __ldg(x4 + m * cols4 + b8 + 1);
          const float4 a2 = __ldg(x4 + m * cols4 + b8 + 2);
          const float4 a3 = __ldg(x4 + m * cols4 + b8 + 3);
          float dot = w0.x * a0.x;
          dot = fmaf(w0.y, a0.y, dot);
          dot = fmaf(w1.x, a0.z, dot);
          dot = fmaf(w1.y, a0.w, dot);
          dot = fmaf(w2.x, a1.x, dot);
          dot = fmaf(w2.y, a1.y, dot);
          dot = fmaf(w3.x, a1.z, dot);
          dot = fmaf(w3.y, a1.w, dot);
          dot = fmaf(w4.x, a2.x, dot);
          dot = fmaf(w4.y, a2.y, dot);
          dot = fmaf(w5.x, a2.z, dot);
          dot = fmaf(w5.y, a2.w, dot);
          dot = fmaf(w6.x, a3.x, dot);
          dot = fmaf(w6.y, a3.y, dot);
          dot = fmaf(w7.x, a3.z, dot);
          dot = fmaf(w7.y, a3.w, dot);
          acc[m] = fmaf(dot, bs0, acc[m]);
        }
      }
      {
        const float2 w0 = fp4x2_to_f2_dev(static_cast<uint8_t>(q16.z));
        const float2 w1 = fp4x2_to_f2_dev(static_cast<uint8_t>(q16.z >> 8));
        const float2 w2 = fp4x2_to_f2_dev(static_cast<uint8_t>(q16.z >> 16));
        const float2 w3 = fp4x2_to_f2_dev(static_cast<uint8_t>(q16.z >> 24));
        const float2 w4 = fp4x2_to_f2_dev(static_cast<uint8_t>(q16.w));
        const float2 w5 = fp4x2_to_f2_dev(static_cast<uint8_t>(q16.w >> 8));
        const float2 w6 = fp4x2_to_f2_dev(static_cast<uint8_t>(q16.w >> 16));
        const float2 w7 = fp4x2_to_f2_dev(static_cast<uint8_t>(q16.w >> 24));
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          const float4 a0 = __ldg(x4 + m * cols4 + b8 + 4);
          const float4 a1 = __ldg(x4 + m * cols4 + b8 + 5);
          const float4 a2 = __ldg(x4 + m * cols4 + b8 + 6);
          const float4 a3 = __ldg(x4 + m * cols4 + b8 + 7);
          float dot = w0.x * a0.x;
          dot = fmaf(w0.y, a0.y, dot);
          dot = fmaf(w1.x, a0.z, dot);
          dot = fmaf(w1.y, a0.w, dot);
          dot = fmaf(w2.x, a1.x, dot);
          dot = fmaf(w2.y, a1.y, dot);
          dot = fmaf(w3.x, a1.z, dot);
          dot = fmaf(w3.y, a1.w, dot);
          dot = fmaf(w4.x, a2.x, dot);
          dot = fmaf(w4.y, a2.y, dot);
          dot = fmaf(w5.x, a2.z, dot);
          dot = fmaf(w5.y, a2.w, dot);
          dot = fmaf(w6.x, a3.x, dot);
          dot = fmaf(w6.y, a3.y, dot);
          dot = fmaf(w7.x, a3.z, dot);
          dot = fmaf(w7.y, a3.w, dot);
          acc[m] = fmaf(dot, bs1, acc[m]);
        }
      }
    }
    return;
  }

  const int nb16 = cols >> 4;
  for (int b = tid; b < nb16; b += n_lanes) {
    const uint2 qw = __ldg(reinterpret_cast<const uint2*>(row_ptr + (b << 3)));
    const uint8_t sc_b = p6_act ? nvfp4_p6_get_u8_ldg(s6_row, b, p6_bo) : __ldg(sc_ptr + b);
    const float bs = fp8_e4m3_to_fp32(sc_b) * s2;
    const float2 w0 = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.x));
    const float2 w1 = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.x >> 8));
    const float2 w2 = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.x >> 16));
    const float2 w3 = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.x >> 24));
    const float2 w4 = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.y));
    const float2 w5 = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.y >> 8));
    const float2 w6 = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.y >> 16));
    const float2 w7 = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.y >> 24));
    const int b4 = b << 2;
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      const float4 a0 = __ldg(x4 + m * cols4 + b4 + 0);
      const float4 a1 = __ldg(x4 + m * cols4 + b4 + 1);
      const float4 a2 = __ldg(x4 + m * cols4 + b4 + 2);
      const float4 a3 = __ldg(x4 + m * cols4 + b4 + 3);
      float dot = w0.x * a0.x;
      dot = fmaf(w0.y, a0.y, dot);
      dot = fmaf(w1.x, a0.z, dot);
      dot = fmaf(w1.y, a0.w, dot);
      dot = fmaf(w2.x, a1.x, dot);
      dot = fmaf(w2.y, a1.y, dot);
      dot = fmaf(w3.x, a1.z, dot);
      dot = fmaf(w3.y, a1.w, dot);
      dot = fmaf(w4.x, a2.x, dot);
      dot = fmaf(w4.y, a2.y, dot);
      dot = fmaf(w5.x, a2.z, dot);
      dot = fmaf(w5.y, a2.w, dot);
      dot = fmaf(w6.x, a3.x, dot);
      dot = fmaf(w6.y, a3.y, dot);
      dot = fmaf(w7.x, a3.z, dot);
      dot = fmaf(w7.y, a3.w, dot);
      acc[m] = fmaf(dot, bs, acc[m]);
    }
  }
}

// Indexed variant for MoE Decode / Grouped (BM tokens indexed by `tok_idx[0..BM-1]`, 128-bit uint4 fast path!)
template <int BM>
__device__ __forceinline__ void partial_nvfp4_f32_row_indexed(
    const uint8_t* __restrict__ row_ptr,
    const float* __restrict__ x_f32,
    const int32_t* __restrict__ tok_idx,
    int32_t cols, int32_t tid, int32_t n_lanes,
    float (&acc)[BM]) {
  #pragma unroll
  for (int m = 0; m < BM; ++m) acc[m] = 0.0f;
  const uint8_t* sc_ptr = row_ptr + nvfp4_scale_off(cols);
  const float s2 = __ldg(reinterpret_cast<const float*>(row_ptr + nvfp4_s2_off(cols)));
  const int cols4 = cols >> 2;
  const float4* x4 = reinterpret_cast<const float4*>(x_f32);

  if ((cols & 31) == 0 && (reinterpret_cast<uintptr_t>(row_ptr) & 15) == 0) {
    const int nb32 = cols >> 5;
    const uint4* w16 = reinterpret_cast<const uint4*>(row_ptr);
    const uint16_t* sc2_p = reinterpret_cast<const uint16_t*>(sc_ptr);
    for (int b2 = tid; b2 < nb32; b2 += n_lanes) {
      const uint4 q16 = __ldg(w16 + b2);
      const uint16_t sc2 = __ldg(sc2_p + b2);
      const float bs0 = fp8_e4m3_to_fp32(static_cast<uint8_t>(sc2)) * s2;
      const float bs1 = fp8_e4m3_to_fp32(static_cast<uint8_t>(sc2 >> 8)) * s2;
      const int b8 = b2 << 3;
      {
        const float2 w0 = fp4x2_to_f2_dev(static_cast<uint8_t>(q16.x));
        const float2 w1 = fp4x2_to_f2_dev(static_cast<uint8_t>(q16.x >> 8));
        const float2 w2 = fp4x2_to_f2_dev(static_cast<uint8_t>(q16.x >> 16));
        const float2 w3 = fp4x2_to_f2_dev(static_cast<uint8_t>(q16.x >> 24));
        const float2 w4 = fp4x2_to_f2_dev(static_cast<uint8_t>(q16.y));
        const float2 w5 = fp4x2_to_f2_dev(static_cast<uint8_t>(q16.y >> 8));
        const float2 w6 = fp4x2_to_f2_dev(static_cast<uint8_t>(q16.y >> 16));
        const float2 w7 = fp4x2_to_f2_dev(static_cast<uint8_t>(q16.y >> 24));
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          const size_t base4 = static_cast<size_t>(tok_idx[m]) * cols4 + b8;
          const float4 a0 = __ldg(x4 + base4 + 0);
          const float4 a1 = __ldg(x4 + base4 + 1);
          const float4 a2 = __ldg(x4 + base4 + 2);
          const float4 a3 = __ldg(x4 + base4 + 3);
          float dot = w0.x * a0.x;
          dot = fmaf(w0.y, a0.y, dot);
          dot = fmaf(w1.x, a0.z, dot);
          dot = fmaf(w1.y, a0.w, dot);
          dot = fmaf(w2.x, a1.x, dot);
          dot = fmaf(w2.y, a1.y, dot);
          dot = fmaf(w3.x, a1.z, dot);
          dot = fmaf(w3.y, a1.w, dot);
          dot = fmaf(w4.x, a2.x, dot);
          dot = fmaf(w4.y, a2.y, dot);
          dot = fmaf(w5.x, a2.z, dot);
          dot = fmaf(w5.y, a2.w, dot);
          dot = fmaf(w6.x, a3.x, dot);
          dot = fmaf(w6.y, a3.y, dot);
          dot = fmaf(w7.x, a3.z, dot);
          dot = fmaf(w7.y, a3.w, dot);
          acc[m] = fmaf(dot, bs0, acc[m]);
        }
      }
      {
        const float2 w0 = fp4x2_to_f2_dev(static_cast<uint8_t>(q16.z));
        const float2 w1 = fp4x2_to_f2_dev(static_cast<uint8_t>(q16.z >> 8));
        const float2 w2 = fp4x2_to_f2_dev(static_cast<uint8_t>(q16.z >> 16));
        const float2 w3 = fp4x2_to_f2_dev(static_cast<uint8_t>(q16.z >> 24));
        const float2 w4 = fp4x2_to_f2_dev(static_cast<uint8_t>(q16.w));
        const float2 w5 = fp4x2_to_f2_dev(static_cast<uint8_t>(q16.w >> 8));
        const float2 w6 = fp4x2_to_f2_dev(static_cast<uint8_t>(q16.w >> 16));
        const float2 w7 = fp4x2_to_f2_dev(static_cast<uint8_t>(q16.w >> 24));
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          const size_t base4 = static_cast<size_t>(tok_idx[m]) * cols4 + b8 + 4;
          const float4 a0 = __ldg(x4 + base4 + 0);
          const float4 a1 = __ldg(x4 + base4 + 1);
          const float4 a2 = __ldg(x4 + base4 + 2);
          const float4 a3 = __ldg(x4 + base4 + 3);
          float dot = w0.x * a0.x;
          dot = fmaf(w0.y, a0.y, dot);
          dot = fmaf(w1.x, a0.z, dot);
          dot = fmaf(w1.y, a0.w, dot);
          dot = fmaf(w2.x, a1.x, dot);
          dot = fmaf(w2.y, a1.y, dot);
          dot = fmaf(w3.x, a1.z, dot);
          dot = fmaf(w3.y, a1.w, dot);
          dot = fmaf(w4.x, a2.x, dot);
          dot = fmaf(w4.y, a2.y, dot);
          dot = fmaf(w5.x, a2.z, dot);
          dot = fmaf(w5.y, a2.w, dot);
          dot = fmaf(w6.x, a3.x, dot);
          dot = fmaf(w6.y, a3.y, dot);
          dot = fmaf(w7.x, a3.z, dot);
          dot = fmaf(w7.y, a3.w, dot);
          acc[m] = fmaf(dot, bs1, acc[m]);
        }
      }
    }
    return;
  }

  const int nb16 = cols >> 4;
  for (int b = tid; b < nb16; b += n_lanes) {
    const uint2 qw = __ldg(reinterpret_cast<const uint2*>(row_ptr + (b << 3)));
    const float bs = fp8_e4m3_to_fp32(__ldg(sc_ptr + b)) * s2;
    const float2 w0 = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.x));
    const float2 w1 = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.x >> 8));
    const float2 w2 = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.x >> 16));
    const float2 w3 = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.x >> 24));
    const float2 w4 = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.y));
    const float2 w5 = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.y >> 8));
    const float2 w6 = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.y >> 16));
    const float2 w7 = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.y >> 24));
    const int b4 = b << 2;
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      const size_t base4 = static_cast<size_t>(tok_idx[m]) * cols4 + b4;
      const float4 a0 = __ldg(x4 + base4 + 0);
      const float4 a1 = __ldg(x4 + base4 + 1);
      const float4 a2 = __ldg(x4 + base4 + 2);
      const float4 a3 = __ldg(x4 + base4 + 3);
      float dot = w0.x * a0.x;
      dot = fmaf(w0.y, a0.y, dot);
      dot = fmaf(w1.x, a0.z, dot);
      dot = fmaf(w1.y, a0.w, dot);
      dot = fmaf(w2.x, a1.x, dot);
      dot = fmaf(w2.y, a1.y, dot);
      dot = fmaf(w3.x, a1.z, dot);
      dot = fmaf(w3.y, a1.w, dot);
      dot = fmaf(w4.x, a2.x, dot);
      dot = fmaf(w4.y, a2.y, dot);
      dot = fmaf(w5.x, a2.z, dot);
      dot = fmaf(w5.y, a2.w, dot);
      dot = fmaf(w6.x, a3.x, dot);
      dot = fmaf(w6.y, a3.y, dot);
      dot = fmaf(w7.x, a3.z, dot);
      dot = fmaf(w7.y, a3.w, dot);
      acc[m] = fmaf(dot, bs, acc[m]);
    }
  }
}

// Fast register-cached 16-element NVFP4 dequant + dot helpers (hoist dequant ONCE across BM tokens!)
__device__ __forceinline__ void dequant_nvfp4_u2_f2(uint2 qw, float2 w[8]) {
  w[0] = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.x));
  w[1] = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.x >> 8));
  w[2] = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.x >> 16));
  w[3] = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.x >> 24));
  w[4] = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.y));
  w[5] = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.y >> 8));
  w[6] = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.y >> 16));
  w[7] = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.y >> 24));
}

// Paired with fp8_scale_to_f32_for_fp4(): 4-byte SIMD zero-LUT unpack on sm_89..sm_99 (1.5 ops/wt, 100% bit-exact!)
__device__ __forceinline__ void dequant_nvfp4_u2_f2_for_scale(uint2 qw, float2 w[8]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890 && __CUDA_ARCH__ < 1000
  __half2 h0, h1, h2, h3, h4, h5, h6, h7;
  dequant_nvfp4_u32_to_h2x4_for_scale(qw.x, h0, h1, h2, h3);
  dequant_nvfp4_u32_to_h2x4_for_scale(qw.y, h4, h5, h6, h7);
  w[0] = __half22float2(h0); w[1] = __half22float2(h1); w[2] = __half22float2(h2); w[3] = __half22float2(h3);
  w[4] = __half22float2(h4); w[5] = __half22float2(h5); w[6] = __half22float2(h6); w[7] = __half22float2(h7);
#else
  dequant_nvfp4_u2_f2(qw, w);
#endif
}

__device__ __forceinline__ float dot_nvfp4_f2_f16(const float2 w[8], const float x[16]) {
  float dot = w[0].x * x[0];
  dot = fmaf(w[0].y, x[1], dot);
  dot = fmaf(w[1].x, x[2], dot);
  dot = fmaf(w[1].y, x[3], dot);
  dot = fmaf(w[2].x, x[4], dot);
  dot = fmaf(w[2].y, x[5], dot);
  dot = fmaf(w[3].x, x[6], dot);
  dot = fmaf(w[3].y, x[7], dot);
  dot = fmaf(w[4].x, x[8], dot);
  dot = fmaf(w[4].y, x[9], dot);
  dot = fmaf(w[5].x, x[10], dot);
  dot = fmaf(w[5].y, x[11], dot);
  dot = fmaf(w[6].x, x[12], dot);
  dot = fmaf(w[6].y, x[13], dot);
  dot = fmaf(w[7].x, x[14], dot);
  dot = fmaf(w[7].y, x[15], dot);
  return dot;
}

__device__ __forceinline__ float dot_nvfp4_u2_f16(uint2 qw, const float x[16]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  float2 w = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.x));
  float dot = w.x * x[0];
  dot = fmaf(w.y, x[1], dot);
  w = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.x >> 8));
  dot = fmaf(w.x, x[2], dot);
  dot = fmaf(w.y, x[3], dot);
  w = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.x >> 16));
  dot = fmaf(w.x, x[4], dot);
  dot = fmaf(w.y, x[5], dot);
  w = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.x >> 24));
  dot = fmaf(w.x, x[6], dot);
  dot = fmaf(w.y, x[7], dot);
  w = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.y));
  dot = fmaf(w.x, x[8], dot);
  dot = fmaf(w.y, x[9], dot);
  w = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.y >> 8));
  dot = fmaf(w.x, x[10], dot);
  dot = fmaf(w.y, x[11], dot);
  w = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.y >> 16));
  dot = fmaf(w.x, x[12], dot);
  dot = fmaf(w.y, x[13], dot);
  w = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.y >> 24));
  dot = fmaf(w.x, x[14], dot);
  dot = fmaf(w.y, x[15], dot);
  return dot;
#else
  float2 w[8];
  dequant_nvfp4_u2_f2(qw, w);
  return dot_nvfp4_f2_f16(w, x);
#endif
}

__device__ __forceinline__ float dot_nvfp4_u2_f16_for_scale(uint2 qw, const float x[16]) {
  float2 w[8];
  dequant_nvfp4_u2_f2_for_scale(qw, w);
  return dot_nvfp4_f2_f16(w, x);
}

// Zero-LUT branchless sm_80..88 FP4/FP8->FP32 decode helpers (100% bit-exact with e2m1_nibble_to_fp32
// and fp8_e4m3_to_fp32; eliminates software ldexpf + kMag LUT spills on sm_86; identical on sm_89/sm_120a+).
__device__ __forceinline__ float2 nvfp4_f2_fast(uint8_t byte) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  return __half22float2(fp4x2_to_h2_dev(byte));
#else
  return fp4x2_to_f2_dev(byte);
#endif
}

__device__ __forceinline__ float nvfp4_fp8_sc_f32_fast(uint8_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  return __half2float(fp8_e4m3_to_half_sm80(b));
#else
  return fp8_e4m3_to_fp32(b);
#endif
}

__device__ __forceinline__ float nvfp4_fp8_sc_for_fp4_fast(uint8_t sc_byte) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  return __half2float(fp8_e4m3_to_half_sm80(sc_byte));
#else
  return fp8_scale_to_f32_for_fp4(sc_byte);
#endif
}

__device__ __forceinline__ void dequant_nvfp4_u32_f2_for_scale_fast(uint32_t q, float2 w[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890 && __CUDA_ARCH__ < 1000
  __half2 h0, h1, h2, h3;
  dequant_nvfp4_u32_to_h2x4_for_scale(q, h0, h1, h2, h3);
  w[0] = __half22float2(h0); w[1] = __half22float2(h1);
  w[2] = __half22float2(h2); w[3] = __half22float2(h3);
#else
  w[0] = nvfp4_f2_fast(static_cast<uint8_t>(q));
  w[1] = nvfp4_f2_fast(static_cast<uint8_t>(q >> 8));
  w[2] = nvfp4_f2_fast(static_cast<uint8_t>(q >> 16));
  w[3] = nvfp4_f2_fast(static_cast<uint8_t>(q >> 24));
#endif
}

// Shared-SMEM Zero-Bank-Conflict NVFP4 GEMV (256 thr = 8 warps x 32 lanes/row, K_TILE=512!)
// BM==1: 2 rows/warp (16 rows/CTA, <=48 regs 4 CTAs/SM + single-barrier full s_x for cols<=2560!)
// BM==2..4: 2 rows/warp (16 rows/CTA, 2x DRAM MLP + 2x fewer CTAs/barriers!); BM>=5: 8 rows/CTA!
template <int W, int BM>
__global__ __launch_bounds__(256, (BM == 1) ? 4 : ((BM <= 5) ? 3 : 2))
void k_gemm_nvfp4_f32(
    const uint8_t* __restrict__ w_ptr, int32_t rows, int32_t cols, int32_t row_bytes,
    const float* __restrict__ x_f32, int32_t m_off, int32_t m_cnt,
    float* __restrict__ y, int32_t y_stride, float scale,
    uint8_t p6_act = 0u, uint8_t p6_bo = 0u, float us2 = 0.0f) {
  static_assert(W == 8, "k_gemm_nvfp4_f32 expects W=8 (256 threads)");

  const int tid    = threadIdx.x;
  const int wid    = tid >> 5;
  const int lane   = tid & 31;
  const int nb16   = cols >> 4;
  const int cols4  = cols >> 2;
  const int q_rb   = cols >> 1;
  const int s6_rb  = nvfp4_p6_s6_row_bytes(cols);
  const int eff_rb = p6_act ? q_rb : row_bytes;
  const uint8_t* s6_base = p6_act ? (w_ptr + static_cast<size_t>(rows) * q_rb) : nullptr;
  const int sc_off = nvfp4_scale_off(cols);
  const int s2_off = nvfp4_s2_off(cols);
  const float4* x4 = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(m_off) * cols);

  if constexpr (BM == 1) {
    const int r0 = blockIdx.x * 16 + wid;
    const int r1 = r0 + 8;
    const bool v0 = (r0 < rows), v1 = (r1 < rows);
    const uint8_t* rp0 = v0 ? (w_ptr + static_cast<size_t>(r0) * eff_rb) : nullptr;
    const uint8_t* rp1 = v1 ? (w_ptr + static_cast<size_t>(r1) * eff_rb) : nullptr;
    const uint32_t* s6_0 = (p6_act && v0) ? reinterpret_cast<const uint32_t*>(s6_base + static_cast<size_t>(r0) * s6_rb) : nullptr;
    const uint32_t* s6_1 = (p6_act && v1) ? reinterpret_cast<const uint32_t*>(s6_base + static_cast<size_t>(r1) * s6_rb) : nullptr;
    const float s2_0 = v0 ? ((p6_act ? us2 : __ldg(reinterpret_cast<const float*>(rp0 + s2_off))) * scale) : 0.0f;
    const float s2_1 = v1 ? ((p6_act ? us2 : __ldg(reinterpret_cast<const float*>(rp1 + s2_off))) * scale) : 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f;

    __shared__ float s_x_full[5][16][33];  // 10,560 B -> single-barrier for cols<=2560!
    if (cols <= 2560) {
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
      __syncthreads();
      const int n_tiles = (nb16 + 31) >> 5;
      for (int t = 0; t < n_tiles; ++t) {
        const int k_blk = (t << 5) + lane;
        if (k_blk < nb16) {
          uint2 qw0 = make_uint2(0u, 0u), qw1 = make_uint2(0u, 0u);
          float bs0 = 0.0f, bs1 = 0.0f;
          if (v0) { qw0 = ldg_cs_u2(reinterpret_cast<const uint2*>(rp0 + (k_blk << 3))); bs0 = fp8_e4m3_to_fp32(p6_act ? nvfp4_p6_get_u8_ldg(s6_0, k_blk, p6_bo) : ldg_cs_u8(rp0 + sc_off + k_blk)); }
          if (v1) { qw1 = ldg_cs_u2(reinterpret_cast<const uint2*>(rp1 + (k_blk << 3))); bs1 = fp8_e4m3_to_fp32(p6_act ? nvfp4_p6_get_u8_ldg(s6_1, k_blk, p6_bo) : ldg_cs_u8(rp1 + sc_off + k_blk)); }
          float xv[16];
          #pragma unroll
          for (int q = 0; q < 16; ++q) xv[q] = s_x_full[t][q][lane];
          if (v0) acc0 = fmaf(dot_nvfp4_u2_f16(qw0, xv), bs0, acc0);
          if (v1) acc1 = fmaf(dot_nvfp4_u2_f16(qw1, xv), bs1, acc1);
        }
      }
    } else {
      const int s_lane = tid >> 2;
      const int s_q4   = (tid & 3) << 2;
      for (int k_tile = 0; k_tile < nb16; k_tile += 32) {
        if (tid < 128) {
          const int elem_off = (k_tile << 4) + (tid << 2);
          if (elem_off < cols) {
            const float4 xv = __ldg(x4 + (elem_off >> 2));
            s_x_full[0][s_q4 + 0][s_lane] = xv.x;
            s_x_full[0][s_q4 + 1][s_lane] = xv.y;
            s_x_full[0][s_q4 + 2][s_lane] = xv.z;
            s_x_full[0][s_q4 + 3][s_lane] = xv.w;
          }
        }
        __syncthreads();
        const int k_blk = k_tile + lane;
        if (k_blk < nb16) {
          uint2 qw0 = make_uint2(0u, 0u), qw1 = make_uint2(0u, 0u);
          float bs0 = 0.0f, bs1 = 0.0f;
          if (v0) { qw0 = ldg_cs_u2(reinterpret_cast<const uint2*>(rp0 + (k_blk << 3))); bs0 = fp8_e4m3_to_fp32(p6_act ? nvfp4_p6_get_u8_ldg(s6_0, k_blk, p6_bo) : ldg_cs_u8(rp0 + sc_off + k_blk)); }
          if (v1) { qw1 = ldg_cs_u2(reinterpret_cast<const uint2*>(rp1 + (k_blk << 3))); bs1 = fp8_e4m3_to_fp32(p6_act ? nvfp4_p6_get_u8_ldg(s6_1, k_blk, p6_bo) : ldg_cs_u8(rp1 + sc_off + k_blk)); }
          float xv[16];
          #pragma unroll
          for (int q = 0; q < 16; ++q) xv[q] = s_x_full[0][q][lane];
          if (v0) acc0 = fmaf(dot_nvfp4_u2_f16(qw0, xv), bs0, acc0);
          if (v1) acc1 = fmaf(dot_nvfp4_u2_f16(qw1, xv), bs1, acc1);
        }
        if (k_tile + 32 < nb16) __syncthreads();
      }
    }
    const float o0 = warp_reduce_sum(acc0);
    const float o1 = warp_reduce_sum(acc1);
    if (lane == 0 && m_cnt > 0) {
      const size_t base_y = static_cast<size_t>(m_off) * y_stride;
      if (v0) y[base_y + r0] = o0 * s2_0;
      if (v1) y[base_y + r1] = o1 * s2_1;
    }
    return;
  }

  __shared__ float s_x[BM][16][33];
  const int t128   = tid & 127;
  const int s_lane = t128 >> 2;
  const int s_q4   = (t128 & 3) << 2;

  if constexpr (BM <= 5) {
    const int r0 = blockIdx.x * 16 + wid;
    const int r1 = r0 + 8;
    const bool v0 = (r0 < rows);
    const bool v1 = (r1 < rows);
    const uint8_t* rp0 = v0 ? (w_ptr + static_cast<size_t>(r0) * eff_rb) : nullptr;
    const uint8_t* rp1 = v1 ? (w_ptr + static_cast<size_t>(r1) * eff_rb) : nullptr;
    const uint32_t* s6_0 = (p6_act && v0) ? reinterpret_cast<const uint32_t*>(s6_base + static_cast<size_t>(r0) * s6_rb) : nullptr;
    const uint32_t* s6_1 = (p6_act && v1) ? reinterpret_cast<const uint32_t*>(s6_base + static_cast<size_t>(r1) * s6_rb) : nullptr;
    float acc0[BM], acc1[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    for (int k_tile = 0; k_tile < nb16; k_tile += 32) {
      const int elem_off = (k_tile << 4) + (t128 << 2);
      const bool x_ok = (elem_off < cols);
      #pragma unroll
      for (int m = (tid >> 7); m < BM; m += 2) {
        if (m < m_cnt && x_ok) {
          const float4 xv = __ldg(x4 + static_cast<size_t>(m) * cols4 + (elem_off >> 2));
          s_x[m][s_q4 + 0][s_lane] = xv.x;
          s_x[m][s_q4 + 1][s_lane] = xv.y;
          s_x[m][s_q4 + 2][s_lane] = xv.z;
          s_x[m][s_q4 + 3][s_lane] = xv.w;
        }
      }
      __syncthreads();

      const int k_blk = k_tile + lane;
      if (k_blk < nb16) {
        uint2 qw0 = make_uint2(0u, 0u), qw1 = make_uint2(0u, 0u);
        uint8_t sc0 = 0u, sc1 = 0u;
        if (v0) {
          qw0 = __ldg(reinterpret_cast<const uint2*>(rp0 + (k_blk << 3)));
          sc0 = p6_act ? nvfp4_p6_get_u8_ldg(s6_0, k_blk, p6_bo) : __ldg(rp0 + sc_off + k_blk);
        }
        if (v1) {
          qw1 = __ldg(reinterpret_cast<const uint2*>(rp1 + (k_blk << 3)));
          sc1 = p6_act ? nvfp4_p6_get_u8_ldg(s6_1, k_blk, p6_bo) : __ldg(rp1 + sc_off + k_blk);
        }
        auto accum_u2_2half = [&](uint2 qw, uint8_t sc_b, float (&acc)[BM]) {
          float dot[BM];
          {
            const float2 w0 = nvfp4_f2_fast(static_cast<uint8_t>(qw.x));
            const float2 w1 = nvfp4_f2_fast(static_cast<uint8_t>(qw.x >> 8));
            const float2 w2 = nvfp4_f2_fast(static_cast<uint8_t>(qw.x >> 16));
            const float2 w3 = nvfp4_f2_fast(static_cast<uint8_t>(qw.x >> 24));
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
              float d = w0.x * s_x[m][0][lane];
              d = fmaf(w0.y, s_x[m][1][lane], d);
              d = fmaf(w1.x, s_x[m][2][lane], d);
              d = fmaf(w1.y, s_x[m][3][lane], d);
              d = fmaf(w2.x, s_x[m][4][lane], d);
              d = fmaf(w2.y, s_x[m][5][lane], d);
              d = fmaf(w3.x, s_x[m][6][lane], d);
              d = fmaf(w3.y, s_x[m][7][lane], d);
              dot[m] = d;
            }
          }
          {
            const float bs = nvfp4_fp8_sc_f32_fast(sc_b);
            const float2 w4 = nvfp4_f2_fast(static_cast<uint8_t>(qw.y));
            const float2 w5 = nvfp4_f2_fast(static_cast<uint8_t>(qw.y >> 8));
            const float2 w6 = nvfp4_f2_fast(static_cast<uint8_t>(qw.y >> 16));
            const float2 w7 = nvfp4_f2_fast(static_cast<uint8_t>(qw.y >> 24));
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
              float d = dot[m];
              d = fmaf(w4.x, s_x[m][8][lane], d);
              d = fmaf(w4.y, s_x[m][9][lane], d);
              d = fmaf(w5.x, s_x[m][10][lane], d);
              d = fmaf(w5.y, s_x[m][11][lane], d);
              d = fmaf(w6.x, s_x[m][12][lane], d);
              d = fmaf(w6.y, s_x[m][13][lane], d);
              d = fmaf(w7.x, s_x[m][14][lane], d);
              d = fmaf(w7.y, s_x[m][15][lane], d);
              acc[m] = fmaf(d, bs, acc[m]);
            }
          }
        };
        if (v0) accum_u2_2half(qw0, sc0, acc0);
        if (v1) accum_u2_2half(qw1, sc1, acc1);
      }
      if (k_tile + 32 < nb16) __syncthreads();
    }

    if (v0) {
      const float s2_0 = (p6_act ? us2 : __ldg(reinterpret_cast<const float*>(rp0 + s2_off))) * scale;
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        const float v = warp_reduce_sum(acc0[m]);
        if (lane == 0 && m < m_cnt) y[static_cast<size_t>(m_off + m) * y_stride + r0] = v * s2_0;
      }
    }
    if (v1) {
      const float s2_1 = (p6_act ? us2 : __ldg(reinterpret_cast<const float*>(rp1 + s2_off))) * scale;
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        const float v = warp_reduce_sum(acc1[m]);
        if (lane == 0 && m < m_cnt) y[static_cast<size_t>(m_off + m) * y_stride + r1] = v * s2_1;
      }
    }
    return;
  }

  const int r = blockIdx.x * 8 + wid;
  const bool valid_r = (r < rows);
  const uint8_t* row_ptr = valid_r ? (w_ptr + static_cast<size_t>(r) * eff_rb) : nullptr;
  const uint8_t* sc_ptr  = (valid_r && !p6_act) ? (row_ptr + sc_off) : nullptr;
  const uint32_t* s6_r   = (valid_r && p6_act) ? reinterpret_cast<const uint32_t*>(s6_base + static_cast<size_t>(r) * s6_rb) : nullptr;
  const float s2 = valid_r ? ((p6_act ? us2 : __ldg(reinterpret_cast<const float*>(row_ptr + s2_off))) * scale) : 0.0f;

  float acc[BM];
  #pragma unroll
  for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

  for (int k_tile = 0; k_tile < nb16; k_tile += 32) {
    const int elem_off = (k_tile << 4) + (t128 << 2);
    const bool x_ok = (elem_off < cols);
    #pragma unroll
    for (int m = (tid >> 7); m < BM; m += 2) {
      if (m < m_cnt && x_ok) {
        const float4 xv = __ldg(x4 + static_cast<size_t>(m) * cols4 + (elem_off >> 2));
        s_x[m][s_q4 + 0][s_lane] = xv.x;
        s_x[m][s_q4 + 1][s_lane] = xv.y;
        s_x[m][s_q4 + 2][s_lane] = xv.z;
        s_x[m][s_q4 + 3][s_lane] = xv.w;
      }
    }
    __syncthreads();

    const int k_blk = k_tile + lane;
    if (valid_r && k_blk < nb16) {
      const uint2 qw = __ldg(reinterpret_cast<const uint2*>(row_ptr + (k_blk << 3)));
      const float bs = fp8_e4m3_to_fp32(p6_act ? nvfp4_p6_get_u8_ldg(s6_r, k_blk, p6_bo) : __ldg(sc_ptr + k_blk));
      const float2 w0 = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.x));
      const float2 w1 = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.x >> 8));
      const float2 w2 = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.x >> 16));
      const float2 w3 = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.x >> 24));
      const float2 w4 = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.y));
      const float2 w5 = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.y >> 8));
      const float2 w6 = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.y >> 16));
      const float2 w7 = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.y >> 24));
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        float dot = w0.x * s_x[m][0][lane];
        dot = fmaf(w0.y, s_x[m][1][lane], dot);
        dot = fmaf(w1.x, s_x[m][2][lane], dot);
        dot = fmaf(w1.y, s_x[m][3][lane], dot);
        dot = fmaf(w2.x, s_x[m][4][lane], dot);
        dot = fmaf(w2.y, s_x[m][5][lane], dot);
        dot = fmaf(w3.x, s_x[m][6][lane], dot);
        dot = fmaf(w3.y, s_x[m][7][lane], dot);
        dot = fmaf(w4.x, s_x[m][8][lane], dot);
        dot = fmaf(w4.y, s_x[m][9][lane], dot);
        dot = fmaf(w5.x, s_x[m][10][lane], dot);
        dot = fmaf(w5.y, s_x[m][11][lane], dot);
        dot = fmaf(w6.x, s_x[m][12][lane], dot);
        dot = fmaf(w6.y, s_x[m][13][lane], dot);
        dot = fmaf(w7.x, s_x[m][14][lane], dot);
        dot = fmaf(w7.y, s_x[m][15][lane], dot);
        acc[m] = fmaf(dot, bs, acc[m]);
      }
    }
    if (k_tile + 32 < nb16) __syncthreads();
  }

  if (valid_r) {
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      const float v = warp_reduce_sum(acc[m]);
      if (lane == 0 && m < m_cnt) {
        y[static_cast<size_t>(m_off + m) * y_stride + r] = v * s2;
      }
    }
  }
}

// Small-row NVFP4 GEMV (rows <= 512, e.g. ssm_beta/alpha 48 rows -> 256 thr/row for full SM occupancy!)
template <int BM>
__global__ __launch_bounds__(256)
void k_gemm_small_nvfp4_f32(
    const uint8_t* __restrict__ w_ptr, int32_t rows, int32_t cols, int32_t row_bytes,
    const float* __restrict__ x_f32, int32_t m_off, int32_t m_cnt,
    float* __restrict__ y, int32_t y_stride, float scale,
    uint8_t p6_act = 0u, uint8_t p6_bo = 0u, float us2 = 0.0f) {
  const int r = blockIdx.x;
  if (r >= rows) return;
  const int q_rb  = cols >> 1;
  const int s6_rb = nvfp4_p6_s6_row_bytes(cols);
  const uint8_t* rp = p6_act ? (w_ptr + static_cast<size_t>(r) * q_rb) : (w_ptr + static_cast<size_t>(r) * row_bytes);
  const uint32_t* s6_r = p6_act
      ? reinterpret_cast<const uint32_t*>(w_ptr + static_cast<size_t>(rows) * q_rb + static_cast<size_t>(r) * s6_rb)
      : nullptr;
  float acc[BM];
  partial_nvfp4_f32_row_bm<BM>(
      rp, x_f32 + static_cast<size_t>(m_off) * cols,
      cols, threadIdx.x, 256, acc, p6_act, s6_r, p6_bo, us2);
  __shared__ float smem[BM][8];
  const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
  #pragma unroll
  for (int m = 0; m < BM; ++m) {
    const float v = warp_reduce_sum(acc[m]);
    if (lane == 0) smem[m][wid] = v;
  }
  __syncthreads();
  if (threadIdx.x < m_cnt) {
    const int m = threadIdx.x;
    y[static_cast<size_t>(m_off + m) * y_stride + r] =
        (smem[m][0] + smem[m][1] + smem[m][2] + smem[m][3] +
         smem[m][4] + smem[m][5] + smem[m][6] + smem[m][7]) * scale;
  }
}

// Horizontally fused Dual NVFP4 GEMV (256 thr = 8 warps x 32 lanes/row, shared zero-bank-conflict s_x!)
// BM==1: 4 rows/warp (32 rows/CTA, 4x DRAM MLP + single-barrier full s_x for cols<=2560 -> 215+ GB/s!)
// BM==2..4: 2 rows/warp (16 rows/CTA, 2x DRAM MLP!); BM>=5: 8 rows/CTA!
template <int W, int BM>
__global__ __launch_bounds__(256)
void k_gemm_dual_nvfp4_f32(
    const uint8_t* __restrict__ w0, int32_t r0, int32_t rb0, float* __restrict__ y0, int32_t ys0,
    const uint8_t* __restrict__ w1, int32_t r1, int32_t rb1, float* __restrict__ y1, int32_t ys1,
    int32_t cols, const float* __restrict__ x_f32, int32_t m_off, int32_t m_cnt, float scale,
    uint8_t p6_act0 = 0u, uint8_t p6_bo0 = 0u, float us2_0 = 0.0f,
    uint8_t p6_act1 = 0u, uint8_t p6_bo1 = 0u, float us2_1 = 0.0f) {
  static_assert(W == 8, "k_gemm_dual_nvfp4_f32 expects W=8 (256 threads)");

  const int tid    = threadIdx.x;
  const int wid    = tid >> 5;
  const int lane   = tid & 31;
  const int nb16   = cols >> 4;
  const int cols4  = cols >> 2;
  const int q_rb   = cols >> 1;
  const int s6_rb  = nvfp4_p6_s6_row_bytes(cols);
  const int sc_off = nvfp4_scale_off(cols);
  const int s2_off = nvfp4_s2_off(cols);
  const int tot_r  = r0 + r1;
  const float4* x4 = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(m_off) * cols);

  auto resolve_row = [&](int gr, bool& vr, const uint8_t*& rp, const uint32_t*& s6p,
                         uint8_t& p6a, uint8_t& p6b, float& s2v, float*& yp, int32_t& ys, int& lr) {
    vr = (gr < tot_r);
    if (!vr) { rp = nullptr; s6p = nullptr; p6a = 0u; p6b = 0u; s2v = 0.0f; yp = y0; ys = ys0; lr = 0; return; }
    const bool is_1 = (gr >= r0);
    lr = is_1 ? (gr - r0) : gr;
    p6a = is_1 ? p6_act1 : p6_act0;
    p6b = is_1 ? p6_bo1 : p6_bo0;
    const uint8_t* wb = is_1 ? w1 : w0;
    const int32_t mr  = is_1 ? r1 : r0;
    const int32_t mrb = is_1 ? rb1 : rb0;
    if (p6a) {
      rp  = wb + static_cast<size_t>(lr) * q_rb;
      s6p = reinterpret_cast<const uint32_t*>(wb + static_cast<size_t>(mr) * q_rb + static_cast<size_t>(lr) * s6_rb);
      s2v = (is_1 ? us2_1 : us2_0) * scale;
    } else {
      rp  = wb + static_cast<size_t>(lr) * mrb;
      s6p = nullptr;
      s2v = __ldg(reinterpret_cast<const float*>(rp + s2_off)) * scale;
    }
    yp = is_1 ? y1 : y0;
    ys = is_1 ? ys1 : ys0;
  };

  if constexpr (BM == 1) {
    auto resolve_row_ptr = [&](int gr, bool& vr, const uint8_t*& rp, const uint32_t*& s6p,
                               uint8_t& p6a, uint8_t& p6b) {
      vr = (gr < tot_r);
      if (!vr) { rp = nullptr; s6p = nullptr; p6a = 0u; p6b = 0u; return; }
      const bool is_1 = (gr >= r0);
      const int lr = is_1 ? (gr - r0) : gr;
      p6a = is_1 ? p6_act1 : p6_act0;
      p6b = is_1 ? p6_bo1 : p6_bo0;
      const uint8_t* wb = is_1 ? w1 : w0;
      const int32_t mr  = is_1 ? r1 : r0;
      const int32_t mrb = is_1 ? rb1 : rb0;
      if (p6a) {
        rp  = wb + static_cast<size_t>(lr) * q_rb;
        s6p = reinterpret_cast<const uint32_t*>(wb + static_cast<size_t>(mr) * q_rb + static_cast<size_t>(lr) * s6_rb);
      } else {
        rp  = wb + static_cast<size_t>(lr) * mrb;
        s6p = nullptr;
      }
    };
    bool v0, v1;
    const uint8_t *rp0, *rp1;
    const uint32_t *s6_0, *s6_1;
    uint8_t p6a0, p6b0, p6a1, p6b1;
    const int base_gr = blockIdx.x * 16 + wid;
    resolve_row_ptr(base_gr + 0, v0, rp0, s6_0, p6a0, p6b0);
    resolve_row_ptr(base_gr + 8, v1, rp1, s6_1, p6a1, p6b1);
    float acc0 = 0.0f, acc1 = 0.0f;

    __shared__ float s_x_full[5][16][33];
    auto accum_smem_row_b1 = [&](const uint8_t* rp, const uint32_t* s6p, uint8_t p6a, uint8_t p6b,
                                 int k_blk, int tx, float& acc) {
      const uint2 qw = ldg_cs_u2(reinterpret_cast<const uint2*>(rp + (k_blk << 3)));
      const float bs = fp8_e4m3_to_fp32(p6a ? nvfp4_p6_get_u8_ldg(s6p, k_blk, p6b) : ldg_cs_u8(rp + sc_off + k_blk));
      float dot = 0.0f;
      #pragma unroll
      for (int bi = 0; bi < 4; ++bi) {
        const float2 wi = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.x >> (bi << 3)));
        dot = (bi == 0)
            ? fmaf(wi.y, s_x_full[tx][1][lane], wi.x * s_x_full[tx][0][lane])
            : fmaf(wi.y, s_x_full[tx][bi * 2 + 1][lane], fmaf(wi.x, s_x_full[tx][bi * 2][lane], dot));
      }
      #pragma unroll
      for (int bi = 0; bi < 4; ++bi) {
        const float2 wi = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.y >> (bi << 3)));
        dot = fmaf(wi.y, s_x_full[tx][8 + bi * 2 + 1][lane], fmaf(wi.x, s_x_full[tx][8 + bi * 2][lane], dot));
      }
      acc = fmaf(dot, bs, acc);
    };
    if (cols <= 2560) {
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
      __syncthreads();
      const int n_tiles = (nb16 + 31) >> 5;
      for (int t = 0; t < n_tiles; ++t) {
        const int k_blk = (t << 5) + lane;
        if (k_blk < nb16) {
          if (v0) accum_smem_row_b1(rp0, s6_0, p6a0, p6b0, k_blk, t, acc0);
          if (v1) accum_smem_row_b1(rp1, s6_1, p6a1, p6b1, k_blk, t, acc1);
        }
      }
    } else {
      const int s_lane = tid >> 2;
      const int s_q4   = (tid & 3) << 2;
      for (int k_tile = 0; k_tile < nb16; k_tile += 32) {
        if (tid < 128) {
          const int elem_off = (k_tile << 4) + (tid << 2);
          if (elem_off < cols) {
            const float4 xv = __ldg(x4 + (elem_off >> 2));
            s_x_full[0][s_q4 + 0][s_lane] = xv.x;
            s_x_full[0][s_q4 + 1][s_lane] = xv.y;
            s_x_full[0][s_q4 + 2][s_lane] = xv.z;
            s_x_full[0][s_q4 + 3][s_lane] = xv.w;
          }
        }
        __syncthreads();
        const int k_blk = k_tile + lane;
        if (k_blk < nb16) {
          if (v0) accum_smem_row_b1(rp0, s6_0, p6a0, p6b0, k_blk, 0, acc0);
          if (v1) accum_smem_row_b1(rp1, s6_1, p6a1, p6b1, k_blk, 0, acc1);
        }
        if (k_tile + 32 < nb16) __syncthreads();
      }
    }
    const float o0 = warp_reduce_sum(acc0);
    const float o1 = warp_reduce_sum(acc1);
    if (lane == 0 && m_cnt > 0) {
      if (v0) {
        const bool is_1 = (base_gr >= r0);
        const int lr = is_1 ? (base_gr - r0) : base_gr;
        const float s2v = (is_1 ? p6_act1 : p6_act0) ? ((is_1 ? us2_1 : us2_0) * scale)
                                                      : (__ldg(reinterpret_cast<const float*>(rp0 + s2_off)) * scale);
        (is_1 ? y1 : y0)[static_cast<size_t>(m_off) * (is_1 ? ys1 : ys0) + lr] = o0 * s2v;
      }
      if (v1) {
        const int gr1 = base_gr + 8;
        const bool is_1 = (gr1 >= r0);
        const int lr = is_1 ? (gr1 - r0) : gr1;
        const float s2v = (is_1 ? p6_act1 : p6_act0) ? ((is_1 ? us2_1 : us2_0) * scale)
                                                      : (__ldg(reinterpret_cast<const float*>(rp1 + s2_off)) * scale);
        (is_1 ? y1 : y0)[static_cast<size_t>(m_off) * (is_1 ? ys1 : ys0) + lr] = o1 * s2v;
      }
    }
    return;
  }

  __shared__ float s_x[BM][16][33];
  const int t128   = tid & 127;
  const int s_lane = t128 >> 2;
  const int s_q4   = (t128 & 3) << 2;

  if constexpr (BM <= 5) {
    auto resolve_row_ptr = [&](int gr, bool& vr, const uint8_t*& rp, const uint32_t*& s6p,
                               uint8_t& p6a, uint8_t& p6b) {
      vr = (gr < tot_r);
      if (!vr) { rp = nullptr; s6p = nullptr; p6a = 0u; p6b = 0u; return; }
      const bool is_1 = (gr >= r0);
      const int lr = is_1 ? (gr - r0) : gr;
      p6a = is_1 ? p6_act1 : p6_act0;
      p6b = is_1 ? p6_bo1 : p6_bo0;
      const uint8_t* wb = is_1 ? w1 : w0;
      const int32_t mr  = is_1 ? r1 : r0;
      const int32_t mrb = is_1 ? rb1 : rb0;
      if (p6a) {
        rp  = wb + static_cast<size_t>(lr) * q_rb;
        s6p = reinterpret_cast<const uint32_t*>(wb + static_cast<size_t>(mr) * q_rb + static_cast<size_t>(lr) * s6_rb);
      } else {
        rp  = wb + static_cast<size_t>(lr) * mrb;
        s6p = nullptr;
      }
    };
    bool v0, v1;
    const uint8_t *rp0, *rp1;
    const uint32_t *s6_0, *s6_1;
    uint8_t p6a0, p6b0, p6a1, p6b1;
    const int base_gr = blockIdx.x * 16 + wid;
    resolve_row_ptr(base_gr + 0, v0, rp0, s6_0, p6a0, p6b0);
    resolve_row_ptr(base_gr + 8, v1, rp1, s6_1, p6a1, p6b1);
    float acc0[BM], acc1[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    auto accum_row_bm = [&](const uint8_t* rp, const uint32_t* s6p, uint8_t p6a, uint8_t p6b,
                            int k_blk, float (&acc)[BM]) {
      const uint2 qw = __ldg(reinterpret_cast<const uint2*>(rp + (k_blk << 3)));
      const float bs = fp8_e4m3_to_fp32(p6a ? nvfp4_p6_get_u8_ldg(s6p, k_blk, p6b) : __ldg(rp + sc_off + k_blk));
      float dot[BM];
      #pragma unroll
      for (int bi = 0; bi < 4; ++bi) {
        const float2 wi = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.x >> (bi << 3)));
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          dot[m] = (bi == 0)
              ? fmaf(wi.y, s_x[m][1][lane], wi.x * s_x[m][0][lane])
              : fmaf(wi.y, s_x[m][bi * 2 + 1][lane], fmaf(wi.x, s_x[m][bi * 2][lane], dot[m]));
        }
      }
      #pragma unroll
      for (int bi = 0; bi < 4; ++bi) {
        const float2 wi = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.y >> (bi << 3)));
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          dot[m] = fmaf(wi.y, s_x[m][8 + bi * 2 + 1][lane], fmaf(wi.x, s_x[m][8 + bi * 2][lane], dot[m]));
        }
      }
      #pragma unroll
      for (int m = 0; m < BM; ++m) acc[m] = fmaf(dot[m], bs, acc[m]);
    };

    for (int k_tile = 0; k_tile < nb16; k_tile += 32) {
      const int elem_off = (k_tile << 4) + (t128 << 2);
      const bool x_ok = (elem_off < cols);
      #pragma unroll
      for (int m = (tid >> 7); m < BM; m += 2) {
        if (m < m_cnt && x_ok) {
          const float4 xv = __ldg(x4 + static_cast<size_t>(m) * cols4 + (elem_off >> 2));
          s_x[m][s_q4 + 0][s_lane] = xv.x;
          s_x[m][s_q4 + 1][s_lane] = xv.y;
          s_x[m][s_q4 + 2][s_lane] = xv.z;
          s_x[m][s_q4 + 3][s_lane] = xv.w;
        }
      }
      __syncthreads();
      const int k_blk = k_tile + lane;
      if (k_blk < nb16) {
        if (v0) accum_row_bm(rp0, s6_0, p6a0, p6b0, k_blk, acc0);
        if (v1) accum_row_bm(rp1, s6_1, p6a1, p6b1, k_blk, acc1);
      }
      if (k_tile + 32 < nb16) __syncthreads();
    }
    if (v0) {
      const bool is_1 = (base_gr >= r0);
      const int lr = is_1 ? (base_gr - r0) : base_gr;
      const float s2_0 = (is_1 ? p6_act1 : p6_act0) ? ((is_1 ? us2_1 : us2_0) * scale)
                                                     : (__ldg(reinterpret_cast<const float*>(rp0 + s2_off)) * scale);
      float* yp0 = is_1 ? y1 : y0;
      const int32_t ys_0 = is_1 ? ys1 : ys0;
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        const float v = warp_reduce_sum(acc0[m]);
        if (lane == 0 && m < m_cnt) yp0[static_cast<size_t>(m_off + m) * ys_0 + lr] = v * s2_0;
      }
    }
    if (v1) {
      const int gr1 = base_gr + 8;
      const bool is_1 = (gr1 >= r0);
      const int lr = is_1 ? (gr1 - r0) : gr1;
      const float s2_1 = (is_1 ? p6_act1 : p6_act0) ? ((is_1 ? us2_1 : us2_0) * scale)
                                                     : (__ldg(reinterpret_cast<const float*>(rp1 + s2_off)) * scale);
      float* yp1 = is_1 ? y1 : y0;
      const int32_t ys_1 = is_1 ? ys1 : ys0;
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        const float v = warp_reduce_sum(acc1[m]);
        if (lane == 0 && m < m_cnt) yp1[static_cast<size_t>(m_off + m) * ys_1 + lr] = v * s2_1;
      }
    }
    return;
  }

  bool valid_r;
  const uint8_t* row_ptr;
  const uint32_t* s6_r;
  uint8_t p6a, p6b;
  float s2;
  float* yp;
  int32_t ys;
  int lr;
  resolve_row(blockIdx.x * 8 + wid, valid_r, row_ptr, s6_r, p6a, p6b, s2, yp, ys, lr);
  const uint8_t* sc_ptr = (valid_r && !p6a) ? (row_ptr + sc_off) : nullptr;

  float acc[BM];
  #pragma unroll
  for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

  for (int k_tile = 0; k_tile < nb16; k_tile += 32) {
    const int elem_off = (k_tile << 4) + (t128 << 2);
    const bool x_ok = (elem_off < cols);
    #pragma unroll
    for (int m = (tid >> 7); m < BM; m += 2) {
      if (m < m_cnt && x_ok) {
        const float4 xv = __ldg(x4 + static_cast<size_t>(m) * cols4 + (elem_off >> 2));
        s_x[m][s_q4 + 0][s_lane] = xv.x;
        s_x[m][s_q4 + 1][s_lane] = xv.y;
        s_x[m][s_q4 + 2][s_lane] = xv.z;
        s_x[m][s_q4 + 3][s_lane] = xv.w;
      }
    }
    __syncthreads();

    const int k_blk = k_tile + lane;
    if (valid_r && k_blk < nb16) {
      const uint2 qw = __ldg(reinterpret_cast<const uint2*>(row_ptr + (k_blk << 3)));
      const float bs = fp8_e4m3_to_fp32(p6a ? nvfp4_p6_get_u8_ldg(s6_r, k_blk, p6b) : __ldg(sc_ptr + k_blk));
      const float2 w0_ = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.x));
      const float2 w1_ = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.x >> 8));
      const float2 w2_ = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.x >> 16));
      const float2 w3_ = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.x >> 24));
      const float2 w4_ = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.y));
      const float2 w5_ = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.y >> 8));
      const float2 w6_ = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.y >> 16));
      const float2 w7_ = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.y >> 24));
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        float dot = w0_.x * s_x[m][0][lane];
        dot = fmaf(w0_.y, s_x[m][1][lane], dot);
        dot = fmaf(w1_.x, s_x[m][2][lane], dot);
        dot = fmaf(w1_.y, s_x[m][3][lane], dot);
        dot = fmaf(w2_.x, s_x[m][4][lane], dot);
        dot = fmaf(w2_.y, s_x[m][5][lane], dot);
        dot = fmaf(w3_.x, s_x[m][6][lane], dot);
        dot = fmaf(w3_.y, s_x[m][7][lane], dot);
        dot = fmaf(w4_.x, s_x[m][8][lane], dot);
        dot = fmaf(w4_.y, s_x[m][9][lane], dot);
        dot = fmaf(w5_.x, s_x[m][10][lane], dot);
        dot = fmaf(w5_.y, s_x[m][11][lane], dot);
        dot = fmaf(w6_.x, s_x[m][12][lane], dot);
        dot = fmaf(w6_.y, s_x[m][13][lane], dot);
        dot = fmaf(w7_.x, s_x[m][14][lane], dot);
        dot = fmaf(w7_.y, s_x[m][15][lane], dot);
        acc[m] = fmaf(dot, bs, acc[m]);
      }
    }
    if (k_tile + 32 < nb16) __syncthreads();
  }

  if (valid_r) {
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      const float v = warp_reduce_sum(acc[m]);
      if (lane == 0 && m < m_cnt) {
        yp[static_cast<size_t>(m_off + m) * ys + lr] = v * s2;
      }
    }
  }
}

// Fused Shared-Expert NVFP4 Gate||Up + SwiGLU + Optional Fused shexp_gate_scalar
// 1 warp computes BOTH Gate & Up for 1 row (8 rows/CTA -> 2x fewer CTAs, 2x DRAM MLP, 0 s_up barrier, 1-barrier BM=1!)
template <int BM>
__global__ __launch_bounds__(256, (BM == 1) ? 4 : ((BM == 2) ? 3 : ((BM <= 4) ? 2 : 1)))
void k_shexp_gu_nvfp4_f32(
    const uint8_t* __restrict__ gate_ptr, int32_t gate_rb,
    const uint8_t* __restrict__ up_ptr,   int32_t up_rb,
    int32_t inter, int32_t cols,
    const float* __restrict__ x_f32, int32_t m_off, int32_t m_cnt,
    float* __restrict__ out_act_f32,
    const float* __restrict__ shexp_gate_w, float* __restrict__ shexp_gate_s,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    uint8_t gate_p6 = 0u, uint8_t gate_bo = 0u, float gate_us2 = 0.0f,
    uint8_t up_p6 = 0u,   uint8_t up_bo = 0u,   float up_us2 = 0.0f) {
  const int n_gu_blocks = (inter + 7) >> 3;
  if (blockIdx.x == n_gu_blocks) {
    if (!shexp_gate_w || !shexp_gate_s) return;
    const int h4 = cols >> 2;
    const float4* w4 = reinterpret_cast<const float4*>(shexp_gate_w);
    const float4* x4 = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(m_off) * cols);
    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;
    for (int i = threadIdx.x; i < h4; i += 256) {
      const float4 wv = __ldg(w4 + i);
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (m < m_cnt) {
          const float4 xv = __ldg(x4 + static_cast<size_t>(m) * h4 + i);
          acc[m] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[m]))));
        }
      }
    }
    __shared__ float smem[BM][8];
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      const float v = warp_reduce_sum(acc[m]);
      if (lane == 0) smem[m][wid] = v;
    }
    __syncthreads();
    if (threadIdx.x < m_cnt) {
      const int m = threadIdx.x;
      const float tot = smem[m][0] + smem[m][1] + smem[m][2] + smem[m][3] +
                        smem[m][4] + smem[m][5] + smem[m][6] + smem[m][7];
      float ex = 0.0f, tl = 0.0f;
      shexp_gate_s[m_off + m] = eval_sigmoid(is_neutr, tbl, tot, &ex, &tl);
      if (is_neutr) {
        if (ex != 0.0f) atomicAdd(d_ex + CH_MOE_MLP, ex);
        if (tl != 0.0f) atomicAdd(d_tl + CH_MOE_MLP, tl);
      }
    }
    return;
  }

  const int tid    = threadIdx.x;
  const int wid    = tid >> 5;
  const int lane   = tid & 31;
  const int r      = blockIdx.x * 8 + wid;
  const bool valid_r = (r < inter);
  const int q_rb   = cols >> 1;
  const int s6_rb  = nvfp4_p6_s6_row_bytes(cols);
  const int sc_off = nvfp4_scale_off(cols);
  const int s2_off = nvfp4_s2_off(cols);
  const uint8_t* gp = valid_r ? (gate_ptr + static_cast<size_t>(r) * (gate_p6 ? q_rb : gate_rb)) : nullptr;
  const uint8_t* up = valid_r ? (up_ptr   + static_cast<size_t>(r) * (up_p6   ? q_rb : up_rb))   : nullptr;
  const uint32_t* gs6 = (valid_r && gate_p6)
      ? reinterpret_cast<const uint32_t*>(gate_ptr + static_cast<size_t>(inter) * q_rb + static_cast<size_t>(r) * s6_rb) : nullptr;
  const uint32_t* us6 = (valid_r && up_p6)
      ? reinterpret_cast<const uint32_t*>(up_ptr   + static_cast<size_t>(inter) * q_rb + static_cast<size_t>(r) * s6_rb) : nullptr;

  const int nb16   = cols >> 4;
  const int cols4  = cols >> 2;
  const float4* x4 = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(m_off) * cols);

  if constexpr (BM == 1) {
    const float gs2 = valid_r ? (gate_p6 ? gate_us2 : __ldg(reinterpret_cast<const float*>(gp + s2_off))) : 0.0f;
    const float us2 = valid_r ? (up_p6   ? up_us2   : __ldg(reinterpret_cast<const float*>(up + s2_off))) : 0.0f;
    __shared__ float s_x_full[5][16][33];
    float acc_g = 0.0f, acc_u = 0.0f;
    if (cols <= 2560) {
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
      __syncthreads();
      const int n_tiles = (nb16 + 31) >> 5;
      for (int t = 0; t < n_tiles; ++t) {
        const int k_blk = (t << 5) + lane;
        if (valid_r && k_blk < nb16) {
          const uint2 qwg = __ldg(reinterpret_cast<const uint2*>(gp + (k_blk << 3)));
          const uint2 qwu = __ldg(reinterpret_cast<const uint2*>(up + (k_blk << 3)));
          const float bsg = nvfp4_fp8_sc_f32_fast(gate_p6 ? nvfp4_p6_get_u8_ldg(gs6, k_blk, gate_bo) : __ldg(gp + sc_off + k_blk));
          const float bsu = nvfp4_fp8_sc_f32_fast(up_p6   ? nvfp4_p6_get_u8_ldg(us6, k_blk, up_bo)   : __ldg(up + sc_off + k_blk));
          float xv[16];
          #pragma unroll
          for (int q = 0; q < 16; ++q) xv[q] = s_x_full[t][q][lane];
          acc_g = fmaf(dot_nvfp4_u2_f16(qwg, xv), bsg, acc_g);
          acc_u = fmaf(dot_nvfp4_u2_f16(qwu, xv), bsu, acc_u);
        }
      }
    } else {
      const int s_lane = tid >> 2;
      const int s_q4   = (tid & 3) << 2;
      for (int k_tile = 0; k_tile < nb16; k_tile += 32) {
        if (tid < 128) {
          const int elem_off = (k_tile << 4) + (tid << 2);
          if (elem_off < cols) {
            const float4 xv = __ldg(x4 + (elem_off >> 2));
            s_x_full[0][s_q4 + 0][s_lane] = xv.x;
            s_x_full[0][s_q4 + 1][s_lane] = xv.y;
            s_x_full[0][s_q4 + 2][s_lane] = xv.z;
            s_x_full[0][s_q4 + 3][s_lane] = xv.w;
          }
        }
        __syncthreads();
        const int k_blk = k_tile + lane;
        if (valid_r && k_blk < nb16) {
          const uint2 qwg = __ldg(reinterpret_cast<const uint2*>(gp + (k_blk << 3)));
          const uint2 qwu = __ldg(reinterpret_cast<const uint2*>(up + (k_blk << 3)));
          const float bsg = nvfp4_fp8_sc_f32_fast(gate_p6 ? nvfp4_p6_get_u8_ldg(gs6, k_blk, gate_bo) : __ldg(gp + sc_off + k_blk));
          const float bsu = nvfp4_fp8_sc_f32_fast(up_p6   ? nvfp4_p6_get_u8_ldg(us6, k_blk, up_bo)   : __ldg(up + sc_off + k_blk));
          float xv[16];
          #pragma unroll
          for (int q = 0; q < 16; ++q) xv[q] = s_x_full[0][q][lane];
          acc_g = fmaf(dot_nvfp4_u2_f16(qwg, xv), bsg, acc_g);
          acc_u = fmaf(dot_nvfp4_u2_f16(qwu, xv), bsu, acc_u);
        }
        if (k_tile + 32 < nb16) __syncthreads();
      }
    }
    const float gv = warp_reduce_sum(acc_g) * gs2;
    const float uv = warp_reduce_sum(acc_u) * us2;
    float ex = 0.0f, tl = 0.0f;
    if (lane == 0 && valid_r && m_cnt > 0) {
      out_act_f32[static_cast<size_t>(m_off) * inter + r] = eval_silu(is_neutr, tbl, gv, &ex, &tl) * uv;
    }
    if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_MOE_MLP);
    return;
  }

  __shared__ float s_x[BM][16][33];
  __shared__ float s_gv[8][BM];
  __shared__ float s_uv[8][BM];
  const int t128   = tid & 127;
  const int s_lane = t128 >> 2;
  const int s_q4   = (t128 & 3) << 2;
  float acc_g[BM], acc_u[BM];
  #pragma unroll
  for (int m = 0; m < BM; ++m) { acc_g[m] = 0.0f; acc_u[m] = 0.0f; }

  for (int k_tile = 0; k_tile < nb16; k_tile += 32) {
    const int elem_off = (k_tile << 4) + (t128 << 2);
    const bool x_ok = (elem_off < cols);
    #pragma unroll
    for (int m = (tid >> 7); m < BM; m += 2) {
      if (m < m_cnt && x_ok) {
        const float4 xv = __ldg(x4 + static_cast<size_t>(m) * cols4 + (elem_off >> 2));
        s_x[m][s_q4 + 0][s_lane] = xv.x;
        s_x[m][s_q4 + 1][s_lane] = xv.y;
        s_x[m][s_q4 + 2][s_lane] = xv.z;
        s_x[m][s_q4 + 3][s_lane] = xv.w;
      }
    }
    __syncthreads();
    const int k_blk = k_tile + lane;
    if (valid_r && k_blk < nb16) {
      const uint2 qwg = __ldg(reinterpret_cast<const uint2*>(gp + (k_blk << 3)));
      const uint2 qwu = __ldg(reinterpret_cast<const uint2*>(up + (k_blk << 3)));
      const uint8_t scg = gate_p6 ? nvfp4_p6_get_u8_ldg(gs6, k_blk, gate_bo) : __ldg(gp + sc_off + k_blk);
      const uint8_t scu = up_p6   ? nvfp4_p6_get_u8_ldg(us6, k_blk, up_bo)   : __ldg(up + sc_off + k_blk);
      auto accum_4q = [&](uint2 qw, uint8_t sc_b, float (&acc)[BM]) {
        float dot[BM];
        {
          const float2 w0 = nvfp4_f2_fast(static_cast<uint8_t>(qw.x));
          const float2 w1 = nvfp4_f2_fast(static_cast<uint8_t>(qw.x >> 8));
          #pragma unroll
          for (int m = 0; m < BM; ++m) {
            float d = w0.x * s_x[m][0][lane];
            d = fmaf(w0.y, s_x[m][1][lane], d);
            d = fmaf(w1.x, s_x[m][2][lane], d);
            d = fmaf(w1.y, s_x[m][3][lane], d);
            dot[m] = d;
          }
        }
        {
          const float2 w2 = nvfp4_f2_fast(static_cast<uint8_t>(qw.x >> 16));
          const float2 w3 = nvfp4_f2_fast(static_cast<uint8_t>(qw.x >> 24));
          #pragma unroll
          for (int m = 0; m < BM; ++m) {
            float d = dot[m];
            d = fmaf(w2.x, s_x[m][4][lane], d);
            d = fmaf(w2.y, s_x[m][5][lane], d);
            d = fmaf(w3.x, s_x[m][6][lane], d);
            d = fmaf(w3.y, s_x[m][7][lane], d);
            dot[m] = d;
          }
        }
        {
          const float2 w4 = nvfp4_f2_fast(static_cast<uint8_t>(qw.y));
          const float2 w5 = nvfp4_f2_fast(static_cast<uint8_t>(qw.y >> 8));
          #pragma unroll
          for (int m = 0; m < BM; ++m) {
            float d = dot[m];
            d = fmaf(w4.x, s_x[m][8][lane], d);
            d = fmaf(w4.y, s_x[m][9][lane], d);
            d = fmaf(w5.x, s_x[m][10][lane], d);
            d = fmaf(w5.y, s_x[m][11][lane], d);
            dot[m] = d;
          }
        }
        {
          const float bs = nvfp4_fp8_sc_f32_fast(sc_b);
          const float2 w6 = nvfp4_f2_fast(static_cast<uint8_t>(qw.y >> 16));
          const float2 w7 = nvfp4_f2_fast(static_cast<uint8_t>(qw.y >> 24));
          #pragma unroll
          for (int m = 0; m < BM; ++m) {
            float d = dot[m];
            d = fmaf(w6.x, s_x[m][12][lane], d);
            d = fmaf(w6.y, s_x[m][13][lane], d);
            d = fmaf(w7.x, s_x[m][14][lane], d);
            d = fmaf(w7.y, s_x[m][15][lane], d);
            acc[m] = fmaf(d, bs, acc[m]);
          }
        }
      };
      accum_4q(qwg, scg, acc_g);
      accum_4q(qwu, scu, acc_u);
    }
    if (k_tile + 32 < nb16) __syncthreads();
  }

  const float gs2 = valid_r ? (gate_p6 ? gate_us2 : __ldg(reinterpret_cast<const float*>(gp + s2_off))) : 0.0f;
  const float us2 = valid_r ? (up_p6   ? up_us2   : __ldg(reinterpret_cast<const float*>(up + s2_off))) : 0.0f;
  #pragma unroll
  for (int m = 0; m < BM; ++m) {
    const float gv = warp_reduce_sum(acc_g[m]) * gs2;
    const float uv = warp_reduce_sum(acc_u[m]) * us2;
    if (lane == 0) {
      s_gv[wid][m] = gv;
      s_uv[wid][m] = uv;
    }
  }
  float ex = 0.0f, tl = 0.0f;
  if (lane == 0 && valid_r) {
    const int lim = min(BM, m_cnt);
    #pragma unroll 1
    for (int m = 0; m < lim; ++m) {
      out_act_f32[static_cast<size_t>(m_off + m) * inter + r] =
          eval_silu(is_neutr, tbl, s_gv[wid][m], &ex, &tl) * s_uv[wid][m];
    }
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_MOE_MLP);
}

// Single-token (M=1) NVFP4 Sparse MoE Gate||Up + SwiGLU
// 256 thr = 8 warps x 1 row/warp Gate+Up = 8 rows/CTA (48 regs -> 4 CTAs/SM, 2x DRAM MLP, 1-barrier full s_x for hidden<=2560, 0 s_up!)
__global__ __launch_bounds__(256, 4)
void k_moe_gate_up_swiglu_nvfp4_m1(
    const uint8_t* __restrict__ gate_base, int32_t gate_rb, int64_t gate_exp_bytes,
    const uint8_t* __restrict__ up_base,   int32_t up_rb,   int64_t up_exp_bytes,
    const uint8_t* const* __restrict__ slot_gate_ptrs,
    const uint8_t* const* __restrict__ slot_up_ptrs,
    const int32_t* __restrict__ sel_ids, const int32_t* __restrict__ subset_k,
    int32_t inter, int32_t hidden,
    const float* __restrict__ x_f32, float* __restrict__ act_f32,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl) {
  __shared__ float s_x_full[5][16][33];  // 10,560 B -> single barrier for hidden<=2560!

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int r    = blockIdx.x * 8 + wid;
  const bool vr  = (r < inter);
  const int k    = subset_k ? subset_k[blockIdx.y] : static_cast<int>(blockIdx.y);
  const int eid  = slot_gate_ptrs ? 0 : sel_ids[k];
  if (eid < 0) return;
  const uint8_t* g_exp = slot_gate_ptrs ? slot_gate_ptrs[k] : (gate_base + static_cast<size_t>(eid) * gate_exp_bytes);
  const uint8_t* u_exp = slot_up_ptrs   ? slot_up_ptrs[k]   : (up_base   + static_cast<size_t>(eid) * up_exp_bytes);
  const int sc_off = nvfp4_scale_off(hidden);
  const int s2_off = nvfp4_s2_off(hidden);
  const uint8_t* gp = vr ? (g_exp + static_cast<size_t>(r) * gate_rb) : nullptr;
  const uint8_t* up = vr ? (u_exp + static_cast<size_t>(r) * up_rb)   : nullptr;
  const float gs2 = vr ? __ldg(reinterpret_cast<const float*>(gp + s2_off)) : 0.0f;
  const float us2 = vr ? __ldg(reinterpret_cast<const float*>(up + s2_off)) : 0.0f;

  float acc_g = 0.0f, acc_u = 0.0f;
  const int nb16   = hidden >> 4;
  const int cols4  = hidden >> 2;
  const float4* x4 = reinterpret_cast<const float4*>(x_f32);

  if (hidden <= 2560) {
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
    __syncthreads();
    const int n_tiles = (nb16 + 31) >> 5;
    for (int t = 0; t < n_tiles; ++t) {
      const int k_blk = (t << 5) + lane;
      if (vr && k_blk < nb16) {
        const uint2 qwg = __ldg(reinterpret_cast<const uint2*>(gp + (k_blk << 3)));
        const uint2 qwu = __ldg(reinterpret_cast<const uint2*>(up + (k_blk << 3)));
        const float bsg = fp8_e4m3_to_fp32(__ldg(gp + sc_off + k_blk));
        const float bsu = fp8_e4m3_to_fp32(__ldg(up + sc_off + k_blk));
        float xv[16];
        #pragma unroll
        for (int q = 0; q < 16; ++q) xv[q] = s_x_full[t][q][lane];
        acc_g = fmaf(dot_nvfp4_u2_f16(qwg, xv), bsg, acc_g);
        acc_u = fmaf(dot_nvfp4_u2_f16(qwu, xv), bsu, acc_u);
      }
    }
  } else {
    const int s_lane = tid >> 2;
    const int s_q4   = (tid & 3) << 2;
    for (int k_tile = 0; k_tile < nb16; k_tile += 32) {
      if (tid < 128) {
        const int elem_off = (k_tile << 4) + (tid << 2);
        if (elem_off < hidden) {
          const float4 xv = __ldg(x4 + (elem_off >> 2));
          s_x_full[0][s_q4 + 0][s_lane] = xv.x;
          s_x_full[0][s_q4 + 1][s_lane] = xv.y;
          s_x_full[0][s_q4 + 2][s_lane] = xv.z;
          s_x_full[0][s_q4 + 3][s_lane] = xv.w;
        }
      }
      __syncthreads();
      const int k_blk = k_tile + lane;
      if (vr && k_blk < nb16) {
        const uint2 qwg = __ldg(reinterpret_cast<const uint2*>(gp + (k_blk << 3)));
        const uint2 qwu = __ldg(reinterpret_cast<const uint2*>(up + (k_blk << 3)));
        const float bsg = fp8_e4m3_to_fp32(__ldg(gp + sc_off + k_blk));
        const float bsu = fp8_e4m3_to_fp32(__ldg(up + sc_off + k_blk));
        float xv[16];
        #pragma unroll
        for (int q = 0; q < 16; ++q) xv[q] = s_x_full[0][q][lane];
        acc_g = fmaf(dot_nvfp4_u2_f16(qwg, xv), bsg, acc_g);
        acc_u = fmaf(dot_nvfp4_u2_f16(qwu, xv), bsu, acc_u);
      }
      if (k_tile + 32 < nb16) __syncthreads();
    }
  }

  const float gv = warp_reduce_sum(acc_g) * gs2;
  const float uv = warp_reduce_sum(acc_u) * us2;
  float ex = 0.0f, tl = 0.0f;
  if (lane == 0 && vr) {
    act_f32[static_cast<size_t>(k) * inter + r] = eval_silu(is_neutr, tbl, gv, &ex, &tl) * uv;
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_MOE_MLP);
}

// Single-token (M=1) NVFP4 Sparse MoE Down Projection (256 thr, single-barrier 64 rows/CTA = 4 rows/half-warp for inter<=768!)
__global__ __launch_bounds__(256)
void k_moe_down_proj_nvfp4_m1(
    const uint8_t* __restrict__ down_base, int32_t down_rb, int64_t down_exp_bytes,
    const uint8_t* const* __restrict__ slot_down_ptrs,
    const int32_t* __restrict__ sel_ids, const int32_t* __restrict__ subset_k,
    int32_t hidden, int32_t inter,
    const float* __restrict__ act_f32, float* __restrict__ moe_down_tmp) {
  const int tid    = threadIdx.x;
  const int k      = subset_k ? subset_k[blockIdx.y] : static_cast<int>(blockIdx.y);
  const int eid    = slot_down_ptrs ? 0 : sel_ids[k];
  if (eid < 0) return;
  const int hw     = tid >> 4;   // 0..15
  const int lane16 = tid & 15;   // 0..15 (16 x uint2 = 128B full L2 cache line!)
  const uint8_t* d_exp = slot_down_ptrs ? slot_down_ptrs[k] : (down_base + static_cast<size_t>(eid) * down_exp_bytes);
  const int nb16   = inter >> 4;
  const int sc_off = nvfp4_scale_off(inter);
  const int s2_off = nvfp4_s2_off(inter);
  const float4* x4 = reinterpret_cast<const float4*>(act_f32 + static_cast<size_t>(k) * inter);

  if (inter <= 768) {
    __shared__ float s_xa[3][16][17];
    const int inter4 = inter >> 2;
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
    __syncthreads();

    const int r0 = blockIdx.x * 64 + hw;
    const int r1 = r0 + 16;
    const int r2 = r0 + 32;
    const int r3 = r0 + 48;
    const bool v0 = (r0 < hidden), v1 = (r1 < hidden), v2 = (r2 < hidden), v3 = (r3 < hidden);
    const uint8_t* rp0 = v0 ? (d_exp + static_cast<size_t>(r0) * down_rb) : nullptr;
    const uint8_t* rp1 = v1 ? (d_exp + static_cast<size_t>(r1) * down_rb) : nullptr;
    const uint8_t* rp2 = v2 ? (d_exp + static_cast<size_t>(r2) * down_rb) : nullptr;
    const uint8_t* rp3 = v3 ? (d_exp + static_cast<size_t>(r3) * down_rb) : nullptr;
    const float s2_0 = v0 ? __ldg(reinterpret_cast<const float*>(rp0 + s2_off)) : 0.0f;
    const float s2_1 = v1 ? __ldg(reinterpret_cast<const float*>(rp1 + s2_off)) : 0.0f;
    const float s2_2 = v2 ? __ldg(reinterpret_cast<const float*>(rp2 + s2_off)) : 0.0f;
    const float s2_3 = v3 ? __ldg(reinterpret_cast<const float*>(rp3 + s2_off)) : 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    #pragma unroll
    for (int t_idx = 0; t_idx < 3; ++t_idx) {
      const int k_blk = (t_idx << 4) + lane16;
      if (k_blk < nb16) {
        uint2 qw0 = make_uint2(0u, 0u), qw1 = make_uint2(0u, 0u), qw2 = make_uint2(0u, 0u), qw3 = make_uint2(0u, 0u);
        float bs0 = 0.0f, bs1 = 0.0f, bs2 = 0.0f, bs3 = 0.0f;
        if (v0) { qw0 = __ldg(reinterpret_cast<const uint2*>(rp0 + (k_blk << 3))); bs0 = fp8_e4m3_to_fp32(__ldg(rp0 + sc_off + k_blk)); }
        if (v1) { qw1 = __ldg(reinterpret_cast<const uint2*>(rp1 + (k_blk << 3))); bs1 = fp8_e4m3_to_fp32(__ldg(rp1 + sc_off + k_blk)); }
        if (v2) { qw2 = __ldg(reinterpret_cast<const uint2*>(rp2 + (k_blk << 3))); bs2 = fp8_e4m3_to_fp32(__ldg(rp2 + sc_off + k_blk)); }
        if (v3) { qw3 = __ldg(reinterpret_cast<const uint2*>(rp3 + (k_blk << 3))); bs3 = fp8_e4m3_to_fp32(__ldg(rp3 + sc_off + k_blk)); }
        float xv[16];
        #pragma unroll
        for (int q = 0; q < 16; ++q) xv[q] = s_xa[t_idx][q][lane16];
        if (v0) acc0 = fmaf(dot_nvfp4_u2_f16(qw0, xv), bs0, acc0);
        if (v1) acc1 = fmaf(dot_nvfp4_u2_f16(qw1, xv), bs1, acc1);
        if (v2) acc2 = fmaf(dot_nvfp4_u2_f16(qw2, xv), bs2, acc2);
        if (v3) acc3 = fmaf(dot_nvfp4_u2_f16(qw3, xv), bs3, acc3);
      }
    }
    auto red16 = [](float v) {
      v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
      v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
      v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
      v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
      return v;
    };
    acc0 = red16(acc0); acc1 = red16(acc1); acc2 = red16(acc2); acc3 = red16(acc3);
    if (lane16 == 0) {
      const size_t base_out = static_cast<size_t>(k) * hidden;
      if (v0) moe_down_tmp[base_out + r0] = acc0 * s2_0;
      if (v1) moe_down_tmp[base_out + r1] = acc1 * s2_1;
      if (v2) moe_down_tmp[base_out + r2] = acc2 * s2_2;
      if (v3) moe_down_tmp[base_out + r3] = acc3 * s2_3;
    }
    return;
  }

  __shared__ float s_x[16][17];
  const int r = blockIdx.x * 16 + hw;
  const bool valid_r = (r < hidden);
  const uint8_t* row_ptr = valid_r ? (d_exp + static_cast<size_t>(r) * down_rb) : nullptr;
  const uint8_t* sc_ptr  = valid_r ? (row_ptr + sc_off) : nullptr;
  const float s2 = valid_r ? __ldg(reinterpret_cast<const float*>(row_ptr + s2_off)) : 0.0f;

  float acc = 0.0f;
  const int s_lane = tid >> 2;
  const int s_q4   = (tid & 3) << 2;

  for (int k_tile = 0; k_tile < nb16; k_tile += 16) {
    if (tid < 64) {
      const int elem_off = (k_tile << 4) + (tid << 2);
      if (elem_off < inter) {
        const float4 xv = __ldg(x4 + (elem_off >> 2));
        s_x[s_q4 + 0][s_lane] = xv.x;
        s_x[s_q4 + 1][s_lane] = xv.y;
        s_x[s_q4 + 2][s_lane] = xv.z;
        s_x[s_q4 + 3][s_lane] = xv.w;
      }
    }
    __syncthreads();
    const int k_blk = k_tile + lane16;
    if (valid_r && k_blk < nb16) {
      const uint2 qw = __ldg(reinterpret_cast<const uint2*>(row_ptr + (k_blk << 3)));
      const float bs = fp8_e4m3_to_fp32(__ldg(sc_ptr + k_blk));
      const float2 w0 = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.x));
      const float2 w1 = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.x >> 8));
      const float2 w2 = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.x >> 16));
      const float2 w3 = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.x >> 24));
      const float2 w4 = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.y));
      const float2 w5 = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.y >> 8));
      const float2 w6 = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.y >> 16));
      const float2 w7 = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.y >> 24));
      float dot = w0.x * s_x[0][lane16];
      dot = fmaf(w0.y, s_x[1][lane16], dot);
      dot = fmaf(w1.x, s_x[2][lane16], dot);
      dot = fmaf(w1.y, s_x[3][lane16], dot);
      dot = fmaf(w2.x, s_x[4][lane16], dot);
      dot = fmaf(w2.y, s_x[5][lane16], dot);
      dot = fmaf(w3.x, s_x[6][lane16], dot);
      dot = fmaf(w3.y, s_x[7][lane16], dot);
      dot = fmaf(w4.x, s_x[8][lane16], dot);
      dot = fmaf(w4.y, s_x[9][lane16], dot);
      dot = fmaf(w5.x, s_x[10][lane16], dot);
      dot = fmaf(w5.y, s_x[11][lane16], dot);
      dot = fmaf(w6.x, s_x[12][lane16], dot);
      dot = fmaf(w6.y, s_x[13][lane16], dot);
      dot = fmaf(w7.x, s_x[14][lane16], dot);
      dot = fmaf(w7.y, s_x[15][lane16], dot);
      acc = fmaf(dot, bs, acc);
    }
    if (k_tile + 16 < nb16) __syncthreads();
  }

  float v = acc;
  v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
  v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
  v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
  v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
  if (lane16 == 0 && valid_r) moe_down_tmp[static_cast<size_t>(k) * hidden + r] = v * s2;
}

// Grouped Multi-Token NVFP4 MoE Gate||Up + SwiGLU
// 1 warp computes BOTH Gate & Up for 1 row (8 rows/CTA -> 2x fewer CTAs, 2x DRAM MLP, 0 s_up barrier, 1-barrier rem==1!)
// __launch_bounds__(256, 2) lifts register cap to 128 for 0B local-memory spills across sm_86/sm_89/sm_120a/sm_121a.
__global__ __launch_bounds__(256, 2)
void k_moe_gate_up_swiglu_nvfp4_grouped(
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
    int32_t max_cnt = 0) {
  const int g = blockIdx.y;
  if (g >= *d_n_unique) return;
  if (blockIdx.x * 8 >= inter) return;
  const int cnt = grp_cnt[g];
  if (max_cnt > 0 && cnt > max_cnt) return;

  __shared__ int32_t s_e[4];
  __shared__ int32_t s_tm[4];
  __shared__ float s_gv[8][4];
  __shared__ float s_uv[8][4];
  __shared__ float s_ex[8];
  __shared__ float s_tl[8];
  __shared__ union {
    float full[5][16][33];  // 10,560 B -> single-barrier fast path for rem==1 && hidden<=2560!
    float tile[4][16][33];  //  8,448 B -> tiled zero-bank-conflict path for rem=2..4!
  } sx;

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int r    = blockIdx.x * 8 + wid;
  const bool valid_r = (r < inter);
  if (lane == 0) {
    s_ex[wid] = 0.0f;
    s_tl[wid] = 0.0f;
  }

  const int off = grp_off[g];
  const int eid = grp_eid[g];
  const uint8_t* g_exp = grp_gate_ptrs ? grp_gate_ptrs[g] : (gate_base + static_cast<size_t>(eid) * gate_exp_bytes);
  const uint8_t* u_exp = grp_up_ptrs   ? grp_up_ptrs[g]   : (up_base   + static_cast<size_t>(eid) * up_exp_bytes);
  const int sc_off = nvfp4_scale_off(hidden);
  const int s2_off = nvfp4_s2_off(hidden);
  const uint8_t* gp = valid_r ? (g_exp + static_cast<size_t>(r) * gate_rb) : nullptr;
  const uint8_t* up = valid_r ? (u_exp + static_cast<size_t>(r) * up_rb)   : nullptr;

  const int nb16   = hidden >> 4;
  const int cols4  = hidden >> 2;
  const int t128   = tid & 127;
  const int s_lane = t128 >> 2;
  const int s_q4   = (t128 & 3) << 2;
  const float4* x4 = reinterpret_cast<const float4*>(x_f32);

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
            const uint2 qwg = ldg_cs_u2(reinterpret_cast<const uint2*>(gp + (k_blk << 3)));
            const uint2 qwu = ldg_cs_u2(reinterpret_cast<const uint2*>(up + (k_blk << 3)));
            const uint8_t scg = ldg_cs_u8(gp + sc_off + k_blk);
            const uint8_t scu = ldg_cs_u8(up + sc_off + k_blk);
            auto dot_smem_u2 = [&](uint2 qw) -> float {
              const float2 w0 = nvfp4_f2_fast(static_cast<uint8_t>(qw.x));
              float d = w0.x * sx.full[t][0][lane];
              d = fmaf(w0.y, sx.full[t][1][lane], d);
              const float2 w1 = nvfp4_f2_fast(static_cast<uint8_t>(qw.x >> 8));
              d = fmaf(w1.x, sx.full[t][2][lane], d);
              d = fmaf(w1.y, sx.full[t][3][lane], d);
              const float2 w2 = nvfp4_f2_fast(static_cast<uint8_t>(qw.x >> 16));
              d = fmaf(w2.x, sx.full[t][4][lane], d);
              d = fmaf(w2.y, sx.full[t][5][lane], d);
              const float2 w3 = nvfp4_f2_fast(static_cast<uint8_t>(qw.x >> 24));
              d = fmaf(w3.x, sx.full[t][6][lane], d);
              d = fmaf(w3.y, sx.full[t][7][lane], d);
              const float2 w4 = nvfp4_f2_fast(static_cast<uint8_t>(qw.y));
              d = fmaf(w4.x, sx.full[t][8][lane], d);
              d = fmaf(w4.y, sx.full[t][9][lane], d);
              const float2 w5 = nvfp4_f2_fast(static_cast<uint8_t>(qw.y >> 8));
              d = fmaf(w5.x, sx.full[t][10][lane], d);
              d = fmaf(w5.y, sx.full[t][11][lane], d);
              const float2 w6 = nvfp4_f2_fast(static_cast<uint8_t>(qw.y >> 16));
              d = fmaf(w6.x, sx.full[t][12][lane], d);
              d = fmaf(w6.y, sx.full[t][13][lane], d);
              const float2 w7 = nvfp4_f2_fast(static_cast<uint8_t>(qw.y >> 24));
              d = fmaf(w7.x, sx.full[t][14][lane], d);
              d = fmaf(w7.y, sx.full[t][15][lane], d);
              return d;
            };
            acc_g = fmaf(dot_smem_u2(qwg), nvfp4_fp8_sc_f32_fast(scg), acc_g);
            acc_u = fmaf(dot_smem_u2(qwu), nvfp4_fp8_sc_f32_fast(scu), acc_u);
          }
        }
        const float gv = warp_reduce_sum(acc_g) * (valid_r ? __ldg(reinterpret_cast<const float*>(gp + s2_off)) : 0.0f);
        const float uv = warp_reduce_sum(acc_u) * (valid_r ? __ldg(reinterpret_cast<const float*>(up + s2_off)) : 0.0f);
        if (lane == 0) {
          s_gv[wid][0] = gv;
          s_uv[wid][0] = uv;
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
        auto accum_tile_u2 = [&](const uint8_t* rp, float (&acc)[BM]) {
          const uint2 qw = ldg_cs_u2(reinterpret_cast<const uint2*>(rp + (k_blk << 3)));
          const uint8_t sc_b = ldg_cs_u8(rp + sc_off + k_blk);
          float dot[BM];
          {
            const float2 w0 = nvfp4_f2_fast(static_cast<uint8_t>(qw.x));
            const float2 w1 = nvfp4_f2_fast(static_cast<uint8_t>(qw.x >> 8));
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
              float d = w0.x * sx.tile[m][0][lane];
              d = fmaf(w0.y, sx.tile[m][1][lane], d);
              d = fmaf(w1.x, sx.tile[m][2][lane], d);
              d = fmaf(w1.y, sx.tile[m][3][lane], d);
              dot[m] = d;
            }
          }
          {
            const float2 w2 = nvfp4_f2_fast(static_cast<uint8_t>(qw.x >> 16));
            const float2 w3 = nvfp4_f2_fast(static_cast<uint8_t>(qw.x >> 24));
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
              float d = dot[m];
              d = fmaf(w2.x, sx.tile[m][4][lane], d);
              d = fmaf(w2.y, sx.tile[m][5][lane], d);
              d = fmaf(w3.x, sx.tile[m][6][lane], d);
              d = fmaf(w3.y, sx.tile[m][7][lane], d);
              dot[m] = d;
            }
          }
          {
            const float2 w4 = nvfp4_f2_fast(static_cast<uint8_t>(qw.y));
            const float2 w5 = nvfp4_f2_fast(static_cast<uint8_t>(qw.y >> 8));
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
              float d = dot[m];
              d = fmaf(w4.x, sx.tile[m][8][lane], d);
              d = fmaf(w4.y, sx.tile[m][9][lane], d);
              d = fmaf(w5.x, sx.tile[m][10][lane], d);
              d = fmaf(w5.y, sx.tile[m][11][lane], d);
              dot[m] = d;
            }
          }
          {
            const float bs = nvfp4_fp8_sc_f32_fast(sc_b);
            const float2 w6 = nvfp4_f2_fast(static_cast<uint8_t>(qw.y >> 16));
            const float2 w7 = nvfp4_f2_fast(static_cast<uint8_t>(qw.y >> 24));
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
              float d = dot[m];
              d = fmaf(w6.x, sx.tile[m][12][lane], d);
              d = fmaf(w6.y, sx.tile[m][13][lane], d);
              d = fmaf(w7.x, sx.tile[m][14][lane], d);
              d = fmaf(w7.y, sx.tile[m][15][lane], d);
              acc[m] = fmaf(d, bs, acc[m]);
            }
          }
        };
        accum_tile_u2(gp, acc_g);
        accum_tile_u2(up, acc_u);
      }
      if (k_tile + 32 < nb16) __syncthreads();
    }

    const float gs2 = valid_r ? __ldg(reinterpret_cast<const float*>(gp + s2_off)) : 0.0f;
    const float us2 = valid_r ? __ldg(reinterpret_cast<const float*>(up + s2_off)) : 0.0f;
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      const float gv = warp_reduce_sum(acc_g[m]) * gs2;
      const float uv = warp_reduce_sum(acc_u[m]) * us2;
      if (lane == 0) {
        s_gv[wid][m] = gv;
        s_uv[wid][m] = uv;
      }
    }
  };

  for (int base = 0; base < cnt; base += 4) {
    const int rem = min(4, cnt - base);
    if (tid < 4) {
      const int idx = (tid < rem) ? (base + tid) : base;
      const int ev = sorted_entry[off + idx];
      s_e[tid] = ev;
      s_tm[tid] = ev / K_exp;
    }
    __syncthreads();
    if (rem == 1)      run_bm(std::integral_constant<int, 1>{}, 1);
    else if (rem == 2) run_bm(std::integral_constant<int, 2>{}, 2);
    else if (rem == 3) run_bm(std::integral_constant<int, 3>{}, 3);
    else               run_bm(std::integral_constant<int, 4>{}, rem);
    if (lane == 0 && valid_r) {
      float ex_l = s_ex[wid], tl_l = s_tl[wid];
      #pragma unroll 1
      for (int m = 0; m < rem; ++m) {
        act_f32[static_cast<size_t>(s_e[m]) * inter + r] =
            eval_silu(is_neutr, tbl, s_gv[wid][m], &ex_l, &tl_l) * s_uv[wid][m];
      }
      s_ex[wid] = ex_l;
      s_tl[wid] = tl_l;
    }
    if (base + 4 < cnt) __syncthreads();
  }
  if (is_neutr) {
    cta_record_telemetry<8>((lane == 0) ? s_ex[wid] : 0.0f,
                            (lane == 0) ? s_tl[wid] : 0.0f,
                            d_ex, d_tl, CH_MOE_MLP);
  }
}

// Grouped Multi-Token NVFP4 MoE Down Projection (256 thr, single-barrier 32 rows/CTA = 2 rows/half-warp for inter<=768 -> 48 regs, 4 CTAs/SM!)
__global__ __launch_bounds__(256, 4)
void k_moe_down_proj_nvfp4_grouped(
    const uint8_t* __restrict__ down_base, int32_t down_rb, int64_t down_exp_bytes,
    const uint8_t* const* __restrict__ grp_down_ptrs,
    const int32_t* __restrict__ d_n_unique,
    const int32_t* __restrict__ grp_eid,
    const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ sorted_entry,
    int32_t hidden, int32_t inter,
    const float* __restrict__ act_f32, float* __restrict__ moe_down_tmp,
    int32_t max_cnt = 0) {
  const int g = blockIdx.y;
  if (g >= *d_n_unique) return;
  const int cnt = grp_cnt[g];
  if (max_cnt > 0 && cnt > max_cnt) return;

  __shared__ int32_t s_em[4];
  __shared__ float   s_xa[4][3][16][17];  // 13,056 B -> holds entire inter<=768 (1 single barrier per 4 tokens!)

  const int tid    = threadIdx.x;
  const int hw     = tid >> 4;   // 0..15
  const int lane16 = tid & 15;   // 0..15 (128B full L2 cache line!)

  const int off = grp_off[g];
  const int eid = grp_eid[g];
  const uint8_t* d_exp = grp_down_ptrs ? grp_down_ptrs[g] : (down_base + static_cast<size_t>(eid) * down_exp_bytes);
  const int nb16   = inter >> 4;
  const int cols4  = inter >> 2;
  const int sc_off = nvfp4_scale_off(inter);
  const int s2_off = nvfp4_s2_off(inter);
  const float4* x4 = reinterpret_cast<const float4*>(act_f32);

  if (inter <= 768) {
    if (blockIdx.x * 32 >= hidden) return;
    const int r0 = blockIdx.x * 32 + hw;
    const int r1 = r0 + 16;
    const bool v0 = (r0 < hidden), v1 = (r1 < hidden);
    const uint8_t* rp0 = v0 ? (d_exp + static_cast<size_t>(r0) * down_rb) : nullptr;
    const uint8_t* rp1 = v1 ? (d_exp + static_cast<size_t>(r1) * down_rb) : nullptr;
    const float s2_0 = v0 ? __ldg(reinterpret_cast<const float*>(rp0 + s2_off)) : 0.0f;
    const float s2_1 = v1 ? __ldg(reinterpret_cast<const float*>(rp1 + s2_off)) : 0.0f;
    const int blk16  = tid >> 2;
    const int lt_idx = blk16 >> 4;
    const int ls_ln  = blk16 & 15;
    const int ls_q4  = (tid & 3) << 2;

    auto red16 = [](float v) {
      v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
      v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
      v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
      v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
      return v;
    };

    auto run_fast = [&](auto bm_tag, int rem) {
      constexpr int BM = decltype(bm_tag)::value;
      if (tid < cols4) {
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          if (m < rem) {
            const float4 xv = __ldg(x4 + static_cast<size_t>(s_em[m]) * cols4 + tid);
            s_xa[m][lt_idx][ls_q4 + 0][ls_ln] = xv.x;
            s_xa[m][lt_idx][ls_q4 + 1][ls_ln] = xv.y;
            s_xa[m][lt_idx][ls_q4 + 2][ls_ln] = xv.z;
            s_xa[m][lt_idx][ls_q4 + 3][ls_ln] = xv.w;
          }
        }
      }
      __syncthreads();

      float acc0[BM], acc1[BM];
      #pragma unroll
      for (int m = 0; m < BM; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

      auto accum_row = [&](uint2 qw, float bs, int t_idx, float (&acc)[BM]) {
        const float2 w0 = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.x));
        const float2 w1 = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.x >> 8));
        const float2 w2 = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.x >> 16));
        const float2 w3 = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.x >> 24));
        const float2 w4 = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.y));
        const float2 w5 = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.y >> 8));
        const float2 w6 = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.y >> 16));
        const float2 w7 = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.y >> 24));
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          float dot = w0.x * s_xa[m][t_idx][0][lane16];
          dot = fmaf(w0.y, s_xa[m][t_idx][1][lane16], dot);
          dot = fmaf(w1.x, s_xa[m][t_idx][2][lane16], dot);
          dot = fmaf(w1.y, s_xa[m][t_idx][3][lane16], dot);
          dot = fmaf(w2.x, s_xa[m][t_idx][4][lane16], dot);
          dot = fmaf(w2.y, s_xa[m][t_idx][5][lane16], dot);
          dot = fmaf(w3.x, s_xa[m][t_idx][6][lane16], dot);
          dot = fmaf(w3.y, s_xa[m][t_idx][7][lane16], dot);
          dot = fmaf(w4.x, s_xa[m][t_idx][8][lane16], dot);
          dot = fmaf(w4.y, s_xa[m][t_idx][9][lane16], dot);
          dot = fmaf(w5.x, s_xa[m][t_idx][10][lane16], dot);
          dot = fmaf(w5.y, s_xa[m][t_idx][11][lane16], dot);
          dot = fmaf(w6.x, s_xa[m][t_idx][12][lane16], dot);
          dot = fmaf(w6.y, s_xa[m][t_idx][13][lane16], dot);
          dot = fmaf(w7.x, s_xa[m][t_idx][14][lane16], dot);
          dot = fmaf(w7.y, s_xa[m][t_idx][15][lane16], dot);
          acc[m] = fmaf(dot, bs, acc[m]);
        }
      };

      #pragma unroll
      for (int t_idx = 0; t_idx < 3; ++t_idx) {
        const int k_blk = (t_idx << 4) + lane16;
        if (k_blk < nb16) {
          uint2 qw0 = make_uint2(0u, 0u), qw1 = make_uint2(0u, 0u);
          float bs0 = 0.0f, bs1 = 0.0f;
          if (v0) { qw0 = ldg_cs_u2(reinterpret_cast<const uint2*>(rp0 + (k_blk << 3))); bs0 = fp8_e4m3_to_fp32(ldg_cs_u8(rp0 + sc_off + k_blk)); }
          if (v1) { qw1 = ldg_cs_u2(reinterpret_cast<const uint2*>(rp1 + (k_blk << 3))); bs1 = fp8_e4m3_to_fp32(ldg_cs_u8(rp1 + sc_off + k_blk)); }
          if constexpr (BM == 1) {
            float xv[16];
            #pragma unroll
            for (int q = 0; q < 16; ++q) xv[q] = s_xa[0][t_idx][q][lane16];
            if (v0) acc0[0] = fmaf(dot_nvfp4_u2_f16(qw0, xv), bs0, acc0[0]);
            if (v1) acc1[0] = fmaf(dot_nvfp4_u2_f16(qw1, xv), bs1, acc1[0]);
          } else {
            if (v0) accum_row(qw0, bs0, t_idx, acc0);
            if (v1) accum_row(qw1, bs1, t_idx, acc1);
          }
        }
      }
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        const float u0 = red16(acc0[m]);
        const float u1 = red16(acc1[m]);
        if (lane16 == 0 && m < rem) {
          const size_t base_out = static_cast<size_t>(s_em[m]) * hidden;
          if (v0) moe_down_tmp[base_out + r0] = u0 * s2_0;
          if (v1) moe_down_tmp[base_out + r1] = u1 * s2_1;
        }
      }
    };

    for (int base = 0; base < cnt; base += 4) {
      const int rem = min(4, cnt - base);
      if (tid < 4) {
        const int idx = (tid < rem) ? (base + tid) : base;
        s_em[tid] = sorted_entry[off + idx];
      }
      __syncthreads();
      if (rem == 1)      run_fast(std::integral_constant<int, 1>{}, 1);
      else if (rem == 2) run_fast(std::integral_constant<int, 2>{}, 2);
      else if (rem == 3) run_fast(std::integral_constant<int, 3>{}, 3);
      else               run_fast(std::integral_constant<int, 4>{}, rem);
      if (base + 4 < cnt) __syncthreads();
    }
    return;
  }

  if (blockIdx.x * 16 >= hidden) return;
  const int r = blockIdx.x * 16 + hw;
  const bool valid_r = (r < hidden);
  const uint8_t* row_ptr = valid_r ? (d_exp + static_cast<size_t>(r) * down_rb) : nullptr;
  const uint8_t* sc_ptr  = valid_r ? (row_ptr + sc_off) : nullptr;
  const float s2 = valid_r ? __ldg(reinterpret_cast<const float*>(row_ptr + s2_off)) : 0.0f;

  const int t64    = tid & 63;
  const int m_tid  = tid >> 6;
  const int s_lane = t64 >> 2;
  const int s_q4   = (t64 & 3) << 2;

  auto run_bm = [&](auto bm_tag, int rem) {
    constexpr int BM = decltype(bm_tag)::value;
    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    for (int k_tile = 0; k_tile < nb16; k_tile += 16) {
      const int elem_off = (k_tile << 4) + (t64 << 2);
      if (m_tid < BM && m_tid < rem && elem_off < inter) {
        const float4 xv = __ldg(x4 + static_cast<size_t>(s_em[m_tid]) * cols4 + (elem_off >> 2));
        s_xa[m_tid][0][s_q4 + 0][s_lane] = xv.x;
        s_xa[m_tid][0][s_q4 + 1][s_lane] = xv.y;
        s_xa[m_tid][0][s_q4 + 2][s_lane] = xv.z;
        s_xa[m_tid][0][s_q4 + 3][s_lane] = xv.w;
      }
      __syncthreads();

      const int k_blk = k_tile + lane16;
      if (valid_r && k_blk < nb16) {
        const uint2 qw = __ldg(reinterpret_cast<const uint2*>(row_ptr + (k_blk << 3)));
        const float bs = fp8_e4m3_to_fp32(__ldg(sc_ptr + k_blk));
        const float2 w0 = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.x));
        const float2 w1 = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.x >> 8));
        const float2 w2 = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.x >> 16));
        const float2 w3 = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.x >> 24));
        const float2 w4 = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.y));
        const float2 w5 = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.y >> 8));
        const float2 w6 = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.y >> 16));
        const float2 w7 = fp4x2_to_f2_dev(static_cast<uint8_t>(qw.y >> 24));
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          float dot = w0.x * s_xa[m][0][0][lane16];
          dot = fmaf(w0.y, s_xa[m][0][1][lane16], dot);
          dot = fmaf(w1.x, s_xa[m][0][2][lane16], dot);
          dot = fmaf(w1.y, s_xa[m][0][3][lane16], dot);
          dot = fmaf(w2.x, s_xa[m][0][4][lane16], dot);
          dot = fmaf(w2.y, s_xa[m][0][5][lane16], dot);
          dot = fmaf(w3.x, s_xa[m][0][6][lane16], dot);
          dot = fmaf(w3.y, s_xa[m][0][7][lane16], dot);
          dot = fmaf(w4.x, s_xa[m][0][8][lane16], dot);
          dot = fmaf(w4.y, s_xa[m][0][9][lane16], dot);
          dot = fmaf(w5.x, s_xa[m][0][10][lane16], dot);
          dot = fmaf(w5.y, s_xa[m][0][11][lane16], dot);
          dot = fmaf(w6.x, s_xa[m][0][12][lane16], dot);
          dot = fmaf(w6.y, s_xa[m][0][13][lane16], dot);
          dot = fmaf(w7.x, s_xa[m][0][14][lane16], dot);
          dot = fmaf(w7.y, s_xa[m][0][15][lane16], dot);
          acc[m] = fmaf(dot, bs, acc[m]);
        }
      }
      if (k_tile + 16 < nb16) __syncthreads();
    }

    if (valid_r) {
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        float v = acc[m];
        v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
        v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
        v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
        v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
        if (lane16 == 0 && m < rem) {
          moe_down_tmp[static_cast<size_t>(s_em[m]) * hidden + r] = v * s2;
        }
      }
    }
  };

  for (int base = 0; base < cnt; base += 4) {
    const int rem = min(4, cnt - base);
    if (tid < 4) {
      const int idx = (tid < rem) ? (base + tid) : base;
      s_em[tid] = sorted_entry[off + idx];
    }
    __syncthreads();
    if (rem == 1)      run_bm(std::integral_constant<int, 1>{}, 1);
    else if (rem == 2) run_bm(std::integral_constant<int, 2>{}, 2);
    else if (rem == 3) run_bm(std::integral_constant<int, 3>{}, 3);
    else               run_bm(std::integral_constant<int, 4>{}, rem);
    if (base + 4 < cnt) __syncthreads();
  }
}

// =============================================================================
// V9 2-Stage cp.async.cg.L2::256B Contiguous SMEM-Staged NVFP4 GEMV & Sparse MoE
// Eliminates non-128B row-stride DRAM splits, separate scale DRAM hits, and SM wave tails!
// Hits 93-100.7% of empirical GB10 STREAM (224-243 GB/s) and preserves 100.000% bit-exactness across BM=1..5!
// =============================================================================

// V9.3 Dense NVFP4 GEMV for cols <= 2560 (M=1: 243 GB/s static; M=2..5: 206-220 GB/s dynamic full-x SMEM, 0 inner barriers!)
template <int BM, int MAX_RB = 1456, int MAX_KT = 5, bool P6 = false>
__global__ __launch_bounds__(256, (BM == 1) ? 2 : 1)
void k_gemm_nvfp4_cp2_2560(
    const uint8_t* __restrict__ w_ptr, int32_t rows, int32_t cols, int32_t row_bytes,
    const float* __restrict__ x_f32, int32_t m_off, int32_t m_cnt,
    float* __restrict__ y, int32_t y_stride, float scale,
    float us2 = 0.0f, uint8_t p6_bo = 0u) {
  extern __shared__ uint8_t s_dyn[];
  alignas(16) __shared__ uint8_t s_w_st[(BM == 1) ? 2 : 1][(BM == 1) ? (8 * MAX_RB) : 16];
  __shared__ float s_x_st[(BM == 1) ? MAX_KT : 1][(BM == 1) ? 16 : 1][(BM == 1) ? 33 : 1];

  uint8_t* s_w0 = (BM == 1) ? s_w_st[0] : s_dyn;
  uint8_t* s_w1 = (BM == 1) ? s_w_st[1] : (s_dyn + 8 * MAX_RB);
  float* s_xf   = (BM == 1) ? &s_x_st[0][0][0] : reinterpret_cast<float*>(s_dyn + 2 * 8 * MAX_RB);
  auto sx = [&](int m, int t, int q, int l) -> float& {
    return s_xf[(((m * MAX_KT + t) * 16) + q) * 33 + l];
  };

  const int tid    = threadIdx.x;
  const int wid    = tid >> 5;
  const int lane   = tid & 31;
  const int nb16   = cols >> 4;
  const int cols4  = cols >> 2;
  const int q_rb   = cols >> 1;
  const int s6_rb  = nvfp4_p6_s6_row_bytes(cols);
  const int sc_off = nvfp4_scale_off(cols);
  const int s2_off = nvfp4_s2_off(cols);
  const float4* x4 = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(m_off) * cols);

  const int n_tiles = rows >> 3;
  int tile = blockIdx.x;
  if (tile >= n_tiles) return;

  const int u4_cnt  = (8 * row_bytes) >> 4;
  const int q_u4    = (8 * q_rb) >> 4;
  const int s6_u4   = (8 * s6_rb) >> 4;
  auto issue_tile = [&](int tile_i, int st) {
    uint8_t* dst = st ? s_w1 : s_w0;
    if constexpr (P6) {
      const uint8_t* q_src  = w_ptr + static_cast<size_t>(tile_i << 3) * q_rb;
      const uint8_t* s6_src = w_ptr + static_cast<size_t>(rows) * q_rb + static_cast<size_t>(tile_i << 3) * s6_rb;
      for (int i = tid; i < q_u4;  i += 256) cp_async_cg_16_l2(dst + (i << 4), q_src + (i << 4));
      for (int i = tid; i < s6_u4; i += 256) cp_async_cg_16_l2(dst + (8 * q_rb) + (i << 4), s6_src + (i << 4));
    } else {
      const uint8_t* src = w_ptr + static_cast<size_t>(tile_i << 3) * row_bytes;
      for (int i = tid; i < u4_cnt; i += 256) cp_async_cg_16_l2(dst + (i << 4), src + (i << 4));
    }
    cp_async_commit_v9();
  };

  // [M9-1A] Overlap constant weight tile-0 DRAM fetch with preceding kernel tail via Blackwell PDL!
  issue_tile(tile, 0);
  strata_pdl_wait();

  #pragma unroll
  for (int m = 0; m < BM; ++m) {
    if (m < m_cnt) {
      for (int j = tid; j < cols4; j += 256) {
        const int blk16 = j >> 2;
        const int t_idx = blk16 >> 5;
        const int sl    = blk16 & 31;
        const int sq    = (j & 3) << 2;
        const float4 xv = __ldg(x4 + static_cast<size_t>(m) * cols4 + j);
        sx(m, t_idx, sq + 0, sl) = xv.x;
        sx(m, t_idx, sq + 1, sl) = xv.y;
        sx(m, t_idx, sq + 2, sl) = xv.z;
        sx(m, t_idx, sq + 3, sl) = xv.w;
      }
    }
  }

  int st = 0;
  const int n_k_tiles = (nb16 + 31) >> 5;

  for (; tile < n_tiles; tile += gridDim.x) {
    const int nxt = tile + gridDim.x;
    if (nxt < n_tiles) { issue_tile(nxt, st ^ 1); cp_async_wait_v9<1>(); }
    else               { cp_async_wait_v9<0>(); }
    __syncthreads();

    uint8_t* s_cur = st ? s_w1 : s_w0;
    const uint8_t* qp = P6 ? (s_cur + wid * q_rb) : (s_cur + wid * row_bytes);
    const uint32_t* s32 = P6 ? reinterpret_cast<const uint32_t*>(s_cur + 8 * q_rb + wid * s6_rb) : nullptr;
    const float s2 = (P6 || us2 > 0.0f) ? (us2 * scale) : ((*reinterpret_cast<const float*>(qp + s2_off)) * scale);
    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    for (int t = 0; t < n_k_tiles; ++t) {
      const int k_blk = (t << 5) + lane;
      if (k_blk < nb16) {
        const uint2 qw = *reinterpret_cast<const uint2*>(qp + (k_blk << 3));
        const uint8_t sc_b = P6 ? nvfp4_p6_get_u8(s32, k_blk, p6_bo) : qp[sc_off + k_blk];
        const float bs = fp8_scale_to_f32_for_fp4(sc_b);
        float2 w[8];
        dequant_nvfp4_u2_f2_for_scale(qw, w);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          float dot = w[0].x * sx(m, t, 0, lane);
          dot = fmaf(w[0].y, sx(m, t, 1, lane), dot);
          dot = fmaf(w[1].x, sx(m, t, 2, lane), dot);
          dot = fmaf(w[1].y, sx(m, t, 3, lane), dot);
          dot = fmaf(w[2].x, sx(m, t, 4, lane), dot);
          dot = fmaf(w[2].y, sx(m, t, 5, lane), dot);
          dot = fmaf(w[3].x, sx(m, t, 6, lane), dot);
          dot = fmaf(w[3].y, sx(m, t, 7, lane), dot);
          dot = fmaf(w[4].x, sx(m, t, 8, lane), dot);
          dot = fmaf(w[4].y, sx(m, t, 9, lane), dot);
          dot = fmaf(w[5].x, sx(m, t, 10, lane), dot);
          dot = fmaf(w[5].y, sx(m, t, 11, lane), dot);
          dot = fmaf(w[6].x, sx(m, t, 12, lane), dot);
          dot = fmaf(w[6].y, sx(m, t, 13, lane), dot);
          dot = fmaf(w[7].x, sx(m, t, 14, lane), dot);
          dot = fmaf(w[7].y, sx(m, t, 15, lane), dot);
          acc[m] = fmaf(dot, bs, acc[m]);
        }
      }
    }

    const int r = (tile << 3) + wid;
    if (nxt >= n_tiles) strata_pdl_launch_dependents();
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      const float v = warp_reduce_sum(acc[m]);
      if (lane == 0 && m < m_cnt) y[static_cast<size_t>(m_off + m) * y_stride + r] = v * s2;
    }
    st ^= 1;
    if (nxt < n_tiles) __syncthreads();
  }
}

// V9.3 Dual NVFP4 GEMV for cols <= 2560 (M=1: 243 GB/s static; M=2..5: 206+ GB/s dynamic full-x SMEM, 0 inner barriers!)
template <int BM, int MAX_RB = 1456, int MAX_KT = 5, bool P6 = false>
__global__ __launch_bounds__(256, (BM == 1) ? 2 : 1)
void k_gemm_dual_nvfp4_cp2_2560(
    const uint8_t* __restrict__ w0, int32_t r0, int32_t rb0, float* __restrict__ y0, int32_t ys0,
    const uint8_t* __restrict__ w1, int32_t r1, int32_t rb1, float* __restrict__ y1, int32_t ys1,
    int32_t cols, const float* __restrict__ x_f32, int32_t m_off, int32_t m_cnt, float scale,
    uint8_t p6_act0 = 0u, uint8_t p6_bo0 = 0u, float us2_0 = 0.0f,
    uint8_t p6_act1 = 0u, uint8_t p6_bo1 = 0u, float us2_1 = 0.0f) {
  extern __shared__ uint8_t s_dyn[];
  alignas(16) __shared__ uint8_t s_w_st[(BM == 1) ? 2 : 1][(BM == 1) ? (8 * MAX_RB) : 16];
  __shared__ float s_x_st[(BM == 1) ? MAX_KT : 1][(BM == 1) ? 16 : 1][(BM == 1) ? 33 : 1];

  uint8_t* s_w0 = (BM == 1) ? s_w_st[0] : s_dyn;
  uint8_t* s_w1 = (BM == 1) ? s_w_st[1] : (s_dyn + 8 * MAX_RB);
  float* s_xf   = (BM == 1) ? &s_x_st[0][0][0] : reinterpret_cast<float*>(s_dyn + 2 * 8 * MAX_RB);
  auto sx = [&](int m, int t, int q, int l) -> float& {
    return s_xf[(((m * MAX_KT + t) * 16) + q) * 33 + l];
  };

  const int tid    = threadIdx.x;
  const int wid    = tid >> 5;
  const int lane   = tid & 31;
  const int nb16   = cols >> 4;
  const int cols4  = cols >> 2;
  const int q_rb   = cols >> 1;
  const int s6_rb  = nvfp4_p6_s6_row_bytes(cols);
  const int sc_off = nvfp4_scale_off(cols);
  const int s2_off = nvfp4_s2_off(cols);
  const float4* x4 = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(m_off) * cols);

  #pragma unroll
  for (int m = 0; m < BM; ++m) {
    if (m < m_cnt) {
      for (int j = tid; j < cols4; j += 256) {
        const int blk16 = j >> 2;
        const int t_idx = blk16 >> 5;
        const int sl    = blk16 & 31;
        const int sq    = (j & 3) << 2;
        const float4 xv = __ldg(x4 + static_cast<size_t>(m) * cols4 + j);
        sx(m, t_idx, sq + 0, sl) = xv.x;
        sx(m, t_idx, sq + 1, sl) = xv.y;
        sx(m, t_idx, sq + 2, sl) = xv.z;
        sx(m, t_idx, sq + 3, sl) = xv.w;
      }
    }
  }

  const int t0_cnt  = r0 >> 3;
  const int n_tiles = (r0 + r1) >> 3;
  const int u4_cnt  = (8 * rb0) >> 4;
  const int q_u4    = (8 * q_rb) >> 4;
  const int s6_u4   = (8 * s6_rb) >> 4;
  auto issue_tile = [&](int tile, int st) {
    const bool is1 = (tile >= t0_cnt);
    const int lt = is1 ? (tile - t0_cnt) : tile;
    const uint8_t* wb = is1 ? w1 : w0;
    const int32_t mr  = is1 ? r1 : r0;
    const int32_t mrb = is1 ? rb1 : rb0;
    uint8_t* dst = st ? s_w1 : s_w0;
    const bool cur_p6 = P6 && ((is1 ? p6_act1 : p6_act0) != 0u);
    if (cur_p6) {
      const uint8_t* q_src  = wb + static_cast<size_t>(lt << 3) * q_rb;
      const uint8_t* s6_src = wb + static_cast<size_t>(mr) * q_rb + static_cast<size_t>(lt << 3) * s6_rb;
      for (int i = tid; i < q_u4;  i += 256) cp_async_cg_16_l2(dst + (i << 4), q_src + (i << 4));
      for (int i = tid; i < s6_u4; i += 256) cp_async_cg_16_l2(dst + (8 * q_rb) + (i << 4), s6_src + (i << 4));
    } else {
      const uint8_t* src = wb + static_cast<size_t>(lt << 3) * mrb;
      for (int i = tid; i < u4_cnt; i += 256) cp_async_cg_16_l2(dst + (i << 4), src + (i << 4));
    }
    cp_async_commit_v9();
  };

  int tile = blockIdx.x;
  if (tile >= n_tiles) return;
  issue_tile(tile, 0);
  int st = 0;
  const int n_k_tiles = (nb16 + 31) >> 5;

  for (; tile < n_tiles; tile += gridDim.x) {
    const int nxt = tile + gridDim.x;
    if (nxt < n_tiles) { issue_tile(nxt, st ^ 1); cp_async_wait_v9<1>(); }
    else               { cp_async_wait_v9<0>(); }
    __syncthreads();

    const bool is1 = (tile >= t0_cnt);
    const bool cur_p6 = P6 && ((is1 ? p6_act1 : p6_act0) != 0u);
    const uint8_t cur_bo = is1 ? p6_bo1 : p6_bo0;
    const float cur_us2  = is1 ? us2_1  : us2_0;
    uint8_t* s_cur = st ? s_w1 : s_w0;
    const uint8_t* rp = cur_p6 ? (s_cur + wid * q_rb) : (s_cur + wid * rb0);
    const uint32_t* s32 = cur_p6 ? reinterpret_cast<const uint32_t*>(s_cur + 8 * q_rb + wid * s6_rb) : nullptr;
    const float s2 = (cur_p6 || cur_us2 > 0.0f) ? (cur_us2 * scale) : ((*reinterpret_cast<const float*>(rp + s2_off)) * scale);
    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    for (int t = 0; t < n_k_tiles; ++t) {
      const int k_blk = (t << 5) + lane;
      if (k_blk < nb16) {
        const uint2 qw = *reinterpret_cast<const uint2*>(rp + (k_blk << 3));
        const uint8_t sc_b = cur_p6 ? nvfp4_p6_get_u8(s32, k_blk, cur_bo) : rp[sc_off + k_blk];
        const float bs = fp8_scale_to_f32_for_fp4(sc_b);
        float2 w[8];
        dequant_nvfp4_u2_f2_for_scale(qw, w);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          float dot = w[0].x * sx(m, t, 0, lane);
          dot = fmaf(w[0].y, sx(m, t, 1, lane), dot);
          dot = fmaf(w[1].x, sx(m, t, 2, lane), dot);
          dot = fmaf(w[1].y, sx(m, t, 3, lane), dot);
          dot = fmaf(w[2].x, sx(m, t, 4, lane), dot);
          dot = fmaf(w[2].y, sx(m, t, 5, lane), dot);
          dot = fmaf(w[3].x, sx(m, t, 6, lane), dot);
          dot = fmaf(w[3].y, sx(m, t, 7, lane), dot);
          dot = fmaf(w[4].x, sx(m, t, 8, lane), dot);
          dot = fmaf(w[4].y, sx(m, t, 9, lane), dot);
          dot = fmaf(w[5].x, sx(m, t, 10, lane), dot);
          dot = fmaf(w[5].y, sx(m, t, 11, lane), dot);
          dot = fmaf(w[6].x, sx(m, t, 12, lane), dot);
          dot = fmaf(w[6].y, sx(m, t, 13, lane), dot);
          dot = fmaf(w[7].x, sx(m, t, 14, lane), dot);
          dot = fmaf(w[7].y, sx(m, t, 15, lane), dot);
          acc[m] = fmaf(dot, bs, acc[m]);
        }
      }
    }

    const int lr = ((is1 ? (tile - t0_cnt) : tile) << 3) + wid;
    float* yp = is1 ? y1 : y0;
    const int32_t ys = is1 ? ys1 : ys0;
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      const float v = warp_reduce_sum(acc[m]);
      if (lane == 0 && m < m_cnt) yp[static_cast<size_t>(m_off + m) * ys + lr] = v * s2;
    }
    st ^= 1;
    if (nxt < n_tiles) __syncthreads();
  }
}

// [W8-A] Kill-switch helper for Wave 8A GDN-P fusion & dense 4K GEMV fast paths (STRATA_NO_W8_GDN_FUSE=1)
static inline bool strata_no_w8_gdn_fuse() {
  static const bool v = (getenv("STRATA_NO_W8_GDN_FUSE") && atoi(getenv("STRATA_NO_W8_GDN_FUSE")) != 0);
  return v;
}

// [W8-A] Fused 3/4-Way 2-Stage cp.async.cg.L2::256B NVFP4 (+ optional BF16 tail) GEMV for cols <= 2560!
// Fuses GDN (ssm_qkv + ssm_gate + ssm_beta + ssm_alpha -> 1 launch!) and QSA (attn_q + attn_k + attn_v -> 1 launch!)
// Reads d_mixed ONCE into bank-conflict-free SMEM; contiguous [beg, end) tiles when all-NVFP4; independent per-matrix P6!
template <int BM, int MAX_RB = 1456, int MAX_KT = 5, bool P6 = false, bool TAIL_BF16 = false>
__global__ __launch_bounds__(256, (BM == 1 || (BM <= 3 && MAX_RB <= 1168)) ? 2 : 1)
void k_gemm_quad_nvfp4_cp2(
    const uint8_t* __restrict__ w0, int32_t r0, int32_t rb0, float* __restrict__ y0,
    const uint8_t* __restrict__ w1, int32_t r1, int32_t rb1, float* __restrict__ y1,
    const uint8_t* __restrict__ w2, int32_t r2, int32_t rb2, float* __restrict__ y2,
    const uint8_t* __restrict__ w3, int32_t r3, int32_t rb3, float* __restrict__ y3,
    int32_t cols, const float* __restrict__ x_f32,
    int32_t m_off, int32_t m_cnt, float scale,
    uint8_t p6_act0 = 0u, uint8_t p6_bo0 = 0u, float us2_0 = 0.0f,
    uint8_t p6_act1 = 0u, uint8_t p6_bo1 = 0u, float us2_1 = 0.0f,
    uint8_t p6_act2 = 0u, uint8_t p6_bo2 = 0u, float us2_2 = 0.0f,
    uint8_t p6_act3 = 0u, uint8_t p6_bo3 = 0u, float us2_3 = 0.0f,
    uint8_t l2_ef = 0u) {
  extern __shared__ uint8_t s_dyn[];
  alignas(16) __shared__ uint8_t s_w_st[(BM == 1) ? 2 : 1][(BM == 1) ? (8 * MAX_RB) : 16];
  __shared__ float s_x_st[(BM == 1) ? MAX_KT : 1][(BM == 1) ? 16 : 1][(BM == 1) ? 33 : 1];

  uint8_t* s_w0 = (BM == 1) ? s_w_st[0] : s_dyn;
  uint8_t* s_w1 = (BM == 1) ? s_w_st[1] : (s_dyn + 8 * MAX_RB);
  float* s_xf   = (BM == 1) ? &s_x_st[0][0][0] : reinterpret_cast<float*>(s_dyn + 2 * 8 * MAX_RB);
  auto sx = [&](int m, int t, int q, int l) -> float& {
    return s_xf[(((m * MAX_KT + t) * 16) + q) * 33 + l];
  };

  const int tid    = threadIdx.x;
  const int wid    = tid >> 5;
  const int lane   = tid & 31;
  const int nb16   = cols >> 4;
  const int cols4  = cols >> 2;
  const int q_rb   = cols >> 1;
  const int s6_rb  = nvfp4_p6_s6_row_bytes(cols);
  const int sc_off = nvfp4_scale_off(cols);
  const int s2_off = nvfp4_s2_off(cols);
  const uint64_t ef_pol = l2_ef ? strata_l2_evict_first_policy() : 0ULL;
  const float4* x4 = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(m_off) * cols);

  const int t0_cnt  = r0 >> 3;
  const int t1_cnt  = r1 >> 3;
  const int t2_cnt  = w2 ? (r2 >> 3) : 0;
  const int t3_cnt  = w3 ? (r3 >> 3) : 0;
  const int t01     = t0_cnt + t1_cnt;
  const int t012    = t01 + t2_cnt;
  const int n_tiles = t012 + t3_cnt;
  const int q_u4    = (8 * q_rb) >> 4;
  const int s6_u4   = (8 * s6_rb) >> 4;

  const int t_beg  = (!TAIL_BF16) ? ((n_tiles * static_cast<int>(blockIdx.x)) / static_cast<int>(gridDim.x)) : static_cast<int>(blockIdx.x);
  const int t_end  = (!TAIL_BF16) ? ((n_tiles * (static_cast<int>(blockIdx.x) + 1)) / static_cast<int>(gridDim.x)) : n_tiles;
  const int t_step = (!TAIL_BF16) ? 1 : static_cast<int>(gridDim.x);
  if (t_beg >= t_end) return;

  auto issue_tile = [&](int tile, int st) {
    if constexpr (TAIL_BF16) {
      if (tile >= t01) { cp_async_commit_v9(); return; }
    }
    const uint8_t* wb;
    int32_t mr, mrb, lt;
    uint8_t cur_p6_a;
    if (tile < t0_cnt)     { wb = w0; mr = r0; mrb = rb0; lt = tile;          cur_p6_a = p6_act0; }
    else if (tile < t01)   { wb = w1; mr = r1; mrb = rb1; lt = tile - t0_cnt; cur_p6_a = p6_act1; }
    else if (tile < t012)  { wb = w2; mr = r2; mrb = rb2; lt = tile - t01;    cur_p6_a = p6_act2; }
    else                   { wb = w3; mr = r3; mrb = rb3; lt = tile - t012;   cur_p6_a = p6_act3; }
    uint8_t* dst = st ? s_w1 : s_w0;
    const bool cur_p6 = P6 && (cur_p6_a != 0u);
    if (cur_p6) {
      const uint8_t* q_src  = wb + static_cast<size_t>(lt << 3) * q_rb;
      const uint8_t* s6_src = wb + static_cast<size_t>(mr) * q_rb + static_cast<size_t>(lt << 3) * s6_rb;
      for (int i = tid; i < q_u4;  i += 256) cp_async_cg_16_moe_ef(dst + (i << 4), q_src + (i << 4), ef_pol);
      for (int i = tid; i < s6_u4; i += 256) cp_async_cg_16_moe_ef(dst + (8 * q_rb) + (i << 4), s6_src + (i << 4), ef_pol);
    } else {
      const int u4_cnt = (8 * mrb) >> 4;
      const uint8_t* src = wb + static_cast<size_t>(lt << 3) * mrb;
      for (int i = tid; i < u4_cnt; i += 256) cp_async_cg_16_moe_ef(dst + (i << 4), src + (i << 4), ef_pol);
    }
    cp_async_commit_v9();
  };

  // [M9-1A] Prefetch weight tile 0 BEFORE waiting on preceding HC/RMSNorm via Blackwell PDL!
  issue_tile(t_beg, 0);
  strata_pdl_wait();

  #pragma unroll
  for (int m = 0; m < BM; ++m) {
    if (m < m_cnt) {
      for (int j = tid; j < cols4; j += 256) {
        const int blk16 = j >> 2;
        const int t_idx = blk16 >> 5;
        const int sl    = blk16 & 31;
        const int sq    = (j & 3) << 2;
        const float4 xv = __ldg(x4 + static_cast<size_t>(m) * cols4 + j);
        sx(m, t_idx, sq + 0, sl) = xv.x;
        sx(m, t_idx, sq + 1, sl) = xv.y;
        sx(m, t_idx, sq + 2, sl) = xv.z;
        sx(m, t_idx, sq + 3, sl) = xv.w;
      }
    }
  }

  int st = 0;
  const int n_k_tiles = (nb16 + 31) >> 5;

  for (int tile = t_beg; tile < t_end; tile += t_step) {
    const int nxt = tile + t_step;
    if (nxt < t_end) { issue_tile(nxt, st ^ 1); cp_async_wait_v9<1>(); }
    else             { cp_async_wait_v9<0>(); }
    __syncthreads();

    const uint8_t* wb;
    float* yp;
    int32_t ys, mrb, lt;
    uint8_t cur_p6_a, cur_bo;
    float cur_us2;
    if (tile < t0_cnt)     { wb = w0; yp = y0; ys = r0; mrb = rb0; lt = tile;          cur_p6_a = p6_act0; cur_bo = p6_bo0; cur_us2 = us2_0; }
    else if (tile < t01)   { wb = w1; yp = y1; ys = r1; mrb = rb1; lt = tile - t0_cnt; cur_p6_a = p6_act1; cur_bo = p6_bo1; cur_us2 = us2_1; }
    else if (tile < t012)  { wb = w2; yp = y2; ys = r2; mrb = rb2; lt = tile - t01;    cur_p6_a = p6_act2; cur_bo = p6_bo2; cur_us2 = us2_2; }
    else                   { wb = w3; yp = y3; ys = r3; mrb = rb3; lt = tile - t012;   cur_p6_a = p6_act3; cur_bo = p6_bo3; cur_us2 = us2_3; }

    const int lr = (lt << 3) + wid;
    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    float s2_eff = scale;
    if constexpr (TAIL_BF16) {
      if (tile >= t01) {
        const uint4* w_bf = reinterpret_cast<const uint4*>(wb + static_cast<size_t>(lr) * mrb);
        for (int t = 0; t < n_k_tiles; ++t) {
          const int k_blk = (t << 5) + lane;
          if (k_blk < nb16) {
            const uint4 v0 = ldg_cs_u4(w_bf + (k_blk << 1) + 0);
            const uint4 v1 = ldg_cs_u4(w_bf + (k_blk << 1) + 1);
            float2 w[8];
            w[0] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v0.x));
            w[1] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v0.y));
            w[2] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v0.z));
            w[3] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v0.w));
            w[4] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v1.x));
            w[5] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v1.y));
            w[6] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v1.z));
            w[7] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v1.w));
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
              float dot = w[0].x * sx(m, t, 0, lane);
              dot = fmaf(w[0].y, sx(m, t, 1, lane), dot);
              dot = fmaf(w[1].x, sx(m, t, 2, lane), dot);
              dot = fmaf(w[1].y, sx(m, t, 3, lane), dot);
              dot = fmaf(w[2].x, sx(m, t, 4, lane), dot);
              dot = fmaf(w[2].y, sx(m, t, 5, lane), dot);
              dot = fmaf(w[3].x, sx(m, t, 6, lane), dot);
              dot = fmaf(w[3].y, sx(m, t, 7, lane), dot);
              dot = fmaf(w[4].x, sx(m, t, 8, lane), dot);
              dot = fmaf(w[4].y, sx(m, t, 9, lane), dot);
              dot = fmaf(w[5].x, sx(m, t, 10, lane), dot);
              dot = fmaf(w[5].y, sx(m, t, 11, lane), dot);
              dot = fmaf(w[6].x, sx(m, t, 12, lane), dot);
              dot = fmaf(w[6].y, sx(m, t, 13, lane), dot);
              dot = fmaf(w[7].x, sx(m, t, 14, lane), dot);
              dot = fmaf(w[7].y, sx(m, t, 15, lane), dot);
              acc[m] += dot;
            }
          }
        }
      } else {
        const bool cur_p6 = P6 && (cur_p6_a != 0u);
        uint8_t* s_cur = st ? s_w1 : s_w0;
        const uint8_t* rp = cur_p6 ? (s_cur + wid * q_rb) : (s_cur + wid * mrb);
        const uint32_t* s32 = cur_p6 ? reinterpret_cast<const uint32_t*>(s_cur + 8 * q_rb + wid * s6_rb) : nullptr;
        s2_eff = (cur_p6 || cur_us2 > 0.0f) ? (cur_us2 * scale) : ((*reinterpret_cast<const float*>(rp + s2_off)) * scale);
        for (int t = 0; t < n_k_tiles; ++t) {
          const int k_blk = (t << 5) + lane;
          if (k_blk < nb16) {
            const uint2 qw = *reinterpret_cast<const uint2*>(rp + (k_blk << 3));
            const uint8_t sc_b = cur_p6 ? nvfp4_p6_get_u8(s32, k_blk, cur_bo) : rp[sc_off + k_blk];
            const float bs = fp8_scale_to_f32_for_fp4(sc_b);
            float2 w[8];
            dequant_nvfp4_u2_f2_for_scale(qw, w);
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
              float dot = w[0].x * sx(m, t, 0, lane);
              dot = fmaf(w[0].y, sx(m, t, 1, lane), dot);
              dot = fmaf(w[1].x, sx(m, t, 2, lane), dot);
              dot = fmaf(w[1].y, sx(m, t, 3, lane), dot);
              dot = fmaf(w[2].x, sx(m, t, 4, lane), dot);
              dot = fmaf(w[2].y, sx(m, t, 5, lane), dot);
              dot = fmaf(w[3].x, sx(m, t, 6, lane), dot);
              dot = fmaf(w[3].y, sx(m, t, 7, lane), dot);
              dot = fmaf(w[4].x, sx(m, t, 8, lane), dot);
              dot = fmaf(w[4].y, sx(m, t, 9, lane), dot);
              dot = fmaf(w[5].x, sx(m, t, 10, lane), dot);
              dot = fmaf(w[5].y, sx(m, t, 11, lane), dot);
              dot = fmaf(w[6].x, sx(m, t, 12, lane), dot);
              dot = fmaf(w[6].y, sx(m, t, 13, lane), dot);
              dot = fmaf(w[7].x, sx(m, t, 14, lane), dot);
              dot = fmaf(w[7].y, sx(m, t, 15, lane), dot);
              acc[m] = fmaf(dot, bs, acc[m]);
            }
          }
        }
      }
    } else {
      const bool cur_p6 = P6 && (cur_p6_a != 0u);
      uint8_t* s_cur = st ? s_w1 : s_w0;
      const uint8_t* rp = cur_p6 ? (s_cur + wid * q_rb) : (s_cur + wid * mrb);
      const uint32_t* s32 = cur_p6 ? reinterpret_cast<const uint32_t*>(s_cur + 8 * q_rb + wid * s6_rb) : nullptr;
      s2_eff = (cur_p6 || cur_us2 > 0.0f) ? (cur_us2 * scale) : ((*reinterpret_cast<const float*>(rp + s2_off)) * scale);
      for (int t = 0; t < n_k_tiles; ++t) {
        const int k_blk = (t << 5) + lane;
        if (k_blk < nb16) {
          const uint2 qw = *reinterpret_cast<const uint2*>(rp + (k_blk << 3));
          const uint8_t sc_b = cur_p6 ? nvfp4_p6_get_u8(s32, k_blk, cur_bo) : rp[sc_off + k_blk];
          const float bs = fp8_scale_to_f32_for_fp4(sc_b);
          float2 w[8];
          dequant_nvfp4_u2_f2_for_scale(qw, w);
          #pragma unroll
          for (int m = 0; m < BM; ++m) {
            float dot = w[0].x * sx(m, t, 0, lane);
            dot = fmaf(w[0].y, sx(m, t, 1, lane), dot);
            dot = fmaf(w[1].x, sx(m, t, 2, lane), dot);
            dot = fmaf(w[1].y, sx(m, t, 3, lane), dot);
            dot = fmaf(w[2].x, sx(m, t, 4, lane), dot);
            dot = fmaf(w[2].y, sx(m, t, 5, lane), dot);
            dot = fmaf(w[3].x, sx(m, t, 6, lane), dot);
            dot = fmaf(w[3].y, sx(m, t, 7, lane), dot);
            dot = fmaf(w[4].x, sx(m, t, 8, lane), dot);
            dot = fmaf(w[4].y, sx(m, t, 9, lane), dot);
            dot = fmaf(w[5].x, sx(m, t, 10, lane), dot);
            dot = fmaf(w[5].y, sx(m, t, 11, lane), dot);
            dot = fmaf(w[6].x, sx(m, t, 12, lane), dot);
            dot = fmaf(w[6].y, sx(m, t, 13, lane), dot);
            dot = fmaf(w[7].x, sx(m, t, 14, lane), dot);
            dot = fmaf(w[7].y, sx(m, t, 15, lane), dot);
            acc[m] = fmaf(dot, bs, acc[m]);
          }
        }
      }
    }

    if (nxt >= t_end) strata_pdl_launch_dependents();
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      const float v = warp_reduce_sum(acc[m]);
      if (lane == 0 && m < m_cnt) yp[static_cast<size_t>(m_off + m) * ys + lr] = v * s2_eff;
    }
    st ^= 1;
    if (nxt < t_end) __syncthreads();
  }
}

// [W8-A] High-Occupancy Contiguous-Range 2-Stage cp.async.cg.L2::256B Dense NVFP4 GEMV for 2560 < cols <= 4096!
// Replaces 48-CTA atomic cp2_6k (BM=1) and single-buffered cp1_8r_6k (BM=2..5) on ssm_out & attn_o [2048, 4096]!
// 26.3..38.6 KB static SMEM -> guaranteed >= 2 CTAs/SM (96 CTAs = 16 warps/SM on GB10), 0 atomics, SMEM-cached x!
template <int BM, bool P6 = false>
__global__ __launch_bounds__(256, 2)
void k_gemm_nvfp4_cp2_4k(
    const uint8_t* __restrict__ w_ptr, int32_t rows, int32_t cols, int32_t row_bytes,
    const float* __restrict__ x_f32, int32_t m_off, int32_t m_cnt,
    float* __restrict__ y, int32_t y_stride, float scale,
    float us2 = 0.0f, uint8_t p6_bo = 0u) {
  constexpr int X_SLOTS = (BM == 1) ? 4 : BM;
  alignas(16) __shared__ uint8_t s_w[2][4 * 2320];  // 18,560 B (2 stages x 4 rows x <= 2320 B)
  __shared__ float s_x[X_SLOTS][16][65];            // 16,640 B (BM=1 full 4K x!) or BM * 4,160 B (BM=2..5)
  __shared__ float s_part[BM][4][2];
  __shared__ float s_s2[4];

  const int n_tiles = rows >> 2;
  const int beg = (n_tiles * static_cast<int>(blockIdx.x)) / static_cast<int>(gridDim.x);
  const int end = (n_tiles * (static_cast<int>(blockIdx.x) + 1)) / static_cast<int>(gridDim.x);
  if (beg >= end) return;

  const int tid    = threadIdx.x;
  const int r_loc  = tid >> 6;         // 0..3
  const int l64    = tid & 63;         // 0..63
  const int w2     = (tid >> 5) & 1;   // 0..1
  const int lane   = tid & 31;
  const int s_lane = tid >> 2;         // 0..63
  const int s_q4   = (tid & 3) << 2;   // 0, 4, 8, 12
  const int nb16   = cols >> 4;
  const int cols4  = cols >> 2;
  const int q_rb   = cols >> 1;
  const int s6_rb  = nvfp4_p6_s6_row_bytes(cols);
  const int sc_off = nvfp4_scale_off(cols);
  const int s2_off = nvfp4_s2_off(cols);
  const int u4_cnt = (4 * row_bytes) >> 4;
  const int q_u4   = (4 * q_rb) >> 4;
  const int s6_u4  = (4 * s6_rb) >> 4;
  const int n_k_tiles = (nb16 + 63) >> 6;  // <= 4 for cols <= 4096
  const float4* x4 = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(m_off) * cols);

  auto issue_tile = [&](int tile, int st) {
    uint8_t* dst = s_w[st];
    if constexpr (P6) {
      const uint8_t* q_src  = w_ptr + static_cast<size_t>(tile << 2) * q_rb;
      const uint8_t* s6_src = w_ptr + static_cast<size_t>(rows) * q_rb + static_cast<size_t>(tile << 2) * s6_rb;
      for (int i = tid; i < q_u4;  i += 256) cp_async_cg_16_l2(dst + (i << 4), q_src + (i << 4));
      for (int i = tid; i < s6_u4; i += 256) cp_async_cg_16_l2(dst + (4 * q_rb) + (i << 4), s6_src + (i << 4));
    } else {
      const uint8_t* src = w_ptr + static_cast<size_t>(tile << 2) * row_bytes;
      for (int i = tid; i < u4_cnt; i += 256) cp_async_cg_16_l2(dst + (i << 4), src + (i << 4));
    }
    cp_async_commit_v9();
  };

  // [M9-1A] Prefetch weight tile 0 BEFORE waiting on preceding GDN/Attn via Blackwell PDL!
  issue_tile(beg, 0);
  strata_pdl_wait();

  if constexpr (BM == 1) {
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
      if (t < n_k_tiles) {
        const int elem_off4 = (t << 8) + tid;
        if (elem_off4 < cols4) {
          const float4 xv = __ldg(x4 + elem_off4);
          s_x[t][s_q4 + 0][s_lane] = xv.x;
          s_x[t][s_q4 + 1][s_lane] = xv.y;
          s_x[t][s_q4 + 2][s_lane] = xv.z;
          s_x[t][s_q4 + 3][s_lane] = xv.w;
        }
      }
    }
  }

  int st = 0;

  for (int tile = beg; tile < end; ++tile) {
    const int nxt = tile + 1;
    if (nxt < end) { issue_tile(nxt, st ^ 1); cp_async_wait_v9<1>(); }
    else           { cp_async_wait_v9<0>(); }
    __syncthreads();

    const uint8_t* rp = P6 ? (s_w[st] + r_loc * q_rb) : (s_w[st] + r_loc * row_bytes);
    const uint32_t* s32 = P6 ? reinterpret_cast<const uint32_t*>(s_w[st] + 4 * q_rb + r_loc * s6_rb) : nullptr;
    if (l64 == 0) s_s2[r_loc] = (P6 || us2 > 0.0f) ? (us2 * scale) : ((*reinterpret_cast<const float*>(rp + s2_off)) * scale);

    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    if constexpr (BM == 1) {
      #pragma unroll
      for (int t = 0; t < 4; ++t) {
        if (t < n_k_tiles) {
          const int k_blk = (t << 6) + l64;
          if (k_blk < nb16) {
            const uint2 qw = *reinterpret_cast<const uint2*>(rp + (k_blk << 3));
            const uint8_t sc_b = P6 ? nvfp4_p6_get_u8(s32, k_blk, p6_bo) : rp[sc_off + k_blk];
            const float bs = fp8_scale_to_f32_for_fp4(sc_b);
            float2 w[8];
            dequant_nvfp4_u2_f2_for_scale(qw, w);
            float dot = w[0].x * s_x[t][0][l64];
            dot = fmaf(w[0].y, s_x[t][1][l64], dot);
            dot = fmaf(w[1].x, s_x[t][2][l64], dot);
            dot = fmaf(w[1].y, s_x[t][3][l64], dot);
            dot = fmaf(w[2].x, s_x[t][4][l64], dot);
            dot = fmaf(w[2].y, s_x[t][5][l64], dot);
            dot = fmaf(w[3].x, s_x[t][6][l64], dot);
            dot = fmaf(w[3].y, s_x[t][7][l64], dot);
            dot = fmaf(w[4].x, s_x[t][8][l64], dot);
            dot = fmaf(w[4].y, s_x[t][9][l64], dot);
            dot = fmaf(w[5].x, s_x[t][10][l64], dot);
            dot = fmaf(w[5].y, s_x[t][11][l64], dot);
            dot = fmaf(w[6].x, s_x[t][12][l64], dot);
            dot = fmaf(w[6].y, s_x[t][13][l64], dot);
            dot = fmaf(w[7].x, s_x[t][14][l64], dot);
            dot = fmaf(w[7].y, s_x[t][15][l64], dot);
            acc[0] = fmaf(dot, bs, acc[0]);
          }
        }
      }
    } else {
      for (int t = 0; t < n_k_tiles; ++t) {
        const int elem_off4 = (t << 8) + tid;
        if (elem_off4 < cols4) {
          #pragma unroll
          for (int m = 0; m < BM; ++m) {
            if (m < m_cnt) {
              const float4 xv = __ldg(x4 + static_cast<size_t>(m) * cols4 + elem_off4);
              s_x[m][s_q4 + 0][s_lane] = xv.x;
              s_x[m][s_q4 + 1][s_lane] = xv.y;
              s_x[m][s_q4 + 2][s_lane] = xv.z;
              s_x[m][s_q4 + 3][s_lane] = xv.w;
            }
          }
        }
        __syncthreads();
        const int k_blk = (t << 6) + l64;
        if (k_blk < nb16) {
          const uint2 qw = *reinterpret_cast<const uint2*>(rp + (k_blk << 3));
          const uint8_t sc_b = P6 ? nvfp4_p6_get_u8(s32, k_blk, p6_bo) : rp[sc_off + k_blk];
          const float bs = fp8_scale_to_f32_for_fp4(sc_b);
          float2 w[8];
          dequant_nvfp4_u2_f2_for_scale(qw, w);
          #pragma unroll
          for (int m = 0; m < BM; ++m) {
            float dot = w[0].x * s_x[m][0][l64];
            dot = fmaf(w[0].y, s_x[m][1][l64], dot);
            dot = fmaf(w[1].x, s_x[m][2][l64], dot);
            dot = fmaf(w[1].y, s_x[m][3][l64], dot);
            dot = fmaf(w[2].x, s_x[m][4][l64], dot);
            dot = fmaf(w[2].y, s_x[m][5][l64], dot);
            dot = fmaf(w[3].x, s_x[m][6][l64], dot);
            dot = fmaf(w[3].y, s_x[m][7][l64], dot);
            dot = fmaf(w[4].x, s_x[m][8][l64], dot);
            dot = fmaf(w[4].y, s_x[m][9][l64], dot);
            dot = fmaf(w[5].x, s_x[m][10][l64], dot);
            dot = fmaf(w[5].y, s_x[m][11][l64], dot);
            dot = fmaf(w[6].x, s_x[m][12][l64], dot);
            dot = fmaf(w[6].y, s_x[m][13][l64], dot);
            dot = fmaf(w[7].x, s_x[m][14][l64], dot);
            dot = fmaf(w[7].y, s_x[m][15][l64], dot);
            acc[m] = fmaf(dot, bs, acc[m]);
          }
        }
        if (t + 1 < n_k_tiles) __syncthreads();
      }
    }

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      const float v = warp_reduce_sum(acc[m]);
      if (lane == 0) s_part[m][r_loc][w2] = v;
    }
    __syncthreads();
    if (tile + 1 == end) strata_pdl_launch_dependents();
    if (tid < 4) {
      const int r = (tile << 2) + tid;
      const float s2v = s_s2[tid];
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (m < m_cnt) y[static_cast<size_t>(m_off + m) * y_stride + r] = (s_part[m][tid][0] + s_part[m][tid][1]) * s2v;
      }
    }
    st ^= 1;
  }
}

// V9.3 Dense NVFP4 GEMV for 2560 < cols <= 6144 at BM==1 (ssm_out & attn_o -> 232 GB/s Spark / high-BW RTX 5090!)
// USE_STATIC=true eliminates global ws_ctr atomic contention on high-SM GPUs!
template <int BM, bool USE_STATIC = false, bool P6 = false>
__global__ __launch_bounds__(256, 2)
void k_gemm_nvfp4_cp2_6k(
    const uint8_t* __restrict__ w_ptr, int32_t rows, int32_t cols, int32_t row_bytes,
    const float* __restrict__ x_f32, int32_t m_off, int32_t m_cnt,
    float* __restrict__ y, int32_t y_stride, float scale, int32_t ws_slot = 0,
    float us2 = 0.0f, uint8_t p6_bo = 0u) {
  int32_t* const ws_ctr = g_strata_ws_ctr + ((ws_slot & 7) << 3);
  alignas(16) __shared__ uint8_t s_w[2][4 * 3472];  // 27,776 B
  __shared__ float s_part[BM][4][2];
  __shared__ float s_s2[4];
  __shared__ int s_tile;

  const int tid    = threadIdx.x;
  const int r_loc  = tid >> 6;         // 0..3
  const int l64    = tid & 63;         // 0..63
  const int w2     = (tid >> 5) & 1;   // 0..1
  const int lane   = tid & 31;
  const int nb16   = cols >> 4;
  const int cols4  = cols >> 2;
  const int q_rb   = cols >> 1;
  const int s6_rb  = nvfp4_p6_s6_row_bytes(cols);
  const int sc_off = nvfp4_scale_off(cols);
  const int s2_off = nvfp4_s2_off(cols);
  const int n_tiles = rows >> 2;
  const int u4_cnt  = (4 * row_bytes) >> 4;
  const int q_u4    = (4 * q_rb) >> 4;
  const int s6_u4   = (4 * s6_rb) >> 4;
  const float4* x4 = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(m_off) * cols);

  auto issue_tile = [&](int tile, int st) {
    uint8_t* dst = s_w[st];
    if constexpr (P6) {
      const uint8_t* q_src  = w_ptr + static_cast<size_t>(tile << 2) * q_rb;
      const uint8_t* s6_src = w_ptr + static_cast<size_t>(rows) * q_rb + static_cast<size_t>(tile << 2) * s6_rb;
      for (int i = tid; i < q_u4;  i += 256) cp_async_cg_16_l2(dst + (i << 4), q_src + (i << 4));
      for (int i = tid; i < s6_u4; i += 256) cp_async_cg_16_l2(dst + (4 * q_rb) + (i << 4), s6_src + (i << 4));
    } else {
      const uint8_t* src = w_ptr + static_cast<size_t>(tile << 2) * row_bytes;
      for (int i = tid; i < u4_cnt; i += 256) cp_async_cg_16_l2(dst + (i << 4), src + (i << 4));
    }
    cp_async_commit_v9();
  };

  int tile = USE_STATIC ? static_cast<int>(blockIdx.x) : grab_ws_tile(ws_ctr, &s_tile);
  if (tile < n_tiles) {
    issue_tile(tile, 0);
    int st = 0;
    for (;;) {
      const int nxt = USE_STATIC ? (tile + static_cast<int>(gridDim.x)) : grab_ws_tile(ws_ctr, &s_tile);
      if (nxt < n_tiles) { issue_tile(nxt, st ^ 1); cp_async_wait_v9<1>(); }
      else               { cp_async_wait_v9<0>(); }
      __syncthreads();

      const uint8_t* rp = P6 ? (s_w[st] + r_loc * q_rb) : (s_w[st] + r_loc * row_bytes);
      const uint32_t* s32 = P6 ? reinterpret_cast<const uint32_t*>(s_w[st] + 4 * q_rb + r_loc * s6_rb) : nullptr;
      if (l64 == 0) s_s2[r_loc] = (P6 || us2 > 0.0f) ? (us2 * scale) : ((*reinterpret_cast<const float*>(rp + s2_off)) * scale);
      float acc[BM];
      #pragma unroll
      for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

      for (int k_blk = l64; k_blk < nb16; k_blk += 64) {
        const uint2 qw = *reinterpret_cast<const uint2*>(rp + (k_blk << 3));
        const uint8_t sc_b = P6 ? nvfp4_p6_get_u8(s32, k_blk, p6_bo) : rp[sc_off + k_blk];
        const float bs = fp8_scale_to_f32_for_fp4(sc_b);
        float2 w[8];
        dequant_nvfp4_u2_f2_for_scale(qw, w);
        const int k4 = k_blk << 2;
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          const float4* xp = x4 + static_cast<size_t>(m) * cols4 + k4;
          const float4 a0 = __ldg(xp + 0), a1 = __ldg(xp + 1), a2 = __ldg(xp + 2), a3 = __ldg(xp + 3);
          float dot = w[0].x * a0.x;
          dot = fmaf(w[0].y, a0.y, dot); dot = fmaf(w[1].x, a0.z, dot); dot = fmaf(w[1].y, a0.w, dot);
          dot = fmaf(w[2].x, a1.x, dot); dot = fmaf(w[2].y, a1.y, dot); dot = fmaf(w[3].x, a1.z, dot); dot = fmaf(w[3].y, a1.w, dot);
          dot = fmaf(w[4].x, a2.x, dot); dot = fmaf(w[4].y, a2.y, dot); dot = fmaf(w[5].x, a2.z, dot); dot = fmaf(w[5].y, a2.w, dot);
          dot = fmaf(w[6].x, a3.x, dot); dot = fmaf(w[6].y, a3.y, dot); dot = fmaf(w[7].x, a3.z, dot); dot = fmaf(w[7].y, a3.w, dot);
          acc[m] = fmaf(dot, bs, acc[m]);
        }
      }
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) s_part[m][r_loc][w2] = v;
      }
      __syncthreads();
      if (tid < 4) {
        const int r = (tile << 2) + tid;
        const float s2v = s_s2[tid];
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          if (m < m_cnt) y[static_cast<size_t>(m_off + m) * y_stride + r] = (s_part[m][tid][0] + s_part[m][tid][1]) * s2v;
        }
      }
      if (nxt >= n_tiles) break;
      tile = nxt;
      st ^= 1;
    }
  }
  if constexpr (!USE_STATIC) finish_ws_tile(ws_ctr);
}

// V9.3 Multi-Token (BM=2..5) 8-Row/CTA cp.async 6K NVFP4 GEMV (47.4 us = 187.4 GB/s on M=4, 100% bit-exact vs cp2_6k<1>!)
template <int BM, bool P6 = false>
__global__ __launch_bounds__(256, 2)
void k_gemm_nvfp4_cp1_8r_6k(
    const uint8_t* __restrict__ w_ptr, int32_t rows, int32_t cols, int32_t row_bytes,
    const float* __restrict__ x_f32, int32_t m_off, int32_t m_cnt,
    float* __restrict__ y, int32_t y_stride, float scale,
    float us2 = 0.0f, uint8_t p6_bo = 0u) {
  alignas(16) __shared__ uint8_t s_w[8 * 3472];   // 27,776 B (8 contiguous rows = 2 rows/64-lane group!)
  __shared__ float s_x[BM][16][65];               // BM * 4,160 B (<= 20,800 B for BM=5 -> <= 48.7 KB total!)
  __shared__ float s_part[BM][8][2];
  __shared__ float s_s2[8];

  const int tid    = threadIdx.x;
  const int r_loc  = tid >> 6;         // 0..3
  const int l64    = tid & 63;         // 0..63
  const int w2     = (tid >> 5) & 1;   // 0..1
  const int lane   = tid & 31;
  const int s_lane = tid >> 2;         // 0..63
  const int s_q4   = (tid & 3) << 2;   // 0, 4, 8, 12
  const int nb16   = cols >> 4;
  const int cols4  = cols >> 2;
  const int q_rb   = cols >> 1;
  const int s6_rb  = nvfp4_p6_s6_row_bytes(cols);
  const int sc_off = nvfp4_scale_off(cols);
  const int s2_off = nvfp4_s2_off(cols);
  const int n_tiles = rows >> 3;
  const int u4_cnt  = (8 * row_bytes) >> 4;
  const int q_u4    = (8 * q_rb) >> 4;
  const int s6_u4   = (8 * s6_rb) >> 4;
  const int n_k_tiles = (nb16 + 63) >> 6;
  const float4* x4 = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(m_off) * cols);

  for (int tile = blockIdx.x; tile < n_tiles; tile += gridDim.x) {
    if constexpr (P6) {
      const uint8_t* q_src  = w_ptr + static_cast<size_t>(tile << 3) * q_rb;
      const uint8_t* s6_src = w_ptr + static_cast<size_t>(rows) * q_rb + static_cast<size_t>(tile << 3) * s6_rb;
      for (int i = tid; i < q_u4;  i += 256) cp_async_cg_16_l2(s_w + (i << 4), q_src + (i << 4));
      for (int i = tid; i < s6_u4; i += 256) cp_async_cg_16_l2(s_w + (8 * q_rb) + (i << 4), s6_src + (i << 4));
    } else {
      const uint8_t* src = w_ptr + static_cast<size_t>(tile << 3) * row_bytes;
      for (int i = tid; i < u4_cnt; i += 256) cp_async_cg_16_l2(s_w + (i << 4), src + (i << 4));
    }
    cp_async_commit_v9();
    cp_async_wait_v9<0>();
    __syncthreads();

    const uint8_t* rp0 = P6 ? (s_w + r_loc * q_rb) : (s_w + r_loc * row_bytes);
    const uint8_t* rp1 = P6 ? (s_w + (r_loc + 4) * q_rb) : (s_w + (r_loc + 4) * row_bytes);
    const uint32_t* s32_0 = P6 ? reinterpret_cast<const uint32_t*>(s_w + 8 * q_rb + r_loc * s6_rb) : nullptr;
    const uint32_t* s32_1 = P6 ? reinterpret_cast<const uint32_t*>(s_w + 8 * q_rb + (r_loc + 4) * s6_rb) : nullptr;
    if (l64 == 0) {
      s_s2[r_loc]     = (P6 || us2 > 0.0f) ? (us2 * scale) : ((*reinterpret_cast<const float*>(rp0 + s2_off)) * scale);
      s_s2[r_loc + 4] = (P6 || us2 > 0.0f) ? (us2 * scale) : ((*reinterpret_cast<const float*>(rp1 + s2_off)) * scale);
    }
    float acc0[BM], acc1[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    for (int t = 0; t < n_k_tiles; ++t) {
      const int elem_off4 = (t << 8) + tid;
      if (elem_off4 < cols4) {
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          if (m < m_cnt) {
            const float4 xv = __ldg(x4 + static_cast<size_t>(m) * cols4 + elem_off4);
            s_x[m][s_q4 + 0][s_lane] = xv.x;
            s_x[m][s_q4 + 1][s_lane] = xv.y;
            s_x[m][s_q4 + 2][s_lane] = xv.z;
            s_x[m][s_q4 + 3][s_lane] = xv.w;
          }
        }
      }
      __syncthreads();
      const int k_blk = (t << 6) + l64;
      if (k_blk < nb16) {
        auto do_r = [&](const uint8_t* rp, const uint32_t* s32, float acc[BM]) {
          const uint2 qw = *reinterpret_cast<const uint2*>(rp + (k_blk << 3));
          const uint8_t sc_b = P6 ? nvfp4_p6_get_u8(s32, k_blk, p6_bo) : rp[sc_off + k_blk];
          float dot[BM];
          {
            float2 w[4];
            dequant_nvfp4_u32_f2_for_scale_fast(qw.x, w);
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
              float d = w[0].x * s_x[m][0][l64];
              d = fmaf(w[0].y, s_x[m][1][l64], d); d = fmaf(w[1].x, s_x[m][2][l64], d); d = fmaf(w[1].y, s_x[m][3][l64], d);
              d = fmaf(w[2].x, s_x[m][4][l64], d); d = fmaf(w[2].y, s_x[m][5][l64], d); d = fmaf(w[3].x, s_x[m][6][l64], d); d = fmaf(w[3].y, s_x[m][7][l64], d);
              dot[m] = d;
            }
          }
          {
            const float bs = nvfp4_fp8_sc_for_fp4_fast(sc_b);
            float2 w[4];
            dequant_nvfp4_u32_f2_for_scale_fast(qw.y, w);
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
              float d = dot[m];
              d = fmaf(w[0].x, s_x[m][8][l64], d);  d = fmaf(w[0].y, s_x[m][9][l64], d);  d = fmaf(w[1].x, s_x[m][10][l64], d); d = fmaf(w[1].y, s_x[m][11][l64], d);
              d = fmaf(w[2].x, s_x[m][12][l64], d); d = fmaf(w[2].y, s_x[m][13][l64], d); d = fmaf(w[3].x, s_x[m][14][l64], d); d = fmaf(w[3].y, s_x[m][15][l64], d);
              acc[m] = fmaf(d, bs, acc[m]);
            }
          }
        };
        do_r(rp0, s32_0, acc0);
        do_r(rp1, s32_1, acc1);
      }
      if (t + 1 < n_k_tiles) __syncthreads();
    }
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      const float v0 = warp_reduce_sum(acc0[m]);
      const float v1 = warp_reduce_sum(acc1[m]);
      if (lane == 0) {
        s_part[m][r_loc][w2]     = v0;
        s_part[m][r_loc + 4][w2] = v1;
      }
    }
    __syncthreads();
    if (tid < 8) {
      const int r = (tile << 3) + tid;
      const float s2v = s_s2[tid];
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (m < m_cnt) y[static_cast<size_t>(m_off + m) * y_stride + r] = (s_part[m][tid][0] + s_part[m][tid][1]) * s2v;
      }
    }
    if (tile + gridDim.x < n_tiles) __syncthreads();
  }
}

// V9.2/V12.9 Small-K NVFP4 GEMV for cols <= 768 (shexp_down 2560x768, rb<=448; static grid -> 100% safe on copy_stream!)
template <int BM, bool P6 = false>
__global__ __launch_bounds__(256, 2)
void k_gemm_nvfp4_cp2_smallk(
    const uint8_t* __restrict__ w_ptr, int32_t rows, int32_t cols, int32_t row_bytes,
    const float* __restrict__ x_f32, int32_t m_off, int32_t m_cnt,
    float* __restrict__ y, int32_t y_stride, float scale,
    float us2 = 0.0f, uint8_t p6_bo = 0u) {
  alignas(16) __shared__ uint8_t s_w[2][16 * 448];  // 14,336 B (supports cols <= 768, rb <= 448!)
  __shared__ float s_xa[BM][3][16][17];             // up to 16,320 B for BM=5

  const int tid    = threadIdx.x;
  const int hw     = tid >> 4;
  const int lane16 = tid & 15;
  const int nb16   = cols >> 4;
  const int cols4  = cols >> 2;
  const int q_rb   = cols >> 1;
  const int s6_rb  = nvfp4_p6_s6_row_bytes(cols);
  const int sc_off = nvfp4_scale_off(cols);
  const int s2_off = nvfp4_s2_off(cols);
  const float4* x4 = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(m_off) * cols);

  const int n_tiles = rows >> 4;
  int tile = blockIdx.x;
  if (tile >= n_tiles) return;

  const int u4_cnt  = (16 * row_bytes) >> 4;
  const int q_u4    = (16 * q_rb) >> 4;
  const int s6_u4   = (16 * s6_rb) >> 4;
  auto issue_tile = [&](int tile_i, int st) {
    uint8_t* dst = s_w[st];
    if constexpr (P6) {
      const uint8_t* q_src  = w_ptr + static_cast<size_t>(tile_i << 4) * q_rb;
      const uint8_t* s6_src = w_ptr + static_cast<size_t>(rows) * q_rb + static_cast<size_t>(tile_i << 4) * s6_rb;
      if (tid < q_u4)        cp_async_cg_16_l2(dst + (tid << 4), q_src + (tid << 4));
      if (tid + 256 < q_u4)  cp_async_cg_16_l2(dst + ((tid + 256) << 4), q_src + ((tid + 256) << 4));
      if (tid < s6_u4)       cp_async_cg_16_l2(dst + (16 * q_rb) + (tid << 4), s6_src + (tid << 4));
    } else {
      const uint8_t* src = w_ptr + static_cast<size_t>(tile_i << 4) * row_bytes;
      if (tid < u4_cnt) cp_async_cg_16_l2(dst + (tid << 4), src + (tid << 4));
      if (tid + 256 < u4_cnt) cp_async_cg_16_l2(dst + ((tid + 256) << 4), src + ((tid + 256) << 4));
    }
    cp_async_commit_v9();
  };

  // [M9-1A] Prefetch weight tile 0 BEFORE waiting on preceding ShExp GU / upstream kernel via Blackwell PDL!
  issue_tile(tile, 0);
  strata_pdl_wait();

  if (tid < cols4) {
    const int blk16  = tid >> 2;
    const int t_idx  = blk16 >> 4;
    const int s_lane = blk16 & 15;
    const int s_q4   = (tid & 3) << 2;
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      if (m < m_cnt) {
        const float4 xv = __ldg(x4 + static_cast<size_t>(m) * cols4 + tid);
        s_xa[m][t_idx][s_q4 + 0][s_lane] = xv.x;
        s_xa[m][t_idx][s_q4 + 1][s_lane] = xv.y;
        s_xa[m][t_idx][s_q4 + 2][s_lane] = xv.z;
        s_xa[m][t_idx][s_q4 + 3][s_lane] = xv.w;
      }
    }
  }

  int st = 0;

  for (; tile < n_tiles; tile += gridDim.x) {
    const int nxt = tile + gridDim.x;
    if (nxt < n_tiles) { issue_tile(nxt, st ^ 1); cp_async_wait_v9<1>(); }
    else               { cp_async_wait_v9<0>(); }
    __syncthreads();

    const uint8_t* rp = P6 ? (s_w[st] + hw * q_rb) : (s_w[st] + hw * row_bytes);
    const uint32_t* s32 = P6 ? reinterpret_cast<const uint32_t*>(s_w[st] + 16 * q_rb + hw * s6_rb) : nullptr;
    const float s2 = (P6 || us2 > 0.0f) ? (us2 * scale) : ((*reinterpret_cast<const float*>(rp + s2_off)) * scale);
    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    #pragma unroll
    for (int ti = 0; ti < 3; ++ti) {
      const int k_blk = (ti << 4) + lane16;
      if (k_blk < nb16) {
        const uint2 qw = *reinterpret_cast<const uint2*>(rp + (k_blk << 3));
        const uint8_t sc_b = P6 ? nvfp4_p6_get_u8(s32, k_blk, p6_bo) : rp[sc_off + k_blk];
        const float bs = fp8_scale_to_f32_for_fp4(sc_b);
        float2 w[8];
        dequant_nvfp4_u2_f2_for_scale(qw, w);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          float xv[16];
          #pragma unroll
          for (int q = 0; q < 16; ++q) xv[q] = s_xa[m][ti][q][lane16];
          acc[m] = fmaf(dot_nvfp4_f2_f16(w, xv), bs, acc[m]);
        }
      }
    }

    const int r = (tile << 4) + hw;
    if (nxt >= n_tiles) strata_pdl_launch_dependents();
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      float v = acc[m];
      v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
      v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
      v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
      v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
      if (lane16 == 0 && m < m_cnt) y[static_cast<size_t>(m_off + m) * y_stride + r] = v * s2;
    }
    st ^= 1;
    if (nxt < n_tiles) __syncthreads();
  }
}

// [W8-A] Kill-switch helper for Wave 8A MoE & ShExp optimizations (STRATA_NO_W8_MOE=1)
static inline bool strata_no_w8_moe() {
  static const bool v = (getenv("STRATA_NO_W8_MOE") && atoi(getenv("STRATA_NO_W8_MOE")) != 0);
  return v;
}

// [PR-QWEN-90-P3] Finer M=1 NVFP4 MoE Down wave tiling (8 rows/tile, 6xSM occupancy) + shexp-first scheduling.
// Default ON on sms >= 80 (GB10 48 SMs stays OFF). Kill-switch: NEUTR_QWEN_MOE_M1_FINE=0|1.
static inline bool strata_qwen_moe_m1_fine() {
  static const bool v = []() {
    if (const char* ev = getenv("NEUTR_QWEN_MOE_M1_FINE"); ev && ev[0]) return atoi(ev) != 0;
#ifndef STRATA_HIP_AMD
    return strata_cuda_num_sms() >= 80;
#else
    return false;
#endif
  }();
  return v;
}

// V9.3 / [W8-A] Shared-Expert NVFP4 Gate||Up + SwiGLU + Exact-Wave-0 Gate CTA (tight MAX_RB=1168/MAX_KT=4 for cols<=2048!)
template <int BM, bool P6 = false, int MAX_RB = 1456, int MAX_KT = 5>
__global__ __launch_bounds__(256, (BM == 1 || (BM <= 3 && MAX_RB <= 1168)) ? 2 : 1)
void k_shexp_gu_nvfp4_cp2(
    const uint8_t* __restrict__ gate_ptr, int32_t gate_rb,
    const uint8_t* __restrict__ up_ptr,   int32_t up_rb,
    int32_t inter, int32_t cols, int32_t n_gu_ctas,
    const float* __restrict__ x_f32, int32_t m_off, int32_t m_cnt,
    float* __restrict__ out_act_f32,
    const float* __restrict__ shexp_gate_w, float* __restrict__ shexp_gate_s,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    uint8_t gate_p6 = 0u, uint8_t gate_bo = 0u, float gate_us2 = 0.0f,
    uint8_t up_p6 = 0u,   uint8_t up_bo = 0u,   float up_us2 = 0.0f) {
  if (static_cast<int>(blockIdx.x) == n_gu_ctas) {
    if (!shexp_gate_w || !shexp_gate_s) return;
    strata_pdl_wait();
    const int h4 = cols >> 2;
    const float4* w4 = reinterpret_cast<const float4*>(shexp_gate_w);
    const float4* x4 = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(m_off) * cols);
    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;
    for (int i = threadIdx.x; i < h4; i += 256) {
      const float4 wv = ldg_cs_f4(w4 + i);
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (m < m_cnt) {
          const float4 xv = __ldg(x4 + static_cast<size_t>(m) * h4 + i);
          acc[m] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[m]))));
        }
      }
    }
    __shared__ float smem[BM][8];
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      const float v = warp_reduce_sum(acc[m]);
      if (lane == 0) smem[m][wid] = v;
    }
    __syncthreads();
    strata_pdl_launch_dependents();
    if (threadIdx.x < m_cnt) {
      const int m = threadIdx.x;
      const float tot = smem[m][0] + smem[m][1] + smem[m][2] + smem[m][3] +
                        smem[m][4] + smem[m][5] + smem[m][6] + smem[m][7];
      float ex = 0.0f, tl = 0.0f;
      shexp_gate_s[m_off + m] = eval_sigmoid(is_neutr, tbl, tot, &ex, &tl);
      if (is_neutr) {
        if (ex != 0.0f) atomicAdd(d_ex + CH_MOE_MLP, ex);
        if (tl != 0.0f) atomicAdd(d_tl + CH_MOE_MLP, tl);
      }
    }
    return;
  }

  extern __shared__ uint8_t s_dyn[];
  alignas(16) __shared__ uint8_t s_gu_st[(BM == 1) ? 2 : 1][(BM == 1) ? (8 * MAX_RB) : 16];
  __shared__ float s_x_st[(BM == 1) ? MAX_KT : 1][(BM == 1) ? 16 : 1][(BM == 1) ? 33 : 1];
  __shared__ float s_up[BM][4];

  uint8_t* s_gu0 = (BM == 1) ? s_gu_st[0] : s_dyn;
  uint8_t* s_gu1 = (BM == 1) ? s_gu_st[1] : (s_dyn + 8 * MAX_RB);
  float* s_xf    = (BM == 1) ? &s_x_st[0][0][0] : reinterpret_cast<float*>(s_dyn + 2 * 8 * MAX_RB);
  auto sx = [&](int m, int t, int q, int l) -> float& {
    return s_xf[(((m * MAX_KT + t) * 16) + q) * 33 + l];
  };

  const int tid    = threadIdx.x;
  const int wid    = tid >> 5;
  const int lane   = tid & 31;
  const int t128   = tid & 127;
  const int nb16   = cols >> 4;
  const int cols4  = cols >> 2;
  const int q_rb   = cols >> 1;
  const int s6_rb  = nvfp4_p6_s6_row_bytes(cols);
  const int sc_off = nvfp4_scale_off(cols);
  const int s2_off = nvfp4_s2_off(cols);
  const float4* x4 = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(m_off) * cols);

  const int n_tiles = inter >> 2;
  int tile = blockIdx.x;
  if (tile >= n_tiles) return;

  const int u4_half = (4 * gate_rb) >> 4;
  const int q_u4_h  = (4 * q_rb) >> 4;
  const int s6_u4_h = (4 * s6_rb) >> 4;
  const bool is_u = (tid >= 128);
  const bool load_p6 = P6 && ((is_u ? up_p6 : gate_p6) != 0u);
  auto issue_tile = [&](int tile_i, int st) {
    uint8_t* dst = (st ? s_gu1 : s_gu0) + (is_u ? (4 * gate_rb) : 0);
    const uint8_t* base_p = is_u ? up_ptr : gate_ptr;
    if (load_p6) {
      const uint8_t* q_src  = base_p + static_cast<size_t>(tile_i << 2) * q_rb;
      const uint8_t* s6_src = base_p + static_cast<size_t>(inter) * q_rb + static_cast<size_t>(tile_i << 2) * s6_rb;
      for (int i = t128; i < q_u4_h;  i += 128) cp_async_cg_16_l2(dst + (i << 4), q_src + (i << 4));
      for (int i = t128; i < s6_u4_h; i += 128) cp_async_cg_16_l2(dst + (4 * q_rb) + (i << 4), s6_src + (i << 4));
    } else {
      const uint8_t* src = base_p + static_cast<size_t>(tile_i << 2) * (is_u ? up_rb : gate_rb);
      for (int i = t128; i < u4_half; i += 128) cp_async_cg_16_l2(dst + (i << 4), src + (i << 4));
    }
    cp_async_commit_v9();
  };

  // [M9-1A] Prefetch ShExp Gate||Up tile 0 BEFORE waiting on HC_UP via Blackwell PDL!
  issue_tile(tile, 0);
  strata_pdl_wait();

  #pragma unroll
  for (int m = 0; m < BM; ++m) {
    if (m < m_cnt) {
      for (int j = tid; j < cols4; j += 256) {
        const int blk16 = j >> 2;
        const int t_idx = blk16 >> 5;
        const int sl    = blk16 & 31;
        const int sq    = (j & 3) << 2;
        const float4 xv = __ldg(x4 + static_cast<size_t>(m) * cols4 + j);
        sx(m, t_idx, sq + 0, sl) = xv.x;
        sx(m, t_idx, sq + 1, sl) = xv.y;
        sx(m, t_idx, sq + 2, sl) = xv.z;
        sx(m, t_idx, sq + 3, sl) = xv.w;
      }
    }
  }

  int st = 0;
  const int n_k_tiles = (nb16 + 31) >> 5;
  const bool w_is_u = (wid >= 4);
  const int  w_rloc = wid & 3;
  const bool w_p6   = P6 && ((w_is_u ? up_p6 : gate_p6) != 0u);
  const uint8_t w_bo = w_is_u ? up_bo : gate_bo;
  const float w_us2  = w_is_u ? up_us2 : gate_us2;
  float ex = 0.0f, tl = 0.0f;

  for (; tile < n_tiles; tile += n_gu_ctas) {
    const int nxt = tile + n_gu_ctas;
    if (nxt < n_tiles) { issue_tile(nxt, st ^ 1); cp_async_wait_v9<1>(); }
    else               { cp_async_wait_v9<0>(); }
    __syncthreads();

    uint8_t* half_p = (st ? s_gu1 : s_gu0) + (w_is_u ? (4 * gate_rb) : 0);
    const uint8_t* rp = w_p6 ? (half_p + w_rloc * q_rb) : (half_p + w_rloc * gate_rb);
    const uint32_t* s32 = w_p6 ? reinterpret_cast<const uint32_t*>(half_p + 4 * q_rb + w_rloc * s6_rb) : nullptr;
    const float s2 = (w_p6 || w_us2 > 0.0f) ? w_us2 : (*reinterpret_cast<const float*>(rp + s2_off));
    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    for (int t = 0; t < n_k_tiles; ++t) {
      const int k_blk = (t << 5) + lane;
      if (k_blk < nb16) {
        const uint2 qw = *reinterpret_cast<const uint2*>(rp + (k_blk << 3));
        const uint8_t sc_b = w_p6 ? nvfp4_p6_get_u8(s32, k_blk, w_bo) : rp[sc_off + k_blk];
        const float bs = fp8_scale_to_f32_for_fp4(sc_b);
        float2 w[8];
        dequant_nvfp4_u2_f2_for_scale(qw, w);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          float dot = w[0].x * sx(m, t, 0, lane);
          dot = fmaf(w[0].y, sx(m, t, 1, lane), dot);
          dot = fmaf(w[1].x, sx(m, t, 2, lane), dot);
          dot = fmaf(w[1].y, sx(m, t, 3, lane), dot);
          dot = fmaf(w[2].x, sx(m, t, 4, lane), dot);
          dot = fmaf(w[2].y, sx(m, t, 5, lane), dot);
          dot = fmaf(w[3].x, sx(m, t, 6, lane), dot);
          dot = fmaf(w[3].y, sx(m, t, 7, lane), dot);
          dot = fmaf(w[4].x, sx(m, t, 8, lane), dot);
          dot = fmaf(w[4].y, sx(m, t, 9, lane), dot);
          dot = fmaf(w[5].x, sx(m, t, 10, lane), dot);
          dot = fmaf(w[5].y, sx(m, t, 11, lane), dot);
          dot = fmaf(w[6].x, sx(m, t, 12, lane), dot);
          dot = fmaf(w[6].y, sx(m, t, 13, lane), dot);
          dot = fmaf(w[7].x, sx(m, t, 14, lane), dot);
          dot = fmaf(w[7].y, sx(m, t, 15, lane), dot);
          acc[m] = fmaf(dot, bs, acc[m]);
        }
      }
    }
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      const float v = warp_reduce_sum(acc[m]) * s2;
      acc[m] = v;
      if (lane == 0 && wid >= 4) s_up[m][wid - 4] = v;
    }
    __syncthreads();
    if (nxt >= n_tiles) strata_pdl_launch_dependents();
    if (lane == 0 && wid < 4) {
      const int r = (tile << 2) + wid;
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (m < m_cnt) {
          out_act_f32[static_cast<size_t>(m_off + m) * inter + r] =
              eval_silu(is_neutr, tbl, acc[m], &ex, &tl) * s_up[m][wid];
        }
      }
    }
    st ^= 1;
    if (nxt < n_tiles) __syncthreads();
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_MOE_MLP);
}


}  // namespace strata
#endif  // STRATA_GPU
