// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/common/ggml_quant_kernels.cuh.
#pragma once

#include <type_traits>

#ifdef STRATA_GPU
namespace strata {

// Wave-10 v7 FUSED HC_COMBINE + GROUPED_RMSNORM + Q8_1(xn)!
// Eliminates 48 attn->ffn kernel launches + 48x 40 KB res_hc HBM round-trips!
__global__ __launch_bounds__(512)
void k_hc_combine_rmsnorm_q8_1_batch(
    float* __restrict__ res_hc,
    const float* __restrict__ block_out,
    const float* __restrict__ inject,
    const float* __restrict__ next_gamma,
    float* __restrict__ y_xn,
    Q8_1Mat y_q,
    int32_t hidden, int32_t hc, float eps,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl) {
  const int s = blockIdx.x;
  const int m = blockIdx.y;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;

  __shared__ float s_ws;
  __shared__ float smem[16];
  __shared__ float inv_rms;
  if (tid == 0) {
    float ex_i = 0.0f, tl_i = 0.0f;
    s_ws = 2.0f * eval_sigmoid(is_neutr, tbl, inject[m * hc + s], &ex_i, &tl_i);
    if (is_neutr) {
      if (ex_i != 0.0f) atomicAdd(d_ex + CH_HC_SIG_INJECT, ex_i);
      if (tl_i != 0.0f) atomicAdd(d_tl + CH_HC_SIG_INJECT, tl_i);
    }
  }
  __syncthreads();
  const float ws = s_ws;
  const size_t row_off = (static_cast<size_t>(m) * hc + s) * hidden;
  float* rh = res_hc + row_off;
  const float* bo = block_out + static_cast<size_t>(m) * hidden;
  const float* gg = next_gamma + static_cast<size_t>(s) * hidden;
  float* yg = y_xn + row_off;

  float sq = 0.0f;
  float rx[5];
  const bool cache_5 = (hidden <= 2560);
  if (cache_5) {
    #pragma unroll
    for (int it = 0; it < 5; ++it) {
      const int i = (it << 9) + tid;
      float v = 0.0f;
      if (i < hidden) {
        v = fmaf(__ldg(bo + i), ws, rh[i]);
        rh[i] = v;
        sq = fmaf(v, v, sq);
      }
      rx[it] = v;
    }
  } else {
    for (int i = tid; i < hidden; i += 512) {
      const float v = fmaf(__ldg(bo + i), ws, rh[i]);
      rh[i] = v;
      sq = fmaf(v, v, sq);
    }
  }

  sq = warp_reduce_sum(sq);
  if (lane == 0) smem[wid] = sq;
  __syncthreads();
  if (wid == 0) {
    float ws_sq = (lane < 16) ? smem[lane] : 0.0f;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) ws_sq += __shfl_xor_sync(0xFFFFFFFFu, ws_sq, off);
    if (lane == 0) {
      const float mean_sq = ws_sq / static_cast<float>(hidden) + eps;
      float ex_r = 0.0f, tl_r = 0.0f;
      inv_rms = eval_rsqrt(is_neutr, tbl, mean_sq, &ex_r, &tl_r);
      if (is_neutr) {
        if (ex_r != 0.0f) atomicAdd(d_ex + CH_RMS_HC, ex_r);
        if (tl_r != 0.0f) atomicAdd(d_tl + CH_RMS_HC, tl_r);
      }
    }
  }
  __syncthreads();
  const float ir = inv_rms;
  const int tot_nb32 = (hc * hidden) >> 5;
  if (cache_5) {
    #pragma unroll
    for (int it = 0; it < 5; ++it) {
      const int base = it << 9;
      if (base >= hidden) break;
      const int i = base + tid;
      float v = 0.0f;
      if (i < hidden) {
        v = rx[it] * ir * __ldg(gg + i);
        yg[i] = v;
      }
      if (y_q.q != nullptr && (base + (tid & ~31)) < hidden) {
        const int blk_off = base + (tid & ~31);
        const int b32_in_row = (s * hidden + blk_off) >> 5;
        quant32_warp(v, lane, y_q.q + row_off + blk_off,
                     y_q.q_lo ? (y_q.q_lo + row_off + blk_off) : nullptr,
                     y_q.ds32 + static_cast<size_t>(m) * tot_nb32 + b32_in_row);
      }
    }
  } else {
    for (int base = 0; base < hidden; base += 512) {
      const int i = base + tid;
      float v = 0.0f;
      if (i < hidden) {
        v = rh[i] * ir * __ldg(gg + i);
        yg[i] = v;
      }
      if (y_q.q != nullptr && (base + (tid & ~31)) < hidden) {
        const int blk_off = base + (tid & ~31);
        const int b32_in_row = (s * hidden + blk_off) >> 5;
        quant32_warp(v, lane, y_q.q + row_off + blk_off,
                     y_q.q_lo ? (y_q.q_lo + row_off + blk_off) : nullptr,
                     y_q.ds32 + static_cast<size_t>(m) * tot_nb32 + b32_in_row);
      }
    }
  }
}

// Wave V13.4 Native FP8 (E4M3) Blackwell/Ada PTX helpers + Zero-Barrier HC d_xn FP8 Fixed Scale
// RMSNorm'd d_xn has RMS ~= 1.0, max ~= 20-50; scale=2.0f -> FP8 E4M3 range [-896, +896], ZERO cross-CTA amax barrier!
static constexpr float kHcXnFp8Scale    = 2.0f;
static constexpr float kHcXnFp8InvScale = 0.5f;

__device__ __forceinline__ uint16_t ggml_f32x2_to_e4m3x2(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint16_t out;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(out) : "f"(b), "f"(a));
  return out;
#else
  (void)a; (void)b;
  return 0u;
#endif
}

__device__ __forceinline__ float2 ggml_e4m3x2_to_f32x2(uint16_t pair, float sc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint32_t h2_bits;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_bits) : "h"(pair));
  const __half2 h2 = *reinterpret_cast<const __half2*>(&h2_bits);
  const float2 f = __half22float2(h2);
  return make_float2(f.x * sc, f.y * sc);
#else
  (void)pair; (void)sc;
  return make_float2(0.0f, 0.0f);
#endif
}

__device__ __forceinline__ void ggml_mma_m16n8k32_e4m3_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void ggml_mma_m16n8k32_e4m3_f16(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
      "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
      : "+r"(d0), "+r"(d1)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0; (void)d1;
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void ggml_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#elif defined(__HIP_DEVICE_COMPILE__)
  strata_hip_ldmatrix_x4(r0, r1, r2, r3, ptr);
#else
  r0 = r1 = r2 = r3 = 0u;
  (void)ptr;
#endif
}

// Ultra-fast float4-vectorized HC Combine + RMSNorm + optional direct BF16/FP16/FP8 output (for NVFP4 / M>=12 prefill!)
// V15: per-warp lane==0 inject+sigmoid (eliminates entry __syncthreads()), next_gamma prefetch ahead of strata_pdl_wait(),
// templated <128|256|512> support (non-template k_hc_combine_rmsnorm_f4_batch kept backward-compatible), and PDL hooks.
template <int NTHR>
__device__ __forceinline__ void hc_combine_rmsnorm_f4_batch_impl(
    float* __restrict__ res_hc,
    const float* __restrict__ block_out,
    const float* __restrict__ inject,
    const float* __restrict__ next_gamma,
    float* __restrict__ y_xn,
    __nv_bfloat16* __restrict__ y_bf16,
    int32_t hidden, int32_t hc, float eps,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    bool y_fp16_only,
    const __nv_bfloat16* __restrict__ w_inj_bf16,
    float* __restrict__ inject_out,
    __nv_bfloat16* __restrict__ res_hc_bf16,
    const __half* __restrict__ block_out_h,
    bool y_fp8_only,
    uint8_t* __restrict__ y_e4m3_q,
    float*   __restrict__ y_e4m3_s) {
  static_assert(NTHR == 128 || NTHR == 256 || NTHR == 512, "NTHR must be 128, 256, or 512");
  constexpr int NWARPS = NTHR >> 5;
  constexpr int MAX_IT = (NTHR == 128) ? 5 : ((NTHR == 256) ? 3 : 2);
  const int s = blockIdx.x;
  const int m = blockIdx.y;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int h4 = hidden >> 2;

  __shared__ float smem[NWARPS];
  __shared__ float inv_rms;
  __shared__ float s_inj[4][NWARPS];

  const size_t row4 = (static_cast<size_t>(m) * hc + s) * h4;
  const float4* gg4 = reinterpret_cast<const float4*>(next_gamma) + static_cast<size_t>(s) * h4;
  float4 rx[MAX_IT];
  float4 rg[MAX_IT];
  const bool cache_5 = (h4 <= MAX_IT * NTHR);
  // Pre-issue static read-only next_gamma loads ahead of strata_pdl_wait() to hide latency behind producer tail.
  if (cache_5) {
    #pragma unroll
    for (int it = 0; it < MAX_IT; ++it) {
      if (it * NTHR >= h4) break;
      const int i4 = it * NTHR + tid;
      rg[it] = (i4 < h4) ? __ldg(gg4 + i4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
  }
  strata_pdl_wait();

  float ws = 0.0f;
  if (lane == 0) {
    float ex_i = 0.0f, tl_i = 0.0f;
    ws = 2.0f * eval_sigmoid(is_neutr, tbl, __ldg(inject + m * hc + s), &ex_i, &tl_i);
    if (is_neutr && wid == 0) {
      if (ex_i != 0.0f) atomicAdd(d_ex + CH_HC_SIG_INJECT, ex_i);
      if (tl_i != 0.0f) atomicAdd(d_tl + CH_HC_SIG_INJECT, tl_i);
    }
  }
  ws = __shfl_sync(0xFFFFFFFFu, ws, 0);

  float4* rh4 = res_hc ? (reinterpret_cast<float4*>(res_hc) + row4) : nullptr;
  uint2* rh_bf4 = res_hc_bf16 ? (reinterpret_cast<uint2*>(res_hc_bf16) + row4) : nullptr;
  const float4* bo4 = reinterpret_cast<const float4*>(block_out) + static_cast<size_t>(m) * h4;
  const uint2* bo_h4 = block_out_h ? (reinterpret_cast<const uint2*>(block_out_h) + static_cast<size_t>(m) * h4) : nullptr;
  auto load_bo = [&](int i4) -> float4 {
    if (bo_h4) {
      const uint2 bu = __ldg(bo_h4 + i4);
      const float2 b01 = __half22float2(*reinterpret_cast<const __half2*>(&bu.x));
      const float2 b23 = __half22float2(*reinterpret_cast<const __half2*>(&bu.y));
      return make_float4(b01.x, b01.y, b23.x, b23.y);
    }
    return __ldg(bo4 + i4);
  };
  float4* yg4 = reinterpret_cast<float4*>(y_xn) + row4;
  uint2* yh4 = reinterpret_cast<uint2*>(y_xn) + row4;
  uint32_t* yf8_4 = reinterpret_cast<uint32_t*>(y_xn) + row4;
  uint2* yb4 = y_bf16 ? (reinterpret_cast<uint2*>(y_bf16) + row4) : nullptr;

  auto load_res = [&](int i4) -> float4 {
    if (rh_bf4) {
      const uint2 ru = rh_bf4[i4];
      const float2 r01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.x));
      const float2 r23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.y));
      return make_float4(r01.x, r01.y, r23.x, r23.y);
    }
    return rh4[i4];
  };
  auto store_res = [&](int i4, const float4& v) {
    if (rh_bf4) {
      const __nv_bfloat162 b01 = __floats2bfloat162_rn(v.x, v.y);
      const __nv_bfloat162 b23 = __floats2bfloat162_rn(v.z, v.w);
      rh_bf4[i4] = make_uint2(*reinterpret_cast<const uint32_t*>(&b01), *reinterpret_cast<const uint32_t*>(&b23));
    } else {
      rh4[i4] = v;
    }
  };

  float sq = 0.0f;
  if (cache_5) {
    #pragma unroll
    for (int it = 0; it < MAX_IT; ++it) {
      if (it * NTHR >= h4) break;
      const int i4 = it * NTHR + tid;
      float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (i4 < h4) {
        const float4 b = load_bo(i4);
        const float4 r = load_res(i4);
        v.x = fmaf(b.x, ws, r.x);
        v.y = fmaf(b.y, ws, r.y);
        v.z = fmaf(b.z, ws, r.z);
        v.w = fmaf(b.w, ws, r.w);
        store_res(i4, v);
        sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
      }
      rx[it] = v;
    }
  } else {
    for (int i4 = tid; i4 < h4; i4 += NTHR) {
      const float4 b = load_bo(i4);
      const float4 r = load_res(i4);
      float4 v;
      v.x = fmaf(b.x, ws, r.x);
      v.y = fmaf(b.y, ws, r.y);
      v.z = fmaf(b.z, ws, r.z);
      v.w = fmaf(b.w, ws, r.w);
      store_res(i4, v);
      sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
    }
  }
  sq = warp_reduce_sum(sq);
  if (lane == 0) smem[wid] = sq;
  __syncthreads();
  if (tid == 0) {
    float tot_sq = 0.0f;
    #pragma unroll
    for (int w = 0; w < NWARPS; ++w) tot_sq += smem[w];
    const float mean_sq = tot_sq / static_cast<float>(hidden) + eps;
    float ex_r = 0.0f, tl_r = 0.0f;
    inv_rms = eval_rsqrt(is_neutr, tbl, mean_sq, &ex_r, &tl_r);
    if (is_neutr) {
      if (ex_r != 0.0f) atomicAdd(d_ex + CH_RMS_HC, ex_r);
      if (tl_r != 0.0f) atomicAdd(d_tl + CH_RMS_HC, tl_r);
    }
  }
  __syncthreads();
  const float ir = inv_rms;
  const bool do_inj = (w_inj_bf16 != nullptr && inject_out != nullptr && hc <= 4);
  const bool do_e4m3 = (y_e4m3_q != nullptr && y_e4m3_s != nullptr && !y_fp8_only && !y_fp16_only && (h4 & 7) == 0);
  const int sub8 = lane & 7;
  const int g_base_row = (m * hc + s) * (hidden >> 5);
  uint32_t* yq4 = do_e4m3 ? (reinterpret_cast<uint32_t*>(y_e4m3_q) + row4) : nullptr;
  const int hc_dim = hc * hidden;
  float inj_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  auto store_v = [&](int i4, const float4& v, const float4& g) {
    float4 o;
    o.x = v.x * ir * g.x;
    o.y = v.y * ir * g.y;
    o.z = v.z * ir * g.z;
    o.w = v.w * ir * g.w;
    if (y_fp8_only) {
      const uint32_t p01 = static_cast<uint32_t>(ggml_f32x2_to_e4m3x2(o.x * kHcXnFp8InvScale, o.y * kHcXnFp8InvScale));
      const uint32_t p23 = static_cast<uint32_t>(ggml_f32x2_to_e4m3x2(o.z * kHcXnFp8InvScale, o.w * kHcXnFp8InvScale));
      yf8_4[i4] = p01 | (p23 << 16);
    } else if (y_fp16_only) {
      const __half2 h01 = __floats2half2_rn(fminf(fmaxf(o.x, -65000.0f), 65000.0f), fminf(fmaxf(o.y, -65000.0f), 65000.0f));
      const __half2 h23 = __floats2half2_rn(fminf(fmaxf(o.z, -65000.0f), 65000.0f), fminf(fmaxf(o.w, -65000.0f), 65000.0f));
      yh4[i4] = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
    } else {
      yg4[i4] = o;
      if (yb4) {
        const __nv_bfloat162 b01 = __floats2bfloat162_rn(o.x, o.y);
        const __nv_bfloat162 b23 = __floats2bfloat162_rn(o.z, o.w);
        yb4[i4] = make_uint2(*reinterpret_cast<const uint32_t*>(&b01), *reinterpret_cast<const uint32_t*>(&b23));
      }
      if (do_e4m3) {
        float am = fmaxf(fmaxf(fabsf(o.x), fabsf(o.y)), fmaxf(fabsf(o.z), fabsf(o.w)));
        am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 4));
        am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
        am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
        const bool nz = (am > 1e-30f);
        const float q_inv = nz ? (448.0f / am) : 0.0f;
        const uint16_t q01 = w3_f32x2_to_e4m3x2(o.x * q_inv, o.y * q_inv);
        const uint16_t q23 = w3_f32x2_to_e4m3x2(o.z * q_inv, o.w * q_inv);
        yq4[i4] = static_cast<uint32_t>(q01) | (static_cast<uint32_t>(q23) << 16);
        if (sub8 == 0) y_e4m3_s[g_base_row + (i4 >> 3)] = nz ? (am * (1.0f / 448.0f)) : 0.0f;
      }
    }
    if (do_inj) {
      #pragma unroll
      for (int r = 0; r < 4; ++r) {
        if (r < hc) {
          const uint2 wu = __ldg(reinterpret_cast<const uint2*>(w_inj_bf16 + static_cast<size_t>(r) * hc_dim + static_cast<size_t>(s) * hidden) + i4);
          const float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.x));
          const float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.y));
          inj_acc[r] = fmaf(o.x, w01.x, fmaf(o.y, w01.y, fmaf(o.z, w23.x, fmaf(o.w, w23.y, inj_acc[r]))));
        }
      }
    }
  };
  if (cache_5) {
    #pragma unroll
    for (int it = 0; it < MAX_IT; ++it) {
      if (it * NTHR >= h4) break;
      const int i4 = it * NTHR + tid;
      if (i4 < h4) store_v(i4, rx[it], rg[it]);
    }
  } else {
    for (int i4 = tid; i4 < h4; i4 += NTHR) store_v(i4, load_res(i4), __ldg(gg4 + i4));
  }
  if (do_inj) {
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      float vr = warp_reduce_sum(inj_acc[r]);
      if (lane == 0) s_inj[r][wid] = vr;
    }
    __syncthreads();
    if (tid < hc) {
      float tot = 0.0f;
      #pragma unroll
      for (int w = 0; w < NWARPS; ++w) tot += s_inj[tid][w];
      atomicAdd(&inject_out[m * hc + tid], tot * (1.0f / static_cast<float>(hc)));
    }
  }
  strata_pdl_launch_dependents();
}

template <int NTHR = 128>
__global__ __launch_bounds__(NTHR)
void k_hc_combine_rmsnorm_f4_batch_t(
    float* __restrict__ res_hc,
    const float* __restrict__ block_out,
    const float* __restrict__ inject,
    const float* __restrict__ next_gamma,
    float* __restrict__ y_xn,
    __nv_bfloat16* __restrict__ y_bf16,
    int32_t hidden, int32_t hc, float eps,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    bool y_fp16_only = false,
    const __nv_bfloat16* __restrict__ w_inj_bf16 = nullptr,
    float* __restrict__ inject_out = nullptr,
    __nv_bfloat16* __restrict__ res_hc_bf16 = nullptr,
    const __half* __restrict__ block_out_h = nullptr,
    bool y_fp8_only = false,
    uint8_t* __restrict__ y_e4m3_q = nullptr,
    float*   __restrict__ y_e4m3_s = nullptr) {
  hc_combine_rmsnorm_f4_batch_impl<NTHR>(
      res_hc, block_out, inject, next_gamma, y_xn, y_bf16,
      hidden, hc, eps, is_neutr, tbl, d_ex, d_tl, y_fp16_only,
      w_inj_bf16, inject_out, res_hc_bf16, block_out_h, y_fp8_only, y_e4m3_q, y_e4m3_s);
}

__global__ __launch_bounds__(128)
void k_hc_combine_rmsnorm_f4_batch(
    float* __restrict__ res_hc,
    const float* __restrict__ block_out,
    const float* __restrict__ inject,
    const float* __restrict__ next_gamma,
    float* __restrict__ y_xn,
    __nv_bfloat16* __restrict__ y_bf16,
    int32_t hidden, int32_t hc, float eps,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    bool y_fp16_only = false,
    const __nv_bfloat16* __restrict__ w_inj_bf16 = nullptr,
    float* __restrict__ inject_out = nullptr,
    __nv_bfloat16* __restrict__ res_hc_bf16 = nullptr,
    const __half* __restrict__ block_out_h = nullptr,
    bool y_fp8_only = false,
    uint8_t* __restrict__ y_e4m3_q = nullptr,
    float*   __restrict__ y_e4m3_s = nullptr) {
  hc_combine_rmsnorm_f4_batch_impl<128>(
      res_hc, block_out, inject, next_gamma, y_xn, y_bf16,
      hidden, hc, eps, is_neutr, tbl, d_ex, d_tl, y_fp16_only,
      w_inj_bf16, inject_out, res_hc_bf16, block_out_h, y_fp8_only, y_e4m3_q, y_e4m3_s);
}

static inline void launch_hc_combine_rmsnorm_f4_batch_cuda(
    int32_t M,
    float* res_hc,
    const float* block_out,
    const float* inject,
    const float* next_gamma,
    float* y_xn,
    __nv_bfloat16* y_bf16,
    int32_t hidden, int32_t hc, float eps,
    int32_t is_neutr, FastSplineTables tbl,
    float* d_ex, float* d_tl,
    cudaStream_t stream,
    bool y_fp16_only = false,
    const __nv_bfloat16* w_inj_bf16 = nullptr,
    float* inject_out = nullptr,
    __nv_bfloat16* res_hc_bf16 = nullptr,
    const __half* block_out_h = nullptr,
    bool y_fp8_only = false,
    uint8_t* y_e4m3_q = nullptr,
    float*   y_e4m3_s = nullptr) {
  if (strata_hc_comb_b512_enabled() && (hidden & 3) == 0 && (hidden >> 2) >= 512 && (hidden >> 2) <= 1024) {
    strata_launch_pdl_if(strata_pdl_comb_enabled(),
        k_hc_combine_rmsnorm_f4_batch_t<512>, dim3(hc, M), dim3(512), 0, stream,
        res_hc, block_out, inject, next_gamma, y_xn, y_bf16,
        hidden, hc, eps, is_neutr, tbl, d_ex, d_tl, y_fp16_only,
        w_inj_bf16, inject_out, res_hc_bf16, block_out_h, y_fp8_only, y_e4m3_q, y_e4m3_s);
  } else {
    strata_launch_pdl_if(strata_pdl_comb_enabled(),
        k_hc_combine_rmsnorm_f4_batch_t<128>, dim3(hc, M), dim3(128), 0, stream,
        res_hc, block_out, inject, next_gamma, y_xn, y_bf16,
        hidden, hc, eps, is_neutr, tbl, d_ex, d_tl, y_fp16_only,
        w_inj_bf16, inject_out, res_hc_bf16, block_out_h, y_fp8_only, y_e4m3_q, y_e4m3_s);
  }
}

template <int NTHR, int MAX_IT>
struct MoeShexpCombineCacheSmem {
  float4 rg[MAX_IT][NTHR];
  float4 rx[MAX_IT][NTHR];
};

template <int MAX_IT>
struct MoeShexpCombineCacheSmem<512, MAX_IT> {
  float4 dummy;
};

// V9 Parallel 4-Stream float4 FUSED MoE + Shexp + HC Combine + Next-Layer Grouped RMSNorm + optional direct BF16/FP16!
// grid = dim3(hc, M), NTHR thr/CTA (128 default, 512 for H>=2048 -> 1.59x on RTX 5090, 0% tail idle).
template <int NTHR = 128>
__global__ __launch_bounds__(NTHR)
void k_moe_shexp_hc_combine_rmsnorm_f4(
    const float* __restrict__ moe_down_tmp,
    const float* __restrict__ sel_weights,
    const float* __restrict__ shexp_out,
    const float* __restrict__ shexp_gate_s,
    const float* __restrict__ inject,
    float* __restrict__ res_hc,
    const float* __restrict__ next_gamma,
    float* __restrict__ y_xn,
    __nv_bfloat16* __restrict__ y_bf16,
    int32_t n_exp_used, int32_t hidden, int32_t hc, float eps,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    bool y_fp16_only = false,
    const __nv_bfloat16* __restrict__ w_inj_bf16 = nullptr,
    float* __restrict__ inject_out = nullptr,
    __nv_bfloat16* __restrict__ res_hc_bf16 = nullptr,
    const __nv_bfloat16* __restrict__ moe_down_bf16 = nullptr,
    const __half* __restrict__ shexp_out_h = nullptr,
    bool y_fp8_only = false,
    bool moe_down_is_f16 = false,
    uint8_t* __restrict__ y_e4m3_q = nullptr,
    float*   __restrict__ y_e4m3_s = nullptr) {
  static_assert(NTHR == 128 || NTHR == 256 || NTHR == 512, "NTHR must be 128, 256, or 512");
  constexpr int NWARPS = NTHR >> 5;
  constexpr int MAX_IT = (NTHR == 128) ? 5 : ((NTHR == 256) ? 3 : 2);
  const int s = blockIdx.x;
  const int m = blockIdx.y;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int h4 = hidden >> 2;

  __shared__ float smem[NWARPS];
  __shared__ float s_inv_rms;
  __shared__ float s_inj[4][NWARPS];
  __shared__ MoeShexpCombineCacheSmem<NTHR, MAX_IT> s_cache;
  (void)s_cache;

  const float4* gg4 = reinterpret_cast<const float4*>(next_gamma + static_cast<size_t>(s) * hidden);
  float4 rx[NTHR == 512 ? MAX_IT : 1];
  float4 rg[NTHR == 512 ? MAX_IT : 1];
  (void)rx; (void)rg;
  const bool cache_5 = (h4 <= MAX_IT * NTHR);
  // V15: Pre-issue static read-only next_gamma ahead of strata_pdl_wait().
  if (cache_5) {
    #pragma unroll
    for (int it = 0; it < MAX_IT; ++it) {
      if (it * NTHR >= h4) break;
      const int i4 = it * NTHR + tid;
      const float4 gv = (i4 < h4) ? __ldg(gg4 + i4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if constexpr (NTHR == 512) {
        rg[it] = gv;
      } else {
        s_cache.rg[it][tid] = gv;
      }
    }
  }
  strata_pdl_wait();

  // V15: Per-warp lane==0 inject+sigmoid+shexp_gate_s and per-lane sel_weights -> eliminates entry __syncthreads().
  const float my_w = (lane < n_exp_used)
      ? (sel_weights ? __ldg(sel_weights + static_cast<size_t>(m) * n_exp_used + lane) : 1.0f)
      : 0.0f;
  float ws = 0.0f, sg = 0.0f;
  if (lane == 0) {
    float ex_i = 0.0f, tl_i = 0.0f;
    ws = 2.0f * eval_sigmoid(is_neutr, tbl, __ldg(inject + m * hc + s), &ex_i, &tl_i);
    if (is_neutr && wid == 0) {
      if (ex_i != 0.0f) atomicAdd(d_ex + CH_HC_SIG_INJECT, ex_i);
      if (tl_i != 0.0f) atomicAdd(d_tl + CH_HC_SIG_INJECT, tl_i);
    }
    sg = __ldg(shexp_gate_s + m);
  }
  ws = __shfl_sync(0xFFFFFFFFu, ws, 0);
  sg = __shfl_sync(0xFFFFFFFFu, sg, 0);

  const float4* d_base4 = moe_down_tmp ? reinterpret_cast<const float4*>(moe_down_tmp + static_cast<size_t>(m * n_exp_used) * hidden) : nullptr;
  const uint2* d_bf4 = moe_down_bf16 ? reinterpret_cast<const uint2*>(moe_down_bf16 + static_cast<size_t>(m) * hidden) : nullptr;
  const float4* so4 = shexp_out ? reinterpret_cast<const float4*>(shexp_out + static_cast<size_t>(m) * hidden) : nullptr;
  const uint2* so_h4 = shexp_out_h ? reinterpret_cast<const uint2*>(shexp_out_h + static_cast<size_t>(m) * hidden) : nullptr;
  const size_t row4 = (static_cast<size_t>(m) * hc + s) * h4;
  float4* rh4 = res_hc ? (reinterpret_cast<float4*>(res_hc) + row4) : nullptr;
  uint2* rh_bf4 = res_hc_bf16 ? (reinterpret_cast<uint2*>(res_hc_bf16) + row4) : nullptr;
  float4* yg4 = reinterpret_cast<float4*>(y_xn) + row4;
  uint2* yh4 = reinterpret_cast<uint2*>(y_xn) + row4;
  uint32_t* yf8_4 = reinterpret_cast<uint32_t*>(y_xn) + row4;
  uint2* yb4 = y_bf16 ? (reinterpret_cast<uint2*>(y_bf16) + row4) : nullptr;

  auto load_res = [&](int i4) -> float4 {
    if (rh_bf4) {
      const uint2 ru = rh_bf4[i4];
      const float2 r01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.x));
      const float2 r23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.y));
      return make_float4(r01.x, r01.y, r23.x, r23.y);
    }
    return rh4[i4];
  };
  auto store_res = [&](int i4, const float4& v) {
    if (rh_bf4) {
      const __nv_bfloat162 b01 = __floats2bfloat162_rn(v.x, v.y);
      const __nv_bfloat162 b23 = __floats2bfloat162_rn(v.z, v.w);
      rh_bf4[i4] = make_uint2(*reinterpret_cast<const uint32_t*>(&b01), *reinterpret_cast<const uint32_t*>(&b23));
    } else {
      rh4[i4] = v;
    }
  };

  float sq = 0.0f;
  auto combine_one = [&](int i4) -> float4 {
    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
    if (d_bf4) {
      const uint2 du = __ldg(d_bf4 + i4);
      const float2 d01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&du.x));
      const float2 d23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&du.y));
      t0 = d01.x; t1 = d01.y; t2 = d23.x; t3 = d23.y;
    } else if (moe_down_is_f16) {
      const uint2* d_h4 = reinterpret_cast<const uint2*>(
          reinterpret_cast<const __half*>(moe_down_tmp) + static_cast<size_t>(m * n_exp_used) * hidden);
      for (int k = 0; k < n_exp_used; ++k) {
        const float wk = __shfl_sync(0xFFFFFFFFu, my_w, k);
        if (wk != 0.0f) {
          const uint2 du = __ldg(d_h4 + static_cast<size_t>(k) * h4 + i4);
          const float2 d01 = __half22float2(*reinterpret_cast<const __half2*>(&du.x));
          const float2 d23 = __half22float2(*reinterpret_cast<const __half2*>(&du.y));
          t0 = fmaf(wk, d01.x, t0);
          t1 = fmaf(wk, d01.y, t1);
          t2 = fmaf(wk, d23.x, t2);
          t3 = fmaf(wk, d23.y, t3);
        }
      }
    } else {
      for (int k = 0; k < n_exp_used; ++k) {
        const float wk = __shfl_sync(0xFFFFFFFFu, my_w, k);
        if (wk != 0.0f) {
          const float4 dv = __ldg(d_base4 + static_cast<size_t>(k) * h4 + i4);
          t0 = fmaf(wk, dv.x, t0);
          t1 = fmaf(wk, dv.y, t1);
          t2 = fmaf(wk, dv.z, t2);
          t3 = fmaf(wk, dv.w, t3);
        }
      }
    }
    float4 sv;
    if (so_h4) {
      const uint2 su = __ldg(so_h4 + i4);
      const float2 s01 = __half22float2(*reinterpret_cast<const __half2*>(&su.x));
      const float2 s23 = __half22float2(*reinterpret_cast<const __half2*>(&su.y));
      sv = make_float4(s01.x, s01.y, s23.x, s23.y);
    } else {
      sv = __ldg(so4 + i4);
    }
    t0 = fmaf(sv.x, sg, t0);
    t1 = fmaf(sv.y, sg, t1);
    t2 = fmaf(sv.z, sg, t2);
    t3 = fmaf(sv.w, sg, t3);
    float4 v = load_res(i4);
    v.x = fmaf(t0, ws, v.x);
    v.y = fmaf(t1, ws, v.y);
    v.z = fmaf(t2, ws, v.z);
    v.w = fmaf(t3, ws, v.w);
    store_res(i4, v);
    return v;
  };
  if (cache_5) {
    #pragma unroll
    for (int it = 0; it < MAX_IT; ++it) {
      if (it * NTHR >= h4) break;
      const int i4 = it * NTHR + tid;
      float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (i4 < h4) {
        v = combine_one(i4);
        sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
      }
      if constexpr (NTHR == 512) {
        rx[it] = v;
      } else {
        s_cache.rx[it][tid] = v;
      }
    }
  } else {
    for (int i4 = tid; i4 < h4; i4 += NTHR) {
      const float4 v = combine_one(i4);
      sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
    }
  }
  sq = warp_reduce_sum(sq);
  if (lane == 0) smem[wid] = sq;
  __syncthreads();
  if (tid == 0) {
    float tot_sq = 0.0f;
    #pragma unroll
    for (int w = 0; w < NWARPS; ++w) tot_sq += smem[w];
    const float mean_sq = tot_sq / static_cast<float>(hidden) + eps;
    float ex_r = 0.0f, tl_r = 0.0f;
    s_inv_rms = eval_rsqrt(is_neutr, tbl, mean_sq, &ex_r, &tl_r);
    if (is_neutr) {
      if (ex_r != 0.0f) atomicAdd(d_ex + CH_RMS_HC, ex_r);
      if (tl_r != 0.0f) atomicAdd(d_tl + CH_RMS_HC, tl_r);
    }
  }
  __syncthreads();
  const float ir = s_inv_rms;
  const bool do_inj = (w_inj_bf16 != nullptr && inject_out != nullptr && hc <= 4);
  const bool do_e4m3 = (y_e4m3_q != nullptr && y_e4m3_s != nullptr && !y_fp8_only && !y_fp16_only && (h4 & 7) == 0);
  const int sub8 = lane & 7;
  const int g_base_row = (m * hc + s) * (hidden >> 5);
  uint32_t* yq4 = do_e4m3 ? (reinterpret_cast<uint32_t*>(y_e4m3_q) + row4) : nullptr;
  const int hc_dim = hc * hidden;
  float inj_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  auto store_v = [&](int i4, const float4& v, const float4& g) {
    float4 o;
    o.x = v.x * ir * g.x;
    o.y = v.y * ir * g.y;
    o.z = v.z * ir * g.z;
    o.w = v.w * ir * g.w;
    if (y_fp8_only) {
      const uint32_t p01 = static_cast<uint32_t>(ggml_f32x2_to_e4m3x2(o.x * kHcXnFp8InvScale, o.y * kHcXnFp8InvScale));
      const uint32_t p23 = static_cast<uint32_t>(ggml_f32x2_to_e4m3x2(o.z * kHcXnFp8InvScale, o.w * kHcXnFp8InvScale));
      yf8_4[i4] = p01 | (p23 << 16);
    } else if (y_fp16_only) {
      const __half2 h01 = __floats2half2_rn(fminf(fmaxf(o.x, -65000.0f), 65000.0f), fminf(fmaxf(o.y, -65000.0f), 65000.0f));
      const __half2 h23 = __floats2half2_rn(fminf(fmaxf(o.z, -65000.0f), 65000.0f), fminf(fmaxf(o.w, -65000.0f), 65000.0f));
      yh4[i4] = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
    } else {
      yg4[i4] = o;
      if (yb4) {
        const __nv_bfloat162 b01 = __floats2bfloat162_rn(o.x, o.y);
        const __nv_bfloat162 b23 = __floats2bfloat162_rn(o.z, o.w);
        yb4[i4] = make_uint2(*reinterpret_cast<const uint32_t*>(&b01), *reinterpret_cast<const uint32_t*>(&b23));
      }
      if (do_e4m3) {
        float am = fmaxf(fmaxf(fabsf(o.x), fabsf(o.y)), fmaxf(fabsf(o.z), fabsf(o.w)));
        am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 4));
        am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
        am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
        const bool nz = (am > 1e-30f);
        const float q_inv = nz ? (448.0f / am) : 0.0f;
        const uint16_t q01 = w3_f32x2_to_e4m3x2(o.x * q_inv, o.y * q_inv);
        const uint16_t q23 = w3_f32x2_to_e4m3x2(o.z * q_inv, o.w * q_inv);
        yq4[i4] = static_cast<uint32_t>(q01) | (static_cast<uint32_t>(q23) << 16);
        if (sub8 == 0) y_e4m3_s[g_base_row + (i4 >> 3)] = nz ? (am * (1.0f / 448.0f)) : 0.0f;
      }
    }
    if (do_inj) {
      #pragma unroll
      for (int r = 0; r < 4; ++r) {
        if (r < hc) {
          const uint2 wu = __ldg(reinterpret_cast<const uint2*>(w_inj_bf16 + static_cast<size_t>(r) * hc_dim + static_cast<size_t>(s) * hidden) + i4);
          const float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.x));
          const float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.y));
          inj_acc[r] = fmaf(o.x, w01.x, fmaf(o.y, w01.y, fmaf(o.z, w23.x, fmaf(o.w, w23.y, inj_acc[r]))));
        }
      }
    }
  };
  if (cache_5) {
    #pragma unroll
    for (int it = 0; it < MAX_IT; ++it) {
      if (it * NTHR >= h4) break;
      const int i4 = it * NTHR + tid;
      if (i4 < h4) {
        if constexpr (NTHR == 512) {
          store_v(i4, rx[it], rg[it]);
        } else {
          store_v(i4, s_cache.rx[it][tid], s_cache.rg[it][tid]);
        }
      }
    }
  } else {
    for (int i4 = tid; i4 < h4; i4 += NTHR) store_v(i4, load_res(i4), __ldg(gg4 + i4));
  }
  if (do_inj) {
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      float vr = warp_reduce_sum(inj_acc[r]);
      if (lane == 0) s_inj[r][wid] = vr;
    }
    __syncthreads();
    if (tid < hc) {
      float tot_i = 0.0f;
      #pragma unroll
      for (int w = 0; w < NWARPS; ++w) tot_i += s_inj[tid][w];
      atomicAdd(&inject_out[m * hc + tid], tot_i * (1.0f / static_cast<float>(hc)));
    }
  }
  strata_pdl_launch_dependents();
}

static inline void launch_moe_shexp_hc_combine_rmsnorm_f4_cuda(
    int32_t M,
    const float* moe_down_tmp,
    const float* sel_weights,
    const float* shexp_out,
    const float* shexp_gate_s,
    const float* inject,
    float* res_hc,
    const float* next_gamma,
    float* y_xn,
    __nv_bfloat16* y_bf16,
    int32_t n_exp_used, int32_t hidden, int32_t hc, float eps,
    int32_t is_neutr, FastSplineTables tbl,
    float* d_ex, float* d_tl,
    cudaStream_t stream,
    bool y_fp16_only = false,
    const __nv_bfloat16* w_inj_bf16 = nullptr,
    float* inject_out = nullptr,
    __nv_bfloat16* res_hc_bf16 = nullptr,
    const __nv_bfloat16* moe_down_bf16 = nullptr,
    const __half* shexp_out_h = nullptr,
    bool y_fp8_only = false,
    bool moe_down_is_f16 = false,
    uint8_t* y_e4m3_q = nullptr,
    float*   y_e4m3_s = nullptr) {
  if (strata_shexp_hc_comb_b512_enabled() && (hidden & 3) == 0 && (hidden >> 2) >= 512 && (hidden >> 2) <= 1024) {
    strata_launch_pdl_if(strata_pdl_comb_enabled(),
        k_moe_shexp_hc_combine_rmsnorm_f4<512>, dim3(hc, M), dim3(512), 0, stream,
        moe_down_tmp, sel_weights, shexp_out, shexp_gate_s, inject, res_hc,
        next_gamma, y_xn, y_bf16, n_exp_used, hidden, hc, eps, is_neutr, tbl, d_ex, d_tl,
        y_fp16_only, w_inj_bf16, inject_out, res_hc_bf16, moe_down_bf16, shexp_out_h,
        y_fp8_only, moe_down_is_f16, y_e4m3_q, y_e4m3_s);
  } else {
    strata_launch_pdl_if(strata_pdl_comb_enabled(),
        k_moe_shexp_hc_combine_rmsnorm_f4<128>, dim3(hc, M), dim3(128), 0, stream,
        moe_down_tmp, sel_weights, shexp_out, shexp_gate_s, inject, res_hc,
        next_gamma, y_xn, y_bf16, n_exp_used, hidden, hc, eps, is_neutr, tbl, d_ex, d_tl,
        y_fp16_only, w_inj_bf16, inject_out, res_hc_bf16, moe_down_bf16, shexp_out_h,
        y_fp8_only, moe_down_is_f16, y_e4m3_q, y_e4m3_s);
  }
}

#ifndef STRATA_HIP_AMD
// [P4] L2-coherent acquire/release helpers for spin-wait-free last-CTA epilogues.
__device__ __forceinline__ uint32_t p4_atomic_add_acq_rel_u32(uint32_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  uint32_t old;
  asm volatile("atom.global.acq_rel.gpu.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(p) : "memory");
  return old;
#else
  __threadfence();
  return atomicAdd(p, 1u);
#endif
}

__device__ __forceinline__ float p4_ld_cg_f32(const float* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
  return v;
#else
  return *reinterpret_cast<const volatile float*>(p);
#endif
}

// Non-volatile ld.global.cg.f32 for loads already ordered by acq_rel + __syncthreads(), allowing full MLP pipelining.
__device__ __forceinline__ float p4_ld_cg_f32_nv(const float* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  float v;
  asm("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
  return v;
#else
  return *reinterpret_cast<const volatile float*>(p);
#endif
}

__device__ __forceinline__ int32_t p4_ld_cg_i32(const int32_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  int32_t v;
  asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
#else
  return *reinterpret_cast<const volatile int32_t*>(p);
#endif
}

__device__ __forceinline__ float4 p4_ld_cg_f4(const float4* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  float4 v;
  asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory");
  return v;
#else
  const volatile float* fp = reinterpret_cast<const volatile float*>(p);
  return make_float4(fp[0], fp[1], fp[2], fp[3]);
#endif
}

__device__ __forceinline__ uint2 p4_ld_cg_u2(const uint2* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  uint2 v;
  asm volatile("ld.global.cg.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p) : "memory");
  return v;
#else
  const volatile uint32_t* up = reinterpret_cast<const volatile uint32_t*>(p);
  return make_uint2(up[0], up[1]);
#endif
}

// Batched M=2..16 Fused BF16 / Planar-P5 Router GEMM + Softmax + Exact Top-K + Optional Group Epilogue.
// - Grid: n_experts CTAs (all CTAs stream router weights in parallel at full DRAM bandwidth).
// - Phase 1 preserves exact 64-lane reduction order of k_gemm_bf16_w64<BM, P5> (0-ULP identical logits)
//   while issuing up to NTHR/64=4 groups of 64 lanes in parallel (1 load/thread at cols=2048, NTHR=256).
// - Last-CTA rendezvous via L2-coherent atom.global.acq_rel.gpu.add.u32 with self-reset to 0u (CUDA-Graph safe).
// - Phase 2 runs 1 warp/token (all 8 tokens parallel at BM<=8, 2 waves at BM<=16) with exact warp-tree wsum
//   matching k_moe_router_softmax_topk_batch<256|512> and exact tie-breaking (smaller expert id wins).
// - Preconditions: cols >= 512 && (cols & 511) == 0, 16B-aligned w_ptr and x, 16B-aligned row_bytes (!P5),
//   1 <= n_experts <= MAX_E, 1 <= K <= 16 && K <= n_experts, 2 <= m_cnt <= BM <= 16.
template <int BM, bool P5, int MAX_E = 512, int NTHR = 256>
__global__ __launch_bounds__(NTHR, (NTHR == 256) ? ((BM <= 8) ? 3 : 1) : 4)
void k_moe_router_p5_gemm_softmax_topk_group_batch(
    const uint8_t* __restrict__ w_ptr,
    int32_t n_experts, int32_t cols, int32_t row_bytes,
    const float* __restrict__ x,
    int32_t m_cnt,
    float* __restrict__ logits,
    int32_t* __restrict__ sel_ids,
    float* __restrict__ sel_weights,
    int32_t K,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    uint32_t* __restrict__ d_coop_cnt,
    uint8_t p5_per_row = 0u, uint8_t p5_base_exp = 0u,
    float scale = 1.0f,
    int32_t* __restrict__ out_n_unique = nullptr,
    int32_t* __restrict__ grp_eid = nullptr,
    int32_t* __restrict__ grp_off = nullptr,
    int32_t* __restrict__ grp_cnt = nullptr,
    int32_t* __restrict__ sorted_entry = nullptr,
    int32_t grp_max_tile = 0) {
  static_assert(BM >= 2 && BM <= 16, "BM must be in [2, 16]");
  static_assert(MAX_E == 256 || MAX_E == 512, "MAX_E must be 256 or 512");
  static_assert(NTHR == 64 || NTHR == 128 || NTHR == 256, "NTHR must be 64, 128, or 256");
  constexpr int NWARPS  = NTHR >> 5;
  constexpr int G       = NTHR >> 6;
  constexpr int NP      = MAX_E / 32;
  constexpr int MAX_IT  = (MAX_E + (32 * NWARPS) - 1) / (32 * NWARPS);
  constexpr int MAX_ENT = (BM <= 8) ? 64 : 256;

  const int r = static_cast<int>(blockIdx.x);
  if (r >= n_experts) return;
  const int tid    = static_cast<int>(threadIdx.x);
  const int wid    = tid >> 5;
  const int lane   = tid & 31;
  const int lane64 = tid & 63;
  const int grp    = tid >> 6;
  const int n8     = cols >> 3;
  const int cols4  = cols >> 2;
  const uint64_t ef_pol = strata_l2_evict_first_policy();

  union RouterBatchPhaseSmem {
    struct {
      float s_g[BM][G][64];
      float s_red_logits[BM][2];
    } p1;
    struct {
      float s_wp[NWARPS][MAX_E];
      float s_wsum_j[NWARPS][NP];
    } p2;
  };
  __shared__ RouterBatchPhaseSmem s_phase;
  __shared__ uint32_t s_gcnt[MAX_E];
  __shared__ int32_t  s_goff[MAX_E];
  __shared__ float    s_top_w[BM][16];
  __shared__ int32_t  s_top_i[BM][16];
  __shared__ int32_t  s_sel[MAX_ENT];
  __shared__ int32_t  s_b0[MAX_ENT];
  __shared__ int32_t  s_b1[MAX_ENT];
  __shared__ int32_t  s_b2[MAX_ENT];
  __shared__ int32_t  s_wcnt[3][NWARPS];
  __shared__ int32_t  s_wsum[2];
  __shared__ int32_t  s_is_last;

  // Phase 1: Parallel GEMM preserving k_gemm_bf16_w64<BM, P5> 64-lane accumulation order (0-ULP match).
  {
    uint32_t be = 0u;
    const uint2* sm_u2 = nullptr;
    const uint8_t* e5_row = nullptr;
    const uint4* w8_row = nullptr;
    bool e5_a8 = false;
    bool e5_a4 = false;
    if constexpr (P5) {
      be = p5_per_row ? static_cast<uint32_t>(__ldg(w_ptr + bf16_p5_row_be_off(n_experts, cols) + r))
                      : static_cast<uint32_t>(p5_base_exp);
      sm_u2 = reinterpret_cast<const uint2*>(w_ptr + static_cast<size_t>(r) * cols);
      e5_row = w_ptr + bf16_p5_e5_plane_off(n_experts, cols)
             + static_cast<size_t>(r) * bf16_p5_e5_row_bytes(cols);
      const uintptr_t ea = reinterpret_cast<uintptr_t>(e5_row);
      e5_a8 = ((cols & 63) == 0) && ((ea & 7u) == 0u);
      e5_a4 = !e5_a8 && ((cols & 31) == 0) && ((ea & 3u) == 0u);
    } else {
      w8_row = reinterpret_cast<const uint4*>(w_ptr + static_cast<size_t>(r) * row_bytes);
    }
    const float4* x4 = reinterpret_cast<const float4*>(x);

    auto load_and_dot_b8 = [&](int b8) {
      uint4 wv;
      if constexpr (P5) {
        const uint2 sm8 = ld_global_evict_first_u2(sm_u2 + b8, ef_pol);
        uint32_t lo32 = 0u, hi8 = 0u;
        bf16_p5_load_e5_g8_ef(e5_row, b8, e5_a8, e5_a4, ef_pol, lo32, hi8);
        wv = bf16_p5_unpack8_u4(sm8, lo32, hi8, be);
      } else {
        wv = ld_global_evict_first_u4(w8_row + b8, ef_pol);
      }
      const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
      const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
      const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
      const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
      const int i4 = b8 << 1;
      if (m_cnt == BM) {
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          const size_t base4 = static_cast<size_t>(m) * cols4 + i4;
          const float4 a0 = __ldg(x4 + base4 + 0);
          float d = f0.x * a0.x;
          d = fmaf(f0.y, a0.y, d);
          d = fmaf(f1.x, a0.z, d);
          d = fmaf(f1.y, a0.w, d);
          const float4 a1 = __ldg(x4 + base4 + 1);
          d = fmaf(f2.x, a1.x, d);
          d = fmaf(f2.y, a1.y, d);
          d = fmaf(f3.x, a1.z, d);
          d = fmaf(f3.y, a1.w, d);
          s_phase.p1.s_g[m][grp][lane64] = d;
        }
      } else {
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          if (m < m_cnt) {
            const size_t base4 = static_cast<size_t>(m) * cols4 + i4;
            const float4 a0 = __ldg(x4 + base4 + 0);
            float d = f0.x * a0.x;
            d = fmaf(f0.y, a0.y, d);
            d = fmaf(f1.x, a0.z, d);
            d = fmaf(f1.y, a0.w, d);
            const float4 a1 = __ldg(x4 + base4 + 1);
            d = fmaf(f2.x, a1.x, d);
            d = fmaf(f2.y, a1.y, d);
            d = fmaf(f3.x, a1.z, d);
            d = fmaf(f3.y, a1.w, d);
            s_phase.p1.s_g[m][grp][lane64] = d;
          }
        }
      }
    };

    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    if (n8 <= NTHR) {
      const int b8 = grp * 64 + lane64;
      if (b8 < n8) load_and_dot_b8(b8);
      __syncthreads();
      if (tid < 64) {
        #pragma unroll
        for (int g = 0; g < G; ++g) {
          if (g * 64 + lane64 < n8) {
            #pragma unroll
            for (int m = 0; m < BM; ++m) acc[m] += s_phase.p1.s_g[m][g][lane64];
          }
        }
      }
    } else {
      for (int base8 = 0; base8 < n8; base8 += NTHR) {
        const int b8 = base8 + grp * 64 + lane64;
        if (b8 < n8) load_and_dot_b8(b8);
        __syncthreads();
        if (tid < 64) {
          #pragma unroll
          for (int g = 0; g < G; ++g) {
            if (base8 + g * 64 + lane64 < n8) {
              #pragma unroll
              for (int m = 0; m < BM; ++m) acc[m] += s_phase.p1.s_g[m][g][lane64];
            }
          }
        }
        if (base8 + NTHR < n8) __syncthreads();
      }
    }

    if (tid < 64) {
      const int w2 = tid >> 5;
      const int l2 = tid & 31;
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (l2 == 0) s_phase.p1.s_red_logits[m][w2] = v;
      }
    } else {
      for (int e = tid - 64; e < n_experts; e += (NTHR - 64)) {
        s_gcnt[e] = 0u;
      }
    }
    if constexpr (NTHR == 64) {
      for (int e = tid; e < n_experts; e += 64) s_gcnt[e] = 0u;
    }
  }
  __syncthreads();

  if (tid < m_cnt) {
    logits[static_cast<size_t>(tid) * n_experts + r] =
        (s_phase.p1.s_red_logits[tid][0] + s_phase.p1.s_red_logits[tid][1]) * scale;
  }
  __syncthreads();

  if (tid == 0) {
    const int is_last = (p4_atomic_add_acq_rel_u32(d_coop_cnt) == static_cast<uint32_t>(n_experts - 1)) ? 1 : 0;
    s_is_last = is_last;
    if (is_last) {
      __threadfence();
      atomicExch(d_coop_cnt, 0u);
    }
  }
  __syncthreads();
  if (!s_is_last) return;

  const int total_entries = m_cnt * K;
  const bool do_grp = (out_n_unique != nullptr && grp_eid != nullptr && grp_off != nullptr &&
                       grp_cnt != nullptr && sorted_entry != nullptr &&
                       total_entries > 0 && total_entries <= MAX_ENT && n_experts <= MAX_E &&
                       (grp_max_tile == 0 || grp_max_tile >= m_cnt));

  // Phase 2: 1 warp/token softmax + exact top-K (aliases dead Phase-1 SMEM for s_wp/s_wsum_j -> 0 B spill, exact warp-tree wsum).
  for (int m = wid; m < m_cnt; m += NWARPS) {
    float ex = 0.0f, tl = 0.0f;
    const float* lm = logits + static_cast<size_t>(m) * n_experts;
    float* s_wp_w = s_phase.p2.s_wp[wid];
    float* s_ws_w = s_phase.p2.s_wsum_j[wid];
    float lmax = -1e30f;
    #pragma unroll
    for (int j = 0; j < NP; ++j) {
      const int e = lane + (j << 5);
      const float v = (e < n_experts) ? p4_ld_cg_f32(lm + e) : -1e30f;
      s_wp_w[e] = v;
      lmax = fmaxf(lmax, v);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, off));
    }

    #pragma unroll 1
    for (int j = 0; j < NP; ++j) {
      const int e = lane + (j << 5);
      const float w = (e < n_experts)
          ? eval_exp_neg(is_neutr, tbl, TBL_EXP_ATTN, s_wp_w[e] - lmax, &ex, &tl)
          : 0.0f;
      s_wp_w[e] = w;
      const float wsum = warp_reduce_sum(w);
      if (lane == 0) s_ws_w[j] = wsum;
    }

    float inv_den = 0.0f;
    if (lane == 0) {
      float ws = 0.0f;
      if constexpr (NP == 8) {
        const float p0 = s_ws_w[0] + s_ws_w[4];
        const float p1 = s_ws_w[1] + s_ws_w[5];
        const float p2 = s_ws_w[2] + s_ws_w[6];
        const float p3 = s_ws_w[3] + s_ws_w[7];
        ws = (p0 + p2) + (p1 + p3);
      } else {
        const float q0 = (s_ws_w[0] + s_ws_w[8])  + (s_ws_w[4] + s_ws_w[12]);
        const float q1 = (s_ws_w[1] + s_ws_w[9])  + (s_ws_w[5] + s_ws_w[13]);
        const float q2 = (s_ws_w[2] + s_ws_w[10]) + (s_ws_w[6] + s_ws_w[14]);
        const float q3 = (s_ws_w[3] + s_ws_w[11]) + (s_ws_w[7] + s_ws_w[15]);
        ws = (q0 + q2) + (q1 + q3);
      }
      float ex_r = 0.0f, tl_r = 0.0f;
      inv_den = is_neutr ? eval_fast_softmax_recip(tbl, ws, n_experts, &ex_r, &tl_r) : (1.0f / ws);
      ex += ex_r;
      tl += tl_r;
    }
    inv_den = __shfl_sync(0xFFFFFFFFu, inv_den, 0);

    #pragma unroll
    for (int j = 0; j < NP; ++j) {
      const int e = lane + (j << 5);
      s_wp_w[e] = (e < n_experts) ? fmaxf(s_wp_w[e] * inv_den, 0.0f) : 0.0f;
    }

    uint32_t used_mask = 0u;
    for (int k = 0; k < K; ++k) {
      float bp = -1.0f;
      int32_t bi = 0;
      #pragma unroll
      for (int j = 0; j < NP; ++j) {
        const int e = lane + (j << 5);
        if (e < n_experts && ((used_mask >> j) & 1u) == 0u) {
          const float vp = s_wp_w[e];
          if (vp > bp || (vp == bp && e < bi)) {
            bp = vp;
            bi = e;
          }
        }
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const float op = __shfl_xor_sync(0xFFFFFFFFu, bp, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (op > bp || (op == bp && oi < bi)) {
          bp = op;
          bi = oi;
        }
      }
      if ((bi & 31) == lane) used_mask |= (1u << (bi >> 5));
      if (lane == 0) {
        s_top_w[m][k] = bp;
        s_top_i[m][k] = bi;
      }
    }

    float inv_sum = 0.0f;
    if (lane == 0) {
      float sum_p = 0.0f;
      for (int k = 0; k < K; ++k) sum_p += s_top_w[m][k];
      const float clamped_sum = fmaxf(sum_p, 6.103515625e-5f);
      if (is_neutr) {
        const float rs = eval_rsqrt(1, tbl, clamped_sum, &ex, &tl);
        inv_sum = rs * rs;
      } else {
        inv_sum = 1.0f / clamped_sum;
      }
    }
    inv_sum = __shfl_sync(0xFFFFFFFFu, inv_sum, 0);
    __syncwarp();
    if (lane < K) {
      const int32_t eid = s_top_i[m][lane];
      sel_ids[static_cast<size_t>(m) * K + lane] = eid;
      sel_weights[static_cast<size_t>(m) * K + lane] = s_top_w[m][lane] * inv_sum;
      s_sel[m * K + lane] = eid;
      if (do_grp && eid >= 0 && eid < n_experts) {
        atomicAdd(&s_gcnt[eid], 1u);
      }
    }
    if (is_neutr) warp_record_telemetry(ex, tl, d_ex, d_tl, CH_MOE_ROUTER);
  }

  if (!do_grp) return;
  __syncthreads();

  // Phase 3: Parallel ballot-bucket compaction + prefix scan + scatter (supports total_entries <= MAX_ENT).
  const bool bucket_desc = (grp_max_tile > 0 && total_entries <= 512);
  const uint32_t lt_mask = (1u << lane) - 1u;
  const int w_beg = wid * (MAX_IT * 32);
  uint32_t m0_arr[MAX_IT], m1_arr[MAX_IT], m2_arr[MAX_IT];
  int l0 = 0, l1 = 0, l2 = 0;
  #pragma unroll
  for (int it = 0; it < MAX_IT; ++it) {
    const int e = w_beg + (it << 5) + lane;
    const uint32_t c = (e < n_experts) ? s_gcnt[e] : 0u;
    const bool p0 = bucket_desc ? (c >= 5u) : (c > 0u);
    const bool p1 = bucket_desc && (c >= 2u && c <= 4u);
    const bool p2 = bucket_desc && (c == 1u);
    const uint32_t m0 = __ballot_sync(0xFFFFFFFFu, p0);
    const uint32_t m1 = __ballot_sync(0xFFFFFFFFu, p1);
    const uint32_t m2 = __ballot_sync(0xFFFFFFFFu, p2);
    m0_arr[it] = m0;
    m1_arr[it] = m1;
    m2_arr[it] = m2;
    l0 += __popc(m0);
    l1 += __popc(m1);
    l2 += __popc(m2);
  }
  if (lane == 0) {
    s_wcnt[0][wid] = l0;
    s_wcnt[1][wid] = l1;
    s_wcnt[2][wid] = l2;
  }
  __syncthreads();

  int off0 = 0, off1 = 0, off2 = 0;
  int tot0 = 0, tot1 = 0, tot2 = 0;
  #pragma unroll
  for (int w = 0; w < NWARPS; ++w) {
    if (w < wid) {
      off0 += s_wcnt[0][w];
      off1 += s_wcnt[1][w];
      off2 += s_wcnt[2][w];
    }
    tot0 += s_wcnt[0][w];
    tot1 += s_wcnt[1][w];
    tot2 += s_wcnt[2][w];
  }
  #pragma unroll
  for (int it = 0; it < MAX_IT; ++it) {
    const int e = w_beg + (it << 5) + lane;
    const uint32_t m0 = m0_arr[it];
    const uint32_t m1 = m1_arr[it];
    const uint32_t m2 = m2_arr[it];
    if ((m0 >> lane) & 1u) s_b0[off0 + __popc(m0 & lt_mask)] = e;
    if ((m1 >> lane) & 1u) s_b1[off1 + __popc(m1 & lt_mask)] = e;
    if ((m2 >> lane) & 1u) s_b2[off2 + __popc(m2 & lt_mask)] = e;
    off0 += __popc(m0);
    off1 += __popc(m1);
    off2 += __popc(m2);
  }
  __syncthreads();

  const int nu = tot0 + tot1 + tot2;
  if (tid == 0) *out_n_unique = nu;
  int run_off = 0;
  for (int gbase = 0; gbase < nu; gbase += 64) {
    int32_t my_e = -1;
    int32_t my_c = 0;
    int my_incl = 0;
    if (wid < 2) {
      const int g = gbase + tid;
      if (g < nu) {
        if (g < tot0)             my_e = s_b0[g];
        else if (g < tot0 + tot1) my_e = s_b1[g - tot0];
        else                      my_e = s_b2[g - tot0 - tot1];
        my_c = static_cast<int32_t>(s_gcnt[my_e]);
      }
      my_incl = my_c;
      #pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const int oc = __shfl_up_sync(0xFFFFFFFFu, my_incl, off);
        if (lane >= off) my_incl += oc;
      }
      if (lane == 31) s_wsum[wid] = my_incl;
      if (wid == 0 && g < nu) {
        const int exc = run_off + my_incl - my_c;
        grp_eid[g] = my_e;
        grp_off[g] = exc;
        grp_cnt[g] = my_c;
        s_goff[my_e] = exc;
      }
    }
    __syncthreads();
    if (wid == 1) {
      const int g = gbase + tid;
      if (g < nu) {
        const int exc = run_off + s_wsum[0] + my_incl - my_c;
        grp_eid[g] = my_e;
        grp_off[g] = exc;
        grp_cnt[g] = my_c;
        s_goff[my_e] = exc;
      }
    }
    run_off += s_wsum[0] + s_wsum[1];
    __syncthreads();
  }
  for (int i = tid; i < total_entries; i += NTHR) {
    const int32_t e = s_sel[i];
    if (e >= 0 && e < n_experts) {
      const int pos = atomicAdd(&s_goff[e], 1);
      sorted_entry[pos] = i;
    }
  }
  for (int i = run_off + tid; i < total_entries; i += NTHR) {
    sorted_entry[i] = -1;
  }
}

// V16: Warp-wide 32-bit unsigned max/min via hardware REDUX (sm_80+, 1 instruction vs 5 shuffles).
__device__ __forceinline__ uint32_t strata_warp_reduce_max_u32(uint32_t v) {
#if !defined(STRATA_HIP_AMD) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  return __reduce_max_sync(0xFFFFFFFFu, v);
#else
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v = max(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
  }
  return v;
#endif
}

__device__ __forceinline__ uint32_t strata_warp_reduce_min_u32(uint32_t v) {
#if !defined(STRATA_HIP_AMD) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  return __reduce_min_sync(0xFFFFFFFFu, v);
#else
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v = min(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
  }
  return v;
#endif
}

// v12 5090 Winner: (f) 64-CTA R=4 coop d64 P5 router (7.529 us, 0ULP_EXACT, -0.274 ms/r vs nsys).
// Coalesced branchless u32+shfl E5 loader, full dynamic-SMEM FP32 x (BM*8 KiB), register-only Top-K,
// 1-warp zero-barrier Phase-3 grouping, deferred *d_coop_cnt = 0u, exact is_neutr spline + telemetry.
template <int BM, int P3_WARPS = 1, int KR = 4, bool FULL_X16 = false, int NTHR = 256>
__global__ __launch_bounds__(NTHR, (NTHR == 512 || BM >= 9) ? 1 : 2)
void k_moe_router_p5_coop_r4_d64(
    const uint8_t* __restrict__ w_ptr,
    const float* __restrict__ x,
    float* __restrict__ logits,
    int32_t* __restrict__ sel_ids,
    float* __restrict__ sel_weights,
    int32_t K,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    uint32_t* __restrict__ d_coop_cnt,
    uint8_t p5_per_row, uint8_t p5_base_exp,
    float scale,
    int32_t* __restrict__ out_n_unique,
    int32_t* __restrict__ grp_eid,
    int32_t* __restrict__ grp_off,
    int32_t* __restrict__ grp_cnt,
    int32_t* __restrict__ sorted_entry,
    int32_t grp_max_tile,
    const int32_t* __restrict__ d_tok_bi = nullptr,
    uint8_t exp_l1 = 0u) {
  static_assert(BM >= 2 && BM <= 16, "k_moe_router_p5_coop_r4_d64 supports BM in [2, 16]");
  static_assert(P3_WARPS == 1 || P3_WARPS == 8, "P3_WARPS must be 1 or 8");
  static_assert(KR == 8 || KR == 4 || KR == 2, "KR must be 8, 4, or 2");
  static_assert(NTHR == 256 || NTHR == 512, "NTHR must be 256 or 512");
  static_assert(KR != 8 || NTHR == 512, "KR == 8 requires NTHR == 512");
  static_assert(!FULL_X16 || (BM >= 9 && BM <= 16 && KR == 4 && NTHR == 512),
                "FULL_X16 requires BM in [9, 16], KR == 4, NTHR == 512");
  constexpr int kExperts   = 256;
  constexpr int kCols      = 2048;
  constexpr int kCols4     = kCols >> 2;
  constexpr int kXChunk    = (BM <= 8 || FULL_X16) ? BM : 8; // Non-X16 uses 2-chunk FP32 SMEM staging (max 66,560 B)
  constexpr int kXStride   = 520;                            // Even/odd split (c4&1)*260 + (c4>>1): 0 bank conflicts on STS/LDS.128
  constexpr int kR         = KR;
  constexpr int kNthr      = NTHR;
  constexpr int kWarps     = kNthr >> 5;                     // 8 for NTHR=256, 16 for NTHR=512
  constexpr int kWPerRow   = kWarps / kR;                    // 2 for (256,KR=4) and (512,KR=8); 4 for (256,KR=2) and (512,KR=4)
  static_assert(kWPerRow == 2 || kWPerRow == 4, "kWPerRow must be 2 or 4");
  constexpr int kChunksIt  = 32 * kWPerRow;                  // 64 for kWPerRow=2, 128 for kWPerRow=4
  constexpr int kTIters    = 256 / kChunksIt;                // 4 for kWPerRow=2, 2 for kWPerRow=4
  constexpr uint32_t kLastCnt = static_cast<uint32_t>(kExperts / kR - 1);
  constexpr int kTotMax    = BM * 8;
  constexpr int kScanWarps = (kTotMax + 31) >> 5;

  const int r_base   = static_cast<int>(blockIdx.x) * kR;
  const int tid      = static_cast<int>(threadIdx.x);
  const int wid      = tid >> 5;
  const int lane     = tid & 31;
  const int lane_grp = (kWPerRow == 2) ? (tid & 63) : (tid & 127);
  const int grp      = (kWPerRow == 2) ? (tid >> 6) : (tid >> 7); // 0..kR-1 -> row within kR-expert tile
  const int w_in_grp = (tid >> 5) & (kWPerRow - 1);               // 0..kWPerRow-1 within group
  const uint64_t ef_pol = strata_l2_evict_first_policy();

  extern __shared__ float4 s_dyn_f4[];
  __shared__ float    s_red[kR][BM][kWPerRow];
  __shared__ int32_t  s_is_last;
  __shared__ uint32_t s_gcnt[kExperts];
  __shared__ int32_t  s_goff[kExperts];
  __shared__ int32_t  s_sel[kTotMax];
  __shared__ int32_t  s_b0[kTotMax];
  __shared__ int32_t  s_b1[kTotMax];
  __shared__ int32_t  s_b2[kTotMax];
  __shared__ int32_t  s_wcnt[3][8];
  __shared__ int32_t  s_wsum[kScanWarps];

  const int r = r_base + grp;
  const size_t e5_plane = bf16_p5_e5_plane_off(kExperts, kCols);
  const size_t be_off   = bf16_p5_row_be_off(kExperts, kCols);
  const int32_t e5_rb   = bf16_p5_e5_row_bytes(kCols);
  const uint32_t be = p5_per_row ? static_cast<uint32_t>(__ldg(w_ptr + be_off + r))
                                 : static_cast<uint32_t>(p5_base_exp);
  const uint2* sm_row = reinterpret_cast<const uint2*>(w_ptr + static_cast<size_t>(r) * kCols);
  const uint8_t* e5_row = w_ptr + e5_plane + static_cast<size_t>(r) * e5_rb;

  // Wait for upstream writer (hc_ffn_up) before reading dynamic x / d_tok_bi / d_coop_cnt.
  strata_pdl_wait();

  // Hoist ALL kTIters P5 global weight loads into registers ahead of SMEM staging & unpack/FMA.
  // Stays register-resident across both chunks for BM > 8 && !FULL_X16 (8 regs at NTHR=512, 16 at NTHR=256/KR=8).
  uint2    sm8_h[kTIters];
  uint32_t ea_h[kTIters];
  uint32_t eb_h[kTIters];
  #pragma unroll
  for (int t = 0; t < kTIters; ++t) {
    const int b8 = t * kChunksIt + lane_grp;
    const int wbase8 = t * kChunksIt + w_in_grp * 32;
    sm8_h[t] = ld_global_evict_first_u2(sm_row + b8, ef_pol);
    const uint32_t* e5_u32 = reinterpret_cast<const uint32_t*>(e5_row) + (wbase8 >> 3) * 10;
    ea_h[t] = strata_rt_ld_ef_u32(e5_u32 + lane, ef_pol);
    eb_h[t] = (lane < 8) ? strata_rt_ld_ef_u32(e5_u32 + 32 + lane, ef_pol) : 0u;
  }

  // Load FP32 x chunk 0 into dynamic SMEM with bank-conflict-free even/odd split (stride 520 float4/token).
  const float4* x_f4 = reinterpret_cast<const float4*>(x);
  if constexpr (kNthr == 512) {
    const float4* x_f4_t = x_f4 + tid;
    const int dst_c = (tid & 1) * 260 + (tid >> 1);
    #pragma unroll
    for (int m = 0; m < kXChunk; ++m) {
      s_dyn_f4[m * kXStride + dst_c] = __ldg(x_f4_t + m * kCols4);
    }
  } else {
    #pragma unroll
    for (int idx = tid; idx < kXChunk * kCols4; idx += kNthr) {
      const int c4 = idx & 511;
      const int m  = idx >> 9;
      s_dyn_f4[m * kXStride + ((c4 & 1) * 260 + (c4 >> 1))] = __ldg(x_f4 + idx);
    }
  }
  __syncthreads();

  auto unpack_p5_w = [lane, be](uint2 sm8, uint32_t e_a, uint32_t e_b,
                                float2& f0, float2& f1, float2& f2, float2& f3) {
    const int bo = lane * 5;
    const int k0 = bo >> 2;
    const int k1 = k0 + 1;
    const int sh = (bo & 3) << 3;
    const uint32_t wa0 = __shfl_sync(0xFFFFFFFFu, e_a, k0 & 31);
    const uint32_t wb0 = __shfl_sync(0xFFFFFFFFu, e_b, k0 & 31);
    const uint32_t wa1 = __shfl_sync(0xFFFFFFFFu, e_a, k1 & 31);
    const uint32_t wb1 = __shfl_sync(0xFFFFFFFFu, e_b, k1 & 31);
    const uint32_t w0  = (k0 < 32) ? wa0 : wb0;
    const uint32_t w1  = (k1 < 32) ? wa1 : wb1;
    const uint32_t lo32 = __funnelshift_r(w0, w1, sh);
    const uint32_t hi8  = (w1 >> sh) & 0xFFu;
    const uint4 wv = bf16_p5_unpack8_u4(sm8, lo32, hi8, be);
    f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
    f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
    f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
    f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
  };

  float acc[kXChunk];
  #pragma unroll
  for (int m = 0; m < kXChunk; ++m) acc[m] = 0.0f;

  // Chunk 0: tokens [0, kXChunk) from bank-conflict-free SMEM (zero global x reads).
  #pragma unroll
  for (int t = 0; t < kTIters; ++t) {
    const int b8 = t * kChunksIt + lane_grp;
    float2 f0, f1, f2, f3;
    unpack_p5_w(sm8_h[t], ea_h[t], eb_h[t], f0, f1, f2, f3);
    #pragma unroll
    for (int m = 0; m < kXChunk; ++m) {
      const int s_base = m * kXStride + b8;
      const float4 a0 = s_dyn_f4[s_base];
      float d = f0.x * a0.x;
      d = fmaf(f0.y, a0.y, d);
      d = fmaf(f1.x, a0.z, d);
      d = fmaf(f1.y, a0.w, d);
      const float4 a1 = s_dyn_f4[s_base + 260];
      d = fmaf(f2.x, a1.x, d);
      d = fmaf(f2.y, a1.y, d);
      d = fmaf(f3.x, a1.z, d);
      d = fmaf(f3.y, a1.w, d);
      acc[m] += d;
    }
  }

  // Reduce Chunk 0 accumulators to s_red immediately so Chunk 1 reuses the same 8 acc registers (-8 regs on BM>8!).
  #pragma unroll
  for (int m = 0; m < kXChunk; ++m) {
    const float v = warp_reduce_sum(acc[m]);
    if (lane == 0) s_red[grp][m][w_in_grp] = v;
  }

  // Chunk 1 (BM > 8 && !FULL_X16): strict FP32 SMEM staging for tokens [8, BM), reusing register-resident weights.
  if constexpr (BM > 8 && !FULL_X16) {
    constexpr int kRem = BM - 8;
    __syncthreads();
    if constexpr (kNthr == 512) {
      const float4* x_f4_t = x_f4 + tid;
      const int dst_c = (tid & 1) * 260 + (tid >> 1);
      #pragma unroll
      for (int m_l = 0; m_l < kRem; ++m_l) {
        s_dyn_f4[m_l * kXStride + dst_c] = __ldg(x_f4_t + (8 + m_l) * kCols4);
      }
    } else {
      #pragma unroll
      for (int idx = tid; idx < kRem * kCols4; idx += kNthr) {
        const int c4 = idx & 511;
        const int m_l = idx >> 9;
        s_dyn_f4[m_l * kXStride + ((c4 & 1) * 260 + (c4 >> 1))] = __ldg(x_f4 + 8 * kCols4 + idx);
      }
    }
    __syncthreads();
    #pragma unroll
    for (int m_l = 0; m_l < kRem; ++m_l) acc[m_l] = 0.0f;
    #pragma unroll
    for (int t = 0; t < kTIters; ++t) {
      const int b8 = t * kChunksIt + lane_grp;
      float2 f0, f1, f2, f3;
      unpack_p5_w(sm8_h[t], ea_h[t], eb_h[t], f0, f1, f2, f3);
      #pragma unroll
      for (int m_l = 0; m_l < kRem; ++m_l) {
        const int s_base = m_l * kXStride + b8;
        const float4 a0 = s_dyn_f4[s_base];
        float d = f0.x * a0.x;
        d = fmaf(f0.y, a0.y, d);
        d = fmaf(f1.x, a0.z, d);
        d = fmaf(f1.y, a0.w, d);
        const float4 a1 = s_dyn_f4[s_base + 260];
        d = fmaf(f2.x, a1.x, d);
        d = fmaf(f2.y, a1.y, d);
        d = fmaf(f3.x, a1.z, d);
        d = fmaf(f3.y, a1.w, d);
        acc[m_l] += d;
      }
    }
    #pragma unroll
    for (int m_l = 0; m_l < kRem; ++m_l) {
      const float v = warp_reduce_sum(acc[m_l]);
      if (lane == 0) s_red[grp][8 + m_l][w_in_grp] = v;
    }
  }
  __syncthreads();

  if (tid < BM * kR) {
    const int m  = (kR == 8) ? (tid >> 3) : ((kR == 4) ? (tid >> 2) : (tid >> 1));
    const int rl = tid & (kR - 1);
    float sum_r;
    if constexpr (kWPerRow == 2) {
      sum_r = s_red[rl][m][0] + s_red[rl][m][1];
    } else if constexpr (kR == 4) {
      sum_r = (s_red[rl][m][0] + s_red[rl][m][2]) + (s_red[rl][m][1] + s_red[rl][m][3]);
    } else {
      sum_r = (s_red[rl][m][0] + s_red[rl][m][1]) + (s_red[rl][m][2] + s_red[rl][m][3]);
    }
    logits[static_cast<size_t>(m) * kExperts + r_base + rl] = sum_r * scale;
  }
  __syncthreads();

  if (tid == 0) {
    s_is_last = (p4_atomic_add_acq_rel_u32(d_coop_cnt) == kLastCnt) ? 1 : 0;
  }
  // Zero s_gcnt ahead of the existing barrier so EXP_L1 can skip load_branchless_smem_spline + its __syncthreads().
  if (tid < kExperts) s_gcnt[tid] = 0u;
  __syncthreads();
  if (!s_is_last) {
    strata_pdl_launch_dependents();
    return;
  }

  // Last CTA ONLY: reuse dead kXChunk*kXStride*16 B s_dyn_f4 for 11.16 KiB BranchlessSmemSplineBuf + 256-512 B s_wsum_j (+0 B SMEM, 0 L1D misses!).
  static_assert(kXChunk * kXStride * sizeof(float4) >= sizeof(BranchlessSmemSplineBuf) + kWarps * 8 * sizeof(float),
                "s_dyn_f4 must fit BranchlessSmemSplineBuf + s_wsum_j");
  const FastSmemSplineRegs exp_r = load_fast_smem_spline_regs(TBL_EXP_ATTN);
  const BranchlessL1SplineBuf* bl_l1_ptr =
      (tbl.bl_l1 != nullptr)
          ? (reinterpret_cast<const BranchlessL1SplineBuf*>(tbl.bl_l1) + exp_r.l1_idx)
          : nullptr;
  const bool bl_ok = (is_neutr && branchless_smem_spline_ok(exp_r));
  const bool use_l1_exp = (exp_l1 != 0u) && bl_ok && bl_l1_ptr != nullptr && (bl_l1_ptr->valid != 0);
  const bool use_bl_exp = bl_ok && !use_l1_exp;
  BranchlessSmemSplineBuf* s_exp_bl = reinterpret_cast<BranchlessSmemSplineBuf*>(s_dyn_f4);
  float* s_wsum_j = reinterpret_cast<float*>(s_exp_bl + 1);
  float wp0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float wp1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const bool has_pre = (wid < BM) && (d_tok_bi == nullptr || __ldg(d_tok_bi + wid) >= 0);
  if (has_pre) {
    const float* row_pre = logits + static_cast<size_t>(wid) * kExperts;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      wp0[j] = p4_ld_cg_f32_nv(row_pre + lane + (j << 5));
      wp1[j] = p4_ld_cg_f32_nv(row_pre + lane + ((j + 4) << 5));
    }
  }
  if (use_bl_exp) {
    load_branchless_smem_spline(exp_r, s_exp_bl, tbl, tid, kNthr);
    __syncthreads();
  }

  const int total_entries = BM * K;
  auto process_token = [&](int m, bool reload_logits) {
    if (d_tok_bi != nullptr && __ldg(d_tok_bi + m) < 0) {
      if (lane < K) {
        sel_ids[static_cast<size_t>(m) * K + lane] = -1;
        sel_weights[static_cast<size_t>(m) * K + lane] = 0.0f;
        s_sel[m * K + lane] = -1;
      }
      return;
    }
    float ex = 0.0f, tl = 0.0f;
    if (reload_logits) {
      const float* row = logits + static_cast<size_t>(m) * kExperts;
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        wp0[j] = p4_ld_cg_f32_nv(row + lane + (j << 5));
        wp1[j] = p4_ld_cg_f32_nv(row + lane + ((j + 4) << 5));
      }
    }
    float lmax = fmaxf(fmaxf(fmaxf(wp0[0], wp0[1]), fmaxf(wp0[2], wp0[3])),
                       fmaxf(fmaxf(wp1[0], wp1[1]), fmaxf(wp1[2], wp1[3])));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, off));
    }

    float* wj = s_wsum_j + wid * 8;
    if (use_bl_exp) {
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        wp0[j] -= lmax;
        wp1[j] -= lmax;
      }
      eval4_exp_bl_ptr_nofb(1, wp0, exp_r, s_exp_bl, &ex, &tl);
      eval4_exp_bl_ptr_nofb(1, wp1, exp_r, s_exp_bl, &ex, &tl);
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float ws0 = warp_reduce_sum(wp0[j]);
        if (lane == 0) wj[j] = ws0;
      }
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float ws1 = warp_reduce_sum(wp1[j]);
        if (lane == 0) wj[4 + j] = ws1;
      }
    } else if (use_l1_exp) {
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float w = eval1_exp_bl_l1_nofb(1, wp0[j] - lmax, exp_r, tbl, &ex, &tl);
        wp0[j] = w;
        const float ws0 = warp_reduce_sum(w);
        if (lane == 0) wj[j] = ws0;
      }
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float w = eval1_exp_bl_l1_nofb(1, wp1[j] - lmax, exp_r, tbl, &ex, &tl);
        wp1[j] = w;
        const float ws1 = warp_reduce_sum(w);
        if (lane == 0) wj[4 + j] = ws1;
      }
    } else {
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float w = eval_exp_neg(is_neutr, tbl, TBL_EXP_ATTN, wp0[j] - lmax, &ex, &tl);
        wp0[j] = w;
        const float ws0 = warp_reduce_sum(w);
        if (lane == 0) wj[j] = ws0;
      }
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float w = eval_exp_neg(is_neutr, tbl, TBL_EXP_ATTN, wp1[j] - lmax, &ex, &tl);
        wp1[j] = w;
        const float ws1 = warp_reduce_sum(w);
        if (lane == 0) wj[4 + j] = ws1;
      }
    }

    float inv_den = 0.0f;
    if (lane == 0) {
      const float p0 = wj[0] + wj[4];
      const float p1 = wj[1] + wj[5];
      const float p2 = wj[2] + wj[6];
      const float p3 = wj[3] + wj[7];
      const float ws = (p0 + p2) + (p1 + p3);
      float ex_r = 0.0f, tl_r = 0.0f;
      inv_den = is_neutr ? eval_fast_softmax_recip(tbl, ws, kExperts, &ex_r, &tl_r) : (1.0f / ws);
      ex += ex_r;
      tl += tl_r;
    }
    inv_den = __shfl_sync(0xFFFFFFFFu, inv_den, 0);

    // 32-bit REDUX Top-K (0-ULP bit-exact tie-breaking, halves my_k[8] from 16 -> 8 regs).
    uint32_t pb[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float vp0 = fmaxf(wp0[j] * inv_den, 0.0f);
      const float vp1 = fmaxf(wp1[j] * inv_den, 0.0f);
      pb[j]     = ((vp0 == 0.0f) ? 0u : __float_as_uint(vp0)) + 1u;
      pb[j + 4] = ((vp1 == 0.0f) ? 0u : __float_as_uint(vp1)) + 1u;
    }

    float sum_p = 0.0f;
    float my_top_w = 0.0f;
    int32_t my_top_i = 0;
    auto topk_step = [&](int k) {
      const uint32_t m01 = max(pb[0], pb[1]);
      const uint32_t m23 = max(pb[2], pb[3]);
      const uint32_t m45 = max(pb[4], pb[5]);
      const uint32_t m67 = max(pb[6], pb[7]);
      const uint32_t loc_max = max(max(m01, m23), max(m45, m67));
      const uint32_t g_max = strata_warp_reduce_max_u32(loc_max);
      uint32_t loc_id = 256u;
      #pragma unroll
      for (int j = 7; j >= 0; --j) {
        if (pb[j] == g_max) loc_id = static_cast<uint32_t>(lane + (j << 5));
      }
      const int32_t bi = static_cast<int32_t>(strata_warp_reduce_min_u32(loc_id));
      const float bp = (g_max > 1u) ? __uint_as_float(g_max - 1u) : 0.0f;
      if ((bi & 31) == lane) {
        const int bi_j = bi >> 5;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          if (j == bi_j) pb[j] = 0u;
        }
      }
      if (lane == k) { my_top_w = bp; my_top_i = bi; }
      sum_p += bp;
    };
    if (K == 8) {
      #pragma unroll
      for (int k = 0; k < 8; ++k) topk_step(k);
    } else {
      for (int k = 0; k < K; ++k) topk_step(k);
    }

    float inv_sum = 0.0f;
    if (lane == 0) {
      const float clamped_sum = fmaxf(sum_p, 6.103515625e-5f);
      if (is_neutr) {
        const float rs = eval_rsqrt(1, tbl, clamped_sum, &ex, &tl);
        inv_sum = rs * rs;
      } else {
        inv_sum = 1.0f / clamped_sum;
      }
    }
    inv_sum = __shfl_sync(0xFFFFFFFFu, inv_sum, 0);
    if (lane < K) {
      sel_ids[static_cast<size_t>(m) * K + lane] = my_top_i;
      sel_weights[static_cast<size_t>(m) * K + lane] = my_top_w * inv_sum;
      s_sel[m * K + lane] = my_top_i;
      atomicAdd(&s_gcnt[my_top_i], 1u);
    }
    if (is_neutr) warp_record_telemetry(ex, tl, d_ex, d_tl, CH_MOE_ROUTER);
  };
  if constexpr (BM <= kWarps) {
    if (wid < BM) process_token(wid, false);
  } else {
    for (int m = wid; m < BM; m += kWarps) {
      process_token(m, m != wid);
    }
  }
  __syncthreads();

  const bool bucket_desc = (grp_max_tile > 0 && total_entries <= 512);
  const uint32_t lt_mask = (1u << lane) - 1u;
  if constexpr (P3_WARPS == 1) {
    if (wid == 0) {
      int run_t0 = 0, run_t1 = 0, run_t2 = 0;
      #pragma unroll
      for (int base = 0; base < kExperts; base += 32) {
        const int e = base + lane;
        const uint32_t c = s_gcnt[e];
        const bool p0 = bucket_desc ? (c >= 5u) : (c > 0u);
        const bool p1 = bucket_desc && (c >= 2u && c <= 4u);
        const bool p2 = bucket_desc && (c == 1u);
        const uint32_t m0 = __ballot_sync(0xFFFFFFFFu, p0);
        const uint32_t m1 = __ballot_sync(0xFFFFFFFFu, p1);
        const uint32_t m2 = __ballot_sync(0xFFFFFFFFu, p2);
        if (p0) s_b0[run_t0 + __popc(m0 & lt_mask)] = e;
        if (p1) s_b1[run_t1 + __popc(m1 & lt_mask)] = e;
        if (p2) s_b2[run_t2 + __popc(m2 & lt_mask)] = e;
        run_t0 += __popc(m0);
        run_t1 += __popc(m1);
        run_t2 += __popc(m2);
      }
      __syncwarp();
      const int nu = run_t0 + run_t1 + run_t2;
      if (lane == 0) *out_n_unique = nu;
      int run_off = 0;
      for (int gbase = 0; gbase < nu; gbase += 32) {
        const int g = gbase + lane;
        int32_t e = -1, c = 0;
        if (g < nu) {
          if (g < run_t0)               e = s_b0[g];
          else if (g < run_t0 + run_t1) e = s_b1[g - run_t0];
          else                          e = s_b2[g - run_t0 - run_t1];
          c = static_cast<int32_t>(s_gcnt[e]);
        }
        int incl = c;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
          const int oc = __shfl_up_sync(0xFFFFFFFFu, incl, off);
          if (lane >= off) incl += oc;
        }
        if (g < nu) {
          const int exc = run_off + incl - c;
          grp_eid[g] = e;
          grp_off[g] = exc;
          grp_cnt[g] = c;
          s_goff[e] = exc;
        }
        run_off += __shfl_sync(0xFFFFFFFFu, incl, 31);
      }
      __syncwarp();
      for (int base = 0; base < total_entries; base += 32) {
        const int i = base + lane;
        if (i < total_entries) {
          const int32_t e = s_sel[i];
          if (e >= 0 && e < kExperts) sorted_entry[atomicAdd(&s_goff[e], 1)] = i;
        }
      }
      for (int i = run_off + lane; i < total_entries; i += 32) sorted_entry[i] = -1;
    }
  } else {
    // Keep all NTHR threads hitting every __syncthreads(); only warps 0..7 execute Phase 3 work.
    const int e = tid;
    uint32_t m0 = 0u, m1 = 0u, m2 = 0u;
    if (wid < 8) {
      const uint32_t c = s_gcnt[e];
      m0 = __ballot_sync(0xFFFFFFFFu, bucket_desc ? (c >= 5u) : (c > 0u));
      m1 = __ballot_sync(0xFFFFFFFFu, bucket_desc && (c >= 2u && c <= 4u));
      m2 = __ballot_sync(0xFFFFFFFFu, bucket_desc && (c == 1u));
      if (lane == 0) {
        s_wcnt[0][wid] = __popc(m0);
        s_wcnt[1][wid] = __popc(m1);
        s_wcnt[2][wid] = __popc(m2);
      }
    }
    __syncthreads();
    int tot0 = 0, tot1 = 0, tot2 = 0;
    if (wid < 8) {
      int off0 = 0, off1 = 0, off2 = 0;
      #pragma unroll
      for (int w = 0; w < 8; ++w) {
        if (w < wid) { off0 += s_wcnt[0][w]; off1 += s_wcnt[1][w]; off2 += s_wcnt[2][w]; }
        tot0 += s_wcnt[0][w]; tot1 += s_wcnt[1][w]; tot2 += s_wcnt[2][w];
      }
      if ((m0 >> lane) & 1u) s_b0[off0 + __popc(m0 & lt_mask)] = e;
      if ((m1 >> lane) & 1u) s_b1[off1 + __popc(m1 & lt_mask)] = e;
      if ((m2 >> lane) & 1u) s_b2[off2 + __popc(m2 & lt_mask)] = e;
    }
    __syncthreads();
    int nu = 0;
    int32_t my_e = -1, my_c = 0, my_incl = 0;
    if (wid < 8) {
      nu = tot0 + tot1 + tot2;
      if (tid == 0) *out_n_unique = nu;
      if (wid < kScanWarps) {
        const int g = tid;
        if (g < nu) {
          if (g < tot0)             my_e = s_b0[g];
          else if (g < tot0 + tot1) my_e = s_b1[g - tot0];
          else                      my_e = s_b2[g - tot0 - tot1];
          my_c = static_cast<int32_t>(s_gcnt[my_e]);
        }
        my_incl = my_c;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
          const int oc = __shfl_up_sync(0xFFFFFFFFu, my_incl, off);
          if (lane >= off) my_incl += oc;
        }
        if (lane == 31) s_wsum[wid] = my_incl;
        if (wid == 0 && g < nu) {
          const int exc = my_incl - my_c;
          grp_eid[g] = my_e; grp_off[g] = exc; grp_cnt[g] = my_c; s_goff[my_e] = exc;
        }
      }
    }
    __syncthreads();
    if (wid >= 1 && wid < kScanWarps) {
      const int g = tid;
      if (g < nu) {
        int prior = 0;
        #pragma unroll
        for (int w = 0; w < kScanWarps; ++w) {
          if (w < wid) prior += s_wsum[w];
        }
        const int exc = prior + my_incl - my_c;
        grp_eid[g] = my_e; grp_off[g] = exc; grp_cnt[g] = my_c; s_goff[my_e] = exc;
      }
    }
    __syncthreads();
    if (wid < 8) {
      if (tid < total_entries) {
        const int32_t se = s_sel[tid];
        if (se >= 0 && se < kExperts) sorted_entry[atomicAdd(&s_goff[se], 1)] = tid;
      }
      int tot_g = 0;
      #pragma unroll
      for (int w = 0; w < kScanWarps; ++w) tot_g += s_wsum[w];
      if (tot_g + tid < total_entries) sorted_entry[tot_g + tid] = -1;
    }
  }

  // Deferred reset after Phase 3 (no critical-path threadfence/atomicExch before Phase 2).
  if (tid == 0) *d_coop_cnt = 0u;
  strata_pdl_launch_dependents();
}

// V16 Raw-BF16 Zero-Dynamic-SMEM 128x256 Coop Router (1.00-wave on RTX 5090, 0-ULP exact with p5_coop_r4_d64).
// - Grid: dim3(128) (2 expert rows/CTA = 1.00 wave on 170 SMs, half atomic contention), Block: dim3(256) (8 warps/CTA
//   = 4 warps/row), dyn_smem=0 (~3.7-4.7 KiB static SMEM).
// - Phase 1: 2 x uint4 (16 raw BF16 weights = 32 B/thread; 4 warps x 32 lanes x 16 = 2048 cols) hoisted BEFORE
//   strata_pdl_wait(), reading FP32 x directly via L1/L2 __ldg(float4) in lockstep across both row groups (ZERO x SMEM
//   copy, ZERO pre-FMA __syncthreads(), exact 2-iter x 4-warp FP32 sum + (s[0]+s[2])+(s[1]+s[3]) matching p5_coop_r4_d64).
// - Single-thread (tid==0) float2 logit store for both rows in strict program order ahead of acq_rel rendezvous (==127u)
//   saves 1 barrier on all 128 CTAs.
// - Phase 2 (last CTA): vectorized p4_ld_cg_f4 logits reload, eval4_exp_flat_l1_nofb() (ZERO 11.4 KiB SMEM spline copy!),
//   32-bit REDUX Top-8 (__reduce_max_sync + __reduce_min_sync exact ascending-id tie-break).
// - Phase 3: P3_WARPS=1 default for M<=8 (0 barriers vs 5), P3_WARPS=8 for M=9..16; safe deferred reset + PDL signal.
#ifdef STRATA_ENABLE_V16_ABLATIONS
template <int BM, int P3_WARPS = 1>
__global__ __launch_bounds__(256)
void k_moe_router_raw_bf16_coop(
    const uint8_t* __restrict__ w_ptr,
    const float* __restrict__ x,
    float* __restrict__ logits,
    int32_t* __restrict__ sel_ids,
    float* __restrict__ sel_weights,
    int32_t K,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    uint32_t* __restrict__ d_coop_cnt,
    float scale,
    int32_t* __restrict__ out_n_unique,
    int32_t* __restrict__ grp_eid,
    int32_t* __restrict__ grp_off,
    int32_t* __restrict__ grp_cnt,
    int32_t* __restrict__ sorted_entry,
    int32_t grp_max_tile,
    const int32_t* __restrict__ d_tok_bi = nullptr) {
  static_assert(BM >= 2 && BM <= 16, "k_moe_router_raw_bf16_coop supports BM in [2, 16]");
  static_assert(P3_WARPS == 1 || P3_WARPS == 8, "P3_WARPS must be 1 or 8");
  constexpr int kExperts   = 256;
  constexpr int kCols      = 2048;
  constexpr int kCols4     = kCols >> 2;
  constexpr int kR         = 2;
  constexpr int kWPerRow   = 4;
  constexpr int kChunksIt  = 32 * kWPerRow;                      // 128 uint4 blocks per iter
  constexpr int kTIters    = 256 / kChunksIt;                    // 2 iters -> full 2048-col row
  constexpr uint32_t kLastCnt = static_cast<uint32_t>(kExperts / kR - 1);  // 127u
  constexpr int kTotMax    = BM * 8;
  constexpr int kScanWarps = (kTotMax + 31) >> 5;

  const int r_base   = static_cast<int>(blockIdx.x) << 1;
  const int tid      = static_cast<int>(threadIdx.x);
  const int wid      = tid >> 5;
  const int lane     = tid & 31;
  const int row_grp  = wid >> 2;         // 0 or 1 -> expert row r_base + row_grp
  const int w_in_row = wid & 3;          // 0..3 -> warp index within expert row
  const int lane_grp = tid & 127;        // 0..127 -> (w_in_row << 5) | lane
  const int r        = r_base + row_grp;

  // Hoist 2 x uint4 raw BF16 weight loads (16 weights = 32 B/thread = full row across 4 warps)
  // BEFORE strata_pdl_wait() to overlap DRAM latency!
  const uint4* w_row = reinterpret_cast<const uint4*>(w_ptr + static_cast<size_t>(r) * (kCols * 2));
  const uint64_t ef_pol = strata_l2_evict_first_policy();
  const uint4 wv0 = ld_global_evict_first_u4(w_row + lane_grp, ef_pol);
  const uint4 wv1 = ld_global_evict_first_u4(w_row + kChunksIt + lane_grp, ef_pol);

  __shared__ float    s_red[kR][BM][kWPerRow];
  __shared__ int32_t  s_is_last;
  __shared__ uint32_t s_gcnt[kExperts];
  __shared__ int32_t  s_goff[kExperts];
  __shared__ int32_t  s_sel[kTotMax];
  __shared__ int32_t  s_b0[kTotMax];
  __shared__ int32_t  s_b1[kTotMax];
  __shared__ int32_t  s_b2[kTotMax];
  __shared__ int32_t  s_wcnt[3][8];
  __shared__ int32_t  s_wsum[kScanWarps];

  // Wait for upstream writer (hc_ffn_up) before reading dynamic FP32 x / d_tok_bi / d_coop_cnt.
  strata_pdl_wait();

  // Direct L1/L2 __ldg(float4) reads of FP32 x across all BM tokens (ZERO x SMEM copy, ZERO pre-FMA __syncthreads()).
  // Both row_grp=0 and row_grp=1 read identical x cols in lockstep per iter; 2-iter x 4-warp FP32 accumulation matches
  // k_moe_router_p5_coop_r4_d64 (kR=4, kWPerRow=4) bit-for-bit.
  const float4* x4 = reinterpret_cast<const float4*>(x);
  float acc[BM];
  #pragma unroll
  for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

  #pragma unroll
  for (int t = 0; t < kTIters; ++t) {
    const uint4 wv = (t == 0) ? wv0 : wv1;
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
    const int i4 = (t * kChunksIt + lane_grp) << 1;
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      const size_t base4 = static_cast<size_t>(m) * kCols4 + i4;
      const float4 a0 = __ldg(x4 + base4 + 0);
      const float4 a1 = __ldg(x4 + base4 + 1);
      float d = f0.x * a0.x;
      d = fmaf(f0.y, a0.y, d);
      d = fmaf(f1.x, a0.z, d);
      d = fmaf(f1.y, a0.w, d);
      d = fmaf(f2.x, a1.x, d);
      d = fmaf(f2.y, a1.y, d);
      d = fmaf(f3.x, a1.z, d);
      d = fmaf(f3.y, a1.w, d);
      acc[m] += d;
    }
  }

  #pragma unroll
  for (int m = 0; m < BM; ++m) {
    const float v = warp_reduce_sum(acc[m]);
    if (lane == 0) s_red[row_grp][m][w_in_row] = v;
  }
  s_gcnt[tid] = 0u;
  __syncthreads();

  // Single-thread vectorized float2 logit store for both rows (r_base, r_base+1) in strict program order
  // ahead of acq_rel rendezvous (==127u) saves 1 barrier on all 128 CTAs; 4-warp tree matches p5_coop_r4_d64 0-ULP.
  if (tid == 0) {
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      const float sum0 = (s_red[0][m][0] + s_red[0][m][2]) + (s_red[0][m][1] + s_red[0][m][3]);
      const float sum1 = (s_red[1][m][0] + s_red[1][m][2]) + (s_red[1][m][1] + s_red[1][m][3]);
      *reinterpret_cast<float2*>(logits + static_cast<size_t>(m) * kExperts + r_base) =
          make_float2(sum0 * scale, sum1 * scale);
    }
    s_is_last = (p4_atomic_add_acq_rel_u32(d_coop_cnt) == kLastCnt) ? 1 : 0;
  }
  __syncthreads();
  if (!s_is_last) {
    strata_pdl_launch_dependents();
    return;
  }

  // Last CTA ONLY: Phase 2 (1 warp/token softmax + 32-bit REDUX Top-K via flat L1 spline, 0 SMEM spline copy!).
  const FastSmemSplineRegs exp_r = load_fast_smem_spline_regs(TBL_EXP_ATTN);
  const bool do_grp = (out_n_unique != nullptr && grp_eid != nullptr && grp_off != nullptr &&
                       grp_cnt != nullptr && sorted_entry != nullptr);
  const int total_entries = BM * K;

  for (int m = wid; m < BM; m += 8) {
    if (d_tok_bi != nullptr && __ldg(d_tok_bi + m) < 0) {
      if (lane < K) {
        sel_ids[static_cast<size_t>(m) * K + lane] = -1;
        sel_weights[static_cast<size_t>(m) * K + lane] = 0.0f;
        s_sel[m * K + lane] = -1;
      }
      continue;
    }
    float ex = 0.0f, tl = 0.0f;
    const float4* row_f4 = reinterpret_cast<const float4*>(logits + static_cast<size_t>(m) * kExperts);
    const float4 v0 = p4_ld_cg_f4(row_f4 + lane);
    const float4 v1 = p4_ld_cg_f4(row_f4 + 32 + lane);

    float lmax = fmaxf(fmaxf(fmaxf(v0.x, v0.y), fmaxf(v0.z, v0.w)),
                       fmaxf(fmaxf(v1.x, v1.y), fmaxf(v1.z, v1.w)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, off));
    }

    float wp0[4] = {v0.x - lmax, v0.y - lmax, v0.z - lmax, v0.w - lmax};
    float wp1[4] = {v1.x - lmax, v1.y - lmax, v1.z - lmax, v1.w - lmax};
    eval4_exp_flat_l1_nofb(is_neutr, wp0, exp_r, tbl, &ex, &tl);
    eval4_exp_flat_l1_nofb(is_neutr, wp1, exp_r, tbl, &ex, &tl);

    const float lane_w = ((wp0[0] + wp0[1]) + (wp0[2] + wp0[3])) +
                         ((wp1[0] + wp1[1]) + (wp1[2] + wp1[3]));
    const float ws = warp_reduce_sum(lane_w);
    float inv_den = 0.0f;
    if (lane == 0) {
      float ex_r = 0.0f, tl_r = 0.0f;
      inv_den = is_neutr ? eval_fast_softmax_recip(tbl, ws, kExperts, &ex_r, &tl_r) : (1.0f / ws);
      ex += ex_r;
      tl += tl_r;
    }
    inv_den = __shfl_sync(0xFFFFFFFFu, inv_den, 0);

    // Encode non-negative float bits + 1u so 0u is exclusively the already-selected sentinel (safe even on 0.0f ties).
    uint32_t pb[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float p0 = fmaxf(wp0[i] * inv_den, 0.0f);
      const float p1 = fmaxf(wp1[i] * inv_den, 0.0f);
      pb[i]     = ((p0 == 0.0f) ? 0u : __float_as_uint(p0)) + 1u;
      pb[i + 4] = ((p1 == 0.0f) ? 0u : __float_as_uint(p1)) + 1u;
    }

    float sum_p = 0.0f;
    float my_top_w = 0.0f;
    int32_t my_top_i = 0;
    auto topk_step = [&](int k) {
      const uint32_t m01 = max(pb[0], pb[1]);
      const uint32_t m23 = max(pb[2], pb[3]);
      const uint32_t m45 = max(pb[4], pb[5]);
      const uint32_t m67 = max(pb[6], pb[7]);
      const uint32_t loc_max = max(max(m01, m23), max(m45, m67));
      const uint32_t g_max = strata_warp_reduce_max_u32(loc_max);
      uint32_t loc_id = 256u;
      #pragma unroll
      for (int j = 7; j >= 0; --j) {
        const uint32_t eid_j = static_cast<uint32_t>((j < 4) ? ((lane << 2) + j) : (128 + (lane << 2) + (j - 4)));
        if (pb[j] == g_max) loc_id = eid_j;
      }
      const int32_t bi = static_cast<int32_t>(strata_warp_reduce_min_u32(loc_id));
      const float bp = (g_max > 1u) ? __uint_as_float(g_max - 1u) : 0.0f;
      const int bi_lane = (bi & 127) >> 2;
      if (lane == bi_lane) {
        const int bi_j = ((bi >> 7) << 2) | (bi & 3);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          if (j == bi_j) pb[j] = 0u;
        }
      }
      if (lane == k) { my_top_w = bp; my_top_i = bi; }
      sum_p += bp;
    };
    if (K == 8) {
      #pragma unroll
      for (int k = 0; k < 8; ++k) topk_step(k);
    } else {
      for (int k = 0; k < K; ++k) topk_step(k);
    }

    float inv_sum = 0.0f;
    if (lane == 0) {
      const float clamped_sum = fmaxf(sum_p, 6.103515625e-5f);
      if (is_neutr) {
        const float rs = eval_rsqrt(1, tbl, clamped_sum, &ex, &tl);
        inv_sum = rs * rs;
      } else {
        inv_sum = 1.0f / clamped_sum;
      }
    }
    inv_sum = __shfl_sync(0xFFFFFFFFu, inv_sum, 0);
    if (lane < K) {
      sel_ids[static_cast<size_t>(m) * K + lane] = my_top_i;
      sel_weights[static_cast<size_t>(m) * K + lane] = my_top_w * inv_sum;
      s_sel[m * K + lane] = my_top_i;
      if (do_grp) atomicAdd(&s_gcnt[my_top_i], 1u);
    }
    if (is_neutr) warp_record_telemetry(ex, tl, d_ex, d_tl, CH_MOE_ROUTER);
  }
  __syncthreads();

  if (!do_grp) {
    if (tid == 0) {
      *d_coop_cnt = 0u;
      strata_pdl_launch_dependents();
    }
    return;
  }

  const bool bucket_desc = (grp_max_tile > 0 && total_entries <= 512);
  const uint32_t lt_mask = (1u << lane) - 1u;
  if constexpr (P3_WARPS == 1) {
    if (wid == 0) {
      int run_t0 = 0, run_t1 = 0, run_t2 = 0;
      #pragma unroll
      for (int base = 0; base < kExperts; base += 32) {
        const int e = base + lane;
        const uint32_t c = s_gcnt[e];
        const bool p0 = bucket_desc ? (c >= 5u) : (c > 0u);
        const bool p1 = bucket_desc && (c >= 2u && c <= 4u);
        const bool p2 = bucket_desc && (c == 1u);
        const uint32_t m0 = __ballot_sync(0xFFFFFFFFu, p0);
        const uint32_t m1 = __ballot_sync(0xFFFFFFFFu, p1);
        const uint32_t m2 = __ballot_sync(0xFFFFFFFFu, p2);
        if (p0) s_b0[run_t0 + __popc(m0 & lt_mask)] = e;
        if (p1) s_b1[run_t1 + __popc(m1 & lt_mask)] = e;
        if (p2) s_b2[run_t2 + __popc(m2 & lt_mask)] = e;
        run_t0 += __popc(m0);
        run_t1 += __popc(m1);
        run_t2 += __popc(m2);
      }
      __syncwarp();
      const int nu = run_t0 + run_t1 + run_t2;
      if (lane == 0) *out_n_unique = nu;
      int run_off = 0;
      for (int gbase = 0; gbase < nu; gbase += 32) {
        const int g = gbase + lane;
        int32_t e = -1, c = 0;
        if (g < nu) {
          if (g < run_t0)               e = s_b0[g];
          else if (g < run_t0 + run_t1) e = s_b1[g - run_t0];
          else                          e = s_b2[g - run_t0 - run_t1];
          c = static_cast<int32_t>(s_gcnt[e]);
        }
        int incl = c;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
          const int oc = __shfl_up_sync(0xFFFFFFFFu, incl, off);
          if (lane >= off) incl += oc;
        }
        if (g < nu) {
          const int exc = run_off + incl - c;
          grp_eid[g] = e;
          grp_off[g] = exc;
          grp_cnt[g] = c;
          s_goff[e] = exc;
        }
        run_off += __shfl_sync(0xFFFFFFFFu, incl, 31);
      }
      __syncwarp();
      for (int base = 0; base < total_entries; base += 32) {
        const int i = base + lane;
        if (i < total_entries) {
          const int32_t e = s_sel[i];
          if (e >= 0 && e < kExperts) sorted_entry[atomicAdd(&s_goff[e], 1)] = i;
        }
      }
      for (int i = run_off + lane; i < total_entries; i += 32) sorted_entry[i] = -1;
      __syncwarp();
      if (lane == 0) {
        *d_coop_cnt = 0u;
        strata_pdl_launch_dependents();
      }
    }
  } else {
    const int e = tid;
    const uint32_t c = s_gcnt[e];
    const uint32_t m0 = __ballot_sync(0xFFFFFFFFu, bucket_desc ? (c >= 5u) : (c > 0u));
    const uint32_t m1 = __ballot_sync(0xFFFFFFFFu, bucket_desc && (c >= 2u && c <= 4u));
    const uint32_t m2 = __ballot_sync(0xFFFFFFFFu, bucket_desc && (c == 1u));
    if (lane == 0) {
      s_wcnt[0][wid] = __popc(m0);
      s_wcnt[1][wid] = __popc(m1);
      s_wcnt[2][wid] = __popc(m2);
    }
    __syncthreads();
    int off0 = 0, off1 = 0, off2 = 0;
    int tot0 = 0, tot1 = 0, tot2 = 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (w < wid) { off0 += s_wcnt[0][w]; off1 += s_wcnt[1][w]; off2 += s_wcnt[2][w]; }
      tot0 += s_wcnt[0][w]; tot1 += s_wcnt[1][w]; tot2 += s_wcnt[2][w];
    }
    if ((m0 >> lane) & 1u) s_b0[off0 + __popc(m0 & lt_mask)] = e;
    if ((m1 >> lane) & 1u) s_b1[off1 + __popc(m1 & lt_mask)] = e;
    if ((m2 >> lane) & 1u) s_b2[off2 + __popc(m2 & lt_mask)] = e;
    __syncthreads();
    const int nu = tot0 + tot1 + tot2;
    if (tid == 0) *out_n_unique = nu;
    int32_t my_e = -1, my_c = 0, my_incl = 0;
    if (wid < kScanWarps) {
      const int g = tid;
      if (g < nu) {
        if (g < tot0)             my_e = s_b0[g];
        else if (g < tot0 + tot1) my_e = s_b1[g - tot0];
        else                      my_e = s_b2[g - tot0 - tot1];
        my_c = static_cast<int32_t>(s_gcnt[my_e]);
      }
      my_incl = my_c;
      #pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const int oc = __shfl_up_sync(0xFFFFFFFFu, my_incl, off);
        if (lane >= off) my_incl += oc;
      }
      if (lane == 31) s_wsum[wid] = my_incl;
      if (wid == 0 && g < nu) {
        const int exc = my_incl - my_c;
        grp_eid[g] = my_e; grp_off[g] = exc; grp_cnt[g] = my_c; s_goff[my_e] = exc;
      }
    }
    __syncthreads();
    if (wid >= 1 && wid < kScanWarps) {
      const int g = tid;
      if (g < nu) {
        int prior = 0;
        #pragma unroll
        for (int w = 0; w < kScanWarps; ++w) {
          if (w < wid) prior += s_wsum[w];
        }
        const int exc = prior + my_incl - my_c;
        grp_eid[g] = my_e; grp_off[g] = exc; grp_cnt[g] = my_c; s_goff[my_e] = exc;
      }
    }
    __syncthreads();
    if (tid < total_entries) {
      const int32_t se = s_sel[tid];
      if (se >= 0 && se < kExperts) sorted_entry[atomicAdd(&s_goff[se], 1)] = tid;
    }
    int tot_g = 0;
    #pragma unroll
    for (int w = 0; w < kScanWarps; ++w) tot_g += s_wsum[w];
    if (tot_g + tid < total_entries) sorted_entry[tot_g + tid] = -1;
    __syncthreads();
    if (tid == 0) {
      *d_coop_cnt = 0u;
      strata_pdl_launch_dependents();
    }
  }
}
#endif  // STRATA_ENABLE_V16_ABLATIONS

// V16: Phase-3 warp count for raw-BF16 router: defaults to P3_WARPS=1 for M<=8 (0 barriers vs 5),
// P3_WARPS=8 for M=9..16; explicit STRATA_ROUTER_P3_WARPS=1|8 always overrides.
static inline int strata_router_raw_p3_warps(int32_t M) {
#ifndef STRATA_HIP_AMD
  static const int env_w = []() {
    if (const char* ev = getenv("STRATA_ROUTER_P3_WARPS"); ev && ev[0]) {
      return (atoi(ev) == 1) ? 1 : 8;
    }
    return 0;
  }();
  if (env_w != 0) return env_w;
  return (M <= 8) ? 1 : 8;
#else
  (void)M;
  return 1;
#endif
}

// v14.2: Default P3_WARPS=8 (override STRATA_ROUTER_P3_WARPS=1 for A/B); optional 128-CTA kR=2 via STRATA_ROUTER_R2=1.
static inline int strata_router_p3_warps() {
#ifndef STRATA_HIP_AMD
  static const int w = []() {
    if (const char* ev = getenv("STRATA_ROUTER_P3_WARPS"); ev && ev[0]) {
      return (atoi(ev) == 1) ? 1 : 8;
    }
    return 8;
  }();
  return w;
#else
  return 1;
#endif
}

static inline bool strata_router_r2_enabled() {
#ifndef STRATA_HIP_AMD
  static const bool on = []() {
    if (const char* ev = getenv("STRATA_ROUTER_R2"); ev && ev[0]) return atoi(ev) != 0;
    return false;
  }();
  return on;
#else
  return false;
#endif
}

// v15.4: Full 16-token bank-conflict-free SMEM + 512-thread R=4 coop router for BM=9..16.
// Default ON (when opt-in SMEM >= 143360 B); override STRATA_ROUTER_FULL_X16=0|1.
static inline bool strata_router_full_x16_enabled() {
#ifndef STRATA_HIP_AMD
  static const bool on = []() {
    if (const char* ev = getenv("STRATA_ROUTER_FULL_X16"); ev && ev[0]) return atoi(ev) != 0;
    return true;
  }();
  return on;
#else
  return false;
#endif
}

// V15.5: NTHR=512, FULL_X16=false, KR=4 2-chunk bank-conflict-free coop router for BM=9..16 (fits 99 KiB SMEM GPUs).
// Default ON (1); override STRATA_ROUTER_N512=0|1.
static inline bool strata_router_n512_enabled() {
#ifndef STRATA_HIP_AMD
  static const bool on = []() {
    if (const char* ev = getenv("STRATA_ROUTER_N512"); ev && ev[0]) return atoi(ev) != 0;
    return true;
  }();
  return on;
#else
  return false;
#endif
}

// V15.5: Use L1-cached 4K-bucket eval1_exp_bl_l1_nofb in router Phase 2 (skips SMEM spline load + barrier).
// Default OFF (0) for safe A/B; override STRATA_ROUTER_EXP_L1=0|1.
static inline bool strata_router_exp_l1_enabled() {
#ifndef STRATA_HIP_AMD
  static const bool on = []() {
    if (const char* ev = getenv("STRATA_ROUTER_EXP_L1"); ev && ev[0]) return atoi(ev) != 0;
    return false;
  }();
  return on;
#else
  return false;
#endif
}

// V15.5: 32-CTA KR=8, NTHR=512 coop router for BM=2..16 (kWPerRow=2, exact baseline reduction tree).
// Default OFF (0) for safe A/B; override STRATA_ROUTER_R8=0|1.
static inline bool strata_router_r8_enabled() {
#ifndef STRATA_HIP_AMD
  static const bool on = []() {
    if (const char* ev = getenv("STRATA_ROUTER_R8"); ev && ev[0]) return atoi(ev) != 0;
    return false;
  }();
  return on;
#else
  return false;
#endif
}

static inline bool& strata_router_p5_coop_r4_smem_ready_flag() {
  static bool ready = false;
  return ready;
}

static inline bool& strata_router_p5_coop_r4_p3w1_smem_ready_flag() {
  static bool ready = false;
  return ready;
}

static inline bool& strata_router_p5_coop_r2_smem_ready_flag() {
  static bool ready = false;
  return ready;
}

static inline bool& strata_router_p5_coop_r4_x16_smem_ready_flag() {
  static bool ready = false;
  return ready;
}

static inline bool& strata_router_p5_coop_r4_n512_smem_ready_flag() {
  static bool ready = false;
  return ready;
}

static inline bool& strata_router_p5_coop_r8_smem_ready_flag() {
  static bool ready = false;
  return ready;
}

static inline void strata_router_p5_coop_r4_init_smem() {
#ifndef STRATA_HIP_AMD
  bool ok_r4_w8 = true;
  bool ok_r4_w1 = true;
  bool ok_r2_w8 = true;
  bool ok_x16   = true;
  bool ok_n512  = true;
  bool ok_r8    = true;
  const int32_t optin_smem = strata_cuda_max_optin_smem();
  auto cfg_variant_co = [&](auto fn, int bm, int smem_b, int carveout, const char* tag, bool& ok_flag) {
    cudaError_t e1 = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_b);
    if (e1 != cudaSuccess) {
      fprintf(stderr, "[STRATA-RT-%s] cudaFuncSetAttribute MaxDynSmem BM=%d (%d B) failed: %s\n",
              tag, bm, smem_b, cudaGetErrorString(e1));
      ok_flag = false;
    }
    (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, carveout);
  };
  auto cfg_variant = [&](auto fn, int bm, int smem_b, const char* tag, bool& ok_flag) {
    cfg_variant_co(fn, bm, smem_b,
                   (bm <= 8) ? 100 : static_cast<int>(cudaSharedmemCarveoutDefault),
                   tag, ok_flag);
  };
  auto cfg_one = [&](auto bm_tag) {
    constexpr int BM = decltype(bm_tag)::value;
    constexpr int XCHUNK = (BM <= 8) ? BM : 8;
    const int smem_b = XCHUNK * 520 * static_cast<int>(sizeof(float4));
    if (optin_smem >= smem_b + 8192) {
      cfg_variant(k_moe_router_p5_coop_r4_d64<BM, 8, 4>, BM, smem_b, "R4W8", ok_r4_w8);
      cfg_variant(k_moe_router_p5_coop_r4_d64<BM, 1, 4>, BM, smem_b, "R4W1", ok_r4_w1);
      cfg_variant(k_moe_router_p5_coop_r4_d64<BM, 8, 2>, BM, smem_b, "R2W8", ok_r2_w8);
      cfg_variant(k_moe_router_p5_coop_r4_d64<BM, 8, 8, false, 512>, BM, smem_b, "R8W8", ok_r8);
      if constexpr (BM >= 9) {
        cfg_variant(k_moe_router_p5_coop_r4_d64<BM, 8, 4, false, 512>, BM, smem_b, "N512", ok_n512);
      }
    } else {
      ok_r4_w8 = false;
      ok_r4_w1 = false;
      ok_r2_w8 = false;
      ok_r8 = false;
      if constexpr (BM >= 9) ok_n512 = false;
    }
    if constexpr (BM >= 9) {
      const int smem_x16 = BM * 520 * static_cast<int>(sizeof(float4));
      if (optin_smem >= 143360 && optin_smem >= smem_x16 + 8192) {
        cfg_variant_co(k_moe_router_p5_coop_r4_d64<BM, 8, 4, true, 512>, BM, smem_x16, 100, "X16", ok_x16);
      } else {
        ok_x16 = false;
      }
    }
  };
  cfg_one(std::integral_constant<int, 2>{});
  cfg_one(std::integral_constant<int, 3>{});
  cfg_one(std::integral_constant<int, 4>{});
  cfg_one(std::integral_constant<int, 5>{});
  cfg_one(std::integral_constant<int, 6>{});
  cfg_one(std::integral_constant<int, 7>{});
  cfg_one(std::integral_constant<int, 8>{});
  cfg_one(std::integral_constant<int, 9>{});
  cfg_one(std::integral_constant<int, 10>{});
  cfg_one(std::integral_constant<int, 11>{});
  cfg_one(std::integral_constant<int, 12>{});
  cfg_one(std::integral_constant<int, 13>{});
  cfg_one(std::integral_constant<int, 14>{});
  cfg_one(std::integral_constant<int, 15>{});
  cfg_one(std::integral_constant<int, 16>{});
  strata_router_p5_coop_r4_smem_ready_flag() = ok_r4_w8;
  strata_router_p5_coop_r4_p3w1_smem_ready_flag() = ok_r4_w1;
  strata_router_p5_coop_r2_smem_ready_flag() = ok_r2_w8;
  strata_router_p5_coop_r4_x16_smem_ready_flag() = ok_x16;
  strata_router_p5_coop_r4_n512_smem_ready_flag() = ok_n512;
  strata_router_p5_coop_r8_smem_ready_flag() = ok_r8;
  (void)cudaGetLastError();
#endif
}

static inline bool dispatch_moe_router_p5_gemm_softmax_topk_group_batch_cuda(
    const RawMatrixDesc& m,
    const float* x, int32_t M,
    float* logits, int32_t* sel_ids, float* sel_weights, int32_t K,
    int32_t is_neutr, FastSplineTables tbl, float* d_ex, float* d_tl,
    uint32_t* d_coop_cnt, cudaStream_t stream,
    float scale = 1.0f,
    int32_t* out_n_unique = nullptr,
    int32_t* grp_eid = nullptr,
    int32_t* grp_off = nullptr,
    int32_t* grp_cnt = nullptr,
    int32_t* sorted_entry = nullptr,
    int32_t grp_max_tile = 0,
    const int32_t* d_tok_bi = nullptr) {
  if (!strata_router_fuse_gemm_batch_enabled()) return false;
  if (m.qtype != GGML_BF16 || m.ptr == nullptr || x == nullptr ||
      logits == nullptr || sel_ids == nullptr || sel_weights == nullptr || d_coop_cnt == nullptr) {
    return false;
  }
  if (M < 2 || M > 16 || m.rows < 1 || m.rows > 512 || K < 1 || K > 16 || K > m.rows) return false;
  if (m.cols < 512 || (m.cols & 511) != 0) return false;
  if ((reinterpret_cast<uintptr_t>(m.ptr) & 15u) != 0u ||
      (reinterpret_cast<uintptr_t>(x) & 15u) != 0u) {
    return false;
  }
  const bool is_p5 = (m.p5_bf16_active != 0u);
  if (!is_p5 && (m.row_bytes != m.cols * 2 || (m.row_bytes & 15) != 0)) return false;
  const bool do_grp = (out_n_unique != nullptr);
  if (do_grp) {
    const int max_ent = (M <= 8) ? 64 : 256;
    if (grp_eid == nullptr || grp_off == nullptr || grp_cnt == nullptr || sorted_entry == nullptr ||
        M * K > max_ent || (grp_max_tile != 0 && grp_max_tile < M)) {
      return false;
    }
  }
#ifndef STRATA_HIP_AMD
  const int32_t max_coop_m = strata_router_p5_coop_r4_m16_enabled() ? 16 : 8;
#ifdef STRATA_ENABLE_V16_ABLATIONS
  // V16 Fast path: zero-dynamic-SMEM 128x256 raw-BF16 coop router (1.00-wave on 5090, 2 rows/CTA, 4 warps/row
  // 0-ULP exact with p5_coop_r4_d64, direct FP32 x __ldg, eval4_exp_flat_l1_nofb, vectorized p4_ld_cg_f4,
  // 32-bit REDUX Top-8, P3_WARPS=1 default for M<=8).
  if (!is_p5 && strata_router_raw_bf16_enabled() &&
      m.rows == 256 && m.cols == 2048 && m.row_bytes == 4096 &&
      (reinterpret_cast<uintptr_t>(logits) & 15u) == 0u &&
      M >= 2 && M <= max_coop_m && K <= 8) {
    const int p3w = strata_router_raw_p3_warps(M);
    auto launch_raw = [&](auto bm_tag) {
      constexpr int BM = decltype(bm_tag)::value;
      if (p3w == 1) {
        strata_launch_pdl_if(strata_pdl_rt_enabled(),
            k_moe_router_raw_bf16_coop<BM, 1>, dim3(128), dim3(256), 0, stream,
            m.ptr, x, logits, sel_ids, sel_weights, K,
            is_neutr, tbl, d_ex, d_tl, d_coop_cnt, scale,
            do_grp ? out_n_unique : nullptr,
            do_grp ? grp_eid : nullptr,
            do_grp ? grp_off : nullptr,
            do_grp ? grp_cnt : nullptr,
            do_grp ? sorted_entry : nullptr,
            grp_max_tile, d_tok_bi);
      } else {
        strata_launch_pdl_if(strata_pdl_rt_enabled(),
            k_moe_router_raw_bf16_coop<BM, 8>, dim3(128), dim3(256), 0, stream,
            m.ptr, x, logits, sel_ids, sel_weights, K,
            is_neutr, tbl, d_ex, d_tl, d_coop_cnt, scale,
            do_grp ? out_n_unique : nullptr,
            do_grp ? grp_eid : nullptr,
            do_grp ? grp_off : nullptr,
            do_grp ? grp_cnt : nullptr,
            do_grp ? sorted_entry : nullptr,
            grp_max_tile, d_tok_bi);
      }
    };
    switch (M) {
      case 2:  launch_raw(std::integral_constant<int, 2>{});  return true;
      case 3:  launch_raw(std::integral_constant<int, 3>{});  return true;
      case 4:  launch_raw(std::integral_constant<int, 4>{});  return true;
      case 5:  launch_raw(std::integral_constant<int, 5>{});  return true;
      case 6:  launch_raw(std::integral_constant<int, 6>{});  return true;
      case 7:  launch_raw(std::integral_constant<int, 7>{});  return true;
      case 8:  launch_raw(std::integral_constant<int, 8>{});  return true;
      case 9:  launch_raw(std::integral_constant<int, 9>{});  return true;
      case 10: launch_raw(std::integral_constant<int, 10>{}); return true;
      case 11: launch_raw(std::integral_constant<int, 11>{}); return true;
      case 12: launch_raw(std::integral_constant<int, 12>{}); return true;
      case 13: launch_raw(std::integral_constant<int, 13>{}); return true;
      case 14: launch_raw(std::integral_constant<int, 14>{}); return true;
      case 15: launch_raw(std::integral_constant<int, 15>{}); return true;
      case 16: launch_raw(std::integral_constant<int, 16>{}); return true;
      default: break;
    }
  }
#endif
  // P5 Fast path (STRATA_ROUTER_RAW_BF16=0 fallback): coop d64 kernel (default P3_WARPS=8, kR=4/64 CTAs; v15.5 bank-conflict-free stride 520 + 2-chunk N512
  // for BM=9..16; opt-in STRATA_ROUTER_R8=1 (32 CTAs, b=512) & STRATA_ROUTER_EXP_L1=1; v15.4 FULL_X16 on >=140 KiB GPUs).
  const bool use_r8 = strata_router_r8_enabled() && strata_router_p5_coop_r8_smem_ready_flag();
  const bool use_r2 = !use_r8 && strata_router_r2_enabled() && strata_router_p5_coop_r2_smem_ready_flag();
  const bool use_p3w1 = !use_r8 && !use_r2 && (strata_router_p3_warps() == 1) &&
                        strata_router_p5_coop_r4_p3w1_smem_ready_flag();
  const bool use_x16 = !use_r8 && !use_r2 && !use_p3w1 && M >= 9 &&
                       strata_router_full_x16_enabled() &&
                       strata_router_p5_coop_r4_x16_smem_ready_flag() &&
                       strata_cuda_max_optin_smem() >= 143360;
  const bool use_n512 = !use_r8 && !use_r2 && !use_p3w1 && !use_x16 && M >= 9 &&
                        strata_router_n512_enabled() &&
                        strata_router_p5_coop_r4_n512_smem_ready_flag();
  const uint8_t exp_l1_u8 = strata_router_exp_l1_enabled() ? 1u : 0u;
  if (is_p5 && do_grp && m.rows == 256 && m.cols == 2048 && M >= 2 && M <= max_coop_m && K <= 8 &&
      (use_r8 || use_r2 || use_p3w1 || use_x16 || use_n512 || strata_router_p5_coop_r4_smem_ready_flag())) {
    auto launch_r4 = [&](auto bm_tag) {
      constexpr int BM = decltype(bm_tag)::value;
      constexpr int XCHUNK = (BM <= 8) ? BM : 8;
      const size_t smem_b = static_cast<size_t>(XCHUNK) * 520u * sizeof(float4);
      if (use_r8) {
        strata_launch_pdl_if(strata_pdl_rt_enabled(),
            k_moe_router_p5_coop_r4_d64<BM, 8, 8, false, 512>, dim3(32), dim3(512), smem_b, stream,
            m.ptr, x, logits, sel_ids, sel_weights, K,
            is_neutr, tbl, d_ex, d_tl, d_coop_cnt,
            m.p5_bf16_per_row, m.p5_bf16_base_exp, scale,
            out_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry, grp_max_tile, d_tok_bi, exp_l1_u8);
        return;
      }
      if constexpr (BM >= 9) {
        if (use_x16) {
          const size_t smem_x16 = static_cast<size_t>(BM) * 520u * sizeof(float4);
          strata_launch_pdl_if(strata_pdl_rt_enabled(),
              k_moe_router_p5_coop_r4_d64<BM, 8, 4, true, 512>, dim3(64), dim3(512), smem_x16, stream,
              m.ptr, x, logits, sel_ids, sel_weights, K,
              is_neutr, tbl, d_ex, d_tl, d_coop_cnt,
              m.p5_bf16_per_row, m.p5_bf16_base_exp, scale,
              out_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry, grp_max_tile, d_tok_bi, exp_l1_u8);
          return;
        }
        if (use_n512) {
          strata_launch_pdl_if(strata_pdl_rt_enabled(),
              k_moe_router_p5_coop_r4_d64<BM, 8, 4, false, 512>, dim3(64), dim3(512), smem_b, stream,
              m.ptr, x, logits, sel_ids, sel_weights, K,
              is_neutr, tbl, d_ex, d_tl, d_coop_cnt,
              m.p5_bf16_per_row, m.p5_bf16_base_exp, scale,
              out_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry, grp_max_tile, d_tok_bi, exp_l1_u8);
          return;
        }
      }
      if (use_r2) {
        strata_launch_pdl_if(strata_pdl_rt_enabled(),
            k_moe_router_p5_coop_r4_d64<BM, 8, 2>, dim3(128), dim3(256), smem_b, stream,
            m.ptr, x, logits, sel_ids, sel_weights, K,
            is_neutr, tbl, d_ex, d_tl, d_coop_cnt,
            m.p5_bf16_per_row, m.p5_bf16_base_exp, scale,
            out_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry, grp_max_tile, d_tok_bi, exp_l1_u8);
      } else if (use_p3w1) {
        strata_launch_pdl_if(strata_pdl_rt_enabled(),
            k_moe_router_p5_coop_r4_d64<BM, 1, 4>, dim3(64), dim3(256), smem_b, stream,
            m.ptr, x, logits, sel_ids, sel_weights, K,
            is_neutr, tbl, d_ex, d_tl, d_coop_cnt,
            m.p5_bf16_per_row, m.p5_bf16_base_exp, scale,
            out_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry, grp_max_tile, d_tok_bi, exp_l1_u8);
      } else {
        strata_launch_pdl_if(strata_pdl_rt_enabled(),
            k_moe_router_p5_coop_r4_d64<BM, 8, 4>, dim3(64), dim3(256), smem_b, stream,
            m.ptr, x, logits, sel_ids, sel_weights, K,
            is_neutr, tbl, d_ex, d_tl, d_coop_cnt,
            m.p5_bf16_per_row, m.p5_bf16_base_exp, scale,
            out_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry, grp_max_tile, d_tok_bi, exp_l1_u8);
      }
    };
    switch (M) {
      case 2:  launch_r4(std::integral_constant<int, 2>{});  return true;
      case 3:  launch_r4(std::integral_constant<int, 3>{});  return true;
      case 4:  launch_r4(std::integral_constant<int, 4>{});  return true;
      case 5:  launch_r4(std::integral_constant<int, 5>{});  return true;
      case 6:  launch_r4(std::integral_constant<int, 6>{});  return true;
      case 7:  launch_r4(std::integral_constant<int, 7>{});  return true;
      case 8:  launch_r4(std::integral_constant<int, 8>{});  return true;
      case 9:  launch_r4(std::integral_constant<int, 9>{});  return true;
      case 10: launch_r4(std::integral_constant<int, 10>{}); return true;
      case 11: launch_r4(std::integral_constant<int, 11>{}); return true;
      case 12: launch_r4(std::integral_constant<int, 12>{}); return true;
      case 13: launch_r4(std::integral_constant<int, 13>{}); return true;
      case 14: launch_r4(std::integral_constant<int, 14>{}); return true;
      case 15: launch_r4(std::integral_constant<int, 15>{}); return true;
      case 16: launch_r4(std::integral_constant<int, 16>{}); return true;
      default: break;
    }
  }
#endif
  // Legacy fallback does not support d_tok_bi != nullptr.
  if (d_tok_bi != nullptr) return false;
  // Only fall through to legacy k_moe_router_p5_gemm_softmax_topk_group_batch when explicitly requested via env.
  if (!strata_router_fuse_gemm_batch_explicit_enabled()) return false;
  auto launch_bm = [&](auto bm_tag) {
    constexpr int BM = decltype(bm_tag)::value;
    auto launch_me = [&](auto me_tag, auto p5_tag) {
      constexpr int MAX_E = decltype(me_tag)::value;
      constexpr bool P5 = decltype(p5_tag)::value;
      k_moe_router_p5_gemm_softmax_topk_group_batch<BM, P5, MAX_E, 256><<<m.rows, 256, 0, stream>>>(
          m.ptr, m.rows, m.cols, m.row_bytes, x, M, logits, sel_ids, sel_weights, K,
          is_neutr, tbl, d_ex, d_tl, d_coop_cnt,
          P5 ? m.p5_bf16_per_row : uint8_t(0u),
          P5 ? m.p5_bf16_base_exp : uint8_t(0u),
          scale,
          do_grp ? out_n_unique : nullptr,
          do_grp ? grp_eid : nullptr,
          do_grp ? grp_off : nullptr,
          do_grp ? grp_cnt : nullptr,
          do_grp ? sorted_entry : nullptr,
          grp_max_tile);
    };
    if (m.rows <= 256) {
      if (is_p5) launch_me(std::integral_constant<int, 256>{}, std::integral_constant<bool, true>{});
      else       launch_me(std::integral_constant<int, 256>{}, std::integral_constant<bool, false>{});
    } else {
      if (is_p5) launch_me(std::integral_constant<int, 512>{}, std::integral_constant<bool, true>{});
      else       launch_me(std::integral_constant<int, 512>{}, std::integral_constant<bool, false>{});
    }
  };
  switch (M) {
    case 2:  launch_bm(std::integral_constant<int, 2>{}); break;
    case 3:  launch_bm(std::integral_constant<int, 3>{}); break;
    case 4:  launch_bm(std::integral_constant<int, 4>{}); break;
    case 5:  launch_bm(std::integral_constant<int, 5>{}); break;
    case 6:  launch_bm(std::integral_constant<int, 6>{}); break;
    case 7:  launch_bm(std::integral_constant<int, 7>{}); break;
    case 8:  launch_bm(std::integral_constant<int, 8>{}); break;
    default: launch_bm(std::integral_constant<int, 16>{}); break;
  }
  return true;
}

// [P4c] Widened M=1 HC Combine + RMSNorm: grid = dim3(hc, S_SPLIT), block = 32 (64 CTAs on hc=4 vs 4!).
// Zero SMEM, zero spin-waits, deterministic ascending sum over S_SPLIT partial sq values (0.000000 KL).
template <int S_SPLIT = 16>
__global__ __launch_bounds__(32)
void k_hc_combine_rmsnorm_f4_wide(
    float* __restrict__ res_hc,
    const float* __restrict__ block_out,
    const float* __restrict__ inject,
    const float* __restrict__ next_gamma,
    float* __restrict__ y_xn,
    __nv_bfloat16* __restrict__ y_bf16,
    int32_t hidden, int32_t hc, float eps,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    uint32_t* __restrict__ d_coop_cnt,
    float* __restrict__ d_sq_part,
    bool y_fp16_only = false,
    __nv_bfloat16* __restrict__ res_hc_bf16 = nullptr,
    const __half* __restrict__ block_out_h = nullptr,
    bool y_fp8_only = false) {
  const int s = static_cast<int>(blockIdx.x);
  const int p = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x);
  const int h4 = hidden >> 2;
  const int chunk4 = (h4 + S_SPLIT - 1) / S_SPLIT;
  const int i4_beg = p * chunk4;
  const int i4_end = min(h4, i4_beg + chunk4);

  float ws = 0.0f;
  if (lane == 0) {
    float ex_i = 0.0f, tl_i = 0.0f;
    ws = 2.0f * eval_sigmoid(is_neutr, tbl, __ldg(inject + s), &ex_i, &tl_i);
    if (is_neutr && p == 0) {
      if (ex_i != 0.0f) atomicAdd(d_ex + CH_HC_SIG_INJECT, ex_i);
      if (tl_i != 0.0f) atomicAdd(d_tl + CH_HC_SIG_INJECT, tl_i);
    }
  }
  ws = __shfl_sync(0xFFFFFFFFu, ws, 0);

  const size_t row4 = static_cast<size_t>(s) * h4;
  float4* rh4 = res_hc ? (reinterpret_cast<float4*>(res_hc) + row4) : nullptr;
  uint2* rh_bf4 = res_hc_bf16 ? (reinterpret_cast<uint2*>(res_hc_bf16) + row4) : nullptr;
  const float4* bo4 = reinterpret_cast<const float4*>(block_out);
  const uint2* bo_h4 = block_out_h ? reinterpret_cast<const uint2*>(block_out_h) : nullptr;
  const float4* gg4 = reinterpret_cast<const float4*>(next_gamma) + row4;
  float4* yg4 = reinterpret_cast<float4*>(y_xn) + row4;
  uint2* yh4 = reinterpret_cast<uint2*>(y_xn) + row4;
  uint32_t* yf8_4 = reinterpret_cast<uint32_t*>(y_xn) + row4;
  uint2* yb4 = y_bf16 ? (reinterpret_cast<uint2*>(y_bf16) + row4) : nullptr;

  float sq = 0.0f;
  for (int i4 = i4_beg + lane; i4 < i4_end; i4 += 32) {
    float4 b;
    if (bo_h4) {
      const uint2 bu = __ldg(bo_h4 + i4);
      const float2 b01 = __half22float2(*reinterpret_cast<const __half2*>(&bu.x));
      const float2 b23 = __half22float2(*reinterpret_cast<const __half2*>(&bu.y));
      b = make_float4(b01.x, b01.y, b23.x, b23.y);
    } else {
      b = __ldg(bo4 + i4);
    }
    float4 r;
    if (rh_bf4) {
      const uint2 ru = rh_bf4[i4];
      const float2 r01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.x));
      const float2 r23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.y));
      r = make_float4(r01.x, r01.y, r23.x, r23.y);
    } else {
      r = rh4[i4];
    }
    float4 v;
    v.x = fmaf(b.x, ws, r.x);
    v.y = fmaf(b.y, ws, r.y);
    v.z = fmaf(b.z, ws, r.z);
    v.w = fmaf(b.w, ws, r.w);
    if (rh_bf4) {
      const __nv_bfloat162 b01 = __floats2bfloat162_rn(v.x, v.y);
      const __nv_bfloat162 b23 = __floats2bfloat162_rn(v.z, v.w);
      rh_bf4[i4] = make_uint2(*reinterpret_cast<const uint32_t*>(&b01), *reinterpret_cast<const uint32_t*>(&b23));
    } else {
      rh4[i4] = v;
    }
    sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
  }
  sq = warp_reduce_sum(sq);
  if (lane == 0) {
    d_sq_part[s * S_SPLIT + p] = sq;
  }
  __syncwarp();

  int is_last = 0;
  if (lane == 0) {
    is_last = (p4_atomic_add_acq_rel_u32(d_coop_cnt + s) == static_cast<uint32_t>(S_SPLIT - 1)) ? 1 : 0;
    if (is_last) atomicExch(d_coop_cnt + s, 0u);
  }
  is_last = __shfl_sync(0xFFFFFFFFu, is_last, 0);
  if (!is_last) return;

  float ir = 0.0f;
  if (lane == 0) {
    float tot_sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < S_SPLIT; ++k) {
      tot_sq += p4_ld_cg_f32(d_sq_part + s * S_SPLIT + k);
    }
    const float mean_sq = tot_sq / static_cast<float>(hidden) + eps;
    float ex_r = 0.0f, tl_r = 0.0f;
    ir = eval_rsqrt(is_neutr, tbl, mean_sq, &ex_r, &tl_r);
    if (is_neutr) {
      if (ex_r != 0.0f) atomicAdd(d_ex + CH_RMS_HC, ex_r);
      if (tl_r != 0.0f) atomicAdd(d_tl + CH_RMS_HC, tl_r);
    }
  }
  ir = __shfl_sync(0xFFFFFFFFu, ir, 0);

  for (int i4 = lane; i4 < h4; i4 += 32) {
    float4 v;
    if (rh_bf4) {
      const uint2 ru = p4_ld_cg_u2(rh_bf4 + i4);
      const float2 r01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.x));
      const float2 r23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.y));
      v = make_float4(r01.x, r01.y, r23.x, r23.y);
    } else {
      v = p4_ld_cg_f4(rh4 + i4);
    }
    const float4 g = __ldg(gg4 + i4);
    float4 o;
    o.x = v.x * ir * g.x;
    o.y = v.y * ir * g.y;
    o.z = v.z * ir * g.z;
    o.w = v.w * ir * g.w;
    if (y_fp8_only) {
      const uint32_t p01 = static_cast<uint32_t>(ggml_f32x2_to_e4m3x2(o.x * kHcXnFp8InvScale, o.y * kHcXnFp8InvScale));
      const uint32_t p23 = static_cast<uint32_t>(ggml_f32x2_to_e4m3x2(o.z * kHcXnFp8InvScale, o.w * kHcXnFp8InvScale));
      yf8_4[i4] = p01 | (p23 << 16);
    } else if (y_fp16_only) {
      const __half2 h01 = __floats2half2_rn(fminf(fmaxf(o.x, -65000.0f), 65000.0f), fminf(fmaxf(o.y, -65000.0f), 65000.0f));
      const __half2 h23 = __floats2half2_rn(fminf(fmaxf(o.z, -65000.0f), 65000.0f), fminf(fmaxf(o.w, -65000.0f), 65000.0f));
      yh4[i4] = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
    } else {
      yg4[i4] = o;
      if (yb4) {
        const __nv_bfloat162 b01 = __floats2bfloat162_rn(o.x, o.y);
        const __nv_bfloat162 b23 = __floats2bfloat162_rn(o.z, o.w);
        yb4[i4] = make_uint2(*reinterpret_cast<const uint32_t*>(&b01), *reinterpret_cast<const uint32_t*>(&b23));
      }
    }
  }
}

// [P4c] Widened M=1 MoE + Shexp + HC Combine + Next-Layer RMSNorm: grid = dim3(hc, S_SPLIT), block = 32.
// Spreads 64 KB routed-expert reduction across 64 CTAs (vs 4 CTAs!) with zero spin-waits and 0.000000 KL.
template <int S_SPLIT = 16>
__global__ __launch_bounds__(32)
void k_moe_shexp_hc_combine_rmsnorm_f4_wide(
    const float* __restrict__ moe_down_tmp,
    const float* __restrict__ sel_weights,
    const float* __restrict__ shexp_out,
    const float* __restrict__ shexp_gate_s,
    const float* __restrict__ inject,
    float* __restrict__ res_hc,
    const float* __restrict__ next_gamma,
    float* __restrict__ y_xn,
    __nv_bfloat16* __restrict__ y_bf16,
    int32_t n_exp_used, int32_t hidden, int32_t hc, float eps,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    uint32_t* __restrict__ d_coop_cnt,
    float* __restrict__ d_sq_part,
    bool y_fp16_only = false,
    __nv_bfloat16* __restrict__ res_hc_bf16 = nullptr,
    const __nv_bfloat16* __restrict__ moe_down_bf16 = nullptr,
    const __half* __restrict__ shexp_out_h = nullptr,
    bool y_fp8_only = false,
    bool moe_down_is_f16 = false) {
  const int s = static_cast<int>(blockIdx.x);
  const int p = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x);
  const int h4 = hidden >> 2;
  const int chunk4 = (h4 + S_SPLIT - 1) / S_SPLIT;
  const int i4_beg = p * chunk4;
  const int i4_end = min(h4, i4_beg + chunk4);

  __shared__ float s_wrow[16];
  if (lane < n_exp_used) s_wrow[lane] = sel_weights ? __ldg(sel_weights + lane) : 1.0f;
  float ws = 0.0f, sg = 0.0f;
  if (lane == 0) {
    float ex_i = 0.0f, tl_i = 0.0f;
    ws = 2.0f * eval_sigmoid(is_neutr, tbl, __ldg(inject + s), &ex_i, &tl_i);
    if (is_neutr && p == 0) {
      if (ex_i != 0.0f) atomicAdd(d_ex + CH_HC_SIG_INJECT, ex_i);
      if (tl_i != 0.0f) atomicAdd(d_tl + CH_HC_SIG_INJECT, tl_i);
    }
    sg = __ldg(shexp_gate_s);
  }
  ws = __shfl_sync(0xFFFFFFFFu, ws, 0);
  sg = __shfl_sync(0xFFFFFFFFu, sg, 0);
  __syncwarp();

  const float4* d_base4 = moe_down_tmp ? reinterpret_cast<const float4*>(moe_down_tmp) : nullptr;
  const uint2* d_bf4 = moe_down_bf16 ? reinterpret_cast<const uint2*>(moe_down_bf16) : nullptr;
  const float4* so4 = shexp_out ? reinterpret_cast<const float4*>(shexp_out) : nullptr;
  const uint2* so_h4 = shexp_out_h ? reinterpret_cast<const uint2*>(shexp_out_h) : nullptr;
  const size_t row4 = static_cast<size_t>(s) * h4;
  float4* rh4 = res_hc ? (reinterpret_cast<float4*>(res_hc) + row4) : nullptr;
  uint2* rh_bf4 = res_hc_bf16 ? (reinterpret_cast<uint2*>(res_hc_bf16) + row4) : nullptr;
  const float4* gg4 = reinterpret_cast<const float4*>(next_gamma + static_cast<size_t>(s) * hidden);
  float4* yg4 = reinterpret_cast<float4*>(y_xn) + row4;
  uint2* yh4 = reinterpret_cast<uint2*>(y_xn) + row4;
  uint32_t* yf8_4 = reinterpret_cast<uint32_t*>(y_xn) + row4;
  uint2* yb4 = y_bf16 ? (reinterpret_cast<uint2*>(y_bf16) + row4) : nullptr;

  float sq = 0.0f;
  for (int i4 = i4_beg + lane; i4 < i4_end; i4 += 32) {
    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
    if (d_bf4) {
      const uint2 du = __ldg(d_bf4 + i4);
      const float2 d01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&du.x));
      const float2 d23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&du.y));
      t0 = d01.x; t1 = d01.y; t2 = d23.x; t3 = d23.y;
    } else if (moe_down_is_f16) {
      const uint2* d_h4 = reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(moe_down_tmp));
      for (int k = 0; k < n_exp_used; ++k) {
        const float wk = s_wrow[k];
        if (wk != 0.0f) {
          const uint2 du = __ldg(d_h4 + static_cast<size_t>(k) * h4 + i4);
          const float2 d01 = __half22float2(*reinterpret_cast<const __half2*>(&du.x));
          const float2 d23 = __half22float2(*reinterpret_cast<const __half2*>(&du.y));
          t0 = fmaf(wk, d01.x, t0);
          t1 = fmaf(wk, d01.y, t1);
          t2 = fmaf(wk, d23.x, t2);
          t3 = fmaf(wk, d23.y, t3);
        }
      }
    } else {
      for (int k = 0; k < n_exp_used; ++k) {
        const float wk = s_wrow[k];
        if (wk != 0.0f) {
          const float4 dv = __ldg(d_base4 + static_cast<size_t>(k) * h4 + i4);
          t0 = fmaf(wk, dv.x, t0);
          t1 = fmaf(wk, dv.y, t1);
          t2 = fmaf(wk, dv.z, t2);
          t3 = fmaf(wk, dv.w, t3);
        }
      }
    }
    float4 sv;
    if (so_h4) {
      const uint2 su = __ldg(so_h4 + i4);
      const float2 s01 = __half22float2(*reinterpret_cast<const __half2*>(&su.x));
      const float2 s23 = __half22float2(*reinterpret_cast<const __half2*>(&su.y));
      sv = make_float4(s01.x, s01.y, s23.x, s23.y);
    } else {
      sv = __ldg(so4 + i4);
    }
    t0 = fmaf(sv.x, sg, t0);
    t1 = fmaf(sv.y, sg, t1);
    t2 = fmaf(sv.z, sg, t2);
    t3 = fmaf(sv.w, sg, t3);
    float4 v;
    if (rh_bf4) {
      const uint2 ru = rh_bf4[i4];
      const float2 r01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.x));
      const float2 r23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.y));
      v = make_float4(r01.x, r01.y, r23.x, r23.y);
    } else {
      v = rh4[i4];
    }
    v.x = fmaf(t0, ws, v.x);
    v.y = fmaf(t1, ws, v.y);
    v.z = fmaf(t2, ws, v.z);
    v.w = fmaf(t3, ws, v.w);
    if (rh_bf4) {
      const __nv_bfloat162 b01 = __floats2bfloat162_rn(v.x, v.y);
      const __nv_bfloat162 b23 = __floats2bfloat162_rn(v.z, v.w);
      rh_bf4[i4] = make_uint2(*reinterpret_cast<const uint32_t*>(&b01), *reinterpret_cast<const uint32_t*>(&b23));
    } else {
      rh4[i4] = v;
    }
    sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
  }
  sq = warp_reduce_sum(sq);
  if (lane == 0) {
    d_sq_part[s * S_SPLIT + p] = sq;
  }
  __syncwarp();

  int is_last = 0;
  if (lane == 0) {
    is_last = (p4_atomic_add_acq_rel_u32(d_coop_cnt + s) == static_cast<uint32_t>(S_SPLIT - 1)) ? 1 : 0;
    if (is_last) atomicExch(d_coop_cnt + s, 0u);
  }
  is_last = __shfl_sync(0xFFFFFFFFu, is_last, 0);
  if (!is_last) return;

  float ir = 0.0f;
  if (lane == 0) {
    float tot_sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < S_SPLIT; ++k) {
      tot_sq += p4_ld_cg_f32(d_sq_part + s * S_SPLIT + k);
    }
    const float mean_sq = tot_sq / static_cast<float>(hidden) + eps;
    float ex_r = 0.0f, tl_r = 0.0f;
    ir = eval_rsqrt(is_neutr, tbl, mean_sq, &ex_r, &tl_r);
    if (is_neutr) {
      if (ex_r != 0.0f) atomicAdd(d_ex + CH_RMS_HC, ex_r);
      if (tl_r != 0.0f) atomicAdd(d_tl + CH_RMS_HC, tl_r);
    }
  }
  ir = __shfl_sync(0xFFFFFFFFu, ir, 0);

  for (int i4 = lane; i4 < h4; i4 += 32) {
    float4 v;
    if (rh_bf4) {
      const uint2 ru = p4_ld_cg_u2(rh_bf4 + i4);
      const float2 r01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.x));
      const float2 r23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.y));
      v = make_float4(r01.x, r01.y, r23.x, r23.y);
    } else {
      v = p4_ld_cg_f4(rh4 + i4);
    }
    const float4 g = __ldg(gg4 + i4);
    float4 o;
    o.x = v.x * ir * g.x;
    o.y = v.y * ir * g.y;
    o.z = v.z * ir * g.z;
    o.w = v.w * ir * g.w;
    if (y_fp8_only) {
      const uint32_t p01 = static_cast<uint32_t>(ggml_f32x2_to_e4m3x2(o.x * kHcXnFp8InvScale, o.y * kHcXnFp8InvScale));
      const uint32_t p23 = static_cast<uint32_t>(ggml_f32x2_to_e4m3x2(o.z * kHcXnFp8InvScale, o.w * kHcXnFp8InvScale));
      yf8_4[i4] = p01 | (p23 << 16);
    } else if (y_fp16_only) {
      const __half2 h01 = __floats2half2_rn(fminf(fmaxf(o.x, -65000.0f), 65000.0f), fminf(fmaxf(o.y, -65000.0f), 65000.0f));
      const __half2 h23 = __floats2half2_rn(fminf(fmaxf(o.z, -65000.0f), 65000.0f), fminf(fmaxf(o.w, -65000.0f), 65000.0f));
      yh4[i4] = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
    } else {
      yg4[i4] = o;
      if (yb4) {
        const __nv_bfloat162 b01 = __floats2bfloat162_rn(o.x, o.y);
        const __nv_bfloat162 b23 = __floats2bfloat162_rn(o.z, o.w);
        yb4[i4] = make_uint2(*reinterpret_cast<const uint32_t*>(&b01), *reinterpret_cast<const uint32_t*>(&b23));
      }
    }
  }
}

// =============================================================================
// [V17.3] 2-Stage PDL L2-Resident Raw-BF16 MoE Router (E=256, H=2048, K=8, M=1..16)
// - Stage 1 (`k_v17_moe_router_bf16_sk8`): Grid dim3(32, 8) = 256 CTAs, Block dim3(256) (8 warps),
//   R_CTA=8 expert rows/CTA, SK=8 (256 cols/CTA = 1 full 32-lane warp/expert). Loads 16 B raw BF16
//   weights via normal `__ldg(uint4)` (NO L2::evict_first!) BEFORE `strata_pdl_wait()` so 40 MiB
//   router weights stay hot in RTX 5090 96 MiB L2. Zero-bank-conflict `s_x[BM][72]` float4 padding
//   (`p4 = c4 + (c4 >> 3)`), weight unpack overlapped with s_x load, hoisted `strata_pdl_launch_dependents()`
//   (0 trailing barrier), 0-ULP bit-exact `xor 8,4,2,1` then `xor 16` reduction (2x smaller `y_sk`:
//   64 KiB @ M=8, 128 KiB @ M=16, 2x fewer L2 writes & Stage-2 reads!).
// - Stage 2 (`k_v17_moe_router_s2_reduce_softmax_topk_group`, default for M = 1..16): Grid dim3(M),
//   Block dim3(256), 8-way exact binary tree sum, pre-PDL `s_gcnt` zeroing, only 3 `__syncthreads()`
//   (eliminated `s_inv_den` barrier + both post-Level-1 barriers via Warps 1..7 early exit and
//   Warp-0 lane-0 single-thread `sel_ids` store + `acq_rel` atomic!), 2-cycle `__ballot_sync` + `__ffs`
//   tie-break replacing all 16 `redux.sync.min.u32`, pipelined `p4_ld_cg_i32` L2 reload in Phase 3.
// - Stage 2 (`k_v17_moe_router_s2_single_cta`, opt-in via `STRATA_ROUTER_V17_1CTA=1` for M <= 8):
//   Updated to SK=8 (64 loads/thread vs 128) + `__ballot_sync`/`__ffs` tie-break.
// =============================================================================
template <int BM, bool USE_PDL>
__global__ __launch_bounds__(256, 2)
void k_v17_moe_router_bf16_sk8(
    const uint8_t* __restrict__ raw_bf16_w,
    const float*   __restrict__ x_f32,
    float*         __restrict__ y_sk,
    int32_t M) {
  static_assert(BM >= 1 && BM <= 16, "k_v17_moe_router_bf16_sk8 supports BM in [1, 16]");
  const int rg        = static_cast<int>(blockIdx.x);   // 0..31 -> expert group (8 rows/CTA)
  const int sk        = static_cast<int>(blockIdx.y);   // 0..7  -> 256-col K-slice
  const int tid       = static_cast<int>(threadIdx.x);  // 0..255
  const int row_local = tid >> 5;                       // 0..7 (1 warp per expert row)
  const int lane      = tid & 31;                       // 0..31 (32 lanes x 8 BF16 = 256 cols)
  const int r_out     = (rg << 3) + row_local;          // 0..255

  // Hoist 16 B (8 BF16 weights) BEFORE strata_pdl_wait() via NORMAL __ldg(uint4) (NO L2::evict_first!)
  // so all ~40 MiB raw BF16 router weights stay warm/hot in RTX 5090's 96 MiB L2!
  const uint4* w_ptr = reinterpret_cast<const uint4*>(
      raw_bf16_w + static_cast<size_t>(r_out) * 4096u) + (sk << 5) + lane;
  const uint4 wv = __ldg(w_ptr);

  // Zero-bank-conflict padded float4 SMEM: p4(c4) = c4 + (c4 >> 3) -> 72 float4/row (9 KiB @ BM=8, 18 KiB @ BM=16).
  alignas(16) __shared__ float4 s_x[BM][72];

  if constexpr (USE_PDL) strata_pdl_wait();

  // 256 threads load s_x[0..M-1][0..63] via coalesced __ldg(float4) (64 float4/tok -> 4 toks/iter!).
  const int c4    = tid & 63;
  const int p4_wr = c4 + (c4 >> 3);
  const int m_sub = tid >> 6;
  const float4* x_slice4 = reinterpret_cast<const float4*>(x_f32 + (sk << 8));
  #pragma unroll
  for (int m_base = 0; m_base < BM; m_base += 4) {
    const int m = m_base + m_sub;
    if (m < M) {
      s_x[m][p4_wr] = __ldg(x_slice4 + static_cast<size_t>(m) * 512u + c4);
    }
  }

  // Unpack 4 x __bfloat1622float2 while s_x stores drain into SMEM ahead of barrier.
  const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
  const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
  const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
  const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));

  __syncthreads();
  // Stage 2 only pre-loads constant-memory spline regs and zeroes SMEM s_gcnt before strata_pdl_wait(),
  // so launching Stage 2 CTAs here overlaps CTA dispatch/prologue with Stage 1 FMAs & eliminates trailing barrier!
  if constexpr (USE_PDL) {
    if (tid == 0) strata_pdl_launch_dependents();
  }

  const int sx_off4 = (lane << 1) + (lane >> 2);
  #pragma unroll
  for (int m = 0; m < BM; ++m) {
    if (m < M) {
      const float4 a0 = s_x[m][sx_off4];
      const float4 a1 = s_x[m][sx_off4 + 1];
      float acc = f0.x * a0.x;
      acc = fmaf(f0.y, a0.y, acc);
      acc = fmaf(f1.x, a0.z, acc);
      acc = fmaf(f1.y, a0.w, acc);
      acc = fmaf(f2.x, a1.x, acc);
      acc = fmaf(f2.y, a1.y, acc);
      acc = fmaf(f3.x, a1.z, acc);
      acc = fmaf(f3.y, a1.w, acc);
      // 0-ULP bit-exact reduction: 16-lane half-warp butterfly FIRST (lanes 0..15 & 16..31 disjoint,
      // identical to sk16's pv[2*sk] and pv[2*sk+1]), THEN xor-16 combines pv[2*sk] + pv[2*sk+1]!
      acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 8);
      acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
      acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
      acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
      acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 16);
      if (lane == 0) {
        y_sk[(static_cast<size_t>(m) * 8u + static_cast<size_t>(sk)) * 256u + static_cast<size_t>(r_out)] = acc;
      }
    }
  }
}

// V17.3: Opt-in 1-CTA Stage-2 Router Reduce + Softmax + Top-8 + Grouping for M = 1..8 (E=256, K=8, SK=8).
// Grid dim3(1), Block dim3(256) = 8 warps (1 warp per token m = 0..M-1), 8 experts/lane (e = (k << 5) + lane),
// 0-ULP bit-exact match with `k_v17_moe_router_s2_reduce_softmax_topk_group` & `p5_coop_r4_d64`.
template <bool USE_PDL>
__global__ __launch_bounds__(256)
void k_v17_moe_router_s2_single_cta(
    const float*     __restrict__ y_sk,
    int32_t                       M,
    float                         scale,
    int32_t                       norm_topk,
    int32_t                       is_neutr,
    FastSplineTables              tbl,
    float*           __restrict__ d_ex,
    float*           __restrict__ d_tl,
    float*           __restrict__ logits,
    int32_t*         __restrict__ sel_ids,
    float*           __restrict__ sel_weights,
    int32_t*         __restrict__ out_n_unique,
    int32_t*         __restrict__ grp_eid,
    int32_t*         __restrict__ grp_off,
    int32_t*         __restrict__ grp_cnt,
    int32_t*         __restrict__ sorted_entry,
    int32_t                       grp_max_tile = 32,
    const int32_t*   __restrict__ d_tok_bi = nullptr) {
  constexpr int kExperts = 256;
  constexpr int kTotMax  = 64;

  const int tid  = static_cast<int>(threadIdx.x);  // 0..255
  const int wid  = tid >> 5;                       // 0..7 == token m
  const int lane = tid & 31;                       // 0..31

  // Pre-load static spline metadata and zero s_gcnt before strata_pdl_wait() (overlapped with Stage 1).
  const FastSmemSplineRegs exp_r = load_fast_smem_spline_regs(TBL_EXP_ATTN);

  __shared__ int32_t  s_sel_eid[8][8];
  __shared__ uint32_t s_gcnt[kExperts];
  __shared__ int32_t  s_goff[kExperts];
  __shared__ int32_t  s_b0[kTotMax];
  __shared__ int32_t  s_b1[kTotMax];
  __shared__ int32_t  s_b2[kTotMax];

  s_gcnt[tid] = 0u;
  if constexpr (USE_PDL) strata_pdl_wait();

  if (wid < M) {
    const int m = wid;
    const float* y_m = y_sk + static_cast<size_t>(m) * (8u * 256u) + lane;
    float* logits_m  = logits + static_cast<size_t>(m) * kExperts + lane;

    // Coalesced loads from y_sk[m][0..7][(k << 5) + lane] and exact deterministic 8-way binary tree sum.
    float logit_r[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float* y_k = y_m + (k << 5);
      float sv[8];
      #pragma unroll
      for (int s = 0; s < 8; ++s) {
        sv[s] = y_k[static_cast<size_t>(s) * 256u];
      }
      const float lg = (((sv[0] + sv[1]) + (sv[2] + sv[3])) + ((sv[4] + sv[5]) + (sv[6] + sv[7]))) * scale;
      logit_r[k] = lg;
      logits_m[k << 5] = lg;
    }

    const bool valid_tok = (d_tok_bi == nullptr) || (__ldg(d_tok_bi + m) >= 0);
    if (valid_tok) {
      // 0-ULP Bit-Exact Softmax: exact row_max across all 256 experts + exact s_wsum reduction tree.
      float lmax = fmaxf(fmaxf(fmaxf(logit_r[0], logit_r[1]), fmaxf(logit_r[2], logit_r[3])),
                         fmaxf(fmaxf(logit_r[4], logit_r[5]), fmaxf(logit_r[6], logit_r[7])));
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, off));
      }

      float ex = 0.0f, tl = 0.0f;
      float w_r[8];
      float p_acc[4];
      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float w = eval1_exp_flat_l1_nofb(is_neutr, logit_r[k] - lmax, exp_r, tbl, &ex, &tl);
        w_r[k] = w;
        p_acc[k] = warp_reduce_sum(w);
      }
      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float w = eval1_exp_flat_l1_nofb(is_neutr, logit_r[k + 4] - lmax, exp_r, tbl, &ex, &tl);
        w_r[k + 4] = w;
        p_acc[k] += warp_reduce_sum(w);
      }

      float inv_den = 0.0f;
      if (lane == 0) {
        // Bit-exact match: p_acc[i] == s_wsum[i] + s_wsum[i + 4], den == (p0 + p2) + (p1 + p3).
        const float den = (p_acc[0] + p_acc[2]) + (p_acc[1] + p_acc[3]);
        float ex_r = 0.0f, tl_r = 0.0f;
        inv_den = is_neutr ? eval_fast_softmax_recip(tbl, den, kExperts, &ex_r, &tl_r) : (1.0f / den);
        ex += ex_r;
        tl += tl_r;
      }
      inv_den = __shfl_sync(0xFFFFFFFFu, inv_den, 0);

      // Warp-level Top-8: redux.max + ballot/ffs tie-break (exact ascending expert-id tie-break).
      uint32_t pb[8];
      #pragma unroll
      for (int k = 0; k < 8; ++k) {
        const float prob = fmaxf(w_r[k] * inv_den, 0.0f);
        pb[k] = ((prob == 0.0f) ? 0u : __float_as_uint(prob)) + 1u;
      }

      float sum_p = 0.0f;
      float my_top_w = 0.0f;
      int32_t my_top_i = 0;
      #pragma unroll
      for (int step = 0; step < 8; ++step) {
        const uint32_t m01 = max(pb[0], pb[1]);
        const uint32_t m23 = max(pb[2], pb[3]);
        const uint32_t m45 = max(pb[4], pb[5]);
        const uint32_t m67 = max(pb[6], pb[7]);
        const uint32_t loc_max = max(max(m01, m23), max(m45, m67));
        const uint32_t g_max   = strata_warp_reduce_max_u32(loc_max);
        uint32_t win_id = 0u;
        const uint32_t bm0 = __ballot_sync(0xFFFFFFFFu, pb[0] == g_max);
        const uint32_t bm1 = __ballot_sync(0xFFFFFFFFu, pb[1] == g_max);
        const uint32_t bm2 = __ballot_sync(0xFFFFFFFFu, pb[2] == g_max);
        const uint32_t bm3 = __ballot_sync(0xFFFFFFFFu, pb[3] == g_max);
        const uint32_t bm4 = __ballot_sync(0xFFFFFFFFu, pb[4] == g_max);
        const uint32_t bm5 = __ballot_sync(0xFFFFFFFFu, pb[5] == g_max);
        const uint32_t bm6 = __ballot_sync(0xFFFFFFFFu, pb[6] == g_max);
        const uint32_t bm7 = __ballot_sync(0xFFFFFFFFu, pb[7] == g_max);
        if (bm0)      { const int wl = __ffs(bm0) - 1; win_id = static_cast<uint32_t>(wl);       if (lane == wl) pb[0] = 0u; }
        else if (bm1) { const int wl = __ffs(bm1) - 1; win_id = static_cast<uint32_t>(32 + wl);  if (lane == wl) pb[1] = 0u; }
        else if (bm2) { const int wl = __ffs(bm2) - 1; win_id = static_cast<uint32_t>(64 + wl);  if (lane == wl) pb[2] = 0u; }
        else if (bm3) { const int wl = __ffs(bm3) - 1; win_id = static_cast<uint32_t>(96 + wl);  if (lane == wl) pb[3] = 0u; }
        else if (bm4) { const int wl = __ffs(bm4) - 1; win_id = static_cast<uint32_t>(128 + wl); if (lane == wl) pb[4] = 0u; }
        else if (bm5) { const int wl = __ffs(bm5) - 1; win_id = static_cast<uint32_t>(160 + wl); if (lane == wl) pb[5] = 0u; }
        else if (bm6) { const int wl = __ffs(bm6) - 1; win_id = static_cast<uint32_t>(192 + wl); if (lane == wl) pb[6] = 0u; }
        else          { const int wl = __ffs(bm7) - 1; win_id = static_cast<uint32_t>(224 + wl); if (lane == wl) pb[7] = 0u; }
        const float bp = (g_max > 1u) ? __uint_as_float(g_max - 1u) : 0.0f;
        if (lane == step) {
          my_top_w = bp;
          my_top_i = static_cast<int32_t>(win_id);
        }
        sum_p += bp;
      }

      float inv_sum = 1.0f;
      if (norm_topk != 0) {
        if (lane == 0) {
          const float clamped_sum = fmaxf(sum_p, 6.103515625e-5f);
          if (is_neutr) {
            const float rs = eval_rsqrt(1, tbl, clamped_sum, &ex, &tl);
            inv_sum = rs * rs;
          } else {
            inv_sum = 1.0f / clamped_sum;
          }
        }
        inv_sum = __shfl_sync(0xFFFFFFFFu, inv_sum, 0);
      }
      if (lane < 8) {
        sel_ids[static_cast<size_t>(m) * 8u + lane] = my_top_i;
        sel_weights[static_cast<size_t>(m) * 8u + lane] = my_top_w * inv_sum;
        s_sel_eid[m][lane] = my_top_i;
      }
      if (is_neutr) warp_record_telemetry(ex, tl, d_ex, d_tl, CH_MOE_ROUTER);
    } else {
      if (lane < 8) {
        sel_ids[static_cast<size_t>(m) * 8u + lane] = -1;
        sel_weights[static_cast<size_t>(m) * 8u + lane] = 0.0f;
        s_sel_eid[m][lane] = -1;
      }
    }
  }

  // Single SMEM barrier: makes all s_gcnt[0..255] == 0 and s_sel_eid[0..M-1][0..7] visible (ZERO global atomics!).
  __syncthreads();

  const bool do_grp = (out_n_unique != nullptr && grp_eid != nullptr && grp_off != nullptr &&
                       grp_cnt != nullptr && sorted_entry != nullptr);
  if (!do_grp) {
    if constexpr (USE_PDL) {
      if (tid == 0) strata_pdl_launch_dependents();
    }
    return;
  }

  // Warp 0 ONLY: exact Phase-3 LPT grouping directly from SMEM s_sel_eid[0..M-1][0..7].
  if (wid == 0) {
    const int total_entries = M * 8;
    for (int base = 0; base < total_entries; base += 32) {
      const int i = base + lane;
      if (i < total_entries) {
        const int32_t e = s_sel_eid[i >> 3][i & 7];
        if (e >= 0 && e < kExperts) atomicAdd(&s_gcnt[e], 1u);
      }
    }
    __syncwarp();

    const bool bucket_desc = (grp_max_tile > 0 && total_entries <= 512);
    const uint32_t lt_mask = (1u << lane) - 1u;
    int run_t0 = 0, run_t1 = 0, run_t2 = 0;
    #pragma unroll
    for (int base = 0; base < kExperts; base += 32) {
      const int e = base + lane;
      const uint32_t c = s_gcnt[e];
      const bool p0 = bucket_desc ? (c >= 5u) : (c > 0u);
      const bool p1 = bucket_desc && (c >= 2u && c <= 4u);
      const bool p2 = bucket_desc && (c == 1u);
      const uint32_t m0 = __ballot_sync(0xFFFFFFFFu, p0);
      const uint32_t m1 = __ballot_sync(0xFFFFFFFFu, p1);
      const uint32_t m2 = __ballot_sync(0xFFFFFFFFu, p2);
      if (p0) s_b0[run_t0 + __popc(m0 & lt_mask)] = e;
      if (p1) s_b1[run_t1 + __popc(m1 & lt_mask)] = e;
      if (p2) s_b2[run_t2 + __popc(m2 & lt_mask)] = e;
      run_t0 += __popc(m0);
      run_t1 += __popc(m1);
      run_t2 += __popc(m2);
    }
    __syncwarp();

    const int nu = run_t0 + run_t1 + run_t2;
    if (lane == 0) *out_n_unique = nu;
    int run_off = 0;
    for (int gbase = 0; gbase < nu; gbase += 32) {
      const int g = gbase + lane;
      int32_t e = -1, c = 0;
      if (g < nu) {
        if (g < run_t0)               e = s_b0[g];
        else if (g < run_t0 + run_t1) e = s_b1[g - run_t0];
        else                          e = s_b2[g - run_t0 - run_t1];
        c = static_cast<int32_t>(s_gcnt[e]);
      }
      int incl = c;
      #pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const int oc = __shfl_up_sync(0xFFFFFFFFu, incl, off);
        if (lane >= off) incl += oc;
      }
      if (g < nu) {
        const int exc = run_off + incl - c;
        grp_eid[g] = e;
        grp_off[g] = exc;
        grp_cnt[g] = c;
        s_goff[e] = exc;
      }
      run_off += __shfl_sync(0xFFFFFFFFu, incl, 31);
    }
    __syncwarp();

    for (int base = 0; base < total_entries; base += 32) {
      const int i = base + lane;
      if (i < total_entries) {
        const int32_t e = s_sel_eid[i >> 3][i & 7];
        if (e >= 0 && e < kExperts) sorted_entry[atomicAdd(&s_goff[e], 1)] = i;
      }
    }
    for (int i = run_off + lane; i < total_entries; i += 32) sorted_entry[i] = -1;
    __syncwarp();

    if constexpr (USE_PDL) {
      if (lane == 0) strata_pdl_launch_dependents();
    }
  }
}

template <int BM, bool USE_PDL>
__global__ __launch_bounds__(256)
void k_v17_moe_router_s2_reduce_softmax_topk_group(
    const float*     __restrict__ y_sk,
    int32_t                       M,
    float                         scale,
    int32_t                       norm_topk,
    int32_t                       is_neutr,
    FastSplineTables              tbl,
    float*           __restrict__ d_ex,
    float*           __restrict__ d_tl,
    uint32_t*        __restrict__ d_coop_cnt,
    float*           __restrict__ logits,
    int32_t*         __restrict__ sel_ids,
    float*           __restrict__ sel_weights,
    int32_t*         __restrict__ out_n_unique,
    int32_t*         __restrict__ grp_eid,
    int32_t*         __restrict__ grp_off,
    int32_t*         __restrict__ grp_cnt,
    int32_t*         __restrict__ sorted_entry,
    int32_t                       grp_max_tile = 32,
    const int32_t*   __restrict__ d_tok_bi = nullptr) {
  static_assert(BM == 8 || BM == 16, "k_v17_moe_router_s2_reduce_softmax_topk_group supports BM in {8, 16}");
  constexpr int kExperts = 256;
  constexpr int kTotMax  = BM * 8;

  const int m    = static_cast<int>(blockIdx.x);
  const int tid  = static_cast<int>(threadIdx.x);  // 0..255 == expert id e
  const int wid  = tid >> 5;                       // 0..7
  const int lane = tid & 31;                       // 0..31

  // Load static spline metadata and zero s_gcnt BEFORE strata_pdl_wait() (overlapped with Stage 1).
  const FastSmemSplineRegs exp_r = load_fast_smem_spline_regs(TBL_EXP_ATTN);

  __shared__ float    s_wmax[8];
  __shared__ float    s_wsum[8];
  __shared__ uint32_t s_cand_pb[64];
  __shared__ int32_t  s_cand_id[64];
  __shared__ uint32_t s_gcnt[kExperts];
  __shared__ int32_t  s_goff[kExperts];
  __shared__ int32_t  s_sel[kTotMax];
  __shared__ int32_t  s_b0[kTotMax];
  __shared__ int32_t  s_b1[kTotMax];
  __shared__ int32_t  s_b2[kTotMax];

  s_gcnt[tid] = 0u;
  if constexpr (USE_PDL) strata_pdl_wait();

  // Coalesced load y_sk[m][0..7][tid] and exact deterministic 8-way binary tree sum
  // (0-ULP bit-identical to 16-way binary tree since Stage 1 combined adjacent pairs!).
  const float* y_m = y_sk + static_cast<size_t>(m) * (8u * 256u) + tid;
  float sv[8];
  #pragma unroll
  for (int s = 0; s < 8; ++s) {
    sv[s] = y_m[static_cast<size_t>(s) * 256u];
  }
  const float logit = (((sv[0] + sv[1]) + (sv[2] + sv[3])) + ((sv[4] + sv[5]) + (sv[6] + sv[7]))) * scale;
  logits[static_cast<size_t>(m) * kExperts + tid] = logit;

  const bool valid_tok = (d_tok_bi == nullptr) || (__ldg(d_tok_bi + m) >= 0);
  if (valid_tok) {
    // 0-ULP Bit-Exact Softmax: warp max + 8-float SMEM max (Barrier #1; also syncs s_gcnt==0).
    float lmax = logit;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, off));
    }
    if (lane == 0) s_wmax[wid] = lmax;
    __syncthreads();
    const float m01 = fmaxf(s_wmax[0], s_wmax[1]);
    const float m23 = fmaxf(s_wmax[2], s_wmax[3]);
    const float m45 = fmaxf(s_wmax[4], s_wmax[5]);
    const float m67 = fmaxf(s_wmax[6], s_wmax[7]);
    const float row_max = fmaxf(fmaxf(m01, m23), fmaxf(m45, m67));

    float ex = 0.0f, tl = 0.0f;
    const float w = eval1_exp_flat_l1_nofb(is_neutr, logit - row_max, exp_r, tbl, &ex, &tl);
    const float wsum_w = warp_reduce_sum(w);
    if (lane == 0) s_wsum[wid] = wsum_w;
    __syncthreads();  // Barrier #2

    // Every warp's lane 0 computes exact inv_den directly from s_wsum[0..7] -> eliminates Barrier #3!
    // Bit-exact reduction tree matching k_moe_router_p5_coop_r4_d64; telemetry counted once on wid == 0.
    float inv_den = 0.0f;
    if (lane == 0) {
      const float p0  = s_wsum[0] + s_wsum[4];
      const float p1  = s_wsum[1] + s_wsum[5];
      const float p2  = s_wsum[2] + s_wsum[6];
      const float p3  = s_wsum[3] + s_wsum[7];
      const float den = (p0 + p2) + (p1 + p3);
      float ex_r = 0.0f, tl_r = 0.0f;
      inv_den = is_neutr ? eval_fast_softmax_recip(tbl, den, kExperts, &ex_r, &tl_r) : (1.0f / den);
      if (wid == 0) {
        ex += ex_r;
        tl += tl_r;
      }
    }
    inv_den = __shfl_sync(0xFFFFFFFFu, inv_den, 0);

    // Parallel 2-Level Top-8: redux.max + 2-cycle ballot+ffs tie-break (exact ascending id tie-break!).
    // Level 1: all 8 warps extract their local Top-8 in parallel -> 64 candidates in SMEM.
    const float prob = fmaxf(w * inv_den, 0.0f);
    uint32_t my_pb = ((prob == 0.0f) ? 0u : __float_as_uint(prob)) + 1u;
    uint32_t loc_pb = 0u;
    int32_t  loc_id = 0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      const uint32_t w_max = strata_warp_reduce_max_u32(my_pb);
      const int win_lane = __ffs(__ballot_sync(0xFFFFFFFFu, my_pb == w_max)) - 1;
      if (lane == win_lane) my_pb = 0u;
      if (lane == k) {
        loc_pb = w_max;
        loc_id = (wid << 5) + win_lane;
      }
    }
    if (lane < 8) {
      s_cand_pb[(wid << 3) + lane] = loc_pb;
      s_cand_id[(wid << 3) + lane] = loc_id;
    }
    __syncthreads();  // Barrier #3 (FINAL CTA barrier!)

    // Warps 1..7 have no remaining work: record telemetry if needed and exit immediately!
    if (wid != 0) {
      if (is_neutr) warp_record_telemetry(ex, tl, d_ex, d_tl, CH_MOE_ROUTER);
      return;
    }

    // Level 2 (Warp 0 ONLY): exact global Top-8 across 64 candidates.
    // Because c0 (ids 0..127) < c1 (ids 128..255) and within each warp ties were extracted in ascending id order,
    // smallest index with pb == g_max ALWAYS has strictly smallest expert id!
    uint32_t c0_pb = s_cand_pb[lane];
    const uint32_t c0_id = static_cast<uint32_t>(s_cand_id[lane]);
    uint32_t c1_pb = s_cand_pb[lane + 32];
    const uint32_t c1_id = static_cast<uint32_t>(s_cand_id[lane + 32]);
    float sum_p = 0.0f;
    float my_top_w = 0.0f;
    int32_t my_top_i = 0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      const uint32_t l_max = max(c0_pb, c1_pb);
      const uint32_t g_max = strata_warp_reduce_max_u32(l_max);
      const uint32_t m0 = __ballot_sync(0xFFFFFFFFu, c0_pb == g_max);
      uint32_t win_id;
      if (m0 != 0u) {
        const int wl = __ffs(m0) - 1;
        win_id = __shfl_sync(0xFFFFFFFFu, c0_id, wl);
        if (lane == wl) c0_pb = 0u;
      } else {
        const uint32_t m1 = __ballot_sync(0xFFFFFFFFu, c1_pb == g_max);
        const int wl = __ffs(m1) - 1;
        win_id = __shfl_sync(0xFFFFFFFFu, c1_id, wl);
        if (lane == wl) c1_pb = 0u;
      }
      const float bp = (g_max > 1u) ? __uint_as_float(g_max - 1u) : 0.0f;
      if (lane == k) {
        my_top_w = bp;
        my_top_i = static_cast<int32_t>(win_id);
      }
      sum_p += bp;
    }
    float inv_sum = 1.0f;
    if (norm_topk != 0) {
      if (lane == 0) {
        const float clamped_sum = fmaxf(sum_p, 6.103515625e-5f);
        if (is_neutr) {
          const float rs = eval_rsqrt(1, tbl, clamped_sum, &ex, &tl);
          inv_sum = rs * rs;
        } else {
          inv_sum = 1.0f / clamped_sum;
        }
      }
      inv_sum = __shfl_sync(0xFFFFFFFFu, inv_sum, 0);
    }
    if (lane < 8) {
      sel_weights[static_cast<size_t>(m) * 8u + lane] = my_top_w * inv_sum;
      s_sel[lane] = my_top_i;
    }
    __syncwarp();
    if (lane == 0) {
      int32_t* si_dst = sel_ids + static_cast<size_t>(m) * 8u;
      #pragma unroll
      for (int k = 0; k < 8; ++k) si_dst[k] = s_sel[k];
    }
    if (is_neutr) warp_record_telemetry(ex, tl, d_ex, d_tl, CH_MOE_ROUTER);
  } else {
    __syncthreads();  // Ensures s_gcnt[0..255] == 0 visible to Warp 0.
    if (wid != 0) return;
    if (lane < 8) {
      sel_weights[static_cast<size_t>(m) * 8u + lane] = 0.0f;
      s_sel[lane] = -1;
    }
    __syncwarp();
    if (lane == 0) {
      int32_t* si_dst = sel_ids + static_cast<size_t>(m) * 8u;
      #pragma unroll
      for (int k = 0; k < 8; ++k) si_dst[k] = -1;
    }
  }

  // Warp 0 ONLY from here on (0 extra __syncthreads()!).
  const bool do_grp = (out_n_unique != nullptr && grp_eid != nullptr && grp_off != nullptr &&
                       grp_cnt != nullptr && sorted_entry != nullptr);
  if (!do_grp) {
    if constexpr (USE_PDL) {
      if (lane == 0) strata_pdl_launch_dependents();
    }
    return;
  }

  // Tiny M-CTA rendezvous: full GPU fence ensures lanes 0..7 sel_weights + lane 0 sel_ids are
  // globally visible before the release atomic, and all 32 lanes of the winning last CTA acquire
  // every other CTA's sel_ids before reading p4_ld_cg_i32(sel_ids + ...)!
  if (M > 1) {
    __threadfence();
    __syncwarp();
  }
  int is_last = 0;
  if (lane == 0) {
    if (M == 1) {
      is_last = 1;
    } else {
      is_last = (p4_atomic_add_acq_rel_u32(d_coop_cnt) == static_cast<uint32_t>(M - 1)) ? 1 : 0;
      if (is_last) *d_coop_cnt = 0u;
    }
  }
  is_last = __shfl_sync(0xFFFFFFFFu, is_last, 0);
  if (!is_last) {
    return;
  }
  if (M > 1) {
    __threadfence();
    __syncwarp();
  }

  // Last CTA ONLY: 1-warp zero-barrier Phase-3 grouping with overlapped L2 p4_ld_cg_i32 loads.
  const int total_entries = M * 8;
  if (M == 1) {
    if (lane < 8) {
      const int32_t e = s_sel[lane];
      if (e >= 0 && e < kExperts) atomicAdd(&s_gcnt[e], 1u);
    }
  } else if constexpr (BM == 8) {
    const int32_t e0 = (lane < total_entries)      ? p4_ld_cg_i32(sel_ids + lane)      : -1;
    const int32_t e1 = (lane + 32 < total_entries) ? p4_ld_cg_i32(sel_ids + lane + 32) : -1;
    if (lane < total_entries) {
      s_sel[lane] = e0;
      if (e0 >= 0 && e0 < kExperts) atomicAdd(&s_gcnt[e0], 1u);
    }
    if (lane + 32 < total_entries) {
      s_sel[lane + 32] = e1;
      if (e1 >= 0 && e1 < kExperts) atomicAdd(&s_gcnt[e1], 1u);
    }
  } else {
    const int32_t e0 = (lane < total_entries)      ? p4_ld_cg_i32(sel_ids + lane)      : -1;
    const int32_t e1 = (lane + 32 < total_entries) ? p4_ld_cg_i32(sel_ids + lane + 32) : -1;
    const int32_t e2 = (lane + 64 < total_entries) ? p4_ld_cg_i32(sel_ids + lane + 64) : -1;
    const int32_t e3 = (lane + 96 < total_entries) ? p4_ld_cg_i32(sel_ids + lane + 96) : -1;
    if (lane < total_entries)      { s_sel[lane]      = e0; if (e0 >= 0 && e0 < kExperts) atomicAdd(&s_gcnt[e0], 1u); }
    if (lane + 32 < total_entries) { s_sel[lane + 32] = e1; if (e1 >= 0 && e1 < kExperts) atomicAdd(&s_gcnt[e1], 1u); }
    if (lane + 64 < total_entries) { s_sel[lane + 64] = e2; if (e2 >= 0 && e2 < kExperts) atomicAdd(&s_gcnt[e2], 1u); }
    if (lane + 96 < total_entries) { s_sel[lane + 96] = e3; if (e3 >= 0 && e3 < kExperts) atomicAdd(&s_gcnt[e3], 1u); }
  }
  __syncwarp();

  const bool bucket_desc = (grp_max_tile > 0 && total_entries <= 512);
  const uint32_t lt_mask = (1u << lane) - 1u;
  int run_t0 = 0, run_t1 = 0, run_t2 = 0;
  #pragma unroll
  for (int base = 0; base < kExperts; base += 32) {
    const int e = base + lane;
    const uint32_t c = s_gcnt[e];
    const bool p0 = bucket_desc ? (c >= 5u) : (c > 0u);
    const bool p1 = bucket_desc && (c >= 2u && c <= 4u);
    const bool p2 = bucket_desc && (c == 1u);
    const uint32_t m0 = __ballot_sync(0xFFFFFFFFu, p0);
    const uint32_t m1 = __ballot_sync(0xFFFFFFFFu, p1);
    const uint32_t m2 = __ballot_sync(0xFFFFFFFFu, p2);
    if (p0) s_b0[run_t0 + __popc(m0 & lt_mask)] = e;
    if (p1) s_b1[run_t1 + __popc(m1 & lt_mask)] = e;
    if (p2) s_b2[run_t2 + __popc(m2 & lt_mask)] = e;
    run_t0 += __popc(m0);
    run_t1 += __popc(m1);
    run_t2 += __popc(m2);
  }
  __syncwarp();

  const int nu = run_t0 + run_t1 + run_t2;
  if (lane == 0) *out_n_unique = nu;
  int run_off = 0;
  for (int gbase = 0; gbase < nu; gbase += 32) {
    const int g = gbase + lane;
    int32_t e = -1, c = 0;
    if (g < nu) {
      if (g < run_t0)               e = s_b0[g];
      else if (g < run_t0 + run_t1) e = s_b1[g - run_t0];
      else                          e = s_b2[g - run_t0 - run_t1];
      c = static_cast<int32_t>(s_gcnt[e]);
    }
    int incl = c;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int oc = __shfl_up_sync(0xFFFFFFFFu, incl, off);
      if (lane >= off) incl += oc;
    }
    if (g < nu) {
      const int exc = run_off + incl - c;
      grp_eid[g] = e;
      grp_off[g] = exc;
      grp_cnt[g] = c;
      s_goff[e] = exc;
    }
    run_off += __shfl_sync(0xFFFFFFFFu, incl, 31);
  }
  __syncwarp();

  for (int base = 0; base < total_entries; base += 32) {
    const int i = base + lane;
    if (i < total_entries) {
      const int32_t e = s_sel[i];
      if (e >= 0 && e < kExperts) sorted_entry[atomicAdd(&s_goff[e], 1)] = i;
    }
  }
  for (int i = run_off + lane; i < total_entries; i += 32) sorted_entry[i] = -1;
  __syncwarp();

  if constexpr (USE_PDL) {
    if (lane == 0) strata_pdl_launch_dependents();
  }
}
#endif  // !STRATA_HIP_AMD

// Exported V17 2-Stage PDL L2-Resident Raw-BF16 MoE Router Dispatcher.
// Accepts float*, uint32_t*, or nullptr for d_tail (Qwen38Engine::d_tail is float*, matching warp_record_telemetry).
// Optional trailing grp_max_tile (default 32 -> LPT bucketing matching p5_coop_r4_d64) and d_tok_bi (default nullptr).
template <typename TailPtr = float*>
static inline bool dispatch_moe_router_v17_2s_bf16_cuda(
    const uint8_t* raw_bf16_w, const float* x_f32,
    int32_t M, int32_t E, int32_t H, int32_t K,
    float scale, int32_t norm_topk, int32_t is_neutr,
    const FastSplineTables* d_tbl, float* d_excess, TailPtr d_tail,
    float* d_y_sk, uint32_t* d_coop_cnt,
    float* d_logits, int32_t* d_sel_ids, float* d_sel_weights,
    int32_t* d_n_unique, int32_t* d_grp_eid, int32_t* d_grp_off,
    int32_t* d_grp_cnt, int32_t* d_sorted_entry,
    cudaStream_t stream,
    int32_t grp_max_tile = 32,
    const int32_t* d_tok_bi = nullptr) {
  static_assert(
      std::is_same_v<std::decay_t<TailPtr>, float*> ||
      std::is_same_v<std::decay_t<TailPtr>, uint32_t*> ||
      std::is_same_v<std::decay_t<TailPtr>, std::nullptr_t>,
      "dispatch_moe_router_v17_2s_bf16_cuda: d_tail must be float*, uint32_t*, or nullptr_t");
#ifdef STRATA_HIP_AMD
  (void)raw_bf16_w; (void)x_f32; (void)M; (void)E; (void)H; (void)K;
  (void)scale; (void)norm_topk; (void)is_neutr; (void)d_tbl; (void)d_excess; (void)d_tail;
  (void)d_y_sk; (void)d_coop_cnt; (void)d_logits; (void)d_sel_ids; (void)d_sel_weights;
  (void)d_n_unique; (void)d_grp_eid; (void)d_grp_off; (void)d_grp_cnt; (void)d_sorted_entry;
  (void)stream; (void)grp_max_tile; (void)d_tok_bi;
  return false;
#else
  if (!strata_router_v17_2s_enabled()) return false;
  if (raw_bf16_w == nullptr || x_f32 == nullptr || d_y_sk == nullptr ||
      d_logits == nullptr || d_sel_ids == nullptr || d_sel_weights == nullptr) {
    return false;
  }
  if (M < 1 || M > 16 || E != 256 || H != 2048 || K != 8) return false;
  if (M > 8 && d_coop_cnt == nullptr) return false;
  if (is_neutr != 0 && d_tbl == nullptr) return false;
  if ((reinterpret_cast<uintptr_t>(raw_bf16_w) & 15u) != 0u ||
      (reinterpret_cast<uintptr_t>(x_f32) & 15u) != 0u) {
    return false;
  }
  const bool do_grp = (d_n_unique != nullptr && d_grp_eid != nullptr && d_grp_off != nullptr &&
                       d_grp_cnt != nullptr && d_sorted_entry != nullptr);
  if (d_n_unique != nullptr && !do_grp) return false;

  const FastSplineTables tbl = (d_tbl != nullptr) ? *d_tbl : FastSplineTables{};
  float* d_tl = nullptr;
  if constexpr (!std::is_same_v<std::decay_t<TailPtr>, std::nullptr_t>) {
    d_tl = reinterpret_cast<float*>(d_tail);
  }

  // Disable PDL on 2-stage router kernels: avoids sm_120a Stage1->Stage2 PDL race
  // observed under concurrent DR-P6/Router overlap (<10 us/layer L2-resident kernels).
  // Default ON for M=2..8: 1-CTA Stage-2 has 0 global atomics, 0 cross-CTA fences, 0 L2 sel_ids reloads.
  // Override STRATA_ROUTER_V17_1CTA=0 to force multi-CTA on M=2..8.
  static const bool use_1cta_m2_8 = []() {
    const char* ev = getenv("STRATA_ROUTER_V17_1CTA");
    return (ev && ev[0]) ? (atoi(ev) != 0) : true;
  }();
  auto launch_single_s2 = [&](auto bm1_tag, auto pdl_tag) {
    constexpr int BM1 = decltype(bm1_tag)::value;
    constexpr bool USE_PDL = decltype(pdl_tag)::value;
    strata_launch_pdl_direct(
        USE_PDL,
        k_v17_moe_router_bf16_sk8<BM1, USE_PDL>,
        dim3(32, 8), dim3(256), 0, stream,
        raw_bf16_w, x_f32, d_y_sk, M);
    strata_launch_pdl_direct(
        USE_PDL,
        k_v17_moe_router_s2_single_cta<USE_PDL>,
        dim3(1), dim3(256), 0, stream,
        d_y_sk, M, scale, norm_topk, is_neutr, tbl, d_excess, d_tl,
        d_logits, d_sel_ids, d_sel_weights,
        do_grp ? d_n_unique : nullptr,
        do_grp ? d_grp_eid : nullptr,
        do_grp ? d_grp_off : nullptr,
        do_grp ? d_grp_cnt : nullptr,
        do_grp ? d_sorted_entry : nullptr,
        grp_max_tile, d_tok_bi);
  };
  auto launch_multi_s2 = [&](auto bm1_tag, auto pdl_tag) {
    constexpr int BM1 = decltype(bm1_tag)::value;
    constexpr int BM2 = (BM1 <= 8) ? 8 : 16;
    constexpr bool USE_PDL = decltype(pdl_tag)::value;
    strata_launch_pdl_direct(
        USE_PDL,
        k_v17_moe_router_bf16_sk8<BM1, USE_PDL>,
        dim3(32, 8), dim3(256), 0, stream,
        raw_bf16_w, x_f32, d_y_sk, M);
    strata_launch_pdl_direct(
        USE_PDL,
        k_v17_moe_router_s2_reduce_softmax_topk_group<BM2, USE_PDL>,
        dim3(static_cast<unsigned>(M)), dim3(256), 0, stream,
        d_y_sk, M, scale, norm_topk, is_neutr, tbl, d_excess, d_tl, d_coop_cnt,
        d_logits, d_sel_ids, d_sel_weights,
        do_grp ? d_n_unique : nullptr,
        do_grp ? d_grp_eid : nullptr,
        do_grp ? d_grp_off : nullptr,
        do_grp ? d_grp_cnt : nullptr,
        do_grp ? d_sorted_entry : nullptr,
        grp_max_tile, d_tok_bi);
  };
  // For M == 1, multi_s2 runs 8 warps in parallel (1 expert/lane, 0 atomics, 0 L2 reload) vs 1 warp in single_s2!
  const bool use_multi = (!use_1cta_m2_8) && (d_coop_cnt != nullptr);
  auto run_pdl = [&](auto pdl_tag) {
    if (M == 1)      { launch_multi_s2(std::integral_constant<int, 1>{}, pdl_tag); }
    else if (M == 2) { if (use_multi) launch_multi_s2(std::integral_constant<int, 2>{}, pdl_tag); else launch_single_s2(std::integral_constant<int, 2>{}, pdl_tag); }
    else if (M <= 4) { if (use_multi) launch_multi_s2(std::integral_constant<int, 4>{}, pdl_tag); else launch_single_s2(std::integral_constant<int, 4>{}, pdl_tag); }
    else if (M <= 8) { if (use_multi) launch_multi_s2(std::integral_constant<int, 8>{}, pdl_tag); else launch_single_s2(std::integral_constant<int, 8>{}, pdl_tag); }
    else             launch_multi_s2(std::integral_constant<int, 16>{}, pdl_tag);
  };
  run_pdl(std::integral_constant<bool, false>{});
  return true;
#endif
}

// Convenience overload accepting FastSplineTables by const reference (matches Qwen38Engine::d_tbl value callers).
template <typename TailPtr = float*>
static inline bool dispatch_moe_router_v17_2s_bf16_cuda(
    const uint8_t* raw_bf16_w, const float* x_f32,
    int32_t M, int32_t E, int32_t H, int32_t K,
    float scale, int32_t norm_topk, int32_t is_neutr,
    const FastSplineTables& d_tbl, float* d_excess, TailPtr d_tail,
    float* d_y_sk, uint32_t* d_coop_cnt,
    float* d_logits, int32_t* d_sel_ids, float* d_sel_weights,
    int32_t* d_n_unique, int32_t* d_grp_eid, int32_t* d_grp_off,
    int32_t* d_grp_cnt, int32_t* d_sorted_entry,
    cudaStream_t stream,
    int32_t grp_max_tile = 32,
    const int32_t* d_tok_bi = nullptr) {
  return dispatch_moe_router_v17_2s_bf16_cuda(
      raw_bf16_w, x_f32, M, E, H, K, scale, norm_topk, is_neutr,
      &d_tbl, d_excess, d_tail, d_y_sk, d_coop_cnt,
      d_logits, d_sel_ids, d_sel_weights,
      d_n_unique, d_grp_eid, d_grp_off, d_grp_cnt, d_sorted_entry,
      stream, grp_max_tile, d_tok_bi);
}

__global__ __launch_bounds__(256)
void k_bf16_to_f32_vec(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, int64_t n_elems) {
  const int64_t i4 = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  const int64_t n4 = n_elems >> 2;
  if (i4 >= n4) return;
  const uint2 u = __ldg(reinterpret_cast<const uint2*>(src) + i4);
  const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
  const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
  reinterpret_cast<float4*>(dst)[i4] = make_float4(f01.x, f01.y, f23.x, f23.y);
}

// Wave-10 v8 SINGLE-BLOCK-PER-TOKEN FUSED MOE_SHEXP_HC_COMBINE + NEXT-LAYER GROUPED_RMSNORM + Q8_1(xn)!
// Computes MoE+shexp sum ONCE instead of 4x across all hc<=4 streams -> 18.1 us -> ~8 us (-0.46 ms/tok)!
__global__ __launch_bounds__(512)
void k_moe_shexp_hc_combine_rmsnorm_q8_1(
    const float* __restrict__ moe_down_tmp,
    const float* __restrict__ sel_weights,
    const float* __restrict__ shexp_out,
    const float* __restrict__ shexp_gate_s,
    const float* __restrict__ inject,
    float* __restrict__ res_hc,
    const float* __restrict__ next_gamma,
    float* __restrict__ y_xn,
    Q8_1Mat y_q,
    int32_t n_exp_used, int32_t hidden, int32_t hc, float eps,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl) {
  const int m = blockIdx.y;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;

  __shared__ float s_ws[4];
  __shared__ float s_sg;
  __shared__ float s_wrow[16];
  __shared__ float smem[4][16];
  __shared__ float s_inv_rms[4];

  if (tid < n_exp_used) s_wrow[tid] = sel_weights ? sel_weights[static_cast<size_t>(m) * n_exp_used + tid] : 1.0f;
  if (tid < hc) {
    float ex_i = 0.0f, tl_i = 0.0f;
    s_ws[tid] = 2.0f * eval_sigmoid(is_neutr, tbl, inject[m * hc + tid], &ex_i, &tl_i);
    if (is_neutr) {
      if (ex_i != 0.0f) atomicAdd(d_ex + CH_HC_SIG_INJECT, ex_i);
      if (tl_i != 0.0f) atomicAdd(d_tl + CH_HC_SIG_INJECT, tl_i);
    }
  }
  if (tid == 0) s_sg = shexp_gate_s[m];
  __syncthreads();

  float* rh_m = res_hc + static_cast<size_t>(m) * (hc * hidden);

  float sq[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float rx[4][5];
  const bool fast = (hidden <= 2560 && hc <= 4);
  {
    const float sg = s_sg;
    const float* d_base_m = moe_down_tmp + static_cast<size_t>(m * n_exp_used) * hidden;
    const float* so_m = shexp_out + static_cast<size_t>(m) * hidden;
    if (fast) {
      #pragma unroll
      for (int it = 0; it < 5; ++it) {
        const int i = (it << 9) + tid;
        if (i < hidden) {
          float tot = 0.0f;
          for (int k = 0; k < n_exp_used; ++k) {
            const float wk = s_wrow[k];
            if (wk != 0.0f) {
              tot = fmaf(wk, __ldg(d_base_m + static_cast<size_t>(k) * hidden + i), tot);
            }
          }
          tot = fmaf(__ldg(so_m + i), sg, tot);
          #pragma unroll
          for (int s = 0; s < 4; ++s) {
            if (s < hc) {
              float* rh = rh_m + static_cast<size_t>(s) * hidden;
              const float v = fmaf(tot, s_ws[s], rh[i]);
              rh[i] = v;
              sq[s] = fmaf(v, v, sq[s]);
              rx[s][it] = v;
            }
          }
        } else {
          #pragma unroll
          for (int s = 0; s < 4; ++s) rx[s][it] = 0.0f;
        }
      }
    } else {
      for (int i = tid; i < hidden; i += 512) {
        float tot = 0.0f;
        for (int k = 0; k < n_exp_used; ++k) {
          const float wk = s_wrow[k];
          if (wk != 0.0f) {
            tot = fmaf(wk, __ldg(d_base_m + static_cast<size_t>(k) * hidden + i), tot);
          }
        }
        tot = fmaf(__ldg(so_m + i), sg, tot);
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
          if (s < hc) {
            float* rh = rh_m + static_cast<size_t>(s) * hidden;
            const float v = fmaf(tot, s_ws[s], rh[i]);
            rh[i] = v;
            sq[s] = fmaf(v, v, sq[s]);
          }
        }
      }
    }
  }

  #pragma unroll
  for (int s = 0; s < 4; ++s) {
    if (s < hc) {
      const float wsum = warp_reduce_sum(sq[s]);
      if (lane == 0) smem[s][wid] = wsum;
    }
  }
  __syncthreads();

  if (wid < hc) {
    float ws_sq = (lane < 16) ? smem[wid][lane] : 0.0f;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) ws_sq += __shfl_xor_sync(0xFFFFFFFFu, ws_sq, off);
    if (lane == 0) {
      const float mean_sq = ws_sq / static_cast<float>(hidden) + eps;
      float ex_r = 0.0f, tl_r = 0.0f;
      s_inv_rms[wid] = eval_rsqrt(is_neutr, tbl, mean_sq, &ex_r, &tl_r);
      if (is_neutr) {
        if (ex_r != 0.0f) atomicAdd(d_ex + CH_RMS_HC, ex_r);
        if (tl_r != 0.0f) atomicAdd(d_tl + CH_RMS_HC, tl_r);
      }
    }
  }
  __syncthreads();

  float* yg_m = y_xn + static_cast<size_t>(m) * (hc * hidden);
  const int tot_nb32 = (hc * hidden) >> 5;
  if (fast) {
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
      if (s < hc) {
        const float ir = s_inv_rms[s];
        const size_t row_off = (static_cast<size_t>(m) * hc + s) * hidden;
        const float* gg = next_gamma + static_cast<size_t>(s) * hidden;
        float* yg = yg_m + static_cast<size_t>(s) * hidden;
        #pragma unroll
        for (int it = 0; it < 5; ++it) {
          const int base = it << 9;
          if (base < hidden) {
            const int i = base + tid;
            float v = 0.0f;
            if (i < hidden) {
              v = rx[s][it] * ir * __ldg(gg + i);
              yg[i] = v;
            }
            if (y_q.q != nullptr && (base + (tid & ~31)) < hidden) {
              const int blk_off = base + (tid & ~31);
              const int b32_in_row = (s * hidden + blk_off) >> 5;
              quant32_warp(v, lane, y_q.q + row_off + blk_off,
                           y_q.q_lo ? (y_q.q_lo + row_off + blk_off) : nullptr,
                           y_q.ds32 + static_cast<size_t>(m) * tot_nb32 + b32_in_row);
            }
          }
        }
      }
    }
  } else {
    for (int s = 0; s < hc; ++s) {
      const float ir = s_inv_rms[s];
      const size_t row_off = (static_cast<size_t>(m) * hc + s) * hidden;
      const float* rh = rh_m + static_cast<size_t>(s) * hidden;
      const float* gg = next_gamma + static_cast<size_t>(s) * hidden;
      float* yg = yg_m + static_cast<size_t>(s) * hidden;
      for (int base = 0; base < hidden; base += 512) {
        const int i = base + tid;
        float v = 0.0f;
        if (i < hidden) {
          v = rh[i] * ir * __ldg(gg + i);
          yg[i] = v;
        }
        if (y_q.q != nullptr && (base + (tid & ~31)) < hidden) {
          const int blk_off = base + (tid & ~31);
          const int b32_in_row = (s * hidden + blk_off) >> 5;
          quant32_warp(v, lane, y_q.q + row_off + blk_off,
                       y_q.q_lo ? (y_q.q_lo + row_off + blk_off) : nullptr,
                       y_q.ds32 + static_cast<size_t>(m) * tot_nb32 + b32_in_row);
        }
      }
    }
  }
}

// Wave-10 v4 ULTRA-FAST 128-Block Parallel Shared Expert Gate+Up+SwiGLU (100% SM saturation, gate||up parallel!)
template <int32_t QT, int BM>
__global__ __launch_bounds__(512)
void k_shexp_gate_up_swiglu_fast(
    const uint8_t* __restrict__ gate_ptr, int32_t gate_rb,
    const uint8_t* __restrict__ up_ptr,   int32_t up_rb,
    int32_t inter, int32_t hidden,
    Q8_1Mat xq, int32_t m_off, int32_t m_cnt,
    float* __restrict__ out_f32,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl) {
  extern __shared__ uint8_t smem_raw[];
  const int32_t nb32 = hidden >> 5;
  const int8_t* g_q   = xq.q + static_cast<size_t>(m_off) * hidden;
  const int8_t* g_qlo = xq.q_lo ? (xq.q_lo + static_cast<size_t>(m_off) * hidden) : nullptr;
  const float2* g_ds  = xq.ds32 + static_cast<size_t>(m_off) * nb32;
  int8_t* s_q   = reinterpret_cast<int8_t*>(smem_raw);
  int8_t* s_qlo = g_qlo ? (s_q + BM * hidden) : nullptr;
  float2* s_ds  = reinterpret_cast<float2*>(s_q + (g_qlo ? (2 * BM * hidden) : (BM * hidden)));
  __shared__ float s_g[BM][8];
  __shared__ float s_u[BM][8];

  const int n4 = (m_cnt * hidden) >> 4;
  for (int i = threadIdx.x; i < n4; i += 512) reinterpret_cast<uint4*>(s_q)[i] = __ldg(reinterpret_cast<const uint4*>(g_q) + i);
  if (g_qlo) {
    for (int i = threadIdx.x; i < n4; i += 512) reinterpret_cast<uint4*>(s_qlo)[i] = __ldg(reinterpret_cast<const uint4*>(g_qlo) + i);
  }
  const int nd = m_cnt * nb32;
  for (int i = threadIdx.x; i < nd; i += 512) s_ds[i] = __ldg(g_ds + i);
  __syncthreads();

  // 16 warps = 8 rows x 2 warps/row (even warp = gate, odd warp = up IN PARALLEL!)
  const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int r_loc = wid >> 1;
  const int is_up = wid & 1;
  const int r = blockIdx.x * 8 + r_loc;

  if (r < inter) {
    const uint8_t* rp = is_up ? (up_ptr + static_cast<size_t>(r) * up_rb)
                              : (gate_ptr + static_cast<size_t>(r) * gate_rb);
    float acc[BM];
    partial_dp4a_q8_1_row_bm<QT, BM>(rp, s_q, s_qlo, s_ds, hidden, hidden, lane, 32, acc);
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      const float v = warp_reduce_sum(acc[m]);
      if (lane == 0 && m < m_cnt) {
        if (is_up) s_u[m][r_loc] = v;
        else       s_g[m][r_loc] = v;
      }
    }
  }
  __syncthreads();

  float ex = 0.0f, tl = 0.0f;
  if (threadIdx.x < m_cnt * 8) {
    const int m = threadIdx.x >> 3;
    const int rl = threadIdx.x & 7;
    const int ro = blockIdx.x * 8 + rl;
    if (ro < inter) {
      out_f32[static_cast<size_t>(m_off + m) * inter + ro] =
          eval_silu(is_neutr, tbl, s_g[m][rl], &ex, &tl) * s_u[m][rl];
    }
  }
  if (is_neutr && wid == 0) warp_record_telemetry(ex, tl, d_ex, d_tl, CH_MOE_MLP);
}

// GEMM from FP32 input (quantizes x_f32 [m_cnt, cols] directly into __shared__ Q8_1 / Q8x2 on entry -> ZERO k_quant launch!)
template <int32_t QTYPE, int WARPS, int BM>
__global__ __launch_bounds__(WARPS * 32, (WARPS >= 8) ? 2 : 4)
void k_gemm_from_f32_q8_1_typed(
    const uint8_t* __restrict__ w_ptr, int32_t rows, int32_t cols, int32_t row_bytes,
    const float* __restrict__ x_f32, int32_t m_off, int32_t m_cnt,
    float* __restrict__ y, int32_t y_stride, float scale, int32_t use_q8x2) {
  extern __shared__ uint8_t smem_raw[];
  const int32_t nb32 = cols >> 5;
  int8_t* s_q   = reinterpret_cast<int8_t*>(smem_raw);
  int8_t* s_qlo = use_q8x2 ? (s_q + BM * cols) : nullptr;
  float2* s_ds  = reinterpret_cast<float2*>(s_q + (use_q8x2 ? (2 * BM * cols) : (BM * cols)));

  const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int tot_b = m_cnt * nb32;
  for (int tb = wid; tb < tot_b; tb += WARPS) {
    const int m = tb / nb32;
    const int b = tb - m * nb32;
    const float v = __ldg(x_f32 + static_cast<size_t>(m_off + m) * cols + (b << 5) + lane);
    quant32_warp(v, lane, s_q + m * cols + (b << 5),
                 s_qlo ? (s_qlo + m * cols + (b << 5)) : nullptr,
                 s_ds + m * nb32 + b);
  }
  __syncthreads();

  const int r = blockIdx.x * WARPS + wid;
  if (r >= rows) return;
  float acc[BM];
  partial_dp4a_q8_1_row_bm<QTYPE, BM>(w_ptr + static_cast<size_t>(r) * row_bytes,
                                      s_q, s_qlo, s_ds, cols, cols, lane, 32, acc);
  #pragma unroll
  for (int m = 0; m < BM; ++m) {
    const float v = warp_reduce_sum(acc[m]);
    if (lane == 0 && m < m_cnt) y[static_cast<size_t>(m_off + m) * y_stride + r] = v * scale;
  }
}

// SwiGLU elementwise for cuBLAS FP16 prefill path: act_f32[m, r] = silu(g[m, r]) * u[m, r]
__global__ __launch_bounds__(256)
void k_swiglu_f32_batch(const float* __restrict__ g, const float* __restrict__ u,
                        float* __restrict__ out, int32_t inter, int32_t M,
                        int32_t is_neutr, FastSplineTables tbl,
                        float* __restrict__ d_ex, float* __restrict__ d_tl) {
  const int m = blockIdx.y;
  if (m >= M) return;
  const int r = blockIdx.x * 256 + threadIdx.x;
  float ex = 0.0f, tl = 0.0f;
  if (r < inter) {
    const size_t idx = static_cast<size_t>(m) * inter + r;
    out[idx] = eval_silu(is_neutr, tbl, g[idx], &ex, &tl) * u[idx];
  }
  if (is_neutr) warp_record_telemetry(ex, tl, d_ex, d_tl, CH_MOE_MLP);
}

// Deterministic k=0..K-1 MoE weighted sum + shared expert gate add + HC combine (128 thr -> 20 blocks/tok!)
__global__ __launch_bounds__(128)
void k_moe_shexp_hc_combine(
    const float* __restrict__ moe_down_tmp,
    const float* __restrict__ sel_weights,
    const float* __restrict__ shexp_out,
    const float* __restrict__ shexp_gate_s,
    const float* __restrict__ inject,
    float* __restrict__ res_hc,
    int32_t n_exp_used, int32_t hidden, int32_t hc, int32_t M,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    bool moe_down_is_f16 = false,
    const __half* __restrict__ moe_down_i8_s = nullptr,
    bool moe_down_is_i4 = false,
    const __nv_bfloat16* __restrict__ res_hc_bf16_in = nullptr) {
  const int m = blockIdx.y;
  if (m >= M) return;
  __shared__ float w_s[8];
  __shared__ float s_wrow[16];
  __shared__ float s_sg;
  if (threadIdx.x < hc) {
    float ex = 0.0f, tl = 0.0f;
    w_s[threadIdx.x] = 2.0f * eval_sigmoid(is_neutr, tbl, inject[m * hc + threadIdx.x], &ex, &tl);
    if (is_neutr && blockIdx.x == 0) {
      if (ex != 0.0f) atomicAdd(d_ex + CH_HC_SIG_INJECT, ex);
      if (tl != 0.0f) atomicAdd(d_tl + CH_HC_SIG_INJECT, tl);
    }
  }
  if (threadIdx.x < n_exp_used) s_wrow[threadIdx.x] = sel_weights ? sel_weights[static_cast<size_t>(m) * n_exp_used + threadIdx.x] : 1.0f;
  if (threadIdx.x == 0) s_sg = shexp_gate_s[m];
  __syncthreads();
  const int h4 = hidden >> 2;
  const int r4 = blockIdx.x * 128 + threadIdx.x;
  if (r4 >= h4) return;
  const float4* d_base4 = reinterpret_cast<const float4*>(moe_down_tmp + static_cast<size_t>(m * n_exp_used) * hidden) + r4;
  float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
  if (moe_down_i8_s != nullptr && moe_down_is_i4) {
    const uint8_t* d_i4 = reinterpret_cast<const uint8_t*>(moe_down_tmp) + static_cast<size_t>(m * n_exp_used) * (hidden >> 1) + (r4 << 1);
    const __half* d_sc = moe_down_i8_s + static_cast<size_t>(m * n_exp_used) * (hidden >> 5) + (r4 >> 3);
    for (int k = 0; k < n_exp_used; ++k) {
      const float wk = s_wrow[k];
      if (wk != 0.0f) {
        const float wsc = wk * __half2float(__ldg(d_sc + static_cast<size_t>(k) * (hidden >> 5)));
        const uint16_t u = __ldg(reinterpret_cast<const uint16_t*>(d_i4 + static_cast<size_t>(k) * (hidden >> 1)));
        const uint32_t q = static_cast<uint32_t>(u);
        t0 = fmaf(wsc, static_cast<float>(static_cast<int32_t>(q << 28) >> 28), t0);
        t1 = fmaf(wsc, static_cast<float>(static_cast<int32_t>(q << 24) >> 28), t1);
        t2 = fmaf(wsc, static_cast<float>(static_cast<int32_t>(q << 20) >> 28), t2);
        t3 = fmaf(wsc, static_cast<float>(static_cast<int32_t>(q << 16) >> 28), t3);
      }
    }
  } else if (moe_down_i8_s != nullptr) {
    const int8_t* d_i8 = reinterpret_cast<const int8_t*>(moe_down_tmp) + static_cast<size_t>(m * n_exp_used) * hidden + (r4 << 2);
    const __half* d_sc = moe_down_i8_s + static_cast<size_t>(m * n_exp_used) * (hidden >> 5) + (r4 >> 3);
    for (int k = 0; k < n_exp_used; ++k) {
      const float wk = s_wrow[k];
      if (wk != 0.0f) {
        const float wsc = wk * __half2float(__ldg(d_sc + static_cast<size_t>(k) * (hidden >> 5)));
        union { uint32_t u; int8_t b[4]; } v;
        v.u = __ldg(reinterpret_cast<const uint32_t*>(d_i8 + static_cast<size_t>(k) * hidden));
        t0 = fmaf(wsc, static_cast<float>(v.b[0]), t0);
        t1 = fmaf(wsc, static_cast<float>(v.b[1]), t1);
        t2 = fmaf(wsc, static_cast<float>(v.b[2]), t2);
        t3 = fmaf(wsc, static_cast<float>(v.b[3]), t3);
      }
    }
  } else if (moe_down_is_f16) {
    const uint2* d_h4 = reinterpret_cast<const uint2*>(
        reinterpret_cast<const __half*>(moe_down_tmp) + static_cast<size_t>(m * n_exp_used) * hidden) + r4;
    for (int k = 0; k < n_exp_used; ++k) {
      const float wk = s_wrow[k];
      if (wk != 0.0f) {
        const uint2 du = __ldg(d_h4 + static_cast<size_t>(k) * h4);
        const float2 d01 = __half22float2(*reinterpret_cast<const __half2*>(&du.x));
        const float2 d23 = __half22float2(*reinterpret_cast<const __half2*>(&du.y));
        t0 = fmaf(wk, d01.x, t0);
        t1 = fmaf(wk, d01.y, t1);
        t2 = fmaf(wk, d23.x, t2);
        t3 = fmaf(wk, d23.y, t3);
      }
    }
  } else {
    for (int k = 0; k < n_exp_used; ++k) {
      const float wk = s_wrow[k];
      if (wk != 0.0f) {
        const float4 dv = __ldg(d_base4 + static_cast<size_t>(k) * h4);
        t0 = fmaf(wk, dv.x, t0);
        t1 = fmaf(wk, dv.y, t1);
        t2 = fmaf(wk, dv.z, t2);
        t3 = fmaf(wk, dv.w, t3);
      }
    }
  }
  const float4 sv = __ldg(reinterpret_cast<const float4*>(shexp_out + static_cast<size_t>(m) * hidden) + r4);
  const float sg = s_sg;
  t0 = fmaf(sv.x, sg, t0);
  t1 = fmaf(sv.y, sg, t1);
  t2 = fmaf(sv.z, sg, t2);
  t3 = fmaf(sv.w, sg, t3);
  float4* rh4 = reinterpret_cast<float4*>(res_hc + static_cast<size_t>(m) * (hc * hidden)) + r4;
  const uint2* rbf4 = res_hc_bf16_in
      ? (reinterpret_cast<const uint2*>(res_hc_bf16_in + static_cast<size_t>(m) * (hc * hidden)) + r4)
      : nullptr;
  for (int s = 0; s < hc; ++s) {
    const float ws = w_s[s];
    float4 cur;
    if (rbf4 != nullptr) {
      const uint2 rb = __ldg(rbf4 + static_cast<size_t>(s) * h4);
      const float2 r01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rb.x));
      const float2 r23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rb.y));
      cur = make_float4(r01.x, r01.y, r23.x, r23.y);
    } else {
      cur = rh4[static_cast<size_t>(s) * h4];
    }
    cur.x = fmaf(t0, ws, cur.x);
    cur.y = fmaf(t1, ws, cur.y);
    cur.z = fmaf(t2, ws, cur.z);
    cur.w = fmaf(t3, ws, cur.w);
    rh4[static_cast<size_t>(s) * h4] = cur;
  }
}

__global__ __launch_bounds__(256)
void k_shexp_gate_scalar(
    const float* __restrict__ shexp_gate_w,
    const float* __restrict__ x, int32_t hidden, int32_t M,
    float* __restrict__ shexp_gate_s,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    const __nv_bfloat16* __restrict__ x_bf16 = nullptr) {
  const int m = blockIdx.x;
  if (m >= M) return;
  float dot = 0.0f;
  const int h4 = hidden >> 2;
  const float4* w4 = reinterpret_cast<const float4*>(shexp_gate_w);
  if (x_bf16 != nullptr) {
    const uint2* xb4 = reinterpret_cast<const uint2*>(x_bf16 + static_cast<size_t>(m) * hidden);
    for (int i = threadIdx.x; i < h4; i += 256) {
      const float4 wv = __ldg(w4 + i);
      const uint2 xu = __ldg(xb4 + i);
      const float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.x));
      const float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.y));
      dot = fmaf(wv.x, x01.x, fmaf(wv.y, x01.y, fmaf(wv.z, x23.x, fmaf(wv.w, x23.y, dot))));
    }
  } else {
    const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(m) * hidden);
    for (int i = threadIdx.x; i < h4; i += 256) {
      const float4 wv = __ldg(w4 + i), xv = __ldg(x4 + i);
      dot = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, dot))));
    }
  }
  __shared__ float smem[8];
  const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
  dot = warp_reduce_sum(dot);
  if (lane == 0) smem[wid] = dot;
  __syncthreads();
  if (threadIdx.x == 0) {
    float tot = smem[0] + smem[1] + smem[2] + smem[3] + smem[4] + smem[5] + smem[6] + smem[7];
    float ex = 0.0f, tl = 0.0f;
    shexp_gate_s[m] = eval_sigmoid(is_neutr, tbl, tot, &ex, &tl);
    if (is_neutr) {
      if (ex != 0.0f) atomicAdd(d_ex + CH_MOE_MLP, ex);
      if (tl != 0.0f) atomicAdd(d_tl + CH_MOE_MLP, tl);
    }
  }
}

__global__ __launch_bounds__(256)
void k_embed_lookup_batch(const uint8_t* __restrict__ w_ptr, int32_t qtype, int32_t cols,
                          int32_t row_bytes, const int32_t* __restrict__ d_toks, int32_t M,
                          float* __restrict__ dst_emb, float* __restrict__ dst_hc, int32_t hc) {
  const int m = blockIdx.y;
  if (m >= M) return;
  const int tid = blockIdx.x * 256 + threadIdx.x;
  if (tid >= cols) return;
  const int32_t tok = d_toks[m];
  float v = 0.0f;
  if (tok >= 0) {
    const uint8_t* row = w_ptr + static_cast<size_t>(tok) * row_bytes;
    if (qtype == GGML_F32) {
      v = reinterpret_cast<const float*>(row)[tid];
    } else if (qtype == GGML_IQ4_XS) {
      const int b = tid >> 8, rem = tid & 255, ib = rem >> 5, j = rem & 31;
      const uint8_t* bp = row + b * 136;
      const float d = fp16_bits_to_fp32(ldg_u16(bp));
      const uint16_t scales_h = ldg_u16(bp + 2);
      const int ls = ((__ldg(bp + 4 + (ib >> 1)) >> (4 * (ib & 1))) & 0x0Fu) | (((scales_h >> (2 * ib)) & 3u) << 4);
      const float dl = d * static_cast<float>(ls - 32);
      const uint8_t byte = __ldg(bp + 8 + ib * 16 + (j & 15));
      v = dl * static_cast<float>(__ldg(d_kvalues_iq4nl + ((j < 16) ? (byte & 0x0Fu) : (byte >> 4))));
    } else if (qtype == GGML_Q8_0) {
      const int b = tid >> 5, j = tid & 31;
      const uint8_t* bp = row + b * 34;
      v = fp16_bits_to_fp32(ldg_u16(bp)) * static_cast<float>(__ldg(reinterpret_cast<const int8_t*>(bp + 2) + j));
    } else if (qtype == GGML_Q6_K) {
      const int b = tid >> 8, rem = tid & 255, h = rem >> 7, r128 = rem & 127, qslot = r128 >> 5, l = r128 & 31, is_hi = l >> 4;
      const uint8_t* bp = row + b * 210;
      const uint8_t hb = __ldg(bp + 128 + 32 * h + l);
      const uint8_t lb = __ldg(bp + 64 * h + (qslot & 1) * 32 + l);
      const int low4 = (qslot < 2) ? (lb & 0x0Fu) : (lb >> 4);
      const int hi2 = (hb >> (2 * qslot)) & 3u;
      const int q = (low4 | (hi2 << 4)) - 32;
      const int8_t sc = __ldg(reinterpret_cast<const int8_t*>(bp + 192) + 8 * h + is_hi + 2 * qslot);
      v = fp16_bits_to_fp32(ldg_u16(bp + 208)) * static_cast<float>(sc) * static_cast<float>(q);
    } else if (qtype == GGML_IQ4_NL) {
      const int b = tid >> 5, j = tid & 31;
      const uint8_t* bp = row + b * 18;
      const uint8_t byte = __ldg(bp + 2 + (j & 15));
      v = fp16_bits_to_fp32(ldg_u16(bp)) * static_cast<float>(__ldg(d_kvalues_iq4nl + ((j < 16) ? (byte & 0x0Fu) : (byte >> 4))));
    } else if (qtype == GGML_F16) {
      v = fp16_bits_to_fp32(ldg_u16(row + tid * 2));
    } else if (qtype == GGML_BF16) {
      v = bf16_bits_to_fp32(ldg_u16(row + tid * 2));
    } else if (qtype == GGML_NVFP4) {
      const int b16 = tid >> 4;
      const uint8_t byte = __ldg(row + (tid >> 1));
      const uint8_t nib = (tid & 1) ? (byte >> 4) : (byte & 0x0Fu);
      const float sc = fp8_e4m3_to_fp32(__ldg(row + nvfp4_scale_off(cols) + b16));
      const float s2 = __ldg(reinterpret_cast<const float*>(row + nvfp4_s2_off(cols)));
      v = e2m1_nibble_to_fp32(nib) * sc * s2;
    }
  }
  if (dst_emb) dst_emb[static_cast<size_t>(m) * cols + tid] = v;
  if (dst_hc) {
    for (int s = 0; s < hc; ++s) dst_hc[static_cast<size_t>(m) * (hc * cols) + s * cols + tid] = v;
  }
}

// =============================================================================
// cuBLAS FP16 Tensor Core Batched Prefill Support (M >= 8)
// =============================================================================

#ifdef STRATA_HIP_AMD
// Strix Halo 128 GiB: 208 MiB scratch supports FP8 FlashPrefill i4qk staging all the way to 262K ctx!
static constexpr size_t kMaxFp16WeightElems = 104ULL * 1024ULL * 1024ULL;
#else
static constexpr size_t kMaxFp16WeightElems = 36ULL * 1024ULL * 1024ULL;  // 72 MB scratch (> 12288*2560 = 31.5M)
#endif

__global__ __launch_bounds__(256)
void k_f32_to_fp16(const float* __restrict__ src, __half* __restrict__ dst, int64_t n) {
  const int64_t i4 = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  const int64_t n4 = n >> 2;
  if (i4 < n4) {
    const float4 v = __ldg(reinterpret_cast<const float4*>(src) + i4);
    __half2* d2 = reinterpret_cast<__half2*>(dst) + (i4 << 1);
    d2[0] = __floats2half2_rn(v.x, v.y);
    d2[1] = __floats2half2_rn(v.z, v.w);
  }
}

__global__ __launch_bounds__(256)
void k_f32_to_bf16(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int64_t n) {
  const int64_t i4 = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  const int64_t n4 = n >> 2;
  if (i4 < n4) {
    const float4 v = __ldg(reinterpret_cast<const float4*>(src) + i4);
    __nv_bfloat162* d2 = reinterpret_cast<__nv_bfloat162*>(dst) + (i4 << 1);
    d2[0] = __floats2bfloat162_rn(v.x, v.y);
    d2[1] = __floats2bfloat162_rn(v.z, v.w);
  }
}

template <int32_t QT>
__global__ __launch_bounds__(256)
void k_dequant_mat_to_fp16(const uint8_t* __restrict__ src, int32_t rows, int32_t cols, int32_t rb, __half* __restrict__ dst) {
  const int r = blockIdx.y;
  const int c = blockIdx.x * 256 + threadIdx.x;
  if (r >= rows || c >= cols) return;
  const uint8_t* row = src + static_cast<size_t>(r) * rb;
  float v = 0.0f;
  if constexpr (QT == GGML_Q8_0) {
    const int b = c >> 5, j = c & 31;
    const uint8_t* bp = row + b * 34;
    v = fp16_bits_to_fp32(ldg_u16(bp)) * static_cast<float>(__ldg(reinterpret_cast<const int8_t*>(bp + 2) + j));
  } else if constexpr (QT == GGML_Q6_K) {
    const int b = c >> 8, rem = c & 255, h = rem >> 7, r128 = rem & 127, qslot = r128 >> 5, l = r128 & 31, is_hi = l >> 4;
    const uint8_t* bp = row + b * 210;
    const uint8_t hb = __ldg(bp + 128 + 32 * h + l);
    const uint8_t lb = __ldg(bp + 64 * h + (qslot & 1) * 32 + l);
    const int low4 = (qslot < 2) ? (lb & 0x0Fu) : (lb >> 4);
    const int hi2 = (hb >> (2 * qslot)) & 3u;
    const int q = (low4 | (hi2 << 4)) - 32;
    const int8_t sc = __ldg(reinterpret_cast<const int8_t*>(bp + 192) + 8 * h + is_hi + 2 * qslot);
    v = fp16_bits_to_fp32(ldg_u16(bp + 208)) * static_cast<float>(sc) * static_cast<float>(q);
  } else if constexpr (QT == GGML_F32) {
    v = __ldg(reinterpret_cast<const float*>(row) + c);
  } else if constexpr (QT == GGML_F16) {
    v = fp16_bits_to_fp32(ldg_u16(row + c * 2));
  } else if constexpr (QT == GGML_BF16) {
    v = bf16_bits_to_fp32(ldg_u16(row + c * 2));
  } else if constexpr (QT == GGML_IQ4_XS) {
    const int b = c >> 8, rem = c & 255, ib = rem >> 5, j = rem & 31;
    const uint8_t* bp = row + b * 136;
    const float d = fp16_bits_to_fp32(ldg_u16(bp));
    const uint16_t sh = ldg_u16(bp + 2);
    const int ls = ((__ldg(bp + 4 + (ib >> 1)) >> (4 * (ib & 1))) & 0x0Fu) | (((sh >> (2 * ib)) & 3u) << 4);
    const uint8_t byte = __ldg(bp + 8 + ib * 16 + (j & 15));
    v = d * static_cast<float>(ls - 32) * static_cast<float>(__ldg(d_kvalues_iq4nl + ((j < 16) ? (byte & 0x0Fu) : (byte >> 4))));
  } else if constexpr (QT == GGML_Q5_0) {
    const int b = c >> 5, j = c & 31;
    const uint8_t* bp = row + b * 22;
    const float d = fp16_bits_to_fp32(ldg_u16(bp));
    const uint32_t qh = ldg_u32(bp + 2);
    const uint8_t byte = __ldg(bp + 6 + (j & 15));
    const int nib = (j < 16) ? (byte & 0x0Fu) : (byte >> 4);
    const int hb = ((qh >> j) & 1u) << 4;
    v = d * static_cast<float>((nib | hb) - 16);
  } else if constexpr (QT == GGML_IQ3_S) {
    const int b = c >> 8, rem = c & 255, ib = rem >> 5, r32 = rem & 31, l = r32 >> 3, j8 = r32 & 7;
    const uint8_t* bp = row + b * 110;
    const float d = fp16_bits_to_fp32(ldg_u16(bp));
    const uint8_t sc_b = __ldg(bp + 106 + (ib >> 1));
    const int sc = (ib & 1) ? (sc_b >> 4) : (sc_b & 0x0Fu);
    const uint32_t qh_b = __ldg(bp + 66 + ib);
    const int half4 = j8 >> 2;
    const uint32_t qb = __ldg(bp + 2 + (ib << 3) + (l << 1) + half4);
    const uint32_t idx = qb | ((qh_b << (8 - 2 * l - half4)) & 0x100u);
    const uint32_t g = __ldg(d_iq3s_grid + idx);
    const uint8_t gv = static_cast<uint8_t>((g >> ((j8 & 3) << 3)) & 0xFFu);
    const uint8_t sg = __ldg(bp + 74 + (ib << 2) + l);
    v = d * static_cast<float>(1 + 2 * sc) * static_cast<float>(gv) * (((sg >> j8) & 1u) ? -1.0f : 1.0f);
  } else if constexpr (QT == GGML_NVFP4) {
    const int b16 = c >> 4;
    const uint8_t byte = __ldg(row + (c >> 1));
    const uint8_t nib = (c & 1) ? (byte >> 4) : (byte & 0x0Fu);
    const float sc = fp8_e4m3_to_fp32(__ldg(row + nvfp4_scale_off(cols) + b16));
    const float s2 = __ldg(reinterpret_cast<const float*>(row + nvfp4_s2_off(cols)));
    v = e2m1_nibble_to_fp32(nib) * sc * s2;
  } else if constexpr (QT == GGML_Q8_P) {
    const int b = c >> 5;
    const float d = fp16_bits_to_fp32(__ldg(reinterpret_cast<const uint16_t*>(row + q8p_scale_off(cols)) + b));
    v = d * static_cast<float>(__ldg(reinterpret_cast<const int8_t*>(row) + c));
  }
  dst[static_cast<size_t>(r) * cols + c] = __float2half(v);
}

// Fast Warp-Coalesced Q6_K -> FP16 dequant (1 warp = 1 full 256-elem Q6_K block -> 5x faster!)
__global__ __launch_bounds__(256)
void k_dequant_q6k_to_fp16_fast(const uint8_t* __restrict__ src, int32_t rows, int32_t cols, int32_t rb, __half* __restrict__ dst) {
  const int r = blockIdx.y;
  const int nb = cols >> 8;
  const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int b = blockIdx.x * 8 + wid;
  if (r >= rows || b >= nb) return;

  const uint8_t* bp = src + static_cast<size_t>(r) * rb + b * 210;
  float d = 0.0f;
  if (lane == 0) d = fp16_bits_to_fp32(ldg_u16(bp + 208));
  d = __shfl_sync(0xFFFFFFFFu, d, 0);

  const int h = lane >> 4;
  const int pair = (lane >> 3) & 1;
  const int l = (lane & 7) << 2;
  const int is_hi = l >> 4;
  const uint32_t ql4 = ldg_u32(bp + (lane << 2));
  const uint32_t qh4 = ldg_u32(bp + 128 + (h << 5) + l);
  const float dsc0 = d * static_cast<float>(__ldg(reinterpret_cast<const int8_t*>(bp + 192 + (h << 3) + (pair << 1) + is_hi)));
  const float dsc2 = d * static_cast<float>(__ldg(reinterpret_cast<const int8_t*>(bp + 192 + (h << 3) + ((pair + 2) << 1) + is_hi)));
  const int hsh0 = pair << 1, hsh2 = (pair + 2) << 1;
  const uint32_t w0 = __vsub4((ql4 & 0x0F0F0F0Fu) | (((qh4 >> hsh0) & 0x03030303u) << 4), 0x20202020u);
  const uint32_t w2 = __vsub4(((ql4 >> 4) & 0x0F0F0F0Fu) | (((qh4 >> hsh2) & 0x03030303u) << 4), 0x20202020u);

  const size_t row_off = static_cast<size_t>(r) * cols;
  const int e0 = (b << 8) + (h << 7) + (pair << 5) + l;
  const int e2 = e0 + 64;
  __half2* d0 = reinterpret_cast<__half2*>(dst + row_off + e0);
  __half2* d2 = reinterpret_cast<__half2*>(dst + row_off + e2);
  d0[0] = __floats2half2_rn(static_cast<float>(static_cast<int8_t>(w0)) * dsc0,
                            static_cast<float>(static_cast<int8_t>(w0 >> 8)) * dsc0);
  d0[1] = __floats2half2_rn(static_cast<float>(static_cast<int8_t>(w0 >> 16)) * dsc0,
                            static_cast<float>(static_cast<int8_t>(w0 >> 24)) * dsc0);
  d2[0] = __floats2half2_rn(static_cast<float>(static_cast<int8_t>(w2)) * dsc2,
                            static_cast<float>(static_cast<int8_t>(w2 >> 8)) * dsc2);
  d2[1] = __floats2half2_rn(static_cast<float>(static_cast<int8_t>(w2 >> 16)) * dsc2,
                            static_cast<float>(static_cast<int8_t>(w2 >> 24)) * dsc2);
}

// Fast Vectorized Half-Warp Q8_0 -> FP16 dequant (16 thr = 1 block, half2 stores -> 2x faster!)
__global__ __launch_bounds__(256)
void k_dequant_q8_0_to_fp16_fast(const uint8_t* __restrict__ src, int32_t rows, int32_t cols, int32_t rb, __half* __restrict__ dst) {
  const int r = blockIdx.y;
  const int nb = cols >> 5;
  const int sub = threadIdx.x >> 4;
  const int l16 = threadIdx.x & 15;
  const int b = blockIdx.x * 16 + sub;
  if (r >= rows || b >= nb) return;
  const uint8_t* bp = src + static_cast<size_t>(r) * rb + b * 34;
  const float d = fp16_bits_to_fp32(ldg_u16(bp));
  const uint16_t q2 = ldg_u16(bp + 2 + (l16 << 1));
  const float v0 = d * static_cast<float>(static_cast<int8_t>(q2 & 0xFFu));
  const float v1 = d * static_cast<float>(static_cast<int8_t>(q2 >> 8));
  reinterpret_cast<__half2*>(dst + static_cast<size_t>(r) * cols + (b << 5))[l16] = __floats2half2_rn(v0, v1);
}

// Fast Vectorized Half-Warp Q8_P -> FP16 dequant (16 thr = 1 32-elem planar block, half2 stores -> ~230 GB/s!)
__global__ __launch_bounds__(256)
void k_dequant_q8p_to_fp16_fast(const uint8_t* __restrict__ src, int32_t rows, int32_t cols, int32_t rb, __half* __restrict__ dst) {
  const int r = blockIdx.y;
  const int nb = cols >> 5;
  const int sub = threadIdx.x >> 4;
  const int l16 = threadIdx.x & 15;
  const int b = blockIdx.x * 16 + sub;
  if (r >= rows || b >= nb) return;
  const uint8_t* row = src + static_cast<size_t>(r) * rb;
  const float d = fp16_bits_to_fp32(ldg_u16(row + q8p_scale_off(cols) + (b << 1)));
  const uint16_t q2 = ldg_u16(row + (b << 5) + (l16 << 1));
  const float v0 = d * static_cast<float>(static_cast<int8_t>(q2 & 0xFFu));
  const float v1 = d * static_cast<float>(static_cast<int8_t>(q2 >> 8));
  reinterpret_cast<__half2*>(dst + static_cast<size_t>(r) * cols + (b << 5))[l16] = __floats2half2_rn(v0, v1);
}

__global__ void k_quant_nvfp4_mat(const float* __restrict__ src, NVFP4Mat dst, int32_t cols, int32_t M);
template <int MIXED_MODE = 1>
__global__ void k_hc_gate_collapse_f16_nvfp4(
    const __half* __restrict__ xn_h, const __half* __restrict__ gate_h,
    float* __restrict__ mixed, NVFP4Mat nv_out,
    int32_t hidden, int32_t hc, int32_t mc,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    __nv_bfloat16* __restrict__ mixed_bf16 = nullptr,
    const float* __restrict__ shexp_gate_w = nullptr,
    float* __restrict__ shexp_gate_out = nullptr);

static inline int32_t strata_hc_up_chunk() {
  static int32_t cached = -1;
  if (cached < 0) {
#ifdef STRATA_HIP_AMD
    int32_t v = 1024;  // 1024 x 10240 x 2B = 20 MiB <= 32 MiB Strix Halo MALL (2x fewer launches!)
#else
    int32_t v = 512;
#endif
    if (const char* ev = getenv("STRATA_HC_UP_CHUNK")) {
      const int32_t p = atoi(ev);
      if (p >= 128 && p <= 4096) v = p;
    }
    cached = v;
  }
  return cached;
}

static inline bool strata_v125_moe_nv_s2_explicit() {
  static const bool set = []() {
    if (const char* ev = getenv("STRATA_V125_MOE_NV_S2")) {
      const float p = static_cast<float>(atof(ev));
      return (p > 1e-4f && p <= 16.0f);
    }
    return false;
  }();
  return set;
}

static inline float strata_v125_moe_nv_s2() {
  static float cached = -1.0f;
  if (cached < 0.0f) {
    float v = 0.125f;
    if (const char* ev = getenv("STRATA_V125_MOE_NV_S2")) {
      const float p = static_cast<float>(atof(ev));
      if (p > 1e-4f && p <= 16.0f) v = p;
    }
    cached = v;
  }
  return cached;
}

static inline bool strata_v125_mixed_nv_s2_explicit() {
  static const bool set = []() {
    if (const char* ev = getenv("STRATA_V125_MIXED_NV_S2")) {
      const float p = static_cast<float>(atof(ev));
      return (p > 1e-4f && p <= 16.0f);
    }
    return false;
  }();
  return set;
}

static inline float strata_v125_mixed_nv_s2() {
  static float cached = -1.0f;
  if (cached < 0.0f) {
    float v = 0.0625f;
    if (const char* ev = getenv("STRATA_V125_MIXED_NV_S2")) {
      const float p = static_cast<float>(atof(ev));
      if (p > 1e-4f && p <= 16.0f) v = p;
    }
    cached = v;
  }
  return cached;
}

// L2-Tiled cuBLAS FP16 HC_DOWN + HC_INJECT for M >= 256 prefill (supports zero-conversion direct FP16 d_xn!)
static inline bool dispatch_hc_down_inject_q8p_cublas(
    cublasHandle_t cublas, const RawMatrixDesc& w_down, const RawMatrixDesc* w_inj,
    const float* x_f32, int32_t M, float* y_lo, float* y_inj, float inv_hc,
    __half* d_fp16_w, __half* d_fp16_x, cudaStream_t stream, bool x_is_fp16 = false) {
  if (!cublas || !d_fp16_w || !d_fp16_x || !x_f32 || w_down.qtype != GGML_Q8_P || (w_down.cols & 31) != 0) return false;
  const size_t n_dn = static_cast<size_t>(w_down.rows) * w_down.cols;
  const size_t n_in = w_inj ? (static_cast<size_t>(w_inj->rows) * w_inj->cols) : 0u;
  if (n_dn + n_in > kMaxFp16WeightElems) return false;
  {
    dim3 g(((w_down.cols >> 5) + 15) / 16, w_down.rows);
    k_dequant_q8p_to_fp16_fast<<<g, 256, 0, stream>>>(w_down.ptr, w_down.rows, w_down.cols, w_down.row_bytes, d_fp16_w);
  }
  __half* d_inj_w = d_fp16_w + n_dn;
  if (w_inj && w_inj->rows > 0) {
    dim3 g((w_inj->cols + 255) / 256, w_inj->rows);
    if (w_inj->qtype == GGML_BF16) {
      k_dequant_mat_to_fp16<GGML_BF16><<<g, 256, 0, stream>>>(w_inj->ptr, w_inj->rows, w_inj->cols, w_inj->row_bytes, d_inj_w);
    } else if (w_inj->qtype == GGML_F32) {
      k_dequant_mat_to_fp16<GGML_F32><<<g, 256, 0, stream>>>(w_inj->ptr, w_inj->rows, w_inj->cols, w_inj->row_bytes, d_inj_w);
    } else {
      return false;
    }
  }
  const float alpha = inv_hc;
  const float beta = 0.0f;
  if (x_is_fp16) {
    // Zero-conversion direct FP16 d_xn (eliminates 51.8 ms k_f32_to_fp16 + halves d_xn DRAM!)
    const __half* x_h = reinterpret_cast<const __half*>(x_f32);
    cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        w_down.rows, M, w_down.cols,
        &alpha,
        d_fp16_w, CUDA_R_16F, w_down.cols,
        x_h, CUDA_R_16F, w_down.cols,
        &beta,
        y_lo, CUDA_R_32F, w_down.rows,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (w_inj && w_inj->rows > 0) {
      cublasGemmEx(
          cublas, CUBLAS_OP_T, CUBLAS_OP_N,
          w_inj->rows, M, w_inj->cols,
          &alpha,
          d_inj_w, CUDA_R_16F, w_inj->cols,
          x_h, CUDA_R_16F, w_inj->cols,
          &beta,
          y_inj, CUDA_R_32F, w_inj->rows,
          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }
    return true;
  }
  // 512-token chunks: 10.5 MB FP16 x + 6.6 MB FP16 weights = 17.1 MB < 24 MB L2 cache (zero DRAM write-back!)
  constexpr int32_t kChunk = 512;
  for (int32_t m0 = 0; m0 < M; m0 += kChunk) {
    const int32_t mc = (M - m0 < kChunk) ? (M - m0) : kChunk;
    const int64_t n_x = static_cast<int64_t>(mc) * w_down.cols;
    k_f32_to_fp16<<<((n_x >> 2) + 255) / 256, 256, 0, stream>>>(
        x_f32 + static_cast<size_t>(m0) * w_down.cols, d_fp16_x, n_x);
    cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        w_down.rows, mc, w_down.cols,
        &alpha,
        d_fp16_w, CUDA_R_16F, w_down.cols,
        d_fp16_x, CUDA_R_16F, w_down.cols,
        &beta,
        y_lo + static_cast<size_t>(m0) * w_down.rows, CUDA_R_32F, w_down.rows,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (w_inj && w_inj->rows > 0) {
      cublasGemmEx(
          cublas, CUBLAS_OP_T, CUBLAS_OP_N,
          w_inj->rows, mc, w_inj->cols,
          &alpha,
          d_inj_w, CUDA_R_16F, w_inj->cols,
          d_fp16_x, CUDA_R_16F, w_inj->cols,
          &beta,
          y_inj + static_cast<size_t>(m0) * w_inj->rows, CUDA_R_32F, w_inj->rows,
          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }
  }
  return true;
}

// =============================================================================
// Wave V13.4 Native FP8 (E4M3) HC Prefill Pipeline (M >= 256 on Blackwell sm_121a)
//   - Q8_P -> FP8 per-row dequant in 1 pass using Q8_P block scales (0.025 ms)
//   - cublasLtMatmul FP8 E4M3xE4M3 -> FP32 at ~100 TFLOPS (1.69x faster than FP16!)
//   - Fused scale + NeuTR SiLU + per-token FP8 quant of HC_LO
//   - 0 MiB extra permanent VRAM (reuses d_fp16_w & d_fp16_x scratch!)
// =============================================================================
__global__ __launch_bounds__(256)
void k_dequant_q8p_to_fp8_per_row(
    const uint8_t* __restrict__ src, int32_t rows, int32_t cols, int32_t rb,
    uint8_t* __restrict__ dst_f8, float* __restrict__ dst_sc, float fp8_max = 448.0f) {
  const int r = static_cast<int>(blockIdx.x);
  if (r >= rows) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int nb = cols >> 5;
  const uint8_t* row = src + static_cast<size_t>(r) * rb;
  const uint16_t* sc_p = reinterpret_cast<const uint16_t*>(row + q8p_scale_off(cols));

  // Pass 1: exact row amax from Q8_P block scales (nb <= 320 FP16s = 640B/row!)
  float amax = 0.0f;
  for (int b = tid; b < nb; b += 256) {
    amax = fmaxf(amax, fabsf(fp16_bits_to_fp32(__ldg(sc_p + b))));
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
  __shared__ float s_max[8];
  if (lane == 0) s_max[wid] = amax;
  __syncthreads();
  if (wid == 0) {
    float v = (lane < 8) ? s_max[lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    if (lane == 0) s_max[0] = v * 127.0f;
  }
  __syncthreads();

  const float row_amax = s_max[0];
  const float inv_wsc = (row_amax > 1e-12f) ? (fp8_max / row_amax) : 0.0f;
  if (tid == 0) dst_sc[r] = (row_amax > 1e-12f) ? (row_amax / fp8_max) : 1.0f;

  // Pass 2: vectorized 4-byte int8 -> 4-byte FP8 E4M3 write (128B coalesced!)
  const int n4 = cols >> 2;
  const uint32_t* q4_p = reinterpret_cast<const uint32_t*>(row);
  uint32_t* d4_p = reinterpret_cast<uint32_t*>(dst_f8 + static_cast<size_t>(r) * cols);
  for (int i4 = tid; i4 < n4; i4 += 256) {
    const int b = i4 >> 3;
    const float mul = fp16_bits_to_fp32(__ldg(sc_p + b)) * inv_wsc;
    const uint32_t q4 = __ldg(q4_p + i4);
    const float v0 = static_cast<float>(static_cast<int8_t>(q4 & 0xFFu)) * mul;
    const float v1 = static_cast<float>(static_cast<int8_t>((q4 >> 8) & 0xFFu)) * mul;
    const float v2 = static_cast<float>(static_cast<int8_t>((q4 >> 16) & 0xFFu)) * mul;
    const float v3 = static_cast<float>(static_cast<int8_t>((q4 >> 24) & 0xFFu)) * mul;
    d4_p[i4] = static_cast<uint32_t>(ggml_f32x2_to_e4m3x2(v0, v1)) |
               (static_cast<uint32_t>(ggml_f32x2_to_e4m3x2(v2, v3)) << 16);
  }
}

// Warp-per-row Q8_P -> FP8 E4M3 dequant for narrow matrices (w_up: 10240x320 -> 8 rows/CTA, 3.75x faster!)
__global__ __launch_bounds__(256)
void k_dequant_q8p_to_fp8_warp_row(
    const uint8_t* __restrict__ src, int32_t rows, int32_t cols, int32_t rb,
    uint8_t* __restrict__ dst_f8, float* __restrict__ dst_sc, float fp8_max = 448.0f) {
  const int wid = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int r = static_cast<int>(blockIdx.x) * 8 + wid;
  if (r >= rows) return;
  const int nb = cols >> 5;
  const uint8_t* row = src + static_cast<size_t>(r) * rb;
  const uint16_t* sc_p = reinterpret_cast<const uint16_t*>(row + q8p_scale_off(cols));

  float amax = 0.0f;
  for (int b = lane; b < nb; b += 32) {
    amax = fmaxf(amax, fabsf(fp16_bits_to_fp32(__ldg(sc_p + b))));
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
  const float row_amax = amax * 127.0f;
  const float inv_wsc = (row_amax > 1e-12f) ? (fp8_max / row_amax) : 0.0f;
  if (lane == 0) dst_sc[r] = (row_amax > 1e-12f) ? (row_amax / fp8_max) : 1.0f;

  const int n4 = cols >> 2;
  const uint32_t* q4_p = reinterpret_cast<const uint32_t*>(row);
  uint32_t* d4_p = reinterpret_cast<uint32_t*>(dst_f8 + static_cast<size_t>(r) * cols);
  for (int i4 = lane; i4 < n4; i4 += 32) {
    const int b = i4 >> 3;
    const float mul = fp16_bits_to_fp32(__ldg(sc_p + b)) * inv_wsc;
    const uint32_t q4 = __ldg(q4_p + i4);
    const float v0 = static_cast<float>(static_cast<int8_t>(q4 & 0xFFu)) * mul;
    const float v1 = static_cast<float>(static_cast<int8_t>((q4 >> 8) & 0xFFu)) * mul;
    const float v2 = static_cast<float>(static_cast<int8_t>((q4 >> 16) & 0xFFu)) * mul;
    const float v3 = static_cast<float>(static_cast<int8_t>((q4 >> 24) & 0xFFu)) * mul;
    d4_p[i4] = static_cast<uint32_t>(ggml_f32x2_to_e4m3x2(v0, v1)) |
               (static_cast<uint32_t>(ggml_f32x2_to_e4m3x2(v2, v3)) << 16);
  }
}

// Tiny fallback for layer-0 (w_inj != nullptr, 4 rows) reading FP8 d_xn directly
__global__ __launch_bounds__(256)
void k_hc_inject_from_fp8_xn(
    const uint8_t* __restrict__ w_inj_ptr, int32_t w_qtype, int32_t inj_rows, int32_t cols, int32_t w_rb,
    const uint8_t* __restrict__ xn_f8, int32_t M, float* __restrict__ y_inj, float scale_mul) {
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int n4 = cols >> 2;
  const uint32_t* x4 = reinterpret_cast<const uint32_t*>(xn_f8 + static_cast<size_t>(m) * cols);
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int i4 = tid; i4 < n4; i4 += 256) {
    const uint32_t xu = __ldg(x4 + i4);
    const float2 x01 = ggml_e4m3x2_to_f32x2(static_cast<uint16_t>(xu & 0xFFFFu), 1.0f);
    const float2 x23 = ggml_e4m3x2_to_f32x2(static_cast<uint16_t>(xu >> 16),     1.0f);
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      if (r < inj_rows) {
        if (w_qtype == GGML_BF16) {
          const uint2 wu = __ldg(reinterpret_cast<const uint2*>(w_inj_ptr + static_cast<size_t>(r) * w_rb) + i4);
          const float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.x));
          const float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.y));
          acc[r] = fmaf(x01.x, w01.x, fmaf(x01.y, w01.y, fmaf(x23.x, w23.x, fmaf(x23.y, w23.y, acc[r]))));
        } else {
          const float4 wv = __ldg(reinterpret_cast<const float4*>(w_inj_ptr + static_cast<size_t>(r) * w_rb) + i4);
          acc[r] = fmaf(x01.x, wv.x, fmaf(x01.y, wv.y, fmaf(x23.x, wv.z, fmaf(x23.y, wv.w, acc[r]))));
        }
      }
    }
  }
  __shared__ float s_acc[4][8];
  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    float v = warp_reduce_sum(acc[r]);
    if (lane == 0) s_acc[r][wid] = v;
  }
  __syncthreads();
  if (tid < inj_rows) {
    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_acc[tid][w];
    y_inj[static_cast<size_t>(m) * inj_rows + tid] = tot * scale_mul;
  }
}

// Fused per-row weight-scale dequant + NeuTR SiLU + per-token FP8 E4M3 quant of HC_LO [M, cols] (cols <= 512, 1 warp/row!)
__global__ __launch_bounds__(256)
void k_hc_lo_scale_silu_fp8(
    const float* __restrict__ raw_lo,       // [M, cols] from cublasLtMatmul(W_f8^T @ X_f8)
    const float* __restrict__ w_down_sc,    // [cols] per-row FP8 weight scale
    uint8_t* __restrict__ lo_f8,            // [M, cols] FP8 E4M3 output
    float* __restrict__ lo_sc,              // [M] per-token FP8 scale
    int32_t cols, int32_t M, float xn_inv_hc,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl, int32_t ch,
    const __nv_bfloat16* __restrict__ raw_lo_bf = nullptr,
    float fp8_max = 448.0f) {
  __shared__ float s_vals[8][512];  // 16 KiB, 1 row/warp, 0 bank conflicts, 0 sync needed, 0 B local stack
  const int wid = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int m = static_cast<int>(blockIdx.x) * 8 + wid;
  float ex = 0.0f, tl = 0.0f;
  if (m < M) {
    const float* src = raw_lo ? (raw_lo + static_cast<size_t>(m) * cols) : nullptr;
    const __nv_bfloat16* src_bf = raw_lo_bf ? (raw_lo_bf + static_cast<size_t>(m) * cols) : nullptr;
    uint8_t* dst = lo_f8 + static_cast<size_t>(m) * cols;
    float* w_vals = s_vals[wid];
    float amax = 0.0f;
    for (int c = lane; c < cols; c += 32) {
      const float rv = src_bf ? __bfloat162float(__ldg(src_bf + c)) : __ldg(src + c);
      const float x = rv * (__ldg(w_down_sc + c) * xn_inv_hc);
      const float v = eval_silu(is_neutr, tbl, x, &ex, &tl);
      if (c < 512) w_vals[c] = v;
      amax = fmaxf(amax, fabsf(v));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const float sc = (amax > 1e-12f) ? (amax / fp8_max) : 1.0f;
    const float inv_sc = (amax > 1e-12f) ? (fp8_max / amax) : 0.0f;
    if (lane == 0) lo_sc[m] = sc;
    for (int c = lane; c < cols; c += 32) {
      const float v = (c < 512) ? w_vals[c] : 0.0f;
      const uint16_t p = ggml_f32x2_to_e4m3x2(v * inv_sc, 0.0f);
      dst[c] = static_cast<uint8_t>(p & 0xFFu);
    }
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, ch);
}

static inline bool dispatch_hc_down_inject_q8p_fp8_lt(
    cublasLtHandle_t lt, void* d_lt_ws, size_t lt_ws_bytes,
    const RawMatrixDesc& w_down, const RawMatrixDesc* w_inj,
    const uint8_t* xn_f8, int32_t M, float* y_lo, float* y_inj, float inv_hc,
    __half* d_fp16_w, __half* d_fp16_x, cudaStream_t stream,
    int32_t is_neutr, FastSplineTables tbl, float* d_ex, float* d_tl,
    uint8_t** out_lo_f8, float** out_lo_sc) {
  if (!lt || !d_lt_ws || !d_fp16_w || !d_fp16_x || !xn_f8 || !y_lo) return false;
  if ((w_down.qtype != GGML_Q8_P && w_down.qtype != GGML_FP8_MMA) || (w_down.cols & 31) != 0 || (w_down.rows & 15) != 0 || w_down.rows > 512) return false;
  const int32_t M_pad = (M + 15) & ~15;
  if (M_pad <= 0) return false;
  if (M_pad > M) {
    cudaMemsetAsync(const_cast<uint8_t*>(xn_f8) + static_cast<size_t>(M) * static_cast<size_t>(w_down.cols),
                    0, static_cast<size_t>(M_pad - M) * static_cast<size_t>(w_down.cols), stream);
  }
  if (w_inj && w_inj->rows > 0 && (w_inj->rows > 4 || (w_inj->qtype != GGML_BF16 && w_inj->qtype != GGML_F32))) return false;
  const size_t w_f8_bytes = (static_cast<size_t>(w_down.rows) * w_down.cols + 255u) & ~size_t(255u);
  const size_t w_sc_bytes = static_cast<size_t>(w_down.rows) * sizeof(float);
  if (w_f8_bytes + w_sc_bytes > kMaxFp16WeightElems * sizeof(__half)) return false;

  uint8_t* d_wdn_f8 = reinterpret_cast<uint8_t*>(d_fp16_w);
  float*   d_wdn_sc = reinterpret_cast<float*>(d_wdn_f8 + w_f8_bytes);
  if (w_down.qtype == GGML_FP8_MMA) {
    k_dequant_fp8_mma_to_fp8_row<<<dim3(w_down.rows >> 4, ((w_down.cols >> 5) + 7) >> 3), 256, 0, stream>>>(
        w_down.ptr, d_wdn_f8, d_wdn_sc, w_down.rows, w_down.cols);
  } else {
    k_dequant_q8p_to_fp8_per_row<<<w_down.rows, 256, 0, stream>>>(
        w_down.ptr, w_down.rows, w_down.cols, w_down.row_bytes, d_wdn_f8, d_wdn_sc);
  }

  // Small host-side cache of autotuned cublasLtMatmulAlgo_t keyed by (rows, M, cols) -> <1 us CPU overhead!
  struct Fp8LtCacheEntry {
    int32_t rows = 0, M = 0, cols = 0;
    cublasLtMatmulAlgo_t algo{};
    bool valid = false;
  };
  static Fp8LtCacheEntry s_cache[8];
  static int s_next_slot = 0;

  cublasLtMatmulDesc_t desc = nullptr;
  cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr;
  __nv_bfloat16* y_lo_bf = reinterpret_cast<__nv_bfloat16*>(y_lo);
  bool ok = false;
  do {
    if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) break;
    const cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    if (cublasLtMatrixLayoutCreate(&layA, CUDA_R_8F_E4M3, w_down.cols, w_down.rows, w_down.cols) != CUBLAS_STATUS_SUCCESS) break;
    if (cublasLtMatrixLayoutCreate(&layB, CUDA_R_8F_E4M3, w_down.cols, M_pad, w_down.cols) != CUBLAS_STATUS_SUCCESS) break;
    if (cublasLtMatrixLayoutCreate(&layC, CUDA_R_16BF, w_down.rows, M_pad, w_down.rows) != CUBLAS_STATUS_SUCCESS) break;

    cublasLtMatmulAlgo_t algo{};
    bool found = false;
    for (int i = 0; i < 8; ++i) {
      if (s_cache[i].valid && s_cache[i].rows == w_down.rows && s_cache[i].M == M_pad && s_cache[i].cols == w_down.cols) {
        algo = s_cache[i].algo;
        found = true;
        break;
      }
    }
    const float alpha = 1.0f, beta = 0.0f;
    if (!found) {
      cublasLtMatmulPreference_t pref = nullptr;
      if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) break;
      cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &lt_ws_bytes, sizeof(lt_ws_bytes));
      cublasLtMatmulHeuristicResult_t heurs[8]{};
      int n_ret = 0;
      const cublasStatus_t st_h = cublasLtMatmulAlgoGetHeuristic(lt, desc, layA, layB, layC, layC, pref, 8, heurs, &n_ret);
      cublasLtMatmulPreferenceDestroy(pref);
      if (st_h != CUBLAS_STATUS_SUCCESS || n_ret <= 0) break;
      int best_i = 0;
      cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
      if (n_ret > 1 && cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st == cudaStreamCaptureStatusNone) {
        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        if (cudaEventCreate(&ev0) == cudaSuccess && cudaEventCreate(&ev1) == cudaSuccess) {
          float best_ms = 1e9f;
          for (int i = 0; i < n_ret; ++i) {
            if (cublasLtMatmul(lt, desc, &alpha, d_wdn_f8, layA, xn_f8, layB, &beta,
                               y_lo_bf, layC, y_lo_bf, layC, &heurs[i].algo, d_lt_ws, lt_ws_bytes, stream) != CUBLAS_STATUS_SUCCESS) {
              continue;
            }
            cudaEventRecord(ev0, stream);
            cublasLtMatmul(lt, desc, &alpha, d_wdn_f8, layA, xn_f8, layB, &beta,
                           y_lo_bf, layC, y_lo_bf, layC, &heurs[i].algo, d_lt_ws, lt_ws_bytes, stream);
            cublasLtMatmul(lt, desc, &alpha, d_wdn_f8, layA, xn_f8, layB, &beta,
                           y_lo_bf, layC, y_lo_bf, layC, &heurs[i].algo, d_lt_ws, lt_ws_bytes, stream);
            cudaEventRecord(ev1, stream);
            cudaEventSynchronize(ev1);
            float ms = 1e9f;
            if (cudaEventElapsedTime(&ms, ev0, ev1) == cudaSuccess && ms < best_ms) {
              best_ms = ms;
              best_i = i;
            }
          }
        }
        if (ev0) cudaEventDestroy(ev0);
        if (ev1) cudaEventDestroy(ev1);
      }
      algo = heurs[best_i].algo;
      s_cache[s_next_slot] = Fp8LtCacheEntry{w_down.rows, M_pad, w_down.cols, algo, true};
      s_next_slot = (s_next_slot + 1) & 7;
    }
    if (cublasLtMatmul(lt, desc, &alpha, d_wdn_f8, layA, xn_f8, layB, &beta,
                       y_lo_bf, layC, y_lo_bf, layC, &algo, d_lt_ws, lt_ws_bytes, stream) != CUBLAS_STATUS_SUCCESS) {
      break;
    }
    ok = true;
  } while (false);
  if (layC) cublasLtMatrixLayoutDestroy(layC);
  if (layB) cublasLtMatrixLayoutDestroy(layB);
  if (layA) cublasLtMatrixLayoutDestroy(layA);
  if (desc) cublasLtMatmulDescDestroy(desc);
  if (!ok) return false;

  if (w_inj && w_inj->rows > 0 && y_inj) {
    k_hc_inject_from_fp8_xn<<<M, 256, 0, stream>>>(
        w_inj->ptr, w_inj->qtype, w_inj->rows, w_inj->cols, w_inj->row_bytes,
        xn_f8, M, y_inj, kHcXnFp8Scale * inv_hc);
  }

  uint8_t* lo_f8 = reinterpret_cast<uint8_t*>(d_fp16_x);
  const size_t lo_f8_bytes = (static_cast<size_t>(M) * w_down.rows + 255u) & ~size_t(255u);
  float* lo_sc = reinterpret_cast<float*>(lo_f8 + lo_f8_bytes);
  const float lo_fp8_max = 448.0f;
  k_hc_lo_scale_silu_fp8<<<(M + 7) / 8, 256, 0, stream>>>(
      nullptr, d_wdn_sc, lo_f8, lo_sc, w_down.rows, M, kHcXnFp8Scale * inv_hc,
      is_neutr, tbl, d_ex, d_tl, CH_HC_SILU, y_lo_bf, lo_fp8_max);
  *out_lo_f8 = lo_f8;
  *out_lo_sc = lo_sc;
  return true;
}

// Vectorized FP16 HC Gate Collapse (reads L2-resident FP16 gate + FP16 xn -> writes FP32 mixed, 4x less DRAM!)
__global__ __launch_bounds__(256)
void k_hc_gate_collapse_f16_batch(
    const __half* __restrict__ xn_h,    // [mc, hc, H]
    const __half* __restrict__ gate_h,  // [mc, hc, H]
    float* __restrict__ mixed,          // [mc, H]
    int32_t hidden, int32_t hc, int32_t mc,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl) {
  const int m = blockIdx.y;
  if (m >= mc) return;
  const int h4 = hidden >> 2;
  const int i4 = blockIdx.x * 256 + threadIdx.x;
  float ex = 0.0f, tl = 0.0f;
  if (i4 < h4) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const size_t base4 = static_cast<size_t>(m) * (hc * h4);
    const uint2* xn4 = reinterpret_cast<const uint2*>(xn_h) + base4;
    const uint2* gt4 = reinterpret_cast<const uint2*>(gate_h) + base4;
    for (int s = 0; s < hc; ++s) {
      const size_t idx4 = static_cast<size_t>(s) * h4 + i4;
      const uint2 xu = __ldg(xn4 + idx4);
      const uint2 gu = __ldg(gt4 + idx4);
      const float2 x01 = __half22float2(*reinterpret_cast<const __half2*>(&xu.x));
      const float2 x23 = __half22float2(*reinterpret_cast<const __half2*>(&xu.y));
      const float2 g01 = __half22float2(*reinterpret_cast<const __half2*>(&gu.x));
      const float2 g23 = __half22float2(*reinterpret_cast<const __half2*>(&gu.y));
      a0 = fmaf(x01.x, eval_sigmoid(is_neutr, tbl, g01.x, &ex, &tl), a0);
      a1 = fmaf(x01.y, eval_sigmoid(is_neutr, tbl, g01.y, &ex, &tl), a1);
      a2 = fmaf(x23.x, eval_sigmoid(is_neutr, tbl, g23.x, &ex, &tl), a2);
      a3 = fmaf(x23.y, eval_sigmoid(is_neutr, tbl, g23.y, &ex, &tl), a3);
    }
    const float inv_hc = 1.0f / static_cast<float>(hc);
    reinterpret_cast<float4*>(mixed)[static_cast<size_t>(m) * h4 + i4] =
        make_float4(a0 * inv_hc, a1 * inv_hc, a2 * inv_hc, a3 * inv_hc);
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_HC_SIG_GATE);
}

#ifdef STRATA_HIP_AMD
// RDNA 3.5 Ultra-Fast HC Gate Collapse: 4 tokens/CTA (64 thr/tok, 100% active) + branchless LDS sentinel sigmoid!
__global__ __launch_bounds__(256)
void k_rdna35_hc_gate_collapse_f16_batch(
    const __half* __restrict__ xn_h,    // [mc, hc, H]
    const __half* __restrict__ gate_h,  // [mc, hc, H]
    float* __restrict__ mixed,          // [mc, H]
    int32_t hidden, int32_t hc, int32_t mc,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl) {
  __shared__ __align__(16) FastOrBlSmemSplineBuf s_sig;
  const int tid = threadIdx.x;
  const FastSmemSplineRegs sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);
  if (is_neutr) {
    load_fast_or_bl_smem_spline(sig_r, &s_sig, tbl, tid, 256);
    __syncthreads();
  }
  const int tm = tid >> 6;       // 0..3
  const int lane64 = tid & 63;   // 0..63
  const int m = static_cast<int>(blockIdx.x) * 4 + tm;
  const int h4 = hidden >> 2;
  const float inv_hc = 1.0f / static_cast<float>(hc);
  float ex = 0.0f, tl = 0.0f;
  if (m < mc) {
    const size_t base4 = static_cast<size_t>(m) * (hc * h4);
    const uint2* xn4 = reinterpret_cast<const uint2*>(xn_h) + base4;
    const uint2* gt4 = reinterpret_cast<const uint2*>(gate_h) + base4;
    float4* out4 = reinterpret_cast<float4*>(mixed) + static_cast<size_t>(m) * h4;
    for (int i4 = lane64; i4 < h4; i4 += 64) {
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
      for (int s = 0; s < hc; ++s) {
        const size_t idx4 = static_cast<size_t>(s) * h4 + i4;
        const uint2 xu = __ldg(xn4 + idx4);
        const uint2 gu = __ldg(gt4 + idx4);
        const float2 x01 = __half22float2(*reinterpret_cast<const __half2*>(&xu.x));
        const float2 x23 = __half22float2(*reinterpret_cast<const __half2*>(&xu.y));
        const float2 g01 = __half22float2(*reinterpret_cast<const __half2*>(&gu.x));
        const float2 g23 = __half22float2(*reinterpret_cast<const __half2*>(&gu.y));
        float gv[4] = {g01.x, g01.y, g23.x, g23.y};
        eval4_sigmoid_bl_smem(is_neutr, gv, sig_r, &s_sig, tbl, &ex, &tl);
        a0 = fmaf(x01.x, gv[0], a0);
        a1 = fmaf(x01.y, gv[1], a1);
        a2 = fmaf(x23.x, gv[2], a2);
        a3 = fmaf(x23.y, gv[3], a3);
      }
      out4[i4] = make_float4(a0 * inv_hc, a1 * inv_hc, a2 * inv_hc, a3 * inv_hc);
    }
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_HC_SIG_GATE);
}

__global__ __launch_bounds__(256)
void k_rdna35_hc_up_gate_collapse_f16_wmma(
    const __half* __restrict__ w_up_h,
    const __half* __restrict__ hc_lo_h,
    const __half* __restrict__ xn_h,
    float* __restrict__ mixed,
    int32_t H, int32_t K, int32_t M,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl);
#endif

// L2-Tiled cuBLAS FP16 HC_UP + Sigmoid Collapse for M >= 256 prefill (~3.2x faster than custom MMA!)
static inline bool dispatch_hc_up_gate_collapse_q8p_cublas(
    cublasHandle_t cublas, const RawMatrixDesc& w_up,
    const float* hc_lo, const __half* xn_h, float* mixed,
    int32_t H, int32_t hc, int32_t M,
    __half* d_fp16_w, __half* d_fp16_x, __half* d_gate_h,
    int32_t is_neutr, FastSplineTables tbl, float* d_ex, float* d_tl,
    cudaStream_t stream, bool lo_is_fp16 = false,
    NVFP4Mat nv_mixed_out = NVFP4Mat{}, bool* out_nv_done = nullptr,
    __nv_bfloat16* mixed_bf16_out = nullptr, bool* out_mixed_bf16_done = nullptr,
    const float* shexp_gate_w = nullptr, float* shexp_gate_out = nullptr,
    bool* out_shexp_gate_done = nullptr) {
  if (out_shexp_gate_done) *out_shexp_gate_done = false;
  if (!cublas || !d_fp16_w || !d_fp16_x || !d_gate_h || !xn_h || w_up.qtype != GGML_Q8_P ||
      (w_up.cols & 31) != 0 || (H & 3) != 0) return false;
  const size_t n_up = static_cast<size_t>(w_up.rows) * w_up.cols;
  if (n_up > kMaxFp16WeightElems) return false;
  {
    dim3 g(((w_up.cols >> 5) + 15) / 16, w_up.rows);
    k_dequant_q8p_to_fp16_fast<<<g, 256, 0, stream>>>(w_up.ptr, w_up.rows, w_up.cols, w_up.row_bytes, d_fp16_w);
  }
#ifdef STRATA_HIP_AMD
  if (lo_is_fp16 && hc == 4 && (H & 63) == 0 && (w_up.cols & 63) == 0 && mixed != nullptr && !mixed_bf16_out) {
    dim3 g_hc(H >> 6, (M + 127) >> 7);
    k_rdna35_hc_up_gate_collapse_f16_wmma<<<g_hc, 256, 0, stream>>>(
        d_fp16_w, reinterpret_cast<const __half*>(hc_lo), xn_h, mixed,
        H, w_up.cols, M, is_neutr, tbl, d_ex, d_tl);
    if (out_mixed_bf16_done) *out_mixed_bf16_done = false;
    return true;
  }
#endif
  const float alpha = 1.0f, beta = 0.0f;
  // V12.5: 512-token default chunk (tunable via STRATA_HC_UP_CHUNK) cuts cuBLAS launches 2x & unlocks Blackwell TMA!
  const int32_t kChunk = strata_hc_up_chunk();
  const int hc_dim = hc * H;
  const __half* hc_lo_h = reinterpret_cast<const __half*>(hc_lo);
#if (defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0))
  const bool do_nv_chunk = (nv_mixed_out.q != nullptr && (H & 15) == 0);
  if (!mixed && !mixed_bf16_out && !(do_nv_chunk && H <= 2560)) return false;
  if (mixed_bf16_out && !(do_nv_chunk && H <= 2560)) return false;
  const bool fuse_sg = (do_nv_chunk && H <= 2560 && shexp_gate_w != nullptr && shexp_gate_out != nullptr);
#else
  if (!mixed) return false;
  (void)mixed_bf16_out; (void)out_mixed_bf16_done;
  (void)shexp_gate_w; (void)shexp_gate_out;
#endif
  for (int32_t m0 = 0; m0 < M; m0 += kChunk) {
    const int32_t mc = (M - m0 < kChunk) ? (M - m0) : kChunk;
    const __half* x_lo_ptr = nullptr;
    if (lo_is_fp16) {
      x_lo_ptr = hc_lo_h + static_cast<size_t>(m0) * w_up.cols;
    } else {
      const int64_t n_lo = static_cast<int64_t>(mc) * w_up.cols;
      k_f32_to_fp16<<<((n_lo >> 2) + 255) / 256, 256, 0, stream>>>(
          hc_lo + static_cast<size_t>(m0) * w_up.cols, d_fp16_x, n_lo);
      x_lo_ptr = d_fp16_x;
    }
    cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        w_up.rows, mc, w_up.cols,
        &alpha,
        d_fp16_w, CUDA_R_16F, w_up.cols,
        x_lo_ptr, CUDA_R_16F, w_up.cols,
        &beta,
        d_gate_h, CUDA_R_16F, w_up.rows,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
#if (defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0))
    if (do_nv_chunk && H <= 2560) {
      NVFP4Mat nv_sub{
          nv_mixed_out.q  + static_cast<size_t>(m0) * (H >> 1),
          nv_mixed_out.sc + static_cast<size_t>(m0) * (H >> 4),
          nv_mixed_out.s2 + m0,
          H
      };
      const int n_cta = (mc + 3) >> 2;
      float* sg_sub = fuse_sg ? (shexp_gate_out + m0) : nullptr;
      if (mixed_bf16_out) {
        k_hc_gate_collapse_f16_nvfp4<2><<<n_cta, 256, 0, stream>>>(
            xn_h + static_cast<size_t>(m0) * hc_dim, d_gate_h, nullptr,
            nv_sub, H, hc, mc, is_neutr, tbl, d_ex, d_tl, mixed_bf16_out + static_cast<size_t>(m0) * H,
            fuse_sg ? shexp_gate_w : nullptr, sg_sub);
      } else if (mixed) {
        k_hc_gate_collapse_f16_nvfp4<1><<<n_cta, 256, 0, stream>>>(
            xn_h + static_cast<size_t>(m0) * hc_dim, d_gate_h, mixed + static_cast<size_t>(m0) * H,
            nv_sub, H, hc, mc, is_neutr, tbl, d_ex, d_tl, nullptr,
            fuse_sg ? shexp_gate_w : nullptr, sg_sub);
      } else {
        k_hc_gate_collapse_f16_nvfp4<0><<<n_cta, 256, 0, stream>>>(
            xn_h + static_cast<size_t>(m0) * hc_dim, d_gate_h, nullptr,
            nv_sub, H, hc, mc, is_neutr, tbl, d_ex, d_tl, nullptr,
            fuse_sg ? shexp_gate_w : nullptr, sg_sub);
      }
    } else
#endif
    {
#ifdef STRATA_HIP_AMD
      k_rdna35_hc_gate_collapse_f16_batch<<<(mc + 3) >> 2, 256, 0, stream>>>(
          xn_h + static_cast<size_t>(m0) * hc_dim, d_gate_h, mixed + static_cast<size_t>(m0) * H,
          H, hc, mc, is_neutr, tbl, d_ex, d_tl);
#else
      k_hc_gate_collapse_f16_batch<<<dim3(((H >> 2) + 255) / 256, mc), 256, 0, stream>>>(
          xn_h + static_cast<size_t>(m0) * hc_dim, d_gate_h, mixed + static_cast<size_t>(m0) * H,
          H, hc, mc, is_neutr, tbl, d_ex, d_tl);
#endif
#if (defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0))
      if (do_nv_chunk) {
        NVFP4Mat nv_sub{
            nv_mixed_out.q  + static_cast<size_t>(m0) * (H >> 1),
            nv_mixed_out.sc + static_cast<size_t>(m0) * (H >> 4),
            nv_mixed_out.s2 + m0,
            H
        };
        k_quant_nvfp4_mat<<<mc, 256, 0, stream>>>(mixed + static_cast<size_t>(m0) * H, nv_sub, H, mc);
      }
#endif
    }
  }
#if (defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0))
  if (do_nv_chunk && out_nv_done) *out_nv_done = true;
  if (out_mixed_bf16_done) *out_mixed_bf16_done = (do_nv_chunk && H <= 2560 && mixed_bf16_out != nullptr);
  if (out_shexp_gate_done) *out_shexp_gate_done = fuse_sg;
#else
  if (out_mixed_bf16_done) *out_mixed_bf16_done = false;
#endif
  return true;
}

static inline bool qtype_supports_fp16_dequant(int32_t qt) {
  return qt == GGML_Q8_0 || qt == GGML_Q8_P || qt == GGML_Q6_K || qt == GGML_F32 ||
         qt == GGML_F16 || qt == GGML_BF16 || qt == GGML_IQ4_XS || qt == GGML_Q5_0 || qt == GGML_IQ3_S ||
         qt == GGML_NVFP4 || qt == GGML_FP8_MMA;
}

#if defined(STRATA_HIP_AMD) && defined(STRATA_RDNA35_KERNELS_HEADER)
#include STRATA_RDNA35_KERNELS_HEADER
#endif

static inline bool dispatch_gemm_fp16_cublas(
    cublasHandle_t cublas, const RawMatrixDesc& m, const float* x_f32, int32_t M,
    float* y, float scale, __half* d_fp16_w, __half* d_fp16_x, cudaStream_t stream,
    bool skip_x_conv = false) {
  if (!cublas || !d_fp16_x || !x_f32) return false;
  // Zero-scratch direct BF16 Tensor Core GEMM (handles ANY size including 248320x2560 lm_head with 0 weight dequant!)
  if (m.qtype == GGML_BF16 && m.row_bytes == m.cols * 2 && (m.cols & 3) == 0) {
    const void* w_bf16_ptr = m.ptr;
    // [LANE-B] 100% bit-exact Planar-BF16 P5 -> BF16 unpack into d_fp16_w for cuBLAS prefill
    if (m.p5_bf16_active != 0u) {
      if (!d_fp16_w || (m.cols & 63) != 0 ||
          static_cast<size_t>(m.rows) * static_cast<size_t>(m.cols) > kMaxFp16WeightElems) {
        return false;
      }
      __nv_bfloat16* d_bf16_w = reinterpret_cast<__nv_bfloat16*>(d_fp16_w);
      const dim3 g_up(static_cast<uint32_t>(((m.cols >> 3) + 255) / 256), static_cast<uint32_t>(m.rows));
      k_unpack_bf16_p5_to_bf16<<<g_up, 256, 0, stream>>>(
          m.ptr, d_bf16_w, m.rows, m.cols, m.p5_bf16_per_row, m.p5_bf16_base_exp);
      w_bf16_ptr = d_bf16_w;
    }
    __nv_bfloat16* d_bf16_x = reinterpret_cast<__nv_bfloat16*>(d_fp16_x);
    if (!skip_x_conv) {
      const int64_t n_x = static_cast<int64_t>(M) * m.cols;
      k_f32_to_bf16<<<((n_x >> 2) + 255) / 256, 256, 0, stream>>>(x_f32, d_bf16_x, n_x);
    }
#ifdef STRATA_HIP_AMD
    static const bool hip_bf16_wmma_en = !(getenv("STRATA_HIP_BF16_WMMA") && atoi(getenv("STRATA_HIP_BF16_WMMA")) == 0);
    if (hip_bf16_wmma_en && M >= 64 && (m.cols & 31) == 0 && (m.rows & 127) == 0 && (m.rows <= 65536)) {
      dim3 g_bf16(static_cast<uint32_t>((m.rows + 127) >> 7), static_cast<uint32_t>((M + 127) >> 7));
      k_rdna35_gemm_f16bf16_wmma_128x128<false><<<g_bf16, 256, 0, stream>>>(
          reinterpret_cast<const uint16_t*>(w_bf16_ptr),
          reinterpret_cast<const uint16_t*>(d_bf16_x),
          y, M, m.rows, m.cols, scale);
      return true;
    }
#endif
    const float alpha = scale;
    const float beta = 0.0f;
    cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        m.rows, M, m.cols,
        &alpha,
        w_bf16_ptr, CUDA_R_16BF, m.cols,
        d_bf16_x, CUDA_R_16BF, m.cols,
        &beta,
        y, CUDA_R_32F, m.rows,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    return true;
  }
  // [W14-E] Zero-scratch direct FP16 Tensor Core GEMM (0 weight copy, no d_fp16_w required, no kMaxFp16WeightElems limit!)
  if (m.qtype == GGML_F16 && m.row_bytes == m.cols * 2 && (m.cols & 3) == 0) {
    if (!skip_x_conv) {
      const int64_t n_x = static_cast<int64_t>(M) * m.cols;
      k_f32_to_fp16<<<((n_x >> 2) + 255) / 256, 256, 0, stream>>>(x_f32, d_fp16_x, n_x);
    }
#ifdef STRATA_HIP_AMD
    static const bool hip_f16_wmma_en = !(getenv("STRATA_HIP_F16_WMMA") && atoi(getenv("STRATA_HIP_F16_WMMA")) == 0);
    if (hip_f16_wmma_en && M >= 64 && (m.cols & 31) == 0 && (m.rows & 127) == 0 && (m.rows <= 65536)) {
      dim3 g_f16(static_cast<uint32_t>((m.rows + 127) >> 7), static_cast<uint32_t>((M + 127) >> 7));
      k_rdna35_gemm_f16bf16_wmma_128x128<true><<<g_f16, 256, 0, stream>>>(
          reinterpret_cast<const uint16_t*>(m.ptr),
          reinterpret_cast<const uint16_t*>(d_fp16_x),
          y, M, m.rows, m.cols, scale);
      return true;
    }
#endif
    const float alpha = scale;
    const float beta = 0.0f;
    cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        m.rows, M, m.cols,
        &alpha,
        m.ptr, CUDA_R_16F, m.cols,
        d_fp16_x, CUDA_R_16F, m.cols,
        &beta,
        y, CUDA_R_32F, m.rows,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    return true;
  }
  if (!d_fp16_w) return false;
  if (m.qtype == GGML_NVFP4 && m.p6_dense_active != 0u) return false;
  if (m.qtype == GGML_BF16  && m.p5_bf16_active  != 0u) return false;
  if (!qtype_supports_fp16_dequant(m.qtype)) return false;
  const size_t n_w = static_cast<size_t>(m.rows) * m.cols;
  if (n_w > kMaxFp16WeightElems) return false;

  if (m.qtype == GGML_FP8_MMA && (m.rows & 15) == 0 && (m.cols & 31) == 0) {
    dim3 g(m.rows >> 4, ((m.cols >> 5) + 7) >> 3);
    k_dequant_fp8_mma_to_fp16_row<<<g, 256, 0, stream>>>(m.ptr, d_fp16_w, m.rows, m.cols);
  } else if (m.qtype == GGML_Q6_K && (m.cols & 255) == 0) {
    dim3 g(((m.cols >> 8) + 7) / 8, m.rows);
    k_dequant_q6k_to_fp16_fast<<<g, 256, 0, stream>>>(m.ptr, m.rows, m.cols, m.row_bytes, d_fp16_w);
  } else if (m.qtype == GGML_Q8_0 && (m.cols & 31) == 0) {
    dim3 g(((m.cols >> 5) + 15) / 16, m.rows);
    k_dequant_q8_0_to_fp16_fast<<<g, 256, 0, stream>>>(m.ptr, m.rows, m.cols, m.row_bytes, d_fp16_w);
#ifdef STRATA_HIP_AMD
  } else if (m.qtype == GGML_NVFP4 && (m.cols & 15) == 0) {
    const int64_t tot_b16 = static_cast<int64_t>(m.rows) * (m.cols >> 4);
    k_rdna35_dequant_nvfp4_to_fp16_fast<<<static_cast<uint32_t>((tot_b16 + 255) / 256), 256, 0, stream>>>(
        m.ptr, m.rows, m.cols, m.row_bytes, d_fp16_w);
#endif
  } else {
    dim3 g((m.cols + 255) / 256, m.rows);
    switch (m.qtype) {
      case GGML_Q8_0:   k_dequant_mat_to_fp16<GGML_Q8_0>  <<<g, 256, 0, stream>>>(m.ptr, m.rows, m.cols, m.row_bytes, d_fp16_w); break;
      case GGML_Q6_K:   k_dequant_mat_to_fp16<GGML_Q6_K>  <<<g, 256, 0, stream>>>(m.ptr, m.rows, m.cols, m.row_bytes, d_fp16_w); break;
      case GGML_F32:    k_dequant_mat_to_fp16<GGML_F32>   <<<g, 256, 0, stream>>>(m.ptr, m.rows, m.cols, m.row_bytes, d_fp16_w); break;
      case GGML_F16:    k_dequant_mat_to_fp16<GGML_F16>   <<<g, 256, 0, stream>>>(m.ptr, m.rows, m.cols, m.row_bytes, d_fp16_w); break;
      case GGML_BF16:   k_dequant_mat_to_fp16<GGML_BF16>  <<<g, 256, 0, stream>>>(m.ptr, m.rows, m.cols, m.row_bytes, d_fp16_w); break;
      case GGML_IQ4_XS: k_dequant_mat_to_fp16<GGML_IQ4_XS><<<g, 256, 0, stream>>>(m.ptr, m.rows, m.cols, m.row_bytes, d_fp16_w); break;
      case GGML_Q5_0:   k_dequant_mat_to_fp16<GGML_Q5_0>  <<<g, 256, 0, stream>>>(m.ptr, m.rows, m.cols, m.row_bytes, d_fp16_w); break;
      case GGML_IQ3_S:  k_dequant_mat_to_fp16<GGML_IQ3_S> <<<g, 256, 0, stream>>>(m.ptr, m.rows, m.cols, m.row_bytes, d_fp16_w); break;
      case GGML_NVFP4:  k_dequant_mat_to_fp16<GGML_NVFP4> <<<g, 256, 0, stream>>>(m.ptr, m.rows, m.cols, m.row_bytes, d_fp16_w); break;
      case GGML_Q8_P:   k_dequant_mat_to_fp16<GGML_Q8_P>  <<<g, 256, 0, stream>>>(m.ptr, m.rows, m.cols, m.row_bytes, d_fp16_w); break;
      default: return false;
    }
  }
  if (!skip_x_conv) {
    const int64_t n_x = static_cast<int64_t>(M) * m.cols;
    k_f32_to_fp16<<<((n_x >> 2) + 255) / 256, 256, 0, stream>>>(x_f32, d_fp16_x, n_x);
  }
#ifdef STRATA_HIP_AMD
  static const bool hip_f16_wmma_en = !(getenv("STRATA_HIP_F16_WMMA") && atoi(getenv("STRATA_HIP_F16_WMMA")) == 0);
  if (hip_f16_wmma_en && M >= 64 && (m.cols & 31) == 0 && (m.rows & 127) == 0 && (m.rows <= 65536)) {
    dim3 g_f16(static_cast<uint32_t>((m.rows + 127) >> 7), static_cast<uint32_t>((M + 127) >> 7));
    k_rdna35_gemm_f16bf16_wmma_128x128<true><<<g_f16, 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(d_fp16_w),
        reinterpret_cast<const uint16_t*>(d_fp16_x),
        y, M, m.rows, m.cols, scale);
    return true;
  }
#endif
  const float alpha = scale;
  const float beta = 0.0f;
  cublasGemmEx(
      cublas, CUBLAS_OP_T, CUBLAS_OP_N,
      m.rows, M, m.cols,
      &alpha,
      d_fp16_w, CUDA_R_16F, m.cols,
      d_fp16_x, CUDA_R_16F, m.cols,
      &beta,
      y, CUDA_R_32F, m.rows,
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  return true;
}


}  // namespace strata
#endif  // STRATA_GPU
