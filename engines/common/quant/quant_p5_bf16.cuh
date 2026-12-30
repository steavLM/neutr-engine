// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/common/ggml_quant_kernels.cuh.
#pragma once

#ifdef STRATA_GPU
namespace strata {

// =============================================================================
// [LANE-B] 100% Bit-Exact Structured Planar-BF16 (P5-BF16, 13 bpw, 0 ULP, 0 bit error!)
//   - SM_plane [rows, cols]: 1 byte/elem = ((sign & 1) << 7) | mant7  (64B-aligned for cols%64==0)
//   - E5_plane [rows, (cols*5)>>3]: 5 bits/elem packed 8x5b -> 5B LE  (40B-multiple for cols%64==0,
//     80B = 16B-aligned for cols%128==0). Code 31 reserves exact exp==0 (+0.0, -0.0, all subnormals);
//     codes 0..30 encode exp = base_exp + code (span <= 30, covers 196/202 global & 200/202 per-row!).
//   - Optional row_base_exp [rows] uint8_t at tail offset rows*(cols + ((cols*5)>>3)) when per_row!=0.
// =============================================================================
__device__ __host__ __forceinline__ int32_t bf16_p5_e5_row_bytes(int32_t cols) {
  return (cols * 5) >> 3;
}
__device__ __host__ __forceinline__ size_t bf16_p5_e5_plane_off(int32_t rows, int32_t cols) {
  return static_cast<size_t>(rows) * static_cast<size_t>(cols);
}
__device__ __host__ __forceinline__ size_t bf16_p5_row_be_off(int32_t rows, int32_t cols) {
  return static_cast<size_t>(rows) * (static_cast<size_t>(cols) + static_cast<size_t>((cols * 5) >> 3));
}
__device__ __host__ __forceinline__ size_t bf16_p5_total_bytes(int32_t rows, int32_t cols, bool per_row) {
  return bf16_p5_row_be_off(rows, cols) + (per_row ? static_cast<size_t>(rows) : 0u);
}

__device__ __host__ __forceinline__ uint16_t bf16_p5_unpack1(uint32_t sm, uint32_t c, uint32_t base_exp) {
  const uint32_t exp = (c == 31u) ? 0u : (c + base_exp);
  return static_cast<uint16_t>(((sm & 0x80u) << 8) | (exp << 7) | (sm & 0x7Fu));
}

__device__ __host__ __forceinline__ uint32_t bf16_p5_unpack2(
    uint32_t sm_pair, uint32_t c0, uint32_t c1, uint32_t base_exp) {
  const uint32_t s0 = sm_pair & 0xFFu;
  const uint32_t s1 = (sm_pair >> 8) & 0xFFu;
  const uint32_t e0 = (c0 == 31u) ? 0u : (c0 + base_exp);
  const uint32_t e1 = (c1 == 31u) ? 0u : (c1 + base_exp);
  const uint32_t h0 = ((s0 & 0x80u) << 8) | (e0 << 7) | (s0 & 0x7Fu);
  const uint32_t h1 = ((s1 & 0x80u) << 8) | (e1 << 7) | (s1 & 0x7Fu);
  return h0 | (h1 << 16);
}

__device__ __host__ __forceinline__ uint4 bf16_p5_unpack8_u4(
    uint2 sm8, uint32_t e5_lo32, uint32_t e5_hi8, uint32_t base_exp) {
  const uint32_t c0 = (e5_lo32      ) & 31u;
  const uint32_t c1 = (e5_lo32 >>  5) & 31u;
  const uint32_t c2 = (e5_lo32 >> 10) & 31u;
  const uint32_t c3 = (e5_lo32 >> 15) & 31u;
  const uint32_t c4 = (e5_lo32 >> 20) & 31u;
  const uint32_t c5 = (e5_lo32 >> 25) & 31u;
  const uint32_t c6 = ((e5_lo32 >> 30) | (e5_hi8 << 2)) & 31u;
  const uint32_t c7 = (e5_hi8 >> 3) & 31u;
  uint4 out;
  out.x = bf16_p5_unpack2(sm8.x & 0xFFFFu, c0, c1, base_exp);
  out.y = bf16_p5_unpack2(sm8.x >> 16,     c2, c3, base_exp);
  out.z = bf16_p5_unpack2(sm8.y & 0xFFFFu, c4, c5, base_exp);
  out.w = bf16_p5_unpack2(sm8.y >> 16,     c6, c7, base_exp);
  return out;
}

__device__ __forceinline__ void bf16_p5_load_e5_g8_ef(
    const uint8_t* __restrict__ e5_row, int32_t b8, bool e5_aligned8, bool e5_aligned4,
    uint64_t ef_pol, uint32_t& lo32, uint32_t& hi8) {
  if (e5_aligned8) {
    const uint2* e5_u2 = reinterpret_cast<const uint2*>(e5_row);
    const size_t byte_off = static_cast<size_t>(b8) * 5;
    const size_t u2_idx   = byte_off >> 3;
    const uint32_t rem    = static_cast<uint32_t>(byte_off & 7u);
    const uint2 w0 = (ef_pol != 0ULL) ? ld_global_evict_first_u2(e5_u2 + u2_idx, ef_pol) : __ldg(e5_u2 + u2_idx);
    const uint64_t bits = (static_cast<uint64_t>(w0.y) << 32) | static_cast<uint64_t>(w0.x);
    if (rem <= 3u) {
      const uint64_t sh = bits >> (rem << 3);
      lo32 = static_cast<uint32_t>(sh);
      hi8  = static_cast<uint32_t>(sh >> 32) & 0xFFu;
    } else {
      const uint2 w1 = (ef_pol != 0ULL) ? ld_global_evict_first_u2(e5_u2 + u2_idx + 1, ef_pol) : __ldg(e5_u2 + u2_idx + 1);
      const uint64_t hi64 = (static_cast<uint64_t>(w1.y) << 32) | static_cast<uint64_t>(w1.x);
      const uint32_t sh = rem << 3;
      const uint64_t merged = (bits >> sh) | (hi64 << (64u - sh));
      lo32 = static_cast<uint32_t>(merged);
      hi8  = static_cast<uint32_t>(merged >> 32) & 0xFFu;
    }
  } else if (e5_aligned4) {
    const uint32_t* e5_u4 = reinterpret_cast<const uint32_t*>(e5_row);
    const size_t byte_off = static_cast<size_t>(b8) * 5;
    const size_t u4_idx   = byte_off >> 2;
    const uint32_t rem    = static_cast<uint32_t>(byte_off & 3u);
    const uint32_t w0     = __ldg(e5_u4 + u4_idx);
    const uint32_t w1     = __ldg(e5_u4 + u4_idx + 1);
    const uint64_t merged = ((static_cast<uint64_t>(w1) << 32) | static_cast<uint64_t>(w0)) >> (rem << 3);
    lo32 = static_cast<uint32_t>(merged);
    hi8  = static_cast<uint32_t>(merged >> 32) & 0xFFu;
  } else {
    const uint8_t* ep = e5_row + static_cast<size_t>(b8) * 5;
    lo32 = static_cast<uint32_t>(__ldg(ep + 0))
         | (static_cast<uint32_t>(__ldg(ep + 1)) << 8)
         | (static_cast<uint32_t>(__ldg(ep + 2)) << 16)
         | (static_cast<uint32_t>(__ldg(ep + 3)) << 24);
    hi8  = static_cast<uint32_t>(__ldg(ep + 4));
  }
}

__device__ __forceinline__ uint32_t bf16_p5_load2_smem(
    const uint8_t* sm_g8, const uint8_t* e5_g8, int t4, uint32_t base_exp) {
  const uint32_t sm_pair = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(sm_g8 + (t4 << 1)));
  const int bo = t4;        // 0, 1, 2, 3 -> byte offset in 5-byte E5 group
  const int sh = t4 << 1;   // 0, 2, 4, 6 -> bit offset in 16-bit pair (bo*8 + sh == 10*t4)
  const uint32_t raw16 = static_cast<uint32_t>(e5_g8[bo]) | (static_cast<uint32_t>(e5_g8[bo + 1]) << 8);
  const uint32_t c01 = raw16 >> sh;
  return bf16_p5_unpack2(sm_pair, c01 & 31u, (c01 >> 5) & 31u, base_exp);
}

__device__ __forceinline__ float bf16_p5_get_f32_elem(
    const uint8_t* __restrict__ w_ptr, int32_t rows, int32_t cols,
    int32_t r, int32_t c, uint8_t per_row, uint8_t base_exp) {
  const uint32_t be = per_row
      ? static_cast<uint32_t>(__ldg(w_ptr + bf16_p5_row_be_off(rows, cols) + r))
      : static_cast<uint32_t>(base_exp);
  const uint32_t sm = static_cast<uint32_t>(__ldg(w_ptr + static_cast<size_t>(r) * cols + c));
  const int32_t e5_rb = bf16_p5_e5_row_bytes(cols);
  const uint8_t* e5_g8 = w_ptr + bf16_p5_e5_plane_off(rows, cols)
                       + static_cast<size_t>(r) * e5_rb + static_cast<size_t>(c >> 3) * 5;
  const int bit = (c & 7) * 5;
  const int bo  = bit >> 3;
  const int sh  = bit & 7;
  uint32_t raw = static_cast<uint32_t>(__ldg(e5_g8 + bo));
  if (sh > 3) raw |= static_cast<uint32_t>(__ldg(e5_g8 + bo + 1)) << 8;
  const uint16_t u = bf16_p5_unpack1(sm, (raw >> sh) & 31u, be);
  const __nv_bfloat16 b = *reinterpret_cast<const __nv_bfloat16*>(&u);
  return __bfloat162float(b);
}

template <int BM>
__device__ __forceinline__ void partial_bf16_p5_row_bm(
    const uint8_t* __restrict__ w_ptr, int32_t rows, int32_t cols, int32_t r,
    const float* __restrict__ x_f32, int32_t tid, int32_t nthr, float* acc,
    uint8_t per_row, uint8_t base_exp) {
  #pragma unroll
  for (int m = 0; m < BM; ++m) acc[m] = 0.0f;
  const uint32_t be = per_row
      ? static_cast<uint32_t>(__ldg(w_ptr + bf16_p5_row_be_off(rows, cols) + r))
      : static_cast<uint32_t>(base_exp);
  const uint2* sm_u2 = reinterpret_cast<const uint2*>(w_ptr + static_cast<size_t>(r) * cols);
  const uint8_t* e5_row = w_ptr + bf16_p5_e5_plane_off(rows, cols)
                        + static_cast<size_t>(r) * bf16_p5_e5_row_bytes(cols);
  const bool e5_aligned8 = ((reinterpret_cast<uintptr_t>(e5_row) & 7u) == 0u) && ((cols & 63) == 0);
  const bool e5_aligned4 = !e5_aligned8 && ((reinterpret_cast<uintptr_t>(e5_row) & 3u) == 0u) && ((cols & 31) == 0);
  const float4* x4 = reinterpret_cast<const float4*>(x_f32);
  const int n8 = cols >> 3;
  const int cols4 = cols >> 2;
  for (int b8 = tid; b8 < n8; b8 += nthr) {
    const uint2 sm8 = __ldg(sm_u2 + b8);
    uint32_t lo32, hi8;
    bf16_p5_load_e5_g8_ef(e5_row, b8, e5_aligned8, e5_aligned4, 0ULL, lo32, hi8);
    const uint4 wv = bf16_p5_unpack8_u4(sm8, lo32, hi8, be);
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
    const int i4 = b8 << 1;
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      const size_t base4 = static_cast<size_t>(m) * cols4 + i4;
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
}

// Stage 1: On-GPU per-row exactness check for BF16 -> Planar-P5 (Grid: rows, Block: 128)
__global__ __launch_bounds__(128)
void k_check_bf16_p5_rows(
    const uint8_t* __restrict__ src_bf16, int32_t rows, int32_t cols, int32_t row_bytes,
    uint8_t* __restrict__ out_row_min, uint8_t* __restrict__ out_row_max,
    uint8_t* __restrict__ out_row_be, int32_t* __restrict__ out_row_fail) {
  const int r = static_cast<int>(blockIdx.x);
  if (r >= rows) return;
  const int tid = threadIdx.x;
  const uint4* rp = reinterpret_cast<const uint4*>(src_bf16 + static_cast<size_t>(r) * row_bytes);
  const int n8 = cols >> 3;
  uint32_t mn = 255u, mx = 0u, bad = 0u;
  auto acc_u32 = [&](uint32_t pair) {
    const uint32_t e0 = (pair >> 7) & 0xFFu;
    const uint32_t e1 = (pair >> 23) & 0xFFu;
    if (e0 == 255u || e1 == 255u) bad = 1u;
    if (e0 > 0u && e0 < 255u) { if (e0 < mn) mn = e0; if (e0 > mx) mx = e0; }
    if (e1 > 0u && e1 < 255u) { if (e1 < mn) mn = e1; if (e1 > mx) mx = e1; }
  };
  for (int i = tid; i < n8; i += 128) {
    const uint4 v = __ldg(rp + i);
    acc_u32(v.x); acc_u32(v.y); acc_u32(v.z); acc_u32(v.w);
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    mn  = min(mn,  __shfl_down_sync(0xFFFFFFFFu, mn,  off));
    mx  = max(mx,  __shfl_down_sync(0xFFFFFFFFu, mx,  off));
    bad |=         __shfl_down_sync(0xFFFFFFFFu, bad, off);
  }
  __shared__ uint32_t s_mn[4], s_mx[4], s_bad[4];
  const int wid = tid >> 5, lane = tid & 31;
  if (lane == 0) { s_mn[wid] = mn; s_mx[wid] = mx; s_bad[wid] = bad; }
  __syncthreads();
  if (tid == 0) {
    uint32_t rmn = s_mn[0], rmx = s_mx[0], rbad = s_bad[0];
    #pragma unroll
    for (int w = 1; w < 4; ++w) {
      rmn  = min(rmn, s_mn[w]);
      rmx  = max(rmx, s_mx[w]);
      rbad |= s_bad[w];
    }
    out_row_min[r] = static_cast<uint8_t>(rmn);
    out_row_max[r] = static_cast<uint8_t>(rmx);
    out_row_be[r]  = (rmn <= rmx) ? static_cast<uint8_t>(rmn) : static_cast<uint8_t>(1u);
    if (rbad != 0u || (rmn <= rmx && (rmx - rmn) > 30u)) {
      atomicOr(out_row_fail, 1);
    }
  }
}

// Stage 2: Finalize global vs per-row P5 mode (Grid: 1, Block: 256)
// *out_mode: 0 = fail (keep raw BF16), 1 = global base_exp (13.0 bpw), 2 = per-row base_exp (~13.0 bpw)
__global__ __launch_bounds__(256)
void k_check_bf16_p5_finalize(
    const uint8_t* __restrict__ row_min, const uint8_t* __restrict__ row_max,
    const int32_t* __restrict__ row_fail, int32_t rows,
    int32_t* __restrict__ out_mode, uint8_t* __restrict__ out_global_be) {
  const int tid = threadIdx.x;
  uint32_t gmn = 255u, gmx = 0u;
  for (int r = tid; r < rows; r += 256) {
    const uint32_t rmn = static_cast<uint32_t>(row_min[r]);
    const uint32_t rmx = static_cast<uint32_t>(row_max[r]);
    if (rmn <= rmx) {
      if (rmn < gmn) gmn = rmn;
      if (rmx > gmx) gmx = rmx;
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    gmn = min(gmn, __shfl_down_sync(0xFFFFFFFFu, gmn, off));
    gmx = max(gmx, __shfl_down_sync(0xFFFFFFFFu, gmx, off));
  }
  __shared__ uint32_t s_mn[8], s_mx[8];
  const int wid = tid >> 5, lane = tid & 31;
  if (lane == 0) { s_mn[wid] = gmn; s_mx[wid] = gmx; }
  __syncthreads();
  if (tid == 0) {
    if (*row_fail != 0) {
      *out_mode = 0;
      *out_global_be = 0u;
      return;
    }
    uint32_t fmn = s_mn[0], fmx = s_mx[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) {
      fmn = min(fmn, s_mn[w]);
      fmx = max(fmx, s_mx[w]);
    }
    if (fmn > fmx) {
      *out_mode = 1;
      *out_global_be = 1u;
    } else if ((fmx - fmn) <= 30u) {
      *out_mode = 1;
      *out_global_be = static_cast<uint8_t>(fmn);
    } else {
      *out_mode = 2;
      *out_global_be = 0u;
    }
  }
}

// Pack raw BF16 [rows, cols] -> 100% bit-exact Planar-P5 (Grid: rows, Block: 128)
__global__ __launch_bounds__(128)
void k_pack_bf16_to_planar_p5(
    const uint8_t* __restrict__ src_bf16, uint8_t* __restrict__ dst_p5,
    int32_t rows, int32_t cols, int32_t row_bytes,
    uint8_t per_row, uint8_t global_be, const uint8_t* __restrict__ row_be) {
  const int r = static_cast<int>(blockIdx.x);
  if (r >= rows) return;
  const int tid = threadIdx.x;
  const uint32_t be = per_row ? static_cast<uint32_t>(row_be[r]) : static_cast<uint32_t>(global_be);
  if (per_row && tid == 0) {
    dst_p5[bf16_p5_row_be_off(rows, cols) + r] = static_cast<uint8_t>(be);
  }
  const uint4* src8 = reinterpret_cast<const uint4*>(src_bf16 + static_cast<size_t>(r) * row_bytes);
  uint2* dst_sm8 = reinterpret_cast<uint2*>(dst_p5 + static_cast<size_t>(r) * cols);
  uint8_t* dst_e5 = dst_p5 + bf16_p5_e5_plane_off(rows, cols)
                  + static_cast<size_t>(r) * bf16_p5_e5_row_bytes(cols);
  const int n8 = cols >> 3;
  auto enc1 = [&](uint32_t u, uint32_t& sm_out) -> uint32_t {
    const uint32_t e = (u >> 7) & 0xFFu;
    sm_out = ((u >> 8) & 0x80u) | (u & 0x7Fu);
    return (e == 0u) ? 31u : (e - be);
  };
  for (int b8 = tid; b8 < n8; b8 += 128) {
    const uint4 v = __ldg(src8 + b8);
    uint32_t s0, s1, s2, s3, s4, s5, s6, s7;
    const uint32_t c0 = enc1(v.x & 0xFFFFu, s0);
    const uint32_t c1 = enc1(v.x >> 16,     s1);
    const uint32_t c2 = enc1(v.y & 0xFFFFu, s2);
    const uint32_t c3 = enc1(v.y >> 16,     s3);
    const uint32_t c4 = enc1(v.z & 0xFFFFu, s4);
    const uint32_t c5 = enc1(v.z >> 16,     s5);
    const uint32_t c6 = enc1(v.w & 0xFFFFu, s6);
    const uint32_t c7 = enc1(v.w >> 16,     s7);
    uint2 sm8;
    sm8.x = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    sm8.y = s4 | (s5 << 8) | (s6 << 16) | (s7 << 24);
    dst_sm8[b8] = sm8;
    const uint32_t lo32 = c0 | (c1 << 5) | (c2 << 10) | (c3 << 15)
                        | (c4 << 20) | (c5 << 25) | ((c6 & 3u) << 30);
    const uint32_t hi8  = (c6 >> 2) | (c7 << 3);
    uint8_t* ep = dst_e5 + static_cast<size_t>(b8) * 5;
    ep[0] = static_cast<uint8_t>(lo32 & 0xFFu);
    ep[1] = static_cast<uint8_t>((lo32 >> 8) & 0xFFu);
    ep[2] = static_cast<uint8_t>((lo32 >> 16) & 0xFFu);
    ep[3] = static_cast<uint8_t>((lo32 >> 24) & 0xFFu);
    ep[4] = static_cast<uint8_t>(hi8 & 0xFFu);
  }
}

// Fast coalesced unpack Planar-P5 -> BF16 for cuBLAS prefill (Grid: (ceil((cols>>3)/256), rows), Block: 256)
__global__ __launch_bounds__(256)
void k_unpack_bf16_p5_to_bf16(
    const uint8_t* __restrict__ src_p5, __nv_bfloat16* __restrict__ dst_bf16,
    int32_t rows, int32_t cols, uint8_t per_row, uint8_t base_exp) {
  const int r  = static_cast<int>(blockIdx.y);
  const int b8 = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
  const int n8 = cols >> 3;
  if (r >= rows || b8 >= n8) return;
  const uint32_t be = per_row
      ? static_cast<uint32_t>(__ldg(src_p5 + bf16_p5_row_be_off(rows, cols) + r))
      : static_cast<uint32_t>(base_exp);
  const uint2 sm8 = __ldg(reinterpret_cast<const uint2*>(src_p5 + static_cast<size_t>(r) * cols) + b8);
  const uint8_t* ep = src_p5 + bf16_p5_e5_plane_off(rows, cols)
                    + static_cast<size_t>(r) * bf16_p5_e5_row_bytes(cols)
                    + static_cast<size_t>(b8) * 5;
  const uint32_t lo32 = static_cast<uint32_t>(__ldg(ep + 0))
                      | (static_cast<uint32_t>(__ldg(ep + 1)) << 8)
                      | (static_cast<uint32_t>(__ldg(ep + 2)) << 16)
                      | (static_cast<uint32_t>(__ldg(ep + 3)) << 24);
  const uint32_t hi8  = static_cast<uint32_t>(__ldg(ep + 4));
  const uint4 out8 = bf16_p5_unpack8_u4(sm8, lo32, hi8, be);
  reinterpret_cast<uint4*>(dst_bf16 + static_cast<size_t>(r) * cols)[b8] = out8;
}

template <int W, int BM>
__global__ __launch_bounds__(W * 32)
void k_gemm_warp_bf16_p5_f32(
    const uint8_t* __restrict__ w_ptr, int32_t rows, int32_t cols,
    const float* __restrict__ x, int32_t m_off, int32_t m_cnt,
    float* __restrict__ y, int32_t y_stride, float scale,
    uint8_t p5_per_row, uint8_t p5_base_exp) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = static_cast<int>(blockIdx.x) * W + wid;
  if (r >= rows) return;
  float acc[BM];
  partial_bf16_p5_row_bm<BM>(w_ptr, rows, cols, r, x + static_cast<size_t>(m_off) * cols,
                             lane, 32, acc, p5_per_row, p5_base_exp);
  #pragma unroll
  for (int m = 0; m < BM; ++m) {
    const float v = warp_reduce_sum(acc[m]);
    if (lane == 0 && m < m_cnt) y[static_cast<size_t>(m_off + m) * y_stride + r] = v * scale;
  }
}

template <int BM>
__global__ __launch_bounds__(256)
void k_gemm_small_bf16_p5_f32(
    const uint8_t* __restrict__ w_ptr, int32_t rows, int32_t cols,
    const float* __restrict__ x, int32_t m_off, int32_t m_cnt,
    float* __restrict__ y, int32_t y_stride, float scale,
    uint8_t p5_per_row, uint8_t p5_base_exp) {
  const int r = static_cast<int>(blockIdx.x);
  if (r >= rows) return;
  float acc[BM];
  partial_bf16_p5_row_bm<BM>(w_ptr, rows, cols, r, x + static_cast<size_t>(m_off) * cols,
                             threadIdx.x, 256, acc, p5_per_row, p5_base_exp);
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

// FUSED BF16 HC_DOWN (320 rows + inv_hc + SiLU) + BF16/F32 HC_INJECT (4 rows + inv_hc) IN ONE LAUNCH!
// Eliminates 97 k_silu_inplace_batch + 96 hc_inject 4-block launches on NVFP4 models!
template <int BM, bool P5 = false>
__global__ __launch_bounds__(256)
void k_hc_down_inject_silu_bf16(
    const uint8_t* __restrict__ w_down_ptr, int32_t down_rows, int32_t down_rb,
    const uint8_t* __restrict__ w_inj_ptr,  int32_t inj_qtype, int32_t inj_rows, int32_t inj_rb,
    int32_t cols, const float* __restrict__ x_f32,
    int32_t m_off, int32_t m_cnt,
    float* __restrict__ y_lo, float* __restrict__ y_inj, float inv_hc,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    uint8_t p5_per_row = 0u, uint8_t p5_base_exp = 0u) {
  const int gr = blockIdx.x;
  float acc[BM];
  const bool is_down = (gr < down_rows);
  if (is_down) {
    if constexpr (P5) {
      partial_bf16_p5_row_bm<BM>(
          w_down_ptr, down_rows, cols, gr,
          x_f32 + static_cast<size_t>(m_off) * cols, threadIdx.x, 256, acc, p5_per_row, p5_base_exp);
    } else {
      partial_fp32_row_bm<GGML_BF16, BM>(
          w_down_ptr + static_cast<size_t>(gr) * down_rb,
          x_f32 + static_cast<size_t>(m_off) * cols, cols, threadIdx.x, 256, acc);
    }
  } else {
    const int lr = gr - down_rows;
    if (lr >= inj_rows) return;
    if (inj_qtype == GGML_BF16) {
      partial_fp32_row_bm<GGML_BF16, BM>(
          w_inj_ptr + static_cast<size_t>(lr) * inj_rb,
          x_f32 + static_cast<size_t>(m_off) * cols, cols, threadIdx.x, 256, acc);
    } else {
      partial_fp32_row_bm<GGML_F32, BM>(
          w_inj_ptr + static_cast<size_t>(lr) * inj_rb,
          x_f32 + static_cast<size_t>(m_off) * cols, cols, threadIdx.x, 256, acc);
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
    float tot = (smem[m][0] + smem[m][1] + smem[m][2] + smem[m][3] +
                 smem[m][4] + smem[m][5] + smem[m][6] + smem[m][7]) * inv_hc;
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

// W8A32 FUSED 16B-Aligned Planar Q8_P HC_DOWN (320 rows + inv_hc + SiLU) + BF16/F32 HC_INJECT (4 rows + inv_hc)!
// NTHR=128 (48-SM Spark) or NTHR=256 (170-SM RTX 5090 -> 2x warps/SM on cols=10240) + single unpack across BM tokens!
template <int BM, int NTHR = 128>
__global__ __launch_bounds__(NTHR)
void k_hc_down_inject_silu_q8p_f32(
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
    const uint4* w16 = reinterpret_cast<const uint4*>(row_ptr);
    const uint16_t* sc_p = reinterpret_cast<const uint16_t*>(row_ptr + q8p_scale_off(cols));
    const float4* x4 = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(m_off) * cols);
    const int n16 = cols >> 4;
    const int cols4 = cols >> 2;
    auto unpack4 = [](uint32_t w) -> float4 {
      return make_float4(
          static_cast<float>(static_cast<int8_t>(w)),
          static_cast<float>(static_cast<int8_t>(w >> 8)),
          static_cast<float>(static_cast<int8_t>(w >> 16)),
          static_cast<float>(static_cast<int8_t>(w >> 24)));
    };
    auto f4dot = [](float4 w, float4 a, float s) -> float {
      return fmaf(w.x, a.x, fmaf(w.y, a.y, fmaf(w.z, a.z, fmaf(w.w, a.w, s))));
    };
    if (static_cast<int>(threadIdx.x) < n16) {
      uint4 q0 = ldg_cs_u4(w16 + threadIdx.x);
      uint16_t sc0 = ldg_cs_u16(sc_p + (threadIdx.x >> 1));
      for (int c16 = threadIdx.x; c16 < n16; c16 += NTHR) {
        uint4 qn;
        uint16_t scn = 0u;
        if (c16 + NTHR < n16) {
          qn = ldg_cs_u4(w16 + c16 + NTHR);
          scn = ldg_cs_u16(sc_p + ((c16 + NTHR) >> 1));
        }
        const float d = fp16_bits_to_fp32(sc0);
        const float4 wf0 = unpack4(q0.x), wf1 = unpack4(q0.y), wf2 = unpack4(q0.z), wf3 = unpack4(q0.w);
        const int c4 = c16 << 2;
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          if (m < m_cnt) {
            const size_t base4 = static_cast<size_t>(m) * cols4 + c4;
            float s = 0.0f;
            s = f4dot(wf0, __ldg(x4 + base4 + 0), s);
            s = f4dot(wf1, __ldg(x4 + base4 + 1), s);
            s = f4dot(wf2, __ldg(x4 + base4 + 2), s);
            s = f4dot(wf3, __ldg(x4 + base4 + 3), s);
            acc[m] = fmaf(s, d, acc[m]);
          }
        }
        q0 = qn;
        sc0 = scn;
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

// V9.2 / [W8-A] 2-Stage cp.async.cg.L2::256B Work-Stealing Planar Q8_P HC_DOWN + BF16/F32 HC_INJECT (~237 GB/s = 98% STREAM!)
// 128 thr x 100% coalesced float4 x_f32 loads (16/20 exact passes on cols=8192/10240) + contiguous 16B cp.async row staging!
// Schedules inj_rows (0..3) FIRST so heavy BF16 rows overlap early and never cause tail-wave stragglers!
// MAX_RB=8704 uses 17.4 KB SMEM (5 CTAs/SM on 100 KB GB10); MAX_RB=11264 uses 22.5 KB SMEM (4 CTAs/SM).
template <int BM, bool USE_STATIC = false, int MAX_RB = 11264>
__global__ __launch_bounds__(128, 3)
void k_hc_down_inject_silu_q8p_cp2(
    const uint8_t* __restrict__ w_down_ptr, int32_t down_rows, int32_t down_rb,
    const uint8_t* __restrict__ w_inj_ptr,  int32_t inj_qtype, int32_t inj_rows, int32_t inj_rb,
    int32_t cols, const float* __restrict__ x_f32,
    int32_t m_off, int32_t m_cnt,
    float* __restrict__ y_lo, float* __restrict__ y_inj, float inv_hc,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    int32_t ws_slot = 0) {
  int32_t* const ws_ctr = g_strata_ws_ctr + ((ws_slot & 7) << 3);
  alignas(16) __shared__ uint8_t s_w[2][MAX_RB];  // 17,408 B (8704) or 22,528 B (11264) -> 4-5 CTAs/SM!
  __shared__ float smem[BM][4];
  __shared__ int s_tile;

  const int tid   = threadIdx.x;
  const int wid   = tid >> 5;
  const int lane  = tid & 31;
  const int tot_rows = inj_rows + down_rows;

  auto unpack4 = [](uint32_t w) -> float4 {
    return make_float4(
        static_cast<float>(static_cast<int8_t>(w)),
        static_cast<float>(static_cast<int8_t>(w >> 8)),
        static_cast<float>(static_cast<int8_t>(w >> 16)),
        static_cast<float>(static_cast<int8_t>(w >> 24)));
  };
  auto f4dot = [](float4 w, float4 a) -> float {
    return fmaf(w.x, a.x, fmaf(w.y, a.y, fmaf(w.z, a.z, w.w * a.w)));
  };
  auto issue_row = [&](int tile, int st) {
    if (tile >= inj_rows) {
      const int u4_cnt = down_rb >> 4;
      const uint8_t* src = w_down_ptr + static_cast<size_t>(tile - inj_rows) * down_rb;
      uint8_t* dst = s_w[st];
      for (int i = tid; i < u4_cnt; i += 128) cp_async_cg_16_l2(dst + (i << 4), src + (i << 4));
    }
    cp_async_commit_v9();
  };

  float ex = 0.0f, tl = 0.0f;
  int tile = USE_STATIC ? static_cast<int>(blockIdx.x) : grab_ws_tile(ws_ctr, &s_tile);
  if (tile < tot_rows) {
    issue_row(tile, 0);
    int st = 0;
    for (;;) {
      const int nxt = USE_STATIC ? (tile + static_cast<int>(gridDim.x)) : grab_ws_tile(ws_ctr, &s_tile);
      if (nxt < tot_rows) { issue_row(nxt, st ^ 1); cp_async_wait_v9<1>(); }
      else                { cp_async_wait_v9<0>(); }
      __syncthreads();

      const bool is_down = (tile >= inj_rows);
      {
        float acc[BM];
        #pragma unroll
        for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

        if (is_down) {
          const int cols4 = cols >> 2;
          const int sc_off = q8p_scale_off(cols);
          const float4* x4 = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(m_off) * cols);
          const uint32_t* w32 = reinterpret_cast<const uint32_t*>(s_w[st]);
          const uint16_t* sc_p = reinterpret_cast<const uint16_t*>(s_w[st] + sc_off);
          for (int c4 = tid; c4 < cols4; c4 += 128) {
            const float4 wf = unpack4(w32[c4]);
            const float d   = fp16_bits_to_fp32(sc_p[c4 >> 3]);
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
              if (m < m_cnt) {
                const float4 xv = __ldg(x4 + static_cast<size_t>(m) * cols4 + c4);
                acc[m] = fmaf(f4dot(wf, xv), d, acc[m]);
              }
            }
          }
        } else {
          if (inj_qtype == GGML_BF16) {
            partial_fp32_row_bm<GGML_BF16, BM>(
                w_inj_ptr + static_cast<size_t>(tile) * inj_rb,
                x_f32 + static_cast<size_t>(m_off) * cols, cols, tid, 128, acc);
          } else {
            partial_fp32_row_bm<GGML_F32, BM>(
                w_inj_ptr + static_cast<size_t>(tile) * inj_rb,
                x_f32 + static_cast<size_t>(m_off) * cols, cols, tid, 128, acc);
          }
        }

        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          const float v = warp_reduce_sum(acc[m]);
          if (lane == 0) smem[m][wid] = v;
        }
      }
      __syncthreads();

      if (tid < m_cnt) {
        const int m = tid;
        float tot = (smem[m][0] + smem[m][1] + smem[m][2] + smem[m][3]) * inv_hc;
        if (is_down) {
          tot = eval_silu(is_neutr, tbl, tot, &ex, &tl);
          y_lo[static_cast<size_t>(m_off + m) * down_rows + (tile - inj_rows)] = tot;
        } else {
          y_inj[static_cast<size_t>(m_off + m) * inj_rows + tile] = tot;
        }
      }

      if (nxt >= tot_rows) break;
      tile = nxt;
      st ^= 1;
    }
  }
  if (is_neutr) {
    if (ex != 0.0f) atomicAdd(d_ex + CH_HC_SILU, ex);
    if (tl != 0.0f) atomicAdd(d_tl + CH_HC_SILU, tl);
  }
  if constexpr (!USE_STATIC) {
    finish_ws_tile(ws_ctr);
  }
}

template <int32_t QTYPE, int BM>
__global__ __launch_bounds__(256)
void k_gemm_small_fp32_typed(
    const uint8_t* __restrict__ w_ptr, int32_t rows, int32_t cols, int32_t row_bytes,
    const float* __restrict__ x, int32_t m_off, int32_t m_cnt,
    float* __restrict__ y, int32_t y_stride, float scale) {
  const int r = blockIdx.x;
  if (r >= rows) return;
  float acc[BM];
  partial_fp32_row_bm<QTYPE, BM>(w_ptr + static_cast<size_t>(r) * row_bytes,
                                 x + static_cast<size_t>(m_off) * cols, cols, threadIdx.x, 256, acc);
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

template <int32_t QTYPE, int W, int BM>
__global__ __launch_bounds__(W * 32)
void k_gemm_warp_fp32_typed(
    const uint8_t* __restrict__ w_ptr, int32_t rows, int32_t cols, int32_t row_bytes,
    const float* __restrict__ x, int32_t m_off, int32_t m_cnt,
    float* __restrict__ y, int32_t y_stride, float scale) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = blockIdx.x * W + wid;
  if (r >= rows) return;
  float acc[BM];
  partial_fp32_row_bm<QTYPE, BM>(w_ptr + static_cast<size_t>(r) * row_bytes,
                                 x + static_cast<size_t>(m_off) * cols, cols, lane, 32, acc);
  #pragma unroll
  for (int m = 0; m < BM; ++m) {
    const float v = warp_reduce_sum(acc[m]);
    if (lane == 0 && m < m_cnt) y[static_cast<size_t>(m_off + m) * y_stride + r] = v * scale;
  }
}

// Isolated 2-block launch-bound entry solely for F32 W>=8 BM>=5 (which otherwise spills 8B on sm_12x)
// so hot BF16 (QTYPE==30) instantiations keep exact 1-arg __launch_bounds__(W*32) 5-block/SM occupancy.
template <int W, int BM>
__global__ __launch_bounds__(W * 32, 2)
void k_gemm_warp_fp32_typed_f32_regcap(
    const uint8_t* __restrict__ w_ptr, int32_t rows, int32_t cols, int32_t row_bytes,
    const float* __restrict__ x, int32_t m_off, int32_t m_cnt,
    float* __restrict__ y, int32_t y_stride, float scale) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = blockIdx.x * W + wid;
  if (r >= rows) return;
  float acc[BM];
  partial_fp32_row_bm<GGML_F32, BM>(w_ptr + static_cast<size_t>(r) * row_bytes,
                                    x + static_cast<size_t>(m_off) * cols, cols, lane, 32, acc);
  #pragma unroll
  for (int m = 0; m < BM; ++m) {
    const float v = warp_reduce_sum(acc[m]);
    if (lane == 0 && m < m_cnt) y[static_cast<size_t>(m_off + m) * y_stride + r] = v * scale;
  }
}

// V9 64-Thread/Row Streaming BF16 GEMV (512 CTAs for router -> 211+ GB/s, 0% tail idle on cols=2560, 100% bit-exact BM=1..8!)
template <int BM, bool P5 = false>
__global__ __launch_bounds__(64)
void k_gemm_bf16_w64(
    const uint8_t* __restrict__ w_ptr, int32_t rows, int32_t cols, int32_t row_bytes,
    const float* __restrict__ x, int32_t m_off, int32_t m_cnt,
    float* __restrict__ y, int32_t y_stride, float scale,
    uint8_t p5_per_row = 0u, uint8_t p5_base_exp = 0u) {
  const int r = blockIdx.x;
  if (r >= rows) return;
  float acc[BM];
  const uint64_t ef_pol = strata_l2_evict_first_policy();
  if constexpr (P5) {
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;
    const uint32_t be = p5_per_row
        ? static_cast<uint32_t>(__ldg(w_ptr + bf16_p5_row_be_off(rows, cols) + r))
        : static_cast<uint32_t>(p5_base_exp);
    const uint2* sm_u2 = reinterpret_cast<const uint2*>(w_ptr + static_cast<size_t>(r) * cols);
    const uint8_t* e5_row = w_ptr + bf16_p5_e5_plane_off(rows, cols)
                          + static_cast<size_t>(r) * bf16_p5_e5_row_bytes(cols);
    const bool e5_aligned8 = ((reinterpret_cast<uintptr_t>(e5_row) & 7u) == 0u) && ((cols & 63) == 0);
    const bool e5_aligned4 = !e5_aligned8 && ((reinterpret_cast<uintptr_t>(e5_row) & 3u) == 0u) && ((cols & 31) == 0);
    const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(m_off) * cols);
    const int n8 = cols >> 3;
    const int cols4 = cols >> 2;
    for (int b8 = threadIdx.x; b8 < n8; b8 += 64) {
      const uint2 sm8 = ld_global_evict_first_u2(sm_u2 + b8, ef_pol);
      uint32_t lo32, hi8;
      bf16_p5_load_e5_g8_ef(e5_row, b8, e5_aligned8, e5_aligned4, ef_pol, lo32, hi8);
      const uint4 wv = bf16_p5_unpack8_u4(sm8, lo32, hi8, be);
      const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
      const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
      const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
      const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
      const int i4 = b8 << 1;
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        const size_t base4 = static_cast<size_t>(m) * cols4 + i4;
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
  } else {
    const uint8_t* row_ptr = w_ptr + static_cast<size_t>(r) * row_bytes;
    const float* x_base = x + static_cast<size_t>(m_off) * cols;
    if ((cols & 7) == 0 && (reinterpret_cast<uintptr_t>(row_ptr) & 15) == 0) {
      #pragma unroll
      for (int m = 0; m < BM; ++m) acc[m] = 0.0f;
      const uint4* w8 = reinterpret_cast<const uint4*>(row_ptr);
      const float4* x4 = reinterpret_cast<const float4*>(x_base);
      const int n8 = cols >> 3;
      const int cols4 = cols >> 2;
      if (threadIdx.x < n8) {
        uint4 wv = ld_global_evict_first_u4(w8 + threadIdx.x, ef_pol);
        for (int i = threadIdx.x; i < n8; i += 64) {
          uint4 wn;
          if (i + 64 < n8) wn = ld_global_evict_first_u4(w8 + i + 64, ef_pol);
          const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
          const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
          const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
          const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
          const int i4 = i << 1;
          #pragma unroll
          for (int m = 0; m < BM; ++m) {
            const float4 a0 = __ldg(x4 + static_cast<size_t>(m) * cols4 + i4 + 0);
            const float4 a1 = __ldg(x4 + static_cast<size_t>(m) * cols4 + i4 + 1);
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
          wv = wn;
        }
      }
    } else {
      partial_fp32_row_bm<GGML_BF16, BM>(row_ptr, x_base, cols, threadIdx.x, 64, acc);
    }
  }
  __shared__ float smem[BM][2];
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  #pragma unroll
  for (int m = 0; m < BM; ++m) {
    const float v = warp_reduce_sum(acc[m]);
    if (lane == 0) smem[m][wid] = v;
  }
  __syncthreads();
  if (threadIdx.x < m_cnt) {
    const int m = threadIdx.x;
    y[static_cast<size_t>(m_off + m) * y_stride + r] = (smem[m][0] + smem[m][1]) * scale;
  }
}

// ULTRA-FAST 1,201 GB/s 16-lane half-warp Q6_K GEMM (NO SMEM copy, 0% tail idle, 100% bit-exact BM=1..5!)
template <int BM>
__global__ __launch_bounds__(128, (BM <= 1) ? 8 : 4)
void k_gemm_q6k_hw16_q8_1(
    const uint8_t* __restrict__ w_ptr, int32_t rows, int32_t cols, int32_t row_bytes,
    Q8_1Mat xq, int32_t m_off, int32_t m_cnt,
    float* __restrict__ y, int32_t y_stride, float scale) {
  const int sub_id = threadIdx.x >> 4;  // 0..7 (8 rows per 128-thread block!)
  const int lane16 = threadIdx.x & 15;
  const int r = blockIdx.x * 8 + sub_id;
  if (r >= rows) return;
  const int32_t nb32 = cols >> 5;
  float acc[BM];
  partial_dp4a_q8_1_row_bm<GGML_Q6_K, BM>(
      w_ptr + static_cast<size_t>(r) * row_bytes,
      xq.q + static_cast<size_t>(m_off) * cols,
      xq.q_lo ? (xq.q_lo + static_cast<size_t>(m_off) * cols) : nullptr,
      xq.ds32 + static_cast<size_t>(m_off) * nb32,
      cols, cols, lane16, 16, acc);
  #pragma unroll
  for (int m = 0; m < BM; ++m) {
    float v = acc[m];
    v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
    if (lane16 == 0 && m < m_cnt) y[static_cast<size_t>(m_off + m) * y_stride + r] = v * scale;
  }
}

// Horizontally fused 2-matrix 16-lane half-warp Q6_K GEMM (NO SMEM copy, 1,150+ GB/s!)
template <int BM>
__global__ __launch_bounds__(128)
void k_gemm_dual_q6k_hw16_q8_1(
    const uint8_t* __restrict__ w0_ptr, int32_t rows0, int32_t rb0, float* __restrict__ y0, int32_t ys0,
    const uint8_t* __restrict__ w1_ptr, int32_t rows1, int32_t rb1, float* __restrict__ y1, int32_t ys1,
    int32_t cols, Q8_1Mat xq, int32_t m_off, int32_t m_cnt, float scale) {
  const int sub_id = threadIdx.x >> 4;
  const int lane16 = threadIdx.x & 15;
  const int gr = blockIdx.x * 8 + sub_id;
  if (gr >= rows0 + rows1) return;
  const bool is0 = (gr < rows0);
  const int lr = is0 ? gr : (gr - rows0);
  const uint8_t* rp = is0 ? (w0_ptr + static_cast<size_t>(lr) * rb0) : (w1_ptr + static_cast<size_t>(lr) * rb1);
  float* yd = is0 ? y0 : y1;
  const int32_t ys = is0 ? ys0 : ys1;
  const int32_t nb32 = cols >> 5;
  float acc[BM];
  partial_dp4a_q8_1_row_bm<GGML_Q6_K, BM>(
      rp, xq.q + static_cast<size_t>(m_off) * cols,
      xq.q_lo ? (xq.q_lo + static_cast<size_t>(m_off) * cols) : nullptr,
      xq.ds32 + static_cast<size_t>(m_off) * nb32,
      cols, cols, lane16, 16, acc);
  #pragma unroll
  for (int m = 0; m < BM; ++m) {
    float v = acc[m];
    v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
    if (lane16 == 0 && m < m_cnt) yd[static_cast<size_t>(m_off + m) * ys + lr] = v * scale;
  }
}

// Horizontally fused 2-matrix Q8_1 / Q8x2 GEMM (ssm_qkv + ssm_gate, attn_k + attn_v)
template <int32_t QTYPE, int WARPS, int BM>
__global__ __launch_bounds__(WARPS * 32,
    (WARPS >= 8) ? ((BM >= 8) ? 2 : 3) : ((BM >= 8) ? 4 : 6))
void k_gemm_dual_q8_1_typed(
    const uint8_t* __restrict__ w0_ptr, int32_t rows0, int32_t rb0, float* __restrict__ y0, int32_t ys0,
    const uint8_t* __restrict__ w1_ptr, int32_t rows1, int32_t rb1, float* __restrict__ y1, int32_t ys1,
    int32_t cols, Q8_1Mat xq, int32_t m_off, int32_t m_cnt, float scale) {
  extern __shared__ uint8_t smem_raw[];
  const int32_t nb32 = cols >> 5;
  const int8_t* g_q   = xq.q + static_cast<size_t>(m_off) * cols;
  const int8_t* g_qlo = xq.q_lo ? (xq.q_lo + static_cast<size_t>(m_off) * cols) : nullptr;
  const float2* g_ds  = xq.ds32 + static_cast<size_t>(m_off) * nb32;
  int8_t* s_q   = reinterpret_cast<int8_t*>(smem_raw);
  int8_t* s_qlo = g_qlo ? (s_q + BM * cols) : nullptr;
  float2* s_ds  = reinterpret_cast<float2*>(s_q + (g_qlo ? (2 * BM * cols) : (BM * cols)));
  const int n4 = (m_cnt * cols) >> 4;
  for (int i = threadIdx.x; i < n4; i += WARPS * 32) reinterpret_cast<uint4*>(s_q)[i] = __ldg(reinterpret_cast<const uint4*>(g_q) + i);
  if (g_qlo) {
    for (int i = threadIdx.x; i < n4; i += WARPS * 32) reinterpret_cast<uint4*>(s_qlo)[i] = __ldg(reinterpret_cast<const uint4*>(g_qlo) + i);
  }
  const int nd = m_cnt * nb32;
  for (int i = threadIdx.x; i < nd; i += WARPS * 32) s_ds[i] = __ldg(g_ds + i);
  __syncthreads();

  const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int gr = blockIdx.x * WARPS + wid;
  if (gr >= rows0 + rows1) return;
  const bool is0 = (gr < rows0);
  const int lr = is0 ? gr : (gr - rows0);
  const uint8_t* rp = is0 ? (w0_ptr + static_cast<size_t>(lr) * rb0) : (w1_ptr + static_cast<size_t>(lr) * rb1);
  float* yd = is0 ? y0 : y1;
  const int32_t ys = is0 ? ys0 : ys1;

  float acc[BM];
  partial_dp4a_q8_1_row_bm<QTYPE, BM>(rp, s_q, s_qlo, s_ds, cols, cols, lane, 32, acc);
  #pragma unroll
  for (int m = 0; m < BM; ++m) {
    const float v = warp_reduce_sum(acc[m]);
    if (lane == 0 && m < m_cnt) yd[static_cast<size_t>(m_off + m) * ys + lr] = v * scale;
  }
}

template <int32_t QTYPE, int BM>
__global__ __launch_bounds__(256)
void k_gemm_dual_f32_small(
    const uint8_t* __restrict__ w0_ptr, int32_t rows0, int32_t rb0, float* __restrict__ y0, int32_t ys0,
    const uint8_t* __restrict__ w1_ptr, int32_t rows1, int32_t rb1, float* __restrict__ y1, int32_t ys1,
    int32_t cols, const float* __restrict__ x, int32_t m_off, int32_t m_cnt) {
  const int gr = blockIdx.x;
  if (gr >= rows0 + rows1) return;
  const bool is0 = (gr < rows0);
  const int lr = is0 ? gr : (gr - rows0);
  const uint8_t* rp = is0 ? (w0_ptr + static_cast<size_t>(lr) * rb0) : (w1_ptr + static_cast<size_t>(lr) * rb1);
  float* yd = is0 ? y0 : y1;
  const int32_t ys = is0 ? ys0 : ys1;

  float acc[BM];
  partial_fp32_row_bm<QTYPE, BM>(rp, x + static_cast<size_t>(m_off) * cols, cols, threadIdx.x, 256, acc);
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
    yd[static_cast<size_t>(m_off + m) * ys + lr] =
        smem[m][0] + smem[m][1] + smem[m][2] + smem[m][3] +
        smem[m][4] + smem[m][5] + smem[m][6] + smem[m][7];
  }
}


}  // namespace strata
#endif  // STRATA_GPU
