// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/glimmer/strata_glimmer_cublaslt_nvfp4.cuh (inside namespace glimmer_cublaslt_nvfp4).
// =============================================================================
// 1. Zero-Spill Offline Weight Scale Swizzle Kernel: Linear -> F8_128x4
// =============================================================================

// Swizzles linear [rows, K/16] UE4M3 scales into cuBLASLt F8_128x4 layout.
// Iterates over output uint32_t words for 100% coalesced 128B warp stores and
// automatic zero-padding of all rows >= rows and k_blk >= K/16.
__global__ __launch_bounds__(256, 2)
void k_swizzle_ue4m3_scales_128x4(
    const uint8_t* __restrict__ src_linear,  // [rows, K/16] row-major UE4M3
    uint32_t*      __restrict__ dst_128x4,   // [num_r_tiles * num_k_tiles * 128] uint32_t
    int32_t rows,
    int32_t K) {
  const int32_t k_scales    = K >> 4;
  const int32_t num_r_tiles = (rows + 127) >> 7;
  const int32_t num_k_tiles = (k_scales + 3) >> 2;
  const size_t  total_words = static_cast<size_t>(num_r_tiles) *
                              static_cast<size_t>(num_k_tiles) * 128ull;

  const size_t tid    = static_cast<size_t>(blockIdx.x) * 256ull + static_cast<size_t>(threadIdx.x);
  const size_t stride = static_cast<size_t>(gridDim.x) * 256ull;

  for (size_t widx = tid; widx < total_words; widx += stride) {
    const size_t atom_idx = widx >> 7;
    const int32_t in_atom = static_cast<int32_t>(widx & 127ull);
    const int32_t r_sub   = in_atom >> 2;   // 0..31
    const int32_t r_grp   = in_atom & 3;    // 0..3

    const int32_t row_tile = static_cast<int32_t>(atom_idx / static_cast<size_t>(num_k_tiles));
    const int32_t k_tile   = static_cast<int32_t>(atom_idx - static_cast<size_t>(row_tile) *
                                                  static_cast<size_t>(num_k_tiles));

    const int32_t row   = (row_tile << 7) + (r_grp << 5) + r_sub;
    const int32_t k_blk = k_tile << 2;

    uint32_t word = 0u;
    if (row < rows) {
      const uint8_t* row_ptr = src_linear + static_cast<size_t>(row) * static_cast<size_t>(k_scales);
      if (k_blk + 4 <= k_scales) {
        const uint8_t b0 = __ldg(row_ptr + k_blk + 0);
        const uint8_t b1 = __ldg(row_ptr + k_blk + 1);
        const uint8_t b2 = __ldg(row_ptr + k_blk + 2);
        const uint8_t b3 = __ldg(row_ptr + k_blk + 3);
        word = static_cast<uint32_t>(b0)
             | (static_cast<uint32_t>(b1) << 8)
             | (static_cast<uint32_t>(b2) << 16)
             | (static_cast<uint32_t>(b3) << 24);
      } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          if (k_blk + i < k_scales) {
            word |= static_cast<uint32_t>(__ldg(row_ptr + k_blk + i)) << (i * 8);
          }
        }
      }
    }
    dst_128x4[widx] = word;
  }
}

// =============================================================================
// 1b. Direct Glimmer Planar-P6 / Planar-8 -> cuBLASLt NVFP4 GPU Converters
// =============================================================================

// Unpacks Glimmer warp-direct q_tiles ([n_row_tiles, n_k128_tiles, 32] uint4[2])
// directly to row-major [N, K/2] packed E2M1 for cuBLASLt.
__global__ __launch_bounds__(256, 2)
void k_unpack_planar_q_to_rowmajor(
    const uint8_t* __restrict__ src_q_tiles,
    uint8_t*       __restrict__ dst_q_rowmajor,
    int32_t N,
    int32_t K,
    int32_t n_row_tiles,
    int32_t n_k128) {
  const int32_t tid      = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_loc = tid >> 5;
  const int32_t lane     = tid & 31;
  const int32_t tile_idx = static_cast<int32_t>(blockIdx.x) * 8 + warp_loc;
  const int32_t total    = n_row_tiles * n_k128;
  if (tile_idx >= total) return;

  const int32_t rg   = tile_idx / n_k128;
  const int32_t k128 = tile_idx - rg * n_k128;
  const int32_t t4   = lane & 3;
  const int32_t r0   = rg * 16 + (lane >> 2);
  const int32_t r8   = r0 + 8;
  const int32_t q_rb = K >> 1;
  const int32_t kb   = k128 * 64;

  const uint4* in = reinterpret_cast<const uint4*>(
      src_q_tiles + static_cast<size_t>(tile_idx) * 1024ull);
  const uint4 q0 = __ldg(in + lane * 2 + 0);
  const uint4 q1 = __ldg(in + lane * 2 + 1);

  auto store_u32 = [&](int32_t row, int32_t byte_off, uint32_t v) {
    if (row < N && byte_off + 4 <= q_rb) {
      *reinterpret_cast<uint32_t*>(
          dst_q_rowmajor + static_cast<size_t>(row) * static_cast<size_t>(q_rb) + byte_off) = v;
    }
  };
  store_u32(r0, kb +  0 + (t4 << 2), q0.x);
  store_u32(r8, kb +  0 + (t4 << 2), q0.y);
  store_u32(r0, kb + 16 + (t4 << 2), q0.z);
  store_u32(r8, kb + 16 + (t4 << 2), q0.w);
  store_u32(r0, kb + 32 + (t4 << 2), q1.x);
  store_u32(r8, kb + 32 + (t4 << 2), q1.y);
  store_u32(r0, kb + 48 + (t4 << 2), q1.z);
  store_u32(r8, kb + 48 + (t4 << 2), q1.w);
}

// Unpacks Glimmer Planar-P6 (192B/tile) or Planar-8 (256B/tile) s_tiles
// directly into cuBLASLt F8_128x4 swizzled scale layout with zero-padding.
template <bool P6>
__global__ __launch_bounds__(256, 2)
void k_unpack_planar_s_to_128x4(
    const uint8_t* __restrict__ src_s_tiles,
    uint32_t*      __restrict__ dst_128x4,
    int32_t N,
    int32_t K,
    int32_t n_k256,
    uint8_t p6_base_off) {
  const int32_t k_scales    = K >> 4;
  const int32_t num_r_tiles = (N + 127) >> 7;
  const int32_t num_k_tiles = (k_scales + 3) >> 2;
  const size_t  total_words = static_cast<size_t>(num_r_tiles) *
                              static_cast<size_t>(num_k_tiles) * 128ull;
  const uint32_t bo4 = static_cast<uint32_t>(p6_base_off) * 0x01010101u;

  const size_t tid    = static_cast<size_t>(blockIdx.x) * 256ull + static_cast<size_t>(threadIdx.x);
  const size_t stride = static_cast<size_t>(gridDim.x) * 256ull;

  for (size_t widx = tid; widx < total_words; widx += stride) {
    const size_t  atom_idx = widx >> 7;
    const int32_t in_atom  = static_cast<int32_t>(widx & 127ull);
    const int32_t r_sub    = in_atom >> 2;
    const int32_t r_grp    = in_atom & 3;
    const int32_t row_tile = static_cast<int32_t>(atom_idx / static_cast<size_t>(num_k_tiles));
    const int32_t k_tile   = static_cast<int32_t>(atom_idx - static_cast<size_t>(row_tile) *
                                                  static_cast<size_t>(num_k_tiles));
    const int32_t row      = (row_tile << 7) + (r_grp << 5) + r_sub;
    const int32_t k_blk    = k_tile << 2;

    uint32_t word = 0u;
    if (row < N && k_blk < k_scales) {
      const int32_t rg      = row >> 4;
      const int32_t r_loc   = row & 15;
      const int32_t idx     = ((r_loc & 7) << 1) | (r_loc >> 3);  // exact inverse of k_repack_s_tiles
      const int32_t k256    = k_blk >> 4;
      const int32_t q_in_16 = (k_blk >> 2) & 3;  // which group of 4 scales inside 16
      const size_t  t_idx   = static_cast<size_t>(rg) * static_cast<size_t>(n_k256) +
                              static_cast<size_t>(k256);

      if constexpr (P6) {
        const uint32_t* in = reinterpret_cast<const uint32_t*>(src_s_tiles + t_idx * 192ull);
        const uint32_t w0 = __ldg(in +  0 + idx);
        const uint32_t w1 = __ldg(in + 16 + idx);
        const uint32_t w2 = __ldg(in + 32 + idx);
        if (q_in_16 == 0)      word = detail::unpack_p6_4(w0, bo4);
        else if (q_in_16 == 1) word = detail::unpack_p6_4((w0 >> 24) | (w1 << 8), bo4);
        else if (q_in_16 == 2) word = detail::unpack_p6_4((w1 >> 16) | (w2 << 16), bo4);
        else                   word = detail::unpack_p6_4(w2 >> 8, bo4);
      } else {
        const uint4* in = reinterpret_cast<const uint4*>(src_s_tiles + t_idx * 256ull);
        const uint4 p = __ldg(in + idx);
        if (q_in_16 == 0)      word = p.x;
        else if (q_in_16 == 1) word = p.y;
        else if (q_in_16 == 2) word = p.z;
        else                   word = p.w;
      }

      // Mask out any out-of-range trailing k_blk lanes if K/16 is not a multiple of 4
      if (k_blk + 4 > k_scales) {
        const int32_t valid = k_scales - k_blk;
        const uint32_t mask = (valid <= 0) ? 0u : ((1u << (valid * 8)) - 1u);
        word &= mask;
      }
    }
    dst_128x4[widx] = word;
  }
}

// =============================================================================
// 2. Atomic-Free Deterministic Dynamic Tensor Amax Reduction (100% Graph Safe)
// =============================================================================

__global__ __launch_bounds__(256, 2)
void k_reduce_amax_bf16_pass1(
    const __nv_bfloat16* __restrict__ src,
    float*               __restrict__ block_amax,
    size_t num_elems) {
  const size_t n_u4   = num_elems >> 3;  // 8 BF16 elements per uint4
  const size_t tid    = static_cast<size_t>(blockIdx.x) * 256ull + static_cast<size_t>(threadIdx.x);
  const size_t stride = static_cast<size_t>(gridDim.x) * 256ull;

  float am = 0.0f;
  const uint4* p4 = reinterpret_cast<const uint4*>(src);
  for (size_t i = tid; i < n_u4; i += stride) {
    const uint4 u = __ldg(p4 + i);
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
  }

  am = detail::warp_reduce_max(am);
  __shared__ float s_wmax[8];
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  if (lane == 0) s_wmax[warp] = am;
  __syncthreads();

  if (warp == 0) {
    float v = (lane < 8) ? s_wmax[lane] : 0.0f;
    v = detail::warp_reduce_max(v);
    if (lane == 0) block_amax[blockIdx.x] = v;
  }
}

__global__ __launch_bounds__(256, 2)
void k_finalize_amax_to_s2(
    const float* __restrict__ block_amax,
    int32_t num_blocks,
    float* __restrict__ out_s2,
    float* __restrict__ out_alpha,  // optional: writes s2 * weight_scale_2 if non-null
    float weight_scale_2) {
  float am = 0.0f;
  for (int32_t i = static_cast<int32_t>(threadIdx.x); i < num_blocks; i += 256) {
    am = fmaxf(am, block_amax[i]);
  }
  am = detail::warp_reduce_max(am);
  __shared__ float s_wmax[8];
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  if (lane == 0) s_wmax[warp] = am;
  __syncthreads();

  if (warp == 0) {
    float v = (lane < 8) ? s_wmax[lane] : 0.0f;
    v = detail::warp_reduce_max(v);
    if (lane == 0) {
      // Clamp non-finite amax so one Inf element never poisons s2/alpha across the batch
      const float v_fin = isfinite(v) ? fminf(v, 3.0e38f) : 3.0e38f;
      const float s2 = fmaxf(v_fin * (1.0f / kNvfp4GlobalDenom), kNvfp4MinScale2);
      *out_s2 = s2;
      if (out_alpha) *out_alpha = s2 * weight_scale_2;
    }
  }
}

// Per-segment post-rescale for multi-segment fused weights (2..4 segments: QKV, QKVGate, GateUp).
// Wave 10.6: 2D grid (zero 64-bit div!), 16B uint4 (8 BF16) vectorization + PDL (0B spills).
__global__ __launch_bounds__(256, 2)
void k_rescale_multi_seg_bf16(
    __nv_bfloat16* __restrict__ y,
    int32_t M,
    int32_t N,
    int32_t seg0_end,
    int32_t seg1_end,
    int32_t seg2_end,
    float r1,
    float r2,
    float r3) {
  detail::pdl_wait();
  const int32_t tail_cols = N - seg0_end;
  if (M <= 0 || tail_cols <= 0) {
    detail::pdl_launch_dependents();
    return;
  }

  const int32_t col_tid    = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  const int32_t col_stride = static_cast<int32_t>(gridDim.x) * 256;
  const bool aligned8 = (((seg0_end | seg1_end | seg2_end | N) & 7) == 0) &&
                        ((reinterpret_cast<uintptr_t>(y) & 15u) == 0u);
  const bool aligned2 = (((seg0_end | seg1_end | seg2_end | N) & 1) == 0) &&
                        ((reinterpret_cast<uintptr_t>(y) & 3u) == 0u);

  for (int32_t row = static_cast<int32_t>(blockIdx.y); row < M; row += static_cast<int32_t>(gridDim.y)) {
    __nv_bfloat16* row_ptr = y + static_cast<size_t>(row) * static_cast<size_t>(N);
    if (aligned8) {
      const int32_t tail_v8 = tail_cols >> 3;
      uint4* p4 = reinterpret_cast<uint4*>(row_ptr + seg0_end);
      for (int32_t i = col_tid; i < tail_v8; i += col_stride) {
        const int32_t col = seg0_end + (i << 3);
        const float r = (col < seg1_end) ? r1 : ((col < seg2_end) ? r2 : r3);
        if (r != 1.0f) {
          uint4 u = p4[i];
          __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&u);
          #pragma unroll
          for (int k = 0; k < 4; ++k) {
            const float2 f = __bfloat1622float2(b2[k]);
            b2[k] = __floats2bfloat162_rn(f.x * r, f.y * r);
          }
          p4[i] = u;
        }
      }
    } else if (aligned2) {
      const int32_t tail_pairs = tail_cols >> 1;
      __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(row_ptr + seg0_end);
      for (int32_t i = col_tid; i < tail_pairs; i += col_stride) {
        const int32_t col = seg0_end + (i << 1);
        const float r = (col < seg1_end) ? r1 : ((col < seg2_end) ? r2 : r3);
        if (r != 1.0f) {
          const float2 f = __bfloat1622float2(p2[i]);
          p2[i] = __floats2bfloat162_rn(f.x * r, f.y * r);
        }
      }
    } else {
      for (int32_t i = col_tid; i < tail_cols; i += col_stride) {
        const int32_t col = seg0_end + i;
        const float r = (col < seg1_end) ? r1 : ((col < seg2_end) ? r2 : r3);
        if (r != 1.0f) {
          row_ptr[col] = __float2bfloat16(__bfloat162float(row_ptr[col]) * r);
        }
      }
    }
  }
  detail::pdl_launch_dependents();
}

// Wave 10.6: Fused per-row `d_row_s2[m]` + optional multi-segment ratio rescale in 1
// 2D vectorized uint4 (8 BF16/thread) PDL launch (zero 64-bit div, 0B spills).
template <bool MULTI_SEG>
__global__ __launch_bounds__(256, 2)
void k_rescale_rowwise_and_seg_bf16(
    __nv_bfloat16* __restrict__ y,
    const float*   __restrict__ d_row_s2,
    int32_t M,
    int32_t N,
    int32_t seg0_end,
    int32_t seg1_end,
    int32_t seg2_end,
    float r1,
    float r2,
    float r3) {
  detail::pdl_wait();
  if (M <= 0 || N <= 0) {
    detail::pdl_launch_dependents();
    return;
  }

  const int32_t col_tid    = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  const int32_t col_stride = static_cast<int32_t>(gridDim.x) * 256;
  const int32_t align_mask = MULTI_SEG ? (seg0_end | seg1_end | seg2_end | N) : N;
  const bool aligned8 = ((align_mask & 7) == 0) && ((reinterpret_cast<uintptr_t>(y) & 15u) == 0u);
  const bool aligned2 = ((align_mask & 1) == 0) && ((reinterpret_cast<uintptr_t>(y) & 3u) == 0u);

  for (int32_t row = static_cast<int32_t>(blockIdx.y); row < M; row += static_cast<int32_t>(gridDim.y)) {
    const float row_s2 = __ldg(d_row_s2 + row);
    __nv_bfloat16* row_ptr = y + static_cast<size_t>(row) * static_cast<size_t>(N);
    if (aligned8) {
      const int32_t n_v8 = N >> 3;
      uint4* p4 = reinterpret_cast<uint4*>(row_ptr);
      for (int32_t i = col_tid; i < n_v8; i += col_stride) {
        float r = row_s2;
        if constexpr (MULTI_SEG) {
          const int32_t col = i << 3;
          const float sr = (col < seg0_end) ? 1.0f : ((col < seg1_end) ? r1 : ((col < seg2_end) ? r2 : r3));
          r *= sr;
        }
        uint4 u = p4[i];
        __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&u);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float2 f = __bfloat1622float2(b2[k]);
          b2[k] = __floats2bfloat162_rn(f.x * r, f.y * r);
        }
        p4[i] = u;
      }
    } else if (aligned2) {
      const int32_t n_pairs = N >> 1;
      __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(row_ptr);
      for (int32_t i = col_tid; i < n_pairs; i += col_stride) {
        float r = row_s2;
        if constexpr (MULTI_SEG) {
          const int32_t col = i << 1;
          const float sr = (col < seg0_end) ? 1.0f : ((col < seg1_end) ? r1 : ((col < seg2_end) ? r2 : r3));
          r *= sr;
        }
        const float2 f = __bfloat1622float2(p2[i]);
        p2[i] = __floats2bfloat162_rn(f.x * r, f.y * r);
      }
    } else {
      for (int32_t col = col_tid; col < N; col += col_stride) {
        float r = row_s2;
        if constexpr (MULTI_SEG) {
          const float sr = (col < seg0_end) ? 1.0f : ((col < seg1_end) ? r1 : ((col < seg2_end) ? r2 : r3));
          r *= sr;
        }
        row_ptr[col] = __float2bfloat16(__bfloat162float(row_ptr[col]) * r);
      }
    }
  }
  detail::pdl_launch_dependents();
}

// Wave 10.6: Fused L2-resident BF16 -> FP32 + per-row `d_row_s2[m]` + multi-segment + `out_scale`
// epilogue for Sm120DFlash2CublasLt (1 2D vectorized uint4->float4x2 PDL launch, 0B spills).
template <bool MULTI_SEG>
__global__ __launch_bounds__(256, 2)
void k_rescale_bf16_to_f32_rowwise_and_seg(
    const __nv_bfloat16* __restrict__ src_bf16,
    float*               __restrict__ dst_f32,
    const float*         __restrict__ d_row_s2,
    int32_t M,
    int32_t N,
    int32_t seg0_end,
    int32_t seg1_end,
    int32_t seg2_end,
    float r1,
    float r2,
    float r3,
    float out_scale) {
  detail::pdl_wait();
  if (M <= 0 || N <= 0) {
    detail::pdl_launch_dependents();
    return;
  }

  const int32_t col_tid    = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  const int32_t col_stride = static_cast<int32_t>(gridDim.x) * 256;
  const int32_t align_mask = MULTI_SEG ? (seg0_end | seg1_end | seg2_end | N) : N;
  const bool aligned8 = ((align_mask & 7) == 0) &&
                        ((reinterpret_cast<uintptr_t>(src_bf16) & 15u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(dst_f32)  & 15u) == 0u);

  for (int32_t row = static_cast<int32_t>(blockIdx.y); row < M; row += static_cast<int32_t>(gridDim.y)) {
    const float row_s2 = ((d_row_s2 != nullptr) ? __ldg(d_row_s2 + row) : 1.0f) * out_scale;
    const __nv_bfloat16* src_row = src_bf16 + static_cast<size_t>(row) * static_cast<size_t>(N);
    float*               dst_row = dst_f32  + static_cast<size_t>(row) * static_cast<size_t>(N);
    if (aligned8) {
      const int32_t n_v8 = N >> 3;
      const uint4* s4 = reinterpret_cast<const uint4*>(src_row);
      float4*      d4 = reinterpret_cast<float4*>(dst_row);
      for (int32_t i = col_tid; i < n_v8; i += col_stride) {
        float r = row_s2;
        if constexpr (MULTI_SEG) {
          const int32_t col = i << 3;
          const float sr = (col < seg0_end) ? 1.0f : ((col < seg1_end) ? r1 : ((col < seg2_end) ? r2 : r3));
          r *= sr;
        }
        const uint4 u = __ldg(s4 + i);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
        d4[i * 2 + 0] = make_float4(f0.x * r, f0.y * r, f1.x * r, f1.y * r);
        d4[i * 2 + 1] = make_float4(f2.x * r, f2.y * r, f3.x * r, f3.y * r);
      }
    } else {
      for (int32_t col = col_tid; col < N; col += col_stride) {
        float r = row_s2;
        if constexpr (MULTI_SEG) {
          const float sr = (col < seg0_end) ? 1.0f : ((col < seg1_end) ? r1 : ((col < seg2_end) ? r2 : r3));
          r *= sr;
        }
        dst_row[col] = __bfloat162float(__ldg(src_row + col)) * r;
      }
    }
  }
  detail::pdl_launch_dependents();
}

// =============================================================================
// 3. Fused BF16 -> Dynamic/Static NVFP4 + F8_128x4 Activation Quantize Kernel
// =============================================================================
// - 4 consecutive lanes (k_sub = 0..3) quantize 4 adjacent 16-element blocks
//   (64 elements) of the same row via hardware `cvt.rn.satfinite.e2m1x2.f32`.
// - Lane k_sub == 0 packs all 4 UE4M3 scales via __shfl_sync and writes ONE
//   32-bit word directly into `dst_sf_128x4` at the exact F8_128x4 word offset.
// - Automatically zero-pads all rows in [M, pad_rows_128(M)) in `dst_sf_128x4`
//   (and in [M, M_q_pad) in `dst_q`) so zero stale padding ever reaches UMMA!

__global__ __launch_bounds__(256, 2)
void k_quant_bf16_to_nvfp4_swizzle_128x4(
    const __nv_bfloat16* __restrict__ src_bf16,    // [M, K] row-major BF16
    uint8_t*             __restrict__ dst_q,       // [M_q_pad, K/2] packed E2M1
    uint32_t*            __restrict__ dst_sf_128x4,// F8_128x4 swizzled UE4M3 (uint32_t words)
    const float*         __restrict__ d_s2_act,    // optional dynamic scale_2 ptr (nullptr -> static_s2)
    float static_s2,
    int32_t M,
    int32_t M_q_pad,
    int32_t K) {
  const int32_t k_scales    = K >> 4;
  const int32_t num_k_tiles = (k_scales + 3) >> 2;
  const int32_t m_eff       = (M_q_pad > M) ? M_q_pad : M;
  const int32_t m_sf_pad    = (m_eff + 127) & ~127;
  const size_t  total_quads = static_cast<size_t>(m_sf_pad) * static_cast<size_t>(num_k_tiles);
  const size_t  loop_quads  = (total_quads + 7ull) & ~7ull;  // warp-convergent for __shfl_down_sync

  const float s2 = (d_s2_act != nullptr) ? __ldg(d_s2_act) : static_s2;
  const float inv_s2 = (s2 > 0.0f) ? (1.0f / s2) : 1.0f;

  // 4 threads per (row, k_tile) quad -> 64 quads per 256-thread CTA
  const int32_t tid      = static_cast<int32_t>(threadIdx.x);
  const int32_t k_sub    = tid & 3;
  const size_t  quad_base = static_cast<size_t>(blockIdx.x) * 64ull + static_cast<size_t>(tid >> 2);
  const size_t  quad_step = static_cast<size_t>(gridDim.x) * 64ull;
  const int32_t q_rb      = K >> 1;

  for (size_t qid = quad_base; qid < loop_quads; qid += quad_step) {
    const bool valid_quad = (qid < total_quads);
    const int32_t row    = valid_quad ? static_cast<int32_t>(qid / static_cast<size_t>(num_k_tiles)) : 0;
    const int32_t k_tile = valid_quad ? static_cast<int32_t>(qid - static_cast<size_t>(row) *
                                                             static_cast<size_t>(num_k_tiles)) : 0;
    const int32_t k_blk  = (k_tile << 2) + k_sub;

    uint8_t sc8 = 0u;
    if (valid_quad) {
      if (row < M && k_blk < k_scales) {
        float v[16];
        detail::load16_bf16_as_f32(
            src_bf16 + static_cast<size_t>(row) * static_cast<size_t>(K) +
            static_cast<size_t>(k_blk << 4),
            v);
        uint2 q2;
        detail::quant_block16_nvfp4(v, inv_s2, q2, sc8);
        *reinterpret_cast<uint2*>(
            dst_q + static_cast<size_t>(row) * static_cast<size_t>(q_rb) +
            static_cast<size_t>(k_blk << 3)) = q2;
      } else if (row < M_q_pad && k_blk < k_scales) {
        *reinterpret_cast<uint2*>(
            dst_q + static_cast<size_t>(row) * static_cast<size_t>(q_rb) +
            static_cast<size_t>(k_blk << 3)) = make_uint2(0u, 0u);
      }
    }

    // Pack 4 lanes' UE4M3 scales (k_sub = 0..3) into one uint32_t and store to F8_128x4
    const uint32_t s0  = static_cast<uint32_t>(sc8);
    const uint32_t s1  = __shfl_down_sync(0xFFFFFFFFu, s0, 1);
    const uint32_t s2b = __shfl_down_sync(0xFFFFFFFFu, s0, 2);
    const uint32_t s3  = __shfl_down_sync(0xFFFFFFFFu, s0, 3);
    if (valid_quad && k_sub == 0) {
      const uint32_t packed = (s0 & 0xFFu)
                            | ((s1 & 0xFFu) << 8)
                            | ((s2b & 0xFFu) << 16)
                            | ((s3 & 0xFFu) << 24);
      const size_t woff = sf_128x4_word_offset(row, k_tile, static_cast<size_t>(num_k_tiles));
      dst_sf_128x4[woff] = packed;
    }
  }
}

// =============================================================================
// 3b. Wave 10.5 Single-Pass Per-Row Dynamic BF16 -> NVFP4 + F8_128x4 Kernel
//   - 1 CTA per row in [0, pad_rows_128(M_q_pad)): 100% row-independent!
//   - Eliminates 2-pass tensor amax kernels AND guarantees M=1 vs M=16 vs M=64
//     BIT-IDENTICAL quantization on row 0 (0 B stack/local spills)!
// =============================================================================

__global__ __launch_bounds__(256, 2)
void k_quant_bf16_to_nvfp4_rowwise_128x4(
    const __nv_bfloat16* __restrict__ src_bf16,      // [M, K] row-major BF16
    uint8_t*             __restrict__ dst_q,         // [M_q_pad, K/2] packed E2M1
    uint32_t*            __restrict__ dst_sf_128x4,  // F8_128x4 swizzled UE4M3
    float*               __restrict__ d_row_s2,      // [M_q_pad] per-row dynamic scale_2
    int32_t M,
    int32_t M_q_pad,
    int32_t K) {
  detail::pdl_wait();
  const int32_t row         = static_cast<int32_t>(blockIdx.x);
  const int32_t tid         = static_cast<int32_t>(threadIdx.x);
  const int32_t k_scales    = K >> 4;
  const int32_t num_k_tiles = (k_scales + 3) >> 2;
  const int32_t m_eff       = (M_q_pad > M) ? M_q_pad : M;
  const int32_t m_sf_pad    = (m_eff + 127) & ~127;
  if (row >= m_sf_pad) {
    detail::pdl_launch_dependents();
    return;
  }

  const int32_t q_rb = K >> 1;

  // Padded tail rows [M, m_sf_pad): zero dst_q (if < M_q_pad) & dst_sf_128x4 in parallel
  if (row >= M) {
    if (row < M_q_pad) {
      uint2* q_row = reinterpret_cast<uint2*>(dst_q + static_cast<size_t>(row) * static_cast<size_t>(q_rb));
      for (int32_t kb = tid; kb < k_scales; kb += 256) {
        q_row[kb] = make_uint2(0u, 0u);
      }
      if (d_row_s2 != nullptr && tid == 0) d_row_s2[row] = 0.0f;
    }
    for (int32_t kt = tid; kt < num_k_tiles; kt += 256) {
      dst_sf_128x4[sf_128x4_word_offset(row, kt, static_cast<size_t>(num_k_tiles))] = 0u;
    }
    if (m_eff <= 16 && static_cast<int32_t>(gridDim.x) == m_eff && M < m_eff) {
      detail::zero_sf_row0_tail_coalesced(
          dst_sf_128x4, num_k_tiles, m_eff, row - M, m_eff - M, tid);
    }
    detail::pdl_launch_dependents();
    return;
  }

  // Pass 1: exact per-row amax in registers (data stays hot in L1/L2 for Pass 2!)
  const __nv_bfloat16* row_src = src_bf16 + static_cast<size_t>(row) * static_cast<size_t>(K);
  const uint4* p4 = reinterpret_cast<const uint4*>(row_src);
  const int32_t n_u4 = K >> 3;
  float am = 0.0f;
  for (int32_t i = tid; i < n_u4; i += 256) {
    const uint4 u = __ldg(p4 + i);
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
  }

  am = detail::warp_reduce_max(am);
  __shared__ float s_wmax[8];
  __shared__ float s_inv_s2;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  if (lane == 0) s_wmax[warp] = am;
  __syncthreads();

  if (warp == 0) {
    float v = (lane < 8) ? s_wmax[lane] : 0.0f;
    v = detail::warp_reduce_max(v);
    if (lane == 0) {
      const float v_fin = isfinite(v) ? fminf(v, 3.0e38f) : 3.0e38f;
      const float s2    = fmaxf(v_fin * (1.0f / kNvfp4GlobalDenom), kNvfp4MinScale2);
      if (d_row_s2 != nullptr) d_row_s2[row] = s2;
      s_inv_s2 = 1.0f / s2;
    }
  }
  __syncthreads();
  const float inv_s2 = s_inv_s2;

  // Pass 2: 4-lane quad quantize + direct F8_128x4 swizzle
  const int32_t k_sub        = tid & 3;
  const int32_t quad_in_cta  = tid >> 2;
  const int32_t loop_k_tiles = (num_k_tiles + 7) & ~7;  // warp-convergent for __shfl_down_sync
  uint8_t* row_q = dst_q + static_cast<size_t>(row) * static_cast<size_t>(q_rb);

  for (int32_t kt = quad_in_cta; kt < loop_k_tiles; kt += 64) {
    const bool valid_kt = (kt < num_k_tiles);
    const int32_t k_blk = (kt << 2) + k_sub;
    uint8_t sc8 = 0u;
    if (valid_kt && k_blk < k_scales) {
      float v[16];
      detail::load16_bf16_as_f32(row_src + static_cast<size_t>(k_blk << 4), v);
      uint2 q2;
      detail::quant_block16_nvfp4(v, inv_s2, q2, sc8);
      *reinterpret_cast<uint2*>(row_q + static_cast<size_t>(k_blk << 3)) = q2;
    }
    const uint32_t s0  = static_cast<uint32_t>(sc8);
    const uint32_t s1  = __shfl_down_sync(0xFFFFFFFFu, s0, 1);
    const uint32_t s2b = __shfl_down_sync(0xFFFFFFFFu, s0, 2);
    const uint32_t s3  = __shfl_down_sync(0xFFFFFFFFu, s0, 3);
    if (valid_kt && k_sub == 0) {
      const uint32_t packed = (s0 & 0xFFu)
                            | ((s1 & 0xFFu) << 8)
                            | ((s2b & 0xFFu) << 16)
                            | ((s3 & 0xFFu) << 24);
      dst_sf_128x4[sf_128x4_word_offset(row, kt, static_cast<size_t>(num_k_tiles))] = packed;
    }
  }
  if (m_eff <= 16 && static_cast<int32_t>(gridDim.x) == m_eff && M == m_eff) {
    detail::zero_sf_row0_tail_coalesced(
        dst_sf_128x4, num_k_tiles, m_eff, row, m_eff, tid);
  }
  detail::pdl_launch_dependents();
}

// =============================================================================
// 3b2. Wave 10.6 Single-Pass Per-Row Dynamic FP32 -> NVFP4 + F8_128x4 Kernel
//      & Fused DFlash-2 Conv-Prepare -> NVFP4 + F8_128x4 Kernel (PDL, 0B spills)
// =============================================================================

__global__ __launch_bounds__(256, 2)
void k_quant_f32_to_nvfp4_rowwise_128x4(
    const float* __restrict__ src_f32,       // [M, K] row-major FP32
    uint8_t*     __restrict__ dst_q,         // [M_q_pad, K/2] packed E2M1
    uint32_t*    __restrict__ dst_sf_128x4,  // F8_128x4 swizzled UE4M3
    float*       __restrict__ d_row_s2,      // [M_q_pad] per-row dynamic scale_2
    int32_t M,
    int32_t M_q_pad,
    int32_t K) {
  detail::pdl_wait();
  const int32_t row         = static_cast<int32_t>(blockIdx.x);
  const int32_t tid         = static_cast<int32_t>(threadIdx.x);
  const int32_t k_scales    = K >> 4;
  const int32_t num_k_tiles = (k_scales + 3) >> 2;
  const int32_t m_eff       = (M_q_pad > M) ? M_q_pad : M;
  const int32_t m_sf_pad    = (m_eff + 127) & ~127;
  if (row >= m_sf_pad) {
    detail::pdl_launch_dependents();
    return;
  }

  const int32_t q_rb = K >> 1;
  if (row >= M) {
    if (row < M_q_pad) {
      uint2* q_row = reinterpret_cast<uint2*>(dst_q + static_cast<size_t>(row) * static_cast<size_t>(q_rb));
      for (int32_t kb = tid; kb < k_scales; kb += 256) {
        q_row[kb] = make_uint2(0u, 0u);
      }
      if (d_row_s2 != nullptr && tid == 0) d_row_s2[row] = 0.0f;
    }
    for (int32_t kt = tid; kt < num_k_tiles; kt += 256) {
      dst_sf_128x4[sf_128x4_word_offset(row, kt, static_cast<size_t>(num_k_tiles))] = 0u;
    }
    detail::pdl_launch_dependents();
    return;
  }

  // Pass 1: exact per-row amax in FP32 registers (float4 vectorized loads)
  const float* row_src = src_f32 + static_cast<size_t>(row) * static_cast<size_t>(K);
  const float4* p4     = reinterpret_cast<const float4*>(row_src);
  const int32_t n_f4   = K >> 2;
  float am = 0.0f;
  for (int32_t i = tid; i < n_f4; i += 256) {
    const float4 v = __ldg(p4 + i);
    am = fmaxf(am, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
  }

  am = detail::warp_reduce_max(am);
  __shared__ float s_wmax[8];
  __shared__ float s_inv_s2;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  if (lane == 0) s_wmax[warp] = am;
  __syncthreads();

  if (warp == 0) {
    float v = (lane < 8) ? s_wmax[lane] : 0.0f;
    v = detail::warp_reduce_max(v);
    if (lane == 0) {
      const float v_fin = isfinite(v) ? fminf(v, 3.0e38f) : 3.0e38f;
      const float s2    = fmaxf(v_fin * (1.0f / kNvfp4GlobalDenom), kNvfp4MinScale2);
      if (d_row_s2 != nullptr) d_row_s2[row] = s2;
      s_inv_s2 = 1.0f / s2;
    }
  }
  __syncthreads();
  const float inv_s2 = s_inv_s2;

  // Pass 2: 4-lane quad quantize + direct F8_128x4 swizzle
  const int32_t k_sub        = tid & 3;
  const int32_t quad_in_cta  = tid >> 2;
  const int32_t loop_k_tiles = (num_k_tiles + 7) & ~7;
  uint8_t* row_q = dst_q + static_cast<size_t>(row) * static_cast<size_t>(q_rb);

  for (int32_t kt = quad_in_cta; kt < loop_k_tiles; kt += 64) {
    const bool valid_kt = (kt < num_k_tiles);
    const int32_t k_blk = (kt << 2) + k_sub;
    uint8_t sc8 = 0u;
    if (valid_kt && k_blk < k_scales) {
      float v[16];
      detail::load16_f32(row_src + static_cast<size_t>(k_blk << 4), v);
      uint2 q2;
      detail::quant_block16_nvfp4(v, inv_s2, q2, sc8);
      *reinterpret_cast<uint2*>(row_q + static_cast<size_t>(k_blk << 3)) = q2;
    }
    const uint32_t s0  = static_cast<uint32_t>(sc8);
    const uint32_t s1  = __shfl_down_sync(0xFFFFFFFFu, s0, 1);
    const uint32_t s2b = __shfl_down_sync(0xFFFFFFFFu, s0, 2);
    const uint32_t s3  = __shfl_down_sync(0xFFFFFFFFu, s0, 3);
    if (valid_kt && k_sub == 0) {
      const uint32_t packed = (s0 & 0xFFu)
                            | ((s1 & 0xFFu) << 8)
                            | ((s2b & 0xFFu) << 16)
                            | ((s3 & 0xFFu) << 24);
      dst_sf_128x4[sf_128x4_word_offset(row, kt, static_cast<size_t>(num_k_tiles))] = packed;
    }
  }
  detail::pdl_launch_dependents();
}

// Fused DFlash-2 dynamic conv_prepare -> NVFP4 + F8_128x4 (0 intermediate DRAM, 26.6 KiB SMEM, 0B spills).
// Matches k_glimmer_conv_prepare_quant exact math:
//   coef0 = base[0, c] + dyn[m, 0, c/16]
//   coef1 = base[1, c] + dyn[m, 1, c/16]
//   v[m, c] = coef0 * x[m, c] + ((m % block_stride > 0) ? coef1 * x[m-1, c] : 0)
__global__ __launch_bounds__(256, 2)
void k_df2_conv_prepare_to_nvfp4_rowwise_128x4(
    const float* __restrict__ x_in,         // [M, H] FP32
    const float* __restrict__ dyn,          // [M, 4 * (H/16)] FP32
    const float* __restrict__ base,         // [4, H] FP32 (uses [0..H-1] & [H..2H-1])
    uint8_t*     __restrict__ dst_q,        // [M_q_pad, H/2]
    uint32_t*    __restrict__ dst_sf_128x4, // F8_128x4 swizzled UE4M3
    float*       __restrict__ d_row_s2,     // [M_q_pad]
    int32_t M,
    int32_t M_q_pad,
    int32_t H,
    int32_t block_stride) {
  detail::pdl_wait();
  const int32_t row         = static_cast<int32_t>(blockIdx.x);
  const int32_t tid         = static_cast<int32_t>(threadIdx.x);
  const int32_t k_scales    = H >> 4;
  const int32_t num_k_tiles = (k_scales + 3) >> 2;
  const int32_t m_eff       = (M_q_pad > M) ? M_q_pad : M;
  const int32_t m_sf_pad    = (m_eff + 127) & ~127;
  if (row >= m_sf_pad) {
    detail::pdl_launch_dependents();
    return;
  }

  const int32_t q_rb = H >> 1;
  if (row >= M) {
    if (row < M_q_pad) {
      uint2* q_row = reinterpret_cast<uint2*>(dst_q + static_cast<size_t>(row) * static_cast<size_t>(q_rb));
      for (int32_t kb = tid; kb < k_scales; kb += 256) q_row[kb] = make_uint2(0u, 0u);
      if (d_row_s2 != nullptr && tid == 0) d_row_s2[row] = 0.0f;
    }
    for (int32_t kt = tid; kt < num_k_tiles; kt += 256) {
      dst_sf_128x4[sf_128x4_word_offset(row, kt, static_cast<size_t>(num_k_tiles))] = 0u;
    }
    detail::pdl_launch_dependents();
    return;
  }

  extern __shared__ float s_row[];  // [H] FP32 (~26.6 KiB for H=6656)
  __shared__ float s_wmax[8];
  __shared__ float s_inv_s2;

  const int32_t local_t  = (block_stride > 0) ? (row % block_stride) : row;
  const int32_t n_groups = H >> 4;
  const size_t  dyn_b    = static_cast<size_t>(row) * 4ull * static_cast<size_t>(n_groups);
  const float*  xm       = x_in + static_cast<size_t>(row) * static_cast<size_t>(H);
  const float*  xm1      = (local_t > 0) ? (x_in + static_cast<size_t>(row - 1) * static_cast<size_t>(H)) : nullptr;

  float am = 0.0f;
  for (int32_t c = tid; c < H; c += 256) {
    const int32_t g = c >> 4;
    const float w0 = __ldg(base + c) + __ldg(dyn + dyn_b + g);
    float v = w0 * __ldg(xm + c);
    if (xm1 != nullptr) {
      const float w1 = __ldg(base + H + c) + __ldg(dyn + dyn_b + n_groups + g);
      v = fmaf(w1, __ldg(xm1 + c), v);
    }
    s_row[c] = v;
    am = fmaxf(am, fabsf(v));
  }

  am = detail::warp_reduce_max(am);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  if (lane == 0) s_wmax[warp] = am;
  __syncthreads();

  if (warp == 0) {
    float v = (lane < 8) ? s_wmax[lane] : 0.0f;
    v = detail::warp_reduce_max(v);
    if (lane == 0) {
      const float v_fin = isfinite(v) ? fminf(v, 3.0e38f) : 3.0e38f;
      const float s2    = fmaxf(v_fin * (1.0f / kNvfp4GlobalDenom), kNvfp4MinScale2);
      if (d_row_s2 != nullptr) d_row_s2[row] = s2;
      s_inv_s2 = 1.0f / s2;
    }
  }
  __syncthreads();
  const float inv_s2 = s_inv_s2;

  const int32_t k_sub        = tid & 3;
  const int32_t quad_in_cta  = tid >> 2;
  const int32_t loop_k_tiles = (num_k_tiles + 7) & ~7;
  uint8_t* row_q = dst_q + static_cast<size_t>(row) * static_cast<size_t>(q_rb);
  const float4* s4 = reinterpret_cast<const float4*>(s_row);

  for (int32_t kt = quad_in_cta; kt < loop_k_tiles; kt += 64) {
    const bool valid_kt = (kt < num_k_tiles);
    const int32_t k_blk = (kt << 2) + k_sub;
    uint8_t sc8 = 0u;
    if (valid_kt && k_blk < k_scales) {
      const float4 f0 = s4[k_blk * 4 + 0];
      const float4 f1 = s4[k_blk * 4 + 1];
      const float4 f2 = s4[k_blk * 4 + 2];
      const float4 f3 = s4[k_blk * 4 + 3];
      float v[16] = {
          f0.x, f0.y, f0.z, f0.w,
          f1.x, f1.y, f1.z, f1.w,
          f2.x, f2.y, f2.z, f2.w,
          f3.x, f3.y, f3.z, f3.w
      };
      uint2 q2;
      detail::quant_block16_nvfp4(v, inv_s2, q2, sc8);
      *reinterpret_cast<uint2*>(row_q + static_cast<size_t>(k_blk << 3)) = q2;
    }
    const uint32_t s0  = static_cast<uint32_t>(sc8);
    const uint32_t s1  = __shfl_down_sync(0xFFFFFFFFu, s0, 1);
    const uint32_t s2b = __shfl_down_sync(0xFFFFFFFFu, s0, 2);
    const uint32_t s3  = __shfl_down_sync(0xFFFFFFFFu, s0, 3);
    if (valid_kt && k_sub == 0) {
      const uint32_t packed = (s0 & 0xFFu)
                            | ((s1 & 0xFFu) << 8)
                            | ((s2b & 0xFFu) << 16)
                            | ((s3 & 0xFFu) << 24);
      dst_sf_128x4[sf_128x4_word_offset(row, kt, static_cast<size_t>(num_k_tiles))] = packed;
    }
  }
  detail::pdl_launch_dependents();
}

// =============================================================================
// 3c. Wave 10.5 Fused RMSNorm -> NVFP4 + F8_128x4 (and PostNorm+Res+PreNorm!)
//   - Exact bit-identical Glimmer BF16 RMSNorm semantics (centered `1+w` or `w`).
//   - Eliminates standalone quantize kernel launches/token on M=1 AR.
//   - 100% row-independent (M=1 vs M=16 vs M=64 BIT-EXACT) & 0 B stack spills!
// =============================================================================

template <bool IS_CENTERED>
__global__ __launch_bounds__(256, 2)
void k_fused_rmsnorm_to_nvfp4_swizzle_128x4(
    const __nv_bfloat16* __restrict__ src_bf16,      // [M, D]
    const __nv_bfloat16* __restrict__ norm_w,        // [D]
    __nv_bfloat16*       __restrict__ dst_bf16_opt,  // optional [M, D]
    uint8_t*             __restrict__ dst_q,         // [M_q_pad, D/2]
    uint32_t*            __restrict__ dst_sf_128x4,  // F8_128x4 swizzled UE4M3
    float*               __restrict__ d_row_s2_opt,  // optional [M_q_pad] (used if static_s2 <= 0)
    float   static_s2,
    float   eps,
    int32_t M,
    int32_t M_q_pad,
    int32_t D) {
  detail::pdl_wait();
  const int32_t row         = static_cast<int32_t>(blockIdx.x);
  const int32_t tid         = static_cast<int32_t>(threadIdx.x);
  const int32_t k_scales    = D >> 4;
  const int32_t num_k_tiles = (k_scales + 3) >> 2;
  const int32_t m_eff       = (M_q_pad > M) ? M_q_pad : M;
  const int32_t m_sf_pad    = (m_eff + 127) & ~127;
  if (row >= m_sf_pad) {
    detail::pdl_launch_dependents();
    return;
  }

  const int32_t q_rb = D >> 1;
  if (row >= M) {
    if (row < M_q_pad) {
      uint2* q_row = reinterpret_cast<uint2*>(dst_q + static_cast<size_t>(row) * static_cast<size_t>(q_rb));
      for (int32_t kb = tid; kb < k_scales; kb += 256) q_row[kb] = make_uint2(0u, 0u);
      if (d_row_s2_opt != nullptr && tid == 0) d_row_s2_opt[row] = 0.0f;
    }
    for (int32_t kt = tid; kt < num_k_tiles; kt += 256) {
      dst_sf_128x4[sf_128x4_word_offset(row, kt, static_cast<size_t>(num_k_tiles))] = 0u;
    }
    if (m_eff <= 16 && static_cast<int32_t>(gridDim.x) == m_eff && M < m_eff) {
      detail::zero_sf_row0_tail_coalesced(
          dst_sf_128x4, num_k_tiles, m_eff, row - M, m_eff - M, tid);
    }
    detail::pdl_launch_dependents();
    return;
  }

  extern __shared__ __nv_bfloat16 s_buf[];
  __shared__ float s_red[8];
  __shared__ float s_scalar;

  const int32_t lane  = tid & 31;
  const int32_t warp  = tid >> 5;
  const int32_t n_vec = D >> 3;
  const uint4* src4   = reinterpret_cast<const uint4*>(src_bf16 + static_cast<size_t>(row) * static_cast<size_t>(D));
  const uint4* w4     = reinterpret_cast<const uint4*>(norm_w);
  uint4*       sbuf4  = reinterpret_cast<uint4*>(s_buf);
  uint4*       dst4   = dst_bf16_opt
                            ? reinterpret_cast<uint4*>(dst_bf16_opt + static_cast<size_t>(row) * static_cast<size_t>(D))
                            : nullptr;

  // Step 1: Load x into SMEM + sum of squares
  float sum_sq = 0.0f;
  for (int32_t i = tid; i < n_vec; i += 256) {
    const uint4 xv = __ldg(src4 + i);
    sbuf4[i] = xv;
    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 f = __bfloat1622float2(xb[k]);
      sum_sq = fmaf(f.x, f.x, sum_sq);
      sum_sq = fmaf(f.y, f.y, sum_sq);
    }
  }
  sum_sq = detail::warp_reduce_sum(sum_sq);
  if (lane == 0) s_red[warp] = sum_sq;
  __syncthreads();
  if (warp == 0) {
    float tot = (lane < 8) ? s_red[lane] : 0.0f;
    tot = detail::warp_reduce_sum(tot);
    if (lane == 0) s_scalar = rsqrtf(tot / static_cast<float>(D) + eps);
  }
  __syncthreads();
  const float inv_rms = s_scalar;

  // Step 2: Apply exact Glimmer RMSNorm -> BF16 in SMEM (+ optional dst_bf16_opt + optional row_amax)
  float row_amax = 0.0f;
  for (int32_t i = tid; i < n_vec; i += 256) {
    const uint4 xv = sbuf4[i];
    const uint4 wv = __ldg(w4 + i);
    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
    uint4 pv;
    __nv_bfloat162* pb = reinterpret_cast<__nv_bfloat162*>(&pv);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 fx = __bfloat1622float2(xb[k]);
      const float2 fw = __bfloat1622float2(wb[k]);
      float vx, vy;
      if constexpr (IS_CENTERED) {
        vx = (fx.x * inv_rms) * (1.0f + fw.x);
        vy = (fx.y * inv_rms) * (1.0f + fw.y);
      } else {
        vx = (fx.x * inv_rms) * fw.x;
        vy = (fx.y * inv_rms) * fw.y;
      }
      const __nv_bfloat162 b2 = __floats2bfloat162_rn(vx, vy);
      pb[k] = b2;
      if (!(static_s2 > 0.0f)) {
        const float2 fb = __bfloat1622float2(b2);
        row_amax = fmaxf(row_amax, fmaxf(fabsf(fb.x), fabsf(fb.y)));
      }
    }
    sbuf4[i] = pv;
    if (dst4) dst4[i] = pv;
  }

  if (!(static_s2 > 0.0f)) {
    row_amax = detail::warp_reduce_max(row_amax);
    if (lane == 0) s_red[warp] = row_amax;
    __syncthreads();
    if (warp == 0) {
      float v = (lane < 8) ? s_red[lane] : 0.0f;
      v = detail::warp_reduce_max(v);
      if (lane == 0) {
        const float v_fin = isfinite(v) ? fminf(v, 3.0e38f) : 3.0e38f;
        const float s2    = fmaxf(v_fin * (1.0f / kNvfp4GlobalDenom), kNvfp4MinScale2);
        if (d_row_s2_opt != nullptr) d_row_s2_opt[row] = s2;
        s_scalar = 1.0f / s2;
      }
    }
    __syncthreads();
  } else {
    if (d_row_s2_opt != nullptr && tid == 0) d_row_s2_opt[row] = static_s2;
    __syncthreads();
  }
  const float inv_s2 = (static_s2 > 0.0f) ? (1.0f / static_s2) : s_scalar;

  // Step 3: Quantize directly from SMEM sbuf4 -> dst_q + F8_128x4 swizzled scales (0 extra HBM reads!)
  const int32_t k_sub        = tid & 3;
  const int32_t quad_in_cta  = tid >> 2;
  const int32_t loop_k_tiles = (num_k_tiles + 7) & ~7;
  uint8_t* row_q = dst_q + static_cast<size_t>(row) * static_cast<size_t>(q_rb);

  for (int32_t kt = quad_in_cta; kt < loop_k_tiles; kt += 64) {
    const bool valid_kt = (kt < num_k_tiles);
    const int32_t k_blk = (kt << 2) + k_sub;
    uint8_t sc8 = 0u;
    if (valid_kt && k_blk < k_scales) {
      const uint4 u0 = sbuf4[k_blk * 2 + 0];
      const uint4 u1 = sbuf4[k_blk * 2 + 1];
      float v[16];
      const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.x));
      const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.y));
      const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.z));
      const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.w));
      const float2 f4 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.x));
      const float2 f5 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.y));
      const float2 f6 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.z));
      const float2 f7 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.w));
      v[0]  = f0.x; v[1]  = f0.y; v[2]  = f1.x; v[3]  = f1.y;
      v[4]  = f2.x; v[5]  = f2.y; v[6]  = f3.x; v[7]  = f3.y;
      v[8]  = f4.x; v[9]  = f4.y; v[10] = f5.x; v[11] = f5.y;
      v[12] = f6.x; v[13] = f6.y; v[14] = f7.x; v[15] = f7.y;
      uint2 q2;
      detail::quant_block16_nvfp4(v, inv_s2, q2, sc8);
      *reinterpret_cast<uint2*>(row_q + static_cast<size_t>(k_blk << 3)) = q2;
    }
    const uint32_t s0  = static_cast<uint32_t>(sc8);
    const uint32_t s1  = __shfl_down_sync(0xFFFFFFFFu, s0, 1);
    const uint32_t s2b = __shfl_down_sync(0xFFFFFFFFu, s0, 2);
    const uint32_t s3  = __shfl_down_sync(0xFFFFFFFFu, s0, 3);
    if (valid_kt && k_sub == 0) {
      const uint32_t packed = (s0 & 0xFFu)
                            | ((s1 & 0xFFu) << 8)
                            | ((s2b & 0xFFu) << 16)
                            | ((s3 & 0xFFu) << 24);
      dst_sf_128x4[sf_128x4_word_offset(row, kt, static_cast<size_t>(num_k_tiles))] = packed;
    }
  }
  if (m_eff <= 16 && static_cast<int32_t>(gridDim.x) == m_eff && M == m_eff) {
    detail::zero_sf_row0_tail_coalesced(
        dst_sf_128x4, num_k_tiles, m_eff, row, m_eff, tid);
  }
  detail::pdl_launch_dependents();
}

template <bool PRE_IS_CENTERED>
__global__ __launch_bounds__(256, 2)
void k_fused_postnorm_res_prenorm_to_nvfp4_swizzle_128x4(
    const __nv_bfloat16* __restrict__ sub_out,       // [M, D]
    const __nv_bfloat16*              res_in,        // [M, D] (may alias res_out)
    const __nv_bfloat16* __restrict__ w_post,        // [D]
    const __nv_bfloat16* __restrict__ w_pre,         // [D]
    __nv_bfloat16*                    res_out,       // [M, D]
    __nv_bfloat16*       __restrict__ pre_bf16_opt,  // optional [M, D]
    uint8_t*             __restrict__ dst_q,         // [M_q_pad, D/2]
    uint32_t*            __restrict__ dst_sf_128x4,  // F8_128x4 swizzled UE4M3
    float*                            d_row_s2_opt,  // optional [M_q_pad] (used if static_s2 <= 0; may alias d_sub_row_scale!)
    float   static_s2,
    float   eps_post,
    float   eps_pre,
    int32_t M,
    int32_t M_q_pad,
    int32_t D,
    const float*                      d_sub_row_scale = nullptr) {
  detail::pdl_wait();
  const int32_t row         = static_cast<int32_t>(blockIdx.x);
  const int32_t tid         = static_cast<int32_t>(threadIdx.x);
  const int32_t k_scales    = D >> 4;
  const int32_t num_k_tiles = (k_scales + 3) >> 2;
  const int32_t m_eff       = (M_q_pad > M) ? M_q_pad : M;
  const int32_t m_sf_pad    = (m_eff + 127) & ~127;
  if (row >= m_sf_pad) {
    detail::pdl_launch_dependents();
    return;
  }

  const int32_t q_rb = D >> 1;
  if (row >= M) {
    if (row < M_q_pad) {
      uint2* q_row = reinterpret_cast<uint2*>(dst_q + static_cast<size_t>(row) * static_cast<size_t>(q_rb));
      for (int32_t kb = tid; kb < k_scales; kb += 256) q_row[kb] = make_uint2(0u, 0u);
      if (d_row_s2_opt != nullptr && tid == 0) d_row_s2_opt[row] = 0.0f;
    }
    for (int32_t kt = tid; kt < num_k_tiles; kt += 256) {
      dst_sf_128x4[sf_128x4_word_offset(row, kt, static_cast<size_t>(num_k_tiles))] = 0u;
    }
    if (m_eff <= 16 && static_cast<int32_t>(gridDim.x) == m_eff && M < m_eff) {
      detail::zero_sf_row0_tail_coalesced(
          dst_sf_128x4, num_k_tiles, m_eff, row - M, m_eff - M, tid);
    }
    detail::pdl_launch_dependents();
    return;
  }

  extern __shared__ __nv_bfloat16 s_buf[];
  __shared__ float s_red[8];
  __shared__ float s_scalar;

  const int32_t lane  = tid & 31;
  const int32_t warp  = tid >> 5;
  const int32_t n_vec = D >> 3;
  const size_t  roff  = static_cast<size_t>(row) * static_cast<size_t>(D);

  const uint4* sub4  = reinterpret_cast<const uint4*>(sub_out + roff);
  const uint4* rin4  = reinterpret_cast<const uint4*>(res_in  + roff);
  const uint4* wp4   = reinterpret_cast<const uint4*>(w_post);
  const uint4* wpre4 = reinterpret_cast<const uint4*>(w_pre);
  uint4*       rout4 = reinterpret_cast<uint4*>(res_out + roff);
  uint4*       pre4  = pre_bf16_opt ? reinterpret_cast<uint4*>(pre_bf16_opt + roff) : nullptr;
  uint4*       sbuf4 = reinterpret_cast<uint4*>(s_buf);

  // Optional Wave 10.6 P2-4 fused o_proj per-row scale (loaded BEFORE any write to d_row_s2_opt!)
  const bool  has_sub_s = (d_sub_row_scale != nullptr);
  const float sub_s     = has_sub_s ? d_sub_row_scale[row] : 1.0f;

  // Step 1: Post-norm RMS of sub_out (matches glimmer_attn::k_fused_postnorm_res_prenorm bit-for-bit)
  float sum_sq_post = 0.0f;
  for (int32_t i = tid; i < n_vec; i += 256) {
    const uint4 sv = __ldg(sub4 + i);
    sbuf4[i] = sv;
    const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&sv);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 f = __bfloat1622float2(sb[k]);
      const float fx = has_sub_s ? (f.x * sub_s) : f.x;
      const float fy = has_sub_s ? (f.y * sub_s) : f.y;
      sum_sq_post = fmaf(fx, fx, sum_sq_post);
      sum_sq_post = fmaf(fy, fy, sum_sq_post);
    }
  }
  sum_sq_post = detail::warp_reduce_sum(sum_sq_post);
  if (lane == 0) s_red[warp] = sum_sq_post;
  __syncthreads();
  if (warp == 0) {
    float tot_post = (lane < 8) ? s_red[lane] : 0.0f;
    tot_post = detail::warp_reduce_sum(tot_post);
    if (lane == 0) s_scalar = rsqrtf(tot_post / static_cast<float>(D) + eps_post);
  }
  __syncthreads();
  const float inv_post = s_scalar;

  // Step 2: Post-norm * (1 + w_post) + residual -> res_out & SMEM + sum_sq_pre
  float sum_sq_pre = 0.0f;
  for (int32_t i = tid; i < n_vec; i += 256) {
    const uint4 sv  = sbuf4[i];
    const uint4 wpv = __ldg(wp4 + i);
    const uint4 rv  = rin4[i];  // coherent load (res_in may alias res_out!)
    const __nv_bfloat162* sb  = reinterpret_cast<const __nv_bfloat162*>(&sv);
    const __nv_bfloat162* wpb = reinterpret_cast<const __nv_bfloat162*>(&wpv);
    const __nv_bfloat162* rb  = reinterpret_cast<const __nv_bfloat162*>(&rv);
    uint4 out_rv;
    __nv_bfloat162* orb = reinterpret_cast<__nv_bfloat162*>(&out_rv);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 fs = __bfloat1622float2(sb[k]);
      const float2 fw = __bfloat1622float2(wpb[k]);
      const float2 fr = __bfloat1622float2(rb[k]);
      const float sx = has_sub_s ? (fs.x * sub_s) : fs.x;
      const float sy = has_sub_s ? (fs.y * sub_s) : fs.y;
      const __nv_bfloat162 post_b2 = __floats2bfloat162_rn(
          (sx * inv_post) * (1.0f + fw.x),
          (sy * inv_post) * (1.0f + fw.y));
      const float2 fp = __bfloat1622float2(post_b2);
      const __nv_bfloat162 res_b2 = __floats2bfloat162_rn(fr.x + fp.x, fr.y + fp.y);
      orb[k] = res_b2;
      const float2 fn = __bfloat1622float2(res_b2);
      sum_sq_pre = fmaf(fn.x, fn.x, sum_sq_pre);
      sum_sq_pre = fmaf(fn.y, fn.y, sum_sq_pre);
    }
    rout4[i] = out_rv;
    sbuf4[i] = out_rv;
  }
  sum_sq_pre = detail::warp_reduce_sum(sum_sq_pre);
  if (lane == 0) s_red[warp] = sum_sq_pre;
  __syncthreads();
  if (warp == 0) {
    float tot_pre = (lane < 8) ? s_red[lane] : 0.0f;
    tot_pre = detail::warp_reduce_sum(tot_pre);
    if (lane == 0) s_scalar = rsqrtf(tot_pre / static_cast<float>(D) + eps_pre);
  }
  __syncthreads();
  const float inv_pre = s_scalar;

  // Step 3: Pre-norm -> BF16 in SMEM (+ optional pre_bf16_opt + optional row_amax)
  float row_amax = 0.0f;
  for (int32_t i = tid; i < n_vec; i += 256) {
    const uint4 rv = sbuf4[i];
    const uint4 wv = __ldg(wpre4 + i);
    const __nv_bfloat162* rb = reinterpret_cast<const __nv_bfloat162*>(&rv);
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
    uint4 pv;
    __nv_bfloat162* pb = reinterpret_cast<__nv_bfloat162*>(&pv);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 fr = __bfloat1622float2(rb[k]);
      const float2 fw = __bfloat1622float2(wb[k]);
      float vx, vy;
      if constexpr (PRE_IS_CENTERED) {
        vx = (fr.x * inv_pre) * (1.0f + fw.x);
        vy = (fr.y * inv_pre) * (1.0f + fw.y);
      } else {
        vx = (fr.x * inv_pre) * fw.x;
        vy = (fr.y * inv_pre) * fw.y;
      }
      const __nv_bfloat162 b2 = __floats2bfloat162_rn(vx, vy);
      pb[k] = b2;
      if (!(static_s2 > 0.0f)) {
        const float2 fb = __bfloat1622float2(b2);
        row_amax = fmaxf(row_amax, fmaxf(fabsf(fb.x), fabsf(fb.y)));
      }
    }
    sbuf4[i] = pv;
    if (pre4) pre4[i] = pv;
  }

  if (!(static_s2 > 0.0f)) {
    row_amax = detail::warp_reduce_max(row_amax);
    if (lane == 0) s_red[warp] = row_amax;
    __syncthreads();
    if (warp == 0) {
      float v = (lane < 8) ? s_red[lane] : 0.0f;
      v = detail::warp_reduce_max(v);
      if (lane == 0) {
        const float v_fin = isfinite(v) ? fminf(v, 3.0e38f) : 3.0e38f;
        const float s2    = fmaxf(v_fin * (1.0f / kNvfp4GlobalDenom), kNvfp4MinScale2);
        if (d_row_s2_opt != nullptr) d_row_s2_opt[row] = s2;
        s_scalar = 1.0f / s2;
      }
    }
    __syncthreads();
  } else {
    if (d_row_s2_opt != nullptr && tid == 0) d_row_s2_opt[row] = static_s2;
    __syncthreads();
  }
  const float inv_s2 = (static_s2 > 0.0f) ? (1.0f / static_s2) : s_scalar;

  // Step 4: Quantize directly from SMEM sbuf4 -> dst_q + F8_128x4 swizzled scales
  const int32_t k_sub        = tid & 3;
  const int32_t quad_in_cta  = tid >> 2;
  const int32_t loop_k_tiles = (num_k_tiles + 7) & ~7;
  uint8_t* row_q = dst_q + static_cast<size_t>(row) * static_cast<size_t>(q_rb);

  for (int32_t kt = quad_in_cta; kt < loop_k_tiles; kt += 64) {
    const bool valid_kt = (kt < num_k_tiles);
    const int32_t k_blk = (kt << 2) + k_sub;
    uint8_t sc8 = 0u;
    if (valid_kt && k_blk < k_scales) {
      const uint4 u0 = sbuf4[k_blk * 2 + 0];
      const uint4 u1 = sbuf4[k_blk * 2 + 1];
      float v[16];
      const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.x));
      const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.y));
      const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.z));
      const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.w));
      const float2 f4 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.x));
      const float2 f5 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.y));
      const float2 f6 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.z));
      const float2 f7 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.w));
      v[0]  = f0.x; v[1]  = f0.y; v[2]  = f1.x; v[3]  = f1.y;
      v[4]  = f2.x; v[5]  = f2.y; v[6]  = f3.x; v[7]  = f3.y;
      v[8]  = f4.x; v[9]  = f4.y; v[10] = f5.x; v[11] = f5.y;
      v[12] = f6.x; v[13] = f6.y; v[14] = f7.x; v[15] = f7.y;
      uint2 q2;
      detail::quant_block16_nvfp4(v, inv_s2, q2, sc8);
      *reinterpret_cast<uint2*>(row_q + static_cast<size_t>(k_blk << 3)) = q2;
    }
    const uint32_t s0  = static_cast<uint32_t>(sc8);
    const uint32_t s1  = __shfl_down_sync(0xFFFFFFFFu, s0, 1);
    const uint32_t s2b = __shfl_down_sync(0xFFFFFFFFu, s0, 2);
    const uint32_t s3  = __shfl_down_sync(0xFFFFFFFFu, s0, 3);
    if (valid_kt && k_sub == 0) {
      const uint32_t packed = (s0 & 0xFFu)
                            | ((s1 & 0xFFu) << 8)
                            | ((s2b & 0xFFu) << 16)
                            | ((s3 & 0xFFu) << 24);
      dst_sf_128x4[sf_128x4_word_offset(row, kt, static_cast<size_t>(num_k_tiles))] = packed;
    }
  }
  if (m_eff <= 16 && static_cast<int32_t>(gridDim.x) == m_eff && M == m_eff) {
    detail::zero_sf_row0_tail_coalesced(
        dst_sf_128x4, num_k_tiles, m_eff, row, m_eff, tid);
  }
  detail::pdl_launch_dependents();
}

// =============================================================================
// 4. Fused Gate+Up SwiGLU -> NVFP4 + F8_128x4 Epilogue Kernels (for Down proj)
// =============================================================================
// Reads GateUp BF16 output [M, 2*I] (gate = [0..I-1], up = [I..2*I-1]),
// computes h = silu(gate * gate_post_scale) * (up * up_post_scale) in FP32,
// and quantizes + swizzles directly into Down projection's NVFP4 + F8_128x4
// activation buffer with ZERO [M, I] BF16 HBM materialization!

__global__ __launch_bounds__(256, 2)
void k_reduce_amax_swiglu_bf16_pass1(
    const __nv_bfloat16* __restrict__ gate_up_bf16,  // [M, 2 * I]
    float*               __restrict__ block_amax,
    int32_t M,
    int32_t I,
    float gate_post_scale,
    float up_post_scale) {
  const int32_t i_u4   = I >> 3;  // 8 BF16 elements per uint4
  const size_t  total  = static_cast<size_t>(M) * static_cast<size_t>(i_u4);
  const size_t  tid    = static_cast<size_t>(blockIdx.x) * 256ull + static_cast<size_t>(threadIdx.x);
  const size_t  stride = static_cast<size_t>(gridDim.x) * 256ull;

  float am = 0.0f;
  auto silu_mul = [&](float g, float u) -> float {
    const float gs   = g * gate_post_scale;
    const float us   = u * up_post_scale;
    const float silu = (gs < -80.0f) ? 0.0f : (gs / (1.0f + __expf(-gs)));
    const float h    = silu * us;
    return fabsf(h);
  };

  for (size_t idx = tid; idx < total; idx += stride) {
    const int32_t row = static_cast<int32_t>(idx / static_cast<size_t>(i_u4));
    const int32_t c8  = static_cast<int32_t>(idx - static_cast<size_t>(row) *
                                             static_cast<size_t>(i_u4));
    const __nv_bfloat16* row_ptr = gate_up_bf16 + static_cast<size_t>(row) * static_cast<size_t>(2 * I);
    const uint4 ug = __ldg(reinterpret_cast<const uint4*>(row_ptr) + c8);
    const uint4 uu = __ldg(reinterpret_cast<const uint4*>(row_ptr + I) + c8);

    const float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ug.x));
    const float2 u0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uu.x));
    const float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ug.y));
    const float2 u1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uu.y));
    const float2 g2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ug.z));
    const float2 u2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uu.z));
    const float2 g3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ug.w));
    const float2 u3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uu.w));

    am = fmaxf(am, fmaxf(silu_mul(g0.x, u0.x), silu_mul(g0.y, u0.y)));
    am = fmaxf(am, fmaxf(silu_mul(g1.x, u1.x), silu_mul(g1.y, u1.y)));
    am = fmaxf(am, fmaxf(silu_mul(g2.x, u2.x), silu_mul(g2.y, u2.y)));
    am = fmaxf(am, fmaxf(silu_mul(g3.x, u3.x), silu_mul(g3.y, u3.y)));
  }

  am = detail::warp_reduce_max(am);
  __shared__ float s_wmax[8];
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  if (lane == 0) s_wmax[warp] = am;
  __syncthreads();

  if (warp == 0) {
    float v = (lane < 8) ? s_wmax[lane] : 0.0f;
    v = detail::warp_reduce_max(v);
    if (lane == 0) block_amax[blockIdx.x] = v;
  }
}

__global__ __launch_bounds__(256, 2)
void k_fused_gate_up_swiglu_to_nvfp4_swizzle_128x4(
    const __nv_bfloat16* __restrict__ gate_up_bf16,  // [M, 2 * I] row-major BF16
    uint8_t*             __restrict__ dst_q,         // [M_q_pad, I/2] packed E2M1
    uint32_t*            __restrict__ dst_sf_128x4,  // F8_128x4 swizzled UE4M3
    const float*         __restrict__ d_s2_act,      // optional dynamic scale_2 ptr
    float static_s2,
    float gate_post_scale,
    float up_post_scale,
    int32_t M,
    int32_t M_q_pad,
    int32_t I,
    __nv_bfloat16*       __restrict__ dst_bf16_opt = nullptr) {
  detail::pdl_wait();
  const int32_t k_scales    = I >> 4;
  const int32_t num_k_tiles = (k_scales + 3) >> 2;
  const int32_t m_eff       = (M_q_pad > M) ? M_q_pad : M;
  const int32_t m_sf_pad    = (m_eff + 127) & ~127;
  const float s2     = (d_s2_act != nullptr) ? __ldg(d_s2_act) : static_s2;
  const float inv_s2 = (s2 > 0.0f) ? (1.0f / s2) : 1.0f;

  const int32_t tid       = static_cast<int32_t>(threadIdx.x);
  const int32_t k_sub     = tid & 3;
  const size_t  quad_base = static_cast<size_t>(blockIdx.x) * 64ull + static_cast<size_t>(tid >> 2);
  const size_t  quad_step = static_cast<size_t>(gridDim.x) * 64ull;
  const int32_t q_rb      = I >> 1;

  auto silu_mul = [&](float g, float u) -> float {
    const float gs   = g * gate_post_scale;
    const float us   = u * up_post_scale;
    const float silu = (gs < -80.0f) ? 0.0f : (gs / (1.0f + __expf(-gs)));
    return silu * us;
  };

  // Compact small-M path (m_eff <= 16): process only live quads [0, M * num_k_tiles)
  // and cooperatively zero dst_q[M..M_q_pad) + dst_sf_128x4 rows [M, 128).
  if (m_eff <= 16) {
    const size_t live_quads      = static_cast<size_t>(M) * static_cast<size_t>(num_k_tiles);
    const size_t loop_live_quads = (live_quads + 7ull) & ~7ull;
    for (size_t qid = quad_base; qid < loop_live_quads; qid += quad_step) {
      const bool valid_quad = (qid < live_quads);
      const int32_t row    = valid_quad ? static_cast<int32_t>(qid / static_cast<size_t>(num_k_tiles)) : 0;
      const int32_t k_tile = valid_quad ? static_cast<int32_t>(qid - static_cast<size_t>(row) *
                                                               static_cast<size_t>(num_k_tiles)) : 0;
      const int32_t k_blk  = (k_tile << 2) + k_sub;
      uint8_t sc8 = 0u;
      if (valid_quad && k_blk < k_scales) {
        const __nv_bfloat16* row_ptr =
            gate_up_bf16 + static_cast<size_t>(row) * static_cast<size_t>(2 * I);
        const size_t col_off = static_cast<size_t>(k_blk << 4);
        const uint4* pg = reinterpret_cast<const uint4*>(row_ptr + col_off);
        const uint4* pu = reinterpret_cast<const uint4*>(row_ptr + static_cast<size_t>(I) + col_off);

        float h[16];
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
          const uint4 ug = __ldg(pg + half);
          const uint4 uu = __ldg(pu + half);
          const float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ug.x));
          const float2 u0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uu.x));
          const float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ug.y));
          const float2 u1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uu.y));
          const float2 g2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ug.z));
          const float2 u2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uu.z));
          const float2 g3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ug.w));
          const float2 u3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uu.w));
          const int b = half * 8;
          h[b + 0] = silu_mul(g0.x, u0.x); h[b + 1] = silu_mul(g0.y, u0.y);
          h[b + 2] = silu_mul(g1.x, u1.x); h[b + 3] = silu_mul(g1.y, u1.y);
          h[b + 4] = silu_mul(g2.x, u2.x); h[b + 5] = silu_mul(g2.y, u2.y);
          h[b + 6] = silu_mul(g3.x, u3.x); h[b + 7] = silu_mul(g3.y, u3.y);
        }
        if (dst_bf16_opt != nullptr) {
          uint4* out_u4 = reinterpret_cast<uint4*>(
              dst_bf16_opt + static_cast<size_t>(row) * static_cast<size_t>(I) + col_off);
          uint4 b0, b1;
          __nv_bfloat162* p0 = reinterpret_cast<__nv_bfloat162*>(&b0);
          __nv_bfloat162* p1 = reinterpret_cast<__nv_bfloat162*>(&b1);
          p0[0] = __floats2bfloat162_rn(h[0],  h[1]);
          p0[1] = __floats2bfloat162_rn(h[2],  h[3]);
          p0[2] = __floats2bfloat162_rn(h[4],  h[5]);
          p0[3] = __floats2bfloat162_rn(h[6],  h[7]);
          p1[0] = __floats2bfloat162_rn(h[8],  h[9]);
          p1[1] = __floats2bfloat162_rn(h[10], h[11]);
          p1[2] = __floats2bfloat162_rn(h[12], h[13]);
          p1[3] = __floats2bfloat162_rn(h[14], h[15]);
          out_u4[0] = b0;
          out_u4[1] = b1;
        }
        uint2 q2;
        detail::quant_block16_nvfp4(h, inv_s2, q2, sc8);
        *reinterpret_cast<uint2*>(
            dst_q + static_cast<size_t>(row) * static_cast<size_t>(q_rb) +
            static_cast<size_t>(k_blk << 3)) = q2;
      }
      const uint32_t s0  = static_cast<uint32_t>(sc8);
      const uint32_t s1  = __shfl_down_sync(0xFFFFFFFFu, s0, 1);
      const uint32_t s2b = __shfl_down_sync(0xFFFFFFFFu, s0, 2);
      const uint32_t s3  = __shfl_down_sync(0xFFFFFFFFu, s0, 3);
      if (valid_quad && k_sub == 0) {
        const uint32_t packed = (s0 & 0xFFu)
                              | ((s1 & 0xFFu) << 8)
                              | ((s2b & 0xFFu) << 16)
                              | ((s3 & 0xFFu) << 24);
        dst_sf_128x4[sf_128x4_word_offset(row, k_tile, static_cast<size_t>(num_k_tiles))] = packed;
      }
    }

    const int32_t live_ctas = static_cast<int32_t>((live_quads + 63ull) >> 6);
    const bool split_pad = (static_cast<int32_t>(gridDim.x) > live_ctas);
    if (!split_pad || static_cast<int32_t>(blockIdx.x) >= live_ctas) {
      const int32_t z_cta = split_pad
          ? (static_cast<int32_t>(blockIdx.x) - live_ctas)
          : static_cast<int32_t>(blockIdx.x);
      const int32_t z_stride = split_pad
          ? (static_cast<int32_t>(gridDim.x) - live_ctas)
          : static_cast<int32_t>(gridDim.x);
      if (M < M_q_pad) {
        const size_t total_pad_q = static_cast<size_t>(M_q_pad - M) * static_cast<size_t>(k_scales);
        uint2* q_pad_base = reinterpret_cast<uint2*>(
            dst_q + static_cast<size_t>(M) * static_cast<size_t>(q_rb));
        const size_t z_base = static_cast<size_t>(z_cta) * 256ull + static_cast<size_t>(tid);
        const size_t z_step = static_cast<size_t>(z_stride) * 256ull;
        for (size_t i = z_base; i < total_pad_q; i += z_step) {
          q_pad_base[i] = make_uint2(0u, 0u);
        }
      }
      detail::zero_sf_row0_tail_coalesced(dst_sf_128x4, num_k_tiles, M, z_cta, z_stride, tid);
    }
    detail::pdl_launch_dependents();
    return;
  }

  const size_t total_quads = static_cast<size_t>(m_sf_pad) * static_cast<size_t>(num_k_tiles);
  const size_t loop_quads  = (total_quads + 7ull) & ~7ull;

  for (size_t qid = quad_base; qid < loop_quads; qid += quad_step) {
    const bool valid_quad = (qid < total_quads);
    const int32_t row    = valid_quad ? static_cast<int32_t>(qid / static_cast<size_t>(num_k_tiles)) : 0;
    const int32_t k_tile = valid_quad ? static_cast<int32_t>(qid - static_cast<size_t>(row) *
                                                             static_cast<size_t>(num_k_tiles)) : 0;
    const int32_t k_blk  = (k_tile << 2) + k_sub;

    uint8_t sc8 = 0u;
    if (valid_quad) {
      if (row < M && k_blk < k_scales) {
        const __nv_bfloat16* row_ptr =
            gate_up_bf16 + static_cast<size_t>(row) * static_cast<size_t>(2 * I);
        const size_t col_off = static_cast<size_t>(k_blk << 4);
        const uint4* pg = reinterpret_cast<const uint4*>(row_ptr + col_off);
        const uint4* pu = reinterpret_cast<const uint4*>(row_ptr + static_cast<size_t>(I) + col_off);

        float h[16];
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
          const uint4 ug = __ldg(pg + half);
          const uint4 uu = __ldg(pu + half);
          const float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ug.x));
          const float2 u0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uu.x));
          const float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ug.y));
          const float2 u1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uu.y));
          const float2 g2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ug.z));
          const float2 u2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uu.z));
          const float2 g3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ug.w));
          const float2 u3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uu.w));
          const int b = half * 8;
          h[b + 0] = silu_mul(g0.x, u0.x); h[b + 1] = silu_mul(g0.y, u0.y);
          h[b + 2] = silu_mul(g1.x, u1.x); h[b + 3] = silu_mul(g1.y, u1.y);
          h[b + 4] = silu_mul(g2.x, u2.x); h[b + 5] = silu_mul(g2.y, u2.y);
          h[b + 6] = silu_mul(g3.x, u3.x); h[b + 7] = silu_mul(g3.y, u3.y);
        }
        if (dst_bf16_opt != nullptr) {
          uint4* out_u4 = reinterpret_cast<uint4*>(
              dst_bf16_opt + static_cast<size_t>(row) * static_cast<size_t>(I) + col_off);
          uint4 b0, b1;
          __nv_bfloat162* p0 = reinterpret_cast<__nv_bfloat162*>(&b0);
          __nv_bfloat162* p1 = reinterpret_cast<__nv_bfloat162*>(&b1);
          p0[0] = __floats2bfloat162_rn(h[0],  h[1]);
          p0[1] = __floats2bfloat162_rn(h[2],  h[3]);
          p0[2] = __floats2bfloat162_rn(h[4],  h[5]);
          p0[3] = __floats2bfloat162_rn(h[6],  h[7]);
          p1[0] = __floats2bfloat162_rn(h[8],  h[9]);
          p1[1] = __floats2bfloat162_rn(h[10], h[11]);
          p1[2] = __floats2bfloat162_rn(h[12], h[13]);
          p1[3] = __floats2bfloat162_rn(h[14], h[15]);
          out_u4[0] = b0;
          out_u4[1] = b1;
        }
        uint2 q2;
        detail::quant_block16_nvfp4(h, inv_s2, q2, sc8);
        *reinterpret_cast<uint2*>(
            dst_q + static_cast<size_t>(row) * static_cast<size_t>(q_rb) +
            static_cast<size_t>(k_blk << 3)) = q2;
      } else if (row < M_q_pad && k_blk < k_scales) {
        *reinterpret_cast<uint2*>(
            dst_q + static_cast<size_t>(row) * static_cast<size_t>(q_rb) +
            static_cast<size_t>(k_blk << 3)) = make_uint2(0u, 0u);
      }
    }

    const uint32_t s0  = static_cast<uint32_t>(sc8);
    const uint32_t s1  = __shfl_down_sync(0xFFFFFFFFu, s0, 1);
    const uint32_t s2b = __shfl_down_sync(0xFFFFFFFFu, s0, 2);
    const uint32_t s3  = __shfl_down_sync(0xFFFFFFFFu, s0, 3);
    if (valid_quad && k_sub == 0) {
      const uint32_t packed = (s0 & 0xFFu)
                            | ((s1 & 0xFFu) << 8)
                            | ((s2b & 0xFFu) << 16)
                            | ((s3 & 0xFFu) << 24);
      const size_t woff = sf_128x4_word_offset(row, k_tile, static_cast<size_t>(num_k_tiles));
      dst_sf_128x4[woff] = packed;
    }
  }
  detail::pdl_launch_dependents();
}

// =============================================================================
// 4b. Wave 10.6 Single-Pass Rowwise Dynamic Gate+Up SwiGLU -> NVFP4 + F8_128x4
//   - 1 CTA per row: 100% row-independent (M=1 == M=16 == M=64 BIT-EXACT!).
//   - Fuses optional GateUp per-row `d_row_s2_in[row]` directly into SwiGLU
//     (ZERO standalone rescale pass over [M, 39936]!), computes exact per-row
//     `d_row_s2_out[row]` (when static_s2 <= 0), and quantizes directly into
//     Down projection's NVFP4 + F8_128x4 buffer (safe even if d_row_s2_in == d_row_s2_out!).
// =============================================================================

__global__ __launch_bounds__(256, 2)
void k_fused_gate_up_swiglu_to_nvfp4_rowwise_128x4(
    const __nv_bfloat16* __restrict__ gate_up_bf16,  // [M, 2 * I] row-major BF16
    uint8_t*             __restrict__ dst_q,         // [M_q_pad, I/2] packed E2M1
    uint32_t*            __restrict__ dst_sf_128x4,  // F8_128x4 swizzled UE4M3
    const float*                      d_row_s2_in,   // optional [M] row scale from GateUp (may alias d_row_s2_out!)
    float*                            d_row_s2_out,  // optional [M_q_pad] per-row output scale_2
    float static_s2,                                 // >0: static; <=0: per-row dynamic into d_row_s2_out
    float gate_post_scale,
    float up_post_scale,
    int32_t M,
    int32_t M_q_pad,
    int32_t I,
    __nv_bfloat16*       __restrict__ dst_bf16_opt = nullptr) {
  detail::pdl_wait();
  const int32_t row         = static_cast<int32_t>(blockIdx.x);
  const int32_t tid         = static_cast<int32_t>(threadIdx.x);
  const int32_t k_scales    = I >> 4;
  const int32_t num_k_tiles = (k_scales + 3) >> 2;
  const int32_t m_eff       = (M_q_pad > M) ? M_q_pad : M;
  const int32_t m_sf_pad    = (m_eff + 127) & ~127;
  if (row >= m_sf_pad) {
    detail::pdl_launch_dependents();
    return;
  }

  const int32_t q_rb = I >> 1;
  if (row >= M) {
    if (row < M_q_pad) {
      uint2* q_row = reinterpret_cast<uint2*>(dst_q + static_cast<size_t>(row) * static_cast<size_t>(q_rb));
      for (int32_t kb = tid; kb < k_scales; kb += 256) q_row[kb] = make_uint2(0u, 0u);
      if (d_row_s2_out != nullptr && tid == 0) d_row_s2_out[row] = 0.0f;
    }
    for (int32_t kt = tid; kt < num_k_tiles; kt += 256) {
      dst_sf_128x4[sf_128x4_word_offset(row, kt, static_cast<size_t>(num_k_tiles))] = 0u;
    }
    if (m_eff <= 16 && static_cast<int32_t>(gridDim.x) == m_eff && M < m_eff) {
      detail::zero_sf_row0_tail_coalesced(
          dst_sf_128x4, num_k_tiles, m_eff, row - M, m_eff - M, tid);
    }
    detail::pdl_launch_dependents();
    return;
  }

  // Load input row scale before any write to d_row_s2_out (race-free even when aliased!)
  const float row_in_s2 = (d_row_s2_in != nullptr) ? d_row_s2_in[row] : 1.0f;
  const float g_sc = gate_post_scale * row_in_s2;
  const float u_sc = up_post_scale   * row_in_s2;

  const __nv_bfloat16* row_ptr = gate_up_bf16 + static_cast<size_t>(row) * static_cast<size_t>(2 * I);
  auto silu_mul = [&](float g, float u) -> float {
    const float gs   = g * g_sc;
    const float us   = u * u_sc;
    const float silu = (gs < -80.0f) ? 0.0f : (gs / (1.0f + __expf(-gs)));
    return silu * us;
  };

  __shared__ float s_wmax[8];
  __shared__ float s_inv_s2;
  const int lane = tid & 31;
  const int warp = tid >> 5;

  if (!(static_s2 > 0.0f)) {
    const int32_t i_u4 = I >> 3;
    const uint4* pg = reinterpret_cast<const uint4*>(row_ptr);
    const uint4* pu = reinterpret_cast<const uint4*>(row_ptr + I);
    float am = 0.0f;
    for (int32_t c8 = tid; c8 < i_u4; c8 += 256) {
      const uint4 ug = __ldg(pg + c8);
      const uint4 uu = __ldg(pu + c8);
      const float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ug.x));
      const float2 u0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uu.x));
      const float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ug.y));
      const float2 u1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uu.y));
      const float2 g2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ug.z));
      const float2 u2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uu.z));
      const float2 g3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ug.w));
      const float2 u3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uu.w));
      am = fmaxf(am, fmaxf(fabsf(silu_mul(g0.x, u0.x)), fabsf(silu_mul(g0.y, u0.y))));
      am = fmaxf(am, fmaxf(fabsf(silu_mul(g1.x, u1.x)), fabsf(silu_mul(g1.y, u1.y))));
      am = fmaxf(am, fmaxf(fabsf(silu_mul(g2.x, u2.x)), fabsf(silu_mul(g2.y, u2.y))));
      am = fmaxf(am, fmaxf(fabsf(silu_mul(g3.x, u3.x)), fabsf(silu_mul(g3.y, u3.y))));
    }
    am = detail::warp_reduce_max(am);
    if (lane == 0) s_wmax[warp] = am;
    __syncthreads();
    if (warp == 0) {
      float v = (lane < 8) ? s_wmax[lane] : 0.0f;
      v = detail::warp_reduce_max(v);
      if (lane == 0) {
        const float v_fin = isfinite(v) ? fminf(v, 3.0e38f) : 3.0e38f;
        const float s2    = fmaxf(v_fin * (1.0f / kNvfp4GlobalDenom), kNvfp4MinScale2);
        if (d_row_s2_out != nullptr) d_row_s2_out[row] = s2;
        s_inv_s2 = 1.0f / s2;
      }
    }
    __syncthreads();
  } else {
    __syncthreads();
    if (d_row_s2_out != nullptr && tid == 0) d_row_s2_out[row] = static_s2;
    __syncthreads();
  }
  const float inv_s2 = (static_s2 > 0.0f) ? (1.0f / static_s2) : s_inv_s2;

  const int32_t k_sub        = tid & 3;
  const int32_t quad_in_cta  = tid >> 2;
  const int32_t loop_k_tiles = (num_k_tiles + 7) & ~7;
  uint8_t* row_q = dst_q + static_cast<size_t>(row) * static_cast<size_t>(q_rb);

  for (int32_t kt = quad_in_cta; kt < loop_k_tiles; kt += 64) {
    const bool valid_kt = (kt < num_k_tiles);
    const int32_t k_blk = (kt << 2) + k_sub;
    uint8_t sc8 = 0u;
    if (valid_kt && k_blk < k_scales) {
      const size_t col_off = static_cast<size_t>(k_blk << 4);
      const uint4* pg = reinterpret_cast<const uint4*>(row_ptr + col_off);
      const uint4* pu = reinterpret_cast<const uint4*>(row_ptr + static_cast<size_t>(I) + col_off);

      float h[16];
      #pragma unroll
      for (int half = 0; half < 2; ++half) {
        const uint4 ug = __ldg(pg + half);
        const uint4 uu = __ldg(pu + half);
        const float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ug.x));
        const float2 u0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uu.x));
        const float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ug.y));
        const float2 u1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uu.y));
        const float2 g2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ug.z));
        const float2 u2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uu.z));
        const float2 g3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ug.w));
        const float2 u3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uu.w));
        const int b = half * 8;
        h[b + 0] = silu_mul(g0.x, u0.x); h[b + 1] = silu_mul(g0.y, u0.y);
        h[b + 2] = silu_mul(g1.x, u1.x); h[b + 3] = silu_mul(g1.y, u1.y);
        h[b + 4] = silu_mul(g2.x, u2.x); h[b + 5] = silu_mul(g2.y, u2.y);
        h[b + 6] = silu_mul(g3.x, u3.x); h[b + 7] = silu_mul(g3.y, u3.y);
      }
      if (dst_bf16_opt != nullptr) {
        uint4* out_u4 = reinterpret_cast<uint4*>(
            dst_bf16_opt + static_cast<size_t>(row) * static_cast<size_t>(I) + col_off);
        uint4 b0, b1;
        __nv_bfloat162* p0 = reinterpret_cast<__nv_bfloat162*>(&b0);
        __nv_bfloat162* p1 = reinterpret_cast<__nv_bfloat162*>(&b1);
        p0[0] = __floats2bfloat162_rn(h[0],  h[1]);
        p0[1] = __floats2bfloat162_rn(h[2],  h[3]);
        p0[2] = __floats2bfloat162_rn(h[4],  h[5]);
        p0[3] = __floats2bfloat162_rn(h[6],  h[7]);
        p1[0] = __floats2bfloat162_rn(h[8],  h[9]);
        p1[1] = __floats2bfloat162_rn(h[10], h[11]);
        p1[2] = __floats2bfloat162_rn(h[12], h[13]);
        p1[3] = __floats2bfloat162_rn(h[14], h[15]);
        out_u4[0] = b0;
        out_u4[1] = b1;
      }
      uint2 q2;
      detail::quant_block16_nvfp4(h, inv_s2, q2, sc8);
      *reinterpret_cast<uint2*>(row_q + static_cast<size_t>(k_blk << 3)) = q2;
    }
    const uint32_t s0  = static_cast<uint32_t>(sc8);
    const uint32_t s1  = __shfl_down_sync(0xFFFFFFFFu, s0, 1);
    const uint32_t s2b = __shfl_down_sync(0xFFFFFFFFu, s0, 2);
    const uint32_t s3  = __shfl_down_sync(0xFFFFFFFFu, s0, 3);
    if (valid_kt && k_sub == 0) {
      const uint32_t packed = (s0 & 0xFFu)
                            | ((s1 & 0xFFu) << 8)
                            | ((s2b & 0xFFu) << 16)
                            | ((s3 & 0xFFu) << 24);
      dst_sf_128x4[sf_128x4_word_offset(row, kt, static_cast<size_t>(num_k_tiles))] = packed;
    }
  }
  if (m_eff <= 16 && static_cast<int32_t>(gridDim.x) == m_eff && M == m_eff) {
    detail::zero_sf_row0_tail_coalesced(
        dst_sf_128x4, num_k_tiles, m_eff, row, m_eff, tid);
  }
  detail::pdl_launch_dependents();
}

// =============================================================================
// 4c. Wave 10.6 Fast High-SM L2-Resident BF16 Logits Top-K (K = 1..64)
//   - Consumes cublasLt NVFP4 [M, V] BF16 logits directly from L2.
//   - 99.5% fast-skip threshold filter: zero shuffles/sorts on non-qualifying octets!
//   - Exact deterministic IEEE-754 tie-break (larger finite wins, ties -> smaller ID).
//   - Register-only warp Top-K (0 local arrays -> 0B stack/local spills across 5 archs).
// =============================================================================

template <bool TOP64>
__global__ __launch_bounds__(256, 2)
void k_sm120_bf16_logits_topk_stage1(
    const __nv_bfloat16* __restrict__ d_logits_bf16,
    const int32_t*       __restrict__ row_id_map,
    const float*         __restrict__ d_row_scale,
    int32_t M,
    int32_t V,
    int32_t v_splits,
    int32_t top_k,
    float   base_scale,
    float   softcap,
    detail::TopKValIdx*  __restrict__ d_partial,
    float*               __restrict__ d_top_vals_direct,
    int32_t*             __restrict__ d_top_ids_direct) {
  detail::pdl_wait();
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (m >= M || b >= v_splits) {
    detail::pdl_launch_dependents();
    return;
  }

  const int32_t tid    = static_cast<int32_t>(threadIdx.x);
  const int32_t wid    = tid >> 5;
  const int32_t lane   = tid & 31;
  const int32_t k_lane = TOP64 ? (top_k - 33) : (top_k - 1);

  const float row_mul = (d_row_scale != nullptr) ? __ldg(d_row_scale + m) : 1.0f;
  const float scale   = base_scale * row_mul;

  const __nv_bfloat16* row_ptr = d_logits_bf16 + static_cast<size_t>(m) * static_cast<size_t>(V);

  float   v0 = detail::kTopKNegInf, v1 = detail::kTopKNegInf;
  int32_t i0 = -1,                  i1 = -1;

  auto push_val = [&](float val, int32_t gid) {
    if constexpr (TOP64) detail::warp_insert_batch_64(v0, i0, v1, i1, val, gid, k_lane, lane);
    else                 detail::warp_insert_batch_32(v0, i0,         val, gid, k_lane, lane);
  };

  auto eval_logit = [&](float raw) -> float {
    const float x = raw * scale;
    return (softcap > 0.0f) ? (softcap * tanhf(x)) : x;
  };

  if (((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u) && V >= 8) {
    const int32_t v_vec     = V >> 3;
    const int32_t chunk_vec = (v_vec + v_splits - 1) / v_splits;
    const int32_t v0_vec    = b * chunk_vec;
    const int32_t v1_vec    = (v0_vec + chunk_vec < v_vec) ? (v0_vec + chunk_vec) : v_vec;
    const int32_t span_vec  = (v1_vec > v0_vec) ? (v1_vec - v0_vec) : 0;
    const int32_t loop_end  = v0_vec + ((span_vec + 255) & ~255);
    const uint4*  row_u4    = reinterpret_cast<const uint4*>(row_ptr);

    for (int32_t iv = v0_vec + tid; iv < loop_end; iv += 256) {
      const bool valid = (iv < v1_vec);
      float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
      float r4 = 0.0f, r5 = 0.0f, r6 = 0.0f, r7 = 0.0f;
      if (valid) {
        const uint4 u = __ldg(row_u4 + iv);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
        r0 = f0.x; r1 = f0.y; r2 = f1.x; r3 = f1.y;
        r4 = f2.x; r5 = f2.y; r6 = f3.x; r7 = f3.y;
      }

      const float   tv = TOP64 ? __shfl_sync(0xFFFFFFFFu, v1, k_lane) : __shfl_sync(0xFFFFFFFFu, v0, k_lane);
      const int32_t ti = TOP64 ? __shfl_sync(0xFFFFFFFFu, i1, k_lane) : __shfl_sync(0xFFFFFFFFu, i0, k_lane);

      bool might_enter = false;
      if (valid) {
        if (ti < 0 || !(scale > 0.0f) || (tv != tv)) {
          might_enter = true;
        } else {
          const float rmax = fmaxf(fmaxf(fmaxf(r0, r1), fmaxf(r2, r3)),
                                   fmaxf(fmaxf(r4, r5), fmaxf(r6, r7)));
          const float vmax = eval_logit(rmax);
          might_enter = !(vmax < tv) && (vmax == vmax);
        }
      }

      if (__ballot_sync(0xFFFFFFFFu, might_enter) != 0u) {
        const int32_t base_idx = iv << 3;
        auto feed = [&](float r, int32_t off) {
          const int32_t loc = base_idx + off;
          const float   val = valid ? eval_logit(r) : detail::kTopKNegInf;
          const int32_t gid = valid ? ((row_id_map != nullptr) ? __ldg(row_id_map + loc) : loc) : -1;
          push_val(val, gid);
        };
        feed(r0, 0); feed(r1, 1); feed(r2, 2); feed(r3, 3);
        feed(r4, 4); feed(r5, 5); feed(r6, 6); feed(r7, 7);
      }
    }

    // Trailing V % 8 elements in the last split (warp-convergent)
    if (b == v_splits - 1 && (V & 7) != 0) {
      const int32_t tail_idx = (v_vec << 3) + tid;
      const bool    ok       = (tail_idx < V);
      const float   val      = ok ? eval_logit(__bfloat162float(__ldg(row_ptr + tail_idx))) : detail::kTopKNegInf;
      const int32_t gid      = ok ? ((row_id_map != nullptr) ? __ldg(row_id_map + tail_idx) : tail_idx) : -1;
      push_val(val, gid);
    }
  } else {
    // General unaligned scalar fallback (warp-convergent)
    const int32_t chunk_v  = (V + v_splits - 1) / v_splits;
    const int32_t v0_i     = b * chunk_v;
    const int32_t v1_i     = (v0_i + chunk_v < V) ? (v0_i + chunk_v) : V;
    const int32_t span_v   = (v1_i > v0_i) ? (v1_i - v0_i) : 0;
    const int32_t loop_end = v0_i + ((span_v + 255) & ~255);
    for (int32_t idx = v0_i + tid; idx < loop_end; idx += 256) {
      const bool    ok  = (idx < v1_i);
      const float   val = ok ? eval_logit(__bfloat162float(__ldg(row_ptr + idx))) : detail::kTopKNegInf;
      const int32_t gid = ok ? ((row_id_map != nullptr) ? __ldg(row_id_map + idx) : idx) : -1;
      push_val(val, gid);
    }
  }

  // Merge 8 warps inside CTA via tiny SMEM (2 KiB for K<=32, 4 KiB for K<=64)
  constexpr int32_t kStride = TOP64 ? 64 : 32;
  alignas(8) __shared__ detail::TopKValIdx s_w[8 * kStride];
  if (lane < top_k) {
    s_w[wid * kStride + lane] = detail::TopKValIdx{v0, i0};
  }
  if constexpr (TOP64) {
    if (32 + lane < top_k) {
      s_w[wid * kStride + 32 + lane] = detail::TopKValIdx{v1, i1};
    }
  }
  __syncthreads();

  if (wid == 0) {
    #pragma unroll
    for (int w = 1; w < 8; ++w) {
      const detail::TopKValIdx c0 = (lane < top_k)
          ? s_w[w * kStride + lane]
          : detail::TopKValIdx{detail::kTopKNegInf, -1};
      push_val(c0.val, c0.idx);
      if constexpr (TOP64) {
        const detail::TopKValIdx c1 = (32 + lane < top_k)
            ? s_w[w * kStride + 32 + lane]
            : detail::TopKValIdx{detail::kTopKNegInf, -1};
        push_val(c1.val, c1.idx);
      }
    }

    if (v_splits == 1) {
      const size_t row_off = static_cast<size_t>(m) * static_cast<size_t>(top_k);
      if (lane < top_k) {
        d_top_vals_direct[row_off + lane] = v0;
        d_top_ids_direct[row_off + lane]  = (i0 >= 0) ? i0 : 0;
      }
      if constexpr (TOP64) {
        if (32 + lane < top_k) {
          d_top_vals_direct[row_off + 32 + lane] = v1;
          d_top_ids_direct[row_off + 32 + lane]  = (i1 >= 0) ? i1 : 0;
        }
      }
    } else {
      const size_t out_off =
          (static_cast<size_t>(m) * static_cast<size_t>(v_splits) + static_cast<size_t>(b)) *
          static_cast<size_t>(top_k);
      if (lane < top_k) {
        d_partial[out_off + lane] = detail::TopKValIdx{v0, i0};
      }
      if constexpr (TOP64) {
        if (32 + lane < top_k) {
          d_partial[out_off + 32 + lane] = detail::TopKValIdx{v1, i1};
        }
      }
    }
  }
  detail::pdl_launch_dependents();
}

template <bool TOP64>
__global__ __launch_bounds__(256, 2)
void k_sm120_bf16_logits_topk_stage2(
    const detail::TopKValIdx* __restrict__ d_partial,  // [M, v_splits * top_k]
    int32_t M,
    int32_t v_splits,
    int32_t top_k,
    float*                    __restrict__ d_top_vals, // [M, top_k]
    int32_t*                  __restrict__ d_top_ids) {
  detail::pdl_wait();
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M) {
    detail::pdl_launch_dependents();
    return;
  }

  const int32_t tid      = static_cast<int32_t>(threadIdx.x);
  const int32_t wid      = tid >> 5;
  const int32_t lane     = tid & 31;
  const int32_t k_lane   = TOP64 ? (top_k - 33) : (top_k - 1);
  const int32_t total    = v_splits * top_k;
  const int32_t loop_end = (total + 255) & ~255;

  const detail::TopKValIdx* row_part = d_partial + static_cast<size_t>(m) * static_cast<size_t>(total);

  float   v0 = detail::kTopKNegInf, v1 = detail::kTopKNegInf;
  int32_t i0 = -1,                  i1 = -1;

  auto push_val = [&](float val, int32_t gid) {
    if constexpr (TOP64) detail::warp_insert_batch_64(v0, i0, v1, i1, val, gid, k_lane, lane);
    else                 detail::warp_insert_batch_32(v0, i0,         val, gid, k_lane, lane);
  };

  for (int32_t idx = tid; idx < loop_end; idx += 256) {
    const detail::TopKValIdx c = (idx < total)
        ? row_part[idx]
        : detail::TopKValIdx{detail::kTopKNegInf, -1};
    push_val(c.val, c.idx);
  }

  constexpr int32_t kStride = TOP64 ? 64 : 32;
  alignas(8) __shared__ detail::TopKValIdx s_w[8 * kStride];
  if (lane < top_k) {
    s_w[wid * kStride + lane] = detail::TopKValIdx{v0, i0};
  }
  if constexpr (TOP64) {
    if (32 + lane < top_k) {
      s_w[wid * kStride + 32 + lane] = detail::TopKValIdx{v1, i1};
    }
  }
  __syncthreads();

  if (wid == 0) {
    #pragma unroll
    for (int w = 1; w < 8; ++w) {
      const detail::TopKValIdx c0 = (lane < top_k)
          ? s_w[w * kStride + lane]
          : detail::TopKValIdx{detail::kTopKNegInf, -1};
      push_val(c0.val, c0.idx);
      if constexpr (TOP64) {
        const detail::TopKValIdx c1 = (32 + lane < top_k)
            ? s_w[w * kStride + 32 + lane]
            : detail::TopKValIdx{detail::kTopKNegInf, -1};
        push_val(c1.val, c1.idx);
      }
    }

    const size_t row_off = static_cast<size_t>(m) * static_cast<size_t>(top_k);
    if (lane < top_k) {
      d_top_vals[row_off + lane] = v0;
      d_top_ids[row_off + lane]  = (i0 >= 0) ? i0 : 0;
    }
    if constexpr (TOP64) {
      if (32 + lane < top_k) {
        d_top_vals[row_off + 32 + lane] = v1;
        d_top_ids[row_off + 32 + lane]  = (i1 >= 0) ? i1 : 0;
      }
    }
  }
  detail::pdl_launch_dependents();
}

