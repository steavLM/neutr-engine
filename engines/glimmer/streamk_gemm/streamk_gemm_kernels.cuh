// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/glimmer/strata_glimmer_streamk_gemm.cuh (inside namespace glimmer_streamk).
// =============================================================================
// Internal Kernels:
//   - [A1-3] Deterministic Balanced Pairwise Reducer (0B spill, 0 atomics!)
//   - [A2-2] Mode 1 W4A16-HMMA (lop3.b32 E2M1->BF16) 6-Warp Persistent Stream-K
//   - [A2-2] Mode 2 W4A4-mxf4nvf4 6-Warp Persistent Stream-K
// =============================================================================
namespace detail {

// Strict IEEE-754 pairwise float4 subtree sum (prevents --use_fast_math reassociation!)
__device__ __forceinline__ float4 f4_add_rn(float4 a, float4 b) {
  return make_float4(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y),
                     __fadd_rn(a.z, b.z), __fadd_rn(a.w, b.w));
}

__device__ __forceinline__ float4 f4_mul_rn(float4 a, float s) {
  return make_float4(__fmul_rn(a.x, s), __fmul_rn(a.y, s),
                     __fmul_rn(a.z, s), __fmul_rn(a.w, s));
}

template <int CNT>
__device__ __forceinline__ float4 pairwise_load_sum_f4(
    const float4* __restrict__ base_f4, int32_t col4) {
  if constexpr (CNT == 1) {
    return base_f4[col4];
  } else if constexpr (CNT == 2) {
    return f4_add_rn(base_f4[0 * 16 + col4], base_f4[1 * 16 + col4]);
  } else if constexpr (CNT == 3) {
    // Canonical Down TP=4 quadrant tree: (G0 + G1) + G2
    const float4 s01 = f4_add_rn(base_f4[0 * 16 + col4], base_f4[1 * 16 + col4]);
    return f4_add_rn(s01, base_f4[2 * 16 + col4]);
  } else if constexpr (CNT == 4) {
    const float4 s01 = f4_add_rn(base_f4[0 * 16 + col4], base_f4[1 * 16 + col4]);
    const float4 s23 = f4_add_rn(base_f4[2 * 16 + col4], base_f4[3 * 16 + col4]);
    return f4_add_rn(s01, s23);
  } else if constexpr (CNT == 8) {
    const float4 a = pairwise_load_sum_f4<4>(base_f4, col4);
    const float4 b = pairwise_load_sum_f4<4>(base_f4 + 4 * 16, col4);
    return f4_add_rn(a, b);
  } else {
    float4 acc = base_f4[col4];
    #pragma unroll
    for (int i = 1; i < CNT; ++i) {
      acc = f4_add_rn(acc, base_f4[i * 16 + col4]);
    }
    return acc;
  }
}

// Fixed-Topology Deterministic Vectorized-float4 Pairwise Split-K Reducer
// Guarantees 0 ULP across sm_121a (48 SMs), sm_120a (170 SMs), TP=1, TP=2, TP=4!
template <int G_T, int Q_T, bool HAS_XS2, bool OUT_BF16, bool OUT_F32, bool USE_PDL>
__global__ __launch_bounds__(256, 2)
void k_streamk_reduce_pairwise(
    const float* __restrict__ partials,  // [M, n_n_tiles, G_T, 64]
    int32_t M, int32_t N, int32_t n_n_tiles,
    glimmer_tc::SegmentScale2Desc seg_s2,
    const float* __restrict__ x_s2,
    float out_scale_eff,
    __nv_bfloat16* __restrict__ y_bf16,
    float* __restrict__ y_f32) {
  static_assert(G_T >= 1 && Q_T >= 1 && (G_T % Q_T) == 0, "G_T must be divisible by Q_T");
  constexpr int G_PER_Q = G_T / Q_T;

  if constexpr (USE_PDL) ptx::pdl_wait();

  const int64_t tid      = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  const int64_t total_n4 = static_cast<int64_t>(n_n_tiles) * 16;  // 16 float4s = 64 floats / n_tile
  const int64_t total    = static_cast<int64_t>(M) * total_n4;
  if (tid < total) {
    const int32_t m      = static_cast<int32_t>(tid / total_n4);
    const int32_t n4     = static_cast<int32_t>(tid - static_cast<int64_t>(m) * total_n4);
    const int32_t n      = n4 << 2;
    if (n < N) {
      const int32_t n_tile = n4 >> 4;
      const int32_t col4   = n4 & 15;

      const float4* base_f4 = reinterpret_cast<const float4*>(
          partials + ((static_cast<size_t>(m) * static_cast<size_t>(n_n_tiles) + static_cast<size_t>(n_tile)) *
                      static_cast<size_t>(G_T) * 64ull));

      // All fused Glimmer segments are 16-row aligned -> n..n+3 share exact seg_s2
      float sc = seg_s2.get(n);
      if constexpr (HAS_XS2) {
        sc = __fmul_rn(sc, __ldg(x_s2 + m));
      }
      sc = __fmul_rn(sc, out_scale_eff);

      float4 y = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if constexpr (Q_T == 1) {
        y = f4_mul_rn(pairwise_load_sum_f4<G_PER_Q>(base_f4, col4), sc);
      } else if constexpr (Q_T == 2) {
        const float4 r0 = f4_mul_rn(pairwise_load_sum_f4<G_PER_Q>(base_f4 + 0 * G_PER_Q * 16, col4), sc);
        const float4 r1 = f4_mul_rn(pairwise_load_sum_f4<G_PER_Q>(base_f4 + 1 * G_PER_Q * 16, col4), sc);
        y = f4_add_rn(r0, r1);
      } else if constexpr (Q_T == 4) {
        // Exact TP=4 canonical balanced pairwise tree: ((R0 + R1) + (R2 + R3))
        const float4 r0 = f4_mul_rn(pairwise_load_sum_f4<G_PER_Q>(base_f4 + 0 * G_PER_Q * 16, col4), sc);
        const float4 r1 = f4_mul_rn(pairwise_load_sum_f4<G_PER_Q>(base_f4 + 1 * G_PER_Q * 16, col4), sc);
        const float4 r2 = f4_mul_rn(pairwise_load_sum_f4<G_PER_Q>(base_f4 + 2 * G_PER_Q * 16, col4), sc);
        const float4 r3 = f4_mul_rn(pairwise_load_sum_f4<G_PER_Q>(base_f4 + 3 * G_PER_Q * 16, col4), sc);
        y = f4_add_rn(f4_add_rn(r0, r1), f4_add_rn(r2, r3));
      }

      const size_t out_idx = static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(n);
      const bool bf16_aligned = !OUT_BF16 || ((reinterpret_cast<uintptr_t>(y_bf16 + out_idx) & 7ull) == 0ull);
      const bool f32_aligned  = !OUT_F32  || ((reinterpret_cast<uintptr_t>(y_f32  + out_idx) & 15ull) == 0ull);
      if (n + 4 <= N && bf16_aligned && f32_aligned) {
        if constexpr (OUT_BF16) {
          const __nv_bfloat162 b01 = __float22bfloat162_rn(make_float2(y.x, y.y));
          const __nv_bfloat162 b23 = __float22bfloat162_rn(make_float2(y.z, y.w));
          uint2 pack;
          pack.x = *reinterpret_cast<const uint32_t*>(&b01);
          pack.y = *reinterpret_cast<const uint32_t*>(&b23);
          *reinterpret_cast<uint2*>(y_bf16 + out_idx) = pack;
        }
        if constexpr (OUT_F32) {
          *reinterpret_cast<float4*>(y_f32 + out_idx) = y;
        }
      } else {
        const float vals[4] = {y.x, y.y, y.z, y.w};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
          if (n + k < N) {
            if constexpr (OUT_BF16) y_bf16[out_idx + k] = __float2bfloat16_rn(vals[k]);
            if constexpr (OUT_F32)  y_f32[out_idx + k]  = vals[k];
          }
        }
      }
    }
  }
  if constexpr (USE_PDL) {
    __syncthreads();
    ptx::pdl_launch_dependents();
  }
}

// =============================================================================
// Mode 1 (W4A16-HMMA) Helpers: lop3.b32 E2M1->BF16 + mma.m16n8k16.bf16
// =============================================================================

// Compute 32 K-elements (2 x k16) for M=1 resident BF16 activation in SMEM
__device__ __forceinline__ void w4a16_lop3_mma_k32_m1(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t q_r0, uint32_t q_r8,
    uint8_t sc_r0_0, uint8_t sc_r8_0,
    uint8_t sc_r0_1, uint8_t sc_r8_1,
    const uint32_t* __restrict__ sx_u32,  // BF16x2 vector for tok 0 starting at this k32
    int lane, int grp, int t4) {
  const int base = lane & ~3;
  const uint32_t sh = static_cast<uint32_t>(t4 << 3);

  // First k16 (k = 0..15)
  {
    const uint32_t w0_lo = __shfl_sync(0xFFFFFFFFu, q_r0, base + 0);
    const uint32_t w0_hi = __shfl_sync(0xFFFFFFFFu, q_r0, base + 1);
    const uint32_t w8_lo = __shfl_sync(0xFFFFFFFFu, q_r8, base + 0);
    const uint32_t w8_hi = __shfl_sync(0xFFFFFFFFu, q_r8, base + 1);
    uint32_t sc0_bf2, sc8_bf2;
    ptx::ue4m3_pair_to_bf16x2_2p118(sc_r0_0, sc_r8_0, sc0_bf2, sc8_bf2);
    const uint32_t a0 = ptx::e2m1x2_scaled_to_bf16x2_lop3_2m8(w0_lo, sh, sc0_bf2);
    const uint32_t a1 = ptx::e2m1x2_scaled_to_bf16x2_lop3_2m8(w8_lo, sh, sc8_bf2);
    const uint32_t a2 = ptx::e2m1x2_scaled_to_bf16x2_lop3_2m8(w0_hi, sh, sc0_bf2);
    const uint32_t a3 = ptx::e2m1x2_scaled_to_bf16x2_lop3_2m8(w8_hi, sh, sc8_bf2);
    const uint32_t b0 = (grp == 0) ? sx_u32[0 + t4] : 0u;
    const uint32_t b1 = (grp == 0) ? sx_u32[4 + t4] : 0u;
    glimmer_tc::detail::mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
  }
  // Second k16 (k = 16..31)
  {
    const uint32_t w0_lo = __shfl_sync(0xFFFFFFFFu, q_r0, base + 2);
    const uint32_t w0_hi = __shfl_sync(0xFFFFFFFFu, q_r0, base + 3);
    const uint32_t w8_lo = __shfl_sync(0xFFFFFFFFu, q_r8, base + 2);
    const uint32_t w8_hi = __shfl_sync(0xFFFFFFFFu, q_r8, base + 3);
    uint32_t sc0_bf2, sc8_bf2;
    ptx::ue4m3_pair_to_bf16x2_2p118(sc_r0_1, sc_r8_1, sc0_bf2, sc8_bf2);
    const uint32_t a0 = ptx::e2m1x2_scaled_to_bf16x2_lop3_2m8(w0_lo, sh, sc0_bf2);
    const uint32_t a1 = ptx::e2m1x2_scaled_to_bf16x2_lop3_2m8(w8_lo, sh, sc8_bf2);
    const uint32_t a2 = ptx::e2m1x2_scaled_to_bf16x2_lop3_2m8(w0_hi, sh, sc0_bf2);
    const uint32_t a3 = ptx::e2m1x2_scaled_to_bf16x2_lop3_2m8(w8_hi, sh, sc8_bf2);
    const uint32_t b0 = (grp == 0) ? sx_u32[8 + t4]  : 0u;
    const uint32_t b1 = (grp == 0) ? sx_u32[12 + t4] : 0u;
    glimmer_tc::detail::mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
  }
}

// Compute 32 K-elements (2 x k16) for M > 1 XOR-swizzled BF16 activation in SMEM
// sx_k128 holds [M_TILE][16] of uint4 with 0-bank-conflict swizzle c ^ (tok & 7)
template <int NT>
__device__ __forceinline__ void w4a16_lop3_mma_k32_sw(
    float (&acc)[NT][4],
    uint32_t q_r0, uint32_t q_r8,
    uint8_t sc_r0_0, uint8_t sc_r8_0,
    uint8_t sc_r0_1, uint8_t sc_r8_1,
    const uint4* __restrict__ sx_k128,
    int k32_idx, int lane, int grp, int t4) {
  const int base = lane & ~3;
  const uint32_t sh = static_cast<uint32_t>(t4 << 3);

  // First k16 (chunks c0 = k32_idx*4 + 0, c1 = k32_idx*4 + 1)
  {
    const uint32_t w0_lo = __shfl_sync(0xFFFFFFFFu, q_r0, base + 0);
    const uint32_t w0_hi = __shfl_sync(0xFFFFFFFFu, q_r0, base + 1);
    const uint32_t w8_lo = __shfl_sync(0xFFFFFFFFu, q_r8, base + 0);
    const uint32_t w8_hi = __shfl_sync(0xFFFFFFFFu, q_r8, base + 1);
    uint32_t sc0_bf2, sc8_bf2;
    ptx::ue4m3_pair_to_bf16x2_2p118(sc_r0_0, sc_r8_0, sc0_bf2, sc8_bf2);
    const uint32_t a0 = ptx::e2m1x2_scaled_to_bf16x2_lop3_2m8(w0_lo, sh, sc0_bf2);
    const uint32_t a1 = ptx::e2m1x2_scaled_to_bf16x2_lop3_2m8(w8_lo, sh, sc8_bf2);
    const uint32_t a2 = ptx::e2m1x2_scaled_to_bf16x2_lop3_2m8(w0_hi, sh, sc0_bf2);
    const uint32_t a3 = ptx::e2m1x2_scaled_to_bf16x2_lop3_2m8(w8_hi, sh, sc8_bf2);
    const int sw0 = ((k32_idx << 2) + 0) ^ grp;
    const int sw1 = ((k32_idx << 2) + 1) ^ grp;
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int tok = (t << 3) + grp;
      const uint32_t* row_u32 = reinterpret_cast<const uint32_t*>(sx_k128 + tok * 16);
      const uint32_t b0 = row_u32[(sw0 << 2) + t4];
      const uint32_t b1 = row_u32[(sw1 << 2) + t4];
      glimmer_tc::detail::mma_m16n8k16_bf16(
          acc[t][0], acc[t][1], acc[t][2], acc[t][3], a0, a1, a2, a3, b0, b1);
    }
  }
  // Second k16 (chunks c0 = k32_idx*4 + 2, c1 = k32_idx*4 + 3)
  {
    const uint32_t w0_lo = __shfl_sync(0xFFFFFFFFu, q_r0, base + 2);
    const uint32_t w0_hi = __shfl_sync(0xFFFFFFFFu, q_r0, base + 3);
    const uint32_t w8_lo = __shfl_sync(0xFFFFFFFFu, q_r8, base + 2);
    const uint32_t w8_hi = __shfl_sync(0xFFFFFFFFu, q_r8, base + 3);
    uint32_t sc0_bf2, sc8_bf2;
    ptx::ue4m3_pair_to_bf16x2_2p118(sc_r0_1, sc_r8_1, sc0_bf2, sc8_bf2);
    const uint32_t a0 = ptx::e2m1x2_scaled_to_bf16x2_lop3_2m8(w0_lo, sh, sc0_bf2);
    const uint32_t a1 = ptx::e2m1x2_scaled_to_bf16x2_lop3_2m8(w8_lo, sh, sc8_bf2);
    const uint32_t a2 = ptx::e2m1x2_scaled_to_bf16x2_lop3_2m8(w0_hi, sh, sc0_bf2);
    const uint32_t a3 = ptx::e2m1x2_scaled_to_bf16x2_lop3_2m8(w8_hi, sh, sc8_bf2);
    const int sw0 = ((k32_idx << 2) + 2) ^ grp;
    const int sw1 = ((k32_idx << 2) + 3) ^ grp;
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int tok = (t << 3) + grp;
      const uint32_t* row_u32 = reinterpret_cast<const uint32_t*>(sx_k128 + tok * 16);
      const uint32_t b0 = row_u32[(sw0 << 2) + t4];
      const uint32_t b1 = row_u32[(sw1 << 2) + t4];
      glimmer_tc::detail::mma_m16n8k16_bf16(
          acc[t][0], acc[t][1], acc[t][2], acc[t][3], a0, a1, a2, a3, b0, b1);
    }
  }
}

// =============================================================================
// Mode 1A: 6-Warp Persistent Stream-K W4A16-HMMA (M = 1, Resident BF16 x <= 8192)
//   - __launch_bounds__(192, 1): 4 N-partitioned consumers + 1 TMA producer + 1 epilogue
//   - STAGES=3, BK_STAGE=512 (4 contiguous k128 = 4096 B Q + 2 k256 S per rg!)
//   - n_tile-major DRAM row-buffer locality + vectorized float4 epilogue
//   - Dynamic SMEM: 70,912 B (69.25 KiB P6) / 72,448 B (70.75 KiB P8) <= 101,376 B!
// =============================================================================
template <bool P6, int MAX_K = 8192, int STAGES = kStreamKStages>
static constexpr size_t streamk_w4a16_m1_smem_bytes() {
  static_assert(STAGES == 2 || STAGES == 3, "STAGES must be 2 or 3");
  constexpr int EPI_STAGES = 2;
  constexpr int S_TILE_B   = P6 ? 192 : 256;
  constexpr size_t q_b     = static_cast<size_t>(STAGES) * 4ull * 4096ull;       // 49,152 B (STAGES=3) / 32,768 B (STAGES=2)
  constexpr size_t s_b     = static_cast<size_t>(STAGES) * 4ull * 2ull * S_TILE_B;
  constexpr size_t x_off   = (q_b + s_b + 127ull) & ~127ull;
  constexpr size_t x_b     = static_cast<size_t>(MAX_K) * 2ull;                  // 16 KiB (K<=8192), 13 KiB (K<=6656), or 40 KiB (K<=20480)
  constexpr size_t epi_off = (x_off + x_b + 15ull) & ~15ull;
  constexpr size_t epi_b   = static_cast<size_t>(EPI_STAGES) * kEpiStrideF32 * sizeof(float);
  constexpr size_t mb_off  = (epi_off + epi_b + 7ull) & ~7ull;
  return mb_off + static_cast<size_t>(2 * STAGES + 2 * EPI_STAGES) * sizeof(uint64_t);
}

__device__ __forceinline__ int32_t m1_k128_step_cnt(int32_t k128, int32_t k_end) {
  if ((k128 & 1) != 0) return 1;
  const int32_t rem = k_end - k128;
  if (rem >= 4) return 4;
  if (rem >= 2) return 2;
  return 1;
}

template <bool P6, bool L2_NORMAL, bool USE_PDL, int MAX_K = 8192, int STAGES = kStreamKStages>
__global__ __launch_bounds__(kStreamKThreads, 1)
void k_streamk_w4a16_m1(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    int32_t n_row_tiles, int32_t n_k128, int32_t n_k256,
    uint8_t p6_bo,
    const __nv_bfloat16* __restrict__ x_bf16,
    int32_t K,
    SplitKPlan plan,
    float* __restrict__ partials) {
  static_assert(STAGES == 2 || STAGES == 3, "STAGES must be 2 or 3");
  constexpr int EPI_STAGES = 2;
  constexpr int S_TILE_B   = P6 ? 192 : 256;
  constexpr int Q_RG_B     = 4096;
  constexpr int Q_STG_B    = 4 * Q_RG_B;
  constexpr int S_RG_B     = 2 * S_TILE_B;
  constexpr int S_STG_B    = 4 * S_RG_B;

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;

  extern __shared__ __align__(16) uint8_t dyn_smem[];
  constexpr size_t q_b     = static_cast<size_t>(STAGES) * Q_STG_B;
  constexpr size_t s_b     = static_cast<size_t>(STAGES) * S_STG_B;
  constexpr size_t x_off   = (q_b + s_b + 127ull) & ~127ull;
  constexpr size_t x_b     = static_cast<size_t>(MAX_K) * 2ull;
  constexpr size_t epi_off = (x_off + x_b + 15ull) & ~15ull;
  constexpr size_t epi_b   = static_cast<size_t>(EPI_STAGES) * kEpiStrideF32 * sizeof(float);
  constexpr size_t mb_off  = (epi_off + epi_b + 7ull) & ~7ull;

  uint8_t*  s_q_base       = dyn_smem;
  uint8_t*  s_s_base       = dyn_smem + q_b;
  uint32_t* s_x            = reinterpret_cast<uint32_t*>(dyn_smem + x_off);
  float*    s_epi_base     = reinterpret_cast<float*>(dyn_smem + epi_off);
  uint64_t* mbar_full      = reinterpret_cast<uint64_t*>(dyn_smem + mb_off);
  uint64_t* mbar_empty     = mbar_full + STAGES;
  uint64_t* mbar_epi_full  = mbar_empty + STAGES;
  uint64_t* mbar_epi_empty = mbar_epi_full + EPI_STAGES;

  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      ptx::mbarrier_init(&mbar_full[s], 1u);
      ptx::mbarrier_init(&mbar_empty[s], 4u);
    }
    #pragma unroll
    for (int e = 0; e < EPI_STAGES; ++e) {
      ptx::mbarrier_init(&mbar_epi_full[e], 4u);
      ptx::mbarrier_init(&mbar_epi_empty[e], 1u);
    }
    ptx::fence_proxy_async_shared_cta();
  }
  __syncthreads();

  if constexpr (USE_PDL) ptx::pdl_wait();

  const int n_u4 = K >> 3;
  const uint4* x_u4 = reinterpret_cast<const uint4*>(x_bf16);
  uint4* sx_u4 = reinterpret_cast<uint4*>(s_x);
  for (int i = tid; i < n_u4; i += kStreamKThreads) {
    sx_u4[i] = __ldg(x_u4 + i);
  }
  __syncthreads();

  const int n_n_tiles  = (n_row_tiles + 3) >> 2;
  const int G          = plan.num_groups;
  const int total_work = n_n_tiles * G;

  if (wid == 4) {
    if (lane == 0) {
      int stg = 0;
      int issued = 0;
      uint32_t empty_par = 0u;
      for (int w = static_cast<int>(blockIdx.x); w < total_work; w += static_cast<int>(gridDim.x)) {
        // n_tile-major: adjacent SMs stream contiguous DRAM pages of the same n_tile!
        const int n_tile = w / G;
        const int g      = w - n_tile * G;
        int32_t k_beg = 0, k_end = 0;
        plan.group_k128_range(g, k_beg, k_end);
        const int rg0 = n_tile << 2;

        for (int k128 = k_beg; k128 < k_end; ) {
          const int cnt  = m1_k128_step_cnt(k128, k_end);
          const int k256 = k128 >> 1;
          const int ns   = (cnt == 4) ? 2 : 1;
          if (issued >= STAGES) {
            ptx::mbarrier_wait_parity(&mbar_empty[stg], (empty_par >> stg) & 1u);
            empty_par ^= (1u << stg);
          }
          const int n_valid = min(4, n_row_tiles - rg0);
          const uint32_t qb = static_cast<uint32_t>(cnt) * 1024u;
          const uint32_t sb = static_cast<uint32_t>(ns) * static_cast<uint32_t>(S_TILE_B);
          ptx::mbarrier_expect_tx(&mbar_full[stg], static_cast<uint32_t>(n_valid) * (qb + sb));

          uint8_t* q_dst = s_q_base + stg * Q_STG_B;
          uint8_t* s_dst = s_s_base + stg * S_STG_B;
          #pragma unroll
          for (int r = 0; r < 4; ++r) {
            const int rg = rg0 + r;
            if (rg < n_row_tiles) {
              const size_t q_off = (static_cast<size_t>(rg) * n_k128 + k128) * 1024ull;
              const size_t s_off = (static_cast<size_t>(rg) * n_k256 + k256) * S_TILE_B;
              ptx::tma1d_weight_load<L2_NORMAL>(q_dst + r * Q_RG_B, q_tiles + q_off, qb, &mbar_full[stg]);
              ptx::tma1d_weight_load<L2_NORMAL>(s_dst + r * S_RG_B, s_tiles + s_off, sb, &mbar_full[stg]);
            }
          }
          ++issued;
          if (++stg == STAGES) stg = 0;
          k128 += cnt;
        }
      }
    }
  } else if (wid < 4) {
    int stg = 0;
    uint32_t full_par = 0u;
    int es = 0;
    int tile_iter = 0;
    uint32_t epi_empty_par = 0u;

    for (int w = static_cast<int>(blockIdx.x); w < total_work; w += static_cast<int>(gridDim.x)) {
      const int n_tile = w / G;
      const int g      = w - n_tile * G;
      int32_t k_beg = 0, k_end = 0;
      plan.group_k128_range(g, k_beg, k_end);
      const int my_rg = (n_tile << 2) + wid;
      const bool rg_valid = (my_rg < n_row_tiles);

      float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
      for (int k128 = k_beg; k128 < k_end; ) {
        const int cnt = m1_k128_step_cnt(k128, k_end);
        ptx::mbarrier_wait_parity(&mbar_full[stg], (full_par >> stg) & 1u);
        full_par ^= (1u << stg);

        if (rg_valid) {
          const uint4* qp = reinterpret_cast<const uint4*>(s_q_base + stg * Q_STG_B + wid * Q_RG_B);
          const uint8_t* sp = s_s_base + stg * S_STG_B + wid * S_RG_B;
          const uint4 sfa0 = ptx::unpack_scale_tile_smem<P6>(sp, lane, bo4);

          #pragma unroll
          for (int sub = 0; sub < 2; ++sub) {
            if (sub < cnt) {
              const int cur_k128 = k128 + sub;
              const bool odd = (cur_k128 & 1) != 0;
              const uint4 q0 = qp[sub * 64 + lane * 2 + 0];
              const uint4 q1 = qp[sub * 64 + lane * 2 + 1];
              const uint32_t s0_r0 = __shfl_sync(0xFFFFFFFFu, odd ? sfa0.z : sfa0.x, grp * 2 + 0);
              const uint32_t s0_r8 = __shfl_sync(0xFFFFFFFFu, odd ? sfa0.z : sfa0.x, grp * 2 + 1);
              const uint32_t s1_r0 = __shfl_sync(0xFFFFFFFFu, odd ? sfa0.w : sfa0.y, grp * 2 + 0);
              const uint32_t s1_r8 = __shfl_sync(0xFFFFFFFFu, odd ? sfa0.w : sfa0.y, grp * 2 + 1);
              const uint32_t* sx_base = s_x + cur_k128 * 64;

              w4a16_lop3_mma_k32_m1(d0, d1, d2, d3, q0.x, q0.y,
                  static_cast<uint8_t>(s0_r0),       static_cast<uint8_t>(s0_r8),
                  static_cast<uint8_t>(s0_r0 >> 8),  static_cast<uint8_t>(s0_r8 >> 8),
                  sx_base + 0, lane, grp, t4);
              w4a16_lop3_mma_k32_m1(d0, d1, d2, d3, q0.z, q0.w,
                  static_cast<uint8_t>(s0_r0 >> 16), static_cast<uint8_t>(s0_r8 >> 16),
                  static_cast<uint8_t>(s0_r0 >> 24), static_cast<uint8_t>(s0_r8 >> 24),
                  sx_base + 16, lane, grp, t4);
              w4a16_lop3_mma_k32_m1(d0, d1, d2, d3, q1.x, q1.y,
                  static_cast<uint8_t>(s1_r0),       static_cast<uint8_t>(s1_r8),
                  static_cast<uint8_t>(s1_r0 >> 8),  static_cast<uint8_t>(s1_r8 >> 8),
                  sx_base + 32, lane, grp, t4);
              w4a16_lop3_mma_k32_m1(d0, d1, d2, d3, q1.z, q1.w,
                  static_cast<uint8_t>(s1_r0 >> 16), static_cast<uint8_t>(s1_r8 >> 16),
                  static_cast<uint8_t>(s1_r0 >> 24), static_cast<uint8_t>(s1_r8 >> 24),
                  sx_base + 48, lane, grp, t4);
            }
          }
          if (cnt == 4) {
            const uint4 sfa1 = ptx::unpack_scale_tile_smem<P6>(sp + S_TILE_B, lane, bo4);
            #pragma unroll
            for (int sub = 2; sub < 4; ++sub) {
              const int cur_k128 = k128 + sub;
              const bool odd = (cur_k128 & 1) != 0;
              const uint4 q0 = qp[sub * 64 + lane * 2 + 0];
              const uint4 q1 = qp[sub * 64 + lane * 2 + 1];
              const uint32_t s0_r0 = __shfl_sync(0xFFFFFFFFu, odd ? sfa1.z : sfa1.x, grp * 2 + 0);
              const uint32_t s0_r8 = __shfl_sync(0xFFFFFFFFu, odd ? sfa1.z : sfa1.x, grp * 2 + 1);
              const uint32_t s1_r0 = __shfl_sync(0xFFFFFFFFu, odd ? sfa1.w : sfa1.y, grp * 2 + 0);
              const uint32_t s1_r8 = __shfl_sync(0xFFFFFFFFu, odd ? sfa1.w : sfa1.y, grp * 2 + 1);
              const uint32_t* sx_base = s_x + cur_k128 * 64;

              w4a16_lop3_mma_k32_m1(d0, d1, d2, d3, q0.x, q0.y,
                  static_cast<uint8_t>(s0_r0),       static_cast<uint8_t>(s0_r8),
                  static_cast<uint8_t>(s0_r0 >> 8),  static_cast<uint8_t>(s0_r8 >> 8),
                  sx_base + 0, lane, grp, t4);
              w4a16_lop3_mma_k32_m1(d0, d1, d2, d3, q0.z, q0.w,
                  static_cast<uint8_t>(s0_r0 >> 16), static_cast<uint8_t>(s0_r8 >> 16),
                  static_cast<uint8_t>(s0_r0 >> 24), static_cast<uint8_t>(s0_r8 >> 24),
                  sx_base + 16, lane, grp, t4);
              w4a16_lop3_mma_k32_m1(d0, d1, d2, d3, q1.x, q1.y,
                  static_cast<uint8_t>(s1_r0),       static_cast<uint8_t>(s1_r8),
                  static_cast<uint8_t>(s1_r0 >> 8),  static_cast<uint8_t>(s1_r8 >> 8),
                  sx_base + 32, lane, grp, t4);
              w4a16_lop3_mma_k32_m1(d0, d1, d2, d3, q1.z, q1.w,
                  static_cast<uint8_t>(s1_r0 >> 16), static_cast<uint8_t>(s1_r8 >> 16),
                  static_cast<uint8_t>(s1_r0 >> 24), static_cast<uint8_t>(s1_r8 >> 24),
                  sx_base + 48, lane, grp, t4);
            }
          }
        }
        __syncwarp();
        if (lane == 0) ptx::mbarrier_arrive(&mbar_empty[stg]);
        if (++stg == STAGES) stg = 0;
        k128 += cnt;
      }

      if (tile_iter >= EPI_STAGES) {
        ptx::mbarrier_wait_parity(&mbar_epi_empty[es], (epi_empty_par >> es) & 1u);
        epi_empty_par ^= (1u << es);
      }
      float* epi = s_epi_base + es * kEpiStrideF32;
      if (t4 == 0) {
        epi[wid * 16 + grp]     = rg_valid ? d0 : 0.0f;
        epi[wid * 16 + grp + 8] = rg_valid ? d2 : 0.0f;
      }
      __syncwarp();
      if (lane == 0) ptx::mbarrier_arrive(&mbar_epi_full[es]);
      ++tile_iter;
      if (++es == EPI_STAGES) es = 0;
    }
  } else {
    int es = 0;
    uint32_t epi_full_par = 0u;
    for (int w = static_cast<int>(blockIdx.x); w < total_work; w += static_cast<int>(gridDim.x)) {
      const int n_tile = w / G;
      const int g      = w - n_tile * G;
      ptx::mbarrier_wait_parity(&mbar_epi_full[es], (epi_full_par >> es) & 1u);
      epi_full_par ^= (1u << es);

      const float4* src4 = reinterpret_cast<const float4*>(s_epi_base + es * kEpiStrideF32);
      float4* dst4 = reinterpret_cast<float4*>(partials + (static_cast<size_t>(n_tile) * G + g) * 64ull);
      if (lane < 16) dst4[lane] = src4[lane];

      __syncwarp();
      if (lane == 0) ptx::mbarrier_arrive(&mbar_epi_empty[es]);
      if (++es == EPI_STAGES) es = 0;
    }
  }
  if constexpr (USE_PDL) {
    __syncthreads();
    ptx::pdl_launch_dependents();
  }
}

// =============================================================================
// Mode 1A-BN32: 4-Warp Persistent Stream-K W4A16-HMMA (M = 1, BN = 32)
//   - Eliminates the QKVGate G=8 mod-8 parity bug (340 % 8 == 4 / 170 % 8 == 2)
//     by using BN=32 (2 consumer warps + 1 TMA producer + 1 epilogue = 128 thr)
//     with alternating g direction on odd n_tile32 (max/mean = 85/83.2 = +2.16%!).
//   - Writes disjoint 32-float halves into the EXACT same BN=64 partials layout ->
//     ZERO reducer changes, ZERO atomics, strict 0 ULP bit-exact!
//   - SMEM (MAX_K=6656, STAGES=3): 40,560 B (P6) / 41,328 B (P8) <= 48 KiB default.
// =============================================================================
static constexpr int32_t kEpiStride32F32 = 36;  // 32 + 4 pad (144 B, 16 B aligned!)

template <bool P6, int MAX_K = 6656, int STAGES = kStreamKStages>
static constexpr size_t streamk_w4a16_m1_bn32_smem_bytes() {
  static_assert(STAGES == 2 || STAGES == 3, "STAGES must be 2 or 3");
  constexpr int EPI_STAGES = 2;
  constexpr int S_TILE_B   = P6 ? 192 : 256;
  constexpr size_t q_b     = static_cast<size_t>(STAGES) * 2ull * 4096ull;
  constexpr size_t s_b     = static_cast<size_t>(STAGES) * 2ull * 2ull * S_TILE_B;
  constexpr size_t x_off   = (q_b + s_b + 127ull) & ~127ull;
  constexpr size_t x_b     = static_cast<size_t>(MAX_K) * 2ull;
  constexpr size_t epi_off = (x_off + x_b + 15ull) & ~15ull;
  constexpr size_t epi_b   = static_cast<size_t>(EPI_STAGES) * kEpiStride32F32 * sizeof(float);
  constexpr size_t mb_off  = (epi_off + epi_b + 7ull) & ~7ull;
  return mb_off + static_cast<size_t>(2 * STAGES + 2 * EPI_STAGES) * sizeof(uint64_t);
}

template <bool P6, bool L2_NORMAL, bool USE_PDL, int MAX_K = 6656, int STAGES = kStreamKStages, bool ALT_G = true>
__global__ __launch_bounds__(128, 2)
void k_streamk_w4a16_m1_bn32(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    int32_t n_row_tiles, int32_t n_k128, int32_t n_k256,
    uint8_t p6_bo,
    const __nv_bfloat16* __restrict__ x_bf16,
    int32_t K,
    SplitKPlan plan,
    float* __restrict__ partials) {
  static_assert(STAGES == 2 || STAGES == 3, "STAGES must be 2 or 3");
  constexpr int EPI_STAGES = 2;
  constexpr int S_TILE_B   = P6 ? 192 : 256;
  constexpr int Q_RG_B     = 4096;
  constexpr int Q_STG_B    = 2 * Q_RG_B;
  constexpr int S_RG_B     = 2 * S_TILE_B;
  constexpr int S_STG_B    = 2 * S_RG_B;

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;

  extern __shared__ __align__(16) uint8_t dyn_smem[];
  constexpr size_t q_b     = static_cast<size_t>(STAGES) * Q_STG_B;
  constexpr size_t s_b     = static_cast<size_t>(STAGES) * S_STG_B;
  constexpr size_t x_off   = (q_b + s_b + 127ull) & ~127ull;
  constexpr size_t x_b     = static_cast<size_t>(MAX_K) * 2ull;
  constexpr size_t epi_off = (x_off + x_b + 15ull) & ~15ull;
  constexpr size_t epi_b   = static_cast<size_t>(EPI_STAGES) * kEpiStride32F32 * sizeof(float);
  constexpr size_t mb_off  = (epi_off + epi_b + 7ull) & ~7ull;

  uint8_t*  s_q_base       = dyn_smem;
  uint8_t*  s_s_base       = dyn_smem + q_b;
  uint32_t* s_x            = reinterpret_cast<uint32_t*>(dyn_smem + x_off);
  float*    s_epi_base     = reinterpret_cast<float*>(dyn_smem + epi_off);
  uint64_t* mbar_full      = reinterpret_cast<uint64_t*>(dyn_smem + mb_off);
  uint64_t* mbar_empty     = mbar_full + STAGES;
  uint64_t* mbar_epi_full  = mbar_empty + STAGES;
  uint64_t* mbar_epi_empty = mbar_epi_full + EPI_STAGES;

  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      ptx::mbarrier_init(&mbar_full[s], 1u);
      ptx::mbarrier_init(&mbar_empty[s], 2u);
    }
    #pragma unroll
    for (int e = 0; e < EPI_STAGES; ++e) {
      ptx::mbarrier_init(&mbar_epi_full[e], 2u);
      ptx::mbarrier_init(&mbar_epi_empty[e], 1u);
    }
    ptx::fence_proxy_async_shared_cta();
  }
  __syncthreads();

  if constexpr (USE_PDL) ptx::pdl_wait();

  const int n_u4 = K >> 3;
  const uint4* x_u4 = reinterpret_cast<const uint4*>(x_bf16);
  uint4* sx_u4 = reinterpret_cast<uint4*>(s_x);
  for (int i = tid; i < n_u4; i += 128) {
    sx_u4[i] = __ldg(x_u4 + i);
  }
  __syncthreads();

  const int n_n_tiles32 = (n_row_tiles + 1) >> 1;
  const int G           = plan.num_groups;
  const int total_work  = n_n_tiles32 * G;

  if (wid == 2) {
    if (lane == 0) {
      int stg = 0;
      int issued = 0;
      uint32_t empty_par = 0u;
      for (int w = static_cast<int>(blockIdx.x); w < total_work; w += static_cast<int>(gridDim.x)) {
        const int n_tile32 = w / G;
        const int g_raw    = w - n_tile32 * G;
        const int g        = (ALT_G && (n_tile32 & 1)) ? (G - 1 - g_raw) : g_raw;
        int32_t k_beg = 0, k_end = 0;
        plan.group_k128_range(g, k_beg, k_end);
        const int rg0 = n_tile32 << 1;

        for (int k128 = k_beg; k128 < k_end; ) {
          const int cnt  = m1_k128_step_cnt(k128, k_end);
          const int k256 = k128 >> 1;
          const int ns   = (cnt == 4) ? 2 : 1;
          if (issued >= STAGES) {
            ptx::mbarrier_wait_parity(&mbar_empty[stg], (empty_par >> stg) & 1u);
            empty_par ^= (1u << stg);
          }
          const int n_valid = min(2, n_row_tiles - rg0);
          const uint32_t qb = static_cast<uint32_t>(cnt) * 1024u;
          const uint32_t sb = static_cast<uint32_t>(ns) * static_cast<uint32_t>(S_TILE_B);
          ptx::mbarrier_expect_tx(&mbar_full[stg], static_cast<uint32_t>(n_valid) * (qb + sb));

          uint8_t* q_dst = s_q_base + stg * Q_STG_B;
          uint8_t* s_dst = s_s_base + stg * S_STG_B;
          #pragma unroll
          for (int r = 0; r < 2; ++r) {
            const int rg = rg0 + r;
            if (rg < n_row_tiles) {
              const size_t q_off = (static_cast<size_t>(rg) * n_k128 + k128) * 1024ull;
              const size_t s_off = (static_cast<size_t>(rg) * n_k256 + k256) * S_TILE_B;
              ptx::tma1d_weight_load<L2_NORMAL>(q_dst + r * Q_RG_B, q_tiles + q_off, qb, &mbar_full[stg]);
              ptx::tma1d_weight_load<L2_NORMAL>(s_dst + r * S_RG_B, s_tiles + s_off, sb, &mbar_full[stg]);
            }
          }
          ++issued;
          if (++stg == STAGES) stg = 0;
          k128 += cnt;
        }
      }
    }
  } else if (wid < 2) {
    int stg = 0;
    uint32_t full_par = 0u;
    int es = 0;
    int tile_iter = 0;
    uint32_t epi_empty_par = 0u;

    for (int w = static_cast<int>(blockIdx.x); w < total_work; w += static_cast<int>(gridDim.x)) {
      const int n_tile32 = w / G;
      const int g_raw    = w - n_tile32 * G;
      const int g        = (ALT_G && (n_tile32 & 1)) ? (G - 1 - g_raw) : g_raw;
      int32_t k_beg = 0, k_end = 0;
      plan.group_k128_range(g, k_beg, k_end);
      const int my_rg = (n_tile32 << 1) + wid;
      const bool rg_valid = (my_rg < n_row_tiles);

      float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
      for (int k128 = k_beg; k128 < k_end; ) {
        const int cnt = m1_k128_step_cnt(k128, k_end);
        ptx::mbarrier_wait_parity(&mbar_full[stg], (full_par >> stg) & 1u);
        full_par ^= (1u << stg);

        if (rg_valid) {
          const uint4* qp = reinterpret_cast<const uint4*>(s_q_base + stg * Q_STG_B + wid * Q_RG_B);
          const uint8_t* sp = s_s_base + stg * S_STG_B + wid * S_RG_B;
          const uint4 sfa0 = ptx::unpack_scale_tile_smem<P6>(sp, lane, bo4);

          #pragma unroll
          for (int sub = 0; sub < 2; ++sub) {
            if (sub < cnt) {
              const int cur_k128 = k128 + sub;
              const bool odd = (cur_k128 & 1) != 0;
              const uint4 q0 = qp[sub * 64 + lane * 2 + 0];
              const uint4 q1 = qp[sub * 64 + lane * 2 + 1];
              const uint32_t s0_r0 = __shfl_sync(0xFFFFFFFFu, odd ? sfa0.z : sfa0.x, grp * 2 + 0);
              const uint32_t s0_r8 = __shfl_sync(0xFFFFFFFFu, odd ? sfa0.z : sfa0.x, grp * 2 + 1);
              const uint32_t s1_r0 = __shfl_sync(0xFFFFFFFFu, odd ? sfa0.w : sfa0.y, grp * 2 + 0);
              const uint32_t s1_r8 = __shfl_sync(0xFFFFFFFFu, odd ? sfa0.w : sfa0.y, grp * 2 + 1);
              const uint32_t* sx_base = s_x + cur_k128 * 64;

              w4a16_lop3_mma_k32_m1(d0, d1, d2, d3, q0.x, q0.y,
                  static_cast<uint8_t>(s0_r0),       static_cast<uint8_t>(s0_r8),
                  static_cast<uint8_t>(s0_r0 >> 8),  static_cast<uint8_t>(s0_r8 >> 8),
                  sx_base + 0, lane, grp, t4);
              w4a16_lop3_mma_k32_m1(d0, d1, d2, d3, q0.z, q0.w,
                  static_cast<uint8_t>(s0_r0 >> 16), static_cast<uint8_t>(s0_r8 >> 16),
                  static_cast<uint8_t>(s0_r0 >> 24), static_cast<uint8_t>(s0_r8 >> 24),
                  sx_base + 16, lane, grp, t4);
              w4a16_lop3_mma_k32_m1(d0, d1, d2, d3, q1.x, q1.y,
                  static_cast<uint8_t>(s1_r0),       static_cast<uint8_t>(s1_r8),
                  static_cast<uint8_t>(s1_r0 >> 8),  static_cast<uint8_t>(s1_r8 >> 8),
                  sx_base + 32, lane, grp, t4);
              w4a16_lop3_mma_k32_m1(d0, d1, d2, d3, q1.z, q1.w,
                  static_cast<uint8_t>(s1_r0 >> 16), static_cast<uint8_t>(s1_r8 >> 16),
                  static_cast<uint8_t>(s1_r0 >> 24), static_cast<uint8_t>(s1_r8 >> 24),
                  sx_base + 48, lane, grp, t4);
            }
          }
          if (cnt == 4) {
            const uint4 sfa1 = ptx::unpack_scale_tile_smem<P6>(sp + S_TILE_B, lane, bo4);
            #pragma unroll
            for (int sub = 2; sub < 4; ++sub) {
              const int cur_k128 = k128 + sub;
              const bool odd = (cur_k128 & 1) != 0;
              const uint4 q0 = qp[sub * 64 + lane * 2 + 0];
              const uint4 q1 = qp[sub * 64 + lane * 2 + 1];
              const uint32_t s0_r0 = __shfl_sync(0xFFFFFFFFu, odd ? sfa1.z : sfa1.x, grp * 2 + 0);
              const uint32_t s0_r8 = __shfl_sync(0xFFFFFFFFu, odd ? sfa1.z : sfa1.x, grp * 2 + 1);
              const uint32_t s1_r0 = __shfl_sync(0xFFFFFFFFu, odd ? sfa1.w : sfa1.y, grp * 2 + 0);
              const uint32_t s1_r8 = __shfl_sync(0xFFFFFFFFu, odd ? sfa1.w : sfa1.y, grp * 2 + 1);
              const uint32_t* sx_base = s_x + cur_k128 * 64;

              w4a16_lop3_mma_k32_m1(d0, d1, d2, d3, q0.x, q0.y,
                  static_cast<uint8_t>(s0_r0),       static_cast<uint8_t>(s0_r8),
                  static_cast<uint8_t>(s0_r0 >> 8),  static_cast<uint8_t>(s0_r8 >> 8),
                  sx_base + 0, lane, grp, t4);
              w4a16_lop3_mma_k32_m1(d0, d1, d2, d3, q0.z, q0.w,
                  static_cast<uint8_t>(s0_r0 >> 16), static_cast<uint8_t>(s0_r8 >> 16),
                  static_cast<uint8_t>(s0_r0 >> 24), static_cast<uint8_t>(s0_r8 >> 24),
                  sx_base + 16, lane, grp, t4);
              w4a16_lop3_mma_k32_m1(d0, d1, d2, d3, q1.x, q1.y,
                  static_cast<uint8_t>(s1_r0),       static_cast<uint8_t>(s1_r8),
                  static_cast<uint8_t>(s1_r0 >> 8),  static_cast<uint8_t>(s1_r8 >> 8),
                  sx_base + 32, lane, grp, t4);
              w4a16_lop3_mma_k32_m1(d0, d1, d2, d3, q1.z, q1.w,
                  static_cast<uint8_t>(s1_r0 >> 16), static_cast<uint8_t>(s1_r8 >> 16),
                  static_cast<uint8_t>(s1_r0 >> 24), static_cast<uint8_t>(s1_r8 >> 24),
                  sx_base + 48, lane, grp, t4);
            }
          }
        }
        __syncwarp();
        if (lane == 0) ptx::mbarrier_arrive(&mbar_empty[stg]);
        if (++stg == STAGES) stg = 0;
        k128 += cnt;
      }

      if (tile_iter >= EPI_STAGES) {
        ptx::mbarrier_wait_parity(&mbar_epi_empty[es], (epi_empty_par >> es) & 1u);
        epi_empty_par ^= (1u << es);
      }
      float* epi = s_epi_base + es * kEpiStride32F32;
      if (t4 == 0) {
        epi[wid * 16 + grp]     = rg_valid ? d0 : 0.0f;
        epi[wid * 16 + grp + 8] = rg_valid ? d2 : 0.0f;
      }
      __syncwarp();
      if (lane == 0) ptx::mbarrier_arrive(&mbar_epi_full[es]);
      ++tile_iter;
      if (++es == EPI_STAGES) es = 0;
    }
  } else {
    int es = 0;
    uint32_t epi_full_par = 0u;
    for (int w = static_cast<int>(blockIdx.x); w < total_work; w += static_cast<int>(gridDim.x)) {
      const int n_tile32 = w / G;
      const int g_raw    = w - n_tile32 * G;
      const int g        = (ALT_G && (n_tile32 & 1)) ? (G - 1 - g_raw) : g_raw;
      const int n_tile64 = n_tile32 >> 1;
      const int half     = n_tile32 & 1;
      ptx::mbarrier_wait_parity(&mbar_epi_full[es], (epi_full_par >> es) & 1u);
      epi_full_par ^= (1u << es);

      const float4* src4 = reinterpret_cast<const float4*>(s_epi_base + es * kEpiStride32F32);
      float4* dst4 = reinterpret_cast<float4*>(
          partials + (static_cast<size_t>(n_tile64) * G + g) * 64ull + static_cast<size_t>(half) * 32ull);
      if (lane < 8) dst4[lane] = src4[lane];

      __syncwarp();
      if (lane == 0) ptx::mbarrier_arrive(&mbar_epi_empty[es]);
      if (++es == EPI_STAGES) es = 0;
    }
  }
  if constexpr (USE_PDL) {
    __syncthreads();
    ptx::pdl_launch_dependents();
  }
}

// =============================================================================
// Mode 1C: Fused Persistent W4A16 GateUp+SwiGLU M=1 GEMV (Zero [M, 2*I] HBM!)
//   - 4 warps (128 threads), 16.5 KiB SMEM -> 4 CTAs/SM co-resident on ALL GPUs!
//   - Uses 256-bit v8.b32 L2::evict_first loads on sm_120a/sm_121a (RTX 5090 / DGX Spark GB10)
//   - Strict 0.000000 KL: exact lop3.b32 + mul.rn.bf16x2 + mma.m16n8k16.bf16 +
//     deterministic 4-warp pairwise FP32 reduction + FP32 SiLU(gate)*up -> BF16.
// =============================================================================
template <bool P6, bool L2_NORMAL, bool USE_PDL>
__global__ __launch_bounds__(128, 4)
void k_streamk_w4a16_gate_up_swiglu_m1(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    int32_t inter_N, int32_t n_k128, int32_t n_k256,
    glimmer_tc::SegmentScale2Desc seg_desc,
    uint8_t p6_bo,
    const __nv_bfloat16* __restrict__ x_bf16,
    int32_t K,
    __nv_bfloat16* __restrict__ h_bf16_out) {
  constexpr int S_TILE_B = P6 ? 192 : 256;
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const int n_inter_tiles = (inter_N + 15) >> 4;
  const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;

  __shared__ alignas(16) uint32_t s_x[4096];       // 16 KiB (K <= 8192 BF16)
  __shared__ alignas(16) float    s_red_g[4][16];  // 256 B
  __shared__ alignas(16) float    s_red_u[4][16];  // 256 B

  if constexpr (USE_PDL) ptx::pdl_wait();
  if (K <= 0 || K > 8192 || n_k128 <= 0 || n_k128 > 64) {
    if constexpr (USE_PDL) ptx::pdl_launch_dependents();
    return;
  }

  const int n_u4 = K >> 3;
  const int n_u4_pad = n_k128 << 4;
  const uint4* x_u4 = reinterpret_cast<const uint4*>(x_bf16);
  uint4* sx_u4 = reinterpret_cast<uint4*>(s_x);
  for (int i = tid; i < n_u4; i += 128) {
    sx_u4[i] = __ldg(x_u4 + i);
  }
  for (int i = n_u4 + tid; i < n_u4_pad; i += 128) {
    sx_u4[i] = make_uint4(0u, 0u, 0u, 0u);
  }
  __syncthreads();

  // W10-P1-9: Canonical contiguous SplitKPlan(G=4, Q=1) partitioning across warps 0..3
  // (e.g. K=6656 -> n_k128=52 -> warps get [0..13), [13..26), [26..39), [39..52), matching
  // k_streamk_w4a16_m1 + k_streamk_reduce_pairwise<4, 1> bit-for-bit!)
  const int k_base  = n_k128 >> 2;
  const int k_extra = n_k128 & 3;
  const int k_beg   = wid * k_base + (wid < k_extra ? wid : k_extra);
  const int k_end   = k_beg + k_base + (wid < k_extra ? 1 : 0);

  for (int rg = static_cast<int>(blockIdx.x); rg < n_inter_tiles; rg += static_cast<int>(gridDim.x)) {
    const int rg_u = rg + n_inter_tiles;
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

    int   cached_k256 = -1;
    uint4 sfa_g = make_uint4(0u, 0u, 0u, 0u);
    uint4 sfa_u = make_uint4(0u, 0u, 0u, 0u);

    for (int k128 = k_beg; k128 < k_end; ++k128) {
      const int k256 = k128 >> 1;
      if (k256 != cached_k256) {
        const size_t sg_off = (static_cast<size_t>(rg)   * n_k256 + k256) * S_TILE_B;
        const size_t su_off = (static_cast<size_t>(rg_u) * n_k256 + k256) * S_TILE_B;
        sfa_g = ptx::unpack_scale_tile_gmem<P6, L2_NORMAL>(s_tiles + sg_off, lane, bo4);
        sfa_u = ptx::unpack_scale_tile_gmem<P6, L2_NORMAL>(s_tiles + su_off, lane, bo4);
        cached_k256 = k256;
      }

      const size_t qg_off = ((static_cast<size_t>(rg)   * n_k128 + k128) << 10) + (lane << 5);
      const size_t qu_off = ((static_cast<size_t>(rg_u) * n_k128 + k128) << 10) + (lane << 5);
      uint4 qg0, qg1, qu0, qu1;
      ptx::ld_weight_256b<L2_NORMAL>(q_tiles + qg_off, qg0, qg1);
      ptx::ld_weight_256b<L2_NORMAL>(q_tiles + qu_off, qu0, qu1);
      const uint32_t* sx_base = s_x + k128 * 64;
      const uint32_t g_sc0 = (k128 & 1) ? sfa_g.z : sfa_g.x;
      const uint32_t g_sc1 = (k128 & 1) ? sfa_g.w : sfa_g.y;
      const uint32_t u_sc0 = (k128 & 1) ? sfa_u.z : sfa_u.x;
      const uint32_t u_sc1 = (k128 & 1) ? sfa_u.w : sfa_u.y;

      {
        const uint32_t s0_r0 = __shfl_sync(0xFFFFFFFFu, g_sc0, grp * 2 + 0);
        const uint32_t s0_r8 = __shfl_sync(0xFFFFFFFFu, g_sc0, grp * 2 + 1);
        const uint32_t s1_r0 = __shfl_sync(0xFFFFFFFFu, g_sc1, grp * 2 + 0);
        const uint32_t s1_r8 = __shfl_sync(0xFFFFFFFFu, g_sc1, grp * 2 + 1);
        w4a16_lop3_mma_k32_m1(g0, g1, g2, g3, qg0.x, qg0.y,
            static_cast<uint8_t>(s0_r0),       static_cast<uint8_t>(s0_r8),
            static_cast<uint8_t>(s0_r0 >> 8),  static_cast<uint8_t>(s0_r8 >> 8),
            sx_base + 0, lane, grp, t4);
        w4a16_lop3_mma_k32_m1(g0, g1, g2, g3, qg0.z, qg0.w,
            static_cast<uint8_t>(s0_r0 >> 16), static_cast<uint8_t>(s0_r8 >> 16),
            static_cast<uint8_t>(s0_r0 >> 24), static_cast<uint8_t>(s0_r8 >> 24),
            sx_base + 16, lane, grp, t4);
        w4a16_lop3_mma_k32_m1(g0, g1, g2, g3, qg1.x, qg1.y,
            static_cast<uint8_t>(s1_r0),       static_cast<uint8_t>(s1_r8),
            static_cast<uint8_t>(s1_r0 >> 8),  static_cast<uint8_t>(s1_r8 >> 8),
            sx_base + 32, lane, grp, t4);
        w4a16_lop3_mma_k32_m1(g0, g1, g2, g3, qg1.z, qg1.w,
            static_cast<uint8_t>(s1_r0 >> 16), static_cast<uint8_t>(s1_r8 >> 16),
            static_cast<uint8_t>(s1_r0 >> 24), static_cast<uint8_t>(s1_r8 >> 24),
            sx_base + 48, lane, grp, t4);
      }
      {
        const uint32_t s0_r0 = __shfl_sync(0xFFFFFFFFu, u_sc0, grp * 2 + 0);
        const uint32_t s0_r8 = __shfl_sync(0xFFFFFFFFu, u_sc0, grp * 2 + 1);
        const uint32_t s1_r0 = __shfl_sync(0xFFFFFFFFu, u_sc1, grp * 2 + 0);
        const uint32_t s1_r8 = __shfl_sync(0xFFFFFFFFu, u_sc1, grp * 2 + 1);
        w4a16_lop3_mma_k32_m1(u0, u1, u2, u3, qu0.x, qu0.y,
            static_cast<uint8_t>(s0_r0),       static_cast<uint8_t>(s0_r8),
            static_cast<uint8_t>(s0_r0 >> 8),  static_cast<uint8_t>(s0_r8 >> 8),
            sx_base + 0, lane, grp, t4);
        w4a16_lop3_mma_k32_m1(u0, u1, u2, u3, qu0.z, qu0.w,
            static_cast<uint8_t>(s0_r0 >> 16), static_cast<uint8_t>(s0_r8 >> 16),
            static_cast<uint8_t>(s0_r0 >> 24), static_cast<uint8_t>(s0_r8 >> 24),
            sx_base + 16, lane, grp, t4);
        w4a16_lop3_mma_k32_m1(u0, u1, u2, u3, qu1.x, qu1.y,
            static_cast<uint8_t>(s1_r0),       static_cast<uint8_t>(s1_r8),
            static_cast<uint8_t>(s1_r0 >> 8),  static_cast<uint8_t>(s1_r8 >> 8),
            sx_base + 32, lane, grp, t4);
        w4a16_lop3_mma_k32_m1(u0, u1, u2, u3, qu1.z, qu1.w,
            static_cast<uint8_t>(s1_r0 >> 16), static_cast<uint8_t>(s1_r8 >> 16),
            static_cast<uint8_t>(s1_r0 >> 24), static_cast<uint8_t>(s1_r8 >> 24),
            sx_base + 48, lane, grp, t4);
      }
    }

    if (t4 == 0) {
      s_red_g[wid][grp]     = g0;
      s_red_g[wid][grp + 8] = g2;
      s_red_u[wid][grp]     = u0;
      s_red_u[wid][grp + 8] = u2;
    }
    __syncthreads();

    if (wid == 0 && lane < 16) {
      const int r = (rg << 4) + lane;
      if (r < inter_N) {
        const float gs = __fadd_rn(__fadd_rn(s_red_g[0][lane], s_red_g[1][lane]),
                                   __fadd_rn(s_red_g[2][lane], s_red_g[3][lane]));
        const float us = __fadd_rn(__fadd_rn(s_red_u[0][lane], s_red_u[1][lane]),
                                   __fadd_rn(s_red_u[2][lane], s_red_u[3][lane]));
        const float g_val = __fmul_rn(gs, __fmul_rn(seg_desc.get(r), kW4A16Power2Restore));
        const float u_val = __fmul_rn(us, __fmul_rn(seg_desc.get(inter_N + r), kW4A16Power2Restore));
        h_bf16_out[r] = __float2bfloat16_rn(glimmer_tc::detail::silu_mul_f32(g_val, u_val));
      }
    }
    __syncthreads();
  }
  if constexpr (USE_PDL) {
    ptx::pdl_launch_dependents();
  }
}

// =============================================================================
// Mode 1B: 6-Warp Persistent Stream-K W4A16-HMMA (M = 1..64, Streamed BF16 x)
//   - Exact dynamic SMEM bytes (ALL <= 95,232 B << 101,376 B!):
//       NT=2 (M<=16), BK_K128=2, EPI=2: 61,056 B (59.6 KiB)
//       NT=4 (M<=32), BK_K128=2, EPI=2: 94,464 B (92.3 KiB)
//       NT=8 (M<=64), BK_K128=1, EPI=1: 82,944 B (81.0 KiB)
// =============================================================================
template <int NT, int BK_K128, bool P6>
static constexpr size_t streamk_w4a16_mb_smem_bytes() {
  constexpr int M_TILE     = NT * 8;
  constexpr int STAGES     = kStreamKStages;
  constexpr int EPI_STAGES = (NT <= 4) ? 2 : 1;
  constexpr int S_TILE_B   = P6 ? 192 : 256;
  constexpr size_t q_b     = static_cast<size_t>(STAGES) * 4ull * static_cast<size_t>(BK_K128) * 1024ull;
  constexpr size_t s_b     = static_cast<size_t>(STAGES) * 4ull * static_cast<size_t>(S_TILE_B);
  constexpr size_t x_off   = (q_b + s_b + 127ull) & ~127ull;
  constexpr size_t x_b     = static_cast<size_t>(STAGES) * static_cast<size_t>(BK_K128) * static_cast<size_t>(M_TILE) * 256ull;
  constexpr size_t epi_off = (x_off + x_b + 15ull) & ~15ull;
  constexpr size_t epi_b   = static_cast<size_t>(EPI_STAGES) * static_cast<size_t>(M_TILE) * static_cast<size_t>(kEpiStrideF32) * sizeof(float);
  constexpr size_t mb_off  = (epi_off + epi_b + 7ull) & ~7ull;
  return mb_off + static_cast<size_t>(3 * STAGES + 2 * EPI_STAGES) * sizeof(uint64_t);
}

template <int NT, int BK_K128, bool P6, bool L2_NORMAL, bool USE_PDL>
__global__ __launch_bounds__(kStreamKThreads, 1)
void k_streamk_w4a16_mb(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    int32_t n_row_tiles, int32_t n_k128, int32_t n_k256,
    uint8_t p6_bo,
    const __nv_bfloat16* __restrict__ x_bf16,
    int32_t M, int32_t K,
    SplitKPlan plan,
    float* __restrict__ partials) {
  static_assert(BK_K128 == 1 || BK_K128 == 2, "BK_K128 must be 1 or 2");
  constexpr int M_TILE     = NT * 8;
  constexpr int STAGES     = kStreamKStages;
  constexpr int EPI_STAGES = (NT <= 4) ? 2 : 1;
  constexpr int S_TILE_B   = P6 ? 192 : 256;
  constexpr int Q_RG_B     = BK_K128 * 1024;
  constexpr int Q_STG_B    = 4 * Q_RG_B;
  constexpr int S_STG_B    = 4 * S_TILE_B;
  constexpr int X_SUB_U4   = M_TILE * 16;          // 16 uint4s (= 128 BF16) per tok
  constexpr int X_STG_U4   = BK_K128 * X_SUB_U4;

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const int rem  = min(M_TILE, M);
  const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;

  extern __shared__ __align__(16) uint8_t dyn_smem[];
  constexpr size_t q_b     = static_cast<size_t>(STAGES) * Q_STG_B;
  constexpr size_t s_b     = static_cast<size_t>(STAGES) * S_STG_B;
  constexpr size_t x_off   = (q_b + s_b + 127ull) & ~127ull;
  constexpr size_t x_b     = static_cast<size_t>(STAGES) * static_cast<size_t>(X_STG_U4) * sizeof(uint4);
  constexpr size_t epi_off = (x_off + x_b + 15ull) & ~15ull;
  constexpr size_t epi_b   = static_cast<size_t>(EPI_STAGES) * static_cast<size_t>(M_TILE) * kEpiStrideF32 * sizeof(float);
  constexpr size_t mb_off  = (epi_off + epi_b + 7ull) & ~7ull;

  uint8_t*  s_q_base       = dyn_smem;
  uint8_t*  s_s_base       = dyn_smem + q_b;
  uint4*    s_x_base       = reinterpret_cast<uint4*>(dyn_smem + x_off);
  float*    s_epi_base     = reinterpret_cast<float*>(dyn_smem + epi_off);
  uint64_t* mbar_full      = reinterpret_cast<uint64_t*>(dyn_smem + mb_off);
  uint64_t* mbar_x_full    = mbar_full + STAGES;
  uint64_t* mbar_empty     = mbar_x_full + STAGES;
  uint64_t* mbar_epi_full  = mbar_empty + STAGES;
  uint64_t* mbar_epi_empty = mbar_epi_full + EPI_STAGES;

  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      // Dedicated mbarrier per async hardware engine (TMA bulk vs LDGSTS cp.async)
      ptx::mbarrier_init(&mbar_full[s], 1u);
      ptx::mbarrier_init(&mbar_x_full[s], 32u);
      ptx::mbarrier_init(&mbar_empty[s], 4u);
    }
    #pragma unroll
    for (int e = 0; e < EPI_STAGES; ++e) {
      ptx::mbarrier_init(&mbar_epi_full[e], 4u);
      ptx::mbarrier_init(&mbar_epi_empty[e], 1u);
    }
    ptx::fence_proxy_async_shared_cta();
  }
  __syncthreads();

  if constexpr (USE_PDL) ptx::pdl_wait();

  const int n_n_tiles  = (n_row_tiles + 3) >> 2;
  const int G          = plan.num_groups;
  const int total_work = n_n_tiles * G;

  if (wid == 4) {
    // Dedicated Producer Warp: lane 0 issues TMA weights; all 32 lanes fire non-blocking cp.async.ca!
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x_bf16);
    const int stride_u4 = K >> 3;
    int stg = 0;
    int issued = 0;
    uint32_t empty_par = 0u;

    for (int w = static_cast<int>(blockIdx.x); w < total_work; w += static_cast<int>(gridDim.x)) {
      const int n_tile = w / G;
      const int g      = w - n_tile * G;
      int32_t k_beg = 0, k_end = 0;
      plan.group_k128_range(g, k_beg, k_end);
      const int rg0 = n_tile << 2;

      for (int k128 = k_beg; k128 < k_end; ) {
        const int cnt  = (BK_K128 == 2 && ((k128 & 1) == 0) && (k128 + 1 < k_end)) ? 2 : 1;
        const int k256 = k128 >> 1;

        if (issued >= STAGES) {
          ptx::mbarrier_wait_parity(&mbar_empty[stg], (empty_par >> stg) & 1u);
          empty_par ^= (1u << stg);
        }

        if (lane == 0) {
          const int n_valid = min(4, n_row_tiles - rg0);
          const uint32_t qb = static_cast<uint32_t>(cnt) * 1024u;
          const uint32_t sb = static_cast<uint32_t>(S_TILE_B);
          ptx::mbarrier_expect_tx(&mbar_full[stg], static_cast<uint32_t>(n_valid) * (qb + sb));
          uint8_t* q_dst = s_q_base + stg * Q_STG_B;
          uint8_t* s_dst = s_s_base + stg * S_STG_B;
          #pragma unroll
          for (int r = 0; r < 4; ++r) {
            const int rg = rg0 + r;
            if (rg < n_row_tiles) {
              const size_t q_off = (static_cast<size_t>(rg) * n_k128 + k128) * 1024ull;
              const size_t s_off = (static_cast<size_t>(rg) * n_k256 + k256) * S_TILE_B;
              ptx::tma1d_weight_load<L2_NORMAL>(q_dst + r * Q_RG_B, q_tiles + q_off, qb, &mbar_full[stg]);
              ptx::tma1d_weight_load<L2_NORMAL>(s_dst + r * S_TILE_B, s_tiles + s_off, sb, &mbar_full[stg]);
            }
          }
        }

        // Non-blocking cp.async.ca directly from L2-pinned BF16 activations into XOR-swizzled SMEM!
        uint4* sx_stg = s_x_base + stg * X_STG_U4;
        for (int sub = 0; sub < cnt; ++sub) {
          const int k_u4_base = (k128 + sub) * 16;
          uint4* sx_sub = sx_stg + sub * X_SUB_U4;
          #pragma unroll
          for (int idx = lane; idx < X_SUB_U4; idx += 32) {
            const int tok = idx >> 4;
            const int c   = idx & 15;
            const int valid = (tok < rem);
            const uint4* src_p = x_u4 + (valid ? (static_cast<size_t>(tok) * stride_u4 + k_u4_base + c) : 0ull);
            ptx::cp_async_ca_16_z(&sx_sub[tok * 16 + (c ^ (tok & 7))], src_p, valid ? 16 : 0);
          }
        }
        ptx::cp_async_mbarrier_arrive(&mbar_x_full[stg]);

        ++issued;
        if (++stg == STAGES) stg = 0;
        k128 += cnt;
      }
    }
  } else if (wid < 4) {
    // 4 N-Partitioned HMMA Consumer Warps
    int stg = 0;
    uint32_t full_par = 0u;
    int es = 0;
    int tile_iter = 0;
    uint32_t epi_empty_par = 0u;

    for (int w = static_cast<int>(blockIdx.x); w < total_work; w += static_cast<int>(gridDim.x)) {
      const int n_tile = w / G;
      const int g      = w - n_tile * G;
      int32_t k_beg = 0, k_end = 0;
      plan.group_k128_range(g, k_beg, k_end);
      const int my_rg = (n_tile << 2) + wid;
      const bool rg_valid = (my_rg < n_row_tiles);

      float acc[NT][4];
      #pragma unroll
      for (int t = 0; t < NT; ++t) {
        acc[t][0] = 0.0f; acc[t][1] = 0.0f; acc[t][2] = 0.0f; acc[t][3] = 0.0f;
      }

      for (int k128 = k_beg; k128 < k_end; ) {
        const int cnt = (BK_K128 == 2 && ((k128 & 1) == 0) && (k128 + 1 < k_end)) ? 2 : 1;
        const uint32_t par = (full_par >> stg) & 1u;
        ptx::mbarrier_wait_parity(&mbar_full[stg], par);
        ptx::mbarrier_wait_parity(&mbar_x_full[stg], par);
        full_par ^= (1u << stg);

        if (rg_valid) {
          const uint4* qp = reinterpret_cast<const uint4*>(s_q_base + stg * Q_STG_B + wid * Q_RG_B);
          const uint4 sfa = ptx::unpack_scale_tile_smem<P6>(
              s_s_base + stg * S_STG_B + wid * S_TILE_B, lane, bo4);
          const uint4* sx_stg = s_x_base + stg * X_STG_U4;

          #pragma unroll
          for (int sub = 0; sub < BK_K128; ++sub) {
            if (sub < cnt) {
              const int cur_k128 = k128 + sub;
              const bool odd = (cur_k128 & 1) != 0;
              const uint4 q0 = qp[sub * 64 + lane * 2 + 0];
              const uint4 q1 = qp[sub * 64 + lane * 2 + 1];
              const uint32_t s0_r0 = __shfl_sync(0xFFFFFFFFu, odd ? sfa.z : sfa.x, grp * 2 + 0);
              const uint32_t s0_r8 = __shfl_sync(0xFFFFFFFFu, odd ? sfa.z : sfa.x, grp * 2 + 1);
              const uint32_t s1_r0 = __shfl_sync(0xFFFFFFFFu, odd ? sfa.w : sfa.y, grp * 2 + 0);
              const uint32_t s1_r8 = __shfl_sync(0xFFFFFFFFu, odd ? sfa.w : sfa.y, grp * 2 + 1);
              const uint4* sx_sub = sx_stg + sub * X_SUB_U4;

              w4a16_lop3_mma_k32_sw<NT>(acc, q0.x, q0.y,
                  static_cast<uint8_t>(s0_r0),       static_cast<uint8_t>(s0_r8),
                  static_cast<uint8_t>(s0_r0 >> 8),  static_cast<uint8_t>(s0_r8 >> 8),
                  sx_sub, 0, lane, grp, t4);
              w4a16_lop3_mma_k32_sw<NT>(acc, q0.z, q0.w,
                  static_cast<uint8_t>(s0_r0 >> 16), static_cast<uint8_t>(s0_r8 >> 16),
                  static_cast<uint8_t>(s0_r0 >> 24), static_cast<uint8_t>(s0_r8 >> 24),
                  sx_sub, 1, lane, grp, t4);
              w4a16_lop3_mma_k32_sw<NT>(acc, q1.x, q1.y,
                  static_cast<uint8_t>(s1_r0),       static_cast<uint8_t>(s1_r8),
                  static_cast<uint8_t>(s1_r0 >> 8),  static_cast<uint8_t>(s1_r8 >> 8),
                  sx_sub, 2, lane, grp, t4);
              w4a16_lop3_mma_k32_sw<NT>(acc, q1.z, q1.w,
                  static_cast<uint8_t>(s1_r0 >> 16), static_cast<uint8_t>(s1_r8 >> 16),
                  static_cast<uint8_t>(s1_r0 >> 24), static_cast<uint8_t>(s1_r8 >> 24),
                  sx_sub, 3, lane, grp, t4);
            }
          }
        }
        __syncwarp();
        if (lane == 0) ptx::mbarrier_arrive(&mbar_empty[stg]);
        if (++stg == STAGES) stg = 0;
        k128 += cnt;
      }

      if (tile_iter >= EPI_STAGES) {
        ptx::mbarrier_wait_parity(&mbar_epi_empty[es], (epi_empty_par >> es) & 1u);
        epi_empty_par ^= (1u << es);
      }
      float* epi = s_epi_base + static_cast<size_t>(es) * M_TILE * kEpiStrideF32;
      const int c0 = wid * 16 + grp;
      const int c8 = c0 + 8;
      #pragma unroll
      for (int t = 0; t < NT; ++t) {
        const int tok0 = (t << 3) + (t4 << 1);
        const int tok1 = tok0 + 1;
        epi[tok0 * kEpiStrideF32 + c0] = rg_valid ? acc[t][0] : 0.0f;
        epi[tok1 * kEpiStrideF32 + c0] = rg_valid ? acc[t][1] : 0.0f;
        epi[tok0 * kEpiStrideF32 + c8] = rg_valid ? acc[t][2] : 0.0f;
        epi[tok1 * kEpiStrideF32 + c8] = rg_valid ? acc[t][3] : 0.0f;
      }
      __syncwarp();
      if (lane == 0) ptx::mbarrier_arrive(&mbar_epi_full[es]);
      ++tile_iter;
      if (++es == EPI_STAGES) es = 0;
    }
  } else {
    // Dedicated Vectorized-float4 Epilogue Warp (wid == 5): 2 tokens/iter, 256B coalesced!
    int es = 0;
    uint32_t epi_full_par = 0u;
    const int half_w = lane >> 4;   // 0 -> tok m, 1 -> tok m+1
    const int col4   = lane & 15;   // 0..15 float4 across BN=64
    for (int w = static_cast<int>(blockIdx.x); w < total_work; w += static_cast<int>(gridDim.x)) {
      const int n_tile = w / G;
      const int g      = w - n_tile * G;
      ptx::mbarrier_wait_parity(&mbar_epi_full[es], (epi_full_par >> es) & 1u);
      epi_full_par ^= (1u << es);

      const float* epi = s_epi_base + static_cast<size_t>(es) * M_TILE * kEpiStrideF32;
      for (int m = 0; m < rem; m += 2) {
        const int cur_m = m + half_w;
        if (cur_m < rem) {
          const float4* row_src4 = reinterpret_cast<const float4*>(epi + cur_m * kEpiStrideF32);
          float4* dst4 = reinterpret_cast<float4*>(
              partials + ((static_cast<size_t>(cur_m) * n_n_tiles + n_tile) * G + g) * 64ull);
          dst4[col4] = row_src4[col4];
        }
      }
      __syncwarp();
      if (lane == 0) ptx::mbarrier_arrive(&mbar_epi_empty[es]);
      if (++es == EPI_STAGES) es = 0;
    }
  }
  if constexpr (USE_PDL) {
    __syncthreads();
    ptx::pdl_launch_dependents();
  }
}

// =============================================================================
// Mode 2A: 6-Warp Persistent Stream-K W4A4-mxf4nvf4 (M = 1, Resident x_nv <= 24576)
//   - __launch_bounds__(192, 1): 4 N-partitioned m16n8k64 consumers + 1 TMA producer + 1 epilogue
//   - STAGES=3, BK_STAGE=512 (4 contiguous k128 = 4096 B Q + 2 k256 S per rg!)
//   - n_tile-major DRAM row-buffer locality + vectorized float4 epilogue
//   - Dynamic SMEM: 68,352 B (66.75 KiB P6) / 69,888 B (68.25 KiB P8) <= 101,376 B!
// =============================================================================
template <bool P6, int STAGES = kStreamKStages, int MAX_K = 24576>
static constexpr size_t streamk_w4a4_m1_smem_bytes() {
  static_assert(STAGES == 2 || STAGES == 3, "STAGES must be 2 or 3");
  static_assert((MAX_K % 256) == 0 && MAX_K >= 256, "MAX_K must be a positive multiple of 256");
  constexpr int EPI_STAGES = 2;
  constexpr int S_TILE_B   = P6 ? 192 : 256;
  constexpr size_t q_b     = static_cast<size_t>(STAGES) * 4ull * 4096ull;
  constexpr size_t s_b     = static_cast<size_t>(STAGES) * 4ull * 2ull * S_TILE_B;
  constexpr size_t xq_off  = (q_b + s_b + 127ull) & ~127ull;
  constexpr size_t xq_b    = static_cast<size_t>(MAX_K) >> 1;  // 12,288 B (24576) or 10,240 B (20480)
  constexpr size_t xs_off  = xq_off + xq_b;
  constexpr size_t xs_b    = static_cast<size_t>(MAX_K) >> 4;  // 1,536 B (24576) or 1,280 B (20480)
  constexpr size_t epi_off = (xs_off + xs_b + 15ull) & ~15ull;
  constexpr size_t epi_b   = static_cast<size_t>(EPI_STAGES) * kEpiStrideF32 * sizeof(float);
  constexpr size_t mb_off  = (epi_off + epi_b + 7ull) & ~7ull;
  return mb_off + static_cast<size_t>(2 * STAGES + 2 * EPI_STAGES) * sizeof(uint64_t);
}

template <bool P6, bool L2_NORMAL, bool USE_PDL, int STAGES = kStreamKStages, int MAX_K = 24576>
__global__ __launch_bounds__(kStreamKThreads, 1)
void k_streamk_w4a4_m1(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    int32_t n_row_tiles, int32_t n_k128, int32_t n_k256,
    uint8_t p6_bo,
    glimmer_tc::Nvfp4ActMatrix x_nv,
    SplitKPlan plan,
    float* __restrict__ partials) {
  static_assert(STAGES == 2 || STAGES == 3, "STAGES must be 2 or 3");
  static_assert((MAX_K % 256) == 0 && MAX_K >= 256, "MAX_K must be a positive multiple of 256");
  constexpr int EPI_STAGES = 2;
  constexpr int S_TILE_B   = P6 ? 192 : 256;
  constexpr int Q_RG_B     = 4096;
  constexpr int Q_STG_B    = 4 * Q_RG_B;
  constexpr int S_RG_B     = 2 * S_TILE_B;
  constexpr int S_STG_B    = 4 * S_RG_B;

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const int src_a = (grp << 1) | (t4 & 1);

  extern __shared__ __align__(16) uint8_t dyn_smem[];
  constexpr size_t q_b     = static_cast<size_t>(STAGES) * Q_STG_B;
  constexpr size_t s_b     = static_cast<size_t>(STAGES) * S_STG_B;
  constexpr size_t xq_off  = (q_b + s_b + 127ull) & ~127ull;
  constexpr size_t xq_b    = static_cast<size_t>(MAX_K) >> 1;
  constexpr size_t xs_off  = xq_off + xq_b;
  constexpr size_t xs_b    = static_cast<size_t>(MAX_K) >> 4;
  constexpr size_t epi_off = (xs_off + xs_b + 15ull) & ~15ull;
  constexpr size_t epi_b   = static_cast<size_t>(EPI_STAGES) * kEpiStrideF32 * sizeof(float);
  constexpr size_t mb_off  = (epi_off + epi_b + 7ull) & ~7ull;

  uint8_t*  s_q_base       = dyn_smem;
  uint8_t*  s_s_base       = dyn_smem + q_b;
  uint8_t*  s_bq           = dyn_smem + xq_off;
  uint8_t*  s_bs           = dyn_smem + xs_off;
  float*    s_epi_base     = reinterpret_cast<float*>(dyn_smem + epi_off);
  uint64_t* mbar_full      = reinterpret_cast<uint64_t*>(dyn_smem + mb_off);
  uint64_t* mbar_empty     = mbar_full + STAGES;
  uint64_t* mbar_epi_full  = mbar_empty + STAGES;
  uint64_t* mbar_epi_empty = mbar_epi_full + EPI_STAGES;

  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      ptx::mbarrier_init(&mbar_full[s], 1u);
      ptx::mbarrier_init(&mbar_empty[s], 4u);
    }
    #pragma unroll
    for (int e = 0; e < EPI_STAGES; ++e) {
      ptx::mbarrier_init(&mbar_epi_full[e], 4u);
      ptx::mbarrier_init(&mbar_epi_empty[e], 1u);
    }
    ptx::fence_proxy_async_shared_cta();
  }
  __syncthreads();

  if constexpr (USE_PDL) ptx::pdl_wait();

  const int q_u4 = x_nv.K_pad >> 5;
  const int s_u2 = x_nv.K_pad >> 7;
  const uint4* xq4 = reinterpret_cast<const uint4*>(x_nv.q);
  const uint2* xs2 = reinterpret_cast<const uint2*>(x_nv.sc);
  uint4* sq4 = reinterpret_cast<uint4*>(s_bq);
  uint2* ss2 = reinterpret_cast<uint2*>(s_bs);
  for (int i = tid; i < q_u4; i += kStreamKThreads) sq4[i] = __ldg(xq4 + i);
  for (int i = tid; i < s_u2; i += kStreamKThreads) ss2[i] = __ldg(xs2 + i);
  __syncthreads();

  const int n_n_tiles  = (n_row_tiles + 3) >> 2;
  const int G          = plan.num_groups;
  const int total_work = n_n_tiles * G;

  if (wid == 4) {
    if (lane == 0) {
      int stg = 0;
      int issued = 0;
      uint32_t empty_par = 0u;
      for (int w = static_cast<int>(blockIdx.x); w < total_work; w += static_cast<int>(gridDim.x)) {
        const int n_tile = w / G;
        const int g      = w - n_tile * G;
        int32_t k_beg = 0, k_end = 0;
        plan.group_k128_range(g, k_beg, k_end);
        const int rg0 = n_tile << 2;

        for (int k128 = k_beg; k128 < k_end; ) {
          const int cnt  = m1_k128_step_cnt(k128, k_end);
          const int k256 = k128 >> 1;
          const int ns   = (cnt == 4) ? 2 : 1;
          if (issued >= STAGES) {
            ptx::mbarrier_wait_parity(&mbar_empty[stg], (empty_par >> stg) & 1u);
            empty_par ^= (1u << stg);
          }
          const int n_valid = min(4, n_row_tiles - rg0);
          const uint32_t qb = static_cast<uint32_t>(cnt) * 1024u;
          const uint32_t sb = static_cast<uint32_t>(ns) * static_cast<uint32_t>(S_TILE_B);
          ptx::mbarrier_expect_tx(&mbar_full[stg], static_cast<uint32_t>(n_valid) * (qb + sb));

          uint8_t* q_dst = s_q_base + stg * Q_STG_B;
          uint8_t* s_dst = s_s_base + stg * S_STG_B;
          #pragma unroll
          for (int r = 0; r < 4; ++r) {
            const int rg = rg0 + r;
            if (rg < n_row_tiles) {
              const size_t q_off = (static_cast<size_t>(rg) * n_k128 + k128) * 1024ull;
              const size_t s_off = (static_cast<size_t>(rg) * n_k256 + k256) * S_TILE_B;
              ptx::tma1d_weight_load<L2_NORMAL>(q_dst + r * Q_RG_B, q_tiles + q_off, qb, &mbar_full[stg]);
              ptx::tma1d_weight_load<L2_NORMAL>(s_dst + r * S_RG_B, s_tiles + s_off, sb, &mbar_full[stg]);
            }
          }
          ++issued;
          if (++stg == STAGES) stg = 0;
          k128 += cnt;
        }
      }
    }
  } else if (wid < 4) {
    int stg = 0;
    uint32_t full_par = 0u;
    int es = 0;
    int tile_iter = 0;
    uint32_t epi_empty_par = 0u;

    for (int w = static_cast<int>(blockIdx.x); w < total_work; w += static_cast<int>(gridDim.x)) {
      const int n_tile = w / G;
      const int g      = w - n_tile * G;
      int32_t k_beg = 0, k_end = 0;
      plan.group_k128_range(g, k_beg, k_end);
      const int my_rg = (n_tile << 2) + wid;
      const bool rg_valid = (my_rg < n_row_tiles);

      float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
      for (int k128 = k_beg; k128 < k_end; ) {
        const int cnt = m1_k128_step_cnt(k128, k_end);
        ptx::mbarrier_wait_parity(&mbar_full[stg], (full_par >> stg) & 1u);
        full_par ^= (1u << stg);

        if (rg_valid) {
          const uint4* qp = reinterpret_cast<const uint4*>(s_q_base + stg * Q_STG_B + wid * Q_RG_B);
          const uint8_t* sp = s_s_base + stg * S_STG_B + wid * S_RG_B;
          const uint4 sfa0 = ptx::unpack_scale_tile_smem<P6>(sp, lane, bo4);

          #pragma unroll
          for (int sub = 0; sub < 2; ++sub) {
            if (sub < cnt) {
              const int cur_k128 = k128 + sub;
              const bool odd = (cur_k128 & 1) != 0;
              const uint4 q0 = qp[sub * 64 + lane * 2 + 0];
              const uint4 q1 = qp[sub * 64 + lane * 2 + 1];
              const uint32_t sfa0_sh = __shfl_sync(0xFFFFFFFFu, odd ? sfa0.z : sfa0.x, src_a);
              const uint32_t sfa1_sh = __shfl_sync(0xFFFFFFFFu, odd ? sfa0.w : sfa0.y, src_a);
              const uint32_t sfa0_w  = (t4 < 2) ? sfa0_sh : 0u;
              const uint32_t sfa1_w  = (t4 < 2) ? sfa1_sh : 0u;

              const int kb = cur_k128 * 64;
              const int sb = cur_k128 * 8;
              {
                const uint32_t b0 = (grp == 0) ? *reinterpret_cast<const uint32_t*>(&s_bq[kb +  0 + (t4 << 2)]) : 0u;
                const uint32_t b1 = (grp == 0) ? *reinterpret_cast<const uint32_t*>(&s_bq[kb + 16 + (t4 << 2)]) : 0u;
                const uint32_t sf = (lane == 0) ? *reinterpret_cast<const uint32_t*>(&s_bs[sb + 0]) : 0u;
                glimmer_tc::detail::mma_m16n8k64_nvfp4(d0, d1, d2, d3, q0.x, q0.y, q0.z, q0.w, b0, b1, sfa0_w, sf);
              }
              {
                const uint32_t b0 = (grp == 0) ? *reinterpret_cast<const uint32_t*>(&s_bq[kb + 32 + (t4 << 2)]) : 0u;
                const uint32_t b1 = (grp == 0) ? *reinterpret_cast<const uint32_t*>(&s_bq[kb + 48 + (t4 << 2)]) : 0u;
                const uint32_t sf = (lane == 0) ? *reinterpret_cast<const uint32_t*>(&s_bs[sb + 4]) : 0u;
                glimmer_tc::detail::mma_m16n8k64_nvfp4(d0, d1, d2, d3, q1.x, q1.y, q1.z, q1.w, b0, b1, sfa1_w, sf);
              }
            }
          }
          if (cnt == 4) {
            const uint4 sfa1 = ptx::unpack_scale_tile_smem<P6>(sp + S_TILE_B, lane, bo4);
            #pragma unroll
            for (int sub = 2; sub < 4; ++sub) {
              const int cur_k128 = k128 + sub;
              const bool odd = (cur_k128 & 1) != 0;
              const uint4 q0 = qp[sub * 64 + lane * 2 + 0];
              const uint4 q1 = qp[sub * 64 + lane * 2 + 1];
              const uint32_t sfa0_sh = __shfl_sync(0xFFFFFFFFu, odd ? sfa1.z : sfa1.x, src_a);
              const uint32_t sfa1_sh = __shfl_sync(0xFFFFFFFFu, odd ? sfa1.w : sfa1.y, src_a);
              const uint32_t sfa0_w  = (t4 < 2) ? sfa0_sh : 0u;
              const uint32_t sfa1_w  = (t4 < 2) ? sfa1_sh : 0u;

              const int kb = cur_k128 * 64;
              const int sb = cur_k128 * 8;
              {
                const uint32_t b0 = (grp == 0) ? *reinterpret_cast<const uint32_t*>(&s_bq[kb +  0 + (t4 << 2)]) : 0u;
                const uint32_t b1 = (grp == 0) ? *reinterpret_cast<const uint32_t*>(&s_bq[kb + 16 + (t4 << 2)]) : 0u;
                const uint32_t sf = (lane == 0) ? *reinterpret_cast<const uint32_t*>(&s_bs[sb + 0]) : 0u;
                glimmer_tc::detail::mma_m16n8k64_nvfp4(d0, d1, d2, d3, q0.x, q0.y, q0.z, q0.w, b0, b1, sfa0_w, sf);
              }
              {
                const uint32_t b0 = (grp == 0) ? *reinterpret_cast<const uint32_t*>(&s_bq[kb + 32 + (t4 << 2)]) : 0u;
                const uint32_t b1 = (grp == 0) ? *reinterpret_cast<const uint32_t*>(&s_bq[kb + 48 + (t4 << 2)]) : 0u;
                const uint32_t sf = (lane == 0) ? *reinterpret_cast<const uint32_t*>(&s_bs[sb + 4]) : 0u;
                glimmer_tc::detail::mma_m16n8k64_nvfp4(d0, d1, d2, d3, q1.x, q1.y, q1.z, q1.w, b0, b1, sfa1_w, sf);
              }
            }
          }
        }
        __syncwarp();
        if (lane == 0) ptx::mbarrier_arrive(&mbar_empty[stg]);
        if (++stg == STAGES) stg = 0;
        k128 += cnt;
      }

      if (tile_iter >= EPI_STAGES) {
        ptx::mbarrier_wait_parity(&mbar_epi_empty[es], (epi_empty_par >> es) & 1u);
        epi_empty_par ^= (1u << es);
      }
      float* epi = s_epi_base + es * kEpiStrideF32;
      if (t4 == 0) {
        epi[wid * 16 + grp]     = rg_valid ? d0 : 0.0f;
        epi[wid * 16 + grp + 8] = rg_valid ? d2 : 0.0f;
      }
      __syncwarp();
      if (lane == 0) ptx::mbarrier_arrive(&mbar_epi_full[es]);
      ++tile_iter;
      if (++es == EPI_STAGES) es = 0;
    }
  } else {
    int es = 0;
    uint32_t epi_full_par = 0u;
    for (int w = static_cast<int>(blockIdx.x); w < total_work; w += static_cast<int>(gridDim.x)) {
      const int n_tile = w / G;
      const int g      = w - n_tile * G;
      ptx::mbarrier_wait_parity(&mbar_epi_full[es], (epi_full_par >> es) & 1u);
      epi_full_par ^= (1u << es);

      const float4* src4 = reinterpret_cast<const float4*>(s_epi_base + es * kEpiStrideF32);
      float4* dst4 = reinterpret_cast<float4*>(partials + (static_cast<size_t>(n_tile) * G + g) * 64ull);
      if (lane < 16) dst4[lane] = src4[lane];

      __syncwarp();
      if (lane == 0) ptx::mbarrier_arrive(&mbar_epi_empty[es]);
      if (++es == EPI_STAGES) es = 0;
    }
  }
  if constexpr (USE_PDL) {
    __syncthreads();
    ptx::pdl_launch_dependents();
  }
}

// =============================================================================
// Mode 2A-BN32: 4-Warp Persistent Stream-K W4A4-mxf4nvf4 (M = 1, BN = 32)
//   - Down [6656, 19968] with MAX_K = 20480:
//       STAGES=2 (100 KiB RTX 5090 sm_120a): 29,792 B (P6) / 30,304 B (P8) ->
//         3 CTAs/SM = 87.3 / 88.8 KiB <= 100 KiB (510 CTAs, 2496/510 = +2.16% tail!).
//       STAGES=3 (>=196 KiB SMEM): 38,768 B (P6) / 39,536 B (P8) -> 3 CTAs/SM!
//   - Writes disjoint 32-float halves into the EXACT same BN=64 partials layout ->
//     ZERO reducer changes, ZERO atomics, strict 0 ULP bit-exact!
// =============================================================================
template <bool P6, int STAGES = 2, int MAX_K = 20480>
static constexpr size_t streamk_w4a4_m1_bn32_smem_bytes() {
  static_assert(STAGES == 2 || STAGES == 3, "STAGES must be 2 or 3");
  static_assert((MAX_K % 256) == 0 && MAX_K >= 256, "MAX_K must be a positive multiple of 256");
  constexpr int EPI_STAGES = 2;
  constexpr int S_TILE_B   = P6 ? 192 : 256;
  constexpr size_t q_b     = static_cast<size_t>(STAGES) * 2ull * 4096ull;
  constexpr size_t s_b     = static_cast<size_t>(STAGES) * 2ull * 2ull * S_TILE_B;
  constexpr size_t xq_off  = (q_b + s_b + 127ull) & ~127ull;
  constexpr size_t xq_b    = static_cast<size_t>(MAX_K) >> 1;
  constexpr size_t xs_off  = xq_off + xq_b;
  constexpr size_t xs_b    = static_cast<size_t>(MAX_K) >> 4;
  constexpr size_t epi_off = (xs_off + xs_b + 15ull) & ~15ull;
  constexpr size_t epi_b   = static_cast<size_t>(EPI_STAGES) * kEpiStride32F32 * sizeof(float);
  constexpr size_t mb_off  = (epi_off + epi_b + 7ull) & ~7ull;
  return mb_off + static_cast<size_t>(2 * STAGES + 2 * EPI_STAGES) * sizeof(uint64_t);
}

template <bool P6, bool L2_NORMAL, bool USE_PDL, int STAGES = 2, int MAX_K = 20480>
__global__ __launch_bounds__(128, 3)
void k_streamk_w4a4_m1_bn32(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    int32_t n_row_tiles, int32_t n_k128, int32_t n_k256,
    uint8_t p6_bo,
    glimmer_tc::Nvfp4ActMatrix x_nv,
    SplitKPlan plan,
    float* __restrict__ partials) {
  static_assert(STAGES == 2 || STAGES == 3, "STAGES must be 2 or 3");
  static_assert((MAX_K % 256) == 0 && MAX_K >= 256, "MAX_K must be a positive multiple of 256");
  constexpr int EPI_STAGES = 2;
  constexpr int S_TILE_B   = P6 ? 192 : 256;
  constexpr int Q_RG_B     = 4096;
  constexpr int Q_STG_B    = 2 * Q_RG_B;
  constexpr int S_RG_B     = 2 * S_TILE_B;
  constexpr int S_STG_B    = 2 * S_RG_B;

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const int src_a = (grp << 1) | (t4 & 1);

  extern __shared__ __align__(16) uint8_t dyn_smem[];
  constexpr size_t q_b     = static_cast<size_t>(STAGES) * Q_STG_B;
  constexpr size_t s_b     = static_cast<size_t>(STAGES) * S_STG_B;
  constexpr size_t xq_off  = (q_b + s_b + 127ull) & ~127ull;
  constexpr size_t xq_b    = static_cast<size_t>(MAX_K) >> 1;
  constexpr size_t xs_off  = xq_off + xq_b;
  constexpr size_t xs_b    = static_cast<size_t>(MAX_K) >> 4;
  constexpr size_t epi_off = (xs_off + xs_b + 15ull) & ~15ull;
  constexpr size_t epi_b   = static_cast<size_t>(EPI_STAGES) * kEpiStride32F32 * sizeof(float);
  constexpr size_t mb_off  = (epi_off + epi_b + 7ull) & ~7ull;

  uint8_t*  s_q_base       = dyn_smem;
  uint8_t*  s_s_base       = dyn_smem + q_b;
  uint8_t*  s_bq           = dyn_smem + xq_off;
  uint8_t*  s_bs           = dyn_smem + xs_off;
  float*    s_epi_base     = reinterpret_cast<float*>(dyn_smem + epi_off);
  uint64_t* mbar_full      = reinterpret_cast<uint64_t*>(dyn_smem + mb_off);
  uint64_t* mbar_empty     = mbar_full + STAGES;
  uint64_t* mbar_epi_full  = mbar_empty + STAGES;
  uint64_t* mbar_epi_empty = mbar_epi_full + EPI_STAGES;

  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      ptx::mbarrier_init(&mbar_full[s], 1u);
      ptx::mbarrier_init(&mbar_empty[s], 2u);
    }
    #pragma unroll
    for (int e = 0; e < EPI_STAGES; ++e) {
      ptx::mbarrier_init(&mbar_epi_full[e], 2u);
      ptx::mbarrier_init(&mbar_epi_empty[e], 1u);
    }
    ptx::fence_proxy_async_shared_cta();
  }
  __syncthreads();

  if constexpr (USE_PDL) ptx::pdl_wait();

  const int q_u4 = x_nv.K_pad >> 5;
  const int s_u2 = x_nv.K_pad >> 7;
  const uint4* xq4 = reinterpret_cast<const uint4*>(x_nv.q);
  const uint2* xs2 = reinterpret_cast<const uint2*>(x_nv.sc);
  uint4* sq4 = reinterpret_cast<uint4*>(s_bq);
  uint2* ss2 = reinterpret_cast<uint2*>(s_bs);
  for (int i = tid; i < q_u4; i += 128) sq4[i] = __ldg(xq4 + i);
  for (int i = tid; i < s_u2; i += 128) ss2[i] = __ldg(xs2 + i);
  __syncthreads();

  const int n_n_tiles32 = (n_row_tiles + 1) >> 1;
  const int G           = plan.num_groups;
  const int total_work  = n_n_tiles32 * G;

  if (wid == 2) {
    if (lane == 0) {
      int stg = 0;
      int issued = 0;
      uint32_t empty_par = 0u;
      for (int w = static_cast<int>(blockIdx.x); w < total_work; w += static_cast<int>(gridDim.x)) {
        const int n_tile32 = w / G;
        const int g        = w - n_tile32 * G;
        int32_t k_beg = 0, k_end = 0;
        plan.group_k128_range(g, k_beg, k_end);
        const int rg0 = n_tile32 << 1;

        for (int k128 = k_beg; k128 < k_end; ) {
          const int cnt  = m1_k128_step_cnt(k128, k_end);
          const int k256 = k128 >> 1;
          const int ns   = (cnt == 4) ? 2 : 1;
          if (issued >= STAGES) {
            ptx::mbarrier_wait_parity(&mbar_empty[stg], (empty_par >> stg) & 1u);
            empty_par ^= (1u << stg);
          }
          const int n_valid = min(2, n_row_tiles - rg0);
          const uint32_t qb = static_cast<uint32_t>(cnt) * 1024u;
          const uint32_t sb = static_cast<uint32_t>(ns) * static_cast<uint32_t>(S_TILE_B);
          ptx::mbarrier_expect_tx(&mbar_full[stg], static_cast<uint32_t>(n_valid) * (qb + sb));

          uint8_t* q_dst = s_q_base + stg * Q_STG_B;
          uint8_t* s_dst = s_s_base + stg * S_STG_B;
          #pragma unroll
          for (int r = 0; r < 2; ++r) {
            const int rg = rg0 + r;
            if (rg < n_row_tiles) {
              const size_t q_off = (static_cast<size_t>(rg) * n_k128 + k128) * 1024ull;
              const size_t s_off = (static_cast<size_t>(rg) * n_k256 + k256) * S_TILE_B;
              ptx::tma1d_weight_load<L2_NORMAL>(q_dst + r * Q_RG_B, q_tiles + q_off, qb, &mbar_full[stg]);
              ptx::tma1d_weight_load<L2_NORMAL>(s_dst + r * S_RG_B, s_tiles + s_off, sb, &mbar_full[stg]);
            }
          }
          ++issued;
          if (++stg == STAGES) stg = 0;
          k128 += cnt;
        }
      }
    }
  } else if (wid < 2) {
    int stg = 0;
    uint32_t full_par = 0u;
    int es = 0;
    int tile_iter = 0;
    uint32_t epi_empty_par = 0u;

    for (int w = static_cast<int>(blockIdx.x); w < total_work; w += static_cast<int>(gridDim.x)) {
      const int n_tile32 = w / G;
      const int g        = w - n_tile32 * G;
      int32_t k_beg = 0, k_end = 0;
      plan.group_k128_range(g, k_beg, k_end);
      const int my_rg = (n_tile32 << 1) + wid;
      const bool rg_valid = (my_rg < n_row_tiles);

      float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
      for (int k128 = k_beg; k128 < k_end; ) {
        const int cnt = m1_k128_step_cnt(k128, k_end);
        ptx::mbarrier_wait_parity(&mbar_full[stg], (full_par >> stg) & 1u);
        full_par ^= (1u << stg);

        if (rg_valid) {
          const uint4* qp = reinterpret_cast<const uint4*>(s_q_base + stg * Q_STG_B + wid * Q_RG_B);
          const uint8_t* sp = s_s_base + stg * S_STG_B + wid * S_RG_B;
          const uint4 sfa0 = ptx::unpack_scale_tile_smem<P6>(sp, lane, bo4);

          #pragma unroll
          for (int sub = 0; sub < 2; ++sub) {
            if (sub < cnt) {
              const int cur_k128 = k128 + sub;
              const bool odd = (cur_k128 & 1) != 0;
              const uint4 q0 = qp[sub * 64 + lane * 2 + 0];
              const uint4 q1 = qp[sub * 64 + lane * 2 + 1];
              const uint32_t sfa0_sh = __shfl_sync(0xFFFFFFFFu, odd ? sfa0.z : sfa0.x, src_a);
              const uint32_t sfa1_sh = __shfl_sync(0xFFFFFFFFu, odd ? sfa0.w : sfa0.y, src_a);
              const uint32_t sfa0_w  = (t4 < 2) ? sfa0_sh : 0u;
              const uint32_t sfa1_w  = (t4 < 2) ? sfa1_sh : 0u;

              const int kb = cur_k128 * 64;
              const int sb = cur_k128 * 8;
              {
                const uint32_t b0 = (grp == 0) ? *reinterpret_cast<const uint32_t*>(&s_bq[kb +  0 + (t4 << 2)]) : 0u;
                const uint32_t b1 = (grp == 0) ? *reinterpret_cast<const uint32_t*>(&s_bq[kb + 16 + (t4 << 2)]) : 0u;
                const uint32_t sf = (lane == 0) ? *reinterpret_cast<const uint32_t*>(&s_bs[sb + 0]) : 0u;
                glimmer_tc::detail::mma_m16n8k64_nvfp4(d0, d1, d2, d3, q0.x, q0.y, q0.z, q0.w, b0, b1, sfa0_w, sf);
              }
              {
                const uint32_t b0 = (grp == 0) ? *reinterpret_cast<const uint32_t*>(&s_bq[kb + 32 + (t4 << 2)]) : 0u;
                const uint32_t b1 = (grp == 0) ? *reinterpret_cast<const uint32_t*>(&s_bq[kb + 48 + (t4 << 2)]) : 0u;
                const uint32_t sf = (lane == 0) ? *reinterpret_cast<const uint32_t*>(&s_bs[sb + 4]) : 0u;
                glimmer_tc::detail::mma_m16n8k64_nvfp4(d0, d1, d2, d3, q1.x, q1.y, q1.z, q1.w, b0, b1, sfa1_w, sf);
              }
            }
          }
          if (cnt == 4) {
            const uint4 sfa1 = ptx::unpack_scale_tile_smem<P6>(sp + S_TILE_B, lane, bo4);
            #pragma unroll
            for (int sub = 2; sub < 4; ++sub) {
              const int cur_k128 = k128 + sub;
              const bool odd = (cur_k128 & 1) != 0;
              const uint4 q0 = qp[sub * 64 + lane * 2 + 0];
              const uint4 q1 = qp[sub * 64 + lane * 2 + 1];
              const uint32_t sfa0_sh = __shfl_sync(0xFFFFFFFFu, odd ? sfa1.z : sfa1.x, src_a);
              const uint32_t sfa1_sh = __shfl_sync(0xFFFFFFFFu, odd ? sfa1.w : sfa1.y, src_a);
              const uint32_t sfa0_w  = (t4 < 2) ? sfa0_sh : 0u;
              const uint32_t sfa1_w  = (t4 < 2) ? sfa1_sh : 0u;

              const int kb = cur_k128 * 64;
              const int sb = cur_k128 * 8;
              {
                const uint32_t b0 = (grp == 0) ? *reinterpret_cast<const uint32_t*>(&s_bq[kb +  0 + (t4 << 2)]) : 0u;
                const uint32_t b1 = (grp == 0) ? *reinterpret_cast<const uint32_t*>(&s_bq[kb + 16 + (t4 << 2)]) : 0u;
                const uint32_t sf = (lane == 0) ? *reinterpret_cast<const uint32_t*>(&s_bs[sb + 0]) : 0u;
                glimmer_tc::detail::mma_m16n8k64_nvfp4(d0, d1, d2, d3, q0.x, q0.y, q0.z, q0.w, b0, b1, sfa0_w, sf);
              }
              {
                const uint32_t b0 = (grp == 0) ? *reinterpret_cast<const uint32_t*>(&s_bq[kb + 32 + (t4 << 2)]) : 0u;
                const uint32_t b1 = (grp == 0) ? *reinterpret_cast<const uint32_t*>(&s_bq[kb + 48 + (t4 << 2)]) : 0u;
                const uint32_t sf = (lane == 0) ? *reinterpret_cast<const uint32_t*>(&s_bs[sb + 4]) : 0u;
                glimmer_tc::detail::mma_m16n8k64_nvfp4(d0, d1, d2, d3, q1.x, q1.y, q1.z, q1.w, b0, b1, sfa1_w, sf);
              }
            }
          }
        }
        __syncwarp();
        if (lane == 0) ptx::mbarrier_arrive(&mbar_empty[stg]);
        if (++stg == STAGES) stg = 0;
        k128 += cnt;
      }

      if (tile_iter >= EPI_STAGES) {
        ptx::mbarrier_wait_parity(&mbar_epi_empty[es], (epi_empty_par >> es) & 1u);
        epi_empty_par ^= (1u << es);
      }
      float* epi = s_epi_base + es * kEpiStride32F32;
      if (t4 == 0) {
        epi[wid * 16 + grp]     = rg_valid ? d0 : 0.0f;
        epi[wid * 16 + grp + 8] = rg_valid ? d2 : 0.0f;
      }
      __syncwarp();
      if (lane == 0) ptx::mbarrier_arrive(&mbar_epi_full[es]);
      ++tile_iter;
      if (++es == EPI_STAGES) es = 0;
    }
  } else {
    int es = 0;
    uint32_t epi_full_par = 0u;
    for (int w = static_cast<int>(blockIdx.x); w < total_work; w += static_cast<int>(gridDim.x)) {
      const int n_tile32 = w / G;
      const int g        = w - n_tile32 * G;
      const int n_tile64 = n_tile32 >> 1;
      const int half     = n_tile32 & 1;
      ptx::mbarrier_wait_parity(&mbar_epi_full[es], (epi_full_par >> es) & 1u);
      epi_full_par ^= (1u << es);

      const float4* src4 = reinterpret_cast<const float4*>(s_epi_base + es * kEpiStride32F32);
      float4* dst4 = reinterpret_cast<float4*>(
          partials + (static_cast<size_t>(n_tile64) * G + g) * 64ull + static_cast<size_t>(half) * 32ull);
      if (lane < 8) dst4[lane] = src4[lane];

      __syncwarp();
      if (lane == 0) ptx::mbarrier_arrive(&mbar_epi_empty[es]);
      if (++es == EPI_STAGES) es = 0;
    }
  }
  if constexpr (USE_PDL) {
    __syncthreads();
    ptx::pdl_launch_dependents();
  }
}

// =============================================================================
// Mode 2B: 6-Warp Persistent Stream-K W4A4-mxf4nvf4 (M = 1..64, Streamed x_nv)
//   - Works for ANY K_pad multiple of 128 (including TP=4 Down K=4992!)
//   - Exact dynamic SMEM bytes (ALL <= 76 KiB << 101,376 B!):
//       NT=2 (M<=16), STAGES=3, EPI=2: 43,776 B (42.8 KiB <= 48 KiB!)
//       NT=4 (M<=32), STAGES=3, EPI=2: 59,648 B (58.3 KiB <= 99 KiB!)
//       NT=8 (M<=64), STAGES=3, EPI=1: 74,240 B (72.5 KiB <= 99 KiB!)
// =============================================================================
template <int NT, bool P6>
static constexpr size_t streamk_w4a4_mb_smem_bytes() {
  constexpr int M_TILE     = NT * 8;
  constexpr int STAGES     = kStreamKStages;
  constexpr int EPI_STAGES = (NT <= 4) ? 2 : 1;
  constexpr int S_TILE_B   = P6 ? 192 : 256;
  constexpr size_t q_b     = static_cast<size_t>(STAGES) * 4ull * 2048ull;
  constexpr size_t s_b     = static_cast<size_t>(STAGES) * 4ull * static_cast<size_t>(S_TILE_B);
  constexpr size_t xq_off  = (q_b + s_b + 127ull) & ~127ull;
  constexpr size_t xq_b    = static_cast<size_t>(STAGES) * static_cast<size_t>(M_TILE) * 128ull;
  constexpr size_t xs_off  = (xq_off + xq_b + 15ull) & ~15ull;
  constexpr size_t xs_b    = static_cast<size_t>(STAGES) * static_cast<size_t>(M_TILE) * 16ull;
  constexpr size_t epi_off = (xs_off + xs_b + 15ull) & ~15ull;
  constexpr size_t epi_b   = static_cast<size_t>(EPI_STAGES) * static_cast<size_t>(M_TILE) * static_cast<size_t>(kEpiStrideF32) * sizeof(float);
  constexpr size_t mb_off  = (epi_off + epi_b + 7ull) & ~7ull;
  return mb_off + static_cast<size_t>(3 * STAGES + 2 * EPI_STAGES) * sizeof(uint64_t);
}

template <int NT, bool P6, bool L2_NORMAL, bool USE_PDL>
__global__ __launch_bounds__(kStreamKThreads, 1)
void k_streamk_w4a4_mb(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    int32_t n_row_tiles, int32_t n_k128, int32_t n_k256,
    uint8_t p6_bo,
    const uint8_t* __restrict__ x_q,
    const uint8_t* __restrict__ x_sc,
    int32_t M, int32_t K_pad,
    SplitKPlan plan,
    float* __restrict__ partials) {
  constexpr int M_TILE     = NT * 8;
  constexpr int STAGES     = kStreamKStages;
  constexpr int EPI_STAGES = (NT <= 4) ? 2 : 1;
  constexpr int S_TILE_B   = P6 ? 192 : 256;
  constexpr int Q_STG_B    = 4 * 2048;
  constexpr int S_STG_B    = 4 * S_TILE_B;
  constexpr int XQ_STG_U4  = M_TILE * 8;   // 128 B = 8 uint4s per tok
  constexpr int XS_STG_U2  = M_TILE * 2;   //  16 B = 2 uint2s per tok

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const int rem  = min(M_TILE, M);
  const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const int src_a = (grp << 1) | (t4 & 1);

  extern __shared__ __align__(16) uint8_t dyn_smem[];
  constexpr size_t q_b     = static_cast<size_t>(STAGES) * Q_STG_B;
  constexpr size_t s_b     = static_cast<size_t>(STAGES) * S_STG_B;
  constexpr size_t xq_off  = (q_b + s_b + 127ull) & ~127ull;
  constexpr size_t xq_b    = static_cast<size_t>(STAGES) * static_cast<size_t>(XQ_STG_U4) * sizeof(uint4);
  constexpr size_t xs_off  = (xq_off + xq_b + 15ull) & ~15ull;
  constexpr size_t xs_b    = static_cast<size_t>(STAGES) * static_cast<size_t>(XS_STG_U2) * sizeof(uint2);
  constexpr size_t epi_off = (xs_off + xs_b + 15ull) & ~15ull;
  constexpr size_t epi_b   = static_cast<size_t>(EPI_STAGES) * static_cast<size_t>(M_TILE) * kEpiStrideF32 * sizeof(float);
  constexpr size_t mb_off  = (epi_off + epi_b + 7ull) & ~7ull;

  uint8_t*  s_q_base       = dyn_smem;
  uint8_t*  s_s_base       = dyn_smem + q_b;
  uint4*    s_xq_base      = reinterpret_cast<uint4*>(dyn_smem + xq_off);
  uint2*    s_xs_base      = reinterpret_cast<uint2*>(dyn_smem + xs_off);
  float*    s_epi_base     = reinterpret_cast<float*>(dyn_smem + epi_off);
  uint64_t* mbar_full      = reinterpret_cast<uint64_t*>(dyn_smem + mb_off);
  uint64_t* mbar_x_full    = mbar_full + STAGES;
  uint64_t* mbar_empty     = mbar_x_full + STAGES;
  uint64_t* mbar_epi_full  = mbar_empty + STAGES;
  uint64_t* mbar_epi_empty = mbar_epi_full + EPI_STAGES;

  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      ptx::mbarrier_init(&mbar_full[s], 1u);
      ptx::mbarrier_init(&mbar_x_full[s], 32u);
      ptx::mbarrier_init(&mbar_empty[s], 4u);
    }
    #pragma unroll
    for (int e = 0; e < EPI_STAGES; ++e) {
      ptx::mbarrier_init(&mbar_epi_full[e], 4u);
      ptx::mbarrier_init(&mbar_epi_empty[e], 1u);
    }
    ptx::fence_proxy_async_shared_cta();
  }
  __syncthreads();

  if constexpr (USE_PDL) ptx::pdl_wait();

  const int n_n_tiles  = (n_row_tiles + 3) >> 2;
  const int G          = plan.num_groups;
  const int total_work = n_n_tiles * G;

  if (wid == 4) {
    const uint4* xq_u4 = reinterpret_cast<const uint4*>(x_q);
    const uint2* xs_u2 = reinterpret_cast<const uint2*>(x_sc);
    const int xq_stride_u4 = K_pad >> 5;
    const int xs_stride_u2 = K_pad >> 7;
    int stg = 0;
    int issued = 0;
    uint32_t empty_par = 0u;

    for (int w = static_cast<int>(blockIdx.x); w < total_work; w += static_cast<int>(gridDim.x)) {
      const int n_tile = w / G;
      const int g      = w - n_tile * G;
      int32_t k_beg = 0, k_end = 0;
      plan.group_k128_range(g, k_beg, k_end);
      const int rg0 = n_tile << 2;

      for (int k128 = k_beg; k128 < k_end; ) {
        const int cnt  = (((k128 & 1) == 0) && (k128 + 1 < k_end)) ? 2 : 1;
        const int k256 = k128 >> 1;

        if (issued >= STAGES) {
          ptx::mbarrier_wait_parity(&mbar_empty[stg], (empty_par >> stg) & 1u);
          empty_par ^= (1u << stg);
        }

        if (lane == 0) {
          const int n_valid = min(4, n_row_tiles - rg0);
          const uint32_t qb = static_cast<uint32_t>(cnt) * 1024u;
          const uint32_t sb = static_cast<uint32_t>(S_TILE_B);
          ptx::mbarrier_expect_tx(&mbar_full[stg], static_cast<uint32_t>(n_valid) * (qb + sb));
          uint8_t* q_dst = s_q_base + stg * Q_STG_B;
          uint8_t* s_dst = s_s_base + stg * S_STG_B;
          #pragma unroll
          for (int r = 0; r < 4; ++r) {
            const int rg = rg0 + r;
            if (rg < n_row_tiles) {
              const size_t q_off = (static_cast<size_t>(rg) * n_k128 + k128) * 1024ull;
              const size_t s_off = (static_cast<size_t>(rg) * n_k256 + k256) * S_TILE_B;
              ptx::tma1d_weight_load<L2_NORMAL>(q_dst + r * 2048, q_tiles + q_off, qb, &mbar_full[stg]);
              ptx::tma1d_weight_load<L2_NORMAL>(s_dst + r * S_TILE_B, s_tiles + s_off, sb, &mbar_full[stg]);
            }
          }
        }

        uint4* sxq_stg = s_xq_base + stg * XQ_STG_U4;
        uint2* sxs_stg = s_xs_base + stg * XS_STG_U2;
        const int xq_k_base = k128 * 4;
        if (cnt == 2) {
          #pragma unroll
          for (int idx = lane; idx < M_TILE * 8; idx += 32) {
            const int tok = idx >> 3;
            const int c   = idx & 7;
            const int valid = (tok < rem);
            const uint4* src_p = xq_u4 + (valid ? (static_cast<size_t>(tok) * xq_stride_u4 + xq_k_base + c) : 0ull);
            ptx::cp_async_ca_16_z(&sxq_stg[tok * 8 + (c ^ (tok & 7))], src_p, valid ? 16 : 0);
          }
          #pragma unroll
          for (int idx = lane; idx < M_TILE * 2; idx += 32) {
            const int tok = idx >> 1;
            const int sub = idx & 1;
            const int valid = (tok < rem);
            const uint2* src_p = xs_u2 + (valid ? (static_cast<size_t>(tok) * xs_stride_u2 + k128 + sub) : 0ull);
            ptx::cp_async_ca_8_z(&sxs_stg[tok * 2 + sub], src_p, valid ? 8 : 0);
          }
        } else {
          #pragma unroll
          for (int idx = lane; idx < M_TILE * 4; idx += 32) {
            const int tok = idx >> 2;
            const int c   = idx & 3;
            const int valid = (tok < rem);
            const uint4* src_p = xq_u4 + (valid ? (static_cast<size_t>(tok) * xq_stride_u4 + xq_k_base + c) : 0ull);
            ptx::cp_async_ca_16_z(&sxq_stg[tok * 8 + (c ^ (tok & 7))], src_p, valid ? 16 : 0);
          }
          #pragma unroll
          for (int idx = lane; idx < M_TILE; idx += 32) {
            const int valid = (idx < rem);
            const uint2* src_p = xs_u2 + (valid ? (static_cast<size_t>(idx) * xs_stride_u2 + k128) : 0ull);
            ptx::cp_async_ca_8_z(&sxs_stg[idx * 2], src_p, valid ? 8 : 0);
          }
        }
        ptx::cp_async_mbarrier_arrive(&mbar_x_full[stg]);

        ++issued;
        if (++stg == STAGES) stg = 0;
        k128 += cnt;
      }
    }
  } else if (wid < 4) {
    int stg = 0;
    uint32_t full_par = 0u;
    int es = 0;
    int tile_iter = 0;
    uint32_t epi_empty_par = 0u;

    for (int w = static_cast<int>(blockIdx.x); w < total_work; w += static_cast<int>(gridDim.x)) {
      const int n_tile = w / G;
      const int g      = w - n_tile * G;
      int32_t k_beg = 0, k_end = 0;
      plan.group_k128_range(g, k_beg, k_end);
      const int my_rg = (n_tile << 2) + wid;
      const bool rg_valid = (my_rg < n_row_tiles);

      float acc[NT][4];
      #pragma unroll
      for (int t = 0; t < NT; ++t) {
        acc[t][0] = 0.0f; acc[t][1] = 0.0f; acc[t][2] = 0.0f; acc[t][3] = 0.0f;
      }

      for (int k128 = k_beg; k128 < k_end; ) {
        const int cnt = (((k128 & 1) == 0) && (k128 + 1 < k_end)) ? 2 : 1;
        const uint32_t par = (full_par >> stg) & 1u;
        ptx::mbarrier_wait_parity(&mbar_full[stg], par);
        ptx::mbarrier_wait_parity(&mbar_x_full[stg], par);
        full_par ^= (1u << stg);

        if (rg_valid) {
          const uint4* qp = reinterpret_cast<const uint4*>(s_q_base + stg * Q_STG_B + wid * 2048);
          const uint4 sfa = ptx::unpack_scale_tile_smem<P6>(
              s_s_base + stg * S_STG_B + wid * S_TILE_B, lane, bo4);
          const uint4*    sxq_stg = s_xq_base + stg * XQ_STG_U4;
          const uint32_t* sxs_u32 = reinterpret_cast<const uint32_t*>(s_xs_base + stg * XS_STG_U2);

          #pragma unroll
          for (int sub = 0; sub < 2; ++sub) {
            if (sub < cnt) {
              const int cur_k128 = k128 + sub;
              const bool odd = (cur_k128 & 1) != 0;
              const uint4 q0 = qp[sub * 64 + lane * 2 + 0];
              const uint4 q1 = qp[sub * 64 + lane * 2 + 1];
              const uint32_t sfa0_sh = __shfl_sync(0xFFFFFFFFu, odd ? sfa.z : sfa.x, src_a);
              const uint32_t sfa1_sh = __shfl_sync(0xFFFFFFFFu, odd ? sfa.w : sfa.y, src_a);
              const uint32_t sfa0 = (t4 < 2) ? sfa0_sh : 0u;
              const uint32_t sfa1 = (t4 < 2) ? sfa1_sh : 0u;

              // h = 0 (k = 0..63)
              {
                const int sw0 = (sub * 4 + 0) ^ grp;
                const int sw1 = (sub * 4 + 1) ^ grp;
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                  const int tok = (t << 3) + grp;
                  const uint32_t* row_u32 = reinterpret_cast<const uint32_t*>(sxq_stg + tok * 8);
                  const uint32_t b0  = row_u32[(sw0 << 2) + t4];
                  const uint32_t b1  = row_u32[(sw1 << 2) + t4];
                  const uint32_t sfb = (t4 == 0) ? sxs_u32[tok * 4 + sub * 2 + 0] : 0u;
                  glimmer_tc::detail::mma_m16n8k64_nvfp4(
                      acc[t][0], acc[t][1], acc[t][2], acc[t][3],
                      q0.x, q0.y, q0.z, q0.w, b0, b1, sfa0, sfb);
                }
              }
              // h = 1 (k = 64..127)
              {
                const int sw0 = (sub * 4 + 2) ^ grp;
                const int sw1 = (sub * 4 + 3) ^ grp;
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                  const int tok = (t << 3) + grp;
                  const uint32_t* row_u32 = reinterpret_cast<const uint32_t*>(sxq_stg + tok * 8);
                  const uint32_t b0  = row_u32[(sw0 << 2) + t4];
                  const uint32_t b1  = row_u32[(sw1 << 2) + t4];
                  const uint32_t sfb = (t4 == 0) ? sxs_u32[tok * 4 + sub * 2 + 1] : 0u;
                  glimmer_tc::detail::mma_m16n8k64_nvfp4(
                      acc[t][0], acc[t][1], acc[t][2], acc[t][3],
                      q1.x, q1.y, q1.z, q1.w, b0, b1, sfa1, sfb);
                }
              }
            }
          }
        }
        __syncwarp();
        if (lane == 0) ptx::mbarrier_arrive(&mbar_empty[stg]);
        if (++stg == STAGES) stg = 0;
        k128 += cnt;
      }

      if (tile_iter >= EPI_STAGES) {
        ptx::mbarrier_wait_parity(&mbar_epi_empty[es], (epi_empty_par >> es) & 1u);
        epi_empty_par ^= (1u << es);
      }
      float* epi = s_epi_base + static_cast<size_t>(es) * M_TILE * kEpiStrideF32;
      const int c0 = wid * 16 + grp;
      const int c8 = c0 + 8;
      #pragma unroll
      for (int t = 0; t < NT; ++t) {
        const int tok0 = (t << 3) + (t4 << 1);
        const int tok1 = tok0 + 1;
        epi[tok0 * kEpiStrideF32 + c0] = rg_valid ? acc[t][0] : 0.0f;
        epi[tok1 * kEpiStrideF32 + c0] = rg_valid ? acc[t][1] : 0.0f;
        epi[tok0 * kEpiStrideF32 + c8] = rg_valid ? acc[t][2] : 0.0f;
        epi[tok1 * kEpiStrideF32 + c8] = rg_valid ? acc[t][3] : 0.0f;
      }
      __syncwarp();
      if (lane == 0) ptx::mbarrier_arrive(&mbar_epi_full[es]);
      ++tile_iter;
      if (++es == EPI_STAGES) es = 0;
    }
  } else {
    int es = 0;
    uint32_t epi_full_par = 0u;
    const int half_w = lane >> 4;
    const int col4   = lane & 15;
    for (int w = static_cast<int>(blockIdx.x); w < total_work; w += static_cast<int>(gridDim.x)) {
      const int n_tile = w / G;
      const int g      = w - n_tile * G;
      ptx::mbarrier_wait_parity(&mbar_epi_full[es], (epi_full_par >> es) & 1u);
      epi_full_par ^= (1u << es);

      const float* epi = s_epi_base + static_cast<size_t>(es) * M_TILE * kEpiStrideF32;
      for (int m = 0; m < rem; m += 2) {
        const int cur_m = m + half_w;
        if (cur_m < rem) {
          const float4* row_src4 = reinterpret_cast<const float4*>(epi + cur_m * kEpiStrideF32);
          float4* dst4 = reinterpret_cast<float4*>(
              partials + ((static_cast<size_t>(cur_m) * n_n_tiles + n_tile) * G + g) * 64ull);
          dst4[col4] = row_src4[col4];
        }
      }
      __syncwarp();
      if (lane == 0) ptx::mbarrier_arrive(&mbar_epi_empty[es]);
      if (++es == EPI_STAGES) es = 0;
    }
  }
  if constexpr (USE_PDL) {
    __syncthreads();
    ptx::pdl_launch_dependents();
  }
}

// =============================================================================
// Pairwise Reducer Dispatcher (all canonical (G, Q) pairs -> 0B spill!)
// =============================================================================
template <bool HAS_XS2, bool USE_PDL>
inline cudaError_t launch_pairwise_reducer(
    const float* partials,
    int32_t M, int32_t N, int32_t n_n_tiles,
    const SplitKPlan& plan,
    glimmer_tc::SegmentScale2Desc seg_s2,
    const float* x_s2,
    float out_scale_eff,
    __nv_bfloat16* y_bf16,
    float* y_f32,
    cudaStream_t stream) {
  const bool obf = (y_bf16 != nullptr);
  const bool of3 = (y_f32  != nullptr);
  if (!obf && !of3) return cudaSuccess;
  if (M <= 0 || N <= 0 || n_n_tiles <= 0 || partials == nullptr) return cudaErrorInvalidValue;
  const int64_t total = static_cast<int64_t>(M) * static_cast<int64_t>(n_n_tiles) * 16ll;
  const dim3 grid(static_cast<uint32_t>((total + 255) / 256));
  const dim3 block(256);

  auto go = [&](auto g_tag, auto q_tag) -> cudaError_t {
    constexpr int G_T = decltype(g_tag)::value;
    constexpr int Q_T = decltype(q_tag)::value;
    if (obf && of3) {
      return ptx::launch_maybe_pdl<USE_PDL>(
          k_streamk_reduce_pairwise<G_T, Q_T, HAS_XS2, true, true, USE_PDL>,
          grid, block, 0, stream, partials, M, N, n_n_tiles, seg_s2, x_s2, out_scale_eff, y_bf16, y_f32);
    } else if (obf) {
      return ptx::launch_maybe_pdl<USE_PDL>(
          k_streamk_reduce_pairwise<G_T, Q_T, HAS_XS2, true, false, USE_PDL>,
          grid, block, 0, stream, partials, M, N, n_n_tiles, seg_s2, x_s2, out_scale_eff, y_bf16, y_f32);
    } else {
      return ptx::launch_maybe_pdl<USE_PDL>(
          k_streamk_reduce_pairwise<G_T, Q_T, HAS_XS2, false, true, USE_PDL>,
          grid, block, 0, stream, partials, M, N, n_n_tiles, seg_s2, x_s2, out_scale_eff, y_bf16, y_f32);
    }
  };

  if (plan.num_groups == 12 && plan.num_quadrants == 4)      return go(std::integral_constant<int, 12>{}, std::integral_constant<int, 4>{});
  else if (plan.num_groups == 6 && plan.num_quadrants == 2)  return go(std::integral_constant<int,  6>{}, std::integral_constant<int, 2>{});
  else if (plan.num_groups == 3 && plan.num_quadrants == 1)  return go(std::integral_constant<int,  3>{}, std::integral_constant<int, 1>{});
  else if (plan.num_groups == 8 && plan.num_quadrants == 4)  return go(std::integral_constant<int,  8>{}, std::integral_constant<int, 4>{});
  else if (plan.num_groups == 8 && plan.num_quadrants == 2)  return go(std::integral_constant<int,  8>{}, std::integral_constant<int, 2>{});
  else if (plan.num_groups == 8 && plan.num_quadrants == 1)  return go(std::integral_constant<int,  8>{}, std::integral_constant<int, 1>{});
  else if (plan.num_groups == 4 && plan.num_quadrants == 4)  return go(std::integral_constant<int,  4>{}, std::integral_constant<int, 4>{});
  else if (plan.num_groups == 4 && plan.num_quadrants == 2)  return go(std::integral_constant<int,  4>{}, std::integral_constant<int, 2>{});
  else if (plan.num_groups == 4 && plan.num_quadrants == 1)  return go(std::integral_constant<int,  4>{}, std::integral_constant<int, 1>{});
  else if (plan.num_groups == 2 && plan.num_quadrants == 2)  return go(std::integral_constant<int,  2>{}, std::integral_constant<int, 2>{});
  else if (plan.num_groups == 2 && plan.num_quadrants == 1)  return go(std::integral_constant<int,  2>{}, std::integral_constant<int, 1>{});
  else if (plan.num_groups == 1 && plan.num_quadrants == 1)  return go(std::integral_constant<int,  1>{}, std::integral_constant<int, 1>{});
  std::fprintf(stderr,
               "[glimmer_streamk] ERROR: Unsupported SplitKPlan (G=%d, Q=%d) — refusing silent 1/G fallback!\n",
               plan.num_groups, plan.num_quadrants);
  return cudaErrorInvalidValue;
}

// Canonical deterministic TP=2 / TP=4 pairwise FP32 AllReduce helper
// Computes ((R0 + R1) + (R2 + R3)) using strict __fadd_rn (0 ULP match with TP=1!)
static __global__ __launch_bounds__(256, 2)
void k_tp4_allreduce_pairwise_f32(
    const float* __restrict__ r0,
    const float* __restrict__ r1,
    const float* __restrict__ r2,
    const float* __restrict__ r3,
    float* __restrict__ out,
    size_t n_elems) {
  const size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
  if (i >= n_elems) return;
  const float h0 = __fadd_rn(r0[i], r1[i]);
  const float h1 = __fadd_rn(r2[i], r3[i]);
  out[i] = __fadd_rn(h0, h1);
}

static __global__ __launch_bounds__(256, 2)
void k_tp2_allreduce_pairwise_f32(
    const float* __restrict__ h0,
    const float* __restrict__ h1,
    float* __restrict__ out,
    size_t n_elems) {
  const size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
  if (i >= n_elems) return;
  out[i] = __fadd_rn(h0[i], h1[i]);
}

// =============================================================================
// [F5-1] Micro-Probe Kernels for <1.8s Roofline Hardware Fingerprinter
// =============================================================================

static __global__ __launch_bounds__(256, 2)
void k_probe_bw_v8_ef(
    const uint4* __restrict__ src, size_t n_v8, uint32_t* __restrict__ sink) {
  const size_t tid    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  uint32_t acc = 0u;
  for (size_t i = tid; i < n_v8; i += stride) {
    uint4 a, b;
    ptx::ld_ef_256b_v8(src + (i << 1), a, b);
    acc ^= a.x ^ b.w;
  }
  if (acc == 0xdeadbeefu) sink[tid & 63] = acc;
}

static __global__ __launch_bounds__(128, 2)
// PTXAS cutlass scheduling hint: verified +7.9% (1748 -> 1885 TFLOPS) on Blackwell sm_120a.
void k_probe_fp4_mma_tflops_cutlass(int32_t iters, float* __restrict__ sink) {
  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
  float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
  const uint32_t a0 = 0x22222222u, a1 = 0x22222222u, a2 = 0x22222222u, a3 = 0x22222222u;
  const uint32_t b0 = 0x22222222u, b1 = 0x22222222u;
  const uint32_t sfa = 0x38383838u, sfb = 0x38383838u;  // UE4M3 1.0 = 0x38
  for (int32_t i = 0; i < iters; ++i) {
    glimmer_tc::detail::mma_m16n8k64_nvfp4(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa, sfb);
    glimmer_tc::detail::mma_m16n8k64_nvfp4(e0, e1, e2, e3, a0, a1, a2, a3, b0, b1, sfa, sfb);
    glimmer_tc::detail::mma_m16n8k64_nvfp4(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa, sfb);
    glimmer_tc::detail::mma_m16n8k64_nvfp4(e0, e1, e2, e3, a0, a1, a2, a3, b0, b1, sfa, sfb);
  }
  if (threadIdx.x == 0 && blockIdx.x == 0) sink[0] = d0 + e0;
}

static __global__ __launch_bounds__(128, 2)
// PTXAS cutlass scheduling hint: verified +5.06% (RTX 4090) / +4.83% (RTX 3090), neutral on sm_12x.
void k_probe_bf16_mma_tflops_cutlass(int32_t iters, float* __restrict__ sink) {
  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
  float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
  const uint32_t a0 = 0x3F803F80u, a1 = 0x3F803F80u, a2 = 0x3F803F80u, a3 = 0x3F803F80u;
  const uint32_t b0 = 0x3F803F80u, b1 = 0x3F803F80u;
  for (int32_t i = 0; i < iters; ++i) {
    glimmer_tc::detail::mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
    glimmer_tc::detail::mma_m16n8k16_bf16(e0, e1, e2, e3, a0, a1, a2, a3, b0, b1);
    glimmer_tc::detail::mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
    glimmer_tc::detail::mma_m16n8k16_bf16(e0, e1, e2, e3, a0, a1, a2, a3, b0, b1);
  }
  if (threadIdx.x == 0 && blockIdx.x == 0) sink[0] = d0 + e0;
}

}  // namespace detail

