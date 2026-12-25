// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/glimmer/strata_glimmer_pdl_attn.cuh (inside namespace glimmer_pdl_attn).
// =============================================================================
// STAGE 3: O_proj (W4A16-FP16 & Stream-K-Exact W4A16-BF16) & Down_proj (W4A4)
//          Canonical 8x512 / 12x1664 Balanced Pairwise Trees + Fused Residual
//          Add + Canonical Chunk-64 FP32 Partial `sum_sq` (0B extra DRAM!)
//          Aliasing-safe: supports BOTH out-of-place AND in-place res_in == out_bf16!
// =============================================================================

template <int NT>
static constexpr size_t oproj_mb_tree_smem_bytes() {
  return 3ull * 4ull * static_cast<size_t>(NT) * 4ull * 32ull * sizeof(float);
}

// High-SM Stage 3 O_proj (M == 1, K == 4096, partial_sum_sq == nullptr):
//   - Launches 416 CTAs (1 rg/CTA, 4 warps/CTA, 1 exact quadrant q=wid per warp)
//     for 100% SM saturation (170/170 SMs vs 104/170 = 61.2%!) and 9.8 warps/SM.
//   - Strict 0 ULP bit-exact match with the canonical 8x512 balanced pairwise tree
//     ((r_q0 + r_q1) + (r_q2 + r_q3)) with zero extra global memory or launches.
template <bool P6, Stage3Mode MODE, bool USE_PDL>
__global__ __launch_bounds__(128, 3)
void k_pdl_oproj_w4a16_m1_416(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    int32_t N, int32_t n_row_tiles, int32_t K, int32_t n_k128, int32_t n_k256,
    glimmer_tc::SegmentScale2Desc seg_s2, uint8_t p6_bo,
    const __half* __restrict__ x_f16,
    const __nv_bfloat16* res_in,
    __nv_bfloat16* out_bf16,
    float out_scale) {
  constexpr int WARPS = 4;
  constexpr int NTHR  = WARPS * 32;
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const int rg = static_cast<int>(blockIdx.x);
  if (rg >= n_row_tiles) {
    if constexpr (USE_PDL) ptx::pdl_launch_dependents();
    return;
  }

  extern __shared__ __align__(16) __half s_x[];
  alignas(16) __shared__ float s_q[WARPS][16];

  if constexpr (USE_PDL) ptx::pdl_wait();

  const int K8    = K >> 3;
  const int Kpad8 = n_k256 << 5;
  const uint4* x4 = reinterpret_cast<const uint4*>(x_f16);
  uint4* sx4      = reinterpret_cast<uint4*>(s_x);
  for (int i = tid; i < Kpad8; i += NTHR) {
    sx4[i] = (i < K8) ? __ldg(x4 + i) : make_uint4(0u, 0u, 0u, 0u);
  }
  __syncthreads();

  const int q_base = rg * n_k128;
  const int s_base = rg * n_k256;
  const int r0 = rg * 16 + grp;
  const int r8 = r0 + 8;
  const float sc0 = (r0 < N) ? __fmul_rn(seg_s2.get(r0), out_scale) : 0.0f;
  const float sc8 = (r8 < N) ? __fmul_rn(seg_s2.get(r8), out_scale) : 0.0f;

  // Each warp owns one canonical quadrant q = wid (2 pairs of k256 tiles).
  float g0_acc = 0.0f, g8_acc = 0.0f;
  #pragma unroll
  for (int lg = 0; lg < 2; ++lg) {
    const int k256_beg = (wid * 2 + lg) * 2;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int step = 0; step < 2; ++step) {
      const int k256   = k256_beg + step;
      const int k128_0 = k256 << 1;
      const int k128_1 = k128_0 + 1;

      uint4 q0 = make_uint4(0u, 0u, 0u, 0u), q1 = make_uint4(0u, 0u, 0u, 0u);
      uint4 q2 = make_uint4(0u, 0u, 0u, 0u), q3 = make_uint4(0u, 0u, 0u, 0u);
      glimmer_tma::ptx::ld_ef_256b_v8(
          q_tiles + static_cast<size_t>(q_base + k128_0) * 1024ull + (lane << 5), q0, q1);
      const uint4 sfa_lane = glimmer_tma::ptx::load_scale_tile_ef<P6>(s_tiles, s_base + k256, lane, bo4);
      glimmer_tma::ptx::ld_ef_256b_v8(
          q_tiles + static_cast<size_t>(q_base + k128_1) * 1024ull + (lane << 5), q2, q3);

      const uint32_t s0_r0 = __shfl_sync(0xFFFFFFFFu, sfa_lane.x, grp * 2 + 0);
      const uint32_t s0_r8 = __shfl_sync(0xFFFFFFFFu, sfa_lane.x, grp * 2 + 1);
      const uint32_t s1_r0 = __shfl_sync(0xFFFFFFFFu, sfa_lane.y, grp * 2 + 0);
      const uint32_t s1_r8 = __shfl_sync(0xFFFFFFFFu, sfa_lane.y, grp * 2 + 1);
      const uint32_t s2_r0 = __shfl_sync(0xFFFFFFFFu, sfa_lane.z, grp * 2 + 0);
      const uint32_t s2_r8 = __shfl_sync(0xFFFFFFFFu, sfa_lane.z, grp * 2 + 1);
      const uint32_t s3_r0 = __shfl_sync(0xFFFFFFFFu, sfa_lane.w, grp * 2 + 0);
      const uint32_t s3_r8 = __shfl_sync(0xFFFFFFFFu, sfa_lane.w, grp * 2 + 1);

      const int kb = k256 << 8;
      ptx::w4a16_mma_k32_step_m1_resident(acc, q0.x, q0.y,
          static_cast<uint8_t>(s0_r0),       static_cast<uint8_t>(s0_r8),
          static_cast<uint8_t>(s0_r0 >> 8),  static_cast<uint8_t>(s0_r8 >> 8),
          s_x, kb + 0, lane, grp, t4);
      ptx::w4a16_mma_k32_step_m1_resident(acc, q0.z, q0.w,
          static_cast<uint8_t>(s0_r0 >> 16), static_cast<uint8_t>(s0_r8 >> 16),
          static_cast<uint8_t>(s0_r0 >> 24), static_cast<uint8_t>(s0_r8 >> 24),
          s_x, kb + 32, lane, grp, t4);
      ptx::w4a16_mma_k32_step_m1_resident(acc, q1.x, q1.y,
          static_cast<uint8_t>(s1_r0),       static_cast<uint8_t>(s1_r8),
          static_cast<uint8_t>(s1_r0 >> 8),  static_cast<uint8_t>(s1_r8 >> 8),
          s_x, kb + 64, lane, grp, t4);
      ptx::w4a16_mma_k32_step_m1_resident(acc, q1.z, q1.w,
          static_cast<uint8_t>(s1_r0 >> 16), static_cast<uint8_t>(s1_r8 >> 16),
          static_cast<uint8_t>(s1_r0 >> 24), static_cast<uint8_t>(s1_r8 >> 24),
          s_x, kb + 96, lane, grp, t4);
      ptx::w4a16_mma_k32_step_m1_resident(acc, q2.x, q2.y,
          static_cast<uint8_t>(s2_r0),       static_cast<uint8_t>(s2_r8),
          static_cast<uint8_t>(s2_r0 >> 8),  static_cast<uint8_t>(s2_r8 >> 8),
          s_x, kb + 128, lane, grp, t4);
      ptx::w4a16_mma_k32_step_m1_resident(acc, q2.z, q2.w,
          static_cast<uint8_t>(s2_r0 >> 16), static_cast<uint8_t>(s2_r8 >> 16),
          static_cast<uint8_t>(s2_r0 >> 24), static_cast<uint8_t>(s2_r8 >> 24),
          s_x, kb + 160, lane, grp, t4);
      ptx::w4a16_mma_k32_step_m1_resident(acc, q3.x, q3.y,
          static_cast<uint8_t>(s3_r0),       static_cast<uint8_t>(s3_r8),
          static_cast<uint8_t>(s3_r0 >> 8),  static_cast<uint8_t>(s3_r8 >> 8),
          s_x, kb + 192, lane, grp, t4);
      ptx::w4a16_mma_k32_step_m1_resident(acc, q3.z, q3.w,
          static_cast<uint8_t>(s3_r0 >> 16), static_cast<uint8_t>(s3_r8 >> 16),
          static_cast<uint8_t>(s3_r0 >> 24), static_cast<uint8_t>(s3_r8 >> 24),
          s_x, kb + 224, lane, grp, t4);
    }
    if (lg == 0) {
      g0_acc = acc[0];
      g8_acc = acc[2];
    } else if (t4 == 0) {
      s_q[wid][grp]     = __fmul_rn(__fadd_rn(g0_acc, acc[0]), sc0);
      s_q[wid][grp + 8] = __fmul_rn(__fadd_rn(g8_acc, acc[2]), sc8);
    }
  }
  __syncthreads();

  if (wid == 0 && t4 == 0) {
    if (r0 < N) {
      float v0 = __fadd_rn(__fadd_rn(s_q[0][grp], s_q[1][grp]),
                           __fadd_rn(s_q[2][grp], s_q[3][grp]));
      if constexpr (MODE == Stage3Mode::DIRECT_RESIDUAL_SUMSQ) {
        v0 = __fadd_rn(glimmer_attn::bf16_to_f32(res_in[r0]),
                       __bfloat162float(__float2bfloat16_rn(v0)));
      }
      out_bf16[r0] = __float2bfloat16_rn(v0);
    }
    if (r8 < N) {
      float v8 = __fadd_rn(__fadd_rn(s_q[0][grp + 8], s_q[1][grp + 8]),
                           __fadd_rn(s_q[2][grp + 8], s_q[3][grp + 8]));
      if constexpr (MODE == Stage3Mode::DIRECT_RESIDUAL_SUMSQ) {
        v8 = __fadd_rn(glimmer_attn::bf16_to_f32(res_in[r8]),
                       __bfloat162float(__float2bfloat16_rn(v8)));
      }
      out_bf16[r8] = __float2bfloat16_rn(v8);
    }
  }
  if constexpr (USE_PDL) ptx::pdl_launch_dependents();
}

// High-SM Stage 3 O_proj 832-CTA Split (RTX 5090 sm_120a, M == 1, K == 4096):
//   - Launches 832 CTAs (2 halves/rg, 2 warps/CTA = 1 quadrant/warp) ->
//     832 / 170 = 4.894 -> 5 waves (+2.16% tail vs +22.6% at 416 CTAs!).
//   - Prefetches step=0 q0..q3 + sfa BEFORE pdl_wait() (read-only weights!),
//     and 2-stage software-prefetches step+1 before step MMAs.
//   - Single-thread (tid == 0) GPU-scope release/acquire atomic arrival counter
//     combines ((r_q0 + r_q1) + (r_q2 + r_q3)) with 0 ULP exactness & zero races,
//     auto-resetting oproj_arr[rg] = 0 for the next layer / CUDA-graph replay.
template <bool P6, Stage3Mode MODE, bool USE_PDL>
__global__ __launch_bounds__(64, 5)
void k_pdl_oproj_w4a16_m1_832(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    int32_t N, int32_t n_row_tiles, int32_t K, int32_t n_k128, int32_t n_k256,
    glimmer_tc::SegmentScale2Desc seg_s2, uint8_t p6_bo,
    const __half* __restrict__ x_f16,
    const __nv_bfloat16* res_in,
    __nv_bfloat16* out_bf16,
    float* __restrict__ oproj_half,
    uint32_t* __restrict__ oproj_arr,
    float out_scale) {
  constexpr int WARPS = 2;
  constexpr int NTHR  = WARPS * 32;
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const int rg   = static_cast<int>(blockIdx.x) >> 1;
  const int half = static_cast<int>(blockIdx.x) & 1;
  if (rg >= n_row_tiles) {
    if constexpr (USE_PDL) ptx::pdl_launch_dependents();
    return;
  }

  extern __shared__ __align__(16) __half s_x[];
  alignas(16) __shared__ float s_q[WARPS][16];
  alignas(16) __shared__ float s_pair[16];

  const int q_base  = rg * n_k128;
  const int s_base  = rg * n_k256;
  const int quad    = half * 2 + wid;
  const int k256_q0 = quad * 4;

  // Prefetch read-only step=0 weights BEFORE pdl_wait() to hide GDDR7 latency!
  uint4 q0 = make_uint4(0u, 0u, 0u, 0u), q1 = make_uint4(0u, 0u, 0u, 0u);
  uint4 q2 = make_uint4(0u, 0u, 0u, 0u), q3 = make_uint4(0u, 0u, 0u, 0u);
  glimmer_tma::ptx::ld_ef_256b_v8(
      q_tiles + static_cast<size_t>(q_base + (k256_q0 << 1)) * 1024ull + (lane << 5), q0, q1);
  uint4 sfa_lane = glimmer_tma::ptx::load_scale_tile_ef<P6>(s_tiles, s_base + k256_q0, lane, bo4);
  glimmer_tma::ptx::ld_ef_256b_v8(
      q_tiles + static_cast<size_t>(q_base + (k256_q0 << 1) + 1) * 1024ull + (lane << 5), q2, q3);

  if constexpr (USE_PDL) ptx::pdl_wait();

  const int K8    = K >> 3;
  const int Kpad8 = n_k256 << 5;
  const uint4* x4 = reinterpret_cast<const uint4*>(x_f16);
  uint4* sx4      = reinterpret_cast<uint4*>(s_x);
  for (int i = tid; i < Kpad8; i += NTHR) {
    sx4[i] = (i < K8) ? __ldg(x4 + i) : make_uint4(0u, 0u, 0u, 0u);
  }
  __syncthreads();

  const int r0 = rg * 16 + grp;
  const int r8 = r0 + 8;
  const float sc0 = (r0 < N) ? __fmul_rn(seg_s2.get(r0), out_scale) : 0.0f;
  const float sc8 = (r8 < N) ? __fmul_rn(seg_s2.get(r8), out_scale) : 0.0f;

  // 2-stage software-pipelined quadrant traversal (step 0..1 = lg 0, step 2..3 = lg 1)
  float g0_acc = 0.0f, g8_acc = 0.0f;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  #pragma unroll
  for (int step = 0; step < 4; ++step) {
    const int k256 = k256_q0 + step;
    uint4 nq0 = make_uint4(0u, 0u, 0u, 0u), nq1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 nq2 = make_uint4(0u, 0u, 0u, 0u), nq3 = make_uint4(0u, 0u, 0u, 0u);
    uint4 nsfa = make_uint4(0u, 0u, 0u, 0u);
    if (step < 3) {
      const int nk256 = k256 + 1;
      glimmer_tma::ptx::ld_ef_256b_v8(
          q_tiles + static_cast<size_t>(q_base + (nk256 << 1)) * 1024ull + (lane << 5), nq0, nq1);
      nsfa = glimmer_tma::ptx::load_scale_tile_ef<P6>(s_tiles, s_base + nk256, lane, bo4);
      glimmer_tma::ptx::ld_ef_256b_v8(
          q_tiles + static_cast<size_t>(q_base + (nk256 << 1) + 1) * 1024ull + (lane << 5), nq2, nq3);
    }

    const uint32_t s0_r0 = __shfl_sync(0xFFFFFFFFu, sfa_lane.x, grp * 2 + 0);
    const uint32_t s0_r8 = __shfl_sync(0xFFFFFFFFu, sfa_lane.x, grp * 2 + 1);
    const uint32_t s1_r0 = __shfl_sync(0xFFFFFFFFu, sfa_lane.y, grp * 2 + 0);
    const uint32_t s1_r8 = __shfl_sync(0xFFFFFFFFu, sfa_lane.y, grp * 2 + 1);
    const uint32_t s2_r0 = __shfl_sync(0xFFFFFFFFu, sfa_lane.z, grp * 2 + 0);
    const uint32_t s2_r8 = __shfl_sync(0xFFFFFFFFu, sfa_lane.z, grp * 2 + 1);
    const uint32_t s3_r0 = __shfl_sync(0xFFFFFFFFu, sfa_lane.w, grp * 2 + 0);
    const uint32_t s3_r8 = __shfl_sync(0xFFFFFFFFu, sfa_lane.w, grp * 2 + 1);

    const int kb = k256 << 8;
    ptx::w4a16_mma_k32_step_m1_resident(acc, q0.x, q0.y,
        static_cast<uint8_t>(s0_r0),       static_cast<uint8_t>(s0_r8),
        static_cast<uint8_t>(s0_r0 >> 8),  static_cast<uint8_t>(s0_r8 >> 8),
        s_x, kb + 0, lane, grp, t4);
    ptx::w4a16_mma_k32_step_m1_resident(acc, q0.z, q0.w,
        static_cast<uint8_t>(s0_r0 >> 16), static_cast<uint8_t>(s0_r8 >> 16),
        static_cast<uint8_t>(s0_r0 >> 24), static_cast<uint8_t>(s0_r8 >> 24),
        s_x, kb + 32, lane, grp, t4);
    ptx::w4a16_mma_k32_step_m1_resident(acc, q1.x, q1.y,
        static_cast<uint8_t>(s1_r0),       static_cast<uint8_t>(s1_r8),
        static_cast<uint8_t>(s1_r0 >> 8),  static_cast<uint8_t>(s1_r8 >> 8),
        s_x, kb + 64, lane, grp, t4);
    ptx::w4a16_mma_k32_step_m1_resident(acc, q1.z, q1.w,
        static_cast<uint8_t>(s1_r0 >> 16), static_cast<uint8_t>(s1_r8 >> 16),
        static_cast<uint8_t>(s1_r0 >> 24), static_cast<uint8_t>(s1_r8 >> 24),
        s_x, kb + 96, lane, grp, t4);
    ptx::w4a16_mma_k32_step_m1_resident(acc, q2.x, q2.y,
        static_cast<uint8_t>(s2_r0),       static_cast<uint8_t>(s2_r8),
        static_cast<uint8_t>(s2_r0 >> 8),  static_cast<uint8_t>(s2_r8 >> 8),
        s_x, kb + 128, lane, grp, t4);
    ptx::w4a16_mma_k32_step_m1_resident(acc, q2.z, q2.w,
        static_cast<uint8_t>(s2_r0 >> 16), static_cast<uint8_t>(s2_r8 >> 16),
        static_cast<uint8_t>(s2_r0 >> 24), static_cast<uint8_t>(s2_r8 >> 24),
        s_x, kb + 160, lane, grp, t4);
    ptx::w4a16_mma_k32_step_m1_resident(acc, q3.x, q3.y,
        static_cast<uint8_t>(s3_r0),       static_cast<uint8_t>(s3_r8),
        static_cast<uint8_t>(s3_r0 >> 8),  static_cast<uint8_t>(s3_r8 >> 8),
        s_x, kb + 192, lane, grp, t4);
    ptx::w4a16_mma_k32_step_m1_resident(acc, q3.z, q3.w,
        static_cast<uint8_t>(s3_r0 >> 16), static_cast<uint8_t>(s3_r8 >> 16),
        static_cast<uint8_t>(s3_r0 >> 24), static_cast<uint8_t>(s3_r8 >> 24),
        s_x, kb + 224, lane, grp, t4);

    if (step == 1) {
      g0_acc = acc[0];
      g8_acc = acc[2];
      acc[0] = 0.0f; acc[1] = 0.0f; acc[2] = 0.0f; acc[3] = 0.0f;
    } else if (step == 3 && t4 == 0) {
      s_q[wid][grp]     = __fmul_rn(__fadd_rn(g0_acc, acc[0]), sc0);
      s_q[wid][grp + 8] = __fmul_rn(__fadd_rn(g8_acc, acc[2]), sc8);
    }
    q0 = nq0; q1 = nq1; q2 = nq2; q3 = nq3; sfa_lane = nsfa;
  }
  __syncthreads();

  if (wid == 0 && t4 == 0) {
    s_pair[grp]     = __fadd_rn(s_q[0][grp],     s_q[1][grp]);
    s_pair[grp + 8] = __fadd_rn(s_q[0][grp + 8], s_q[1][grp + 8]);
  }
  __syncthreads();

  if (tid == 0) {
    float4* my_slot4    = reinterpret_cast<float4*>(oproj_half + (static_cast<size_t>(rg) * 2ull + half) * 16ull);
    float4* other_slot4 = reinterpret_cast<float4*>(oproj_half + (static_cast<size_t>(rg) * 2ull + (half ^ 1)) * 16ull);
    const float4* sp4   = reinterpret_cast<const float4*>(s_pair);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float4 v = sp4[i];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
      asm volatile("st.global.cg.v4.f32 [%0], {%1,%2,%3,%4};\n"
                   :: "l"(my_slot4 + i), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
#else
      my_slot4[i] = v;
#endif
    }
    uint32_t old = 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("atom.global.acq_rel.gpu.add.u32 %0, [%1], 1;\n"
                 : "=r"(old) : "l"(oproj_arr + rg) : "memory");
#else
    old = atomicAdd(oproj_arr + rg, 1u);
#endif
    if (old == 1u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
      asm volatile("st.global.relaxed.gpu.u32 [%0], 0;\n" :: "l"(oproj_arr + rg) : "memory");
#else
      oproj_arr[rg] = 0u;
#endif
      const int row_base = rg * 16;
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float4 m = sp4[i];
        float4 o;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];\n"
                     : "=f"(o.x), "=f"(o.y), "=f"(o.z), "=f"(o.w) : "l"(other_slot4 + i) : "memory");
#else
        o = other_slot4[i];
#endif
        const float vals[4] = {
            (half == 0) ? __fadd_rn(m.x, o.x) : __fadd_rn(o.x, m.x),
            (half == 0) ? __fadd_rn(m.y, o.y) : __fadd_rn(o.y, m.y),
            (half == 0) ? __fadd_rn(m.z, o.z) : __fadd_rn(o.z, m.z),
            (half == 0) ? __fadd_rn(m.w, o.w) : __fadd_rn(o.w, m.w),
        };
        __nv_bfloat16 b_out[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int r = row_base + i * 4 + j;
          float v = vals[j];
          if constexpr (MODE == Stage3Mode::DIRECT_RESIDUAL_SUMSQ) {
            if (r < N) {
              v = __fadd_rn(glimmer_attn::bf16_to_f32(res_in[r]),
                            __bfloat162float(__float2bfloat16_rn(v)));
            }
          }
          b_out[j] = __float2bfloat16_rn(v);
        }
        if (row_base + i * 4 + 3 < N) {
          *reinterpret_cast<uint2*>(out_bf16 + row_base + i * 4) =
              *reinterpret_cast<const uint2*>(b_out);
        } else {
          #pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int r = row_base + i * 4 + j;
            if (r < N) out_bf16[r] = b_out[j];
          }
        }
      }
    }
  }
  if constexpr (USE_PDL) ptx::pdl_launch_dependents();
}

// High-SM Stage 3 O_proj BF16 fallback (M == 1, K == 4096, partial_sum_sq == nullptr, 0 ULP exact)
template <bool P6, Stage3Mode MODE, bool USE_PDL>
__global__ __launch_bounds__(128, 3)
void k_pdl_oproj_w4a16_bf16_m1_416(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    int32_t N, int32_t n_row_tiles, int32_t K, int32_t n_k128, int32_t n_k256,
    glimmer_tc::SegmentScale2Desc seg_s2, uint8_t p6_bo,
    const __nv_bfloat16* __restrict__ x_bf16,
    const __nv_bfloat16* res_in,
    __nv_bfloat16* out_bf16,
    float out_scale) {
  constexpr int WARPS = 4;
  constexpr int NTHR  = WARPS * 32;
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const float out_scale_eff = out_scale * kW4A16Power2Restore;
  const int rg = static_cast<int>(blockIdx.x);
  if (rg >= n_row_tiles) {
    if constexpr (USE_PDL) ptx::pdl_launch_dependents();
    return;
  }

  extern __shared__ __align__(16) __nv_bfloat16 s_x_bf16[];
  alignas(16) __shared__ float s_q[WARPS][16];

  if constexpr (USE_PDL) ptx::pdl_wait();

  const int K8    = K >> 3;
  const int Kpad8 = n_k256 << 5;
  const uint4* x4 = reinterpret_cast<const uint4*>(x_bf16);
  uint4* sx4      = reinterpret_cast<uint4*>(s_x_bf16);
  for (int i = tid; i < Kpad8; i += NTHR) {
    sx4[i] = (i < K8) ? __ldg(x4 + i) : make_uint4(0u, 0u, 0u, 0u);
  }
  __syncthreads();
  const uint32_t* s_x_u32 = reinterpret_cast<const uint32_t*>(s_x_bf16);

  const int q_base = rg * n_k128;
  const int s_base = rg * n_k256;
  const int r0 = rg * 16 + grp;
  const int r8 = r0 + 8;
  const float sc0 = (r0 < N) ? __fmul_rn(seg_s2.get(r0), out_scale_eff) : 0.0f;
  const float sc8 = (r8 < N) ? __fmul_rn(seg_s2.get(r8), out_scale_eff) : 0.0f;

  float g0_acc = 0.0f, g8_acc = 0.0f;
  #pragma unroll
  for (int lg = 0; lg < 2; ++lg) {
    const int k256_beg = (wid * 2 + lg) * 2;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int step = 0; step < 2; ++step) {
      const int k256   = k256_beg + step;
      const int k128_0 = k256 << 1;
      const int k128_1 = k128_0 + 1;

      uint4 q0 = make_uint4(0u, 0u, 0u, 0u), q1 = make_uint4(0u, 0u, 0u, 0u);
      uint4 q2 = make_uint4(0u, 0u, 0u, 0u), q3 = make_uint4(0u, 0u, 0u, 0u);
      glimmer_tma::ptx::ld_ef_256b_v8(
          q_tiles + static_cast<size_t>(q_base + k128_0) * 1024ull + (lane << 5), q0, q1);
      const uint4 sfa_lane = glimmer_tma::ptx::load_scale_tile_ef<P6>(s_tiles, s_base + k256, lane, bo4);
      glimmer_tma::ptx::ld_ef_256b_v8(
          q_tiles + static_cast<size_t>(q_base + k128_1) * 1024ull + (lane << 5), q2, q3);

      const uint32_t s0_r0 = __shfl_sync(0xFFFFFFFFu, sfa_lane.x, grp * 2 + 0);
      const uint32_t s0_r8 = __shfl_sync(0xFFFFFFFFu, sfa_lane.x, grp * 2 + 1);
      const uint32_t s1_r0 = __shfl_sync(0xFFFFFFFFu, sfa_lane.y, grp * 2 + 0);
      const uint32_t s1_r8 = __shfl_sync(0xFFFFFFFFu, sfa_lane.y, grp * 2 + 1);
      const uint32_t s2_r0 = __shfl_sync(0xFFFFFFFFu, sfa_lane.z, grp * 2 + 0);
      const uint32_t s2_r8 = __shfl_sync(0xFFFFFFFFu, sfa_lane.z, grp * 2 + 1);
      const uint32_t s3_r0 = __shfl_sync(0xFFFFFFFFu, sfa_lane.w, grp * 2 + 0);
      const uint32_t s3_r8 = __shfl_sync(0xFFFFFFFFu, sfa_lane.w, grp * 2 + 1);

      const uint32_t* sx0 = s_x_u32 + k128_0 * 64;
      ptx::w4a16_lop3_mma_k32_m1_resident_bf16(acc, q0.x, q0.y,
          static_cast<uint8_t>(s0_r0),       static_cast<uint8_t>(s0_r8),
          static_cast<uint8_t>(s0_r0 >> 8),  static_cast<uint8_t>(s0_r8 >> 8),
          sx0 + 0, lane, grp, t4);
      ptx::w4a16_lop3_mma_k32_m1_resident_bf16(acc, q0.z, q0.w,
          static_cast<uint8_t>(s0_r0 >> 16), static_cast<uint8_t>(s0_r8 >> 16),
          static_cast<uint8_t>(s0_r0 >> 24), static_cast<uint8_t>(s0_r8 >> 24),
          sx0 + 16, lane, grp, t4);
      ptx::w4a16_lop3_mma_k32_m1_resident_bf16(acc, q1.x, q1.y,
          static_cast<uint8_t>(s1_r0),       static_cast<uint8_t>(s1_r8),
          static_cast<uint8_t>(s1_r0 >> 8),  static_cast<uint8_t>(s1_r8 >> 8),
          sx0 + 32, lane, grp, t4);
      ptx::w4a16_lop3_mma_k32_m1_resident_bf16(acc, q1.z, q1.w,
          static_cast<uint8_t>(s1_r0 >> 16), static_cast<uint8_t>(s1_r8 >> 16),
          static_cast<uint8_t>(s1_r0 >> 24), static_cast<uint8_t>(s1_r8 >> 24),
          sx0 + 48, lane, grp, t4);
      const uint32_t* sx1 = s_x_u32 + k128_1 * 64;
      ptx::w4a16_lop3_mma_k32_m1_resident_bf16(acc, q2.x, q2.y,
          static_cast<uint8_t>(s2_r0),       static_cast<uint8_t>(s2_r8),
          static_cast<uint8_t>(s2_r0 >> 8),  static_cast<uint8_t>(s2_r8 >> 8),
          sx1 + 0, lane, grp, t4);
      ptx::w4a16_lop3_mma_k32_m1_resident_bf16(acc, q2.z, q2.w,
          static_cast<uint8_t>(s2_r0 >> 16), static_cast<uint8_t>(s2_r8 >> 16),
          static_cast<uint8_t>(s2_r0 >> 24), static_cast<uint8_t>(s2_r8 >> 24),
          sx1 + 16, lane, grp, t4);
      ptx::w4a16_lop3_mma_k32_m1_resident_bf16(acc, q3.x, q3.y,
          static_cast<uint8_t>(s3_r0),       static_cast<uint8_t>(s3_r8),
          static_cast<uint8_t>(s3_r0 >> 8),  static_cast<uint8_t>(s3_r8 >> 8),
          sx1 + 32, lane, grp, t4);
      ptx::w4a16_lop3_mma_k32_m1_resident_bf16(acc, q3.z, q3.w,
          static_cast<uint8_t>(s3_r0 >> 16), static_cast<uint8_t>(s3_r8 >> 16),
          static_cast<uint8_t>(s3_r0 >> 24), static_cast<uint8_t>(s3_r8 >> 24),
          sx1 + 48, lane, grp, t4);
    }
    if (lg == 0) {
      g0_acc = acc[0];
      g8_acc = acc[2];
    } else if (t4 == 0) {
      s_q[wid][grp]     = __fmul_rn(__fadd_rn(g0_acc, acc[0]), sc0);
      s_q[wid][grp + 8] = __fmul_rn(__fadd_rn(g8_acc, acc[2]), sc8);
    }
  }
  __syncthreads();

  if (wid == 0 && t4 == 0) {
    if (r0 < N) {
      float v0 = __fadd_rn(__fadd_rn(s_q[0][grp], s_q[1][grp]),
                           __fadd_rn(s_q[2][grp], s_q[3][grp]));
      if constexpr (MODE == Stage3Mode::DIRECT_RESIDUAL_SUMSQ) {
        v0 = __fadd_rn(glimmer_attn::bf16_to_f32(res_in[r0]),
                       __bfloat162float(__float2bfloat16_rn(v0)));
      }
      out_bf16[r0] = __float2bfloat16_rn(v0);
    }
    if (r8 < N) {
      float v8 = __fadd_rn(__fadd_rn(s_q[0][grp + 8], s_q[1][grp + 8]),
                           __fadd_rn(s_q[2][grp + 8], s_q[3][grp + 8]));
      if constexpr (MODE == Stage3Mode::DIRECT_RESIDUAL_SUMSQ) {
        v8 = __fadd_rn(glimmer_attn::bf16_to_f32(res_in[r8]),
                       __bfloat162float(__float2bfloat16_rn(v8)));
      }
      out_bf16[r8] = __float2bfloat16_rn(v8);
    }
  }
  if constexpr (USE_PDL) ptx::pdl_launch_dependents();
}

// Stage 3 O_proj (M == 1, W4A16 FP16-HMMA):
//   - Canonical 8x512 (K=4096, Q=4) / 4x512 (K=2048, Q=2) / 2x512 (K=1024, Q=1)
//     balanced pairwise tree ((R0+R1)+(R2+R3)) -> 0 ULP across TP=1/2/4!
//   - Resident x_f16[n_k256*256] (8 KiB SMEM for K=4096, 0-padded for K % 256 != 0)
template <bool P6, Stage3Mode MODE, bool USE_PDL>
__global__ __launch_bounds__(128, 2)
void k_pdl_oproj_w4a16_res_sumsq_m1(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    int32_t N, int32_t n_row_tiles, int32_t K, int32_t n_k128, int32_t n_k256,
    glimmer_tc::SegmentScale2Desc seg_s2, uint8_t p6_bo,
    const __half* __restrict__ x_f16,
    const __nv_bfloat16* res_in,
    __nv_bfloat16* out_bf16,
    float* __restrict__ partial_sum_sq,
    float out_scale) {
  constexpr int WARPS = 4;
  constexpr int NTHR  = WARPS * 32;
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const int n_chunks = (n_row_tiles + WARPS - 1) / WARPS;  // 104 for N=6656

  // Dynamic SMEM: s_x[n_k256*256] (K=4096 -> 8,192 B) + 784 B static (tree + sum_sq)
  extern __shared__ __align__(16) __half s_x[];
  alignas(16) __shared__ float s_tree[3][WARPS][16];
  __shared__ float s_w16[4];

  if constexpr (USE_PDL) ptx::pdl_wait();

  const int K8    = K >> 3;
  const int Kpad8 = n_k256 << 5;
  const uint4* x4 = reinterpret_cast<const uint4*>(x_f16);
  uint4* sx4      = reinterpret_cast<uint4*>(s_x);
  for (int i = tid; i < Kpad8; i += NTHR) {
    sx4[i] = (i < K8) ? __ldg(x4 + i) : make_uint4(0u, 0u, 0u, 0u);
  }
  __syncthreads();

  // Canonical O_proj balanced pairwise tree geometry (8x512 / 4x512 / 2x512)
  int n_quad = 1, g_per_q = 1, k256_per_g = n_k256;
  if (n_k128 == 32 && n_k256 == 16)      { n_quad = 4; g_per_q = 2; k256_per_g = 2; }
  else if (n_k128 == 16 && n_k256 == 8)  { n_quad = 2; g_per_q = 2; k256_per_g = 2; }
  else if (n_k128 == 8  && n_k256 == 4)  { n_quad = 1; g_per_q = 2; k256_per_g = 2; }

  const int ng0 = static_cast<int>(blockIdx.x);
  for (int ng = ng0; ng < n_chunks; ng += static_cast<int>(gridDim.x)) {
    const int rg      = ng * WARPS + wid;
    const int next_ng = ng + static_cast<int>(gridDim.x);
    const bool rg_valid = (rg < n_row_tiles);
    const int q_base  = rg * n_k128;
    const int s_base  = rg * n_k256;
    const int r0 = rg * 16 + grp;
    const int r8 = r0 + 8;
    const float sc0 = (rg_valid && r0 < N) ? __fmul_rn(seg_s2.get(r0), out_scale) : 0.0f;
    const float sc8 = (rg_valid && r8 < N) ? __fmul_rn(seg_s2.get(r8), out_scale) : 0.0f;

    float y0_final = 0.0f, y8_final = 0.0f;
    if (rg_valid) {
      for (int q = 0; q < n_quad; ++q) {
        for (int lg = 0; lg < g_per_q; ++lg) {
          const int k256_beg = (q * g_per_q + lg) * k256_per_g;
          const int k256_end = k256_beg + k256_per_g;
          float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

          for (int k256 = k256_beg; k256 < k256_end; ++k256) {
            const int k128_0 = k256 << 1;
            const int k128_1 = k128_0 + 1;
            const bool has_1 = (k128_1 < n_k128);

            uint4 q0 = make_uint4(0u, 0u, 0u, 0u), q1 = make_uint4(0u, 0u, 0u, 0u);
            uint4 q2 = make_uint4(0u, 0u, 0u, 0u), q3 = make_uint4(0u, 0u, 0u, 0u);
            glimmer_tma::ptx::ld_ef_256b_v8(
                q_tiles + static_cast<size_t>(q_base + k128_0) * 1024ull + (lane << 5), q0, q1);
            const uint4 sfa_lane = glimmer_tma::ptx::load_scale_tile_ef<P6>(s_tiles, s_base + k256, lane, bo4);
            if (has_1) {
              glimmer_tma::ptx::ld_ef_256b_v8(
                  q_tiles + static_cast<size_t>(q_base + k128_1) * 1024ull + (lane << 5), q2, q3);
            }

            const uint32_t s0_r0 = __shfl_sync(0xFFFFFFFFu, sfa_lane.x, grp * 2 + 0);
            const uint32_t s0_r8 = __shfl_sync(0xFFFFFFFFu, sfa_lane.x, grp * 2 + 1);
            const uint32_t s1_r0 = __shfl_sync(0xFFFFFFFFu, sfa_lane.y, grp * 2 + 0);
            const uint32_t s1_r8 = __shfl_sync(0xFFFFFFFFu, sfa_lane.y, grp * 2 + 1);
            const uint32_t s2_r0 = __shfl_sync(0xFFFFFFFFu, sfa_lane.z, grp * 2 + 0);
            const uint32_t s2_r8 = __shfl_sync(0xFFFFFFFFu, sfa_lane.z, grp * 2 + 1);
            const uint32_t s3_r0 = __shfl_sync(0xFFFFFFFFu, sfa_lane.w, grp * 2 + 0);
            const uint32_t s3_r8 = __shfl_sync(0xFFFFFFFFu, sfa_lane.w, grp * 2 + 1);

            const int kb = k256 << 8;
            ptx::w4a16_mma_k32_step_m1_resident(acc, q0.x, q0.y,
                static_cast<uint8_t>(s0_r0),       static_cast<uint8_t>(s0_r8),
                static_cast<uint8_t>(s0_r0 >> 8),  static_cast<uint8_t>(s0_r8 >> 8),
                s_x, kb + 0, lane, grp, t4);
            ptx::w4a16_mma_k32_step_m1_resident(acc, q0.z, q0.w,
                static_cast<uint8_t>(s0_r0 >> 16), static_cast<uint8_t>(s0_r8 >> 16),
                static_cast<uint8_t>(s0_r0 >> 24), static_cast<uint8_t>(s0_r8 >> 24),
                s_x, kb + 32, lane, grp, t4);
            ptx::w4a16_mma_k32_step_m1_resident(acc, q1.x, q1.y,
                static_cast<uint8_t>(s1_r0),       static_cast<uint8_t>(s1_r8),
                static_cast<uint8_t>(s1_r0 >> 8),  static_cast<uint8_t>(s1_r8 >> 8),
                s_x, kb + 64, lane, grp, t4);
            ptx::w4a16_mma_k32_step_m1_resident(acc, q1.z, q1.w,
                static_cast<uint8_t>(s1_r0 >> 16), static_cast<uint8_t>(s1_r8 >> 16),
                static_cast<uint8_t>(s1_r0 >> 24), static_cast<uint8_t>(s1_r8 >> 24),
                s_x, kb + 96, lane, grp, t4);

            if (has_1) {
              ptx::w4a16_mma_k32_step_m1_resident(acc, q2.x, q2.y,
                  static_cast<uint8_t>(s2_r0),       static_cast<uint8_t>(s2_r8),
                  static_cast<uint8_t>(s2_r0 >> 8),  static_cast<uint8_t>(s2_r8 >> 8),
                  s_x, kb + 128, lane, grp, t4);
              ptx::w4a16_mma_k32_step_m1_resident(acc, q2.z, q2.w,
                  static_cast<uint8_t>(s2_r0 >> 16), static_cast<uint8_t>(s2_r8 >> 16),
                  static_cast<uint8_t>(s2_r0 >> 24), static_cast<uint8_t>(s2_r8 >> 24),
                  s_x, kb + 160, lane, grp, t4);
              ptx::w4a16_mma_k32_step_m1_resident(acc, q3.x, q3.y,
                  static_cast<uint8_t>(s3_r0),       static_cast<uint8_t>(s3_r8),
                  static_cast<uint8_t>(s3_r0 >> 8),  static_cast<uint8_t>(s3_r8 >> 8),
                  s_x, kb + 192, lane, grp, t4);
              ptx::w4a16_mma_k32_step_m1_resident(acc, q3.z, q3.w,
                  static_cast<uint8_t>(s3_r0 >> 16), static_cast<uint8_t>(s3_r8 >> 16),
                  static_cast<uint8_t>(s3_r0 >> 24), static_cast<uint8_t>(s3_r8 >> 24),
                  s_x, kb + 224, lane, grp, t4);
            }
          }

          if (t4 == 0) {
            if (g_per_q == 1) {
              y0_final = __fmul_rn(acc[0], sc0);
              y8_final = __fmul_rn(acc[2], sc8);
            } else if (lg == 0) {
              s_tree[0][wid][grp]     = acc[0];
              s_tree[0][wid][grp + 8] = acc[2];
            } else {
              const float r_q0 = __fmul_rn(__fadd_rn(s_tree[0][wid][grp],     acc[0]), sc0);
              const float r_q8 = __fmul_rn(__fadd_rn(s_tree[0][wid][grp + 8], acc[2]), sc8);
              if (n_quad == 1) {
                y0_final = r_q0;
                y8_final = r_q8;
              } else if (q == 0) {
                s_tree[1][wid][grp]     = r_q0;
                s_tree[1][wid][grp + 8] = r_q8;
              } else if (q == 1) {
                const float s01_0 = __fadd_rn(s_tree[1][wid][grp],     r_q0);
                const float s01_8 = __fadd_rn(s_tree[1][wid][grp + 8], r_q8);
                if (n_quad == 2) { y0_final = s01_0; y8_final = s01_8; }
                else { s_tree[1][wid][grp] = s01_0; s_tree[1][wid][grp + 8] = s01_8; }
              } else if (q == 2) {
                s_tree[2][wid][grp]     = r_q0;
                s_tree[2][wid][grp + 8] = r_q8;
              } else {
                y0_final = __fadd_rn(s_tree[1][wid][grp],     __fadd_rn(s_tree[2][wid][grp],     r_q0));
                y8_final = __fadd_rn(s_tree[1][wid][grp + 8], __fadd_rn(s_tree[2][wid][grp + 8], r_q8));
              }
            }
          }
        }
      }
    }

    // Fused epilogue: Residual Add (aliasing-safe!) + optional Canonical 6-Level Chunk-64 sum_sq!
    const bool want_sumsq = (partial_sum_sq != nullptr);
    float sq0 = 0.0f, sq8 = 0.0f;
    if (rg_valid && t4 == 0) {
      if (r0 < N) {
        float v0 = y0_final;
        if constexpr (MODE == Stage3Mode::DIRECT_RESIDUAL_SUMSQ) {
          v0 = __fadd_rn(glimmer_attn::bf16_to_f32(res_in[r0]),
                         __bfloat162float(__float2bfloat16_rn(v0)));
        }
        const __nv_bfloat16 b0 = __float2bfloat16_rn(v0);
        out_bf16[r0] = b0;
        if (want_sumsq) {
          const float rf0 = __bfloat162float(b0);
          sq0 = __fmul_rn(rf0, rf0);
        }
      }
      if (r8 < N) {
        float v8 = y8_final;
        if constexpr (MODE == Stage3Mode::DIRECT_RESIDUAL_SUMSQ) {
          v8 = __fadd_rn(glimmer_attn::bf16_to_f32(res_in[r8]),
                         __bfloat162float(__float2bfloat16_rn(v8)));
        }
        const __nv_bfloat16 b8 = __float2bfloat16_rn(v8);
        out_bf16[r8] = b8;
        if (want_sumsq) {
          const float rf8 = __bfloat162float(b8);
          sq8 = __fmul_rn(rf8, rf8);
        }
      }
    }
    if (want_sumsq) {
      const float s16 = ptx::warp_chunk16_pairwise_sum(sq0, sq8);
      if (lane == 0) s_w16[wid] = s16;
      __syncthreads();
      if (tid == 0) {
        const float c64 = __fadd_rn(__fadd_rn(s_w16[0], s_w16[1]), __fadd_rn(s_w16[2], s_w16[3]));
        partial_sum_sq[ng] = c64;
      }
      if (next_ng < n_chunks) __syncthreads();
    }
  }

  if constexpr (USE_PDL) ptx::pdl_launch_dependents();
}

// Stage 3 O_proj (M >= 2, W4A16 FP16-HMMA, NT=1/2/4 -> 1x weight read up to M=32!):
//   - Canonical 8x512 (K=4096) / 4x512 (K=2048) / 2x512 (K=1024) balanced pairwise tree!
//   - Dynamic SMEM `s_tree` (6/12/24 KiB) + static `s_b` (8/16/32 KiB) <= 56.5 KiB << 99 KiB!
template <int NT, bool P6, Stage3Mode MODE, bool USE_PDL>
__global__ __launch_bounds__(128, (NT <= 2 ? 2 : 1))
void k_pdl_oproj_w4a16_res_sumsq_mb(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    int32_t N, int32_t n_row_tiles, int32_t K, int32_t n_k128, int32_t n_k256,
    glimmer_tc::SegmentScale2Desc seg_s2, uint8_t p6_bo,
    const __half* __restrict__ x_f16, int32_t M,
    const __nv_bfloat16* res_in,
    __nv_bfloat16* out_bf16,
    float* __restrict__ partial_sum_sq,
    float out_scale) {
  constexpr int WARPS  = 4;
  constexpr int M_TILE = NT * 8;
  constexpr int NTHR   = WARPS * 32;
  const int tid    = static_cast<int>(threadIdx.x);
  const int wid    = tid >> 5;
  const int lane   = tid & 31;
  const int grp    = lane >> 2;
  const int t4     = lane & 3;
  const int m_base = static_cast<int>(blockIdx.y) * M_TILE;
  if (m_base >= M) {
    if constexpr (USE_PDL) ptx::pdl_launch_dependents();
    return;
  }
  const int rem = min(M_TILE, M - m_base);
  const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const int K8 = K >> 3;
  const int n_chunks = (n_row_tiles + WARPS - 1) / WARPS;

  alignas(16) __shared__ __half s_b[2][M_TILE][256];
  alignas(16) __shared__ float  s_ss[M_TILE][4];
  // Dynamic SMEM: s_tree[3][WARPS][NT][4][32] -> 0 bank conflicts, 0 extra registers!
  extern __shared__ __align__(16) float s_tree_flat[];
  auto tree_at = [&](int slot, int t, int c) -> float& {
    return s_tree_flat[((((slot * WARPS + wid) * NT + t) * 4 + c) * 32) + lane];
  };

  if constexpr (USE_PDL) ptx::pdl_wait();

  const __half* x_base = x_f16 + static_cast<size_t>(m_base) * K;
  auto load_b_stage = [&](int stage, int k256) {
    const int k8_base = k256 << 5;
    for (int idx = tid; idx < M_TILE * 32; idx += NTHR) {
      const int tm = idx >> 5;
      const int c  = idx & 31;
      const int sw = c ^ (tm & 7);
      uint4* dst = reinterpret_cast<uint4*>(s_b[stage][tm]) + sw;
      if (tm < rem && (k8_base + c) < K8) {
        glimmer_tma::ptx::cp_async_cg_16(
            dst, reinterpret_cast<const uint4*>(x_base + static_cast<size_t>(tm) * K) + k8_base + c);
      } else {
        *dst = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    glimmer_tma::ptx::cp_async_commit();
  };

  int n_quad = 1, g_per_q = 1, k256_per_g = n_k256;
  if (n_k128 == 32 && n_k256 == 16)      { n_quad = 4; g_per_q = 2; k256_per_g = 2; }
  else if (n_k128 == 16 && n_k256 == 8)  { n_quad = 2; g_per_q = 2; k256_per_g = 2; }
  else if (n_k128 == 8  && n_k256 == 4)  { n_quad = 1; g_per_q = 2; k256_per_g = 2; }

  const int ng0 = static_cast<int>(blockIdx.x);
  for (int ng = ng0; ng < n_chunks; ng += static_cast<int>(gridDim.x)) {
    const int rg      = ng * WARPS + wid;
    const int next_ng = ng + static_cast<int>(gridDim.x);
    const bool rg_valid = (rg < n_row_tiles);
    const int q_base  = rg * n_k128;
    const int s_base  = rg * n_k256;
    const int r0 = rg * 16 + grp;
    const int r8 = r0 + 8;
    const float sc0 = (rg_valid && r0 < N) ? __fmul_rn(seg_s2.get(r0), out_scale) : 0.0f;
    const float sc8 = (rg_valid && r8 < N) ? __fmul_rn(seg_s2.get(r8), out_scale) : 0.0f;

    float acc[NT][4];
    int cur_st = 0;
    if (n_k256 > 0) load_b_stage(0, 0);

    for (int q = 0; q < n_quad; ++q) {
      for (int lg = 0; lg < g_per_q; ++lg) {
        const int k256_beg = (q * g_per_q + lg) * k256_per_g;
        const int k256_end = k256_beg + k256_per_g;

#pragma unroll
        for (int t = 0; t < NT; ++t) {
          acc[t][0] = 0.0f; acc[t][1] = 0.0f; acc[t][2] = 0.0f; acc[t][3] = 0.0f;
        }

        for (int k256 = k256_beg; k256 < k256_end; ++k256) {
          const int st = cur_st;
          const bool has_next_k = (k256 + 1 < n_k256);
          if (has_next_k) {
            load_b_stage(st ^ 1, k256 + 1);
            glimmer_tma::ptx::cp_async_wait<1>();
          } else {
            glimmer_tma::ptx::cp_async_wait<0>();
          }
          __syncthreads();

          if (rg_valid) {
            const int k128_0 = k256 << 1;
            const int k128_1 = k128_0 + 1;
            const bool has_1 = (k128_1 < n_k128);

            uint4 q0 = make_uint4(0u, 0u, 0u, 0u), q1 = make_uint4(0u, 0u, 0u, 0u);
            uint4 q2 = make_uint4(0u, 0u, 0u, 0u), q3 = make_uint4(0u, 0u, 0u, 0u);
            glimmer_tma::ptx::ld_ef_256b_v8(
                q_tiles + static_cast<size_t>(q_base + k128_0) * 1024ull + (lane << 5), q0, q1);
            const uint4 sfa_lane = glimmer_tma::ptx::load_scale_tile_ef<P6>(s_tiles, s_base + k256, lane, bo4);
            if (has_1) {
              glimmer_tma::ptx::ld_ef_256b_v8(
                  q_tiles + static_cast<size_t>(q_base + k128_1) * 1024ull + (lane << 5), q2, q3);
            }

            const uint32_t s0_r0 = __shfl_sync(0xFFFFFFFFu, sfa_lane.x, grp * 2 + 0);
            const uint32_t s0_r8 = __shfl_sync(0xFFFFFFFFu, sfa_lane.x, grp * 2 + 1);
            const uint32_t s1_r0 = __shfl_sync(0xFFFFFFFFu, sfa_lane.y, grp * 2 + 0);
            const uint32_t s1_r8 = __shfl_sync(0xFFFFFFFFu, sfa_lane.y, grp * 2 + 1);
            const uint32_t s2_r0 = __shfl_sync(0xFFFFFFFFu, sfa_lane.z, grp * 2 + 0);
            const uint32_t s2_r8 = __shfl_sync(0xFFFFFFFFu, sfa_lane.z, grp * 2 + 1);
            const uint32_t s3_r0 = __shfl_sync(0xFFFFFFFFu, sfa_lane.w, grp * 2 + 0);
            const uint32_t s3_r8 = __shfl_sync(0xFFFFFFFFu, sfa_lane.w, grp * 2 + 1);

            glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q0.x, q0.y,
                static_cast<uint8_t>(s0_r0),       static_cast<uint8_t>(s0_r8),
                static_cast<uint8_t>(s0_r0 >> 8),  static_cast<uint8_t>(s0_r8 >> 8),
                s_b[st], 0, lane, grp, t4);
            glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q0.z, q0.w,
                static_cast<uint8_t>(s0_r0 >> 16), static_cast<uint8_t>(s0_r8 >> 16),
                static_cast<uint8_t>(s0_r0 >> 24), static_cast<uint8_t>(s0_r8 >> 24),
                s_b[st], 1, lane, grp, t4);
            glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q1.x, q1.y,
                static_cast<uint8_t>(s1_r0),       static_cast<uint8_t>(s1_r8),
                static_cast<uint8_t>(s1_r0 >> 8),  static_cast<uint8_t>(s1_r8 >> 8),
                s_b[st], 2, lane, grp, t4);
            glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q1.z, q1.w,
                static_cast<uint8_t>(s1_r0 >> 16), static_cast<uint8_t>(s1_r8 >> 16),
                static_cast<uint8_t>(s1_r0 >> 24), static_cast<uint8_t>(s1_r8 >> 24),
                s_b[st], 3, lane, grp, t4);

            if (has_1) {
              glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q2.x, q2.y,
                  static_cast<uint8_t>(s2_r0),       static_cast<uint8_t>(s2_r8),
                  static_cast<uint8_t>(s2_r0 >> 8),  static_cast<uint8_t>(s2_r8 >> 8),
                  s_b[st], 4, lane, grp, t4);
              glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q2.z, q2.w,
                  static_cast<uint8_t>(s2_r0 >> 16), static_cast<uint8_t>(s2_r8 >> 16),
                  static_cast<uint8_t>(s2_r0 >> 24), static_cast<uint8_t>(s2_r8 >> 24),
                  s_b[st], 5, lane, grp, t4);
              glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q3.x, q3.y,
                  static_cast<uint8_t>(s3_r0),       static_cast<uint8_t>(s3_r8),
                  static_cast<uint8_t>(s3_r0 >> 8),  static_cast<uint8_t>(s3_r8 >> 8),
                  s_b[st], 6, lane, grp, t4);
              glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q3.z, q3.w,
                  static_cast<uint8_t>(s3_r0 >> 16), static_cast<uint8_t>(s3_r8 >> 16),
                  static_cast<uint8_t>(s3_r0 >> 24), static_cast<uint8_t>(s3_r8 >> 24),
                  s_b[st], 7, lane, grp, t4);
            }
          }
          cur_st ^= 1;
          if (has_next_k) __syncthreads();
        }

        if (rg_valid) {
#pragma unroll
          for (int t = 0; t < NT; ++t) {
            const float scs[4] = {sc0, sc0, sc8, sc8};
#pragma unroll
            for (int c = 0; c < 4; ++c) {
              if (g_per_q == 1) {
                acc[t][c] = __fmul_rn(acc[t][c], scs[c]);
              } else if (lg == 0) {
                tree_at(0, t, c) = acc[t][c];
              } else {
                const float r_q = __fmul_rn(__fadd_rn(tree_at(0, t, c), acc[t][c]), scs[c]);
                if (n_quad == 1) {
                  acc[t][c] = r_q;
                } else if (q == 0) {
                  tree_at(1, t, c) = r_q;
                } else if (q == 1) {
                  const float s01 = __fadd_rn(tree_at(1, t, c), r_q);
                  if (n_quad == 2) acc[t][c] = s01;
                  else             tree_at(1, t, c) = s01;
                } else if (q == 2) {
                  tree_at(2, t, c) = r_q;
                } else {
                  acc[t][c] = __fadd_rn(tree_at(1, t, c), __fadd_rn(tree_at(2, t, c), r_q));
                }
              }
            }
          }
        }
      }
    }

    // Fused epilogue: Residual Add (aliasing-safe!) + optional Exact 6-Level Chunk-64 sum_sq!
    const bool want_sumsq = (partial_sum_sq != nullptr);
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int tok0 = (t << 3) + (t4 << 1);
      const int tok1 = tok0 + 1;

      float sq0_t0 = 0.0f, sq8_t0 = 0.0f;
      if (tok0 < rem && rg_valid) {
        const size_t row_off = static_cast<size_t>(m_base + tok0) * N;
        if (r0 < N) {
          float v = acc[t][0];
          if constexpr (MODE == Stage3Mode::DIRECT_RESIDUAL_SUMSQ) {
            v = __fadd_rn(glimmer_attn::bf16_to_f32(res_in[row_off + r0]),
                          __bfloat162float(__float2bfloat16_rn(v)));
          }
          const __nv_bfloat16 bf = __float2bfloat16_rn(v);
          out_bf16[row_off + r0] = bf;
          if (want_sumsq) {
            const float rf = __bfloat162float(bf);
            sq0_t0 = __fmul_rn(rf, rf);
          }
        }
        if (r8 < N) {
          float v = acc[t][2];
          if constexpr (MODE == Stage3Mode::DIRECT_RESIDUAL_SUMSQ) {
            v = __fadd_rn(glimmer_attn::bf16_to_f32(res_in[row_off + r8]),
                          __bfloat162float(__float2bfloat16_rn(v)));
          }
          const __nv_bfloat16 bf = __float2bfloat16_rn(v);
          out_bf16[row_off + r8] = bf;
          if (want_sumsq) {
            const float rf = __bfloat162float(bf);
            sq8_t0 = __fmul_rn(rf, rf);
          }
        }
      }
      if (want_sumsq) {
        const float s16_t0 = ptx::warp_chunk16_pairwise_sum(sq0_t0, sq8_t0);
        if (grp == 0 && tok0 < rem) s_ss[tok0][wid] = s16_t0;
      }

      float sq0_t1 = 0.0f, sq8_t1 = 0.0f;
      if (tok1 < rem && rg_valid) {
        const size_t row_off = static_cast<size_t>(m_base + tok1) * N;
        if (r0 < N) {
          float v = acc[t][1];
          if constexpr (MODE == Stage3Mode::DIRECT_RESIDUAL_SUMSQ) {
            v = __fadd_rn(glimmer_attn::bf16_to_f32(res_in[row_off + r0]),
                          __bfloat162float(__float2bfloat16_rn(v)));
          }
          const __nv_bfloat16 bf = __float2bfloat16_rn(v);
          out_bf16[row_off + r0] = bf;
          if (want_sumsq) {
            const float rf = __bfloat162float(bf);
            sq0_t1 = __fmul_rn(rf, rf);
          }
        }
        if (r8 < N) {
          float v = acc[t][3];
          if constexpr (MODE == Stage3Mode::DIRECT_RESIDUAL_SUMSQ) {
            v = __fadd_rn(glimmer_attn::bf16_to_f32(res_in[row_off + r8]),
                          __bfloat162float(__float2bfloat16_rn(v)));
          }
          const __nv_bfloat16 bf = __float2bfloat16_rn(v);
          out_bf16[row_off + r8] = bf;
          if (want_sumsq) {
            const float rf = __bfloat162float(bf);
            sq8_t1 = __fmul_rn(rf, rf);
          }
        }
      }
      if (want_sumsq) {
        const float s16_t1 = ptx::warp_chunk16_pairwise_sum(sq0_t1, sq8_t1);
        if (grp == 0 && tok1 < rem) s_ss[tok1][wid] = s16_t1;
      }
    }

    if (want_sumsq) {
      __syncthreads();
      if (tid < rem) {
        const float c64 = __fadd_rn(
            __fadd_rn(s_ss[tid][0], s_ss[tid][1]),
            __fadd_rn(s_ss[tid][2], s_ss[tid][3]));
        partial_sum_sq[static_cast<size_t>(m_base + tid) * n_chunks + ng] = c64;
      }
    }
    if (next_ng < n_chunks) __syncthreads();
  }

  if constexpr (USE_PDL) ptx::pdl_launch_dependents();
}

// Stage 3 O_proj (Stream-K-Exact W4A16-BF16 HMMA, M == 1):
//   - Bit-exact 0 ULP match with `glimmer_streamk::gemm_streamk_w4a16` (8x512 / 4x512 / 2x512)
//     AND TP=1/2/4 pairwise AllReduce! Consumes BF16 `attn_out` directly (no FP16 clamp!).
template <bool P6, Stage3Mode MODE, bool USE_PDL>
__global__ __launch_bounds__(128, 2)
void k_pdl_oproj_w4a16_bf16_res_sumsq_m1(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    int32_t N, int32_t n_row_tiles, int32_t K, int32_t n_k128, int32_t n_k256,
    glimmer_tc::SegmentScale2Desc seg_s2, uint8_t p6_bo,
    const __nv_bfloat16* __restrict__ x_bf16,
    const __nv_bfloat16* res_in,
    __nv_bfloat16* out_bf16,
    float* __restrict__ partial_sum_sq,
    float out_scale) {
  constexpr int WARPS = 4;
  constexpr int NTHR  = WARPS * 32;
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const int n_chunks = (n_row_tiles + WARPS - 1) / WARPS;
  const float out_scale_eff = out_scale * kW4A16Power2Restore;

  extern __shared__ __align__(16) __nv_bfloat16 s_x_bf16[];
  alignas(16) __shared__ float s_tree[3][WARPS][16];
  __shared__ float s_w16[4];

  if constexpr (USE_PDL) ptx::pdl_wait();

  const int K8    = K >> 3;
  const int Kpad8 = n_k256 << 5;
  const uint4* x4 = reinterpret_cast<const uint4*>(x_bf16);
  uint4* sx4      = reinterpret_cast<uint4*>(s_x_bf16);
  for (int i = tid; i < Kpad8; i += NTHR) {
    sx4[i] = (i < K8) ? __ldg(x4 + i) : make_uint4(0u, 0u, 0u, 0u);
  }
  __syncthreads();
  const uint32_t* s_x_u32 = reinterpret_cast<const uint32_t*>(s_x_bf16);

  int n_quad = 1, g_per_q = 1, k256_per_g = n_k256;
  if (n_k128 == 32 && n_k256 == 16)      { n_quad = 4; g_per_q = 2; k256_per_g = 2; }
  else if (n_k128 == 16 && n_k256 == 8)  { n_quad = 2; g_per_q = 2; k256_per_g = 2; }
  else if (n_k128 == 8  && n_k256 == 4)  { n_quad = 1; g_per_q = 2; k256_per_g = 2; }

  const int ng0 = static_cast<int>(blockIdx.x);
  for (int ng = ng0; ng < n_chunks; ng += static_cast<int>(gridDim.x)) {
    const int rg      = ng * WARPS + wid;
    const int next_ng = ng + static_cast<int>(gridDim.x);
    const bool rg_valid = (rg < n_row_tiles);
    const int q_base  = rg * n_k128;
    const int s_base  = rg * n_k256;
    const int r0 = rg * 16 + grp;
    const int r8 = r0 + 8;
    const float sc0 = (rg_valid && r0 < N) ? __fmul_rn(seg_s2.get(r0), out_scale_eff) : 0.0f;
    const float sc8 = (rg_valid && r8 < N) ? __fmul_rn(seg_s2.get(r8), out_scale_eff) : 0.0f;

    float y0_final = 0.0f, y8_final = 0.0f;
    if (rg_valid) {
      for (int q = 0; q < n_quad; ++q) {
        for (int lg = 0; lg < g_per_q; ++lg) {
          const int k256_beg = (q * g_per_q + lg) * k256_per_g;
          const int k256_end = k256_beg + k256_per_g;
          float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

          for (int k256 = k256_beg; k256 < k256_end; ++k256) {
            const int k128_0 = k256 << 1;
            const int k128_1 = k128_0 + 1;
            const bool has_1 = (k128_1 < n_k128);

            uint4 q0 = make_uint4(0u, 0u, 0u, 0u), q1 = make_uint4(0u, 0u, 0u, 0u);
            uint4 q2 = make_uint4(0u, 0u, 0u, 0u), q3 = make_uint4(0u, 0u, 0u, 0u);
            glimmer_tma::ptx::ld_ef_256b_v8(
                q_tiles + static_cast<size_t>(q_base + k128_0) * 1024ull + (lane << 5), q0, q1);
            const uint4 sfa_lane = glimmer_tma::ptx::load_scale_tile_ef<P6>(s_tiles, s_base + k256, lane, bo4);
            if (has_1) {
              glimmer_tma::ptx::ld_ef_256b_v8(
                  q_tiles + static_cast<size_t>(q_base + k128_1) * 1024ull + (lane << 5), q2, q3);
            }

            const uint32_t s0_r0 = __shfl_sync(0xFFFFFFFFu, sfa_lane.x, grp * 2 + 0);
            const uint32_t s0_r8 = __shfl_sync(0xFFFFFFFFu, sfa_lane.x, grp * 2 + 1);
            const uint32_t s1_r0 = __shfl_sync(0xFFFFFFFFu, sfa_lane.y, grp * 2 + 0);
            const uint32_t s1_r8 = __shfl_sync(0xFFFFFFFFu, sfa_lane.y, grp * 2 + 1);
            const uint32_t s2_r0 = __shfl_sync(0xFFFFFFFFu, sfa_lane.z, grp * 2 + 0);
            const uint32_t s2_r8 = __shfl_sync(0xFFFFFFFFu, sfa_lane.z, grp * 2 + 1);
            const uint32_t s3_r0 = __shfl_sync(0xFFFFFFFFu, sfa_lane.w, grp * 2 + 0);
            const uint32_t s3_r8 = __shfl_sync(0xFFFFFFFFu, sfa_lane.w, grp * 2 + 1);

            const uint32_t* sx0 = s_x_u32 + k128_0 * 64;
            ptx::w4a16_lop3_mma_k32_m1_resident_bf16(acc, q0.x, q0.y,
                static_cast<uint8_t>(s0_r0),       static_cast<uint8_t>(s0_r8),
                static_cast<uint8_t>(s0_r0 >> 8),  static_cast<uint8_t>(s0_r8 >> 8),
                sx0 + 0, lane, grp, t4);
            ptx::w4a16_lop3_mma_k32_m1_resident_bf16(acc, q0.z, q0.w,
                static_cast<uint8_t>(s0_r0 >> 16), static_cast<uint8_t>(s0_r8 >> 16),
                static_cast<uint8_t>(s0_r0 >> 24), static_cast<uint8_t>(s0_r8 >> 24),
                sx0 + 16, lane, grp, t4);
            ptx::w4a16_lop3_mma_k32_m1_resident_bf16(acc, q1.x, q1.y,
                static_cast<uint8_t>(s1_r0),       static_cast<uint8_t>(s1_r8),
                static_cast<uint8_t>(s1_r0 >> 8),  static_cast<uint8_t>(s1_r8 >> 8),
                sx0 + 32, lane, grp, t4);
            ptx::w4a16_lop3_mma_k32_m1_resident_bf16(acc, q1.z, q1.w,
                static_cast<uint8_t>(s1_r0 >> 16), static_cast<uint8_t>(s1_r8 >> 16),
                static_cast<uint8_t>(s1_r0 >> 24), static_cast<uint8_t>(s1_r8 >> 24),
                sx0 + 48, lane, grp, t4);

            if (has_1) {
              const uint32_t* sx1 = s_x_u32 + k128_1 * 64;
              ptx::w4a16_lop3_mma_k32_m1_resident_bf16(acc, q2.x, q2.y,
                  static_cast<uint8_t>(s2_r0),       static_cast<uint8_t>(s2_r8),
                  static_cast<uint8_t>(s2_r0 >> 8),  static_cast<uint8_t>(s2_r8 >> 8),
                  sx1 + 0, lane, grp, t4);
              ptx::w4a16_lop3_mma_k32_m1_resident_bf16(acc, q2.z, q2.w,
                  static_cast<uint8_t>(s2_r0 >> 16), static_cast<uint8_t>(s2_r8 >> 16),
                  static_cast<uint8_t>(s2_r0 >> 24), static_cast<uint8_t>(s2_r8 >> 24),
                  sx1 + 16, lane, grp, t4);
              ptx::w4a16_lop3_mma_k32_m1_resident_bf16(acc, q3.x, q3.y,
                  static_cast<uint8_t>(s3_r0),       static_cast<uint8_t>(s3_r8),
                  static_cast<uint8_t>(s3_r0 >> 8),  static_cast<uint8_t>(s3_r8 >> 8),
                  sx1 + 32, lane, grp, t4);
              ptx::w4a16_lop3_mma_k32_m1_resident_bf16(acc, q3.z, q3.w,
                  static_cast<uint8_t>(s3_r0 >> 16), static_cast<uint8_t>(s3_r8 >> 16),
                  static_cast<uint8_t>(s3_r0 >> 24), static_cast<uint8_t>(s3_r8 >> 24),
                  sx1 + 48, lane, grp, t4);
            }
          }

          if (t4 == 0) {
            if (g_per_q == 1) {
              y0_final = __fmul_rn(acc[0], sc0);
              y8_final = __fmul_rn(acc[2], sc8);
            } else if (lg == 0) {
              s_tree[0][wid][grp]     = acc[0];
              s_tree[0][wid][grp + 8] = acc[2];
            } else {
              const float r_q0 = __fmul_rn(__fadd_rn(s_tree[0][wid][grp],     acc[0]), sc0);
              const float r_q8 = __fmul_rn(__fadd_rn(s_tree[0][wid][grp + 8], acc[2]), sc8);
              if (n_quad == 1) {
                y0_final = r_q0;
                y8_final = r_q8;
              } else if (q == 0) {
                s_tree[1][wid][grp]     = r_q0;
                s_tree[1][wid][grp + 8] = r_q8;
              } else if (q == 1) {
                const float s01_0 = __fadd_rn(s_tree[1][wid][grp],     r_q0);
                const float s01_8 = __fadd_rn(s_tree[1][wid][grp + 8], r_q8);
                if (n_quad == 2) { y0_final = s01_0; y8_final = s01_8; }
                else { s_tree[1][wid][grp] = s01_0; s_tree[1][wid][grp + 8] = s01_8; }
              } else if (q == 2) {
                s_tree[2][wid][grp]     = r_q0;
                s_tree[2][wid][grp + 8] = r_q8;
              } else {
                y0_final = __fadd_rn(s_tree[1][wid][grp],     __fadd_rn(s_tree[2][wid][grp],     r_q0));
                y8_final = __fadd_rn(s_tree[1][wid][grp + 8], __fadd_rn(s_tree[2][wid][grp + 8], r_q8));
              }
            }
          }
        }
      }
    }

    const bool want_sumsq = (partial_sum_sq != nullptr);
    float sq0 = 0.0f, sq8 = 0.0f;
    if (rg_valid && t4 == 0) {
      if (r0 < N) {
        float v0 = y0_final;
        if constexpr (MODE == Stage3Mode::DIRECT_RESIDUAL_SUMSQ) {
          v0 = __fadd_rn(glimmer_attn::bf16_to_f32(res_in[r0]),
                         __bfloat162float(__float2bfloat16_rn(v0)));
        }
        const __nv_bfloat16 b0 = __float2bfloat16_rn(v0);
        out_bf16[r0] = b0;
        if (want_sumsq) {
          const float rf0 = __bfloat162float(b0);
          sq0 = __fmul_rn(rf0, rf0);
        }
      }
      if (r8 < N) {
        float v8 = y8_final;
        if constexpr (MODE == Stage3Mode::DIRECT_RESIDUAL_SUMSQ) {
          v8 = __fadd_rn(glimmer_attn::bf16_to_f32(res_in[r8]),
                         __bfloat162float(__float2bfloat16_rn(v8)));
        }
        const __nv_bfloat16 b8 = __float2bfloat16_rn(v8);
        out_bf16[r8] = b8;
        if (want_sumsq) {
          const float rf8 = __bfloat162float(b8);
          sq8 = __fmul_rn(rf8, rf8);
        }
      }
    }
    if (want_sumsq) {
      const float s16 = ptx::warp_chunk16_pairwise_sum(sq0, sq8);
      if (lane == 0) s_w16[wid] = s16;
      __syncthreads();
      if (tid == 0) {
        const float c64 = __fadd_rn(__fadd_rn(s_w16[0], s_w16[1]), __fadd_rn(s_w16[2], s_w16[3]));
        partial_sum_sq[ng] = c64;
      }
      if (next_ng < n_chunks) __syncthreads();
    }
  }

  if constexpr (USE_PDL) ptx::pdl_launch_dependents();
}

// Stage 3 O_proj (Stream-K-Exact W4A16-BF16 HMMA, M >= 2):
//   - Bit-exact 0 ULP match with `glimmer_streamk::gemm_streamk_w4a16` (8x512 / 4x512 / 2x512)!
template <int NT, bool P6, Stage3Mode MODE, bool USE_PDL>
__global__ __launch_bounds__(128, (NT <= 2 ? 2 : 1))
void k_pdl_oproj_w4a16_bf16_res_sumsq_mb(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    int32_t N, int32_t n_row_tiles, int32_t K, int32_t n_k128, int32_t n_k256,
    glimmer_tc::SegmentScale2Desc seg_s2, uint8_t p6_bo,
    const __nv_bfloat16* __restrict__ x_bf16, int32_t M,
    const __nv_bfloat16* res_in,
    __nv_bfloat16* out_bf16,
    float* __restrict__ partial_sum_sq,
    float out_scale) {
  constexpr int WARPS  = 4;
  constexpr int M_TILE = NT * 8;
  constexpr int NTHR   = WARPS * 32;
  const int tid    = static_cast<int>(threadIdx.x);
  const int wid    = tid >> 5;
  const int lane   = tid & 31;
  const int grp    = lane >> 2;
  const int t4     = lane & 3;
  const int m_base = static_cast<int>(blockIdx.y) * M_TILE;
  if (m_base >= M) {
    if constexpr (USE_PDL) ptx::pdl_launch_dependents();
    return;
  }
  const int rem = min(M_TILE, M - m_base);
  const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const int K8 = K >> 3;
  const int n_chunks = (n_row_tiles + WARPS - 1) / WARPS;
  const float out_scale_eff = out_scale * kW4A16Power2Restore;

  alignas(16) __shared__ __nv_bfloat16 s_b[2][M_TILE][256];
  alignas(16) __shared__ float         s_ss[M_TILE][4];
  extern __shared__ __align__(16) float s_tree_flat[];
  auto tree_at = [&](int slot, int t, int c) -> float& {
    return s_tree_flat[((((slot * WARPS + wid) * NT + t) * 4 + c) * 32) + lane];
  };

  if constexpr (USE_PDL) ptx::pdl_wait();

  const __nv_bfloat16* x_base = x_bf16 + static_cast<size_t>(m_base) * K;
  auto load_b_stage = [&](int stage, int k256) {
    const int k8_base = k256 << 5;
    for (int idx = tid; idx < M_TILE * 32; idx += NTHR) {
      const int tm = idx >> 5;
      const int c  = idx & 31;
      const int sw = c ^ (tm & 7);
      uint4* dst = reinterpret_cast<uint4*>(s_b[stage][tm]) + sw;
      if (tm < rem && (k8_base + c) < K8) {
        glimmer_tma::ptx::cp_async_cg_16(
            dst, reinterpret_cast<const uint4*>(x_base + static_cast<size_t>(tm) * K) + k8_base + c);
      } else {
        *dst = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    glimmer_tma::ptx::cp_async_commit();
  };

  int n_quad = 1, g_per_q = 1, k256_per_g = n_k256;
  if (n_k128 == 32 && n_k256 == 16)      { n_quad = 4; g_per_q = 2; k256_per_g = 2; }
  else if (n_k128 == 16 && n_k256 == 8)  { n_quad = 2; g_per_q = 2; k256_per_g = 2; }
  else if (n_k128 == 8  && n_k256 == 4)  { n_quad = 1; g_per_q = 2; k256_per_g = 2; }

  const int ng0 = static_cast<int>(blockIdx.x);
  for (int ng = ng0; ng < n_chunks; ng += static_cast<int>(gridDim.x)) {
    const int rg      = ng * WARPS + wid;
    const int next_ng = ng + static_cast<int>(gridDim.x);
    const bool rg_valid = (rg < n_row_tiles);
    const int q_base  = rg * n_k128;
    const int s_base  = rg * n_k256;
    const int r0 = rg * 16 + grp;
    const int r8 = r0 + 8;
    const float sc0 = (rg_valid && r0 < N) ? __fmul_rn(seg_s2.get(r0), out_scale_eff) : 0.0f;
    const float sc8 = (rg_valid && r8 < N) ? __fmul_rn(seg_s2.get(r8), out_scale_eff) : 0.0f;

    float acc[NT][4];
    int cur_st = 0;
    if (n_k256 > 0) load_b_stage(0, 0);

    for (int q = 0; q < n_quad; ++q) {
      for (int lg = 0; lg < g_per_q; ++lg) {
        const int k256_beg = (q * g_per_q + lg) * k256_per_g;
        const int k256_end = k256_beg + k256_per_g;

#pragma unroll
        for (int t = 0; t < NT; ++t) {
          acc[t][0] = 0.0f; acc[t][1] = 0.0f; acc[t][2] = 0.0f; acc[t][3] = 0.0f;
        }

        for (int k256 = k256_beg; k256 < k256_end; ++k256) {
          const int st = cur_st;
          const bool has_next_k = (k256 + 1 < n_k256);
          if (has_next_k) {
            load_b_stage(st ^ 1, k256 + 1);
            glimmer_tma::ptx::cp_async_wait<1>();
          } else {
            glimmer_tma::ptx::cp_async_wait<0>();
          }
          __syncthreads();

          if (rg_valid) {
            const int k128_0 = k256 << 1;
            const int k128_1 = k128_0 + 1;
            const bool has_1 = (k128_1 < n_k128);

            uint4 q0 = make_uint4(0u, 0u, 0u, 0u), q1 = make_uint4(0u, 0u, 0u, 0u);
            uint4 q2 = make_uint4(0u, 0u, 0u, 0u), q3 = make_uint4(0u, 0u, 0u, 0u);
            glimmer_tma::ptx::ld_ef_256b_v8(
                q_tiles + static_cast<size_t>(q_base + k128_0) * 1024ull + (lane << 5), q0, q1);
            const uint4 sfa_lane = glimmer_tma::ptx::load_scale_tile_ef<P6>(s_tiles, s_base + k256, lane, bo4);
            if (has_1) {
              glimmer_tma::ptx::ld_ef_256b_v8(
                  q_tiles + static_cast<size_t>(q_base + k128_1) * 1024ull + (lane << 5), q2, q3);
            }

            const uint32_t s0_r0 = __shfl_sync(0xFFFFFFFFu, sfa_lane.x, grp * 2 + 0);
            const uint32_t s0_r8 = __shfl_sync(0xFFFFFFFFu, sfa_lane.x, grp * 2 + 1);
            const uint32_t s1_r0 = __shfl_sync(0xFFFFFFFFu, sfa_lane.y, grp * 2 + 0);
            const uint32_t s1_r8 = __shfl_sync(0xFFFFFFFFu, sfa_lane.y, grp * 2 + 1);
            const uint32_t s2_r0 = __shfl_sync(0xFFFFFFFFu, sfa_lane.z, grp * 2 + 0);
            const uint32_t s2_r8 = __shfl_sync(0xFFFFFFFFu, sfa_lane.z, grp * 2 + 1);
            const uint32_t s3_r0 = __shfl_sync(0xFFFFFFFFu, sfa_lane.w, grp * 2 + 0);
            const uint32_t s3_r8 = __shfl_sync(0xFFFFFFFFu, sfa_lane.w, grp * 2 + 1);

            ptx::w4a16_lop3_mma_k32_sw_bf16<NT>(acc, q0.x, q0.y,
                static_cast<uint8_t>(s0_r0),       static_cast<uint8_t>(s0_r8),
                static_cast<uint8_t>(s0_r0 >> 8),  static_cast<uint8_t>(s0_r8 >> 8),
                s_b[st], 0, lane, grp, t4);
            ptx::w4a16_lop3_mma_k32_sw_bf16<NT>(acc, q0.z, q0.w,
                static_cast<uint8_t>(s0_r0 >> 16), static_cast<uint8_t>(s0_r8 >> 16),
                static_cast<uint8_t>(s0_r0 >> 24), static_cast<uint8_t>(s0_r8 >> 24),
                s_b[st], 1, lane, grp, t4);
            ptx::w4a16_lop3_mma_k32_sw_bf16<NT>(acc, q1.x, q1.y,
                static_cast<uint8_t>(s1_r0),       static_cast<uint8_t>(s1_r8),
                static_cast<uint8_t>(s1_r0 >> 8),  static_cast<uint8_t>(s1_r8 >> 8),
                s_b[st], 2, lane, grp, t4);
            ptx::w4a16_lop3_mma_k32_sw_bf16<NT>(acc, q1.z, q1.w,
                static_cast<uint8_t>(s1_r0 >> 16), static_cast<uint8_t>(s1_r8 >> 16),
                static_cast<uint8_t>(s1_r0 >> 24), static_cast<uint8_t>(s1_r8 >> 24),
                s_b[st], 3, lane, grp, t4);

            if (has_1) {
              ptx::w4a16_lop3_mma_k32_sw_bf16<NT>(acc, q2.x, q2.y,
                  static_cast<uint8_t>(s2_r0),       static_cast<uint8_t>(s2_r8),
                  static_cast<uint8_t>(s2_r0 >> 8),  static_cast<uint8_t>(s2_r8 >> 8),
                  s_b[st], 4, lane, grp, t4);
              ptx::w4a16_lop3_mma_k32_sw_bf16<NT>(acc, q2.z, q2.w,
                  static_cast<uint8_t>(s2_r0 >> 16), static_cast<uint8_t>(s2_r8 >> 16),
                  static_cast<uint8_t>(s2_r0 >> 24), static_cast<uint8_t>(s2_r8 >> 24),
                  s_b[st], 5, lane, grp, t4);
              ptx::w4a16_lop3_mma_k32_sw_bf16<NT>(acc, q3.x, q3.y,
                  static_cast<uint8_t>(s3_r0),       static_cast<uint8_t>(s3_r8),
                  static_cast<uint8_t>(s3_r0 >> 8),  static_cast<uint8_t>(s3_r8 >> 8),
                  s_b[st], 6, lane, grp, t4);
              ptx::w4a16_lop3_mma_k32_sw_bf16<NT>(acc, q3.z, q3.w,
                  static_cast<uint8_t>(s3_r0 >> 16), static_cast<uint8_t>(s3_r8 >> 16),
                  static_cast<uint8_t>(s3_r0 >> 24), static_cast<uint8_t>(s3_r8 >> 24),
                  s_b[st], 7, lane, grp, t4);
            }
          }
          cur_st ^= 1;
          if (has_next_k) __syncthreads();
        }

        if (rg_valid) {
#pragma unroll
          for (int t = 0; t < NT; ++t) {
            const float scs[4] = {sc0, sc0, sc8, sc8};
#pragma unroll
            for (int c = 0; c < 4; ++c) {
              if (g_per_q == 1) {
                acc[t][c] = __fmul_rn(acc[t][c], scs[c]);
              } else if (lg == 0) {
                tree_at(0, t, c) = acc[t][c];
              } else {
                const float r_q = __fmul_rn(__fadd_rn(tree_at(0, t, c), acc[t][c]), scs[c]);
                if (n_quad == 1) {
                  acc[t][c] = r_q;
                } else if (q == 0) {
                  tree_at(1, t, c) = r_q;
                } else if (q == 1) {
                  const float s01 = __fadd_rn(tree_at(1, t, c), r_q);
                  if (n_quad == 2) acc[t][c] = s01;
                  else             tree_at(1, t, c) = s01;
                } else if (q == 2) {
                  tree_at(2, t, c) = r_q;
                } else {
                  acc[t][c] = __fadd_rn(tree_at(1, t, c), __fadd_rn(tree_at(2, t, c), r_q));
                }
              }
            }
          }
        }
      }
    }

    const bool want_sumsq = (partial_sum_sq != nullptr);
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int tok0 = (t << 3) + (t4 << 1);
      const int tok1 = tok0 + 1;

      float sq0_t0 = 0.0f, sq8_t0 = 0.0f;
      if (tok0 < rem && rg_valid) {
        const size_t row_off = static_cast<size_t>(m_base + tok0) * N;
        if (r0 < N) {
          float v = acc[t][0];
          if constexpr (MODE == Stage3Mode::DIRECT_RESIDUAL_SUMSQ) {
            v = __fadd_rn(glimmer_attn::bf16_to_f32(res_in[row_off + r0]),
                          __bfloat162float(__float2bfloat16_rn(v)));
          }
          const __nv_bfloat16 bf = __float2bfloat16_rn(v);
          out_bf16[row_off + r0] = bf;
          if (want_sumsq) {
            const float rf = __bfloat162float(bf);
            sq0_t0 = __fmul_rn(rf, rf);
          }
        }
        if (r8 < N) {
          float v = acc[t][2];
          if constexpr (MODE == Stage3Mode::DIRECT_RESIDUAL_SUMSQ) {
            v = __fadd_rn(glimmer_attn::bf16_to_f32(res_in[row_off + r8]),
                          __bfloat162float(__float2bfloat16_rn(v)));
          }
          const __nv_bfloat16 bf = __float2bfloat16_rn(v);
          out_bf16[row_off + r8] = bf;
          if (want_sumsq) {
            const float rf = __bfloat162float(bf);
            sq8_t0 = __fmul_rn(rf, rf);
          }
        }
      }
      if (want_sumsq) {
        const float s16_t0 = ptx::warp_chunk16_pairwise_sum(sq0_t0, sq8_t0);
        if (grp == 0 && tok0 < rem) s_ss[tok0][wid] = s16_t0;
      }

      float sq0_t1 = 0.0f, sq8_t1 = 0.0f;
      if (tok1 < rem && rg_valid) {
        const size_t row_off = static_cast<size_t>(m_base + tok1) * N;
        if (r0 < N) {
          float v = acc[t][1];
          if constexpr (MODE == Stage3Mode::DIRECT_RESIDUAL_SUMSQ) {
            v = __fadd_rn(glimmer_attn::bf16_to_f32(res_in[row_off + r0]),
                          __bfloat162float(__float2bfloat16_rn(v)));
          }
          const __nv_bfloat16 bf = __float2bfloat16_rn(v);
          out_bf16[row_off + r0] = bf;
          if (want_sumsq) {
            const float rf = __bfloat162float(bf);
            sq0_t1 = __fmul_rn(rf, rf);
          }
        }
        if (r8 < N) {
          float v = acc[t][3];
          if constexpr (MODE == Stage3Mode::DIRECT_RESIDUAL_SUMSQ) {
            v = __fadd_rn(glimmer_attn::bf16_to_f32(res_in[row_off + r8]),
                          __bfloat162float(__float2bfloat16_rn(v)));
          }
          const __nv_bfloat16 bf = __float2bfloat16_rn(v);
          out_bf16[row_off + r8] = bf;
          if (want_sumsq) {
            const float rf = __bfloat162float(bf);
            sq8_t1 = __fmul_rn(rf, rf);
          }
        }
      }
      if (want_sumsq) {
        const float s16_t1 = ptx::warp_chunk16_pairwise_sum(sq0_t1, sq8_t1);
        if (grp == 0 && tok1 < rem) s_ss[tok1][wid] = s16_t1;
      }
    }

    if (want_sumsq) {
      __syncthreads();
      if (tid < rem) {
        const float c64 = __fadd_rn(
            __fadd_rn(s_ss[tid][0], s_ss[tid][1]),
            __fadd_rn(s_ss[tid][2], s_ss[tid][3]));
        partial_sum_sq[static_cast<size_t>(m_base + tid) * n_chunks + ng] = c64;
      }
    }
    if (next_ng < n_chunks) __syncthreads();
  }

  if constexpr (USE_PDL) ptx::pdl_launch_dependents();
}

// Stage 3 Down_proj (W4A4 native mma.m16n8k64.kind::mxf4nvf4, K=19968, N=6656):
//   - Canonical 12x1664 (K=19968, TP=1) / 6x1664 (K=9984, TP=2) / 3x1664 (K=4992, TP=4)
//     balanced pairwise tree ((R0+R1)+(R2+R3)) -> EXACT 0 ULP match with Stream-K W4A4 & TP=2/4!
//   - 4 warps (BN=64), NT=1/2/4, static SMEM <= 29.8 KiB << 99 KiB, 0B spills!
//   - Fuses Residual Add (aliasing-safe!) + Exact Chunk-64 FP32 `partial_sum_sq` (0B extra DRAM)!
template <int NT, bool P6, Stage3Mode MODE, bool USE_PDL>
__global__ __launch_bounds__(128, (NT <= 2 ? 2 : 1))
void k_pdl_downproj_w4a4_res_sumsq(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    int32_t N, int32_t n_row_tiles, int32_t n_k128, int32_t n_k256,
    glimmer_tc::SegmentScale2Desc seg_s2, uint8_t p6_bo,
    glimmer_tc::Nvfp4ActMatrix x_nv, int32_t M,
    const __nv_bfloat16* res_in,
    __nv_bfloat16* out_bf16,
    float* __restrict__ partial_sum_sq,
    float out_scale) {
  constexpr int WARPS  = 4;
  constexpr int M_TILE = NT * 8;
  const int tid    = static_cast<int>(threadIdx.x);
  const int wid    = tid >> 5;
  const int lane   = tid & 31;
  const int grp    = lane >> 2;
  const int t4     = lane & 3;
  const int m_base = static_cast<int>(blockIdx.y) * M_TILE;
  if (m_base >= M) {
    if constexpr (USE_PDL) ptx::pdl_launch_dependents();
    return;
  }
  const int rem      = min(M_TILE, M - m_base);
  const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const int src_a    = (grp << 1) | (t4 & 1);
  const int n_chunks = (n_row_tiles + WARPS - 1) / WARPS;
  const int q_stride = x_nv.K_pad >> 1;
  const int s_stride = x_nv.K_pad >> 4;
  const int n_k64    = n_k128 << 1;

  // Compact SMEM: s_bq2 + s_bs + s_ss + s_xs2 + 0-conflict s_tree (NT=4 total = 29.8 KiB <= 48 KiB!)
  alignas(16) __shared__ uint2    s_bq2[4][NT][32];
  alignas(16) __shared__ uint32_t s_bs[4][NT][8];
  alignas(16) __shared__ float    s_ss[M_TILE][4];
  alignas(16) __shared__ float    s_xs2[M_TILE];
  alignas(16) __shared__ float    s_tree[3][WARPS][NT][4][32];

  if constexpr (USE_PDL) ptx::pdl_wait();

  if (tid < M_TILE) {
    // Store raw x_nv.s2 so final scale order __fmul_rn(__fmul_rn(ws, xs2), out_scale)
    // matches Stream-K `k_streamk_reduce_pairwise` bit-for-bit (0 ULP)!
    s_xs2[tid] = (tid < rem) ? __ldg(x_nv.s2 + m_base + tid) : 0.0f;
  }
  __syncthreads();

  // Canonical Down_proj balanced pairwise tree geometry (12x1664 / 6x1664 / 3x1664)
  int n_quad = 1, g_per_q = 1, k128_per_g = n_k128;
  if (n_k128 == 156)      { n_quad = 4; g_per_q = 3; k128_per_g = 13; }
  else if (n_k128 == 78)  { n_quad = 2; g_per_q = 3; k128_per_g = 13; }
  else if (n_k128 == 39)  { n_quad = 1; g_per_q = 3; k128_per_g = 13; }

  const int ng0 = static_cast<int>(blockIdx.x);
  for (int ng = ng0; ng < n_chunks; ng += static_cast<int>(gridDim.x)) {
    const int rg      = ng * WARPS + wid;
    const int next_ng = ng + static_cast<int>(gridDim.x);
    const bool rg_valid = (rg < n_row_tiles);
    const int q_base  = rg * n_k128;
    const int s_base  = rg * n_k256;
    const int r0 = rg * 16 + grp;
    const int r8 = r0 + 8;
    const float ws0 = (rg_valid && r0 < N) ? seg_s2.get(r0) : 0.0f;
    const float ws8 = (rg_valid && r8 < N) ? seg_s2.get(r8) : 0.0f;

    float acc[NT][4];
    for (int q = 0; q < n_quad; ++q) {
      for (int lg = 0; lg < g_per_q; ++lg) {
        const int k_beg = (q * g_per_q + lg) * k128_per_g;
        const int k_end = k_beg + k128_per_g;

#pragma unroll
        for (int t = 0; t < NT; ++t) {
          acc[t][0] = 0.0f; acc[t][1] = 0.0f; acc[t][2] = 0.0f; acc[t][3] = 0.0f;
        }

        for (int k128 = k_beg; k128 < k_end; ) {
          const int cnt = (((k128 & 1) == 0) && (k128 + 1 < k_end)) ? 2 : 1;
          const int n_kl = cnt << 1;  // 2 or 4 k64 slices
          const int k64_base = k128 << 1;

          // Cooperatively load cnt * 2 k64 slices x M_TILE rows into zero-conflict SMEM
          for (int idx = tid; idx < n_kl * M_TILE; idx += 128) {
            const int kl  = idx / M_TILE;
            const int tm  = idx - kl * M_TILE;
            const int k64 = k64_base + kl;
            const int t   = tm >> 3;
            const int g   = tm & 7;
            uint4 lo = make_uint4(0u, 0u, 0u, 0u), hi = make_uint4(0u, 0u, 0u, 0u);
            uint32_t scv = 0u;
            if (tm < rem && k64 < n_k64) {
              const uint8_t* qp = x_nv.q + static_cast<size_t>(m_base + tm) * q_stride + (k64 << 5);
              lo  = __ldg(reinterpret_cast<const uint4*>(qp));
              hi  = __ldg(reinterpret_cast<const uint4*>(qp + 16));
              scv = __ldg(reinterpret_cast<const uint32_t*>(
                  x_nv.sc + static_cast<size_t>(m_base + tm) * s_stride + (k64 << 2)));
            }
            s_bq2[kl][t][g * 4 + 0] = make_uint2(lo.x, hi.x);
            s_bq2[kl][t][g * 4 + 1] = make_uint2(lo.y, hi.y);
            s_bq2[kl][t][g * 4 + 2] = make_uint2(lo.z, hi.z);
            s_bq2[kl][t][g * 4 + 3] = make_uint2(lo.w, hi.w);
            s_bs[kl][t][g] = scv;
          }

          uint4 q0 = make_uint4(0u, 0u, 0u, 0u), q1 = make_uint4(0u, 0u, 0u, 0u);
          uint4 sfa_lane = make_uint4(0u, 0u, 0u, 0u);
          if (rg_valid) {
            glimmer_tma::ptx::ld_ef_256b_v8(
                q_tiles + static_cast<size_t>(q_base + k128) * 1024ull + (lane << 5), q0, q1);
            sfa_lane = glimmer_tma::ptx::load_scale_tile_ef<P6>(s_tiles, s_base + (k128 >> 1), lane, bo4);
          }
          __syncthreads();

          if (rg_valid) {
            uint4 q2 = make_uint4(0u, 0u, 0u, 0u), q3 = make_uint4(0u, 0u, 0u, 0u);
            if (cnt == 2) {
              glimmer_tma::ptx::ld_ef_256b_v8(
                  q_tiles + static_cast<size_t>(q_base + k128 + 1) * 1024ull + (lane << 5), q2, q3);
            }
            const bool odd0 = (k128 & 1) != 0;
            const uint32_t sfa0_sh = __shfl_sync(0xFFFFFFFFu, odd0 ? sfa_lane.z : sfa_lane.x, src_a);
            const uint32_t sfa1_sh = __shfl_sync(0xFFFFFFFFu, odd0 ? sfa_lane.w : sfa_lane.y, src_a);
            const uint32_t sfa0 = (t4 < 2) ? sfa0_sh : 0u;
            const uint32_t sfa1 = (t4 < 2) ? sfa1_sh : 0u;

#pragma unroll
            for (int t = 0; t < NT; ++t) {
              const uint2 b01 = s_bq2[0][t][lane];
              const uint32_t sfb = (t4 == 0) ? s_bs[0][t][grp] : 0u;
              glimmer_tc::detail::mma_m16n8k64_nvfp4(
                  acc[t][0], acc[t][1], acc[t][2], acc[t][3],
                  q0.x, q0.y, q0.z, q0.w, b01.x, b01.y, sfa0, sfb);
            }
#pragma unroll
            for (int t = 0; t < NT; ++t) {
              const uint2 b01 = s_bq2[1][t][lane];
              const uint32_t sfb = (t4 == 0) ? s_bs[1][t][grp] : 0u;
              glimmer_tc::detail::mma_m16n8k64_nvfp4(
                  acc[t][0], acc[t][1], acc[t][2], acc[t][3],
                  q1.x, q1.y, q1.z, q1.w, b01.x, b01.y, sfa1, sfb);
            }

            if (cnt == 2) {
              const uint32_t sfa2_sh = __shfl_sync(0xFFFFFFFFu, sfa_lane.z, src_a);
              const uint32_t sfa3_sh = __shfl_sync(0xFFFFFFFFu, sfa_lane.w, src_a);
              const uint32_t sfa2 = (t4 < 2) ? sfa2_sh : 0u;
              const uint32_t sfa3 = (t4 < 2) ? sfa3_sh : 0u;
#pragma unroll
              for (int t = 0; t < NT; ++t) {
                const uint2 b01 = s_bq2[2][t][lane];
                const uint32_t sfb = (t4 == 0) ? s_bs[2][t][grp] : 0u;
                glimmer_tc::detail::mma_m16n8k64_nvfp4(
                    acc[t][0], acc[t][1], acc[t][2], acc[t][3],
                    q2.x, q2.y, q2.z, q2.w, b01.x, b01.y, sfa2, sfb);
              }
#pragma unroll
              for (int t = 0; t < NT; ++t) {
                const uint2 b01 = s_bq2[3][t][lane];
                const uint32_t sfb = (t4 == 0) ? s_bs[3][t][grp] : 0u;
                glimmer_tc::detail::mma_m16n8k64_nvfp4(
                    acc[t][0], acc[t][1], acc[t][2], acc[t][3],
                    q3.x, q3.y, q3.z, q3.w, b01.x, b01.y, sfa3, sfb);
              }
            }
          }
          k128 += cnt;
          if (k128 < n_k128) __syncthreads();
        }

        // Group / Quadrant balanced pairwise tree update (0 extra registers!)
        if (rg_valid) {
#pragma unroll
          for (int t = 0; t < NT; ++t) {
            const int tok0 = (t << 3) + (t4 << 1);
            const int tok1 = tok0 + 1;
            const float xs0 = (tok0 < rem) ? s_xs2[tok0] : 0.0f;
            const float xs1 = (tok1 < rem) ? s_xs2[tok1] : 0.0f;
            const float scs[4] = {
                __fmul_rn(__fmul_rn(ws0, xs0), out_scale),
                __fmul_rn(__fmul_rn(ws0, xs1), out_scale),
                __fmul_rn(__fmul_rn(ws8, xs0), out_scale),
                __fmul_rn(__fmul_rn(ws8, xs1), out_scale),
            };
#pragma unroll
            for (int c = 0; c < 4; ++c) {
              if (g_per_q == 1) {
                acc[t][c] = __fmul_rn(acc[t][c], scs[c]);
              } else if (lg == 0) {
                s_tree[0][wid][t][c][lane] = acc[t][c];
              } else if (lg + 1 < g_per_q) {
                s_tree[0][wid][t][c][lane] = __fadd_rn(s_tree[0][wid][t][c][lane], acc[t][c]);
              } else {
                const float r_q = __fmul_rn(__fadd_rn(s_tree[0][wid][t][c][lane], acc[t][c]), scs[c]);
                if (n_quad == 1) {
                  acc[t][c] = r_q;
                } else if (q == 0) {
                  s_tree[1][wid][t][c][lane] = r_q;
                } else if (q == 1) {
                  const float s01 = __fadd_rn(s_tree[1][wid][t][c][lane], r_q);
                  if (n_quad == 2) acc[t][c] = s01;
                  else             s_tree[1][wid][t][c][lane] = s01;
                } else if (q == 2) {
                  s_tree[2][wid][t][c][lane] = r_q;
                } else {
                  acc[t][c] = __fadd_rn(
                      s_tree[1][wid][t][c][lane],
                      __fadd_rn(s_tree[2][wid][t][c][lane], r_q));
                }
              }
            }
          }
        }
      }
    }

    // Fused epilogue: Residual Add (aliasing-safe!) + optional Exact 6-Level Binary-Tree Chunk-64 sum_sq!
    const bool want_sumsq = (partial_sum_sq != nullptr);
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int tok0 = (t << 3) + (t4 << 1);
      const int tok1 = tok0 + 1;

      float sq0_t0 = 0.0f, sq8_t0 = 0.0f;
      if (tok0 < rem && rg_valid) {
        const size_t row_off = static_cast<size_t>(m_base + tok0) * N;
        if (r0 < N) {
          float v = acc[t][0];
          if constexpr (MODE == Stage3Mode::DIRECT_RESIDUAL_SUMSQ) {
            v = __fadd_rn(glimmer_attn::bf16_to_f32(res_in[row_off + r0]),
                          __bfloat162float(__float2bfloat16_rn(v)));
          }
          const __nv_bfloat16 bf = __float2bfloat16_rn(v);
          out_bf16[row_off + r0] = bf;
          if (want_sumsq) {
            const float rf = __bfloat162float(bf);
            sq0_t0 = __fmul_rn(rf, rf);
          }
        }
        if (r8 < N) {
          float v = acc[t][2];
          if constexpr (MODE == Stage3Mode::DIRECT_RESIDUAL_SUMSQ) {
            v = __fadd_rn(glimmer_attn::bf16_to_f32(res_in[row_off + r8]),
                          __bfloat162float(__float2bfloat16_rn(v)));
          }
          const __nv_bfloat16 bf = __float2bfloat16_rn(v);
          out_bf16[row_off + r8] = bf;
          if (want_sumsq) {
            const float rf = __bfloat162float(bf);
            sq8_t0 = __fmul_rn(rf, rf);
          }
        }
      }
      if (want_sumsq) {
        const float s16_t0 = ptx::warp_chunk16_pairwise_sum(sq0_t0, sq8_t0);
        if (grp == 0 && tok0 < rem) s_ss[tok0][wid] = s16_t0;
      }

      float sq0_t1 = 0.0f, sq8_t1 = 0.0f;
      if (tok1 < rem && rg_valid) {
        const size_t row_off = static_cast<size_t>(m_base + tok1) * N;
        if (r0 < N) {
          float v = acc[t][1];
          if constexpr (MODE == Stage3Mode::DIRECT_RESIDUAL_SUMSQ) {
            v = __fadd_rn(glimmer_attn::bf16_to_f32(res_in[row_off + r0]),
                          __bfloat162float(__float2bfloat16_rn(v)));
          }
          const __nv_bfloat16 bf = __float2bfloat16_rn(v);
          out_bf16[row_off + r0] = bf;
          if (want_sumsq) {
            const float rf = __bfloat162float(bf);
            sq0_t1 = __fmul_rn(rf, rf);
          }
        }
        if (r8 < N) {
          float v = acc[t][3];
          if constexpr (MODE == Stage3Mode::DIRECT_RESIDUAL_SUMSQ) {
            v = __fadd_rn(glimmer_attn::bf16_to_f32(res_in[row_off + r8]),
                          __bfloat162float(__float2bfloat16_rn(v)));
          }
          const __nv_bfloat16 bf = __float2bfloat16_rn(v);
          out_bf16[row_off + r8] = bf;
          if (want_sumsq) {
            const float rf = __bfloat162float(bf);
            sq8_t1 = __fmul_rn(rf, rf);
          }
        }
      }
      if (want_sumsq) {
        const float s16_t1 = ptx::warp_chunk16_pairwise_sum(sq0_t1, sq8_t1);
        if (grp == 0 && tok1 < rem) s_ss[tok1][wid] = s16_t1;
      }
    }

    if (want_sumsq) {
      __syncthreads();
      if (tid < rem) {
        const float c64 = __fadd_rn(
            __fadd_rn(s_ss[tid][0], s_ss[tid][1]),
            __fadd_rn(s_ss[tid][2], s_ss[tid][3]));
        partial_sum_sq[static_cast<size_t>(m_base + tid) * n_chunks + ng] = c64;
      }
    }
    if (next_ng < n_chunks) __syncthreads();
  }

  if constexpr (USE_PDL) ptx::pdl_launch_dependents();
}

