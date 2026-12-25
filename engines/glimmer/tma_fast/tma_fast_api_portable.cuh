// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/glimmer/strata_glimmer_tma_fast.cuh (inside namespace glimmer_tma).
// =============================================================================
// Public Drop-In API (namespace glimmer_tma::)
// =============================================================================

enum class GemmVariant : int32_t {
  VAR_A_V4  = 0,  // 48-SM persistent CTA + ld.global.nc.L2::evict_first.v4.u32
  VAR_A_V8  = 1,  // 48-SM persistent CTA + ld.global.nc.L2::evict_first.v8.b32
  VAR_B_TMA = 2,  // Warp-specialized 3-stage TMA 1D/2D + L2_EVICT_FIRST + mbarrier
};

// Scratch workspace for pre-converted FP16 activations in W4A16 & LM-Head
struct W4A16Workspace {
  __half* d_x_f16 = nullptr;
  int64_t cap_elems = 0;
};

inline void free_w4a16_workspace(W4A16Workspace* ws) {
  if (!ws) return;
  if (ws->d_x_f16) cudaFree(ws->d_x_f16);
  *ws = {};
}

inline cudaError_t alloc_w4a16_workspace(int32_t max_M, int32_t max_K, W4A16Workspace* ws) {
  if (!ws || max_M <= 0 || max_K <= 0) return cudaErrorInvalidValue;
  free_w4a16_workspace(ws);
  ws->cap_elems = static_cast<int64_t>(max_M) * max_K;
  cudaError_t err = cudaMalloc(&ws->d_x_f16, static_cast<size_t>(ws->cap_elems) * sizeof(__half));
  if (err != cudaSuccess) *ws = {};
  return err;
}

// =============================================================================
// Portable Ampere/Ada (sm_86 / sm_89) Non-TMA W4A16 FP16-Activation Kernels
// Zero TMA, zero mbarrier, zero PDL, zero opt-in SMEM (> 48 KiB), 0B spills.
// Used when `pre_x_f16 != nullptr` on GPUs with `compute_cap < 9.0`.
// =============================================================================

template <int WARPS, bool P6, bool OUT_BF16, bool IS_LM_HEAD>
__global__ __launch_bounds__(WARPS * 32, 4)
void k_sm8x_w4a16_f16_m1(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    const int32_t* __restrict__ row_id_map,
    int32_t N, int32_t rg_beg, int32_t rg_end, int32_t K, int32_t n_k128, int32_t n_k256,
    glimmer_tc::SegmentScale2Desc seg_s2, float uniform_s2, uint8_t p6_bo,
    const __half* __restrict__ x_f16,
    float pre_tanh_scale, float softcap,
    __nv_bfloat16* __restrict__ y_bf16,
    float* __restrict__ y_f32,
    uint64_t* __restrict__ d_argmax_keys,
    float out_scale) {
  const int wid  = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int rg   = rg_beg + static_cast<int>(blockIdx.x) * WARPS + wid;
  if (rg >= rg_end || rg * 16 >= N) return;

  const int grp    = lane >> 2;
  const int t4     = lane & 3;
  const int b16_hi = t4 >> 1;
  const int sh_lo  = b16_hi * 8;
  const int sh_hi  = (b16_hi + 2) * 8;
  const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const int q_base = rg * n_k128;
  const int s_base = rg * n_k256;

  float acc0 = 0.0f, acc8 = 0.0f;
  for (int k256 = 0; k256 < n_k256; ++k256) {
    const uint4 sfa = glimmer_tc::detail::load_scale_tile_k256<P6>(s_tiles, s_base + k256, lane, bo4);
    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int k128 = (k256 << 1) + sub;
      if (k128 < n_k128) {
        uint4 q0, q1;
        glimmer_tc::detail::ld_global_ef_256b(
            q_tiles + static_cast<size_t>(q_base + k128) * 1024ull + (static_cast<size_t>(lane) << 5),
            q0, q1);
        const uint32_t sc_r0_0 = __shfl_sync(0xFFFFFFFFu, sub ? sfa.z : sfa.x, grp * 2 + 0);
        const uint32_t sc_r8_0 = __shfl_sync(0xFFFFFFFFu, sub ? sfa.z : sfa.x, grp * 2 + 1);
        const uint32_t sc_r0_1 = __shfl_sync(0xFFFFFFFFu, sub ? sfa.w : sfa.y, grp * 2 + 0);
        const uint32_t sc_r8_1 = __shfl_sync(0xFFFFFFFFu, sub ? sfa.w : sfa.y, grp * 2 + 1);

        const float s0_a = glimmer_tc::detail::ue4m3_to_f32(static_cast<uint8_t>(sc_r0_0 >> sh_lo));
        const float s8_a = glimmer_tc::detail::ue4m3_to_f32(static_cast<uint8_t>(sc_r8_0 >> sh_lo));
        const float s0_b = glimmer_tc::detail::ue4m3_to_f32(static_cast<uint8_t>(sc_r0_0 >> sh_hi));
        const float s8_b = glimmer_tc::detail::ue4m3_to_f32(static_cast<uint8_t>(sc_r8_0 >> sh_hi));
        const float s0_c = glimmer_tc::detail::ue4m3_to_f32(static_cast<uint8_t>(sc_r0_1 >> sh_lo));
        const float s8_c = glimmer_tc::detail::ue4m3_to_f32(static_cast<uint8_t>(sc_r8_1 >> sh_lo));
        const float s0_d = glimmer_tc::detail::ue4m3_to_f32(static_cast<uint8_t>(sc_r0_1 >> sh_hi));
        const float s8_d = glimmer_tc::detail::ue4m3_to_f32(static_cast<uint8_t>(sc_r8_1 >> sh_hi));

        const int k_loc = k128 * 128 + (t4 << 3);
        auto load8_f16_f2 = [&](int off, float2 out[4]) {
          if (off + 8 <= K) {
            const uint4 u = __ldg(reinterpret_cast<const uint4*>(x_f16 + off));
            out[0] = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
            out[1] = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
            out[2] = __half22float2(*reinterpret_cast<const __half2*>(&u.z));
            out[3] = __half22float2(*reinterpret_cast<const __half2*>(&u.w));
          } else {
            out[0] = out[1] = out[2] = out[3] = make_float2(0.0f, 0.0f);
          }
        };
        float2 xv[4];
        load8_f16_f2(k_loc +  0, xv);
        acc0 = fmaf(glimmer_tc::detail::dot8_fp4_bf16(q0.x, xv), s0_a, acc0);
        acc8 = fmaf(glimmer_tc::detail::dot8_fp4_bf16(q0.y, xv), s8_a, acc8);
        load8_f16_f2(k_loc + 32, xv);
        acc0 = fmaf(glimmer_tc::detail::dot8_fp4_bf16(q0.z, xv), s0_b, acc0);
        acc8 = fmaf(glimmer_tc::detail::dot8_fp4_bf16(q0.w, xv), s8_b, acc8);
        load8_f16_f2(k_loc + 64, xv);
        acc0 = fmaf(glimmer_tc::detail::dot8_fp4_bf16(q1.x, xv), s0_c, acc0);
        acc8 = fmaf(glimmer_tc::detail::dot8_fp4_bf16(q1.y, xv), s8_c, acc8);
        load8_f16_f2(k_loc + 96, xv);
        acc0 = fmaf(glimmer_tc::detail::dot8_fp4_bf16(q1.z, xv), s0_d, acc0);
        acc8 = fmaf(glimmer_tc::detail::dot8_fp4_bf16(q1.w, xv), s8_d, acc8);
      }
    }
  }

  acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);
  acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
  acc8 += __shfl_xor_sync(0xFFFFFFFFu, acc8, 1);
  acc8 += __shfl_xor_sync(0xFFFFFFFFu, acc8, 2);

  if constexpr (!IS_LM_HEAD) {
    if (t4 == 0) {
      const int r0 = rg * 16 + grp;
      const int r8 = r0 + 8;
      if (r0 < N) {
        const float v0 = acc0 * (seg_s2.get(r0) * out_scale);
        if constexpr (OUT_BF16) { if (y_bf16) y_bf16[r0] = __float2bfloat16_rn(v0); }
        if (y_f32) y_f32[r0] = v0;
      }
      if (r8 < N) {
        const float v8 = acc8 * (seg_s2.get(r8) * out_scale);
        if constexpr (OUT_BF16) { if (y_bf16) y_bf16[r8] = __float2bfloat16_rn(v8); }
        if (y_f32) y_f32[r8] = v8;
      }
    }
  } else {
    uint64_t best = 0ull;
    if (t4 == 0) {
      const float full_lm_scale = uniform_s2 * pre_tanh_scale;
      const int r0 = rg * 16 + grp;
      const int r8 = r0 + 8;
      if (r0 < N) {
        const float l0 = glimmer_tc::detail::apply_softcap(acc0 * full_lm_scale, softcap);
        if (y_f32) y_f32[r0] = l0;
        if (d_argmax_keys) {
          const uint32_t gid = static_cast<uint32_t>(row_id_map ? __ldg(row_id_map + r0) : r0);
          const uint64_t k = glimmer_tc::detail::mk_argmax_key(l0, gid);
          if (k > best) best = k;
        }
      }
      if (r8 < N) {
        const float l8 = glimmer_tc::detail::apply_softcap(acc8 * full_lm_scale, softcap);
        if (y_f32) y_f32[r8] = l8;
        if (d_argmax_keys) {
          const uint32_t gid = static_cast<uint32_t>(row_id_map ? __ldg(row_id_map + r8) : r8);
          const uint64_t k = glimmer_tc::detail::mk_argmax_key(l8, gid);
          if (k > best) best = k;
        }
      }
    }
    if (d_argmax_keys) {
      best = glimmer_tc::detail::warp_reduce_max_u64(best);
      if (lane == 0 && best > 0ull) {
        atomicMax(reinterpret_cast<unsigned long long*>(d_argmax_keys),
                  static_cast<unsigned long long>(best));
      }
    }
  }
}

template <int NT, int WARPS, bool P6, bool OUT_BF16, bool IS_LM_HEAD>
__global__ __launch_bounds__(WARPS * 32, (NT <= 2) ? 4 : 2)
void k_sm8x_w4a16_f16_mb(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    const int32_t* __restrict__ row_id_map,
    int32_t N, int32_t rg_beg, int32_t rg_end, int32_t K, int32_t n_k128, int32_t n_k256,
    glimmer_tc::SegmentScale2Desc seg_s2, float uniform_s2, uint8_t p6_bo,
    const __half* __restrict__ x_f16,
    int32_t M, float pre_tanh_scale, float softcap,
    __nv_bfloat16* __restrict__ y_bf16,
    float* __restrict__ y_f32,
    uint64_t* __restrict__ d_argmax_keys,
    float out_scale) {
  constexpr int M_TILE = NT * 8;
  constexpr int NTHR   = WARPS * 32;
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const int rg   = rg_beg + static_cast<int>(blockIdx.x) * WARPS + wid;
  const int m0   = static_cast<int>(blockIdx.y) * M_TILE;
  if (m0 >= M) return;
  const int rem = min(M_TILE, M - m0);
  const bool rg_valid = (rg < rg_end && rg * 16 < N);

  union alignas(16) Sm8xW4A16Smem {
    __half b[2][M_TILE][256];
    float  out[WARPS][M_TILE][17];
  };
  __shared__ Sm8xW4A16Smem sm;

  const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const int q_base = rg * n_k128;
  const int s_base = rg * n_k256;
  const int K8 = K >> 3;

  auto load_b_stage = [&](int stage, int k256_idx) {
    const int k8_base = k256_idx << 5;
    #pragma unroll
    for (int idx = tid; idx < M_TILE * 32; idx += NTHR) {
      const int tm = idx >> 5;
      const int c  = idx & 31;
      const int sw = c ^ (tm & 7);
      uint4* dst = reinterpret_cast<uint4*>(sm.b[stage][tm]) + sw;
      if (tm < rem && (k8_base + c) < K8) {
        glimmer_tc::detail::cp_async_cg_16(
            dst, reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(m0 + tm) * K) + k8_base + c);
      } else {
        *dst = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    glimmer_tc::detail::cp_async_commit();
  };

  uint4 q0 = make_uint4(0u, 0u, 0u, 0u), q1 = make_uint4(0u, 0u, 0u, 0u);
  uint4 sfa_lane = make_uint4(0u, 0u, 0u, 0u);
  if (rg_valid && n_k256 > 0) {
    glimmer_tc::detail::ld_global_ef_256b(
        q_tiles + static_cast<size_t>(q_base) * 1024ull + (static_cast<size_t>(lane) << 5), q0, q1);
    sfa_lane = glimmer_tc::detail::load_scale_tile_k256<P6>(s_tiles, s_base, lane, bo4);
  }
  if (n_k256 > 0) load_b_stage(0, 0);

  float acc[NT][4];
  #pragma unroll
  for (int t = 0; t < NT; ++t) {
    acc[t][0] = 0.0f; acc[t][1] = 0.0f; acc[t][2] = 0.0f; acc[t][3] = 0.0f;
  }

  for (int k256 = 0; k256 < n_k256; ++k256) {
    const int st = k256 & 1;
    const bool has_next = (k256 + 1 < n_k256);
    glimmer_tc::detail::cp_async_wait<0>();
    __syncthreads();
    if (has_next) load_b_stage(st ^ 1, k256 + 1);

    if (rg_valid) {
      const int k128_1 = (k256 << 1) + 1;
      const bool has_1 = (k128_1 < n_k128);
      const uint32_t s0_r0 = __shfl_sync(0xFFFFFFFFu, sfa_lane.x, grp * 2 + 0);
      const uint32_t s0_r8 = __shfl_sync(0xFFFFFFFFu, sfa_lane.x, grp * 2 + 1);
      const uint32_t s1_r0 = __shfl_sync(0xFFFFFFFFu, sfa_lane.y, grp * 2 + 0);
      const uint32_t s1_r8 = __shfl_sync(0xFFFFFFFFu, sfa_lane.y, grp * 2 + 1);

      glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q0.x, q0.y,
          static_cast<uint8_t>(s0_r0),       static_cast<uint8_t>(s0_r8),
          static_cast<uint8_t>(s0_r0 >> 8),  static_cast<uint8_t>(s0_r8 >> 8),
          sm.b[st], 0, lane, grp, t4);
      glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q0.z, q0.w,
          static_cast<uint8_t>(s0_r0 >> 16), static_cast<uint8_t>(s0_r8 >> 16),
          static_cast<uint8_t>(s0_r0 >> 24), static_cast<uint8_t>(s0_r8 >> 24),
          sm.b[st], 1, lane, grp, t4);

      uint4 nq1 = make_uint4(0u, 0u, 0u, 0u);
      if (has_1) {
        glimmer_tc::detail::ld_global_ef_256b(
            q_tiles + static_cast<size_t>(q_base + k128_1) * 1024ull + (static_cast<size_t>(lane) << 5),
            q0, nq1);
      }

      glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q1.x, q1.y,
          static_cast<uint8_t>(s1_r0),       static_cast<uint8_t>(s1_r8),
          static_cast<uint8_t>(s1_r0 >> 8),  static_cast<uint8_t>(s1_r8 >> 8),
          sm.b[st], 2, lane, grp, t4);
      glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q1.z, q1.w,
          static_cast<uint8_t>(s1_r0 >> 16), static_cast<uint8_t>(s1_r8 >> 16),
          static_cast<uint8_t>(s1_r0 >> 24), static_cast<uint8_t>(s1_r8 >> 24),
          sm.b[st], 3, lane, grp, t4);
      q1 = nq1;

      if (has_1) {
        const uint32_t s2_r0 = __shfl_sync(0xFFFFFFFFu, sfa_lane.z, grp * 2 + 0);
        const uint32_t s2_r8 = __shfl_sync(0xFFFFFFFFu, sfa_lane.z, grp * 2 + 1);
        const uint32_t s3_r0 = __shfl_sync(0xFFFFFFFFu, sfa_lane.w, grp * 2 + 0);
        const uint32_t s3_r8 = __shfl_sync(0xFFFFFFFFu, sfa_lane.w, grp * 2 + 1);

        glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q0.x, q0.y,
            static_cast<uint8_t>(s2_r0),       static_cast<uint8_t>(s2_r8),
            static_cast<uint8_t>(s2_r0 >> 8),  static_cast<uint8_t>(s2_r8 >> 8),
            sm.b[st], 4, lane, grp, t4);
        glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q0.z, q0.w,
            static_cast<uint8_t>(s2_r0 >> 16), static_cast<uint8_t>(s2_r8 >> 16),
            static_cast<uint8_t>(s2_r0 >> 24), static_cast<uint8_t>(s2_r8 >> 24),
            sm.b[st], 5, lane, grp, t4);

        if (has_next) {
          glimmer_tc::detail::ld_global_ef_256b(
              q_tiles + static_cast<size_t>(q_base + ((k256 + 1) << 1)) * 1024ull + (static_cast<size_t>(lane) << 5),
              q0, nq1);
          sfa_lane = glimmer_tc::detail::load_scale_tile_k256<P6>(s_tiles, s_base + k256 + 1, lane, bo4);
        }

        glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q1.x, q1.y,
            static_cast<uint8_t>(s3_r0),       static_cast<uint8_t>(s3_r8),
            static_cast<uint8_t>(s3_r0 >> 8),  static_cast<uint8_t>(s3_r8 >> 8),
            sm.b[st], 6, lane, grp, t4);
        glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q1.z, q1.w,
            static_cast<uint8_t>(s3_r0 >> 16), static_cast<uint8_t>(s3_r8 >> 16),
            static_cast<uint8_t>(s3_r0 >> 24), static_cast<uint8_t>(s3_r8 >> 24),
            sm.b[st], 7, lane, grp, t4);
        q1 = nq1;
      } else if (has_next) {
        glimmer_tc::detail::ld_global_ef_256b(
            q_tiles + static_cast<size_t>(q_base + ((k256 + 1) << 1)) * 1024ull + (static_cast<size_t>(lane) << 5),
            q0, q1);
        sfa_lane = glimmer_tc::detail::load_scale_tile_k256<P6>(s_tiles, s_base + k256 + 1, lane, bo4);
      }
    }
  }

  __syncthreads();
  if (!rg_valid) return;

  const int r0 = rg * 16 + grp;
  const int r8 = r0 + 8;
  const float ws0 = IS_LM_HEAD ? (uniform_s2 * pre_tanh_scale) : ((r0 < N) ? (seg_s2.get(r0) * out_scale) : 0.0f);
  const float ws8 = IS_LM_HEAD ? (uniform_s2 * pre_tanh_scale) : ((r8 < N) ? (seg_s2.get(r8) * out_scale) : 0.0f);

  #pragma unroll
  for (int t = 0; t < NT; ++t) {
    const int tok0 = (t << 3) + (t4 << 1);
    sm.out[wid][tok0 + 0][grp]     = acc[t][0] * ws0;
    sm.out[wid][tok0 + 1][grp]     = acc[t][1] * ws0;
    sm.out[wid][tok0 + 0][grp + 8] = acc[t][2] * ws8;
    sm.out[wid][tok0 + 1][grp + 8] = acc[t][3] * ws8;
  }
  __syncwarp();

  if constexpr (!IS_LM_HEAD) {
    const int r_loc = lane & 15;
    const int col   = rg * 16 + r_loc;
    if (col < N) {
      const int t_half = lane >> 4;
      for (int tok = t_half; tok < rem; tok += 2) {
        const float v = sm.out[wid][tok][r_loc];
        if constexpr (OUT_BF16) {
          if (y_bf16) y_bf16[static_cast<size_t>(m0 + tok) * N + col] = __float2bfloat16_rn(v);
        }
        if (y_f32) y_f32[static_cast<size_t>(m0 + tok) * N + col] = v;
      }
    }
  } else {
    const int col = rg * 16 + lane;
    const bool col_ok = (lane < 16 && col < N);
    const uint32_t gid = col_ok ? static_cast<uint32_t>(row_id_map ? __ldg(row_id_map + col) : col) : 0u;
    for (int tok = 0; tok < rem; ++tok) {
      uint64_t k = 0ull;
      if (col_ok) {
        const float l = glimmer_tc::detail::apply_softcap(sm.out[wid][tok][lane], softcap);
        if (y_f32) y_f32[static_cast<size_t>(m0 + tok) * N + col] = l;
        if (d_argmax_keys) k = glimmer_tc::detail::mk_argmax_key(l, gid);
      }
      if (d_argmax_keys) {
        k = glimmer_tc::detail::warp_reduce_max_u64(k);
        if (lane == 0 && k > 0ull) {
          atomicMax(reinterpret_cast<unsigned long long*>(d_argmax_keys + m0 + tok),
                    static_cast<unsigned long long>(k));
        }
      }
    }
  }
}

template <bool IS_LM_HEAD>
inline void sm8x_w4a16_f16_dispatch(
    const glimmer_tc::Nvfp4Matrix& W,
    const __half* x_f16,
    int32_t M,
    int32_t rg_beg,
    int32_t rg_end,
    float pre_tanh_scale,
    float softcap,
    __nv_bfloat16* y_bf16,
    float* y_f32,
    uint64_t* d_argmax_keys,
    float out_scale,
    cudaStream_t stream) {
  glimmer_sm8x::dispatch_w4a16_peak<IS_LM_HEAD>(
      W, nullptr, x_f16, M, rg_beg, rg_end, pre_tanh_scale, softcap,
      y_bf16, y_f32, d_argmax_keys, out_scale, stream);
}

