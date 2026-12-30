// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/glimmer/strata_glimmer_tree64_spec.cuh (inside namespace glimmer_tree64).
// =============================================================================
// 3. [B1.4] Split-Phase Bitmask64-TcTreeVerify Kernels + Zero-Copy Compactor
// =============================================================================

struct Tree64VerifyWorkspace {
  float*  d_part_m   = nullptr;  // [M_max, kHq, max_splits]
  float*  d_part_l   = nullptr;  // [M_max, kHq, max_splits]
  float*  d_part_o   = nullptr;  // [M_max, kHq, max_splits, kHd]
  int32_t max_nodes  = kTree64MaxNodes;
  int32_t max_splits = 32;

  bool init(int32_t m_max = kTree64MaxNodes, int32_t splits_max = 32) {
    destroy();
    max_nodes  = std::max<int32_t>(1, std::min<int32_t>(m_max, kTree64MaxNodes));
    max_splits = std::max<int32_t>(6, splits_max);
    const size_t ml_elems = static_cast<size_t>(max_nodes) * kHq * max_splits;
    const size_t o_elems  = ml_elems * kHd;
    if (cudaMalloc(&d_part_m, ml_elems * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_part_l, ml_elems * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_part_o, o_elems * sizeof(float)) != cudaSuccess) {
      destroy();
      return false;
    }
    return true;
  }

  void destroy() {
    if (d_part_m) { cudaFree(d_part_m); d_part_m = nullptr; }
    if (d_part_l) { cudaFree(d_part_l); d_part_l = nullptr; }
    if (d_part_o) { cudaFree(d_part_o); d_part_o = nullptr; }
  }

  ~Tree64VerifyWorkspace() { destroy(); }
};

// Choose num_splits >= 6 to saturate 2 CTAs/SM on both GB10 (48 SMs) and RTX 5090 (170 SMs).
static inline int32_t choose_tree64_num_splits(
    int32_t ctx_len, int32_t M, bool is_swa, int32_t max_splits = 32) noexcept {
  if (ctx_len <= 0) return 0;
  const int32_t eff_len = is_swa ? std::min<int32_t>(ctx_len, kSwaWindow) : ctx_len;
  const int32_t num_q_tiles = std::max<int32_t>(1, (M + 7) / 8);
  const int32_t base_ctas   = kHkv * num_q_tiles;
  const int32_t num_sms     = glimmer_hw::glimmer_device_profile().effective_sms();
  // Target >= 2 CTAs/SM co-residency (96 CTAs on GB10, 340 CTAs on RTX 5090), minimum 6 splits!
  const int32_t target_ctas = num_sms * 2;
  int32_t sp = (target_ctas + base_ctas - 1) / base_ctas;
  if (sp < 6) sp = 6;
  const int32_t max_useful = std::max<int32_t>(6, (eff_len + 31) / 32);
  if (sp > max_useful) sp = max_useful;
  if (sp > max_splits) sp = max_splits;
  return sp;
}

// Helper kernel: write M BF16TokenKV entries directly into 67-block SWA ring or linear Global KV.
// Grid: dim3(M), Block: dim3(64). 0B SMEM, 0B spills.
template <bool IS_SWA>
__global__ __launch_bounds__(64, 8)
void k_glimmer_tree64_write_kv_to_block32(
    const glimmer_attn::BF16TokenKV* __restrict__ src_kv,
    BF16Block32KV* __restrict__ dst_blocks,
    const int32_t* __restrict__ d_pos0,
    int32_t pos0_host,
    int32_t M) {
  const int32_t t = static_cast<int32_t>(blockIdx.x);
  if (t >= M) return;
  const int32_t pos0 = (d_pos0 != nullptr) ? *d_pos0 : pos0_host;
  const int32_t pos  = pos0 + t;
  const int32_t blk  = detail::wrap_block32<IS_SWA>(pos >> 5);
  const int32_t tr   = pos & 31;

  const int32_t tid  = threadIdx.x;  // 0..63 (16 uint4s x 2 heads x 2 KV)
  const int32_t is_v = tid >> 5;
  const int32_t h_kv = (tid >> 4) & 1;
  const int32_t c    = tid & 15;

  const uint4* src = reinterpret_cast<const uint4*>(
      is_v ? src_kv[t].v[h_kv] : src_kv[t].k[h_kv]);
  uint4* dst = reinterpret_cast<uint4*>(
      is_v ? dst_blocks[blk].head[h_kv].v[tr] : dst_blocks[blk].head[h_kv].k[tr]);
  dst[c] = __ldg(src + c);
}

// -----------------------------------------------------------------------------
// [B1.4] Phase A: Mask-Free Split-KV History Attention over [0..ctx_len-1]
//   Grid:  dim3(num_splits, kHkv=2, (M + 7) / 8)
//   Block: dim3(256) = 8 warps (1 warp = 1 tree node x 16 GQA Q-heads!)
//   SMEM:  49,184 B (48.03 KiB <= 48.5 KiB) -> 2 CTAs/SM on GB10 & RTX 5090!
//   Regs:  <= 128 regs/thread -> 0B spills, 2 CTAs/SM hardware co-residency!
// -----------------------------------------------------------------------------
template <bool IS_SWA, bool USE_FP16_MMA = true>
__global__ __launch_bounds__(256, 2)
void k_glimmer_tree64_phase_a_splitkv(
    const __nv_bfloat16* __restrict__ q,          // [M, kHq=32, kHd=128]
    const BF16Block32KV* __restrict__ kv_blocks,  // 67-block SWA ring or linear Global blocks
    const int32_t* __restrict__ d_tree_depth,     // [M] (depth of each tree node, 0..63; nullptr -> 0..M-1)
    const int32_t* __restrict__ d_ctx_len,        // optional device ctx_len
    int32_t ctx_len_host,
    int32_t M,
    int32_t num_splits,
    int32_t max_splits_stride,
    float   attn_scale,
    float* __restrict__ part_m,                   // [M, kHq, max_splits_stride]
    float* __restrict__ part_l,                   // [M, kHq, max_splits_stride]
    float* __restrict__ part_o) {                 // [M, kHq, max_splits_stride, kHd]
  static constexpr int32_t WARPS = 8;
  static constexpr int32_t BC    = 32;

  const int32_t sp      = static_cast<int32_t>(blockIdx.x);
  const int32_t h_kv    = static_cast<int32_t>(blockIdx.y);
  const int32_t t_block = static_cast<int32_t>(blockIdx.z) * WARPS;

  const int32_t tid     = threadIdx.x;
  const int32_t warp    = tid >> 5;
  const int32_t lane    = tid & 31;
  const int32_t groupID = lane >> 2;  // 0..7
  const int32_t tid4    = lane & 3;   // 0..3
  const int32_t m_id    = lane >> 3;  // 0..3
  const int32_t r_in_8  = lane & 7;   // 0..7

  const int32_t t       = t_block + warp;
  const bool    active  = (t < M);

  glimmer_attn::pdl_wait_prior();

  const int32_t ctx_len = (d_ctx_len != nullptr) ? *d_ctx_len : ctx_len_host;
  const int32_t hist_lo = IS_SWA ? max(0, ctx_len - (kSwaWindow - 1)) : 0;
  const int32_t k_base  = hist_lo & ~(BC - 1);  // 32-aligned superblock boundary
  const int32_t n_tiles = (ctx_len > k_base) ? ((ctx_len - k_base + BC - 1) >> 5) : 0;
  const int32_t tiles_per_split = (n_tiles + num_splits - 1) / num_splits;
  const int32_t s_beg   = k_base + sp * tiles_per_split * BC;
  const int32_t s_end   = min(ctx_len, s_beg + tiles_per_split * BC);

  // Fast empty-split exit
  if (s_beg >= s_end || n_tiles == 0) {
    if (active && tid4 == 0) {
      const int32_t h0 = h_kv * kGqaRatio + groupID;
      const int32_t h1 = h0 + 8;
      const int64_t idx0 = (static_cast<int64_t>(t) * kHq + h0) * max_splits_stride + sp;
      const int64_t idx1 = (static_cast<int64_t>(t) * kHq + h1) * max_splits_stride + sp;
      part_m[idx0] = -1.0e30f;
      part_l[idx0] = 0.0f;
      part_m[idx1] = -1.0e30f;
      part_l[idx1] = 0.0f;
    }
    glimmer_attn::pdl_launch_dependents();
    return;
  }

  // Static SMEM: 32 KiB (s_Q) + 8 KiB (s_K) + 8 KiB (s_V) = 49,152 B (EXACT 48.00 KiB -> 2 CTAs/SM!)
  __shared__ alignas(16) uint16_t s_Q[WARPS][kGqaRatio][kHd];
  __shared__ alignas(16) uint16_t s_K[BC][kHd];
  __shared__ alignas(16) uint16_t s_V[BC][kHd];

  const int32_t my_depth = active ? ((d_tree_depth != nullptr) ? __ldg(d_tree_depth + t) : t) : 0;

  // Cooperative load of each warp's 16 GQA Q heads into XOR-swizzled s_Q[warp][16][128].
  if (active) {
    const __nv_bfloat16* q_tok = q + (static_cast<int64_t>(t) * kHq + h_kv * kGqaRatio) * kHd;
#pragma unroll
    for (int32_t iter = 0; iter < 8; ++iter) {
      const int32_t idx8 = lane + iter * 32;  // 0..255 (16 heads x 16 chunks of 8)
      const int32_t g    = idx8 >> 4;         // 0..15
      const int32_t c8   = idx8 & 15;         // 0..15
      const uint4   qv   = detail::ldg_l2_256_u4(q_tok + g * kHd + c8 * 8);
      *reinterpret_cast<uint4*>(&s_Q[warp][g][detail::swz_col8(g, c8)]) =
          USE_FP16_MMA ? detail::bf16x8_u4_to_f16x8_u4(qv) : qv;
    }
  }
  __syncthreads();

  const int32_t q_pos  = ctx_len + my_depth;
  const int32_t k_lo_w = IS_SWA ? max(0, q_pos - (kSwaWindow - 1)) : 0;
  const float   scale_log2e = attn_scale * kLog2E;

  float m0 = -1.0e30f, l0 = 0.0f;
  float m1 = -1.0e30f, l1 = 0.0f;
  float o[16][4];
#pragma unroll
  for (int32_t j = 0; j < 16; ++j) {
    o[j][0] = 0.0f; o[j][1] = 0.0f; o[j][2] = 0.0f; o[j][3] = 0.0f;
  }

  const int32_t q_row_ld   = ((m_id & 1) << 3) + r_in_8;
  const int32_t k_row_base = ((m_id & 2) << 2) + r_in_8;
  const int32_t v_row_base = ((m_id & 1) << 3) + r_in_8;

  for (int32_t k0 = s_beg; k0 < s_end; k0 += BC) {
    detail::load_block32_kv_tile_256<IS_SWA, USE_FP16_MMA>(
        s_K, s_V, kv_blocks, h_kv, k0, s_end, tid);
    __syncthreads();

    const int32_t tile_hi        = min(k0 + BC, s_end);
    const bool    warp_has_valid = active && (max(k0, k_lo_w) < tile_hi);
    const bool    full_tile      = (k0 >= k_lo_w) && (k0 + BC <= s_end);

    if (warp_has_valid) {
      float s[4][4];
#pragma unroll
      for (int32_t n = 0; n < 4; ++n) {
        s[n][0] = 0.0f; s[n][1] = 0.0f; s[n][2] = 0.0f; s[n][3] = 0.0f;
      }

      // 1. S = Q * K^T via mma.m16n8k16 (FP32 accumulate, Q & K from bank-free SMEM)
#pragma unroll
      for (int32_t ko = 0; ko < 8; ++ko) {
        uint32_t a0, a1, a2, a3;
        const int32_t q_c8 = ko * 2 + (m_id >> 1);
        detail::ldmatrix_x4(a0, a1, a2, a3,
                            &s_Q[warp][q_row_ld][detail::swz_col8(q_row_ld, q_c8)]);

        const int32_t k_c8 = ko * 2 + (m_id & 1);
#pragma unroll
        for (int32_t np = 0; np < 2; ++np) {
          const int32_t k_row = np * 16 + k_row_base;
          uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
          detail::ldmatrix_x4(b0_lo, b1_lo, b0_hi, b1_hi,
                              &s_K[k_row][detail::swz_col8(k_row, k_c8)]);
          glimmer_attn::mma_m16n8k16<USE_FP16_MMA>(
              s[np * 2 + 0][0], s[np * 2 + 0][1], s[np * 2 + 0][2], s[np * 2 + 0][3],
              a0, a1, a2, a3, b0_lo, b1_lo);
          glimmer_attn::mma_m16n8k16<USE_FP16_MMA>(
              s[np * 2 + 1][0], s[np * 2 + 1][1], s[np * 2 + 1][2], s[np * 2 + 1][3],
              a0, a1, a2, a3, b0_hi, b1_hi);
        }
      }

      // 2. Mask-free fast path (or edge-tile SWA/tail mask) + FP32 online softmax
      float mt0 = -1.0e30f;
      float mt1 = -1.0e30f;
      if (full_tile) {
#pragma unroll
        for (int32_t n = 0; n < 4; ++n) {
          mt0 = fmaxf(mt0, fmaxf(s[n][0], s[n][1]));
          mt1 = fmaxf(mt1, fmaxf(s[n][2], s[n][3]));
        }
      } else {
#pragma unroll
        for (int32_t n = 0; n < 4; ++n) {
          const int32_t kp0 = k0 + n * 8 + tid4 * 2;
          if (!(kp0 >= k_lo_w && kp0 < tile_hi))         { s[n][0] = -1.0e30f; s[n][2] = -1.0e30f; }
          if (!(kp0 + 1 >= k_lo_w && kp0 + 1 < tile_hi)) { s[n][1] = -1.0e30f; s[n][3] = -1.0e30f; }
          mt0 = fmaxf(mt0, fmaxf(s[n][0], s[n][1]));
          mt1 = fmaxf(mt1, fmaxf(s[n][2], s[n][3]));
        }
      }

      mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 1));
      mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 2));
      mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 1));
      mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 2));

      const float m0_new    = fmaxf(m0, mt0);
      const float m1_new    = fmaxf(m1, mt1);
      const float neg_m0_sc = -m0_new * scale_log2e;
      const float neg_m1_sc = -m1_new * scale_log2e;

      const bool unchanged = (m0_new == m0) && (m1_new == m1) && (l0 > 0.0f) && (l1 > 0.0f);
      if (!__all_sync(0xFFFFFFFFu, unchanged)) {
        const float al0 = (l0 > 0.0f) ? exp2f((m0 - m0_new) * scale_log2e) : 0.0f;
        const float al1 = (l1 > 0.0f) ? exp2f((m1 - m1_new) * scale_log2e) : 0.0f;
        l0 *= al0;
        l1 *= al1;
#pragma unroll
        for (int32_t j = 0; j < 16; ++j) {
          o[j][0] *= al0; o[j][1] *= al0;
          o[j][2] *= al1; o[j][3] *= al1;
        }
      }
      m0 = m0_new;
      m1 = m1_new;

      float lt0 = 0.0f;
      float lt1 = 0.0f;
      if (full_tile) {
#pragma unroll
        for (int32_t ks = 0; ks < 2; ++ks) {
          const float p0 = exp2f(fmaf(s[ks * 2 + 0][0], scale_log2e, neg_m0_sc));
          const float p1 = exp2f(fmaf(s[ks * 2 + 0][1], scale_log2e, neg_m0_sc));
          const float p2 = exp2f(fmaf(s[ks * 2 + 0][2], scale_log2e, neg_m1_sc));
          const float p3 = exp2f(fmaf(s[ks * 2 + 0][3], scale_log2e, neg_m1_sc));
          const float p4 = exp2f(fmaf(s[ks * 2 + 1][0], scale_log2e, neg_m0_sc));
          const float p5 = exp2f(fmaf(s[ks * 2 + 1][1], scale_log2e, neg_m0_sc));
          const float p6 = exp2f(fmaf(s[ks * 2 + 1][2], scale_log2e, neg_m1_sc));
          const float p7 = exp2f(fmaf(s[ks * 2 + 1][3], scale_log2e, neg_m1_sc));
          lt0 += (p0 + p1) + (p4 + p5);
          lt1 += (p2 + p3) + (p6 + p7);
          s[ks][0] = __uint_as_float(glimmer_attn::pack_16x2_u32<USE_FP16_MMA>(p0, p1));
          s[ks][1] = __uint_as_float(glimmer_attn::pack_16x2_u32<USE_FP16_MMA>(p2, p3));
          s[ks][2] = __uint_as_float(glimmer_attn::pack_16x2_u32<USE_FP16_MMA>(p4, p5));
          s[ks][3] = __uint_as_float(glimmer_attn::pack_16x2_u32<USE_FP16_MMA>(p6, p7));
        }
      } else {
#pragma unroll
        for (int32_t ks = 0; ks < 2; ++ks) {
          const int32_t kp0 = k0 + ks * 16 + tid4 * 2;
          const bool v0 = (kp0     >= k_lo_w && kp0     < tile_hi);
          const bool v1 = (kp0 + 1 >= k_lo_w && kp0 + 1 < tile_hi);
          const bool v4 = (kp0 + 8 >= k_lo_w && kp0 + 8 < tile_hi);
          const bool v5 = (kp0 + 9 >= k_lo_w && kp0 + 9 < tile_hi);
          const float p0 = v0 ? exp2f(fmaf(s[ks * 2 + 0][0], scale_log2e, neg_m0_sc)) : 0.0f;
          const float p1 = v1 ? exp2f(fmaf(s[ks * 2 + 0][1], scale_log2e, neg_m0_sc)) : 0.0f;
          const float p2 = v0 ? exp2f(fmaf(s[ks * 2 + 0][2], scale_log2e, neg_m1_sc)) : 0.0f;
          const float p3 = v1 ? exp2f(fmaf(s[ks * 2 + 0][3], scale_log2e, neg_m1_sc)) : 0.0f;
          const float p4 = v4 ? exp2f(fmaf(s[ks * 2 + 1][0], scale_log2e, neg_m0_sc)) : 0.0f;
          const float p5 = v5 ? exp2f(fmaf(s[ks * 2 + 1][1], scale_log2e, neg_m0_sc)) : 0.0f;
          const float p6 = v4 ? exp2f(fmaf(s[ks * 2 + 1][2], scale_log2e, neg_m1_sc)) : 0.0f;
          const float p7 = v5 ? exp2f(fmaf(s[ks * 2 + 1][3], scale_log2e, neg_m1_sc)) : 0.0f;
          lt0 += (p0 + p1) + (p4 + p5);
          lt1 += (p2 + p3) + (p6 + p7);
          s[ks][0] = __uint_as_float(glimmer_attn::pack_16x2_u32<USE_FP16_MMA>(p0, p1));
          s[ks][1] = __uint_as_float(glimmer_attn::pack_16x2_u32<USE_FP16_MMA>(p2, p3));
          s[ks][2] = __uint_as_float(glimmer_attn::pack_16x2_u32<USE_FP16_MMA>(p4, p5));
          s[ks][3] = __uint_as_float(glimmer_attn::pack_16x2_u32<USE_FP16_MMA>(p6, p7));
        }
      }

      lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 1);
      lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 2);
      lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 1);
      lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 2);
      l0 += lt0;
      l1 += lt1;

      // 3. O += P * V via mma.m16n8k16 (FP32 accumulate)
#pragma unroll
      for (int32_t ks = 0; ks < 2; ++ks) {
        const uint32_t pa0   = __float_as_uint(s[ks][0]);
        const uint32_t pa1   = __float_as_uint(s[ks][1]);
        const uint32_t pa2   = __float_as_uint(s[ks][2]);
        const uint32_t pa3   = __float_as_uint(s[ks][3]);
        const int32_t  v_row = ks * 16 + v_row_base;
#pragma unroll
        for (int32_t jp = 0; jp < 8; ++jp) {
          const int32_t v_c8 = jp * 2 + (m_id >> 1);
          uint32_t bv0_lo, bv1_lo, bv0_hi, bv1_hi;
          detail::ldmatrix_x4_trans(bv0_lo, bv1_lo, bv0_hi, bv1_hi,
                                    &s_V[v_row][detail::swz_col8(v_row, v_c8)]);
          glimmer_attn::mma_m16n8k16<USE_FP16_MMA>(
              o[jp * 2 + 0][0], o[jp * 2 + 0][1], o[jp * 2 + 0][2], o[jp * 2 + 0][3],
              pa0, pa1, pa2, pa3, bv0_lo, bv1_lo);
          glimmer_attn::mma_m16n8k16<USE_FP16_MMA>(
              o[jp * 2 + 1][0], o[jp * 2 + 1][1], o[jp * 2 + 1][2], o[jp * 2 + 1][3],
              pa0, pa1, pa2, pa3, bv0_hi, bv1_hi);
        }
      }
    }

    if (k0 + BC < s_end) {
      __syncthreads();
    }
  }

  // Deterministic per-split store of unnormalized FP32 partials (zero atomics!)
  if (active) {
    const int32_t h0   = h_kv * kGqaRatio + groupID;
    const int32_t h1   = h0 + 8;
    const int64_t idx0 = (static_cast<int64_t>(t) * kHq + h0) * max_splits_stride + sp;
    const int64_t idx1 = (static_cast<int64_t>(t) * kHq + h1) * max_splits_stride + sp;
    if (tid4 == 0) {
      part_m[idx0] = m0;
      part_l[idx0] = l0;
      part_m[idx1] = m1;
      part_l[idx1] = l1;
    }
    float* o_dst0 = part_o + idx0 * kHd;
    float* o_dst1 = part_o + idx1 * kHd;
#pragma unroll
    for (int32_t j = 0; j < 16; ++j) {
      const int32_t d = j * 8 + tid4 * 2;
      *reinterpret_cast<float2*>(o_dst0 + d) = make_float2(o[j][0], o[j][1]);
      *reinterpret_cast<float2*>(o_dst1 + d) = make_float2(o[j][2], o[j][3]);
    }
  }

  glimmer_attn::pdl_launch_dependents();
}

// -----------------------------------------------------------------------------
// [B1.4] Phase B: Tree Self-Attention over SMEM K_tree[64]/V_tree[64] gated by
//        (s_ancestor_mask[q_row] >> kv_col) & 1ULL + Fused Deterministic Split
//        Merge + Optional Sigmoid Gate Epilogue!
//   Grid:  dim3((M + 3) / 4, kHkv=2, 1)
//   Block: dim3(128) = 4 warps (1 warp = 1 tree node x 16 GQA Q-heads!)
//   SMEM:  16 KiB (s_Q) + 16 KiB (s_K_tree) + 16 KiB (s_V_tree) + 512 B
//          (s_ancestor_mask[64]) = 49,664 B (48.50 KiB) -> 2 CTAs/SM!
//   Regs:  <= 128 regs/thr, 0B spills! (ancestor_mask NEVER in register array!)
// -----------------------------------------------------------------------------
template <bool IS_SWA, bool USE_FP16_MMA = true>
__global__ __launch_bounds__(128, 2)
void k_glimmer_tree64_phase_b_self_reduce(
    const __nv_bfloat16* __restrict__ q,               // [M, kHq=32, kHd=128]
    const __nv_bfloat16* __restrict__ gate,            // optional [M, gate_stride]
    int32_t gate_stride,
    const glimmer_attn::BF16TokenKV* __restrict__ tree_kv_stage,  // optional [M] (nullptr -> read kv_blocks at ctx_len+r)
    const BF16Block32KV* __restrict__ kv_blocks,       // used when tree_kv_stage == nullptr
    const uint64_t* __restrict__ d_ancestor_mask,      // [M] uint64_t bitmask
    const int32_t* __restrict__ d_ctx_len,
    int32_t ctx_len_host,
    int32_t M,
    int32_t num_splits,
    int32_t max_splits_stride,
    float   attn_scale,
    const float* __restrict__ part_m,                  // [M, kHq, max_splits_stride]
    const float* __restrict__ part_l,                  // [M, kHq, max_splits_stride]
    const float* __restrict__ part_o,                  // [M, kHq, max_splits_stride, kHd]
    __nv_bfloat16* __restrict__ attn_out,              // [M, kHq, kHd] BF16 (may be nullptr if only fp32 needed)
    float* __restrict__ attn_out_fp32 = nullptr,       // optional [M, kHq, kHd] FP32
    __half* __restrict__ pre_f16_out = nullptr) {      // optional [M, kHq, kHd] FP16
  static constexpr int32_t WARPS = 4;

  const int32_t t_block = static_cast<int32_t>(blockIdx.x) * WARPS;
  const int32_t h_kv    = static_cast<int32_t>(blockIdx.y);

  const int32_t tid     = threadIdx.x;  // 0..127
  const int32_t warp    = tid >> 5;     // 0..3
  const int32_t lane    = tid & 31;
  const int32_t groupID = lane >> 2;    // 0..7
  const int32_t tid4    = lane & 3;     // 0..3
  const int32_t m_id    = lane >> 3;    // 0..3
  const int32_t r_in_8  = lane & 7;     // 0..7

  const int32_t t       = t_block + warp;
  const bool    active  = (t < M);

  glimmer_attn::pdl_wait_prior();

  const int32_t ctx_len = (d_ctx_len != nullptr) ? *d_ctx_len : ctx_len_host;

  // EXACT 48.50 KiB dynamic SMEM (49,664 B -> 2 CTAs/SM on GB10 & RTX 5090!)
  // Uses extern __shared__ so sm_120a / sm_121a allows > 48 KiB cleanly via cudaFuncSetAttribute.
  extern __shared__ __align__(16) uint8_t s_phase_b_raw[];
  uint16_t (*s_Q)[kGqaRatio][kHd] = reinterpret_cast<uint16_t (*)[kGqaRatio][kHd]>(s_phase_b_raw);
  uint16_t (*s_K_tree)[kHd]       = reinterpret_cast<uint16_t (*)[kHd]>(s_phase_b_raw + 16384);
  uint16_t (*s_V_tree)[kHd]       = reinterpret_cast<uint16_t (*)[kHd]>(s_phase_b_raw + 32768);
  uint64_t* s_ancestor_mask       = reinterpret_cast<uint64_t*>(s_phase_b_raw + 49152);  // 512 B in SMEM!

  // 1. Load uint64_t ancestor_mask[64] into 512 B SMEM (threads 0..63, 1 load/thr)
  if (tid < kTree64MaxNodes) {
    uint64_t msk = (tid < M) ? __ldg(d_ancestor_mask + tid) : 0ULL;
    // Mask off any bits >= M defensively so out-of-range tree slots never contribute
    if (M < 64) msk &= ((1ULL << M) - 1ULL);
    s_ancestor_mask[tid] = msk;
  }

  // 2. Cooperative load of ALL M <= 64 tree K & V rows into s_K_tree[64][128], s_V_tree[64][128]
  //    128 threads x 8 iterations = 1,024 uint4 loads (64 rows x 16 chunks of 8 elems)
  {
    const int32_t r0      = tid >> 4;  // 0..7
    const int32_t c8      = tid & 15;  // 0..15
    const int32_t col_swz = detail::swz_col8(r0, c8);
    const uint4   z       = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll 1
    for (int32_t it = 0; it < 8; ++it) {
      const int32_t r = r0 + it * 8;  // (r & 7) == (r0 & 7) -> col_swz invariant!
      if (r < M) {
        const void* src_k;
        const void* src_v;
        if (tree_kv_stage != nullptr) {
          src_k = tree_kv_stage[r].k[h_kv] + c8 * 8;
          src_v = tree_kv_stage[r].v[h_kv] + c8 * 8;
        } else {
          const int32_t pos   = ctx_len + r;
          const int32_t b_idx = detail::wrap_block32<IS_SWA>(pos >> 5);
          const int32_t tr    = pos & 31;
          src_k = kv_blocks[b_idx].head[h_kv].k[tr] + c8 * 8;
          src_v = kv_blocks[b_idx].head[h_kv].v[tr] + c8 * 8;
        }
        const uint4 ku = detail::ldg_l2_256_u4(src_k);
        const uint4 vu = detail::ldg_l2_256_u4(src_v);
        *reinterpret_cast<uint4*>(&s_K_tree[r][col_swz]) =
            USE_FP16_MMA ? detail::bf16x8_u4_to_f16x8_u4(ku) : ku;
        *reinterpret_cast<uint4*>(&s_V_tree[r][col_swz]) =
            USE_FP16_MMA ? detail::bf16x8_u4_to_f16x8_u4(vu) : vu;
      } else {
        *reinterpret_cast<uint4*>(&s_K_tree[r][col_swz]) = z;
        *reinterpret_cast<uint4*>(&s_V_tree[r][col_swz]) = z;
      }
    }
  }

  // 3. Cooperative load of each warp's 16 GQA Q heads into s_Q[warp][16][128]
  if (active) {
    const __nv_bfloat16* q_tok = q + (static_cast<int64_t>(t) * kHq + h_kv * kGqaRatio) * kHd;
#pragma unroll
    for (int32_t iter = 0; iter < 8; ++iter) {
      const int32_t idx8 = lane + iter * 32;
      const int32_t g    = idx8 >> 4;
      const int32_t c8   = idx8 & 15;
      const uint4   qv   = detail::ldg_l2_256_u4(q_tok + g * kHd + c8 * 8);
      *reinterpret_cast<uint4*>(&s_Q[warp][g][detail::swz_col8(g, c8)]) =
          USE_FP16_MMA ? detail::bf16x8_u4_to_f16x8_u4(qv) : qv;
    }
  }
  __syncthreads();

  if (!active) {
    glimmer_attn::pdl_launch_dependents();
    return;
  }

  const float   scale_log2e = attn_scale * kLog2E;
  const int32_t q_row_ld    = ((m_id & 1) << 3) + r_in_8;
  const int32_t k_row_base  = ((m_id & 2) << 2) + r_in_8;
  const int32_t v_row_base  = ((m_id & 1) << 3) + r_in_8;

  float m0 = -1.0e30f, l0 = 0.0f;
  float m1 = -1.0e30f, l1 = 0.0f;
  float o[16][4];
#pragma unroll
  for (int32_t j = 0; j < 16; ++j) {
    o[j][0] = 0.0f; o[j][1] = 0.0f; o[j][2] = 0.0f; o[j][3] = 0.0f;
  }

  // 4. Tree self-attention over SMEM K_tree[64]/V_tree[64] in 2 x 32-col passes!
  //    Reads s_ancestor_mask[t] directly from 512 B SMEM (zero register array!).
  const int32_t n_halves = (M > 32) ? 2 : 1;
  for (int32_t half = 0; half < n_halves; ++half) {
    const int32_t  kv_base = half * 32;
    const uint32_t mask32  = static_cast<uint32_t>((s_ancestor_mask[t] >> kv_base) & 0xFFFFFFFFULL);
    if (mask32 == 0u) continue;  // Zero-work skip if no ancestors in upper half [32..63]!

    float s[4][4];
#pragma unroll
    for (int32_t n = 0; n < 4; ++n) {
      s[n][0] = 0.0f; s[n][1] = 0.0f; s[n][2] = 0.0f; s[n][3] = 0.0f;
    }

    // S_tree = Q * K_tree[kv_base..kv_base+31]^T via mma.m16n8k16 (FP32 accum)
#pragma unroll
    for (int32_t ko = 0; ko < 8; ++ko) {
      uint32_t a0, a1, a2, a3;
      const int32_t q_c8 = ko * 2 + (m_id >> 1);
      detail::ldmatrix_x4(a0, a1, a2, a3,
                          &s_Q[warp][q_row_ld][detail::swz_col8(q_row_ld, q_c8)]);

      const int32_t k_c8 = ko * 2 + (m_id & 1);
#pragma unroll
      for (int32_t np = 0; np < 2; ++np) {
        const int32_t k_row = kv_base + np * 16 + k_row_base;
        uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
        detail::ldmatrix_x4(b0_lo, b1_lo, b0_hi, b1_hi,
                            &s_K_tree[k_row][detail::swz_col8(k_row, k_c8)]);
        glimmer_attn::mma_m16n8k16<USE_FP16_MMA>(
            s[np * 2 + 0][0], s[np * 2 + 0][1], s[np * 2 + 0][2], s[np * 2 + 0][3],
            a0, a1, a2, a3, b0_lo, b1_lo);
        glimmer_attn::mma_m16n8k16<USE_FP16_MMA>(
            s[np * 2 + 1][0], s[np * 2 + 1][1], s[np * 2 + 1][2], s[np * 2 + 1][3],
            a0, a1, a2, a3, b0_hi, b1_hi);
      }
    }

    // Exact bitmask64 gating: (s_ancestor_mask[q_row] >> kv_col) & 1ULL
    float mt0 = -1.0e30f;
    float mt1 = -1.0e30f;
#pragma unroll
    for (int32_t n = 0; n < 4; ++n) {
      const int32_t c0 = n * 8 + tid4 * 2;
      const bool v0 = ((mask32 >> c0) & 1u) != 0u;
      const bool v1 = ((mask32 >> (c0 + 1)) & 1u) != 0u;
      if (!v0) { s[n][0] = -1.0e30f; s[n][2] = -1.0e30f; }
      if (!v1) { s[n][1] = -1.0e30f; s[n][3] = -1.0e30f; }
      mt0 = fmaxf(mt0, fmaxf(s[n][0], s[n][1]));
      mt1 = fmaxf(mt1, fmaxf(s[n][2], s[n][3]));
    }

    mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 1));
    mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 2));
    mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 1));
    mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 2));

    const float m0_new    = fmaxf(m0, mt0);
    const float m1_new    = fmaxf(m1, mt1);
    const float neg_m0_sc = -m0_new * scale_log2e;
    const float neg_m1_sc = -m1_new * scale_log2e;

    const bool unchanged = (m0_new == m0) && (m1_new == m1) && (l0 > 0.0f) && (l1 > 0.0f);
    if (!__all_sync(0xFFFFFFFFu, unchanged)) {
      const float al0 = (l0 > 0.0f) ? exp2f((m0 - m0_new) * scale_log2e) : 0.0f;
      const float al1 = (l1 > 0.0f) ? exp2f((m1 - m1_new) * scale_log2e) : 0.0f;
      l0 *= al0;
      l1 *= al1;
#pragma unroll
      for (int32_t j = 0; j < 16; ++j) {
        o[j][0] *= al0; o[j][1] *= al0;
        o[j][2] *= al1; o[j][3] *= al1;
      }
    }
    m0 = m0_new;
    m1 = m1_new;

    float lt0 = 0.0f;
    float lt1 = 0.0f;
#pragma unroll
    for (int32_t ks = 0; ks < 2; ++ks) {
      const int32_t c0 = ks * 16 + tid4 * 2;
      const bool v0 = ((mask32 >> c0) & 1u) != 0u;
      const bool v1 = ((mask32 >> (c0 + 1)) & 1u) != 0u;
      const bool v4 = ((mask32 >> (c0 + 8)) & 1u) != 0u;
      const bool v5 = ((mask32 >> (c0 + 9)) & 1u) != 0u;
      const float p0 = v0 ? exp2f(fmaf(s[ks * 2 + 0][0], scale_log2e, neg_m0_sc)) : 0.0f;
      const float p1 = v1 ? exp2f(fmaf(s[ks * 2 + 0][1], scale_log2e, neg_m0_sc)) : 0.0f;
      const float p2 = v0 ? exp2f(fmaf(s[ks * 2 + 0][2], scale_log2e, neg_m1_sc)) : 0.0f;
      const float p3 = v1 ? exp2f(fmaf(s[ks * 2 + 0][3], scale_log2e, neg_m1_sc)) : 0.0f;
      const float p4 = v4 ? exp2f(fmaf(s[ks * 2 + 1][0], scale_log2e, neg_m0_sc)) : 0.0f;
      const float p5 = v5 ? exp2f(fmaf(s[ks * 2 + 1][1], scale_log2e, neg_m0_sc)) : 0.0f;
      const float p6 = v4 ? exp2f(fmaf(s[ks * 2 + 1][2], scale_log2e, neg_m1_sc)) : 0.0f;
      const float p7 = v5 ? exp2f(fmaf(s[ks * 2 + 1][3], scale_log2e, neg_m1_sc)) : 0.0f;
      lt0 += (p0 + p1) + (p4 + p5);
      lt1 += (p2 + p3) + (p6 + p7);
      s[ks][0] = __uint_as_float(glimmer_attn::pack_16x2_u32<USE_FP16_MMA>(p0, p1));
      s[ks][1] = __uint_as_float(glimmer_attn::pack_16x2_u32<USE_FP16_MMA>(p2, p3));
      s[ks][2] = __uint_as_float(glimmer_attn::pack_16x2_u32<USE_FP16_MMA>(p4, p5));
      s[ks][3] = __uint_as_float(glimmer_attn::pack_16x2_u32<USE_FP16_MMA>(p6, p7));
    }

    lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 1);
    lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 2);
    lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 1);
    lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 2);
    l0 += lt0;
    l1 += lt1;

    // O_tree += P_tree * V_tree[kv_base..kv_base+31] via mma.m16n8k16 (FP32 accum)
#pragma unroll
    for (int32_t ks = 0; ks < 2; ++ks) {
      const uint32_t pa0   = __float_as_uint(s[ks][0]);
      const uint32_t pa1   = __float_as_uint(s[ks][1]);
      const uint32_t pa2   = __float_as_uint(s[ks][2]);
      const uint32_t pa3   = __float_as_uint(s[ks][3]);
      const int32_t  v_row = kv_base + ks * 16 + v_row_base;
#pragma unroll
      for (int32_t jp = 0; jp < 8; ++jp) {
        const int32_t v_c8 = jp * 2 + (m_id >> 1);
        uint32_t bv0_lo, bv1_lo, bv0_hi, bv1_hi;
        detail::ldmatrix_x4_trans(bv0_lo, bv1_lo, bv0_hi, bv1_hi,
                                  &s_V_tree[v_row][detail::swz_col8(v_row, v_c8)]);
        glimmer_attn::mma_m16n8k16<USE_FP16_MMA>(
            o[jp * 2 + 0][0], o[jp * 2 + 0][1], o[jp * 2 + 0][2], o[jp * 2 + 0][3],
            pa0, pa1, pa2, pa3, bv0_lo, bv1_lo);
        glimmer_attn::mma_m16n8k16<USE_FP16_MMA>(
            o[jp * 2 + 1][0], o[jp * 2 + 1][1], o[jp * 2 + 1][2], o[jp * 2 + 1][3],
            pa0, pa1, pa2, pa3, bv0_hi, bv1_hi);
      }
    }
  }

  // 5. Fused Deterministic Online-Softmax Epilogue: Merge Phase A History Splits
  //    (sp = 0 .. num_splits-1 in fixed exact order) with Phase B Tree Self-Attn!
  const int32_t h0 = h_kv * kGqaRatio + groupID;
  const int32_t h1 = h0 + 8;

  if (num_splits > 0 && ctx_len > 0 && part_m != nullptr && part_l != nullptr && part_o != nullptr) {
    const int64_t base0 = (static_cast<int64_t>(t) * kHq + h0) * max_splits_stride;
    const int64_t base1 = (static_cast<int64_t>(t) * kHq + h1) * max_splits_stride;

    // Pass 5a: find global max across Phase B + all Phase A splits
    float mg0 = m0;
    float mg1 = m1;
#pragma unroll 1
    for (int32_t sp = 0; sp < num_splits; ++sp) {
      const float pl0 = __ldg(part_l + base0 + sp);
      const float pl1 = __ldg(part_l + base1 + sp);
      if (pl0 > 0.0f) mg0 = fmaxf(mg0, __ldg(part_m + base0 + sp));
      if (pl1 > 0.0f) mg1 = fmaxf(mg1, __ldg(part_m + base1 + sp));
    }

    // Rescale Phase B accumulator once to mg0 / mg1
    const float a_tree0 = (l0 > 0.0f) ? exp2f((m0 - mg0) * scale_log2e) : 0.0f;
    const float a_tree1 = (l1 > 0.0f) ? exp2f((m1 - mg1) * scale_log2e) : 0.0f;
    l0 *= a_tree0;
    l1 *= a_tree1;
#pragma unroll
    for (int32_t j = 0; j < 16; ++j) {
      o[j][0] *= a_tree0; o[j][1] *= a_tree0;
      o[j][2] *= a_tree1; o[j][3] *= a_tree1;
    }

    // Pass 5b: accumulate Phase A splits deterministically in order sp = 0..num_splits-1
#pragma unroll 1
    for (int32_t sp = 0; sp < num_splits; ++sp) {
      const float pl0 = __ldg(part_l + base0 + sp);
      const float pl1 = __ldg(part_l + base1 + sp);
      const float al0 = (pl0 > 0.0f) ? exp2f((__ldg(part_m + base0 + sp) - mg0) * scale_log2e) : 0.0f;
      const float al1 = (pl1 > 0.0f) ? exp2f((__ldg(part_m + base1 + sp) - mg1) * scale_log2e) : 0.0f;
      l0 += pl0 * al0;
      l1 += pl1 * al1;

      if (pl0 > 0.0f) {
        const float* po0 = part_o + (base0 + sp) * kHd;
#pragma unroll
        for (int32_t j = 0; j < 16; ++j) {
          const int32_t d = j * 8 + tid4 * 2;
          const float2 v0 = __ldg(reinterpret_cast<const float2*>(po0 + d));
          o[j][0] = fmaf(v0.x, al0, o[j][0]);
          o[j][1] = fmaf(v0.y, al0, o[j][1]);
        }
      }
      if (pl1 > 0.0f) {
        const float* po1 = part_o + (base1 + sp) * kHd;
#pragma unroll
        for (int32_t j = 0; j < 16; ++j) {
          const int32_t d = j * 8 + tid4 * 2;
          const float2 v1 = __ldg(reinterpret_cast<const float2*>(po1 + d));
          o[j][2] = fmaf(v1.x, al1, o[j][2]);
          o[j][3] = fmaf(v1.y, al1, o[j][3]);
        }
      }
    }
  }

  // 6. Final Normalization + Optional Sigmoid Gate -> BF16 / FP32 / FP16
  const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;

  __nv_bfloat16* out_row0 = attn_out      ? (attn_out      + (static_cast<int64_t>(t) * kHq + h0) * kHd) : nullptr;
  __nv_bfloat16* out_row1 = attn_out      ? (attn_out      + (static_cast<int64_t>(t) * kHq + h1) * kHd) : nullptr;
  float*         f32_row0 = attn_out_fp32 ? (attn_out_fp32 + (static_cast<int64_t>(t) * kHq + h0) * kHd) : nullptr;
  float*         f32_row1 = attn_out_fp32 ? (attn_out_fp32 + (static_cast<int64_t>(t) * kHq + h1) * kHd) : nullptr;
  __half*        f16_row0 = pre_f16_out   ? (pre_f16_out   + (static_cast<int64_t>(t) * kHq + h0) * kHd) : nullptr;
  __half*        f16_row1 = pre_f16_out   ? (pre_f16_out   + (static_cast<int64_t>(t) * kHq + h1) * kHd) : nullptr;

  const __nv_bfloat16* g_row0 = gate ? (gate + static_cast<int64_t>(t) * gate_stride + h0 * kHd) : nullptr;
  const __nv_bfloat16* g_row1 = gate ? (gate + static_cast<int64_t>(t) * gate_stride + h1 * kHd) : nullptr;

#pragma unroll
  for (int32_t j = 0; j < 16; ++j) {
    const int32_t d = j * 8 + tid4 * 2;
    float y0 = o[j][0] * inv_l0;
    float y1 = o[j][1] * inv_l0;
    float y2 = o[j][2] * inv_l1;
    float y3 = o[j][3] * inv_l1;
    if (gate != nullptr) {
      const float2 g0 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(g_row0 + d)));
      const float2 g1 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(g_row1 + d)));
      y0 *= glimmer_attn::fast_sigmoid(g0.x);
      y1 *= glimmer_attn::fast_sigmoid(g0.y);
      y2 *= glimmer_attn::fast_sigmoid(g1.x);
      y3 *= glimmer_attn::fast_sigmoid(g1.y);
    }
    if (f32_row0 != nullptr) {
      *reinterpret_cast<float2*>(f32_row0 + d) = make_float2(y0, y1);
      *reinterpret_cast<float2*>(f32_row1 + d) = make_float2(y2, y3);
    }
    if (out_row0 != nullptr || f16_row0 != nullptr) {
      const __nv_bfloat162 b0 = __floats2bfloat162_rn(y0, y1);
      const __nv_bfloat162 b1 = __floats2bfloat162_rn(y2, y3);
      if (out_row0 != nullptr) {
        *reinterpret_cast<__nv_bfloat162*>(out_row0 + d) = b0;
        *reinterpret_cast<__nv_bfloat162*>(out_row1 + d) = b1;
      }
      if (f16_row0 != nullptr) {
        *reinterpret_cast<__half2*>(f16_row0 + d) = glimmer_attn::bf16x2_to_f16x2_clamped(b0);
        *reinterpret_cast<__half2*>(f16_row1 + d) = glimmer_attn::bf16x2_to_f16x2_clamped(b1);
      }
    }
  }

  glimmer_attn::pdl_launch_dependents();
}

// -----------------------------------------------------------------------------
// Zero-Copy Accepted-Slot KV Compactor (67-block SWA ring or linear Global KV)
//   - Accepts verified path d_accepted_nids[0..n_accept-1] (strictly ascending
//     node IDs because parent[i] < i => accepted_nids[d] >= d ALWAYS!).
//   - Mode 1 (tree_kv_stage == nullptr, in-place 67-block ring compaction):
//     Skips EVERY slot where accepted_nids[d] == d (ZERO COPY on primary chain!),
//     and copies ONLY branched slots in ascending d order (0 overwrite hazard!).
//   - Mode 2 (tree_kv_stage != nullptr):
//     Scatters ONLY the n_accept accepted slots from staging directly into ring.
//   Grid: dim3(1) (for in-place ordering safety) or dim3(n_accept) when staged.
//   Block: dim3(64), 0B SMEM, 0B spills.
// -----------------------------------------------------------------------------
template <bool IS_SWA>
__global__ __launch_bounds__(64, 8)
void k_glimmer_tree64_compact_accepted_kv(
    BF16Block32KV* __restrict__ kv_blocks,
    const glimmer_attn::BF16TokenKV* __restrict__ tree_kv_stage,  // nullptr => in-place zero-copy!
    const int32_t* __restrict__ d_accepted_nids,                  // [n_accept]
    const int32_t* __restrict__ d_n_accept,
    int32_t n_accept_host,
    const int32_t* __restrict__ d_pos0,
    int32_t pos0_host) {
  const int32_t pos0     = (d_pos0 != nullptr) ? *d_pos0 : pos0_host;
  const int32_t n_accept = (d_n_accept != nullptr) ? *d_n_accept : n_accept_host;
  if (n_accept <= 0) return;

  const int32_t tid  = threadIdx.x;  // 0..63 (16 uint4s x 2 heads x 2 KV = 1024 B/token)
  const int32_t is_v = tid >> 5;
  const int32_t h_kv = (tid >> 4) & 1;
  const int32_t c    = tid & 15;

  if (tree_kv_stage != nullptr) {
    // Staged scatter: parallel across CTAs (blockIdx.x == d)
    const int32_t d = static_cast<int32_t>(blockIdx.x);
    if (d >= n_accept) return;
    const int32_t nid = __ldg(d_accepted_nids + d);
    const int32_t dst_pos = pos0 + d;
    const int32_t dst_blk = detail::wrap_block32<IS_SWA>(dst_pos >> 5);
    const int32_t dst_tr  = dst_pos & 31;
    const uint4* src = reinterpret_cast<const uint4*>(
        is_v ? tree_kv_stage[nid].v[h_kv] : tree_kv_stage[nid].k[h_kv]);
    uint4* dst = reinterpret_cast<uint4*>(
        is_v ? kv_blocks[dst_blk].head[h_kv].v[dst_tr] : kv_blocks[dst_blk].head[h_kv].k[dst_tr]);
    dst[c] = __ldg(src + c);
  } else {
    // In-place zero-copy compaction (1 CTA = 64 threads, sequential in d = 0..n_accept-1
    // guarantees zero RAW hazard since accepted_nids[d] >= d for every valid DAG!).
    if (blockIdx.x != 0) return;
    for (int32_t d = 0; d < n_accept; ++d) {
      const int32_t nid = __ldg(d_accepted_nids + d);
      if (nid == d) continue;  // TRUE ZERO-COPY: already in final slot pos0 + d!
      const int32_t src_pos = pos0 + nid;
      const int32_t dst_pos = pos0 + d;
      const int32_t src_blk = detail::wrap_block32<IS_SWA>(src_pos >> 5);
      const int32_t dst_blk = detail::wrap_block32<IS_SWA>(dst_pos >> 5);
      const int32_t src_tr  = src_pos & 31;
      const int32_t dst_tr  = dst_pos & 31;
      const uint4* src = reinterpret_cast<const uint4*>(
          is_v ? kv_blocks[src_blk].head[h_kv].v[src_tr] : kv_blocks[src_blk].head[h_kv].k[src_tr]);
      uint4* dst = reinterpret_cast<uint4*>(
          is_v ? kv_blocks[dst_blk].head[h_kv].v[dst_tr] : kv_blocks[dst_blk].head[h_kv].k[dst_tr]);
      dst[c] = __ldg(src + c);
      __syncthreads();
    }
  }
}

// Public unified Split-Phase Bitmask64-TcTreeVerify Launcher
template <bool IS_SWA, bool USE_FP16_MMA = true>
static inline cudaError_t launch_bitmask64_tc_tree_verify(
    const __nv_bfloat16* q,
    const __nv_bfloat16* gate,
    int32_t gate_stride,
    const BF16Block32KV* kv_blocks,
    const glimmer_attn::BF16TokenKV* tree_kv_stage,
    const uint64_t* d_ancestor_mask,
    const int32_t* d_tree_depth,
    const int32_t* d_ctx_len,
    int32_t ctx_len_host,
    int32_t M,
    Tree64VerifyWorkspace& ws,
    __nv_bfloat16* attn_out,
    float* attn_out_fp32 = nullptr,
    __half* pre_f16_out = nullptr,
    float attn_scale = kAttnScale,
    int32_t num_splits_override = 0,
    cudaStream_t stream = nullptr) {
  if (M <= 0 || M > kTree64MaxNodes) return cudaErrorInvalidValue;
  // In CUDA-Graph / device-ctx mode (d_ctx_len != nullptr), ctx_len_host may be 0 or an
  // initial hint; supply an effective split upper-bound so Phase A always launches and
  // computes its exact runtime split layout from *d_ctx_len without dropping history KV!
  const int32_t split_ctx =
      (d_ctx_len != nullptr)
          ? std::max<int32_t>(ctx_len_host, IS_SWA ? kSwaWindow : kSwaWindow * 4)
          : ctx_len_host;
  const int32_t num_splits = (num_splits_override > 0)
                                 ? std::min<int32_t>(num_splits_override, ws.max_splits)
                                 : choose_tree64_num_splits(split_ctx, M, IS_SWA, ws.max_splits);

  if (num_splits > 0 && (ctx_len_host > 0 || d_ctx_len != nullptr)) {
    const dim3 grid_a(static_cast<uint32_t>(num_splits), kHkv, static_cast<uint32_t>((M + 7) / 8));
    const dim3 block_a(256);
    glimmer_attn::launch_kernel_pdl(
        k_glimmer_tree64_phase_a_splitkv<IS_SWA, USE_FP16_MMA>, grid_a, block_a, 0, stream,
        q, kv_blocks, d_tree_depth, d_ctx_len, ctx_len_host,
        M, num_splits, ws.max_splits, attn_scale,
        ws.d_part_m, ws.d_part_l, ws.d_part_o);
    cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) return ce;
  }

  static constexpr size_t kPhaseBSmemBytes = 49664;  // 48.50 KiB <= 101,376 B (99 KiB)
  static_assert(kPhaseBSmemBytes <= 101376, "Phase B SMEM must be <= 99 KiB");
  cudaError_t attr_err = cudaFuncSetAttribute(
      k_glimmer_tree64_phase_b_self_reduce<IS_SWA, USE_FP16_MMA>,
      cudaFuncAttributeMaxDynamicSharedMemorySize,
      static_cast<int>(kPhaseBSmemBytes));
  if (attr_err != cudaSuccess) return attr_err;

  const dim3 grid_b(static_cast<uint32_t>((M + 3) / 4), kHkv, 1);
  const dim3 block_b(128);
  glimmer_attn::launch_kernel_pdl(
      k_glimmer_tree64_phase_b_self_reduce<IS_SWA, USE_FP16_MMA>, grid_b, block_b, kPhaseBSmemBytes, stream,
      q, gate, gate_stride, tree_kv_stage, kv_blocks, d_ancestor_mask,
      d_ctx_len, ctx_len_host, M, num_splits, ws.max_splits, attn_scale,
      ws.d_part_m, ws.d_part_l, ws.d_part_o,
      attn_out, attn_out_fp32, pre_f16_out);
  return cudaGetLastError();
}

// -----------------------------------------------------------------------------
// Wave 9 Canonical 128x16 BF16Block16KV Phase-A Adapter & Unified Launcher
//   Directly reads strata_glimmer_flash.cu's canonical 128x16 SWA-2048 ring
//   (glimmer_attn::BF16Block16KV) + staged tree_kv_stage[64] with ZERO clobber
//   at any wraparound boundary (48.00 / 48.50 KiB SMEM -> 2 CTAs/SM, 0B spills!)
// -----------------------------------------------------------------------------
template <bool IS_SWA, bool USE_FP16_MMA = true>
__global__ __launch_bounds__(256, 2)
void k_glimmer_tree64_phase_a_splitkv_blk16(
    const __nv_bfloat16* __restrict__ q,
    const glimmer_attn::BF16Block16KV* __restrict__ kv_blocks,
    const int32_t* __restrict__ d_tree_depth,
    const int32_t* __restrict__ d_ctx_len,
    int32_t ctx_len_host,
    int32_t M,
    int32_t num_splits,
    int32_t max_splits_stride,
    float   attn_scale,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o) {
  static constexpr int32_t WARPS = 8;
  static constexpr int32_t BC    = 32;

  const int32_t sp      = static_cast<int32_t>(blockIdx.x);
  const int32_t h_kv    = static_cast<int32_t>(blockIdx.y);
  const int32_t t_block = static_cast<int32_t>(blockIdx.z) * WARPS;

  const int32_t tid     = threadIdx.x;
  const int32_t warp    = tid >> 5;
  const int32_t lane    = tid & 31;
  const int32_t groupID = lane >> 2;
  const int32_t tid4    = lane & 3;
  const int32_t m_id    = lane >> 3;
  const int32_t r_in_8  = lane & 7;

  const int32_t t       = t_block + warp;
  const bool    active  = (t < M);

  glimmer_attn::pdl_wait_prior();

  const int32_t ctx_len = (d_ctx_len != nullptr) ? *d_ctx_len : ctx_len_host;
  const int32_t hist_lo = IS_SWA ? max(0, ctx_len - (kSwaWindow - 1)) : 0;
  const int32_t k_base  = hist_lo & ~(BC - 1);
  const int32_t n_tiles = (ctx_len > k_base) ? ((ctx_len - k_base + BC - 1) >> 5) : 0;
  const int32_t tiles_per_split = (n_tiles + num_splits - 1) / num_splits;
  const int32_t s_beg   = k_base + sp * tiles_per_split * BC;
  const int32_t s_end   = min(ctx_len, s_beg + tiles_per_split * BC);

  if (s_beg >= s_end || n_tiles == 0) {
    if (active && tid4 == 0) {
      const int32_t h0 = h_kv * kGqaRatio + groupID;
      const int32_t h1 = h0 + 8;
      const int64_t idx0 = (static_cast<int64_t>(t) * kHq + h0) * max_splits_stride + sp;
      const int64_t idx1 = (static_cast<int64_t>(t) * kHq + h1) * max_splits_stride + sp;
      part_m[idx0] = -1.0e30f;
      part_l[idx0] = 0.0f;
      part_m[idx1] = -1.0e30f;
      part_l[idx1] = 0.0f;
    }
    glimmer_attn::pdl_launch_dependents();
    return;
  }

  __shared__ alignas(16) uint16_t s_Q[WARPS][kGqaRatio][kHd];
  __shared__ alignas(16) uint16_t s_K[BC][kHd];
  __shared__ alignas(16) uint16_t s_V[BC][kHd];

  const int32_t my_depth = active ? ((d_tree_depth != nullptr) ? __ldg(d_tree_depth + t) : t) : 0;

  if (active) {
    const __nv_bfloat16* q_tok = q + (static_cast<int64_t>(t) * kHq + h_kv * kGqaRatio) * kHd;
#pragma unroll
    for (int32_t iter = 0; iter < 8; ++iter) {
      const int32_t idx8 = lane + iter * 32;
      const int32_t g    = idx8 >> 4;
      const int32_t c8   = idx8 & 15;
      const uint4   qv   = detail::ldg_l2_256_u4(q_tok + g * kHd + c8 * 8);
      *reinterpret_cast<uint4*>(&s_Q[warp][g][detail::swz_col8(g, c8)]) =
          USE_FP16_MMA ? detail::bf16x8_u4_to_f16x8_u4(qv) : qv;
    }
  }
  __syncthreads();

  const int32_t q_pos  = ctx_len + my_depth;
  const int32_t k_lo_w = IS_SWA ? max(0, q_pos - (kSwaWindow - 1)) : 0;
  const float   scale_log2e = attn_scale * kLog2E;

  float m0 = -1.0e30f, l0 = 0.0f;
  float m1 = -1.0e30f, l1 = 0.0f;
  float o[16][4];
#pragma unroll
  for (int32_t j = 0; j < 16; ++j) {
    o[j][0] = 0.0f; o[j][1] = 0.0f; o[j][2] = 0.0f; o[j][3] = 0.0f;
  }

  const int32_t q_row_ld   = ((m_id & 1) << 3) + r_in_8;
  const int32_t k_row_base = ((m_id & 2) << 2) + r_in_8;
  const int32_t v_row_base = ((m_id & 1) << 3) + r_in_8;

  for (int32_t k0 = s_beg; k0 < s_end; k0 += BC) {
    detail::load_block16_pair_kv_tile_256<IS_SWA, USE_FP16_MMA>(
        s_K, s_V, kv_blocks, h_kv, k0, s_end, tid);
    __syncthreads();

    const int32_t tile_hi        = min(k0 + BC, s_end);
    const bool    warp_has_valid = active && (max(k0, k_lo_w) < tile_hi);
    const bool    full_tile      = (k0 >= k_lo_w) && (k0 + BC <= s_end);

    if (warp_has_valid) {
      float s[4][4];
#pragma unroll
      for (int32_t n = 0; n < 4; ++n) {
        s[n][0] = 0.0f; s[n][1] = 0.0f; s[n][2] = 0.0f; s[n][3] = 0.0f;
      }

#pragma unroll
      for (int32_t ko = 0; ko < 8; ++ko) {
        uint32_t a0, a1, a2, a3;
        const int32_t q_c8 = ko * 2 + (m_id >> 1);
        detail::ldmatrix_x4(a0, a1, a2, a3,
                            &s_Q[warp][q_row_ld][detail::swz_col8(q_row_ld, q_c8)]);
        const int32_t k_c8 = ko * 2 + (m_id & 1);
#pragma unroll
        for (int32_t np = 0; np < 2; ++np) {
          const int32_t k_row = np * 16 + k_row_base;
          uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
          detail::ldmatrix_x4(b0_lo, b1_lo, b0_hi, b1_hi,
                              &s_K[k_row][detail::swz_col8(k_row, k_c8)]);
          glimmer_attn::mma_m16n8k16<USE_FP16_MMA>(
              s[np * 2 + 0][0], s[np * 2 + 0][1], s[np * 2 + 0][2], s[np * 2 + 0][3],
              a0, a1, a2, a3, b0_lo, b1_lo);
          glimmer_attn::mma_m16n8k16<USE_FP16_MMA>(
              s[np * 2 + 1][0], s[np * 2 + 1][1], s[np * 2 + 1][2], s[np * 2 + 1][3],
              a0, a1, a2, a3, b0_hi, b1_hi);
        }
      }

      float mt0 = -1.0e30f;
      float mt1 = -1.0e30f;
      if (full_tile) {
#pragma unroll
        for (int32_t n = 0; n < 4; ++n) {
          mt0 = fmaxf(mt0, fmaxf(s[n][0], s[n][1]));
          mt1 = fmaxf(mt1, fmaxf(s[n][2], s[n][3]));
        }
      } else {
#pragma unroll
        for (int32_t n = 0; n < 4; ++n) {
          const int32_t kp0 = k0 + n * 8 + tid4 * 2;
          if (!(kp0 >= k_lo_w && kp0 < tile_hi))         { s[n][0] = -1.0e30f; s[n][2] = -1.0e30f; }
          if (!(kp0 + 1 >= k_lo_w && kp0 + 1 < tile_hi)) { s[n][1] = -1.0e30f; s[n][3] = -1.0e30f; }
          mt0 = fmaxf(mt0, fmaxf(s[n][0], s[n][1]));
          mt1 = fmaxf(mt1, fmaxf(s[n][2], s[n][3]));
        }
      }

      mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 1));
      mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 2));
      mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 1));
      mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 2));

      const float m0_new    = fmaxf(m0, mt0);
      const float m1_new    = fmaxf(m1, mt1);
      const float neg_m0_sc = -m0_new * scale_log2e;
      const float neg_m1_sc = -m1_new * scale_log2e;

      const bool unchanged = (m0_new == m0) && (m1_new == m1) && (l0 > 0.0f) && (l1 > 0.0f);
      if (!__all_sync(0xFFFFFFFFu, unchanged)) {
        const float al0 = (l0 > 0.0f) ? exp2f((m0 - m0_new) * scale_log2e) : 0.0f;
        const float al1 = (l1 > 0.0f) ? exp2f((m1 - m1_new) * scale_log2e) : 0.0f;
        l0 *= al0;
        l1 *= al1;
#pragma unroll
        for (int32_t j = 0; j < 16; ++j) {
          o[j][0] *= al0; o[j][1] *= al0;
          o[j][2] *= al1; o[j][3] *= al1;
        }
      }
      m0 = m0_new;
      m1 = m1_new;

      float lt0 = 0.0f;
      float lt1 = 0.0f;
      if (full_tile) {
#pragma unroll
        for (int32_t ks = 0; ks < 2; ++ks) {
          const float p0 = exp2f(fmaf(s[ks * 2 + 0][0], scale_log2e, neg_m0_sc));
          const float p1 = exp2f(fmaf(s[ks * 2 + 0][1], scale_log2e, neg_m0_sc));
          const float p2 = exp2f(fmaf(s[ks * 2 + 0][2], scale_log2e, neg_m1_sc));
          const float p3 = exp2f(fmaf(s[ks * 2 + 0][3], scale_log2e, neg_m1_sc));
          const float p4 = exp2f(fmaf(s[ks * 2 + 1][0], scale_log2e, neg_m0_sc));
          const float p5 = exp2f(fmaf(s[ks * 2 + 1][1], scale_log2e, neg_m0_sc));
          const float p6 = exp2f(fmaf(s[ks * 2 + 1][2], scale_log2e, neg_m1_sc));
          const float p7 = exp2f(fmaf(s[ks * 2 + 1][3], scale_log2e, neg_m1_sc));
          lt0 += (p0 + p1) + (p4 + p5);
          lt1 += (p2 + p3) + (p6 + p7);
          s[ks][0] = __uint_as_float(glimmer_attn::pack_16x2_u32<USE_FP16_MMA>(p0, p1));
          s[ks][1] = __uint_as_float(glimmer_attn::pack_16x2_u32<USE_FP16_MMA>(p2, p3));
          s[ks][2] = __uint_as_float(glimmer_attn::pack_16x2_u32<USE_FP16_MMA>(p4, p5));
          s[ks][3] = __uint_as_float(glimmer_attn::pack_16x2_u32<USE_FP16_MMA>(p6, p7));
        }
      } else {
#pragma unroll
        for (int32_t ks = 0; ks < 2; ++ks) {
          const int32_t kp0 = k0 + ks * 16 + tid4 * 2;
          const bool v0 = (kp0     >= k_lo_w && kp0     < tile_hi);
          const bool v1 = (kp0 + 1 >= k_lo_w && kp0 + 1 < tile_hi);
          const bool v4 = (kp0 + 8 >= k_lo_w && kp0 + 8 < tile_hi);
          const bool v5 = (kp0 + 9 >= k_lo_w && kp0 + 9 < tile_hi);
          const float p0 = v0 ? exp2f(fmaf(s[ks * 2 + 0][0], scale_log2e, neg_m0_sc)) : 0.0f;
          const float p1 = v1 ? exp2f(fmaf(s[ks * 2 + 0][1], scale_log2e, neg_m0_sc)) : 0.0f;
          const float p2 = v0 ? exp2f(fmaf(s[ks * 2 + 0][2], scale_log2e, neg_m1_sc)) : 0.0f;
          const float p3 = v1 ? exp2f(fmaf(s[ks * 2 + 0][3], scale_log2e, neg_m1_sc)) : 0.0f;
          const float p4 = v4 ? exp2f(fmaf(s[ks * 2 + 1][0], scale_log2e, neg_m0_sc)) : 0.0f;
          const float p5 = v5 ? exp2f(fmaf(s[ks * 2 + 1][1], scale_log2e, neg_m0_sc)) : 0.0f;
          const float p6 = v4 ? exp2f(fmaf(s[ks * 2 + 1][2], scale_log2e, neg_m1_sc)) : 0.0f;
          const float p7 = v5 ? exp2f(fmaf(s[ks * 2 + 1][3], scale_log2e, neg_m1_sc)) : 0.0f;
          lt0 += (p0 + p1) + (p4 + p5);
          lt1 += (p2 + p3) + (p6 + p7);
          s[ks][0] = __uint_as_float(glimmer_attn::pack_16x2_u32<USE_FP16_MMA>(p0, p1));
          s[ks][1] = __uint_as_float(glimmer_attn::pack_16x2_u32<USE_FP16_MMA>(p2, p3));
          s[ks][2] = __uint_as_float(glimmer_attn::pack_16x2_u32<USE_FP16_MMA>(p4, p5));
          s[ks][3] = __uint_as_float(glimmer_attn::pack_16x2_u32<USE_FP16_MMA>(p6, p7));
        }
      }

      lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 1);
      lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 2);
      lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 1);
      lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 2);
      l0 += lt0;
      l1 += lt1;

#pragma unroll
      for (int32_t ks = 0; ks < 2; ++ks) {
        const uint32_t pa0   = __float_as_uint(s[ks][0]);
        const uint32_t pa1   = __float_as_uint(s[ks][1]);
        const uint32_t pa2   = __float_as_uint(s[ks][2]);
        const uint32_t pa3   = __float_as_uint(s[ks][3]);
        const int32_t  v_row = ks * 16 + v_row_base;
#pragma unroll
        for (int32_t jp = 0; jp < 8; ++jp) {
          const int32_t v_c8 = jp * 2 + (m_id >> 1);
          uint32_t bv0_lo, bv1_lo, bv0_hi, bv1_hi;
          detail::ldmatrix_x4_trans(bv0_lo, bv1_lo, bv0_hi, bv1_hi,
                                    &s_V[v_row][detail::swz_col8(v_row, v_c8)]);
          glimmer_attn::mma_m16n8k16<USE_FP16_MMA>(
              o[jp * 2 + 0][0], o[jp * 2 + 0][1], o[jp * 2 + 0][2], o[jp * 2 + 0][3],
              pa0, pa1, pa2, pa3, bv0_lo, bv1_lo);
          glimmer_attn::mma_m16n8k16<USE_FP16_MMA>(
              o[jp * 2 + 1][0], o[jp * 2 + 1][1], o[jp * 2 + 1][2], o[jp * 2 + 1][3],
              pa0, pa1, pa2, pa3, bv0_hi, bv1_hi);
        }
      }
    }

    if (k0 + BC < s_end) {
      __syncthreads();
    }
  }

  if (active) {
    const int32_t h0   = h_kv * kGqaRatio + groupID;
    const int32_t h1   = h0 + 8;
    const int64_t idx0 = (static_cast<int64_t>(t) * kHq + h0) * max_splits_stride + sp;
    const int64_t idx1 = (static_cast<int64_t>(t) * kHq + h1) * max_splits_stride + sp;
    if (tid4 == 0) {
      part_m[idx0] = m0;
      part_l[idx0] = l0;
      part_m[idx1] = m1;
      part_l[idx1] = l1;
    }
    float* o_dst0 = part_o + idx0 * kHd;
    float* o_dst1 = part_o + idx1 * kHd;
#pragma unroll
    for (int32_t j = 0; j < 16; ++j) {
      const int32_t d = j * 8 + tid4 * 2;
      *reinterpret_cast<float2*>(o_dst0 + d) = make_float2(o[j][0], o[j][1]);
      *reinterpret_cast<float2*>(o_dst1 + d) = make_float2(o[j][2], o[j][3]);
    }
  }

  glimmer_attn::pdl_launch_dependents();
}

template <bool IS_SWA, bool USE_FP16_MMA = true>
static inline cudaError_t launch_bitmask64_tc_tree_verify_blk16(
    const __nv_bfloat16* q,
    const __nv_bfloat16* gate,
    int32_t gate_stride,
    const glimmer_attn::BF16Block16KV* kv_blocks,
    const glimmer_attn::BF16TokenKV* tree_kv_stage,  // REQUIRED non-null for blk16 staged mode!
    const uint64_t* d_ancestor_mask,
    const int32_t* d_tree_depth,
    const int32_t* d_ctx_len,
    int32_t ctx_len_host,
    int32_t M,
    Tree64VerifyWorkspace& ws,
    __nv_bfloat16* attn_out,
    float* attn_out_fp32 = nullptr,
    __half* pre_f16_out = nullptr,
    float attn_scale = kAttnScale,
    int32_t num_splits_override = 0,
    cudaStream_t stream = nullptr) {
  if (M <= 0 || M > kTree64MaxNodes || tree_kv_stage == nullptr) return cudaErrorInvalidValue;
  const int32_t split_ctx =
      (d_ctx_len != nullptr)
          ? std::max<int32_t>(ctx_len_host, IS_SWA ? kSwaWindow : kSwaWindow * 4)
          : ctx_len_host;
  const int32_t num_splits = (num_splits_override > 0)
                                 ? std::min<int32_t>(num_splits_override, ws.max_splits)
                                 : choose_tree64_num_splits(split_ctx, M, IS_SWA, ws.max_splits);

  if (num_splits > 0 && (ctx_len_host > 0 || d_ctx_len != nullptr)) {
    const dim3 grid_a(static_cast<uint32_t>(num_splits), kHkv, static_cast<uint32_t>((M + 7) / 8));
    const dim3 block_a(256);
    glimmer_attn::launch_kernel_pdl(
        k_glimmer_tree64_phase_a_splitkv_blk16<IS_SWA, USE_FP16_MMA>, grid_a, block_a, 0, stream,
        q, kv_blocks, d_tree_depth, d_ctx_len, ctx_len_host,
        M, num_splits, ws.max_splits, attn_scale,
        ws.d_part_m, ws.d_part_l, ws.d_part_o);
    cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) return ce;
  }

  static constexpr size_t kPhaseBSmemBytes = 49664;  // 48.50 KiB -> 2 CTAs/SM!
  cudaError_t attr_err = cudaFuncSetAttribute(
      k_glimmer_tree64_phase_b_self_reduce<IS_SWA, USE_FP16_MMA>,
      cudaFuncAttributeMaxDynamicSharedMemorySize,
      static_cast<int>(kPhaseBSmemBytes));
  if (attr_err != cudaSuccess) return attr_err;

  const dim3 grid_b(static_cast<uint32_t>((M + 3) / 4), kHkv, 1);
  const dim3 block_b(128);
  glimmer_attn::launch_kernel_pdl(
      k_glimmer_tree64_phase_b_self_reduce<IS_SWA, USE_FP16_MMA>, grid_b, block_b, kPhaseBSmemBytes, stream,
      q, gate, gate_stride, tree_kv_stage, static_cast<const BF16Block32KV*>(nullptr), d_ancestor_mask,
      d_ctx_len, ctx_len_host, M, num_splits, ws.max_splits, attn_scale,
      ws.d_part_m, ws.d_part_l, ws.d_part_o,
      attn_out, attn_out_fp32, pre_f16_out);
  return cudaGetLastError();
}

