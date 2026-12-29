// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/glimmer/strata_glimmer_pdl_attn.cuh (inside namespace glimmer_pdl_attn).
// =============================================================================
// STAGE 2: Standalone GQA-16 SplitKV-64 TcFlashDecode + 1x Fused Sigmoid Gate
//          (16 Q-heads/CTA = 1x KV load; up to 128 CTAs on 5090 / 48 on GB10)
// =============================================================================

static inline int32_t choose_pdl_splitkv_splits(
    int32_t M, int32_t ctx_hint, bool is_swa, int32_t n_splits_override) {
  if (n_splits_override > 0) {
    return std::min<int32_t>(std::max<int32_t>(1, n_splits_override), kMaxSplitKV);
  }
  const int32_t eff_ctx = is_swa ? std::min<int32_t>(ctx_hint, glimmer_attn::kSwaWindow) : ctx_hint;
  const auto& hw = glimmer_hw::glimmer_device_profile();
  // Target 128 CTAs on 170-SM RTX 5090 (SplitKV-64 x 2 Hkv), 48 CTAs on 48-SM GB10 (1 full wave)
  const int32_t eff_sms     = hw.effective_sms();
  const int32_t target_ctas = (eff_sms >= 128) ? 128 : eff_sms;
  const int32_t t_blocks    = (M == 1) ? 1 : ((M + 3) / 4);
  const int32_t base_ctas   = kHkv * t_blocks;
  int32_t ns = std::max<int32_t>(1, target_ctas / base_ctas);
  const int32_t min_tiles   = (M == 1) ? 16 : 16;
  const int32_t max_useful  = std::max<int32_t>(1, (eff_ctx + min_tiles - 1) / min_tiles);
  ns = std::min<int32_t>(ns, std::min<int32_t>(max_useful, kMaxSplitKV));
  return ns;
}

// Stage 2 (M == 1): Zero-Barrier 4-Warp GQA-16 SplitKV-64 TcFlashDecode
//   SMEM = 39,168 B (38.25 KiB <= 99 KiB, 2 CTAs/SM), 0B spills!
//   When n_splits == 1: fuses `* sigmoid(AttnGate)` ONCE directly in epilogue!
template <bool IS_SWA, bool IS_NVFP4, bool USE_PDL>
__global__ __launch_bounds__(128, 2)
void k_pdl_tc_flash_decode_m1_splitkv64(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    int32_t gate_stride,
    __nv_bfloat16* __restrict__ attn_out,
    __half* __restrict__ pre_f16_out,
    const void* __restrict__ kv_base,
    const int32_t* __restrict__ d_pos,
    int32_t pos_host,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int32_t n_splits,
    float attn_scale) {
  const int32_t sp      = blockIdx.x;
  const int32_t h_kv    = blockIdx.y;
  const int32_t tid     = threadIdx.x;  // 0..127
  const int32_t warp    = tid >> 5;     // 0..3
  const int32_t lane    = tid & 31;
  const int32_t groupID = lane >> 2;    // 0..7
  const int32_t tid4    = lane & 3;     // 0..3

  // Synchronize with PDL predecessor strictly BEFORE dereferencing *d_pos (eliminates RAW race!)
  if constexpr (USE_PDL) ptx::pdl_wait();

  const int32_t q_pos   = (d_pos != nullptr) ? *d_pos : pos_host;
  const int32_t win_lo  = IS_SWA ? max(0, q_pos - (glimmer_attn::kSwaWindow - 1)) : 0;
  const int32_t win_hi  = q_pos + 1;
  const int32_t win_len = win_hi - win_lo;
  const int32_t tiles_total     = (win_len + 15) >> 4;
  const int32_t tiles_per_split = (tiles_total + n_splits - 1) / n_splits;
  const int32_t c_beg = win_lo + sp * tiles_per_split * 16;
  const int32_t c_end = min(win_hi, c_beg + tiles_per_split * 16);

  if (c_beg >= c_end) {
    if (n_splits > 1 && warp == 0 && tid4 == 0) {
      const int32_t h0 = h_kv * kGqaRatio + groupID;
      const int32_t h1 = h0 + 8;
      part_m[h0 * n_splits + sp] = -1.0e30f;
      part_l[h0 * n_splits + sp] = 0.0f;
      part_m[h1 * n_splits + sp] = -1.0e30f;
      part_l[h1 * n_splits + sp] = 0.0f;
    }
    if constexpr (USE_PDL) ptx::pdl_launch_dependents();
    return;
  }

  static constexpr int32_t kStride = kHd + 8;       // 136 -> 0 bank conflicts
  alignas(16) __shared__ uint16_t s_Q[kGqaRatio][kStride];      //  4,352 B
  alignas(16) __shared__ union {
    struct {
      alignas(16) uint16_t K[4][16][kStride];                   // 17,408 B
      alignas(16) uint16_t V[4][16][kStride];                   // 17,408 B
    } kv;
    struct {
      alignas(16) float o[4][kGqaRatio][kHd];                   // 32,768 B
      float m[4][kGqaRatio];                                    //    256 B
      float l[4][kGqaRatio];                                    //    256 B
    } red;
  } sm;  // Total static SMEM = 39,168 B (38.25 KiB <= 99 KiB!)

  // Collaboratively load all 16 GQA Q-heads ONCE (1x KV load across 16 Q-heads!)
  const __nv_bfloat16* q_tok = q + static_cast<int64_t>(h_kv * kGqaRatio) * kHd;
#pragma unroll
  for (int32_t iter = 0; iter < 2; ++iter) {
    const int32_t idx8 = tid + iter * 128;
    const int32_t g    = idx8 >> 4;
    const int32_t c    = idx8 & 15;
    const uint4 qv = __ldg(reinterpret_cast<const uint4*>(q_tok + g * kHd + c * 8));
    if constexpr (IS_NVFP4) {
      const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
      __half2 qh[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) qh[k] = glimmer_attn::bf16x2_to_f16x2_clamped(qb[k]);
      *reinterpret_cast<uint4*>(&s_Q[g][c * 8]) = *reinterpret_cast<const uint4*>(qh);
    } else {
      *reinterpret_cast<uint4*>(&s_Q[g][c * 8]) = qv;
    }
  }
  __syncthreads();

  const float scale_log2e = attn_scale * glimmer_attn::kLog2E;
  float m0 = -1.0e30f, m1 = -1.0e30f;
  float l0 = 0.0f,     l1 = 0.0f;
  float o[16][4];
#pragma unroll
  for (int32_t j = 0; j < 16; ++j) {
    o[j][0] = 0.0f; o[j][1] = 0.0f; o[j][2] = 0.0f; o[j][3] = 0.0f;
  }

  // Zero-__syncthreads() 4-warp decoupled K-loop
  const uint8_t* kv_bytes = reinterpret_cast<const uint8_t*>(kv_base);
  const int32_t first_t = c_beg + warp * 16;
  for (int32_t t_base = first_t; t_base < c_end; t_base += 64) {
    glimmer_attn::warp_load_kv_tile16<IS_SWA, IS_NVFP4, kStride>(
        sm.kv.K[warp], sm.kv.V[warp], kv_bytes, h_kv, t_base, c_end, lane);
    __syncwarp();

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
#pragma unroll
    for (int32_t k_blk = 0; k_blk < 8; ++k_blk) {
      const int32_t d_off = k_blk * 16;
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_Q[groupID][d_off + tid4 * 2]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_Q[groupID + 8][d_off + tid4 * 2]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_Q[groupID][d_off + 8 + tid4 * 2]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_Q[groupID + 8][d_off + 8 + tid4 * 2]);

      const uint32_t bk0_0 = *reinterpret_cast<const uint32_t*>(&sm.kv.K[warp][groupID][d_off + tid4 * 2]);
      const uint32_t bk0_1 = *reinterpret_cast<const uint32_t*>(&sm.kv.K[warp][groupID][d_off + 8 + tid4 * 2]);
      glimmer_attn::mma_m16n8k16<IS_NVFP4>(s0, s1, s2, s3, a0, a1, a2, a3, bk0_0, bk0_1);

      const uint32_t bk1_0 = *reinterpret_cast<const uint32_t*>(&sm.kv.K[warp][groupID + 8][d_off + tid4 * 2]);
      const uint32_t bk1_1 = *reinterpret_cast<const uint32_t*>(&sm.kv.K[warp][groupID + 8][d_off + 8 + tid4 * 2]);
      glimmer_attn::mma_m16n8k16<IS_NVFP4>(s4, s5, s6, s7, a0, a1, a2, a3, bk1_0, bk1_1);
    }

    const int32_t kp0 = t_base + tid4 * 2;
    const int32_t kp1 = kp0 + 1;
    const int32_t kp4 = kp0 + 8;
    const int32_t kp5 = kp0 + 9;
    const bool v0 = (kp0 < c_end);
    const bool v1 = (kp1 < c_end);
    const bool v4 = (kp4 < c_end);
    const bool v5 = (kp5 < c_end);

    s0 = v0 ? (s0 * scale_log2e) : -1.0e30f;
    s1 = v1 ? (s1 * scale_log2e) : -1.0e30f;
    s2 = v0 ? (s2 * scale_log2e) : -1.0e30f;
    s3 = v1 ? (s3 * scale_log2e) : -1.0e30f;
    s4 = v4 ? (s4 * scale_log2e) : -1.0e30f;
    s5 = v5 ? (s5 * scale_log2e) : -1.0e30f;
    s6 = v4 ? (s6 * scale_log2e) : -1.0e30f;
    s7 = v5 ? (s7 * scale_log2e) : -1.0e30f;

    float mt0 = fmaxf(fmaxf(s0, s1), fmaxf(s4, s5));
    mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 1));
    mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 2));

    float mt1 = fmaxf(fmaxf(s2, s3), fmaxf(s6, s7));
    mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 1));
    mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 2));

    const float m0_new = fmaxf(m0, mt0);
    const float m1_new = fmaxf(m1, mt1);
    const float alpha0 = (l0 > 0.0f) ? exp2f(m0 - m0_new) : 0.0f;
    const float alpha1 = (l1 > 0.0f) ? exp2f(m1 - m1_new) : 0.0f;

    const float p00 = v0 ? exp2f(s0 - m0_new) : 0.0f;
    const float p01 = v1 ? exp2f(s1 - m0_new) : 0.0f;
    const float p10 = v4 ? exp2f(s4 - m0_new) : 0.0f;
    const float p11 = v5 ? exp2f(s5 - m0_new) : 0.0f;

    const float p02 = v0 ? exp2f(s2 - m1_new) : 0.0f;
    const float p03 = v1 ? exp2f(s3 - m1_new) : 0.0f;
    const float p12 = v4 ? exp2f(s6 - m1_new) : 0.0f;
    const float p13 = v5 ? exp2f(s7 - m1_new) : 0.0f;

    float rsum0 = (p00 + p01) + (p10 + p11);
    float rsum1 = (p02 + p03) + (p12 + p13);
    rsum0 += __shfl_xor_sync(0xFFFFFFFFu, rsum0, 1);
    rsum0 += __shfl_xor_sync(0xFFFFFFFFu, rsum0, 2);
    rsum1 += __shfl_xor_sync(0xFFFFFFFFu, rsum1, 1);
    rsum1 += __shfl_xor_sync(0xFFFFFFFFu, rsum1, 2);

    l0 = l0 * alpha0 + rsum0;
    l1 = l1 * alpha1 + rsum1;
    m0 = m0_new;
    m1 = m1_new;

#pragma unroll
    for (int32_t j = 0; j < 16; ++j) {
      o[j][0] *= alpha0; o[j][1] *= alpha0;
      o[j][2] *= alpha1; o[j][3] *= alpha1;
    }

    uint32_t pa0, pa1, pa2, pa3;
    if constexpr (IS_NVFP4) {
      const __half2 h0 = __floats2half2_rn(p00, p01);
      const __half2 h1 = __floats2half2_rn(p02, p03);
      const __half2 h2 = __floats2half2_rn(p10, p11);
      const __half2 h3 = __floats2half2_rn(p12, p13);
      pa0 = *reinterpret_cast<const uint32_t*>(&h0);
      pa1 = *reinterpret_cast<const uint32_t*>(&h1);
      pa2 = *reinterpret_cast<const uint32_t*>(&h2);
      pa3 = *reinterpret_cast<const uint32_t*>(&h3);
    } else {
      const __nv_bfloat162 b0 = __floats2bfloat162_rn(p00, p01);
      const __nv_bfloat162 b1 = __floats2bfloat162_rn(p02, p03);
      const __nv_bfloat162 b2 = __floats2bfloat162_rn(p10, p11);
      const __nv_bfloat162 b3 = __floats2bfloat162_rn(p12, p13);
      pa0 = *reinterpret_cast<const uint32_t*>(&b0);
      pa1 = *reinterpret_cast<const uint32_t*>(&b1);
      pa2 = *reinterpret_cast<const uint32_t*>(&b2);
      pa3 = *reinterpret_cast<const uint32_t*>(&b3);
    }

#pragma unroll
    for (int32_t j = 0; j < 16; ++j) {
      uint32_t bv0, bv1;
      const int32_t vr = lane & 15;
      glimmer_attn::ldmatrix_x2_trans(bv0, bv1, &sm.kv.V[warp][vr][j * 8]);
      glimmer_attn::mma_m16n8k16<IS_NVFP4>(
          o[j][0], o[j][1], o[j][2], o[j][3], pa0, pa1, pa2, pa3, bv0, bv1);
    }
    __syncwarp();
  }

  // Final in-CTA 4-warp canonical ascending reduction reusing SMEM union!
  __syncthreads();
  if (tid4 == 0) {
    sm.red.m[warp][groupID]     = m0;
    sm.red.l[warp][groupID]     = l0;
    sm.red.m[warp][groupID + 8] = m1;
    sm.red.l[warp][groupID + 8] = l1;
  }
#pragma unroll
  for (int32_t j = 0; j < 16; ++j) {
    const int32_t d = j * 8 + tid4 * 2;
    sm.red.o[warp][groupID][d + 0]     = o[j][0];
    sm.red.o[warp][groupID][d + 1]     = o[j][1];
    sm.red.o[warp][groupID + 8][d + 0] = o[j][2];
    sm.red.o[warp][groupID + 8][d + 1] = o[j][3];
  }
  __syncthreads();

  if (n_splits > 1) {
    // Emit partial (m, l, o) per split (16 heads -> 4 heads/warp)
    const int32_t g_beg = warp * 4;
#pragma unroll
    for (int32_t gi = 0; gi < 4; ++gi) {
      const int32_t g = g_beg + gi;
      const int32_t h = h_kv * kGqaRatio + g;
      float ma = -1.0e30f;
#pragma unroll
      for (int32_t w = 0; w < 4; ++w) {
        if (sm.red.l[w][g] > 0.0f) ma = fmaxf(ma, sm.red.m[w][g]);
      }
      float la = 0.0f;
      float ww[4];
#pragma unroll
      for (int32_t w = 0; w < 4; ++w) {
        if (sm.red.l[w][g] > 0.0f) {
          ww[w] = exp2f(sm.red.m[w][g] - ma);
          la += sm.red.l[w][g] * ww[w];
        } else {
          ww[w] = 0.0f;
        }
      }
      const int64_t idx = static_cast<int64_t>(h) * n_splits + sp;
      if (lane == 0) {
        part_m[idx] = ma;
        part_l[idx] = la;
      }
      float* dst_o = part_o + idx * kHd;
#pragma unroll
      for (int32_t iter = 0; iter < 4; ++iter) {
        const int32_t d = iter * 32 + lane;
        float acc = 0.0f;
#pragma unroll
        for (int32_t w = 0; w < 4; ++w) {
          acc = fmaf(sm.red.o[w][g][d], ww[w], acc);
        }
        dst_o[d] = acc;
      }
    }
  } else {
    // n_splits == 1: FUSE `* sigmoid(AttnGate)` ONCE directly in epilogue + emit pre_f16!
    const int32_t g_beg = warp * 4;
#pragma unroll
    for (int32_t gi = 0; gi < 4; ++gi) {
      const int32_t g = g_beg + gi;
      const int32_t h = h_kv * kGqaRatio + g;
      float ma = -1.0e30f;
#pragma unroll
      for (int32_t w = 0; w < 4; ++w) {
        if (sm.red.l[w][g] > 0.0f) ma = fmaxf(ma, sm.red.m[w][g]);
      }
      float la = 0.0f;
      float ww[4];
#pragma unroll
      for (int32_t w = 0; w < 4; ++w) {
        if (sm.red.l[w][g] > 0.0f) {
          ww[w] = exp2f(sm.red.m[w][g] - ma);
          la += sm.red.l[w][g] * ww[w];
        } else {
          ww[w] = 0.0f;
        }
      }
      const float inv_l = (la > 0.0f) ? (1.0f / la) : 0.0f;
      const __nv_bfloat16* g_row = gate + h * kHd;
      __nv_bfloat16* o_row       = attn_out ? (attn_out + h * kHd) : nullptr;
      __half* f16_row            = pre_f16_out ? (pre_f16_out + h * kHd) : nullptr;
#pragma unroll
      for (int32_t iter = 0; iter < 4; ++iter) {
        const int32_t d = iter * 32 + lane;
        float acc = 0.0f;
#pragma unroll
        for (int32_t w = 0; w < 4; ++w) {
          acc = fmaf(sm.red.o[w][g][d], ww[w], acc);
        }
        const float gv  = glimmer_attn::fast_sigmoid(glimmer_attn::bf16_to_f32(__ldg(g_row + d)));
        const __nv_bfloat16 bf = glimmer_attn::f32_to_bf16((acc * inv_l) * gv);
        if (o_row != nullptr) o_row[d] = bf;
        if (f16_row != nullptr) f16_row[d] = glimmer_attn::bf16_to_f16_clamped(bf);
      }
    }
  }

  if constexpr (USE_PDL) ptx::pdl_launch_dependents();
}

// Stage 2 (M >= 2, supports M=16, 32, 64+ with SplitKV up to 64):
//   1 CTA = 4 warps = 4 query tokens x 16 Q-heads = 64 Q-rows sharing 1x KV load!
//   SMEM = 26,112 B (25.5 KiB <= 99 KiB, 2 CTAs/SM via __launch_bounds__(128, 2)), 0B spills!
template <bool IS_SWA, bool IS_NVFP4, bool SPLIT_K, bool USE_PDL>
__global__ __launch_bounds__(128, 2)
void k_pdl_tc_flash_decode_mb_splitkv64(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    int32_t gate_stride,
    __nv_bfloat16* __restrict__ attn_out,
    __half* __restrict__ pre_f16_out,
    const void* __restrict__ kv_base,
    const glimmer_attn::BF16TokenKV* __restrict__ swa_stage_opt,
    const int32_t* __restrict__ d_pos0,
    int32_t pos0_host,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int32_t M,
    int32_t n_splits,
    float attn_scale) {
  constexpr int32_t WARPS = 4;
  const int32_t sp      = SPLIT_K ? blockIdx.x : 0;
  const int32_t t_tile  = SPLIT_K ? blockIdx.z : blockIdx.x;
  const int32_t h_kv    = blockIdx.y;
  const int32_t tid     = threadIdx.x;  // 0..127
  const int32_t warp    = tid >> 5;     // 0..3 (1 token/warp)
  const int32_t lane    = tid & 31;
  const int32_t groupID = lane >> 2;
  const int32_t tid4    = lane & 3;

  const int32_t t_base_tok = t_tile * WARPS;
  const int32_t t          = t_base_tok + warp;
  const bool    tok_valid  = (t < M);

  // Synchronize with PDL predecessor strictly BEFORE dereferencing *d_pos0 (eliminates RAW race!)
  if constexpr (USE_PDL) ptx::pdl_wait();

  const int32_t pos0    = (d_pos0 != nullptr) ? *d_pos0 : pos0_host;
  const int32_t q_pos   = pos0 + t;
  const int32_t t_hi    = min(M - 1, t_base_tok + WARPS - 1);
  const int32_t cta_lo  = IS_SWA ? max(0, pos0 + t_base_tok - (glimmer_attn::kSwaWindow - 1)) : 0;
  const int32_t cta_hi  = pos0 + t_hi + 1;

  int32_t c_beg = cta_lo;
  int32_t c_end = cta_hi;
  if constexpr (SPLIT_K) {
    const int32_t total_tiles = ((cta_hi - cta_lo) + 15) >> 4;
    const int32_t per_split   = (total_tiles + n_splits - 1) / n_splits;
    c_beg = cta_lo + sp * per_split * 16;
    c_end = min(cta_hi, c_beg + per_split * 16);
  }

  if (c_beg >= c_end) {
    if constexpr (SPLIT_K) {
      if (tok_valid && tid4 == 0) {
        const int32_t h0 = h_kv * kGqaRatio + groupID;
        const int32_t h1 = h0 + 8;
        const int64_t idx0 = (static_cast<int64_t>(t) * kHq + h0) * n_splits + sp;
        const int64_t idx1 = (static_cast<int64_t>(t) * kHq + h1) * n_splits + sp;
        part_m[idx0] = -1.0e30f; part_l[idx0] = 0.0f;
        part_m[idx1] = -1.0e30f; part_l[idx1] = 0.0f;
      }
    }
    if constexpr (USE_PDL) ptx::pdl_launch_dependents();
    return;
  }

  static constexpr int32_t kStride = kHd + 8;       // 136
  alignas(16) __shared__ uint16_t s_Q[WARPS][kGqaRatio][kStride]; // 17,408 B
  alignas(16) __shared__ uint16_t s_K[16][kStride];               //  4,352 B
  alignas(16) __shared__ uint16_t s_V[16][kStride];               //  4,352 B
  // Total static SMEM = 26,112 B (25.5 KiB <= 99 KiB, 2 CTAs/SM via __launch_bounds__(128, 2))

  if (tok_valid) {
    const __nv_bfloat16* q_tok = q + (static_cast<int64_t>(t) * kHq + h_kv * kGqaRatio) * kHd;
#pragma unroll
    for (int32_t iter = 0; iter < 8; ++iter) {
      const int32_t idx8 = lane + iter * 32;
      const int32_t g    = idx8 >> 4;
      const int32_t c    = idx8 & 15;
      const uint4 qv = __ldg(reinterpret_cast<const uint4*>(q_tok + g * kHd + c * 8));
      if constexpr (IS_NVFP4) {
        const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
        __half2 qh[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) qh[k] = glimmer_attn::bf16x2_to_f16x2_clamped(qb[k]);
        *reinterpret_cast<uint4*>(&s_Q[warp][g][c * 8]) = *reinterpret_cast<const uint4*>(qh);
      } else {
        *reinterpret_cast<uint4*>(&s_Q[warp][g][c * 8]) = qv;
      }
    }
  }
  __syncthreads();

  const float scale_log2e = attn_scale * glimmer_attn::kLog2E;
  const int32_t my_lo     = IS_SWA ? max(0, q_pos - (glimmer_attn::kSwaWindow - 1)) : 0;
  const int32_t my_hi     = q_pos + 1;

  float m0 = -1.0e30f, m1 = -1.0e30f;
  float l0 = 0.0f,     l1 = 0.0f;
  float o[16][4];
#pragma unroll
  for (int32_t j = 0; j < 16; ++j) {
    o[j][0] = 0.0f; o[j][1] = 0.0f; o[j][2] = 0.0f; o[j][3] = 0.0f;
  }

  for (int32_t kv_base_pos = c_beg; kv_base_pos < c_end; kv_base_pos += 16) {
    const int32_t valid = min(16, c_end - kv_base_pos);
    // Cooperative 128-thread (64 K + 64 V) load of 16-token KV tile (32 elems/thread!)
    {
      const int32_t is_v     = tid >> 6;
      const int32_t loc      = tid & 63;
      const int32_t r        = loc >> 2;  // 0..15
      const int32_t blk_pair = loc & 3;   // 0..3 (32 elems = 2 blk16 = 4 uint4s)
      const int32_t kp       = kv_base_pos + r;
      uint4* dst4 = reinterpret_cast<uint4*>((is_v ? s_V[r] : s_K[r]) + blk_pair * 32);
      if (kp < c_end) {
        if constexpr (IS_NVFP4) {
          const auto& ht = reinterpret_cast<const glimmer_attn::NVFP4Block16KV*>(kv_base)[kv_base_pos >> 4].head[h_kv];
          const uint4 q128 = __ldg(
              reinterpret_cast<const uint4*>(is_v ? ht.v_q[r] : ht.k_q[r]) + blk_pair);
          const uint16_t sc16 = __ldg(
              reinterpret_cast<const uint16_t*>(is_v ? ht.v_sc[r] : ht.k_sc[r]) + blk_pair);
          const __half2 sp = glimmer_attn::ue4m3x2_to_half2(sc16);
          __half2 dlo[8], dhi[8];
          glimmer_attn::dequant_block16_nvfp4_to_half2(make_uint2(q128.x, q128.y), __low2half2(sp), dlo);
          glimmer_attn::dequant_block16_nvfp4_to_half2(make_uint2(q128.z, q128.w), __high2half2(sp), dhi);
          dst4[0] = *reinterpret_cast<const uint4*>(&dlo[0]);
          dst4[1] = *reinterpret_cast<const uint4*>(&dlo[4]);
          dst4[2] = *reinterpret_cast<const uint4*>(&dhi[0]);
          dst4[3] = *reinterpret_cast<const uint4*>(&dhi[4]);
        } else if (IS_SWA && swa_stage_opt != nullptr && kp >= pos0) {
          const glimmer_attn::BF16TokenKV* tok = swa_stage_opt + (kp - pos0);
          const uint4* src4 = reinterpret_cast<const uint4*>(
              (is_v ? tok->v[h_kv] : tok->k[h_kv]) + blk_pair * 32);
          dst4[0] = __ldg(src4 + 0); dst4[1] = __ldg(src4 + 1);
          dst4[2] = __ldg(src4 + 2); dst4[3] = __ldg(src4 + 3);
        } else {
          const int32_t b_idx = IS_SWA ? ((kp >> 4) & glimmer_attn::kSwaBlockMask) : (kp >> 4);
          const int32_t tr    = kp & 15;
          const auto& ht = reinterpret_cast<const glimmer_attn::BF16Block16KV*>(kv_base)[b_idx].head[h_kv];
          const uint4* src4 = reinterpret_cast<const uint4*>(
              (is_v ? ht.v[tr] : ht.k[tr]) + blk_pair * 32);
          dst4[0] = __ldg(src4 + 0); dst4[1] = __ldg(src4 + 1);
          dst4[2] = __ldg(src4 + 2); dst4[3] = __ldg(src4 + 3);
        }
      } else {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        dst4[0] = z; dst4[1] = z; dst4[2] = z; dst4[3] = z;
      }
    }
    __syncthreads();

    const int32_t tile_hi = min(kv_base_pos + 16, c_end);
    if (tok_valid && max(kv_base_pos, my_lo) < min(tile_hi, my_hi)) {
      float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
      float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
#pragma unroll
      for (int32_t k_blk = 0; k_blk < 8; ++k_blk) {
        const int32_t d_off = k_blk * 16;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_Q[warp][groupID][d_off + tid4 * 2]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_Q[warp][groupID + 8][d_off + tid4 * 2]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_Q[warp][groupID][d_off + 8 + tid4 * 2]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_Q[warp][groupID + 8][d_off + 8 + tid4 * 2]);

        const uint32_t bk0_0 = *reinterpret_cast<const uint32_t*>(&s_K[groupID][d_off + tid4 * 2]);
        const uint32_t bk0_1 = *reinterpret_cast<const uint32_t*>(&s_K[groupID][d_off + 8 + tid4 * 2]);
        glimmer_attn::mma_m16n8k16<IS_NVFP4>(s0, s1, s2, s3, a0, a1, a2, a3, bk0_0, bk0_1);

        const uint32_t bk1_0 = *reinterpret_cast<const uint32_t*>(&s_K[groupID + 8][d_off + tid4 * 2]);
        const uint32_t bk1_1 = *reinterpret_cast<const uint32_t*>(&s_K[groupID + 8][d_off + 8 + tid4 * 2]);
        glimmer_attn::mma_m16n8k16<IS_NVFP4>(s4, s5, s6, s7, a0, a1, a2, a3, bk1_0, bk1_1);
      }

      const int32_t k_lim = min(tile_hi, my_hi);
      const int32_t kp0 = kv_base_pos + tid4 * 2;
      const int32_t kp1 = kp0 + 1;
      const int32_t kp4 = kp0 + 8;
      const int32_t kp5 = kp0 + 9;
      const bool v0 = (kp0 >= my_lo && kp0 < k_lim);
      const bool v1 = (kp1 >= my_lo && kp1 < k_lim);
      const bool v4 = (kp4 >= my_lo && kp4 < k_lim);
      const bool v5 = (kp5 >= my_lo && kp5 < k_lim);

      s0 = v0 ? (s0 * scale_log2e) : -1.0e30f;
      s1 = v1 ? (s1 * scale_log2e) : -1.0e30f;
      s2 = v0 ? (s2 * scale_log2e) : -1.0e30f;
      s3 = v1 ? (s3 * scale_log2e) : -1.0e30f;
      s4 = v4 ? (s4 * scale_log2e) : -1.0e30f;
      s5 = v5 ? (s5 * scale_log2e) : -1.0e30f;
      s6 = v4 ? (s6 * scale_log2e) : -1.0e30f;
      s7 = v5 ? (s7 * scale_log2e) : -1.0e30f;

      float mt0 = fmaxf(fmaxf(s0, s1), fmaxf(s4, s5));
      mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 1));
      mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 2));

      float mt1 = fmaxf(fmaxf(s2, s3), fmaxf(s6, s7));
      mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 1));
      mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 2));

      const float m0_new = fmaxf(m0, mt0);
      const float m1_new = fmaxf(m1, mt1);
      const float alpha0 = (l0 > 0.0f) ? exp2f(m0 - m0_new) : 0.0f;
      const float alpha1 = (l1 > 0.0f) ? exp2f(m1 - m1_new) : 0.0f;

      const float p00 = v0 ? exp2f(s0 - m0_new) : 0.0f;
      const float p01 = v1 ? exp2f(s1 - m0_new) : 0.0f;
      const float p10 = v4 ? exp2f(s4 - m0_new) : 0.0f;
      const float p11 = v5 ? exp2f(s5 - m0_new) : 0.0f;

      const float p02 = v0 ? exp2f(s2 - m1_new) : 0.0f;
      const float p03 = v1 ? exp2f(s3 - m1_new) : 0.0f;
      const float p12 = v4 ? exp2f(s6 - m1_new) : 0.0f;
      const float p13 = v5 ? exp2f(s7 - m1_new) : 0.0f;

      float rsum0 = (p00 + p01) + (p10 + p11);
      float rsum1 = (p02 + p03) + (p12 + p13);
      rsum0 += __shfl_xor_sync(0xFFFFFFFFu, rsum0, 1);
      rsum0 += __shfl_xor_sync(0xFFFFFFFFu, rsum0, 2);
      rsum1 += __shfl_xor_sync(0xFFFFFFFFu, rsum1, 1);
      rsum1 += __shfl_xor_sync(0xFFFFFFFFu, rsum1, 2);

      l0 = l0 * alpha0 + rsum0;
      l1 = l1 * alpha1 + rsum1;
      m0 = m0_new;
      m1 = m1_new;

#pragma unroll
      for (int32_t j = 0; j < 16; ++j) {
        o[j][0] *= alpha0; o[j][1] *= alpha0;
        o[j][2] *= alpha1; o[j][3] *= alpha1;
      }

      uint32_t pa0, pa1, pa2, pa3;
      if constexpr (IS_NVFP4) {
        const __half2 h0 = __floats2half2_rn(p00, p01);
        const __half2 h1 = __floats2half2_rn(p02, p03);
        const __half2 h2 = __floats2half2_rn(p10, p11);
        const __half2 h3 = __floats2half2_rn(p12, p13);
        pa0 = *reinterpret_cast<const uint32_t*>(&h0);
        pa1 = *reinterpret_cast<const uint32_t*>(&h1);
        pa2 = *reinterpret_cast<const uint32_t*>(&h2);
        pa3 = *reinterpret_cast<const uint32_t*>(&h3);
      } else {
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(p00, p01);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(p02, p03);
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(p10, p11);
        const __nv_bfloat162 b3 = __floats2bfloat162_rn(p12, p13);
        pa0 = *reinterpret_cast<const uint32_t*>(&b0);
        pa1 = *reinterpret_cast<const uint32_t*>(&b1);
        pa2 = *reinterpret_cast<const uint32_t*>(&b2);
        pa3 = *reinterpret_cast<const uint32_t*>(&b3);
      }

#pragma unroll
      for (int32_t j = 0; j < 16; ++j) {
        uint32_t bv0, bv1;
        const int32_t vr = lane & 15;
        glimmer_attn::ldmatrix_x2_trans(bv0, bv1, &s_V[vr][j * 8]);
        glimmer_attn::mma_m16n8k16<IS_NVFP4>(
            o[j][0], o[j][1], o[j][2], o[j][3], pa0, pa1, pa2, pa3, bv0, bv1);
      }
    }
    __syncthreads();
  }

  if (tok_valid) {
    const int32_t h0 = h_kv * kGqaRatio + groupID;
    const int32_t h1 = h0 + 8;
    if constexpr (SPLIT_K) {
      const int64_t idx0 = (static_cast<int64_t>(t) * kHq + h0) * n_splits + sp;
      const int64_t idx1 = (static_cast<int64_t>(t) * kHq + h1) * n_splits + sp;
      if (tid4 == 0) {
        part_m[idx0] = m0; part_l[idx0] = l0;
        part_m[idx1] = m1; part_l[idx1] = l1;
      }
      float* dst0 = part_o + idx0 * kHd;
      float* dst1 = part_o + idx1 * kHd;
#pragma unroll
      for (int32_t j = 0; j < 16; ++j) {
        const int32_t d = j * 8 + tid4 * 2;
        *reinterpret_cast<float2*>(dst0 + d) = make_float2(o[j][0], o[j][1]);
        *reinterpret_cast<float2*>(dst1 + d) = make_float2(o[j][2], o[j][3]);
      }
    } else {
      // Single-split epilogue: fuse `* sigmoid(AttnGate)` ONCE + pre_f16!
      const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
      const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
      const __nv_bfloat16* g_row0 = gate + static_cast<int64_t>(t) * gate_stride + h0 * kHd;
      const __nv_bfloat16* g_row1 = gate + static_cast<int64_t>(t) * gate_stride + h1 * kHd;
      __nv_bfloat16* out_row0     = attn_out ? (attn_out + (static_cast<int64_t>(t) * kHq + h0) * kHd) : nullptr;
      __nv_bfloat16* out_row1     = attn_out ? (attn_out + (static_cast<int64_t>(t) * kHq + h1) * kHd) : nullptr;
      __half* f16_row0 = pre_f16_out ? (pre_f16_out + (static_cast<int64_t>(t) * kHq + h0) * kHd) : nullptr;
      __half* f16_row1 = pre_f16_out ? (pre_f16_out + (static_cast<int64_t>(t) * kHq + h1) * kHd) : nullptr;
#pragma unroll
      for (int32_t j = 0; j < 16; ++j) {
        const int32_t d = j * 8 + tid4 * 2;
        const float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(g_row0 + d));
        const float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(g_row1 + d));
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(
            (o[j][0] * inv_l0) * glimmer_attn::fast_sigmoid(g0.x),
            (o[j][1] * inv_l0) * glimmer_attn::fast_sigmoid(g0.y));
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(
            (o[j][2] * inv_l1) * glimmer_attn::fast_sigmoid(g1.x),
            (o[j][3] * inv_l1) * glimmer_attn::fast_sigmoid(g1.y));
        if (attn_out != nullptr) {
          *reinterpret_cast<__nv_bfloat162*>(out_row0 + d) = b0;
          *reinterpret_cast<__nv_bfloat162*>(out_row1 + d) = b1;
        }
        if (pre_f16_out != nullptr) {
          *reinterpret_cast<__half2*>(f16_row0 + d) = glimmer_attn::bf16x2_to_f16x2_clamped(b0);
          *reinterpret_cast<__half2*>(f16_row1 + d) = glimmer_attn::bf16x2_to_f16x2_clamped(b1);
        }
      }
    }
  }

  if constexpr (USE_PDL) ptx::pdl_launch_dependents();
}

// Stage 2b: Vectorized Canonical SplitKV-64 Reducer + 1x Fused `* sigmoid(AttnGate)` + `pre_f16`
//   64 threads (2 warps) load part_m/part_l ONCE into 768 B SMEM (64x fewer GMEM
//   reads vs per-element scan!), compute canonical ascending LSE merge `0..n_splits-1`,
//   fuse `* sigmoid(AttnGate)` ONCE (killing 104x MUFU.EX2 SFU stalls in O_proj!),
//   emit BOTH BF16 `attn_out` and clamped FP16 `pre_f16`, optionally commit staged SWA KV!
template <bool USE_PDL>
__global__ __launch_bounds__(64, 8)
void k_pdl_splitkv_reduce_sigmoid_gate(
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ part_o,
    const __nv_bfloat16* __restrict__ gate,
    int32_t gate_stride,
    __nv_bfloat16* __restrict__ attn_out,
    __half* __restrict__ pre_f16_out,
    int32_t M,
    int32_t n_splits,
    const glimmer_attn::BF16TokenKV* __restrict__ swa_stage_opt,
    glimmer_attn::BF16Block16KV* __restrict__ swa_ring_opt,
    const int32_t* __restrict__ d_pos0,
    int32_t pos0_host) {
  const int32_t t   = blockIdx.x;
  const int32_t h   = blockIdx.y;
  const int32_t tid = threadIdx.x;  // 0..63 (handles float2 at d = tid*2, tid*2+1)
  if (t >= M || h >= kHq) return;

  __shared__ float s_m[kMaxSplitKV];
  __shared__ float s_l[kMaxSplitKV];
  __shared__ float s_w[kMaxSplitKV];
  __shared__ float s_inv_la;

  if constexpr (USE_PDL) ptx::pdl_wait();

  const int64_t base = (static_cast<int64_t>(t) * kHq + h) * n_splits;
  if (tid < n_splits) {
    s_m[tid] = __ldg(part_m + base + tid);
    s_l[tid] = __ldg(part_l + base + tid);
  }
  __syncthreads();

  if (tid == 0) {
    float ma = -1.0e30f;
    for (int32_t s = 0; s < n_splits; ++s) {
      if (s_l[s] > 0.0f) ma = fmaxf(ma, s_m[s]);
    }
    float la = 0.0f;
    for (int32_t s = 0; s < n_splits; ++s) {
      const float ls = s_l[s];
      if (ls > 0.0f) {
        const float w = exp2f(s_m[s] - ma);
        s_w[s] = w;
        la += ls * w;
      } else {
        s_w[s] = 0.0f;
      }
    }
    s_inv_la = (la > 0.0f) ? (1.0f / la) : 0.0f;
  }
  __syncthreads();

  const float inv_la = s_inv_la;
  float oa0 = 0.0f, oa1 = 0.0f;
  const int32_t d2 = tid << 1;
  for (int32_t s = 0; s < n_splits; ++s) {
    const float w = s_w[s];
    if (w > 0.0f) {
      const float2 po = __ldg(reinterpret_cast<const float2*>(part_o + (base + s) * kHd + d2));
      oa0 = fmaf(po.x, w, oa0);
      oa1 = fmaf(po.y, w, oa1);
    }
  }

  // Fuse `* sigmoid(AttnGate)` EXACTLY ONCE here!
  const __nv_bfloat162 g_bf2 =
      __ldg(reinterpret_cast<const __nv_bfloat162*>(gate + static_cast<int64_t>(t) * gate_stride + h * kHd + d2));
  const float2 gf = __bfloat1622float2(g_bf2);
  const float y0 = (oa0 * inv_la) * glimmer_attn::fast_sigmoid(gf.x);
  const float y1 = (oa1 * inv_la) * glimmer_attn::fast_sigmoid(gf.y);
  const __nv_bfloat162 out_bf2 = __floats2bfloat162_rn(y0, y1);

  const int64_t out_off = (static_cast<int64_t>(t) * kHq + h) * kHd + d2;
  if (attn_out != nullptr) {
    *reinterpret_cast<__nv_bfloat162*>(attn_out + out_off) = out_bf2;
  }
  if (pre_f16_out != nullptr) {
    *reinterpret_cast<__half2*>(pre_f16_out + out_off) = glimmer_attn::bf16x2_to_f16x2_clamped(out_bf2);
  }

  // Zero-extra-launch fused SWA staged KV commit (Stage 2a fully finished!)
  if (swa_stage_opt != nullptr && swa_ring_opt != nullptr && h < kHkv) {
    const int32_t pos0 = (d_pos0 != nullptr) ? *d_pos0 : pos0_host;
    const int32_t pos  = pos0 + t;
    const int32_t blk  = (pos >> 4) & glimmer_attn::kSwaBlockMask;
    const int32_t tr   = pos & 15;
    *reinterpret_cast<__nv_bfloat162*>(&swa_ring_opt[blk].head[h].k[tr][d2]) =
        *reinterpret_cast<const __nv_bfloat162*>(&swa_stage_opt[t].k[h][d2]);
    *reinterpret_cast<__nv_bfloat162*>(&swa_ring_opt[blk].head[h].v[tr][d2]) =
        *reinterpret_cast<const __nv_bfloat162*>(&swa_stage_opt[t].v[h][d2]);
  }

  if constexpr (USE_PDL) ptx::pdl_launch_dependents();
}

