// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/glimmer/strata_glimmer_mixed_batch.cuh (inside namespace glimmer_mixed).
// =============================================================================
// 2. Ragged Fused QK-Norm + NeoX-RoPE/NoPE + Hybrid KV Store (1 Launch!)
// =============================================================================

template <bool IS_GLOBAL, bool GLOBAL_IS_NVFP4, bool IS_NEOX, bool APPLY_ROW_SCALE = false>
__global__ __launch_bounds__(64, 8)
void k_mixed_qknorm_rope_kvstore(
    const __nv_bfloat16* __restrict__ q_in, int32_t q_stride,
    const __nv_bfloat16* __restrict__ k_in, int32_t k_stride,
    const __nv_bfloat16* __restrict__ v_in, int32_t v_stride,
    __nv_bfloat16* __restrict__ q_out,
    BF16Block16KV* __restrict__ swa_slot0,
    uint8_t* __restrict__ global_slot0_bytes,
    size_t kv_slot_stride_bytes,
    BF16TokenKV* __restrict__ swa_stage_opt,
    const int32_t* __restrict__ d_M_total,
    const int32_t* __restrict__ d_tok_seq,
    const int32_t* __restrict__ d_tok_slot,
    const int32_t* __restrict__ d_tok_pos,
    const int32_t* __restrict__ d_tok_rope_pos,
    const int32_t* __restrict__ d_seq_q_len,
    const int32_t* __restrict__ d_seq_flags,
    float rope_theta,
    float eps,
    const float* __restrict__ d_row_s2_opt = nullptr,
    float seg_r_k = 1.0f,
    float seg_r_v = 1.0f,
    float seg_r_g = 1.0f,
    __nv_bfloat16* __restrict__ gate_inout_opt = nullptr,
    int32_t gate_stride = 0) {
  const int32_t by  = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);  // 0..63
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t d0 = IS_NEOX ? tid : (tid * 2);
  const int32_t d1 = IS_NEOX ? (tid + 64) : (tid * 2 + 1);

  glimmer_attn::pdl_wait_prior();

  const int32_t M_total = __ldg(d_M_total);
  __shared__ float s_w[2];
  __shared__ float s_k[kHd];
  __shared__ float s_v[kHd];

  for (int32_t tok = static_cast<int32_t>(blockIdx.x);
       tok < M_total;
       tok += static_cast<int32_t>(gridDim.x)) {
    const int32_t kv_pos   = __ldg(d_tok_pos + tok);
    const int32_t rope_pos = __ldg(d_tok_rope_pos + tok);
    const float row_s2     = APPLY_ROW_SCALE ? __ldg(d_row_s2_opt + tok) : 1.0f;

    if (by < kHq) {
      const __nv_bfloat16* src = q_in + static_cast<int64_t>(tok) * q_stride + by * kHd;
      __nv_bfloat16* dst = q_out + (static_cast<int64_t>(tok) * kHq + by) * kHd;

      float x0 = glimmer_attn::bf16_to_f32(__ldg(src + d0));
      float x1 = glimmer_attn::bf16_to_f32(__ldg(src + d1));
      if constexpr (APPLY_ROW_SCALE) {
        x0 = glimmer_attn::bf16_to_f32(glimmer_attn::f32_to_bf16(x0 * row_s2));
        x1 = glimmer_attn::bf16_to_f32(glimmer_attn::f32_to_bf16(x1 * row_s2));
      }
      const float sq = glimmer_attn::warp_reduce_sum(x0 * x0 + x1 * x1);
      if (lane == 0) s_w[warp] = sq;
      __syncthreads();
      const float inv = rsqrtf((s_w[0] + s_w[1]) * (1.0f / static_cast<float>(kHd)) + eps);

      const float q0 = x0 * inv;
      const float q1 = x1 * inv;

      if constexpr (!IS_GLOBAL) {
        float c, s;
        glimmer_attn::compute_rope_cos_sin_f64(rope_pos, tid, rope_theta, c, s);
        dst[d0] = glimmer_attn::f32_to_bf16(q0 * c - q1 * s);
        dst[d1] = glimmer_attn::f32_to_bf16(q1 * c + q0 * s);
      } else {
        dst[d0] = glimmer_attn::f32_to_bf16(q0);
        dst[d1] = glimmer_attn::f32_to_bf16(q1);
      }
      if constexpr (APPLY_ROW_SCALE) {
        if (gate_inout_opt != nullptr) {
          __nv_bfloat16* g_ptr = gate_inout_opt + static_cast<int64_t>(tok) * gate_stride + by * kHd;
          const float g_scale = row_s2 * seg_r_g;
          g_ptr[d0] = glimmer_attn::f32_to_bf16(glimmer_attn::bf16_to_f32(g_ptr[d0]) * g_scale);
          g_ptr[d1] = glimmer_attn::f32_to_bf16(glimmer_attn::bf16_to_f32(g_ptr[d1]) * g_scale);
        }
      }
    } else {
      const int32_t h_kv = by - kHq;
      const int32_t slot = __ldg(d_tok_slot + tok);
      const __nv_bfloat16* k_src = k_in + static_cast<int64_t>(tok) * k_stride + h_kv * kHd;
      const __nv_bfloat16* v_src = v_in + static_cast<int64_t>(tok) * v_stride + h_kv * kHd;

      float kx0 = glimmer_attn::bf16_to_f32(__ldg(k_src + d0));
      float kx1 = glimmer_attn::bf16_to_f32(__ldg(k_src + d1));
      __nv_bfloat16 vb0 = __ldg(v_src + d0);
      __nv_bfloat16 vb1 = __ldg(v_src + d1);
      if constexpr (APPLY_ROW_SCALE) {
        const float k_scale = row_s2 * seg_r_k;
        const float v_scale = row_s2 * seg_r_v;
        kx0 = glimmer_attn::bf16_to_f32(glimmer_attn::f32_to_bf16(kx0 * k_scale));
        kx1 = glimmer_attn::bf16_to_f32(glimmer_attn::f32_to_bf16(kx1 * k_scale));
        vb0 = glimmer_attn::f32_to_bf16(glimmer_attn::bf16_to_f32(vb0) * v_scale);
        vb1 = glimmer_attn::f32_to_bf16(glimmer_attn::bf16_to_f32(vb1) * v_scale);
      }

      const float ksq = glimmer_attn::warp_reduce_sum(kx0 * kx0 + kx1 * kx1);
      if (lane == 0) s_w[warp] = ksq;
      __syncthreads();
      const float kinv = rsqrtf((s_w[0] + s_w[1]) * (1.0f / static_cast<float>(kHd)) + eps);

      const float k0 = kx0 * kinv;
      const float k1 = kx1 * kinv;

      if constexpr (!IS_GLOBAL) {
        float c, s;
        glimmer_attn::compute_rope_cos_sin_f64(rope_pos, tid, rope_theta, c, s);
        const __nv_bfloat16 kb0 = glimmer_attn::f32_to_bf16(k0 * c - k1 * s);
        const __nv_bfloat16 kb1 = glimmer_attn::f32_to_bf16(k1 * c + k0 * s);

        const int32_t seq_idx = __ldg(d_tok_seq + tok);
        const int32_t ql      = __ldg(d_seq_q_len + seq_idx);
        const int32_t fl      = __ldg(d_seq_flags + seq_idx);
        const bool use_stage =
            (swa_stage_opt != nullptr) && ((ql > 1) || ((fl & kSeqFlagNoSwaCommit) != 0));

        if (use_stage) {
          BF16TokenKV* dst_tok = swa_stage_opt + tok;
          dst_tok->k[h_kv][d0] = kb0;
          dst_tok->k[h_kv][d1] = kb1;
          dst_tok->v[h_kv][d0] = vb0;
          dst_tok->v[h_kv][d1] = vb1;
        } else {
          BF16Block16KV* slot_ptr = reinterpret_cast<BF16Block16KV*>(
              reinterpret_cast<uint8_t*>(swa_slot0) +
              static_cast<size_t>(slot) * kv_slot_stride_bytes);
          const int32_t blk = (kv_pos >> 4) & kSwaBlockMask;
          const int32_t tr  = kv_pos & 15;
          slot_ptr[blk].head[h_kv].k[tr][d0] = kb0;
          slot_ptr[blk].head[h_kv].k[tr][d1] = kb1;
          slot_ptr[blk].head[h_kv].v[tr][d0] = vb0;
          slot_ptr[blk].head[h_kv].v[tr][d1] = vb1;
        }
      } else if constexpr (!GLOBAL_IS_NVFP4) {
        BF16Block16KV* slot_ptr = reinterpret_cast<BF16Block16KV*>(
            global_slot0_bytes + static_cast<size_t>(slot) * kv_slot_stride_bytes);
        const int32_t blk = kv_pos >> 4;
        const int32_t tr  = kv_pos & 15;
        slot_ptr[blk].head[h_kv].k[tr][d0] = glimmer_attn::f32_to_bf16(k0);
        slot_ptr[blk].head[h_kv].k[tr][d1] = glimmer_attn::f32_to_bf16(k1);
        slot_ptr[blk].head[h_kv].v[tr][d0] = vb0;
        slot_ptr[blk].head[h_kv].v[tr][d1] = vb1;
      } else {
        s_k[d0] = glimmer_attn::bf16_to_f32(glimmer_attn::f32_to_bf16(k0));
        s_k[d1] = glimmer_attn::bf16_to_f32(glimmer_attn::f32_to_bf16(k1));
        s_v[d0] = glimmer_attn::bf16_to_f32(vb0);
        s_v[d1] = glimmer_attn::bf16_to_f32(vb1);
        __syncthreads();

        if (tid < 16) {
          const bool is_v = (tid >= 8);
          const int32_t b16 = tid & 7;
          const float* src_blk = (is_v ? s_v : s_k) + b16 * 16;
          float vals[16];
#pragma unroll
          for (int i = 0; i < 16; ++i) vals[i] = src_blk[i];
          uint2 q_blk;
          uint8_t sc_blk;
          glimmer_attn::quant_block16_nvfp4<false>(vals, 1.0f, q_blk, sc_blk);

          NVFP4Block16KV* slot_ptr = reinterpret_cast<NVFP4Block16KV*>(
              global_slot0_bytes + static_cast<size_t>(slot) * kv_slot_stride_bytes);
          const int32_t blk = kv_pos >> 4;
          const int32_t tr  = kv_pos & 15;
          auto& ht = slot_ptr[blk].head[h_kv];
          if (!is_v) {
            reinterpret_cast<uint2*>(ht.k_q[tr])[b16] = q_blk;
            ht.k_sc[tr][b16] = sc_blk;
          } else {
            reinterpret_cast<uint2*>(ht.v_q[tr])[b16] = q_blk;
            ht.v_sc[tr][b16] = sc_blk;
          }
        }
      }
    }
    if (tok + static_cast<int32_t>(gridDim.x) < M_total) {
      __syncthreads();
    }
  }

  glimmer_attn::pdl_launch_dependents();
}

// Wave 10.6 Ultra-Fast 1-Warp-Per-Head Mixed QK-Norm + RoPE + KV Store:
//   - 4 warps/CTA (128 threads), grid.y = 9 (by 0..7 -> 4 Q heads each = 32 Q heads;
//     by == 8 -> warps 0..1 handle both KV heads) -> 3.8x FEWER CTAs than grid.y=34!
//   - ZERO __syncthreads() across the entire kernel!
//   - Exact 2-half warp reduction (sum0 + sum1) is 0-ULP bit-identical to the 64-thread kernel!
template <bool IS_GLOBAL, bool GLOBAL_IS_NVFP4, bool IS_NEOX, bool APPLY_ROW_SCALE = false>
__global__ __launch_bounds__(128, 4)
void k_mixed_qknorm_rope_kvstore_fast(
    const __nv_bfloat16* __restrict__ q_in, int32_t q_stride,
    const __nv_bfloat16* __restrict__ k_in, int32_t k_stride,
    const __nv_bfloat16* __restrict__ v_in, int32_t v_stride,
    __nv_bfloat16* __restrict__ q_out,
    BF16Block16KV* __restrict__ swa_slot0,
    uint8_t* __restrict__ global_slot0_bytes,
    size_t kv_slot_stride_bytes,
    BF16TokenKV* __restrict__ swa_stage_opt,
    const int32_t* __restrict__ d_M_total,
    const int32_t* __restrict__ d_tok_seq,
    const int32_t* __restrict__ d_tok_slot,
    const int32_t* __restrict__ d_tok_pos,
    const int32_t* __restrict__ d_tok_rope_pos,
    const int32_t* __restrict__ d_seq_q_len,
    const int32_t* __restrict__ d_seq_flags,
    float rope_theta,
    float eps,
    const float* __restrict__ d_row_s2_opt = nullptr,
    float seg_r_k = 1.0f,
    float seg_r_v = 1.0f,
    float seg_r_g = 1.0f,
    __nv_bfloat16* __restrict__ gate_inout_opt = nullptr,
    int32_t gate_stride = 0) {
  const int32_t by   = static_cast<int32_t>(blockIdx.y);  // 0..7: Q (4 heads/CTA), 8: KV (2 heads)
  const int32_t tid  = static_cast<int32_t>(threadIdx.x); // 0..127
  const int32_t warp = tid >> 5;                          // 0..3
  const int32_t lane = tid & 31;                          // 0..31

  glimmer_attn::pdl_wait_prior();

  const int32_t M_total = __ldg(d_M_total);
  if (static_cast<int32_t>(blockIdx.x) >= M_total) {
    glimmer_attn::pdl_launch_dependents();
    return;
  }

  const int32_t p0   = lane;
  const int32_t p1   = lane + 32;
  const int32_t d0_a = IS_NEOX ? p0 : (p0 * 2);
  const int32_t d1_a = IS_NEOX ? (p0 + 64) : (p0 * 2 + 1);
  const int32_t d0_b = IS_NEOX ? p1 : (p1 * 2);
  const int32_t d1_b = IS_NEOX ? (p1 + 64) : (p1 * 2 + 1);

  __shared__ float s_k[kHkv][kHd];
  __shared__ float s_v[kHkv][kHd];

  if (by < 8) {
    const int32_t h_q = by * 4 + warp;
    for (int32_t tok = static_cast<int32_t>(blockIdx.x);
         tok < M_total;
         tok += static_cast<int32_t>(gridDim.x)) {
      const float row_s2 = APPLY_ROW_SCALE ? __ldg(d_row_s2_opt + tok) : 1.0f;
      const __nv_bfloat16* src = q_in + static_cast<int64_t>(tok) * q_stride + h_q * kHd;
      __nv_bfloat16* dst = q_out + (static_cast<int64_t>(tok) * kHq + h_q) * kHd;

      float x0a = glimmer_attn::bf16_to_f32(__ldg(src + d0_a));
      float x1a = glimmer_attn::bf16_to_f32(__ldg(src + d1_a));
      float x0b = glimmer_attn::bf16_to_f32(__ldg(src + d0_b));
      float x1b = glimmer_attn::bf16_to_f32(__ldg(src + d1_b));
      if constexpr (APPLY_ROW_SCALE) {
        x0a = glimmer_attn::bf16_to_f32(glimmer_attn::f32_to_bf16(x0a * row_s2));
        x1a = glimmer_attn::bf16_to_f32(glimmer_attn::f32_to_bf16(x1a * row_s2));
        x0b = glimmer_attn::bf16_to_f32(glimmer_attn::f32_to_bf16(x0b * row_s2));
        x1b = glimmer_attn::bf16_to_f32(glimmer_attn::f32_to_bf16(x1b * row_s2));
      }

      const float sum0 = glimmer_attn::warp_reduce_sum(x0a * x0a + x1a * x1a);
      const float sum1 = glimmer_attn::warp_reduce_sum(x0b * x0b + x1b * x1b);
      const float inv  = rsqrtf((sum0 + sum1) * (1.0f / static_cast<float>(kHd)) + eps);

      const float q0a = x0a * inv;
      const float q1a = x1a * inv;
      const float q0b = x0b * inv;
      const float q1b = x1b * inv;

      if constexpr (!IS_GLOBAL) {
        const int32_t rope_pos = __ldg(d_tok_rope_pos + tok);
        float ca, sa, cb, sb;
        glimmer_attn::compute_rope_cos_sin_f64(rope_pos, p0, rope_theta, ca, sa);
        glimmer_attn::compute_rope_cos_sin_f64(rope_pos, p1, rope_theta, cb, sb);
        dst[d0_a] = glimmer_attn::f32_to_bf16(q0a * ca - q1a * sa);
        dst[d1_a] = glimmer_attn::f32_to_bf16(q1a * ca + q0a * sa);
        dst[d0_b] = glimmer_attn::f32_to_bf16(q0b * cb - q1b * sb);
        dst[d1_b] = glimmer_attn::f32_to_bf16(q1b * cb + q0b * sb);
      } else {
        dst[d0_a] = glimmer_attn::f32_to_bf16(q0a);
        dst[d1_a] = glimmer_attn::f32_to_bf16(q1a);
        dst[d0_b] = glimmer_attn::f32_to_bf16(q0b);
        dst[d1_b] = glimmer_attn::f32_to_bf16(q1b);
      }
      if constexpr (APPLY_ROW_SCALE) {
        if (gate_inout_opt != nullptr) {
          __nv_bfloat16* g_ptr = gate_inout_opt + static_cast<int64_t>(tok) * gate_stride + h_q * kHd;
          const float g_scale = row_s2 * seg_r_g;
          g_ptr[d0_a] = glimmer_attn::f32_to_bf16(glimmer_attn::bf16_to_f32(g_ptr[d0_a]) * g_scale);
          g_ptr[d1_a] = glimmer_attn::f32_to_bf16(glimmer_attn::bf16_to_f32(g_ptr[d1_a]) * g_scale);
          g_ptr[d0_b] = glimmer_attn::f32_to_bf16(glimmer_attn::bf16_to_f32(g_ptr[d0_b]) * g_scale);
          g_ptr[d1_b] = glimmer_attn::f32_to_bf16(glimmer_attn::bf16_to_f32(g_ptr[d1_b]) * g_scale);
        }
      }
    }
  } else if (warp < kHkv) {
    const int32_t h_kv = warp;
    for (int32_t tok = static_cast<int32_t>(blockIdx.x);
         tok < M_total;
         tok += static_cast<int32_t>(gridDim.x)) {
      const int32_t kv_pos   = __ldg(d_tok_pos + tok);
      const int32_t rope_pos = __ldg(d_tok_rope_pos + tok);
      const int32_t slot     = __ldg(d_tok_slot + tok);
      const float row_s2     = APPLY_ROW_SCALE ? __ldg(d_row_s2_opt + tok) : 1.0f;
      const __nv_bfloat16* k_src = k_in + static_cast<int64_t>(tok) * k_stride + h_kv * kHd;
      const __nv_bfloat16* v_src = v_in + static_cast<int64_t>(tok) * v_stride + h_kv * kHd;

      float kx0a = glimmer_attn::bf16_to_f32(__ldg(k_src + d0_a));
      float kx1a = glimmer_attn::bf16_to_f32(__ldg(k_src + d1_a));
      float kx0b = glimmer_attn::bf16_to_f32(__ldg(k_src + d0_b));
      float kx1b = glimmer_attn::bf16_to_f32(__ldg(k_src + d1_b));
      __nv_bfloat16 vb0a = __ldg(v_src + d0_a);
      __nv_bfloat16 vb1a = __ldg(v_src + d1_a);
      __nv_bfloat16 vb0b = __ldg(v_src + d0_b);
      __nv_bfloat16 vb1b = __ldg(v_src + d1_b);
      if constexpr (APPLY_ROW_SCALE) {
        const float k_scale = row_s2 * seg_r_k;
        const float v_scale = row_s2 * seg_r_v;
        kx0a = glimmer_attn::bf16_to_f32(glimmer_attn::f32_to_bf16(kx0a * k_scale));
        kx1a = glimmer_attn::bf16_to_f32(glimmer_attn::f32_to_bf16(kx1a * k_scale));
        kx0b = glimmer_attn::bf16_to_f32(glimmer_attn::f32_to_bf16(kx0b * k_scale));
        kx1b = glimmer_attn::bf16_to_f32(glimmer_attn::f32_to_bf16(kx1b * k_scale));
        vb0a = glimmer_attn::f32_to_bf16(glimmer_attn::bf16_to_f32(vb0a) * v_scale);
        vb1a = glimmer_attn::f32_to_bf16(glimmer_attn::bf16_to_f32(vb1a) * v_scale);
        vb0b = glimmer_attn::f32_to_bf16(glimmer_attn::bf16_to_f32(vb0b) * v_scale);
        vb1b = glimmer_attn::f32_to_bf16(glimmer_attn::bf16_to_f32(vb1b) * v_scale);
      }

      const float ksum0 = glimmer_attn::warp_reduce_sum(kx0a * kx0a + kx1a * kx1a);
      const float ksum1 = glimmer_attn::warp_reduce_sum(kx0b * kx0b + kx1b * kx1b);
      const float kinv  = rsqrtf((ksum0 + ksum1) * (1.0f / static_cast<float>(kHd)) + eps);

      const float k0a = kx0a * kinv;
      const float k1a = kx1a * kinv;
      const float k0b = kx0b * kinv;
      const float k1b = kx1b * kinv;

      if constexpr (!IS_GLOBAL) {
        float ca, sa, cb, sb;
        glimmer_attn::compute_rope_cos_sin_f64(rope_pos, p0, rope_theta, ca, sa);
        glimmer_attn::compute_rope_cos_sin_f64(rope_pos, p1, rope_theta, cb, sb);
        const __nv_bfloat16 kb0a = glimmer_attn::f32_to_bf16(k0a * ca - k1a * sa);
        const __nv_bfloat16 kb1a = glimmer_attn::f32_to_bf16(k1a * ca + k0a * sa);
        const __nv_bfloat16 kb0b = glimmer_attn::f32_to_bf16(k0b * cb - k1b * sb);
        const __nv_bfloat16 kb1b = glimmer_attn::f32_to_bf16(k1b * cb + k0b * sb);

        const int32_t seq_idx = __ldg(d_tok_seq + tok);
        const int32_t ql      = __ldg(d_seq_q_len + seq_idx);
        const int32_t fl      = __ldg(d_seq_flags + seq_idx);
        const bool use_stage =
            (swa_stage_opt != nullptr) && ((ql > 1) || ((fl & kSeqFlagNoSwaCommit) != 0));

        if (use_stage) {
          BF16TokenKV* dst_tok = swa_stage_opt + tok;
          dst_tok->k[h_kv][d0_a] = kb0a;
          dst_tok->k[h_kv][d1_a] = kb1a;
          dst_tok->k[h_kv][d0_b] = kb0b;
          dst_tok->k[h_kv][d1_b] = kb1b;
          dst_tok->v[h_kv][d0_a] = vb0a;
          dst_tok->v[h_kv][d1_a] = vb1a;
          dst_tok->v[h_kv][d0_b] = vb0b;
          dst_tok->v[h_kv][d1_b] = vb1b;
        } else {
          BF16Block16KV* slot_ptr = reinterpret_cast<BF16Block16KV*>(
              reinterpret_cast<uint8_t*>(swa_slot0) +
              static_cast<size_t>(slot) * kv_slot_stride_bytes);
          const int32_t blk = (kv_pos >> 4) & kSwaBlockMask;
          const int32_t tr  = kv_pos & 15;
          slot_ptr[blk].head[h_kv].k[tr][d0_a] = kb0a;
          slot_ptr[blk].head[h_kv].k[tr][d1_a] = kb1a;
          slot_ptr[blk].head[h_kv].k[tr][d0_b] = kb0b;
          slot_ptr[blk].head[h_kv].k[tr][d1_b] = kb1b;
          slot_ptr[blk].head[h_kv].v[tr][d0_a] = vb0a;
          slot_ptr[blk].head[h_kv].v[tr][d1_a] = vb1a;
          slot_ptr[blk].head[h_kv].v[tr][d0_b] = vb0b;
          slot_ptr[blk].head[h_kv].v[tr][d1_b] = vb1b;
        }
      } else if constexpr (!GLOBAL_IS_NVFP4) {
        BF16Block16KV* slot_ptr = reinterpret_cast<BF16Block16KV*>(
            global_slot0_bytes + static_cast<size_t>(slot) * kv_slot_stride_bytes);
        const int32_t blk = kv_pos >> 4;
        const int32_t tr  = kv_pos & 15;
        slot_ptr[blk].head[h_kv].k[tr][d0_a] = glimmer_attn::f32_to_bf16(k0a);
        slot_ptr[blk].head[h_kv].k[tr][d1_a] = glimmer_attn::f32_to_bf16(k1a);
        slot_ptr[blk].head[h_kv].k[tr][d0_b] = glimmer_attn::f32_to_bf16(k0b);
        slot_ptr[blk].head[h_kv].k[tr][d1_b] = glimmer_attn::f32_to_bf16(k1b);
        slot_ptr[blk].head[h_kv].v[tr][d0_a] = vb0a;
        slot_ptr[blk].head[h_kv].v[tr][d1_a] = vb1a;
        slot_ptr[blk].head[h_kv].v[tr][d0_b] = vb0b;
        slot_ptr[blk].head[h_kv].v[tr][d1_b] = vb1b;
      } else {
        s_k[h_kv][d0_a] = glimmer_attn::bf16_to_f32(glimmer_attn::f32_to_bf16(k0a));
        s_k[h_kv][d1_a] = glimmer_attn::bf16_to_f32(glimmer_attn::f32_to_bf16(k1a));
        s_k[h_kv][d0_b] = glimmer_attn::bf16_to_f32(glimmer_attn::f32_to_bf16(k0b));
        s_k[h_kv][d1_b] = glimmer_attn::bf16_to_f32(glimmer_attn::f32_to_bf16(k1b));
        s_v[h_kv][d0_a] = glimmer_attn::bf16_to_f32(vb0a);
        s_v[h_kv][d1_a] = glimmer_attn::bf16_to_f32(vb1a);
        s_v[h_kv][d0_b] = glimmer_attn::bf16_to_f32(vb0b);
        s_v[h_kv][d1_b] = glimmer_attn::bf16_to_f32(vb1b);
        __syncwarp();

        if (lane < 16) {
          const bool is_v = (lane >= 8);
          const int32_t b16 = lane & 7;
          const float* src_blk = (is_v ? s_v[h_kv] : s_k[h_kv]) + b16 * 16;
          float vals[16];
#pragma unroll
          for (int i = 0; i < 16; ++i) vals[i] = src_blk[i];
          uint2 q_blk;
          uint8_t sc_blk;
          glimmer_attn::quant_block16_nvfp4<false>(vals, 1.0f, q_blk, sc_blk);

          NVFP4Block16KV* slot_ptr = reinterpret_cast<NVFP4Block16KV*>(
              global_slot0_bytes + static_cast<size_t>(slot) * kv_slot_stride_bytes);
          const int32_t blk = kv_pos >> 4;
          const int32_t tr  = kv_pos & 15;
          auto& ht = slot_ptr[blk].head[h_kv];
          if (!is_v) {
            reinterpret_cast<uint2*>(ht.k_q[tr])[b16] = q_blk;
            ht.k_sc[tr][b16] = sc_blk;
          } else {
            reinterpret_cast<uint2*>(ht.v_q[tr])[b16] = q_blk;
            ht.v_sc[tr][b16] = sc_blk;
          }
        }
        __syncwarp();
      }
    }
  }

  glimmer_attn::pdl_launch_dependents();
}

static inline void launch_mixed_qknorm_rope_kvstore(
    const __nv_bfloat16* q_in, int32_t q_stride,
    const __nv_bfloat16* k_in, int32_t k_stride,
    const __nv_bfloat16* v_in, int32_t v_stride,
    __nv_bfloat16* q_out,
    GlimmerHybridKVCache& kv,
    int32_t layer_id,
    const GlimmerRaggedBatchDesc& desc,
    BF16TokenKV* swa_stage_opt = nullptr,
    float rope_theta = kRopeTheta,
    float eps = kRmsEps,
    bool is_neox_style = true,
    bool graph_safe = false,
    cudaStream_t stream = nullptr,
    int32_t M_cap_hint = 0,
    const float* d_row_s2_opt = nullptr,
    float seg_r_k = 1.0f,
    float seg_r_v = 1.0f,
    float seg_r_g = 1.0f,
    __nv_bfloat16* gate_inout_opt = nullptr,
    int32_t gate_stride = 0) {
  if (!desc.ready) return;
  int32_t grid_x = graph_safe
                       ? ((M_cap_hint > 0)
                              ? std::min<int32_t>(std::min<int32_t>(desc.max_tokens, M_cap_hint), 512)
                              : std::min<int32_t>(desc.max_tokens, 512))
                       : desc.host_M_total;
  if (grid_x <= 0) return;

  // Use 1-warp-per-head 9-row grid (4 heads/CTA, 3.8x fewer CTAs, 0 __syncthreads!) when grid_x >= 8;
  // keep legacy 34-row grid for tiny M < 8 so small batches still saturate >= 34 SMs!
  const bool use_fast = (grid_x >= 8);
  const dim3 grid(static_cast<unsigned>(grid_x), use_fast ? 9u : static_cast<unsigned>(kHq + kHkv));
  const dim3 block(use_fast ? 128u : 64u);

  auto dispatch_scaled = [&](auto fn_swa_neox, auto fn_swa_pair, auto fn_glob_fp4, auto fn_glob_bf16) {
    if (!glimmer_attn::is_global_layer(layer_id)) {
      BF16Block16KV* swa_slot0 = kv.swa_layer_ptr(0, layer_id);
      if (is_neox_style) {
        glimmer_attn::launch_kernel_pdl(
            fn_swa_neox, grid, block, 0, stream,
            q_in, q_stride, k_in, k_stride, v_in, v_stride, q_out,
            swa_slot0, static_cast<uint8_t*>(nullptr), kv.swa_slot_stride_bytes(),
            swa_stage_opt, desc.d_M_total, desc.d_tok_seq, desc.d_tok_slot,
            desc.d_tok_pos, desc.d_tok_rope_pos, desc.d_seq_q_len, desc.d_seq_flags,
            rope_theta, eps, d_row_s2_opt, seg_r_k, seg_r_v, seg_r_g, gate_inout_opt, gate_stride);
      } else {
        glimmer_attn::launch_kernel_pdl(
            fn_swa_pair, grid, block, 0, stream,
            q_in, q_stride, k_in, k_stride, v_in, v_stride, q_out,
            swa_slot0, static_cast<uint8_t*>(nullptr), kv.swa_slot_stride_bytes(),
            swa_stage_opt, desc.d_M_total, desc.d_tok_seq, desc.d_tok_slot,
            desc.d_tok_pos, desc.d_tok_rope_pos, desc.d_seq_q_len, desc.d_seq_flags,
            rope_theta, eps, d_row_s2_opt, seg_r_k, seg_r_v, seg_r_g, gate_inout_opt, gate_stride);
      }
    } else if (kv.cfg.global_mode == GlobalKVMode::NVFP4_UNIT) {
      uint8_t* g_slot0 = reinterpret_cast<uint8_t*>(kv.global_nvfp4_ptr(0, layer_id));
      glimmer_attn::launch_kernel_pdl(
          fn_glob_fp4, grid, block, 0, stream,
          q_in, q_stride, k_in, k_stride, v_in, v_stride, q_out,
          static_cast<BF16Block16KV*>(nullptr), g_slot0, kv.global_slot_stride_bytes(),
          static_cast<BF16TokenKV*>(nullptr), desc.d_M_total, desc.d_tok_seq, desc.d_tok_slot,
          desc.d_tok_pos, desc.d_tok_rope_pos, desc.d_seq_q_len, desc.d_seq_flags,
          rope_theta, eps, d_row_s2_opt, seg_r_k, seg_r_v, seg_r_g, gate_inout_opt, gate_stride);
    } else {
      uint8_t* g_slot0 = reinterpret_cast<uint8_t*>(kv.global_bf16_ptr(0, layer_id));
      glimmer_attn::launch_kernel_pdl(
          fn_glob_bf16, grid, block, 0, stream,
          q_in, q_stride, k_in, k_stride, v_in, v_stride, q_out,
          static_cast<BF16Block16KV*>(nullptr), g_slot0, kv.global_slot_stride_bytes(),
          static_cast<BF16TokenKV*>(nullptr), desc.d_M_total, desc.d_tok_seq, desc.d_tok_slot,
          desc.d_tok_pos, desc.d_tok_rope_pos, desc.d_seq_q_len, desc.d_seq_flags,
          rope_theta, eps, d_row_s2_opt, seg_r_k, seg_r_v, seg_r_g, gate_inout_opt, gate_stride);
    }
  };

  if (d_row_s2_opt != nullptr) {
    dispatch_scaled(
        use_fast ? k_mixed_qknorm_rope_kvstore_fast<false, false, true, true>
                 : k_mixed_qknorm_rope_kvstore<false, false, true, true>,
        use_fast ? k_mixed_qknorm_rope_kvstore_fast<false, false, false, true>
                 : k_mixed_qknorm_rope_kvstore<false, false, false, true>,
        use_fast ? k_mixed_qknorm_rope_kvstore_fast<true, true, true, true>
                 : k_mixed_qknorm_rope_kvstore<true, true, true, true>,
        use_fast ? k_mixed_qknorm_rope_kvstore_fast<true, false, true, true>
                 : k_mixed_qknorm_rope_kvstore<true, false, true, true>);
  } else {
    dispatch_scaled(
        use_fast ? k_mixed_qknorm_rope_kvstore_fast<false, false, true, false>
                 : k_mixed_qknorm_rope_kvstore<false, false, true, false>,
        use_fast ? k_mixed_qknorm_rope_kvstore_fast<false, false, false, false>
                 : k_mixed_qknorm_rope_kvstore<false, false, false, false>,
        use_fast ? k_mixed_qknorm_rope_kvstore_fast<true, true, true, false>
                 : k_mixed_qknorm_rope_kvstore<true, true, true, false>,
        use_fast ? k_mixed_qknorm_rope_kvstore_fast<true, false, true, false>
                 : k_mixed_qknorm_rope_kvstore<true, false, true, false>);
  }
}

// Direct `swa_stage_opt` writes SWA K/V directly to caller-supplied staging buffer
// (e.g. `d_spec_swa_stage + s_idx * stride`, zero-copy without post-copy kernels!).
static inline void launch_mixed_qknorm_rope_kvstore_packed(
    const __nv_bfloat16* qkvg_in,
    __nv_bfloat16* q_out,
    GlimmerHybridKVCache& kv,
    int32_t layer_id,
    const GlimmerRaggedBatchDesc& desc,
    BF16TokenKV* swa_stage_opt = nullptr,
    bool graph_safe = false,
    cudaStream_t stream = nullptr,
    int32_t M_cap_hint = 0) {
  launch_mixed_qknorm_rope_kvstore(
      qkvg_in, kQkvGateDim,
      qkvg_in + kQDim, kQkvGateDim,
      qkvg_in + kQDim + kKvDim, kQkvGateDim,
      q_out, kv, layer_id, desc, swa_stage_opt,
      kRopeTheta, kRmsEps, true, graph_safe, stream, M_cap_hint);
}

static inline void launch_mixed_qknorm_rope_kvstore_packed_scaled(
    __nv_bfloat16* qkvg_inout,
    __nv_bfloat16* q_out,
    GlimmerHybridKVCache& kv,
    int32_t layer_id,
    const GlimmerRaggedBatchDesc& desc,
    BF16TokenKV* swa_stage_opt,
    const float* d_row_s2,
    float seg_r_k,
    float seg_r_v,
    float seg_r_g,
    bool graph_safe = false,
    cudaStream_t stream = nullptr,
    int32_t M_cap_hint = 0) {
  launch_mixed_qknorm_rope_kvstore(
      qkvg_inout, kQkvGateDim,
      qkvg_inout + kQDim, kQkvGateDim,
      qkvg_inout + kQDim + kKvDim, kQkvGateDim,
      q_out, kv, layer_id, desc, swa_stage_opt,
      kRopeTheta, kRmsEps, true, graph_safe, stream, M_cap_hint,
      d_row_s2, seg_r_k, seg_r_v, seg_r_g,
      (d_row_s2 != nullptr) ? (qkvg_inout + (kQDim + 2 * kKvDim)) : nullptr,
      (d_row_s2 != nullptr) ? kQkvGateDim : 0);
}

