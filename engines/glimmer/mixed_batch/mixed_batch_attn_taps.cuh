// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/glimmer/strata_glimmer_mixed_batch.cuh (inside namespace glimmer_mixed).
// =============================================================================
// 3. Ragged 16:1 GQA Mixed Prefill + Linear/Tree Verify FlashAttention + Gate
// =============================================================================
// WARPS=8 (256 threads, 42.6 KiB SMEM -> 2 CTAs/SM = 512 threads/SM on GB10!).
// 8 query tokens share each 16-token KV tile load -> 2x lower KV DRAM traffic
// across chunked prefill (M=17..8192), Tree-16/32/64 verify (uint64_t masks),
// and packed ragged B=1..32, M_tot <= 512 multi-slot verify!

__device__ __forceinline__ bool kv_pos_valid(
    int32_t kp,
    int32_t seq_pos0,
    int32_t k_lo_w,
    int32_t k_lim,
    bool has_tree_mask,
    uint64_t tree_mask_w) {
  if (kp < k_lo_w || kp >= k_lim) return false;
  if (has_tree_mask && kp >= seq_pos0) {
    const uint32_t j = static_cast<uint32_t>(kp - seq_pos0);
    return (j < static_cast<uint32_t>(kMaxTreeLen)) &&
           (((tree_mask_w >> j) & 1ULL) != 0ULL);
  }
  return true;
}

template <bool IS_SWA, bool IS_NVFP4>
__global__ __launch_bounds__(256, 2)
void k_mixed_attn_tc_gqa16(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    int32_t gate_stride,
    __nv_bfloat16* __restrict__ attn_out,
    const void* __restrict__ kv_slot0,
    size_t kv_slot_stride_bytes,
    const BF16TokenKV* __restrict__ swa_stage,
    const GlimmerMixedAttnTile* __restrict__ d_tiles,
    const int32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ d_tok_part_base,
    const int32_t* __restrict__ d_seq_slot_id,
    const int32_t* __restrict__ d_seq_pos0,
    const int32_t* __restrict__ d_seq_q_offset,
    const int32_t* __restrict__ d_seq_q_len,
    const int32_t* __restrict__ d_seq_flags,
    const uint64_t* __restrict__ d_seq_tree_mask,
    const int32_t* __restrict__ d_tok_rope_pos,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    float attn_scale,
    __half* __restrict__ pre_f16_out = nullptr) {
  const int32_t h_kv    = static_cast<int32_t>(blockIdx.y);
  const int32_t tid     = static_cast<int32_t>(threadIdx.x);  // 0..255 (8 warps)
  const int32_t warp    = tid >> 5;                           // 0..7
  const int32_t lane    = tid & 31;                           // 0..31
  const int32_t groupID = lane >> 2;                          // 0..7
  const int32_t tid4    = lane & 3;                           // 0..3

  glimmer_attn::pdl_wait_prior();

  const int32_t n_tiles = __ldg(d_num_tiles);
  if (static_cast<int32_t>(blockIdx.x) >= n_tiles) {
    glimmer_attn::pdl_launch_dependents();
    return;
  }

  static constexpr int32_t kStride = kHd + 8;  // 136 16-bit elems (0-way bank conflicts!)
  __shared__ uint16_t s_Q[kQBlockWarps][kGqaRatio][kStride];  // 34,816 B
  __shared__ uint16_t s_K[16][kStride];                       //  4,352 B
  __shared__ uint16_t s_V[16][kStride];                       //  4,352 B
  __shared__ int32_t  s_meta[8];                              //     32 B
  __shared__ uint64_t s_tree_mask[kQBlockWarps];              //     64 B (keeps 64-bit mask out of MMA regs!)

  const float scale_log2e = attn_scale * kLog2E;

  for (int32_t tile_id = static_cast<int32_t>(blockIdx.x);
       tile_id < n_tiles;
       tile_id += static_cast<int32_t>(gridDim.x)) {
    if (tid == 0) {
      const GlimmerMixedAttnTile tile = d_tiles[tile_id];
      const int32_t seq_idx = static_cast<int32_t>(tile.seq_idx);
      s_meta[0] = seq_idx;
      s_meta[1] = static_cast<int32_t>(tile.split_idx);
      s_meta[2] = static_cast<int32_t>(tile.n_splits);
      s_meta[3] = static_cast<int32_t>(tile.q_local_start);
      s_meta[4] = tile.c_beg;
      s_meta[5] = tile.c_end;
      s_meta[6] = __ldg(d_seq_q_offset + seq_idx);
      s_meta[7] = __ldg(d_seq_q_len + seq_idx);
    }
    __syncthreads();

    const int32_t seq_idx  = s_meta[0];
    const int32_t q_ls     = s_meta[3];
    const int32_t c_beg    = s_meta[4];
    const int32_t c_end    = s_meta[5];
    const int32_t q_offset = s_meta[6];
    const int32_t q_len    = s_meta[7];

    const int32_t local_idx = q_ls + warp;
    const bool    active    = (local_idx < q_len);
    const int32_t tok       = q_offset + local_idx;

    if (c_beg >= c_end) {
      const int32_t n_splits = s_meta[2];
      if (n_splits > 1 && active && tid4 == 0) {
        const int32_t sp = s_meta[1];
        const int32_t h0 = h_kv * kGqaRatio + groupID;
        const int32_t h1 = h0 + 8;
        const int32_t pbase = __ldg(d_tok_part_base + tok);
        const int64_t tok_base = static_cast<int64_t>(pbase) * kHq;
        const int64_t idx0 = tok_base + static_cast<int64_t>(h0) * n_splits + sp;
        const int64_t idx1 = tok_base + static_cast<int64_t>(h1) * n_splits + sp;
        part_m[idx0] = -1.0e30f;
        part_l[idx0] = 0.0f;
        part_m[idx1] = -1.0e30f;
        part_l[idx1] = 0.0f;
      }
      if (tile_id + static_cast<int32_t>(gridDim.x) < n_tiles) {
        __syncthreads();
      }
      continue;
    }

    // Cooperative load of each active warp's 16 Q heads (converting BF16->FP16 once if IS_NVFP4!)
    if (active) {
      const __nv_bfloat16* q_tok = q + (static_cast<int64_t>(tok) * kHq + h_kv * kGqaRatio) * kHd;
#pragma unroll
      for (int32_t iter = 0; iter < 8; ++iter) {
        const int32_t idx8 = lane + iter * 32;
        const int32_t g = idx8 >> 4;
        const int32_t c = idx8 & 15;
        const uint4 qv = __ldg(reinterpret_cast<const uint4*>(q_tok + g * kHd + c * 8));
        if constexpr (IS_NVFP4) {
          const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
          __half2 qh[4];
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            qh[k] = glimmer_attn::bf16x2_to_f16x2_clamped(qb[k]);
          }
          *reinterpret_cast<uint4*>(&s_Q[warp][g][c * 8]) = *reinterpret_cast<const uint4*>(qh);
        } else {
          *reinterpret_cast<uint4*>(&s_Q[warp][g][c * 8]) = qv;
        }
      }
    }
    __syncthreads();

    const int32_t slot     = __ldg(d_seq_slot_id + seq_idx);
    const int32_t seq_pos0 = __ldg(d_seq_pos0 + seq_idx);
    const int32_t flags    = __ldg(d_seq_flags + seq_idx);
    const bool has_tree_mask = (flags & kSeqFlagHasTreeMask) != 0;
    const bool use_swa_stage =
        IS_SWA && (swa_stage != nullptr) && ((q_len > 1) || ((flags & kSeqFlagNoSwaCommit) != 0));

    if (lane == 0) {
      s_tree_mask[warp] =
          (active && has_tree_mask)
              ? __ldg(d_seq_tree_mask + seq_idx * kMaxTreeLen + local_idx)
              : ~0ULL;
    }
    __syncwarp();
    const int32_t q_rope_pos = active ? __ldg(d_tok_rope_pos + tok) : seq_pos0;
    const int32_t k_lo_w = IS_SWA ? max(0, q_rope_pos - (kSwaWindow - 1)) : 0;
    const int32_t k_hi_w = seq_pos0 + local_idx + 1;

    const uint8_t* slot_kv_bytes =
        reinterpret_cast<const uint8_t*>(kv_slot0) +
        static_cast<size_t>(slot) * kv_slot_stride_bytes;

    float m0 = -1.0e30f, l0 = 0.0f;
    float m1 = -1.0e30f, l1 = 0.0f;
    float o[16][4];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      o[j][0] = 0.0f; o[j][1] = 0.0f; o[j][2] = 0.0f; o[j][3] = 0.0f;
    }

    const int32_t is_v   = tid >> 7;   // 0=K (threads 0..127), 1=V (threads 128..255)
    const int32_t loc_t  = tid & 127;
    const int32_t r_load = loc_t >> 3; // 0..15
    const int32_t blk    = loc_t & 7;  // 0..7 (16 elems = 1 NVFP4 block!)
    uint4* const  dst4   = reinterpret_cast<uint4*>(
        (is_v ? s_V[r_load] : s_K[r_load]) + blk * 16);

    for (int32_t k0 = c_beg; k0 < c_end; k0 += 16) {
      const int32_t kp = k0 + r_load;
      if (kp < c_end) {
        if constexpr (IS_NVFP4) {
          const auto& ht =
              reinterpret_cast<const NVFP4Block16KV*>(slot_kv_bytes)[k0 >> 4].head[h_kv];
          const uint2 q64 = __ldg(
              reinterpret_cast<const uint2*>(is_v ? ht.v_q[r_load] : ht.k_q[r_load]) + blk);
          const uint8_t sc8 = __ldg((is_v ? ht.v_sc[r_load] : ht.k_sc[r_load]) + blk);
          const __half2 sc_h2 = glimmer_attn::ue4m3_broadcast_half2(sc8);
          __half2 dh[8];
          glimmer_attn::dequant_block16_nvfp4_to_half2(q64, sc_h2, dh);
          dst4[0] = *reinterpret_cast<const uint4*>(&dh[0]);
          dst4[1] = *reinterpret_cast<const uint4*>(&dh[4]);
        } else if (IS_SWA && use_swa_stage && kp >= seq_pos0) {
          const BF16TokenKV* st = swa_stage + (q_offset + (kp - seq_pos0));
          const uint4* src4 = reinterpret_cast<const uint4*>(
              (is_v ? st->v[h_kv] : st->k[h_kv]) + blk * 16);
          dst4[0] = __ldg(src4 + 0);
          dst4[1] = __ldg(src4 + 1);
        } else {
          const int32_t b_idx = IS_SWA ? ((kp >> 4) & kSwaBlockMask) : (kp >> 4);
          const int32_t tr    = kp & 15;
          const auto& ht =
              reinterpret_cast<const BF16Block16KV*>(slot_kv_bytes)[b_idx].head[h_kv];
          const uint4* src4 = reinterpret_cast<const uint4*>(
              (is_v ? ht.v[tr] : ht.k[tr]) + blk * 16);
          dst4[0] = __ldg(src4 + 0);
          dst4[1] = __ldg(src4 + 1);
        }
      } else {
        dst4[0] = make_uint4(0u, 0u, 0u, 0u);
        dst4[1] = make_uint4(0u, 0u, 0u, 0u);
      }
      __syncthreads();

      const int32_t tile_hi = min(k0 + 16, c_end);
      const bool warp_has_valid = active && (max(k0, k_lo_w) < min(tile_hi, k_hi_w));

      if (warp_has_valid) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;

#pragma unroll
        for (int32_t k_off = 0; k_off < kHd; k_off += 16) {
          const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_Q[warp][groupID    ][k_off + tid4 * 2]);
          const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_Q[warp][groupID + 8][k_off + tid4 * 2]);
          const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_Q[warp][groupID    ][k_off + 8 + tid4 * 2]);
          const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_Q[warp][groupID + 8][k_off + 8 + tid4 * 2]);

          const uint32_t b0_lo = *reinterpret_cast<const uint32_t*>(&s_K[groupID    ][k_off + tid4 * 2]);
          const uint32_t b1_lo = *reinterpret_cast<const uint32_t*>(&s_K[groupID    ][k_off + 8 + tid4 * 2]);
          glimmer_attn::mma_m16n8k16<IS_NVFP4>(s0, s1, s2, s3, a0, a1, a2, a3, b0_lo, b1_lo);

          const uint32_t b0_hi = *reinterpret_cast<const uint32_t*>(&s_K[groupID + 8][k_off + tid4 * 2]);
          const uint32_t b1_hi = *reinterpret_cast<const uint32_t*>(&s_K[groupID + 8][k_off + 8 + tid4 * 2]);
          glimmer_attn::mma_m16n8k16<IS_NVFP4>(s4, s5, s6, s7, a0, a1, a2, a3, b0_hi, b1_hi);
        }

        const int32_t k_lim = min(tile_hi, k_hi_w);
        const int32_t kp0 = k0 + tid4 * 2;
        const int32_t kp1 = kp0 + 1;
        const int32_t kp4 = kp0 + 8;
        const int32_t kp5 = kp0 + 9;
        const uint64_t tree_mask_w =
            (has_tree_mask && tile_hi > seq_pos0) ? s_tree_mask[warp] : ~0ULL;

        const bool v0 = kv_pos_valid(kp0, seq_pos0, k_lo_w, k_lim, has_tree_mask, tree_mask_w);
        const bool v1 = kv_pos_valid(kp1, seq_pos0, k_lo_w, k_lim, has_tree_mask, tree_mask_w);
        const bool v4 = kv_pos_valid(kp4, seq_pos0, k_lo_w, k_lim, has_tree_mask, tree_mask_w);
        const bool v5 = kv_pos_valid(kp5, seq_pos0, k_lo_w, k_lim, has_tree_mask, tree_mask_w);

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
        const float al0 = (l0 > 0.0f) ? exp2f(m0 - m0_new) : 0.0f;
        const float al1 = (l1 > 0.0f) ? exp2f(m1 - m1_new) : 0.0f;

        const float p0 = v0 ? exp2f(s0 - m0_new) : 0.0f;
        const float p1 = v1 ? exp2f(s1 - m0_new) : 0.0f;
        const float p4 = v4 ? exp2f(s4 - m0_new) : 0.0f;
        const float p5 = v5 ? exp2f(s5 - m0_new) : 0.0f;

        const float p2 = v0 ? exp2f(s2 - m1_new) : 0.0f;
        const float p3 = v1 ? exp2f(s3 - m1_new) : 0.0f;
        const float p6 = v4 ? exp2f(s6 - m1_new) : 0.0f;
        const float p7 = v5 ? exp2f(s7 - m1_new) : 0.0f;

        float lt0 = (p0 + p1) + (p4 + p5);
        lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 1);
        lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 2);

        float lt1 = (p2 + p3) + (p6 + p7);
        lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 1);
        lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 2);

        l0 = l0 * al0 + lt0;
        l1 = l1 * al1 + lt1;
        m0 = m0_new;
        m1 = m1_new;

#pragma unroll
        for (int j = 0; j < 16; ++j) {
          o[j][0] *= al0; o[j][1] *= al0;
          o[j][2] *= al1; o[j][3] *= al1;
        }

        const uint32_t pa0 = glimmer_attn::pack_16x2_u32<IS_NVFP4>(p0, p1);
        const uint32_t pa1 = glimmer_attn::pack_16x2_u32<IS_NVFP4>(p2, p3);
        const uint32_t pa2 = glimmer_attn::pack_16x2_u32<IS_NVFP4>(p4, p5);
        const uint32_t pa3 = glimmer_attn::pack_16x2_u32<IS_NVFP4>(p6, p7);

#pragma unroll
        for (int32_t j = 0; j < 16; ++j) {
          uint32_t bv0, bv1;
          glimmer_attn::ldmatrix_x2_trans(bv0, bv1, &s_V[lane & 15][j * 8]);
          glimmer_attn::mma_m16n8k16<IS_NVFP4>(
              o[j][0], o[j][1], o[j][2], o[j][3], pa0, pa1, pa2, pa3, bv0, bv1);
        }
      }
      __syncthreads();
    }

    if (active) {
      const int32_t h0       = h_kv * kGqaRatio + groupID;
      const int32_t h1       = h0 + 8;
      const int32_t n_splits = s_meta[2];
      if (n_splits > 1) {
        const int32_t sp    = s_meta[1];
        const int32_t pbase = __ldg(d_tok_part_base + tok);
        const int64_t tok_base = static_cast<int64_t>(pbase) * kHq;
        const int64_t idx0  = tok_base + static_cast<int64_t>(h0) * n_splits + sp;
        const int64_t idx1  = tok_base + static_cast<int64_t>(h1) * n_splits + sp;
        if (tid4 == 0) {
          part_m[idx0] = m0;
          part_l[idx0] = l0;
          part_m[idx1] = m1;
          part_l[idx1] = l1;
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
        const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        const __nv_bfloat16* g_row0 = gate + static_cast<int64_t>(tok) * gate_stride + h0 * kHd;
        const __nv_bfloat16* g_row1 = gate + static_cast<int64_t>(tok) * gate_stride + h1 * kHd;
        __nv_bfloat16* out_row0 = attn_out + (static_cast<int64_t>(tok) * kHq + h0) * kHd;
        __nv_bfloat16* out_row1 = attn_out + (static_cast<int64_t>(tok) * kHq + h1) * kHd;
        __half* f16_row0 = pre_f16_out ? (pre_f16_out + (static_cast<int64_t>(tok) * kHq + h0) * kHd) : nullptr;
        __half* f16_row1 = pre_f16_out ? (pre_f16_out + (static_cast<int64_t>(tok) * kHq + h1) * kHd) : nullptr;

#pragma unroll
        for (int32_t j = 0; j < 16; ++j) {
          const int32_t d = j * 8 + tid4 * 2;
          const float2 g0 = __bfloat1622float2(
              *reinterpret_cast<const __nv_bfloat162*>(g_row0 + d));
          const float2 g1 = __bfloat1622float2(
              *reinterpret_cast<const __nv_bfloat162*>(g_row1 + d));
          const float y0x = (o[j][0] * inv_l0) * glimmer_attn::fast_sigmoid(g0.x);
          const float y0y = (o[j][1] * inv_l0) * glimmer_attn::fast_sigmoid(g0.y);
          const float y1x = (o[j][2] * inv_l1) * glimmer_attn::fast_sigmoid(g1.x);
          const float y1y = (o[j][3] * inv_l1) * glimmer_attn::fast_sigmoid(g1.y);
          const __nv_bfloat162 b0 = __floats2bfloat162_rn(y0x, y0y);
          const __nv_bfloat162 b1 = __floats2bfloat162_rn(y1x, y1y);
          *reinterpret_cast<__nv_bfloat162*>(out_row0 + d) = b0;
          *reinterpret_cast<__nv_bfloat162*>(out_row1 + d) = b1;
          if (pre_f16_out != nullptr) {
            *reinterpret_cast<__half2*>(f16_row0 + d) = glimmer_attn::bf16x2_to_f16x2_clamped(b0);
            *reinterpret_cast<__half2*>(f16_row1 + d) = glimmer_attn::bf16x2_to_f16x2_clamped(b1);
          }
        }
      }
    }

    if (tile_id + static_cast<int32_t>(gridDim.x) < n_tiles) {
      __syncthreads();
    }
  }

  glimmer_attn::pdl_launch_dependents();
}

// Wave 10.6 Dual-4-Warp Small-Batch Tree/OmniTrie Kernel (WARPS=4, blockIdx.z in {0, 1}!):
//   - Consumes the exact same kQBlockWarps=8 GlimmerMixedAttnTile descriptors (100% TP compatible!)
//     by splitting each 8-token tile across 2 independent 4-warp CTAs (q_sub = blockIdx.z * 4).
//   - 26.1 KiB SMEM (vs 43.6 KiB -> 3-4 CTAs/SM!), 128-bit uint4 coalesced NVFP4 loads +
//     ue4m3x2_to_half2 dual-scale decode (identical to CHAIN16!), 2x more active SMs at n_splits=1!
//   - Contiguous [h][sp] partial layout (512B stride vs 16 KiB conflict stride!)
template <bool IS_SWA, bool IS_NVFP4>
__global__ __launch_bounds__(128, 3)
void k_mixed_attn_tc_gqa16_w4(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    int32_t gate_stride,
    __nv_bfloat16* __restrict__ attn_out,
    const void* __restrict__ kv_slot0,
    size_t kv_slot_stride_bytes,
    const BF16TokenKV* __restrict__ swa_stage,
    const GlimmerMixedAttnTile* __restrict__ d_tiles,
    const int32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ d_tok_part_base,
    const int32_t* __restrict__ d_seq_slot_id,
    const int32_t* __restrict__ d_seq_pos0,
    const int32_t* __restrict__ d_seq_q_offset,
    const int32_t* __restrict__ d_seq_q_len,
    const int32_t* __restrict__ d_seq_flags,
    const uint64_t* __restrict__ d_seq_tree_mask,
    const int32_t* __restrict__ d_tok_rope_pos,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    float attn_scale,
    __half* __restrict__ pre_f16_out = nullptr) {
  const int32_t h_kv    = static_cast<int32_t>(blockIdx.y);
  const int32_t q_sub   = static_cast<int32_t>(blockIdx.z) * 4;  // 0 or 4
  const int32_t tid     = static_cast<int32_t>(threadIdx.x);     // 0..127 (4 warps)
  const int32_t warp    = tid >> 5;                              // 0..3
  const int32_t lane    = tid & 31;                              // 0..31
  const int32_t groupID = lane >> 2;                             // 0..7
  const int32_t tid4    = lane & 3;                              // 0..3

  glimmer_attn::pdl_wait_prior();

  const int32_t n_tiles = __ldg(d_num_tiles);
  if (static_cast<int32_t>(blockIdx.x) >= n_tiles) {
    glimmer_attn::pdl_launch_dependents();
    return;
  }

  static constexpr int32_t kStride = kHd + 8;  // 136 16-bit elems (0-way bank conflicts!)
  __shared__ uint16_t s_Q[4][kGqaRatio][kStride];  // 17,408 B
  __shared__ uint16_t s_K[16][kStride];            //  4,352 B
  __shared__ uint16_t s_V[16][kStride];            //  4,352 B
  __shared__ int32_t  s_meta[8];                   //     32 B
  __shared__ uint64_t s_tree_mask[4];              //     32 B (Total = 26,176 B!)

  const float scale_log2e = attn_scale * kLog2E;

  for (int32_t tile_id = static_cast<int32_t>(blockIdx.x);
       tile_id < n_tiles;
       tile_id += static_cast<int32_t>(gridDim.x)) {
    if (tid == 0) {
      const GlimmerMixedAttnTile tile = d_tiles[tile_id];
      const int32_t seq_idx = static_cast<int32_t>(tile.seq_idx);
      s_meta[0] = seq_idx;
      s_meta[1] = static_cast<int32_t>(tile.split_idx);
      s_meta[2] = static_cast<int32_t>(tile.n_splits);
      s_meta[3] = static_cast<int32_t>(tile.q_local_start);
      s_meta[4] = tile.c_beg;
      s_meta[5] = tile.c_end;
      s_meta[6] = __ldg(d_seq_q_offset + seq_idx);
      s_meta[7] = __ldg(d_seq_q_len + seq_idx);
    }
    __syncthreads();

    const int32_t seq_idx  = s_meta[0];
    const int32_t q_ls     = s_meta[3];
    const int32_t c_beg    = s_meta[4];
    const int32_t c_end    = s_meta[5];
    const int32_t q_offset = s_meta[6];
    const int32_t q_len    = s_meta[7];

    // Skip upper half-tile if all 4 warps are past q_len (e.g., M <= 4)
    if (q_ls + q_sub >= q_len) {
      if (tile_id + static_cast<int32_t>(gridDim.x) < n_tiles) {
        __syncthreads();
      }
      continue;
    }

    const int32_t local_idx = q_ls + q_sub + warp;
    const bool    active    = (local_idx < q_len);
    const int32_t tok       = q_offset + local_idx;

    if (c_beg >= c_end) {
      const int32_t n_splits = s_meta[2];
      if (n_splits > 1 && active && tid4 == 0) {
        const int32_t sp = s_meta[1];
        const int32_t h0 = h_kv * kGqaRatio + groupID;
        const int32_t h1 = h0 + 8;
        const int32_t pbase = __ldg(d_tok_part_base + tok);
        const int64_t tok_base = static_cast<int64_t>(pbase) * kHq;
        const int64_t idx0 = tok_base + static_cast<int64_t>(h0) * n_splits + sp;
        const int64_t idx1 = tok_base + static_cast<int64_t>(h1) * n_splits + sp;
        part_m[idx0] = -1.0e30f;
        part_l[idx0] = 0.0f;
        part_m[idx1] = -1.0e30f;
        part_l[idx1] = 0.0f;
      }
      if (tile_id + static_cast<int32_t>(gridDim.x) < n_tiles) {
        __syncthreads();
      }
      continue;
    }

    if (active) {
      const __nv_bfloat16* q_tok = q + (static_cast<int64_t>(tok) * kHq + h_kv * kGqaRatio) * kHd;
#pragma unroll
      for (int32_t iter = 0; iter < 8; ++iter) {
        const int32_t idx8 = lane + iter * 32;
        const int32_t g = idx8 >> 4;
        const int32_t c = idx8 & 15;
        const uint4 qv = __ldg(reinterpret_cast<const uint4*>(q_tok + g * kHd + c * 8));
        if constexpr (IS_NVFP4) {
          const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
          __half2 qh[4];
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            qh[k] = glimmer_attn::bf16x2_to_f16x2_clamped(qb[k]);
          }
          *reinterpret_cast<uint4*>(&s_Q[warp][g][c * 8]) = *reinterpret_cast<const uint4*>(qh);
        } else {
          *reinterpret_cast<uint4*>(&s_Q[warp][g][c * 8]) = qv;
        }
      }
    }
    __syncthreads();

    const int32_t slot     = __ldg(d_seq_slot_id + seq_idx);
    const int32_t seq_pos0 = __ldg(d_seq_pos0 + seq_idx);
    const int32_t flags    = __ldg(d_seq_flags + seq_idx);
    const bool has_tree_mask = (flags & kSeqFlagHasTreeMask) != 0;
    const bool use_swa_stage =
        IS_SWA && (swa_stage != nullptr) && ((q_len > 1) || ((flags & kSeqFlagNoSwaCommit) != 0));

    if (lane == 0) {
      s_tree_mask[warp] =
          (active && has_tree_mask)
              ? __ldg(d_seq_tree_mask + seq_idx * kMaxTreeLen + local_idx)
              : ~0ULL;
    }
    __syncwarp();
    const int32_t q_rope_pos = active ? __ldg(d_tok_rope_pos + tok) : seq_pos0;
    const int32_t k_lo_w = IS_SWA ? max(0, q_rope_pos - (kSwaWindow - 1)) : 0;
    const int32_t k_hi_w = seq_pos0 + local_idx + 1;

    const uint8_t* slot_kv_bytes =
        reinterpret_cast<const uint8_t*>(kv_slot0) +
        static_cast<size_t>(slot) * kv_slot_stride_bytes;

    float m0 = -1.0e30f, l0 = 0.0f;
    float m1 = -1.0e30f, l1 = 0.0f;
    float o[16][4];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      o[j][0] = 0.0f; o[j][1] = 0.0f; o[j][2] = 0.0f; o[j][3] = 0.0f;
    }

    // 128 threads = 64 K-threads + 64 V-threads -> 128-bit uint4 coalesced NVFP4/BF16 loads!
    const int32_t is_v     = tid >> 6;  // 0=K (0..63), 1=V (64..127)
    const int32_t loc_t    = tid & 63;
    const int32_t r_load   = loc_t >> 2; // 0..15
    const int32_t blk_pair = loc_t & 3;  // 0..3 (32 elems = 2 NVFP4 blocks!)
    uint4* const  dst4     = reinterpret_cast<uint4*>(
        (is_v ? s_V[r_load] : s_K[r_load]) + blk_pair * 32);

    for (int32_t k0 = c_beg; k0 < c_end; k0 += 16) {
      const int32_t kp = k0 + r_load;
      if (kp < c_end) {
        if constexpr (IS_NVFP4) {
          const auto& ht =
              reinterpret_cast<const NVFP4Block16KV*>(slot_kv_bytes)[k0 >> 4].head[h_kv];
          const uint4 q128 = __ldg(
              reinterpret_cast<const uint4*>(is_v ? ht.v_q[r_load] : ht.k_q[r_load]) + blk_pair);
          const uint16_t sc16 = __ldg(
              reinterpret_cast<const uint16_t*>(is_v ? ht.v_sc[r_load] : ht.k_sc[r_load]) + blk_pair);
          const __half2 sc_pair = glimmer_attn::ue4m3x2_to_half2(sc16);
          __half2 d_lo[8], d_hi[8];
          glimmer_attn::dequant_block16_nvfp4_to_half2(make_uint2(q128.x, q128.y), __low2half2(sc_pair), d_lo);
          glimmer_attn::dequant_block16_nvfp4_to_half2(make_uint2(q128.z, q128.w), __high2half2(sc_pair), d_hi);
          dst4[0] = *reinterpret_cast<const uint4*>(&d_lo[0]);
          dst4[1] = *reinterpret_cast<const uint4*>(&d_lo[4]);
          dst4[2] = *reinterpret_cast<const uint4*>(&d_hi[0]);
          dst4[3] = *reinterpret_cast<const uint4*>(&d_hi[4]);
        } else if (IS_SWA && use_swa_stage && kp >= seq_pos0) {
          const BF16TokenKV* st = swa_stage + (q_offset + (kp - seq_pos0));
          const uint4* src4 = reinterpret_cast<const uint4*>(
              (is_v ? st->v[h_kv] : st->k[h_kv]) + blk_pair * 32);
          dst4[0] = __ldg(src4 + 0);
          dst4[1] = __ldg(src4 + 1);
          dst4[2] = __ldg(src4 + 2);
          dst4[3] = __ldg(src4 + 3);
        } else {
          const int32_t b_idx = IS_SWA ? ((kp >> 4) & kSwaBlockMask) : (kp >> 4);
          const int32_t tr    = kp & 15;
          const auto& ht =
              reinterpret_cast<const BF16Block16KV*>(slot_kv_bytes)[b_idx].head[h_kv];
          const uint4* src4 = reinterpret_cast<const uint4*>(
              (is_v ? ht.v[tr] : ht.k[tr]) + blk_pair * 32);
          dst4[0] = __ldg(src4 + 0);
          dst4[1] = __ldg(src4 + 1);
          dst4[2] = __ldg(src4 + 2);
          dst4[3] = __ldg(src4 + 3);
        }
      } else {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        dst4[0] = z; dst4[1] = z; dst4[2] = z; dst4[3] = z;
      }
      __syncthreads();

      const int32_t tile_hi = min(k0 + 16, c_end);
      const bool warp_has_valid = active && (max(k0, k_lo_w) < min(tile_hi, k_hi_w));

      if (warp_has_valid) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;

#pragma unroll
        for (int32_t k_off = 0; k_off < kHd; k_off += 16) {
          const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_Q[warp][groupID    ][k_off + tid4 * 2]);
          const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_Q[warp][groupID + 8][k_off + tid4 * 2]);
          const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_Q[warp][groupID    ][k_off + 8 + tid4 * 2]);
          const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_Q[warp][groupID + 8][k_off + 8 + tid4 * 2]);

          const uint32_t b0_lo = *reinterpret_cast<const uint32_t*>(&s_K[groupID    ][k_off + tid4 * 2]);
          const uint32_t b1_lo = *reinterpret_cast<const uint32_t*>(&s_K[groupID    ][k_off + 8 + tid4 * 2]);
          glimmer_attn::mma_m16n8k16<IS_NVFP4>(s0, s1, s2, s3, a0, a1, a2, a3, b0_lo, b1_lo);

          const uint32_t b0_hi = *reinterpret_cast<const uint32_t*>(&s_K[groupID + 8][k_off + tid4 * 2]);
          const uint32_t b1_hi = *reinterpret_cast<const uint32_t*>(&s_K[groupID + 8][k_off + 8 + tid4 * 2]);
          glimmer_attn::mma_m16n8k16<IS_NVFP4>(s4, s5, s6, s7, a0, a1, a2, a3, b0_hi, b1_hi);
        }

        const int32_t k_lim = min(tile_hi, k_hi_w);
        const int32_t kp0 = k0 + tid4 * 2;
        const int32_t kp1 = kp0 + 1;
        const int32_t kp4 = kp0 + 8;
        const int32_t kp5 = kp0 + 9;
        const uint64_t tree_mask_w =
            (has_tree_mask && tile_hi > seq_pos0) ? s_tree_mask[warp] : ~0ULL;

        const bool v0 = kv_pos_valid(kp0, seq_pos0, k_lo_w, k_lim, has_tree_mask, tree_mask_w);
        const bool v1 = kv_pos_valid(kp1, seq_pos0, k_lo_w, k_lim, has_tree_mask, tree_mask_w);
        const bool v4 = kv_pos_valid(kp4, seq_pos0, k_lo_w, k_lim, has_tree_mask, tree_mask_w);
        const bool v5 = kv_pos_valid(kp5, seq_pos0, k_lo_w, k_lim, has_tree_mask, tree_mask_w);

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
        const float al0 = (l0 > 0.0f) ? exp2f(m0 - m0_new) : 0.0f;
        const float al1 = (l1 > 0.0f) ? exp2f(m1 - m1_new) : 0.0f;

        const float p0 = v0 ? exp2f(s0 - m0_new) : 0.0f;
        const float p1 = v1 ? exp2f(s1 - m0_new) : 0.0f;
        const float p4 = v4 ? exp2f(s4 - m0_new) : 0.0f;
        const float p5 = v5 ? exp2f(s5 - m0_new) : 0.0f;

        const float p2 = v0 ? exp2f(s2 - m1_new) : 0.0f;
        const float p3 = v1 ? exp2f(s3 - m1_new) : 0.0f;
        const float p6 = v4 ? exp2f(s6 - m1_new) : 0.0f;
        const float p7 = v5 ? exp2f(s7 - m1_new) : 0.0f;

        float lt0 = (p0 + p1) + (p4 + p5);
        lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 1);
        lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 2);

        float lt1 = (p2 + p3) + (p6 + p7);
        lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 1);
        lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 2);

        l0 = l0 * al0 + lt0;
        l1 = l1 * al1 + lt1;
        m0 = m0_new;
        m1 = m1_new;

#pragma unroll
        for (int j = 0; j < 16; ++j) {
          o[j][0] *= al0; o[j][1] *= al0;
          o[j][2] *= al1; o[j][3] *= al1;
        }

        const uint32_t pa0 = glimmer_attn::pack_16x2_u32<IS_NVFP4>(p0, p1);
        const uint32_t pa1 = glimmer_attn::pack_16x2_u32<IS_NVFP4>(p2, p3);
        const uint32_t pa2 = glimmer_attn::pack_16x2_u32<IS_NVFP4>(p4, p5);
        const uint32_t pa3 = glimmer_attn::pack_16x2_u32<IS_NVFP4>(p6, p7);

#pragma unroll
        for (int32_t j = 0; j < 16; ++j) {
          uint32_t bv0, bv1;
          glimmer_attn::ldmatrix_x2_trans(bv0, bv1, &s_V[lane & 15][j * 8]);
          glimmer_attn::mma_m16n8k16<IS_NVFP4>(
              o[j][0], o[j][1], o[j][2], o[j][3], pa0, pa1, pa2, pa3, bv0, bv1);
        }
      }
      __syncthreads();
    }

    if (active) {
      const int32_t h0       = h_kv * kGqaRatio + groupID;
      const int32_t h1       = h0 + 8;
      const int32_t n_splits = s_meta[2];
      if (n_splits > 1) {
        const int32_t sp       = s_meta[1];
        const int32_t pbase    = __ldg(d_tok_part_base + tok);
        const int64_t tok_base = static_cast<int64_t>(pbase) * kHq;
        const int64_t idx0     = tok_base + static_cast<int64_t>(h0) * n_splits + sp;
        const int64_t idx1     = tok_base + static_cast<int64_t>(h1) * n_splits + sp;
        if (tid4 == 0) {
          part_m[idx0] = m0;
          part_l[idx0] = l0;
          part_m[idx1] = m1;
          part_l[idx1] = l1;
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
        const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        const __nv_bfloat16* g_row0 = gate + static_cast<int64_t>(tok) * gate_stride + h0 * kHd;
        const __nv_bfloat16* g_row1 = gate + static_cast<int64_t>(tok) * gate_stride + h1 * kHd;
        __nv_bfloat16* out_row0 = attn_out + (static_cast<int64_t>(tok) * kHq + h0) * kHd;
        __nv_bfloat16* out_row1 = attn_out + (static_cast<int64_t>(tok) * kHq + h1) * kHd;
        __half* f16_row0 = pre_f16_out ? (pre_f16_out + (static_cast<int64_t>(tok) * kHq + h0) * kHd) : nullptr;
        __half* f16_row1 = pre_f16_out ? (pre_f16_out + (static_cast<int64_t>(tok) * kHq + h1) * kHd) : nullptr;

#pragma unroll
        for (int32_t j = 0; j < 16; ++j) {
          const int32_t d = j * 8 + tid4 * 2;
          const float2 g0 = __bfloat1622float2(
              *reinterpret_cast<const __nv_bfloat162*>(g_row0 + d));
          const float2 g1 = __bfloat1622float2(
              *reinterpret_cast<const __nv_bfloat162*>(g_row1 + d));
          const float y0x = (o[j][0] * inv_l0) * glimmer_attn::fast_sigmoid(g0.x);
          const float y0y = (o[j][1] * inv_l0) * glimmer_attn::fast_sigmoid(g0.y);
          const float y1x = (o[j][2] * inv_l1) * glimmer_attn::fast_sigmoid(g1.x);
          const float y1y = (o[j][3] * inv_l1) * glimmer_attn::fast_sigmoid(g1.y);
          const __nv_bfloat162 b0 = __floats2bfloat162_rn(y0x, y0y);
          const __nv_bfloat162 b1 = __floats2bfloat162_rn(y1x, y1y);
          *reinterpret_cast<__nv_bfloat162*>(out_row0 + d) = b0;
          *reinterpret_cast<__nv_bfloat162*>(out_row1 + d) = b1;
          if (pre_f16_out != nullptr) {
            *reinterpret_cast<__half2*>(f16_row0 + d) = glimmer_attn::bf16x2_to_f16x2_clamped(b0);
            *reinterpret_cast<__half2*>(f16_row1 + d) = glimmer_attn::bf16x2_to_f16x2_clamped(b1);
          }
        }
      }
    }

    if (tile_id + static_cast<int32_t>(gridDim.x) < n_tiles) {
      __syncthreads();
    }
  }

  glimmer_attn::pdl_launch_dependents();
}

// Stage-2 Reduction + Fused Sigmoid Gate (ONLY touches split-K tokens!)
// Legacy 1-head/CTA symbol preserved with contiguous [h][sp] layout.
__global__ __launch_bounds__(128, 8)
void k_mixed_attn_reduce_gate(
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ part_o,
    const __nv_bfloat16* __restrict__ gate,
    int32_t gate_stride,
    __nv_bfloat16* __restrict__ attn_out,
    const int32_t* __restrict__ d_num_split_tokens,
    const int32_t* __restrict__ d_split_tok_map,
    const int32_t* __restrict__ d_split_tok_nsplits,
    const int32_t* __restrict__ d_split_tok_part_base,
    __half* __restrict__ pre_f16_out = nullptr) {
  const int32_t h = static_cast<int32_t>(blockIdx.y);
  const int32_t d = static_cast<int32_t>(threadIdx.x);  // 0..127

  glimmer_attn::pdl_wait_prior();
  if (h >= kHq) {
    glimmer_attn::pdl_launch_dependents();
    return;
  }

  const int32_t n_spt = __ldg(d_num_split_tokens);
  for (int32_t r = static_cast<int32_t>(blockIdx.x);
       r < n_spt;
       r += static_cast<int32_t>(gridDim.x)) {
    const int32_t tok   = __ldg(d_split_tok_map + r);
    const int32_t n_sp  = __ldg(d_split_tok_nsplits + r);
    const int32_t pbase = __ldg(d_split_tok_part_base + r);
    const int64_t base  = static_cast<int64_t>(pbase) * kHq + static_cast<int64_t>(h) * n_sp;

    float ma = -1.0e30f;
    for (int32_t s = 0; s < n_sp; ++s) {
      if (__ldg(part_l + base + s) > 0.0f) {
        ma = fmaxf(ma, __ldg(part_m + base + s));
      }
    }

    float la = 0.0f;
    float oa = 0.0f;
    for (int32_t s = 0; s < n_sp; ++s) {
      const float ls = __ldg(part_l + base + s);
      if (ls > 0.0f) {
        const float w = exp2f(__ldg(part_m + base + s) - ma);
        la += ls * w;
        oa = fmaf(__ldg(part_o + (base + s) * kHd + d), w, oa);
      }
    }

    const float val = (la > 0.0f) ? (oa / la) : 0.0f;
    const float g = glimmer_attn::fast_sigmoid(
        glimmer_attn::bf16_to_f32(__ldg(gate + static_cast<int64_t>(tok) * gate_stride + h * kHd + d)));
    const int64_t out_idx = (static_cast<int64_t>(tok) * kHq + h) * kHd + d;
    const __nv_bfloat16 bf = glimmer_attn::f32_to_bf16(val * g);
    attn_out[out_idx] = bf;
    if (pre_f16_out != nullptr) {
      pre_f16_out[out_idx] = glimmer_attn::bf16_to_f16_clamped(bf);
    }
  }

  glimmer_attn::pdl_launch_dependents();
}

// Wave 10.6 Vectorized float4 8-Heads/CTA Stage-2 Reducer:
//   - grid = dim3(grid_spt, 4), block = dim3(256) -> 8x FEWER CTAs (256 vs 2,048 on tree_desc,
//     2,048 vs 16,384 on batch_desc)! Exits in 3 cycles (< 0.4 us/layer) when n_spt == 0!
//   - 128-bit float4 coalesced loads at 512B contiguous stride + 64-bit uint2 gate/output I/O!
//   - 0-ULP bit-identical FP32 accumulation to k_mixed_attn_reduce_gate!
__global__ __launch_bounds__(256, 4)
void k_mixed_attn_reduce_gate_vec4(
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ part_o,
    const __nv_bfloat16* __restrict__ gate,
    int32_t gate_stride,
    __nv_bfloat16* __restrict__ attn_out,
    const int32_t* __restrict__ d_num_split_tokens,
    const int32_t* __restrict__ d_split_tok_map,
    const int32_t* __restrict__ d_split_tok_nsplits,
    const int32_t* __restrict__ d_split_tok_part_base,
    __half* __restrict__ pre_f16_out = nullptr) {
  const int32_t tid  = static_cast<int32_t>(threadIdx.x);  // 0..255 (8 warps)
  const int32_t warp = tid >> 5;                           // 0..7
  const int32_t lane = tid & 31;                           // 0..31 (4 elems/lane = 128)
  const int32_t h    = static_cast<int32_t>(blockIdx.y) * 8 + warp;

  glimmer_attn::pdl_wait_prior();

  const int32_t n_spt = __ldg(d_num_split_tokens);
  if (static_cast<int32_t>(blockIdx.x) >= n_spt || h >= kHq) {
    glimmer_attn::pdl_launch_dependents();
    return;
  }

  for (int32_t r = static_cast<int32_t>(blockIdx.x);
       r < n_spt;
       r += static_cast<int32_t>(gridDim.x)) {
    const int32_t tok   = __ldg(d_split_tok_map + r);
    const int32_t n_sp  = __ldg(d_split_tok_nsplits + r);
    const int32_t pbase = __ldg(d_split_tok_part_base + r);
    const int64_t base  = static_cast<int64_t>(pbase) * kHq + static_cast<int64_t>(h) * n_sp;

    float ma = -1.0e30f;
    for (int32_t s = 0; s < n_sp; ++s) {
      if (__ldg(part_l + base + s) > 0.0f) {
        ma = fmaxf(ma, __ldg(part_m + base + s));
      }
    }

    float la = 0.0f;
    float oa0 = 0.0f, oa1 = 0.0f, oa2 = 0.0f, oa3 = 0.0f;
    for (int32_t s = 0; s < n_sp; ++s) {
      const float ls = __ldg(part_l + base + s);
      if (ls > 0.0f) {
        const float w = exp2f(__ldg(part_m + base + s) - ma);
        la += ls * w;
        const float4 ov = __ldg(reinterpret_cast<const float4*>(part_o + (base + s) * kHd) + lane);
        oa0 = fmaf(ov.x, w, oa0);
        oa1 = fmaf(ov.y, w, oa1);
        oa2 = fmaf(ov.z, w, oa2);
        oa3 = fmaf(ov.w, w, oa3);
      }
    }

    const uint2 gv_raw = __ldg(
        reinterpret_cast<const uint2*>(gate + static_cast<int64_t>(tok) * gate_stride + h * kHd) + lane);
    const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv_raw);
    const float2 g01 = __bfloat1622float2(gb[0]);
    const float2 g23 = __bfloat1622float2(gb[1]);

    const float v0 = (la > 0.0f) ? (oa0 / la) : 0.0f;
    const float v1 = (la > 0.0f) ? (oa1 / la) : 0.0f;
    const float v2 = (la > 0.0f) ? (oa2 / la) : 0.0f;
    const float v3 = (la > 0.0f) ? (oa3 / la) : 0.0f;

    uint2 out_bf_u2;
    __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&out_bf_u2);
    ob[0] = __floats2bfloat162_rn(v0 * glimmer_attn::fast_sigmoid(g01.x), v1 * glimmer_attn::fast_sigmoid(g01.y));
    ob[1] = __floats2bfloat162_rn(v2 * glimmer_attn::fast_sigmoid(g23.x), v3 * glimmer_attn::fast_sigmoid(g23.y));

    const int64_t out_row = (static_cast<int64_t>(tok) * kHq + h) * kHd;
    reinterpret_cast<uint2*>(attn_out + out_row)[lane] = out_bf_u2;
    if (pre_f16_out != nullptr) {
      uint2 out_f16_u2;
      __half2* oh = reinterpret_cast<__half2*>(&out_f16_u2);
      oh[0] = glimmer_attn::bf16x2_to_f16x2_clamped(ob[0]);
      oh[1] = glimmer_attn::bf16x2_to_f16x2_clamped(ob[1]);
      reinterpret_cast<uint2*>(pre_f16_out + out_row)[lane] = out_f16_u2;
    }
  }

  glimmer_attn::pdl_launch_dependents();
}

// Wraparound-safe SWA staged KV commit (runs AFTER Stage-1 attention finishes!)
__global__ __launch_bounds__(64, 8)
void k_mixed_commit_swa_staged(
    const BF16TokenKV* __restrict__ swa_stage,
    BF16Block16KV* __restrict__ swa_slot0,
    size_t swa_slot_stride_bytes,
    const int32_t* __restrict__ d_num_swa_commit,
    const int32_t* __restrict__ d_swa_commit_tok,
    const int32_t* __restrict__ d_tok_slot,
    const int32_t* __restrict__ d_tok_pos) {
  const int32_t tid  = static_cast<int32_t>(threadIdx.x);  // 0..63 (64 uint4s = 1024 B/token)
  const int32_t is_v = tid >> 5;
  const int32_t h_kv = (tid >> 4) & 1;
  const int32_t c    = tid & 15;

  glimmer_attn::pdl_wait_prior();

  const int32_t n_com = __ldg(d_num_swa_commit);
  for (int32_t idx = static_cast<int32_t>(blockIdx.x);
       idx < n_com;
       idx += static_cast<int32_t>(gridDim.x)) {
    const int32_t tok  = __ldg(d_swa_commit_tok + idx);
    const int32_t slot = __ldg(d_tok_slot + tok);
    const int32_t pos  = __ldg(d_tok_pos + tok);
    const int32_t blk  = (pos >> 4) & kSwaBlockMask;
    const int32_t tr   = pos & 15;

    BF16Block16KV* swa_ring = reinterpret_cast<BF16Block16KV*>(
        reinterpret_cast<uint8_t*>(swa_slot0) +
        static_cast<size_t>(slot) * swa_slot_stride_bytes);
    const uint4* src = reinterpret_cast<const uint4*>(
        is_v ? swa_stage[tok].v[h_kv] : swa_stage[tok].k[h_kv]);
    uint4* dst = reinterpret_cast<uint4*>(
        is_v ? swa_ring[blk].head[h_kv].v[tr] : swa_ring[blk].head[h_kv].k[tr]);
    dst[c] = __ldg(src + c);
  }

  glimmer_attn::pdl_launch_dependents();
}

static inline void launch_mixed_commit_swa_staged_kv(
    const BF16TokenKV* swa_stage,
    GlimmerHybridKVCache& kv,
    int32_t layer_id,
    const GlimmerRaggedBatchDesc& desc,
    bool graph_safe = false,
    cudaStream_t stream = nullptr) {
  if (!desc.ready || swa_stage == nullptr || glimmer_attn::is_global_layer(layer_id)) return;
  const int32_t grid_x = graph_safe
                             ? std::min<int32_t>(desc.max_tokens, 512)
                             : desc.host_swa_commit_total;
  if (grid_x <= 0) return;
  glimmer_attn::launch_kernel_pdl(
      k_mixed_commit_swa_staged, dim3(static_cast<unsigned>(grid_x)), dim3(64), 0, stream,
      swa_stage, kv.swa_layer_ptr(0, layer_id), kv.swa_slot_stride_bytes(),
      desc.d_num_swa_commit, desc.d_swa_commit_tok, desc.d_tok_slot, desc.d_tok_pos);
}

static inline void launch_mixed_attention_gated(
    const __nv_bfloat16* q,
    const __nv_bfloat16* gate,
    int32_t gate_stride,
    __nv_bfloat16* attn_out,
    GlimmerHybridKVCache& kv,
    GlimmerMixedAttnWorkspace& ws,
    int32_t layer_id,
    const GlimmerRaggedBatchDesc& desc,
    bool commit_swa_after = true,
    float attn_scale = kAttnScale,
    bool graph_safe = false,
    cudaStream_t stream = nullptr,
    const BF16TokenKV* swa_stage_override = nullptr,
    __half* pre_f16_out = nullptr,
    int32_t M_cap_hint = 0) {
  if (!desc.ready) return;

  const bool is_glob  = glimmer_attn::is_global_layer(layer_id);
  const bool is_nvfp4 = is_glob && (kv.cfg.global_mode == GlobalKVMode::NVFP4_UNIT);
  const MixedAttnSchedule& sc = is_glob ? desc.global_sched : desc.swa_sched;
  const BF16TokenKV* eff_swa_stage =
      (swa_stage_override != nullptr) ? swa_stage_override : ws.d_swa_stage;

  // Use Dual-4-Warp (26.1 KiB SMEM, 128-bit uint4 NVFP4 loads, 2x SMs!) for small-batch
  // Tree-16 / Tree-32 / OmniTrie-64 (M <= 64); keep 8-Warp (2x KV reuse) for prefill/large batches!
  const bool use_dual_w4 =
      (M_cap_hint > 0) ? (M_cap_hint <= kMaxTreeLen)
                       : (graph_safe ? (desc.max_tokens <= kMaxTreeLen)
                                     : (desc.host_M_total <= kMaxTreeLen));

  const int32_t dyn_tile_cap = std::max<int32_t>(192, glimmer_hw::glimmer_device_profile().effective_sms() * 2);
  int32_t grid_tiles = graph_safe
                           ? std::min<int32_t>(desc.max_tiles, dyn_tile_cap)
                           : (is_glob ? desc.host_global_tiles : desc.host_swa_tiles);
  if (graph_safe && use_dual_w4) {
    int32_t w4_cap = 64;  // M=64 * 8 splits / 8 = 64 tiles -> dim3(64, 2, 2) = 256 CTAs (persistent loop handles >64 safely!)
    if (M_cap_hint > 0) {
      const int32_t qb_cap = (M_cap_hint + kQBlockWarps - 1) >> 3;
      const int32_t ns_cap = (M_cap_hint >= kMaxTreeLen)
                                 ? std::min<int32_t>(desc.max_splits_per_seq, 8)
                                 : desc.max_splits_per_seq;
      w4_cap = std::max<int32_t>(1, qb_cap * ns_cap);
    }
    grid_tiles = std::min<int32_t>(grid_tiles, w4_cap);
  }
  if (grid_tiles <= 0) return;

  const void* kv_slot0 =
      !is_glob
          ? static_cast<const void*>(kv.swa_layer_ptr(0, layer_id))
          : (is_nvfp4
                 ? static_cast<const void*>(kv.global_nvfp4_ptr(0, layer_id))
                 : static_cast<const void*>(kv.global_bf16_ptr(0, layer_id)));
  const size_t slot_stride = is_glob ? kv.global_slot_stride_bytes() : kv.swa_slot_stride_bytes();

  if (use_dual_w4) {
    const dim3 grid1(static_cast<unsigned>(grid_tiles), kHkv, 2u);
    const dim3 block1(128u);
    if (!is_glob) {
      glimmer_attn::launch_kernel_pdl(
          k_mixed_attn_tc_gqa16_w4<true, false>, grid1, block1, 0, stream,
          q, gate, gate_stride, attn_out, kv_slot0, slot_stride, eff_swa_stage,
          sc.d_tiles, sc.d_num_tiles, sc.d_tok_part_base,
          desc.d_seq_slot_id, desc.d_seq_pos0, desc.d_seq_q_offset,
          desc.d_seq_q_len, desc.d_seq_flags, desc.d_seq_tree_mask, desc.d_tok_rope_pos,
          ws.d_part_m, ws.d_part_l, ws.d_part_o, attn_scale, pre_f16_out);
    } else if (is_nvfp4) {
      glimmer_attn::launch_kernel_pdl(
          k_mixed_attn_tc_gqa16_w4<false, true>, grid1, block1, 0, stream,
          q, gate, gate_stride, attn_out, kv_slot0, slot_stride, static_cast<const BF16TokenKV*>(nullptr),
          sc.d_tiles, sc.d_num_tiles, sc.d_tok_part_base,
          desc.d_seq_slot_id, desc.d_seq_pos0, desc.d_seq_q_offset,
          desc.d_seq_q_len, desc.d_seq_flags, desc.d_seq_tree_mask, desc.d_tok_rope_pos,
          ws.d_part_m, ws.d_part_l, ws.d_part_o, attn_scale, pre_f16_out);
    } else {
      glimmer_attn::launch_kernel_pdl(
          k_mixed_attn_tc_gqa16_w4<false, false>, grid1, block1, 0, stream,
          q, gate, gate_stride, attn_out, kv_slot0, slot_stride, static_cast<const BF16TokenKV*>(nullptr),
          sc.d_tiles, sc.d_num_tiles, sc.d_tok_part_base,
          desc.d_seq_slot_id, desc.d_seq_pos0, desc.d_seq_q_offset,
          desc.d_seq_q_len, desc.d_seq_flags, desc.d_seq_tree_mask, desc.d_tok_rope_pos,
          ws.d_part_m, ws.d_part_l, ws.d_part_o, attn_scale, pre_f16_out);
    }
  } else {
    const dim3 grid1(static_cast<unsigned>(grid_tiles), kHkv);
    const dim3 block1(256u);
    if (!is_glob) {
      glimmer_attn::launch_kernel_pdl(
          k_mixed_attn_tc_gqa16<true, false>, grid1, block1, 0, stream,
          q, gate, gate_stride, attn_out, kv_slot0, slot_stride, eff_swa_stage,
          sc.d_tiles, sc.d_num_tiles, sc.d_tok_part_base,
          desc.d_seq_slot_id, desc.d_seq_pos0, desc.d_seq_q_offset,
          desc.d_seq_q_len, desc.d_seq_flags, desc.d_seq_tree_mask, desc.d_tok_rope_pos,
          ws.d_part_m, ws.d_part_l, ws.d_part_o, attn_scale, pre_f16_out);
    } else if (is_nvfp4) {
      glimmer_attn::launch_kernel_pdl(
          k_mixed_attn_tc_gqa16<false, true>, grid1, block1, 0, stream,
          q, gate, gate_stride, attn_out, kv_slot0, slot_stride, static_cast<const BF16TokenKV*>(nullptr),
          sc.d_tiles, sc.d_num_tiles, sc.d_tok_part_base,
          desc.d_seq_slot_id, desc.d_seq_pos0, desc.d_seq_q_offset,
          desc.d_seq_q_len, desc.d_seq_flags, desc.d_seq_tree_mask, desc.d_tok_rope_pos,
          ws.d_part_m, ws.d_part_l, ws.d_part_o, attn_scale, pre_f16_out);
    } else {
      glimmer_attn::launch_kernel_pdl(
          k_mixed_attn_tc_gqa16<false, false>, grid1, block1, 0, stream,
          q, gate, gate_stride, attn_out, kv_slot0, slot_stride, static_cast<const BF16TokenKV*>(nullptr),
          sc.d_tiles, sc.d_num_tiles, sc.d_tok_part_base,
          desc.d_seq_slot_id, desc.d_seq_pos0, desc.d_seq_q_offset,
          desc.d_seq_q_len, desc.d_seq_flags, desc.d_seq_tree_mask, desc.d_tok_rope_pos,
          ws.d_part_m, ws.d_part_l, ws.d_part_o, attn_scale, pre_f16_out);
    }
  }

  // Stage-2 Reduction (8 heads/CTA vectorized float4 -> 8x fewer CTAs; 3-cycle exit when n_spt==0!)
  const int32_t grid_spt = graph_safe
                               ? ((M_cap_hint > 0)
                                      ? std::min<int32_t>(desc.max_split_tokens, M_cap_hint)
                                      : desc.max_split_tokens)
                               : (is_glob ? desc.host_global_split_toks : desc.host_swa_split_toks);
  if (grid_spt > 0) {
    glimmer_attn::launch_kernel_pdl(
        k_mixed_attn_reduce_gate_vec4,
        dim3(static_cast<unsigned>(grid_spt), static_cast<unsigned>(kHq / 8)),
        dim3(256u), 0, stream,
        ws.d_part_m, ws.d_part_l, ws.d_part_o, gate, gate_stride, attn_out,
        sc.d_num_split_tokens, sc.d_split_tok_map, sc.d_split_tok_nsplits, sc.d_split_tok_part_base,
        pre_f16_out);
  }

  // Wraparound-safe SWA commit (safe: Stage-1 has completely finished!)
  if (commit_swa_after && !is_glob && eff_swa_stage != nullptr) {
    launch_mixed_commit_swa_staged_kv(eff_swa_stage, kv, layer_id, desc, graph_safe, stream);
  }
}

// =============================================================================
// 4. Ragged DFlash-2 Tap Gather (Entering Layers [1, 13, 25, 37, 49])
// =============================================================================
// Output layout: [total_tap_tokens, 5 * H] where sequence s occupies contiguous
// rows [tap_offset[s], tap_offset[s] + tap_count[s]) and tap_slot in [0..4]
// occupies columns [tap_slot * H, (tap_slot + 1) * H).
// Feeds directly into glimmer_dflash2::enqueue_inject_context_kv(..., float*)!

template <typename OutT>
__global__ __launch_bounds__(256, 4)
void k_mixed_capture_taps(
    const __nv_bfloat16* __restrict__ h_in,
    OutT* __restrict__ d_taps_5xH,
    const int32_t* __restrict__ d_num_tap_tokens,
    const int32_t* __restrict__ d_tap_src_tok,
    int32_t tap_slot,
    int32_t H) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);  // 0..255

  glimmer_attn::pdl_wait_prior();

  const int32_t n_taps = __ldg(d_num_tap_tokens);
  const int32_t n_vec8 = H >> 3;  // 6656 / 8 = 832

  for (int32_t r = static_cast<int32_t>(blockIdx.x);
       r < n_taps;
       r += static_cast<int32_t>(gridDim.x)) {
    const int32_t src_tok = __ldg(d_tap_src_tok + r);
    const __nv_bfloat16* src_row = h_in + static_cast<int64_t>(src_tok) * H;
    OutT* dst_row =
        d_taps_5xH + (static_cast<int64_t>(r) * kNumDflashTaps + tap_slot) * H;

    const uint4* src4 = reinterpret_cast<const uint4*>(src_row);
    if constexpr (sizeof(OutT) == sizeof(__nv_bfloat16)) {
      uint4* dst4 = reinterpret_cast<uint4*>(dst_row);
      for (int32_t i = tid; i < n_vec8; i += 256) {
        dst4[i] = __ldg(src4 + i);
      }
      for (int32_t i = (n_vec8 << 3) + tid; i < H; i += 256) {
        dst_row[i] = __ldg(src_row + i);
      }
    } else {
      float4* dst_f4 = reinterpret_cast<float4*>(dst_row);
      for (int32_t i = tid; i < n_vec8; i += 256) {
        const uint4 v = __ldg(src4 + i);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
        const float2 f0 = __bfloat1622float2(b2[0]);
        const float2 f1 = __bfloat1622float2(b2[1]);
        const float2 f2 = __bfloat1622float2(b2[2]);
        const float2 f3 = __bfloat1622float2(b2[3]);
        dst_f4[i * 2 + 0] = make_float4(f0.x, f0.y, f1.x, f1.y);
        dst_f4[i * 2 + 1] = make_float4(f2.x, f2.y, f3.x, f3.y);
      }
      for (int32_t i = (n_vec8 << 3) + tid; i < H; i += 256) {
        dst_row[i] = glimmer_attn::bf16_to_f32(__ldg(src_row + i));
      }
    }
  }

  glimmer_attn::pdl_launch_dependents();
}

static inline void launch_mixed_capture_taps(
    const __nv_bfloat16* h_in,
    __nv_bfloat16* d_taps_5xH,
    int32_t layer_id,
    const GlimmerRaggedBatchDesc& desc,
    int32_t H = kHidden,
    bool graph_safe = false,
    cudaStream_t stream = nullptr) {
  const int32_t ts = dflash_tap_slot(layer_id);
  if (ts < 0 || !desc.ready || d_taps_5xH == nullptr) return;
  const int32_t grid_x = graph_safe
                             ? std::min<int32_t>(desc.max_tokens, 256)
                             : desc.host_tap_total;
  if (grid_x <= 0) return;
  glimmer_attn::launch_kernel_pdl(
      k_mixed_capture_taps<__nv_bfloat16>, dim3(static_cast<unsigned>(grid_x)), dim3(256), 0, stream,
      h_in, d_taps_5xH, desc.d_num_tap_tokens, desc.d_tap_src_tok, ts, H);
}

static inline void launch_mixed_capture_taps(
    const __nv_bfloat16* h_in,
    float* d_taps_5xH,
    int32_t layer_id,
    const GlimmerRaggedBatchDesc& desc,
    int32_t H = kHidden,
    bool graph_safe = false,
    cudaStream_t stream = nullptr) {
  const int32_t ts = dflash_tap_slot(layer_id);
  if (ts < 0 || !desc.ready || d_taps_5xH == nullptr) return;
  const int32_t grid_x = graph_safe
                             ? std::min<int32_t>(desc.max_tokens, 256)
                             : desc.host_tap_total;
  if (grid_x <= 0) return;
  glimmer_attn::launch_kernel_pdl(
      k_mixed_capture_taps<float>, dim3(static_cast<unsigned>(grid_x)), dim3(256), 0, stream,
      h_in, d_taps_5xH, desc.d_num_tap_tokens, desc.d_tap_src_tok, ts, H);
}
