// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/glimmer/strata_glimmer_attn_kv.cuh (inside namespace glimmer_attn).
// =============================================================================
// 6. Shared Device Helpers for Contiguous Head-Grouped KV Tile Loading
// =============================================================================

// Load 16-token KV tile into SMEM s_K[16][kStride] and s_V[16][kStride] using 1 single warp (32 lanes)!
//   IS_NVFP4 == true  -> stores __half directly (zero half->bf16 overhead, 100% bit-exact!)
//   IS_NVFP4 == false -> stores __nv_bfloat16 directly (zero conversion!)
// Zero cross-warp sync required!
template <bool IS_SWA, bool IS_NVFP4, int32_t kStride>
__device__ __forceinline__ void warp_load_kv_tile16(
    uint16_t (&s_K)[16][kStride],
    uint16_t (&s_V)[16][kStride],
    const uint8_t* __restrict__ slot_kv_bytes,
    int32_t h_kv,
    int32_t k0,
    int32_t c_end,
    int32_t lane) {
  if constexpr (IS_NVFP4) {
    // Global NoPE NVFP4: k0 is always 16-aligned -> single contiguous HeadTile (2304 B)!
    const NVFP4Block16KV::HeadTile& ht =
        reinterpret_cast<const NVFP4Block16KV*>(slot_kv_bytes)[k0 >> 4].head[h_kv];
    // 16 tokens x 4 block-pairs (32 elems each) = 64 block-pairs -> 2 iterations per 32-lane warp!
#pragma unroll
    for (int32_t iter = 0; iter < 2; ++iter) {
      const int32_t idx      = lane + iter * 32;  // 0..63
      const int32_t r        = idx >> 2;          // 0..15
      const int32_t blk_pair = idx & 3;           // 0..3
      uint4* dst_k = reinterpret_cast<uint4*>(&s_K[r][blk_pair * 32]);
      uint4* dst_v = reinterpret_cast<uint4*>(&s_V[r][blk_pair * 32]);
      if (k0 + r < c_end) {
        // K: 128-bit coalesced load + 16-bit dual FP8 scale load -> hardware cvt.rn.f16x2.e4m3x2 & e2m1x2!
        const uint4 kq = ld_kv_ef_u4(reinterpret_cast<const uint4*>(ht.k_q[r]) + blk_pair);
        const uint16_t ksc = ld_kv_ef_u16(reinterpret_cast<const uint16_t*>(ht.k_sc[r]) + blk_pair);
        const __half2 ksp = ue4m3x2_to_half2(ksc);
        __half2 klo[8], khi[8];
        dequant_block16_nvfp4_to_half2(make_uint2(kq.x, kq.y), __low2half2(ksp), klo);
        dequant_block16_nvfp4_to_half2(make_uint2(kq.z, kq.w), __high2half2(ksp), khi);
        dst_k[0] = *reinterpret_cast<const uint4*>(&klo[0]);
        dst_k[1] = *reinterpret_cast<const uint4*>(&klo[4]);
        dst_k[2] = *reinterpret_cast<const uint4*>(&khi[0]);
        dst_k[3] = *reinterpret_cast<const uint4*>(&khi[4]);

        // V: exact same 128-bit coalesced path!
        const uint4 vq = ld_kv_ef_u4(reinterpret_cast<const uint4*>(ht.v_q[r]) + blk_pair);
        const uint16_t vsc = ld_kv_ef_u16(reinterpret_cast<const uint16_t*>(ht.v_sc[r]) + blk_pair);
        const __half2 vsp = ue4m3x2_to_half2(vsc);
        __half2 vlo[8], vhi[8];
        dequant_block16_nvfp4_to_half2(make_uint2(vq.x, vq.y), __low2half2(vsp), vlo);
        dequant_block16_nvfp4_to_half2(make_uint2(vq.z, vq.w), __high2half2(vsp), vhi);
        dst_v[0] = *reinterpret_cast<const uint4*>(&vlo[0]);
        dst_v[1] = *reinterpret_cast<const uint4*>(&vlo[4]);
        dst_v[2] = *reinterpret_cast<const uint4*>(&vhi[0]);
        dst_v[3] = *reinterpret_cast<const uint4*>(&vhi[4]);
      } else {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        dst_k[0] = z; dst_k[1] = z; dst_k[2] = z; dst_k[3] = z;
        dst_v[0] = z; dst_v[1] = z; dst_v[2] = z; dst_v[3] = z;
      }
    }
  } else {
    // BF16 KV (SWA-2048 or Global BF16-debug): 16 tokens x 16 uint4s = 256 uint4s -> 8 iters/warp!
    const BF16Block16KV* blks = reinterpret_cast<const BF16Block16KV*>(slot_kv_bytes);
#pragma unroll
    for (int32_t iter = 0; iter < 8; ++iter) {
      const int32_t idx = lane + iter * 32;  // 0..255
      const int32_t r   = idx >> 4;          // 0..15
      const int32_t c   = idx & 15;          // 0..15 (x8 BF16s)
      const int32_t kp  = k0 + r;
      if (kp < c_end) {
        const int32_t b_idx = IS_SWA ? ((kp >> 4) & kSwaBlockMask) : (kp >> 4);
        const int32_t tr    = kp & 15;
        const auto& ht = blks[b_idx].head[h_kv];
        *reinterpret_cast<uint4*>(&s_K[r][c * 8]) = ld_kv_ef_u4(reinterpret_cast<const uint4*>(ht.k[tr]) + c);
        *reinterpret_cast<uint4*>(&s_V[r][c * 8]) = ld_kv_ef_u4(reinterpret_cast<const uint4*>(ht.v[tr]) + c);
      } else {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&s_K[r][c * 8]) = z;
        *reinterpret_cast<uint4*>(&s_V[r][c * 8]) = z;
      }
    }
  }
}

// =============================================================================
// 7. Ultra-Fast M=1 & Batched Decode: Zero-Barrier 4-Warp Tensor Core Split-K!
// =============================================================================
// 1 CTA = (split_id, h_kv, batch_b), 128 threads = 4 warps.
// All 4 warps share ONE 4.25 KiB s_Q[16][136] tile (all 16 GQA query heads!).
// Each warp independently owns its own s_K[warp][16][136] & s_V[warp][16][136]
// -> ZERO __syncthreads() in the entire K-loop, 4 decoupled memory+TC streams/CTA!
// Uses native f16 MMA for NVFP4 (zero conversion!) and native bf16 MMA for BF16!
// Final in-CTA 4-warp reduction reuses s_K/s_V SMEM (0 extra SMEM!).
//
// Wave 10.6 Device-Side Adaptive Effective Split-K (100% CUDA Graph safe!):
//   Reads *d_pos on device so short contexts skip wasted splits & part_o traffic:
//   - M=1:  win_len <= 64 (<=4 tiles) -> eff_ns=1 direct gated write (4 warps x 1 tile
//           matches 2-pass per-tile reduction 0-ULP bit-identically with pdl_attn.cuh!);
//           win_len <= 256 -> eff_ns = min(max_splits, tiles_total) (1 tile/split, 0-ULP!);
//           <=512 -> 16, <=1024 -> 24, <=4096 -> 48, >4096 -> max_splits.
//   - M>1:  win_len <= 256 -> eff_ns=1 direct gated write (0B part_o traffic!);
//           <=512 -> 2, <=1024 -> 4, <=4096 -> 8, >4096 -> max_splits.

__host__ __device__ __forceinline__ int32_t compute_adaptive_m1_eff_splits(
    int32_t win_len, int32_t max_splits) {
  if (max_splits <= 1) return 1;
  const int32_t tiles_total = (win_len + 15) >> 4;
  if (tiles_total <= 4) return 1;
  int32_t eff = max_splits;
  if (tiles_total <= 16)    eff = tiles_total;
  else if (win_len <= 512)  eff = 16;
  else if (win_len <= 1024) eff = 24;
  else if (win_len <= 4096) eff = 48;
  return (eff < max_splits) ? eff : max_splits;
}

__host__ __device__ __forceinline__ int32_t compute_adaptive_mb_eff_splits(
    int32_t win_len, int32_t max_splits) {
  // M in [2..16] (base_ctas <= 8, part_o <= 256 KiB/split):
  //   - <=16 (1 tile): eff_ns=1 direct gated write (0B part_o, 0-ULP exact!)
  //   - 17..128 (2..8 tiles): eff_ns = min(max_splits, next_pow2(win_tiles)) -> 1 tile/split
  //     (0-ULP bit-exact 2-pass reduction match with M=1 AR & pdl_attn.cuh + faster SM util!)
  //   - 129..256: 4 splits (32 CTAs, 1 MiB L2 part_o)
  //   - 257..1024: 8 splits (64 CTAs, 2 MiB L2 part_o)
  //   - >1024: up to max_splits (16 -> 128 CTAs, 4 MiB part_o)
  const int32_t win_tiles = (win_len + 15) >> 4;
  if (max_splits <= 1 || win_tiles <= 1) return 1;
  int32_t eff = max_splits;
  if (win_tiles <= 2)       eff = 2;
  else if (win_tiles <= 4)  eff = 4;
  else if (win_tiles <= 8)  eff = 8;
  else if (win_len <= 256)  eff = 4;
  else if (win_len <= 1024) eff = 8;
  return (eff < max_splits) ? eff : max_splits;
}

template <bool IS_SWA, bool IS_NVFP4>
__global__ __launch_bounds__(128, 2)
void k_glimmer_attn_decode_tc_splitk(
    const __nv_bfloat16* __restrict__ q,
    const void* __restrict__ kv_base,
    size_t kv_slot_stride_bytes,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_pos,
    int32_t pos_host,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int32_t B,
    int32_t n_splits,
    float attn_scale,
    const __nv_bfloat16* __restrict__ gate = nullptr,
    int32_t gate_stride = 0,
    __nv_bfloat16* __restrict__ attn_out = nullptr,
    __half* __restrict__ pre_f16_out = nullptr,
    const float* __restrict__ d_prov_layer_bias = nullptr,
    const uint8_t* __restrict__ d_kv_prov = nullptr,
    int32_t prov_n_tags = 0,
    int32_t prov_max_ctx = 0) {
  const int32_t sp   = blockIdx.x;
  const int32_t h_kv = blockIdx.y;
  const int32_t b    = blockIdx.z;
  if (b >= B) return;

  const int32_t tid     = threadIdx.x;  // 0..127
  const int32_t warp    = tid >> 5;     // 0..3
  const int32_t lane    = tid & 31;     // 0..31
  const int32_t groupID = lane >> 2;    // 0..7
  const int32_t tid4    = lane & 3;     // 0..3

  pdl_wait_prior();

  const int32_t q_pos = (d_slot_ids != nullptr)
                            ? d_pos[b]
                            : ((d_pos != nullptr) ? *d_pos : pos_host);
  const int32_t slot  = (d_slot_ids != nullptr) ? d_slot_ids[b] : 0;

  const int32_t win_lo  = IS_SWA ? max(0, q_pos - (kSwaWindow - 1)) : 0;
  const int32_t win_hi  = q_pos + 1;
  const int32_t win_len = win_hi - win_lo;

  const bool adaptive_direct = (d_slot_ids == nullptr && gate != nullptr && attn_out != nullptr);
  const int32_t eff_ns = adaptive_direct
                             ? compute_adaptive_m1_eff_splits(win_len, n_splits)
                             : n_splits;
  if (sp >= eff_ns) {
    pdl_launch_dependents();
    return;
  }

  // Divide into 16-token tiles across eff_ns splits
  const int32_t tiles_total = (win_len + 15) >> 4;
  const int32_t tiles_per_split = (tiles_total + eff_ns - 1) / eff_ns;
  const int32_t c_beg = win_lo + sp * tiles_per_split * 16;
  const int32_t c_end = min(win_hi, c_beg + tiles_per_split * 16);

  if (c_beg >= c_end) {
    if (!adaptive_direct && warp == 0 && tid4 == 0) {
      const int32_t h0 = h_kv * kGqaRatio + groupID;
      const int32_t h1 = h0 + 8;
      const int64_t idx0 = (static_cast<int64_t>(b) * kHq + h0) * n_splits + sp;
      const int64_t idx1 = (static_cast<int64_t>(b) * kHq + h1) * n_splits + sp;
      part_m[idx0] = -1.0e30f;
      part_l[idx0] = 0.0f;
      part_m[idx1] = -1.0e30f;
      part_l[idx1] = 0.0f;
    }
    pdl_launch_dependents();
    return;
  }

  static constexpr int32_t kStride = kHd + 8;  // 136 16-bit elems (0-way bank conflicts!)
  __shared__ uint16_t s_Q[kGqaRatio][kStride];      //  4,352 B
  __shared__ union {
    struct {
      uint16_t K[4][16][kStride];                   // 17,408 B
      uint16_t V[4][16][kStride];                   // 17,408 B
    } kv;
    struct {
      float o[4][kGqaRatio][kHd];                   // 32,768 B (fits inside 34,816 B!)
      float m[4][kGqaRatio];                        //    256 B
      float l[4][kGqaRatio];                        //    256 B
    } red;
  } sm;  // Total static SMEM = 4,352 + 34,816 = 39,168 B (38.25 KiB -> 2 CTAs/SM!)

  // Collaboratively load Q[16, 128] ONCE (256 uint4s / 128 threads = 2 uint4s/thread!)
  // If IS_NVFP4, convert BF16 -> FP16 once here so inner MMA is zero-conversion FP16!
  const __nv_bfloat16* q_tok = q + (static_cast<int64_t>(b) * kHq + h_kv * kGqaRatio) * kHd;
#pragma unroll
  for (int32_t iter = 0; iter < 2; ++iter) {
    const int32_t idx8 = tid + iter * 128;  // 0..255
    const int32_t g = idx8 >> 4;
    const int32_t c = idx8 & 15;
    const uint4 qv = __ldg(reinterpret_cast<const uint4*>(q_tok + g * kHd + c * 8));
    if constexpr (IS_NVFP4) {
      const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
      __half2 qh[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        qh[k] = bf16x2_to_f16x2_clamped(qb[k]);
      }
      *reinterpret_cast<uint4*>(&s_Q[g][c * 8]) = *reinterpret_cast<const uint4*>(qh);
    } else {
      *reinterpret_cast<uint4*>(&s_Q[g][c * 8]) = qv;
    }
  }
  __syncthreads();

  const uint8_t* slot_kv_bytes =
      reinterpret_cast<const uint8_t*>(kv_base) + static_cast<size_t>(slot) * kv_slot_stride_bytes;
  const float scale_log2e = attn_scale * kLog2E;

  float m0 = -1.0e30f, l0 = 0.0f;
  float m1 = -1.0e30f, l1 = 0.0f;
  float o[16][4];
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    o[j][0] = 0.0f; o[j][1] = 0.0f; o[j][2] = 0.0f; o[j][3] = 0.0f;
  }

  // Zero-__syncthreads() K-loop: each warp strides by 64 tokens (4 warps x 16 tokens)!
  for (int32_t k0 = c_beg + warp * 16; k0 < c_end; k0 += 64) {
    warp_load_kv_tile16<IS_SWA, IS_NVFP4, kStride>(
        sm.kv.K[warp], sm.kv.V[warp], slot_kv_bytes, h_kv, k0, c_end, lane);
    __syncwarp();

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;

#pragma unroll
    for (int32_t k_off = 0; k_off < kHd; k_off += 16) {
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_Q[groupID    ][k_off + tid4 * 2]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_Q[groupID + 8][k_off + tid4 * 2]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_Q[groupID    ][k_off + 8 + tid4 * 2]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_Q[groupID + 8][k_off + 8 + tid4 * 2]);

      const uint32_t b0_lo = *reinterpret_cast<const uint32_t*>(&sm.kv.K[warp][groupID    ][k_off + tid4 * 2]);
      const uint32_t b1_lo = *reinterpret_cast<const uint32_t*>(&sm.kv.K[warp][groupID    ][k_off + 8 + tid4 * 2]);
      mma_m16n8k16<IS_NVFP4>(s0, s1, s2, s3, a0, a1, a2, a3, b0_lo, b1_lo);

      const uint32_t b0_hi = *reinterpret_cast<const uint32_t*>(&sm.kv.K[warp][groupID + 8][k_off + tid4 * 2]);
      const uint32_t b1_hi = *reinterpret_cast<const uint32_t*>(&sm.kv.K[warp][groupID + 8][k_off + 8 + tid4 * 2]);
      mma_m16n8k16<IS_NVFP4>(s4, s5, s6, s7, a0, a1, a2, a3, b0_hi, b1_hi);
    }

    const int32_t kp0 = k0 + tid4 * 2;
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

    if (d_prov_layer_bias != nullptr && d_kv_prov != nullptr && (prov_n_tags == 5 || prov_n_tags == 6)) {
      const int32_t h0_p = h_kv * kGqaRatio + groupID;
      const float* b0_p = d_prov_layer_bias + static_cast<int64_t>(h0_p) * prov_n_tags;
      const float* b1_p = d_prov_layer_bias + static_cast<int64_t>(h0_p + 8) * prov_n_tags;
      if (v0 && kp0 >= 0 && kp0 < prov_max_ctx) {
        const uint8_t tg = __ldg(d_kv_prov + kp0);
        if (tg < static_cast<uint8_t>(prov_n_tags)) {
          s0 += __ldg(b0_p + tg) * kLog2E;
          s2 += __ldg(b1_p + tg) * kLog2E;
        }
      }
      if (v1 && kp1 >= 0 && kp1 < prov_max_ctx) {
        const uint8_t tg = __ldg(d_kv_prov + kp1);
        if (tg < static_cast<uint8_t>(prov_n_tags)) {
          s1 += __ldg(b0_p + tg) * kLog2E;
          s3 += __ldg(b1_p + tg) * kLog2E;
        }
      }
      if (v4 && kp4 >= 0 && kp4 < prov_max_ctx) {
        const uint8_t tg = __ldg(d_kv_prov + kp4);
        if (tg < static_cast<uint8_t>(prov_n_tags)) {
          s4 += __ldg(b0_p + tg) * kLog2E;
          s6 += __ldg(b1_p + tg) * kLog2E;
        }
      }
      if (v5 && kp5 >= 0 && kp5 < prov_max_ctx) {
        const uint8_t tg = __ldg(d_kv_prov + kp5);
        if (tg < static_cast<uint8_t>(prov_n_tags)) {
          s5 += __ldg(b0_p + tg) * kLog2E;
          s7 += __ldg(b1_p + tg) * kLog2E;
        }
      }
    }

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

    const uint32_t pa0 = pack_16x2_u32<IS_NVFP4>(p0, p1);
    const uint32_t pa1 = pack_16x2_u32<IS_NVFP4>(p2, p3);
    const uint32_t pa2 = pack_16x2_u32<IS_NVFP4>(p4, p5);
    const uint32_t pa3 = pack_16x2_u32<IS_NVFP4>(p6, p7);

#pragma unroll
    for (int32_t j = 0; j < 16; ++j) {
      uint32_t bv0, bv1;
      ldmatrix_x2_trans(bv0, bv1, &sm.kv.V[warp][lane & 15][j * 8]);
      mma_m16n8k16<IS_NVFP4>(o[j][0], o[j][1], o[j][2], o[j][3], pa0, pa1, pa2, pa3, bv0, bv1);
    }
    __syncwarp();
  }

  // Merge 4 warps' partials in SMEM (reusing sm.red over sm.kv!) -> 1 clean output per CTA!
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
    *reinterpret_cast<float2*>(&sm.red.o[warp][groupID    ][d]) = make_float2(o[j][0], o[j][1]);
    *reinterpret_cast<float2*>(&sm.red.o[warp][groupID + 8][d]) = make_float2(o[j][2], o[j][3]);
  }
  __syncthreads();

  // 128 threads merge 16 Q heads x 128 dims (16 iterations, 1 thread per d in 0..127 -> 100% coalesced!)
  for (int32_t g = 0; g < kGqaRatio; ++g) {
    float ma = -1.0e30f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      if (sm.red.l[w][g] > 0.0f) ma = fmaxf(ma, sm.red.m[w][g]);
    }
    float la = 0.0f;
    float oa = 0.0f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const float lw = sm.red.l[w][g];
      if (lw > 0.0f) {
        const float fac = exp2f(sm.red.m[w][g] - ma);
        la += lw * fac;
        oa = fmaf(sm.red.o[w][g][tid], fac, oa);
      }
    }
    const int32_t h = h_kv * kGqaRatio + g;
    if (adaptive_direct && eff_ns == 1) {
      const float val = (la > 0.0f) ? (oa / la) : 0.0f;
      const float gv = fast_sigmoid(
          bf16_to_f32(__ldg(gate + static_cast<int64_t>(b) * gate_stride + h * kHd + tid)));
      const __nv_bfloat16 out_bf = f32_to_bf16(val * gv);
      const int64_t out_idx = (static_cast<int64_t>(b) * kHq + h) * kHd + tid;
      attn_out[out_idx] = out_bf;
      if (pre_f16_out != nullptr) {
        pre_f16_out[out_idx] = bf16_to_f16_clamped(out_bf);
      }
    } else {
      const int64_t idx = (static_cast<int64_t>(b) * kHq + h) * n_splits + sp;
      if (tid == 0) {
        part_m[idx] = ma;
        part_l[idx] = la;
      }
      part_o[idx * kHd + tid] = oa;
    }
  }

  pdl_launch_dependents();
}

// =============================================================================
// 8. Tensor Core m16n8k16 GQA-16 FlashAttention (M=2..16 Verify & M>16 Prefill)
// =============================================================================
// Direct-FP16 MMA when IS_NVFP4 == true (zero half->bf16 overhead!)
// Direct-BF16 MMA when IS_NVFP4 == false (zero conversion from BF16 KV!)
// Head-grouped 16-token contiguous superblocks -> 2x DRAM bus efficiency!

template <bool IS_SWA, bool IS_NVFP4, bool SPLIT_K, int32_t WARPS>
__global__ __launch_bounds__(WARPS * 32, 2)
void k_glimmer_attn_tc_gqa16(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    int32_t gate_stride,
    __nv_bfloat16* __restrict__ attn_out,
    const void* __restrict__ kv_base,
    const BF16TokenKV* __restrict__ swa_stage,
    const int32_t* __restrict__ d_pos0,
    int32_t pos0_host,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int32_t M,
    int32_t n_splits,
    float attn_scale,
    __half* __restrict__ pre_f16_out = nullptr,
    const float* __restrict__ d_prov_layer_bias = nullptr,
    const uint8_t* __restrict__ d_kv_prov = nullptr,
    int32_t prov_n_tags = 0,
    int32_t prov_max_ctx = 0) {
  const int32_t sp      = SPLIT_K ? static_cast<int32_t>(blockIdx.x) : 0;
  const int32_t h_kv    = static_cast<int32_t>(blockIdx.y);
  const int32_t t_block = (SPLIT_K ? static_cast<int32_t>(blockIdx.z) : static_cast<int32_t>(blockIdx.x)) * WARPS;

  const int32_t tid     = threadIdx.x;
  const int32_t warp    = tid >> 5;
  const int32_t lane    = tid & 31;
  const int32_t groupID = lane >> 2;
  const int32_t tid4    = lane & 3;

  const int32_t t = t_block + warp;
  const bool active = (t < M);

  pdl_wait_prior();

  const int32_t pos0    = (d_pos0 != nullptr) ? *d_pos0 : pos0_host;
  const int32_t t_last  = min(t_block + WARPS, M) - 1;
  const int32_t win_lo  = IS_SWA ? max(0, (pos0 + t_block) - (kSwaWindow - 1)) : 0;
  const int32_t win_hi  = pos0 + t_last + 1;
  const int32_t win_len = win_hi - win_lo;

  int32_t c_beg = win_lo;
  int32_t c_end = win_hi;
  int32_t eff_ns = 1;
  if constexpr (SPLIT_K) {
    const int32_t seq_win_lo  = IS_SWA ? max(0, pos0 - (kSwaWindow - 1)) : 0;
    const int32_t seq_win_len = (pos0 + M) - seq_win_lo;
    eff_ns = (gate != nullptr && attn_out != nullptr)
                 ? compute_adaptive_mb_eff_splits(seq_win_len, n_splits)
                 : n_splits;
    if (sp >= eff_ns) {
      pdl_launch_dependents();
      return;
    }
    if (eff_ns > 1) {
      const int32_t tiles_total = (win_len + 15) >> 4;
      const int32_t tiles_per_split = (tiles_total + eff_ns - 1) / eff_ns;
      c_beg = win_lo + sp * tiles_per_split * 16;
      c_end = min(win_hi, c_beg + tiles_per_split * 16);
      if (c_beg >= c_end) {
        if (active && tid4 == 0) {
          const int32_t h0 = h_kv * kGqaRatio + groupID;
          const int32_t h1 = h0 + 8;
          const int64_t idx0 = (static_cast<int64_t>(t) * kHq + h0) * n_splits + sp;
          const int64_t idx1 = (static_cast<int64_t>(t) * kHq + h1) * n_splits + sp;
          part_m[idx0] = -1.0e30f;
          part_l[idx0] = 0.0f;
          part_m[idx1] = -1.0e30f;
          part_l[idx1] = 0.0f;
        }
        pdl_launch_dependents();
        return;
      }
    }
  }

  static constexpr int32_t kStride = kHd + 8;  // 136 16-bit elems -> 0-way SMEM bank conflicts
  __shared__ uint16_t s_Q[WARPS][kGqaRatio][kStride];
  __shared__ uint16_t s_K[16][kStride];
  __shared__ uint16_t s_V[16][kStride];

  // Cooperative load of each warp's 16 Q heads (converting once BF16->FP16 when IS_NVFP4!)
  if (active) {
    const __nv_bfloat16* q_tok = q + (static_cast<int64_t>(t) * kHq + h_kv * kGqaRatio) * kHd;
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
          qh[k] = bf16x2_to_f16x2_clamped(qb[k]);
        }
        *reinterpret_cast<uint4*>(&s_Q[warp][g][c * 8]) = *reinterpret_cast<const uint4*>(qh);
      } else {
        *reinterpret_cast<uint4*>(&s_Q[warp][g][c * 8]) = qv;
      }
    }
  }
  __syncthreads();

  const int32_t q_pos  = pos0 + t;
  const int32_t k_lo_w = IS_SWA ? max(0, q_pos - (kSwaWindow - 1)) : 0;
  const int32_t k_hi_w = q_pos + 1;
  const float scale_log2e = attn_scale * kLog2E;

  float m0 = -1.0e30f, l0 = 0.0f;
  float m1 = -1.0e30f, l1 = 0.0f;
  float o[16][4];
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    o[j][0] = 0.0f; o[j][1] = 0.0f; o[j][2] = 0.0f; o[j][3] = 0.0f;
  }

  for (int32_t k0 = c_beg; k0 < c_end; k0 += 16) {
    // Cooperative load of BK=16 tokens from contiguous HeadTile into s_K / s_V!
    if constexpr (WARPS == 8) {
      const int32_t is_v = tid >> 7;
      const int32_t loc  = tid & 127;
      const int32_t r    = loc >> 3;  // 0..15
      const int32_t blk  = loc & 7;   // 0..7 (16 elems)
      const int32_t kp   = k0 + r;
      uint4* dst4 = reinterpret_cast<uint4*>((is_v ? s_V[r] : s_K[r]) + blk * 16);
      if (kp < c_end) {
        if constexpr (IS_NVFP4) {
          const auto& ht = reinterpret_cast<const NVFP4Block16KV*>(kv_base)[k0 >> 4].head[h_kv];
          const uint2 q64 = __ldg(
              reinterpret_cast<const uint2*>(is_v ? ht.v_q[r] : ht.k_q[r]) + blk);
          const uint8_t sc8 = __ldg((is_v ? ht.v_sc[r] : ht.k_sc[r]) + blk);
          const __half2 sc_h2 = ue4m3_broadcast_half2(sc8);
          __half2 dh[8];
          dequant_block16_nvfp4_to_half2(q64, sc_h2, dh);
          // Store half2 directly into SMEM — ZERO half->bf16 conversion!
          dst4[0] = *reinterpret_cast<const uint4*>(&dh[0]);
          dst4[1] = *reinterpret_cast<const uint4*>(&dh[4]);
        } else if (IS_SWA && swa_stage != nullptr && kp >= pos0) {
          const BF16TokenKV* tok = swa_stage + (kp - pos0);
          const uint4* src4 = reinterpret_cast<const uint4*>(
              (is_v ? tok->v[h_kv] : tok->k[h_kv]) + blk * 16);
          dst4[0] = __ldg(src4 + 0);
          dst4[1] = __ldg(src4 + 1);
        } else {
          const int32_t b_idx = IS_SWA ? ((kp >> 4) & kSwaBlockMask) : (kp >> 4);
          const int32_t tr    = kp & 15;
          const auto& ht = reinterpret_cast<const BF16Block16KV*>(kv_base)[b_idx].head[h_kv];
          const uint4* src4 = reinterpret_cast<const uint4*>(
              (is_v ? ht.v[tr] : ht.k[tr]) + blk * 16);
          dst4[0] = __ldg(src4 + 0);
          dst4[1] = __ldg(src4 + 1);
        }
      } else {
        dst4[0] = make_uint4(0u, 0u, 0u, 0u);
        dst4[1] = make_uint4(0u, 0u, 0u, 0u);
      }
    } else {
      // WARPS == 4 (128 threads): 64 K-threads + 64 V-threads (32 elems = 2 blocks each!)
      const int32_t is_v     = tid >> 6;
      const int32_t loc      = tid & 63;
      const int32_t r        = loc >> 2;  // 0..15
      const int32_t blk_pair = loc & 3;   // 0..3
      const int32_t kp       = k0 + r;
      uint4* dst4 = reinterpret_cast<uint4*>((is_v ? s_V[r] : s_K[r]) + blk_pair * 32);
      if (kp < c_end) {
        if constexpr (IS_NVFP4) {
          const auto& ht = reinterpret_cast<const NVFP4Block16KV*>(kv_base)[k0 >> 4].head[h_kv];
          const uint4 q128 = __ldg(
              reinterpret_cast<const uint4*>(is_v ? ht.v_q[r] : ht.k_q[r]) + blk_pair);
          const uint16_t sc16 = __ldg(
              reinterpret_cast<const uint16_t*>(is_v ? ht.v_sc[r] : ht.k_sc[r]) + blk_pair);
          const __half2 sc_pair = ue4m3x2_to_half2(sc16);
          __half2 d_lo[8], d_hi[8];
          dequant_block16_nvfp4_to_half2(make_uint2(q128.x, q128.y), __low2half2(sc_pair), d_lo);
          dequant_block16_nvfp4_to_half2(make_uint2(q128.z, q128.w), __high2half2(sc_pair), d_hi);
          dst4[0] = *reinterpret_cast<const uint4*>(&d_lo[0]);
          dst4[1] = *reinterpret_cast<const uint4*>(&d_lo[4]);
          dst4[2] = *reinterpret_cast<const uint4*>(&d_hi[0]);
          dst4[3] = *reinterpret_cast<const uint4*>(&d_hi[4]);
        } else if (IS_SWA && swa_stage != nullptr && kp >= pos0) {
          const BF16TokenKV* tok = swa_stage + (kp - pos0);
          const uint4* src4 = reinterpret_cast<const uint4*>(
              (is_v ? tok->v[h_kv] : tok->k[h_kv]) + blk_pair * 32);
          dst4[0] = __ldg(src4 + 0);
          dst4[1] = __ldg(src4 + 1);
          dst4[2] = __ldg(src4 + 2);
          dst4[3] = __ldg(src4 + 3);
        } else {
          const int32_t b_idx = IS_SWA ? ((kp >> 4) & kSwaBlockMask) : (kp >> 4);
          const int32_t tr    = kp & 15;
          const auto& ht = reinterpret_cast<const BF16Block16KV*>(kv_base)[b_idx].head[h_kv];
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
        mma_m16n8k16<IS_NVFP4>(s0, s1, s2, s3, a0, a1, a2, a3, b0_lo, b1_lo);

        const uint32_t b0_hi = *reinterpret_cast<const uint32_t*>(&s_K[groupID + 8][k_off + tid4 * 2]);
        const uint32_t b1_hi = *reinterpret_cast<const uint32_t*>(&s_K[groupID + 8][k_off + 8 + tid4 * 2]);
        mma_m16n8k16<IS_NVFP4>(s4, s5, s6, s7, a0, a1, a2, a3, b0_hi, b1_hi);
      }

      const int32_t k_lim = min(tile_hi, k_hi_w);
      const int32_t kp0 = k0 + tid4 * 2;
      const int32_t kp1 = kp0 + 1;
      const int32_t kp4 = kp0 + 8;
      const int32_t kp5 = kp0 + 9;

      const bool v0 = (kp0 >= k_lo_w && kp0 < k_lim);
      const bool v1 = (kp1 >= k_lo_w && kp1 < k_lim);
      const bool v4 = (kp4 >= k_lo_w && kp4 < k_lim);
      const bool v5 = (kp5 >= k_lo_w && kp5 < k_lim);

      s0 = v0 ? (s0 * scale_log2e) : -1.0e30f;
      s1 = v1 ? (s1 * scale_log2e) : -1.0e30f;
      s2 = v0 ? (s2 * scale_log2e) : -1.0e30f;
      s3 = v1 ? (s3 * scale_log2e) : -1.0e30f;
      s4 = v4 ? (s4 * scale_log2e) : -1.0e30f;
      s5 = v5 ? (s5 * scale_log2e) : -1.0e30f;
      s6 = v4 ? (s6 * scale_log2e) : -1.0e30f;
      s7 = v5 ? (s7 * scale_log2e) : -1.0e30f;

      if (d_prov_layer_bias != nullptr && d_kv_prov != nullptr && (prov_n_tags == 5 || prov_n_tags == 6)) {
        const int32_t h0_p = h_kv * kGqaRatio + groupID;
        const float* b0_p = d_prov_layer_bias + static_cast<int64_t>(h0_p) * prov_n_tags;
        const float* b1_p = d_prov_layer_bias + static_cast<int64_t>(h0_p + 8) * prov_n_tags;
        if (v0 && kp0 >= 0 && kp0 < prov_max_ctx) {
          const uint8_t tg = __ldg(d_kv_prov + kp0);
          if (tg < static_cast<uint8_t>(prov_n_tags)) {
            s0 += __ldg(b0_p + tg) * kLog2E;
            s2 += __ldg(b1_p + tg) * kLog2E;
          }
        }
        if (v1 && kp1 >= 0 && kp1 < prov_max_ctx) {
          const uint8_t tg = __ldg(d_kv_prov + kp1);
          if (tg < static_cast<uint8_t>(prov_n_tags)) {
            s1 += __ldg(b0_p + tg) * kLog2E;
            s3 += __ldg(b1_p + tg) * kLog2E;
          }
        }
        if (v4 && kp4 >= 0 && kp4 < prov_max_ctx) {
          const uint8_t tg = __ldg(d_kv_prov + kp4);
          if (tg < static_cast<uint8_t>(prov_n_tags)) {
            s4 += __ldg(b0_p + tg) * kLog2E;
            s6 += __ldg(b1_p + tg) * kLog2E;
          }
        }
        if (v5 && kp5 >= 0 && kp5 < prov_max_ctx) {
          const uint8_t tg = __ldg(d_kv_prov + kp5);
          if (tg < static_cast<uint8_t>(prov_n_tags)) {
            s5 += __ldg(b0_p + tg) * kLog2E;
            s7 += __ldg(b1_p + tg) * kLog2E;
          }
        }
      }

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

      const uint32_t pa0 = pack_16x2_u32<IS_NVFP4>(p0, p1);
      const uint32_t pa1 = pack_16x2_u32<IS_NVFP4>(p2, p3);
      const uint32_t pa2 = pack_16x2_u32<IS_NVFP4>(p4, p5);
      const uint32_t pa3 = pack_16x2_u32<IS_NVFP4>(p6, p7);

#pragma unroll
      for (int32_t j = 0; j < 16; ++j) {
        uint32_t bv0, bv1;
        ldmatrix_x2_trans(bv0, bv1, &s_V[lane & 15][j * 8]);
        mma_m16n8k16<IS_NVFP4>(o[j][0], o[j][1], o[j][2], o[j][3], pa0, pa1, pa2, pa3, bv0, bv1);
      }
    }
    __syncthreads();
  }

  if (active) {
    const int32_t h0 = h_kv * kGqaRatio + groupID;
    const int32_t h1 = h0 + 8;
    if (SPLIT_K && eff_ns > 1) {
      const int64_t idx0 = (static_cast<int64_t>(t) * kHq + h0) * n_splits + sp;
      const int64_t idx1 = (static_cast<int64_t>(t) * kHq + h1) * n_splits + sp;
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
      const __nv_bfloat16* g_row0 = gate + static_cast<int64_t>(t) * gate_stride + h0 * kHd;
      const __nv_bfloat16* g_row1 = gate + static_cast<int64_t>(t) * gate_stride + h1 * kHd;
      __nv_bfloat16* out_row0 = attn_out + (static_cast<int64_t>(t) * kHq + h0) * kHd;
      __nv_bfloat16* out_row1 = attn_out + (static_cast<int64_t>(t) * kHq + h1) * kHd;
      __half* f16_row0 = pre_f16_out ? (pre_f16_out + (static_cast<int64_t>(t) * kHq + h0) * kHd) : nullptr;
      __half* f16_row1 = pre_f16_out ? (pre_f16_out + (static_cast<int64_t>(t) * kHq + h1) * kHd) : nullptr;

#pragma unroll
      for (int32_t j = 0; j < 16; ++j) {
        const int32_t d = j * 8 + tid4 * 2;
        const float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(g_row0 + d));
        const float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(g_row1 + d));
        const float y0x = (o[j][0] * inv_l0) * fast_sigmoid(g0.x);
        const float y0y = (o[j][1] * inv_l0) * fast_sigmoid(g0.y);
        const float y1x = (o[j][2] * inv_l1) * fast_sigmoid(g1.x);
        const float y1y = (o[j][3] * inv_l1) * fast_sigmoid(g1.y);
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(y0x, y0y);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(y1x, y1y);
        *reinterpret_cast<__nv_bfloat162*>(out_row0 + d) = b0;
        *reinterpret_cast<__nv_bfloat162*>(out_row1 + d) = b1;
        if (pre_f16_out != nullptr) {
          *reinterpret_cast<__half2*>(f16_row0 + d) = bf16x2_to_f16x2_clamped(b0);
          *reinterpret_cast<__half2*>(f16_row1 + d) = bf16x2_to_f16x2_clamped(b1);
        }
      }
    }
  }

  pdl_launch_dependents();
}

// =============================================================================
// 9. Split-K Stage-2 Reduction + Fused Sigmoid Output Gate (+ Optional SWA Commit)
// =============================================================================

__global__ __launch_bounds__(128, 8)
void k_glimmer_attn_reduce_gate(
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ part_o,
    const __nv_bfloat16* __restrict__ gate,
    int32_t gate_stride,
    __nv_bfloat16* __restrict__ attn_out,
    int32_t M,
    int32_t n_splits,
    const BF16TokenKV* __restrict__ swa_stage_opt,
    BF16Block16KV* __restrict__ swa_ring_opt,
    const int32_t* __restrict__ d_pos0,
    int32_t pos0_host,
    __half* __restrict__ pre_f16_out = nullptr) {
  const int32_t t = blockIdx.x;
  const int32_t h = blockIdx.y;
  const int32_t d = threadIdx.x;  // 0..127
  if (t >= M || h >= kHq) return;

  pdl_wait_prior();

  const int64_t base = (static_cast<int64_t>(t) * kHq + h) * n_splits;
  float ma = -1.0e30f;
  for (int32_t s = 0; s < n_splits; ++s) {
    if (part_l[base + s] > 0.0f) {
      ma = fmaxf(ma, part_m[base + s]);
    }
  }

  float la = 0.0f;
  float oa = 0.0f;
  for (int32_t s = 0; s < n_splits; ++s) {
    const float ls = part_l[base + s];
    if (ls > 0.0f) {
      const float w = exp2f(part_m[base + s] - ma);
      la += ls * w;
      oa = fmaf(part_o[(base + s) * kHd + d], w, oa);
    }
  }

  const float val = (la > 0.0f) ? (oa / la) : 0.0f;
  const float g = fast_sigmoid(bf16_to_f32(__ldg(gate + static_cast<int64_t>(t) * gate_stride + h * kHd + d)));
  const __nv_bfloat16 out_bf = f32_to_bf16(val * g);
  const int64_t out_idx = (static_cast<int64_t>(t) * kHq + h) * kHd + d;
  attn_out[out_idx] = out_bf;
  if (pre_f16_out != nullptr) {
    pre_f16_out[out_idx] = bf16_to_f16_clamped(out_bf);
  }

  // Zero-extra-launch fused SWA staged KV commit (safe: Stage-1 has fully completed!)
  if (swa_stage_opt != nullptr && swa_ring_opt != nullptr && h < kHkv) {
    const int32_t pos0 = (d_pos0 != nullptr) ? *d_pos0 : pos0_host;
    const int32_t pos  = pos0 + t;
    const int32_t blk  = (pos >> 4) & kSwaBlockMask;
    const int32_t tr   = pos & 15;
    swa_ring_opt[blk].head[h].k[tr][d] = swa_stage_opt[t].k[h][d];
    swa_ring_opt[blk].head[h].v[tr][d] = swa_stage_opt[t].v[h][d];
  }

  pdl_launch_dependents();
}

// Wave 10.6 Vectorized float4 Adaptive Split-K Reducer (1 warp = 1 head, HEADS_PER_CTA warps/CTA!)
// - Reads *d_pos0 on device to match Stage-1's exact adaptive eff_ns (100% CUDA Graph safe!)
// - Exits in 3 cycles when eff_ns == 1 (Stage-1 already wrote gated output directly!)
// - Loops ONLY over [0 .. active_splits-1] with 128-bit float4 coalesced loads -> 0-ULP identical!
template <bool IS_SWA, bool IS_M1, int32_t HEADS_PER_CTA>
__global__ __launch_bounds__(HEADS_PER_CTA * 32, 4)
void k_glimmer_attn_reduce_gate_adaptive(
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ part_o,
    const __nv_bfloat16* __restrict__ gate,
    int32_t gate_stride,
    __nv_bfloat16* __restrict__ attn_out,
    int32_t M,
    int32_t n_splits,
    const BF16TokenKV* __restrict__ swa_stage_opt,
    BF16Block16KV* __restrict__ swa_ring_opt,
    const int32_t* __restrict__ d_pos0,
    int32_t pos0_host,
    __half* __restrict__ pre_f16_out = nullptr) {
  const int32_t t    = static_cast<int32_t>(blockIdx.x);
  const int32_t tid  = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;  // 32 lanes x 4 floats = 128 dims!
  const int32_t h    = static_cast<int32_t>(blockIdx.y) * HEADS_PER_CTA + warp;
  if (t >= M || h >= kHq) return;

  pdl_wait_prior();

  const int32_t pos0   = (d_pos0 != nullptr) ? __ldg(d_pos0) : pos0_host;
  const int32_t win_lo = IS_SWA ? max(0, pos0 - (kSwaWindow - 1)) : 0;
  const int32_t win_len = (pos0 + M) - win_lo;
  const int32_t eff_ns = IS_M1
                             ? compute_adaptive_m1_eff_splits(win_len, n_splits)
                             : compute_adaptive_mb_eff_splits(win_len, n_splits);

  if (eff_ns <= 1) {
    // Stage-1 already wrote gated output directly; only commit staged SWA KV if requested!
    if (swa_stage_opt != nullptr && swa_ring_opt != nullptr && h < kHkv) {
      const int32_t pos = pos0 + t;
      const int32_t blk = (pos >> 4) & kSwaBlockMask;
      const int32_t tr  = pos & 15;
      const uint2 kv_k = __ldg(reinterpret_cast<const uint2*>(swa_stage_opt[t].k[h]) + lane);
      const uint2 kv_v = __ldg(reinterpret_cast<const uint2*>(swa_stage_opt[t].v[h]) + lane);
      reinterpret_cast<uint2*>(swa_ring_opt[blk].head[h].k[tr])[lane] = kv_k;
      reinterpret_cast<uint2*>(swa_ring_opt[blk].head[h].v[tr])[lane] = kv_v;
    }
    pdl_launch_dependents();
    return;
  }

  int32_t active_splits = eff_ns;
  if constexpr (IS_M1) {
    const int32_t tiles_total = (win_len + 15) >> 4;
    const int32_t tps         = (tiles_total + eff_ns - 1) / eff_ns;
    const int32_t used        = (tiles_total + tps - 1) / tps;
    if (used < active_splits) active_splits = used;
  }

  const int64_t base = (static_cast<int64_t>(t) * kHq + h) * n_splits;
  float ma = -1.0e30f;
  for (int32_t s = 0; s < active_splits; ++s) {
    if (__ldg(part_l + base + s) > 0.0f) {
      ma = fmaxf(ma, __ldg(part_m + base + s));
    }
  }

  float la = 0.0f;
  float oa0 = 0.0f, oa1 = 0.0f, oa2 = 0.0f, oa3 = 0.0f;
  for (int32_t s = 0; s < active_splits; ++s) {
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

  const float inv_la = (la > 0.0f) ? 1.0f : 0.0f;
  const uint2 gv_raw = __ldg(
      reinterpret_cast<const uint2*>(gate + static_cast<int64_t>(t) * gate_stride + h * kHd) + lane);
  const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv_raw);
  const float2 g01 = __bfloat1622float2(gb[0]);
  const float2 g23 = __bfloat1622float2(gb[1]);

  const float v0 = (la > 0.0f) ? (oa0 / la) : 0.0f;
  const float v1 = (la > 0.0f) ? (oa1 / la) : 0.0f;
  const float v2 = (la > 0.0f) ? (oa2 / la) : 0.0f;
  const float v3 = (la > 0.0f) ? (oa3 / la) : 0.0f;
  (void)inv_la;

  uint2 out_bf_u2;
  __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&out_bf_u2);
  ob[0] = __floats2bfloat162_rn(v0 * fast_sigmoid(g01.x), v1 * fast_sigmoid(g01.y));
  ob[1] = __floats2bfloat162_rn(v2 * fast_sigmoid(g23.x), v3 * fast_sigmoid(g23.y));

  const int64_t out_row = (static_cast<int64_t>(t) * kHq + h) * kHd;
  reinterpret_cast<uint2*>(attn_out + out_row)[lane] = out_bf_u2;
  if (pre_f16_out != nullptr) {
    uint2 out_f16_u2;
    __half2* oh = reinterpret_cast<__half2*>(&out_f16_u2);
    oh[0] = bf16x2_to_f16x2_clamped(ob[0]);
    oh[1] = bf16x2_to_f16x2_clamped(ob[1]);
    reinterpret_cast<uint2*>(pre_f16_out + out_row)[lane] = out_f16_u2;
  }

  // Zero-extra-launch fused SWA staged KV commit (safe: Stage-1 has fully completed!)
  if (swa_stage_opt != nullptr && swa_ring_opt != nullptr && h < kHkv) {
    const int32_t pos = pos0 + t;
    const int32_t blk = (pos >> 4) & kSwaBlockMask;
    const int32_t tr  = pos & 15;
    const uint2 kv_k = __ldg(reinterpret_cast<const uint2*>(swa_stage_opt[t].k[h]) + lane);
    const uint2 kv_v = __ldg(reinterpret_cast<const uint2*>(swa_stage_opt[t].v[h]) + lane);
    reinterpret_cast<uint2*>(swa_ring_opt[blk].head[h].k[tr])[lane] = kv_k;
    reinterpret_cast<uint2*>(swa_ring_opt[blk].head[h].v[tr])[lane] = kv_v;
  }

  pdl_launch_dependents();
}

// =============================================================================
// 10. Unified Public Attention Dispatchers (Decode, Verify, Prefill, Batched)
// =============================================================================

static inline int32_t choose_n_splits(
    int32_t M, int32_t ctx_hint, bool is_swa, int32_t override_splits) {
  if (override_splits > 0) return std::min<int32_t>(override_splits, kMaxSplits);
  const int32_t eff_ctx = is_swa ? std::min<int32_t>(ctx_hint, kSwaWindow) : ctx_hint;
  const auto& hw = glimmer_hw::glimmer_device_profile();
  if (M == 1) {
    // 2 KV heads x n_splits CTAs (48..96 CTAs on 48-SM GB10; up to 128 CTAs on 170-SM RTX 5090!)
    return hw.attn_m1_splits(eff_ctx, kMaxSplits);
  }
  // M in [2..16]: WARPS=4 (26 KiB SMEM -> 3 CTAs/SM, 128-bit uint4 NVFP4 loads!)
  const int32_t t_blocks = (M + 3) / 4;
  const int32_t base_ctas = kHkv * t_blocks;  // 2..8
  const int32_t target_ctas = hw.attn_mb_target_ctas(eff_ctx);
  int32_t ns = std::max<int32_t>(1, target_ctas / base_ctas);
  const int32_t max_useful = std::max<int32_t>(1, (eff_ctx + 31) / 32);
  ns = std::min<int32_t>(ns, std::min<int32_t>(max_useful, kMaxSplits));
  return ns;
}

static inline void launch_glimmer_attention_gated(
    const __nv_bfloat16* q,
    const __nv_bfloat16* gate,
    int32_t gate_stride,
    __nv_bfloat16* attn_out,
    GlimmerHybridKVCache& kv,
    GlimmerAttnWorkspace& ws,
    int32_t layer_id,
    int32_t slot_id,
    const int32_t* d_pos0,
    int32_t pos0_host,
    int32_t M,
    const BF16TokenKV* swa_stage_opt = nullptr,
    bool commit_swa_after = true,
    float attn_scale = kAttnScale,
    int32_t n_splits_override = 0,
    cudaStream_t stream = nullptr,
    __half* pre_f16_out = nullptr,
    const float* d_prov_layer_bias = nullptr,
    const uint8_t* d_kv_prov = nullptr,
    int32_t prov_n_tags = 0,
    int32_t prov_max_ctx = 0) {
  if (M <= 0 || !kv.ready || !q || !attn_out ||
      layer_id < 0 || layer_id >= kNumLayers ||
      slot_id < 0 || slot_id >= kv.cfg.max_slots) return;
  if (M <= 16 && (M > ws.max_M_splitk || !ws.d_part_m || !ws.d_part_l || !ws.d_part_o)) return;

  const bool is_glob  = is_global_layer(layer_id);
  const bool is_nvfp4 = is_glob && (kv.cfg.global_mode == GlobalKVMode::NVFP4_UNIT);
  const void* kv_ptr  = !is_glob
                            ? static_cast<const void*>(kv.swa_layer_ptr(slot_id, layer_id))
                            : (is_nvfp4
                                   ? static_cast<const void*>(kv.global_nvfp4_ptr(slot_id, layer_id))
                                   : static_cast<const void*>(kv.global_bf16_ptr(slot_id, layer_id)));
  BF16Block16KV* swa_ring = !is_glob ? kv.swa_layer_ptr(slot_id, layer_id) : nullptr;
  const int32_t ctx_hint = (pos0_host > 0) ? (pos0_host + M) : (is_glob ? 4096 : kSwaWindow);

  if (M == 1) {
    const int32_t ns = choose_n_splits(1, ctx_hint, !is_glob, n_splits_override);
    const dim3 grid(ns, kHkv, 1);
    const dim3 block(128);
    if (!is_glob) {
      launch_kernel_pdl(
          k_glimmer_attn_decode_tc_splitk<true, false>, grid, block, 0, stream,
          q, kv_ptr, size_t(0), static_cast<const int32_t*>(nullptr), d_pos0, pos0_host,
          ws.d_part_m, ws.d_part_l, ws.d_part_o, 1, ns, attn_scale,
          gate, gate_stride, attn_out, pre_f16_out,
          d_prov_layer_bias, d_kv_prov, prov_n_tags, prov_max_ctx);
      launch_kernel_pdl(
          k_glimmer_attn_reduce_gate_adaptive<true, true, 1>, dim3(1, kHq), dim3(32), 0, stream,
          ws.d_part_m, ws.d_part_l, ws.d_part_o, gate, gate_stride, attn_out,
          1, ns,
          static_cast<const BF16TokenKV*>(nullptr),
          static_cast<BF16Block16KV*>(nullptr),
          d_pos0, pos0_host, pre_f16_out);
    } else if (is_nvfp4) {
      launch_kernel_pdl(
          k_glimmer_attn_decode_tc_splitk<false, true>, grid, block, 0, stream,
          q, kv_ptr, size_t(0), static_cast<const int32_t*>(nullptr), d_pos0, pos0_host,
          ws.d_part_m, ws.d_part_l, ws.d_part_o, 1, ns, attn_scale,
          gate, gate_stride, attn_out, pre_f16_out,
          d_prov_layer_bias, d_kv_prov, prov_n_tags, prov_max_ctx);
      launch_kernel_pdl(
          k_glimmer_attn_reduce_gate_adaptive<false, true, 1>, dim3(1, kHq), dim3(32), 0, stream,
          ws.d_part_m, ws.d_part_l, ws.d_part_o, gate, gate_stride, attn_out,
          1, ns,
          static_cast<const BF16TokenKV*>(nullptr),
          static_cast<BF16Block16KV*>(nullptr),
          d_pos0, pos0_host, pre_f16_out);
    } else {
      launch_kernel_pdl(
          k_glimmer_attn_decode_tc_splitk<false, false>, grid, block, 0, stream,
          q, kv_ptr, size_t(0), static_cast<const int32_t*>(nullptr), d_pos0, pos0_host,
          ws.d_part_m, ws.d_part_l, ws.d_part_o, 1, ns, attn_scale,
          gate, gate_stride, attn_out, pre_f16_out,
          d_prov_layer_bias, d_kv_prov, prov_n_tags, prov_max_ctx);
      launch_kernel_pdl(
          k_glimmer_attn_reduce_gate_adaptive<false, true, 1>, dim3(1, kHq), dim3(32), 0, stream,
          ws.d_part_m, ws.d_part_l, ws.d_part_o, gate, gate_stride, attn_out,
          1, ns,
          static_cast<const BF16TokenKV*>(nullptr),
          static_cast<BF16Block16KV*>(nullptr),
          d_pos0, pos0_host, pre_f16_out);
    }
  } else if (M <= 16) {
    const int32_t ns = choose_n_splits(M, ctx_hint, !is_glob, n_splits_override);
    const int32_t t_tiles = (M + 3) / 4;
    const dim3 grid(ns, kHkv, t_tiles);
    const dim3 block(4 * 32);
    if (!is_glob) {
      launch_kernel_pdl(
          k_glimmer_attn_tc_gqa16<true, false, true, 4>, grid, block, 0, stream,
          q, gate, gate_stride, attn_out, kv_ptr, swa_stage_opt, d_pos0, pos0_host,
          ws.d_part_m, ws.d_part_l, ws.d_part_o, M, ns, attn_scale, pre_f16_out,
          d_prov_layer_bias, d_kv_prov, prov_n_tags, prov_max_ctx);
      launch_kernel_pdl(
          k_glimmer_attn_reduce_gate_adaptive<true, false, 4>, dim3(M, kHq / 4), dim3(4 * 32), 0, stream,
          ws.d_part_m, ws.d_part_l, ws.d_part_o, gate, gate_stride, attn_out,
          M, ns,
          commit_swa_after ? swa_stage_opt : static_cast<const BF16TokenKV*>(nullptr),
          commit_swa_after ? swa_ring : static_cast<BF16Block16KV*>(nullptr),
          d_pos0, pos0_host, pre_f16_out);
    } else if (is_nvfp4) {
      launch_kernel_pdl(
          k_glimmer_attn_tc_gqa16<false, true, true, 4>, grid, block, 0, stream,
          q, gate, gate_stride, attn_out, kv_ptr, static_cast<const BF16TokenKV*>(nullptr), d_pos0, pos0_host,
          ws.d_part_m, ws.d_part_l, ws.d_part_o, M, ns, attn_scale, pre_f16_out,
          d_prov_layer_bias, d_kv_prov, prov_n_tags, prov_max_ctx);
      launch_kernel_pdl(
          k_glimmer_attn_reduce_gate_adaptive<false, false, 4>, dim3(M, kHq / 4), dim3(4 * 32), 0, stream,
          ws.d_part_m, ws.d_part_l, ws.d_part_o, gate, gate_stride, attn_out,
          M, ns,
          static_cast<const BF16TokenKV*>(nullptr),
          static_cast<BF16Block16KV*>(nullptr),
          d_pos0, pos0_host, pre_f16_out);
    } else {
      launch_kernel_pdl(
          k_glimmer_attn_tc_gqa16<false, false, true, 4>, grid, block, 0, stream,
          q, gate, gate_stride, attn_out, kv_ptr, static_cast<const BF16TokenKV*>(nullptr), d_pos0, pos0_host,
          ws.d_part_m, ws.d_part_l, ws.d_part_o, M, ns, attn_scale, pre_f16_out,
          d_prov_layer_bias, d_kv_prov, prov_n_tags, prov_max_ctx);
      launch_kernel_pdl(
          k_glimmer_attn_reduce_gate_adaptive<false, false, 4>, dim3(M, kHq / 4), dim3(4 * 32), 0, stream,
          ws.d_part_m, ws.d_part_l, ws.d_part_o, gate, gate_stride, attn_out,
          M, ns,
          static_cast<const BF16TokenKV*>(nullptr),
          static_cast<BF16Block16KV*>(nullptr),
          d_pos0, pos0_host, pre_f16_out);
    }
  } else {
    const int32_t t_tiles = (M + 7) / 8;
    const dim3 grid(t_tiles, kHkv, 1);
    const dim3 block(8 * 32);
    if (!is_glob) {
      launch_kernel_pdl(
          k_glimmer_attn_tc_gqa16<true, false, false, 8>, grid, block, 0, stream,
          q, gate, gate_stride, attn_out, kv_ptr, swa_stage_opt, d_pos0, pos0_host,
          static_cast<float*>(nullptr), static_cast<float*>(nullptr), static_cast<float*>(nullptr),
          M, 1, attn_scale, pre_f16_out,
          d_prov_layer_bias, d_kv_prov, prov_n_tags, prov_max_ctx);
      if (commit_swa_after && swa_stage_opt != nullptr) {
        launch_commit_swa_staged_kv(
            swa_stage_opt, kv, layer_id, slot_id, d_pos0, pos0_host, nullptr, M, stream);
      }
    } else if (is_nvfp4) {
      launch_kernel_pdl(
          k_glimmer_attn_tc_gqa16<false, true, false, 8>, grid, block, 0, stream,
          q, gate, gate_stride, attn_out, kv_ptr, static_cast<const BF16TokenKV*>(nullptr), d_pos0, pos0_host,
          static_cast<float*>(nullptr), static_cast<float*>(nullptr), static_cast<float*>(nullptr),
          M, 1, attn_scale, pre_f16_out,
          d_prov_layer_bias, d_kv_prov, prov_n_tags, prov_max_ctx);
    } else {
      launch_kernel_pdl(
          k_glimmer_attn_tc_gqa16<false, false, false, 8>, grid, block, 0, stream,
          q, gate, gate_stride, attn_out, kv_ptr, static_cast<const BF16TokenKV*>(nullptr), d_pos0, pos0_host,
          static_cast<float*>(nullptr), static_cast<float*>(nullptr), static_cast<float*>(nullptr),
          M, 1, attn_scale, pre_f16_out,
          d_prov_layer_bias, d_kv_prov, prov_n_tags, prov_max_ctx);
    }
  }
}

static inline void launch_glimmer_attention_decode_batched(
    const __nv_bfloat16* q,
    const __nv_bfloat16* gate,
    int32_t gate_stride,
    __nv_bfloat16* attn_out,
    GlimmerHybridKVCache& kv,
    GlimmerAttnWorkspace& ws,
    int32_t layer_id,
    const int32_t* d_slot_ids,
    const int32_t* d_pos_ids,
    int32_t B,
    float attn_scale = kAttnScale,
    int32_t n_splits = 16,
    cudaStream_t stream = nullptr,
    __half* pre_f16_out = nullptr) {
  if (B <= 0 || !kv.ready || !q || !attn_out || !d_slot_ids || !d_pos_ids ||
      layer_id < 0 || layer_id >= kNumLayers ||
      B > ws.max_M_splitk || !ws.d_part_m || !ws.d_part_l || !ws.d_part_o) return;
  const int32_t ns = std::min<int32_t>(std::max<int32_t>(1, n_splits), kMaxSplits);
  const bool is_glob  = is_global_layer(layer_id);
  const bool is_nvfp4 = is_glob && (kv.cfg.global_mode == GlobalKVMode::NVFP4_UNIT);
  const dim3 grid(ns, kHkv, B);
  const dim3 block(128);

  if (!is_glob) {
    launch_kernel_pdl(
        k_glimmer_attn_decode_tc_splitk<true, false>, grid, block, 0, stream,
        q, static_cast<const void*>(kv.swa_layer_ptr(0, layer_id)), kv.swa_slot_stride_bytes(),
        d_slot_ids, d_pos_ids, 0,
        ws.d_part_m, ws.d_part_l, ws.d_part_o, B, ns, attn_scale,
        static_cast<const __nv_bfloat16*>(nullptr), 0,
        static_cast<__nv_bfloat16*>(nullptr), static_cast<__half*>(nullptr),
        static_cast<const float*>(nullptr), static_cast<const uint8_t*>(nullptr), 0, 0);
  } else if (is_nvfp4) {
    launch_kernel_pdl(
        k_glimmer_attn_decode_tc_splitk<false, true>, grid, block, 0, stream,
        q, static_cast<const void*>(kv.global_nvfp4_ptr(0, layer_id)), kv.global_slot_stride_bytes(),
        d_slot_ids, d_pos_ids, 0,
        ws.d_part_m, ws.d_part_l, ws.d_part_o, B, ns, attn_scale,
        static_cast<const __nv_bfloat16*>(nullptr), 0,
        static_cast<__nv_bfloat16*>(nullptr), static_cast<__half*>(nullptr),
        static_cast<const float*>(nullptr), static_cast<const uint8_t*>(nullptr), 0, 0);
  } else {
    launch_kernel_pdl(
        k_glimmer_attn_decode_tc_splitk<false, false>, grid, block, 0, stream,
        q, static_cast<const void*>(kv.global_bf16_ptr(0, layer_id)), kv.global_slot_stride_bytes(),
        d_slot_ids, d_pos_ids, 0,
        ws.d_part_m, ws.d_part_l, ws.d_part_o, B, ns, attn_scale,
        static_cast<const __nv_bfloat16*>(nullptr), 0,
        static_cast<__nv_bfloat16*>(nullptr), static_cast<__half*>(nullptr),
        static_cast<const float*>(nullptr), static_cast<const uint8_t*>(nullptr), 0, 0);
  }

  launch_kernel_pdl(
      k_glimmer_attn_reduce_gate, dim3(B, kHq), dim3(kHd), 0, stream,
      ws.d_part_m, ws.d_part_l, ws.d_part_o, gate, gate_stride, attn_out,
      B, ns,
      static_cast<const BF16TokenKV*>(nullptr), static_cast<BF16Block16KV*>(nullptr),
      static_cast<const int32_t*>(nullptr), 0, pre_f16_out);
}
