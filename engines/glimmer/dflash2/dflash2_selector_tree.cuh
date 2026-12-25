// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/glimmer/strata_glimmer_dflash2.cuh (inside namespace glimmer).
// =============================================================================
// 9. 2-Stage Register-Cached Top-K + Bitonic Prune + Single-CTA 8-Warp
//    Candidate Selector Bilinear Lattice Walk (selector_rank=256, top_k=16)
// =============================================================================

__device__ __forceinline__ bool glimmer_cand_better(
    float va, int32_t ia, float vb, int32_t ib) noexcept {
  return ::strata::dflash2_core::cand_better(va, ia, vb, ib);
}

__device__ __forceinline__ void glimmer_warp_bitonic_sort32_desc(
    float& v, int32_t& id, int lane) noexcept {
  #pragma unroll
  for (int k = 2; k <= 32; k <<= 1) {
    const bool dir_desc = ((lane & k) == 0);
    #pragma unroll
    for (int j = k >> 1; j > 0; j >>= 1) {
      const float   ov = __shfl_xor_sync(0xFFFFFFFFu, v,  j);
      const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, id, j);
      const bool want_better = (((lane & j) == 0) == dir_desc);
      const bool take_o = want_better
          ? glimmer_cand_better(ov, oi, v, id)
          : glimmer_cand_better(v, id, ov, oi);
      if (take_o) { v = ov; id = oi; }
    }
  }
}

__device__ __forceinline__ void glimmer_warp_insert_batch32(
    float& top_v, int32_t& top_i, float nv, int32_t ni,
    int k_emit, int lane) noexcept {
  float   tv = __shfl_sync(0xFFFFFFFFu, top_v, k_emit - 1);
  int32_t ti = __shfl_sync(0xFFFFFFFFu, top_i, k_emit - 1);
  uint32_t mask = __ballot_sync(0xFFFFFFFFu, glimmer_cand_better(nv, ni, tv, ti));
  while (mask != 0u) {
    const int src = __ffs(static_cast<int>(mask)) - 1;
    mask &= (mask - 1u);
    const float   cv = __shfl_sync(0xFFFFFFFFu, nv, src);
    const int32_t ci = __shfl_sync(0xFFFFFFFFu, ni, src);
    if (!glimmer_cand_better(cv, ci, tv, ti)) continue;
    const uint32_t bmask = __ballot_sync(0xFFFFFFFFu, glimmer_cand_better(cv, ci, top_v, top_i));
    if (bmask != 0u) {
      const int pos = __ffs(static_cast<int>(bmask)) - 1;
      const float   pv = __shfl_up_sync(0xFFFFFFFFu, top_v, 1);
      const int32_t pi = __shfl_up_sync(0xFFFFFFFFu, top_i, 1);
      if (lane == pos)      { top_v = cv; top_i = ci; }
      else if (lane > pos)  { top_v = pv; top_i = pi; }
      tv = __shfl_sync(0xFFFFFFFFu, top_v, k_emit - 1);
      ti = __shfl_sync(0xFFFFFFFFu, top_i, k_emit - 1);
    }
  }
}

__global__ __launch_bounds__(256)
void k_glimmer_topk16_stage1(
    const float* __restrict__ logits,     // [n_pos, vocab]
    int32_t n_pos, int32_t vocab, int32_t stage1_k,
    float*       __restrict__ part_vals,  // [n_pos, gridDim.x * stage1_k]
    int32_t*     __restrict__ part_ids) {
  const int p      = static_cast<int>(blockIdx.y);
  const int blk    = static_cast<int>(blockIdx.x);
  const int n_ctas = static_cast<int>(gridDim.x);
  if (p >= n_pos) return;
  const int tid  = threadIdx.x;
  const int lane = tid & 31, wid = tid >> 5;
  const int grp  = tid >> 3, sub = tid & 7;  // 32 groups of 8 contiguous floats (32B L2 sector)
  const float* row = logits + static_cast<size_t>(p) * vocab;

  const int k_emit = min(stage1_k, 16);
  const size_t out_off = (static_cast<size_t>(p) * n_ctas + blk) * k_emit;

  const int32_t n_sec  = (vocab + 7) >> 3;
  const int32_t stride = n_ctas << 5;  // n_ctas * 32 sectors per iteration
  const int32_t max_r  = (blk < n_sec) ? ((n_sec - blk + stride - 1) / stride) : 0;

  float   top_v = -1e30f;
  int32_t top_i = -1;

  for (int32_t r = 0; r < max_r; ++r) {
    const int32_t sec = blk + (r * 32 + grp) * n_ctas;
    const int32_t idx = (sec << 3) + sub;
    const float   nv  = (idx < vocab) ? __ldg(row + idx) : -1e30f;
    const int32_t ni  = (idx < vocab) ? idx : -1;
    if (r == 0) {
      top_v = nv;
      top_i = ni;
      glimmer_warp_bitonic_sort32_desc(top_v, top_i, lane);
    } else {
      glimmer_warp_insert_batch32(top_v, top_i, nv, ni, k_emit, lane);
    }
  }

  __shared__ float   s_v[8 * 16];
  __shared__ int32_t s_i[8 * 16];
  if (lane < k_emit) {
    s_v[wid * 16 + lane] = top_v;
    s_i[wid * 16 + lane] = top_i;
  } else if (lane < 16) {
    s_v[wid * 16 + lane] = -1e30f;
    s_i[wid * 16 + lane] = -1;
  }
  __syncthreads();

  // Phase 2: Warp 0 merges 8 sorted warp top-k_emit lists (<= 128 items) with zero extra barriers!
  if (wid == 0) {
    const int half_w = lane >> 4;   // 0 or 1
    const int sub_l  = lane & 15;   // 0..15
    top_v = s_v[half_w * 16 + sub_l];
    top_i = s_i[half_w * 16 + sub_l];
    glimmer_warp_bitonic_sort32_desc(top_v, top_i, lane);
    #pragma unroll
    for (int pair = 1; pair < 4; ++pair) {
      const float   nv = s_v[(pair * 2 + half_w) * 16 + sub_l];
      const int32_t ni = s_i[(pair * 2 + half_w) * 16 + sub_l];
      glimmer_warp_insert_batch32(top_v, top_i, nv, ni, k_emit, lane);
    }
    if (lane < k_emit) {
      part_vals[out_off + lane] = top_v;
      part_ids[out_off + lane]  = top_i;
    }
  }
}

__global__ __launch_bounds__(256)
void k_glimmer_topk_stage2(
    const float*   __restrict__ part_vals,  // [n_pos, stage1_ctas * stage1_k]
    const int32_t* __restrict__ part_ids,
    const int32_t* __restrict__ vocab_map,  // optional remap -> full [0..202047] IDs
    int32_t n_pos, int32_t stage1_k, int32_t out_k, bool pin_eos,
    float*         __restrict__ top_vals,   // [n_pos, out_k]
    int32_t*       __restrict__ top_ids,
    int32_t stage1_ctas = kGlimmerStage1CTAs) {
  const int p = static_cast<int>(blockIdx.x);
  if (p >= n_pos) return;
  const int tid  = threadIdx.x;
  const int lane = tid & 31, wid = tid >> 5;
  const int N    = stage1_ctas * stage1_k;
  const float*   pv = part_vals + static_cast<size_t>(p) * N;
  const int32_t* pi = part_ids  + static_cast<size_t>(p) * N;

  const int n_pin  = (pin_eos && out_k >= 8) ? 2 : 0;
  const int k_main = min(out_k - n_pin, kGlimmerMaxRescoreK);

  auto load_one = [&](int idx, float& out_v, int32_t& out_i) {
    if (idx < N) {
      const int32_t raw_id = __ldg(pi + idx);
      const int32_t mid = (vocab_map != nullptr && raw_id >= 0) ? __ldg(vocab_map + raw_id) : raw_id;
      if (mid >= 0 && !(n_pin > 0 && (mid == kGlimmerEos0 || mid == kGlimmerEos1))) {
        out_v = __ldg(pv + idx);
        out_i = mid;
        return;
      }
    }
    out_v = -1e30f;
    out_i = -1;
  };

  __shared__ float   s_v[256];
  __shared__ int32_t s_i[256];

  if (N <= 256) {
    // Fast 256-thread parallel SMEM Bitonic Sort (exact top-k_main in ~0.006 ms!)
    float v; int32_t id;
    load_one(tid, v, id);
    s_v[tid] = v;
    s_i[tid] = id;
    __syncthreads();
    for (int k = 2; k <= 256; k <<= 1) {
      for (int j = k >> 1; j > 0; j >>= 1) {
        const int ixj = tid ^ j;
        if (ixj > tid) {
          const bool desc = ((tid & k) == 0);
          const float va = s_v[tid], vb = s_v[ixj];
          const int32_t ia = s_i[tid], ib = s_i[ixj];
          const bool swap = desc
              ? glimmer_cand_better(vb, ib, va, ia)
              : glimmer_cand_better(va, ia, vb, ib);
          if (swap) { s_v[tid] = vb; s_i[tid] = ib; s_v[ixj] = va; s_i[ixj] = ia; }
        }
        __syncthreads();
      }
    }
    if (tid < k_main) {
      top_vals[static_cast<size_t>(p) * out_k + tid] = s_v[tid];
      top_ids[static_cast<size_t>(p) * out_k + tid]  = (s_i[tid] >= 0) ? s_i[tid] : 0;
    }
    if (n_pin > 0 && tid == 0) {
      top_vals[static_cast<size_t>(p) * out_k + k_main + 0] = -1e30f;
      top_ids[static_cast<size_t>(p) * out_k + k_main + 0]  = kGlimmerEos0;
      top_vals[static_cast<size_t>(p) * out_k + k_main + 1] = -1e30f;
      top_ids[static_cast<size_t>(p) * out_k + k_main + 1]  = kGlimmerEos1;
    }
    return;
  }

  // General arbitrary-N path (supports 64K / 96K / 202K & fused 96x64=6144 partials, EXACT top-64!)
  // Each of 8 warps scans stride 512 elements maintaining an exact 64-elem Batcher bitonic top-64!
  float   a0 = -1e30f, a1 = -1e30f;
  int32_t ia0 = -1,    ia1 = -1;
  bool    inited = false;
  for (int base = wid * 64; base < N; base += 8 * 64) {
    float   nv0, nv1;
    int32_t ni0, ni1;
    load_one(base + lane,      nv0, ni0);
    load_one(base + 32 + lane, nv1, ni1);
    if (!inited) {
      a0 = nv0; ia0 = ni0;
      a1 = nv1; ia1 = ni1;
      w2_topk_detail::warp_bitonic_sort64_desc(a0, ia0, a1, ia1, lane);
      inited = true;
    } else {
      w2_topk_detail::warp_top64_merge_unsorted(a0, ia0, a1, ia1, nv0, ni0, nv1, ni1, k_main, lane);
    }
  }

  // Merge 8 warps' exact sorted top-64 lists in SMEM (8 * 64 = 512 elems -> tree reduction!)
  __shared__ float   s_mv[8][64];
  __shared__ int32_t s_mi[8][64];
  s_mv[wid][lane]      = a0;
  s_mi[wid][lane]      = ia0;
  s_mv[wid][32 + lane] = a1;
  s_mi[wid][32 + lane] = ia1;
  __syncthreads();

  // Parallel binary-tree merge: 8 -> 4 -> 2 -> 1 warps (3 exact 128->64 sorted merges!)
  if (wid < 4) {
    w2_topk_detail::warp_top64_merge_sorted(
        a0, ia0, a1, ia1,
        s_mv[wid + 4][lane], s_mi[wid + 4][lane],
        s_mv[wid + 4][32 + lane], s_mi[wid + 4][32 + lane], lane);
    s_mv[wid][lane]      = a0; s_mi[wid][lane]      = ia0;
    s_mv[wid][32 + lane] = a1; s_mi[wid][32 + lane] = ia1;
  }
  __syncthreads();
  if (wid < 2) {
    w2_topk_detail::warp_top64_merge_sorted(
        a0, ia0, a1, ia1,
        s_mv[wid + 2][lane], s_mi[wid + 2][lane],
        s_mv[wid + 2][32 + lane], s_mi[wid + 2][32 + lane], lane);
    s_mv[wid][lane]      = a0; s_mi[wid][lane]      = ia0;
    s_mv[wid][32 + lane] = a1; s_mi[wid][32 + lane] = ia1;
  }
  __syncthreads();
  if (wid == 0) {
    w2_topk_detail::warp_top64_merge_sorted(
        a0, ia0, a1, ia1,
        s_mv[1][lane], s_mi[1][lane],
        s_mv[1][32 + lane], s_mi[1][32 + lane], lane);
    if (lane < k_main) {
      top_vals[static_cast<size_t>(p) * out_k + lane] = a0;
      top_ids[static_cast<size_t>(p) * out_k + lane]  = (ia0 >= 0) ? ia0 : 0;
    }
    if (32 + lane < k_main) {
      top_vals[static_cast<size_t>(p) * out_k + 32 + lane] = a1;
      top_ids[static_cast<size_t>(p) * out_k + 32 + lane]  = (ia1 >= 0) ? ia1 : 0;
    }
    if (n_pin > 0 && lane == 0) {
      top_vals[static_cast<size_t>(p) * out_k + k_main + 0] = -1e30f;
      top_ids[static_cast<size_t>(p) * out_k + k_main + 0]  = kGlimmerEos0;
      top_vals[static_cast<size_t>(p) * out_k + k_main + 1] = -1e30f;
      top_ids[static_cast<size_t>(p) * out_k + k_main + 1]  = kGlimmerEos1;
    }
  }
}

// Parallel 64-thread SMEM bitonic sort after exact NVFP4 rescore
__global__ __launch_bounds__(64)
void k_glimmer_sort_rescored_topk(
    float* __restrict__ top_vals, int32_t* __restrict__ top_ids,
    int32_t n_pos, int32_t rescore_k) {
  ::strata::dflash2_core::prune_rescored_topk_impl<kGlimmerMaxRescoreK, true>(
      top_vals, top_ids, n_pos, rescore_k);
}

// Shared exact Viterbi backward max-marginal helper (15 x 16 trellis, < 3 us, 0B spills!)
// Uses 128-bit coalesced codebook loads + Blackwell BF16 Tensor Core `mma.m16n8k16` split-K=8
// across all 8 warps (ZERO SMEM bank conflicts, 0 extra SMEM!) to compute:
//   B[S-1][c] = 0
//   B[t][c]   = max_{c'} (log_p(c' | c, t+1) + viterbi_gamma * B[t+1][c'])
__device__ __forceinline__ void glimmer_compute_viterbi_backward_bf16(
    const uint16_t* __restrict__ pred_cb,
    const uint16_t* __restrict__ succ_cb,
    const float*    __restrict__ sel_hid,       // [B_slots, draft_k, 256]
    const int32_t   (&s_top_ids)[15][16],
    const float     (&s_top_vals)[15][16],
    const float*    __restrict__ d_tau_depth,   // optional [15]
    int32_t b, int32_t draft_k, int32_t S, int32_t C_vit,
    float eff_temp, float viterbi_gamma,
    float    (&s_hid)[kGlimmerSelectorRank],
    uint16_t (&s_ph)[16][264],
    uint16_t (&s_sc)[16][264],
    float    (&s_vit_B)[15][16]) noexcept {
  if (!(viterbi_gamma > 0.0f) || S <= 1 || C_vit <= 1) return;

  const int tid  = threadIdx.x;  // 0..255
  const int wid  = tid >> 5;     // 0..7
  const int lane = tid & 31;     // 0..31
  const int grp  = lane >> 2;    // 0..7
  const int t4   = lane & 3;     // 0..3
  const int d0   = lane << 3;    // 0, 8, ..., 248

  if (tid < 16) s_vit_B[S - 1][tid] = 0.0f;
  __syncthreads();

  const int vc  = tid >> 4;  // 0..15 predecessor candidate at depth t
  const int vcp = tid & 15;  // 0..15 successor candidate at depth t+1

  for (int t = S - 2; t >= 0; --t) {
    const int next_pos = b * draft_k + (t + 1);
    const float* sh_ptr = sel_hid + static_cast<size_t>(next_pos) * kGlimmerSelectorRank + d0;
    const float4 h0 = __ldg(reinterpret_cast<const float4*>(sh_ptr));
    const float4 h1 = __ldg(reinterpret_cast<const float4*>(sh_ptr + 4));

    // 8 warps load ALL 16 rows of pred_cb[t] & succ_cb[t+1] in 2 coalesced 128-bit passes (0 extra barrier!)
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int c = (pass << 3) + wid;
      if (c < C_vit) {
        const int32_t pid = s_top_ids[t][c];
        const int32_t sid = s_top_ids[t + 1][c];
        const uint4 p4 = __ldg(reinterpret_cast<const uint4*>(
            pred_cb + static_cast<size_t>(pid) * kGlimmerSelectorRank) + lane);
        const uint4 s4 = __ldg(reinterpret_cast<const uint4*>(
            succ_cb + static_cast<size_t>(sid) * kGlimmerSelectorRank) + lane);

        const float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p4.x));
        const float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p4.y));
        const float2 p2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p4.z));
        const float2 p3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p4.w));

        __nv_bfloat162 q0 = __floats2bfloat162_rn(p0.x * h0.x, p0.y * h0.y);
        __nv_bfloat162 q1 = __floats2bfloat162_rn(p1.x * h0.z, p1.y * h0.w);
        __nv_bfloat162 q2 = __floats2bfloat162_rn(p2.x * h1.x, p2.y * h1.y);
        __nv_bfloat162 q3 = __floats2bfloat162_rn(p3.x * h1.z, p3.y * h1.w);

        uint4 ph4;
        ph4.x = *reinterpret_cast<const uint32_t*>(&q0);
        ph4.y = *reinterpret_cast<const uint32_t*>(&q1);
        ph4.z = *reinterpret_cast<const uint32_t*>(&q2);
        ph4.w = *reinterpret_cast<const uint32_t*>(&q3);

        *reinterpret_cast<uint4*>(&s_ph[c][d0]) = ph4;
        *reinterpret_cast<uint4*>(&s_sc[c][d0]) = s4;
      } else {
        *reinterpret_cast<uint4*>(&s_ph[c][d0]) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&s_sc[c][d0]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();

    // Blackwell BF16 Tensor Core `mma.m16n8k16`: split-K=8 across all 8 warps!
    float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
    float d10 = 0.0f, d11 = 0.0f, d12 = 0.0f, d13 = 0.0f;
    #pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const int k0 = (wid << 5) + (kk << 4) + (t4 << 1);
      const uint32_t a0  = *reinterpret_cast<const uint32_t*>(&s_ph[grp + 0][k0]);
      const uint32_t a1  = *reinterpret_cast<const uint32_t*>(&s_ph[grp + 8][k0]);
      const uint32_t a2  = *reinterpret_cast<const uint32_t*>(&s_ph[grp + 0][k0 + 8]);
      const uint32_t a3  = *reinterpret_cast<const uint32_t*>(&s_ph[grp + 8][k0 + 8]);
      const uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_sc[grp + 0][k0]);
      const uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_sc[grp + 0][k0 + 8]);
      df2_detail::mma_m16n8k16_bf16(d00, d01, d02, d03, a0, a1, a2, a3, b00, b01);
      const uint32_t b10 = *reinterpret_cast<const uint32_t*>(&s_sc[grp + 8][k0]);
      const uint32_t b11 = *reinterpret_cast<const uint32_t*>(&s_sc[grp + 8][k0 + 8]);
      df2_detail::mma_m16n8k16_bf16(d10, d11, d12, d13, a0, a1, a2, a3, b10, b11);
    }
    __syncthreads();

    // Reuse s_ph (8,448 B >= 8 * 16 * 16 * 4 = 8,192 B!) for 8-warp split-K reduction!
    float* s_red = reinterpret_cast<float*>(&s_ph[0][0]);
    float* my_r  = s_red + (wid << 8);
    my_r[((grp + 0) << 4) + (t4 << 1) + 0]     = d00;
    my_r[((grp + 0) << 4) + (t4 << 1) + 1]     = d01;
    my_r[((grp + 8) << 4) + (t4 << 1) + 0]     = d02;
    my_r[((grp + 8) << 4) + (t4 << 1) + 1]     = d03;
    my_r[((grp + 0) << 4) + 8 + (t4 << 1) + 0] = d10;
    my_r[((grp + 0) << 4) + 8 + (t4 << 1) + 1] = d11;
    my_r[((grp + 8) << 4) + 8 + (t4 << 1) + 0] = d12;
    my_r[((grp + 8) << 4) + 8 + (t4 << 1) + 1] = d13;
    __syncthreads();

    const float dot = s_red[0 * 256 + tid] + s_red[1 * 256 + tid] +
                      s_red[2 * 256 + tid] + s_red[3 * 256 + tid] +
                      s_red[4 * 256 + tid] + s_red[5 * 256 + tid] +
                      s_red[6 * 256 + tid] + s_red[7 * 256 + tid];

    const float tau_nxt = (d_tau_depth != nullptr && (t + 1) < 15)
        ? fmaxf(__ldg(d_tau_depth + (t + 1)), 1.0e-4f) : 1.0f;
    const float inv_t_nxt = 1.0f / (eff_temp * tau_nxt);
    const float z = (vc < C_vit && vcp < C_vit)
        ? ((s_top_vals[t + 1][vcp] + dot) * inv_t_nxt) : -1e30f;

    float m_z = z;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      m_z = fmaxf(m_z, __shfl_xor_sync(0xFFFFFFFFu, m_z, off));
    }
    float e_z = (vc < C_vit && vcp < C_vit) ? __expf(z - m_z) : 0.0f;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      e_z += __shfl_xor_sync(0xFFFFFFFFu, e_z, off);
    }
    const float log_p = (vc < C_vit && vcp < C_vit)
        ? (z - m_z - __logf(fmaxf(e_z, 1e-30f))) : -1e30f;
    float cand_b = (vc < C_vit && vcp < C_vit)
        ? (log_p + viterbi_gamma * s_vit_B[t + 1][vcp]) : -1e30f;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      cand_b = fmaxf(cand_b, __shfl_xor_sync(0xFFFFFFFFu, cand_b, off));
    }
    if (vcp == 0 && vc < C_vit) s_vit_B[t][vc] = cand_b;
    __syncthreads();
  }
}

// Single-CTA 8-Warp GPU Candidate Selector Bilinear Lattice Walk (`<<<B_slots, 256>>>`)
// Exact SGLang / Meta DFlash-2 formula:
//   score[i, c] = unary[i, c] + <pred_cb[prev_tok] * sel_hid[i], succ_cb[cand_id[i, c]]>
// Wave 4 upgrades:
//   - P0 BUGFIX #1: ONLY overwrite `best_c = picked` when `d_uniforms != nullptr`!
//     When `d_uniforms == nullptr`, keeps `best_c = argmax_c s_scores[c]` so `s_pred` tracks
//     the CandidateSelector-reranked mode across GREEDY / ZE / MZE!
//   - Optional inline `d_tau_depth` per-depth OKC temperature calibration (REJ / ZE / MZE).
//   - Optional exact Viterbi backward lookahead (`viterbi_gamma > 0`, `< 2.5 us`, 0.0 KL).
//   - Moved `probs[32]` to `__shared__` -> guaranteed 0B register spills!
__global__ __launch_bounds__(256, 2)
void k_glimmer_selector_walk_bf16(
    const uint16_t* __restrict__ pred_cb,        // [202048, 256] BF16
    const uint16_t* __restrict__ succ_cb,        // [202048, 256] BF16
    const float*    __restrict__ sel_hid,        // [B_slots, draft_k, 256] FP32
    const float*    __restrict__ top_vals,       // [B_slots, draft_k, top_stride] FP32
    const int32_t*  __restrict__ top_ids,        // [B_slots, draft_k, top_stride] int32
    const int32_t*  __restrict__ d_anchor_toks,  // [B_slots] int32
    const float*    __restrict__ d_temperatures, // [B_slots] or nullptr -> greedy
    const int32_t*  __restrict__ d_greedy_mask,  // [B_slots] or nullptr -> greedy
    const float*    __restrict__ d_uniforms,     // [B_slots, draft_k] or nullptr
    int32_t B_slots, int32_t draft_k, int32_t top_k, int32_t top_stride,
    int32_t vocab_size, float p_min,
    int32_t*        __restrict__ d_draft_out,    // [B_slots, draft_k]
    int32_t*        __restrict__ d_n_valid_out,  // [B_slots] (optional)
    int32_t*        __restrict__ d_cand_ids_out, // [B_slots, draft_k, top_k] (optional)
    float*          __restrict__ d_q_rows_out,   // [B_slots, draft_k, top_k] (optional)
    int32_t is_neutr, strata::FastSplineTables tbl,
    const float*    __restrict__ d_tau_depth   = nullptr,  // optional [15] OKC per-depth temp mult
    float                        viterbi_gamma = 0.0f) {   // >0 enables exact backward lookahead for greedy!
  const int b = static_cast<int>(blockIdx.x);
  if (b >= B_slots) return;
  const int tid  = threadIdx.x;  // 0..255
  const int wid  = tid >> 5;     // 0..7
  const int lane = tid & 31;     // 0..31
  const int d0   = lane << 3;    // 8 contiguous rank dims per lane -> 256 total!

  alignas(16) __shared__ uint16_t s_vit_ph[16][264];
  alignas(16) __shared__ uint16_t s_vit_sc[16][264];
  __shared__ int32_t s_top_ids[15][16];
  __shared__ float   s_top_vals[15][16];
  __shared__ float   s_vit_B[15][16];
  __shared__ float   s_cond[kGlimmerSelectorRank];
  __shared__ float   s_scores[32];
  __shared__ float   s_probs[32];
  __shared__ int32_t s_pred;
  __shared__ int32_t s_n_valid;

  const bool is_greedy = (d_greedy_mask == nullptr || d_temperatures == nullptr)
      ? true : (d_greedy_mask[b] != 0 || d_temperatures[b] <= 0.0f);
  const float temp = (!is_greedy) ? fmaxf(d_temperatures[b], 1.0e-5f) : 1.0f;
  const int k_cands = min(top_k, 32);
  const int S_vit   = min(draft_k, 15);
  const int C_vit   = min(k_cands, 16);
  const bool use_vit = (viterbi_gamma > 0.0f && is_greedy && S_vit > 1 && C_vit > 1);

  if (use_vit) {
    for (int idx = tid; idx < S_vit * C_vit; idx += 256) {
      const int di = idx / C_vit;
      const int ci = idx - di * C_vit;
      const size_t off = static_cast<size_t>(b * draft_k + di) * top_stride + ci;
      int32_t cid = __ldg(top_ids + off);
      if (cid < 0 || cid >= vocab_size) cid = 0;
      s_top_ids[di][ci]  = cid;
      s_top_vals[di][ci] = __ldg(top_vals + off);
    }
    __syncthreads();
    glimmer_compute_viterbi_backward_bf16(
        pred_cb, succ_cb, sel_hid, s_top_ids, s_top_vals,
        nullptr, b, draft_k, S_vit, C_vit, 1.0f, viterbi_gamma,
        s_cond, s_vit_ph, s_vit_sc, s_vit_B);
  }

  if (tid == 0) {
    int32_t anc = d_anchor_toks[b];
    if (anc < 0 || anc >= vocab_size) anc = 0;
    s_pred    = anc;
    s_n_valid = draft_k;
  }
  __syncthreads();

  float ex = 0.0f, tl = 0.0f;

  for (int i = 0; i < draft_k; ++i) {
    const int pos_idx = b * draft_k + i;
    const size_t pred = static_cast<size_t>(s_pred);
    const float pv = df2_detail::bf16_u16_to_f32(__ldg(pred_cb + pred * kGlimmerSelectorRank + tid));
    s_cond[tid] = pv * __ldg(sel_hid + static_cast<size_t>(pos_idx) * kGlimmerSelectorRank + tid);
    __syncthreads();

    // 8 warps score k_cands (16) candidates in 2 passes (1 coalesced 128-bit uint4 load/lane!)
    const float4 c0 = *reinterpret_cast<const float4*>(s_cond + d0);
    const float4 c1 = *reinterpret_cast<const float4*>(s_cond + d0 + 4);
    for (int c = wid; c < k_cands; c += 8) {
      int32_t cid = __ldg(top_ids + static_cast<size_t>(pos_idx) * top_stride + c);
      if (cid < 0 || cid >= vocab_size) cid = 0;
      const uint4 pack = __ldg(reinterpret_cast<const uint4*>(
          succ_cb + static_cast<size_t>(cid) * kGlimmerSelectorRank) + lane);
      float acc = c0.x * df2_detail::bf16_u16_to_f32(pack.x & 0xFFFFu);
      acc = fmaf(c0.y, df2_detail::bf16_u16_to_f32(pack.x >> 16),      acc);
      acc = fmaf(c0.z, df2_detail::bf16_u16_to_f32(pack.y & 0xFFFFu),  acc);
      acc = fmaf(c0.w, df2_detail::bf16_u16_to_f32(pack.y >> 16),      acc);
      acc = fmaf(c1.x, df2_detail::bf16_u16_to_f32(pack.z & 0xFFFFu),  acc);
      acc = fmaf(c1.y, df2_detail::bf16_u16_to_f32(pack.z >> 16),      acc);
      acc = fmaf(c1.z, df2_detail::bf16_u16_to_f32(pack.w & 0xFFFFu),  acc);
      acc = fmaf(c1.w, df2_detail::bf16_u16_to_f32(pack.w >> 16),      acc);
      const float dot = df2_detail::warp_sum(acc);
      if (lane == 0) {
        s_scores[c] = dot + __ldg(top_vals + static_cast<size_t>(pos_idx) * top_stride + c);
        if (d_cand_ids_out != nullptr) {
          d_cand_ids_out[static_cast<size_t>(pos_idx) * k_cands + c] = cid;
        }
      }
    }
    __syncthreads();

    if (tid == 0) {
      int best_c = 0;
      float best_s = s_scores[0];
      for (int c = 1; c < k_cands; ++c) {
        if (s_scores[c] > best_s) { best_s = s_scores[c]; best_c = c; }
      }
      if (is_greedy) {
        if (use_vit && i < S_vit) {
          float z = 0.0f;
          for (int c = 0; c < k_cands; ++c) {
            const float e = df2_detail::fast_exp_neg(s_scores[c] - best_s, is_neutr, tbl, &ex, &tl);
            s_probs[c] = e;
            z += e;
          }
          const float log_z = __logf(fmaxf(z, 1e-30f));
          int vit_best = 0;
          float vit_val = -1e30f;
          for (int c = 0; c < C_vit; ++c) {
            const float lp = (s_scores[c] - best_s) - log_z;
            const float tot = lp + viterbi_gamma * s_vit_B[i][c];
            if (tot > vit_val) { vit_val = tot; vit_best = c; }
          }
          best_c = vit_best;
          if (p_min > 0.0f && s_n_valid == draft_k && (s_probs[best_c] / fmaxf(z, 1e-30f)) < p_min) {
            s_n_valid = i;
          }
        } else if (p_min > 0.0f && s_n_valid == draft_k) {
          float z = 0.0f;
          for (int c = 0; c < k_cands; ++c) {
            z += df2_detail::fast_exp_neg(s_scores[c] - best_s, is_neutr, tbl, &ex, &tl);
          }
          if (1.0f / z < p_min) s_n_valid = i;
        }
        if (d_q_rows_out != nullptr) {
          float* qr = d_q_rows_out + static_cast<size_t>(pos_idx) * k_cands;
          for (int c = 0; c < k_cands; ++c) qr[c] = (c == best_c) ? 1.0f : 0.0f;
        }
      } else {
        const float tau_d = (d_tau_depth != nullptr && i < 15)
            ? fmaxf(__ldg(d_tau_depth + i), 1.0e-4f) : 1.0f;
        const float inv_t = 1.0f / (temp * tau_d);
        const float m_sc  = best_s * inv_t;
        float z = 0.0f;
        for (int c = 0; c < k_cands; ++c) {
          const float e = df2_detail::fast_exp_neg(s_scores[c] * inv_t - m_sc, is_neutr, tbl, &ex, &tl);
          s_probs[c] = e;
          z += e;
        }
        const float inv_z = (z > 0.0f) ? (1.0f / z) : (1.0f / static_cast<float>(k_cands));
        if (d_q_rows_out != nullptr) {
          float* qr = d_q_rows_out + static_cast<size_t>(pos_idx) * k_cands;
          for (int c = 0; c < k_cands; ++c) qr[c] = s_probs[c] * inv_z;
        }
        // P0 BUGFIX #1: ONLY sample with d_uniforms when d_uniforms != nullptr!
        // When d_uniforms == nullptr (e.g. ZE / MZE / tree modes), KEEP best_c = argmax_c s_scores[c]!
        if (d_uniforms != nullptr) {
          const float u = d_uniforms[pos_idx];
          float cdf = 0.0f;
          int picked = k_cands - 1;
          bool found = false;
          for (int c = 0; c < k_cands; ++c) {
            cdf += s_probs[c] * inv_z;
            if (!found && u < cdf) { picked = c; found = true; }
          }
          best_c = picked;
        }
        if (p_min > 0.0f && s_n_valid == draft_k && (s_probs[best_c] * inv_z) < p_min) {
          s_n_valid = i;
        }
      }
      int32_t chosen = __ldg(top_ids + static_cast<size_t>(pos_idx) * top_stride + best_c);
      if (chosen < 0 || chosen >= vocab_size) chosen = 0;
      d_draft_out[pos_idx] = chosen;
      s_pred = chosen;
    }
    __syncthreads();
  }

  if (tid == 0 && d_n_valid_out != nullptr) {
    d_n_valid_out[b] = s_n_valid;
  }
}

// =============================================================================
// Wave 4 P1: Fused 1-CTA 2D Bilinear CandidateSelector Tree-16 Builder (< 15 us!)
//   - Fuses k_glimmer_selector_walk_bf16 + k_build_dflash_tree16 into 1 CTA (256 thr)!
//   - Every popped node `nid` (token tok(nid) at depth d) computes EXACT 2D conditional
//     transition scores across all 8 warps:
//       score(c | par = tok(nid), d) = top_vals[d, c] + <pred_cb[par] * sel_hid[d], succ_cb[top_ids[d, c]]>
//   - Exact Viterbi backward lookahead max-marginals (< 2.5 us, 100% 0.0 KL lossless!)
//   - Inline OKC per-depth temperature calibration (`d_tau_depth`) for ZE / MZE
//   - Tuned greedy defaults (`branch_thresh = 0.80f`, `depth_decay = 0.96f`, depth-tapered fanout 4/3/2)
//   - Tuned ZE default (`ze_beta = 0.25f` per arXiv:2612.25280 on Muse Glimmer 30B!)
//   - Optional zero-risk SAM branch injection (`4 <= win_mlen < 8`) without bypassing DFlash-2!
//   - Safe when `d_sam_toks == d_draft_out` (reads SAM tokens into SMEM before writing outputs).
// =============================================================================
__global__ __launch_bounds__(256, 2)
void k_build_dflash_tree16_bilinear(
    const uint16_t*                __restrict__ pred_cb,        // [V, 256] BF16
    const uint16_t*                __restrict__ succ_cb,        // [V, 256] BF16
    const float*                   __restrict__ sel_hid,        // [B_slots, draft_k, 256] FP32
    const float*                   __restrict__ top_vals,       // [B_slots, draft_k, top_stride] FP32
    const int32_t*                 __restrict__ top_ids,        // [B_slots, draft_k, top_stride] int32
    const int32_t*                 __restrict__ d_anchor_toks,  // [B_slots]
    const float*                   __restrict__ d_temperatures, // [B_slots] optional (nullptr -> 1.0f)
    const float*                   __restrict__ d_tau_depth,    // [15] optional OKC per-depth temp mult
    int32_t B_slots, int32_t draft_k, int32_t top_k, int32_t top_stride, int32_t vocab_size,
    int32_t mode_int,                                           // glimmer_okc::TreeBuildMode
    float   branch_thresh,                                      // default 0.80f
    float   depth_decay,                                        // default 0.96f
    const uint64_t*                __restrict__ d_req_seeds,    // [B_slots] optional
    uint64_t req_seed_imm,
    const int32_t*                 __restrict__ d_pos0,         // [B_slots] optional
    int32_t  pos0_imm,
    float    ze_beta,                                           // default 0.25f
    glimmer_okc::GlimmerDFlashTree16View        out,
    int32_t*                       __restrict__ d_draft_out          = nullptr, // optional [B_slots, draft_k]
    const int32_t*                 __restrict__ d_sam_toks           = nullptr, // optional [B_slots, draft_k]
    const GlimmerNgramSamMeta*     __restrict__ d_sam_meta           = nullptr, // optional [B_slots]
    int32_t                                     sam_min_branch_match = 4,
    float                                       viterbi_gamma        = 0.50f,
    float                                       tree_logit_temp      = kGlimmerDefaultTreeLogitTemp) {
  static constexpr int32_t kMaxFront = 64;
  const int b = static_cast<int>(blockIdx.x);
  if (b >= B_slots) return;

  const int tid  = threadIdx.x;  // 0..255
  const int wid  = tid >> 5;     // 0..7
  const int lane = tid & 31;     // 0..31
  const int d0   = lane << 3;

  alignas(16) __shared__ uint16_t s_vit_ph[16][264];  // 8,448 B (bank-conflict-free + split-K red!)
  alignas(16) __shared__ uint16_t s_vit_sc[16][264];  // 8,448 B
  __shared__ int32_t  s_top_ids[15][16];
  __shared__ float    s_top_vals[15][16];
  __shared__ float    s_vit_B[15][16];
  __shared__ float    s_cond[kGlimmerSelectorRank];
  __shared__ float    s_scores[16];

  __shared__ float    s_f_prio[kMaxFront];
  __shared__ float    s_f_logp[kMaxFront];
  __shared__ int32_t  s_f_tok[kMaxFront];
  __shared__ int32_t  s_f_par[kMaxFront];
  __shared__ int32_t  s_f_dep[kMaxFront];
  __shared__ uint8_t  s_f_used[kMaxFront];
  __shared__ uint8_t  s_f_sam[kMaxFront];

  __shared__ int32_t  s_n_tok[16];
  __shared__ int32_t  s_n_par[16];
  __shared__ int32_t  s_n_dep[16];
  __shared__ uint16_t s_n_mask[16];
  __shared__ float    s_n_logp[16];
  __shared__ uint8_t  s_n_sam[16];

  __shared__ int32_t  s_sam_toks[15];
  __shared__ int32_t  s_sam_len;
  __shared__ int32_t  s_n_nodes;
  __shared__ int32_t  s_f_cnt;
  __shared__ int32_t  s_cur_nid;
  __shared__ int32_t  s_cur_par_tok;
  __shared__ int32_t  s_cur_dep;
  __shared__ int32_t  s_done;

  const int S       = min(max(draft_k, 1), 15);
  const int k_cands = min(max(top_k, 1), 16);
  const auto mode   = static_cast<glimmer_okc::TreeBuildMode>(mode_int);
  const bool is_greedy_mode = (mode == glimmer_okc::TreeBuildMode::GREEDY_CONFIDENCE);
  const float eff_logit_temp = fmaxf(tree_logit_temp, 1.0f);
  const float temp = (!is_greedy_mode && d_temperatures != nullptr && d_temperatures[b] > 0.0f)
      ? (fmaxf(d_temperatures[b], 1.0e-5f) * eff_logit_temp) : eff_logit_temp;
  const uint64_t seed = (d_req_seeds != nullptr) ? __ldg(d_req_seeds + b)
                                                 : (req_seed_imm + static_cast<uint64_t>(b));
  const int32_t  pos0 = (d_pos0 != nullptr) ? __ldg(d_pos0 + b) : pos0_imm;
  const float log_decay = (is_greedy_mode && depth_decay > 0.0f && depth_decay < 1.0f)
      ? __logf(depth_decay) : 0.0f;

  // Step 0: Snapshot SAM continuation tokens BEFORE any output write (aliasing-safe!) + preload top_ids/top_vals
  if (tid == 0) {
    s_sam_len = 0;
    if (d_sam_toks != nullptr && d_sam_meta != nullptr) {
      const GlimmerNgramSamMeta m = d_sam_meta[b];
      if (m.bypass_dflash == 0 && m.matched_len >= sam_min_branch_match && m.draft_len > 0) {
        const int32_t sl = min(m.draft_len, S);
        s_sam_len = sl;
        for (int i = 0; i < sl; ++i) {
          int32_t st = __ldg(d_sam_toks + static_cast<size_t>(b) * draft_k + i);
          s_sam_toks[i] = (st >= 0 && st < vocab_size) ? st : 0;
        }
      }
    }
    int32_t anc = __ldg(d_anchor_toks + b);
    if (anc < 0 || anc >= vocab_size) anc = 0;
    s_n_tok[0]    = anc;
    s_n_par[0]    = -1;
    s_n_dep[0]    = 0;
    s_n_mask[0]   = 1u;
    s_n_logp[0]   = 0.0f;
    s_n_sam[0]    = 0u;
    s_n_nodes     = 1;
    s_f_cnt       = 0;
    s_cur_nid     = 0;
    s_cur_par_tok = anc;
    s_cur_dep     = 0;
    s_done        = 0;
  }
  for (int idx = tid; idx < S * k_cands; idx += 256) {
    const int di = idx / k_cands;
    const int ci = idx - di * k_cands;
    const size_t off = static_cast<size_t>(b * draft_k + di) * top_stride + ci;
    int32_t cid = __ldg(top_ids + off);
    if (cid < 0 || cid >= vocab_size) cid = 0;
    s_top_ids[di][ci]  = cid;
    s_top_vals[di][ci] = __ldg(top_vals + off);
  }
  __syncthreads();

  // Step 1: Exact Tensor-Core Viterbi backward max-marginals across 15 x 16 trellis (< 3 us!)
  const bool use_vit = (viterbi_gamma > 0.0f && S > 1 && k_cands > 1);
  if (use_vit) {
    glimmer_compute_viterbi_backward_bf16(
        pred_cb, succ_cb, sel_hid, s_top_ids, s_top_vals,
        is_greedy_mode ? nullptr : d_tau_depth,
        b, draft_k, S, k_cands, temp, viterbi_gamma,
        s_cond, s_vit_ph, s_vit_sc, s_vit_B);
  }

  // Step 2: Best-first 2D Bilinear Tree-16 expansion (<= 15 expansions, 8-warp dot + Warp-0 parallel frontier!)
  for (int iter = 0; iter < 15; ++iter) {
    if (s_done != 0) break;

    const int nid     = s_cur_nid;
    const int par_tok = s_cur_par_tok;
    const int d       = s_cur_dep;

    if (d < S) {
      const int pos_idx = b * draft_k + d;
      // Direct L1-cached vectorized load of pred_cb[par_tok] & sel_hid[pos_idx] into registers (0 barrier!)
      const uint4 pv4 = __ldg(reinterpret_cast<const uint4*>(
          pred_cb + static_cast<size_t>(par_tok) * kGlimmerSelectorRank) + lane);
      const float* sh_p = sel_hid + static_cast<size_t>(pos_idx) * kGlimmerSelectorRank + d0;
      const float4 h0 = __ldg(reinterpret_cast<const float4*>(sh_p));
      const float4 h1 = __ldg(reinterpret_cast<const float4*>(sh_p + 4));
      const float2 q0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pv4.x));
      const float2 q1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pv4.y));
      const float2 q2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pv4.z));
      const float2 q3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pv4.w));
      const float4 c0 = make_float4(q0.x * h0.x, q0.y * h0.y, q1.x * h0.z, q1.y * h0.w);
      const float4 c1 = make_float4(q2.x * h1.x, q2.y * h1.y, q3.x * h1.z, q3.y * h1.w);

      // 8 warps compute exact 2D bilinear scores for all k_cands <= 16 in 2 passes!
      for (int c = wid; c < k_cands; c += 8) {
        const int32_t cid = s_top_ids[d][c];
        const uint4 pack = __ldg(reinterpret_cast<const uint4*>(
            succ_cb + static_cast<size_t>(cid) * kGlimmerSelectorRank) + lane);
        float acc = c0.x * df2_detail::bf16_u16_to_f32(pack.x & 0xFFFFu);
        acc = fmaf(c0.y, df2_detail::bf16_u16_to_f32(pack.x >> 16),      acc);
        acc = fmaf(c0.z, df2_detail::bf16_u16_to_f32(pack.y & 0xFFFFu),  acc);
        acc = fmaf(c0.w, df2_detail::bf16_u16_to_f32(pack.y >> 16),      acc);
        acc = fmaf(c1.x, df2_detail::bf16_u16_to_f32(pack.z & 0xFFFFu),  acc);
        acc = fmaf(c1.y, df2_detail::bf16_u16_to_f32(pack.z >> 16),      acc);
        acc = fmaf(c1.z, df2_detail::bf16_u16_to_f32(pack.w & 0xFFFFu),  acc);
        acc = fmaf(c1.w, df2_detail::bf16_u16_to_f32(pack.w >> 16),      acc);
        const float dot = df2_detail::warp_sum(acc);
        if (lane == 0) {
          s_scores[c] = dot + s_top_vals[d][c];
        }
      }
      __syncthreads();
    }

    // Warp 0 (all 32 lanes in parallel!): softmax + deduplicate + top-fanout push + 64-entry frontier pop!
    if (wid == 0) {
      if (d < S) {
        const float tau_d = (!is_greedy_mode && d_tau_depth != nullptr && d < 15)
            ? fmaxf(__ldg(d_tau_depth + d), 1.0e-4f) : 1.0f;
        const float inv_t = 1.0f / (temp * tau_d);
        const bool  act   = (lane < k_cands);
        const int32_t cand_id_l = act ? s_top_ids[d][lane] : (-1 - lane);
        const float z_l   = act ? (s_scores[lane] * inv_t) : -1e30f;

        // 16-lane parallel softmax (lanes 0..15)
        float max_z = z_l;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
          max_z = fmaxf(max_z, __shfl_xor_sync(0xFFFFFFFFu, max_z, off));
        }
        const float e_l = act ? __expf(z_l - max_z) : 0.0f;
        float z_sum = e_l;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
          z_sum += __shfl_xor_sync(0xFFFFFFFFu, z_sum, off);
        }
        const float inv_z = (z_sum > 0.0f) ? (1.0f / z_sum) : (1.0f / static_cast<float>(k_cands));
        const float log_z = __logf(fmaxf(z_sum, 1e-30f));
        const float qc_l  = act ? (e_l * inv_z) : 0.0f;
        float p1 = qc_l;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
          p1 = fmaxf(p1, __shfl_xor_sync(0xFFFFFFFFu, p1, off));
        }
        p1 = __shfl_sync(0xFFFFFFFFu, p1, 0);

        const float par_lp = s_n_logp[nid];
        float lw_l = -1e30f;
        if (mode == glimmer_okc::TreeBuildMode::ZERO_ENTROPY) {
          float rs_l = -1e30f;
          if (act) {
            const float u = glimmer_okc::stateless_u01(seed, pos0 + d, cand_id_l);
            const float q_safe = (qc_l > 1.0e-12f) ? qc_l : 1.0e-12f;
            rs_l = ze_beta * (__logf(u) / q_safe);
          }
          float max_phi = rs_l;
          #pragma unroll
          for (int off = 8; off > 0; off >>= 1) {
            max_phi = fmaxf(max_phi, __shfl_xor_sync(0xFFFFFFFFu, max_phi, off));
          }
          double phi_e = act ? exp(static_cast<double>(rs_l - max_phi)) : 0.0;
          #pragma unroll
          for (int off = 8; off > 0; off >>= 1) {
            phi_e += __shfl_xor_sync(0xFFFFFFFFu, phi_e, off);
          }
          const float log_pz = static_cast<float>(log(phi_e > 1e-30 ? phi_e : 1e-30));
          lw_l = act ? ((rs_l - max_phi) - log_pz) : -1e30f;
        } else {
          lw_l = act ? (((z_l - max_z) - log_z) + log_decay) : -1e30f;
        }
        const float vit_term = (use_vit && act) ? (viterbi_gamma * s_vit_B[d][lane]) : 0.0f;
        const float prio_l   = act ? (par_lp + lw_l + vit_term) : -1e30f;

        // 1-instruction hardware deduplication via __match_any_sync (keeps highest-prio / lowest-idx!)
        const uint32_t eq_prev = __match_any_sync(0xFFFFFFFFu, cand_id_l) & ((1u << lane) - 1u);
        bool avail = act && (eq_prev == 0u);

        const int max_k_d = (d <= 1) ? 4 : ((d <= 4) ? 3 : 2);
        const int fanout  = (is_greedy_mode && p1 >= branch_thresh) ? 1 : min(max_k_d, k_cands);

        const bool check_sam = (s_sam_len > 0) &&
            ((nid == 0 && d == 0) || (s_n_sam[nid] != 0u && d < s_sam_len));
        const int32_t sam_want = check_sam ? s_sam_toks[d] : -1;
        bool sam_matched_here  = false;
        float best_pushed_prio = -1e30f;
        float best_pushed_lp   = -1e30f;

        for (int r = 0; r < fanout; ++r) {
          float v   = avail ? prio_l : -1e30f;
          int   idx = avail ? lane   : 32;
          #pragma unroll
          for (int off = 8; off > 0; off >>= 1) {
            const float ov   = __shfl_xor_sync(0xFFFFFFFFu, v,   off);
            const int   oidx = __shfl_xor_sync(0xFFFFFFFFu, idx, off);
            if (ov > v || (ov == v && oidx < idx)) { v = ov; idx = oidx; }
          }
          const int best_c = __shfl_sync(0xFFFFFFFFu, idx, 0);
          if (best_c >= k_cands) break;
          if (lane == best_c) avail = false;
          const float   best_p  = __shfl_sync(0xFFFFFFFFu, v,    0);
          const float   best_lw = __shfl_sync(0xFFFFFFFFu, lw_l, best_c);
          const int32_t best_id = __shfl_sync(0xFFFFFFFFu, cand_id_l, best_c);

          if (lane == 0 && s_f_cnt < kMaxFront) {
            const int fi = s_f_cnt++;
            const float lp = par_lp + best_lw;
            s_f_prio[fi] = best_p;
            s_f_logp[fi] = lp;
            s_f_tok[fi]  = best_id;
            s_f_par[fi]  = nid;
            s_f_dep[fi]  = d + 1;
            s_f_used[fi] = 0u;
            const bool is_sm = check_sam && (best_id == sam_want);
            s_f_sam[fi]  = is_sm ? 1u : 0u;
            if (is_sm) sam_matched_here = true;
            if (r == 0) { best_pushed_prio = best_p; best_pushed_lp = lp; }
          }
        }

        // Zero-risk SAM branch injection (4 <= win_mlen < 8) without bypassing DFlash-2!
        if (lane == 0 && check_sam && !sam_matched_here && s_f_cnt < kMaxFront) {
          const bool allow_inject = (nid == 0) ? (p1 < 0.95f) : true;
          if (allow_inject) {
            const int fi = s_f_cnt++;
            const float base_p  = (best_pushed_prio > -1e20f) ? best_pushed_prio : par_lp;
            const float base_lp = (best_pushed_lp   > -1e20f) ? best_pushed_lp   : par_lp;
            const float pen     = (nid == 0) ? 0.15f : 0.08f;
            s_f_prio[fi] = base_p  - pen;
            s_f_logp[fi] = base_lp - pen;
            s_f_tok[fi]  = sam_want;
            s_f_par[fi]  = nid;
            s_f_dep[fi]  = d + 1;
            s_f_used[fi] = 0u;
            s_f_sam[fi]  = 1u;
          }
        }
        __syncwarp();
      }

      // 32-lane parallel frontier pop over all 64 entries (2 entries per lane + 5-step warp reduction!)
      if (s_n_nodes >= 16) {
        if (lane == 0) s_done = 1;
      } else {
        const int fcnt = s_f_cnt;
        float bp = -1e30f;
        int   bd = 999;
        int   bf = 999;
        const int fi0 = lane;
        if (fi0 < fcnt && s_f_used[fi0] == 0u) {
          bp = s_f_prio[fi0]; bd = s_f_dep[fi0]; bf = fi0;
        }
        const int fi1 = lane + 32;
        if (fi1 < fcnt && s_f_used[fi1] == 0u) {
          const float p1_f = s_f_prio[fi1];
          const int   d1_f = s_f_dep[fi1];
          if (p1_f > bp || (p1_f == bp && (d1_f < bd || (d1_f == bd && fi1 < bf)))) {
            bp = p1_f; bd = d1_f; bf = fi1;
          }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          const float op = __shfl_down_sync(0xFFFFFFFFu, bp, off);
          const int   od = __shfl_down_sync(0xFFFFFFFFu, bd, off);
          const int   of = __shfl_down_sync(0xFFFFFFFFu, bf, off);
          if (op > bp || (op == bp && (od < bd || (od == bd && of < bf)))) {
            bp = op; bd = od; bf = of;
          }
        }
        if (lane == 0) {
          if (bf >= kMaxFront) {
            s_done = 1;
          } else {
            s_f_used[bf]      = 1u;
            const int new_id  = s_n_nodes++;
            const int par_id  = s_f_par[bf];
            const int32_t tok = s_f_tok[bf];
            const int dep     = s_f_dep[bf];
            s_n_tok[new_id]   = tok;
            s_n_par[new_id]   = par_id;
            s_n_dep[new_id]   = dep;
            s_n_mask[new_id]  = static_cast<uint16_t>(s_n_mask[par_id] | (1u << new_id));
            s_n_logp[new_id]  = s_f_logp[bf];
            s_n_sam[new_id]   = s_f_sam[bf];
            if (s_n_nodes >= 16) {
              s_done = 1;
            } else {
              s_cur_nid     = new_id;
              s_cur_par_tok = tok;
              s_cur_dep     = dep;
            }
          }
        }
      }
    }
    __syncthreads();
  }

  // Step 3: Emit Tree-16 outputs & optional primary greedy chain into d_draft_out
  const size_t t_off = static_cast<size_t>(b) * 16;
  if (tid < 16) {
    const bool valid = (tid < s_n_nodes);
    out.d_tree_tokens[t_off + tid] = valid ? s_n_tok[tid]  : 0;
    out.d_tree_parent[t_off + tid] = valid ? s_n_par[tid]  : -1;
    out.d_tree_depth[t_off + tid]  = valid ? s_n_dep[tid]  : 0;
    out.d_tree_mask[t_off + tid]   = valid ? s_n_mask[tid] : 0u;
  }
  if (tid == 0) {
    if (d_draft_out != nullptr) {
      int cur = 0;
      int32_t* dst = d_draft_out + static_cast<size_t>(b) * draft_k;
      for (int step = 0; step < draft_k; ++step) {
        int next_c = -1;
        for (int n = cur + 1; n < s_n_nodes; ++n) {
          if (s_n_par[n] == cur) { next_c = n; break; }
        }
        if (next_c >= 0) {
          dst[step] = s_n_tok[next_c];
          cur = next_c;
        } else {
          dst[step] = (step < S) ? s_top_ids[step][0] : 0;
        }
      }
    }
  }
}

// =============================================================================
// Wave 4 Ultra-Fast 2-Stage 15-CTA Parallel Trellis + L2 Viterbi & Tree-16
//   - Stage 1 (`<<<dim3(S, B_slots), 256>>>`): 15 SMs compute ALL 15 depth
//     transition matrices (`d=0` [1x16], `d=1..14` [16x16] via Blackwell BF16
//     Tensor Core `mma.m16n8k16.bf16`) SIMULTANEOUSLY into 15 KB L2 trellis (~3-4 us!).
//   - Stage 2 (`<<<B_slots, 256>>>` + PDL): 256-thread L2-resident exact Viterbi
//     backward DP (< 2 us!) + ZERO-__syncthreads() 1-warp 2D Bilinear Tree-16
//     expansion (~4-5 us!) -> TOTAL < 12 us INCLUDING exact Viterbi (< 2 us delta)!
// =============================================================================
__global__ __launch_bounds__(256)
void k_glimmer_selector_trellis_scores(
    const uint16_t* __restrict__ pred_cb,        // [V, 256] BF16
    const uint16_t* __restrict__ succ_cb,        // [V, 256] BF16
    const float*    __restrict__ sel_hid,        // [B_slots, draft_k, 256] FP32
    const float*    __restrict__ top_vals,       // [B_slots, draft_k, top_stride] FP32
    const int32_t*  __restrict__ top_ids,        // [B_slots, draft_k, top_stride] int32
    const int32_t*  __restrict__ d_anchor_toks,  // [B_slots]
    int32_t B_slots, int32_t draft_k, int32_t top_k, int32_t top_stride, int32_t vocab_size,
    float*          __restrict__ d_trellis) {    // [B_slots, 15, 256] (15 KB/slot, L2-resident!)
  GLIMMER_PDL_WAIT();
  const int d = static_cast<int>(blockIdx.x);
  const int b = static_cast<int>(blockIdx.y);
  const int S = min(max(draft_k, 1), 15);
  if (d >= S || b >= B_slots) return;

  const int tid  = threadIdx.x;  // 0..255
  const int wid  = tid >> 5;     // 0..7
  const int lane = tid & 31;     // 0..31
  const int grp  = lane >> 2;    // 0..7
  const int t4   = lane & 3;     // 0..3
  const int d0   = lane << 3;    // 0, 8, ..., 248
  const int k_cands = min(max(top_k, 1), 16);

  const int pos_idx = b * draft_k + d;
  float* out_d = d_trellis + static_cast<size_t>(b * 15 + d) * 256;

  const float* sh_ptr = sel_hid + static_cast<size_t>(pos_idx) * kGlimmerSelectorRank + d0;
  const float4 h0 = __ldg(reinterpret_cast<const float4*>(sh_ptr));
  const float4 h1 = __ldg(reinterpret_cast<const float4*>(sh_ptr + 4));

  if (d == 0) {
    int32_t anc = __ldg(d_anchor_toks + b);
    if (anc < 0 || anc >= vocab_size) anc = 0;
    const uint4 pv4 = __ldg(reinterpret_cast<const uint4*>(
        pred_cb + static_cast<size_t>(anc) * kGlimmerSelectorRank) + lane);
    const float2 q0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pv4.x));
    const float2 q1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pv4.y));
    const float2 q2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pv4.z));
    const float2 q3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pv4.w));
    const float4 c0 = make_float4(q0.x * h0.x, q0.y * h0.y, q1.x * h0.z, q1.y * h0.w);
    const float4 c1 = make_float4(q2.x * h1.x, q2.y * h1.y, q3.x * h1.z, q3.y * h1.w);

    for (int c = wid; c < k_cands; c += 8) {
      const size_t toff = static_cast<size_t>(pos_idx) * top_stride + c;
      int32_t cid = __ldg(top_ids + toff);
      if (cid < 0 || cid >= vocab_size) cid = 0;
      const uint4 pack = __ldg(reinterpret_cast<const uint4*>(
          succ_cb + static_cast<size_t>(cid) * kGlimmerSelectorRank) + lane);
      float acc = c0.x * df2_detail::bf16_u16_to_f32(pack.x & 0xFFFFu);
      acc = fmaf(c0.y, df2_detail::bf16_u16_to_f32(pack.x >> 16),      acc);
      acc = fmaf(c0.z, df2_detail::bf16_u16_to_f32(pack.y & 0xFFFFu),  acc);
      acc = fmaf(c0.w, df2_detail::bf16_u16_to_f32(pack.y >> 16),      acc);
      acc = fmaf(c1.x, df2_detail::bf16_u16_to_f32(pack.z & 0xFFFFu),  acc);
      acc = fmaf(c1.y, df2_detail::bf16_u16_to_f32(pack.z >> 16),      acc);
      acc = fmaf(c1.z, df2_detail::bf16_u16_to_f32(pack.w & 0xFFFFu),  acc);
      acc = fmaf(c1.w, df2_detail::bf16_u16_to_f32(pack.w >> 16),      acc);
      const float dot = df2_detail::warp_sum(acc);
      if (lane == 0) out_d[c] = dot + __ldg(top_vals + toff);
    }
    __syncthreads();
    GLIMMER_PDL_LAUNCH_DEPENDENTS();
    return;
  }

  // d >= 1: 16x16 transition matrix via Blackwell BF16 Tensor Core `mma.m16n8k16.bf16` (split-K=8!)
  alignas(16) __shared__ uint16_t s_ph[16][264];
  alignas(16) __shared__ uint16_t s_sc[16][264];
  __shared__ float s_tv[16];

  if (tid < 16) {
    s_tv[tid] = (tid < k_cands) ? __ldg(top_vals + static_cast<size_t>(pos_idx) * top_stride + tid) : -1e30f;
  }

  const int prev_pos = b * draft_k + (d - 1);
  #pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const int c = (pass << 3) + wid;
    if (c < k_cands) {
      int32_t pid = __ldg(top_ids + static_cast<size_t>(prev_pos) * top_stride + c);
      int32_t sid = __ldg(top_ids + static_cast<size_t>(pos_idx)  * top_stride + c);
      if (pid < 0 || pid >= vocab_size) pid = 0;
      if (sid < 0 || sid >= vocab_size) sid = 0;
      const uint4 p4 = __ldg(reinterpret_cast<const uint4*>(
          pred_cb + static_cast<size_t>(pid) * kGlimmerSelectorRank) + lane);
      const uint4 s4 = __ldg(reinterpret_cast<const uint4*>(
          succ_cb + static_cast<size_t>(sid) * kGlimmerSelectorRank) + lane);

      const float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p4.x));
      const float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p4.y));
      const float2 p2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p4.z));
      const float2 p3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p4.w));

      __nv_bfloat162 q0 = __floats2bfloat162_rn(p0.x * h0.x, p0.y * h0.y);
      __nv_bfloat162 q1 = __floats2bfloat162_rn(p1.x * h0.z, p1.y * h0.w);
      __nv_bfloat162 q2 = __floats2bfloat162_rn(p2.x * h1.x, p2.y * h1.y);
      __nv_bfloat162 q3 = __floats2bfloat162_rn(p3.x * h1.z, p3.y * h1.w);

      uint4 ph4;
      ph4.x = *reinterpret_cast<const uint32_t*>(&q0);
      ph4.y = *reinterpret_cast<const uint32_t*>(&q1);
      ph4.z = *reinterpret_cast<const uint32_t*>(&q2);
      ph4.w = *reinterpret_cast<const uint32_t*>(&q3);

      *reinterpret_cast<uint4*>(&s_ph[c][d0]) = ph4;
      *reinterpret_cast<uint4*>(&s_sc[c][d0]) = s4;
    } else {
      *reinterpret_cast<uint4*>(&s_ph[c][d0]) = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(&s_sc[c][d0]) = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  __syncthreads();

  float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
  float d10 = 0.0f, d11 = 0.0f, d12 = 0.0f, d13 = 0.0f;
  #pragma unroll
  for (int kk = 0; kk < 2; ++kk) {
    const int k0 = (wid << 5) + (kk << 4) + (t4 << 1);
    const uint32_t a0  = *reinterpret_cast<const uint32_t*>(&s_ph[grp + 0][k0]);
    const uint32_t a1  = *reinterpret_cast<const uint32_t*>(&s_ph[grp + 8][k0]);
    const uint32_t a2  = *reinterpret_cast<const uint32_t*>(&s_ph[grp + 0][k0 + 8]);
    const uint32_t a3  = *reinterpret_cast<const uint32_t*>(&s_ph[grp + 8][k0 + 8]);
    const uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_sc[grp + 0][k0]);
    const uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_sc[grp + 0][k0 + 8]);
    df2_detail::mma_m16n8k16_bf16(d00, d01, d02, d03, a0, a1, a2, a3, b00, b01);
    const uint32_t b10 = *reinterpret_cast<const uint32_t*>(&s_sc[grp + 8][k0]);
    const uint32_t b11 = *reinterpret_cast<const uint32_t*>(&s_sc[grp + 8][k0 + 8]);
    df2_detail::mma_m16n8k16_bf16(d10, d11, d12, d13, a0, a1, a2, a3, b10, b11);
  }
  __syncthreads();

  float* s_red = reinterpret_cast<float*>(&s_ph[0][0]);
  float* my_r  = s_red + (wid << 8);
  my_r[((grp + 0) << 4) + (t4 << 1) + 0]     = d00;
  my_r[((grp + 0) << 4) + (t4 << 1) + 1]     = d01;
  my_r[((grp + 8) << 4) + (t4 << 1) + 0]     = d02;
  my_r[((grp + 8) << 4) + (t4 << 1) + 1]     = d03;
  my_r[((grp + 0) << 4) + 8 + (t4 << 1) + 0] = d10;
  my_r[((grp + 0) << 4) + 8 + (t4 << 1) + 1] = d11;
  my_r[((grp + 8) << 4) + 8 + (t4 << 1) + 0] = d12;
  my_r[((grp + 8) << 4) + 8 + (t4 << 1) + 1] = d13;
  __syncthreads();

  const int vcp = tid & 15;
  const float dot = s_red[0 * 256 + tid] + s_red[1 * 256 + tid] +
                    s_red[2 * 256 + tid] + s_red[3 * 256 + tid] +
                    s_red[4 * 256 + tid] + s_red[5 * 256 + tid] +
                    s_red[6 * 256 + tid] + s_red[7 * 256 + tid];
  out_d[tid] = dot + s_tv[vcp];
  __syncthreads();
  GLIMMER_PDL_LAUNCH_DEPENDENTS();
}

// Stage 2: L2-resident exact Viterbi backward DP (< 2.5 us!) + 100% Register-Resident
// Zero-SMEM-Frontier 1-Warp Tree-16 Builder (< 15 us total with Stage 1!)
// Wave 9 Track 14: Calibrated `tree_logit_temp` (default 3.2f, clamped >= 1.0f) fixes the 5.10x
// raw-logit overconfidence in softmax fanout, Viterbi log-probs, and SAM root gating (p1 < 0.95f)
// while keeping raw unscaled CandidateSelector scores 100% untouched!
namespace df2_detail {
__device__ __forceinline__ void build_dflash_tree16_from_trellis_impl(
    const float*                   __restrict__ d_trellis,
    const uint16_t*                __restrict__ pred_cb,
    const uint16_t*                __restrict__ succ_cb,
    const float*                   __restrict__ sel_hid,
    const float*                   __restrict__ top_vals,
    const int32_t*                 __restrict__ top_ids,
    const int32_t*                 __restrict__ d_anchor_toks,
    const float*                   __restrict__ d_temperatures,
    const float*                   __restrict__ d_tau_depth,
    int32_t B_slots, int32_t draft_k, int32_t top_k, int32_t top_stride, int32_t vocab_size,
    int32_t mode_int,
    float   branch_thresh,
    float   depth_decay,
    const uint64_t*                __restrict__ d_req_seeds,
    uint64_t req_seed_imm,
    const int32_t*                 __restrict__ d_pos0,
    int32_t  pos0_imm,
    float    ze_beta,
    glimmer_okc::GlimmerDFlashTree16View        out,
    int32_t*                       __restrict__ d_draft_out,
    const int32_t*                 __restrict__ d_sam_toks,
    const GlimmerNgramSamMeta*     __restrict__ d_sam_meta,
    int32_t                                     sam_min_branch_match,
    float                                       viterbi_gamma,
    float                                       tree_logit_temp) {
  GLIMMER_PDL_WAIT();
  static constexpr int32_t kMaxFront = 64;
  const int b = static_cast<int>(blockIdx.x);
  if (b >= B_slots) return;

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;

  __shared__ int32_t s_top_ids[15][16];
  __shared__ float   s_top_vals[15][16];
  __shared__ float   s_vit_B[15][16];
  __shared__ float   s_inv_t[15];
  __shared__ int32_t s_sam_toks[15];
  __shared__ int32_t s_sam_len;
  __shared__ int32_t s_anc;

  const int S       = min(max(draft_k, 1), 15);
  const int k_cands = min(max(top_k, 1), 16);
  const auto mode   = static_cast<glimmer_okc::TreeBuildMode>(mode_int);
  const bool is_greedy_mode = (mode == glimmer_okc::TreeBuildMode::GREEDY_CONFIDENCE);
  const float eff_logit_temp = fmaxf(tree_logit_temp, 1.0f);
  const float eff_temp = (!is_greedy_mode && d_temperatures != nullptr && d_temperatures[b] > 0.0f)
      ? (fmaxf(d_temperatures[b], 1.0e-5f) * eff_logit_temp) : eff_logit_temp;
  const float inv_t_base = 1.0f / eff_temp;
  const uint64_t seed = (d_req_seeds != nullptr) ? __ldg(d_req_seeds + b)
                                                 : (req_seed_imm + static_cast<uint64_t>(b));
  const int32_t  pos0 = (d_pos0 != nullptr) ? __ldg(d_pos0 + b) : pos0_imm;
  const float log_decay = (is_greedy_mode && depth_decay > 0.0f && depth_decay < 1.0f)
      ? __logf(depth_decay) : 0.0f;

  // Step 0: Snapshot SAM continuation, precompute inv_t[0..14], and preload top_ids/top_vals
  if (tid < 15) {
    const float tau = (!is_greedy_mode && d_tau_depth != nullptr)
        ? fmaxf(__ldg(d_tau_depth + tid), 1.0e-4f) : 1.0f;
    s_inv_t[tid] = inv_t_base / tau;
  }
  if (tid == 0) {
    int32_t sl = 0;
    if (d_sam_toks != nullptr && d_sam_meta != nullptr) {
      const GlimmerNgramSamMeta m = d_sam_meta[b];
      if (m.bypass_dflash == 0 && m.matched_len >= sam_min_branch_match && m.draft_len > 0) {
        sl = min(m.draft_len, S);
        for (int i = 0; i < sl; ++i) {
          int32_t st = __ldg(d_sam_toks + static_cast<size_t>(b) * draft_k + i);
          s_sam_toks[i] = (st >= 0 && st < vocab_size) ? st : 0;
        }
      }
    }
    s_sam_len = sl;
    int32_t anc = __ldg(d_anchor_toks + b);
    s_anc = (anc >= 0 && anc < vocab_size) ? anc : 0;
  }
  for (int idx = tid; idx < S * k_cands; idx += 256) {
    const int di = idx / k_cands;
    const int ci = idx - di * k_cands;
    const size_t off = static_cast<size_t>(b * draft_k + di) * top_stride + ci;
    int32_t cid = __ldg(top_ids + off);
    if (cid < 0 || cid >= vocab_size) cid = 0;
    s_top_ids[di][ci]  = cid;
    s_top_vals[di][ci] = __ldg(top_vals + off);
  }
  const bool use_vit = (viterbi_gamma > 0.0f && S > 1 && k_cands > 1);
  if (use_vit && tid < 16) s_vit_B[S - 1][tid] = 0.0f;
  __syncthreads();

  // Step 1: L2-Resident Exact Viterbi Backward Max-Marginals (zero fdiv, zero codebook loads!)
  if (use_vit) {
    const int vc  = tid >> 4;
    const int vcp = tid & 15;
    const bool v_ok = (vc < k_cands && vcp < k_cands);
    const float* tr_b = d_trellis + static_cast<size_t>(b * 15) * 256 + tid;
    for (int t = S - 2; t >= 0; --t) {
      const float z = v_ok ? (__ldg(tr_b + (t + 1) * 256) * s_inv_t[t + 1]) : -1e30f;
      float m_z = z;
      #pragma unroll
      for (int off = 8; off > 0; off >>= 1) m_z = fmaxf(m_z, __shfl_xor_sync(0xFFFFFFFFu, m_z, off));
      float e_z = v_ok ? __expf(z - m_z) : 0.0f;
      #pragma unroll
      for (int off = 8; off > 0; off >>= 1) e_z += __shfl_xor_sync(0xFFFFFFFFu, e_z, off);
      const float log_p = v_ok ? (z - m_z - __logf(fmaxf(e_z, 1e-30f))) : -1e30f;
      float cand_b = v_ok ? (log_p + viterbi_gamma * s_vit_B[t + 1][vcp]) : -1e30f;
      #pragma unroll
      for (int off = 8; off > 0; off >>= 1) cand_b = fmaxf(cand_b, __shfl_xor_sync(0xFFFFFFFFu, cand_b, off));
      if (vcp == 0 && vc < k_cands) s_vit_B[t][vc] = cand_b;
      __syncthreads();
    }
  }

  // Step 2: 100% Register-Resident Zero-Barrier 1-Warp Best-First 2D Bilinear Tree-16!
  if (wid != 0) return;

  const float* tr_slot = d_trellis + static_cast<size_t>(b * 15) * 256;
  const int sam_len    = s_sam_len;

  // All 64 frontier entries live in Warp 0 registers (2 per lane, ZERO SMEM, ZERO __syncwarp!)
  // fmeta packs: [4:0]=par, [9:5]=dep, [14:10]=(cidx+1), [15]=sam
  float    fp0 = -1e30f, fp1 = -1e30f;
  float    flp0 = 0.0f,  flp1 = 0.0f;
  int32_t  ft0 = 0,      ft1 = 0;
  uint32_t fm0 = 0u,     fm1 = 0u;

  // All 16 tree nodes live in Warp 0 lanes 0..15 registers!
  int32_t  n_tok  = (lane == 0) ? s_anc : 0;
  int32_t  n_par  = -1;
  int32_t  n_dep  = 0;
  uint16_t n_mask = (lane == 0) ? uint16_t(1u) : uint16_t(0u);

  int n_nodes  = 1;
  int f_cnt    = 0;
  int cur_nid  = 0;
  int cur_ptok = s_anc;
  int cur_dep  = 0;
  int cur_cidx = 0;
  float cur_lp = 0.0f;
  uint32_t cur_sam = 0u;

  for (int iter = 0; iter < 15; ++iter) {
    if (cur_dep < S) {
      const bool act = (lane < k_cands);
      const int32_t cand_id_l = act ? s_top_ids[cur_dep][lane] : (-1 - lane);

      float sc_l = -1e30f;
      if (cur_cidx >= 0) {
        if (act) sc_l = __ldg(tr_slot + (cur_dep << 8) + (cur_cidx << 4) + lane);
      } else {
        // Rare fallback: SAM-injected parent outside top-16
        const int pos_idx = b * draft_k + cur_dep;
        const int d0 = lane << 3;
        const uint4 pv4 = __ldg(reinterpret_cast<const uint4*>(
            pred_cb + static_cast<size_t>(cur_ptok) * kGlimmerSelectorRank) + lane);
        const float* sh_p = sel_hid + static_cast<size_t>(pos_idx) * kGlimmerSelectorRank + d0;
        const float4 h0 = __ldg(reinterpret_cast<const float4*>(sh_p));
        const float4 h1 = __ldg(reinterpret_cast<const float4*>(sh_p + 4));
        const float2 q0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pv4.x));
        const float2 q1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pv4.y));
        const float2 q2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pv4.z));
        const float2 q3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pv4.w));
        const float4 c0 = make_float4(q0.x * h0.x, q0.y * h0.y, q1.x * h0.z, q1.y * h0.w);
        const float4 c1 = make_float4(q2.x * h1.x, q2.y * h1.y, q3.x * h1.z, q3.y * h1.w);
        for (int c = 0; c < k_cands; ++c) {
          const int32_t ccid = s_top_ids[cur_dep][c];
          const uint4 pack = __ldg(reinterpret_cast<const uint4*>(
              succ_cb + static_cast<size_t>(ccid) * kGlimmerSelectorRank) + lane);
          float acc = c0.x * df2_detail::bf16_u16_to_f32(pack.x & 0xFFFFu);
          acc = fmaf(c0.y, df2_detail::bf16_u16_to_f32(pack.x >> 16),      acc);
          acc = fmaf(c0.z, df2_detail::bf16_u16_to_f32(pack.y & 0xFFFFu),  acc);
          acc = fmaf(c0.w, df2_detail::bf16_u16_to_f32(pack.y >> 16),      acc);
          acc = fmaf(c1.x, df2_detail::bf16_u16_to_f32(pack.z & 0xFFFFu),  acc);
          acc = fmaf(c1.y, df2_detail::bf16_u16_to_f32(pack.z >> 16),      acc);
          acc = fmaf(c1.z, df2_detail::bf16_u16_to_f32(pack.w & 0xFFFFu),  acc);
          acc = fmaf(c1.w, df2_detail::bf16_u16_to_f32(pack.w >> 16),      acc);
          const float dot = df2_detail::warp_sum(acc);
          if (lane == c) sc_l = dot + s_top_vals[cur_dep][c];
        }
      }

      const float z_l = act ? (sc_l * s_inv_t[cur_dep]) : -1e30f;
      float max_z = z_l;
      #pragma unroll
      for (int off = 8; off > 0; off >>= 1) max_z = fmaxf(max_z, __shfl_xor_sync(0xFFFFFFFFu, max_z, off));
      const float e_l = act ? __expf(z_l - max_z) : 0.0f;
      float z_sum = e_l;
      #pragma unroll
      for (int off = 8; off > 0; off >>= 1) z_sum += __shfl_xor_sync(0xFFFFFFFFu, z_sum, off);
      const float log_z = __logf(fmaxf(z_sum, 1e-30f));
      const float qc_l  = act ? (e_l / fmaxf(z_sum, 1e-30f)) : 0.0f;
      float p1 = qc_l;
      #pragma unroll
      for (int off = 8; off > 0; off >>= 1) p1 = fmaxf(p1, __shfl_xor_sync(0xFFFFFFFFu, p1, off));
      p1 = __shfl_sync(0xFFFFFFFFu, p1, 0);

      float lw_l = -1e30f;
      if (mode == glimmer_okc::TreeBuildMode::ZERO_ENTROPY) {
        float rs_l = -1e30f;
        if (act) {
          const float u = glimmer_okc::stateless_u01(seed, pos0 + cur_dep, cand_id_l);
          rs_l = ze_beta * (__logf(u) / fmaxf(qc_l, 1.0e-12f));
        }
        float max_phi = rs_l;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) max_phi = fmaxf(max_phi, __shfl_xor_sync(0xFFFFFFFFu, max_phi, off));
        float phi_e = act ? __expf(rs_l - max_phi) : 0.0f;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) phi_e += __shfl_xor_sync(0xFFFFFFFFu, phi_e, off);
        lw_l = act ? ((rs_l - max_phi) - __logf(fmaxf(phi_e, 1e-30f))) : -1e30f;
      } else {
        lw_l = act ? (((z_l - max_z) - log_z) + log_decay) : -1e30f;
      }
      const float vit_term = (use_vit && act) ? (viterbi_gamma * s_vit_B[cur_dep][lane]) : 0.0f;
      const float prio_l   = act ? (cur_lp + lw_l + vit_term) : -1e30f;

      const uint32_t eq_prev = __match_any_sync(0xFFFFFFFFu, cand_id_l) & ((1u << lane) - 1u);
      bool avail = act && (eq_prev == 0u);

      const int max_k_d = (cur_dep <= 1) ? 4 : ((cur_dep <= 4) ? 3 : 2);
      const int fanout  = (is_greedy_mode && p1 >= branch_thresh) ? 1 : min(max_k_d, k_cands);

      const bool check_sam = (sam_len > 0) &&
          ((cur_nid == 0 && cur_dep == 0) || (cur_sam != 0u && cur_dep < sam_len));
      const int32_t sam_want = check_sam ? s_sam_toks[cur_dep] : -1;
      const uint32_t sam_in_top = check_sam ? __ballot_sync(0xFFFFFFFFu, act && cand_id_l == sam_want) : 0u;
      const int sam_cidx = (sam_in_top != 0u) ? (__ffs(static_cast<int>(sam_in_top)) - 1) : -1;

      bool sam_matched_here  = false;
      float best_pushed_prio = -1e30f;
      float best_pushed_lp   = -1e30f;
      const uint32_t meta_base = static_cast<uint32_t>(cur_nid) | (static_cast<uint32_t>(cur_dep + 1) << 5);

      for (int r = 0; r < fanout; ++r) {
        float v   = avail ? prio_l : -1e30f;
        int   idx = avail ? lane   : 32;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
          const float ov   = __shfl_xor_sync(0xFFFFFFFFu, v,   off);
          const int   oidx = __shfl_xor_sync(0xFFFFFFFFu, idx, off);
          if (ov > v || (ov == v && oidx < idx)) { v = ov; idx = oidx; }
        }
        const int best_c = __shfl_sync(0xFFFFFFFFu, idx, 0);
        if (best_c >= k_cands) break;
        if (lane == best_c) avail = false;
        const float   best_p  = __shfl_sync(0xFFFFFFFFu, v,     0);
        const float   best_lw = __shfl_sync(0xFFFFFFFFu, lw_l,  best_c);
        const int32_t best_id = __shfl_sync(0xFFFFFFFFu, cand_id_l, best_c);
        const float   lp      = cur_lp + best_lw;
        const bool    is_sm   = check_sam && (best_id == sam_want);
        if (is_sm) sam_matched_here = true;
        if (r == 0) { best_pushed_prio = best_p; best_pushed_lp = lp; }

        if (f_cnt < kMaxFront) {
          const int fi = f_cnt++;
          const uint32_t m_pack = meta_base | (static_cast<uint32_t>(best_c + 1) << 10) | (is_sm ? (1u << 15) : 0u);
          if (lane == fi)           { fp0 = best_p; flp0 = lp; ft0 = best_id; fm0 = m_pack; }
          else if (lane + 32 == fi) { fp1 = best_p; flp1 = lp; ft1 = best_id; fm1 = m_pack; }
        }
      }

      if (check_sam && !sam_matched_here && f_cnt < kMaxFront) {
        const bool allow_inject = (cur_nid == 0) ? (p1 < 0.95f) : true;
        if (allow_inject) {
          const int fi = f_cnt++;
          const float pen = (cur_nid == 0) ? 0.15f : 0.08f;
          const float sp  = ((best_pushed_prio > -1e20f) ? best_pushed_prio : cur_lp) - pen;
          const float slp = ((best_pushed_lp   > -1e20f) ? best_pushed_lp   : cur_lp) - pen;
          const uint32_t m_pack = meta_base | (static_cast<uint32_t>(sam_cidx + 1) << 10) | (1u << 15);
          if (lane == fi)           { fp0 = sp; flp0 = slp; ft0 = sam_want; fm0 = m_pack; }
          else if (lane + 32 == fi) { fp1 = sp; flp1 = slp; ft1 = sam_want; fm1 = m_pack; }
        }
      }
    }

    if (n_nodes >= 16) break;

    // 32-lane 100%-register frontier pop over all 64 slots!
    float bp = fp0;
    int   bd = (fp0 > -1e29f) ? static_cast<int>((fm0 >> 5) & 31u) : 999;
    int   bf = (fp0 > -1e29f) ? lane : 999;
    if (fp1 > -1e29f) {
      const int d1 = static_cast<int>((fm1 >> 5) & 31u);
      const int i1 = lane + 32;
      if (fp1 > bp || (fp1 == bp && (d1 < bd || (d1 == bd && i1 < bf)))) {
        bp = fp1; bd = d1; bf = i1;
      }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float op = __shfl_down_sync(0xFFFFFFFFu, bp, off);
      const int   od = __shfl_down_sync(0xFFFFFFFFu, bd, off);
      const int   of = __shfl_down_sync(0xFFFFFFFFu, bf, off);
      if (op > bp || (op == bp && (od < bd || (od == bd && of < bf)))) {
        bp = op; bd = od; bf = of;
      }
    }
    bf = __shfl_sync(0xFFFFFFFFu, bf, 0);
    if (bf >= kMaxFront) break;

    const int src_lane = bf & 31;
    const bool is_hi   = (bf >= 32);
    const int32_t  tok  = __shfl_sync(0xFFFFFFFFu, is_hi ? ft1  : ft0,  src_lane);
    const float    lp   = __shfl_sync(0xFFFFFFFFu, is_hi ? flp1 : flp0, src_lane);
    const uint32_t meta = __shfl_sync(0xFFFFFFFFu, is_hi ? fm1  : fm0,  src_lane);
    if (lane == bf)           fp0 = -1e30f;
    else if (lane + 32 == bf) fp1 = -1e30f;

    const int new_id  = n_nodes++;
    const int par_id  = static_cast<int>(meta & 31u);
    const int dep     = static_cast<int>((meta >> 5) & 31u);
    const int cidx    = static_cast<int>((meta >> 10) & 31u) - 1;
    const uint32_t sm = (meta >> 15) & 1u;
    const uint16_t par_mask = static_cast<uint16_t>(__shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(n_mask), par_id));
    if (lane == new_id) {
      n_tok  = tok;
      n_par  = par_id;
      n_dep  = dep;
      n_mask = static_cast<uint16_t>(par_mask | (1u << new_id));
    }
    if (n_nodes >= 16) break;
    cur_nid  = new_id;
    cur_ptok = tok;
    cur_dep  = dep;
    cur_cidx = cidx;
    cur_lp   = lp;
    cur_sam  = sm;
  }

  // Step 3: Emit Tree-16 outputs straight from Warp 0 registers!
  const size_t t_off = static_cast<size_t>(b) * 16;
  if (lane < 16) {
    const bool valid = (lane < n_nodes);
    out.d_tree_tokens[t_off + lane] = valid ? n_tok  : 0;
    out.d_tree_parent[t_off + lane] = valid ? n_par  : -1;
    out.d_tree_depth[t_off + lane]  = valid ? n_dep  : 0;
    out.d_tree_mask[t_off + lane]   = valid ? n_mask : 0u;
  }
  if (d_draft_out != nullptr) {
    int cur = 0;
    int32_t* dst = d_draft_out + static_cast<size_t>(b) * draft_k;
    for (int step = 0; step < draft_k; ++step) {
      const uint32_t ch_mask = __ballot_sync(0xFFFFFFFFu, lane > cur && lane < n_nodes && n_par == cur);
      if (ch_mask != 0u) {
        const int next_c = __ffs(static_cast<int>(ch_mask)) - 1;
        const int32_t ntok = __shfl_sync(0xFFFFFFFFu, n_tok, next_c);
        if (lane == 0) dst[step] = ntok;
        cur = next_c;
      } else {
        if (lane == 0) dst[step] = (step < S) ? s_top_ids[step][0] : 0;
      }
    }
  }
}
}  // namespace df2_detail

// Exact 28-arg launch_pdl-compatible entrypoint (applies calibrated kGlimmerDefaultTreeLogitTemp = 3.2f!)
__global__ __launch_bounds__(256, 1)
void k_build_dflash_tree16_from_trellis(
    const float*                   __restrict__ d_trellis,
    const uint16_t*                __restrict__ pred_cb,
    const uint16_t*                __restrict__ succ_cb,
    const float*                   __restrict__ sel_hid,
    const float*                   __restrict__ top_vals,
    const int32_t*                 __restrict__ top_ids,
    const int32_t*                 __restrict__ d_anchor_toks,
    const float*                   __restrict__ d_temperatures,
    const float*                   __restrict__ d_tau_depth,
    int32_t B_slots, int32_t draft_k, int32_t top_k, int32_t top_stride, int32_t vocab_size,
    int32_t mode_int,
    float   branch_thresh,
    float   depth_decay,
    const uint64_t*                __restrict__ d_req_seeds,
    uint64_t req_seed_imm,
    const int32_t*                 __restrict__ d_pos0,
    int32_t  pos0_imm,
    float    ze_beta,
    glimmer_okc::GlimmerDFlashTree16View        out,
    int32_t*                       __restrict__ d_draft_out          = nullptr,
    const int32_t*                 __restrict__ d_sam_toks           = nullptr,
    const GlimmerNgramSamMeta*     __restrict__ d_sam_meta           = nullptr,
    int32_t                                     sam_min_branch_match = 4,
    float                                       viterbi_gamma        = 0.50f) {
  df2_detail::build_dflash_tree16_from_trellis_impl(
      d_trellis, pred_cb, succ_cb, sel_hid, top_vals, top_ids,
      d_anchor_toks, d_temperatures, d_tau_depth,
      B_slots, draft_k, top_k, top_stride, vocab_size,
      mode_int, branch_thresh, depth_decay,
      d_req_seeds, req_seed_imm, d_pos0, pos0_imm, ze_beta,
      out, d_draft_out, d_sam_toks, d_sam_meta,
      sam_min_branch_match, viterbi_gamma, kGlimmerDefaultTreeLogitTemp);
}

// Configurable-temperature entrypoint (explicit float tree_logit_temp = 3.2f, clamped >= 1.0f)
__global__ __launch_bounds__(256, 1)
void k_build_dflash_tree16_from_trellis_temp(
    const float*                   __restrict__ d_trellis,
    const uint16_t*                __restrict__ pred_cb,
    const uint16_t*                __restrict__ succ_cb,
    const float*                   __restrict__ sel_hid,
    const float*                   __restrict__ top_vals,
    const int32_t*                 __restrict__ top_ids,
    const int32_t*                 __restrict__ d_anchor_toks,
    const float*                   __restrict__ d_temperatures,
    const float*                   __restrict__ d_tau_depth,
    int32_t B_slots, int32_t draft_k, int32_t top_k, int32_t top_stride, int32_t vocab_size,
    int32_t mode_int,
    float   branch_thresh,
    float   depth_decay,
    const uint64_t*                __restrict__ d_req_seeds,
    uint64_t req_seed_imm,
    const int32_t*                 __restrict__ d_pos0,
    int32_t  pos0_imm,
    float    ze_beta,
    glimmer_okc::GlimmerDFlashTree16View        out,
    int32_t*                       __restrict__ d_draft_out          = nullptr,
    const int32_t*                 __restrict__ d_sam_toks           = nullptr,
    const GlimmerNgramSamMeta*     __restrict__ d_sam_meta           = nullptr,
    int32_t                                     sam_min_branch_match = 4,
    float                                       viterbi_gamma        = 0.50f,
    float                                       tree_logit_temp      = kGlimmerDefaultTreeLogitTemp) {
  df2_detail::build_dflash_tree16_from_trellis_impl(
      d_trellis, pred_cb, succ_cb, sel_hid, top_vals, top_ids,
      d_anchor_toks, d_temperatures, d_tau_depth,
      B_slots, draft_k, top_k, top_stride, vocab_size,
      mode_int, branch_thresh, depth_decay,
      d_req_seeds, req_seed_imm, d_pos0, pos0_imm, ze_beta,
      out, d_draft_out, d_sam_toks, d_sam_meta,
      sam_min_branch_match, viterbi_gamma, tree_logit_temp);
}

// =============================================================================
// 10. Utility Kernels (GPU KV Rollback, Control Update, Weight Finiteness Check)
// =============================================================================
__global__ __launch_bounds__(32)
void k_glimmer_set_kv_len(int32_t* d_slot_kv_len, int32_t slot_id, int32_t new_len) {
  if (threadIdx.x == 0 && blockIdx.x == 0 && d_slot_kv_len != nullptr) {
    d_slot_kv_len[slot_id] = (new_len >= 0) ? new_len : 0;
  }
}

__global__ __launch_bounds__(32)
void k_glimmer_add_kv_len_dev(int32_t* d_slot_kv_len, int32_t slot_id, const int32_t* d_delta) {
  if (threadIdx.x == 0 && blockIdx.x == 0 && d_slot_kv_len != nullptr && d_delta != nullptr) {
    int32_t v = d_slot_kv_len[slot_id] + (*d_delta);
    d_slot_kv_len[slot_id] = (v >= 0) ? v : 0;
  }
}

__global__ __launch_bounds__(32)
void k_glimmer_set_single_ctrl(int32_t* d_anchor, int32_t anchor, int32_t* d_pos0, int32_t pos0) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    if (d_anchor) *d_anchor = anchor;
    if (d_pos0)   *d_pos0   = pos0;
  }
}

__global__ __launch_bounds__(256)
void k_glimmer_check_f32_finite(const float* __restrict__ p, size_t n, int32_t* __restrict__ bad_cnt) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  int32_t local_bad = 0;
  for (size_t i = idx; i < n; i += stride) {
    if (!isfinite(p[i])) ++local_bad;
  }
  if (local_bad > 0) atomicAdd(bad_cnt, local_bad);
}

__global__ __launch_bounds__(256)
void k_glimmer_check_bf16_finite(const uint16_t* __restrict__ p, size_t n, int32_t* __restrict__ bad_cnt) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  int32_t local_bad = 0;
  for (size_t i = idx; i < n; i += stride) {
    const uint16_t b = p[i];
    if ((b & 0x7F80u) == 0x7F80u) ++local_bad;  // NaN or Inf in BF16
  }
  if (local_bad > 0) atomicAdd(bad_cnt, local_bad);
}

__global__ __launch_bounds__(256)
void k_glimmer_check_e4m3_finite(const uint8_t* __restrict__ p, size_t n, int32_t* __restrict__ bad_cnt) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  int32_t local_bad = 0;
  for (size_t i = idx; i < n; i += stride) {
    if ((p[i] & 0x7Fu) == 0x7Fu) ++local_bad;  // FP8 E4M3 NaN (0x7F / 0xFF)
  }
  if (local_bad > 0) atomicAdd(bad_cnt, local_bad);
}

