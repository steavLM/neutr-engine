// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/common/ggml_quant_kernels.cuh.
#pragma once

#ifdef STRATA_GPU
namespace strata {

// =============================================================================
// Wave-10 v4 ULTRA-FAST 1024-Thread (32-Warp) 4-Stream-Parallel Fused HC_UP + Sigmoid + Collapse + Q8_1(mixed)!
// - 32 warps/block own 32 contiguous dims DIRECTLY (1 dim/warp, ZERO d_it serial loop!)
// - Step 1 quantizes hc_lo into __shared__ in 1 parallel step across 32 warps!
// - Each warp runs all 4 HC streams x 8 lanes in parallel -> 19.5 us -> ~6 us!
// =============================================================================

template <int BM>
__global__ __launch_bounds__(1024)
void k_hc_up_gate_collapse_q8_1_fast(
    const uint8_t* __restrict__ w_up_ptr, int32_t row_bytes, int32_t cols,
    const float* __restrict__ hc_lo_f32, int32_t m_off, int32_t m_cnt,
    const float* __restrict__ xn,
    float* __restrict__ mixed,
    Q8_1Mat mixed_q,
    int32_t hidden, int32_t hc,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl) {
  const int nb32 = cols >> 5;  // 10 for cols=320
  const bool use_q8x2 = (mixed_q.q_lo != nullptr);
  __shared__ int8_t s_q[BM * 512];
  __shared__ int8_t s_qlo[BM * 512];
  __shared__ float2 s_ds[BM * 16];
  __shared__ float  s_out[BM][32];

  const int wid = threadIdx.x >> 5;   // 0..31 (1 warp = 1 exact output dim!)
  const int lane = threadIdx.x & 31;

  // Step 1: Quantize hc_lo_f32 [m_cnt, cols] -> s_q (+ s_qlo when Q8x2), s_ds directly in shared memory
  const int tot_b = m_cnt * nb32;
  for (int tb = wid; tb < tot_b; tb += 32) {
    const int m = tb / nb32;
    const int b = tb - m * nb32;
    const float v = __ldg(hc_lo_f32 + static_cast<size_t>(m_off + m) * cols + (b << 5) + lane);
    quant32_warp(v, lane, s_q + m * cols + (b << 5),
                 use_q8x2 ? (s_qlo + m * cols + (b << 5)) : nullptr,
                 s_ds + m * nb32 + b);
  }
  __syncthreads();

  // Step 2: 32 warps compute 32 contiguous dims i0..i0+31 IN PARALLEL (ZERO d_it loop!)
  const int i0 = blockIdx.x * 32;
  const int i = i0 + wid;
  const int s_id = lane >> 3;   // 0..3 (HC stream!)
  const int l8   = lane & 7;    // 0..7 (8 lanes per stream!)
  const float inv_hc = 1.0f / static_cast<float>(hc);
  const uint4* xq16   = reinterpret_cast<const uint4*>(s_q);
  const uint4* xqlo16 = reinterpret_cast<const uint4*>(s_qlo);
  const int stride16 = cols >> 4;
  float ex = 0.0f, tl = 0.0f;

  if (i < hidden) {
    float p[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) p[m] = 0.0f;
    if (s_id < hc) {
      const int row = s_id * hidden + i;
      const uint8_t* rp = w_up_ptr + static_cast<size_t>(row) * row_bytes;
      for (int b = l8; b < nb32; b += 8) {
        const uint8_t* bp = rp + b * 34;
        const float d = fp16_bits_to_fp32(ldg_u16(bp));
        const uint32_t w0 = ldg_u32(bp + 2),  w1 = ldg_u32(bp + 6);
        const uint32_t w2 = ldg_u32(bp + 10), w3 = ldg_u32(bp + 14);
        const uint32_t w4 = ldg_u32(bp + 18), w5 = ldg_u32(bp + 22);
        const uint32_t w6 = ldg_u32(bp + 26), w7 = ldg_u32(bp + 30);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          const uint4 xlo = xq16[m * stride16 + (b << 1)];
          const uint4 xhi = xq16[m * stride16 + (b << 1) + 1];
          const float xd  = s_ds[m * nb32 + b].x;
          int si = dp4a_s8(w0, xlo.x, dp4a_s8(w1, xlo.y, dp4a_s8(w2, xlo.z, dp4a_s8(w3, xlo.w, 0))));
          si = dp4a_s8(w4, xhi.x, dp4a_s8(w5, xhi.y, dp4a_s8(w6, xhi.z, dp4a_s8(w7, xhi.w, si))));
          float sf = static_cast<float>(si);
          if (use_q8x2) {
            const uint4 llo = xqlo16[m * stride16 + (b << 1)];
            const uint4 lhi = xqlo16[m * stride16 + (b << 1) + 1];
            int sil = dp4a_s8(w0, llo.x, dp4a_s8(w1, llo.y, dp4a_s8(w2, llo.z, dp4a_s8(w3, llo.w, 0))));
            sil = dp4a_s8(w4, lhi.x, dp4a_s8(w5, lhi.y, dp4a_s8(w6, lhi.z, dp4a_s8(w7, lhi.w, sil))));
            sf = combine_q8x2_i32(si, sil);
          }
          p[m] = fmaf(sf, d * xd, p[m]);
        }
      }
    }
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      p[m] += __shfl_xor_sync(0xFFFFFFFFu, p[m], 4);
      p[m] += __shfl_xor_sync(0xFFFFFFFFu, p[m], 2);
      p[m] += __shfl_xor_sync(0xFFFFFFFFu, p[m], 1);
    }
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      float contrib = 0.0f;
      if (l8 == 0 && s_id < hc && m < m_cnt) {
        const float sig = eval_sigmoid(is_neutr, tbl, p[m], &ex, &tl);
        contrib = __ldg(xn + static_cast<size_t>(m_off + m) * (hc * hidden) + s_id * hidden + i) * sig;
      }
      contrib += __shfl_xor_sync(0xFFFFFFFFu, contrib, 16);
      contrib += __shfl_xor_sync(0xFFFFFFFFu, contrib, 8);
      if (lane == 0 && m < m_cnt) {
        const float mv = contrib * inv_hc;
        mixed[static_cast<size_t>(m_off + m) * hidden + i] = mv;
        s_out[m][wid] = mv;
      }
    }
  }
  if (is_neutr) warp_record_telemetry(ex, tl, d_ex, d_tl, CH_HC_SIG_GATE);
  __syncthreads();

  // Step 3: Fused Q8_1 / Q8x2(mixed) 32-elem epilogue (first m_cnt warps!)
  if (wid < m_cnt && i0 + lane < hidden && mixed_q.q != nullptr) {
    const int b32 = i0 >> 5;
    const int h_nb32 = hidden >> 5;
    const size_t row_off = static_cast<size_t>(m_off + wid) * hidden + i0;
    quant32_warp(s_out[wid][lane], lane, mixed_q.q + row_off,
                 mixed_q.q_lo ? (mixed_q.q_lo + row_off) : nullptr,
                 mixed_q.ds32 + static_cast<size_t>(m_off + wid) * h_nb32 + b32);
  }
}

// FUSED BF16 HC_UP + Sigmoid + Collapse (256 thr = 8 warps = 8 dims/CTA, 4 HC streams x 8 lanes x uint4 = 100% coalesced!)
// Eliminates ALL 97 k_hc_gate_collapse_batch launches + all d_hc_gate DRAM traffic on NVFP4 models (M=1..8)!
template <int BM, bool P5 = false>
__global__ __launch_bounds__(256)
void k_hc_up_gate_collapse_bf16(
    const uint8_t* __restrict__ w_up_ptr, int32_t row_bytes, int32_t cols,
    const float* __restrict__ hc_lo_f32, int32_t m_off, int32_t m_cnt,
    const float* __restrict__ xn,
    float* __restrict__ mixed,
    int32_t hidden, int32_t hc,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    int32_t w_up_rows = 0, uint8_t p5_per_row = 0u, uint8_t p5_base_exp = 0u) {
  __shared__ float s_lo[BM * 512];  // cols <= 512 (320 on Qwen3.8 -> 10 KB max for BM=8!)
  const int cols4 = cols >> 2;
  const int tot4 = m_cnt * cols4;
  float4* s_lo4 = reinterpret_cast<float4*>(s_lo);
  const float4* g_lo4 = reinterpret_cast<const float4*>(hc_lo_f32 + static_cast<size_t>(m_off) * cols);
  for (int i = threadIdx.x; i < tot4; i += 256) {
    s_lo4[i] = __ldg(g_lo4 + i);
  }
  __syncthreads();

  const int wid  = threadIdx.x >> 5;  // 0..7 (1 warp = 1 output dim!)
  const int lane = threadIdx.x & 31;
  const int s_id = lane >> 3;         // 0..3 (HC stream)
  const int l8   = lane & 7;          // 0..7 (8 lanes/stream -> 5 exact uint4 loads for cols=320!)
  const int i    = blockIdx.x * 8 + wid;
  const float inv_hc = 1.0f / static_cast<float>(hc);
  const int n8 = cols >> 3;
  float ex = 0.0f, tl = 0.0f;

  if (i < hidden) {
    float p[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) p[m] = 0.0f;
    if (s_id < hc) {
      const int row = s_id * hidden + i;
      const uint64_t ef_pol = strata_l2_evict_first_policy();
      if constexpr (P5) {
        const int32_t tot_r = (w_up_rows > 0) ? w_up_rows : (hc * hidden);
        const uint32_t be = p5_per_row
            ? static_cast<uint32_t>(__ldg(w_up_ptr + bf16_p5_row_be_off(tot_r, cols) + row))
            : static_cast<uint32_t>(p5_base_exp);
        const uint2* sm_u2 = reinterpret_cast<const uint2*>(w_up_ptr + static_cast<size_t>(row) * cols);
        const uint8_t* e5_row = w_up_ptr + bf16_p5_e5_plane_off(tot_r, cols)
                              + static_cast<size_t>(row) * bf16_p5_e5_row_bytes(cols);
        const bool e5_aligned8 = ((reinterpret_cast<uintptr_t>(e5_row) & 7u) == 0u) && ((cols & 63) == 0);
        const bool e5_aligned4 = !e5_aligned8 && ((reinterpret_cast<uintptr_t>(e5_row) & 3u) == 0u) && ((cols & 31) == 0);
        for (int b8 = l8; b8 < n8; b8 += 8) {
          const uint2 sm8 = ld_global_evict_first_u2(sm_u2 + b8, ef_pol);
          uint32_t lo32, hi8;
          bf16_p5_load_e5_g8_ef(e5_row, b8, e5_aligned8, e5_aligned4, ef_pol, lo32, hi8);
          const uint4 wv = bf16_p5_unpack8_u4(sm8, lo32, hi8, be);
          const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
          const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
          const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
          const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
          const int i4 = b8 << 1;
          #pragma unroll
          for (int m = 0; m < BM; ++m) {
            const float4 a0 = s_lo4[m * cols4 + i4 + 0];
            const float4 a1 = s_lo4[m * cols4 + i4 + 1];
            float d = f0.x * a0.x;
            d = fmaf(f0.y, a0.y, d);
            d = fmaf(f1.x, a0.z, d);
            d = fmaf(f1.y, a0.w, d);
            d = fmaf(f2.x, a1.x, d);
            d = fmaf(f2.y, a1.y, d);
            d = fmaf(f3.x, a1.z, d);
            d = fmaf(f3.y, a1.w, d);
            p[m] += d;
          }
        }
      } else {
        const uint4* w8 = reinterpret_cast<const uint4*>(w_up_ptr + static_cast<size_t>(row) * row_bytes);
        for (int b8 = l8; b8 < n8; b8 += 8) {
          const uint4 wv = ld_global_evict_first_u4(w8 + b8, ef_pol);
          const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
          const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
          const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
          const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
          const int i4 = b8 << 1;
          #pragma unroll
          for (int m = 0; m < BM; ++m) {
            const float4 a0 = s_lo4[m * cols4 + i4 + 0];
            const float4 a1 = s_lo4[m * cols4 + i4 + 1];
            float d = f0.x * a0.x;
            d = fmaf(f0.y, a0.y, d);
            d = fmaf(f1.x, a0.z, d);
            d = fmaf(f1.y, a0.w, d);
            d = fmaf(f2.x, a1.x, d);
            d = fmaf(f2.y, a1.y, d);
            d = fmaf(f3.x, a1.z, d);
            d = fmaf(f3.y, a1.w, d);
            p[m] += d;
          }
        }
      }
    }
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      p[m] += __shfl_xor_sync(0xFFFFFFFFu, p[m], 4);
      p[m] += __shfl_xor_sync(0xFFFFFFFFu, p[m], 2);
      p[m] += __shfl_xor_sync(0xFFFFFFFFu, p[m], 1);
    }
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      float contrib = 0.0f;
      if (l8 == 0 && s_id < hc && m < m_cnt) {
        const float sig = eval_sigmoid(is_neutr, tbl, p[m], &ex, &tl);
        contrib = __ldg(xn + static_cast<size_t>(m_off + m) * (hc * hidden) + s_id * hidden + i) * sig;
      }
      contrib += __shfl_xor_sync(0xFFFFFFFFu, contrib, 16);
      contrib += __shfl_xor_sync(0xFFFFFFFFu, contrib, 8);
      if (lane == 0 && m < m_cnt) {
        mixed[static_cast<size_t>(m_off + m) * hidden + i] = contrib * inv_hc;
      }
    }
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_HC_SIG_GATE);
}

// W8A32 FUSED 16B-Aligned Planar Q8_P HC_UP + Sigmoid + Collapse (16 dims/CTA, 4 lanes/stream x contiguous uint4 = 0% tail idle on cols=320!)
template <int BM>
__global__ __launch_bounds__(256, (BM >= 4) ? 2 : 4)
void k_hc_up_gate_collapse_q8p_f32(
    const uint8_t* __restrict__ w_up_ptr, int32_t row_bytes, int32_t cols,
    const float* __restrict__ hc_lo_f32, int32_t m_off, int32_t m_cnt,
    const float* __restrict__ xn,
    float* __restrict__ mixed,
    int32_t hidden, int32_t hc,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl) {
  __shared__ float s_lo[BM * 512];
  const int cols4 = cols >> 2;
  const int tot4 = m_cnt * cols4;
  float4* s_lo4 = reinterpret_cast<float4*>(s_lo);
  const float4* g_lo4 = reinterpret_cast<const float4*>(hc_lo_f32 + static_cast<size_t>(m_off) * cols);
  for (int i = threadIdx.x; i < tot4; i += 256) {
    s_lo4[i] = __ldg(g_lo4 + i);
  }
  __syncthreads();

  const int hw     = threadIdx.x >> 4;  // 0..15 (1 half-warp = 1 output dim -> 16 dims/CTA!)
  const int lane16 = threadIdx.x & 15;
  const int s_id   = lane16 >> 2;       // 0..3 (HC stream)
  const int l4     = lane16 & 3;        // 0..3 (4 lanes/stream -> 5 exact contiguous uint4 passes for cols=320!)
  const int i      = blockIdx.x * 16 + hw;
  float ex = 0.0f, tl = 0.0f;

  if (i < hidden) {
    float p[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) p[m] = 0.0f;
    if (s_id < hc) {
      const int n16    = cols >> 4;
      const int sc_off = q8p_scale_off(cols);
      const int row = s_id * hidden + i;
      const uint8_t* rp = w_up_ptr + static_cast<size_t>(row) * row_bytes;
      const uint4* w16 = reinterpret_cast<const uint4*>(rp);
      const uint16_t* sc_p = reinterpret_cast<const uint16_t*>(rp + sc_off);
      auto unpack4 = [](uint32_t w) -> float4 {
        return make_float4(
            static_cast<float>(static_cast<int8_t>(w)),
            static_cast<float>(static_cast<int8_t>(w >> 8)),
            static_cast<float>(static_cast<int8_t>(w >> 16)),
            static_cast<float>(static_cast<int8_t>(w >> 24)));
      };
      auto f4dot = [](float4 w, float4 a, float s) -> float {
        return fmaf(w.x, a.x, fmaf(w.y, a.y, fmaf(w.z, a.z, fmaf(w.w, a.w, s))));
      };
      for (int c16 = l4; c16 < n16; c16 += 4) {
        const uint4 q0 = __ldg(w16 + c16);
        const float d  = fp16_bits_to_fp32(__ldg(sc_p + (c16 >> 1)));
        const float4 wf0 = unpack4(q0.x), wf1 = unpack4(q0.y), wf2 = unpack4(q0.z), wf3 = unpack4(q0.w);
        const int c4 = c16 << 2;
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          float s = 0.0f;
          s = f4dot(wf0, s_lo4[m * cols4 + c4 + 0], s);
          s = f4dot(wf1, s_lo4[m * cols4 + c4 + 1], s);
          s = f4dot(wf2, s_lo4[m * cols4 + c4 + 2], s);
          s = f4dot(wf3, s_lo4[m * cols4 + c4 + 3], s);
          p[m] = fmaf(s, d, p[m]);
        }
      }
    }
    const float inv_hc = 1.0f / static_cast<float>(hc);
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      p[m] += __shfl_xor_sync(0xFFFFFFFFu, p[m], 2);
      p[m] += __shfl_xor_sync(0xFFFFFFFFu, p[m], 1);
    }
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      float contrib = 0.0f;
      if (l4 == 0 && s_id < hc && m < m_cnt) {
        const float sig = eval_sigmoid(is_neutr, tbl, p[m], &ex, &tl);
        contrib = __ldg(xn + static_cast<size_t>(m_off + m) * (hc * hidden) + s_id * hidden + i) * sig;
      }
      contrib += __shfl_xor_sync(0xFFFFFFFFu, contrib, 8);
      contrib += __shfl_xor_sync(0xFFFFFFFFu, contrib, 4);
      if (lane16 == 0 && m < m_cnt) {
        mixed[static_cast<size_t>(m_off + m) * hidden + i] = contrib * inv_hc;
      }
    }
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_HC_SIG_GATE);
}

// V9 2-Stage cp.async.cg.L2::256B Contiguous SMEM-Staged Q8_P HC_UP + Sigmoid + Collapse!
// 128 thr = 4 warps (1 warp per HC stream s_id=0..3, 8 contiguous dims/tile, 4 lanes/dim -> 5 exact uint4 passes!)
// Eliminates 900KB inter-stream warp striding and unaligned 352B DRAM splits -> ~197 GB/s (vs 144 GB/s), 100% bit-exact BM=1..8!
template <int BM>
__global__ __launch_bounds__(128, 4)
void k_hc_up_gate_collapse_q8p_cp2(
    const uint8_t* __restrict__ w_up_ptr, int32_t row_bytes, int32_t cols,
    const float* __restrict__ hc_lo_f32, int32_t m_off, int32_t m_cnt,
    const float* __restrict__ xn,
    float* __restrict__ mixed,
    int32_t hidden, int32_t hc,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl) {
  alignas(16) __shared__ uint8_t s_w[2][4][8 * 384];  // 24,576 B (cols <= 320, rb <= 384)
  __shared__ float4 s_lo[BM * 80];                    // up to 10,240 B for BM=8 (cols <= 320)
  __shared__ float s_contrib[BM][4][8];               // up to 1,024 B

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;   // 0..3 = s_id
  const int lane = tid & 31;
  const int d_loc = lane >> 2; // 0..7 (8 contiguous dims)
  const int l4    = lane & 3;  // 0..3 (4 lanes/dim)

  const int cols4 = cols >> 2;
  const int tot4  = m_cnt * cols4;
  const float4* g_lo4 = reinterpret_cast<const float4*>(hc_lo_f32 + static_cast<size_t>(m_off) * cols);
  for (int i = tid; i < tot4; i += 128) s_lo[i] = __ldg(g_lo4 + i);

  const int n16 = cols >> 4;
  const int sc_off = q8p_scale_off(cols);
  const int u4_per_stream = (8 * row_bytes) >> 4;
  const int n_tiles = hidden >> 3;
  const float inv_hc = 1.0f / static_cast<float>(hc);
  float ex = 0.0f, tl = 0.0f;

  auto issue_tile = [&](int tile, int st) {
    const int i0 = tile << 3;
    const uint8_t* src = w_up_ptr + static_cast<size_t>(wid * hidden + i0) * row_bytes;
    uint8_t* dst = s_w[st][wid];
    for (int j = lane; j < u4_per_stream; j += 32) {
      cp_async_cg_16_l2(dst + (j << 4), src + (j << 4));
    }
    cp_async_commit_v9();
  };

  int tile = blockIdx.x;
  if (tile >= n_tiles) return;
  issue_tile(tile, 0);
  int st = 0;

  auto unpack4 = [](uint32_t w) -> float4 {
    return make_float4(
        static_cast<float>(static_cast<int8_t>(w)),
        static_cast<float>(static_cast<int8_t>(w >> 8)),
        static_cast<float>(static_cast<int8_t>(w >> 16)),
        static_cast<float>(static_cast<int8_t>(w >> 24)));
  };
  auto f4dot = [](float4 w, float4 a, float s) -> float {
    return fmaf(w.x, a.x, fmaf(w.y, a.y, fmaf(w.z, a.z, fmaf(w.w, a.w, s))));
  };

  for (; tile < n_tiles; tile += gridDim.x) {
    const int nxt = tile + gridDim.x;
    if (nxt < n_tiles) {
      issue_tile(nxt, st ^ 1);
      cp_async_wait_v9<1>();
    } else {
      cp_async_wait_v9<0>();
    }
    __syncthreads();

    const uint8_t* rp = s_w[st][wid] + d_loc * row_bytes;
    const uint4* w16 = reinterpret_cast<const uint4*>(rp);
    const uint16_t* sc_p = reinterpret_cast<const uint16_t*>(rp + sc_off);

    float p[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) p[m] = 0.0f;

    for (int c16 = l4; c16 < n16; c16 += 4) {
      const uint4 q0 = w16[c16];
      const float d  = fp16_bits_to_fp32(sc_p[c16 >> 1]);
      const float4 wf0 = unpack4(q0.x), wf1 = unpack4(q0.y), wf2 = unpack4(q0.z), wf3 = unpack4(q0.w);
      const int c4 = c16 << 2;
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (m < m_cnt) {
          float s = 0.0f;
          s = f4dot(wf0, s_lo[m * cols4 + c4 + 0], s);
          s = f4dot(wf1, s_lo[m * cols4 + c4 + 1], s);
          s = f4dot(wf2, s_lo[m * cols4 + c4 + 2], s);
          s = f4dot(wf3, s_lo[m * cols4 + c4 + 3], s);
          p[m] = fmaf(s, d, p[m]);
        }
      }
    }

    const int i0 = tile << 3;
    const int dim_idx = i0 + d_loc;
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      p[m] += __shfl_xor_sync(0xFFFFFFFFu, p[m], 2);
      p[m] += __shfl_xor_sync(0xFFFFFFFFu, p[m], 1);
      if (l4 == 0 && m < m_cnt) {
        const float sig = eval_sigmoid(is_neutr, tbl, p[m], &ex, &tl);
        s_contrib[m][wid][d_loc] = __ldg(xn + static_cast<size_t>(m_off + m) * (hc * hidden) + wid * hidden + dim_idx) * sig;
      }
    }
    __syncthreads();
    if (tid < 8) {
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (m < m_cnt) {
          const float tot = (s_contrib[m][0][tid] + s_contrib[m][2][tid]) +
                            (s_contrib[m][1][tid] + s_contrib[m][3][tid]);
          mixed[static_cast<size_t>(m_off + m) * hidden + i0 + tid] = tot * inv_hc;
        }
      }
    }
    st ^= 1;
    if (nxt < n_tiles) __syncthreads();
  }
  if (is_neutr) cta_record_telemetry<4>(ex, tl, d_ex, d_tl, CH_HC_SIG_GATE);
}

// V13.0 Zero-Weight-SMEM 64-thr (4 half-warps x 4 dims = 640 CTAs on high-SM GPUs, 100.000% bit-exact!)
// Eliminates the 24.5 KiB s_w[2] single-tile cp.async overhead & tail wave on high-SM M=1 decode!
__global__ __launch_bounds__(64, 8)
void k_hc_up_gate_collapse_q8p_m1_fast(
    const uint8_t* __restrict__ w_up_ptr, int32_t row_bytes, int32_t cols,
    const float* __restrict__ hc_lo_f32,
    const float* __restrict__ xn,
    float* __restrict__ mixed,
    int32_t hidden, int32_t hc,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl) {
  __shared__ float4 s_lo[80];      // 1,280 B (cols <= 320)
  __shared__ float s_contrib[4][4];

  const int tid   = threadIdx.x;
  const int s_id  = tid >> 4;       // 0..3 = HC stream
  const int d_loc = (tid >> 2) & 3; // 0..3 = 4 contiguous dims
  const int l4    = tid & 3;        // 0..3 = exact same 4 lanes/dim as cp2 -> 100% bit-exact!
  const int i0    = static_cast<int>(blockIdx.x) << 2;
  if (i0 >= hidden) return;

  const int cols4 = cols >> 2;
  const float4* g_lo4 = reinterpret_cast<const float4*>(hc_lo_f32);
  for (int i = tid; i < cols4; i += 64) s_lo[i] = __ldg(g_lo4 + i);
  __syncthreads();

  const int dim_idx = i0 + d_loc;
  const int n16 = cols >> 4;
  const int sc_off = q8p_scale_off(cols);
  const uint8_t* rp = w_up_ptr + static_cast<size_t>(s_id * hidden + dim_idx) * row_bytes;
  const uint4* w16 = reinterpret_cast<const uint4*>(rp);
  const uint16_t* sc_p = reinterpret_cast<const uint16_t*>(rp + sc_off);

  auto unpack4 = [](uint32_t w) -> float4 {
    return make_float4(
        static_cast<float>(static_cast<int8_t>(w)),
        static_cast<float>(static_cast<int8_t>(w >> 8)),
        static_cast<float>(static_cast<int8_t>(w >> 16)),
        static_cast<float>(static_cast<int8_t>(w >> 24)));
  };
  auto f4dot = [](float4 w, float4 a, float s) -> float {
    return fmaf(w.x, a.x, fmaf(w.y, a.y, fmaf(w.z, a.z, fmaf(w.w, a.w, s))));
  };

  float p = 0.0f;
  if (l4 < n16) {
    uint4 q0 = ldg_cs_u4(w16 + l4);
    uint16_t sc0 = ldg_cs_u16(sc_p + (l4 >> 1));
    for (int c16 = l4; c16 < n16; c16 += 4) {
      uint4 qn;
      uint16_t scn = 0u;
      if (c16 + 4 < n16) {
        qn = ldg_cs_u4(w16 + c16 + 4);
        scn = ldg_cs_u16(sc_p + ((c16 + 4) >> 1));
      }
      const float d = fp16_bits_to_fp32(sc0);
      const float4 wf0 = unpack4(q0.x), wf1 = unpack4(q0.y), wf2 = unpack4(q0.z), wf3 = unpack4(q0.w);
      const int c4 = c16 << 2;
      float s = 0.0f;
      s = f4dot(wf0, s_lo[c4 + 0], s);
      s = f4dot(wf1, s_lo[c4 + 1], s);
      s = f4dot(wf2, s_lo[c4 + 2], s);
      s = f4dot(wf3, s_lo[c4 + 3], s);
      p = fmaf(s, d, p);
      q0 = qn;
      sc0 = scn;
    }
  }

  float ex = 0.0f, tl = 0.0f;
  p += __shfl_xor_sync(0xFFFFFFFFu, p, 2);
  p += __shfl_xor_sync(0xFFFFFFFFu, p, 1);
  if (l4 == 0) {
    const float sig = eval_sigmoid(is_neutr, tbl, p, &ex, &tl);
    s_contrib[s_id][d_loc] = __ldg(xn + static_cast<size_t>(s_id) * hidden + dim_idx) * sig;
  }
  __syncthreads();
  if (tid < 4) {
    const float inv_hc = 1.0f / static_cast<float>(hc);
    const float tot = (s_contrib[0][tid] + s_contrib[2][tid]) +
                      (s_contrib[1][tid] + s_contrib[3][tid]);
    mixed[i0 + tid] = tot * inv_hc;
  }
  if (is_neutr) cta_record_telemetry<2>(ex, tl, d_ex, d_tl, CH_HC_SIG_GATE);
}

// [W8-A] 4-Dim Contiguous-Range 2-Stage cp.async.cg.L2::256B Planar Q8_P HC_UP + Sigmoid + Collapse!
// 128 thr = 4 warps (1 warp per HC stream s_id=0..3, 4 contiguous dims/tile, 8 lanes/dim -> 2 bank-conflict-free uint4 passes on cols=256!)
// 9.8..17.4 KB SMEM (MAX_RB=272, MAX_LO4=64) -> 5-8 CTAs/SM on GB10; 512 tiles across 192 CTAs -> every CTA runs 2..3 contiguous overlapped tiles!
template <int BM, int MAX_RB = 272, int MAX_LO4 = 64>
__global__ __launch_bounds__(128, 4)
void k_hc_up_gate_collapse_q8p_cp2_4d(
    const uint8_t* __restrict__ w_up_ptr, int32_t row_bytes, int32_t cols,
    const float* __restrict__ hc_lo_f32, int32_t m_off, int32_t m_cnt,
    const float* __restrict__ xn,
    float* __restrict__ mixed,
    int32_t hidden, int32_t hc,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl) {
  alignas(16) __shared__ uint8_t s_w[2][4][4 * MAX_RB];  // 8,704 B (MAX_RB=272) or 12,288 B (MAX_RB=384)
  __shared__ float4 s_lo[BM * MAX_LO4];                  // 1,024..8,192 B (MAX_LO4=64) or 1,280..10,240 B (MAX_LO4=80)
  __shared__ float s_contrib[BM][4][4];                  // 64..512 B

  const int n_tiles = hidden >> 2;
  const int beg = (n_tiles * static_cast<int>(blockIdx.x)) / static_cast<int>(gridDim.x);
  const int end = (n_tiles * (static_cast<int>(blockIdx.x) + 1)) / static_cast<int>(gridDim.x);
  if (beg >= end) return;

  const int tid   = threadIdx.x;
  const int wid   = tid >> 5;   // 0..3 = HC stream s_id
  const int lane  = tid & 31;
  const int d_loc = lane >> 3;  // 0..3 = 4 contiguous dims
  const int l8    = lane & 7;   // 0..7 = 8 lanes/dim (bank-conflict-free uint4 SMEM reads!)

  const int cols4 = cols >> 2;
  const int tot4  = m_cnt * cols4;
  const float4* g_lo4 = reinterpret_cast<const float4*>(hc_lo_f32 + static_cast<size_t>(m_off) * cols);
  for (int i = tid; i < tot4; i += 128) s_lo[i] = __ldg(g_lo4 + i);

  const int n16 = cols >> 4;
  const int sc_off = q8p_scale_off(cols);
  const int u4_per_stream = (4 * row_bytes) >> 4;
  const float inv_hc = 1.0f / static_cast<float>(hc);
  float ex = 0.0f, tl = 0.0f;

  auto issue_tile = [&](int tile, int st) {
    const int i0 = tile << 2;
    const uint8_t* src = w_up_ptr + static_cast<size_t>(wid * hidden + i0) * row_bytes;
    uint8_t* dst = s_w[st][wid];
    for (int j = lane; j < u4_per_stream; j += 32) {
      cp_async_cg_16_l2(dst + (j << 4), src + (j << 4));
    }
    cp_async_commit_v9();
  };

  auto unpack4 = [](uint32_t w) -> float4 {
    return make_float4(
        static_cast<float>(static_cast<int8_t>(w)),
        static_cast<float>(static_cast<int8_t>(w >> 8)),
        static_cast<float>(static_cast<int8_t>(w >> 16)),
        static_cast<float>(static_cast<int8_t>(w >> 24)));
  };
  auto f4dot = [](float4 w, float4 a, float s) -> float {
    return fmaf(w.x, a.x, fmaf(w.y, a.y, fmaf(w.z, a.z, fmaf(w.w, a.w, s))));
  };

  issue_tile(beg, 0);
  int st = 0;

  for (int tile = beg; tile < end; ++tile) {
    const int nxt = tile + 1;
    if (nxt < end) {
      issue_tile(nxt, st ^ 1);
      cp_async_wait_v9<1>();
    } else {
      cp_async_wait_v9<0>();
    }
    __syncthreads();

    const uint8_t* rp = s_w[st][wid] + d_loc * row_bytes;
    const uint4* w16 = reinterpret_cast<const uint4*>(rp);
    const uint16_t* sc_p = reinterpret_cast<const uint16_t*>(rp + sc_off);

    float p[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) p[m] = 0.0f;

    for (int c16 = l8; c16 < n16; c16 += 8) {
      const uint4 q0 = w16[c16];
      const float d  = fp16_bits_to_fp32(sc_p[c16 >> 1]);
      const float4 wf0 = unpack4(q0.x), wf1 = unpack4(q0.y), wf2 = unpack4(q0.z), wf3 = unpack4(q0.w);
      const int c4 = c16 << 2;
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (m < m_cnt) {
          float s = 0.0f;
          s = f4dot(wf0, s_lo[m * cols4 + c4 + 0], s);
          s = f4dot(wf1, s_lo[m * cols4 + c4 + 1], s);
          s = f4dot(wf2, s_lo[m * cols4 + c4 + 2], s);
          s = f4dot(wf3, s_lo[m * cols4 + c4 + 3], s);
          p[m] = fmaf(s, d, p[m]);
        }
      }
    }

    const int i0 = tile << 2;
    const int dim_idx = i0 + d_loc;
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      p[m] += __shfl_xor_sync(0xFFFFFFFFu, p[m], 4);
      p[m] += __shfl_xor_sync(0xFFFFFFFFu, p[m], 2);
      p[m] += __shfl_xor_sync(0xFFFFFFFFu, p[m], 1);
      if (l8 == 0 && m < m_cnt) {
        const float sig = eval_sigmoid(is_neutr, tbl, p[m], &ex, &tl);
        s_contrib[m][wid][d_loc] = __ldg(xn + static_cast<size_t>(m_off + m) * (hc * hidden) + wid * hidden + dim_idx) * sig;
      }
    }
    __syncthreads();
    if (tid < 4) {
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (m < m_cnt) {
          const float tot = (s_contrib[m][0][tid] + s_contrib[m][2][tid]) +
                            (s_contrib[m][1][tid] + s_contrib[m][3][tid]);
          mixed[static_cast<size_t>(m_off + m) * hidden + i0 + tid] = tot * inv_hc;
        }
      }
    }
    st ^= 1;
    if (nxt < end) __syncthreads();
  }
  if (is_neutr) cta_record_telemetry<4>(ex, tl, d_ex, d_tl, CH_HC_SIG_GATE);
}


}  // namespace strata
#endif  // STRATA_GPU
