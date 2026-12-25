// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/common/ggml_quant_kernels.cuh.
#pragma once

#ifdef STRATA_GPU
namespace strata {

// V9/V12.9 Single-Token (M=1) 2-Stage cp.async.cg.L2::256B MoE Gate||Up + SwiGLU!
// USE_STATIC=true eliminates global ws_ctr atomic contention on high-SM GPUs!
// Per-expert exactness verifier for on-load NVFP4 -> Planar-P6 repack (Grid: n_experts, Block: 256)
__global__ __launch_bounds__(256)
void k_check_nvfp4_slab_p6(
    const uint8_t* __restrict__ src_slab,
    int32_t n_experts, int32_t rows_per_exp, int32_t cols, int32_t src_rb,
    float* __restrict__ out_exp_s2,
    uint8_t* __restrict__ out_exp_base_off,
    int32_t* __restrict__ out_fail_flag) {
  const int e = static_cast<int>(blockIdx.x);
  if (e >= n_experts) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int sc_off = nvfp4_scale_off(cols);
  const int s2_off = nvfp4_s2_off(cols);
  const int ns = cols >> 4;
  const size_t exp_stride = static_cast<size_t>(rows_per_exp) * static_cast<size_t>(src_rb);
  const uint8_t* exp_p = src_slab + static_cast<size_t>(e) * exp_stride;

  const uint32_t s2_ref_u = *reinterpret_cast<const uint32_t*>(exp_p + s2_off);
  int loc_min = static_cast<int>(p6::kP6MaxQwenScaleByte);
  int loc_max = 0;
  int loc_bad = 0;

  for (int r = tid; r < rows_per_exp; r += 256) {
    const uint8_t* rp = exp_p + static_cast<size_t>(r) * static_cast<size_t>(src_rb);
    const uint32_t s2_u = *reinterpret_cast<const uint32_t*>(rp + s2_off);
    if (s2_u != s2_ref_u) loc_bad = 1;
    const uint8_t* sc = rp + sc_off;
    for (int k = 0; k < ns; ++k) {
      const uint8_t b = sc[k];
      if (b > p6::kP6MaxQwenScaleByte) {
        loc_bad = 1;
      } else {
        const int bv = static_cast<int>(b);
        if (bv < loc_min) loc_min = bv;
        if (bv > loc_max) loc_max = bv;
      }
    }
  }

  __shared__ int s_min[8], s_max[8], s_bad[8];
  const int wid = tid >> 5;
  const int lane = tid & 31;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    loc_min = min(loc_min, __shfl_down_sync(0xFFFFFFFFu, loc_min, off));
    loc_max = max(loc_max, __shfl_down_sync(0xFFFFFFFFu, loc_max, off));
    loc_bad |= __shfl_down_sync(0xFFFFFFFFu, loc_bad, off);
  }
  if (lane == 0) {
    s_min[wid] = loc_min;
    s_max[wid] = loc_max;
    s_bad[wid] = loc_bad;
  }
  __syncthreads();
  if (tid == 0) {
    int f_min = s_min[0], f_max = s_max[0], f_bad = s_bad[0];
    for (int w = 1; w < 8; ++w) {
      f_min = min(f_min, s_min[w]);
      f_max = max(f_max, s_max[w]);
      f_bad |= s_bad[w];
    }
    if (f_bad != 0 || f_min > f_max || (f_max - f_min) > static_cast<int>(p6::kP6MaxCode)) {
      atomicOr(out_fail_flag, 1);
      out_exp_base_off[e] = 0u;
    } else {
      out_exp_base_off[e] = static_cast<uint8_t>(f_min);
    }
    out_exp_s2[e] = *reinterpret_cast<const float*>(&s2_ref_u);
  }
}

// On-GPU 100% Bit-Exact NVFP4 -> Planar-P6 Repacker (Grid: dim3(rows_per_exp, n_experts), Block: 128)
__global__ __launch_bounds__(128)
void k_pack_nvfp4_to_planar_p6(
    const uint8_t* __restrict__ src_slab,
    uint8_t* __restrict__ dst_slab,
    const uint8_t* __restrict__ exp_base_off,
    int32_t n_experts, int32_t rows_per_exp, int32_t cols, int32_t src_rb) {
  const int r = static_cast<int>(blockIdx.x);
  const int e = static_cast<int>(blockIdx.y);
  if (r >= rows_per_exp || e >= n_experts) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int q_rb = cols >> 1;
  const int s6_rb = nvfp4_p6_s6_row_bytes(cols);
  const int dst_rb = q_rb + s6_rb;
  const size_t src_exp_stride = static_cast<size_t>(rows_per_exp) * static_cast<size_t>(src_rb);
  const size_t dst_exp_stride = static_cast<size_t>(rows_per_exp) * static_cast<size_t>(dst_rb);
  const uint8_t* src_rp = src_slab + static_cast<size_t>(e) * src_exp_stride + static_cast<size_t>(r) * static_cast<size_t>(src_rb);
  uint8_t* dst_exp = dst_slab + static_cast<size_t>(e) * dst_exp_stride;

  // 1. Copy FP4 nibbles to 256B-aligned Q_plane [rows_per_exp, q_rb]
  const int q_u4 = q_rb >> 4;
  const uint4* sq = reinterpret_cast<const uint4*>(src_rp);
  uint4* dq = reinterpret_cast<uint4*>(dst_exp + static_cast<size_t>(r) * static_cast<size_t>(q_rb));
  for (int i = tid; i < q_u4; i += 128) dq[i] = sq[i];

  // 2. Pack groups of 16 E4M3 scales -> 3 uint32_t (96 bits) into S6_plane [rows_per_exp, s6_rb]
  const int n_g16 = cols >> 8;  // cols / 256 (each group = 16 blocks of 16 weights = 256 weights)
  if (tid < n_g16) {
    const uint8_t bo = exp_base_off[e];
    const uint8_t* sc = src_rp + nvfp4_scale_off(cols) + tid * p6::kP6ScalesPerGroup;
    uint32_t w0 = 0u, w1 = 0u, w2 = 0u;
    p6::p6_pack16_codes(sc, bo, w0, w1, w2);
    uint32_t* ds = reinterpret_cast<uint32_t*>(
        dst_exp + static_cast<size_t>(rows_per_exp) * static_cast<size_t>(q_rb) +
        static_cast<size_t>(r) * static_cast<size_t>(s6_rb)) + tid * 3;
    ds[0] = w0;
    ds[1] = w1;
    ds[2] = w2;
  }
}

template <bool USE_STATIC = false, bool P6 = false>
__global__ __launch_bounds__(256, 2)
void k_moe_gate_up_swiglu_nvfp4_m1_cp2(
    const uint8_t* __restrict__ gate_base, int32_t gate_rb, int64_t gate_exp_bytes,
    const uint8_t* __restrict__ up_base,   int32_t up_rb,   int64_t up_exp_bytes,
    const uint8_t* const* __restrict__ slot_gate_ptrs,
    const uint8_t* const* __restrict__ slot_up_ptrs,
    const int32_t* __restrict__ sel_ids, const int32_t* __restrict__ subset_k,
    int32_t n_sub, int32_t inter, int32_t hidden,
    const float* __restrict__ x_f32, float* __restrict__ act_f32,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    int32_t ws_slot = 0,
    const float* __restrict__ gate_p6_s2 = nullptr, const uint8_t* __restrict__ gate_p6_bo = nullptr,
    const float* __restrict__ up_p6_s2 = nullptr,   const uint8_t* __restrict__ up_p6_bo = nullptr) {
  int32_t* const ws_ctr = g_strata_ws_ctr + ((ws_slot & 7) << 3);
  alignas(16) __shared__ uint8_t s_gu[2][8 * 1456];
  __shared__ float s_x_full[5][16][33];
  __shared__ float s_up[4];
  __shared__ int s_tile;

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int nb16   = hidden >> 4;
  const int cols4  = hidden >> 2;
  const int q_rb   = hidden >> 1;
  const int s6_rb  = nvfp4_p6_s6_row_bytes(hidden);
  const int sc_off = nvfp4_scale_off(hidden);
  const int s2_off = nvfp4_s2_off(hidden);
  const float4* x4 = reinterpret_cast<const float4*>(x_f32);

  for (int j = tid; j < cols4; j += 256) {
    const int blk16 = j >> 2;
    const int t_idx = blk16 >> 5;
    const int sl    = blk16 & 31;
    const int sq    = (j & 3) << 2;
    const float4 xv = __ldg(x4 + j);
    s_x_full[t_idx][sq + 0][sl] = xv.x;
    s_x_full[t_idx][sq + 1][sl] = xv.y;
    s_x_full[t_idx][sq + 2][sl] = xv.z;
    s_x_full[t_idx][sq + 3][sl] = xv.w;
  }

  const int r_tiles   = inter >> 2;
  int active_sub = n_sub;
  if (!slot_gate_ptrs && !slot_up_ptrs) {
    int c = 0;
    for (int i = 0; i < n_sub; ++i) {
      const int kk = subset_k ? subset_k[i] : i;
      if (sel_ids[kk] >= 0) ++c;
      else break;
    }
    active_sub = c;
  }
  const int tot_tiles = active_sub * r_tiles;
  const int u4_half   = (4 * gate_rb) >> 4;
  const int q_u4_h    = (4 * q_rb) >> 4;
  const int s6_u4_h   = (4 * s6_rb) >> 4;
  const bool is_u     = (tid >= 128);
  const int t128      = tid & 127;
  const int n_k_tiles = (nb16 + 31) >> 5;
  float ex = 0.0f, tl = 0.0f;

  auto issue_tile = [&](int tile, int st) {
    const int ki = tile / r_tiles;
    const int rt = tile - ki * r_tiles;
    const int k  = subset_k ? subset_k[ki] : ki;
    const uint8_t* exp_p = is_u
        ? (slot_up_ptrs   ? slot_up_ptrs[k]   : (up_base   + static_cast<size_t>(sel_ids[k]) * up_exp_bytes))
        : (slot_gate_ptrs ? slot_gate_ptrs[k] : (gate_base + static_cast<size_t>(sel_ids[k]) * gate_exp_bytes));
    uint8_t* dst = s_gu[st] + (is_u ? (4 * gate_rb) : 0);
    if constexpr (P6) {
      const uint8_t* q_src  = exp_p + static_cast<size_t>(rt << 2) * q_rb;
      const uint8_t* s6_src = exp_p + static_cast<size_t>(inter) * q_rb + static_cast<size_t>(rt << 2) * s6_rb;
      for (int i = t128; i < q_u4_h; i += 128)  cp_async_cg_16_l2(dst + (i << 4), q_src + (i << 4));
      for (int i = t128; i < s6_u4_h; i += 128) cp_async_cg_16_l2(dst + (4 * q_rb) + (i << 4), s6_src + (i << 4));
    } else {
      const uint8_t* src = exp_p + static_cast<size_t>(rt << 2) * gate_rb;
      for (int i = t128; i < u4_half; i += 128) cp_async_cg_16_l2(dst + (i << 4), src + (i << 4));
    }
    cp_async_commit_v9();
  };

  int tile = USE_STATIC ? static_cast<int>(blockIdx.x) : grab_ws_tile(ws_ctr, &s_tile);
  if (tile < tot_tiles) {
    issue_tile(tile, 0);
    int st = 0;
    for (;;) {
      const int nxt = USE_STATIC ? (tile + static_cast<int>(gridDim.x)) : grab_ws_tile(ws_ctr, &s_tile);
      if (nxt < tot_tiles) { issue_tile(nxt, st ^ 1); cp_async_wait_v9<1>(); }
      else                 { cp_async_wait_v9<0>(); }
      __syncthreads();

      const int ki_cur = tile / r_tiles;
      const int rt_cur = tile - ki_cur * r_tiles;
      const int k_cur  = subset_k ? subset_k[ki_cur] : ki_cur;
      float s2;
      uint8_t bo = 0u;
      const uint8_t* qp;
      const uint32_t* s32 = nullptr;
      if constexpr (P6) {
        const int eid_cur = sel_ids[k_cur];
        const int w4 = wid & 3;
        uint8_t* half_p = s_gu[st] + ((wid >= 4) ? (4 * gate_rb) : 0);
        qp  = half_p + w4 * q_rb;
        s32 = reinterpret_cast<const uint32_t*>(half_p + 4 * q_rb + w4 * s6_rb);
        s2  = (wid >= 4) ? __ldg(up_p6_s2 + eid_cur) : __ldg(gate_p6_s2 + eid_cur);
        bo  = (wid >= 4) ? __ldg(up_p6_bo + eid_cur) : __ldg(gate_p6_bo + eid_cur);
      } else {
        qp = s_gu[st] + wid * gate_rb;
        s2 = *reinterpret_cast<const float*>(qp + s2_off);
      }
      float acc = 0.0f;
      for (int t = 0; t < n_k_tiles; ++t) {
        const int k_blk = (t << 5) + lane;
        if (k_blk < nb16) {
          const uint2 qw = *reinterpret_cast<const uint2*>(qp + (k_blk << 3));
          const uint8_t sc_b = P6 ? nvfp4_p6_get_u8(s32, k_blk, bo) : qp[sc_off + k_blk];
          const float bs = fp8_scale_to_f32_for_fp4(sc_b);
          float xv[16];
          #pragma unroll
          for (int q = 0; q < 16; ++q) xv[q] = s_x_full[t][q][lane];
          acc = fmaf(dot_nvfp4_u2_f16_for_scale(qw, xv), bs, acc);
        }
      }
      const float v = warp_reduce_sum(acc) * s2;
      if (lane == 0 && wid >= 4) s_up[wid - 4] = v;
      __syncthreads();
      if (lane == 0 && wid < 4) {
        act_f32[static_cast<size_t>(k_cur) * inter + (rt_cur << 2) + wid] =
            eval_silu(is_neutr, tbl, v, &ex, &tl) * s_up[wid];
      }
      if (nxt >= tot_tiles) break;
      if constexpr (USE_STATIC) __syncthreads();
      tile = nxt;
      st ^= 1;
    }
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_MOE_MLP);
  if constexpr (!USE_STATIC) finish_ws_tile(ws_ctr);
}

// V9/V12.9 Single-Token (M=1) 2-Stage cp.async.cg.L2::256B MoE Down Projection (supports inter <= 768, rb <= 448!)
template <bool USE_STATIC = false, bool P6 = false>
__global__ __launch_bounds__(256, 3)
void k_moe_down_proj_nvfp4_m1_cp2(
    const uint8_t* __restrict__ down_base, int32_t down_rb, int64_t down_exp_bytes,
    const uint8_t* const* __restrict__ slot_down_ptrs,
    const int32_t* __restrict__ sel_ids, const int32_t* __restrict__ subset_k,
    int32_t n_sub, int32_t hidden, int32_t inter,
    const float* __restrict__ act_f32, float* __restrict__ moe_down_tmp,
    int32_t ws_slot = 0,
    const float* __restrict__ down_p6_s2 = nullptr, const uint8_t* __restrict__ down_p6_bo = nullptr) {
  int32_t* const ws_ctr = g_strata_ws_ctr + ((ws_slot & 7) << 3);
  alignas(16) __shared__ uint8_t s_w[2][16 * 448];  // 14,336 B (supports inter <= 768, rb <= 448!)
  __shared__ float s_xa[3][16][17];
  __shared__ int s_tile;

  const int tid    = threadIdx.x;
  const int hw     = tid >> 4;
  const int lane16 = tid & 15;
  const int nb16   = inter >> 4;
  const int inter4 = inter >> 2;
  const int q_rb   = inter >> 1;
  const int s6_rb  = nvfp4_p6_s6_row_bytes(inter);
  const int sc_off = nvfp4_scale_off(inter);
  const int s2_off = nvfp4_s2_off(inter);
  const int r_tiles   = hidden >> 4;
  int active_sub = n_sub;
  if (!slot_down_ptrs) {
    int c = 0;
    for (int i = 0; i < n_sub; ++i) {
      const int kk = subset_k ? subset_k[i] : i;
      if (sel_ids[kk] >= 0) ++c;
      else break;
    }
    active_sub = c;
  }
  const int tot_tiles = active_sub * r_tiles;
  const int u4_cnt    = (16 * down_rb) >> 4;
  const int q_u4_cnt  = (16 * q_rb) >> 4;
  const int s6_u4_cnt = (16 * s6_rb) >> 4;

  auto issue_w = [&](int tile, int st) {
    const int ki = tile / r_tiles;
    const int rt = tile - ki * r_tiles;
    const int k  = subset_k ? subset_k[ki] : ki;
    const uint8_t* d_exp = slot_down_ptrs ? slot_down_ptrs[k] : (down_base + static_cast<size_t>(sel_ids[k]) * down_exp_bytes);
    uint8_t* dst = s_w[st];
    if constexpr (P6) {
      const uint8_t* q_src  = d_exp + static_cast<size_t>(rt << 4) * q_rb;
      const uint8_t* s6_src = d_exp + static_cast<size_t>(hidden) * q_rb + static_cast<size_t>(rt << 4) * s6_rb;
      for (int i = tid; i < q_u4_cnt; i += 256) cp_async_cg_16_l2(dst + (i << 4), q_src + (i << 4));
      if (tid < s6_u4_cnt) cp_async_cg_16_l2(dst + (16 * q_rb) + (tid << 4), s6_src + (tid << 4));
    } else {
      const uint8_t* src = d_exp + static_cast<size_t>(rt << 4) * down_rb;
      if (tid < u4_cnt) cp_async_cg_16_l2(dst + (tid << 4), src + (tid << 4));
      if (tid + 256 < u4_cnt) cp_async_cg_16_l2(dst + ((tid + 256) << 4), src + ((tid + 256) << 4));
    }
    cp_async_commit_v9();
  };

  int tile = USE_STATIC ? static_cast<int>(blockIdx.x) : grab_ws_tile(ws_ctr, &s_tile);
  if (tile < tot_tiles) {
    issue_w(tile, 0);
    int st = 0;
    int last_k = -1;
    for (;;) {
      const int nxt = USE_STATIC ? (tile + static_cast<int>(gridDim.x)) : grab_ws_tile(ws_ctr, &s_tile);
      if (nxt < tot_tiles) { issue_w(nxt, st ^ 1); cp_async_wait_v9<1>(); }
      else                 { cp_async_wait_v9<0>(); }

      const int ki = tile / r_tiles;
      const int rt = tile - ki * r_tiles;
      const int k  = subset_k ? subset_k[ki] : ki;
      if (k != last_k) {
        const float4* x4 = reinterpret_cast<const float4*>(act_f32 + static_cast<size_t>(k) * inter);
        if (tid < inter4) {
          const int blk16  = tid >> 2;
          const int t_idx  = blk16 >> 4;
          const int s_lane = blk16 & 15;
          const int s_q4   = (tid & 3) << 2;
          const float4 xv  = __ldg(x4 + tid);
          s_xa[t_idx][s_q4 + 0][s_lane] = xv.x;
          s_xa[t_idx][s_q4 + 1][s_lane] = xv.y;
          s_xa[t_idx][s_q4 + 2][s_lane] = xv.z;
          s_xa[t_idx][s_q4 + 3][s_lane] = xv.w;
        }
        last_k = k;
      }
      __syncthreads();

      const uint8_t* qp;
      const uint32_t* s32 = nullptr;
      float s2;
      uint8_t bo = 0u;
      if constexpr (P6) {
        const int eid_cur = sel_ids[k];
        qp  = s_w[st] + hw * q_rb;
        s32 = reinterpret_cast<const uint32_t*>(s_w[st] + 16 * q_rb + hw * s6_rb);
        s2  = __ldg(down_p6_s2 + eid_cur);
        bo  = __ldg(down_p6_bo + eid_cur);
      } else {
        qp = s_w[st] + hw * down_rb;
        s2 = *reinterpret_cast<const float*>(qp + s2_off);
      }
      float acc = 0.0f;
      #pragma unroll
      for (int ti = 0; ti < 3; ++ti) {
        const int k_blk = (ti << 4) + lane16;
        if (k_blk < nb16) {
          const uint2 qw = *reinterpret_cast<const uint2*>(qp + (k_blk << 3));
          const uint8_t sc_b = P6 ? nvfp4_p6_get_u8(s32, k_blk, bo) : qp[sc_off + k_blk];
          const float bs = fp8_scale_to_f32_for_fp4(sc_b);
          float xv[16];
          #pragma unroll
          for (int q = 0; q < 16; ++q) xv[q] = s_xa[ti][q][lane16];
          acc = fmaf(dot_nvfp4_u2_f16_for_scale(qw, xv), bs, acc);
        }
      }
      acc += __shfl_down_sync(0xFFFFFFFFu, acc, 8);
      acc += __shfl_down_sync(0xFFFFFFFFu, acc, 4);
      acc += __shfl_down_sync(0xFFFFFFFFu, acc, 2);
      acc += __shfl_down_sync(0xFFFFFFFFu, acc, 1);
      if (lane16 == 0) moe_down_tmp[static_cast<size_t>(k) * hidden + (rt << 4) + hw] = acc * s2;

      if (nxt >= tot_tiles) break;
      if constexpr (USE_STATIC) __syncthreads();
      tile = nxt;
      st ^= 1;
    }
  }
  if constexpr (!USE_STATIC) finish_ws_tile(ws_ctr);
}

// [W8-A] Zero-Atomic Contiguous-Range 2-Stage cp.async.cg.L2::256B M=1 MoE Gate||Up + SwiGLU (+ Optional Fused Shared Expert & Gate Scalar!)
// Eliminates 40,960 global atomicAdd stalls/step + 40 copy_stream forks/joins/shexp GU launches!
// MAX_RB=1168, MAX_KT=4 -> 26.5 KB SMEM -> 3 CTAs/SM (144 CTAs = 24 warps/SM on GB10; 1152 tiles / 144 = exact 8.000 contiguous tiles/CTA!).
template <bool P6 = false, int MAX_RB = 1168, int MAX_KT = 4>
__global__ __launch_bounds__(256, (MAX_RB <= 1168) ? 3 : 2)
void k_moe_gate_up_swiglu_nvfp4_m1_cp2_w8(
    const uint8_t* __restrict__ gate_base, int32_t gate_rb, int64_t gate_exp_bytes,
    const uint8_t* __restrict__ up_base,   int32_t up_rb,   int64_t up_exp_bytes,
    const uint8_t* const* __restrict__ slot_gate_ptrs,
    const uint8_t* const* __restrict__ slot_up_ptrs,
    const int32_t* __restrict__ sel_ids, const int32_t* __restrict__ subset_k,
    int32_t n_sub, int32_t inter, int32_t hidden,
    const float* __restrict__ x_f32, float* __restrict__ act_f32,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    const float* __restrict__ gate_p6_s2 = nullptr, const uint8_t* __restrict__ gate_p6_bo = nullptr,
    const float* __restrict__ up_p6_s2 = nullptr,   const uint8_t* __restrict__ up_p6_bo = nullptr,
    const uint8_t* __restrict__ sh_g_ptr = nullptr, int32_t sh_g_rb = 0,
    uint8_t sh_g_p6 = 0u, uint8_t sh_g_bo = 0u, float sh_g_us2 = 0.0f,
    const uint8_t* __restrict__ sh_u_ptr = nullptr, int32_t sh_u_rb = 0,
    uint8_t sh_u_p6 = 0u, uint8_t sh_u_bo = 0u, float sh_u_us2 = 0.0f,
    float* __restrict__ sh_act_f32 = nullptr,
    const float* __restrict__ sh_gate_w = nullptr, float* __restrict__ sh_gate_s = nullptr,
    uint8_t moe_ef = 0u,
    uint8_t shexp_first = 0u) {
  alignas(16) __shared__ uint8_t s_gu[2][8 * MAX_RB];
  __shared__ float s_x_full[MAX_KT][16][33];
  __shared__ float s_up[4];
  __shared__ float s_gs[8];

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int nb16   = hidden >> 4;
  const int cols4  = hidden >> 2;
  const int q_rb   = hidden >> 1;
  const int s6_rb  = nvfp4_p6_s6_row_bytes(hidden);
  const int sc_off = nvfp4_scale_off(hidden);
  const int s2_off = nvfp4_s2_off(hidden);
  const uint64_t ef_pol = moe_ef ? strata_l2_evict_first_policy() : 0ULL;
  const float4* x4 = reinterpret_cast<const float4*>(x_f32);
  float ex = 0.0f, tl = 0.0f;

  // [M9-1A] Wait on preceding router/HC_UP before reading x_f32 & sel_ids
  strata_pdl_wait();

  const bool do_gs = (blockIdx.x == 0 && sh_gate_w != nullptr && sh_gate_s != nullptr);
  const float4* gsw4 = do_gs ? reinterpret_cast<const float4*>(sh_gate_w) : nullptr;
  float gs_acc = 0.0f;
  for (int j = tid; j < cols4; j += 256) {
    const int blk16 = j >> 2;
    const int t_idx = blk16 >> 5;
    const int sl    = blk16 & 31;
    const int sq    = (j & 3) << 2;
    const float4 xv = __ldg(x4 + j);
    s_x_full[t_idx][sq + 0][sl] = xv.x;
    s_x_full[t_idx][sq + 1][sl] = xv.y;
    s_x_full[t_idx][sq + 2][sl] = xv.z;
    s_x_full[t_idx][sq + 3][sl] = xv.w;
    if (do_gs) {
      const float4 wv = ldg_cs_f4(gsw4 + j);
      gs_acc = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, gs_acc))));
    }
  }
  if (do_gs) {
    const float gv = warp_reduce_sum(gs_acc);
    if (lane == 0) s_gs[wid] = gv;
    __syncthreads();
    if (tid == 0) {
      const float tot = s_gs[0] + s_gs[1] + s_gs[2] + s_gs[3] +
                        s_gs[4] + s_gs[5] + s_gs[6] + s_gs[7];
      sh_gate_s[0] = eval_sigmoid(is_neutr, tbl, tot, &ex, &tl);
    }
  }

  const int r_tiles = inter >> 2;
  int active_sub = n_sub;
  if (!slot_gate_ptrs && !slot_up_ptrs) {
    int c = 0;
    for (int i = 0; i < n_sub; ++i) {
      const int kk = subset_k ? subset_k[i] : i;
      if (sel_ids[kk] >= 0) ++c;
      else break;
    }
    active_sub = c;
  }
  const bool has_sh = (sh_g_ptr != nullptr && sh_u_ptr != nullptr && sh_act_f32 != nullptr);
  const int tot_exps  = active_sub + (has_sh ? 1 : 0);
  const int tot_tiles = tot_exps * r_tiles;
  const int beg = (tot_tiles * static_cast<int>(blockIdx.x)) / static_cast<int>(gridDim.x);
  const int end = (tot_tiles * (static_cast<int>(blockIdx.x) + 1)) / static_cast<int>(gridDim.x);
  if (beg >= end) {
    if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_MOE_MLP);
    return;
  }

  const int u4_half   = (4 * gate_rb) >> 4;
  const int q_u4_h    = (4 * q_rb) >> 4;
  const int s6_u4_h   = (4 * s6_rb) >> 4;
  const bool is_u     = (tid >= 128);
  const int t128      = tid & 127;
  const int n_k_tiles = (nb16 + 31) >> 5;

  auto issue_tile = [&](int tile, int st) {
    const int orig_ki = tile / r_tiles;
    const int rt = tile - orig_ki * r_tiles;
    const int ki = (has_sh && shexp_first) ? ((orig_ki == 0) ? active_sub : (orig_ki - 1)) : orig_ki;
    uint8_t* dst = s_gu[st] + (is_u ? (4 * MAX_RB) : 0);
    if (has_sh && ki == active_sub) {
      const uint8_t* exp_p = is_u ? sh_u_ptr : sh_g_ptr;
      const bool sh_p6 = ((is_u ? sh_u_p6 : sh_g_p6) != 0u);
      if (sh_p6) {
        const uint8_t* q_src  = exp_p + static_cast<size_t>(rt << 2) * q_rb;
        const uint8_t* s6_src = exp_p + static_cast<size_t>(inter) * q_rb + static_cast<size_t>(rt << 2) * s6_rb;
        for (int i = t128; i < q_u4_h;  i += 128) cp_async_cg_16_l2(dst + (i << 4), q_src + (i << 4));
        for (int i = t128; i < s6_u4_h; i += 128) cp_async_cg_16_l2(dst + (4 * q_rb) + (i << 4), s6_src + (i << 4));
      } else {
        const int32_t srb = is_u ? sh_u_rb : sh_g_rb;
        const int su4 = (4 * srb) >> 4;
        const uint8_t* src = exp_p + static_cast<size_t>(rt << 2) * srb;
        for (int i = t128; i < su4; i += 128) cp_async_cg_16_l2(dst + (i << 4), src + (i << 4));
      }
    } else {
      const int k = subset_k ? subset_k[ki] : ki;
      const uint8_t* exp_p = is_u
          ? (slot_up_ptrs   ? slot_up_ptrs[k]   : (up_base   + static_cast<size_t>(sel_ids[k]) * up_exp_bytes))
          : (slot_gate_ptrs ? slot_gate_ptrs[k] : (gate_base + static_cast<size_t>(sel_ids[k]) * gate_exp_bytes));
      if constexpr (P6) {
        const uint8_t* q_src  = exp_p + static_cast<size_t>(rt << 2) * q_rb;
        const uint8_t* s6_src = exp_p + static_cast<size_t>(inter) * q_rb + static_cast<size_t>(rt << 2) * s6_rb;
        for (int i = t128; i < q_u4_h;  i += 128) cp_async_cg_16_moe_ef(dst + (i << 4), q_src + (i << 4), ef_pol);
        for (int i = t128; i < s6_u4_h; i += 128) cp_async_cg_16_moe_ef(dst + (4 * q_rb) + (i << 4), s6_src + (i << 4), ef_pol);
      } else {
        const uint8_t* src = exp_p + static_cast<size_t>(rt << 2) * gate_rb;
        for (int i = t128; i < u4_half; i += 128) cp_async_cg_16_moe_ef(dst + (i << 4), src + (i << 4), ef_pol);
      }
    }
    cp_async_commit_v9();
  };

  issue_tile(beg, 0);
  int st = 0;

  for (int tile = beg; tile < end; ++tile) {
    const int nxt = tile + 1;
    if (nxt < end) { issue_tile(nxt, st ^ 1); cp_async_wait_v9<1>(); }
    else           { cp_async_wait_v9<0>(); }
    __syncthreads();

    const int orig_ki_cur = tile / r_tiles;
    const int rt_cur = tile - orig_ki_cur * r_tiles;
    const int ki_cur = (has_sh && shexp_first) ? ((orig_ki_cur == 0) ? active_sub : (orig_ki_cur - 1)) : orig_ki_cur;
    const bool is_sh = (has_sh && ki_cur == active_sub);
    const int w4 = wid & 3;
    uint8_t* half_p = s_gu[st] + ((wid >= 4) ? (4 * MAX_RB) : 0);

    bool cur_p6;
    const uint8_t* qp;
    const uint32_t* s32 = nullptr;
    float s2;
    uint8_t bo = 0u;
    int k_cur = 0;
    if (is_sh) {
      cur_p6 = (((wid >= 4) ? sh_u_p6 : sh_g_p6) != 0u);
      const int32_t srb = (wid >= 4) ? sh_u_rb : sh_g_rb;
      const float sus2  = (wid >= 4) ? sh_u_us2 : sh_g_us2;
      qp  = cur_p6 ? (half_p + w4 * q_rb) : (half_p + w4 * srb);
      s32 = cur_p6 ? reinterpret_cast<const uint32_t*>(half_p + 4 * q_rb + w4 * s6_rb) : nullptr;
      s2  = (cur_p6 || sus2 > 0.0f) ? sus2 : (*reinterpret_cast<const float*>(qp + s2_off));
      bo  = cur_p6 ? ((wid >= 4) ? sh_u_bo : sh_g_bo) : 0u;
    } else {
      k_cur = subset_k ? subset_k[ki_cur] : ki_cur;
      cur_p6 = P6;
      if constexpr (P6) {
        const int eid_cur = sel_ids[k_cur];
        qp  = half_p + w4 * q_rb;
        s32 = reinterpret_cast<const uint32_t*>(half_p + 4 * q_rb + w4 * s6_rb);
        s2  = (wid >= 4) ? __ldg(up_p6_s2 + eid_cur) : __ldg(gate_p6_s2 + eid_cur);
        bo  = (wid >= 4) ? __ldg(up_p6_bo + eid_cur) : __ldg(gate_p6_bo + eid_cur);
      } else {
        qp = half_p + w4 * gate_rb;
        s2 = *reinterpret_cast<const float*>(qp + s2_off);
      }
    }

    float acc = 0.0f;
    for (int t = 0; t < n_k_tiles; ++t) {
      const int k_blk = (t << 5) + lane;
      if (k_blk < nb16) {
        const uint2 qw = *reinterpret_cast<const uint2*>(qp + (k_blk << 3));
        const uint8_t sc_b = cur_p6 ? nvfp4_p6_get_u8(s32, k_blk, bo) : qp[sc_off + k_blk];
        const float bs = fp8_scale_to_f32_for_fp4(sc_b);
        float xv[16];
        #pragma unroll
        for (int q = 0; q < 16; ++q) xv[q] = s_x_full[t][q][lane];
        acc = fmaf(dot_nvfp4_u2_f16_for_scale(qw, xv), bs, acc);
      }
    }
    const float v = warp_reduce_sum(acc) * s2;
    if (lane == 0 && wid >= 4) s_up[wid - 4] = v;
    __syncthreads();
    if (tile + 1 == end) strata_pdl_launch_dependents();
    if (lane == 0 && wid < 4) {
      const float act_v = eval_silu(is_neutr, tbl, v, &ex, &tl) * s_up[wid];
      if (is_sh) sh_act_f32[(rt_cur << 2) + wid] = act_v;
      else       act_f32[static_cast<size_t>(k_cur) * inter + (rt_cur << 2) + wid] = act_v;
    }
    st ^= 1;
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_MOE_MLP);
}

// [W8-A] Zero-Atomic Contiguous-Range 2-Stage cp.async.cg.L2::256B M=1 MoE Down (+ Optional Fused Shared Expert Down!)
// MAX_T3=2 -> 12.1 KB SMEM -> 144 CTAs (3 CTAs/SM = 24 warps/SM on GB10; 1152 tiles / 144 = exact 8.000 contiguous tiles/CTA!).
// Each CTA owns 1 contiguous expert slice -> s_xa loaded ONCE per expert, 0 atomics, 0 shexp_down launch overhead!
template <bool P6 = false, int MAX_T3 = 2>
__global__ __launch_bounds__(256, 3)
void k_moe_down_proj_nvfp4_m1_cp2_w8(
    const uint8_t* __restrict__ down_base, int32_t down_rb, int64_t down_exp_bytes,
    const uint8_t* const* __restrict__ slot_down_ptrs,
    const int32_t* __restrict__ sel_ids, const int32_t* __restrict__ subset_k,
    int32_t n_sub, int32_t hidden, int32_t inter,
    const float* __restrict__ act_f32, float* __restrict__ moe_down_tmp,
    const float* __restrict__ down_p6_s2 = nullptr, const uint8_t* __restrict__ down_p6_bo = nullptr,
    const uint8_t* __restrict__ sh_d_ptr = nullptr, int32_t sh_d_rb = 0,
    uint8_t sh_d_p6 = 0u, uint8_t sh_d_bo = 0u, float sh_d_us2 = 0.0f,
    const float* __restrict__ sh_act_f32 = nullptr, float* __restrict__ sh_out_f32 = nullptr,
    uint8_t moe_ef = 0u) {
  constexpr int MAX_RB_DN = (MAX_T3 <= 2) ? 320 : 448;
  alignas(16) __shared__ uint8_t s_w[2][16 * MAX_RB_DN];
  __shared__ float s_xa[MAX_T3][16][17];

  const int tid    = threadIdx.x;
  const int hw     = tid >> 4;
  const int lane16 = tid & 15;
  const int nb16   = inter >> 4;
  const int inter4 = inter >> 2;
  const int q_rb   = inter >> 1;
  const int s6_rb  = nvfp4_p6_s6_row_bytes(inter);
  const int sc_off = nvfp4_scale_off(inter);
  const int s2_off = nvfp4_s2_off(inter);
  const int r_tiles = hidden >> 4;
  const uint64_t ef_pol = moe_ef ? strata_l2_evict_first_policy() : 0ULL;

  // [PDL-FIX] Wait on primary kernel BEFORE reading sel_ids / subset_k / slot_down_ptrs.
  strata_pdl_wait();

  int active_sub = n_sub;
  if (!slot_down_ptrs) {
    int c = 0;
    for (int i = 0; i < n_sub; ++i) {
      const int kk = subset_k ? subset_k[i] : i;
      if (sel_ids[kk] >= 0) ++c;
      else break;
    }
    active_sub = c;
  }
  const bool has_sh = (sh_d_ptr != nullptr && sh_act_f32 != nullptr && sh_out_f32 != nullptr);
  const int tot_exps  = active_sub + (has_sh ? 1 : 0);
  const int tot_tiles = tot_exps * r_tiles;
  const int beg = (tot_tiles * static_cast<int>(blockIdx.x)) / static_cast<int>(gridDim.x);
  const int end = (tot_tiles * (static_cast<int>(blockIdx.x) + 1)) / static_cast<int>(gridDim.x);
  if (beg >= end) return;

  const int u4_cnt    = (16 * down_rb) >> 4;
  const int q_u4_cnt  = (16 * q_rb) >> 4;
  const int s6_u4_cnt = (16 * s6_rb) >> 4;

  auto issue_w = [&](int tile, int st) {
    const int ki = tile / r_tiles;
    const int rt = tile - ki * r_tiles;
    uint8_t* dst = s_w[st];
    if (has_sh && ki == active_sub) {
      if (sh_d_p6 != 0u) {
        const uint8_t* q_src  = sh_d_ptr + static_cast<size_t>(rt << 4) * q_rb;
        const uint8_t* s6_src = sh_d_ptr + static_cast<size_t>(hidden) * q_rb + static_cast<size_t>(rt << 4) * s6_rb;
        for (int i = tid; i < q_u4_cnt; i += 256) cp_async_cg_16_l2(dst + (i << 4), q_src + (i << 4));
        if (tid < s6_u4_cnt) cp_async_cg_16_l2(dst + (16 * q_rb) + (tid << 4), s6_src + (tid << 4));
      } else {
        const int su4 = (16 * sh_d_rb) >> 4;
        const uint8_t* src = sh_d_ptr + static_cast<size_t>(rt << 4) * sh_d_rb;
        if (tid < su4) cp_async_cg_16_l2(dst + (tid << 4), src + (tid << 4));
        if (tid + 256 < su4) cp_async_cg_16_l2(dst + ((tid + 256) << 4), src + ((tid + 256) << 4));
      }
    } else {
      const int k = subset_k ? subset_k[ki] : ki;
      const uint8_t* d_exp = slot_down_ptrs ? slot_down_ptrs[k] : (down_base + static_cast<size_t>(sel_ids[k]) * down_exp_bytes);
      if constexpr (P6) {
        const uint8_t* q_src  = d_exp + static_cast<size_t>(rt << 4) * q_rb;
        const uint8_t* s6_src = d_exp + static_cast<size_t>(hidden) * q_rb + static_cast<size_t>(rt << 4) * s6_rb;
        for (int i = tid; i < q_u4_cnt; i += 256) cp_async_cg_16_moe_ef(dst + (i << 4), q_src + (i << 4), ef_pol);
        if (tid < s6_u4_cnt) cp_async_cg_16_moe_ef(dst + (16 * q_rb) + (tid << 4), s6_src + (tid << 4), ef_pol);
      } else {
        const uint8_t* src = d_exp + static_cast<size_t>(rt << 4) * down_rb;
        if (tid < u4_cnt) cp_async_cg_16_moe_ef(dst + (tid << 4), src + (tid << 4), ef_pol);
        if (tid + 256 < u4_cnt) cp_async_cg_16_moe_ef(dst + ((tid + 256) << 4), src + ((tid + 256) << 4), ef_pol);
      }
    }
    cp_async_commit_v9();
  };

  // [M9-1A] Prefetch cold routed MoE Down weight tile 0 BEFORE waiting on MoE GU's act_f32!
  issue_w(beg, 0);
  int st = 0;
  int last_slot = -1;

  for (int tile = beg; tile < end; ++tile) {
    const int nxt = tile + 1;
    if (nxt < end) { issue_w(nxt, st ^ 1); cp_async_wait_v9<1>(); }
    else           { cp_async_wait_v9<0>(); }

    const int ki = tile / r_tiles;
    const int rt = tile - ki * r_tiles;
    const bool is_sh = (has_sh && ki == active_sub);
    const int cur_slot = is_sh ? -2 : (subset_k ? subset_k[ki] : ki);
    if (cur_slot != last_slot) {
      const float4* x4 = reinterpret_cast<const float4*>(
          is_sh ? sh_act_f32 : (act_f32 + static_cast<size_t>(cur_slot) * inter));
      if (tid < inter4) {
        const int blk16  = tid >> 2;
        const int t_idx  = blk16 >> 4;
        const int s_lane = blk16 & 15;
        const int s_q4   = (tid & 3) << 2;
        const float4 xv  = __ldg(x4 + tid);
        s_xa[t_idx][s_q4 + 0][s_lane] = xv.x;
        s_xa[t_idx][s_q4 + 1][s_lane] = xv.y;
        s_xa[t_idx][s_q4 + 2][s_lane] = xv.z;
        s_xa[t_idx][s_q4 + 3][s_lane] = xv.w;
      }
      last_slot = cur_slot;
    }
    __syncthreads();

    bool cur_p6;
    const uint8_t* qp;
    const uint32_t* s32 = nullptr;
    float s2;
    uint8_t bo = 0u;
    if (is_sh) {
      cur_p6 = (sh_d_p6 != 0u);
      qp  = cur_p6 ? (s_w[st] + hw * q_rb) : (s_w[st] + hw * sh_d_rb);
      s32 = cur_p6 ? reinterpret_cast<const uint32_t*>(s_w[st] + 16 * q_rb + hw * s6_rb) : nullptr;
      s2  = (cur_p6 || sh_d_us2 > 0.0f) ? sh_d_us2 : (*reinterpret_cast<const float*>(qp + s2_off));
      bo  = cur_p6 ? sh_d_bo : 0u;
    } else {
      cur_p6 = P6;
      if constexpr (P6) {
        const int eid_cur = sel_ids[cur_slot];
        qp  = s_w[st] + hw * q_rb;
        s32 = reinterpret_cast<const uint32_t*>(s_w[st] + 16 * q_rb + hw * s6_rb);
        s2  = __ldg(down_p6_s2 + eid_cur);
        bo  = __ldg(down_p6_bo + eid_cur);
      } else {
        qp = s_w[st] + hw * down_rb;
        s2 = *reinterpret_cast<const float*>(qp + s2_off);
      }
    }

    float acc = 0.0f;
    #pragma unroll
    for (int ti = 0; ti < MAX_T3; ++ti) {
      const int k_blk = (ti << 4) + lane16;
      if (k_blk < nb16) {
        const uint2 qw = *reinterpret_cast<const uint2*>(qp + (k_blk << 3));
        const uint8_t sc_b = cur_p6 ? nvfp4_p6_get_u8(s32, k_blk, bo) : qp[sc_off + k_blk];
        const float bs = fp8_scale_to_f32_for_fp4(sc_b);
        float xv[16];
        #pragma unroll
        for (int q = 0; q < 16; ++q) xv[q] = s_xa[ti][q][lane16];
        acc = fmaf(dot_nvfp4_u2_f16_for_scale(qw, xv), bs, acc);
      }
    }
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 8);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 4);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 2);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 1);
    if (tile + 1 == end) strata_pdl_launch_dependents();
    if (lane16 == 0) {
      if (is_sh) sh_out_f32[(rt << 4) + hw] = acc * s2;
      else       moe_down_tmp[static_cast<size_t>(cur_slot) * hidden + (rt << 4) + hw] = acc * s2;
    }

    st ^= 1;
    if (nxt < end) __syncthreads();
  }
}

// [PR-QWEN-90-P3] Fine-Tiled 8-Row/Tile 6xSM Occupancy M=1 MoE Down (+ Optional shexp-first Work Order).
// Keeps EXACT bit-for-bit FP32 fmaf(d_ti, bs_ti, acc) order per row via intra-warp shuffle across halves.
// SMEM: MAX_T3=2 -> 7,296 B (x6 = 43.8 KiB <= 48 KiB); MAX_T3=3 -> 10,432 B (x6 = 62.6 KiB <= 100 KiB on 5090).
template <bool P6 = false, int MAX_T3 = 2>
__global__ __launch_bounds__(256, 6)
void k_moe_down_proj_nvfp4_m1_cp2_w8_r8(
    const uint8_t* __restrict__ down_base, int32_t down_rb, int64_t down_exp_bytes,
    const uint8_t* const* __restrict__ slot_down_ptrs,
    const int32_t* __restrict__ sel_ids, const int32_t* __restrict__ subset_k,
    int32_t n_sub, int32_t hidden, int32_t inter,
    const float* __restrict__ act_f32, float* __restrict__ moe_down_tmp,
    const float* __restrict__ down_p6_s2 = nullptr, const uint8_t* __restrict__ down_p6_bo = nullptr,
    const uint8_t* __restrict__ sh_d_ptr = nullptr, int32_t sh_d_rb = 0,
    uint8_t sh_d_p6 = 0u, uint8_t sh_d_bo = 0u, float sh_d_us2 = 0.0f,
    const float* __restrict__ sh_act_f32 = nullptr, float* __restrict__ sh_out_f32 = nullptr,
    uint8_t moe_ef = 0u, uint8_t shexp_first = 1u) {
  static_assert(MAX_T3 <= 3, "k_moe_down_proj_nvfp4_m1_cp2_w8_r8 supports MAX_T3 <= 3 (single-wave cp.async)");
  constexpr int MAX_RB_DN = (MAX_T3 <= 2) ? 320 : 448;
  alignas(16) __shared__ uint8_t s_w[2][8 * MAX_RB_DN];
  __shared__ float s_xa[MAX_T3][16][17];

  const int tid    = threadIdx.x;
  const int wid    = tid >> 5;
  const int lane   = tid & 31;
  const int half   = lane >> 4;
  const int lane16 = lane & 15;
  const int nb16   = inter >> 4;
  const int inter4 = inter >> 2;
  const int q_rb   = inter >> 1;
  const int s6_rb  = nvfp4_p6_s6_row_bytes(inter);
  const int sc_off = nvfp4_scale_off(inter);
  const int s2_off = nvfp4_s2_off(inter);
  const int r_tiles = hidden >> 3;
  const uint64_t ef_pol = moe_ef ? strata_l2_evict_first_policy() : 0ULL;

  // [PDL-FIX] Wait on primary kernel BEFORE reading sel_ids / subset_k / slot_down_ptrs.
  strata_pdl_wait();

  int active_sub = n_sub;
  if (!slot_down_ptrs) {
    int c = 0;
    for (int i = 0; i < n_sub; ++i) {
      const int kk = subset_k ? subset_k[i] : i;
      if (sel_ids[kk] >= 0) ++c;
      else break;
    }
    active_sub = c;
  }
  const bool has_sh = (sh_d_ptr != nullptr && sh_act_f32 != nullptr && sh_out_f32 != nullptr);
  const int tot_exps  = active_sub + (has_sh ? 1 : 0);
  const int tot_tiles = tot_exps * r_tiles;
  const int beg = (tot_tiles * static_cast<int>(blockIdx.x)) / static_cast<int>(gridDim.x);
  const int end = (tot_tiles * (static_cast<int>(blockIdx.x) + 1)) / static_cast<int>(gridDim.x);
  if (beg >= end) return;

  const int u4_cnt    = (8 * down_rb) >> 4;
  const int q_u4_cnt  = (8 * q_rb) >> 4;
  const int s6_u4_cnt = (8 * s6_rb) >> 4;

  auto issue_w = [&](int tile, int st) {
    const int orig_ki = tile / r_tiles;
    const int rt = tile - orig_ki * r_tiles;
    const int ki = (has_sh && shexp_first) ? ((orig_ki == 0) ? active_sub : (orig_ki - 1)) : orig_ki;
    uint8_t* dst = s_w[st];
    if (has_sh && ki == active_sub) {
      if (sh_d_p6 != 0u) {
        const uint8_t* q_src  = sh_d_ptr + static_cast<size_t>(rt << 3) * q_rb;
        const uint8_t* s6_src = sh_d_ptr + static_cast<size_t>(hidden) * q_rb + static_cast<size_t>(rt << 3) * s6_rb;
        if (tid < q_u4_cnt)  cp_async_cg_16_l2(dst + (tid << 4), q_src + (tid << 4));
        if (tid < s6_u4_cnt) cp_async_cg_16_l2(dst + (8 * q_rb) + (tid << 4), s6_src + (tid << 4));
      } else {
        const int su4 = (8 * sh_d_rb) >> 4;
        const uint8_t* src = sh_d_ptr + static_cast<size_t>(rt << 3) * sh_d_rb;
        if (tid < su4) cp_async_cg_16_l2(dst + (tid << 4), src + (tid << 4));
      }
    } else {
      const int k = subset_k ? subset_k[ki] : ki;
      const uint8_t* d_exp = slot_down_ptrs ? slot_down_ptrs[k] : (down_base + static_cast<size_t>(sel_ids[k]) * down_exp_bytes);
      if constexpr (P6) {
        const uint8_t* q_src  = d_exp + static_cast<size_t>(rt << 3) * q_rb;
        const uint8_t* s6_src = d_exp + static_cast<size_t>(hidden) * q_rb + static_cast<size_t>(rt << 3) * s6_rb;
        if (tid < q_u4_cnt)  cp_async_cg_16_moe_ef(dst + (tid << 4), q_src + (tid << 4), ef_pol);
        if (tid < s6_u4_cnt) cp_async_cg_16_moe_ef(dst + (8 * q_rb) + (tid << 4), s6_src + (tid << 4), ef_pol);
      } else {
        const uint8_t* src = d_exp + static_cast<size_t>(rt << 3) * down_rb;
        if (tid < u4_cnt) cp_async_cg_16_moe_ef(dst + (tid << 4), src + (tid << 4), ef_pol);
      }
    }
    cp_async_commit_v9();
  };

  issue_w(beg, 0);
  int st = 0;
  int last_slot = -1;

  for (int tile = beg; tile < end; ++tile) {
    const int nxt = tile + 1;
    if (nxt < end) { issue_w(nxt, st ^ 1); cp_async_wait_v9<1>(); }
    else           { cp_async_wait_v9<0>(); }

    const int orig_ki = tile / r_tiles;
    const int rt = tile - orig_ki * r_tiles;
    const int ki = (has_sh && shexp_first) ? ((orig_ki == 0) ? active_sub : (orig_ki - 1)) : orig_ki;
    const bool is_sh = (has_sh && ki == active_sub);
    const int cur_slot = is_sh ? -2 : (subset_k ? subset_k[ki] : ki);
    if (cur_slot != last_slot) {
      const float4* x4 = reinterpret_cast<const float4*>(
          is_sh ? sh_act_f32 : (act_f32 + static_cast<size_t>(cur_slot) * inter));
      if (tid < inter4) {
        const int blk16  = tid >> 2;
        const int t_idx  = blk16 >> 4;
        const int s_lane = blk16 & 15;
        const int s_q4   = (tid & 3) << 2;
        const float4 xv  = __ldg(x4 + tid);
        s_xa[t_idx][s_q4 + 0][s_lane] = xv.x;
        s_xa[t_idx][s_q4 + 1][s_lane] = xv.y;
        s_xa[t_idx][s_q4 + 2][s_lane] = xv.z;
        s_xa[t_idx][s_q4 + 3][s_lane] = xv.w;
      }
      last_slot = cur_slot;
    }
    __syncthreads();

    bool cur_p6;
    const uint8_t* qp;
    const uint32_t* s32 = nullptr;
    float s2;
    uint8_t bo = 0u;
    if (is_sh) {
      cur_p6 = (sh_d_p6 != 0u);
      qp  = cur_p6 ? (s_w[st] + wid * q_rb) : (s_w[st] + wid * sh_d_rb);
      s32 = cur_p6 ? reinterpret_cast<const uint32_t*>(s_w[st] + 8 * q_rb + wid * s6_rb) : nullptr;
      s2  = (cur_p6 || sh_d_us2 > 0.0f) ? sh_d_us2 : (*reinterpret_cast<const float*>(qp + s2_off));
      bo  = cur_p6 ? sh_d_bo : 0u;
    } else {
      cur_p6 = P6;
      if constexpr (P6) {
        const int eid_cur = sel_ids[cur_slot];
        qp  = s_w[st] + wid * q_rb;
        s32 = reinterpret_cast<const uint32_t*>(s_w[st] + 8 * q_rb + wid * s6_rb);
        s2  = __ldg(down_p6_s2 + eid_cur);
        bo  = __ldg(down_p6_bo + eid_cur);
      } else {
        qp = s_w[st] + wid * down_rb;
        s2 = *reinterpret_cast<const float*>(qp + s2_off);
      }
    }

    float acc = 0.0f;
    #pragma unroll
    for (int t0 = 0; t0 < MAX_T3; t0 += 2) {
      const int ti_me = t0 + half;
      const int k_blk = (ti_me << 4) + lane16;
      float d_val = 0.0f;
      float bs = 0.0f;
      if (ti_me < MAX_T3 && k_blk < nb16) {
        const uint2 qw = *reinterpret_cast<const uint2*>(qp + (k_blk << 3));
        const uint8_t sc_b = cur_p6 ? nvfp4_p6_get_u8(s32, k_blk, bo) : qp[sc_off + k_blk];
        bs = fp8_scale_to_f32_for_fp4(sc_b);
        float xv[16];
        #pragma unroll
        for (int q = 0; q < 16; ++q) xv[q] = s_xa[ti_me][q][lane16];
        d_val = dot_nvfp4_u2_f16_for_scale(qw, xv);
      }
      const float d_odd  = __shfl_down_sync(0xFFFFFFFFu, d_val, 16);
      const float bs_odd = __shfl_down_sync(0xFFFFFFFFu, bs, 16);
      if (half == 0) {
        if ((t0 << 4) + lane16 < nb16) acc = fmaf(d_val, bs, acc);
        if (t0 + 1 < MAX_T3 && ((t0 + 1) << 4) + lane16 < nb16) acc = fmaf(d_odd, bs_odd, acc);
      }
    }
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 8);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 4);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 2);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 1);
    if (tile + 1 == end) strata_pdl_launch_dependents();
    if (half == 0 && lane16 == 0) {
      if (is_sh) sh_out_f32[(rt << 3) + wid] = acc * s2;
      else       moe_down_tmp[static_cast<size_t>(cur_slot) * hidden + (rt << 3) + wid] = acc * s2;
    }

    st ^= 1;
    if (nxt < end) __syncthreads();
  }
}

// V9.4 Grouped Multi-Token (M=2..7 & B=8) Work-Stealing 2-Stage cp.async.cg.L2::256B MoE Gate||Up + SwiGLU!
// 34 KB static SMEM -> 2 CTAs/SM (g=96 -> 211.1 GB/s on M=4, 100.000% bit-exact vs m1_cp2 across M=1..7!)
__global__ __launch_bounds__(256, 2)
void k_moe_gate_up_swiglu_nvfp4_grouped_cp2(
    const uint8_t* __restrict__ gate_base, int32_t gate_rb, int64_t gate_exp_bytes,
    const uint8_t* __restrict__ up_base,   int32_t up_rb,   int64_t up_exp_bytes,
    const uint8_t* const* __restrict__ grp_gate_ptrs,
    const uint8_t* const* __restrict__ grp_up_ptrs,
    const int32_t* __restrict__ d_n_unique,
    const int32_t* __restrict__ grp_eid,
    const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ sorted_entry,
    int32_t K_exp, int32_t inter, int32_t hidden,
    const float* __restrict__ x_f32, float* __restrict__ act_f32,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    int32_t max_cnt = 0, int32_t ws_slot = 0) {
  int32_t* const ws_ctr = g_strata_ws_ctr + ((ws_slot & 7) << 3);
  alignas(16) __shared__ uint8_t s_gu[2][8 * 1456];  // 23,296 B
  __shared__ float s_x[5][16][33];                   // 10,560 B (total 34.0 KB -> 2 CTAs/SM on GB10!)
  __shared__ float s_up[4][4];
  __shared__ int32_t s_e[4];
  __shared__ int32_t s_tm[4];
  __shared__ int s_tile;

  const int tid    = threadIdx.x;
  const int wid    = tid >> 5;
  const int lane   = tid & 31;
  const int t128   = tid & 127;
  const int s_lane = t128 >> 2;
  const int s_q4   = (t128 & 3) << 2;
  const int nb16   = hidden >> 4;
  const int cols4  = hidden >> 2;
  const int sc_off = nvfp4_scale_off(hidden);
  const int s2_off = nvfp4_s2_off(hidden);
  const int n_unique  = *d_n_unique;
  const int r_tiles   = inter >> 2;
  const int tot_tiles = n_unique * r_tiles;
  const int u4_half   = (4 * gate_rb) >> 4;
  const bool is_u     = (tid >= 128);
  const int n_k_tiles = (nb16 + 31) >> 5;
  const float4* x4    = reinterpret_cast<const float4*>(x_f32);
  float ex = 0.0f, tl = 0.0f;

  auto issue_tile = [&](int tile, int st) {
    const int g = tile / r_tiles;
    if (max_cnt > 0 && grp_cnt[g] > max_cnt) { cp_async_commit_v9(); return; }
    const int rt = tile - g * r_tiles;
    const int eid = grp_eid[g];
    const uint8_t* exp_p = is_u
        ? (grp_up_ptrs   ? grp_up_ptrs[g]   : (up_base   + static_cast<size_t>(eid) * up_exp_bytes))
        : (grp_gate_ptrs ? grp_gate_ptrs[g] : (gate_base + static_cast<size_t>(eid) * gate_exp_bytes));
    const uint8_t* src = exp_p + static_cast<size_t>(rt << 2) * gate_rb;
    uint8_t* dst = s_gu[st] + (is_u ? (4 * gate_rb) : 0);
    for (int i = t128; i < u4_half; i += 128) cp_async_cg_16_l2(dst + (i << 4), src + (i << 4));
    cp_async_commit_v9();
  };

  int tile = grab_ws_tile(ws_ctr, &s_tile);
  if (tile < tot_tiles) {
    issue_tile(tile, 0);
    int st = 0;
    int last_tm0 = -1;
    for (;;) {
      const int nxt = grab_ws_tile(ws_ctr, &s_tile);
      if (nxt < tot_tiles) { issue_tile(nxt, st ^ 1); cp_async_wait_v9<1>(); }
      else                 { cp_async_wait_v9<0>(); }

      const int g   = tile / r_tiles;
      const int rt  = tile - g * r_tiles;
      const int cnt = grp_cnt[g];
      const int off = grp_off[g];
      if (!(max_cnt > 0 && cnt > max_cnt)) {
        const uint8_t* rp = s_gu[st] + wid * gate_rb;
        if (cnt == 1) {
          const int ev0 = sorted_entry[off];
          const int tm0 = ev0 / K_exp;
          if (tm0 != last_tm0) {
            const float4* xrow = x4 + static_cast<size_t>(tm0) * cols4;
            for (int j = tid; j < cols4; j += 256) {
              const int blk16 = j >> 2;
              const int t_idx = blk16 >> 5;
              const int sl    = blk16 & 31;
              const int sq    = (j & 3) << 2;
              const float4 xv = __ldg(xrow + j);
              s_x[t_idx][sq + 0][sl] = xv.x;
              s_x[t_idx][sq + 1][sl] = xv.y;
              s_x[t_idx][sq + 2][sl] = xv.z;
              s_x[t_idx][sq + 3][sl] = xv.w;
            }
            last_tm0 = tm0;
          }
          __syncthreads();
          const float s2 = *reinterpret_cast<const float*>(rp + s2_off);
          float acc = 0.0f;
          for (int t = 0; t < n_k_tiles; ++t) {
            const int k_blk = (t << 5) + lane;
            if (k_blk < nb16) {
              const uint2 qw = *reinterpret_cast<const uint2*>(rp + (k_blk << 3));
              const float bs = fp8_e4m3_to_fp32(rp[sc_off + k_blk]);
              float2 w[8];
              dequant_nvfp4_u2_f2(qw, w);
              float dot = w[0].x * s_x[t][0][lane];
              dot = fmaf(w[0].y, s_x[t][1][lane], dot); dot = fmaf(w[1].x, s_x[t][2][lane], dot); dot = fmaf(w[1].y, s_x[t][3][lane], dot);
              dot = fmaf(w[2].x, s_x[t][4][lane], dot); dot = fmaf(w[2].y, s_x[t][5][lane], dot); dot = fmaf(w[3].x, s_x[t][6][lane], dot); dot = fmaf(w[3].y, s_x[t][7][lane], dot);
              dot = fmaf(w[4].x, s_x[t][8][lane], dot); dot = fmaf(w[4].y, s_x[t][9][lane], dot); dot = fmaf(w[5].x, s_x[t][10][lane], dot); dot = fmaf(w[5].y, s_x[t][11][lane], dot);
              dot = fmaf(w[6].x, s_x[t][12][lane], dot); dot = fmaf(w[6].y, s_x[t][13][lane], dot); dot = fmaf(w[7].x, s_x[t][14][lane], dot); dot = fmaf(w[7].y, s_x[t][15][lane], dot);
              acc = fmaf(dot, bs, acc);
            }
          }
          const float v = warp_reduce_sum(acc) * s2;
          if (lane == 0 && wid >= 4) s_up[0][wid - 4] = v;
          __syncthreads();
          if (lane == 0 && wid < 4) {
            act_f32[static_cast<size_t>(ev0) * inter + (rt << 2) + wid] =
                eval_silu(is_neutr, tbl, v, &ex, &tl) * s_up[0][wid];
          }
        } else {
          last_tm0 = -1;
          __syncthreads();
          const float s2 = *reinterpret_cast<const float*>(rp + s2_off);
          for (int base = 0; base < cnt; base += 4) {
            const int rem = min(4, cnt - base);
            if (tid < 4) {
              const int idx = (tid < rem) ? (base + tid) : base;
              const int ev = sorted_entry[off + idx];
              s_e[tid] = ev;
              s_tm[tid] = ev / K_exp;
            }
            __syncthreads();
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int t = 0; t < n_k_tiles; ++t) {
              const int elem_off = (t << 9) + (t128 << 2);
              const bool x_ok = (elem_off < hidden);
              for (int m = (tid >> 7); m < rem; m += 2) {
                if (x_ok) {
                  const float4 xv = __ldg(x4 + static_cast<size_t>(s_tm[m]) * cols4 + (elem_off >> 2));
                  s_x[m][s_q4 + 0][s_lane] = xv.x;
                  s_x[m][s_q4 + 1][s_lane] = xv.y;
                  s_x[m][s_q4 + 2][s_lane] = xv.z;
                  s_x[m][s_q4 + 3][s_lane] = xv.w;
                }
              }
              __syncthreads();
              const int k_blk = (t << 5) + lane;
              if (k_blk < nb16) {
                const uint2 qw = *reinterpret_cast<const uint2*>(rp + (k_blk << 3));
                const float bs = fp8_e4m3_to_fp32(rp[sc_off + k_blk]);
                float2 w[8];
                dequant_nvfp4_u2_f2(qw, w);
                for (int m = 0; m < rem; ++m) {
                  float dot = w[0].x * s_x[m][0][lane];
                  dot = fmaf(w[0].y, s_x[m][1][lane], dot); dot = fmaf(w[1].x, s_x[m][2][lane], dot); dot = fmaf(w[1].y, s_x[m][3][lane], dot);
                  dot = fmaf(w[2].x, s_x[m][4][lane], dot); dot = fmaf(w[2].y, s_x[m][5][lane], dot); dot = fmaf(w[3].x, s_x[m][6][lane], dot); dot = fmaf(w[3].y, s_x[m][7][lane], dot);
                  dot = fmaf(w[4].x, s_x[m][8][lane], dot); dot = fmaf(w[4].y, s_x[m][9][lane], dot); dot = fmaf(w[5].x, s_x[m][10][lane], dot); dot = fmaf(w[5].y, s_x[m][11][lane], dot);
                  dot = fmaf(w[6].x, s_x[m][12][lane], dot); dot = fmaf(w[6].y, s_x[m][13][lane], dot); dot = fmaf(w[7].x, s_x[m][14][lane], dot); dot = fmaf(w[7].y, s_x[m][15][lane], dot);
                  acc[m] = fmaf(dot, bs, acc[m]);
                }
              }
              if (t + 1 < n_k_tiles) __syncthreads();
            }
            for (int m = 0; m < rem; ++m) {
              const float v = warp_reduce_sum(acc[m]) * s2;
              acc[m] = v;
              if (lane == 0 && wid >= 4) s_up[m][wid - 4] = v;
            }
            __syncthreads();
            if (lane == 0 && wid < 4) {
              const int r = (rt << 2) + wid;
              for (int m = 0; m < rem; ++m) {
                act_f32[static_cast<size_t>(s_e[m]) * inter + r] =
                    eval_silu(is_neutr, tbl, acc[m], &ex, &tl) * s_up[m][wid];
              }
            }
            if (base + 4 < cnt) __syncthreads();
          }
        }
      }
      if (nxt >= tot_tiles) break;
      tile = nxt;
      st ^= 1;
    }
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_MOE_MLP);
  finish_ws_tile(ws_ctr);
}

// V9 Grouped Multi-Token (M=2..7 & B=8) Work-Stealing 2-Stage cp.async.cg.L2::256B MoE Down Projection!
// 100.000% bit-exact vs k_moe_down_proj_nvfp4_m1_cp2 -> ~224 GB/s on M=4!
__global__ __launch_bounds__(256, 3)
void k_moe_down_proj_nvfp4_grouped_cp2(
    const uint8_t* __restrict__ down_base, int32_t down_rb, int64_t down_exp_bytes,
    const uint8_t* const* __restrict__ grp_down_ptrs,
    const int32_t* __restrict__ d_n_unique,
    const int32_t* __restrict__ grp_eid,
    const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ sorted_entry,
    int32_t hidden, int32_t inter,
    const float* __restrict__ act_f32, float* __restrict__ moe_down_tmp,
    int32_t max_cnt = 0, int32_t ws_slot = 0) {
  int32_t* const ws_ctr = g_strata_ws_ctr + ((ws_slot & 7) << 3);
  alignas(16) __shared__ uint8_t s_w[2][16 * 448];  // 14,336 B (supports inter <= 768, rb <= 448!)
  __shared__ float s_xa[4][3][16][17];
  __shared__ int32_t s_em[4];
  __shared__ int s_tile;

  const int tid    = threadIdx.x;
  const int hw     = tid >> 4;
  const int lane16 = tid & 15;
  const int nb16   = inter >> 4;
  const int cols4  = inter >> 2;
  const int sc_off = nvfp4_scale_off(inter);
  const int s2_off = nvfp4_s2_off(inter);
  const int n_unique  = *d_n_unique;
  const int r_tiles   = hidden >> 4;
  const int tot_tiles = n_unique * r_tiles;
  const int u4_cnt    = (16 * down_rb) >> 4;
  const float4* x4    = reinterpret_cast<const float4*>(act_f32);

  const int blk16  = tid >> 2;
  const int lt_idx = blk16 >> 4;
  const int ls_ln  = blk16 & 15;
  const int ls_q4  = (tid & 3) << 2;

  auto issue_w = [&](int tile, int st) {
    const int g = tile / r_tiles;
    if (max_cnt > 0 && grp_cnt[g] > max_cnt) { cp_async_commit_v9(); return; }
    const int rt  = tile - g * r_tiles;
    const int eid = grp_eid[g];
    const uint8_t* d_exp = grp_down_ptrs ? grp_down_ptrs[g] : (down_base + static_cast<size_t>(eid) * down_exp_bytes);
    const uint8_t* src = d_exp + static_cast<size_t>(rt << 4) * down_rb;
    uint8_t* dst = s_w[st];
    if (tid < u4_cnt) cp_async_cg_16_l2(dst + (tid << 4), src + (tid << 4));
    if (tid + 256 < u4_cnt) cp_async_cg_16_l2(dst + ((tid + 256) << 4), src + ((tid + 256) << 4));
    cp_async_commit_v9();
  };

  int tile = grab_ws_tile(ws_ctr, &s_tile);
  if (tile < tot_tiles) {
    issue_w(tile, 0);
    int st = 0;
    int last_g = -1;
    for (;;) {
      const int nxt = grab_ws_tile(ws_ctr, &s_tile);
      if (nxt < tot_tiles) { issue_w(nxt, st ^ 1); cp_async_wait_v9<1>(); }
      else                 { cp_async_wait_v9<0>(); }

      const int g   = tile / r_tiles;
      const int rt  = tile - g * r_tiles;
      const int cnt = grp_cnt[g];
      const int off = grp_off[g];
      if (!(max_cnt > 0 && cnt > max_cnt)) {
        const uint8_t* rp = s_w[st] + hw * down_rb;
        const int r = (rt << 4) + hw;
        if (cnt <= 4) {
          if (g != last_g) {
            if (tid < 4) s_em[tid] = sorted_entry[off + ((tid < cnt) ? tid : 0)];
            __syncthreads();
            if (tid < cols4) {
              for (int m = 0; m < cnt; ++m) {
                const float4 xv = __ldg(x4 + static_cast<size_t>(s_em[m]) * cols4 + tid);
                s_xa[m][lt_idx][ls_q4 + 0][ls_ln] = xv.x;
                s_xa[m][lt_idx][ls_q4 + 1][ls_ln] = xv.y;
                s_xa[m][lt_idx][ls_q4 + 2][ls_ln] = xv.z;
                s_xa[m][lt_idx][ls_q4 + 3][ls_ln] = xv.w;
              }
            }
            last_g = g;
          }
          __syncthreads();
          const float s2 = *reinterpret_cast<const float*>(rp + s2_off);
          auto run_c = [&](auto bm_tag) {
            constexpr int BM = decltype(bm_tag)::value;
            float acc[BM];
            #pragma unroll
            for (int m = 0; m < BM; ++m) acc[m] = 0.0f;
            #pragma unroll
            for (int ti = 0; ti < 3; ++ti) {
              const int k_blk = (ti << 4) + lane16;
              if (k_blk < nb16) {
                const uint2 qw = *reinterpret_cast<const uint2*>(rp + (k_blk << 3));
                const float bs = fp8_e4m3_to_fp32(rp[sc_off + k_blk]);
                float2 w[8];
                dequant_nvfp4_u2_f2(qw, w);
                #pragma unroll
                for (int m = 0; m < BM; ++m) {
                  float xv[16];
                  #pragma unroll
                  for (int q = 0; q < 16; ++q) xv[q] = s_xa[m][ti][q][lane16];
                  acc[m] = fmaf(dot_nvfp4_f2_f16(w, xv), bs, acc[m]);
                }
              }
            }
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
              float v = acc[m];
              v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
              v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
              v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
              v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
              if (lane16 == 0) moe_down_tmp[static_cast<size_t>(s_em[m]) * hidden + r] = v * s2;
            }
          };
          if (cnt == 1)      run_c(std::integral_constant<int, 1>{});
          else if (cnt == 2) run_c(std::integral_constant<int, 2>{});
          else if (cnt == 3) run_c(std::integral_constant<int, 3>{});
          else               run_c(std::integral_constant<int, 4>{});
        } else {
          last_g = -1;
          __syncthreads();
          const float s2 = *reinterpret_cast<const float*>(rp + s2_off);
          for (int base = 0; base < cnt; base += 4) {
            const int rem = min(4, cnt - base);
            if (tid < 4) s_em[tid] = sorted_entry[off + ((tid < rem) ? (base + tid) : base)];
            __syncthreads();
            if (tid < cols4) {
              for (int m = 0; m < rem; ++m) {
                const float4 xv = __ldg(x4 + static_cast<size_t>(s_em[m]) * cols4 + tid);
                s_xa[m][lt_idx][ls_q4 + 0][ls_ln] = xv.x;
                s_xa[m][lt_idx][ls_q4 + 1][ls_ln] = xv.y;
                s_xa[m][lt_idx][ls_q4 + 2][ls_ln] = xv.z;
                s_xa[m][lt_idx][ls_q4 + 3][ls_ln] = xv.w;
              }
            }
            __syncthreads();
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int ti = 0; ti < 3; ++ti) {
              const int k_blk = (ti << 4) + lane16;
              if (k_blk < nb16) {
                const uint2 qw = *reinterpret_cast<const uint2*>(rp + (k_blk << 3));
                const float bs = fp8_e4m3_to_fp32(rp[sc_off + k_blk]);
                float2 w[8];
                dequant_nvfp4_u2_f2(qw, w);
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                  if (m < rem) {
                    float xv[16];
                    #pragma unroll
                    for (int q = 0; q < 16; ++q) xv[q] = s_xa[m][ti][q][lane16];
                    acc[m] = fmaf(dot_nvfp4_f2_f16(w, xv), bs, acc[m]);
                  }
                }
              }
            }
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
              float v = acc[m];
              v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
              v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
              v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
              v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
              if (lane16 == 0 && m < rem) moe_down_tmp[static_cast<size_t>(s_em[m]) * hidden + r] = v * s2;
            }
            if (base + 4 < cnt) __syncthreads();
          }
        }
      }
      if (nxt >= tot_tiles) break;
      tile = nxt;
      st ^= 1;
    }
  }
  finish_ws_tile(ws_ctr);
}

// V10 Direct-Grid 2-Stage cp.async.cg.L2::256B Grouped MoE Gate||Up + SwiGLU (M>=8, cnt<=4, 0 atomics, 2 CTAs/SM!)
// Each CTA owns 64 rows (16 tiles x 4 rows) of one expert -> loads full x[0..rem-1] ONCE into FP16 SMEM (0 inner barriers!)

// V11.1 TRUE 4-CTA/SM 128-Thread Grouped MoE Gate||Up + SwiGLU for M=8..24 (B=4/8 decode/MTP!)
// 128 threads = 4 warps (2 Gate + 2 Up rows/tile): s_gu[2][4*1456] (11,648 B) + s_xh2[2][5][8][32] (10,240 B) = 21,888 B!
// 4 CTAs/SM x (21.9 + 1.0 KB) = 91.6 KB <= 100 KB on sm_121a (DOUBLE CTA occupancy vs 256t cp2_direct!)
// 64 rows/CTA -> 10 CTAs/expert = 1,380 CTAs across 48 SMs (full SM saturation & latency hiding!)
__global__ __launch_bounds__(128, 4)
void k_moe_gate_up_swiglu_nvfp4_grouped_cp2_small(
    const uint8_t* __restrict__ gate_base, int32_t gate_rb, int64_t gate_exp_bytes,
    const uint8_t* __restrict__ up_base,   int32_t up_rb,   int64_t up_exp_bytes,
    const uint8_t* const* __restrict__ grp_gate_ptrs,
    const uint8_t* const* __restrict__ grp_up_ptrs,
    const int32_t* __restrict__ d_n_unique,
    const int32_t* __restrict__ grp_eid,
    const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ sorted_entry,
    int32_t K_exp, int32_t inter, int32_t hidden,
    const float* __restrict__ x_f32, float* __restrict__ act_f32,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    int32_t max_cnt = 0) {
  const int g = blockIdx.y;
  if (g >= *d_n_unique) return;
  const int r_base = blockIdx.x * 64;
  if (r_base >= inter) return;
  const int cnt = grp_cnt[g];
  if (cnt <= 0 || (max_cnt > 0 && cnt > max_cnt)) return;

  alignas(16) __shared__ uint8_t s_gu[2][4 * 1456];   // 11,648 B (2 Gate + 2 Up rows per stage!)
  alignas(16) __shared__ __half2 s_xh2[2][5][8][32];  // 10,240 B (XOR-swizzled -> 0 bank conflicts!)
  __shared__ float s_up[2][2];
  __shared__ int32_t s_e[2];
  __shared__ int32_t s_tm[2];

  const int tid    = threadIdx.x;
  const int wid    = tid >> 5;   // 0..1 = Gate, 2..3 = Up
  const int lane   = tid & 31;
  const int t64    = tid & 63;
  const bool is_u  = (tid >= 64);
  const int nb16   = hidden >> 4;
  const int cols4  = hidden >> 2;
  const int sc_off = nvfp4_scale_off(hidden);
  const int s2_off = nvfp4_s2_off(hidden);
  const int u4_half = (2 * gate_rb) >> 4;
  const int n_k_tiles = (nb16 + 31) >> 5;
  const int n_rt = min(32, (inter - r_base) >> 1);
  if (n_rt <= 0) return;

  const int off = grp_off[g];
  const int eid = grp_eid[g];
  const uint8_t* exp_p = is_u
      ? (grp_up_ptrs   ? grp_up_ptrs[g]   : (up_base   + static_cast<size_t>(eid) * up_exp_bytes))
      : (grp_gate_ptrs ? grp_gate_ptrs[g] : (gate_base + static_cast<size_t>(eid) * gate_exp_bytes));
  const float4* x4 = reinterpret_cast<const float4*>(x_f32);
  float ex = 0.0f, tl = 0.0f;

  auto issue_tile = [&](int it, int st) {
    const uint8_t* src = exp_p + static_cast<size_t>(r_base + (it << 1)) * gate_rb;
    uint8_t* dst = s_gu[st] + (is_u ? (2 * gate_rb) : 0);
    for (int i = t64; i < u4_half; i += 64) cp_async_cg_16_l2(dst + (i << 4), src + (i << 4));
    cp_async_commit_v9();
  };

  auto run_chunk = [&](auto bm_tag, int rem) {
    constexpr int BM = decltype(bm_tag)::value;
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      const float4* xrow = x4 + static_cast<size_t>(s_tm[m]) * cols4;
      for (int j = tid; j < cols4; j += 128) {
        const int blk16 = j >> 2;
        const int t_idx = blk16 >> 5;
        const int sl    = blk16 & 31;
        const int sp    = (j & 3) << 1;
        const float4 xv = __ldg(xrow + j);
        s_xh2[m][t_idx][sp + 0][sl ^ (sp + 0)] = __floats2half2_rn(
            fminf(fmaxf(xv.x, -65000.0f), 65000.0f), fminf(fmaxf(xv.y, -65000.0f), 65000.0f));
        s_xh2[m][t_idx][sp + 1][sl ^ (sp + 1)] = __floats2half2_rn(
            fminf(fmaxf(xv.z, -65000.0f), 65000.0f), fminf(fmaxf(xv.w, -65000.0f), 65000.0f));
      }
    }
    issue_tile(0, 0);
    int st = 0;
    for (int it = 0; it < n_rt; ++it) {
      if (it + 1 < n_rt) { issue_tile(it + 1, st ^ 1); cp_async_wait_v9<1>(); }
      else               { cp_async_wait_v9<0>(); }
      __syncthreads();

      const uint8_t* rp = s_gu[st] + wid * gate_rb;
      const float s2 = *reinterpret_cast<const float*>(rp + s2_off);
      float acc[BM];
      #pragma unroll
      for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

      for (int t = 0; t < n_k_tiles; ++t) {
        const int k_blk = (t << 5) + lane;
        if (k_blk < nb16) {
          const uint2 qw = *reinterpret_cast<const uint2*>(rp + (k_blk << 3));
          const float bs = fp8_e4m3_to_fp32(rp[sc_off + k_blk]);
          const __half2 wh0 = fp4x2_to_h2_dev(static_cast<uint8_t>(qw.x));
          const __half2 wh1 = fp4x2_to_h2_dev(static_cast<uint8_t>(qw.x >> 8));
          const __half2 wh2 = fp4x2_to_h2_dev(static_cast<uint8_t>(qw.x >> 16));
          const __half2 wh3 = fp4x2_to_h2_dev(static_cast<uint8_t>(qw.x >> 24));
          const __half2 wh4 = fp4x2_to_h2_dev(static_cast<uint8_t>(qw.y));
          const __half2 wh5 = fp4x2_to_h2_dev(static_cast<uint8_t>(qw.y >> 8));
          const __half2 wh6 = fp4x2_to_h2_dev(static_cast<uint8_t>(qw.y >> 16));
          const __half2 wh7 = fp4x2_to_h2_dev(static_cast<uint8_t>(qw.y >> 24));
          #pragma unroll
          for (int m = 0; m < BM; ++m) {
            __half2 hd = __hmul2(wh0, s_xh2[m][t][0][lane ^ 0]);
            hd = __hfma2(wh1, s_xh2[m][t][1][lane ^ 1], hd);
            hd = __hfma2(wh2, s_xh2[m][t][2][lane ^ 2], hd);
            hd = __hfma2(wh3, s_xh2[m][t][3][lane ^ 3], hd);
            hd = __hfma2(wh4, s_xh2[m][t][4][lane ^ 4], hd);
            hd = __hfma2(wh5, s_xh2[m][t][5][lane ^ 5], hd);
            hd = __hfma2(wh6, s_xh2[m][t][6][lane ^ 6], hd);
            hd = __hfma2(wh7, s_xh2[m][t][7][lane ^ 7], hd);
            const float2 df = __half22float2(hd);
            acc[m] = fmaf(df.x + df.y, bs, acc[m]);
          }
        }
      }
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        float v = warp_reduce_sum(acc[m]) * s2;
        acc[m] = v;
        if (lane == 0 && wid >= 2) s_up[m][wid - 2] = v;
      }
      __syncthreads();
      if (lane == 0 && wid < 2) {
        const int r = r_base + (it << 1) + wid;
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          if (m < rem) {
            act_f32[static_cast<size_t>(s_e[m]) * inter + r] =
                eval_silu(is_neutr, tbl, acc[m], &ex, &tl) * s_up[m][wid];
          }
        }
      }
      st ^= 1;
      if (it + 1 < n_rt) __syncthreads();
    }
  };

  for (int base = 0; base < cnt; base += 2) {
    const int rem = min(2, cnt - base);
    if (tid < 2) {
      const int idx = (tid < rem) ? (base + tid) : base;
      const int em = sorted_entry[off + idx];
      s_e[tid] = em;
      s_tm[tid] = em / K_exp;
    }
    __syncthreads();
    if (rem == 1) run_chunk(std::integral_constant<int, 1>{}, 1);
    else          run_chunk(std::integral_constant<int, 2>{}, 2);
    if (base + 2 < cnt) __syncthreads();
  }
  if (is_neutr) cta_record_telemetry<4>(ex, tl, d_ex, d_tl, CH_MOE_MLP);
}

// [W8-A] Parameterized MAX_RB/MAX_KT: <P6, 1168, 4> drops SMEM 49.0 KB -> 39.5 KB (guaranteed 2 CTAs/SM!)
// Double-buffered s_up[2]+s_gate[2] software pipeline cuts syncs 3*n_rt-1 -> n_rt+1 when SMEM <= 48 KB.
template <bool P6 = false, int MAX_RB = 1456, int MAX_KT = 5, int ROWS_PER_CTA = 64>
__global__ __launch_bounds__(256, 2)
void k_moe_gate_up_swiglu_nvfp4_grouped_cp2_direct(
    const uint8_t* __restrict__ gate_base, int32_t gate_rb, int64_t gate_exp_bytes,
    const uint8_t* __restrict__ up_base,   int32_t up_rb,   int64_t up_exp_bytes,
    const uint8_t* const* __restrict__ grp_gate_ptrs,
    const uint8_t* const* __restrict__ grp_up_ptrs,
    const int32_t* __restrict__ d_n_unique,
    const int32_t* __restrict__ grp_eid,
    const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ sorted_entry,
    int32_t K_exp, int32_t inter, int32_t hidden,
    const float* __restrict__ x_f32, float* __restrict__ act_f32,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    int32_t max_cnt = 0,
    const __half* __restrict__ x_h = nullptr,
    const float* __restrict__ gate_p6_s2 = nullptr, const uint8_t* __restrict__ gate_p6_bo = nullptr,
    const float* __restrict__ up_p6_s2 = nullptr,   const uint8_t* __restrict__ up_p6_bo = nullptr,
    uint8_t moe_ef = 0u) {
  static_assert(ROWS_PER_CTA >= 4 && (ROWS_PER_CTA & 3) == 0 && ROWS_PER_CTA <= 64,
                "k_moe_gate_up_swiglu_nvfp4_grouped_cp2_direct ROWS_PER_CTA must be a multiple of 4 in [4, 64]");
  constexpr bool DBL_SUP_PIPE =
      (2 * 8 * MAX_RB + 5 * MAX_KT * 8 * 32 * 4 + 2 * 5 * 4 * 4 + 2 * 5 * 4 * 4 + 40) <= 49152;
  // [M9-1A] Wait on preceding router/grouping kernel before reading *d_n_unique & grp_*
  strata_pdl_wait();
  const int n_unique = *d_n_unique;
  if (static_cast<int>(blockIdx.y) >= n_unique) return;
  const int r_base = blockIdx.x * ROWS_PER_CTA;
  if (r_base >= inter) return;
  const uint64_t ef_pol = moe_ef ? strata_l2_evict_first_policy() : 0ULL;

  alignas(16) __shared__ uint8_t s_gu[2][8 * MAX_RB];    // 18,688 B (1168) or 23,296 B (1456)
  alignas(16) __shared__ __half2 s_xh2[5][MAX_KT][8][32];// 20,480 B (KT=4 -> 39.5 KB!) or 25,600 B (KT=5)
  __shared__ float s_up[DBL_SUP_PIPE ? 2 : 1][5][4];
  __shared__ float s_gate[DBL_SUP_PIPE ? 2 : 1][DBL_SUP_PIPE ? 5 : 1][DBL_SUP_PIPE ? 4 : 1];
  __shared__ int32_t s_e[5];
  __shared__ int32_t s_tm[5];
  static_assert(sizeof(s_gu) + sizeof(s_xh2) + sizeof(s_up) + sizeof(s_gate) + sizeof(s_e) + sizeof(s_tm) <= 49152,
                "k_moe_gate_up_swiglu_nvfp4_grouped_cp2_direct static SMEM exceeds 48 KB");

  const int tid    = threadIdx.x;
  const int wid    = tid >> 5;
  const int lane   = tid & 31;
  const int t128   = tid & 127;
  const bool is_u  = (tid >= 128);
  const int nb16   = hidden >> 4;
  const int cols4  = hidden >> 2;
  const int cols8  = hidden >> 3;
  const int q_rb   = hidden >> 1;
  const int s6_rb  = nvfp4_p6_s6_row_bytes(hidden);
  const int sc_off = nvfp4_scale_off(hidden);
  const int s2_off = nvfp4_s2_off(hidden);
  const int u4_half = (4 * gate_rb) >> 4;
  const int q_u4_h  = (4 * q_rb) >> 4;
  const int s6_u4_h = (4 * s6_rb) >> 4;
  const int n_k_tiles = (nb16 + 31) >> 5;
  const int n_rt = min(ROWS_PER_CTA >> 2, (inter - r_base) >> 2);
  if (n_rt <= 0) return;

  const float4* x4 = reinterpret_cast<const float4*>(x_f32);
  const uint4*  x8 = reinterpret_cast<const uint4*>(x_h);
  const int gy = static_cast<int>(gridDim.y);
  const int by = static_cast<int>(blockIdx.y);
  float ex = 0.0f, tl = 0.0f;

  // [PR-QWEN4-M8-WAVE2] Snake-stride persistent group loop (heavy g=0.. stay single-pass;
  // lightest tail groups absorb pass 1+ when gridDim.y is capped for 170-SM sm_120a).
  for (int pass = 0; ; ++pass) {
    const int g = pass * gy + ((pass & 1) ? (gy - 1 - by) : by);
    if (g >= n_unique) break;
    const int next_g = (pass + 1) * gy + (((pass + 1) & 1) ? (gy - 1 - by) : by);
    const bool is_last_g = (next_g >= n_unique);
    const int cnt = grp_cnt[g];
    if (cnt <= 0 || (max_cnt > 0 && cnt > max_cnt)) continue;

    const int off = grp_off[g];
    const int eid = grp_eid[g];
    const uint8_t* exp_p = is_u
        ? (grp_up_ptrs   ? grp_up_ptrs[g]   : (up_base   + static_cast<size_t>(eid) * up_exp_bytes))
        : (grp_gate_ptrs ? grp_gate_ptrs[g] : (gate_base + static_cast<size_t>(eid) * gate_exp_bytes));
    const float   p6_s2 = P6 ? ((wid >= 4) ? __ldg(up_p6_s2 + eid) : __ldg(gate_p6_s2 + eid)) : 0.0f;
    const uint8_t p6_bo = P6 ? ((wid >= 4) ? __ldg(up_p6_bo + eid) : __ldg(gate_p6_bo + eid)) : 0u;

    auto issue_tile = [&](int it, int st) {
      uint8_t* dst = s_gu[st] + (is_u ? (4 * gate_rb) : 0);
      if constexpr (P6) {
        const int row0 = r_base + (it << 2);
        const uint8_t* q_src  = exp_p + static_cast<size_t>(row0) * q_rb;
        const uint8_t* s6_src = exp_p + static_cast<size_t>(inter) * q_rb + static_cast<size_t>(row0) * s6_rb;
        for (int i = t128; i < q_u4_h; i += 128)  cp_async_cg_16_moe_ef(dst + (i << 4), q_src + (i << 4), ef_pol);
        for (int i = t128; i < s6_u4_h; i += 128) cp_async_cg_16_moe_ef(dst + (4 * q_rb) + (i << 4), s6_src + (i << 4), ef_pol);
      } else {
        const uint8_t* src = exp_p + static_cast<size_t>(r_base + (it << 2)) * gate_rb;
        for (int i = t128; i < u4_half; i += 128) cp_async_cg_16_moe_ef(dst + (i << 4), src + (i << 4), ef_pol);
      }
      cp_async_commit_v9();
    };

    auto run_chunk = [&](auto bm_tag, int rem, bool is_last_chunk) {
      constexpr int BM = decltype(bm_tag)::value;
      // Prefetch cold weight tile 0 BEFORE loading/converting s_xh2 (overlaps DRAM latency!).
      issue_tile(0, 0);
      // Load all BM x-vectors ONCE for all row tiles -> amortized across n_rt tiles! (Direct uint4 from L2-hot x_h when available!)
      if (x_h != nullptr) {
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          const uint4* xrow = x8 + static_cast<size_t>(s_tm[m]) * cols8;
          for (int j = tid; j < cols8; j += 256) {
            const int blk16 = j >> 1;
            const int t_idx = blk16 >> 5;
            const int sl    = blk16 & 31;
            const int sp    = (j & 1) << 2;
            const uint4 xv  = __ldg(xrow + j);
            s_xh2[m][t_idx][sp + 0][sl] = *reinterpret_cast<const __half2*>(&xv.x);
            s_xh2[m][t_idx][sp + 1][sl] = *reinterpret_cast<const __half2*>(&xv.y);
            s_xh2[m][t_idx][sp + 2][sl] = *reinterpret_cast<const __half2*>(&xv.z);
            s_xh2[m][t_idx][sp + 3][sl] = *reinterpret_cast<const __half2*>(&xv.w);
          }
        }
      } else {
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          const float4* xrow = x4 + static_cast<size_t>(s_tm[m]) * cols4;
          for (int j = tid; j < cols4; j += 256) {
            const int blk16 = j >> 2;
            const int t_idx = blk16 >> 5;
            const int sl    = blk16 & 31;
            const int sp    = (j & 3) << 1;
            const float4 xv = __ldg(xrow + j);
            s_xh2[m][t_idx][sp + 0][sl] = __floats2half2_rn(
                fminf(fmaxf(xv.x, -65000.0f), 65000.0f), fminf(fmaxf(xv.y, -65000.0f), 65000.0f));
            s_xh2[m][t_idx][sp + 1][sl] = __floats2half2_rn(
                fminf(fmaxf(xv.z, -65000.0f), 65000.0f), fminf(fmaxf(xv.w, -65000.0f), 65000.0f));
          }
        }
      }
      auto compute_tile = [&](int st, float (&acc)[BM], float& s2_out) {
        const uint8_t* qp;
        const uint32_t* s32 = nullptr;
        if constexpr (P6) {
          const int w4 = wid & 3;
          uint8_t* half_p = s_gu[st] + ((wid >= 4) ? (4 * gate_rb) : 0);
          qp     = half_p + w4 * q_rb;
          s32    = reinterpret_cast<const uint32_t*>(half_p + 4 * q_rb + w4 * s6_rb);
          s2_out = p6_s2;
        } else {
          qp     = s_gu[st] + wid * gate_rb;
          s2_out = *reinterpret_cast<const float*>(qp + s2_off);
        }
        #pragma unroll
        for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

        for (int t = 0; t < n_k_tiles; ++t) {
          const int k_blk = (t << 5) + lane;
          if (k_blk < nb16) {
            const uint2 qw = *reinterpret_cast<const uint2*>(qp + (k_blk << 3));
            const uint8_t sc_b = P6 ? nvfp4_p6_get_u8(s32, k_blk, p6_bo) : qp[sc_off + k_blk];
            const float bs = fp8_e4m3_to_fp32(sc_b);
            __half2 wh[8];
            dequant_nvfp4_u2_h2_fast(qw, wh);
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
              __half2 hd = __hmul2(wh[0], s_xh2[m][t][0][lane]);
              hd = __hfma2(wh[1], s_xh2[m][t][1][lane], hd);
              hd = __hfma2(wh[2], s_xh2[m][t][2][lane], hd);
              hd = __hfma2(wh[3], s_xh2[m][t][3][lane], hd);
              hd = __hfma2(wh[4], s_xh2[m][t][4][lane], hd);
              hd = __hfma2(wh[5], s_xh2[m][t][5][lane], hd);
              hd = __hfma2(wh[6], s_xh2[m][t][6][lane], hd);
              hd = __hfma2(wh[7], s_xh2[m][t][7][lane], hd);
              const float2 df = __half22float2(hd);
              acc[m] = fmaf(df.x + df.y, bs, acc[m]);
            }
          }
        }
      };

      if constexpr (DBL_SUP_PIPE) {
        // Software-pipelined double-buffered s_up[2] + s_gate[2]: 1 __syncthreads() per row tile (n_rt+1 total vs 3*n_rt-1!).
        int st = 0;
        for (int it = 0; it < n_rt; ++it) {
          cp_async_wait_v9<0>();
          __syncthreads();
          if (it + 1 < n_rt) issue_tile(it + 1, st ^ 1);
          if (it > 0 && lane == 0 && wid < 4) {
            const int prev_st = st ^ 1;
            const int prev_r = r_base + ((it - 1) << 2) + wid;
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
              if (m < rem) {
                act_f32[static_cast<size_t>(s_e[m]) * inter + prev_r] =
                    s_gate[prev_st][m][wid] * s_up[prev_st][m][wid];
              }
            }
          }
          float acc[BM];
          float s2 = 0.0f;
          compute_tile(st, acc, s2);
          #pragma unroll
          for (int m = 0; m < BM; ++m) {
            const float v = warp_reduce_sum(acc[m]) * s2;
            if (lane == 0) {
              if (wid >= 4) s_up[st][m][wid - 4] = v;
              else if (m < rem) s_gate[st][m][wid] = eval_silu(is_neutr, tbl, v, &ex, &tl);
            }
          }
          st ^= 1;
        }
        __syncthreads();
        if (is_last_g && is_last_chunk) strata_pdl_launch_dependents();
        if (lane == 0 && wid < 4) {
          const int last_st = st ^ 1;
          const int last_r = r_base + ((n_rt - 1) << 2) + wid;
          #pragma unroll
          for (int m = 0; m < BM; ++m) {
            if (m < rem) {
              act_f32[static_cast<size_t>(s_e[m]) * inter + last_r] =
                  s_gate[last_st][m][wid] * s_up[last_st][m][wid];
            }
          }
        }
      } else {
        int st = 0;
        for (int it = 0; it < n_rt; ++it) {
          if (it + 1 < n_rt) { issue_tile(it + 1, st ^ 1); cp_async_wait_v9<1>(); }
          else               { cp_async_wait_v9<0>(); }
          __syncthreads();
          float acc[BM];
          float s2 = 0.0f;
          compute_tile(st, acc, s2);
          #pragma unroll
          for (int m = 0; m < BM; ++m) {
            const float v = warp_reduce_sum(acc[m]) * s2;
            acc[m] = v;
            if (lane == 0 && wid >= 4) s_up[0][m][wid - 4] = v;
          }
          __syncthreads();
          if (is_last_g && is_last_chunk && it + 1 == n_rt) strata_pdl_launch_dependents();
          if (lane == 0 && wid < 4) {
            const int r = r_base + (it << 2) + wid;
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
              if (m < rem) {
                act_f32[static_cast<size_t>(s_e[m]) * inter + r] =
                    eval_silu(is_neutr, tbl, acc[m], &ex, &tl) * s_up[0][m][wid];
              }
            }
          }
          st ^= 1;
          if (it + 1 < n_rt) __syncthreads();
        }
      }
    };

    for (int base = 0; base < cnt; base += 5) {
      const int rem = min(5, cnt - base);
      const bool is_last_chunk = (base + 5 >= cnt);
      if (tid < 5) {
        const int idx = (tid < rem) ? (base + tid) : base;
        const int ev = sorted_entry[off + idx];
        s_e[tid] = ev;
        s_tm[tid] = ev / K_exp;
      }
      __syncthreads();
      if (rem == 1)      run_chunk(std::integral_constant<int, 1>{}, 1, is_last_chunk);
      else if (rem == 2) run_chunk(std::integral_constant<int, 2>{}, 2, is_last_chunk);
      else if (rem == 3) run_chunk(std::integral_constant<int, 3>{}, 3, is_last_chunk);
      else if (rem == 4) run_chunk(std::integral_constant<int, 4>{}, 4, is_last_chunk);
      else               run_chunk(std::integral_constant<int, 5>{}, rem, is_last_chunk);
      if (base + 5 < cnt) __syncthreads();
    }
    if (!is_last_g) __syncthreads();
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_MOE_MLP);
}

// V10 / [W8-A] Direct-Grid 2-Stage cp.async.cg.L2::256B Grouped MoE Down Projection
// MAX_T3=2 (inter<=512): 17.1 KB SMEM (P6) -> 5 CTAs/SM on GB10 + 1 sync/tile pipelined prefetch!
template <bool P6 = false, int MAX_T3 = 3, int ROWS_PER_CTA = 256>
__global__ __launch_bounds__(256, 3)
void k_moe_down_proj_nvfp4_grouped_cp2_direct(
    const uint8_t* __restrict__ down_base, int32_t down_rb, int64_t down_exp_bytes,
    const uint8_t* const* __restrict__ grp_down_ptrs,
    const int32_t* __restrict__ d_n_unique,
    const int32_t* __restrict__ grp_eid,
    const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ sorted_entry,
    int32_t hidden, int32_t inter,
    const float* __restrict__ act_f32, float* __restrict__ moe_down_tmp,
    int32_t max_cnt = 0,
    const float* __restrict__ sel_weights = nullptr, int32_t K_exp = 0, float* __restrict__ moe_out_acc = nullptr,
    const float* __restrict__ down_p6_s2 = nullptr, const uint8_t* __restrict__ down_p6_bo = nullptr,
    uint8_t moe_ef = 0u) {
  static_assert(ROWS_PER_CTA >= 16 && (ROWS_PER_CTA & 15) == 0 && ROWS_PER_CTA <= 256,
                "k_moe_down_proj_nvfp4_grouped_cp2_direct ROWS_PER_CTA must be a multiple of 16 in [16, 256]");
  // [PDL-FIX] Wait on primary kernel BEFORE reading *d_n_unique, grp_*, sorted_entry, and sel_weights.
  strata_pdl_wait();
  const int n_unique = *d_n_unique;
  if (static_cast<int>(blockIdx.y) >= n_unique) return;
  const int r_base = blockIdx.x * ROWS_PER_CTA;
  if (r_base >= hidden) return;
  const uint64_t ef_pol = moe_ef ? strata_l2_evict_first_policy() : 0ULL;

  constexpr int MAX_W_RB = (MAX_T3 <= 2) ? (P6 ? 288 : 320) : (P6 ? 420 : 448);
  alignas(16) __shared__ uint8_t s_w[2][16 * MAX_W_RB]; // 9,216 B (T3=2,P6) .. 14,336 B (T3=3,raw)
  alignas(16) __shared__ __half2 s_xh2[8][MAX_T3][8][16]; // 8,192 B (T3=2 -> 17.5 KB!) or 12,288 B (T3=3)
  __shared__ int32_t s_em[8];
  __shared__ int32_t s_tok[8];
  __shared__ float s_sw[8];

  const int tid    = threadIdx.x;
  const int hw     = tid >> 4;
  const int lane16 = tid & 15;
  const int nb16   = inter >> 4;
  const int cols4  = inter >> 2;
  const int q_rb   = inter >> 1;
  const int s6_rb  = nvfp4_p6_s6_row_bytes(inter);
  const int sc_off = nvfp4_scale_off(inter);
  const int s2_off = nvfp4_s2_off(inter);
  const int u4_cnt    = (16 * down_rb) >> 4;
  const int q_u4_cnt  = (16 * q_rb) >> 4;
  const int s6_u4_cnt = (16 * s6_rb) >> 4;
  const int n_rt   = min(ROWS_PER_CTA >> 4, (hidden - r_base) >> 4);
  if (n_rt <= 0) return;

  const float4* x4 = reinterpret_cast<const float4*>(act_f32);
  const int blk16  = tid >> 2;
  const int lt_idx = blk16 >> 4;
  const int ls_ln  = blk16 & 15;
  const int ls_sp  = (tid & 3) << 1;
  const int gy = static_cast<int>(gridDim.y);
  const int by = static_cast<int>(blockIdx.y);

  // [PR-QWEN4-M8-WAVE2] Snake-stride persistent group loop matching cp2_direct GU.
  for (int pass = 0; ; ++pass) {
    const int g = pass * gy + ((pass & 1) ? (gy - 1 - by) : by);
    if (g >= n_unique) break;
    const int next_g = (pass + 1) * gy + (((pass + 1) & 1) ? (gy - 1 - by) : by);
    const bool is_last_g = (next_g >= n_unique);
    const int cnt = grp_cnt[g];
    if (cnt <= 0 || (max_cnt > 0 && cnt > max_cnt)) continue;

    const int off = grp_off[g];
    const int eid = grp_eid[g];
    const uint8_t* d_exp = grp_down_ptrs ? grp_down_ptrs[g] : (down_base + static_cast<size_t>(eid) * down_exp_bytes);
    const float   p6_s2 = P6 ? __ldg(down_p6_s2 + eid) : 0.0f;
    const uint8_t p6_bo = P6 ? __ldg(down_p6_bo + eid) : 0u;

    auto issue_w = [&](int it, int st) {
      uint8_t* dst = s_w[st];
      if constexpr (P6) {
        const int row0 = r_base + (it << 4);
        const uint8_t* q_src  = d_exp + static_cast<size_t>(row0) * q_rb;
        const uint8_t* s6_src = d_exp + static_cast<size_t>(hidden) * q_rb + static_cast<size_t>(row0) * s6_rb;
        for (int i = tid; i < q_u4_cnt; i += 256) cp_async_cg_16_moe_ef(dst + (i << 4), q_src + (i << 4), ef_pol);
        if (tid < s6_u4_cnt) cp_async_cg_16_moe_ef(dst + (16 * q_rb) + (tid << 4), s6_src + (tid << 4), ef_pol);
      } else {
        const uint8_t* src = d_exp + static_cast<size_t>(r_base + (it << 4)) * down_rb;
        if (tid < u4_cnt) cp_async_cg_16_moe_ef(dst + (tid << 4), src + (tid << 4), ef_pol);
        if (tid + 256 < u4_cnt) cp_async_cg_16_moe_ef(dst + ((tid + 256) << 4), src + ((tid + 256) << 4), ef_pol);
      }
      cp_async_commit_v9();
    };

    auto run_chunk = [&](auto bm_tag, int rem, bool is_last_chunk) {
      constexpr int BM = decltype(bm_tag)::value;
      // Prefetch cold routed expert weight tile 0 (strata_pdl_wait already completed at kernel entry).
      issue_w(0, 0);
      if (tid < cols4) {
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          const float4 xv = *(x4 + static_cast<size_t>(s_em[m]) * cols4 + tid);
          s_xh2[m][lt_idx][ls_sp + 0][ls_ln] = __floats2half2_rn(
              fminf(fmaxf(xv.x, -65000.0f), 65000.0f), fminf(fmaxf(xv.y, -65000.0f), 65000.0f));
          s_xh2[m][lt_idx][ls_sp + 1][ls_ln] = __floats2half2_rn(
              fminf(fmaxf(xv.z, -65000.0f), 65000.0f), fminf(fmaxf(xv.w, -65000.0f), 65000.0f));
        }
      }
      int st = 0;
      for (int it = 0; it < n_rt; ++it) {
        // 1 __syncthreads() per row tile (n_rt total vs 2*n_rt-1): wait for tile `it`,
        // publish s_w[st] and finish reads of s_w[st^1], then prefetch `it+1` into s_w[st^1].
        cp_async_wait_v9<0>();
        __syncthreads();
        if (it + 1 < n_rt) issue_w(it + 1, st ^ 1);

        const uint8_t* qp;
        const uint32_t* s32 = nullptr;
        float s2;
        if constexpr (P6) {
          qp  = s_w[st] + hw * q_rb;
          s32 = reinterpret_cast<const uint32_t*>(s_w[st] + 16 * q_rb + hw * s6_rb);
          s2  = p6_s2;
        } else {
          qp = s_w[st] + hw * down_rb;
          s2 = *reinterpret_cast<const float*>(qp + s2_off);
        }
        const int r = r_base + (it << 4) + hw;
        float acc[BM];
        #pragma unroll
        for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

        #pragma unroll
        for (int ti = 0; ti < MAX_T3; ++ti) {
          const int k_blk = (ti << 4) + lane16;
          if (k_blk < nb16) {
            const uint2 qw = *reinterpret_cast<const uint2*>(qp + (k_blk << 3));
            const uint8_t sc_b = P6 ? nvfp4_p6_get_u8(s32, k_blk, p6_bo) : qp[sc_off + k_blk];
            const float bs = fp8_e4m3_to_fp32(sc_b);
            __half2 wh[8];
            dequant_nvfp4_u2_h2_fast(qw, wh);
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
              __half2 hd = __hmul2(wh[0], s_xh2[m][ti][0][lane16]);
              hd = __hfma2(wh[1], s_xh2[m][ti][1][lane16], hd);
              hd = __hfma2(wh[2], s_xh2[m][ti][2][lane16], hd);
              hd = __hfma2(wh[3], s_xh2[m][ti][3][lane16], hd);
              hd = __hfma2(wh[4], s_xh2[m][ti][4][lane16], hd);
              hd = __hfma2(wh[5], s_xh2[m][ti][5][lane16], hd);
              hd = __hfma2(wh[6], s_xh2[m][ti][6][lane16], hd);
              hd = __hfma2(wh[7], s_xh2[m][ti][7][lane16], hd);
              const float2 df = __half22float2(hd);
              acc[m] = fmaf(df.x + df.y, bs, acc[m]);
            }
          }
        }
        if (is_last_g && is_last_chunk && it + 1 == n_rt) strata_pdl_launch_dependents();
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          float v = acc[m];
          v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
          v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
          v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
          v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
          if (lane16 == 0 && m < rem) {
            if (moe_out_acc != nullptr) {
              atomicAdd(&moe_out_acc[static_cast<size_t>(s_tok[m]) * hidden + r], v * (s2 * s_sw[m]));
            } else {
              moe_down_tmp[static_cast<size_t>(s_em[m]) * hidden + r] = v * s2;
            }
          }
        }
        st ^= 1;
      }
    };

    for (int base = 0; base < cnt; base += 8) {
      const int rem = min(8, cnt - base);
      const bool is_last_chunk  = (base + 8 >= cnt);
      if (tid < 8) {
        const int idx = (tid < rem) ? (base + tid) : base;
        const int em = sorted_entry[off + idx];
        s_em[tid] = em;
        if (moe_out_acc != nullptr) {
          s_tok[tid] = em / K_exp;
          s_sw[tid] = sel_weights ? __ldg(sel_weights + em) : 1.0f;
        }
      }
      __syncthreads();
      if (rem == 1)      run_chunk(std::integral_constant<int, 1>{}, 1, is_last_chunk);
      else if (rem == 2) run_chunk(std::integral_constant<int, 2>{}, 2, is_last_chunk);
      else if (rem == 3) run_chunk(std::integral_constant<int, 3>{}, 3, is_last_chunk);
      else if (rem == 4) run_chunk(std::integral_constant<int, 4>{}, 4, is_last_chunk);
      else if (rem == 5) run_chunk(std::integral_constant<int, 5>{}, 5, is_last_chunk);
      else if (rem == 6) run_chunk(std::integral_constant<int, 6>{}, 6, is_last_chunk);
      else if (rem == 7) run_chunk(std::integral_constant<int, 7>{}, 7, is_last_chunk);
      else               run_chunk(std::integral_constant<int, 8>{}, rem, is_last_chunk);
      if (base + 8 < cnt) __syncthreads();
    }
    if (!is_last_g) __syncthreads();
  }
}


}  // namespace strata
#endif  // STRATA_GPU
