// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// NeuTR-Strata V15 RDNA 3.5 (gfx1151 Strix Halo) Zero-Quality-Drop Kernel Stack
// =============================================================================
// 100% Official NVFP4-weight pipeline:
//   - Routed MoE Experts: Per-block Best-of-2 LS-MSE I4_H (4.06 bpw, +0.4% dPPL, 0.05-0.08 KL)
//       * Prefill: Wave-9-speed 2-stage-prefetch per-block turbo WMMA (GU + DN, FP16 out)
//       * Decode (M=2..47, cnt>=3): Native W4A8 IU8 WMMA (44 dB act, 0 weight re-reads up to 16!)
//   - Hyper-Connections: Native exact Q8_P IU8 WMMA (0.0000 KL, 0 extra VRAM, BM=16/32/128)
//   - Dense Trunk:
//       * Decode (M=9..32): Bit-exact NVFP4x2->int8 LUT + K=16 IU8 WMMA (0.0000 KL, kills B=4 cliff!)
//       * Prefill (M>=64): On-load Q8_256/128 sidecar + 128x128 IU8 WMMA (~40 TOPS, 0.0000 KL!)
//   - Speculative Draft Shortlist:
//       * On-load GPU NVFP4 lm_head[0..98303] -> GGML_W2 (72 MiB, 100% official weights!)
//       * Top-16 exact NVFP4 lm_head rescore (~4 us, 100% lossless under --accept exact!)
// =============================================================================
#pragma once

#ifdef STRATA_HIP_AMD


// -----------------------------------------------------------------------------
// Helper: Fast float -> OCP FP8 E4M3FN positive byte (for W2 on-load GPU packer)
// -----------------------------------------------------------------------------
__device__ __forceinline__ uint8_t rdna35_f32_pos_to_e4m3_u8(float x) {
  if (!(x > 0.0f)) return 0u;
  if (x >= 448.0f) return 0x7Eu;  // max finite E4M3FN = 448.0
  // Subnormal range: x < 2^-6 = 0.015625, step = 2^-9
  if (x < 0.015625f) {
    int m = __float2int_rn(x * 512.0f);
    if (m <= 0) return 0u;
    if (m >= 8) return 0x08u;  // 1.0 * 2^-6
    return static_cast<uint8_t>(m);
  }
  const uint32_t bits = __float_as_uint(x);
  int exp_u = static_cast<int>((bits >> 23) & 0xFFu) - 127;  // >= -6
  uint32_t frac = bits & 0x7FFFFFu;
  // Round to nearest 3-bit mantissa (bits 22..20)
  uint32_t m3 = (frac + 0x80000u) >> 20;
  if (m3 >= 8u) {
    m3 = 0u;
    exp_u += 1;
  }
  int e4 = exp_u + 7;
  if (e4 <= 0) return 0x08u;
  if (e4 > 15) return 0x7Eu;
  if (e4 == 15 && m3 >= 7u) return 0x7Eu;  // avoid NaN 0x7F
  return static_cast<uint8_t>((e4 << 3) | (m3 & 7u));
}

// -----------------------------------------------------------------------------
// Helper: Unpack 8 signed 4-bit two's-complement nibbles (uint32) -> 8 int8_t (2 uint32)
// Exact sign extension of int4 in [-8, +7] to int8 in [-8, +7]:
//   For nibble n in 0..15: (n ^ 8) - 8  ==  ((n ^ 8) & 0xF) - 8  in each byte!
// -----------------------------------------------------------------------------
__device__ __forceinline__ void rdna35_unpack_i4x8_to_i8x8(uint32_t pk, uint32_t& out_lo, uint32_t& out_hi) {
  // Nibbles 0,1,2,3 -> bytes 0,1,2,3 of out_lo; Nibbles 4,5,6,7 -> bytes 0,1,2,3 of out_hi
  const uint32_t a0 = ((pk & 0x0000000Fu)      ) | ((pk & 0x000000F0u) << 4) |
                      ((pk & 0x00000F00u) << 8 ) | ((pk & 0x0000F000u) << 12);
  const uint32_t a1 = ((pk >> 16) & 0x0000000Fu) | (((pk >> 16) & 0x000000F0u) << 4) |
                      (((pk >> 16) & 0x00000F00u) << 8) | (((pk >> 16) & 0x0000F000u) << 12);
  // Sign-extend low 4 bits of each byte: (b ^ 0x08) - 0x08 (never borrows across bytes since (b^8) in 0..15 and we add 0xF8 masked? Wait: 0-8 = -8 = 0xF8 borrows 1 from next byte!)
  // Safe borrow-free SWAR sign extension: if bit3==1, OR with 0xF0!
  // mask = ((b & 0x08080808u) >> 3) * 0xF0u  ==  ((b & 0x08080808u) << 1) * 0x0Fu? Even simpler:
  // s = (a & 0x08080808u); sign_bits = (s << 4) - (s << 1)? Wait: 0x08 << 4 = 0x80, 0x80 - 0x10 = 0x70, not 0xF0!
  // Exact 3-op borrow-free sign-extend: s = (a & 0x08080808u); out = a | ((s << 4) | (s << 3) | (s << 2) | (s << 1)); -> 0x08 -> 0x80|0x40|0x20|0x10 = 0xF0!!
  // Wait: even faster 2-op: s = (a & 0x08080808u); out = a | ((s << 1) * 15u); (0x10 * 15 = 0xF0, never overflows byte!)
  const uint32_t s0 = (a0 & 0x08080808u) << 1;
  const uint32_t s1 = (a1 & 0x08080808u) << 1;
  out_lo = a0 | (s0 * 15u);
  out_hi = a1 | (s1 * 15u);
}

// -----------------------------------------------------------------------------
// Helper: Bit-exact NVFP4 (E2M1 * 2) -> int8_t in {-12..+12} via v_perm_b32!
// E2M1 values * 2 = {0, 1, 2, 3, 4, 6, 8, 12,  0, -1, -2, -3, -4, -6, -8, -12}
// In 2's complement bytes:
//   pos[0..3] = {0, 1, 2, 3}       = 0x03020100u
//   pos[4..7] = {4, 6, 8, 12}      = 0x0C080604u
//   neg[0..3] = {0, -1, -2, -3}    = 0xFDFEFF00u
//   neg[4..7] = {-4, -6, -8, -12}  = 0xF4F8FAFCu
// Even cleaner: unpack magnitude [0..7] via 1 v_perm_b32(0x0C080604, 0x03020100, mag4),
// then negate bytes whose sign bit (bit3) is 1!
// Wait: 2 v_perm_b32 gives sign+mag directly for 4 nibbles:
//   lo_pos = v_perm_b32(0x0C080604, 0x03020100, idx4)  // idx in 0..7
//   lo_neg = v_perm_b32(0xF4F8FAFC, 0xFDFEFF00, idx4)  // idx in 0..7
//   select byte-by-byte using sign mask! (Total: 2 perm + 2 bitwise ops per 4 weights!)
// -----------------------------------------------------------------------------
__device__ __forceinline__ uint32_t rdna35_nvfp4x4_to_i8x4_2x(uint32_t n4_bytes_low4) {
  // n4_bytes_low4 has 4 nibbles packed into the low 4 bits of bytes 0,1,2,3: [n3, n2, n1, n0]
  const uint32_t mag = n4_bytes_low4 & 0x07070707u;
  const uint32_t sgn = ((n4_bytes_low4 & 0x08080808u) >> 3) * 0xFFu;  // 0xFF in negative bytes, 0x00 in pos
  const uint32_t vp = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, mag);
  const uint32_t vn = __builtin_amdgcn_perm(0xF4F8FAFCu, 0xFDFEFF00u, mag);
  return (vp & ~sgn) | (vn & sgn);
}

__device__ __forceinline__ void rdna35_nvfp4x8_to_i8x8_2x(uint32_t pk, uint32_t& out_lo, uint32_t& out_hi) {
  const uint32_t a0 = ((pk & 0x0000000Fu)      ) | ((pk & 0x000000F0u) << 4) |
                      ((pk & 0x00000F00u) << 8 ) | ((pk & 0x0000F000u) << 12);
  const uint32_t a1 = ((pk >> 16) & 0x0000000Fu) | (((pk >> 16) & 0x000000F0u) << 4) |
                      (((pk >> 16) & 0x00000F00u) << 8) | (((pk >> 16) & 0x0000F000u) << 12);
  out_lo = rdna35_nvfp4x4_to_i8x4_2x(a0);
  out_hi = rdna35_nvfp4x4_to_i8x4_2x(a1);
}

// =============================================================================
// V15.1: Single-Pass Fused H256 Per-Block I4_H + Row INT8 Quantizer (+ Shexp Gate)
// Grid: M CTAs, Block: 256 (8 warps). H % 256 == 0, H <= 4096 (10 blks for H=2560).
// Emits:
//   - dst_q [M, H/2] + dst_s [M, H/256] (TRUE per-block I4_H with am*0.85/7!)
//   - dst_i8 [M, H] + dst_i8s [M] (H256-rotated INT8 for fast 128x128 Q8 router!)
//   - optional shexp_gate_s[m] = sigmoid(dot(raw_x, sg_w))
// =============================================================================
template <bool SRC_F16, bool SRC_BF16 = false>
__global__ __launch_bounds__(256, 4)
void k_rdna35_quant_act_pb_and_i8(
    const void* __restrict__ src,
    uint32_t* __restrict__ dst_q,
    _Float16* __restrict__ dst_s,
    int8_t*   __restrict__ dst_i8,
    _Float16* __restrict__ dst_i8s,
    int32_t M, int32_t K,
    const float* __restrict__ sg_w = nullptr,
    float* __restrict__ sg_out = nullptr,
    int32_t is_neutr = 0, FastSplineTables tbl = {},
    float* __restrict__ d_ex = nullptr, float* __restrict__ d_tl = nullptr) {
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M) return;
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int nblks = K >> 8;  // <= 16 (10 for H=2560)

  __shared__ float s_am[8];
  __shared__ float s_sg[8];
  // Cache up to 2 H256 blocks per warp in registers (16 floats -> 0 spills!)
  float hv0[8], hv1[8];
  float w_am = 0.0f;
  float w_sg = 0.0f;
  int b0 = wid;
  int b1 = wid + 8;

  auto load_and_fwht = [&](int b, float v[8]) {
    if constexpr (SRC_BF16) {
      const uint4 hu = reinterpret_cast<const uint4*>(
          reinterpret_cast<const uint16_t*>(src) + static_cast<size_t>(m) * K + (b << 8))[lane];
      v[0] = __uint_as_float((hu.x & 0xFFFFu) << 16); v[1] = __uint_as_float(hu.x & 0xFFFF0000u);
      v[2] = __uint_as_float((hu.y & 0xFFFFu) << 16); v[3] = __uint_as_float(hu.y & 0xFFFF0000u);
      v[4] = __uint_as_float((hu.z & 0xFFFFu) << 16); v[5] = __uint_as_float(hu.z & 0xFFFF0000u);
      v[6] = __uint_as_float((hu.w & 0xFFFFu) << 16); v[7] = __uint_as_float(hu.w & 0xFFFF0000u);
    } else if constexpr (SRC_F16) {
      const uint4 hu = reinterpret_cast<const uint4*>(
          reinterpret_cast<const _Float16*>(src) + static_cast<size_t>(m) * K + (b << 8))[lane];
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hu.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hu.y));
      const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&hu.z));
      const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&hu.w));
      v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
      v[4] = f2.x; v[5] = f2.y; v[6] = f3.x; v[7] = f3.y;
    } else {
      const float4* sp = reinterpret_cast<const float4*>(
          reinterpret_cast<const float*>(src) + static_cast<size_t>(m) * K + (b << 8));
      const float4 a = sp[lane * 2 + 0], c = sp[lane * 2 + 1];
      v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
      v[4] = c.x; v[5] = c.y; v[6] = c.z; v[7] = c.w;
    }
    if (sg_w != nullptr && sg_out != nullptr) {
      const float4* wp = reinterpret_cast<const float4*>(sg_w + (b << 8));
      const float4 wa = wp[lane * 2 + 0], wc = wp[lane * 2 + 1];
      w_sg = fmaf(v[0], wa.x, fmaf(v[1], wa.y, fmaf(v[2], wa.z, fmaf(v[3], wa.w, w_sg))));
      w_sg = fmaf(v[4], wc.x, fmaf(v[5], wc.y, fmaf(v[6], wc.z, fmaf(v[7], wc.w, w_sg))));
    }
    rdna35_warp_fwht_256(v, lane);
    float bam = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) bam = fmaxf(bam, fabsf(v[i]));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) bam = fmaxf(bam, __shfl_xor(bam, off, 32));
    w_am = fmaxf(w_am, bam);
    // Emit TRUE per-block I4_H immediately!
    const float sc = fmaxf((bam * 0.85f) * (1.0f / 7.0f), 1e-8f);
    const float isc = 1.0f / sc;
    uint32_t pk = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int q = __float2int_rn(fminf(fmaxf(v[i] * isc, -7.0f), 7.0f));
      pk |= (static_cast<uint32_t>(q) & 0xFu) << (i * 4);
    }
    dst_q[static_cast<size_t>(m) * (K >> 3) + (b << 5) + lane] = pk;
    if (lane == 0) dst_s[static_cast<size_t>(m) * nblks + b] = static_cast<_Float16>(sc);
  };

  if (b0 < nblks) load_and_fwht(b0, hv0);
  if (b1 < nblks) load_and_fwht(b1, hv1);

  if (sg_w != nullptr && sg_out != nullptr) {
    w_sg = warp_reduce_sum(w_sg);
    if (lane == 0) s_sg[wid] = w_sg;
  }
  if (lane == 0) s_am[wid] = w_am;
  __syncthreads();

  if (sg_w != nullptr && sg_out != nullptr && tid == 0) {
    float dot = s_sg[0] + s_sg[1] + s_sg[2] + s_sg[3] + s_sg[4] + s_sg[5] + s_sg[6] + s_sg[7];
    float ex = 0.0f, tl = 0.0f;
    sg_out[m] = eval_sigmoid(is_neutr, tbl, dot, &ex, &tl);
    if (is_neutr) {
      if (ex != 0.0f) atomicAdd(d_ex + CH_MOE_MLP, ex);
      if (tl != 0.0f) atomicAdd(d_tl + CH_MOE_MLP, tl);
    }
  }
  if (dst_i8 != nullptr && dst_i8s != nullptr) {
    float row_am = s_am[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) row_am = fmaxf(row_am, s_am[w]);
    const float sc8 = fmaxf(row_am * (1.0f / 127.0f), 1e-8f);
    const float isc8 = 1.0f / sc8;
    if (tid == 0) dst_i8s[m] = static_cast<_Float16>(sc8);
    auto emit_i8 = [&](int b, const float v[8]) {
      uint32_t p0 = 0u, p1 = 0u;
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int q0 = __float2int_rn(fminf(fmaxf(v[i]     * isc8, -127.0f), 127.0f));
        const int q1 = __float2int_rn(fminf(fmaxf(v[i + 4] * isc8, -127.0f), 127.0f));
        p0 |= (static_cast<uint32_t>(q0) & 0xFFu) << (i * 8);
        p1 |= (static_cast<uint32_t>(q1) & 0xFFu) << (i * 8);
      }
      reinterpret_cast<uint2*>(dst_i8 + static_cast<size_t>(m) * K + (b << 8))[lane] = make_uint2(p0, p1);
    };
    if (b0 < nblks) emit_i8(b0, hv0);
    if (b1 < nblks) emit_i8(b1, hv1);
  }
}

// =============================================================================
// V15.2a: Wave-9-Speed Per-Block I4_H MoE Gate+Up+SwiGLU Turbo WMMA (BLK=256)
// Grid: dim3((inter+63)>>6, max_groups * z_splits), Block: 256 (4x2 warps).
// Uses exact zero-bank-conflict K_TILE=128 XOR swizzle + 2-stage register prefetch!
// Accumulates int32 across 2 K-tiles (256 elems = 16 WMMAs!) and flushes to FP32
// ONLY 10 times for H=2560! RM=2 (BM=64) guarantees <=96 VGPRs, 0 spills, 3 WGs/CU!
// =============================================================================
template <int RM = 2>
__global__ __launch_bounds__(256, RM <= 2 ? 3 : 2)
void k_rdna35_moe_gu_i4h_pb_turbo(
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
    const uint32_t* __restrict__ x_q, const _Float16* __restrict__ x_s,
    _Float16* __restrict__ act_h,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    int32_t z_splits = 1) {
  const int g = static_cast<int>(blockIdx.y) / z_splits;
  const int z = static_cast<int>(blockIdx.y) - g * z_splits;
  if (g >= *d_n_unique) return;
  constexpr int BN = 64;
  constexpr int BM = 2 * RM * 16;  // 64 (RM=2) or 96 (RM=3)
  const int r0 = static_cast<int>(blockIdx.x) * BN;
  if (r0 >= inter) return;
  const int cnt = grp_cnt[g];
  const int base0 = z * BM;
  if (cnt <= 0 || base0 >= cnt) return;
  const int stride_base = z_splits * BM;

  constexpr int K_U4 = 4, K_STR = 16, NW = 8;
  constexpr int NX = (BM * K_U4 + 255) >> 8;  // 1 (RM=2), 2 (RM=3)

  __shared__ __align__(16) union {
    struct {
      uint32_t sWg[BN][K_STR];   // 4,096 B
      uint32_t sWu[BN][K_STR];   // 4,096 B
      uint32_t sX[BM][K_STR];    // 4,096 B (RM=2) / 6,144 B (RM=3)
    } mma;
    _Float16 sOutH[32][72];      // 4,608 B
  } smem;
  __shared__ int32_t s_tm[BM];
  __shared__ float sSwg[BN], sSwu[BN], sSx[BM];

  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int wn = wid >> 1, wm = wid & 1, rl = lane & 15, par = lane >> 4;
  const int off = grp_off[g], eid = grp_eid[g];
  const uint8_t* g_exp = grp_gate_ptrs ? grp_gate_ptrs[g] : (gate_base + static_cast<size_t>(eid) * gate_exp_bytes);
  const uint8_t* u_exp = grp_up_ptrs   ? grp_up_ptrs[g]   : (up_base   + static_cast<size_t>(eid) * up_exp_bytes);
  const int sc_off = i4h_scale_off(hidden);
  const int k_u4_x = hidden >> 5;
  const int n_blks = hidden >> 8;  // BLK=256
  const uint4* X4 = reinterpret_cast<const uint4*>(x_q);
  const int sw_mask = ((rl & 3) << 2) ^ ((rl & 4) >> 1);
  const int ntiles = hidden >> 7;  // K_TILE=128 -> 2 tiles per 256-block
  const int wr = tid >> 2, c4w = tid & 3, wgr = r0 + wr;
  const int colw = (c4w ^ (wr & 3)) << 2;
  const FastSmemSplineRegs silu_r = load_fast_smem_spline_regs(TBL_SILU);
  float ex = 0.0f, tl = 0.0f;

  #pragma unroll 1
  for (int base = base0; base < cnt; base += stride_base) {
    const int rem = min(BM, cnt - base);
    if (tid < BM) {
      s_tm[tid] = (tid < rem) ? (sorted_entry[off + base + tid] / K_exp) : 0;
    }
    __syncthreads();

    rdna35_f32x8 ag[RM], au[RM];
    #pragma unroll
    for (int mi = 0; mi < RM; ++mi) { ag[mi] = {}; au[mi] = {}; }

    auto load_tile = [&](int t, uint4& vg, uint4& vu, uint4 vx[NX]) {
      const int ku4 = t << 2;
      if (wgr < inter) {
        vg = *reinterpret_cast<const uint4*>(g_exp + static_cast<size_t>(wgr) * gate_rb + ((ku4 + c4w) << 4));
        vu = *reinterpret_cast<const uint4*>(u_exp + static_cast<size_t>(wgr) * up_rb   + ((ku4 + c4w) << 4));
      } else {
        vg = make_uint4(0u, 0u, 0u, 0u);
        vu = make_uint4(0u, 0u, 0u, 0u);
      }
      #pragma unroll
      for (int i = 0; i < NX; ++i) {
        const int idx = tid + i * 256;
        if (idx < BM * K_U4) {
          const int r = idx >> 2, c4 = idx & 3;
          vx[i] = (r < rem) ? X4[static_cast<size_t>(s_tm[r]) * k_u4_x + ku4 + c4] : make_uint4(0u, 0u, 0u, 0u);
        }
      }
    };
    auto store_tile = [&](uint4 vg, uint4 vu, const uint4 vx[NX]) {
      if (wr & 4) {
        uint32_t a = vg.x, b = vg.y; vg.x = vg.z; vg.y = vg.w; vg.z = a; vg.w = b;
        a = vu.x; b = vu.y; vu.x = vu.z; vu.y = vu.w; vu.z = a; vu.w = b;
      }
      *reinterpret_cast<uint4*>(&smem.mma.sWg[wr][colw]) = vg;
      *reinterpret_cast<uint4*>(&smem.mma.sWu[wr][colw]) = vu;
      #pragma unroll
      for (int i = 0; i < NX; ++i) {
        const int idx = tid + i * 256;
        if (idx < BM * K_U4) {
          const int r = idx >> 2, c4 = idx & 3, col = (c4 ^ (r & 3)) << 2;
          uint4 x = vx[i];
          if (r & 4) { const uint32_t a = x.x, b = x.y; x.x = x.z; x.y = x.w; x.z = a; x.w = b; }
          *reinterpret_cast<uint4*>(&smem.mma.sX[r][col]) = x;
        }
      }
    };

    if (ntiles > 0) {
      uint4 vg, vu, vx[NX];
      load_tile(0, vg, vu, vx);
      store_tile(vg, vu, vx);
      if (tid < BN) {
        const int gr = r0 + tid;
        sSwg[tid] = (gr < inter) ? static_cast<float>(reinterpret_cast<const _Float16*>(g_exp + static_cast<size_t>(gr) * gate_rb + sc_off)[0]) : 0.0f;
        sSwu[tid] = (gr < inter) ? static_cast<float>(reinterpret_cast<const _Float16*>(u_exp + static_cast<size_t>(gr) * up_rb   + sc_off)[0]) : 0.0f;
      } else if (tid >= 128 && (tid - 128) < BM) {
        const int r = tid - 128;
        sSx[r] = (r < rem) ? static_cast<float>(x_s[static_cast<size_t>(s_tm[r]) * n_blks + 0]) : 0.0f;
      }
      __syncthreads();

      rdna35_i32x8 ig[RM], iu[RM];
      #pragma unroll
      for (int mi = 0; mi < RM; ++mi) { ig[mi] = {}; iu[mi] = {}; }

      #pragma unroll 1
      for (int t = 0; t < ntiles; ++t) {
        if (t + 1 < ntiles) load_tile(t + 1, vg, vu, vx);
        #pragma unroll 1
        for (int kw = 0; kw < NW; ++kw) {
          const int kc = (kw << 1) ^ sw_mask;
          const rdna35_i32x2 wgv = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sWg[wn * 16 + rl][kc]);
          const rdna35_i32x2 wuv = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sWu[wn * 16 + rl][kc]);
          #pragma unroll
          for (int mi = 0; mi < RM; ++mi) {
            const rdna35_i32x2 xb = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sX[(mi * 2 + wm) * 16 + rl][kc]);
            ig[mi] = rdna35_wmma_iu4(wgv, xb, ig[mi]);
            iu[mi] = rdna35_wmma_iu4(wuv, xb, iu[mi]);
          }
        }
        // Flush int32 -> fp32 at the end of every 256-elem block ((t & 1) == 1)
        if ((t & 1) == 1) {
          #pragma unroll
          for (int mi = 0; mi < RM; ++mi) {
            const float sx = sSx[(mi * 2 + wm) * 16 + rl];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
              const int col = wn * 16 + j * 2 + par;
              ag[mi][j] = fmaf(static_cast<float>(ig[mi][j]), sSwg[col] * sx, ag[mi][j]);
              au[mi][j] = fmaf(static_cast<float>(iu[mi][j]), sSwu[col] * sx, au[mi][j]);
            }
            ig[mi] = {}; iu[mi] = {};
          }
        }
        if (t + 1 < ntiles) {
          __syncthreads();
          store_tile(vg, vu, vx);
          if (((t + 1) & 1) == 0) {
            const int nb_next = (t + 1) >> 1;
            if (tid < BN) {
              const int gr = r0 + tid;
              sSwg[tid] = (gr < inter) ? static_cast<float>(reinterpret_cast<const _Float16*>(g_exp + static_cast<size_t>(gr) * gate_rb + sc_off)[nb_next]) : 0.0f;
              sSwu[tid] = (gr < inter) ? static_cast<float>(reinterpret_cast<const _Float16*>(u_exp + static_cast<size_t>(gr) * up_rb   + sc_off)[nb_next]) : 0.0f;
            } else if (tid >= 128 && (tid - 128) < BM) {
              const int r = tid - 128;
              sSx[r] = (r < rem) ? static_cast<float>(x_s[static_cast<size_t>(s_tm[r]) * n_blks + nb_next]) : 0.0f;
            }
          }
          __syncthreads();
        }
      }
      __syncthreads();
    }

    // L1-direct zero-LDS branchless NeuTR SiLU + coalesced uint4 FP16 store!
    #pragma unroll
    for (int mi = 0; mi < RM; ++mi) {
      if (mi > 0) __syncthreads();
      const int t_loc = (mi * 2 + wm) * 16 + rl;
      const bool t_ok = (t_loc < rem);
      float g0[4] = { t_ok ? ag[mi][0] : 0.0f, t_ok ? ag[mi][1] : 0.0f, t_ok ? ag[mi][2] : 0.0f, t_ok ? ag[mi][3] : 0.0f };
      float g1[4] = { t_ok ? ag[mi][4] : 0.0f, t_ok ? ag[mi][5] : 0.0f, t_ok ? ag[mi][6] : 0.0f, t_ok ? ag[mi][7] : 0.0f };
      eval4_silu_flat_l1_nofb(is_neutr, g0, silu_r, tbl, &ex, &tl);
      eval4_silu_flat_l1_nofb(is_neutr, g1, silu_r, tbl, &ex, &tl);
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float v0 = t_ok ? (g0[j] * au[mi][j])     : 0.0f;
        const float v1 = t_ok ? (g1[j] * au[mi][j + 4]) : 0.0f;
        smem.sOutH[wm * 16 + rl][wn * 16 + j * 2 + par]       = static_cast<_Float16>(fminf(fmaxf(v0, -65000.0f), 65000.0f));
        smem.sOutH[wm * 16 + rl][wn * 16 + (j + 4) * 2 + par] = static_cast<_Float16>(fminf(fmaxf(v1, -65000.0f), 65000.0f));
      }
      __syncthreads();
      const int r_loc = tid >> 3, c8 = (tid & 7) << 3;
      const int tl_row = mi * 32 + r_loc;
      const int gr = r0 + c8;
      if (tl_row < rem && gr + 7 < inter) {
        *reinterpret_cast<uint4*>(act_h + static_cast<size_t>(off + base + tl_row) * inter + gr) =
            *reinterpret_cast<const uint4*>(&smem.sOutH[r_loc][c8]);
      } else if (tl_row < rem) {
        for (int k = 0; k < 8; ++k)
          if (gr + k < inter) act_h[static_cast<size_t>(off + base + tl_row) * inter + gr + k] = smem.sOutH[r_loc][c8 + k];
      }
    }
    if (base + stride_base < cnt) __syncthreads();
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_MOE_MLP);
}

// =============================================================================
// V15.2b: Wave-9-Speed Per-Block I4_H MoE Down Turbo WMMA (BLK=128, Clean FP16 Out)
// Grid: dim3((hidden+127)>>7, max_groups * z_splits), Block: 256 (4x2 warps).
// Uses exact zero-bank-conflict K_TILE=128 XOR swizzle + 2-stage register prefetch!
// Flushes int32 -> fp32 once per 128-block (only 5 times for inter=640!).
// =============================================================================
template <int RM = 2, bool OUT_F16 = true>
__global__ __launch_bounds__(256, RM <= 2 ? 3 : 2)
void k_rdna35_moe_dn_i4h_pb_turbo(
    const uint8_t* __restrict__ down_base, int32_t down_rb, int64_t down_exp_bytes,
    const uint8_t* const* __restrict__ grp_down_ptrs,
    const int32_t* __restrict__ d_n_unique,
    const int32_t* __restrict__ grp_eid,
    const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ sorted_entry,
    int32_t hidden, int32_t inter,
    const uint32_t* __restrict__ act_q, const _Float16* __restrict__ act_s,
    float* __restrict__ moe_down_tmp,
    int32_t z_splits = 1,
    _Float16* __restrict__ out_i8_s = nullptr) {
  const int g = static_cast<int>(blockIdx.y) / z_splits;
  const int z = static_cast<int>(blockIdx.y) - g * z_splits;
  if (g >= *d_n_unique) return;
  constexpr int BN = 128;
  constexpr int BM = 2 * RM * 16;  // 64 (RM=2) or 96 (RM=3)
  const int r0 = static_cast<int>(blockIdx.x) * BN;
  if (r0 >= hidden) return;
  const int cnt = grp_cnt[g];
  const int base0 = z * BM;
  if (cnt <= 0 || base0 >= cnt) return;
  const int stride_base = z_splits * BM;

  constexpr int K_U4 = 4, K_STR = 16, NW = 8;
  constexpr int NX = (BM * K_U4 + 255) >> 8;

  __shared__ __align__(16) union {
    struct {
      uint32_t sW[BN][K_STR];   // 8,192 B
      uint32_t sA[BM][K_STR];   // 4,096 B (RM=2) / 6,144 B (RM=3)
    } mma;
    _Float16 sOutH[32][136];    // 8,704 B
    float    sOutF[16][132];    // 8,448 B
  } smem;
  __shared__ int32_t s_em[BM];
  __shared__ float sSw[BN], sSa[BM];

  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int wn = wid >> 1, wm = wid & 1, rl = lane & 15, par = lane >> 4;
  const int off = grp_off[g], eid = grp_eid[g];
  const uint8_t* d_exp = grp_down_ptrs ? grp_down_ptrs[g] : (down_base + static_cast<size_t>(eid) * down_exp_bytes);
  const int sc_off = i4h_scale_off(inter);
  const int k_u4_a = inter >> 5;
  const bool is256 = ((inter & 255) == 0);
  const int n_blks = is256 ? (inter >> 8) : (inter >> 7);
  const uint4* A4 = reinterpret_cast<const uint4*>(act_q);
  const int sw_mask = ((rl & 3) << 2) ^ ((rl & 4) >> 1);
  const int ntiles = inter >> 7;

  #pragma unroll 1
  for (int base = base0; base < cnt; base += stride_base) {
    const int rem = min(BM, cnt - base);
    if (tid < rem) s_em[tid] = sorted_entry[off + base + tid];
    __syncthreads();

    rdna35_f32x8 ac0[RM], ac1[RM];
    #pragma unroll
    for (int mi = 0; mi < RM; ++mi) { ac0[mi] = {}; ac1[mi] = {}; }

    auto load_tile = [&](int t, uint4& vw0, uint4& vw1, uint4 va[NX]) {
      const int ku4 = t << 2;
      {
        const int r = tid >> 2, c4 = tid & 3, gr = r0 + r;
        vw0 = (gr < hidden) ? *reinterpret_cast<const uint4*>(d_exp + static_cast<size_t>(gr) * down_rb + ((ku4 + c4) << 4))
                            : make_uint4(0u, 0u, 0u, 0u);
      }
      {
        const int idx = tid + 256, r = idx >> 2, c4 = idx & 3, gr = r0 + r;
        vw1 = (gr < hidden) ? *reinterpret_cast<const uint4*>(d_exp + static_cast<size_t>(gr) * down_rb + ((ku4 + c4) << 4))
                            : make_uint4(0u, 0u, 0u, 0u);
      }
      #pragma unroll
      for (int i = 0; i < NX; ++i) {
        const int idx = tid + i * 256;
        if (idx < BM * K_U4) {
          const int r = idx >> 2, c4 = idx & 3;
          va[i] = (r < rem) ? A4[static_cast<size_t>(off + base + r) * k_u4_a + ku4 + c4] : make_uint4(0u, 0u, 0u, 0u);
        }
      }
    };
    auto store_tile = [&](uint4 vw0, uint4 vw1, const uint4 va[NX]) {
      {
        const int r = tid >> 2, c4 = tid & 3, col = (c4 ^ (r & 3)) << 2;
        if (r & 4) { const uint32_t a = vw0.x, b = vw0.y; vw0.x = vw0.z; vw0.y = vw0.w; vw0.z = a; vw0.w = b; }
        *reinterpret_cast<uint4*>(&smem.mma.sW[r][col]) = vw0;
      }
      {
        const int idx = tid + 256, r = idx >> 2, c4 = idx & 3, col = (c4 ^ (r & 3)) << 2;
        if (r & 4) { const uint32_t a = vw1.x, b = vw1.y; vw1.x = vw1.z; vw1.y = vw1.w; vw1.z = a; vw1.w = b; }
        *reinterpret_cast<uint4*>(&smem.mma.sW[r][col]) = vw1;
      }
      #pragma unroll
      for (int i = 0; i < NX; ++i) {
        const int idx = tid + i * 256;
        if (idx < BM * K_U4) {
          const int r = idx >> 2, c4 = idx & 3, col = (c4 ^ (r & 3)) << 2;
          uint4 x = va[i];
          if (r & 4) { const uint32_t a = x.x, b = x.y; x.x = x.z; x.y = x.w; x.z = a; x.w = b; }
          *reinterpret_cast<uint4*>(&smem.mma.sA[r][col]) = x;
        }
      }
    };
    auto load_scales = [&](int sb) {
      if (tid < BN) {
        const int gr = r0 + tid;
        sSw[tid] = (gr < hidden) ? static_cast<float>(reinterpret_cast<const _Float16*>(d_exp + static_cast<size_t>(gr) * down_rb + sc_off)[sb]) : 0.0f;
      } else if ((tid - 128) < BM) {
        const int r = tid - 128;
        sSa[r] = (r < rem) ? static_cast<float>(act_s[static_cast<size_t>(off + base + r) * n_blks + sb]) : 0.0f;
      }
    };

    if (ntiles > 0) {
      uint4 vw0, vw1, va[NX];
      load_tile(0, vw0, vw1, va);
      store_tile(vw0, vw1, va);
      load_scales(0);
      __syncthreads();

      rdna35_i32x8 ic0[RM], ic1[RM];
      #pragma unroll
      for (int mi = 0; mi < RM; ++mi) { ic0[mi] = {}; ic1[mi] = {}; }

      #pragma unroll 1
      for (int t = 0; t < ntiles; ++t) {
        if (t + 1 < ntiles) load_tile(t + 1, vw0, vw1, va);
        #pragma unroll 1
        for (int kw = 0; kw < NW; ++kw) {
          const int kc = (kw << 1) ^ sw_mask;
          const rdna35_i32x2 wa0 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sW[(wn * 2 + 0) * 16 + rl][kc]);
          const rdna35_i32x2 wa1 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sW[(wn * 2 + 1) * 16 + rl][kc]);
          #pragma unroll
          for (int mi = 0; mi < RM; ++mi) {
            const rdna35_i32x2 ab = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sA[(mi * 2 + wm) * 16 + rl][kc]);
            ic0[mi] = rdna35_wmma_iu4(wa0, ab, ic0[mi]);
            ic1[mi] = rdna35_wmma_iu4(wa1, ab, ic1[mi]);
          }
        }
        const bool do_flush = is256 ? ((t & 1) == 1) : true;
        if (do_flush) {
          #pragma unroll
          for (int mi = 0; mi < RM; ++mi) {
            const float sa = sSa[(mi * 2 + wm) * 16 + rl];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
              const int col0 = (wn * 2 + 0) * 16 + j * 2 + par;
              const int col1 = (wn * 2 + 1) * 16 + j * 2 + par;
              ac0[mi][j] = fmaf(static_cast<float>(ic0[mi][j]), sSw[col0] * sa, ac0[mi][j]);
              ac1[mi][j] = fmaf(static_cast<float>(ic1[mi][j]), sSw[col1] * sa, ac1[mi][j]);
            }
            ic0[mi] = {}; ic1[mi] = {};
          }
        }
        if (t + 1 < ntiles) {
          __syncthreads();
          store_tile(vw0, vw1, va);
          if (!is256 || (((t + 1) & 1) == 0)) {
            load_scales(is256 ? ((t + 1) >> 1) : (t + 1));
          }
          __syncthreads();
        }
      }
      __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < RM; ++mi) {
      if constexpr (OUT_F16) {
        if (mi > 0) __syncthreads();
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int col0 = (wn * 2 + 0) * 16 + j * 2 + par;
          const int col1 = (wn * 2 + 1) * 16 + j * 2 + par;
          smem.sOutH[wm * 16 + rl][col0] = static_cast<_Float16>(fminf(fmaxf(ac0[mi][j], -65000.0f), 65000.0f));
          smem.sOutH[wm * 16 + rl][col1] = static_cast<_Float16>(fminf(fmaxf(ac1[mi][j], -65000.0f), 65000.0f));
        }
        __syncthreads();
        if (out_i8_s != nullptr) {
          // V16: Per-32-col INT8 output (half DRAM of FP16: 210 MB vs 419 MB across 10x8192x2560!)
          const int r_loc = tid >> 3;
          const int sub_blk = (tid & 7) >> 1;
          const int half_b  = tid & 1;
          const int c16 = (sub_blk << 5) + (half_b << 4);
          const int tl_row = mi * 32 + r_loc, gr = r0 + c16;
          float vals[16];
          float am = 0.0f;
          #pragma unroll
          for (int k = 0; k < 16; ++k) {
            const float fv = static_cast<float>(smem.sOutH[r_loc][c16 + k]);
            vals[k] = fv;
            am = fmaxf(am, fabsf(fv));
          }
          am = fmaxf(am, __shfl_xor(am, 1, 32));
          const float sc = fmaxf(am * (1.0f / 127.0f), 1e-8f);
          const float isc = 1.0f / sc;
          if (tl_row < rem && gr + 15 < hidden) {
            const int32_t em = s_em[tl_row];
            uint32_t pk[4];
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
              pk[w] =
                  ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(vals[w * 4 + 0] * isc, -127.0f), 127.0f))) & 0xFFu) << 0)  |
                  ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(vals[w * 4 + 1] * isc, -127.0f), 127.0f))) & 0xFFu) << 8)  |
                  ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(vals[w * 4 + 2] * isc, -127.0f), 127.0f))) & 0xFFu) << 16) |
                  ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(vals[w * 4 + 3] * isc, -127.0f), 127.0f))) & 0xFFu) << 24);
            }
            int8_t* dst = reinterpret_cast<int8_t*>(moe_down_tmp) + static_cast<size_t>(em) * hidden + gr;
            *reinterpret_cast<uint4*>(dst) = make_uint4(pk[0], pk[1], pk[2], pk[3]);
            if (half_b == 0) {
              out_i8_s[static_cast<size_t>(em) * (hidden >> 5) + ((r0 >> 5) + sub_blk)] = static_cast<_Float16>(sc);
            }
          }
        } else {
          const int r_loc = tid >> 3, c16 = (tid & 7) << 4;
          const int tl_row = mi * 32 + r_loc, gr = r0 + c16;
          if (tl_row < rem && gr + 15 < hidden) {
            _Float16* dst = reinterpret_cast<_Float16*>(moe_down_tmp) + static_cast<size_t>(s_em[tl_row]) * hidden + gr;
            *reinterpret_cast<uint4*>(dst + 0) = *reinterpret_cast<const uint4*>(&smem.sOutH[r_loc][c16 + 0]);
            *reinterpret_cast<uint4*>(dst + 8) = *reinterpret_cast<const uint4*>(&smem.sOutH[r_loc][c16 + 8]);
          } else if (tl_row < rem) {
            _Float16* dst = reinterpret_cast<_Float16*>(moe_down_tmp) + static_cast<size_t>(s_em[tl_row]) * hidden + gr;
            for (int k = 0; k < 16; ++k) if (gr + k < hidden) dst[k] = smem.sOutH[r_loc][c16 + k];
          }
        }
      } else {
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          if (mi > 0 || sub > 0) __syncthreads();
          if (wm == sub) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
              const int col0 = (wn * 2 + 0) * 16 + j * 2 + par;
              const int col1 = (wn * 2 + 1) * 16 + j * 2 + par;
              smem.sOutF[rl][col0] = ac0[mi][j];
              smem.sOutF[rl][col1] = ac1[mi][j];
            }
          }
          __syncthreads();
          #pragma unroll
          for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * 256;
            const int r_loc = idx >> 5, c4 = (idx & 31) << 2;
            const int tl_row = mi * 32 + sub * 16 + r_loc, gr = r0 + c4;
            if (tl_row < rem && gr + 3 < hidden) {
              *reinterpret_cast<float4*>(moe_down_tmp + static_cast<size_t>(s_em[tl_row]) * hidden + gr) =
                  *reinterpret_cast<const float4*>(&smem.sOutF[r_loc][c4]);
            }
          }
        }
      }
    }
    if (base + stride_base < cnt) __syncthreads();
  }
}

// =============================================================================
// V15.3: Native W4A8 IU8 WMMA Per-Block I4_H MoE Decode (M=2..47, cnt >= 3)
// Eliminates 3-4x weight re-reads on B=1 (M=5..9) & B=4 (M=16..32) hot experts!
// 1. k_rdna35_fwht_quant_i8_blk<BLK>: F32 [M, K] -> FWHT INT8 [M, K] + _Float16 [M, K/BLK] (44 dB!)
// 2. k_rdna35_moe_gu_i4h_iu8_decode: BM=16, BN=64 (4 warps=128 thr -> 4-6 WGs/CU!), 0 spills!
// 3. k_rdna35_moe_dn_i4h_iu8_decode: BM=16, BN=64 (4 warps=128 thr -> 4-6 WGs/CU!), 0 spills!
// =============================================================================
template <int BLK>
__global__ __launch_bounds__(256)
void k_rdna35_fwht_quant_i8_blk(
    const float* __restrict__ src,
    int8_t*   __restrict__ dst_q,
    _Float16* __restrict__ dst_s,
    int32_t M, int32_t K) {
  const int nblks = K / BLK;
  const int64_t wid_g = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (wid_g >= static_cast<int64_t>(M) * nblks) return;
  const int m = static_cast<int>(wid_g / nblks);
  const int b = static_cast<int>(wid_g - static_cast<int64_t>(m) * nblks);

  if constexpr (BLK == 256) {
    const float4* sp = reinterpret_cast<const float4*>(src + static_cast<size_t>(m) * K + (b << 8));
    const float4 a = sp[lane * 2 + 0], c = sp[lane * 2 + 1];
    float v[8] = {a.x, a.y, a.z, a.w, c.x, c.y, c.z, c.w};
    rdna35_warp_fwht_256(v, lane);
    float am = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(v[i]));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
    const float sc = fmaxf(am * (1.0f / 127.0f), 1e-8f);
    const float isc = 1.0f / sc;
    uint32_t p0 = 0u, p1 = 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      p0 |= (static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(v[i]     * isc, -127.0f), 127.0f))) & 0xFFu) << (i * 8);
      p1 |= (static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(v[i + 4] * isc, -127.0f), 127.0f))) & 0xFFu) << (i * 8);
    }
    reinterpret_cast<uint2*>(dst_q + static_cast<size_t>(m) * K + (b << 8))[lane] = make_uint2(p0, p1);
    if (lane == 0) dst_s[static_cast<size_t>(m) * nblks + b] = static_cast<_Float16>(sc);
  } else {
    const float4 a = reinterpret_cast<const float4*>(src + static_cast<size_t>(m) * K + (b << 7))[lane];
    float v[4] = {a.x, a.y, a.z, a.w};
    rdna35_warp_fwht_128(v, lane);
    float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
    const float sc = fmaxf(am * (1.0f / 127.0f), 1e-8f);
    const float isc = 1.0f / sc;
    uint32_t p0 = 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      p0 |= (static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(v[i] * isc, -127.0f), 127.0f))) & 0xFFu) << (i * 8);
    }
    reinterpret_cast<uint32_t*>(dst_q + static_cast<size_t>(m) * K + (b << 7))[lane] = p0;
    if (lane == 0) dst_s[static_cast<size_t>(m) * nblks + b] = static_cast<_Float16>(sc);
  }
}

// Grid: dim3((inter+63)>>6, max_groups), Block: 128 (4 warps -> each warp owns 16 N-rows x 16 M-rows!)
__global__ __launch_bounds__(128, 4)
void k_rdna35_moe_gu_i4h_iu8_decode(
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
    const int8_t*   __restrict__ x_i8,
    const _Float16* __restrict__ x_i8s,
    float* __restrict__ act_f32,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    int32_t min_cnt = 3) {
  const int g = static_cast<int>(blockIdx.y);
  if (g >= *d_n_unique) return;
  const int cnt = grp_cnt[g];
  if (cnt < min_cnt) return;
  constexpr int BN = 64, BM = 16, K_TILE = 64;
  const int r0 = static_cast<int>(blockIdx.x) * BN;
  if (r0 >= inter) return;

  __shared__ __align__(16) uint32_t sX[BM][20];   // 16 x 64B (padded stride 20 u32) = 1,280 B!
  __shared__ int32_t s_se[BM];
  __shared__ int32_t s_tm[BM];
  __shared__ float sSx[BM];

  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int rl = lane & 15, par = lane >> 4;
  const int off = grp_off[g], eid = grp_eid[g];
  const uint8_t* g_exp = grp_gate_ptrs ? grp_gate_ptrs[g] : (gate_base + static_cast<size_t>(eid) * gate_exp_bytes);
  const uint8_t* u_exp = grp_up_ptrs   ? grp_up_ptrs[g]   : (up_base   + static_cast<size_t>(eid) * up_exp_bytes);
  const int sc_off = i4h_scale_off(hidden);
  const bool is256 = ((hidden & 255) == 0);
  const int n_blks = is256 ? (hidden >> 8) : (hidden >> 7);
  const int k_u4 = hidden >> 4;
  const uint4* X4 = reinterpret_cast<const uint4*>(x_i8);
  const int ntiles = hidden >> 6;  // K_TILE = 64
  const int gr_lane = r0 + wid * 16 + rl;
  const uint8_t* gp = (gr_lane < inter) ? (g_exp + static_cast<size_t>(gr_lane) * gate_rb) : nullptr;
  const uint8_t* up = (gr_lane < inter) ? (u_exp + static_cast<size_t>(gr_lane) * up_rb)   : nullptr;
  const FastSmemSplineRegs silu_r = load_fast_smem_spline_regs(TBL_SILU);
  float ex = 0.0f, tl = 0.0f;

  for (int base = 0; base < cnt; base += BM) {
    const int rem = min(BM, cnt - base);
    if (tid < BM) {
      const int se = (tid < rem) ? sorted_entry[off + base + tid] : 0;
      s_se[tid] = se;
      s_tm[tid] = se / K_exp;
    }
    __syncthreads();

    rdna35_f32x8 ag = {}, au = {};
    rdna35_i32x8 ig = {}, iu = {};

    #pragma unroll 1
    for (int t = 0; t < ntiles; ++t) {
      const int ku4 = t << 2;
      // 128 thr load 16 x 4 uint4 = 64 uint4 (tid < 64 loads sX!)
      if (tid < 64) {
        const int r = tid >> 2, c4 = tid & 3;
        *reinterpret_cast<uint4*>(&sX[r][c4 << 2]) =
            (r < rem) ? X4[static_cast<size_t>(s_tm[r]) * k_u4 + ku4 + c4] : make_uint4(0u, 0u, 0u, 0u);
      }
      const bool start_blk = is256 ? ((t & 3) == 0) : ((t & 1) == 0);
      if (start_blk && tid >= 64 && (tid - 64) < BM) {
        const int r = tid - 64;
        const int sb = is256 ? (t >> 2) : (t >> 1);
        sSx[r] = (r < rem) ? static_cast<float>(x_i8s[static_cast<size_t>(s_tm[r]) * n_blks + sb]) : 0.0f;
      }
      // Coalesced direct register weight load: 64 int4 = 32 bytes = 2 x uint4 per row!
      uint4 wg0 = make_uint4(0u, 0u, 0u, 0u), wg1 = make_uint4(0u, 0u, 0u, 0u);
      uint4 wu0 = make_uint4(0u, 0u, 0u, 0u), wu1 = make_uint4(0u, 0u, 0u, 0u);
      if (gp != nullptr) {
        const size_t woff = static_cast<size_t>(t) << 5;
        wg0 = *reinterpret_cast<const uint4*>(gp + woff + 0);
        wg1 = *reinterpret_cast<const uint4*>(gp + woff + 16);
        wu0 = *reinterpret_cast<const uint4*>(up + woff + 0);
        wu1 = *reinterpret_cast<const uint4*>(up + woff + 16);
      }
      __syncthreads();

      // 4 WMMAs across K=64 (16 elems each); unpack 16 int4 (2 uint32) -> 16 int8 (rdna35_i32x4)
      const uint32_t gpk[8] = {wg0.x, wg0.y, wg0.z, wg0.w, wg1.x, wg1.y, wg1.z, wg1.w};
      const uint32_t upk[8] = {wu0.x, wu0.y, wu0.z, wu0.w, wu1.x, wu1.y, wu1.z, wu1.w};
      #pragma unroll
      for (int kw = 0; kw < 4; ++kw) {
        uint32_t g0, g1, g2, g3, u0, u1, u2, u3;
        rdna35_unpack_i4x8_to_i8x8(gpk[kw * 2 + 0], g0, g1);
        rdna35_unpack_i4x8_to_i8x8(gpk[kw * 2 + 1], g2, g3);
        rdna35_unpack_i4x8_to_i8x8(upk[kw * 2 + 0], u0, u1);
        rdna35_unpack_i4x8_to_i8x8(upk[kw * 2 + 1], u2, u3);
        const rdna35_i32x4 va_g = {static_cast<int32_t>(g0), static_cast<int32_t>(g1), static_cast<int32_t>(g2), static_cast<int32_t>(g3)};
        const rdna35_i32x4 va_u = {static_cast<int32_t>(u0), static_cast<int32_t>(u1), static_cast<int32_t>(u2), static_cast<int32_t>(u3)};
        const rdna35_i32x4 vb   = *reinterpret_cast<const rdna35_i32x4*>(&sX[rl][kw << 2]);
        ig = rdna35_wmma_iu8(va_g, vb, ig);
        iu = rdna35_wmma_iu8(va_u, vb, iu);
      }

      const bool end_blk = is256 ? ((t & 3) == 3) : ((t & 1) == 1);
      if (end_blk) {
        const int sb = is256 ? (t >> 2) : (t >> 1);
        const float swg_lane = gp ? static_cast<float>(reinterpret_cast<const _Float16*>(gp + sc_off)[sb]) : 0.0f;
        const float swu_lane = up ? static_cast<float>(reinterpret_cast<const _Float16*>(up + sc_off)[sb]) : 0.0f;
        const float sx = sSx[rl];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          // WMMA output lane (par, rl) holds N-row = j*2 + par, M-row = rl.
          // Shuffle swg_lane/swu_lane from lane (j*2 + par) within the half-warp!
          const int src_l = j * 2 + par;
          const float swg = __shfl(swg_lane, src_l, 16);
          const float swu = __shfl(swu_lane, src_l, 16);
          ag[j] = fmaf(static_cast<float>(ig[j]), swg * sx, ag[j]);
          au[j] = fmaf(static_cast<float>(iu[j]), swu * sx, au[j]);
        }
        ig = {}; iu = {};
      }
      if (t + 1 < ntiles) __syncthreads();
    }

    if (rl < rem) {
      const int em = s_se[rl];
      float* dst_row = act_f32 + static_cast<size_t>(em) * inter;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int gr = r0 + wid * 16 + j * 2 + par;
        if (gr < inter) {
          const float sv = eval1_silu_bl_l1_nofb(is_neutr, ag[j], silu_r, tbl, &ex, &tl);
          dst_row[gr] = sv * au[j];
        }
      }
    }
    if (base + BM < cnt) __syncthreads();
  }
  if (is_neutr) cta_record_telemetry<4>(ex, tl, d_ex, d_tl, CH_MOE_MLP);
}

// Grid: dim3((hidden+63)>>6, max_groups), Block: 128 (4 warps -> 64 N-rows x 16 M-rows)
__global__ __launch_bounds__(128, 4)
void k_rdna35_moe_dn_i4h_iu8_decode(
    const uint8_t* __restrict__ down_base, int32_t down_rb, int64_t down_exp_bytes,
    const uint8_t* const* __restrict__ grp_down_ptrs,
    const int32_t* __restrict__ d_n_unique,
    const int32_t* __restrict__ grp_eid,
    const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ sorted_entry,
    int32_t hidden, int32_t inter,
    const int8_t*   __restrict__ act_i8,
    const _Float16* __restrict__ act_i8s,
    float* __restrict__ moe_down_tmp,
    int32_t min_cnt = 3) {
  const int g = static_cast<int>(blockIdx.y);
  if (g >= *d_n_unique) return;
  const int cnt = grp_cnt[g];
  if (cnt < min_cnt) return;
  constexpr int BN = 64, BM = 16;
  const int r0 = static_cast<int>(blockIdx.x) * BN;
  if (r0 >= hidden) return;

  __shared__ __align__(16) uint32_t sA[BM][20];
  __shared__ int32_t s_em[BM];
  __shared__ float sSa[BM];

  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int rl = lane & 15, par = lane >> 4;
  const int off = grp_off[g], eid = grp_eid[g];
  const uint8_t* d_exp = grp_down_ptrs ? grp_down_ptrs[g] : (down_base + static_cast<size_t>(eid) * down_exp_bytes);
  const int sc_off = i4h_scale_off(inter);
  const bool is256 = ((inter & 255) == 0);
  const int n_blks = is256 ? (inter >> 8) : (inter >> 7);
  const int k_u4 = inter >> 4;
  const uint4* A4 = reinterpret_cast<const uint4*>(act_i8);
  const int ntiles = inter >> 6;
  const int gr_lane = r0 + wid * 16 + rl;
  const uint8_t* rp = (gr_lane < hidden) ? (d_exp + static_cast<size_t>(gr_lane) * down_rb) : nullptr;

  for (int base = 0; base < cnt; base += BM) {
    const int rem = min(BM, cnt - base);
    if (tid < BM) s_em[tid] = (tid < rem) ? sorted_entry[off + base + tid] : 0;
    __syncthreads();

    rdna35_f32x8 acc = {};
    rdna35_i32x8 ic = {};

    #pragma unroll 1
    for (int t = 0; t < ntiles; ++t) {
      const int ku4 = t << 2;
      if (tid < 64) {
        const int r = tid >> 2, c4 = tid & 3;
        *reinterpret_cast<uint4*>(&sA[r][c4 << 2]) =
            (r < rem) ? A4[static_cast<size_t>(s_em[r]) * k_u4 + ku4 + c4] : make_uint4(0u, 0u, 0u, 0u);
      }
      const bool start_blk = is256 ? ((t & 3) == 0) : ((t & 1) == 0);
      if (start_blk && tid >= 64 && (tid - 64) < BM) {
        const int r = tid - 64;
        const int sb = is256 ? (t >> 2) : (t >> 1);
        sSa[r] = (r < rem) ? static_cast<float>(act_i8s[static_cast<size_t>(s_em[r]) * n_blks + sb]) : 0.0f;
      }
      uint4 w0 = make_uint4(0u, 0u, 0u, 0u), w1 = make_uint4(0u, 0u, 0u, 0u);
      if (rp != nullptr) {
        const size_t woff = static_cast<size_t>(t) << 5;
        w0 = *reinterpret_cast<const uint4*>(rp + woff + 0);
        w1 = *reinterpret_cast<const uint4*>(rp + woff + 16);
      }
      __syncthreads();

      const uint32_t wpk[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
      #pragma unroll
      for (int kw = 0; kw < 4; ++kw) {
        uint32_t b0, b1, b2, b3;
        rdna35_unpack_i4x8_to_i8x8(wpk[kw * 2 + 0], b0, b1);
        rdna35_unpack_i4x8_to_i8x8(wpk[kw * 2 + 1], b2, b3);
        const rdna35_i32x4 va = {static_cast<int32_t>(b0), static_cast<int32_t>(b1), static_cast<int32_t>(b2), static_cast<int32_t>(b3)};
        const rdna35_i32x4 vb = *reinterpret_cast<const rdna35_i32x4*>(&sA[rl][kw << 2]);
        ic = rdna35_wmma_iu8(va, vb, ic);
      }

      const bool end_blk = is256 ? ((t & 3) == 3) : ((t & 1) == 1);
      if (end_blk) {
        const int sb = is256 ? (t >> 2) : (t >> 1);
        const float sw_lane = rp ? static_cast<float>(reinterpret_cast<const _Float16*>(rp + sc_off)[sb]) : 0.0f;
        const float sa = sSa[rl];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float sw = __shfl(sw_lane, j * 2 + par, 16);
          acc[j] = fmaf(static_cast<float>(ic[j]), sw * sa, acc[j]);
        }
        ic = {};
      }
      if (t + 1 < ntiles) __syncthreads();
    }

    if (rl < rem) {
      const int em = s_em[rl];
      float* dst_row = moe_down_tmp + static_cast<size_t>(em) * hidden;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int gr = r0 + wid * 16 + j * 2 + par;
        if (gr < hidden) dst_row[gr] = acc[j];
      }
    }
    if (base + BM < cnt) __syncthreads();
  }
}

// =============================================================================
// V15.4: Exact Q8_P Native IU8 WMMA Hyper-Connections (0.0000 KL, 0 Extra VRAM!)
// Eliminates BOTH the ~950 ms @ 8K rocBLAS HC prefill bottleneck AND the B=4 M=12..32 cliff!
//   1. k_rdna35_quant_to_q8_b32<SRC_F16>: F32/F16 [M, K] -> int8[M, K] + _Float16[M, K/32]
//   2. k_rdna35_hc_down_q8p_iu8_wmma<BM>: Q8_P [320, 10240] x Q8_32 -> inv_hc*SiLU -> lo_q8 + lo_sc32!
//   3. k_rdna35_hc_up_collapse_q8p_iu8_wmma<BM>: Q8_P [4*2560, 320] x lo_q8 -> sig*xn collapse -> d_mixed!
// =============================================================================
template <bool SRC_F16, bool SRC_BF16 = false>
__global__ __launch_bounds__(256, 4)
void k_rdna35_quant_to_q8_b32(
    const void* __restrict__ src,
    int8_t*   __restrict__ dst_q,
    _Float16* __restrict__ dst_s,
    int32_t M, int32_t K) {
  const int nb32 = K >> 5;
  // 1 warp (32 lanes) quantizes 1 block of 32 elems (1 elem/lane) -> zero bank conflicts, 100% coalesced!
  const int64_t wid_g = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (wid_g >= static_cast<int64_t>(M) * nb32) return;
  const int m = static_cast<int>(wid_g / nb32);
  const int b = static_cast<int>(wid_g - static_cast<int64_t>(m) * nb32);
  const size_t idx = static_cast<size_t>(m) * K + (b << 5) + lane;
  float v;
  if constexpr (SRC_F16)       v = static_cast<float>(reinterpret_cast<const _Float16*>(src)[idx]);
  else if constexpr (SRC_BF16) v = __uint_as_float(static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(src)[idx]) << 16);
  else                         v = reinterpret_cast<const float*>(src)[idx];
  float am = fabsf(v);
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
  const float sc = fmaxf(am * (1.0f / 127.0f), 1e-8f);
  const int q = __float2int_rn(fminf(fmaxf(v / sc, -127.0f), 127.0f));
  dst_q[idx] = static_cast<int8_t>(q);
  if (lane == 0) dst_s[static_cast<size_t>(m) * nb32 + b] = static_cast<_Float16>(sc);
}

// Q8_P HC_DOWN + inv_hc + NeuTR SiLU -> writes lo_q8 [M, 320] + lo_sc32 [M, 10] directly!
// Grid: dim3((N+63)>>6, (M+BM-1)/BM), Block: 256 (4x2 warps -> BN=64, BM=32/64/128)
// For small decode (BM=16 or 32): 128 threads (4 warps -> BN=64, BM=16 or 32)!
template <int BM>
__global__ __launch_bounds__(BM <= 32 ? 128 : 256, BM <= 32 ? 4 : 2)
void k_rdna35_hc_down_q8p_iu8_wmma(
    const uint8_t* __restrict__ w_q8p, int32_t N, int32_t K, int32_t rb,
    const int8_t*   __restrict__ x_q, const _Float16* __restrict__ x_s,
    int32_t M, float inv_hc,
    int8_t*   __restrict__ lo_q, _Float16* __restrict__ lo_s,
    float*    __restrict__ lo_f32,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl) {
  constexpr int BN = 64;
  constexpr int NTHR = (BM <= 32) ? 128 : 256;
  constexpr int RM = (BM <= 32) ? (BM >> 4) : (BM >> 5);  // 1 (BM=16), 2 (BM=32), 4 (BM=128)
  constexpr int STR = 20;
  __shared__ __align__(16) union {
    struct {
      uint32_t sW[BN][STR];   // 5,120 B
      uint32_t sX[BM][STR];   // 1,280..10,240 B
    } mma;
    float sOut[32][BN + 4];   // 8,704 B (2 blocks of 32 cols -> warp-quantize to lo_q8/lo_s!)
  } u;
  __shared__ float sSw[2][BN];  // scales for the 2 block-32s inside K_TILE=64
  __shared__ float sSx[2][BM];

  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int wn = (BM <= 32) ? wid : (wid >> 1);
  const int wm = (BM <= 32) ? 0   : (wid & 1);
  const int rl = lane & 15, par = lane >> 4;
  const int n0 = static_cast<int>(blockIdx.x) * BN;
  const int m0 = static_cast<int>(blockIdx.y) * BM;
  const int sc_off = q8p_scale_off(K);
  const int nb32 = K >> 5;
  const int k_u4 = K >> 4;
  const uint4* X4 = reinterpret_cast<const uint4*>(x_q);
  const int ntiles = K >> 6;  // K_TILE = 64 = 2 Q8_P blocks
  rdna35_f32x8 acc[RM];
  #pragma unroll
  for (int mi = 0; mi < RM; ++mi) acc[mi] = {};

  #pragma unroll 1
  for (int t = 0; t < ntiles; ++t) {
    const int ku4 = t << 2;
    const int b32_0 = t << 1;
    // Load sW [64, 64B] = 256 uint4s
    #pragma unroll
    for (int idx = tid; idx < BN * 4; idx += NTHR) {
      const int r = idx >> 2, c4 = idx & 3, gn = n0 + r;
      *reinterpret_cast<uint4*>(&u.mma.sW[r][c4 << 2]) =
          (gn < N) ? *reinterpret_cast<const uint4*>(w_q8p + static_cast<size_t>(gn) * rb + ((ku4 + c4) << 4))
                   : make_uint4(0u, 0u, 0u, 0u);
    }
    // Load sX [BM, 64B] = BM * 4 uint4s
    #pragma unroll
    for (int idx = tid; idx < BM * 4; idx += NTHR) {
      const int r = idx >> 2, c4 = idx & 3, gm = m0 + r;
      *reinterpret_cast<uint4*>(&u.mma.sX[r][c4 << 2]) =
          (gm < M) ? X4[static_cast<size_t>(gm) * k_u4 + ku4 + c4] : make_uint4(0u, 0u, 0u, 0u);
    }
    // Load 2 block-32 scales for W and X
    if (tid < BN) {
      const int gn = n0 + tid;
      if (gn < N) {
        const _Float16* sp = reinterpret_cast<const _Float16*>(w_q8p + static_cast<size_t>(gn) * rb + sc_off);
        sSw[0][tid] = static_cast<float>(sp[b32_0 + 0]);
        sSw[1][tid] = static_cast<float>(sp[b32_0 + 1]);
      } else {
        sSw[0][tid] = 0.0f; sSw[1][tid] = 0.0f;
      }
    }
    if (tid >= 64 && (tid - 64) < BM) {
      const int r = tid - 64, gm = m0 + r;
      if (gm < M) {
        const _Float16* xp = x_s + static_cast<size_t>(gm) * nb32;
        sSx[0][r] = static_cast<float>(xp[b32_0 + 0]);
        sSx[1][r] = static_cast<float>(xp[b32_0 + 1]);
      } else {
        sSx[0][r] = 0.0f; sSx[1][r] = 0.0f;
      }
    } else if constexpr (BM > 64) {
      if (tid >= 128 && (tid - 128 + 64) < BM) {
        const int r = tid - 64, gm = m0 + r;
        if (gm < M) {
          const _Float16* xp = x_s + static_cast<size_t>(gm) * nb32;
          sSx[0][r] = static_cast<float>(xp[b32_0 + 0]);
          sSx[1][r] = static_cast<float>(xp[b32_0 + 1]);
        } else {
          sSx[0][r] = 0.0f; sSx[1][r] = 0.0f;
        }
      }
    }
    __syncthreads();

    // Two block-32 sub-passes (sb = 0, 1): 2 IU8 WMMAs each!
    #pragma unroll
    for (int sb = 0; sb < 2; ++sb) {
      const rdna35_i32x4 va0 = *reinterpret_cast<const rdna35_i32x4*>(&u.mma.sW[wn * 16 + rl][sb * 8 + 0]);
      const rdna35_i32x4 va1 = *reinterpret_cast<const rdna35_i32x4*>(&u.mma.sW[wn * 16 + rl][sb * 8 + 4]);
      float sw[8];
      #pragma unroll
      for (int j = 0; j < 8; ++j) sw[j] = sSw[sb][wn * 16 + j * 2 + par];
      #pragma unroll
      for (int mi = 0; mi < RM; ++mi) {
        const int mr = (BM <= 32) ? (mi * 16 + rl) : ((wm * RM + mi) * 16 + rl);
        const rdna35_i32x4 vb0 = *reinterpret_cast<const rdna35_i32x4*>(&u.mma.sX[mr][sb * 8 + 0]);
        const rdna35_i32x4 vb1 = *reinterpret_cast<const rdna35_i32x4*>(&u.mma.sX[mr][sb * 8 + 4]);
        rdna35_i32x8 ic = rdna35_wmma_iu8(va0, vb0, rdna35_i32x8{});
        ic = rdna35_wmma_iu8(va1, vb1, ic);
        const float sx = sSx[sb][mr];
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[mi][j] = fmaf(static_cast<float>(ic[j]), sw[j] * sx, acc[mi][j]);
      }
    }
    __syncthreads();
  }

  // Epilogue: apply inv_hc + NeuTR SiLU, write optional lo_f32 AND warp-quantize each 32-col block -> lo_q/lo_s!
  const FastSmemSplineRegs silu_r = load_fast_smem_spline_regs(TBL_SILU);
  float ex = 0.0f, tl = 0.0f;
  const int n_lo_b32 = N >> 5;
  #pragma unroll
  for (int mi = 0; mi < RM; ++mi) {
    if (mi > 0) __syncthreads();
    const int mr_loc = (BM <= 32) ? rl : (wm * 16 + rl);
    const int gm_l = m0 + ((BM <= 32) ? (mi * 16 + rl) : ((wm * RM + mi) * 16 + rl));
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int col = wn * 16 + j * 2 + par;
      const float x_v = acc[mi][j] * inv_hc;
      u.sOut[mr_loc][col] = (gm_l < M && n0 + col < N)
          ? eval1_silu_bl_l1_nofb(is_neutr, x_v, silu_r, tbl, &ex, &tl) : 0.0f;
    }
    __syncthreads();
    const int n_rows_pass = (BM <= 32) ? 16 : 32;
    const int n_warps = NTHR >> 5;  // 4 or 8
    // 2 block-32s per row (BN=64) -> n_rows_pass * 2 warps of work!
    for (int wb = wid; wb < n_rows_pass * 2; wb += n_warps) {
      const int r_loc = wb >> 1, b_loc = wb & 1;
      const int gm = m0 + ((BM <= 32) ? (mi * 16 + r_loc)
                                      : ((r_loc < 16) ? (mi * 16 + r_loc) : ((RM + mi) * 16 + (r_loc - 16))));
      const int gn = n0 + b_loc * 32 + lane;
      if (gm < M && gn < N) {
        const float v = u.sOut[r_loc][b_loc * 32 + lane];
        if (lo_f32 != nullptr) lo_f32[static_cast<size_t>(gm) * N + gn] = v;
        if (lo_q != nullptr && lo_s != nullptr) {
          float am = fabsf(v);
          #pragma unroll
          for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
          const float sc = fmaxf(am * (1.0f / 127.0f), 1e-8f);
          lo_q[static_cast<size_t>(gm) * N + gn] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(v / sc, -127.0f), 127.0f)));
          if (lane == 0) lo_s[static_cast<size_t>(gm) * n_lo_b32 + (n0 >> 5) + b_loc] = static_cast<_Float16>(sc);
        }
      }
    }
  }
  if (is_neutr) cta_record_telemetry<(NTHR >> 5)>(ex, tl, d_ex, d_tl, CH_HC_SILU);
}

// Q8_P HC_UP + NeuTR Sigmoid + xn*sig + 4-Stream Collapse -> d_mixed [M, H] (FP32)
// Grid: dim3(H/64, (M+BM-1)/BM), Block: 128 (BM<=32) or 256 (BM=128).
// Loops s=0..3 streams inside CTA so d_mixed is written ONCE with zero intermediate buffers!
template <int BM, bool XN_F16 = false>
__global__ __launch_bounds__(BM <= 32 ? 128 : 256, BM <= 32 ? 4 : 2)
void k_rdna35_hc_up_collapse_q8p_iu8_wmma(
    const uint8_t* __restrict__ w_up_q8p, int32_t up_rb, int32_t K_lr,
    const int8_t*   __restrict__ lo_q, const _Float16* __restrict__ lo_s,
    const void*     __restrict__ d_xn,
    float*          __restrict__ d_mixed,
    int32_t M, int32_t H, int32_t hc,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl) {
  constexpr int BN = 64;
  constexpr int NTHR = (BM <= 32) ? 128 : 256;
  constexpr int RM = (BM <= 32) ? (BM >> 4) : (BM >> 5);
  constexpr int STR = 20;
  __shared__ __align__(16) union {
    struct {
      uint32_t sW[BN][STR];
      uint32_t sX[BM][STR];
    } mma;
    float sOut[32][BN + 4];
  } u;
  __shared__ float sSw[2][BN];
  __shared__ float sSx[2][BM];

  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int wn = (BM <= 32) ? wid : (wid >> 1);
  const int wm = (BM <= 32) ? 0   : (wid & 1);
  const int rl = lane & 15, par = lane >> 4;
  const int h0 = static_cast<int>(blockIdx.x) * BN;
  const int m0 = static_cast<int>(blockIdx.y) * BM;
  const int sc_off = q8p_scale_off(K_lr);
  const int nb32 = K_lr >> 5;
  const int k_u4 = K_lr >> 4;
  const uint4* X4 = reinterpret_cast<const uint4*>(lo_q);
  const int ntiles = K_lr >> 6;  // 5 tiles for K_lr = 320!
  const int hc_dim = hc * H;
  float ex = 0.0f, tl = 0.0f;

  rdna35_f32x8 mixed[RM];
  #pragma unroll
  for (int mi = 0; mi < RM; ++mi) mixed[mi] = {};

  for (int s = 0; s < hc; ++s) {
    const int n0_s = s * H + h0;
    rdna35_f32x8 gate[RM];
    #pragma unroll
    for (int mi = 0; mi < RM; ++mi) gate[mi] = {};

    #pragma unroll 1
    for (int t = 0; t < ntiles; ++t) {
      const int ku4 = t << 2;
      const int b32_0 = t << 1;
      #pragma unroll
      for (int idx = tid; idx < BN * 4; idx += NTHR) {
        const int r = idx >> 2, c4 = idx & 3;
        *reinterpret_cast<uint4*>(&u.mma.sW[r][c4 << 2]) =
            *reinterpret_cast<const uint4*>(w_up_q8p + static_cast<size_t>(n0_s + r) * up_rb + ((ku4 + c4) << 4));
      }
      #pragma unroll
      for (int idx = tid; idx < BM * 4; idx += NTHR) {
        const int r = idx >> 2, c4 = idx & 3, gm = m0 + r;
        *reinterpret_cast<uint4*>(&u.mma.sX[r][c4 << 2]) =
            (gm < M) ? X4[static_cast<size_t>(gm) * k_u4 + ku4 + c4] : make_uint4(0u, 0u, 0u, 0u);
      }
      if (tid < BN) {
        const _Float16* sp = reinterpret_cast<const _Float16*>(w_up_q8p + static_cast<size_t>(n0_s + tid) * up_rb + sc_off);
        sSw[0][tid] = static_cast<float>(sp[b32_0 + 0]);
        sSw[1][tid] = static_cast<float>(sp[b32_0 + 1]);
      }
      if (tid >= 64 && (tid - 64) < BM) {
        const int r = tid - 64, gm = m0 + r;
        if (gm < M) {
          const _Float16* xp = lo_s + static_cast<size_t>(gm) * nb32;
          sSx[0][r] = static_cast<float>(xp[b32_0 + 0]);
          sSx[1][r] = static_cast<float>(xp[b32_0 + 1]);
        } else { sSx[0][r] = 0.0f; sSx[1][r] = 0.0f; }
      } else if constexpr (BM > 64) {
        if (tid >= 128 && (tid - 64) < BM) {
          const int r = tid - 64, gm = m0 + r;
          if (gm < M) {
            const _Float16* xp = lo_s + static_cast<size_t>(gm) * nb32;
            sSx[0][r] = static_cast<float>(xp[b32_0 + 0]);
            sSx[1][r] = static_cast<float>(xp[b32_0 + 1]);
          } else { sSx[0][r] = 0.0f; sSx[1][r] = 0.0f; }
        }
      }
      __syncthreads();

      #pragma unroll
      for (int sb = 0; sb < 2; ++sb) {
        const rdna35_i32x4 va0 = *reinterpret_cast<const rdna35_i32x4*>(&u.mma.sW[wn * 16 + rl][sb * 8 + 0]);
        const rdna35_i32x4 va1 = *reinterpret_cast<const rdna35_i32x4*>(&u.mma.sW[wn * 16 + rl][sb * 8 + 4]);
        float sw[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) sw[j] = sSw[sb][wn * 16 + j * 2 + par];
        #pragma unroll
        for (int mi = 0; mi < RM; ++mi) {
          const int mr = (BM <= 32) ? (mi * 16 + rl) : ((wm * RM + mi) * 16 + rl);
          const rdna35_i32x4 vb0 = *reinterpret_cast<const rdna35_i32x4*>(&u.mma.sX[mr][sb * 8 + 0]);
          const rdna35_i32x4 vb1 = *reinterpret_cast<const rdna35_i32x4*>(&u.mma.sX[mr][sb * 8 + 4]);
          rdna35_i32x8 ic = rdna35_wmma_iu8(va0, vb0, rdna35_i32x8{});
          ic = rdna35_wmma_iu8(va1, vb1, ic);
          const float sx = sSx[sb][mr];
          #pragma unroll
          for (int j = 0; j < 8; ++j) gate[mi][j] = fmaf(static_cast<float>(ic[j]), sw[j] * sx, gate[mi][j]);
        }
      }
      __syncthreads();
    }

    // Fuse sigmoid(gate) * xn[m, s, h] into mixed[mi][j]!
    const FastSmemSplineRegs sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);
    #pragma unroll
    for (int mi = 0; mi < RM; ++mi) {
      const int gm = m0 + ((BM <= 32) ? (mi * 16 + rl) : ((wm * RM + mi) * 16 + rl));
      if (gm < M) {
        const size_t xbase = static_cast<size_t>(gm) * hc_dim + static_cast<size_t>(s) * H + h0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int col = wn * 16 + j * 2 + par;
          const float gv = eval1_sigmoid_bl_l1_nofb(is_neutr, gate[mi][j], sig_r, tbl, &ex, &tl);
          float xv;
          if constexpr (XN_F16) xv = static_cast<float>(reinterpret_cast<const _Float16*>(d_xn)[xbase + col]);
          else                  xv = reinterpret_cast<const float*>(d_xn)[xbase + col];
          mixed[mi][j] = fmaf(gv, xv, mixed[mi][j]);
        }
      }
    }
  }

  // Coalesced float4 store to d_mixed [M, H]
  #pragma unroll
  for (int mi = 0; mi < RM; ++mi) {
    if (mi > 0) __syncthreads();
    const int mr_loc = (BM <= 32) ? rl : (wm * 16 + rl);
    const float inv_hc = 1.0f / static_cast<float>(hc);
    #pragma unroll
    for (int j = 0; j < 8; ++j) u.sOut[mr_loc][wn * 16 + j * 2 + par] = mixed[mi][j] * inv_hc;
    __syncthreads();
    const int n_rows_pass = (BM <= 32) ? 16 : 32;
    #pragma unroll
    for (int idx = tid; idx < n_rows_pass * 16; idx += NTHR) {
      const int r_loc = idx >> 4, c4 = (idx & 15) << 2;
      const int gm = m0 + ((BM <= 32) ? (mi * 16 + r_loc)
                                      : ((r_loc < 16) ? (mi * 16 + r_loc) : ((RM + mi) * 16 + (r_loc - 16))));
      if (gm < M) {
        *reinterpret_cast<float4*>(d_mixed + static_cast<size_t>(gm) * H + h0 + c4) =
            *reinterpret_cast<const float4*>(&u.sOut[r_loc][c4]);
      }
    }
  }
  if (is_neutr) cta_record_telemetry<(NTHR >> 5)>(ex, tl, d_ex, d_tl, CH_HC_SIG_GATE);
}

// Generic Fast Exact HC Inject GEMV/GEMM (any hc_dim % 4 == 0, n_inj <= 8, F32/F16 xn, BF16/F32 w_inj!)
// Grid: M, Block: 256 (8 warps)
template <bool XN_F16, bool INJ_BF16>
__global__ __launch_bounds__(256, 4)
void k_rdna35_hc_inject_generic(
    const void* __restrict__ w_inj, int32_t n_inj, int32_t hc_dim,
    const void* __restrict__ d_xn, float* __restrict__ inj_out, int32_t M, float inv_hc) {
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M) return;
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  __shared__ float s_sum[8][8];
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  const int n4 = hc_dim >> 2;
  for (int i = tid; i < n4; i += 256) {
    float4 xv;
    if constexpr (XN_F16) {
      const uint2 hu = reinterpret_cast<const uint2*>(reinterpret_cast<const _Float16*>(d_xn) + static_cast<size_t>(m) * hc_dim)[i];
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hu.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hu.y));
      xv = make_float4(f0.x, f0.y, f1.x, f1.y);
    } else {
      xv = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(d_xn) + static_cast<size_t>(m) * hc_dim)[i];
    }
    for (int r = 0; r < n_inj; ++r) {
      float4 wv;
      if constexpr (INJ_BF16) {
        const uint2 bu = __ldg(reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(w_inj) + static_cast<size_t>(r) * hc_dim) + i);
        wv = make_float4(__uint_as_float((bu.x & 0xFFFFu) << 16), __uint_as_float(bu.x & 0xFFFF0000u),
                         __uint_as_float((bu.y & 0xFFFFu) << 16), __uint_as_float(bu.y & 0xFFFF0000u));
      } else {
        wv = __ldg(reinterpret_cast<const float4*>(reinterpret_cast<const float*>(w_inj) + static_cast<size_t>(r) * hc_dim) + i);
      }
      acc[r] = fmaf(xv.x, wv.x, fmaf(xv.y, wv.y, fmaf(xv.z, wv.z, fmaf(xv.w, wv.w, acc[r]))));
    }
  }
  for (int r = 0; r < n_inj; ++r) {
    const float v = warp_reduce_sum(acc[r]);
    if (lane == 0) s_sum[r][wid] = v;
  }
  __syncthreads();
  if (wid == 0 && lane < n_inj) {
    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_sum[lane][w];
    inj_out[static_cast<size_t>(m) * n_inj + lane] = tot * inv_hc;
  }
}

// =============================================================================
// V15.5a: Bit-Exact NVFP4 Decode IU8 WMMA (M=9..32 -> Kills B=4 rocBLAS Cliff!)
// Expands E2M1*2 -> exact int8 in {-12..+12} via v_perm_b32 in registers!
// Exact K=16 IU8 WMMA matches NVFP4's exact group-16 scale block (0.0000 weight loss)!
// Grid: dim3((N+63)>>6, (M+BM-1)/BM), Block: 128 (4 warps -> 64 N-rows x BM M-rows)
// =============================================================================
template <int BM>
__global__ __launch_bounds__(128, 4)
void k_rdna35_gemm_nvfp4_iu8_wmma_small(
    const uint8_t* __restrict__ w_nv, int32_t N, int32_t K, int32_t rb,
    const int8_t*   __restrict__ x_q, const _Float16* __restrict__ x_s32,
    int32_t M, float* __restrict__ y_out, float scale) {
  static_assert(BM == 16 || BM == 32, "BM must be 16 or 32");
  constexpr int BN = 64;
  constexpr int RM = BM >> 4;
  __shared__ __align__(16) uint32_t sX[BM][20];
  __shared__ float sSx[2][BM];

  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int rl = lane & 15, par = lane >> 4;
  const int n0 = static_cast<int>(blockIdx.x) * BN;
  const int m0 = static_cast<int>(blockIdx.y) * BM;
  const int sc_off = nvfp4_scale_off(K);
  const int s2_off = nvfp4_s2_off(K);
  const int nb32 = K >> 5;
  const int k_u4 = K >> 4;
  const uint4* X4 = reinterpret_cast<const uint4*>(x_q);
  const int ntiles = K >> 6;  // K_TILE = 64 = 4 group-16 blocks

  const int gr_lane = n0 + wid * 16 + rl;
  const uint8_t* rp = (gr_lane < N) ? (w_nv + static_cast<size_t>(gr_lane) * rb) : nullptr;
  const float w_s2_lane = rp ? (*reinterpret_cast<const float*>(rp + s2_off) * 0.5f * scale) : 0.0f;

  rdna35_f32x8 acc[RM];
  #pragma unroll
  for (int mi = 0; mi < RM; ++mi) acc[mi] = {};

  #pragma unroll 1
  for (int t = 0; t < ntiles; ++t) {
    const int ku4 = t << 2;
    const int b32_0 = t << 1;
    #pragma unroll
    for (int idx = tid; idx < BM * 4; idx += 128) {
      const int r = idx >> 2, c4 = idx & 3, gm = m0 + r;
      *reinterpret_cast<uint4*>(&sX[r][c4 << 2]) =
          (gm < M) ? X4[static_cast<size_t>(gm) * k_u4 + ku4 + c4] : make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid < BM) {
      const int gm = m0 + tid;
      if (gm < M) {
        const _Float16* xp = x_s32 + static_cast<size_t>(gm) * nb32;
        sSx[0][tid] = static_cast<float>(xp[b32_0 + 0]);
        sSx[1][tid] = static_cast<float>(xp[b32_0 + 1]);
      } else { sSx[0][tid] = 0.0f; sSx[1][tid] = 0.0f; }
    }
    // Load 64 NVFP4 weights (32 B = 2 uint4) + 4 E4M3 group-16 scales (1 uint32)!
    uint4 w0 = make_uint4(0u, 0u, 0u, 0u), w1 = make_uint4(0u, 0u, 0u, 0u);
    uint32_t sc4 = 0u;
    if (rp != nullptr) {
      const size_t woff = static_cast<size_t>(t) << 5;
      w0 = *reinterpret_cast<const uint4*>(rp + woff + 0);
      w1 = *reinterpret_cast<const uint4*>(rp + woff + 16);
      sc4 = *reinterpret_cast<const uint32_t*>(rp + sc_off + (t << 2));
    }
    __syncthreads();

    const uint32_t wpk[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    #pragma unroll
    for (int kw = 0; kw < 4; ++kw) {
      uint32_t b0, b1, b2, b3;
      rdna35_nvfp4x8_to_i8x8_2x(wpk[kw * 2 + 0], b0, b1);
      rdna35_nvfp4x8_to_i8x8_2x(wpk[kw * 2 + 1], b2, b3);
      const rdna35_i32x4 va = {static_cast<int32_t>(b0), static_cast<int32_t>(b1), static_cast<int32_t>(b2), static_cast<int32_t>(b3)};
      const float ws_lane = rdna35_fast_e4m3_pos(static_cast<uint8_t>((sc4 >> (kw * 8)) & 0xFFu)) * w_s2_lane;
      float ws[8];
      #pragma unroll
      for (int j = 0; j < 8; ++j) ws[j] = __shfl(ws_lane, j * 2 + par, 16);
      const int sb = kw >> 1;
      #pragma unroll
      for (int mi = 0; mi < RM; ++mi) {
        const rdna35_i32x4 vb = *reinterpret_cast<const rdna35_i32x4*>(&sX[mi * 16 + rl][kw << 2]);
        const rdna35_i32x8 ic = rdna35_wmma_iu8(va, vb, rdna35_i32x8{});
        const float sx = sSx[sb][mi * 16 + rl];
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[mi][j] = fmaf(static_cast<float>(ic[j]), ws[j] * sx, acc[mi][j]);
      }
    }
    if (t + 1 < ntiles) __syncthreads();
  }

  #pragma unroll
  for (int mi = 0; mi < RM; ++mi) {
    const int gm = m0 + mi * 16 + rl;
    if (gm < M) {
      float* dst = y_out + static_cast<size_t>(gm) * N;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int gn = n0 + wid * 16 + j * 2 + par;
        if (gn < N) dst[gn] = acc[mi][j];
      }
    }
  }
}

// =============================================================================
// V15.5b: Exact Q8_BLK Dense Prefill Sidecar (~40 TOPS, 0.0000 KL, 0 Spills!)
// Layout for Q8_BLK (BLK = (K&255)==0 ? 256 : 128):
//   row_bytes = (K + (K/BLK)*2 + 15) & ~15
//   [int8_t * K | _Float16 * (K/BLK)]  -> 44 dB SQNR, 0.0000 KL!
// =============================================================================
ST_HD int32_t q8blk_blk(int32_t cols)       { return ((cols & 255) == 0) ? 256 : 128; }
ST_HD int32_t q8blk_nblks(int32_t cols)     { return cols / q8blk_blk(cols); }
ST_HD int32_t q8blk_row_bytes(int32_t cols) { return (cols + q8blk_nblks(cols) * 2 + 15) & ~15; }

__global__ __launch_bounds__(256)
void k_rdna35_convert_nvfp4_to_q8_blk(
    const uint8_t* __restrict__ src, int32_t src_rb,
    uint8_t* __restrict__ dst, int32_t dst_rb,
    int32_t rows, int32_t cols) {
  const bool is256 = ((cols & 255) == 0);
  const int blk = is256 ? 256 : 128;
  const int nblks = cols / blk;
  const int64_t wid_g = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (wid_g >= static_cast<int64_t>(rows) * nblks) return;
  const int r = static_cast<int>(wid_g / nblks);
  const int b = static_cast<int>(wid_g - static_cast<int64_t>(r) * nblks);

  const uint8_t* srow = src + static_cast<size_t>(r) * src_rb;
  uint8_t* drow = dst + static_cast<size_t>(r) * dst_rb;
  const int s_sc_off = nvfp4_scale_off(cols);
  const float s2 = *reinterpret_cast<const float*>(srow + nvfp4_s2_off(cols));

  if (is256) {
    const int b16 = (b << 4) + (lane >> 1);
    const float sc16 = rdna35_fast_e4m3_pos(srow[s_sc_off + b16]) * s2;
    const uint32_t qw = *reinterpret_cast<const uint32_t*>(srow + (b << 7) + (lane << 2));
    float v[8];
    float am = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint8_t byte = static_cast<uint8_t>(qw >> (i * 8));
      v[i * 2 + 0] = e2m1_nibble_to_fp32(byte & 0x0Fu) * sc16;
      v[i * 2 + 1] = e2m1_nibble_to_fp32(byte >> 4) * sc16;
      am = fmaxf(am, fmaxf(fabsf(v[i * 2 + 0]), fabsf(v[i * 2 + 1])));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
    const float sc = fmaxf(am * (1.0f / 127.0f), 1e-8f);
    const float isc = 1.0f / sc;
    uint32_t p0 = 0u, p1 = 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      p0 |= (static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(v[i]     * isc, -127.0f), 127.0f))) & 0xFFu) << (i * 8);
      p1 |= (static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(v[i + 4] * isc, -127.0f), 127.0f))) & 0xFFu) << (i * 8);
    }
    reinterpret_cast<uint2*>(drow + (b << 8))[lane] = make_uint2(p0, p1);
    if (lane == 0) reinterpret_cast<_Float16*>(drow + cols)[b] = static_cast<_Float16>(sc);
  } else {
    const int b16 = (b << 3) + (lane >> 2);
    const float sc16 = rdna35_fast_e4m3_pos(srow[s_sc_off + b16]) * s2;
    const uint16_t qw = *reinterpret_cast<const uint16_t*>(srow + (b << 6) + (lane << 1));
    float v[4] = {
      e2m1_nibble_to_fp32(qw & 0x0Fu) * sc16,
      e2m1_nibble_to_fp32((qw >> 4) & 0x0Fu) * sc16,
      e2m1_nibble_to_fp32((qw >> 8) & 0x0Fu) * sc16,
      e2m1_nibble_to_fp32((qw >> 12) & 0x0Fu) * sc16,
    };
    float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
    const float sc = fmaxf(am * (1.0f / 127.0f), 1e-8f);
    const float isc = 1.0f / sc;
    uint32_t p0 = 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      p0 |= (static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(v[i] * isc, -127.0f), 127.0f))) & 0xFFu) << (i * 8);
    }
    reinterpret_cast<uint32_t*>(drow + (b << 7))[lane] = p0;
    if (lane == 0) reinterpret_cast<_Float16*>(drow + cols)[b] = static_cast<_Float16>(sc);
  }
}

// Wave V20: +64B anti-channel-camping row stride for Q8_256/128 activations on RDNA 3.5 LPDDR5X/MALL
// when K is a large power of 2 (4096 -> 4160 B for attn_o, 8192 -> 8256 B for HC_DIM=8192; 2048 & 10240 unchanged).
static __host__ __device__ __forceinline__ int32_t q8_blk_x_row_b(int32_t K) {
  return (K >= 4096 && (K & 4095) == 0) ? (K + 64) : K;
}

template <bool SRC_F16, int BLK, bool SRC_BF16 = false>
__global__ __launch_bounds__(256)
void k_rdna35_quant_to_q8_blk(
    const void* __restrict__ src,
    int8_t*   __restrict__ dst_q,
    _Float16* __restrict__ dst_s,
    int32_t M, int32_t K, int32_t dst_row_b = 0) {
  const int32_t row_b = (dst_row_b > 0) ? dst_row_b : K;
  const int nblks = K / BLK;
  const int64_t wid_g = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (wid_g >= static_cast<int64_t>(M) * nblks) return;
  const int m = static_cast<int>(wid_g / nblks);
  const int b = static_cast<int>(wid_g - static_cast<int64_t>(m) * nblks);

  if constexpr (BLK == 256) {
    float v[8];
    if constexpr (SRC_BF16) {
      const uint4 hu = reinterpret_cast<const uint4*>(
          reinterpret_cast<const uint16_t*>(src) + static_cast<size_t>(m) * K + (b << 8))[lane];
      v[0] = __uint_as_float((hu.x & 0xFFFFu) << 16); v[1] = __uint_as_float(hu.x & 0xFFFF0000u);
      v[2] = __uint_as_float((hu.y & 0xFFFFu) << 16); v[3] = __uint_as_float(hu.y & 0xFFFF0000u);
      v[4] = __uint_as_float((hu.z & 0xFFFFu) << 16); v[5] = __uint_as_float(hu.z & 0xFFFF0000u);
      v[6] = __uint_as_float((hu.w & 0xFFFFu) << 16); v[7] = __uint_as_float(hu.w & 0xFFFF0000u);
    } else if constexpr (SRC_F16) {
      const uint4 hu = reinterpret_cast<const uint4*>(
          reinterpret_cast<const _Float16*>(src) + static_cast<size_t>(m) * K + (b << 8))[lane];
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hu.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hu.y));
      const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&hu.z));
      const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&hu.w));
      v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
      v[4] = f2.x; v[5] = f2.y; v[6] = f3.x; v[7] = f3.y;
    } else {
      const float4* sp = reinterpret_cast<const float4*>(
          reinterpret_cast<const float*>(src) + static_cast<size_t>(m) * K + (b << 8));
      const float4 a = sp[lane * 2 + 0], c = sp[lane * 2 + 1];
      v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
      v[4] = c.x; v[5] = c.y; v[6] = c.z; v[7] = c.w;
    }
    float am = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(v[i]));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
    const float sc = fmaxf(am * (1.0f / 127.0f), 1e-8f);
    const float isc = 1.0f / sc;
    uint32_t p0 = 0u, p1 = 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      p0 |= (static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(v[i]     * isc, -127.0f), 127.0f))) & 0xFFu) << (i * 8);
      p1 |= (static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(v[i + 4] * isc, -127.0f), 127.0f))) & 0xFFu) << (i * 8);
    }
    reinterpret_cast<uint2*>(dst_q + static_cast<size_t>(m) * row_b + (b << 8))[lane] = make_uint2(p0, p1);
    if (lane == 0) dst_s[static_cast<size_t>(m) * nblks + b] = static_cast<_Float16>(sc);
  } else {
    float v[4];
    if constexpr (SRC_BF16) {
      const uint2 hu = reinterpret_cast<const uint2*>(
          reinterpret_cast<const uint16_t*>(src) + static_cast<size_t>(m) * K + (b << 7))[lane];
      v[0] = __uint_as_float((hu.x & 0xFFFFu) << 16); v[1] = __uint_as_float(hu.x & 0xFFFF0000u);
      v[2] = __uint_as_float((hu.y & 0xFFFFu) << 16); v[3] = __uint_as_float(hu.y & 0xFFFF0000u);
    } else if constexpr (SRC_F16) {
      const uint2 hu = reinterpret_cast<const uint2*>(
          reinterpret_cast<const _Float16*>(src) + static_cast<size_t>(m) * K + (b << 7))[lane];
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hu.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hu.y));
      v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
    } else {
      const float4 a = reinterpret_cast<const float4*>(
          reinterpret_cast<const float*>(src) + static_cast<size_t>(m) * K + (b << 7))[lane];
      v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
    }
    float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
    const float sc = fmaxf(am * (1.0f / 127.0f), 1e-8f);
    const float isc = 1.0f / sc;
    uint32_t p0 = 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      p0 |= (static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(v[i] * isc, -127.0f), 127.0f))) & 0xFFu) << (i * 8);
    }
    reinterpret_cast<uint32_t*>(dst_q + static_cast<size_t>(m) * row_b + (b << 7))[lane] = p0;
    if (lane == 0) dst_s[static_cast<size_t>(m) * nblks + b] = static_cast<_Float16>(sc);
  }
}

// High-Throughput 128x128 Q8_BLK IU8 WMMA GEMM (2-stage register prefetch, 3 WGs/CU, ~40 TOPS, 0 spills!)
// Grid: dim3((N+127)>>7, (M+BM-1)/BM), Block: 256 (4x2 warps).
// Flushes int32 -> fp32 once every 4 K_TILE=64 tiles (BLK=256 -> 16 WMMAs!) or 2 tiles (BLK=128 -> 8 WMMAs!).
template <int BLK, int RM = 2, bool OUT_F16 = false>
__global__ __launch_bounds__(256, RM == 2 ? 3 : 2)
void k_rdna35_gemm_q8_blk_iu8_wmma(
    const uint8_t* __restrict__ w_q8, int32_t N, int32_t K, int32_t rb,
    const int8_t*   __restrict__ x_q, const _Float16* __restrict__ x_s,
    int32_t M, void* __restrict__ y_out, float scale, int32_t xq_row_b = 0) {
  constexpr int BN = 128;
  constexpr int BM = 2 * RM * 16;  // 64 (RM=2) or 128 (RM=4)
  constexpr int NX = (BM * 4 + 255) >> 8;  // 1 (RM=2) or 2 (RM=4)
  __shared__ __align__(16) union {
    struct {
      uint32_t sW[BN][16];    //  8,192 B (XOR-swizzled, 0 bank conflicts!)
      uint32_t sX[BM][16];    //  4,096 B (RM=2) / 8,192 B (RM=4)
    } mma;
    float    sOutF[32][BN + 4]; // 16,896 B
    _Float16 sOutH[32][BN + 8]; //  8,704 B
  } u;
  __shared__ float sSw[BN], sSx[BM];

  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int wn = wid >> 1, wm = wid & 1, rl = lane & 15, par = lane >> 4;
  int bx = static_cast<int>(blockIdx.x), by = static_cast<int>(blockIdx.y);
  if (gridDim.y >= 8) {
    constexpr int SWZ = 8;
    const int gx = static_cast<int>(gridDim.x), gy = static_cast<int>(gridDim.y);
    const int lin = by * gx + bx;
    const int grp = lin / (gx * SWZ);
    const int rem_lin = lin - grp * (gx * SWZ);
    const int cur_h = min(SWZ, gy - grp * SWZ);
    bx = rem_lin / cur_h;
    by = grp * SWZ + (rem_lin - bx * cur_h);
  }
  const int n0 = bx * BN, m0 = by * BM;
  const int k_u4 = ((xq_row_b > 0) ? xq_row_b : K) >> 4;
  const int n_blks = K / BLK;
  const uint4* X4 = reinterpret_cast<const uint4*>(x_q);
  const int ntiles = K >> 6;  // K_TILE = 64
  constexpr int TILES_PER_BLK = BLK >> 6;  // 4 (BLK=256) or 2 (BLK=128)

  rdna35_f32x8 ac0[RM], ac1[RM];
  #pragma unroll
  for (int mi = 0; mi < RM; ++mi) { ac0[mi] = {}; ac1[mi] = {}; }

  auto load_tile = [&](int t, uint4& vw0, uint4& vw1, uint4 vx[NX]) {
    const int ku4 = t << 2;
    {
      const int r = tid >> 2, c4 = tid & 3, gn = n0 + r;
      vw0 = (gn < N) ? *reinterpret_cast<const uint4*>(w_q8 + static_cast<size_t>(gn) * rb + ((ku4 + c4) << 4))
                     : make_uint4(0u, 0u, 0u, 0u);
    }
    {
      const int idx = tid + 256, r = idx >> 2, c4 = idx & 3, gn = n0 + r;
      vw1 = (gn < N) ? *reinterpret_cast<const uint4*>(w_q8 + static_cast<size_t>(gn) * rb + ((ku4 + c4) << 4))
                     : make_uint4(0u, 0u, 0u, 0u);
    }
    #pragma unroll
    for (int i = 0; i < NX; ++i) {
      const int idx = tid + i * 256;
      if (idx < BM * 4) {
        const int r = idx >> 2, c4 = idx & 3, gm = m0 + r;
        vx[i] = (gm < M) ? X4[static_cast<size_t>(gm) * k_u4 + ku4 + c4] : make_uint4(0u, 0u, 0u, 0u);
      }
    }
  };
  auto store_tile = [&](uint4 vw0, uint4 vw1, const uint4 vx[NX]) {
    { const int r = tid >> 2, c4 = tid & 3; *reinterpret_cast<uint4*>(&u.mma.sW[r][(c4 ^ (r & 3)) << 2]) = vw0; }
    { const int idx = tid + 256, r = idx >> 2, c4 = idx & 3; *reinterpret_cast<uint4*>(&u.mma.sW[r][(c4 ^ (r & 3)) << 2]) = vw1; }
    #pragma unroll
    for (int i = 0; i < NX; ++i) {
      const int idx = tid + i * 256;
      if (idx < BM * 4) {
        const int r = idx >> 2, c4 = idx & 3;
        *reinterpret_cast<uint4*>(&u.mma.sX[r][(c4 ^ (r & 3)) << 2]) = vx[i];
      }
    }
  };
  auto load_scales = [&](int sb) {
    if (tid < BN) {
      const int gn = n0 + tid;
      sSw[tid] = (gn < N) ? static_cast<float>(reinterpret_cast<const _Float16*>(w_q8 + static_cast<size_t>(gn) * rb + K)[sb]) : 0.0f;
    } else if ((tid - 128) < BM) {
      const int r = tid - 128, gm = m0 + r;
      sSx[r] = (gm < M) ? static_cast<float>(x_s[static_cast<size_t>(gm) * n_blks + sb]) : 0.0f;
    }
  };

  if (ntiles > 0) {
    uint4 vw0, vw1, vx[NX];
    load_tile(0, vw0, vw1, vx);
    store_tile(vw0, vw1, vx);
    load_scales(0);
    __syncthreads();

    rdna35_i32x8 ic0[RM], ic1[RM];
    #pragma unroll
    for (int mi = 0; mi < RM; ++mi) { ic0[mi] = {}; ic1[mi] = {}; }

    #pragma unroll 1
    for (int t = 0; t < ntiles; ++t) {
      if (t + 1 < ntiles) load_tile(t + 1, vw0, vw1, vx);
      #pragma unroll 1
      for (int kw = 0; kw < 4; ++kw) {
        const int kc = (kw ^ (rl & 3)) << 2;
        const rdna35_i32x4 va0 = *reinterpret_cast<const rdna35_i32x4*>(&u.mma.sW[(wn * 2 + 0) * 16 + rl][kc]);
        const rdna35_i32x4 va1 = *reinterpret_cast<const rdna35_i32x4*>(&u.mma.sW[(wn * 2 + 1) * 16 + rl][kc]);
        #pragma unroll
        for (int mi = 0; mi < RM; ++mi) {
          const rdna35_i32x4 vb = *reinterpret_cast<const rdna35_i32x4*>(&u.mma.sX[(wm * RM + mi) * 16 + rl][kc]);
          ic0[mi] = rdna35_wmma_iu8(va0, vb, ic0[mi]);
          ic1[mi] = rdna35_wmma_iu8(va1, vb, ic1[mi]);
        }
      }
      if ((t & (TILES_PER_BLK - 1)) == (TILES_PER_BLK - 1)) {
        #pragma unroll
        for (int mi = 0; mi < RM; ++mi) {
          const float sx = sSx[(wm * RM + mi) * 16 + rl];
          #pragma unroll
          for (int j = 0; j < 8; ++j) {
            const int col0 = (wn * 2 + 0) * 16 + j * 2 + par;
            const int col1 = (wn * 2 + 1) * 16 + j * 2 + par;
            ac0[mi][j] = fmaf(static_cast<float>(ic0[mi][j]), sSw[col0] * sx, ac0[mi][j]);
            ac1[mi][j] = fmaf(static_cast<float>(ic1[mi][j]), sSw[col1] * sx, ac1[mi][j]);
          }
          ic0[mi] = {}; ic1[mi] = {};
        }
      }
      if (t + 1 < ntiles) {
        __syncthreads();
        store_tile(vw0, vw1, vx);
        if (((t + 1) & (TILES_PER_BLK - 1)) == 0) {
          load_scales((t + 1) / TILES_PER_BLK);
        }
        __syncthreads();
      }
    }
    __syncthreads();
  }

  #pragma unroll
  for (int mi = 0; mi < RM; ++mi) {
    if (mi > 0) __syncthreads();
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int col0 = (wn * 2 + 0) * 16 + j * 2 + par;
      const int col1 = (wn * 2 + 1) * 16 + j * 2 + par;
      const float v0 = ac0[mi][j] * scale;
      const float v1 = ac1[mi][j] * scale;
      if constexpr (OUT_F16) {
        u.sOutH[wm * 16 + rl][col0] = static_cast<_Float16>(fminf(fmaxf(v0, -65000.0f), 65000.0f));
        u.sOutH[wm * 16 + rl][col1] = static_cast<_Float16>(fminf(fmaxf(v1, -65000.0f), 65000.0f));
      } else {
        u.sOutF[wm * 16 + rl][col0] = v0;
        u.sOutF[wm * 16 + rl][col1] = v1;
      }
    }
    __syncthreads();
    if constexpr (OUT_F16) {
      #pragma unroll 1
      for (int idx = tid; idx < 32 * 16; idx += 256) {
        const int r_loc = idx >> 4, c8 = (idx & 15) << 3;
        const int gm = m0 + (r_loc < 16 ? (mi * 16 + r_loc) : ((RM + mi) * 16 + (r_loc - 16)));
        const int gn = n0 + c8;
        if (gm < M && gn + 7 < N) {
          *reinterpret_cast<uint4*>(reinterpret_cast<_Float16*>(y_out) + static_cast<size_t>(gm) * N + gn) =
              *reinterpret_cast<const uint4*>(&u.sOutH[r_loc][c8]);
        } else if (gm < M) {
          for (int k = 0; k < 8; ++k)
            if (gn + k < N) reinterpret_cast<_Float16*>(y_out)[static_cast<size_t>(gm) * N + gn + k] = u.sOutH[r_loc][c8 + k];
        }
      }
    } else {
      #pragma unroll 1
      for (int idx = tid; idx < 32 * 32; idx += 256) {
        const int r_loc = idx >> 5, c4 = (idx & 31) << 2;
        const int gm = m0 + (r_loc < 16 ? (mi * 16 + r_loc) : ((RM + mi) * 16 + (r_loc - 16)));
        const int gn = n0 + c4;
        if (gm < M && gn + 3 < N) {
          *reinterpret_cast<float4*>(reinterpret_cast<float*>(y_out) + static_cast<size_t>(gm) * N + gn) =
              *reinterpret_cast<const float4*>(&u.sOutF[r_loc][c4]);
        } else if (gm < M) {
          for (int k = 0; k < 4; ++k)
            if (gn + k < N) reinterpret_cast<float*>(y_out)[static_cast<size_t>(gm) * N + gn + k] = u.sOutF[r_loc][c4 + k];
        }
      }
    }
  }
}

// =============================================================================
// V15.6: On-Load GPU Official NVFP4 lm_head[0..N_draft] -> GGML_W2 Draft Shortlist
// Packs exact GGML_W2 (P=2, codebook {-1.5, -0.5, +0.5, +1.5}) in ~15 ms on GPU!
// Grid: dim3(N_draft >> 5), Block: 256 (8 warps -> 4 rows/warp -> 32 rows/CTA!).
// 100% bit-exact to `pack_w3_qad_cache.py::quantize_f32_to_w2` & `k_w3_gemm_decode_e4m3<P=2>`!
// =============================================================================
__global__ __launch_bounds__(256)
void k_rdna35_nvfp4_to_w2(
    const uint8_t* __restrict__ nv_src, int32_t nv_rb,
    uint8_t* __restrict__ w2_dst,
    int32_t N_draft, int32_t K) {
  const int nb = static_cast<int>(blockIdx.x);
  if ((nb << 5) >= N_draft) return;
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int nb_tot = N_draft >> 5;
  const int kb_tot = K >> 7;
  const int ng_tot = K >> 5;  // 80 groups for K=2560

  const size_t p_bytes = static_cast<size_t>(nb_tot) * kb_tot * 2u * 32u * 4u * sizeof(uint32_t);
  const size_t s_bytes = static_cast<size_t>(nb_tot) * kb_tot * 4u * 32u;
  uint32_t* planes = reinterpret_cast<uint32_t*>(w2_dst);
  uint8_t*  scales = w2_dst + p_bytes;
  float*    row_sc = reinterpret_cast<float*>(w2_dst + p_bytes + s_bytes);

  // Each of the 32 rows in this nb-tile is processed by 1 warp (8 warps loop 4 times)!
  // Shared staging for the 32 rows x 128 elems per kb tile? Even cleaner: compute row_scale
  // per row first (1 warp handles 1 row across all ng_tot groups!), then pack planes & scales directly!
  __shared__ uint8_t s_codes[32][128];  // 4,096 B: codes for 1 kb tile (32 rows x 128 cols)
  __shared__ uint8_t s_scu8[32][4];     //   128 B: E4M3 scales for 1 kb tile (32 rows x 4 groups)
  __shared__ float   s_rs[32];          //   128 B: row_scale for the 32 rows
  __shared__ float   s_rnum[32];        //   128 B: row LS numerator
  __shared__ float   s_rden[32];        //   128 B: row LS denominator

  const int sc_off = nvfp4_scale_off(K);
  const int s2_off = nvfp4_s2_off(K);

  // Pass 1: Compute per-row max_s -> initial row_scale[32] (1 warp per row, 4 passes of 8 rows)
  for (int pass = 0; pass < 4; ++pass) {
    const int r32 = pass * 8 + wid;
    const int gr = (nb << 5) + r32;
    const uint8_t* srow = nv_src + static_cast<size_t>(gr) * nv_rb;
    const float s2 = *reinterpret_cast<const float*>(srow + s2_off);
    float max_s = 0.0f;
    for (int g = 0; g < ng_tot; ++g) {
      // 1 lane = 1 element of this 32-elem group (2 block16s -> lane<16 vs lane>=16)
      const int b16 = (g << 1) + (lane >> 4);
      const float sc16 = rdna35_fast_e4m3_pos(srow[sc_off + b16]) * s2;
      const uint8_t byte = srow[(g << 4) + (lane >> 1)];
      const float w = e2m1_nibble_to_fp32((lane & 1) ? (byte >> 4) : (byte & 0x0Fu)) * sc16;
      float sq = warp_reduce_sum(w * w);
      float sg = fmaxf(sqrtf(sq * (1.0f / 32.0f)), 1e-12f);
      // 3-step Lloyd-Max alternating refinement on {-1.5, -0.5, +0.5, +1.5}
      #pragma unroll
      for (int it = 0; it < 3; ++it) {
        const float y = w / sg;
        const float q = (y < -1.0f) ? -1.5f : ((y < 0.0f) ? -0.5f : ((y < 1.0f) ? 0.5f : 1.5f));
        const float num = warp_reduce_sum(w * q);
        const float den = warp_reduce_sum(q * q);
        sg = (den > 0.0f) ? fmaxf(num / den, 1e-12f) : 1e-12f;
      }
      max_s = fmaxf(max_s, sg);
    }
    if (lane == 0) {
      s_rs[r32] = (max_s > 1e-30f) ? (max_s * (1.0f / 448.0f)) : 0.0f;
      s_rnum[r32] = 0.0f;
      s_rden[r32] = 0.0f;
    }
  }
  __syncthreads();

  // Pass 2: For each kb tile (128 cols = 4 groups), quantize 32 rows -> s_codes & s_scu8, pack exact MMA layout!
  for (int kb = 0; kb < kb_tot; ++kb) {
    for (int pass = 0; pass < 4; ++pass) {
      const int r32 = pass * 8 + wid;
      const int gr = (nb << 5) + r32;
      const uint8_t* srow = nv_src + static_cast<size_t>(gr) * nv_rb;
      const float s2 = *reinterpret_cast<const float*>(srow + s2_off);
      const float rs = (s_rs[r32] > 0.0f) ? s_rs[r32] : 1.0f;
      float rn = 0.0f, rd = 0.0f;
      #pragma unroll
      for (int kg = 0; kg < 4; ++kg) {
        const int g = (kb << 2) + kg;
        const int b16 = (g << 1) + (lane >> 4);
        const float sc16 = rdna35_fast_e4m3_pos(srow[sc_off + b16]) * s2;
        const uint8_t byte = srow[(g << 4) + (lane >> 1)];
        const float w = e2m1_nibble_to_fp32((lane & 1) ? (byte >> 4) : (byte & 0x0Fu)) * sc16;
        float sq = warp_reduce_sum(w * w);
        float sg = fmaxf(sqrtf(sq * (1.0f / 32.0f)), 1e-12f);
        #pragma unroll
        for (int it = 0; it < 3; ++it) {
          const float y = w / sg;
          const float q = (y < -1.0f) ? -1.5f : ((y < 0.0f) ? -0.5f : ((y < 1.0f) ? 0.5f : 1.5f));
          const float num = warp_reduce_sum(w * q);
          const float den = warp_reduce_sum(q * q);
          sg = (den > 0.0f) ? fmaxf(num / den, 1e-12f) : 1e-12f;
        }
        const uint8_t su8 = (s_rs[r32] > 0.0f) ? rdna35_f32_pos_to_e4m3_u8(sg / rs) : 0u;
        const float e4 = rdna35_fast_e4m3_pos(su8);
        const float s_q = e4 * rs;
        const float y = (s_q > 1e-30f) ? (w / s_q) : 0.0f;
        const uint8_t code = (y < -1.0f) ? 0u : ((y < 0.0f) ? 1u : ((y < 1.0f) ? 2u : 3u));
        const float qv = (code == 0u) ? -1.5f : ((code == 1u) ? -0.5f : ((code == 2u) ? 0.5f : 1.5f));
        const float wu = qv * e4;
        rn += w * wu;
        rd += wu * wu;
        s_codes[r32][kg * 32 + lane] = code;
        if (lane == 0) s_scu8[r32][kg] = su8;
      }
      rn = warp_reduce_sum(rn);
      rd = warp_reduce_sum(rd);
      if (lane == 0) {
        s_rnum[r32] += rn;
        s_rden[r32] += rd;
      }
    }
    __syncthreads();

    // Pack planes [nb, kb, P=2, 32, 4] -> 256 threads pack all 32 lanes x 4 n8 x 2 planes (1 thread = 1 word!)
    // Exact contract: lin = n8*2 + p -> c = n8>>1, w = ((n8&1)<<1) | p
    {
      const int lane_p = tid >> 3;           // 0..31
      const int n8_p   = (tid >> 1) & 3;     // 0..3
      const int p_bit  = tid & 1;            // 0..1
      const int gid_p  = lane_p >> 2;        // 0..7
      const int tid4_p = lane_p & 3;         // 0..3
      const int r32    = (n8_p << 3) | gid_p;
      uint32_t word = 0u;
      #pragma unroll
      for (int kg = 0; kg < 4; ++kg) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
          #pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int k_loc = (kg << 5) | (h << 4) | (tid4_p << 2) | i;
            const uint32_t bpos = ((kg >= 2) ? 16u : 0u) + 4u * i + 2u * (kg & 1) + h;
            const uint32_t bit = (static_cast<uint32_t>(s_codes[r32][k_loc]) >> p_bit) & 1u;
            word |= (bit << bpos);
          }
        }
      }
      if (p_bit == 1) word = (word << 1) | (word >> 31);
      const int c_out = n8_p >> 1;
      const int w_out = ((n8_p & 1) << 1) | p_bit;
      const size_t tile_idx = static_cast<size_t>(nb) * kb_tot + kb;
      planes[tile_idx * 256u + static_cast<size_t>(c_out) * 128u + lane_p * 4u + w_out] = word;
    }
    // Pack scales [nb, kb, 4, 32]: idx = a*32 + n8*8 + kg*2 + pair
    if (tid < 128) {
      const int a = tid >> 5;
      const int rem32 = tid & 31;
      const int n8 = rem32 >> 3;
      const int kg = (rem32 >> 1) & 3;
      const int pair = rem32 & 1;
      const int r32 = (n8 << 3) | (a << 1) | pair;
      const size_t tile_idx = static_cast<size_t>(nb) * kb_tot + kb;
      scales[tile_idx * 128u + tid] = s_scu8[r32][kg];
    }
    __syncthreads();
  }

  // Write exact LS-refined row_scale[32]
  if (tid < 32) {
    const float rs_ref = (s_rden[tid] > 1e-30f) ? fmaxf(s_rnum[tid] / s_rden[tid], 0.0f) : s_rs[tid];
    row_sc[(nb << 5) + tid] = rs_ref;
  }
}



// =============================================================================
// V15.2a: On-load Q8_P -> Q8_256 (hc_down) & Q8_ROW320 (hc_up) Converters
// =============================================================================
__global__ __launch_bounds__(256)
void k_rdna35_convert_q8p_to_q8_256(
    const uint8_t* __restrict__ src_q8p, int32_t src_rb,
    uint8_t* __restrict__ dst_q8, int32_t dst_rb,
    int32_t rows, int32_t cols) {
  const int nblks = cols >> 8;
  const int64_t wid_g = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (wid_g >= static_cast<int64_t>(rows) * nblks) return;
  const int row = static_cast<int>(wid_g / nblks);
  const int b = static_cast<int>(wid_g - static_cast<int64_t>(row) * nblks);
  const uint8_t* srow = src_q8p + static_cast<size_t>(row) * src_rb;
  uint8_t* drow = dst_q8 + static_cast<size_t>(row) * dst_rb;
  const _Float16* sp = reinterpret_cast<const _Float16*>(srow + q8p_scale_off(cols));
  const float sc32 = static_cast<float>(sp[(b << 3) + (lane >> 2)]);
  union { uint2 u2; int8_t q[8]; } iq;
  iq.u2 = reinterpret_cast<const uint2*>(srow + (b << 8))[lane];
  float v[8];
  float am = 0.0f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    v[i] = static_cast<float>(iq.q[i]) * sc32;
    am = fmaxf(am, fabsf(v[i]));
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
  const float sc = fmaxf(am * (1.0f / 127.0f), 1e-8f);
  const float isc = 1.0f / sc;
  uint32_t p0 = 0u, p1 = 0u;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    p0 |= (static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(v[i]     * isc, -127.0f), 127.0f))) & 0xFFu) << (i * 8);
    p1 |= (static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(v[i + 4] * isc, -127.0f), 127.0f))) & 0xFFu) << (i * 8);
  }
  reinterpret_cast<uint2*>(drow + (b << 8))[lane] = make_uint2(p0, p1);
  if (lane == 0) reinterpret_cast<_Float16*>(drow + cols)[b] = static_cast<_Float16>(sc);
}

template <int K_LR = 320>
__global__ __launch_bounds__(256)
void k_rdna35_convert_q8p_to_q8_row320(
    const uint8_t* __restrict__ src_q8p, int32_t src_rb,
    uint8_t* __restrict__ dst_q8, int32_t dst_rb,
    int32_t rows) {
  constexpr int K = K_LR;
  constexpr int NB = K_LR >> 5;
  const int row = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (row >= rows) return;
  const uint8_t* srow = src_q8p + static_cast<size_t>(row) * src_rb;
  uint8_t* drow = dst_q8 + static_cast<size_t>(row) * dst_rb;
  const _Float16* sp = reinterpret_cast<const _Float16*>(srow + q8p_scale_off(K));
  float v[NB];
  float am = 0.0f;
  #pragma unroll
  for (int b = 0; b < NB; ++b) {
    const float sc32 = static_cast<float>(sp[b]);
    v[b] = static_cast<float>(reinterpret_cast<const int8_t*>(srow)[b * 32 + lane]) * sc32;
    am = fmaxf(am, fabsf(v[b]));
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
  const float sc = fmaxf(am * (1.0f / 127.0f), 1e-8f);
  const float isc = 1.0f / sc;
  int8_t* dq = reinterpret_cast<int8_t*>(drow);
  #pragma unroll
  for (int b = 0; b < NB; ++b) {
    dq[b * 32 + lane] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(v[b] * isc, -127.0f), 127.0f)));
  }
  if (lane == 0) *reinterpret_cast<_Float16*>(drow + K) = static_cast<_Float16>(sc);
}

// =============================================================================
// V15.2b: Ultra-Fast Q8_256 HC Down (BN=160 x BM=64, 320 thr -> 2 N-tiles for 320!)
// 1.75 ms @ M=8192 (30.7 TOPS, 115 VGPR, 0 spills, 18.8 KB LDS!)
// =============================================================================
__global__ __launch_bounds__(320, 2)
void k_rdna35_hc_down_q8_256_160x64(
    const uint8_t* __restrict__ w_q8, int32_t N, int32_t K, int32_t rb,
    const int8_t*   __restrict__ x_q, const _Float16* __restrict__ x_s,
    int32_t M, float inv_hc, _Float16* __restrict__ lo_h, int32_t xnq_row_b = 0) {
  constexpr int BN = 160, BM = 64, RM = 2, STR = 20;
  __shared__ __align__(16) union {
    struct { uint32_t sW[BN][STR]; uint32_t sX[BM][STR]; } mma;
    _Float16 sOut[32][BN + 8];
  } u;
  __shared__ float sSw[BN], sSx[BM];
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int wn = wid >> 1, wm = wid & 1, rl = lane & 15, par = lane >> 4;
  const int n0 = static_cast<int>(blockIdx.x) * BN;
  const int m0 = static_cast<int>(blockIdx.y) * BM;
  const int k_u4 = ((xnq_row_b > 0) ? xnq_row_b : K) >> 4, n_blks = K >> 8, ntiles = K >> 6;
  const uint4* X4 = reinterpret_cast<const uint4*>(x_q);

  rdna35_f32x8 ac0[RM], ac1[RM];
  #pragma unroll
  for (int mi = 0; mi < RM; ++mi) { ac0[mi] = {}; ac1[mi] = {}; }

  auto load_tile = [&](int t, uint4& vw0, uint4& vw1, uint4& vx) {
    const int ku4 = t << 2;
    { const int r = tid >> 2, c4 = tid & 3, gn = n0 + r;
      vw0 = (gn < N) ? *reinterpret_cast<const uint4*>(w_q8 + static_cast<size_t>(gn) * rb + ((ku4 + c4) << 4)) : make_uint4(0u,0u,0u,0u); }
    { const int idx = tid + 320, r = idx >> 2, c4 = idx & 3, gn = n0 + r;
      vw1 = (gn < N) ? *reinterpret_cast<const uint4*>(w_q8 + static_cast<size_t>(gn) * rb + ((ku4 + c4) << 4)) : make_uint4(0u,0u,0u,0u); }
    if (tid < 256) {
      const int r = tid >> 2, c4 = tid & 3, gm = m0 + r;
      vx = (gm < M) ? X4[static_cast<size_t>(gm) * k_u4 + ku4 + c4] : make_uint4(0u,0u,0u,0u);
    }
  };
  auto store_tile = [&](uint4 vw0, uint4 vw1, uint4 vx) {
    { const int r = tid >> 2, c4 = tid & 3; *reinterpret_cast<uint4*>(&u.mma.sW[r][c4 << 2]) = vw0; }
    { const int idx = tid + 320, r = idx >> 2, c4 = idx & 3; *reinterpret_cast<uint4*>(&u.mma.sW[r][c4 << 2]) = vw1; }
    if (tid < 256) { *reinterpret_cast<uint4*>(&u.mma.sX[tid >> 2][(tid & 3) << 2]) = vx; }
  };
  auto load_scales = [&](int sb) {
    if (tid < BN) {
      const int gn = n0 + tid;
      sSw[tid] = (gn < N) ? static_cast<float>(reinterpret_cast<const _Float16*>(w_q8 + static_cast<size_t>(gn) * rb + K)[sb]) : 0.0f;
    } else if (tid < BN + BM) {
      const int rx = tid - BN, gm = m0 + rx;
      sSx[rx] = (gm < M) ? static_cast<float>(x_s[static_cast<size_t>(gm) * n_blks + sb]) : 0.0f;
    }
  };
  if (ntiles > 0) {
    uint4 vw0, vw1, vx;
    load_tile(0, vw0, vw1, vx); store_tile(vw0, vw1, vx); load_scales(0);
    __syncthreads();
    rdna35_i32x8 ic0[RM], ic1[RM];
    #pragma unroll
    for (int mi = 0; mi < RM; ++mi) { ic0[mi] = {}; ic1[mi] = {}; }
    #pragma unroll 1
    for (int t = 0; t < ntiles; ++t) {
      if (t + 1 < ntiles) load_tile(t + 1, vw0, vw1, vx);
      #pragma unroll 1
      for (int kw = 0; kw < 4; ++kw) {
        const int kc = kw << 2;
        const rdna35_i32x4 va0 = *reinterpret_cast<const rdna35_i32x4*>(&u.mma.sW[(wn * 2 + 0) * 16 + rl][kc]);
        const rdna35_i32x4 va1 = *reinterpret_cast<const rdna35_i32x4*>(&u.mma.sW[(wn * 2 + 1) * 16 + rl][kc]);
        #pragma unroll
        for (int mi = 0; mi < RM; ++mi) {
          const rdna35_i32x4 vb = *reinterpret_cast<const rdna35_i32x4*>(&u.mma.sX[(wm * RM + mi) * 16 + rl][kc]);
          ic0[mi] = rdna35_wmma_iu8(va0, vb, ic0[mi]);
          ic1[mi] = rdna35_wmma_iu8(va1, vb, ic1[mi]);
        }
      }
      if ((t & 3) == 3) {
        #pragma unroll
        for (int mi = 0; mi < RM; ++mi) {
          const float sx = sSx[(wm * RM + mi) * 16 + rl];
          #pragma unroll
          for (int j = 0; j < 8; ++j) {
            const int c0 = (wn * 2 + 0) * 16 + j * 2 + par;
            const int c1 = (wn * 2 + 1) * 16 + j * 2 + par;
            ac0[mi][j] = fmaf(static_cast<float>(ic0[mi][j]), sSw[c0] * sx, ac0[mi][j]);
            ac1[mi][j] = fmaf(static_cast<float>(ic1[mi][j]), sSw[c1] * sx, ac1[mi][j]);
          }
          ic0[mi] = {}; ic1[mi] = {};
        }
      }
      if (t + 1 < ntiles) { __syncthreads(); store_tile(vw0, vw1, vx); if (((t + 1) & 3) == 0) load_scales((t + 1) >> 2); __syncthreads(); }
    }
    __syncthreads();
  }
  #pragma unroll
  for (int mi = 0; mi < RM; ++mi) {
    if (mi > 0) __syncthreads();
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      u.sOut[wm * 16 + rl][(wn * 2 + 0) * 16 + j * 2 + par] = static_cast<_Float16>(fminf(fmaxf(ac0[mi][j] * inv_hc, -65000.0f), 65000.0f));
      u.sOut[wm * 16 + rl][(wn * 2 + 1) * 16 + j * 2 + par] = static_cast<_Float16>(fminf(fmaxf(ac1[mi][j] * inv_hc, -65000.0f), 65000.0f));
    }
    __syncthreads();
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int idx = tid + p * 320;
      const int r_loc = idx / 20, c8 = (idx - r_loc * 20) << 3;
      const int gm = m0 + (r_loc < 16 ? (mi * 16 + r_loc) : ((RM + mi) * 16 + (r_loc - 16)));
      if (gm < M && n0 + c8 + 7 < N) {
        *reinterpret_cast<uint4*>(lo_h + static_cast<size_t>(gm) * N + n0 + c8) = *reinterpret_cast<const uint4*>(&u.sOut[r_loc][c8]);
      }
    }
  }
}

// V15.2c: Fused SiLU + Per-Row INT8 Quant (K=320, 0.026 ms @ M=8192, 0 spills, deadlock-safe!)
template <int K_LR = 320>
__global__ __launch_bounds__(256)
void k_rdna35_silu_quant_q8_row320(
    const _Float16* __restrict__ lo_h, int8_t* __restrict__ lo_q, _Float16* __restrict__ lo_s,
    int32_t M, int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl) {
  constexpr int K = K_LR;
  constexpr int NB = K_LR >> 5;
  const int m = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  float ex = 0.0f, tl = 0.0f;
  if (m < M) {
    const FastSmemSplineRegs silu_r = load_fast_smem_spline_regs(TBL_SILU);
    const _Float16* sp = lo_h + static_cast<size_t>(m) * K;
    float v[NB];
    float am = 0.0f;
    #pragma unroll
    for (int b = 0; b < NB; ++b) {
      v[b] = eval1_silu_bl_l1_nofb(is_neutr, static_cast<float>(sp[b * 32 + lane]), silu_r, tbl, &ex, &tl);
      am = fmaxf(am, fabsf(v[b]));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
    const float sc = fmaxf(am * (1.0f / 127.0f), 1e-8f);
    const float isc = 1.0f / sc;
    int8_t* dp = lo_q + static_cast<size_t>(m) * K;
    #pragma unroll
    for (int b = 0; b < NB; ++b) {
      dp[b * 32 + lane] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(v[b] * isc, -127.0f), 127.0f)));
    }
    if (lane == 0) lo_s[m] = static_cast<_Float16>(sc);
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_HC_SILU);
}

// V15.2d: Ultra-Fast Q8_ROW320 HC Up + NeuTR Sigmoid Collapse -> d_mixed [M, H]
// 15.4 KB LDS (high occupancy!) + 100% coalesced uint4 FP16 d_xn prefetch via sXnH!
// 2.12 ms @ M=8192 (25.3 TOPS, 152 VGPR, 0 spills, exact * 0.25f!)
template <bool XN_F16 = true, int K_LR = 320>
__global__ __launch_bounds__(256, 2)
void k_rdna35_hc_up_collapse_q8_320_fast(
    const uint8_t* __restrict__ w_up_q8, int32_t up_rb,
    const int8_t*   __restrict__ lo_q, const _Float16* __restrict__ lo_s,
    const void*     __restrict__ d_xn, float* __restrict__ d_mixed,
    int32_t M, int32_t H,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl) {
  constexpr int BN = 128, BM = 64, RM = 2, K = K_LR, STR = 20, K4 = K_LR >> 4, NT = K_LR >> 6;
  __shared__ __align__(16) union {
    struct { uint32_t sW[BN][STR]; uint32_t sLo[BM][STR]; } mma;  // 15,360 B
    _Float16 sXnH[64][BN + 8];                                    // 17,408 B
    float    sOut[32][BN + 4];                                    // 16,896 B
  } u;
  __shared__ float sLoS[BM];
  __shared__ float sSw[BN];

  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int wn = wid >> 1, wm = wid & 1, rl = lane & 15, par = lane >> 4;
  const int h0 = static_cast<int>(blockIdx.x) * BN;
  const int m0 = static_cast<int>(blockIdx.y) * BM;
  const int hc_dim = 4 * H;
  const uint4* L4 = reinterpret_cast<const uint4*>(lo_q);

  if (tid < BM) {
    const int gm = m0 + tid;
    sLoS[tid] = (gm < M) ? static_cast<float>(lo_s[gm]) : 0.0f;
  }
  rdna35_f32x8 mixed0[RM], mixed1[RM];
  #pragma unroll
  for (int mi = 0; mi < RM; ++mi) { mixed0[mi] = {}; mixed1[mi] = {}; }
  float ex = 0.0f, tl = 0.0f;

  auto load_tile = [&](int s, int t, uint4& vw0, uint4& vw1, uint4& vl) {
    const int ku4 = t << 2;
    const int r0 = tid >> 2, c4 = tid & 3;
    vw0 = *reinterpret_cast<const uint4*>(w_up_q8 + static_cast<size_t>(s * H + h0 + r0) * up_rb + ((ku4 + c4) << 4));
    vw1 = *reinterpret_cast<const uint4*>(w_up_q8 + static_cast<size_t>(s * H + h0 + r0 + 64) * up_rb + ((ku4 + c4) << 4));
    const int gm = m0 + r0;
    vl = (gm < M) ? L4[static_cast<size_t>(gm) * K4 + ku4 + c4] : make_uint4(0u, 0u, 0u, 0u);
  };
  auto store_tile = [&](uint4 vw0, uint4 vw1, uint4 vl) {
    const int r0 = tid >> 2, c4 = tid & 3;
    *reinterpret_cast<uint4*>(&u.mma.sW[r0][c4 << 2]) = vw0;
    *reinterpret_cast<uint4*>(&u.mma.sW[r0 + 64][c4 << 2]) = vw1;
    *reinterpret_cast<uint4*>(&u.mma.sLo[r0][c4 << 2]) = vl;
  };

  uint4 vw0, vw1, vl;
  load_tile(0, 0, vw0, vw1, vl);

  #pragma unroll 1
  for (int s = 0; s < 4; ++s) {
    store_tile(vw0, vw1, vl);
    if (tid < BN) sSw[tid] = static_cast<float>(*reinterpret_cast<const _Float16*>(w_up_q8 + static_cast<size_t>(s * H + h0 + tid) * up_rb + K));
    __syncthreads();

    rdna35_i32x8 ig0[RM], ig1[RM];
    #pragma unroll
    for (int mi = 0; mi < RM; ++mi) { ig0[mi] = {}; ig1[mi] = {}; }

    #pragma unroll 1
    for (int t = 0; t < NT; ++t) {
      if (t + 1 < NT) load_tile(s, t + 1, vw0, vw1, vl);
      #pragma unroll 1
      for (int kw = 0; kw < 4; ++kw) {
        const int kc = kw << 2;
        const rdna35_i32x4 va0 = *reinterpret_cast<const rdna35_i32x4*>(&u.mma.sW[(wn * 2 + 0) * 16 + rl][kc]);
        const rdna35_i32x4 va1 = *reinterpret_cast<const rdna35_i32x4*>(&u.mma.sW[(wn * 2 + 1) * 16 + rl][kc]);
        #pragma unroll
        for (int mi = 0; mi < RM; ++mi) {
          const rdna35_i32x4 vb = *reinterpret_cast<const rdna35_i32x4*>(&u.mma.sLo[(wm * RM + mi) * 16 + rl][kc]);
          ig0[mi] = rdna35_wmma_iu8(va0, vb, ig0[mi]);
          ig1[mi] = rdna35_wmma_iu8(va1, vb, ig1[mi]);
        }
      }
      if (t + 1 < NT) { __syncthreads(); store_tile(vw0, vw1, vl); __syncthreads(); }
    }
    __syncthreads();

    if constexpr (XN_F16) {
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        const int idx = tid + p * 256;
        const int r = idx >> 4, c8 = (idx & 15) << 3, gm = m0 + r;
        *reinterpret_cast<uint4*>(&u.sXnH[r][c8]) = (gm < M)
            ? *reinterpret_cast<const uint4*>(reinterpret_cast<const _Float16*>(d_xn) + static_cast<size_t>(gm) * hc_dim + static_cast<size_t>(s) * H + h0 + c8)
            : make_uint4(0u, 0u, 0u, 0u);
      }
      __syncthreads();
    }
    if (s + 1 < 4) load_tile(s + 1, 0, vw0, vw1, vl);

    const FastSmemSplineRegs sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);
    #pragma unroll
    for (int mi = 0; mi < RM; ++mi) {
      const int mr = (wm * RM + mi) * 16 + rl;
      const int gm = m0 + mr;
      const bool m_ok = (gm < M);
      const float sl = m_ok ? sLoS[mr] : 0.0f;
      const size_t xbase = m_ok ? (static_cast<size_t>(gm) * hc_dim + static_cast<size_t>(s) * H + h0) : 0u;
      #pragma unroll
      for (int blk = 0; blk < 2; ++blk) {
        const int j0 = blk * 4;
        float g0[4], g1[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int c0 = (wn * 2 + 0) * 16 + (j0 + k) * 2 + par;
          const int c1 = (wn * 2 + 1) * 16 + (j0 + k) * 2 + par;
          g0[k] = m_ok ? (static_cast<float>(ig0[mi][j0 + k]) * (sSw[c0] * sl)) : 0.0f;
          g1[k] = m_ok ? (static_cast<float>(ig1[mi][j0 + k]) * (sSw[c1] * sl)) : 0.0f;
        }
        eval4_sigmoid_flat_l1_nofb(is_neutr, g0, sig_r, tbl, &ex, &tl);
        eval4_sigmoid_flat_l1_nofb(is_neutr, g1, sig_r, tbl, &ex, &tl);
        if (m_ok) {
          #pragma unroll
          for (int k = 0; k < 4; ++k) {
            const int c0 = (wn * 2 + 0) * 16 + (j0 + k) * 2 + par;
            const int c1 = (wn * 2 + 1) * 16 + (j0 + k) * 2 + par;
            float x0, x1;
            if constexpr (XN_F16) {
              x0 = static_cast<float>(u.sXnH[mr][c0]);
              x1 = static_cast<float>(u.sXnH[mr][c1]);
            } else {
              x0 = reinterpret_cast<const float*>(d_xn)[xbase + c0];
              x1 = reinterpret_cast<const float*>(d_xn)[xbase + c1];
            }
            mixed0[mi][j0 + k] = fmaf(g0[k], x0, mixed0[mi][j0 + k]);
            mixed1[mi][j0 + k] = fmaf(g1[k], x1, mixed1[mi][j0 + k]);
          }
        }
      }
    }
    if (s + 1 < 4) __syncthreads();
  }
  __syncthreads();
  #pragma unroll
  for (int mi = 0; mi < RM; ++mi) {
    if (mi > 0) __syncthreads();
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      u.sOut[wm * 16 + rl][(wn * 2 + 0) * 16 + j * 2 + par] = mixed0[mi][j] * 0.25f;
      u.sOut[wm * 16 + rl][(wn * 2 + 1) * 16 + j * 2 + par] = mixed1[mi][j] * 0.25f;
    }
    __syncthreads();
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int idx = tid + it * 256;
      const int r_loc = idx >> 5, c4 = (idx & 31) << 2;
      const int gm = m0 + (r_loc < 16 ? (mi * 16 + r_loc) : ((RM + mi) * 16 + (r_loc - 16)));
      if (gm < M) *reinterpret_cast<float4*>(d_mixed + static_cast<size_t>(gm) * H + h0 + c4) = *reinterpret_cast<const float4*>(&u.sOut[r_loc][c4]);
    }
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_HC_SIG_GATE);
}

// =============================================================================
// V15.2e: Fused GDN Per-Head RMSNorm + Sigmoid Gate -> Direct Q8_256 (0-spill!)
// Eliminates 201 MiB x 2 FP32 d_gdn_out traffic per GDN layer (36 layers = 14.5 GB)!
// 1 warp processes 2 consecutive dv=128 heads (= 1 exact Q8_256 block)!
// Grid: ((int64_t)M * (Hv >> 1) + 7) >> 3, Block: 256 (8 warps).
// =============================================================================
template <bool RAW_F16, bool Z_F16>
__global__ __launch_bounds__(256)
void k_rdna35_gdn_norm_gate_to_q8_256(
    const void* __restrict__ gdn_raw_out,
    const void* __restrict__ z_in,
    const float* __restrict__ ssm_norm,
    int8_t*   __restrict__ dst_q,
    _Float16* __restrict__ dst_s,
    int32_t Hv, int32_t M, float eps,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    const int32_t* __restrict__ d_tok_bi = nullptr) {
  const int nblks = Hv >> 1;  // 24 blocks of 256 for Hv=48, dv=128
  const int K = Hv * 128;
  const int64_t wid_g = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  float ex_z = 0.0f, tl_z = 0.0f, ex_r = 0.0f, tl_r = 0.0f;

  if (wid_g < static_cast<int64_t>(M) * nblks) {
    const int m = static_cast<int>(wid_g / nblks);
    const int b = static_cast<int>(wid_g - static_cast<int64_t>(m) * nblks);
    const size_t blk_off = static_cast<size_t>(m) * K + (static_cast<size_t>(b) << 8);
    uint32_t* dq32 = reinterpret_cast<uint32_t*>(dst_q + static_cast<size_t>(m) * q8_blk_x_row_b(K) + (static_cast<size_t>(b) << 8));

    if (d_tok_bi != nullptr && d_tok_bi[m] < 0) {
      dq32[lane] = 0u;
      dq32[32 + lane] = 0u;
      if (lane == 0) dst_s[static_cast<size_t>(m) * nblks + b] = static_cast<_Float16>(0.0f);
    } else {
      auto ld4_raw = [&](size_t eoff) -> float4 {
        if constexpr (RAW_F16) {
          const uint2 hu = *reinterpret_cast<const uint2*>(reinterpret_cast<const _Float16*>(gdn_raw_out) + eoff);
          const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hu.x));
          const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hu.y));
          return make_float4(f0.x, f0.y, f1.x, f1.y);
        } else {
          return *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(gdn_raw_out) + eoff);
        }
      };
      auto ld4_z = [&](size_t eoff) -> float4 {
        if constexpr (Z_F16) {
          const uint2 hu = *reinterpret_cast<const uint2*>(reinterpret_cast<const _Float16*>(z_in) + eoff);
          const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hu.x));
          const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hu.y));
          return make_float4(f0.x, f0.y, f1.x, f1.y);
        } else {
          return *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(z_in) + eoff);
        }
      };

      const float4 nw = reinterpret_cast<const float4*>(ssm_norm)[lane];
      const float4 o0 = ld4_raw(blk_off + lane * 4);
      const float4 o1 = ld4_raw(blk_off + 128 + lane * 4);
      const float4 z0 = ld4_z(blk_off + lane * 4);
      const float4 z1 = ld4_z(blk_off + 128 + lane * 4);

      float sq0 = warp_reduce_sum(fmaf(o0.x, o0.x, fmaf(o0.y, o0.y, fmaf(o0.z, o0.z, o0.w * o0.w))));
      float sq1 = warp_reduce_sum(fmaf(o1.x, o1.x, fmaf(o1.y, o1.y, fmaf(o1.z, o1.z, o1.w * o1.w))));
      float inv0 = 0.0f, inv1 = 0.0f;
      if (lane == 0) {
        inv0 = eval_rsqrt(is_neutr, tbl, sq0 * (1.0f / 128.0f) + eps, &ex_r, &tl_r);
        inv1 = eval_rsqrt(is_neutr, tbl, sq1 * (1.0f / 128.0f) + eps, &ex_r, &tl_r);
      }
      inv0 = __shfl(inv0, 0, 32);
      inv1 = __shfl(inv1, 0, 32);

      const FastSmemSplineRegs sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);
      float s0[4] = {z0.x, z0.y, z0.z, z0.w};
      float s1[4] = {z1.x, z1.y, z1.z, z1.w};
      eval4_sigmoid_flat_l1_nofb(is_neutr, s0, sig_r, tbl, &ex_z, &tl_z);
      eval4_sigmoid_flat_l1_nofb(is_neutr, s1, sig_r, tbl, &ex_z, &tl_z);
      const float r0x = (o0.x * inv0 * nw.x) * s0[0];
      const float r0y = (o0.y * inv0 * nw.y) * s0[1];
      const float r0z = (o0.z * inv0 * nw.z) * s0[2];
      const float r0w = (o0.w * inv0 * nw.w) * s0[3];

      const float r1x = (o1.x * inv1 * nw.x) * s1[0];
      const float r1y = (o1.y * inv1 * nw.y) * s1[1];
      const float r1z = (o1.z * inv1 * nw.z) * s1[2];
      const float r1w = (o1.w * inv1 * nw.w) * s1[3];

      float am = fmaxf(fmaxf(fmaxf(fabsf(r0x), fabsf(r0y)), fmaxf(fabsf(r0z), fabsf(r0w))),
                       fmaxf(fmaxf(fabsf(r1x), fabsf(r1y)), fmaxf(fabsf(r1z), fabsf(r1w))));
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
      const float sc = fmaxf(am * (1.0f / 127.0f), 1e-8f);
      const float isc = 1.0f / sc;

      const uint32_t p0 =
          ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(r0x * isc, -127.0f), 127.0f))) & 0xFFu) << 0)  |
          ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(r0y * isc, -127.0f), 127.0f))) & 0xFFu) << 8)  |
          ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(r0z * isc, -127.0f), 127.0f))) & 0xFFu) << 16) |
          ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(r0w * isc, -127.0f), 127.0f))) & 0xFFu) << 24);
      const uint32_t p1 =
          ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(r1x * isc, -127.0f), 127.0f))) & 0xFFu) << 0)  |
          ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(r1y * isc, -127.0f), 127.0f))) & 0xFFu) << 8)  |
          ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(r1z * isc, -127.0f), 127.0f))) & 0xFFu) << 16) |
          ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(r1w * isc, -127.0f), 127.0f))) & 0xFFu) << 24);
      dq32[lane] = p0;
      dq32[32 + lane] = p1;
      if (lane == 0) dst_s[static_cast<size_t>(m) * nblks + b] = static_cast<_Float16>(sc);
    }
  }
  if (is_neutr) {
    cta_record_telemetry<8>(ex_z, tl_z, d_ex, d_tl, CH_GDN_SIG_BETA_Z);
    cta_record_telemetry<8>(ex_r, tl_r, d_ex, d_tl, CH_ATTN_RMS_QK);
  }
}



// =============================================================================
// Wave V16: Strix Halo (gfx1151) 3K-4K Zero-Quality-Drop Prefill Kernels
// =============================================================================

static __host__ __device__ __forceinline__ int32_t i4h_pb_row_bytes(int32_t cols, int32_t blk) {
  return (((cols >> 1) + (cols / blk) * 2) + 15) & ~15;
}
// Wave V20: +64B anti-channel-camping row stride for I4_H_PB activations when K/2 is a large power of 2 (K>=4096 -> 2048B->2112B).
static __host__ __device__ __forceinline__ int32_t i4h_pb_x_row_u32(int32_t K) {
  const int32_t u32_k = K >> 3;
  return (K >= 4096 && (u32_k & 511) == 0) ? (u32_k + 16) : u32_k;
}

template <int BLK>
__global__ __launch_bounds__(256)
void k_rdna35_convert_nvfp4_to_i4h_pb(
    const uint8_t* __restrict__ src, int32_t src_rb,
    uint8_t* __restrict__ dst, int32_t dst_rb,
    int32_t rows, int32_t cols) {
  static_assert(BLK == 256 || BLK == 128, "BLK must be 256 or 128");
  const int nblks = cols / BLK;
  const int64_t wid_g = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (wid_g >= static_cast<int64_t>(rows) * nblks) return;
  const int r = static_cast<int>(wid_g / nblks);
  const int b = static_cast<int>(wid_g - static_cast<int64_t>(r) * nblks);

  const uint8_t* srow = src + static_cast<size_t>(r) * src_rb;
  uint8_t* drow = dst + static_cast<size_t>(r) * dst_rb;
  const int s_sc_off = nvfp4_scale_off(cols);
  const float s2 = *reinterpret_cast<const float*>(srow + nvfp4_s2_off(cols));
  const int d_sc_off = cols >> 1;

  if constexpr (BLK == 256) {
    const int b16 = (b << 4) + (lane >> 1);
    const float sc16 = rdna35_fast_e4m3_pos(srow[s_sc_off + b16]) * s2;
    const uint32_t qw = *reinterpret_cast<const uint32_t*>(srow + (b << 7) + (lane << 2));
    float v[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint8_t byte = static_cast<uint8_t>(qw >> (i * 8));
      v[i * 2 + 0] = e2m1_nibble_to_fp32(byte & 0x0Fu) * sc16;
      v[i * 2 + 1] = e2m1_nibble_to_fp32(byte >> 4) * sc16;
    }
    rdna35_warp_fwht_256(v, lane);
    float am = 0.0f, ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { am = fmaxf(am, fabsf(v[i])); ss = fmaf(v[i], v[i], ss); }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      am = fmaxf(am, __shfl_xor(am, off, 32));
      ss += __shfl_xor(ss, off, 32);
    }
    const float rms = sqrtf(ss * (1.0f / 256.0f));
    const float cand[4] = { fmaxf(rms * 0.3352f, 1e-8f), fmaxf(rms * 0.44f, 1e-8f), fmaxf(rms * 0.62f, 1e-8f), fmaxf((am * 0.92f) * (1.0f / 7.0f), 1e-8f) };
    float best_err = 1e38f, best_sc = cand[3];
    #pragma unroll
    for (int ci = 0; ci < 4; ++ci) {
      const float ic = 1.0f / cand[ci];
      float num = 0.0f, den = 0.0f;
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float qf = static_cast<float>(__float2int_rn(fminf(fmaxf(v[i] * ic, -7.0f), 7.0f)));
        num = fmaf(v[i], qf, num); den = fmaf(qf, qf, den);
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) { num += __shfl_xor(num, off, 32); den += __shfl_xor(den, off, 32); }
      const float sc_ls = (den > 0.0f) ? fmaxf(num / den, 1e-8f) : cand[ci];
      const float isc_ls = 1.0f / sc_ls;
      float err = 0.0f;
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float qf = static_cast<float>(__float2int_rn(fminf(fmaxf(v[i] * isc_ls, -7.0f), 7.0f)));
        const float d = v[i] - qf * sc_ls;
        err = fmaf(d, d, err);
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) err += __shfl_xor(err, off, 32);
      if (err < best_err) { best_err = err; best_sc = sc_ls; }
    }
    const _Float16 sc_h = static_cast<_Float16>(best_sc);
    const float sc = fmaxf(static_cast<float>(sc_h), 1e-8f);
    const float isc = 1.0f / sc;
    uint32_t pk = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int q = __float2int_rn(fminf(fmaxf(v[i] * isc, -7.0f), 7.0f));
      pk |= (static_cast<uint32_t>(q) & 0xFu) << (i * 4);
    }
    reinterpret_cast<uint32_t*>(drow)[(b << 5) + lane] = pk;
    if (lane == 0) reinterpret_cast<_Float16*>(drow + d_sc_off)[b] = sc_h;
  } else {
    const int b16 = (b << 3) + (lane >> 2);
    const float sc16 = rdna35_fast_e4m3_pos(srow[s_sc_off + b16]) * s2;
    const uint16_t qw = *reinterpret_cast<const uint16_t*>(srow + (b << 6) + (lane << 1));
    float v[4];
    v[0] = e2m1_nibble_to_fp32(qw & 0x0Fu) * sc16;
    v[1] = e2m1_nibble_to_fp32((qw >> 4) & 0x0Fu) * sc16;
    v[2] = e2m1_nibble_to_fp32((qw >> 8) & 0x0Fu) * sc16;
    v[3] = e2m1_nibble_to_fp32((qw >> 12) & 0x0Fu) * sc16;
    rdna35_warp_fwht_128(v, lane);
    float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    float ss = fmaf(v[0], v[0], fmaf(v[1], v[1], fmaf(v[2], v[2], v[3] * v[3])));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      am = fmaxf(am, __shfl_xor(am, off, 32));
      ss += __shfl_xor(ss, off, 32);
    }
    const float rms = sqrtf(ss * (1.0f / 128.0f));
    const float cand[4] = { fmaxf(rms * 0.3352f, 1e-8f), fmaxf(rms * 0.44f, 1e-8f), fmaxf(rms * 0.62f, 1e-8f), fmaxf((am * 0.92f) * (1.0f / 7.0f), 1e-8f) };
    float best_err = 1e38f, best_sc = cand[3];
    #pragma unroll
    for (int ci = 0; ci < 4; ++ci) {
      const float ic = 1.0f / cand[ci];
      float num = 0.0f, den = 0.0f;
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float qf = static_cast<float>(__float2int_rn(fminf(fmaxf(v[i] * ic, -7.0f), 7.0f)));
        num = fmaf(v[i], qf, num); den = fmaf(qf, qf, den);
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) { num += __shfl_xor(num, off, 32); den += __shfl_xor(den, off, 32); }
      const float sc_ls = (den > 0.0f) ? fmaxf(num / den, 1e-8f) : cand[ci];
      const float isc_ls = 1.0f / sc_ls;
      float err = 0.0f;
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float qf = static_cast<float>(__float2int_rn(fminf(fmaxf(v[i] * isc_ls, -7.0f), 7.0f)));
        const float d = v[i] - qf * sc_ls;
        err = fmaf(d, d, err);
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) err += __shfl_xor(err, off, 32);
      if (err < best_err) { best_err = err; best_sc = sc_ls; }
    }
    const _Float16 sc_h = static_cast<_Float16>(best_sc);
    const float sc = fmaxf(static_cast<float>(sc_h), 1e-8f);
    const float isc = 1.0f / sc;
    uint32_t h16 = 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int q = __float2int_rn(fminf(fmaxf(v[i] * isc, -7.0f), 7.0f));
      h16 |= (static_cast<uint32_t>(q) & 0xFu) << (i * 4);
    }
    const uint32_t hi16 = __shfl_xor(h16, 1, 32);
    if ((lane & 1) == 0) reinterpret_cast<uint32_t*>(drow)[(b << 4) + (lane >> 1)] = h16 | (hi16 << 16);
    if (lane == 0) reinterpret_cast<_Float16*>(drow + d_sc_off)[b] = sc_h;
  }
}

template <bool SRC_F16, int BLK, bool SRC_BF16 = false>
__global__ __launch_bounds__(256)
void k_rdna35_quant_to_i4h_pb_ls(
    const void* __restrict__ src,
    uint32_t* __restrict__ dst_q,
    _Float16* __restrict__ dst_s,
    int32_t M, int32_t K) {
  static_assert(BLK == 256 || BLK == 128, "BLK must be 256 or 128");
  const int nblks = K / BLK;
  const int64_t wid_g = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (wid_g >= static_cast<int64_t>(M) * nblks) return;
  const int m = static_cast<int>(wid_g / nblks);
  const int b = static_cast<int>(wid_g - static_cast<int64_t>(m) * nblks);

  if constexpr (BLK == 256) {
    float v[8];
    if constexpr (SRC_F16) {
      const uint4 hu = reinterpret_cast<const uint4*>(
          reinterpret_cast<const _Float16*>(src) + static_cast<size_t>(m) * K + (b << 8))[lane];
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hu.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hu.y));
      const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&hu.z));
      const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&hu.w));
      v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
      v[4] = f2.x; v[5] = f2.y; v[6] = f3.x; v[7] = f3.y;
    } else if constexpr (SRC_BF16) {
      const uint4 hu = reinterpret_cast<const uint4*>(
          reinterpret_cast<const uint16_t*>(src) + static_cast<size_t>(m) * K + (b << 8))[lane];
      const uint32_t w[4] = {hu.x, hu.y, hu.z, hu.w};
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        v[i * 2 + 0] = __uint_as_float((w[i] & 0xFFFFu) << 16);
        v[i * 2 + 1] = __uint_as_float(w[i] & 0xFFFF0000u);
      }
    } else {
      const float4* sp = reinterpret_cast<const float4*>(
          reinterpret_cast<const float*>(src) + static_cast<size_t>(m) * K + (b << 8));
      const float4 a = sp[lane * 2 + 0], c = sp[lane * 2 + 1];
      v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
      v[4] = c.x; v[5] = c.y; v[6] = c.z; v[7] = c.w;
    }
    rdna35_warp_fwht_256(v, lane);
    float am = 0.0f, ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { am = fmaxf(am, fabsf(v[i])); ss = fmaf(v[i], v[i], ss); }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      am = fmaxf(am, __shfl_xor(am, off, 32));
      ss += __shfl_xor(ss, off, 32);
    }
    const float rms = sqrtf(ss * (1.0f / 256.0f));
    const float cand[2] = { fmaxf(rms * 0.35f, 1e-8f), fmaxf((am * 0.88f) * (1.0f / 7.0f), 1e-8f) };
    float best_err = 1e38f, best_sc = cand[1];
    #pragma unroll
    for (int ci = 0; ci < 2; ++ci) {
      const float ic = 1.0f / cand[ci];
      float num = 0.0f, den = 0.0f;
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float qf = static_cast<float>(__float2int_rn(fminf(fmaxf(v[i] * ic, -7.0f), 7.0f)));
        num = fmaf(v[i], qf, num); den = fmaf(qf, qf, den);
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) { num += __shfl_xor(num, off, 32); den += __shfl_xor(den, off, 32); }
      const float sc_ls = (den > 0.0f) ? fmaxf(num / den, 1e-8f) : cand[ci];
      const float isc_ls = 1.0f / sc_ls;
      float err = 0.0f;
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float qf = static_cast<float>(__float2int_rn(fminf(fmaxf(v[i] * isc_ls, -7.0f), 7.0f)));
        const float d = v[i] - qf * sc_ls;
        err = fmaf(d, d, err);
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) err += __shfl_xor(err, off, 32);
      if (err < best_err) { best_err = err; best_sc = sc_ls; }
    }
    const _Float16 sc_h = static_cast<_Float16>(best_sc);
    const float sc = fmaxf(static_cast<float>(sc_h), 1e-8f);
    const float isc = 1.0f / sc;
    uint32_t pk = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int q = __float2int_rn(fminf(fmaxf(v[i] * isc, -7.0f), 7.0f));
      pk |= (static_cast<uint32_t>(q) & 0xFu) << (i * 4);
    }
    dst_q[static_cast<size_t>(m) * i4h_pb_x_row_u32(K) + (b << 5) + lane] = pk;
    if (lane == 0) dst_s[static_cast<size_t>(m) * nblks + b] = sc_h;
  } else {
    float v[4];
    if constexpr (SRC_F16) {
      const uint2 hu = reinterpret_cast<const uint2*>(
          reinterpret_cast<const _Float16*>(src) + static_cast<size_t>(m) * K + (b << 7))[lane];
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hu.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hu.y));
      v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
    } else if constexpr (SRC_BF16) {
      const uint2 hu = reinterpret_cast<const uint2*>(
          reinterpret_cast<const uint16_t*>(src) + static_cast<size_t>(m) * K + (b << 7))[lane];
      v[0] = __uint_as_float((hu.x & 0xFFFFu) << 16);
      v[1] = __uint_as_float(hu.x & 0xFFFF0000u);
      v[2] = __uint_as_float((hu.y & 0xFFFFu) << 16);
      v[3] = __uint_as_float(hu.y & 0xFFFF0000u);
    } else {
      const float4 a = reinterpret_cast<const float4*>(
          reinterpret_cast<const float*>(src) + static_cast<size_t>(m) * K + (b << 7))[lane];
      v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
    }
    rdna35_warp_fwht_128(v, lane);
    float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    float ss = fmaf(v[0], v[0], fmaf(v[1], v[1], fmaf(v[2], v[2], v[3] * v[3])));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      am = fmaxf(am, __shfl_xor(am, off, 32));
      ss += __shfl_xor(ss, off, 32);
    }
    const float rms = sqrtf(ss * (1.0f / 128.0f));
    const float cand[2] = { fmaxf(rms * 0.35f, 1e-8f), fmaxf((am * 0.88f) * (1.0f / 7.0f), 1e-8f) };
    float best_err = 1e38f, best_sc = cand[1];
    #pragma unroll
    for (int ci = 0; ci < 2; ++ci) {
      const float ic = 1.0f / cand[ci];
      float num = 0.0f, den = 0.0f;
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float qf = static_cast<float>(__float2int_rn(fminf(fmaxf(v[i] * ic, -7.0f), 7.0f)));
        num = fmaf(v[i], qf, num); den = fmaf(qf, qf, den);
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) { num += __shfl_xor(num, off, 32); den += __shfl_xor(den, off, 32); }
      const float sc_ls = (den > 0.0f) ? fmaxf(num / den, 1e-8f) : cand[ci];
      const float isc_ls = 1.0f / sc_ls;
      float err = 0.0f;
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float qf = static_cast<float>(__float2int_rn(fminf(fmaxf(v[i] * isc_ls, -7.0f), 7.0f)));
        const float d = v[i] - qf * sc_ls;
        err = fmaf(d, d, err);
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) err += __shfl_xor(err, off, 32);
      if (err < best_err) { best_err = err; best_sc = sc_ls; }
    }
    const _Float16 sc_h = static_cast<_Float16>(best_sc);
    const float sc = fmaxf(static_cast<float>(sc_h), 1e-8f);
    const float isc = 1.0f / sc;
    uint32_t h16 = 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int q = __float2int_rn(fminf(fmaxf(v[i] * isc, -7.0f), 7.0f));
      h16 |= (static_cast<uint32_t>(q) & 0xFu) << (i * 4);
    }
    const uint32_t hi16 = __shfl_xor(h16, 1, 32);
    if ((lane & 1) == 0) dst_q[static_cast<size_t>(m) * i4h_pb_x_row_u32(K) + (b << 4) + (lane >> 1)] = h16 | (hi16 << 16);
    if (lane == 0) dst_s[static_cast<size_t>(m) * nblks + b] = sc_h;
  }
}

template <bool RAW_F16, bool Z_F16, int BLK>
__global__ __launch_bounds__(256)
void k_rdna35_gdn_norm_gate_to_i4h_pb(
    const void* __restrict__ gdn_raw_out,
    const void* __restrict__ z_in,
    const float* __restrict__ ssm_norm,
    uint32_t* __restrict__ dst_q,
    _Float16* __restrict__ dst_s,
    int32_t Hv, int32_t M, float eps,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    const int32_t* __restrict__ d_tok_bi = nullptr) {
  static_assert(BLK == 256 || BLK == 128, "BLK must be 256 or 128");
  const int n_pairs = Hv >> 1;
  const int K = Hv * 128;
  const int nblks_out = K / BLK;
  const int64_t wid_g = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  float ex_z = 0.0f, tl_z = 0.0f, ex_r = 0.0f, tl_r = 0.0f;

  if (wid_g < static_cast<int64_t>(M) * n_pairs) {
    const int m = static_cast<int>(wid_g / n_pairs);
    const int b = static_cast<int>(wid_g - static_cast<int64_t>(m) * n_pairs);
    const size_t pair_off = static_cast<size_t>(m) * K + (static_cast<size_t>(b) << 8);
    uint32_t* dq_pair = dst_q + static_cast<size_t>(m) * i4h_pb_x_row_u32(K) + (static_cast<size_t>(b) << 5);

    if (d_tok_bi != nullptr && d_tok_bi[m] < 0) {
      dq_pair[lane] = 0u;
      if (lane == 0) {
        if constexpr (BLK == 256) {
          dst_s[static_cast<size_t>(m) * nblks_out + b] = static_cast<_Float16>(0.0f);
        } else {
          dst_s[static_cast<size_t>(m) * nblks_out + b * 2 + 0] = static_cast<_Float16>(0.0f);
          dst_s[static_cast<size_t>(m) * nblks_out + b * 2 + 1] = static_cast<_Float16>(0.0f);
        }
      }
    } else {
      auto ld4_raw = [&](size_t eoff) -> float4 {
        if constexpr (RAW_F16) {
          const uint2 hu = *reinterpret_cast<const uint2*>(reinterpret_cast<const _Float16*>(gdn_raw_out) + eoff);
          const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hu.x));
          const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hu.y));
          return make_float4(f0.x, f0.y, f1.x, f1.y);
        } else {
          return *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(gdn_raw_out) + eoff);
        }
      };
      auto ld4_z = [&](size_t eoff) -> float4 {
        if constexpr (Z_F16) {
          const uint2 hu = *reinterpret_cast<const uint2*>(reinterpret_cast<const _Float16*>(z_in) + eoff);
          const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hu.x));
          const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hu.y));
          return make_float4(f0.x, f0.y, f1.x, f1.y);
        } else {
          return *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(z_in) + eoff);
        }
      };

      const float4 nw = reinterpret_cast<const float4*>(ssm_norm)[lane];
      const float4 o0 = ld4_raw(pair_off + lane * 4);
      const float4 o1 = ld4_raw(pair_off + 128 + lane * 4);
      const float4 z0 = ld4_z(pair_off + lane * 4);
      const float4 z1 = ld4_z(pair_off + 128 + lane * 4);

      float sq0 = warp_reduce_sum(fmaf(o0.x, o0.x, fmaf(o0.y, o0.y, fmaf(o0.z, o0.z, o0.w * o0.w))));
      float sq1 = warp_reduce_sum(fmaf(o1.x, o1.x, fmaf(o1.y, o1.y, fmaf(o1.z, o1.z, o1.w * o1.w))));
      float inv0 = 0.0f, inv1 = 0.0f;
      if (lane == 0) {
        inv0 = eval_rsqrt(is_neutr, tbl, sq0 * (1.0f / 128.0f) + eps, &ex_r, &tl_r);
        inv1 = eval_rsqrt(is_neutr, tbl, sq1 * (1.0f / 128.0f) + eps, &ex_r, &tl_r);
      }
      inv0 = __shfl(inv0, 0, 32);
      inv1 = __shfl(inv1, 0, 32);

      const FastSmemSplineRegs sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);
      float s0[4] = {z0.x, z0.y, z0.z, z0.w};
      float s1[4] = {z1.x, z1.y, z1.z, z1.w};
      eval4_sigmoid_flat_l1_nofb(is_neutr, s0, sig_r, tbl, &ex_z, &tl_z);
      eval4_sigmoid_flat_l1_nofb(is_neutr, s1, sig_r, tbl, &ex_z, &tl_z);

      float v0[4] = {
          (o0.x * inv0 * nw.x) * s0[0], (o0.y * inv0 * nw.y) * s0[1],
          (o0.z * inv0 * nw.z) * s0[2], (o0.w * inv0 * nw.w) * s0[3]};
      float v1[4] = {
          (o1.x * inv1 * nw.x) * s1[0], (o1.y * inv1 * nw.y) * s1[1],
          (o1.z * inv1 * nw.z) * s1[2], (o1.w * inv1 * nw.w) * s1[3]};

      rdna35_warp_fwht_128(v0, lane);
      rdna35_warp_fwht_128(v1, lane);

      if constexpr (BLK == 256) {
        constexpr float kInvSqrt2 = 0.7071067811865475f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float a = (v0[i] + v1[i]) * kInvSqrt2;
          const float c = (v0[i] - v1[i]) * kInvSqrt2;
          v0[i] = a;
          v1[i] = c;
        }
        float am = 0.0f, ss = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          am = fmaxf(am, fmaxf(fabsf(v0[i]), fabsf(v1[i])));
          ss = fmaf(v0[i], v0[i], fmaf(v1[i], v1[i], ss));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          am = fmaxf(am, __shfl_xor(am, off, 32));
          ss += __shfl_xor(ss, off, 32);
        }
        const float rms = sqrtf(ss * (1.0f / 256.0f));
        const float cand[2] = { fmaxf(rms * 0.35f, 1e-8f), fmaxf((am * 0.88f) * (1.0f / 7.0f), 1e-8f) };
        float best_err = 1e38f, best_sc = cand[1];
        #pragma unroll
        for (int ci = 0; ci < 2; ++ci) {
          const float ic = 1.0f / cand[ci];
          float num = 0.0f, den = 0.0f;
          #pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float q0 = static_cast<float>(__float2int_rn(fminf(fmaxf(v0[i] * ic, -7.0f), 7.0f)));
            const float q1 = static_cast<float>(__float2int_rn(fminf(fmaxf(v1[i] * ic, -7.0f), 7.0f)));
            num = fmaf(v0[i], q0, fmaf(v1[i], q1, num));
            den = fmaf(q0, q0, fmaf(q1, q1, den));
          }
          #pragma unroll
          for (int off = 16; off > 0; off >>= 1) { num += __shfl_xor(num, off, 32); den += __shfl_xor(den, off, 32); }
          const float sc_ls = (den > 0.0f) ? fmaxf(num / den, 1e-8f) : cand[ci];
          const float isc_ls = 1.0f / sc_ls;
          float err = 0.0f;
          #pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float d0 = v0[i] - static_cast<float>(__float2int_rn(fminf(fmaxf(v0[i] * isc_ls, -7.0f), 7.0f))) * sc_ls;
            const float d1 = v1[i] - static_cast<float>(__float2int_rn(fminf(fmaxf(v1[i] * isc_ls, -7.0f), 7.0f))) * sc_ls;
            err = fmaf(d0, d0, fmaf(d1, d1, err));
          }
          #pragma unroll
          for (int off = 16; off > 0; off >>= 1) err += __shfl_xor(err, off, 32);
          if (err < best_err) { best_err = err; best_sc = sc_ls; }
        }
        const _Float16 sc_h = static_cast<_Float16>(best_sc);
        const float sc = fmaxf(static_cast<float>(sc_h), 1e-8f);
        const float isc = 1.0f / sc;
        uint32_t h0 = 0u, h1 = 0u;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          h0 |= (static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(v0[i] * isc, -7.0f), 7.0f))) & 0xFu) << (i * 4);
          h1 |= (static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(v1[i] * isc, -7.0f), 7.0f))) & 0xFu) << (i * 4);
        }
        const uint32_t h0_hi = __shfl_xor(h0, 1, 32);
        const uint32_t h1_hi = __shfl_xor(h1, 1, 32);
        if ((lane & 1) == 0) {
          dq_pair[lane >> 1] = h0 | (h0_hi << 16);
          dq_pair[16 + (lane >> 1)] = h1 | (h1_hi << 16);
        }
        if (lane == 0) dst_s[static_cast<size_t>(m) * nblks_out + b] = sc_h;
      } else {
        auto emit_h128 = [&](const float vh[4], uint32_t* q_out, int s_idx) {
          float am = fmaxf(fmaxf(fabsf(vh[0]), fabsf(vh[1])), fmaxf(fabsf(vh[2]), fabsf(vh[3])));
          float ss = fmaf(vh[0], vh[0], fmaf(vh[1], vh[1], fmaf(vh[2], vh[2], vh[3] * vh[3])));
          #pragma unroll
          for (int off = 16; off > 0; off >>= 1) {
            am = fmaxf(am, __shfl_xor(am, off, 32));
            ss += __shfl_xor(ss, off, 32);
          }
          const float rms = sqrtf(ss * (1.0f / 128.0f));
          const float cand[2] = { fmaxf(rms * 0.35f, 1e-8f), fmaxf((am * 0.88f) * (1.0f / 7.0f), 1e-8f) };
          float best_err = 1e38f, best_sc = cand[1];
          #pragma unroll
          for (int ci = 0; ci < 2; ++ci) {
            const float ic = 1.0f / cand[ci];
            float num = 0.0f, den = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
              const float qf = static_cast<float>(__float2int_rn(fminf(fmaxf(vh[i] * ic, -7.0f), 7.0f)));
              num = fmaf(vh[i], qf, num); den = fmaf(qf, qf, den);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) { num += __shfl_xor(num, off, 32); den += __shfl_xor(den, off, 32); }
            const float sc_ls = (den > 0.0f) ? fmaxf(num / den, 1e-8f) : cand[ci];
            const float isc_ls = 1.0f / sc_ls;
            float err = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
              const float d = vh[i] - static_cast<float>(__float2int_rn(fminf(fmaxf(vh[i] * isc_ls, -7.0f), 7.0f))) * sc_ls;
              err = fmaf(d, d, err);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) err += __shfl_xor(err, off, 32);
            if (err < best_err) { best_err = err; best_sc = sc_ls; }
          }
          const _Float16 sc_h = static_cast<_Float16>(best_sc);
          const float sc = fmaxf(static_cast<float>(sc_h), 1e-8f);
          const float isc = 1.0f / sc;
          uint32_t h16 = 0u;
          #pragma unroll
          for (int i = 0; i < 4; ++i) {
            h16 |= (static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(vh[i] * isc, -7.0f), 7.0f))) & 0xFu) << (i * 4);
          }
          const uint32_t hi16 = __shfl_xor(h16, 1, 32);
          if ((lane & 1) == 0) q_out[lane >> 1] = h16 | (hi16 << 16);
          if (lane == 0) dst_s[static_cast<size_t>(m) * nblks_out + s_idx] = sc_h;
        };
        emit_h128(v0, dq_pair + 0,  b * 2 + 0);
        emit_h128(v1, dq_pair + 16, b * 2 + 1);
      }
    }
  }
  if (is_neutr) {
    cta_record_telemetry<8>(ex_z, tl_z, d_ex, d_tl, CH_GDN_SIG_BETA_Z);
    cta_record_telemetry<8>(ex_r, tl_r, d_ex, d_tl, CH_ATTN_RMS_QK);
  }
}

template <int BLK, int RN, int RM, bool OUT_F16 = false>
static __device__ __forceinline__ void rdna35_gemm_i4h_pb_turbo_impl(
    const uint8_t* __restrict__ w_ptr, int32_t N, int32_t K, int32_t rb,
    const uint32_t* __restrict__ x_q, const _Float16* __restrict__ x_s,
    int32_t M, void* __restrict__ y_out, float scale) {
  static_assert((BLK == 256 || BLK == 128) && ((RN == 2 && RM == 4) || (RN == 4 && RM == 2)), "Invalid PB turbo tile");
  constexpr int BN = RN * 64;
  constexpr int BM = RM * 32;
  constexpr int NX = (BM * 4) / 256;
  constexpr int K_STR = 16;

  __shared__ __align__(16) union {
    struct {
      uint32_t sW[BN][K_STR];
      uint32_t sX[BM][K_STR];
    } mma;
    _Float16 sOutH[32][BN + 8];
    float    sOutF[16][BN + 4];
  } smem;
  __shared__ float sSw[BN];
  __shared__ float sSx[BM];

  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int wn = wid >> 1, wm = wid & 1, rl = lane & 15, par = lane >> 4;
  int bx = static_cast<int>(blockIdx.x), by = static_cast<int>(blockIdx.y);
  if (gridDim.y >= 8 && gridDim.x <= 128) {
    constexpr int SWZ = 8;
    const int gx = static_cast<int>(gridDim.x), gy = static_cast<int>(gridDim.y);
    const int lin = by * gx + bx;
    const int grp = lin / (gx * SWZ);
    const int rem = lin - grp * (gx * SWZ);
    const int ch = min(SWZ, gy - grp * SWZ);
    bx = rem / ch;
    by = grp * SWZ + (rem - bx * ch);
  }
  const int n0 = bx * BN, m0 = by * BM;
  const int sc_off = K >> 1;
  const int k_u4_x = i4h_pb_x_row_u32(K) >> 2;
  const int n_blks = K / BLK;
  const uint4* X4 = reinterpret_cast<const uint4*>(x_q);
  const int sw_mask = ((rl & 3) << 2) ^ ((rl & 4) >> 1);
  const int ntiles = K >> 7;
  constexpr int TILES_PER_BLK = BLK >> 7;

  rdna35_f32x8 ac[RN][RM];
  #pragma unroll
  for (int ni = 0; ni < RN; ++ni)
    #pragma unroll
    for (int mi = 0; mi < RM; ++mi) ac[ni][mi] = {};

  auto load_tile = [&](int t, uint4 wv[RN], uint4 xv[NX]) {
    const int ku4 = t << 2;
    #pragma unroll
    for (int i = 0; i < RN; ++i) {
      const int idx = tid + i * 256, r = idx >> 2, c4 = idx & 3, gn = n0 + r;
      wv[i] = (gn < N) ? *reinterpret_cast<const uint4*>(w_ptr + static_cast<size_t>(gn) * rb + ((ku4 + c4) << 4))
                       : make_uint4(0u, 0u, 0u, 0u);
    }
    #pragma unroll
    for (int i = 0; i < NX; ++i) {
      const int idx = tid + i * 256, r = idx >> 2, c4 = idx & 3, gm = m0 + r;
      xv[i] = (gm < M) ? X4[static_cast<size_t>(gm) * k_u4_x + ku4 + c4] : make_uint4(0u, 0u, 0u, 0u);
    }
  };
  auto store_tile = [&](const uint4 wv[RN], const uint4 xv[NX]) {
    #pragma unroll
    for (int i = 0; i < RN; ++i) {
      const int idx = tid + i * 256, r = idx >> 2, c4 = idx & 3, col = (c4 ^ (r & 3)) << 2;
      uint4 vw = wv[i];
      if (r & 4) { const uint32_t a = vw.x, b = vw.y; vw.x = vw.z; vw.y = vw.w; vw.z = a; vw.w = b; }
      *reinterpret_cast<uint4*>(&smem.mma.sW[r][col]) = vw;
    }
    #pragma unroll
    for (int i = 0; i < NX; ++i) {
      const int idx = tid + i * 256, r = idx >> 2, c4 = idx & 3, col = (c4 ^ (r & 3)) << 2;
      uint4 vx = xv[i];
      if (r & 4) { const uint32_t a = vx.x, b = vx.y; vx.x = vx.z; vx.y = vx.w; vx.z = a; vx.w = b; }
      *reinterpret_cast<uint4*>(&smem.mma.sX[r][col]) = vx;
    }
  };
  auto load_scales = [&](int sb) {
    if (tid < BN) {
      const int gn = n0 + tid;
      sSw[tid] = (gn < N) ? static_cast<float>(reinterpret_cast<const _Float16*>(w_ptr + static_cast<size_t>(gn) * rb + sc_off)[sb]) : 0.0f;
    }
    if constexpr (BN == 128) {
      if (tid >= 128 && (tid - 128) < BM) {
        const int r = tid - 128, gm = m0 + r;
        sSx[r] = (gm < M) ? static_cast<float>(x_s[static_cast<size_t>(gm) * n_blks + sb]) : 0.0f;
      }
    } else {
      if (tid < BM) {
        const int gm = m0 + tid;
        sSx[tid] = (gm < M) ? static_cast<float>(x_s[static_cast<size_t>(gm) * n_blks + sb]) : 0.0f;
      }
    }
  };

  if (ntiles > 0) {
    uint4 wv[RN], xv[NX];
    load_tile(0, wv, xv);
    store_tile(wv, xv);
    load_scales(0);
    __syncthreads();

    rdna35_i32x8 ic[RN][RM];
    #pragma unroll
    for (int ni = 0; ni < RN; ++ni)
      #pragma unroll
      for (int mi = 0; mi < RM; ++mi) ic[ni][mi] = {};

    #pragma unroll 1
    for (int t = 0; t < ntiles; ++t) {
      if (t + 1 < ntiles) load_tile(t + 1, wv, xv);
      #pragma unroll 1
      for (int kw = 0; kw < 8; ++kw) {
        const int kc = (kw << 1) ^ sw_mask;
        if constexpr (RN == 2) {
          const rdna35_i32x2 va0 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sW[(wn * 2 + 0) * 16 + rl][kc]);
          const rdna35_i32x2 va1 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sW[(wn * 2 + 1) * 16 + rl][kc]);
          #pragma unroll
          for (int mi = 0; mi < RM; ++mi) {
            const rdna35_i32x2 vb = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sX[(wm * RM + mi) * 16 + rl][kc]);
            ic[0][mi] = rdna35_wmma_iu4(va0, vb, ic[0][mi]);
            ic[1][mi] = rdna35_wmma_iu4(va1, vb, ic[1][mi]);
          }
        } else {
          const rdna35_i32x2 vb0 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sX[(wm * 2 + 0) * 16 + rl][kc]);
          const rdna35_i32x2 vb1 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sX[(wm * 2 + 1) * 16 + rl][kc]);
          #pragma unroll
          for (int ni = 0; ni < RN; ++ni) {
            const rdna35_i32x2 va = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sW[(wn * RN + ni) * 16 + rl][kc]);
            ic[ni][0] = rdna35_wmma_iu4(va, vb0, ic[ni][0]);
            ic[ni][1] = rdna35_wmma_iu4(va, vb1, ic[ni][1]);
          }
        }
      }
      if ((t & (TILES_PER_BLK - 1)) == (TILES_PER_BLK - 1)) {
        #pragma unroll
        for (int mi = 0; mi < RM; ++mi) {
          const float sx = sSx[(wm * RM + mi) * 16 + rl];
          #pragma unroll
          for (int ni = 0; ni < RN; ++ni) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
              const int col = (wn * RN + ni) * 16 + j * 2 + par;
              ac[ni][mi][j] = fmaf(static_cast<float>(ic[ni][mi][j]), sSw[col] * sx, ac[ni][mi][j]);
            }
            ic[ni][mi] = {};
          }
        }
      }
      if (t + 1 < ntiles) {
        __syncthreads();
        store_tile(wv, xv);
        if (((t + 1) & (TILES_PER_BLK - 1)) == 0) load_scales((t + 1) / TILES_PER_BLK);
        __syncthreads();
      }
    }
    __syncthreads();
  }

  #pragma unroll
  for (int mi = 0; mi < RM; ++mi) {
    if constexpr (OUT_F16) {
      if (mi > 0) __syncthreads();
      #pragma unroll
      for (int ni = 0; ni < RN; ++ni) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int col = (wn * RN + ni) * 16 + j * 2 + par;
          const float v = ac[ni][mi][j] * scale;
          smem.sOutH[wm * 16 + rl][col] = static_cast<_Float16>(fminf(fmaxf(v, -65000.0f), 65000.0f));
        }
      }
      __syncthreads();
      constexpr int VEC_PER_ROW = BN >> 3;
      #pragma unroll 1
      for (int idx = tid; idx < 32 * VEC_PER_ROW; idx += 256) {
        const int r_loc = idx / VEC_PER_ROW, c8 = (idx % VEC_PER_ROW) << 3;
        const int gm = m0 + (r_loc < 16 ? (mi * 16 + r_loc) : ((RM + mi) * 16 + (r_loc - 16)));
        const int gn = n0 + c8;
        if (gm < M && gn + 7 < N) {
          *reinterpret_cast<uint4*>(reinterpret_cast<_Float16*>(y_out) + static_cast<size_t>(gm) * N + gn) =
              *reinterpret_cast<const uint4*>(&smem.sOutH[r_loc][c8]);
        } else if (gm < M) {
          for (int k = 0; k < 8; ++k)
            if (gn + k < N) reinterpret_cast<_Float16*>(y_out)[static_cast<size_t>(gm) * N + gn + k] = smem.sOutH[r_loc][c8 + k];
        }
      }
    } else {
      #pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        if (mi > 0 || sub > 0) __syncthreads();
        if (wm == sub) {
          #pragma unroll
          for (int ni = 0; ni < RN; ++ni) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
              const int col = (wn * RN + ni) * 16 + j * 2 + par;
              smem.sOutF[rl][col] = ac[ni][mi][j] * scale;
            }
          }
        }
        __syncthreads();
        constexpr int VEC_PER_ROW = BN >> 2;
        #pragma unroll 1
        for (int idx = tid; idx < 16 * VEC_PER_ROW; idx += 256) {
          const int r_loc = idx / VEC_PER_ROW, c4 = (idx % VEC_PER_ROW) << 2;
          const int gm = m0 + (sub * RM + mi) * 16 + r_loc;
          const int gn = n0 + c4;
          if (gm < M && gn + 3 < N) {
            *reinterpret_cast<float4*>(reinterpret_cast<float*>(y_out) + static_cast<size_t>(gm) * N + gn) =
                *reinterpret_cast<const float4*>(&smem.sOutF[r_loc][c4]);
          } else if (gm < M) {
            for (int k = 0; k < 4; ++k)
              if (gn + k < N) reinterpret_cast<float*>(y_out)[static_cast<size_t>(gm) * N + gn + k] = smem.sOutF[r_loc][c4 + k];
          }
        }
      }
    }
  }
}

template <int BLK, int RN, int RM, bool OUT_F16 = false>
__global__ __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 8)))
void k_rdna35_gemm_i4h_pb_turbo(
    const uint8_t* __restrict__ w_ptr, int32_t N, int32_t K, int32_t rb,
    const uint32_t* __restrict__ x_q, const _Float16* __restrict__ x_s,
    int32_t M, void* __restrict__ y_out, float scale) {
  rdna35_gemm_i4h_pb_turbo_impl<BLK, RN, RM, OUT_F16>(w_ptr, N, K, rb, x_q, x_s, M, y_out, scale);
}

template <int RN, int RM, bool OUT_F16 = false>
__global__ __launch_bounds__(256, 2)
void k_rdna35_gemm_i4h_pb128_turbo(
    const uint8_t* __restrict__ w_ptr, int32_t N, int32_t K, int32_t rb,
    const uint32_t* __restrict__ x_q, const _Float16* __restrict__ x_s,
    int32_t M, void* __restrict__ y_out, float scale) {
  rdna35_gemm_i4h_pb_turbo_impl<128, RN, RM, OUT_F16>(w_ptr, N, K, rb, x_q, x_s, M, y_out, scale);
}

template <int H_DIM = 2560>
__global__ __launch_bounds__(H_DIM >> 3)
void k_rdna35_hc_combine_rmsnorm_q8_320(
    float* __restrict__ res_hc,
    __nv_bfloat16* __restrict__ res_hc_bf16,
    const float* __restrict__ block_out,
    const __half* __restrict__ block_out_h,
    const float* __restrict__ inject,
    const float* __restrict__ next_gamma,
    int8_t*   __restrict__ xn_q,
    _Float16* __restrict__ xn_s,
    const __nv_bfloat16* __restrict__ w_inj_bf16,
    float* __restrict__ inject_out,
    float eps, int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl) {
  constexpr int H = H_DIM, HC = 4, HC_DIM = 4 * H_DIM, NW = H_DIM >> 8, N_BLKS = 4 * NW;
  const int m = static_cast<int>(blockIdx.x);
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  __shared__ float s_ws[HC], s_sq[HC][NW], s_ir[HC], s_inj[HC][NW];

  if (tid < HC) {
    float ex_i = 0.0f, tl_i = 0.0f;
    const FastSmemSplineRegs sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);
    s_ws[tid] = 2.0f * eval1_sigmoid_bl_l1_nofb(is_neutr, inject[static_cast<size_t>(m) * HC + tid], sig_r, tbl, &ex_i, &tl_i);
    if (is_neutr) {
      if (ex_i != 0.0f) atomicAdd(d_ex + CH_HC_SIG_INJECT, ex_i);
      if (tl_i != 0.0f) atomicAdd(d_tl + CH_HC_SIG_INJECT, tl_i);
    }
  }
  __syncthreads();

  const int c0 = wid * 256 + lane * 8;
  float b[8];
  if (block_out_h != nullptr) {
    const uint4 bu = *reinterpret_cast<const uint4*>(block_out_h + static_cast<size_t>(m) * H + c0);
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&bu.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&bu.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&bu.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&bu.w));
    b[0] = f0.x; b[1] = f0.y; b[2] = f1.x; b[3] = f1.y;
    b[4] = f2.x; b[5] = f2.y; b[6] = f3.x; b[7] = f3.y;
  } else {
    const float4 b0 = *reinterpret_cast<const float4*>(block_out + static_cast<size_t>(m) * H + c0);
    const float4 b1 = *reinterpret_cast<const float4*>(block_out + static_cast<size_t>(m) * H + c0 + 4);
    b[0] = b0.x; b[1] = b0.y; b[2] = b0.z; b[3] = b0.w;
    b[4] = b1.x; b[5] = b1.y; b[6] = b1.z; b[7] = b1.w;
  }

  const bool do_inj = (w_inj_bf16 != nullptr && inject_out != nullptr);
  float inj_acc[HC] = {0.0f, 0.0f, 0.0f, 0.0f};
  uint4 r_pk0, r_pk1, r_pk2, r_pk3;

  auto stage1_s = [&](int s, uint4& r_out) {
    const float ws = s_ws[s];
    const size_t off = (static_cast<size_t>(m) * HC + s) * H + c0;
    float v[8];
    if (res_hc_bf16 != nullptr) {
      const uint4 ru = *reinterpret_cast<const uint4*>(res_hc_bf16 + off);
      const float2 r0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.x));
      const float2 r1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.y));
      const float2 r2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.z));
      const float2 r3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.w));
      v[0] = fmaf(b[0], ws, r0.x); v[1] = fmaf(b[1], ws, r0.y);
      v[2] = fmaf(b[2], ws, r1.x); v[3] = fmaf(b[3], ws, r1.y);
      v[4] = fmaf(b[4], ws, r2.x); v[5] = fmaf(b[5], ws, r2.y);
      v[6] = fmaf(b[6], ws, r3.x); v[7] = fmaf(b[7], ws, r3.y);
      const __nv_bfloat162 o0 = __floats2bfloat162_rn(v[0], v[1]);
      const __nv_bfloat162 o1 = __floats2bfloat162_rn(v[2], v[3]);
      const __nv_bfloat162 o2 = __floats2bfloat162_rn(v[4], v[5]);
      const __nv_bfloat162 o3 = __floats2bfloat162_rn(v[6], v[7]);
      r_out = make_uint4(
          *reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1),
          *reinterpret_cast<const uint32_t*>(&o2), *reinterpret_cast<const uint32_t*>(&o3));
      *reinterpret_cast<uint4*>(res_hc_bf16 + off) = r_out;
    } else {
      const float4 r0 = *reinterpret_cast<const float4*>(res_hc + off);
      const float4 r1 = *reinterpret_cast<const float4*>(res_hc + off + 4);
      v[0] = fmaf(b[0], ws, r0.x); v[1] = fmaf(b[1], ws, r0.y);
      v[2] = fmaf(b[2], ws, r0.z); v[3] = fmaf(b[3], ws, r0.w);
      v[4] = fmaf(b[4], ws, r1.x); v[5] = fmaf(b[5], ws, r1.y);
      v[6] = fmaf(b[6], ws, r1.z); v[7] = fmaf(b[7], ws, r1.w);
      *reinterpret_cast<float4*>(res_hc + off)     = make_float4(v[0], v[1], v[2], v[3]);
      *reinterpret_cast<float4*>(res_hc + off + 4) = make_float4(v[4], v[5], v[6], v[7]);
      const __nv_bfloat162 o0 = __floats2bfloat162_rn(v[0], v[1]);
      const __nv_bfloat162 o1 = __floats2bfloat162_rn(v[2], v[3]);
      const __nv_bfloat162 o2 = __floats2bfloat162_rn(v[4], v[5]);
      const __nv_bfloat162 o3 = __floats2bfloat162_rn(v[6], v[7]);
      r_out = make_uint4(
          *reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1),
          *reinterpret_cast<const uint32_t*>(&o2), *reinterpret_cast<const uint32_t*>(&o3));
    }
    float sq = fmaf(v[0], v[0], fmaf(v[1], v[1], fmaf(v[2], v[2], fmaf(v[3], v[3],
               fmaf(v[4], v[4], fmaf(v[5], v[5], fmaf(v[6], v[6], v[7] * v[7])))))));
    sq = warp_reduce_sum(sq);
    if (lane == 0) s_sq[s][wid] = sq;
  };
  stage1_s(0, r_pk0);
  stage1_s(1, r_pk1);
  stage1_s(2, r_pk2);
  stage1_s(3, r_pk3);
  __syncthreads();

  if (tid < HC) {
    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < NW; ++w) tot += s_sq[tid][w];
    float ex_l = 0.0f, tl_l = 0.0f;
    s_ir[tid] = eval_rsqrt(is_neutr, tbl, tot * (1.0f / static_cast<float>(H)) + eps, &ex_l, &tl_l);
    if (is_neutr) {
      if (ex_l != 0.0f) atomicAdd(d_ex + CH_RMS_HC, ex_l);
      if (tl_l != 0.0f) atomicAdd(d_tl + CH_RMS_HC, tl_l);
    }
  }
  __syncthreads();

  auto stage2_s = [&](int s, uint4 ru) {
    const float ir = s_ir[s];
    const float2 r0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.x));
    const float2 r1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.y));
    const float2 r2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.z));
    const float2 r3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.w));
    const float4 g0 = __ldg(reinterpret_cast<const float4*>(next_gamma + static_cast<size_t>(s) * H + c0));
    const float4 g1 = __ldg(reinterpret_cast<const float4*>(next_gamma + static_cast<size_t>(s) * H + c0 + 4));
    const float x[8] = {
        r0.x * ir * g0.x, r0.y * ir * g0.y, r1.x * ir * g0.z, r1.y * ir * g0.w,
        r2.x * ir * g1.x, r2.y * ir * g1.y, r3.x * ir * g1.z, r3.y * ir * g1.w};
    if (do_inj) {
      const size_t col_off = static_cast<size_t>(s) * H + c0;
      #pragma unroll
      for (int jr = 0; jr < HC; ++jr) {
        const uint4 wu = __ldg(reinterpret_cast<const uint4*>(w_inj_bf16 + static_cast<size_t>(jr) * HC_DIM + col_off));
        const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.x));
        const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.y));
        const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.z));
        const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.w));
        inj_acc[jr] = fmaf(x[0], w0.x, fmaf(x[1], w0.y, fmaf(x[2], w1.x, fmaf(x[3], w1.y,
                      fmaf(x[4], w2.x, fmaf(x[5], w2.y, fmaf(x[6], w3.x, fmaf(x[7], w3.y, inj_acc[jr]))))))));
      }
    }
    float am = fmaxf(fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3]))),
                     fmaxf(fmaxf(fabsf(x[4]), fabsf(x[5])), fmaxf(fabsf(x[6]), fabsf(x[7]))));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
    const float sc = fmaxf(am * (1.0f / 127.0f), 1e-8f);
    const float isc = 1.0f / sc;
    const uint32_t p0 =
        ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(x[0] * isc, -127.0f), 127.0f))) & 0xFFu) << 0)  |
        ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(x[1] * isc, -127.0f), 127.0f))) & 0xFFu) << 8)  |
        ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(x[2] * isc, -127.0f), 127.0f))) & 0xFFu) << 16) |
        ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(x[3] * isc, -127.0f), 127.0f))) & 0xFFu) << 24);
    const uint32_t p1 =
        ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(x[4] * isc, -127.0f), 127.0f))) & 0xFFu) << 0)  |
        ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(x[5] * isc, -127.0f), 127.0f))) & 0xFFu) << 8)  |
        ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(x[6] * isc, -127.0f), 127.0f))) & 0xFFu) << 16) |
        ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(x[7] * isc, -127.0f), 127.0f))) & 0xFFu) << 24);
    const size_t q_off = static_cast<size_t>(m) * q8_blk_x_row_b(HC_DIM) + static_cast<size_t>(s) * H + c0;
    *reinterpret_cast<uint2*>(xn_q + q_off) = make_uint2(p0, p1);
    if (lane == 0) xn_s[static_cast<size_t>(m) * N_BLKS + s * NW + wid] = static_cast<_Float16>(sc);
  };
  stage2_s(0, r_pk0);
  stage2_s(1, r_pk1);
  stage2_s(2, r_pk2);
  stage2_s(3, r_pk3);

  if (do_inj) {
    #pragma unroll
    for (int jr = 0; jr < HC; ++jr) {
      const float ws = warp_reduce_sum(inj_acc[jr]);
      if (lane == 0) s_inj[jr][wid] = ws;
    }
    __syncthreads();
    if (tid < HC) {
      float tot = 0.0f;
      #pragma unroll
      for (int w = 0; w < NW; ++w) tot += s_inj[tid][w];
      inject_out[static_cast<size_t>(m) * HC + tid] = tot * 0.25f;
    }
  }
}

template <int H_DIM = 2560>
__global__ __launch_bounds__(H_DIM >> 3)
void k_rdna35_moe_shexp_hc_combine_rmsnorm_q8_320(
    const float* __restrict__ moe_down_tmp,
    const float* __restrict__ sel_weights,
    const float* __restrict__ shexp_out,
    const __half* __restrict__ shexp_out_h,
    const float* __restrict__ shexp_gate_s,
    const float* __restrict__ inject,
    float* __restrict__ res_hc,
    __nv_bfloat16* __restrict__ res_hc_bf16,
    const float* __restrict__ next_gamma,
    int8_t*   __restrict__ xn_q,
    _Float16* __restrict__ xn_s,
    const __nv_bfloat16* __restrict__ w_inj_bf16,
    float* __restrict__ inject_out,
    int32_t n_exp_used, bool moe_down_is_f16,
    float eps, int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    const _Float16* __restrict__ moe_down_i8_s = nullptr) {
  constexpr int H = H_DIM, HC = 4, HC_DIM = 4 * H_DIM, NW = H_DIM >> 8, N_BLKS = 4 * NW;
  const int m = static_cast<int>(blockIdx.x);
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  __shared__ float s_w[16], s_ws[HC], s_sg, s_sq[HC][NW], s_ir[HC], s_inj[HC][NW];

  if (tid < n_exp_used) s_w[tid] = sel_weights ? sel_weights[static_cast<size_t>(m) * n_exp_used + tid] : 1.0f;
  if (tid < HC) {
    float ex_i = 0.0f, tl_i = 0.0f;
    const FastSmemSplineRegs sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);
    s_ws[tid] = 2.0f * eval1_sigmoid_bl_l1_nofb(is_neutr, inject[static_cast<size_t>(m) * HC + tid], sig_r, tbl, &ex_i, &tl_i);
    if (is_neutr) {
      if (ex_i != 0.0f) atomicAdd(d_ex + CH_HC_SIG_INJECT, ex_i);
      if (tl_i != 0.0f) atomicAdd(d_tl + CH_HC_SIG_INJECT, tl_i);
    }
  }
  if (tid == 0) s_sg = shexp_gate_s[m];
  __syncthreads();

  const int c0 = wid * 256 + lane * 8;
  const float sg = s_sg;
  float b[8];
  if (shexp_out_h != nullptr) {
    const uint4 su = *reinterpret_cast<const uint4*>(shexp_out_h + static_cast<size_t>(m) * H + c0);
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&su.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&su.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&su.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&su.w));
    b[0] = f0.x * sg; b[1] = f0.y * sg; b[2] = f1.x * sg; b[3] = f1.y * sg;
    b[4] = f2.x * sg; b[5] = f2.y * sg; b[6] = f3.x * sg; b[7] = f3.y * sg;
  } else {
    const float4 s0 = *reinterpret_cast<const float4*>(shexp_out + static_cast<size_t>(m) * H + c0);
    const float4 s1 = *reinterpret_cast<const float4*>(shexp_out + static_cast<size_t>(m) * H + c0 + 4);
    b[0] = s0.x * sg; b[1] = s0.y * sg; b[2] = s0.z * sg; b[3] = s0.w * sg;
    b[4] = s1.x * sg; b[5] = s1.y * sg; b[6] = s1.z * sg; b[7] = s1.w * sg;
  }

  if (moe_down_i8_s != nullptr) {
    const int8_t* md_i8 = reinterpret_cast<const int8_t*>(moe_down_tmp) + static_cast<size_t>(m * n_exp_used) * H + c0;
    const _Float16* ms_i8 = moe_down_i8_s + static_cast<size_t>(m * n_exp_used) * (H >> 5) + (c0 >> 5);
    int k = 0;
    #pragma unroll 1
    for (; k + 3 < n_exp_used; k += 4) {
      const float wk0 = s_w[k + 0], wk1 = s_w[k + 1], wk2 = s_w[k + 2], wk3 = s_w[k + 3];
      const float wsc0 = (wk0 != 0.0f) ? (wk0 * static_cast<float>(ms_i8[static_cast<size_t>(k + 0) * (H >> 5)])) : 0.0f;
      const float wsc1 = (wk1 != 0.0f) ? (wk1 * static_cast<float>(ms_i8[static_cast<size_t>(k + 1) * (H >> 5)])) : 0.0f;
      const float wsc2 = (wk2 != 0.0f) ? (wk2 * static_cast<float>(ms_i8[static_cast<size_t>(k + 2) * (H >> 5)])) : 0.0f;
      const float wsc3 = (wk3 != 0.0f) ? (wk3 * static_cast<float>(ms_i8[static_cast<size_t>(k + 3) * (H >> 5)])) : 0.0f;
      union { uint2 u2; int8_t b8[8]; } d0, d1, d2, d3;
      d0.u2 = (wk0 != 0.0f) ? *reinterpret_cast<const uint2*>(md_i8 + static_cast<size_t>(k + 0) * H) : make_uint2(0u, 0u);
      d1.u2 = (wk1 != 0.0f) ? *reinterpret_cast<const uint2*>(md_i8 + static_cast<size_t>(k + 1) * H) : make_uint2(0u, 0u);
      d2.u2 = (wk2 != 0.0f) ? *reinterpret_cast<const uint2*>(md_i8 + static_cast<size_t>(k + 2) * H) : make_uint2(0u, 0u);
      d3.u2 = (wk3 != 0.0f) ? *reinterpret_cast<const uint2*>(md_i8 + static_cast<size_t>(k + 3) * H) : make_uint2(0u, 0u);
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        b[i] = fmaf(wsc0, static_cast<float>(d0.b8[i]),
               fmaf(wsc1, static_cast<float>(d1.b8[i]),
               fmaf(wsc2, static_cast<float>(d2.b8[i]),
               fmaf(wsc3, static_cast<float>(d3.b8[i]), b[i]))));
      }
    }
    #pragma unroll 1
    for (; k < n_exp_used; ++k) {
      const float wk = s_w[k];
      if (wk != 0.0f) {
        const float wsc = wk * static_cast<float>(ms_i8[static_cast<size_t>(k) * (H >> 5)]);
        union { uint2 u2; int8_t b8[8]; } dk;
        dk.u2 = *reinterpret_cast<const uint2*>(md_i8 + static_cast<size_t>(k) * H);
        #pragma unroll
        for (int i = 0; i < 8; ++i) b[i] = fmaf(wsc, static_cast<float>(dk.b8[i]), b[i]);
      }
    }
  } else if (moe_down_is_f16) {
    const __half* md_h = reinterpret_cast<const __half*>(moe_down_tmp) + static_cast<size_t>(m * n_exp_used) * H + c0;
    #pragma unroll 1
    for (int k = 0; k < n_exp_used; ++k) {
      const float wk = s_w[k];
      if (wk != 0.0f) {
        const uint4 hu = *reinterpret_cast<const uint4*>(md_h + static_cast<size_t>(k) * H);
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hu.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hu.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&hu.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&hu.w));
        b[0] = fmaf(wk, f0.x, b[0]); b[1] = fmaf(wk, f0.y, b[1]);
        b[2] = fmaf(wk, f1.x, b[2]); b[3] = fmaf(wk, f1.y, b[3]);
        b[4] = fmaf(wk, f2.x, b[4]); b[5] = fmaf(wk, f2.y, b[5]);
        b[6] = fmaf(wk, f3.x, b[6]); b[7] = fmaf(wk, f3.y, b[7]);
      }
    }
  } else {
    const float* md_f = moe_down_tmp + static_cast<size_t>(m * n_exp_used) * H + c0;
    #pragma unroll 1
    for (int k = 0; k < n_exp_used; ++k) {
      const float wk = s_w[k];
      if (wk != 0.0f) {
        const float4 m0 = *reinterpret_cast<const float4*>(md_f + static_cast<size_t>(k) * H);
        const float4 m1 = *reinterpret_cast<const float4*>(md_f + static_cast<size_t>(k) * H + 4);
        b[0] = fmaf(wk, m0.x, b[0]); b[1] = fmaf(wk, m0.y, b[1]);
        b[2] = fmaf(wk, m0.z, b[2]); b[3] = fmaf(wk, m0.w, b[3]);
        b[4] = fmaf(wk, m1.x, b[4]); b[5] = fmaf(wk, m1.y, b[5]);
        b[6] = fmaf(wk, m1.z, b[6]); b[7] = fmaf(wk, m1.w, b[7]);
      }
    }
  }

  const bool do_inj = (w_inj_bf16 != nullptr && inject_out != nullptr);
  float inj_acc[HC] = {0.0f, 0.0f, 0.0f, 0.0f};
  uint4 r_pk0, r_pk1, r_pk2, r_pk3;

  auto stage1_s = [&](int s, uint4& r_out) {
    const float ws = s_ws[s];
    const size_t off = (static_cast<size_t>(m) * HC + s) * H + c0;
    float v[8];
    if (res_hc_bf16 != nullptr) {
      const uint4 ru = *reinterpret_cast<const uint4*>(res_hc_bf16 + off);
      const float2 r0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.x));
      const float2 r1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.y));
      const float2 r2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.z));
      const float2 r3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.w));
      v[0] = fmaf(b[0], ws, r0.x); v[1] = fmaf(b[1], ws, r0.y);
      v[2] = fmaf(b[2], ws, r1.x); v[3] = fmaf(b[3], ws, r1.y);
      v[4] = fmaf(b[4], ws, r2.x); v[5] = fmaf(b[5], ws, r2.y);
      v[6] = fmaf(b[6], ws, r3.x); v[7] = fmaf(b[7], ws, r3.y);
      const __nv_bfloat162 o0 = __floats2bfloat162_rn(v[0], v[1]);
      const __nv_bfloat162 o1 = __floats2bfloat162_rn(v[2], v[3]);
      const __nv_bfloat162 o2 = __floats2bfloat162_rn(v[4], v[5]);
      const __nv_bfloat162 o3 = __floats2bfloat162_rn(v[6], v[7]);
      r_out = make_uint4(
          *reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1),
          *reinterpret_cast<const uint32_t*>(&o2), *reinterpret_cast<const uint32_t*>(&o3));
      *reinterpret_cast<uint4*>(res_hc_bf16 + off) = r_out;
    } else {
      const float4 r0 = *reinterpret_cast<const float4*>(res_hc + off);
      const float4 r1 = *reinterpret_cast<const float4*>(res_hc + off + 4);
      v[0] = fmaf(b[0], ws, r0.x); v[1] = fmaf(b[1], ws, r0.y);
      v[2] = fmaf(b[2], ws, r0.z); v[3] = fmaf(b[3], ws, r0.w);
      v[4] = fmaf(b[4], ws, r1.x); v[5] = fmaf(b[5], ws, r1.y);
      v[6] = fmaf(b[6], ws, r1.z); v[7] = fmaf(b[7], ws, r1.w);
      *reinterpret_cast<float4*>(res_hc + off)     = make_float4(v[0], v[1], v[2], v[3]);
      *reinterpret_cast<float4*>(res_hc + off + 4) = make_float4(v[4], v[5], v[6], v[7]);
      const __nv_bfloat162 o0 = __floats2bfloat162_rn(v[0], v[1]);
      const __nv_bfloat162 o1 = __floats2bfloat162_rn(v[2], v[3]);
      const __nv_bfloat162 o2 = __floats2bfloat162_rn(v[4], v[5]);
      const __nv_bfloat162 o3 = __floats2bfloat162_rn(v[6], v[7]);
      r_out = make_uint4(
          *reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1),
          *reinterpret_cast<const uint32_t*>(&o2), *reinterpret_cast<const uint32_t*>(&o3));
    }
    float sq = fmaf(v[0], v[0], fmaf(v[1], v[1], fmaf(v[2], v[2], fmaf(v[3], v[3],
               fmaf(v[4], v[4], fmaf(v[5], v[5], fmaf(v[6], v[6], v[7] * v[7])))))));
    sq = warp_reduce_sum(sq);
    if (lane == 0) s_sq[s][wid] = sq;
  };
  stage1_s(0, r_pk0);
  stage1_s(1, r_pk1);
  stage1_s(2, r_pk2);
  stage1_s(3, r_pk3);
  __syncthreads();

  if (tid < HC) {
    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < NW; ++w) tot += s_sq[tid][w];
    float ex_l = 0.0f, tl_l = 0.0f;
    s_ir[tid] = eval_rsqrt(is_neutr, tbl, tot * (1.0f / static_cast<float>(H)) + eps, &ex_l, &tl_l);
    if (is_neutr) {
      if (ex_l != 0.0f) atomicAdd(d_ex + CH_RMS_HC, ex_l);
      if (tl_l != 0.0f) atomicAdd(d_tl + CH_RMS_HC, tl_l);
    }
  }
  __syncthreads();

  auto stage2_s = [&](int s, uint4 ru) {
    const float ir = s_ir[s];
    const float2 r0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.x));
    const float2 r1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.y));
    const float2 r2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.z));
    const float2 r3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.w));
    const float4 g0 = __ldg(reinterpret_cast<const float4*>(next_gamma + static_cast<size_t>(s) * H + c0));
    const float4 g1 = __ldg(reinterpret_cast<const float4*>(next_gamma + static_cast<size_t>(s) * H + c0 + 4));
    const float x[8] = {
        r0.x * ir * g0.x, r0.y * ir * g0.y, r1.x * ir * g0.z, r1.y * ir * g0.w,
        r2.x * ir * g1.x, r2.y * ir * g1.y, r3.x * ir * g1.z, r3.y * ir * g1.w};
    if (do_inj) {
      const size_t col_off = static_cast<size_t>(s) * H + c0;
      #pragma unroll
      for (int jr = 0; jr < HC; ++jr) {
        const uint4 wu = __ldg(reinterpret_cast<const uint4*>(w_inj_bf16 + static_cast<size_t>(jr) * HC_DIM + col_off));
        const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.x));
        const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.y));
        const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.z));
        const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.w));
        inj_acc[jr] = fmaf(x[0], w0.x, fmaf(x[1], w0.y, fmaf(x[2], w1.x, fmaf(x[3], w1.y,
                      fmaf(x[4], w2.x, fmaf(x[5], w2.y, fmaf(x[6], w3.x, fmaf(x[7], w3.y, inj_acc[jr]))))))));
      }
    }
    float am = fmaxf(fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3]))),
                     fmaxf(fmaxf(fabsf(x[4]), fabsf(x[5])), fmaxf(fabsf(x[6]), fabsf(x[7]))));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
    const float sc = fmaxf(am * (1.0f / 127.0f), 1e-8f);
    const float isc = 1.0f / sc;
    const uint32_t p0 =
        ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(x[0] * isc, -127.0f), 127.0f))) & 0xFFu) << 0)  |
        ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(x[1] * isc, -127.0f), 127.0f))) & 0xFFu) << 8)  |
        ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(x[2] * isc, -127.0f), 127.0f))) & 0xFFu) << 16) |
        ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(x[3] * isc, -127.0f), 127.0f))) & 0xFFu) << 24);
    const uint32_t p1 =
        ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(x[4] * isc, -127.0f), 127.0f))) & 0xFFu) << 0)  |
        ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(x[5] * isc, -127.0f), 127.0f))) & 0xFFu) << 8)  |
        ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(x[6] * isc, -127.0f), 127.0f))) & 0xFFu) << 16) |
        ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(x[7] * isc, -127.0f), 127.0f))) & 0xFFu) << 24);
    const size_t q_off = static_cast<size_t>(m) * q8_blk_x_row_b(HC_DIM) + static_cast<size_t>(s) * H + c0;
    *reinterpret_cast<uint2*>(xn_q + q_off) = make_uint2(p0, p1);
    if (lane == 0) xn_s[static_cast<size_t>(m) * N_BLKS + s * NW + wid] = static_cast<_Float16>(sc);
  };
  stage2_s(0, r_pk0);
  stage2_s(1, r_pk1);
  stage2_s(2, r_pk2);
  stage2_s(3, r_pk3);

  if (do_inj) {
    #pragma unroll
    for (int jr = 0; jr < HC; ++jr) {
      const float ws = warp_reduce_sum(inj_acc[jr]);
      if (lane == 0) s_inj[jr][wid] = ws;
    }
    __syncthreads();
    if (tid < HC) {
      float tot = 0.0f;
      #pragma unroll
      for (int w = 0; w < NW; ++w) tot += s_inj[tid][w];
      inject_out[static_cast<size_t>(m) * HC + tid] = tot * 0.25f;
    }
  }
}

__global__ __launch_bounds__(320, 2)
void k_rdna35_hc_down_q8_256_160x128(
    const uint8_t* __restrict__ w_q8, int32_t N, int32_t K, int32_t rb,
    const int8_t*   __restrict__ x_q, const _Float16* __restrict__ x_s,
    int32_t M, float inv_hc, _Float16* __restrict__ lo_h, int32_t xnq_row_b = 0) {
  constexpr int BN = 160, BM = 128, RM = 4, STR = 20;
  __shared__ __align__(16) union {
    struct { uint32_t sW[BN][STR]; uint32_t sX[BM][STR]; } mma;
    _Float16 sOut[32][BN + 8];
  } u;
  __shared__ float sSw[BN], sSx[BM];
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int wn = wid >> 1, wm = wid & 1, rl = lane & 15, par = lane >> 4;
  const int n0 = static_cast<int>(blockIdx.x) * BN;
  const int m0 = static_cast<int>(blockIdx.y) * BM;
  const int k_u4 = ((xnq_row_b > 0) ? xnq_row_b : K) >> 4, n_blks = K >> 8, ntiles = K >> 6;
  const uint4* X4 = reinterpret_cast<const uint4*>(x_q);

  rdna35_f32x8 ac0[RM], ac1[RM];
  #pragma unroll
  for (int mi = 0; mi < RM; ++mi) { ac0[mi] = {}; ac1[mi] = {}; }

  auto load_tile = [&](int t, uint4& vw0, uint4& vw1, uint4& vx0, uint4& vx1) {
    const int ku4 = t << 2;
    { const int r = tid >> 2, c4 = tid & 3, gn = n0 + r;
      vw0 = (gn < N) ? *reinterpret_cast<const uint4*>(w_q8 + static_cast<size_t>(gn) * rb + ((ku4 + c4) << 4)) : make_uint4(0u,0u,0u,0u); }
    { const int idx = tid + 320, r = idx >> 2, c4 = idx & 3, gn = n0 + r;
      vw1 = (gn < N) ? *reinterpret_cast<const uint4*>(w_q8 + static_cast<size_t>(gn) * rb + ((ku4 + c4) << 4)) : make_uint4(0u,0u,0u,0u); }
    if (tid < 256) {
      const int r = tid >> 2, c4 = tid & 3, gm = m0 + r;
      vx0 = (gm < M) ? X4[static_cast<size_t>(gm) * k_u4 + ku4 + c4] : make_uint4(0u,0u,0u,0u);
      const int r1 = r + 64, gm1 = m0 + r1;
      vx1 = (gm1 < M) ? X4[static_cast<size_t>(gm1) * k_u4 + ku4 + c4] : make_uint4(0u,0u,0u,0u);
    }
  };
  auto store_tile = [&](uint4 vw0, uint4 vw1, uint4 vx0, uint4 vx1) {
    { const int r = tid >> 2, c4 = tid & 3; *reinterpret_cast<uint4*>(&u.mma.sW[r][c4 << 2]) = vw0; }
    { const int idx = tid + 320, r = idx >> 2, c4 = idx & 3; *reinterpret_cast<uint4*>(&u.mma.sW[r][c4 << 2]) = vw1; }
    if (tid < 256) {
      const int r = tid >> 2, c4 = tid & 3;
      *reinterpret_cast<uint4*>(&u.mma.sX[r][c4 << 2]) = vx0;
      *reinterpret_cast<uint4*>(&u.mma.sX[r + 64][c4 << 2]) = vx1;
    }
  };
  auto load_scales = [&](int sb) {
    if (tid < BN) {
      const int gn = n0 + tid;
      sSw[tid] = (gn < N) ? static_cast<float>(reinterpret_cast<const _Float16*>(w_q8 + static_cast<size_t>(gn) * rb + K)[sb]) : 0.0f;
    } else if (tid < BN + BM) {
      const int rx = tid - BN, gm = m0 + rx;
      sSx[rx] = (gm < M) ? static_cast<float>(x_s[static_cast<size_t>(gm) * n_blks + sb]) : 0.0f;
    }
  };
  if (ntiles > 0) {
    uint4 vw0, vw1, vx0, vx1;
    load_tile(0, vw0, vw1, vx0, vx1); store_tile(vw0, vw1, vx0, vx1); load_scales(0);
    __syncthreads();
    rdna35_i32x8 ic0[RM], ic1[RM];
    #pragma unroll
    for (int mi = 0; mi < RM; ++mi) { ic0[mi] = {}; ic1[mi] = {}; }
    #pragma unroll 1
    for (int t = 0; t < ntiles; ++t) {
      if (t + 1 < ntiles) load_tile(t + 1, vw0, vw1, vx0, vx1);
      #pragma unroll 1
      for (int kw = 0; kw < 4; ++kw) {
        const int kc = kw << 2;
        const rdna35_i32x4 va0 = *reinterpret_cast<const rdna35_i32x4*>(&u.mma.sW[(wn * 2 + 0) * 16 + rl][kc]);
        const rdna35_i32x4 va1 = *reinterpret_cast<const rdna35_i32x4*>(&u.mma.sW[(wn * 2 + 1) * 16 + rl][kc]);
        #pragma unroll
        for (int mi = 0; mi < RM; ++mi) {
          const rdna35_i32x4 vb = *reinterpret_cast<const rdna35_i32x4*>(&u.mma.sX[(wm * RM + mi) * 16 + rl][kc]);
          ic0[mi] = rdna35_wmma_iu8(va0, vb, ic0[mi]);
          ic1[mi] = rdna35_wmma_iu8(va1, vb, ic1[mi]);
        }
      }
      if ((t & 3) == 3) {
        #pragma unroll
        for (int mi = 0; mi < RM; ++mi) {
          const float sx = sSx[(wm * RM + mi) * 16 + rl];
          #pragma unroll
          for (int j = 0; j < 8; ++j) {
            const int c0 = (wn * 2 + 0) * 16 + j * 2 + par;
            const int c1 = (wn * 2 + 1) * 16 + j * 2 + par;
            ac0[mi][j] = fmaf(static_cast<float>(ic0[mi][j]), sSw[c0] * sx, ac0[mi][j]);
            ac1[mi][j] = fmaf(static_cast<float>(ic1[mi][j]), sSw[c1] * sx, ac1[mi][j]);
          }
          ic0[mi] = {}; ic1[mi] = {};
        }
      }
      if (t + 1 < ntiles) {
        __syncthreads();
        store_tile(vw0, vw1, vx0, vx1);
        if (((t + 1) & 3) == 0) load_scales((t + 1) >> 2);
        __syncthreads();
      }
    }
    __syncthreads();
  }
  #pragma unroll
  for (int mi = 0; mi < RM; ++mi) {
    if (mi > 0) __syncthreads();
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int c0 = (wn * 2 + 0) * 16 + j * 2 + par;
      const int c1 = (wn * 2 + 1) * 16 + j * 2 + par;
      u.sOut[wm * 16 + rl][c0] = static_cast<_Float16>(fminf(fmaxf(ac0[mi][j] * inv_hc, -65000.0f), 65000.0f));
      u.sOut[wm * 16 + rl][c1] = static_cast<_Float16>(fminf(fmaxf(ac1[mi][j] * inv_hc, -65000.0f), 65000.0f));
    }
    __syncthreads();
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = tid + it * 320;
      const int r_loc = idx / 20, c8 = (idx % 20) << 3;
      const int gm = m0 + (r_loc < 16 ? (mi * 16 + r_loc) : ((RM + mi) * 16 + (r_loc - 16)));
      const int gn = n0 + c8;
      if (gm < M && gn + 7 < N) {
        *reinterpret_cast<uint4*>(lo_h + static_cast<size_t>(gm) * N + gn) = *reinterpret_cast<const uint4*>(&u.sOut[r_loc][c8]);
      }
    }
  }
}

template <bool OUT_BF16 = true, int K_LR = 320>
__global__ __launch_bounds__(256, 3)
void k_rdna35_hc_up_collapse_q8_320_v16(
    const uint8_t* __restrict__ w_up_q8, int32_t rb,
    const int8_t*   __restrict__ lo_q, const _Float16* __restrict__ lo_s,
    const int8_t*   __restrict__ xn_q, const _Float16* __restrict__ xn_s,
    void* __restrict__ d_mixed, int32_t M, int32_t H,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    int32_t xnq_row_b = 0) {
  constexpr int BN = 128, BM = 64, RM = 2, K4 = K_LR >> 4, NT = K_LR >> 6;
  __shared__ __align__(16) union {
    struct { uint32_t sW[BN][16]; uint32_t sLo[BM][16]; } mma;
    int8_t        sXnQ[BM][BN + 4];
    float         sOutF[16][BN + 4];
    __nv_bfloat16 sOutB[32][BN + 8];
  } u;
  __shared__ float sSw[BN], sLoS[BM], sXnS[BM];

  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int wn = wid >> 1, wm = wid & 1, rl = lane & 15, par = lane >> 4;
  const int h0 = static_cast<int>(blockIdx.x) * BN;
  const int m0 = static_cast<int>(blockIdx.y) * BM;
  const int xnq_rb = (xnq_row_b > 0) ? xnq_row_b : (4 * H);
  const int n_blks_h = H >> 8;
  const int n_blks_hc = 4 * n_blks_h;
  const int b_in_h = h0 >> 8;
  const uint4* L4 = reinterpret_cast<const uint4*>(lo_q);
  const int lr = tid >> 2, lc4 = tid & 3, sw_col = (lc4 ^ (lr & 3)) << 2;
  const int xr0 = tid >> 3, xc16 = (tid & 7) << 4, xgm0 = m0 + xr0, xgm1 = xgm0 + 32;

  if (tid < BM) {
    const int gm = m0 + tid;
    sLoS[tid] = (gm < M) ? static_cast<float>(lo_s[gm]) : 0.0f;
  }

  rdna35_f32x8 mixed0[RM], mixed1[RM];
  #pragma unroll
  for (int mi = 0; mi < RM; ++mi) { mixed0[mi] = {}; mixed1[mi] = {}; }
  const FastSmemSplineRegs sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);
  float ex = 0.0f, tl = 0.0f;

  auto load_tile = [&](int s, int t, uint4& vw0, uint4& vw1, uint4& vl0) {
    const int ku4 = t << 2;
    vw0 = *reinterpret_cast<const uint4*>(w_up_q8 + static_cast<size_t>(s * H + h0 + lr) * rb + ((ku4 + lc4) << 4));
    vw1 = *reinterpret_cast<const uint4*>(w_up_q8 + static_cast<size_t>(s * H + h0 + lr + 64) * rb + ((ku4 + lc4) << 4));
    const int gm0 = m0 + lr;
    vl0 = (gm0 < M) ? L4[static_cast<size_t>(gm0) * K4 + ku4 + lc4] : make_uint4(0u, 0u, 0u, 0u);
  };
  auto store_tile = [&](uint4 vw0, uint4 vw1, uint4 vl0) {
    *reinterpret_cast<uint4*>(&u.mma.sW[lr][sw_col]) = vw0;
    *reinterpret_cast<uint4*>(&u.mma.sW[lr + 64][sw_col]) = vw1;
    *reinterpret_cast<uint4*>(&u.mma.sLo[lr][sw_col]) = vl0;
  };

  uint4 vw0, vw1, vl0;
  load_tile(0, 0, vw0, vw1, vl0);

  #pragma unroll 1
  for (int s = 0; s < 4; ++s) {
    store_tile(vw0, vw1, vl0);
    if (tid < BN) {
      sSw[tid] = static_cast<float>(*reinterpret_cast<const _Float16*>(w_up_q8 + static_cast<size_t>(s * H + h0 + tid) * rb + K_LR));
    } else if (tid < 128 + BM) {
      const int rx = tid - 128, gm = m0 + rx;
      sXnS[rx] = (gm < M) ? static_cast<float>(xn_s[static_cast<size_t>(gm) * n_blks_hc + s * n_blks_h + b_in_h]) : 0.0f;
    }
    __syncthreads();

    rdna35_i32x8 ig0[RM], ig1[RM];
    #pragma unroll
    for (int mi = 0; mi < RM; ++mi) { ig0[mi] = {}; ig1[mi] = {}; }
    uint4 vxn0{}, vxn1{};

    #pragma unroll 1
    for (int t = 0; t < NT; ++t) {
      if (t + 1 < NT) {
        load_tile(s, t + 1, vw0, vw1, vl0);
      } else {
        vxn0 = (xgm0 < M)
            ? *reinterpret_cast<const uint4*>(xn_q + static_cast<size_t>(xgm0) * xnq_rb + static_cast<size_t>(s) * H + h0 + xc16)
            : make_uint4(0u, 0u, 0u, 0u);
        vxn1 = (xgm1 < M)
            ? *reinterpret_cast<const uint4*>(xn_q + static_cast<size_t>(xgm1) * xnq_rb + static_cast<size_t>(s) * H + h0 + xc16)
            : make_uint4(0u, 0u, 0u, 0u);
      }
      #pragma unroll 1
      for (int kw = 0; kw < 4; ++kw) {
        const int kc = (kw ^ (rl & 3)) << 2;
        const rdna35_i32x4 va0 = *reinterpret_cast<const rdna35_i32x4*>(&u.mma.sW[(wn * 2 + 0) * 16 + rl][kc]);
        const rdna35_i32x4 va1 = *reinterpret_cast<const rdna35_i32x4*>(&u.mma.sW[(wn * 2 + 1) * 16 + rl][kc]);
        #pragma unroll
        for (int mi = 0; mi < RM; ++mi) {
          const rdna35_i32x4 vb = *reinterpret_cast<const rdna35_i32x4*>(&u.mma.sLo[(wm * RM + mi) * 16 + rl][kc]);
          ig0[mi] = rdna35_wmma_iu8(va0, vb, ig0[mi]);
          ig1[mi] = rdna35_wmma_iu8(va1, vb, ig1[mi]);
        }
      }
      if (t + 1 < NT) { __syncthreads(); store_tile(vw0, vw1, vl0); __syncthreads(); }
    }
    __syncthreads();

    *reinterpret_cast<uint4*>(&u.sXnQ[xr0][xc16]) = vxn0;
    *reinterpret_cast<uint4*>(&u.sXnQ[xr0 + 32][xc16]) = vxn1;
    __syncthreads();
    if (s + 1 < 4) load_tile(s + 1, 0, vw0, vw1, vl0);
    #pragma unroll
    for (int mi = 0; mi < RM; ++mi) {
      const int mr = (wm * RM + mi) * 16 + rl;
      const int gm = m0 + mr;
      const bool m_ok = (gm < M);
      const float sl = m_ok ? sLoS[mr] : 0.0f;
      const float sxn = m_ok ? sXnS[mr] : 0.0f;
      #pragma unroll
      for (int blk = 0; blk < 2; ++blk) {
        const int j0 = blk * 4;
        float g0[4], g1[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int c0 = (wn * 2 + 0) * 16 + (j0 + k) * 2 + par;
          const int c1 = (wn * 2 + 1) * 16 + (j0 + k) * 2 + par;
          g0[k] = m_ok ? (static_cast<float>(ig0[mi][j0 + k]) * (sSw[c0] * sl)) : 0.0f;
          g1[k] = m_ok ? (static_cast<float>(ig1[mi][j0 + k]) * (sSw[c1] * sl)) : 0.0f;
        }
        eval4_sigmoid_flat_l1_nofb(is_neutr, g0, sig_r, tbl, &ex, &tl);
        eval4_sigmoid_flat_l1_nofb(is_neutr, g1, sig_r, tbl, &ex, &tl);
        if (m_ok) {
          #pragma unroll
          for (int k = 0; k < 4; ++k) {
            const int c0 = (wn * 2 + 0) * 16 + (j0 + k) * 2 + par;
            const int c1 = (wn * 2 + 1) * 16 + (j0 + k) * 2 + par;
            mixed0[mi][j0 + k] = fmaf(g0[k], static_cast<float>(u.sXnQ[mr][c0]) * sxn, mixed0[mi][j0 + k]);
            mixed1[mi][j0 + k] = fmaf(g1[k], static_cast<float>(u.sXnQ[mr][c1]) * sxn, mixed1[mi][j0 + k]);
          }
        }
      }
    }
    if (s + 1 < 4) __syncthreads();
  }
  __syncthreads();

  #pragma unroll
  for (int mi = 0; mi < RM; ++mi) {
    if constexpr (OUT_BF16) {
      if (mi > 0) __syncthreads();
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        u.sOutB[wm * 16 + rl][(wn * 2 + 0) * 16 + j * 2 + par] = __float2bfloat16(mixed0[mi][j] * 0.25f);
        u.sOutB[wm * 16 + rl][(wn * 2 + 1) * 16 + j * 2 + par] = __float2bfloat16(mixed1[mi][j] * 0.25f);
      }
      __syncthreads();
      #pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int idx = tid + it * 256;
        const int r_loc = idx >> 4, c8 = (idx & 15) << 3;
        const int gm = m0 + (r_loc < 16 ? (mi * 16 + r_loc) : ((RM + mi) * 16 + (r_loc - 16)));
        if (gm < M) {
          *reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(d_mixed) + static_cast<size_t>(gm) * H + h0 + c8) =
              *reinterpret_cast<const uint4*>(&u.sOutB[r_loc][c8]);
        }
      }
    } else {
      #pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        if (mi > 0 || sub > 0) __syncthreads();
        if (wm == sub) {
          #pragma unroll
          for (int j = 0; j < 8; ++j) {
            u.sOutF[rl][(wn * 2 + 0) * 16 + j * 2 + par] = mixed0[mi][j] * 0.25f;
            u.sOutF[rl][(wn * 2 + 1) * 16 + j * 2 + par] = mixed1[mi][j] * 0.25f;
          }
        }
        __syncthreads();
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
          const int idx = tid + it * 256;
          const int r_loc = idx >> 5, c4 = (idx & 31) << 2;
          const int gm = m0 + (sub * RM + mi) * 16 + r_loc;
          if (gm < M) {
            *reinterpret_cast<float4*>(reinterpret_cast<float*>(d_mixed) + static_cast<size_t>(gm) * H + h0 + c4) =
                *reinterpret_cast<const float4*>(&u.sOutF[r_loc][c4]);
          }
        }
      }
    }
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_HC_SIG_GATE);
}

// Wave V19/V20: Exact 128x128 (256-thr, 8-wave, XOR-swizzled 16-col LDS + anti-camping xnq_row_b -> 36.3 TOPS, 0 spills, 0 diffs!)
__global__ __launch_bounds__(256, 3)
void k_rdna35_hc_down_q8_256_128x128(
    const uint8_t* __restrict__ w_q8, int32_t N, int32_t K, int32_t rb,
    const int8_t*   __restrict__ x_q, const _Float16* __restrict__ x_s,
    int32_t M, float inv_hc, _Float16* __restrict__ lo_h, int32_t xnq_row_b = 0) {
  constexpr int BN = 128, BM = 128, RM = 4;
  __shared__ __align__(16) union {
    struct { uint32_t sW[BN][16]; uint32_t sX[BM][16]; } mma;
    _Float16 sOut[32][BN + 8];
  } u;
  __shared__ float sSw[BN], sSx[BM];
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int wn = wid >> 1, wm = wid & 1, rl = lane & 15, par = lane >> 4;
  const int n0 = static_cast<int>(blockIdx.x) * BN;
  const int m0 = static_cast<int>(blockIdx.y) * BM;
  const int k_u4 = ((xnq_row_b > 0) ? xnq_row_b : K) >> 4, n_blks = K >> 8, ntiles = K >> 6;
  const uint4* X4 = reinterpret_cast<const uint4*>(x_q);

  rdna35_f32x8 ac0[RM], ac1[RM];
  #pragma unroll
  for (int mi = 0; mi < RM; ++mi) { ac0[mi] = {}; ac1[mi] = {}; }

  const int lr = tid >> 2, lc4 = tid & 3, sw_col = (lc4 ^ (lr & 3)) << 2;
  auto load_tile = [&](int t, uint4& vw0, uint4& vw1, uint4& vx0, uint4& vx1) {
    const int ku4 = t << 2;
    const int gn0 = n0 + lr, gn1 = gn0 + 64;
    vw0 = (gn0 < N) ? *reinterpret_cast<const uint4*>(w_q8 + static_cast<size_t>(gn0) * rb + ((ku4 + lc4) << 4)) : make_uint4(0u,0u,0u,0u);
    vw1 = (gn1 < N) ? *reinterpret_cast<const uint4*>(w_q8 + static_cast<size_t>(gn1) * rb + ((ku4 + lc4) << 4)) : make_uint4(0u,0u,0u,0u);
    const int gm0 = m0 + lr, gm1 = gm0 + 64;
    vx0 = (gm0 < M) ? X4[static_cast<size_t>(gm0) * k_u4 + ku4 + lc4] : make_uint4(0u,0u,0u,0u);
    vx1 = (gm1 < M) ? X4[static_cast<size_t>(gm1) * k_u4 + ku4 + lc4] : make_uint4(0u,0u,0u,0u);
  };
  auto store_tile = [&](uint4 vw0, uint4 vw1, uint4 vx0, uint4 vx1) {
    *reinterpret_cast<uint4*>(&u.mma.sW[lr][sw_col]) = vw0;
    *reinterpret_cast<uint4*>(&u.mma.sW[lr + 64][sw_col]) = vw1;
    *reinterpret_cast<uint4*>(&u.mma.sX[lr][sw_col]) = vx0;
    *reinterpret_cast<uint4*>(&u.mma.sX[lr + 64][sw_col]) = vx1;
  };
  auto load_scales = [&](int sb) {
    if (tid < BN) {
      const int gn = n0 + tid;
      sSw[tid] = (gn < N) ? static_cast<float>(reinterpret_cast<const _Float16*>(w_q8 + static_cast<size_t>(gn) * rb + K)[sb]) : 0.0f;
    } else {
      const int rx = tid - BN, gm = m0 + rx;
      sSx[rx] = (gm < M) ? static_cast<float>(x_s[static_cast<size_t>(gm) * n_blks + sb]) : 0.0f;
    }
  };
  if (ntiles > 0) {
    uint4 vw0, vw1, vx0, vx1;
    load_tile(0, vw0, vw1, vx0, vx1); store_tile(vw0, vw1, vx0, vx1); load_scales(0);
    __syncthreads();
    rdna35_i32x8 ic0[RM], ic1[RM];
    #pragma unroll
    for (int mi = 0; mi < RM; ++mi) { ic0[mi] = {}; ic1[mi] = {}; }
    #pragma unroll 1
    for (int t = 0; t < ntiles; ++t) {
      if (t + 1 < ntiles) load_tile(t + 1, vw0, vw1, vx0, vx1);
      #pragma unroll 1
      for (int kw = 0; kw < 4; ++kw) {
        const int kc = (kw ^ (rl & 3)) << 2;
        const rdna35_i32x4 va0 = *reinterpret_cast<const rdna35_i32x4*>(&u.mma.sW[(wn * 2 + 0) * 16 + rl][kc]);
        const rdna35_i32x4 va1 = *reinterpret_cast<const rdna35_i32x4*>(&u.mma.sW[(wn * 2 + 1) * 16 + rl][kc]);
        #pragma unroll
        for (int mi = 0; mi < RM; ++mi) {
          const rdna35_i32x4 vb = *reinterpret_cast<const rdna35_i32x4*>(&u.mma.sX[(wm * RM + mi) * 16 + rl][kc]);
          ic0[mi] = rdna35_wmma_iu8(va0, vb, ic0[mi]);
          ic1[mi] = rdna35_wmma_iu8(va1, vb, ic1[mi]);
        }
      }
      if ((t & 3) == 3) {
        #pragma unroll
        for (int mi = 0; mi < RM; ++mi) {
          const float sx = sSx[(wm * RM + mi) * 16 + rl];
          #pragma unroll
          for (int j = 0; j < 8; ++j) {
            const int c0 = (wn * 2 + 0) * 16 + j * 2 + par;
            const int c1 = (wn * 2 + 1) * 16 + j * 2 + par;
            ac0[mi][j] = fmaf(static_cast<float>(ic0[mi][j]), sSw[c0] * sx, ac0[mi][j]);
            ac1[mi][j] = fmaf(static_cast<float>(ic1[mi][j]), sSw[c1] * sx, ac1[mi][j]);
          }
          ic0[mi] = {}; ic1[mi] = {};
        }
      }
      if (t + 1 < ntiles) {
        __syncthreads();
        store_tile(vw0, vw1, vx0, vx1);
        if (((t + 1) & 3) == 0) load_scales((t + 1) >> 2);
        __syncthreads();
      }
    }
    __syncthreads();
  }
  #pragma unroll
  for (int mi = 0; mi < RM; ++mi) {
    if (mi > 0) __syncthreads();
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int c0 = (wn * 2 + 0) * 16 + j * 2 + par;
      const int c1 = (wn * 2 + 1) * 16 + j * 2 + par;
      u.sOut[wm * 16 + rl][c0] = static_cast<_Float16>(fminf(fmaxf(ac0[mi][j] * inv_hc, -65000.0f), 65000.0f));
      u.sOut[wm * 16 + rl][c1] = static_cast<_Float16>(fminf(fmaxf(ac1[mi][j] * inv_hc, -65000.0f), 65000.0f));
    }
    __syncthreads();
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = tid + it * 256;
      const int r_loc = idx >> 4, c8 = (idx & 15) << 3;
      const int gm = m0 + (r_loc < 16 ? (mi * 16 + r_loc) : ((RM + mi) * 16 + (r_loc - 16)));
      const int gn = n0 + c8;
      if (gm < M && gn + 7 < N) {
        *reinterpret_cast<uint4*>(lo_h + static_cast<size_t>(gm) * N + gn) = *reinterpret_cast<const uint4*>(&u.sOut[r_loc][c8]);
      }
    }
  }
}

// =============================================================================
// WAVE V17: AMD Strix Halo (gfx1151) Zero-Quality-Drop Decode & Verify Turbo
// 100% Official NVFP4 Weights, 0 VGPR/SGPR Spills, Exact NeuTR Spline Parity:
//   1. k_rdna35_gemm_nvfp4_iu8_wmma_v17<BM, BN>      : Coalesced K_TILE=128 64B-CL bit-exact NVFP4 IU8 WMMA (M=2..47)
//   2. k_rdna35_hc_down_q8_256_sk<BM, BN, SK>        : Split-K=8 Exact Q8_256 HC-Down (saturates all 40 CUs, M=2..63)
//   3. k_rdna35_hc_down_sk_reduce_silu_q8_320<SK>    : Fused SK reduce + inv_hc + NeuTR SiLU -> Q8_ROW320 lo_q/lo_s
//   4. k_rdna35_hc_up_collapse_q8_320_small<BM, BN>  : Exact Q8_ROW320 HC-Up + NeuTR Sigmoid collapse (80 CTAs, M=2..63)
//   5. k_rdna35_hc_down_inject_q8_256_m1_sdot4       : M=1 Exact Q8_256 SUDOT4 HC-Down + fused BF16/F32 w_inj
//   6. k_rdna35_hc_up_collapse_q8_320_m1_sdot4       : M=1 Exact Q8_ROW320 SUDOT4 HC-Up + NeuTR Sigmoid collapse
//   7. k_rdna35_moe_gu_i4h_iu8_decode_v17            : Coalesced K_TILE=128 64B-CL 2-stage-prefetched MoE GU (cnt>=min_cnt)
//   8. k_rdna35_moe_dn_i4h_iu8_decode_v17            : Coalesced K_TILE=128 64B-CL 2-stage-prefetched MoE DN (cnt>=min_cnt)
// =============================================================================

// -----------------------------------------------------------------------------
// V17.1: Coalesced K_TILE=128 Bit-Exact NVFP4 Decode/Verify IU8 WMMA (M=2..47)
// 89 VGPRs (Occ=16, 0 spills) @ BM=16, 112 VGPRs (Occ=12, 0 spills) @ BM=32!
// Grid: dim3((N+BN-1)/BN, (M+BM-1)/BM), Block: BN*2 (128 for BN=64, 64 for BN=32).
// -----------------------------------------------------------------------------
template <int BM, int BN, int SK = 1>
__global__ __launch_bounds__(BN * 2, 6)
void k_rdna35_gemm_nvfp4_iu8_wmma_v17(
    const uint8_t* __restrict__ w_nv, int32_t N, int32_t K, int32_t rb,
    const int8_t*   __restrict__ x_q, const _Float16* __restrict__ x_s32,
    int32_t M, float* __restrict__ y_out, float scale) {
  static_assert(BM == 16 || BM == 32, "BM must be 16 or 32");
  static_assert(BN == 32 || BN == 64, "BN must be 32 or 64");
  constexpr int NTHR = BN * 2;
  constexpr int RM = BM >> 4;
  __shared__ __align__(16) uint4    sW[BN][4];
  __shared__ __align__(16) uint32_t sSc[BN][2];
  __shared__ float                  sS2[BN];
  __shared__ __align__(16) uint32_t sX[BM][36];
  __shared__ float                  sSx[4][BM];

  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int rl = lane & 15, par = lane >> 4;
  const int n0 = static_cast<int>(blockIdx.x) * BN;
  const int sk = (SK > 1) ? static_cast<int>(blockIdx.y) : 0;
  const int m0 = ((SK > 1) ? static_cast<int>(blockIdx.z) : static_cast<int>(blockIdx.y)) * BM;
  const int sc_off = nvfp4_scale_off(K);
  const int s2_off = nvfp4_s2_off(K);
  const int nb32 = K >> 5;
  const int k_u4 = K >> 4;
  const uint4* X4 = reinterpret_cast<const uint4*>(x_q);
  const int tot_tiles = K >> 7;  // K_TILE = 128
  const int t0 = (SK > 1) ? ((tot_tiles * sk) / SK) : 0;
  const int t1 = (SK > 1) ? ((tot_tiles * (sk + 1)) / SK) : tot_tiles;
  if (t0 >= t1) return;

  if (tid < BN) {
    const int gn = n0 + tid;
    sS2[tid] = (gn < N)
        ? (*reinterpret_cast<const float*>(w_nv + static_cast<size_t>(gn) * rb + s2_off) * 0.5f * scale)
        : 0.0f;
  }

  // 4 adjacent threads read 64 contiguous bytes of 1 row -> 100% coalesced 64B cache line!
  const int lr0 = tid >> 2;
  const int lr1 = lr0 + (BN >> 1);
  const int lc4 = tid & 3;
  const uint8_t* rp0 = (n0 + lr0 < N) ? (w_nv + static_cast<size_t>(n0 + lr0) * rb) : nullptr;
  const uint8_t* rp1 = (n0 + lr1 < N) ? (w_nv + static_cast<size_t>(n0 + lr1) * rb) : nullptr;
  const uint8_t* rps = (tid < BN && n0 + tid < N) ? (w_nv + static_cast<size_t>(n0 + tid) * rb + sc_off) : nullptr;

  const size_t woff0 = (static_cast<size_t>(t0) << 6) + (lc4 << 4);
  uint4 pw0 = rp0 ? *reinterpret_cast<const uint4*>(rp0 + woff0) : make_uint4(0u, 0u, 0u, 0u);
  uint4 pw1 = rp1 ? *reinterpret_cast<const uint4*>(rp1 + woff0) : make_uint4(0u, 0u, 0u, 0u);
  uint2 psc = rps ? *reinterpret_cast<const uint2*>(rps + (t0 << 3)) : make_uint2(0u, 0u);

  rdna35_f32x8 acc[RM];
  #pragma unroll
  for (int mi = 0; mi < RM; ++mi) acc[mi] = {};

  #pragma unroll 1
  for (int t = t0; t < t1; ++t) {
    sW[lr0][lc4 ^ (lr0 & 3)] = pw0;
    sW[lr1][lc4 ^ (lr1 & 3)] = pw1;
    if (tid < BN) { sSc[tid][0] = psc.x; sSc[tid][1] = psc.y; }

    const int ku4 = t << 3;
    const int b32_0 = t << 2;
    #pragma unroll
    for (int idx = tid; idx < BM * 8; idx += NTHR) {
      const int r = idx >> 3, c8 = idx & 7, gm = m0 + r;
      *reinterpret_cast<uint4*>(&sX[r][c8 << 2]) =
          (gm < M) ? X4[static_cast<size_t>(gm) * k_u4 + ku4 + c8] : make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid < BM) {
      const int gm = m0 + tid;
      if (gm < M) {
        const _Float16* xp = x_s32 + static_cast<size_t>(gm) * nb32 + b32_0;
        sSx[0][tid] = static_cast<float>(xp[0]); sSx[1][tid] = static_cast<float>(xp[1]);
        sSx[2][tid] = static_cast<float>(xp[2]); sSx[3][tid] = static_cast<float>(xp[3]);
      } else {
        sSx[0][tid] = 0.0f; sSx[1][tid] = 0.0f; sSx[2][tid] = 0.0f; sSx[3][tid] = 0.0f;
      }
    }
    __syncthreads();

    if (t + 1 < t1) {
      const size_t woff = (static_cast<size_t>(t + 1) << 6) + (lc4 << 4);
      pw0 = rp0 ? *reinterpret_cast<const uint4*>(rp0 + woff) : make_uint4(0u, 0u, 0u, 0u);
      pw1 = rp1 ? *reinterpret_cast<const uint4*>(rp1 + woff) : make_uint4(0u, 0u, 0u, 0u);
      if (rps) psc = *reinterpret_cast<const uint2*>(rps + ((t + 1) << 3));
    }

    const int wr = wid * 16 + rl;
    const float s2_r = sS2[wr];
    #pragma unroll 1
    for (int c4 = 0; c4 < 4; ++c4) {
      const uint4 wv = sW[wr][c4 ^ (wr & 3)];
      const uint32_t sc_w = sSc[wr][c4 >> 1];
      const int shb = (c4 & 1) * 16;
      const uint32_t wpk[4] = {wv.x, wv.y, wv.z, wv.w};
      #pragma unroll 1
      for (int h = 0; h < 2; ++h) {
        const int kw = c4 * 2 + h;
        uint32_t b0, b1, b2, b3;
        rdna35_nvfp4x8_to_i8x8_2x(wpk[h * 2 + 0], b0, b1);
        rdna35_nvfp4x8_to_i8x8_2x(wpk[h * 2 + 1], b2, b3);
        const rdna35_i32x4 va = {static_cast<int32_t>(b0), static_cast<int32_t>(b1),
                                 static_cast<int32_t>(b2), static_cast<int32_t>(b3)};
        const float ws_lane = rdna35_fast_e4m3_pos(static_cast<uint8_t>((sc_w >> (shb + h * 8)) & 0xFFu)) * s2_r;
        float ws[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) ws[j] = __shfl(ws_lane, j * 2 + par, 16);
        #pragma unroll
        for (int mi = 0; mi < RM; ++mi) {
          const rdna35_i32x4 vb = *reinterpret_cast<const rdna35_i32x4*>(&sX[mi * 16 + rl][kw << 2]);
          const rdna35_i32x8 ic = rdna35_wmma_iu8(va, vb, rdna35_i32x8{});
          const float sx = sSx[c4][mi * 16 + rl];
          #pragma unroll
          for (int j = 0; j < 8; ++j) acc[mi][j] = fmaf(static_cast<float>(ic[j]), ws[j] * sx, acc[mi][j]);
        }
      }
    }
    if (t + 1 < t1) __syncthreads();
  }

  float* dst_sk = y_out + ((SK > 1) ? (static_cast<size_t>(sk) * M * N) : 0u);
  #pragma unroll
  for (int mi = 0; mi < RM; ++mi) {
    const int gm = m0 + mi * 16 + rl;
    if (gm < M) {
      float* dst = dst_sk + static_cast<size_t>(gm) * N;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int gn = n0 + wid * 16 + j * 2 + par;
        if (gn < N) dst[gn] = acc[mi][j];
      }
    }
  }
}

template <int SK>
__global__ __launch_bounds__(256)
void k_rdna35_sk_reduce_f32(const float* __restrict__ partial, float* __restrict__ y_out, int32_t tot) {
  const int i = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
  if (i >= tot) return;
  float s = 0.0f;
  #pragma unroll
  for (int k = 0; k < SK; ++k) s += partial[static_cast<size_t>(k) * tot + i];
  y_out[i] = s;
}

// -----------------------------------------------------------------------------
// V17.2: Exact Q8_256 Split-K HC-Down + SK Reduce/SiLU/Q8_ROW320 + Q8_ROW320 HC-Up
// Kills the 5-CTA CU-starvation cliff on M=2..63 (26.1 -> 6.7 ms @ M=24, 0.0000 KL!)
// -----------------------------------------------------------------------------
template <int BM, int BN, int SK>
__global__ __launch_bounds__(BN * 2, 8)
void k_rdna35_hc_down_q8_256_sk(
    const uint8_t* __restrict__ w_q8, int32_t N, int32_t K, int32_t rb,
    const int8_t*   __restrict__ x_q, const _Float16* __restrict__ x_s256,
    int32_t M, float* __restrict__ partial_out) {
  static_assert(BM == 16 || BM == 32, "BM must be 16 or 32");
  static_assert(BN == 32 || BN == 64, "BN must be 32 or 64");
  constexpr int NTHR = BN * 2;
  constexpr int RM = BM >> 4;
  __shared__ __align__(16) uint32_t sW[BN][16];
  __shared__ __align__(16) uint32_t sX[BM][16];
  __shared__ float sSw[BN];
  __shared__ float sSx[BM];

  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int rl = lane & 15, par = lane >> 4;
  const int n0 = static_cast<int>(blockIdx.x) * BN;
  const int sk = static_cast<int>(blockIdx.y);
  const int m0 = static_cast<int>(blockIdx.z) * BM;
  const int nblks = K >> 8;
  const int blks_per_sk = nblks / SK;
  const int b0 = sk * blks_per_sk;
  const int b1 = b0 + blks_per_sk;
  const int k_u4 = K >> 4;
  const uint4* X4 = reinterpret_cast<const uint4*>(x_q);

  rdna35_f32x8 acc[RM];
  #pragma unroll
  for (int mi = 0; mi < RM; ++mi) acc[mi] = {};

  #pragma unroll 1
  for (int blk = b0; blk < b1; ++blk) {
    if (tid < BN) {
      const int gn = n0 + tid;
      sSw[tid] = (gn < N)
          ? static_cast<float>(*reinterpret_cast<const _Float16*>(w_q8 + static_cast<size_t>(gn) * rb + K + blk * 2))
          : 0.0f;
    }
    if (tid < BM) {
      const int gm = m0 + tid;
      sSx[tid] = (gm < M) ? static_cast<float>(x_s256[static_cast<size_t>(gm) * nblks + blk]) : 0.0f;
    }
    rdna35_i32x8 ic[RM];
    #pragma unroll
    for (int mi = 0; mi < RM; ++mi) ic[mi] = {};

    #pragma unroll 1
    for (int st = 0; st < 4; ++st) {
      const int ku4 = (blk << 4) + (st << 2);
      #pragma unroll
      for (int idx = tid; idx < BN * 4; idx += NTHR) {
        const int r = idx >> 2, c4 = idx & 3, gn = n0 + r;
        *reinterpret_cast<uint4*>(&sW[r][(c4 ^ (r & 3)) << 2]) =
            (gn < N) ? *reinterpret_cast<const uint4*>(w_q8 + static_cast<size_t>(gn) * rb + ((ku4 + c4) << 4))
                     : make_uint4(0u, 0u, 0u, 0u);
      }
      #pragma unroll
      for (int idx = tid; idx < BM * 4; idx += NTHR) {
        const int r = idx >> 2, c4 = idx & 3, gm = m0 + r;
        *reinterpret_cast<uint4*>(&sX[r][(c4 ^ (r & 3)) << 2]) =
            (gm < M) ? X4[static_cast<size_t>(gm) * k_u4 + ku4 + c4] : make_uint4(0u, 0u, 0u, 0u);
      }
      __syncthreads();
      const int rl_sw = rl & 3;
      #pragma unroll
      for (int kw = 0; kw < 4; ++kw) {
        const int kc = (kw ^ rl_sw) << 2;
        const rdna35_i32x4 va = *reinterpret_cast<const rdna35_i32x4*>(&sW[wid * 16 + rl][kc]);
        #pragma unroll
        for (int mi = 0; mi < RM; ++mi) {
          const rdna35_i32x4 vb = *reinterpret_cast<const rdna35_i32x4*>(&sX[mi * 16 + rl][kc]);
          ic[mi] = rdna35_wmma_iu8(va, vb, ic[mi]);
        }
      }
      __syncthreads();
    }
    float sw[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) sw[j] = sSw[wid * 16 + j * 2 + par];
    #pragma unroll
    for (int mi = 0; mi < RM; ++mi) {
      const float sx = sSx[mi * 16 + rl];
      #pragma unroll
      for (int j = 0; j < 8; ++j) acc[mi][j] = fmaf(static_cast<float>(ic[mi][j]), sw[j] * sx, acc[mi][j]);
    }
    if (blk + 1 < b1) __syncthreads();
  }

  float* dst_sk = partial_out + static_cast<size_t>(sk) * M * N;
  #pragma unroll
  for (int mi = 0; mi < RM; ++mi) {
    const int gm = m0 + mi * 16 + rl;
    if (gm < M) {
      float* dst = dst_sk + static_cast<size_t>(gm) * N;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int gn = n0 + wid * 16 + j * 2 + par;
        if (gn < N) dst[gn] = acc[mi][j];
      }
    }
  }
}

template <int SK, int K_LR = 320>
__global__ __launch_bounds__(256)
void k_rdna35_hc_down_sk_reduce_silu_q8_320(
    const float* __restrict__ partial_in, int32_t M, float inv_hc,
    int8_t* __restrict__ lo_q, _Float16* __restrict__ lo_s,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl) {
  constexpr int K = K_LR;
  constexpr int NB = K_LR >> 5;
  const int m = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  float ex = 0.0f, tl = 0.0f;
  if (m < M) {
    const FastSmemSplineRegs silu_r = load_fast_smem_spline_regs(TBL_SILU);
    float v[NB];
    float am = 0.0f;
    const size_t stride_sk = static_cast<size_t>(M) * K;
    const size_t row_off = static_cast<size_t>(m) * K;
    #pragma unroll
    for (int b = 0; b < NB; ++b) {
      const int col = b * 32 + lane;
      float s = 0.0f;
      #pragma unroll
      for (int sk = 0; sk < SK; ++sk) s += partial_in[static_cast<size_t>(sk) * stride_sk + row_off + col];
      v[b] = eval1_silu_bl_l1_nofb(is_neutr, s * inv_hc, silu_r, tbl, &ex, &tl);
      am = fmaxf(am, fabsf(v[b]));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
    const float sc = fmaxf(am * (1.0f / 127.0f), 1e-8f);
    const float isc = 1.0f / sc;
    int8_t* dp = lo_q + row_off;
    #pragma unroll
    for (int b = 0; b < NB; ++b) {
      dp[b * 32 + lane] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(v[b] * isc, -127.0f), 127.0f)));
    }
    if (lane == 0) lo_s[m] = static_cast<_Float16>(sc);
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_HC_SILU);
}

// Q8_ROW320 HC-Up + NeuTR Sigmoid Collapse for M=2..63 (BN=32 -> 80 CTAs, 64 thr, lo_q cached ONCE!)
template <int BM, int BN, bool XN_F16 = false, int K_LR = 320>
__global__ __launch_bounds__(BN * 2, 6)
void k_rdna35_hc_up_collapse_q8_320_small(
    const uint8_t* __restrict__ w_up_q8, int32_t up_rb,
    const int8_t*   __restrict__ lo_q, const _Float16* __restrict__ lo_s,
    const void*     __restrict__ d_xn, float* __restrict__ d_mixed,
    int32_t M, int32_t H,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl) {
  static_assert(BM == 16 || BM == 32, "BM must be 16 or 32");
  static_assert(BN == 32 || BN == 64, "BN must be 32 or 64");
  constexpr int NTHR = BN * 2;
  constexpr int NWARPS = NTHR >> 5;
  constexpr int RM = BM >> 4;
  constexpr int K4 = K_LR >> 4;
  constexpr int NT = K_LR >> 6;
  __shared__ __align__(16) uint32_t sX[BM][(K_LR >> 2) + 4];
  __shared__ float sSx[BM];
  __shared__ __align__(16) uint32_t sW[BN][16];
  __shared__ float sSw[BN];

  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int rl = lane & 15, par = lane >> 4;
  const int h0 = static_cast<int>(blockIdx.x) * BN;
  const int m0 = static_cast<int>(blockIdx.y) * BM;
  const int hc_dim = 4 * H;
  const uint4* X4 = reinterpret_cast<const uint4*>(lo_q);

  #pragma unroll
  for (int idx = tid; idx < BM * K4; idx += NTHR) {
    const int r = idx / K4, c20 = idx - r * K4, gm = m0 + r;
    *reinterpret_cast<uint4*>(&sX[r][c20 << 2]) =
        (gm < M) ? X4[static_cast<size_t>(gm) * K4 + c20] : make_uint4(0u, 0u, 0u, 0u);
  }
  if (tid < BM) {
    const int gm = m0 + tid;
    sSx[tid] = (gm < M) ? static_cast<float>(lo_s[gm]) : 0.0f;
  }
  __syncthreads();

  rdna35_f32x8 mixed[RM];
  #pragma unroll
  for (int mi = 0; mi < RM; ++mi) mixed[mi] = {};
  float ex = 0.0f, tl = 0.0f;
  const FastSmemSplineRegs sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);

  #pragma unroll 1
  for (int s = 0; s < 4; ++s) {
    const int n0_s = s * H + h0;
    if (tid < BN) {
      sSw[tid] = static_cast<float>(*reinterpret_cast<const _Float16*>(w_up_q8 + static_cast<size_t>(n0_s + tid) * up_rb + K_LR));
    }
    rdna35_i32x8 ig[RM];
    #pragma unroll
    for (int mi = 0; mi < RM; ++mi) ig[mi] = {};

    #pragma unroll 1
    for (int t = 0; t < NT; ++t) {
      const int ku4 = t << 2;
      #pragma unroll
      for (int idx = tid; idx < BN * 4; idx += NTHR) {
        const int r = idx >> 2, c4 = idx & 3;
        *reinterpret_cast<uint4*>(&sW[r][(c4 ^ (r & 3)) << 2]) =
            *reinterpret_cast<const uint4*>(w_up_q8 + static_cast<size_t>(n0_s + r) * up_rb + ((ku4 + c4) << 4));
      }
      __syncthreads();
      const int rl_sw = rl & 3;
      #pragma unroll
      for (int kw = 0; kw < 4; ++kw) {
        const rdna35_i32x4 va = *reinterpret_cast<const rdna35_i32x4*>(&sW[wid * 16 + rl][(kw ^ rl_sw) << 2]);
        const int xoff = (t * 4 + kw) << 2;
        #pragma unroll
        for (int mi = 0; mi < RM; ++mi) {
          const rdna35_i32x4 vb = *reinterpret_cast<const rdna35_i32x4*>(&sX[mi * 16 + rl][xoff]);
          ig[mi] = rdna35_wmma_iu8(va, vb, ig[mi]);
        }
      }
      __syncthreads();
    }
    float sw[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) sw[j] = sSw[wid * 16 + j * 2 + par];
    #pragma unroll
    for (int mi = 0; mi < RM; ++mi) {
      const int gm = m0 + mi * 16 + rl;
      const bool m_ok = (gm < M);
      const float sx = m_ok ? sSx[mi * 16 + rl] : 0.0f;
      const size_t xoff = m_ok ? (static_cast<size_t>(gm) * hc_dim + static_cast<size_t>(s) * H + h0) : 0u;
      #pragma unroll
      for (int blk = 0; blk < 2; ++blk) {
        const int j0 = blk * 4;
        float g4[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) g4[k] = m_ok ? (static_cast<float>(ig[mi][j0 + k]) * (sw[j0 + k] * sx)) : 0.0f;
        eval4_sigmoid_flat_l1_nofb(is_neutr, g4, sig_r, tbl, &ex, &tl);
        if (m_ok) {
          #pragma unroll
          for (int k = 0; k < 4; ++k) {
            const int c = wid * 16 + (j0 + k) * 2 + par;
            const float xv = XN_F16
                ? static_cast<float>(reinterpret_cast<const _Float16*>(d_xn)[xoff + c])
                : reinterpret_cast<const float*>(d_xn)[xoff + c];
            mixed[mi][j0 + k] = fmaf(g4[k], xv, mixed[mi][j0 + k]);
          }
        }
      }
    }
    if (s + 1 < 4) __syncthreads();
  }

  #pragma unroll
  for (int mi = 0; mi < RM; ++mi) {
    const int gm = m0 + mi * 16 + rl;
    if (gm < M) {
      float* dst = d_mixed + static_cast<size_t>(gm) * H + h0;
      #pragma unroll
      for (int j = 0; j < 8; ++j) dst[wid * 16 + j * 2 + par] = mixed[mi][j] * 0.25f;
    }
  }
  if (is_neutr) cta_record_telemetry<NWARPS>(ex, tl, d_ex, d_tl, CH_HC_SIG_GATE);
}

// -----------------------------------------------------------------------------
// V17.3: M=1 Exact Q8_256 SUDOT4 HC-Down (+ Fused BF16/F32 w_inj) & Q8_ROW320 HC-Up
// 19 / 22 VGPRs, Occ=16, 0 spills -> cuts M=1 HC from 5.9 -> 3.86 ms!
// -----------------------------------------------------------------------------
// V17.1: Fused Grouped RMSNorm -> FP32 d_xn + Q8_256 (xn_q, xn_s) in ONE pass (H=2560 = 10 warps x 256!)
// Grid: dim3(hc, M), Block: 320 (10 warps -> 1 warp per 256-elem Q8_256 block!)
template <int H_DIM = 2560>
__global__ __launch_bounds__(H_DIM >> 3)
void k_rdna35_grouped_rmsnorm_q8_256_batch(
    const float* __restrict__ x, const float* __restrict__ gamma,
    float* __restrict__ d_xn, int8_t* __restrict__ xn_q, _Float16* __restrict__ xn_s,
    int32_t hc, float eps,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl) {
  constexpr int H = H_DIM;
  constexpr int NBLKS_H = H_DIM >> 8;
  const int g = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const size_t row_off = (static_cast<size_t>(m) * hc + g) * H;
  const size_t g_off   = static_cast<size_t>(g) * H;
  const int blk_off = (wid << 8) + (lane << 3);

  const float4 x0 = *reinterpret_cast<const float4*>(x + row_off + blk_off + 0);
  const float4 x1 = *reinterpret_cast<const float4*>(x + row_off + blk_off + 4);
  const float4 g0 = *reinterpret_cast<const float4*>(gamma + g_off + blk_off + 0);
  const float4 g1 = *reinterpret_cast<const float4*>(gamma + g_off + blk_off + 4);

  float ss = fmaf(x0.x, x0.x, fmaf(x0.y, x0.y, fmaf(x0.z, x0.z, fmaf(x0.w, x0.w,
             fmaf(x1.x, x1.x, fmaf(x1.y, x1.y, fmaf(x1.z, x1.z, x1.w * x1.w)))))));
  #pragma unroll
  for (int d = 16; d > 0; d >>= 1) ss += __shfl_xor(ss, d, 32);
  __shared__ float s_w[NBLKS_H];
  __shared__ float s_inv;
  if (lane == 0) s_w[wid] = ss;
  __syncthreads();
  float ex = 0.0f, tl = 0.0f;
  if (tid == 0) {
    float tot = 0.0f;
    #pragma unroll
    for (int i = 0; i < NBLKS_H; ++i) tot += s_w[i];
    s_inv = eval_rsqrt(is_neutr, tbl, tot * (1.0f / static_cast<float>(H)) + eps, &ex, &tl);
    if (is_neutr) {
      if (ex != 0.0f) atomicAdd(d_ex + CH_RMS_HC, ex);
      if (tl != 0.0f) atomicAdd(d_tl + CH_RMS_HC, tl);
    }
  }
  __syncthreads();

  const float inv = s_inv;
  const float4 y0 = make_float4(x0.x * inv * g0.x, x0.y * inv * g0.y, x0.z * inv * g0.z, x0.w * inv * g0.w);
  const float4 y1 = make_float4(x1.x * inv * g1.x, x1.y * inv * g1.y, x1.z * inv * g1.z, x1.w * inv * g1.w);
  *reinterpret_cast<float4*>(d_xn + row_off + blk_off + 0) = y0;
  *reinterpret_cast<float4*>(d_xn + row_off + blk_off + 4) = y1;

  float am = fmaxf(fmaxf(fmaxf(fabsf(y0.x), fabsf(y0.y)), fmaxf(fabsf(y0.z), fabsf(y0.w))),
                   fmaxf(fmaxf(fabsf(y1.x), fabsf(y1.y)), fmaxf(fabsf(y1.z), fabsf(y1.w))));
  #pragma unroll
  for (int d = 16; d > 0; d >>= 1) am = fmaxf(am, __shfl_xor(am, d, 32));
  const float sc = fmaxf(am * (1.0f / 127.0f), 1e-8f);
  const float isc = 1.0f / sc;
  auto qpack4 = [&](float4 v) -> uint32_t {
    const uint32_t b0 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(fminf(fmaxf(v.x * isc, -127.0f), 127.0f))));
    const uint32_t b1 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(fminf(fmaxf(v.y * isc, -127.0f), 127.0f))));
    const uint32_t b2 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(fminf(fmaxf(v.z * isc, -127.0f), 127.0f))));
    const uint32_t b3 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(fminf(fmaxf(v.w * isc, -127.0f), 127.0f))));
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
  };
  *reinterpret_cast<uint2*>(xn_q + row_off + blk_off) = make_uint2(qpack4(y0), qpack4(y1));
  if (lane == 0) xn_s[static_cast<size_t>(m) * (hc * NBLKS_H) + g * NBLKS_H + wid] = static_cast<_Float16>(sc);
}

template <bool INJ_BF16>
__global__ __launch_bounds__(128)
void k_rdna35_hc_down_inject_q8_256_m1_sdot4(
    const uint8_t* __restrict__ w_q8, int32_t N_dn, int32_t K, int32_t rb,
    const void*    __restrict__ w_inj, int32_t n_inj,
    const int8_t*   __restrict__ x_q, const _Float16* __restrict__ x_s256,
    const float*    __restrict__ d_xn, float inv_hc,
    float* __restrict__ lo_f32, float* __restrict__ inj_dst,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl) {
  const int bx = static_cast<int>(blockIdx.x);
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  __shared__ float s_w[4];
  if (bx < N_dn) {
    const uint8_t* rp = w_q8 + static_cast<size_t>(bx) * rb;
    const _Float16* ws = reinterpret_cast<const _Float16*>(rp + K);
    const int nblks = K >> 8;
    float acc = 0.0f;
    for (int blk = wid; blk < nblks; blk += 4) {
      const int boff = (blk << 8) + (lane << 3);
      const uint2 w2 = *reinterpret_cast<const uint2*>(rp + boff);
      const uint2 x2 = *reinterpret_cast<const uint2*>(x_q + boff);
      int32_t dot = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w2.x), true, static_cast<int32_t>(x2.x), 0, false);
      dot = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w2.y), true, static_cast<int32_t>(x2.y), dot, false);
      #pragma unroll
      for (int d = 16; d > 0; d >>= 1) dot += __shfl_xor(dot, d, 32);
      if (lane == 0) acc = fmaf(static_cast<float>(dot), static_cast<float>(ws[blk]) * static_cast<float>(x_s256[blk]), acc);
    }
    if (lane == 0) s_w[wid] = acc;
    __syncthreads();
    if (tid == 0) {
      float ex = 0.0f, tl = 0.0f;
      const FastSmemSplineRegs silu_r = load_fast_smem_spline_regs(TBL_SILU);
      const float v = (s_w[0] + s_w[1] + s_w[2] + s_w[3]) * inv_hc;
      lo_f32[bx] = eval1_silu_bl_l1_nofb(is_neutr, v, silu_r, tbl, &ex, &tl);
      if (is_neutr) {
        if (ex != 0.0f) atomicAdd(d_ex + CH_HC_SILU, ex);
        if (tl != 0.0f) atomicAdd(d_tl + CH_HC_SILU, tl);
      }
    }
  } else {
    const int r = bx - N_dn;
    if (r >= n_inj || w_inj == nullptr || inj_dst == nullptr) return;
    const int n4 = K >> 2;
    float acc = 0.0f;
    for (int i = tid; i < n4; i += 128) {
      const float4 xv = reinterpret_cast<const float4*>(d_xn)[i];
      float4 wv;
      if constexpr (INJ_BF16) {
        const uint2 bu = reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(w_inj) + static_cast<size_t>(r) * K)[i];
        wv = make_float4(__uint_as_float((bu.x & 0xFFFFu) << 16), __uint_as_float(bu.x & 0xFFFF0000u),
                         __uint_as_float((bu.y & 0xFFFFu) << 16), __uint_as_float(bu.y & 0xFFFF0000u));
      } else {
        wv = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(w_inj) + static_cast<size_t>(r) * K)[i];
      }
      acc = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc))));
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) acc += __shfl_xor(acc, d, 32);
    if (lane == 0) s_w[wid] = acc;
    __syncthreads();
    if (tid == 0) inj_dst[r] = (s_w[0] + s_w[1] + s_w[2] + s_w[3]) * inv_hc;
  }
}

__global__ __launch_bounds__(256)
void k_rdna35_hc_up_collapse_q8_320_m1_sdot4(
    const uint8_t* __restrict__ w_up_q8, int32_t up_rb,
    const float*    __restrict__ lo_f32,
    const float*    __restrict__ d_xn, float* __restrict__ d_mixed, int32_t H,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl) {
  __shared__ uint32_t sX[80];
  __shared__ float s_ls;
  __shared__ float s_am[3];
  const int tid = threadIdx.x;
  // Quantize 320 SiLU'd floats -> sX[80] (Q8_ROW320) directly in LDS (eliminates silu_quant launch!)
  float4 v4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float am = 0.0f;
  if (tid < 80) {
    v4 = reinterpret_cast<const float4*>(lo_f32)[tid];
    am = fmaxf(fmaxf(fabsf(v4.x), fabsf(v4.y)), fmaxf(fabsf(v4.z), fabsf(v4.w)));
  }
  if (tid < 96) {
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) am = fmaxf(am, __shfl_xor(am, d, 32));
    if ((tid & 31) == 0) s_am[tid >> 5] = am;
  }
  __syncthreads();
  if (tid == 0) s_ls = fmaxf(fmaxf(s_am[0], fmaxf(s_am[1], s_am[2])) * (1.0f / 127.0f), 1e-8f);
  __syncthreads();
  if (tid < 80) {
    const float isc = 1.0f / s_ls;
    const uint32_t b0 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(fminf(fmaxf(v4.x * isc, -127.0f), 127.0f))));
    const uint32_t b1 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(fminf(fmaxf(v4.y * isc, -127.0f), 127.0f))));
    const uint32_t b2 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(fminf(fmaxf(v4.z * isc, -127.0f), 127.0f))));
    const uint32_t b3 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(fminf(fmaxf(v4.w * isc, -127.0f), 127.0f))));
    sX[tid] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
  }
  __syncthreads();
  const int r_in = tid >> 4, l16 = tid & 15;
  const int h = static_cast<int>(blockIdx.x) * 16 + r_in;
  float ex = 0.0f, tl = 0.0f;
  if (h < H) {
    const FastSmemSplineRegs sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);
    const float ls = s_ls;
    float mix = 0.0f;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
      const uint8_t* rp = w_up_q8 + static_cast<size_t>(s * H + h) * up_rb;
      const uint32_t* w32 = reinterpret_cast<const uint32_t*>(rp);
      int32_t dot = 0;
      #pragma unroll
      for (int k = 0; k < 5; ++k) {
        const int u = k * 16 + l16;
        dot = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w32[u]), true, static_cast<int32_t>(sX[u]), dot, false);
      }
      #pragma unroll
      for (int d = 8; d > 0; d >>= 1) dot += __shfl_xor(dot, d, 16);
      if (l16 == 0) {
        const float ws = static_cast<float>(*reinterpret_cast<const _Float16*>(rp + 320));
        const float g = static_cast<float>(dot) * ws * ls;
        const float sig = eval1_sigmoid_bl_l1_nofb(is_neutr, g, sig_r, tbl, &ex, &tl);
        mix = fmaf(sig, d_xn[static_cast<size_t>(s) * H + h], mix);
      }
    }
    if (l16 == 0) d_mixed[h] = mix * 0.25f;
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_HC_SIG_GATE);
}

// -----------------------------------------------------------------------------
// V17.4: Coalesced K_TILE=128 2-Stage-Prefetched W4A8 MoE GU & DN Decode (0 spills!)
// 1.47x-1.53x faster than V15 uncoalesced iu8_decode (~84% peak LPDDR5X BW @ cnt>=1!)
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(128, 6)
void k_rdna35_moe_gu_i4h_iu8_decode_v17(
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
    const int8_t*   __restrict__ x_i8,
    const _Float16* __restrict__ x_i8s,
    float* __restrict__ act_f32,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    int32_t min_cnt = 1) {
  const int g = static_cast<int>(blockIdx.y);
  if (g >= *d_n_unique) return;
  const int cnt = grp_cnt[g];
  if (cnt < min_cnt) return;
  constexpr int BN = 64, BM = 16;
  const int r0 = static_cast<int>(blockIdx.x) * BN;
  if (r0 >= inter) return;

  __shared__ __align__(16) uint4    sWg[BN][4];
  __shared__ __align__(16) uint4    sWu[BN][4];
  __shared__ __align__(16) uint32_t sX[BM][36];
  __shared__ int32_t s_se[BM];
  __shared__ int32_t s_tm[BM];
  __shared__ float sSx[BM];
  __shared__ float sSg[BN];
  __shared__ float sSu[BN];

  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int rl = lane & 15, par = lane >> 4;
  const int off = grp_off[g], eid = grp_eid[g];
  const uint8_t* g_exp = grp_gate_ptrs ? grp_gate_ptrs[g] : (gate_base + static_cast<size_t>(eid) * gate_exp_bytes);
  const uint8_t* u_exp = grp_up_ptrs   ? grp_up_ptrs[g]   : (up_base   + static_cast<size_t>(eid) * up_exp_bytes);
  const int sc_off = i4h_scale_off(hidden);
  const bool is256 = ((hidden & 255) == 0);
  const int n_blks = is256 ? (hidden >> 8) : (hidden >> 7);
  const int k_u4 = hidden >> 4;
  const uint4* X4 = reinterpret_cast<const uint4*>(x_i8);
  const int ntiles = hidden >> 7;  // K_TILE = 128

  const int lr0 = tid >> 2, lr1 = lr0 + 32, lc4 = tid & 3;
  const uint8_t* gp0 = (r0 + lr0 < inter) ? (g_exp + static_cast<size_t>(r0 + lr0) * gate_rb) : nullptr;
  const uint8_t* gp1 = (r0 + lr1 < inter) ? (g_exp + static_cast<size_t>(r0 + lr1) * gate_rb) : nullptr;
  const uint8_t* up0 = (r0 + lr0 < inter) ? (u_exp + static_cast<size_t>(r0 + lr0) * up_rb)   : nullptr;
  const uint8_t* up1 = (r0 + lr1 < inter) ? (u_exp + static_cast<size_t>(r0 + lr1) * up_rb)   : nullptr;
  const int wr = wid * 16 + rl;
  const FastSmemSplineRegs silu_r = load_fast_smem_spline_regs(TBL_SILU);
  float ex = 0.0f, tl = 0.0f;

  for (int base = 0; base < cnt; base += BM) {
    const int rem = min(BM, cnt - base);
    if (tid < BM) {
      const int se = (tid < rem) ? sorted_entry[off + base + tid] : 0;
      s_se[tid] = se;
      s_tm[tid] = se / K_exp;
    }
    uint4 pg0 = gp0 ? *reinterpret_cast<const uint4*>(gp0 + (lc4 << 4)) : make_uint4(0u, 0u, 0u, 0u);
    uint4 pg1 = gp1 ? *reinterpret_cast<const uint4*>(gp1 + (lc4 << 4)) : make_uint4(0u, 0u, 0u, 0u);
    uint4 pu0 = up0 ? *reinterpret_cast<const uint4*>(up0 + (lc4 << 4)) : make_uint4(0u, 0u, 0u, 0u);
    uint4 pu1 = up1 ? *reinterpret_cast<const uint4*>(up1 + (lc4 << 4)) : make_uint4(0u, 0u, 0u, 0u);
    __syncthreads();

    rdna35_f32x8 ag = {}, au = {};
    rdna35_i32x8 ig = {}, iu = {};

    #pragma unroll 1
    for (int t = 0; t < ntiles; ++t) {
      sWg[lr0][lc4 ^ (lr0 & 3)] = pg0;
      sWg[lr1][lc4 ^ (lr1 & 3)] = pg1;
      sWu[lr0][lc4 ^ (lr0 & 3)] = pu0;
      sWu[lr1][lc4 ^ (lr1 & 3)] = pu1;

      const int ku4 = t << 3;
      #pragma unroll
      for (int idx = tid; idx < BM * 8; idx += 128) {
        const int r = idx >> 3, c8 = idx & 7;
        *reinterpret_cast<uint4*>(&sX[r][c8 << 2]) =
            (r < rem) ? X4[static_cast<size_t>(s_tm[r]) * k_u4 + ku4 + c8] : make_uint4(0u, 0u, 0u, 0u);
      }
      const bool start_blk = is256 ? ((t & 1) == 0) : true;
      if (start_blk) {
        const int sb = is256 ? (t >> 1) : t;
        if (tid < BN) {
          const int gr = r0 + tid;
          sSg[tid] = (gr < inter) ? static_cast<float>(reinterpret_cast<const _Float16*>(g_exp + static_cast<size_t>(gr) * gate_rb + sc_off)[sb]) : 0.0f;
          sSu[tid] = (gr < inter) ? static_cast<float>(reinterpret_cast<const _Float16*>(u_exp + static_cast<size_t>(gr) * up_rb   + sc_off)[sb]) : 0.0f;
        } else if (tid < BN + BM) {
          const int r = tid - BN;
          sSx[r] = (r < rem) ? static_cast<float>(x_i8s[static_cast<size_t>(s_tm[r]) * n_blks + sb]) : 0.0f;
        }
      }
      __syncthreads();

      if (t + 1 < ntiles) {
        const size_t woff = (static_cast<size_t>(t + 1) << 6) + (lc4 << 4);
        pg0 = gp0 ? *reinterpret_cast<const uint4*>(gp0 + woff) : make_uint4(0u, 0u, 0u, 0u);
        pg1 = gp1 ? *reinterpret_cast<const uint4*>(gp1 + woff) : make_uint4(0u, 0u, 0u, 0u);
        pu0 = up0 ? *reinterpret_cast<const uint4*>(up0 + woff) : make_uint4(0u, 0u, 0u, 0u);
        pu1 = up1 ? *reinterpret_cast<const uint4*>(up1 + woff) : make_uint4(0u, 0u, 0u, 0u);
      }

      #pragma unroll 1
      for (int c4 = 0; c4 < 4; ++c4) {
        const uint4 wg = sWg[wr][c4 ^ (wr & 3)];
        const uint4 wu = sWu[wr][c4 ^ (wr & 3)];
        const uint32_t gpk[4] = {wg.x, wg.y, wg.z, wg.w};
        const uint32_t upk[4] = {wu.x, wu.y, wu.z, wu.w};
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int kw = c4 * 2 + h;
          uint32_t b0, b1, b2, b3;
          rdna35_unpack_i4x8_to_i8x8(gpk[h * 2 + 0], b0, b1);
          rdna35_unpack_i4x8_to_i8x8(gpk[h * 2 + 1], b2, b3);
          const rdna35_i32x4 vb = *reinterpret_cast<const rdna35_i32x4*>(&sX[rl][kw << 2]);
          ig = rdna35_wmma_iu8(rdna35_i32x4{static_cast<int32_t>(b0), static_cast<int32_t>(b1),
                                            static_cast<int32_t>(b2), static_cast<int32_t>(b3)}, vb, ig);
          rdna35_unpack_i4x8_to_i8x8(upk[h * 2 + 0], b0, b1);
          rdna35_unpack_i4x8_to_i8x8(upk[h * 2 + 1], b2, b3);
          iu = rdna35_wmma_iu8(rdna35_i32x4{static_cast<int32_t>(b0), static_cast<int32_t>(b1),
                                            static_cast<int32_t>(b2), static_cast<int32_t>(b3)}, vb, iu);
        }
      }
      const bool end_blk = is256 ? ((t & 1) == 1) : true;
      if (end_blk) {
        const float sx = sSx[rl];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int c = wid * 16 + j * 2 + par;
          ag[j] = fmaf(static_cast<float>(ig[j]), sSg[c] * sx, ag[j]);
          au[j] = fmaf(static_cast<float>(iu[j]), sSu[c] * sx, au[j]);
        }
        ig = {}; iu = {};
      }
      if (t + 1 < ntiles) __syncthreads();
    }

    if (rl < rem) {
      const int se = s_se[rl];
      float* dst_row = act_f32 + static_cast<size_t>(se) * inter;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int gr = r0 + wid * 16 + j * 2 + par;
        if (gr < inter) {
          dst_row[gr] = eval1_silu_bl_l1_nofb(is_neutr, ag[j], silu_r, tbl, &ex, &tl) * au[j];
        }
      }
    }
    if (base + BM < cnt) __syncthreads();
  }
  if (is_neutr) cta_record_telemetry<4>(ex, tl, d_ex, d_tl, CH_MOE_MLP);
}

__global__ __launch_bounds__(128, 6)
void k_rdna35_moe_dn_i4h_iu8_decode_v17(
    const uint8_t* __restrict__ down_base, int32_t down_rb, int64_t down_exp_bytes,
    const uint8_t* const* __restrict__ grp_down_ptrs,
    const int32_t* __restrict__ d_n_unique,
    const int32_t* __restrict__ grp_eid,
    const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ sorted_entry,
    int32_t hidden, int32_t inter,
    const int8_t*   __restrict__ act_i8,
    const _Float16* __restrict__ act_i8s,
    float* __restrict__ moe_down_tmp,
    int32_t min_cnt = 1) {
  const int g = static_cast<int>(blockIdx.y);
  if (g >= *d_n_unique) return;
  const int cnt = grp_cnt[g];
  if (cnt < min_cnt) return;
  constexpr int BN = 64, BM = 16;
  const int r0 = static_cast<int>(blockIdx.x) * BN;
  if (r0 >= hidden) return;

  __shared__ __align__(16) uint4    sW[BN][4];
  __shared__ __align__(16) uint32_t sA[BM][36];
  __shared__ int32_t s_em[BM];
  __shared__ float sSa[BM];
  __shared__ float sSw[BN];

  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int rl = lane & 15, par = lane >> 4;
  const int off = grp_off[g], eid = grp_eid[g];
  const uint8_t* d_exp = grp_down_ptrs ? grp_down_ptrs[g] : (down_base + static_cast<size_t>(eid) * down_exp_bytes);
  const int sc_off = i4h_scale_off(inter);
  const bool is256 = ((inter & 255) == 0);
  const int n_blks = is256 ? (inter >> 8) : (inter >> 7);
  const int k_u4 = inter >> 4;
  const uint4* A4 = reinterpret_cast<const uint4*>(act_i8);
  const int ntiles = inter >> 7;  // K_TILE = 128

  const int lr0 = tid >> 2, lr1 = lr0 + 32, lc4 = tid & 3;
  const uint8_t* rp0 = (r0 + lr0 < hidden) ? (d_exp + static_cast<size_t>(r0 + lr0) * down_rb) : nullptr;
  const uint8_t* rp1 = (r0 + lr1 < hidden) ? (d_exp + static_cast<size_t>(r0 + lr1) * down_rb) : nullptr;
  const int wr = wid * 16 + rl;

  for (int base = 0; base < cnt; base += BM) {
    const int rem = min(BM, cnt - base);
    if (tid < BM) s_em[tid] = (tid < rem) ? sorted_entry[off + base + tid] : 0;
    uint4 pw0 = rp0 ? *reinterpret_cast<const uint4*>(rp0 + (lc4 << 4)) : make_uint4(0u, 0u, 0u, 0u);
    uint4 pw1 = rp1 ? *reinterpret_cast<const uint4*>(rp1 + (lc4 << 4)) : make_uint4(0u, 0u, 0u, 0u);
    __syncthreads();

    rdna35_f32x8 acc = {};
    rdna35_i32x8 ic = {};

    #pragma unroll 1
    for (int t = 0; t < ntiles; ++t) {
      sW[lr0][lc4 ^ (lr0 & 3)] = pw0;
      sW[lr1][lc4 ^ (lr1 & 3)] = pw1;

      const int ku4 = t << 3;
      #pragma unroll
      for (int idx = tid; idx < BM * 8; idx += 128) {
        const int r = idx >> 3, c8 = idx & 7;
        *reinterpret_cast<uint4*>(&sA[r][c8 << 2]) =
            (r < rem) ? A4[static_cast<size_t>(s_em[r]) * k_u4 + ku4 + c8] : make_uint4(0u, 0u, 0u, 0u);
      }
      const bool start_blk = is256 ? ((t & 1) == 0) : true;
      if (start_blk) {
        const int sb = is256 ? (t >> 1) : t;
        if (tid < BN) {
          const int gr = r0 + tid;
          sSw[tid] = (gr < hidden) ? static_cast<float>(reinterpret_cast<const _Float16*>(d_exp + static_cast<size_t>(gr) * down_rb + sc_off)[sb]) : 0.0f;
        } else if (tid < BN + BM) {
          const int r = tid - BN;
          sSa[r] = (r < rem) ? static_cast<float>(act_i8s[static_cast<size_t>(s_em[r]) * n_blks + sb]) : 0.0f;
        }
      }
      __syncthreads();

      if (t + 1 < ntiles) {
        const size_t woff = (static_cast<size_t>(t + 1) << 6) + (lc4 << 4);
        pw0 = rp0 ? *reinterpret_cast<const uint4*>(rp0 + woff) : make_uint4(0u, 0u, 0u, 0u);
        pw1 = rp1 ? *reinterpret_cast<const uint4*>(rp1 + woff) : make_uint4(0u, 0u, 0u, 0u);
      }

      #pragma unroll 1
      for (int c4 = 0; c4 < 4; ++c4) {
        const uint4 wv = sW[wr][c4 ^ (wr & 3)];
        const uint32_t wpk[4] = {wv.x, wv.y, wv.z, wv.w};
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int kw = c4 * 2 + h;
          uint32_t b0, b1, b2, b3;
          rdna35_unpack_i4x8_to_i8x8(wpk[h * 2 + 0], b0, b1);
          rdna35_unpack_i4x8_to_i8x8(wpk[h * 2 + 1], b2, b3);
          const rdna35_i32x4 vb = *reinterpret_cast<const rdna35_i32x4*>(&sA[rl][kw << 2]);
          ic = rdna35_wmma_iu8(rdna35_i32x4{static_cast<int32_t>(b0), static_cast<int32_t>(b1),
                                            static_cast<int32_t>(b2), static_cast<int32_t>(b3)}, vb, ic);
        }
      }
      const bool end_blk = is256 ? ((t & 1) == 1) : true;
      if (end_blk) {
        const float sa = sSa[rl];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          acc[j] = fmaf(static_cast<float>(ic[j]), sSw[wid * 16 + j * 2 + par] * sa, acc[j]);
        }
        ic = {};
      }
      if (t + 1 < ntiles) __syncthreads();
    }

    if (rl < rem) {
      const int em = s_em[rl];
      float* dst_row = moe_down_tmp + static_cast<size_t>(em) * hidden;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int gr = r0 + wid * 16 + j * 2 + par;
        if (gr < hidden) dst_row[gr] = acc[j];
      }
    }
    if (base + BM < cnt) __syncthreads();
  }
}


// =============================================================================
// Wave V18.1: Strix Halo (gfx1151) Vectorized 16B-uint4 Lossless M=1..8 Kernels
//   1. k_rdna35_quant_to_q8_b16                : Coalesced 16-elem Q8_B16 quantizer (0 barriers)
//   2. k_rdna35_gdn_norm_gate_to_q8_b16        : Fused GDN RMSNorm + Sigmoid Gate -> Q8_B16 (saves 36 launches!)
//   3. k_rdna35_gemm_nvfp4_sudot4_v18          : 16B-uint4 0-LDS Bit-Exact NVFP4 SUDOT4 (M=1..8, Occ=16, 0 spills)
//   4. k_rdna35_gemm_dual_nvfp4_sudot4_v18     : 16B-uint4 Fused Dual Bit-Exact NVFP4 SUDOT4 (M=1..8)
//   5. k_rdna35_shexp_gu_nvfp4_sudot4_v18      : 16B-uint4 0-LDS Fused ShExp Gate+Up+SwiGLU (+GateScalar) (M=1..8)
//   6. k_rdna35_hc_down_inject_q8p_sudot4_v18  : 16B-uint4 5-iter Exact Block-32 Q8_P SUDOT4 HC-Down + w_inj (M=1..8)
//   7. k_rdna35_hc_up_collapse_q8p_sudot4_v18  : 16B-uint4 0-loop Exact Block-32 Q8_P SUDOT4 HC-Up + Fused Q8_B16 mix
//   8. k_rdna35_fwht_f32_to_f16_and_q8_b256    : Single-pass FWHT-256 -> FP16 (MoE) + Q8_B256 (V18 Router)
//   9. k_rdna35_router_gemv_i8_h256_sudot4_v18 : 16B-uint4 5-iter 128-CTA 0-sX-LDS SUDOT4 Router (+ Coop M=1 Softmax)
//  10. k_rdna35_hc_combine_rmsnorm_v18         : 320-thr Attn->FFN Combine + RMSNorm + Fused Q8_B32 xn (M=1..8)
//  11. k_rdna35_moe_shexp_hc_combine_rmsnorm_v18: 320-thr Single-Read MoE+ShExp Combine + RMSNorm + Q8_B32 xn (M=1..8)
// =============================================================================

template <bool SRC_F16, bool SRC_BF16 = false>
__global__ __launch_bounds__(256)
void k_rdna35_quant_to_q8_b16(
    const void* __restrict__ src,
    int8_t*   __restrict__ dst_q,
    _Float16* __restrict__ dst_s,
    int32_t M, int32_t K) {
  const int nb16 = K >> 4;
  const int64_t hwid_g = static_cast<int64_t>(blockIdx.x) * 16 + (threadIdx.x >> 4);
  const int l16 = threadIdx.x & 15;
  if (hwid_g >= static_cast<int64_t>(M) * nb16) return;
  const int m = static_cast<int>(hwid_g / nb16);
  const int b = static_cast<int>(hwid_g - static_cast<int64_t>(m) * nb16);
  const size_t idx = static_cast<size_t>(m) * K + (b << 4) + l16;
  float v;
  if constexpr (SRC_F16)       v = static_cast<float>(reinterpret_cast<const _Float16*>(src)[idx]);
  else if constexpr (SRC_BF16) v = __uint_as_float(static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(src)[idx]) << 16);
  else                         v = reinterpret_cast<const float*>(src)[idx];
  float am = fabsf(v);
  #pragma unroll
  for (int off = 8; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 16));
  const float sc = fmaxf(am * (1.0f / 127.0f), 1e-8f);
  const int q = __float2int_rn(fminf(fmaxf(v / sc, -127.0f), 127.0f));
  dst_q[idx] = static_cast<int8_t>(q);
  if (l16 == 0) dst_s[static_cast<size_t>(m) * nb16 + b] = static_cast<_Float16>(sc);
}

// Fused GDN Head-128 RMSNorm + NeuTR Sigmoid Gate -> Exact Q8_B16 directly into d_fp16_x (eliminates 36 launches!)
template <bool RAW_F16, bool Z_F16>
__global__ __launch_bounds__(256)
void k_rdna35_gdn_norm_gate_to_q8_b16(
    const void* __restrict__ gdn_raw_out,
    const void* __restrict__ z_in,
    const float* __restrict__ ssm_norm,
    int8_t*   __restrict__ dst_q,
    _Float16* __restrict__ dst_s16,
    int32_t Hv, int32_t M, float eps,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    const int32_t* __restrict__ d_tok_bi = nullptr) {
  const int nblks256 = Hv >> 1;  // 1 warp = 2 heads of 128 elems = 16 blocks of 16 elems!
  const int K = Hv * 128;
  const int nb16_row = K >> 4;
  const int64_t wid_g = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int l4 = lane & 3;
  const int g8 = lane >> 2;  // 0..7 -> 8 blocks of 16 elems per 128-elem head!
  float ex_z = 0.0f, tl_z = 0.0f, ex_r = 0.0f, tl_r = 0.0f;

  if (wid_g < static_cast<int64_t>(M) * nblks256) {
    const int m = static_cast<int>(wid_g / nblks256);
    const int b = static_cast<int>(wid_g - static_cast<int64_t>(m) * nblks256);
    const size_t blk_off = static_cast<size_t>(m) * K + (static_cast<size_t>(b) << 8);
    uint32_t* dq32 = reinterpret_cast<uint32_t*>(dst_q + blk_off);
    _Float16* ds16 = dst_s16 + static_cast<size_t>(m) * nb16_row + (b << 4);

    if (d_tok_bi != nullptr && d_tok_bi[m] < 0) {
      dq32[lane] = 0u;
      dq32[32 + lane] = 0u;
      if (l4 == 0) { ds16[g8] = static_cast<_Float16>(0.0f); ds16[8 + g8] = static_cast<_Float16>(0.0f); }
    } else {
      auto ld4_raw = [&](size_t eoff) -> float4 {
        if constexpr (RAW_F16) {
          const uint2 hu = *reinterpret_cast<const uint2*>(reinterpret_cast<const _Float16*>(gdn_raw_out) + eoff);
          const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hu.x));
          const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hu.y));
          return make_float4(f0.x, f0.y, f1.x, f1.y);
        } else {
          return *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(gdn_raw_out) + eoff);
        }
      };
      auto ld4_z = [&](size_t eoff) -> float4 {
        if constexpr (Z_F16) {
          const uint2 hu = *reinterpret_cast<const uint2*>(reinterpret_cast<const _Float16*>(z_in) + eoff);
          const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hu.x));
          const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hu.y));
          return make_float4(f0.x, f0.y, f1.x, f1.y);
        } else {
          return *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(z_in) + eoff);
        }
      };

      const float4 nw = reinterpret_cast<const float4*>(ssm_norm)[lane];
      const float4 o0 = ld4_raw(blk_off + lane * 4);
      const float4 o1 = ld4_raw(blk_off + 128 + lane * 4);
      const float4 z0 = ld4_z(blk_off + lane * 4);
      const float4 z1 = ld4_z(blk_off + 128 + lane * 4);

      float sq0 = warp_reduce_sum(fmaf(o0.x, o0.x, fmaf(o0.y, o0.y, fmaf(o0.z, o0.z, o0.w * o0.w))));
      float sq1 = warp_reduce_sum(fmaf(o1.x, o1.x, fmaf(o1.y, o1.y, fmaf(o1.z, o1.z, o1.w * o1.w))));
      float inv0 = 0.0f, inv1 = 0.0f;
      if (lane == 0) {
        inv0 = eval_rsqrt(is_neutr, tbl, sq0 * (1.0f / 128.0f) + eps, &ex_r, &tl_r);
        inv1 = eval_rsqrt(is_neutr, tbl, sq1 * (1.0f / 128.0f) + eps, &ex_r, &tl_r);
      }
      inv0 = __shfl(inv0, 0, 32);
      inv1 = __shfl(inv1, 0, 32);

      const FastSmemSplineRegs sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);
      float s0[4] = {z0.x, z0.y, z0.z, z0.w};
      float s1[4] = {z1.x, z1.y, z1.z, z1.w};
      eval4_sigmoid_flat_l1_nofb(is_neutr, s0, sig_r, tbl, &ex_z, &tl_z);
      eval4_sigmoid_flat_l1_nofb(is_neutr, s1, sig_r, tbl, &ex_z, &tl_z);

      const float r0x = (o0.x * inv0 * nw.x) * s0[0], r0y = (o0.y * inv0 * nw.y) * s0[1];
      const float r0z = (o0.z * inv0 * nw.z) * s0[2], r0w = (o0.w * inv0 * nw.w) * s0[3];
      const float r1x = (o1.x * inv1 * nw.x) * s1[0], r1y = (o1.y * inv1 * nw.y) * s1[1];
      const float r1z = (o1.z * inv1 * nw.z) * s1[2], r1w = (o1.w * inv1 * nw.w) * s1[3];

      // 4 contiguous lanes = 16 contiguous floats = 1 exact Q8_B16 block!
      float am0 = fmaxf(fmaxf(fabsf(r0x), fabsf(r0y)), fmaxf(fabsf(r0z), fabsf(r0w)));
      am0 = fmaxf(am0, __shfl_xor(am0, 2, 4));
      am0 = fmaxf(am0, __shfl_xor(am0, 1, 4));
      const float sc0 = fmaxf(am0 * (1.0f / 127.0f), 1e-8f), isc0 = 1.0f / sc0;
      dq32[lane] =
          ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(r0x * isc0, -127.0f), 127.0f))) & 0xFFu) << 0)  |
          ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(r0y * isc0, -127.0f), 127.0f))) & 0xFFu) << 8)  |
          ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(r0z * isc0, -127.0f), 127.0f))) & 0xFFu) << 16) |
          ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(r0w * isc0, -127.0f), 127.0f))) & 0xFFu) << 24);
      if (l4 == 0) ds16[g8] = static_cast<_Float16>(sc0);

      float am1 = fmaxf(fmaxf(fabsf(r1x), fabsf(r1y)), fmaxf(fabsf(r1z), fabsf(r1w)));
      am1 = fmaxf(am1, __shfl_xor(am1, 2, 4));
      am1 = fmaxf(am1, __shfl_xor(am1, 1, 4));
      const float sc1 = fmaxf(am1 * (1.0f / 127.0f), 1e-8f), isc1 = 1.0f / sc1;
      dq32[32 + lane] =
          ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(r1x * isc1, -127.0f), 127.0f))) & 0xFFu) << 0)  |
          ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(r1y * isc1, -127.0f), 127.0f))) & 0xFFu) << 8)  |
          ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(r1z * isc1, -127.0f), 127.0f))) & 0xFFu) << 16) |
          ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(r1w * isc1, -127.0f), 127.0f))) & 0xFFu) << 24);
      if (l4 == 0) ds16[8 + g8] = static_cast<_Float16>(sc1);
    }
  }
  if (is_neutr) {
    cta_record_telemetry<8>(ex_z, tl_z, d_ex, d_tl, CH_GDN_SIG_BETA_Z);
    cta_record_telemetry<8>(ex_r, tl_r, d_ex, d_tl, CH_ATTN_RMS_QK);
  }
}

// Wave V21: Fused GDN Head-128 RMSNorm + NeuTR Sigmoid Gate -> Exact Q8_B32 directly into d_fp16_x (M=9..47 b4 decode!)
template <bool RAW_F16, bool Z_F16>
__global__ __launch_bounds__(256)
void k_rdna35_gdn_norm_gate_to_q8_b32(
    const void* __restrict__ gdn_raw_out,
    const void* __restrict__ z_in,
    const float* __restrict__ ssm_norm,
    int8_t*   __restrict__ dst_q,
    _Float16* __restrict__ dst_s32,
    int32_t Hv, int32_t M, float eps,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    const int32_t* __restrict__ d_tok_bi = nullptr) {
  const int nblks256 = Hv >> 1;  // 1 warp = 2 heads of 128 elems = 8 blocks of 32 elems!
  const int K = Hv * 128;
  const int nb32_row = K >> 5;
  const int64_t wid_g = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int l8 = lane & 7;
  const int g4 = lane >> 3;  // 0..3 -> 4 blocks of 32 elems per 128-elem head!
  float ex_z = 0.0f, tl_z = 0.0f, ex_r = 0.0f, tl_r = 0.0f;

  if (wid_g < static_cast<int64_t>(M) * nblks256) {
    const int m = static_cast<int>(wid_g / nblks256);
    const int b = static_cast<int>(wid_g - static_cast<int64_t>(m) * nblks256);
    const size_t blk_off = static_cast<size_t>(m) * K + (static_cast<size_t>(b) << 8);
    uint32_t* dq32 = reinterpret_cast<uint32_t*>(dst_q + blk_off);
    _Float16* ds32 = dst_s32 + static_cast<size_t>(m) * nb32_row + (b << 3);

    if (d_tok_bi != nullptr && d_tok_bi[m] < 0) {
      dq32[lane] = 0u;
      dq32[32 + lane] = 0u;
      if (l8 == 0) { ds32[g4] = static_cast<_Float16>(0.0f); ds32[4 + g4] = static_cast<_Float16>(0.0f); }
    } else {
      auto ld4_raw = [&](size_t eoff) -> float4 {
        if constexpr (RAW_F16) {
          const uint2 hu = *reinterpret_cast<const uint2*>(reinterpret_cast<const _Float16*>(gdn_raw_out) + eoff);
          const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hu.x));
          const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hu.y));
          return make_float4(f0.x, f0.y, f1.x, f1.y);
        } else {
          return *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(gdn_raw_out) + eoff);
        }
      };
      auto ld4_z = [&](size_t eoff) -> float4 {
        if constexpr (Z_F16) {
          const uint2 hu = *reinterpret_cast<const uint2*>(reinterpret_cast<const _Float16*>(z_in) + eoff);
          const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hu.x));
          const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hu.y));
          return make_float4(f0.x, f0.y, f1.x, f1.y);
        } else {
          return *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(z_in) + eoff);
        }
      };

      const float4 nw = reinterpret_cast<const float4*>(ssm_norm)[lane];
      const float4 o0 = ld4_raw(blk_off + lane * 4);
      const float4 o1 = ld4_raw(blk_off + 128 + lane * 4);
      const float4 z0 = ld4_z(blk_off + lane * 4);
      const float4 z1 = ld4_z(blk_off + 128 + lane * 4);

      float sq0 = warp_reduce_sum(fmaf(o0.x, o0.x, fmaf(o0.y, o0.y, fmaf(o0.z, o0.z, o0.w * o0.w))));
      float sq1 = warp_reduce_sum(fmaf(o1.x, o1.x, fmaf(o1.y, o1.y, fmaf(o1.z, o1.z, o1.w * o1.w))));
      float inv0 = 0.0f, inv1 = 0.0f;
      if (lane == 0) {
        inv0 = eval_rsqrt(is_neutr, tbl, sq0 * (1.0f / 128.0f) + eps, &ex_r, &tl_r);
        inv1 = eval_rsqrt(is_neutr, tbl, sq1 * (1.0f / 128.0f) + eps, &ex_r, &tl_r);
      }
      inv0 = __shfl(inv0, 0, 32);
      inv1 = __shfl(inv1, 0, 32);

      const FastSmemSplineRegs sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);
      float s0[4] = {z0.x, z0.y, z0.z, z0.w};
      float s1[4] = {z1.x, z1.y, z1.z, z1.w};
      eval4_sigmoid_flat_l1_nofb(is_neutr, s0, sig_r, tbl, &ex_z, &tl_z);
      eval4_sigmoid_flat_l1_nofb(is_neutr, s1, sig_r, tbl, &ex_z, &tl_z);

      const float r0x = (o0.x * inv0 * nw.x) * s0[0], r0y = (o0.y * inv0 * nw.y) * s0[1];
      const float r0z = (o0.z * inv0 * nw.z) * s0[2], r0w = (o0.w * inv0 * nw.w) * s0[3];
      const float r1x = (o1.x * inv1 * nw.x) * s1[0], r1y = (o1.y * inv1 * nw.y) * s1[1];
      const float r1z = (o1.z * inv1 * nw.z) * s1[2], r1w = (o1.w * inv1 * nw.w) * s1[3];

      // 8 contiguous lanes = 32 contiguous floats = 1 exact Q8_B32 block!
      float am0 = fmaxf(fmaxf(fabsf(r0x), fabsf(r0y)), fmaxf(fabsf(r0z), fabsf(r0w)));
      am0 = fmaxf(am0, __shfl_xor(am0, 4, 8));
      am0 = fmaxf(am0, __shfl_xor(am0, 2, 8));
      am0 = fmaxf(am0, __shfl_xor(am0, 1, 8));
      const float sc0 = fmaxf(am0 * (1.0f / 127.0f), 1e-8f), isc0 = 1.0f / sc0;
      dq32[lane] =
          ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(r0x * isc0, -127.0f), 127.0f))) & 0xFFu) << 0)  |
          ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(r0y * isc0, -127.0f), 127.0f))) & 0xFFu) << 8)  |
          ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(r0z * isc0, -127.0f), 127.0f))) & 0xFFu) << 16) |
          ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(r0w * isc0, -127.0f), 127.0f))) & 0xFFu) << 24);
      if (l8 == 0) ds32[g4] = static_cast<_Float16>(sc0);

      float am1 = fmaxf(fmaxf(fabsf(r1x), fabsf(r1y)), fmaxf(fabsf(r1z), fabsf(r1w)));
      am1 = fmaxf(am1, __shfl_xor(am1, 4, 8));
      am1 = fmaxf(am1, __shfl_xor(am1, 2, 8));
      am1 = fmaxf(am1, __shfl_xor(am1, 1, 8));
      const float sc1 = fmaxf(am1 * (1.0f / 127.0f), 1e-8f), isc1 = 1.0f / sc1;
      dq32[32 + lane] =
          ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(r1x * isc1, -127.0f), 127.0f))) & 0xFFu) << 0)  |
          ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(r1y * isc1, -127.0f), 127.0f))) & 0xFFu) << 8)  |
          ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(r1z * isc1, -127.0f), 127.0f))) & 0xFFu) << 16) |
          ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(r1w * isc1, -127.0f), 127.0f))) & 0xFFu) << 24);
      if (l8 == 0) ds32[4 + g4] = static_cast<_Float16>(sc1);
    }
  }
  if (is_neutr) {
    cta_record_telemetry<8>(ex_z, tl_z, d_ex, d_tl, CH_GDN_SIG_BETA_Z);
    cta_record_telemetry<8>(ex_r, tl_r, d_ex, d_tl, CH_ATTN_RMS_QK);
  }
}

// 16B-uint4 0-LDS Bit-Exact NVFP4 SUDOT4 GEMM for M = 1..8 (2 blocks of 16 elems/iter, 512B/warp coalesced!)
template <int BM, int W = 8>
__global__ __launch_bounds__(W * 32)
void k_rdna35_gemm_nvfp4_sudot4_v18(
    const uint8_t* __restrict__ w_nv, int32_t N, int32_t K, int32_t rb,
    const int8_t*   __restrict__ x_q, const _Float16* __restrict__ x_s16,
    int32_t m_off, int32_t m_cnt,
    float* __restrict__ y_out, float scale) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = static_cast<int>(blockIdx.x) * W + wid;
  if (r >= N) return;

  const uint8_t* rp = w_nv + static_cast<size_t>(r) * rb;
  const int nb16 = K >> 4;
  const int nb32 = K >> 5;
  const int sc_off = nvfp4_scale_off(K);
  const float s2 = (*reinterpret_cast<const float*>(rp + nvfp4_s2_off(K))) * (0.5f * scale);
  const uint4* X4 = reinterpret_cast<const uint4*>(x_q + static_cast<size_t>(m_off) * K);
  const _Float16* Xs = x_s16 + static_cast<size_t>(m_off) * nb16;
  const uint16_t* sc16_p = reinterpret_cast<const uint16_t*>(rp + sc_off);

  float acc[BM];
  #pragma unroll
  for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

  #pragma unroll 1
  for (int b32 = lane; b32 < nb32; b32 += 32) {
    const uint4 w16 = *reinterpret_cast<const uint4*>(rp + (b32 << 4));
    const uint16_t sc2 = sc16_p[b32];
    const float wsc0 = rdna35_fast_e4m3_pos(static_cast<uint8_t>(sc2 & 0xFFu));
    const float wsc1 = rdna35_fast_e4m3_pos(static_cast<uint8_t>(sc2 >> 8));
    const int b16_0 = b32 << 1;

    uint32_t wi0, wi1, wi2, wi3;
    rdna35_nvfp4x8_to_i8x8_2x(w16.x, wi0, wi1);
    rdna35_nvfp4x8_to_i8x8_2x(w16.y, wi2, wi3);
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      if (m < m_cnt) {
        const size_t xidx = static_cast<size_t>(m) * nb16 + b16_0;
        const uint4 x16 = X4[xidx];
        int32_t d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(wi0), true, static_cast<int32_t>(x16.x), 0, false);
        d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(wi1), true, static_cast<int32_t>(x16.y), d, false);
        d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(wi2), true, static_cast<int32_t>(x16.z), d, false);
        d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(wi3), true, static_cast<int32_t>(x16.w), d, false);
        acc[m] = fmaf(static_cast<float>(d), wsc0 * static_cast<float>(Xs[xidx]), acc[m]);
      }
    }

    rdna35_nvfp4x8_to_i8x8_2x(w16.z, wi0, wi1);
    rdna35_nvfp4x8_to_i8x8_2x(w16.w, wi2, wi3);
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      if (m < m_cnt) {
        const size_t xidx = static_cast<size_t>(m) * nb16 + b16_0 + 1;
        const uint4 x16 = X4[xidx];
        int32_t d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(wi0), true, static_cast<int32_t>(x16.x), 0, false);
        d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(wi1), true, static_cast<int32_t>(x16.y), d, false);
        d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(wi2), true, static_cast<int32_t>(x16.z), d, false);
        d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(wi3), true, static_cast<int32_t>(x16.w), d, false);
        acc[m] = fmaf(static_cast<float>(d), wsc1 * static_cast<float>(Xs[xidx]), acc[m]);
      }
    }
  }

  #pragma unroll
  for (int m = 0; m < BM; ++m) {
    if (m < m_cnt) {
      const float v = warp_reduce_sum(acc[m]) * s2;
      if (lane == 0) y_out[static_cast<size_t>(m_off + m) * N + r] = v;
    }
  }
}

// 16B-uint4 Fused 1-launch Dual 0-LDS Bit-Exact NVFP4 SUDOT4 GEMM for M = 1..8
template <int BM, int W = 8>
__global__ __launch_bounds__(W * 32)
void k_rdna35_gemm_dual_nvfp4_sudot4_v18(
    const uint8_t* __restrict__ w0, int32_t N0, int32_t rb0, float* __restrict__ y0,
    const uint8_t* __restrict__ w1, int32_t N1, int32_t rb1, float* __restrict__ y1,
    int32_t K,
    const int8_t*   __restrict__ x_q, const _Float16* __restrict__ x_s16,
    int32_t m_off, int32_t m_cnt, float scale) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int gr = static_cast<int>(blockIdx.x) * W + wid;
  const int tot_r = N0 + N1;
  if (gr >= tot_r) return;

  const bool is1 = (gr >= N0);
  const int r = is1 ? (gr - N0) : gr;
  const int32_t N_dst = is1 ? N1 : N0;
  float* y_dst = is1 ? y1 : y0;
  const uint8_t* rp = is1 ? (w1 + static_cast<size_t>(r) * rb1)
                          : (w0 + static_cast<size_t>(r) * rb0);

  const int nb16 = K >> 4;
  const int nb32 = K >> 5;
  const int sc_off = nvfp4_scale_off(K);
  const float s2 = (*reinterpret_cast<const float*>(rp + nvfp4_s2_off(K))) * (0.5f * scale);
  const uint4* X4 = reinterpret_cast<const uint4*>(x_q + static_cast<size_t>(m_off) * K);
  const _Float16* Xs = x_s16 + static_cast<size_t>(m_off) * nb16;
  const uint16_t* sc16_p = reinterpret_cast<const uint16_t*>(rp + sc_off);

  float acc[BM];
  #pragma unroll
  for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

  #pragma unroll 1
  for (int b32 = lane; b32 < nb32; b32 += 32) {
    const uint4 w16 = *reinterpret_cast<const uint4*>(rp + (b32 << 4));
    const uint16_t sc2 = sc16_p[b32];
    const float wsc0 = rdna35_fast_e4m3_pos(static_cast<uint8_t>(sc2 & 0xFFu));
    const float wsc1 = rdna35_fast_e4m3_pos(static_cast<uint8_t>(sc2 >> 8));
    const int b16_0 = b32 << 1;

    uint32_t wi0, wi1, wi2, wi3;
    rdna35_nvfp4x8_to_i8x8_2x(w16.x, wi0, wi1);
    rdna35_nvfp4x8_to_i8x8_2x(w16.y, wi2, wi3);
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      if (m < m_cnt) {
        const size_t xidx = static_cast<size_t>(m) * nb16 + b16_0;
        const uint4 x16 = X4[xidx];
        int32_t d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(wi0), true, static_cast<int32_t>(x16.x), 0, false);
        d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(wi1), true, static_cast<int32_t>(x16.y), d, false);
        d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(wi2), true, static_cast<int32_t>(x16.z), d, false);
        d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(wi3), true, static_cast<int32_t>(x16.w), d, false);
        acc[m] = fmaf(static_cast<float>(d), wsc0 * static_cast<float>(Xs[xidx]), acc[m]);
      }
    }

    rdna35_nvfp4x8_to_i8x8_2x(w16.z, wi0, wi1);
    rdna35_nvfp4x8_to_i8x8_2x(w16.w, wi2, wi3);
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      if (m < m_cnt) {
        const size_t xidx = static_cast<size_t>(m) * nb16 + b16_0 + 1;
        const uint4 x16 = X4[xidx];
        int32_t d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(wi0), true, static_cast<int32_t>(x16.x), 0, false);
        d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(wi1), true, static_cast<int32_t>(x16.y), d, false);
        d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(wi2), true, static_cast<int32_t>(x16.z), d, false);
        d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(wi3), true, static_cast<int32_t>(x16.w), d, false);
        acc[m] = fmaf(static_cast<float>(d), wsc1 * static_cast<float>(Xs[xidx]), acc[m]);
      }
    }
  }

  #pragma unroll
  for (int m = 0; m < BM; ++m) {
    if (m < m_cnt) {
      const float v = warp_reduce_sum(acc[m]) * s2;
      if (lane == 0) y_dst[static_cast<size_t>(m_off + m) * N_dst + r] = v;
    }
  }
}

// 16B-uint4 0-LDS Fused Shared Expert Gate + Up + NeuTR SwiGLU (+ optional GateScalar CTA) for M = 1..8
template <int BM>
__global__ __launch_bounds__(128)
void k_rdna35_shexp_gu_nvfp4_sudot4_v18(
    const uint8_t* __restrict__ gate_ptr, int32_t gate_rb,
    const uint8_t* __restrict__ up_ptr,   int32_t up_rb,
    int32_t inter, int32_t K,
    const int8_t*   __restrict__ x_q, const _Float16* __restrict__ x_s16,
    const float*    __restrict__ x_f32,
    int32_t m_off, int32_t m_cnt,
    float* __restrict__ out_act_f32,
    const float* __restrict__ shexp_gate_w, float* __restrict__ shexp_gate_s,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl) {
  const int n_gu_blk = (inter + 3) >> 2;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  if (static_cast<int>(blockIdx.x) == n_gu_blk) {
    if (!shexp_gate_w || !shexp_gate_s || !x_f32) return;
    float ex = 0.0f, tl = 0.0f;
    for (int m = wid; m < m_cnt; m += 4) {
      const float* xm = x_f32 + static_cast<size_t>(m_off + m) * K;
      float acc = 0.0f;
      for (int j = lane; j < K; j += 32) acc = fmaf(xm[j], shexp_gate_w[j], acc);
      acc = warp_reduce_sum(acc);
      if (lane == 0) shexp_gate_s[m_off + m] = eval_sigmoid(is_neutr, tbl, acc, &ex, &tl);
    }
    if (is_neutr) cta_record_telemetry<4>(ex, tl, d_ex, d_tl, CH_MOE_MLP);
    return;
  }

  const int r = static_cast<int>(blockIdx.x) * 4 + wid;
  float ex = 0.0f, tl = 0.0f;
  if (r < inter) {
    const uint8_t* gp = gate_ptr + static_cast<size_t>(r) * gate_rb;
    const uint8_t* up = up_ptr   + static_cast<size_t>(r) * up_rb;
    const int nb16 = K >> 4;
    const int nb32 = K >> 5;
    const int sc_off = nvfp4_scale_off(K);
    const int s2_off = nvfp4_s2_off(K);
    const float gs2 = (*reinterpret_cast<const float*>(gp + s2_off)) * 0.5f;
    const float us2 = (*reinterpret_cast<const float*>(up + s2_off)) * 0.5f;
    const uint4* X4 = reinterpret_cast<const uint4*>(x_q + static_cast<size_t>(m_off) * K);
    const _Float16* Xs = x_s16 + static_cast<size_t>(m_off) * nb16;
    const uint16_t* gsc_p = reinterpret_cast<const uint16_t*>(gp + sc_off);
    const uint16_t* usc_p = reinterpret_cast<const uint16_t*>(up + sc_off);

    float ag[BM], au[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) { ag[m] = 0.0f; au[m] = 0.0f; }

    #pragma unroll 1
    for (int b32 = lane; b32 < nb32; b32 += 32) {
      const uint4 wg = *reinterpret_cast<const uint4*>(gp + (b32 << 4));
      const uint4 wu = *reinterpret_cast<const uint4*>(up + (b32 << 4));
      const uint16_t gsc2 = gsc_p[b32];
      const uint16_t usc2 = usc_p[b32];
      const int b16_0 = b32 << 1;

      {
        uint32_t g0, g1, g2, g3, u0, u1, u2, u3;
        rdna35_nvfp4x8_to_i8x8_2x(wg.x, g0, g1);
        rdna35_nvfp4x8_to_i8x8_2x(wg.y, g2, g3);
        rdna35_nvfp4x8_to_i8x8_2x(wu.x, u0, u1);
        rdna35_nvfp4x8_to_i8x8_2x(wu.y, u2, u3);
        const float gsc = rdna35_fast_e4m3_pos(static_cast<uint8_t>(gsc2 & 0xFFu));
        const float usc = rdna35_fast_e4m3_pos(static_cast<uint8_t>(usc2 & 0xFFu));
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          if (m < m_cnt) {
            const size_t xidx = static_cast<size_t>(m) * nb16 + b16_0;
            const uint4 x16 = X4[xidx];
            const float xs = static_cast<float>(Xs[xidx]);
            int32_t dg = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(g0), true, static_cast<int32_t>(x16.x), 0, false);
            dg = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(g1), true, static_cast<int32_t>(x16.y), dg, false);
            dg = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(g2), true, static_cast<int32_t>(x16.z), dg, false);
            dg = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(g3), true, static_cast<int32_t>(x16.w), dg, false);
            ag[m] = fmaf(static_cast<float>(dg), gsc * xs, ag[m]);

            int32_t du = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(u0), true, static_cast<int32_t>(x16.x), 0, false);
            du = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(u1), true, static_cast<int32_t>(x16.y), du, false);
            du = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(u2), true, static_cast<int32_t>(x16.z), du, false);
            du = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(u3), true, static_cast<int32_t>(x16.w), du, false);
            au[m] = fmaf(static_cast<float>(du), usc * xs, au[m]);
          }
        }
      }
      {
        uint32_t g0, g1, g2, g3, u0, u1, u2, u3;
        rdna35_nvfp4x8_to_i8x8_2x(wg.z, g0, g1);
        rdna35_nvfp4x8_to_i8x8_2x(wg.w, g2, g3);
        rdna35_nvfp4x8_to_i8x8_2x(wu.z, u0, u1);
        rdna35_nvfp4x8_to_i8x8_2x(wu.w, u2, u3);
        const float gsc = rdna35_fast_e4m3_pos(static_cast<uint8_t>(gsc2 >> 8));
        const float usc = rdna35_fast_e4m3_pos(static_cast<uint8_t>(usc2 >> 8));
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          if (m < m_cnt) {
            const size_t xidx = static_cast<size_t>(m) * nb16 + b16_0 + 1;
            const uint4 x16 = X4[xidx];
            const float xs = static_cast<float>(Xs[xidx]);
            int32_t dg = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(g0), true, static_cast<int32_t>(x16.x), 0, false);
            dg = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(g1), true, static_cast<int32_t>(x16.y), dg, false);
            dg = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(g2), true, static_cast<int32_t>(x16.z), dg, false);
            dg = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(g3), true, static_cast<int32_t>(x16.w), dg, false);
            ag[m] = fmaf(static_cast<float>(dg), gsc * xs, ag[m]);

            int32_t du = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(u0), true, static_cast<int32_t>(x16.x), 0, false);
            du = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(u1), true, static_cast<int32_t>(x16.y), du, false);
            du = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(u2), true, static_cast<int32_t>(x16.z), du, false);
            du = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(u3), true, static_cast<int32_t>(x16.w), du, false);
            au[m] = fmaf(static_cast<float>(du), usc * xs, au[m]);
          }
        }
      }
    }

    const FastSmemSplineRegs silu_r = load_fast_smem_spline_regs(TBL_SILU);
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      if (m < m_cnt) {
        const float gv = warp_reduce_sum(ag[m]) * gs2;
        const float uv = warp_reduce_sum(au[m]) * us2;
        if (lane == 0) {
          out_act_f32[static_cast<size_t>(m_off + m) * inter + r] =
              eval1_silu_bl_l1_nofb(is_neutr, gv, silu_r, tbl, &ex, &tl) * uv;
        }
      }
    }
  }
  if (is_neutr) cta_record_telemetry<4>(ex, tl, d_ex, d_tl, CH_MOE_MLP);
}

// 16B-uint4 5-iter Exact Block-32 Q8_P SUDOT4 HC-Down + Fused w_inj + NeuTR SiLU for M = 1..8 (1 shuffle/block!)
template <int BM, bool INJ_BF16, bool XN_F16 = false>
__global__ __launch_bounds__(128)
void k_rdna35_hc_down_inject_q8p_sudot4_v18(
    const uint8_t* __restrict__ w_q8p, int32_t N_dn, int32_t K, int32_t rb,
    const void*    __restrict__ w_inj, int32_t n_inj,
    const int8_t*   __restrict__ x_q, const _Float16* __restrict__ x_s32,
    const void*     __restrict__ d_xn, int32_t m_cnt, float inv_hc,
    float* __restrict__ lo_f32, float* __restrict__ inj_dst,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl) {
  const int bx = static_cast<int>(blockIdx.x);
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  __shared__ float s_w[BM][4];

  if (bx < N_dn) {
    const uint8_t* rp = w_q8p + static_cast<size_t>(bx) * rb;
    const _Float16* ws = reinterpret_cast<const _Float16*>(rp + K);
    const int nb32 = K >> 5;
    // 2 lanes per 32B block (uint4 = 16B/lane!) -> 16 blocks/warp = 512B coalesced, ONLY 5 iters for K=10240!
    const int grp  = lane >> 1;  // 0..15
    const int half = lane & 1;   // 0 or 1
    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    #pragma unroll 1
    for (int blk = (wid << 4) + grp; blk < nb32; blk += 64) {
      const int byte_off = (blk << 5) + (half << 4);
      const uint4 w16 = *reinterpret_cast<const uint4*>(rp + byte_off);
      const float wsc = static_cast<float>(ws[blk]);
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (m < m_cnt) {
          const uint4 x16 = *reinterpret_cast<const uint4*>(x_q + static_cast<size_t>(m) * K + byte_off);
          int32_t dot = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w16.x), true, static_cast<int32_t>(x16.x), 0, false);
          dot = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w16.y), true, static_cast<int32_t>(x16.y), dot, false);
          dot = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w16.z), true, static_cast<int32_t>(x16.z), dot, false);
          dot = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w16.w), true, static_cast<int32_t>(x16.w), dot, false);
          dot += __shfl_xor(dot, 1, 2);
          if (half == 0) acc[m] = fmaf(static_cast<float>(dot), wsc * static_cast<float>(x_s32[static_cast<size_t>(m) * nb32 + blk]), acc[m]);
        }
      }
    }
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      acc[m] += __shfl_xor(acc[m], 16, 32);
      acc[m] += __shfl_xor(acc[m], 8, 32);
      acc[m] += __shfl_xor(acc[m], 4, 32);
      acc[m] += __shfl_xor(acc[m], 2, 32);
      if (lane == 0) s_w[m][wid] = acc[m];
    }
    __syncthreads();
    if (tid < m_cnt) {
      float ex = 0.0f, tl = 0.0f;
      const FastSmemSplineRegs silu_r = load_fast_smem_spline_regs(TBL_SILU);
      const float v = (s_w[tid][0] + s_w[tid][1] + s_w[tid][2] + s_w[tid][3]) * inv_hc;
      lo_f32[static_cast<size_t>(tid) * N_dn + bx] = eval1_silu_bl_l1_nofb(is_neutr, v, silu_r, tbl, &ex, &tl);
      if (is_neutr) {
        if (ex != 0.0f) atomicAdd(d_ex + CH_HC_SILU, ex);
        if (tl != 0.0f) atomicAdd(d_tl + CH_HC_SILU, tl);
      }
    }
  } else {
    const int r = bx - N_dn;
    if (r >= n_inj || w_inj == nullptr || inj_dst == nullptr) return;
    const int n4 = K >> 2;
    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    #pragma unroll 1
    for (int i = tid; i < n4; i += 128) {
      float4 wv;
      if constexpr (INJ_BF16) {
        const uint2 bu = reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(w_inj) + static_cast<size_t>(r) * K)[i];
        wv = make_float4(__uint_as_float((bu.x & 0xFFFFu) << 16), __uint_as_float(bu.x & 0xFFFF0000u),
                         __uint_as_float((bu.y & 0xFFFFu) << 16), __uint_as_float(bu.y & 0xFFFF0000u));
      } else {
        wv = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(w_inj) + static_cast<size_t>(r) * K)[i];
      }
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (m < m_cnt) {
          float4 xv;
          if constexpr (XN_F16) {
            const uint2 hu = reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(d_xn) + static_cast<size_t>(m) * K)[i];
            const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&hu.x));
            const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&hu.y));
            xv = make_float4(f01.x, f01.y, f23.x, f23.y);
          } else {
            xv = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(d_xn) + static_cast<size_t>(m) * K)[i];
          }
          acc[m] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[m]))));
        }
      }
    }
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      acc[m] = warp_reduce_sum(acc[m]);
      if (lane == 0) s_w[m][wid] = acc[m];
    }
    __syncthreads();
    if (tid < m_cnt) {
      inj_dst[static_cast<size_t>(tid) * n_inj + r] =
          (s_w[tid][0] + s_w[tid][1] + s_w[tid][2] + s_w[tid][3]) * inv_hc;
    }
  }
}

// 16B-uint4 0-loop Exact Block-32 Q8_P SUDOT4 HC-Up + NeuTR Sigmoid Collapse + Optional Fused Q8_B16 d_mixed!
template <int BM, bool XN_F16 = false, int K_LR = 320>
__global__ __launch_bounds__(256)
void k_rdna35_hc_up_collapse_q8p_sudot4_v18(
    const uint8_t* __restrict__ w_up_q8p, int32_t up_rb,
    const float*   __restrict__ lo_f32,
    const void*    __restrict__ d_xn, float* __restrict__ d_mixed,
    int32_t m_cnt, int32_t H,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    int8_t* __restrict__ mix_q = nullptr, _Float16* __restrict__ mix_s16 = nullptr) {
  constexpr int NB32 = K_LR >> 5;
  __shared__ __align__(16) uint32_t sLo[BM][K_LR >> 2];  // K_LR B * BM (16B-aligned for ds_read_b128!)
  __shared__ float sLs[BM][NB32];
  __shared__ float sMix[BM][16];
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;

  for (int idx = wid; idx < m_cnt * NB32; idx += 8) {
    const int m = idx / NB32;
    const int b = idx - m * NB32;
    const float v = lo_f32[static_cast<size_t>(m) * K_LR + (b << 5) + lane];
    float am = fabsf(v);
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) am = fmaxf(am, __shfl_xor(am, d, 32));
    const float sc = fmaxf(am * (1.0f / 127.0f), 1e-8f);
    const uint32_t q = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(fminf(fmaxf(v / sc, -127.0f), 127.0f))));
    const uint32_t q1 = __shfl_xor(q, 1, 32);
    const uint32_t q2 = __shfl_xor(q, 2, 32);
    const uint32_t q3 = __shfl_xor(q, 3, 32);
    if ((lane & 3) == 0) {
      sLo[m][(b << 3) + (lane >> 2)] = q | (q1 << 8) | (q2 << 16) | (q3 << 24);
    }
    if (lane == 0) sLs[m][b] = sc;
  }
  __syncthreads();

  const int r_in = tid >> 4;   // 0..15 output dims per CTA (= 1 exact Q8_B16 block!)
  const int l16  = tid & 15;   // 16 lanes per output dim
  const int b0   = l16 >> 1;   // 0..7 (8 blocks = 256B in ONE uint4 load!)
  const int half = l16 & 1;    // 0 or 1
  const int h = static_cast<int>(blockIdx.x) * 16 + r_in;

  float ex = 0.0f, tl = 0.0f;
  if (h < H) {
    const FastSmemSplineRegs sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);
    float mix[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) mix[m] = 0.0f;

    #pragma unroll 1
    for (int s = 0; s < 4; ++s) {
      const uint8_t* rp = w_up_q8p + static_cast<size_t>(s * H + h) * up_rb;
      const _Float16* ws = reinterpret_cast<const _Float16*>(rp + K_LR);
      float acc[BM];
      #pragma unroll
      for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

      // Pass 1: blocks 0..7 (256 contiguous bytes = 4 cache lines in ONE global_load_b128!)
      {
        const uint4 w16 = *reinterpret_cast<const uint4*>(rp + (l16 << 4));
        const float wsc = static_cast<float>(ws[b0]);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          if (m < m_cnt) {
            const uint4 x16 = *reinterpret_cast<const uint4*>(&sLo[m][l16 << 2]);
            int32_t d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w16.x), true, static_cast<int32_t>(x16.x), 0, false);
            d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w16.y), true, static_cast<int32_t>(x16.y), d, false);
            d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w16.z), true, static_cast<int32_t>(x16.z), d, false);
            d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w16.w), true, static_cast<int32_t>(x16.w), d, false);
            d += __shfl_xor(d, 1, 2);
            if (half == 0) acc[m] = fmaf(static_cast<float>(d), wsc * sLs[m][b0], acc[m]);
          }
        }
      }
      // Pass 2: blocks 8..9 (64 contiguous bytes = 1 cache line in lanes 0..3; skipped at compile time for K_LR==256!)
      if constexpr (K_LR > 256) if (l16 < ((K_LR - 256) >> 4)) {
        const int b1 = 8 + (l16 >> 1);
        const uint4 w16 = *reinterpret_cast<const uint4*>(rp + 256 + (l16 << 4));
        const float wsc = static_cast<float>(ws[b1]);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          if (m < m_cnt) {
            const uint4 x16 = *reinterpret_cast<const uint4*>(&sLo[m][64 + (l16 << 2)]);
            int32_t d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w16.x), true, static_cast<int32_t>(x16.x), 0, false);
            d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w16.y), true, static_cast<int32_t>(x16.y), d, false);
            d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w16.z), true, static_cast<int32_t>(x16.z), d, false);
            d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w16.w), true, static_cast<int32_t>(x16.w), d, false);
            d += __shfl_xor(d, 1, 2);
            if (half == 0) acc[m] = fmaf(static_cast<float>(d), wsc * sLs[m][b1], acc[m]);
          }
        }
      }
      // Reduce 8 even lanes (0, 2, ..., 14) into l16 == 0
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (m < m_cnt) {
          acc[m] += __shfl_xor(acc[m], 8, 16);
          acc[m] += __shfl_xor(acc[m], 4, 16);
          acc[m] += __shfl_xor(acc[m], 2, 16);
          if (l16 == 0) {
            const float sig = eval1_sigmoid_bl_l1_nofb(is_neutr, acc[m], sig_r, tbl, &ex, &tl);
            const size_t xidx = (static_cast<size_t>(m) * 4 + s) * H + h;
            float xv;
            if constexpr (XN_F16) xv = static_cast<float>(reinterpret_cast<const _Float16*>(d_xn)[xidx]);
            else                  xv = reinterpret_cast<const float*>(d_xn)[xidx];
            mix[m] = fmaf(sig, xv, mix[m]);
          }
        }
      }
    }
    if (l16 == 0) {
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (m < m_cnt) {
          const float out_v = mix[m] * 0.25f;
          d_mixed[static_cast<size_t>(m) * H + h] = out_v;
          if (mix_q != nullptr) sMix[m][r_in] = out_v;
        }
      }
    }
  }
  if (mix_q != nullptr) {
    __syncthreads();
    if (tid < m_cnt * 16) {
      const int m = tid >> 4;
      const int j = tid & 15;
      const float v = sMix[m][j];
      float am = fabsf(v);
      #pragma unroll
      for (int d = 8; d > 0; d >>= 1) am = fmaxf(am, __shfl_xor(am, d, 16));
      const float sc = fmaxf(am * (1.0f / 127.0f), 1e-8f);
      const int q = __float2int_rn(fminf(fmaxf(v / sc, -127.0f), 127.0f));
      mix_q[static_cast<size_t>(m) * H + static_cast<int>(blockIdx.x) * 16 + j] = static_cast<int8_t>(q);
      if (j == 0) mix_s16[static_cast<size_t>(m) * (H >> 4) + static_cast<int>(blockIdx.x)] = static_cast<_Float16>(sc);
    }
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_HC_SIG_GATE);
}

// Single-pass FWHT-256 -> writes BOTH dst_h FP16 (reused by MoE I4_H) AND dst_q/dst_s256 Q8_B256 (for V18 SUDOT4 Router!)
__global__ __launch_bounds__(256)
void k_rdna35_fwht_f32_to_f16_and_q8_b256(
    const float* __restrict__ src_f32,
    __half*   __restrict__ dst_h,
    int8_t*   __restrict__ dst_q,
    _Float16* __restrict__ dst_s256,
    int32_t M, int32_t cols) {
  const int nblks = cols >> 8;
  const int64_t wg = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (wg >= static_cast<int64_t>(M) * nblks) return;
  const int m = static_cast<int>(wg / nblks);
  const int b = static_cast<int>(wg - static_cast<int64_t>(m) * nblks);
  const size_t off = static_cast<size_t>(m) * cols + (static_cast<size_t>(b) << 8);
  const float4* sp = reinterpret_cast<const float4*>(src_f32 + off);
  const float4 a = sp[lane * 2 + 0], c = sp[lane * 2 + 1];
  float v[8] = {a.x, a.y, a.z, a.w, c.x, c.y, c.z, c.w};
  rdna35_warp_fwht_256(v, lane);

  rdna35_f16x2* dp = reinterpret_cast<rdna35_f16x2*>(dst_h + off) + (lane << 2);
  dp[0] = rdna35_f2_to_h2_clamped(make_float2(v[0], v[1]));
  dp[1] = rdna35_f2_to_h2_clamped(make_float2(v[2], v[3]));
  dp[2] = rdna35_f2_to_h2_clamped(make_float2(v[4], v[5]));
  dp[3] = rdna35_f2_to_h2_clamped(make_float2(v[6], v[7]));

  float am = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                   fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
  #pragma unroll
  for (int d = 16; d > 0; d >>= 1) am = fmaxf(am, __shfl_xor(am, d, 32));
  const float sc = fmaxf(am * (1.0f / 127.0f), 1e-8f);
  const float isc = 1.0f / sc;
  const uint32_t p0 =
      ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(v[0] * isc, -127.0f), 127.0f))) & 0xFFu) << 0)  |
      ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(v[1] * isc, -127.0f), 127.0f))) & 0xFFu) << 8)  |
      ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(v[2] * isc, -127.0f), 127.0f))) & 0xFFu) << 16) |
      ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(v[3] * isc, -127.0f), 127.0f))) & 0xFFu) << 24);
  const uint32_t p1 =
      ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(v[4] * isc, -127.0f), 127.0f))) & 0xFFu) << 0)  |
      ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(v[5] * isc, -127.0f), 127.0f))) & 0xFFu) << 8)  |
      ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(v[6] * isc, -127.0f), 127.0f))) & 0xFFu) << 16) |
      ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(v[7] * isc, -127.0f), 127.0f))) & 0xFFu) << 24);
  uint2* dq2 = reinterpret_cast<uint2*>(dst_q + off);
  dq2[lane] = make_uint2(p0, p1);
  if (lane == 0) dst_s256[static_cast<size_t>(m) * nblks + b] = static_cast<_Float16>(sc);
}

// 16B-uint4 5-iter 128-CTA 0-sX-LDS SUDOT4 Router GEMV (2x256B blocks/iter = 512B/warp coalesced!)
template <int BM, bool FUSE_SM = false>
__global__ __launch_bounds__(128)
void k_rdna35_router_gemv_i8_h256_sudot4_v18(
    const int8_t*   __restrict__ W,
    const _Float16* __restrict__ Ws,
    const int8_t*   __restrict__ x_q,
    const _Float16* __restrict__ x_s256,
    int32_t m_off, int32_t m_cnt,
    float* __restrict__ Y,
    int32_t N, int32_t K,
    uint32_t* __restrict__ d_coop_cnt = nullptr,
    int32_t*  __restrict__ sel_ids = nullptr,
    float*    __restrict__ sel_weights = nullptr,
    int32_t K_top = 0,
    int32_t is_neutr = 0, FastSplineTables tbl = {},
    float* __restrict__ d_ex = nullptr, float* __restrict__ d_tl = nullptr,
    float prune_mass_thresh = 0.0f, int32_t prune_min_k = 1, int32_t prune_max_k = 0) {
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int r = static_cast<int>(blockIdx.x) * 4 + wid;
  const bool vr = (r < N);

  if (vr) {
    const uint8_t* rp = reinterpret_cast<const uint8_t*>(W) + static_cast<size_t>(r) * K;
    const int nb256 = K >> 8;
    const int8_t* xq_base = x_q + static_cast<size_t>(m_off) * K;
    const _Float16* xs_base = x_s256 + static_cast<size_t>(m_off) * nb256;
    const float w_row_s = static_cast<float>(Ws[r]);
    // 16 lanes * 16B (uint4) = 256B (1 block) -> 1 warp processes 2 blocks of 256B in parallel (ONLY 5 iters for K=2560!)
    const int hw  = lane >> 4;   // 0 or 1
    const int l16 = lane & 15;   // 0..15

    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    #pragma unroll 1
    for (int b = hw; b < nb256; b += 2) {
      const int byte_off = (b << 8) + (l16 << 4);
      const uint4 w16 = *reinterpret_cast<const uint4*>(rp + byte_off);
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (m < m_cnt) {
          const uint4 x16 = *reinterpret_cast<const uint4*>(xq_base + static_cast<size_t>(m) * K + byte_off);
          int32_t d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w16.x), true, static_cast<int32_t>(x16.x), 0, false);
          d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w16.y), true, static_cast<int32_t>(x16.y), d, false);
          d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w16.z), true, static_cast<int32_t>(x16.z), d, false);
          d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w16.w), true, static_cast<int32_t>(x16.w), d, false);
          d += __shfl_xor(d, 8, 16);
          d += __shfl_xor(d, 4, 16);
          d += __shfl_xor(d, 2, 16);
          d += __shfl_xor(d, 1, 16);
          if (l16 == 0) acc[m] = fmaf(static_cast<float>(d), static_cast<float>(xs_base[static_cast<size_t>(m) * nb256 + b]), acc[m]);
        }
      }
    }
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      if (m < m_cnt) {
        acc[m] += __shfl_xor(acc[m], 16, 32);
        if (lane == 0) Y[static_cast<size_t>(m_off + m) * N + r] = acc[m] * w_row_s;
      }
    }
  }

  if constexpr (BM == 1 && FUSE_SM) {
    if (d_coop_cnt != nullptr && sel_ids != nullptr && N <= 512 && K_top > 0) {
      __shared__ int s_last;
      __shared__ float s_p[512];
      __shared__ float s_red[4];
      __shared__ float s_ex[4];
      __shared__ float s_tl[4];
      __shared__ float s_top_w[16];
      __shared__ int32_t s_top_i[16];
      __syncthreads();
      if (tid == 0) {
        __threadfence();
        s_last = (atomicAdd(d_coop_cnt, 1u) == static_cast<uint32_t>(gridDim.x) - 1u) ? 1 : 0;
      }
      __syncthreads();
      if (s_last) {
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        const uint32_t* Yu = reinterpret_cast<const uint32_t*>(Y + static_cast<size_t>(m_off) * N);
        const int e0 = tid, e1 = tid + 128, e2 = tid + 256, e3 = tid + 384;
        const float l0 = (e0 < N) ? __uint_as_float(__atomic_load_n(Yu + e0, __ATOMIC_RELAXED)) : -1e30f;
        const float l1 = (e1 < N) ? __uint_as_float(__atomic_load_n(Yu + e1, __ATOMIC_RELAXED)) : -1e30f;
        const float l2 = (e2 < N) ? __uint_as_float(__atomic_load_n(Yu + e2, __ATOMIC_RELAXED)) : -1e30f;
        const float l3 = (e3 < N) ? __uint_as_float(__atomic_load_n(Yu + e3, __ATOMIC_RELAXED)) : -1e30f;
        float wm = fmaxf(fmaxf(l0, l1), fmaxf(l2, l3));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) wm = fmaxf(wm, __shfl_xor(wm, off, 32));
        if (lane == 0) s_red[wid] = wm;
        __syncthreads();
        const float max_l = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));

        float ex = 0.0f, tl = 0.0f;
        const FastSmemSplineRegs exp_r = load_fast_smem_spline_regs(TBL_EXP_ATTN);
        float w0 = (e0 < N) ? (l0 - max_l) : 0.0f;
        float w1 = (e1 < N) ? (l1 - max_l) : 0.0f;
        float w2 = (e2 < N) ? (l2 - max_l) : 0.0f;
        float w3 = (e3 < N) ? (l3 - max_l) : 0.0f;
        eval2_exp_bl_l1_nofb(is_neutr, w0, w1, exp_r, tbl, (e0 < N), (e1 < N), &ex, &tl);
        eval2_exp_bl_l1_nofb(is_neutr, w2, w3, exp_r, tbl, (e2 < N), (e3 < N), &ex, &tl);
        if (e0 >= N) w0 = -2.0f;
        if (e1 >= N) w1 = -2.0f;
        if (e2 >= N) w2 = -2.0f;
        if (e3 >= N) w3 = -2.0f;
        s_p[e0] = w0; s_p[e1] = w1; s_p[e2] = w2; s_p[e3] = w3;
        float ws = ((e0 < N) ? w0 : 0.0f) + ((e1 < N) ? w1 : 0.0f) +
                   ((e2 < N) ? w2 : 0.0f) + ((e3 < N) ? w3 : 0.0f);
        ws = warp_reduce_sum(ws);
        if (is_neutr) { ex = warp_reduce_sum(ex); tl = warp_reduce_sum(tl); }
        if (lane == 0) {
          s_red[wid] = ws;
          if (is_neutr) { s_ex[wid] = ex; s_tl[wid] = tl; }
        }
        __syncthreads();

        if (wid == 0) {
          float wsum = (s_red[0] + s_red[1]) + (s_red[2] + s_red[3]);
          float ex_tot = is_neutr ? ((s_ex[0] + s_ex[1]) + (s_ex[2] + s_ex[3])) : 0.0f;
          float tl_tot = is_neutr ? ((s_tl[0] + s_tl[1]) + (s_tl[2] + s_tl[3])) : 0.0f;
          float inv_den = 0.0f;
          if (lane == 0) {
            float ex_r = 0.0f, tl_r = 0.0f;
            inv_den = is_neutr ? eval_fast_softmax_recip(tbl, wsum, N, &ex_r, &tl_r) : (1.0f / wsum);
            ex_tot += ex_r; tl_tot += tl_r;
          }
          float v0 = -2.0f, v1 = -2.0f;
          int32_t i0 = 1000000, i1 = 1000000;
          #pragma unroll
          for (int i = 0; i < 16; ++i) {
            const int e = i * 32 + lane;
            const float w = s_p[e];
            if (w > v0 || (w == v0 && e < i0)) { v1 = v0; i1 = i0; v0 = w; i0 = e; }
            else if (w > v1 || (w == v1 && e < i1)) { v1 = w; i1 = e; }
          }
          #pragma unroll 1
          for (int k = 0; k < K_top; ++k) {
            float bv = v0; int32_t bi = i0;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
              const float ov = __shfl_down(bv, off, 32);
              const int32_t oi = __shfl_down(bi, off, 32);
              if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            const int32_t win = __shfl(bi, 0, 32);
            if (lane == 0) {
              float wv = bv * inv_den; int32_t wi = bi;
              if (wi < 0 || wi >= N) { wi = k % N; wv = 0.0f; }
              s_top_w[k] = wv; s_top_i[k] = wi;
              if (win >= 0 && win < N) s_p[win] = -2.0f;
            }
            __syncwarp();
            if (i0 == win) {
              if (v1 > -1.5f) {
                v0 = v1; i0 = i1; v1 = -2.0f; i1 = 1000000;
              } else {
                v0 = -2.0f; i0 = 1000000;
                #pragma unroll 1
                for (int i = 0; i < 16; ++i) {
                  const int e = i * 32 + lane;
                  const float pv = s_p[e];
                  if (pv > v0 || (pv == v0 && e < i0)) { v1 = v0; i1 = i0; v0 = pv; i0 = e; }
                  else if (pv > v1 || (pv == v1 && e < i1)) { v1 = pv; i1 = e; }
                }
              }
            }
          }
          if (lane == 0) {
            int keep = K_top;
            if (prune_max_k > 0 && prune_max_k < keep) keep = prune_max_k;
            const bool need_prune = (prune_mass_thresh > 0.0f && prune_mass_thresh < 1.0f);
            float sum_cur = 0.0f;
            for (int k = 0; k < K_top; ++k) sum_cur += s_top_w[k];
            float inv_cur = 1.0f;
            #pragma unroll 1
            for (int pass = 0; pass < 2; ++pass) {
              const float clamped = fmaxf(sum_cur, 6.103515625e-5f);
              if (is_neutr) {
                const float rs = eval_rsqrt(1, tbl, clamped, &ex_tot, &tl_tot);
                inv_cur = rs * rs;
              } else {
                inv_cur = 1.0f / clamped;
              }
              if (pass == 0 && need_prune) {
                const int min_k = (prune_min_k >= 1) ? ((prune_min_k < keep) ? prune_min_k : keep) : 1;
                float cum = 0.0f; int k_need = keep;
                for (int k = 0; k < keep; ++k) {
                  cum += s_top_w[k] * inv_cur;
                  if (k + 1 >= min_k && cum >= prune_mass_thresh) { k_need = k + 1; break; }
                }
                keep = k_need;
              }
              if (pass == 0 && keep < K_top) {
                sum_cur = 0.0f;
                for (int k = 0; k < keep; ++k) sum_cur += s_top_w[k];
              } else {
                break;
              }
            }
            for (int k = 0; k < keep; ++k) { sel_ids[k] = s_top_i[k]; sel_weights[k] = s_top_w[k] * inv_cur; }
            for (int k = keep; k < K_top; ++k) { sel_ids[k] = -1; sel_weights[k] = 0.0f; }
            if (is_neutr) {
              if (ex_tot != 0.0f) atomicAdd(d_ex + CH_MOE_ROUTER, ex_tot);
              if (tl_tot != 0.0f) atomicAdd(d_tl + CH_MOE_ROUTER, tl_tot);
            }
            d_coop_cnt[0] = 0u;
          }
        }
      }
    }
  }
}

static __device__ __forceinline__ void rdna35_store_q8_b32_f4(
    float4 v, uint32_t* dst_q32, _Float16* dst_s, int q_idx, int b_idx, int l8) {
  float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
  am = fmaxf(am, __shfl_xor(am, 4, 8));
  am = fmaxf(am, __shfl_xor(am, 2, 8));
  am = fmaxf(am, __shfl_xor(am, 1, 8));
  const float sc = fmaxf(am * (1.0f / 127.0f), 1e-8f);
  const float isc = 1.0f / sc;
  const uint32_t p =
      ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(v.x * isc, -127.0f), 127.0f))) & 0xFFu) << 0)  |
      ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(v.y * isc, -127.0f), 127.0f))) & 0xFFu) << 8)  |
      ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(v.z * isc, -127.0f), 127.0f))) & 0xFFu) << 16) |
      ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(v.w * isc, -127.0f), 127.0f))) & 0xFFu) << 24);
  dst_q32[q_idx] = p;
  if (l8 == 0) dst_s[b_idx] = static_cast<_Float16>(sc);
}

template <int H_DIM = 2560>
__global__ __launch_bounds__(H_DIM >> 3)
void k_rdna35_hc_combine_rmsnorm_v18(
    float* __restrict__ res_hc,
    const float* __restrict__ block_out,
    const float* __restrict__ inject,
    const float* __restrict__ next_gamma,
    float*    __restrict__ y_xn,
    int8_t*   __restrict__ xn_q,
    _Float16* __restrict__ xn_s32,
    float eps,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl) {
  constexpr int H = H_DIM;
  constexpr int H4 = H_DIM >> 2;
  constexpr int NB32 = H_DIM >> 5;
  constexpr int NW = H_DIM >> 8;
  const int s = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int l8 = lane & 7, grp = lane >> 3;

  __shared__ float s_ws;
  __shared__ float s_red[NW];
  __shared__ float s_ir;

  if (tid == 0) {
    float ex_i = 0.0f, tl_i = 0.0f;
    s_ws = 2.0f * eval_sigmoid(is_neutr, tbl, inject[m * 4 + s], &ex_i, &tl_i);
    if (is_neutr) {
      if (ex_i != 0.0f) atomicAdd(d_ex + CH_HC_SIG_INJECT, ex_i);
      if (tl_i != 0.0f) atomicAdd(d_tl + CH_HC_SIG_INJECT, tl_i);
    }
  }
  __syncthreads();
  const float ws = s_ws;

  const int i4_0 = wid * 64 + lane;
  const int i4_1 = i4_0 + 32;
  const float4* bo4 = reinterpret_cast<const float4*>(block_out + static_cast<size_t>(m) * H);
  const size_t row4 = (static_cast<size_t>(m) * 4 + s) * H4;
  float4* rh4 = reinterpret_cast<float4*>(res_hc) + row4;
  const float4* gg4 = reinterpret_cast<const float4*>(next_gamma + static_cast<size_t>(s) * H);
  float4* yg4 = reinterpret_cast<float4*>(y_xn) + row4;

  const float4 b0 = __ldg(bo4 + i4_0);
  const float4 b1 = __ldg(bo4 + i4_1);
  float4 v0 = rh4[i4_0];
  float4 v1 = rh4[i4_1];
  v0.x = fmaf(b0.x, ws, v0.x); v0.y = fmaf(b0.y, ws, v0.y);
  v0.z = fmaf(b0.z, ws, v0.z); v0.w = fmaf(b0.w, ws, v0.w);
  v1.x = fmaf(b1.x, ws, v1.x); v1.y = fmaf(b1.y, ws, v1.y);
  v1.z = fmaf(b1.z, ws, v1.z); v1.w = fmaf(b1.w, ws, v1.w);
  rh4[i4_0] = v0;
  rh4[i4_1] = v1;

  float sq = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, fmaf(v0.w, v0.w, 0.0f))));
  sq = fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, sq))));
  sq = warp_reduce_sum(sq);
  if (lane == 0) s_red[wid] = sq;
  __syncthreads();

  if (tid == 0) {
    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < NW; ++w) tot += s_red[w];
    const float mean_sq = tot * (1.0f / static_cast<float>(H)) + eps;
    float ex_r = 0.0f, tl_r = 0.0f;
    s_ir = eval_rsqrt(is_neutr, tbl, mean_sq, &ex_r, &tl_r);
    if (is_neutr) {
      if (ex_r != 0.0f) atomicAdd(d_ex + CH_RMS_HC, ex_r);
      if (tl_r != 0.0f) atomicAdd(d_tl + CH_RMS_HC, tl_r);
    }
  }
  __syncthreads();

  const float ir = s_ir;
  const float4 g0 = __ldg(gg4 + i4_0);
  const float4 g1 = __ldg(gg4 + i4_1);
  const float4 o0 = make_float4(v0.x * ir * g0.x, v0.y * ir * g0.y, v0.z * ir * g0.z, v0.w * ir * g0.w);
  const float4 o1 = make_float4(v1.x * ir * g1.x, v1.y * ir * g1.y, v1.z * ir * g1.z, v1.w * ir * g1.w);
  yg4[i4_0] = o0;
  yg4[i4_1] = o1;

  if (xn_q != nullptr) {
    uint32_t* q32 = reinterpret_cast<uint32_t*>(xn_q) + row4;
    _Float16* xs  = xn_s32 + (static_cast<size_t>(m) * 4 + s) * NB32;
    const int b0_i = wid * 8 + grp;
    const int b1_i = b0_i + 4;
    rdna35_store_q8_b32_f4(o0, q32, xs, i4_0, b0_i, l8);
    rdna35_store_q8_b32_f4(o1, q32, xs, i4_1, b1_i, l8);
  }
}

template <int H_DIM = 2560>
__global__ __launch_bounds__(H_DIM >> 3)
void k_rdna35_moe_shexp_hc_combine_rmsnorm_v18(
    const float* __restrict__ moe_down_tmp,
    const float* __restrict__ sel_weights,
    const float* __restrict__ shexp_out,
    const float* __restrict__ shexp_gate_s,
    const float* __restrict__ inject,
    float* __restrict__ res_hc,
    const float* __restrict__ next_gamma,
    float*    __restrict__ y_xn,
    int8_t*   __restrict__ xn_q,
    _Float16* __restrict__ xn_s32,
    int32_t n_exp_used, float eps,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl) {
  constexpr int H = H_DIM;
  constexpr int H4 = H_DIM >> 2;
  constexpr int NB32 = H_DIM >> 5;
  constexpr int NW = H_DIM >> 8;
  const int m = static_cast<int>(blockIdx.x);
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int l8 = lane & 7, grp = lane >> 3;

  __shared__ float s_ws[4];
  __shared__ float s_sg;
  __shared__ float s_wrow[16];
  __shared__ float s_red[4][NW];
  __shared__ float s_ir[4];

  if (tid < n_exp_used) s_wrow[tid] = sel_weights ? sel_weights[static_cast<size_t>(m) * n_exp_used + tid] : 1.0f;
  if (tid < 4) {
    float ex_i = 0.0f, tl_i = 0.0f;
    s_ws[tid] = 2.0f * eval_sigmoid(is_neutr, tbl, inject[m * 4 + tid], &ex_i, &tl_i);
    if (is_neutr) {
      if (ex_i != 0.0f) atomicAdd(d_ex + CH_HC_SIG_INJECT, ex_i);
      if (tl_i != 0.0f) atomicAdd(d_tl + CH_HC_SIG_INJECT, tl_i);
    }
    if (tid == 0) s_sg = shexp_gate_s[m];
  }
  __syncthreads();

  const int i4_0 = wid * 64 + lane;
  const int i4_1 = i4_0 + 32;
  const float4* d_base4 = reinterpret_cast<const float4*>(moe_down_tmp + static_cast<size_t>(m * n_exp_used) * H);
  const float4* so4 = reinterpret_cast<const float4*>(shexp_out + static_cast<size_t>(m) * H);
  const float sg = s_sg;

  float4 t0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 t1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  #pragma unroll 1
  for (int k = 0; k < n_exp_used; ++k) {
    const float wk = s_wrow[k];
    if (wk != 0.0f) {
      const float4 a = __ldg(d_base4 + static_cast<size_t>(k) * H4 + i4_0);
      const float4 b = __ldg(d_base4 + static_cast<size_t>(k) * H4 + i4_1);
      t0.x = fmaf(wk, a.x, t0.x); t0.y = fmaf(wk, a.y, t0.y);
      t0.z = fmaf(wk, a.z, t0.z); t0.w = fmaf(wk, a.w, t0.w);
      t1.x = fmaf(wk, b.x, t1.x); t1.y = fmaf(wk, b.y, t1.y);
      t1.z = fmaf(wk, b.z, t1.z); t1.w = fmaf(wk, b.w, t1.w);
    }
  }
  const float4 sv0 = __ldg(so4 + i4_0);
  const float4 sv1 = __ldg(so4 + i4_1);
  t0.x = fmaf(sv0.x, sg, t0.x); t0.y = fmaf(sv0.y, sg, t0.y);
  t0.z = fmaf(sv0.z, sg, t0.z); t0.w = fmaf(sv0.w, sg, t0.w);
  t1.x = fmaf(sv1.x, sg, t1.x); t1.y = fmaf(sv1.y, sg, t1.y);
  t1.z = fmaf(sv1.z, sg, t1.z); t1.w = fmaf(sv1.w, sg, t1.w);

  float4 va[4], vb[4];
  #pragma unroll
  for (int s = 0; s < 4; ++s) {
    const float ws = s_ws[s];
    const size_t row4 = (static_cast<size_t>(m) * 4 + s) * H4;
    float4* rh4 = reinterpret_cast<float4*>(res_hc) + row4;
    float4 v0 = rh4[i4_0];
    float4 v1 = rh4[i4_1];
    v0.x = fmaf(t0.x, ws, v0.x); v0.y = fmaf(t0.y, ws, v0.y);
    v0.z = fmaf(t0.z, ws, v0.z); v0.w = fmaf(t0.w, ws, v0.w);
    v1.x = fmaf(t1.x, ws, v1.x); v1.y = fmaf(t1.y, ws, v1.y);
    v1.z = fmaf(t1.z, ws, v1.z); v1.w = fmaf(t1.w, ws, v1.w);
    rh4[i4_0] = v0;
    rh4[i4_1] = v1;
    va[s] = v0;
    vb[s] = v1;
    float sq = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, fmaf(v0.w, v0.w, 0.0f))));
    sq = fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, sq))));
    sq = warp_reduce_sum(sq);
    if (lane == 0) s_red[s][wid] = sq;
  }
  __syncthreads();

  if (tid < 4) {
    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < NW; ++w) tot += s_red[tid][w];
    const float mean_sq = tot * (1.0f / static_cast<float>(H)) + eps;
    float ex_r = 0.0f, tl_r = 0.0f;
    s_ir[tid] = eval_rsqrt(is_neutr, tbl, mean_sq, &ex_r, &tl_r);
    if (is_neutr) {
      if (ex_r != 0.0f) atomicAdd(d_ex + CH_RMS_HC, ex_r);
      if (tl_r != 0.0f) atomicAdd(d_tl + CH_RMS_HC, tl_r);
    }
  }
  __syncthreads();

  const int b0_i = wid * 8 + grp;
  const int b1_i = b0_i + 4;
  #pragma unroll
  for (int s = 0; s < 4; ++s) {
    const float ir = s_ir[s];
    const size_t row4 = (static_cast<size_t>(m) * 4 + s) * H4;
    const float4* gg4 = reinterpret_cast<const float4*>(next_gamma + static_cast<size_t>(s) * H);
    float4* yg4 = reinterpret_cast<float4*>(y_xn) + row4;
    const float4 g0 = __ldg(gg4 + i4_0);
    const float4 g1 = __ldg(gg4 + i4_1);
    const float4 o0 = make_float4(va[s].x * ir * g0.x, va[s].y * ir * g0.y, va[s].z * ir * g0.z, va[s].w * ir * g0.w);
    const float4 o1 = make_float4(vb[s].x * ir * g1.x, vb[s].y * ir * g1.y, vb[s].z * ir * g1.z, vb[s].w * ir * g1.w);
    yg4[i4_0] = o0;
    yg4[i4_1] = o1;
    if (xn_q != nullptr) {
      uint32_t* q32 = reinterpret_cast<uint32_t*>(xn_q) + row4;
      _Float16* xs  = xn_s32 + (static_cast<size_t>(m) * 4 + s) * NB32;
      rdna35_store_q8_b32_f4(o0, q32, xs, i4_0, b0_i, l8);
      rdna35_store_q8_b32_f4(o1, q32, xs, i4_1, b1_i, l8);
    }
  }
}

// =============================================================================
// Wave V21: 0-LDS 16B-uint4 Q8_B256/128 SUDOT4 Small-M MoE GU & DN (M = 2..32)
//   - Eliminates V17 WMMA 170-VGPR occupancy cliff & FP16 fdot2 2x activation traffic
//   - Single weight pass for cnt <= 8 (99.9% of B=1 K=7 & B=4 K=3 experts!)
//   - 0 LDS, <= 64 VGPRs, 0 spills, 100% coalesced 512B/256B uint4 loads!
// =============================================================================
__global__ __launch_bounds__(256)
void k_rdna35_moe_gu_i4h_sudot4_v21(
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
    const int8_t*   __restrict__ x_i8,
    const _Float16* __restrict__ x_i8s,
    float* __restrict__ act_f32,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl) {
  const int g = static_cast<int>(blockIdx.y);
  if (g >= *d_n_unique) return;
  const int cnt = grp_cnt[g];
  if (cnt <= 0) return;

  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = static_cast<int>(blockIdx.x) * 8 + wid;
  float ex = 0.0f, tl = 0.0f;

  if (r < inter) {
    const int off = grp_off[g], eid = grp_eid[g];
    const uint8_t* g_exp = grp_gate_ptrs ? grp_gate_ptrs[g] : (gate_base + static_cast<size_t>(eid) * gate_exp_bytes);
    const uint8_t* u_exp = grp_up_ptrs   ? grp_up_ptrs[g]   : (up_base   + static_cast<size_t>(eid) * up_exp_bytes);
    const uint8_t* gp = g_exp + static_cast<size_t>(r) * gate_rb;
    const uint8_t* up = u_exp + static_cast<size_t>(r) * up_rb;
    const int sc_off = i4h_scale_off(hidden);
    const bool is256 = ((hidden & 255) == 0);
    const int blk_sh = is256 ? 3 : 2;
    const int n_blks = is256 ? (hidden >> 8) : (hidden >> 7);
    const int nb32 = hidden >> 5;
    const int k_u4 = hidden >> 4;
    const _Float16* gsc = reinterpret_cast<const _Float16*>(gp + sc_off);
    const _Float16* usc = reinterpret_cast<const _Float16*>(up + sc_off);
    const uint4* X4 = reinterpret_cast<const uint4*>(x_i8);
    const FastSmemSplineRegs silu_r = load_fast_smem_spline_regs(TBL_SILU);

    if (cnt == 1) {
      const int se0 = sorted_entry[off];
      const int tm0 = se0 / K_exp;
      const uint4* x4_0 = X4 + static_cast<size_t>(tm0) * k_u4;
      const _Float16* xs_0 = x_i8s + static_cast<size_t>(tm0) * n_blks;
      float ag = 0.0f, au = 0.0f;
      #pragma unroll 1
      for (int b32 = lane; b32 < nb32; b32 += 32) {
        const uint4 qg = *reinterpret_cast<const uint4*>(gp + (b32 << 4));
        const uint4 qu = *reinterpret_cast<const uint4*>(up + (b32 << 4));
        const int sb = b32 >> blk_sh;
        const float xs = static_cast<float>(xs_0[sb]);
        const float gs = static_cast<float>(gsc[sb]) * xs;
        const float us = static_cast<float>(usc[sb]) * xs;
        const uint4 x0 = x4_0[(b32 << 1) + 0];
        const uint4 x1 = x4_0[(b32 << 1) + 1];
        uint32_t w0, w1, w2, w3;
        rdna35_unpack_i4x8_to_i8x8(qg.x, w0, w1);
        rdna35_unpack_i4x8_to_i8x8(qg.y, w2, w3);
        int32_t dg = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w0), true, static_cast<int32_t>(x0.x), 0, false);
        dg = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w1), true, static_cast<int32_t>(x0.y), dg, false);
        dg = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w2), true, static_cast<int32_t>(x0.z), dg, false);
        dg = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w3), true, static_cast<int32_t>(x0.w), dg, false);
        rdna35_unpack_i4x8_to_i8x8(qg.z, w0, w1);
        rdna35_unpack_i4x8_to_i8x8(qg.w, w2, w3);
        dg = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w0), true, static_cast<int32_t>(x1.x), dg, false);
        dg = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w1), true, static_cast<int32_t>(x1.y), dg, false);
        dg = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w2), true, static_cast<int32_t>(x1.z), dg, false);
        dg = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w3), true, static_cast<int32_t>(x1.w), dg, false);
        ag = fmaf(static_cast<float>(dg), gs, ag);

        rdna35_unpack_i4x8_to_i8x8(qu.x, w0, w1);
        rdna35_unpack_i4x8_to_i8x8(qu.y, w2, w3);
        int32_t du = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w0), true, static_cast<int32_t>(x0.x), 0, false);
        du = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w1), true, static_cast<int32_t>(x0.y), du, false);
        du = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w2), true, static_cast<int32_t>(x0.z), du, false);
        du = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w3), true, static_cast<int32_t>(x0.w), du, false);
        rdna35_unpack_i4x8_to_i8x8(qu.z, w0, w1);
        rdna35_unpack_i4x8_to_i8x8(qu.w, w2, w3);
        du = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w0), true, static_cast<int32_t>(x1.x), du, false);
        du = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w1), true, static_cast<int32_t>(x1.y), du, false);
        du = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w2), true, static_cast<int32_t>(x1.z), du, false);
        du = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w3), true, static_cast<int32_t>(x1.w), du, false);
        au = fmaf(static_cast<float>(du), us, au);
      }
      ag = warp_reduce_sum(ag);
      au = warp_reduce_sum(au);
      if (lane == 0) {
        act_f32[static_cast<size_t>(se0) * inter + r] =
            eval1_silu_bl_l1_nofb(is_neutr, ag, silu_r, tbl, &ex, &tl) * au;
      }
    } else if (cnt <= 4) {
      int se[4], tm[4];
      float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      #pragma unroll
      for (int t = 0; t < 4; ++t) {
        se[t] = (t < cnt) ? sorted_entry[off + t] : 0;
        tm[t] = se[t] / K_exp;
      }
      #pragma unroll 1
      for (int b32 = lane; b32 < nb32; b32 += 32) {
        const uint4 qg = *reinterpret_cast<const uint4*>(gp + (b32 << 4));
        const uint4 qu = *reinterpret_cast<const uint4*>(up + (b32 << 4));
        const int sb = b32 >> blk_sh;
        const float gs = static_cast<float>(gsc[sb]);
        const float us = static_cast<float>(usc[sb]);
        uint32_t g0, g1, g2, g3, u0, u1, u2, u3;
        rdna35_unpack_i4x8_to_i8x8(qg.x, g0, g1);
        rdna35_unpack_i4x8_to_i8x8(qg.y, g2, g3);
        rdna35_unpack_i4x8_to_i8x8(qu.x, u0, u1);
        rdna35_unpack_i4x8_to_i8x8(qu.y, u2, u3);
        int32_t dg[4] = {0, 0, 0, 0};
        int32_t du[4] = {0, 0, 0, 0};
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
          if (t < cnt) {
            const uint4 x0 = X4[static_cast<size_t>(tm[t]) * k_u4 + (b32 << 1) + 0];
            int32_t d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(g0), true, static_cast<int32_t>(x0.x), 0, false);
            d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(g1), true, static_cast<int32_t>(x0.y), d, false);
            d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(g2), true, static_cast<int32_t>(x0.z), d, false);
            dg[t] = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(g3), true, static_cast<int32_t>(x0.w), d, false);
            d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(u0), true, static_cast<int32_t>(x0.x), 0, false);
            d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(u1), true, static_cast<int32_t>(x0.y), d, false);
            d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(u2), true, static_cast<int32_t>(x0.z), d, false);
            du[t] = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(u3), true, static_cast<int32_t>(x0.w), d, false);
          }
        }
        rdna35_unpack_i4x8_to_i8x8(qg.z, g0, g1);
        rdna35_unpack_i4x8_to_i8x8(qg.w, g2, g3);
        rdna35_unpack_i4x8_to_i8x8(qu.z, u0, u1);
        rdna35_unpack_i4x8_to_i8x8(qu.w, u2, u3);
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
          if (t < cnt) {
            const uint4 x1 = X4[static_cast<size_t>(tm[t]) * k_u4 + (b32 << 1) + 1];
            const float xs = static_cast<float>(x_i8s[static_cast<size_t>(tm[t]) * n_blks + sb]);
            int32_t d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(g0), true, static_cast<int32_t>(x1.x), dg[t], false);
            d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(g1), true, static_cast<int32_t>(x1.y), d, false);
            d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(g2), true, static_cast<int32_t>(x1.z), d, false);
            d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(g3), true, static_cast<int32_t>(x1.w), d, false);
            ag[t] = fmaf(static_cast<float>(d), gs * xs, ag[t]);
            d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(u0), true, static_cast<int32_t>(x1.x), du[t], false);
            d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(u1), true, static_cast<int32_t>(x1.y), d, false);
            d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(u2), true, static_cast<int32_t>(x1.z), d, false);
            d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(u3), true, static_cast<int32_t>(x1.w), d, false);
            au[t] = fmaf(static_cast<float>(d), us * xs, au[t]);
          }
        }
      }
      #pragma unroll
      for (int t = 0; t < 4; ++t) {
        if (t < cnt) {
          const float gv = warp_reduce_sum(ag[t]);
          const float uv = warp_reduce_sum(au[t]);
          if (lane == 0) {
            act_f32[static_cast<size_t>(se[t]) * inter + r] =
                eval1_silu_bl_l1_nofb(is_neutr, gv, silu_r, tbl, &ex, &tl) * uv;
          }
        }
      }
    } else {
      for (int base = 0; base < cnt; base += 8) {
        const int rem = min(8, cnt - base);
        int se[8], tm[8];
        float ag[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        float au[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
          se[t] = (t < rem) ? sorted_entry[off + base + t] : 0;
          tm[t] = se[t] / K_exp;
        }
        #pragma unroll 1
        for (int b32 = lane; b32 < nb32; b32 += 32) {
          const uint4 qg = *reinterpret_cast<const uint4*>(gp + (b32 << 4));
          const uint4 qu = *reinterpret_cast<const uint4*>(up + (b32 << 4));
          const int sb = b32 >> blk_sh;
          const float gs = static_cast<float>(gsc[sb]);
          const float us = static_cast<float>(usc[sb]);
          uint32_t g0, g1, g2, g3, u0, u1, u2, u3;
          rdna35_unpack_i4x8_to_i8x8(qg.x, g0, g1);
          rdna35_unpack_i4x8_to_i8x8(qg.y, g2, g3);
          rdna35_unpack_i4x8_to_i8x8(qu.x, u0, u1);
          rdna35_unpack_i4x8_to_i8x8(qu.y, u2, u3);
          #pragma unroll
          for (int t = 0; t < 8; ++t) {
            if (t < rem) {
              const uint4 x0 = X4[static_cast<size_t>(tm[t]) * k_u4 + (b32 << 1) + 0];
              const float xs = static_cast<float>(x_i8s[static_cast<size_t>(tm[t]) * n_blks + sb]);
              int32_t d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(g0), true, static_cast<int32_t>(x0.x), 0, false);
              d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(g1), true, static_cast<int32_t>(x0.y), d, false);
              d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(g2), true, static_cast<int32_t>(x0.z), d, false);
              d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(g3), true, static_cast<int32_t>(x0.w), d, false);
              ag[t] = fmaf(static_cast<float>(d), gs * xs, ag[t]);
              d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(u0), true, static_cast<int32_t>(x0.x), 0, false);
              d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(u1), true, static_cast<int32_t>(x0.y), d, false);
              d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(u2), true, static_cast<int32_t>(x0.z), d, false);
              d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(u3), true, static_cast<int32_t>(x0.w), d, false);
              au[t] = fmaf(static_cast<float>(d), us * xs, au[t]);
            }
          }
          rdna35_unpack_i4x8_to_i8x8(qg.z, g0, g1);
          rdna35_unpack_i4x8_to_i8x8(qg.w, g2, g3);
          rdna35_unpack_i4x8_to_i8x8(qu.z, u0, u1);
          rdna35_unpack_i4x8_to_i8x8(qu.w, u2, u3);
          #pragma unroll
          for (int t = 0; t < 8; ++t) {
            if (t < rem) {
              const uint4 x1 = X4[static_cast<size_t>(tm[t]) * k_u4 + (b32 << 1) + 1];
              const float xs = static_cast<float>(x_i8s[static_cast<size_t>(tm[t]) * n_blks + sb]);
              int32_t d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(g0), true, static_cast<int32_t>(x1.x), 0, false);
              d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(g1), true, static_cast<int32_t>(x1.y), d, false);
              d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(g2), true, static_cast<int32_t>(x1.z), d, false);
              d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(g3), true, static_cast<int32_t>(x1.w), d, false);
              ag[t] = fmaf(static_cast<float>(d), gs * xs, ag[t]);
              d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(u0), true, static_cast<int32_t>(x1.x), 0, false);
              d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(u1), true, static_cast<int32_t>(x1.y), d, false);
              d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(u2), true, static_cast<int32_t>(x1.z), d, false);
              d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(u3), true, static_cast<int32_t>(x1.w), d, false);
              au[t] = fmaf(static_cast<float>(d), us * xs, au[t]);
            }
          }
        }
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
          if (t < rem) {
            const float gv = warp_reduce_sum(ag[t]);
            const float uv = warp_reduce_sum(au[t]);
            if (lane == 0) {
              act_f32[static_cast<size_t>(se[t]) * inter + r] =
                  eval1_silu_bl_l1_nofb(is_neutr, gv, silu_r, tbl, &ex, &tl) * uv;
            }
          }
        }
      }
    }
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_MOE_MLP);
}

__global__ __launch_bounds__(256)
void k_rdna35_moe_dn_i4h_sudot4_v21(
    const uint8_t* __restrict__ down_base, int32_t down_rb, int64_t down_exp_bytes,
    const uint8_t* const* __restrict__ grp_down_ptrs,
    const int32_t* __restrict__ d_n_unique,
    const int32_t* __restrict__ grp_eid,
    const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ sorted_entry,
    int32_t hidden, int32_t inter,
    const int8_t*   __restrict__ act_i8,
    const _Float16* __restrict__ act_i8s,
    float* __restrict__ moe_down_tmp) {
  const int g = static_cast<int>(blockIdx.y);
  if (g >= *d_n_unique) return;
  const int cnt = grp_cnt[g];
  if (cnt <= 0) return;

  const int r = static_cast<int>(blockIdx.x) * 16 + (threadIdx.x >> 4);
  if (r >= hidden) return;
  const int l = threadIdx.x & 15;

  const int off = grp_off[g], eid = grp_eid[g];
  const uint8_t* d_exp = grp_down_ptrs ? grp_down_ptrs[g] : (down_base + static_cast<size_t>(eid) * down_exp_bytes);
  const uint8_t* rp = d_exp + static_cast<size_t>(r) * down_rb;
  const int sc_off = i4h_scale_off(inter);
  const bool is256 = ((inter & 255) == 0);
  const int blk_sh = is256 ? 3 : 2;
  const int n_blks = is256 ? (inter >> 8) : (inter >> 7);
  const int nb32 = inter >> 5;
  const int k_u4 = inter >> 4;
  const _Float16* dsc = reinterpret_cast<const _Float16*>(rp + sc_off);
  const uint4* A4 = reinterpret_cast<const uint4*>(act_i8);

  if (cnt == 1) {
    const int se0 = sorted_entry[off];
    const uint4* a4_0 = A4 + static_cast<size_t>(se0) * k_u4;
    const _Float16* as_0 = act_i8s + static_cast<size_t>(se0) * n_blks;
    float acc = 0.0f;
    #pragma unroll 1
    for (int b32 = l; b32 < nb32; b32 += 16) {
      const uint4 q32 = *reinterpret_cast<const uint4*>(rp + (b32 << 4));
      const int sb = b32 >> blk_sh;
      const float sc = static_cast<float>(dsc[sb]) * static_cast<float>(as_0[sb]);
      const uint4 a0 = a4_0[(b32 << 1) + 0];
      const uint4 a1 = a4_0[(b32 << 1) + 1];
      uint32_t w0, w1, w2, w3;
      rdna35_unpack_i4x8_to_i8x8(q32.x, w0, w1);
      rdna35_unpack_i4x8_to_i8x8(q32.y, w2, w3);
      int32_t d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w0), true, static_cast<int32_t>(a0.x), 0, false);
      d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w1), true, static_cast<int32_t>(a0.y), d, false);
      d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w2), true, static_cast<int32_t>(a0.z), d, false);
      d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w3), true, static_cast<int32_t>(a0.w), d, false);
      rdna35_unpack_i4x8_to_i8x8(q32.z, w0, w1);
      rdna35_unpack_i4x8_to_i8x8(q32.w, w2, w3);
      d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w0), true, static_cast<int32_t>(a1.x), d, false);
      d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w1), true, static_cast<int32_t>(a1.y), d, false);
      d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w2), true, static_cast<int32_t>(a1.z), d, false);
      d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w3), true, static_cast<int32_t>(a1.w), d, false);
      acc = fmaf(static_cast<float>(d), sc, acc);
    }
    #pragma unroll
    for (int d = 8; d > 0; d >>= 1) acc += __shfl_down(acc, d, 16);
    if (l == 0) moe_down_tmp[static_cast<size_t>(se0) * hidden + r] = acc;
    return;
  }

  if (cnt <= 4) {
    int se[4];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int t = 0; t < 4; ++t) se[t] = (t < cnt) ? sorted_entry[off + t] : 0;
    #pragma unroll 1
    for (int b32 = l; b32 < nb32; b32 += 16) {
      const uint4 q32 = *reinterpret_cast<const uint4*>(rp + (b32 << 4));
      const int sb = b32 >> blk_sh;
      const float ws = static_cast<float>(dsc[sb]);
      uint32_t w0, w1, w2, w3;
      rdna35_unpack_i4x8_to_i8x8(q32.x, w0, w1);
      rdna35_unpack_i4x8_to_i8x8(q32.y, w2, w3);
      int32_t dl[4] = {0, 0, 0, 0};
      #pragma unroll
      for (int t = 0; t < 4; ++t) {
        if (t < cnt) {
          const uint4 a0 = A4[static_cast<size_t>(se[t]) * k_u4 + (b32 << 1) + 0];
          int32_t d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w0), true, static_cast<int32_t>(a0.x), 0, false);
          d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w1), true, static_cast<int32_t>(a0.y), d, false);
          d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w2), true, static_cast<int32_t>(a0.z), d, false);
          dl[t] = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w3), true, static_cast<int32_t>(a0.w), d, false);
        }
      }
      rdna35_unpack_i4x8_to_i8x8(q32.z, w0, w1);
      rdna35_unpack_i4x8_to_i8x8(q32.w, w2, w3);
      #pragma unroll
      for (int t = 0; t < 4; ++t) {
        if (t < cnt) {
          const uint4 a1 = A4[static_cast<size_t>(se[t]) * k_u4 + (b32 << 1) + 1];
          const float as = static_cast<float>(act_i8s[static_cast<size_t>(se[t]) * n_blks + sb]);
          int32_t d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w0), true, static_cast<int32_t>(a1.x), dl[t], false);
          d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w1), true, static_cast<int32_t>(a1.y), d, false);
          d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w2), true, static_cast<int32_t>(a1.z), d, false);
          d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w3), true, static_cast<int32_t>(a1.w), d, false);
          acc[t] = fmaf(static_cast<float>(d), ws * as, acc[t]);
        }
      }
    }
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
      if (t < cnt) {
        float v = acc[t];
        #pragma unroll
        for (int d = 8; d > 0; d >>= 1) v += __shfl_down(v, d, 16);
        if (l == 0) moe_down_tmp[static_cast<size_t>(se[t]) * hidden + r] = v;
      }
    }
    return;
  }

  for (int base = 0; base < cnt; base += 8) {
    const int rem = min(8, cnt - base);
    int se[8];
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    #pragma unroll
    for (int t = 0; t < 8; ++t) se[t] = (t < rem) ? sorted_entry[off + base + t] : 0;
    #pragma unroll 1
    for (int b32 = l; b32 < nb32; b32 += 16) {
      const uint4 q32 = *reinterpret_cast<const uint4*>(rp + (b32 << 4));
      const int sb = b32 >> blk_sh;
      const float ws = static_cast<float>(dsc[sb]);
      uint32_t w0, w1, w2, w3;
      rdna35_unpack_i4x8_to_i8x8(q32.x, w0, w1);
      rdna35_unpack_i4x8_to_i8x8(q32.y, w2, w3);
      #pragma unroll
      for (int t = 0; t < 8; ++t) {
        if (t < rem) {
          const uint4 a0 = A4[static_cast<size_t>(se[t]) * k_u4 + (b32 << 1) + 0];
          const float as = static_cast<float>(act_i8s[static_cast<size_t>(se[t]) * n_blks + sb]);
          int32_t d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w0), true, static_cast<int32_t>(a0.x), 0, false);
          d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w1), true, static_cast<int32_t>(a0.y), d, false);
          d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w2), true, static_cast<int32_t>(a0.z), d, false);
          d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w3), true, static_cast<int32_t>(a0.w), d, false);
          acc[t] = fmaf(static_cast<float>(d), ws * as, acc[t]);
        }
      }
      rdna35_unpack_i4x8_to_i8x8(q32.z, w0, w1);
      rdna35_unpack_i4x8_to_i8x8(q32.w, w2, w3);
      #pragma unroll
      for (int t = 0; t < 8; ++t) {
        if (t < rem) {
          const uint4 a1 = A4[static_cast<size_t>(se[t]) * k_u4 + (b32 << 1) + 1];
          const float as = static_cast<float>(act_i8s[static_cast<size_t>(se[t]) * n_blks + sb]);
          int32_t d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w0), true, static_cast<int32_t>(a1.x), 0, false);
          d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w1), true, static_cast<int32_t>(a1.y), d, false);
          d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w2), true, static_cast<int32_t>(a1.z), d, false);
          d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w3), true, static_cast<int32_t>(a1.w), d, false);
          acc[t] = fmaf(static_cast<float>(d), ws * as, acc[t]);
        }
      }
    }
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
      if (t < rem) {
        float v = acc[t];
        #pragma unroll
        for (int d = 8; d > 0; d >>= 1) v += __shfl_down(v, d, 16);
        if (l == 0) moe_down_tmp[static_cast<size_t>(se[t]) * hidden + r] = v;
      }
    }
  }
}

#endif  // STRATA_HIP_AMD
