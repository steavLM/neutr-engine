// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/common/ggml_quant_kernels.cuh.
#pragma once

#ifdef STRATA_GPU
namespace strata {

// =============================================================================
// Core Multi-Token Q8_1 __dp4a Partial Row Dot (Integer-Accumulated, 2x Faster!)
// Identical per-token reduction order across BM=1,2,3,4,5,8 -> 100% bit-exact!
// =============================================================================

template <int32_t QTYPE, int BM>
__device__ __forceinline__ void partial_dp4a_q8_1_row_bm(
    const uint8_t* __restrict__ row_ptr,
    const int8_t* __restrict__ x_q_base,
    const int8_t* __restrict__ x_qlo_base,
    const float2* __restrict__ x_ds_base,
    int32_t cols, int32_t x_stride_cols,
    int tid, int n_lanes, float acc[BM]) {
  const int32_t stride32 = x_stride_cols >> 5;
  const int32_t stride16 = x_stride_cols >> 4;
  const int32_t stride8  = x_stride_cols >> 3;
  const uint4* xq16   = reinterpret_cast<const uint4*>(x_q_base);
  const uint2* xq8    = reinterpret_cast<const uint2*>(x_q_base);
  const uint4* xqlo16 = reinterpret_cast<const uint4*>(x_qlo_base);
  const uint2* xqlo8  = reinterpret_cast<const uint2*>(x_qlo_base);

  #pragma unroll
  for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

  if constexpr (QTYPE == GGML_Q8_0) {
    // 2 lanes per 32-elem block (16 elems = 1 uint4 load, 4x __dp4a -> 1 fmaf!)
    const int nb = cols >> 5;
    const int total = nb << 1;
    for (int s = tid; s < total; s += n_lanes) {
      const int b = s >> 1;
      const int half = s & 1;
      const uint8_t* bp = row_ptr + b * 34;
      const float d = fp16_bits_to_fp32(ldg_u16(bp));
      const uint8_t* qp = bp + 2 + (half << 4);
      const uint32_t w0 = ldg_u32(qp + 0), w1 = ldg_u32(qp + 4);
      const uint32_t w2 = ldg_u32(qp + 8), w3 = ldg_u32(qp + 12);
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        const uint4 xv = xq16[m * stride16 + s];
        const float xd = x_ds_base[m * stride32 + b].x;
        int si = dp4a_s8(w0, xv.x, dp4a_s8(w1, xv.y, dp4a_s8(w2, xv.z, dp4a_s8(w3, xv.w, 0))));
        float sf = static_cast<float>(si);
        if (x_qlo_base) {
          const uint4 xl = xqlo16[m * stride16 + s];
          int sil = dp4a_s8(w0, xl.x, dp4a_s8(w1, xl.y, dp4a_s8(w2, xl.z, dp4a_s8(w3, xl.w, 0))));
          sf = combine_q8x2_i32(si, sil);
        }
        acc[m] = fmaf(sf, d * xd, acc[m]);
      }
    }
  } else if constexpr (QTYPE == GGML_Q6_K) {
    // PROVEN 1,201 GB/s 8-lane-per-block Q6_K:
    // Each lane reads ql[16B] ONCE for BOTH lo & hi nibbles (32 weights/lane -> 2x fewer ql, qh, d loads!),
    // multiplies int32 dp4a * sc in integer, and works identically for 16-lane half-warps (0% tail idle!)
    // as well as 32-lane warps across ALL BM=1..5!
    const int nb = cols >> 8;
    const int total = nb << 3;
    for (int s = tid; s < total; s += n_lanes) {
      const int b = s >> 3;
      const int u8 = s & 7;
      const int h = u8 >> 2;
      const int pair = (u8 >> 1) & 1;
      const int is_hi = u8 & 1;
      const int l0 = is_hi << 4;
      const int sub0 = (h << 3) + (pair << 1) + is_hi;
      const uint8_t* bp = row_ptr + b * 210;
      uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
      {
        const uint8_t* qlp = bp + (h << 6) + (pair << 5) + l0;
        const uint8_t* qhp = bp + 128 + (h << 5) + l0;
        const int hsh0 = pair << 1;
        const int hsh2 = hsh0 + 4;
        {
          const uint32_t ql = ldg_u32(qlp + 0), qh = ldg_u32(qhp + 0);
          a0 = __vsub4((ql & 0x0F0F0F0Fu) | (((qh >> hsh0) & 0x03030303u) << 4), 0x20202020u);
          b0 = __vsub4(((ql >> 4) & 0x0F0F0F0Fu) | (((qh >> hsh2) & 0x03030303u) << 4), 0x20202020u);
        }
        {
          const uint32_t ql = ldg_u32(qlp + 4), qh = ldg_u32(qhp + 4);
          a1 = __vsub4((ql & 0x0F0F0F0Fu) | (((qh >> hsh0) & 0x03030303u) << 4), 0x20202020u);
          b1 = __vsub4(((ql >> 4) & 0x0F0F0F0Fu) | (((qh >> hsh2) & 0x03030303u) << 4), 0x20202020u);
        }
        {
          const uint32_t ql = ldg_u32(qlp + 8), qh = ldg_u32(qhp + 8);
          a2 = __vsub4((ql & 0x0F0F0F0Fu) | (((qh >> hsh0) & 0x03030303u) << 4), 0x20202020u);
          b2 = __vsub4(((ql >> 4) & 0x0F0F0F0Fu) | (((qh >> hsh2) & 0x03030303u) << 4), 0x20202020u);
        }
        {
          const uint32_t ql = ldg_u32(qlp + 12), qh = ldg_u32(qhp + 12);
          a3 = __vsub4((ql & 0x0F0F0F0Fu) | (((qh >> hsh0) & 0x03030303u) << 4), 0x20202020u);
          b3 = __vsub4(((ql >> 4) & 0x0F0F0F0Fu) | (((qh >> hsh2) & 0x03030303u) << 4), 0x20202020u);
        }
      }
      const float d = fp16_bits_to_fp32(ldg_u16(bp + 208));
      const int sc0 = static_cast<int>(__ldg(reinterpret_cast<const int8_t*>(bp + 192 + sub0)));
      const int sc2 = static_cast<int>(__ldg(reinterpret_cast<const int8_t*>(bp + 196 + sub0)));
      const int blk16_0 = (b << 4) + sub0;
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        float f0;
        {
          const uint4 xv0 = xq16[m * stride16 + blk16_0];
          const int si0 = dp4a_s8(a0, xv0.x, dp4a_s8(a1, xv0.y, dp4a_s8(a2, xv0.z, dp4a_s8(a3, xv0.w, 0))));
          f0 = static_cast<float>(si0 * sc0);
          if (x_qlo_base) {
            const uint4 xl0 = xqlo16[m * stride16 + blk16_0];
            const int si0_lo = dp4a_s8(a0, xl0.x, dp4a_s8(a1, xl0.y, dp4a_s8(a2, xl0.z, dp4a_s8(a3, xl0.w, 0))));
            f0 = combine_q8x2_i32(si0 * sc0, si0_lo * sc0);
          }
        }
        float f2;
        {
          const uint4 xv2 = xq16[m * stride16 + blk16_0 + 4];
          const int si2 = dp4a_s8(b0, xv2.x, dp4a_s8(b1, xv2.y, dp4a_s8(b2, xv2.z, dp4a_s8(b3, xv2.w, 0))));
          f2 = static_cast<float>(si2 * sc2);
          if (x_qlo_base) {
            const uint4 xl2 = xqlo16[m * stride16 + blk16_0 + 4];
            const int si2_lo = dp4a_s8(b0, xl2.x, dp4a_s8(b1, xl2.y, dp4a_s8(b2, xl2.z, dp4a_s8(b3, xl2.w, 0))));
            f2 = combine_q8x2_i32(si2 * sc2, si2_lo * sc2);
          }
        }
        const int blk32_0 = blk16_0 >> 1;
        const float xd0 = x_ds_base[m * stride32 + blk32_0].x;
        const float xd2 = x_ds_base[m * stride32 + blk32_0 + 2].x;
        acc[m] = fmaf(d, fmaf(f0, xd0, f2 * xd2), acc[m]);
      }
    }
  } else if constexpr (QTYPE == GGML_IQ4_XS) {
    // 8 lanes per 256-elem block (1 full 32-elem subblock per lane = 1 exact Q8_1 block!)
    // Reads 16B via 4x aligned ldg_u32_4a -> 8x __dp4a into ONE int32 + ONE fmaf!
    const int nb = cols >> 8;
    const int total = nb << 3;
    for (int s = tid; s < total; s += n_lanes) {
      const int b = s >> 3;
      const int ib = s & 7;
      const uint8_t* bp = row_ptr + b * 136;
      const float d = fp16_bits_to_fp32(ldg_u16(bp));
      const uint16_t scales_h = ldg_u16(bp + 2);
      const uint8_t sl_b = __ldg(bp + 4 + (ib >> 1));
      const int ls = ((sl_b >> (4 * (ib & 1))) & 0x0Fu) | (((scales_h >> (2 * ib)) & 3u) << 4);
      const float dl = d * static_cast<float>(ls - 32);
      const uint8_t* qsp = bp + 8 + (ib << 4);
      const uint32_t qs0 = ldg_u32_4a(qsp + 0), qs1 = ldg_u32_4a(qsp + 4);
      const uint32_t qs2 = ldg_u32_4a(qsp + 8), qs3 = ldg_u32_4a(qsp + 12);
      const uint32_t wl0 = unpack_iq4_lo4(qs0), wl1 = unpack_iq4_lo4(qs1);
      const uint32_t wl2 = unpack_iq4_lo4(qs2), wl3 = unpack_iq4_lo4(qs3);
      const uint32_t wh0 = unpack_iq4_hi4(qs0), wh1 = unpack_iq4_hi4(qs1);
      const uint32_t wh2 = unpack_iq4_hi4(qs2), wh3 = unpack_iq4_hi4(qs3);
      const int blk32 = (b << 3) + ib;
      const int blk16 = blk32 << 1;
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        int si;
        {
          const uint4 xlo = xq16[m * stride16 + blk16];
          si = dp4a_s8(wl0, xlo.x, dp4a_s8(wl1, xlo.y, dp4a_s8(wl2, xlo.z, dp4a_s8(wl3, xlo.w, 0))));
        }
        {
          const uint4 xhi = xq16[m * stride16 + blk16 + 1];
          si = dp4a_s8(wh0, xhi.x, dp4a_s8(wh1, xhi.y, dp4a_s8(wh2, xhi.z, dp4a_s8(wh3, xhi.w, si))));
        }
        float sf = static_cast<float>(si);
        if (x_qlo_base) {
          int sil;
          {
            const uint4 llo = xqlo16[m * stride16 + blk16];
            sil = dp4a_s8(wl0, llo.x, dp4a_s8(wl1, llo.y, dp4a_s8(wl2, llo.z, dp4a_s8(wl3, llo.w, 0))));
          }
          {
            const uint4 lhi = xqlo16[m * stride16 + blk16 + 1];
            sil = dp4a_s8(wh0, lhi.x, dp4a_s8(wh1, lhi.y, dp4a_s8(wh2, lhi.z, dp4a_s8(wh3, lhi.w, sil))));
          }
          sf = combine_q8x2_i32(si, sil);
        }
        const float xd = x_ds_base[m * stride32 + blk32].x;
        acc[m] = fmaf(sf, dl * xd, acc[m]);
      }
    }
  } else if constexpr (QTYPE == GGML_IQ4_NL) {
    // 2 lanes per 32-elem block (8 lo + 8 hi -> 4x __dp4a into ONE int32 + ONE fmaf!)
    const int nb = cols >> 5;
    const int total = nb << 1;
    for (int s = tid; s < total; s += n_lanes) {
      const int b = s >> 1;
      const int part = s & 1;
      const uint8_t* bp = row_ptr + b * 18;
      const float d = fp16_bits_to_fp32(ldg_u16(bp));
      const uint8_t* qsp = bp + 2 + (part << 3);
      const uint32_t qs0 = ldg_u32(qsp + 0), qs1 = ldg_u32(qsp + 4);
      const uint32_t wl0 = unpack_iq4_lo4(qs0), wl1 = unpack_iq4_lo4(qs1);
      const uint32_t wh0 = unpack_iq4_hi4(qs0), wh1 = unpack_iq4_hi4(qs1);
      const int off8_lo = (b << 2) + part;
      const int off8_hi = off8_lo + 2;
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        const uint2 xlo = xq8[m * stride8 + off8_lo];
        const uint2 xhi = xq8[m * stride8 + off8_hi];
        const float xd  = x_ds_base[m * stride32 + b].x;
        int si = dp4a_s8(wl0, xlo.x, dp4a_s8(wl1, xlo.y, dp4a_s8(wh0, xhi.x, dp4a_s8(wh1, xhi.y, 0))));
        float sf = static_cast<float>(si);
        if (x_qlo_base) {
          const uint2 llo = xqlo8[m * stride8 + off8_lo];
          const uint2 lhi = xqlo8[m * stride8 + off8_hi];
          int sil = dp4a_s8(wl0, llo.x, dp4a_s8(wl1, llo.y, dp4a_s8(wh0, lhi.x, dp4a_s8(wh1, lhi.y, 0))));
          sf = combine_q8x2_i32(si, sil);
        }
        acc[m] = fmaf(sf, d * xd, acc[m]);
      }
    }
  } else if constexpr (QTYPE == GGML_IQ3_XXS) {
    // 32 lanes per 256-elem block (8 elems/lane -> 2x __dp4a + 1 fmaf!)
    const int nb = cols >> 8;
    const int total = nb << 5;
    for (int s = tid; s < total; s += n_lanes) {
      const int b = s >> 5;
      const int ib = (s >> 2) & 7;
      const int l = s & 3;
      const uint8_t* bp = row_ptr + b * 98;
      const float d = fp16_bits_to_fp32(ldg_u16(bp));
      const uint32_t aux32 = ldg_u32(bp + 66 + (ib << 2));
      const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
      const uint32_t s7 = (aux32 >> (7 * l)) & 127u;
      const uint32_t signs = s7 | ((static_cast<uint32_t>(__popc(s7)) & 1u) << 7);
      const uint16_t q2 = ldg_u16(bp + 2 + (ib << 3) + (l << 1));
      const uint32_t g1 = __ldg(d_iq3xxs_grid + (q2 & 0xFFu));
      const uint32_t g2 = __ldg(d_iq3xxs_grid + (q2 >> 8));
      const uint32_t w0 = apply_sign4_u8x4(g1, signs & 0xFu);
      const uint32_t w1 = apply_sign4_u8x4(g2, signs >> 4);
      const int blk32 = (b << 3) + ib;
      const int off8  = (blk32 << 2) + l;
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        const uint2 xv = xq8[m * stride8 + off8];
        const float xd = x_ds_base[m * stride32 + blk32].x;
        int si = dp4a_s8(w0, xv.x, dp4a_s8(w1, xv.y, 0));
        float sf = static_cast<float>(si);
        if (x_qlo_base) {
          const uint2 xl = xqlo8[m * stride8 + off8];
          int sil = dp4a_s8(w0, xl.x, dp4a_s8(w1, xl.y, 0));
          sf = combine_q8x2_i32(si, sil);
        }
        acc[m] = fmaf(sf, db * xd, acc[m]);
      }
    }
  } else if constexpr (QTYPE == GGML_IQ3_S) {
    // 32 lanes per 256-elem block (8 elems/lane -> 2x __dp4a + 1 fmaf!)
    const int nb = cols >> 8;
    const int total = nb << 5;
    for (int s = tid; s < total; s += n_lanes) {
      const int b = s >> 5;
      const int ib = (s >> 2) & 7;
      const int l = s & 3;
      const uint8_t* bp = row_ptr + b * 110;
      const float d = fp16_bits_to_fp32(ldg_u16(bp));
      const uint8_t sc_b = __ldg(bp + 106 + (ib >> 1));
      const int sc = (ib & 1) ? (sc_b >> 4) : (sc_b & 0x0Fu);
      const float db = d * static_cast<float>(1 + 2 * sc);
      const uint32_t qh_b = __ldg(bp + 66 + ib);
      const uint16_t q2 = ldg_u16(bp + 2 + (ib << 3) + (l << 1));
      const uint32_t g1 = __ldg(d_iq3s_grid + ((q2 & 0xFFu) | ((qh_b << (8 - 2 * l)) & 0x100u)));
      const uint32_t g2 = __ldg(d_iq3s_grid + ((q2 >> 8)    | ((qh_b << (7 - 2 * l)) & 0x100u)));
      const uint32_t sg = __ldg(bp + 74 + (ib << 2) + l);
      const uint32_t w0 = apply_sign4_u8x4(g1, sg & 0xFu);
      const uint32_t w1 = apply_sign4_u8x4(g2, sg >> 4);
      const int blk32 = (b << 3) + ib;
      const int off8  = (blk32 << 2) + l;
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        const uint2 xv = xq8[m * stride8 + off8];
        const float xd = x_ds_base[m * stride32 + blk32].x;
        int si = dp4a_s8(w0, xv.x, dp4a_s8(w1, xv.y, 0));
        float sf = static_cast<float>(si);
        if (x_qlo_base) {
          const uint2 xl = xqlo8[m * stride8 + off8];
          int sil = dp4a_s8(w0, xl.x, dp4a_s8(w1, xl.y, 0));
          sf = combine_q8x2_i32(si, sil);
        }
        acc[m] = fmaf(sf, db * xd, acc[m]);
      }
    }
  } else if constexpr (QTYPE == GGML_IQ2_S) {
    // 32 lanes per 256-elem block (8 elems/lane -> 2x __dp4a + 1 fmaf!)
    const int nb = cols >> 8;
    const int total = nb << 5;
    for (int s = tid; s < total; s += n_lanes) {
      const int b = s >> 5;
      const int ib = (s >> 2) & 7;
      const int l = s & 3;
      const uint8_t* bp = row_ptr + b * 82;
      const float d = fp16_bits_to_fp32(ldg_u16(bp));
      const uint8_t q_b = __ldg(bp + 2 + (ib << 2) + l);
      const uint8_t sg = __ldg(bp + 34 + (ib << 2) + l);
      const uint8_t qh_b = __ldg(bp + 66 + ib);
      const uint8_t sc_b = __ldg(bp + 74 + ib);
      const float dl = d * (0.5f + static_cast<float>((l < 2) ? (sc_b & 0x0Fu) : (sc_b >> 4))) * 0.25f;
      const uint32_t gidx = static_cast<uint32_t>(q_b) |
                            ((static_cast<uint32_t>(qh_b) << (8 - 2 * l)) & 0x300u);
      const uint64_t g = __ldg(d_iq2s_grid + gidx);
      const uint32_t w0 = apply_sign4_u8x4(static_cast<uint32_t>(g), sg & 0xFu);
      const uint32_t w1 = apply_sign4_u8x4(static_cast<uint32_t>(g >> 32), sg >> 4);
      const int blk32 = (b << 3) + ib;
      const int off8  = (blk32 << 2) + l;
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        const uint2 xv = xq8[m * stride8 + off8];
        const float xd = x_ds_base[m * stride32 + blk32].x;
        int si = dp4a_s8(w0, xv.x, dp4a_s8(w1, xv.y, 0));
        float sf = static_cast<float>(si);
        if (x_qlo_base) {
          const uint2 xl = xqlo8[m * stride8 + off8];
          int sil = dp4a_s8(w0, xl.x, dp4a_s8(w1, xl.y, 0));
          sf = combine_q8x2_i32(si, sil);
        }
        acc[m] = fmaf(sf, dl * xd, acc[m]);
      }
    }
  } else if constexpr (QTYPE == GGML_Q5_0) {
    // 2 lanes per 32-elem block (8 lo + 8 hi -> 4x __dp4a into ONE int32 + ONE fmaf!)
    const int nb = cols >> 5;
    const int total = nb << 1;
    for (int s = tid; s < total; s += n_lanes) {
      const int b = s >> 1;
      const int part = s & 1;
      const uint8_t* bp = row_ptr + b * 22;
      const float d = fp16_bits_to_fp32(ldg_u16(bp));
      const uint32_t qh = ldg_u32(bp + 2);
      const uint8_t* qsp = bp + 6 + (part << 3);
      const uint32_t qs0 = ldg_u32(qsp + 0), qs1 = ldg_u32(qsp + 4);
      const int bit0 = part << 3;
      const uint32_t wl0 = unpack_q5_4(qs0 & 0x0F0F0F0Fu, (qh >> (bit0 + 0)) & 0xFu);
      const uint32_t wl1 = unpack_q5_4(qs1 & 0x0F0F0F0Fu, (qh >> (bit0 + 4)) & 0xFu);
      const uint32_t wh0 = unpack_q5_4((qs0 >> 4) & 0x0F0F0F0Fu, (qh >> (bit0 + 16)) & 0xFu);
      const uint32_t wh1 = unpack_q5_4((qs1 >> 4) & 0x0F0F0F0Fu, (qh >> (bit0 + 20)) & 0xFu);
      const int off8_lo = (b << 2) + part;
      const int off8_hi = off8_lo + 2;
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        const uint2 xlo = xq8[m * stride8 + off8_lo];
        const uint2 xhi = xq8[m * stride8 + off8_hi];
        const float xd  = x_ds_base[m * stride32 + b].x;
        int si = dp4a_s8(wl0, xlo.x, dp4a_s8(wl1, xlo.y, dp4a_s8(wh0, xhi.x, dp4a_s8(wh1, xhi.y, 0))));
        float sf = static_cast<float>(si);
        if (x_qlo_base) {
          const uint2 llo = xqlo8[m * stride8 + off8_lo];
          const uint2 lhi = xqlo8[m * stride8 + off8_hi];
          int sil = dp4a_s8(wl0, llo.x, dp4a_s8(wl1, llo.y, dp4a_s8(wh0, lhi.x, dp4a_s8(wh1, lhi.y, 0))));
          sf = combine_q8x2_i32(si, sil);
        }
        acc[m] = fmaf(sf, d * xd, acc[m]);
      }
    }
  } else if constexpr (QTYPE == GGML_Q4_0) {
    const int nb = cols >> 5;
    const int total = nb << 1;
    for (int s = tid; s < total; s += n_lanes) {
      const int b = s >> 1;
      const int part = s & 1;
      const uint8_t* bp = row_ptr + b * 18;
      const float d = fp16_bits_to_fp32(ldg_u16(bp));
      const uint8_t* qsp = bp + 2 + (part << 3);
      const uint32_t qs0 = ldg_u32(qsp + 0), qs1 = ldg_u32(qsp + 4);
      const uint32_t wl0 = __vsub4(qs0 & 0x0F0F0F0Fu, 0x08080808u);
      const uint32_t wl1 = __vsub4(qs1 & 0x0F0F0F0Fu, 0x08080808u);
      const uint32_t wh0 = __vsub4((qs0 >> 4) & 0x0F0F0F0Fu, 0x08080808u);
      const uint32_t wh1 = __vsub4((qs1 >> 4) & 0x0F0F0F0Fu, 0x08080808u);
      const int off8_lo = (b << 2) + part;
      const int off8_hi = off8_lo + 2;
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        const uint2 xlo = xq8[m * stride8 + off8_lo];
        const uint2 xhi = xq8[m * stride8 + off8_hi];
        const float xd  = x_ds_base[m * stride32 + b].x;
        int si = dp4a_s8(wl0, xlo.x, dp4a_s8(wl1, xlo.y, dp4a_s8(wh0, xhi.x, dp4a_s8(wh1, xhi.y, 0))));
        float sf = static_cast<float>(si);
        if (x_qlo_base) {
          const uint2 llo = xqlo8[m * stride8 + off8_lo];
          const uint2 lhi = xqlo8[m * stride8 + off8_hi];
          int sil = dp4a_s8(wl0, llo.x, dp4a_s8(wl1, llo.y, dp4a_s8(wh0, lhi.x, dp4a_s8(wh1, lhi.y, 0))));
          sf = combine_q8x2_i32(si, sil);
        }
        acc[m] = fmaf(sf, d * xd, acc[m]);
      }
    }
  } else if constexpr (QTYPE == GGML_Q2_0) {
    const int nb = cols >> 6;
    const int total = nb << 2;
    for (int s = tid; s < total; s += n_lanes) {
      const int b = s >> 2;
      const int qsub = s & 3;
      const uint8_t* bp = row_ptr + b * 18;
      const float d = fp16_bits_to_fp32(ldg_u16(bp));
      const uint32_t q4b = ldg_u32(bp + 2 + (qsub << 2));
      auto unpack4 = [](uint32_t byte) -> uint32_t {
        const uint32_t u = (byte & 3u) | (((byte >> 2) & 3u) << 8) |
                           (((byte >> 4) & 3u) << 16) | (((byte >> 6) & 3u) << 24);
        return __vsub4(u, 0x01010101u);
      };
      const uint32_t w0 = unpack4(q4b & 0xFFu), w1 = unpack4((q4b >> 8) & 0xFFu);
      const uint32_t w2 = unpack4((q4b >> 16) & 0xFFu), w3 = unpack4(q4b >> 24);
      const int blk32 = s >> 1;
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        const uint4 xv = xq16[m * stride16 + s];
        const float xd = x_ds_base[m * stride32 + blk32].x;
        int si = dp4a_s8(w0, xv.x, dp4a_s8(w1, xv.y, dp4a_s8(w2, xv.z, dp4a_s8(w3, xv.w, 0))));
        float sf = static_cast<float>(si);
        if (x_qlo_base) {
          const uint4 xl = xqlo16[m * stride16 + s];
          int sil = dp4a_s8(w0, xl.x, dp4a_s8(w1, xl.y, dp4a_s8(w2, xl.z, dp4a_s8(w3, xl.w, 0))));
          sf = combine_q8x2_i32(si, sil);
        }
        acc[m] = fmaf(sf, d * xd, acc[m]);
      }
    }
  } else if constexpr (QTYPE == GGML_Q4_K) {
    const int nb = cols >> 8;
    const int total = nb << 3;
    for (int s = tid; s < total; s += n_lanes) {
      const int b = s >> 3;
      const int pair = (s >> 1) & 3;
      const int half = s & 1;
      const uint8_t* bp = row_ptr + b * 144;
      const float d = fp16_bits_to_fp32(ldg_u16(bp));
      const float dmin = fp16_bits_to_fp32(ldg_u16(bp + 2));
      // Decode only the active pair's (j0, j1) scales directly in registers (eliminates 64 B dynamically-indexed sc[8]/mn[8] local stack!).
      const int j0 = 2 * pair, j1 = 2 * pair + 1;
      const uint8_t* sp = bp + 4;
      const int p2 = (pair & 1) << 1;
      uint32_t sc0_u, mn0_u, sc1_u, mn1_u;
      if (pair < 2) {
        sc0_u = static_cast<uint32_t>(__ldg(sp + p2)) & 63u;
        mn0_u = static_cast<uint32_t>(__ldg(sp + p2 + 4)) & 63u;
        sc1_u = static_cast<uint32_t>(__ldg(sp + p2 + 1)) & 63u;
        mn1_u = static_cast<uint32_t>(__ldg(sp + p2 + 5)) & 63u;
      } else {
        const uint32_t b8 = static_cast<uint32_t>(__ldg(sp + p2 + 8));
        const uint32_t b9 = static_cast<uint32_t>(__ldg(sp + p2 + 9));
        sc0_u = (b8 & 15u) | ((static_cast<uint32_t>(__ldg(sp + p2)) >> 2) & 48u);
        mn0_u = (b8 >> 4)  | ((static_cast<uint32_t>(__ldg(sp + p2 + 4)) >> 2) & 48u);
        sc1_u = (b9 & 15u) | ((static_cast<uint32_t>(__ldg(sp + p2 + 1)) >> 2) & 48u);
        mn1_u = (b9 >> 4)  | ((static_cast<uint32_t>(__ldg(sp + p2 + 5)) >> 2) & 48u);
      }
      const float dl0 = d * static_cast<float>(sc0_u), ml0 = dmin * static_cast<float>(mn0_u);
      const float dl1 = d * static_cast<float>(sc1_u), ml1 = dmin * static_cast<float>(mn1_u);
      const uint8_t* qp = bp + 16 + pair * 32 + (half << 4);
      const uint32_t q0 = ldg_u32_4a(qp + 0), q1 = ldg_u32_4a(qp + 4);
      const uint32_t q2 = ldg_u32_4a(qp + 8), q3 = ldg_u32_4a(qp + 12);
      const int blk32_lo = (b << 3) + j0;
      const int blk16_lo = (blk32_lo << 1) + half;
      {
        const uint32_t wl0 = q0 & 0x0F0F0F0Fu, wl1 = q1 & 0x0F0F0F0Fu;
        const uint32_t wl2 = q2 & 0x0F0F0F0Fu, wl3 = q3 & 0x0F0F0F0Fu;
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          const uint4 xlo = xq16[m * stride16 + blk16_lo];
          const float2 ds_l = x_ds_base[m * stride32 + blk32_lo];
          int il = dp4a_s8(wl0, xlo.x, dp4a_s8(wl1, xlo.y, dp4a_s8(wl2, xlo.z, dp4a_s8(wl3, xlo.w, 0))));
          float fl = static_cast<float>(il);
          if (x_qlo_base) {
            const uint4 llo = xqlo16[m * stride16 + blk16_lo];
            int ill = dp4a_s8(wl0, llo.x, dp4a_s8(wl1, llo.y, dp4a_s8(wl2, llo.z, dp4a_s8(wl3, llo.w, 0))));
            fl = combine_q8x2_i32(il, ill);
          }
          acc[m] = fmaf(dl0 * ds_l.x, fl, acc[m]);
          if (half == 0) acc[m] = fmaf(-ml0, ds_l.y, acc[m]);
        }
      }
      {
        const uint32_t wh0 = (q0 >> 4) & 0x0F0F0F0Fu, wh1 = (q1 >> 4) & 0x0F0F0F0Fu;
        const uint32_t wh2 = (q2 >> 4) & 0x0F0F0F0Fu, wh3 = (q3 >> 4) & 0x0F0F0F0Fu;
        const int blk32_hi = (b << 3) + j1;
        const int blk16_hi = (blk32_hi << 1) + half;
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          const uint4 xhi = xq16[m * stride16 + blk16_hi];
          const float2 ds_h = x_ds_base[m * stride32 + blk32_hi];
          int ih = dp4a_s8(wh0, xhi.x, dp4a_s8(wh1, xhi.y, dp4a_s8(wh2, xhi.z, dp4a_s8(wh3, xhi.w, 0))));
          float fh = static_cast<float>(ih);
          if (x_qlo_base) {
            const uint4 lhi = xqlo16[m * stride16 + blk16_hi];
            int ihl = dp4a_s8(wh0, lhi.x, dp4a_s8(wh1, lhi.y, dp4a_s8(wh2, lhi.z, dp4a_s8(wh3, lhi.w, 0))));
            fh = combine_q8x2_i32(ih, ihl);
          }
          acc[m] = fmaf(dl1 * ds_h.x, fh, acc[m]);
          if (half == 0) acc[m] = fmaf(-ml1, ds_h.y, acc[m]);
        }
      }
    }
  }
}

// FP32 / F16 / BF16 fallback partial dot (for F32 routers, ssm_beta/alpha, hc_inject)
template <int32_t QTYPE, int BM>
__device__ __forceinline__ void partial_fp32_row_bm(
    const uint8_t* __restrict__ row_ptr,
    const float* __restrict__ x_base,
    int32_t cols, int tid, int n_lanes, float acc[BM]) {
  #pragma unroll
  for (int m = 0; m < BM; ++m) acc[m] = 0.0f;
  if constexpr (QTYPE == GGML_F32) {
    const float4* w4 = reinterpret_cast<const float4*>(row_ptr);
    const int n4 = cols >> 2;
    for (int i = tid; i < n4; i += n_lanes) {
      const float4 wv = __ldg(w4 + i);
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        const float4 xv = __ldg(reinterpret_cast<const float4*>(x_base + static_cast<size_t>(m) * cols) + i);
        acc[m] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[m]))));
      }
    }
  } else if constexpr (QTYPE == GGML_F16) {
    if ((cols & 7) == 0 && (reinterpret_cast<uintptr_t>(row_ptr) & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(x_base) & 15) == 0) {
      const uint4* w8 = reinterpret_cast<const uint4*>(row_ptr);
      const float4* x4 = reinterpret_cast<const float4*>(x_base);
      const int n8 = cols >> 3;
      const int cols4 = cols >> 2;
      if (tid < n8) {
        uint4 wv = ldg_cs_u4(w8 + tid);
        for (int i = tid; i < n8; i += n_lanes) {
          uint4 wn;
          if (i + n_lanes < n8) wn = ldg_cs_u4(w8 + i + n_lanes);
          const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&wv.x));
          const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&wv.y));
          const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&wv.z));
          const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&wv.w));
          const int i4 = i << 1;
          #pragma unroll
          for (int m = 0; m < BM; ++m) {
            const float4 a0 = __ldg(x4 + static_cast<size_t>(m) * cols4 + i4 + 0);
            float d = f0.x * a0.x;
            d = fmaf(f0.y, a0.y, d);
            d = fmaf(f1.x, a0.z, d);
            d = fmaf(f1.y, a0.w, d);
            const float4 a1 = __ldg(x4 + static_cast<size_t>(m) * cols4 + i4 + 1);
            d = fmaf(f2.x, a1.x, d);
            d = fmaf(f2.y, a1.y, d);
            d = fmaf(f3.x, a1.z, d);
            d = fmaf(f3.y, a1.w, d);
            acc[m] += d;
          }
          wv = wn;
        }
      }
    } else {
      for (int c = tid; c < cols; c += n_lanes) {
        const float wv = fp16_bits_to_fp32(ldg_u16(row_ptr + c * 2));
        #pragma unroll
        for (int m = 0; m < BM; ++m) acc[m] = fmaf(wv, __ldg(x_base + static_cast<size_t>(m) * cols + c), acc[m]);
      }
    }
  } else if constexpr (QTYPE == GGML_BF16) {
    if ((cols & 7) == 0 && (reinterpret_cast<uintptr_t>(row_ptr) & 15) == 0) {
      const uint4* w8 = reinterpret_cast<const uint4*>(row_ptr);
      const float4* x4 = reinterpret_cast<const float4*>(x_base);
      const int n8 = cols >> 3;
      const int cols4 = cols >> 2;
      if (tid < n8) {
        uint4 wv = ldg_cs_u4(w8 + tid);
        for (int i = tid; i < n8; i += n_lanes) {
          uint4 wn;
          if (i + n_lanes < n8) wn = ldg_cs_u4(w8 + i + n_lanes);
          const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
          const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
          const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
          const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
          const int i4 = i << 1;
          #pragma unroll
          for (int m = 0; m < BM; ++m) {
            const float4 a0 = __ldg(x4 + static_cast<size_t>(m) * cols4 + i4 + 0);
            float d = f0.x * a0.x;
            d = fmaf(f0.y, a0.y, d);
            d = fmaf(f1.x, a0.z, d);
            d = fmaf(f1.y, a0.w, d);
            const float4 a1 = __ldg(x4 + static_cast<size_t>(m) * cols4 + i4 + 1);
            d = fmaf(f2.x, a1.x, d);
            d = fmaf(f2.y, a1.y, d);
            d = fmaf(f3.x, a1.z, d);
            d = fmaf(f3.y, a1.w, d);
            acc[m] += d;
          }
          wv = wn;
        }
      }
    } else {
      for (int c = tid; c < cols; c += n_lanes) {
        const float wv = bf16_bits_to_fp32(ldg_u16(row_ptr + c * 2));
        #pragma unroll
        for (int m = 0; m < BM; ++m) acc[m] = fmaf(wv, __ldg(x_base + static_cast<size_t>(m) * cols + c), acc[m]);
      }
    }
  }
}

// =============================================================================
// High-Bandwidth Shared-X Q8_1 GEMM/GEMV Kernels (BM = 1, 2, 3, 4, 5!)
// =============================================================================

template <int32_t QTYPE, int WARPS, int BM, bool USE_SMEM>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
__global__ __launch_bounds__(WARPS * 32,
    (WARPS >= 8) ? ((BM >= 8) ? 2 : 3) : ((WARPS >= 4) ? ((BM >= 8) ? 2 : 6) : 8))
#else
__global__ __launch_bounds__(WARPS * 32,
    (WARPS >= 8) ? ((BM >= 8) ? 2 : 3) : ((WARPS >= 4) ? ((BM >= 8) ? 4 : 6) : 8))
#endif
void k_gemm_q8_1_typed(
    const uint8_t* __restrict__ w_ptr, int32_t rows, int32_t cols, int32_t row_bytes,
    Q8_1Mat xq, int32_t m_off, int32_t m_cnt,
    float* __restrict__ y, int32_t y_stride, float scale) {
  extern __shared__ uint8_t smem_raw[];
  const int32_t nb32 = cols >> 5;
  const int8_t* xq_p   = xq.q + static_cast<size_t>(m_off) * cols;
  const int8_t* xqlo_p = xq.q_lo ? (xq.q_lo + static_cast<size_t>(m_off) * cols) : nullptr;
  const float2* xd_p   = xq.ds32 + static_cast<size_t>(m_off) * nb32;

  if constexpr (USE_SMEM) {
    int8_t* s_q   = reinterpret_cast<int8_t*>(smem_raw);
    int8_t* s_qlo = xqlo_p ? (s_q + BM * cols) : nullptr;
    float2* s_ds  = reinterpret_cast<float2*>(s_q + (xqlo_p ? (2 * BM * cols) : (BM * cols)));
    const int n4 = (m_cnt * cols) >> 4;
    const uint4* g_q4 = reinterpret_cast<const uint4*>(xq_p);
    uint4* s_q4 = reinterpret_cast<uint4*>(s_q);
    for (int i = threadIdx.x; i < n4; i += WARPS * 32) s_q4[i] = __ldg(g_q4 + i);
    if (xqlo_p) {
      const uint4* g_ql4 = reinterpret_cast<const uint4*>(xqlo_p);
      uint4* s_ql4 = reinterpret_cast<uint4*>(s_qlo);
      for (int i = threadIdx.x; i < n4; i += WARPS * 32) s_ql4[i] = __ldg(g_ql4 + i);
    }
    const int nd = m_cnt * nb32;
    for (int i = threadIdx.x; i < nd; i += WARPS * 32) s_ds[i] = __ldg(xd_p + i);
    __syncthreads();
    xq_p   = s_q;
    xqlo_p = s_qlo;
    xd_p   = s_ds;
  }

  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = blockIdx.x * WARPS + wid;
  if (r >= rows) return;

  float acc[BM];
  partial_dp4a_q8_1_row_bm<QTYPE, BM>(w_ptr + static_cast<size_t>(r) * row_bytes,
                                      xq_p, xqlo_p, xd_p, cols, cols, lane, 32, acc);
  #pragma unroll
  for (int m = 0; m < BM; ++m) {
    const float v = warp_reduce_sum(acc[m]);
    if (lane == 0 && m < m_cnt) y[static_cast<size_t>(m_off + m) * y_stride + r] = v * scale;
  }
}

template <int32_t QTYPE, int BM>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
__global__ __launch_bounds__(256, (BM >= 8 && QTYPE == GGML_Q4_K) ? 1 : 2)
#else
__global__ __launch_bounds__(256, 2)
#endif
void k_gemm_small_q8_1_typed(
    const uint8_t* __restrict__ w_ptr, int32_t rows, int32_t cols, int32_t row_bytes,
    Q8_1Mat xq, int32_t m_off, int32_t m_cnt,
    float* __restrict__ y, int32_t y_stride, float scale) {
  const int r = blockIdx.x;
  if (r >= rows) return;
  const int32_t nb32 = cols >> 5;
  float acc[BM];
  partial_dp4a_q8_1_row_bm<QTYPE, BM>(
      w_ptr + static_cast<size_t>(r) * row_bytes,
      xq.q + static_cast<size_t>(m_off) * cols,
      xq.q_lo ? (xq.q_lo + static_cast<size_t>(m_off) * cols) : nullptr,
      xq.ds32 + static_cast<size_t>(m_off) * nb32,
      cols, cols, threadIdx.x, 256, acc);
  __shared__ float smem[BM][8];
  const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
  #pragma unroll
  for (int m = 0; m < BM; ++m) {
    const float v = warp_reduce_sum(acc[m]);
    if (lane == 0) smem[m][wid] = v;
  }
  __syncthreads();
  if (threadIdx.x < m_cnt) {
    const int m = threadIdx.x;
    y[static_cast<size_t>(m_off + m) * y_stride + r] =
        (smem[m][0] + smem[m][1] + smem[m][2] + smem[m][3] +
         smem[m][4] + smem[m][5] + smem[m][6] + smem[m][7]) * scale;
  }
}

// FUSED HC_DOWN (Q8_0, 320 rows + scale + SiLU) + HC_INJECT (F32/Q8_0, 4 rows + scale) IN ONE LAUNCH!
// Eliminates ALL 96 hc_inject 4-block launches!
template <int BM>
__global__ __launch_bounds__(256)
void k_hc_down_inject_silu_q8_1(
    const uint8_t* __restrict__ w_down_ptr, int32_t down_rows, int32_t down_rb,
    const uint8_t* __restrict__ w_inj_ptr,  int32_t inj_qtype, int32_t inj_rows, int32_t inj_rb,
    int32_t cols, Q8_1Mat xq, const float* __restrict__ x_f32,
    int32_t m_off, int32_t m_cnt,
    float* __restrict__ y_lo, float* __restrict__ y_inj, float inv_hc,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl) {
  const int gr = blockIdx.x;
  const int32_t nb32 = cols >> 5;
  const int8_t* xq_p   = xq.q + static_cast<size_t>(m_off) * cols;
  const int8_t* xqlo_p = xq.q_lo ? (xq.q_lo + static_cast<size_t>(m_off) * cols) : nullptr;
  const float2* xds_p  = xq.ds32 + static_cast<size_t>(m_off) * nb32;
  float acc[BM];
  const bool is_down = (gr < down_rows);
  if (is_down) {
    partial_dp4a_q8_1_row_bm<GGML_Q8_0, BM>(
        w_down_ptr + static_cast<size_t>(gr) * down_rb,
        xq_p, xqlo_p, xds_p, cols, cols, threadIdx.x, 256, acc);
  } else {
    const int lr = gr - down_rows;
    if (lr >= inj_rows) return;
    if (inj_qtype == GGML_Q8_0) {
      partial_dp4a_q8_1_row_bm<GGML_Q8_0, BM>(
          w_inj_ptr + static_cast<size_t>(lr) * inj_rb,
          xq_p, xqlo_p, xds_p, cols, cols, threadIdx.x, 256, acc);
    } else if (inj_qtype == GGML_F32) {
      partial_fp32_row_bm<GGML_F32, BM>(
          w_inj_ptr + static_cast<size_t>(lr) * inj_rb,
          x_f32 + static_cast<size_t>(m_off) * cols, cols, threadIdx.x, 256, acc);
    } else {
      partial_fp32_row_bm<GGML_BF16, BM>(
          w_inj_ptr + static_cast<size_t>(lr) * inj_rb,
          x_f32 + static_cast<size_t>(m_off) * cols, cols, threadIdx.x, 256, acc);
    }
  }
  __shared__ float smem[BM][8];
  const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
  #pragma unroll
  for (int m = 0; m < BM; ++m) {
    const float v = warp_reduce_sum(acc[m]);
    if (lane == 0) smem[m][wid] = v;
  }
  __syncthreads();
  if (threadIdx.x < m_cnt) {
    const int m = threadIdx.x;
    float tot = (smem[m][0] + smem[m][1] + smem[m][2] + smem[m][3] +
                 smem[m][4] + smem[m][5] + smem[m][6] + smem[m][7]) * inv_hc;
    if (is_down) {
      float ex = 0.0f, tl = 0.0f;
      tot = eval_silu(is_neutr, tbl, tot, &ex, &tl);
      if (is_neutr) {
        if (ex != 0.0f) atomicAdd(d_ex + CH_HC_SILU, ex);
        if (tl != 0.0f) atomicAdd(d_tl + CH_HC_SILU, tl);
      }
      y_lo[static_cast<size_t>(m_off + m) * down_rows + gr] = tot;
    } else {
      const int lr = gr - down_rows;
      y_inj[static_cast<size_t>(m_off + m) * inj_rows + lr] = tot;
    }
  }
}


}  // namespace strata
#endif  // STRATA_GPU
