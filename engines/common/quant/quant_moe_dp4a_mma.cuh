// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/common/ggml_quant_kernels.cuh.
#pragma once

#ifdef STRATA_GPU
namespace strata {

// =============================================================================
// Wave-10 v6 Ultra-Fast Half-Warp (16-Lane) Zero-SMEM Register-LUT Sparse MoE
// - IQ4_XS / IQ4_NL: __shfl_sync register LUT (0 L1 TEX LUT loads!) + 8B uint2 loads
// - IQ3_XXS: 8 lanes/block (32 weights/lane, 4x fewer d/aux32/fmaf!) + 1 KB s_iq3[256]
// - IQ2_S:   8 lanes/block (32 weights/lane, 4x fewer d/qh/sc/fmaf!)
// - Parallel gate||up per warp (lanes 0..15 = gate, lanes 16..31 = up)
// - IDENTICAL 16-lane reduction across M=1 and M>=2 -> 100.000% bit-exact MTP verify!
// =============================================================================

__device__ __forceinline__ uint2 ldg_u64_8a(const uint8_t* p) {
  return __ldg(reinterpret_cast<const uint2*>(p));
}

__device__ __forceinline__ uint32_t unpack_iq4_lo4_shfl(uint32_t qs4, int lut) {
  const uint32_t v0 = static_cast<uint8_t>(__shfl_sync(0xFFFFFFFFu, lut, qs4 & 0xFu, 16));
  const uint32_t v1 = static_cast<uint8_t>(__shfl_sync(0xFFFFFFFFu, lut, (qs4 >> 8) & 0xFu, 16));
  const uint32_t v2 = static_cast<uint8_t>(__shfl_sync(0xFFFFFFFFu, lut, (qs4 >> 16) & 0xFu, 16));
  const uint32_t v3 = static_cast<uint8_t>(__shfl_sync(0xFFFFFFFFu, lut, (qs4 >> 24) & 0xFu, 16));
  return v0 | (v1 << 8) | (v2 << 16) | (v3 << 24);
}

__device__ __forceinline__ uint32_t unpack_iq4_hi4_shfl(uint32_t qs4, int lut) {
  const uint32_t v0 = static_cast<uint8_t>(__shfl_sync(0xFFFFFFFFu, lut, (qs4 >> 4) & 0xFu, 16));
  const uint32_t v1 = static_cast<uint8_t>(__shfl_sync(0xFFFFFFFFu, lut, (qs4 >> 12) & 0xFu, 16));
  const uint32_t v2 = static_cast<uint8_t>(__shfl_sync(0xFFFFFFFFu, lut, (qs4 >> 20) & 0xFu, 16));
  const uint32_t v3 = static_cast<uint8_t>(__shfl_sync(0xFFFFFFFFu, lut, (qs4 >> 28) & 0xFu, 16));
  return v0 | (v1 << 8) | (v2 << 16) | (v3 << 24);
}

__device__ __forceinline__ void decode_kquant_scale_pair(
    const uint8_t* __restrict__ sp, int pair,
    float& sc0, float& mn0, float& sc1, float& mn1) {
  const int p2 = (pair & 1) << 1;
  const uint32_t s_lo0 = static_cast<uint32_t>(__ldg(sp + p2));
  const uint32_t s_lo1 = static_cast<uint32_t>(__ldg(sp + p2 + 1));
  const uint32_t m_lo0 = static_cast<uint32_t>(__ldg(sp + p2 + 4));
  const uint32_t m_lo1 = static_cast<uint32_t>(__ldg(sp + p2 + 5));
  if (pair < 2) {
    sc0 = static_cast<float>(s_lo0 & 63u);
    mn0 = static_cast<float>(m_lo0 & 63u);
    sc1 = static_cast<float>(s_lo1 & 63u);
    mn1 = static_cast<float>(m_lo1 & 63u);
  } else {
    const uint32_t hi0 = static_cast<uint32_t>(__ldg(sp + p2 + 8));
    const uint32_t hi1 = static_cast<uint32_t>(__ldg(sp + p2 + 9));
    sc0 = static_cast<float>((hi0 & 15u) | ((s_lo0 >> 2) & 48u));
    mn0 = static_cast<float>((hi0 >> 4)  | ((m_lo0 >> 2) & 48u));
    sc1 = static_cast<float>((hi1 & 15u) | ((s_lo1 >> 2) & 48u));
    mn1 = static_cast<float>((hi1 >> 4)  | ((m_lo1 >> 2) & 48u));
  }
}

template <int32_t QTYPE, int BM>
__device__ __forceinline__ void partial_dp4a_fast_indexed(
    const uint8_t* __restrict__ row_ptr,
    const int8_t* __restrict__ x_q_base,
    const int8_t* __restrict__ x_qlo_base,
    const float2* __restrict__ x_ds_base,
    const int32_t* __restrict__ tok_m,
    int32_t cols, int tid, int n_lanes,
    int iq4_lut, const uint32_t* __restrict__ s_iq3,
    float acc[BM]) {
  const int32_t stride32 = cols >> 5;
  const int32_t stride16 = cols >> 4;
  const int32_t stride8  = cols >> 3;
  const uint4* xq16   = reinterpret_cast<const uint4*>(x_q_base);
  const uint2* xq8    = reinterpret_cast<const uint2*>(x_q_base);
  const uint4* xqlo16 = reinterpret_cast<const uint4*>(x_qlo_base);
  const uint2* xqlo8  = reinterpret_cast<const uint2*>(x_qlo_base);
  #pragma unroll
  for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

  if constexpr (QTYPE == GGML_IQ4_XS) {
    const int total = (cols >> 8) << 3;
    const int total_pad = (total + n_lanes - 1) & ~(n_lanes - 1);
    for (int s = tid; s < total_pad; s += n_lanes) {
      const bool valid = (s < total);
      const int su = valid ? s : 0;
      const int b = su >> 3;
      const int ib = su & 7;
      const uint8_t* bp = row_ptr + b * 136;
      const float d = fp16_bits_to_fp32(ldg_u16(bp));
      const uint16_t scales_h = ldg_u16(bp + 2);
      const uint8_t sl_b = __ldg(bp + 4 + (ib >> 1));
      const int ls = ((sl_b >> (4 * (ib & 1))) & 0x0Fu) | (((scales_h >> (2 * ib)) & 3u) << 4);
      const float dl = d * static_cast<float>(ls - 32);
      const uint8_t* qsp = bp + 8 + (ib << 4);
      const uint2 q01 = ldg_u64_8a(qsp);
      const uint32_t wl0 = unpack_iq4_lo4_shfl(q01.x, iq4_lut);
      const uint32_t wl1 = unpack_iq4_lo4_shfl(q01.y, iq4_lut);
      const uint32_t wh0 = unpack_iq4_hi4_shfl(q01.x, iq4_lut);
      const uint32_t wh1 = unpack_iq4_hi4_shfl(q01.y, iq4_lut);
      const uint2 q23 = ldg_u64_8a(qsp + 8);
      const uint32_t wl2 = unpack_iq4_lo4_shfl(q23.x, iq4_lut);
      const uint32_t wl3 = unpack_iq4_lo4_shfl(q23.y, iq4_lut);
      const uint32_t wh2 = unpack_iq4_hi4_shfl(q23.x, iq4_lut);
      const uint32_t wh3 = unpack_iq4_hi4_shfl(q23.y, iq4_lut);
      const int blk32 = (b << 3) + ib;
      const int blk16 = blk32 << 1;
      if (valid) {
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          const size_t tm = static_cast<size_t>(tok_m[m]);
          const size_t b16 = tm * stride16 + blk16;
          const uint4 xlo = __ldg(xq16 + b16);
          int si = dp4a_s8(wl0, xlo.x, dp4a_s8(wl1, xlo.y, dp4a_s8(wl2, xlo.z, dp4a_s8(wl3, xlo.w, 0))));
          const uint4 xhi = __ldg(xq16 + b16 + 1);
          si = dp4a_s8(wh0, xhi.x, dp4a_s8(wh1, xhi.y, dp4a_s8(wh2, xhi.z, dp4a_s8(wh3, xhi.w, si))));
          const float xd  = __ldg(x_ds_base + tm * stride32 + blk32).x;
          float sf = static_cast<float>(si);
          if (x_qlo_base) {
            const uint4 llo = __ldg(xqlo16 + b16);
            int sil = dp4a_s8(wl0, llo.x, dp4a_s8(wl1, llo.y, dp4a_s8(wl2, llo.z, dp4a_s8(wl3, llo.w, 0))));
            const uint4 lhi = __ldg(xqlo16 + b16 + 1);
            sil = dp4a_s8(wh0, lhi.x, dp4a_s8(wh1, lhi.y, dp4a_s8(wh2, lhi.z, dp4a_s8(wh3, lhi.w, sil))));
            sf = combine_q8x2_i32(si, sil);
          }
          acc[m] = fmaf(sf, dl * xd, acc[m]);
        }
      }
    }
  } else if constexpr (QTYPE == GGML_IQ3_XXS) {
    const int total = (cols >> 8) << 3;
    #pragma unroll 1
    for (int s = tid; s < total; s += n_lanes) {
      const int b = s >> 3;
      const int ib = s & 7;
      const uint8_t* bp = row_ptr + b * 98;
      const float d = fp16_bits_to_fp32(ldg_u16(bp));
      const uint8_t* qsp = bp + 2 + (ib << 3);
      const int blk32 = (b << 3) + ib;
      const int blk16 = blk32 << 1;
      // Split lo-16 and hi-16 + reload aux32 from L1 -> halves live weight/metadata regs -> ZERO spills!
      {
        const uint32_t aux32 = ldg_u32(bp + 66 + (ib << 2));
        const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
        const uint32_t q03 = ldg_u32(qsp + 0);
        const uint32_t s7_0 = aux32 & 127u;
        const uint32_t sg0 = s7_0 | ((static_cast<uint32_t>(__popc(s7_0)) & 1u) << 7);
        const uint32_t w0 = apply_sign4_u8x4(__ldg(d_iq3xxs_grid + (q03 & 0xFFu)), sg0 & 0xFu);
        const uint32_t w1 = apply_sign4_u8x4(__ldg(d_iq3xxs_grid + ((q03 >> 8) & 0xFFu)), sg0 >> 4);
        const uint32_t s7_1 = (aux32 >> 7) & 127u;
        const uint32_t sg1 = s7_1 | ((static_cast<uint32_t>(__popc(s7_1)) & 1u) << 7);
        const uint32_t w2 = apply_sign4_u8x4(__ldg(d_iq3xxs_grid + ((q03 >> 16) & 0xFFu)), sg1 & 0xFu);
        const uint32_t w3 = apply_sign4_u8x4(__ldg(d_iq3xxs_grid + ((q03 >> 24) & 0xFFu)), sg1 >> 4);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          const size_t tm = static_cast<size_t>(tok_m[m]);
          const uint4 xlo = __ldg(xq16 + tm * stride16 + blk16);
          const float xd  = __ldg(x_ds_base + tm * stride32 + blk32).x;
          const int si0 = dp4a_s8(w0, xlo.x, dp4a_s8(w1, xlo.y, dp4a_s8(w2, xlo.z, dp4a_s8(w3, xlo.w, 0))));
          float sf = static_cast<float>(si0);
          if (x_qlo_base) {
            const uint4 llo = __ldg(xqlo16 + tm * stride16 + blk16);
            const int sil0 = dp4a_s8(w0, llo.x, dp4a_s8(w1, llo.y, dp4a_s8(w2, llo.z, dp4a_s8(w3, llo.w, 0))));
            sf = combine_q8x2_i32(si0, sil0);
          }
          acc[m] = fmaf(sf, db * xd, acc[m]);
        }
      }
      {
        const uint32_t aux32 = ldg_u32(bp + 66 + (ib << 2));
        const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
        const uint32_t q47 = ldg_u32(qsp + 4);
        const uint32_t s7_2 = (aux32 >> 14) & 127u;
        const uint32_t sg2 = s7_2 | ((static_cast<uint32_t>(__popc(s7_2)) & 1u) << 7);
        const uint32_t w0 = apply_sign4_u8x4(__ldg(d_iq3xxs_grid + (q47 & 0xFFu)), sg2 & 0xFu);
        const uint32_t w1 = apply_sign4_u8x4(__ldg(d_iq3xxs_grid + ((q47 >> 8) & 0xFFu)), sg2 >> 4);
        const uint32_t s7_3 = (aux32 >> 21) & 127u;
        const uint32_t sg3 = s7_3 | ((static_cast<uint32_t>(__popc(s7_3)) & 1u) << 7);
        const uint32_t w2 = apply_sign4_u8x4(__ldg(d_iq3xxs_grid + ((q47 >> 16) & 0xFFu)), sg3 & 0xFu);
        const uint32_t w3 = apply_sign4_u8x4(__ldg(d_iq3xxs_grid + ((q47 >> 24) & 0xFFu)), sg3 >> 4);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          const size_t tm = static_cast<size_t>(tok_m[m]);
          const uint4 xhi = __ldg(xq16 + tm * stride16 + blk16 + 1);
          const float xd  = __ldg(x_ds_base + tm * stride32 + blk32).x;
          const int si1 = dp4a_s8(w0, xhi.x, dp4a_s8(w1, xhi.y, dp4a_s8(w2, xhi.z, dp4a_s8(w3, xhi.w, 0))));
          float sf = static_cast<float>(si1);
          if (x_qlo_base) {
            const uint4 lhi = __ldg(xqlo16 + tm * stride16 + blk16 + 1);
            const int sil1 = dp4a_s8(w0, lhi.x, dp4a_s8(w1, lhi.y, dp4a_s8(w2, lhi.z, dp4a_s8(w3, lhi.w, 0))));
            sf = combine_q8x2_i32(si1, sil1);
          }
          acc[m] = fmaf(sf, db * xd, acc[m]);
        }
      }
    }
  } else if constexpr (QTYPE == GGML_IQ3_S) {
    const int total = (cols >> 8) << 3;
    #pragma unroll 1
    for (int s = tid; s < total; s += n_lanes) {
      const int b = s >> 3;
      const int ib = s & 7;
      const uint8_t* bp = row_ptr + b * 110;
      const float d = fp16_bits_to_fp32(ldg_u16(bp));
      const uint8_t sc_b = __ldg(bp + 106 + (ib >> 1));
      const int sc = (ib & 1) ? (sc_b >> 4) : (sc_b & 0x0Fu);
      const float db = d * static_cast<float>(1 + 2 * sc);
      const uint8_t* qsp = bp + 2 + (ib << 3);
      const int blk32 = (b << 3) + ib;
      const int blk16 = blk32 << 1;
      {
        const uint32_t qh_b = __ldg(bp + 66 + ib);
        const uint32_t sg01 = static_cast<uint32_t>(ldg_u16(bp + 74 + (ib << 2)));
        const uint32_t q03 = ldg_u32(qsp + 0);
        const uint32_t sg0 = sg01 & 0xFFu;
        const uint32_t w0 = apply_sign4_u8x4(__ldg(d_iq3s_grid + ((q03 & 0xFFu)         | ((qh_b << 8) & 0x100u))), sg0 & 0xFu);
        const uint32_t w1 = apply_sign4_u8x4(__ldg(d_iq3s_grid + (((q03 >> 8) & 0xFFu)  | ((qh_b << 7) & 0x100u))), sg0 >> 4);
        const uint32_t sg1 = (sg01 >> 8) & 0xFFu;
        const uint32_t w2 = apply_sign4_u8x4(__ldg(d_iq3s_grid + (((q03 >> 16) & 0xFFu) | ((qh_b << 6) & 0x100u))), sg1 & 0xFu);
        const uint32_t w3 = apply_sign4_u8x4(__ldg(d_iq3s_grid + (((q03 >> 24) & 0xFFu) | ((qh_b << 5) & 0x100u))), sg1 >> 4);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          const size_t tm = static_cast<size_t>(tok_m[m]);
          const uint4 xlo = __ldg(xq16 + tm * stride16 + blk16);
          const float xd  = __ldg(x_ds_base + tm * stride32 + blk32).x;
          const int si0 = dp4a_s8(w0, xlo.x, dp4a_s8(w1, xlo.y, dp4a_s8(w2, xlo.z, dp4a_s8(w3, xlo.w, 0))));
          float sf = static_cast<float>(si0);
          if (x_qlo_base) {
            const uint4 llo = __ldg(xqlo16 + tm * stride16 + blk16);
            const int sil0 = dp4a_s8(w0, llo.x, dp4a_s8(w1, llo.y, dp4a_s8(w2, llo.z, dp4a_s8(w3, llo.w, 0))));
            sf = combine_q8x2_i32(si0, sil0);
          }
          acc[m] = fmaf(sf, db * xd, acc[m]);
        }
      }
      {
        const uint32_t qh_b = __ldg(bp + 66 + ib);
        const uint32_t sg23 = static_cast<uint32_t>(ldg_u16(bp + 76 + (ib << 2)));
        const uint32_t q47 = ldg_u32(qsp + 4);
        const uint32_t sg2 = sg23 & 0xFFu;
        const uint32_t w0 = apply_sign4_u8x4(__ldg(d_iq3s_grid + ((q47 & 0xFFu)         | ((qh_b << 4) & 0x100u))), sg2 & 0xFu);
        const uint32_t w1 = apply_sign4_u8x4(__ldg(d_iq3s_grid + (((q47 >> 8) & 0xFFu)  | ((qh_b << 3) & 0x100u))), sg2 >> 4);
        const uint32_t sg3 = (sg23 >> 8) & 0xFFu;
        const uint32_t w2 = apply_sign4_u8x4(__ldg(d_iq3s_grid + (((q47 >> 16) & 0xFFu) | ((qh_b << 2) & 0x100u))), sg3 & 0xFu);
        const uint32_t w3 = apply_sign4_u8x4(__ldg(d_iq3s_grid + (((q47 >> 24) & 0xFFu) | ((qh_b << 1) & 0x100u))), sg3 >> 4);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          const size_t tm = static_cast<size_t>(tok_m[m]);
          const uint4 xhi = __ldg(xq16 + tm * stride16 + blk16 + 1);
          const float xd  = __ldg(x_ds_base + tm * stride32 + blk32).x;
          const int si1 = dp4a_s8(w0, xhi.x, dp4a_s8(w1, xhi.y, dp4a_s8(w2, xhi.z, dp4a_s8(w3, xhi.w, 0))));
          float sf = static_cast<float>(si1);
          if (x_qlo_base) {
            const uint4 lhi = __ldg(xqlo16 + tm * stride16 + blk16 + 1);
            const int sil1 = dp4a_s8(w0, lhi.x, dp4a_s8(w1, lhi.y, dp4a_s8(w2, lhi.z, dp4a_s8(w3, lhi.w, 0))));
            sf = combine_q8x2_i32(si1, sil1);
          }
          acc[m] = fmaf(sf, db * xd, acc[m]);
        }
      }
    }
  } else if constexpr (QTYPE == GGML_IQ2_S) {
    const int total = (cols >> 8) << 3;
    #pragma unroll 1
    for (int s = tid; s < total; s += n_lanes) {
      const int b = s >> 3;
      const int ib = s & 7;
      const uint8_t* bp = row_ptr + b * 82;
      const float d = fp16_bits_to_fp32(ldg_u16(bp));
      const int blk32 = (b << 3) + ib;
      const int blk16 = blk32 << 1;
      // Split lo-16 and hi-16 + per-half L1 metadata loads -> cuts 8 live regs -> ZERO spills!
      {
        const uint32_t q01 = static_cast<uint32_t>(ldg_u16(bp + 2 + (ib << 2)));
        const uint32_t sg01 = static_cast<uint32_t>(ldg_u16(bp + 34 + (ib << 2)));
        const uint32_t qh_b = __ldg(bp + 66 + ib);
        const uint8_t sc_b = __ldg(bp + 74 + ib);
        const float dl0 = d * (0.5f + static_cast<float>(sc_b & 0x0Fu)) * 0.25f;
        const uint64_t g0 = __ldg(d_iq2s_grid + ((q01 & 0xFFu) | ((qh_b << 8) & 0x300u)));
        const uint32_t s0 = sg01 & 0xFFu;
        const uint32_t w0 = apply_sign4_u8x4(static_cast<uint32_t>(g0), s0 & 0xFu);
        const uint32_t w1 = apply_sign4_u8x4(static_cast<uint32_t>(g0 >> 32), s0 >> 4);
        const uint64_t g1 = __ldg(d_iq2s_grid + (((q01 >> 8) & 0xFFu) | ((qh_b << 6) & 0x300u)));
        const uint32_t s1 = (sg01 >> 8) & 0xFFu;
        const uint32_t w2 = apply_sign4_u8x4(static_cast<uint32_t>(g1), s1 & 0xFu);
        const uint32_t w3 = apply_sign4_u8x4(static_cast<uint32_t>(g1 >> 32), s1 >> 4);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          const size_t tm = static_cast<size_t>(tok_m[m]);
          const uint4 xlo = __ldg(xq16 + tm * stride16 + blk16);
          const float xd  = __ldg(x_ds_base + tm * stride32 + blk32).x;
          const int si0 = dp4a_s8(w0, xlo.x, dp4a_s8(w1, xlo.y, dp4a_s8(w2, xlo.z, dp4a_s8(w3, xlo.w, 0))));
          float sf = static_cast<float>(si0);
          if (x_qlo_base) {
            const uint4 llo = __ldg(xqlo16 + tm * stride16 + blk16);
            const int sil0 = dp4a_s8(w0, llo.x, dp4a_s8(w1, llo.y, dp4a_s8(w2, llo.z, dp4a_s8(w3, llo.w, 0))));
            sf = combine_q8x2_i32(si0, sil0);
          }
          acc[m] = fmaf(sf, dl0 * xd, acc[m]);
        }
      }
      {
        const uint32_t q23 = static_cast<uint32_t>(ldg_u16(bp + 4 + (ib << 2)));
        const uint32_t sg23 = static_cast<uint32_t>(ldg_u16(bp + 36 + (ib << 2)));
        const uint32_t qh_b = __ldg(bp + 66 + ib);
        const uint8_t sc_b = __ldg(bp + 74 + ib);
        const float dl1 = d * (0.5f + static_cast<float>(sc_b >> 4)) * 0.25f;
        const uint64_t g2 = __ldg(d_iq2s_grid + ((q23 & 0xFFu) | ((qh_b << 4) & 0x300u)));
        const uint32_t s2 = sg23 & 0xFFu;
        const uint32_t w0 = apply_sign4_u8x4(static_cast<uint32_t>(g2), s2 & 0xFu);
        const uint32_t w1 = apply_sign4_u8x4(static_cast<uint32_t>(g2 >> 32), s2 >> 4);
        const uint64_t g3 = __ldg(d_iq2s_grid + (((q23 >> 8) & 0xFFu) | ((qh_b << 2) & 0x300u)));
        const uint32_t s3 = (sg23 >> 8) & 0xFFu;
        const uint32_t w2 = apply_sign4_u8x4(static_cast<uint32_t>(g3), s3 & 0xFu);
        const uint32_t w3 = apply_sign4_u8x4(static_cast<uint32_t>(g3 >> 32), s3 >> 4);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          const size_t tm = static_cast<size_t>(tok_m[m]);
          const uint4 xhi = __ldg(xq16 + tm * stride16 + blk16 + 1);
          const float xd  = __ldg(x_ds_base + tm * stride32 + blk32).x;
          const int si1 = dp4a_s8(w0, xhi.x, dp4a_s8(w1, xhi.y, dp4a_s8(w2, xhi.z, dp4a_s8(w3, xhi.w, 0))));
          float sf = static_cast<float>(si1);
          if (x_qlo_base) {
            const uint4 lhi = __ldg(xqlo16 + tm * stride16 + blk16 + 1);
            const int sil1 = dp4a_s8(w0, lhi.x, dp4a_s8(w1, lhi.y, dp4a_s8(w2, lhi.z, dp4a_s8(w3, lhi.w, 0))));
            sf = combine_q8x2_i32(si1, sil1);
          }
          acc[m] = fmaf(sf, dl1 * xd, acc[m]);
        }
      }
    }
  } else if constexpr (QTYPE == GGML_IQ4_NL) {
    const int total = (cols >> 5) << 1;
    const int total_pad = (total + n_lanes - 1) & ~(n_lanes - 1);
    for (int s = tid; s < total_pad; s += n_lanes) {
      const bool valid = (s < total);
      const int su = valid ? s : 0;
      const int b = su >> 1;
      const int part = su & 1;
      const uint8_t* bp = row_ptr + b * 18;
      const float d = fp16_bits_to_fp32(ldg_u16(bp));
      const uint8_t* qsp = bp + 2 + (part << 3);
      const uint32_t qs0 = ldg_u32(qsp + 0), qs1 = ldg_u32(qsp + 4);
      const uint32_t wl0 = unpack_iq4_lo4_shfl(qs0, iq4_lut);
      const uint32_t wl1 = unpack_iq4_lo4_shfl(qs1, iq4_lut);
      const uint32_t wh0 = unpack_iq4_hi4_shfl(qs0, iq4_lut);
      const uint32_t wh1 = unpack_iq4_hi4_shfl(qs1, iq4_lut);
      const int off8_lo = (b << 2) + part;
      const int off8_hi = off8_lo + 2;
      if (valid) {
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          const size_t tm = static_cast<size_t>(tok_m[m]);
          const uint2 xlo = __ldg(xq8 + tm * stride8 + off8_lo);
          const uint2 xhi = __ldg(xq8 + tm * stride8 + off8_hi);
          const float xd  = __ldg(x_ds_base + tm * stride32 + b).x;
          int si = dp4a_s8(wl0, xlo.x, dp4a_s8(wl1, xlo.y, dp4a_s8(wh0, xhi.x, dp4a_s8(wh1, xhi.y, 0))));
          float sf = static_cast<float>(si);
          if (x_qlo_base) {
            const uint2 llo = __ldg(xqlo8 + tm * stride8 + off8_lo);
            const uint2 lhi = __ldg(xqlo8 + tm * stride8 + off8_hi);
            int sil = dp4a_s8(wl0, llo.x, dp4a_s8(wl1, llo.y, dp4a_s8(wh0, lhi.x, dp4a_s8(wh1, lhi.y, 0))));
            sf = combine_q8x2_i32(si, sil);
          }
          acc[m] = fmaf(sf, d * xd, acc[m]);
        }
      }
    }
  } else if constexpr (QTYPE == GGML_Q5_0) {
    const int total = (cols >> 5) << 1;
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
        const size_t tm = static_cast<size_t>(tok_m[m]);
        const uint2 xlo = __ldg(xq8 + tm * stride8 + off8_lo);
        const uint2 xhi = __ldg(xq8 + tm * stride8 + off8_hi);
        const float xd  = __ldg(x_ds_base + tm * stride32 + b).x;
        int si = dp4a_s8(wl0, xlo.x, dp4a_s8(wl1, xlo.y, dp4a_s8(wh0, xhi.x, dp4a_s8(wh1, xhi.y, 0))));
        float sf = static_cast<float>(si);
        if (x_qlo_base) {
          const uint2 llo = __ldg(xqlo8 + tm * stride8 + off8_lo);
          const uint2 lhi = __ldg(xqlo8 + tm * stride8 + off8_hi);
          int sil = dp4a_s8(wl0, llo.x, dp4a_s8(wl1, llo.y, dp4a_s8(wh0, lhi.x, dp4a_s8(wh1, lhi.y, 0))));
          sf = combine_q8x2_i32(si, sil);
        }
        acc[m] = fmaf(sf, d * xd, acc[m]);
      }
    }
  } else if constexpr (QTYPE == GGML_Q4_0) {
    const int total = (cols >> 5) << 1;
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
        const size_t tm = static_cast<size_t>(tok_m[m]);
        const uint2 xlo = __ldg(xq8 + tm * stride8 + off8_lo);
        const uint2 xhi = __ldg(xq8 + tm * stride8 + off8_hi);
        const float xd  = __ldg(x_ds_base + tm * stride32 + b).x;
        int si = dp4a_s8(wl0, xlo.x, dp4a_s8(wl1, xlo.y, dp4a_s8(wh0, xhi.x, dp4a_s8(wh1, xhi.y, 0))));
        float sf = static_cast<float>(si);
        if (x_qlo_base) {
          const uint2 llo = __ldg(xqlo8 + tm * stride8 + off8_lo);
          const uint2 lhi = __ldg(xqlo8 + tm * stride8 + off8_hi);
          int sil = dp4a_s8(wl0, llo.x, dp4a_s8(wl1, llo.y, dp4a_s8(wh0, lhi.x, dp4a_s8(wh1, lhi.y, 0))));
          sf = combine_q8x2_i32(si, sil);
        }
        acc[m] = fmaf(sf, d * xd, acc[m]);
      }
    }
  } else if constexpr (QTYPE == GGML_Q2_0) {
    const int total = (cols >> 6) << 2;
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
        const size_t tm = static_cast<size_t>(tok_m[m]);
        const uint4 xv = __ldg(xq16 + tm * stride16 + s);
        const float xd = __ldg(x_ds_base + tm * stride32 + blk32).x;
        int si = dp4a_s8(w0, xv.x, dp4a_s8(w1, xv.y, dp4a_s8(w2, xv.z, dp4a_s8(w3, xv.w, 0))));
        float sf = static_cast<float>(si);
        if (x_qlo_base) {
          const uint4 xl = __ldg(xqlo16 + tm * stride16 + s);
          int sil = dp4a_s8(w0, xl.x, dp4a_s8(w1, xl.y, dp4a_s8(w2, xl.z, dp4a_s8(w3, xl.w, 0))));
          sf = combine_q8x2_i32(si, sil);
        }
        acc[m] = fmaf(sf, d * xd, acc[m]);
      }
    }
  } else if constexpr (QTYPE == GGML_Q8_0) {
    const int total = (cols >> 5) << 1;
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
        const size_t tm = static_cast<size_t>(tok_m[m]);
        const uint4 xv = __ldg(xq16 + tm * stride16 + s);
        const float xd = __ldg(x_ds_base + tm * stride32 + b).x;
        int si = dp4a_s8(w0, xv.x, dp4a_s8(w1, xv.y, dp4a_s8(w2, xv.z, dp4a_s8(w3, xv.w, 0))));
        float sf = static_cast<float>(si);
        if (x_qlo_base) {
          const uint4 xl = __ldg(xqlo16 + tm * stride16 + s);
          int sil = dp4a_s8(w0, xl.x, dp4a_s8(w1, xl.y, dp4a_s8(w2, xl.z, dp4a_s8(w3, xl.w, 0))));
          sf = combine_q8x2_i32(si, sil);
        }
        acc[m] = fmaf(sf, d * xd, acc[m]);
      }
    }
  } else if constexpr (QTYPE == GGML_Q6_K) {
    const int total = (cols >> 8) << 3;
    for (int s = tid; s < total; s += n_lanes) {
      const int b = s >> 3;
      const int u8 = s & 7;
      const int h = u8 >> 2, pair = (u8 >> 1) & 1, is_hi = u8 & 1, l0 = is_hi << 4;
      const int sub0 = (h << 3) + (pair << 1) + is_hi, sub2 = sub0 + 4;
      const uint8_t* bp = row_ptr + b * 210;
      const float d = fp16_bits_to_fp32(ldg_u16(bp + 208));
      const int sc0 = static_cast<int>(__ldg(reinterpret_cast<const int8_t*>(bp + 192 + sub0)));
      const int sc2 = static_cast<int>(__ldg(reinterpret_cast<const int8_t*>(bp + 192 + sub2)));
      const uint8_t* qlp = bp + (h << 6) + (pair << 5) + l0;
      const uint8_t* qhp = bp + 128 + (h << 5) + l0;
      const int hsh0 = pair << 1, hsh2 = (pair + 2) << 1;
      const uint32_t ql0 = ldg_u32(qlp + 0), qh0 = ldg_u32(qhp + 0);
      const uint32_t a0 = __vsub4((ql0 & 0x0F0F0F0Fu) | (((qh0 >> hsh0) & 0x03030303u) << 4), 0x20202020u);
      const uint32_t b0 = __vsub4(((ql0 >> 4) & 0x0F0F0F0Fu) | (((qh0 >> hsh2) & 0x03030303u) << 4), 0x20202020u);
      const uint32_t ql1 = ldg_u32(qlp + 4), qh1 = ldg_u32(qhp + 4);
      const uint32_t a1 = __vsub4((ql1 & 0x0F0F0F0Fu) | (((qh1 >> hsh0) & 0x03030303u) << 4), 0x20202020u);
      const uint32_t b1 = __vsub4(((ql1 >> 4) & 0x0F0F0F0Fu) | (((qh1 >> hsh2) & 0x03030303u) << 4), 0x20202020u);
      const uint32_t ql2 = ldg_u32(qlp + 8), qh2 = ldg_u32(qhp + 8);
      const uint32_t a2 = __vsub4((ql2 & 0x0F0F0F0Fu) | (((qh2 >> hsh0) & 0x03030303u) << 4), 0x20202020u);
      const uint32_t b2 = __vsub4(((ql2 >> 4) & 0x0F0F0F0Fu) | (((qh2 >> hsh2) & 0x03030303u) << 4), 0x20202020u);
      const uint32_t ql3 = ldg_u32(qlp + 12), qh3 = ldg_u32(qhp + 12);
      const uint32_t a3 = __vsub4((ql3 & 0x0F0F0F0Fu) | (((qh3 >> hsh0) & 0x03030303u) << 4), 0x20202020u);
      const uint32_t b3 = __vsub4(((ql3 >> 4) & 0x0F0F0F0Fu) | (((qh3 >> hsh2) & 0x03030303u) << 4), 0x20202020u);
      const int blk16_0 = (b << 4) + sub0, blk16_2 = blk16_0 + 4;
      const int blk32_0 = blk16_0 >> 1, blk32_2 = blk16_2 >> 1;
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        const size_t tm = static_cast<size_t>(tok_m[m]);
        float f0;
        {
          const uint4 xv0 = __ldg(xq16 + tm * stride16 + blk16_0);
          const int si0 = dp4a_s8(a0, xv0.x, dp4a_s8(a1, xv0.y, dp4a_s8(a2, xv0.z, dp4a_s8(a3, xv0.w, 0))));
          f0 = static_cast<float>(si0 * sc0);
          if (x_qlo_base) {
            const uint4 xl0 = __ldg(xqlo16 + tm * stride16 + blk16_0);
            const int si0_lo = dp4a_s8(a0, xl0.x, dp4a_s8(a1, xl0.y, dp4a_s8(a2, xl0.z, dp4a_s8(a3, xl0.w, 0))));
            f0 = combine_q8x2_i32(si0 * sc0, si0_lo * sc0);
          }
        }
        float f2;
        {
          const uint4 xv2 = __ldg(xq16 + tm * stride16 + blk16_2);
          const int si2 = dp4a_s8(b0, xv2.x, dp4a_s8(b1, xv2.y, dp4a_s8(b2, xv2.z, dp4a_s8(b3, xv2.w, 0))));
          f2 = static_cast<float>(si2 * sc2);
          if (x_qlo_base) {
            const uint4 xl2 = __ldg(xqlo16 + tm * stride16 + blk16_2);
            const int si2_lo = dp4a_s8(b0, xl2.x, dp4a_s8(b1, xl2.y, dp4a_s8(b2, xl2.z, dp4a_s8(b3, xl2.w, 0))));
            f2 = combine_q8x2_i32(si2 * sc2, si2_lo * sc2);
          }
        }
        const float xd0 = __ldg(x_ds_base + tm * stride32 + blk32_0).x;
        const float xd2 = __ldg(x_ds_base + tm * stride32 + blk32_2).x;
        acc[m] = fmaf(d, fmaf(f0, xd0, f2 * xd2), acc[m]);
      }
    }
  } else if constexpr (QTYPE == GGML_Q4_K) {
    const int total = (cols >> 8) << 3;
    #pragma unroll 1
    for (int s = tid; s < total; s += n_lanes) {
      const int b = s >> 3, pair = (s >> 1) & 3, half = s & 1;
      const uint8_t* bp = row_ptr + b * 144;
      const float d = fp16_bits_to_fp32(ldg_u16(bp));
      const float dmin = fp16_bits_to_fp32(ldg_u16(bp + 2));
      float sc0, mn0, sc1, mn1;
      decode_kquant_scale_pair(bp + 4, pair, sc0, mn0, sc1, mn1);
      const uint8_t* qp = bp + 16 + pair * 32 + (half << 4);
      const int blk32_lo = (b << 3) + (pair << 1);
      const int blk16_lo = (blk32_lo << 1) + half;
      // Split lo-nibble and hi-nibble passes (exact same per-m FMA order, 0B local array, -10 regs!)
      {
        const float dl0 = d * sc0, ml0 = dmin * mn0;
        const uint32_t wl0 = ldg_u32_4a(qp + 0) & 0x0F0F0F0Fu;
        const uint32_t wl1 = ldg_u32_4a(qp + 4) & 0x0F0F0F0Fu;
        const uint32_t wl2 = ldg_u32_4a(qp + 8) & 0x0F0F0F0Fu;
        const uint32_t wl3 = ldg_u32_4a(qp + 12) & 0x0F0F0F0Fu;
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          const size_t tm = static_cast<size_t>(tok_m[m]);
          const uint4 xlo = __ldg(xq16 + tm * stride16 + blk16_lo);
          const float2 ds_l = __ldg(x_ds_base + tm * stride32 + blk32_lo);
          int il = dp4a_s8(wl0, xlo.x, dp4a_s8(wl1, xlo.y, dp4a_s8(wl2, xlo.z, dp4a_s8(wl3, xlo.w, 0))));
          float fl = static_cast<float>(il);
          if (x_qlo_base) {
            const uint4 llo = __ldg(xqlo16 + tm * stride16 + blk16_lo);
            int ill = dp4a_s8(wl0, llo.x, dp4a_s8(wl1, llo.y, dp4a_s8(wl2, llo.z, dp4a_s8(wl3, llo.w, 0))));
            fl = combine_q8x2_i32(il, ill);
          }
          acc[m] = fmaf(dl0 * ds_l.x, fl, acc[m]);
          if (half == 0) acc[m] = fmaf(-ml0, ds_l.y, acc[m]);
        }
      }
      {
        const float dl1 = d * sc1, ml1 = dmin * mn1;
        const uint32_t wh0 = (ldg_u32_4a(qp + 0) >> 4) & 0x0F0F0F0Fu;
        const uint32_t wh1 = (ldg_u32_4a(qp + 4) >> 4) & 0x0F0F0F0Fu;
        const uint32_t wh2 = (ldg_u32_4a(qp + 8) >> 4) & 0x0F0F0F0Fu;
        const uint32_t wh3 = (ldg_u32_4a(qp + 12) >> 4) & 0x0F0F0F0Fu;
        const int blk32_hi = blk32_lo + 1;
        const int blk16_hi = blk16_lo + 2;
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          const size_t tm = static_cast<size_t>(tok_m[m]);
          const uint4 xhi = __ldg(xq16 + tm * stride16 + blk16_hi);
          const float2 ds_h = __ldg(x_ds_base + tm * stride32 + blk32_hi);
          int ih = dp4a_s8(wh0, xhi.x, dp4a_s8(wh1, xhi.y, dp4a_s8(wh2, xhi.z, dp4a_s8(wh3, xhi.w, 0))));
          float fh = static_cast<float>(ih);
          if (x_qlo_base) {
            const uint4 lhi = __ldg(xqlo16 + tm * stride16 + blk16_hi);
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

// Wave-10 v10 COALESCED 8-Lane-Per-Row (ib = lane8 = 0..7, 1 full 256-elem superblock per 8 lanes!)
// For IQ3_XXS / IQ4_XS / IQ2_S: 8 rows/block (2x fewer blocks), 128B exact L1/L2 cache-line loads,
// 8x fewer header d/sh loads via warp broadcast, BM=1/4 -> ZERO spills, 100% bit-exact M=1 == M>=2!
template <int32_t QTYPE, int BM, bool USE_Q8X2>
__device__ __forceinline__ void partial_dp4a_gu_w8_indexed(
    const uint8_t* __restrict__ row_ptr,
    const int8_t* __restrict__ x_q_base,
    const int8_t* __restrict__ x_qlo_base,
    const float2* __restrict__ x_ds_base,
    const int32_t* __restrict__ tok_m,
    int32_t cols, int lane32, int iq4_lut, const uint32_t* __restrict__ s_iq3,
    float acc[BM]) {
  const int32_t nb256 = cols >> 8;
  const int32_t stride32 = cols >> 5;
  const int32_t stride16 = cols >> 4;
  const uint4* xq16   = reinterpret_cast<const uint4*>(x_q_base);
  const uint4* xqlo16 = reinterpret_cast<const uint4*>(x_qlo_base);
  const int ib = lane32 & 7;
  const int src0 = lane32 & ~7;
  #pragma unroll
  for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

  if constexpr (QTYPE == GGML_IQ4_XS) {
    auto step_iq4xs = [&](int b) {
      const uint8_t* bp = row_ptr + b * 136;
      float d = (ib == 0) ? fp16_bits_to_fp32(ldg_u16(bp)) : 0.0f;
      uint32_t scales_h = (ib == 0) ? static_cast<uint32_t>(ldg_u16(bp + 2)) : 0u;
      d = __shfl_sync(0xFFFFFFFFu, d, src0);
      scales_h = __shfl_sync(0xFFFFFFFFu, scales_h, src0);
      const uint8_t sl_b = __ldg(bp + 4 + (ib >> 1));
      const int ls = ((sl_b >> (4 * (ib & 1))) & 0x0Fu) | (((scales_h >> (2 * ib)) & 3u) << 4);
      const float dl = d * static_cast<float>(ls - 32);
      const uint8_t* qsp = bp + 8 + (ib << 4);
      const uint2 q01 = ldg_u64_8a(qsp);
      const uint32_t wl0 = unpack_iq4_lo4_shfl(q01.x, iq4_lut);
      const uint32_t wl1 = unpack_iq4_lo4_shfl(q01.y, iq4_lut);
      const uint32_t wh0 = unpack_iq4_hi4_shfl(q01.x, iq4_lut);
      const uint32_t wh1 = unpack_iq4_hi4_shfl(q01.y, iq4_lut);
      const uint2 q23 = ldg_u64_8a(qsp + 8);
      const uint32_t wl2 = unpack_iq4_lo4_shfl(q23.x, iq4_lut);
      const uint32_t wl3 = unpack_iq4_lo4_shfl(q23.y, iq4_lut);
      const uint32_t wh2 = unpack_iq4_hi4_shfl(q23.x, iq4_lut);
      const uint32_t wh3 = unpack_iq4_hi4_shfl(q23.y, iq4_lut);
      const int blk32 = (b << 3) + ib;
      const int blk16 = blk32 << 1;
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        const size_t tm = static_cast<size_t>(tok_m[m]);
        const size_t b16 = tm * stride16 + blk16;
        const uint4 xlo = __ldg(xq16 + b16);
        int si = dp4a_s8(wl0, xlo.x, dp4a_s8(wl1, xlo.y, dp4a_s8(wl2, xlo.z, dp4a_s8(wl3, xlo.w, 0))));
        const uint4 xhi = __ldg(xq16 + b16 + 1);
        si = dp4a_s8(wh0, xhi.x, dp4a_s8(wh1, xhi.y, dp4a_s8(wh2, xhi.z, dp4a_s8(wh3, xhi.w, si))));
        const float xd  = __ldg(x_ds_base + tm * stride32 + blk32).x;
        float sf = static_cast<float>(si);
        if constexpr (USE_Q8X2) {
          const uint4 llo = __ldg(xqlo16 + b16);
          int sil = dp4a_s8(wl0, llo.x, dp4a_s8(wl1, llo.y, dp4a_s8(wl2, llo.z, dp4a_s8(wl3, llo.w, 0))));
          const uint4 lhi = __ldg(xqlo16 + b16 + 1);
          sil = dp4a_s8(wh0, lhi.x, dp4a_s8(wh1, lhi.y, dp4a_s8(wh2, lhi.z, dp4a_s8(wh3, lhi.w, sil))));
          sf = combine_q8x2_i32(si, sil);
        }
        acc[m] = fmaf(sf, dl * xd, acc[m]);
      }
    };
    if constexpr (BM == 1) {
      for (int b = 0; b < nb256; ++b) step_iq4xs(b);
    } else {
      #pragma unroll 1
      for (int b = 0; b < nb256; ++b) step_iq4xs(b);
    }
  } else if constexpr (QTYPE == GGML_IQ3_XXS) {
    auto step_iq3xxs = [&](int b) {
      const uint8_t* bp = row_ptr + b * 98;
      float d = (ib == 0) ? fp16_bits_to_fp32(ldg_u16(bp)) : 0.0f;
      d = __shfl_sync(0xFFFFFFFFu, d, src0);
      const uint32_t aux32 = ldg_u32(bp + 66 + (ib << 2));
      const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
      const uint8_t* qsp = bp + 2 + (ib << 3);
      const uint32_t q03 = ldg_u32(qsp + 0);
      const uint32_t q47 = ldg_u32(qsp + 4);
      uint32_t w[8];
      #pragma unroll
      for (int l = 0; l < 4; ++l) {
        const uint32_t s7 = (aux32 >> (7 * l)) & 127u;
        const uint32_t signs = s7 | ((static_cast<uint32_t>(__popc(s7)) & 1u) << 7);
        const uint32_t qb = (l < 2) ? (q03 >> (16 * l)) : (q47 >> (16 * (l - 2)));
        const uint32_t g1 = s_iq3[qb & 0xFFu];
        const uint32_t g2 = s_iq3[(qb >> 8) & 0xFFu];
        w[2 * l + 0] = apply_sign4_u8x4(g1, signs & 0xFu);
        w[2 * l + 1] = apply_sign4_u8x4(g2, signs >> 4);
      }
      const int blk32 = (b << 3) + ib;
      const int blk16 = blk32 << 1;
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        const size_t tm = static_cast<size_t>(tok_m[m]);
        const size_t b16 = tm * stride16 + blk16;
        const uint4 xlo = __ldg(xq16 + b16);
        int si = dp4a_s8(w[0], xlo.x, dp4a_s8(w[1], xlo.y, dp4a_s8(w[2], xlo.z, dp4a_s8(w[3], xlo.w, 0))));
        const uint4 xhi = __ldg(xq16 + b16 + 1);
        si = dp4a_s8(w[4], xhi.x, dp4a_s8(w[5], xhi.y, dp4a_s8(w[6], xhi.z, dp4a_s8(w[7], xhi.w, si))));
        const float xd  = __ldg(x_ds_base + tm * stride32 + blk32).x;
        float sf = static_cast<float>(si);
        if constexpr (USE_Q8X2) {
          const uint4 llo = __ldg(xqlo16 + b16);
          int sil = dp4a_s8(w[0], llo.x, dp4a_s8(w[1], llo.y, dp4a_s8(w[2], llo.z, dp4a_s8(w[3], llo.w, 0))));
          const uint4 lhi = __ldg(xqlo16 + b16 + 1);
          sil = dp4a_s8(w[4], lhi.x, dp4a_s8(w[5], lhi.y, dp4a_s8(w[6], lhi.z, dp4a_s8(w[7], lhi.w, sil))));
          sf = combine_q8x2_i32(si, sil);
        }
        acc[m] = fmaf(sf, db * xd, acc[m]);
      }
    };
    if constexpr (BM == 1) {
      for (int b = 0; b < nb256; ++b) step_iq3xxs(b);
    } else {
      #pragma unroll 1
      for (int b = 0; b < nb256; ++b) step_iq3xxs(b);
    }
  } else if constexpr (QTYPE == GGML_IQ3_S) {
    auto step_iq3s = [&](int b) {
      const uint8_t* bp = row_ptr + b * 110;
      float d = (ib == 0) ? fp16_bits_to_fp32(ldg_u16(bp)) : 0.0f;
      uint32_t sc_all = (ib == 0) ? ldg_u32(bp + 106) : 0u;
      d = __shfl_sync(0xFFFFFFFFu, d, src0);
      sc_all = __shfl_sync(0xFFFFFFFFu, sc_all, src0);
      const int sc = static_cast<int>((sc_all >> (ib << 2)) & 0x0Fu);
      const float db = d * static_cast<float>(1 + 2 * sc);
      const uint32_t qh_b = __ldg(bp + 66 + ib);
      const uint32_t sg4 = ldg_u32(bp + 74 + (ib << 2));
      const uint8_t* qsp = bp + 2 + (ib << 3);
      const uint32_t q03 = ldg_u32(qsp + 0);
      const uint32_t q47 = ldg_u32(qsp + 4);
      uint32_t w[8];
      #pragma unroll
      for (int l = 0; l < 4; ++l) {
        const uint32_t sg = (sg4 >> (8 * l)) & 0xFFu;
        const uint32_t qb = (l < 2) ? (q03 >> (16 * l)) : (q47 >> (16 * (l - 2)));
        const uint32_t idx1 = (qb & 0xFFu) | ((qh_b << (8 - 2 * l)) & 0x100u);
        const uint32_t idx2 = ((qb >> 8) & 0xFFu) | ((qh_b << (7 - 2 * l)) & 0x100u);
        const uint32_t g1 = s_iq3[idx1];
        const uint32_t g2 = s_iq3[idx2];
        w[2 * l + 0] = apply_sign4_u8x4(g1, sg & 0xFu);
        w[2 * l + 1] = apply_sign4_u8x4(g2, sg >> 4);
      }
      const int blk32 = (b << 3) + ib;
      const int blk16 = blk32 << 1;
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        const size_t tm = static_cast<size_t>(tok_m[m]);
        const size_t b16 = tm * stride16 + blk16;
        const uint4 xlo = __ldg(xq16 + b16);
        int si = dp4a_s8(w[0], xlo.x, dp4a_s8(w[1], xlo.y, dp4a_s8(w[2], xlo.z, dp4a_s8(w[3], xlo.w, 0))));
        const uint4 xhi = __ldg(xq16 + b16 + 1);
        si = dp4a_s8(w[4], xhi.x, dp4a_s8(w[5], xhi.y, dp4a_s8(w[6], xhi.z, dp4a_s8(w[7], xhi.w, si))));
        const float xd  = __ldg(x_ds_base + tm * stride32 + blk32).x;
        float sf = static_cast<float>(si);
        if constexpr (USE_Q8X2) {
          const uint4 llo = __ldg(xqlo16 + b16);
          int sil = dp4a_s8(w[0], llo.x, dp4a_s8(w[1], llo.y, dp4a_s8(w[2], llo.z, dp4a_s8(w[3], llo.w, 0))));
          const uint4 lhi = __ldg(xqlo16 + b16 + 1);
          sil = dp4a_s8(w[4], lhi.x, dp4a_s8(w[5], lhi.y, dp4a_s8(w[6], lhi.z, dp4a_s8(w[7], lhi.w, sil))));
          sf = combine_q8x2_i32(si, sil);
        }
        acc[m] = fmaf(sf, db * xd, acc[m]);
      }
    };
    if constexpr (BM == 1) {
      for (int b = 0; b < nb256; ++b) step_iq3s(b);
    } else {
      #pragma unroll 1
      for (int b = 0; b < nb256; ++b) step_iq3s(b);
    }
  } else if constexpr (QTYPE == GGML_IQ2_S) {
    auto step_iq2s = [&](int b) {
      const uint8_t* bp = row_ptr + b * 82;
      float d = (ib == 0) ? fp16_bits_to_fp32(ldg_u16(bp)) : 0.0f;
      d = __shfl_sync(0xFFFFFFFFu, d, src0);
      const uint32_t q4 = ldg_u32(bp + 2 + (ib << 2));
      const uint32_t sg4 = ldg_u32(bp + 34 + (ib << 2));
      const uint32_t qh_b = __ldg(bp + 66 + ib);
      const uint8_t sc_b = __ldg(bp + 74 + ib);
      const float dl0 = d * (0.5f + static_cast<float>(sc_b & 0x0Fu)) * 0.25f;
      const float dl1 = d * (0.5f + static_cast<float>(sc_b >> 4)) * 0.25f;
      uint32_t w[8];
      #pragma unroll
      for (int l = 0; l < 4; ++l) {
        const uint32_t gidx = ((q4 >> (8 * l)) & 0xFFu) | ((qh_b << (8 - 2 * l)) & 0x300u);
        const uint64_t g = __ldg(d_iq2s_grid + gidx);
        const uint32_t sg = (sg4 >> (8 * l)) & 0xFFu;
        w[2 * l + 0] = apply_sign4_u8x4(static_cast<uint32_t>(g), sg & 0xFu);
        w[2 * l + 1] = apply_sign4_u8x4(static_cast<uint32_t>(g >> 32), sg >> 4);
      }
      const int blk32 = (b << 3) + ib;
      const int blk16 = blk32 << 1;
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        const size_t tm = static_cast<size_t>(tok_m[m]);
        const size_t b16 = tm * stride16 + blk16;
        const uint4 xlo = __ldg(xq16 + b16);
        int si0 = dp4a_s8(w[0], xlo.x, dp4a_s8(w[1], xlo.y, dp4a_s8(w[2], xlo.z, dp4a_s8(w[3], xlo.w, 0))));
        const uint4 xhi = __ldg(xq16 + b16 + 1);
        int si1 = dp4a_s8(w[4], xhi.x, dp4a_s8(w[5], xhi.y, dp4a_s8(w[6], xhi.z, dp4a_s8(w[7], xhi.w, 0))));
        const float xd  = __ldg(x_ds_base + tm * stride32 + blk32).x;
        float f0 = static_cast<float>(si0);
        float f1 = static_cast<float>(si1);
        if constexpr (USE_Q8X2) {
          const uint4 llo = __ldg(xqlo16 + b16);
          int sil0 = dp4a_s8(w[0], llo.x, dp4a_s8(w[1], llo.y, dp4a_s8(w[2], llo.z, dp4a_s8(w[3], llo.w, 0))));
          const uint4 lhi = __ldg(xqlo16 + b16 + 1);
          int sil1 = dp4a_s8(w[4], lhi.x, dp4a_s8(w[5], lhi.y, dp4a_s8(w[6], lhi.z, dp4a_s8(w[7], lhi.w, 0))));
          f0 = combine_q8x2_i32(si0, sil0);
          f1 = combine_q8x2_i32(si1, sil1);
        }
        acc[m] = fmaf(xd, fmaf(f0, dl0, f1 * dl1), acc[m]);
      }
    };
    if constexpr (BM == 1) {
      for (int b = 0; b < nb256; ++b) step_iq2s(b);
    } else {
      #pragma unroll 1
      for (int b = 0; b < nb256; ++b) step_iq2s(b);
    }
  }
}

// Single-token (M=1) Coalesced 8-Lane-Per-Row MoE Gate||Up+SwiGLU (8 rows/block, 100% coalesced!)
template <int32_t QT, bool USE_Q8X2>
__global__ __launch_bounds__(128)
void k_moe_gate_up_swiglu_m1_w8(
    const uint8_t* __restrict__ gate_base, int32_t gate_rb, int64_t gate_exp_bytes,
    const uint8_t* __restrict__ up_base,   int32_t up_rb,   int64_t up_exp_bytes,
    const uint8_t* const* __restrict__ slot_gate_ptrs,
    const uint8_t* const* __restrict__ slot_up_ptrs,
    const int32_t* __restrict__ sel_ids,
    const int32_t* __restrict__ subset_k,
    int32_t inter, int32_t hidden,
    Q8_1Mat xq,
    float* __restrict__ act_f32,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl) {
  if (blockIdx.x * 8 >= inter) return;
  __shared__ uint32_t s_iq3[(QT == GGML_IQ3_S) ? 512 : 256];
  if constexpr (QT == GGML_IQ3_XXS) {
    s_iq3[threadIdx.x] = __ldg(d_iq3xxs_grid + threadIdx.x);
    s_iq3[threadIdx.x + 128] = __ldg(d_iq3xxs_grid + threadIdx.x + 128);
    __syncthreads();
  } else if constexpr (QT == GGML_IQ3_S) {
    s_iq3[threadIdx.x] = __ldg(d_iq3s_grid + threadIdx.x);
    s_iq3[threadIdx.x + 128] = __ldg(d_iq3s_grid + threadIdx.x + 128);
    s_iq3[threadIdx.x + 256] = __ldg(d_iq3s_grid + threadIdx.x + 256);
    s_iq3[threadIdx.x + 384] = __ldg(d_iq3s_grid + threadIdx.x + 384);
    __syncthreads();
  }
  const int iq4_lut = (QT == GGML_IQ4_XS) ? static_cast<int>(__ldg(d_kvalues_iq4nl + (threadIdx.x & 15))) : 0;
  const int wid = threadIdx.x >> 5;
  const int lane32 = threadIdx.x & 31;
  const int r = blockIdx.x * 8 + (wid << 1) + (lane32 >> 4);
  const int r_safe = (r < inter) ? r : (inter - 1);
  const int is_up = (lane32 >> 3) & 1;
  const int k = subset_k ? subset_k[blockIdx.y] : static_cast<int>(blockIdx.y);
  const uint8_t* w_exp = is_up
      ? (slot_up_ptrs   ? slot_up_ptrs[k]   : (up_base   + static_cast<size_t>(sel_ids[k]) * up_exp_bytes))
      : (slot_gate_ptrs ? slot_gate_ptrs[k] : (gate_base + static_cast<size_t>(sel_ids[k]) * gate_exp_bytes));
  const int32_t w_rb = is_up ? up_rb : gate_rb;
  const uint32_t* iq3p = (QT == GGML_IQ3_XXS || QT == GGML_IQ3_S) ? s_iq3 : nullptr;
  const int32_t t0[1] = {0};

  float acc[1];
  partial_dp4a_gu_w8_indexed<QT, 1, USE_Q8X2>(w_exp + static_cast<size_t>(r_safe) * w_rb, xq.q, xq.q_lo, xq.ds32, t0,
                                              hidden, lane32, iq4_lut, iq3p, acc);
  float v = acc[0];
  v += __shfl_down_sync(0xFFFFFFFFu, v, 4, 8);
  v += __shfl_down_sync(0xFFFFFFFFu, v, 2, 8);
  v += __shfl_down_sync(0xFFFFFFFFu, v, 1, 8);
  const float uv = __shfl_sync(0xFFFFFFFFu, v, (lane32 & 16) | 8);
  if ((lane32 & 15) == 0 && r < inter) {
    float ex = 0.0f, tl = 0.0f;
    act_f32[static_cast<size_t>(k) * inter + r] = eval_silu(is_neutr, tbl, v, &ex, &tl) * uv;
    if (is_neutr) {
      if (ex != 0.0f) atomicAdd(d_ex + CH_MOE_MLP, ex);
      if (tl != 0.0f) atomicAdd(d_tl + CH_MOE_MLP, tl);
    }
  }
}

// Grouped Multi-Token Coalesced 8-Lane-Per-Row MoE Gate||Up+SwiGLU (8 rows/block, BM=1/4/8 -> ZERO spills!)
template <int32_t QT, bool USE_Q8X2>
__global__ __launch_bounds__(128)
void k_moe_gate_up_swiglu_grouped_w8(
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
    Q8_1Mat xq,
    float* __restrict__ act_f32,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl) {
  const int g = blockIdx.y;
  if (g >= *d_n_unique) return;
  if (blockIdx.x * 8 >= inter) return;

  __shared__ uint32_t s_iq3[(QT == GGML_IQ3_S) ? 512 : 256];
  __shared__ int32_t s_e[8];
  __shared__ int32_t s_tm[8];
  const int off = grp_off[g];
  const int cnt = grp_cnt[g];
  if constexpr (QT == GGML_IQ3_XXS) {
    s_iq3[threadIdx.x] = __ldg(d_iq3xxs_grid + threadIdx.x);
    s_iq3[threadIdx.x + 128] = __ldg(d_iq3xxs_grid + threadIdx.x + 128);
  } else if constexpr (QT == GGML_IQ3_S) {
    s_iq3[threadIdx.x] = __ldg(d_iq3s_grid + threadIdx.x);
    s_iq3[threadIdx.x + 128] = __ldg(d_iq3s_grid + threadIdx.x + 128);
    s_iq3[threadIdx.x + 256] = __ldg(d_iq3s_grid + threadIdx.x + 256);
    s_iq3[threadIdx.x + 384] = __ldg(d_iq3s_grid + threadIdx.x + 384);
  }
  if (threadIdx.x < 8) {
    const int idx = (threadIdx.x < cnt) ? threadIdx.x : 0;
    const int ev = sorted_entry[off + idx];
    s_e[threadIdx.x] = ev;
    s_tm[threadIdx.x] = ev / K_exp;
  }
  __syncthreads();

  const int iq4_lut = (QT == GGML_IQ4_XS) ? static_cast<int>(__ldg(d_kvalues_iq4nl + (threadIdx.x & 15))) : 0;
  const int wid = threadIdx.x >> 5;
  const int lane32 = threadIdx.x & 31;
  const int r = blockIdx.x * 8 + (wid << 1) + (lane32 >> 4);
  const int r_safe = (r < inter) ? r : (inter - 1);
  const int is_up = (lane32 >> 3) & 1;

  const int eid = grp_eid[g];
  const uint8_t* w_exp = is_up
      ? (grp_up_ptrs   ? grp_up_ptrs[g]   : (up_base   + static_cast<size_t>(eid) * up_exp_bytes))
      : (grp_gate_ptrs ? grp_gate_ptrs[g] : (gate_base + static_cast<size_t>(eid) * gate_exp_bytes));
  const int32_t w_rb = is_up ? up_rb : gate_rb;
  const uint8_t* rp = w_exp + static_cast<size_t>(r_safe) * w_rb;
  const uint32_t* iq3p = (QT == GGML_IQ3_XXS || QT == GGML_IQ3_S) ? s_iq3 : nullptr;

  __shared__ float s_gv[8][8];
  __shared__ float s_uv[8][8];
  const int row_loc = (wid << 1) + (lane32 >> 4);
  auto store_pair = [&](float v, int t) {
    v += __shfl_down_sync(0xFFFFFFFFu, v, 4, 8);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 2, 8);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 1, 8);
    const float uv = __shfl_sync(0xFFFFFFFFu, v, (lane32 & 16) | 8);
    if ((lane32 & 15) == 0) {
      s_gv[row_loc][t] = v;
      s_uv[row_loc][t] = uv;
    }
  };

  if (cnt == 1) {
    float acc[1];
    partial_dp4a_gu_w8_indexed<QT, 1, USE_Q8X2>(rp, xq.q, xq.q_lo, xq.ds32, s_tm, hidden, lane32, iq4_lut, iq3p, acc);
    store_pair(acc[0], 0);
  } else if (cnt <= 4) {
    float acc[4];
    partial_dp4a_gu_w8_indexed<QT, 4, USE_Q8X2>(rp, xq.q, xq.q_lo, xq.ds32, s_tm, hidden, lane32, iq4_lut, iq3p, acc);
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
      if (t < cnt) store_pair(acc[t], t);
    }
  } else {
    float acc[8];
    partial_dp4a_gu_w8_indexed<QT, 8, USE_Q8X2>(rp, xq.q, xq.q_lo, xq.ds32, s_tm, hidden, lane32, iq4_lut, iq3p, acc);
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
      if (t < cnt) store_pair(acc[t], t);
    }
  }
  if ((lane32 & 15) == 0 && r < inter) {
    float ex = 0.0f, tl = 0.0f;
    const int lim = min(8, cnt);
    #pragma unroll 1
    for (int t = 0; t < lim; ++t) {
      act_f32[static_cast<size_t>(s_e[t]) * inter + r] =
          eval_silu(is_neutr, tbl, s_gv[row_loc][t], &ex, &tl) * s_uv[row_loc][t];
    }
    if (is_neutr) {
      if (ex != 0.0f) atomicAdd(d_ex + CH_MOE_MLP, ex);
      if (tl != 0.0f) atomicAdd(d_tl + CH_MOE_MLP, tl);
    }
  }
}

// High-Throughput Single-CTA-Per-Expert Prefill MoE Gate||Up+SwiGLU (M >= 16, arbitrary cnt, BM=1/4/8/16!)
// Eliminates multi-CTA expert weight re-reads from LPDDR5X/HBM on large prefill chunks (M <= 512)!
template <int32_t QT>
__global__ __launch_bounds__(128, 2)
void k_moe_gate_up_swiglu_prefill_w8(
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
    Q8_1Mat xq,
    float* __restrict__ act_f32,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl) {
  const int g = blockIdx.y;
  if (g >= *d_n_unique) return;
  if (blockIdx.x * 8 >= inter) return;

  __shared__ uint32_t s_iq3[(QT == GGML_IQ3_S) ? 512 : 256];
  __shared__ int32_t s_e[16];
  __shared__ int32_t s_tm[16];
  if constexpr (QT == GGML_IQ3_XXS) {
    s_iq3[threadIdx.x] = __ldg(d_iq3xxs_grid + threadIdx.x);
    s_iq3[threadIdx.x + 128] = __ldg(d_iq3xxs_grid + threadIdx.x + 128);
  } else if constexpr (QT == GGML_IQ3_S) {
    s_iq3[threadIdx.x] = __ldg(d_iq3s_grid + threadIdx.x);
    s_iq3[threadIdx.x + 128] = __ldg(d_iq3s_grid + threadIdx.x + 128);
    s_iq3[threadIdx.x + 256] = __ldg(d_iq3s_grid + threadIdx.x + 256);
    s_iq3[threadIdx.x + 384] = __ldg(d_iq3s_grid + threadIdx.x + 384);
  }

  const int off = grp_off[g];
  const int cnt = grp_cnt[g];
  const int iq4_lut = (QT == GGML_IQ4_XS) ? static_cast<int>(__ldg(d_kvalues_iq4nl + (threadIdx.x & 15))) : 0;
  const int wid = threadIdx.x >> 5;
  const int lane32 = threadIdx.x & 31;
  const int r = blockIdx.x * 8 + (wid << 1) + (lane32 >> 4);
  const int r_safe = (r < inter) ? r : (inter - 1);
  const int is_up = (lane32 >> 3) & 1;

  const int eid = grp_eid[g];
  const uint8_t* w_exp = is_up
      ? (grp_up_ptrs   ? grp_up_ptrs[g]   : (up_base   + static_cast<size_t>(eid) * up_exp_bytes))
      : (grp_gate_ptrs ? grp_gate_ptrs[g] : (gate_base + static_cast<size_t>(eid) * gate_exp_bytes));
  const int32_t w_rb = is_up ? up_rb : gate_rb;
  const uint8_t* rp = w_exp + static_cast<size_t>(r_safe) * w_rb;
  const uint32_t* iq3p = (QT == GGML_IQ3_XXS || QT == GGML_IQ3_S) ? s_iq3 : nullptr;

  __shared__ float s_gv[8][16];
  __shared__ float s_uv[8][16];
  __shared__ float s_ex[8];
  __shared__ float s_tl[8];
  const int row_loc = (wid << 1) + (lane32 >> 4);
  if ((lane32 & 15) == 0) {
    s_ex[row_loc] = 0.0f;
    s_tl[row_loc] = 0.0f;
  }
  auto store_pair = [&](float v, int t) {
    v += __shfl_down_sync(0xFFFFFFFFu, v, 4, 8);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 2, 8);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 1, 8);
    const float uv = __shfl_sync(0xFFFFFFFFu, v, (lane32 & 16) | 8);
    if ((lane32 & 15) == 0) {
      s_gv[row_loc][t] = v;
      s_uv[row_loc][t] = uv;
    }
  };

  for (int base = 0; base < cnt; base += 16) {
    const int rem = min(16, cnt - base);
    if (threadIdx.x < 16) {
      const int idx = (threadIdx.x < rem) ? (base + threadIdx.x) : base;
      const int ev = sorted_entry[off + idx];
      s_e[threadIdx.x] = ev;
      s_tm[threadIdx.x] = ev / K_exp;
    }
    __syncthreads();

    if (rem == 1) {
      float acc[1];
      partial_dp4a_gu_w8_indexed<QT, 1, false>(rp, xq.q, nullptr, xq.ds32, s_tm, hidden, lane32, iq4_lut, iq3p, acc);
      store_pair(acc[0], 0);
    } else if (rem <= 4) {
      float acc[4];
      partial_dp4a_gu_w8_indexed<QT, 4, false>(rp, xq.q, nullptr, xq.ds32, s_tm, hidden, lane32, iq4_lut, iq3p, acc);
      #pragma unroll
      for (int t = 0; t < 4; ++t) {
        if (t < rem) store_pair(acc[t], t);
      }
    } else if (rem <= 8) {
      float acc[8];
      partial_dp4a_gu_w8_indexed<QT, 8, false>(rp, xq.q, nullptr, xq.ds32, s_tm, hidden, lane32, iq4_lut, iq3p, acc);
      #pragma unroll
      for (int t = 0; t < 8; ++t) {
        if (t < rem) store_pair(acc[t], t);
      }
    } else {
      float acc[16];
      partial_dp4a_gu_w8_indexed<QT, 16, false>(rp, xq.q, nullptr, xq.ds32, s_tm, hidden, lane32, iq4_lut, iq3p, acc);
      #pragma unroll
      for (int t = 0; t < 16; ++t) {
        if (t < rem) store_pair(acc[t], t);
      }
    }
    if ((lane32 & 15) == 0 && r < inter) {
      float ex_l = s_ex[row_loc], tl_l = s_tl[row_loc];
      #pragma unroll 1
      for (int t = 0; t < rem; ++t) {
        act_f32[static_cast<size_t>(s_e[t]) * inter + r] =
            eval_silu(is_neutr, tbl, s_gv[row_loc][t], &ex_l, &tl_l) * s_uv[row_loc][t];
      }
      s_ex[row_loc] = ex_l;
      s_tl[row_loc] = tl_l;
    }
    if (base + 16 < cnt) __syncthreads();
  }
  if ((lane32 & 15) == 0 && is_neutr) {
    const float ex = s_ex[row_loc], tl = s_tl[row_loc];
    if (ex != 0.0f) atomicAdd(d_ex + CH_MOE_MLP, ex);
    if (tl != 0.0f) atomicAdd(d_tl + CH_MOE_MLP, tl);
  }
}

// Wave-10 v9 ZERO-TAIL-IDLE 4-Lane-Per-Row Q5_0 / IQ4_NL Full-32-Elem Partial Row Dot!
// For moe_inter=640: nb32=20 -> 20/4 = 5 exact iterations, 0% tail idle, 2x fewer header/scale loads, 16B uint4 xq loads!
template <int32_t QTYPE, int BM, bool USE_Q8X2>
__device__ __forceinline__ void partial_dp4a_down_w4_indexed(
    const uint8_t* __restrict__ row_ptr,
    const int8_t* __restrict__ x_q_base,
    const int8_t* __restrict__ x_qlo_base,
    const float2* __restrict__ x_ds_base,
    const int32_t* __restrict__ tok_m,
    int32_t cols, int lane4, int iq4_lut,
    float acc[BM]) {
  const int32_t nb32 = cols >> 5;
  const int32_t stride32 = nb32;
  const int32_t stride16 = cols >> 4;
  const uint4* xq16   = reinterpret_cast<const uint4*>(x_q_base);
  const uint4* xqlo16 = reinterpret_cast<const uint4*>(x_qlo_base);
  #pragma unroll
  for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

  if constexpr (QTYPE == GGML_Q5_0) {
    auto step_q5_0 = [&](int b) {
      const uint8_t* bp = row_ptr + b * 22;
      const float d = fp16_bits_to_fp32(ldg_u16(bp));
      const uint32_t qh = ldg_u32(bp + 2);
      const uint8_t* qsp = bp + 6;
      const uint32_t qs0 = ldg_u32(qsp + 0);
      const uint32_t wl0 = unpack_q5_4(qs0 & 0x0F0F0F0Fu, (qh >> 0) & 0xFu);
      const uint32_t wh0 = unpack_q5_4((qs0 >> 4) & 0x0F0F0F0Fu, (qh >> 16) & 0xFu);
      const uint32_t qs1 = ldg_u32(qsp + 4);
      const uint32_t wl1 = unpack_q5_4(qs1 & 0x0F0F0F0Fu, (qh >> 4) & 0xFu);
      const uint32_t wh1 = unpack_q5_4((qs1 >> 4) & 0x0F0F0F0Fu, (qh >> 20) & 0xFu);
      const uint32_t qs2 = ldg_u32(qsp + 8);
      const uint32_t wl2 = unpack_q5_4(qs2 & 0x0F0F0F0Fu, (qh >> 8) & 0xFu);
      const uint32_t wh2 = unpack_q5_4((qs2 >> 4) & 0x0F0F0F0Fu, (qh >> 24) & 0xFu);
      const uint32_t qs3 = ldg_u32(qsp + 12);
      const uint32_t wl3 = unpack_q5_4(qs3 & 0x0F0F0F0Fu, (qh >> 12) & 0xFu);
      const uint32_t wh3 = unpack_q5_4((qs3 >> 4) & 0x0F0F0F0Fu, (qh >> 28) & 0xFu);
      int b_f = b;
      int blk16_f = b << 1;
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        const size_t tm = static_cast<size_t>(tok_m[m]);
        const size_t b16 = tm * stride16 + blk16_f;
        const uint4 xlo = __ldg(xq16 + b16);
        int si = dp4a_s8(wl0, xlo.x, dp4a_s8(wl1, xlo.y, dp4a_s8(wl2, xlo.z, dp4a_s8(wl3, xlo.w, 0))));
        const uint4 xhi = __ldg(xq16 + b16 + 1);
        si = dp4a_s8(wh0, xhi.x, dp4a_s8(wh1, xhi.y, dp4a_s8(wh2, xhi.z, dp4a_s8(wh3, xhi.w, si))));
        const float xd  = __ldg(x_ds_base + tm * stride32 + b_f).x;
        float sf = static_cast<float>(si);
        if constexpr (USE_Q8X2) {
          const uint4 llo = __ldg(xqlo16 + b16);
          int sil = dp4a_s8(wl0, llo.x, dp4a_s8(wl1, llo.y, dp4a_s8(wl2, llo.z, dp4a_s8(wl3, llo.w, 0))));
          const uint4 lhi = __ldg(xqlo16 + b16 + 1);
          sil = dp4a_s8(wh0, lhi.x, dp4a_s8(wh1, lhi.y, dp4a_s8(wh2, lhi.z, dp4a_s8(wh3, lhi.w, sil))));
          sf = combine_q8x2_i32(si, sil);
        }
        acc[m] = fmaf(sf, d * xd, acc[m]);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
        if constexpr (BM >= 8) {
          if ((m & 1) == 1 && m + 1 < BM) {
            asm volatile("" : "+r"(blk16_f), "+r"(b_f), "+f"(acc[m]));
          }
        }
#elif defined(__CUDA_ARCH__)
        if constexpr (BM >= 16) {
          if ((m & 3) == 3 && m + 1 < BM) {
            asm volatile("" : "+r"(blk16_f), "+r"(b_f), "+f"(acc[m]));
          }
        }
#endif
      }
    };
    if constexpr (BM == 1) {
      for (int b = lane4; b < nb32; b += 4) step_q5_0(b);
    } else {
      #pragma unroll 1
      for (int b = lane4; b < nb32; b += 4) step_q5_0(b);
    }
  } else if constexpr (QTYPE == GGML_IQ4_NL) {
    const int nb32_pad = (nb32 + 3) & ~3;
    auto step_iq4nl = [&](int b) {
      const bool valid = (b < nb32);
      const int bu = valid ? b : 0;
      const uint8_t* bp = row_ptr + bu * 18;
      const float d = fp16_bits_to_fp32(ldg_u16(bp));
      const uint8_t* qsp = bp + 2;
      const uint32_t qs0 = ldg_u32(qsp + 0);
      const uint32_t wl0 = unpack_iq4_lo4_shfl(qs0, iq4_lut);
      const uint32_t wh0 = unpack_iq4_hi4_shfl(qs0, iq4_lut);
      const uint32_t qs1 = ldg_u32(qsp + 4);
      const uint32_t wl1 = unpack_iq4_lo4_shfl(qs1, iq4_lut);
      const uint32_t wh1 = unpack_iq4_hi4_shfl(qs1, iq4_lut);
      const uint32_t qs2 = ldg_u32(qsp + 8);
      const uint32_t wl2 = unpack_iq4_lo4_shfl(qs2, iq4_lut);
      const uint32_t wh2 = unpack_iq4_hi4_shfl(qs2, iq4_lut);
      const uint32_t qs3 = ldg_u32(qsp + 12);
      const uint32_t wl3 = unpack_iq4_lo4_shfl(qs3, iq4_lut);
      const uint32_t wh3 = unpack_iq4_hi4_shfl(qs3, iq4_lut);
      int bu_f = bu;
      int blk16_f = bu << 1;
      if (valid) {
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          const size_t tm = static_cast<size_t>(tok_m[m]);
          const size_t b16 = tm * stride16 + blk16_f;
          const uint4 xlo = __ldg(xq16 + b16);
          int si = dp4a_s8(wl0, xlo.x, dp4a_s8(wl1, xlo.y, dp4a_s8(wl2, xlo.z, dp4a_s8(wl3, xlo.w, 0))));
          const uint4 xhi = __ldg(xq16 + b16 + 1);
          si = dp4a_s8(wh0, xhi.x, dp4a_s8(wh1, xhi.y, dp4a_s8(wh2, xhi.z, dp4a_s8(wh3, xhi.w, si))));
          const float xd  = __ldg(x_ds_base + tm * stride32 + bu_f).x;
          float sf = static_cast<float>(si);
          if constexpr (USE_Q8X2) {
            const uint4 llo = __ldg(xqlo16 + b16);
            int sil = dp4a_s8(wl0, llo.x, dp4a_s8(wl1, llo.y, dp4a_s8(wl2, llo.z, dp4a_s8(wl3, llo.w, 0))));
            const uint4 lhi = __ldg(xqlo16 + b16 + 1);
            sil = dp4a_s8(wh0, lhi.x, dp4a_s8(wh1, lhi.y, dp4a_s8(wh2, lhi.z, dp4a_s8(wh3, lhi.w, sil))));
            sf = combine_q8x2_i32(si, sil);
          }
          acc[m] = fmaf(sf, d * xd, acc[m]);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
          if constexpr (BM >= 8) {
            if ((m & 1) == 1 && m + 1 < BM) {
              asm volatile("" : "+r"(blk16_f), "+r"(bu_f), "+f"(acc[m]));
            }
          }
#elif defined(__CUDA_ARCH__)
          if constexpr (BM >= 16) {
            if ((m & 3) == 3 && m + 1 < BM) {
              asm volatile("" : "+r"(blk16_f), "+r"(bu_f), "+f"(acc[m]));
            }
          }
#endif
        }
      }
    };
    if constexpr (BM == 1) {
      for (int b = lane4; b < nb32_pad; b += 4) step_iq4nl(b);
    } else {
      #pragma unroll 1
      for (int b = lane4; b < nb32_pad; b += 4) step_iq4nl(b);
    }
  }
}

// Single-token (M=1) 4-Lane-Per-Row MoE Down Projection for Q5_0 & IQ4_NL (32 rows/block, 0% tail idle!)
template <int32_t QT, bool USE_Q8X2>
__global__ __launch_bounds__(128)
void k_moe_down_proj_q8_1_m1_w4(
    const uint8_t* __restrict__ down_base, int32_t down_rb, int64_t down_exp_bytes,
    const uint8_t* const* __restrict__ slot_down_ptrs,
    const int32_t* __restrict__ sel_ids,
    const int32_t* __restrict__ subset_k,
    int32_t hidden, int32_t inter,
    Q8_1Mat act_q,
    float* __restrict__ moe_down_tmp) {
  if (blockIdx.x * 32 >= hidden) return;
  const int iq4_lut = (QT == GGML_IQ4_NL)
                          ? static_cast<int>(__ldg(d_kvalues_iq4nl + (threadIdx.x & 15)))
                          : 0;
  const int k = subset_k ? subset_k[blockIdx.y] : static_cast<int>(blockIdx.y);
  const int sub_id = threadIdx.x >> 2;
  const int lane4 = threadIdx.x & 3;
  const int r = blockIdx.x * 32 + sub_id;
  const int r_safe = (r < hidden) ? r : (hidden - 1);
  const uint8_t* d_exp = slot_down_ptrs ? slot_down_ptrs[k] : (down_base + static_cast<size_t>(sel_ids[k]) * down_exp_bytes);
  const int32_t t0[1] = {k};
  float acc[1];
  partial_dp4a_down_w4_indexed<QT, 1, USE_Q8X2>(d_exp + static_cast<size_t>(r_safe) * down_rb, act_q.q, act_q.q_lo, act_q.ds32, t0,
                                                inter, lane4, iq4_lut, acc);
  float v = acc[0];
  v += __shfl_down_sync(0xFFFFFFFFu, v, 2, 4);
  v += __shfl_down_sync(0xFFFFFFFFu, v, 1, 4);
  if (lane4 == 0 && r < hidden) moe_down_tmp[static_cast<size_t>(k) * hidden + r] = v;
}

// Grouped Multi-Token 4-Lane-Per-Row MoE Down Projection for Q5_0 & IQ4_NL (32 rows/block, BM=1/4 -> 0% spill, 0% tail idle!)
template <int32_t QT, bool USE_Q8X2>
__global__ __launch_bounds__(128)
void k_moe_down_proj_grouped_w4(
    const uint8_t* __restrict__ down_base, int32_t down_rb, int64_t down_exp_bytes,
    const uint8_t* const* __restrict__ grp_down_ptrs,
    const int32_t* __restrict__ d_n_unique,
    const int32_t* __restrict__ grp_eid,
    const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ sorted_entry,
    int32_t hidden, int32_t inter,
    Q8_1Mat act_q,
    float* __restrict__ moe_down_tmp) {
  const int g = blockIdx.y;
  if (g >= *d_n_unique) return;
  if (blockIdx.x * 32 >= hidden) return;
  __shared__ int32_t s_em[8];
  const int off = grp_off[g];
  const int cnt = grp_cnt[g];
  if (threadIdx.x < 8) {
    const int idx = (threadIdx.x < cnt) ? threadIdx.x : 0;
    s_em[threadIdx.x] = sorted_entry[off + idx];
  }
  __syncthreads();

  const int iq4_lut = (QT == GGML_IQ4_NL)
                          ? static_cast<int>(__ldg(d_kvalues_iq4nl + (threadIdx.x & 15)))
                          : 0;
  const int sub_id = threadIdx.x >> 2;
  const int lane4 = threadIdx.x & 3;
  const int r = blockIdx.x * 32 + sub_id;
  const int r_safe = (r < hidden) ? r : (hidden - 1);

  const int eid = grp_eid[g];
  const uint8_t* d_exp = grp_down_ptrs ? grp_down_ptrs[g] : (down_base + static_cast<size_t>(eid) * down_exp_bytes);
  const uint8_t* rp = d_exp + static_cast<size_t>(r_safe) * down_rb;

  auto finish = [&](float v, int ent) {
    v += __shfl_down_sync(0xFFFFFFFFu, v, 2, 4);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 1, 4);
    if (lane4 == 0 && r < hidden) moe_down_tmp[static_cast<size_t>(ent) * hidden + r] = v;
  };

  if (cnt == 1) {
    float acc[1];
    partial_dp4a_down_w4_indexed<QT, 1, USE_Q8X2>(rp, act_q.q, act_q.q_lo, act_q.ds32, s_em, inter, lane4, iq4_lut, acc);
    finish(acc[0], s_em[0]);
  } else if (cnt <= 4) {
    float acc[4];
    partial_dp4a_down_w4_indexed<QT, 4, USE_Q8X2>(rp, act_q.q, act_q.q_lo, act_q.ds32, s_em, inter, lane4, iq4_lut, acc);
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
      if (t < cnt) finish(acc[t], s_em[t]);
    }
  } else {
    float acc[8];
    partial_dp4a_down_w4_indexed<QT, 8, USE_Q8X2>(rp, act_q.q, act_q.q_lo, act_q.ds32, s_em, inter, lane4, iq4_lut, acc);
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
      if (t < cnt) finish(acc[t], s_em[t]);
    }
  }
}

// =============================================================================
// INT8 Tensor Core (mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32) MoE Prefill
// K=32 matches the EXACT GGML 32-elem quant sub-block (IQ3_S, IQ4_XS, IQ3_XXS, IQ4_NL, Q5_0, Q8_0)!
// Unpacks compressed weights directly into MMA fragments with ZERO FP16 memory writes!
// =============================================================================

__device__ __forceinline__ void mma_m16n8k32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1),
        "r"(0), "r"(0), "r"(0), "r"(0));
#elif defined(__HIP_DEVICE_COMPILE__)
  d0 = d1 = d2 = d3 = 0;
  strata_hip_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
#else
  d0 = d1 = d2 = d3 = 0;
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

template <int32_t QT>
__device__ __forceinline__ void load_mma_a_blk32(
    const uint8_t* __restrict__ row_ptr, int blk32, int t4,
    int iq4_lut, const uint32_t* __restrict__ s_iq3,
    uint32_t& out_lo, uint32_t& out_hi, float& out_dl) {
  if constexpr (QT == GGML_IQ3_S) {
    const int b = blk32 >> 3;
    const int ib = blk32 & 7;
    const uint8_t* bp = row_ptr + b * 110;
    const float d = fp16_bits_to_fp32(ldg_u16(bp));
    const uint8_t sc_b = __ldg(bp + 106 + (ib >> 1));
    const int sc = (ib & 1) ? static_cast<int>(sc_b >> 4) : static_cast<int>(sc_b & 0x0Fu);
    out_dl = d * static_cast<float>(1 + 2 * sc);
    const uint32_t qh_b = __ldg(bp + 66 + ib);
    const int l_lo = t4 >> 1;
    const int half_l = t4 & 1;
    const uint32_t qs_lo = __ldg(bp + 2 + (ib << 3) + t4);
    const uint32_t qs_hi = __ldg(bp + 2 + (ib << 3) + 4 + t4);
    const uint32_t idx_lo = qs_lo | (((qh_b >> t4) & 1u) << 8);
    const uint32_t idx_hi = qs_hi | (((qh_b >> (4 + t4)) & 1u) << 8);
    const uint32_t sg_lo = (__ldg(bp + 74 + (ib << 2) + l_lo) >> (half_l << 2)) & 0xFu;
    const uint32_t sg_hi = (__ldg(bp + 74 + (ib << 2) + l_lo + 2) >> (half_l << 2)) & 0xFu;
    out_lo = apply_sign4_u8x4(s_iq3[idx_lo], sg_lo);
    out_hi = apply_sign4_u8x4(s_iq3[idx_hi], sg_hi);
  } else if constexpr (QT == GGML_IQ4_XS) {
    const int b = blk32 >> 3;
    const int ib = blk32 & 7;
    const uint8_t* bp = row_ptr + b * 136;
    const float d = fp16_bits_to_fp32(ldg_u16(bp));
    const uint32_t scales_h = static_cast<uint32_t>(ldg_u16(bp + 2));
    const uint8_t sl_b = __ldg(bp + 4 + (ib >> 1));
    const int ls = ((sl_b >> (4 * (ib & 1))) & 0x0Fu) | (((scales_h >> (2 * ib)) & 3u) << 4);
    out_dl = d * static_cast<float>(ls - 32);
    const uint32_t qs = ldg_u32(bp + 8 + (ib << 4) + (t4 << 2));
    out_lo = unpack_iq4_lo4_shfl(qs, iq4_lut);
    out_hi = unpack_iq4_hi4_shfl(qs, iq4_lut);
  } else if constexpr (QT == GGML_IQ3_XXS) {
    const int b = blk32 >> 3;
    const int ib = blk32 & 7;
    const uint8_t* bp = row_ptr + b * 98;
    const float d = fp16_bits_to_fp32(ldg_u16(bp));
    const uint32_t aux32 = ldg_u32(bp + 66 + (ib << 2));
    out_dl = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
    const int l_lo = t4 >> 1;
    const int half_l = t4 & 1;
    const uint32_t s7_lo = (aux32 >> (7 * l_lo)) & 127u;
    const uint32_t s7_hi = (aux32 >> (7 * (l_lo + 2))) & 127u;
    const uint32_t sg_lo = ((s7_lo | ((static_cast<uint32_t>(__popc(s7_lo)) & 1u) << 7)) >> (half_l << 2)) & 0xFu;
    const uint32_t sg_hi = ((s7_hi | ((static_cast<uint32_t>(__popc(s7_hi)) & 1u) << 7)) >> (half_l << 2)) & 0xFu;
    out_lo = apply_sign4_u8x4(s_iq3[__ldg(bp + 2 + (ib << 3) + t4)], sg_lo);
    out_hi = apply_sign4_u8x4(s_iq3[__ldg(bp + 2 + (ib << 3) + 4 + t4)], sg_hi);
  } else if constexpr (QT == GGML_IQ4_NL) {
    const uint8_t* bp = row_ptr + blk32 * 18;
    out_dl = fp16_bits_to_fp32(ldg_u16(bp));
    const uint32_t qs = ldg_u32(bp + 2 + (t4 << 2));
    out_lo = unpack_iq4_lo4_shfl(qs, iq4_lut);
    out_hi = unpack_iq4_hi4_shfl(qs, iq4_lut);
  } else if constexpr (QT == GGML_Q5_0) {
    const uint8_t* bp = row_ptr + blk32 * 22;
    out_dl = fp16_bits_to_fp32(ldg_u16(bp));
    const uint32_t qh = ldg_u32(bp + 2);
    const uint32_t qs = ldg_u32(bp + 6 + (t4 << 2));
    out_lo = unpack_q5_4(qs & 0x0F0F0F0Fu, (qh >> (t4 << 2)) & 0xFu);
    out_hi = unpack_q5_4((qs >> 4) & 0x0F0F0F0Fu, (qh >> (16 + (t4 << 2))) & 0xFu);
  } else if constexpr (QT == GGML_Q8_0) {
    const uint8_t* bp = row_ptr + blk32 * 34;
    out_dl = fp16_bits_to_fp32(ldg_u16(bp));
    out_lo = ldg_u32(bp + 2 + (t4 << 2));
    out_hi = ldg_u32(bp + 18 + (t4 << 2));
  }
}

// Tensor-Core Prefill MoE Gate||Up+SwiGLU (4 warps = 64 rows/CTA, 4xK-tiled 64-token SMEM B tile!)
template <int32_t QT>
__global__ __launch_bounds__(128)
void k_moe_gate_up_swiglu_mma(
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
    Q8_1Mat xq,
    float* __restrict__ act_f32,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl) {
  const int g = blockIdx.y;
  if (g >= *d_n_unique) return;
  if (blockIdx.x * 64 >= inter) return;

  __shared__ uint32_t s_iq3[(QT == GGML_IQ3_S) ? 512 : 256];
  __shared__ int32_t s_e[64];
  __shared__ int32_t s_tm[64];
  __shared__ int8_t  s_bx[4][64 * 32];
  __shared__ float   s_bd[4][64];

  if constexpr (QT == GGML_IQ3_XXS) {
    s_iq3[threadIdx.x] = __ldg(d_iq3xxs_grid + threadIdx.x);
    s_iq3[threadIdx.x + 128] = __ldg(d_iq3xxs_grid + threadIdx.x + 128);
  } else if constexpr (QT == GGML_IQ3_S) {
    s_iq3[threadIdx.x] = __ldg(d_iq3s_grid + threadIdx.x);
    s_iq3[threadIdx.x + 128] = __ldg(d_iq3s_grid + threadIdx.x + 128);
    s_iq3[threadIdx.x + 256] = __ldg(d_iq3s_grid + threadIdx.x + 256);
    s_iq3[threadIdx.x + 384] = __ldg(d_iq3s_grid + threadIdx.x + 384);
  }

  const int off = grp_off[g];
  const int cnt = grp_cnt[g];
  const int eid = grp_eid[g];
  const uint8_t* g_exp = grp_gate_ptrs ? grp_gate_ptrs[g] : (gate_base + static_cast<size_t>(eid) * gate_exp_bytes);
  const uint8_t* u_exp = grp_up_ptrs   ? grp_up_ptrs[g]   : (up_base   + static_cast<size_t>(eid) * up_exp_bytes);

  const int iq4_lut = (QT == GGML_IQ4_XS) ? static_cast<int>(__ldg(d_kvalues_iq4nl + (threadIdx.x & 15))) : 0;
  const uint32_t* iq3p = (QT == GGML_IQ3_XXS || QT == GGML_IQ3_S) ? s_iq3 : nullptr;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int grp = lane >> 2;  // 0..7
  const int t4 = lane & 3;    // 0..3
  const int r0 = blockIdx.x * 64 + wid * 16 + grp;
  const int r8 = r0 + 8;
  const int r0_safe = (r0 < inter) ? r0 : (inter - 1);
  const int r8_safe = (r8 < inter) ? r8 : (inter - 1);
  const uint8_t* g_row0 = g_exp + static_cast<size_t>(r0_safe) * gate_rb;
  const uint8_t* g_row8 = g_exp + static_cast<size_t>(r8_safe) * gate_rb;
  const uint8_t* u_row0 = u_exp + static_cast<size_t>(r0_safe) * up_rb;
  const uint8_t* u_row8 = u_exp + static_cast<size_t>(r8_safe) * up_rb;

  const int nb32 = hidden >> 5;
  const int load_ti = threadIdx.x >> 2;  // 0..31
  const int load_tj = threadIdx.x & 3;   // 0..3 (8-byte chunks)
  float ex = 0.0f, tl = 0.0f;

  auto run_tiles = [&](auto nt_tag, int rem) {
    constexpr int NT = decltype(nt_tag)::value;
    constexpr int N_LOAD_HALVES = (NT > 4) ? 2 : 1;
    float fg[NT * 4];
    float fu[NT * 4];
    #pragma unroll
    for (int i = 0; i < NT * 4; ++i) { fg[i] = 0.0f; fu[i] = 0.0f; }

    for (int blk0 = 0; blk0 < nb32; blk0 += 4) {
      const int n_sub = (blk0 + 4 <= nb32) ? 4 : (nb32 - blk0);
      #pragma unroll
      for (int h = 0; h < N_LOAD_HALVES; ++h) {
        const int ti = h * 32 + load_ti;
        if (ti < NT * 8) {
          const size_t tm = static_cast<size_t>(s_tm[ti]);
          for (int s = 0; s < n_sub; ++s) {
            const int blk32 = blk0 + s;
            reinterpret_cast<uint2*>(s_bx[s] + (ti << 5))[load_tj] =
                *reinterpret_cast<const uint2*>(xq.q + tm * hidden + (blk32 << 5) + (load_tj << 3));
            if (load_tj == 0) s_bd[s][ti] = __ldg(xq.ds32 + tm * nb32 + blk32).x;
          }
        }
      }
      __syncthreads();

      // Gate projection across n_sub 32-elem sub-blocks (4x fewer barriers + L1 superblock reuse!)
      for (int s = 0; s < n_sub; ++s) {
        const int blk32 = blk0 + s;
        uint32_t a0, a1, a2, a3;
        float dl0, dl8;
        load_mma_a_blk32<QT>(g_row0, blk32, t4, iq4_lut, iq3p, a0, a2, dl0);
        load_mma_a_blk32<QT>(g_row8, blk32, t4, iq4_lut, iq3p, a1, a3, dl8);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
          const int tok_b = (t << 3) + grp;
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_bx[s] + (tok_b << 5) + (t4 << 2));
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_bx[s] + (tok_b << 5) + 16 + (t4 << 2));
          int32_t d0, d1, d2, d3;
          mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
          const float xd0 = s_bd[s][(t << 3) + (t4 << 1)];
          const float xd1 = s_bd[s][(t << 3) + (t4 << 1) + 1];
          fg[4 * t + 0] = fmaf(static_cast<float>(d0), dl0 * xd0, fg[4 * t + 0]);
          fg[4 * t + 1] = fmaf(static_cast<float>(d1), dl0 * xd1, fg[4 * t + 1]);
          fg[4 * t + 2] = fmaf(static_cast<float>(d2), dl8 * xd0, fg[4 * t + 2]);
          fg[4 * t + 3] = fmaf(static_cast<float>(d3), dl8 * xd1, fg[4 * t + 3]);
        }
      }

      // Up projection across n_sub 32-elem sub-blocks
      for (int s = 0; s < n_sub; ++s) {
        const int blk32 = blk0 + s;
        uint32_t a0, a1, a2, a3;
        float dl0, dl8;
        load_mma_a_blk32<QT>(u_row0, blk32, t4, iq4_lut, iq3p, a0, a2, dl0);
        load_mma_a_blk32<QT>(u_row8, blk32, t4, iq4_lut, iq3p, a1, a3, dl8);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
          const int tok_b = (t << 3) + grp;
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_bx[s] + (tok_b << 5) + (t4 << 2));
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_bx[s] + (tok_b << 5) + 16 + (t4 << 2));
          int32_t d0, d1, d2, d3;
          mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
          const float xd0 = s_bd[s][(t << 3) + (t4 << 1)];
          const float xd1 = s_bd[s][(t << 3) + (t4 << 1) + 1];
          fu[4 * t + 0] = fmaf(static_cast<float>(d0), dl0 * xd0, fu[4 * t + 0]);
          fu[4 * t + 1] = fmaf(static_cast<float>(d1), dl0 * xd1, fu[4 * t + 1]);
          fu[4 * t + 2] = fmaf(static_cast<float>(d2), dl8 * xd0, fu[4 * t + 2]);
          fu[4 * t + 3] = fmaf(static_cast<float>(d3), dl8 * xd1, fu[4 * t + 3]);
        }
      }
      __syncthreads();
    }

    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int tok0 = (t << 3) + (t4 << 1);
      const int tok1 = tok0 + 1;
      if (r0 < inter) {
        if (tok0 < rem) act_f32[static_cast<size_t>(s_e[tok0]) * inter + r0] = eval_silu(is_neutr, tbl, fg[4 * t + 0], &ex, &tl) * fu[4 * t + 0];
        if (tok1 < rem) act_f32[static_cast<size_t>(s_e[tok1]) * inter + r0] = eval_silu(is_neutr, tbl, fg[4 * t + 1], &ex, &tl) * fu[4 * t + 1];
      }
      if (r8 < inter) {
        if (tok0 < rem) act_f32[static_cast<size_t>(s_e[tok0]) * inter + r8] = eval_silu(is_neutr, tbl, fg[4 * t + 2], &ex, &tl) * fu[4 * t + 2];
        if (tok1 < rem) act_f32[static_cast<size_t>(s_e[tok1]) * inter + r8] = eval_silu(is_neutr, tbl, fg[4 * t + 3], &ex, &tl) * fu[4 * t + 3];
      }
    }
  };

  for (int base = 0; base < cnt; base += 64) {
    const int rem = min(64, cnt - base);
    if (threadIdx.x < 64) {
      const int idx = (threadIdx.x < rem) ? (base + threadIdx.x) : base;
      const int ev = sorted_entry[off + idx];
      s_e[threadIdx.x] = ev;
      s_tm[threadIdx.x] = ev / K_exp;
    }
    __syncthreads();
    if (rem <= 8)       run_tiles(std::integral_constant<int, 1>{}, rem);
    else if (rem <= 16) run_tiles(std::integral_constant<int, 2>{}, rem);
    else if (rem <= 32) run_tiles(std::integral_constant<int, 4>{}, rem);
    else                run_tiles(std::integral_constant<int, 8>{}, rem);
    if (base + 64 < cnt) __syncthreads();
  }
  if (is_neutr) warp_record_telemetry(ex, tl, d_ex, d_tl, CH_MOE_MLP);
}

// Tensor-Core Prefill MoE Down Projection (IQ4_NL, Q5_0, Q8_0: 4 warps = 64 rows/CTA, 4xK-tiled 64-token B tile!)
template <int32_t QT>
__global__ __launch_bounds__(128, 4)
void k_moe_down_proj_mma(
    const uint8_t* __restrict__ down_base, int32_t down_rb, int64_t down_exp_bytes,
    const uint8_t* const* __restrict__ grp_down_ptrs,
    const int32_t* __restrict__ d_n_unique,
    const int32_t* __restrict__ grp_eid,
    const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ sorted_entry,
    int32_t hidden, int32_t inter,
    Q8_1Mat act_q,
    float* __restrict__ moe_down_tmp) {
  const int g = blockIdx.y;
  if (g >= *d_n_unique) return;
  if (blockIdx.x * 64 >= hidden) return;

  __shared__ int32_t s_em[64];
  __shared__ const uint8_t* s_drow[64];
  __shared__ int8_t  s_bx[4][64 * 32];
  __shared__ float   s_bd[4][64];

  const int cnt = grp_cnt[g];
  if (threadIdx.x < 64) {
    const int eid = grp_eid[g];
    const uint8_t* d_exp = grp_down_ptrs ? grp_down_ptrs[g] : (down_base + static_cast<size_t>(eid) * down_exp_bytes);
    const int r_loc = blockIdx.x * 64 + static_cast<int>(threadIdx.x);
    const int r_safe = (r_loc < hidden) ? r_loc : (hidden - 1);
    s_drow[threadIdx.x] = d_exp + static_cast<size_t>(r_safe) * down_rb;
  }

  const int iq4_lut = (QT == GGML_IQ4_NL) ? static_cast<int>(__ldg(d_kvalues_iq4nl + (threadIdx.x & 15))) : 0;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int grp = lane >> 2;
  const int t4 = lane & 3;
  const int nb32 = inter >> 5;

  auto run_tiles = [&](auto nt_tag, int rem) {
    constexpr int NT = decltype(nt_tag)::value;
    constexpr int N_LOAD_HALVES = (NT > 4) ? 2 : 1;
    float fd[NT * 4];
    #pragma unroll
    for (int i = 0; i < NT * 4; ++i) fd[i] = 0.0f;

    const int row0_idx = wid * 16 + grp;
    for (int blk0 = 0; blk0 < nb32; blk0 += 4) {
      const int n_sub = (blk0 + 4 <= nb32) ? 4 : (nb32 - blk0);
      {
        const int load_ti = threadIdx.x >> 2;
        const int load_tj = threadIdx.x & 3;
        #pragma unroll
        for (int h = 0; h < N_LOAD_HALVES; ++h) {
          const int ti = h * 32 + load_ti;
          if (ti < NT * 8) {
            const size_t em = static_cast<size_t>(s_em[ti]);
            #pragma unroll 1
            for (int s = 0; s < n_sub; ++s) {
              const int blk32 = blk0 + s;
              reinterpret_cast<uint2*>(s_bx[s] + (ti << 5))[load_tj] =
                  *reinterpret_cast<const uint2*>(act_q.q + em * inter + (blk32 << 5) + (load_tj << 3));
              if (load_tj == 0) s_bd[s][ti] = __ldg(act_q.ds32 + em * nb32 + blk32).x;
            }
          }
        }
      }
      __syncthreads();

      #pragma unroll 1
      for (int s = 0; s < n_sub; ++s) {
        const int blk32 = blk0 + s;
        uint32_t a0, a1, a2, a3;
        float dl0, dl8;
        load_mma_a_blk32<QT>(s_drow[row0_idx],     blk32, t4, iq4_lut, nullptr, a0, a2, dl0);
        load_mma_a_blk32<QT>(s_drow[row0_idx + 8], blk32, t4, iq4_lut, nullptr, a1, a3, dl8);
        const int8_t* bx_s = s_bx[s];
        const float* bd_s  = s_bd[s];
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
          const int tok_b = (t << 3) + grp;
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(bx_s + (tok_b << 5) + (t4 << 2));
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(bx_s + (tok_b << 5) + 16 + (t4 << 2));
          int32_t d0, d1, d2, d3;
          mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
          const float xd0 = bd_s[(t << 3) + (t4 << 1)];
          const float xd1 = bd_s[(t << 3) + (t4 << 1) + 1];
          fd[4 * t + 0] = fmaf(static_cast<float>(d0), dl0 * xd0, fd[4 * t + 0]);
          fd[4 * t + 1] = fmaf(static_cast<float>(d1), dl0 * xd1, fd[4 * t + 1]);
          fd[4 * t + 2] = fmaf(static_cast<float>(d2), dl8 * xd0, fd[4 * t + 2]);
          fd[4 * t + 3] = fmaf(static_cast<float>(d3), dl8 * xd1, fd[4 * t + 3]);
        }
      }
      __syncthreads();
    }

    const int r0 = blockIdx.x * 64 + row0_idx;
    const int r8 = r0 + 8;
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int tok0 = (t << 3) + (t4 << 1);
      const int tok1 = tok0 + 1;
      if (r0 < hidden) {
        if (tok0 < rem) moe_down_tmp[static_cast<size_t>(s_em[tok0]) * hidden + r0] = fd[4 * t + 0];
        if (tok1 < rem) moe_down_tmp[static_cast<size_t>(s_em[tok1]) * hidden + r0] = fd[4 * t + 1];
      }
      if (r8 < hidden) {
        if (tok0 < rem) moe_down_tmp[static_cast<size_t>(s_em[tok0]) * hidden + r8] = fd[4 * t + 2];
        if (tok1 < rem) moe_down_tmp[static_cast<size_t>(s_em[tok1]) * hidden + r8] = fd[4 * t + 3];
      }
    }
  };

  for (int base = 0; base < cnt; base += 64) {
    const int rem = min(64, cnt - base);
    if (threadIdx.x < 64) {
      const int off_g = grp_off[g];
      const int idx = (threadIdx.x < rem) ? (base + threadIdx.x) : base;
      s_em[threadIdx.x] = sorted_entry[off_g + idx];
    }
    __syncthreads();
    if (rem <= 8)       run_tiles(std::integral_constant<int, 1>{}, rem);
    else if (rem <= 16) run_tiles(std::integral_constant<int, 2>{}, rem);
    else if (rem <= 32) run_tiles(std::integral_constant<int, 4>{}, rem);
    else                run_tiles(std::integral_constant<int, 8>{}, rem);
    if (base + 64 < cnt) __syncthreads();
  }
}

// High-Throughput Single-CTA-Per-Expert Prefill MoE Down Projection for Q5_0 & IQ4_NL (M >= 16, arbitrary cnt, BM=1/4/8/16!)
template <int32_t QT>
__global__ __launch_bounds__(128, 2)
void k_moe_down_proj_prefill_w4(
    const uint8_t* __restrict__ down_base, int32_t down_rb, int64_t down_exp_bytes,
    const uint8_t* const* __restrict__ grp_down_ptrs,
    const int32_t* __restrict__ d_n_unique,
    const int32_t* __restrict__ grp_eid,
    const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ sorted_entry,
    int32_t hidden, int32_t inter,
    Q8_1Mat act_q,
    float* __restrict__ moe_down_tmp) {
  const int g = blockIdx.y;
  if (g >= *d_n_unique) return;
  if (blockIdx.x * 32 >= hidden) return;
  __shared__ int32_t s_em[16];
  const int off = grp_off[g];
  const int cnt = grp_cnt[g];

  const int iq4_lut = (QT == GGML_IQ4_NL)
                          ? static_cast<int>(__ldg(d_kvalues_iq4nl + (threadIdx.x & 15)))
                          : 0;
  const int sub_id = threadIdx.x >> 2;
  const int lane4 = threadIdx.x & 3;
  const int r = blockIdx.x * 32 + sub_id;
  const int r_safe = (r < hidden) ? r : (hidden - 1);

  const int eid = grp_eid[g];
  const uint8_t* d_exp = grp_down_ptrs ? grp_down_ptrs[g] : (down_base + static_cast<size_t>(eid) * down_exp_bytes);
  const uint8_t* rp = d_exp + static_cast<size_t>(r_safe) * down_rb;

  auto finish = [&](float v, int ent) {
    v += __shfl_down_sync(0xFFFFFFFFu, v, 2, 4);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 1, 4);
    if (lane4 == 0 && r < hidden) moe_down_tmp[static_cast<size_t>(ent) * hidden + r] = v;
  };

  for (int base = 0; base < cnt; base += 16) {
    const int rem = min(16, cnt - base);
    if (threadIdx.x < 16) {
      const int idx = (threadIdx.x < rem) ? (base + threadIdx.x) : base;
      s_em[threadIdx.x] = sorted_entry[off + idx];
    }
    __syncthreads();

    if (rem == 1) {
      float acc[1];
      partial_dp4a_down_w4_indexed<QT, 1, false>(rp, act_q.q, nullptr, act_q.ds32, s_em, inter, lane4, iq4_lut, acc);
      finish(acc[0], s_em[0]);
    } else if (rem <= 4) {
      float acc[4];
      partial_dp4a_down_w4_indexed<QT, 4, false>(rp, act_q.q, nullptr, act_q.ds32, s_em, inter, lane4, iq4_lut, acc);
      #pragma unroll
      for (int t = 0; t < 4; ++t) {
        if (t < rem) finish(acc[t], s_em[t]);
      }
    } else if (rem <= 8) {
      float acc[8];
      partial_dp4a_down_w4_indexed<QT, 8, false>(rp, act_q.q, nullptr, act_q.ds32, s_em, inter, lane4, iq4_lut, acc);
      #pragma unroll
      for (int t = 0; t < 8; ++t) {
        if (t < rem) finish(acc[t], s_em[t]);
      }
    } else {
      float acc[16];
      partial_dp4a_down_w4_indexed<QT, 16, false>(rp, act_q.q, nullptr, act_q.ds32, s_em, inter, lane4, iq4_lut, acc);
      #pragma unroll
      for (int t = 0; t < 16; ++t) {
        if (t < rem) finish(acc[t], s_em[t]);
      }
    }
    if (base + 16 < cnt) __syncthreads();
  }
}

// Single-token (M=1) Sparse MoE Gate||Up+SwiGLU (128 thr = 4 rows/block -> 1,600 blocks = 14.8 blocks/SM!)
// Eliminates 2-wave quantization on high-SM GPUs while using exact same 16-lane half-warp as grouped -> 100% bit-exact!
template <int32_t QT>
__global__ __launch_bounds__(128)
void k_moe_gate_up_swiglu_m1_f32(
    const uint8_t* __restrict__ gate_base, int32_t gate_rb, int64_t gate_exp_bytes,
    const uint8_t* __restrict__ up_base,   int32_t up_rb,   int64_t up_exp_bytes,
    const uint8_t* const* __restrict__ slot_gate_ptrs,
    const uint8_t* const* __restrict__ slot_up_ptrs,
    const int32_t* __restrict__ sel_ids,
    const int32_t* __restrict__ subset_k,
    int32_t inter, int32_t hidden,
    Q8_1Mat xq,
    float* __restrict__ act_f32,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl) {
  const int iq4_lut = (QT == GGML_IQ4_XS || QT == GGML_IQ4_NL)
                          ? static_cast<int>(__ldg(d_kvalues_iq4nl + (threadIdx.x & 15)))
                          : 0;
  const int wid = threadIdx.x >> 5;
  const int lane32 = threadIdx.x & 31;
  const int is_up = (lane32 >> 4) & 1;
  const int lane16 = lane32 & 15;
  const int r = blockIdx.x * 4 + wid;
  if (r >= inter) return;
  const int k = subset_k ? subset_k[blockIdx.y] : static_cast<int>(blockIdx.y);
  const uint8_t* w_exp = is_up
      ? (slot_up_ptrs   ? slot_up_ptrs[k]   : (up_base   + static_cast<size_t>(sel_ids[k]) * up_exp_bytes))
      : (slot_gate_ptrs ? slot_gate_ptrs[k] : (gate_base + static_cast<size_t>(sel_ids[k]) * gate_exp_bytes));
  const int32_t w_rb = is_up ? up_rb : gate_rb;
  const int32_t t0[1] = {0};

  float acc[1];
  partial_dp4a_fast_indexed<QT, 1>(w_exp + static_cast<size_t>(r) * w_rb, xq.q, xq.q_lo, xq.ds32, t0,
                                   hidden, lane16, 16, iq4_lut, nullptr, acc);
  float v = acc[0];
  v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
  v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
  v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
  v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
  const float uv = __shfl_sync(0xFFFFFFFFu, v, 16);
  if (lane32 == 0) {
    float ex = 0.0f, tl = 0.0f;
    act_f32[static_cast<size_t>(k) * inter + r] = eval_silu(is_neutr, tbl, v, &ex, &tl) * uv;
    if (is_neutr) {
      if (ex != 0.0f) atomicAdd(d_ex + CH_MOE_MLP, ex);
      if (tl != 0.0f) atomicAdd(d_tl + CH_MOE_MLP, tl);
    }
  }
}

// Single-token (M=1) Sparse MoE Down Projection (128 thr = 8 half-warps/block, zero SMEM, 900+ GB/s!)
template <int32_t QT>
__global__ __launch_bounds__(128)
void k_moe_down_proj_q8_1_m1(
    const uint8_t* __restrict__ down_base, int32_t down_rb, int64_t down_exp_bytes,
    const uint8_t* const* __restrict__ slot_down_ptrs,
    const int32_t* __restrict__ sel_ids,
    const int32_t* __restrict__ subset_k,
    int32_t hidden, int32_t inter,
    Q8_1Mat act_q,
    float* __restrict__ moe_down_tmp) {
  const int iq4_lut = (QT == GGML_IQ4_NL || QT == GGML_IQ4_XS)
                          ? static_cast<int>(__ldg(d_kvalues_iq4nl + (threadIdx.x & 15)))
                          : 0;
  const int k = subset_k ? subset_k[blockIdx.y] : static_cast<int>(blockIdx.y);
  const int sub_id = threadIdx.x >> 4;
  const int lane16 = threadIdx.x & 15;
  const int r = blockIdx.x * 8 + sub_id;
  if (blockIdx.x * 8 >= hidden) return;
  const int r_safe = (r < hidden) ? r : (hidden - 1);
  const uint8_t* d_exp = slot_down_ptrs ? slot_down_ptrs[k] : (down_base + static_cast<size_t>(sel_ids[k]) * down_exp_bytes);
  const int32_t t0[1] = {k};
  float acc[1];
  partial_dp4a_fast_indexed<QT, 1>(d_exp + static_cast<size_t>(r_safe) * down_rb, act_q.q, act_q.q_lo, act_q.ds32, t0,
                                   inter, lane16, 16, iq4_lut, nullptr, acc);
  float v = acc[0];
  v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
  v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
  v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
  v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
  if (lane16 == 0 && r < hidden) moe_down_tmp[static_cast<size_t>(k) * hidden + r] = v;
}

// Fast Parallel GPU Tiled/Untiled MoE Grouping Kernel
// max_tile > 0 (e.g. 8 for M <= 8 decode/verify): splits hot experts into tiles of max_tile.
// max_tile <= 0 (prefill M >= 16): 1 group per unique expert (0 multi-CTA weight re-reads!).
// Wave 7G: 32-CTA Parallel Lock-Free MoE Grouping (cuts 1-CU 13.42 ms -> ~1.5 ms @ M=8192, 100% deterministic!)
static constexpr int kMoeGrpParts = 32;

__global__ __launch_bounds__(256)
void k_moe_group_hist_p1(
    const int32_t* __restrict__ sel_ids, int32_t total_entries, int32_t n_experts,
    int32_t* __restrict__ part_cnt) {
  __shared__ int32_t s_cnt[512];
  const int tid = threadIdx.x;
  const int p = static_cast<int>(blockIdx.x);
  const int chunk = (total_entries + kMoeGrpParts - 1) / kMoeGrpParts;
  const int i0 = p * chunk;
  const int i1 = min(i0 + chunk, total_entries);
  for (int e = tid; e < n_experts; e += 256) s_cnt[e] = 0;
  __syncthreads();
  for (int i = i0 + tid; i < i1; i += 256) {
    const int e = sel_ids[i];
    if (e >= 0 && e < n_experts) atomicAdd(&s_cnt[e], 1);
  }
  __syncthreads();
  int32_t* dst = part_cnt + static_cast<size_t>(p) * n_experts;
  for (int e = tid; e < n_experts; e += 256) dst[e] = s_cnt[e];
}

__global__ __launch_bounds__(256)
void k_moe_group_prefix_p2(
    int32_t* __restrict__ part_cnt, int32_t n_experts, int32_t max_tile,
    int32_t* __restrict__ out_n_unique,
    int32_t* __restrict__ grp_eid,
    int32_t* __restrict__ grp_off,
    int32_t* __restrict__ grp_cnt) {
  __shared__ int32_t s_cnt[512];
  __shared__ int32_t s_off[512];
  __shared__ int32_t s_toff[512];
  __shared__ int32_t s_w_cnt[16];
  __shared__ int32_t s_w_tiles[16];
  __shared__ int32_t s_geid[1024];
  __shared__ int32_t s_goff[1024];
  __shared__ int32_t s_gcnt[1024];
  __shared__ uint32_t s_key[1024];
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  // Pass 1: sum across 32 partitions per expert + compute exclusive per-partition offsets!
  for (int half = 0; half < 2; ++half) {
    const int e = half * 256 + tid;
    int sum = 0;
    if (e < n_experts) {
      #pragma unroll 4
      for (int p = 0; p < kMoeGrpParts; ++p) {
        const int v = part_cnt[p * n_experts + e];
        part_cnt[p * n_experts + e] = sum;
        sum += v;
      }
    }
    s_cnt[e] = sum;
  }
  __syncthreads();
  // Pass 2: prefix sum over experts
  for (int half = 0; half < 2; ++half) {
    const int e = half * 256 + tid;
    int c = (e < n_experts) ? s_cnt[e] : 0;
    int nt = (c > 0) ? ((max_tile > 0) ? ((c + max_tile - 1) / max_tile) : 1) : 0;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int oc = __shfl_up_sync(0xFFFFFFFFu, c, off);
      const int ot = __shfl_up_sync(0xFFFFFFFFu, nt, off);
      if (lane >= off) { c += oc; nt += ot; }
    }
    if (lane == 31) {
      const int w_idx = half * 8 + wid;
      s_w_cnt[w_idx] = c;
      s_w_tiles[w_idx] = nt;
    }
    s_off[e] = c;
    s_toff[e] = nt;
  }
  __syncthreads();
  if (tid < 16) {
    int wc = s_w_cnt[tid], wt = s_w_tiles[tid];
    #pragma unroll
    for (int off = 1; off < 16; off <<= 1) {
      const int oc = __shfl_up_sync(0xFFFFu, wc, off);
      const int ot = __shfl_up_sync(0xFFFFu, wt, off);
      if (tid >= off) { wc += oc; wt += ot; }
    }
    s_w_cnt[tid] = wc;
    s_w_tiles[tid] = wt;
  }
  __syncthreads();
  const int n_tiles = s_w_tiles[15];
  if (tid == 0) *out_n_unique = n_tiles;
  const bool do_sort = (n_tiles > 1 && n_tiles <= 1024);
  for (int half = 0; half < 2; ++half) {
    const int e = half * 256 + tid;
    if (e < n_experts) {
      const int w_idx = half * 8 + wid;
      const int base_c = (w_idx > 0) ? s_w_cnt[w_idx - 1] : 0;
      const int base_t = (w_idx > 0) ? s_w_tiles[w_idx - 1] : 0;
      const int c = s_cnt[e];
      const int off_e = base_c + s_off[e] - c;
      const int nt = (c > 0) ? ((max_tile > 0) ? ((c + max_tile - 1) / max_tile) : 1) : 0;
      const int t0 = base_t + s_toff[e] - nt;
      for (int t = 0; t < nt; ++t) {
        const int g = t0 + t;
        const int sub_off = (max_tile > 0) ? (t * max_tile) : 0;
        const int sub_cnt = (max_tile > 0) ? min(max_tile, c - sub_off) : c;
        if (do_sort) {
          s_geid[g] = e;
          s_goff[g] = off_e + sub_off;
          s_gcnt[g] = sub_cnt;
          s_key[g]  = (static_cast<uint32_t>(sub_cnt) << 10) | static_cast<uint32_t>(1023 - g);
        } else {
          grp_eid[g] = e;
          grp_off[g] = off_e + sub_off;
          grp_cnt[g] = sub_cnt;
        }
      }
      // Bake global expert offset into each partition starting offset!
      #pragma unroll 4
      for (int p = 0; p < kMoeGrpParts; ++p) {
        part_cnt[p * n_experts + e] += off_e;
      }
    }
  }
  if (do_sort) {
    // W9-P2: In-LDS bitonic sort of up to 1024 tiles descending by cnt so heaviest experts launch first!
    int pow2 = 1;
    while (pow2 < n_tiles) pow2 <<= 1;
    for (int idx = n_tiles + tid; idx < pow2; idx += 256) s_key[idx] = 0u;
    __syncthreads();
    const int half_n = pow2 >> 1;
    for (int k = 2; k <= pow2; k <<= 1) {
      for (int j = k >> 1; j > 0; j >>= 1) {
        const int mask = j - 1;
        for (int p = tid; p < half_n; p += 256) {
          const int i = ((p & ~mask) << 1) | (p & mask);
          const int ixj = i | j;
          const uint32_t a = s_key[i];
          const uint32_t b = s_key[ixj];
          const bool desc = ((i & k) == 0);
          if (desc ? (a < b) : (a > b)) {
            s_key[i] = b;
            s_key[ixj] = a;
          }
        }
        __syncthreads();
      }
    }
    for (int g = tid; g < n_tiles; g += 256) {
      const int orig = 1023 - static_cast<int>(s_key[g] & 1023u);
      grp_eid[g] = s_geid[orig];
      grp_off[g] = s_goff[orig];
      grp_cnt[g] = s_gcnt[orig];
    }
  }
}

__global__ __launch_bounds__(256)
void k_moe_group_scatter_p3(
    const int32_t* __restrict__ sel_ids, int32_t total_entries, int32_t n_experts,
    const int32_t* __restrict__ part_off,
    int32_t* __restrict__ sorted_entry) {
  __shared__ int32_t s_cur[512];
  const int tid = threadIdx.x;
  const int p = static_cast<int>(blockIdx.x);
  const int chunk = (total_entries + kMoeGrpParts - 1) / kMoeGrpParts;
  const int i0 = p * chunk;
  const int i1 = min(i0 + chunk, total_entries);
  const int32_t* src_off = part_off + static_cast<size_t>(p) * n_experts;
  for (int e = tid; e < n_experts; e += 256) s_cur[e] = src_off[e];
  __syncthreads();
  for (int i = i0 + tid; i < i1; i += 256) {
    const int e = sel_ids[i];
    if (e >= 0 && e < n_experts) {
      const int pos = atomicAdd(&s_cur[e], 1);
      sorted_entry[pos] = i;
    }
  }
}

__global__ __launch_bounds__(256)
void k_moe_group_entries(
    const int32_t* __restrict__ sel_ids,
    int32_t total_entries, int32_t n_experts,
    int32_t* __restrict__ out_n_unique,
    int32_t* __restrict__ grp_eid,
    int32_t* __restrict__ grp_off,
    int32_t* __restrict__ grp_cnt,
    int32_t* __restrict__ sorted_entry,
    int32_t max_tile = 8) {
  __shared__ int32_t s_cnt[512];
  __shared__ int32_t s_off[512];
  __shared__ int32_t s_toff[512];
  __shared__ int32_t s_toff1[512];
  __shared__ int32_t s_toff2[512];
  __shared__ int32_t s_w_cnt[16];
  __shared__ int32_t s_w_tiles[16];
  __shared__ int32_t s_w_t1[16];
  __shared__ int32_t s_w_t2[16];
  const int tid = threadIdx.x;
  const int wid = tid >> 5, lane = tid & 31;
  const bool bucket_desc = (max_tile > 0 && total_entries <= 512);

  for (int e = tid; e < n_experts; e += 256) s_cnt[e] = 0;
  __syncthreads();
  for (int i = tid; i < total_entries; i += 256) {
    const int e = sel_ids[i];
    if (e >= 0 && e < n_experts) atomicAdd(&s_cnt[e], 1);
  }
  __syncthreads();

  // Parallel 2-pass prefix sum across 512 experts (counts + heavy-first bucketed tile offsets!)
  for (int half = 0; half < 2; ++half) {
    const int e = half * 256 + tid;
    int c = (e < n_experts) ? s_cnt[e] : 0;
    int nt = (c > 0) ? ((max_tile > 0) ? ((c + max_tile - 1) / max_tile) : 1) : 0;
    int nt0 = bucket_desc ? ((c >= 5) ? nt : 0) : nt;
    int nt1 = bucket_desc ? ((c >= 2 && c <= 4) ? nt : 0) : 0;
    int nt2 = bucket_desc ? ((c == 1) ? nt : 0) : 0;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int oc  = __shfl_up_sync(0xFFFFFFFFu, c, off);
      const int ot0 = __shfl_up_sync(0xFFFFFFFFu, nt0, off);
      const int ot1 = __shfl_up_sync(0xFFFFFFFFu, nt1, off);
      const int ot2 = __shfl_up_sync(0xFFFFFFFFu, nt2, off);
      if (lane >= off) { c += oc; nt0 += ot0; nt1 += ot1; nt2 += ot2; }
    }
    if (lane == 31) {
      const int w_idx = half * 8 + wid;
      s_w_cnt[w_idx] = c;
      s_w_tiles[w_idx] = nt0;
      s_w_t1[w_idx] = nt1;
      s_w_t2[w_idx] = nt2;
    }
    s_off[e] = c;
    s_toff[e] = nt0;
    if (bucket_desc) {
      s_toff1[e] = nt1;
      s_toff2[e] = nt2;
    }
  }
  __syncthreads();
  if (tid < 16) {
    int wc = s_w_cnt[tid], wt0 = s_w_tiles[tid], wt1 = s_w_t1[tid], wt2 = s_w_t2[tid];
    #pragma unroll
    for (int off = 1; off < 16; off <<= 1) {
      const int oc  = __shfl_up_sync(0xFFFFu, wc, off);
      const int ot0 = __shfl_up_sync(0xFFFFu, wt0, off);
      const int ot1 = __shfl_up_sync(0xFFFFu, wt1, off);
      const int ot2 = __shfl_up_sync(0xFFFFu, wt2, off);
      if (tid >= off) { wc += oc; wt0 += ot0; wt1 += ot1; wt2 += ot2; }
    }
    s_w_cnt[tid] = wc;
    s_w_tiles[tid] = wt0;
    s_w_t1[tid] = wt1;
    s_w_t2[tid] = wt2;
  }
  __syncthreads();
  const int tot_t0 = s_w_tiles[15];
  const int tot_t1 = bucket_desc ? s_w_t1[15] : 0;
  const int tot_t2 = bucket_desc ? s_w_t2[15] : 0;
  if (tid == 0) *out_n_unique = tot_t0 + tot_t1 + tot_t2;
  for (int half = 0; half < 2; ++half) {
    const int e = half * 256 + tid;
    if (e < n_experts) {
      const int w_idx = half * 8 + wid;
      const int base_c  = (w_idx > 0) ? s_w_cnt[w_idx - 1] : 0;
      const int base_t0 = (w_idx > 0) ? s_w_tiles[w_idx - 1] : 0;
      const int c = s_cnt[e];
      const int nt = (c > 0) ? ((max_tile > 0) ? ((c + max_tile - 1) / max_tile) : 1) : 0;
      const int exc_c = base_c + s_off[e] - c;
      int exc_t = 0;
      if (!bucket_desc || c >= 5) {
        exc_t = base_t0 + s_toff[e] - nt;
      } else if (c >= 2) {
        const int base_t1 = (w_idx > 0) ? s_w_t1[w_idx - 1] : 0;
        exc_t = tot_t0 + base_t1 + s_toff1[e] - nt;
      } else if (c == 1) {
        const int base_t2 = (w_idx > 0) ? s_w_t2[w_idx - 1] : 0;
        exc_t = tot_t0 + tot_t1 + base_t2 + s_toff2[e] - nt;
      }
      s_off[e] = exc_c;
      if (max_tile > 0 && nt > 0) {
        // Balanced tiling (e.g. 35 -> 18+17 instead of 32+3): guarantees every tile of a split
        // hot expert stays above f16_min_cnt (100% bit-exact determinism across atomicAdd scatter!)
        // and eliminates tiny tail-wave CTAs.
        const int base_t = c / nt;
        const int rem_t  = c - base_t * nt;
        int cur_off = exc_c;
        for (int t = 0; t < nt; ++t) {
          const int tc = base_t + ((t < rem_t) ? 1 : 0);
          grp_eid[exc_t + t] = e;
          grp_off[exc_t + t] = cur_off;
          grp_cnt[exc_t + t] = tc;
          cur_off += tc;
        }
      } else if (c > 0) {
        grp_eid[exc_t] = e;
        grp_off[exc_t] = exc_c;
        grp_cnt[exc_t] = c;
      }
    }
  }
  __syncthreads();
  const int valid_entries = s_w_cnt[15];
  for (int i = tid; i < total_entries; i += 256) {
    const int e = sel_ids[i];
    if (e >= 0 && e < n_experts) {
      const int pos = atomicAdd(&s_off[e], 1);
      sorted_entry[pos] = i;
    }
  }
  for (int i = valid_entries + tid; i < total_entries; i += 256) {
    sorted_entry[i] = -1;
  }
}

// Quantize only the active `n_entries` rows (via sorted_entry if non-null) of FP32 moe_act -> Q8_1 / Q8x2!
__global__ __launch_bounds__(256)
void k_quant_q8_1_entries(
    const float* __restrict__ src, Q8_1Mat dst,
    const int32_t* __restrict__ sorted_entry,
    int32_t cols, int32_t n_entries) {
  const int idx = blockIdx.y;
  if (idx >= n_entries) return;
  const int ent = sorted_entry ? sorted_entry[idx] : idx;
  if (ent < 0) return;
  const int tid = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
  const int b32 = tid >> 5;
  const int lane = tid & 31;
  const int nb32 = cols >> 5;
  if (b32 >= nb32) return;
  const size_t row_off = static_cast<size_t>(ent) * cols + (b32 << 5);
  quant32_warp(src[row_off + lane], lane, dst.q + row_off,
               dst.q_lo ? (dst.q_lo + row_off) : nullptr,
               dst.ds32 + static_cast<size_t>(ent) * nb32 + b32);
}

// Wave-10 v8 ULTRA-FAST 128-Thread (BM=1/4/8, shared s_e/s_tm, arbitrary cnt loop!) Grouped MoE Gate||Up+SwiGLU!
// Exact same 16-lane half-warp reduction order as M=1 -> 100.000% bit-exact MTP verify & prefill!
template <int32_t QT>
__global__ __launch_bounds__(128, 2)
void k_moe_gate_up_swiglu_grouped_f32(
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
    Q8_1Mat xq,
    float* __restrict__ act_f32,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl) {
  const int g = blockIdx.y;
  if (g >= *d_n_unique) return;
  if (blockIdx.x * 4 >= inter) return;

  __shared__ int32_t s_e[8];
  __shared__ int32_t s_tm[8];
  const int off = grp_off[g];
  const int cnt = grp_cnt[g];

  const int iq4_lut = (QT == GGML_IQ4_XS || QT == GGML_IQ4_NL)
                          ? static_cast<int>(__ldg(d_kvalues_iq4nl + (threadIdx.x & 15)))
                          : 0;
  const int wid = threadIdx.x >> 5;
  const int lane32 = threadIdx.x & 31;
  const int is_up = (lane32 >> 4) & 1;
  const int lane16 = lane32 & 15;
  const int r = blockIdx.x * 4 + wid;
  const int r_safe = (r < inter) ? r : (inter - 1);

  const int eid = grp_eid[g];
  const uint8_t* w_exp = is_up
      ? (grp_up_ptrs   ? grp_up_ptrs[g]   : (up_base   + static_cast<size_t>(eid) * up_exp_bytes))
      : (grp_gate_ptrs ? grp_gate_ptrs[g] : (gate_base + static_cast<size_t>(eid) * gate_exp_bytes));
  const int32_t w_rb = is_up ? up_rb : gate_rb;
  const uint8_t* rp = w_exp + static_cast<size_t>(r_safe) * w_rb;

  __shared__ float s_gv[4][8];
  __shared__ float s_uv[4][8];
  __shared__ float s_ex[4];
  __shared__ float s_tl[4];
  if (lane32 == 0) {
    s_ex[wid] = 0.0f;
    s_tl[wid] = 0.0f;
  }
  auto store_pair = [&](float v, int t) {
    v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
    const float uv = __shfl_sync(0xFFFFFFFFu, v, 16);
    if (lane32 == 0) {
      s_gv[wid][t] = v;
      s_uv[wid][t] = uv;
    }
  };

  for (int base = 0; base < cnt; base += 8) {
    const int rem = min(8, cnt - base);
    if (threadIdx.x < 8) {
      const int idx = (threadIdx.x < rem) ? (base + threadIdx.x) : base;
      const int ev = sorted_entry[off + idx];
      s_e[threadIdx.x] = ev;
      s_tm[threadIdx.x] = ev / K_exp;
    }
    __syncthreads();

    if (rem == 1) {
      float acc[1];
      partial_dp4a_fast_indexed<QT, 1>(rp, xq.q, xq.q_lo, xq.ds32, s_tm, hidden, lane16, 16, iq4_lut, nullptr, acc);
      store_pair(acc[0], 0);
    } else if (rem <= 4) {
      float acc[4];
      partial_dp4a_fast_indexed<QT, 4>(rp, xq.q, xq.q_lo, xq.ds32, s_tm, hidden, lane16, 16, iq4_lut, nullptr, acc);
      #pragma unroll
      for (int t = 0; t < 4; ++t) {
        if (t < rem) store_pair(acc[t], t);
      }
    } else {
      float acc[8];
      partial_dp4a_fast_indexed<QT, 8>(rp, xq.q, xq.q_lo, xq.ds32, s_tm, hidden, lane16, 16, iq4_lut, nullptr, acc);
      #pragma unroll
      for (int t = 0; t < 8; ++t) {
        if (t < rem) store_pair(acc[t], t);
      }
    }
    if (lane32 == 0 && r < inter) {
      float ex_l = s_ex[wid], tl_l = s_tl[wid];
      #pragma unroll 1
      for (int t = 0; t < rem; ++t) {
        act_f32[static_cast<size_t>(s_e[t]) * inter + r] =
            eval_silu(is_neutr, tbl, s_gv[wid][t], &ex_l, &tl_l) * s_uv[wid][t];
      }
      s_ex[wid] = ex_l;
      s_tl[wid] = tl_l;
    }
    if (base + 8 < cnt) __syncthreads();
  }
  if (lane32 == 0 && is_neutr) {
    const float ex = s_ex[wid], tl = s_tl[wid];
    if (ex != 0.0f) atomicAdd(d_ex + CH_MOE_MLP, ex);
    if (tl != 0.0f) atomicAdd(d_tl + CH_MOE_MLP, tl);
  }
}

// Grouped Multi-Token MoE Down Projection (128 thr = 8 half-warps/block, BM=1/4/8, arbitrary cnt loop!)
template <int32_t QT>
__global__ __launch_bounds__(128, 2)
void k_moe_down_proj_grouped_q8_1(
    const uint8_t* __restrict__ down_base, int32_t down_rb, int64_t down_exp_bytes,
    const uint8_t* const* __restrict__ grp_down_ptrs,
    const int32_t* __restrict__ d_n_unique,
    const int32_t* __restrict__ grp_eid,
    const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ sorted_entry,
    int32_t hidden, int32_t inter,
    Q8_1Mat act_q,
    float* __restrict__ moe_down_tmp) {
  const int g = blockIdx.y;
  if (g >= *d_n_unique) return;
  if (blockIdx.x * 8 >= hidden) return;
  __shared__ int32_t s_em[8];
  const int off = grp_off[g];
  const int cnt = grp_cnt[g];

  const int iq4_lut = (QT == GGML_IQ4_NL || QT == GGML_IQ4_XS)
                          ? static_cast<int>(__ldg(d_kvalues_iq4nl + (threadIdx.x & 15)))
                          : 0;
  const int sub_id = threadIdx.x >> 4;
  const int lane16 = threadIdx.x & 15;
  const int r = blockIdx.x * 8 + sub_id;
  const int r_safe = (r < hidden) ? r : (hidden - 1);

  const int eid = grp_eid[g];
  const uint8_t* d_exp = grp_down_ptrs ? grp_down_ptrs[g] : (down_base + static_cast<size_t>(eid) * down_exp_bytes);
  const uint8_t* rp = d_exp + static_cast<size_t>(r_safe) * down_rb;

  auto finish = [&](float v, int ent) {
    v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
    if (lane16 == 0 && r < hidden) moe_down_tmp[static_cast<size_t>(ent) * hidden + r] = v;
  };

  for (int base = 0; base < cnt; base += 8) {
    const int rem = min(8, cnt - base);
    if (threadIdx.x < 8) {
      const int idx = (threadIdx.x < rem) ? (base + threadIdx.x) : base;
      s_em[threadIdx.x] = sorted_entry[off + idx];
    }
    __syncthreads();

    if (rem == 1) {
      float acc[1];
      partial_dp4a_fast_indexed<QT, 1>(rp, act_q.q, act_q.q_lo, act_q.ds32, s_em, inter, lane16, 16, iq4_lut, nullptr, acc);
      finish(acc[0], s_em[0]);
    } else if (rem <= 4) {
      float acc[4];
      partial_dp4a_fast_indexed<QT, 4>(rp, act_q.q, act_q.q_lo, act_q.ds32, s_em, inter, lane16, 16, iq4_lut, nullptr, acc);
      #pragma unroll
      for (int t = 0; t < 4; ++t) {
        if (t < rem) finish(acc[t], s_em[t]);
      }
    } else {
      float acc[8];
      partial_dp4a_fast_indexed<QT, 8>(rp, act_q.q, act_q.q_lo, act_q.ds32, s_em, inter, lane16, 16, iq4_lut, nullptr, acc);
      #pragma unroll
      for (int t = 0; t < 8; ++t) {
        if (t < rem) finish(acc[t], s_em[t]);
      }
    }
    if (base + 8 < cnt) __syncthreads();
  }
}

// Wave-10 v8 16-lane half-warp NO-SMEM Q6_K Shared Expert Gate||Up+SwiGLU + Fused shexp_gate_scalar block!
template <int BM>
__global__ __launch_bounds__(128, (BM <= 1) ? 8 : 4)
void k_shexp_gu_hw16_q6k(
    const uint8_t* __restrict__ gate_ptr, int32_t gate_rb,
    const uint8_t* __restrict__ up_ptr,   int32_t up_rb,
    int32_t inter, int32_t hidden,
    Q8_1Mat xq, int32_t m_off, int32_t m_cnt,
    float* __restrict__ out_f32,
    const float* __restrict__ shexp_gate_w,
    const float* __restrict__ x_f32,
    float* __restrict__ shexp_gate_s,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl) {
  const int gate_blocks = (inter + 3) >> 2;
  if (blockIdx.x == gate_blocks) {
    if (!shexp_gate_w || !x_f32 || !shexp_gate_s) return;
    const int h4 = hidden >> 2;
    const float4* w4 = reinterpret_cast<const float4*>(shexp_gate_w);
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __shared__ float smem[4];
    for (int m = 0; m < m_cnt; ++m) {
      const float4* x4 = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(m_off + m) * hidden);
      float dot = 0.0f;
      for (int i = threadIdx.x; i < h4; i += 128) {
        const float4 wv = __ldg(w4 + i), xv = __ldg(x4 + i);
        dot = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, dot))));
      }
      dot = warp_reduce_sum(dot);
      if (lane == 0) smem[wid] = dot;
      __syncthreads();
      if (threadIdx.x == 0) {
        const float tot = smem[0] + smem[1] + smem[2] + smem[3];
        float ex = 0.0f, tl = 0.0f;
        shexp_gate_s[m_off + m] = eval_sigmoid(is_neutr, tbl, tot, &ex, &tl);
        if (is_neutr) {
          if (ex != 0.0f) atomicAdd(d_ex + CH_MOE_MLP, ex);
          if (tl != 0.0f) atomicAdd(d_tl + CH_MOE_MLP, tl);
        }
      }
      __syncthreads();
    }
    return;
  }
  const int wid = threadIdx.x >> 5;
  const int lane32 = threadIdx.x & 31;
  const int is_up = (lane32 >> 4) & 1;
  const int lane16 = lane32 & 15;
  const int r = blockIdx.x * 4 + wid;
  if (r >= inter) return;
  const uint8_t* rp = is_up ? (up_ptr + static_cast<size_t>(r) * up_rb)
                            : (gate_ptr + static_cast<size_t>(r) * gate_rb);
  const int32_t nb32 = hidden >> 5;
  float acc[BM];
  partial_dp4a_q8_1_row_bm<GGML_Q6_K, BM>(
      rp, xq.q + static_cast<size_t>(m_off) * hidden,
      xq.q_lo ? (xq.q_lo + static_cast<size_t>(m_off) * hidden) : nullptr,
      xq.ds32 + static_cast<size_t>(m_off) * nb32,
      hidden, hidden, lane16, 16, acc);
  __shared__ float s_gv[4][BM];
  __shared__ float s_uv[4][BM];
  #pragma unroll
  for (int m = 0; m < BM; ++m) {
    float v = acc[m];
    v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
    const float uv = __shfl_sync(0xFFFFFFFFu, v, 16);
    if (lane32 == 0) {
      s_gv[wid][m] = v;
      s_uv[wid][m] = uv;
    }
  }
  if (lane32 == 0) {
    float ex = 0.0f, tl = 0.0f;
    const int lim = min(BM, m_cnt);
    #pragma unroll 1
    for (int m = 0; m < lim; ++m) {
      out_f32[static_cast<size_t>(m_off + m) * inter + r] =
          eval_silu(is_neutr, tbl, s_gv[wid][m], &ex, &tl) * s_uv[wid][m];
    }
    if (is_neutr) {
      if (ex != 0.0f) atomicAdd(d_ex + CH_MOE_MLP, ex);
      if (tl != 0.0f) atomicAdd(d_tl + CH_MOE_MLP, tl);
    }
  }
}


}  // namespace strata
#endif  // STRATA_GPU
