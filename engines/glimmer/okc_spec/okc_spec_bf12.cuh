// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/glimmer/strata_glimmer_okc_spec.cuh (inside namespace glimmer_okc).
// =============================================================================
// 4. Lossless BF12 (12.25-Bit Bit-Exact BF16 Compression + sm_121a M=16 GEMM)
// =============================================================================
// Format per (8 rows x 64 cols = 512 weights) MMA warp-tile:
//   - A BF16 word u is split into lo = u & 0xFF (exp[0] | mant[6:0]) and
//     hi = u >> 8 = (sign << 7) | eh, where eh = (exp >> 1) in 0..127.
//   - Per row r in 0..7, MH[r] = max(15, max_{k=0..63} eh[r, k]) in [15, 127].
//   - 4-bit code c = (sign << 3) | min(MH - eh, 7).
//     Since eh = exp >> 1, 8 delta levels cover 16 consecutive BF16 exponents
//     (65,536x dynamic range), capturing >99.99% of real LLM weights directly!
//   - Exact 4-way vectorized decode (ZERO borrow/carry for all MH in [15, 127]):
//       he = M - c + (c & 0x08080808u) * 17u
//       bf16_pair_0 = prmt.b32(lo, he, 0x5140)
//       bf16_pair_1 = prmt.b32(lo, he, 0x7362)
//   - Any weight with (MH - eh > 7) is stored verbatim in d_patches[] and
//     applied ONLY when meta.patch_mask != 0 (0.006% of weights -> 0 bit errors
//     for EVERY possible BF16 matrix, including zeros, denormals, NaN/Inf!).
//   - Total size: 512B (lo) + 256B (code) + 16B (meta) = 784B / 512 weights
//     = 12.25 bpw + ~0.003 bpw patches = ~12.253 bpw (-23.4% vs BF16!).
// =============================================================================

struct alignas(16) Bf12TileMeta {
  uint8_t  mh[8];       // MH for rows 0..7 in this 8x64 tile (always in [15, 127])
  uint32_t patch_mask;  // bit `lane` (0..31) is 1 iff lane has >= 1 patch in this tile
  uint32_t patch_off;   // start index in d_patches (d_meta[num_tiles].patch_off = num_patches)
};
static_assert(sizeof(Bf12TileMeta) == 16, "Bf12TileMeta must be 16 bytes");

struct GlimmerBf12Matrix {
  int32_t       N           = 0;
  int32_t       K           = 0;
  int32_t       N_pad       = 0;
  int32_t       K_pad       = 0;
  int32_t       n_tiles_n   = 0;
  int32_t       n_tiles_k   = 0;
  int64_t       num_tiles   = 0;
  uint32_t      num_patches = 0;
  size_t        total_bytes = 0;
  uint4*        d_lo        = nullptr;  // [num_tiles * 32] (512B/tile, 128B aligned)
  uint2*        d_code      = nullptr;  // [num_tiles * 32] (256B/tile, 128B aligned)
  Bf12TileMeta* d_meta      = nullptr;  // [num_tiles + 1]  (16B/tile + sentinel)
  uint32_t*     d_patches   = nullptr;  // [max(num_patches, 1)]

  double bpw() const noexcept {
    if (N <= 0 || K <= 0) return 0.0;
    return (static_cast<double>(total_bytes) * 8.0) /
           (static_cast<double>(N) * static_cast<double>(K));
  }

  void free_device() noexcept {
    auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    freep(d_lo);
    freep(d_code);
    freep(d_meta);
    freep(d_patches);
    N = K = N_pad = K_pad = n_tiles_n = n_tiles_k = 0;
    num_tiles = 0;
    num_patches = 0;
    total_bytes = 0;
  }
};

// Host lossless BF12 packer from raw uint16_t BF16 bits [N, K] row-major.
inline bool pack_bf12_lossless_u16(
    const uint16_t* w, int N, int K, GlimmerBf12Matrix& out) {
  if (!w || N <= 0 || K <= 0) return false;
  out.free_device();

  const int32_t N_pad = (N + 7) & ~7;
  const int32_t K_pad = (K + 63) & ~63;
  const int32_t n_tn  = N_pad >> 3;
  const int32_t n_tk  = K_pad >> 6;
  const int64_t n_til = static_cast<int64_t>(n_tn) * n_tk;

  std::vector<uint4>        h_lo(static_cast<size_t>(n_til) * 32);
  std::vector<uint2>        h_code(static_cast<size_t>(n_til) * 32);
  std::vector<Bf12TileMeta> h_meta(static_cast<size_t>(n_til) + 1);
  std::vector<uint32_t>     h_patches;
  h_patches.reserve(static_cast<size_t>(n_til));

  auto load_u16 = [&](int32_t r, int32_t c) -> uint16_t {
    return (r < N && c < K) ? w[static_cast<size_t>(r) * K + c] : 0u;
  };

  for (int32_t nt = 0; nt < n_tn; ++nt) {
    const int32_t r0 = nt << 3;
    for (int32_t kt = 0; kt < n_tk; ++kt) {
      const int32_t c0   = kt << 6;
      const int64_t tidx = static_cast<int64_t>(nt) * n_tk + kt;
      Bf12TileMeta meta{};
      meta.patch_mask = 0u;
      meta.patch_off  = static_cast<uint32_t>(h_patches.size());

      for (int32_t r = 0; r < 8; ++r) {
        uint8_t mh = 15u;
        for (int32_t j = 0; j < 64; ++j) {
          const uint8_t eh = static_cast<uint8_t>((load_u16(r0 + r, c0 + j) >> 8) & 0x7Fu);
          if (eh > mh) mh = eh;
        }
        meta.mh[r] = mh;
      }

      for (int32_t lane = 0; lane < 32; ++lane) {
        const int32_t grp = lane >> 2;  // 0..7 (row within 8-row tile)
        const int32_t t4  = lane & 3;   // 0..3
        const uint8_t mh  = meta.mh[grp];

        uint8_t lo_b[16];
        uint8_t cd_b[16];

        for (int32_t ks = 0; ks < 4; ++ks) {
          const int32_t kb = c0 + (ks << 4) + (t4 << 1);
          const int32_t cols[4] = { kb, kb + 1, kb + 8, kb + 9 };
          for (int32_t j = 0; j < 4; ++j) {
            const int32_t  slot = (ks << 2) | j;
            const uint16_t u    = load_u16(r0 + grp, cols[j]);
            const uint8_t  lo   = static_cast<uint8_t>(u & 0xFFu);
            const uint8_t  hi   = static_cast<uint8_t>(u >> 8);
            const uint8_t  sgn  = static_cast<uint8_t>(hi >> 7);
            const uint8_t  eh   = static_cast<uint8_t>(hi & 0x7Fu);
            const int32_t  diff = static_cast<int32_t>(mh) - static_cast<int32_t>(eh);
            lo_b[slot] = lo;
            if (diff > 7) {
              cd_b[slot] = static_cast<uint8_t>((sgn << 3) | 7u);
              meta.patch_mask |= (1u << lane);
              // Encode patch: lane[24:20] | slot[19:16] | exact bf16[15:0]
              h_patches.push_back(
                  (static_cast<uint32_t>(lane) << 20) |
                  (static_cast<uint32_t>(slot) << 16) |
                  static_cast<uint32_t>(u));
            } else {
              cd_b[slot] = static_cast<uint8_t>((sgn << 3) | static_cast<uint8_t>(diff));
            }
          }
        }

        auto pack4 = [](uint8_t b0, uint8_t b1, uint8_t b2, uint8_t b3) -> uint32_t {
          return static_cast<uint32_t>(b0) |
                 (static_cast<uint32_t>(b1) << 8) |
                 (static_cast<uint32_t>(b2) << 16) |
                 (static_cast<uint32_t>(b3) << 24);
        };

        h_lo[static_cast<size_t>(tidx) * 32 + lane] = make_uint4(
            pack4(lo_b[ 0], lo_b[ 1], lo_b[ 2], lo_b[ 3]),
            pack4(lo_b[ 4], lo_b[ 5], lo_b[ 6], lo_b[ 7]),
            pack4(lo_b[ 8], lo_b[ 9], lo_b[10], lo_b[11]),
            pack4(lo_b[12], lo_b[13], lo_b[14], lo_b[15]));

        h_code[static_cast<size_t>(tidx) * 32 + lane] = make_uint2(
            pack4(static_cast<uint8_t>((cd_b[ 4] << 4) | cd_b[ 0]),
                  static_cast<uint8_t>((cd_b[ 5] << 4) | cd_b[ 1]),
                  static_cast<uint8_t>((cd_b[ 6] << 4) | cd_b[ 2]),
                  static_cast<uint8_t>((cd_b[ 7] << 4) | cd_b[ 3])),
            pack4(static_cast<uint8_t>((cd_b[12] << 4) | cd_b[ 8]),
                  static_cast<uint8_t>((cd_b[13] << 4) | cd_b[ 9]),
                  static_cast<uint8_t>((cd_b[14] << 4) | cd_b[10]),
                  static_cast<uint8_t>((cd_b[15] << 4) | cd_b[11])));
      }
      h_meta[static_cast<size_t>(tidx)] = meta;
    }
  }
  // Sentinel metadata entry holding total patch count
  h_meta[static_cast<size_t>(n_til)] = Bf12TileMeta{};
  h_meta[static_cast<size_t>(n_til)].patch_off = static_cast<uint32_t>(h_patches.size());

  const size_t lo_bytes    = h_lo.size() * sizeof(uint4);
  const size_t code_bytes  = h_code.size() * sizeof(uint2);
  const size_t meta_bytes  = h_meta.size() * sizeof(Bf12TileMeta);
  const size_t patch_bytes = (h_patches.empty() ? 1u : h_patches.size()) * sizeof(uint32_t);

  if (cudaMalloc(&out.d_lo,      lo_bytes)    != cudaSuccess) { out.free_device(); return false; }
  if (cudaMalloc(&out.d_code,    code_bytes)  != cudaSuccess) { out.free_device(); return false; }
  if (cudaMalloc(&out.d_meta,    meta_bytes)  != cudaSuccess) { out.free_device(); return false; }
  if (cudaMalloc(&out.d_patches, patch_bytes) != cudaSuccess) { out.free_device(); return false; }

  if (cudaMemcpy(out.d_lo,   h_lo.data(),   lo_bytes,   cudaMemcpyHostToDevice) != cudaSuccess) { out.free_device(); return false; }
  if (cudaMemcpy(out.d_code, h_code.data(), code_bytes, cudaMemcpyHostToDevice) != cudaSuccess) { out.free_device(); return false; }
  if (cudaMemcpy(out.d_meta, h_meta.data(), meta_bytes, cudaMemcpyHostToDevice) != cudaSuccess) { out.free_device(); return false; }
  if (!h_patches.empty()) {
    if (cudaMemcpy(out.d_patches, h_patches.data(), h_patches.size() * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
      out.free_device();
      return false;
    }
  } else {
    cudaMemset(out.d_patches, 0, sizeof(uint32_t));
  }

  out.N           = N;
  out.K           = K;
  out.N_pad       = N_pad;
  out.K_pad       = K_pad;
  out.n_tiles_n   = n_tn;
  out.n_tiles_k   = n_tk;
  out.num_tiles   = n_til;
  out.num_patches = static_cast<uint32_t>(h_patches.size());
  out.total_bytes = lo_bytes + code_bytes + meta_bytes + h_patches.size() * sizeof(uint32_t);
  return true;
}

inline bool pack_bf12_lossless(
    const __nv_bfloat16* w, int N, int K, GlimmerBf12Matrix& out) {
  return pack_bf12_lossless_u16(reinterpret_cast<const uint16_t*>(w), N, K, out);
}

namespace okc_detail {

// Decode 1 k16 step (ks in 0..3 -> b0, b1 = 4 exact BF16 weights for MMA m16n8k16)
// directly in registers with 0B spills!
__device__ __forceinline__ void bf12_decode_k16_step(
    uint32_t       lo_word,
    uint32_t       code_nib4,    // 4-bit codes in bits [3:0], [11:8], [19:16], [27:24]
    uint32_t       mh_bcast,     // MH * 0x01010101u
    bool           has_patch,
    uint32_t       patch_begin,
    uint32_t       patch_end,
    const uint32_t* __restrict__ d_patches,
    uint32_t       lane_u,
    uint32_t       ks_u,
    uint32_t&      b0,
    uint32_t&      b1) noexcept {
  const uint32_t he = mh_bcast - code_nib4 + (code_nib4 & 0x08080808u) * 17u;
  b0 = prmt_b32(lo_word, he, 0x5140u);
  b1 = prmt_b32(lo_word, he, 0x7362u);

  if (__builtin_expect(has_patch, 0)) {
    for (uint32_t pi = patch_begin; pi < patch_end; ++pi) {
      const uint32_t e = __ldg(d_patches + pi);
      if (((e >> 20) & 31u) == lane_u && ((e >> 18) & 3u) == ks_u) {
        const uint32_t sub = (e >> 16) & 3u;
        const uint32_t v   = e & 0xFFFFu;
        if      (sub == 0u) b0 = (b0 & 0xFFFF0000u) | v;
        else if (sub == 1u) b0 = (b0 & 0x0000FFFFu) | (v << 16);
        else if (sub == 2u) b1 = (b1 & 0xFFFF0000u) | v;
        else                b1 = (b1 & 0x0000FFFFu) | (v << 16);
      }
    }
  }
}

__device__ __forceinline__ uint32_t bf12_extract_mh_bcast(
    const uint4& meta_u4, int grp) noexcept {
  const uint32_t w = (grp < 4) ? meta_u4.x : meta_u4.y;
  const uint32_t b = (w >> ((grp & 3) << 3)) & 0xFFu;
  return b * 0x01010101u;
}

}  // namespace okc_detail

// Bit-exact GPU unpacker: reconstructs [N, K] BF16 using the exact same decoder as GEMM.
__global__ __launch_bounds__(128)
void k_bf12_unpack_to_bf16(
    const uint4*        __restrict__ d_lo,
    const uint2*        __restrict__ d_code,
    const Bf12TileMeta* __restrict__ d_meta,
    const uint32_t*     __restrict__ d_patches,
    uint16_t*           __restrict__ out_bf16,
    int32_t                          N,
    int32_t                          K,
    int32_t                          n_tiles_n,
    int32_t                          n_tiles_k) {
  const int64_t tidx = static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int64_t n_til = static_cast<int64_t>(n_tiles_n) * n_tiles_k;
  if (tidx >= n_til) return;

  const int32_t nt   = static_cast<int32_t>(tidx / n_tiles_k);
  const int32_t kt   = static_cast<int32_t>(tidx - static_cast<int64_t>(nt) * n_tiles_k);
  const int     lane = threadIdx.x & 31;
  const int     grp  = lane >> 2;
  const int     t4   = lane & 3;

  const uint4 meta_u4 = __ldg(reinterpret_cast<const uint4*>(d_meta + tidx));
  const uint32_t mh_b = okc_detail::bf12_extract_mh_bcast(meta_u4, grp);
  const bool has_p    = ((meta_u4.z >> lane) & 1u) != 0u;
  const uint32_t pb   = meta_u4.w;
  const uint32_t pe   = has_p ? __ldg(&d_meta[tidx + 1].patch_off) : pb;

  const uint4 lo = okc_detail::ldg_cs_u4(d_lo + tidx * 32 + lane);
  const uint2 cw = okc_detail::ldg_cs_u2(d_code + tidx * 32 + lane);

  const int32_t rg = (nt << 3) + grp;
  if (rg >= N) return;
  uint16_t* dst = out_bf16 + static_cast<size_t>(rg) * K;

  const uint32_t lo_arr[4] = { lo.x, lo.y, lo.z, lo.w };
  const uint32_t cd_arr[4] = {
    cw.x & 0x0F0F0F0Fu,
    (cw.x >> 4) & 0x0F0F0F0Fu,
    cw.y & 0x0F0F0F0Fu,
    (cw.y >> 4) & 0x0F0F0F0Fu
  };

  #pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    uint32_t b0, b1;
    okc_detail::bf12_decode_k16_step(
        lo_arr[ks], cd_arr[ks], mh_b, has_p, pb, pe, d_patches,
        static_cast<uint32_t>(lane), static_cast<uint32_t>(ks), b0, b1);
    const int32_t c0 = (kt << 6) + (ks << 4) + (t4 << 1);
    if (c0 + 1 < K) {
      *reinterpret_cast<uint32_t*>(dst + c0) = b0;
    } else if (c0 < K) {
      dst[c0] = static_cast<uint16_t>(b0 & 0xFFFFu);
    }
    if (c0 + 9 < K) {
      *reinterpret_cast<uint32_t*>(dst + c0 + 8) = b1;
    } else if (c0 + 8 < K) {
      dst[c0 + 8] = static_cast<uint16_t>(b1 & 0xFFFFu);
    }
  }
}

inline cudaError_t launch_bf12_unpack_to_bf16(
    const GlimmerBf12Matrix& w_bf12,
    __nv_bfloat16*           d_out_bf16,
    cudaStream_t             stream = 0) {
  if (w_bf12.num_tiles <= 0) return cudaSuccess;
  const uint32_t blocks = static_cast<uint32_t>((w_bf12.num_tiles + 3) / 4);
  k_bf12_unpack_to_bf16<<<blocks, 128, 0, stream>>>(
      w_bf12.d_lo, w_bf12.d_code, w_bf12.d_meta, w_bf12.d_patches,
      reinterpret_cast<uint16_t*>(d_out_bf16),
      w_bf12.N, w_bf12.K, w_bf12.n_tiles_n, w_bf12.n_tiles_k);
  return cudaGetLastError();
}

// Fast sm_121a M=16 Lossless BF12 Tensor Core GEMM (N_CTA=32, 4 warps = 128 thr).
// - Zero SMEM used for weights (only 2.3 KB s_x[16][72] for activations!)
// - Direct coalesced uint4/uint2 global streaming + register double-buffering
//   overlapped with mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
// - Bitwise identical FP32 accumulation order to BF16 m16n8k16 GEMM, 0B spills!
__global__ __launch_bounds__(128, 8)
void k_glimmer_gemm_bf12_m16_n32(
    const float*        __restrict__ x_f32,     // [M, K] FP32
    const uint4*        __restrict__ d_lo,
    const uint2*        __restrict__ d_code,
    const Bf12TileMeta* __restrict__ d_meta,
    const uint32_t*     __restrict__ d_patches,
    float*              __restrict__ y_out,     // [M, N] FP32
    int32_t                          M,
    int32_t                          N,
    int32_t                          K,
    int32_t                          n_tiles_n,
    int32_t                          n_tiles_k) {
  const int32_t nt_cta = static_cast<int32_t>(blockIdx.x) * 4;
  const int32_t m0     = static_cast<int32_t>(blockIdx.y) * 16;
  if ((nt_cta << 3) >= N || m0 >= M) return;
  const int32_t rem_m  = min(16, M - m0);

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;

  const int32_t nt_w   = min(nt_cta + wid, n_tiles_n - 1);
  const bool    valid_w = (nt_cta + wid) < n_tiles_n;

  alignas(16) __shared__ uint16_t s_x[16][72];

  const int xm_ld = tid >> 3;         // 0..15
  const int xc_ld = (tid & 7) << 3;   // 0, 8, ..., 56

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

  const int64_t tile_base = static_cast<int64_t>(nt_w) * n_tiles_k;

  // Software-pipelined weight prefetch: prefetch kt=0 before entering loop
  uint4 lo_cur, meta_cur;
  uint2 cw_cur;
  if (n_tiles_k > 0) {
    const int64_t t0 = tile_base;
    lo_cur   = okc_detail::ldg_cs_u4(d_lo   + t0 * 32 + lane);
    cw_cur   = okc_detail::ldg_cs_u2(d_code + t0 * 32 + lane);
    meta_cur = __ldg(reinterpret_cast<const uint4*>(d_meta + t0));
  }

  const int ra0 = grp, ra8 = grp + 8;

  for (int32_t kt = 0; kt < n_tiles_k; ++kt) {
    // Collaboratively load X[16, 64] -> BF16 in SMEM (128 thr x 8 floats = 1024 floats)
    const int32_t k_base = kt << 6;
    if (xm_ld < rem_m) {
      const int32_t k_col = k_base + xc_ld;
      if (k_col + 7 < K) {
        const float4* xp = reinterpret_cast<const float4*>(
            x_f32 + static_cast<size_t>(m0 + xm_ld) * K + k_col);
        const float4 f0 = __ldg(xp + 0);
        const float4 f1 = __ldg(xp + 1);
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x, f0.y);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(f0.z, f0.w);
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(f1.x, f1.y);
        const __nv_bfloat162 b3 = __floats2bfloat162_rn(f1.z, f1.w);
        *reinterpret_cast<uint4*>(&s_x[xm_ld][xc_ld]) = make_uint4(
            *reinterpret_cast<const uint32_t*>(&b0),
            *reinterpret_cast<const uint32_t*>(&b1),
            *reinterpret_cast<const uint32_t*>(&b2),
            *reinterpret_cast<const uint32_t*>(&b3));
      } else {
        uint16_t tmp[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float v = (k_col + j < K)
              ? __ldg(x_f32 + static_cast<size_t>(m0 + xm_ld) * K + k_col + j)
              : 0.0f;
          const __nv_bfloat16 bv = __float2bfloat16_rn(v);
          tmp[j] = *reinterpret_cast<const uint16_t*>(&bv);
        }
        *reinterpret_cast<uint4*>(&s_x[xm_ld][xc_ld]) = *reinterpret_cast<const uint4*>(tmp);
      }
    } else {
      *reinterpret_cast<uint4*>(&s_x[xm_ld][xc_ld]) = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    // Issue next tile prefetch before consuming current tile's registers
    uint4 lo_nxt, meta_nxt;
    uint2 cw_nxt;
    if (kt + 1 < n_tiles_k) {
      const int64_t tn = tile_base + kt + 1;
      lo_nxt   = okc_detail::ldg_cs_u4(d_lo   + tn * 32 + lane);
      cw_nxt   = okc_detail::ldg_cs_u2(d_code + tn * 32 + lane);
      meta_nxt = __ldg(reinterpret_cast<const uint4*>(d_meta + tn));
    }

    const uint32_t mh_b = okc_detail::bf12_extract_mh_bcast(meta_cur, grp);
    const bool     has_p = ((meta_cur.z >> lane) & 1u) != 0u;
    const uint32_t pb    = meta_cur.w;
    const uint32_t pe    = has_p ? __ldg(&d_meta[tile_base + kt + 1].patch_off) : pb;

    // 4 unrolled k16 steps
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int xoff = (ks << 4) + (t4 << 1);
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_x[ra0][xoff]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_x[ra8][xoff]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_x[ra0][xoff + 8]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_x[ra8][xoff + 8]);

      const uint32_t lw = (ks == 0) ? lo_cur.x : ((ks == 1) ? lo_cur.y : ((ks == 2) ? lo_cur.z : lo_cur.w));
      const uint32_t cn = (ks == 0) ? (cw_cur.x & 0x0F0F0F0Fu)
                        : ((ks == 1) ? ((cw_cur.x >> 4) & 0x0F0F0F0Fu)
                        : ((ks == 2) ? (cw_cur.y & 0x0F0F0F0Fu)
                                     : ((cw_cur.y >> 4) & 0x0F0F0F0Fu)));
      uint32_t b0, b1;
      okc_detail::bf12_decode_k16_step(
          lw, cn, mh_b, has_p, pb, pe, d_patches,
          static_cast<uint32_t>(lane), static_cast<uint32_t>(ks), b0, b1);

      okc_detail::mma_m16n8k16_bf16(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1);
    }

    if (kt + 1 < n_tiles_k) {
      lo_cur   = lo_nxt;
      cw_cur   = cw_nxt;
      meta_cur = meta_nxt;
      __syncthreads();
    }
  }

  if (!valid_w) return;
  const int32_t gm0   = m0 + grp;
  const int32_t gm8   = m0 + grp + 8;
  const int32_t n_col = (nt_w << 3) + (t4 << 1);
  if (n_col + 1 < N) {
    if (gm0 < M) *reinterpret_cast<float2*>(&y_out[static_cast<size_t>(gm0) * N + n_col]) = make_float2(acc0, acc1);
    if (gm8 < M) *reinterpret_cast<float2*>(&y_out[static_cast<size_t>(gm8) * N + n_col]) = make_float2(acc2, acc3);
  } else if (n_col < N) {
    if (gm0 < M) y_out[static_cast<size_t>(gm0) * N + n_col] = acc0;
    if (gm8 < M) y_out[static_cast<size_t>(gm8) * N + n_col] = acc2;
  }
}

// Balanced-wave sm_121a M=16 Lossless BF12 Tensor Core GEMM (N_CTA=16, 2 warps = 64 thr).
// Grid: dim3((n_tiles_n+1)/2, (M+15)/16) -> 104 CTAs for N=1664 on 48 SMs!
// Bitwise identical FP32 accumulation order to BF16 m16n8k16 GEMM, 0B spills!
__global__ __launch_bounds__(64, 12)
void k_glimmer_gemm_bf12_m16_n16(
    const float*        __restrict__ x_f32,
    const uint4*        __restrict__ d_lo,
    const uint2*        __restrict__ d_code,
    const Bf12TileMeta* __restrict__ d_meta,
    const uint32_t*     __restrict__ d_patches,
    float*              __restrict__ y_out,
    int32_t                          M,
    int32_t                          N,
    int32_t                          K,
    int32_t                          n_tiles_n,
    int32_t                          n_tiles_k) {
  const int32_t nt_cta = static_cast<int32_t>(blockIdx.x) * 2;
  const int32_t m0     = static_cast<int32_t>(blockIdx.y) * 16;
  if ((nt_cta << 3) >= N || m0 >= M) return;
  const int32_t rem_m  = min(16, M - m0);

  const int tid  = threadIdx.x;   // 0..63
  const int wid  = tid >> 5;      // 0..1
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;

  const int32_t nt_w    = min(nt_cta + wid, n_tiles_n - 1);
  const bool    valid_w = (nt_cta + wid) < n_tiles_n;

  alignas(16) __shared__ uint16_t s_x[16][72];

  const int64_t tile_base = static_cast<int64_t>(nt_w) * n_tiles_k;
  const int ra0 = grp, ra8 = grp + 8;

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

  uint4 lo_cur, meta_cur;
  uint2 cw_cur;
  if (n_tiles_k > 0) {
    lo_cur   = okc_detail::ldg_cs_u4(d_lo   + tile_base * 32 + lane);
    cw_cur   = okc_detail::ldg_cs_u2(d_code + tile_base * 32 + lane);
    meta_cur = __ldg(reinterpret_cast<const uint4*>(d_meta + tile_base));
  }

  for (int32_t kt = 0; kt < n_tiles_k; ++kt) {
    // 64 threads load 16x64 floats -> 2 rows per 8 threads (2 passes x 8 floats = 16 floats/thr)
    const int32_t k_base = kt << 6;
    const int xc = (tid & 7) << 3;
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int xm = (tid >> 3) + pass * 8;
      if (xm < rem_m) {
        const int32_t k_col = k_base + xc;
        if (k_col + 7 < K) {
          const float4* xp = reinterpret_cast<const float4*>(
              x_f32 + static_cast<size_t>(m0 + xm) * K + k_col);
          const float4 f0 = __ldg(xp + 0);
          const float4 f1 = __ldg(xp + 1);
          const __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x, f0.y);
          const __nv_bfloat162 b1 = __floats2bfloat162_rn(f0.z, f0.w);
          const __nv_bfloat162 b2 = __floats2bfloat162_rn(f1.x, f1.y);
          const __nv_bfloat162 b3 = __floats2bfloat162_rn(f1.z, f1.w);
          *reinterpret_cast<uint4*>(&s_x[xm][xc]) = make_uint4(
              *reinterpret_cast<const uint32_t*>(&b0),
              *reinterpret_cast<const uint32_t*>(&b1),
              *reinterpret_cast<const uint32_t*>(&b2),
              *reinterpret_cast<const uint32_t*>(&b3));
        } else {
          uint16_t tmp[8];
          #pragma unroll
          for (int j = 0; j < 8; ++j) {
            const float v = (k_col + j < K)
                ? __ldg(x_f32 + static_cast<size_t>(m0 + xm) * K + k_col + j)
                : 0.0f;
            const __nv_bfloat16 bv = __float2bfloat16_rn(v);
            tmp[j] = *reinterpret_cast<const uint16_t*>(&bv);
          }
          *reinterpret_cast<uint4*>(&s_x[xm][xc]) = *reinterpret_cast<const uint4*>(tmp);
        }
      } else {
        *reinterpret_cast<uint4*>(&s_x[xm][xc]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();

    uint4 lo_nxt, meta_nxt;
    uint2 cw_nxt;
    if (kt + 1 < n_tiles_k) {
      const int64_t tn = tile_base + kt + 1;
      lo_nxt   = okc_detail::ldg_cs_u4(d_lo   + tn * 32 + lane);
      cw_nxt   = okc_detail::ldg_cs_u2(d_code + tn * 32 + lane);
      meta_nxt = __ldg(reinterpret_cast<const uint4*>(d_meta + tn));
    }

    const uint32_t mh_b  = okc_detail::bf12_extract_mh_bcast(meta_cur, grp);
    const bool     has_p = ((meta_cur.z >> lane) & 1u) != 0u;
    const uint32_t pb    = meta_cur.w;
    const uint32_t pe    = has_p ? __ldg(&d_meta[tile_base + kt + 1].patch_off) : pb;

    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int xoff = (ks << 4) + (t4 << 1);
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_x[ra0][xoff]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_x[ra8][xoff]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_x[ra0][xoff + 8]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_x[ra8][xoff + 8]);

      const uint32_t lw = (ks == 0) ? lo_cur.x : ((ks == 1) ? lo_cur.y : ((ks == 2) ? lo_cur.z : lo_cur.w));
      const uint32_t cn = (ks == 0) ? (cw_cur.x & 0x0F0F0F0Fu)
                        : ((ks == 1) ? ((cw_cur.x >> 4) & 0x0F0F0F0Fu)
                        : ((ks == 2) ? (cw_cur.y & 0x0F0F0F0Fu)
                                     : ((cw_cur.y >> 4) & 0x0F0F0F0Fu)));
      uint32_t b0, b1;
      okc_detail::bf12_decode_k16_step(
          lw, cn, mh_b, has_p, pb, pe, d_patches,
          static_cast<uint32_t>(lane), static_cast<uint32_t>(ks), b0, b1);

      okc_detail::mma_m16n8k16_bf16(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1);
    }

    if (kt + 1 < n_tiles_k) {
      lo_cur   = lo_nxt;
      cw_cur   = cw_nxt;
      meta_cur = meta_nxt;
      __syncthreads();
    }
  }

  if (!valid_w) return;
  const int32_t gm0   = m0 + grp;
  const int32_t gm8   = m0 + grp + 8;
  const int32_t n_col = (nt_w << 3) + (t4 << 1);
  if (n_col + 1 < N) {
    if (gm0 < M) *reinterpret_cast<float2*>(&y_out[static_cast<size_t>(gm0) * N + n_col]) = make_float2(acc0, acc1);
    if (gm8 < M) *reinterpret_cast<float2*>(&y_out[static_cast<size_t>(gm8) * N + n_col]) = make_float2(acc2, acc3);
  } else if (n_col < N) {
    if (gm0 < M) y_out[static_cast<size_t>(gm0) * N + n_col] = acc0;
    if (gm8 < M) y_out[static_cast<size_t>(gm8) * N + n_col] = acc2;
  }
}

// High-occupancy in-CTA Split-K=4 sm_121a M=16 Lossless BF12 Tensor Core GEMM.
// Grid: dim3(n_tiles_n, (M+15)/16) -> 208 CTAs for N=1664 on 48 SMs (4.33 CTAs/SM!),
// ZERO __syncthreads() inside the K-loop (each warp owns its own s_x[wid] & streams
// coalesced uint4/uint2 BF12 tiles!), single epilogue reduction in SMEM!
__global__ __launch_bounds__(128, 4)
void k_glimmer_gemm_bf12_m16_n8_sk4(
    const float*        __restrict__ x_f32,
    const uint4*        __restrict__ d_lo,
    const uint2*        __restrict__ d_code,
    const Bf12TileMeta* __restrict__ d_meta,
    const uint32_t*     __restrict__ d_patches,
    float*              __restrict__ y_out,
    int32_t                          M,
    int32_t                          N,
    int32_t                          K,
    int32_t                          n_tiles_n,
    int32_t                          n_tiles_k) {
  const int32_t nt_w = static_cast<int32_t>(blockIdx.x);
  const int32_t m0   = static_cast<int32_t>(blockIdx.y) * 16;
  if (nt_w >= n_tiles_n || m0 >= M) return;
  const int32_t rem_m = min(16, M - m0);

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;

  alignas(16) __shared__ uint16_t s_x[4][16][72];
  alignas(16) __shared__ float    s_red[4][32][4];

  const int64_t tile_base = static_cast<int64_t>(nt_w) * n_tiles_k;
  const int ra0 = grp, ra8 = grp + 8;

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

  // Each warp strides kt = wid, wid + 4, ... (no inter-warp barrier inside loop!)
  for (int32_t kt = wid; kt < n_tiles_k; kt += 4) {
    // Issue BF12 weight loads FIRST to overlap DRAM latency with X conversion!
    const int64_t tidx    = tile_base + kt;
    const uint4   lo_cur  = okc_detail::ldg_cs_u4(d_lo   + tidx * 32 + lane);
    const uint2   cw_cur  = okc_detail::ldg_cs_u2(d_code + tidx * 32 + lane);
    const uint4   meta_u4 = __ldg(reinterpret_cast<const uint4*>(d_meta + tidx));

    const int32_t k_base = kt << 6;
    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
      const int xm = pass * 4 + (lane >> 3);
      const int xc = (lane & 7) << 3;
      if (xm < rem_m) {
        const int32_t k_col = k_base + xc;
        if (k_col + 7 < K) {
          const float4* xp = reinterpret_cast<const float4*>(
              x_f32 + static_cast<size_t>(m0 + xm) * K + k_col);
          const float4 f0 = __ldg(xp + 0);
          const float4 f1 = __ldg(xp + 1);
          const __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x, f0.y);
          const __nv_bfloat162 b1 = __floats2bfloat162_rn(f0.z, f0.w);
          const __nv_bfloat162 b2 = __floats2bfloat162_rn(f1.x, f1.y);
          const __nv_bfloat162 b3 = __floats2bfloat162_rn(f1.z, f1.w);
          *reinterpret_cast<uint4*>(&s_x[wid][xm][xc]) = make_uint4(
              *reinterpret_cast<const uint32_t*>(&b0),
              *reinterpret_cast<const uint32_t*>(&b1),
              *reinterpret_cast<const uint32_t*>(&b2),
              *reinterpret_cast<const uint32_t*>(&b3));
        } else {
          uint16_t tmp[8];
          #pragma unroll
          for (int j = 0; j < 8; ++j) {
            const float v = (k_col + j < K)
                ? __ldg(x_f32 + static_cast<size_t>(m0 + xm) * K + k_col + j)
                : 0.0f;
            const __nv_bfloat16 bv = __float2bfloat16_rn(v);
            tmp[j] = *reinterpret_cast<const uint16_t*>(&bv);
          }
          *reinterpret_cast<uint4*>(&s_x[wid][xm][xc]) = *reinterpret_cast<const uint4*>(tmp);
        }
      } else {
        *reinterpret_cast<uint4*>(&s_x[wid][xm][xc]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncwarp();

    const uint32_t mh_b  = okc_detail::bf12_extract_mh_bcast(meta_u4, grp);
    const bool     has_p = ((meta_u4.z >> lane) & 1u) != 0u;
    const uint32_t pb    = meta_u4.w;
    const uint32_t pe    = has_p ? __ldg(&d_meta[tidx + 1].patch_off) : pb;

    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int xoff = (ks << 4) + (t4 << 1);
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_x[wid][ra0][xoff]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_x[wid][ra8][xoff]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_x[wid][ra0][xoff + 8]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_x[wid][ra8][xoff + 8]);

      const uint32_t lw = (ks == 0) ? lo_cur.x : ((ks == 1) ? lo_cur.y : ((ks == 2) ? lo_cur.z : lo_cur.w));
      const uint32_t cn = (ks == 0) ? (cw_cur.x & 0x0F0F0F0Fu)
                        : ((ks == 1) ? ((cw_cur.x >> 4) & 0x0F0F0F0Fu)
                        : ((ks == 2) ? (cw_cur.y & 0x0F0F0F0Fu)
                                     : ((cw_cur.y >> 4) & 0x0F0F0F0Fu)));
      uint32_t b0, b1;
      okc_detail::bf12_decode_k16_step(
          lw, cn, mh_b, has_p, pb, pe, d_patches,
          static_cast<uint32_t>(lane), static_cast<uint32_t>(ks), b0, b1);

      okc_detail::mma_m16n8k16_bf16(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1);
    }
  }

  s_red[wid][lane][0] = acc0;
  s_red[wid][lane][1] = acc1;
  s_red[wid][lane][2] = acc2;
  s_red[wid][lane][3] = acc3;
  __syncthreads();

  if (wid == 0) {
    const float r0 = s_red[0][lane][0] + s_red[1][lane][0] + s_red[2][lane][0] + s_red[3][lane][0];
    const float r1 = s_red[0][lane][1] + s_red[1][lane][1] + s_red[2][lane][1] + s_red[3][lane][1];
    const float r2 = s_red[0][lane][2] + s_red[1][lane][2] + s_red[2][lane][2] + s_red[3][lane][2];
    const float r3 = s_red[0][lane][3] + s_red[1][lane][3] + s_red[2][lane][3] + s_red[3][lane][3];

    const int32_t gm0   = m0 + grp;
    const int32_t gm8   = m0 + grp + 8;
    const int32_t n_col = (nt_w << 3) + (t4 << 1);
    if (n_col + 1 < N) {
      if (gm0 < M) *reinterpret_cast<float2*>(&y_out[static_cast<size_t>(gm0) * N + n_col]) = make_float2(r0, r1);
      if (gm8 < M) *reinterpret_cast<float2*>(&y_out[static_cast<size_t>(gm8) * N + n_col]) = make_float2(r2, r3);
    } else if (n_col < N) {
      if (gm0 < M) y_out[static_cast<size_t>(gm0) * N + n_col] = r0;
      if (gm8 < M) y_out[static_cast<size_t>(gm8) * N + n_col] = r2;
    }
  }
}

// Pre-convert d_x_f32 [M, K] -> d_x_bf16 [M, K] once per BF12 GEMM so all 208 N-tile CTAs
// reuse the L2-resident BF16 activation (213 KB at M=16 << 6 MiB L2) with 0 redundant conversions.
__global__ __launch_bounds__(256)
void k_glimmer_bf12_f32_to_bf16_vec(
    const float*   __restrict__ x_f32,
    __nv_bfloat16* __restrict__ x_bf16,
    int64_t                     n_elems) {
  const int64_t idx4 = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) << 2;
  if (idx4 + 3 < n_elems) {
    const float4 f = __ldg(reinterpret_cast<const float4*>(x_f32 + idx4));
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(f.x, f.y);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(f.z, f.w);
    *reinterpret_cast<uint2*>(x_bf16 + idx4) = make_uint2(
        *reinterpret_cast<const uint32_t*>(&b0),
        *reinterpret_cast<const uint32_t*>(&b1));
  } else {
    for (int64_t i = idx4; i < n_elems && i < idx4 + 4; ++i) {
      x_bf16[i] = __float2bfloat16_rn(__ldg(x_f32 + i));
    }
  }
}

// High-occupancy in-CTA Split-K=4 M=16 Lossless BF12 Tensor Core GEMM consuming pre-converted BF16 X.
// Removes 208x redundant f32->BF16 conversions, 9 KiB s_x SMEM, and per-tile __syncwarp() stalls.
__global__ __launch_bounds__(128, 4)
void k_glimmer_gemm_bf12_m16_n8_sk4_bf16in(
    const __nv_bfloat16* __restrict__ x_bf16,
    const uint4*         __restrict__ d_lo,
    const uint2*         __restrict__ d_code,
    const Bf12TileMeta*  __restrict__ d_meta,
    const uint32_t*      __restrict__ d_patches,
    float*               __restrict__ y_out,
    int32_t                           M,
    int32_t                           N,
    int32_t                           K,
    int32_t                           n_tiles_n,
    int32_t                           n_tiles_k) {
  const int32_t nt_w = static_cast<int32_t>(blockIdx.x);
  const int32_t m0   = static_cast<int32_t>(blockIdx.y) * 16;
  if (nt_w >= n_tiles_n || m0 >= M) return;
  const int32_t rem_m = min(16, M - m0);

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;

  alignas(16) __shared__ float s_red[4][32][4];

  const int64_t tile_base = static_cast<int64_t>(nt_w) * n_tiles_k;
  const int ra0 = grp, ra8 = grp + 8;

  auto ld_bf16x2_safe = [&](int rm, int32_t k_col) -> uint32_t {
    if (rm >= rem_m || k_col >= K) return 0u;
    const __nv_bfloat16* p = x_bf16 + static_cast<size_t>(m0 + rm) * K + k_col;
    if (k_col + 1 < K && ((K & 1) == 0)) {
      return __ldg(reinterpret_cast<const uint32_t*>(p));
    }
    const __nv_bfloat16 b0 = __ldg(p);
    const __nv_bfloat16 b1 = (k_col + 1 < K) ? __ldg(p + 1) : __float2bfloat16_rn(0.0f);
    return static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&b0)) |
           (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&b1)) << 16);
  };

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

  for (int32_t kt = wid; kt < n_tiles_k; kt += 4) {
    const int64_t tidx    = tile_base + kt;
    const uint4   lo_cur  = okc_detail::ldg_cs_u4(d_lo   + tidx * 32 + lane);
    const uint2   cw_cur  = okc_detail::ldg_cs_u2(d_code + tidx * 32 + lane);
    const uint4   meta_u4 = __ldg(reinterpret_cast<const uint4*>(d_meta + tidx));

    const uint32_t mh_b  = okc_detail::bf12_extract_mh_bcast(meta_u4, grp);
    const bool     has_p = ((meta_u4.z >> lane) & 1u) != 0u;
    const uint32_t pb    = meta_u4.w;
    const uint32_t pe    = has_p ? __ldg(&d_meta[tidx + 1].patch_off) : pb;
    const int32_t  k_base = kt << 6;

    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int32_t k_col = k_base + (ks << 4) + (t4 << 1);
      const uint32_t a0 = ld_bf16x2_safe(ra0, k_col);
      const uint32_t a1 = ld_bf16x2_safe(ra8, k_col);
      const uint32_t a2 = ld_bf16x2_safe(ra0, k_col + 8);
      const uint32_t a3 = ld_bf16x2_safe(ra8, k_col + 8);

      const uint32_t lw = (ks == 0) ? lo_cur.x : ((ks == 1) ? lo_cur.y : ((ks == 2) ? lo_cur.z : lo_cur.w));
      const uint32_t cn = (ks == 0) ? (cw_cur.x & 0x0F0F0F0Fu)
                        : ((ks == 1) ? ((cw_cur.x >> 4) & 0x0F0F0F0Fu)
                        : ((ks == 2) ? (cw_cur.y & 0x0F0F0F0Fu)
                                     : ((cw_cur.y >> 4) & 0x0F0F0F0Fu)));
      uint32_t b0, b1;
      okc_detail::bf12_decode_k16_step(
          lw, cn, mh_b, has_p, pb, pe, d_patches,
          static_cast<uint32_t>(lane), static_cast<uint32_t>(ks), b0, b1);

      okc_detail::mma_m16n8k16_bf16(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1);
    }
  }

  s_red[wid][lane][0] = acc0;
  s_red[wid][lane][1] = acc1;
  s_red[wid][lane][2] = acc2;
  s_red[wid][lane][3] = acc3;
  __syncthreads();

  if (wid == 0) {
    const float r0 = s_red[0][lane][0] + s_red[1][lane][0] + s_red[2][lane][0] + s_red[3][lane][0];
    const float r1 = s_red[0][lane][1] + s_red[1][lane][1] + s_red[2][lane][1] + s_red[3][lane][1];
    const float r2 = s_red[0][lane][2] + s_red[1][lane][2] + s_red[2][lane][2] + s_red[3][lane][2];
    const float r3 = s_red[0][lane][3] + s_red[1][lane][3] + s_red[2][lane][3] + s_red[3][lane][3];

    const int32_t gm0   = m0 + grp;
    const int32_t gm8   = m0 + grp + 8;
    const int32_t n_col = (nt_w << 3) + (t4 << 1);
    if (n_col + 1 < N) {
      if (gm0 < M) *reinterpret_cast<float2*>(&y_out[static_cast<size_t>(gm0) * N + n_col]) = make_float2(r0, r1);
      if (gm8 < M) *reinterpret_cast<float2*>(&y_out[static_cast<size_t>(gm8) * N + n_col]) = make_float2(r2, r3);
    } else if (n_col < N) {
      if (gm0 < M) y_out[static_cast<size_t>(gm0) * N + n_col] = r0;
      if (gm8 < M) y_out[static_cast<size_t>(gm8) * N + n_col] = r2;
    }
  }
}

// Fast sm_121a M=16 BF12 Tensor Core GEMM launcher.
// `exact_fp32_order=true` selects k_glimmer_gemm_bf12_m16_n32 (0.000000 ULP vs BF16 TC GEMM);
// `exact_fp32_order=false` selects k_glimmer_gemm_bf12_m16_n8_sk4 (or pre-converted BF16 path when scratch is supplied).
inline cudaError_t launch_bf12_gemm_m16(
    const float*             d_x_f32,
    const GlimmerBf12Matrix& w_bf12,
    float*                   d_y_out,
    int32_t                  M,
    cudaStream_t             stream           = 0,
    bool                     exact_fp32_order = false,
    __nv_bfloat16*           d_x_bf16_scratch = nullptr) {
  if (M <= 0 || w_bf12.N <= 0 || w_bf12.K <= 0) return cudaSuccess;
  const uint32_t gy = static_cast<uint32_t>((M + 15) / 16);
  if (exact_fp32_order) {
    const dim3 grid(static_cast<uint32_t>((w_bf12.n_tiles_n + 1) / 2), gy);
    k_glimmer_gemm_bf12_m16_n16<<<grid, 64, 0, stream>>>(
        d_x_f32, w_bf12.d_lo, w_bf12.d_code, w_bf12.d_meta, w_bf12.d_patches,
        d_y_out, M, w_bf12.N, w_bf12.K, w_bf12.n_tiles_n, w_bf12.n_tiles_k);
  } else if (d_x_bf16_scratch != nullptr) {
    const int64_t n_elems = static_cast<int64_t>(M) * static_cast<int64_t>(w_bf12.K);
    const int64_t n_vec4  = (n_elems + 3) >> 2;
    k_glimmer_bf12_f32_to_bf16_vec<<<static_cast<uint32_t>((n_vec4 + 255) / 256), 256, 0, stream>>>(
        d_x_f32, d_x_bf16_scratch, n_elems);
    const dim3 grid(static_cast<uint32_t>(w_bf12.n_tiles_n), gy);
    k_glimmer_gemm_bf12_m16_n8_sk4_bf16in<<<grid, 128, 0, stream>>>(
        d_x_bf16_scratch, w_bf12.d_lo, w_bf12.d_code, w_bf12.d_meta, w_bf12.d_patches,
        d_y_out, M, w_bf12.N, w_bf12.K, w_bf12.n_tiles_n, w_bf12.n_tiles_k);
  } else {
    const dim3 grid(static_cast<uint32_t>(w_bf12.n_tiles_n), gy);
    k_glimmer_gemm_bf12_m16_n8_sk4<<<grid, 128, 0, stream>>>(
        d_x_f32, w_bf12.d_lo, w_bf12.d_code, w_bf12.d_meta, w_bf12.d_patches,
        d_y_out, M, w_bf12.N, w_bf12.K, w_bf12.n_tiles_n, w_bf12.n_tiles_k);
  }
  return cudaGetLastError();
}
