// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/glimmer/strata_glimmer_cublaslt_nvfp4.cuh (inside namespace glimmer_cublaslt_nvfp4).
// =============================================================================
// Constants & Glimmer 1.5 Exact Shape Tables
// =============================================================================

static constexpr int32_t kNvfp4BlockSize   = 16;
static constexpr float   kNvfp4GlobalDenom = 2688.0f;  // 6.0 (E2M1 max) * 448.0 (UE4M3 max)
static constexpr float   kNvfp4MinScale2   = 1e-12f;
static constexpr size_t  kDefaultWorkspaceBytes = 32ull * 1024ull * 1024ull;   // 32 MiB
static constexpr size_t  kSm120WorkspaceBytes    = 128ull * 1024ull * 1024ull;  // 128 MiB (unlocks split-K for GateUp & LMHead)

// Optional env override NEUTR_SM120_WS_MB (0..512 MiB) to sweep non-split-K vs split-K.
inline size_t resolve_sm120_workspace_bytes(size_t default_bytes = kSm120WorkspaceBytes) noexcept {
  if (const char* ev = std::getenv("NEUTR_SM120_WS_MB")) {
    char* endp = nullptr;
    const long mb = std::strtol(ev, &endp, 10);
    if (endp != ev && mb >= 0 && mb <= 512) {
      return static_cast<size_t>(mb) << 20;
    }
  }
  return default_bytes;
}
static constexpr float   kDefaultAttnStaticS2   = 0.0f;    // Wave 10.6: 0.0f = 1-pass rowwise dynamic d_row_s2[m] (row-invariant, 0 underflow, 0 clip!)
static constexpr int32_t kMaxAmaxReduceBlocks   = 256;

struct GlimmerShapeSpec {
  const char* name;
  int32_t     N;
  int32_t     K;
};

static constexpr GlimmerShapeSpec kGlimmer15Shapes[] = {
    {"QKV",     7168,   6656},
    {"QKVGate", 8704,   6656},
    {"O",       6656,   4096},
    {"GateUp",  39936,  6656},
    {"Down",    6656,   19968},
    {"LMHead",  202048, 6656},
    {"LM64K",   65536,  6656},
};

static constexpr int32_t kGlimmer15MBuckets[] = {
    16, 32, 48, 64, 128, 256, 512, 1024, 2048, 4096
};

static constexpr GlimmerShapeSpec kDFlash2Shapes[] = {
    {"DF2_FC",     6656,   33280},
    {"DF2_KVView", 2048,   6656},
    {"DF2_QKV",    6144,   6656},
    {"DF2_O",      6656,   4096},
    {"DF2_GateUp", 39936,  6656},
    {"DF2_Down",   6656,   19968},
    {"DF2_LMHead", 202048, 6656},
};

static constexpr int32_t kDFlash2MBuckets[] = {
    16, 32, 48, 64, 128, 256, 512
};

// =============================================================================
// F8_128x4 Swizzled Scale Layout Geometry (CUTLASS Sm1xxBlockScaledBasicChunk
// & cuBLASLt CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3 exact bijection)
// =============================================================================
// For matrix [rows, K] (K multiple of 16, innermost contiguous):
//   - K_scales    = K / 16
//   - num_r_tiles = ceil(rows / 128)
//   - num_k_tiles = ceil(K_scales / 4)
//   - Total bytes = num_r_tiles * num_k_tiles * 512
//   - Within each 512-byte (128 x 4) atom:
//       r_sub = row % 32          (0..31, stride 16 bytes)
//       r_grp = (row % 128) / 32  (0..3,  stride  4 bytes)
//       k_sub = k_blk % 4         (0..3,  stride  1 byte)
//     byte_offset = (row_tile * num_k_tiles + k_tile) * 512
//                 + r_sub * 16 + r_grp * 4 + k_sub

__host__ __device__ __forceinline__ int32_t pad_m_16(int32_t M) noexcept {
  return (M <= 0) ? 16 : ((M + 15) & ~15);
}

__host__ __device__ __forceinline__ int32_t pad_rows_128(int32_t rows) {
  return (rows + 127) & ~127;
}

__host__ __device__ __forceinline__ int32_t sf_128x4_k_tiles(int32_t K) {
  const int32_t k_scales = K >> 4;
  return (k_scales + 3) >> 2;
}

__host__ __device__ __forceinline__ size_t sf_128x4_bytes(int32_t rows, int32_t K) {
  const size_t r_tiles = static_cast<size_t>(pad_rows_128(rows) >> 7);
  const size_t k_tiles = static_cast<size_t>(sf_128x4_k_tiles(K));
  return r_tiles * k_tiles * 512ull;
}

__host__ __device__ __forceinline__ size_t sf_128x4_word_offset(
    int32_t row, int32_t k_tile, size_t num_k_tiles) {
  const size_t row_tile = static_cast<size_t>(row >> 7);
  const size_t r_grp    = static_cast<size_t>((row >> 5) & 3);
  const size_t r_sub    = static_cast<size_t>(row & 31);
  // 128 uint32_t words per 512-byte atom; 4 words per r_sub row; word = r_grp
  return (row_tile * num_k_tiles + static_cast<size_t>(k_tile)) * 128ull
       + r_sub * 4ull + r_grp;
}

__host__ __device__ __forceinline__ size_t sf_128x4_byte_offset(
    int32_t row, int32_t k_blk, size_t num_k_tiles) {
  return sf_128x4_word_offset(row, k_blk >> 2, num_k_tiles) * 4ull
       + static_cast<size_t>(k_blk & 3);
}

// =============================================================================
// Device / Host FP8 UE4M3 & FP4 E2M1 Exact Conversion Primitives
// =============================================================================

namespace detail {

__host__ __device__ __forceinline__ float ue4m3_to_f32_ref(uint8_t b) {
  const int e = (b >> 3) & 0x0F;
  const int m = b & 0x07;
  if (e == 15 && m == 7) return 0.0f;
  const float v = (e == 0) ? ldexpf(static_cast<float>(m), -9)
                           : ldexpf(1.0f + static_cast<float>(m) * 0.125f, e - 7);
  return (b & 0x80u) ? -v : v;
}

__host__ __device__ __forceinline__ float e2m1_to_f32_ref(uint8_t nib) {
  static constexpr float kLut[16] = {
      0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
     -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
  };
  return kLut[nib & 0x0Fu];
}

__host__ __device__ __forceinline__ uint8_t f32_to_ue4m3_host_ref(float v) {
  if (!(v > 0.0f)) return 0u;
  if (v >= 448.0f) return 0x7Eu;
  if (v < 0.015625f) {
    int m = static_cast<int>(lrintf(v * 512.0f));
    if (m <= 0) return 0u;
    if (m >= 8) return 0x08u;
    return static_cast<uint8_t>(m);
  }
  uint32_t bits = 0u;
  std::memcpy(&bits, &v, sizeof(bits));
  int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127 + 7;
  const uint32_t frac = bits & 0x7FFFFFu;
  uint32_t m3 = frac >> 20;
  const uint32_t rem = frac & 0xFFFFFu;
  // Round-to-nearest-even (RTNE)
  if (rem > 0x80000u || (rem == 0x80000u && (m3 & 1u))) {
    ++m3;
    if (m3 >= 8u) {
      m3 = 0u;
      ++exp;
    }
  }
  if (exp <= 0) return 0u;
  if (exp > 15 || (exp == 15 && m3 >= 6u)) return 0x7Eu;
  return static_cast<uint8_t>((exp << 3) | (m3 & 7u));
}

__device__ __forceinline__ uint8_t f32_to_ue4m3_dev(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  if (!(v > 0.0f)) return 0u;
  return static_cast<uint8_t>(
      __nv_cvt_float_to_fp8(fminf(v, 448.0f), __NV_SATFINITE, __NV_E4M3));
#else
  if (!(v > 0.0f)) return 0u;
  if (v >= 448.0f) return 0x7Eu;
  if (v < 0.015625f) {
    int m = __float2int_rn(v * 512.0f);
    if (m <= 0) return 0u;
    if (m >= 8) return 0x08u;
    return static_cast<uint8_t>(m);
  }
  uint32_t bits = __float_as_uint(v);
  int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127 + 7;
  uint32_t m3 = (bits >> 20) & 7u;
  const uint32_t rem = bits & 0xFFFFFu;
  if (rem > 0x80000u || (rem == 0x80000u && (m3 & 1u))) {
    ++m3;
    if (m3 >= 8u) {
      m3 = 0u;
      ++exp;
    }
  }
  if (exp <= 0) return 0u;
  if (exp > 15 || (exp == 15 && m3 >= 6u)) return 0x7Eu;
  return static_cast<uint8_t>((exp << 3) | (m3 & 7u));
#endif
}

__device__ __forceinline__ float ue4m3_to_f32_dev(uint8_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  return __half2float(__half(__nv_cvt_fp8_to_halfraw(b, __NV_E4M3)));
#else
  return ue4m3_to_f32_ref(b);
#endif
}

// Hardware Blackwell sm_120a/sm_121a FP32x2 -> E2M1x2
// Low nibble = v_lo, High nibble = v_hi.
__device__ __forceinline__ uint8_t f32x2_to_e2m1x2_hw(float v_lo, float v_hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__)) && \
    defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
  uint16_t out16 = 0u;
  asm("{ .reg .b8 tmp; "
      "cvt.rn.satfinite.e2m1x2.f32 tmp, %2, %1; "
      "cvt.u16.u8 %0, tmp; }"
      : "=h"(out16)
      : "f"(v_lo), "f"(v_hi));
  return static_cast<uint8_t>(out16 & 0xFFu);
#else
  auto quant_nib = [](float v) -> uint8_t {
    const float a = fabsf(v);
    if (!(a >= 0.0f)) return 0u;  // Map NaN to 0 instead of saturating to 6.0
    const uint8_t s = (v < 0.0f) ? 8u : 0u;
    // RTNE tie thresholds for {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
    const uint8_t c = (a <= 0.25f) ? 0u :
                      (a <  0.75f) ? 1u :
                      (a <= 1.25f) ? 2u :
                      (a <  1.75f) ? 3u :
                      (a <= 2.50f) ? 4u :
                      (a <  3.50f) ? 5u :
                      (a <= 5.00f) ? 6u : 7u;
    return static_cast<uint8_t>(s | c);
  };
  return static_cast<uint8_t>(quant_nib(v_lo) | (quant_nib(v_hi) << 4));
#endif
}

__device__ __forceinline__ void quant_block16_nvfp4(
    const float v[16], float inv_s2, uint2& q_out, uint8_t& sc_out) {
  float am = 0.0f;
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    am = fmaxf(am, fabsf(v[i]));
  }
  const uint8_t sc8 = f32_to_ue4m3_dev(am * (1.0f / 6.0f) * inv_s2);
  const float scf = ue4m3_to_f32_dev(sc8);
  const float inv = (scf > 0.0f) ? (inv_s2 / scf) : 0.0f;

  const uint32_t p0 =
      static_cast<uint32_t>(f32x2_to_e2m1x2_hw(v[0] * inv, v[1] * inv)) |
      (static_cast<uint32_t>(f32x2_to_e2m1x2_hw(v[2] * inv, v[3] * inv)) << 8) |
      (static_cast<uint32_t>(f32x2_to_e2m1x2_hw(v[4] * inv, v[5] * inv)) << 16) |
      (static_cast<uint32_t>(f32x2_to_e2m1x2_hw(v[6] * inv, v[7] * inv)) << 24);
  const uint32_t p1 =
      static_cast<uint32_t>(f32x2_to_e2m1x2_hw(v[8]  * inv, v[9]  * inv)) |
      (static_cast<uint32_t>(f32x2_to_e2m1x2_hw(v[10] * inv, v[11] * inv)) << 8) |
      (static_cast<uint32_t>(f32x2_to_e2m1x2_hw(v[12] * inv, v[13] * inv)) << 16) |
      (static_cast<uint32_t>(f32x2_to_e2m1x2_hw(v[14] * inv, v[15] * inv)) << 24);

  q_out  = make_uint2(p0, p1);
  sc_out = sc8;
}

__device__ __forceinline__ void load16_bf16_as_f32(const __nv_bfloat16* ptr, float out[16]) {
  const uint4* u4 = reinterpret_cast<const uint4*>(ptr);
  const uint4 u0 = __ldg(u4 + 0);
  const uint4 u1 = __ldg(u4 + 1);
  const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.x));
  const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.y));
  const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.z));
  const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.w));
  const float2 f4 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.x));
  const float2 f5 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.y));
  const float2 f6 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.z));
  const float2 f7 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.w));
  out[0]  = f0.x; out[1]  = f0.y; out[2]  = f1.x; out[3]  = f1.y;
  out[4]  = f2.x; out[5]  = f2.y; out[6]  = f3.x; out[7]  = f3.y;
  out[8]  = f4.x; out[9]  = f4.y; out[10] = f5.x; out[11] = f5.y;
  out[12] = f6.x; out[13] = f6.y; out[14] = f7.x; out[15] = f7.y;
}

__device__ __forceinline__ void load16_f32(const float* ptr, float out[16]) {
  const float4* f4 = reinterpret_cast<const float4*>(ptr);
  const float4 v0 = __ldg(f4 + 0);
  const float4 v1 = __ldg(f4 + 1);
  const float4 v2 = __ldg(f4 + 2);
  const float4 v3 = __ldg(f4 + 3);
  out[0]  = v0.x; out[1]  = v0.y; out[2]  = v0.z; out[3]  = v0.w;
  out[4]  = v1.x; out[5]  = v1.y; out[6]  = v1.z; out[7]  = v1.w;
  out[8]  = v2.x; out[9]  = v2.y; out[10] = v2.z; out[11] = v2.w;
  out[12] = v3.x; out[13] = v3.y; out[14] = v3.z; out[15] = v3.w;
}

__device__ __forceinline__ void pdl_wait() {
#if defined(GLIMMER_ENABLE_PDL) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(GLIMMER_ENABLE_PDL) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

template <typename KernelT, typename... Args>
inline cudaError_t launch_pdl(
    KernelT kernel, dim3 grid, dim3 block, size_t smem, cudaStream_t stream, Args... args) {
#ifdef GLIMMER_ENABLE_PDL
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim          = grid;
  cfg.blockDim         = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream           = stream;
  cfg.attrs            = &attr;
  cfg.numAttrs         = 1;
  return cudaLaunchKernelEx(&cfg, kernel, args...);
#else
  kernel<<<grid, block, smem, stream>>>(args...);
  return cudaGetLastError();
#endif
}

static constexpr float kTopKNegInf = -3.402823466e+38f;

struct alignas(8) TopKValIdx {
  float   val;
  int32_t idx;
};
static_assert(sizeof(TopKValIdx) == 8, "TopKValIdx must be 8 bytes");

// Strict IEEE-754 total order: larger finite value wins; exact ties (-0.0 == +0.0) break to smaller idx.
__host__ __device__ __forceinline__ bool topk_is_better(
    float va, int32_t ia, float vb, int32_t ib) noexcept {
  if (ib < 0) return (ia >= 0);
  if (ia < 0) return false;
  const bool na = (va != va);
  const bool nb = (vb != vb);
  if (na | nb) return (!na && nb) || (na && nb && ia < ib);
  return (va > vb) || (va == vb && ia < ib);
}

// Register-only warp-sorted Top-K (K <= 32, 1 slot/lane, 0 local arrays -> 0B spills).
__device__ __forceinline__ void warp_insert_batch_32(
    float& v0, int32_t& i0,
    float cand_v, int32_t cand_i,
    int k_lane, int lane) noexcept {
  float   tv = __shfl_sync(0xFFFFFFFFu, v0, k_lane);
  int32_t ti = __shfl_sync(0xFFFFFFFFu, i0, k_lane);
  uint32_t mask = __ballot_sync(0xFFFFFFFFu, topk_is_better(cand_v, cand_i, tv, ti));
  while (mask != 0u) {
    const int src = __ffs(static_cast<int>(mask)) - 1;
    mask &= (mask - 1u);
    const float   cv = __shfl_sync(0xFFFFFFFFu, cand_v, src);
    const int32_t ci = __shfl_sync(0xFFFFFFFFu, cand_i, src);
    if (!topk_is_better(cv, ci, tv, ti)) continue;
    const uint32_t m0 = __ballot_sync(0xFFFFFFFFu, topk_is_better(cv, ci, v0, i0));
    if (m0 != 0u) {
      const int pos = __ffs(static_cast<int>(m0)) - 1;
      const float   pv = __shfl_up_sync(0xFFFFFFFFu, v0, 1);
      const int32_t pi = __shfl_up_sync(0xFFFFFFFFu, i0, 1);
      if (lane == pos)     { v0 = cv; i0 = ci; }
      else if (lane > pos) { v0 = pv; i0 = pi; }
      tv = __shfl_sync(0xFFFFFFFFu, v0, k_lane);
      ti = __shfl_sync(0xFFFFFFFFu, i0, k_lane);
    }
  }
}

// Register-only warp-sorted Top-K (33 <= K <= 64, 2 slots/lane, 0 local arrays -> 0B spills).
__device__ __forceinline__ void warp_insert_batch_64(
    float& v0, int32_t& i0,
    float& v1, int32_t& i1,
    float cand_v, int32_t cand_i,
    int k_lane, int lane) noexcept {
  float   tv = __shfl_sync(0xFFFFFFFFu, v1, k_lane);
  int32_t ti = __shfl_sync(0xFFFFFFFFu, i1, k_lane);
  uint32_t mask = __ballot_sync(0xFFFFFFFFu, topk_is_better(cand_v, cand_i, tv, ti));
  while (mask != 0u) {
    const int src = __ffs(static_cast<int>(mask)) - 1;
    mask &= (mask - 1u);
    const float   cv = __shfl_sync(0xFFFFFFFFu, cand_v, src);
    const int32_t ci = __shfl_sync(0xFFFFFFFFu, cand_i, src);
    if (!topk_is_better(cv, ci, tv, ti)) continue;
    const uint32_t m0 = __ballot_sync(0xFFFFFFFFu, topk_is_better(cv, ci, v0, i0));
    if (m0 != 0u) {
      const int pos = __ffs(static_cast<int>(m0)) - 1;
      const float   carry_v = __shfl_sync(0xFFFFFFFFu, v0, 31);
      const int32_t carry_i = __shfl_sync(0xFFFFFFFFu, i0, 31);
      const float   pv0 = __shfl_up_sync(0xFFFFFFFFu, v0, 1);
      const int32_t pi0 = __shfl_up_sync(0xFFFFFFFFu, i0, 1);
      const float   pv1 = __shfl_up_sync(0xFFFFFFFFu, v1, 1);
      const int32_t pi1 = __shfl_up_sync(0xFFFFFFFFu, i1, 1);
      if (lane == 0)       { v1 = carry_v; i1 = carry_i; }
      else                 { v1 = pv1;     i1 = pi1;     }
      if (lane == pos)     { v0 = cv;      i0 = ci;      }
      else if (lane > pos) { v0 = pv0;     i0 = pi0;     }
      tv = __shfl_sync(0xFFFFFFFFu, v1, k_lane);
      ti = __shfl_sync(0xFFFFFFFFu, i1, k_lane);
    } else {
      const uint32_t m1 = __ballot_sync(0xFFFFFFFFu, topk_is_better(cv, ci, v1, i1));
      if (m1 != 0u) {
        const int pos = __ffs(static_cast<int>(m1)) - 1;
        const float   pv1 = __shfl_up_sync(0xFFFFFFFFu, v1, 1);
        const int32_t pi1 = __shfl_up_sync(0xFFFFFFFFu, i1, 1);
        if (lane == pos)     { v1 = cv;  i1 = ci;  }
        else if (lane > pos) { v1 = pv1; i1 = pi1; }
        tv = __shfl_sync(0xFFFFFFFFu, v1, k_lane);
        ti = __shfl_sync(0xFFFFFFFFu, i1, k_lane);
      }
    }
  }
}

__device__ __forceinline__ float warp_reduce_max(float v) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
  }
  return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
  }
  return v;
}

__device__ __forceinline__ uint32_t unpack_p6_4(uint32_t w24, uint32_t bo4) {
  const uint32_t c4 = (w24 & 0x3Fu)
                    | ((w24 & 0xFC0u) << 2)
                    | ((w24 & 0x3F000u) << 4)
                    | ((w24 & 0xFC0000u) << 6);
  return c4 + bo4;
}

// Coalesced zero-fill for non-live rows [live_rows, 128) in F8_128x4 row_tile == 0.
// Strictly disjoint from live rows [0, live_rows) when live_rows <= 32:
//   local_w = w & 127 => r_sub = local_w >> 2 (0..31), r_grp = local_w & 3 (0..3).
__device__ __forceinline__ void zero_sf_row0_tail_coalesced(
    uint32_t* __restrict__ dst_sf_128x4,
    int32_t num_k_tiles,
    int32_t live_rows,
    int32_t z_cta,
    int32_t z_stride,
    int32_t tid) {
  const size_t total_words = static_cast<size_t>(num_k_tiles) * 128ull;
  const size_t z_base = static_cast<size_t>(z_cta) * 256ull + static_cast<size_t>(tid);
  const size_t z_step = static_cast<size_t>(z_stride) * 256ull;
  for (size_t w = z_base; w < total_words; w += z_step) {
    const int32_t local_w = static_cast<int32_t>(w & 127ull);
    if ((local_w & 3) != 0 || (local_w >> 2) >= live_rows) {
      dst_sf_128x4[w] = 0u;
    }
  }
}

}  // namespace detail

// =============================================================================
// Public Data Structures
// =============================================================================

// Weight matrix in cuBLASLt-native NVFP4 format:
//   - d_q:  [N, K/2] row-major packed E2M1 (== col-major [K, N], ld=K)
//   - d_sf: F8_128x4 swizzled UE4M3 block-16 scales (sf_128x4_bytes(N, K))
struct CublasLtNvfp4Weight {
  uint8_t* d_q          = nullptr;
  uint8_t* d_sf_128x4   = nullptr;
  int32_t  N            = 0;
  int32_t  K            = 0;
  float    scale_2      = 1.0f;    // primary tensor scale_2 (or segment 0 scale_2)
  float    scale_2_seg1 = 1.0f;    // optional segment 1 scale_2 (e.g. Up in GateUp)
  float    input_scale  = 0.0f;    // optional calibrated static activation scale_2
  uint8_t  has_two_segs = 0u;      // 1 if GateUp has distinct scale_2 for Gate & Up
  uint8_t  num_segments = 1u;      // 1..4 segments (QKV=3, QKVGate=4, GateUp=2)
  int32_t  seg_end[4]   = {0, 0, 0, 0};
  float    seg_s2[4]    = {1.0f, 1.0f, 1.0f, 1.0f};
  uint8_t  owns_q       = 0u;
  uint8_t  owns_sf      = 0u;

  void set_segments(uint8_t n_segs, const int32_t* ends, const float* s2s) noexcept {
    if (n_segs <= 1u || !ends || !s2s) {
      num_segments = 1u;
      seg_end[0] = N;
      seg_s2[0]  = scale_2;
      return;
    }
    num_segments = (n_segs > 4u) ? 4u : n_segs;
    for (uint8_t i = 0; i < num_segments; ++i) {
      seg_end[i] = ends[i];
      seg_s2[i]  = s2s[i];
    }
    scale_2      = seg_s2[0];
    scale_2_seg1 = (num_segments >= 2u) ? seg_s2[1] : seg_s2[0];
    has_two_segs = (num_segments == 2u) ? 1u : 0u;
  }

  size_t q_bytes() const {
    return static_cast<size_t>(N) * static_cast<size_t>(K >> 1);
  }
  size_t sf_bytes() const {
    return sf_128x4_bytes(N, K);
  }
  size_t total_bytes() const {
    return q_bytes() + sf_bytes();
  }
};

// Activation matrix in cuBLASLt-native NVFP4 format:
//   - d_q:       [max_M, K/2] row-major packed E2M1 (== col-major [K, M], ld=K)
//   - d_sf_128x4: F8_128x4 swizzled UE4M3 block-16 scales (sf_128x4_bytes(max_M, K))
//   - d_s2:      device scalar float holding dynamic activation scale_2 (graph safe)
//   - d_alpha:   per-activation device scalar float holding s2 * weight_scale_2 (graph safe)
struct CublasLtNvfp4Act {
  uint8_t* d_q        = nullptr;
  uint8_t* d_sf_128x4 = nullptr;
  float*   d_s2       = nullptr;   // device float[1]
  float*   d_alpha    = nullptr;   // device float[1]
  int32_t  max_M      = 0;
  int32_t  K          = 0;

  cudaError_t allocate(int32_t max_m, int32_t k) {
    free_buffers();
    if (max_m <= 0 || k <= 0 || (k & 15) != 0) return cudaErrorInvalidValue;
    max_M = max_m;
    K     = k;
    cudaError_t err = cudaMalloc(&d_q, static_cast<size_t>(max_m) * static_cast<size_t>(k >> 1));
    if (err != cudaSuccess) { free_buffers(); return err; }
    err = cudaMalloc(&d_sf_128x4, sf_128x4_bytes(max_m, k));
    if (err != cudaSuccess) { free_buffers(); return err; }
    err = cudaMalloc(&d_s2, sizeof(float));
    if (err != cudaSuccess) { free_buffers(); return err; }
    err = cudaMalloc(&d_alpha, sizeof(float));
    if (err != cudaSuccess) { free_buffers(); return err; }
    // P1-2: Zero-init activation buffers so uninitialized 0xFF (UE4M3 NaN) never enters autotune_layer0.
    (void)cudaMemset(d_q, 0, static_cast<size_t>(max_m) * static_cast<size_t>(k >> 1));
    (void)cudaMemset(d_sf_128x4, 0, sf_128x4_bytes(max_m, k));
    (void)cudaMemset(d_s2, 0, sizeof(float));
    (void)cudaMemset(d_alpha, 0, sizeof(float));
    return cudaSuccess;
  }

  // Non-owning view with smaller K <= this->K (e.g., O_proj K=4096 sharing H=6656 buffer)
  CublasLtNvfp4Act view_for_k(int32_t k) const noexcept {
    CublasLtNvfp4Act v{};
    if (k > 0 && k <= K && (k & 15) == 0) {
      v.d_q        = d_q;
      v.d_sf_128x4 = d_sf_128x4;
      v.d_s2       = d_s2;
      v.d_alpha    = d_alpha;
      v.max_M      = max_M;
      v.K          = k;
    }
    return v;
  }

  void free_buffers() {
    if (d_q)        { cudaFree(d_q);        d_q = nullptr; }
    if (d_sf_128x4) { cudaFree(d_sf_128x4); d_sf_128x4 = nullptr; }
    if (d_s2)       { cudaFree(d_s2);       d_s2 = nullptr; }
    if (d_alpha)    { cudaFree(d_alpha);    d_alpha = nullptr; }
    max_M = 0;
    K     = 0;
  }
};

