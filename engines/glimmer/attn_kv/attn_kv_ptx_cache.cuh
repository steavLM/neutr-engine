// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/glimmer/strata_glimmer_attn_kv.cuh (inside namespace glimmer_attn).
// =============================================================================
// 1. Canonical Muse Glimmer 1.5 Constants & Layer Schedule
// =============================================================================

static constexpr int32_t kHidden          = GLIMMER_HIDDEN_SIZE;        // 6656
static constexpr int32_t kNumLayers       = GLIMMER_NUM_LAYERS;         // 52
static constexpr int32_t kNumSwaLayers    = 39;                         // il % 4 != 3
static constexpr int32_t kNumGlobalLayers = 13;                         // il % 4 == 3
static constexpr int32_t kHq              = GLIMMER_NUM_HEADS;          // 32
static constexpr int32_t kHkv             = GLIMMER_NUM_KV_HEADS;       // 2
static constexpr int32_t kGqaRatio        = GLIMMER_GQA_GROUPS;         // 16
static constexpr int32_t kHd              = GLIMMER_HEAD_DIM;           // 128
static constexpr int32_t kQDim            = GLIMMER_ATTN_Q_DIM;         // 4096
static constexpr int32_t kKvDim           = GLIMMER_ATTN_KV_DIM;        // 256
static constexpr int32_t kQkvGateDim      = kQDim + kKvDim + kKvDim + kQDim; // 8704
static constexpr int32_t kSwaWindow       = GLIMMER_SLIDING_WINDOW;     // 2048
static constexpr int32_t kSwaMask         = kSwaWindow - 1;             // 2047
static constexpr int32_t kSwaBlocks       = kSwaWindow >> 4;            // 128 superblocks of 16
static constexpr int32_t kSwaBlockMask    = kSwaBlocks - 1;             // 127
static constexpr int32_t kMaxSlots        = 64;
static constexpr int32_t kMaxSplits       = 64;

static constexpr float   kRopeTheta       = GLIMMER_ROPE_THETA_LOCAL;   // 500000.0f
static constexpr float   kQkScaleFactor   = GLIMMER_QK_SCALE_FACTOR;    // 3.87f
static constexpr float   kAttnScale       = 0.3420629032064132f;        // 3.87 / sqrt(128)
static constexpr float   kLog2E           = 1.4426950408889634f;
static constexpr float   kRmsEps          = GLIMMER_RMS_NORM_EPS;       // 1e-5f
static constexpr float   kPostNormEps     = GLIMMER_POST_NORM_EPS;      // 1e-8f
static constexpr float   kNvfp4Denom      = GLIMMER_NVFP4_GLOBAL_DENOM; // 2688.0f
static constexpr float   kFp8E4M3Max      = 448.0f;
static constexpr float   kFp8E4M3MinSub   = 0.001953125f;               // 2^-9

__host__ __device__ __forceinline__ bool is_global_layer(int32_t il) {
  return (il & 3) == 3;
}
__host__ __device__ __forceinline__ int32_t global_layer_idx(int32_t il) {
  return il >> 2;  // 3->0, 7->1, ..., 51->12
}
__host__ __device__ __forceinline__ int32_t swa_layer_idx(int32_t il) {
  return il - (il >> 2);  // 0->0, 1->1, 2->2, 4->3, ..., 50->38
}

// =============================================================================
// 2. Blackwell sm_121a PTX Primitives (PDL, FP4 E2M1, FP8 E4M3FN, MMA m16n8k16)
// =============================================================================

__device__ __forceinline__ void pdl_wait_prior() {
#if defined(GLIMMER_ENABLE_PDL) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(GLIMMER_ENABLE_PDL) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

// Streaming evict-first KV loads (Blackwell sm_120a / sm_121a + portable __ldg fallback)
__device__ __forceinline__ uint64_t l2_evict_first_policy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  uint64_t pol = 0ull;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  return pol;
#else
  return 0ull;
#endif
}

__device__ __forceinline__ uint4 ld_kv_ef_u4(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  const uint64_t pol = l2_evict_first_policy();
  uint4 v;
  asm("ld.global.nc.L1::evict_first.L2::256B.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(p), "l"(pol));
  return v;
#else
  return __ldg(reinterpret_cast<const uint4*>(p));
#endif
}

__device__ __forceinline__ uint16_t ld_kv_ef_u16(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  const uint64_t pol = l2_evict_first_policy();
  uint16_t v;
  asm("ld.global.nc.L1::evict_first.L2::256B.L2::cache_hint.u16 %0, [%1], %2;"
      : "=h"(v)
      : "l"(p), "l"(pol));
  return v;
#else
  return __ldg(reinterpret_cast<const uint16_t*>(p));
#endif
}

template <typename KernelFn, typename... Args>
static inline void launch_kernel_pdl(
    KernelFn kernel, dim3 grid, dim3 block, size_t smem, cudaStream_t stream, Args... args) {
#if defined(GLIMMER_ENABLE_PDL)
  if (glimmer_hw::glimmer_device_profile().has_pdl_tma) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    (void)cudaLaunchKernelEx(&cfg, kernel, args...);
    return;
  }
#endif
  kernel<<<grid, block, smem, stream>>>(args...);
}

__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 v) {
  return __bfloat162float(v);
}

__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float v) {
  return __float2bfloat16_rn(v);
}

__device__ __forceinline__ __half bf16_to_f16_clamped(__nv_bfloat16 v) {
  const float f = __bfloat162float(v);
  // Preserve NaN rather than laundering it to -65504.0f (W10-P1-4)
  const float c = (f != f) ? f : fminf(fmaxf(f, -65504.0f), 65504.0f);
  return __float2half_rn(c);
}

__device__ __forceinline__ __half2 bf16x2_to_f16x2_clamped(__nv_bfloat162 v) {
  const float2 f = __bfloat1622float2(v);
  // Preserve NaN rather than laundering it to -65504.0f (W10-P1-4)
  const float c0 = (f.x != f.x) ? f.x : fminf(fmaxf(f.x, -65504.0f), 65504.0f);
  const float c1 = (f.y != f.y) ? f.y : fminf(fmaxf(f.y, -65504.0f), 65504.0f);
  return __floats2half2_rn(c0, c1);
}

__device__ __forceinline__ float fast_sigmoid(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
  }
  return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
  }
  return v;
}

// Convert positive float in [0, 448] to FP8 E4M3FN byte (RTNE, satfinite).
__device__ __forceinline__ uint8_t f32_to_ue4m3_rtne(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  if (!(v > 0.0f)) return 0u;
  return static_cast<uint8_t>(
      __nv_cvt_float_to_fp8(fminf(v, kFp8E4M3Max), __NV_SATFINITE, __NV_E4M3));
#else
  if (!(v > 0.0f)) return 0u;
  if (v >= kFp8E4M3Max) return 0x7Eu;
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
    if (m3 >= 8u) { m3 = 0u; exp += 1; }
  }
  if (exp <= 0) return 0u;
  if (exp > 15 || (exp == 15 && m3 >= 6u)) return 0x7Eu;
  return static_cast<uint8_t>((exp << 3) | (m3 & 7u));
#endif
}

// Hardware PTX: decode 2 packed FP8 E4M3FN bytes (lo -> .x, hi -> .y) to half2 in 1 instruction.
__device__ __forceinline__ __half2 ue4m3x2_to_half2(uint16_t packed_two_bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint32_t out_u32;
  asm("{cvt.rn.f16x2.e4m3x2 %0, %1;}\n" : "=r"(out_u32) : "h"(packed_two_bytes));
  __half2 res;
  memcpy(&res, &out_u32, sizeof(res));
  return res;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t b0 = static_cast<uint32_t>(packed_two_bytes & 0xFFu);
  const uint32_t b1 = static_cast<uint32_t>(packed_two_bytes >> 8);
  const uint32_t u0 = b0 & 0x7Fu;
  const uint32_t u1 = b1 & 0x7Fu;
  const uint32_t h0 = (u0 == 0x7Fu) ? 0u : (((b0 & 0x80u) << 8) | (u0 << 7));
  const uint32_t h1 = (u1 == 0x7Fu) ? 0u : (((b1 & 0x80u) << 8) | (u1 << 7));
  uint32_t out_u32;
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(out_u32) : "r"(h0 | (h1 << 16)), "r"(0x5C005C00u));
  __half2 res;
  memcpy(&res, &out_u32, sizeof(res));
  return res;
#else
  auto dec = [](uint8_t b) -> float {
    const int e = (b >> 3) & 0x0F;
    const int m = b & 0x07;
    if (e == 15 && m == 7) return 0.0f;
    const float v = (e == 0) ? ldexpf(static_cast<float>(m), -9)
                             : ldexpf(1.0f + static_cast<float>(m) * 0.125f, e - 7);
    return (b & 0x80u) ? -v : v;
  };
  return __floats2half2_rn(dec(packed_two_bytes & 0xFFu), dec((packed_two_bytes >> 8) & 0xFFu));
#endif
}

// Broadcast 1 FP8 E4M3FN byte to both lanes of half2 in 1 hardware instruction.
__device__ __forceinline__ __half2 ue4m3_broadcast_half2(uint8_t sc8) {
  const uint16_t dup = static_cast<uint16_t>(sc8) | (static_cast<uint16_t>(sc8) << 8);
  return ue4m3x2_to_half2(dup);
}

__device__ __forceinline__ float ue4m3_to_f32(uint8_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  return __half2float(__nv_cvt_fp8_to_halfraw(b, __NV_E4M3));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t u = static_cast<uint32_t>(b & 0x7Fu);
  if (u == 0x7Fu) return 0.0f;
  const uint16_t raw_h = static_cast<uint16_t>((static_cast<uint32_t>(b & 0x80u) << 8) | (u << 7));
  float f;
  asm("{ .reg .b16 h; mov.b16 h, %1; cvt.f32.f16 %0, h; }" : "=f"(f) : "h"(raw_h));
  return f * 256.0f;
#else
  const int e = (b >> 3) & 0x0F;
  const int m = b & 0x07;
  if (e == 15 && m == 7) return 0.0f;
  const float v = (e == 0) ? ldexpf(static_cast<float>(m), -9)
                           : ldexpf(1.0f + static_cast<float>(m) * 0.125f, e - 7);
  return (b & 0x80u) ? -v : v;
#endif
}

// Hardware PTX: pack 2 floats (v_lo -> low nibble, v_hi -> high nibble) into FP4 E2M1x2.
__device__ __forceinline__ uint8_t f32x2_to_e2m1x2(float v_lo, float v_hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__)) && \
    defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
  uint16_t storage;
  asm("{ .reg .b8 tmp;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 tmp, %2, %1;\n"
      "  cvt.u16.u8 %0, tmp; }\n"
      : "=h"(storage)
      : "f"(v_lo), "f"(v_hi));
  return static_cast<uint8_t>(storage & 0xFFu);
#else
  auto nib = [](float v) -> uint8_t {
    const float a = fabsf(v);
    if (!(a >= 0.0f)) return 0u;  // Map NaN to 0
    const uint8_t s = (v < 0.0f) ? 8u : 0u;
    const uint8_t c = (a <= 0.25f) ? 0u : (a < 0.75f) ? 1u : (a <= 1.25f) ? 2u :
                      (a <  1.75f) ? 3u : (a <= 2.50f) ? 4u : (a <  3.50f) ? 5u :
                      (a <= 5.00f) ? 6u : 7u;
    return s | c;
  };
  return static_cast<uint8_t>(nib(v_lo) | (nib(v_hi) << 4));
#endif
}

// Hardware PTX: unpack 1 FP4 E2M1x2 byte (lo -> .x, hi -> .y) to half2 in 1 instruction.
__device__ __forceinline__ __half2 e2m1x2_to_half2(uint8_t packed_byte) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__)) && \
    defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
  uint32_t h2_u32;
  uint16_t tmp = static_cast<uint16_t>(packed_byte);
  asm("{ .reg .b8 b0, b1;\n"
      "  mov.b16 {b0, b1}, %1;\n"
      "  cvt.rn.f16x2.e2m1x2 %0, b0; }\n"
      : "=r"(h2_u32)
      : "h"(tmp));
  __half2 res;
  memcpy(&res, &h2_u32, sizeof(res));
  return res;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  // Branchless LUT-free E2M1x2 -> FP16x2 via lop3.b32 + subnormal-preserving mul.rn.f16x2 (0 spills, bit-exact 0..255)
  const uint32_t b32 = static_cast<uint32_t>(packed_byte);
  uint32_t t, raw, h2_u32;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(t) : "r"(b32 << 12), "r"(0x000F0000u), "r"(b32 & 0x0Fu));
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(raw) : "r"(t << 12), "r"(0x80008000u), "r"((t << 9) & 0x0E000E00u));
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(h2_u32) : "r"(raw), "r"(0x74007400u));
  __half2 res;
  memcpy(&res, &h2_u32, sizeof(res));
  return res;
#else
  static constexpr float kLut[16] = {
      0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
     -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f};
  return __floats2half2_rn(kLut[packed_byte & 0xFu], kLut[(packed_byte >> 4) & 0xFu]);
#endif
}

// Quantize a 16-element float block into 8 bytes (uint2) of FP4 E2M1 + 1 byte FP8 E4M3FN scale.
// Exact QAT recipe: RTNE block scale clamped to [2^-9, 448.0] for non-zero blocks (0 for exact zero).
// CEIL_SCALE=false matches ModelOpt/Glimmer QAT RTNE; CEIL_SCALE=true optionally bumps scale up so 6*sc >= amax.
template <bool CEIL_SCALE = false>
__device__ __forceinline__ void quant_block16_nvfp4(
    const float v[16], float inv_s2, uint2& q_out, uint8_t& sc_out) {
  float am = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) am = fmaxf(am, fabsf(v[i]));
  if (am == 0.0f) {
    q_out = make_uint2(0u, 0u);
    sc_out = 0u;
    return;
  }
  const float scaled_am = am * inv_s2;
  const float raw_sc = fminf(fmaxf(__fdiv_rn(scaled_am, 6.0f), kFp8E4M3MinSub), kFp8E4M3Max);
  uint8_t sc8 = f32_to_ue4m3_rtne(raw_sc);
  if (sc8 == 0u) sc8 = 1u;
  float scf = ue4m3_to_f32(sc8);
  if constexpr (CEIL_SCALE) {
    if (sc8 < 0x7Eu && 6.0f * scf < scaled_am) {
      ++sc8;
      scf = ue4m3_to_f32(sc8);
    }
  }
  const float inv = __fdiv_rn(inv_s2, scf);
  const uint32_t p0 =
      static_cast<uint32_t>(f32x2_to_e2m1x2(v[0] * inv, v[1] * inv)) |
      (static_cast<uint32_t>(f32x2_to_e2m1x2(v[2] * inv, v[3] * inv)) << 8) |
      (static_cast<uint32_t>(f32x2_to_e2m1x2(v[4] * inv, v[5] * inv)) << 16) |
      (static_cast<uint32_t>(f32x2_to_e2m1x2(v[6] * inv, v[7] * inv)) << 24);
  const uint32_t p1 =
      static_cast<uint32_t>(f32x2_to_e2m1x2(v[8]  * inv, v[9]  * inv)) |
      (static_cast<uint32_t>(f32x2_to_e2m1x2(v[10] * inv, v[11] * inv)) << 8) |
      (static_cast<uint32_t>(f32x2_to_e2m1x2(v[12] * inv, v[13] * inv)) << 16) |
      (static_cast<uint32_t>(f32x2_to_e2m1x2(v[14] * inv, v[15] * inv)) << 24);
  q_out = make_uint2(p0, p1);
  sc_out = sc8;
}

// Decode 16 FP4 elements (8 bytes = uint2) scaled by sc_h2 ({sc, sc}) directly into 8 half2s.
// 100% BIT-EXACT in FP16 (e2m1 has 1 mantissa bit, e4m3fn has 3, FP16 has 10)!
__device__ __forceinline__ void dequant_block16_nvfp4_to_half2(
    uint2 q_raw, __half2 sc_h2, __half2 out[8]) {
  out[0] = __hmul2(e2m1x2_to_half2(static_cast<uint8_t>(q_raw.x)),        sc_h2);
  out[1] = __hmul2(e2m1x2_to_half2(static_cast<uint8_t>(q_raw.x >> 8)),   sc_h2);
  out[2] = __hmul2(e2m1x2_to_half2(static_cast<uint8_t>(q_raw.x >> 16)),  sc_h2);
  out[3] = __hmul2(e2m1x2_to_half2(static_cast<uint8_t>(q_raw.x >> 24)),  sc_h2);
  out[4] = __hmul2(e2m1x2_to_half2(static_cast<uint8_t>(q_raw.y)),        sc_h2);
  out[5] = __hmul2(e2m1x2_to_half2(static_cast<uint8_t>(q_raw.y >> 8)),   sc_h2);
  out[6] = __hmul2(e2m1x2_to_half2(static_cast<uint8_t>(q_raw.y >> 16)),  sc_h2);
  out[7] = __hmul2(e2m1x2_to_half2(static_cast<uint8_t>(q_raw.y >> 24)),  sc_h2);
}

// PTX Tensor Core MMA m16n8k16 (FP32 accumulate):
//   USE_FP16 == true  -> native f16 MMA (zero conversion from NVFP4 half2 decode!)
//   USE_FP16 == false -> native bf16 MMA (zero conversion from BF16 KV!)
template <bool USE_FP16>
__device__ __forceinline__ void mma_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if constexpr (USE_FP16) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  } else {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  }
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

// PTX ldmatrix.x2.trans for transposed 16x8 16-bit (FP16 or BF16) V tiles -> {b0, b1}
__device__ __forceinline__ void ldmatrix_x2_trans(uint32_t& b0, uint32_t& b1, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
      : "=r"(b0), "=r"(b1)
      : "r"(addr));
#else
  (void)b0; (void)b1; (void)smem_ptr;
#endif
}

template <bool USE_FP16>
__device__ __forceinline__ uint32_t pack_16x2_u32(float lo, float hi) {
  uint32_t u;
  if constexpr (USE_FP16) {
    __half2 h2 = __floats2half2_rn(lo, hi);
    memcpy(&u, &h2, sizeof(u));
  } else {
    __nv_bfloat162 b2 = __floats2bfloat162_rn(lo, hi);
    memcpy(&u, &b2, sizeof(u));
  }
  return u;
}

// =============================================================================
// 3. Head-Grouped 16-Token Contiguous KV Superblocks & VMM Hybrid KV Cache
// =============================================================================

// Single-token BF16 record used for SWA M>1 staging buffer (1024 B/token)
struct alignas(16) BF16TokenKV {
  __nv_bfloat16 k[kHkv][kHd];
  __nv_bfloat16 v[kHkv][kHd];
};
static_assert(sizeof(BF16TokenKV) == 1024, "BF16TokenKV must be 1024 bytes");

// 16-token head-grouped BF16 KV superblock (16 KiB = 16 * 1024 B, ZERO overhead!)
// Each kv_head has 4 KiB contiguous K + 4 KiB contiguous V (zero cross-head cache-line pollution!).
// SWA-2048: 128 superblocks = 2048 tokens = EXACTLY 2 MiB/layer -> 39 layers = 78 MiB/slot!
struct alignas(16) BF16Block16KV {
  struct alignas(16) HeadTile {
    __nv_bfloat16 k[16][kHd];  // 4096 B contiguous
    __nv_bfloat16 v[16][kHd];  // 4096 B contiguous
  } head[kHkv];                // 8192 B/head x 2 = 16384 B
};
static_assert(sizeof(BF16Block16KV) == 16384, "BF16Block16KV must be 16384 bytes");

// 16-token head-grouped NVFP4-Unit-Global-KV superblock (4,608 B = 16 * 288 B, ZERO overhead!)
// Each kv_head has 2,304 B contiguous (1024B k_q + 1024B v_q + 128B k_sc + 128B v_sc)!
// 13 Global layers = 3,744 B/tok -> 1,048,576 tokens = 65,536 superblocks = EXACT 144 x 2 MiB VMM pages/layer = 3.656 GiB!
struct alignas(16) NVFP4Block16KV {
  struct alignas(16) HeadTile {
    uint8_t k_q[16][kHd / 2];    // 1024 B contiguous (16-byte aligned)
    uint8_t v_q[16][kHd / 2];    // 1024 B contiguous (16-byte aligned)
    uint8_t k_sc[16][kHd / 16];  //  128 B contiguous (16-byte aligned)
    uint8_t v_sc[16][kHd / 16];  //  128 B contiguous (16-byte aligned)
  } head[kHkv];                  // 2304 B/head x 2 = 4608 B
};
static_assert(sizeof(NVFP4Block16KV) == 4608, "NVFP4Block16KV must be 4608 bytes");

enum class GlobalKVMode : int32_t {
  NVFP4_UNIT = 0,  // QAT-native unit-scale block-16 FP4 E2M1 + FP8 E4M3FN
  BF16_DEBUG = 1,  // Unquantized BF16 global KV for 0.0 KL parity checks
};

// Binary-compatible with strata::fp4_hadamard::HadNVFP4Mat
struct NVFP4ActView {
  uint8_t* q    = nullptr;  // [M, cols / 2] packed E2M1 nibbles
  uint8_t* sc   = nullptr;  // [M, cols / 16] FP8 E4M3FN block-16 scales
  float*   s2   = nullptr;  // [M] per-row global scale_2 (amax / 2688.0 or static input_scale)
  int32_t  cols = 0;
};

struct GlimmerKVConfig {
  int32_t      max_slots            = 1;
  int32_t      max_global_ctx       = GLIMMER_MAX_POS_EMBED;  // 1,048,576 (1M+)
  GlobalKVMode global_mode          = GlobalKVMode::NVFP4_UNIT;
  bool         use_vmm              = true;
  size_t       vmm_max_bytes        = 8ULL << 30;
  size_t       vmm_warm_cache_bytes = 64ULL << 20;
  int32_t      device_id            = 0;
  int32_t      num_swa_layers       = kNumSwaLayers;     // 39
  int32_t      num_global_layers    = kNumGlobalLayers;  // 13
};

struct GlimmerKVPrefixSnapshot {
  int32_t              seq_len           = 0;
  int32_t              num_swa_layers    = 0;
  int32_t              num_global_layers = 0;
  GlobalKVMode         global_mode       = GlobalKVMode::NVFP4_UNIT;
  std::vector<uint8_t> swa_host;     // [num_swa_layers, swa_copy_bytes]
  std::vector<uint8_t> global_host;  // [num_global_layers, glob_copy_bytes]
};

struct GlimmerHybridKVCache {
  GlimmerKVConfig cfg{};
  bool            ready              = false;
  bool            global_vmm_active  = false;
  bool            swa_vmm_active     = false;

  // SWA-2048 BF16 Ring-Buffer storage: [max_slots, num_swa_layers, 128 BF16Block16KV] = 2 MiB/layer
  BF16Block16KV*  d_swa_flat         = nullptr;
  size_t          swa_layer_bytes    = static_cast<size_t>(kSwaBlocks) * sizeof(BF16Block16KV); // 2 MiB

  // Global NoPE storage: [max_slots, num_global_layers, global_layer_bytes]
  void*           d_global_flat      = nullptr;
  size_t          global_blk16_bytes = sizeof(NVFP4Block16KV);
  size_t          global_layer_bytes = 0;

  // CUDA VMM backing
  strata::StrataVmmChunkPool vmm_pool;
  strata::StrataVmmSlotSet   swa_vmm;
  strata::StrataVmmSlotSet   global_vmm;

  static size_t round_up(size_t val, size_t gran) {
    return (gran == 0) ? val : ((val + gran - 1) / gran) * gran;
  }

  static size_t tokens_to_blk16_bytes(int32_t n_tokens, size_t blk16_bytes) {
    if (n_tokens <= 0) return 0;
    return static_cast<size_t>((n_tokens + 15) >> 4) * blk16_bytes;
  }

  bool init(const GlimmerKVConfig& c) {
    destroy();
    if (c.max_slots <= 0 || c.max_slots > kMaxSlots) return false;
    if (c.max_global_ctx <= 0) return false;
    if (c.num_swa_layers < 0 || c.num_global_layers < 0) return false;
    if (c.num_swa_layers == 0 && c.num_global_layers == 0) return false;

    cfg = c;
    global_blk16_bytes = (cfg.global_mode == GlobalKVMode::NVFP4_UNIT)
                             ? sizeof(NVFP4Block16KV)
                             : sizeof(BF16Block16KV);
    swa_layer_bytes = static_cast<size_t>(kSwaBlocks) * sizeof(BF16Block16KV);  // Exact 2 MiB

    bool vmm_ok = false;
    if (cfg.use_vmm) {
      vmm_ok = vmm_pool.init(cfg.device_id, cfg.vmm_max_bytes, cfg.vmm_warm_cache_bytes);
    }

    // 1. SWA-2048 ring buffer (78 MiB/slot for 39 layers)
    if (cfg.num_swa_layers > 0) {
      if (vmm_ok && cfg.max_slots > 1 && (swa_layer_bytes % vmm_pool.gran) == 0) {
        if (!swa_vmm.init(&vmm_pool, cfg.max_slots, cfg.num_swa_layers, swa_layer_bytes)) {
          destroy();
          return false;
        }
        swa_vmm_active = true;
      } else {
        const size_t total_swa =
            static_cast<size_t>(cfg.max_slots) * cfg.num_swa_layers * swa_layer_bytes;
        if (cudaMalloc(&d_swa_flat, total_swa) != cudaSuccess) {
          destroy();
          return false;
        }
        (void)cudaMemset(d_swa_flat, 0, total_swa);
      }
    }

    // 2. Global NoPE KV cache (13 layers, up to 1M+ virtual context via VMM)
    if (cfg.num_global_layers > 0) {
      const size_t raw_layer_bytes = tokens_to_blk16_bytes(cfg.max_global_ctx, global_blk16_bytes);
      if (vmm_ok) {
        global_layer_bytes = round_up(raw_layer_bytes, vmm_pool.gran);
        if (!global_vmm.init(&vmm_pool, cfg.max_slots, cfg.num_global_layers, global_layer_bytes)) {
          destroy();
          return false;
        }
        global_vmm_active = true;
      } else {
        global_layer_bytes = raw_layer_bytes;
        const size_t total_glob =
            static_cast<size_t>(cfg.max_slots) * cfg.num_global_layers * global_layer_bytes;
        if (cudaMalloc(&d_global_flat, total_glob) != cudaSuccess) {
          destroy();
          return false;
        }
        (void)cudaMemset(d_global_flat, 0, total_glob);
      }
    }

    if (d_swa_flat || d_global_flat) {
      (void)cudaStreamSynchronize(nullptr);
    }
    ready = true;
    return true;
  }

  void destroy() {
    if (global_vmm_active || swa_vmm_active) {
      (void)cudaDeviceSynchronize();
    }
    global_vmm.destroy();
    swa_vmm.destroy();
    vmm_pool.destroy();
    if (d_swa_flat) {
      (void)cudaFree(d_swa_flat);
      d_swa_flat = nullptr;
    }
    if (d_global_flat) {
      (void)cudaFree(d_global_flat);
      d_global_flat = nullptr;
    }
    global_vmm_active = false;
    swa_vmm_active = false;
    ready = false;
  }

  ~GlimmerHybridKVCache() { destroy(); }

  bool ensure_slot_capacity(int32_t slot, int32_t total_tokens, cudaStream_t stream = nullptr) {
    if (!ready || slot < 0 || slot >= cfg.max_slots) return false;
    if (total_tokens < 0 || total_tokens > cfg.max_global_ctx) return false;
    if (swa_vmm_active) {
      if (!swa_vmm.ensure_slot_bytes(slot, swa_layer_bytes, stream)) return false;
    }
    if (global_vmm_active && total_tokens > 0) {
      const size_t need = tokens_to_blk16_bytes(total_tokens, global_blk16_bytes);
      if (!global_vmm.ensure_slot_bytes(slot, need, stream)) return false;
    }
    return true;
  }

  bool ensure_slot_swa_only(int32_t slot, cudaStream_t stream = nullptr) {
    if (!ready || slot < 0 || slot >= cfg.max_slots) return false;
    if (swa_vmm_active) {
      if (!swa_vmm.ensure_slot_bytes(slot, swa_layer_bytes, stream)) return false;
    }
    return true;
  }

  cudaError_t release_slot(int32_t slot, size_t keep_global_pages = 0, bool release_swa = false) {
    if (!ready || slot < 0 || slot >= cfg.max_slots) return cudaErrorInvalidValue;
    const bool need_unmap =
        (global_vmm_active &&
         static_cast<size_t>(slot) < global_vmm.mapped_pages.size() &&
         global_vmm.mapped_pages[static_cast<size_t>(slot)] > keep_global_pages) ||
        (swa_vmm_active && release_swa &&
         static_cast<size_t>(slot) < swa_vmm.mapped_pages.size() &&
         swa_vmm.mapped_pages[static_cast<size_t>(slot)] > 0);
    if (need_unmap) {
      // P0-5: Capture and propagate cudaDeviceSynchronize() error before unmapping VMM pages!
      cudaError_t sync_err = cudaDeviceSynchronize();
      if (sync_err != cudaSuccess) {
        return sync_err;
      }
    }
    if (global_vmm_active) global_vmm.release_slot(slot, keep_global_pages);
    if (swa_vmm_active && release_swa) swa_vmm.release_slot(slot, 0);
    return cudaSuccess;
  }

  // Opt-in helper for :8085 lossless turns: releases tail Global NoPE pages [1..cur-1]
  // while keeping page 0 (containing Sink-32 tokens [0..31]) mapped at 0 ns across turns
  // without VMM unmap/remap churn.
  cudaError_t release_slot_keep_sink(int32_t slot, bool release_swa = false) {
    return release_slot(slot, 1u, release_swa);
  }

  BF16Block16KV* swa_base_ptr() const {
    return swa_vmm_active ? reinterpret_cast<BF16Block16KV*>(swa_vmm.va_base) : d_swa_flat;
  }
  uint8_t* global_base_bytes() const {
    return global_vmm_active ? reinterpret_cast<uint8_t*>(global_vmm.va_base)
                             : reinterpret_cast<uint8_t*>(d_global_flat);
  }

  int32_t map_swa_idx(int32_t layer_id) const {
    const int32_t s = swa_layer_idx(layer_id);
    return (s < cfg.num_swa_layers) ? s : (s % std::max(1, cfg.num_swa_layers));
  }
  int32_t map_global_idx(int32_t layer_id) const {
    const int32_t g = global_layer_idx(layer_id);
    return (g < cfg.num_global_layers) ? g : (g % std::max(1, cfg.num_global_layers));
  }

  size_t swa_slot_stride_bytes() const {
    return static_cast<size_t>(cfg.num_swa_layers) * swa_layer_bytes;
  }
  size_t global_slot_stride_bytes() const {
    return static_cast<size_t>(cfg.num_global_layers) * global_layer_bytes;
  }

  BF16Block16KV* swa_layer_ptr(int32_t slot, int32_t layer_id) const {
    const int32_t s_idx = map_swa_idx(layer_id);
    const size_t off =
        (static_cast<size_t>(slot) * cfg.num_swa_layers + s_idx) * swa_layer_bytes;
    return reinterpret_cast<BF16Block16KV*>(reinterpret_cast<uint8_t*>(swa_base_ptr()) + off);
  }

  NVFP4Block16KV* global_nvfp4_ptr(int32_t slot, int32_t layer_id) const {
    const int32_t g_idx = map_global_idx(layer_id);
    const size_t off =
        (static_cast<size_t>(slot) * cfg.num_global_layers + g_idx) * global_layer_bytes;
    return reinterpret_cast<NVFP4Block16KV*>(global_base_bytes() + off);
  }

  BF16Block16KV* global_bf16_ptr(int32_t slot, int32_t layer_id) const {
    const int32_t g_idx = map_global_idx(layer_id);
    const size_t off =
        (static_cast<size_t>(slot) * cfg.num_global_layers + g_idx) * global_layer_bytes;
    return reinterpret_cast<BF16Block16KV*>(global_base_bytes() + off);
  }

  size_t swa_physical_bytes() const {
    if (swa_vmm_active) {
      size_t p = 0;
      for (auto mp : swa_vmm.mapped_pages) p += mp;
      return p * static_cast<size_t>(cfg.num_swa_layers) * vmm_pool.gran;
    }
    return d_swa_flat ? (static_cast<size_t>(cfg.max_slots) * cfg.num_swa_layers * swa_layer_bytes)
                      : 0;
  }
  size_t global_physical_bytes() const {
    if (global_vmm_active) {
      size_t p = 0;
      for (auto mp : global_vmm.mapped_pages) p += mp;
      return p * static_cast<size_t>(cfg.num_global_layers) * vmm_pool.gran;
    }
    return d_global_flat
               ? (static_cast<size_t>(cfg.max_slots) * cfg.num_global_layers * global_layer_bytes)
               : 0;
  }
  size_t global_va_reserved_bytes() const {
    return global_vmm_active ? global_vmm.va_bytes : global_physical_bytes();
  }

  // Save compact Host-RAM prefix snapshot for slot at `seq_len` tokens.
  bool snapshot_slot_to_host(
      int32_t slot, int32_t seq_len, GlimmerKVPrefixSnapshot& out, cudaStream_t stream = nullptr) const {
    if (!ready || slot < 0 || slot >= cfg.max_slots || seq_len < 0 || seq_len > cfg.max_global_ctx) {
      return false;
    }
    out.seq_len = seq_len;
    out.num_swa_layers = cfg.num_swa_layers;
    out.num_global_layers = cfg.num_global_layers;
    out.global_mode = cfg.global_mode;

    const int32_t swa_toks = std::min<int32_t>(seq_len, kSwaWindow);
    const size_t swa_copy_bytes = tokens_to_blk16_bytes(swa_toks, sizeof(BF16Block16KV));
    out.swa_host.resize(static_cast<size_t>(cfg.num_swa_layers) * swa_copy_bytes);
    for (int32_t s = 0; s < cfg.num_swa_layers && swa_copy_bytes > 0; ++s) {
      const size_t dev_off =
          (static_cast<size_t>(slot) * cfg.num_swa_layers + s) * swa_layer_bytes;
      const uint8_t* src = reinterpret_cast<const uint8_t*>(swa_base_ptr()) + dev_off;
      uint8_t* dst = out.swa_host.data() + static_cast<size_t>(s) * swa_copy_bytes;
      if (cudaMemcpyAsync(dst, src, swa_copy_bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
        return false;
      }
    }

    const size_t glob_copy_bytes = tokens_to_blk16_bytes(seq_len, global_blk16_bytes);
    out.global_host.resize(static_cast<size_t>(cfg.num_global_layers) * glob_copy_bytes);
    for (int32_t g = 0; g < cfg.num_global_layers && glob_copy_bytes > 0; ++g) {
      const size_t dev_off =
          (static_cast<size_t>(slot) * cfg.num_global_layers + g) * global_layer_bytes;
      const uint8_t* src = global_base_bytes() + dev_off;
      uint8_t* dst = out.global_host.data() + static_cast<size_t>(g) * glob_copy_bytes;
      if (cudaMemcpyAsync(dst, src, glob_copy_bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
        return false;
      }
    }
    return cudaStreamSynchronize(stream) == cudaSuccess;
  }

  // Restore Host-RAM prefix snapshot directly from caller-owned host buffers
  // (auto-maps VMM pages without allocating intermediate std::vector copies).
  bool restore_slot_from_host_ptrs(
      int32_t slot,
      int32_t seq_len,
      int32_t num_swa_layers,
      int32_t num_global_layers,
      GlobalKVMode global_mode,
      const uint8_t* swa_host,
      size_t swa_host_bytes,
      const uint8_t* global_host,
      size_t global_host_bytes,
      cudaStream_t stream = nullptr) {
    if (!ready || slot < 0 || slot >= cfg.max_slots) return false;
    if (seq_len < 0 || seq_len > cfg.max_global_ctx) return false;
    if (num_swa_layers != cfg.num_swa_layers ||
        num_global_layers != cfg.num_global_layers ||
        global_mode != cfg.global_mode) {
      return false;
    }

    const int32_t swa_toks = std::min<int32_t>(seq_len, kSwaWindow);
    const size_t swa_copy_bytes = tokens_to_blk16_bytes(swa_toks, sizeof(BF16Block16KV));
    const size_t swa_need_bytes = static_cast<size_t>(cfg.num_swa_layers) * swa_copy_bytes;
    const size_t glob_copy_bytes = tokens_to_blk16_bytes(seq_len, global_blk16_bytes);
    const size_t glob_need_bytes = static_cast<size_t>(cfg.num_global_layers) * glob_copy_bytes;
    if (swa_host_bytes < swa_need_bytes || global_host_bytes < glob_need_bytes) {
      return false;
    }
    if ((swa_need_bytes > 0 && swa_host == nullptr) ||
        (glob_need_bytes > 0 && global_host == nullptr)) {
      return false;
    }
    if (!ensure_slot_capacity(slot, seq_len, stream)) return false;

    for (int32_t s = 0; s < cfg.num_swa_layers && swa_copy_bytes > 0; ++s) {
      const size_t dev_off =
          (static_cast<size_t>(slot) * cfg.num_swa_layers + s) * swa_layer_bytes;
      uint8_t* dst = reinterpret_cast<uint8_t*>(swa_base_ptr()) + dev_off;
      const uint8_t* src = swa_host + static_cast<size_t>(s) * swa_copy_bytes;
      if (cudaMemcpyAsync(dst, src, swa_copy_bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        return false;
      }
    }

    for (int32_t g = 0; g < cfg.num_global_layers && glob_copy_bytes > 0; ++g) {
      const size_t dev_off =
          (static_cast<size_t>(slot) * cfg.num_global_layers + g) * global_layer_bytes;
      uint8_t* dst = global_base_bytes() + dev_off;
      const uint8_t* src = global_host + static_cast<size_t>(g) * glob_copy_bytes;
      if (cudaMemcpyAsync(dst, src, glob_copy_bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        return false;
      }
    }
    return cudaStreamSynchronize(stream) == cudaSuccess;
  }

  // Restore Host-RAM prefix snapshot into `slot` (auto-maps VMM pages).
  bool restore_slot_from_host(
      int32_t slot, const GlimmerKVPrefixSnapshot& snap, cudaStream_t stream = nullptr) {
    return restore_slot_from_host_ptrs(
        slot,
        snap.seq_len,
        snap.num_swa_layers,
        snap.num_global_layers,
        snap.global_mode,
        snap.swa_host.data(),
        snap.swa_host.size(),
        snap.global_host.data(),
        snap.global_host.size(),
        stream);
  }

  // Fast GPU-to-GPU slot prefix fork for continuous batching / tree search (P0-4 hardened).
  // When `src_seq_len >= 0` is supplied, rejects truncated clones if `src_seq_len > kSwaWindow`
  // and `seq_len < src_seq_len` (earlier SWA-2048 ring entries were already overwritten!).
  cudaError_t clone_slot_gpu_checked(
      int32_t dst_slot, int32_t src_slot, int32_t seq_len,
      cudaStream_t stream = nullptr, int32_t src_seq_len = -1) {
    if (!ready || dst_slot < 0 || dst_slot >= cfg.max_slots ||
        src_slot < 0 || src_slot >= cfg.max_slots || dst_slot == src_slot ||
        seq_len < 0 || seq_len > cfg.max_global_ctx || src_seq_len < -1) {
      return cudaErrorInvalidValue;
    }
    if (src_seq_len >= 0) {
      if (seq_len > src_seq_len) return cudaErrorInvalidValue;
      if (src_seq_len > kSwaWindow && seq_len < src_seq_len) return cudaErrorInvalidValue;
    }
    if (!ensure_slot_capacity(dst_slot, seq_len, stream)) return cudaErrorMemoryAllocation;

    const int32_t swa_toks = std::min<int32_t>(seq_len, kSwaWindow);
    const size_t swa_copy_bytes = tokens_to_blk16_bytes(swa_toks, sizeof(BF16Block16KV));
    for (int32_t s = 0; s < cfg.num_swa_layers && swa_copy_bytes > 0; ++s) {
      uint8_t* dst = reinterpret_cast<uint8_t*>(swa_base_ptr()) +
                     (static_cast<size_t>(dst_slot) * cfg.num_swa_layers + s) * swa_layer_bytes;
      const uint8_t* src = reinterpret_cast<const uint8_t*>(swa_base_ptr()) +
                           (static_cast<size_t>(src_slot) * cfg.num_swa_layers + s) * swa_layer_bytes;
      cudaError_t ce = cudaMemcpyAsync(dst, src, swa_copy_bytes, cudaMemcpyDeviceToDevice, stream);
      if (ce != cudaSuccess) return ce;
    }

    const size_t glob_copy_bytes = tokens_to_blk16_bytes(seq_len, global_blk16_bytes);
    for (int32_t g = 0; g < cfg.num_global_layers && glob_copy_bytes > 0; ++g) {
      uint8_t* dst = global_base_bytes() +
                     (static_cast<size_t>(dst_slot) * cfg.num_global_layers + g) * global_layer_bytes;
      const uint8_t* src = global_base_bytes() +
                           (static_cast<size_t>(src_slot) * cfg.num_global_layers + g) * global_layer_bytes;
      cudaError_t ce = cudaMemcpyAsync(dst, src, glob_copy_bytes, cudaMemcpyDeviceToDevice, stream);
      if (ce != cudaSuccess) return ce;
    }
    return cudaSuccess;
  }

  bool clone_slot_gpu(
      int32_t dst_slot, int32_t src_slot, int32_t seq_len,
      cudaStream_t stream = nullptr, int32_t src_seq_len = -1,
      cudaError_t* out_err = nullptr) {
    const cudaError_t err = clone_slot_gpu_checked(dst_slot, src_slot, seq_len, stream, src_seq_len);
    if (out_err != nullptr) *out_err = err;
    return err == cudaSuccess;
  }
};

// Reusable CUDA-Graph-safe attention scratch buffers
struct GlimmerAttnWorkspace {
  float*         d_part_m      = nullptr;  // [max_M_splitk, kHq, kMaxSplits]
  float*         d_part_l      = nullptr;  // [max_M_splitk, kHq, kMaxSplits]
  float*         d_part_o      = nullptr;  // [max_M_splitk, kHq, kMaxSplits, kHd]
  BF16TokenKV*   d_swa_stage   = nullptr;  // [max_stage_M] wraparound-safe SWA staging
  __nv_bfloat16* d_q_buf       = nullptr;  // [max_stage_M, kHq, kHd] optional Q buffer
  int32_t        max_M_splitk  = 0;
  int32_t        max_stage_M   = 0;

  bool init(int32_t m_splitk = 32, int32_t m_stage = 2048) {
    destroy();
    if (m_splitk <= 0 || m_stage <= 0) return false;
    max_M_splitk = m_splitk;
    max_stage_M = m_stage;
    const size_t n_ml = static_cast<size_t>(m_splitk) * kHq * kMaxSplits;
    const size_t n_o  = n_ml * kHd;
    if (cudaMalloc(&d_part_m, n_ml * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_part_l, n_ml * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_part_o, n_o  * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_swa_stage, static_cast<size_t>(m_stage) * sizeof(BF16TokenKV)) != cudaSuccess ||
        cudaMalloc(&d_q_buf, static_cast<size_t>(m_stage) * kQDim * sizeof(__nv_bfloat16)) != cudaSuccess) {
      destroy();
      return false;
    }
    return true;
  }

  void destroy() {
    if (d_part_m)    { (void)cudaFree(d_part_m);    d_part_m = nullptr; }
    if (d_part_l)    { (void)cudaFree(d_part_l);    d_part_l = nullptr; }
    if (d_part_o)    { (void)cudaFree(d_part_o);    d_part_o = nullptr; }
    if (d_swa_stage) { (void)cudaFree(d_swa_stage); d_swa_stage = nullptr; }
    if (d_q_buf)     { (void)cudaFree(d_q_buf);     d_q_buf = nullptr; }
    max_M_splitk = 0;
    max_stage_M = 0;
  }

  ~GlimmerAttnWorkspace() { destroy(); }
};

