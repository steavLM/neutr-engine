// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/glimmer/strata_glimmer_nvfp4_tc.cuh (inside namespace glimmer_tc).
// =============================================================================
// Internal Blackwell sm_121a PTX & Conversion Primitives
// =============================================================================
namespace detail {

static inline bool device_supports_pdl() noexcept {
  static int s_cached[16] = {};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
  if (s_cached[dev] == 0) {
    int maj = 0;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) {
      s_cached[dev] = (maj >= 9) ? 1 : -1;
    } else {
      (void)cudaGetLastError();
      return false;
    }
  }
  return s_cached[dev] > 0;
}

template <typename... KernelArgs, typename... CallArgs>
static inline void launch_pdl(
    void (*kernel)(KernelArgs...),
    dim3 grid, dim3 block, size_t dyn_smem, cudaStream_t stream,
    CallArgs&&... args) {
#ifdef GLIMMER_ENABLE_PDL
  if (device_supports_pdl()) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim          = grid;
    cfg.blockDim         = block;
    cfg.dynamicSmemBytes = dyn_smem;
    cfg.stream           = stream;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs    = &attr;
    cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, kernel, std::forward<CallArgs>(args)...);
    return;
  }
#endif
  kernel<<<grid, block, dyn_smem, stream>>>(std::forward<CallArgs>(args)...);
}

__host__ __device__ __forceinline__ float host_fp8_e4m3_to_f32(uint8_t b) {
  const int e = (b >> 3) & 0x0F;
  const int m = b & 0x07;
  if (e == 15 && m == 7) return 0.0f;
  const float v = (e == 0) ? ldexpf(static_cast<float>(m), -9)
                           : ldexpf(1.0f + static_cast<float>(m) * 0.125f, e - 7);
  return (b & 0x80u) ? -v : v;
}

__host__ __device__ __forceinline__ float host_fp4_e2m1_to_f32(uint8_t nib) {
  static constexpr float kLut[16] = {
      0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
     -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
  };
  return kLut[nib & 0x0Fu];
}

// -----------------------------------------------------------------------------
// Hardware Blackwell L2::evict_first Streaming Loads
// -----------------------------------------------------------------------------

__device__ __forceinline__ uint64_t l2_evict_first_policy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  uint64_t pol = 0ull;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  return pol;
#else
  return kL2EvictFirstHint;
#endif
}

__device__ __forceinline__ void ld_global_ef_256b(const void* p, uint4& a, uint4& b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && \
    defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 9))
  asm("ld.global.nc.L1::evict_first.L2::evict_first.L2::256B.v8.b32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
      : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w),
        "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
      : "l"(p));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint8_t* bp = reinterpret_cast<const uint8_t*>(p);
  const uint64_t pol = l2_evict_first_policy();
  asm("ld.global.nc.L1::evict_first.L2::256B.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
      : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w)
      : "l"(bp), "l"(pol));
  asm("ld.global.nc.L1::evict_first.L2::256B.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
      : "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
      : "l"(bp + 16), "l"(pol));
#else
  const uint4* u = reinterpret_cast<const uint4*>(p);
  a = __ldg(u);
  b = __ldg(u + 1);
#endif
}

__device__ __forceinline__ void ld_global_ca_256b(const void* p, uint4& a, uint4& b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && \
    defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 9))
  asm("ld.global.nc.L2::256B.v8.b32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
      : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w),
        "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
      : "l"(p));
#else
  const uint4* u = reinterpret_cast<const uint4*>(p);
  a = __ldg(u);
  b = __ldg(u + 1);
#endif
}

__device__ __forceinline__ uint4 ld_global_ef_u4(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  uint4 v;
  const uint64_t pol = l2_evict_first_policy();
  asm("ld.global.nc.L1::evict_first.L2::256B.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(p), "l"(pol));
  return v;
#else
  return __ldg(reinterpret_cast<const uint4*>(p));
#endif
}

__device__ __forceinline__ uint32_t ld_global_ef_u32(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  uint32_t v;
  const uint64_t pol = l2_evict_first_policy();
  asm("ld.global.nc.L1::evict_first.L2::256B.L2::cache_hint.u32 %0, [%1], %2;"
      : "=r"(v)
      : "l"(p), "l"(pol));
  return v;
#else
  return __ldg(reinterpret_cast<const uint32_t*>(p));
#endif
}

__device__ __forceinline__ void cp_async_cg_16(void* dst_smem, const void* src_gmem) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(src_gmem));
#else
  *reinterpret_cast<uint4*>(dst_smem) = *reinterpret_cast<const uint4*>(src_gmem);
#endif
}

__device__ __forceinline__ void cp_async_cg_16_l2_256b(void* dst_smem, const void* src_gmem) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
  asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(addr), "l"(src_gmem));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(src_gmem));
#else
  *reinterpret_cast<uint4*>(dst_smem) = *reinterpret_cast<const uint4*>(src_gmem);
#endif
}

__device__ __forceinline__ void cp_async_cg_16_l2_256b_z(
    void* dst_smem, const void* src_gmem, int src_bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
  asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n"
               :: "r"(addr), "l"(src_gmem), "r"(src_bytes));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(addr), "l"(src_gmem), "r"(src_bytes));
#else
  *reinterpret_cast<uint4*>(dst_smem) =
      src_bytes ? *reinterpret_cast<const uint4*>(src_gmem) : make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ void cp_async_ca_16(void* dst_smem, const void* src_gmem) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(src_gmem));
#else
  *reinterpret_cast<uint4*>(dst_smem) = *reinterpret_cast<const uint4*>(src_gmem);
#endif
}

__device__ __forceinline__ void cp_async_ca_16_l2_256b_z(
    void* dst_smem, const void* src_gmem, int src_bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
  asm volatile("cp.async.ca.shared.global.L2::256B [%0], [%1], 16, %2;\n"
               :: "r"(addr), "l"(src_gmem), "r"(src_bytes));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(addr), "l"(src_gmem), "r"(src_bytes));
#else
  *reinterpret_cast<uint4*>(dst_smem) =
      src_bytes ? *reinterpret_cast<const uint4*>(src_gmem) : make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ void cp_async_ca_8_z(
    void* dst_smem, const void* src_gmem, int src_bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
               :: "r"(addr), "l"(src_gmem), "r"(src_bytes));
#else
  *reinterpret_cast<uint2*>(dst_smem) =
      src_bytes ? *reinterpret_cast<const uint2*>(src_gmem) : make_uint2(0u, 0u);
#endif
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
#else
  (void)smem_ptr; r0 = r1 = r2 = r3 = 0u;
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N_WAIT>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT));
#endif
}

template <typename KernelT>
static inline cudaError_t ensure_optin_smem_tc(
    KernelT kernel, int bytes, cudaStream_t stream = nullptr) {
  if (bytes <= 49152) return cudaSuccess;
  int dev = 0;
  cudaError_t derr = cudaGetDevice(&dev);
  if (derr != cudaSuccess) return derr;
  struct SmemKey { int dev; const void* fn; };
  static std::mutex s_mu;
  static SmemKey    keys[128] = {};
  static int        vals[128] = {};
  static int        cnt       = 0;
  const void* fn = reinterpret_cast<const void*>(kernel);
  std::lock_guard<std::mutex> lk(s_mu);
  int found_idx = -1;
  for (int i = 0; i < cnt; ++i) {
    if (keys[i].dev == dev && keys[i].fn == fn) {
      if (vals[i] >= bytes) return cudaSuccess;
      found_idx = i;
      break;
    }
  }
  cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
  const cudaError_t cap_q = cudaStreamIsCapturing(stream, &cs);
  if (cap_q != cudaSuccess) {
    (void)cudaGetLastError();
    return cudaSuccess;
  }
  if (cs != cudaStreamCaptureStatusNone) {
    return cudaSuccess;
  }
  cudaError_t err = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
  if (err == cudaSuccess) {
    if (found_idx >= 0) {
      vals[found_idx] = bytes;
    } else if (cnt < 128) {
      keys[cnt] = SmemKey{dev, fn};
      vals[cnt] = bytes;
      ++cnt;
    }
  }
  return err;
}

// -----------------------------------------------------------------------------
// Hardware FP4 / FP8 Conversion Primitives (sm_121a Native PTX)
// -----------------------------------------------------------------------------

__device__ __forceinline__ uint8_t f32_to_ue4m3(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  if (!(v > 0.0f)) return 0u;
  return static_cast<uint8_t>(__nv_cvt_float_to_fp8(fminf(v, 448.0f), __NV_SATFINITE, __NV_E4M3));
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
    if (m3 >= 8u) { m3 = 0u; exp += 1; }
  }
  if (exp <= 0) return 0u;
  if (exp > 15 || (exp == 15 && m3 >= 6u)) return 0x7Eu;
  return static_cast<uint8_t>((exp << 3) | (m3 & 7u));
#endif
}

__device__ __forceinline__ float ue4m3_to_f32(uint8_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  return __half2float(__half(__nv_cvt_fp8_to_halfraw(b, __NV_E4M3)));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t u = static_cast<uint32_t>(b & 0x7Fu);
  if (u == 0x7Fu) return 0.0f;
  const uint16_t raw_h = static_cast<uint16_t>((static_cast<uint32_t>(b & 0x80u) << 8) | (u << 7));
  float f;
  asm("{ .reg .b16 h; mov.b16 h, %1; cvt.f32.f16 %0, h; }" : "=f"(f) : "h"(raw_h));
  return f * 256.0f;
#else
  return host_fp8_e4m3_to_f32(b);
#endif
}

__device__ __forceinline__ __half2 fp8x2_e4m3_to_h2(uint16_t u16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint32_t out_h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out_h2) : "h"(u16));
  return *reinterpret_cast<const __half2*>(&out_h2);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t b0 = static_cast<uint32_t>(u16 & 0xFFu);
  const uint32_t b1 = static_cast<uint32_t>(u16 >> 8);
  const uint32_t u0 = b0 & 0x7Fu;
  const uint32_t u1 = b1 & 0x7Fu;
  const uint32_t h0 = (u0 == 0x7Fu) ? 0u : (((b0 & 0x80u) << 8) | (u0 << 7));
  const uint32_t h1 = (u1 == 0x7Fu) ? 0u : (((b1 & 0x80u) << 8) | (u1 << 7));
  uint32_t out_h2;
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(out_h2) : "r"(h0 | (h1 << 16)), "r"(0x5C005C00u));
  return *reinterpret_cast<const __half2*>(&out_h2);
#else
  return __floats2half2_rn(
      host_fp8_e4m3_to_f32(static_cast<uint8_t>(u16 & 0xFFu)),
      host_fp8_e4m3_to_f32(static_cast<uint8_t>(u16 >> 8)));
#endif
}

__device__ __forceinline__ __half2 fp4x2_to_h2_hw(uint8_t byte) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && GLIMMER_HAS_CUDA_FP4_HDR && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
  uint32_t out_h2;
  const uint16_t b16 = static_cast<uint16_t>(byte);
  asm("{ .reg .b8 tmp; .reg .b8 dummy; "
      "mov.b16 {tmp, dummy}, %1; "
      "cvt.rn.f16x2.e2m1x2 %0, tmp; }"
      : "=r"(out_h2)
      : "h"(b16));
  return *reinterpret_cast<const __half2*>(&out_h2);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  // Branchless LUT-free E2M1x2 -> FP16x2 via lop3.b32 + subnormal-preserving mul.rn.f16x2 (0 spills, bit-exact 0..255)
  const uint32_t b32 = static_cast<uint32_t>(byte);
  uint32_t t, raw, out_h2;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(t) : "r"(b32 << 12), "r"(0x000F0000u), "r"(b32 & 0x0Fu));
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(raw) : "r"(t << 12), "r"(0x80008000u), "r"((t << 9) & 0x0E000E00u));
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(out_h2) : "r"(raw), "r"(0x74007400u));
  return *reinterpret_cast<const __half2*>(&out_h2);
#else
  return __floats2half2_rn(
      host_fp4_e2m1_to_f32(byte & 0x0Fu),
      host_fp4_e2m1_to_f32(byte >> 4));
#endif
}

__device__ __forceinline__ float2 fp4x2_to_f2_hw(uint8_t byte) {
  return __half22float2(fp4x2_to_h2_hw(byte));
}

// Hardware cvt.rn.satfinite.e2m1x2.f32 (low nibble = v_lo, high nibble = v_hi)
__device__ __forceinline__ uint8_t f32x2_to_e2m1x2_hw(float v_lo, float v_hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && GLIMMER_HAS_CUDA_FP4_HDR && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
  uint16_t out16 = 0u;
  // Note PTX operand order: cvt.rn.satfinite.e2m1x2.f32 dst, src_hi, src_lo
  asm("{ .reg .b8 tmp; "
      "cvt.rn.satfinite.e2m1x2.f32 tmp, %2, %1; "
      "cvt.u16.u8 %0, tmp; }"
      : "=h"(out16)
      : "f"(v_lo), "f"(v_hi));
  return static_cast<uint8_t>(out16 & 0xFFu);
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

// Compute UE4M3 block scale using exact ModelOpt RTNE rounding (matches qat_quantization_spec.json)
__device__ __forceinline__ uint8_t quant_block_scale_rtne_ue4m3(float block_amax, float inv_s2, float& scf_out) {
  const uint8_t sc8 = f32_to_ue4m3(block_amax * (1.0f / 6.0f) * inv_s2);
  scf_out = ue4m3_to_f32(sc8);
  return sc8;
}

// Optional ceiling bump-up variant (guarantees 6.0 * sc >= amax / s2 with zero peak clipping)
__device__ __forceinline__ uint8_t quant_block_scale_ceil_ue4m3(float block_amax, float inv_s2, float& scf_out) {
  const float scaled_amax = block_amax * inv_s2;
  uint8_t sc8 = f32_to_ue4m3(scaled_amax * (1.0f / 6.0f));
  float scf = ue4m3_to_f32(sc8);
  if (sc8 < 126u && (6.0f * scf) < scaled_amax) {
    ++sc8;
    scf = ue4m3_to_f32(sc8);
  }
  scf_out = scf;
  return sc8;
}

// Quantize 16 floats into 8 bytes (uint2) E2M1 + 1 byte UE4M3 (exact ModelOpt RTNE default)
__device__ __forceinline__ void quant_block16_nvfp4(
    const float v[16], float inv_s2, uint2& q_out, uint8_t& sc_out) {
  float am = 0.0f;
  #pragma unroll
  for (int i = 0; i < 16; ++i) am = fmaxf(am, fabsf(v[i]));
  float scf = 0.0f;
  const uint8_t sc8 = quant_block_scale_rtne_ue4m3(am, inv_s2, scf);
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

// Unpack 4 x 6-bit Planar-P6 codes from low 24 bits -> 4 UE4M3 bytes (0 carry)
__device__ __forceinline__ uint32_t nvfp4_p6_unpack4(uint32_t w24, uint32_t bo4) {
  return ::strata::p6::p6_unpack4(w24, bo4);
}

// Unpack 16 x 6-bit Planar-P6 codes (96 bits in w0,w1,w2) -> 4 x uint32_t UE4M3
__device__ __forceinline__ uint4 nvfp4_p6_unpack16(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t bo4) {
  return make_uint4(
      ::strata::p6::p6_unpack4(w0, bo4),
      ::strata::p6::p6_unpack4((w0 >> 24) | (w1 << 8), bo4),
      ::strata::p6::p6_unpack4((w1 >> 16) | (w2 << 16), bo4),
      ::strata::p6::p6_unpack4(w2 >> 8, bo4));
}

// Bit-exact 2-instruction FP4x2 * UE4M3 -> FP16x2 (packed uint32_t)
// (max product = 6*448 = 2688 << 65504, min nonzero = 2^-10 >> 2^-14, 5 mantissa bits <= 10 -> 100% exact!)
__device__ __forceinline__ uint32_t fp4x2_scaled_to_f16x2_bits(uint8_t fp4x2_byte, __half2 sc_h2) {
  const __half2 h2 = __hmul2(fp4x2_to_h2_hw(fp4x2_byte), sc_h2);
  return *reinterpret_cast<const uint32_t*>(&h2);
}

// Clamped BF16x8 -> FP16x8 conversion (0.0 bit loss for all BF16 values in [6.1e-5, 65504]!)
// Preserves NaN rather than laundering it to -65504.0f (W10-P1-4)
__device__ __forceinline__ uint32_t bf16x2_to_f16x2_clamped(uint32_t bf2_bits) {
  const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bf2_bits));
  const float c0 = (f.x != f.x) ? f.x : fminf(fmaxf(f.x, -65504.0f), 65504.0f);
  const float c1 = (f.y != f.y) ? f.y : fminf(fmaxf(f.y, -65504.0f), 65504.0f);
  const __half2 h = __floats2half2_rn(c0, c1);
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint4 bf16x8_to_f16x8_clamped(uint4 v) {
  return make_uint4(
      bf16x2_to_f16x2_clamped(v.x),
      bf16x2_to_f16x2_clamped(v.y),
      bf16x2_to_f16x2_clamped(v.z),
      bf16x2_to_f16x2_clamped(v.w));
}

// Exact bit-exact FP4x2 * UE4M3 -> BF16x2 (packed uint32_t) via FP16 intermediate
__device__ __forceinline__ uint32_t fp4x2_scaled_to_bf16x2_bits(uint8_t fp4x2_byte, __half2 sc_h2) {
  const __half2 h2 = __hmul2(fp4x2_to_h2_hw(fp4x2_byte), sc_h2);
  const float2 f2 = __half22float2(h2);
  const __nv_bfloat162 bf2 = __float22bfloat162_rn(f2);
  return *reinterpret_cast<const uint32_t*>(&bf2);
}

// -----------------------------------------------------------------------------
// Native Blackwell Tensor Core MMA Primitives
// -----------------------------------------------------------------------------

__device__ __forceinline__ void mma_m16n8k64_nvfp4(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && GLIMMER_HAS_CUDA_FP4_HDR && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
  asm volatile(
      "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

__device__ __forceinline__ void mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

// -----------------------------------------------------------------------------
// Warp Helpers & Single-Pass IEEE754 Monotonic Argmax Keys
// -----------------------------------------------------------------------------

__device__ __forceinline__ float warp_reduce_sum(float v) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
  return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
  return v;
}

__device__ __forceinline__ uint64_t warp_reduce_max_u64(uint64_t v) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const uint64_t other = __shfl_xor_sync(0xFFFFFFFFu, v, off);
    if (other > v) v = other;
  }
  return v;
}

__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
  if (isnan(f)) return 0u;
  const uint32_t u = __float_as_uint(f);
  const uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
  return u ^ mask;
}

__device__ __forceinline__ float ordered_u32_to_float(uint32_t o) {
  const uint32_t mask = (o & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
  return __uint_as_float(o ^ mask);
}

// Monotonic uint64 key: larger logit wins; ties break to smaller vocab_idx
__device__ __forceinline__ uint64_t mk_argmax_key(float logit, uint32_t vocab_idx) {
  return (static_cast<uint64_t>(float_to_ordered_u32(logit)) << 32) |
         static_cast<uint64_t>(~vocab_idx);
}

__device__ __forceinline__ void unpack_argmax_key(uint64_t key, float& logit_out, int32_t& idx_out) {
  logit_out = ordered_u32_to_float(static_cast<uint32_t>(key >> 32));
  idx_out   = static_cast<int32_t>(~static_cast<uint32_t>(key & 0xFFFFFFFFull));
}

// Warp-level load of one K=256 scale tile (16 rows x 16 scales = 4 uint32_t per row)
// Returns sfa_lane on lanes 0..15 (indexed by idx = (grp << 1) | row_half_bit)
template <bool P6>
__device__ __forceinline__ uint4 load_scale_tile_k256(
    const uint8_t* __restrict__ s_tiles,
    int32_t tile_idx,
    int lane,
    uint32_t bo4) {
  if constexpr (P6) {
    const uint32_t* tp = reinterpret_cast<const uint32_t*>(
        s_tiles + static_cast<size_t>(tile_idx) * 192ull);
    const uint32_t sw01 = ld_global_ef_u32(tp + lane);
    const uint32_t sw2  = (lane < 16) ? ld_global_ef_u32(tp + 32 + lane) : 0u;
    const uint32_t w1   = __shfl_down_sync(0xFFFFFFFFu, sw01, 16);
    if (lane < 16) return nvfp4_p6_unpack16(sw01, w1, sw2, bo4);
    return make_uint4(0u, 0u, 0u, 0u);
  } else {
    const uint4* tp = reinterpret_cast<const uint4*>(
        s_tiles + static_cast<size_t>(tile_idx) * 256ull);
    if (lane < 16) return ld_global_ef_u4(tp + lane);
    return make_uint4(0u, 0u, 0u, 0u);
  }
}

template <bool P6>
__device__ __forceinline__ uint4 load_scale_tile_k256_ca(
    const uint8_t* __restrict__ s_tiles,
    int32_t tile_idx,
    int lane,
    uint32_t bo4) {
  if constexpr (P6) {
    const uint32_t* tp = reinterpret_cast<const uint32_t*>(
        s_tiles + static_cast<size_t>(tile_idx) * 192ull);
    const uint32_t sw01 = __ldg(tp + lane);
    const uint32_t sw2  = (lane < 16) ? __ldg(tp + 32 + lane) : 0u;
    const uint32_t w1   = __shfl_down_sync(0xFFFFFFFFu, sw01, 16);
    if (lane < 16) return nvfp4_p6_unpack16(sw01, w1, sw2, bo4);
    return make_uint4(0u, 0u, 0u, 0u);
  } else {
    const uint4* tp = reinterpret_cast<const uint4*>(
        s_tiles + static_cast<size_t>(tile_idx) * 256ull);
    if (lane < 16) return __ldg(tp + lane);
    return make_uint4(0u, 0u, 0u, 0u);
  }
}

// =============================================================================
// 1. GPU Load-Time Repackers (ModelOpt Row-Major -> Blackwell Warp-Direct)
// =============================================================================

// Repack Q bytes: [N_seg, K/2] -> q_tiles[rg_off .. rg_off + n_rg, n_k128, 32] of uint4[2]
template <bool SM86_S4 = false>
__global__ __launch_bounds__(256)
void k_repack_q_tiles(
    const uint8_t* __restrict__ src_w,   // [N_total, K/2] concatenated row-major
    uint8_t* __restrict__ dst_q_tiles,
    int32_t N, int32_t K,
    int32_t n_row_tiles, int32_t n_k128) {
  const int tid      = static_cast<int>(threadIdx.x);
  const int wid      = tid >> 5;
  const int lane     = tid & 31;
  const int grp      = lane >> 2;
  const int t4       = lane & 3;
  const int tile_idx = static_cast<int>(blockIdx.x) * 8 + wid;
  const int total    = n_row_tiles * n_k128;
  if (tile_idx >= total) return;

  const int rg   = tile_idx / n_k128;
  const int k128 = tile_idx - rg * n_k128;
  const int r0   = rg * 16 + grp;
  const int r8   = r0 + 8;
  const int q_rb = K >> 1;
  const int kb   = k128 * 64;

  auto load_u32_safe = [&](int row, int byte_off) -> uint32_t {
    if (row >= N || byte_off >= q_rb) return 0u;
    if (byte_off + 4 <= q_rb) {
      return *reinterpret_cast<const uint32_t*>(src_w + static_cast<size_t>(row) * q_rb + byte_off);
    }
    uint32_t v = 0u;
    for (int i = 0; i < 4 && byte_off + i < q_rb; ++i) {
      v |= static_cast<uint32_t>(src_w[static_cast<size_t>(row) * q_rb + byte_off + i]) << (i * 8);
    }
    return v;
  };

  uint4 q0, q1;
  if constexpr (SM86_S4) {
    const int base = lane & ~3;
    const int sh   = t4 << 3;
    auto xpose_s4 = [&](uint32_t seq) -> uint32_t {
      const uint32_t s0 = __shfl_sync(0xFFFFFFFFu, seq, base + 0);
      const uint32_t s1 = __shfl_sync(0xFFFFFFFFu, seq, base + 1);
      const uint32_t s2 = __shfl_sync(0xFFFFFFFFu, seq, base + 2);
      const uint32_t s3 = __shfl_sync(0xFFFFFFFFu, seq, base + 3);
      return pack_e2m1_stride4_u32(
          static_cast<uint8_t>((s0 >> sh) & 0xFFu),
          static_cast<uint8_t>((s1 >> sh) & 0xFFu),
          static_cast<uint8_t>((s2 >> sh) & 0xFFu),
          static_cast<uint8_t>((s3 >> sh) & 0xFFu));
    };
    q0.x = xpose_s4(load_u32_safe(r0, kb +  0 + (t4 << 2)));
    q0.y = xpose_s4(load_u32_safe(r8, kb +  0 + (t4 << 2)));
    q0.z = xpose_s4(load_u32_safe(r0, kb + 16 + (t4 << 2)));
    q0.w = xpose_s4(load_u32_safe(r8, kb + 16 + (t4 << 2)));

    q1.x = xpose_s4(load_u32_safe(r0, kb + 32 + (t4 << 2)));
    q1.y = xpose_s4(load_u32_safe(r8, kb + 32 + (t4 << 2)));
    q1.z = xpose_s4(load_u32_safe(r0, kb + 48 + (t4 << 2)));
    q1.w = xpose_s4(load_u32_safe(r8, kb + 48 + (t4 << 2)));
  } else {
    q0.x = load_u32_safe(r0, kb +  0 + (t4 << 2));
    q0.y = load_u32_safe(r8, kb +  0 + (t4 << 2));
    q0.z = load_u32_safe(r0, kb + 16 + (t4 << 2));
    q0.w = load_u32_safe(r8, kb + 16 + (t4 << 2));

    q1.x = load_u32_safe(r0, kb + 32 + (t4 << 2));
    q1.y = load_u32_safe(r8, kb + 32 + (t4 << 2));
    q1.z = load_u32_safe(r0, kb + 48 + (t4 << 2));
    q1.w = load_u32_safe(r8, kb + 48 + (t4 << 2));
  }

  uint4* out = reinterpret_cast<uint4*>(dst_q_tiles + static_cast<size_t>(tile_idx) * 1024ull);
  out[lane * 2 + 0] = q0;
  out[lane * 2 + 1] = q1;
}

// Repack Scale bytes: [N, K/16] -> s_tiles (Planar-P6 192B/tile OR Planar-8 256B/tile)
template <bool P6, bool SM86_S4 = false>
__global__ __launch_bounds__(256)
void k_repack_s_tiles(
    const uint8_t* __restrict__ src_sc,  // [N, K/16] concatenated row-major UE4M3
    uint8_t* __restrict__ dst_s_tiles,
    int32_t N, int32_t K,
    int32_t n_row_tiles, int32_t n_k256,
    uint8_t p6_base_off) {
  const int tid      = static_cast<int>(threadIdx.x);
  const int tile_idx = static_cast<int>(blockIdx.x) * 16 + (tid >> 4);
  const int idx      = tid & 15;  // 0..15: idx = (grp << 1) | row_half
  const int total    = n_row_tiles * n_k256;
  if (tile_idx >= total) return;

  const int rg    = tile_idx / n_k256;
  const int k256  = tile_idx - rg * n_k256;
  const int r_loc = (idx >> 1) + ((idx & 1) << 3);
  const int row   = rg * 16 + r_loc;
  const int sc_rb = K >> 4;
  const int sb    = k256 * 16;

  uint8_t sc[16];
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    if (row < N && (sb + i) < sc_rb) {
      uint8_t v = src_sc[static_cast<size_t>(row) * sc_rb + sb + i];
      if constexpr (!P6 && SM86_S4) {
        // Pre-sanitize sign bit & E4M3 NaN (0x7F -> 0) once at load time for 2-op sm_86 decode.
        const uint8_t u = static_cast<uint8_t>(v & 0x7Fu);
        v = (u == 0x7Fu) ? 0u : u;
      }
      sc[i] = v;
    } else {
      sc[i] = P6 ? p6_base_off : 0u;
    }
  }

  if constexpr (P6) {
    uint32_t c[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      c[i] = static_cast<uint32_t>(sc[i] - p6_base_off) & 0x3Fu;
    }
    const uint32_t w0 = c[0] | (c[1] << 6) | (c[2] << 12) | (c[3] << 18) |
                        (c[4] << 24) | ((c[5] & 0x3u) << 30);
    const uint32_t w1 = (c[5] >> 2) | (c[6] << 4) | (c[7] << 10) | (c[8] << 16) |
                        (c[9] << 22) | ((c[10] & 0xFu) << 28);
    const uint32_t w2 = (c[10] >> 4) | (c[11] << 2) | (c[12] << 8) | (c[13] << 14) |
                        (c[14] << 20) | (c[15] << 26);
    uint32_t* out = reinterpret_cast<uint32_t*>(dst_s_tiles + static_cast<size_t>(tile_idx) * 192ull);
    out[ 0 + idx] = w0;
    out[16 + idx] = w1;
    out[32 + idx] = w2;
  } else {
    uint4 pack;
    pack.x = static_cast<uint32_t>(sc[0])  | (static_cast<uint32_t>(sc[1])  << 8) |
             (static_cast<uint32_t>(sc[2])  << 16) | (static_cast<uint32_t>(sc[3])  << 24);
    pack.y = static_cast<uint32_t>(sc[4])  | (static_cast<uint32_t>(sc[5])  << 8) |
             (static_cast<uint32_t>(sc[6])  << 16) | (static_cast<uint32_t>(sc[7])  << 24);
    pack.z = static_cast<uint32_t>(sc[8])  | (static_cast<uint32_t>(sc[9])  << 8) |
             (static_cast<uint32_t>(sc[10]) << 16) | (static_cast<uint32_t>(sc[11]) << 24);
    pack.w = static_cast<uint32_t>(sc[12]) | (static_cast<uint32_t>(sc[13]) << 8) |
             (static_cast<uint32_t>(sc[14]) << 16) | (static_cast<uint32_t>(sc[15]) << 24);
    uint4* out = reinterpret_cast<uint4*>(dst_s_tiles + static_cast<size_t>(tile_idx) * 256ull);
    out[idx] = pack;
  }
}

// =============================================================================
// 2. Online BF16 / FP32 -> NVFP4 Activation Quantization Kernels
//    - Uses native `cvt.rn.satfinite.e2m1x2.f32` + exact UE4M3 ceiling bump-up
// =============================================================================

template <typename XType>
__device__ __forceinline__ void load16_as_f32(const XType* ptr, float out[16]) {
  if constexpr (sizeof(XType) == 4) {
    const float4* p4 = reinterpret_cast<const float4*>(ptr);
    const float4 a = __ldg(p4 + 0), b = __ldg(p4 + 1), c = __ldg(p4 + 2), d = __ldg(p4 + 3);
    out[0]  = a.x; out[1]  = a.y; out[2]  = a.z; out[3]  = a.w;
    out[4]  = b.x; out[5]  = b.y; out[6]  = b.z; out[7]  = b.w;
    out[8]  = c.x; out[9]  = c.y; out[10] = c.z; out[11] = c.w;
    out[12] = d.x; out[13] = d.y; out[14] = d.z; out[15] = d.w;
  } else {
    const uint4* u4 = reinterpret_cast<const uint4*>(ptr);
    const uint4 u0 = __ldg(u4 + 0), u1 = __ldg(u4 + 1);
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
}

// Single-pass high-occupancy static-scale activation quantizer (all SMs active even at M=1!)
template <typename XType>
__global__ __launch_bounds__(256)
void k_quant_act_nvfp4_static(
    const XType* __restrict__ src,
    Nvfp4ActMatrix dst,
    int32_t M, int32_t K,
    float static_s2) {
  GLIMMER_PDL_WAIT();
  const int32_t nb16     = K >> 4;
  const int32_t nb16_pad = dst.K_pad >> 4;
  const int32_t idx      = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  const int32_t total    = M * nb16_pad;
  if (idx >= total) return;

  const int32_t m   = idx / nb16_pad;
  const int32_t b16 = idx - m * nb16_pad;
  if (b16 == 0) dst.s2[m] = static_s2;

  uint2*   dst_q8 = reinterpret_cast<uint2*>(dst.q + static_cast<size_t>(m) * (dst.K_pad >> 1));
  uint8_t* dst_sc = dst.sc + static_cast<size_t>(m) * nb16_pad;

  if (b16 < nb16) {
    float v[16];
    load16_as_f32(src + static_cast<size_t>(m) * K + (b16 << 4), v);
    uint2 q0;
    uint8_t sc8;
    quant_block16_nvfp4(v, 1.0f / static_s2, q0, sc8);
    dst_q8[b16] = q0;
    dst_sc[b16] = sc8;
  } else {
    dst_q8[b16] = make_uint2(0u, 0u);
    dst_sc[b16] = 0u;
  }
  GLIMMER_PDL_LAUNCH_DEPENDENTS();
}

// Dynamic per-token activation quantizer (exact QAT recipe: s2 = max(row_amax, 1e-12) / 2688.0)
template <typename XType>
__global__ __launch_bounds__(256)
void k_quant_act_nvfp4_dynamic(
    const XType* __restrict__ src,
    Nvfp4ActMatrix dst,
    int32_t M, int32_t K) {
  GLIMMER_PDL_WAIT();
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M) return;
  const int tid      = static_cast<int>(threadIdx.x);
  const int nb16     = K >> 4;
  const int nb16_pad = dst.K_pad >> 4;
  const XType* row   = src + static_cast<size_t>(m) * K;

  __shared__ float s_wmax[8];
  __shared__ float s_inv_s2;

  float local_max = 0.0f;
  for (int b16 = tid; b16 < nb16; b16 += 256) {
    float v[16];
    load16_as_f32(row + (b16 << 4), v);
    #pragma unroll
    for (int i = 0; i < 16; ++i) local_max = fmaxf(local_max, fabsf(v[i]));
  }
  local_max = warp_reduce_max(local_max);
  if ((tid & 31) == 0) s_wmax[tid >> 5] = local_max;
  __syncthreads();
  if (tid < 32) {
    float v = (tid < 8) ? s_wmax[tid] : 0.0f;
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    if (tid == 0) {
      const float am = fmaxf(v, 1e-12f);
      const float s2 = am * (1.0f / kNvfp4GlobalDenom);
      dst.s2[m] = s2;
      s_inv_s2  = kNvfp4GlobalDenom / am;
    }
  }
  __syncthreads();

  const float inv_s2 = s_inv_s2;
  uint2*   dst_q8 = reinterpret_cast<uint2*>(dst.q + static_cast<size_t>(m) * (dst.K_pad >> 1));
  uint8_t* dst_sc = dst.sc + static_cast<size_t>(m) * nb16_pad;
  for (int b16 = tid; b16 < nb16_pad; b16 += 256) {
    if (b16 < nb16) {
      float v[16];
      load16_as_f32(row + (b16 << 4), v);
      uint2 q0;
      uint8_t sc8;
      quant_block16_nvfp4(v, inv_s2, q0, sc8);
      dst_q8[b16] = q0;
      dst_sc[b16] = sc8;
    } else {
      dst_q8[b16] = make_uint2(0u, 0u);
      dst_sc[b16] = 0u;
    }
  }
  GLIMMER_PDL_LAUNCH_DEPENDENTS();
}

// =============================================================================
// 3. Ultra-Fast M=1..16 W4A4 Native Blackwell m16n8k64 Kernels
//    - Warp-Direct 256-bit `ld.global.v8.b32` L2::evict_first (ZERO weight SMEM!)
//    - 2-deep register pipelining hides 100% of DRAM latency
// =============================================================================

// M=1 Ultra-Fast Single-Barrier W4A4 Decode Kernel (K_pad <= 24576 fits 100% in SMEM!)
template <int WARPS, bool P6, bool OUT_BF16>
__global__ __launch_bounds__(WARPS * 32, 4)
void k_nvfp4_w4a4_m1_fast(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    int32_t N, int32_t n_k128, int32_t n_k256,
    SegmentScale2Desc seg_s2, uint8_t p6_bo,
    Nvfp4ActMatrix x_nv,
    __nv_bfloat16* __restrict__ y_bf16,
    float* __restrict__ y_f32,
    float out_scale) {
  constexpr int NTHR  = WARPS * 32;
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const int rg   = static_cast<int>(blockIdx.x) * WARPS + wid;
  const int r0   = rg * 16 + grp;
  const int r8   = r0 + 8;
  const bool rg_valid = (rg * 16 < N);

  const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const int src_a = (grp << 1) | (t4 & 1);
  const int q_base_tile = rg * n_k128;
  const int s_base_tile = rg * n_k256;

  // Prefetch tile-0 weights BEFORE PDL wait!
  uint4 q0 = make_uint4(0u, 0u, 0u, 0u), q1 = make_uint4(0u, 0u, 0u, 0u);
  if (rg_valid && n_k128 > 0) {
    ld_global_ef_256b(
        q_tiles + static_cast<size_t>(q_base_tile) * 1024ull + (lane << 5), q0, q1);
  }
  uint4 sfa_lane = (rg_valid && n_k256 > 0)
      ? load_scale_tile_k256<P6>(s_tiles, s_base_tile, lane, bo4)
      : make_uint4(0u, 0u, 0u, 0u);

  GLIMMER_PDL_WAIT();

  // Stage full M=1 activation row (up to K=24576 -> 12288B + 1536B = 13.8 KB SMEM) ONCE!
  alignas(16) __shared__ uint8_t s_bq[12288];
  alignas(16) __shared__ uint8_t s_bs[1536];
  const int q_u4 = x_nv.K_pad >> 5;
  const int s_u4 = x_nv.K_pad >> 8;
  const uint4* xq4 = reinterpret_cast<const uint4*>(x_nv.q);
  const uint4* xs4 = reinterpret_cast<const uint4*>(x_nv.sc);
  uint4* sq4 = reinterpret_cast<uint4*>(s_bq);
  uint4* ss4 = reinterpret_cast<uint4*>(s_bs);
  for (int i = tid; i < q_u4; i += NTHR) sq4[i] = __ldg(xq4 + i);
  for (int i = tid; i < s_u4; i += NTHR) ss4[i] = __ldg(xs4 + i);
  __syncthreads();

  if (!rg_valid) return;

  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

  // 2-deep register pipelined K-loop with ZERO __syncthreads()!
  for (int k128 = 0; k128 < n_k128; ++k128) {
    const bool has_next = (k128 + 1 < n_k128);
    uint4 nq0 = make_uint4(0u, 0u, 0u, 0u), nq1 = make_uint4(0u, 0u, 0u, 0u);
    if (has_next) {
      ld_global_ef_256b(
          q_tiles + static_cast<size_t>(q_base_tile + k128 + 1) * 1024ull + (lane << 5),
          nq0, nq1);
    }

    const uint32_t sfa0_sh = __shfl_sync(0xFFFFFFFFu, (k128 & 1) ? sfa_lane.z : sfa_lane.x, src_a);
    const uint32_t sfa1_sh = __shfl_sync(0xFFFFFFFFu, (k128 & 1) ? sfa_lane.w : sfa_lane.y, src_a);
    const uint32_t sfa0 = (t4 < 2) ? sfa0_sh : 0u;
    const uint32_t sfa1 = (t4 < 2) ? sfa1_sh : 0u;

    uint4 next_sfa_lane = sfa_lane;
    if ((k128 & 1) == 1 && has_next) {
      next_sfa_lane = load_scale_tile_k256<P6>(s_tiles, s_base_tile + ((k128 + 1) >> 1), lane, bo4);
    }

    const int kb = k128 * 64;
    const int sb = k128 * 8;
    const uint32_t b0_0 = (grp == 0) ? *reinterpret_cast<const uint32_t*>(&s_bq[kb +  0 + (t4 << 2)]) : 0u;
    const uint32_t b1_0 = (grp == 0) ? *reinterpret_cast<const uint32_t*>(&s_bq[kb + 16 + (t4 << 2)]) : 0u;
    const uint32_t sfb0 = (lane == 0) ? *reinterpret_cast<const uint32_t*>(&s_bs[sb + 0]) : 0u;
    mma_m16n8k64_nvfp4(d0, d1, d2, d3, q0.x, q0.y, q0.z, q0.w, b0_0, b1_0, sfa0, sfb0);

    const uint32_t b0_1 = (grp == 0) ? *reinterpret_cast<const uint32_t*>(&s_bq[kb + 32 + (t4 << 2)]) : 0u;
    const uint32_t b1_1 = (grp == 0) ? *reinterpret_cast<const uint32_t*>(&s_bq[kb + 48 + (t4 << 2)]) : 0u;
    const uint32_t sfb1 = (lane == 0) ? *reinterpret_cast<const uint32_t*>(&s_bs[sb + 4]) : 0u;
    mma_m16n8k64_nvfp4(d0, d1, d2, d3, q1.x, q1.y, q1.z, q1.w, b0_1, b1_1, sfa1, sfb1);

    q0 = nq0;
    q1 = nq1;
    if ((k128 & 1) == 1) sfa_lane = next_sfa_lane;
  }

  GLIMMER_PDL_LAUNCH_DEPENDENTS();

  if (t4 == 0) {
    const float xs = __ldg(x_nv.s2) * out_scale;
    if (r0 < N) {
      const float v0 = d0 * (seg_s2.get(r0) * xs);
      if constexpr (OUT_BF16) { if (y_bf16) y_bf16[r0] = __float2bfloat16_rn(v0); }
      if (y_f32) y_f32[r0] = v0;
    }
    if (r8 < N) {
      const float v8 = d2 * (seg_s2.get(r8) * xs);
      if constexpr (OUT_BF16) { if (y_bf16) y_bf16[r8] = __float2bfloat16_rn(v8); }
      if (y_f32) y_f32[r8] = v8;
    }
  }
}

// M=2..16 Ultra-Fast Warp-Direct W4A4 Kernel (NT=1 for M<=8, NT=2 for M<=16)
//   - K_CHUNK = 512 (4 x K=128 = 8 x K=64), XOR-swizzled 0-bank-conflict s_bq & s_bs (4.5 KB!)
template <int NT, int WARPS, bool P6, bool OUT_BF16>
__global__ __launch_bounds__(WARPS * 32, 4)
void k_nvfp4_w4a4_mb(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    int32_t N, int32_t n_k128, int32_t n_k256,
    SegmentScale2Desc seg_s2, uint8_t p6_bo,
    Nvfp4ActMatrix x_nv, int32_t M,
    __nv_bfloat16* __restrict__ y_bf16,
    float* __restrict__ y_f32,
    float out_scale) {
  constexpr int M_TILE = NT * 8;
  constexpr int NTHR   = WARPS * 32;
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const int rg   = static_cast<int>(blockIdx.x) * WARPS + wid;
  const int m0   = static_cast<int>(blockIdx.y) * M_TILE;
  if (m0 >= M) return;
  const int rem  = min(M_TILE, M - m0);
  const int r0   = rg * 16 + grp;
  const int r8   = r0 + 8;
  const bool rg_valid = (rg * 16 < N);

  alignas(16) __shared__ uint8_t s_bq[M_TILE][256];  // 2..4 KB (K_CHUNK=512 = 256B/tok)
  alignas(16) __shared__ uint8_t s_bs[M_TILE][32];   // 256..512 B
  __shared__ float s_xs2[M_TILE];

  const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const int src_a = (grp << 1) | (t4 & 1);
  const int q_base_tile = rg * n_k128;
  const int s_base_tile = rg * n_k256;
  const int q_stride    = x_nv.K_pad >> 1;
  const int s_stride    = x_nv.K_pad >> 4;

  // Prefetch tile-0 weights BEFORE PDL wait!
  uint4 q0 = make_uint4(0u, 0u, 0u, 0u), q1 = make_uint4(0u, 0u, 0u, 0u);
  if (rg_valid && n_k128 > 0) {
    ld_global_ef_256b(
        q_tiles + static_cast<size_t>(q_base_tile) * 1024ull + (lane << 5), q0, q1);
  }
  uint4 sfa_lane = (rg_valid && n_k256 > 0)
      ? load_scale_tile_k256<P6>(s_tiles, s_base_tile, lane, bo4)
      : make_uint4(0u, 0u, 0u, 0u);

  GLIMMER_PDL_WAIT();

  if (tid < M_TILE) {
    s_xs2[tid] = (tid < rem) ? (__ldg(x_nv.s2 + m0 + tid) * out_scale) : 0.0f;
  }

  float acc[NT][4];
  #pragma unroll
  for (int t = 0; t < NT; ++t) {
    acc[t][0] = 0.0f; acc[t][1] = 0.0f; acc[t][2] = 0.0f; acc[t][3] = 0.0f;
  }

  // Loop in chunks of 4 K=128 tiles (= K=512 = 8 K=64 steps)
  for (int k128_base = 0; k128_base < n_k128; k128_base += 4) {
    const int n_sub128 = min(4, n_k128 - k128_base);
    const int n_c16    = n_sub128 << 2;  // up to 16 uint4 chunks per token

    // Cooperative XOR-swizzled load of s_bq (16 uint4/tok) & s_bs (8 uint32/tok)
    for (int idx = tid; idx < M_TILE * 16; idx += NTHR) {
      const int tm = idx >> 4;
      const int c  = idx & 15;
      const int sw = c ^ (tm & 7);
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (tm < rem && c < n_c16) {
        v = __ldg(reinterpret_cast<const uint4*>(
            x_nv.q + static_cast<size_t>(m0 + tm) * q_stride + (k128_base << 6)) + c);
      }
      reinterpret_cast<uint4*>(s_bq[tm])[sw] = v;
    }
    for (int idx = tid; idx < M_TILE * 8; idx += NTHR) {
      const int tm = idx >> 3;
      const int s  = idx & 7;
      const int sw = s ^ (tm & 7);
      uint32_t v = 0u;
      if (tm < rem && s < (n_sub128 << 1)) {
        v = __ldg(reinterpret_cast<const uint32_t*>(
            x_nv.sc + static_cast<size_t>(m0 + tm) * s_stride + (k128_base << 3)) + s);
      }
      reinterpret_cast<uint32_t*>(s_bs[tm])[sw] = v;
    }
    __syncthreads();

    if (rg_valid) {
      #pragma unroll
      for (int sub = 0; sub < 4; ++sub) {
        if (sub >= n_sub128) break;
        const int k128 = k128_base + sub;
        const bool has_next = (k128 + 1 < n_k128);
        uint4 nq0 = make_uint4(0u, 0u, 0u, 0u), nq1 = make_uint4(0u, 0u, 0u, 0u);
        if (has_next) {
          ld_global_ef_256b(
              q_tiles + static_cast<size_t>(q_base_tile + k128 + 1) * 1024ull + (lane << 5),
              nq0, nq1);
        }
        const uint32_t sfa0_sh = __shfl_sync(0xFFFFFFFFu, (sub & 1) ? sfa_lane.z : sfa_lane.x, src_a);
        const uint32_t sfa1_sh = __shfl_sync(0xFFFFFFFFu, (sub & 1) ? sfa_lane.w : sfa_lane.y, src_a);
        const uint32_t sfa0 = (t4 < 2) ? sfa0_sh : 0u;
        const uint32_t sfa1 = (t4 < 2) ? sfa1_sh : 0u;

        uint4 next_sfa = sfa_lane;
        if ((sub & 1) == 1 && has_next) {
          next_sfa = load_scale_tile_k256<P6>(s_tiles, s_base_tile + ((k128 + 1) >> 1), lane, bo4);
        }

        // First K=64 half (s64 = sub*2 + 0)
        {
          const int s64 = sub << 1;
          const int c0  = (s64 << 1) ^ grp;
          const int c1  = ((s64 << 1) | 1) ^ grp;
          const int sb  = (s64 ^ grp) << 2;
          #pragma unroll
          for (int t = 0; t < NT; ++t) {
            const int tok = (t << 3) + grp;
            const uint32_t b0  = *reinterpret_cast<const uint32_t*>(&s_bq[tok][(c0 << 4) + (t4 << 2)]);
            const uint32_t b1  = *reinterpret_cast<const uint32_t*>(&s_bq[tok][(c1 << 4) + (t4 << 2)]);
            const uint32_t sfb = (t4 == 0) ? *reinterpret_cast<const uint32_t*>(&s_bs[tok][sb]) : 0u;
            mma_m16n8k64_nvfp4(acc[t][0], acc[t][1], acc[t][2], acc[t][3],
                               q0.x, q0.y, q0.z, q0.w, b0, b1, sfa0, sfb);
          }
        }
        // Second K=64 half (s64 = sub*2 + 1)
        {
          const int s64 = (sub << 1) | 1;
          const int c0  = (s64 << 1) ^ grp;
          const int c1  = ((s64 << 1) | 1) ^ grp;
          const int sb  = (s64 ^ grp) << 2;
          #pragma unroll
          for (int t = 0; t < NT; ++t) {
            const int tok = (t << 3) + grp;
            const uint32_t b0  = *reinterpret_cast<const uint32_t*>(&s_bq[tok][(c0 << 4) + (t4 << 2)]);
            const uint32_t b1  = *reinterpret_cast<const uint32_t*>(&s_bq[tok][(c1 << 4) + (t4 << 2)]);
            const uint32_t sfb = (t4 == 0) ? *reinterpret_cast<const uint32_t*>(&s_bs[tok][sb]) : 0u;
            mma_m16n8k64_nvfp4(acc[t][0], acc[t][1], acc[t][2], acc[t][3],
                               q1.x, q1.y, q1.z, q1.w, b0, b1, sfa1, sfb);
          }
        }
        q0 = nq0;
        q1 = nq1;
        if ((sub & 1) == 1) sfa_lane = next_sfa;
      }
    }
    if (k128_base + 4 < n_k128) __syncthreads();
  }

  GLIMMER_PDL_LAUNCH_DEPENDENTS();
  if (!rg_valid) return;

  const float ws0 = (r0 < N) ? seg_s2.get(r0) : 0.0f;
  const float ws8 = (r8 < N) ? seg_s2.get(r8) : 0.0f;
  #pragma unroll
  for (int t = 0; t < NT; ++t) {
    const int tok0 = (t << 3) + (t4 << 1);
    const int tok1 = tok0 + 1;
    const float xs0 = s_xs2[tok0];
    const float xs1 = s_xs2[tok1];
    if (r0 < N) {
      if (tok0 < rem) {
        const float v = acc[t][0] * (ws0 * xs0);
        if constexpr (OUT_BF16) { if (y_bf16) y_bf16[static_cast<size_t>(m0 + tok0) * N + r0] = __float2bfloat16_rn(v); }
        if (y_f32) y_f32[static_cast<size_t>(m0 + tok0) * N + r0] = v;
      }
      if (tok1 < rem) {
        const float v = acc[t][1] * (ws0 * xs1);
        if constexpr (OUT_BF16) { if (y_bf16) y_bf16[static_cast<size_t>(m0 + tok1) * N + r0] = __float2bfloat16_rn(v); }
        if (y_f32) y_f32[static_cast<size_t>(m0 + tok1) * N + r0] = v;
      }
    }
    if (r8 < N) {
      if (tok0 < rem) {
        const float v = acc[t][2] * (ws8 * xs0);
        if constexpr (OUT_BF16) { if (y_bf16) y_bf16[static_cast<size_t>(m0 + tok0) * N + r8] = __float2bfloat16_rn(v); }
        if (y_f32) y_f32[static_cast<size_t>(m0 + tok0) * N + r8] = v;
      }
      if (tok1 < rem) {
        const float v = acc[t][3] * (ws8 * xs1);
        if constexpr (OUT_BF16) { if (y_bf16) y_bf16[static_cast<size_t>(m0 + tok1) * N + r8] = __float2bfloat16_rn(v); }
        if (y_f32) y_f32[static_cast<size_t>(m0 + tok1) * N + r8] = v;
      }
    }
  }
}

// =============================================================================
// 4. Fused GateUp + SwiGLU -> NVFP4 Activation Output (M=1..16)
//    - Eliminates [M, 19968] BF16 intermediate write + read completely!
//    - In-warp ZERO-SMEM 16-row block quant epilogue with ceiling scale bump-up
// =============================================================================

__device__ __forceinline__ float silu_mul_f32(float g, float u) {
  return (g / (1.0f + expf(-g))) * u;
}

// Warp-level zero-SMEM quantization of 16 contiguous rows (v_lo = row grp, v_hi = row grp+8)
// held across grp=0..7 at fixed t4 -> writes 1 uint2 (8B) + 1 scale byte directly to L2!
__device__ __forceinline__ void warp_quant16_rows_to_nvfp4(
    float v_lo, float v_hi, float inv_down_s2,
    int grp, bool valid_tok, bool valid_tile,
    uint8_t* __restrict__ dst_q_row,
    uint8_t* __restrict__ dst_sc_row,
    int32_t r_tile) {
  // 3-step amax across grp=0..7 (xor masks 4, 8, 16 keep t4 invariant!)
  float am = fmaxf(fabsf(v_lo), fabsf(v_hi));
  am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 4));
  am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 8));
  am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 16));

  float scf = 0.0f;
  const uint8_t sc8 = quant_block_scale_rtne_ue4m3(am, inv_down_s2, scf);
  const float inv   = (scf > 0.0f) ? (inv_down_s2 / scf) : 0.0f;

  // Pair adjacent rows (grp=0,1), (2,3), (4,5), (6,7)
  const float v_lo_pair = __shfl_xor_sync(0xFFFFFFFFu, v_lo, 4);
  const float v_hi_pair = __shfl_xor_sync(0xFFFFFFFFu, v_hi, 4);
  const uint32_t b_lo = static_cast<uint32_t>(f32x2_to_e2m1x2_hw(v_lo * inv, v_lo_pair * inv));
  const uint32_t b_hi = static_cast<uint32_t>(f32x2_to_e2m1x2_hw(v_hi * inv, v_hi_pair * inv));

  // Gather even grp (0,2,4,6) bytes into grp==0
  const uint32_t b_lo_g2 = __shfl_down_sync(0xFFFFFFFFu, b_lo, 8);
  const uint32_t b_lo_g4 = __shfl_down_sync(0xFFFFFFFFu, b_lo, 16);
  const uint32_t b_lo_g6 = __shfl_down_sync(0xFFFFFFFFu, b_lo_g2, 16);
  const uint32_t p0 = b_lo | (b_lo_g2 << 8) | (b_lo_g4 << 16) | (b_lo_g6 << 24);

  const uint32_t b_hi_g2 = __shfl_down_sync(0xFFFFFFFFu, b_hi, 8);
  const uint32_t b_hi_g4 = __shfl_down_sync(0xFFFFFFFFu, b_hi, 16);
  const uint32_t b_hi_g6 = __shfl_down_sync(0xFFFFFFFFu, b_hi_g2, 16);
  const uint32_t p1 = b_hi | (b_hi_g2 << 8) | (b_hi_g4 << 16) | (b_hi_g6 << 24);

  if (grp == 0 && valid_tok && valid_tile) {
    reinterpret_cast<uint2*>(dst_q_row)[r_tile] = make_uint2(p0, p1);
    dst_sc_row[r_tile] = sc8;
  }
}

// M=1 Ultra-Fast Single-Barrier Fused GateUp + SwiGLU -> NVFP4 (ZERO barriers inside K loop!)
template <int WARPS, bool P6>
__global__ __launch_bounds__(WARPS * 32, 4)
void k_nvfp4_w4a4_gate_up_swiglu_m1_fast(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    int32_t inter_N, int32_t n_k128, int32_t n_k256,
    SegmentScale2Desc seg_s2, uint8_t p6_bo,
    Nvfp4ActMatrix x_nv,
    float down_input_scale,
    Nvfp4ActMatrix h_nv_out,
    __nv_bfloat16* __restrict__ h_bf16_out) {
  constexpr int NTHR = WARPS * 32;
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const int rg   = static_cast<int>(blockIdx.x) * WARPS + wid;

  const int n_inter_tiles = (inter_N + 15) >> 4;
  const bool rg_valid     = (rg < n_inter_tiles);
  const int rg_up         = rg + n_inter_tiles;
  const int r0            = rg * 16 + grp;
  const int r8            = r0 + 8;

  const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const int src_a    = (grp << 1) | (t4 & 1);
  const int g_q_base = rg * n_k128;
  const int u_q_base = rg_up * n_k128;
  const int g_s_base = rg * n_k256;
  const int u_s_base = rg_up * n_k256;

  uint4 gq0 = make_uint4(0u, 0u, 0u, 0u), gq1 = make_uint4(0u, 0u, 0u, 0u);
  uint4 uq0 = make_uint4(0u, 0u, 0u, 0u), uq1 = make_uint4(0u, 0u, 0u, 0u);
  if (rg_valid && n_k128 > 0) {
    ld_global_ef_256b(q_tiles + static_cast<size_t>(g_q_base) * 1024ull + (lane << 5), gq0, gq1);
    ld_global_ef_256b(q_tiles + static_cast<size_t>(u_q_base) * 1024ull + (lane << 5), uq0, uq1);
  }
  uint4 g_sfa = (rg_valid && n_k256 > 0)
      ? load_scale_tile_k256<P6>(s_tiles, g_s_base, lane, bo4) : make_uint4(0u, 0u, 0u, 0u);
  uint4 u_sfa = (rg_valid && n_k256 > 0)
      ? load_scale_tile_k256<P6>(s_tiles, u_s_base, lane, bo4) : make_uint4(0u, 0u, 0u, 0u);

  GLIMMER_PDL_WAIT();

  alignas(16) __shared__ uint8_t s_bq[4096];  // up to K=8192 (Glimmer H=6656 -> 3328 B!)
  alignas(16) __shared__ uint8_t s_bs[512];   // up to K=8192 (Glimmer H=6656 -> 416 B!)
  const int q_u4 = x_nv.K_pad >> 5;
  const int s_u4 = x_nv.K_pad >> 8;
  const uint4* xq4 = reinterpret_cast<const uint4*>(x_nv.q);
  const uint4* xs4 = reinterpret_cast<const uint4*>(x_nv.sc);
  uint4* sq4 = reinterpret_cast<uint4*>(s_bq);
  uint4* ss4 = reinterpret_cast<uint4*>(s_bs);
  for (int i = tid; i < q_u4; i += NTHR) sq4[i] = __ldg(xq4 + i);
  for (int i = tid; i < s_u4; i += NTHR) ss4[i] = __ldg(xs4 + i);
  if (blockIdx.x == 0 && tid == 0 && h_nv_out.s2 != nullptr && down_input_scale > 0.0f) {
    h_nv_out.s2[0] = down_input_scale;
  }
  __syncthreads();

  if (!rg_valid) {
    GLIMMER_PDL_LAUNCH_DEPENDENTS();
    return;
  }

  float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
  float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

  for (int k128 = 0; k128 < n_k128; ++k128) {
    const bool has_next = (k128 + 1 < n_k128);
    const uint32_t gsfa0_sh = __shfl_sync(0xFFFFFFFFu, (k128 & 1) ? g_sfa.z : g_sfa.x, src_a);
    const uint32_t gsfa1_sh = __shfl_sync(0xFFFFFFFFu, (k128 & 1) ? g_sfa.w : g_sfa.y, src_a);
    const uint32_t usfa0_sh = __shfl_sync(0xFFFFFFFFu, (k128 & 1) ? u_sfa.z : u_sfa.x, src_a);
    const uint32_t usfa1_sh = __shfl_sync(0xFFFFFFFFu, (k128 & 1) ? u_sfa.w : u_sfa.y, src_a);
    const uint32_t gsfa0 = (t4 < 2) ? gsfa0_sh : 0u;
    const uint32_t gsfa1 = (t4 < 2) ? gsfa1_sh : 0u;
    const uint32_t usfa0 = (t4 < 2) ? usfa0_sh : 0u;
    const uint32_t usfa1 = (t4 < 2) ? usfa1_sh : 0u;

    const int kb = k128 * 64;
    const int sb = k128 * 8;
    const uint32_t b0_0 = (grp == 0) ? *reinterpret_cast<const uint32_t*>(&s_bq[kb +  0 + (t4 << 2)]) : 0u;
    const uint32_t b1_0 = (grp == 0) ? *reinterpret_cast<const uint32_t*>(&s_bq[kb + 16 + (t4 << 2)]) : 0u;
    const uint32_t sfb0 = (lane == 0) ? *reinterpret_cast<const uint32_t*>(&s_bs[sb + 0]) : 0u;
    const uint32_t b0_1 = (grp == 0) ? *reinterpret_cast<const uint32_t*>(&s_bq[kb + 32 + (t4 << 2)]) : 0u;
    const uint32_t b1_1 = (grp == 0) ? *reinterpret_cast<const uint32_t*>(&s_bq[kb + 48 + (t4 << 2)]) : 0u;
    const uint32_t sfb1 = (lane == 0) ? *reinterpret_cast<const uint32_t*>(&s_bs[sb + 4]) : 0u;

    // Issue Gate MMA, then immediately overwrite gq0/gq1 with next tile (cuts register pressure!)
    mma_m16n8k64_nvfp4(g0, g1, g2, g3, gq0.x, gq0.y, gq0.z, gq0.w, b0_0, b1_0, gsfa0, sfb0);
    mma_m16n8k64_nvfp4(g0, g1, g2, g3, gq1.x, gq1.y, gq1.z, gq1.w, b0_1, b1_1, gsfa1, sfb1);
    if (has_next) {
      ld_global_ef_256b(q_tiles + static_cast<size_t>(g_q_base + k128 + 1) * 1024ull + (lane << 5), gq0, gq1);
    }
    if ((k128 & 1) == 1 && has_next) {
      g_sfa = load_scale_tile_k256<P6>(s_tiles, g_s_base + ((k128 + 1) >> 1), lane, bo4);
    }

    mma_m16n8k64_nvfp4(u0, u1, u2, u3, uq0.x, uq0.y, uq0.z, uq0.w, b0_0, b1_0, usfa0, sfb0);
    mma_m16n8k64_nvfp4(u0, u1, u2, u3, uq1.x, uq1.y, uq1.z, uq1.w, b0_1, b1_1, usfa1, sfb1);
    if (has_next) {
      ld_global_ef_256b(q_tiles + static_cast<size_t>(u_q_base + k128 + 1) * 1024ull + (lane << 5), uq0, uq1);
    }
    if ((k128 & 1) == 1 && has_next) {
      u_sfa = load_scale_tile_k256<P6>(s_tiles, u_s_base + ((k128 + 1) >> 1), lane, bo4);
    }
  }

  const float xs    = __ldg(x_nv.s2);
  const float ws_g0 = (r0 < inter_N) ? (seg_s2.get(r0) * xs) : 0.0f;
  const float ws_g8 = (r8 < inter_N) ? (seg_s2.get(r8) * xs) : 0.0f;
  const float ws_u0 = (r0 < inter_N) ? (seg_s2.get(inter_N + r0) * xs) : 0.0f;
  const float ws_u8 = (r8 < inter_N) ? (seg_s2.get(inter_N + r8) * xs) : 0.0f;

  const float h_r0 = (r0 < inter_N) ? silu_mul_f32(g0 * ws_g0, u0 * ws_u0) : 0.0f;
  const float h_r8 = (r8 < inter_N) ? silu_mul_f32(g2 * ws_g8, u2 * ws_u8) : 0.0f;

  if (h_bf16_out != nullptr && t4 == 0) {
    if (r0 < inter_N) h_bf16_out[r0] = __float2bfloat16_rn(h_r0);
    if (r8 < inter_N) h_bf16_out[r8] = __float2bfloat16_rn(h_r8);
  }
  if (h_nv_out.q != nullptr && down_input_scale > 0.0f) {
    warp_quant16_rows_to_nvfp4(
        h_r0, h_r8, 1.0f / down_input_scale, grp, (t4 == 0), true,
        h_nv_out.q, h_nv_out.sc, rg);
  }
  GLIMMER_PDL_LAUNCH_DEPENDENTS();
}

template <int NT, int WARPS, bool P6>
__global__ __launch_bounds__(WARPS * 32, 4)
void k_nvfp4_w4a4_gate_up_swiglu_mb(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    int32_t inter_N, int32_t n_k128, int32_t n_k256,
    SegmentScale2Desc seg_s2, uint8_t p6_bo,
    Nvfp4ActMatrix x_nv, int32_t M,
    float down_input_scale,
    Nvfp4ActMatrix h_nv_out,
    __nv_bfloat16* __restrict__ h_bf16_out) {
  constexpr int M_TILE = NT * 8;
  constexpr int NTHR   = WARPS * 32;
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const int rg   = static_cast<int>(blockIdx.x) * WARPS + wid;
  const int m0   = static_cast<int>(blockIdx.y) * M_TILE;
  if (m0 >= M) return;
  const int rem  = min(M_TILE, M - m0);

  const int n_inter_tiles = (inter_N + 15) >> 4;
  const bool rg_valid     = (rg < n_inter_tiles);
  const int rg_up         = rg + n_inter_tiles;
  const int r0            = rg * 16 + grp;
  const int r8            = r0 + 8;

  alignas(16) __shared__ uint8_t s_bq[M_TILE][256];
  alignas(16) __shared__ uint8_t s_bs[M_TILE][32];
  __shared__ float s_xs2[M_TILE];

  const uint32_t bo4   = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const int src_a      = (grp << 1) | (t4 & 1);
  const int g_q_base   = rg * n_k128;
  const int u_q_base   = rg_up * n_k128;
  const int g_s_base   = rg * n_k256;
  const int u_s_base   = rg_up * n_k256;
  const int q_stride   = x_nv.K_pad >> 1;
  const int s_stride   = x_nv.K_pad >> 4;

  // Prefetch tile-0 gate & up weights before PDL wait
  uint4 gq0 = make_uint4(0u, 0u, 0u, 0u), gq1 = make_uint4(0u, 0u, 0u, 0u);
  uint4 uq0 = make_uint4(0u, 0u, 0u, 0u), uq1 = make_uint4(0u, 0u, 0u, 0u);
  if (rg_valid && n_k128 > 0) {
    ld_global_ef_256b(q_tiles + static_cast<size_t>(g_q_base) * 1024ull + (lane << 5), gq0, gq1);
    ld_global_ef_256b(q_tiles + static_cast<size_t>(u_q_base) * 1024ull + (lane << 5), uq0, uq1);
  }
  uint4 g_sfa = (rg_valid && n_k256 > 0)
      ? load_scale_tile_k256<P6>(s_tiles, g_s_base, lane, bo4) : make_uint4(0u, 0u, 0u, 0u);
  uint4 u_sfa = (rg_valid && n_k256 > 0)
      ? load_scale_tile_k256<P6>(s_tiles, u_s_base, lane, bo4) : make_uint4(0u, 0u, 0u, 0u);

  GLIMMER_PDL_WAIT();

  if (tid < M_TILE) {
    s_xs2[tid] = (tid < rem) ? __ldg(x_nv.s2 + m0 + tid) : 0.0f;
    if (blockIdx.x == 0 && tid < rem && h_nv_out.s2 != nullptr && down_input_scale > 0.0f) {
      h_nv_out.s2[m0 + tid] = down_input_scale;
    }
  }

  float acc_g[NT][4], acc_u[NT][4];
  #pragma unroll
  for (int t = 0; t < NT; ++t) {
    acc_g[t][0] = 0.0f; acc_g[t][1] = 0.0f; acc_g[t][2] = 0.0f; acc_g[t][3] = 0.0f;
    acc_u[t][0] = 0.0f; acc_u[t][1] = 0.0f; acc_u[t][2] = 0.0f; acc_u[t][3] = 0.0f;
  }

  for (int k128_base = 0; k128_base < n_k128; k128_base += 4) {
    const int n_sub128 = min(4, n_k128 - k128_base);
    const int n_c16    = n_sub128 << 2;

    for (int idx = tid; idx < M_TILE * 16; idx += NTHR) {
      const int tm = idx >> 4;
      const int c  = idx & 15;
      const int sw = c ^ (tm & 7);
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (tm < rem && c < n_c16) {
        v = __ldg(reinterpret_cast<const uint4*>(
            x_nv.q + static_cast<size_t>(m0 + tm) * q_stride + (k128_base << 6)) + c);
      }
      reinterpret_cast<uint4*>(s_bq[tm])[sw] = v;
    }
    for (int idx = tid; idx < M_TILE * 8; idx += NTHR) {
      const int tm = idx >> 3;
      const int s  = idx & 7;
      const int sw = s ^ (tm & 7);
      uint32_t v = 0u;
      if (tm < rem && s < (n_sub128 << 1)) {
        v = __ldg(reinterpret_cast<const uint32_t*>(
            x_nv.sc + static_cast<size_t>(m0 + tm) * s_stride + (k128_base << 3)) + s);
      }
      reinterpret_cast<uint32_t*>(s_bs[tm])[sw] = v;
    }
    __syncthreads();

    if (rg_valid) {
      #pragma unroll
      for (int sub = 0; sub < 4; ++sub) {
        if (sub >= n_sub128) break;
        const int k128 = k128_base + sub;
        const bool has_next = (k128 + 1 < n_k128);

        uint4 ngq0 = make_uint4(0u, 0u, 0u, 0u), ngq1 = make_uint4(0u, 0u, 0u, 0u);
        uint4 nuq0 = make_uint4(0u, 0u, 0u, 0u), nuq1 = make_uint4(0u, 0u, 0u, 0u);
        if (has_next) {
          ld_global_ef_256b(q_tiles + static_cast<size_t>(g_q_base + k128 + 1) * 1024ull + (lane << 5), ngq0, ngq1);
          ld_global_ef_256b(q_tiles + static_cast<size_t>(u_q_base + k128 + 1) * 1024ull + (lane << 5), nuq0, nuq1);
        }

        const uint32_t gsfa0_sh = __shfl_sync(0xFFFFFFFFu, (sub & 1) ? g_sfa.z : g_sfa.x, src_a);
        const uint32_t gsfa1_sh = __shfl_sync(0xFFFFFFFFu, (sub & 1) ? g_sfa.w : g_sfa.y, src_a);
        const uint32_t usfa0_sh = __shfl_sync(0xFFFFFFFFu, (sub & 1) ? u_sfa.z : u_sfa.x, src_a);
        const uint32_t usfa1_sh = __shfl_sync(0xFFFFFFFFu, (sub & 1) ? u_sfa.w : u_sfa.y, src_a);
        const uint32_t gsfa0 = (t4 < 2) ? gsfa0_sh : 0u;
        const uint32_t gsfa1 = (t4 < 2) ? gsfa1_sh : 0u;
        const uint32_t usfa0 = (t4 < 2) ? usfa0_sh : 0u;
        const uint32_t usfa1 = (t4 < 2) ? usfa1_sh : 0u;

        uint4 next_g_sfa = g_sfa, next_u_sfa = u_sfa;
        if ((sub & 1) == 1 && has_next) {
          next_g_sfa = load_scale_tile_k256<P6>(s_tiles, g_s_base + ((k128 + 1) >> 1), lane, bo4);
          next_u_sfa = load_scale_tile_k256<P6>(s_tiles, u_s_base + ((k128 + 1) >> 1), lane, bo4);
        }

        // First K=64 half: share b0, b1, sfb across Gate & Up MMAs!
        {
          const int s64 = sub << 1;
          const int c0  = (s64 << 1) ^ grp;
          const int c1  = ((s64 << 1) | 1) ^ grp;
          const int sb  = (s64 ^ grp) << 2;
          #pragma unroll
          for (int t = 0; t < NT; ++t) {
            const int tok = (t << 3) + grp;
            const uint32_t b0  = *reinterpret_cast<const uint32_t*>(&s_bq[tok][(c0 << 4) + (t4 << 2)]);
            const uint32_t b1  = *reinterpret_cast<const uint32_t*>(&s_bq[tok][(c1 << 4) + (t4 << 2)]);
            const uint32_t sfb = (t4 == 0) ? *reinterpret_cast<const uint32_t*>(&s_bs[tok][sb]) : 0u;
            mma_m16n8k64_nvfp4(acc_g[t][0], acc_g[t][1], acc_g[t][2], acc_g[t][3],
                               gq0.x, gq0.y, gq0.z, gq0.w, b0, b1, gsfa0, sfb);
            mma_m16n8k64_nvfp4(acc_u[t][0], acc_u[t][1], acc_u[t][2], acc_u[t][3],
                               uq0.x, uq0.y, uq0.z, uq0.w, b0, b1, usfa0, sfb);
          }
        }
        // Second K=64 half: share b0, b1, sfb across Gate & Up MMAs!
        {
          const int s64 = (sub << 1) | 1;
          const int c0  = (s64 << 1) ^ grp;
          const int c1  = ((s64 << 1) | 1) ^ grp;
          const int sb  = (s64 ^ grp) << 2;
          #pragma unroll
          for (int t = 0; t < NT; ++t) {
            const int tok = (t << 3) + grp;
            const uint32_t b0  = *reinterpret_cast<const uint32_t*>(&s_bq[tok][(c0 << 4) + (t4 << 2)]);
            const uint32_t b1  = *reinterpret_cast<const uint32_t*>(&s_bq[tok][(c1 << 4) + (t4 << 2)]);
            const uint32_t sfb = (t4 == 0) ? *reinterpret_cast<const uint32_t*>(&s_bs[tok][sb]) : 0u;
            mma_m16n8k64_nvfp4(acc_g[t][0], acc_g[t][1], acc_g[t][2], acc_g[t][3],
                               gq1.x, gq1.y, gq1.z, gq1.w, b0, b1, gsfa1, sfb);
            mma_m16n8k64_nvfp4(acc_u[t][0], acc_u[t][1], acc_u[t][2], acc_u[t][3],
                               uq1.x, uq1.y, uq1.z, uq1.w, b0, b1, usfa1, sfb);
          }
        }

        gq0 = ngq0; gq1 = ngq1;
        uq0 = nuq0; uq1 = nuq1;
        if ((sub & 1) == 1) { g_sfa = next_g_sfa; u_sfa = next_u_sfa; }
      }
    }
    if (k128_base + 4 < n_k128) __syncthreads();
  }

  if (!rg_valid) {
    GLIMMER_PDL_LAUNCH_DEPENDENTS();
    return;
  }

  const float ws_g0 = (r0 < inter_N) ? seg_s2.get(r0) : 0.0f;
  const float ws_g8 = (r8 < inter_N) ? seg_s2.get(r8) : 0.0f;
  const float ws_u0 = (r0 < inter_N) ? seg_s2.get(inter_N + r0) : 0.0f;
  const float ws_u8 = (r8 < inter_N) ? seg_s2.get(inter_N + r8) : 0.0f;
  const float inv_dn_s2 = (down_input_scale > 0.0f) ? (1.0f / down_input_scale) : 0.0f;
  const bool emit_nv    = (h_nv_out.q != nullptr && down_input_scale > 0.0f);
  const int h_q_stride  = h_nv_out.K_pad >> 1;
  const int h_s_stride  = h_nv_out.K_pad >> 4;

  #pragma unroll
  for (int t = 0; t < NT; ++t) {
    const int tok0 = (t << 3) + (t4 << 1);
    const int tok1 = tok0 + 1;
    const float xs0 = s_xs2[tok0];
    const float xs1 = s_xs2[tok1];

    const float h0_r0 = (tok0 < rem && r0 < inter_N)
        ? silu_mul_f32(acc_g[t][0] * (ws_g0 * xs0), acc_u[t][0] * (ws_u0 * xs0)) : 0.0f;
    const float h0_r8 = (tok0 < rem && r8 < inter_N)
        ? silu_mul_f32(acc_g[t][2] * (ws_g8 * xs0), acc_u[t][2] * (ws_u8 * xs0)) : 0.0f;
    const float h1_r0 = (tok1 < rem && r0 < inter_N)
        ? silu_mul_f32(acc_g[t][1] * (ws_g0 * xs1), acc_u[t][1] * (ws_u0 * xs1)) : 0.0f;
    const float h1_r8 = (tok1 < rem && r8 < inter_N)
        ? silu_mul_f32(acc_g[t][3] * (ws_g8 * xs1), acc_u[t][3] * (ws_u8 * xs1)) : 0.0f;

    if (h_bf16_out != nullptr) {
      if (tok0 < rem) {
        if (r0 < inter_N) h_bf16_out[static_cast<size_t>(m0 + tok0) * inter_N + r0] = __float2bfloat16_rn(h0_r0);
        if (r8 < inter_N) h_bf16_out[static_cast<size_t>(m0 + tok0) * inter_N + r8] = __float2bfloat16_rn(h0_r8);
      }
      if (tok1 < rem) {
        if (r0 < inter_N) h_bf16_out[static_cast<size_t>(m0 + tok1) * inter_N + r0] = __float2bfloat16_rn(h1_r0);
        if (r8 < inter_N) h_bf16_out[static_cast<size_t>(m0 + tok1) * inter_N + r8] = __float2bfloat16_rn(h1_r8);
      }
    }

    if (emit_nv) {
      const int gtok0 = m0 + tok0;
      const int gtok1 = m0 + tok1;
      warp_quant16_rows_to_nvfp4(
          h0_r0, h0_r8, inv_dn_s2, grp, (tok0 < rem), true,
          h_nv_out.q + static_cast<size_t>(min(gtok0, M - 1)) * h_q_stride,
          h_nv_out.sc + static_cast<size_t>(min(gtok0, M - 1)) * h_s_stride,
          rg);
      warp_quant16_rows_to_nvfp4(
          h1_r0, h1_r8, inv_dn_s2, grp, (tok1 < rem), true,
          h_nv_out.q + static_cast<size_t>(min(gtok1, M - 1)) * h_q_stride,
          h_nv_out.sc + static_cast<size_t>(min(gtok1, M - 1)) * h_s_stride,
          rg);
    }
  }
  GLIMMER_PDL_LAUNCH_DEPENDENTS();
}

// =============================================================================
// 5. Ultra-Fast M=1..16 W4A16 Exact BF16-Activation Kernels
//    - M=1..4: 256-bit v8.b32 SIMT outer-product (ZERO weight SMEM, SMEM broadcast X)
//    - M=5..16: 256-bit v8.b32 + native BF16 Tensor Core `mma.m16n8k16.bf16`
// =============================================================================

__device__ __forceinline__ float dot8_fp4_bf16(uint32_t w32, const float2 x[4]) {
  const float2 w0 = fp4x2_to_f2_hw(static_cast<uint8_t>(w32));
  const float2 w1 = fp4x2_to_f2_hw(static_cast<uint8_t>(w32 >> 8));
  const float2 w2 = fp4x2_to_f2_hw(static_cast<uint8_t>(w32 >> 16));
  const float2 w3 = fp4x2_to_f2_hw(static_cast<uint8_t>(w32 >> 24));
  float s = w0.x * x[0].x;
  s = fmaf(w0.y, x[0].y, s);
  s = fmaf(w1.x, x[1].x, s);
  s = fmaf(w1.y, x[1].y, s);
  s = fmaf(w2.x, x[2].x, s);
  s = fmaf(w2.y, x[2].y, s);
  s = fmaf(w3.x, x[3].x, s);
  s = fmaf(w3.y, x[3].y, s);
  return s;
}

__device__ __forceinline__ void load8_bf16_f2(const __nv_bfloat16* p, float2 out[4]) {
  const uint4 u = *reinterpret_cast<const uint4*>(p);
  out[0] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
  out[1] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
  out[2] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
  out[3] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
}

template <int BM, int WARPS, bool P6, bool OUT_BF16>
__global__ __launch_bounds__(WARPS * 32, 4)
void k_nvfp4_w4a16_simt_bm(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    int32_t N, int32_t K, int32_t n_k128, int32_t n_k256,
    SegmentScale2Desc seg_s2, uint8_t p6_bo,
    const __nv_bfloat16* __restrict__ x_bf16, int32_t m_off, int32_t m_cnt,
    __nv_bfloat16* __restrict__ y_bf16,
    float* __restrict__ y_f32,
    float out_scale) {
  static_assert(BM >= 1 && BM <= 4, "k_nvfp4_w4a16_simt_bm expects BM in [1,4]");
  constexpr int NTHR = WARPS * 32;
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const int rg   = static_cast<int>(blockIdx.x) * WARPS + wid;
  const int r0   = rg * 16 + grp;
  const int r8   = r0 + 8;
  const bool rg_valid = (rg * 16 < N);

  // K_CHUNK = 512 BF16/token -> 1 KB (BM=1) .. 4 KB (BM=4) SMEM!
  alignas(16) __shared__ __nv_bfloat16 s_x[BM][512];

  const uint32_t bo4   = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const int q_base     = rg * n_k128;
  const int s_base     = rg * n_k256;
  const int K8         = K >> 3;
  const int b16_hi     = (t4 >> 1);  // 0 for t4=0,1; 1 for t4=2,3

  // Prefetch tile-0 weights before PDL wait
  uint4 q0 = make_uint4(0u, 0u, 0u, 0u), q1 = make_uint4(0u, 0u, 0u, 0u);
  if (rg_valid && n_k128 > 0) {
    ld_global_ef_256b(q_tiles + static_cast<size_t>(q_base) * 1024ull + (lane << 5), q0, q1);
  }
  uint4 sfa_lane = (rg_valid && n_k256 > 0)
      ? load_scale_tile_k256<P6>(s_tiles, s_base, lane, bo4)
      : make_uint4(0u, 0u, 0u, 0u);

  GLIMMER_PDL_WAIT();

  float acc0[BM], acc8[BM];
  #pragma unroll
  for (int m = 0; m < BM; ++m) { acc0[m] = 0.0f; acc8[m] = 0.0f; }

  for (int k128_base = 0; k128_base < n_k128; k128_base += 4) {
    const int n_sub128 = min(4, n_k128 - k128_base);
    const int elem8_base = k128_base << 4;  // in units of 8 BF16s (128 / 8 = 16)

    // Cooperative load of s_x[BM][512] (64 uint4/tok)
    for (int idx = tid; idx < BM * 64; idx += NTHR) {
      const int m  = idx >> 6;
      const int c8 = idx & 63;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (m < m_cnt && (elem8_base + c8) < K8) {
        v = __ldg(reinterpret_cast<const uint4*>(
            x_bf16 + static_cast<size_t>(m_off + m) * K) + elem8_base + c8);
      }
      reinterpret_cast<uint4*>(s_x[m])[c8] = v;
    }
    __syncthreads();

    if (rg_valid) {
      #pragma unroll
      for (int sub = 0; sub < 4; ++sub) {
        if (sub >= n_sub128) break;
        const int k128 = k128_base + sub;
        const bool has_next = (k128 + 1 < n_k128);
        uint4 nq0 = make_uint4(0u, 0u, 0u, 0u), nq1 = make_uint4(0u, 0u, 0u, 0u);
        if (has_next) {
          ld_global_ef_256b(
              q_tiles + static_cast<size_t>(q_base + k128 + 1) * 1024ull + (lane << 5),
              nq0, nq1);
        }

        // Gather the 4 scales for k64=0 and k64=1 for BOTH row grp and row grp+8
        const uint32_t sc_r0_0 = __shfl_sync(0xFFFFFFFFu, (sub & 1) ? sfa_lane.z : sfa_lane.x, grp * 2 + 0);
        const uint32_t sc_r8_0 = __shfl_sync(0xFFFFFFFFu, (sub & 1) ? sfa_lane.z : sfa_lane.x, grp * 2 + 1);
        const uint32_t sc_r0_1 = __shfl_sync(0xFFFFFFFFu, (sub & 1) ? sfa_lane.w : sfa_lane.y, grp * 2 + 0);
        const uint32_t sc_r8_1 = __shfl_sync(0xFFFFFFFFu, (sub & 1) ? sfa_lane.w : sfa_lane.y, grp * 2 + 1);

        uint4 next_sfa = sfa_lane;
        if ((sub & 1) == 1 && has_next) {
          next_sfa = load_scale_tile_k256<P6>(s_tiles, s_base + ((k128 + 1) >> 1), lane, bo4);
        }

        const int sh_lo = b16_hi * 8;
        const int sh_hi = (b16_hi + 2) * 8;
        const float s0_a = ue4m3_to_f32(static_cast<uint8_t>(sc_r0_0 >> sh_lo));
        const float s8_a = ue4m3_to_f32(static_cast<uint8_t>(sc_r8_0 >> sh_lo));
        const float s0_b = ue4m3_to_f32(static_cast<uint8_t>(sc_r0_0 >> sh_hi));
        const float s8_b = ue4m3_to_f32(static_cast<uint8_t>(sc_r8_0 >> sh_hi));
        const float s0_c = ue4m3_to_f32(static_cast<uint8_t>(sc_r0_1 >> sh_lo));
        const float s8_c = ue4m3_to_f32(static_cast<uint8_t>(sc_r8_1 >> sh_lo));
        const float s0_d = ue4m3_to_f32(static_cast<uint8_t>(sc_r0_1 >> sh_hi));
        const float s8_d = ue4m3_to_f32(static_cast<uint8_t>(sc_r8_1 >> sh_hi));

        const int k_loc = sub * 128 + (t4 << 3);

        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          float2 xv[4];
          load8_bf16_f2(&s_x[m][k_loc + 0], xv);
          acc0[m] = fmaf(dot8_fp4_bf16(q0.x, xv), s0_a, acc0[m]);
          acc8[m] = fmaf(dot8_fp4_bf16(q0.y, xv), s8_a, acc8[m]);

          load8_bf16_f2(&s_x[m][k_loc + 32], xv);
          acc0[m] = fmaf(dot8_fp4_bf16(q0.z, xv), s0_b, acc0[m]);
          acc8[m] = fmaf(dot8_fp4_bf16(q0.w, xv), s8_b, acc8[m]);

          load8_bf16_f2(&s_x[m][k_loc + 64], xv);
          acc0[m] = fmaf(dot8_fp4_bf16(q1.x, xv), s0_c, acc0[m]);
          acc8[m] = fmaf(dot8_fp4_bf16(q1.y, xv), s8_c, acc8[m]);

          load8_bf16_f2(&s_x[m][k_loc + 96], xv);
          acc0[m] = fmaf(dot8_fp4_bf16(q1.z, xv), s0_d, acc0[m]);
          acc8[m] = fmaf(dot8_fp4_bf16(q1.w, xv), s8_d, acc8[m]);
        }

        q0 = nq0;
        q1 = nq1;
        if ((sub & 1) == 1) sfa_lane = next_sfa;
      }
    }
    if (k128_base + 4 < n_k128) __syncthreads();
  }

  GLIMMER_PDL_LAUNCH_DEPENDENTS();
  if (!rg_valid) return;

  const float ws0 = (r0 < N) ? (seg_s2.get(r0) * out_scale) : 0.0f;
  const float ws8 = (r8 < N) ? (seg_s2.get(r8) * out_scale) : 0.0f;

  // Reduce across t4=0..3 (ONLY 2 warp shuffles!)
  #pragma unroll
  for (int m = 0; m < BM; ++m) {
    float v0 = acc0[m];
    float v8 = acc8[m];
    v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 1);
    v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 2);
    v8 += __shfl_xor_sync(0xFFFFFFFFu, v8, 1);
    v8 += __shfl_xor_sync(0xFFFFFFFFu, v8, 2);
    if (t4 == 0 && m < m_cnt) {
      const size_t base_y = static_cast<size_t>(m_off + m) * N;
      if (r0 < N) {
        const float o0 = v0 * ws0;
        if constexpr (OUT_BF16) { if (y_bf16) y_bf16[base_y + r0] = __float2bfloat16_rn(o0); }
        if (y_f32) y_f32[base_y + r0] = o0;
      }
      if (r8 < N) {
        const float o8 = v8 * ws8;
        if constexpr (OUT_BF16) { if (y_bf16) y_bf16[base_y + r8] = __float2bfloat16_rn(o8); }
        if (y_f32) y_f32[base_y + r8] = o8;
      }
    }
  }
}

// Helper: Issue 2x mma.m16n8k16.f16 for 32 K elements (q_r0, q_r8 held across t4=0..3)
// Pure 2-instruction FP4x2*UE4M3 -> FP16x2 (0.0 bit loss for all normal BF16 activations in [6.1e-5, 65504]!)
template <int NT>
__device__ __forceinline__ void w4a16_mma_k32_step(
    float (&acc)[NT][4],
    uint32_t q_r0, uint32_t q_r8,
    uint8_t sc_r0_0, uint8_t sc_r8_0,
    uint8_t sc_r0_1, uint8_t sc_r8_1,
    const __half (&s_b)[NT * 8][256],
    int k32_idx, int lane, int grp, int t4) {
  const int base = lane & ~3;
  const int sh   = t4 << 3;
  // First k16 (cols 0..15 of this k32)
  {
    const uint32_t w0_lo = __shfl_sync(0xFFFFFFFFu, q_r0, base + 0);
    const uint32_t w0_hi = __shfl_sync(0xFFFFFFFFu, q_r0, base + 1);
    const uint32_t w8_lo = __shfl_sync(0xFFFFFFFFu, q_r8, base + 0);
    const uint32_t w8_hi = __shfl_sync(0xFFFFFFFFu, q_r8, base + 1);
    const __half2 sc08 = fp8x2_e4m3_to_h2(
        static_cast<uint16_t>(sc_r0_0) | (static_cast<uint16_t>(sc_r8_0) << 8));
    const __half2 sc0_h2 = __low2half2(sc08);
    const __half2 sc8_h2 = __high2half2(sc08);
    const uint32_t a0 = fp4x2_scaled_to_f16x2_bits(static_cast<uint8_t>(w0_lo >> sh), sc0_h2);
    const uint32_t a1 = fp4x2_scaled_to_f16x2_bits(static_cast<uint8_t>(w8_lo >> sh), sc8_h2);
    const uint32_t a2 = fp4x2_scaled_to_f16x2_bits(static_cast<uint8_t>(w0_hi >> sh), sc0_h2);
    const uint32_t a3 = fp4x2_scaled_to_f16x2_bits(static_cast<uint8_t>(w8_hi >> sh), sc8_h2);
    const int c0 = ((k32_idx << 2) + 0) ^ grp;
    const int c1 = ((k32_idx << 2) + 1) ^ grp;
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int tok = (t << 3) + grp;
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_b[tok][(c0 << 3) + (t4 << 1)]);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_b[tok][(c1 << 3) + (t4 << 1)]);
      mma_m16n8k16_f16(acc[t][0], acc[t][1], acc[t][2], acc[t][3], a0, a1, a2, a3, b0, b1);
    }
  }
  // Second k16 (cols 16..31 of this k32)
  {
    const uint32_t w0_lo = __shfl_sync(0xFFFFFFFFu, q_r0, base + 2);
    const uint32_t w0_hi = __shfl_sync(0xFFFFFFFFu, q_r0, base + 3);
    const uint32_t w8_lo = __shfl_sync(0xFFFFFFFFu, q_r8, base + 2);
    const uint32_t w8_hi = __shfl_sync(0xFFFFFFFFu, q_r8, base + 3);
    const __half2 sc08 = fp8x2_e4m3_to_h2(
        static_cast<uint16_t>(sc_r0_1) | (static_cast<uint16_t>(sc_r8_1) << 8));
    const __half2 sc0_h2 = __low2half2(sc08);
    const __half2 sc8_h2 = __high2half2(sc08);
    const uint32_t a0 = fp4x2_scaled_to_f16x2_bits(static_cast<uint8_t>(w0_lo >> sh), sc0_h2);
    const uint32_t a1 = fp4x2_scaled_to_f16x2_bits(static_cast<uint8_t>(w8_lo >> sh), sc8_h2);
    const uint32_t a2 = fp4x2_scaled_to_f16x2_bits(static_cast<uint8_t>(w0_hi >> sh), sc0_h2);
    const uint32_t a3 = fp4x2_scaled_to_f16x2_bits(static_cast<uint8_t>(w8_hi >> sh), sc8_h2);
    const int c0 = ((k32_idx << 2) + 2) ^ grp;
    const int c1 = ((k32_idx << 2) + 3) ^ grp;
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int tok = (t << 3) + grp;
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_b[tok][(c0 << 3) + (t4 << 1)]);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_b[tok][(c1 << 3) + (t4 << 1)]);
      mma_m16n8k16_f16(acc[t][0], acc[t][1], acc[t][2], acc[t][3], a0, a1, a2, a3, b0, b1);
    }
  }
}

// M=5..16 W4A16 Native FP16 Tensor Core MMA Kernel body (NT=1 for M<=8, NT=2 for M<=16)
//   - K_CHUNK = 256 (aligned 1:1 with s_tiles K=256 period!), 8 KB SMEM, 0 bank conflicts!
template <int NT, int WARPS, bool P6, bool OUT_BF16>
__device__ __forceinline__ void d_nvfp4_w4a16_bf16_mma_mb_body(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    int32_t N, int32_t K, int32_t n_k128, int32_t n_k256,
    SegmentScale2Desc seg_s2, uint8_t p6_bo,
    const __nv_bfloat16* __restrict__ x_bf16, int32_t M,
    __nv_bfloat16* __restrict__ y_bf16,
    float* __restrict__ y_f32,
    float out_scale) {
  constexpr int M_TILE = NT * 8;
  constexpr int NTHR   = WARPS * 32;
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const int rg   = static_cast<int>(blockIdx.x) * WARPS + wid;
  const int m0   = static_cast<int>(blockIdx.y) * M_TILE;
  if (m0 >= M) return;
  const int rem  = min(M_TILE, M - m0);
  const int r0   = rg * 16 + grp;
  const int r8   = r0 + 8;
  const bool rg_valid = (rg * 16 < N);

  alignas(16) __shared__ __half s_b[M_TILE][256];  // 4 KB (NT=1) / 8 KB (NT=2)

  const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const int q_base   = rg * n_k128;
  const int s_base   = rg * n_k256;
  const int K8       = K >> 3;

  // Prefetch tile-0 weights & scales before PDL wait
  uint4 q0 = make_uint4(0u, 0u, 0u, 0u), q1 = make_uint4(0u, 0u, 0u, 0u);
  if (rg_valid && n_k128 > 0) {
    ld_global_ef_256b(q_tiles + static_cast<size_t>(q_base) * 1024ull + (lane << 5), q0, q1);
  }
  uint4 sfa_lane = (rg_valid && n_k256 > 0)
      ? load_scale_tile_k256<P6>(s_tiles, s_base, lane, bo4)
      : make_uint4(0u, 0u, 0u, 0u);

  GLIMMER_PDL_WAIT();

  float acc[NT][4];
  #pragma unroll
  for (int t = 0; t < NT; ++t) {
    acc[t][0] = 0.0f; acc[t][1] = 0.0f; acc[t][2] = 0.0f; acc[t][3] = 0.0f;
  }

  for (int k256 = 0; k256 < n_k256; ++k256) {
    const int k8_base = k256 << 5;  // 256 / 8 = 32 uint4 chunks per token
    for (int idx = tid; idx < M_TILE * 32; idx += NTHR) {
      const int tm = idx >> 5;
      const int c  = idx & 31;
      const int sw = c ^ (tm & 7);
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (tm < rem && (k8_base + c) < K8) {
        v = bf16x8_to_f16x8_clamped(__ldg(reinterpret_cast<const uint4*>(
            x_bf16 + static_cast<size_t>(m0 + tm) * K) + k8_base + c));
      }
      reinterpret_cast<uint4*>(s_b[tm])[sw] = v;
    }
    __syncthreads();

    if (rg_valid) {
      const int k128_0 = k256 << 1;
      const int k128_1 = k128_0 + 1;
      const bool has_1 = (k128_1 < n_k128);
      const bool has_next_k256 = (k256 + 1 < n_k256);

      // Prefetch second K=128 tile of this K=256 chunk
      uint4 q2 = make_uint4(0u, 0u, 0u, 0u), q3 = make_uint4(0u, 0u, 0u, 0u);
      if (has_1) {
        ld_global_ef_256b(
            q_tiles + static_cast<size_t>(q_base + k128_1) * 1024ull + (lane << 5), q2, q3);
      }

      const uint32_t s0_r0 = __shfl_sync(0xFFFFFFFFu, sfa_lane.x, grp * 2 + 0);
      const uint32_t s0_r8 = __shfl_sync(0xFFFFFFFFu, sfa_lane.x, grp * 2 + 1);
      const uint32_t s1_r0 = __shfl_sync(0xFFFFFFFFu, sfa_lane.y, grp * 2 + 0);
      const uint32_t s1_r8 = __shfl_sync(0xFFFFFFFFu, sfa_lane.y, grp * 2 + 1);
      const uint32_t s2_r0 = __shfl_sync(0xFFFFFFFFu, sfa_lane.z, grp * 2 + 0);
      const uint32_t s2_r8 = __shfl_sync(0xFFFFFFFFu, sfa_lane.z, grp * 2 + 1);
      const uint32_t s3_r0 = __shfl_sync(0xFFFFFFFFu, sfa_lane.w, grp * 2 + 0);
      const uint32_t s3_r8 = __shfl_sync(0xFFFFFFFFu, sfa_lane.w, grp * 2 + 1);

      // Process k128_0 (4 x k32 = 8 x k16)
      w4a16_mma_k32_step<NT>(acc, q0.x, q0.y,
          static_cast<uint8_t>(s0_r0),       static_cast<uint8_t>(s0_r8),
          static_cast<uint8_t>(s0_r0 >> 8),  static_cast<uint8_t>(s0_r8 >> 8),
          s_b, 0, lane, grp, t4);
      w4a16_mma_k32_step<NT>(acc, q0.z, q0.w,
          static_cast<uint8_t>(s0_r0 >> 16), static_cast<uint8_t>(s0_r8 >> 16),
          static_cast<uint8_t>(s0_r0 >> 24), static_cast<uint8_t>(s0_r8 >> 24),
          s_b, 1, lane, grp, t4);
      w4a16_mma_k32_step<NT>(acc, q1.x, q1.y,
          static_cast<uint8_t>(s1_r0),       static_cast<uint8_t>(s1_r8),
          static_cast<uint8_t>(s1_r0 >> 8),  static_cast<uint8_t>(s1_r8 >> 8),
          s_b, 2, lane, grp, t4);
      w4a16_mma_k32_step<NT>(acc, q1.z, q1.w,
          static_cast<uint8_t>(s1_r0 >> 16), static_cast<uint8_t>(s1_r8 >> 16),
          static_cast<uint8_t>(s1_r0 >> 24), static_cast<uint8_t>(s1_r8 >> 24),
          s_b, 3, lane, grp, t4);

      // Prefetch next K=256 chunk's tile-0 weights & scales while computing k128_1!
      uint4 nq0 = make_uint4(0u, 0u, 0u, 0u), nq1 = make_uint4(0u, 0u, 0u, 0u);
      uint4 next_sfa = make_uint4(0u, 0u, 0u, 0u);
      if (has_next_k256) {
        ld_global_ef_256b(
            q_tiles + static_cast<size_t>(q_base + (k256 + 1) * 2) * 1024ull + (lane << 5),
            nq0, nq1);
        next_sfa = load_scale_tile_k256<P6>(s_tiles, s_base + k256 + 1, lane, bo4);
      }

      if (has_1) {
        w4a16_mma_k32_step<NT>(acc, q2.x, q2.y,
            static_cast<uint8_t>(s2_r0),       static_cast<uint8_t>(s2_r8),
            static_cast<uint8_t>(s2_r0 >> 8),  static_cast<uint8_t>(s2_r8 >> 8),
            s_b, 4, lane, grp, t4);
        w4a16_mma_k32_step<NT>(acc, q2.z, q2.w,
            static_cast<uint8_t>(s2_r0 >> 16), static_cast<uint8_t>(s2_r8 >> 16),
            static_cast<uint8_t>(s2_r0 >> 24), static_cast<uint8_t>(s2_r8 >> 24),
            s_b, 5, lane, grp, t4);
        w4a16_mma_k32_step<NT>(acc, q3.x, q3.y,
            static_cast<uint8_t>(s3_r0),       static_cast<uint8_t>(s3_r8),
            static_cast<uint8_t>(s3_r0 >> 8),  static_cast<uint8_t>(s3_r8 >> 8),
            s_b, 6, lane, grp, t4);
        w4a16_mma_k32_step<NT>(acc, q3.z, q3.w,
            static_cast<uint8_t>(s3_r0 >> 16), static_cast<uint8_t>(s3_r8 >> 16),
            static_cast<uint8_t>(s3_r0 >> 24), static_cast<uint8_t>(s3_r8 >> 24),
            s_b, 7, lane, grp, t4);
      }

      q0 = nq0;
      q1 = nq1;
      sfa_lane = next_sfa;
    }
    if (k256 + 1 < n_k256) __syncthreads();
  }

  GLIMMER_PDL_LAUNCH_DEPENDENTS();
  if (!rg_valid) return;

  const float ws0 = (r0 < N) ? (seg_s2.get(r0) * out_scale) : 0.0f;
  const float ws8 = (r8 < N) ? (seg_s2.get(r8) * out_scale) : 0.0f;
  #pragma unroll
  for (int t = 0; t < NT; ++t) {
    const int tok0 = (t << 3) + (t4 << 1);
    const int tok1 = tok0 + 1;
    if (r0 < N) {
      if (tok0 < rem) {
        const float v = acc[t][0] * ws0;
        if constexpr (OUT_BF16) { if (y_bf16) y_bf16[static_cast<size_t>(m0 + tok0) * N + r0] = __float2bfloat16_rn(v); }
        if (y_f32) y_f32[static_cast<size_t>(m0 + tok0) * N + r0] = v;
      }
      if (tok1 < rem) {
        const float v = acc[t][1] * ws0;
        if constexpr (OUT_BF16) { if (y_bf16) y_bf16[static_cast<size_t>(m0 + tok1) * N + r0] = __float2bfloat16_rn(v); }
        if (y_f32) y_f32[static_cast<size_t>(m0 + tok1) * N + r0] = v;
      }
    }
    if (r8 < N) {
      if (tok0 < rem) {
        const float v = acc[t][2] * ws8;
        if constexpr (OUT_BF16) { if (y_bf16) y_bf16[static_cast<size_t>(m0 + tok0) * N + r8] = __float2bfloat16_rn(v); }
        if (y_f32) y_f32[static_cast<size_t>(m0 + tok0) * N + r8] = v;
      }
      if (tok1 < rem) {
        const float v = acc[t][3] * ws8;
        if constexpr (OUT_BF16) { if (y_bf16) y_bf16[static_cast<size_t>(m0 + tok1) * N + r8] = __float2bfloat16_rn(v); }
        if (y_f32) y_f32[static_cast<size_t>(m0 + tok1) * N + r8] = v;
      }
    }
  }
}

template <int NT, int WARPS, bool P6, bool OUT_BF16>
__global__ __launch_bounds__(WARPS * 32, 4)
void k_nvfp4_w4a16_bf16_mma_mb(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    int32_t N, int32_t K, int32_t n_k128, int32_t n_k256,
    SegmentScale2Desc seg_s2, uint8_t p6_bo,
    const __nv_bfloat16* __restrict__ x_bf16, int32_t M,
    __nv_bfloat16* __restrict__ y_bf16,
    float* __restrict__ y_f32,
    float out_scale) {
  d_nvfp4_w4a16_bf16_mma_mb_body<NT, WARPS, P6, OUT_BF16>(
      q_tiles, s_tiles, N, K, n_k128, n_k256, seg_s2, p6_bo,
      x_bf16, M, y_bf16, y_f32, out_scale);
}

// PTXAS cutlass scheduling hint: arch-dispatched ONLY on sm_8x (RTX 4090 +4.0%..+5.6%, RTX 3090 +5.5%..+6.2% bit-exact);
// Blackwell sm_12x uses plain k_nvfp4_w4a16_bf16_mma_mb above to avoid GB10 -1.4%..-2.0% regression.
template <int NT, int WARPS, bool P6, bool OUT_BF16>
__global__ __launch_bounds__(WARPS * 32, 4)
void k_nvfp4_w4a16_bf16_mma_mb_cutlass(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    int32_t N, int32_t K, int32_t n_k128, int32_t n_k256,
    SegmentScale2Desc seg_s2, uint8_t p6_bo,
    const __nv_bfloat16* __restrict__ x_bf16, int32_t M,
    __nv_bfloat16* __restrict__ y_bf16,
    float* __restrict__ y_f32,
    float out_scale) {
  d_nvfp4_w4a16_bf16_mma_mb_body<NT, WARPS, P6, OUT_BF16>(
      q_tiles, s_tiles, N, K, n_k128, n_k256, seg_s2, p6_bo,
      x_bf16, M, y_bf16, y_f32, out_scale);
}

// =============================================================================
// 6. High-Throughput Prefill (M > 16) Tensor Core GEMM Kernels — Wave 4 Blackwell
//    - 2D L2-Swizzled Grid (kGroupM=8) so BOTH W (6-8 N-tiles) & X (8 M-tiles)
//      stay 100% resident inside GB10's 24 MiB L2 (zero L2 thrash at M=512..2048!)
//    - 3-Stage 100% Async cp.async.L2::256B Pipeline on ALL 4 arrays (Aq, Bq, As, Bs)
//      with ONLY 1 __syncthreads() per K-step (2x fewer barriers, 0 sync GMEM stalls!)
//    - 0-Bank-Conflict XOR-Folded SMEM + Hardware ldmatrix.m8n8.x4 + PDL!
// =============================================================================

template <bool P6>
__device__ __forceinline__ uint4 unpack_sfa_k256_smem(
    const uint32_t* __restrict__ s_tile, int src_a, uint32_t bo4, uint32_t mask_a) {
  uint4 v;
  if constexpr (P6) {
    const uint32_t w0 = s_tile[src_a];
    const uint32_t w1 = s_tile[16 + src_a];
    const uint32_t w2 = s_tile[32 + src_a];
    v = nvfp4_p6_unpack16(w0, w1, w2, bo4);
  } else {
    v = reinterpret_cast<const uint4*>(s_tile)[src_a];
  }
  v.x &= mask_a;
  v.y &= mask_a;
  v.z &= mask_a;
  v.w &= mask_a;
  return v;
}

template <bool P6>
__device__ __forceinline__ uint32_t unpack_sfa_k64_smem(
    const uint32_t* __restrict__ s_tile,
    int idx, int sub64, uint32_t bo4) {
  if constexpr (P6) {
    if (sub64 == 0) {
      return nvfp4_p6_unpack4(s_tile[idx], bo4);
    } else if (sub64 == 1) {
      return nvfp4_p6_unpack4((s_tile[idx] >> 24) | (s_tile[16 + idx] << 8), bo4);
    } else if (sub64 == 2) {
      return nvfp4_p6_unpack4((s_tile[16 + idx] >> 16) | (s_tile[32 + idx] << 16), bo4);
    } else {
      return nvfp4_p6_unpack4(s_tile[32 + idx] >> 8, bo4);
    }
  } else {
    return s_tile[(idx << 2) + sub64];
  }
}

template <bool P6>
struct PrefillW4A4Smem {
  static constexpr int STAGES  = 2;
  static constexpr int S_WORDS = P6 ? 48 : 64;
  union {
    struct {
      alignas(16) uint4    aq[STAGES][8][128];         // 32,768 B (BK=256 coalesced 512B + XOR bank-free!)
      alignas(16) uint8_t  bq[STAGES][128][128];       // 32,768 B (128 tok x 128 B, SWIZZLE_128B!)
      alignas(16) uint32_t as_raw[STAGES][8][S_WORDS]; //  3,072 B (P6) / 4,096 B (P8)
      alignas(16) uint8_t  bs[STAGES][128][16];        //  4,096 B (16B-aligned per token!)
    } ab;
    alignas(16) __nv_bfloat16 ep_bf[128][136];         // 34,816 B (padded +8 -> 0 bank conflicts)
    alignas(16) float         ep_f[64][132];           // 33,792 B (padded +4 -> 0 bank conflicts)
  } u;
  float s_ws2[128];
  float s_xs2[128];
};

// 2-CTA/SM BK=128 2-stage W4A4 prefill SMEM (fits sm_120a 102,400 B SMEM/SM with 2x residency):
//   P6: aq(16,384) + bq(16,384) + as_raw(3,072) + bs(2,048) + s_ws2/s_xs2(1,024) = 38,912 B
//       -> 2 * 38,912 = 77,824 B <= 102,400 B (76.0%, 24,576 B spare!)
//   P8: aq(16,384) + bq(16,384) + as_raw(4,096) + bs(2,048) + s_ws2/s_xs2(1,024) = 39,936 B
//       -> 2 * 39,936 = 79,872 B <= 102,400 B (78.0%, 22,528 B spare!)
template <bool P6>
struct PrefillW4A4SmemBk128 {
  static constexpr int STAGES  = 2;
  static constexpr int S_WORDS = P6 ? 48 : 64;
  union {
    struct {
      alignas(16) uint4    aq[STAGES][8][64];          // 16,384 B (BK=128 coalesced 512B + XOR bank-free)
      alignas(16) uint8_t  bq[STAGES][128][64];        // 16,384 B (128 tok x 64 B, swizzle col^((r>>1)&3))
      alignas(16) uint32_t as_raw[STAGES][8][S_WORDS]; //  3,072 B (P6) / 4,096 B (P8)
      alignas(16) uint8_t  bs[STAGES][128][8];         //  2,048 B (8B-aligned per token!)
    } ab;
    alignas(16) __nv_bfloat16 ep_bf[128][136];         // 34,816 B (<= ab)
    alignas(16) float         ep_f[64][132];           // 33,792 B (<= ab)
  } u;
  float s_ws2[128];
  float s_xs2[128];
};

static_assert(sizeof(PrefillW4A4SmemBk128<true>)  * 2u <= 102400u,
              "PrefillW4A4SmemBk128<P6> must fit 2 CTAs/SM in 100 KiB SMEM on sm_120a");
static_assert(sizeof(PrefillW4A4SmemBk128<false>) * 2u <= 102400u,
              "PrefillW4A4SmemBk128<P8> must fit 2 CTAs/SM in 100 KiB SMEM on sm_120a");

// Opt-in 2-CTA/SM W4A4 Prefill GEMM (128x128x128, 2-stage async cp.async, 25% warp occ, <=128 regs)
template <bool P6, bool OUT_BF16>
__global__ __launch_bounds__(256, 2)
void k_nvfp4_w4a4_prefill_128x128_bk128_occ2(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    int32_t N, int32_t n_k128, int32_t n_k256,
    SegmentScale2Desc seg_s2, uint8_t p6_bo,
    Nvfp4ActMatrix x_nv, int32_t M,
    __nv_bfloat16* __restrict__ y_bf16,
    float* __restrict__ y_f32,
    float out_scale) {
  const int gy     = static_cast<int>(gridDim.x);
  const int gx     = static_cast<int>(gridDim.y);
  const int linear = static_cast<int>(blockIdx.y) * gy + static_cast<int>(blockIdx.x);
  constexpr int kGroupM = 8;
  const int group_blocks = kGroupM * gx;
  const int group_id = linear / group_blocks;
  const int m_start  = group_id * kGroupM;
  const int cur_gm   = min(kGroupM, gy - m_start);
  const int in_group = linear - group_id * group_blocks;
  const int n_tile   = in_group / cur_gm;
  const int m_tile   = m_start + (in_group - n_tile * cur_gm);

  const int m0     = m_tile * 128;
  const int rg_cta = n_tile * 8;
  const int r_cta  = rg_cta * 16;
  if (r_cta >= N || m0 >= M) return;
  const int rem_m = min(128, M - m0);
  const int rem_n = min(128, N - r_cta);

  using SmemT = PrefillW4A4SmemBk128<P6>;
  extern __shared__ uint8_t dyn_smem[];
  SmemT* sm = reinterpret_cast<SmemT*>(dyn_smem);

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const int wm   = wid >> 2;
  const int wn   = wid & 3;

  const uint32_t bo4    = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const uint32_t mask_a = (t4 < 2) ? 0xFFFFFFFFu : 0u;
  const int src_a       = (grp << 1) | (t4 & 1);
  const int q_stride    = x_nv.K_pad >> 1;
  const int s_stride    = x_nv.K_pad >> 4;
  const int n_row_tiles = (N + 15) >> 4;

  if (tid < 128) {
    const int gr = r_cta + tid;
    sm->s_ws2[tid] = (gr < N) ? (seg_s2.get(gr) * out_scale) : 0.0f;
  }

  const int  my_rg    = rg_cta + wid;
  const bool my_rg_ok = (my_rg < n_row_tiles);
  const int  safe_rg  = my_rg_ok ? my_rg : 0;
  const int  aq_sw_ld = lane ^ ((lane >> 3) & 1);
  const int  aq_sw_r0 = (lane << 1) | (grp & 1);
  const int  aq_sw_r1 = aq_sw_r0 ^ 1;
  const int  bl_row   = tid >> 2;  // 0..63 (2 passes -> 128 toks)
  const int  bl_col   = tid & 3;   // 0..3  (4 x 16B = 64B = BK=128)
  const int  ldm_sub  = lane >> 3;
  const int  ldm_r    = lane & 7;
  const int  bm_01    = wn * 32 + ((ldm_sub >> 1) << 3) + ldm_r;
  const int  bm_23    = bm_01 + 16;

  auto stage_load = [&](int st, int k128) {
    const uint8_t* qp = q_tiles + static_cast<size_t>(safe_rg * n_k128 + k128) * 1024ull;
    const int z0 = my_rg_ok ? 16 : 0;
    cp_async_cg_16_l2_256b_z(&sm->u.ab.aq[st][wid][     aq_sw_ld], qp +       (lane << 4), z0);
    cp_async_cg_16_l2_256b_z(&sm->u.ab.aq[st][wid][32 + aq_sw_ld], qp + 512 + (lane << 4), z0);

    const int k_off = (k128 << 6) + (bl_col << 4);
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int tm   = p * 64 + bl_row;
      // 64B row = 16 banks -> col ^ ((tm >> 1) & 3) maps 8 consecutive rows to all 32 banks (0-way!)
      const int sw   = (bl_col ^ ((tm >> 1) & 3)) << 4;
      const int gtok = (tm < rem_m) ? (m0 + tm) : (M - 1);
      cp_async_cg_16_l2_256b_z(
          &sm->u.ab.bq[st][tm][sw],
          x_nv.q + static_cast<size_t>(gtok) * q_stride + k_off,
          (tm < rem_m) ? 16 : 0);
    }

    if ((k128 & 1) == 0) {
      constexpr int N_U4   = P6 ? 12 : 16;
      constexpr size_t STB = P6 ? 192ull : 256ull;
      const int s_ld = (k128 >> 1) & 1;
      const int k256 = k128 >> 1;
      if (lane < N_U4 && k256 < n_k256) {
        cp_async_cg_16_l2_256b_z(
            reinterpret_cast<uint4*>(sm->u.ab.as_raw[s_ld][wid]) + lane,
            s_tiles + static_cast<size_t>(safe_rg * n_k256 + k256) * STB + (lane << 4),
            z0);
      }
    }

    if (tid < 128) {
      const int gtok = (tid < rem_m) ? (m0 + tid) : (M - 1);
      const uint8_t* bsp = x_nv.sc + static_cast<size_t>(gtok) * s_stride + (k128 << 3);
      cp_async_ca_8_z(&sm->u.ab.bs[st][tid][0], bsp, (tid < rem_m) ? 8 : 0);
    }
    cp_async_commit();
  };

  GLIMMER_PDL_WAIT();

  if (tid >= 128) {
    const int tm = tid - 128;
    sm->s_xs2[tm] = (tm < rem_m) ? __ldg(x_nv.s2 + m0 + tm) : 0.0f;
  }

  float acc[4][4][4];
  #pragma unroll
  for (int mi = 0; mi < 4; ++mi)
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni)
      #pragma unroll
      for (int c = 0; c < 4; ++c) acc[mi][ni][c] = 0.0f;

  if (n_k128 > 0) {
    stage_load(0, 0);
    cp_async_wait<0>();
  }
  __syncthreads();

  int st = 0;
  for (int k128 = 0; k128 < n_k128; ++k128) {
    const int s_st     = (k128 >> 1) & 1;
    const bool odd_k   = ((k128 & 1) != 0);
    const bool has_nxt = (k128 + 1 < n_k128);
    if (has_nxt) {
      stage_load(st ^ 1, k128 + 1);
    }

    uint2 sfb_all[4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int bm = wn * 32 + ni * 8 + grp;
      sfb_all[ni] = (t4 == 0)
          ? *reinterpret_cast<const uint2*>(&sm->u.ab.bs[st][bm][0])
          : make_uint2(0u, 0u);
    }

    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t b0[4], b1[4];
      const int col_ldm = (ks << 1) | (ldm_sub & 1);
      const int sw_ldm  = (col_ldm ^ ((ldm_r >> 1) & 3)) << 4;
      ldmatrix_x4(b0[0], b1[0], b0[1], b1[1], &sm->u.ab.bq[st][bm_01][sw_ldm]);
      ldmatrix_x4(b0[2], b1[2], b0[3], b1[3], &sm->u.ab.bq[st][bm_23][sw_ldm]);

      const uint32_t sfb0 = (ks == 0) ? sfb_all[0].x : sfb_all[0].y;
      const uint32_t sfb1 = (ks == 0) ? sfb_all[1].x : sfb_all[1].y;
      const uint32_t sfb2 = (ks == 0) ? sfb_all[2].x : sfb_all[2].y;
      const uint32_t sfb3 = (ks == 0) ? sfb_all[3].x : sfb_all[3].y;

      const int aq_idx = (ks == 0) ? aq_sw_r0 : aq_sw_r1;
      #pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        const int a_slot = wm * 4 + mi;
        const uint4 av = sm->u.ab.aq[st][a_slot][aq_idx];
        const uint4 sfa_v = unpack_sfa_k256_smem<P6>(sm->u.ab.as_raw[s_st][a_slot], src_a, bo4, mask_a);
        const uint32_t sfa = odd_k ? ((ks == 0) ? sfa_v.z : sfa_v.w)
                                   : ((ks == 0) ? sfa_v.x : sfa_v.y);
        mma_m16n8k64_nvfp4(acc[mi][0][0], acc[mi][0][1], acc[mi][0][2], acc[mi][0][3],
                           av.x, av.y, av.z, av.w, b0[0], b1[0], sfa, sfb0);
        mma_m16n8k64_nvfp4(acc[mi][1][0], acc[mi][1][1], acc[mi][1][2], acc[mi][1][3],
                           av.x, av.y, av.z, av.w, b0[1], b1[1], sfa, sfb1);
        mma_m16n8k64_nvfp4(acc[mi][2][0], acc[mi][2][1], acc[mi][2][2], acc[mi][2][3],
                           av.x, av.y, av.z, av.w, b0[2], b1[2], sfa, sfb2);
        mma_m16n8k64_nvfp4(acc[mi][3][0], acc[mi][3][1], acc[mi][3][2], acc[mi][3][3],
                           av.x, av.y, av.z, av.w, b0[3], b1[3], sfa, sfb3);
      }
    }

    st ^= 1;
    if (has_nxt) {
      cp_async_wait<0>();
      __syncthreads();
    }
  }

  __syncthreads();
  if constexpr (OUT_BF16) {
    if (y_bf16 != nullptr) {
      #pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        const int r0 = wm * 64 + mi * 16 + grp;
        const int r8 = r0 + 8;
        const float ws0 = sm->s_ws2[r0];
        const float ws8 = sm->s_ws2[r8];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          const int tm0 = wn * 32 + ni * 8 + (t4 << 1);
          const int tm1 = tm0 + 1;
          const float xs0 = sm->s_xs2[tm0];
          const float xs1 = sm->s_xs2[tm1];
          sm->u.ep_bf[tm0][r0] = __float2bfloat16_rn(acc[mi][ni][0] * (ws0 * xs0));
          sm->u.ep_bf[tm1][r0] = __float2bfloat16_rn(acc[mi][ni][1] * (ws0 * xs1));
          sm->u.ep_bf[tm0][r8] = __float2bfloat16_rn(acc[mi][ni][2] * (ws8 * xs0));
          sm->u.ep_bf[tm1][r8] = __float2bfloat16_rn(acc[mi][ni][3] * (ws8 * xs1));
        }
      }
      __syncthreads();
      #pragma unroll
      for (int p = 0; p < 8; ++p) {
        const int idx = p * 256 + tid;
        const int tm  = idx >> 4;
        const int c8  = idx & 15;
        if (tm < rem_m && (c8 << 3) < rem_n) {
          *reinterpret_cast<uint4*>(
              y_bf16 + static_cast<size_t>(m0 + tm) * N + r_cta + (c8 << 3)) =
              *reinterpret_cast<const uint4*>(&sm->u.ep_bf[tm][c8 << 3]);
        }
      }
    }
  }
  if (y_f32 != nullptr) {
    if constexpr (OUT_BF16) __syncthreads();
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
      if ((wn >> 1) == half) {
        const int wn_loc = wn & 1;
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          const int r0 = wm * 64 + mi * 16 + grp;
          const int r8 = r0 + 8;
          const float ws0 = sm->s_ws2[r0];
          const float ws8 = sm->s_ws2[r8];
          #pragma unroll
          for (int ni = 0; ni < 4; ++ni) {
            const int tm_loc0 = wn_loc * 32 + ni * 8 + (t4 << 1);
            const int tm_loc1 = tm_loc0 + 1;
            const float xs0 = sm->s_xs2[half * 64 + tm_loc0];
            const float xs1 = sm->s_xs2[half * 64 + tm_loc1];
            sm->u.ep_f[tm_loc0][r0] = acc[mi][ni][0] * (ws0 * xs0);
            sm->u.ep_f[tm_loc1][r0] = acc[mi][ni][1] * (ws0 * xs1);
            sm->u.ep_f[tm_loc0][r8] = acc[mi][ni][2] * (ws8 * xs0);
            sm->u.ep_f[tm_loc1][r8] = acc[mi][ni][3] * (ws8 * xs1);
          }
        }
      }
      __syncthreads();
      #pragma unroll
      for (int p = 0; p < 8; ++p) {
        const int idx    = p * 256 + tid;
        const int tm_loc = idx >> 5;
        const int c4     = idx & 31;
        const int tm     = half * 64 + tm_loc;
        if (tm < rem_m && (c4 << 2) < rem_n) {
          *reinterpret_cast<float4*>(
              y_f32 + static_cast<size_t>(m0 + tm) * N + r_cta + (c4 << 2)) =
              *reinterpret_cast<const float4*>(&sm->u.ep_f[tm_loc][c4 << 2]);
        }
      }
      if (half == 0) __syncthreads();
    }
  }
  GLIMMER_PDL_LAUNCH_DEPENDENTS();
}

template <bool P6, bool OUT_BF16>
__global__ __launch_bounds__(256, 1)
// PTXAS cutlass scheduling hint: verified +2.36%..+2.74% (+24 TFLOPS @ M=1024) bit-exact, 0 spills on Blackwell sm_120a.
void k_nvfp4_w4a4_prefill_128x128_cutlass(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    int32_t N, int32_t n_k128, int32_t n_k256,
    SegmentScale2Desc seg_s2, uint8_t p6_bo,
    Nvfp4ActMatrix x_nv, int32_t M,
    __nv_bfloat16* __restrict__ y_bf16,
    float* __restrict__ y_f32,
    float out_scale) {
  // 2D L2-swizzled rasterization (kGroupM=8 M-tiles x 6 N-tiles = 48 SMs -> fits 24 MiB L2!)
  const int gy     = static_cast<int>(gridDim.x);
  const int gx     = static_cast<int>(gridDim.y);
  const int linear = static_cast<int>(blockIdx.y) * gy + static_cast<int>(blockIdx.x);
  constexpr int kGroupM = 8;
  const int group_blocks = kGroupM * gx;
  const int group_id = linear / group_blocks;
  const int m_start  = group_id * kGroupM;
  const int cur_gm   = min(kGroupM, gy - m_start);
  const int in_group = linear - group_id * group_blocks;
  const int n_tile   = in_group / cur_gm;
  const int m_tile   = m_start + (in_group - n_tile * cur_gm);

  const int m0     = m_tile * 128;  // 128 tokens
  const int rg_cta = n_tile * 8;    // 8 row tiles = 128 rows
  const int r_cta  = rg_cta * 16;
  if (r_cta >= N || m0 >= M) return;
  const int rem_m = min(128, M - m0);
  const int rem_n = min(128, N - r_cta);

  using SmemT = PrefillW4A4Smem<P6>;
  extern __shared__ uint8_t dyn_smem[];
  SmemT* sm = reinterpret_cast<SmemT*>(dyn_smem);

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const int wm   = wid >> 2;  // 0..1 (4 row-tiles = 64 rows/warp)
  const int wn   = wid & 3;   // 0..3 (4 token-tiles = 32 toks/warp)

  const uint32_t bo4    = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const uint32_t mask_a = (t4 < 2) ? 0xFFFFFFFFu : 0u;
  const int src_a       = (grp << 1) | (t4 & 1);
  const int q_stride    = x_nv.K_pad >> 1;
  const int s_stride    = x_nv.K_pad >> 4;
  const bool bs_16b_ok  = ((s_stride & 15) == 0);
  const int n_row_tiles = (N + 15) >> 4;

  // Load static weight scale_2 BEFORE PDL wait!
  if (tid < 128) {
    const int gr = r_cta + tid;
    sm->s_ws2[tid] = (gr < N) ? (seg_s2.get(gr) * out_scale) : 0.0f;
  }

  const int  my_rg     = rg_cta + wid;
  const bool my_rg_ok  = (my_rg < n_row_tiles);
  const int  safe_rg   = my_rg_ok ? my_rg : 0;
  const int  aq_sw_ld  = lane ^ ((lane >> 3) & 1);
  const int  aq_sw_r0  = (lane << 1) | (grp & 1);
  const int  aq_sw_r1  = aq_sw_r0 ^ 1;
  const int  bl_row    = tid >> 3;  // 0..31
  const int  bl_col    = tid & 7;   // 0..7 (16B chunks across 128B row = BK=256!)
  const int  ldm_sub   = lane >> 3; // 0..3
  const int  ldm_r     = lane & 7;  // 0..7
  const int  bm_01     = wn * 32 + ((ldm_sub >> 1) << 3) + ldm_r;
  const int  bm_23     = bm_01 + 16;

  auto stage_load = [&](int st, int k256) {
    const int  k128_0 = k256 << 1;
    const bool has_1  = (k128_0 + 1 < n_k128);
    // 100% coalesced 512B L2 bursts + 0-bank-conflict XOR swizzle (sw = idx ^ ((idx >> 3) & 1))!
    const uint8_t* qp0 = q_tiles + static_cast<size_t>(safe_rg * n_k128 + k128_0) * 1024ull;
    const int z0 = my_rg_ok ? 16 : 0;
    const int z1 = (my_rg_ok && has_1) ? 16 : 0;
    cp_async_cg_16_l2_256b_z(&sm->u.ab.aq[st][wid][ 0 + aq_sw_ld], qp0 +       (lane << 4), z0);
    cp_async_cg_16_l2_256b_z(&sm->u.ab.aq[st][wid][32 + aq_sw_ld], qp0 + 512 + (lane << 4), z0);
    const uint8_t* qp1 = qp0 + (has_1 ? 1024 : 0);
    cp_async_cg_16_l2_256b_z(&sm->u.ab.aq[st][wid][64 + aq_sw_ld], qp1 +       (lane << 4), z1);
    cp_async_cg_16_l2_256b_z(&sm->u.ab.aq[st][wid][96 + aq_sw_ld], qp1 + 512 + (lane << 4), z1);

    const bool in_k = (bl_col < 4) || has_1;
    const int  k_off = in_k ? ((k256 << 7) + (bl_col << 4)) : 0;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int tm   = p * 32 + bl_row;
      const int sw   = (bl_col ^ (tm & 7)) << 4;
      const int gtok = (tm < rem_m) ? (m0 + tm) : (M - 1);
      cp_async_cg_16_l2_256b_z(
          &sm->u.ab.bq[st][tm][sw],
          x_nv.q + static_cast<size_t>(gtok) * q_stride + k_off,
          (tm < rem_m && in_k) ? 16 : 0);
    }

    constexpr int N_U4   = P6 ? 12 : 16;
    constexpr size_t STB = P6 ? 192ull : 256ull;
    if (lane < N_U4) {
      cp_async_cg_16_l2_256b_z(
          reinterpret_cast<uint4*>(sm->u.ab.as_raw[st][wid]) + lane,
          s_tiles + static_cast<size_t>(safe_rg * n_k256 + k256) * STB + (lane << 4),
          z0);
    }

    if (tid < 128) {
      const int gtok = (tid < rem_m) ? (m0 + tid) : (M - 1);
      const uint8_t* bsp = x_nv.sc + static_cast<size_t>(gtok) * s_stride + (k256 << 4);
      if (bs_16b_ok && has_1) {
        cp_async_cg_16_l2_256b_z(&sm->u.ab.bs[st][tid][0], bsp, (tid < rem_m) ? 16 : 0);
      } else {
        cp_async_ca_8_z(&sm->u.ab.bs[st][tid][0], bsp,     (tid < rem_m) ? 8 : 0);
        cp_async_ca_8_z(&sm->u.ab.bs[st][tid][8], bsp + (has_1 ? 8 : 0), (tid < rem_m && has_1) ? 8 : 0);
      }
    }
    cp_async_commit();
  };

  GLIMMER_PDL_WAIT();

  if (tid >= 128) {
    const int tm = tid - 128;
    sm->s_xs2[tm] = (tm < rem_m) ? __ldg(x_nv.s2 + m0 + tm) : 0.0f;
  }

  float acc[4][4][4];
  #pragma unroll
  for (int mi = 0; mi < 4; ++mi)
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni)
      #pragma unroll
      for (int c = 0; c < 4; ++c) acc[mi][ni][c] = 0.0f;

  if (n_k256 > 0) {
    stage_load(0, 0);
    cp_async_wait<0>();
  }
  __syncthreads();

  int st = 0;
  for (int k256 = 0; k256 < n_k256; ++k256) {
    if (k256 + 1 < n_k256) {
      stage_load(st ^ 1, k256 + 1);
    }

    // Load all 4 k64 slices of Bs via 4 predicated LDS.128 (0 bank conflicts!)
    uint4 sfb_all[4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int bm = wn * 32 + ni * 8 + grp;
      sfb_all[ni] = (t4 == 0)
          ? *reinterpret_cast<const uint4*>(&sm->u.ab.bs[st][bm][0])
          : make_uint4(0u, 0u, 0u, 0u);
    }

    // Unpack mi=0 branchlessly BEFORE ks=0; unpack mi=1..3 INTERLEAVED with OMMA on ks=0!
    uint4 sfa_all[4];
    sfa_all[0] = unpack_sfa_k256_smem<P6>(sm->u.ab.as_raw[st][wm * 4 + 0], src_a, bo4, mask_a);

    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      uint32_t b0[4], b1[4];
      const int col_ldm = (ks << 1) | (ldm_sub & 1);
      const int sw_ldm  = (col_ldm ^ ldm_r) << 4;
      ldmatrix_x4(b0[0], b1[0], b0[1], b1[1], &sm->u.ab.bq[st][bm_01][sw_ldm]);
      ldmatrix_x4(b0[2], b1[2], b0[3], b1[3], &sm->u.ab.bq[st][bm_23][sw_ldm]);

      const uint32_t sfb0 = (ks == 0) ? sfb_all[0].x : (ks == 1) ? sfb_all[0].y : (ks == 2) ? sfb_all[0].z : sfb_all[0].w;
      const uint32_t sfb1 = (ks == 0) ? sfb_all[1].x : (ks == 1) ? sfb_all[1].y : (ks == 2) ? sfb_all[1].z : sfb_all[1].w;
      const uint32_t sfb2 = (ks == 0) ? sfb_all[2].x : (ks == 1) ? sfb_all[2].y : (ks == 2) ? sfb_all[2].z : sfb_all[2].w;
      const uint32_t sfb3 = (ks == 0) ? sfb_all[3].x : (ks == 1) ? sfb_all[3].y : (ks == 2) ? sfb_all[3].z : sfb_all[3].w;

      const int aq_idx = ((ks >> 1) << 6) + ((ks & 1) ? aq_sw_r1 : aq_sw_r0);
      uint4 av_cur = sm->u.ab.aq[st][wm * 4 + 0][aq_idx];
      #pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        uint4 av_nxt;
        if (mi < 3) {
          av_nxt = sm->u.ab.aq[st][wm * 4 + mi + 1][aq_idx];
          if (ks == 0) {
            sfa_all[mi + 1] = unpack_sfa_k256_smem<P6>(
                sm->u.ab.as_raw[st][wm * 4 + mi + 1], src_a, bo4, mask_a);
          }
        }
        const uint32_t sfa = (ks == 0) ? sfa_all[mi].x : (ks == 1) ? sfa_all[mi].y : (ks == 2) ? sfa_all[mi].z : sfa_all[mi].w;
        mma_m16n8k64_nvfp4(acc[mi][0][0], acc[mi][0][1], acc[mi][0][2], acc[mi][0][3],
                           av_cur.x, av_cur.y, av_cur.z, av_cur.w, b0[0], b1[0], sfa, sfb0);
        mma_m16n8k64_nvfp4(acc[mi][1][0], acc[mi][1][1], acc[mi][1][2], acc[mi][1][3],
                           av_cur.x, av_cur.y, av_cur.z, av_cur.w, b0[1], b1[1], sfa, sfb1);
        mma_m16n8k64_nvfp4(acc[mi][2][0], acc[mi][2][1], acc[mi][2][2], acc[mi][2][3],
                           av_cur.x, av_cur.y, av_cur.z, av_cur.w, b0[2], b1[2], sfa, sfb2);
        mma_m16n8k64_nvfp4(acc[mi][3][0], acc[mi][3][1], acc[mi][3][2], acc[mi][3][3],
                           av_cur.x, av_cur.y, av_cur.z, av_cur.w, b0[3], b1[3], sfa, sfb3);
        if (mi < 3) av_cur = av_nxt;
      }
    }

    st ^= 1;
    if (k256 + 1 < n_k256) {
      cp_async_wait<0>();
      __syncthreads();
    }
  }

  // Coalesced N-contiguous 0-bank-conflict epilogue reusing sm->u union
  __syncthreads();
  if constexpr (OUT_BF16) {
    if (y_bf16 != nullptr) {
      #pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        const int r0 = wm * 64 + mi * 16 + grp;
        const int r8 = r0 + 8;
        const float ws0 = sm->s_ws2[r0];
        const float ws8 = sm->s_ws2[r8];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          const int tm0 = wn * 32 + ni * 8 + (t4 << 1);
          const int tm1 = tm0 + 1;
          const float xs0 = sm->s_xs2[tm0];
          const float xs1 = sm->s_xs2[tm1];
          sm->u.ep_bf[tm0][r0] = __float2bfloat16_rn(acc[mi][ni][0] * (ws0 * xs0));
          sm->u.ep_bf[tm1][r0] = __float2bfloat16_rn(acc[mi][ni][1] * (ws0 * xs1));
          sm->u.ep_bf[tm0][r8] = __float2bfloat16_rn(acc[mi][ni][2] * (ws8 * xs0));
          sm->u.ep_bf[tm1][r8] = __float2bfloat16_rn(acc[mi][ni][3] * (ws8 * xs1));
        }
      }
      __syncthreads();
      #pragma unroll
      for (int p = 0; p < 8; ++p) {
        const int idx = p * 256 + tid;
        const int tm  = idx >> 4;
        const int c8  = idx & 15;
        if (tm < rem_m && (c8 << 3) < rem_n) {
          *reinterpret_cast<uint4*>(
              y_bf16 + static_cast<size_t>(m0 + tm) * N + r_cta + (c8 << 3)) =
              *reinterpret_cast<const uint4*>(&sm->u.ep_bf[tm][c8 << 3]);
        }
      }
    }
  }
  if (y_f32 != nullptr) {
    if constexpr (OUT_BF16) __syncthreads();
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
      if ((wn >> 1) == half) {
        const int wn_loc = wn & 1;
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          const int r0 = wm * 64 + mi * 16 + grp;
          const int r8 = r0 + 8;
          const float ws0 = sm->s_ws2[r0];
          const float ws8 = sm->s_ws2[r8];
          #pragma unroll
          for (int ni = 0; ni < 4; ++ni) {
            const int tm_loc0 = wn_loc * 32 + ni * 8 + (t4 << 1);
            const int tm_loc1 = tm_loc0 + 1;
            const float xs0 = sm->s_xs2[half * 64 + tm_loc0];
            const float xs1 = sm->s_xs2[half * 64 + tm_loc1];
            sm->u.ep_f[tm_loc0][r0] = acc[mi][ni][0] * (ws0 * xs0);
            sm->u.ep_f[tm_loc1][r0] = acc[mi][ni][1] * (ws0 * xs1);
            sm->u.ep_f[tm_loc0][r8] = acc[mi][ni][2] * (ws8 * xs0);
            sm->u.ep_f[tm_loc1][r8] = acc[mi][ni][3] * (ws8 * xs1);
          }
        }
      }
      __syncthreads();
      #pragma unroll
      for (int p = 0; p < 8; ++p) {
        const int idx    = p * 256 + tid;
        const int tm_loc = idx >> 5;
        const int c4     = idx & 31;
        const int tm     = half * 64 + tm_loc;
        if (tm < rem_m && (c4 << 2) < rem_n) {
          *reinterpret_cast<float4*>(
              y_f32 + static_cast<size_t>(m0 + tm) * N + r_cta + (c4 << 2)) =
              *reinterpret_cast<const float4*>(&sm->u.ep_f[tm_loc][c4 << 2]);
        }
      }
      if (half == 0) __syncthreads();
    }
  }
  GLIMMER_PDL_LAUNCH_DEPENDENTS();
}

template <bool P6>
struct PrefillGateUpSmem {
  static constexpr int STAGES  = 2;
  static constexpr int S_WORDS = P6 ? 48 : 64;
  alignas(16) uint4    aq[STAGES][8][128];         // 32,768 B (BK=256 coalesced 512B + XOR bank-free!)
  alignas(16) uint8_t  bq[STAGES][128][128];       // 32,768 B (SWIZZLE_128B!)
  alignas(16) uint32_t as_raw[STAGES][8][S_WORDS]; //  3,072 B (P6) / 4,096 B (P8)
  alignas(16) uint8_t  bs[STAGES][128][16];        //  4,096 B (16B-aligned per token!)
  float s_gs2[64];
  float s_us2[64];
  float s_xs2[128];
};

// 2-CTA/SM BK=128 2-stage Fused GateUp+SwiGLU SMEM (fits sm_120a 102,400 B SMEM/SM with 2x residency):
//   P6: aq(16,384) + bq(16,384) + as_raw(3,072) + bs(2,048) + s_gs2/s_us2/s_xs2(1,024) = 38,912 B
//       -> 2 * 38,912 = 77,824 B <= 102,400 B (76.0%, 24,576 B spare!)
//   P8: aq(16,384) + bq(16,384) + as_raw(4,096) + bs(2,048) + s_gs2/s_us2/s_xs2(1,024) = 39,936 B
//       -> 2 * 39,936 = 79,872 B <= 102,400 B (78.0%, 22,528 B spare!)
template <bool P6>
struct PrefillGateUpSmemBk128 {
  static constexpr int STAGES  = 2;
  static constexpr int S_WORDS = P6 ? 48 : 64;
  alignas(16) uint4    aq[STAGES][8][64];          // 16,384 B
  alignas(16) uint8_t  bq[STAGES][128][64];        // 16,384 B
  alignas(16) uint32_t as_raw[STAGES][8][S_WORDS]; //  3,072 B (P6) / 4,096 B (P8)
  alignas(16) uint8_t  bs[STAGES][128][8];         //  2,048 B
  float s_gs2[64];
  float s_us2[64];
  float s_xs2[128];
};

static_assert(sizeof(PrefillGateUpSmemBk128<true>)  * 2u <= 102400u,
              "PrefillGateUpSmemBk128<P6> must fit 2 CTAs/SM in 100 KiB SMEM on sm_120a");
static_assert(sizeof(PrefillGateUpSmemBk128<false>) * 2u <= 102400u,
              "PrefillGateUpSmemBk128<P8> must fit 2 CTAs/SM in 100 KiB SMEM on sm_120a");

// Opt-in 2-CTA/SM Fused GateUp+SwiGLU -> NVFP4 (64 inter rows x 128 tokens, BK=128, 25% warp occ)
template <bool P6>
__global__ __launch_bounds__(256, 2)
void k_nvfp4_w4a4_gate_up_swiglu_prefill_bk128_occ2(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    int32_t inter_N, int32_t n_k128, int32_t n_k256,
    SegmentScale2Desc seg_s2, uint8_t p6_bo,
    Nvfp4ActMatrix x_nv, int32_t M,
    float down_input_scale,
    Nvfp4ActMatrix h_nv_out,
    __nv_bfloat16* __restrict__ h_bf16_out) {
  const int gy     = static_cast<int>(gridDim.x);
  const int gx     = static_cast<int>(gridDim.y);
  const int linear = static_cast<int>(blockIdx.y) * gy + static_cast<int>(blockIdx.x);
  constexpr int kGroupM = 8;
  const int group_blocks = kGroupM * gx;
  const int group_id = linear / group_blocks;
  const int m_start  = group_id * kGroupM;
  const int cur_gm   = min(kGroupM, gy - m_start);
  const int in_group = linear - group_id * group_blocks;
  const int n_tile   = in_group / cur_gm;
  const int m_tile   = m_start + (in_group - n_tile * cur_gm);

  const int m0     = m_tile * 128;
  const int rg_cta = n_tile * 4;
  const int r_cta  = rg_cta * 16;
  if (r_cta >= inter_N || m0 >= M) return;
  const int rem_m = min(128, M - m0);
  const int n_inter_tiles = (inter_N + 15) >> 4;

  using SmemT = PrefillGateUpSmemBk128<P6>;
  extern __shared__ uint8_t dyn_smem[];
  SmemT* sm = reinterpret_cast<SmemT*>(dyn_smem);

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const int wm   = wid >> 2;
  const int wn   = wid & 3;

  const uint32_t bo4    = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const uint32_t mask_a = (t4 < 2) ? 0xFFFFFFFFu : 0u;
  const int src_a       = (grp << 1) | (t4 & 1);
  const int q_stride    = x_nv.K_pad >> 1;
  const int s_stride    = x_nv.K_pad >> 4;

  if (tid < 64) {
    const int gr = r_cta + tid;
    sm->s_gs2[tid] = (gr < inter_N) ? seg_s2.get(gr) : 0.0f;
    sm->s_us2[tid] = (gr < inter_N) ? seg_s2.get(inter_N + gr) : 0.0f;
  }

  const int  my_loc   = wid & 3;
  const bool my_is_up = (wid >= 4);
  const int  my_rg_g  = rg_cta + my_loc;
  const bool my_ok    = (my_rg_g < n_inter_tiles);
  const int  my_rg    = my_is_up ? (my_rg_g + n_inter_tiles) : my_rg_g;
  const int  safe_rg  = my_ok ? my_rg : 0;

  const int aq_sw_ld = lane ^ ((lane >> 3) & 1);
  const int aq_sw_r0 = (lane << 1) | (grp & 1);
  const int aq_sw_r1 = aq_sw_r0 ^ 1;
  const int bl_row   = tid >> 2;  // 0..63
  const int bl_col   = tid & 3;   // 0..3
  const int ldm_sub  = lane >> 3;
  const int ldm_r    = lane & 7;
  const int bm_01    = wn * 32 + ((ldm_sub >> 1) << 3) + ldm_r;
  const int bm_23    = bm_01 + 16;

  auto stage_load = [&](int st, int k128) {
    const uint8_t* qp = q_tiles + static_cast<size_t>(safe_rg * n_k128 + k128) * 1024ull;
    const int z0 = my_ok ? 16 : 0;
    cp_async_cg_16_l2_256b_z(&sm->aq[st][wid][     aq_sw_ld], qp +       (lane << 4), z0);
    cp_async_cg_16_l2_256b_z(&sm->aq[st][wid][32 + aq_sw_ld], qp + 512 + (lane << 4), z0);

    const int k_off = (k128 << 6) + (bl_col << 4);
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int tm   = p * 64 + bl_row;
      const int sw   = (bl_col ^ ((tm >> 1) & 3)) << 4;
      const int gtok = (tm < rem_m) ? (m0 + tm) : (M - 1);
      cp_async_cg_16_l2_256b_z(
          &sm->bq[st][tm][sw],
          x_nv.q + static_cast<size_t>(gtok) * q_stride + k_off,
          (tm < rem_m) ? 16 : 0);
    }

    if ((k128 & 1) == 0) {
      constexpr int N_U4   = P6 ? 12 : 16;
      constexpr size_t STB = P6 ? 192ull : 256ull;
      const int s_ld = (k128 >> 1) & 1;
      const int k256 = k128 >> 1;
      if (lane < N_U4 && k256 < n_k256) {
        cp_async_cg_16_l2_256b_z(
            reinterpret_cast<uint4*>(sm->as_raw[s_ld][wid]) + lane,
            s_tiles + static_cast<size_t>(safe_rg * n_k256 + k256) * STB + (lane << 4),
            z0);
      }
    }

    if (tid < 128) {
      const int gtok = (tid < rem_m) ? (m0 + tid) : (M - 1);
      const uint8_t* bsp = x_nv.sc + static_cast<size_t>(gtok) * s_stride + (k128 << 3);
      cp_async_ca_8_z(&sm->bs[st][tid][0], bsp, (tid < rem_m) ? 8 : 0);
    }
    cp_async_commit();
  };

  GLIMMER_PDL_WAIT();

  if (tid >= 128) {
    const int tm = tid - 128;
    sm->s_xs2[tm] = (tm < rem_m) ? __ldg(x_nv.s2 + m0 + tm) : 0.0f;
    if (n_tile == 0 && tm < rem_m && h_nv_out.s2 != nullptr && down_input_scale > 0.0f) {
      h_nv_out.s2[m0 + tm] = down_input_scale;
    }
  }

  float acc_g[2][4][4], acc_u[2][4][4];
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi)
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni)
      #pragma unroll
      for (int c = 0; c < 4; ++c) { acc_g[mi][ni][c] = 0.0f; acc_u[mi][ni][c] = 0.0f; }

  if (n_k128 > 0) {
    stage_load(0, 0);
    cp_async_wait<0>();
  }
  __syncthreads();

  int st = 0;
  for (int k128 = 0; k128 < n_k128; ++k128) {
    const int s_st     = (k128 >> 1) & 1;
    const bool odd_k   = ((k128 & 1) != 0);
    const bool has_nxt = (k128 + 1 < n_k128);
    if (has_nxt) {
      stage_load(st ^ 1, k128 + 1);
    }

    uint2 sfb_all[4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int bm = wn * 32 + ni * 8 + grp;
      sfb_all[ni] = (t4 == 0)
          ? *reinterpret_cast<const uint2*>(&sm->bs[st][bm][0])
          : make_uint2(0u, 0u);
    }

    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t b0[4], b1[4];
      const int col_ldm = (ks << 1) | (ldm_sub & 1);
      const int sw_ldm  = (col_ldm ^ ((ldm_r >> 1) & 3)) << 4;
      ldmatrix_x4(b0[0], b1[0], b0[1], b1[1], &sm->bq[st][bm_01][sw_ldm]);
      ldmatrix_x4(b0[2], b1[2], b0[3], b1[3], &sm->bq[st][bm_23][sw_ldm]);

      const uint32_t sfb0 = (ks == 0) ? sfb_all[0].x : sfb_all[0].y;
      const uint32_t sfb1 = (ks == 0) ? sfb_all[1].x : sfb_all[1].y;
      const uint32_t sfb2 = (ks == 0) ? sfb_all[2].x : sfb_all[2].y;
      const uint32_t sfb3 = (ks == 0) ? sfb_all[3].x : sfb_all[3].y;

      const int aq_idx = (ks == 0) ? aq_sw_r0 : aq_sw_r1;
      #pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const int g_slot = wm * 2 + mi;
        {
          const uint4 ga = sm->aq[st][g_slot][aq_idx];
          const uint4 gsfa_v = unpack_sfa_k256_smem<P6>(sm->as_raw[s_st][g_slot], src_a, bo4, mask_a);
          const uint32_t gsfa = odd_k ? ((ks == 0) ? gsfa_v.z : gsfa_v.w)
                                      : ((ks == 0) ? gsfa_v.x : gsfa_v.y);
          mma_m16n8k64_nvfp4(acc_g[mi][0][0], acc_g[mi][0][1], acc_g[mi][0][2], acc_g[mi][0][3],
                             ga.x, ga.y, ga.z, ga.w, b0[0], b1[0], gsfa, sfb0);
          mma_m16n8k64_nvfp4(acc_g[mi][1][0], acc_g[mi][1][1], acc_g[mi][1][2], acc_g[mi][1][3],
                             ga.x, ga.y, ga.z, ga.w, b0[1], b1[1], gsfa, sfb1);
          mma_m16n8k64_nvfp4(acc_g[mi][2][0], acc_g[mi][2][1], acc_g[mi][2][2], acc_g[mi][2][3],
                             ga.x, ga.y, ga.z, ga.w, b0[2], b1[2], gsfa, sfb2);
          mma_m16n8k64_nvfp4(acc_g[mi][3][0], acc_g[mi][3][1], acc_g[mi][3][2], acc_g[mi][3][3],
                             ga.x, ga.y, ga.z, ga.w, b0[3], b1[3], gsfa, sfb3);
        }
        {
          const int u_slot = 4 + g_slot;
          const uint4 ua = sm->aq[st][u_slot][aq_idx];
          const uint4 usfa_v = unpack_sfa_k256_smem<P6>(sm->as_raw[s_st][u_slot], src_a, bo4, mask_a);
          const uint32_t usfa = odd_k ? ((ks == 0) ? usfa_v.z : usfa_v.w)
                                      : ((ks == 0) ? usfa_v.x : usfa_v.y);
          mma_m16n8k64_nvfp4(acc_u[mi][0][0], acc_u[mi][0][1], acc_u[mi][0][2], acc_u[mi][0][3],
                             ua.x, ua.y, ua.z, ua.w, b0[0], b1[0], usfa, sfb0);
          mma_m16n8k64_nvfp4(acc_u[mi][1][0], acc_u[mi][1][1], acc_u[mi][1][2], acc_u[mi][1][3],
                             ua.x, ua.y, ua.z, ua.w, b0[1], b1[1], usfa, sfb1);
          mma_m16n8k64_nvfp4(acc_u[mi][2][0], acc_u[mi][2][1], acc_u[mi][2][2], acc_u[mi][2][3],
                             ua.x, ua.y, ua.z, ua.w, b0[2], b1[2], usfa, sfb2);
          mma_m16n8k64_nvfp4(acc_u[mi][3][0], acc_u[mi][3][1], acc_u[mi][3][2], acc_u[mi][3][3],
                             ua.x, ua.y, ua.z, ua.w, b0[3], b1[3], usfa, sfb3);
        }
      }
    }

    st ^= 1;
    if (has_nxt) {
      cp_async_wait<0>();
      __syncthreads();
    }
  }

  const float inv_dn_s2 = (down_input_scale > 0.0f) ? (1.0f / down_input_scale) : 0.0f;
  const bool emit_nv    = (h_nv_out.q != nullptr && down_input_scale > 0.0f);
  const int h_q_stride  = h_nv_out.K_pad >> 1;
  const int h_s_stride  = h_nv_out.K_pad >> 4;

  #pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const int rg_w = rg_cta + wm * 2 + mi;
    if (rg_w >= n_inter_tiles) continue;
    const int r0_loc = (wm * 2 + mi) * 16 + grp;
    const int r8_loc = r0_loc + 8;
    const int r0 = r_cta + r0_loc;
    const int r8 = r0 + 8;
    const float wg0 = sm->s_gs2[r0_loc], wg8 = sm->s_gs2[r8_loc];
    const float wu0 = sm->s_us2[r0_loc], wu8 = sm->s_us2[r8_loc];

    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int tok0 = wn * 32 + ni * 8 + (t4 << 1);
      const int tok1 = tok0 + 1;
      const float xs0 = sm->s_xs2[tok0];
      const float xs1 = sm->s_xs2[tok1];
      const float h0_r0 = (tok0 < rem_m && r0 < inter_N)
          ? silu_mul_f32(acc_g[mi][ni][0] * (wg0 * xs0), acc_u[mi][ni][0] * (wu0 * xs0)) : 0.0f;
      const float h0_r8 = (tok0 < rem_m && r8 < inter_N)
          ? silu_mul_f32(acc_g[mi][ni][2] * (wg8 * xs0), acc_u[mi][ni][2] * (wu8 * xs0)) : 0.0f;
      const float h1_r0 = (tok1 < rem_m && r0 < inter_N)
          ? silu_mul_f32(acc_g[mi][ni][1] * (wg0 * xs1), acc_u[mi][ni][1] * (wu0 * xs1)) : 0.0f;
      const float h1_r8 = (tok1 < rem_m && r8 < inter_N)
          ? silu_mul_f32(acc_g[mi][ni][3] * (wg8 * xs1), acc_u[mi][ni][3] * (wu8 * xs1)) : 0.0f;

      if (h_bf16_out != nullptr) {
        if (tok0 < rem_m) {
          if (r0 < inter_N) h_bf16_out[static_cast<size_t>(m0 + tok0) * inter_N + r0] = __float2bfloat16_rn(h0_r0);
          if (r8 < inter_N) h_bf16_out[static_cast<size_t>(m0 + tok0) * inter_N + r8] = __float2bfloat16_rn(h0_r8);
        }
        if (tok1 < rem_m) {
          if (r0 < inter_N) h_bf16_out[static_cast<size_t>(m0 + tok1) * inter_N + r0] = __float2bfloat16_rn(h1_r0);
          if (r8 < inter_N) h_bf16_out[static_cast<size_t>(m0 + tok1) * inter_N + r8] = __float2bfloat16_rn(h1_r8);
        }
      }
      if (emit_nv) {
        const int gtok0 = m0 + tok0;
        const int gtok1 = m0 + tok1;
        warp_quant16_rows_to_nvfp4(
            h0_r0, h0_r8, inv_dn_s2, grp, (tok0 < rem_m), true,
            h_nv_out.q + static_cast<size_t>(min(gtok0, M - 1)) * h_q_stride,
            h_nv_out.sc + static_cast<size_t>(min(gtok0, M - 1)) * h_s_stride,
            rg_w);
        warp_quant16_rows_to_nvfp4(
            h1_r0, h1_r8, inv_dn_s2, grp, (tok1 < rem_m), true,
            h_nv_out.q + static_cast<size_t>(min(gtok1, M - 1)) * h_q_stride,
            h_nv_out.sc + static_cast<size_t>(min(gtok1, M - 1)) * h_s_stride,
            rg_w);
      }
    }
  }
  GLIMMER_PDL_LAUNCH_DEPENDENTS();
}

// Prefill Fused GateUp + SwiGLU -> NVFP4 (64 inter rows = 128 weight rows x 128 tokens!)
// BK=256 2-Stage 100% Async 16B cp.async.L2::256B + branchless interleaved P6 unpack + ldmatrix.x4 + PDL!
template <bool P6>
__global__ __launch_bounds__(256, 1)
// PTXAS cutlass scheduling hint: verified +1.26%..+2.51% (+23 TFLOPS @ M=1024) bit-exact, 0 spills on Blackwell sm_120a.
void k_nvfp4_w4a4_gate_up_swiglu_prefill_cutlass(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    int32_t inter_N, int32_t n_k128, int32_t n_k256,
    SegmentScale2Desc seg_s2, uint8_t p6_bo,
    Nvfp4ActMatrix x_nv, int32_t M,
    float down_input_scale,
    Nvfp4ActMatrix h_nv_out,
    __nv_bfloat16* __restrict__ h_bf16_out) {
  const int gy     = static_cast<int>(gridDim.x);
  const int gx     = static_cast<int>(gridDim.y);
  const int linear = static_cast<int>(blockIdx.y) * gy + static_cast<int>(blockIdx.x);
  constexpr int kGroupM = 8;
  const int group_blocks = kGroupM * gx;
  const int group_id = linear / group_blocks;
  const int m_start  = group_id * kGroupM;
  const int cur_gm   = min(kGroupM, gy - m_start);
  const int in_group = linear - group_id * group_blocks;
  const int n_tile   = in_group / cur_gm;
  const int m_tile   = m_start + (in_group - n_tile * cur_gm);

  const int m0     = m_tile * 128;  // 128 tokens
  const int rg_cta = n_tile * 4;    // 4 inter row tiles = 64 inter rows (128 weight rows!)
  const int r_cta  = rg_cta * 16;
  if (r_cta >= inter_N || m0 >= M) return;
  const int rem_m = min(128, M - m0);
  const int n_inter_tiles = (inter_N + 15) >> 4;

  using SmemT = PrefillGateUpSmem<P6>;
  extern __shared__ uint8_t dyn_smem[];
  SmemT* sm = reinterpret_cast<SmemT*>(dyn_smem);

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const int wm   = wid >> 2;  // 0..1 (2 inter row-tiles = 2 Gate + 2 Up)
  const int wn   = wid & 3;   // 0..3 (32 tokens = 4 x 8 per warp)

  const uint32_t bo4    = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const uint32_t mask_a = (t4 < 2) ? 0xFFFFFFFFu : 0u;
  const int src_a       = (grp << 1) | (t4 & 1);
  const int q_stride    = x_nv.K_pad >> 1;
  const int s_stride    = x_nv.K_pad >> 4;
  const bool bs_16b_ok  = ((s_stride & 15) == 0);

  if (tid < 64) {
    const int gr = r_cta + tid;
    sm->s_gs2[tid] = (gr < inter_N) ? seg_s2.get(gr) : 0.0f;
    sm->s_us2[tid] = (gr < inter_N) ? seg_s2.get(inter_N + gr) : 0.0f;
  }

  const int  my_loc   = wid & 3;
  const bool my_is_up = (wid >= 4);
  const int  my_rg_g  = rg_cta + my_loc;
  const bool my_ok    = (my_rg_g < n_inter_tiles);
  const int  my_rg    = my_is_up ? (my_rg_g + n_inter_tiles) : my_rg_g;
  const int  safe_rg  = my_ok ? my_rg : 0;

  const int aq_sw_ld = lane ^ ((lane >> 3) & 1);
  const int aq_sw_r0 = (lane << 1) | (grp & 1);
  const int aq_sw_r1 = aq_sw_r0 ^ 1;
  const int bl_row   = tid >> 3;  // 0..31
  const int bl_col   = tid & 7;   // 0..7
  const int ldm_sub  = lane >> 3;
  const int ldm_r    = lane & 7;
  const int bm_01    = wn * 32 + ((ldm_sub >> 1) << 3) + ldm_r;
  const int bm_23    = bm_01 + 16;

  auto stage_load = [&](int st, int k256) {
    const int  k128_0 = k256 << 1;
    const bool has_1  = (k128_0 + 1 < n_k128);
    // 100% coalesced 512B L2 bursts + 0-bank-conflict XOR swizzle!
    const uint8_t* qp0 = q_tiles + static_cast<size_t>(safe_rg * n_k128 + k128_0) * 1024ull;
    const int z0 = my_ok ? 16 : 0;
    const int z1 = (my_ok && has_1) ? 16 : 0;
    cp_async_cg_16_l2_256b_z(&sm->aq[st][wid][ 0 + aq_sw_ld], qp0 +       (lane << 4), z0);
    cp_async_cg_16_l2_256b_z(&sm->aq[st][wid][32 + aq_sw_ld], qp0 + 512 + (lane << 4), z0);
    const uint8_t* qp1 = qp0 + (has_1 ? 1024 : 0);
    cp_async_cg_16_l2_256b_z(&sm->aq[st][wid][64 + aq_sw_ld], qp1 +       (lane << 4), z1);
    cp_async_cg_16_l2_256b_z(&sm->aq[st][wid][96 + aq_sw_ld], qp1 + 512 + (lane << 4), z1);

    const bool in_k  = (bl_col < 4) || has_1;
    const int  k_off = in_k ? ((k256 << 7) + (bl_col << 4)) : 0;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int tm   = p * 32 + bl_row;
      const int sw   = (bl_col ^ (tm & 7)) << 4;
      const int gtok = (tm < rem_m) ? (m0 + tm) : (M - 1);
      cp_async_cg_16_l2_256b_z(
          &sm->bq[st][tm][sw],
          x_nv.q + static_cast<size_t>(gtok) * q_stride + k_off,
          (tm < rem_m && in_k) ? 16 : 0);
    }

    constexpr int N_U4   = P6 ? 12 : 16;
    constexpr size_t STB = P6 ? 192ull : 256ull;
    if (lane < N_U4) {
      cp_async_cg_16_l2_256b_z(
          reinterpret_cast<uint4*>(sm->as_raw[st][wid]) + lane,
          s_tiles + static_cast<size_t>(safe_rg * n_k256 + k256) * STB + (lane << 4),
          z0);
    }

    if (tid < 128) {
      const int gtok = (tid < rem_m) ? (m0 + tid) : (M - 1);
      const uint8_t* bsp = x_nv.sc + static_cast<size_t>(gtok) * s_stride + (k256 << 4);
      if (bs_16b_ok && has_1) {
        cp_async_cg_16_l2_256b_z(&sm->bs[st][tid][0], bsp, (tid < rem_m) ? 16 : 0);
      } else {
        cp_async_ca_8_z(&sm->bs[st][tid][0], bsp,     (tid < rem_m) ? 8 : 0);
        cp_async_ca_8_z(&sm->bs[st][tid][8], bsp + (has_1 ? 8 : 0), (tid < rem_m && has_1) ? 8 : 0);
      }
    }
    cp_async_commit();
  };

  GLIMMER_PDL_WAIT();

  if (tid >= 128) {
    const int tm = tid - 128;
    sm->s_xs2[tm] = (tm < rem_m) ? __ldg(x_nv.s2 + m0 + tm) : 0.0f;
    if (n_tile == 0 && tm < rem_m && h_nv_out.s2 != nullptr && down_input_scale > 0.0f) {
      h_nv_out.s2[m0 + tm] = down_input_scale;
    }
  }

  float acc_g[2][4][4], acc_u[2][4][4];
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi)
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni)
      #pragma unroll
      for (int c = 0; c < 4; ++c) { acc_g[mi][ni][c] = 0.0f; acc_u[mi][ni][c] = 0.0f; }

  if (n_k256 > 0) {
    stage_load(0, 0);
    cp_async_wait<0>();
  }
  __syncthreads();

  int st = 0;
  for (int k256 = 0; k256 < n_k256; ++k256) {
    if (k256 + 1 < n_k256) {
      stage_load(st ^ 1, k256 + 1);
    }

    uint4 sfb_all[4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int bm = wn * 32 + ni * 8 + grp;
      sfb_all[ni] = (t4 == 0)
          ? *reinterpret_cast<const uint4*>(&sm->bs[st][bm][0])
          : make_uint4(0u, 0u, 0u, 0u);
    }

    uint4 gsfa_all[2], usfa_all[2];
    gsfa_all[0] = unpack_sfa_k256_smem<P6>(sm->as_raw[st][wm * 2 + 0], src_a, bo4, mask_a);
    usfa_all[0] = unpack_sfa_k256_smem<P6>(sm->as_raw[st][4 + wm * 2 + 0], src_a, bo4, mask_a);

    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      uint32_t b0[4], b1[4];
      const int col_ldm = (ks << 1) | (ldm_sub & 1);
      const int sw_ldm  = (col_ldm ^ ldm_r) << 4;
      ldmatrix_x4(b0[0], b1[0], b0[1], b1[1], &sm->bq[st][bm_01][sw_ldm]);
      ldmatrix_x4(b0[2], b1[2], b0[3], b1[3], &sm->bq[st][bm_23][sw_ldm]);

      const uint32_t sfb0 = (ks == 0) ? sfb_all[0].x : (ks == 1) ? sfb_all[0].y : (ks == 2) ? sfb_all[0].z : sfb_all[0].w;
      const uint32_t sfb1 = (ks == 0) ? sfb_all[1].x : (ks == 1) ? sfb_all[1].y : (ks == 2) ? sfb_all[1].z : sfb_all[1].w;
      const uint32_t sfb2 = (ks == 0) ? sfb_all[2].x : (ks == 1) ? sfb_all[2].y : (ks == 2) ? sfb_all[2].z : sfb_all[2].w;
      const uint32_t sfb3 = (ks == 0) ? sfb_all[3].x : (ks == 1) ? sfb_all[3].y : (ks == 2) ? sfb_all[3].z : sfb_all[3].w;

      const int aq_idx = ((ks >> 1) << 6) + ((ks & 1) ? aq_sw_r1 : aq_sw_r0);
      #pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const int g_slot = wm * 2 + mi;
        const int u_slot = 4 + g_slot;
        const uint4 ga = sm->aq[st][g_slot][aq_idx];
        const uint4 ua = sm->aq[st][u_slot][aq_idx];
        if (ks == 0 && mi == 0) {
          gsfa_all[1] = unpack_sfa_k256_smem<P6>(sm->as_raw[st][wm * 2 + 1], src_a, bo4, mask_a);
          usfa_all[1] = unpack_sfa_k256_smem<P6>(sm->as_raw[st][4 + wm * 2 + 1], src_a, bo4, mask_a);
        }
        const uint32_t gsfa = (ks == 0) ? gsfa_all[mi].x : (ks == 1) ? gsfa_all[mi].y : (ks == 2) ? gsfa_all[mi].z : gsfa_all[mi].w;
        const uint32_t usfa = (ks == 0) ? usfa_all[mi].x : (ks == 1) ? usfa_all[mi].y : (ks == 2) ? usfa_all[mi].z : usfa_all[mi].w;
        mma_m16n8k64_nvfp4(acc_g[mi][0][0], acc_g[mi][0][1], acc_g[mi][0][2], acc_g[mi][0][3],
                           ga.x, ga.y, ga.z, ga.w, b0[0], b1[0], gsfa, sfb0);
        mma_m16n8k64_nvfp4(acc_g[mi][1][0], acc_g[mi][1][1], acc_g[mi][1][2], acc_g[mi][1][3],
                           ga.x, ga.y, ga.z, ga.w, b0[1], b1[1], gsfa, sfb1);
        mma_m16n8k64_nvfp4(acc_g[mi][2][0], acc_g[mi][2][1], acc_g[mi][2][2], acc_g[mi][2][3],
                           ga.x, ga.y, ga.z, ga.w, b0[2], b1[2], gsfa, sfb2);
        mma_m16n8k64_nvfp4(acc_g[mi][3][0], acc_g[mi][3][1], acc_g[mi][3][2], acc_g[mi][3][3],
                           ga.x, ga.y, ga.z, ga.w, b0[3], b1[3], gsfa, sfb3);
        mma_m16n8k64_nvfp4(acc_u[mi][0][0], acc_u[mi][0][1], acc_u[mi][0][2], acc_u[mi][0][3],
                           ua.x, ua.y, ua.z, ua.w, b0[0], b1[0], usfa, sfb0);
        mma_m16n8k64_nvfp4(acc_u[mi][1][0], acc_u[mi][1][1], acc_u[mi][1][2], acc_u[mi][1][3],
                           ua.x, ua.y, ua.z, ua.w, b0[1], b1[1], usfa, sfb1);
        mma_m16n8k64_nvfp4(acc_u[mi][2][0], acc_u[mi][2][1], acc_u[mi][2][2], acc_u[mi][2][3],
                           ua.x, ua.y, ua.z, ua.w, b0[2], b1[2], usfa, sfb2);
        mma_m16n8k64_nvfp4(acc_u[mi][3][0], acc_u[mi][3][1], acc_u[mi][3][2], acc_u[mi][3][3],
                           ua.x, ua.y, ua.z, ua.w, b0[3], b1[3], usfa, sfb3);
      }
    }

    st ^= 1;
    if (k256 + 1 < n_k256) {
      cp_async_wait<0>();
      __syncthreads();
    }
  }

  const float inv_dn_s2 = (down_input_scale > 0.0f) ? (1.0f / down_input_scale) : 0.0f;
  const bool emit_nv    = (h_nv_out.q != nullptr && down_input_scale > 0.0f);
  const int h_q_stride  = h_nv_out.K_pad >> 1;
  const int h_s_stride  = h_nv_out.K_pad >> 4;

  #pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const int rg_w = rg_cta + wm * 2 + mi;
    if (rg_w >= n_inter_tiles) continue;
    const int r0_loc = (wm * 2 + mi) * 16 + grp;
    const int r8_loc = r0_loc + 8;
    const int r0 = r_cta + r0_loc;
    const int r8 = r0 + 8;
    const float wg0 = sm->s_gs2[r0_loc], wg8 = sm->s_gs2[r8_loc];
    const float wu0 = sm->s_us2[r0_loc], wu8 = sm->s_us2[r8_loc];

    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int tok0 = wn * 32 + ni * 8 + (t4 << 1);
      const int tok1 = tok0 + 1;
      const float xs0 = sm->s_xs2[tok0];
      const float xs1 = sm->s_xs2[tok1];
      const float h0_r0 = (tok0 < rem_m && r0 < inter_N)
          ? silu_mul_f32(acc_g[mi][ni][0] * (wg0 * xs0), acc_u[mi][ni][0] * (wu0 * xs0)) : 0.0f;
      const float h0_r8 = (tok0 < rem_m && r8 < inter_N)
          ? silu_mul_f32(acc_g[mi][ni][2] * (wg8 * xs0), acc_u[mi][ni][2] * (wu8 * xs0)) : 0.0f;
      const float h1_r0 = (tok1 < rem_m && r0 < inter_N)
          ? silu_mul_f32(acc_g[mi][ni][1] * (wg0 * xs1), acc_u[mi][ni][1] * (wu0 * xs1)) : 0.0f;
      const float h1_r8 = (tok1 < rem_m && r8 < inter_N)
          ? silu_mul_f32(acc_g[mi][ni][3] * (wg8 * xs1), acc_u[mi][ni][3] * (wu8 * xs1)) : 0.0f;

      if (h_bf16_out != nullptr) {
        if (tok0 < rem_m) {
          if (r0 < inter_N) h_bf16_out[static_cast<size_t>(m0 + tok0) * inter_N + r0] = __float2bfloat16_rn(h0_r0);
          if (r8 < inter_N) h_bf16_out[static_cast<size_t>(m0 + tok0) * inter_N + r8] = __float2bfloat16_rn(h0_r8);
        }
        if (tok1 < rem_m) {
          if (r0 < inter_N) h_bf16_out[static_cast<size_t>(m0 + tok1) * inter_N + r0] = __float2bfloat16_rn(h1_r0);
          if (r8 < inter_N) h_bf16_out[static_cast<size_t>(m0 + tok1) * inter_N + r8] = __float2bfloat16_rn(h1_r8);
        }
      }
      if (emit_nv) {
        const int gtok0 = m0 + tok0;
        const int gtok1 = m0 + tok1;
        warp_quant16_rows_to_nvfp4(
            h0_r0, h0_r8, inv_dn_s2, grp, (tok0 < rem_m), true,
            h_nv_out.q + static_cast<size_t>(min(gtok0, M - 1)) * h_q_stride,
            h_nv_out.sc + static_cast<size_t>(min(gtok0, M - 1)) * h_s_stride,
            rg_w);
        warp_quant16_rows_to_nvfp4(
            h1_r0, h1_r8, inv_dn_s2, grp, (tok1 < rem_m), true,
            h_nv_out.q + static_cast<size_t>(min(gtok1, M - 1)) * h_q_stride,
            h_nv_out.sc + static_cast<size_t>(min(gtok1, M - 1)) * h_s_stride,
            rg_w);
      }
    }
  }
  GLIMMER_PDL_LAUNCH_DEPENDENTS();
}

template <bool P6>
struct PrefillW4A16Smem {
  static constexpr int STAGES  = 3;
  static constexpr int S_WORDS = P6 ? 48 : 64;
  union {
    struct {
      alignas(16) uint4         aq[STAGES][8][32];          // 12,288 B
      alignas(16) __nv_bfloat16 b[STAGES][128][64];         // 49,152 B (XOR-swizzled -> 0 bank conflicts!)
      alignas(16) uint32_t      as_raw[STAGES][8][S_WORDS]; //  4,608 B (P6) / 6,144 B (P8)
    } ab;
    alignas(16) __nv_bfloat16 ep_bf[128][136];              // 34,816 B
    alignas(16) float         ep_f[64][132];                // 33,792 B
  } u;
  float s_ws2[128];                                         //    512 B
};

// High-Throughput W4A16 Prefill GEMM (128x128x64, 3-Stage 100% Async cp.async.L2::256B,
// 1 barrier/K64, ldmatrix.x4 on B, hoisted Q & scale reads, kGroupM=8 swizzle, PDL!)
template <bool P6, bool OUT_BF16>
__global__ __launch_bounds__(256, 1)
// PTXAS cutlass scheduling hint: verified +0.73%..+1.52% across M=256..4096 bit-exact, 0 spills on Blackwell sm_120a.
void k_nvfp4_w4a16_prefill_128x128_cutlass(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    int32_t N, int32_t K, int32_t n_k128, int32_t n_k256,
    SegmentScale2Desc seg_s2, uint8_t p6_bo,
    const __nv_bfloat16* __restrict__ x_bf16, int32_t M,
    __nv_bfloat16* __restrict__ y_bf16,
    float* __restrict__ y_f32,
    float out_scale) {
  const int gy     = static_cast<int>(gridDim.x);
  const int gx     = static_cast<int>(gridDim.y);
  const int linear = static_cast<int>(blockIdx.y) * gy + static_cast<int>(blockIdx.x);
  constexpr int kGroupM = 8;
  const int group_blocks = kGroupM * gx;
  const int group_id = linear / group_blocks;
  const int m_start  = group_id * kGroupM;
  const int cur_gm   = min(kGroupM, gy - m_start);
  const int in_group = linear - group_id * group_blocks;
  const int n_tile   = in_group / cur_gm;
  const int m_tile   = m_start + (in_group - n_tile * cur_gm);

  const int m0     = m_tile * 128;
  const int rg_cta = n_tile * 8;
  const int r_cta  = rg_cta * 16;
  if (r_cta >= N || m0 >= M) return;
  const int rem_m = min(128, M - m0);
  const int rem_n = min(128, N - r_cta);

  using SmemT = PrefillW4A16Smem<P6>;
  constexpr int STAGES = SmemT::STAGES;
  extern __shared__ uint8_t dyn_smem[];
  SmemT* sm = reinterpret_cast<SmemT*>(dyn_smem);

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const int wm   = wid >> 2;  // 0..1 (4 row-tiles = 64 rows per warp)
  const int wn   = wid & 3;   // 0..3 (4 token-tiles = 32 tokens per warp)

  const uint32_t bo4    = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const int n_row_tiles = (N + 15) >> 4;
  const int K8          = K >> 3;
  const int n_k64       = n_k128 << 1;

  if (tid < 128) {
    const int gr = r_cta + tid;
    sm->s_ws2[tid] = (gr < N) ? (seg_s2.get(gr) * out_scale) : 0.0f;
  }

  const int  my_rg     = rg_cta + wid;
  const bool my_rg_ok  = (my_rg < n_row_tiles);
  const int  safe_rg   = my_rg_ok ? my_rg : 0;

  const int bl_row  = tid >> 3;  // 0..31 (4 passes -> 128 toks)
  const int bl_col  = tid & 7;   // 0..7  (8 x 16B = 128B = 64 bf16!)
  const int ldm_sub = lane >> 3; // 0..3
  const int ldm_r   = lane & 7;  // 0..7
  const int bm_01   = wn * 32 + ((ldm_sub >> 1) << 3) + ldm_r;
  const int bm_23   = bm_01 + 16;

  auto stage_load = [&](int st, int s_ld_st, int k64) {
    const uint8_t* qp = q_tiles + static_cast<size_t>(safe_rg * n_k128 + (k64 >> 1)) * 1024ull
                                + (lane << 5) + ((k64 & 1) << 4);
    cp_async_ca_16_l2_256b_z(&sm->u.ab.aq[st][wid][lane], qp, my_rg_ok ? 16 : 0);

    const int k8_idx  = (k64 << 3) + bl_col;
    const bool k_ok   = (k8_idx < K8);
    const int safe_k8 = k_ok ? k8_idx : 0;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int tm   = p * 32 + bl_row;
      const int sw   = bl_col ^ (tm & 7);
      const int gtok = (tm < rem_m) ? (m0 + tm) : (M - 1);
      cp_async_cg_16_l2_256b_z(
          &sm->u.ab.b[st][tm][sw << 3],
          x_bf16 + static_cast<size_t>(gtok) * K + (safe_k8 << 3),
          (tm < rem_m && k_ok) ? 16 : 0);
    }

    if ((k64 & 3) == 0) {
      constexpr int N_U4   = P6 ? 12 : 16;
      constexpr size_t STB = P6 ? 192ull : 256ull;
      if (lane < N_U4) {
        cp_async_cg_16_l2_256b_z(
            reinterpret_cast<uint4*>(sm->u.ab.as_raw[s_ld_st][wid]) + lane,
            s_tiles + static_cast<size_t>(safe_rg * n_k256 + (k64 >> 2)) * STB + (lane << 4),
            my_rg_ok ? 16 : 0);
      }
    }
    cp_async_commit();
  };

  GLIMMER_PDL_WAIT();

  float acc[4][4][4];
  #pragma unroll
  for (int mi = 0; mi < 4; ++mi)
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni)
      #pragma unroll
      for (int c = 0; c < 4; ++c) acc[mi][ni][c] = 0.0f;

  if (n_k64 > 0) stage_load(0, 0, 0);
  if (n_k64 > 1) {
    stage_load(1, 0, 1);
    cp_async_wait<1>();
  } else if (n_k64 > 0) {
    cp_async_wait<0>();
  }
  __syncthreads();

  const int sh   = t4 << 3;
  const int base = lane & ~3;
  int st = 0, ld_st = 2;
  int s_st = 0, s_ld_st = 1;
  for (int k64 = 0; k64 < n_k64; ++k64) {
    const bool has_ld = (k64 + 2 < n_k64);
    if (has_ld) {
      stage_load(ld_st, s_ld_st, k64 + 2);
      if (((k64 + 2) & 3) == 0) {
        if (++s_ld_st == STAGES) s_ld_st = 0;
      }
    }

    const int sub64 = k64 & 3;
    // Hoist ALL 4 row-tiles' Q and scale words ONCE per k64 (4x fewer SMEM reads!)
    uint4    q_tile[4];
    uint32_t sc_w0[4], sc_w8[4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      const int tile_m = wm * 4 + mi;
      q_tile[mi] = sm->u.ab.aq[st][tile_m][lane];
      sc_w0[mi]  = unpack_sfa_k64_smem<P6>(sm->u.ab.as_raw[s_st][tile_m], grp * 2 + 0, sub64, bo4);
      sc_w8[mi]  = unpack_sfa_k64_smem<P6>(sm->u.ab.as_raw[s_st][tile_m], grp * 2 + 1, sub64, bo4);
    }

    #pragma unroll
    for (int sub32 = 0; sub32 < 2; ++sub32) {
      #pragma unroll
      for (int sub16 = 0; sub16 < 2; ++sub16) {
        const int k16_idx = sub32 * 2 + sub16;
        const int pair_lo = (sub16 == 0) ? 0 : 2;
        const int sc_sh   = k16_idx * 8;

        // 2 hardware ldmatrix.x4 instructions load ALL 8 B regs (0 bank conflicts!)
        uint32_t b0[4], b1[4];
        const int c_01 = ((k16_idx << 1) | (ldm_sub & 1)) ^ (bm_01 & 7);
        const int c_23 = ((k16_idx << 1) | (ldm_sub & 1)) ^ (bm_23 & 7);
        ldmatrix_x4(b0[0], b1[0], b0[1], b1[1], &sm->u.ab.b[st][bm_01][c_01 << 3]);
        ldmatrix_x4(b0[2], b1[2], b0[3], b1[3], &sm->u.ab.b[st][bm_23][c_23 << 3]);

        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          const uint32_t qx = (sub32 == 0) ? q_tile[mi].x : q_tile[mi].z;
          const uint32_t qy = (sub32 == 0) ? q_tile[mi].y : q_tile[mi].w;
          const uint32_t w0_lo = __shfl_sync(0xFFFFFFFFu, qx, base + pair_lo + 0);
          const uint32_t w0_hi = __shfl_sync(0xFFFFFFFFu, qx, base + pair_lo + 1);
          const uint32_t w8_lo = __shfl_sync(0xFFFFFFFFu, qy, base + pair_lo + 0);
          const uint32_t w8_hi = __shfl_sync(0xFFFFFFFFu, qy, base + pair_lo + 1);
          const uint8_t sr0 = static_cast<uint8_t>(sc_w0[mi] >> sc_sh);
          const uint8_t sr8 = static_cast<uint8_t>(sc_w8[mi] >> sc_sh);
          const __half2 sc08   = fp8x2_e4m3_to_h2(static_cast<uint16_t>(sr0) | (static_cast<uint16_t>(sr8) << 8));
          const __half2 sc0_h2 = __low2half2(sc08);
          const __half2 sc8_h2 = __high2half2(sc08);
          const uint32_t a0 = fp4x2_scaled_to_bf16x2_bits(static_cast<uint8_t>(w0_lo >> sh), sc0_h2);
          const uint32_t a1 = fp4x2_scaled_to_bf16x2_bits(static_cast<uint8_t>(w8_lo >> sh), sc8_h2);
          const uint32_t a2 = fp4x2_scaled_to_bf16x2_bits(static_cast<uint8_t>(w0_hi >> sh), sc0_h2);
          const uint32_t a3 = fp4x2_scaled_to_bf16x2_bits(static_cast<uint8_t>(w8_hi >> sh), sc8_h2);

          #pragma unroll
          for (int ni = 0; ni < 4; ++ni) {
            mma_m16n8k16_bf16(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                              a0, a1, a2, a3, b0[ni], b1[ni]);
          }
        }
      }
    }

    if (++st == STAGES) st = 0;
    if (++ld_st == STAGES) ld_st = 0;
    if (sub64 == 3) {
      if (++s_st == STAGES) s_st = 0;
    }

    if (k64 + 1 < n_k64) {
      if (has_ld) cp_async_wait<1>();
      else        cp_async_wait<0>();
      __syncthreads();
    }
  }

  __syncthreads();
  if constexpr (OUT_BF16) {
    if (y_bf16 != nullptr) {
      #pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        const int r0 = wm * 64 + mi * 16 + grp;
        const int r8 = r0 + 8;
        const float ws0 = sm->s_ws2[r0];
        const float ws8 = sm->s_ws2[r8];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          const int tm0 = wn * 32 + ni * 8 + (t4 << 1);
          const int tm1 = tm0 + 1;
          sm->u.ep_bf[tm0][r0] = __float2bfloat16_rn(acc[mi][ni][0] * ws0);
          sm->u.ep_bf[tm1][r0] = __float2bfloat16_rn(acc[mi][ni][1] * ws0);
          sm->u.ep_bf[tm0][r8] = __float2bfloat16_rn(acc[mi][ni][2] * ws8);
          sm->u.ep_bf[tm1][r8] = __float2bfloat16_rn(acc[mi][ni][3] * ws8);
        }
      }
      __syncthreads();
      #pragma unroll
      for (int p = 0; p < 8; ++p) {
        const int idx = p * 256 + tid;
        const int tm  = idx >> 4;
        const int c8  = idx & 15;
        if (tm < rem_m && (c8 << 3) < rem_n) {
          *reinterpret_cast<uint4*>(
              y_bf16 + static_cast<size_t>(m0 + tm) * N + r_cta + (c8 << 3)) =
              *reinterpret_cast<const uint4*>(&sm->u.ep_bf[tm][c8 << 3]);
        }
      }
    }
  }
  if (y_f32 != nullptr) {
    if constexpr (OUT_BF16) __syncthreads();
    #pragma unroll 1
    for (int half = 0; half < 2; ++half) {
      if ((wn >> 1) == half) {
        const int wn_loc = wn & 1;
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          const int r0 = wm * 64 + mi * 16 + grp;
          const int r8 = r0 + 8;
          const float ws0 = sm->s_ws2[r0];
          const float ws8 = sm->s_ws2[r8];
          #pragma unroll
          for (int ni = 0; ni < 4; ++ni) {
            const int tm_loc0 = wn_loc * 32 + ni * 8 + (t4 << 1);
            const int tm_loc1 = tm_loc0 + 1;
            sm->u.ep_f[tm_loc0][r0] = acc[mi][ni][0] * ws0;
            sm->u.ep_f[tm_loc1][r0] = acc[mi][ni][1] * ws0;
            sm->u.ep_f[tm_loc0][r8] = acc[mi][ni][2] * ws8;
            sm->u.ep_f[tm_loc1][r8] = acc[mi][ni][3] * ws8;
          }
        }
      }
      __syncthreads();
      for (int p = 0; p < 8; ++p) {
        const int idx    = p * 256 + tid;
        const int tm_loc = idx >> 5;
        const int c4     = idx & 31;
        const int tm     = half * 64 + tm_loc;
        if (tm < rem_m && (c4 << 2) < rem_n) {
          *reinterpret_cast<float4*>(
              y_f32 + static_cast<size_t>(m0 + tm) * N + r_cta + (c4 << 2)) =
              *reinterpret_cast<const float4*>(&sm->u.ep_f[tm_loc][c4 << 2]);
        }
      }
      if (half == 0) __syncthreads();
    }
  }
  GLIMMER_PDL_LAUNCH_DEPENDENTS();
}

// Fused W4A16 SwiGLU elementwise helper (for W4A16 verification mode)
__global__ __launch_bounds__(256)
void k_swiglu_bf16_from_gate_up(
    const __nv_bfloat16* __restrict__ gate_up,  // [M, 2 * I]
    __nv_bfloat16* __restrict__ out,            // [M, I]
    int32_t M, int32_t I) {
  const int64_t idx   = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  const int64_t total = static_cast<int64_t>(M) * I;
  if (idx >= total) return;
  const int64_t m = idx / I;
  const int64_t i = idx - m * I;
  const float g = __bfloat162float(gate_up[m * (2ll * I) + i]);
  const float u = __bfloat162float(gate_up[m * (2ll * I) + I + i]);
  out[idx] = __float2bfloat16_rn(silu_mul_f32(g, u));
}

// =============================================================================
// 7. Fused NVFP4 Embedding Gather -> Raw BF16 (DFlash-2) + RMSNorm BF16 (Target)
// =============================================================================

__global__ __launch_bounds__(256)
void k_embed_gather_nvfp4(
    const uint8_t* __restrict__ q_plane,
    const uint8_t* __restrict__ s_plane,
    float scale_2,
    int32_t V, int32_t K,
    const int32_t* __restrict__ token_ids,
    int32_t M,
    __nv_bfloat16* __restrict__ out_raw_bf16,
    __nv_bfloat16* __restrict__ out_norm_bf16,
    float rms_eps) {
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M) return;
  const int tid  = static_cast<int>(threadIdx.x);
  const int nb16 = K >> 4;
  int32_t tok = token_ids[m];
  if (tok < 0 || tok >= V) tok = 0;

  const uint2*   q_row = reinterpret_cast<const uint2*>(q_plane + static_cast<size_t>(tok) * (K >> 1));
  const uint8_t* s_row = s_plane + static_cast<size_t>(tok) * nb16;

  // Stage dequantized floats in SMEM only if RMSNorm is requested (H=6656 -> 26.6 KB SMEM)
  extern __shared__ float s_emb[];
  __shared__ float s_wsum[8];
  __shared__ float s_inv_rms;

  float sum_sq = 0.0f;
  for (int b = tid; b < nb16; b += 256) {
    const uint2 qw = __ldg(q_row + b);
    const float bs = ue4m3_to_f32(__ldg(s_row + b)) * scale_2;
    const float2 f0 = fp4x2_to_f2_hw(static_cast<uint8_t>(qw.x));
    const float2 f1 = fp4x2_to_f2_hw(static_cast<uint8_t>(qw.x >> 8));
    const float2 f2 = fp4x2_to_f2_hw(static_cast<uint8_t>(qw.x >> 16));
    const float2 f3 = fp4x2_to_f2_hw(static_cast<uint8_t>(qw.x >> 24));
    const float2 f4 = fp4x2_to_f2_hw(static_cast<uint8_t>(qw.y));
    const float2 f5 = fp4x2_to_f2_hw(static_cast<uint8_t>(qw.y >> 8));
    const float2 f6 = fp4x2_to_f2_hw(static_cast<uint8_t>(qw.y >> 16));
    const float2 f7 = fp4x2_to_f2_hw(static_cast<uint8_t>(qw.y >> 24));

    const float v[16] = {
      f0.x * bs, f0.y * bs, f1.x * bs, f1.y * bs,
      f2.x * bs, f2.y * bs, f3.x * bs, f3.y * bs,
      f4.x * bs, f4.y * bs, f5.x * bs, f5.y * bs,
      f6.x * bs, f6.y * bs, f7.x * bs, f7.y * bs
    };

    const int col = b << 4;
    if (out_raw_bf16 != nullptr) {
      __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(
          out_raw_bf16 + static_cast<size_t>(m) * K + col);
      #pragma unroll
      for (int i = 0; i < 8; ++i) dst2[i] = __floats2bfloat162_rn(v[2 * i], v[2 * i + 1]);
    }
    if (out_norm_bf16 != nullptr) {
      #pragma unroll
      for (int i = 0; i < 16; ++i) {
        s_emb[col + i] = v[i];
        sum_sq = fmaf(v[i], v[i], sum_sq);
      }
    }
  }

  if (out_norm_bf16 == nullptr) return;

  sum_sq = warp_reduce_sum(sum_sq);
  if ((tid & 31) == 0) s_wsum[tid >> 5] = sum_sq;
  __syncthreads();
  if (tid < 32) {
    float v = (tid < 8) ? s_wsum[tid] : 0.0f;
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    if (tid == 0) s_inv_rms = rsqrtf(v / static_cast<float>(K) + rms_eps);
  }
  __syncthreads();

  const float inv_rms = s_inv_rms;
  __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(
      out_norm_bf16 + static_cast<size_t>(m) * K);
  const int K2 = K >> 1;
  for (int i = tid; i < K2; i += 256) {
    dst2[i] = __floats2bfloat162_rn(s_emb[2 * i] * inv_rms, s_emb[2 * i + 1] * inv_rms);
  }
}

// =============================================================================
// 8. Fused LM-Head (Full V=202,048 OR W2 64K/96K Shortlist) + Softcap +
//    Single-Pass Lock-Free Monotonic uint64 Argmax / Optional Top-K
// =============================================================================

__device__ __forceinline__ float apply_softcap(float raw_scaled, float softcap) {
  return (softcap > 0.0f) ? (softcap * tanhf(raw_scaled)) : raw_scaled;
}

__global__ __launch_bounds__(32)
void k_lm_head_init_keys(uint64_t* __restrict__ d_keys, int32_t M) {
  GLIMMER_PDL_WAIT();
  const int i = static_cast<int>(blockIdx.x) * 32 + static_cast<int>(threadIdx.x);
  if (i < M) d_keys[i] = 0ull;
  GLIMMER_PDL_LAUNCH_DEPENDENTS();
}

__global__ __launch_bounds__(32)
void k_lm_head_unpack_keys(
    const uint64_t* __restrict__ d_keys,
    int32_t M,
    int32_t* __restrict__ argmax_ids,
    float* __restrict__ argmax_vals,
    float deferred_softcap = 0.0f) {
  GLIMMER_PDL_WAIT();
  const int i = static_cast<int>(blockIdx.x) * 32 + static_cast<int>(threadIdx.x);
  if (i < M) {
    float val = 0.0f;
    int32_t id = 0;
    unpack_argmax_key(d_keys[i], val, id);
    if (deferred_softcap > 0.0f) {
      val = apply_softcap(val, deferred_softcap);
    }
    if (argmax_ids)  argmax_ids[i]  = id;
    if (argmax_vals) argmax_vals[i] = val;
  }
  GLIMMER_PDL_LAUNCH_DEPENDENTS();
}

// LM-Head W4A16 SIMT (M=1..4): fused softcap + lock-free single-pass atomicMax argmax + exact top-K!
template <int BM, int WARPS, bool P6>
__global__ __launch_bounds__(WARPS * 32, 4)
void k_lm_head_w4a16_simt(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    const int32_t* __restrict__ row_id_map,
    int32_t V, int32_t K, int32_t n_k128, int32_t n_k256,
    float uniform_s2, uint8_t p6_bo,
    const __nv_bfloat16* __restrict__ x_bf16, int32_t m_off, int32_t m_cnt,
    float pre_tanh_scale, float softcap,
    float* __restrict__ logits_f32,
    uint64_t* __restrict__ d_argmax_keys,
    uint64_t* __restrict__ d_partial_topk,
    int32_t topk) {
  static_assert(BM >= 1 && BM <= 4, "k_lm_head_w4a16_simt expects BM in [1,4]");
  constexpr int NTHR  = WARPS * 32;
  constexpr int R_CTA = WARPS * 16;
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const int rg   = static_cast<int>(blockIdx.x) * WARPS + wid;
  const int r0   = rg * 16 + grp;
  const int r8   = r0 + 8;
  const bool rg_valid = (rg * 16 < V);

  alignas(16) __shared__ __nv_bfloat16 s_x[BM][512];
  __shared__ uint64_t s_wbest[BM][WARPS];
  __shared__ uint64_t s_row_keys[R_CTA];

  const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const int q_base   = rg * n_k128;
  const int s_base   = rg * n_k256;
  const int K8       = K >> 3;
  const int b16_hi   = t4 >> 1;

  uint4 q0 = make_uint4(0u, 0u, 0u, 0u), q1 = make_uint4(0u, 0u, 0u, 0u);
  if (rg_valid && n_k128 > 0) {
    ld_global_ef_256b(q_tiles + static_cast<size_t>(q_base) * 1024ull + (lane << 5), q0, q1);
  }
  uint4 sfa_lane = (rg_valid && n_k256 > 0)
      ? load_scale_tile_k256<P6>(s_tiles, s_base, lane, bo4)
      : make_uint4(0u, 0u, 0u, 0u);

  GLIMMER_PDL_WAIT();

  float acc0[BM], acc8[BM];
  #pragma unroll
  for (int m = 0; m < BM; ++m) { acc0[m] = 0.0f; acc8[m] = 0.0f; }

  for (int k128_base = 0; k128_base < n_k128; k128_base += 4) {
    const int n_sub128   = min(4, n_k128 - k128_base);
    const int elem8_base = k128_base << 4;
    for (int idx = tid; idx < BM * 64; idx += NTHR) {
      const int m  = idx >> 6;
      const int c8 = idx & 63;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (m < m_cnt && (elem8_base + c8) < K8) {
        v = __ldg(reinterpret_cast<const uint4*>(
            x_bf16 + static_cast<size_t>(m_off + m) * K) + elem8_base + c8);
      }
      reinterpret_cast<uint4*>(s_x[m])[c8] = v;
    }
    __syncthreads();

    if (rg_valid) {
      #pragma unroll
      for (int sub = 0; sub < 4; ++sub) {
        if (sub >= n_sub128) break;
        const int k128 = k128_base + sub;
        const bool has_next = (k128 + 1 < n_k128);
        uint4 nq0 = make_uint4(0u, 0u, 0u, 0u), nq1 = make_uint4(0u, 0u, 0u, 0u);
        if (has_next) {
          ld_global_ef_256b(
              q_tiles + static_cast<size_t>(q_base + k128 + 1) * 1024ull + (lane << 5), nq0, nq1);
        }
        const uint32_t sc_r0_0 = __shfl_sync(0xFFFFFFFFu, (sub & 1) ? sfa_lane.z : sfa_lane.x, grp * 2 + 0);
        const uint32_t sc_r8_0 = __shfl_sync(0xFFFFFFFFu, (sub & 1) ? sfa_lane.z : sfa_lane.x, grp * 2 + 1);
        const uint32_t sc_r0_1 = __shfl_sync(0xFFFFFFFFu, (sub & 1) ? sfa_lane.w : sfa_lane.y, grp * 2 + 0);
        const uint32_t sc_r8_1 = __shfl_sync(0xFFFFFFFFu, (sub & 1) ? sfa_lane.w : sfa_lane.y, grp * 2 + 1);
        uint4 next_sfa = sfa_lane;
        if ((sub & 1) == 1 && has_next) {
          next_sfa = load_scale_tile_k256<P6>(s_tiles, s_base + ((k128 + 1) >> 1), lane, bo4);
        }
        const int sh_lo = b16_hi * 8;
        const int sh_hi = (b16_hi + 2) * 8;
        const float s0_a = ue4m3_to_f32(static_cast<uint8_t>(sc_r0_0 >> sh_lo));
        const float s8_a = ue4m3_to_f32(static_cast<uint8_t>(sc_r8_0 >> sh_lo));
        const float s0_b = ue4m3_to_f32(static_cast<uint8_t>(sc_r0_0 >> sh_hi));
        const float s8_b = ue4m3_to_f32(static_cast<uint8_t>(sc_r8_0 >> sh_hi));
        const float s0_c = ue4m3_to_f32(static_cast<uint8_t>(sc_r0_1 >> sh_lo));
        const float s8_c = ue4m3_to_f32(static_cast<uint8_t>(sc_r8_1 >> sh_lo));
        const float s0_d = ue4m3_to_f32(static_cast<uint8_t>(sc_r0_1 >> sh_hi));
        const float s8_d = ue4m3_to_f32(static_cast<uint8_t>(sc_r8_1 >> sh_hi));
        const int k_loc = sub * 128 + (t4 << 3);

        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          float2 xv[4];
          load8_bf16_f2(&s_x[m][k_loc + 0], xv);
          acc0[m] = fmaf(dot8_fp4_bf16(q0.x, xv), s0_a, acc0[m]);
          acc8[m] = fmaf(dot8_fp4_bf16(q0.y, xv), s8_a, acc8[m]);
          load8_bf16_f2(&s_x[m][k_loc + 32], xv);
          acc0[m] = fmaf(dot8_fp4_bf16(q0.z, xv), s0_b, acc0[m]);
          acc8[m] = fmaf(dot8_fp4_bf16(q0.w, xv), s8_b, acc8[m]);
          load8_bf16_f2(&s_x[m][k_loc + 64], xv);
          acc0[m] = fmaf(dot8_fp4_bf16(q1.x, xv), s0_c, acc0[m]);
          acc8[m] = fmaf(dot8_fp4_bf16(q1.y, xv), s8_c, acc8[m]);
          load8_bf16_f2(&s_x[m][k_loc + 96], xv);
          acc0[m] = fmaf(dot8_fp4_bf16(q1.z, xv), s0_d, acc0[m]);
          acc8[m] = fmaf(dot8_fp4_bf16(q1.w, xv), s8_d, acc8[m]);
        }
        q0 = nq0; q1 = nq1;
        if ((sub & 1) == 1) sfa_lane = next_sfa;
      }
    }
    if (k128_base + 4 < n_k128) __syncthreads();
  }

  const float full_scale = uniform_s2 * pre_tanh_scale;
  const uint32_t gid0 = (r0 < V) ? static_cast<uint32_t>(row_id_map ? __ldg(row_id_map + r0) : r0) : 0u;
  const uint32_t gid8 = (r8 < V) ? static_cast<uint32_t>(row_id_map ? __ldg(row_id_map + r8) : r8) : 0u;
  const bool do_topk = (d_partial_topk != nullptr && topk > 1);

  #pragma unroll
  for (int m = 0; m < BM; ++m) {
    float v0 = acc0[m];
    float v8 = acc8[m];
    v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 1);
    v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 2);
    v8 += __shfl_xor_sync(0xFFFFFFFFu, v8, 1);
    v8 += __shfl_xor_sync(0xFFFFFFFFu, v8, 2);

    uint64_t k0 = 0ull, k8 = 0ull;
    if (t4 == 0 && m < m_cnt && rg_valid) {
      if (r0 < V) {
        const float l0 = apply_softcap(v0 * full_scale, softcap);
        if (logits_f32) logits_f32[static_cast<size_t>(m_off + m) * V + r0] = l0;
        k0 = mk_argmax_key(l0, gid0);
      }
      if (r8 < V) {
        const float l8 = apply_softcap(v8 * full_scale, softcap);
        if (logits_f32) logits_f32[static_cast<size_t>(m_off + m) * V + r8] = l8;
        k8 = mk_argmax_key(l8, gid8);
      }
    }
    if (d_argmax_keys != nullptr) {
      const uint64_t wb = warp_reduce_max_u64((k8 > k0) ? k8 : k0);
      if (lane == 0) s_wbest[m][wid] = wb;
    }
    if (do_topk && m < m_cnt) {
      if (t4 == 0) {
        s_row_keys[wid * 16 + grp]     = k0;
        s_row_keys[wid * 16 + grp + 8] = k8;
      }
      __syncthreads();
      if (wid == 0) {
        // Exact per-CTA top-K extraction across all R_CTA=64 rows!
        uint64_t my0 = s_row_keys[lane];
        uint64_t my1 = s_row_keys[lane + 32];
        const int gx = static_cast<int>(gridDim.x);
        uint64_t* dst = d_partial_topk + (static_cast<size_t>(m_off + m) * gx + blockIdx.x) * topk;
        for (int k = 0; k < topk; ++k) {
          const uint64_t cand = (my1 > my0) ? my1 : my0;
          const uint64_t best = warp_reduce_max_u64(cand);
          if (lane == 0) dst[k] = best;
          if (my0 == best) my0 = 0ull;
          else if (my1 == best) my1 = 0ull;
        }
      }
      __syncthreads();
    }
  }

  if (d_argmax_keys != nullptr) {
    __syncthreads();
    if (tid < BM && tid < m_cnt) {
      uint64_t best = 0ull;
      #pragma unroll
      for (int w = 0; w < WARPS; ++w) {
        if (s_wbest[tid][w] > best) best = s_wbest[tid][w];
      }
      if (best > 0ull) {
        atomicMax(reinterpret_cast<unsigned long long*>(d_argmax_keys + m_off + tid),
                  static_cast<unsigned long long>(best));
      }
    }
  }
  GLIMMER_PDL_LAUNCH_DEPENDENTS();
}

// LM-Head W4A16 BF16 Tensor Core MMA (M >= 5, NT=1 for M<=8, NT=2 for M<=16+):
// fused softcap + lock-free single-pass atomicMax argmax + exact top-K + optional full FP32 logits!
template <int NT, int WARPS, bool P6>
__global__ __launch_bounds__(WARPS * 32, 4)
void k_lm_head_w4a16_bf16_mma(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    const int32_t* __restrict__ row_id_map,
    int32_t V, int32_t K, int32_t n_k128, int32_t n_k256,
    float uniform_s2, uint8_t p6_bo,
    const __nv_bfloat16* __restrict__ x_bf16, int32_t M,
    float pre_tanh_scale, float softcap,
    float* __restrict__ logits_f32,
    uint64_t* __restrict__ d_argmax_keys,
    uint64_t* __restrict__ d_partial_topk,
    int32_t topk) {
  constexpr int M_TILE = NT * 8;
  constexpr int NTHR   = WARPS * 32;
  constexpr int R_CTA  = WARPS * 16;
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const int rg   = static_cast<int>(blockIdx.x) * WARPS + wid;
  const int m0   = static_cast<int>(blockIdx.y) * M_TILE;
  if (m0 >= M) return;
  const int rem  = min(M_TILE, M - m0);
  const int r0   = rg * 16 + grp;
  const int r8   = r0 + 8;
  const bool rg_valid = (rg * 16 < V);

  alignas(16) __shared__ __half s_b[M_TILE][256];
  __shared__ uint64_t s_wbest[M_TILE][WARPS];
  __shared__ uint64_t s_row_keys[R_CTA];

  const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const int q_base   = rg * n_k128;
  const int s_base   = rg * n_k256;
  const int K8       = K >> 3;

  uint4 q0 = make_uint4(0u, 0u, 0u, 0u), q1 = make_uint4(0u, 0u, 0u, 0u);
  if (rg_valid && n_k128 > 0) {
    ld_global_ef_256b(q_tiles + static_cast<size_t>(q_base) * 1024ull + (lane << 5), q0, q1);
  }
  uint4 sfa_lane = (rg_valid && n_k256 > 0)
      ? load_scale_tile_k256<P6>(s_tiles, s_base, lane, bo4)
      : make_uint4(0u, 0u, 0u, 0u);

  GLIMMER_PDL_WAIT();

  float acc[NT][4];
  #pragma unroll
  for (int t = 0; t < NT; ++t) {
    acc[t][0] = 0.0f; acc[t][1] = 0.0f; acc[t][2] = 0.0f; acc[t][3] = 0.0f;
  }

  for (int k256 = 0; k256 < n_k256; ++k256) {
    const int k8_base = k256 << 5;
    for (int idx = tid; idx < M_TILE * 32; idx += NTHR) {
      const int tm = idx >> 5;
      const int c  = idx & 31;
      const int sw = c ^ (tm & 7);
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (tm < rem && (k8_base + c) < K8) {
        v = bf16x8_to_f16x8_clamped(__ldg(reinterpret_cast<const uint4*>(
            x_bf16 + static_cast<size_t>(m0 + tm) * K) + k8_base + c));
      }
      reinterpret_cast<uint4*>(s_b[tm])[sw] = v;
    }
    __syncthreads();

    if (rg_valid) {
      const int k128_0 = k256 << 1;
      const int k128_1 = k128_0 + 1;
      const bool has_1 = (k128_1 < n_k128);
      const bool has_next_k256 = (k256 + 1 < n_k256);

      uint4 q2 = make_uint4(0u, 0u, 0u, 0u), q3 = make_uint4(0u, 0u, 0u, 0u);
      if (has_1) {
        ld_global_ef_256b(
            q_tiles + static_cast<size_t>(q_base + k128_1) * 1024ull + (lane << 5), q2, q3);
      }

      const uint32_t s0_r0 = __shfl_sync(0xFFFFFFFFu, sfa_lane.x, grp * 2 + 0);
      const uint32_t s0_r8 = __shfl_sync(0xFFFFFFFFu, sfa_lane.x, grp * 2 + 1);
      const uint32_t s1_r0 = __shfl_sync(0xFFFFFFFFu, sfa_lane.y, grp * 2 + 0);
      const uint32_t s1_r8 = __shfl_sync(0xFFFFFFFFu, sfa_lane.y, grp * 2 + 1);
      const uint32_t s2_r0 = __shfl_sync(0xFFFFFFFFu, sfa_lane.z, grp * 2 + 0);
      const uint32_t s2_r8 = __shfl_sync(0xFFFFFFFFu, sfa_lane.z, grp * 2 + 1);
      const uint32_t s3_r0 = __shfl_sync(0xFFFFFFFFu, sfa_lane.w, grp * 2 + 0);
      const uint32_t s3_r8 = __shfl_sync(0xFFFFFFFFu, sfa_lane.w, grp * 2 + 1);

      w4a16_mma_k32_step<NT>(acc, q0.x, q0.y,
          static_cast<uint8_t>(s0_r0),       static_cast<uint8_t>(s0_r8),
          static_cast<uint8_t>(s0_r0 >> 8),  static_cast<uint8_t>(s0_r8 >> 8),
          s_b, 0, lane, grp, t4);
      w4a16_mma_k32_step<NT>(acc, q0.z, q0.w,
          static_cast<uint8_t>(s0_r0 >> 16), static_cast<uint8_t>(s0_r8 >> 16),
          static_cast<uint8_t>(s0_r0 >> 24), static_cast<uint8_t>(s0_r8 >> 24),
          s_b, 1, lane, grp, t4);
      w4a16_mma_k32_step<NT>(acc, q1.x, q1.y,
          static_cast<uint8_t>(s1_r0),       static_cast<uint8_t>(s1_r8),
          static_cast<uint8_t>(s1_r0 >> 8),  static_cast<uint8_t>(s1_r8 >> 8),
          s_b, 2, lane, grp, t4);
      w4a16_mma_k32_step<NT>(acc, q1.z, q1.w,
          static_cast<uint8_t>(s1_r0 >> 16), static_cast<uint8_t>(s1_r8 >> 16),
          static_cast<uint8_t>(s1_r0 >> 24), static_cast<uint8_t>(s1_r8 >> 24),
          s_b, 3, lane, grp, t4);

      uint4 nq0 = make_uint4(0u, 0u, 0u, 0u), nq1 = make_uint4(0u, 0u, 0u, 0u);
      uint4 next_sfa = make_uint4(0u, 0u, 0u, 0u);
      if (has_next_k256) {
        ld_global_ef_256b(
            q_tiles + static_cast<size_t>(q_base + (k256 + 1) * 2) * 1024ull + (lane << 5),
            nq0, nq1);
        next_sfa = load_scale_tile_k256<P6>(s_tiles, s_base + k256 + 1, lane, bo4);
      }

      if (has_1) {
        w4a16_mma_k32_step<NT>(acc, q2.x, q2.y,
            static_cast<uint8_t>(s2_r0),       static_cast<uint8_t>(s2_r8),
            static_cast<uint8_t>(s2_r0 >> 8),  static_cast<uint8_t>(s2_r8 >> 8),
            s_b, 4, lane, grp, t4);
        w4a16_mma_k32_step<NT>(acc, q2.z, q2.w,
            static_cast<uint8_t>(s2_r0 >> 16), static_cast<uint8_t>(s2_r8 >> 16),
            static_cast<uint8_t>(s2_r0 >> 24), static_cast<uint8_t>(s2_r8 >> 24),
            s_b, 5, lane, grp, t4);
        w4a16_mma_k32_step<NT>(acc, q3.x, q3.y,
            static_cast<uint8_t>(s3_r0),       static_cast<uint8_t>(s3_r8),
            static_cast<uint8_t>(s3_r0 >> 8),  static_cast<uint8_t>(s3_r8 >> 8),
            s_b, 6, lane, grp, t4);
        w4a16_mma_k32_step<NT>(acc, q3.z, q3.w,
            static_cast<uint8_t>(s3_r0 >> 16), static_cast<uint8_t>(s3_r8 >> 16),
            static_cast<uint8_t>(s3_r0 >> 24), static_cast<uint8_t>(s3_r8 >> 24),
            s_b, 7, lane, grp, t4);
      }

      q0 = nq0; q1 = nq1; sfa_lane = next_sfa;
    }
    if (k256 + 1 < n_k256) __syncthreads();
  }

  const float full_scale = uniform_s2 * pre_tanh_scale;
  const uint32_t gid0 = (r0 < V) ? static_cast<uint32_t>(row_id_map ? __ldg(row_id_map + r0) : r0) : 0u;
  const uint32_t gid8 = (r8 < V) ? static_cast<uint32_t>(row_id_map ? __ldg(row_id_map + r8) : r8) : 0u;
  const bool do_argmax = (d_argmax_keys != nullptr);
  const bool do_topk   = (d_partial_topk != nullptr && topk > 1);

  if (do_argmax && lane < M_TILE) s_wbest[lane][wid] = 0ull;
  __syncwarp();

  #pragma unroll
  for (int t = 0; t < NT; ++t) {
    const int tok0 = (t << 3) + (t4 << 1);
    const int tok1 = tok0 + 1;

    uint64_t k0_r0 = 0ull, k0_r8 = 0ull;
    uint64_t k1_r0 = 0ull, k1_r8 = 0ull;
    if (rg_valid) {
      if (tok0 < rem) {
        if (r0 < V) {
          const float l0 = apply_softcap(acc[t][0] * full_scale, softcap);
          if (logits_f32) logits_f32[static_cast<size_t>(m0 + tok0) * V + r0] = l0;
          k0_r0 = mk_argmax_key(l0, gid0);
        }
        if (r8 < V) {
          const float l8 = apply_softcap(acc[t][2] * full_scale, softcap);
          if (logits_f32) logits_f32[static_cast<size_t>(m0 + tok0) * V + r8] = l8;
          k0_r8 = mk_argmax_key(l8, gid8);
        }
      }
      if (tok1 < rem) {
        if (r0 < V) {
          const float l0 = apply_softcap(acc[t][1] * full_scale, softcap);
          if (logits_f32) logits_f32[static_cast<size_t>(m0 + tok1) * V + r0] = l0;
          k1_r0 = mk_argmax_key(l0, gid0);
        }
        if (r8 < V) {
          const float l8 = apply_softcap(acc[t][3] * full_scale, softcap);
          if (logits_f32) logits_f32[static_cast<size_t>(m0 + tok1) * V + r8] = l8;
          k1_r8 = mk_argmax_key(l8, gid8);
        }
      }
    }

    if (do_argmax) {
      uint64_t k_t0 = (k0_r8 > k0_r0) ? k0_r8 : k0_r0;
      uint64_t k_t1 = (k1_r8 > k1_r0) ? k1_r8 : k1_r0;
      #pragma unroll
      for (int off = 4; off <= 16; off <<= 1) {
        const uint64_t o0 = __shfl_xor_sync(0xFFFFFFFFu, k_t0, off);
        const uint64_t o1 = __shfl_xor_sync(0xFFFFFFFFu, k_t1, off);
        if (o0 > k_t0) k_t0 = o0;
        if (o1 > k_t1) k_t1 = o1;
      }
      if (grp == 0) {
        s_wbest[tok0][wid] = k_t0;
        s_wbest[tok1][wid] = k_t1;
      }
    }

    if (do_topk) {
      const int gx = static_cast<int>(gridDim.x);
      for (int sub_t = 0; sub_t < 8; ++sub_t) {
        const int tm = (t << 3) + sub_t;
        if (tm >= rem) break;
        const int owner_t4 = sub_t >> 1;
        const bool is_odd  = (sub_t & 1) != 0;
        if (t4 == owner_t4) {
          s_row_keys[wid * 16 + grp]     = is_odd ? k1_r0 : k0_r0;
          s_row_keys[wid * 16 + grp + 8] = is_odd ? k1_r8 : k0_r8;
        }
        __syncthreads();
        if (wid == 0) {
          uint64_t my0 = s_row_keys[lane];
          uint64_t my1 = s_row_keys[lane + 32];
          uint64_t* dst = d_partial_topk + (static_cast<size_t>(m0 + tm) * gx + blockIdx.x) * topk;
          for (int k = 0; k < topk; ++k) {
            const uint64_t cand = (my1 > my0) ? my1 : my0;
            const uint64_t best = warp_reduce_max_u64(cand);
            if (lane == 0) dst[k] = best;
            if (my0 == best) my0 = 0ull;
            else if (my1 == best) my1 = 0ull;
          }
        }
        __syncthreads();
      }
    }
  }

  if (do_argmax) {
    __syncthreads();
    if (tid < rem) {
      uint64_t best = 0ull;
      #pragma unroll
      for (int w = 0; w < WARPS; ++w) {
        if (s_wbest[tid][w] > best) best = s_wbest[tid][w];
      }
      if (best > 0ull) {
        atomicMax(reinterpret_cast<unsigned long long*>(d_argmax_keys + m0 + tid),
                  static_cast<unsigned long long>(best));
      }
    }
  }
  GLIMMER_PDL_LAUNCH_DEPENDENTS();
}

__device__ __forceinline__ void lm_ldmatrix_x4_b16(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
#else
  (void)smem_ptr;
  r0 = r1 = r2 = r3 = 0u;
#endif
}

template <int NT>
__device__ __forceinline__ void w4a16_mma_k32_step_k64_ldm(
    float (&acc)[NT][4],
    uint32_t q_r0, uint32_t q_r8,
    uint8_t sc_r0_0, uint8_t sc_r8_0,
    uint8_t sc_r0_1, uint8_t sc_r8_1,
    const __half (&s_b)[NT * 8][64],
    int k32_in_64, int lane, int t4) {
  static_assert((NT % 2) == 0, "NT must be even for ldmatrix.x4");
  const int base = lane & ~3;
  const int sh   = t4 << 3;
  const int lm_r = lane & 7;
  const int lm_m = lane >> 3;
  auto do_k16 = [&](int sub_k, int w_off, uint8_t s0, uint8_t s8) {
    const uint32_t w0_lo = __shfl_sync(0xFFFFFFFFu, q_r0, base + w_off + 0);
    const uint32_t w0_hi = __shfl_sync(0xFFFFFFFFu, q_r0, base + w_off + 1);
    const uint32_t w8_lo = __shfl_sync(0xFFFFFFFFu, q_r8, base + w_off + 0);
    const uint32_t w8_hi = __shfl_sync(0xFFFFFFFFu, q_r8, base + w_off + 1);
    const __half2 sc08 = fp8x2_e4m3_to_h2(
        static_cast<uint16_t>(s0) | (static_cast<uint16_t>(s8) << 8));
    const __half2 sc0_h2 = __low2half2(sc08);
    const __half2 sc8_h2 = __high2half2(sc08);
    const uint32_t a0 = fp4x2_scaled_to_f16x2_bits(static_cast<uint8_t>(w0_lo >> sh), sc0_h2);
    const uint32_t a1 = fp4x2_scaled_to_f16x2_bits(static_cast<uint8_t>(w8_lo >> sh), sc8_h2);
    const uint32_t a2 = fp4x2_scaled_to_f16x2_bits(static_cast<uint8_t>(w0_hi >> sh), sc0_h2);
    const uint32_t a3 = fp4x2_scaled_to_f16x2_bits(static_cast<uint8_t>(w8_hi >> sh), sc8_h2);
    const int col_sw = (((k32_in_64 << 2) + (sub_k << 1)) + (lm_m & 1)) ^ lm_r;
    #pragma unroll
    for (int t = 0; t < NT; t += 2) {
      const int tok = ((t + (lm_m >> 1)) << 3) + lm_r;
      uint32_t b00, b01, b10, b11;
      lm_ldmatrix_x4_b16(b00, b01, b10, b11, &s_b[tok][col_sw << 3]);
      mma_m16n8k16_f16(acc[t + 0][0], acc[t + 0][1], acc[t + 0][2], acc[t + 0][3],
                       a0, a1, a2, a3, b00, b01);
      mma_m16n8k16_f16(acc[t + 1][0], acc[t + 1][1], acc[t + 1][2], acc[t + 1][3],
                       a0, a1, a2, a3, b10, b11);
    }
  };
  do_k16(0, 0, sc_r0_0, sc_r8_0);
  do_k16(1, 2, sc_r0_1, sc_r8_1);
}

// Wide LM-Head W4A16 BF16 Tensor Core MMA (M > 16):
//   - Grid order dim3(n_mblk, gx_wide) keeps concurrent M-blocks on the same N-tile hot in L2
//   - Cached L2 weight loads (no L2::evict_first) + double-buffered K=64 SMEM + ldmatrix.x4
//   - Exact same FP4->FP16 & mma.m16n8k16.f16 K-reduction order (0.0 bit-exact vs NT=2 path!)
template <int NT, int WARPS, bool P6>
__global__ __launch_bounds__(WARPS * 32, 1)
void k_lm_head_w4a16_bf16_mma_wide(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    const int32_t* __restrict__ row_id_map,
    int32_t V, int32_t K, int32_t n_k128, int32_t n_k256,
    float uniform_s2, uint8_t p6_bo,
    const __nv_bfloat16* __restrict__ x_bf16, int32_t M,
    float pre_tanh_scale, float softcap,
    float* __restrict__ logits_f32,
    uint64_t* __restrict__ d_argmax_keys,
    uint64_t* __restrict__ d_partial_topk,
    int32_t topk) {
  constexpr int M_TILE = NT * 8;
  constexpr int NTHR   = WARPS * 32;
  constexpr int X_PASS = (M_TILE * 8) / NTHR;
  static_assert((M_TILE * 8) % NTHR == 0 && (NT % 2) == 0 && (WARPS % 2) == 0,
                "invalid wide LM-head tile configuration");
  const int tid    = static_cast<int>(threadIdx.x);
  const int wid    = tid >> 5;
  const int lane   = tid & 31;
  const int grp    = lane >> 2;
  const int t4     = lane & 3;
  const int gx_idx = static_cast<int>(blockIdx.y);
  const int rg     = gx_idx * WARPS + wid;
  const int m0     = static_cast<int>(blockIdx.x) * M_TILE;
  if (m0 >= M) return;
  const int rem = min(M_TILE, M - m0);
  const int r0  = rg * 16 + grp;
  const int r8  = r0 + 8;
  const bool rg_valid = (rg * 16 < V);

  alignas(16) __shared__ __half s_b[2][M_TILE][64];
  __shared__ uint64_t s_wbest[M_TILE][WARPS];
  __shared__ uint64_t s_row_keys[WARPS * 16];

  const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const int q_base   = rg * n_k128;
  const int s_base   = rg * n_k256;
  const int K8       = K >> 3;

  auto prefetch_x = [&](int k8_base, uint4 (&xv)[X_PASS]) {
    #pragma unroll
    for (int p = 0; p < X_PASS; ++p) {
      const int idx = p * NTHR + tid;
      const int tm  = idx >> 3;
      const int c   = idx & 7;
      xv[p] = (tm < rem && (k8_base + c) < K8)
          ? __ldg(reinterpret_cast<const uint4*>(
                x_bf16 + static_cast<size_t>(m0 + tm) * K) + k8_base + c)
          : make_uint4(0u, 0u, 0u, 0u);
    }
  };
  auto commit_x = [&](int st, const uint4 (&xv)[X_PASS]) {
    #pragma unroll
    for (int p = 0; p < X_PASS; ++p) {
      const int idx = p * NTHR + tid;
      const int tm  = idx >> 3;
      const int c   = idx & 7;
      const int sw  = c ^ (tm & 7);
      reinterpret_cast<uint4*>(s_b[st][tm])[sw] = bf16x8_to_f16x8_clamped(xv[p]);
    }
  };

  uint4 q0 = make_uint4(0u, 0u, 0u, 0u), q1 = make_uint4(0u, 0u, 0u, 0u);
  if (rg_valid && n_k128 > 0) {
    ld_global_ca_256b(q_tiles + static_cast<size_t>(q_base) * 1024ull + (lane << 5), q0, q1);
  }
  uint4 sfa_lane = (rg_valid && n_k256 > 0)
      ? load_scale_tile_k256_ca<P6>(s_tiles, s_base, lane, bo4)
      : make_uint4(0u, 0u, 0u, 0u);

  GLIMMER_PDL_WAIT();

  if (n_k256 > 0) {
    uint4 xv0[X_PASS];
    prefetch_x(0, xv0);
    commit_x(0, xv0);
  }
  __syncthreads();

  float acc[NT][4];
  #pragma unroll
  for (int t = 0; t < NT; ++t) {
    acc[t][0] = 0.0f; acc[t][1] = 0.0f; acc[t][2] = 0.0f; acc[t][3] = 0.0f;
  }

  for (int k256 = 0; k256 < n_k256; ++k256) {
    const int k8_base = k256 << 5;
    const int k128_1  = (k256 << 1) + 1;
    const bool has_1  = (k128_1 < n_k128);
    const bool has_next_k256 = (k256 + 1 < n_k256);

    const uint32_t s0_r0 = __shfl_sync(0xFFFFFFFFu, sfa_lane.x, grp * 2 + 0);
    const uint32_t s0_r8 = __shfl_sync(0xFFFFFFFFu, sfa_lane.x, grp * 2 + 1);
    const uint32_t s1_r0 = __shfl_sync(0xFFFFFFFFu, sfa_lane.y, grp * 2 + 0);
    const uint32_t s1_r8 = __shfl_sync(0xFFFFFFFFu, sfa_lane.y, grp * 2 + 1);
    const uint32_t s2_r0 = __shfl_sync(0xFFFFFFFFu, sfa_lane.z, grp * 2 + 0);
    const uint32_t s2_r8 = __shfl_sync(0xFFFFFFFFu, sfa_lane.z, grp * 2 + 1);
    const uint32_t s3_r0 = __shfl_sync(0xFFFFFFFFu, sfa_lane.w, grp * 2 + 0);
    const uint32_t s3_r8 = __shfl_sync(0xFFFFFFFFu, sfa_lane.w, grp * 2 + 1);

    uint4 xv[X_PASS];
    // K64 #0
    prefetch_x(k8_base + 8, xv);
    uint4 q2 = make_uint4(0u, 0u, 0u, 0u), q3 = make_uint4(0u, 0u, 0u, 0u);
    if (rg_valid && has_1) {
      ld_global_ca_256b(
          q_tiles + static_cast<size_t>(q_base + k128_1) * 1024ull + (lane << 5), q2, q3);
    }
    if (rg_valid) {
      w4a16_mma_k32_step_k64_ldm<NT>(acc, q0.x, q0.y,
          static_cast<uint8_t>(s0_r0),       static_cast<uint8_t>(s0_r8),
          static_cast<uint8_t>(s0_r0 >> 8),  static_cast<uint8_t>(s0_r8 >> 8),
          s_b[0], 0, lane, t4);
      w4a16_mma_k32_step_k64_ldm<NT>(acc, q0.z, q0.w,
          static_cast<uint8_t>(s0_r0 >> 16), static_cast<uint8_t>(s0_r8 >> 16),
          static_cast<uint8_t>(s0_r0 >> 24), static_cast<uint8_t>(s0_r8 >> 24),
          s_b[0], 1, lane, t4);
    }
    commit_x(1, xv);
    __syncthreads();

    // K64 #1
    prefetch_x(k8_base + 16, xv);
    if (rg_valid) {
      w4a16_mma_k32_step_k64_ldm<NT>(acc, q1.x, q1.y,
          static_cast<uint8_t>(s1_r0),       static_cast<uint8_t>(s1_r8),
          static_cast<uint8_t>(s1_r0 >> 8),  static_cast<uint8_t>(s1_r8 >> 8),
          s_b[1], 0, lane, t4);
      w4a16_mma_k32_step_k64_ldm<NT>(acc, q1.z, q1.w,
          static_cast<uint8_t>(s1_r0 >> 16), static_cast<uint8_t>(s1_r8 >> 16),
          static_cast<uint8_t>(s1_r0 >> 24), static_cast<uint8_t>(s1_r8 >> 24),
          s_b[1], 1, lane, t4);
    }
    commit_x(0, xv);
    __syncthreads();

    // K64 #2
    prefetch_x(k8_base + 24, xv);
    uint4 nq0 = make_uint4(0u, 0u, 0u, 0u), nq1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 next_sfa = make_uint4(0u, 0u, 0u, 0u);
    if (rg_valid && has_next_k256) {
      ld_global_ca_256b(
          q_tiles + static_cast<size_t>(q_base + (k256 + 1) * 2) * 1024ull + (lane << 5),
          nq0, nq1);
      next_sfa = load_scale_tile_k256_ca<P6>(s_tiles, s_base + k256 + 1, lane, bo4);
    }
    if (rg_valid && has_1) {
      w4a16_mma_k32_step_k64_ldm<NT>(acc, q2.x, q2.y,
          static_cast<uint8_t>(s2_r0),       static_cast<uint8_t>(s2_r8),
          static_cast<uint8_t>(s2_r0 >> 8),  static_cast<uint8_t>(s2_r8 >> 8),
          s_b[0], 0, lane, t4);
      w4a16_mma_k32_step_k64_ldm<NT>(acc, q2.z, q2.w,
          static_cast<uint8_t>(s2_r0 >> 16), static_cast<uint8_t>(s2_r8 >> 16),
          static_cast<uint8_t>(s2_r0 >> 24), static_cast<uint8_t>(s2_r8 >> 24),
          s_b[0], 1, lane, t4);
    }
    commit_x(1, xv);
    __syncthreads();

    // K64 #3
    if (has_next_k256) prefetch_x((k256 + 1) << 5, xv);
    if (rg_valid && has_1) {
      w4a16_mma_k32_step_k64_ldm<NT>(acc, q3.x, q3.y,
          static_cast<uint8_t>(s3_r0),       static_cast<uint8_t>(s3_r8),
          static_cast<uint8_t>(s3_r0 >> 8),  static_cast<uint8_t>(s3_r8 >> 8),
          s_b[1], 0, lane, t4);
      w4a16_mma_k32_step_k64_ldm<NT>(acc, q3.z, q3.w,
          static_cast<uint8_t>(s3_r0 >> 16), static_cast<uint8_t>(s3_r8 >> 16),
          static_cast<uint8_t>(s3_r0 >> 24), static_cast<uint8_t>(s3_r8 >> 24),
          s_b[1], 1, lane, t4);
    }
    if (has_next_k256) {
      commit_x(0, xv);
      __syncthreads();
    }
    q0 = nq0; q1 = nq1; sfa_lane = next_sfa;
  }

  const float full_scale = uniform_s2 * pre_tanh_scale;
  const uint32_t gid0 = (r0 < V) ? static_cast<uint32_t>(row_id_map ? __ldg(row_id_map + r0) : r0) : 0u;
  const uint32_t gid8 = (r8 < V) ? static_cast<uint32_t>(row_id_map ? __ldg(row_id_map + r8) : r8) : 0u;
  const bool do_argmax = (d_argmax_keys != nullptr);
  const bool do_topk   = (d_partial_topk != nullptr && topk > 1);

  if (do_argmax) {
    for (int i = lane; i < M_TILE; i += 32) s_wbest[i][wid] = 0ull;
  }
  __syncwarp();

  #pragma unroll
  for (int t = 0; t < NT; ++t) {
    const int tok0 = (t << 3) + (t4 << 1);
    const int tok1 = tok0 + 1;
    uint64_t k0_r0 = 0ull, k0_r8 = 0ull;
    uint64_t k1_r0 = 0ull, k1_r8 = 0ull;
    if (rg_valid) {
      if (tok0 < rem) {
        if (r0 < V) {
          const float l0 = apply_softcap(acc[t][0] * full_scale, softcap);
          if (logits_f32) logits_f32[static_cast<size_t>(m0 + tok0) * V + r0] = l0;
          k0_r0 = mk_argmax_key(l0, gid0);
        }
        if (r8 < V) {
          const float l8 = apply_softcap(acc[t][2] * full_scale, softcap);
          if (logits_f32) logits_f32[static_cast<size_t>(m0 + tok0) * V + r8] = l8;
          k0_r8 = mk_argmax_key(l8, gid8);
        }
      }
      if (tok1 < rem) {
        if (r0 < V) {
          const float l0 = apply_softcap(acc[t][1] * full_scale, softcap);
          if (logits_f32) logits_f32[static_cast<size_t>(m0 + tok1) * V + r0] = l0;
          k1_r0 = mk_argmax_key(l0, gid0);
        }
        if (r8 < V) {
          const float l8 = apply_softcap(acc[t][3] * full_scale, softcap);
          if (logits_f32) logits_f32[static_cast<size_t>(m0 + tok1) * V + r8] = l8;
          k1_r8 = mk_argmax_key(l8, gid8);
        }
      }
    }

    if (do_argmax) {
      uint64_t k_t0 = (k0_r8 > k0_r0) ? k0_r8 : k0_r0;
      uint64_t k_t1 = (k1_r8 > k1_r0) ? k1_r8 : k1_r0;
      #pragma unroll
      for (int off = 4; off <= 16; off <<= 1) {
        const uint64_t o0 = __shfl_xor_sync(0xFFFFFFFFu, k_t0, off);
        const uint64_t o1 = __shfl_xor_sync(0xFFFFFFFFu, k_t1, off);
        if (o0 > k_t0) k_t0 = o0;
        if (o1 > k_t1) k_t1 = o1;
      }
      if (grp == 0) {
        s_wbest[tok0][wid] = k_t0;
        s_wbest[tok1][wid] = k_t1;
      }
    }

    if (do_topk) {
      const int gx_cnt = static_cast<int>(gridDim.y);
      for (int sub_t = 0; sub_t < 8; ++sub_t) {
        const int tm = (t << 3) + sub_t;
        if (tm >= rem) break;
        const int owner_t4 = sub_t >> 1;
        const bool is_odd  = (sub_t & 1) != 0;
        if (t4 == owner_t4) {
          s_row_keys[wid * 16 + grp]     = is_odd ? k1_r0 : k0_r0;
          s_row_keys[wid * 16 + grp + 8] = is_odd ? k1_r8 : k0_r8;
        }
        __syncthreads();
        if (wid == 0) {
          uint64_t* dst = d_partial_topk + (static_cast<size_t>(m0 + tm) * gx_cnt + gx_idx) * topk;
          uint64_t vals[WARPS / 2];
          #pragma unroll
          for (int p = 0; p < WARPS / 2; ++p) vals[p] = s_row_keys[lane + p * 32];
          for (int k = 0; k < topk; ++k) {
            uint64_t cand = vals[0];
            #pragma unroll
            for (int p = 1; p < WARPS / 2; ++p) {
              if (vals[p] > cand) cand = vals[p];
            }
            const uint64_t best = warp_reduce_max_u64(cand);
            if (lane == 0) dst[k] = best;
            bool cleared = false;
            #pragma unroll
            for (int p = 0; p < WARPS / 2; ++p) {
              if (!cleared && vals[p] == best) { vals[p] = 0ull; cleared = true; }
            }
          }
        }
        __syncthreads();
      }
    }
  }

  if (do_argmax) {
    __syncthreads();
    for (int i = tid; i < rem; i += NTHR) {
      uint64_t best = 0ull;
      #pragma unroll
      for (int w = 0; w < WARPS; ++w) {
        if (s_wbest[i][w] > best) best = s_wbest[i][w];
      }
      if (best > 0ull) {
        atomicMax(reinterpret_cast<unsigned long long*>(d_argmax_keys + m0 + i),
                  static_cast<unsigned long long>(best));
      }
    }
  }
  GLIMMER_PDL_LAUNCH_DEPENDENTS();
}

// Fast top-K merge kernel (1 CTA per token, scans N_cands partial monotonic uint64 keys)
__global__ __launch_bounds__(256)
void k_lm_head_merge_topk(
    const uint64_t* __restrict__ partial_keys,  // [M, n_cands]
    int32_t M, int32_t n_cands, int32_t topk,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_vals) {
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M) return;
  const int tid = static_cast<int>(threadIdx.x);
  const uint64_t* row = partial_keys + static_cast<size_t>(m) * n_cands;

  __shared__ uint64_t s_best[8];
  __shared__ uint64_t s_prev_cut;
  if (tid == 0) s_prev_cut = 0xFFFFFFFFFFFFFFFFull;
  __syncthreads();

  for (int k = 0; k < topk; ++k) {
    const uint64_t cut = s_prev_cut;
    uint64_t best = 0ull;
    for (int i = tid; i < n_cands; i += 256) {
      const uint64_t v = row[i];
      if (v > best && v < cut) best = v;
    }
    best = warp_reduce_max_u64(best);
    if ((tid & 31) == 0) s_best[tid >> 5] = best;
    __syncthreads();
    if (tid == 0) {
      uint64_t gbest = 0ull;
      for (int w = 0; w < 8; ++w) if (s_best[w] > gbest) gbest = s_best[w];
      s_prev_cut = gbest;
      float val = 0.0f;
      int32_t id = 0;
      if (gbest > 0ull) unpack_argmax_key(gbest, val, id);
      if (topk_ids)  topk_ids[static_cast<size_t>(m) * topk + k]  = id;
      if (topk_vals) topk_vals[static_cast<size_t>(m) * topk + k] = val;
    }
    __syncthreads();
  }
}

}  // namespace detail

