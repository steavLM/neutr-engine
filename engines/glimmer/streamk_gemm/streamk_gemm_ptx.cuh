// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/glimmer/strata_glimmer_streamk_gemm.cuh (inside namespace glimmer_streamk).
// =============================================================================
// Constants
// =============================================================================

static constexpr int32_t  kStreamKBN                = 64;     // 4 N-partitioned consumer warps x 16 rows
static constexpr int32_t  kStreamKBK                = 128;    // Canonical K-atom (8 x NVFP4-16 blocks)
static constexpr int32_t  kStreamKWarps             = 6;      // 4 MMA consumers + 1 TMA producer + 1 epilogue
static constexpr int32_t  kStreamKThreads           = 192;    // __launch_bounds__(192, 1)
static constexpr int32_t  kStreamKStages            = 3;      // 3-stage async TMA pipeline
static constexpr size_t   kMaxOptInSmemBytes        = 101376; // 99 KiB strict ceiling
static constexpr uint64_t kL2EvictFirstHint         = 0x12F0000000000000ull;
static constexpr size_t   kL2PersistCap5090Bytes      = 48ULL << 20;  // <= 48 MiB on 96 MiB L2 RTX 5090
static constexpr size_t   kL2PersistCapGb10Bytes      = 12ULL << 20;  // <= 12 MiB on 24 MiB L2 GB10
static constexpr size_t   kL2SmallL2SplitKPinCapBytes = 512ULL << 10; // <= 512 KiB M=1 Split-K ring pin on <= 32 MiB L2
static constexpr size_t   kCompactDf2SnapshotBytes    = 3040870ULL;   // ~2.9 MiB compact DF2 snapshot
static constexpr int32_t  kEpiStrideF32               = 68;           // 64 + 4 pad -> 0-way bank conflicts!
static constexpr float    kW4A16Power2Restore         = 256.0f;       // Restores exact 2^-8 lop3 scale (0 ULP)

// Opt-in toggle for 2-stage M=1 Stream-K on DGX Spark GB10 (sm_121a):
// enables 2 CTAs/SM (49,760 B W4A16-P6 / 47,968-48,992 B W4A4 x2 <= 101,376 B).
inline bool gb10_sk_s2_enabled() noexcept {
  static const bool enabled = []() {
    const char* ev = std::getenv("NEUTR_GB10_SK_S2");
    return (ev != nullptr && std::atoi(ev) != 0);
  }();
  return enabled;
}

// RTX 5090 (sm_120a, >64 SMs) BN=32 QKVGate balanced wave toggle (default 0; 1=1 CTA/SM, 2=2 CTAs/SM).
inline int32_t sm120_qkv_bal_mode() noexcept {
  static const int32_t mode = []() -> int32_t {
    const char* ev = std::getenv("NEUTR_5090_QKV_BAL");
    if (ev == nullptr || ev[0] == '\0') return 0;
    const int v = std::atoi(ev);
    if (v <= 0) return 0;
    return (v >= 2) ? 2 : 1;
  }();
  return mode;
}

// RTX 5090 (sm_120a, >64 SMs) BN=32 MAX_K=20480 Down wave-tail optimizer (default 1; 0=kill-switch).
inline bool sm120_down_fine_enabled() noexcept {
  static const bool enabled = []() {
    const char* ev = std::getenv("NEUTR_5090_DOWN_FINE");
    return !(ev != nullptr && ev[0] == '0' && ev[1] == '\0');
  }();
  return enabled;
}

// =============================================================================
// Low-Level Blackwell sm_120a / sm_121a PTX Primitives
// =============================================================================
namespace ptx {

__device__ __forceinline__ void mbarrier_init(uint64_t* bar, uint32_t count) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(count) : "memory");
#else
  (void)bar; (void)count;
#endif
}

// Order generic-proxy mbarrier.init writes before TMA async-proxy cp.async.bulk reads
__device__ __forceinline__ void fence_proxy_async_shared_cta() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void mbarrier_arrive(uint64_t* bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(a) : "memory");
#else
  (void)bar;
#endif
}

__device__ __forceinline__ void cp_async_ca_16_z(void* dst_smem, const void* src_gmem, int src_bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
  asm volatile("cp.async.ca.shared.global.L2::256B [%0], [%1], 16, %2;\n"
               :: "r"(d), "l"(src_gmem), "r"(src_bytes) : "memory");
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(d), "l"(src_gmem), "r"(src_bytes) : "memory");
#else
  (void)dst_smem; (void)src_gmem; (void)src_bytes;
#endif
}

__device__ __forceinline__ void cp_async_ca_8_z(void* dst_smem, const void* src_gmem, int src_bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
  asm volatile("cp.async.ca.shared.global.L2::256B [%0], [%1], 8, %2;\n"
               :: "r"(d), "l"(src_gmem), "r"(src_bytes) : "memory");
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
               :: "r"(d), "l"(src_gmem), "r"(src_bytes) : "memory");
#else
  (void)dst_smem; (void)src_gmem; (void)src_bytes;
#endif
}

__device__ __forceinline__ void cp_async_mbarrier_arrive(uint64_t* bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(a) : "memory");
#else
  (void)bar;
#endif
}

__device__ __forceinline__ void mbarrier_expect_tx(uint64_t* bar, uint32_t tx_bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
               :: "r"(a), "r"(tx_bytes) : "memory");
#else
  (void)bar; (void)tx_bytes;
#endif
}

__device__ __forceinline__ void mbarrier_wait_parity(uint64_t* bar, uint32_t parity) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
  asm volatile(
      "{\n.reg .pred P;\nLAB_SK_WAIT_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1;\n"
      "@!P bra LAB_SK_WAIT_%=;\n}\n"
      :: "r"(a), "r"(parity) : "memory");
#else
  (void)bar; (void)parity;
#endif
}

// 1D Bulk TMA with .L2::evict_first cache hint (default streaming weights / LM-Head)
__device__ __forceinline__ void tma1d_weight_ef(
    void* dst_smem, const void* src_gmem, uint32_t bytes, uint64_t* bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
  const uint32_t b = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
  asm volatile(
      "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1], %2, [%3], %4;\n"
      :: "r"(d), "l"(src_gmem), "r"(bytes), "r"(b), "l"(kL2EvictFirstHint) : "memory");
#else
  (void)dst_smem; (void)src_gmem; (void)bytes; (void)bar;
#endif
}

// 1D Bulk TMA with normal L2 residency (carve-out for TP next-shard L2 prefetch)
__device__ __forceinline__ void tma1d_weight_normal(
    void* dst_smem, const void* src_gmem, uint32_t bytes, uint64_t* bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
  const uint32_t b = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
  asm volatile(
      "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
      "[%0], [%1], %2, [%3];\n"
      :: "r"(d), "l"(src_gmem), "r"(bytes), "r"(b) : "memory");
#else
  (void)dst_smem; (void)src_gmem; (void)bytes; (void)bar;
#endif
}

template <bool L2_NORMAL>
__device__ __forceinline__ void tma1d_weight_load(
    void* dst_smem, const void* src_gmem, uint32_t bytes, uint64_t* bar) {
  if constexpr (L2_NORMAL) tma1d_weight_normal(dst_smem, src_gmem, bytes, bar);
  else                     tma1d_weight_ef(dst_smem, src_gmem, bytes, bar);
}

__device__ __forceinline__ uint64_t l2_evict_first_policy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  uint64_t pol = 0ull;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  return pol;
#else
  return kL2EvictFirstHint;
#endif
}

__device__ __forceinline__ uint4 ld_ef_v4(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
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

__device__ __forceinline__ uint32_t ld_ef_u32(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  const uint64_t pol = l2_evict_first_policy();
  uint32_t v;
  asm("ld.global.nc.L1::evict_first.L2::256B.L2::cache_hint.u32 %0, [%1], %2;"
      : "=r"(v) : "l"(p), "l"(pol));
  return v;
#else
  return __ldg(reinterpret_cast<const uint32_t*>(p));
#endif
}

__device__ __forceinline__ void ld_ef_256b_v8(const void* p, uint4& a, uint4& b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  asm("ld.global.nc.L1::evict_first.L2::evict_first.L2::256B.v8.b32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
      : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w),
        "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
      : "l"(p));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  const uint8_t* bp = reinterpret_cast<const uint8_t*>(p);
  a = ld_ef_v4(bp);
  b = ld_ef_v4(bp + 16);
#else
  const uint4* u = reinterpret_cast<const uint4*>(p);
  a = __ldg(u);
  b = __ldg(u + 1);
#endif
}

template <bool L2_NORMAL>
__device__ __forceinline__ void ld_weight_256b(const void* p, uint4& a, uint4& b) {
  if constexpr (L2_NORMAL) {
    const uint4* u = reinterpret_cast<const uint4*>(p);
    a = __ldg(u);
    b = __ldg(u + 1);
  } else {
    ld_ef_256b_v8(p, a, b);
  }
}

template <bool P6, bool L2_NORMAL>
__device__ __forceinline__ uint4 unpack_scale_tile_gmem(
    const uint8_t* __restrict__ s_gmem, int lane, uint32_t bo4) {
  if constexpr (P6) {
    const uint32_t* tp = reinterpret_cast<const uint32_t*>(s_gmem);
    if (lane < 16) {
      const uint32_t w0 = L2_NORMAL ? __ldg(tp + lane)      : ld_ef_u32(tp + lane);
      const uint32_t w1 = L2_NORMAL ? __ldg(tp + lane + 16) : ld_ef_u32(tp + lane + 16);
      const uint32_t w2 = L2_NORMAL ? __ldg(tp + lane + 32) : ld_ef_u32(tp + lane + 32);
      return glimmer_tc::detail::nvfp4_p6_unpack16(w0, w1, w2, bo4);
    }
    return make_uint4(0u, 0u, 0u, 0u);
  } else {
    const uint4* tp = reinterpret_cast<const uint4*>(s_gmem);
    if (lane < 16) {
      return L2_NORMAL ? __ldg(tp + lane) : ld_ef_v4(tp + lane);
    }
    return make_uint4(0u, 0u, 0u, 0u);
  }
}

__device__ __forceinline__ void prefetch_l2_normal_256b(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("prefetch.global.L2::evict_normal [%0];\n" :: "l"(p));
#else
  (void)p;
#endif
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

// -----------------------------------------------------------------------------
// Bit-Exact 1-lop3.b32 + 1-mul.rn.bf16x2 E2M1 -> Scaled BF16x2 Unpacker
//
// Proof of 100% Bit-Exactness across all 127 x 16 x 2 = 4,064 (UE4M3 x E2M1):
//   - Any E2M1 nibble [s | e1 e0 m0] placed at BF16 bits [15] and [8:6]
//     represents EXACTLY val * 2^-126 (subnormal 0x0040 = 0.5 * 2^-126,
//     normals 0x0080..0x01C0 = {1,1.5,2,3,4,6} * 2^-126, zero = 0x0000).
//   - Pre-scaling block UE4M3 scale sc (range [2^-9, 448]) by 2^+118
//     (0x7A807A80 in BF16x2) stays strictly normal in BF16 (max 1.75*2^126).
//   - Product (val * 2^-126) * (sc * 2^+118) = (val * sc) * 2^-8 has at most
//     2 + 4 = 6 significand bits <= 8 BF16 significand bits -> 0.0 ULP error!
//   - Restoring 2^+8 (256.0f) in the FP32 epilogue adds +8 to exponent (0 ULP).
// -----------------------------------------------------------------------------
__device__ __forceinline__ uint32_t e2m1x2_scaled_to_bf16x2_lop3_2m8(
    uint32_t packed_word, uint32_t shift_bits, uint32_t sc_bf2_2p118) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint32_t byte_u32;
  asm("bfe.u32 %0, %1, %2, 8;" : "=r"(byte_u32) : "r"(packed_word), "r"(shift_bits));
  const uint32_t pair = byte_u32 | (byte_u32 << 12);
  const uint32_t mag  = (pair << 6) & 0x01C001C0u;
  const uint32_t sgn  = pair << 12;
  uint32_t raw;
  // raw = (sgn & 0x80008000u) | mag  (LUT 0xEA = (A & B) | C)
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;"
      : "=r"(raw) : "r"(sgn), "r"(0x80008000u), "r"(mag));
  uint32_t out;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(raw), "r"(sc_bf2_2p118));
  return out;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  // sm_80 / sm_89 fallback (mul.rn.bf16x2 requires Blackwell sm_120a/sm_121a):
  // Use subnormal-preserving IEEE mul.rn.f32 (NO .ftz) so 0x0040 (0.5*2^-126) is exact!
  uint32_t byte_u32;
  asm("bfe.u32 %0, %1, %2, 8;" : "=r"(byte_u32) : "r"(packed_word), "r"(shift_bits));
  const uint32_t pair = byte_u32 | (byte_u32 << 12);
  const uint32_t mag  = (pair << 6) & 0x01C001C0u;
  const uint32_t sgn  = pair << 12;
  uint32_t raw;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;"
      : "=r"(raw) : "r"(sgn), "r"(0x80008000u), "r"(mag));
  const float r_lo = __uint_as_float((raw & 0xFFFFu) << 16);
  const float r_hi = __uint_as_float(raw & 0xFFFF0000u);
  const float s_lo = __uint_as_float((sc_bf2_2p118 & 0xFFFFu) << 16);
  const float s_hi = __uint_as_float(sc_bf2_2p118 & 0xFFFF0000u);
  float p_lo, p_hi;
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(p_lo) : "f"(r_lo), "f"(s_lo));
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(p_hi) : "f"(r_hi), "f"(s_hi));
  const __nv_bfloat162 bf2 = __float22bfloat162_rn(make_float2(p_lo, p_hi));
  return *reinterpret_cast<const uint32_t*>(&bf2);
#else
  (void)packed_word; (void)shift_bits; (void)sc_bf2_2p118;
  return 0u;
#endif
}

// Convert pair of unsigned UE4M3 scales (sc_r0, sc_r8) -> duplicated bf16x2 * 2^+118
// Sanitizes NaN (0x7F / 0xFF) -> 0.0 and strips bit 7 for cross-arch UE4M3 parity!
__device__ __forceinline__ void ue4m3_pair_to_bf16x2_2p118(
    uint8_t sc_r0, uint8_t sc_r8, uint32_t& sc0_bf2_out, uint32_t& sc8_bf2_out) {
  const uint8_t s0 = ((sc_r0 & 0x7Fu) == 0x7Fu) ? 0u : static_cast<uint8_t>(sc_r0 & 0x7Fu);
  const uint8_t s8 = ((sc_r8 & 0x7Fu) == 0x7Fu) ? 0u : static_cast<uint8_t>(sc_r8 & 0x7Fu);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  const uint16_t u16 = static_cast<uint16_t>(s0) | (static_cast<uint16_t>(s8) << 8);
  uint32_t h2_u32;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_u32) : "h"(u16));
  const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2_u32));
  uint32_t bf2_pair;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(bf2_pair) : "f"(f2.y), "f"(f2.x));
  // Multiply both lanes by 2^+118 (BF16 0x7A80: exp = 118 + 127 = 245 = 0xF5)
  uint32_t bf2_scaled;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf2_scaled) : "r"(bf2_pair), "r"(0x7A807A80u));
  asm("prmt.b32 %0, %1, %1, 0x1010;" : "=r"(sc0_bf2_out) : "r"(bf2_scaled));
  asm("prmt.b32 %0, %1, %1, 0x3232;" : "=r"(sc8_bf2_out) : "r"(bf2_scaled));
#else
  const float f0 = glimmer_tc::detail::host_fp8_e4m3_to_f32(s0) * ldexpf(1.0f, 118);
  const float f8 = glimmer_tc::detail::host_fp8_e4m3_to_f32(s8) * ldexpf(1.0f, 118);
  const __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(f0, f0));
  const __nv_bfloat162 b8 = __float22bfloat162_rn(make_float2(f8, f8));
  sc0_bf2_out = *reinterpret_cast<const uint32_t*>(&b0);
  sc8_bf2_out = *reinterpret_cast<const uint32_t*>(&b8);
#endif
}

template <bool P6>
__device__ __forceinline__ uint4 unpack_scale_tile_smem(
    const uint8_t* __restrict__ s_smem, int lane, uint32_t bo4) {
  if constexpr (P6) {
    const uint32_t* tp = reinterpret_cast<const uint32_t*>(s_smem);
    if (lane < 16) {
      const uint32_t w0 = tp[lane];
      const uint32_t w1 = tp[lane + 16];
      const uint32_t w2 = tp[lane + 32];
      return glimmer_tc::detail::nvfp4_p6_unpack16(w0, w1, w2, bo4);
    }
    return make_uint4(0u, 0u, 0u, 0u);
  } else {
    const uint4* tp = reinterpret_cast<const uint4*>(s_smem);
    if (lane < 16) return tp[lane];
    return make_uint4(0u, 0u, 0u, 0u);
  }
}

template <bool ENABLE_PDL, typename... KernelArgs, typename... CallArgs>
static inline cudaError_t launch_maybe_pdl(
    void (*kernel)(KernelArgs...),
    dim3 grid, dim3 block, size_t dyn_smem, cudaStream_t stream,
    CallArgs&&... args) {
  if constexpr (ENABLE_PDL) {
#ifdef GLIMMER_ENABLE_PDL
    if (glimmer_hw::glimmer_device_profile().has_pdl_tma) {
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
      return cudaLaunchKernelEx(&cfg, kernel, std::forward<CallArgs>(args)...);
    }
#endif
  }
  kernel<<<grid, block, dyn_smem, stream>>>(std::forward<CallArgs>(args)...);
  return cudaGetLastError();
}

// Thread-safe & multi-GPU-safe opt-in dynamic SMEM configurator keyed by (device_id, fn)
template <typename KernelT>
static inline cudaError_t ensure_optin_smem(
    KernelT kernel, int bytes, cudaStream_t stream = nullptr) {
  if (bytes <= 49152) return cudaSuccess;
  int dev = 0;
  cudaError_t derr = cudaGetDevice(&dev);
  if (derr != cudaSuccess) return derr;
  const void* fn = reinterpret_cast<const void*>(kernel);

  struct OptInEntry {
    int         dev_id;
    const void* fn;
    int         bytes;
  };
  static std::mutex mtx;
  static OptInEntry entries[512] = {};
  static int cnt = 0;

  std::lock_guard<std::mutex> lock(mtx);
  int found_idx = -1;
  for (int i = 0; i < cnt; ++i) {
    if (entries[i].dev_id == dev && entries[i].fn == fn) {
      if (entries[i].bytes >= bytes) return cudaSuccess;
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
  if (err != cudaSuccess) return err;
  if (found_idx >= 0) {
    entries[found_idx].bytes = bytes;
  } else if (cnt < 512) {
    entries[cnt] = OptInEntry{dev, fn, bytes};
    ++cnt;
  }
  return cudaSuccess;
}

}  // namespace ptx

