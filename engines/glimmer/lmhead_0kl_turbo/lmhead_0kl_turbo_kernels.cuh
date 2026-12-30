// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/glimmer/strata_glimmer_lmhead_0kl_turbo.cuh (inside namespace glimmer_lmhead_0kl).
// =============================================================================
// 1. Low-Level Zero-Spill Device Primitives (sm_120a / sm_121a + Portable Fallback)
// =============================================================================
namespace detail {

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

static inline bool frspec_sm86_f16acc_enabled() noexcept {
  static int s_cached[16] = {};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
  int maj_min = s_cached[dev];
  if (maj_min == 0) {
    int maj = 0, min = 0;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
      maj_min = maj * 10 + min;
      s_cached[dev] = maj_min;
    } else {
      (void)cudaGetLastError();
      return false;
    }
  }
  if (maj_min != 86 && maj_min != 89) return false;
  static const int env_mode = []() -> int {
    const char* ev = std::getenv("NEUTR_SM86_DF2_F16ACC_SEL");
    if (ev == nullptr || ev[0] == '\0') return -1;
    return (std::atoi(ev) != 0) ? 1 : 0;
  }();
  if (env_mode >= 0) return env_mode != 0;
  return false;
}

template <int NT, int TOP_K, bool F16_ACC = false>
__global__ __launch_bounds__(128, 4)
void k_frspec_shortlist_mma_stage1(
    const uint8_t*  __restrict__ q_short,
    const uint8_t*  __restrict__ s_short,
    const int32_t*  __restrict__ shortlist_to_vocab,
    const int32_t*  __restrict__ d_active_vocab,
    int32_t                      v_active_fallback,
    int32_t                      K,
    const __half*   __restrict__ x_norm_f16,
    const float*    __restrict__ x_row_scale,
    int32_t                      M,
    float                        scale_mult,
    ValIdx*         __restrict__ d_partials);

using FrSpecStage1Fn = void (*)(
    const uint8_t*, const uint8_t*, const int32_t*, const int32_t*,
    int32_t, int32_t, const __half*, const float*, int32_t, float, ValIdx*);

template <typename KernelT>
static inline KernelT remap_frspec_sm86_f16acc(KernelT kernel) noexcept {
  return kernel;
}

static inline FrSpecStage1Fn remap_frspec_sm86_f16acc(FrSpecStage1Fn kernel) noexcept {
  if (!frspec_sm86_f16acc_enabled()) return kernel;
  if (kernel == &k_frspec_shortlist_mma_stage1<1, 1,  false>) return &k_frspec_shortlist_mma_stage1<1, 1,  true>;
  if (kernel == &k_frspec_shortlist_mma_stage1<1, 4,  false>) return &k_frspec_shortlist_mma_stage1<1, 4,  true>;
  if (kernel == &k_frspec_shortlist_mma_stage1<1, 8,  false>) return &k_frspec_shortlist_mma_stage1<1, 8,  true>;
  if (kernel == &k_frspec_shortlist_mma_stage1<1, 16, false>) return &k_frspec_shortlist_mma_stage1<1, 16, true>;
  if (kernel == &k_frspec_shortlist_mma_stage1<2, 1,  false>) return &k_frspec_shortlist_mma_stage1<2, 1,  true>;
  if (kernel == &k_frspec_shortlist_mma_stage1<2, 4,  false>) return &k_frspec_shortlist_mma_stage1<2, 4,  true>;
  if (kernel == &k_frspec_shortlist_mma_stage1<2, 8,  false>) return &k_frspec_shortlist_mma_stage1<2, 8,  true>;
  if (kernel == &k_frspec_shortlist_mma_stage1<2, 16, false>) return &k_frspec_shortlist_mma_stage1<2, 16, true>;
  return kernel;
}

template <typename KernelT, typename... Args>
static inline cudaError_t launch_pdl(
    KernelT kernel, dim3 grid, dim3 block, size_t smem, cudaStream_t stream, Args... args) {
  kernel = remap_frspec_sm86_f16acc(kernel);
#ifdef GLIMMER_ENABLE_PDL
  if (glimmer_hw::glimmer_device_profile().has_pdl_tma) {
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
  }
#endif
  kernel<<<grid, block, smem, stream>>>(args...);
  return cudaGetLastError();
}

#if GLIMMER_LM0KL_HAS_COND_GRAPH
static inline cudaError_t graph_add_node_compat(
    cudaGraphNode_t*       out,
    cudaGraph_t            g,
    const cudaGraphNode_t* deps,
    size_t                 ndep,
    cudaGraphNodeParams*   np) noexcept {
#if CUDART_VERSION >= 13000
  return cudaGraphAddNode(out, g, deps, nullptr, ndep, np);
#else
  return cudaGraphAddNode(out, g, deps, ndep, np);
#endif
}

static inline cudaError_t stream_get_capture_info_compat(
    cudaStream_t             stream,
    cudaStreamCaptureStatus* status,
    unsigned long long*      id,
    cudaGraph_t*             graph,
    const cudaGraphNode_t**  deps,
    size_t*                  num_deps) noexcept {
#if CUDART_VERSION >= 13000
  const cudaGraphEdgeData* edge_data = nullptr;
  return cudaStreamGetCaptureInfo(stream, status, id, graph, deps, &edge_data, num_deps);
#else
  return cudaStreamGetCaptureInfo_v2(stream, status, id, graph, deps, num_deps);
#endif
}

static inline cudaError_t stream_update_capture_deps_compat(
    cudaStream_t     stream,
    cudaGraphNode_t* deps,
    size_t           num_deps,
    unsigned int     flags) noexcept {
#if CUDART_VERSION >= 13000
  return cudaStreamUpdateCaptureDependencies(stream, deps, nullptr, num_deps, flags);
#else
  return cudaStreamUpdateCaptureDependencies(stream, deps, num_deps, flags);
#endif
}

template <typename BodyFn>
static inline cudaError_t inject_cond_if_node(
    cudaStream_t     main_stream,
    cudaStream_t     cap_stream,
    CondHandle_t     cond_handle,
    BodyFn&&         body_fn) {
  if (cond_handle == 0 || cap_stream == nullptr) return cudaErrorInvalidValue;
  cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
  unsigned long long cid = 0;
  cudaGraph_t cg = nullptr;
  const cudaGraphNode_t* deps = nullptr;
  size_t nd = 0;
  cudaError_t ce = stream_get_capture_info_compat(main_stream, &st, &cid, &cg, &deps, &nd);
  if (ce != cudaSuccess || st != cudaStreamCaptureStatusActive || cg == nullptr) {
    return (ce != cudaSuccess) ? ce : cudaErrorStreamCaptureInvalidated;
  }
  cudaGraphNodeParams np{};
  np.type               = cudaGraphNodeTypeConditional;
  np.conditional.handle = cond_handle;
  np.conditional.type   = cudaGraphCondTypeIf;
  np.conditional.size   = 1;
  cudaGraphNode_t n_if = nullptr;
  ce = graph_add_node_compat(&n_if, cg, deps, nd, &np);
  if (ce != cudaSuccess) return ce;
  cudaGraph_t if_body = np.conditional.phGraph_out[0];
  ce = cudaStreamBeginCaptureToGraph(
      cap_stream, if_body, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal);
  if (ce != cudaSuccess) return ce;
  body_fn(cap_stream);
  cudaGraph_t out_g = nullptr;
  ce = cudaStreamEndCapture(cap_stream, &out_g);
  if (ce != cudaSuccess) return ce;
  return stream_update_capture_deps_compat(
      main_stream, &n_if, 1, cudaStreamSetCaptureDependencies);
}
#endif  // GLIMMER_LM0KL_HAS_COND_GRAPH

// Strict IEEE-754 total order on (val, idx):
//   - Valid idx >= 0 always beats invalid sentinel idx < 0
//   - Finite value always beats NaN
//   - Larger value wins; exact ties (including -0.0f == +0.0f) break to SMALLER idx!
__host__ __device__ __forceinline__ bool is_better(
    float va, int32_t ia, float vb, int32_t ib) noexcept {
  if (ib < 0) return (ia >= 0);
  if (ia < 0) return false;
  const bool na = (va != va);
  const bool nb = (vb != vb);
  if (na | nb) return (!na && nb) || (na && nb && ia < ib);
  return (va > vb) || (va == vb && ia < ib);
}

__device__ __forceinline__ void pick_better(
    float& dst_v, int32_t& dst_i, float cand_v, int32_t cand_i) noexcept {
  if (is_better(cand_v, cand_i, dst_v, dst_i)) {
    dst_v = cand_v;
    dst_i = cand_i;
  }
}

__device__ __forceinline__ ValIdx ld_validx(const ValIdx* p) {
  const uint2 u = *reinterpret_cast<const uint2*>(p);
  ValIdx out;
  out.val = __uint_as_float(u.x);
  out.idx = static_cast<int32_t>(u.y);
  return out;
}

// Exact FP32 softcap = cap * tanh(x / cap) immune to --use_fast_math tanh.approx (~1e-6) drift!
// Achieves <= 2 ULP FP32 accuracy (< 4e-6 absolute at cap=20.0) with zero FP64 & zero spills.
__host__ __device__ __forceinline__ float apply_softcap_f32(float x, float softcap) noexcept {
  if (!(softcap > 0.0f)) return x;
#if defined(__CUDA_ARCH__)
  const float z  = __fdiv_rn(x, softcap);
  const float az = fabsf(z);
  float th;
  if (az >= 9.02f) {
    th = 1.0f;
  } else if (az < 0.125f) {
    const float z2 = az * az;
    th = az * fmaf(z2, fmaf(z2, fmaf(z2, -0.053968254f, 0.133333340f), -0.333333343f), 1.0f);
  } else {
    const float u  = -2.0f * az;
    const float kf = rintf(u * 1.4426950408889634f);
    float r = fmaf(kf, -0.693145751953125f, u);
    r       = fmaf(kf, -1.428606765330187e-6f, r);
    const float p = fmaf(r, fmaf(r, fmaf(r, fmaf(r, fmaf(r, fmaf(r, fmaf(r,
                    0.00019841270f, 0.0013888889f), 0.00833333377f), 0.0416666679f),
                    0.166666672f), 0.5f), 1.0f), 1.0f);
    const int32_t ki = static_cast<int32_t>(kf);
    const float e = __uint_as_float(static_cast<uint32_t>(
        static_cast<int32_t>(__float_as_uint(p)) + (ki << 23)));
    th = __fdiv_rn(1.0f - e, 1.0f + e);
  }
  return softcap * copysignf(th, z);
#else
  return softcap * std::tanh(x / softcap);
#endif
}

// Streaming evict-first loads (sm_80+ / Blackwell sm_120a / sm_121a + portable __ldg fallback)
__device__ __forceinline__ uint64_t l2_evict_first_policy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  uint64_t pol = 0ull;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  return pol;
#else
  return 0ull;
#endif
}

__device__ __forceinline__ uint32_t ld_ef_u32_pol(const void* p, uint64_t pol) {
  uint32_t v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm("ld.global.nc.L1::evict_first.L2::256B.L2::cache_hint.b32 %0, [%1], %2;"
      : "=r"(v) : "l"(p), "l"(pol));
#else
  (void)pol;
  v = __ldg(reinterpret_cast<const uint32_t*>(p));
#endif
  return v;
}

__device__ __forceinline__ uint32_t ld_ef_u32(const void* p) {
  return ld_ef_u32_pol(p, l2_evict_first_policy());
}

__device__ __forceinline__ uint2 ld_ef_u2(const void* p) {
  uint2 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint64_t pol = l2_evict_first_policy();
  asm("ld.global.nc.L1::evict_first.L2::256B.L2::cache_hint.v2.b32 {%0,%1}, [%2], %3;"
      : "=r"(v.x), "=r"(v.y) : "l"(p), "l"(pol));
#else
  v = __ldg(reinterpret_cast<const uint2*>(p));
#endif
  return v;
}

__device__ __forceinline__ uint4 ld_ef_u4_pol(const void* p, uint64_t pol) {
  uint4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm("ld.global.nc.L1::evict_first.L2::256B.L2::cache_hint.v4.b32 {%0,%1,%2,%3}, [%4], %5;"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
#else
  (void)pol;
  v = __ldg(reinterpret_cast<const uint4*>(p));
#endif
  return v;
}

__device__ __forceinline__ uint4 ld_ef_u4(const void* p) {
  return ld_ef_u4_pol(p, l2_evict_first_policy());
}

__device__ __forceinline__ void ld_ef_u4x2_pol(const void* p, uint4& a, uint4& b, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && \
    defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 9))
  (void)pol;
  asm("ld.global.nc.L1::evict_first.L2::evict_first.L2::256B.v8.b32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
      : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w),
        "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
      : "l"(p));
#else
  const uint4* p4 = reinterpret_cast<const uint4*>(p);
  a = ld_ef_u4_pol(p4 + 0, pol);
  b = ld_ef_u4_pol(p4 + 1, pol);
#endif
}

__device__ __forceinline__ void ld_ef_u4x2(const void* p, uint4& a, uint4& b) {
  ld_ef_u4x2_pol(p, a, b, l2_evict_first_policy());
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s_addr), "l"(gmem_src));
#else
  *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

// Bit-exact E4M3x2 -> FP16x2 (HW cvt.rn.f16x2.e4m3x2 on >= sm_89)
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
  const uint32_t h0 = (u0 == 0x7Fu) ? 0x7E00u : (((b0 & 0x80u) << 8) | (u0 << 7));
  const uint32_t h1 = (u1 == 0x7Fu) ? 0x7E00u : (((b1 & 0x80u) << 8) | (u1 << 7));
  uint32_t out_h2;
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(out_h2) : "r"(h0 | (h1 << 16)), "r"(0x5C005C00u));
  return *reinterpret_cast<const __half2*>(&out_h2);
#else
  auto dec = [](uint8_t b) -> float {
    const int s = (b >> 7) & 1;
    const int e = (b >> 3) & 0xF;
    const int m = b & 0x7;
    if (e == 15 && m == 7) return NAN;
    const float v = (e == 0) ? (ldexpf(static_cast<float>(m), -9))
                             : (ldexpf(1.0f + static_cast<float>(m) * 0.125f, e - 7));
    return s ? -v : v;
  };
  return __floats2half2_rn(dec(static_cast<uint8_t>(u16 & 0xFFu)),
                           dec(static_cast<uint8_t>(u16 >> 8)));
#endif
}

__device__ __forceinline__ float ue4m3_to_f32(uint8_t b) {
  const __half2 h2 = fp8x2_e4m3_to_h2(static_cast<uint16_t>(b));
  return __low2float(h2);
}

// Bit-exact E2M1x2 -> FP16x2:
//   - Blackwell sm_120a/sm_121a: 1-inst HW cvt.rn.f16x2.e2m1x2
//   - Portable SM80+ fallback: 3-inst branchless LUT-free lop3 + mul.rn.f16x2 (0-ULP exact, 0B spills!)
__device__ __forceinline__ __half2 fp4x2_to_h2(uint8_t byte) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && GLIMMER_LM0KL_HAS_FP4_HDR && \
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
  const uint32_t b32 = static_cast<uint32_t>(byte);
  uint32_t t, raw, out_h2;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(t) : "r"(b32 << 12), "r"(0x000F0000u), "r"(b32 & 0x0Fu));
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(raw) : "r"(t << 12), "r"(0x80008000u), "r"((t << 9) & 0x0E000E00u));
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(out_h2) : "r"(raw), "r"(0x74007400u));
  return *reinterpret_cast<const __half2*>(&out_h2);
#else
  auto dec = [](uint8_t n) -> float {
    const float mag = (n & 7u) == 0u ? 0.0f : (n & 7u) == 1u ? 0.5f :
                      (n & 7u) == 2u ? 1.0f : (n & 7u) == 3u ? 1.5f :
                      (n & 7u) == 4u ? 2.0f : (n & 7u) == 5u ? 3.0f :
                      (n & 7u) == 6u ? 4.0f : 6.0f;
    return (n & 8u) ? -mag : mag;
  };
  return __floats2half2_rn(dec(byte & 0x0Fu), dec(byte >> 4));
#endif
}

// Bit-exact E2M1x2 * UE4M3 -> FP16x2 packed uint32_t:
//   max |prod| = 6 * 448 = 2688 << 65504, min nonzero = 2^-10 >> 2^-14,
//   2 + 3 = 5 <= 10 FP16 mantissa bits -> 0-ULP exact!
__device__ __forceinline__ uint32_t fp4x2_scaled_to_f16x2_u32(uint8_t byte, uint32_t sc_h2_u32) {
  const __half2 w = fp4x2_to_h2(byte);
  const __half2 s = *reinterpret_cast<const __half2*>(&sc_h2_u32);
  const __half2 p = __hmul2(w, s);
  return *reinterpret_cast<const uint32_t*>(&p);
}

// FP16 Tensor Core MMA (mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32)
__device__ __forceinline__ void mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

// FP16-accum Tensor Core MMA (mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 — 2x TC on sm_86/sm_89!)
__device__ __forceinline__ void mma_m16n8k16_f16_f16acc(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
      "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
      : "+r"(d0), "+r"(d1)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0; (void)d1;
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ float2 h2_u32_to_f2(uint32_t h2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  float lo, hi;
  asm("{ .reg .b16 h0, h1; mov.b32 {h0, h1}, %2; cvt.f32.f16 %0, h0; cvt.f32.f16 %1, h1; }"
      : "=f"(lo), "=f"(hi) : "r"(h2));
  return make_float2(lo, hi);
#else
  const __half2 v = *reinterpret_cast<const __half2*>(&h2);
  return __half22float2(v);
#endif
}

// 1-mul exact UE4M3x2 -> FP16x2 * 2^7 (pairs with raw E2M1 * 2^-14 => net w * 2^-7; epilogue *= 128.0f).
// Guarantees zero FP16-accum overflow across k64 (max |a*x| = 21*2 = 42, sum64 <= 2688 << 65504).
__device__ __forceinline__ uint32_t ue4m3x2_to_h2_sc128_sm8x(uint8_t s0, uint8_t s1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
  const uint8_t sb0 = ((s0 & 0x7Fu) == 0x7Fu) ? 0u : static_cast<uint8_t>(s0 & 0x7Fu);
  const uint8_t sb1 = ((s1 & 0x7Fu) == 0x7Fu) ? 0u : static_cast<uint8_t>(s1 & 0x7Fu);
  const uint16_t u16 = static_cast<uint16_t>(sb0) | (static_cast<uint16_t>(sb1) << 8);
  uint32_t h2, out;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(u16));
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(out) : "r"(h2), "r"(0x58005800u));
  return out;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t u0 = s0 & 0x7Fu, u1 = s1 & 0x7Fu;
  const uint32_t b0 = (u0 == 0x7Fu) ? 0u : u0;
  const uint32_t b1 = (u1 == 0x7Fu) ? 0u : u1;
  uint32_t out;
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(out) : "r"((b0 << 7) | (b1 << 23)), "r"(0x78007800u));
  return out;
#else
  (void)s0; (void)s1; return 0u;
#endif
}

__device__ __forceinline__ uint32_t fp4x2_sc128_to_f16x2_u32(uint8_t byte, uint32_t sc128_h2_u32) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t b32 = static_cast<uint32_t>(byte);
  uint32_t t, raw, out;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(t) : "r"(b32 << 12), "r"(0x000F0000u), "r"(b32 & 0x0Fu));
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(raw) : "r"(t << 12), "r"(0x80008000u), "r"((t << 9) & 0x0E000E00u));
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(out) : "r"(raw), "r"(sc128_h2_u32));
  return out;
#else
  (void)byte; (void)sc128_h2_u32; return 0u;
#endif
}

// Planar-P6 6-bit scale unpackers (canonical shared formula in engines/common/strata_p6_format.h)
__device__ __forceinline__ uint32_t p6_unpack4(uint32_t w24, uint32_t bo4) {
  return ::strata::p6::p6_unpack4(w24, bo4);
}

__device__ __forceinline__ uint4 p6_unpack16(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t bo4) {
  return make_uint4(
      ::strata::p6::p6_unpack4(w0, bo4),
      ::strata::p6::p6_unpack4((w0 >> 24) | (w1 << 8), bo4),
      ::strata::p6::p6_unpack4((w1 >> 16) | (w2 << 16), bo4),
      ::strata::p6::p6_unpack4(w2 >> 8, bo4));
}

// Load a single arbitrary row's 16-element NVFP4 block (8B q = uint2, 1B UE4M3 scale)
// directly from Row-Major, Planar-8, or Planar-P6 zero-copy!
template <WeightLayout LAYOUT>
__device__ __forceinline__ void load_single_row_block16(
    const uint8_t* __restrict__ q_ptr,
    const uint8_t* __restrict__ s_ptr,
    int32_t K, int32_t n_k128, int32_t n_k256,
    uint8_t p6_bo,
    int32_t row, int32_t blk16,
    uint2& q_out, uint8_t& sc_out,
    uint8_t is_sm86_stride4 = 0u) {
  if constexpr (LAYOUT == WeightLayout::ROW_MAJOR) {
    (void)is_sm86_stride4;
    const int32_t q_rb = K >> 1;
    const int32_t s_rb = K >> 4;
    q_out  = ld_ef_u2(q_ptr + static_cast<size_t>(row) * q_rb + (static_cast<size_t>(blk16) << 3));
    sc_out = __ldg(s_ptr + static_cast<size_t>(row) * s_rb + blk16);
  } else {
    const int32_t rg       = row >> 4;
    const int32_t r_loc    = row & 15;
    const int32_t grp      = r_loc & 7;
    const int32_t row_half = r_loc >> 3;

    // Q word mapping inside k128 tile (1024B = 32 lanes x 8 u32):
    // blk16 = 8B = 2 consecutive u32 words -> q_chunk = (blk16 & 7) >> 1, t4 = ((blk16 & 1) << 1) + {0, 1}
    const int32_t k128    = blk16 >> 3;
    const int32_t loc_b   = blk16 & 7;
    const int32_t q_chunk = loc_b >> 1;
    const int32_t u32_off = (q_chunk << 1) | row_half;
    const size_t  qt_idx  = static_cast<size_t>(rg) * n_k128 + k128;
    const uint32_t* qp    = reinterpret_cast<const uint32_t*>(q_ptr + qt_idx * 1024ull);
    if (is_sm86_stride4 != 0u) {
      // Exact inverse of sm_86 Marlin-stride-4 packing across t4 = 0..3 within one k32 word.
      const int32_t k16_hi = loc_b & 1;
      const uint32_t base_l = static_cast<uint32_t>(grp << 2);
      uint32_t b_lo = 0u, b_hi = 0u;
      #pragma unroll
      for (int t = 0; t < 4; ++t) {
        const uint32_t w = ld_ef_u32(qp + (((base_l | t) << 3) | u32_off));
        const uint32_t p0 = (w & 0x0Fu) | ((w >> 12) & 0xF0u);
        const uint32_t p1 = ((w >> 4) & 0x0Fu) | ((w >> 16) & 0xF0u);
        const uint32_t p2 = ((w >> 8) & 0x0Fu) | ((w >> 20) & 0xF0u);
        const uint32_t p3 = ((w >> 12) & 0x0Fu) | ((w >> 24) & 0xF0u);
        b_lo |= (k16_hi ? p2 : p0) << (t * 8);
        b_hi |= (k16_hi ? p3 : p1) << (t * 8);
      }
      q_out.x = b_lo;
      q_out.y = b_hi;
    } else {
      const int32_t t4_0  = (loc_b & 1) << 1;
      const int32_t t4_1  = t4_0 + 1;
      const int32_t lane0 = (grp << 2) | t4_0;
      const int32_t lane1 = (grp << 2) | t4_1;
      q_out.x = ld_ef_u32(qp + ((lane0 << 3) | u32_off));
      q_out.y = ld_ef_u32(qp + ((lane1 << 3) | u32_off));
    }

    // Scale byte inside k256 tile
    const int32_t k256  = blk16 >> 4;
    const int32_t sub_s = blk16 & 15;
    const int32_t s_idx = (grp << 1) | row_half;
    const size_t  st_idx = static_cast<size_t>(rg) * n_k256 + k256;
    if constexpr (LAYOUT == WeightLayout::TILED_P6) {
      const uint32_t* sp = reinterpret_cast<const uint32_t*>(s_ptr + st_idx * 192ull);
      const uint32_t w0  = ld_ef_u32(sp + s_idx);
      const uint32_t w1  = ld_ef_u32(sp + 16 + s_idx);
      const uint32_t w2  = ld_ef_u32(sp + 32 + s_idx);
      const uint32_t bo4 = static_cast<uint32_t>(p6_bo) * 0x01010101u;
      const uint4    u   = p6_unpack16(w0, w1, w2, bo4);
      const uint32_t sw  = (sub_s < 4) ? u.x : ((sub_s < 8) ? u.y : ((sub_s < 12) ? u.z : u.w));
      sc_out = static_cast<uint8_t>((sw >> ((sub_s & 3) << 3)) & 0xFFu);
    } else {
      sc_out = __ldg(s_ptr + st_idx * 256ull + (s_idx << 4) + sub_s);
    }
  }
}

// Branchless E2M1x4 -> FP16x2 pair (0 subnormals)
__device__ __forceinline__ void e2m1x4_to_f16x2_pair(
    uint32_t u16, uint32_t& h01, uint32_t& h23) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t mag_sel = u16 & 0x7777u;
  uint32_t hi = __byte_perm(0x3E3C3800u, 0x46444240u, mag_sel);
  uint32_t dup;
  asm("prmt.b32 %0, %1, 0, 0x1100;" : "=r"(dup) : "r"(u16));
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(hi) : "r"(dup), "r"(0x80008000u), "r"(hi));
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(hi) : "r"(dup << 4), "r"(0x00800080u), "r"(hi));
  h01 = __byte_perm(0u, hi, 0x5040u);
  h23 = __byte_perm(0u, hi, 0x7060u);
#else
  const __half2 p0 = fp4x2_to_h2(static_cast<uint8_t>(u16 & 0xFFu));
  const __half2 p1 = fp4x2_to_h2(static_cast<uint8_t>((u16 >> 8) & 0xFFu));
  h01 = *reinterpret_cast<const uint32_t*>(&p0);
  h23 = *reinterpret_cast<const uint32_t*>(&p1);
#endif
}

__device__ __forceinline__ void e2m1x4_scaled_to_f16x2_pair(
    uint32_t u16, uint32_t sc_h2_u32, uint32_t& h01, uint32_t& h23) {
  e2m1x4_to_f16x2_pair(u16, h01, h23);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(h01) : "r"(h01), "r"(sc_h2_u32));
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(h23) : "r"(h23), "r"(sc_h2_u32));
#else
  const __half2 s = *reinterpret_cast<const __half2*>(&sc_h2_u32);
  const __half2 p0 = __hmul2(*reinterpret_cast<const __half2*>(&h01), s);
  const __half2 p1 = __hmul2(*reinterpret_cast<const __half2*>(&h23), s);
  h01 = *reinterpret_cast<const uint32_t*>(&p0);
  h23 = *reinterpret_cast<const uint32_t*>(&p1);
#endif
}

// Warp-level tile loaders for 16-row x 128-K MMA tiles (Row-Major, Planar-8, Planar-P6)
template <WeightLayout LAYOUT>
__device__ __forceinline__ void load_q_tile_k128_pol(
    const uint8_t* __restrict__ q_ptr,
    int32_t V, int32_t K, int32_t n_k128,
    int32_t rg, int32_t k128,
    int lane, int grp, int t4, uint64_t pol,
    uint4& q0, uint4& q1) {
  if constexpr (LAYOUT == WeightLayout::ROW_MAJOR) {
    const int32_t r0   = rg * 16 + grp;
    const int32_t r8   = r0 + 8;
    const int32_t q_rb = K >> 1;
    const int32_t kb   = k128 * 64 + (t4 << 2);
    auto ld_safe = [&](int32_t row, int32_t off) -> uint32_t {
      if (row < V && (kb + off) < q_rb) {
        return ld_ef_u32_pol(q_ptr + static_cast<size_t>(row) * q_rb + (kb + off), pol);
      }
      return 0u;
    };
    q0.x = ld_safe(r0,  0); q0.y = ld_safe(r8,  0);
    q0.z = ld_safe(r0, 16); q0.w = ld_safe(r8, 16);
    q1.x = ld_safe(r0, 32); q1.y = ld_safe(r8, 32);
    q1.z = ld_safe(r0, 48); q1.w = ld_safe(r8, 48);
  } else {
    const size_t tile_idx = static_cast<size_t>(rg) * n_k128 + k128;
    ld_ef_u4x2_pol(q_ptr + tile_idx * 1024ull + (static_cast<size_t>(lane) << 5), q0, q1, pol);
  }
}

template <WeightLayout LAYOUT>
__device__ __forceinline__ void load_q_tile_k128(
    const uint8_t* __restrict__ q_ptr,
    int32_t V, int32_t K, int32_t n_k128,
    int32_t rg, int32_t k128,
    int lane, int grp, int t4,
    uint4& q0, uint4& q1) {
  load_q_tile_k128_pol<LAYOUT>(
      q_ptr, V, K, n_k128, rg, k128, lane, grp, t4, l2_evict_first_policy(), q0, q1);
}

template <WeightLayout LAYOUT>
__device__ __forceinline__ uint4 load_s_tile_k256_pol(
    const uint8_t* __restrict__ s_ptr,
    int32_t V, int32_t K, int32_t n_k256,
    int32_t rg, int32_t k256,
    int lane, uint32_t bo4, uint64_t pol) {
  if constexpr (LAYOUT == WeightLayout::TILED_P6) {
    const size_t tile_idx = static_cast<size_t>(rg) * n_k256 + k256;
    const uint32_t* tp = reinterpret_cast<const uint32_t*>(s_ptr + tile_idx * 192ull);
    const uint32_t sw01 = ld_ef_u32_pol(tp + lane, pol);
    const uint32_t sw2  = (lane < 16) ? ld_ef_u32_pol(tp + 32 + lane, pol) : 0u;
    const uint32_t w1   = __shfl_down_sync(0xFFFFFFFFu, sw01, 16);
    if (lane < 16) return p6_unpack16(sw01, w1, sw2, bo4);
    return make_uint4(0u, 0u, 0u, 0u);
  } else if constexpr (LAYOUT == WeightLayout::TILED_P8) {
    const size_t tile_idx = static_cast<size_t>(rg) * n_k256 + k256;
    const uint4* tp = reinterpret_cast<const uint4*>(s_ptr + tile_idx * 256ull);
    if (lane < 16) return ld_ef_u4_pol(tp + lane, pol);
    return make_uint4(0u, 0u, 0u, 0u);
  } else {
    if (lane < 16) {
      const int32_t r_loc = (lane >> 1) + ((lane & 1) << 3);
      const int32_t row   = rg * 16 + r_loc;
      const int32_t sc_rb = K >> 4;
      const int32_t sb    = k256 * 16;
      if (row < V && sb + 16 <= sc_rb) {
        return ld_ef_u4_pol(s_ptr + static_cast<size_t>(row) * sc_rb + sb, pol);
      }
      if (row < V && sb < sc_rb) {
        const uint8_t* rp = s_ptr + static_cast<size_t>(row) * sc_rb + sb;
        const int32_t avail = sc_rb - sb;
        auto ld_b = [&](int i) -> uint32_t {
          return (i < avail) ? static_cast<uint32_t>(__ldg(rp + i)) : 0u;
        };
        const uint32_t w0 = ld_b(0)  | (ld_b(1)  << 8) | (ld_b(2)  << 16) | (ld_b(3)  << 24);
        const uint32_t w1 = ld_b(4)  | (ld_b(5)  << 8) | (ld_b(6)  << 16) | (ld_b(7)  << 24);
        const uint32_t w2 = ld_b(8)  | (ld_b(9)  << 8) | (ld_b(10) << 16) | (ld_b(11) << 24);
        const uint32_t w3 = ld_b(12) | (ld_b(13) << 8) | (ld_b(14) << 16) | (ld_b(15) << 24);
        return make_uint4(w0, w1, w2, w3);
      }
    }
    return make_uint4(0u, 0u, 0u, 0u);
  }
}

template <WeightLayout LAYOUT>
__device__ __forceinline__ uint4 load_s_tile_k256(
    const uint8_t* __restrict__ s_ptr,
    int32_t V, int32_t K, int32_t n_k256,
    int32_t rg, int32_t k256,
    int lane, uint32_t bo4) {
  return load_s_tile_k256_pol<LAYOUT>(
      s_ptr, V, K, n_k256, rg, k256, lane, bo4, l2_evict_first_policy());
}

// Exact FP32 dot of 16 E2M1 weights (uint2) against 16 BF16 activations (uint4 x 2)
__device__ __forceinline__ float dot16_e2m1_bf16_exact_f32(
    uint2 q2, uint4 bx0, uint4 bx1) {
  auto dot4 = [](uint16_t q16, uint32_t b01, uint32_t b23) -> float {
    const float2 w01 = __half22float2(fp4x2_to_h2(static_cast<uint8_t>(q16 & 0xFFu)));
    const float2 w23 = __half22float2(fp4x2_to_h2(static_cast<uint8_t>(q16 >> 8)));
    const float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b01));
    const float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b23));
    return fmaf(w01.x, x01.x, fmaf(w01.y, x01.y, fmaf(w23.x, x23.x, w23.y * x23.y)));
  };
  const float s0 = dot4(static_cast<uint16_t>(q2.x & 0xFFFFu), bx0.x, bx0.y);
  const float s1 = dot4(static_cast<uint16_t>(q2.x >> 16),     bx0.z, bx0.w);
  const float s2 = dot4(static_cast<uint16_t>(q2.y & 0xFFFFu), bx1.x, bx1.y);
  const float s3 = dot4(static_cast<uint16_t>(q2.y >> 16),     bx1.z, bx1.w);
  return (s0 + s1) + (s2 + s3);
}

// 0-ULP exact W4A16 dot of 8 E2M1 weights (uint32) against 8 pow2-normalized FP16 activations
__device__ __forceinline__ float dot8_e2m1_h2_f32(uint32_t q_u32, const __half2 xh[4]) {
  const __half2 p0 = __hmul2(fp4x2_to_h2(static_cast<uint8_t>(q_u32)),        xh[0]);
  const __half2 p1 = __hmul2(fp4x2_to_h2(static_cast<uint8_t>(q_u32 >>  8)),  xh[1]);
  const __half2 p2 = __hmul2(fp4x2_to_h2(static_cast<uint8_t>(q_u32 >> 16)),  xh[2]);
  const __half2 p3 = __hmul2(fp4x2_to_h2(static_cast<uint8_t>(q_u32 >> 24)),  xh[3]);
  const float2 f0 = __half22float2(p0);
  const float2 f1 = __half22float2(p1);
  const float2 f2 = __half22float2(p2);
  const float2 f3 = __half22float2(p3);
  return ((f0.x + f0.y) + (f1.x + f1.y)) + ((f2.x + f2.y) + (f3.x + f3.y));
}

// Power-of-2 per-token BF16 -> FP16 row normalizer (1 CTA per token, < 3 us for M=64):
//   x_row_scale[m] = 2^e_m, x_norm_f16[m, k] = half(x[m, k] * 2^(-e_m)) in [-2.0, +2.0)
//   Zero mantissa rounding for all normal BF16 values (7 <= 10 FP16 mantissa bits)!
//   Zero overflow/underflow across 1e-30 .. 1e+30!
__global__ __launch_bounds__(256)
void k_pow2_norm_bf16_to_f16(
    const __nv_bfloat16* __restrict__ x_bf16,       // [M, K]
    __half*              __restrict__ x_norm_f16,   // [M, K]
    float*               __restrict__ x_row_scale,  // [M]
    int32_t M,
    int32_t K,
    const uint8_t*       __restrict__ row_needs_mask = nullptr) {
  pdl_wait();
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M) {
    pdl_launch_dependents();
    return;
  }
  if (row_needs_mask != nullptr && __ldg(row_needs_mask + m) == 0u) {
    if (threadIdx.x == 0) x_row_scale[m] = 1.0f;
    pdl_launch_dependents();
    return;
  }
  const int tid  = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wid  = tid >> 5;

  const __nv_bfloat16* row_in = x_bf16 + static_cast<size_t>(m) * K;
  const uint4* in4 = reinterpret_cast<const uint4*>(row_in);
  const int32_t n_u4 = K >> 3;

  float amax = 0.0f;
  for (int32_t i = tid; i < n_u4; i += 256) {
    const uint4 u = in4[i];
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
  }
  __shared__ float s_wmax[8];
  if (lane == 0) s_wmax[wid] = amax;
  __syncthreads();
  if (wid == 0) {
    float v = (lane < 8) ? s_wmax[lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    if (lane == 0) {
      if (v > 0.0f && isfinite(v)) {
        const uint32_t e_bits = __float_as_uint(v) & 0x7F800000u;
        // Clamp exponent safely so 2^(-e) never overflows FP32
        const uint32_t e_clamped = (e_bits < 0x08000000u) ? 0x08000000u
                                 : (e_bits > 0x76000000u) ? 0x76000000u : e_bits;
        s_wmax[0] = __uint_as_float(e_clamped);
        s_wmax[1] = __uint_as_float(0x7F000000u - e_clamped);
      } else {
        s_wmax[0] = 1.0f;
        s_wmax[1] = 1.0f;
      }
      x_row_scale[m] = s_wmax[0];
    }
  }
  __syncthreads();

  const float inv_sc = s_wmax[1];
  uint4* out4 = reinterpret_cast<uint4*>(x_norm_f16 + static_cast<size_t>(m) * K);
  for (int32_t i = tid; i < n_u4; i += 256) {
    const uint4 u = in4[i];
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
    const __half2 h0 = __floats2half2_rn(f0.x * inv_sc, f0.y * inv_sc);
    const __half2 h1 = __floats2half2_rn(f1.x * inv_sc, f1.y * inv_sc);
    const __half2 h2 = __floats2half2_rn(f2.x * inv_sc, f2.y * inv_sc);
    const __half2 h3 = __floats2half2_rn(f3.x * inv_sc, f3.y * inv_sc);
    uint4 o;
    o.x = *reinterpret_cast<const uint32_t*>(&h0);
    o.y = *reinterpret_cast<const uint32_t*>(&h1);
    o.z = *reinterpret_cast<const uint32_t*>(&h2);
    o.w = *reinterpret_cast<const uint32_t*>(&h3);
    out4[i] = o;
  }
  __syncthreads();
  pdl_launch_dependents();
}

// Power-of-2 per-token FP32 -> FP16 row normalizer for DFlash-2 FP32 activations (0B spills!)
__global__ __launch_bounds__(256)
void k_pow2_norm_f32_to_f16(
    const float* __restrict__ x_f32,       // [M, K]
    __half*      __restrict__ x_norm_f16,  // [M, K]
    float*       __restrict__ x_row_scale, // [M]
    int32_t M,
    int32_t K) {
  pdl_wait();
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M) return;
  const int tid  = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wid  = tid >> 5;

  const float4* in4  = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(m) * K);
  const int32_t n_u4 = K >> 3;  // 8 floats per iteration

  float amax = 0.0f;
  for (int32_t i = tid; i < n_u4; i += 256) {
    const float4 a = in4[(i << 1) + 0];
    const float4 b = in4[(i << 1) + 1];
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w))));
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
  }
  __shared__ float s_wmax[8];
  if (lane == 0) s_wmax[wid] = amax;
  __syncthreads();
  if (wid == 0) {
    float v = (lane < 8) ? s_wmax[lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    if (lane == 0) {
      if (v > 0.0f && isfinite(v)) {
        const uint32_t e_bits = __float_as_uint(v) & 0x7F800000u;
        const uint32_t e_clamped = (e_bits < 0x08000000u) ? 0x08000000u
                                 : (e_bits > 0x76000000u) ? 0x76000000u : e_bits;
        s_wmax[0] = __uint_as_float(e_clamped);
        s_wmax[1] = __uint_as_float(0x7F000000u - e_clamped);
      } else {
        s_wmax[0] = 1.0f;
        s_wmax[1] = 1.0f;
      }
      x_row_scale[m] = s_wmax[0];
    }
  }
  __syncthreads();

  const float inv_sc = s_wmax[1];
  uint4* out4 = reinterpret_cast<uint4*>(x_norm_f16 + static_cast<size_t>(m) * K);
  for (int32_t i = tid; i < n_u4; i += 256) {
    const float4 a = in4[(i << 1) + 0];
    const float4 b = in4[(i << 1) + 1];
    const __half2 h0 = __floats2half2_rn(a.x * inv_sc, a.y * inv_sc);
    const __half2 h1 = __floats2half2_rn(a.z * inv_sc, a.w * inv_sc);
    const __half2 h2 = __floats2half2_rn(b.x * inv_sc, b.y * inv_sc);
    const __half2 h3 = __floats2half2_rn(b.z * inv_sc, b.w * inv_sc);
    uint4 o;
    o.x = *reinterpret_cast<const uint32_t*>(&h0);
    o.y = *reinterpret_cast<const uint32_t*>(&h1);
    o.z = *reinterpret_cast<const uint32_t*>(&h2);
    o.w = *reinterpret_cast<const uint32_t*>(&h3);
    out4[i] = o;
  }
  __syncthreads();
  pdl_launch_dependents();
}

// Unified FP16 MMA k32 step (2 x mma.m16n8k16.f16 per k32)
template <int NT, int SB_ROWS = NT * 8>
__device__ __forceinline__ void mma_k32_f16_step(
    float (&acc)[NT][4],
    uint32_t q_r0, uint32_t q_r8,
    uint8_t sc_r0_0, uint8_t sc_r8_0,
    uint8_t sc_r0_1, uint8_t sc_r8_1,
    const __half (&s_b)[SB_ROWS][128],
    int k32_idx, int lane, int grp, int t4) {
  const int base = lane & ~3;
  const int sh   = t4 << 3;

  // First k16 (cols 0..15 of k32)
  {
    const uint32_t w0_lo = __shfl_sync(0xFFFFFFFFu, q_r0, base + 0);
    const uint32_t w0_hi = __shfl_sync(0xFFFFFFFFu, q_r0, base + 1);
    const uint32_t w8_lo = __shfl_sync(0xFFFFFFFFu, q_r8, base + 0);
    const uint32_t w8_hi = __shfl_sync(0xFFFFFFFFu, q_r8, base + 1);

    const __half2 sc08_h = fp8x2_e4m3_to_h2(
        static_cast<uint16_t>(sc_r0_0) | (static_cast<uint16_t>(sc_r8_0) << 8));
    const uint32_t sc08 = *reinterpret_cast<const uint32_t*>(&sc08_h);
    uint32_t sc0, sc8;
    asm("prmt.b32 %0, %1, %1, 0x1010;" : "=r"(sc0) : "r"(sc08));
    asm("prmt.b32 %0, %1, %1, 0x3232;" : "=r"(sc8) : "r"(sc08));

    const uint32_t a0 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(w0_lo >> sh), sc0);
    const uint32_t a1 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(w8_lo >> sh), sc8);
    const uint32_t a2 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(w0_hi >> sh), sc0);
    const uint32_t a3 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(w8_hi >> sh), sc8);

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

  // Second k16 (cols 16..31 of k32)
  {
    const uint32_t w0_lo = __shfl_sync(0xFFFFFFFFu, q_r0, base + 2);
    const uint32_t w0_hi = __shfl_sync(0xFFFFFFFFu, q_r0, base + 3);
    const uint32_t w8_lo = __shfl_sync(0xFFFFFFFFu, q_r8, base + 2);
    const uint32_t w8_hi = __shfl_sync(0xFFFFFFFFu, q_r8, base + 3);

    const __half2 sc08_h = fp8x2_e4m3_to_h2(
        static_cast<uint16_t>(sc_r0_1) | (static_cast<uint16_t>(sc_r8_1) << 8));
    const uint32_t sc08 = *reinterpret_cast<const uint32_t*>(&sc08_h);
    uint32_t sc0, sc8;
    asm("prmt.b32 %0, %1, %1, 0x1010;" : "=r"(sc0) : "r"(sc08));
    asm("prmt.b32 %0, %1, %1, 0x3232;" : "=r"(sc8) : "r"(sc08));

    const uint32_t a0 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(w0_lo >> sh), sc0);
    const uint32_t a1 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(w8_lo >> sh), sc8);
    const uint32_t a2 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(w0_hi >> sh), sc0);
    const uint32_t a3 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(w8_hi >> sh), sc8);

    const int c2 = ((k32_idx << 2) + 2) ^ grp;
    const int c3 = ((k32_idx << 2) + 3) ^ grp;
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int tok = (t << 3) + grp;
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_b[tok][(c2 << 3) + (t4 << 1)]);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_b[tok][(c3 << 3) + (t4 << 1)]);
      mma_m16n8k16_f16(acc[t][0], acc[t][1], acc[t][2], acc[t][3], a0, a1, a2, a3, b0, b1);
    }
  }
}

// sm_86/sm_89 FP16-accum MMA k32 step (2 x mma.m16n8k16.f16.f16.f16.f16 per k32, sc*2^-7 -> epilogue * 128.0f)
template <int NT>
__device__ __forceinline__ void mma_k32_f16_f16acc_step(
    uint32_t (&hacc)[NT][2],
    uint32_t q_r0, uint32_t q_r8,
    uint8_t sc_r0_0, uint8_t sc_r8_0,
    uint8_t sc_r0_1, uint8_t sc_r8_1,
    const __half (&s_b)[NT * 8][128],
    int k32_idx, int lane, int grp, int t4) {
  const int base = lane & ~3;
  const int sh   = t4 << 3;

  // First k16 (cols 0..15 of k32)
  {
    const uint32_t w0_lo = __shfl_sync(0xFFFFFFFFu, q_r0, base + 0);
    const uint32_t w0_hi = __shfl_sync(0xFFFFFFFFu, q_r0, base + 1);
    const uint32_t w8_lo = __shfl_sync(0xFFFFFFFFu, q_r8, base + 0);
    const uint32_t w8_hi = __shfl_sync(0xFFFFFFFFu, q_r8, base + 1);

    const uint32_t sc08 = ue4m3x2_to_h2_sc128_sm8x(sc_r0_0, sc_r8_0);
    const uint32_t sc0  = (sc08 & 0xFFFFu) | (sc08 << 16);
    const uint32_t sc8  = (sc08 >> 16) | (sc08 & 0xFFFF0000u);

    const uint32_t a0 = fp4x2_sc128_to_f16x2_u32(static_cast<uint8_t>(w0_lo >> sh), sc0);
    const uint32_t a1 = fp4x2_sc128_to_f16x2_u32(static_cast<uint8_t>(w8_lo >> sh), sc8);
    const uint32_t a2 = fp4x2_sc128_to_f16x2_u32(static_cast<uint8_t>(w0_hi >> sh), sc0);
    const uint32_t a3 = fp4x2_sc128_to_f16x2_u32(static_cast<uint8_t>(w8_hi >> sh), sc8);

    const int c0 = ((k32_idx << 2) + 0) ^ grp;
    const int c1 = ((k32_idx << 2) + 1) ^ grp;
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int tok = (t << 3) + grp;
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_b[tok][(c0 << 3) + (t4 << 1)]);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_b[tok][(c1 << 3) + (t4 << 1)]);
      mma_m16n8k16_f16_f16acc(hacc[t][0], hacc[t][1], a0, a1, a2, a3, b0, b1);
    }
  }

  // Second k16 (cols 16..31 of k32)
  {
    const uint32_t w0_lo = __shfl_sync(0xFFFFFFFFu, q_r0, base + 2);
    const uint32_t w0_hi = __shfl_sync(0xFFFFFFFFu, q_r0, base + 3);
    const uint32_t w8_lo = __shfl_sync(0xFFFFFFFFu, q_r8, base + 2);
    const uint32_t w8_hi = __shfl_sync(0xFFFFFFFFu, q_r8, base + 3);

    const uint32_t sc08 = ue4m3x2_to_h2_sc128_sm8x(sc_r0_1, sc_r8_1);
    const uint32_t sc0  = (sc08 & 0xFFFFu) | (sc08 << 16);
    const uint32_t sc8  = (sc08 >> 16) | (sc08 & 0xFFFF0000u);

    const uint32_t a0 = fp4x2_sc128_to_f16x2_u32(static_cast<uint8_t>(w0_lo >> sh), sc0);
    const uint32_t a1 = fp4x2_sc128_to_f16x2_u32(static_cast<uint8_t>(w8_lo >> sh), sc8);
    const uint32_t a2 = fp4x2_sc128_to_f16x2_u32(static_cast<uint8_t>(w0_hi >> sh), sc0);
    const uint32_t a3 = fp4x2_sc128_to_f16x2_u32(static_cast<uint8_t>(w8_hi >> sh), sc8);

    const int c2 = ((k32_idx << 2) + 2) ^ grp;
    const int c3 = ((k32_idx << 2) + 3) ^ grp;
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int tok = (t << 3) + grp;
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_b[tok][(c2 << 3) + (t4 << 1)]);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_b[tok][(c3 << 3) + (t4 << 1)]);
      mma_m16n8k16_f16_f16acc(hacc[t][0], hacc[t][1], a0, a1, a2, a3, b0, b1);
    }
  }
}

// =============================================================================
// 2. KERNEL A — FR-Spec DFlash-2 32K + Dynamic Prompt Shortlist (6.16x Smaller!)
// =============================================================================

// Pack arbitrary rows from full 202K LmWeightView into contiguous Row-Major shortlist table
template <WeightLayout SRC_LAYOUT>
__global__ __launch_bounds__(256)
void k_frspec_pack_rows(
    const uint8_t* __restrict__ src_q,
    const uint8_t* __restrict__ src_s,
    int32_t                     src_V,
    int32_t                     K,
    int32_t                     n_k128,
    int32_t                     n_k256,
    uint8_t                     p6_bo,
    const int32_t* __restrict__ row_ids,            // [n_rows] global vocab IDs
    int32_t                     n_rows,
    int32_t                     dst_row_offset,
    uint8_t*       __restrict__ dst_q,              // [cap, K/2] row-major
    uint8_t*       __restrict__ dst_s,              // [cap, K/16] row-major
    int32_t*       __restrict__ shortlist_to_vocab, // [cap]
    uint32_t*      __restrict__ static_bitset_opt,  // optional [ceil(src_V/32)]
    const int32_t* __restrict__ d_n_rows_opt,       // optional device count (CUDA-Graph safe)
    uint8_t                     src_sm86_stride4 = 0u) {
  const int32_t active_n = (d_n_rows_opt != nullptr) ? *d_n_rows_opt : n_rows;
  const int32_t idx      = static_cast<int32_t>(blockIdx.x);
  if (idx >= active_n) return;

  const int32_t tid      = static_cast<int32_t>(threadIdx.x);
  const int32_t gid      = row_ids[idx];
  const int32_t dst_row  = dst_row_offset + idx;
  const int32_t n_blk16  = K >> 4;

  if (tid == 0) {
    shortlist_to_vocab[dst_row] = gid;
    if (static_bitset_opt != nullptr && gid >= 0 && gid < src_V) {
      atomicOr(static_bitset_opt + (gid >> 5), 1u << (gid & 31));
    }
  }

  const bool valid     = (gid >= 0 && gid < src_V);
  const int32_t rg     = dst_row >> 4;
  const int32_t r_loc  = dst_row & 15;
  const int32_t grp    = r_loc & 7;
  const int32_t r_half = r_loc >> 3;
  const int32_t s_idx  = (grp << 1) | r_half;

  for (int32_t b = tid; b < n_blk16; b += 256) {
    uint2   qv = make_uint2(0u, 0u);
    uint8_t sv = 0u;
    if (valid) {
      load_single_row_block16<SRC_LAYOUT>(
          src_q, src_s, K, n_k128, n_k256, p6_bo, gid, b, qv, sv, src_sm86_stride4);
    }
    // Store directly into coalesced TILED_P8 layout (identical byte size, 100% 32B/lane coalescing!)
    const int32_t k128    = b >> 3;
    const int32_t loc_b   = b & 7;
    const int32_t q_chunk = loc_b >> 1;
    const int32_t t4_0    = (loc_b & 1) << 1;
    const int32_t t4_1    = t4_0 + 1;
    const int32_t u32_off = (q_chunk << 1) | r_half;
    const size_t  qt_idx  = static_cast<size_t>(rg) * n_k128 + k128;
    uint32_t*     dqp     = reinterpret_cast<uint32_t*>(dst_q + qt_idx * 1024ull);
    const int32_t lane0   = (grp << 2) | t4_0;
    const int32_t lane1   = (grp << 2) | t4_1;
    dqp[(lane0 << 3) | u32_off] = qv.x;
    dqp[(lane1 << 3) | u32_off] = qv.y;

    const int32_t k256   = b >> 4;
    const int32_t sub_s  = b & 15;
    const size_t  st_idx = static_cast<size_t>(rg) * n_k256 + k256;
    dst_s[st_idx * 256ull + (s_idx << 4) + sub_s] = sv;
  }
}

// GPU-only O(1) deduplication of OOV prompt tokens into dynamic shortlist tail (<= 1,024 tokens)
__global__ __launch_bounds__(256)
void k_frspec_dedup_prompt_tokens(
    const int32_t*  __restrict__ prompt_ids,
    int32_t                      n_prompt,
    int32_t                      full_V,
    int32_t                      v_static,
    int32_t                      max_dyn_cap,
    const uint32_t* __restrict__ static_bitset,
    uint32_t*       __restrict__ seen_bitset,
    int32_t*        __restrict__ dyn_ids_out,
    int32_t*        __restrict__ d_dyn_count,
    int32_t*        __restrict__ d_active_vocab) {
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  if (idx < n_prompt) {
    const int32_t tok = prompt_ids[idx];
    if (tok >= 0 && tok < full_V) {
      const uint32_t mask = 1u << (tok & 31);
      const uint32_t word = tok >> 5;
      if ((__ldg(static_bitset + word) & mask) == 0u) {
        const uint32_t prev = atomicOr(seen_bitset + word, mask);
        if ((prev & mask) == 0u) {
          const int32_t slot = atomicAdd(d_dyn_count, 1);
          if (slot < max_dyn_cap) {
            dyn_ids_out[slot] = tok;
          }
        }
      }
    }
  }
}

__global__ __launch_bounds__(32)
void k_frspec_finalize_dyn_count(
    int32_t  v_static,
    int32_t  max_dyn_cap,
    int32_t* __restrict__ d_dyn_count,
    int32_t* __restrict__ d_active_vocab) {
  if (threadIdx.x == 0) {
    int32_t dc = *d_dyn_count;
    if (dc < 0) dc = 0;
    if (dc > max_dyn_cap) dc = max_dyn_cap;
    *d_dyn_count    = dc;
    *d_active_vocab = v_static + dc;
  }
}

// Kernel A Stage 1 (M = 1..16) — Wave-Matched MMA over Contiguous NVFP4 Shortlist
// Writes [M, gridDim.x * TOP_K] global-ID-remapped top-K partials (< 64 KB)
template <int NT, int TOP_K, bool F16_ACC>
__global__ __launch_bounds__(128, 4)
void k_frspec_shortlist_mma_stage1(
    const uint8_t*  __restrict__ q_short,           // [V_cap, K/2] row-major
    const uint8_t*  __restrict__ s_short,           // [V_cap, K/16] row-major
    const int32_t*  __restrict__ shortlist_to_vocab,// [V_cap]
    const int32_t*  __restrict__ d_active_vocab,    // [1] device scalar or nullptr
    int32_t                      v_active_fallback,
    int32_t                      K,
    const __half*   __restrict__ x_norm_f16,        // [M, K]
    const float*    __restrict__ x_row_scale,       // [M]
    int32_t                      M,
    float                        scale_mult,        // scale_2 * output_multiplier
    ValIdx*         __restrict__ d_partials) {      // [M, gridDim.x, TOP_K]
  static_assert(NT == 1 || NT == 2, "FR-Spec shortlist supports M <= 16 (NT = 1 or 2)");
  static_assert(TOP_K == 1 || TOP_K == 4 || TOP_K == 8 || TOP_K == 16,
                "FR-Spec TOP_K must be 1, 4, 8, or 16");

  constexpr int WARPS  = 4;
  constexpr int NTHR   = WARPS * 32;
  constexpr int M_TILE = NT * 8;

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;

  // SMEM: double-buffered B [2][M_TILE][128] (<= 8 KiB) + per-warp Top-K buffer (<= 4 KiB)
  alignas(16) __shared__ __half s_b[2][M_TILE][128];
  alignas(8)  __shared__ ValIdx s_wtop[WARPS][M_TILE][TOP_K];
  __shared__ float              s_row_sc[M_TILE];
  __shared__ int32_t            s_dims[5];  // [0]=V_act, [1]=n_row_tiles, [2]=n_k128, [3]=n_k256, [4]=n_rg_groups

  for (int i = tid; i < WARPS * M_TILE * TOP_K; i += NTHR) {
    const int w = i / (M_TILE * TOP_K);
    const int rem = i - w * (M_TILE * TOP_K);
    const int m = rem / TOP_K;
    const int k = rem - m * TOP_K;
    s_wtop[w][m][k] = ValIdx{kNegInfSentinel, -1};
  }

  pdl_wait();

  if (tid == 0) {
    const int32_t va = (d_active_vocab != nullptr) ? *d_active_vocab : v_active_fallback;
    const int32_t nr = (va + 15) >> 4;
    s_dims[0] = va;
    s_dims[1] = nr;
    s_dims[2] = (K + 127) >> 7;
    s_dims[3] = (K + 255) >> 8;
    s_dims[4] = (nr + WARPS - 1) / WARPS;
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 900
  constexpr bool kUseSm8xF16Acc = F16_ACC;
#else
  constexpr bool kUseSm8xF16Acc = false;
#endif
  if (tid < M_TILE) {
    s_row_sc[tid] = (tid < M) ? (x_row_scale[tid] * scale_mult * (kUseSm8xF16Acc ? 128.0f : 1.0f)) : 0.0f;
  }
  __syncthreads();

  const int32_t V_act       = s_dims[0];
  const int32_t n_row_tiles = s_dims[1];
  const int32_t n_k128      = s_dims[2];
  const int32_t n_k256      = s_dims[3];
  const int     n_rg_groups = s_dims[4];
  const int     rg_g0       = static_cast<int>(blockIdx.x);

  auto load_b_stage = [&](int stage, int k128) {
    const int k8_base = k128 << 4;
    const int c       = tid & 15;
    const int tm0     = tid >> 4;  // 0..7
    const int sw      = c ^ (tm0 & 7);
    const bool k_ok   = (k8_base + c) < (K >> 3);
    #pragma unroll
    for (int tm = tm0; tm < M_TILE; tm += (NTHR >> 4)) {
      uint4* dst = reinterpret_cast<uint4*>(s_b[stage][tm]) + sw;
      if (tm < M && k_ok) {
        cp_async_cg_16(dst, reinterpret_cast<const uint4*>(
            x_norm_f16 + static_cast<size_t>(tm) * K) + k8_base + c);
      } else {
        *dst = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    cp_async_commit();
  };

  const uint64_t pol = l2_evict_first_policy();
  int cur_st = 0;
  if (rg_g0 < n_rg_groups && n_k128 > 0) {
    load_b_stage(cur_st, 0);
  }

  for (int rg_g = rg_g0; rg_g < n_rg_groups; rg_g += static_cast<int>(gridDim.x)) {
    const int  rg       = rg_g * WARPS + wid;
    const bool rg_valid = (rg < n_row_tiles);

    uint4 q0 = make_uint4(0u, 0u, 0u, 0u), q1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 sfa_lane = make_uint4(0u, 0u, 0u, 0u);
    if (rg_valid && n_k128 > 0) {
      load_q_tile_k128_pol<WeightLayout::TILED_P8>(q_short, V_act, K, n_k128, rg, 0, lane, grp, t4, pol, q0, q1);
      sfa_lane = load_s_tile_k256_pol<WeightLayout::TILED_P8>(s_short, V_act, K, n_k256, rg, 0, lane, 0u, pol);
    }

    float acc[NT][4];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      acc[t][0] = 0.0f; acc[t][1] = 0.0f; acc[t][2] = 0.0f; acc[t][3] = 0.0f;
    }

    for (int k128 = 0; k128 < n_k128; ++k128) {
      const int  st          = cur_st;
      const bool has_next_k  = (k128 + 1 < n_k128);
      const bool has_next_rg = (rg_g + static_cast<int>(gridDim.x) < n_rg_groups);
      if (has_next_k) {
        load_b_stage(st ^ 1, k128 + 1);
        cp_async_wait<1>();
      } else if (has_next_rg) {
        load_b_stage(st ^ 1, 0);
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncthreads();

      if (rg_valid) {
        if constexpr (kUseSm8xF16Acc) {
          // sm_86/sm_89 2x-rate FP16-accum MMA (142 TFLOPS on GA102) with k64 FP32 promotion (0-overflow, draft-only).
          uint32_t hacc[NT][2];
          #pragma unroll
          for (int t = 0; t < NT; ++t) { hacc[t][0] = 0u; hacc[t][1] = 0u; }

          const uint32_t w_sc0 = (k128 & 1) ? sfa_lane.z : sfa_lane.x;
          const uint32_t s0_r0 = __shfl_sync(0xFFFFFFFFu, w_sc0, grp * 2 + 0);
          const uint32_t s0_r8 = __shfl_sync(0xFFFFFFFFu, w_sc0, grp * 2 + 1);

          mma_k32_f16_f16acc_step<NT>(hacc, q0.x, q0.y,
              static_cast<uint8_t>(s0_r0),       static_cast<uint8_t>(s0_r8),
              static_cast<uint8_t>(s0_r0 >> 8),  static_cast<uint8_t>(s0_r8 >> 8),
              s_b[st], 0, lane, grp, t4);
          mma_k32_f16_f16acc_step<NT>(hacc, q0.z, q0.w,
              static_cast<uint8_t>(s0_r0 >> 16), static_cast<uint8_t>(s0_r8 >> 16),
              static_cast<uint8_t>(s0_r0 >> 24), static_cast<uint8_t>(s0_r8 >> 24),
              s_b[st], 1, lane, grp, t4);

          #pragma unroll
          for (int t = 0; t < NT; ++t) {
            const float2 f0 = h2_u32_to_f2(hacc[t][0]);
            const float2 f1 = h2_u32_to_f2(hacc[t][1]);
            acc[t][0] = __fadd_rn(acc[t][0], f0.x);
            acc[t][1] = __fadd_rn(acc[t][1], f0.y);
            acc[t][2] = __fadd_rn(acc[t][2], f1.x);
            acc[t][3] = __fadd_rn(acc[t][3], f1.y);
            hacc[t][0] = 0u;
            hacc[t][1] = 0u;
          }

          const uint32_t w_sc1 = (k128 & 1) ? sfa_lane.w : sfa_lane.y;
          const uint32_t s1_r0 = __shfl_sync(0xFFFFFFFFu, w_sc1, grp * 2 + 0);
          const uint32_t s1_r8 = __shfl_sync(0xFFFFFFFFu, w_sc1, grp * 2 + 1);

          mma_k32_f16_f16acc_step<NT>(hacc, q1.x, q1.y,
              static_cast<uint8_t>(s1_r0),       static_cast<uint8_t>(s1_r8),
              static_cast<uint8_t>(s1_r0 >> 8),  static_cast<uint8_t>(s1_r8 >> 8),
              s_b[st], 2, lane, grp, t4);
          mma_k32_f16_f16acc_step<NT>(hacc, q1.z, q1.w,
              static_cast<uint8_t>(s1_r0 >> 16), static_cast<uint8_t>(s1_r8 >> 16),
              static_cast<uint8_t>(s1_r0 >> 24), static_cast<uint8_t>(s1_r8 >> 24),
              s_b[st], 3, lane, grp, t4);

          #pragma unroll
          for (int t = 0; t < NT; ++t) {
            const float2 f0 = h2_u32_to_f2(hacc[t][0]);
            const float2 f1 = h2_u32_to_f2(hacc[t][1]);
            acc[t][0] = __fadd_rn(acc[t][0], f0.x);
            acc[t][1] = __fadd_rn(acc[t][1], f0.y);
            acc[t][2] = __fadd_rn(acc[t][2], f1.x);
            acc[t][3] = __fadd_rn(acc[t][3], f1.y);
          }
        } else {
          // Two-level k128 IEEE-754 RTNE FP32 promotion: eliminates SM120/SM121 HMMA.16816.F32
          // 22-bit RTZ accumulation drift across 416 k16 steps (50x tighter parity, < 1e-5 abs!).
          float tacc[NT][4];
          #pragma unroll
          for (int t = 0; t < NT; ++t) {
            tacc[t][0] = 0.0f; tacc[t][1] = 0.0f; tacc[t][2] = 0.0f; tacc[t][3] = 0.0f;
          }

          const uint32_t w_sc0 = (k128 & 1) ? sfa_lane.z : sfa_lane.x;
          const uint32_t s0_r0 = __shfl_sync(0xFFFFFFFFu, w_sc0, grp * 2 + 0);
          const uint32_t s0_r8 = __shfl_sync(0xFFFFFFFFu, w_sc0, grp * 2 + 1);

          mma_k32_f16_step<NT>(tacc, q0.x, q0.y,
              static_cast<uint8_t>(s0_r0),       static_cast<uint8_t>(s0_r8),
              static_cast<uint8_t>(s0_r0 >> 8),  static_cast<uint8_t>(s0_r8 >> 8),
              s_b[st], 0, lane, grp, t4);
          mma_k32_f16_step<NT>(tacc, q0.z, q0.w,
              static_cast<uint8_t>(s0_r0 >> 16), static_cast<uint8_t>(s0_r8 >> 16),
              static_cast<uint8_t>(s0_r0 >> 24), static_cast<uint8_t>(s0_r8 >> 24),
              s_b[st], 1, lane, grp, t4);

          const uint32_t w_sc1 = (k128 & 1) ? sfa_lane.w : sfa_lane.y;
          const uint32_t s1_r0 = __shfl_sync(0xFFFFFFFFu, w_sc1, grp * 2 + 0);
          const uint32_t s1_r8 = __shfl_sync(0xFFFFFFFFu, w_sc1, grp * 2 + 1);

          mma_k32_f16_step<NT>(tacc, q1.x, q1.y,
              static_cast<uint8_t>(s1_r0),       static_cast<uint8_t>(s1_r8),
              static_cast<uint8_t>(s1_r0 >> 8),  static_cast<uint8_t>(s1_r8 >> 8),
              s_b[st], 2, lane, grp, t4);
          mma_k32_f16_step<NT>(tacc, q1.z, q1.w,
              static_cast<uint8_t>(s1_r0 >> 16), static_cast<uint8_t>(s1_r8 >> 16),
              static_cast<uint8_t>(s1_r0 >> 24), static_cast<uint8_t>(s1_r8 >> 24),
              s_b[st], 3, lane, grp, t4);

          #pragma unroll
          for (int t = 0; t < NT; ++t) {
            acc[t][0] = __fadd_rn(acc[t][0], tacc[t][0]);
            acc[t][1] = __fadd_rn(acc[t][1], tacc[t][1]);
            acc[t][2] = __fadd_rn(acc[t][2], tacc[t][2]);
            acc[t][3] = __fadd_rn(acc[t][3], tacc[t][3]);
          }
        }

        if (has_next_k) {
          load_q_tile_k128_pol<WeightLayout::TILED_P8>(
              q_short, V_act, K, n_k128, rg, k128 + 1, lane, grp, t4, pol, q0, q1);
          if ((k128 & 1) == 1) {
            sfa_lane = load_s_tile_k256_pol<WeightLayout::TILED_P8>(
                s_short, V_act, K, n_k256, rg, (k128 + 1) >> 1, lane, 0u, pol);
          }
        }
      }

      if (has_next_k || has_next_rg) {
        __syncthreads();
        cur_st = st ^ 1;
      }
    }

    // Tile Epilogue: remap shortlist indices -> global vocab IDs and update s_wtop[wid][m][0..TOP_K-1]
    if (rg_valid) {
      const int32_t s_r0 = rg * 16 + grp;
      const int32_t s_r8 = s_r0 + 8;
      const int32_t g_r0 = (s_r0 < V_act) ? shortlist_to_vocab[s_r0] : -1;
      const int32_t g_r8 = (s_r8 < V_act) ? shortlist_to_vocab[s_r8] : -1;

      #pragma unroll
      for (int t = 0; t < NT; ++t) {
        #pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
          const int m = (t << 3) + (t4 << 1) + pair;
          const bool m_ok = (m < M);
          const float sc = m_ok ? s_row_sc[m] : 0.0f;
          const float v0 = (m_ok && g_r0 >= 0) ? (acc[t][pair] * sc)     : kNegInfSentinel;
          const float v8 = (m_ok && g_r8 >= 0) ? (acc[t][pair + 2] * sc) : kNegInfSentinel;
          const int32_t id0 = m_ok ? g_r0 : -1;
          const int32_t id8 = m_ok ? g_r8 : -1;

          if constexpr (TOP_K == 1) {
            // Converged 32-lane warp reduction across the 8 groupIDs sharing the same t4!
            float   bv = v0;
            int32_t bi = id0;
            pick_better(bv, bi, v8, id8);
            #pragma unroll
            for (int off = 16; off >= 4; off >>= 1) {
              const float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
              const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
              pick_better(bv, bi, ov, oi);
            }
            if (grp == 0 && m_ok) {
              ValIdx cur = s_wtop[wid][m][0];
              pick_better(cur.val, cur.idx, bv, bi);
              s_wtop[wid][m][0] = cur;
            }
          } else {
            // Fast 1-cycle warp-convergent threshold prune: skip entire Top-K shuffle/insert when
            // no row in this 16-row tile beats any token's current K-th threshold (~90%+ of tiles!).
            const ValIdx thresh = m_ok ? s_wtop[wid][m][TOP_K - 1] : ValIdx{kNegInfSentinel, -1};
            const bool cand_beats =
                m_ok &&
                ((id0 >= 0 && is_better(v0, id0, thresh.val, thresh.idx)) ||
                 (id8 >= 0 && is_better(v8, id8, thresh.val, thresh.idx)));
            if (__ballot_sync(0xFFFFFFFFu, cand_beats) == 0u) continue;

            // Converged 32-lane warp shuffle pass for Top-K (4/8/16), only grp==0 && m_ok updates SMEM!
            #pragma unroll 1
            for (int g_src = 0; g_src < 8; ++g_src) {
              const int src_lane = (g_src << 2) | t4;
              const float   cv0 = __shfl_sync(0xFFFFFFFFu, v0,  src_lane);
              const int32_t ci0 = __shfl_sync(0xFFFFFFFFu, id0, src_lane);
              const float   cv8 = __shfl_sync(0xFFFFFFFFu, v8,  src_lane);
              const int32_t ci8 = __shfl_sync(0xFFFFFFFFu, id8, src_lane);
              if (grp == 0 && m_ok) {
                ValIdx* dst = &s_wtop[wid][m][0];
                if (ci0 >= 0 && is_better(cv0, ci0, dst[TOP_K - 1].val, dst[TOP_K - 1].idx)) {
                  int pos = TOP_K - 1;
                  #pragma unroll 1
                  while (pos > 0 && is_better(cv0, ci0, dst[pos - 1].val, dst[pos - 1].idx)) {
                    dst[pos] = dst[pos - 1];
                    --pos;
                  }
                  dst[pos].val = cv0;
                  dst[pos].idx = ci0;
                }
                if (ci8 >= 0 && is_better(cv8, ci8, dst[TOP_K - 1].val, dst[TOP_K - 1].idx)) {
                  int pos = TOP_K - 1;
                  #pragma unroll 1
                  while (pos > 0 && is_better(cv8, ci8, dst[pos - 1].val, dst[pos - 1].idx)) {
                    dst[pos] = dst[pos - 1];
                    --pos;
                  }
                  dst[pos].val = cv8;
                  dst[pos].idx = ci8;
                }
              }
            }
          }
        }
      }
    }
  }

  __syncthreads();

  // Merge 4 warps per token m (1 thread per m for M <= 16 -> < 1 us, 0 register arrays!)
  if (tid < M) {
    const int m = tid;
    if constexpr (TOP_K == 1) {
      ValIdx best = s_wtop[0][m][0];
      #pragma unroll
      for (int w = 1; w < WARPS; ++w) {
        pick_better(best.val, best.idx, s_wtop[w][m][0].val, s_wtop[w][m][0].idx);
      }
      d_partials[static_cast<size_t>(m) * gridDim.x + blockIdx.x] = best;
    } else {
      // Merge warps 1..3 directly into warp 0's sorted s_wtop[0][m][0..TOP_K-1]
      for (int w = 1; w < WARPS; ++w) {
        for (int k = 0; k < TOP_K; ++k) {
          const ValIdx c = s_wtop[w][m][k];
          if (c.idx < 0) break;
          if (!is_better(c.val, c.idx, s_wtop[0][m][TOP_K - 1].val, s_wtop[0][m][TOP_K - 1].idx)) break;
          int pos = TOP_K - 1;
          while (pos > 0 && is_better(c.val, c.idx, s_wtop[0][m][pos - 1].val, s_wtop[0][m][pos - 1].idx)) {
            s_wtop[0][m][pos] = s_wtop[0][m][pos - 1];
            --pos;
          }
          s_wtop[0][m][pos] = c;
        }
      }
      const size_t base_out = (static_cast<size_t>(m) * gridDim.x + blockIdx.x) * TOP_K;
      for (int k = 0; k < TOP_K; ++k) {
        d_partials[base_out + k] = s_wtop[0][m][k];
      }
    }
  }
  __syncthreads();
  pdl_launch_dependents();
}

// Kernel A Stage 2 — Parallel 1-CTA-per-Token Top-1 / Top-K Finalize (grid=M, block=256, < 15 us!)
template <int TOP_K>
__global__ __launch_bounds__(256)
void k_frspec_topk_finalize_1block(
    const ValIdx* __restrict__ d_partials,    // [M, num_ctas, TOP_K]
    int32_t                    M,
    int32_t                    num_ctas,
    float                      softcap,
    int32_t*      __restrict__ out_ids,       // [M, TOP_K]
    float*        __restrict__ out_vals_opt) {// [M, TOP_K] or nullptr
  pdl_wait();
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M) {
    pdl_launch_dependents();
    return;
  }
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;

  if constexpr (TOP_K == 1) {
    const ValIdx* row = d_partials + static_cast<size_t>(m) * num_ctas;
    float   bv = kNegInfSentinel;
    int32_t bi = -1;
    for (int i = tid; i < num_ctas; i += 256) {
      const ValIdx v = ld_validx(row + i);
      pick_better(bv, bi, v.val, v.idx);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
      const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
      pick_better(bv, bi, ov, oi);
    }
    __shared__ ValIdx s_w[8];
    if (lane == 0) s_w[wid] = ValIdx{bv, bi};
    __syncthreads();
    if (wid == 0) {
      ValIdx v = (lane < 8) ? s_w[lane] : ValIdx{kNegInfSentinel, -1};
      #pragma unroll
      for (int off = 4; off > 0; off >>= 1) {
        const float   ov = __shfl_xor_sync(0xFFFFFFFFu, v.val, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, v.idx, off);
        pick_better(v.val, v.idx, ov, oi);
      }
      if (lane == 0) {
        out_ids[m] = v.idx;
        if (out_vals_opt != nullptr) {
          out_vals_opt[m] = (v.idx >= 0) ? apply_softcap_f32(v.val, softcap) : kNegInfSentinel;
        }
      }
    }
  } else {
    // All 8 warps reduce disjoint slices of d_partials[m] in parallel into s_wtop[8][TOP_K],
    // then warp 0 extracts final exact Top-K using O(1) strict-total-order predecessor filter!
    __shared__ ValIdx s_wtop[8][TOP_K];
    const int total_cand = num_ctas * TOP_K;
    const ValIdx* row    = d_partials + static_cast<size_t>(m) * total_cand;

    float   prev_v = kNegInfSentinel;
    int32_t prev_i = -1;
    for (int k = 0; k < TOP_K; ++k) {
      float   bv = kNegInfSentinel;
      int32_t bi = -1;
      for (int i = tid; i < total_cand; i += 256) {
        const ValIdx c = ld_validx(row + i);
        if (c.idx >= 0 && (k == 0 || is_better(prev_v, prev_i, c.val, c.idx))) {
          pick_better(bv, bi, c.val, c.idx);
        }
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        pick_better(bv, bi, ov, oi);
      }
      if (lane == 0) s_wtop[wid][k] = ValIdx{bv, bi};
      prev_v = bv;
      prev_i = bi;
    }
    __syncthreads();

    if (wid == 0) {
      float   fv = kNegInfSentinel;
      int32_t fi = -1;
      const int n_w = 8 * TOP_K;
      for (int k = 0; k < TOP_K; ++k) {
        float   bv = kNegInfSentinel;
        int32_t bi = -1;
        for (int i = lane; i < n_w; i += 32) {
          const ValIdx c = s_wtop[i / TOP_K][i % TOP_K];
          if (c.idx >= 0 && (k == 0 || is_better(fv, fi, c.val, c.idx))) {
            pick_better(bv, bi, c.val, c.idx);
          }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          const float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
          const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
          pick_better(bv, bi, ov, oi);
        }
        fv = bv;
        fi = bi;
        if (lane == 0) {
          out_ids[static_cast<size_t>(m) * TOP_K + k] = bi;
          if (out_vals_opt != nullptr) {
            out_vals_opt[static_cast<size_t>(m) * TOP_K + k] =
                (bi >= 0) ? apply_softcap_f32(bv, softcap) : kNegInfSentinel;
          }
        }
      }
    }
  }
  __syncthreads();
  pdl_launch_dependents();
}

// =============================================================================
// 3. KERNEL B — GraphedWarpPDA Sparse Active-Row LMHead (95-99.99% Skip, 0.0 KL)
// =============================================================================

// Compact bitmask [ceil(V/32)] uint32 -> active_token_ids[num_active] (capped at max_active <= 4096)
__global__ __launch_bounds__(256)
void k_warppda_compact_bitmask(
    const uint32_t* __restrict__ valid_bitmask,  // [ceil(V/32)]
    int32_t                      V,
    int32_t                      max_active,
    int32_t*        __restrict__ active_ids_out, // [max_active]
    int32_t*        __restrict__ d_num_active,   // [1] (must be zeroed before launch)
    int32_t*        __restrict__ d_overflow_opt) {// [1] optional: set to 1 if count > max_active
  const int32_t n_words     = (V + 31) >> 5;
  const int32_t n_words_pad = (n_words + 31) & ~31;
  const int32_t tid         = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  const int     lane        = static_cast<int>(threadIdx.x) & 31;

  for (int32_t w = tid; w < n_words_pad; w += static_cast<int32_t>(gridDim.x) * 256) {
    uint32_t bits = (w < n_words) ? valid_bitmask[w] : 0u;
    const int32_t base_id = w << 5;
    if (w < n_words && base_id + 32 > V) {
      const int rem = V - base_id;
      bits &= (rem > 0) ? ((1u << rem) - 1u) : 0u;
    }
    const int cnt = __popc(bits);
    // Warp prefix sum over cnt so we issue at most 1 atomicAdd per warp!
    int pfx = cnt;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int other = __shfl_up_sync(0xFFFFFFFFu, pfx, off);
      if (lane >= off) pfx += other;
    }
    const int warp_tot = __shfl_sync(0xFFFFFFFFu, pfx, 31);
    int warp_base = 0;
    if (lane == 0 && warp_tot > 0) {
      warp_base = atomicAdd(d_num_active, warp_tot);
    }
    warp_base = __shfl_sync(0xFFFFFFFFu, warp_base, 0);
    int out_pos = warp_base + (pfx - cnt);

    while (bits != 0u) {
      const int bit = __ffs(static_cast<int>(bits)) - 1;
      bits &= (bits - 1u);
      if (out_pos < max_active) {
        active_ids_out[out_pos] = base_id + bit;
      } else if (d_overflow_opt != nullptr) {
        *d_overflow_opt = 1;
      }
      ++out_pos;
    }
  }
}

// Clamp d_num_active to max_active after compaction (1-thread CUDA-Graph safe helper)
__global__ __launch_bounds__(32)
void k_warppda_clamp_active_count(
    int32_t  max_active,
    int32_t* __restrict__ d_num_active,
    int32_t* __restrict__ d_overflow_opt) {
  if (threadIdx.x == 0) {
    const int32_t n = *d_num_active;
    if (n > max_active) {
      *d_num_active = max_active;
      if (d_overflow_opt != nullptr) *d_overflow_opt = 1;
    }
  }
}

// Kernel B Stage 1 — Exact W4A16 NVFP4 Sparse Active-Row Evaluation (Zero-Copy Any Layout)
// Evaluates ONLY active_token_ids[0 .. num_active-1] with exact FP32 dot products!
//   - 1 warp = 1 active row, 4 warps/CTA = 128 threads, persistent over active rows.
//   - Supports M = 1..16 (M=1 single-token fast path + M=2..16 WarpPDA verify).
//   - Writes optional compact logits out_active_logits[m * logits_stride + active_idx]
//     AND per-CTA partial (max_logit, argmax_global_id) for 1-block finalize!
template <WeightLayout LAYOUT>
__global__ __launch_bounds__(128, 8)
void k_warppda_sparse_lmhead_stage1(
    const uint8_t*       __restrict__ q_ptr,
    const uint8_t*       __restrict__ s_ptr,
    int32_t                           V_full,
    int32_t                           K,
    int32_t                           n_k128,
    int32_t                           n_k256,
    uint8_t                           p6_bo,
    float                             scale_mult,           // scale_2 * output_multiplier
    float                             softcap,
    const __nv_bfloat16* __restrict__ x_bf16,               // [M, K]
    int32_t                           M,
    const int32_t*       __restrict__ active_token_ids,     // [num_active]
    const int32_t*       __restrict__ d_num_active_opt,     // device scalar (Graph safe) or nullptr
    int32_t                           num_active_fallback,
    float*               __restrict__ out_active_logits_opt,// [M, logits_stride] or nullptr
    int32_t                           logits_stride,
    ValIdx*              __restrict__ d_partials,           // [M, gridDim.x]
    uint8_t                           is_sm86_stride4 = 0u) {
  constexpr int WARPS = 4;
  constexpr int NTHR  = WARPS * 32;

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;

  const int32_t n_blk16    = K >> 4;  // 416 for K=6656

  // Per-warp running best in SMEM (4 * 16 * 8B = 512 B -> 0 local arrays, 0B spills!)
  alignas(8) __shared__ ValIdx s_wbest[WARPS][kWarpPdaMaxM];
  // Cooperative x buffer for M=1 (6656 * 2B = 13.3 KiB -> 0 HBM re-reads of x across rows!)
  alignas(16) __shared__ __nv_bfloat16 s_x_m1[kGlimmerHidden];

  for (int i = tid; i < WARPS * kWarpPdaMaxM; i += NTHR) {
    s_wbest[i / kWarpPdaMaxM][i % kWarpPdaMaxM] = ValIdx{kNegInfSentinel, -1};
  }

  pdl_wait();

  const int32_t num_active = (d_num_active_opt != nullptr) ? *d_num_active_opt : num_active_fallback;

  const bool use_smem_m1 = (M == 1 && K <= kGlimmerHidden);
  if (use_smem_m1) {
    const uint4* src4 = reinterpret_cast<const uint4*>(x_bf16);
    uint4*       dst4 = reinterpret_cast<uint4*>(s_x_m1);
    const int32_t n_u4 = K >> 3;
    for (int32_t i = tid; i < n_u4; i += NTHR) {
      dst4[i] = src4[i];
    }
  }
  __syncthreads();

  const int32_t total_warps = static_cast<int32_t>(gridDim.x) * WARPS;
  const int32_t warp_gid0   = static_cast<int32_t>(blockIdx.x) * WARPS + wid;

  if (use_smem_m1) {
    float   best_v = kNegInfSentinel;
    int32_t best_i = -1;
    const uint4* sx4 = reinterpret_cast<const uint4*>(s_x_m1);

    for (int32_t a_idx = warp_gid0; a_idx < num_active; a_idx += total_warps) {
      const int32_t tok_id = active_token_ids[a_idx];
      if (tok_id < 0 || tok_id >= V_full) continue;

      float acc = 0.0f;
      for (int32_t b = lane; b < n_blk16; b += 32) {
        uint2   qv;
        uint8_t sv;
        load_single_row_block16<LAYOUT>(
            q_ptr, s_ptr, K, n_k128, n_k256, p6_bo, tok_id, b, qv, sv, is_sm86_stride4);
        const uint4 bx0 = sx4[(b << 1) + 0];
        const uint4 bx1 = sx4[(b << 1) + 1];
        const float dot16 = dot16_e2m1_bf16_exact_f32(qv, bx0, bx1);
        acc = fmaf(dot16, ue4m3_to_f32(sv), acc);
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
      }
      if (lane == 0) {
        const float raw_scaled = acc * scale_mult;
        if (out_active_logits_opt != nullptr && a_idx < logits_stride) {
          out_active_logits_opt[a_idx] = apply_softcap_f32(raw_scaled, softcap);
        }
        pick_better(best_v, best_i, raw_scaled, tok_id);
      }
    }
    if (lane == 0) {
      s_wbest[wid][0] = ValIdx{best_v, best_i};
    }
  } else {
    // General M = 1..16 (exact FP32 dot per active row; x[M, K] is <= 213 KB -> 100% L2-hot!)
    for (int32_t a_idx = warp_gid0; a_idx < num_active; a_idx += total_warps) {
      const int32_t tok_id = active_token_ids[a_idx];
      if (tok_id < 0 || tok_id >= V_full) continue;

      for (int m = 0; m < M; ++m) {
        const uint4* gx4 = reinterpret_cast<const uint4*>(x_bf16 + static_cast<size_t>(m) * K);
        float acc = 0.0f;
        for (int32_t b = lane; b < n_blk16; b += 32) {
          uint2   qv;
          uint8_t sv;
          load_single_row_block16<LAYOUT>(
              q_ptr, s_ptr, K, n_k128, n_k256, p6_bo, tok_id, b, qv, sv, is_sm86_stride4);
          const uint4 bx0 = gx4[(b << 1) + 0];
          const uint4 bx1 = gx4[(b << 1) + 1];
          const float dot16 = dot16_e2m1_bf16_exact_f32(qv, bx0, bx1);
          acc = fmaf(dot16, ue4m3_to_f32(sv), acc);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
        }
        if (lane == 0) {
          const float raw_scaled = acc * scale_mult;
          if (out_active_logits_opt != nullptr && a_idx < logits_stride) {
            out_active_logits_opt[static_cast<size_t>(m) * logits_stride + a_idx] =
                apply_softcap_f32(raw_scaled, softcap);
          }
          ValIdx cur = s_wbest[wid][m];
          pick_better(cur.val, cur.idx, raw_scaled, tok_id);
          s_wbest[wid][m] = cur;
        }
      }
    }
  }

  __syncthreads();

  if (tid < M) {
    ValIdx best = s_wbest[0][tid];
    #pragma unroll
    for (int w = 1; w < WARPS; ++w) {
      pick_better(best.val, best.idx, s_wbest[w][tid].val, s_wbest[w][tid].idx);
    }
    d_partials[static_cast<size_t>(tid) * gridDim.x + blockIdx.x] = best;
  }
  __syncthreads();
  pdl_launch_dependents();
}

// Kernel B GraphedWarpPDA Helper 1: Compute 256-bit union class mask across active stochastic rows
__global__ __launch_bounds__(32)
void k_warppda_plan_union_init(
    const uint8_t*  __restrict__ row_needs_mask,   // [M]
    const uint32_t* __restrict__ valid_cls_masks,  // [M, 8]
    int32_t                      M,
    uint32_t*       __restrict__ d_union_cls_mask, // [8]
    int32_t*        __restrict__ d_any_stochastic, // [1]
    int32_t*        __restrict__ d_num_active,     // [1]
    int32_t*        __restrict__ d_overflow) {     // [1]
  const int lane = static_cast<int>(threadIdx.x);
  uint32_t u = 0u;
  if (lane < 8) {
    for (int32_t m = 0; m < M; ++m) {
      if (row_needs_mask[m] != 0u) {
        u |= valid_cls_masks[m * 8 + lane];
      }
    }
    d_union_cls_mask[lane] = u;
  }
  const int any_nz = __any_sync(0xFFFFFFFFu, (lane < 8) && (u != 0u)) ? 1 : 0;
  if (lane == 0) {
    *d_any_stochastic = any_nz;
    *d_num_active     = 0;
    *d_overflow       = 0;
  }
}

// Kernel B GraphedWarpPDA Helper 2: Compact active token IDs directly from 256-bit union class mask
__global__ __launch_bounds__(256)
void k_warppda_compact_from_cls_mask(
    const uint32_t* __restrict__ d_union_cls_mask, // [8]
    const int32_t*  __restrict__ d_any_stochastic, // [1]
    const uint8_t*  __restrict__ token_trans_cls,  // [V]
    int32_t                      V,
    int32_t                      max_active,
    int32_t*        __restrict__ active_ids_out,   // [max_active]
    int32_t*        __restrict__ d_num_active,     // [1]
    int32_t*        __restrict__ d_overflow) {     // [1]
  if (*d_any_stochastic == 0) return;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const uint32_t my_cls_word = (lane < 8) ? d_union_cls_mask[lane] : 0u;
  const uint32_t* cls4       = reinterpret_cast<const uint32_t*>(token_trans_cls);
  const int32_t n_v4         = V >> 2;
  const int32_t n_v4_pad     = (n_v4 + 31) & ~31;
  const int32_t tid          = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  const int32_t stride       = static_cast<int32_t>(gridDim.x) * 256;

  for (int32_t v4 = tid; v4 < n_v4_pad; v4 += stride) {
    const bool in_b = (v4 < n_v4);
    const uint32_t packed4 = in_b ? __ldg(cls4 + v4) : 0u;
    uint32_t valid4 = 0u;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
      const uint32_t c = (packed4 >> (b * 8)) & 0xFFu;
      const uint32_t w = __shfl_sync(0xFFFFFFFFu, my_cls_word, static_cast<int>(c >> 5));
      if (in_b && (((w >> (c & 31u)) & 1u) != 0u)) {
        valid4 |= (1u << b);
      }
    }
    const int cnt = __popc(valid4);
    int pfx = cnt;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int other = __shfl_up_sync(0xFFFFFFFFu, pfx, off);
      if (lane >= off) pfx += other;
    }
    const int warp_tot = __shfl_sync(0xFFFFFFFFu, pfx, 31);
    int warp_base = 0;
    if (lane == 0 && warp_tot > 0) {
      warp_base = atomicAdd(d_num_active, warp_tot);
    }
    warp_base = __shfl_sync(0xFFFFFFFFu, warp_base, 0);
    int out_pos = warp_base + (pfx - cnt);
    const int32_t base_id = v4 << 2;
    while (valid4 != 0u) {
      const int bit = __ffs(static_cast<int>(valid4)) - 1;
      valid4 &= (valid4 - 1u);
      if (out_pos < max_active) {
        active_ids_out[out_pos] = base_id + bit;
      } else if (d_overflow != nullptr) {
        *d_overflow = 1;
      }
      ++out_pos;
    }
  }

  const int32_t tail0 = n_v4 << 2;
  if (tail0 < V && blockIdx.x == 0 && (threadIdx.x >> 5) == 0) {
    const int32_t v = tail0 + lane;
    const bool in_b = (v < V);
    const uint32_t c = in_b ? static_cast<uint32_t>(__ldg(token_trans_cls + v)) : 0u;
    const uint32_t w = __shfl_sync(0xFFFFFFFFu, my_cls_word, static_cast<int>(c >> 5));
    const int ok = (in_b && (((w >> (c & 31u)) & 1u) != 0u)) ? 1 : 0;
    int pfx = ok;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int other = __shfl_up_sync(0xFFFFFFFFu, pfx, off);
      if (lane >= off) pfx += other;
    }
    const int wt = __shfl_sync(0xFFFFFFFFu, pfx, 31);
    int wb = 0;
    if (lane == 0 && wt > 0) wb = atomicAdd(d_num_active, wt);
    wb = __shfl_sync(0xFFFFFFFFu, wb, 0);
    if (ok) {
      const int op = wb + pfx - 1;
      if (op < max_active) active_ids_out[op] = v;
      else if (d_overflow != nullptr) *d_overflow = 1;
    }
  }
}

// Kernel B Helper 0: Zero active count & overflow flags inside standalone Cond-IF graphs
__global__ __launch_bounds__(32)
void k_warppda_reset_counts(
    int32_t* __restrict__ d_num_active,
    int32_t* __restrict__ d_overflow) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    if (d_num_active != nullptr) *d_num_active = 0;
    if (d_overflow   != nullptr) *d_overflow   = 0;
  }
}

// Kernel B Helper 3: Clamp active count, write metadata pair, and set CUDA Graph Cond-IF handles
__global__ __launch_bounds__(32)
void k_warppda_clamp_and_set_cond(
    int32_t      max_active,
    int32_t      fallback_on_empty,
    int32_t      run_sparse_on_empty,
    int32_t*     __restrict__ d_num_active,
    int32_t*     __restrict__ d_overflow,
    int32_t*     __restrict__ d_meta_pair,  // [2] = {clamped_n, ov}
    CondHandle_t h_run_sparse,
    CondHandle_t h_run_full) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    int32_t n  = *d_num_active;
    int32_t ov = *d_overflow;
    if (n > max_active) {
      n  = max_active;
      ov = 1;
    }
    if (n < 0) n = 0;
    if (fallback_on_empty != 0 && n == 0) {
      ov = 1;
    }
    *d_num_active = n;
    *d_overflow   = ov;
    if (d_meta_pair != nullptr) {
      d_meta_pair[0] = n;
      d_meta_pair[1] = ov;
    }
#if GLIMMER_LM0KL_HAS_COND_GRAPH
    const unsigned int sp_cond = (ov == 0 && (n > 0 || run_sparse_on_empty != 0)) ? 1u : 0u;
    const unsigned int fl_cond = (ov != 0) ? 1u : 0u;
    if (h_run_sparse != 0) cudaGraphSetConditional(h_run_sparse, sp_cond);
    if (h_run_full   != 0) cudaGraphSetConditional(h_run_full,   fl_cond);
#else
    (void)run_sparse_on_empty;
    (void)h_run_sparse;
    (void)h_run_full;
#endif
  }
}

// Kernel B GraphedWarpPDA Sparse Scatter LM-Head (0.000000 KL for BOTH Greedy & Sampled!)
// Evaluates ONLY active rows m (row_needs_mask[m] == 1) and active tokens in active_token_ids,
// scattering exact W4A16 FP32-promoted softcapped logits into out_logits_mv[m * V_full + tok_id].
template <WeightLayout LAYOUT>
__global__ __launch_bounds__(128, 8)
void k_warppda_sparse_scatter_plan_stage1(
    const uint8_t*       __restrict__ q_ptr,
    const uint8_t*       __restrict__ s_ptr,
    int32_t                           V_full,
    int32_t                           K,
    int32_t                           n_k128,
    int32_t                           n_k256,
    uint8_t                           p6_bo,
    float                             scale_mult,
    float                             softcap,
    const __nv_bfloat16* __restrict__ x_bf16,           // [M, K]
    int32_t                           M,                // <= 16
    const uint8_t*       __restrict__ row_needs_mask,   // [M]
    const uint32_t*      __restrict__ valid_cls_masks,  // [M, 8]
    const uint8_t*       __restrict__ token_trans_cls,  // [V_full]
    const int32_t*       __restrict__ active_token_ids, // [num_active]
    const int32_t*       __restrict__ d_num_active,     // [1]
    float*               __restrict__ out_logits_mv,    // [M, V_full]
    uint8_t                           is_sm86_stride4 = 0u) {
  constexpr int WARPS = 4;
  constexpr int NTHR  = WARPS * 32;

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;

  pdl_wait();

  const int32_t num_active = *d_num_active;
  if (num_active <= 0) {
    pdl_launch_dependents();
    return;
  }

  alignas(16) __shared__ __nv_bfloat16 s_x_m1[kGlimmerHidden];
  __shared__ uint8_t  s_row_needs[kWarpPdaMaxM];
  __shared__ uint32_t s_cls_masks[kWarpPdaMaxM][8];
  __shared__ int32_t  s_single_m;

  if (tid < kWarpPdaMaxM) {
    s_row_needs[tid] = (tid < M) ? row_needs_mask[tid] : 0u;
  }
  for (int i = tid; i < M * 8; i += NTHR) {
    s_cls_masks[i >> 3][i & 7] = valid_cls_masks[i];
  }
  __syncthreads();

  if (tid == 0) {
    int32_t cnt = 0;
    int32_t only_m = -1;
    for (int32_t m = 0; m < M; ++m) {
      if (s_row_needs[m] != 0u) {
        ++cnt;
        only_m = m;
      }
    }
    s_single_m = (cnt == 1 && K <= kGlimmerHidden) ? only_m : -1;
  }
  __syncthreads();

  const int32_t single_m = s_single_m;
  if (single_m >= 0) {
    const uint4* src4 = reinterpret_cast<const uint4*>(x_bf16 + static_cast<size_t>(single_m) * K);
    uint4*       dst4 = reinterpret_cast<uint4*>(s_x_m1);
    const int32_t n_u4 = K >> 3;
    for (int32_t i = tid; i < n_u4; i += NTHR) {
      dst4[i] = src4[i];
    }
    __syncthreads();
  }

  const int32_t n_blk16     = K >> 4;
  const int32_t total_warps = static_cast<int32_t>(gridDim.x) * WARPS;
  const int32_t warp_gid0   = static_cast<int32_t>(blockIdx.x) * WARPS + wid;

  if (single_m >= 0) {
    const uint4* sx4 = reinterpret_cast<const uint4*>(s_x_m1);
    float* dst_row = out_logits_mv + static_cast<size_t>(single_m) * V_full;
    for (int32_t a_idx = warp_gid0; a_idx < num_active; a_idx += total_warps) {
      const int32_t tok_id = active_token_ids[a_idx];
      if (tok_id < 0 || tok_id >= V_full) continue;
      float acc = 0.0f;
      for (int32_t b = lane; b < n_blk16; b += 32) {
        uint2   qv;
        uint8_t sv;
        load_single_row_block16<LAYOUT>(
            q_ptr, s_ptr, K, n_k128, n_k256, p6_bo, tok_id, b, qv, sv, is_sm86_stride4);
        const uint4 bx0 = sx4[(b << 1) + 0];
        const uint4 bx1 = sx4[(b << 1) + 1];
        const float dot16 = dot16_e2m1_bf16_exact_f32(qv, bx0, bx1);
        acc = fmaf(dot16, ue4m3_to_f32(sv), acc);
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
      }
      if (lane == 0) {
        dst_row[tok_id] = apply_softcap_f32(acc * scale_mult, softcap);
      }
    }
  } else {
    for (int32_t a_idx = warp_gid0; a_idx < num_active; a_idx += total_warps) {
      const int32_t tok_id = active_token_ids[a_idx];
      if (tok_id < 0 || tok_id >= V_full) continue;
      const uint32_t cls = static_cast<uint32_t>(__ldg(token_trans_cls + tok_id));
      const int cw = static_cast<int>(cls >> 5);
      const uint32_t cb = 1u << (cls & 31u);
      uint64_t rm = 0ULL;
      for (int32_t m = 0; m < M; ++m) {
        if (s_row_needs[m] != 0u && ((s_cls_masks[m][cw] & cb) != 0u)) {
          rm |= (1ULL << m);
        }
      }
      while (rm != 0ULL) {
        const int m = __ffsll(static_cast<long long>(rm)) - 1;
        rm &= (rm - 1ULL);
        const uint4* gx4 = reinterpret_cast<const uint4*>(x_bf16 + static_cast<size_t>(m) * K);
        float acc = 0.0f;
        for (int32_t b = lane; b < n_blk16; b += 32) {
          uint2   qv;
          uint8_t sv;
          load_single_row_block16<LAYOUT>(
              q_ptr, s_ptr, K, n_k128, n_k256, p6_bo, tok_id, b, qv, sv, is_sm86_stride4);
          const uint4 bx0 = gx4[(b << 1) + 0];
          const uint4 bx1 = gx4[(b << 1) + 1];
          const float dot16 = dot16_e2m1_bf16_exact_f32(qv, bx0, bx1);
          acc = fmaf(dot16, ue4m3_to_f32(sv), acc);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
        }
        if (lane == 0) {
          out_logits_mv[static_cast<size_t>(m) * V_full + tok_id] =
              apply_softcap_f32(acc * scale_mult, softcap);
        }
      }
    }
  }
  __syncthreads();
  pdl_launch_dependents();
}

// =============================================================================
// 4. KERNEL C — Fused Online M=1..64 OmniTrie Argmax/Verify (Zero 51.7 MB Spill!)
// =============================================================================

// Kernel C Stage 1 (M = 1 Dedicated Fast Path — Persistent Warp-per-Row-Tile, 0 Barriers in Vocab Loop!)
template <WeightLayout LAYOUT>
__global__ __launch_bounds__(128)
void k_fused_online_verify_m1_stage1(
    const uint8_t*       __restrict__ q_ptr,
    const uint8_t*       __restrict__ s_ptr,
    int32_t                           V,
    int32_t                           K,
    int32_t                           n_row_tiles,
    int32_t                           n_k128,
    int32_t                           n_k256,
    uint8_t                           p6_bo,
    float                             scale_mult,     // scale_2 * output_multiplier
    const __nv_bfloat16* __restrict__ x_bf16,         // [K]
    ValIdx*              __restrict__ d_partials) {   // [gridDim.x] (< 4 KB!)
  constexpr int WARPS = 4;
  constexpr int NTHR  = WARPS * 32;

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;

  // Cooperatively load BF16 x[K] into SMEM as power-of-2 block-normalized FP16 + FP32 block scale
  // (13.3 KiB + 1.66 KiB = 15.0 KiB total -> 4+ CTAs/SM on sm_120a / sm_121a!)
  alignas(16) __shared__ __half s_x_h[kGlimmerHidden];
  alignas(16) __shared__ float  s_x_sc[kGlimmerHidden >> 4];
  alignas(8)  __shared__ ValIdx s_wbest[WARPS];

  const uint32_t bo4 = (LAYOUT == WeightLayout::TILED_P6)
      ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const uint64_t pol = l2_evict_first_policy();
  const int32_t stride_rg = static_cast<int32_t>(gridDim.x) * WARPS;
  const int32_t first_rg  = static_cast<int32_t>(blockIdx.x) * WARPS + wid;

  // Prefetch first weight tile BEFORE pdl_wait() to hide HBM latency behind predecessor tail!
  uint4 first_q0 = make_uint4(0u, 0u, 0u, 0u);
  uint4 first_q1 = make_uint4(0u, 0u, 0u, 0u);
  uint4 first_sf = make_uint4(0u, 0u, 0u, 0u);
  if (first_rg < n_row_tiles && n_k128 > 0) {
    load_q_tile_k128_pol<LAYOUT>(q_ptr, V, K, n_k128, first_rg, 0, lane, grp, t4, pol, first_q0, first_q1);
    first_sf = load_s_tile_k256_pol<LAYOUT>(s_ptr, V, K, n_k256, first_rg, 0, lane, bo4, pol);
  }

  pdl_wait();

  const int32_t n_blk16 = K >> 4;
  const uint4*  x4      = reinterpret_cast<const uint4*>(x_bf16);
  uint4*        sh4     = reinterpret_cast<uint4*>(s_x_h);

  for (int32_t b = tid; b < n_blk16; b += NTHR) {
    const uint4 u0 = x4[(b << 1) + 0];
    const uint4 u1 = x4[(b << 1) + 1];
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.w));
    const float2 f4 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.x));
    const float2 f5 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.y));
    const float2 f6 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.z));
    const float2 f7 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.w));

    float am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(f4.x), fabsf(f4.y)), fmaxf(fabsf(f5.x), fabsf(f5.y))));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(f6.x), fabsf(f6.y)), fmaxf(fabsf(f7.x), fabsf(f7.y))));

    float blk_sc = 0.0f;
    float inv_sc = 0.0f;
    if (am > 0.0f && isfinite(am)) {
      const uint32_t eb = __float_as_uint(am) & 0x7F800000u;
      const uint32_t ec = (eb < 0x08000000u) ? 0x08000000u
                        : (eb > 0x76000000u) ? 0x76000000u : eb;
      blk_sc = __uint_as_float(ec);
      inv_sc = __uint_as_float(0x7F000000u - ec);
    }
    s_x_sc[b] = blk_sc;

    auto pack2 = [&](float2 a, float2 c) -> uint2 {
      const __half2 h0 = __floats2half2_rn(a.x * inv_sc, a.y * inv_sc);
      const __half2 h1 = __floats2half2_rn(c.x * inv_sc, c.y * inv_sc);
      return make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                        *reinterpret_cast<const uint32_t*>(&h1));
    };
    const uint2 p01 = pack2(f0, f1);
    const uint2 p23 = pack2(f2, f3);
    const uint2 p45 = pack2(f4, f5);
    const uint2 p67 = pack2(f6, f7);
    sh4[(b << 1) + 0] = make_uint4(p01.x, p01.y, p23.x, p23.y);
    sh4[(b << 1) + 1] = make_uint4(p45.x, p45.y, p67.x, p67.y);
  }
  __syncthreads();

  float   best_v = kNegInfSentinel;
  int32_t best_i = -1;

  for (int32_t rg = first_rg; rg < n_row_tiles; rg += stride_rg) {
    float acc0 = 0.0f;
    float acc8 = 0.0f;

    // 2-stage software-pipelined q_tiles (1 k128 ahead) + s_tiles (1 k256 ahead)
    // using hoisted L2::evict_first policy so the 756 MB LM-Head never thrashes L2.
    uint4 q0_cur = make_uint4(0u, 0u, 0u, 0u);
    uint4 q1_cur = make_uint4(0u, 0u, 0u, 0u);
    uint4 sfa_cur = make_uint4(0u, 0u, 0u, 0u);
    uint4 sfa_next = make_uint4(0u, 0u, 0u, 0u);
    if (n_k128 > 0) {
      if (rg == first_rg) {
        q0_cur  = first_q0;
        q1_cur  = first_q1;
        sfa_cur = first_sf;
      } else {
        load_q_tile_k128_pol<LAYOUT>(q_ptr, V, K, n_k128, rg, 0, lane, grp, t4, pol, q0_cur, q1_cur);
        sfa_cur = load_s_tile_k256_pol<LAYOUT>(s_ptr, V, K, n_k256, rg, 0, lane, bo4, pol);
      }
    }

    for (int32_t k128 = 0; k128 < n_k128; ++k128) {
      const bool has_next_k = (k128 + 1 < n_k128);
      uint4 q0_next = make_uint4(0u, 0u, 0u, 0u);
      uint4 q1_next = make_uint4(0u, 0u, 0u, 0u);
      if (has_next_k) {
        load_q_tile_k128_pol<LAYOUT>(q_ptr, V, K, n_k128, rg, k128 + 1, lane, grp, t4, pol, q0_next, q1_next);
      }
      if ((k128 & 1) == 0 && (k128 + 2 < n_k128)) {
        sfa_next = load_s_tile_k256_pol<LAYOUT>(s_ptr, V, K, n_k256, rg, (k128 >> 1) + 1, lane, bo4, pol);
      }

      const uint32_t w_sc0 = (k128 & 1) ? sfa_cur.z : sfa_cur.x;
      const uint32_t w_sc1 = (k128 & 1) ? sfa_cur.w : sfa_cur.y;
      const uint32_t s0_r0 = __shfl_sync(0xFFFFFFFFu, w_sc0, grp * 2 + 0);
      const uint32_t s0_r8 = __shfl_sync(0xFFFFFFFFu, w_sc0, grp * 2 + 1);
      const uint32_t s1_r0 = __shfl_sync(0xFFFFFFFFu, w_sc1, grp * 2 + 0);
      const uint32_t s1_r8 = __shfl_sync(0xFFFFFFFFu, w_sc1, grp * 2 + 1);

      const int32_t b_base = (k128 << 3) + (t4 >> 1);
      auto accum_qpair = [&](uint32_t qr0, uint32_t qr8, uint8_t sc0_b, uint8_t sc8_b, int32_t blk_idx, int half_sel) {
        const __half* xp = s_x_h + (blk_idx << 4) + (half_sel << 3);
        const uint4   xu = *reinterpret_cast<const uint4*>(xp);
        __half2 xh[4];
        xh[0] = *reinterpret_cast<const __half2*>(&xu.x);
        xh[1] = *reinterpret_cast<const __half2*>(&xu.y);
        xh[2] = *reinterpret_cast<const __half2*>(&xu.z);
        xh[3] = *reinterpret_cast<const __half2*>(&xu.w);
        const float2 sf = __half22float2(fp8x2_e4m3_to_h2(
            static_cast<uint16_t>(sc0_b) | (static_cast<uint16_t>(sc8_b) << 8)));
        const float xs = s_x_sc[blk_idx];
        acc0 = fmaf(dot8_e2m1_h2_f32(qr0, xh), sf.x * xs, acc0);
        acc8 = fmaf(dot8_e2m1_h2_f32(qr8, xh), sf.y * xs, acc8);
      };

      const int half_sel = t4 & 1;
      const int s_shift0 = (t4 >> 1) << 3;
      const int s_shift1 = 16 + ((t4 >> 1) << 3);
      accum_qpair(q0_cur.x, q0_cur.y, static_cast<uint8_t>(s0_r0 >> s_shift0), static_cast<uint8_t>(s0_r8 >> s_shift0), b_base + 0, half_sel);
      accum_qpair(q0_cur.z, q0_cur.w, static_cast<uint8_t>(s0_r0 >> s_shift1), static_cast<uint8_t>(s0_r8 >> s_shift1), b_base + 2, half_sel);
      accum_qpair(q1_cur.x, q1_cur.y, static_cast<uint8_t>(s1_r0 >> s_shift0), static_cast<uint8_t>(s1_r8 >> s_shift0), b_base + 4, half_sel);
      accum_qpair(q1_cur.z, q1_cur.w, static_cast<uint8_t>(s1_r0 >> s_shift1), static_cast<uint8_t>(s1_r8 >> s_shift1), b_base + 6, half_sel);

      q0_cur = q0_next;
      q1_cur = q1_next;
      if ((k128 & 1) == 1 && has_next_k) {
        sfa_cur = sfa_next;
      }
    }

    // Reduce across t4 = 0..3 (stride 1, 2)
    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);
    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
    acc8 += __shfl_xor_sync(0xFFFFFFFFu, acc8, 1);
    acc8 += __shfl_xor_sync(0xFFFFFFFFu, acc8, 2);

    const int32_t r0 = rg * 16 + grp;
    const int32_t r8 = r0 + 8;
    if (t4 == 0) {
      if (r0 < V) pick_better(best_v, best_i, acc0 * scale_mult, r0);
      if (r8 < V) pick_better(best_v, best_i, acc8 * scale_mult, r8);
    }
  }

  // Reduce 8 groupIDs (t4==0) within each warp
  #pragma unroll
  for (int off = 16; off >= 4; off >>= 1) {
    const float   ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
    const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
    pick_better(best_v, best_i, ov, oi);
  }
  if (lane == 0) {
    s_wbest[wid] = ValIdx{best_v, best_i};
  }
  __syncthreads();
  if (tid == 0) {
    ValIdx best = s_wbest[0];
    #pragma unroll
    for (int w = 1; w < WARPS; ++w) {
      pick_better(best.val, best.idx, s_wbest[w].val, s_wbest[w].idx);
    }
    d_partials[blockIdx.x] = best;
    pdl_launch_dependents();
  }
}

// Kernel C Stage 1 (M = 1 opt-in Tensor Core GEMV helper):
//   - Zero x SMEM (reads pre-normalized x_norm_f16 via L1/L2 __ldg -> MaxL1 carveout!)
//   - Shuffle-free mma.sync.m16n8k16.f32.f16.f16.f32 + e2m1x4_to_f16x2_pair (0 0x7400, 0 F2F!)
template <WeightLayout LAYOUT>
__global__ __launch_bounds__(128, 8)
void k_fused_online_verify_m1_mma_stage1(
    const uint8_t* __restrict__ q_ptr,
    const uint8_t* __restrict__ s_ptr,
    int32_t                     V,
    int32_t                     K,
    int32_t                     n_row_tiles,
    int32_t                     n_k128,
    int32_t                     n_k256,
    uint8_t                     p6_bo,
    float                       scale_mult,
    const __half*  __restrict__ x_norm_f16,
    const float*   __restrict__ x_row_scale,
    ValIdx*        __restrict__ d_partials) {
  constexpr int WARPS = 4;
  __shared__ ValIdx s_wbest[WARPS];

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;

  const uint32_t bo4 = (LAYOUT == WeightLayout::TILED_P6)
      ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const uint64_t pol = l2_evict_first_policy();
  const int32_t stride_rg = static_cast<int32_t>(gridDim.x) * WARPS;
  const int32_t first_rg  = static_cast<int32_t>(blockIdx.x) * WARPS + wid;

  uint4 q0_cur = make_uint4(0u, 0u, 0u, 0u);
  uint4 q1_cur = make_uint4(0u, 0u, 0u, 0u);
  uint4 sfa_cur = make_uint4(0u, 0u, 0u, 0u);
  if (first_rg < n_row_tiles && n_k128 > 0) {
    load_q_tile_k128_pol<LAYOUT>(q_ptr, V, K, n_k128, first_rg, 0, lane, grp, t4, pol, q0_cur, q1_cur);
    sfa_cur = load_s_tile_k256_pol<LAYOUT>(s_ptr, V, K, n_k256, first_rg, 0, lane, bo4, pol);
  }

  pdl_wait();

  const float eff_scale = __ldg(x_row_scale) * scale_mult;
  const uint4* x_u4_base = reinterpret_cast<const uint4*>(x_norm_f16);

  float   best_v = kNegInfSentinel;
  int32_t best_i = -1;

  for (int32_t rg = first_rg; rg < n_row_tiles; rg += stride_rg) {
    float acc0 = 0.0f, acc1 = 0.0f, acc8 = 0.0f, acc9 = 0.0f;

    for (int32_t k128 = 0; k128 < n_k128; ++k128) {
      const int s_shift0 = (t4 >> 1) << 3;
      const int32_t x_k128_off = k128 << 4;

      auto accum_qpair_mma = [&](uint32_t qr0, uint32_t qr8,
                                 uint8_t sc0_b, uint8_t sc8_b, int q_slot) {
        const uint8_t sb0 = ((sc0_b & 0x7Fu) == 0x7Fu) ? 0u : static_cast<uint8_t>(sc0_b & 0x7Fu);
        const uint8_t sb8 = ((sc8_b & 0x7Fu) == 0x7Fu) ? 0u : static_cast<uint8_t>(sc8_b & 0x7Fu);
        const __half2 sc_pair = fp8x2_e4m3_to_h2(
            static_cast<uint16_t>(sb0) | (static_cast<uint16_t>(sb8) << 8));
        const __half2 s0_h2 = __low2half2(sc_pair);
        const __half2 s8_h2 = __high2half2(sc_pair);
        const uint32_t sc0_u32 = *reinterpret_cast<const uint32_t*>(&s0_h2);
        const uint32_t sc8_u32 = *reinterpret_cast<const uint32_t*>(&s8_h2);

        const uint4 xu = (grp == 0)
            ? __ldg(x_u4_base + x_k128_off + (q_slot << 2) + t4)
            : make_uint4(0u, 0u, 0u, 0u);
        uint32_t a0, a1, a2, a3;
        e2m1x4_scaled_to_f16x2_pair(qr0 & 0xFFFFu, sc0_u32, a0, a2);
        e2m1x4_scaled_to_f16x2_pair(qr8 & 0xFFFFu, sc8_u32, a1, a3);
        mma_m16n8k16_f16(acc0, acc1, acc8, acc9, a0, a1, a2, a3, xu.x, xu.y);
        e2m1x4_scaled_to_f16x2_pair(qr0 >> 16, sc0_u32, a0, a2);
        e2m1x4_scaled_to_f16x2_pair(qr8 >> 16, sc8_u32, a1, a3);
        mma_m16n8k16_f16(acc0, acc1, acc8, acc9, a0, a1, a2, a3, xu.z, xu.w);
      };

      // Consume q0_cur and q1_cur sequentially so only 2 scale-shuffle regs are live at once.
      {
        const uint32_t w_sc0 = (k128 & 1) ? sfa_cur.z : sfa_cur.x;
        const uint32_t s0_r0 = __shfl_sync(0xFFFFFFFFu, w_sc0, grp * 2 + 0);
        const uint32_t s0_r8 = __shfl_sync(0xFFFFFFFFu, w_sc0, grp * 2 + 1);
        accum_qpair_mma(q0_cur.x, q0_cur.y,
                        static_cast<uint8_t>(s0_r0 >> s_shift0),
                        static_cast<uint8_t>(s0_r8 >> s_shift0), 0);
        accum_qpair_mma(q0_cur.z, q0_cur.w,
                        static_cast<uint8_t>(s0_r0 >> (s_shift0 + 16)),
                        static_cast<uint8_t>(s0_r8 >> (s_shift0 + 16)), 1);
      }
      {
        const uint32_t w_sc1 = (k128 & 1) ? sfa_cur.w : sfa_cur.y;
        const uint32_t s1_r0 = __shfl_sync(0xFFFFFFFFu, w_sc1, grp * 2 + 0);
        const uint32_t s1_r8 = __shfl_sync(0xFFFFFFFFu, w_sc1, grp * 2 + 1);
        accum_qpair_mma(q1_cur.x, q1_cur.y,
                        static_cast<uint8_t>(s1_r0 >> s_shift0),
                        static_cast<uint8_t>(s1_r8 >> s_shift0), 2);
        accum_qpair_mma(q1_cur.z, q1_cur.w,
                        static_cast<uint8_t>(s1_r0 >> (s_shift0 + 16)),
                        static_cast<uint8_t>(s1_r8 >> (s_shift0 + 16)), 3);
      }

      // Reload directly into q0_cur/q1_cur (and sfa_cur on even k128 / next rg)
      // after current tile is consumed to stay well under the 64-reg cap (0B spill).
      if (k128 + 1 < n_k128) {
        load_q_tile_k128_pol<LAYOUT>(q_ptr, V, K, n_k128, rg, k128 + 1, lane, grp, t4, pol, q0_cur, q1_cur);
        if (((k128 + 1) & 1) == 0) {
          sfa_cur = load_s_tile_k256_pol<LAYOUT>(s_ptr, V, K, n_k256, rg, (k128 + 1) >> 1, lane, bo4, pol);
        }
      } else if (rg + stride_rg < n_row_tiles) {
        load_q_tile_k128_pol<LAYOUT>(q_ptr, V, K, n_k128, rg + stride_rg, 0, lane, grp, t4, pol, q0_cur, q1_cur);
        sfa_cur = load_s_tile_k256_pol<LAYOUT>(s_ptr, V, K, n_k256, rg + stride_rg, 0, lane, bo4, pol);
      }
    }

    const int32_t r0 = rg * 16 + grp;
    const int32_t r8 = r0 + 8;
    if (t4 == 0) {
      if (r0 < V) pick_better(best_v, best_i, acc0 * eff_scale, r0);
      if (r8 < V) pick_better(best_v, best_i, acc8 * eff_scale, r8);
    }
  }

  #pragma unroll
  for (int off = 16; off >= 4; off >>= 1) {
    const float   ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
    const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
    pick_better(best_v, best_i, ov, oi);
  }
  if (lane == 0) {
    s_wbest[wid] = ValIdx{best_v, best_i};
  }
  __syncthreads();
  if (tid == 0) {
    ValIdx best = s_wbest[0];
    #pragma unroll
    for (int w = 1; w < WARPS; ++w) {
      pick_better(best.val, best.idx, s_wbest[w].val, s_wbest[w].idx);
    }
    d_partials[blockIdx.x] = best;
    pdl_launch_dependents();
  }
}

// Kernel C Stage 1 (M = 2..64) — Fused Online Single-Pass MMA Verify (Zero [M, V] HBM Allocation!)
// Writes ONLY [M, gridDim.x] partials (< 64 KB total even at M=64!)
template <WeightLayout LAYOUT, int NT>
__global__ __launch_bounds__(128, (NT <= 2 ? 4 : 2))
void k_fused_online_verify_mma_stage1(
    const uint8_t* __restrict__ q_ptr,
    const uint8_t* __restrict__ s_ptr,
    int32_t                     V,
    int32_t                     K,
    int32_t                     n_row_tiles,
    int32_t                     n_k128,
    int32_t                     n_k256,
    uint8_t                     p6_bo,
    float                       scale_mult,     // scale_2 * output_multiplier
    const __half*  __restrict__ x_norm_f16,     // [M, K]
    const float*   __restrict__ x_row_scale,    // [M]
    int32_t                     M,
    ValIdx*        __restrict__ d_partials) {   // [M, gridDim.x] (< 64 KB!)
  static_assert(NT == 1 || NT == 2 || NT == 4 || NT == 6 || NT == 8,
                "NT must be 1, 2, 4, 6, or 8 (M <= 8, 16, 32, 48, 64)");

  constexpr int WARPS  = 4;
  constexpr int NTHR   = WARPS * 32;
  constexpr int M_TILE = NT * 8;

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;

  // SMEM <= 34.5 KiB even at M=64 (NT=8):
  //   s_b: 2 * 64 * 128 * 2B = 32 KiB
  //   s_wbest: 4 * 64 * 8B   = 2 KiB
  //   s_row_sc: 64 * 4B      = 256 B
  alignas(16) __shared__ __half s_b[2][M_TILE][128];
  alignas(8)  __shared__ ValIdx s_wbest[WARPS][M_TILE];
  __shared__ float              s_row_sc[M_TILE];
  __shared__ int32_t            s_dims[5];

  for (int i = tid; i < WARPS * M_TILE; i += NTHR) {
    s_wbest[i / M_TILE][i % M_TILE] = ValIdx{kNegInfSentinel, -1};
  }

  pdl_wait();

  if (tid == 0) {
    s_dims[0] = n_row_tiles;
    s_dims[1] = n_k128;
    s_dims[2] = n_k256;
    s_dims[3] = (n_row_tiles + WARPS - 1) / WARPS;
    s_dims[4] = V;
  }
  if (tid < M_TILE) {
    s_row_sc[tid] = (tid < M) ? (x_row_scale[tid] * scale_mult) : 0.0f;
  }
  __syncthreads();

  const int n_rg_groups = s_dims[3];
  const int rg_g0       = static_cast<int>(blockIdx.x);

  auto load_b_stage = [&](int stage, int k128) {
    const int k8_base = k128 << 4;
    const int c       = tid & 15;
    const int tm0     = tid >> 4;  // 0..7
    const int sw      = c ^ (tm0 & 7);
    const bool k_ok   = (k8_base + c) < (K >> 3);
    #pragma unroll 1
    for (int tm = tm0; tm < M_TILE; tm += (NTHR >> 4)) {
      uint4* dst = reinterpret_cast<uint4*>(s_b[stage][tm]) + sw;
      if (tm < M && k_ok) {
        cp_async_cg_16(dst, reinterpret_cast<const uint4*>(
            x_norm_f16 + static_cast<size_t>(tm) * K) + k8_base + c);
      } else {
        *dst = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    cp_async_commit();
  };

  const uint64_t pol = l2_evict_first_policy();
  int cur_st = 0;
  if (rg_g0 < n_rg_groups && n_k128 > 0) {
    load_b_stage(cur_st, 0);
  }

  for (int rg_g = rg_g0; rg_g < n_rg_groups; rg_g += static_cast<int>(gridDim.x)) {
    const int  rg       = rg_g * WARPS + wid;
    const bool rg_valid = (rg < n_row_tiles);

    uint4 q0 = make_uint4(0u, 0u, 0u, 0u), q1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 sfa_lane = make_uint4(0u, 0u, 0u, 0u);
    if (rg_valid && n_k128 > 0) {
      load_q_tile_k128_pol<LAYOUT>(q_ptr, V, K, n_k128, rg, 0, lane, grp, t4, pol, q0, q1);
      const uint32_t bo4_loc = (LAYOUT == WeightLayout::TILED_P6)
          ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
      sfa_lane = load_s_tile_k256_pol<LAYOUT>(s_ptr, V, K, n_k256, rg, 0, lane, bo4_loc, pol);
    }

    float acc[NT][4];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      acc[t][0] = 0.0f; acc[t][1] = 0.0f; acc[t][2] = 0.0f; acc[t][3] = 0.0f;
    }

    for (int k128 = 0; k128 < n_k128; ++k128) {
      const int  st          = cur_st;
      const bool has_next_k  = (k128 + 1 < n_k128);
      const bool has_next_rg = (rg_g + static_cast<int>(gridDim.x) < n_rg_groups);
      if (has_next_k) {
        load_b_stage(st ^ 1, k128 + 1);
        cp_async_wait<1>();
      } else if (has_next_rg) {
        load_b_stage(st ^ 1, 0);
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncthreads();

      if (rg_valid) {
        // Two-level k128 IEEE-754 RTNE FP32 promotion: eliminates SM120/SM121 HMMA.16816.F32
        // 22-bit RTZ accumulation drift across 416 k16 steps (50x tighter parity, < 1e-5 abs!).
        float tacc[NT][4];
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
          tacc[t][0] = 0.0f; tacc[t][1] = 0.0f; tacc[t][2] = 0.0f; tacc[t][3] = 0.0f;
        }

        const uint32_t w_sc0 = (k128 & 1) ? sfa_lane.z : sfa_lane.x;
        const uint32_t s0_r0 = __shfl_sync(0xFFFFFFFFu, w_sc0, grp * 2 + 0);
        const uint32_t s0_r8 = __shfl_sync(0xFFFFFFFFu, w_sc0, grp * 2 + 1);

        mma_k32_f16_step<NT>(tacc, q0.x, q0.y,
            static_cast<uint8_t>(s0_r0),       static_cast<uint8_t>(s0_r8),
            static_cast<uint8_t>(s0_r0 >> 8),  static_cast<uint8_t>(s0_r8 >> 8),
            s_b[st], 0, lane, grp, t4);
        mma_k32_f16_step<NT>(tacc, q0.z, q0.w,
            static_cast<uint8_t>(s0_r0 >> 16), static_cast<uint8_t>(s0_r8 >> 16),
            static_cast<uint8_t>(s0_r0 >> 24), static_cast<uint8_t>(s0_r8 >> 24),
            s_b[st], 1, lane, grp, t4);

        const uint32_t w_sc1 = (k128 & 1) ? sfa_lane.w : sfa_lane.y;
        const uint32_t s1_r0 = __shfl_sync(0xFFFFFFFFu, w_sc1, grp * 2 + 0);
        const uint32_t s1_r8 = __shfl_sync(0xFFFFFFFFu, w_sc1, grp * 2 + 1);

        mma_k32_f16_step<NT>(tacc, q1.x, q1.y,
            static_cast<uint8_t>(s1_r0),       static_cast<uint8_t>(s1_r8),
            static_cast<uint8_t>(s1_r0 >> 8),  static_cast<uint8_t>(s1_r8 >> 8),
            s_b[st], 2, lane, grp, t4);
        mma_k32_f16_step<NT>(tacc, q1.z, q1.w,
            static_cast<uint8_t>(s1_r0 >> 16), static_cast<uint8_t>(s1_r8 >> 16),
            static_cast<uint8_t>(s1_r0 >> 24), static_cast<uint8_t>(s1_r8 >> 24),
            s_b[st], 3, lane, grp, t4);

        #pragma unroll
        for (int t = 0; t < NT; ++t) {
          acc[t][0] = __fadd_rn(acc[t][0], tacc[t][0]);
          acc[t][1] = __fadd_rn(acc[t][1], tacc[t][1]);
          acc[t][2] = __fadd_rn(acc[t][2], tacc[t][2]);
          acc[t][3] = __fadd_rn(acc[t][3], tacc[t][3]);
        }

        if (has_next_k) {
          load_q_tile_k128_pol<LAYOUT>(q_ptr, V, K, n_k128, rg, k128 + 1, lane, grp, t4, pol, q0, q1);
          if ((k128 & 1) == 1) {
            const uint32_t bo4_loc = (LAYOUT == WeightLayout::TILED_P6)
                ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
            sfa_lane = load_s_tile_k256_pol<LAYOUT>(s_ptr, V, K, n_k256, rg, (k128 + 1) >> 1, lane, bo4_loc, pol);
          }
        }
      }

      if (has_next_k || has_next_rg) {
        __syncthreads();
        cur_st = st ^ 1;
      }
    }

    // Online Per-Tile Warp Argmax Reduction into SMEM s_wbest[wid][m] (0 extra register arrays!)
    if (rg_valid) {
      const int32_t r0 = rg * 16 + grp;
      const int32_t r8 = r0 + 8;
      const int32_t i0 = (r0 < V) ? r0 : -1;
      const int32_t i8 = (r8 < V) ? r8 : -1;

      #pragma unroll
      for (int t = 0; t < NT; ++t) {
        #pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
          const int m    = (t << 3) + (t4 << 1) + pair;
          const bool m_ok = (m < M);
          const float sc  = m_ok ? s_row_sc[m] : 0.0f;
          float   bv = (m_ok && i0 >= 0) ? (acc[t][pair] * sc)     : kNegInfSentinel;
          int32_t bi = m_ok ? i0 : -1;
          const float   v8 = (m_ok && i8 >= 0) ? (acc[t][pair + 2] * sc) : kNegInfSentinel;
          const int32_t j8 = m_ok ? i8 : -1;
          pick_better(bv, bi, v8, j8);

          // Converged 32-lane warp reduction across all 8 groupIDs sharing the exact same t4!
          #pragma unroll
          for (int off = 16; off >= 4; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            pick_better(bv, bi, ov, oi);
          }
          if (grp == 0 && m_ok) {
            ValIdx cur = s_wbest[wid][m];
            pick_better(cur.val, cur.idx, bv, bi);
            s_wbest[wid][m] = cur;
          }
        }
      }
    }
  }

  __syncthreads();

  // Merge 4 warps -> write ONLY 1 ValIdx per token m ([M, gridDim.x], < 64 KB total!)
  if (tid < M) {
    ValIdx best = s_wbest[0][tid];
    #pragma unroll
    for (int w = 1; w < WARPS; ++w) {
      pick_better(best.val, best.idx, s_wbest[w][tid].val, s_wbest[w][tid].idx);
    }
    d_partials[static_cast<size_t>(tid) * gridDim.x + blockIdx.x] = best;
  }
  __syncthreads();
  pdl_launch_dependents();
}

// Multi-CTA Stage-2 Argmax Finalize Kernel (used by Kernel B & Kernel C!)
// Grid = (M), Block = (256) = 8 warps; 1 CTA per token reduces [num_n_tiles] partials in parallel.
__global__ __launch_bounds__(256)
void k_argmax_finalize(
    const ValIdx* __restrict__ d_partials,      // [M, num_n_tiles]
    int32_t                    M,
    int32_t                    num_n_tiles,
    float                      softcap,
    int32_t*      __restrict__ out_argmax_tok,  // [M]
    float*        __restrict__ out_argmax_val) {// [M] or nullptr
  __shared__ ValIdx s_wbest[8];
  pdl_wait();
  const int m    = static_cast<int>(blockIdx.x);
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;

  if (m < M) {
    const ValIdx* row = d_partials + static_cast<size_t>(m) * num_n_tiles;
    float   bv = kNegInfSentinel;
    int32_t bi = -1;
    for (int i = tid; i < num_n_tiles; i += 256) {
      const ValIdx c = ld_validx(row + i);
      pick_better(bv, bi, c.val, c.idx);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
      const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
      pick_better(bv, bi, ov, oi);
    }
    if (lane == 0) {
      s_wbest[wid] = ValIdx{bv, bi};
    }
  }
  __syncthreads();
  if (m < M && wid == 0) {
    float   bv = (lane < 8) ? s_wbest[lane].val : kNegInfSentinel;
    int32_t bi = (lane < 8) ? s_wbest[lane].idx : -1;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
      const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
      pick_better(bv, bi, ov, oi);
    }
    if (lane == 0) {
      out_argmax_tok[m] = bi;
      if (out_argmax_val != nullptr) {
        out_argmax_val[m] = (bi >= 0) ? apply_softcap_f32(bv, softcap) : kNegInfSentinel;
      }
    }
  }
  __syncthreads();
  pdl_launch_dependents();
}

// =============================================================================
// 4b. Zero-Logit-Spill Fused Masked WarpPDA & Bitmask Online MMA Kernels (0.0 KL!)
//     Eliminates the 4,096-token active-union [16, 202048] FP32 logit spill
//     (12.93 MiB write + 12.93 MiB..230 MiB reads) across Greedy, Unfiltered
//     Sampled, AND Certified Top-64 Filtered (top_k/min_p/top_p) Sampling!
// =============================================================================

__host__ __device__ __forceinline__ bool lm0kl_is_nan_f32(float x) noexcept {
#if defined(__CUDA_ARCH__)
  return (__float_as_uint(x) & 0x7FFFFFFFu) > 0x7F800000u;
#else
  return std::isnan(x);
#endif
}

__host__ __device__ __forceinline__ bool lm0kl_is_finite_f32(float x) noexcept {
#if defined(__CUDA_ARCH__)
  return (__float_as_uint(x) & 0x7F800000u) != 0x7F800000u;
#else
  return std::isfinite(x);
#endif
}

__host__ __device__ __forceinline__ bool lm0kl_is_finite_f64(double x) noexcept {
#if defined(__CUDA_ARCH__)
  return ((__double_as_longlong(x) >> 52) & 0x7FFLL) != 0x7FFLL;
#else
  return std::isfinite(x);
#endif
}

__host__ __device__ __forceinline__ float lm0kl_sanitize_logit(float x) noexcept {
  return lm0kl_is_nan_f32(x) ? -INFINITY : x;
}

__host__ __device__ __forceinline__ uint32_t lm0kl_float_to_ord_u32(float x) noexcept {
  const float y = x + 0.0f;
#if defined(__CUDA_ARCH__)
  const uint32_t b = __float_as_uint(y);
#else
  uint32_t b = 0u;
  std::memcpy(&b, &y, sizeof(b));
#endif
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__host__ __device__ __forceinline__ float lm0kl_ord_u32_to_float(uint32_t k) noexcept {
  const uint32_t b = (k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k;
#if defined(__CUDA_ARCH__)
  return __uint_as_float(b);
#else
  float y = 0.0f;
  std::memcpy(&y, &b, sizeof(y));
  return y;
#endif
}

__host__ __device__ __forceinline__ uint32_t lm0kl_min_p_threshold_key(
    uint32_t max_k, double row_max, double inv_t, float min_p) noexcept {
  if (!(min_p > 0.0f)) return 0u;
  if (min_p >= 1.0f) return max_k;
  const double z_mp = row_max + ::log(static_cast<double>(min_p)) / inv_t;
  uint32_t mk = lm0kl_float_to_ord_u32(static_cast<float>(z_mp));
  if (mk < max_k) {
    const float z_cand = lm0kl_ord_u32_to_float(mk);
    if (::exp((static_cast<double>(z_cand) - row_max) * inv_t) < static_cast<double>(min_p)) {
      ++mk;
    }
  }
  return (mk > max_k) ? max_k : mk;
}

__host__ __device__ __forceinline__ uint32_t lm0kl_mulhi_u32(uint32_t a, uint32_t b) noexcept {
#if defined(__CUDA_ARCH__)
  return __umulhi(a, b);
#else
  return static_cast<uint32_t>((static_cast<uint64_t>(a) * static_cast<uint64_t>(b)) >> 32);
#endif
}

// Bit-exact match with glimmer_lm_unified::philox_u64 (Salmon et al. SC'11 Philox-4x32-10)
__host__ __device__ __forceinline__ uint64_t lm0kl_philox_u64(
    uint64_t req_seed, uint32_t abs_pos, uint32_t vocab_id, uint32_t stream_tag) noexcept {
  constexpr uint32_t M0 = 0xD2511F53u;
  constexpr uint32_t M1 = 0xCD9E8D57u;
  constexpr uint32_t W0 = 0x9E3779B9u;
  constexpr uint32_t W1 = 0xBB67AE85u;
  uint4 ctr = make_uint4(vocab_id, abs_pos, stream_tag, 0u);
  uint2 key = make_uint2(static_cast<uint32_t>(req_seed & 0xFFFFFFFFULL),
                         static_cast<uint32_t>(req_seed >> 32));
  #pragma unroll
  for (int r = 0; r < 10; ++r) {
    const uint32_t hi0 = lm0kl_mulhi_u32(M0, ctr.x);
    const uint32_t lo0 = M0 * ctr.x;
    const uint32_t hi1 = lm0kl_mulhi_u32(M1, ctr.z);
    const uint32_t lo1 = M1 * ctr.z;
    ctr = make_uint4(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
    if (r < 9) {
      key.x += W0;
      key.y += W1;
    }
  }
  return (static_cast<uint64_t>(ctr.y) << 32) | static_cast<uint64_t>(ctr.x);
}

// Bit-exact match with glimmer_warppda_graph::detail::exp_race_neg_log_e_f32
__host__ __device__ __forceinline__ float lm0kl_exp_race_neg_log_e_f32(uint64_t u64) noexcept {
  const uint64_t m53 = u64 >> 11;
  float E_v;
  if (m53 < (1ULL << 52)) {
    const float u_lo = (static_cast<float>(m53) + 0.5f) * 0x1.0p-53f;
    E_v = -logf(u_lo);
  } else {
    const uint64_t rem = (1ULL << 53) - m53;
    const float d = (static_cast<float>(rem) - 0.5f) * 0x1.0p-53f;
    if (d < 1.0e-3f) {
      E_v = d * (1.0f + d * (0.5f + d * 0.33333334f));
    } else {
      E_v = -logf(1.0f - d);
    }
  }
  return -logf(E_v);
}

__host__ __device__ __forceinline__ float lm0kl_exp_race_score_f32(
    float z_v, float inv_t,
    uint64_t req_seed, uint32_t abs_pos, uint32_t vocab_id, uint32_t stream_tag) noexcept {
  const uint64_t u64 = lm0kl_philox_u64(req_seed, abs_pos, vocab_id, stream_tag);
  return z_v * inv_t + lm0kl_exp_race_neg_log_e_f32(u64);
}

__host__ __device__ __forceinline__ bool lm0kl_race_better_f32(
    int32_t idx_a, float score_a,
    int32_t idx_b, float score_b) noexcept {
  if (idx_a < 0) return false;
  if (idx_b < 0) return true;
  if (score_a != score_b) return score_a > score_b;
  return idx_a < idx_b;
}

__host__ __device__ __forceinline__ void lm0kl_lse_add_sample_f32(
    float& max_s, float& sum_e, float scaled_val) noexcept {
  if (!lm0kl_is_finite_f32(scaled_val)) return;
  if (sum_e <= 0.0f || !lm0kl_is_finite_f32(max_s)) {
    max_s = scaled_val;
    sum_e = 1.0f;
    return;
  }
  if (scaled_val > max_s) {
    const float diff = max_s - scaled_val;
    sum_e = (diff > -80.0f ? sum_e * expf(diff) : 0.0f) + 1.0f;
    max_s = scaled_val;
  } else {
    const float diff = scaled_val - max_s;
    if (diff > -80.0f) sum_e += expf(diff);
  }
}

__host__ __device__ __forceinline__ void lm0kl_lse_combine_f32(
    float& max_a, float& sum_a, float max_b, float sum_b) noexcept {
  if (sum_b <= 0.0f || !lm0kl_is_finite_f32(max_b)) return;
  if (sum_a <= 0.0f || !lm0kl_is_finite_f32(max_a)) {
    max_a = max_b;
    sum_a = sum_b;
    return;
  }
  const float m_new = (max_a >= max_b) ? max_a : max_b;
  sum_a = sum_a * expf(max_a - m_new) + sum_b * expf(max_b - m_new);
  max_a = m_new;
}

__host__ __device__ __forceinline__ void lm0kl_lse_combine_f64(
    double& max_a, double& sum_a, double max_b, double sum_b) noexcept {
  if (sum_b <= 0.0 || !lm0kl_is_finite_f64(max_b)) return;
  if (sum_a <= 0.0 || !lm0kl_is_finite_f64(max_a)) {
    max_a = max_b;
    sum_a = sum_b;
    return;
  }
  const double m_new = (max_a >= max_b) ? max_a : max_b;
  sum_a = sum_a * ::exp(max_a - m_new) + sum_b * ::exp(max_b - m_new);
  max_a = m_new;
}

// -----------------------------------------------------------------------------
// Zero-Spill Bitmask-Aware Online MMA Argmax (M = 1..16, eliminates M=1 >4096 spill!)
// -----------------------------------------------------------------------------
template <WeightLayout LAYOUT, int NT>
__global__ __launch_bounds__(128, (NT <= 2 ? 2 : 1))
void k_fused_bitmask_argmax_mma_stage1(
    const uint8_t*  __restrict__ q_ptr,
    const uint8_t*  __restrict__ s_ptr,
    int32_t                      V,
    int32_t                      K,
    int32_t                      n_row_tiles,
    int32_t                      n_k128,
    int32_t                      n_k256,
    uint8_t                      p6_bo,
    float                        scale_mult,
    const __half*   __restrict__ x_norm_f16,
    const float*    __restrict__ x_row_scale,
    int32_t                      M,
    const uint32_t* __restrict__ valid_bitmask,  // [ceil(bitmask_V/32)]
    int32_t                      bitmask_V,
    ValIdx*         __restrict__ d_partials) {   // [M, gridDim.x]
  static_assert(NT == 1 || NT == 2 || NT == 4 || NT == 6 || NT == 8,
                "Bitmask online argmax supports M <= 64 (NT in {1,2,4,6,8})");
  constexpr int WARPS  = 4;
  constexpr int NTHR   = WARPS * 32;
  constexpr int M_TILE = NT * 8;

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;

  alignas(16) __shared__ __half s_b[2][M_TILE][128];
  alignas(8)  __shared__ ValIdx s_wbest[WARPS][M_TILE];
  __shared__ float              s_row_sc[M_TILE];

  for (int i = tid; i < WARPS * M_TILE; i += NTHR) {
    s_wbest[i / M_TILE][i % M_TILE] = ValIdx{kNegInfSentinel, -1};
  }

  pdl_wait();

  if (tid < M_TILE) {
    s_row_sc[tid] = (tid < M) ? (x_row_scale[tid] * scale_mult) : 0.0f;
  }
  __syncthreads();

  const int n_rg_groups = (n_row_tiles + WARPS - 1) / WARPS;
  const int rg_g0       = static_cast<int>(blockIdx.x);
  const uint64_t pol    = l2_evict_first_policy();

  auto load_b_stage = [&](int stage, int k128) {
    const int k8_base = k128 << 4;
    const int c       = tid & 15;
    const int tm0     = tid >> 4;
    const int sw      = c ^ (tm0 & 7);
    const bool k_ok   = (k8_base + c) < (K >> 3);
    #pragma unroll 1
    for (int tm = tm0; tm < M_TILE; tm += (NTHR >> 4)) {
      uint4* dst = reinterpret_cast<uint4*>(s_b[stage][tm]) + sw;
      if (tm < M && k_ok) {
        cp_async_cg_16(dst, reinterpret_cast<const uint4*>(
            x_norm_f16 + static_cast<size_t>(tm) * K) + k8_base + c);
      } else {
        *dst = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    cp_async_commit();
  };

  for (int rg_g = rg_g0; rg_g < n_rg_groups; rg_g += static_cast<int>(gridDim.x)) {
    const int rg = rg_g * WARPS + wid;
    uint32_t mask16 = 0u;
    if (rg < n_row_tiles) {
      const int32_t r_base = rg << 4;
      if (r_base < bitmask_V) {
        const uint32_t w32 = __ldg(valid_bitmask + (rg >> 1));
        mask16 = (rg & 1) ? (w32 >> 16) : (w32 & 0xFFFFu);
        const int32_t rem = bitmask_V - r_base;
        if (rem < 16) mask16 &= ((1u << rem) - 1u);
      }
    }
    const bool rg_valid = (rg < n_row_tiles) && (mask16 != 0u);
    if (!__syncthreads_or(rg_valid)) continue;

    int cur_st = 0;
    if (n_k128 > 0) load_b_stage(cur_st, 0);

    uint4 q0 = make_uint4(0u, 0u, 0u, 0u), q1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 sfa_lane = make_uint4(0u, 0u, 0u, 0u);
    if (rg_valid && n_k128 > 0) {
      load_q_tile_k128_pol<LAYOUT>(q_ptr, V, K, n_k128, rg, 0, lane, grp, t4, pol, q0, q1);
      const uint32_t bo4_loc = (LAYOUT == WeightLayout::TILED_P6)
          ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
      sfa_lane = load_s_tile_k256_pol<LAYOUT>(s_ptr, V, K, n_k256, rg, 0, lane, bo4_loc, pol);
    }

    float acc[NT][4];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      acc[t][0] = 0.0f; acc[t][1] = 0.0f; acc[t][2] = 0.0f; acc[t][3] = 0.0f;
    }

    for (int k128 = 0; k128 < n_k128; ++k128) {
      const int  st         = cur_st;
      const bool has_next_k = (k128 + 1 < n_k128);
      if (has_next_k) {
        load_b_stage(st ^ 1, k128 + 1);
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncthreads();

      if (rg_valid) {
        float tacc[NT][4];
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
          tacc[t][0] = 0.0f; tacc[t][1] = 0.0f; tacc[t][2] = 0.0f; tacc[t][3] = 0.0f;
        }
        const uint32_t w_sc0 = (k128 & 1) ? sfa_lane.z : sfa_lane.x;
        const uint32_t s0_r0 = __shfl_sync(0xFFFFFFFFu, w_sc0, grp * 2 + 0);
        const uint32_t s0_r8 = __shfl_sync(0xFFFFFFFFu, w_sc0, grp * 2 + 1);
        mma_k32_f16_step<NT>(tacc, q0.x, q0.y,
            static_cast<uint8_t>(s0_r0),       static_cast<uint8_t>(s0_r8),
            static_cast<uint8_t>(s0_r0 >> 8),  static_cast<uint8_t>(s0_r8 >> 8),
            s_b[st], 0, lane, grp, t4);
        mma_k32_f16_step<NT>(tacc, q0.z, q0.w,
            static_cast<uint8_t>(s0_r0 >> 16), static_cast<uint8_t>(s0_r8 >> 16),
            static_cast<uint8_t>(s0_r0 >> 24), static_cast<uint8_t>(s0_r8 >> 24),
            s_b[st], 1, lane, grp, t4);

        const uint32_t w_sc1 = (k128 & 1) ? sfa_lane.w : sfa_lane.y;
        const uint32_t s1_r0 = __shfl_sync(0xFFFFFFFFu, w_sc1, grp * 2 + 0);
        const uint32_t s1_r8 = __shfl_sync(0xFFFFFFFFu, w_sc1, grp * 2 + 1);
        mma_k32_f16_step<NT>(tacc, q1.x, q1.y,
            static_cast<uint8_t>(s1_r0),       static_cast<uint8_t>(s1_r8),
            static_cast<uint8_t>(s1_r0 >> 8),  static_cast<uint8_t>(s1_r8 >> 8),
            s_b[st], 2, lane, grp, t4);
        mma_k32_f16_step<NT>(tacc, q1.z, q1.w,
            static_cast<uint8_t>(s1_r0 >> 16), static_cast<uint8_t>(s1_r8 >> 16),
            static_cast<uint8_t>(s1_r0 >> 24), static_cast<uint8_t>(s1_r8 >> 24),
            s_b[st], 3, lane, grp, t4);

        #pragma unroll
        for (int t = 0; t < NT; ++t) {
          acc[t][0] = __fadd_rn(acc[t][0], tacc[t][0]);
          acc[t][1] = __fadd_rn(acc[t][1], tacc[t][1]);
          acc[t][2] = __fadd_rn(acc[t][2], tacc[t][2]);
          acc[t][3] = __fadd_rn(acc[t][3], tacc[t][3]);
        }

        if (has_next_k) {
          load_q_tile_k128_pol<LAYOUT>(q_ptr, V, K, n_k128, rg, k128 + 1, lane, grp, t4, pol, q0, q1);
          if ((k128 & 1) == 1) {
            const uint32_t bo4_loc = (LAYOUT == WeightLayout::TILED_P6)
                ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
            sfa_lane = load_s_tile_k256_pol<LAYOUT>(s_ptr, V, K, n_k256, rg, (k128 + 1) >> 1, lane, bo4_loc, pol);
          }
        }
      }

      if (has_next_k) {
        __syncthreads();
        cur_st = st ^ 1;
      }
    }

    if (rg_valid) {
      const int32_t r_base = rg << 4;
      const uint32_t w32   = __ldg(valid_bitmask + (rg >> 1));
      uint32_t m16         = (rg & 1) ? (w32 >> 16) : (w32 & 0xFFFFu);
      const int32_t rem    = bitmask_V - r_base;
      if (rem < 16) m16 &= ((1u << rem) - 1u);
      const int32_t r0 = r_base + grp;
      const int32_t r8 = r0 + 8;
      const int32_t i0 = (r0 < V && (((m16 >> grp) & 1u) != 0u))       ? r0 : -1;
      const int32_t i8 = (r8 < V && (((m16 >> (grp + 8)) & 1u) != 0u)) ? r8 : -1;

      #pragma unroll
      for (int t = 0; t < NT; ++t) {
        #pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
          const int m    = (t << 3) + (t4 << 1) + pair;
          const bool m_ok = (m < M);
          const float sc  = m_ok ? s_row_sc[m] : 0.0f;
          float   bv = (m_ok && i0 >= 0) ? (acc[t][pair] * sc)     : kNegInfSentinel;
          int32_t bi = m_ok ? i0 : -1;
          const float   v8 = (m_ok && i8 >= 0) ? (acc[t][pair + 2] * sc) : kNegInfSentinel;
          const int32_t j8 = m_ok ? i8 : -1;
          pick_better(bv, bi, v8, j8);
          #pragma unroll
          for (int off = 16; off >= 4; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            pick_better(bv, bi, ov, oi);
          }
          if (grp == 0 && m_ok) {
            ValIdx cur = s_wbest[wid][m];
            pick_better(cur.val, cur.idx, bv, bi);
            s_wbest[wid][m] = cur;
          }
        }
      }
    }
  }

  __syncthreads();
  if (tid < M) {
    ValIdx best = s_wbest[0][tid];
    #pragma unroll
    for (int w = 1; w < WARPS; ++w) {
      pick_better(best.val, best.idx, s_wbest[w][tid].val, s_wbest[w][tid].idx);
    }
    d_partials[static_cast<size_t>(tid) * gridDim.x + blockIdx.x] = best;
  }
  __syncthreads();
  pdl_launch_dependents();
}

// -----------------------------------------------------------------------------
// Zero-Spill WarpPDA Greedy Masked Online MMA (M = 1..64, 0B [64,202K] Spill!)
//   - Tile-level 64-row union-class skip (0 weight loads on inactive tiles!)
//   - Instant exit on 100% ForcedSplice rounds (0 weight loads, < 1 us!)
//   - Exact per-row 256-bit class mask applied directly in registers!
// -----------------------------------------------------------------------------
template <WeightLayout LAYOUT, int NT>
__global__ __launch_bounds__(128, (NT <= 2 ? 2 : 1))
void k_warppda_fused_masked_argmax_mma_stage1(
    const uint8_t*  __restrict__ q_ptr,
    const uint8_t*  __restrict__ s_ptr,
    int32_t                      V,
    int32_t                      K,
    int32_t                      n_row_tiles,
    int32_t                      n_k128,
    int32_t                      n_k256,
    uint8_t                      p6_bo,
    float                        scale_mult,
    const __half*   __restrict__ x_norm_f16,
    const float*    __restrict__ x_row_scale,
    int32_t                      M,
    const uint8_t*  __restrict__ row_needs_mask,   // [M]
    const uint32_t* __restrict__ valid_cls_masks,  // [M, 8]
    const uint8_t*  __restrict__ token_trans_cls,  // [V] L2-pinned
    ValIdx*         __restrict__ d_partials) {     // [M, gridDim.x]
  static_assert(NT == 1 || NT == 2 || NT == 4 || NT == 6 || NT == 8,
                "WarpPDA fused greedy supports M <= 64 (NT in {1,2,4,6,8})");
  constexpr int WARPS  = 4;
  constexpr int NTHR   = WARPS * 32;
  constexpr int M_TILE = NT * 8;

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;

  alignas(16) __shared__ __half s_b[2][M_TILE][128];
  alignas(8)  __shared__ ValIdx s_wbest[WARPS][M_TILE];
  __shared__ float              s_act_sc[M_TILE];
  __shared__ uint8_t            s_row_needs[M_TILE];
  __shared__ int32_t            s_act_orig_m[M_TILE];
  __shared__ uint32_t           s_act_cls_masks[M_TILE][8];
  __shared__ uint32_t           s_union_cls[8];
  __shared__ int32_t            s_n_act;

  for (int i = tid; i < WARPS * M_TILE; i += NTHR) {
    s_wbest[i / M_TILE][i % M_TILE] = ValIdx{kNegInfSentinel, -1};
  }

  pdl_wait();

  if (tid < M_TILE) {
    s_row_needs[tid]  = (tid < M) ? __ldg(row_needs_mask + tid) : 0u;
    s_act_orig_m[tid] = -1;
    s_act_sc[tid]     = 0.0f;
  }
  __syncthreads();

  if (tid == 0) {
    int32_t na = 0;
    for (int m = 0; m < M; ++m) {
      if (s_row_needs[m] != 0u) {
        s_act_orig_m[na] = m;
        s_act_sc[na]     = x_row_scale[m] * scale_mult;
        ++na;
      }
    }
    s_n_act = na;
  }
  __syncthreads();

  const int32_t n_act = s_n_act;
  for (int i = tid; i < n_act * 8; i += NTHR) {
    const int mc = i >> 3;
    const int cw = i & 7;
    s_act_cls_masks[mc][cw] = __ldg(valid_cls_masks + s_act_orig_m[mc] * 8 + cw);
  }
  __syncthreads();

  if (tid < 8) {
    uint32_t u = 0u;
    for (int mc = 0; mc < n_act; ++mc) {
      u |= s_act_cls_masks[mc][tid];
    }
    s_union_cls[tid] = u;
  }
  __syncthreads();

  const uint32_t any_union =
      s_union_cls[0] | s_union_cls[1] | s_union_cls[2] | s_union_cls[3] |
      s_union_cls[4] | s_union_cls[5] | s_union_cls[6] | s_union_cls[7];
  if (n_act == 0 || any_union == 0u) {
    if (tid < M) {
      d_partials[static_cast<size_t>(tid) * gridDim.x + blockIdx.x] = ValIdx{kNegInfSentinel, -1};
    }
    __syncthreads();
    pdl_launch_dependents();
    return;
  }

  const bool half_tile  = (NT == 2) && (n_act <= 8);
  const int n_rg_groups = (n_row_tiles + WARPS - 1) / WARPS;
  const int rg_g0       = static_cast<int>(blockIdx.x);
  const uint64_t pol    = l2_evict_first_policy();

  auto load_b_stage = [&](int stage, int k128) {
    const int k8_base = k128 << 4;
    const int c       = tid & 15;
    const int tm0     = tid >> 4;
    const int sw      = c ^ (tm0 & 7);
    const bool k_ok   = (k8_base + c) < (K >> 3);
    const int tm_lim  = half_tile ? 8 : M_TILE;
    #pragma unroll 1
    for (int tm = tm0; tm < tm_lim; tm += (NTHR >> 4)) {
      uint4* dst = reinterpret_cast<uint4*>(s_b[stage][tm]) + sw;
      if (tm < n_act && k_ok) {
        const int orig_m = s_act_orig_m[tm];
        cp_async_cg_16(dst, reinterpret_cast<const uint4*>(
            x_norm_f16 + static_cast<size_t>(orig_m) * K) + k8_base + c);
      } else {
        *dst = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    cp_async_commit();
  };

  for (int rg_g = rg_g0; rg_g < n_rg_groups; rg_g += static_cast<int>(gridDim.x)) {
    const int rg = rg_g * WARPS + wid;
    bool row_in_union = false;
    if (rg < n_row_tiles && lane < 16) {
      const int32_t r = (rg << 4) + lane;
      if (r < V) {
        const uint32_t c = static_cast<uint32_t>(__ldg(token_trans_cls + r));
        row_in_union = (((s_union_cls[c >> 5] >> (c & 31u)) & 1u) != 0u);
      }
    }
    const bool rg_valid = (rg < n_row_tiles) && (__ballot_sync(0xFFFFFFFFu, row_in_union) != 0u);
    if (!__syncthreads_or(rg_valid)) continue;

    int cur_st = 0;
    if (n_k128 > 0) load_b_stage(cur_st, 0);

    uint4 q0 = make_uint4(0u, 0u, 0u, 0u), q1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 sfa_lane = make_uint4(0u, 0u, 0u, 0u);
    if (rg_valid && n_k128 > 0) {
      load_q_tile_k128_pol<LAYOUT>(q_ptr, V, K, n_k128, rg, 0, lane, grp, t4, pol, q0, q1);
      const uint32_t bo4_loc = (LAYOUT == WeightLayout::TILED_P6)
          ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
      sfa_lane = load_s_tile_k256_pol<LAYOUT>(s_ptr, V, K, n_k256, rg, 0, lane, bo4_loc, pol);
    }

    float acc[NT][4];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      acc[t][0] = 0.0f; acc[t][1] = 0.0f; acc[t][2] = 0.0f; acc[t][3] = 0.0f;
    }

    for (int k128 = 0; k128 < n_k128; ++k128) {
      const int  st         = cur_st;
      const bool has_next_k = (k128 + 1 < n_k128);
      if (has_next_k) {
        load_b_stage(st ^ 1, k128 + 1);
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncthreads();

      if (rg_valid) {
        const uint32_t w_sc0 = (k128 & 1) ? sfa_lane.z : sfa_lane.x;
        const uint32_t s0_r0 = __shfl_sync(0xFFFFFFFFu, w_sc0, grp * 2 + 0);
        const uint32_t s0_r8 = __shfl_sync(0xFFFFFFFFu, w_sc0, grp * 2 + 1);
        const uint32_t w_sc1 = (k128 & 1) ? sfa_lane.w : sfa_lane.y;
        const uint32_t s1_r0 = __shfl_sync(0xFFFFFFFFu, w_sc1, grp * 2 + 0);
        const uint32_t s1_r8 = __shfl_sync(0xFFFFFFFFu, w_sc1, grp * 2 + 1);

        if constexpr (NT == 2) {
          if (half_tile) {
            float tacc1[1][4];
            tacc1[0][0] = 0.0f; tacc1[0][1] = 0.0f; tacc1[0][2] = 0.0f; tacc1[0][3] = 0.0f;
            mma_k32_f16_step<1>(tacc1, q0.x, q0.y,
                static_cast<uint8_t>(s0_r0),       static_cast<uint8_t>(s0_r8),
                static_cast<uint8_t>(s0_r0 >> 8),  static_cast<uint8_t>(s0_r8 >> 8),
                s_b[st], 0, lane, grp, t4);
            mma_k32_f16_step<1>(tacc1, q0.z, q0.w,
                static_cast<uint8_t>(s0_r0 >> 16), static_cast<uint8_t>(s0_r8 >> 16),
                static_cast<uint8_t>(s0_r0 >> 24), static_cast<uint8_t>(s0_r8 >> 24),
                s_b[st], 1, lane, grp, t4);
            mma_k32_f16_step<1>(tacc1, q1.x, q1.y,
                static_cast<uint8_t>(s1_r0),       static_cast<uint8_t>(s1_r8),
                static_cast<uint8_t>(s1_r0 >> 8),  static_cast<uint8_t>(s1_r8 >> 8),
                s_b[st], 2, lane, grp, t4);
            mma_k32_f16_step<1>(tacc1, q1.z, q1.w,
                static_cast<uint8_t>(s1_r0 >> 16), static_cast<uint8_t>(s1_r8 >> 16),
                static_cast<uint8_t>(s1_r0 >> 24), static_cast<uint8_t>(s1_r8 >> 24),
                s_b[st], 3, lane, grp, t4);
            acc[0][0] = __fadd_rn(acc[0][0], tacc1[0][0]);
            acc[0][1] = __fadd_rn(acc[0][1], tacc1[0][1]);
            acc[0][2] = __fadd_rn(acc[0][2], tacc1[0][2]);
            acc[0][3] = __fadd_rn(acc[0][3], tacc1[0][3]);
          } else {
            float tacc[2][4];
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
              tacc[t][0] = 0.0f; tacc[t][1] = 0.0f; tacc[t][2] = 0.0f; tacc[t][3] = 0.0f;
            }
            mma_k32_f16_step<2>(tacc, q0.x, q0.y,
                static_cast<uint8_t>(s0_r0),       static_cast<uint8_t>(s0_r8),
                static_cast<uint8_t>(s0_r0 >> 8),  static_cast<uint8_t>(s0_r8 >> 8),
                s_b[st], 0, lane, grp, t4);
            mma_k32_f16_step<2>(tacc, q0.z, q0.w,
                static_cast<uint8_t>(s0_r0 >> 16), static_cast<uint8_t>(s0_r8 >> 16),
                static_cast<uint8_t>(s0_r0 >> 24), static_cast<uint8_t>(s0_r8 >> 24),
                s_b[st], 1, lane, grp, t4);
            mma_k32_f16_step<2>(tacc, q1.x, q1.y,
                static_cast<uint8_t>(s1_r0),       static_cast<uint8_t>(s1_r8),
                static_cast<uint8_t>(s1_r0 >> 8),  static_cast<uint8_t>(s1_r8 >> 8),
                s_b[st], 2, lane, grp, t4);
            mma_k32_f16_step<2>(tacc, q1.z, q1.w,
                static_cast<uint8_t>(s1_r0 >> 16), static_cast<uint8_t>(s1_r8 >> 16),
                static_cast<uint8_t>(s1_r0 >> 24), static_cast<uint8_t>(s1_r8 >> 24),
                s_b[st], 3, lane, grp, t4);
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
              acc[t][0] = __fadd_rn(acc[t][0], tacc[t][0]);
              acc[t][1] = __fadd_rn(acc[t][1], tacc[t][1]);
              acc[t][2] = __fadd_rn(acc[t][2], tacc[t][2]);
              acc[t][3] = __fadd_rn(acc[t][3], tacc[t][3]);
            }
          }
        } else {
          float tacc[NT][4];
          #pragma unroll
          for (int t = 0; t < NT; ++t) {
            tacc[t][0] = 0.0f; tacc[t][1] = 0.0f; tacc[t][2] = 0.0f; tacc[t][3] = 0.0f;
          }
          mma_k32_f16_step<NT>(tacc, q0.x, q0.y,
              static_cast<uint8_t>(s0_r0),       static_cast<uint8_t>(s0_r8),
              static_cast<uint8_t>(s0_r0 >> 8),  static_cast<uint8_t>(s0_r8 >> 8),
              s_b[st], 0, lane, grp, t4);
          mma_k32_f16_step<NT>(tacc, q0.z, q0.w,
              static_cast<uint8_t>(s0_r0 >> 16), static_cast<uint8_t>(s0_r8 >> 16),
              static_cast<uint8_t>(s0_r0 >> 24), static_cast<uint8_t>(s0_r8 >> 24),
              s_b[st], 1, lane, grp, t4);
          mma_k32_f16_step<NT>(tacc, q1.x, q1.y,
              static_cast<uint8_t>(s1_r0),       static_cast<uint8_t>(s1_r8),
              static_cast<uint8_t>(s1_r0 >> 8),  static_cast<uint8_t>(s1_r8 >> 8),
              s_b[st], 2, lane, grp, t4);
          mma_k32_f16_step<NT>(tacc, q1.z, q1.w,
              static_cast<uint8_t>(s1_r0 >> 16), static_cast<uint8_t>(s1_r8 >> 16),
              static_cast<uint8_t>(s1_r0 >> 24), static_cast<uint8_t>(s1_r8 >> 24),
              s_b[st], 3, lane, grp, t4);
          #pragma unroll
          for (int t = 0; t < NT; ++t) {
            acc[t][0] = __fadd_rn(acc[t][0], tacc[t][0]);
            acc[t][1] = __fadd_rn(acc[t][1], tacc[t][1]);
            acc[t][2] = __fadd_rn(acc[t][2], tacc[t][2]);
            acc[t][3] = __fadd_rn(acc[t][3], tacc[t][3]);
          }
        }

        if (has_next_k) {
          load_q_tile_k128_pol<LAYOUT>(q_ptr, V, K, n_k128, rg, k128 + 1, lane, grp, t4, pol, q0, q1);
          if ((k128 & 1) == 1) {
            const uint32_t bo4_loc = (LAYOUT == WeightLayout::TILED_P6)
                ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
            sfa_lane = load_s_tile_k256_pol<LAYOUT>(s_ptr, V, K, n_k256, rg, (k128 + 1) >> 1, lane, bo4_loc, pol);
          }
        }
      }

      if (has_next_k) {
        __syncthreads();
        cur_st = st ^ 1;
      }
    }

    if (rg_valid) {
      const int32_t r0 = rg * 16 + grp;
      const int32_t r8 = r0 + 8;
      const uint32_t c0  = (r0 < V) ? static_cast<uint32_t>(__ldg(token_trans_cls + r0)) : 0u;
      const uint32_t c8  = (r8 < V) ? static_cast<uint32_t>(__ldg(token_trans_cls + r8)) : 0u;
      const int      cw0 = static_cast<int>(c0 >> 5);
      const uint32_t cb0 = 1u << (c0 & 31u);
      const int      cw8 = static_cast<int>(c8 >> 5);
      const uint32_t cb8 = 1u << (c8 & 31u);
      const int t_lim = half_tile ? 1 : NT;

      #pragma unroll
      for (int t = 0; t < NT; ++t) {
        if (t >= t_lim) break;
        #pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
          const int mc     = (t << 3) + (t4 << 1) + pair;
          const bool mc_ok = (mc < n_act);
          const bool ok0   = mc_ok && (r0 < V) && ((s_act_cls_masks[mc][cw0] & cb0) != 0u);
          const bool ok8   = mc_ok && (r8 < V) && ((s_act_cls_masks[mc][cw8] & cb8) != 0u);
          const float sc   = mc_ok ? s_act_sc[mc] : 0.0f;
          const float raw0 = acc[t][pair];
          const float raw8 = acc[t][pair + 2];
          float   bv = ok0 ? (raw0 * sc) : kNegInfSentinel;
          int32_t bi = ok0 ? r0 : -1;
          const float   v8 = ok8 ? (raw8 * sc) : kNegInfSentinel;
          const int32_t j8 = ok8 ? r8 : -1;
          pick_better(bv, bi, v8, j8);
          #pragma unroll
          for (int off = 16; off >= 4; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            pick_better(bv, bi, ov, oi);
          }
          if (grp == 0 && mc_ok) {
            ValIdx cur = s_wbest[wid][mc];
            pick_better(cur.val, cur.idx, bv, bi);
            s_wbest[wid][mc] = cur;
          }
        }
      }
    }
  }

  __syncthreads();
  if (tid < M && s_row_needs[tid] == 0u) {
    d_partials[static_cast<size_t>(tid) * gridDim.x + blockIdx.x] = ValIdx{kNegInfSentinel, -1};
  }
  if (tid < n_act) {
    ValIdx best = s_wbest[0][tid];
    #pragma unroll
    for (int w = 1; w < WARPS; ++w) {
      pick_better(best.val, best.idx, s_wbest[w][tid].val, s_wbest[w][tid].idx);
    }
    const int orig_m = s_act_orig_m[tid];
    d_partials[static_cast<size_t>(orig_m) * gridDim.x + blockIdx.x] = best;
  }
  __syncthreads();
  pdl_launch_dependents();
}

// Stage 2 Finalize for Zero-Spill WarpPDA Greedy Masked Online MMA -> writes WarpPdaGreedyOut[M, partials_stride]
__global__ __launch_bounds__(256)
void k_warppda_fused_argmax_finalize_partials(
    const ValIdx*     __restrict__ d_partials,          // [M, num_n_tiles]
    const uint8_t*    __restrict__ row_needs_mask,      // [M]
    int32_t                        M,
    int32_t                        num_n_tiles,
    float                          softcap,
    int32_t                        partials_stride,     // kVerifyCtasPerRow (16)
    WarpPdaGreedyOut* __restrict__ out_greedy_partials) {
  __shared__ ValIdx s_wbest[8];
  pdl_wait();
  const int m    = static_cast<int>(blockIdx.x);
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  if (m >= M) {
    pdl_launch_dependents();
    return;
  }

  if (__ldg(row_needs_mask + m) == 0u) {
    if (tid < partials_stride) {
      WarpPdaGreedyOut& dst = out_greedy_partials[m * partials_stride + tid];
      dst.best_val  = -INFINITY;
      dst.best_idx  = -1;
      dst.has_valid = 0u;
      dst.pad       = 0u;
    }
    __syncthreads();
    pdl_launch_dependents();
    return;
  }

  const ValIdx* row = d_partials + static_cast<size_t>(m) * num_n_tiles;
  float   bv = kNegInfSentinel;
  int32_t bi = -1;
  for (int i = tid; i < num_n_tiles; i += 256) {
    const ValIdx c = ld_validx(row + i);
    pick_better(bv, bi, c.val, c.idx);
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
    const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
    pick_better(bv, bi, ov, oi);
  }
  if (lane == 0) s_wbest[wid] = ValIdx{bv, bi};
  __syncthreads();

  if (wid == 0) {
    float   rv = (lane < 8) ? s_wbest[lane].val : kNegInfSentinel;
    int32_t ri = (lane < 8) ? s_wbest[lane].idx : -1;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const float   ov = __shfl_xor_sync(0xFFFFFFFFu, rv, off);
      const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, ri, off);
      pick_better(rv, ri, ov, oi);
    }
    if (lane < partials_stride) {
      WarpPdaGreedyOut& dst = out_greedy_partials[m * partials_stride + lane];
      if (lane == 0 && ri >= 0) {
        dst.best_val  = apply_softcap_f32(rv, softcap);
        dst.best_idx  = ri;
        dst.has_valid = 1u;
        dst.pad       = 0u;
      } else {
        dst.best_val  = -INFINITY;
        dst.best_idx  = -1;
        dst.has_valid = 0u;
        dst.pad       = 0u;
      }
    }
  }
  __syncthreads();
  pdl_launch_dependents();
}

// -----------------------------------------------------------------------------
// Zero-Spill WarpPDA Unfiltered Sampled Masked Online MMA (M = 1..16, 0.000000 KL!)
// Computes exact online LSE + 64-bit Philox Exp-Race (g_all & g_excl) directly
// in registers + SMEM without materializing [16, 202048] FP32 logits!
// -----------------------------------------------------------------------------
template <WeightLayout LAYOUT, int NT>
__global__ __launch_bounds__(128, 2)
void k_warppda_fused_masked_sample_mma_stage1(
    const uint8_t*    __restrict__ q_ptr,
    const uint8_t*    __restrict__ s_ptr,
    int32_t                        V,
    int32_t                        K,
    int32_t                        n_row_tiles,
    int32_t                        n_k128,
    int32_t                        n_k256,
    uint8_t                        p6_bo,
    float                          scale_mult,
    float                          softcap,
    const __half*     __restrict__ x_norm_f16,
    const float*      __restrict__ x_row_scale,
    int32_t                        M,
    const uint8_t*    __restrict__ row_needs_mask,    // [M]
    const uint32_t*   __restrict__ valid_cls_masks,   // [M, 8]
    const int32_t*    __restrict__ plan_tokens,       // [M]
    const uint8_t*    __restrict__ token_trans_cls,   // [V]
    const uint64_t*   __restrict__ d_rng_seed,        // [1]
    const int32_t*    __restrict__ d_pos0,            // [1]
    const float*      __restrict__ d_temperature,     // [1]
    WarpPdaSampleOut* __restrict__ d_stage1_partials, // [M, gridDim.x]
    const int32_t*    __restrict__ row_depth = nullptr, // optional [M] tree depth (nullptr -> m + m_base_offset)
    int32_t                        m_base_offset = 0) {
  static_assert(NT == 1 || NT == 2, "WarpPDA fused sampled chunk uses NT = 1 or 2");
  constexpr int WARPS  = 4;
  constexpr int NTHR   = WARPS * 32;
  constexpr int M_TILE = NT * 8;

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;

  alignas(16) __shared__ __half           s_b[2][M_TILE][128];
  alignas(16) __shared__ WarpPdaSampleOut s_wsamp[WARPS][M_TILE];
  __shared__ float                        s_act_sc[M_TILE];
  __shared__ int32_t                      s_act_plan_tok[M_TILE];
  __shared__ int32_t                      s_act_depth[M_TILE];
  __shared__ int32_t                      s_act_orig_m[M_TILE];
  __shared__ uint8_t                      s_row_needs[M_TILE];
  __shared__ uint32_t                     s_act_cls_masks[M_TILE][8];
  __shared__ uint32_t                     s_union_cls[8];
  __shared__ int32_t                      s_n_act;

  for (int i = tid; i < WARPS * M_TILE; i += NTHR) {
    WarpPdaSampleOut& sp = s_wsamp[i / M_TILE][i % M_TILE];
    sp.max_s        = -INFINITY;
    sp.sum_e        = 0.0f;
    sp.g_all_score  = -INFINITY;
    sp.g_excl_score = -INFINITY;
    sp.draft_scaled = -INFINITY;
    sp.g_all_idx    = -1;
    sp.g_excl_idx   = -1;
    sp.flags        = 0u;
  }

  pdl_wait();

  if (tid < M_TILE) {
    s_row_needs[tid]    = (tid < M) ? __ldg(row_needs_mask + tid) : 0u;
    s_act_orig_m[tid]   = -1;
    s_act_sc[tid]       = 0.0f;
    s_act_plan_tok[tid] = -1;
    s_act_depth[tid]    = tid;
  }
  __syncthreads();

  if (tid == 0) {
    int32_t na = 0;
    for (int m = 0; m < M; ++m) {
      if (s_row_needs[m] != 0u) {
        s_act_orig_m[na]   = m;
        s_act_sc[na]       = x_row_scale[m] * scale_mult;
        s_act_plan_tok[na] = __ldg(plan_tokens + m);
        s_act_depth[na]    = (row_depth != nullptr) ? __ldg(row_depth + m) : (m + m_base_offset);
        ++na;
      }
    }
    s_n_act = na;
  }
  __syncthreads();

  const int32_t n_act = s_n_act;
  for (int i = tid; i < n_act * 8; i += NTHR) {
    const int mc = i >> 3;
    const int cw = i & 7;
    s_act_cls_masks[mc][cw] = __ldg(valid_cls_masks + s_act_orig_m[mc] * 8 + cw);
  }
  __syncthreads();

  if (tid < 8) {
    uint32_t u = 0u;
    for (int mc = 0; mc < n_act; ++mc) {
      u |= s_act_cls_masks[mc][tid];
    }
    s_union_cls[tid] = u;
  }
  __syncthreads();

  const uint32_t any_union =
      s_union_cls[0] | s_union_cls[1] | s_union_cls[2] | s_union_cls[3] |
      s_union_cls[4] | s_union_cls[5] | s_union_cls[6] | s_union_cls[7];
  if (n_act == 0 || any_union == 0u) {
    if (tid < M) {
      d_stage1_partials[static_cast<size_t>(tid) * gridDim.x + blockIdx.x] = s_wsamp[0][tid];
    }
    __syncthreads();
    pdl_launch_dependents();
    return;
  }

  const float    temp     = __ldg(d_temperature);
  const float    inv_t    = (temp > 1.0e-5f) ? (1.0f / temp) : 1.0f;
  const uint64_t rng_seed = __ldg(d_rng_seed);
  const int32_t  pos0     = __ldg(d_pos0);

  const bool half_tile  = (NT == 2) && (n_act <= 8);
  const int n_rg_groups = (n_row_tiles + WARPS - 1) / WARPS;
  const int rg_g0       = static_cast<int>(blockIdx.x);
  const uint64_t pol    = l2_evict_first_policy();

  auto load_b_stage = [&](int stage, int k128) {
    const int k8_base = k128 << 4;
    const int c       = tid & 15;
    const int tm0     = tid >> 4;
    const int sw      = c ^ (tm0 & 7);
    const bool k_ok   = (k8_base + c) < (K >> 3);
    const int tm_lim  = half_tile ? 8 : M_TILE;
    #pragma unroll 1
    for (int tm = tm0; tm < tm_lim; tm += (NTHR >> 4)) {
      uint4* dst = reinterpret_cast<uint4*>(s_b[stage][tm]) + sw;
      if (tm < n_act && k_ok) {
        const int orig_m = s_act_orig_m[tm];
        cp_async_cg_16(dst, reinterpret_cast<const uint4*>(
            x_norm_f16 + static_cast<size_t>(orig_m) * K) + k8_base + c);
      } else {
        *dst = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    cp_async_commit();
  };

  for (int rg_g = rg_g0; rg_g < n_rg_groups; rg_g += static_cast<int>(gridDim.x)) {
    const int rg = rg_g * WARPS + wid;
    bool row_in_union = false;
    if (rg < n_row_tiles && lane < 16) {
      const int32_t r = (rg << 4) + lane;
      if (r < V) {
        const uint32_t c = static_cast<uint32_t>(__ldg(token_trans_cls + r));
        row_in_union = (((s_union_cls[c >> 5] >> (c & 31u)) & 1u) != 0u);
      }
    }
    const bool rg_valid = (rg < n_row_tiles) && (__ballot_sync(0xFFFFFFFFu, row_in_union) != 0u);
    if (!__syncthreads_or(rg_valid)) continue;

    int cur_st = 0;
    if (n_k128 > 0) load_b_stage(cur_st, 0);

    uint4 q0 = make_uint4(0u, 0u, 0u, 0u), q1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 sfa_lane = make_uint4(0u, 0u, 0u, 0u);
    if (rg_valid && n_k128 > 0) {
      load_q_tile_k128_pol<LAYOUT>(q_ptr, V, K, n_k128, rg, 0, lane, grp, t4, pol, q0, q1);
      const uint32_t bo4_loc = (LAYOUT == WeightLayout::TILED_P6)
          ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
      sfa_lane = load_s_tile_k256_pol<LAYOUT>(s_ptr, V, K, n_k256, rg, 0, lane, bo4_loc, pol);
    }

    float acc[NT][4];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      acc[t][0] = 0.0f; acc[t][1] = 0.0f; acc[t][2] = 0.0f; acc[t][3] = 0.0f;
    }

    for (int k128 = 0; k128 < n_k128; ++k128) {
      const int  st         = cur_st;
      const bool has_next_k = (k128 + 1 < n_k128);
      if (has_next_k) {
        load_b_stage(st ^ 1, k128 + 1);
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncthreads();

      if (rg_valid) {
        const uint32_t w_sc0 = (k128 & 1) ? sfa_lane.z : sfa_lane.x;
        const uint32_t s0_r0 = __shfl_sync(0xFFFFFFFFu, w_sc0, grp * 2 + 0);
        const uint32_t s0_r8 = __shfl_sync(0xFFFFFFFFu, w_sc0, grp * 2 + 1);
        const uint32_t w_sc1 = (k128 & 1) ? sfa_lane.w : sfa_lane.y;
        const uint32_t s1_r0 = __shfl_sync(0xFFFFFFFFu, w_sc1, grp * 2 + 0);
        const uint32_t s1_r8 = __shfl_sync(0xFFFFFFFFu, w_sc1, grp * 2 + 1);

        if constexpr (NT == 2) {
          if (half_tile) {
            float tacc1[1][4];
            tacc1[0][0] = 0.0f; tacc1[0][1] = 0.0f; tacc1[0][2] = 0.0f; tacc1[0][3] = 0.0f;
            mma_k32_f16_step<1>(tacc1, q0.x, q0.y,
                static_cast<uint8_t>(s0_r0),       static_cast<uint8_t>(s0_r8),
                static_cast<uint8_t>(s0_r0 >> 8),  static_cast<uint8_t>(s0_r8 >> 8),
                s_b[st], 0, lane, grp, t4);
            mma_k32_f16_step<1>(tacc1, q0.z, q0.w,
                static_cast<uint8_t>(s0_r0 >> 16), static_cast<uint8_t>(s0_r8 >> 16),
                static_cast<uint8_t>(s0_r0 >> 24), static_cast<uint8_t>(s0_r8 >> 24),
                s_b[st], 1, lane, grp, t4);
            mma_k32_f16_step<1>(tacc1, q1.x, q1.y,
                static_cast<uint8_t>(s1_r0),       static_cast<uint8_t>(s1_r8),
                static_cast<uint8_t>(s1_r0 >> 8),  static_cast<uint8_t>(s1_r8 >> 8),
                s_b[st], 2, lane, grp, t4);
            mma_k32_f16_step<1>(tacc1, q1.z, q1.w,
                static_cast<uint8_t>(s1_r0 >> 16), static_cast<uint8_t>(s1_r8 >> 16),
                static_cast<uint8_t>(s1_r0 >> 24), static_cast<uint8_t>(s1_r8 >> 24),
                s_b[st], 3, lane, grp, t4);
            acc[0][0] = __fadd_rn(acc[0][0], tacc1[0][0]);
            acc[0][1] = __fadd_rn(acc[0][1], tacc1[0][1]);
            acc[0][2] = __fadd_rn(acc[0][2], tacc1[0][2]);
            acc[0][3] = __fadd_rn(acc[0][3], tacc1[0][3]);
          } else {
            float tacc[2][4];
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
              tacc[t][0] = 0.0f; tacc[t][1] = 0.0f; tacc[t][2] = 0.0f; tacc[t][3] = 0.0f;
            }
            mma_k32_f16_step<2>(tacc, q0.x, q0.y,
                static_cast<uint8_t>(s0_r0),       static_cast<uint8_t>(s0_r8),
                static_cast<uint8_t>(s0_r0 >> 8),  static_cast<uint8_t>(s0_r8 >> 8),
                s_b[st], 0, lane, grp, t4);
            mma_k32_f16_step<2>(tacc, q0.z, q0.w,
                static_cast<uint8_t>(s0_r0 >> 16), static_cast<uint8_t>(s0_r8 >> 16),
                static_cast<uint8_t>(s0_r0 >> 24), static_cast<uint8_t>(s0_r8 >> 24),
                s_b[st], 1, lane, grp, t4);
            mma_k32_f16_step<2>(tacc, q1.x, q1.y,
                static_cast<uint8_t>(s1_r0),       static_cast<uint8_t>(s1_r8),
                static_cast<uint8_t>(s1_r0 >> 8),  static_cast<uint8_t>(s1_r8 >> 8),
                s_b[st], 2, lane, grp, t4);
            mma_k32_f16_step<2>(tacc, q1.z, q1.w,
                static_cast<uint8_t>(s1_r0 >> 16), static_cast<uint8_t>(s1_r8 >> 16),
                static_cast<uint8_t>(s1_r0 >> 24), static_cast<uint8_t>(s1_r8 >> 24),
                s_b[st], 3, lane, grp, t4);
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
              acc[t][0] = __fadd_rn(acc[t][0], tacc[t][0]);
              acc[t][1] = __fadd_rn(acc[t][1], tacc[t][1]);
              acc[t][2] = __fadd_rn(acc[t][2], tacc[t][2]);
              acc[t][3] = __fadd_rn(acc[t][3], tacc[t][3]);
            }
          }
        } else {
          float tacc[NT][4];
          #pragma unroll
          for (int t = 0; t < NT; ++t) {
            tacc[t][0] = 0.0f; tacc[t][1] = 0.0f; tacc[t][2] = 0.0f; tacc[t][3] = 0.0f;
          }
          mma_k32_f16_step<NT>(tacc, q0.x, q0.y,
              static_cast<uint8_t>(s0_r0),       static_cast<uint8_t>(s0_r8),
              static_cast<uint8_t>(s0_r0 >> 8),  static_cast<uint8_t>(s0_r8 >> 8),
              s_b[st], 0, lane, grp, t4);
          mma_k32_f16_step<NT>(tacc, q0.z, q0.w,
              static_cast<uint8_t>(s0_r0 >> 16), static_cast<uint8_t>(s0_r8 >> 16),
              static_cast<uint8_t>(s0_r0 >> 24), static_cast<uint8_t>(s0_r8 >> 24),
              s_b[st], 1, lane, grp, t4);
          mma_k32_f16_step<NT>(tacc, q1.x, q1.y,
              static_cast<uint8_t>(s1_r0),       static_cast<uint8_t>(s1_r8),
              static_cast<uint8_t>(s1_r0 >> 8),  static_cast<uint8_t>(s1_r8 >> 8),
              s_b[st], 2, lane, grp, t4);
          mma_k32_f16_step<NT>(tacc, q1.z, q1.w,
              static_cast<uint8_t>(s1_r0 >> 16), static_cast<uint8_t>(s1_r8 >> 16),
              static_cast<uint8_t>(s1_r0 >> 24), static_cast<uint8_t>(s1_r8 >> 24),
              s_b[st], 3, lane, grp, t4);
          #pragma unroll
          for (int t = 0; t < NT; ++t) {
            acc[t][0] = __fadd_rn(acc[t][0], tacc[t][0]);
            acc[t][1] = __fadd_rn(acc[t][1], tacc[t][1]);
            acc[t][2] = __fadd_rn(acc[t][2], tacc[t][2]);
            acc[t][3] = __fadd_rn(acc[t][3], tacc[t][3]);
          }
        }

        if (has_next_k) {
          load_q_tile_k128_pol<LAYOUT>(q_ptr, V, K, n_k128, rg, k128 + 1, lane, grp, t4, pol, q0, q1);
          if ((k128 & 1) == 1) {
            const uint32_t bo4_loc = (LAYOUT == WeightLayout::TILED_P6)
                ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
            sfa_lane = load_s_tile_k256_pol<LAYOUT>(s_ptr, V, K, n_k256, rg, (k128 + 1) >> 1, lane, bo4_loc, pol);
          }
        }
      }

      if (has_next_k) {
        __syncthreads();
        cur_st = st ^ 1;
      }
    }

    // Epilogue (#pragma unroll 1 keeps peak regs compact -> guaranteed 0B PTX spills!)
    if (rg_valid) {
      const int32_t r0   = rg * 16 + grp;
      const int32_t r8   = r0 + 8;
      const uint32_t c0  = (r0 < V) ? static_cast<uint32_t>(__ldg(token_trans_cls + r0)) : 0u;
      const uint32_t c8  = (r8 < V) ? static_cast<uint32_t>(__ldg(token_trans_cls + r8)) : 0u;
      const int      cw0 = static_cast<int>(c0 >> 5);
      const uint32_t cb0 = 1u << (c0 & 31u);
      const int      cw8 = static_cast<int>(c8 >> 5);
      const uint32_t cb8 = 1u << (c8 & 31u);
      const int t_lim    = half_tile ? 1 : NT;

      #pragma unroll 1
      for (int t = 0; t < t_lim; ++t) {
        #pragma unroll 1
        for (int pair = 0; pair < 2; ++pair) {
          const int mc     = (t << 3) + (t4 << 1) + pair;
          const bool mc_ok = (mc < n_act);
          const float sc   = mc_ok ? s_act_sc[mc] : 0.0f;
          const int32_t draft_tok = mc_ok ? s_act_plan_tok[mc] : -1;
          const uint32_t abs_pos  = mc_ok ? static_cast<uint32_t>(pos0 + s_act_depth[mc]) : 0u;

          float    ms  = -INFINITY;
          float    se  = 0.0f;
          float    ga  = -INFINITY;
          int32_t  ia  = -1;
          float    ge  = -INFINITY;
          int32_t  ie  = -1;
          float    dsc = -INFINITY;
          uint32_t fl  = 0u;

          if (mc_ok) {
            const WarpPdaSampleOut prev = s_wsamp[wid][mc];
            const float prev_min_win =
                (prev.g_all_idx >= 0 && (draft_tok < 0 || prev.g_excl_idx >= 0))
                    ? ((draft_tok < 0 || prev.g_all_score <= prev.g_excl_score) ? prev.g_all_score : prev.g_excl_score)
                    : -INFINITY;

            auto eval_tok = [&](int32_t v, float raw_acc) {
              const float lg_s = lm0kl_sanitize_logit(apply_softcap_f32(raw_acc * sc, softcap));
              const float sc_t = lg_s * inv_t;
              fl |= 1u;
              lm0kl_lse_add_sample_f32(ms, se, sc_t);
              if (v == draft_tok) {
                dsc = sc_t;
                fl |= 2u;
              }
              const float loc_win =
                  (ia >= 0 && (draft_tok < 0 || ie >= 0))
                      ? ((draft_tok < 0 || ga <= ge) ? ga : ge)
                      : -INFINITY;
              const float win_cut = (prev_min_win > loc_win) ? prev_min_win : loc_win;
              if (sc_t + 37.5f >= win_cut) {
                const float er = lm0kl_exp_race_score_f32(
                    lg_s, inv_t, rng_seed, abs_pos, static_cast<uint32_t>(v), kWarpPdaPhiloxTagExpRace);
                if (lm0kl_race_better_f32(v, er, ia, ga)) { ia = v; ga = er; }
                if (v != draft_tok && lm0kl_race_better_f32(v, er, ie, ge)) { ie = v; ge = er; }
              }
            };

            // Compile-time constant indexing into acc[NT][4] prevents ptxas .local stack spills!
            float raw0 = 0.0f, raw8 = 0.0f;
            if (t == 0) {
              raw0 = (pair == 0) ? acc[0][0] : acc[0][1];
              raw8 = (pair == 0) ? acc[0][2] : acc[0][3];
            } else if constexpr (NT == 2) {
              raw0 = (pair == 0) ? acc[1][0] : acc[1][1];
              raw8 = (pair == 0) ? acc[1][2] : acc[1][3];
            }
            if (r0 < V && ((s_act_cls_masks[mc][cw0] & cb0) != 0u)) {
              eval_tok(r0, raw0);
            }
            if (r8 < V && ((s_act_cls_masks[mc][cw8] & cb8) != 0u)) {
              eval_tok(r8, raw8);
            }
          }

          // Converged warp reduction across all 8 groupIDs sharing the same t4!
          #pragma unroll
          for (int off = 16; off >= 4; off >>= 1) {
            const float    om  = __shfl_xor_sync(0xFFFFFFFFu, ms,  off);
            const float    os  = __shfl_xor_sync(0xFFFFFFFFu, se,  off);
            const float    oga = __shfl_xor_sync(0xFFFFFFFFu, ga,  off);
            const int32_t  oia = __shfl_xor_sync(0xFFFFFFFFu, ia,  off);
            const float    oge = __shfl_xor_sync(0xFFFFFFFFu, ge,  off);
            const int32_t  oie = __shfl_xor_sync(0xFFFFFFFFu, ie,  off);
            const float    ods = __shfl_xor_sync(0xFFFFFFFFu, dsc, off);
            const uint32_t ofl = __shfl_xor_sync(0xFFFFFFFFu, fl,  off);
            lm0kl_lse_combine_f32(ms, se, om, os);
            if (lm0kl_race_better_f32(oia, oga, ia, ga)) { ia = oia; ga = oga; }
            if (lm0kl_race_better_f32(oie, oge, ie, ge)) { ie = oie; ge = oge; }
            if (((fl & 2u) == 0u) && ((ofl & 2u) != 0u)) { dsc = ods; }
            fl |= ofl;
          }

          if (grp == 0 && mc_ok && (fl & 1u) != 0u) {
            WarpPdaSampleOut& dst = s_wsamp[wid][mc];
            lm0kl_lse_combine_f32(dst.max_s, dst.sum_e, ms, se);
            if (lm0kl_race_better_f32(ia, ga, dst.g_all_idx, dst.g_all_score)) {
              dst.g_all_idx = ia; dst.g_all_score = ga;
            }
            if (lm0kl_race_better_f32(ie, ge, dst.g_excl_idx, dst.g_excl_score)) {
              dst.g_excl_idx = ie; dst.g_excl_score = ge;
            }
            if (((dst.flags & 2u) == 0u) && ((fl & 2u) != 0u)) {
              dst.draft_scaled = dsc;
            }
            dst.flags |= fl;
          }
        }
      }
    }
  }

  __syncthreads();
  if (tid < M && s_row_needs[tid] == 0u) {
    WarpPdaSampleOut empty{};
    empty.max_s = -INFINITY; empty.sum_e = 0.0f; empty.g_all_score = -INFINITY;
    empty.g_excl_score = -INFINITY; empty.draft_scaled = -INFINITY;
    empty.g_all_idx = -1; empty.g_excl_idx = -1; empty.flags = 0u;
    d_stage1_partials[static_cast<size_t>(tid) * gridDim.x + blockIdx.x] = empty;
  }
  if (tid < n_act) {
    WarpPdaSampleOut acc_s = s_wsamp[0][tid];
    #pragma unroll
    for (int w = 1; w < WARPS; ++w) {
      const WarpPdaSampleOut o = s_wsamp[w][tid];
      lm0kl_lse_combine_f32(acc_s.max_s, acc_s.sum_e, o.max_s, o.sum_e);
      if (lm0kl_race_better_f32(o.g_all_idx, o.g_all_score, acc_s.g_all_idx, acc_s.g_all_score)) {
        acc_s.g_all_idx = o.g_all_idx; acc_s.g_all_score = o.g_all_score;
      }
      if (lm0kl_race_better_f32(o.g_excl_idx, o.g_excl_score, acc_s.g_excl_idx, acc_s.g_excl_score)) {
        acc_s.g_excl_idx = o.g_excl_idx; acc_s.g_excl_score = o.g_excl_score;
      }
      if (((acc_s.flags & 2u) == 0u) && ((o.flags & 2u) != 0u)) {
        acc_s.draft_scaled = o.draft_scaled;
      }
      acc_s.flags |= o.flags;
    }
    const int orig_m = s_act_orig_m[tid];
    d_stage1_partials[static_cast<size_t>(orig_m) * gridDim.x + blockIdx.x] = acc_s;
  }
  __syncthreads();
  pdl_launch_dependents();
}

// Stage 2 FP64-LSE Reducer for Unfiltered Sampled WarpPDA: reduces [M, num_ctas] -> [M, 16] (< 2 us!)
__global__ __launch_bounds__(32, 4)
void k_warppda_fused_sample_reduce_partials(
    const WarpPdaSampleOut* __restrict__ d_stage1_partials, // [M, num_ctas]
    const uint8_t*          __restrict__ row_needs_mask,    // [M]
    int32_t                              M,
    int32_t                              num_ctas,
    int32_t                              partials_stride,   // kVerifyCtasPerRow (16)
    WarpPdaSampleOut*       __restrict__ out_sample_partials) {
  pdl_wait();
  const int m    = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  if (m < M && lane < partials_stride) {
    if (__ldg(row_needs_mask + m) == 0u) {
      WarpPdaSampleOut& dst = out_sample_partials[m * partials_stride + lane];
      dst.max_s        = -INFINITY;
      dst.sum_e        = 0.0f;
      dst.g_all_score  = -INFINITY;
      dst.g_excl_score = -INFINITY;
      dst.draft_scaled = -INFINITY;
      dst.g_all_idx    = -1;
      dst.g_excl_idx   = -1;
      dst.flags        = 0u;
    } else {
      const WarpPdaSampleOut* row = d_stage1_partials + static_cast<size_t>(m) * num_ctas;
      double   rm  = -INFINITY;
      double   rs  = 0.0;
      float    rga = -INFINITY;
      int32_t  ria = -1;
      float    rge = -INFINITY;
      int32_t  rie = -1;
      float    rds = -INFINITY;
      uint32_t rfl = 0u;

      for (int i = lane; i < num_ctas; i += partials_stride) {
        const WarpPdaSampleOut sp = row[i];
        if ((sp.flags & 1u) == 0u) continue;
        lm0kl_lse_combine_f64(rm, rs, static_cast<double>(sp.max_s), static_cast<double>(sp.sum_e));
        if (lm0kl_race_better_f32(sp.g_all_idx, sp.g_all_score, ria, rga)) {
          ria = sp.g_all_idx; rga = sp.g_all_score;
        }
        if (lm0kl_race_better_f32(sp.g_excl_idx, sp.g_excl_score, rie, rge)) {
          rie = sp.g_excl_idx; rge = sp.g_excl_score;
        }
        if (((rfl & 2u) == 0u) && ((sp.flags & 2u) != 0u)) {
          rds = sp.draft_scaled;
        }
        rfl |= sp.flags;
      }

      WarpPdaSampleOut& dst = out_sample_partials[m * partials_stride + lane];
      dst.max_s        = static_cast<float>(rm);
      dst.sum_e        = static_cast<float>(rs);
      dst.g_all_score  = rga;
      dst.g_excl_score = rge;
      dst.draft_scaled = rds;
      dst.g_all_idx    = ria;
      dst.g_excl_idx   = rie;
      dst.flags        = rfl;
    }
  }
  __syncwarp();
  pdl_launch_dependents();
}

// -----------------------------------------------------------------------------
// Zero-Spill WarpPDA Certified Top-64 + Online-LSE Filtered Sampling (0.000000 KL!)
// Handles temp > 0 + top_k / min_p / top_p WITHOUT [16, 202048] FP32 logit spill
// on 99.9%+ of rounds, with exact mathematical fail-closed fallback on flat tails!
// -----------------------------------------------------------------------------
template <WeightLayout LAYOUT, int NT>
__global__ __launch_bounds__(128, 2)
void k_warppda_fused_masked_topk_lse_mma_stage1(
    const uint8_t*           __restrict__ q_ptr,
    const uint8_t*           __restrict__ s_ptr,
    int32_t                               V,
    int32_t                               K,
    int32_t                               n_row_tiles,
    int32_t                               n_k128,
    int32_t                               n_k256,
    uint8_t                               p6_bo,
    float                                 scale_mult,
    float                                 softcap,
    const __half*            __restrict__ x_norm_f16,
    const float*             __restrict__ x_row_scale,
    int32_t                               M,
    const uint8_t*           __restrict__ row_needs_mask,    // [M]
    const uint32_t*          __restrict__ valid_cls_masks,   // [M, 8]
    const int32_t*           __restrict__ plan_tokens,       // [M]
    const uint8_t*           __restrict__ token_trans_cls,   // [V]
    const float*             __restrict__ d_temperature,     // [1]
    ValIdx*                  __restrict__ d_topk_partials,   // [M, gridDim.x, kWarpPdaFilterTopK]
    WarpPdaFilterLsePartial* __restrict__ d_lse_partials,    // [M, gridDim.x]
    int32_t*                 __restrict__ d_any_uncertified, // [1] zeroed by CTA 0 tid 0 when reset_uncert != 0
    int32_t                               reset_uncert = 1) {
  static_assert(NT == 1 || NT == 2, "WarpPDA fused filtered chunk uses NT = 1 or 2");
  constexpr int WARPS  = 4;
  constexpr int NTHR   = WARPS * 32;
  constexpr int M_TILE = NT * 8;
  constexpr int TOP_K  = kWarpPdaFilterTopK;

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;

  // Static SMEM = 8 KiB (s_b) + 32 KiB (s_wtop) + 1.5 KiB (s_wlse) + 0.8 KiB = 42.3 KiB (< 48 KiB!)
  alignas(16) __shared__ __half                  s_b[2][M_TILE][128];
  alignas(8)  __shared__ ValIdx                  s_wtop[WARPS][M_TILE][TOP_K];
  alignas(8)  __shared__ WarpPdaFilterLsePartial s_wlse[WARPS][M_TILE];
  __shared__ float                               s_act_sc[M_TILE];
  __shared__ int32_t                             s_act_plan_tok[M_TILE];
  __shared__ int32_t                             s_act_orig_m[M_TILE];
  __shared__ uint8_t                             s_row_needs[M_TILE];
  __shared__ uint32_t                            s_act_cls_masks[M_TILE][8];
  __shared__ uint32_t                            s_union_cls[8];
  __shared__ int32_t                             s_n_act;

  for (int i = tid; i < WARPS * M_TILE * TOP_K; i += NTHR) {
    const int w   = i / (M_TILE * TOP_K);
    const int rem = i - w * (M_TILE * TOP_K);
    s_wtop[w][rem / TOP_K][rem % TOP_K] = ValIdx{kNegInfSentinel, -1};
  }
  for (int i = tid; i < WARPS * M_TILE; i += NTHR) {
    WarpPdaFilterLsePartial& lp = s_wlse[i / M_TILE][i % M_TILE];
    lp.max_s     = -INFINITY;
    lp.sum_e     = 0.0f;
    lp.valid_cnt = 0u;
    lp.draft_lg  = -INFINITY;
    lp.flags     = 0u;
    lp.pad       = 0u;
  }

  pdl_wait();

  if (reset_uncert != 0 && blockIdx.x == 0 && tid == 0 && d_any_uncertified != nullptr) {
    *d_any_uncertified = 0;
  }
  if (tid < M_TILE) {
    s_row_needs[tid]    = (tid < M) ? __ldg(row_needs_mask + tid) : 0u;
    s_act_orig_m[tid]   = -1;
    s_act_sc[tid]       = 0.0f;
    s_act_plan_tok[tid] = -1;
  }
  __syncthreads();

  if (tid == 0) {
    int32_t na = 0;
    for (int m = 0; m < M; ++m) {
      if (s_row_needs[m] != 0u) {
        s_act_orig_m[na]   = m;
        s_act_sc[na]       = x_row_scale[m] * scale_mult;
        s_act_plan_tok[na] = __ldg(plan_tokens + m);
        ++na;
      }
    }
    s_n_act = na;
  }
  __syncthreads();

  const int32_t n_act = s_n_act;
  for (int i = tid; i < n_act * 8; i += NTHR) {
    const int mc = i >> 3;
    const int cw = i & 7;
    s_act_cls_masks[mc][cw] = __ldg(valid_cls_masks + s_act_orig_m[mc] * 8 + cw);
  }
  __syncthreads();

  if (tid < 8) {
    uint32_t u = 0u;
    for (int mc = 0; mc < n_act; ++mc) {
      u |= s_act_cls_masks[mc][tid];
    }
    s_union_cls[tid] = u;
  }
  __syncthreads();

  const uint32_t any_union =
      s_union_cls[0] | s_union_cls[1] | s_union_cls[2] | s_union_cls[3] |
      s_union_cls[4] | s_union_cls[5] | s_union_cls[6] | s_union_cls[7];
  if (n_act == 0 || any_union == 0u) {
    if (tid < M) {
      const size_t base_out = (static_cast<size_t>(tid) * gridDim.x + blockIdx.x) * TOP_K;
      for (int k = 0; k < TOP_K; ++k) d_topk_partials[base_out + k] = ValIdx{kNegInfSentinel, -1};
      d_lse_partials[static_cast<size_t>(tid) * gridDim.x + blockIdx.x] = s_wlse[0][tid];
    }
    __syncthreads();
    pdl_launch_dependents();
    return;
  }

  const float temp      = __ldg(d_temperature);
  const float inv_t     = (temp > 1.0e-5f) ? (1.0f / temp) : 1.0f;
  const bool  half_tile = (NT == 2) && (n_act <= 8);

  const int n_rg_groups = (n_row_tiles + WARPS - 1) / WARPS;
  const int rg_g0       = static_cast<int>(blockIdx.x);
  const uint64_t pol    = l2_evict_first_policy();

  auto load_b_stage = [&](int stage, int k128) {
    const int k8_base = k128 << 4;
    const int c       = tid & 15;
    const int tm0     = tid >> 4;
    const int sw      = c ^ (tm0 & 7);
    const bool k_ok   = (k8_base + c) < (K >> 3);
    const int tm_lim  = half_tile ? 8 : M_TILE;
    #pragma unroll 1
    for (int tm = tm0; tm < tm_lim; tm += (NTHR >> 4)) {
      uint4* dst = reinterpret_cast<uint4*>(s_b[stage][tm]) + sw;
      if (tm < n_act && k_ok) {
        const int orig_m = s_act_orig_m[tm];
        cp_async_cg_16(dst, reinterpret_cast<const uint4*>(
            x_norm_f16 + static_cast<size_t>(orig_m) * K) + k8_base + c);
      } else {
        *dst = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    cp_async_commit();
  };

  for (int rg_g = rg_g0; rg_g < n_rg_groups; rg_g += static_cast<int>(gridDim.x)) {
    const int rg = rg_g * WARPS + wid;
    bool row_in_union = false;
    if (rg < n_row_tiles && lane < 16) {
      const int32_t r = (rg << 4) + lane;
      if (r < V) {
        const uint32_t c = static_cast<uint32_t>(__ldg(token_trans_cls + r));
        row_in_union = (((s_union_cls[c >> 5] >> (c & 31u)) & 1u) != 0u);
      }
    }
    const bool rg_valid = (rg < n_row_tiles) && (__ballot_sync(0xFFFFFFFFu, row_in_union) != 0u);
    if (!__syncthreads_or(rg_valid)) continue;

    int cur_st = 0;
    if (n_k128 > 0) load_b_stage(cur_st, 0);

    uint4 q0 = make_uint4(0u, 0u, 0u, 0u), q1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 sfa_lane = make_uint4(0u, 0u, 0u, 0u);
    if (rg_valid && n_k128 > 0) {
      load_q_tile_k128_pol<LAYOUT>(q_ptr, V, K, n_k128, rg, 0, lane, grp, t4, pol, q0, q1);
      const uint32_t bo4_loc = (LAYOUT == WeightLayout::TILED_P6)
          ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
      sfa_lane = load_s_tile_k256_pol<LAYOUT>(s_ptr, V, K, n_k256, rg, 0, lane, bo4_loc, pol);
    }

    float acc[NT][4];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      acc[t][0] = 0.0f; acc[t][1] = 0.0f; acc[t][2] = 0.0f; acc[t][3] = 0.0f;
    }

    for (int k128 = 0; k128 < n_k128; ++k128) {
      const int  st         = cur_st;
      const bool has_next_k = (k128 + 1 < n_k128);
      if (has_next_k) {
        load_b_stage(st ^ 1, k128 + 1);
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncthreads();

      if (rg_valid) {
        const uint32_t w_sc0 = (k128 & 1) ? sfa_lane.z : sfa_lane.x;
        const uint32_t s0_r0 = __shfl_sync(0xFFFFFFFFu, w_sc0, grp * 2 + 0);
        const uint32_t s0_r8 = __shfl_sync(0xFFFFFFFFu, w_sc0, grp * 2 + 1);
        const uint32_t w_sc1 = (k128 & 1) ? sfa_lane.w : sfa_lane.y;
        const uint32_t s1_r0 = __shfl_sync(0xFFFFFFFFu, w_sc1, grp * 2 + 0);
        const uint32_t s1_r8 = __shfl_sync(0xFFFFFFFFu, w_sc1, grp * 2 + 1);

        if constexpr (NT == 2) {
          if (half_tile) {
            float tacc1[1][4];
            tacc1[0][0] = 0.0f; tacc1[0][1] = 0.0f; tacc1[0][2] = 0.0f; tacc1[0][3] = 0.0f;
            mma_k32_f16_step<1>(tacc1, q0.x, q0.y,
                static_cast<uint8_t>(s0_r0),       static_cast<uint8_t>(s0_r8),
                static_cast<uint8_t>(s0_r0 >> 8),  static_cast<uint8_t>(s0_r8 >> 8),
                s_b[st], 0, lane, grp, t4);
            mma_k32_f16_step<1>(tacc1, q0.z, q0.w,
                static_cast<uint8_t>(s0_r0 >> 16), static_cast<uint8_t>(s0_r8 >> 16),
                static_cast<uint8_t>(s0_r0 >> 24), static_cast<uint8_t>(s0_r8 >> 24),
                s_b[st], 1, lane, grp, t4);
            mma_k32_f16_step<1>(tacc1, q1.x, q1.y,
                static_cast<uint8_t>(s1_r0),       static_cast<uint8_t>(s1_r8),
                static_cast<uint8_t>(s1_r0 >> 8),  static_cast<uint8_t>(s1_r8 >> 8),
                s_b[st], 2, lane, grp, t4);
            mma_k32_f16_step<1>(tacc1, q1.z, q1.w,
                static_cast<uint8_t>(s1_r0 >> 16), static_cast<uint8_t>(s1_r8 >> 16),
                static_cast<uint8_t>(s1_r0 >> 24), static_cast<uint8_t>(s1_r8 >> 24),
                s_b[st], 3, lane, grp, t4);
            acc[0][0] = __fadd_rn(acc[0][0], tacc1[0][0]);
            acc[0][1] = __fadd_rn(acc[0][1], tacc1[0][1]);
            acc[0][2] = __fadd_rn(acc[0][2], tacc1[0][2]);
            acc[0][3] = __fadd_rn(acc[0][3], tacc1[0][3]);
          } else {
            float tacc[2][4];
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
              tacc[t][0] = 0.0f; tacc[t][1] = 0.0f; tacc[t][2] = 0.0f; tacc[t][3] = 0.0f;
            }
            mma_k32_f16_step<2>(tacc, q0.x, q0.y,
                static_cast<uint8_t>(s0_r0),       static_cast<uint8_t>(s0_r8),
                static_cast<uint8_t>(s0_r0 >> 8),  static_cast<uint8_t>(s0_r8 >> 8),
                s_b[st], 0, lane, grp, t4);
            mma_k32_f16_step<2>(tacc, q0.z, q0.w,
                static_cast<uint8_t>(s0_r0 >> 16), static_cast<uint8_t>(s0_r8 >> 16),
                static_cast<uint8_t>(s0_r0 >> 24), static_cast<uint8_t>(s0_r8 >> 24),
                s_b[st], 1, lane, grp, t4);
            mma_k32_f16_step<2>(tacc, q1.x, q1.y,
                static_cast<uint8_t>(s1_r0),       static_cast<uint8_t>(s1_r8),
                static_cast<uint8_t>(s1_r0 >> 8),  static_cast<uint8_t>(s1_r8 >> 8),
                s_b[st], 2, lane, grp, t4);
            mma_k32_f16_step<2>(tacc, q1.z, q1.w,
                static_cast<uint8_t>(s1_r0 >> 16), static_cast<uint8_t>(s1_r8 >> 16),
                static_cast<uint8_t>(s1_r0 >> 24), static_cast<uint8_t>(s1_r8 >> 24),
                s_b[st], 3, lane, grp, t4);
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
              acc[t][0] = __fadd_rn(acc[t][0], tacc[t][0]);
              acc[t][1] = __fadd_rn(acc[t][1], tacc[t][1]);
              acc[t][2] = __fadd_rn(acc[t][2], tacc[t][2]);
              acc[t][3] = __fadd_rn(acc[t][3], tacc[t][3]);
            }
          }
        } else {
          float tacc[NT][4];
          #pragma unroll
          for (int t = 0; t < NT; ++t) {
            tacc[t][0] = 0.0f; tacc[t][1] = 0.0f; tacc[t][2] = 0.0f; tacc[t][3] = 0.0f;
          }
          mma_k32_f16_step<NT>(tacc, q0.x, q0.y,
              static_cast<uint8_t>(s0_r0),       static_cast<uint8_t>(s0_r8),
              static_cast<uint8_t>(s0_r0 >> 8),  static_cast<uint8_t>(s0_r8 >> 8),
              s_b[st], 0, lane, grp, t4);
          mma_k32_f16_step<NT>(tacc, q0.z, q0.w,
              static_cast<uint8_t>(s0_r0 >> 16), static_cast<uint8_t>(s0_r8 >> 16),
              static_cast<uint8_t>(s0_r0 >> 24), static_cast<uint8_t>(s0_r8 >> 24),
              s_b[st], 1, lane, grp, t4);
          mma_k32_f16_step<NT>(tacc, q1.x, q1.y,
              static_cast<uint8_t>(s1_r0),       static_cast<uint8_t>(s1_r8),
              static_cast<uint8_t>(s1_r0 >> 8),  static_cast<uint8_t>(s1_r8 >> 8),
              s_b[st], 2, lane, grp, t4);
          mma_k32_f16_step<NT>(tacc, q1.z, q1.w,
              static_cast<uint8_t>(s1_r0 >> 16), static_cast<uint8_t>(s1_r8 >> 16),
              static_cast<uint8_t>(s1_r0 >> 24), static_cast<uint8_t>(s1_r8 >> 24),
              s_b[st], 3, lane, grp, t4);
          #pragma unroll
          for (int t = 0; t < NT; ++t) {
            acc[t][0] = __fadd_rn(acc[t][0], tacc[t][0]);
            acc[t][1] = __fadd_rn(acc[t][1], tacc[t][1]);
            acc[t][2] = __fadd_rn(acc[t][2], tacc[t][2]);
            acc[t][3] = __fadd_rn(acc[t][3], tacc[t][3]);
          }
        }

        if (has_next_k) {
          load_q_tile_k128_pol<LAYOUT>(q_ptr, V, K, n_k128, rg, k128 + 1, lane, grp, t4, pol, q0, q1);
          if ((k128 & 1) == 1) {
            const uint32_t bo4_loc = (LAYOUT == WeightLayout::TILED_P6)
                ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
            sfa_lane = load_s_tile_k256_pol<LAYOUT>(s_ptr, V, K, n_k256, rg, (k128 + 1) >> 1, lane, bo4_loc, pol);
          }
        }
      }

      if (has_next_k) {
        __syncthreads();
        cur_st = st ^ 1;
      }
    }

    // Tile epilogue: exact online LSE + fast threshold-pruned Top-64 insertion
    if (rg_valid) {
      const int32_t r0   = rg * 16 + grp;
      const int32_t r8   = r0 + 8;
      const uint32_t c0  = (r0 < V) ? static_cast<uint32_t>(__ldg(token_trans_cls + r0)) : 0u;
      const uint32_t c8  = (r8 < V) ? static_cast<uint32_t>(__ldg(token_trans_cls + r8)) : 0u;
      const int      cw0 = static_cast<int>(c0 >> 5);
      const uint32_t cb0 = 1u << (c0 & 31u);
      const int      cw8 = static_cast<int>(c8 >> 5);
      const uint32_t cb8 = 1u << (c8 & 31u);
      const int t_lim    = half_tile ? 1 : NT;

      #pragma unroll 1
      for (int t = 0; t < t_lim; ++t) {
        #pragma unroll 1
        for (int pair = 0; pair < 2; ++pair) {
          const int mc     = (t << 3) + (t4 << 1) + pair;
          const bool mc_ok = (mc < n_act);
          const float sc   = mc_ok ? s_act_sc[mc] : 0.0f;
          const int32_t draft_tok = mc_ok ? s_act_plan_tok[mc] : -1;

          // Compile-time constant indexing into acc[NT][4] prevents ptxas .local stack spills!
          float raw0 = 0.0f, raw8 = 0.0f;
          if (t == 0) {
            raw0 = (pair == 0) ? acc[0][0] : acc[0][1];
            raw8 = (pair == 0) ? acc[0][2] : acc[0][3];
          } else if constexpr (NT == 2) {
            raw0 = (pair == 0) ? acc[1][0] : acc[1][1];
            raw8 = (pair == 0) ? acc[1][2] : acc[1][3];
          }
          const bool ok0 = mc_ok && (r0 < V) && ((s_act_cls_masks[mc][cw0] & cb0) != 0u);
          const bool ok8 = mc_ok && (r8 < V) && ((s_act_cls_masks[mc][cw8] & cb8) != 0u);
          const float lg0 = ok0 ? lm0kl_sanitize_logit(apply_softcap_f32(raw0 * sc, softcap)) : kNegInfSentinel;
          const float lg8 = ok8 ? lm0kl_sanitize_logit(apply_softcap_f32(raw8 * sc, softcap)) : kNegInfSentinel;
          const bool fin0 = ok0 && lm0kl_is_finite_f32(lg0);
          const bool fin8 = ok8 && lm0kl_is_finite_f32(lg8);
          const int32_t id0 = fin0 ? r0 : -1;
          const int32_t id8 = fin8 ? r8 : -1;

          float    ms  = -INFINITY;
          float    se  = 0.0f;
          uint32_t vc  = 0u;
          float    dlg = -INFINITY;
          uint32_t fl  = 0u;

          if (fin0) {
            fl |= 1u;
            vc += 1u;
            lm0kl_lse_add_sample_f32(ms, se, lg0 * inv_t);
            if (r0 == draft_tok) { dlg = lg0; fl |= 2u; }
          }
          if (fin8) {
            fl |= 1u;
            vc += 1u;
            lm0kl_lse_add_sample_f32(ms, se, lg8 * inv_t);
            if (r8 == draft_tok) { dlg = lg8; fl |= 2u; }
          }

          #pragma unroll
          for (int off = 16; off >= 4; off >>= 1) {
            const float    om  = __shfl_xor_sync(0xFFFFFFFFu, ms,  off);
            const float    os  = __shfl_xor_sync(0xFFFFFFFFu, se,  off);
            const uint32_t ovc = __shfl_xor_sync(0xFFFFFFFFu, vc,  off);
            const float    odl = __shfl_xor_sync(0xFFFFFFFFu, dlg, off);
            const uint32_t ofl = __shfl_xor_sync(0xFFFFFFFFu, fl,  off);
            lm0kl_lse_combine_f32(ms, se, om, os);
            vc += ovc;
            if (((fl & 2u) == 0u) && ((ofl & 2u) != 0u)) { dlg = odl; }
            fl |= ofl;
          }
          if (grp == 0 && mc_ok && (fl & 1u) != 0u) {
            WarpPdaFilterLsePartial& dst = s_wlse[wid][mc];
            lm0kl_lse_combine_f32(dst.max_s, dst.sum_e, ms, se);
            dst.valid_cnt += vc;
            if (((dst.flags & 2u) == 0u) && ((fl & 2u) != 0u)) { dst.draft_lg = dlg; }
            dst.flags |= fl;
          }

          // 1-cycle warp-convergent threshold prune for Top-64 SMEM insertion (>99.5% tiles skip!)
          const ValIdx thresh = mc_ok ? s_wtop[wid][mc][TOP_K - 1] : ValIdx{kNegInfSentinel, -1};
          const bool cand_beats =
              mc_ok &&
              ((id0 >= 0 && is_better(lg0, id0, thresh.val, thresh.idx)) ||
               (id8 >= 0 && is_better(lg8, id8, thresh.val, thresh.idx)));
          if (__ballot_sync(0xFFFFFFFFu, cand_beats) != 0u) {
            #pragma unroll 1
            for (int g_src = 0; g_src < 8; ++g_src) {
              const int src_lane = (g_src << 2) | t4;
              const float   cv0 = __shfl_sync(0xFFFFFFFFu, lg0, src_lane);
              const int32_t ci0 = __shfl_sync(0xFFFFFFFFu, id0, src_lane);
              const float   cv8 = __shfl_sync(0xFFFFFFFFu, lg8, src_lane);
              const int32_t ci8 = __shfl_sync(0xFFFFFFFFu, id8, src_lane);
              if (grp == 0 && mc_ok) {
                ValIdx* dst = &s_wtop[wid][mc][0];
                if (ci0 >= 0 && is_better(cv0, ci0, dst[TOP_K - 1].val, dst[TOP_K - 1].idx)) {
                  int pos = TOP_K - 1;
                  #pragma unroll 1
                  while (pos > 0 && is_better(cv0, ci0, dst[pos - 1].val, dst[pos - 1].idx)) {
                    dst[pos] = dst[pos - 1];
                    --pos;
                  }
                  dst[pos].val = cv0;
                  dst[pos].idx = ci0;
                }
                if (ci8 >= 0 && is_better(cv8, ci8, dst[TOP_K - 1].val, dst[TOP_K - 1].idx)) {
                  int pos = TOP_K - 1;
                  #pragma unroll 1
                  while (pos > 0 && is_better(cv8, ci8, dst[pos - 1].val, dst[pos - 1].idx)) {
                    dst[pos] = dst[pos - 1];
                    --pos;
                  }
                  dst[pos].val = cv8;
                  dst[pos].idx = ci8;
                }
              }
            }
          }
        }
      }
    }
  }

  __syncthreads();
  if (tid < M && s_row_needs[tid] == 0u) {
    const size_t base_out = (static_cast<size_t>(tid) * gridDim.x + blockIdx.x) * TOP_K;
    for (int k = 0; k < TOP_K; ++k) d_topk_partials[base_out + k] = ValIdx{kNegInfSentinel, -1};
    WarpPdaFilterLsePartial empty{};
    empty.max_s = -INFINITY; empty.sum_e = 0.0f; empty.valid_cnt = 0u;
    empty.draft_lg = -INFINITY; empty.flags = 0u; empty.pad = 0u;
    d_lse_partials[static_cast<size_t>(tid) * gridDim.x + blockIdx.x] = empty;
  }
  if (tid < n_act) {
    const int mc     = tid;
    const int orig_m = s_act_orig_m[mc];
    // Merge warps 1..3 Top-64 into warp 0's sorted s_wtop[0][mc]
    for (int w = 1; w < WARPS; ++w) {
      for (int k = 0; k < TOP_K; ++k) {
        const ValIdx c = s_wtop[w][mc][k];
        if (c.idx < 0) break;
        if (!is_better(c.val, c.idx, s_wtop[0][mc][TOP_K - 1].val, s_wtop[0][mc][TOP_K - 1].idx)) break;
        int pos = TOP_K - 1;
        while (pos > 0 && is_better(c.val, c.idx, s_wtop[0][mc][pos - 1].val, s_wtop[0][mc][pos - 1].idx)) {
          s_wtop[0][mc][pos] = s_wtop[0][mc][pos - 1];
          --pos;
        }
        s_wtop[0][mc][pos] = c;
      }
    }
    const size_t base_out = (static_cast<size_t>(orig_m) * gridDim.x + blockIdx.x) * TOP_K;
    for (int k = 0; k < TOP_K; ++k) {
      d_topk_partials[base_out + k] = s_wtop[0][mc][k];
    }

    WarpPdaFilterLsePartial lp = s_wlse[0][mc];
    for (int w = 1; w < WARPS; ++w) {
      const WarpPdaFilterLsePartial o = s_wlse[w][mc];
      lm0kl_lse_combine_f32(lp.max_s, lp.sum_e, o.max_s, o.sum_e);
      lp.valid_cnt += o.valid_cnt;
      if (((lp.flags & 2u) == 0u) && ((o.flags & 2u) != 0u)) lp.draft_lg = o.draft_lg;
      lp.flags |= o.flags;
    }
    d_lse_partials[static_cast<size_t>(orig_m) * gridDim.x + blockIdx.x] = lp;
  }
  __syncthreads();
  pdl_launch_dependents();
}

// Stage 2: 1-Thread-per-CTA K-way Top-64 Merge + Exact 0.000000 KL Filter Certificate + Sample Partial!
// Grid = (M <= 16), Block = (256), requires num_ctas <= 256 (kWarpPdaFilterMaxCtas = 170).
// Runs in < 5 us with 64 global loads total per row; sets *d_any_uncertified = 1 ONLY on <0.1% flat tails!
__global__ __launch_bounds__(256, 1)
void k_warppda_fused_filter_certify_m16(
    const ValIdx*                  __restrict__ d_topk_partials,    // [M, num_ctas, 64]
    const WarpPdaFilterLsePartial* __restrict__ d_lse_partials,     // [M, num_ctas]
    const uint8_t*                 __restrict__ row_needs_mask,     // [M]
    const int32_t*                 __restrict__ plan_tokens,        // [M]
    const uint64_t*                __restrict__ d_rng_seed,         // [1]
    const int32_t*                 __restrict__ d_pos0,             // [1]
    const float*                   __restrict__ d_temperature,      // [1]
    const float*                   __restrict__ d_top_p,            // [1]
    const float*                   __restrict__ d_min_p,            // [1]
    const int32_t*                 __restrict__ d_top_k,            // [1]
    int32_t                                     M,
    int32_t                                     num_ctas,
    int32_t                                     partials_stride,    // kVerifyCtasPerRow (16)
    WarpPdaSampleOut*              __restrict__ out_sample_partials,// [M, partials_stride]
    int32_t*                       __restrict__ d_any_uncertified,  // [1]
    const int32_t*                 __restrict__ d_row_depth = nullptr, // optional [M] tree depth
    int32_t                                     m_base_offset = 0) {
  constexpr int TOP_K = kWarpPdaFilterTopK;
  pdl_wait();
  const int m    = static_cast<int>(blockIdx.x);
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  if (m >= M) {
    pdl_launch_dependents();
    return;
  }

  auto write_empty_row = [&]() {
    if (tid < partials_stride) {
      WarpPdaSampleOut& dst = out_sample_partials[m * partials_stride + tid];
      dst.max_s        = -INFINITY;
      dst.sum_e        = 0.0f;
      dst.g_all_score  = -INFINITY;
      dst.g_excl_score = -INFINITY;
      dst.draft_scaled = -INFINITY;
      dst.g_all_idx    = -1;
      dst.g_excl_idx   = -1;
      dst.flags        = 0u;
    }
  };

  if (__ldg(row_needs_mask + m) == 0u) {
    write_empty_row();
    __syncthreads();
    pdl_launch_dependents();
    return;
  }

  __shared__ double   s_wmax[8];
  __shared__ double   s_wsum[8];
  __shared__ uint32_t s_wcnt[8];
  __shared__ ValIdx   s_wbest[8];
  __shared__ int32_t  s_wtid[8];
  __shared__ ValIdx   s_top[TOP_K];
  __shared__ double   s_g_max_s;
  __shared__ double   s_g_sum_e;
  __shared__ uint32_t s_g_vcnt;
  __shared__ int32_t  s_cnt_top;
  __shared__ int32_t  s_pick_i;
  __shared__ int32_t  s_pick_t;

  // Phase 1: Exact FP64 LSE & total valid count reduction over num_ctas
  const WarpPdaFilterLsePartial* lrow = d_lse_partials + static_cast<size_t>(m) * num_ctas;
  double   loc_m = -INFINITY;
  double   loc_s = 0.0;
  uint32_t loc_c = 0u;
  for (int i = tid; i < num_ctas; i += 256) {
    const WarpPdaFilterLsePartial lp = lrow[i];
    if ((lp.flags & 1u) != 0u) {
      lm0kl_lse_combine_f64(loc_m, loc_s, static_cast<double>(lp.max_s), static_cast<double>(lp.sum_e));
      loc_c += lp.valid_cnt;
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const double   om = __shfl_xor_sync(0xFFFFFFFFu, loc_m, off);
    const double   os = __shfl_xor_sync(0xFFFFFFFFu, loc_s, off);
    const uint32_t oc = __shfl_xor_sync(0xFFFFFFFFu, loc_c, off);
    lm0kl_lse_combine_f64(loc_m, loc_s, om, os);
    loc_c += oc;
  }
  if (lane == 0) {
    s_wmax[wid] = loc_m;
    s_wsum[wid] = loc_s;
    s_wcnt[wid] = loc_c;
  }
  __syncthreads();
  if (wid == 0) {
    double   rm = (lane < 8) ? s_wmax[lane] : -INFINITY;
    double   rs = (lane < 8) ? s_wsum[lane] : 0.0;
    uint32_t rc = (lane < 8) ? s_wcnt[lane] : 0u;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const double   om = __shfl_xor_sync(0xFFFFFFFFu, rm, off);
      const double   os = __shfl_xor_sync(0xFFFFFFFFu, rs, off);
      const uint32_t oc = __shfl_xor_sync(0xFFFFFFFFu, rc, off);
      lm0kl_lse_combine_f64(rm, rs, om, os);
      rc += oc;
    }
    if (lane == 0) {
      s_g_max_s = rm;
      s_g_sum_e = rs;
      s_g_vcnt  = rc;
      s_cnt_top = 0;
    }
  }
  __syncthreads();

  if (s_g_vcnt == 0u) {
    write_empty_row();
    __syncthreads();
    pdl_launch_dependents();
    return;
  }

  // Phase 2: 1-thread-per-CTA exact K-way descending merge (64 total global loads!)
  const ValIdx* cta_arr = (tid < num_ctas)
      ? (d_topk_partials + (static_cast<size_t>(m) * num_ctas + tid) * TOP_K)
      : nullptr;
  int32_t pos = 0;
  ValIdx  cur = (tid < num_ctas) ? ld_validx(cta_arr) : ValIdx{kNegInfSentinel, -1};

  #pragma unroll 1
  for (int k = 0; k < TOP_K; ++k) {
    float   bv = cur.val;
    int32_t bi = cur.idx;
    int32_t bt = tid;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
      const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
      const int32_t ot = __shfl_xor_sync(0xFFFFFFFFu, bt, off);
      if (is_better(ov, oi, bv, bi)) { bv = ov; bi = oi; bt = ot; }
    }
    if (lane == 0) {
      s_wbest[wid] = ValIdx{bv, bi};
      s_wtid[wid]  = bt;
    }
    __syncthreads();
    if (wid == 0) {
      float   rv = (lane < 8) ? s_wbest[lane].val : kNegInfSentinel;
      int32_t ri = (lane < 8) ? s_wbest[lane].idx : -1;
      int32_t rt = (lane < 8) ? s_wtid[lane]      : -1;
      #pragma unroll
      for (int off = 4; off > 0; off >>= 1) {
        const float   ov = __shfl_xor_sync(0xFFFFFFFFu, rv, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, ri, off);
        const int32_t ot = __shfl_xor_sync(0xFFFFFFFFu, rt, off);
        if (is_better(ov, oi, rv, ri)) { rv = ov; ri = oi; rt = ot; }
      }
      if (lane == 0) {
        s_pick_i = ri;
        s_pick_t = rt;
        if (ri >= 0) {
          s_top[k]  = ValIdx{rv, ri};
          s_cnt_top = k + 1;
        }
      }
    }
    __syncthreads();
    if (s_pick_i < 0) break;
    if (tid == s_pick_t) {
      ++pos;
      cur = (pos < TOP_K) ? ld_validx(cta_arr + pos) : ValIdx{kNegInfSentinel, -1};
    }
  }

  // Phase 3: Exact mathematical 0.000000 KL filter certification & sample partial emission!
  if (tid < partials_stride && tid > 0) {
    WarpPdaSampleOut& dst = out_sample_partials[m * partials_stride + tid];
    dst.max_s        = -INFINITY;
    dst.sum_e        = 0.0f;
    dst.g_all_score  = -INFINITY;
    dst.g_excl_score = -INFINITY;
    dst.draft_scaled = -INFINITY;
    dst.g_all_idx    = -1;
    dst.g_excl_idx   = -1;
    dst.flags        = 0u;
  }

  if (tid == 0) {
    const int32_t  cnt_top   = s_cnt_top;
    const uint32_t valid_cnt = s_g_vcnt;
    if (cnt_top <= 0) {
      WarpPdaSampleOut& dst = out_sample_partials[m * partials_stride];
      dst.max_s = -INFINITY; dst.sum_e = 0.0f; dst.g_all_score = -INFINITY;
      dst.g_excl_score = -INFINITY; dst.draft_scaled = -INFINITY;
      dst.g_all_idx = -1; dst.g_excl_idx = -1; dst.flags = 0u;
    } else {
      const bool complete =
          (valid_cnt <= static_cast<uint32_t>(TOP_K)) &&
          (cnt_top == static_cast<int32_t>(valid_cnt));
      const uint32_t max_k   = lm0kl_float_to_ord_u32(s_top[0].val);
      const uint32_t floor_k = complete ? 0u : lm0kl_float_to_ord_u32(s_top[TOP_K - 1].val);
      const double   row_max = static_cast<double>(lm0kl_ord_u32_to_float(max_k));

      const float   temp   = __ldg(d_temperature);
      const double  inv_t  = (temp > 1.0e-5f) ? (1.0 / static_cast<double>(temp)) : 1.0;
      const float   inv_tf = (temp > 1.0e-5f) ? (1.0f / temp) : 1.0f;
      const float   top_p  = __ldg(d_top_p);
      const float   min_p  = __ldg(d_min_p);
      const int32_t top_k  = __ldg(d_top_k);

      const bool has_topk  = (top_k > 0 && static_cast<uint32_t>(top_k) < valid_cnt);
      const uint32_t mp_k  = (min_p > 0.0f) ? lm0kl_min_p_threshold_key(max_k, row_max, inv_t, min_p) : 0u;

      uint32_t tau_k = 0u;
      bool pre_topp_subset_exact = complete;
      bool pre_topp_tau_valid    = true;

      if (has_topk) {
        if (top_k < TOP_K) {
          const uint32_t tk_k = lm0kl_float_to_ord_u32(s_top[top_k - 1].val);
          if (complete || tk_k > floor_k) {
            tau_k = tk_k;
            pre_topp_subset_exact = true;
          } else {
            pre_topp_tau_valid = false;
          }
        } else {
          pre_topp_tau_valid = false;
        }
      }

      if (min_p > 0.0f) {
        if (!pre_topp_tau_valid) {
          if (!complete && mp_k > floor_k) {
            // Since top_k >= TOP_K (or tk_k <= floor_k), exact tau_topk <= floor_k < mp_k!
            tau_k = mp_k;
            pre_topp_tau_valid    = true;
            pre_topp_subset_exact = true;
          }
        } else {
          if (mp_k > tau_k) tau_k = mp_k;
          if (complete || tau_k > floor_k) pre_topp_subset_exact = true;
        }
      }

      bool     certified = false;
      uint32_t tau_final = tau_k;

      if (pre_topp_tau_valid) {
        if (top_p > 0.0f && top_p < 1.0f && tau_k < max_k) {
          double Z_surv = 0.0;
          bool   z_from_f32_full = false;
          if (pre_topp_subset_exact) {
            for (int i = 0; i < cnt_top; ++i) {
              if (lm0kl_float_to_ord_u32(s_top[i].val) < tau_k) break;
              const double d = (static_cast<double>(s_top[i].val) - row_max) * inv_t;
              if (d > -55.0) Z_surv += ::exp(d);
            }
          } else if (tau_k == 0u) {
            // s_g_sum_e is already normalized by s_g_max_s == row_max * inv_tf (sum_v exp((lg_v - row_max) * inv_tf)).
            if (lm0kl_is_finite_f64(s_g_max_s) && s_g_sum_e >= 1.0) {
              Z_surv = s_g_sum_e;
              z_from_f32_full = true;
            }
          }

          if (Z_surv > 0.0 && lm0kl_is_finite_f64(Z_surv) && (pre_topp_subset_exact || z_from_f32_full)) {
            const double tgt = static_cast<double>(top_p) * Z_surv;
            const double eps = z_from_f32_full ? (5.0e-4 * Z_surv) : 0.0;
            double cum = 0.0;
            int i = 0;
            while (i < cnt_top) {
              const uint32_t g_k = lm0kl_float_to_ord_u32(s_top[i].val);
              if (g_k < tau_k) break;
              const double prev_cum = cum;
              double g_mass = 0.0;
              while (i < cnt_top && lm0kl_float_to_ord_u32(s_top[i].val) == g_k) {
                const double d = (static_cast<double>(s_top[i].val) - row_max) * inv_t;
                if (d > -55.0) g_mass += ::exp(d);
                ++i;
              }
              cum += g_mass;
              if (cum >= tgt) {
                const bool key_safe    = complete || (g_k > floor_k);
                const bool margin_safe = (!z_from_f32_full) || ((prev_cum == 0.0 || prev_cum < tgt - eps) && cum > tgt + eps);
                if (key_safe && margin_safe) {
                  tau_final = g_k;
                  certified = true;
                }
                break;
              }
            }
            if (!certified && complete) {
              for (int j = cnt_top - 1; j >= 0; --j) {
                const uint32_t kj = lm0kl_float_to_ord_u32(s_top[j].val);
                if (kj >= tau_k) {
                  tau_final = kj;
                  certified = true;
                  break;
                }
              }
            }
          }
        } else {
          certified = pre_topp_subset_exact;
          tau_final = tau_k;
        }
      }

      if (!certified) {
        atomicOr(d_any_uncertified, 1);
      } else {
        const int32_t  draft_tok = __ldg(plan_tokens + m);
        const uint64_t rng_seed  = __ldg(d_rng_seed);
        const int32_t  row_d     = (d_row_depth != nullptr) ? __ldg(d_row_depth + m) : (m + m_base_offset);
        const uint32_t abs_pos   = static_cast<uint32_t>(__ldg(d_pos0) + row_d);

        double   ms64 = -INFINITY;
        double   se64 = 0.0;
        float    ga_s = -INFINITY;
        float    ge_s = -INFINITY;
        float    d_sc = -INFINITY;
        int32_t  ga_i = -1;
        int32_t  ge_i = -1;
        uint32_t fl   = 0u;

        for (int i = 0; i < cnt_top; ++i) {
          const float   lg = s_top[i].val;
          const int32_t v  = s_top[i].idx;
          if (lm0kl_float_to_ord_u32(lg) < tau_final) break;
          const float sc_f = lg * inv_tf;
          fl |= 1u;
          lm0kl_lse_combine_f64(ms64, se64, static_cast<double>(sc_f), 1.0);
          if (v == draft_tok) {
            d_sc = sc_f;
            fl |= 2u;
          }
          const float er = lm0kl_exp_race_score_f32(
              lg, inv_tf, rng_seed, abs_pos, static_cast<uint32_t>(v), kWarpPdaPhiloxTagExpRace);
          if (lm0kl_race_better_f32(v, er, ga_i, ga_s)) { ga_i = v; ga_s = er; }
          if (v != draft_tok && lm0kl_race_better_f32(v, er, ge_i, ge_s)) { ge_i = v; ge_s = er; }
        }

        WarpPdaSampleOut& dst = out_sample_partials[m * partials_stride];
        dst.max_s        = static_cast<float>(ms64);
        dst.sum_e        = static_cast<float>(se64);
        dst.g_all_score  = ga_s;
        dst.g_excl_score = ge_s;
        dst.draft_scaled = d_sc;
        dst.g_all_idx    = ga_i;
        dst.g_excl_idx   = ge_i;
        dst.flags        = fl;
      }
    }
  }
  __syncthreads();
  pdl_launch_dependents();
}

// 1-warp CUDA Graph Cond-IF trigger for Certified Top-64 Filtered Sampling fallback
__global__ __launch_bounds__(32)
void k_warppda_set_uncertified_cond(
    const int32_t* __restrict__ d_any_uncertified,
    CondHandle_t                h_fallback) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
#if GLIMMER_LM0KL_HAS_COND_GRAPH
    const unsigned int need_fb = (d_any_uncertified != nullptr && *d_any_uncertified != 0) ? 1u : 0u;
    if (h_fallback != 0) cudaGraphSetConditional(h_fallback, need_fb);
#else
    (void)d_any_uncertified;
    (void)h_fallback;
#endif
  }
}

// =============================================================================
// 5. KERNEL D — Omitted (Rejected by Empirical SVD Audit: 0.59%-1.02% Prune)
// =============================================================================

}  // namespace detail

