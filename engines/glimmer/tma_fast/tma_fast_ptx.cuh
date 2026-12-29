// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/glimmer/strata_glimmer_tma_fast.cuh (inside namespace glimmer_tma).
static constexpr int32_t  kGb10SMs          = 48;  // Legacy fallback; live launches query glimmer_hw::glimmer_device_profile()
static constexpr uint64_t kL2EvictFirstHint = 0x12F0000000000000ull;

inline int32_t glimmer_device_sm_count() noexcept {
  return glimmer_hw::glimmer_device_profile().effective_sms();
}

// Check if arch-accelerated sm_120a/sm_121a PTX is active in this compiler pass
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
#define GLIMMER_TMA_SM12X_ACCEL 1
#else
#define GLIMMER_TMA_SM12X_ACCEL 0
#endif

// =============================================================================
// Blackwell sm_121a Low-Level PTX Primitives (TMA, mbarrier, L2 EF, PDL, MMA)
// =============================================================================
namespace ptx {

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

__device__ __forceinline__ void ld_ef_256b_v8(const void* p, uint4& a, uint4& b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && \
    defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 9))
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

__device__ __forceinline__ void ld_ef_256b_v4x2(const void* p, uint4& a, uint4& b) {
  const uint8_t* bp = reinterpret_cast<const uint8_t*>(p);
  a = ld_ef_v4(bp);
  b = ld_ef_v4(bp + 16);
}

template <bool USE_V8>
__device__ __forceinline__ void ld_ef_256b(const void* p, uint4& a, uint4& b) {
  if constexpr (USE_V8) ld_ef_256b_v8(p, a, b);
  else                  ld_ef_256b_v4x2(p, a, b);
}

__device__ __forceinline__ uint32_t ld_ef_u32(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  const uint64_t pol = l2_evict_first_policy();
  uint32_t v;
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

__device__ __forceinline__ void mbarrier_init(uint64_t* bar, uint32_t count) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(count) : "memory");
#else
  (void)bar; (void)count;
#endif
}

// Order generic-proxy mbarrier.init writes before TMA async-proxy cp.async.bulk reads.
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
      "{\n.reg .pred P;\nLAB_TMA_WAIT_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1;\n"
      "@!P bra LAB_TMA_WAIT_%=;\n}\n"
      :: "r"(a), "r"(parity) : "memory");
#else
  (void)bar; (void)parity;
#endif
}

// 1D Bulk TMA with L2_EVICT_FIRST cache hint (16B aligned src/dst/bytes)
__device__ __forceinline__ void tma1d_ef(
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

// 2D Tensor TMA with L2_EVICT_FIRST cache hint
__device__ __forceinline__ void tma2d_ef(
    void* dst_smem, const CUtensorMap* tmap, int32_t c0, int32_t c1, uint64_t* bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
  const uint32_t b = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%2, %3}], [%4], %5;\n"
      :: "r"(d), "l"(tmap), "r"(c0), "r"(c1), "r"(b), "l"(kL2EvictFirstHint) : "memory");
#else
  (void)dst_smem; (void)tmap; (void)c0; (void)c1; (void)bar;
#endif
}

// 2D Tensor TMA normal L2 policy (for L2-resident activations!)
__device__ __forceinline__ void tma2d_normal(
    void* dst_smem, const CUtensorMap* tmap, int32_t c0, int32_t c1, uint64_t* bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
  const uint32_t b = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%2, %3}], [%4];\n"
      :: "r"(d), "l"(tmap), "r"(c0), "r"(c1), "r"(b) : "memory");
#else
  (void)dst_smem; (void)tmap; (void)c0; (void)c1; (void)bar;
#endif
}

__device__ __forceinline__ void prefetch_tensormap(const CUtensorMap* tmap) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("prefetch.tensormap [%0];\n" :: "l"(tmap));
#else
  (void)tmap;
#endif
}

template <int BAR_ID, int N_THREADS>
__device__ __forceinline__ void bar_sync_named() {
  asm volatile("bar.sync %0, %1;\n" :: "n"(BAR_ID), "n"(N_THREADS) : "memory");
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

template <bool ENABLE_PDL, typename... KernelArgs, typename... CallArgs>
static inline void launch_maybe_pdl(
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
      cudaLaunchKernelEx(&cfg, kernel, std::forward<CallArgs>(args)...);
      return;
    }
#endif
  }
  kernel<<<grid, block, dyn_smem, stream>>>(std::forward<CallArgs>(args)...);
}

template <bool P6>
__device__ __forceinline__ uint4 load_scale_tile_ef(
    const uint8_t* __restrict__ s_tiles, int32_t tile_idx, int lane, uint32_t bo4) {
  if constexpr (P6) {
    const uint32_t* tp = reinterpret_cast<const uint32_t*>(
        s_tiles + static_cast<size_t>(tile_idx) * 192ull);
    const uint32_t sw01 = ld_ef_u32(tp + lane);
    const uint32_t sw2  = (lane < 16) ? ld_ef_u32(tp + 32 + lane) : 0u;
    const uint32_t w1   = __shfl_down_sync(0xFFFFFFFFu, sw01, 16);
    if (lane < 16) return glimmer_tc::detail::nvfp4_p6_unpack16(sw01, w1, sw2, bo4);
    return make_uint4(0u, 0u, 0u, 0u);
  } else {
    const uint4* tp = reinterpret_cast<const uint4*>(
        s_tiles + static_cast<size_t>(tile_idx) * 256ull);
    if (lane < 16) return ld_ef_v4(tp + lane);
    return make_uint4(0u, 0u, 0u, 0u);
  }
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

// Host helper: build 2D TMA descriptor for a row-major byte matrix [rows, row_bytes]
// box_bytes = inner box dim (<= 256 for uint8 or use uint32 elements for larger boxes!),
// box_rows  = outer box dim. Using CU_TENSOR_MAP_DATA_TYPE_UINT32 allows box_bytes up to 1024!
static inline bool make_tma2d_u32_desc(
    CUtensorMap* out,
    const void* global_ptr,
    uint64_t rows,
    uint64_t row_bytes,
    uint32_t box_rows,
    uint32_t box_bytes) {
  const uint64_t global_dim[2]     = {row_bytes >> 2, rows};
  const uint64_t global_strides[1] = {row_bytes};
  const uint32_t box_dim[2]        = {box_bytes >> 2, box_rows};
  const uint32_t elem_strides[2]   = {1u, 1u};
  CUresult res = cuTensorMapEncodeTiled(
      out,
      CU_TENSOR_MAP_DATA_TYPE_UINT32,
      2,
      const_cast<void*>(global_ptr),
      global_dim,
      global_strides,
      box_dim,
      elem_strides,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_NONE,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return (res == CUDA_SUCCESS);
}

// Host helper: build 2D TMA descriptor for FP16 [M, K] with hardware SWIZZLE_128B!
// Each box is [box_rows=16, box_cols=64 __half (=128 bytes)] -> 0 bank conflicts!
static inline bool make_tma2d_f16_sw128_desc(
    CUtensorMap* out,
    const __half* global_ptr,
    uint64_t rows,
    uint64_t cols,
    uint32_t box_rows) {
  const uint64_t global_dim[2]     = {cols, rows};
  const uint64_t global_strides[1] = {cols * sizeof(__half)};
  const uint32_t box_dim[2]        = {64u, box_rows};
  const uint32_t elem_strides[2]   = {1u, 1u};
  CUresult res = cuTensorMapEncodeTiled(
      out,
      CU_TENSOR_MAP_DATA_TYPE_FLOAT16,
      2,
      const_cast<__half*>(global_ptr),
      global_dim,
      global_strides,
      box_dim,
      elem_strides,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return (res == CUDA_SUCCESS);
}

}  // namespace ptx

// =============================================================================
// Helper: Opt-in dynamic SMEM setter (keyed per (device_id, fn), mutex-safe)
// =============================================================================
template <typename KernelT>
static inline cudaError_t ensure_optin_smem(KernelT kernel, int bytes) {
  if (bytes <= 49152) return cudaSuccess;
  int dev = 0;
  cudaError_t derr = cudaGetDevice(&dev);
  if (derr != cudaSuccess) return derr;
  struct SmemKey { int dev; const void* fn; };
  static std::mutex s_mu;
  static SmemKey    keys[256] = {};
  static int        vals[256] = {};
  static int        cnt       = 0;
  const void* fn = reinterpret_cast<const void*>(kernel);
  std::lock_guard<std::mutex> lk(s_mu);
  for (int i = 0; i < cnt; ++i) {
    if (keys[i].dev == dev && keys[i].fn == fn) {
      if (vals[i] >= bytes) return cudaSuccess;
      cudaError_t err = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
      if (err == cudaSuccess) vals[i] = bytes;
      return err;
    }
  }
  cudaError_t err = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
  if (err == cudaSuccess && cnt < 256) {
    keys[cnt] = SmemKey{dev, fn};
    vals[cnt] = bytes;
    ++cnt;
  }
  return err;
}

