// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/glimmer/strata_glimmer_pdl_attn.cuh (inside namespace glimmer_pdl_attn).
// =============================================================================
// Constants & Configuration
// =============================================================================

static constexpr int32_t kHidden            = GLIMMER_HIDDEN_SIZE;      // 6656
static constexpr int32_t kHq                = GLIMMER_NUM_HEADS;        // 32
static constexpr int32_t kHkv               = GLIMMER_NUM_KV_HEADS;     // 2
static constexpr int32_t kGqaRatio          = GLIMMER_GQA_GROUPS;       // 16
static constexpr int32_t kHd                = GLIMMER_HEAD_DIM;         // 128
static constexpr int32_t kQDim              = GLIMMER_ATTN_Q_DIM;       // 4096
static constexpr int32_t kKvDim             = GLIMMER_ATTN_KV_DIM;      // 256
static constexpr int32_t kQkvDim            = kQDim + 2 * kKvDim;       // 4608 = 72 * 64
static constexpr int32_t kQkvGateDim        = kQkvDim + kQDim;          // 8704 = 136 * 64
static constexpr int32_t kQkvN64Tiles       = kQkvDim / 64;             // 72
static constexpr int32_t kQkvGateN64Tiles   = kQkvGateDim / 64;         // 136
static constexpr int32_t kNormChunkSize     = 64;                       // 4 warps x 16 rows
static constexpr int32_t kNormChunksHidden  = kHidden / kNormChunkSize; // 104 = 13 * 8
static constexpr int32_t kMaxNormChunks     = 128;                      // Max D = 8192 (bounds s_p[128])
static constexpr int32_t kNormBlocks512     = kHidden / 512;            // 13 (A1-3 canonical)
static constexpr int32_t kMaxSplitKV        = 64;                       // 64 x 2 Hkv = 128 CTAs
static constexpr int32_t kMaxOprojHalfTiles = 512;                      // Bounds O_proj 832-CTA half-sum buf
static constexpr size_t  kMaxOptInSmemBytes = 101376;                   // 99 KiB hard cap
static constexpr float   kW4A16Power2Restore = 256.0f;                  // Exact 2^-8 lop3 restore (0 ULP)

static inline bool sm120_oproj_832_enabled(const glimmer_hw::GlimmerDeviceProfile& hw_p) noexcept {
  static const bool env_on = []() {
    const char* ev = std::getenv("NEUTR_5090_OPROJ_832");
    return (ev != nullptr && std::atoi(ev) != 0);
  }();
  return env_on && hw_p.sm_arch_tag == 120 && hw_p.num_sms > 64;
}

static inline bool sm120_shared_rope_enabled(const glimmer_hw::GlimmerDeviceProfile& hw_p) noexcept {
  static const bool env_on = []() {
    const char* ev = std::getenv("NEUTR_5090_SHARED_ROPE");
    return (ev != nullptr && std::atoi(ev) != 0);
  }();
  return env_on && hw_p.sm_arch_tag == 120 && hw_p.num_sms > 64;
}

enum class Stage3Mode : int32_t {
  DIRECT_RESIDUAL_SUMSQ = 0,  // res_out = bf16(res_in + gemm); partial_sum_sq(res_out)
  POSTNORM_SUB_SUMSQ    = 1,  // sub_out = bf16(gemm); partial_sum_sq(sub_out) for post_ln+res+pre_ln
};

// =============================================================================
// Low-Level PDL & Deterministic Reduction Primitives
// =============================================================================
namespace ptx {

__device__ __forceinline__ void pdl_wait() {
#if defined(GLIMMER_ENABLE_PDL) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

// Equivalent to cudaTriggerProgrammaticLaunchCompletion() on sm_120a / sm_121a
__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(GLIMMER_ENABLE_PDL) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

template <bool USE_PDL, typename KernelFn, typename... Args>
static inline cudaError_t launch_pdl(
    KernelFn kernel, dim3 grid, dim3 block, size_t dyn_smem, cudaStream_t stream, Args... args) {
#if defined(GLIMMER_ENABLE_PDL)
  if constexpr (USE_PDL) {
    if (glimmer_hw::glimmer_device_profile().has_pdl_tma) {
      cudaLaunchConfig_t cfg{};
      cfg.gridDim          = grid;
      cfg.blockDim         = block;
      cfg.dynamicSmemBytes = dyn_smem;
      cfg.stream           = stream;
      cudaLaunchAttribute attr[1];
      attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
      attr[0].val.programmaticStreamSerializationAllowed = 1;
      cfg.attrs    = attr;
      cfg.numAttrs = 1;
      return cudaLaunchKernelEx(&cfg, kernel, args...);
    }
  }
#endif
  kernel<<<grid, block, dyn_smem, stream>>>(args...);
  return cudaGetLastError();
}

// Exact 4-level balanced binary-tree sum over 16 elements inside a warp at fixed t4:
//   grp = 0..7 holds sq0 (rows 0..7) and sq8 (rows 8..15).
//   xor 4 -> pairs (0+1),(2+3),(4+5),(6+7); xor 8 -> quads; xor 16 -> octets; then s0+s8.
// IEEE-754 __fadd_rn is commutative -> 0 ULP invariant across all lanes/warps/GPUs!
__device__ __forceinline__ float warp_chunk16_pairwise_sum(float sq0, float sq8) {
  float s0 = sq0;
  s0 = __fadd_rn(s0, __shfl_xor_sync(0xFFFFFFFFu, s0, 4));
  s0 = __fadd_rn(s0, __shfl_xor_sync(0xFFFFFFFFu, s0, 8));
  s0 = __fadd_rn(s0, __shfl_xor_sync(0xFFFFFFFFu, s0, 16));
  float s8 = sq8;
  s8 = __fadd_rn(s8, __shfl_xor_sync(0xFFFFFFFFu, s8, 4));
  s8 = __fadd_rn(s8, __shfl_xor_sync(0xFFFFFFFFu, s8, 8));
  s8 = __fadd_rn(s8, __shfl_xor_sync(0xFFFFFFFFu, s8, 16));
  return __fadd_rn(s0, s8);
}

// Canonical reduction of chunk-64 partial_sum_sq[0..n_chunks-1]:
//   For H=6656 (n_chunks == 104 = 13 * 8):
//     1) 3-level balanced binary tree per 512-element block (8 chunks of 64)
//     2) Strict ascending __fadd_rn over g = 0..12 (matching [A1-3] 13x512 norm!)
//   For generic n_chunks: strict ascending __fadd_rn over c = 0..n_chunks-1.
__device__ __forceinline__ float reduce_canonical_chunks_f32(
    const float* __restrict__ s_p, int32_t n_chunks) {
  if (n_chunks == kNormChunksHidden) {
    float tot = 0.0f;
#pragma unroll
    for (int g = 0; g < kNormBlocks512; ++g) {
      const int b = g << 3;
      const float p0 = __fadd_rn(s_p[b + 0], s_p[b + 1]);
      const float p1 = __fadd_rn(s_p[b + 2], s_p[b + 3]);
      const float p2 = __fadd_rn(s_p[b + 4], s_p[b + 5]);
      const float p3 = __fadd_rn(s_p[b + 6], s_p[b + 7]);
      const float q0 = __fadd_rn(p0, p1);
      const float q1 = __fadd_rn(p2, p3);
      const float blk = __fadd_rn(q0, q1);
      tot = __fadd_rn(tot, blk);
    }
    return tot;
  }
  float tot = 0.0f;
  for (int32_t c = 0; c < n_chunks; ++c) {
    tot = __fadd_rn(tot, s_p[c]);
  }
  return tot;
}

// Exact M=1 resident SMEM k32 W4A16 MMA step (0 ULP identical to w4a16_mma_k32_step<1>!)
__device__ __forceinline__ void w4a16_mma_k32_step_m1_resident(
    float (&acc)[4],
    uint32_t q_r0, uint32_t q_r8,
    uint8_t sc_r0_0, uint8_t sc_r8_0,
    uint8_t sc_r0_1, uint8_t sc_r8_1,
    const __half* __restrict__ s_x,
    int k_off, int lane, int grp, int t4) {
  const int base = lane & ~3;
  const int sh   = t4 << 3;
  // First k16
  {
    const uint32_t w0_lo = __shfl_sync(0xFFFFFFFFu, q_r0, base + 0);
    const uint32_t w0_hi = __shfl_sync(0xFFFFFFFFu, q_r0, base + 1);
    const uint32_t w8_lo = __shfl_sync(0xFFFFFFFFu, q_r8, base + 0);
    const uint32_t w8_hi = __shfl_sync(0xFFFFFFFFu, q_r8, base + 1);
    const __half2 sc08 = glimmer_tc::detail::fp8x2_e4m3_to_h2(
        static_cast<uint16_t>(sc_r0_0) | (static_cast<uint16_t>(sc_r8_0) << 8));
    const __half2 sc0_h2 = __low2half2(sc08);
    const __half2 sc8_h2 = __high2half2(sc08);
    const uint32_t a0 = glimmer_tc::detail::fp4x2_scaled_to_f16x2_bits(static_cast<uint8_t>(w0_lo >> sh), sc0_h2);
    const uint32_t a1 = glimmer_tc::detail::fp4x2_scaled_to_f16x2_bits(static_cast<uint8_t>(w8_lo >> sh), sc8_h2);
    const uint32_t a2 = glimmer_tc::detail::fp4x2_scaled_to_f16x2_bits(static_cast<uint8_t>(w0_hi >> sh), sc0_h2);
    const uint32_t a3 = glimmer_tc::detail::fp4x2_scaled_to_f16x2_bits(static_cast<uint8_t>(w8_hi >> sh), sc8_h2);
    const uint32_t b0 = (grp == 0) ? *reinterpret_cast<const uint32_t*>(&s_x[k_off + (t4 << 1)]) : 0u;
    const uint32_t b1 = (grp == 0) ? *reinterpret_cast<const uint32_t*>(&s_x[k_off + 8 + (t4 << 1)]) : 0u;
    glimmer_tc::detail::mma_m16n8k16_f16(acc[0], acc[1], acc[2], acc[3], a0, a1, a2, a3, b0, b1);
  }
  // Second k16
  {
    const uint32_t w0_lo = __shfl_sync(0xFFFFFFFFu, q_r0, base + 2);
    const uint32_t w0_hi = __shfl_sync(0xFFFFFFFFu, q_r0, base + 3);
    const uint32_t w8_lo = __shfl_sync(0xFFFFFFFFu, q_r8, base + 2);
    const uint32_t w8_hi = __shfl_sync(0xFFFFFFFFu, q_r8, base + 3);
    const __half2 sc08 = glimmer_tc::detail::fp8x2_e4m3_to_h2(
        static_cast<uint16_t>(sc_r0_1) | (static_cast<uint16_t>(sc_r8_1) << 8));
    const __half2 sc0_h2 = __low2half2(sc08);
    const __half2 sc8_h2 = __high2half2(sc08);
    const uint32_t a0 = glimmer_tc::detail::fp4x2_scaled_to_f16x2_bits(static_cast<uint8_t>(w0_lo >> sh), sc0_h2);
    const uint32_t a1 = glimmer_tc::detail::fp4x2_scaled_to_f16x2_bits(static_cast<uint8_t>(w8_lo >> sh), sc8_h2);
    const uint32_t a2 = glimmer_tc::detail::fp4x2_scaled_to_f16x2_bits(static_cast<uint8_t>(w0_hi >> sh), sc0_h2);
    const uint32_t a3 = glimmer_tc::detail::fp4x2_scaled_to_f16x2_bits(static_cast<uint8_t>(w8_hi >> sh), sc8_h2);
    const uint32_t b0 = (grp == 0) ? *reinterpret_cast<const uint32_t*>(&s_x[k_off + 16 + (t4 << 1)]) : 0u;
    const uint32_t b1 = (grp == 0) ? *reinterpret_cast<const uint32_t*>(&s_x[k_off + 24 + (t4 << 1)]) : 0u;
    glimmer_tc::detail::mma_m16n8k16_f16(acc[0], acc[1], acc[2], acc[3], a0, a1, a2, a3, b0, b1);
  }
}

template <typename KernelT>
static inline cudaError_t ensure_optin_smem(
    KernelT kernel, int dyn_bytes, int static_bytes_hint = 0, cudaStream_t stream = nullptr) {
  if (dyn_bytes <= 0 || (dyn_bytes + static_bytes_hint) <= 49152) return cudaSuccess;
  int dev = 0;
  cudaError_t derr = cudaGetDevice(&dev);
  if (derr != cudaSuccess) return derr;
  const void* fn = reinterpret_cast<const void*>(kernel);

  struct Entry { int dev_id; const void* fn; int bytes; };
  static std::mutex mtx;
  static Entry entries[256] = {};
  static int cnt = 0;

  std::lock_guard<std::mutex> lock(mtx);
  int found_idx = -1;
  for (int i = 0; i < cnt; ++i) {
    if (entries[i].dev_id == dev && entries[i].fn == fn) {
      if (entries[i].bytes >= dyn_bytes) return cudaSuccess;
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
  cudaError_t err = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn_bytes);
  if (err != cudaSuccess) return err;
  if (found_idx >= 0) {
    entries[found_idx].bytes = dyn_bytes;
  } else if (cnt < 256) {
    entries[cnt] = Entry{dev, fn, dyn_bytes};
    ++cnt;
  }
  return cudaSuccess;
}

// Stream-K-exact 1-lop3 + 1-mul.rn.bf16x2 E2M1->BF16 helpers (0 ULP vs strata_glimmer_streamk_gemm.cuh!)
__device__ __forceinline__ uint32_t e2m1x2_scaled_to_bf16x2_lop3_2m8(
    uint32_t packed_word, uint32_t shift_bits, uint32_t sc_bf2_2p118) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint32_t byte_u32;
  asm("bfe.u32 %0, %1, %2, 8;" : "=r"(byte_u32) : "r"(packed_word), "r"(shift_bits));
  const uint32_t pair = byte_u32 | (byte_u32 << 12);
  const uint32_t mag  = (pair << 6) & 0x01C001C0u;
  const uint32_t sgn  = pair << 12;
  uint32_t raw;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;"
      : "=r"(raw) : "r"(sgn), "r"(0x80008000u), "r"(mag));
  uint32_t out;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(raw), "r"(sc_bf2_2p118));
  return out;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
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

__device__ __forceinline__ void w4a16_lop3_mma_k32_m1_resident_bf16(
    float (&acc)[4],
    uint32_t q_r0, uint32_t q_r8,
    uint8_t sc_r0_0, uint8_t sc_r8_0,
    uint8_t sc_r0_1, uint8_t sc_r8_1,
    const uint32_t* __restrict__ sx_u32,
    int lane, int grp, int t4) {
  const int base = lane & ~3;
  const uint32_t sh = static_cast<uint32_t>(t4 << 3);
  {
    const uint32_t w0_lo = __shfl_sync(0xFFFFFFFFu, q_r0, base + 0);
    const uint32_t w0_hi = __shfl_sync(0xFFFFFFFFu, q_r0, base + 1);
    const uint32_t w8_lo = __shfl_sync(0xFFFFFFFFu, q_r8, base + 0);
    const uint32_t w8_hi = __shfl_sync(0xFFFFFFFFu, q_r8, base + 1);
    uint32_t sc0_bf2, sc8_bf2;
    ue4m3_pair_to_bf16x2_2p118(sc_r0_0, sc_r8_0, sc0_bf2, sc8_bf2);
    const uint32_t a0 = e2m1x2_scaled_to_bf16x2_lop3_2m8(w0_lo, sh, sc0_bf2);
    const uint32_t a1 = e2m1x2_scaled_to_bf16x2_lop3_2m8(w8_lo, sh, sc8_bf2);
    const uint32_t a2 = e2m1x2_scaled_to_bf16x2_lop3_2m8(w0_hi, sh, sc0_bf2);
    const uint32_t a3 = e2m1x2_scaled_to_bf16x2_lop3_2m8(w8_hi, sh, sc8_bf2);
    const uint32_t b0 = (grp == 0) ? sx_u32[0 + t4] : 0u;
    const uint32_t b1 = (grp == 0) ? sx_u32[4 + t4] : 0u;
    glimmer_tc::detail::mma_m16n8k16_bf16(acc[0], acc[1], acc[2], acc[3], a0, a1, a2, a3, b0, b1);
  }
  {
    const uint32_t w0_lo = __shfl_sync(0xFFFFFFFFu, q_r0, base + 2);
    const uint32_t w0_hi = __shfl_sync(0xFFFFFFFFu, q_r0, base + 3);
    const uint32_t w8_lo = __shfl_sync(0xFFFFFFFFu, q_r8, base + 2);
    const uint32_t w8_hi = __shfl_sync(0xFFFFFFFFu, q_r8, base + 3);
    uint32_t sc0_bf2, sc8_bf2;
    ue4m3_pair_to_bf16x2_2p118(sc_r0_1, sc_r8_1, sc0_bf2, sc8_bf2);
    const uint32_t a0 = e2m1x2_scaled_to_bf16x2_lop3_2m8(w0_lo, sh, sc0_bf2);
    const uint32_t a1 = e2m1x2_scaled_to_bf16x2_lop3_2m8(w8_lo, sh, sc8_bf2);
    const uint32_t a2 = e2m1x2_scaled_to_bf16x2_lop3_2m8(w0_hi, sh, sc0_bf2);
    const uint32_t a3 = e2m1x2_scaled_to_bf16x2_lop3_2m8(w8_hi, sh, sc8_bf2);
    const uint32_t b0 = (grp == 0) ? sx_u32[8 + t4]  : 0u;
    const uint32_t b1 = (grp == 0) ? sx_u32[12 + t4] : 0u;
    glimmer_tc::detail::mma_m16n8k16_bf16(acc[0], acc[1], acc[2], acc[3], a0, a1, a2, a3, b0, b1);
  }
}

template <int NT>
__device__ __forceinline__ void w4a16_lop3_mma_k32_sw_bf16(
    float (&acc)[NT][4],
    uint32_t q_r0, uint32_t q_r8,
    uint8_t sc_r0_0, uint8_t sc_r8_0,
    uint8_t sc_r0_1, uint8_t sc_r8_1,
    const __nv_bfloat16 (&s_b)[NT * 8][256],
    int k32_idx, int lane, int grp, int t4) {
  const int base = lane & ~3;
  const uint32_t sh = static_cast<uint32_t>(t4 << 3);
  {
    const uint32_t w0_lo = __shfl_sync(0xFFFFFFFFu, q_r0, base + 0);
    const uint32_t w0_hi = __shfl_sync(0xFFFFFFFFu, q_r0, base + 1);
    const uint32_t w8_lo = __shfl_sync(0xFFFFFFFFu, q_r8, base + 0);
    const uint32_t w8_hi = __shfl_sync(0xFFFFFFFFu, q_r8, base + 1);
    uint32_t sc0_bf2, sc8_bf2;
    ue4m3_pair_to_bf16x2_2p118(sc_r0_0, sc_r8_0, sc0_bf2, sc8_bf2);
    const uint32_t a0 = e2m1x2_scaled_to_bf16x2_lop3_2m8(w0_lo, sh, sc0_bf2);
    const uint32_t a1 = e2m1x2_scaled_to_bf16x2_lop3_2m8(w8_lo, sh, sc8_bf2);
    const uint32_t a2 = e2m1x2_scaled_to_bf16x2_lop3_2m8(w0_hi, sh, sc0_bf2);
    const uint32_t a3 = e2m1x2_scaled_to_bf16x2_lop3_2m8(w8_hi, sh, sc8_bf2);
    const int sw0 = ((k32_idx << 2) + 0) ^ grp;
    const int sw1 = ((k32_idx << 2) + 1) ^ grp;
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int tok = (t << 3) + grp;
      const uint32_t* row_u32 = reinterpret_cast<const uint32_t*>(s_b[tok]);
      const uint32_t b0 = row_u32[(sw0 << 2) + t4];
      const uint32_t b1 = row_u32[(sw1 << 2) + t4];
      glimmer_tc::detail::mma_m16n8k16_bf16(
          acc[t][0], acc[t][1], acc[t][2], acc[t][3], a0, a1, a2, a3, b0, b1);
    }
  }
  {
    const uint32_t w0_lo = __shfl_sync(0xFFFFFFFFu, q_r0, base + 2);
    const uint32_t w0_hi = __shfl_sync(0xFFFFFFFFu, q_r0, base + 3);
    const uint32_t w8_lo = __shfl_sync(0xFFFFFFFFu, q_r8, base + 2);
    const uint32_t w8_hi = __shfl_sync(0xFFFFFFFFu, q_r8, base + 3);
    uint32_t sc0_bf2, sc8_bf2;
    ue4m3_pair_to_bf16x2_2p118(sc_r0_1, sc_r8_1, sc0_bf2, sc8_bf2);
    const uint32_t a0 = e2m1x2_scaled_to_bf16x2_lop3_2m8(w0_lo, sh, sc0_bf2);
    const uint32_t a1 = e2m1x2_scaled_to_bf16x2_lop3_2m8(w8_lo, sh, sc8_bf2);
    const uint32_t a2 = e2m1x2_scaled_to_bf16x2_lop3_2m8(w0_hi, sh, sc0_bf2);
    const uint32_t a3 = e2m1x2_scaled_to_bf16x2_lop3_2m8(w8_hi, sh, sc8_bf2);
    const int sw0 = ((k32_idx << 2) + 2) ^ grp;
    const int sw1 = ((k32_idx << 2) + 3) ^ grp;
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int tok = (t << 3) + grp;
      const uint32_t* row_u32 = reinterpret_cast<const uint32_t*>(s_b[tok]);
      const uint32_t b0 = row_u32[(sw0 << 2) + t4];
      const uint32_t b1 = row_u32[(sw1 << 2) + t4];
      glimmer_tc::detail::mma_m16n8k16_bf16(
          acc[t][0], acc[t][1], acc[t][2], acc[t][3], a0, a1, a2, a3, b0, b1);
    }
  }
}

}  // namespace ptx

// =============================================================================
// STAGE 1: QKVGate Row-Order Emission ([Q, K, V] BEFORE AttnGate) + Early PDL
//          + Overlapped QK-Norm / NeoX RoPE / Hybrid KV Store
// =============================================================================

// Stage 1 (M == 1): Resident x_f16[6656] (13 KiB SMEM, 0 K-loop barriers!)
//   Phase 1: emits [Q, K, V] tiles ng in [0..71] (rows 0..4607)
//   Early PDL signal: `griddepcontrol.launch_dependents` right after Phase 1!
//   Phase 2: emits AttnGate tiles ng in [72..135] (rows 4608..8703)
template <bool P6, bool USE_PDL>
__global__ __launch_bounds__(128, 2)
void k_pdl_qkvgate_roworder_w4a16_m1(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    int32_t N, int32_t n_row_tiles, int32_t K, int32_t n_k128, int32_t n_k256,
    glimmer_tc::SegmentScale2Desc seg_s2, uint8_t p6_bo,
    const __half* __restrict__ x_f16,
    __nv_bfloat16* __restrict__ qkvg_out,
    int32_t qkv_n64_tiles,
    float out_scale) {
  constexpr int WARPS = 4;
  constexpr int NTHR  = WARPS * 32;
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const int n_total_n64 = (n_row_tiles + WARPS - 1) / WARPS;
  const int phase1_end  = min(qkv_n64_tiles, n_total_n64);

  // Resident input activation x_f16[n_k256*256] (K=6656 -> 13,312 B = 13.0 KiB!)
  extern __shared__ __align__(16) __half s_x[];

  // Prefetch tile-0 weights BEFORE PDL wait!
  const int ng_init = static_cast<int>(blockIdx.x);
  const int rg_init = ng_init * WARPS + wid;
  uint4 q0 = make_uint4(0u, 0u, 0u, 0u), q1 = make_uint4(0u, 0u, 0u, 0u);
  uint4 sfa_lane = make_uint4(0u, 0u, 0u, 0u);
  if (ng_init < phase1_end && rg_init < n_row_tiles && n_k128 > 0) {
    glimmer_tma::ptx::ld_ef_256b_v8(
        q_tiles + static_cast<size_t>(rg_init * n_k128) * 1024ull + (lane << 5), q0, q1);
    sfa_lane = glimmer_tma::ptx::load_scale_tile_ef<P6>(s_tiles, rg_init * n_k256, lane, bo4);
  }

  if constexpr (USE_PDL) ptx::pdl_wait();

  // Load x_f16[0..K-1] into SMEM ONCE and zero-fill tail [K, n_k256*256) so K % 256 != 0 is safe!
  const int K8    = K >> 3;
  const int Kpad8 = n_k256 << 5;
  const uint4* x4 = reinterpret_cast<const uint4*>(x_f16);
  uint4* sx4      = reinterpret_cast<uint4*>(s_x);
  for (int i = tid; i < Kpad8; i += NTHR) {
    sx4[i] = (i < K8) ? __ldg(x4 + i) : make_uint4(0u, 0u, 0u, 0u);
  }
  __syncthreads();

  auto run_tile = [&](int ng, int next_ng, bool has_prefetched) {
    const int rg = ng * WARPS + wid;
    const bool rg_valid = (rg < n_row_tiles);
    const int q_base = rg * n_k128;
    const int s_base = rg * n_k256;

    if (!has_prefetched && rg_valid && n_k128 > 0) {
      glimmer_tma::ptx::ld_ef_256b_v8(
          q_tiles + static_cast<size_t>(q_base) * 1024ull + (lane << 5), q0, q1);
      sfa_lane = glimmer_tma::ptx::load_scale_tile_ef<P6>(s_tiles, s_base, lane, bo4);
    }

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (rg_valid) {
      const int next_rg = (next_ng >= 0) ? (next_ng * WARPS + wid) : n_row_tiles;
      for (int k256 = 0; k256 < n_k256; ++k256) {
        const bool has_next_k = (k256 + 1 < n_k256);
        const int k128_0 = k256 << 1;
        const int k128_1 = k128_0 + 1;
        const bool has_1 = (k128_1 < n_k128);

        uint4 q2 = make_uint4(0u, 0u, 0u, 0u), q3 = make_uint4(0u, 0u, 0u, 0u);
        if (has_1) {
          glimmer_tma::ptx::ld_ef_256b_v8(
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

        const int kb = k256 << 8;
        ptx::w4a16_mma_k32_step_m1_resident(acc, q0.x, q0.y,
            static_cast<uint8_t>(s0_r0),       static_cast<uint8_t>(s0_r8),
            static_cast<uint8_t>(s0_r0 >> 8),  static_cast<uint8_t>(s0_r8 >> 8),
            s_x, kb + 0, lane, grp, t4);
        ptx::w4a16_mma_k32_step_m1_resident(acc, q0.z, q0.w,
            static_cast<uint8_t>(s0_r0 >> 16), static_cast<uint8_t>(s0_r8 >> 16),
            static_cast<uint8_t>(s0_r0 >> 24), static_cast<uint8_t>(s0_r8 >> 24),
            s_x, kb + 32, lane, grp, t4);
        ptx::w4a16_mma_k32_step_m1_resident(acc, q1.x, q1.y,
            static_cast<uint8_t>(s1_r0),       static_cast<uint8_t>(s1_r8),
            static_cast<uint8_t>(s1_r0 >> 8),  static_cast<uint8_t>(s1_r8 >> 8),
            s_x, kb + 64, lane, grp, t4);
        ptx::w4a16_mma_k32_step_m1_resident(acc, q1.z, q1.w,
            static_cast<uint8_t>(s1_r0 >> 16), static_cast<uint8_t>(s1_r8 >> 16),
            static_cast<uint8_t>(s1_r0 >> 24), static_cast<uint8_t>(s1_r8 >> 24),
            s_x, kb + 96, lane, grp, t4);

        uint4 nq0 = make_uint4(0u, 0u, 0u, 0u), nq1 = make_uint4(0u, 0u, 0u, 0u);
        uint4 next_sfa = make_uint4(0u, 0u, 0u, 0u);
        if (has_next_k) {
          glimmer_tma::ptx::ld_ef_256b_v8(
              q_tiles + static_cast<size_t>(q_base + (k256 + 1) * 2) * 1024ull + (lane << 5), nq0, nq1);
          next_sfa = glimmer_tma::ptx::load_scale_tile_ef<P6>(s_tiles, s_base + k256 + 1, lane, bo4);
        } else if (next_rg < n_row_tiles) {
          glimmer_tma::ptx::ld_ef_256b_v8(
              q_tiles + static_cast<size_t>(next_rg * n_k128) * 1024ull + (lane << 5), nq0, nq1);
          next_sfa = glimmer_tma::ptx::load_scale_tile_ef<P6>(s_tiles, next_rg * n_k256, lane, bo4);
        }

        if (has_1) {
          ptx::w4a16_mma_k32_step_m1_resident(acc, q2.x, q2.y,
              static_cast<uint8_t>(s2_r0),       static_cast<uint8_t>(s2_r8),
              static_cast<uint8_t>(s2_r0 >> 8),  static_cast<uint8_t>(s2_r8 >> 8),
              s_x, kb + 128, lane, grp, t4);
          ptx::w4a16_mma_k32_step_m1_resident(acc, q2.z, q2.w,
              static_cast<uint8_t>(s2_r0 >> 16), static_cast<uint8_t>(s2_r8 >> 16),
              static_cast<uint8_t>(s2_r0 >> 24), static_cast<uint8_t>(s2_r8 >> 24),
              s_x, kb + 160, lane, grp, t4);
          ptx::w4a16_mma_k32_step_m1_resident(acc, q3.x, q3.y,
              static_cast<uint8_t>(s3_r0),       static_cast<uint8_t>(s3_r8),
              static_cast<uint8_t>(s3_r0 >> 8),  static_cast<uint8_t>(s3_r8 >> 8),
              s_x, kb + 192, lane, grp, t4);
          ptx::w4a16_mma_k32_step_m1_resident(acc, q3.z, q3.w,
              static_cast<uint8_t>(s3_r0 >> 16), static_cast<uint8_t>(s3_r8 >> 16),
              static_cast<uint8_t>(s3_r0 >> 24), static_cast<uint8_t>(s3_r8 >> 24),
              s_x, kb + 224, lane, grp, t4);
        }
        q0 = nq0; q1 = nq1; sfa_lane = next_sfa;
      }

      if (t4 == 0) {
        const int r0 = rg * 16 + grp;
        const int r8 = r0 + 8;
        if (r0 < N) qkvg_out[r0] = __float2bfloat16_rn(acc[0] * (seg_s2.get(r0) * out_scale));
        if (r8 < N) qkvg_out[r8] = __float2bfloat16_rn(acc[2] * (seg_s2.get(r8) * out_scale));
      }
    }
  };

  // Phase 1: Strictly emit [Q, K, V] tiles FIRST (ng in [0..phase1_end-1])
  bool pref = (ng_init < phase1_end);
  for (int ng = ng_init; ng < phase1_end; ng += static_cast<int>(gridDim.x)) {
    const int n_next = ng + static_cast<int>(gridDim.x);
    const int next_target = (n_next < phase1_end)
                                ? n_next
                                : ((phase1_end + ng_init < n_total_n64) ? (phase1_end + ng_init) : -1);
    run_tile(ng, next_target, pref);
    pref = true;
  }

  // Early PDL Trigger right after [Q, K, V] Phase 1!
  // Downstream QK-Norm/RoPE/KV-Store launches with <0.4 us gap & computes RoPE
  // cos/sin concurrently with Phase 2 AttnGate emission!
  if constexpr (USE_PDL) ptx::pdl_launch_dependents();

  // Phase 2: Emit AttnGate tiles SECOND (ng in [phase1_end..n_total_n64-1])
  for (int ng = phase1_end + ng_init; ng < n_total_n64; ng += static_cast<int>(gridDim.x)) {
    const int n_next = ng + static_cast<int>(gridDim.x);
    run_tile(ng, (n_next < n_total_n64) ? n_next : -1, pref);
    pref = true;
  }
}

// Stage 1 (M >= 2, supports NT=1 [M<=8], NT=2 [M<=16], NT=4 [M<=32, 1x weight read!]):
//   WARPS=4 (128 threads), M_TILE = NT*8 (NT=4 -> 32 KiB SMEM <= 99 KiB, 0B spill!).
//   Emits [Q, K, V] FIRST -> calls `griddepcontrol.launch_dependents` -> emits AttnGate!
template <int NT, bool P6, bool USE_PDL>
__global__ __launch_bounds__(128, (NT <= 2 ? 2 : 1))
void k_pdl_qkvgate_roworder_w4a16_mb(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    int32_t N, int32_t n_row_tiles, int32_t K, int32_t n_k128, int32_t n_k256,
    glimmer_tc::SegmentScale2Desc seg_s2, uint8_t p6_bo,
    const __half* __restrict__ x_f16, int32_t M,
    __nv_bfloat16* __restrict__ qkvg_out,
    int32_t qkv_n64_tiles,
    float out_scale) {
  constexpr int WARPS  = 4;
  constexpr int M_TILE = NT * 8;
  constexpr int NTHR   = WARPS * 32;
  const int tid    = static_cast<int>(threadIdx.x);
  const int wid    = tid >> 5;
  const int lane   = tid & 31;
  const int grp    = lane >> 2;
  const int t4     = lane & 3;
  const int m_base = static_cast<int>(blockIdx.y) * M_TILE;
  if (m_base >= M) return;
  const int rem = min(M_TILE, M - m_base);
  const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const int K8 = K >> 3;
  const int n_total_n64 = (n_row_tiles + WARPS - 1) / WARPS;
  const int phase1_end  = min(qkv_n64_tiles, n_total_n64);

  // 2-stage double-buffered FP16 activations (NT=2 -> 16 KiB SMEM, 0 bank conflicts!)
  alignas(16) __shared__ __half s_b[2][M_TILE][256];

  const int ng_init = static_cast<int>(blockIdx.x);
  const int rg_init = ng_init * WARPS + wid;
  uint4 q0 = make_uint4(0u, 0u, 0u, 0u), q1 = make_uint4(0u, 0u, 0u, 0u);
  uint4 sfa_lane = make_uint4(0u, 0u, 0u, 0u);
  if (ng_init < phase1_end && rg_init < n_row_tiles && n_k128 > 0) {
    glimmer_tma::ptx::ld_ef_256b_v8(
        q_tiles + static_cast<size_t>(rg_init * n_k128) * 1024ull + (lane << 5), q0, q1);
    sfa_lane = glimmer_tma::ptx::load_scale_tile_ef<P6>(s_tiles, rg_init * n_k256, lane, bo4);
  }

  if constexpr (USE_PDL) ptx::pdl_wait();

  const __half* x_base = x_f16 + static_cast<size_t>(m_base) * K;
  auto load_b_stage = [&](int stage, int k256) {
    const int k8_base = k256 << 5;
    for (int idx = tid; idx < M_TILE * 32; idx += NTHR) {
      const int tm = idx >> 5;
      const int c  = idx & 31;
      const int sw = c ^ (tm & 7);
      uint4* dst = reinterpret_cast<uint4*>(s_b[stage][tm]) + sw;
      if (tm < rem && (k8_base + c) < K8) {
        glimmer_tma::ptx::cp_async_cg_16(
            dst, reinterpret_cast<const uint4*>(x_base + static_cast<size_t>(tm) * K) + k8_base + c);
      } else {
        *dst = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    glimmer_tma::ptx::cp_async_commit();
  };

  auto run_tile_mb = [&](int ng, int next_ng, bool has_prefetched) {
    const int rg       = ng * WARPS + wid;
    const int next_rg  = (next_ng >= 0) ? (next_ng * WARPS + wid) : n_row_tiles;
    const bool rg_valid = (rg < n_row_tiles);
    const int q_base   = rg * n_k128;
    const int s_base   = rg * n_k256;

    if (!has_prefetched && rg_valid && n_k128 > 0) {
      glimmer_tma::ptx::ld_ef_256b_v8(
          q_tiles + static_cast<size_t>(q_base) * 1024ull + (lane << 5), q0, q1);
      sfa_lane = glimmer_tma::ptx::load_scale_tile_ef<P6>(s_tiles, s_base, lane, bo4);
    }

    float acc[NT][4];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      acc[t][0] = 0.0f; acc[t][1] = 0.0f; acc[t][2] = 0.0f; acc[t][3] = 0.0f;
    }

    int cur_st = 0;
    if (n_k256 > 0) load_b_stage(0, 0);

    for (int k256 = 0; k256 < n_k256; ++k256) {
      const int st = cur_st;
      const bool has_next_k = (k256 + 1 < n_k256);
      if (has_next_k) {
        load_b_stage(st ^ 1, k256 + 1);
        glimmer_tma::ptx::cp_async_wait<1>();
      } else {
        glimmer_tma::ptx::cp_async_wait<0>();
      }
      __syncthreads();

      if (rg_valid) {
        const int k128_0 = k256 << 1;
        const int k128_1 = k128_0 + 1;
        const bool has_1 = (k128_1 < n_k128);

        uint4 q2 = make_uint4(0u, 0u, 0u, 0u), q3 = make_uint4(0u, 0u, 0u, 0u);
        if (has_1) {
          glimmer_tma::ptx::ld_ef_256b_v8(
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

        glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q0.x, q0.y,
            static_cast<uint8_t>(s0_r0),       static_cast<uint8_t>(s0_r8),
            static_cast<uint8_t>(s0_r0 >> 8),  static_cast<uint8_t>(s0_r8 >> 8),
            s_b[st], 0, lane, grp, t4);
        glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q0.z, q0.w,
            static_cast<uint8_t>(s0_r0 >> 16), static_cast<uint8_t>(s0_r8 >> 16),
            static_cast<uint8_t>(s0_r0 >> 24), static_cast<uint8_t>(s0_r8 >> 24),
            s_b[st], 1, lane, grp, t4);
        glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q1.x, q1.y,
            static_cast<uint8_t>(s1_r0),       static_cast<uint8_t>(s1_r8),
            static_cast<uint8_t>(s1_r0 >> 8),  static_cast<uint8_t>(s1_r8 >> 8),
            s_b[st], 2, lane, grp, t4);
        glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q1.z, q1.w,
            static_cast<uint8_t>(s1_r0 >> 16), static_cast<uint8_t>(s1_r8 >> 16),
            static_cast<uint8_t>(s1_r0 >> 24), static_cast<uint8_t>(s1_r8 >> 24),
            s_b[st], 3, lane, grp, t4);

        uint4 nq0 = make_uint4(0u, 0u, 0u, 0u), nq1 = make_uint4(0u, 0u, 0u, 0u);
        uint4 next_sfa = make_uint4(0u, 0u, 0u, 0u);
        if (has_next_k) {
          glimmer_tma::ptx::ld_ef_256b_v8(
              q_tiles + static_cast<size_t>(q_base + (k256 + 1) * 2) * 1024ull + (lane << 5), nq0, nq1);
          next_sfa = glimmer_tma::ptx::load_scale_tile_ef<P6>(s_tiles, s_base + k256 + 1, lane, bo4);
        } else if (next_rg < n_row_tiles) {
          glimmer_tma::ptx::ld_ef_256b_v8(
              q_tiles + static_cast<size_t>(next_rg * n_k128) * 1024ull + (lane << 5), nq0, nq1);
          next_sfa = glimmer_tma::ptx::load_scale_tile_ef<P6>(s_tiles, next_rg * n_k256, lane, bo4);
        }

        if (has_1) {
          glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q2.x, q2.y,
              static_cast<uint8_t>(s2_r0),       static_cast<uint8_t>(s2_r8),
              static_cast<uint8_t>(s2_r0 >> 8),  static_cast<uint8_t>(s2_r8 >> 8),
              s_b[st], 4, lane, grp, t4);
          glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q2.z, q2.w,
              static_cast<uint8_t>(s2_r0 >> 16), static_cast<uint8_t>(s2_r8 >> 16),
              static_cast<uint8_t>(s2_r0 >> 24), static_cast<uint8_t>(s2_r8 >> 24),
              s_b[st], 5, lane, grp, t4);
          glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q3.x, q3.y,
              static_cast<uint8_t>(s3_r0),       static_cast<uint8_t>(s3_r8),
              static_cast<uint8_t>(s3_r0 >> 8),  static_cast<uint8_t>(s3_r8 >> 8),
              s_b[st], 6, lane, grp, t4);
          glimmer_tc::detail::w4a16_mma_k32_step<NT>(acc, q3.z, q3.w,
              static_cast<uint8_t>(s3_r0 >> 16), static_cast<uint8_t>(s3_r8 >> 16),
              static_cast<uint8_t>(s3_r0 >> 24), static_cast<uint8_t>(s3_r8 >> 24),
              s_b[st], 7, lane, grp, t4);
        }
        q0 = nq0; q1 = nq1; sfa_lane = next_sfa;
      }
      cur_st ^= 1;
      if (has_next_k) __syncthreads();
    }

    if (rg_valid) {
      const int r0 = rg * 16 + grp;
      const int r8 = r0 + 8;
      const float ws0 = (r0 < N) ? (seg_s2.get(r0) * out_scale) : 0.0f;
      const float ws8 = (r8 < N) ? (seg_s2.get(r8) * out_scale) : 0.0f;
#pragma unroll
      for (int t = 0; t < NT; ++t) {
        const int tok0 = (t << 3) + (t4 << 1);
        const int tok1 = tok0 + 1;
        if (r0 < N) {
          if (tok0 < rem) qkvg_out[static_cast<size_t>(m_base + tok0) * N + r0] = __float2bfloat16_rn(acc[t][0] * ws0);
          if (tok1 < rem) qkvg_out[static_cast<size_t>(m_base + tok1) * N + r0] = __float2bfloat16_rn(acc[t][1] * ws0);
        }
        if (r8 < N) {
          if (tok0 < rem) qkvg_out[static_cast<size_t>(m_base + tok0) * N + r8] = __float2bfloat16_rn(acc[t][2] * ws8);
          if (tok1 < rem) qkvg_out[static_cast<size_t>(m_base + tok1) * N + r8] = __float2bfloat16_rn(acc[t][3] * ws8);
        }
      }
    }
    __syncthreads();
  };

  // Phase 1: [Q, K, V] tiles FIRST (0..phase1_end-1)
  bool pref = (ng_init < phase1_end);
  for (int ng = ng_init; ng < phase1_end; ng += static_cast<int>(gridDim.x)) {
    const int n_next = ng + static_cast<int>(gridDim.x);
    const int next_target = (n_next < phase1_end)
                                ? n_next
                                : ((phase1_end + ng_init < n_total_n64) ? (phase1_end + ng_init) : -1);
    run_tile_mb(ng, next_target, pref);
    pref = true;
  }

  // Early PDL Trigger before Phase 2 AttnGate emission!
  if constexpr (USE_PDL) ptx::pdl_launch_dependents();

  // Phase 2: AttnGate tiles SECOND (phase1_end..n_total_n64-1)
  for (int ng = phase1_end + ng_init; ng < n_total_n64; ng += static_cast<int>(gridDim.x)) {
    const int n_next = ng + static_cast<int>(gridDim.x);
    run_tile_mb(ng, (n_next < n_total_n64) ? n_next : -1, pref);
    pref = true;
  }
}

// Stage 1b: PDL QK-Norm + NeoX RoPE/NoPE + Hybrid KV Store
//   Computes FP64 RoPE cos/sin + slot/block coordinates BEFORE `pdl_wait()` so
//   SFU/FP64 RoPE latency is completely hidden behind QKVGate's AttnGate tail!
template <bool IS_GLOBAL, bool GLOBAL_IS_NVFP4, bool USE_PDL>
__global__ __launch_bounds__(64, 8)
void k_pdl_qknorm_rope_kvstore(
    const __nv_bfloat16* __restrict__ qkvg_in,
    __nv_bfloat16* __restrict__ q_out,
    glimmer_attn::BF16Block16KV* __restrict__ swa_base,
    uint8_t* __restrict__ global_base_bytes,
    glimmer_attn::BF16TokenKV* __restrict__ swa_stage_opt,
    const int32_t* __restrict__ d_pos0,
    int32_t pos0_host,
    int32_t M,
    float rope_theta,
    float eps) {
  const int32_t t   = blockIdx.x;
  const int32_t by  = blockIdx.y;
  const int32_t tid = threadIdx.x;  // 0..63
  if (t >= M) return;

  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t d0   = tid;
  const int32_t d1   = tid + 64;

  __shared__ float s_w[2];

  // Wait for PDL predecessor BEFORE any dereference of device-side *d_pos0 (eliminates RAW race
  // when a CUDA-graph step-advance kernel updates *d_pos0!). When d_pos0 == nullptr (immutable
  // host scalar pos0_host), FP64 RoPE cos/sin still overlaps Stage 1 Phase-2 AttnGate before wait!
  int32_t pos = pos0_host + t;
  float c_rope = 1.0f, s_rope = 0.0f;
  if (d_pos0 == nullptr) {
    if constexpr (!IS_GLOBAL) {
      glimmer_attn::compute_rope_cos_sin_f64(pos, tid, rope_theta, c_rope, s_rope);
    }
    if constexpr (USE_PDL) ptx::pdl_wait();
  } else {
    if constexpr (USE_PDL) ptx::pdl_wait();
    pos = *d_pos0 + t;
    if constexpr (!IS_GLOBAL) {
      glimmer_attn::compute_rope_cos_sin_f64(pos, tid, rope_theta, c_rope, s_rope);
    }
  }

  if (by < kHq) {
    const __nv_bfloat16* src = qkvg_in + static_cast<int64_t>(t) * kQkvGateDim + by * kHd;
    __nv_bfloat16* dst       = q_out + (static_cast<int64_t>(t) * kHq + by) * kHd;
    const float x0 = glimmer_attn::bf16_to_f32(__ldg(src + d0));
    const float x1 = glimmer_attn::bf16_to_f32(__ldg(src + d1));
    const float sq = glimmer_attn::warp_reduce_sum(x0 * x0 + x1 * x1);
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    const float inv = rsqrtf((s_w[0] + s_w[1]) * (1.0f / static_cast<float>(kHd)) + eps);
    const float q0  = x0 * inv;
    const float q1  = x1 * inv;
    if constexpr (!IS_GLOBAL) {
      dst[d0] = glimmer_attn::f32_to_bf16(q0 * c_rope - q1 * s_rope);
      dst[d1] = glimmer_attn::f32_to_bf16(q1 * c_rope + q0 * s_rope);
    } else {
      dst[d0] = glimmer_attn::f32_to_bf16(q0);
      dst[d1] = glimmer_attn::f32_to_bf16(q1);
    }
  } else {
    const int32_t h_kv = by - kHq;
    const __nv_bfloat16* k_src = qkvg_in + static_cast<int64_t>(t) * kQkvGateDim + kQDim + h_kv * kHd;
    const __nv_bfloat16* v_src = qkvg_in + static_cast<int64_t>(t) * kQkvGateDim + kQDim + kKvDim + h_kv * kHd;

    const float kx0 = glimmer_attn::bf16_to_f32(__ldg(k_src + d0));
    const float kx1 = glimmer_attn::bf16_to_f32(__ldg(k_src + d1));
    const __nv_bfloat16 vb0 = __ldg(v_src + d0);
    const __nv_bfloat16 vb1 = __ldg(v_src + d1);

    const float ksq = glimmer_attn::warp_reduce_sum(kx0 * kx0 + kx1 * kx1);
    if (lane == 0) s_w[warp] = ksq;
    __syncthreads();
    const float kinv = rsqrtf((s_w[0] + s_w[1]) * (1.0f / static_cast<float>(kHd)) + eps);
    const float k0   = kx0 * kinv;
    const float k1   = kx1 * kinv;

    if constexpr (!IS_GLOBAL) {
      const __nv_bfloat16 kb0 = glimmer_attn::f32_to_bf16(k0 * c_rope - k1 * s_rope);
      const __nv_bfloat16 kb1 = glimmer_attn::f32_to_bf16(k1 * c_rope + k0 * s_rope);
      if (swa_stage_opt != nullptr) {
        swa_stage_opt[t].k[h_kv][d0] = kb0;
        swa_stage_opt[t].k[h_kv][d1] = kb1;
        swa_stage_opt[t].v[h_kv][d0] = vb0;
        swa_stage_opt[t].v[h_kv][d1] = vb1;
      } else {
        const int32_t blk = (pos >> 4) & glimmer_attn::kSwaBlockMask;
        const int32_t tr  = pos & 15;
        swa_base[blk].head[h_kv].k[tr][d0] = kb0;
        swa_base[blk].head[h_kv].k[tr][d1] = kb1;
        swa_base[blk].head[h_kv].v[tr][d0] = vb0;
        swa_base[blk].head[h_kv].v[tr][d1] = vb1;
      }
    } else if constexpr (!GLOBAL_IS_NVFP4) {
      glimmer_attn::BF16Block16KV* g_blks = reinterpret_cast<glimmer_attn::BF16Block16KV*>(global_base_bytes);
      const int32_t blk = pos >> 4;
      const int32_t tr  = pos & 15;
      g_blks[blk].head[h_kv].k[tr][d0] = glimmer_attn::f32_to_bf16(k0);
      g_blks[blk].head[h_kv].k[tr][d1] = glimmer_attn::f32_to_bf16(k1);
      g_blks[blk].head[h_kv].v[tr][d0] = vb0;
      g_blks[blk].head[h_kv].v[tr][d1] = vb1;
    } else {
      // Global NoPE NVFP4_UNIT block-16 quantization (exact Wave 4 QAT recipe!)
      __shared__ float s_kv_f[2][kHd];
      s_kv_f[0][d0] = glimmer_attn::bf16_to_f32(glimmer_attn::f32_to_bf16(k0));
      s_kv_f[0][d1] = glimmer_attn::bf16_to_f32(glimmer_attn::f32_to_bf16(k1));
      s_kv_f[1][d0] = glimmer_attn::bf16_to_f32(vb0);
      s_kv_f[1][d1] = glimmer_attn::bf16_to_f32(vb1);
      __syncthreads();
      if (tid < 16) {
        const int32_t is_v   = tid >> 3;
        const int32_t blk16  = tid & 7;
        float v16[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) v16[i] = s_kv_f[is_v][blk16 * 16 + i];
        uint2 q_out;
        uint8_t sc_out;
        glimmer_attn::quant_block16_nvfp4<false>(v16, 1.0f, q_out, sc_out);
        glimmer_attn::NVFP4Block16KV* g_blks =
            reinterpret_cast<glimmer_attn::NVFP4Block16KV*>(global_base_bytes);
        const int32_t blk = pos >> 4;
        const int32_t tr  = pos & 15;
        auto& ht = g_blks[blk].head[h_kv];
        if (!is_v) {
          *reinterpret_cast<uint2*>(&ht.k_q[tr][blk16 * 8]) = q_out;
          ht.k_sc[tr][blk16] = sc_out;
        } else {
          *reinterpret_cast<uint2*>(&ht.v_q[tr][blk16 * 8]) = q_out;
          ht.v_sc[tr][blk16] = sc_out;
        }
      }
    }
  }

  if constexpr (USE_PDL) ptx::pdl_launch_dependents();
}

// Stage 1b (SWA Shared-RoPE variant for sm_120a RTX 5090):
//   Computes FP64 RoPE cos/sin ONCE per frequency pair (tid < 64) in SMEM instead
//   of 34 redundant calls across 34 head CTAs (34x fewer FP64 sincosf ops, 0 ULP).
//   grid = (M, 1), block = (1024) = 16 head-groups x 64 threads; SMEM = 896 B.
template <bool USE_PDL>
__global__ __launch_bounds__(1024, 1)
void k_pdl_qknorm_rope_kvstore_srope(
    const __nv_bfloat16* __restrict__ qkvg_in,
    __nv_bfloat16* __restrict__ q_out,
    glimmer_attn::BF16Block16KV* __restrict__ swa_base,
    glimmer_attn::BF16TokenKV* __restrict__ swa_stage_opt,
    const int32_t* __restrict__ d_pos0,
    int32_t pos0_host,
    int32_t M,
    float rope_theta,
    float eps) {
  static_assert(kHq == 32 && kHkv == 2, "srope kernel expects 32 Q + 2 KV heads");
  const int32_t t   = blockIdx.x;
  const int32_t tid = threadIdx.x;  // 0..1023
  if (t >= M) return;

  const int32_t hs   = tid >> 6;        // 0..15 head slot
  const int32_t lt   = tid & 63;        // 0..63 pair index
  const int32_t lw   = lt >> 5;         // 0..1 warp inside 64-thr head group
  const int32_t ll   = lt & 31;         // 0..31 lane inside warp
  const int32_t d0   = lt;
  const int32_t d1   = lt + 64;

  __shared__ float s_cos[64];
  __shared__ float s_sin[64];
  __shared__ float s_w[3][16][2];

  int32_t pos = pos0_host + t;
  if (d_pos0 == nullptr) {
    if (tid < 64) {
      float c = 1.0f, s = 0.0f;
      glimmer_attn::compute_rope_cos_sin_f64(pos, tid, rope_theta, c, s);
      s_cos[tid] = c;
      s_sin[tid] = s;
    }
    if constexpr (USE_PDL) ptx::pdl_wait();
  } else {
    if constexpr (USE_PDL) ptx::pdl_wait();
    pos = *d_pos0 + t;
    if (tid < 64) {
      float c = 1.0f, s = 0.0f;
      glimmer_attn::compute_rope_cos_sin_f64(pos, tid, rope_theta, c, s);
      s_cos[tid] = c;
      s_sin[tid] = s;
    }
  }
  __syncthreads();

  const float c_rope = s_cos[lt];
  const float s_rope = s_sin[lt];

  // Pass 0 & 1: Q heads 0..15 and 16..31 (exact 0 ULP match with k_pdl_qknorm_rope_kvstore)
  #pragma unroll
  for (int32_t pass = 0; pass < 2; ++pass) {
    const int32_t by = pass * 16 + hs;
    const __nv_bfloat16* src = qkvg_in + static_cast<int64_t>(t) * kQkvGateDim + by * kHd;
    __nv_bfloat16* dst       = q_out + (static_cast<int64_t>(t) * kHq + by) * kHd;
    const float x0 = glimmer_attn::bf16_to_f32(__ldg(src + d0));
    const float x1 = glimmer_attn::bf16_to_f32(__ldg(src + d1));
    const float sq = glimmer_attn::warp_reduce_sum(x0 * x0 + x1 * x1);
    if (ll == 0) s_w[pass][hs][lw] = sq;
    __syncthreads();
    const float inv = rsqrtf((s_w[pass][hs][0] + s_w[pass][hs][1]) * (1.0f / static_cast<float>(kHd)) + eps);
    const float q0  = x0 * inv;
    const float q1  = x1 * inv;
    dst[d0] = glimmer_attn::f32_to_bf16(q0 * c_rope - q1 * s_rope);
    dst[d1] = glimmer_attn::f32_to_bf16(q1 * c_rope + q0 * s_rope);
  }

  // Pass 2: KV heads 0..1 (unconditional __syncthreads avoids barrier divergence)
  float kx0 = 0.0f, kx1 = 0.0f;
  __nv_bfloat16 vb0{}, vb1{};
  const bool kv_active = (hs < kHkv);
  if (kv_active) {
    const __nv_bfloat16* k_src = qkvg_in + static_cast<int64_t>(t) * kQkvGateDim + kQDim + hs * kHd;
    const __nv_bfloat16* v_src = qkvg_in + static_cast<int64_t>(t) * kQkvGateDim + kQDim + kKvDim + hs * kHd;
    kx0 = glimmer_attn::bf16_to_f32(__ldg(k_src + d0));
    kx1 = glimmer_attn::bf16_to_f32(__ldg(k_src + d1));
    vb0 = __ldg(v_src + d0);
    vb1 = __ldg(v_src + d1);
  }
  const float ksq = glimmer_attn::warp_reduce_sum(kx0 * kx0 + kx1 * kx1);
  if (ll == 0) s_w[2][hs][lw] = ksq;
  __syncthreads();
  if (kv_active) {
    const float kinv = rsqrtf((s_w[2][hs][0] + s_w[2][hs][1]) * (1.0f / static_cast<float>(kHd)) + eps);
    const float k0   = kx0 * kinv;
    const float k1   = kx1 * kinv;
    const __nv_bfloat16 kb0 = glimmer_attn::f32_to_bf16(k0 * c_rope - k1 * s_rope);
    const __nv_bfloat16 kb1 = glimmer_attn::f32_to_bf16(k1 * c_rope + k0 * s_rope);
    if (swa_stage_opt != nullptr) {
      swa_stage_opt[t].k[hs][d0] = kb0;
      swa_stage_opt[t].k[hs][d1] = kb1;
      swa_stage_opt[t].v[hs][d0] = vb0;
      swa_stage_opt[t].v[hs][d1] = vb1;
    } else {
      const int32_t blk = (pos >> 4) & glimmer_attn::kSwaBlockMask;
      const int32_t tr  = pos & 15;
      swa_base[blk].head[hs].k[tr][d0] = kb0;
      swa_base[blk].head[hs].k[tr][d1] = kb1;
      swa_base[blk].head[hs].v[tr][d0] = vb0;
      swa_base[blk].head[hs].v[tr][d1] = vb1;
    }
  }

  if constexpr (USE_PDL) ptx::pdl_launch_dependents();
}

