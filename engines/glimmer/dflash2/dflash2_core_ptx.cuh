// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/glimmer/strata_glimmer_dflash2.cuh (inside namespace glimmer).

using GlimmerNvfp4PlanarP6 = glimmer_tc::Nvfp4Matrix;

// =============================================================================
// Constants & Configuration
// =============================================================================
static constexpr int32_t kGlimmerHiddenSize       = 6656;
static constexpr int32_t kGlimmerIntermediateSize = 19968;
static constexpr int32_t kGlimmerNumLayers        = 5;
static constexpr int32_t kGlimmerNumHeads         = 32;
static constexpr int32_t kGlimmerNumKvHeads       = 8;
static constexpr int32_t kGlimmerHeadDim          = 128;
static constexpr int32_t kGlimmerVocabSize        = 202048;
static constexpr int32_t kGlimmerSlidingWindow    = 2048;
static constexpr int32_t kGlimmerBlockSize        = 16;
static constexpr int32_t kGlimmerDraftK           = 15;
static constexpr int32_t kGlimmerMaskTokenId      = 201818;
static constexpr int32_t kGlimmerNumExtract       = 5;
static constexpr int32_t kGlimmerConvTaps         = 2;
static constexpr int32_t kGlimmerConvGroupSize    = 16;
static constexpr int32_t kGlimmerConvNumGroups    = kGlimmerHiddenSize / kGlimmerConvGroupSize;  // 416
static constexpr int32_t kGlimmerConvProjRows     = 2 * kGlimmerConvTaps * kGlimmerConvNumGroups; // 1664
static constexpr int32_t kGlimmerSelectorRank     = 256;
static constexpr int32_t kGlimmerSelectorTopK     = 16;
static constexpr int32_t kGlimmerMaxBatchSlots    = 64;
static constexpr int32_t kGlimmerMaxAttnSplits    = 8;
static constexpr int32_t kGlimmerStage1CTAs       = 64;
static constexpr int32_t kGlimmerStage1TopK       = 16;
static constexpr int32_t kGlimmerW2FusedCTAs      = 144; // Default 3 waves on 48-SM GB10
static constexpr int32_t kGlimmerW2MaxFusedCTAs   = 680; // Dynamic cap for RTX 5090 (4 * 170 SMs!)
static constexpr int32_t kGlimmerDcMaxSplitK      = 8;   // Wave 10.5 deterministic Split-K cap for >=100-SM GPUs
static constexpr int32_t kGlimmerDcSkMaxM         = 64;
static constexpr int32_t kGlimmerDcSkMaxN         = kGlimmerHiddenSize; // 6656 (>= QKV 6144, O/Down/FC 6656, KV 2048, Conv 1664, Sel 256)
static constexpr int32_t kGlimmerMaxRescoreK      = 64;
static constexpr int32_t kGlimmerEos0             = 200001;
static constexpr int32_t kGlimmerEos1             = 200008;
// Wave 9 Track 14: Calibrate 5.10x raw unscaled lm_head logits (1 / 0.196116) for Tree-16 softmax/Viterbi/SAM
static constexpr float   kGlimmerDefaultTreeLogitTemp = 3.2f;

enum class GemmMode : int32_t {
  W4A4_NVFP4_TC = 0,  // Native Blackwell m16n8k64 NVFP4 Tensor Core (peak speed)
  W4A16_FP16_TC = 1,  // Native FP16 m16n8k16 Tensor Core (exact W4A16, 0 act quant error)
};

enum class ConvProjMode : int32_t {
  BF16_TC  = 0,  // Exact BF16 m16n8k16 Tensor Core (checkpoint native)
  NVFP4_TC = 1,  // Load-time NVFP4 quantized conv_proj (PTQ ablation)
  BF12_TC  = 2,  // Lossless 12.25-bpw BF12 Tensor Core (0 bit loss, 23.4% smaller, recommended!)
};

enum class EmbedFormat : int32_t {
  NVFP4_PLANAR = 0,  // Target checkpoint native: q [V, H/2] U8 + sc [V, H/16] E4M3 + scalar s2
  BF16         = 1,  // Raw BF16 [V, H]
  FP16         = 2,  // Raw FP16 [V, H]
  FP32         = 3,  // Raw FP32 [V, H]
};

enum class LMHeadFormat : int32_t {
  NVFP4_PLANAR = 0,  // Full 202,048 target NVFP4 lm_head: q [V, H/2] + sc [V, H/16] + s2
  W2_SHORTLIST = 1,  // Frequency-sorted 64K/96K W2/Q2 shortlist (< 0.8 ms!) + vmap
  BF16         = 2,  // Dense BF16 [V, H]
  FRSPEC_NVFP4 = 3,  // 0-KL Kernel A: 32K static + <=1024 dynamic prompt NVFP4 shortlist (6.17x less traffic)
};

struct GlimmerDFlash2Config {
  int32_t hidden_size       = kGlimmerHiddenSize;
  int32_t intermediate_size = kGlimmerIntermediateSize;
  int32_t num_layers        = kGlimmerNumLayers;
  int32_t num_heads         = kGlimmerNumHeads;
  int32_t num_kv_heads      = kGlimmerNumKvHeads;
  int32_t head_dim          = kGlimmerHeadDim;
  int32_t vocab_size        = kGlimmerVocabSize;
  int32_t sliding_window    = kGlimmerSlidingWindow;
  int32_t block_size        = kGlimmerBlockSize;
  int32_t mask_token_id     = kGlimmerMaskTokenId;
  int32_t conv_kernel_size  = kGlimmerConvTaps;
  int32_t conv_group_size   = kGlimmerConvGroupSize;
  int32_t selector_rank     = kGlimmerSelectorRank;
  int32_t selector_top_k    = kGlimmerSelectorTopK;
  int32_t num_extract       = kGlimmerNumExtract;
  int32_t target_layer_ids[8] = {1, 13, 25, 37, 49, -1, -1, -1};
  float   rms_norm_eps      = 1e-5f;
  float   rope_theta        = 500000.0f;
  float   final_logit_softcapping = 0.0f;  // 0.0 = disabled (matches draft config.json)
  float   output_multiplier = 1.0f;
  bool    is_causal         = false;
  GemmMode     gemm_mode    = GemmMode::W4A4_NVFP4_TC;
  ConvProjMode conv_mode    = ConvProjMode::BF16_TC;   // Wave 4: lossless native BF16 TC default (BF12 opt-in)
  int32_t      bf12_exact_fp32_order = -1;     // -1: auto (fast 208-CTA n8_sk4 for both W4A16 & W4A4-TMA), 0: sk4, 1: exact n16
  float        tree_logit_temp = kGlimmerDefaultTreeLogitTemp; // Calibrated softmax temp (>= 1.0f) for Tree-16 branching/Viterbi/SAM
};

// Planar NVFP4 weight matrix (exact safetensors layout: ZERO repacking, ZERO row padding!)
struct GlimmerNVFP4Matrix {
  uint8_t* q    = nullptr;  // [rows, cols/2] E2M1 packed nibbles (low nib = even col)
  uint8_t* sc   = nullptr;  // [rows, cols/16] UE4M3 block-16 scales
  float    s2   = 1.0f;     // tensor-wide FP32 weight_scale_2
  int32_t  rows = 0;
  int32_t  cols = 0;
};

struct GlimmerBF16Matrix {
  uint16_t* w    = nullptr; // [rows, cols] BF16
  int32_t   rows = 0;
  int32_t   cols = 0;
};

// Dynamic NVFP4 activation scratch (aligned for m16n8k64)
struct GlimmerNVFP4Act {
  uint8_t* q    = nullptr;  // [M, cols/2]
  uint8_t* sc   = nullptr;  // [M, cols/16]
  float*   s2   = nullptr;  // [M] per-row global scale_2
  int32_t  cols = 0;
};

// External target embed_tokens descriptor (CRITICAL: MUST BE RAW UN-NORMED!)
struct GlimmerExternalEmbed {
  EmbedFormat    format = EmbedFormat::NVFP4_PLANAR;
  const uint8_t* nv_q   = nullptr;  // [vocab_size, hidden/2] U8 (for NVFP4_PLANAR)
  const uint8_t* nv_sc  = nullptr;  // [vocab_size, hidden/16] E4M3 (for NVFP4_PLANAR)
  float          nv_s2  = 1.0f;     // scalar weight_scale_2
  const void*    dense  = nullptr;  // [vocab_size, hidden] BF16/FP16/FP32
  int32_t        vocab_size = kGlimmerVocabSize;
  int32_t        hidden_size = kGlimmerHiddenSize;
};

// W2/Q2 Frequency-Sorted Vocab Shortlist LM-Head (2.25 bpw: 64K = 122.7 MB, 96K = 184.0 MB)
struct GlimmerW2LMHead {
  uint8_t*       q           = nullptr; // [vocab_short, cols/4] 4x2-bit codes/byte
  __half2*       sz          = nullptr; // [vocab_short, cols/128] (.x=scale, .y=zero)
  int32_t*       vmap        = nullptr; // [vocab_short] -> full [0..202047] token IDs (nullptr = identity)
  int32_t        vocab_short = 0;       // e.g. 65536 (64K) or 98304 (96K), multiple of 64
  int32_t        cols        = kGlimmerHiddenSize;
};

// External LM-Head descriptor (supports full 202,048 NVFP4, W2-202K/96K/64K + Rescore-64, or BF16)
struct GlimmerExternalLMHead {
  LMHeadFormat    format       = LMHeadFormat::NVFP4_PLANAR;
  // For NVFP4_PLANAR (also used as exact rescore head when format == W2_SHORTLIST!)
  const uint8_t*  nv_q         = nullptr; // [vocab_size, hidden/2]
  const uint8_t*  nv_sc        = nullptr; // [vocab_size, hidden/16]
  float           nv_s2        = 1.0f;
  int32_t         full_vocab   = kGlimmerVocabSize;
  // Optional Wave 4 zero-copy Planar-P6 LM-head rescore/GEMM pointer (saves 721.4 MiB VRAM!)
  const GlimmerNvfp4PlanarP6* nv_p6 = nullptr;
  // For W2_SHORTLIST (supports full 202,048 with vmap == nullptr OR frequency-sorted 64K/96K)
  GlimmerW2LMHead w2{};
  int32_t         rescore_k    = 64;      // Wave 4: default Rescore-64 (95.8% exact 202K agreement!)
  // For BF16
  const uint16_t* bf16_w       = nullptr;
  int32_t         bf16_vocab   = 0;
  // Optional remap when full/BF16 head is itself a shortlist
  const int32_t*  vmap         = nullptr;
  // For FRSPEC_NVFP4 (0-KL Kernel A: 32K + <=1024 dynamic prompt NVFP4 shortlist, 0.000000 KL)
  glimmer_lmhead_0kl::FrSpecShortlist* frspec = nullptr;
};

// =============================================================================
// Low-Level Blackwell sm_121a PTX & Conversion Primitives
// =============================================================================
namespace df2_detail {

__device__ __forceinline__ float bf16_u16_to_f32(uint16_t b) noexcept {
  return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_u16(float f) noexcept {
  __nv_bfloat16 b = __float2bfloat16_rn(f);
  return *reinterpret_cast<const uint16_t*>(&b);
}

__device__ __forceinline__ uint8_t f32_to_ue4m3(float v) noexcept {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  return static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
#else
  if (!(v > 0.0f)) return 0u;
  if (v >= 448.0f) return 0x7Eu;
  if (v < 0.015625f) {
    int m = __float2int_rn(v * 512.0f);
    return static_cast<uint8_t>(m < 0 ? 0 : (m > 7 ? 7 : m));
  }
  uint32_t bits = __float_as_uint(v);
  int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127 + 7;
  uint32_t m3 = (((bits >> 19) & 0xFu) + 1u) >> 1;
  if (m3 >= 8u) { m3 = 0u; exp += 1; }
  if (exp <= 0) return 0u;
  if (exp >= 15) return 0x7Eu;
  return static_cast<uint8_t>((exp << 3) | (m3 & 7u));
#endif
}

__device__ __forceinline__ float ue4m3_to_f32(uint8_t b) noexcept {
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
  const uint32_t s = (b >> 7) & 1u;
  const int e = (b >> 3) & 0x0F;
  const int m = b & 0x07;
  if (e == 15 && m == 7) return 0.0f;
  const float v = (e == 0) ? ldexpf(static_cast<float>(m), -9)
                           : ldexpf(1.0f + static_cast<float>(m) * 0.125f, e - 7);
  return s ? -v : v;
#endif
}

__device__ __forceinline__ __half ue4m3_to_half(uint8_t b) noexcept {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  return __half(__nv_cvt_fp8_to_halfraw(b, __NV_E4M3));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t u = static_cast<uint32_t>(b & 0x7Fu);
  const uint32_t raw = (u == 0x7Fu) ? 0u : (((static_cast<uint32_t>(b & 0x80u)) << 8) | (u << 7));
  uint32_t out_h2;
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(out_h2) : "r"(raw), "r"(0x5C005C00u));
  uint16_t h16 = static_cast<uint16_t>(out_h2 & 0xFFFFu);
  return *reinterpret_cast<const __half*>(&h16);
#else
  return __float2half_rn(ue4m3_to_f32(b));
#endif
}

__device__ __forceinline__ uint8_t f32x2_to_e2m1x2(float v0, float v1) noexcept {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  return static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(v0, v1), __NV_E2M1, cudaRoundNearest));
#else
  auto cvt1 = [](float v) -> uint8_t {
    uint8_t s = (v < 0.0f) ? 8u : 0u;
    float a = fabsf(v);
    uint8_t c = (a < 0.25f) ? 0u : (a < 0.75f) ? 1u : (a < 1.25f) ? 2u :
                (a < 1.75f) ? 3u : (a < 2.50f) ? 4u : (a < 3.50f) ? 5u :
                (a < 5.00f) ? 6u : 7u;
    return s | c;
  };
  return static_cast<uint8_t>(cvt1(v0) | (cvt1(v1) << 4));
#endif
}

__device__ __forceinline__ __half2 e2m1x2_to_h2(uint8_t byte) noexcept {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  return __half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(byte), __NV_E2M1));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  // Branchless LUT-free E2M1x2 -> FP16x2 via lop3.b32 + subnormal-preserving mul.rn.f16x2 (0 spills, bit-exact 0..255)
  const uint32_t b32 = static_cast<uint32_t>(byte);
  uint32_t t, raw, out_h2;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(t) : "r"(b32 << 12), "r"(0x000F0000u), "r"(b32 & 0x0Fu));
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(raw) : "r"(t << 12), "r"(0x80008000u), "r"((t << 9) & 0x0E000E00u));
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(out_h2) : "r"(raw), "r"(0x74007400u));
  return *reinterpret_cast<const __half2*>(&out_h2);
#else
  static constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  uint8_t n0 = byte & 0x0Fu, n1 = byte >> 4;
  float f0 = (n0 & 8u) ? -kMag[n0 & 7u] : kMag[n0 & 7u];
  float f1 = (n1 & 8u) ? -kMag[n1 & 7u] : kMag[n1 & 7u];
  return __floats2half2_rn(f0, f1);
#endif
}

__device__ __forceinline__ float2 e2m1x2_to_f2(uint8_t byte) noexcept {
  return __half22float2(e2m1x2_to_h2(byte));
}

__device__ __forceinline__ uint4 ldg_cs_u4(const void* p) noexcept {
  return glimmer_tc::detail::ld_global_ef_u4(p);
}

// 4-cycle 4x4 uint32 transpose across lanes t4 = (lane & 3) in 0..3:
// Input:  lane s holds {row_s[0], row_s[1], row_s[2], row_s[3]} (100% coalesced uint4!)
// Output: lane t holds {row_0[t], row_1[t], row_2[t], row_3[t]} (exact m16n8k64 b0/b1!)
__device__ __forceinline__ void transpose_u4_4x4(
    uint32_t& v0, uint32_t& v1, uint32_t& v2, uint32_t& v3, int t4) noexcept {
  const uint32_t p0 = __shfl_xor_sync(0xFFFFFFFFu, (t4 & 1) ? v0 : v1, 1);
  const uint32_t p1 = __shfl_xor_sync(0xFFFFFFFFu, (t4 & 1) ? v2 : v3, 1);
  if (t4 & 1) { v0 = p0; v2 = p1; } else { v1 = p0; v3 = p1; }
  const uint32_t q0 = __shfl_xor_sync(0xFFFFFFFFu, (t4 & 2) ? v0 : v2, 2);
  const uint32_t q1 = __shfl_xor_sync(0xFFFFFFFFu, (t4 & 2) ? v1 : v3, 2);
  if (t4 & 2) { v0 = q0; v1 = q1; } else { v2 = q0; v3 = q1; }
}

__device__ __forceinline__ uint32_t ldg_cs_u32(const void* p) noexcept {
  return glimmer_tc::detail::ld_global_ef_u32(p);
}

__device__ __forceinline__ uint64_t kv_evict_first_policy() noexcept {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  uint64_t pol = 0ull;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  return pol;
#else
  return 0ull;
#endif
}

__device__ __forceinline__ uint4 ld_kv_ef_u4(const void* p, uint64_t pol) noexcept {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  uint4 v;
  asm("ld.global.nc.L1::evict_first.L2::256B.L2::cache_hint.v4.b32 {%0,%1,%2,%3}, [%4], %5;"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(p), "l"(pol));
  return v;
#else
  (void)pol;
  return __ldg(reinterpret_cast<const uint4*>(p));
#endif
}

__device__ __forceinline__ float ld_kv_ef_f32(const float* p, uint64_t pol) noexcept {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  uint32_t bits;
  asm("ld.global.nc.L1::evict_first.L2::256B.L2::cache_hint.b32 %0, [%1], %2;"
      : "=r"(bits)
      : "l"(p), "l"(pol));
  return __uint_as_float(bits);
#else
  (void)pol;
  return __ldg(p);
#endif
}

// Exact FP64 range-reduced NeoX RoPE sin/cos (eliminates FP32 drift at 100K-1M context!)
// Matches strata_glimmer_attn_kv.cuh:1183-1185.
__device__ __forceinline__ void rope_sincos_f64(
    int32_t pos, float inv_f, float& sa, float& ca) noexcept {
  constexpr double kTwoPi    = 6.283185307179586476925286766559;
  constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
  double ang = static_cast<double>(pos) * static_cast<double>(inv_f);
  ang = fma(-rint(ang * kInvTwoPi), kTwoPi, ang);
  sincosf(static_cast<float>(ang), &sa, &ca);
}

// Context-adaptive DFlash-2 attention split count:
//   - pos <= 256: ALWAYS 1 split (direct-write out_f32, zero split-reduce traffic on short/cold prompts!)
//   - max_splits > 4 (>64-SM RTX 5090 170 SMs): 4 for 257..511, max_splits (8) for ctx_len >= 512!
//   - max_splits <= 4 (48-SM GB10): 2 for 257..768, 4 for > 768.
__host__ __device__ __forceinline__ constexpr int32_t adaptive_dflash_attn_splits(
    int32_t pos, int32_t max_splits = 4) noexcept {
  if (pos <= 256) return 1;
  if (max_splits > 4) {
    if (pos < 512) return 4;
    return max_splits;
  }
  if (pos <= 768) return 2;
  return 4;
}

using ::strata::ptx::cp_async_cg_16_l2;
using ::strata::ptx::cp_async_commit;
using ::strata::ptx::cp_async_wait;
using ::strata::ptx::mma_m16n8k64_nvfp4;
using ::strata::ptx::mma_m16n8k16_f16;
using ::strata::ptx::mma_m16n8k16_bf16;
__device__ __forceinline__ float warp_sum(float v) noexcept {
  return ::strata::dflash2_core::warp_allreduce_sum(v);
}
using ::strata::ptx::warp_max;

__device__ __forceinline__ float fast_silu(
    float x, int32_t is_neutr, const strata::FastSplineTables& tbl, float* ex, float* tl) noexcept {
  if (is_neutr) return strata::eval_silu(1, tbl, x, ex, tl);
  return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float fast_rsqrt(
    float x, int32_t is_neutr, const strata::FastSplineTables& tbl, float* ex, float* tl) noexcept {
  if (is_neutr) return strata::eval_rsqrt(1, tbl, x, ex, tl);
  return rsqrtf(x);
}

__device__ __forceinline__ float fast_exp_neg(
    float x, int32_t is_neutr, const strata::FastSplineTables& tbl, float* ex, float* tl) noexcept {
  if (is_neutr) return strata::eval_exp_neg(1, tbl, strata::TBL_EXP_ATTN, x, ex, tl);
  return __expf(x);
}

// Host JSON & Safetensors helpers (thin wrappers over engines/common/{fp_host_math,safetensors_json}.h)
static inline float bf16_u16_to_f32_host(uint16_t b) noexcept {
  return ::strata::fp_host::bf16_u16_to_f32_host(b);
}

struct STEntry {
  std::string          dtype;
  std::vector<int64_t> shape;
  uint64_t             off_beg = 0;
  uint64_t             off_end = 0;
};

static inline bool parse_safetensors_header(
    FILE* f, uint64_t& data_base, std::unordered_map<std::string, STEntry>& out) {
  out.clear();
  std::unordered_map<std::string, ::strata::safetensors_json::SafeTensorMeta> parsed;
  if (!::strata::safetensors_json::parse_safetensors_header_from_fp(
          f, parsed, {}, -1, &data_base, 64ULL << 20) ||
      parsed.empty()) {
    return false;
  }
  out.reserve(parsed.size());
  for (auto& kv : parsed) {
    STEntry e{};
    e.dtype   = std::move(kv.second.dtype);
    e.shape   = std::move(kv.second.shape);
    e.off_beg = kv.second.off_begin;
    e.off_end = kv.second.off_end;
    out.emplace(kv.first, std::move(e));
  }
  return true;
}

static inline bool read_json_int(const std::string& s, const std::string& key, int32_t& out) {
  return ::strata::safetensors_json::read_json_int(s, 0u, s.size(), key.c_str(), out);
}

static inline bool read_json_float(const std::string& s, const std::string& key, float& out) {
  return ::strata::safetensors_json::read_json_float(s, 0u, s.size(), key.c_str(), out);
}

}  // namespace df2_detail

