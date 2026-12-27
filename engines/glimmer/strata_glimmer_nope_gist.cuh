// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// strata_glimmer_nope_gist.cuh — Clean-Room NoPE-Stripped NVFP4 Gist-Well
//                                Fixed-Frame KV Compactor for Meta Muse Glimmer 1.5
//
// Strictly opt-in (`--kv-mode narmer-nope` on :8086 Superluminal / small-VRAM /
// 32x4M multi-tenant slots ONLY; default OFF, NEVER enabled on :8085 strict
// 0.0 KL Lossless).
//
// Key Architectural Properties:
//   1. Zero RoPE Overhead: Glimmer global attention layers are pure NoPE
//      (rotary_dim = 0), eliminating inv_rope and re_rope completely.
//   2. Direct NVFP4 (E2M1 + per-16 UE4M3FN) Fixed-Frame KV Storage:
//      Bit-exact compatible with `strata_glimmer_attn_kv.cuh` unit-scale NVFP4.
//      - Canonical Muse Glimmer 1.5 default (`glimmer_config.h`: 13 global layers
//        x 2 KV heads = 26 heads, head_dim = 128): 144 B/tok/head
//          * Full 2048 frame = 7.67 MB (7.31 MiB) KV (+ 0.43 MB meta = 8.09 MB)
//          * 384-well gist band = 1.44 MB (1.37 MiB) across 64K..4M+ context
//          * 32x4M multi-tenant slots = 259 MB total global KV!
//      - Wide 48-head stress / 1-to-1 GB10 SM preset (12L x 4H = 48 heads,
//        head_dim = 256): 288 B/tok/head
//          * Full 2048 frame = 28.31 MB (27.00 MiB) KV (+ 0.79 MB meta = 29.10 MB)
//          * 384-well gist band = 5.31 MB (5.06 MiB) across 64K..4M+ context
//   3. Single-Launch Persistent-CTA Wave Compactor (`k_glimmer_nope_gist_compact_nvfp4`):
//      - Grid dim3(num_heads), blockDim = 256 (8 warps), 0B stack/local spills.
//      - Single-load SMEM 64x128 FP16 Tensor Core (mma.m16n8k16, bit-exact for
//        NVFP4) initialization into L2-resident symmetric FP16 squared-distance
//        table D2[N][N] (13.0 MiB for Glimmer 1.5, 24.0 MiB for 48-head wide ->
//        100% L2-resident on GB10's 24 MiB L2!).
//      - Exact O(N) Lance-Williams Ward merging with fused 2-barrier merge loop
//        and 16-half-warp parallel uint4 lazy stale-row rescanning + exact FP32
//        K/V centroid accumulation & in-warp NVFP4 RNE requantization.
//      - Optional Cosine mode uses exact FP32 Gram matrix S[N][N] with version-
//        stamped zero-strided-write updates.
//      - Untouched gist wells and singleton bridge tokens are never requantized.
//   4. 1-Line Mass-Biased NVFP4 NoPE Decode Attention (`k_glimmer_nope_gist_attn_decode`):
//      - Online FP32 softmax incorporating `+ attn_bias[k_slot]` with 0B spills.
//   5. Cold Session Checkpoint (`GNG1`):
//      - Single contiguous GPU slab + ARMv8 hardware IEEE CRC32 (with portable
//        slice-by-8 fallback), magic "GNG1", tier_magic 0x4F524253, mandatory
//        non-zero expected_tier_hash, explicit allow_superluminal_8086=false
//        fail-closed gate, dual CRC32, and NaN/bounds validation (< 2 ms on GB10).
// =============================================================================
#pragma once
#ifndef STRATA_GLIMMER_NOPE_GIST_CUH
#define STRATA_GLIMMER_NOPE_GIST_CUH

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#if defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#endif
#include <cuda_fp4.h>
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
#endif
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__linux__) || defined(__unix__)
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#endif

namespace glimmer_nope_gist {

// =============================================================================
// 1. Constants & Opt-In Mode Contract
// =============================================================================

static constexpr float    kFp8E4M3Max       = 448.0f;
static constexpr float    kFp8E4M3MinSub    = 0.001953125f;  // 2^-9
static constexpr int32_t  kMaxFrameCap      = 4096;
static constexpr int32_t  kMaxMergePoolFast = 512;
static constexpr int32_t  kMaxMergePoolExt  = 1024;
static constexpr int32_t  kMaxNumHeads      = 1024;
static constexpr uint32_t kGng1Version      = 1u;
static constexpr uint32_t kGng1TierMagic    = 0x4F524253u;   // "ORBS" tier tag

// Canonical Muse Glimmer 1.5 global NoPE geometry (matches glimmer_config.h:36-41)
static constexpr int32_t  kGlimmer15GlobalLayers = 13;  // 52 / 4 (il % 4 == 3)
static constexpr int32_t  kGlimmer15KvHeads      = 2;   // 16:1 GQA (32 Q / 2 KV)
static constexpr int32_t  kGlimmer15HeadDim      = 128;

enum class KvCompactionMode : int32_t {
  DISABLED_LOSSLESS_8085 = 0,  // Default OFF: strict 0.0 KL Lossless (:8085)
  NARMER_NOPE_FP4_8086   = 1,  // Opt-in ONLY: --kv-mode narmer-nope (:8086)
};

// Fixed-frame 5-band partition:
//   [anchor] [gist_wells] [recalled] [bridge] [window]
// Defaults to canonical Muse Glimmer 1.5 global geometry (13L / 2 Hkv / 128D)
// with compaction strictly OFF by default.
struct NoPeGistFrameConfig {
  KvCompactionMode mode         = KvCompactionMode::DISABLED_LOSSLESS_8085;
  int32_t num_global_layers     = kGlimmer15GlobalLayers;  // 13
  int32_t num_kv_heads          = kGlimmer15KvHeads;       // 2
  int32_t head_dim              = kGlimmer15HeadDim;       // 128

  int32_t anchor_cap            = 64;
  int32_t gist_cap              = 384;
  int32_t recalled_cap          = 256;
  int32_t bridge_cap            = 128;
  int32_t window_cap            = 1216;

  float   mass_bias_alpha       = 1.0f;
  float   mass_bias_max         = 6.0f;
  bool    use_cosine_cost       = false;  // false = Ward L2 (L2-resident FP16 D2), true = cosine (FP32 S)

  __host__ __device__ __forceinline__ bool is_enabled() const {
    return mode == KvCompactionMode::NARMER_NOPE_FP4_8086;
  }

  __host__ __device__ __forceinline__ int32_t num_heads() const {
    return num_global_layers * num_kv_heads;
  }

  __host__ __device__ __forceinline__ int32_t frame_cap() const {
    return anchor_cap + gist_cap + recalled_cap + bridge_cap + window_cap;
  }

  __host__ __device__ __forceinline__ int32_t anchor_offset() const { return 0; }
  __host__ __device__ __forceinline__ int32_t gist_offset() const { return anchor_cap; }
  __host__ __device__ __forceinline__ int32_t recalled_offset() const {
    return anchor_cap + gist_cap;
  }
  __host__ __device__ __forceinline__ int32_t bridge_offset() const {
    return anchor_cap + gist_cap + recalled_cap;
  }
  __host__ __device__ __forceinline__ int32_t window_offset() const {
    return anchor_cap + gist_cap + recalled_cap + bridge_cap;
  }

  __host__ __device__ __forceinline__ int32_t q_row_bytes() const { return head_dim / 2; }
  __host__ __device__ __forceinline__ int32_t sc_row_bytes() const { return head_dim / 16; }
  __host__ __device__ __forceinline__ int32_t slot_kv_bytes() const {
    return 2 * (q_row_bytes() + sc_row_bytes());  // 144 B for D=128, 288 B for D=256
  }

  __host__ __forceinline__ size_t frame_kv_bytes() const {
    return static_cast<size_t>(num_heads()) *
           static_cast<size_t>(frame_cap()) *
           static_cast<size_t>(slot_kv_bytes());
  }

  __host__ __forceinline__ size_t gist_band_kv_bytes() const {
    return static_cast<size_t>(num_heads()) *
           static_cast<size_t>(gist_cap) *
           static_cast<size_t>(slot_kv_bytes());
  }

  __host__ __forceinline__ size_t frame_meta_bytes() const {
    return static_cast<size_t>(num_heads()) *
           static_cast<size_t>(frame_cap()) *
           2u * sizeof(float);
  }

  __host__ __forceinline__ size_t total_frame_bytes() const {
    return frame_kv_bytes() + frame_meta_bytes();
  }

  __host__ __forceinline__ bool validate_geometry() const {
    if (num_global_layers <= 0 || num_kv_heads <= 0) return false;
    const int64_t nh = static_cast<int64_t>(num_global_layers) * num_kv_heads;
    if (nh <= 0 || nh > kMaxNumHeads) return false;
    if (head_dim != 128 && head_dim != 256) return false;
    if (anchor_cap < 0 || gist_cap < 1 || recalled_cap < 0 ||
        bridge_cap < 1 || window_cap < 0) return false;
    const int64_t fc = static_cast<int64_t>(anchor_cap) + gist_cap +
                       recalled_cap + bridge_cap + window_cap;
    if (fc <= 0 || fc > kMaxFrameCap) return false;
    const int64_t pool = static_cast<int64_t>(gist_cap) + bridge_cap;
    if (pool > kMaxMergePoolExt) return false;
    if (!std::isfinite(mass_bias_alpha) || mass_bias_alpha < 0.0f) return false;
    if (!std::isfinite(mass_bias_max) || mass_bias_max < 0.0f) return false;
    return true;
  }

  __host__ __forceinline__ uint64_t compute_tier_hash() const {
    auto mix = [](uint64_t h, uint64_t v) -> uint64_t {
      h ^= v;
      h *= 1099511628211ULL;
      return h;
    };
    uint64_t h = 14695981039346656037ULL;
    h = mix(h, 0x474E47315F4E5634ULL);  // "GNG1_NV4"
    h = mix(h, static_cast<uint64_t>(kGng1TierMagic));
    h = mix(h, static_cast<uint64_t>(num_global_layers));
    h = mix(h, static_cast<uint64_t>(num_kv_heads));
    h = mix(h, static_cast<uint64_t>(head_dim));
    h = mix(h, static_cast<uint64_t>(anchor_cap));
    h = mix(h, static_cast<uint64_t>(gist_cap));
    h = mix(h, static_cast<uint64_t>(recalled_cap));
    h = mix(h, static_cast<uint64_t>(bridge_cap));
    h = mix(h, static_cast<uint64_t>(window_cap));
    h = mix(h, static_cast<uint64_t>(use_cosine_cost ? 1u : 0u));
    return (h == 0ULL) ? 1ULL : h;
  }

  // Canonical Muse Glimmer 1.5 global geometry (13 global layers x 2 KV heads x 128D)
  static NoPeGistFrameConfig make_glimmer15_26h_128d(bool enable_8086 = false) {
    NoPeGistFrameConfig c{};
    c.mode              = enable_8086 ? KvCompactionMode::NARMER_NOPE_FP4_8086
                                      : KvCompactionMode::DISABLED_LOSSLESS_8085;
    c.num_global_layers = kGlimmer15GlobalLayers;
    c.num_kv_heads      = kGlimmer15KvHeads;
    c.head_dim          = kGlimmer15HeadDim;
    c.anchor_cap        = 64;
    c.gist_cap          = 384;
    c.recalled_cap      = 256;
    c.bridge_cap        = 128;
    c.window_cap        = 1216;
    c.mass_bias_alpha   = 1.0f;
    c.mass_bias_max     = 6.0f;
    c.use_cosine_cost   = false;
    return c;
  }

  // Explicit 48-head wide NoPE stress / 1-to-1 GB10 48-SM preset (12L x 4H x 256D)
  static NoPeGistFrameConfig make_wide_48h_256d(bool enable_8086 = false) {
    NoPeGistFrameConfig c{};
    c.mode              = enable_8086 ? KvCompactionMode::NARMER_NOPE_FP4_8086
                                      : KvCompactionMode::DISABLED_LOSSLESS_8085;
    c.num_global_layers = 12;
    c.num_kv_heads      = 4;
    c.head_dim          = 256;
    c.anchor_cap        = 64;
    c.gist_cap          = 384;
    c.recalled_cap      = 256;
    c.bridge_cap        = 128;
    c.window_cap        = 1216;
    c.mass_bias_alpha   = 1.0f;
    c.mass_bias_max     = 6.0f;
    c.use_cosine_cost   = false;
    return c;
  }
};

// =============================================================================
// 2. Exact NVFP4 (E2M1 + UE4M3FN) Host & Device Primitives
//    Bit-exact match with `glimmer_attn::quant_block16_nvfp4<false>(v, 1.0f)`
//    and `glimmer_attn::dequant_block16_nvfp4_to_half2` in strata_glimmer_attn_kv.cuh.
// =============================================================================

__host__ __device__ __forceinline__ float e2m1_nib_to_f32(uint8_t nib) {
  static constexpr float kLut[16] = {
      0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
     -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
  return kLut[nib & 0x0Fu];
}

__host__ __device__ __forceinline__ float ue4m3_to_f32_scalar(uint8_t b) {
  const int e = (b >> 3) & 0x0F;
  const int m = b & 0x07;
  if (e == 15 && m == 7) return 0.0f;
  const float v = (e == 0) ? ldexpf(static_cast<float>(m), -9)
                           : ldexpf(1.0f + static_cast<float>(m) * 0.125f, e - 7);
  return (b & 0x80u) ? -v : v;
}

static inline uint8_t f32_to_ue4m3_rtne_host(float v) {
  if (!(v > 0.0f)) return 0u;
  if (v >= kFp8E4M3Max) return 0x7Eu;
  int lo = 0, hi = 126;
  while (lo + 1 < hi) {
    const int mid = (lo + hi) >> 1;
    if (ue4m3_to_f32_scalar(static_cast<uint8_t>(mid)) <= v) lo = mid;
    else hi = mid;
  }
  const float vlo = ue4m3_to_f32_scalar(static_cast<uint8_t>(lo));
  const float vhi = ue4m3_to_f32_scalar(static_cast<uint8_t>(hi));
  const float dlo = v - vlo;
  const float dhi = vhi - v;
  if (dlo < dhi) return static_cast<uint8_t>(lo);
  if (dhi < dlo) return static_cast<uint8_t>(hi);
  return static_cast<uint8_t>((lo & 1) == 0 ? lo : hi);
}

static inline uint8_t f32_to_e2m1_nib_rtne_host(float v) {
  const uint8_t s = std::signbit(v) ? 8u : 0u;
  const float a = fabsf(v);
  uint8_t c;
  if      (a <= 0.25f) c = 0u;
  else if (a <  0.75f) c = 1u;
  else if (a <= 1.25f) c = 2u;
  else if (a <  1.75f) c = 3u;
  else if (a <= 2.50f) c = 4u;
  else if (a <  3.50f) c = 5u;
  else if (a <= 5.00f) c = 6u;
  else                 c = 7u;
  return static_cast<uint8_t>(s | c);
}

static inline void quant_block16_nvfp4_host(
    const float v[16], uint8_t q_out[8], uint8_t& sc_out) {
  float am = 0.0f;
  for (int i = 0; i < 16; ++i) am = fmaxf(am, fabsf(v[i]));
  if (am == 0.0f) {
    std::memset(q_out, 0, 8);
    sc_out = 0u;
    return;
  }
  const float raw_sc = fminf(fmaxf(am / 6.0f, kFp8E4M3MinSub), kFp8E4M3Max);
  uint8_t sc8 = f32_to_ue4m3_rtne_host(raw_sc);
  if (sc8 == 0u) sc8 = 1u;
  const float scf = ue4m3_to_f32_scalar(sc8);
  const float inv = 1.0f / scf;
  for (int i = 0; i < 8; ++i) {
    const uint8_t n0 = f32_to_e2m1_nib_rtne_host(v[2 * i] * inv);
    const uint8_t n1 = f32_to_e2m1_nib_rtne_host(v[2 * i + 1] * inv);
    q_out[i] = static_cast<uint8_t>(n0 | (n1 << 4));
  }
  sc_out = sc8;
}

static inline void dequant_vec_nvfp4_host(
    const uint8_t* q, const uint8_t* sc, int32_t head_dim, float* out) {
  const int32_t n_blks = head_dim / 16;
  for (int32_t b = 0; b < n_blks; ++b) {
    const float scf = ue4m3_to_f32_scalar(sc[b]);
    const uint8_t* qb = q + b * 8;
    float* ob = out + b * 16;
    for (int i = 0; i < 8; ++i) {
      ob[2 * i]     = e2m1_nib_to_f32(qb[i] & 0x0Fu) * scf;
      ob[2 * i + 1] = e2m1_nib_to_f32((qb[i] >> 4) & 0x0Fu) * scf;
    }
  }
}

static inline void quant_vec_nvfp4_host(
    const float* in, int32_t head_dim, uint8_t* q, uint8_t* sc) {
  const int32_t n_blks = head_dim / 16;
  for (int32_t b = 0; b < n_blks; ++b) {
    quant_block16_nvfp4_host(in + b * 16, q + b * 8, sc[b]);
  }
}

__host__ __device__ __forceinline__ float compute_mass_bias(
    float mass, float alpha, float bias_max) {
  if (!(mass > 1.0f) || alpha <= 0.0f) return 0.0f;
  return fminf(alpha * logf(mass), bias_max);
}

__host__ __device__ __forceinline__ float compute_d2_inv_scale(float max_norm2) {
  const float bound = max_norm2 * 4.0f;
  if (bound <= 32768.0f) return 1.0f;
  float inv = 1.0f;
  float b = bound;
  while (b > 32768.0f) {
    b   *= 0.25f;
    inv *= 0.25f;
  }
  return inv;
}

// Device NVFP4 hardware PTX helpers
__device__ __forceinline__ uint8_t f32_to_ue4m3_rtne_dev(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  if (!(v > 0.0f)) return 0u;
  return static_cast<uint8_t>(
      __nv_cvt_float_to_fp8(fminf(v, kFp8E4M3Max), __NV_SATFINITE, __NV_E4M3));
#else
  if (!(v > 0.0f)) return 0u;
  if (v >= kFp8E4M3Max) return 0x7Eu;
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

__device__ __forceinline__ float ue4m3_to_f32_dev(uint8_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  return __half2float(__nv_cvt_fp8_to_halfraw(b, __NV_E4M3));
#else
  return ue4m3_to_f32_scalar(b);
#endif
}

__device__ __forceinline__ __half2 ue4m3x2_to_half2_dev(uint16_t packed_two_bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint32_t out_u32;
  asm("{cvt.rn.f16x2.e4m3x2 %0, %1;}\n" : "=r"(out_u32) : "h"(packed_two_bytes));
  __half2 res;
  memcpy(&res, &out_u32, sizeof(res));
  return res;
#else
  return __floats2half2_rn(
      ue4m3_to_f32_scalar(static_cast<uint8_t>(packed_two_bytes & 0xFFu)),
      ue4m3_to_f32_scalar(static_cast<uint8_t>((packed_two_bytes >> 8) & 0xFFu)));
#endif
}

__device__ __forceinline__ __half2 ue4m3_broadcast_half2_dev(uint8_t sc8) {
  const uint16_t dup = static_cast<uint16_t>(sc8) | (static_cast<uint16_t>(sc8) << 8);
  return ue4m3x2_to_half2_dev(dup);
}

__device__ __forceinline__ uint8_t f32x2_to_e2m1x2_dev(float v_lo, float v_hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__)) && \
    defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
  uint16_t storage;
  asm("{ .reg .b8 tmp;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 tmp, %2, %1;\n"
      "  mov.b16 %0, {tmp, 0}; }\n"
      : "=h"(storage)
      : "f"(v_lo), "f"(v_hi));
  return static_cast<uint8_t>(storage & 0xFFu);
#else
  auto nib = [](float v) -> uint8_t {
    const uint8_t s = signbit(v) ? 8u : 0u;
    const float a = fabsf(v);
    uint8_t c;
    if      (a <= 0.25f) c = 0u;
    else if (a <  0.75f) c = 1u;
    else if (a <= 1.25f) c = 2u;
    else if (a <  1.75f) c = 3u;
    else if (a <= 2.50f) c = 4u;
    else if (a <  3.50f) c = 5u;
    else if (a <= 5.00f) c = 6u;
    else                 c = 7u;
    return static_cast<uint8_t>(s | c);
  };
  return static_cast<uint8_t>(nib(v_lo) | (nib(v_hi) << 4));
#endif
}

__device__ __forceinline__ __half2 e2m1x2_to_half2_dev(uint8_t packed_byte) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__)) && \
    defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
  uint32_t h2_u32;
  const uint16_t tmp = static_cast<uint16_t>(packed_byte);
  asm("{ .reg .b8 b0, b1;\n"
      "  mov.b16 {b0, b1}, %1;\n"
      "  cvt.rn.f16x2.e2m1x2 %0, b0; }\n"
      : "=r"(h2_u32)
      : "h"(tmp));
  __half2 res;
  memcpy(&res, &h2_u32, sizeof(res));
  return res;
#else
  return __floats2half2_rn(
      e2m1_nib_to_f32(packed_byte & 0x0Fu),
      e2m1_nib_to_f32((packed_byte >> 4) & 0x0Fu));
#endif
}

__device__ __forceinline__ void dequant_block16_nvfp4_to_half2_dev(
    uint2 q_raw, __half2 sc_h2, __half2 out[8]) {
  out[0] = __hmul2(e2m1x2_to_half2_dev(static_cast<uint8_t>(q_raw.x)),        sc_h2);
  out[1] = __hmul2(e2m1x2_to_half2_dev(static_cast<uint8_t>(q_raw.x >> 8)),   sc_h2);
  out[2] = __hmul2(e2m1x2_to_half2_dev(static_cast<uint8_t>(q_raw.x >> 16)),  sc_h2);
  out[3] = __hmul2(e2m1x2_to_half2_dev(static_cast<uint8_t>(q_raw.x >> 24)),  sc_h2);
  out[4] = __hmul2(e2m1x2_to_half2_dev(static_cast<uint8_t>(q_raw.y)),        sc_h2);
  out[5] = __hmul2(e2m1x2_to_half2_dev(static_cast<uint8_t>(q_raw.y >> 8)),   sc_h2);
  out[6] = __hmul2(e2m1x2_to_half2_dev(static_cast<uint8_t>(q_raw.y >> 16)),  sc_h2);
  out[7] = __hmul2(e2m1x2_to_half2_dev(static_cast<uint8_t>(q_raw.y >> 24)),  sc_h2);
}

__device__ __forceinline__ void mma_m16n8k16_f16_dev(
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

__device__ __forceinline__ float warp_reduce_sum_dev(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
  }
  return v;
}

// =============================================================================
// 3. Shared Ward / Harmonic-Mass Cosine Merge Cost & Deterministic Tie-Breaking
// =============================================================================

__host__ __device__ __forceinline__ float harmonic_mass(float ma, float mb) {
#if defined(__CUDA_ARCH__)
  return __fdividef(ma * mb, ma + mb);
#else
  return (ma * mb) / (ma + mb);
#endif
}

__host__ __device__ __forceinline__ float merge_cost_from_dot(
    float ma, float mb, float norm2_a, float norm2_b, float dot_ab, bool use_cosine) {
  const float hm = harmonic_mass(ma, mb);
  if (!use_cosine) {
    const float dist2 = fmaxf(0.0f, fmaf(-2.0f, dot_ab, norm2_a + norm2_b));
    return hm * dist2;
  } else {
    const float denom = sqrtf(fmaxf(norm2_a * norm2_b, 1e-24f));
#if defined(__CUDA_ARCH__)
    const float cos_sim = fminf(fmaxf(__fdiv_rn(dot_ab, denom), -1.0f), 1.0f);
#else
    const float cos_sim = fminf(fmaxf(dot_ab / denom, -1.0f), 1.0f);
#endif
    return hm * (1.0f - cos_sim);
  }
}

__host__ __device__ __forceinline__ bool is_better_neighbor(
    float c1, int32_t j1, float c2, int32_t j2) {
  if (j1 < 0) return false;
  if (j2 < 0) return true;
  if (c1 < c2) return true;
  if (c1 > c2) return false;
  return j1 < j2;
}

__host__ __device__ __forceinline__ bool is_better_pair(
    float c1, int32_t lo1, int32_t hi1,
    float c2, int32_t lo2, int32_t hi2) {
  if (lo1 < 0) return false;
  if (lo2 < 0) return true;
  if (c1 < c2) return true;
  if (c1 > c2) return false;
  if (lo1 != lo2) return lo1 < lo2;
  return hi1 < hi2;
}

// =============================================================================
// 4. Device Frame (Single Contiguous GPU Slab) & Shared Compaction Workspace
// =============================================================================

struct NoPeGistFrameDevice {
  NoPeGistFrameConfig cfg{};
  bool     ready             = false;
  int32_t  gist_active       = 0;
  int32_t  active_len        = 0;
  uint64_t total_tokens_seen = 0;

  // Single contiguous GPU slab: [k_q | v_q | k_sc | v_sc | mass | attn_bias]
  // Enables 1-call cudaMemcpy for GNG1 cold session save/load (< 2 ms on GB10!).
  uint8_t* d_slab      = nullptr;
  size_t   slab_bytes  = 0;

  // Head-major contiguous SOA views into d_slab: [num_heads, frame_cap, ...]
  uint8_t* d_k_q       = nullptr;  // [num_heads, frame_cap, D / 2]
  uint8_t* d_v_q       = nullptr;  // [num_heads, frame_cap, D / 2]
  uint8_t* d_k_sc      = nullptr;  // [num_heads, frame_cap, D / 16]
  uint8_t* d_v_sc      = nullptr;  // [num_heads, frame_cap, D / 16]
  float*   d_mass      = nullptr;  // [num_heads, frame_cap]
  float*   d_attn_bias = nullptr;  // [num_heads, frame_cap]

  // Strict fail-closed init: refuses if config invalid OR mode is not :8086 opt-in.
  bool init(const NoPeGistFrameConfig& c, bool zero_slab = true) {
    destroy();
    if (!c.is_enabled() || !c.validate_geometry()) return false;
    cfg = c;
    const size_t nh = static_cast<size_t>(cfg.num_heads());
    const size_t fc = static_cast<size_t>(cfg.frame_cap());
    const size_t q_bytes  = nh * fc * static_cast<size_t>(cfg.q_row_bytes());
    const size_t sc_bytes = nh * fc * static_cast<size_t>(cfg.sc_row_bytes());
    const size_t f_bytes  = nh * fc * sizeof(float);
    slab_bytes = 2u * q_bytes + 2u * sc_bytes + 2u * f_bytes;

    if (cudaMalloc(&d_slab, slab_bytes) != cudaSuccess) {
      destroy();
      return false;
    }
    size_t off = 0;
    d_k_q       = d_slab + off; off += q_bytes;
    d_v_q       = d_slab + off; off += q_bytes;
    d_k_sc      = d_slab + off; off += sc_bytes;
    d_v_sc      = d_slab + off; off += sc_bytes;
    d_mass      = reinterpret_cast<float*>(d_slab + off); off += f_bytes;
    d_attn_bias = reinterpret_cast<float*>(d_slab + off);
    ready = true;
    if (zero_slab) {
      return reset(nullptr);
    }
    gist_active       = 0;
    active_len        = 0;
    total_tokens_seen = 0;
    return true;
  }

  void swap(NoPeGistFrameDevice& other) noexcept {
    std::swap(cfg, other.cfg);
    std::swap(ready, other.ready);
    std::swap(gist_active, other.gist_active);
    std::swap(active_len, other.active_len);
    std::swap(total_tokens_seen, other.total_tokens_seen);
    std::swap(d_slab, other.d_slab);
    std::swap(slab_bytes, other.slab_bytes);
    std::swap(d_k_q, other.d_k_q);
    std::swap(d_v_q, other.d_v_q);
    std::swap(d_k_sc, other.d_k_sc);
    std::swap(d_v_sc, other.d_v_sc);
    std::swap(d_mass, other.d_mass);
    std::swap(d_attn_bias, other.d_attn_bias);
  }

  bool reset(cudaStream_t stream = nullptr) {
    if (!ready || !d_slab) return false;
    if (cudaMemsetAsync(d_slab, 0, slab_bytes, stream) != cudaSuccess) return false;
    gist_active       = 0;
    active_len        = 0;
    total_tokens_seen = 0;
    return true;
  }

  void destroy() {
    if (d_slab) { cudaFree(d_slab); d_slab = nullptr; }
    slab_bytes        = 0;
    d_k_q             = nullptr;
    d_k_sc            = nullptr;
    d_v_q             = nullptr;
    d_v_sc            = nullptr;
    d_mass            = nullptr;
    d_attn_bias       = nullptr;
    ready             = false;
    gist_active       = 0;
    active_len        = 0;
    total_tokens_seen = 0;
  }

  ~NoPeGistFrameDevice() { destroy(); }
  NoPeGistFrameDevice() = default;
  NoPeGistFrameDevice(const NoPeGistFrameDevice&) = delete;
  NoPeGistFrameDevice& operator=(const NoPeGistFrameDevice&) = delete;
};

static inline void prewarm_nope_gist_compact_smem(
    int32_t head_dim, int32_t pool_cap, bool use_cosine_cost, cudaStream_t stream = nullptr) noexcept;

// Shared across all multi-tenant slots (only 1 slot compacts at a time).
// Default Ward L2 mode uses 13.0 MiB for Glimmer 1.5 (26 heads) or 24.0 MiB
// for wide 48-head (100% L2-resident on GB10's 24 MiB L2 cache!).
struct NoPeGistCompactionWorkspace {
  uint8_t* d_ws           = nullptr;
  int32_t  num_heads      = 0;
  int32_t  pool_cap       = 0;
  int32_t  mat_row_stride = 0;  // aligned to 8 elems (16B for __half, 32B for float)
  size_t   per_head_bytes = 0;
  size_t   total_bytes    = 0;
  bool     supports_fp32  = false;

  bool init(const NoPeGistFrameConfig& cfg) {
    destroy();
    if (!cfg.validate_geometry()) return false;
    num_heads      = cfg.num_heads();
    pool_cap       = cfg.gist_cap + cfg.bridge_cap;
    mat_row_stride = (pool_cap + 7) & ~7;
    supports_fp32  = cfg.use_cosine_cost;
    const size_t elem_sz     = supports_fp32 ? sizeof(float) : sizeof(__half);
    const size_t mat_bytes   = static_cast<size_t>(pool_cap) *
                               static_cast<size_t>(mat_row_stride) * elem_sz;
    const size_t stage_bytes = static_cast<size_t>(cfg.gist_cap) *
                               static_cast<size_t>(cfg.slot_kv_bytes());
    const size_t raw_bytes   = (mat_bytes > stage_bytes) ? mat_bytes : stage_bytes;
    per_head_bytes = (raw_bytes + 255u) & ~size_t(255u);
    total_bytes    = static_cast<size_t>(num_heads) * per_head_bytes;
    if (cudaMalloc(&d_ws, total_bytes) != cudaSuccess) {
      destroy();
      return false;
    }
    prewarm_nope_gist_compact_smem(cfg.head_dim, pool_cap, cfg.use_cosine_cost, nullptr);
    return true;
  }

  void destroy() {
    if (d_ws) { cudaFree(d_ws); d_ws = nullptr; }
    num_heads      = 0;
    pool_cap       = 0;
    mat_row_stride = 0;
    per_head_bytes = 0;
    total_bytes    = 0;
    supports_fp32  = false;
  }

  ~NoPeGistCompactionWorkspace() { destroy(); }
  NoPeGistCompactionWorkspace() = default;
  NoPeGistCompactionWorkspace(const NoPeGistCompactionWorkspace&) = delete;
  NoPeGistCompactionWorkspace& operator=(const NoPeGistCompactionWorkspace&) = delete;
};

// =============================================================================
// 5. Device Helpers: In-Warp NVFP4 Dequant/Quant & Reductions
// =============================================================================

namespace detail {

template <int HEAD_DIM>
__device__ __forceinline__ void load_pool_block16_half2(
    const uint8_t* __restrict__ gist_q,
    const uint8_t* __restrict__ gist_sc,
    const uint8_t* __restrict__ bridge_q,
    const uint8_t* __restrict__ bridge_sc,
    int32_t gist_active,
    int32_t pool_idx,
    int32_t b16,
    __half2 out[8]) {
  constexpr int Q_ROW_BYTES  = HEAD_DIM / 2;
  constexpr int SC_ROW_BYTES = HEAD_DIM / 16;
  const bool is_gist = (pool_idx < gist_active);
  const int32_t loc  = is_gist ? pool_idx : (pool_idx - gist_active);
  const uint8_t* q_row  = (is_gist ? gist_q  : bridge_q)  + static_cast<size_t>(loc) * Q_ROW_BYTES;
  const uint8_t* sc_row = (is_gist ? gist_sc : bridge_sc) + static_cast<size_t>(loc) * SC_ROW_BYTES;
  const uint2 q_raw = *reinterpret_cast<const uint2*>(q_row + b16 * 8);
  const uint8_t sc8 = sc_row[b16];
  dequant_block16_nvfp4_to_half2_dev(q_raw, ue4m3_broadcast_half2_dev(sc8), out);
}

template <int HEAD_DIM>
__device__ __forceinline__ void dequant_lane_slice_f32(
    const uint8_t* __restrict__ q_row,
    const uint8_t* __restrict__ sc_row,
    int32_t lane,
    float out[HEAD_DIM / 32]) {
  static_assert(HEAD_DIM == 128 || HEAD_DIM == 256, "HEAD_DIM must be 128 or 256");
  if constexpr (HEAD_DIM == 256) {
    const int32_t b16 = lane >> 1;
    const __half2 sc_h2 = ue4m3_broadcast_half2_dev(sc_row[b16]);
    const uint32_t q4 = *reinterpret_cast<const uint32_t*>(q_row + lane * 4);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint8_t byte_i = static_cast<uint8_t>((q4 >> (i * 8)) & 0xFFu);
      const __half2 h2 = __hmul2(e2m1x2_to_half2_dev(byte_i), sc_h2);
      const float2 f2 = __half22float2(h2);
      out[2 * i]     = f2.x;
      out[2 * i + 1] = f2.y;
    }
  } else {
    const int32_t b16 = lane >> 2;
    const __half2 sc_h2 = ue4m3_broadcast_half2_dev(sc_row[b16]);
    const uint16_t q2 = *reinterpret_cast<const uint16_t*>(q_row + lane * 2);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const uint8_t byte_i = static_cast<uint8_t>((q2 >> (i * 8)) & 0xFFu);
      const __half2 h2 = __hmul2(e2m1x2_to_half2_dev(byte_i), sc_h2);
      const float2 f2 = __half22float2(h2);
      out[2 * i]     = f2.x;
      out[2 * i + 1] = f2.y;
    }
  }
}

template <int HEAD_DIM>
__device__ __forceinline__ void quant_lane_slice_nvfp4(
    const float vals[HEAD_DIM / 32],
    int32_t lane,
    uint8_t* __restrict__ q_row,
    uint8_t* __restrict__ sc_row) {
  static_assert(HEAD_DIM == 128 || HEAD_DIM == 256, "HEAD_DIM must be 128 or 256");
  constexpr int EPL = HEAD_DIM / 32;
  float am = 0.0f;
#pragma unroll
  for (int i = 0; i < EPL; ++i) am = fmaxf(am, fabsf(vals[i]));

  if constexpr (HEAD_DIM == 256) {
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
    uint8_t sc8 = 0u;
    uint32_t q4 = 0u;
    if (am > 0.0f) {
      const float raw_sc = fminf(fmaxf(__fdiv_rn(am, 6.0f), kFp8E4M3MinSub), kFp8E4M3Max);
      sc8 = f32_to_ue4m3_rtne_dev(raw_sc);
      if (sc8 == 0u) sc8 = 1u;
      const float inv = __fdiv_rn(1.0f, ue4m3_to_f32_dev(sc8));
      q4 = static_cast<uint32_t>(f32x2_to_e2m1x2_dev(vals[0] * inv, vals[1] * inv)) |
           (static_cast<uint32_t>(f32x2_to_e2m1x2_dev(vals[2] * inv, vals[3] * inv)) << 8) |
           (static_cast<uint32_t>(f32x2_to_e2m1x2_dev(vals[4] * inv, vals[5] * inv)) << 16) |
           (static_cast<uint32_t>(f32x2_to_e2m1x2_dev(vals[6] * inv, vals[7] * inv)) << 24);
    }
    *reinterpret_cast<uint32_t*>(q_row + lane * 4) = q4;
    if ((lane & 1) == 0) sc_row[lane >> 1] = sc8;
  } else {
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
    uint8_t sc8 = 0u;
    uint16_t q2 = 0u;
    if (am > 0.0f) {
      const float raw_sc = fminf(fmaxf(__fdiv_rn(am, 6.0f), kFp8E4M3MinSub), kFp8E4M3Max);
      sc8 = f32_to_ue4m3_rtne_dev(raw_sc);
      if (sc8 == 0u) sc8 = 1u;
      const float inv = __fdiv_rn(1.0f, ue4m3_to_f32_dev(sc8));
      q2 = static_cast<uint16_t>(f32x2_to_e2m1x2_dev(vals[0] * inv, vals[1] * inv)) |
           (static_cast<uint16_t>(f32x2_to_e2m1x2_dev(vals[2] * inv, vals[3] * inv)) << 8);
    }
    *reinterpret_cast<uint16_t*>(q_row + lane * 2) = q2;
    if ((lane & 3) == 0) sc_row[lane >> 2] = sc8;
  }
}

template <int HEAD_DIM>
__device__ __forceinline__ void copy_slot_nvfp4_warp(
    const uint8_t* __restrict__ src_kq, const uint8_t* __restrict__ src_ksc,
    const uint8_t* __restrict__ src_vq, const uint8_t* __restrict__ src_vsc,
    uint8_t* __restrict__ dst_kq, uint8_t* __restrict__ dst_ksc,
    uint8_t* __restrict__ dst_vq, uint8_t* __restrict__ dst_vsc,
    int32_t lane) {
  if constexpr (HEAD_DIM == 256) {
    reinterpret_cast<uint32_t*>(dst_kq)[lane] =
        reinterpret_cast<const uint32_t*>(src_kq)[lane];
    reinterpret_cast<uint32_t*>(dst_vq)[lane] =
        reinterpret_cast<const uint32_t*>(src_vq)[lane];
    if (lane < 16) {
      dst_ksc[lane] = src_ksc[lane];
      dst_vsc[lane] = src_vsc[lane];
    }
  } else {
    reinterpret_cast<uint16_t*>(dst_kq)[lane] =
        reinterpret_cast<const uint16_t*>(src_kq)[lane];
    reinterpret_cast<uint16_t*>(dst_vq)[lane] =
        reinterpret_cast<const uint16_t*>(src_vq)[lane];
    if (lane < 8) {
      dst_ksc[lane] = src_ksc[lane];
      dst_vsc[lane] = src_vsc[lane];
    }
  }
}

template <int START_OFF = 16>
__device__ __forceinline__ void warp_reduce_min_arg(
    float& c, int32_t& j, uint32_t mask = 0xFFFFFFFFu) {
#pragma unroll
  for (int off = START_OFF; off > 0; off >>= 1) {
    const float oc   = __shfl_xor_sync(mask, c, off);
    const int32_t oj = __shfl_xor_sync(mask, j, off);
    if (is_better_neighbor(oc, oj, c, j)) { c = oc; j = oj; }
  }
}

__device__ __forceinline__ bool is_better_candidate(
    float c1, int32_t lo1, int32_t hi1, int32_t r1,
    float c2, int32_t lo2, int32_t hi2, int32_t r2) {
  if (r1 < 0) return false;
  if (r2 < 0) return true;
  if (c1 < c2) return true;
  if (c1 > c2) return false;
  if (lo1 != lo2) return lo1 < lo2;  // -1 (stale) < >=0 (valid)
  return hi1 < hi2;
}

template <int START_OFF = 16>
__device__ __forceinline__ void warp_reduce_min_candidate(
    float& c, int32_t& lo, int32_t& hi, int32_t& row) {
#pragma unroll
  for (int off = START_OFF; off > 0; off >>= 1) {
    const float oc    = __shfl_xor_sync(0xFFFFFFFFu, c, off);
    const int32_t olo = __shfl_xor_sync(0xFFFFFFFFu, lo, off);
    const int32_t ohi = __shfl_xor_sync(0xFFFFFFFFu, hi, off);
    const int32_t orw = __shfl_xor_sync(0xFFFFFFFFu, row, off);
    if (is_better_candidate(oc, olo, ohi, orw, c, lo, hi, row)) {
      c = oc; lo = olo; hi = ohi; row = orw;
    }
  }
}

template <int HEAD_DIM, int MAX_POOL, bool WARD_FP16_D2>
struct alignas(16) CompactSmem {
  // Fast 64x128 tile path when MAX_POOL == 512 && WARD_FP16_D2:
  //   D=256: A[64][264] (33 KiB) + union { B[128][72] (18 KiB), D[64][136] (17 KiB) } = 51 KiB
  //   D=128: A[64][136] (17 KiB) + union { B[128][136] (34 KiB), D[64][136] (17 KiB) } = 51 KiB (ZERO inner k_step!)
  // Extended / FP32-cosine path uses compact 64x64 tiles (<= 55 KiB total for MAX_POOL=1024).
  static constexpr bool kWideTile64x128 = (MAX_POOL == 512 && WARD_FP16_D2);
  static constexpr int  kACols = kWideTile64x128 ? (HEAD_DIM + 8) : 72;
  static constexpr int  kBRows = kWideTile64x128 ? 128 : 64;
  static constexpr int  kBCols = (kWideTile64x128 && HEAD_DIM == 128) ? 136 : 72;

  // Persistent across phases (~12 KiB for MAX_POOL=512, ~24 KiB for MAX_POOL=1024)
  float   mass[MAX_POOL];
  float   norm2[MAX_POOL];
  float   row_min[MAX_POOL];
  int16_t row_arg[MAX_POOL];
  int16_t ver[MAX_POOL];
  int16_t list_head[MAX_POOL];
  int16_t list_tail[MAX_POOL];
  int16_t list_next[MAX_POOL];
  uint8_t dirty[MAX_POOL];
  uint8_t row_stale[MAX_POOL];

  // Small scalar & 8-warp reduction slots
  float   red_c[8];
  int32_t red_a[8];
  float   red_gc[8];
  int32_t red_glo[8];
  int32_t red_ghi[8];
  int32_t red_gr[8];
  int32_t best_a;
  int32_t best_b;
  int32_t best_r;
  float   best_c_val;
  int32_t n_stale_batch;
  int16_t stale_batch[16];
  int32_t n_work;
  float   merge_alpha;
  float   merge_beta;
  float   merge_mc;
  float   merge_aux;
  float   d2_inv_scale;

  // Phase-disjoint scratch union
  union {
    struct {
      alignas(16) __half A[64][kACols];
      union {
        alignas(16) __half B[kBRows][kBCols];
        alignas(16) __half D[64][136];   // 16B-aligned stride 272B -> 0-way bank conflicts
        alignas(16) float  C[64][65];    // FP32 Gram path (64x64 tiles)
      } bd;
    } p1;
    struct {
      float gram_a[MAX_POOL];
      float gram_b[MAX_POOL];
    } p2;
    struct {
      int16_t work_src[MAX_POOL];
      int16_t work_dst[MAX_POOL];
      uint8_t work_dirty[MAX_POOL];
    } p3;
  } u;
};

}  // namespace detail

// =============================================================================
// 6. Fused Persistent-Wave NoPE Compactor (`k_glimmer_nope_gist_compact_nvfp4`)
// =============================================================================

template <int HEAD_DIM, int MAX_POOL, bool WARD_FP16_D2>
__global__ __launch_bounds__(256, 1)
void k_glimmer_nope_gist_compact_nvfp4(
    uint8_t* __restrict__ frame_k_q,       // [num_heads, frame_cap, D/2]
    uint8_t* __restrict__ frame_k_sc,      // [num_heads, frame_cap, D/16]
    uint8_t* __restrict__ frame_v_q,       // [num_heads, frame_cap, D/2]
    uint8_t* __restrict__ frame_v_sc,      // [num_heads, frame_cap, D/16]
    float*   __restrict__ frame_mass,      // [num_heads, frame_cap]
    float*   __restrict__ frame_attn_bias, // [num_heads, frame_cap]
    const uint8_t* __restrict__ ext_bridge_k_q,
    const uint8_t* __restrict__ ext_bridge_k_sc,
    const uint8_t* __restrict__ ext_bridge_v_q,
    const uint8_t* __restrict__ ext_bridge_v_sc,
    const float*   __restrict__ ext_bridge_mass,
    uint8_t* __restrict__ ws_base,         // [num_heads, ws_per_head_bytes]
    size_t   ws_per_head_bytes,
    int32_t  frame_cap,
    int32_t  gist_offset,
    int32_t  gist_cap,
    int32_t  gist_active,
    int32_t  bridge_offset,
    int32_t  n_absorb,
    int32_t  mat_row_stride,
    float    mass_bias_alpha,
    float    mass_bias_max,
    int32_t  use_cosine_cost,
    float*   __restrict__ debug_k_fp32,
    float*   __restrict__ debug_v_fp32) {

  static_assert(HEAD_DIM == 128 || HEAD_DIM == 256, "HEAD_DIM must be 128 or 256");
  static_assert(MAX_POOL == 512 || MAX_POOL == 1024, "MAX_POOL must be 512 or 1024");
  constexpr int Q_ROW_BYTES   = HEAD_DIM / 2;
  constexpr int SC_ROW_BYTES  = HEAD_DIM / 16;
  constexpr int SLOT_KV_BYTES = 2 * (Q_ROW_BYTES + SC_ROW_BYTES);
  constexpr int EPL           = HEAD_DIM / 32;

  extern __shared__ __align__(16) uint8_t dyn_smem[];
  using SmemT = detail::CompactSmem<HEAD_DIM, MAX_POOL, WARD_FP16_D2>;
  auto& sm = *reinterpret_cast<SmemT*>(dyn_smem);

  const int32_t head = static_cast<int32_t>(blockIdx.x);
  const int32_t tid  = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  if (n_absorb <= 0) return;
  const int32_t pool_n = gist_active + n_absorb;
  if (pool_n <= 0 || pool_n > MAX_POOL) return;

  const size_t head_slot_base = static_cast<size_t>(head) * static_cast<size_t>(frame_cap);
  const size_t gist_slot_base = head_slot_base + static_cast<size_t>(gist_offset);

  uint8_t* gist_k_q   = frame_k_q  + gist_slot_base * Q_ROW_BYTES;
  uint8_t* gist_k_sc  = frame_k_sc + gist_slot_base * SC_ROW_BYTES;
  uint8_t* gist_v_q   = frame_v_q  + gist_slot_base * Q_ROW_BYTES;
  uint8_t* gist_v_sc  = frame_v_sc + gist_slot_base * SC_ROW_BYTES;
  float*   gist_mass  = frame_mass + gist_slot_base;
  float*   gist_bias  = frame_attn_bias + gist_slot_base;

  const uint8_t* bridge_k_q  = nullptr;
  const uint8_t* bridge_k_sc = nullptr;
  const uint8_t* bridge_v_q  = nullptr;
  const uint8_t* bridge_v_sc = nullptr;
  const float*   bridge_mass = nullptr;

  if (ext_bridge_k_q != nullptr) {
    const size_t ext_base = static_cast<size_t>(head) * static_cast<size_t>(n_absorb);
    bridge_k_q  = ext_bridge_k_q  + ext_base * Q_ROW_BYTES;
    bridge_k_sc = ext_bridge_k_sc + ext_base * SC_ROW_BYTES;
    bridge_v_q  = ext_bridge_v_q  + ext_base * Q_ROW_BYTES;
    bridge_v_sc = ext_bridge_v_sc + ext_base * SC_ROW_BYTES;
    bridge_mass = (ext_bridge_mass != nullptr) ? (ext_bridge_mass + ext_base) : nullptr;
  } else {
    const size_t br_base = head_slot_base + static_cast<size_t>(bridge_offset);
    bridge_k_q  = frame_k_q  + br_base * Q_ROW_BYTES;
    bridge_k_sc = frame_k_sc + br_base * SC_ROW_BYTES;
    bridge_v_q  = frame_v_q  + br_base * Q_ROW_BYTES;
    bridge_v_sc = frame_v_sc + br_base * SC_ROW_BYTES;
    bridge_mass = frame_mass + br_base;
  }

  const bool cos_mode = (!WARD_FP16_D2) && (use_cosine_cost != 0);

  // ---------------------------------------------------------------------------
  // Fast Warmup Path: gist band not yet full (pool_n <= gist_cap, 0 merges)
  // ---------------------------------------------------------------------------
  if (pool_n <= gist_cap) {
    for (int32_t i = warp; i < n_absorb; i += 8) {
      const int32_t dst = gist_active + i;
      detail::copy_slot_nvfp4_warp<HEAD_DIM>(
          bridge_k_q  + static_cast<size_t>(i) * Q_ROW_BYTES,
          bridge_k_sc + static_cast<size_t>(i) * SC_ROW_BYTES,
          bridge_v_q  + static_cast<size_t>(i) * Q_ROW_BYTES,
          bridge_v_sc + static_cast<size_t>(i) * SC_ROW_BYTES,
          gist_k_q    + static_cast<size_t>(dst) * Q_ROW_BYTES,
          gist_k_sc   + static_cast<size_t>(dst) * SC_ROW_BYTES,
          gist_v_q    + static_cast<size_t>(dst) * Q_ROW_BYTES,
          gist_v_sc   + static_cast<size_t>(dst) * SC_ROW_BYTES,
          lane);
      if (lane == 0) {
        float m0 = (bridge_mass != nullptr) ? bridge_mass[i] : 1.0f;
        if (!(m0 > 0.0f)) m0 = 1.0f;
        gist_mass[dst] = m0;
        gist_bias[dst] = compute_mass_bias(m0, mass_bias_alpha, mass_bias_max);
      }
    }
    __syncthreads();
    // Zero absorbed in-frame bridge masses & biases so decode never double-counts them!
    if (ext_bridge_k_q == nullptr) {
      const size_t br_base = head_slot_base + static_cast<size_t>(bridge_offset);
      float* br_mass_mut = frame_mass + br_base;
      float* br_bias_mut = frame_attn_bias + br_base;
      for (int32_t j = tid; j < n_absorb; j += 256) {
        br_mass_mut[j] = 0.0f;
        br_bias_mut[j] = 0.0f;
      }
    }
    if (debug_k_fp32 != nullptr && debug_v_fp32 != nullptr) {
      for (int32_t dst = warp; dst < pool_n; dst += 8) {
        float kv[EPL], vv[EPL];
        detail::dequant_lane_slice_f32<HEAD_DIM>(
            gist_k_q + static_cast<size_t>(dst) * Q_ROW_BYTES,
            gist_k_sc + static_cast<size_t>(dst) * SC_ROW_BYTES, lane, kv);
        detail::dequant_lane_slice_f32<HEAD_DIM>(
            gist_v_q + static_cast<size_t>(dst) * Q_ROW_BYTES,
            gist_v_sc + static_cast<size_t>(dst) * SC_ROW_BYTES, lane, vv);
        const size_t db = (static_cast<size_t>(head) * gist_cap + dst) * HEAD_DIM + lane * EPL;
#pragma unroll
        for (int e = 0; e < EPL; ++e) {
          debug_k_fp32[db + e] = kv[e];
          debug_v_fp32[db + e] = vv[e];
        }
      }
    }
    return;
  }

  const int32_t n_merges = pool_n - gist_cap;
  uint8_t* ws_head = ws_base + static_cast<size_t>(head) * ws_per_head_bytes;
  __half*  D2_h    = reinterpret_cast<__half*>(ws_head);
  float*   S_f     = reinterpret_cast<float*>(ws_head);

  // ---------------------------------------------------------------------------
  // Phase 1a: Load initial masses, initialize cluster metadata & exact ||k_i||^2
  // ---------------------------------------------------------------------------
  for (int32_t i = tid; i < pool_n; i += 256) {
    float m0 = 1.0f;
    if (i < gist_active) {
      m0 = gist_mass[i];
      if (!(m0 > 0.0f)) m0 = 1.0f;
    } else if (bridge_mass != nullptr) {
      m0 = bridge_mass[i - gist_active];
      if (!(m0 > 0.0f)) m0 = 1.0f;
    }
    sm.mass[i]       = m0;
    sm.row_min[i]    = FLT_MAX;
    sm.row_arg[i]    = -1;
    sm.ver[i]        = 0;
    sm.list_head[i]  = static_cast<int16_t>(i);
    sm.list_tail[i]  = static_cast<int16_t>(i);
    sm.list_next[i]  = -1;
    sm.dirty[i]      = 0u;
    sm.row_stale[i]  = 0u;
  }

  float local_max_n2 = 0.0f;
  for (int32_t i = warp; i < pool_n; i += 8) {
    const bool is_gist = (i < gist_active);
    const int32_t loc  = is_gist ? i : (i - gist_active);
    const uint8_t* kq  = (is_gist ? gist_k_q  : bridge_k_q)  + static_cast<size_t>(loc) * Q_ROW_BYTES;
    const uint8_t* ksc = (is_gist ? gist_k_sc : bridge_k_sc) + static_cast<size_t>(loc) * SC_ROW_BYTES;
    float kv[EPL];
    detail::dequant_lane_slice_f32<HEAD_DIM>(kq, ksc, lane, kv);
    float s2 = 0.0f;
#pragma unroll
    for (int e = 0; e < EPL; ++e) s2 = fmaf(kv[e], kv[e], s2);
    s2 = warp_reduce_sum_dev(s2);
    if (lane == 0) {
      sm.norm2[i] = s2;
      local_max_n2 = fmaxf(local_max_n2, s2);
    }
  }
  if constexpr (WARD_FP16_D2) {
    if (lane == 0) sm.red_c[warp] = local_max_n2;
    __syncthreads();
    if (tid == 0) {
      float mn2 = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) mn2 = fmaxf(mn2, sm.red_c[w]);
      sm.d2_inv_scale = compute_d2_inv_scale(mn2);
    }
  }
  __syncthreads();

  const float d2_inv_sc = WARD_FP16_D2 ? sm.d2_inv_scale : 1.0f;

  // ---------------------------------------------------------------------------
  // Phase 1b: FP16 Tensor Core Upper-Triangular Gram / D2 + Row-Min Init
  // ---------------------------------------------------------------------------
  {
    const int32_t wm      = warp >> 1;  // 0..3
    const int32_t wn      = warp & 1;   // 0..1
    const int32_t groupID = lane >> 2;  // 0..7
    const int32_t tid4    = lane & 3;   // 0..3

    if constexpr (SmemT::kWideTile64x128) {
      // High-throughput 64x128 tile path (MAX_POOL=512, WARD_FP16_D2=true):
      // Single-load full-D A[64][D+8] once per ti + 64x128 tiles (20 vs 36 tiles!).
      const int32_t n_ti  = (pool_n + 63) >> 6;
      const int32_t n_tjb = (pool_n + 127) >> 7;
      constexpr int N_BLK16 = HEAD_DIM / 16;

      for (int32_t ti = 0; ti < n_ti; ++ti) {
        const int32_t i0 = ti << 6;
        for (int32_t idx = tid; idx < 64 * N_BLK16; idx += 256) {
          const int32_t r   = idx / N_BLK16;
          const int32_t b16 = idx % N_BLK16;
          const int32_t gi  = i0 + r;
          uint4* dst_u4 = reinterpret_cast<uint4*>(&sm.u.p1.A[r][b16 * 16]);
          if (gi < pool_n) {
            __half2 h2[8];
            detail::load_pool_block16_half2<HEAD_DIM>(
                gist_k_q, gist_k_sc, bridge_k_q, bridge_k_sc,
                gist_active, gi, b16, h2);
            dst_u4[0] = *reinterpret_cast<const uint4*>(&h2[0]);
            dst_u4[1] = *reinterpret_cast<const uint4*>(&h2[4]);
          } else {
            dst_u4[0] = make_uint4(0u, 0u, 0u, 0u);
            dst_u4[1] = make_uint4(0u, 0u, 0u, 0u);
          }
        }
        __syncthreads();

        for (int32_t tjb = (ti >> 1); tjb < n_tjb; ++tjb) {
          const int32_t j0 = tjb << 7;
          const bool is_diag_big = (tjb == (ti >> 1));
          const int32_t col_start = is_diag_big ? ((ti & 1) ? 64 : 0) : 0;

          float acc[8][4];
#pragma unroll
          for (int nb = 0; nb < 8; ++nb) {
            acc[nb][0] = 0.0f; acc[nb][1] = 0.0f;
            acc[nb][2] = 0.0f; acc[nb][3] = 0.0f;
          }

          if constexpr (HEAD_DIM == 128) {
            // D=128: load ENTIRE B[col_start..128][128] once -> ZERO inner k_step loop!
            const int32_t b_rows = 128 - col_start;
            for (int32_t idx = tid; idx < b_rows * 8; idx += 256) {
              const int32_t r   = col_start + (idx >> 3);
              const int32_t b16 = idx & 7;
              const int32_t gj  = j0 + r;
              uint4* dst_u4 = reinterpret_cast<uint4*>(&sm.u.p1.bd.B[r][b16 * 16]);
              if (gj < pool_n) {
                __half2 h2[8];
                detail::load_pool_block16_half2<128>(
                    gist_k_q, gist_k_sc, bridge_k_q, bridge_k_sc,
                    gist_active, gj, b16, h2);
                dst_u4[0] = *reinterpret_cast<const uint4*>(&h2[0]);
                dst_u4[1] = *reinterpret_cast<const uint4*>(&h2[4]);
              } else {
                dst_u4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst_u4[1] = make_uint4(0u, 0u, 0u, 0u);
              }
            }
            __syncthreads();
            if (wn * 64 >= col_start) {
#pragma unroll
              for (int k_off = 0; k_off < 128; k_off += 16) {
                const int32_t ra0 = wm * 16 + groupID;
                const int32_t ra1 = ra0 + 8;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.u.p1.A[ra0][k_off + tid4 * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.u.p1.A[ra1][k_off + tid4 * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.u.p1.A[ra0][k_off + 8 + tid4 * 2]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.u.p1.A[ra1][k_off + 8 + tid4 * 2]);
#pragma unroll
                for (int nb = 0; nb < 8; ++nb) {
                  const int32_t rb = wn * 64 + nb * 8 + groupID;
                  const uint32_t b0r = *reinterpret_cast<const uint32_t*>(&sm.u.p1.bd.B[rb][k_off + tid4 * 2]);
                  const uint32_t b1r = *reinterpret_cast<const uint32_t*>(&sm.u.p1.bd.B[rb][k_off + 8 + tid4 * 2]);
                  mma_m16n8k16_f16_dev(
                      acc[nb][0], acc[nb][1], acc[nb][2], acc[nb][3],
                      a0, a1, a2, a3, b0r, b1r);
                }
              }
            }
            __syncthreads();
          } else {
            // D=256: stream B in 64-col chunks (4 steps)
            const int32_t b_rows = 128 - col_start;
            for (int32_t ks = 0; ks < 256; ks += 64) {
              const int32_t b0 = ks >> 4;
              for (int32_t idx = tid; idx < b_rows * 4; idx += 256) {
                const int32_t r  = col_start + (idx >> 2);
                const int32_t bl = idx & 3;
                const int32_t gj = j0 + r;
                uint4* dst_u4 = reinterpret_cast<uint4*>(&sm.u.p1.bd.B[r][bl * 16]);
                if (gj < pool_n) {
                  __half2 h2[8];
                  detail::load_pool_block16_half2<256>(
                      gist_k_q, gist_k_sc, bridge_k_q, bridge_k_sc,
                      gist_active, gj, b0 + bl, h2);
                  dst_u4[0] = *reinterpret_cast<const uint4*>(&h2[0]);
                  dst_u4[1] = *reinterpret_cast<const uint4*>(&h2[4]);
                } else {
                  dst_u4[0] = make_uint4(0u, 0u, 0u, 0u);
                  dst_u4[1] = make_uint4(0u, 0u, 0u, 0u);
                }
              }
              __syncthreads();
              if (wn * 64 >= col_start) {
#pragma unroll
                for (int kl = 0; kl < 64; kl += 16) {
                  const int32_t ka  = ks + kl;
                  const int32_t ra0 = wm * 16 + groupID;
                  const int32_t ra1 = ra0 + 8;
                  const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.u.p1.A[ra0][ka + tid4 * 2]);
                  const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.u.p1.A[ra1][ka + tid4 * 2]);
                  const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.u.p1.A[ra0][ka + 8 + tid4 * 2]);
                  const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.u.p1.A[ra1][ka + 8 + tid4 * 2]);
#pragma unroll
                  for (int nb = 0; nb < 8; ++nb) {
                    const int32_t rb = wn * 64 + nb * 8 + groupID;
                    const uint32_t b0r = *reinterpret_cast<const uint32_t*>(&sm.u.p1.bd.B[rb][kl + tid4 * 2]);
                    const uint32_t b1r = *reinterpret_cast<const uint32_t*>(&sm.u.p1.bd.B[rb][kl + 8 + tid4 * 2]);
                    mma_m16n8k16_f16_dev(
                        acc[nb][0], acc[nb][1], acc[nb][2], acc[nb][3],
                        a0, a1, a2, a3, b0r, b1r);
                  }
                }
              }
              __syncthreads();
            }
          }

          // Compute FP16 dist2 ONCE in registers -> store into 16B-aligned D[64][136]
          if (wn * 64 >= col_start) {
            const int32_t r0 = wm * 16 + groupID;
            const int32_t r1 = r0 + 8;
            const int32_t gi0 = i0 + r0;
            const int32_t gi1 = i0 + r1;
            const float n_r0 = (gi0 < pool_n) ? sm.norm2[gi0] : 0.0f;
            const float n_r1 = (gi1 < pool_n) ? sm.norm2[gi1] : 0.0f;
#pragma unroll
            for (int nb = 0; nb < 8; ++nb) {
              const int32_t c0  = wn * 64 + nb * 8 + tid4 * 2;
              const int32_t gj0 = j0 + c0;
              const int32_t gj1 = gj0 + 1;
              const float n_c0 = (gj0 < pool_n) ? sm.norm2[gj0] : 0.0f;
              const float n_c1 = (gj1 < pool_n) ? sm.norm2[gj1] : 0.0f;
              const float d00 = (gi0 < pool_n && gj0 < pool_n && gi0 != gj0)
                  ? fmaxf(0.0f, fmaf(-2.0f, acc[nb][0], n_r0 + n_c0)) * d2_inv_sc : 0.0f;
              const float d01 = (gi0 < pool_n && gj1 < pool_n && gi0 != gj1)
                  ? fmaxf(0.0f, fmaf(-2.0f, acc[nb][1], n_r0 + n_c1)) * d2_inv_sc : 0.0f;
              const float d10 = (gi1 < pool_n && gj0 < pool_n && gi1 != gj0)
                  ? fmaxf(0.0f, fmaf(-2.0f, acc[nb][2], n_r1 + n_c0)) * d2_inv_sc : 0.0f;
              const float d11 = (gi1 < pool_n && gj1 < pool_n && gi1 != gj1)
                  ? fmaxf(0.0f, fmaf(-2.0f, acc[nb][3], n_r1 + n_c1)) * d2_inv_sc : 0.0f;
              *reinterpret_cast<__half2*>(&sm.u.p1.bd.D[r0][c0]) = __floats2half2_rn(d00, d01);
              *reinterpret_cast<__half2*>(&sm.u.p1.bd.D[r1][c0]) = __floats2half2_rn(d10, d11);
            }
          }
          __syncthreads();

          // 128-bit uint4 coalesced global row writes for D2[i0+r][j0+col_start .. min(j0+128, mat_row_stride))
          const int32_t c_end_u4 = min(128, mat_row_stride - j0) >> 3;
          const int32_t c_beg_u4 = col_start >> 3;
          const int32_t n_u4 = max(0, c_end_u4 - c_beg_u4);
          const int32_t r_lim = min(64, pool_n - i0);
          for (int32_t idx = tid; idx < r_lim * n_u4; idx += 256) {
            const int32_t r  = idx / n_u4;
            const int32_t ch = c_beg_u4 + (idx % n_u4);
            reinterpret_cast<uint4*>(D2_h + static_cast<size_t>(i0 + r) * mat_row_stride + j0)[ch] =
                reinterpret_cast<const uint4*>(&sm.u.p1.bd.D[r][ch * 8])[0];
          }

          // Row-min for rows [i0..i0+r_lim) across cols [col_start..128)
          for (int32_t r = warp; r < r_lim; r += 8) {
            const int32_t gi = i0 + r;
            const float mi = sm.mass[gi];
            float m1 = FLT_MAX;
            int32_t a1 = -1;
            for (int32_t c_base = col_start; c_base < 128; c_base += 32) {
              const int32_t c  = c_base + lane;
              const int32_t gj = j0 + c;
              if (gj < pool_n && gj != gi) {
                const float cst = harmonic_mass(mi, sm.mass[gj]) * __half2float(sm.u.p1.bd.D[r][c]);
                if (is_better_neighbor(cst, gj, m1, a1)) { m1 = cst; a1 = gj; }
              }
            }
            detail::warp_reduce_min_arg<16>(m1, a1);
            if (lane == 0 && is_better_neighbor(m1, a1, sm.row_min[gi], sm.row_arg[gi])) {
              sm.row_min[gi] = m1;
              sm.row_arg[gi] = static_cast<int16_t>(a1);
            }
          }

          // Transposed global stores + col-mins for strictly off-diagonal cols (j0+c >= i0+64)
          const int32_t tr_start = is_diag_big ? 64 : 0;
          if (!(is_diag_big && (ti & 1))) {
            const int32_t c_lim = min(128, pool_n - j0);
            for (int32_t c = tr_start + warp; c < c_lim; c += 8) {
              const int32_t gj = j0 + c;
              const float mj = sm.mass[gj];
              __half* D_row = D2_h + static_cast<size_t>(gj) * mat_row_stride + i0;
              float m1 = FLT_MAX;
              int32_t a1 = -1;
              const int32_t r0  = lane;
              const int32_t gi0 = i0 + r0;
              if (gi0 < pool_n) {
                const __half h0 = sm.u.p1.bd.D[r0][c];
                D_row[r0] = h0;
                const float cst = harmonic_mass(mj, sm.mass[gi0]) * __half2float(h0);
                if (is_better_neighbor(cst, gi0, m1, a1)) { m1 = cst; a1 = gi0; }
              }
              const int32_t r1  = lane + 32;
              const int32_t gi1 = i0 + r1;
              if (gi1 < pool_n) {
                const __half h1 = sm.u.p1.bd.D[r1][c];
                D_row[r1] = h1;
                const float cst = harmonic_mass(mj, sm.mass[gi1]) * __half2float(h1);
                if (is_better_neighbor(cst, gi1, m1, a1)) { m1 = cst; a1 = gi1; }
              }
              detail::warp_reduce_min_arg<16>(m1, a1);
              if (lane == 0 && is_better_neighbor(m1, a1, sm.row_min[gj], sm.row_arg[gj])) {
                sm.row_min[gj] = m1;
                sm.row_arg[gj] = static_cast<int16_t>(a1);
              }
            }
          }
          __syncthreads();
        }
      }
    } else {
      // Compact 64x64 streamed path (MAX_POOL=1024 or FP32 cosine mode)
      const int32_t n_tiles = (pool_n + 63) >> 6;
      for (int32_t ti = 0; ti < n_tiles; ++ti) {
        const int32_t i0 = ti << 6;
        for (int32_t tj = ti; tj < n_tiles; ++tj) {
          const int32_t j0 = tj << 6;
          const bool diag_tile = (ti == tj);

          float acc[4][4];
#pragma unroll
          for (int nb = 0; nb < 4; ++nb) {
            acc[nb][0] = 0.0f; acc[nb][1] = 0.0f;
            acc[nb][2] = 0.0f; acc[nb][3] = 0.0f;
          }

          for (int32_t ks = 0; ks < HEAD_DIM; ks += 64) {
            const int32_t b0 = ks >> 4;
            const int32_t r  = tid >> 2;
            const int32_t bl = tid & 3;
            {
              const int32_t gi = i0 + r;
              uint4* dst_u4 = reinterpret_cast<uint4*>(&sm.u.p1.A[r][bl * 16]);
              if (gi < pool_n) {
                __half2 h2[8];
                detail::load_pool_block16_half2<HEAD_DIM>(
                    gist_k_q, gist_k_sc, bridge_k_q, bridge_k_sc,
                    gist_active, gi, b0 + bl, h2);
                dst_u4[0] = *reinterpret_cast<const uint4*>(&h2[0]);
                dst_u4[1] = *reinterpret_cast<const uint4*>(&h2[4]);
              } else {
                dst_u4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst_u4[1] = make_uint4(0u, 0u, 0u, 0u);
              }
            }
            if (!diag_tile) {
              const int32_t gj = j0 + r;
              uint4* dst_u4 = reinterpret_cast<uint4*>(&sm.u.p1.bd.B[r][bl * 16]);
              if (gj < pool_n) {
                __half2 h2[8];
                detail::load_pool_block16_half2<HEAD_DIM>(
                    gist_k_q, gist_k_sc, bridge_k_q, bridge_k_sc,
                    gist_active, gj, b0 + bl, h2);
                dst_u4[0] = *reinterpret_cast<const uint4*>(&h2[0]);
                dst_u4[1] = *reinterpret_cast<const uint4*>(&h2[4]);
              } else {
                dst_u4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst_u4[1] = make_uint4(0u, 0u, 0u, 0u);
              }
            }
            __syncthreads();
            const __half (*src_B)[72] = diag_tile ? sm.u.p1.A : sm.u.p1.bd.B;
#pragma unroll
            for (int kl = 0; kl < 64; kl += 16) {
              const int32_t ra0 = wm * 16 + groupID;
              const int32_t ra1 = ra0 + 8;
              const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.u.p1.A[ra0][kl + tid4 * 2]);
              const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.u.p1.A[ra1][kl + tid4 * 2]);
              const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.u.p1.A[ra0][kl + 8 + tid4 * 2]);
              const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.u.p1.A[ra1][kl + 8 + tid4 * 2]);
#pragma unroll
              for (int nb = 0; nb < 4; ++nb) {
                const int32_t rb = wn * 32 + nb * 8 + groupID;
                const uint32_t b0r = *reinterpret_cast<const uint32_t*>(&src_B[rb][kl + tid4 * 2]);
                const uint32_t b1r = *reinterpret_cast<const uint32_t*>(&src_B[rb][kl + 8 + tid4 * 2]);
                mma_m16n8k16_f16_dev(
                    acc[nb][0], acc[nb][1], acc[nb][2], acc[nb][3],
                    a0, a1, a2, a3, b0r, b1r);
              }
            }
            __syncthreads();
          }

#pragma unroll
          for (int nb = 0; nb < 4; ++nb) {
            const int32_t r0 = wm * 16 + groupID;
            const int32_t r1 = r0 + 8;
            const int32_t c0 = wn * 32 + nb * 8 + tid4 * 2;
            sm.u.p1.bd.C[r0][c0]     = acc[nb][0];
            sm.u.p1.bd.C[r0][c0 + 1] = acc[nb][1];
            sm.u.p1.bd.C[r1][c0]     = acc[nb][2];
            sm.u.p1.bd.C[r1][c0 + 1] = acc[nb][3];
          }
          __syncthreads();

          for (int32_t r = warp; r < 64; r += 8) {
            const int32_t gi = i0 + r;
            if (gi < pool_n) {
              const float mi = sm.mass[gi], ni2 = sm.norm2[gi];
              float best_c = FLT_MAX; int32_t best_j = -1;
              const int32_t gj0 = j0 + lane, gj1 = j0 + lane + 32;
              if constexpr (WARD_FP16_D2) {
                __half* D_row = D2_h + static_cast<size_t>(gi) * mat_row_stride + j0;
                if (gj0 < pool_n) {
                  const __half h0 = __float2half_rn(
                      (gj0 == gi) ? 0.0f : fmaxf(0.0f, fmaf(-2.0f, sm.u.p1.bd.C[r][lane], ni2 + sm.norm2[gj0])) * d2_inv_sc);
                  D_row[lane] = h0;
                  if (gj0 != gi) {
                    const float cst = harmonic_mass(mi, sm.mass[gj0]) * __half2float(h0);
                    if (is_better_neighbor(cst, gj0, best_c, best_j)) { best_c = cst; best_j = gj0; }
                  }
                }
                if (gj1 < pool_n) {
                  const __half h1 = __float2half_rn(
                      (gj1 == gi) ? 0.0f : fmaxf(0.0f, fmaf(-2.0f, sm.u.p1.bd.C[r][lane + 32], ni2 + sm.norm2[gj1])) * d2_inv_sc);
                  D_row[lane + 32] = h1;
                  if (gj1 != gi) {
                    const float cst = harmonic_mass(mi, sm.mass[gj1]) * __half2float(h1);
                    if (is_better_neighbor(cst, gj1, best_c, best_j)) { best_c = cst; best_j = gj1; }
                  }
                }
              } else {
                float* S_row = S_f + static_cast<size_t>(gi) * mat_row_stride + j0;
                if (gj0 < pool_n) {
                  const float d0 = sm.u.p1.bd.C[r][lane];
                  S_row[lane] = d0;
                  if (gj0 != gi) {
                    const float cst = merge_cost_from_dot(mi, sm.mass[gj0], ni2, sm.norm2[gj0], d0, cos_mode);
                    if (is_better_neighbor(cst, gj0, best_c, best_j)) { best_c = cst; best_j = gj0; }
                  }
                }
                if (gj1 < pool_n) {
                  const float d1 = sm.u.p1.bd.C[r][lane + 32];
                  S_row[lane + 32] = d1;
                  if (gj1 != gi) {
                    const float cst = merge_cost_from_dot(mi, sm.mass[gj1], ni2, sm.norm2[gj1], d1, cos_mode);
                    if (is_better_neighbor(cst, gj1, best_c, best_j)) { best_c = cst; best_j = gj1; }
                  }
                }
              }
              detail::warp_reduce_min_arg<16>(best_c, best_j);
              if (lane == 0 && is_better_neighbor(best_c, best_j, sm.row_min[gi], sm.row_arg[gi])) {
                sm.row_min[gi] = best_c;
                sm.row_arg[gi] = static_cast<int16_t>(best_j);
              }
            }
          }

          if (!diag_tile) {
            for (int32_t c = warp; c < 64; c += 8) {
              const int32_t gj = j0 + c;
              if (gj < pool_n) {
                const float mj = sm.mass[gj], nj2 = sm.norm2[gj];
                float best_c = FLT_MAX; int32_t best_i = -1;
                const int32_t gi0 = i0 + lane, gi1 = i0 + lane + 32;
                if constexpr (WARD_FP16_D2) {
                  __half* D_row = D2_h + static_cast<size_t>(gj) * mat_row_stride + i0;
                  if (gi0 < pool_n) {
                    const __half h0 = __float2half_rn(
                        fmaxf(0.0f, fmaf(-2.0f, sm.u.p1.bd.C[lane][c], nj2 + sm.norm2[gi0])) * d2_inv_sc);
                    D_row[lane] = h0;
                    const float cst = harmonic_mass(mj, sm.mass[gi0]) * __half2float(h0);
                    if (is_better_neighbor(cst, gi0, best_c, best_i)) { best_c = cst; best_i = gi0; }
                  }
                  if (gi1 < pool_n) {
                    const __half h1 = __float2half_rn(
                        fmaxf(0.0f, fmaf(-2.0f, sm.u.p1.bd.C[lane + 32][c], nj2 + sm.norm2[gi1])) * d2_inv_sc);
                    D_row[lane + 32] = h1;
                    const float cst = harmonic_mass(mj, sm.mass[gi1]) * __half2float(h1);
                    if (is_better_neighbor(cst, gi1, best_c, best_i)) { best_c = cst; best_i = gi1; }
                  }
                } else {
                  float* S_row = S_f + static_cast<size_t>(gj) * mat_row_stride + i0;
                  if (gi0 < pool_n) {
                    const float d0 = sm.u.p1.bd.C[lane][c];
                    S_row[lane] = d0;
                    const float cst = merge_cost_from_dot(mj, sm.mass[gi0], nj2, sm.norm2[gi0], d0, cos_mode);
                    if (is_better_neighbor(cst, gi0, best_c, best_i)) { best_c = cst; best_i = gi0; }
                  }
                  if (gi1 < pool_n) {
                    const float d1 = sm.u.p1.bd.C[lane + 32][c];
                    S_row[lane + 32] = d1;
                    const float cst = merge_cost_from_dot(mj, sm.mass[gi1], nj2, sm.norm2[gi1], d1, cos_mode);
                    if (is_better_neighbor(cst, gi1, best_c, best_i)) { best_c = cst; best_i = gi1; }
                  }
                }
                detail::warp_reduce_min_arg<16>(best_c, best_i);
                if (lane == 0 && is_better_neighbor(best_c, best_i, sm.row_min[gj], sm.row_arg[gj])) {
                  sm.row_min[gj] = best_c;
                  sm.row_arg[gj] = static_cast<int16_t>(best_i);
                }
              }
            }
          }
          __syncthreads();
        }
      }
    }
  }

  // ---------------------------------------------------------------------------
  // Phase 2: Exact O(N) Lance-Williams / Bilinear-Gram Ward Merging
  //          Fused 2-barrier merge loop + 16-half-warp parallel uint4 lazy rescan!
  // ---------------------------------------------------------------------------
  auto find_global_min = [&]() {
    float my_c = FLT_MAX;
    int32_t my_lo = -1, my_hi = -1, my_row = -1;
    for (int32_t i = tid; i < pool_n; i += 256) {
      if (sm.mass[i] > 0.0f) {
        const float c = sm.row_min[i];
        int32_t lo, hi;
        if (sm.row_stale[i] != 0u) {
          lo = -1;
          hi = i;
        } else {
          const int32_t p = static_cast<int32_t>(sm.row_arg[i]);
          if (p < 0) continue;
          lo = (i < p) ? i : p;
          hi = (i < p) ? p : i;
        }
        if (detail::is_better_candidate(c, lo, hi, i, my_c, my_lo, my_hi, my_row)) {
          my_c = c; my_lo = lo; my_hi = hi; my_row = i;
        }
      }
    }
    detail::warp_reduce_min_candidate<16>(my_c, my_lo, my_hi, my_row);
    if (lane == 0) {
      sm.red_gc[warp]  = my_c;
      sm.red_glo[warp] = my_lo;
      sm.red_ghi[warp] = my_hi;
      sm.red_gr[warp]  = my_row;
    }
    __syncthreads();
    if (warp == 0) {
      float bc    = (lane < 8) ? sm.red_gc[lane]  : FLT_MAX;
      int32_t blo = (lane < 8) ? sm.red_glo[lane] : -1;
      int32_t bhi = (lane < 8) ? sm.red_ghi[lane] : -1;
      int32_t brw = (lane < 8) ? sm.red_gr[lane]  : -1;
      detail::warp_reduce_min_candidate<4>(bc, blo, bhi, brw);
      if (lane == 0) {
        sm.best_a         = blo;
        sm.best_b         = bhi;
        sm.best_r         = brw;
        sm.best_c_val     = bc;
        sm.stale_batch[0] = static_cast<int16_t>(brw);
        sm.n_stale_batch  = 1;
      }
    }
    __syncthreads();
  };

  find_global_min();

  for (int32_t step = 0; step < n_merges; ++step) {
    // Lazy rescan burst ONLY when top candidate is stale (bounded guard prevents any deadlock)
    int32_t guard = 0;
    while (sm.best_a < 0 && sm.best_r >= 0 && guard++ < pool_n) {
      const float thresh = sm.best_c_val * 1.18f + 1e-6f;
      for (int32_t i = tid; i < pool_n; i += 256) {
        if (i != sm.best_r && sm.mass[i] > 0.0f && sm.row_stale[i] != 0u &&
            sm.row_min[i] <= thresh) {
          const int32_t slot = atomicAdd(&sm.n_stale_batch, 1);
          if (slot < 16) sm.stale_batch[slot] = static_cast<int16_t>(i);
        }
      }
      __syncthreads();

      const int32_t ns = min(sm.n_stale_batch, 16);
      // 16 half-warps rescan up to 16 stale rows IN PARALLEL using safe half-warp masks!
      const int32_t hw = tid >> 4;
      const int32_t hl = tid & 15;
      const uint32_t hw_mask = (hw & 1) ? 0xFFFF0000u : 0x0000FFFFu;

      if (hw < ns) {
        const int32_t r  = static_cast<int32_t>(sm.stale_batch[hw]);
        const float mr   = sm.mass[r];
        float m1 = FLT_MAX;
        int32_t a1 = -1;

        if constexpr (WARD_FP16_D2) {
          const uint4* Dr8 = reinterpret_cast<const uint4*>(
              D2_h + static_cast<size_t>(r) * mat_row_stride);
          const int32_t n_u4 = (pool_n + 7) >> 3;
          for (int32_t u4_idx = hl; u4_idx < n_u4; u4_idx += 16) {
            const int32_t base_j = u4_idx << 3;
            const uint4 v = Dr8[u4_idx];
            const __half2* h2p = reinterpret_cast<const __half2*>(&v);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              const float2 f2 = __half22float2(h2p[q]);
              const int32_t j0 = base_j + q * 2;
              const int32_t j1 = j0 + 1;
              if (j0 < pool_n && j0 != r && sm.mass[j0] > 0.0f) {
                const float c = harmonic_mass(mr, sm.mass[j0]) * f2.x;
                if (is_better_neighbor(c, j0, m1, a1)) { m1 = c; a1 = j0; }
              }
              if (j1 < pool_n && j1 != r && sm.mass[j1] > 0.0f) {
                const float c = harmonic_mass(mr, sm.mass[j1]) * f2.y;
                if (is_better_neighbor(c, j1, m1, a1)) { m1 = c; a1 = j1; }
              }
            }
          }
        } else {
          const float nr2  = sm.norm2[r];
          const int16_t vr = sm.ver[r];
          const float* S_r = S_f + static_cast<size_t>(r) * mat_row_stride;
          for (int32_t j = hl; j < pool_n; j += 16) {
            if (j != r && sm.mass[j] > 0.0f) {
              const float srj = (vr >= sm.ver[j]) ? S_r[j]
                                                  : S_f[static_cast<size_t>(j) * mat_row_stride + r];
              const float c = merge_cost_from_dot(mr, sm.mass[j], nr2, sm.norm2[j], srj, cos_mode);
              if (is_better_neighbor(c, j, m1, a1)) { m1 = c; a1 = j; }
            }
          }
        }
        detail::warp_reduce_min_arg<8>(m1, a1, hw_mask);
        if (hl == 0) {
          sm.row_min[r]   = m1;
          sm.row_arg[r]   = static_cast<int16_t>(a1);
          sm.row_stale[r] = 0u;
        }
      }
      __syncthreads();
      find_global_min();
    }

    const int32_t a = sm.best_a;
    const int32_t b = sm.best_b;
    if (a < 0 || b < 0) break;

    if constexpr (WARD_FP16_D2) {
      // Fused 2-barrier Lance-Williams merge step!
      const float ma = sm.mass[a];
      const float mb = sm.mass[b];
      const float mc = ma + mb;
      const float wa = __fdiv_rn(ma, mc);
      const float wb = __fdiv_rn(mb, mc);
      __half* Dam = D2_h + static_cast<size_t>(a) * mat_row_stride;
      const __half* Db = D2_h + static_cast<size_t>(b) * mat_row_stride;
      const float ab = wa * wb * __half2float(Dam[b]);

      float m1_a = FLT_MAX;
      int32_t a1_a = -1;
      float g_c = FLT_MAX;
      int32_t g_lo = -1, g_hi = -1, g_r = -1;

      const int32_t n_pairs = (pool_n + 1) >> 1;
      for (int32_t j2 = tid; j2 < n_pairs; j2 += 256) {
        const float2 da_v = __half22float2(reinterpret_cast<const __half2*>(Dam)[j2]);
        const float2 db_v = __half22float2(reinterpret_cast<const __half2*>(Db)[j2]);
        const int32_t j0 = j2 << 1;
        const int32_t j1 = j0 + 1;

        const __half h0 = __float2half_rn(
            (j0 == a) ? 0.0f : fmaxf(0.0f, fmaf(wa, da_v.x, fmaf(wb, db_v.x, -ab))));
        const __half h1 = __float2half_rn(
            (j1 == a) ? 0.0f : fmaxf(0.0f, fmaf(wa, da_v.y, fmaf(wb, db_v.y, -ab))));

        // Never overwrite Dam[b] (dead slot) so concurrent reads of Dam[b] above never race!
        if (j0 != b && j1 != b && j1 < pool_n) {
          reinterpret_cast<__half2*>(Dam)[j2] = __halves2half2(h0, h1);
        } else {
          if (j0 < pool_n && j0 != b) Dam[j0] = h0;
          if (j1 < pool_n && j1 != b) Dam[j1] = h1;
        }

        auto proc_j = [&](int32_t j, __half h) {
          if (j >= pool_n || j == a || j == b) return;
          const float mj = sm.mass[j];
          if (!(mj > 0.0f)) return;
          D2_h[static_cast<size_t>(j) * mat_row_stride + a] = h;
          const float c = harmonic_mass(mc, mj) * __half2float(h);
          if (is_better_neighbor(c, j, m1_a, a1_a)) { m1_a = c; a1_a = j; }

          float cur_c    = sm.row_min[j];
          int32_t cur_ag = static_cast<int32_t>(sm.row_arg[j]);
          uint8_t cur_st = sm.row_stale[j];
          if (cur_st != 0u) {
            if (c < cur_c) { cur_c = c; sm.row_min[j] = c; }
          } else if (cur_ag == a || cur_ag == b) {
            cur_c  = fminf(cur_c, c);
            cur_st = 1u;
            sm.row_min[j]   = cur_c;
            sm.row_stale[j] = 1u;
          } else if (is_better_neighbor(c, a, cur_c, cur_ag)) {
            cur_c  = c;
            cur_ag = a;
            sm.row_min[j] = c;
            sm.row_arg[j] = static_cast<int16_t>(a);
          }
          const int32_t lo = cur_st ? -1 : ((j < cur_ag) ? j : cur_ag);
          const int32_t hi = cur_st ? j  : ((j < cur_ag) ? cur_ag : j);
          if (detail::is_better_candidate(cur_c, lo, hi, j, g_c, g_lo, g_hi, g_r)) {
            g_c = cur_c; g_lo = lo; g_hi = hi; g_r = j;
          }
        };
        proc_j(j0, h0);
        proc_j(j1, h1);
      }

      detail::warp_reduce_min_arg<16>(m1_a, a1_a);
      detail::warp_reduce_min_candidate<16>(g_c, g_lo, g_hi, g_r);
      if (lane == 0) {
        sm.red_c[warp]   = m1_a;
        sm.red_a[warp]   = a1_a;
        sm.red_gc[warp]  = g_c;
        sm.red_glo[warp] = g_lo;
        sm.red_ghi[warp] = g_hi;
        sm.red_gr[warp]  = g_r;
      }
      __syncthreads();  // Barrier 1 of 2

      if (warp == 0) {
        float fa_c   = (lane < 8) ? sm.red_c[lane] : FLT_MAX;
        int32_t fa_i = (lane < 8) ? sm.red_a[lane] : -1;
        detail::warp_reduce_min_arg<4>(fa_c, fa_i);

        float bc    = (lane < 8) ? sm.red_gc[lane]  : FLT_MAX;
        int32_t blo = (lane < 8) ? sm.red_glo[lane] : -1;
        int32_t bhi = (lane < 8) ? sm.red_ghi[lane] : -1;
        int32_t brw = (lane < 8) ? sm.red_gr[lane]  : -1;
        detail::warp_reduce_min_candidate<4>(bc, blo, bhi, brw);

        if (lane == 0) {
          sm.mass[a]      = mc;
          sm.mass[b]      = 0.0f;
          sm.row_min[b]   = FLT_MAX;
          sm.row_arg[b]   = -1;
          sm.row_stale[b] = 0u;
          sm.row_min[a]   = fa_c;
          sm.row_arg[a]   = static_cast<int16_t>(fa_i);
          sm.row_stale[a] = 0u;

          sm.list_next[sm.list_tail[a]] = sm.list_head[b];
          sm.list_tail[a] = sm.list_tail[b];
          sm.dirty[a]     = 1u;

          if (fa_i >= 0) {
            const int32_t alo = (a < fa_i) ? a : fa_i;
            const int32_t ahi = (a < fa_i) ? fa_i : a;
            if (detail::is_better_candidate(fa_c, alo, ahi, a, bc, blo, bhi, brw)) {
              bc = fa_c; blo = alo; bhi = ahi; brw = a;
            }
          }
          sm.best_a         = blo;
          sm.best_b         = bhi;
          sm.best_r         = brw;
          sm.best_c_val     = bc;
          sm.stale_batch[0] = static_cast<int16_t>(brw);
          sm.n_stale_batch  = 1;
        }
      }
      __syncthreads();  // Barrier 2 of 2
    } else {
      // Exact FP32 Gram path (cosine cost mode) with version-stamped zero-strided-write
      const int16_t va = sm.ver[a];
      const int16_t vb = sm.ver[b];
      const float* S_a = S_f + static_cast<size_t>(a) * mat_row_stride;
      const float* S_b = S_f + static_cast<size_t>(b) * mat_row_stride;
      for (int32_t j = tid; j < pool_n; j += 256) {
        if (sm.mass[j] > 0.0f) {
          const int16_t vj = sm.ver[j];
          sm.u.p2.gram_a[j] = (va >= vj) ? S_a[j] : S_f[static_cast<size_t>(j) * mat_row_stride + a];
          sm.u.p2.gram_b[j] = (vb >= vj) ? S_b[j] : S_f[static_cast<size_t>(j) * mat_row_stride + b];
        }
      }
      __syncthreads();

      if (tid == 0) {
        const float ma = sm.mass[a];
        const float mb = sm.mass[b];
        const float mc = ma + mb;
        const float wa = __fdiv_rn(ma, mc);
        const float wb = __fdiv_rn(mb, mc);
        const float sab = sm.u.p2.gram_a[b];
        const float n2c = fmaxf(
            0.0f,
            fmaf(wa * wa, sm.norm2[a],
                 fmaf(wb * wb, sm.norm2[b], 2.0f * wa * wb * sab)));
        sm.merge_alpha = wa;
        sm.merge_beta  = wb;
        sm.merge_mc    = mc;
        sm.merge_aux   = n2c;

        sm.mass[a]      = mc;
        sm.mass[b]      = 0.0f;
        sm.norm2[a]     = n2c;
        sm.norm2[b]     = 0.0f;
        sm.row_min[b]   = FLT_MAX;
        sm.row_arg[b]   = -1;
        sm.row_stale[b] = 0u;
        sm.row_stale[a] = 0u;

        sm.list_next[sm.list_tail[a]] = sm.list_head[b];
        sm.list_tail[a] = sm.list_tail[b];
        sm.dirty[a]     = 1u;
        sm.ver[a]       = static_cast<int16_t>(step + 1);
      }
      __syncthreads();

      const float wa  = sm.merge_alpha;
      const float wb  = sm.merge_beta;
      const float mc  = sm.merge_mc;
      const float n2c = sm.merge_aux;
      float* S_a_mut  = S_f + static_cast<size_t>(a) * mat_row_stride;

      float m1_a = FLT_MAX;
      int32_t a1_a = -1;
      float g_c = FLT_MAX;
      int32_t g_lo = -1, g_hi = -1, g_r = -1;

      for (int32_t j = tid; j < pool_n; j += 256) {
        if (j == a) {
          S_a_mut[a] = n2c;
        } else if (sm.mass[j] > 0.0f) {
          const float scj = fmaf(wa, sm.u.p2.gram_a[j], wb * sm.u.p2.gram_b[j]);
          S_a_mut[j] = scj;
          const float c = merge_cost_from_dot(mc, sm.mass[j], n2c, sm.norm2[j], scj, cos_mode);
          if (is_better_neighbor(c, j, m1_a, a1_a)) { m1_a = c; a1_a = j; }

          float cur_c    = sm.row_min[j];
          int32_t cur_ag = static_cast<int32_t>(sm.row_arg[j]);
          uint8_t cur_st = sm.row_stale[j];
          if (cur_st != 0u) {
            if (c < cur_c) { cur_c = c; sm.row_min[j] = c; }
          } else if (cur_ag == a || cur_ag == b) {
            cur_c  = fminf(cur_c, c);
            cur_st = 1u;
            sm.row_min[j]   = cur_c;
            sm.row_stale[j] = 1u;
          } else if (is_better_neighbor(c, a, cur_c, cur_ag)) {
            cur_c  = c;
            cur_ag = a;
            sm.row_min[j] = c;
            sm.row_arg[j] = static_cast<int16_t>(a);
          }
          const int32_t lo = cur_st ? -1 : ((j < cur_ag) ? j : cur_ag);
          const int32_t hi = cur_st ? j  : ((j < cur_ag) ? cur_ag : j);
          if (detail::is_better_candidate(cur_c, lo, hi, j, g_c, g_lo, g_hi, g_r)) {
            g_c = cur_c; g_lo = lo; g_hi = hi; g_r = j;
          }
        }
      }
      detail::warp_reduce_min_arg<16>(m1_a, a1_a);
      detail::warp_reduce_min_candidate<16>(g_c, g_lo, g_hi, g_r);
      if (lane == 0) {
        sm.red_c[warp]   = m1_a;
        sm.red_a[warp]   = a1_a;
        sm.red_gc[warp]  = g_c;
        sm.red_glo[warp] = g_lo;
        sm.red_ghi[warp] = g_hi;
        sm.red_gr[warp]  = g_r;
      }
      __syncthreads();

      if (warp == 0) {
        float fa_c   = (lane < 8) ? sm.red_c[lane] : FLT_MAX;
        int32_t fa_i = (lane < 8) ? sm.red_a[lane] : -1;
        detail::warp_reduce_min_arg<4>(fa_c, fa_i);

        float bc    = (lane < 8) ? sm.red_gc[lane]  : FLT_MAX;
        int32_t blo = (lane < 8) ? sm.red_glo[lane] : -1;
        int32_t bhi = (lane < 8) ? sm.red_ghi[lane] : -1;
        int32_t brw = (lane < 8) ? sm.red_gr[lane]  : -1;
        detail::warp_reduce_min_candidate<4>(bc, blo, bhi, brw);

        if (lane == 0) {
          sm.row_min[a]   = fa_c;
          sm.row_arg[a]   = static_cast<int16_t>(fa_i);
          sm.row_stale[a] = 0u;
          if (fa_i >= 0) {
            const int32_t alo = (a < fa_i) ? a : fa_i;
            const int32_t ahi = (a < fa_i) ? fa_i : a;
            if (detail::is_better_candidate(fa_c, alo, ahi, a, bc, blo, bhi, brw)) {
              bc = fa_c; blo = alo; bhi = ahi; brw = a;
            }
          }
          sm.best_a         = blo;
          sm.best_b         = bhi;
          sm.best_r         = brw;
          sm.best_c_val     = bc;
          sm.stale_batch[0] = static_cast<int16_t>(brw);
          sm.n_stale_batch  = 1;
        }
      }
      __syncthreads();
    }
  }

  // ---------------------------------------------------------------------------
  // Phase 3: Exact FP32 Centroid Accumulation, In-Warp NVFP4 RNE Re-Quant,
  //          and Race-Free Staging + Commit (Untouched Gist Wells Never Move!)
  // ---------------------------------------------------------------------------
  if (tid == 0) {
    int32_t nw = 0;
    for (int32_t c = 0; c < gist_cap; ++c) {
      if (sm.mass[c] > 0.0f && (sm.dirty[c] != 0u || c >= gist_active)) {
        sm.u.p3.work_src[nw]   = static_cast<int16_t>(c);
        sm.u.p3.work_dst[nw]   = static_cast<int16_t>(c);
        sm.u.p3.work_dirty[nw] = sm.dirty[c];
        ++nw;
      }
    }
    int32_t dead_cursor = 0;
    for (int32_t c = gist_cap; c < pool_n; ++c) {
      if (sm.mass[c] > 0.0f) {
        while (dead_cursor < gist_cap && sm.mass[dead_cursor] > 0.0f) {
          ++dead_cursor;
        }
        // Strict OOB clamp: never write past gist band into recalled!
        if (dead_cursor >= gist_cap || nw >= gist_cap) break;
        sm.u.p3.work_src[nw]   = static_cast<int16_t>(c);
        sm.u.p3.work_dst[nw]   = static_cast<int16_t>(dead_cursor);
        sm.u.p3.work_dirty[nw] = sm.dirty[c];
        ++dead_cursor;
        ++nw;
      }
    }
    sm.n_work = nw;
  }
  __syncthreads();

  const int32_t n_work = sm.n_work;
  uint8_t* ws_stage = ws_head;

  for (int32_t w = warp; w < n_work; w += 8) {
    const int32_t src_c    = static_cast<int32_t>(sm.u.p3.work_src[w]);
    const int32_t dst_s    = static_cast<int32_t>(sm.u.p3.work_dst[w]);
    const uint8_t is_dirty = sm.u.p3.work_dirty[w];

    uint8_t* st_base = ws_stage + static_cast<size_t>(w) * SLOT_KV_BYTES;
    uint8_t* st_kq   = st_base;
    uint8_t* st_ksc  = st_kq  + Q_ROW_BYTES;
    uint8_t* st_vq   = st_ksc + SC_ROW_BYTES;
    uint8_t* st_vsc  = st_vq  + Q_ROW_BYTES;

    if (is_dirty == 0u) {
      const int32_t loc = src_c - gist_active;
      const uint8_t* bkq  = bridge_k_q  + static_cast<size_t>(loc) * Q_ROW_BYTES;
      const uint8_t* bksc = bridge_k_sc + static_cast<size_t>(loc) * SC_ROW_BYTES;
      const uint8_t* bvq  = bridge_v_q  + static_cast<size_t>(loc) * Q_ROW_BYTES;
      const uint8_t* bvsc = bridge_v_sc + static_cast<size_t>(loc) * SC_ROW_BYTES;
      detail::copy_slot_nvfp4_warp<HEAD_DIM>(
          bkq, bksc, bvq, bvsc, st_kq, st_ksc, st_vq, st_vsc, lane);
      if (debug_k_fp32 != nullptr && debug_v_fp32 != nullptr) {
        float kv[EPL], vv[EPL];
        detail::dequant_lane_slice_f32<HEAD_DIM>(bkq, bksc, lane, kv);
        detail::dequant_lane_slice_f32<HEAD_DIM>(bvq, bvsc, lane, vv);
        const size_t db = (static_cast<size_t>(head) * gist_cap + dst_s) * HEAD_DIM + lane * EPL;
#pragma unroll
        for (int e = 0; e < EPL; ++e) {
          debug_k_fp32[db + e] = kv[e];
          debug_v_fp32[db + e] = vv[e];
        }
      }
    } else {
      float k_acc[EPL];
      float v_acc[EPL];
#pragma unroll
      for (int e = 0; e < EPL; ++e) { k_acc[e] = 0.0f; v_acc[e] = 0.0f; }
      float m_sum = 0.0f;

      for (int32_t m_idx = static_cast<int32_t>(sm.list_head[src_c]);
           m_idx >= 0;
           m_idx = static_cast<int32_t>(sm.list_next[m_idx])) {
        const bool is_gist = (m_idx < gist_active);
        const int32_t loc  = is_gist ? m_idx : (m_idx - gist_active);
        float m0 = 1.0f;
        if (is_gist) {
          m0 = gist_mass[loc];
          if (!(m0 > 0.0f)) m0 = 1.0f;
        } else if (bridge_mass != nullptr) {
          m0 = bridge_mass[loc];
          if (!(m0 > 0.0f)) m0 = 1.0f;
        }
        const uint8_t* mkq  = (is_gist ? gist_k_q  : bridge_k_q)  + static_cast<size_t>(loc) * Q_ROW_BYTES;
        const uint8_t* mksc = (is_gist ? gist_k_sc : bridge_k_sc) + static_cast<size_t>(loc) * SC_ROW_BYTES;
        const uint8_t* mvq  = (is_gist ? gist_v_q  : bridge_v_q)  + static_cast<size_t>(loc) * Q_ROW_BYTES;
        const uint8_t* mvsc = (is_gist ? gist_v_sc : bridge_v_sc) + static_cast<size_t>(loc) * SC_ROW_BYTES;

        float kv[EPL], vv[EPL];
        detail::dequant_lane_slice_f32<HEAD_DIM>(mkq, mksc, lane, kv);
        detail::dequant_lane_slice_f32<HEAD_DIM>(mvq, mvsc, lane, vv);
#pragma unroll
        for (int e = 0; e < EPL; ++e) {
          k_acc[e] = fmaf(m0, kv[e], k_acc[e]);
          v_acc[e] = fmaf(m0, vv[e], v_acc[e]);
        }
        m_sum += m0;
      }

#pragma unroll
      for (int e = 0; e < EPL; ++e) {
        k_acc[e] = __fdiv_rn(k_acc[e], m_sum);
        v_acc[e] = __fdiv_rn(v_acc[e], m_sum);
      }

      if (debug_k_fp32 != nullptr && debug_v_fp32 != nullptr) {
        const size_t db = (static_cast<size_t>(head) * gist_cap + dst_s) * HEAD_DIM + lane * EPL;
#pragma unroll
        for (int e = 0; e < EPL; ++e) {
          debug_k_fp32[db + e] = k_acc[e];
          debug_v_fp32[db + e] = v_acc[e];
        }
      }

      detail::quant_lane_slice_nvfp4<HEAD_DIM>(k_acc, lane, st_kq, st_ksc);
      detail::quant_lane_slice_nvfp4<HEAD_DIM>(v_acc, lane, st_vq, st_vsc);
    }
  }

  if (debug_k_fp32 != nullptr && debug_v_fp32 != nullptr) {
    for (int32_t c = warp; c < gist_active; c += 8) {
      if (sm.mass[c] > 0.0f && sm.dirty[c] == 0u) {
        float kv[EPL], vv[EPL];
        detail::dequant_lane_slice_f32<HEAD_DIM>(
            gist_k_q + static_cast<size_t>(c) * Q_ROW_BYTES,
            gist_k_sc + static_cast<size_t>(c) * SC_ROW_BYTES, lane, kv);
        detail::dequant_lane_slice_f32<HEAD_DIM>(
            gist_v_q + static_cast<size_t>(c) * Q_ROW_BYTES,
            gist_v_sc + static_cast<size_t>(c) * SC_ROW_BYTES, lane, vv);
        const size_t db = (static_cast<size_t>(head) * gist_cap + c) * HEAD_DIM + lane * EPL;
#pragma unroll
        for (int e = 0; e < EPL; ++e) {
          debug_k_fp32[db + e] = kv[e];
          debug_v_fp32[db + e] = vv[e];
        }
      }
    }
  }
  __syncthreads();

  for (int32_t w = warp; w < n_work; w += 8) {
    const int32_t src_c = static_cast<int32_t>(sm.u.p3.work_src[w]);
    const int32_t dst_s = static_cast<int32_t>(sm.u.p3.work_dst[w]);
    if (dst_s < 0 || dst_s >= gist_cap) continue;
    const uint8_t* st_base = ws_stage + static_cast<size_t>(w) * SLOT_KV_BYTES;
    const uint8_t* st_kq   = st_base;
    const uint8_t* st_ksc  = st_kq  + Q_ROW_BYTES;
    const uint8_t* st_vq   = st_ksc + SC_ROW_BYTES;
    const uint8_t* st_vsc  = st_vq  + Q_ROW_BYTES;

    detail::copy_slot_nvfp4_warp<HEAD_DIM>(
        st_kq, st_ksc, st_vq, st_vsc,
        gist_k_q  + static_cast<size_t>(dst_s) * Q_ROW_BYTES,
        gist_k_sc + static_cast<size_t>(dst_s) * SC_ROW_BYTES,
        gist_v_q  + static_cast<size_t>(dst_s) * Q_ROW_BYTES,
        gist_v_sc + static_cast<size_t>(dst_s) * SC_ROW_BYTES,
        lane);

    if (lane == 0) {
      const float new_m = sm.mass[src_c];
      gist_mass[dst_s] = new_m;
      gist_bias[dst_s] = compute_mass_bias(new_m, mass_bias_alpha, mass_bias_max);
    }
  }

  // Zero absorbed in-frame bridge masses & biases so decode never double-counts them!
  // Safe with zero races: all reads of bridge_mass finished before __syncthreads() above.
  if (ext_bridge_k_q == nullptr) {
    const size_t br_base = head_slot_base + static_cast<size_t>(bridge_offset);
    float* br_mass_mut = frame_mass + br_base;
    float* br_bias_mut = frame_attn_bias + br_base;
    for (int32_t j = tid; j < n_absorb; j += 256) {
      br_mass_mut[j] = 0.0f;
      br_bias_mut[j] = 0.0f;
    }
  }
}

// =============================================================================
// 7. 1-Line Mass-Biased NVFP4 NoPE Decode Attention Kernel
//    (`k_glimmer_nope_gist_attn_decode`)
// =============================================================================

template <int HEAD_DIM, typename QOType>
__global__ __launch_bounds__(256, 2)
void k_glimmer_nope_gist_attn_decode(
    const QOType*  __restrict__ q_in,
    const uint8_t* __restrict__ frame_k_q,
    const uint8_t* __restrict__ frame_k_sc,
    const uint8_t* __restrict__ frame_v_q,
    const uint8_t* __restrict__ frame_v_sc,
    const float*   __restrict__ frame_mass,
    const float*   __restrict__ frame_attn_bias,
    QOType*        __restrict__ o_out,
    int32_t frame_cap,
    int32_t active_frame_len,
    int32_t gqa_ratio,
    float   attn_scale,
    const float*   __restrict__ d_prov_layer_bias = nullptr,
    const uint8_t* __restrict__ d_prov_frame_tags = nullptr,
    int32_t prov_n_tags = 0) {

  static_assert(HEAD_DIM == 128 || HEAD_DIM == 256, "HEAD_DIM must be 128 or 256");
  constexpr int Q_ROW_BYTES  = HEAD_DIM / 2;
  constexpr int SC_ROW_BYTES = HEAD_DIM / 16;
  constexpr int EPL          = HEAD_DIM / 32;

  const int32_t q_head  = static_cast<int32_t>(blockIdx.x);
  const int32_t kv_head = q_head / gqa_ratio;
  const int32_t tid     = static_cast<int32_t>(threadIdx.x);
  const int32_t warp    = tid >> 5;
  const int32_t lane    = tid & 31;

  float q_reg[EPL];
  const QOType* q_ptr = q_in + static_cast<size_t>(q_head) * HEAD_DIM + lane * EPL;
#pragma unroll
  for (int e = 0; e < EPL; ++e) {
    if constexpr (std::is_same<QOType, __nv_bfloat16>::value) {
      q_reg[e] = __bfloat162float(q_ptr[e]);
    } else {
      q_reg[e] = static_cast<float>(q_ptr[e]);
    }
  }

  const size_t head_slot_base = static_cast<size_t>(kv_head) * static_cast<size_t>(frame_cap);
  const uint8_t* k_q_base   = frame_k_q  + head_slot_base * Q_ROW_BYTES;
  const uint8_t* k_sc_base  = frame_k_sc + head_slot_base * SC_ROW_BYTES;
  const uint8_t* v_q_base   = frame_v_q  + head_slot_base * Q_ROW_BYTES;
  const uint8_t* v_sc_base  = frame_v_sc + head_slot_base * SC_ROW_BYTES;
  const float*   mass_row   = frame_mass + head_slot_base;
  const float*   bias_row   = frame_attn_bias + head_slot_base;

  __shared__ float s_prov_bias[8];
  const bool prov_on = (d_prov_layer_bias != nullptr) &&
                       (d_prov_frame_tags != nullptr) &&
                       (prov_n_tags == 5 || prov_n_tags == 6);
  if (prov_on) {
    if (tid < prov_n_tags) {
      s_prov_bias[tid] = __ldg(d_prov_layer_bias + static_cast<int64_t>(q_head) * prov_n_tags + tid);
    }
    __syncthreads();
  }

  float m_cur = -1.0e30f;
  float l_cur = 0.0f;
  float o_reg[EPL];
#pragma unroll
  for (int e = 0; e < EPL; ++e) o_reg[e] = 0.0f;

  for (int32_t k_slot = warp; k_slot < active_frame_len; k_slot += 8) {
    const float mk = mass_row[k_slot];
    if (!(mk > 0.0f)) continue;

    float k_reg[EPL];
    detail::dequant_lane_slice_f32<HEAD_DIM>(
        k_q_base  + static_cast<size_t>(k_slot) * Q_ROW_BYTES,
        k_sc_base + static_cast<size_t>(k_slot) * SC_ROW_BYTES,
        lane, k_reg);

    float dot = 0.0f;
#pragma unroll
    for (int e = 0; e < EPL; ++e) dot = fmaf(q_reg[e], k_reg[e], dot);
    dot = warp_reduce_sum_dev(dot);

    // 1-line mass-biased NoPE attention logit (+ optional NEUTRPRV v1/v2 out-of-band bias):
    float logit = fmaf(dot, attn_scale, bias_row[k_slot]);
    if (prov_on) {
      const uint8_t ptag = __ldg(d_prov_frame_tags + k_slot);
      if (ptag < static_cast<uint8_t>(prov_n_tags)) {
        logit += s_prov_bias[ptag];
      }
    }

    const float m_new = fmaxf(m_cur, logit);
    const float alpha = (l_cur > 0.0f) ? expf(m_cur - m_new) : 0.0f;
    const float p     = expf(logit - m_new);
    l_cur = fmaf(l_cur, alpha, p);
    m_cur = m_new;

    float v_reg[EPL];
    detail::dequant_lane_slice_f32<HEAD_DIM>(
        v_q_base  + static_cast<size_t>(k_slot) * Q_ROW_BYTES,
        v_sc_base + static_cast<size_t>(k_slot) * SC_ROW_BYTES,
        lane, v_reg);

#pragma unroll
    for (int e = 0; e < EPL; ++e) {
      o_reg[e] = fmaf(o_reg[e], alpha, p * v_reg[e]);
    }
  }

  __shared__ float s_m[8];
  __shared__ float s_l[8];
  __shared__ float s_o[8][HEAD_DIM];

  if (lane == 0) {
    s_m[warp] = m_cur;
    s_l[warp] = l_cur;
  }
#pragma unroll
  for (int e = 0; e < EPL; ++e) {
    s_o[warp][lane * EPL + e] = o_reg[e];
  }
  __syncthreads();

  if (tid < HEAD_DIM) {
    float m_tot = -1.0e30f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (s_l[w] > 0.0f) m_tot = fmaxf(m_tot, s_m[w]);
    }
    float l_tot = 0.0f;
    float o_tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (s_l[w] > 0.0f) {
        const float sc = expf(s_m[w] - m_tot);
        l_tot = fmaf(s_l[w], sc, l_tot);
        o_tot = fmaf(s_o[w][tid], sc, o_tot);
      }
    }
    const float out_val = (l_tot > 0.0f) ? __fdiv_rn(o_tot, l_tot) : 0.0f;
    QOType* o_ptr = o_out + static_cast<size_t>(q_head) * HEAD_DIM;
    if constexpr (std::is_same<QOType, __nv_bfloat16>::value) {
      o_ptr[tid] = __float2bfloat16_rn(out_val);
    } else {
      o_ptr[tid] = static_cast<QOType>(out_val);
    }
  }
}

// =============================================================================
// 8. Host Kernel Launchers
// =============================================================================

template <int HD, int MP, bool D2>
static inline cudaError_t ensure_nope_gist_compact_smem_once(cudaStream_t stream) {
  constexpr size_t smem_bytes = sizeof(detail::CompactSmem<HD, MP, D2>);
  static_assert(smem_bytes <= 99u * 1024u, "CompactSmem must fit inside 99 KiB SMEM");
  if constexpr (smem_bytes <= 48u * 1024u) {
    (void)stream;
    return cudaSuccess;
  } else {
    static std::atomic<uint64_t> s_attr_mask{0ULL};
    int dev = 0;
    cudaError_t derr = cudaGetDevice(&dev);
    if (derr != cudaSuccess) return derr;
    const uint64_t bit = (dev >= 0 && dev < 64) ? (1ULL << static_cast<uint32_t>(dev)) : 0ULL;
    if (bit != 0ULL && (s_attr_mask.load(std::memory_order_acquire) & bit) != 0ULL) {
      return cudaSuccess;
    }
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    const cudaError_t cap_q = cudaStreamIsCapturing(stream, &cs);
    if (cap_q == cudaSuccess && cs == cudaStreamCaptureStatusNone) {
      cudaError_t attr_err = cudaFuncSetAttribute(
          k_glimmer_nope_gist_compact_nvfp4<HD, MP, D2>,
          cudaFuncAttributeMaxDynamicSharedMemorySize,
          static_cast<int>(smem_bytes));
      if (attr_err != cudaSuccess) return attr_err;
      if (bit != 0ULL) {
        s_attr_mask.fetch_or(bit, std::memory_order_release);
      }
    } else if (cap_q != cudaSuccess) {
      (void)cudaGetLastError();
    }
    return cudaSuccess;
  }
}

static inline void prewarm_nope_gist_compact_smem(
    int32_t head_dim, int32_t pool_cap, bool use_cosine_cost, cudaStream_t stream) noexcept {
  auto warm_pair = [&](auto dim_tag) {
    constexpr int HD = decltype(dim_tag)::value;
    if (!use_cosine_cost) {
      (void)ensure_nope_gist_compact_smem_once<HD, kMaxMergePoolFast, true>(stream);
      if (pool_cap > kMaxMergePoolFast) {
        (void)ensure_nope_gist_compact_smem_once<HD, kMaxMergePoolExt, true>(stream);
      }
    } else {
      (void)ensure_nope_gist_compact_smem_once<HD, kMaxMergePoolFast, false>(stream);
      if (pool_cap > kMaxMergePoolFast) {
        (void)ensure_nope_gist_compact_smem_once<HD, kMaxMergePoolExt, false>(stream);
      }
    }
  };
  if (head_dim == 256) {
    warm_pair(std::integral_constant<int, 256>{});
  } else if (head_dim == 128) {
    warm_pair(std::integral_constant<int, 128>{});
  }
}

static inline cudaError_t launch_nope_gist_compact_nvfp4(
    NoPeGistFrameDevice& frame,
    NoPeGistCompactionWorkspace& ws,
    int32_t n_absorb,
    const uint8_t* ext_bridge_k_q  = nullptr,
    const uint8_t* ext_bridge_k_sc = nullptr,
    const uint8_t* ext_bridge_v_q  = nullptr,
    const uint8_t* ext_bridge_v_sc = nullptr,
    const float*   ext_bridge_mass = nullptr,
    cudaStream_t   stream          = nullptr,
    float*         debug_k_fp32    = nullptr,
    float*         debug_v_fp32    = nullptr) {
  if (!frame.ready || !frame.cfg.is_enabled() || !frame.cfg.validate_geometry()) {
    return cudaErrorInvalidValue;
  }
  if (frame.gist_active < 0 || frame.gist_active > frame.cfg.gist_cap) {
    return cudaErrorInvalidValue;
  }
  if (n_absorb <= 0 || n_absorb > frame.cfg.bridge_cap) {
    return cudaErrorInvalidValue;
  }
  if (ext_bridge_k_q != nullptr &&
      (ext_bridge_k_sc == nullptr || ext_bridge_v_q == nullptr || ext_bridge_v_sc == nullptr)) {
    return cudaErrorInvalidValue;
  }
  const int32_t pool_n = frame.gist_active + n_absorb;
  if (ws.d_ws == nullptr || pool_n > ws.pool_cap || frame.cfg.num_heads() > ws.num_heads) {
    return cudaErrorInvalidValue;
  }
  if (ws.mat_row_stride < pool_n || (ws.mat_row_stride & 7) != 0) {
    return cudaErrorInvalidValue;
  }
  if (frame.cfg.use_cosine_cost && !ws.supports_fp32) {
    return cudaErrorInvalidValue;
  }
  const size_t elem_sz = frame.cfg.use_cosine_cost ? sizeof(float) : sizeof(__half);
  const size_t req_mat_bytes =
      static_cast<size_t>(pool_n) * static_cast<size_t>(ws.mat_row_stride) * elem_sz;
  const size_t req_stage_bytes =
      static_cast<size_t>(frame.cfg.gist_cap) * static_cast<size_t>(frame.cfg.slot_kv_bytes());
  const size_t req_per_head = (req_mat_bytes > req_stage_bytes) ? req_mat_bytes : req_stage_bytes;
  if (ws.per_head_bytes < req_per_head ||
      ws.total_bytes < static_cast<size_t>(frame.cfg.num_heads()) * ws.per_head_bytes) {
    return cudaErrorInvalidValue;
  }

  const dim3 grid(static_cast<uint32_t>(frame.cfg.num_heads()));
  const dim3 block(256u);
  const int32_t use_cos = frame.cfg.use_cosine_cost ? 1 : 0;

  auto dispatch = [&](auto dim_tag, auto pool_tag, auto fp16_d2_tag) -> cudaError_t {
    constexpr int  HD = decltype(dim_tag)::value;
    constexpr int  MP = decltype(pool_tag)::value;
    constexpr bool D2 = decltype(fp16_d2_tag)::value;
    constexpr size_t smem_bytes = sizeof(detail::CompactSmem<HD, MP, D2>);
    static_assert(smem_bytes <= 99u * 1024u, "CompactSmem must fit inside 99 KiB SMEM");
    cudaError_t attr_err = ensure_nope_gist_compact_smem_once<HD, MP, D2>(stream);
    if (attr_err != cudaSuccess) return attr_err;
    k_glimmer_nope_gist_compact_nvfp4<HD, MP, D2><<<grid, block, smem_bytes, stream>>>(
        frame.d_k_q, frame.d_k_sc, frame.d_v_q, frame.d_v_sc,
        frame.d_mass, frame.d_attn_bias,
        ext_bridge_k_q, ext_bridge_k_sc, ext_bridge_v_q, ext_bridge_v_sc,
        ext_bridge_mass,
        ws.d_ws, ws.per_head_bytes,
        frame.cfg.frame_cap(), frame.cfg.gist_offset(), frame.cfg.gist_cap,
        frame.gist_active, frame.cfg.bridge_offset(), n_absorb,
        ws.mat_row_stride, frame.cfg.mass_bias_alpha, frame.cfg.mass_bias_max,
        use_cos, debug_k_fp32, debug_v_fp32);
    return cudaGetLastError();
  };

  auto dispatch_mode = [&](auto dim_tag, auto pool_tag) -> cudaError_t {
    if (!frame.cfg.use_cosine_cost) {
      return dispatch(dim_tag, pool_tag, std::integral_constant<bool, true>{});
    } else {
      return dispatch(dim_tag, pool_tag, std::integral_constant<bool, false>{});
    }
  };

  cudaError_t err = cudaErrorInvalidValue;
  if (frame.cfg.head_dim == 256) {
    if (pool_n <= kMaxMergePoolFast) {
      err = dispatch_mode(std::integral_constant<int, 256>{},
                          std::integral_constant<int, kMaxMergePoolFast>{});
    } else {
      err = dispatch_mode(std::integral_constant<int, 256>{},
                          std::integral_constant<int, kMaxMergePoolExt>{});
    }
  } else if (frame.cfg.head_dim == 128) {
    if (pool_n <= kMaxMergePoolFast) {
      err = dispatch_mode(std::integral_constant<int, 128>{},
                          std::integral_constant<int, kMaxMergePoolFast>{});
    } else {
      err = dispatch_mode(std::integral_constant<int, 128>{},
                          std::integral_constant<int, kMaxMergePoolExt>{});
    }
  }

  if (err == cudaSuccess) {
    frame.gist_active = std::min(frame.cfg.gist_cap, frame.gist_active + n_absorb);
    frame.total_tokens_seen += static_cast<uint64_t>(n_absorb);
    if (frame.active_len < frame.cfg.gist_offset() + frame.gist_active) {
      frame.active_len = frame.cfg.gist_offset() + frame.gist_active;
    }
  }
  return err;
}

template <typename QOType>
static inline cudaError_t launch_nope_gist_attn_decode(
    const QOType* q_in,
    const NoPeGistFrameDevice& frame,
    int32_t layer_idx,
    QOType* o_out,
    int32_t num_q_heads,
    int32_t active_frame_len,
    float   attn_scale,
    cudaStream_t stream = nullptr,
    const float* d_prov_layer_bias = nullptr,
    const uint8_t* d_prov_frame_tags = nullptr,
    int32_t prov_n_tags = 0) {
  if (!frame.ready || !frame.cfg.is_enabled()) return cudaErrorInvalidValue;
  if (layer_idx < 0 || layer_idx >= frame.cfg.num_global_layers) return cudaErrorInvalidValue;
  if (num_q_heads <= 0 || (num_q_heads % frame.cfg.num_kv_heads) != 0) return cudaErrorInvalidValue;
  if (active_frame_len <= 0 || active_frame_len > frame.cfg.frame_cap()) return cudaErrorInvalidValue;

  const int32_t gqa_ratio = num_q_heads / frame.cfg.num_kv_heads;
  const size_t layer_head_off = static_cast<size_t>(layer_idx) *
                                static_cast<size_t>(frame.cfg.num_kv_heads);
  const size_t layer_slot_off = layer_head_off * static_cast<size_t>(frame.cfg.frame_cap());

  const uint8_t* kq   = frame.d_k_q  + layer_slot_off * frame.cfg.q_row_bytes();
  const uint8_t* ksc  = frame.d_k_sc + layer_slot_off * frame.cfg.sc_row_bytes();
  const uint8_t* vq   = frame.d_v_q  + layer_slot_off * frame.cfg.q_row_bytes();
  const uint8_t* vsc  = frame.d_v_sc + layer_slot_off * frame.cfg.sc_row_bytes();
  const float*   mass = frame.d_mass + layer_slot_off;
  const float*   bias = frame.d_attn_bias + layer_slot_off;

  const dim3 grid(static_cast<uint32_t>(num_q_heads));
  const dim3 block(256u);
  if (frame.cfg.head_dim == 256) {
    k_glimmer_nope_gist_attn_decode<256, QOType><<<grid, block, 0, stream>>>(
        q_in, kq, ksc, vq, vsc, mass, bias, o_out,
        frame.cfg.frame_cap(), active_frame_len, gqa_ratio, attn_scale,
        d_prov_layer_bias, d_prov_frame_tags, prov_n_tags);
  } else if (frame.cfg.head_dim == 128) {
    k_glimmer_nope_gist_attn_decode<128, QOType><<<grid, block, 0, stream>>>(
        q_in, kq, ksc, vq, vsc, mass, bias, o_out,
        frame.cfg.frame_cap(), active_frame_len, gqa_ratio, attn_scale,
        d_prov_layer_bias, d_prov_frame_tags, prov_n_tags);
  } else {
    return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

// =============================================================================
// 9. Cold Session Checkpoint (`GNG1`) — ARMv8 HW IEEE CRC32 + Strict Fail-Closed
// =============================================================================

struct alignas(8) Gng1Header {
  char     magic[4];            // "GNG1"
  uint32_t version;             // 1
  uint32_t tier_magic;          // 0x4F524253u ("ORBS", covered by header_crc32!)
  uint32_t flags;               // bit 0 = use_cosine_cost
  uint64_t tier_hash;
  uint32_t num_global_layers;
  uint32_t num_kv_heads;
  uint32_t head_dim;
  uint32_t frame_cap;
  uint32_t anchor_cap;
  uint32_t gist_cap;
  uint32_t recalled_cap;
  uint32_t bridge_cap;
  uint32_t window_cap;
  uint32_t gist_active;
  uint32_t active_len;
  uint32_t reserved0;
  uint64_t total_tokens_seen;
  float    mass_bias_alpha;
  float    mass_bias_max;
  uint64_t payload_bytes;
  uint32_t header_crc32;        // IEEE CRC32 over bytes [0 .. offsetof(header_crc32))
  uint32_t payload_crc32;       // IEEE CRC32 over payload [0 .. payload_bytes)
};
static_assert(sizeof(Gng1Header) == 104, "Gng1Header must be exactly 104 bytes");

#if defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDA_ARCH__)
__attribute__((target("+crc")))
static inline uint32_t gng1_crc32_update_arm_hw(uint32_t crc, const uint8_t* p, size_t len) {
  uint32_t c = ~crc;
  while (len >= 8) {
    uint64_t v64;
    std::memcpy(&v64, p, 8);
    asm("crc32x %w0, %w0, %x1" : "+r"(c) : "r"(v64));
    p   += 8;
    len -= 8;
  }
  while (len >= 4) {
    uint32_t v32;
    std::memcpy(&v32, p, 4);
    asm("crc32w %w0, %w0, %w1" : "+r"(c) : "r"(v32));
    p   += 4;
    len -= 4;
  }
  while (len--) {
    const uint32_t b = *p++;
    asm("crc32b %w0, %w0, %w1" : "+r"(c) : "r"(b));
  }
  return ~c;
}
#endif

static inline uint32_t gng1_crc32_update(uint32_t crc, const void* data, size_t len) {
  const uint8_t* p = static_cast<const uint8_t*>(data);
#if defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDA_ARCH__)
  return gng1_crc32_update_arm_hw(crc, p, len);
#else
  static struct CrcTables {
    uint32_t t[8][256];
    CrcTables() {
      for (uint32_t i = 0; i < 256u; ++i) {
        uint32_t v = i;
        for (int k = 0; k < 8; ++k) {
          v = (v & 1u) ? (0xEDB88320u ^ (v >> 1)) : (v >> 1);
        }
        t[0][i] = v;
      }
      for (int s = 1; s < 8; ++s) {
        for (uint32_t i = 0; i < 256u; ++i) {
          t[s][i] = (t[s - 1][i] >> 8) ^ t[0][t[s - 1][i] & 0xFFu];
        }
      }
    }
  } tables;

  uint32_t c = ~crc;
  while (len >= 8) {
    uint32_t lo, hi;
    std::memcpy(&lo, p, 4);
    std::memcpy(&hi, p + 4, 4);
    lo ^= c;
    c = tables.t[7][ lo        & 0xFFu] ^
        tables.t[6][(lo >>  8) & 0xFFu] ^
        tables.t[5][(lo >> 16) & 0xFFu] ^
        tables.t[4][(lo >> 24) & 0xFFu] ^
        tables.t[3][ hi        & 0xFFu] ^
        tables.t[2][(hi >>  8) & 0xFFu] ^
        tables.t[1][(hi >> 16) & 0xFFu] ^
        tables.t[0][(hi >> 24) & 0xFFu];
    p   += 8;
    len -= 8;
  }
  while (len--) {
    c = (c >> 8) ^ tables.t[0][(c ^ *p++) & 0xFFu];
  }
  return ~c;
#endif
}

static inline uint32_t gng1_crc32(const void* data, size_t len) {
  return gng1_crc32_update(0u, data, len);
}

static inline bool gng1_serialize_device_frame(
    const NoPeGistFrameDevice& frame,
    std::vector<uint8_t>& out_buf,
    uint64_t tier_hash_override = 0u,
    cudaStream_t stream = nullptr) {
  if (!frame.ready || !frame.d_slab || !frame.cfg.is_enabled() || !frame.cfg.validate_geometry()) {
    return false;
  }
  const auto& cfg = frame.cfg;
  const uint64_t th = (tier_hash_override != 0ULL) ? tier_hash_override : cfg.compute_tier_hash();
  if (th == 0ULL) return false;
  const size_t payload_bytes = frame.slab_bytes;

  out_buf.resize(sizeof(Gng1Header) + payload_bytes);
  uint8_t* payload = out_buf.data() + sizeof(Gng1Header);

  if (cudaMemcpyAsync(payload, frame.d_slab, payload_bytes,
                      cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
    return false;
  }
  if (cudaStreamSynchronize(stream) != cudaSuccess) return false;

  Gng1Header hdr{};
  hdr.magic[0] = 'G'; hdr.magic[1] = 'N'; hdr.magic[2] = 'G'; hdr.magic[3] = '1';
  hdr.version           = kGng1Version;
  hdr.tier_magic        = kGng1TierMagic;
  hdr.flags             = cfg.use_cosine_cost ? 1u : 0u;
  hdr.tier_hash         = th;
  hdr.num_global_layers = static_cast<uint32_t>(cfg.num_global_layers);
  hdr.num_kv_heads      = static_cast<uint32_t>(cfg.num_kv_heads);
  hdr.head_dim          = static_cast<uint32_t>(cfg.head_dim);
  hdr.frame_cap         = static_cast<uint32_t>(cfg.frame_cap());
  hdr.anchor_cap        = static_cast<uint32_t>(cfg.anchor_cap);
  hdr.gist_cap          = static_cast<uint32_t>(cfg.gist_cap);
  hdr.recalled_cap      = static_cast<uint32_t>(cfg.recalled_cap);
  hdr.bridge_cap        = static_cast<uint32_t>(cfg.bridge_cap);
  hdr.window_cap        = static_cast<uint32_t>(cfg.window_cap);
  hdr.gist_active       = static_cast<uint32_t>(frame.gist_active);
  hdr.active_len        = static_cast<uint32_t>(frame.active_len);
  hdr.reserved0         = 0u;
  hdr.total_tokens_seen = frame.total_tokens_seen;
  hdr.mass_bias_alpha   = cfg.mass_bias_alpha;
  hdr.mass_bias_max     = cfg.mass_bias_max;
  hdr.payload_bytes     = static_cast<uint64_t>(payload_bytes);
  hdr.header_crc32      = gng1_crc32(&hdr, offsetof(Gng1Header, header_crc32));
  hdr.payload_crc32     = gng1_crc32(payload, payload_bytes);

  std::memcpy(out_buf.data(), &hdr, sizeof(Gng1Header));
  return true;
}

static constexpr size_t kGng1MaxAllowedPayloadBytes =
    static_cast<size_t>(kMaxNumHeads) * static_cast<size_t>(kMaxFrameCap) *
    (2u * (256u / 2u + 256u / 16u) + 2u * sizeof(float));  // 1,241,513,984 B hard ceiling
static constexpr float kGng1MaxValidMass = 1.0e9f;

// Strict fail-closed 104B Gng1Header validator (called BEFORE allocating payload buffers!).
static inline bool gng1_validate_header(
    const Gng1Header&    hdr,
    uint64_t             expected_tier_hash,
    NoPeGistFrameConfig& out_cfg,
    size_t&              out_expected_payload) {
  if (expected_tier_hash == 0ULL) return false;
  if (hdr.magic[0] != 'G' || hdr.magic[1] != 'N' ||
      hdr.magic[2] != 'G' || hdr.magic[3] != '1') return false;
  if (hdr.version != kGng1Version) return false;
  if (hdr.tier_magic != kGng1TierMagic) return false;
  if ((hdr.flags & ~1u) != 0u) return false;
  if (hdr.reserved0 != 0u) return false;

  const uint32_t calc_hcrc = gng1_crc32(&hdr, offsetof(Gng1Header, header_crc32));
  if (calc_hcrc != hdr.header_crc32) return false;
  if (hdr.tier_hash != expected_tier_hash) return false;

  NoPeGistFrameConfig c{};
  c.mode              = KvCompactionMode::NARMER_NOPE_FP4_8086;
  c.num_global_layers = static_cast<int32_t>(hdr.num_global_layers);
  c.num_kv_heads      = static_cast<int32_t>(hdr.num_kv_heads);
  c.head_dim          = static_cast<int32_t>(hdr.head_dim);
  c.anchor_cap        = static_cast<int32_t>(hdr.anchor_cap);
  c.gist_cap          = static_cast<int32_t>(hdr.gist_cap);
  c.recalled_cap      = static_cast<int32_t>(hdr.recalled_cap);
  c.bridge_cap        = static_cast<int32_t>(hdr.bridge_cap);
  c.window_cap        = static_cast<int32_t>(hdr.window_cap);
  c.mass_bias_alpha   = hdr.mass_bias_alpha;
  c.mass_bias_max     = hdr.mass_bias_max;
  c.use_cosine_cost   = (hdr.flags & 1u) != 0u;

  if (!c.validate_geometry()) return false;
  if (hdr.tier_hash != c.compute_tier_hash()) return false;
  if (static_cast<uint32_t>(c.frame_cap()) != hdr.frame_cap) return false;
  if (hdr.gist_active > hdr.gist_cap || hdr.active_len > hdr.frame_cap) return false;
  if (hdr.gist_active > 0u &&
      hdr.active_len < static_cast<uint32_t>(c.gist_offset()) + hdr.gist_active) {
    return false;
  }

  const size_t nh = static_cast<size_t>(c.num_heads());
  const size_t fc = static_cast<size_t>(c.frame_cap());
  const size_t q_bytes  = nh * fc * static_cast<size_t>(c.q_row_bytes());
  const size_t sc_bytes = nh * fc * static_cast<size_t>(c.sc_row_bytes());
  const size_t f_bytes  = nh * fc * sizeof(float);
  const size_t expected_payload = 2u * q_bytes + 2u * sc_bytes + 2u * f_bytes;

  if (expected_payload > kGng1MaxAllowedPayloadBytes) return false;
  if (hdr.payload_bytes != static_cast<uint64_t>(expected_payload)) return false;

  out_cfg              = c;
  out_expected_payload = expected_payload;
  return true;
}

// Strict fail-closed transactional deserializer:
//   - Requires allow_superluminal_8086 == true (blocks accidental activation on :8085!).
//   - Requires expected_tier_hash != 0ULL and hdr.tier_hash == c.compute_tier_hash().
//   - Verifies magic "GNG1", version == 1, tier_magic == 0x4F524253u, flags & ~1u == 0,
//     header_crc32, geometry/active bounds, payload_bytes, payload_crc32,
//     every k_sc/v_sc byte <= 0x7E (no NaN 0x7F/0xFF or negative 0x80+ scales!),
//     alignment-safe mass in [0, 1e9f] & deterministic attn_bias verification/recomputation.
//   - Stages into a temporary NoPeGistFrameDevice and swaps into `frame` ONLY AFTER
//     cudaMemcpyAsync + cudaStreamSynchronize succeed (zero partial mutation on failure!).
static inline bool gng1_deserialize_to_device_frame(
    const uint8_t* buf,
    size_t buf_len,
    NoPeGistFrameDevice& frame,
    uint64_t expected_tier_hash,
    bool allow_superluminal_8086 = false,
    cudaStream_t stream = nullptr) {
  if (!allow_superluminal_8086) return false;
  if (expected_tier_hash == 0ULL) return false;
  if (buf == nullptr || buf_len < sizeof(Gng1Header)) return false;

  Gng1Header hdr{};
  std::memcpy(&hdr, buf, sizeof(Gng1Header));

  NoPeGistFrameConfig c{};
  size_t expected_payload = 0;
  if (!gng1_validate_header(hdr, expected_tier_hash, c, expected_payload)) return false;
  if (buf_len != sizeof(Gng1Header) + expected_payload) return false;

  const uint8_t* payload = buf + sizeof(Gng1Header);
  const uint32_t calc_pcrc = gng1_crc32(payload, expected_payload);
  if (calc_pcrc != hdr.payload_crc32) return false;

  const size_t nh = static_cast<size_t>(c.num_heads());
  const size_t fc = static_cast<size_t>(c.frame_cap());
  const size_t q_bytes  = nh * fc * static_cast<size_t>(c.q_row_bytes());
  const size_t sc_bytes = nh * fc * static_cast<size_t>(c.sc_row_bytes());
  const size_t f_bytes  = nh * fc * sizeof(float);

  // Reject NaN (0x7F, 0xFF) and negative (0x80..0xFE) FP8 scale bytes before H2D copy!
  const uint8_t* sc_base = payload + 2u * q_bytes;
  const size_t total_sc_bytes = 2u * sc_bytes;
  for (size_t i = 0; i < total_sc_bytes; ++i) {
    if (sc_base[i] > 0x7Eu) return false;
  }

  // Alignment-safe mass/bias validation + deterministic attn_bias recomputation
  const size_t n_slots_tot = nh * fc;
  const uint8_t* mass_bytes = payload + 2u * q_bytes + 2u * sc_bytes;
  const uint8_t* bias_bytes = mass_bytes + f_bytes;
  std::vector<float> recomputed_bias(n_slots_tot);
  for (size_t i = 0; i < n_slots_tot; ++i) {
    float m = 0.0f;
    float b = 0.0f;
    std::memcpy(&m, mass_bytes + i * sizeof(float), sizeof(float));
    std::memcpy(&b, bias_bytes + i * sizeof(float), sizeof(float));
    if (!std::isfinite(m) || m < 0.0f || m > kGng1MaxValidMass) return false;
    if (!std::isfinite(b) || b < 0.0f || b > c.mass_bias_max + 1.0e-4f) return false;
    const float exp_b = compute_mass_bias(m, c.mass_bias_alpha, c.mass_bias_max);
    if (fabsf(b - exp_b) > 1.0e-3f) return false;
    recomputed_bias[i] = exp_b;
  }

  // Transactional staging: allocate temporary frame, H2D copy + sync, swap ONLY on success!
  NoPeGistFrameDevice staged{};
  if (!staged.init(c, /*zero_slab=*/false)) return false;

  const size_t kv_and_mass_bytes = 2u * q_bytes + 2u * sc_bytes + f_bytes;
  if (cudaMemcpyAsync(staged.d_slab, payload, kv_and_mass_bytes,
                      cudaMemcpyHostToDevice, stream) != cudaSuccess) {
    return false;
  }
  if (cudaMemcpyAsync(staged.d_attn_bias, recomputed_bias.data(), f_bytes,
                      cudaMemcpyHostToDevice, stream) != cudaSuccess) {
    return false;
  }
  if (cudaStreamSynchronize(stream) != cudaSuccess) return false;

  staged.gist_active       = static_cast<int32_t>(hdr.gist_active);
  staged.active_len        = static_cast<int32_t>(hdr.active_len);
  staged.total_tokens_seen = hdr.total_tokens_seen;

  frame.swap(staged);
  return true;
}

namespace gng1_io_detail {
#if defined(__linux__) || defined(__unix__)
static inline bool write_full(int fd, const uint8_t* data, size_t len) noexcept {
  size_t done = 0;
  while (done < len) {
    const ssize_t n = ::write(fd, data + done, len - done);
    if (n < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (n == 0) return false;
    done += static_cast<size_t>(n);
  }
  return true;
}

static inline bool read_full(int fd, uint8_t* data, size_t len) noexcept {
  size_t done = 0;
  while (done < len) {
    const ssize_t n = ::read(fd, data + done, len - done);
    if (n < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (n == 0) return false;
    done += static_cast<size_t>(n);
  }
  return true;
}
#endif
}  // namespace gng1_io_detail

// Atomic save via sibling temp file (O_CREAT | O_EXCL | O_NOFOLLOW, mode 0600), fsync, rename!
static inline bool gng1_save_file(
    const char* path,
    const NoPeGistFrameDevice& frame,
    uint64_t tier_hash_override = 0u,
    cudaStream_t stream = nullptr) {
  if (!path || path[0] == '\0') return false;
  std::vector<uint8_t> buf;
  if (!gng1_serialize_device_frame(frame, buf, tier_hash_override, stream)) return false;

#if defined(__linux__) || defined(__unix__)
  static std::atomic<uint64_t> s_save_nonce{1};
  const uint64_t nonce = s_save_nonce.fetch_add(1, std::memory_order_relaxed);
  char suffix[96];
  std::snprintf(suffix, sizeof(suffix), ".tmp.%ld.%llu",
                static_cast<long>(::getpid()),
                static_cast<unsigned long long>(nonce));
  const std::string tmp_path = std::string(path) + std::string(suffix);

  int flags = O_WRONLY | O_CREAT | O_EXCL;
#ifdef O_NOFOLLOW
  flags |= O_NOFOLLOW;
#endif
#ifdef O_CLOEXEC
  flags |= O_CLOEXEC;
#endif

  const int fd = ::open(tmp_path.c_str(), flags, 0600);
  if (fd < 0) return false;

  bool ok = gng1_io_detail::write_full(fd, buf.data(), buf.size());
  if (ok && ::fsync(fd) != 0) ok = false;
  if (::close(fd) != 0) ok = false;

  if (!ok) {
    (void)::unlink(tmp_path.c_str());
    return false;
  }
  if (::rename(tmp_path.c_str(), path) != 0) {
    (void)::unlink(tmp_path.c_str());
    return false;
  }
  return true;
#else
  FILE* fp = std::fopen(path, "wb");
  if (!fp) return false;
  const size_t written = std::fwrite(buf.data(), 1, buf.size(), fp);
  const int rc = std::fclose(fp);
  return (written == buf.size()) && (rc == 0);
#endif
}

// Fail-closed load: O_NOFOLLOW | O_CLOEXEC, fstat S_ISREG + size ceiling,
// read & validate 104B Gng1Header BEFORE allocating payload std::vector!
static inline bool gng1_load_file(
    const char* path,
    NoPeGistFrameDevice& frame,
    uint64_t expected_tier_hash,
    bool allow_superluminal_8086 = false,
    cudaStream_t stream = nullptr) {
  if (!allow_superluminal_8086 || expected_tier_hash == 0ULL || !path || path[0] == '\0') {
    return false;
  }
#if defined(__linux__) || defined(__unix__)
  int flags = O_RDONLY;
#ifdef O_NOFOLLOW
  flags |= O_NOFOLLOW;
#endif
#ifdef O_CLOEXEC
  flags |= O_CLOEXEC;
#endif

  const int fd = ::open(path, flags);
  if (fd < 0) return false;

  struct stat st{};
  if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
    (void)::close(fd);
    return false;
  }
  if (st.st_size < static_cast<off_t>(sizeof(Gng1Header)) ||
      static_cast<uint64_t>(st.st_size) >
          static_cast<uint64_t>(sizeof(Gng1Header) + kGng1MaxAllowedPayloadBytes)) {
    (void)::close(fd);
    return false;
  }

  Gng1Header hdr{};
  if (!gng1_io_detail::read_full(fd, reinterpret_cast<uint8_t*>(&hdr), sizeof(Gng1Header))) {
    (void)::close(fd);
    return false;
  }

  NoPeGistFrameConfig c{};
  size_t expected_payload = 0;
  if (!gng1_validate_header(hdr, expected_tier_hash, c, expected_payload)) {
    (void)::close(fd);
    return false;
  }
  if (static_cast<uint64_t>(st.st_size) !=
      static_cast<uint64_t>(sizeof(Gng1Header) + expected_payload)) {
    (void)::close(fd);
    return false;
  }

  std::vector<uint8_t> buf(sizeof(Gng1Header) + expected_payload);
  std::memcpy(buf.data(), &hdr, sizeof(Gng1Header));
  if (!gng1_io_detail::read_full(fd, buf.data() + sizeof(Gng1Header), expected_payload)) {
    (void)::close(fd);
    return false;
  }
  // Confirm EOF so a file that grew concurrently is rejected fail-closed
  uint8_t trailing = 0u;
  ssize_t extra = 0;
  do {
    extra = ::read(fd, &trailing, 1);
  } while (extra < 0 && errno == EINTR);
  (void)::close(fd);
  if (extra != 0) return false;

  return gng1_deserialize_to_device_frame(
      buf.data(), buf.size(), frame, expected_tier_hash, allow_superluminal_8086, stream);
#else
  FILE* fp = std::fopen(path, "rb");
  if (!fp) return false;
  Gng1Header hdr{};
  if (std::fread(&hdr, 1, sizeof(Gng1Header), fp) != sizeof(Gng1Header)) {
    std::fclose(fp);
    return false;
  }
  NoPeGistFrameConfig c{};
  size_t expected_payload = 0;
  if (!gng1_validate_header(hdr, expected_tier_hash, c, expected_payload)) {
    std::fclose(fp);
    return false;
  }
  std::vector<uint8_t> buf(sizeof(Gng1Header) + expected_payload);
  std::memcpy(buf.data(), &hdr, sizeof(Gng1Header));
  const size_t nread = std::fread(buf.data() + sizeof(Gng1Header), 1, expected_payload, fp);
  const int extra = std::fgetc(fp);
  std::fclose(fp);
  if (nread != expected_payload || extra != EOF) return false;
  return gng1_deserialize_to_device_frame(
      buf.data(), buf.size(), frame, expected_tier_hash, allow_superluminal_8086, stream);
#endif
}

}  // namespace glimmer_nope_gist

#endif  // STRATA_GLIMMER_NOPE_GIST_CUH
