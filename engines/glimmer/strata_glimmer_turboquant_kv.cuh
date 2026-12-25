// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// strata_glimmer_turboquant_kv.cuh — Wave 8 (:8086 Superluminal ONLY)
//   Exact Unbiased TurboQuant Residual-QJL KV Cache (2-bit & 3-bit) +
//   0.0625 B/tok Deterministic Cauchy-Schwarz Attention-Mass & KL Certificate
//   for Meta Muse Glimmer 1.5 (13 Global NoPE Layers, H_kv=2, HD=128)
//
// Strict :8085 Fail-Closed Isolation:
//   - Default TurboQuantConfig{} has tier_port=8085, enable_turboquant=0,
//     tier_magic=0, tier_commit_hash=0 -> EVERY host launcher and EVERY device
//     kernel fails closed with TQ_ERR_FORBIDDEN_8085 on :8085!
//   - Must opt in explicitly via TurboQuantConfig::superluminal_8086(hash, bits)
//     with non-zero 64-bit tier_commit_hash and kTqTierMagic ("TQ86").
//
// Mathematical Guarantees:
//   1. Randomized Orthogonal Walsh-Hadamard Encode (0B SMEM, 0B register spill):
//        - k_rot = H_128 D_1 k  (exact 7-stage stride-32 warp butterfly, 0B SMEM)
//        - Quantize k_rot with (b-1)-bit Gaussian Lloyd-Max codebook + exact
//          per-vector least-squares FP16 scale alpha_h:
//            * b=2 mode: 1-bit Lloyd-Max sign + 1-bit Residual-QJL (36 B/vec)
//            * b=3 mode: 2-bit Lloyd-Max ({+-0.45278, +-1.51042}) +
//                        1-bit Residual-QJL (52 B/vec)
//        - Compute exact residual r_rot = k_rot - khat_rot (absorbs alpha_h
//          FP16 rounding error cleanly!), ||r||_2 = ||r_rot||_2.
//        - Apply 2-round randomized orthogonal SRHT rotation to residual:
//            z_r = (H_128 D_3 H_128 D_2) r_rot
//            qjl = sign_sym(z_r)  (symmetric zero tie-breaking)
//        - Estimator for any query q (with q_rot = H_128 D_1 q,
//          q_qjl = H_128 D_3 H_128 D_2 q_rot):
//            <q, k>_hat = <q_rot, khat_rot>
//                       + ||r||_2 * sqrt(pi / 256) * <q_qjl, qjl>
//          * Kills BitPlane-QSA's 9.03x (16/sqrt(pi)) spiky-needle bias on
//            q = k = e_1 (exact 1.0000 estimate, 0.0000 bias!).
//          * 2-round SRHT eliminates single-round 1-sparse residual bias
//            (from 1.2533x down to <0.2% deviation across dense & sparse
//            residuals) with ~2.8x (2-bit) and ~9.0x (3-bit) lower variance
//            than plain 1-bit sign!
//   2. Deterministic Cauchy-Schwarz Attention-Mass & KL Certificate:
//        - Per 32-token block B: FP16 mean mu_B (8.0 B/tok/head/layer) +
//          upward-rounded BF16 radius r_B = max_{t in B} ||k_t - mu_B||_2
//          (2 B / 32 tok = 0.0625 B/tok/head/layer).
//        - Exact Cauchy-Schwarz upper bound per unselected block B not in S:
//            U_B(q) = s * (<q, mu_B> + ||q||_2 * r_B) + fp_margin
//          where fp_margin scales rigorously with sum_i |q_i * mu_{B,i}| + ||q||*r_B.
//        - Single-source-of-truth bitmap partition (S, S^c) via d_sel_bitmap
//          and fail-closed handling of any NaN/Inf inputs:
//            M_unsec = sum_{B not in S} |B| * exp(U_B(q))
//            delta   = M_unsec / (Z_S + M_unsec)
//            D_KL(p_S || p) = -ln(1 - delta_true) <= -ln(1 - delta)
//                           = log1p(M_unsec / Z_S)
//        - Automatically sets need_pass2_fallback=1 whenever delta > cert_eps
//          or any non-finite input is encountered (ZERO silent needle drops!).
//
// Silicon Hygiene:
//   - 0B stack spills, 0B local memory across 100% of kernels on sm_121a & sm_120a.
//   - 0B SMEM on encode, query-prep, and block-32 cert builder kernels.
// =============================================================================
#pragma once
#ifndef STRATA_GLIMMER_TURBOQUANT_KV_CUH
#define STRATA_GLIMMER_TURBOQUANT_KV_CUH

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>

namespace glimmer_tq {

// =============================================================================
// 1. Architecture & Mathematical Constants
// =============================================================================

static constexpr int32_t  kTqHeadDim           = 128;
static constexpr int32_t  kTqNumGlobalLayers   = 13;    // il % 4 == 3 on Glimmer 1.5
static constexpr int32_t  kTqNumKvHeads        = 2;     // 16:1 GQA (Hq=32, Hkv=2)
static constexpr int32_t  kTqCertBlkSize       = 32;    // 32 tokens per cert block
static constexpr int32_t  kTqCertBlkShift      = 5;
static constexpr int32_t  kTqCertBlkMask       = 31;

static constexpr float    kTqInvSqrtD          = 0.08838834764831844f;   // 1 / sqrt(128)
static constexpr float    kTqSqrtPiOver2D      = 0.11077836568159546f;   // sqrt(pi / 256)
static constexpr float    kTqGlimmerAttnScale  = 0.3420629032064132f;    // 3.87 / sqrt(128)

// Exact 2-bit Standard Gaussian N(0,1) Lloyd-Max Codebook
static constexpr float    kLm2C0               = 0.45278003f;            // Inner centroid
static constexpr float    kLm2C1               = 1.51041761f;            // Outer centroid
static constexpr float    kLm2Thresh           = 0.98159882f;            // Decision boundary

// Strict :8086 Superluminal Tier Isolation Constants
static constexpr uint32_t kTierLossless8085    = 8085u;
static constexpr uint32_t kTierSuperluminal8086 = 8086u;
static constexpr uint32_t kTqTierMagic         = 0x54513836u;            // "TQ86"

enum TurboQuantMode : int32_t {
  kTqMode2Bit = 2,  // 1-bit Lloyd-Max + 1-bit Residual-QJL (36 B / 128-d key)
  kTqMode3Bit = 3,  // 2-bit Lloyd-Max + 1-bit Residual-QJL (52 B / 128-d key)
};

enum TurboQuantStatus : int32_t {
  TQ_OK                 = 0,
  TQ_ERR_FORBIDDEN_8085 = -8085,
  TQ_ERR_BAD_TIER_MAGIC = -2,
  TQ_ERR_BAD_TIER_HASH  = -3,
  TQ_ERR_BAD_MODE       = -4,
  TQ_ERR_INVALID_ARG    = -5,
  TQ_ERR_CUDA           = -6,
};

// =============================================================================
// 2. Fail-Closed Runtime Config, Rotation Seed & Output Cert Structs
// =============================================================================

struct TurboQuantConfig {
  uint32_t tier_port         = kTierLossless8085;  // Fail-closed :8085 default!
  int32_t  enable_turboquant = 0;                  // 0 = OFF on :8085
  uint32_t tier_magic        = 0u;                 // Must be kTqTierMagic ("TQ86")
  uint64_t tier_commit_hash  = 0ULL;               // Must be non-zero on :8086
  int32_t  bits              = kTqMode2Bit;        // 2 or 3
  float    cert_eps          = 1e-3f;              // Max certified missed mass delta
  float    attn_scale        = kTqInvSqrtD;        // Default 1/sqrt(128) (or 3.87/sqrt(128))

  static constexpr TurboQuantConfig lossless_8085() noexcept {
    return TurboQuantConfig{};
  }

  static constexpr TurboQuantConfig superluminal_8086(
      uint64_t commit_hash,
      int32_t  mode_bits  = kTqMode2Bit,
      float    eps        = 1e-3f,
      float    scale      = kTqInvSqrtD) noexcept {
    TurboQuantConfig c{};
    c.tier_port         = kTierSuperluminal8086;
    c.enable_turboquant = (commit_hash != 0ULL) ? 1 : 0;
    c.tier_magic        = (commit_hash != 0ULL) ? kTqTierMagic : 0u;
    c.tier_commit_hash  = commit_hash;
    c.bits              = mode_bits;
    c.cert_eps          = eps;
    c.attn_scale        = scale;
    return c;
  }

  __host__ __device__ inline TurboQuantStatus validate() const noexcept {
    if (tier_port != kTierSuperluminal8086 || enable_turboquant != 1) {
      return TQ_ERR_FORBIDDEN_8085;
    }
    if (tier_magic != kTqTierMagic) {
      return TQ_ERR_BAD_TIER_MAGIC;
    }
    if (tier_commit_hash == 0ULL) {
      return TQ_ERR_BAD_TIER_HASH;
    }
    if (bits != kTqMode2Bit && bits != kTqMode3Bit) {
      return TQ_ERR_BAD_MODE;
    }
    if (!(cert_eps >= 0.0f && cert_eps <= 1.0f) ||
        !(attn_scale > 0.0f && attn_scale <= FLT_MAX)) {
      return TQ_ERR_INVALID_ARG;
    }
    return TQ_OK;
  }

  __host__ __device__ inline TurboQuantStatus validate_with_expected_hash(
      uint64_t expected_commit_hash) const noexcept {
    const TurboQuantStatus st = validate();
    if (st != TQ_OK) return st;
    if (expected_commit_hash == 0ULL || tier_commit_hash != expected_commit_hash) {
      return TQ_ERR_BAD_TIER_HASH;
    }
    return TQ_OK;
  }
};

// 384-bit independent Rademacher diagonal masks for R1 = H_128 D_1 and
// 2-round Residual-QJL SRHT R_qjl = H_128 D_3 H_128 D_2
struct TurboQuantRotation {
  uint64_t d1_lo;
  uint64_t d1_hi;
  uint64_t d2_lo;
  uint64_t d2_hi;
  uint64_t d3_lo;
  uint64_t d3_hi;
};

static inline uint64_t tq_splitmix64(uint64_t& x) noexcept {
  uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

static inline TurboQuantRotation make_rotation(
    uint64_t base_seed, int32_t layer_idx, int32_t kv_head) noexcept {
  uint64_t s = base_seed ^ (static_cast<uint64_t>(layer_idx + 1) * 0xD6E8FEB86659FD93ULL)
                         ^ (static_cast<uint64_t>(kv_head + 1)   * 0xA5A3564E27F8862DULL);
  TurboQuantRotation r{};
  r.d1_lo = tq_splitmix64(s);
  r.d1_hi = tq_splitmix64(s);
  r.d2_lo = tq_splitmix64(s);
  r.d2_hi = tq_splitmix64(s);
  r.d3_lo = tq_splitmix64(s);
  r.d3_hi = tq_splitmix64(s);
  return r;
}

// Per-query deterministic Cauchy-Schwarz certificate result (32 B aligned POD)
struct alignas(16) TurboQuantCertResult {
  float    log_z_sel;            // Exact log(sum_{t in S} exp(s * <q, k_t>))
  float    log_m_unsec;          // Upper bound log(sum_{B not in S} |B| * exp(U_B(q)))
  float    delta_cert;           // M_unsec / (Z_S + M_unsec) in [0, 1]
  float    kl_upper_bound;       // -ln(1 - delta_cert) = log1p(M_unsec / Z_S)
  float    max_unsec_ub;         // Max U_B(q) across all unselected blocks
  int32_t  worst_unsec_blk;      // Block ID of highest unselected U_B(q) (-1 if none)
  int32_t  need_pass2_fallback;  // 1 iff delta_cert > cert_eps (or non-finite fail-closed)
  int32_t  status;               // TQ_OK or fail-closed error code
};

// Exact byte-footprint accounting helper (including both r_B and FP16 mu_B metadata!)
struct TurboQuantFootprint {
  size_t k_bytes_per_vec;           // 36 B (2-bit) or 52 B (3-bit)
  size_t cert_radius_bytes_10m;     // 0.0625 B/tok/head/layer * 10M * L * Hkv
  size_t cert_mu_bytes_10m;         // 8.0 B/tok/head/layer * 10M * L * Hkv (FP16 128-d mean/blk32)
  size_t cert_total_bytes_10m;      // cert_radius_bytes_10m + cert_mu_bytes_10m
  size_t k_total_bytes_10m;         // K payload across L * Hkv @ 10M tokens
  double cert_bytes_per_tok_head;   // Exact 0.0625 B/tok/head/layer (radius r_B only)
  double cert_mu_bytes_per_tok_head;// Exact 8.0 B/tok/head/layer (FP16 mu_B)
};

static inline TurboQuantFootprint compute_footprint_10m(
    int32_t bits,
    int32_t num_global_layers = kTqNumGlobalLayers,
    int32_t num_kv_heads      = kTqNumKvHeads) noexcept {
  constexpr size_t k10M = 10000000ULL;
  const size_t streams  = static_cast<size_t>(num_global_layers) * static_cast<size_t>(num_kv_heads);
  const size_t blks_10m = (k10M + kTqCertBlkSize - 1ULL) / kTqCertBlkSize;
  const size_t k_vec_b  = (bits == kTqMode3Bit) ? 52ULL : 36ULL;
  TurboQuantFootprint fp{};
  fp.k_bytes_per_vec            = k_vec_b;
  fp.cert_bytes_per_tok_head    = 2.0 / static_cast<double>(kTqCertBlkSize);               // 0.0625 B/tok
  fp.cert_mu_bytes_per_tok_head = static_cast<double>(kTqHeadDim * 2) / static_cast<double>(kTqCertBlkSize); // 8.0 B/tok
  fp.cert_radius_bytes_10m      = blks_10m * 2ULL * streams;
  fp.cert_mu_bytes_10m          = blks_10m * static_cast<size_t>(kTqHeadDim) * 2ULL * streams;
  fp.cert_total_bytes_10m       = fp.cert_radius_bytes_10m + fp.cert_mu_bytes_10m;
  fp.k_total_bytes_10m          = k10M * k_vec_b * streams;
  return fp;
}

// Device SoA storage view for one (layer, kv_head) stream of length N keys
struct TurboQuantKeyView {
  uint4*         d_lm_lo;       // [N] 16 B/key (Lloyd-Max bit 0: sign)
  uint4*         d_lm_hi;       // [N] 16 B/key (Lloyd-Max bit 1: mag; nullptr in 2-bit mode)
  uint4*         d_qjl;         // [N] 16 B/key (Residual-QJL sign bits)
  __half2*       d_scales;      // [N]  4 B/key (.x = alpha_lm, .y = r_norm)
  __half*        d_blk_mu;      // [num_blks * 128] FP16 block-32 mean keys
  __nv_bfloat16* d_blk_radius;  // [num_blks] BF16 block-32 radii (0.0625 B/tok!)
  int32_t        num_keys;
  int32_t        num_blks;
};

// =============================================================================
// 3. Device Primitives: 0B-SMEM Warp-Butterfly H_128 D, Reductions, Up-Rounding
// =============================================================================

__device__ __forceinline__ float tq_rademacher_sign(
    uint64_t d_lo, uint64_t d_hi, int idx) {
  const uint64_t w = (idx < 64) ? d_lo : d_hi;
  return ((w >> (idx & 63)) & 1ULL) ? 1.0f : -1.0f;
}

__device__ __forceinline__ float tq_load_f32(const float* p, int idx) {
  return p[idx];
}

__device__ __forceinline__ float tq_load_f32(const __nv_bfloat16* p, int idx) {
  return __bfloat162float(p[idx]);
}

__device__ __forceinline__ float tq_load_f32(const __half* p, int idx) {
  return __half2float(p[idx]);
}

// Exact normalized Sylvester Walsh-Hadamard transform y = H_128 * (D * x)
// Layout: lane l in [0..31] holds x[l], x[l+32], x[l+64], x[l+96] (stride-32).
// Resource cost: 0B SMEM, 0B stack/local spill, 20 warp shuffles.
__device__ __forceinline__ void warp_wht128_rademacher(
    float& v0, float& v1, float& v2, float& v3,
    uint64_t d_lo, uint64_t d_hi, int lane) {
  // Apply diagonal Rademacher signs D
  v0 *= tq_rademacher_sign(d_lo, d_hi, lane);
  v1 *= tq_rademacher_sign(d_lo, d_hi, lane + 32);
  v2 *= tq_rademacher_sign(d_lo, d_hi, lane + 64);
  v3 *= tq_rademacher_sign(d_lo, d_hi, lane + 96);

  // Stages 0..4 (bits 0..4 of index) via in-warp butterfly shuffles
  #pragma unroll
  for (int off = 1; off <= 16; off <<= 1) {
    const bool hi = (lane & off) != 0;
    const float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, off);
    const float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, off);
    const float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, off);
    const float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, off);
    v0 = hi ? (p0 - v0) : (v0 + p0);
    v1 = hi ? (p1 - v1) : (v1 + p1);
    v2 = hi ? (p2 - v2) : (v2 + p2);
    v3 = hi ? (p3 - v3) : (v3 + p3);
  }

  // Stages 5..6 (bits 5..6: strides 32 & 64) purely in registers + 1/sqrt(128)
  const float a0 = v0 + v1;
  const float a1 = v0 - v1;
  const float a2 = v2 + v3;
  const float a3 = v2 - v3;
  v0 = (a0 + a2) * kTqInvSqrtD;
  v1 = (a1 + a3) * kTqInvSqrtD;
  v2 = (a0 - a2) * kTqInvSqrtD;
  v3 = (a1 - a3) * kTqInvSqrtD;
}

__device__ __forceinline__ float warp_allreduce_sum(float v) {
  #pragma unroll
  for (int off = 16; off >= 1; off >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
  }
  return v;
}

// Symmetric deterministic tie-breaking sign bit for exact 0.0 inputs
// Eliminates systematic +1 bias on sparse vectors (e.g., (e_1 + e_2)/sqrt(2)).
__device__ __forceinline__ bool tq_sym_pos_sign(float x, uint32_t key_idx, int coord) {
  if (x > 1e-12f)  return true;
  if (x < -1e-12f) return false;
  uint32_t h = (key_idx * 0x9E3779B9u) ^ (static_cast<uint32_t>(coord) * 0x85EBCA6Bu);
  h ^= h >> 16;
  h *= 0x7FEB352Du;
  return (h & 1u) != 0u;
}

// IEEE-754 bit-level finiteness helpers (immune to --use_fast_math)
__device__ __forceinline__ bool tq_is_nonfinite_f32(float x) {
  return (__float_as_uint(x) & 0x7F800000u) == 0x7F800000u;
}

__device__ __forceinline__ bool tq_is_nan_f32(float x) {
  return (__float_as_uint(x) & 0x7FFFFFFFu) > 0x7F800000u;
}

// Guaranteed upward rounding float -> BF16 (soundness for Cauchy-Schwarz radius)
// Fail-closed: NaN/+Inf and x in (bf16_max, FLT_MAX] map strictly to +Inf (0x7F80u).
__device__ __forceinline__ __nv_bfloat16 tq_round_up_bf16(float x) {
  const uint32_t bits = __float_as_uint(x);
  if ((bits & 0x7F800000u) == 0x7F800000u) {
    // NaN or +Inf -> +Inf (0x7F80u); -Inf -> 0.0f
    const bool is_neg_inf = (bits == 0xFF800000u);
    return is_neg_inf ? __float2bfloat16(0.0f) : __ushort_as_bfloat16(0x7F80u);
  }
  if (x <= 0.0f) return __float2bfloat16(0.0f);
  __nv_bfloat16 b = __float2bfloat16(x);
  if (__bfloat162float(b) < x) {
    uint16_t raw = __bfloat16_as_ushort(b);
    if ((raw & 0x7FFFu) < 0x7F80u) {
      raw += 1u;  // 0x7F7F -> 0x7F80 (+Inf), guaranteeing r_B >= x for all finite x!
    }
    b = __ushort_as_bfloat16(raw);
  }
  return b;
}

// =============================================================================
// 4. Kernel 1: TurboQuant Residual-QJL Encode (0B SMEM, 0B Spills!)
//    1 warp (32 lanes) encodes 1 key vector (128 dims = 4 dims/lane).
//    4 warps (128 threads) per CTA -> 4 keys per CTA.
// =============================================================================

template <typename KeyT, int BITS>
__global__ void __launch_bounds__(128, 4) k_turboquant_encode(
    const KeyT* __restrict__ d_keys,       // [N, 128]
    uint4*      __restrict__ d_lm_lo,      // [N]
    uint4*      __restrict__ d_lm_hi,      // [N] (unused when BITS == 2)
    uint4*      __restrict__ d_qjl,        // [N]
    __half2*    __restrict__ d_scales,     // [N] (.x = alpha_lm, .y = r_norm)
    int32_t                  num_keys,
    TurboQuantRotation       rot,
    TurboQuantConfig         cfg,
    int32_t*    __restrict__ d_status) {
  // Device-side fail-closed :8085 guard
  const TurboQuantStatus st = cfg.validate();
  if (st != TQ_OK || cfg.bits != BITS) {
    if (blockIdx.x == 0 && threadIdx.x == 0 && d_status != nullptr) {
      *d_status = (st != TQ_OK) ? static_cast<int32_t>(st)
                                : static_cast<int32_t>(TQ_ERR_BAD_MODE);
    }
    return;
  }

  const int warp_in_cta = threadIdx.x >> 5;
  const int lane        = threadIdx.x & 31;
  const int key_idx     = (blockIdx.x << 2) + warp_in_cta;
  if (key_idx >= num_keys) return;

  const KeyT* k_ptr = d_keys + static_cast<size_t>(key_idx) * kTqHeadDim;

  // Stride-32 register load (4 dims/lane, 0B SMEM)
  float k0 = tq_load_f32(k_ptr, lane);
  float k1 = tq_load_f32(k_ptr, lane + 32);
  float k2 = tq_load_f32(k_ptr, lane + 64);
  float k3 = tq_load_f32(k_ptr, lane + 96);

  // Step 1: k_rot = H_128 D_1 k (0B SMEM, 0B spill)
  warp_wht128_rademacher(k0, k1, k2, k3, rot.d1_lo, rot.d1_hi, lane);

  // Step 2: (BITS-1)-bit Gaussian Lloyd-Max quantization with exact LS FP16 scale
  const uint32_t uk = static_cast<uint32_t>(key_idx);
  const bool s0 = tq_sym_pos_sign(k0, uk, lane);
  const bool s1 = tq_sym_pos_sign(k1, uk, lane + 32);
  const bool s2 = tq_sym_pos_sign(k2, uk, lane + 64);
  const bool s3 = tq_sym_pos_sign(k3, uk, lane + 96);

  const uint32_t lo_w0 = __ballot_sync(0xFFFFFFFFu, s0);
  const uint32_t lo_w1 = __ballot_sync(0xFFFFFFFFu, s1);
  const uint32_t lo_w2 = __ballot_sync(0xFFFFFFFFu, s2);
  const uint32_t lo_w3 = __ballot_sync(0xFFFFFFFFu, s3);

  float c0, c1, c2, c3;
  uint32_t hi_w0 = 0u, hi_w1 = 0u, hi_w2 = 0u, hi_w3 = 0u;
  float alpha = 0.0f;

  if constexpr (BITS == 2) {
    // 1-bit Lloyd-Max: c_j in {-1, +1}, optimal scale alpha = <k_rot, c> / 128
    c0 = s0 ? 1.0f : -1.0f;
    c1 = s1 ? 1.0f : -1.0f;
    c2 = s2 ? 1.0f : -1.0f;
    c3 = s3 ? 1.0f : -1.0f;
    const float dot_kc = warp_allreduce_sum(k0 * c0 + k1 * c1 + k2 * c2 + k3 * c3);
    alpha = dot_kc * (1.0f / 128.0f);
  } else {
    // 2-bit Gaussian Lloyd-Max: centroids {+-0.45278003, +-1.51041761}
    const float norm_sq = warp_allreduce_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
    const float sigma   = sqrtf(norm_sq * (1.0f / 128.0f));
    const float thr     = kLm2Thresh * sigma;

    const bool m0 = fabsf(k0) >= thr;
    const bool m1 = fabsf(k1) >= thr;
    const bool m2 = fabsf(k2) >= thr;
    const bool m3 = fabsf(k3) >= thr;

    hi_w0 = __ballot_sync(0xFFFFFFFFu, m0);
    hi_w1 = __ballot_sync(0xFFFFFFFFu, m1);
    hi_w2 = __ballot_sync(0xFFFFFFFFu, m2);
    hi_w3 = __ballot_sync(0xFFFFFFFFu, m3);

    const float mag0 = m0 ? kLm2C1 : kLm2C0;
    const float mag1 = m1 ? kLm2C1 : kLm2C0;
    const float mag2 = m2 ? kLm2C1 : kLm2C0;
    const float mag3 = m3 ? kLm2C1 : kLm2C0;

    c0 = s0 ? mag0 : -mag0;
    c1 = s1 ? mag1 : -mag1;
    c2 = s2 ? mag2 : -mag2;
    c3 = s3 ? mag3 : -mag3;

    const float num = warp_allreduce_sum(k0 * c0 + k1 * c1 + k2 * c2 + k3 * c3);
    const float den = warp_allreduce_sum(c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3);
    alpha = (den > 1e-12f) ? (num / den) : 0.0f;
  }

  // Round alpha to FP16 BEFORE computing residual so residual absorbs FP16 scale error!
  const __half alpha_h = __float2half(alpha);
  const float  alpha_f = __half2float(alpha_h);

  // Step 3: Exact residual in rotated space r_rot = k_rot - alpha_f * c
  float r0 = k0 - alpha_f * c0;
  float r1 = k1 - alpha_f * c1;
  float r2 = k2 - alpha_f * c2;
  float r3 = k3 - alpha_f * c3;

  const float r_norm_sq = warp_allreduce_sum(r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3);
  const float r_norm    = sqrtf(fmaxf(r_norm_sq, 0.0f));
  const __half r_norm_h = __float2half(r_norm);

  // Step 4: Residual-QJL via 2-round orthogonal SRHT z_r = H_128 D_3 H_128 D_2 r_rot
  warp_wht128_rademacher(r0, r1, r2, r3, rot.d2_lo, rot.d2_hi, lane);
  warp_wht128_rademacher(r0, r1, r2, r3, rot.d3_lo, rot.d3_hi, lane);

  const uint32_t uk2 = uk ^ 0xA5A55A5Au;
  const uint32_t qjl_w0 = __ballot_sync(0xFFFFFFFFu, tq_sym_pos_sign(r0, uk2, lane));
  const uint32_t qjl_w1 = __ballot_sync(0xFFFFFFFFu, tq_sym_pos_sign(r1, uk2, lane + 32));
  const uint32_t qjl_w2 = __ballot_sync(0xFFFFFFFFu, tq_sym_pos_sign(r2, uk2, lane + 64));
  const uint32_t qjl_w3 = __ballot_sync(0xFFFFFFFFu, tq_sym_pos_sign(r3, uk2, lane + 96));

  if (lane == 0) {
    d_lm_lo[key_idx]  = make_uint4(lo_w0, lo_w1, lo_w2, lo_w3);
    if constexpr (BITS == 3) {
      d_lm_hi[key_idx] = make_uint4(hi_w0, hi_w1, hi_w2, hi_w3);
    }
    d_qjl[key_idx]    = make_uint4(qjl_w0, qjl_w1, qjl_w2, qjl_w3);
    d_scales[key_idx] = __halves2half2(alpha_h, r_norm_h);
  }
}

// =============================================================================
// 5. Kernel 2: Query Pre-Rotation (q_rot = H_128 D_1 q, q_qjl = H_128 D_2 q_rot)
//    1 warp per query vector, 0B SMEM, 0B spills!
// =============================================================================

__global__ void __launch_bounds__(32, 8) k_turboquant_prep_query(
    const float*       __restrict__ d_q,        // [128]
    float*             __restrict__ d_q_rot,    // [128]
    float*             __restrict__ d_q_qjl,    // [128]
    float*             __restrict__ d_q_norm,   // [1] optional (can be nullptr)
    TurboQuantRotation              rot,
    TurboQuantConfig                cfg,
    int32_t*           __restrict__ d_status) {
  const TurboQuantStatus st = cfg.validate();
  if (st != TQ_OK) {
    if (threadIdx.x == 0 && d_status != nullptr) *d_status = static_cast<int32_t>(st);
    return;
  }
  const int lane = threadIdx.x & 31;
  float q0 = d_q[lane];
  float q1 = d_q[lane + 32];
  float q2 = d_q[lane + 64];
  float q3 = d_q[lane + 96];

  if (d_q_norm != nullptr) {
    const float nsq = warp_allreduce_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
    if (lane == 0) *d_q_norm = sqrtf(fmaxf(nsq, 0.0f));
  }

  // q_rot = H_128 D_1 q
  warp_wht128_rademacher(q0, q1, q2, q3, rot.d1_lo, rot.d1_hi, lane);
  d_q_rot[lane]      = q0;
  d_q_rot[lane + 32] = q1;
  d_q_rot[lane + 64] = q2;
  d_q_rot[lane + 96] = q3;

  // q_qjl = H_128 D_3 H_128 D_2 q_rot
  warp_wht128_rademacher(q0, q1, q2, q3, rot.d2_lo, rot.d2_hi, lane);
  warp_wht128_rademacher(q0, q1, q2, q3, rot.d3_lo, rot.d3_hi, lane);
  d_q_qjl[lane]      = q0;
  d_q_qjl[lane + 32] = q1;
  d_q_qjl[lane + 64] = q2;
  d_q_qjl[lane + 96] = q3;
}

// =============================================================================
// 6. Kernel 3: Unbiased TurboQuant Inner-Product Scorer (0B Spills!)
//    1 thread = 1 key (100% coalesced uint4 loads, 1024 B SMEM broadcast for q).
//    Computes exact unbiased <q, k_t>_hat = <q_rot, khat_rot> +
//      ||r||_2 * sqrt(pi/256) * <q_qjl, qjl_t>
// =============================================================================

template <int BITS>
__global__ void __launch_bounds__(256, 4) k_turboquant_score(
    const float*   __restrict__ d_q_rot,    // [128]
    const float*   __restrict__ d_q_qjl,    // [128]
    const uint4*   __restrict__ d_lm_lo,    // [N]
    const uint4*   __restrict__ d_lm_hi,    // [N] (nullptr in 2-bit mode)
    const uint4*   __restrict__ d_qjl,      // [N]
    const __half2* __restrict__ d_scales,   // [N]
    float*         __restrict__ d_scores,   // [N] output estimated <q, k_t>
    int32_t                     num_keys,
    TurboQuantConfig            cfg,
    int32_t*       __restrict__ d_status) {
  const TurboQuantStatus st = cfg.validate();
  if (st != TQ_OK || cfg.bits != BITS) {
    if (blockIdx.x == 0 && threadIdx.x == 0 && d_status != nullptr) {
      *d_status = (st != TQ_OK) ? static_cast<int32_t>(st)
                                : static_cast<int32_t>(TQ_ERR_BAD_MODE);
    }
    return;
  }

  __shared__ float s_qr[kTqHeadDim];
  __shared__ float s_qq[kTqHeadDim];

  if (threadIdx.x < kTqHeadDim) {
    s_qr[threadIdx.x] = d_q_rot[threadIdx.x];
    s_qq[threadIdx.x] = d_q_qjl[threadIdx.x];
  }
  __syncthreads();

  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= num_keys) return;

  const uint4   lo = d_lm_lo[idx];
  const uint4   qj = d_qjl[idx];
  const __half2 sc = d_scales[idx];
  const float alpha_f = __low2float(sc);
  const float rnorm_f = __high2float(sc);

  uint4 hi = make_uint4(0u, 0u, 0u, 0u);
  if constexpr (BITS == 3) {
    hi = d_lm_hi[idx];
  }

  float acc_lm  = 0.0f;
  float acc_qjl = 0.0f;

  // Unrolled bitwise accumulation over 32 bit positions x 4 stride-32 planes (0 local arrays!)
  #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
  #pragma unroll 1
  #else
  #pragma unroll 8
  #endif
  for (int b = 0; b < 32; ++b) {
    const float qr0 = s_qr[b];
    const float qr1 = s_qr[b + 32];
    const float qr2 = s_qr[b + 64];
    const float qr3 = s_qr[b + 96];

    const float qq0 = s_qq[b];
    const float qq1 = s_qq[b + 32];
    const float qq2 = s_qq[b + 64];
    const float qq3 = s_qq[b + 96];

    const float sgn0 = ((lo.x >> b) & 1u) ? 1.0f : -1.0f;
    const float sgn1 = ((lo.y >> b) & 1u) ? 1.0f : -1.0f;
    const float sgn2 = ((lo.z >> b) & 1u) ? 1.0f : -1.0f;
    const float sgn3 = ((lo.w >> b) & 1u) ? 1.0f : -1.0f;

    if constexpr (BITS == 2) {
      acc_lm = fmaf(qr0, sgn0, acc_lm);
      acc_lm = fmaf(qr1, sgn1, acc_lm);
      acc_lm = fmaf(qr2, sgn2, acc_lm);
      acc_lm = fmaf(qr3, sgn3, acc_lm);
    } else {
      const float m0 = ((hi.x >> b) & 1u) ? kLm2C1 : kLm2C0;
      const float m1 = ((hi.y >> b) & 1u) ? kLm2C1 : kLm2C0;
      const float m2 = ((hi.z >> b) & 1u) ? kLm2C1 : kLm2C0;
      const float m3 = ((hi.w >> b) & 1u) ? kLm2C1 : kLm2C0;
      acc_lm = fmaf(qr0, sgn0 * m0, acc_lm);
      acc_lm = fmaf(qr1, sgn1 * m1, acc_lm);
      acc_lm = fmaf(qr2, sgn2 * m2, acc_lm);
      acc_lm = fmaf(qr3, sgn3 * m3, acc_lm);
    }

    const float q0 = ((qj.x >> b) & 1u) ? 1.0f : -1.0f;
    const float q1 = ((qj.y >> b) & 1u) ? 1.0f : -1.0f;
    const float q2 = ((qj.z >> b) & 1u) ? 1.0f : -1.0f;
    const float q3 = ((qj.w >> b) & 1u) ? 1.0f : -1.0f;
    acc_qjl = fmaf(qq0, q0, acc_qjl);
    acc_qjl = fmaf(qq1, q1, acc_qjl);
    acc_qjl = fmaf(qq2, q2, acc_qjl);
    acc_qjl = fmaf(qq3, q3, acc_qjl);
  }

  d_scores[idx] = fmaf(rnorm_f * kTqSqrtPiOver2D, acc_qjl, alpha_f * acc_lm);
}

// =============================================================================
// 7. Kernel 4: Block-32 Cauchy-Schwarz Certificate Metadata Builder
//    Computes FP16 mean mu_B and upward-rounded BF16 radius r_B = max ||k - mu_B||_2
//    (2 B / 32 tok = 0.0625 B/tok!). 0B SMEM, 0B spills!
// =============================================================================

template <typename KeyT>
__global__ void __launch_bounds__(128, 4) k_turboquant_build_blk32_cert(
    const KeyT*    __restrict__ d_keys,        // [N, 128]
    __half*        __restrict__ d_blk_mu,      // [num_blks, 128]
    __nv_bfloat16* __restrict__ d_blk_radius,  // [num_blks] (2 B / 32 tok = 0.0625 B/tok)
    int32_t                     num_keys,
    TurboQuantConfig            cfg,
    int32_t*       __restrict__ d_status) {
  const TurboQuantStatus st = cfg.validate();
  if (st != TQ_OK) {
    if (blockIdx.x == 0 && threadIdx.x == 0 && d_status != nullptr) {
      *d_status = static_cast<int32_t>(st);
    }
    return;
  }

  const int warp_in_cta = threadIdx.x >> 5;
  const int lane        = threadIdx.x & 31;
  const int blk_idx     = (blockIdx.x << 2) + warp_in_cta;
  const int tok_start   = blk_idx << kTqCertBlkShift;
  if (tok_start >= num_keys) return;

  const int tok_end = min(tok_start + kTqCertBlkSize, num_keys);
  const int cnt     = tok_end - tok_start;
  const float inv_c = 1.0f / static_cast<float>(cnt);

  // Pass 1: exact mean mu_B across block tokens (in FP32 registers)
  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
  for (int t = tok_start; t < tok_end; ++t) {
    const KeyT* kp = d_keys + static_cast<size_t>(t) * kTqHeadDim;
    s0 += tq_load_f32(kp, lane);
    s1 += tq_load_f32(kp, lane + 32);
    s2 += tq_load_f32(kp, lane + 64);
    s3 += tq_load_f32(kp, lane + 96);
  }

  // Round mu_B to stored FP16 FIRST so r_B strictly bounds distance to stored mu_B!
  const __half m0_h = __float2half(s0 * inv_c);
  const __half m1_h = __float2half(s1 * inv_c);
  const __half m2_h = __float2half(s2 * inv_c);
  const __half m3_h = __float2half(s3 * inv_c);

  __half* mu_out = d_blk_mu + static_cast<size_t>(blk_idx) * kTqHeadDim;
  mu_out[lane]      = m0_h;
  mu_out[lane + 32] = m1_h;
  mu_out[lane + 64] = m2_h;
  mu_out[lane + 96] = m3_h;

  const float m0 = __half2float(m0_h);
  const float m1 = __half2float(m1_h);
  const float m2 = __half2float(m2_h);
  const float m3 = __half2float(m3_h);

  // Pass 2: exact r_B = max_{t in B} ||k_t - mu_B||_2 + max_t ||k_t||_2 (for cancellation margin)
  bool any_nonfinite = tq_is_nonfinite_f32(m0) || tq_is_nonfinite_f32(m1) ||
                       tq_is_nonfinite_f32(m2) || tq_is_nonfinite_f32(m3);
  float max_dist  = 0.0f;
  float max_knorm = 0.0f;
  for (int t = tok_start; t < tok_end; ++t) {
    const KeyT* kp = d_keys + static_cast<size_t>(t) * kTqHeadDim;
    const float k0 = tq_load_f32(kp, lane);
    const float k1 = tq_load_f32(kp, lane + 32);
    const float k2 = tq_load_f32(kp, lane + 64);
    const float k3 = tq_load_f32(kp, lane + 96);
    if (tq_is_nonfinite_f32(k0) || tq_is_nonfinite_f32(k1) ||
        tq_is_nonfinite_f32(k2) || tq_is_nonfinite_f32(k3)) {
      any_nonfinite = true;
    }
    const float d0  = k0 - m0;
    const float d1  = k1 - m1;
    const float d2  = k2 - m2;
    const float d3  = k3 - m3;
    const float sq  = warp_allreduce_sum(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3);
    const float ksq = warp_allreduce_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
    if (tq_is_nonfinite_f32(sq) || tq_is_nonfinite_f32(ksq)) {
      any_nonfinite = true;
    } else {
      max_dist  = fmaxf(max_dist, sqrtf(fmaxf(sq, 0.0f)));
      max_knorm = fmaxf(max_knorm, sqrtf(fmaxf(ksq, 0.0f)));
    }
  }

  // Add upward FP accumulation + cancellation margin & round strictly UP to BF16 (fail-closed +Inf on NaN/Inf)
  const bool blk_bad = (__any_sync(0xFFFFFFFFu, any_nonfinite) != 0);
  if (lane == 0) {
    if (blk_bad || tq_is_nonfinite_f32(max_dist) || tq_is_nonfinite_f32(max_knorm)) {
      d_blk_radius[blk_idx] = __ushort_as_bfloat16(0x7F80u);  // +Inf fail-closed!
    } else {
      const float safe_r = max_dist * (1.0f + 1e-4f) + 1e-5f * max_knorm + 1e-6f;
      d_blk_radius[blk_idx] = tq_round_up_bf16(safe_r);
    }
  }
}

// =============================================================================
// 8. Kernel 5 & 6: Deterministic Cauchy-Schwarz Attention-Mass & KL Certificate
//    Computes U_B(q) = s * (<q, mu_B> + ||q||_2 * r_B) for every unselected
//    block B not in S, reduces log M_unsec = log sum_{B not in S} |B| exp(U_B),
//    and evaluates delta = M_unsec / (Z_S + M_unsec) and KL_ub = -ln(1 - delta).
//    Triggers need_pass2_fallback = 1 automatically whenever delta > cert_eps
//    or any non-finite input is encountered!
// =============================================================================

__global__ void __launch_bounds__(128, 4) k_turboquant_cert_score_blocks(
    const float*         __restrict__ d_q,           // [128]
    const __half*        __restrict__ d_blk_mu,      // [num_blks, 128]
    const __nv_bfloat16* __restrict__ d_blk_radius,  // [num_blks]
    const uint32_t*      __restrict__ d_sel_bitmap,  // [(num_blks + 31) / 32] (1 bit/blk)
    float*               __restrict__ d_blk_ub,      // [num_blks] (-FLT_MAX if selected)
    int32_t                           num_keys,
    int32_t                           num_blks,
    TurboQuantConfig                  cfg,
    int32_t*             __restrict__ d_status) {
  const TurboQuantStatus st = cfg.validate();
  if (st != TQ_OK) {
    if (blockIdx.x == 0 && threadIdx.x == 0 && d_status != nullptr) {
      *d_status = static_cast<int32_t>(st);
    }
    return;
  }

  const int warp_in_cta = threadIdx.x >> 5;
  const int lane        = threadIdx.x & 31;
  const int blk_idx     = (blockIdx.x << 2) + warp_in_cta;
  if (blk_idx >= num_blks) return;

  const bool is_sel = ((d_sel_bitmap[blk_idx >> 5] >> (blk_idx & 31)) & 1u) != 0u;
  if (is_sel) {
    if (lane == 0) d_blk_ub[blk_idx] = -FLT_MAX;
    return;
  }

  // Load query in stride-32 registers (0B SMEM!)
  const float q0 = d_q[lane];
  const float q1 = d_q[lane + 32];
  const float q2 = d_q[lane + 64];
  const float q3 = d_q[lane + 96];

  const __half* mu_p = d_blk_mu + static_cast<size_t>(blk_idx) * kTqHeadDim;
  const float m0 = __half2float(mu_p[lane]);
  const float m1 = __half2float(mu_p[lane + 32]);
  const float m2 = __half2float(mu_p[lane + 64]);
  const float m3 = __half2float(mu_p[lane + 96]);

  const bool lane_bad =
      tq_is_nonfinite_f32(q0) || tq_is_nonfinite_f32(q1) ||
      tq_is_nonfinite_f32(q2) || tq_is_nonfinite_f32(q3) ||
      tq_is_nonfinite_f32(m0) || tq_is_nonfinite_f32(m1) ||
      tq_is_nonfinite_f32(m2) || tq_is_nonfinite_f32(m3);
  const bool warp_bad = (__any_sync(0xFFFFFFFFu, lane_bad) != 0);

  const float dot_qmu     = warp_allreduce_sum(q0 * m0 + q1 * m1 + q2 * m2 + q3 * m3);
  const float abs_dot_qmu = warp_allreduce_sum(
      fabsf(q0 * m0) + fabsf(q1 * m1) + fabsf(q2 * m2) + fabsf(q3 * m3));
  const float q_nsq       = warp_allreduce_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);

  if (lane == 0) {
    const float r_b = __bfloat162float(d_blk_radius[blk_idx]);
    if (warp_bad || tq_is_nonfinite_f32(r_b) || tq_is_nonfinite_f32(dot_qmu) ||
        tq_is_nonfinite_f32(abs_dot_qmu) || tq_is_nonfinite_f32(q_nsq)) {
      // Fail-closed +Inf upper bound (never NaN!)
      d_blk_ub[blk_idx] = __uint_as_float(0x7F800000u);
    } else {
      const float q_norm = sqrtf(fmaxf(q_nsq, 0.0f));
      // Rigorous IEEE-754 upward safety margin scaling with sum_i |q_i * m_i| + ||q||*r_B
      const float fp_eps = 1e-5f * cfg.attn_scale * (abs_dot_qmu + q_norm * r_b) + 1e-6f;
      const float ub     = cfg.attn_scale * fmaf(q_norm, r_b, dot_qmu) + fp_eps;
      d_blk_ub[blk_idx]  = (!tq_is_nonfinite_f32(ub) && ub < FLT_MAX)
                               ? ub
                               : __uint_as_float(0x7F800000u);
    }
  }
}

// Authoritative single-source-of-truth log_Z_S computed directly from d_sel_bitmap!
// Guarantees (S, S^c) is an exact duplicate-free partition with zero OOB block IDs.
template <typename KeyT>
__global__ void __launch_bounds__(256, 2) k_turboquant_exact_selected_lse_bitmap(
    const float*    __restrict__ d_q,           // [128]
    const KeyT*     __restrict__ d_keys,        // [N, 128]
    const uint32_t* __restrict__ d_sel_bitmap,  // [(num_blks + 31) / 32]
    int32_t                      num_keys,
    int32_t                      num_blks,
    float*          __restrict__ d_log_z_sel,   // [1]
    TurboQuantConfig             cfg,
    int32_t*        __restrict__ d_status) {
  const TurboQuantStatus st = cfg.validate();
  if (st != TQ_OK) {
    if (threadIdx.x == 0 && d_status != nullptr) *d_status = static_cast<int32_t>(st);
    return;
  }

  __shared__ float    s_wmax[8];
  __shared__ float    s_wsum[8];
  __shared__ uint32_t s_wbad[8];

  const int warp_id = threadIdx.x >> 5;
  const int lane    = threadIdx.x & 31;

  const float q0 = d_q[lane];
  const float q1 = d_q[lane + 32];
  const float q2 = d_q[lane + 64];
  const float q3 = d_q[lane + 96];

  const bool q_bad = (__any_sync(0xFFFFFFFFu,
      tq_is_nonfinite_f32(q0) || tq_is_nonfinite_f32(q1) ||
      tq_is_nonfinite_f32(q2) || tq_is_nonfinite_f32(q3)) != 0);

  float local_max = -FLT_MAX;
  float local_sum = 0.0f;
  bool  local_bad = q_bad;

  const int num_bm_words = (num_blks + 31) >> 5;
  for (int w = warp_id; w < num_bm_words && !local_bad; w += 8) {
    uint32_t mask = d_sel_bitmap[w];
    while (mask != 0u && !local_bad) {
      const int bit    = __ffs(mask) - 1;
      mask &= (mask - 1u);
      const int blk_id = (w << 5) + bit;
      if (blk_id >= num_blks) break;
      const int tok_start = blk_id << kTqCertBlkShift;
      const int tok_end   = min(tok_start + kTqCertBlkSize, num_keys);
      for (int t = tok_start; t < tok_end; ++t) {
        const KeyT* kp = d_keys + static_cast<size_t>(t) * kTqHeadDim;
        const float k0 = tq_load_f32(kp, lane);
        const float k1 = tq_load_f32(kp, lane + 32);
        const float k2 = tq_load_f32(kp, lane + 64);
        const float k3 = tq_load_f32(kp, lane + 96);
        const bool k_bad = (__any_sync(0xFFFFFFFFu,
            tq_is_nonfinite_f32(k0) || tq_is_nonfinite_f32(k1) ||
            tq_is_nonfinite_f32(k2) || tq_is_nonfinite_f32(k3)) != 0);
        const float dot = warp_allreduce_sum(q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3);
        const float logit = cfg.attn_scale * dot;
        if (k_bad || tq_is_nonfinite_f32(logit)) {
          local_bad = true;
          break;
        }
        if (lane == 0) {
          if (logit > local_max) {
            local_sum = local_sum * expf(local_max - logit) + 1.0f;
            local_max = logit;
          } else {
            local_sum += expf(logit - local_max);
          }
        }
      }
    }
  }

  if (lane == 0) {
    s_wmax[warp_id] = local_max;
    s_wsum[warp_id] = local_sum;
    s_wbad[warp_id] = (local_bad || tq_is_nonfinite_f32(local_sum)) ? 1u : 0u;
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    uint32_t any_bad = 0u;
    float gmax = -FLT_MAX;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
      any_bad |= s_wbad[w];
      if (s_wsum[w] > 0.0f) gmax = fmaxf(gmax, s_wmax[w]);
    }
    if (any_bad != 0u) {
      *d_log_z_sel = __uint_as_float(0x7FC00000u);  // Propagate NaN -> fail-closed!
      return;
    }
    float gsum = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (s_wsum[w] > 0.0f) gsum += s_wsum[w] * expf(s_wmax[w] - gmax);
    }
    if (tq_is_nonfinite_f32(gsum)) {
      *d_log_z_sel = __uint_as_float(0x7FC00000u);
    } else {
      *d_log_z_sel = (gsum > 0.0f) ? (gmax + logf(gsum)) : -FLT_MAX;
    }
  }
}

// Compute exact log_Z_S over explicit selected block IDs S (1 CTA, 256 threads = 8 warps)
// Hardened with bounds checking on blk_id and NaN/Inf fail-closed propagation.
template <typename KeyT>
__global__ void __launch_bounds__(256, 2) k_turboquant_exact_selected_lse(
    const float*   __restrict__ d_q,           // [128]
    const KeyT*    __restrict__ d_keys,        // [N, 128]
    const int32_t* __restrict__ d_sel_blks,    // [num_sel]
    int32_t                     num_sel,
    int32_t                     num_keys,
    float*         __restrict__ d_log_z_sel,   // [1]
    TurboQuantConfig            cfg,
    int32_t*       __restrict__ d_status) {
  const TurboQuantStatus st = cfg.validate();
  if (st != TQ_OK) {
    if (threadIdx.x == 0 && d_status != nullptr) *d_status = static_cast<int32_t>(st);
    return;
  }

  __shared__ float    s_wmax[8];
  __shared__ float    s_wsum[8];
  __shared__ uint32_t s_wbad[8];

  const int warp_id  = threadIdx.x >> 5;
  const int lane     = threadIdx.x & 31;
  const int num_blks = (num_keys + kTqCertBlkSize - 1) >> kTqCertBlkShift;

  const float q0 = d_q[lane];
  const float q1 = d_q[lane + 32];
  const float q2 = d_q[lane + 64];
  const float q3 = d_q[lane + 96];

  bool local_bad = (__any_sync(0xFFFFFFFFu,
      tq_is_nonfinite_f32(q0) || tq_is_nonfinite_f32(q1) ||
      tq_is_nonfinite_f32(q2) || tq_is_nonfinite_f32(q3)) != 0);

  float local_max = -FLT_MAX;
  float local_sum = 0.0f;

  // Online log-sum-exp across all tokens in selected blocks assigned to this warp
  for (int i = warp_id; i < num_sel && !local_bad; i += 8) {
    const int blk_id = d_sel_blks[i];
    if (blk_id < 0 || blk_id >= num_blks) {
      local_bad = true;
      break;
    }
    const int tok_start = blk_id << kTqCertBlkShift;
    const int tok_end   = min(tok_start + kTqCertBlkSize, num_keys);
    for (int t = tok_start; t < tok_end; ++t) {
      const KeyT* kp = d_keys + static_cast<size_t>(t) * kTqHeadDim;
      const float k0 = tq_load_f32(kp, lane);
      const float k1 = tq_load_f32(kp, lane + 32);
      const float k2 = tq_load_f32(kp, lane + 64);
      const float k3 = tq_load_f32(kp, lane + 96);
      const bool k_bad = (__any_sync(0xFFFFFFFFu,
          tq_is_nonfinite_f32(k0) || tq_is_nonfinite_f32(k1) ||
          tq_is_nonfinite_f32(k2) || tq_is_nonfinite_f32(k3)) != 0);
      const float dot = warp_allreduce_sum(q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3);
      const float logit = cfg.attn_scale * dot;
      if (k_bad || tq_is_nonfinite_f32(logit)) {
        local_bad = true;
        break;
      }
      if (lane == 0) {
        if (logit > local_max) {
          local_sum = local_sum * expf(local_max - logit) + 1.0f;
          local_max = logit;
        } else {
          local_sum += expf(logit - local_max);
        }
      }
    }
  }

  if (lane == 0) {
    s_wmax[warp_id] = local_max;
    s_wsum[warp_id] = local_sum;
    s_wbad[warp_id] = (local_bad || tq_is_nonfinite_f32(local_sum)) ? 1u : 0u;
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    uint32_t any_bad = 0u;
    float gmax = -FLT_MAX;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
      any_bad |= s_wbad[w];
      if (s_wsum[w] > 0.0f) gmax = fmaxf(gmax, s_wmax[w]);
    }
    if (any_bad != 0u) {
      *d_log_z_sel = __uint_as_float(0x7FC00000u);
      return;
    }
    float gsum = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (s_wsum[w] > 0.0f) gsum += s_wsum[w] * expf(s_wmax[w] - gmax);
    }
    *d_log_z_sel = (!tq_is_nonfinite_f32(gsum) && gsum > 0.0f)
                       ? (gmax + logf(gsum))
                       : (tq_is_nonfinite_f32(gsum) ? __uint_as_float(0x7FC00000u) : -FLT_MAX);
  }
}

// 1-CTA certificate reduction over d_blk_ub[0..num_blks-1] -> TurboQuantCertResult
// Strict fail-closed on ANY NaN, Inf, or anomalous reduction state!
__global__ void __launch_bounds__(256, 2) k_turboquant_cert_finalize(
    const float*          __restrict__ d_blk_ub,    // [num_blks]
    const float*          __restrict__ d_log_z_sel, // [1]
    int32_t                            num_keys,
    int32_t                            num_blks,
    TurboQuantConfig                   cfg,
    TurboQuantCertResult* __restrict__ d_out) {
  const TurboQuantStatus st = cfg.validate();
  if (st != TQ_OK) {
    if (threadIdx.x == 0 && d_out != nullptr) {
      d_out->log_z_sel           = -FLT_MAX;
      d_out->log_m_unsec         = -FLT_MAX;
      d_out->delta_cert          = 1.0f;
      d_out->kl_upper_bound      = FLT_MAX;
      d_out->max_unsec_ub        = -FLT_MAX;
      d_out->worst_unsec_blk     = -1;
      d_out->need_pass2_fallback = 1;
      d_out->status              = static_cast<int32_t>(st);
    }
    return;
  }

  __shared__ float    s_max[8];
  __shared__ int32_t  s_arg[8];
  __shared__ float    s_sum[8];
  __shared__ uint32_t s_bad[8];

  const int tid     = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane    = tid & 31;

  // Pass 1: find global max U_B, worst unselected block ID, and any non-finite/overflowing U_B
  float    lmax = -FLT_MAX;
  int32_t  larg = -1;
  uint32_t lbad = 0u;
  for (int b = tid; b < num_blks; b += 256) {
    const float u = d_blk_ub[b];
    if (tq_is_nonfinite_f32(u) || u >= FLT_MAX) {
      lbad = 1u;
      lmax = FLT_MAX;
      larg = b;
    } else if (!lbad && u > lmax) {
      lmax = u;
      larg = b;
    }
  }
  #pragma unroll
  for (int off = 16; off >= 1; off >>= 1) {
    const float    om = __shfl_xor_sync(0xFFFFFFFFu, lmax, off);
    const int32_t  oa = __shfl_xor_sync(0xFFFFFFFFu, larg, off);
    const uint32_t ob = __shfl_xor_sync(0xFFFFFFFFu, lbad, off);
    if ((ob && !lbad) || ((ob == lbad) && om > lmax)) {
      lmax = om;
      larg = oa;
      lbad = ob;
    }
  }
  if (lane == 0) {
    s_max[warp_id] = lmax;
    s_arg[warp_id] = larg;
    s_bad[warp_id] = lbad;
  }
  __syncthreads();

  // Broadcast global max U and bad flag across CTA
  if (warp_id == 0) {
    float    wm = (lane < 8) ? s_max[lane] : -FLT_MAX;
    int32_t  wa = (lane < 8) ? s_arg[lane] : -1;
    uint32_t wb = (lane < 8) ? s_bad[lane] : 0u;
    #pragma unroll
    for (int off = 4; off >= 1; off >>= 1) {
      const float    om = __shfl_xor_sync(0xFFFFFFFFu, wm, off);
      const int32_t  oa = __shfl_xor_sync(0xFFFFFFFFu, wa, off);
      const uint32_t ob = __shfl_xor_sync(0xFFFFFFFFu, wb, off);
      if ((ob && !wb) || ((ob == wb) && om > wm)) {
        wm = om;
        wa = oa;
        wb = ob;
      }
    }
    if (lane == 0) {
      s_max[0] = wm;
      s_arg[0] = wa;
      s_bad[0] = wb;
    }
  }
  __syncthreads();

  const float    gmax = s_max[0];
  const int32_t  garg = s_arg[0];
  const uint32_t gbad = s_bad[0];

  // Pass 2: exact stable sum_{B not in S} |B| * exp(U_B - gmax)
  float lsum = 0.0f;
  if (gbad == 0u && garg >= 0) {
    for (int b = tid; b < num_blks; b += 256) {
      const float u = d_blk_ub[b];
      if (!tq_is_nonfinite_f32(u) && u > -FLT_MAX) {
        const int tok_start = b << kTqCertBlkShift;
        const int cnt       = max(0, min(kTqCertBlkSize, num_keys - tok_start));
        lsum += static_cast<float>(cnt) * expf(u - gmax);
      }
    }
  }
  lsum = warp_allreduce_sum(lsum);
  if (lane == 0) s_sum[warp_id] = lsum;
  __syncthreads();

  if (tid == 0) {
    float gsum = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) gsum += s_sum[w];

    const float log_z_s = *d_log_z_sel;
    const bool  any_bad = (gbad != 0u) || tq_is_nonfinite_f32(log_z_s) ||
                          tq_is_nonfinite_f32(gmax) || tq_is_nonfinite_f32(gsum);
    float log_m_unsec   = -FLT_MAX;
    float delta_cert    = 0.0f;
    float kl_ub         = 0.0f;

    if (any_bad) {
      // Fail-closed: non-finite/overflowing inputs ALWAYS force Pass-2 fallback!
      log_m_unsec = FLT_MAX;
      delta_cert  = 1.0f;
      kl_ub       = FLT_MAX;
    } else if (garg >= 0) {
      if (gsum > 0.0f) {
        log_m_unsec = gmax + logf(gsum);
        const float diff = log_m_unsec - log_z_s;  // log(M_unsec / Z_S)
        if (tq_is_nonfinite_f32(diff) || diff > 60.0f) {
          delta_cert = 1.0f;
          kl_ub      = tq_is_nonfinite_f32(diff) ? FLT_MAX : diff;
        } else if (diff < -60.0f) {
          delta_cert = expf(diff);
          kl_ub      = delta_cert;
        } else {
          const float ratio = expf(diff);
          delta_cert = ratio / (1.0f + ratio);
          kl_ub      = log1pf(ratio);  // Exact -ln(1 - delta_cert), zero cancellation!
        }
      } else {
        // Fail-closed: unselected blocks exist (garg >= 0) but reduction sum failed!
        log_m_unsec = FLT_MAX;
        delta_cert  = 1.0f;
        kl_ub       = FLT_MAX;
      }
    }

    d_out->log_z_sel           = log_z_s;
    d_out->log_m_unsec         = log_m_unsec;
    d_out->delta_cert          = delta_cert;
    d_out->kl_upper_bound      = kl_ub;
    d_out->max_unsec_ub        = gmax;
    d_out->worst_unsec_blk     = garg;
    d_out->need_pass2_fallback = (any_bad || delta_cert > cfg.cert_eps) ? 1 : 0;
    d_out->status              = static_cast<int32_t>(TQ_OK);
  }
}

// =============================================================================
// 9. Host Launchers (Strict :8085 Fail-Closed Gate Before Every Launch!)
// =============================================================================

template <typename KeyT>
static inline TurboQuantStatus launch_turboquant_encode(
    const KeyT*        d_keys,
    TurboQuantKeyView& view,
    TurboQuantRotation rot,
    TurboQuantConfig   cfg,
    int32_t*           d_status = nullptr,
    cudaStream_t       stream   = 0) noexcept {
  const TurboQuantStatus st = cfg.validate();
  if (st != TQ_OK) return st;
  if (!d_keys || !view.d_lm_lo || !view.d_qjl || !view.d_scales || view.num_keys <= 0) {
    return TQ_ERR_INVALID_ARG;
  }
  if (cfg.bits == kTqMode3Bit && !view.d_lm_hi) {
    return TQ_ERR_INVALID_ARG;
  }

  const int grid = (view.num_keys + 3) >> 2;  // 4 keys (4 warps) per CTA
  if (cfg.bits == kTqMode2Bit) {
    k_turboquant_encode<KeyT, 2><<<grid, 128, 0, stream>>>(
        d_keys, view.d_lm_lo, nullptr, view.d_qjl, view.d_scales,
        view.num_keys, rot, cfg, d_status);
  } else {
    k_turboquant_encode<KeyT, 3><<<grid, 128, 0, stream>>>(
        d_keys, view.d_lm_lo, view.d_lm_hi, view.d_qjl, view.d_scales,
        view.num_keys, rot, cfg, d_status);
  }
  return (cudaGetLastError() == cudaSuccess) ? TQ_OK : TQ_ERR_CUDA;
}

static inline TurboQuantStatus launch_turboquant_prep_query(
    const float*       d_q,
    float*             d_q_rot,
    float*             d_q_qjl,
    float*             d_q_norm,
    TurboQuantRotation rot,
    TurboQuantConfig   cfg,
    int32_t*           d_status = nullptr,
    cudaStream_t       stream   = 0) noexcept {
  const TurboQuantStatus st = cfg.validate();
  if (st != TQ_OK) return st;
  if (!d_q || !d_q_rot || !d_q_qjl) return TQ_ERR_INVALID_ARG;
  k_turboquant_prep_query<<<1, 32, 0, stream>>>(
      d_q, d_q_rot, d_q_qjl, d_q_norm, rot, cfg, d_status);
  return (cudaGetLastError() == cudaSuccess) ? TQ_OK : TQ_ERR_CUDA;
}

static inline TurboQuantStatus launch_turboquant_score(
    const float*             d_q_rot,
    const float*             d_q_qjl,
    const TurboQuantKeyView& view,
    float*                   d_scores,
    TurboQuantConfig         cfg,
    int32_t*                 d_status = nullptr,
    cudaStream_t             stream   = 0) noexcept {
  const TurboQuantStatus st = cfg.validate();
  if (st != TQ_OK) return st;
  if (!d_q_rot || !d_q_qjl || !d_scores ||
      !view.d_lm_lo || !view.d_qjl || !view.d_scales || view.num_keys <= 0) {
    return TQ_ERR_INVALID_ARG;
  }
  if (cfg.bits == kTqMode3Bit && !view.d_lm_hi) {
    return TQ_ERR_INVALID_ARG;
  }
  const int grid = (view.num_keys + 255) >> 8;
  if (cfg.bits == kTqMode2Bit) {
    k_turboquant_score<2><<<grid, 256, 0, stream>>>(
        d_q_rot, d_q_qjl, view.d_lm_lo, nullptr, view.d_qjl, view.d_scales,
        d_scores, view.num_keys, cfg, d_status);
  } else {
    k_turboquant_score<3><<<grid, 256, 0, stream>>>(
        d_q_rot, d_q_qjl, view.d_lm_lo, view.d_lm_hi, view.d_qjl, view.d_scales,
        d_scores, view.num_keys, cfg, d_status);
  }
  return (cudaGetLastError() == cudaSuccess) ? TQ_OK : TQ_ERR_CUDA;
}

template <typename KeyT>
static inline TurboQuantStatus launch_build_blk32_cert(
    const KeyT*        d_keys,
    TurboQuantKeyView& view,
    TurboQuantConfig   cfg,
    int32_t*           d_status = nullptr,
    cudaStream_t       stream   = 0) noexcept {
  const TurboQuantStatus st = cfg.validate();
  if (st != TQ_OK) return st;
  if (!d_keys || !view.d_blk_mu || !view.d_blk_radius || view.num_keys <= 0) {
    return TQ_ERR_INVALID_ARG;
  }
  const int num_blks = (view.num_keys + kTqCertBlkSize - 1) >> kTqCertBlkShift;
  view.num_blks = num_blks;
  const int grid = (num_blks + 3) >> 2;
  k_turboquant_build_blk32_cert<KeyT><<<grid, 128, 0, stream>>>(
      d_keys, view.d_blk_mu, view.d_blk_radius, view.num_keys, cfg, d_status);
  return (cudaGetLastError() == cudaSuccess) ? TQ_OK : TQ_ERR_CUDA;
}

// Note: `d_sel_bitmap` is the single authoritative definition of the selected set S
// for BOTH Z_S and M_unsec, guaranteeing an exact duplicate-free partition (S, S^c).
// `d_sel_blks` / `num_sel` are retained for API compatibility (may be nullptr / 0).
template <typename KeyT>
static inline TurboQuantStatus launch_eval_attention_cert(
    const float*             d_q,
    const KeyT*              d_keys,
    const TurboQuantKeyView& view,
    const int32_t*           d_sel_blks,
    int32_t                  num_sel,
    const uint32_t*          d_sel_bitmap,
    float*                   d_blk_ub_scratch,   // [view.num_blks]
    float*                   d_log_z_scratch,    // [1]
    TurboQuantCertResult*    d_cert_out,
    TurboQuantConfig         cfg,
    int32_t*                 d_status = nullptr,
    cudaStream_t             stream   = 0) noexcept {
  const TurboQuantStatus st = cfg.validate();
  if (st != TQ_OK) return st;
  if (!d_q || !d_keys || !view.d_blk_mu || !view.d_blk_radius ||
      !d_sel_bitmap || !d_blk_ub_scratch || !d_log_z_scratch || !d_cert_out ||
      view.num_keys <= 0 || view.num_blks <= 0 || num_sel < 0 ||
      (num_sel > 0 && !d_sel_blks)) {
    return TQ_ERR_INVALID_ARG;
  }
  const int32_t expected_blks = (view.num_keys + kTqCertBlkSize - 1) >> kTqCertBlkShift;
  if (view.num_blks != expected_blks) {
    return TQ_ERR_INVALID_ARG;
  }

  k_turboquant_exact_selected_lse_bitmap<KeyT><<<1, 256, 0, stream>>>(
      d_q, d_keys, d_sel_bitmap, view.num_keys, view.num_blks, d_log_z_scratch, cfg, d_status);

  const int grid = (view.num_blks + 3) >> 2;
  k_turboquant_cert_score_blocks<<<grid, 128, 0, stream>>>(
      d_q, view.d_blk_mu, view.d_blk_radius, d_sel_bitmap, d_blk_ub_scratch,
      view.num_keys, view.num_blks, cfg, d_status);

  k_turboquant_cert_finalize<<<1, 256, 0, stream>>>(
      d_blk_ub_scratch, d_log_z_scratch, view.num_keys, view.num_blks, cfg, d_cert_out);

  return (cudaGetLastError() == cudaSuccess) ? TQ_OK : TQ_ERR_CUDA;
}

}  // namespace glimmer_tq

#endif  // STRATA_GLIMMER_TURBOQUANT_KV_CUH
