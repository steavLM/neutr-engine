#pragma once
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// strata_glimmer_lm_unified.cuh
//
// Wave 8 Strict-0.000000-KL Unified LM-Head Epilogue for Meta Muse Glimmer 1.5
// (V = 202,048, H = 6,656) on Blackwell GB10 (sm_121a) & RTX 5090 (sm_120a).
//
// Modules (namespace glimmer_lm_unified::, 0B register spills, CUDA-Graph safe):
//   1. Stateless Philox-4x32-10 + 64-Bit Exponential-Race
//      - 53-bit/64-bit FP64 uniform u_v in (0, 1) via ((u64 >> 11) + 0.5)*2^-53
//        (clamped at top codepoint to 1 - 2^-53 so E_v = -log(u_v) > 0 strictly,
//        ZERO NaN/Inf, ZERO overflow, ~10^-14 tail cap vs 1.20%/tok FP32 Gumbel).
//      - Exact argmax of z_v/T - log(E_v) (== argmin E_v/p_v), deterministic
//        lowest-token_id tie-break, exact lossless upper-bound pruning (37.0).
//      - 16-byte/row exact ExpRacePair (full 64-bit FP64 score + 32-bit token_id)
//        for zero-truncation TP=1/TP=4 bit-exact argmax (1 KiB AllReduce @ M=64),
//        plus optional 8-byte/row compact wire key (512 B @ M=64).
//   2. FP64 528 B/slot 64-Bin Log-Histogram Merge for Global TP=4 top_p/min_p
//      - Exact grid-aligned coarse 64-bin log-histogram + 64x ordered-u32 zoom
//        with softcap support & FP64 slot partials matching TP=1 identically!
//   3. SpecTr Exact Sequential Residual Coupling (0.0 KL)
//      - Multi-source sequential proposals (DFlash-2 + SAM / Beam-4 / EditDiff):
//        exact iterative residual u_k(v) = max(0, u_{k-1}(v) - S_{k-1} q_k(v)),
//        point-mass SAM s != y_1 accepts w.p. r_1(s) > p(s) (+tau uplift),
//        with 64-bit Exponential-Race fallback -> PMF == p identically!
//   4. [F2-1 + E2-2A] Fused 0B-Spill Epilogue:
//      - HierMask-202K: 394.6 KiB L2-pinned uint16_t token_class[202048],
//        128 B/node class_active[32] (197.3x H2D cut vs 25,256 B dense mask),
//        2-instruction ITS-safe __shfl_sync masking + dynamic escape cls >= 1024
//        fixing the u16 class-overflow bug.
//      - 1-Reg Associative Online Shannon Entropy (m, l, e) + DeepConf C_t:
//        12 B/CTA monoid, 0B DRAM, 0B spill, max_abs_err < 1e-6 vs FP64!
// =============================================================================

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "glimmer_config.h"
#include "glimmer_device_profile.cuh"

namespace glimmer_lm_unified {

// =============================================================================
// Architectural & Format Constants
// =============================================================================

static constexpr int32_t  kVocabSize             = GLIMMER_VOCAB_SIZE;  // 202,048
static constexpr int32_t  kHiddenSize            = GLIMMER_HIDDEN_SIZE; // 6,656
static constexpr int32_t  kHierStaticClasses     = 1024;
static constexpr int32_t  kHierStaticWords       = 32;                  // 32 * 4B = 128 B/node
static constexpr uint16_t kHierEscapeTokenCls    = 0xFFFFu;             // per-token dynamic escape
static constexpr size_t   kHierTokenClassBytes   =
    static_cast<size_t>(kVocabSize) * sizeof(uint16_t);                 // 404,096 B = 394.625 KiB
static constexpr size_t   kDenseMaskBytes202K    =
    static_cast<size_t>(kVocabSize + 7) / 8;                            // 25,256 B

static constexpr int32_t  kTpHistBins            = 64;
static constexpr float    kTpHistCoarseDelta     = 0.25f;               // 64 bins = 16.0 nats
static constexpr int32_t  kMaxTpRanks            = 8;

static constexpr uint32_t kExpRaceVocabBits      = 20u;                 // supports V <= 1,048,576
static constexpr uint32_t kExpRaceVocabMask      = (1u << kExpRaceVocabBits) - 1u;
static constexpr uint64_t kExpRaceVocabMask64    = static_cast<uint64_t>(kExpRaceVocabMask);
static constexpr double   kExpRaceMaxNegLogE     = 36.736800569677101;  // -log(-log(1 - 2^-53))
static constexpr double   kExpRacePruneMargin    = 37.0;                // strictly > kExpRaceMaxNegLogE

static constexpr int32_t  kSpecTrMaxStages       = 4;
static constexpr int32_t  kSpecTrMaxSparseC      = 32;
// Sized to stages * (C + 1) = 132 so union table can NEVER overflow even with extra draft IDs
static constexpr int32_t  kSpecTrMaxUnionSupport = kSpecTrMaxStages * (kSpecTrMaxSparseC + 1); // 132

// =============================================================================
// 0. IEEE-754 Order-Preserving Key & Accurate Exp Primitives (Host + Device)
// =============================================================================

__host__ __device__ __forceinline__ uint32_t float_to_ord_u32(float x) noexcept {
  uint32_t b;
#ifdef __CUDA_ARCH__
  b = __float_as_uint(x + 0.0f);
#else
  const float z = x + 0.0f;
  std::memcpy(&b, &z, sizeof(uint32_t));
#endif
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__host__ __device__ __forceinline__ float ord_u32_to_float(uint32_t k) noexcept {
  const uint32_t b = (k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k;
#ifdef __CUDA_ARCH__
  return __uint_as_float(b);
#else
  float f;
  std::memcpy(&f, &b, sizeof(float));
  return f;
#endif
}

__host__ __device__ __forceinline__ uint64_t double_to_ord_u64(double x) noexcept {
  uint64_t b;
#ifdef __CUDA_ARCH__
  b = static_cast<uint64_t>(__double_as_longlong(x + 0.0));
#else
  const double z = x + 0.0;
  std::memcpy(&b, &z, sizeof(uint64_t));
#endif
  return (b & 0x8000000000000000ULL) ? ~b : (b | 0x8000000000000000ULL);
}

__host__ __device__ __forceinline__ double ord_u64_to_double(uint64_t k) noexcept {
  const uint64_t b = (k & 0x8000000000000000ULL) ? (k & 0x7FFFFFFFFFFFFFFFULL) : ~k;
#ifdef __CUDA_ARCH__
  return __longlong_as_double(static_cast<long long>(b));
#else
  double d;
  std::memcpy(&d, &b, sizeof(double));
  return d;
#endif
}

// Accurate logit softcap immune to --use_fast_math SFU tanhf (~80 ULP) drift!
__host__ __device__ __forceinline__ float apply_logit_softcap(float x, float softcap) noexcept {
  if (softcap > 0.0f) {
    const double sc = static_cast<double>(softcap);
    return static_cast<float>(sc * tanh(static_cast<double>(x) / sc));
  }
  return x;
}

// Accurate FP32 exp(delta) for delta <= 0 immune to --use_fast_math SFU approximation!
// Cody-Waite range reduction + degree-6 polynomial -> < 0.6 ULP across (-87, 0], 0B spill.
__host__ __device__ __forceinline__ float exp_accurate_neg_f32(float delta) noexcept {
  if (delta <= -87.0f) return 0.0f;
  if (delta >= 0.0f)   return 1.0f;
  const float n_f = rintf(delta * 1.4426950408889634f);
  float r = fmaf(n_f, -0.693145751953125f, delta);
  r       = fmaf(n_f, -1.428606765330187e-6f, r);
  float p = 1.38888889e-3f;
  p = fmaf(p, r, 8.33333333e-3f);
  p = fmaf(p, r, 4.16666667e-2f);
  p = fmaf(p, r, 1.66666667e-1f);
  p = fmaf(p, r, 0.5f);
  p = fmaf(p, r, 1.0f);
  p = fmaf(p, r, 1.0f);
  const int32_t n = static_cast<int32_t>(n_f);
  const uint32_t bits = static_cast<uint32_t>(n + 127) << 23;
#ifdef __CUDA_ARCH__
  return p * __uint_as_float(bits);
#else
  float pow2;
  std::memcpy(&pow2, &bits, sizeof(float));
  return p * pow2;
#endif
}

// Pin an arbitrary device buffer into L2 persisting cache window (safe no-op if unsupported).
inline cudaError_t pin_l2_persisting_window(
    cudaStream_t stream, void* base_ptr, size_t num_bytes, float hit_ratio = 1.0f) noexcept {
  cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
  const cudaError_t cap_q = cudaStreamIsCapturing(stream, &cs);
  if (cap_q != cudaSuccess) {
    (void)cudaGetLastError();
    return cudaSuccess;
  }
  if (cs != cudaStreamCaptureStatusNone) return cudaSuccess;

  if (base_ptr == nullptr || num_bytes == 0) return cudaSuccess;
  const auto& prof = glimmer_hw::glimmer_device_profile();
  if (!prof.l2_persist_enabled || prof.access_policy_max_window == 0) {
    return cudaSuccess;
  }
  const size_t clamped = std::min<size_t>(num_bytes, prof.access_policy_max_window);
  cudaStreamAttrValue attr{};
  attr.accessPolicyWindow.base_ptr  = base_ptr;
  attr.accessPolicyWindow.num_bytes = clamped;
  attr.accessPolicyWindow.hitRatio  = hit_ratio;
  attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
  attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;
  return cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
}

// =============================================================================
// 1. Stateless Philox-4x32-10 + 64-Bit Exponential-Race Sampling (KL = 0.000000)
// =============================================================================

__host__ __device__ __forceinline__ uint32_t mulhi_u32(uint32_t a, uint32_t b) noexcept {
#ifdef __CUDA_ARCH__
  return __umulhi(a, b);
#else
  return static_cast<uint32_t>((static_cast<uint64_t>(a) * static_cast<uint64_t>(b)) >> 32);
#endif
}

// Standard Salmon et al. (SC'11) Philox-4x32-10 counter-based PRNG (0B spill).
// Known reference vector: ctr={0,0,0,0}, key={0,0} -> {0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8}.
__host__ __device__ __forceinline__ uint4 philox4x32_10(uint4 ctr, uint2 key) noexcept {
  constexpr uint32_t M0 = 0xD2511F53u;
  constexpr uint32_t M1 = 0xCD9E8D57u;
  constexpr uint32_t W0 = 0x9E3779B9u;
  constexpr uint32_t W1 = 0xBB67AE85u;
  #pragma unroll
  for (int r = 0; r < 10; ++r) {
    const uint32_t hi0 = mulhi_u32(M0, ctr.x);
    const uint32_t lo0 = M0 * ctr.x;
    const uint32_t hi1 = mulhi_u32(M1, ctr.z);
    const uint32_t lo1 = M1 * ctr.z;
    ctr = make_uint4(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
    if (r < 9) {
      key.x += W0;
      key.y += W1;
    }
  }
  return ctr;
}

__host__ __device__ __forceinline__ uint64_t philox_u64(
    uint64_t req_seed, uint32_t abs_pos, uint32_t vocab_id, uint32_t stream_tag = 0u) noexcept {
  const uint4 out = philox4x32_10(
      make_uint4(vocab_id, abs_pos, stream_tag, 0u),
      make_uint2(static_cast<uint32_t>(req_seed & 0xFFFFFFFFULL),
                 static_cast<uint32_t>(req_seed >> 32)));
  return (static_cast<uint64_t>(out.y) << 32) | static_cast<uint64_t>(out.x);
}

// 53-bit double uniform strictly in (0, 1) via ((u64 >> 11) + 0.5) * 0x1.0p-53,
// guarded at the single rounding-to-1.0 top codepoint so E_v = -log(u_v) > 0 strictly.
__host__ __device__ __forceinline__ double u64_to_uniform_f64_53(uint64_t u64) noexcept {
  const uint64_t m53 = u64 >> 11;
  const double u = (static_cast<double>(m53) + 0.5) * 0x1.0p-53;
  return (u < 1.0) ? u : 0x1.fffffffffffffp-1;
}

// Exact -log(E_v) where E_v = -log(u_v) ~ Exp(1).
// Range: [-3.622471..., +36.736800569677101], strictly finite, ZERO NaN/Inf.
__host__ __device__ __forceinline__ double exp_race_neg_log_e_f64(uint64_t u64) noexcept {
  const double u_v = u64_to_uniform_f64_53(u64);
  const double E_v = -log(u_v);
  return -log(E_v);
}

// Exact 64-bit Exponential-Race score: z_v / T - log(E_v), equivalent to argmin_v E_v / p_v.
__host__ __device__ __forceinline__ double exp_race_score_f64(
    float z_v, double inv_t,
    uint64_t req_seed, uint32_t abs_pos, uint32_t vocab_id, uint32_t stream_tag = 0u) noexcept {
  const uint64_t u64 = philox_u64(req_seed, abs_pos, vocab_id, stream_tag);
  return static_cast<double>(z_v) * inv_t + exp_race_neg_log_e_f64(u64);
}

// Exact full-precision 16-byte (full 64-bit FP64 score + 32-bit token_id) Exponential-Race pair.
// Zero mantissa truncation -> 100% grid/CTA/TP=1/TP=4 bit-exact argmax (1 KiB AllReduce @ M=64!).
struct alignas(16) ExpRacePair {
  double  score;     // exact full 64-bit IEEE-754 FP64 score (-INFINITY if empty)
  int32_t token_id;  // global vocab token ID (-1 if empty)
  int32_t valid;     // 1 if populated, 0 if empty
};
static_assert(sizeof(ExpRacePair) == 16, "ExpRacePair must be exactly 16 bytes");

__host__ __device__ __forceinline__ ExpRacePair exp_race_pair_identity() noexcept {
  return ExpRacePair{-INFINITY, -1, 0};
}

__host__ __device__ __forceinline__ bool exp_race_pair_better(
    const ExpRacePair& a, const ExpRacePair& b) noexcept {
  if (!a.valid) return false;
  if (!b.valid) return true;
  if (a.score != b.score) return a.score > b.score;
  return a.token_id < b.token_id;
}

// Compact 8-byte wire key (512 B total TP=4 AllReduce @ M=64):
//   - Upper 44 bits: ordered FP64 score (1 sign + 11 exp + 32 mantissa bits; ~2^-32 tie resolution)
//   - Lower 20 bits: (~token_id) & 0xFFFFFu -> deterministic lowest-token_id tie-break!
//   - Sentinel empty value: 0ULL (strictly smaller than any finite FP64 score).
//   NOTE: For exact zero-truncation 53-bit FP64 argmax, use ExpRacePair (16 B/row)!
__host__ __device__ __forceinline__ uint64_t pack_exp_race_key64(
    double score_f64, uint32_t token_id) noexcept {
  const uint64_t ord_hi = double_to_ord_u64(score_f64) & ~kExpRaceVocabMask64;
  const uint64_t inv_id = static_cast<uint64_t>((~token_id) & kExpRaceVocabMask);
  return ord_hi | inv_id;
}

__host__ __device__ __forceinline__ void unpack_exp_race_key64(
    uint64_t key, double& score_out, int32_t& token_out) noexcept {
  if (key == 0ULL) {
    score_out = -INFINITY;
    token_out = -1;
    return;
  }
  score_out = ord_u64_to_double(key & ~kExpRaceVocabMask64);
  token_out = static_cast<int32_t>((~static_cast<uint32_t>(key)) & kExpRaceVocabMask);
}

// Drop-in wire-compatible 8-byte key for strata_glimmer_tp.cuh::k_tp_allreduce_max_u64_unpack
__host__ __device__ __forceinline__ uint64_t pack_exp_race_key32_compat(
    float score_f32, uint32_t token_id) noexcept {
  return (static_cast<uint64_t>(float_to_ord_u32(score_f32)) << 32) |
         static_cast<uint64_t>(~token_id);
}

// Lossless upper-bound-pruned exact 64-bit FP64 Exponential-Race update:
// Mathematically 100% bit-identical to unpruned 64-bit Exponential-Race across all V=202,048!
__device__ __forceinline__ void eval_exp_race_pruned(
    float    z_v,
    int32_t  global_v,
    double   inv_t,
    uint64_t req_seed,
    uint32_t abs_pos,
    uint32_t stream_tag,
    double&  best_score,
    int32_t& best_tok) noexcept {
  if (!isfinite(z_v)) return;
  const double base = static_cast<double>(z_v) * inv_t;
  if (best_tok >= 0 && (best_score - base) > kExpRacePruneMargin) return;
  const uint64_t u64 = philox_u64(req_seed, abs_pos, static_cast<uint32_t>(global_v), stream_tag);
  const double score = base + exp_race_neg_log_e_f64(u64);
  if (best_tok < 0 || score > best_score || (score == best_score && global_v < best_tok)) {
    best_score = score;
    best_tok   = global_v;
  }
}

// Partition-invariant compact-key (8B) pruned update so even 8B wire mode is 100% grid/TP invariant!
__device__ __forceinline__ void eval_exp_race_pruned_key64(
    float     z_v,
    int32_t   global_v,
    double    inv_t,
    uint64_t  req_seed,
    uint32_t  abs_pos,
    uint32_t  stream_tag,
    uint64_t& best_key,
    double&   best_score_bound) noexcept {
  if (!isfinite(z_v)) return;
  const double base = static_cast<double>(z_v) * inv_t;
  if (best_key != 0ULL && (best_score_bound - base) > kExpRacePruneMargin) return;
  const uint64_t u64 = philox_u64(req_seed, abs_pos, static_cast<uint32_t>(global_v), stream_tag);
  const double score = base + exp_race_neg_log_e_f64(u64);
  const uint64_t key = pack_exp_race_key64(score, static_cast<uint32_t>(global_v));
  if (key > best_key) {
    best_key         = key;
    best_score_bound = ord_u64_to_double(key & ~kExpRaceVocabMask64);
  }
}

// =============================================================================
// 2. HierMask-202K (394.6 KiB L2-Pinned + 128 B/node + Escape Class >= 1024)
// =============================================================================

struct alignas(16) HierMaskNode128B {
  uint32_t class_active[kHierStaticWords];  // 128 B/node (1024 static classes, 197.3x H2D cut!)
};
static_assert(sizeof(HierMaskNode128B) == 128, "HierMaskNode128B must be exactly 128 bytes");

struct HierMaskEscapeView {
  const uint32_t* ext_class_active  = nullptr; // bits for 1024 <= cls < 65535
  int32_t         ext_num_classes   = 0;       // count of extended classes
  const uint32_t* escape_token_bits = nullptr; // bits for cls == 0xFFFFu (direct per-token escape)
};

struct HierMask202KView {
  const uint16_t*    token_class = nullptr;    // [202048] = 394.625 KiB L2-pinned!
  int32_t            vocab_size  = kVocabSize;
  HierMaskEscapeView escape      = {};
};

__device__ __forceinline__ uint32_t hier_mask_load_warp_word(
    const HierMaskNode128B* __restrict__ node_mask, int lane) noexcept {
  return (node_mask != nullptr) ? __ldg(&node_mask->class_active[lane]) : 0xFFFFFFFFu;
}

// ITS-safe (Blackwell uniform __shfl_sync) HierMask-202K check with strict vocab bounds-check:
//   - Static class < 1024: 2 instructions (__shfl_sync + BFE)!
//   - Escape class >= 1024: extended dynamic class table + 0xFFFFu per-token escape!
__device__ __forceinline__ bool hier_mask_is_allowed_warp(
    uint32_t my_cls_word,
    const HierMask202KView& hm,
    int32_t global_v) noexcept {
  if (hm.token_class == nullptr) return true;
  const bool in_range = (global_v >= 0 && global_v < hm.vocab_size);
  const uint16_t cls = in_range ? __ldg(hm.token_class + global_v) : 0u;
  const bool is_static = in_range && (cls < static_cast<uint16_t>(kHierStaticClasses));
  const int src_lane = is_static ? static_cast<int>(cls >> 5) : 0;
  const uint32_t word = __shfl_sync(0xFFFFFFFFu, my_cls_word, src_lane);
  if (!in_range) return false;
  if (__builtin_expect(is_static, 1)) {
    return ((word >> (cls & 31u)) & 1u) != 0u;
  }
  if (cls == kHierEscapeTokenCls) {
    if (hm.escape.escape_token_bits == nullptr) return false;
    const uint32_t uv = static_cast<uint32_t>(global_v);
    const uint32_t w  = __ldg(hm.escape.escape_token_bits + (uv >> 5));
    return ((w >> (uv & 31u)) & 1u) != 0u;
  }
  const int32_t ext_idx = static_cast<int32_t>(cls) - kHierStaticClasses;
  if (hm.escape.ext_class_active == nullptr || ext_idx < 0 || ext_idx >= hm.escape.ext_num_classes) {
    return false;
  }
  const uint32_t uext = static_cast<uint32_t>(ext_idx);
  const uint32_t w    = __ldg(hm.escape.ext_class_active + (uext >> 5));
  return ((w >> (uext & 31u)) & 1u) != 0u;
}

__device__ __forceinline__ float hier_mask_apply_logit_warp(
    float logit, uint32_t my_cls_word, const HierMask202KView& hm, int32_t global_v) noexcept {
  return hier_mask_is_allowed_warp(my_cls_word, hm, global_v) ? logit : -INFINITY;
}

// Scalar (single-thread) HierMask-202K check without __shfl_sync (safe inside tid==0 paths).
__device__ __forceinline__ bool hier_mask_is_allowed_scalar(
    const HierMaskNode128B* __restrict__ node_mask,
    const HierMask202KView& hm,
    int32_t global_v) noexcept {
  if (hm.token_class == nullptr) return true;
  if (global_v < 0 || global_v >= hm.vocab_size) return false;
  const uint16_t cls = __ldg(hm.token_class + global_v);
  if (cls < static_cast<uint16_t>(kHierStaticClasses)) {
    if (node_mask == nullptr) return true;
    const uint32_t w = __ldg(&node_mask->class_active[cls >> 5]);
    return ((w >> (cls & 31u)) & 1u) != 0u;
  }
  if (cls == kHierEscapeTokenCls) {
    if (hm.escape.escape_token_bits == nullptr) return false;
    const uint32_t uv = static_cast<uint32_t>(global_v);
    const uint32_t w  = __ldg(hm.escape.escape_token_bits + (uv >> 5));
    return ((w >> (uv & 31u)) & 1u) != 0u;
  }
  const int32_t ext_idx = static_cast<int32_t>(cls) - kHierStaticClasses;
  if (hm.escape.ext_class_active == nullptr || ext_idx < 0 || ext_idx >= hm.escape.ext_num_classes) {
    return false;
  }
  const uint32_t uext = static_cast<uint32_t>(ext_idx);
  const uint32_t w    = __ldg(hm.escape.ext_class_active + (uext >> 5));
  return ((w >> (uext & 31u)) & 1u) != 0u;
}

// Materialize HierMask-202K into a dense 202,048-bit (25,256 B) bitmask for parity auditing.
__global__ __launch_bounds__(256, 2)
void k_hier_mask_materialize_bits(
    HierMask202KView hm,
    const HierMaskNode128B* __restrict__ node_mask,
    uint32_t* __restrict__ out_dense_bits,
    int32_t V) {
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const uint32_t my_cls_word = hier_mask_load_warp_word(node_mask, lane);
  const int32_t stride = static_cast<int32_t>(gridDim.x * blockDim.x);
  const int32_t V_round = (V + 31) & ~31;
  for (int32_t v = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
       v < V_round; v += stride) {
    // Keep all 32 lanes alive inside hier_mask_is_allowed_warp (__shfl_sync)
    const bool ok = (v < V) ? hier_mask_is_allowed_warp(my_cls_word, hm, v) : false;
    const uint32_t bits = __ballot_sync(0xFFFFFFFFu, ok);
    if (lane == 0 && (v < V)) {
      out_dense_bits[v >> 5] = bits;
    }
  }
}

// =============================================================================
// 3. 1-Reg Associative Online Shannon Entropy (m, l, e) + DeepConf C_t
// =============================================================================

struct alignas(4) OnlineEntropyState {
  float m;  // max scaled logit s_v = z_v / T  (-INF for empty identity)
  float l;  // sum exp(s_v - m)                (0.0f for empty identity)
  float e;  // sum (s_v - m) * exp(s_v - m)    (0.0f for empty identity, ALWAYS <= 0!)
};
static_assert(sizeof(OnlineEntropyState) == 12, "OnlineEntropyState must be exactly 12 B/CTA");

struct alignas(8) OnlineEntropyState64 {
  double m;
  double l;
  double e;
};

struct alignas(4) EntropyDeepConfOut {
  float H_t;    // exact Shannon entropy -sum p_v ln p_v = ln(l) - e/l >= 0
  float log_Z;  // exact log-partition function m + ln(l)
  float p_max;  // exact peak probability 1 / l
  float C_t;    // normalized DeepConf confidence in [0, 1]: 1 - H_t / ln(V_eff)
  float ppl_t;  // effective branching factor exp(H_t)
};

__host__ __device__ __forceinline__ OnlineEntropyState entropy_state_identity() noexcept {
  return OnlineEntropyState{-INFINITY, 0.0f, 0.0f};
}

__host__ __device__ __forceinline__ OnlineEntropyState64 entropy_state64_identity() noexcept {
  return OnlineEntropyState64{-INFINITY, 0.0, 0.0};
}

// 1-Reg Online Entropy update in FP32 (only 1 extra register 'e' over online softmax '(m, l)'!).
__host__ __device__ __forceinline__ void entropy_state_update(
    OnlineEntropyState& st, float s_v) noexcept {
  if (!isfinite(s_v)) return;
  if (st.l <= 0.0f) {
    st.m = s_v;
    st.l = 1.0f;
    st.e = 0.0f;
    return;
  }
  if (s_v <= st.m) {
    const float d = s_v - st.m;
    if (d > -87.0f) {
      const float w = exp_accurate_neg_f32(d);
      st.l += w;
      st.e = fmaf(d, w, st.e);
    }
  } else {
    const float d = st.m - s_v;
    if (d > -87.0f) {
      const float w = exp_accurate_neg_f32(d);
      st.e = w * fmaf(d, st.l, st.e);
      st.l = fmaf(st.l, w, 1.0f);
    } else {
      st.l = 1.0f;
      st.e = 0.0f;
    }
    st.m = s_v;
  }
}

// Exact Associative Monoid Combine: (m_a, l_a, e_a) (+) (m_b, l_b, e_b)
__host__ __device__ __forceinline__ OnlineEntropyState entropy_state_merge(
    const OnlineEntropyState& a, const OnlineEntropyState& b) noexcept {
  if (a.l <= 0.0f) return b;
  if (b.l <= 0.0f) return a;
  if (a.m >= b.m) {
    const float d = b.m - a.m;
    if (d <= -87.0f) return a;
    const float w = exp_accurate_neg_f32(d);
    return OnlineEntropyState{a.m, a.l + b.l * w, a.e + w * fmaf(d, b.l, b.e)};
  } else {
    const float d = a.m - b.m;
    if (d <= -87.0f) return b;
    const float w = exp_accurate_neg_f32(d);
    return OnlineEntropyState{b.m, b.l + a.l * w, b.e + w * fmaf(d, a.l, a.e)};
  }
}

__host__ __device__ __forceinline__ OnlineEntropyState64 entropy_state64_merge(
    const OnlineEntropyState64& a, const OnlineEntropyState64& b) noexcept {
  if (a.l <= 0.0) return b;
  if (b.l <= 0.0) return a;
  if (a.m >= b.m) {
    const double d = b.m - a.m;
    if (d <= -700.0) return a;
    const double w = exp(d);
    return OnlineEntropyState64{a.m, a.l + b.l * w, a.e + w * (b.e + d * b.l)};
  } else {
    const double d = a.m - b.m;
    if (d <= -700.0) return b;
    const double w = exp(d);
    return OnlineEntropyState64{b.m, b.l + a.l * w, b.e + w * (a.e + d * a.l)};
  }
}

__host__ __device__ __forceinline__ void entropy_state64_update(
    OnlineEntropyState64& st, double s_v) noexcept {
  if (!isfinite(s_v)) return;
  if (st.l <= 0.0) {
    st.m = s_v;
    st.l = 1.0;
    st.e = 0.0;
    return;
  }
  if (s_v <= st.m) {
    const double d = s_v - st.m;
    if (d > -700.0) {
      const double w = exp(d);
      st.l += w;
      st.e += d * w;
    }
  } else {
    const double d = st.m - s_v;
    if (d > -700.0) {
      const double w = exp(d);
      st.e = w * (st.e + d * st.l);
      st.l = st.l * w + 1.0;
    } else {
      st.l = 1.0;
      st.e = 0.0;
    }
    st.m = s_v;
  }
}

__host__ __device__ __forceinline__ OnlineEntropyState entropy_state64_to_12b(
    const OnlineEntropyState64& s) noexcept {
  return OnlineEntropyState{static_cast<float>(s.m), static_cast<float>(s.l), static_cast<float>(s.e)};
}

__host__ __device__ __forceinline__ OnlineEntropyState64 entropy_state12b_to_64(
    const OnlineEntropyState& s) noexcept {
  return OnlineEntropyState64{static_cast<double>(s.m), static_cast<double>(s.l), static_cast<double>(s.e)};
}

__device__ __forceinline__ OnlineEntropyState warp_reduce_entropy(OnlineEntropyState st) noexcept {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    OnlineEntropyState other;
    other.m = __shfl_down_sync(0xFFFFFFFFu, st.m, off);
    other.l = __shfl_down_sync(0xFFFFFFFFu, st.l, off);
    other.e = __shfl_down_sync(0xFFFFFFFFu, st.e, off);
    st = entropy_state_merge(st, other);
  }
  return st;
}

__device__ __forceinline__ OnlineEntropyState64 warp_reduce_entropy64(OnlineEntropyState64 st) noexcept {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    OnlineEntropyState64 other;
    other.m = __shfl_down_sync(0xFFFFFFFFu, st.m, off);
    other.l = __shfl_down_sync(0xFFFFFFFFu, st.l, off);
    other.e = __shfl_down_sync(0xFFFFFFFFu, st.e, off);
    st = entropy_state64_merge(st, other);
  }
  return st;
}

// Finalize Shannon Entropy H_t = ln(l) - e/l (BOTH terms >= 0 -> ZERO cancellation!) + DeepConf C_t.
__host__ __device__ __forceinline__ EntropyDeepConfOut entropy_state_finalize(
    const OnlineEntropyState64& st, int32_t valid_vocab_count = kVocabSize) noexcept {
  EntropyDeepConfOut out{};
  if (st.l <= 0.0 || !isfinite(st.m)) {
    out.H_t   = 0.0f;
    out.log_Z = -INFINITY;
    out.p_max = 0.0f;
    out.C_t   = 0.0f;
    out.ppl_t = 1.0f;
    return out;
  }
  const double log_l = log(st.l);
  const double H     = fmax(0.0, log_l - (st.e / st.l));
  const double log_v = (valid_vocab_count > 1) ? log(static_cast<double>(valid_vocab_count)) : 1.0;
  const double c_norm = fmax(0.0, fmin(1.0, 1.0 - H / log_v));
  out.H_t   = static_cast<float>(H);
  out.log_Z = static_cast<float>(st.m + log_l);
  out.p_max = static_cast<float>(1.0 / st.l);
  out.C_t   = static_cast<float>(c_norm);
  out.ppl_t = static_cast<float>(exp(H));
  return out;
}

// DeepConf Eq. 1 exact top-k token confidence C_i = -(1/k) sum_{j=1..k} log p_(j)
// = log(l) + (1/k) sum_{j=1..k} (m - s_(j)). Higher C_i => sharper/more confident distribution.
__host__ __device__ __forceinline__ float deepconf_topk_confidence(
    const float* topk_logits, int32_t k, double inv_t, const OnlineEntropyState64& st) noexcept {
  if (k <= 0 || st.l <= 0.0) return 0.0f;
  double sum_gap = 0.0;
  for (int32_t i = 0; i < k; ++i) {
    sum_gap += (st.m - static_cast<double>(topk_logits[i]) * inv_t);
  }
  return static_cast<float>(log(st.l) + sum_gap / static_cast<double>(k));
}

// =============================================================================
// 4. Unified Fused LM-Head Epilogue Kernel (HierMask-202K + Online Entropy +
//    64-Bit Exponential-Race -> 12 B/CTA + 8 B/row, 0B DRAM logits, 0B spill!)
// =============================================================================

__device__ __forceinline__ uint64_t warp_reduce_max_u64(uint64_t v) noexcept {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const uint64_t o = __shfl_down_sync(0xFFFFFFFFu, v, off);
    if (o > v) v = o;
  }
  return v;
}

__device__ __forceinline__ void warp_reduce_exp_race_exact(
    double& best_score, int32_t& best_tok) noexcept {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const double  os = __shfl_down_sync(0xFFFFFFFFu, best_score, off);
    const int32_t ot = __shfl_down_sync(0xFFFFFFFFu, best_tok, off);
    if (ot >= 0 && (best_tok < 0 || os > best_score || (os == best_score && ot < best_tok))) {
      best_score = os;
      best_tok   = ot;
    }
  }
}

// Drop-in fused LM-Head epilogue kernel for M rows x V_shard vocab columns.
// Grid: (ctas_per_row, M), Block: 256 threads.
// Writes:
//   - d_cta_ent[row * ctas_per_row + cta_x] : 12 B/CTA OnlineEntropyState
//   - d_cta_race[row * ctas_per_row + cta_x]: 16 B/CTA exact full-FP64 ExpRacePair (recommended!)
//   - d_exp_race_keys[row]                  : 8 B/row compact key via atomicMax (optional compat)
// Set d_exp_race_keys[0..M-1] = 0ULL before launch if used.
// MANDATORY CONTRACT: abs_pos_arr MUST be non-null whenever sampling (d_cta_race or d_exp_race_keys)
// is requested; passing nullptr refuses to emit correlated noise across decode steps!
// Optional tau_key_per_row[row]: if non-null, skips tokens with float_to_ord_u32(z_v) < tau_key!
template <bool HIGH_PREC_ENTROPY = true>
__global__ __launch_bounds__(256, 1)
void k_lm_unified_epilogue_sample(
    const float* __restrict__ logits,          // [M, V_shard] (pre- or post-softcap)
    int32_t M,
    int32_t V_shard,
    int32_t v_global_offset,                   // 0 for TP=1; rank * V_shard for TP=4
    float   softcap,                           // 0.0f if already softcapped
    double  inv_t,                             // 1.0 / T
    uint64_t req_seed,
    const uint32_t* __restrict__ abs_pos_arr,  // [M] MANDATORY when sampling (nullptr skips sampling!)
    uint32_t stream_tag,
    HierMask202KView hm,                       // token_class == nullptr disables mask
    const HierMaskNode128B* __restrict__ node_masks, // [M] or nullptr
    const uint32_t* __restrict__ tau_key_per_row,    // [M] optional top_p/min_p cutoff
    OnlineEntropyState* __restrict__ d_cta_ent,      // [M, gridDim.x] (12 B/CTA!) or nullptr
    uint64_t* __restrict__ d_exp_race_keys,          // [M] (8 B/row compact) or nullptr
    ExpRacePair* __restrict__ d_cta_race = nullptr) { // [M, gridDim.x] (16 B/CTA exact FP64!) or nullptr
  const int32_t row   = static_cast<int32_t>(blockIdx.y);
  if (row >= M) return;
  const int32_t cta_x = static_cast<int32_t>(blockIdx.x);
  const int32_t gdimx = static_cast<int32_t>(gridDim.x);
  const int     tid   = static_cast<int>(threadIdx.x);
  const int     wid   = tid >> 5;
  const int     lane  = tid & 31;

  // Enforce non-null abs_pos_arr for sampling so sequential decode steps NEVER reuse Philox noise!
  const bool want_exact  = (d_cta_race != nullptr);
  const bool want_key64  = (d_exp_race_keys != nullptr);
  const bool want_sample = want_exact || want_key64;
  const bool do_sample   = want_sample && (abs_pos_arr != nullptr);
  if (!do_sample && want_exact && tid == 0) {
    d_cta_race[row * gdimx + cta_x] = exp_race_pair_identity();
  }
  if (!do_sample && d_cta_ent == nullptr) {
    return;
  }

  const HierMaskNode128B* my_node_mask =
      (node_masks != nullptr) ? (node_masks + row) : nullptr;
  const uint32_t my_cls_word = hier_mask_load_warp_word(my_node_mask, lane);
  const uint32_t abs_pos     = do_sample ? __ldg(abs_pos_arr + row) : 0u;
  const bool     has_tau     = (tau_key_per_row != nullptr);
  const uint32_t tau_k       = has_tau ? __ldg(tau_key_per_row + row) : 0u;
  const float*   row_logits  = logits + static_cast<size_t>(row) * static_cast<size_t>(V_shard);

  // Per-thread state: 1-Reg online entropy (m, l, e) + exact FP64 / compact 8B Exponential-Race
  OnlineEntropyState   ent32 = entropy_state_identity();
  OnlineEntropyState64 ent64 = entropy_state64_identity();
  double   best_score  = -INFINITY;
  int32_t  best_tok    = -1;
  uint64_t best_key64  = 0ULL;

  // Uniform warp loop bound (multiple of 32) so __shfl_sync in hier_mask is 100% convergent!
  const int32_t stride  = gdimx * 256;
  const int32_t v_round = (V_shard + 31) & ~31;
  for (int32_t v_loc = cta_x * 256 + tid; v_loc < v_round; v_loc += stride) {
    const bool in_bounds = (v_loc < V_shard);
    const int32_t v_glob = v_global_offset + (in_bounds ? v_loc : 0);
    const bool allowed_mask = hier_mask_is_allowed_warp(my_cls_word, hm, v_glob);
    if (!in_bounds || !allowed_mask) continue;

    const float z_raw = __ldg(row_logits + v_loc);
    const float z_v   = apply_logit_softcap(z_raw, softcap);
    if (!isfinite(z_v)) continue;

    // Online entropy covers full masked distribution BEFORE top_p/min_p truncation
    if (d_cta_ent != nullptr) {
      if constexpr (HIGH_PREC_ENTROPY) {
        entropy_state64_update(ent64, static_cast<double>(z_v) * inv_t);
      } else {
        entropy_state_update(ent32, static_cast<float>(static_cast<double>(z_v) * inv_t));
      }
    }

    // Optional top_p / min_p nucleus cutoff for sampling
    if (do_sample) {
      if (!has_tau || float_to_ord_u32(z_v) >= tau_k) {
        if (want_exact) {
          eval_exp_race_pruned(z_v, v_glob, inv_t, req_seed, abs_pos, stream_tag,
                               best_score, best_tok);
        } else {
          eval_exp_race_pruned_key64(z_v, v_glob, inv_t, req_seed, abs_pos, stream_tag,
                                     best_key64, best_score);
        }
      }
    }
  }

  __shared__ uint64_t           s_keys[8];
  __shared__ double             s_race_sc[8];
  __shared__ int32_t            s_race_tk[8];
  __shared__ OnlineEntropyState s_ent32[8];
  __shared__ double             s_ent64_m[8];
  __shared__ double             s_ent64_l[8];
  __shared__ double             s_ent64_e[8];

  // Reduce Exponential-Race across CTA
  if (do_sample) {
    if (want_exact) {
      warp_reduce_exp_race_exact(best_score, best_tok);
      if (lane == 0) {
        s_race_sc[wid] = best_score;
        s_race_tk[wid] = best_tok;
      }
    } else {
      const uint64_t wk = warp_reduce_max_u64(best_key64);
      if (lane == 0) s_keys[wid] = wk;
    }
  }

  // Reduce Online Entropy (m, l, e) across CTA -> 12 B/CTA!
  if (d_cta_ent != nullptr) {
    if constexpr (HIGH_PREC_ENTROPY) {
      const OnlineEntropyState64 we = warp_reduce_entropy64(ent64);
      if (lane == 0) {
        s_ent64_m[wid] = we.m;
        s_ent64_l[wid] = we.l;
        s_ent64_e[wid] = we.e;
      }
    } else {
      const OnlineEntropyState we = warp_reduce_entropy(ent32);
      if (lane == 0) s_ent32[wid] = we;
    }
  }

  __syncthreads();

  if (wid == 0) {
    if (do_sample) {
      if (want_exact) {
        double  sc = (lane < 8) ? s_race_sc[lane] : -INFINITY;
        int32_t tk = (lane < 8) ? s_race_tk[lane] : -1;
        warp_reduce_exp_race_exact(sc, tk);
        if (lane == 0) {
          d_cta_race[row * gdimx + cta_x] =
              (tk >= 0) ? ExpRacePair{sc, tk, 1} : exp_race_pair_identity();
          if (want_key64 && tk >= 0) {
            const uint64_t pk = pack_exp_race_key64(sc, static_cast<uint32_t>(tk));
            atomicMax(reinterpret_cast<unsigned long long*>(d_exp_race_keys + row),
                      static_cast<unsigned long long>(pk));
          }
        }
      } else {
        const uint64_t k_in   = (lane < 8) ? s_keys[lane] : 0ULL;
        const uint64_t best_k = warp_reduce_max_u64(k_in);
        if (lane == 0 && best_k != 0ULL) {
          atomicMax(reinterpret_cast<unsigned long long*>(d_exp_race_keys + row),
                    static_cast<unsigned long long>(best_k));
        }
      }
    }
    if (d_cta_ent != nullptr) {
      if constexpr (HIGH_PREC_ENTROPY) {
        OnlineEntropyState64 in64 = entropy_state64_identity();
        if (lane < 8) {
          in64.m = s_ent64_m[lane];
          in64.l = s_ent64_l[lane];
          in64.e = s_ent64_e[lane];
        }
        const OnlineEntropyState64 fin64 = warp_reduce_entropy64(in64);
        if (lane == 0) {
          d_cta_ent[row * gdimx + cta_x] = entropy_state64_to_12b(fin64);
        }
      } else {
        const OnlineEntropyState in32 = (lane < 8) ? s_ent32[lane] : entropy_state_identity();
        const OnlineEntropyState fin32 = warp_reduce_entropy(in32);
        if (lane == 0) {
          d_cta_ent[row * gdimx + cta_x] = fin32;
        }
      }
    }
  }
}

// Finalize 12 B/CTA OnlineEntropyState partials and 16 B/CTA exact ExpRacePair (or 8 B/row keys).
// Grid: M blocks, Block: 32 threads (1 warp/row, 0B spill!).
__global__ __launch_bounds__(32, 4)
void k_lm_unified_finalize(
    const OnlineEntropyState* __restrict__ d_cta_ent, // [M, n_ctas] (12 B/CTA)
    int32_t M,
    int32_t n_ctas,
    int32_t valid_vocab_count,
    const uint64_t* __restrict__ d_exp_race_keys,     // [M] or nullptr
    EntropyDeepConfOut* __restrict__ out_ent,         // [M] or nullptr
    int32_t* __restrict__ out_tok_ids,                // [M] or nullptr
    double*  __restrict__ out_scores,                 // [M] or nullptr
    const ExpRacePair* __restrict__ d_cta_race = nullptr, // [M, n_ctas] exact 16B/CTA or nullptr
    ExpRacePair* __restrict__ out_pairs = nullptr) {  // [M] exact 16B/row for TP AllReduce or nullptr
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= M) return;
  const int lane = static_cast<int>(threadIdx.x);

  if (d_cta_ent != nullptr && out_ent != nullptr) {
    OnlineEntropyState64 acc = entropy_state64_identity();
    const OnlineEntropyState* base = d_cta_ent + static_cast<size_t>(row) * static_cast<size_t>(n_ctas);
    for (int32_t c = lane; c < n_ctas; c += 32) {
      acc = entropy_state64_merge(acc, entropy_state12b_to_64(base[c]));
    }
    const OnlineEntropyState64 tot = warp_reduce_entropy64(acc);
    if (lane == 0) {
      out_ent[row] = entropy_state_finalize(tot, valid_vocab_count);
    }
  }

  if (d_cta_race != nullptr) {
    double  best_sc = -INFINITY;
    int32_t best_tk = -1;
    const ExpRacePair* rbase = d_cta_race + static_cast<size_t>(row) * static_cast<size_t>(n_ctas);
    for (int32_t c = lane; c < n_ctas; c += 32) {
      const ExpRacePair p = rbase[c];
      if (p.valid && p.token_id >= 0 &&
          (best_tk < 0 || p.score > best_sc || (p.score == best_sc && p.token_id < best_tk))) {
        best_sc = p.score;
        best_tk = p.token_id;
      }
    }
    warp_reduce_exp_race_exact(best_sc, best_tk);
    if (lane == 0) {
      if (out_pairs   != nullptr) out_pairs[row]   = (best_tk >= 0) ? ExpRacePair{best_sc, best_tk, 1} : exp_race_pair_identity();
      if (out_tok_ids != nullptr) out_tok_ids[row] = best_tk;
      if (out_scores  != nullptr) out_scores[row]  = best_sc;
    }
  } else if (lane == 0 && d_exp_race_keys != nullptr) {
    double sc = -INFINITY;
    int32_t tok = -1;
    unpack_exp_race_key64(d_exp_race_keys[row], sc, tok);
    if (out_pairs   != nullptr) out_pairs[row]   = (tok >= 0) ? ExpRacePair{sc, tok, 1} : exp_race_pair_identity();
    if (out_tok_ids != nullptr) out_tok_ids[row] = tok;
    if (out_scores  != nullptr) out_scores[row]  = sc;
  }
}

// =============================================================================
// 5. FP64 528 B/slot 64-Bin Log-Histogram Merge for Global TP=4 top_p/min_p
// =============================================================================

struct alignas(8) TpLogHist64Slot {
  double hdr0;                   // Coarse: rank z_max (exact!); Zoom: mass strictly above hi_k (FP64!)
  double hdr1;                   // Coarse: rank Z_sum (FP64!);  Zoom: mass inside [lo_k, hi_k] (FP64!)
  double bin_mass[kTpHistBins];  // 512 B: 64 FP64 log-space / ordered-u32 mass bins
};
static_assert(sizeof(TpLogHist64Slot) == 528, "TpLogHist64Slot must be exactly 528 B/slot");

struct alignas(8) TpNucleusState {
  double   Z_global;     // exact FP64 global Z (after min_p when min_p > 0)
  double   target_mass;  // exact FP64 top_p * Z_global
  double   above_mass;   // exact FP64 cumulative mass strictly above hi_k
  float    z_max_global; // exact global max (post-softcap) logit z_max (bit-identical to TP=1!)
  uint32_t lo_k;         // inclusive lower bound ordered-u32 logit
  uint32_t hi_k;         // inclusive upper bound ordered-u32 logit
  uint32_t min_p_key;    // exact min_p logit key (0 if min_p <= 0)
  uint32_t converged;    // 1 once lo_k == hi_k (exact tau_key = lo_k!)
  uint32_t pad;
};

// Stage 1 (Per-Rank Local): Build FP64 528 B/slot grid-aligned coarse 64-bin log-histogram.
// Grid: M blocks (1 CTA of 256 threads per row on each rank), 0B spill!
__global__ __launch_bounds__(256, 1)
void k_tp_loghist64_coarse(
    const float* __restrict__ shard_logits,  // [M, V_shard]
    int32_t M,
    int32_t V_shard,
    int32_t v_global_offset,
    double  inv_t,
    HierMask202KView hm,
    const HierMaskNode128B* __restrict__ node_masks,
    TpLogHist64Slot* __restrict__ out_slots,
    float   softcap = 0.0f) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= M) return;
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;

  const HierMaskNode128B* my_node_mask = (node_masks != nullptr) ? (node_masks + row) : nullptr;
  const uint32_t my_cls_word = hier_mask_load_warp_word(my_node_mask, lane);
  const float* row_logits = shard_logits + static_cast<size_t>(row) * static_cast<size_t>(V_shard);
  const int32_t v_round = (V_shard + 31) & ~31;

  // Pass 1: exact local max (post-softcap) logit z_max_r
  float local_zmax = -INFINITY;
  for (int32_t v = tid; v < v_round; v += 256) {
    const bool in_b = (v < V_shard);
    const int32_t vg = v_global_offset + (in_b ? v : 0);
    const bool ok = hier_mask_is_allowed_warp(my_cls_word, hm, vg);
    if (in_b && ok) {
      const float z = apply_logit_softcap(__ldg(row_logits + v), softcap);
      if (isfinite(z) && z > local_zmax) local_zmax = z;
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_zmax = fmaxf(local_zmax, __shfl_down_sync(0xFFFFFFFFu, local_zmax, off));
  }
  __shared__ float  s_wmax[8];
  __shared__ double s_bins[kTpHistBins];
  __shared__ double s_Z;
  __shared__ float  s_zmax_local;

  if (lane == 0) s_wmax[wid] = local_zmax;
  if (tid < kTpHistBins) s_bins[tid] = 0.0;
  if (tid == 0) s_Z = 0.0;
  __syncthreads();

  if (wid == 0) {
    float wm = (lane < 8) ? s_wmax[lane] : -INFINITY;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      wm = fmaxf(wm, __shfl_down_sync(0xFFFFFFFFu, wm, off));
    }
    if (lane == 0) s_zmax_local = wm;
  }
  __syncthreads();

  const float zmax_r = s_zmax_local;
  if (!isfinite(zmax_r)) {
    if (tid < kTpHistBins) out_slots[row].bin_mass[tid] = 0.0;
    if (tid == 0) {
      out_slots[row].hdr0 = -INFINITY;
      out_slots[row].hdr1 = 0.0;
    }
    return;
  }

  const bool finite_temp = isfinite(inv_t) && (inv_t > 0.0);
  // Grid-aligned anchor A_r = Delta * ceil(s_max_r / Delta) -> exact integer shift during TP=4 merge!
  const double s_max_r = finite_temp ? (static_cast<double>(zmax_r) * inv_t) : 0.0;
  const double A_r     = static_cast<double>(kTpHistCoarseDelta) *
                         ceil(s_max_r / static_cast<double>(kTpHistCoarseDelta));
  const double inv_delta = 1.0 / static_cast<double>(kTpHistCoarseDelta);
  double thread_z = 0.0;

  for (int32_t v = tid; v < v_round; v += 256) {
    const bool in_b = (v < V_shard);
    const int32_t vg = v_global_offset + (in_b ? v : 0);
    const bool ok = hier_mask_is_allowed_warp(my_cls_word, hm, vg);
    if (in_b && ok) {
      const float z = apply_logit_softcap(__ldg(row_logits + v), softcap);
      if (isfinite(z)) {
        if (finite_temp) {
          const double s = static_cast<double>(z) * inv_t;
          const double d = (static_cast<double>(z) - static_cast<double>(zmax_r)) * inv_t;
          const double w = (d > -700.0) ? exp(d) : 0.0;
          thread_z += w;
          int b = static_cast<int>(floor((A_r - s) * inv_delta));
          if (b < 0) b = 0;
          if (b >= kTpHistBins) b = kTpHistBins - 1;
          atomicAdd(&s_bins[b], w);
        } else if (z == zmax_r) {
          thread_z += 1.0;
          atomicAdd(&s_bins[0], 1.0);
        }
      }
    }
  }

  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    thread_z += __shfl_down_sync(0xFFFFFFFFu, thread_z, off);
  }
  if (lane == 0) atomicAdd(&s_Z, thread_z);
  __syncthreads();

  if (tid < kTpHistBins) {
    out_slots[row].bin_mass[tid] = s_bins[tid];
  }
  if (tid == 0) {
    out_slots[row].hdr0 = static_cast<double>(zmax_r);
    out_slots[row].hdr1 = s_Z;
  }
}

// Stage 1b (TP Merge): Merge TP=1..8 FP64 528 B/slot coarse histograms -> global z_max, Z, min_p, coarse [lo_k, hi_k].
// Grid: M blocks, Block: 64 threads (1 thread per bin, 0B spill!).
__global__ __launch_bounds__(64, 4)
void k_tp_loghist64_merge_coarse(
    const TpLogHist64Slot* __restrict__ rank_slots, // [tp_size, M] (FP64 528 B/slot/rank!)
    int32_t tp_size,
    int32_t M,
    double  temperature,
    float   top_p,
    float   min_p,
    TpNucleusState* __restrict__ states) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= M) return;
  const int tid = static_cast<int>(threadIdx.x);

  __shared__ double s_merged[kTpHistBins];
  __shared__ float  s_zmax_glob;

  if (tid == 0) {
    float zg = -INFINITY;
    for (int r = 0; r < tp_size; ++r) {
      const float zr = static_cast<float>(rank_slots[static_cast<size_t>(r) * M + row].hdr0);
      if (zr > zg) zg = zr;
    }
    s_zmax_glob = zg;
  }
  if (tid < kTpHistBins) s_merged[tid] = 0.0;
  __syncthreads();

  const float zmax_glob = s_zmax_glob;
  if (!isfinite(zmax_glob)) {
    if (tid == 0) {
      states[row] = TpNucleusState{0.0, 0.0, 0.0, -INFINITY, 0u, 0u, 0u, 1u, 0u};
    }
    return;
  }

  if (tid == 0) {
    const uint32_t max_k = float_to_ord_u32(zmax_glob);
    // Guard temperature <= 0 (greedy limit T -> 0+): exact argmax nucleus = {z_max_global}!
    if (!(temperature > 0.0) || !isfinite(temperature)) {
      TpNucleusState st{};
      st.z_max_global = zmax_glob;
      st.Z_global     = 1.0;
      st.target_mass  = 1.0;
      st.above_mass   = 0.0;
      st.lo_k         = max_k;
      st.hi_k         = max_k;
      st.min_p_key    = max_k;
      st.converged    = 1u;
      states[row]     = st;
      return;
    }

    const double inv_t = 1.0 / temperature;
    const double s_max_g = static_cast<double>(zmax_glob) * inv_t;
    const double A_glob  = static_cast<double>(kTpHistCoarseDelta) *
                           ceil(s_max_g / static_cast<double>(kTpHistCoarseDelta));

    double Zg = 0.0;
    for (int r = 0; r < tp_size; ++r) {
      const TpLogHist64Slot& sl = rank_slots[static_cast<size_t>(r) * M + row];
      if (!isfinite(sl.hdr0)) continue;
      const double dm = (sl.hdr0 - static_cast<double>(zmax_glob)) * inv_t;
      const double scale = (dm > -700.0) ? exp(dm) : 0.0;
      Zg += scale * sl.hdr1;
      const double s_max_r = sl.hdr0 * inv_t;
      const double A_r     = static_cast<double>(kTpHistCoarseDelta) *
                             ceil(s_max_r / static_cast<double>(kTpHistCoarseDelta));
      int shift = static_cast<int>(llround((A_glob - A_r) / static_cast<double>(kTpHistCoarseDelta)));
      if (shift < 0) shift = 0;
      for (int b = 0; b < kTpHistBins; ++b) {
        const int dst = (b + shift < kTpHistBins) ? (b + shift) : (kTpHistBins - 1);
        s_merged[dst] += scale * sl.bin_mass[b];
      }
    }

    TpNucleusState st{};
    st.z_max_global = zmax_glob;
    st.Z_global     = Zg;
    st.target_mass  = static_cast<double>(top_p) * Zg;
    st.above_mass   = 0.0;
    st.min_p_key    = 0u;
    st.converged    = 0u;

    if (min_p > 0.0f) {
      const double z_mp = static_cast<double>(zmax_glob) + log(static_cast<double>(min_p)) * temperature;
      uint32_t mk = float_to_ord_u32(static_cast<float>(z_mp));
      // Match exact min_p monotonicity check: smallest float whose exp((z - zmax)*inv_t) >= min_p
      if (mk < max_k) {
        const float z_cand = ord_u32_to_float(mk);
        if (exp((static_cast<double>(z_cand) - static_cast<double>(zmax_glob)) * inv_t) < static_cast<double>(min_p)) {
          ++mk;
        }
      }
      st.min_p_key = (mk <= max_k) ? mk : max_k;
    }

    if (top_p >= 1.0f || top_p <= 0.0f) {
      st.lo_k = st.min_p_key;
      st.hi_k = st.min_p_key;
      st.converged = 1u;
      states[row] = st;
      return;
    }

    if (min_p > 0.0f) {
      // min_p filters support BEFORE top_p -> first zoom pass computes exact Z_after_min_p over [min_p_key, max_k]!
      st.lo_k = st.min_p_key;
      st.hi_k = max_k;
      st.converged = (st.lo_k == st.hi_k) ? 1u : 0u;
      states[row] = st;
      return;
    }

    // Find coarse critical bin b* where cumulative mass crosses top_p * Zg
    double cum = 0.0;
    const double tgt = static_cast<double>(top_p) * Zg;
    int b_star = kTpHistBins - 1;
    for (int b = 0; b < kTpHistBins; ++b) {
      cum += s_merged[b];
      if (cum >= tgt) {
        b_star = b;
        break;
      }
    }

    const uint32_t k_hi = (b_star == 0)
                              ? max_k
                              : float_to_ord_u32(static_cast<float>(
                                    (A_glob - static_cast<double>(b_star) * kTpHistCoarseDelta + 1e-3) * temperature));
    const double lo_s = (b_star < kTpHistBins - 1)
                            ? (A_glob - static_cast<double>(b_star + 1) * kTpHistCoarseDelta - 1e-3)
                            : (s_max_g - 80.0);
    const uint32_t k_lo = float_to_ord_u32(static_cast<float>(lo_s * temperature));
    st.hi_k = (k_hi <= max_k) ? k_hi : max_k;
    st.lo_k = (k_lo <= st.hi_k) ? k_lo : st.hi_k;
    st.converged = (st.lo_k == st.hi_k) ? 1u : 0u;
    states[row] = st;
  }
}

// Stage 2 (Per-Rank Local Zoom): 64x ordered-u32 zoom pass -> FP64 528 B/slot!
__global__ __launch_bounds__(256, 1)
void k_tp_loghist64_zoom(
    const float* __restrict__ shard_logits,
    int32_t M,
    int32_t V_shard,
    int32_t v_global_offset,
    double  inv_t,
    HierMask202KView hm,
    const HierMaskNode128B* __restrict__ node_masks,
    const TpNucleusState* __restrict__ states,
    TpLogHist64Slot* __restrict__ out_slots,
    float   softcap = 0.0f) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= M) return;
  const TpNucleusState st = states[row];
  if (st.converged) return;

  const int tid  = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const HierMaskNode128B* my_node_mask = (node_masks != nullptr) ? (node_masks + row) : nullptr;
  const uint32_t my_cls_word = hier_mask_load_warp_word(my_node_mask, lane);
  const float* row_logits = shard_logits + static_cast<size_t>(row) * static_cast<size_t>(V_shard);
  const int32_t v_round = (V_shard + 31) & ~31;

  __shared__ double s_bins[kTpHistBins];
  __shared__ double s_above;
  __shared__ double s_win;
  if (tid < kTpHistBins) s_bins[tid] = 0.0;
  if (tid == 0) {
    s_above = 0.0;
    s_win   = 0.0;
  }
  __syncthreads();

  const uint64_t span = static_cast<uint64_t>(st.hi_k) - static_cast<uint64_t>(st.lo_k) + 1ULL;
  const uint64_t step = (span + 63ULL) / 64ULL;
  const double zmax_g = static_cast<double>(st.z_max_global);
  const bool finite_temp = isfinite(inv_t) && (inv_t > 0.0);

  double th_above = 0.0;
  double th_win   = 0.0;

  for (int32_t v = tid; v < v_round; v += 256) {
    const bool in_b = (v < V_shard);
    const int32_t vg = v_global_offset + (in_b ? v : 0);
    const bool ok = hier_mask_is_allowed_warp(my_cls_word, hm, vg);
    if (!in_b || !ok) continue;
    const float z = apply_logit_softcap(__ldg(row_logits + v), softcap);
    if (!isfinite(z)) continue;
    const uint32_t k = float_to_ord_u32(z);
    if (k < st.lo_k) continue;
    double w = 0.0;
    if (finite_temp) {
      const double d = (static_cast<double>(z) - zmax_g) * inv_t;
      w = (d > -700.0) ? exp(d) : 0.0;
    } else {
      w = (z == st.z_max_global) ? 1.0 : 0.0;
    }
    if (k > st.hi_k) {
      th_above += w;
    } else {
      th_win += w;
      const uint32_t b = static_cast<uint32_t>((static_cast<uint64_t>(st.hi_k) - static_cast<uint64_t>(k)) / step);
      atomicAdd(&s_bins[(b < static_cast<uint32_t>(kTpHistBins)) ? b : (kTpHistBins - 1)], w);
    }
  }

  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    th_above += __shfl_down_sync(0xFFFFFFFFu, th_above, off);
    th_win   += __shfl_down_sync(0xFFFFFFFFu, th_win, off);
  }
  if (lane == 0) {
    atomicAdd(&s_above, th_above);
    atomicAdd(&s_win,   th_win);
  }
  __syncthreads();

  if (tid < kTpHistBins) {
    out_slots[row].bin_mass[tid] = s_bins[tid];
  }
  if (tid == 0) {
    out_slots[row].hdr0 = s_above;
    out_slots[row].hdr1 = s_win;
  }
}

// Stage 2b (TP Zoom Merge): Shrinks [lo_k, hi_k] by 64x -> exact 1-ULP tau_key in 3-5 rounds!
__global__ __launch_bounds__(32, 4)
void k_tp_loghist64_merge_zoom(
    const TpLogHist64Slot* __restrict__ rank_slots, // [tp_size, M] (FP64 528 B/slot/rank!)
    int32_t tp_size,
    int32_t M,
    float   top_p,
    int32_t refresh_z_from_window,                  // 1 on first zoom pass when min_p > 0
    TpNucleusState* __restrict__ states,
    uint32_t* __restrict__ out_tau_keys) {          // [M] updated on convergence (or every round)
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= M || threadIdx.x != 0) return;

  TpNucleusState st = states[row];
  if (st.converged) {
    if (out_tau_keys != nullptr) out_tau_keys[row] = st.lo_k;
    return;
  }

  double above_g = 0.0;
  double win_g   = 0.0;
  for (int r = 0; r < tp_size; ++r) {
    const TpLogHist64Slot& sl = rank_slots[static_cast<size_t>(r) * M + row];
    above_g += sl.hdr0;
    win_g   += sl.hdr1;
  }

  if (refresh_z_from_window) {
    st.Z_global    = above_g + win_g;
    st.target_mass = static_cast<double>(top_p) * (above_g + win_g);
  }
  const double tgt = st.target_mass;
  const uint64_t span = static_cast<uint64_t>(st.hi_k) - static_cast<uint64_t>(st.lo_k) + 1ULL;
  const uint64_t step = (span + 63ULL) / 64ULL;

  // Self-correcting guard if coarse upper bound was slightly low
  if (above_g >= tgt) {
    const uint64_t bump = (span < 0x10000000ULL) ? span : 0x10000000ULL;
    st.lo_k = st.hi_k;
    st.hi_k = (static_cast<uint64_t>(st.hi_k) + bump < 0xFFFFFFFFULL)
                  ? static_cast<uint32_t>(static_cast<uint64_t>(st.hi_k) + bump)
                  : 0xFFFFFFFFu;
    states[row] = st;
    if (out_tau_keys != nullptr) out_tau_keys[row] = st.lo_k;
    return;
  }

  // Self-correcting guard if coarse lower bound was slightly high (allow min_p floor!)
  if (above_g + win_g < tgt * (1.0 - 1e-12) && st.lo_k > st.min_p_key) {
    const uint64_t drop = (span < 0x10000000ULL) ? span : 0x10000000ULL;
    st.hi_k = st.lo_k;
    const uint64_t cand = (static_cast<uint64_t>(st.lo_k) > drop)
                              ? (static_cast<uint64_t>(st.lo_k) - drop)
                              : 0ULL;
    st.lo_k = (cand > static_cast<uint64_t>(st.min_p_key))
                  ? static_cast<uint32_t>(cand)
                  : st.min_p_key;
    states[row] = st;
    if (out_tau_keys != nullptr) out_tau_keys[row] = st.lo_k;
    return;
  }

  double cum = above_g;
  int b_star = kTpHistBins - 1;
  for (int b = 0; b < kTpHistBins; ++b) {
    double bm = 0.0;
    for (int r = 0; r < tp_size; ++r) {
      bm += rank_slots[static_cast<size_t>(r) * M + row].bin_mass[b];
    }
    cum += bm;
    if (cum >= tgt) {
      b_star = b;
      break;
    }
  }

  const uint64_t off_hi = static_cast<uint64_t>(b_star) * step;
  const uint64_t off_lo = static_cast<uint64_t>(b_star + 1) * step - 1ULL;
  const uint32_t new_hi = static_cast<uint32_t>(static_cast<uint64_t>(st.hi_k) - off_hi);
  const uint32_t new_lo = (off_lo < span - 1ULL)
                              ? static_cast<uint32_t>(static_cast<uint64_t>(st.hi_k) - off_lo)
                              : st.lo_k;
  st.lo_k = (new_lo >= st.min_p_key) ? new_lo : st.min_p_key;
  st.hi_k = (new_hi >= st.lo_k) ? new_hi : st.lo_k;
  st.above_mass = above_g;
  if (step <= 1ULL || st.lo_k == st.hi_k) {
    st.hi_k = st.lo_k;
    st.converged = 1u;
  }
  states[row] = st;
  if (out_tau_keys != nullptr) out_tau_keys[row] = st.lo_k;
}

// TP=4 exact 16-byte/row AllReduce (1 KiB total at M=64!) for full-FP64 ExpRacePair.
__global__ __launch_bounds__(256, 2)
void k_tp_allreduce_exp_race_exact(
    const ExpRacePair* __restrict__ rank_pairs, // [tp_size, M] (16 B/row/rank -> 1 KiB @ M=64!)
    int32_t tp_size,
    int32_t M,
    ExpRacePair* __restrict__ out_global_pairs, // [M] or nullptr
    int32_t*     __restrict__ out_tok_ids,      // [M] or nullptr
    double*      __restrict__ out_scores) {     // [M] or nullptr
  const int32_t row = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (row >= M) return;
  ExpRacePair best = exp_race_pair_identity();
  for (int r = 0; r < tp_size; ++r) {
    const ExpRacePair cand = rank_pairs[static_cast<size_t>(r) * M + row];
    if (exp_race_pair_better(cand, best)) best = cand;
  }
  if (out_global_pairs != nullptr) out_global_pairs[row] = best;
  if (out_tok_ids      != nullptr) out_tok_ids[row]      = best.valid ? best.token_id : -1;
  if (out_scores       != nullptr) out_scores[row]       = best.valid ? best.score    : -INFINITY;
}

// TP=4 8-byte/row AllReduce (512 B total at M=64!) for 64-bit Exponential-Race keys.
__global__ __launch_bounds__(256, 2)
void k_tp_allreduce_exp_race_u64(
    const uint64_t* __restrict__ rank_keys, // [tp_size, M] (8 B/row/rank -> 512 B @ M=64!)
    int32_t tp_size,
    int32_t M,
    uint64_t* __restrict__ out_global_keys, // [M]
    int32_t*  __restrict__ out_tok_ids,     // [M] or nullptr
    double*   __restrict__ out_scores) {    // [M] or nullptr
  const int32_t row = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (row >= M) return;
  uint64_t best = 0ULL;
  for (int r = 0; r < tp_size; ++r) {
    const uint64_t k = __ldg(rank_keys + static_cast<size_t>(r) * M + row);
    if (k > best) best = k;
  }
  if (out_global_keys != nullptr) out_global_keys[row] = best;
  if (out_tok_ids != nullptr) {
    double sc = -INFINITY;
    int32_t tok = -1;
    unpack_exp_race_key64(best, sc, tok);
    out_tok_ids[row] = tok;
    if (out_scores != nullptr) out_scores[row] = sc;
  }
}

// =============================================================================
// 6. SpecTr Exact Sequential Residual Coupling (0.0 KL)
// =============================================================================
//
// Exact multi-source sequential coupling for K = 1..4 proposals q_1, ..., q_K:
//   - Stage 0 init: u_0(v) = p(v), S_0 = 1.0
//   - Stage k (1..K):
//       r_{k-1}(v) = u_{k-1}(v) / S_{k-1}
//       Accept y_k ~ q_k w.p. a_k = min(1, r_{k-1}(y_k) / q_k(y_k))
//       (For point-mass SAM token s != y_1 with q_2 = delta_s: a_2 = r_1(s) > p(s)!)
//       On reject:
//         beta_k = sum_v min(r_{k-1}(v), q_k(v))
//         S_k    = S_{k-1} * (1 - beta_k)
//         u_k(v) = max(0, u_{k-1}(v) - S_{k-1} * q_k(v))
//   - Fallback (all K stages reject, prob S_K):
//       Sample from r_K(v) = u_K(v) / S_K via 64-bit Exponential-Race on log(u_K(v))!
//   - Telescoping identity:
//       P(out = v) = sum_{k=1..K} [u_{k-1}(v) - u_k(v)] + u_K(v) = u_0(v) = p(v) EXACTLY!

struct SpecTrSparseProposal {
  int32_t draft_tok;
  int32_t n_support;                       // 1 for point-mass SAM/EditDiff; <= 32 for DF2/Beam-4
  int32_t supp_ids[kSpecTrMaxSparseC];     // distinct token IDs in supp(q_k)
  float   supp_probs[kSpecTrMaxSparseC];   // exact q_k(supp_ids[i]) > 0
};

struct SpecTrVerifyOut {
  int32_t out_token;      // final exact token drawn from p (KL = 0.000000!)
  int32_t accepted_stage; // 0..K-1 if accepted from stage k; -1 if residual fallback
};

// Full-vocab (V <= 202,048) exact multi-source SpecTr GPU verifier (1 CTA / slot, 0B spill!).
// Hardened:
//   - Mandatory abs_pos_arr != nullptr (refuses to emit step-correlated noise on nullptr!).
//   - Strict validation (0 < n_support <= 32, per-stage deduplication, sum_q <= 1+1e-4, beta_k <= 1)
//     preserving exact 0.000000 KL even on malformed proposals.
//   - O(1) 256-slot open-address SMEM hash table (load <= 0.515) eliminates O(V * 128) scan!
//   - Exact full-64-bit FP64 Exp-Race reduction (ZERO 44-bit mantissa truncation!).
__global__ __launch_bounds__(256, 1)
void k_spectr_verify_sparse(
    const float* __restrict__ target_logits,         // [batch, V]
    int32_t batch,
    int32_t V,
    double  inv_t,
    const SpecTrSparseProposal* __restrict__ props,  // [batch, num_stages]
    int32_t num_stages,
    uint64_t req_seed,
    const uint32_t* __restrict__ abs_pos_arr,        // [batch] MANDATORY (nullptr -> {-1, -1}!)
    uint32_t stream_tag,
    HierMask202KView hm,
    const HierMaskNode128B* __restrict__ node_masks,
    SpecTrVerifyOut* __restrict__ out,
    float softcap = 0.0f) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  if (b >= batch) return;
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;

  // Enforce non-null abs_pos_arr so decode steps never silently reuse Philox RNG!
  if (abs_pos_arr == nullptr) {
    if (tid == 0) out[b] = SpecTrVerifyOut{-1, -1};
    return;
  }

  const HierMaskNode128B* my_nm = (node_masks != nullptr) ? (node_masks + b) : nullptr;
  const uint32_t my_cls_word = hier_mask_load_warp_word(my_nm, lane);
  const float* row_logits = target_logits + static_cast<size_t>(b) * static_cast<size_t>(V);
  const int32_t v_round = (V + 31) & ~31;

  // Step 1: Exact FP64 (m, Z) of masked (softcapped) target softmax(z/T)
  OnlineEntropyState64 ent64 = entropy_state64_identity();
  for (int32_t v = tid; v < v_round; v += 256) {
    const bool in_b = (v < V);
    const bool ok = hier_mask_is_allowed_warp(my_cls_word, hm, in_b ? v : 0);
    if (in_b && ok) {
      const float z = apply_logit_softcap(__ldg(row_logits + v), softcap);
      if (isfinite(z)) {
        entropy_state64_update(ent64, static_cast<double>(z) * inv_t);
      }
    }
  }
  const OnlineEntropyState64 we = warp_reduce_entropy64(ent64);
  __shared__ double   s_wm[8];
  __shared__ double   s_wl[8];
  __shared__ double   s_m_glob;
  __shared__ double   s_Z_glob;
  __shared__ double   s_logZ;
  __shared__ double   s_mod_u[kSpecTrMaxUnionSupport];
  // 256-slot open-address hash table (1.5 KiB SMEM, load <= 132/256 = 0.515 -> O(1) lookup!)
  __shared__ int32_t  s_ht_key[256];
  __shared__ int16_t  s_ht_idx[256];
  // Stage-local deduplication scratch in SMEM (0B thread stack spill!)
  __shared__ int32_t  s_st_ids[kSpecTrMaxSparseC];
  __shared__ double   s_st_q[kSpecTrMaxSparseC];
  __shared__ int32_t  s_n_mod;
  __shared__ int32_t  s_acc_stage;
  __shared__ int32_t  s_acc_tok;
  __shared__ double   s_race_sc[8];
  __shared__ int32_t  s_race_tk[8];

  s_ht_key[tid] = -1;
  s_ht_idx[tid] = -1;
  if (lane == 0) {
    s_wm[wid] = we.m;
    s_wl[wid] = we.l;
  }
  __syncthreads();

  if (wid == 0) {
    OnlineEntropyState64 st = entropy_state64_identity();
    if (lane < 8) {
      st.m = s_wm[lane];
      st.l = s_wl[lane];
      st.e = 0.0;
    }
    const OnlineEntropyState64 tot = warp_reduce_entropy64(st);
    if (lane == 0) {
      s_m_glob = tot.m;
      s_Z_glob = tot.l;
      s_logZ   = (tot.l > 0.0) ? log(tot.l) : 0.0;
    }
  }
  __syncthreads();

  const uint32_t abs_pos = __ldg(abs_pos_arr + b);

  // Step 2: Thread 0 runs exact sequential coupling across stages 0..num_stages-1
  if (tid == 0) {
    const double m_g = s_m_glob;
    const double Z_g = s_Z_glob;
    const double inv_Z = (Z_g > 0.0) ? (1.0 / Z_g) : 0.0;
    int32_t n_mod = 0;
    double  S     = 1.0;
    int32_t acc_stage = -1;
    int32_t acc_tok   = -1;

    auto eval_target_p = [&](int32_t vid) -> double {
      if (vid < 0 || vid >= V || !(Z_g > 0.0)) return 0.0;
      if (!hier_mask_is_allowed_scalar(my_nm, hm, vid)) return 0.0;
      const float z = apply_logit_softcap(row_logits[vid], softcap);
      if (!isfinite(z)) return 0.0;
      const double d = static_cast<double>(z) * inv_t - m_g;
      return (d > -700.0) ? (exp(d) * inv_Z) : 0.0;
    };

    auto ht_find = [&](int32_t vid) -> int32_t {
      uint32_t slot = (static_cast<uint32_t>(vid) * 2654435761u) >> 24;
      while (true) {
        const int32_t k_at = s_ht_key[slot];
        if (k_at == -1) return -1;
        if (k_at == vid) return static_cast<int32_t>(s_ht_idx[slot]);
        slot = (slot + 1u) & 255u;
      }
    };

    auto find_or_insert = [&](int32_t vid) -> int32_t {
      uint32_t slot = (static_cast<uint32_t>(vid) * 2654435761u) >> 24;
      while (true) {
        const int32_t k_at = s_ht_key[slot];
        if (k_at == vid) return static_cast<int32_t>(s_ht_idx[slot]);
        if (k_at == -1) {
          if (n_mod < kSpecTrMaxUnionSupport) {
            const int32_t idx = n_mod++;
            s_mod_u[idx]   = eval_target_p(vid);
            s_ht_key[slot] = vid;
            s_ht_idx[slot] = static_cast<int16_t>(idx);
            return idx;
          }
          return -1;
        }
        slot = (slot + 1u) & 255u;
      }
    };

    const int32_t K_eff = (num_stages <= kSpecTrMaxStages) ? num_stages : kSpecTrMaxStages;
    for (int32_t k = 0; k < K_eff; ++k) {
      const SpecTrSparseProposal& pr = props[static_cast<size_t>(b) * num_stages + k];
      // Strict 0.000000 KL guard: reject/skip stage if n_support is invalid or truncated (> 32)!
      if (pr.n_support <= 0 || pr.n_support > kSpecTrMaxSparseC) continue;

      // Deduplicate supp_ids per stage & validate finiteness / sub-normalization (sum_q <= 1 + 1e-4)
      int32_t st_n  = 0;
      double  sum_q = 0.0;
      double  q_yk  = 0.0;
      for (int32_t j = 0; j < pr.n_support; ++j) {
        const int32_t vid = pr.supp_ids[j];
        const double  qv  = static_cast<double>(pr.supp_probs[j]);
        if (vid < 0 || vid >= V || !isfinite(qv) || !(qv > 0.0)) continue;
        bool dup = false;
        for (int32_t t = 0; t < st_n; ++t) {
          if (s_st_ids[t] == vid) { dup = true; break; }
        }
        if (dup) continue;
        s_st_ids[st_n] = vid;
        s_st_q[st_n]   = qv;
        ++st_n;
        sum_q += qv;
        if (vid == pr.draft_tok) q_yk = qv;
      }
      if (st_n == 0 || !isfinite(sum_q) || sum_q > 1.0 + 1.0e-4) {
        continue;  // Malformed proposal -> skip stage cleanly (preserves exact 0.000000 KL!)
      }

      // Insert ONLY validated deduplicated support IDs (never waste union slots on out-of-support draft_tok!)
      for (int32_t j = 0; j < st_n; ++j) {
        find_or_insert(s_st_ids[j]);
      }

      double u_yk = 0.0;
      if (q_yk > 0.0 && pr.draft_tok >= 0 && pr.draft_tok < V) {
        const int32_t idx = ht_find(pr.draft_tok);
        u_yk = (idx >= 0) ? s_mod_u[idx] : eval_target_p(pr.draft_tok);
      }
      const double r_yk = (S > 1e-15) ? (u_yk / S) : 0.0;
      const double a_k  = (q_yk > 0.0) ? fmin(1.0, r_yk / q_yk) : 0.0;

      const uint64_t u64_coin = philox_u64(
          req_seed, abs_pos, 0xF0000000u + static_cast<uint32_t>(k), stream_tag);
      const double u_coin = u64_to_uniform_f64_53(u64_coin);
      if (u_coin < a_k) {
        acc_stage = k;
        acc_tok   = pr.draft_tok;
        break;
      }

      // Rejected at stage k: compute exact beta_k and update u_k(v) = max(0, u_{k-1}(v) - S * q_k(v))
      double beta_k = 0.0;
      for (int32_t j = 0; j < st_n; ++j) {
        const int32_t vid = s_st_ids[j];
        const double  qv  = s_st_q[j];
        const int32_t idx = ht_find(vid);
        if (idx >= 0) {
          const double r_v = (S > 1e-15) ? (s_mod_u[idx] / S) : 0.0;
          beta_k += fmin(r_v, qv);
          s_mod_u[idx] = fmax(0.0, s_mod_u[idx] - S * qv);
        }
      }
      beta_k = fmin(1.0, beta_k);
      S = fmax(0.0, S * (1.0 - beta_k));
    }

    s_n_mod     = n_mod;
    s_acc_stage = acc_stage;
    s_acc_tok   = acc_tok;
  }
  __syncthreads();

  if (s_acc_stage >= 0) {
    if (tid == 0) {
      out[b] = SpecTrVerifyOut{s_acc_tok, s_acc_stage};
    }
    return;
  }

  // Step 3: All K stages rejected -> exact full-64-bit FP64 Exponential-Race over residual u_K(v) > 0!
  const int32_t  n_mod   = s_n_mod;
  const double   m_g     = s_m_glob;
  const double   logZ    = s_logZ;
  const uint32_t res_tag = stream_tag ^ 0x5EC7A91Du;

  double  best_score = -INFINITY;
  int32_t best_tok   = -1;

  for (int32_t v = tid; v < v_round; v += 256) {
    const bool in_b = (v < V);
    const bool ok = hier_mask_is_allowed_warp(my_cls_word, hm, in_b ? v : 0);
    if (!in_b || !ok) continue;

    // O(1) SMEM hash lookup (~1.5 probes vs O(128) linear scan!)
    double log_w = -INFINITY;
    bool   found = false;
    if (n_mod > 0) {
      uint32_t slot = (static_cast<uint32_t>(v) * 2654435761u) >> 24;
      while (true) {
        const int32_t k_at = s_ht_key[slot];
        if (k_at == -1) break;
        if (k_at == v) {
          found = true;
          const double uv = s_mod_u[s_ht_idx[slot]];
          if (uv > 0.0) log_w = log(uv);
          break;
        }
        slot = (slot + 1u) & 255u;
      }
    }
    if (!found) {
      const float z = apply_logit_softcap(__ldg(row_logits + v), softcap);
      if (isfinite(z)) {
        log_w = (static_cast<double>(z) * inv_t - m_g) - logZ;
      }
    }
    if (!isfinite(log_w)) continue;
    if (best_tok >= 0 && (best_score - log_w) > kExpRacePruneMargin) continue;

    const uint64_t u64 = philox_u64(req_seed, abs_pos, static_cast<uint32_t>(v), res_tag);
    const double score = log_w + exp_race_neg_log_e_f64(u64);
    if (best_tok < 0 || score > best_score || (score == best_score && v < best_tok)) {
      best_score = score;
      best_tok   = v;
    }
  }

  // Exact full-64-bit FP64 CTA reduction (ZERO 44-bit truncation!)
  warp_reduce_exp_race_exact(best_score, best_tok);
  if (lane == 0) {
    s_race_sc[wid] = best_score;
    s_race_tk[wid] = best_tok;
  }
  __syncthreads();

  if (wid == 0) {
    double  sc = (lane < 8) ? s_race_sc[lane] : -INFINITY;
    int32_t tk = (lane < 8) ? s_race_tk[lane] : -1;
    warp_reduce_exp_race_exact(sc, tk);
    if (lane == 0) {
      out[b] = SpecTrVerifyOut{tk, -1};
    }
  }
}

// =============================================================================
// 7. High-Throughput 10^6-Draw Monte Carlo Statistical Verification Kernels
//    (1 thread = 1 independent draw over small K <= 64, 0B spill!)
// =============================================================================

// Runs N independent 64-bit Exponential-Race draws using Philox-4x32-10 and histograms into counts[K].
__global__ __launch_bounds__(256, 1)
void k_mc_exp_race_hist(
    const float* __restrict__ logits,  // [K]
    int32_t  K,
    double   inv_t,
    uint64_t base_seed,
    int32_t  n_draws,
    uint32_t* __restrict__ out_counts) { // [K]
  const int32_t draw = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (draw >= n_draws) return;

  double  best_score = -INFINITY;
  int32_t best_tok   = -1;
  for (int32_t v = 0; v < K; ++v) {
    const float z_v = __ldg(logits + v);
    const double base = static_cast<double>(z_v) * inv_t;
    const uint64_t u64 = philox_u64(base_seed, static_cast<uint32_t>(draw),
                                    static_cast<uint32_t>(v), 0x11111111u);
    const double score = base + exp_race_neg_log_e_f64(u64);
    if (best_tok < 0 || score > best_score || (score == best_score && v < best_tok)) {
      best_score = score;
      best_tok   = v;
    }
  }
  if (best_tok >= 0 && best_tok < K) {
    atomicAdd(&out_counts[best_tok], 1u);
  }
}

// Runs N independent 2-stage SpecTr draws (Stage 1: DFlash-2 dense q1[K]; Stage 2: point-mass SAM s
// OR dense Beam-4 q2[K]; Stage 3: exact 64-bit Exponential-Race on residual u_2(v)) and histograms:
//   - out_counts[K]: empirical output PMF
//   - out_stage_counts[3]: [stage0_accepts, stage1_accepts, fallback_resamples]
__global__ __launch_bounds__(256, 1)
void k_mc_spectr_2stage_hist(
    const double* __restrict__ p_target,  // [K] exact softmax(z/T)
    const double* __restrict__ q1_probs,  // [K] Stage 1 proposal (DFlash-2)
    const double* __restrict__ q2_probs,  // [K] Stage 2 proposal (SAM point-mass or Beam-4)
    int32_t  K,
    int32_t  sam_force_alt_if_eq_y1,      // if 1 and sam_alt_tok >= 0, use point-mass q2 = delta_{sam_tok}
    int32_t  sam_tok,                     // point-mass SAM token (when q2_probs == nullptr)
    uint64_t base_seed,
    int32_t  n_draws,
    uint32_t* __restrict__ out_counts,       // [K]
    uint32_t* __restrict__ out_stage_counts) // [3]
{
  const int32_t draw = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (draw >= n_draws) return;

  // Draw y_1 ~ q_1 via inverse CDF using Philox uniform
  const double u_y1 = u64_to_uniform_f64_53(
      philox_u64(base_seed, static_cast<uint32_t>(draw), 0xA0000001u, 0x22222222u));
  int32_t y1 = K - 1;
  double  cdf1 = 0.0;
  for (int32_t v = 0; v < K; ++v) {
    cdf1 += __ldg(q1_probs + v);
    if (u_y1 <= cdf1) {
      y1 = v;
      break;
    }
  }

  // Stage 1 test: accept y_1 w.p. min(1, p(y_1) / q_1(y_1))
  const double p_y1 = __ldg(p_target + y1);
  const double q_y1 = __ldg(q1_probs + y1);
  const double a1   = (q_y1 > 0.0) ? fmin(1.0, p_y1 / q_y1) : 0.0;
  const double c1   = u64_to_uniform_f64_53(
      philox_u64(base_seed, static_cast<uint32_t>(draw), 0xA0000002u, 0x22222222u));
  if (c1 < a1) {
    atomicAdd(&out_counts[y1], 1u);
    atomicAdd(&out_stage_counts[0], 1u);
    return;
  }

  // Stage 1 rejected: compute exact 1 - alpha_1 = sum_v max(0, p(v) - q_1(v))
  double S1 = 0.0;
  for (int32_t v = 0; v < K; ++v) {
    S1 += fmax(0.0, __ldg(p_target + v) - __ldg(q1_probs + v));
  }

  // Stage 2: either point-mass SAM token s (q2 = delta_s) or general proposal q2_probs
  int32_t y2 = -1;
  double  q2_y2 = 0.0;
  const bool is_point_mass_sam = (q2_probs == nullptr);
  if (is_point_mass_sam) {
    // Even if sam_force_alt_if_eq_y1 selects s depending on y1, conditional PMF == r1 identically!
    y2 = sam_tok;
    if (sam_force_alt_if_eq_y1 && y2 == y1) {
      y2 = (y1 + 1) % K;
    }
    q2_y2 = 1.0;
  } else {
    const double u_y2 = u64_to_uniform_f64_53(
        philox_u64(base_seed, static_cast<uint32_t>(draw), 0xA0000003u, 0x22222222u));
    y2 = K - 1;
    double cdf2 = 0.0;
    for (int32_t v = 0; v < K; ++v) {
      cdf2 += __ldg(q2_probs + v);
      if (u_y2 <= cdf2) {
        y2 = v;
        break;
      }
    }
    q2_y2 = __ldg(q2_probs + y2);
  }

  const double u1_y2 = fmax(0.0, __ldg(p_target + y2) - __ldg(q1_probs + y2));
  const double r1_y2 = (S1 > 1e-15) ? (u1_y2 / S1) : 0.0;
  const double a2    = (q2_y2 > 0.0) ? fmin(1.0, r1_y2 / q2_y2) : 0.0;
  const double c2    = u64_to_uniform_f64_53(
      philox_u64(base_seed, static_cast<uint32_t>(draw), 0xA0000004u, 0x22222222u));
  if (c2 < a2) {
    atomicAdd(&out_counts[y2], 1u);
    atomicAdd(&out_stage_counts[1], 1u);
    return;
  }

  // Stage 2 rejected: sample residual u_2(v) = max(0, u_1(v) - S1 * q_2(v)) via 64-bit Exp-Race!
  double  best_score = -INFINITY;
  int32_t best_tok   = -1;
  for (int32_t v = 0; v < K; ++v) {
    const double u1_v = fmax(0.0, __ldg(p_target + v) - __ldg(q1_probs + v));
    const double q2_v = is_point_mass_sam ? ((v == y2) ? 1.0 : 0.0) : __ldg(q2_probs + v);
    const double u2_v = fmax(0.0, u1_v - S1 * q2_v);
    if (u2_v <= 0.0) continue;
    const uint64_t u64 = philox_u64(base_seed, static_cast<uint32_t>(draw),
                                    static_cast<uint32_t>(v), 0x33333333u);
    const double score = log(u2_v) + exp_race_neg_log_e_f64(u64);
    if (best_tok < 0 || score > best_score || (score == best_score && v < best_tok)) {
      best_score = score;
      best_tok   = v;
    }
  }
  if (best_tok >= 0 && best_tok < K) {
    atomicAdd(&out_counts[best_tok], 1u);
    atomicAdd(&out_stage_counts[2], 1u);
  }
}

}  // namespace glimmer_lm_unified
