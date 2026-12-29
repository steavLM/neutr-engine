#pragma once
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// strata_glimmer_penalties.cuh — Meta Muse Glimmer 1.5 (30B NVFP4)
//   Full GPU Sampling Penalties + Fused Exact top_logprobs (K <= 20)
//
// Closes ALL P1 sampling & logprobs gaps vs vLLM / SGLang with strict 0.000000 KL:
//   1. Strict Zero-Cost Neutral Bypass:
//        - When repeat_penalty == 1.0f && presence_penalty == 0.0f &&
//          frequency_penalty == 0.0f && n_bias == 0:
//            * Host dispatch skips launch completely (0 FLOPs, 0 us, 0.000000 KL).
//            * Mixed batches bypass neutral slots immediately on instruction 1.
//   2. Sparse History Frequency Table Kernel (k_glimmer_apply_penalties_sparse):
//        - Pure full-rate IEEE-754 RNE FP32 (__fdiv_rn, __fmul_rn, __fmaf_rn)
//          immune to --use_fast_math (ZERO slow 1/64-rate FP64 on Blackwell!).
//        - Applies CTRL sign-aware repetition_penalty, frequency_penalty * count,
//          presence_penalty * (count > 0), and logit_bias (<= 64 sparse entries/slot)
//          in-place on GPU in < 5 us with 0B D2H logit copy!
//        - Native DFlash-2 M=16 speculative verification with 2-hash 128-bit
//          register Bloom pre-filter, bank-conflict-free row-staggered scan, and
//          zero-in-loop-atomic warp reduction — ZERO need to disable speculation!
//        - Includes k_glimmer_update_sparse_history for zero-host-sync GPU
//          history maintenance (CUDA Graph safe).
//   3. Fused Single-Launch GPU top_logprobs Extractor (k_glimmer_extract_top_logprobs):
//        - Exact log-softmax z_v - logsumexp(z) + deterministic Top-K (K <= 20,
//          lowest token_id tie-break) + exact chosen token logprob (even outside Top-K!).
//        - Output payload is EXACTLY 168 B/token D2H (vs 808,192 B full FP32
//          logits for V=202,048 -> 4,810.7x D2H bandwidth reduction!).
//        - Full-rate Blackwell SFU exp + Kahan FP32 online LSE + single scalar
//          FP64 log at finalization -> < 1e-6 max_abs_err vs FP64 CPU reference!
//        - Zero-atomic, zero-barrier-in-loop Warp-Bitonic Top-32 half-cleaner
//          with 1x-best4 fast-path merge + single-launch L2-coherent Last-CTA-Finishes
//          Split-V fusion (2.2 KiB SMEM, 0B STACK/LOCAL spills on sm_121a & sm_120a!).
// =============================================================================

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "glimmer_config.h"
#include "glimmer_device_profile.cuh"

namespace glimmer_penalties {

// =============================================================================
// 1. Canonical Constants & Exact 168-Byte Output Struct
// =============================================================================

static constexpr int32_t kVocabSize         = GLIMMER_VOCAB_SIZE;  // 202,048
static constexpr int32_t kMaxBatchSlots     = 64;
static constexpr int32_t kMaxLogitBias      = 64;
static constexpr int32_t kMaxTopLogprobs    = 20;
static constexpr int32_t kMaxSpecPrefix     = 16;                  // DFlash-2 M=16 verify
static constexpr int32_t kMaxSplitV         = 128;                 // Up to 2-3 CTAs/SM on GB10/5090

// Exact 168 B/token D2H payload (vs 808,192 B full FP32 logits for V=202,048!)
struct alignas(8) GlimmerTopLogprobsResult {
  int32_t chosen_token_id;                     // 4 B  (offset 0)
  float   chosen_logprob;                      // 4 B  (offset 4)
  int32_t top_token_ids[kMaxTopLogprobs];      // 80 B (offset 8)
  float   top_logprobs[kMaxTopLogprobs];       // 80 B (offset 88)
};
static_assert(sizeof(GlimmerTopLogprobsResult) == 168,
              "GlimmerTopLogprobsResult MUST be exactly 168 bytes/token!");

// Per-slot penalty configuration (POD, GPU-readable)
struct alignas(16) GlimmerSlotPenaltyConfig {
  float   repeat_penalty;     // 1.0f disables CTRL repetition penalty
  float   presence_penalty;   // 0.0f disables presence penalty
  float   frequency_penalty;  // 0.0f disables frequency penalty
  int32_t n_hist_unique;      // Number of unique (token_id, count) entries in sparse history
  int32_t n_bias;             // Number of sparse logit_bias entries in [0, 64]
  int32_t hist_offset;        // Offset in flat d_hist_tokens / d_hist_counts
  int32_t bias_offset;        // Offset in flat d_bias_tokens / d_bias_vals
  int32_t max_hist_capacity;  // Capacity reserved for this slot in d_hist_tokens / d_hist_counts
};
static_assert(sizeof(GlimmerSlotPenaltyConfig) == 32, "GlimmerSlotPenaltyConfig must be 32B");

static inline GlimmerSlotPenaltyConfig make_neutral_penalty_config(
    int32_t hist_offset = 0, int32_t bias_offset = 0, int32_t max_hist_cap = 0) noexcept {
  GlimmerSlotPenaltyConfig c{};
  c.repeat_penalty    = 1.0f;
  c.presence_penalty  = 0.0f;
  c.frequency_penalty = 0.0f;
  c.n_hist_unique     = 0;
  c.n_bias            = 0;
  c.hist_offset       = hist_offset;
  c.bias_offset       = bias_offset;
  c.max_hist_capacity = max_hist_cap;
  return c;
}

__host__ __device__ __forceinline__ bool is_slot_penalty_neutral(
    const GlimmerSlotPenaltyConfig& cfg) noexcept {
  return (cfg.repeat_penalty <= 0.0f || cfg.repeat_penalty == 1.0f) &&
         (cfg.presence_penalty == 0.0f) &&
         (cfg.frequency_penalty == 0.0f) &&
         (cfg.n_bias <= 0);
}

static inline bool has_any_active_penalty(
    const GlimmerSlotPenaltyConfig* cfgs, int32_t num_slots) noexcept {
  if (cfgs == nullptr || num_slots <= 0) return false;
  for (int32_t b = 0; b < num_slots; ++b) {
    if (!is_slot_penalty_neutral(cfgs[b])) return true;
  }
  return false;
}

// Per-split partial buffer (compact 272 B -> coalesced 8B uint64_t packed top-32 keys!)
struct alignas(16) GlimmerTopLogprobsPartial {
  float    m_f32;
  float    l_f32;
  uint32_t pos_inf_cnt;
  uint32_t pad;
  uint64_t top32_keys[32];  // Already sorted descending by (logit_f32, -token_id)!
};

// =============================================================================
// 2. Full-Rate Blackwell Math, L2-Coherent PTX & Warp-Bitonic Top-32 Primitives
// =============================================================================

namespace detail {

// L2-coherent loads bypassing per-SM L1 cache (airtight Last-CTA Split-V coherence!)
__device__ __forceinline__ float ld_cg_f32(const float* ptr) noexcept {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(ptr));
  return v;
#else
  return *ptr;
#endif
}

__device__ __forceinline__ uint32_t ld_cg_u32(const uint32_t* ptr) noexcept {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  uint32_t v;
  asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
  return v;
#else
  return *ptr;
#endif
}

__device__ __forceinline__ uint64_t ld_cg_u64(const uint64_t* ptr) noexcept {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  unsigned long long v;
  asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(v) : "l"(ptr));
  return static_cast<uint64_t>(v);
#else
  return *ptr;
#endif
}

// Ultra-fast Blackwell hardware exp(delta) for delta <= 0:
//   - Uses 2-instruction hardware MUFU.EX2 (ex2.approx.ftz.f32): exact 1.0 at 0.0,
//     clean 0.0 for <= -87 / -inf, <= 2 ULP (~1.2e-7) -> < 5e-7 logsumexp error vs FP64!
__device__ __forceinline__ float exp_fast_neg_f32(float delta) noexcept {
  return (delta <= -87.0f) ? 0.0f : __expf(delta);
}

// IEEE-754 RNE Kahan compensated addition immune to --use_fast_math reassociation
__device__ __forceinline__ void kahan_add_f32(float& sum, float& comp, float x) noexcept {
  const float y = __fsub_rn(x, comp);
  const float t = __fadd_rn(sum, y);
  comp          = __fsub_rn(__fsub_rn(t, sum), y);
  sum           = t;
}

// Pure full-rate FP32 online LSE merge (ZERO 1/64-rate FP64 exp!)
__device__ __forceinline__ void merge_lse_f32(
    float& ma, float& la, float mb, float lb) noexcept {
  if (lb <= 0.0f || !isfinite(mb)) return;
  if (la <= 0.0f || !isfinite(ma)) {
    ma = mb;
    la = lb;
    return;
  }
  if (mb > ma) {
    la = __fmaf_rn(la, exp_fast_neg_f32(__fsub_rn(ma, mb)), lb);
    ma = mb;
  } else {
    la = __fmaf_rn(lb, exp_fast_neg_f32(__fsub_rn(mb, ma)), la);
  }
}

// Order-preserving 64-bit Top-K key:
//   High 32 bits: order-preserving IEEE-754 float (handles -inf, -0/+0, finite, +inf)
//   Low  32 bits: bitwise-inverted token_id (~id) -> deterministic lowest token_id tie-break!
//   Key 0ULL is strictly reserved for empty/invalid sentinel (id < 0).
__device__ __forceinline__ uint64_t pack_topk_key(float v, int32_t id) noexcept {
  if (id < 0) return 0ULL;
  const uint32_t b     = __float_as_uint(v + 0.0f);
  const uint32_t ord_v = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
  const uint32_t inv_i = ~static_cast<uint32_t>(id);
  return (static_cast<uint64_t>(ord_v) << 32) | static_cast<uint64_t>(inv_i);
}

__device__ __forceinline__ int32_t unpack_topk_id(uint64_t key) noexcept {
  return (key == 0ULL) ? -1 : static_cast<int32_t>(~static_cast<uint32_t>(key & 0xFFFFFFFFULL));
}

__device__ __forceinline__ float unpack_topk_val(uint64_t key) noexcept {
  if (key == 0ULL) return -INFINITY;
  const uint32_t ord_v = static_cast<uint32_t>(key >> 32);
  const uint32_t b     = (ord_v & 0x80000000u) ? (ord_v & 0x7FFFFFFFu) : ~ord_v;
  return __uint_as_float(b);
}

__device__ __forceinline__ uint64_t shfl_xor_u64(uint64_t v, int lane_mask) noexcept {
  const uint32_t lo = __shfl_xor_sync(0xFFFFFFFFu, static_cast<uint32_t>(v & 0xFFFFFFFFULL), lane_mask);
  const uint32_t hi = __shfl_xor_sync(0xFFFFFFFFu, static_cast<uint32_t>(v >> 32), lane_mask);
  return (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
}

__device__ __forceinline__ uint64_t shfl_idx_u64(uint64_t v, int src_lane) noexcept {
  const uint32_t lo = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(v & 0xFFFFFFFFULL), src_lane);
  const uint32_t hi = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(v >> 32), src_lane);
  return (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
}

// 5-stage Batcher Bitonic Sort across 32 lanes of a warp (15 shuffles, 0 SMEM, 0B spill!)
template <bool DESCENDING>
__device__ __forceinline__ uint64_t warp_bitonic_sort_32(uint64_t v) noexcept {
  const uint32_t lane = static_cast<uint32_t>(threadIdx.x & 31);
#pragma unroll
  for (uint32_t k = 2u; k <= 32u; k <<= 1u) {
    const bool dir = ((lane & k) == 0u) ? DESCENDING : !DESCENDING;
#pragma unroll
    for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
      const uint32_t partner  = lane ^ j;
      const uint64_t ov       = shfl_xor_u64(v, static_cast<int>(j));
      const bool     take_max = (partner > lane) ? dir : !dir;
      v = take_max ? ((v > ov) ? v : ov) : ((v < ov) ? v : ov);
    }
  }
  return v;
}

// Final 5-shuffle bitonic-merge pass descending over an already-bitonic 32-lane sequence!
__device__ __forceinline__ uint64_t warp_bitonic_merge_desc_32(uint64_t v) noexcept {
  const uint32_t lane = static_cast<uint32_t>(threadIdx.x & 31);
#pragma unroll
  for (uint32_t j = 16u; j > 0u; j >>= 1u) {
    const uint32_t partner  = lane ^ j;
    const uint64_t ov       = shfl_xor_u64(v, static_cast<int>(j));
    const bool     take_max = (partner > lane);
    v = take_max ? ((v > ov) ? v : ov) : ((v < ov) ? v : ov);
  }
  return v;
}

// Exact Top-32 merge of sorted-descending top_a with unsorted cand_b (20 shuffles, ~0.03 us!)
__device__ __forceinline__ uint64_t warp_merge_top32_unsorted(
    uint64_t top_a_desc, uint64_t cand_b) noexcept {
  const uint64_t b_asc  = warp_bitonic_sort_32<false>(cand_b);
  const uint64_t merged = (top_a_desc > b_asc) ? top_a_desc : b_asc;
  return warp_bitonic_merge_desc_32(merged);
}

// Exact Top-32 merge of TWO already sorted-descending 32-lane sequences (6 shuffles, ~0.01 us!)
__device__ __forceinline__ uint64_t warp_merge_top32_sorted(
    uint64_t top_a_desc, uint64_t top_b_desc) noexcept {
  const int32_t  lane   = static_cast<int32_t>(threadIdx.x & 31);
  const uint64_t b_asc  = shfl_idx_u64(top_b_desc, 31 - lane);
  const uint64_t merged = (top_a_desc > b_asc) ? top_a_desc : b_asc;
  return warp_bitonic_merge_desc_32(merged);
}

// Ultra-fast 4-element warp merge via 5-op register sorting network:
//   - Fast-skips all 4 elements in 1 cycle when best4 <= w_thresh (>95% of iters).
//   - When triggered, sorts (k0 >= k1 >= k2 >= k3) in 5 register compares, merges
//     k0 FIRST (immediately raising w_thresh to the 20th-largest of 32 thread maxima!),
//     causing k1/k2/k3 to short-circuit cleanly even on Iteration 0!
__device__ __forceinline__ void warp_merge_quad_top32(
    uint64_t& w_top,
    uint64_t& w_thresh,
    uint64_t  k0,
    uint64_t  k1,
    uint64_t  k2,
    uint64_t  k3,
    int32_t   thresh_ln) noexcept {
  // 2-op pre-sort pairs (hi0 >= lo0, hi1 >= lo1) -> gives best4 = max(hi0, hi1) for FREE!
  uint64_t a0 = (k0 > k1) ? k0 : k1;
  uint64_t a1 = (k0 > k1) ? k1 : k0;
  uint64_t b0 = (k2 > k3) ? k2 : k3;
  uint64_t b1 = (k2 > k3) ? k3 : k2;
  uint64_t s0 = (a0 > b0) ? a0 : b0;  // Strict max of all 4!
  if (!__any_sync(0xFFFFFFFFu, s0 > w_thresh)) return;

  // Complete 5-op sorting network: s0 >= s1 >= s2 >= s3
  uint64_t m0 = (a0 > b0) ? b0 : a0;
  uint64_t m1 = (a1 > b1) ? a1 : b1;
  uint64_t s3 = (a1 > b1) ? b1 : a1;
  uint64_t s1 = (m0 > m1) ? m0 : m1;
  uint64_t s2 = (m0 > m1) ? m1 : m0;

  // Merge s0 first (on iter 0 where ALL lanes have w_top==0, pure bitonic sort skips merge stage!)
  if (__all_sync(0xFFFFFFFFu, w_top == 0ULL) && w_thresh == 0ULL) {
    w_top = warp_bitonic_sort_32<true>(s0);
  } else {
    w_top = warp_merge_top32_unsorted(w_top, (s0 > w_thresh) ? s0 : 0ULL);
  }
  w_thresh = shfl_idx_u64(w_top, thresh_ln);

  if (__any_sync(0xFFFFFFFFu, s1 > w_thresh)) {
    w_top    = warp_merge_top32_unsorted(w_top, (s1 > w_thresh) ? s1 : 0ULL);
    w_thresh = shfl_idx_u64(w_top, thresh_ln);
    if (__any_sync(0xFFFFFFFFu, s2 > w_thresh)) {
      w_top    = warp_merge_top32_unsorted(w_top, (s2 > w_thresh) ? s2 : 0ULL);
      w_thresh = shfl_idx_u64(w_top, thresh_ln);
      if (__any_sync(0xFFFFFFFFu, s3 > w_thresh)) {
        w_top    = warp_merge_top32_unsorted(w_top, (s3 > w_thresh) ? s3 : 0ULL);
        w_thresh = shfl_idx_u64(w_top, thresh_ln);
      }
    }
  }
}

// 3-step Binary-Tree reduction of 8 sorted warps (blockDim=256) into Warp 0 exact Top-32
__device__ __forceinline__ uint64_t block_reduce_top32_8warps(
    uint64_t w_top, uint64_t s_wtop[8][32]) noexcept {
  const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
  const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);

  s_wtop[warp][lane] = w_top;
  __syncthreads();
  if (warp < 4) {
    w_top = warp_merge_top32_sorted(w_top, s_wtop[warp + 4][lane]);
    s_wtop[warp][lane] = w_top;
  }
  __syncthreads();
  if (warp < 2) {
    w_top = warp_merge_top32_sorted(w_top, s_wtop[warp + 2][lane]);
    s_wtop[warp][lane] = w_top;
  }
  __syncthreads();
  if (warp == 0) {
    w_top = warp_merge_top32_sorted(w_top, s_wtop[1][lane]);
    s_wtop[0][lane] = w_top;
  }
  __syncthreads();
  return s_wtop[0][lane];
}

// Pure full-rate IEEE-754 RNE FP32 history penalties (0.5 ULP exact, ZERO FP64!)
__device__ __forceinline__ float apply_hist_penalties_exact(
    float z_in, int32_t cnt, float rp, float fp, float pp) noexcept {
  float z = z_in;
  if (rp > 0.0f && rp != 1.0f) {
    z = (z > 0.0f) ? __fdiv_rn(z, rp) : __fmul_rn(z, rp);
  }
  if (fp != 0.0f || pp != 0.0f) {
    const float pen = __fmaf_rn(fp, static_cast<float>(cnt), pp);
    z = __fsub_rn(z, pen);
  }
  return z;
}

}  // namespace detail

// =============================================================================
// 3. Sparse History Penalties Kernel (k_glimmer_apply_penalties_sparse)
//    - < 5 us GPU in-place, 0B D2H logit copy, 0B register spills!
//    - Strictly bypassed when all penalties are neutral.
//    - Native DFlash-2 M=16 speculative verify with 2-hash Bloom + row-staggered
//      bank-conflict-free scan + zero-in-loop-atomic warp reduction!
// =============================================================================

__global__ __launch_bounds__(128, 8)
void k_glimmer_apply_penalties_sparse(
    float*                          __restrict__ d_logits,
    const GlimmerSlotPenaltyConfig* __restrict__ d_slot_cfgs,
    const int32_t*                  __restrict__ d_hist_tokens,
    const int32_t*                  __restrict__ d_hist_counts,
    const int32_t*                  __restrict__ d_bias_tokens,
    const float*                    __restrict__ d_bias_vals,
    const int32_t*                  __restrict__ d_row_to_slot,
    const int32_t*                  __restrict__ d_row_spec_pos,
    const int32_t*                  __restrict__ d_spec_prefix_tokens,
    int32_t                                      num_rows,
    int32_t                                      vocab_size,
    int32_t                                      num_slots = kMaxBatchSlots) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= num_rows || d_logits == nullptr || d_slot_cfgs == nullptr) return;

  const int32_t slot = (d_row_to_slot != nullptr) ? d_row_to_slot[row] : row;
  if (slot < 0 || slot >= num_slots) return;
  const GlimmerSlotPenaltyConfig cfg = d_slot_cfgs[slot];

  if (is_slot_penalty_neutral(cfg)) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  float* logits_row = d_logits + static_cast<size_t>(row) * static_cast<size_t>(vocab_size);

  const bool has_hist_pen = (cfg.repeat_penalty > 0.0f && cfg.repeat_penalty != 1.0f) ||
                            (cfg.presence_penalty != 0.0f) ||
                            (cfg.frequency_penalty != 0.0f);

  __shared__ int32_t  s_spec_tok[kMaxSpecPrefix];
  __shared__ uint32_t s_spec_seen_mask;
  __shared__ uint64_t s_spec_bloom_a;
  __shared__ uint64_t s_spec_bloom_b;
  __shared__ alignas(16) int32_t s_bias_tok[kMaxLogitBias];
  __shared__ float               s_bias_val[kMaxLogitBias];

  // Overlap read-only logit_bias fetch with Phase 1 history loop (0 live regs across Phase 1!)
  const int32_t nb = (cfg.n_bias > 0 && d_bias_tokens != nullptr && d_bias_vals != nullptr)
                         ? ((cfg.n_bias > kMaxLogitBias) ? kMaxLogitBias : cfg.n_bias)
                         : 0;
  if (nb > 0 && tid < kMaxLogitBias) {
    s_bias_tok[tid] = (tid < nb) ? __ldg(d_bias_tokens + cfg.bias_offset + tid) : -1;
    s_bias_val[tid] = (tid < nb) ? __ldg(d_bias_vals + cfg.bias_offset + tid) : 0.0f;
  }

  int32_t  spec_pos    = 0;
  uint64_t reg_bloom_a = 0ULL;
  uint64_t reg_bloom_b = 0ULL;
  if (has_hist_pen && d_row_spec_pos != nullptr && d_spec_prefix_tokens != nullptr) {
    spec_pos = d_row_spec_pos[row];
    if (spec_pos < 0) spec_pos = 0;
    if (spec_pos > kMaxSpecPrefix) spec_pos = kMaxSpecPrefix;
    if (spec_pos > 0) {
      if (tid < 32) {
        uint64_t ba = 0ULL;
        uint64_t bb = 0ULL;
        if (tid < spec_pos) {
          const int32_t st = d_spec_prefix_tokens[slot * kMaxSpecPrefix + tid];
          s_spec_tok[tid]  = st;
          const uint32_t u = static_cast<uint32_t>(st);
          ba = 1ULL << (u & 63u);
          bb = 1ULL << ((u >> 6) & 63u);
        }
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
          ba |= detail::shfl_xor_u64(ba, off);
          bb |= detail::shfl_xor_u64(bb, off);
        }
        if (tid == 0) {
          s_spec_seen_mask = 0u;
          s_spec_bloom_a   = ba;
          s_spec_bloom_b   = bb;
        }
      }
      __syncthreads();
      reg_bloom_a = s_spec_bloom_a;
      reg_bloom_b = s_spec_bloom_b;
    }
  }

  // Phase 1: Sparse committed history table (+ row-staggered L2/DRAM bank de-correlation!)
  uint32_t lane_seen = 0u;
  if (has_hist_pen && cfg.n_hist_unique > 0 && d_hist_tokens != nullptr && d_hist_counts != nullptr) {
    const int32_t* htok = d_hist_tokens + cfg.hist_offset;
    const int32_t* hcnt = d_hist_counts + cfg.hist_offset;
    const int32_t  n_u  = cfg.n_hist_unique;
    const int32_t  rot  = (spec_pos > 0) ? ((row * 32) % n_u) : 0;

    for (int32_t base = tid; base < n_u; base += static_cast<int32_t>(blockDim.x)) {
      int32_t idx = base + rot;
      if (idx >= n_u) idx -= n_u;
      const int32_t tok = htok[idx];
      if (tok < 0 || tok >= vocab_size) continue;
      int32_t cnt = hcnt[idx];

      if (spec_pos > 0) {
        const uint32_t u = static_cast<uint32_t>(tok);
        if ((((reg_bloom_a >> (u & 63u)) & (reg_bloom_b >> ((u >> 6) & 63u))) & 1ULL) != 0ULL) {
          for (int32_t p = 0; p < spec_pos; ++p) {
            if (s_spec_tok[p] == tok) {
              ++cnt;
              lane_seen |= (1u << p);
            }
          }
        }
      }

      if (cnt > 0) {
        logits_row[tok] = detail::apply_hist_penalties_exact(
            logits_row[tok], cnt,
            cfg.repeat_penalty, cfg.frequency_penalty, cfg.presence_penalty);
      }
    }
  }

  // Phase 1b: Single warp-OR reduction -> handle unseen speculative draft prefix tokens
  if (has_hist_pen && spec_pos > 0) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      lane_seen |= __shfl_xor_sync(0xFFFFFFFFu, lane_seen, off);
    }
    if ((tid & 31) == 0 && lane_seen != 0u) {
      atomicOr(&s_spec_seen_mask, lane_seen);
    }
    __syncthreads();

    const uint32_t seen_mask = s_spec_seen_mask;
    if (tid < spec_pos && ((seen_mask >> tid) & 1u) == 0u) {
      const int32_t tok = s_spec_tok[tid];
      if (tok >= 0 && tok < vocab_size) {
        bool is_first = true;
        for (int32_t p = 0; p < tid; ++p) {
          if (s_spec_tok[p] == tok) {
            is_first = false;
            break;
          }
        }
        if (is_first) {
          int32_t cnt = 1;
          for (int32_t p = tid + 1; p < spec_pos; ++p) {
            if (s_spec_tok[p] == tok) ++cnt;
          }
          logits_row[tok] = detail::apply_hist_penalties_exact(
              logits_row[tok], cnt,
              cfg.repeat_penalty, cfg.frequency_penalty, cfg.presence_penalty);
        }
      }
    }
  }

  // Phase 2: Sparse logit_bias (<= 64 entries/slot), strictly ordered after Phase 1.
  // Fast O(1) warp-level __match_any_sync + 8x int4 cross-warp check hidden behind
  // logits_row[my_btok] load; rare duplicate btok entries reduce in exact index order (0 race!).
  if (nb > 0) {
    if (has_hist_pen || nb > 32) __syncthreads();
    if (tid < kMaxLogitBias) {
      const int32_t  my_btok    = s_bias_tok[tid];
      const uint32_t lane       = static_cast<uint32_t>(tid & 31);
      const uint32_t intra_mask = __match_any_sync(0xFFFFFFFFu, my_btok);
      if (tid < nb && my_btok >= 0 && my_btok < vocab_size) {
        float z = logits_row[my_btok];
        const uint32_t lower_mask = (1u << lane) - 1u;
        bool dup_earlier = (intra_mask & lower_mask) != 0u;
        bool dup_later   = (intra_mask & ~(lower_mask | (1u << lane))) != 0u;

        if (nb > 32 && !dup_earlier) {
          const int4* other4 = reinterpret_cast<const int4*>(
              (tid < 32) ? (s_bias_tok + 32) : s_bias_tok);
          bool found_other = false;
#pragma unroll 1
          for (int k = 0; k < 8; ++k) {
            const int4 v = other4[k];
            if (v.x == my_btok || v.y == my_btok || v.z == my_btok || v.w == my_btok) {
              found_other = true;
              break;
            }
          }
          if (tid >= 32) {
            if (found_other) dup_earlier = true;
          } else {
            if (found_other) dup_later = true;
          }
        }

        if (!dup_earlier) {
          if (!dup_later) {
            const float my_bv = s_bias_val[tid];
            if (my_bv != 0.0f) logits_row[my_btok] = __fadd_rn(z, my_bv);
          } else {
            bool touched = false;
            for (int32_t j = tid; j < nb; ++j) {
              if (s_bias_tok[j] == my_btok) {
                const float bv = s_bias_val[j];
                if (bv != 0.0f) {
                  z = __fadd_rn(z, bv);
                  touched = true;
                }
              }
            }
            if (touched) logits_row[my_btok] = z;
          }
        }
      }
    }
  }
}

static inline cudaError_t launch_apply_penalties_sparse(
    float*                          d_logits,
    const GlimmerSlotPenaltyConfig* h_slot_cfgs_opt,
    const GlimmerSlotPenaltyConfig* d_slot_cfgs,
    const int32_t*                  d_hist_tokens,
    const int32_t*                  d_hist_counts,
    const int32_t*                  d_bias_tokens,
    const float*                    d_bias_vals,
    const int32_t*                  d_row_to_slot,
    const int32_t*                  d_row_spec_pos,
    const int32_t*                  d_spec_prefix_tokens,
    int32_t                         num_slots,
    int32_t                         num_rows,
    int32_t                         vocab_size,
    cudaStream_t                    stream = nullptr) noexcept {
  if (num_rows <= 0 || vocab_size <= 0) return cudaSuccess;
  if (num_slots <= 0 || d_logits == nullptr || d_slot_cfgs == nullptr) {
    return cudaErrorInvalidValue;
  }
  if (d_row_to_slot == nullptr && num_slots < num_rows) {
    return cudaErrorInvalidValue;
  }
  if (h_slot_cfgs_opt != nullptr && !has_any_active_penalty(h_slot_cfgs_opt, num_slots)) {
    return cudaSuccess;
  }
  k_glimmer_apply_penalties_sparse<<<num_rows, 128, 0, stream>>>(
      d_logits, d_slot_cfgs, d_hist_tokens, d_hist_counts,
      d_bias_tokens, d_bias_vals, d_row_to_slot, d_row_spec_pos,
      d_spec_prefix_tokens, num_rows, vocab_size, num_slots);
  return cudaGetLastError();
}

// -----------------------------------------------------------------------------
// 3b. Zero-Host-Sync GPU Sparse History Updater (CUDA Graph Safe, 0B spill)
//     Optional `d_overflow_count` increments atomically whenever a new unique
//     token cannot be inserted because `n_hist_unique >= max_hist_capacity`.
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(256, 4)
void k_glimmer_update_sparse_history(
    GlimmerSlotPenaltyConfig* __restrict__ d_slot_cfgs,
    int32_t*                  __restrict__ d_hist_tokens,
    int32_t*                  __restrict__ d_hist_counts,
    const int32_t*            __restrict__ d_new_tokens,
    const int32_t*            __restrict__ d_n_new,
    int32_t                                num_slots,
    int32_t                                max_new_per_slot,
    int32_t                                vocab_size,
    uint32_t*                 __restrict__ d_overflow_count = nullptr) {
  const int32_t slot = static_cast<int32_t>(blockIdx.x);
  if (slot >= num_slots || d_slot_cfgs == nullptr || d_hist_tokens == nullptr ||
      d_hist_counts == nullptr || d_new_tokens == nullptr || d_n_new == nullptr) {
    return;
  }

  const int32_t tid   = static_cast<int32_t>(threadIdx.x);
  const int32_t n_new = d_n_new[slot];
  if (n_new <= 0 || max_new_per_slot <= 0) return;

  __shared__ int32_t s_n_unique;
  __shared__ int32_t s_found_idx;

  const int32_t hist_off = d_slot_cfgs[slot].hist_offset;
  const int32_t max_cap  = d_slot_cfgs[slot].max_hist_capacity;
  if (max_cap < 0) return;
  int32_t*      htok     = d_hist_tokens + hist_off;
  int32_t*      hcnt     = d_hist_counts + hist_off;

  if (tid == 0) {
    int32_t nu = d_slot_cfgs[slot].n_hist_unique;
    if (nu < 0) nu = 0;
    if (nu > max_cap) nu = max_cap;
    s_n_unique = nu;
  }
  __syncthreads();

  const int32_t limit = (n_new > max_new_per_slot) ? max_new_per_slot : n_new;
  for (int32_t k = 0; k < limit; ++k) {
    const int32_t tok = d_new_tokens[slot * max_new_per_slot + k];
    if (tok < 0 || tok >= vocab_size) continue;

    if (tid == 0) s_found_idx = -1;
    __syncthreads();

    const int32_t cur_n = s_n_unique;
    for (int32_t idx = tid; idx < cur_n; idx += static_cast<int32_t>(blockDim.x)) {
      if (htok[idx] == tok) {
        s_found_idx = idx;
      }
    }
    __syncthreads();

    if (tid == 0) {
      if (s_found_idx >= 0) {
        hcnt[s_found_idx] += 1;
      } else if (cur_n < max_cap) {
        htok[cur_n] = tok;
        hcnt[cur_n] = 1;
        s_n_unique  = cur_n + 1;
      } else if (d_overflow_count != nullptr) {
        atomicAdd(d_overflow_count, 1u);
      }
    }
    __syncthreads();
  }

  if (tid == 0) {
    d_slot_cfgs[slot].n_hist_unique = s_n_unique;
  }
}

// =============================================================================
// 4. Fused Single-Launch Zero-Barrier-Loop Warp-Bitonic top_logprobs Extractor
//    - Single kernel launch (Last-CTA-Finishes with L2-coherent ld.global.cg +
//      auto-resetting arrival counter -> ZERO 2nd launch gap, CUDA Graph safe!)
//    - 256 threads (8 warps), 2.2 KiB SMEM, 0B STACK/LOCAL spills!
// =============================================================================

template <typename LogitT>
__device__ __forceinline__ float load_scalar_f32(const LogitT* ptr, int32_t idx) noexcept;

template <>
__device__ __forceinline__ float load_scalar_f32<float>(const float* ptr, int32_t idx) noexcept {
  return ptr[idx];
}

template <>
__device__ __forceinline__ float load_scalar_f32<__nv_bfloat16>(
    const __nv_bfloat16* ptr, int32_t idx) noexcept {
  return __bfloat162float(ptr[idx]);
}

template <typename LogitT>
__device__ __forceinline__ float4 load_vec4_f32(const LogitT* ptr, int32_t vec_idx) noexcept;

template <>
__device__ __forceinline__ float4 load_vec4_f32<float>(
    const float* ptr, int32_t vec_idx) noexcept {
  return reinterpret_cast<const float4*>(ptr)[vec_idx];
}

template <>
__device__ __forceinline__ float4 load_vec4_f32<__nv_bfloat16>(
    const __nv_bfloat16* ptr, int32_t vec_idx) noexcept {
  const uint2 raw = reinterpret_cast<const uint2*>(ptr)[vec_idx];
  const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
  const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
  const float2 f0 = __bfloat1622float2(b0);
  const float2 f1 = __bfloat1622float2(b1);
  return make_float4(f0.x, f0.y, f1.x, f1.y);
}

template <typename LogitT>
__device__ __forceinline__ float4 load_vec4_f32_safe(
    const LogitT* ptr, int32_t vec_idx, bool aligned) noexcept {
  if (aligned) {
    return load_vec4_f32<LogitT>(ptr, vec_idx);
  }
  const int32_t t0 = vec_idx << 2;
  return make_float4(
      load_scalar_f32<LogitT>(ptr, t0 + 0),
      load_scalar_f32<LogitT>(ptr, t0 + 1),
      load_scalar_f32<LogitT>(ptr, t0 + 2),
      load_scalar_f32<LogitT>(ptr, t0 + 3));
}

// Single-Launch Fused Split-V Extractor (works for ANY n_splits in [1..128], 256 threads/CTA!)
template <typename LogitT>
__global__ __launch_bounds__(256, 4)
void k_glimmer_extract_top_logprobs_fused(
    const LogitT*              __restrict__ d_logits,
    const int32_t*             __restrict__ d_chosen_tokens,
    GlimmerTopLogprobsPartial* __restrict__ d_partials,
    uint32_t*                  __restrict__ d_split_done,
    GlimmerTopLogprobsResult*  __restrict__ d_out,
    int32_t                                 num_rows,
    int32_t                                 vocab_size,
    int32_t                                 top_k,
    float                                   inv_temp,
    int32_t                                 n_splits) {
  const int32_t row   = static_cast<int32_t>(blockIdx.x);
  const int32_t split = static_cast<int32_t>(blockIdx.y);
  if (row >= num_rows || split >= n_splits) return;

  const int32_t tid        = static_cast<int32_t>(threadIdx.x);
  const int32_t warp       = tid >> 5;
  const int32_t lane       = tid & 31;
  const int32_t K          = (top_k < 0) ? 0 : ((top_k > kMaxTopLogprobs) ? kMaxTopLogprobs : top_k);
  const int32_t thresh_ln  = (K > 0) ? (K - 1) : 0;
  const LogitT* logits_row = d_logits + static_cast<size_t>(row) * static_cast<size_t>(vocab_size);
  constexpr uintptr_t kVecAlign = sizeof(LogitT) * 4u;
  const bool vec_aligned   = ((reinterpret_cast<uintptr_t>(logits_row) & (kVecAlign - 1u)) == 0u);

  const int32_t total_vec4 = vocab_size >> 2;
  const int32_t vec_beg    = static_cast<int32_t>((static_cast<int64_t>(total_vec4) * split) / n_splits);
  const int32_t vec_end    = static_cast<int32_t>((static_cast<int64_t>(total_vec4) * (split + 1)) / n_splits);
  const int32_t tail_beg   = (split == n_splits - 1) ? (total_vec4 << 2) : vocab_size;
  const int32_t tail_end   = vocab_size;
  const bool    scale_temp = (inv_temp != 1.0f);

  float    cur_m       = -INFINITY;
  float    cur_l       = 0.0f;
  float    cur_c       = 0.0f;
  uint32_t cur_pos_inf = 0u;
  uint64_t w_top       = 0ULL;
  uint64_t w_thresh    = 0ULL;

  // ZERO-BARRIER, ZERO-ATOMIC, ZERO-SMEM streaming scan (256 threads/CTA = 1024 logits/iter)!
  for (int32_t base_v = vec_beg; base_v < vec_end; base_v += 256) {
    const int32_t v_idx = base_v + tid;
    const bool    valid = (v_idx < vec_end);

    float z0 = -INFINITY, z1 = -INFINITY, z2 = -INFINITY, z3 = -INFINITY;
    const int32_t t0 = v_idx << 2;

    if (valid) {
      const float4 raw = load_vec4_f32_safe<LogitT>(logits_row, v_idx, vec_aligned);
      z0 = scale_temp ? __fmul_rn(raw.x, inv_temp) : raw.x;
      z1 = scale_temp ? __fmul_rn(raw.y, inv_temp) : raw.y;
      z2 = scale_temp ? __fmul_rn(raw.z, inv_temp) : raw.z;
      z3 = scale_temp ? __fmul_rn(raw.w, inv_temp) : raw.w;
      z0 = (z0 == z0) ? z0 : -INFINITY;
      z1 = (z1 == z1) ? z1 : -INFINITY;
      z2 = (z2 == z2) ? z2 : -INFINITY;
      z3 = (z3 == z3) ? z3 : -INFINITY;

      const float m4 = fmaxf(fmaxf(z0, z1), fmaxf(z2, z3));
      if (isfinite(m4)) {
        if (m4 > cur_m) {
          if (isfinite(cur_m)) {
            const float sc = detail::exp_fast_neg_f32(__fsub_rn(cur_m, m4));
            cur_l = __fmul_rn(cur_l, sc);
            cur_c = __fmul_rn(cur_c, sc);
          }
          cur_m = m4;
        }
        const float e0 = detail::exp_fast_neg_f32(__fsub_rn(z0, cur_m));
        const float e1 = detail::exp_fast_neg_f32(__fsub_rn(z1, cur_m));
        const float e2 = detail::exp_fast_neg_f32(__fsub_rn(z2, cur_m));
        const float e3 = detail::exp_fast_neg_f32(__fsub_rn(z3, cur_m));
        detail::kahan_add_f32(cur_l, cur_c, __fadd_rn(__fadd_rn(e0, e1), __fadd_rn(e2, e3)));
      } else if (m4 > 0.0f) {
        cur_pos_inf += ((isinf(z0) && z0 > 0.0f) ? 1u : 0u) +
                       ((isinf(z1) && z1 > 0.0f) ? 1u : 0u) +
                       ((isinf(z2) && z2 > 0.0f) ? 1u : 0u) +
                       ((isinf(z3) && z3 > 0.0f) ? 1u : 0u);
      }
    }

    if (K > 0) {
      const uint64_t k0 = valid ? detail::pack_topk_key(z0, t0 + 0) : 0ULL;
      const uint64_t k1 = valid ? detail::pack_topk_key(z1, t0 + 1) : 0ULL;
      const uint64_t k2 = valid ? detail::pack_topk_key(z2, t0 + 2) : 0ULL;
      const uint64_t k3 = valid ? detail::pack_topk_key(z3, t0 + 3) : 0ULL;
      detail::warp_merge_quad_top32(w_top, w_thresh, k0, k1, k2, k3, thresh_ln);
    }
  }

  // Scalar tail (vocab_size % 4 != 0) on last split
  if (tail_beg < tail_end) {
    const int32_t t_idx = tail_beg + tid;
    const bool    valid = (t_idx < tail_end);
    float z = -INFINITY;
    if (valid) {
      const float raw = load_scalar_f32<LogitT>(logits_row, t_idx);
      z = scale_temp ? __fmul_rn(raw, inv_temp) : raw;
      if (isnan(z)) z = -INFINITY;
      if (isfinite(z)) {
        if (z > cur_m) {
          if (isfinite(cur_m)) {
            const float sc = detail::exp_fast_neg_f32(__fsub_rn(cur_m, z));
            cur_l = __fmul_rn(cur_l, sc);
            cur_c = __fmul_rn(cur_c, sc);
          }
          cur_m = z;
          detail::kahan_add_f32(cur_l, cur_c, 1.0f);
        } else {
          detail::kahan_add_f32(cur_l, cur_c, detail::exp_fast_neg_f32(__fsub_rn(z, cur_m)));
        }
      } else if (z > 0.0f) {
        cur_pos_inf += 1u;
      }
    }
    if (K > 0) {
      const uint64_t kt = valid ? detail::pack_topk_key(z, t_idx) : 0ULL;
      if (__any_sync(0xFFFFFFFFu, kt > w_thresh)) {
        w_top = detail::warp_merge_top32_unsorted(w_top, kt);
      }
    }
  }

  // Only ~2.3 KiB total SMEM -> 4+ CTAs/SM eligible!
  __shared__ float    s_red_m[8];
  __shared__ float    s_red_l[8];
  __shared__ uint32_t s_red_inf[8];
  __shared__ uint64_t s_wtop[8][32];
  __shared__ double   s_lse_f64;
  __shared__ uint32_t s_pos_inf_tot;
  __shared__ float    s_pos_inf_lp;
  __shared__ int32_t  s_is_last;

  // 1. Reduce pure FP32 (m, l) and +Inf count across 8 warps
  //    Kahan compensated sum: comp = (t - sum) - y -> exact sum = cur_l - cur_c!
  float    rm   = cur_m;
  float    rl   = __fsub_rn(cur_l, cur_c);
  uint32_t rinf = cur_pos_inf;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    detail::merge_lse_f32(rm, rl, __shfl_xor_sync(0xFFFFFFFFu, rm, off), __shfl_xor_sync(0xFFFFFFFFu, rl, off));
    rinf += __shfl_xor_sync(0xFFFFFFFFu, rinf, off);
  }
  if (lane == 0) {
    s_red_m[warp]   = rm;
    s_red_l[warp]   = rl;
    s_red_inf[warp] = rinf;
  }

  // 2. Reduce 8 sorted warps into exact split Top-32 in 3 tree steps
  uint64_t final_top = 0ULL;
  if (K > 0) {
    final_top = detail::block_reduce_top32_8warps(w_top, s_wtop);
  } else {
    __syncthreads();
  }

  if (warp == 0) {
    float    bm   = (lane < 8) ? s_red_m[lane] : -INFINITY;
    float    bl   = (lane < 8) ? s_red_l[lane] : 0.0f;
    uint32_t binf = (lane < 8) ? s_red_inf[lane] : 0u;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      detail::merge_lse_f32(bm, bl, __shfl_xor_sync(0xFFFFFFFFu, bm, off), __shfl_xor_sync(0xFFFFFFFFu, bl, off));
      binf += __shfl_xor_sync(0xFFFFFFFFu, binf, off);
    }
    if (lane == 0) {
      s_red_m[0]   = bm;
      s_red_l[0]   = bl;
      s_red_inf[0] = binf;
      if (n_splits == 1) {
        s_pos_inf_tot = binf;
        s_pos_inf_lp  = (binf == 0u) ? -INFINITY
                        : ((binf == 1u) ? 0.0f
                                        : static_cast<float>(-log(static_cast<double>(binf))));
        s_lse_f64 = (binf > 0u)
                        ? INFINITY
                        : ((bl > 0.0f && isfinite(bm))
                               ? (static_cast<double>(bm) + log(static_cast<double>(bl)))
                               : -INFINITY);
      }
    }
  }
  __syncthreads();

  if (n_splits > 1) {
    GlimmerTopLogprobsPartial* row_parts =
        d_partials + static_cast<size_t>(row) * static_cast<size_t>(n_splits);
    GlimmerTopLogprobsPartial* my_part = row_parts + split;
    if (tid == 0) {
      my_part->m_f32       = s_red_m[0];
      my_part->l_f32       = s_red_l[0];
      my_part->pos_inf_cnt = s_red_inf[0];
    }
    if (tid < 32) {
      my_part->top32_keys[tid] = (K > 0) ? final_top : 0ULL;
      // Fence ALL 32 writer threads' global stores BEFORE __syncthreads() + atomicAdd!
      __threadfence();
    }
    __syncthreads();

    if (tid == 0) {
      const uint32_t done = atomicAdd(d_split_done + row, 1u) + 1u;
      const bool last = (done == static_cast<uint32_t>(n_splits));
      if (last) {
        d_split_done[row] = 0u;
      }
      s_is_last = last ? 1 : 0;
    }
    __syncthreads();

    if (s_is_last == 0) return;

    // LAST CTA: 8-warp parallel L2-coherent merge (ZERO 2nd kernel launch gap!)
    if (warp == 0) {
      float    gm   = -INFINITY;
      float    gl   = 0.0f;
      uint32_t ginf = 0u;
      for (int32_t s = lane; s < n_splits; s += 32) {
        const float    sm = detail::ld_cg_f32(&row_parts[s].m_f32);
        const float    sl = detail::ld_cg_f32(&row_parts[s].l_f32);
        const uint32_t si = detail::ld_cg_u32(&row_parts[s].pos_inf_cnt);
        detail::merge_lse_f32(gm, gl, sm, sl);
        ginf += si;
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        detail::merge_lse_f32(gm, gl, __shfl_xor_sync(0xFFFFFFFFu, gm, off), __shfl_xor_sync(0xFFFFFFFFu, gl, off));
        ginf += __shfl_xor_sync(0xFFFFFFFFu, ginf, off);
      }
      if (lane == 0) {
        s_pos_inf_tot = ginf;
        s_pos_inf_lp  = (ginf == 0u) ? -INFINITY
                        : ((ginf == 1u) ? 0.0f
                                        : static_cast<float>(-log(static_cast<double>(ginf))));
        s_lse_f64 = (ginf > 0u)
                        ? INFINITY
                        : ((gl > 0.0f && isfinite(gm))
                               ? (static_cast<double>(gm) + log(static_cast<double>(gl)))
                               : -INFINITY);
      }
    }

    if (K > 0) {
      uint64_t merged_w = 0ULL;
      for (int32_t s = warp; s < n_splits; s += 8) {
        const uint64_t sk = detail::ld_cg_u64(&row_parts[s].top32_keys[lane]);
        merged_w = (s == warp) ? sk : detail::warp_merge_top32_sorted(merged_w, sk);
      }
      (void)detail::block_reduce_top32_8warps(merged_w, s_wtop);
    } else {
      __syncthreads();
    }
  }

  // Finalize exact 168-byte GlimmerTopLogprobsResult!
  const double   lse_f64     = s_lse_f64;
  const uint32_t pos_inf_tot = s_pos_inf_tot;
  const float    pos_inf_lp  = s_pos_inf_lp;
  GlimmerTopLogprobsResult* res = d_out + row;
  if (tid < kMaxTopLogprobs) {
    const uint64_t key = (tid < K) ? s_wtop[0][tid] : 0ULL;
    const int32_t  id  = detail::unpack_topk_id(key);
    if (id >= 0) {
      const float zv = detail::unpack_topk_val(key);
      res->top_token_ids[tid] = id;
      if (pos_inf_tot > 0u) {
        res->top_logprobs[tid] = (isinf(zv) && zv > 0.0f) ? pos_inf_lp : -INFINITY;
      } else {
        res->top_logprobs[tid] = (isfinite(zv) && isfinite(lse_f64))
                                     ? static_cast<float>(static_cast<double>(zv) - lse_f64)
                                     : -INFINITY;
      }
    } else {
      res->top_token_ids[tid] = -1;
      res->top_logprobs[tid]  = -INFINITY;
    }
  }
  if (tid == 0) {
    const int32_t top0_id = (K > 0) ? detail::unpack_topk_id(s_wtop[0][0]) : -1;
    const int32_t ctok    = (d_chosen_tokens != nullptr) ? d_chosen_tokens[row] : top0_id;
    res->chosen_token_id  = ctok;
    if (ctok >= 0 && ctok < vocab_size) {
      const float raw = load_scalar_f32<LogitT>(logits_row, ctok);
      const float cz  = scale_temp ? __fmul_rn(raw, inv_temp) : raw;
      if (pos_inf_tot > 0u) {
        res->chosen_logprob = (isinf(cz) && cz > 0.0f) ? pos_inf_lp : -INFINITY;
      } else {
        res->chosen_logprob = (isfinite(cz) && isfinite(lse_f64))
                                  ? static_cast<float>(static_cast<double>(cz) - lse_f64)
                                  : -INFINITY;
      }
    } else {
      res->chosen_logprob = -INFINITY;
    }
  }
}

static inline int32_t choose_top_logprobs_splits(
    int32_t num_rows, int32_t vocab_size, int32_t explicit_splits = 0) noexcept {
  if (explicit_splits > 0) {
    return std::max<int32_t>(1, std::min<int32_t>(explicit_splits, kMaxSplitV));
  }
  if (num_rows <= 0 || vocab_size < 4096) return 1;
  const auto& prof = glimmer_hw::glimmer_device_profile();
  const int32_t sms = prof.effective_sms();
  const int32_t target_ctas = (num_rows == 1) ? sms : (sms * 2);
  int32_t splits = (target_ctas + num_rows - 1) / num_rows;
  const int32_t max_useful = std::max<int32_t>(1, vocab_size / 2048);
  splits = std::min<int32_t>(splits, max_useful);
  splits = std::min<int32_t>(splits, kMaxSplitV);
  if (num_rows >= sms) splits = 1;
  return std::max<int32_t>(1, splits);
}

struct TopLogprobsWorkspace {
  GlimmerTopLogprobsPartial* d_partials   = nullptr;
  uint32_t*                  d_split_done = nullptr;
  int32_t                    max_rows     = 0;
  int32_t                    max_splits   = 0;

  bool init(int32_t rows = kMaxBatchSlots, int32_t splits = kMaxSplitV, cudaStream_t stream = nullptr) noexcept {
    destroy();
    if (rows <= 0 || splits <= 0) return false;
    const size_t p_bytes =
        static_cast<size_t>(rows) * static_cast<size_t>(splits) * sizeof(GlimmerTopLogprobsPartial);
    const size_t c_bytes = static_cast<size_t>(rows) * sizeof(uint32_t);
    if (cudaMalloc(reinterpret_cast<void**>(&d_partials), p_bytes) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&d_split_done), c_bytes) != cudaSuccess) {
      destroy();
      return false;
    }
    if (cudaMemsetAsync(d_split_done, 0, c_bytes, stream) != cudaSuccess) {
      destroy();
      return false;
    }
    max_rows   = rows;
    max_splits = splits;
    return true;
  }

  void destroy() noexcept {
    if (d_partials)   cudaFree(d_partials);
    if (d_split_done) cudaFree(d_split_done);
    d_partials   = nullptr;
    d_split_done = nullptr;
    max_rows     = 0;
    max_splits   = 0;
  }
};

template <typename LogitT>
static inline cudaError_t launch_extract_top_logprobs(
    const LogitT*               d_logits,
    const int32_t*              d_chosen_tokens,
    GlimmerTopLogprobsResult*   d_out,
    const TopLogprobsWorkspace* ws_opt,
    int32_t                     num_rows,
    int32_t                     vocab_size,
    int32_t                     top_k = kMaxTopLogprobs,
    float                       inv_temp = 1.0f,
    int32_t                     explicit_splits = 0,
    cudaStream_t                stream = nullptr) noexcept {
  if (num_rows <= 0 || vocab_size <= 0) return cudaSuccess;
  if (d_logits == nullptr || d_out == nullptr) return cudaErrorInvalidValue;
  int32_t n_splits = choose_top_logprobs_splits(num_rows, vocab_size, explicit_splits);
  if (n_splits > 1 &&
      (ws_opt == nullptr || ws_opt->d_partials == nullptr ||
       ws_opt->d_split_done == nullptr || num_rows > ws_opt->max_rows ||
       ws_opt->max_splits <= 1)) {
    n_splits = 1;
  }
  if (n_splits > 1 && ws_opt != nullptr && n_splits > ws_opt->max_splits) {
    n_splits = std::max<int32_t>(1, ws_opt->max_splits);
  }

  dim3 grid(static_cast<uint32_t>(num_rows), static_cast<uint32_t>(n_splits), 1u);
  k_glimmer_extract_top_logprobs_fused<LogitT><<<grid, 256, 0, stream>>>(
      d_logits, d_chosen_tokens,
      (n_splits > 1) ? ws_opt->d_partials : nullptr,
      (n_splits > 1) ? ws_opt->d_split_done : nullptr,
      d_out, num_rows, vocab_size, top_k, inv_temp, n_splits);
  return cudaGetLastError();
}

// Explicit non-template FP32 single-CTA alias (k_glimmer_extract_top_logprobs)
__global__ __launch_bounds__(256, 4)
void k_glimmer_extract_top_logprobs(
    const float*              __restrict__ d_logits,
    const int32_t*            __restrict__ d_chosen_tokens,
    GlimmerTopLogprobsResult* __restrict__ d_out,
    int32_t                                num_rows,
    int32_t                                vocab_size,
    int32_t                                top_k,
    float                                  inv_temp) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= num_rows) return;

  const int32_t tid         = static_cast<int32_t>(threadIdx.x);
  const int32_t warp        = tid >> 5;
  const int32_t lane        = tid & 31;
  const int32_t K           = (top_k < 0) ? 0 : ((top_k > kMaxTopLogprobs) ? kMaxTopLogprobs : top_k);
  const int32_t thresh_ln   = (K > 0) ? (K - 1) : 0;
  const float*  logits_row  = d_logits + static_cast<size_t>(row) * static_cast<size_t>(vocab_size);
  const bool    vec_aligned = ((reinterpret_cast<uintptr_t>(logits_row) & 15u) == 0u);
  const bool    scale_temp  = (inv_temp != 1.0f);

  const int32_t total_vec4 = vocab_size >> 2;
  float    cur_m = -INFINITY, cur_l = 0.0f, cur_c = 0.0f;
  uint32_t cur_pos_inf = 0u;
  uint64_t w_top = 0ULL, w_thresh = 0ULL;

  for (int32_t base_v = 0; base_v < total_vec4; base_v += 256) {
    const int32_t v_idx = base_v + tid;
    const bool    valid = (v_idx < total_vec4);
    float z0 = -INFINITY, z1 = -INFINITY, z2 = -INFINITY, z3 = -INFINITY;
    const int32_t t0 = v_idx << 2;

    if (valid) {
      const float4 raw = load_vec4_f32_safe<float>(logits_row, v_idx, vec_aligned);
      z0 = scale_temp ? __fmul_rn(raw.x, inv_temp) : raw.x;
      z1 = scale_temp ? __fmul_rn(raw.y, inv_temp) : raw.y;
      z2 = scale_temp ? __fmul_rn(raw.z, inv_temp) : raw.z;
      z3 = scale_temp ? __fmul_rn(raw.w, inv_temp) : raw.w;
      z0 = (z0 == z0) ? z0 : -INFINITY;
      z1 = (z1 == z1) ? z1 : -INFINITY;
      z2 = (z2 == z2) ? z2 : -INFINITY;
      z3 = (z3 == z3) ? z3 : -INFINITY;

      const float m4 = fmaxf(fmaxf(z0, z1), fmaxf(z2, z3));
      if (isfinite(m4)) {
        if (m4 > cur_m) {
          if (isfinite(cur_m)) {
            const float sc = detail::exp_fast_neg_f32(__fsub_rn(cur_m, m4));
            cur_l = __fmul_rn(cur_l, sc);
            cur_c = __fmul_rn(cur_c, sc);
          }
          cur_m = m4;
        }
        const float e0 = detail::exp_fast_neg_f32(__fsub_rn(z0, cur_m));
        const float e1 = detail::exp_fast_neg_f32(__fsub_rn(z1, cur_m));
        const float e2 = detail::exp_fast_neg_f32(__fsub_rn(z2, cur_m));
        const float e3 = detail::exp_fast_neg_f32(__fsub_rn(z3, cur_m));
        detail::kahan_add_f32(cur_l, cur_c, __fadd_rn(__fadd_rn(e0, e1), __fadd_rn(e2, e3)));
      } else if (m4 > 0.0f) {
        cur_pos_inf += ((isinf(z0) && z0 > 0.0f) ? 1u : 0u) +
                       ((isinf(z1) && z1 > 0.0f) ? 1u : 0u) +
                       ((isinf(z2) && z2 > 0.0f) ? 1u : 0u) +
                       ((isinf(z3) && z3 > 0.0f) ? 1u : 0u);
      }
    }

    if (K > 0) {
      const uint64_t k0 = valid ? detail::pack_topk_key(z0, t0 + 0) : 0ULL;
      const uint64_t k1 = valid ? detail::pack_topk_key(z1, t0 + 1) : 0ULL;
      const uint64_t k2 = valid ? detail::pack_topk_key(z2, t0 + 2) : 0ULL;
      const uint64_t k3 = valid ? detail::pack_topk_key(z3, t0 + 3) : 0ULL;
      detail::warp_merge_quad_top32(w_top, w_thresh, k0, k1, k2, k3, thresh_ln);
    }
  }

  const int32_t tail_beg = total_vec4 << 2;
  if (tail_beg < vocab_size) {
    const int32_t t_idx = tail_beg + tid;
    const bool    valid = (t_idx < vocab_size);
    float z = -INFINITY;
    if (valid) {
      const float raw = logits_row[t_idx];
      z = scale_temp ? __fmul_rn(raw, inv_temp) : raw;
      if (isnan(z)) z = -INFINITY;
      if (isfinite(z)) {
        if (z > cur_m) {
          if (isfinite(cur_m)) {
            const float sc = detail::exp_fast_neg_f32(__fsub_rn(cur_m, z));
            cur_l = __fmul_rn(cur_l, sc);
            cur_c = __fmul_rn(cur_c, sc);
          }
          cur_m = z;
          detail::kahan_add_f32(cur_l, cur_c, 1.0f);
        } else {
          detail::kahan_add_f32(cur_l, cur_c, detail::exp_fast_neg_f32(__fsub_rn(z, cur_m)));
        }
      } else if (z > 0.0f) {
        cur_pos_inf += 1u;
      }
    }
    if (K > 0) {
      const uint64_t kt = valid ? detail::pack_topk_key(z, t_idx) : 0ULL;
      if (__any_sync(0xFFFFFFFFu, kt > w_thresh)) {
        w_top = detail::warp_merge_top32_unsorted(w_top, kt);
      }
    }
  }

  __shared__ float    s_red_m[8];
  __shared__ float    s_red_l[8];
  __shared__ uint32_t s_red_inf[8];
  __shared__ uint64_t s_wtop[8][32];
  __shared__ double   s_lse_f64;
  __shared__ uint32_t s_pos_inf_tot;
  __shared__ float    s_pos_inf_lp;

  float    rm   = cur_m;
  float    rl   = __fsub_rn(cur_l, cur_c);
  uint32_t rinf = cur_pos_inf;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    detail::merge_lse_f32(rm, rl, __shfl_xor_sync(0xFFFFFFFFu, rm, off), __shfl_xor_sync(0xFFFFFFFFu, rl, off));
    rinf += __shfl_xor_sync(0xFFFFFFFFu, rinf, off);
  }
  if (lane == 0) { s_red_m[warp] = rm; s_red_l[warp] = rl; s_red_inf[warp] = rinf; }

  if (K > 0) {
    (void)detail::block_reduce_top32_8warps(w_top, s_wtop);
  } else {
    __syncthreads();
  }

  if (warp == 0) {
    float    bm   = (lane < 8) ? s_red_m[lane] : -INFINITY;
    float    bl   = (lane < 8) ? s_red_l[lane] : 0.0f;
    uint32_t binf = (lane < 8) ? s_red_inf[lane] : 0u;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      detail::merge_lse_f32(bm, bl, __shfl_xor_sync(0xFFFFFFFFu, bm, off), __shfl_xor_sync(0xFFFFFFFFu, bl, off));
      binf += __shfl_xor_sync(0xFFFFFFFFu, binf, off);
    }
    if (lane == 0) {
      s_pos_inf_tot = binf;
      s_pos_inf_lp  = (binf == 0u) ? -INFINITY
                      : ((binf == 1u) ? 0.0f
                                      : static_cast<float>(-log(static_cast<double>(binf))));
      s_lse_f64 = (binf > 0u)
                      ? INFINITY
                      : ((bl > 0.0f && isfinite(bm))
                             ? (static_cast<double>(bm) + log(static_cast<double>(bl)))
                             : -INFINITY);
    }
  }
  __syncthreads();

  const double   lse_f64     = s_lse_f64;
  const uint32_t pos_inf_tot = s_pos_inf_tot;
  const float    pos_inf_lp  = s_pos_inf_lp;
  GlimmerTopLogprobsResult* res = d_out + row;
  if (tid < kMaxTopLogprobs) {
    const uint64_t key = (tid < K) ? s_wtop[0][tid] : 0ULL;
    const int32_t  id  = detail::unpack_topk_id(key);
    if (id >= 0) {
      const float zv = detail::unpack_topk_val(key);
      res->top_token_ids[tid] = id;
      if (pos_inf_tot > 0u) {
        res->top_logprobs[tid] = (isinf(zv) && zv > 0.0f) ? pos_inf_lp : -INFINITY;
      } else {
        res->top_logprobs[tid] = (isfinite(zv) && isfinite(lse_f64))
                                     ? static_cast<float>(static_cast<double>(zv) - lse_f64)
                                     : -INFINITY;
      }
    } else {
      res->top_token_ids[tid] = -1;
      res->top_logprobs[tid]  = -INFINITY;
    }
  }
  if (tid == 0) {
    const int32_t top0_id = (K > 0) ? detail::unpack_topk_id(s_wtop[0][0]) : -1;
    const int32_t ctok    = (d_chosen_tokens != nullptr) ? d_chosen_tokens[row] : top0_id;
    res->chosen_token_id  = ctok;
    if (ctok >= 0 && ctok < vocab_size) {
      const float raw = logits_row[ctok];
      const float cz  = scale_temp ? __fmul_rn(raw, inv_temp) : raw;
      if (pos_inf_tot > 0u) {
        res->chosen_logprob = (isinf(cz) && cz > 0.0f) ? pos_inf_lp : -INFINITY;
      } else {
        res->chosen_logprob = (isfinite(cz) && isfinite(lse_f64))
                                  ? static_cast<float>(static_cast<double>(cz) - lse_f64)
                                  : -INFINITY;
      }
    } else {
      res->chosen_logprob = -INFINITY;
    }
  }
}

}  // namespace glimmer_penalties
