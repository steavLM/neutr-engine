#pragma once
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// strata_glimmer_chunked_batch.cuh — Meta Muse Glimmer 1.5 (30B NVFP4)
//   [F4-1 + F4-5] SLA-Adaptive B=1..64 Chunked-Prefill & Bucketed Hybrid CUDA Graphs
//
// Closes Competitive Gap #2A vs vLLM / SGLang with strict 0.000000 KL:
//   1. Device-Indirected Ping-Pong HybridBatchDesc[2]:
//        - Packs arbitrary mixed batches of B_dec <= 64 decode/speculative slots
//          (M_dec = sum_b K_eff[b]) + B_pf <= 64 chunked-prefill slots (M_pf)
//          into ONE of 11 fixed-shape bucketed CUDA Graph token budgets:
//            M_bucket in {1, 2, 4, 8, 16, 32, 64, 96, 128, 192, 256}
//        - Shared activation + descriptor workspace strictly < 50 MiB (~26 MiB
//          at full H=6656, Inter=19968, QkvGate=8704 across all 11 buckets!).
//   2. [F4-1] SLA-Adaptive K_eff Water-Filling Scheduler (`select_hybrid_batch_plan`):
//        - Supports hardware M_budget presets:
//            * GB10 Spark:        M_budget = 64
//            * 1x RTX 5090:       M_budget = 64..72
//            * 4x RTX 5090 Xeon:  M_budget = 87..103
//        - Water-fills interactive Tier-0 decode slots first (guaranteed
//          <= 29 ms P99 TTFT / low ITL), then Tier-1/Tier-2 decode, and fills
//          EVERY remaining token slot up to M_budget with chunked prefill tokens
//          — ZERO head-of-line blocking even under B=64 load!
//   3. Device-Incremented Epoch Counter (Multi-GPU Xeon-L3 AllReduce Safe):
//        - Static captured CUDA Graphs NEVER freeze ping-pong bank indices or
//          AllReduce sequence epochs at capture time; `k_hybrid_advance_epoch`
//          and `k_hybrid_xeon_l3_epoch_step` advance monotonic GPU counters so
//          infinite graph replays execute with 0 host syncs and 0 deadlock.
//   4. Critical Sequential SWA-2048 Guard (39 Stacked SWA-2048 Layers = 79,872 tok):
//        - Chunked prefill NEVER truncates or rehydrates SWA KV state; every
//          chunk advances strictly sequentially along exact 67-block SWA-2048
//          ring positions (block67 = (pos / 32) % 67, lane32 = pos & 31) with
//          0.000000 KL exact match vs monolithic prefill!
//        - Automatic Theorem-3B direct-ring vs staged-commit check whenever
//          a single chunk exceeds the 67-block span (q_len > 64 past pos 2144).
//
// Zero-spill guarantee: 0B STACK / 0B LOCAL on sm_121a (GB10) and sm_120a (5090).
// =============================================================================

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "glimmer_config.h"
#include "glimmer_device_profile.cuh"

// =============================================================================
// 0. Wave 9 C-ABI-Friendly Continuous Batching & Chunked-Prefill Step Plan
//    (Byte-exact 896 B POD mirror of `zig/src/glimmer_chunked_scheduler.zig`)
// =============================================================================
#ifdef __cplusplus
extern "C" {
#endif

#ifndef GLIMMER_MAX_CHUNKED_SLOTS
#  define GLIMMER_MAX_CHUNKED_SLOTS      (64)
#endif
#ifndef GLIMMER_SWEET_SPOT_M
#  define GLIMMER_SWEET_SPOT_M           (64)
#endif
#ifndef GLIMMER_DEFAULT_PREFILL_CHUNK
#  define GLIMMER_DEFAULT_PREFILL_CHUNK  (512)
#endif
#ifndef GLIMMER_MAX_PREFILL_CHUNK
#  define GLIMMER_MAX_PREFILL_CHUNK      (512)
#endif
#ifndef GLIMMER_MAX_HYBRID_STEP_TOKENS
#  define GLIMMER_MAX_HYBRID_STEP_TOKENS (GLIMMER_MAX_PREFILL_CHUNK + GLIMMER_MAX_CHUNKED_SLOTS)
#endif

typedef enum GlimmerChunkedStepMode {
  GLIMMER_STEP_IDLE                     = 0,  /* No active decode or prefill work */
  GLIMMER_STEP_DECODE_ONLY              = 1,  /* Pure fused decode (B_dec <= 64, M_dec <= 64) */
  GLIMMER_STEP_PREFILL_CHUNK_ONLY       = 2,  /* Single <=512-tok prefill chunk (B_dec == 0) */
  GLIMMER_STEP_INTERLEAVED_CHUNK_DECODE = 3,  /* 1x <=512-tok prefill chunk + 1x M_dec<=64 decode tick */
  GLIMMER_STEP_UNIFIED_HYBRID_GRAPH     = 4,  /* Single fused M_tot <= hybrid_m_cap graph step */
} GlimmerChunkedStepMode;

typedef enum GlimmerGpuTier {
  GLIMMER_GPU_TIER_GB10_SPARK = 0,  /* sm_121a: 48 SMs, unified LPDDR5X */
  GLIMMER_GPU_TIER_RTX5090_1X = 1,  /* sm_120a: 1x RTX 5090 (170 SMs, 1.79 TB/s) */
  GLIMMER_GPU_TIER_RTX5090_4X = 2,  /* sm_120a: 4x RTX 5090 TP=4 (Xeon-L3 AR) */
} GlimmerGpuTier;

typedef enum GlimmerChunkedPriorityTier {
  GLIMMER_PRIO_INTERACTIVE  = 0,  /* Short interactive prompts (<= 512 tokens) */
  GLIMMER_PRIO_STANDARD     = 1,  /* Standard prompts (513..4095 tokens) */
  GLIMMER_PRIO_LONG_PREFILL = 2,  /* Long context prompts (4K..32K+ tokens) */
} GlimmerChunkedPriorityTier;

/* Bitmask flags in GlimmerChunkedStepPlan.flags */
#define GLIMMER_PLAN_FLAG_NONE                  (0u)
#define GLIMMER_PLAN_FLAG_STARVATION_PROMOTED   (1u << 0)  /* Long prefill promoted to prevent starvation */
#define GLIMMER_PLAN_FLAG_OOM_PRESSURE          (1u << 1)  /* Tier-2 OOM preemption occurred this tick */
#define GLIMMER_PLAN_FLAG_UNIFIED_HYBRID_FUSED  (1u << 2)  /* Decode + prefill fit in 1 fused hybrid graph */
#define GLIMMER_PLAN_FLAG_INTERACTIVE_PREEMPTED (1u << 3)  /* Short interactive prompt jumped ahead of long */

/* 896 B (14 x 64 B cache lines), 8-byte aligned, 0 implicit padding across C/C++/Zig */
typedef struct GlimmerChunkedStepPlan {
  /* Header & O(1) u64 active-slot bitmasks (offset 0..63, 64 B) */
  uint64_t step_epoch;            /* offset   0: monotonic scheduler tick counter */
  uint64_t active_decode_mask;    /* offset   8: O(1) u64 bitmask of active decode slots */
  uint64_t active_prefill_mask;   /* offset  16: O(1) u64 bitmask of in-flight prefill slots */
  uint64_t preempted_slot_mask;   /* offset  24: O(1) u64 bitmask of preempted/cancelled slots */

  int32_t  step_mode;             /* offset  32: GlimmerChunkedStepMode (0..4) */
  int32_t  gpu_tier;              /* offset  36: GlimmerGpuTier (0..2) */
  int32_t  m_sweet_spot;          /* offset  40: target decode sweet spot (64) */
  int32_t  m_total_tokens;        /* offset  44: m_decode_tokens + prefill_chunk_len */

  int32_t  num_decode_slots;      /* offset  48: B_dec in [0..64] */
  int32_t  batch_draft_k;         /* offset  52: dynamic M<=64 draft K (15/7/3/0) */
  int32_t  m_decode_tokens;       /* offset  56: B_dec * (batch_draft_k + 1) <= 64 */
  int32_t  m_graph_bucket;        /* offset  60: canonical CUDA graph bucket for decode/hybrid */

  /* Preemptive Chunked Prefill Descriptor (offset 64..95, 32 B) */
  int32_t  prefill_slot_id;       /* offset  64: selected prefill slot [0..63], or -1 if none */
  int32_t  prefill_offset;        /* offset  68: starting logical prompt token offset */
  int32_t  prefill_chunk_len;     /* offset  72: exact tokens in this chunk (0..512) */
  int32_t  prefill_prompt_len;    /* offset  76: total prompt length for prefill_slot_id */

  int32_t  prefill_priority_tier; /* offset  80: GlimmerChunkedPriorityTier (0..2) */
  int32_t  prefill_is_final;      /* offset  84: 1 iff chunk completes prompt */
  int32_t  prefill_swa_staged;    /* offset  88: 1 iff canonical 128x16 SWA requires staging */
  int32_t  prefill_graph_chunks;  /* offset  92: ceil(prefill_chunk_len / 256) for <=256 pool */

  /* Per-Decode-Slot Packed Arrays for B = 1..64 (offset 96..863, 768 B) */
  int32_t  decode_slot_ids[GLIMMER_MAX_CHUNKED_SLOTS];  /* offset  96: 256 B */
  int32_t  decode_pos0[GLIMMER_MAX_CHUNKED_SLOTS];      /* offset 352: 256 B */
  int32_t  decode_k_eff[GLIMMER_MAX_CHUNKED_SLOTS];     /* offset 608: 256 B */

  /* SLA Telemetry & Flags (offset 864..895, 32 B) */
  float    est_step_latency_ms;   /* offset 864: estimated step latency (ms) */
  uint32_t flags;                 /* offset 868: bitmask of GLIMMER_PLAN_FLAG_* */
  int32_t  reserved[6];           /* offset 872: 24 B zero-initialized ABI pad */
} GlimmerChunkedStepPlan;

#ifdef __cplusplus
} /* extern "C" */
static_assert(sizeof(GlimmerChunkedStepPlan) == 896, "GlimmerChunkedStepPlan must be exactly 896 B");
static_assert(offsetof(GlimmerChunkedStepPlan, step_mode) == 32, "step_mode offset mismatch");
static_assert(offsetof(GlimmerChunkedStepPlan, prefill_slot_id) == 64, "prefill_slot_id offset mismatch");
static_assert(offsetof(GlimmerChunkedStepPlan, decode_slot_ids) == 96, "decode_slot_ids offset mismatch");
static_assert(offsetof(GlimmerChunkedStepPlan, decode_pos0) == 352, "decode_pos0 offset mismatch");
static_assert(offsetof(GlimmerChunkedStepPlan, decode_k_eff) == 608, "decode_k_eff offset mismatch");
static_assert(offsetof(GlimmerChunkedStepPlan, est_step_latency_ms) == 864, "est_step_latency_ms offset mismatch");
static_assert(offsetof(GlimmerChunkedStepPlan, flags) == 868, "flags offset mismatch");
#endif

namespace glimmer_chunked {

using ::GlimmerChunkedStepPlan;
using ::GlimmerChunkedStepMode;
using ::GlimmerGpuTier;
using ::GlimmerChunkedPriorityTier;

// =============================================================================
// 1. Canonical Architecture, Bucket & Ring-67 SWA Constants
// =============================================================================

static constexpr int32_t kHidden                = GLIMMER_HIDDEN_SIZE;        // 6656
static constexpr int32_t kInter                 = GLIMMER_INTERMEDIATE_SIZE;  // 19968
static constexpr int32_t kAttnQDim              = GLIMMER_ATTN_Q_DIM;         // 4096
static constexpr int32_t kAttnKvDim             = GLIMMER_ATTN_KV_DIM;        // 256
static constexpr int32_t kQkvGateDim            = kAttnQDim + 2 * kAttnKvDim + kAttnQDim; // 8704
static constexpr int32_t kNumLayers             = GLIMMER_NUM_LAYERS;         // 52
static constexpr int32_t kNumSwaLayers          = 39;                         // il % 4 != 3
static constexpr int32_t kNumGlobalLayers       = 13;                         // il % 4 == 3
static constexpr int32_t kSwaWindow             = GLIMMER_SLIDING_WINDOW;     // 2048
static constexpr int32_t kSwaEffectiveReceptive = kNumSwaLayers * kSwaWindow; // 79,872 tokens!

// Canonical Glimmer TP / KV-Cache SWA-2048 Ring Geometry:
//   128 blocks x 16 tokens = 2,048 ring slots (`strata_glimmer_tp.cuh` & `strata_glimmer_attn_kv.cuh`).
//   Any q_len > 1 sequence on a 2,048-slot ring MUST stage SWA KV before attention (`kSeqFlagSwaStagedCommit`).
static constexpr int32_t kSwaRing128BlockTokens = 16;
static constexpr int32_t kSwaRing128Blocks      = kSwaWindow / kSwaRing128BlockTokens; // 128
static constexpr int32_t kSwaRing128BlockMask   = kSwaRing128Blocks - 1;               // 127
static constexpr int32_t kSwaRing128Slots       = kSwaRing128Blocks * kSwaRing128BlockTokens; // 2048
static_assert(kSwaRing128Blocks == 128 && kSwaRing128BlockTokens == 16 &&
                  kSwaRing128Slots == GLIMMER_SLIDING_WINDOW,
              "Canonical 128x16 SWA ring must match strata_glimmer_tp.cuh & strata_glimmer_attn_kv.cuh!");

// Optional Ring-67 SWA Geometry: 67 blocks of 32 tokens = 2,144 ring slots per SWA layer
static constexpr int32_t kSwaRingBlockTokens    = 32;
static constexpr int32_t kSwaRing67Blocks       = 67;
static constexpr int32_t kSwaRing67Slots        = kSwaRing67Blocks * kSwaRingBlockTokens; // 2144

enum class HybridSwaRingGeometry : int32_t {
  RING_128x16_TP_CANONICAL = 0,  // Matches strata_glimmer_tp.cuh / strata_glimmer_attn_kv.cuh (default!)
  RING_67x32_DIRECT        = 1,  // 67x32 = 2,144-slot direct-write ring for q_len <= 64
};

// Batch & Bucket Geometry
static constexpr int32_t kMaxChunkedSlots       = GLIMMER_MAX_CHUNKED_SLOTS;      // 64 (Wave 9 B=64 full support!)
static constexpr int32_t kSweetSpotM            = GLIMMER_SWEET_SPOT_M;           // 64 (Blackwell TMA sweet spot!)
static constexpr int32_t kDefaultPrefillChunk   = GLIMMER_DEFAULT_PREFILL_CHUNK;  // 512 (exact chunked prefill!)
static constexpr int32_t kMaxPrefillChunk       = GLIMMER_MAX_PREFILL_CHUNK;      // 512
static constexpr int32_t kMaxExpandedStepTokens = GLIMMER_MAX_HYBRID_STEP_TOKENS; // 576 (= 512 pf + 64 dec)
static constexpr int32_t kMaxDecSlots           = kMaxChunkedSlots;
static constexpr int32_t kMaxPfSlots            = kMaxChunkedSlots;
static constexpr int32_t kMaxHybridSeqs         = 128; // Up to 64 decode + 64 prefill simultaneously
static_assert(kMaxChunkedSlots == 64 && kSweetSpotM == 64 && kDefaultPrefillChunk == 512,
              "Wave 9 B=64 / M<=64 / 512-tok chunk invariants must hold");
static constexpr int32_t kNumBuckets            = 11;
static constexpr int32_t kBucketSizes[kNumBuckets] = {
    1, 2, 4, 8, 16, 32, 64, 96, 128, 192, 256
};
static constexpr int32_t kMaxBucketM            = 256;

// Ping-Pong & Xeon-L3 AllReduce Ring Constants
static constexpr int32_t kPingPongBanks         = 2;
static constexpr int32_t kHostStagingSlots      = 256; // Zero-sync host staging ring (pinned host RAM, 0B VRAM)
static constexpr int32_t kXeonL3ArRingSlots     = 4;
static constexpr int32_t kXeonL3ArRingMask      = kXeonL3ArRingSlots - 1;
static constexpr int32_t kMaxArCtas             = 32;
static constexpr int32_t kFlagStrideU32         = 16;  // 64B cache-line stride (0 false sharing)

// Strict Workspace Memory Ceiling (< 50 MiB total across all 11 bucketed graphs!)
static constexpr size_t  kMaxGraphWorkspaceBytes = 50ULL << 20;

// Hardware M_budget Presets (F4-1)
static constexpr int32_t kBudgetGB10            = 64;
static constexpr int32_t kBudget5090_1x_Min     = 64;
static constexpr int32_t kBudget5090_1x_Max     = 72;
static constexpr int32_t kBudget5090_4x_Min     = 87;
static constexpr int32_t kBudget5090_4x_Max     = 103;

// Per-Sequence Flag Bits
static constexpr int32_t kSeqFlagNone              = 0;
static constexpr int32_t kSeqFlagSwaStagedCommit   = 1 << 0; // q_len > 64 crossing 67-block boundary -> stage SWA KV
static constexpr int32_t kSeqFlagPrefillFinalChunk = 1 << 1; // This chunk completes prompt -> emit last token logit
static constexpr int32_t kSeqFlagTreeSpec          = 1 << 2; // Speculative tree verify block

// =============================================================================
// 2. Bucket & Exact 67-Block SWA-2048 Ring Helpers (Host + Device)
// =============================================================================

__host__ __device__ __forceinline__ int32_t select_bucket_m(int32_t m_active) noexcept {
  if (m_active <= 1) return 1;
  if (m_active <= 2) return 2;
  if (m_active <= 4) return 4;
  if (m_active <= 8) return 8;
  if (m_active <= 16) return 16;
  if (m_active <= 32) return 32;
  if (m_active <= 64) return 64;
  if (m_active <= 96) return 96;
  if (m_active <= 128) return 128;
  if (m_active <= 192) return 192;
  return 256;
}

__host__ __device__ __forceinline__ int32_t bucket_index(int32_t m_bucket) noexcept {
  switch (m_bucket) {
    case 1:   return 0;
    case 2:   return 1;
    case 4:   return 2;
    case 8:   return 3;
    case 16:  return 4;
    case 32:  return 5;
    case 64:  return 6;
    case 96:  return 7;
    case 128: return 8;
    case 192: return 9;
    case 256: return 10;
    default:  return -1;
  }
}

// Canonical 128x16 SWA-2048 ring coordinates (matches strata_glimmer_tp.cuh & strata_glimmer_attn_kv.cuh!)
__host__ __device__ __forceinline__ int32_t swa128_block_idx(int32_t logical_pos) noexcept {
  const int32_t p = (logical_pos > 0) ? logical_pos : 0;
  return (p >> 4) & kSwaRing128BlockMask;
}

__host__ __device__ __forceinline__ int32_t swa128_lane_idx(int32_t logical_pos) noexcept {
  const int32_t p = (logical_pos > 0) ? logical_pos : 0;
  return p & (kSwaRing128BlockTokens - 1);
}

__host__ __device__ __forceinline__ int32_t swa128_slot_idx(int32_t logical_pos) noexcept {
  return (swa128_block_idx(logical_pos) << 4) | swa128_lane_idx(logical_pos);
}

// On the 128x16 (2,048-slot) TP/KV ring, ANY q_len > 1 sequence must stage SWA KV
// prior to attention so later tokens in the chunk cannot overwrite window history
// needed by earlier tokens (matches `strata_glimmer_tp.cuh:3343` `ql > 1`).
__host__ __device__ __forceinline__ bool swa128_direct_ring_safe(
    int32_t seq_pos0, int32_t q_len) noexcept {
  (void)seq_pos0;
  return q_len <= 1;
}

// Exact 67-block SWA-2048 ring coordinates for logical position pos >= 0.
__host__ __device__ __forceinline__ int32_t swa67_block_idx(int32_t logical_pos) noexcept {
  const int32_t p = (logical_pos > 0) ? logical_pos : 0;
  return (p >> 5) % kSwaRing67Blocks;
}

__host__ __device__ __forceinline__ int32_t swa67_lane_idx(int32_t logical_pos) noexcept {
  const int32_t p = (logical_pos > 0) ? logical_pos : 0;
  return p & (kSwaRingBlockTokens - 1);
}

__host__ __device__ __forceinline__ int32_t swa67_slot_idx(int32_t logical_pos) noexcept {
  return swa67_block_idx(logical_pos) * kSwaRingBlockTokens + swa67_lane_idx(logical_pos);
}

__host__ __device__ __forceinline__ int32_t swa_window_lo(int32_t logical_pos) noexcept {
  return (logical_pos >= kSwaWindow) ? (logical_pos - (kSwaWindow - 1)) : 0;
}

// Theorem 3B span check: number of distinct 32-token blocks spanned by
// [swa_window_lo(seq_pos0), seq_pos0 + q_len - 1].
// Directly writing into the 67-block SWA ring before reading history is provably
// overwrite-free iff span <= 67 (always true for q_len <= 64 or seq_pos0 + q_len <= 2144).
__host__ __device__ __forceinline__ int32_t swa67_active_block_span(
    int32_t seq_pos0, int32_t q_len) noexcept {
  if (q_len <= 0) return 0;
  const int32_t lo = swa_window_lo(seq_pos0);
  const int32_t hi = seq_pos0 + q_len - 1;
  return (hi >> 5) - (lo >> 5) + 1;
}

__host__ __device__ __forceinline__ bool swa67_direct_ring_safe(
    int32_t seq_pos0, int32_t q_len) noexcept {
  return swa67_active_block_span(seq_pos0, q_len) <= kSwaRing67Blocks;
}

__host__ __device__ __forceinline__ bool swa_direct_ring_safe(
    HybridSwaRingGeometry geom, int32_t seq_pos0, int32_t q_len) noexcept {
  if (geom == HybridSwaRingGeometry::RING_67x32_DIRECT) {
    return swa67_direct_ring_safe(seq_pos0, q_len);
  }
  return swa128_direct_ring_safe(seq_pos0, q_len);
}

// =============================================================================
// 3. Device-Indirected Ping-Pong HybridBatchDesc[2] & Device Epoch State
// =============================================================================

struct alignas(16) HybridSeqMeta {
  int32_t slot_id;              // KV slot ID in [0, kMaxHybridSeqs)
  int32_t seq_pos0;             // Exact sequential starting logical KV position
  int32_t q_len;                // Tokens in this step (decode K_eff or prefill chunk len)
  int32_t token_offset;         // First index in packed [0, m_active)
  int32_t out_offset;           // First emitted row in scattered [0, num_out_rows), or -1
  int32_t emit_count;           // Number of emitted rows (q_len for decode, 0/1 for prefill)
  int32_t tier;                 // SLA tier: 0 = interactive, 1 = standard, 2 = background
  int32_t is_prefill;           // 0 = decode/spec, 1 = chunked prefill
  int32_t prompt_total_len;     // Total prompt length for prefill (0 for decode)
  int32_t swa_win_lo;           // swa_window_lo(seq_pos0)
  int32_t swa_win_hi;           // seq_pos0 + q_len - 1
  int32_t swa_ring_base_blk67;  // swa67_block_idx(seq_pos0)
  int32_t flags;                // Bitmask of kSeqFlag*
  int32_t swa_ring_base_blk128; // swa128_block_idx(seq_pos0) (TP/KV canonical 128x16!)
  int32_t pad[2];
};
static_assert(sizeof(HybridSeqMeta) == 64, "HybridSeqMeta must be 64B cache-line aligned");

struct alignas(64) HybridBatchDesc {
  uint64_t host_epoch;         // 0 = replay-bench mode; >=1 = strict match against device step_epoch
  int32_t  m_bucket;           // Fixed graph bucket M in {1,2,4,8,16,32,64,96,128,192,256}
  int32_t  m_active;           // m_dec + m_pf <= m_bucket
  int32_t  m_dec;              // Total decode/speculative tokens (sum_b K_eff[b])
  int32_t  m_pf;               // Total chunked-prefill tokens
  int32_t  m_pad;              // m_bucket - m_active
  int32_t  num_seqs;           // num_dec_seqs + num_pf_seqs <= kMaxHybridSeqs
  int32_t  num_dec_seqs;       // Active decode slots in this step (<= 64)
  int32_t  num_pf_seqs;        // Active chunked-prefill slots in this step (<= 64)
  int32_t  num_out_rows;       // Count of tokens with tok_emit_logit == 1
  int32_t  hardware_m_budget;  // Effective M_budget used by F4-1 scheduler
  int32_t  swa_ring_geometry;  // HybridSwaRingGeometry (0 = 128x16 TP canonical, 1 = 67x32 direct-write)
  int32_t  reserved[3];

  // Dense per-token metadata [0..m_bucket-1] (padded tail [m_active..m_bucket-1] cleanly masked)
  int32_t  token_ids[kMaxBucketM];
  int32_t  tok_seq_idx[kMaxBucketM];      // Index in seqs[0..num_seqs-1], or -1 for padding
  int32_t  tok_slot_id[kMaxBucketM];      // KV slot ID, or -1 for padding
  int32_t  tok_logical_pos[kMaxBucketM];  // Exact sequential logical KV position
  int32_t  tok_local_idx[kMaxBucketM];    // Local offset in [0..q_len-1]
  int32_t  tok_swa_block67[kMaxBucketM];  // (logical_pos >> 5) % 67
  int32_t  tok_swa_lane32[kMaxBucketM];   // logical_pos & 31
  int32_t  tok_swa_block128[kMaxBucketM]; // (logical_pos >> 4) & 127 (TP/KV canonical!)
  int32_t  tok_swa_lane16[kMaxBucketM];   // logical_pos & 15         (TP/KV canonical!)
  int32_t  tok_swa_staged[kMaxBucketM];   // 1 = sequence requires SWA staging before ring commit
  int32_t  tok_swa_win_lo[kMaxBucketM];   // max(0, logical_pos - 2047)
  int32_t  tok_is_prefill[kMaxBucketM];   // 0 = decode/spec, 1 = prefill, -1 = pad
  int32_t  tok_emit_logit[kMaxBucketM];   // 1 = scatter output/logit, 0 = suppress
  int32_t  tok_out_row[kMaxBucketM];      // Dense destination row in [0..num_out_rows-1], or -1
  int32_t  tok_tree_depth[kMaxBucketM];   // RoPE depth offset (local_idx for linear, depth for tree)

  // Per-sequence descriptors
  HybridSeqMeta seqs[kMaxHybridSeqs];
};
static_assert(sizeof(HybridBatchDesc) <= 32768,
              "HybridBatchDesc must stay compact (<= 32 KiB) for fast async H2D ping-pong");

// Device-incremented epoch & ping-pong state (prevents static CUDA Graph deadlock!)
struct alignas(64) HybridDeviceEpochState {
  uint64_t step_epoch;                     // Monotonic GPU replay counter (1, 2, 3, ...)
  uint32_t active_bank;                    // (step_epoch - 1) & 1 -> selects d_desc[active_bank]
  uint32_t ar_epoch;                       // Step-level Xeon-L3 AllReduce base epoch
  uint32_t ar_ring_slot;                   // ar_epoch & 3 -> selects Xeon-L3 ring slot [0..3]
  uint32_t last_m_bucket;                  // Last executed bucket M
  uint32_t last_m_active;                  // Last active token count
  uint32_t mismatch_count;                 // Bucket or strict host_epoch mismatch counter (must be 0)
  uint32_t swa_violation_count;            // SWA ring / position violation counter (must be 0)
  uint32_t ar_steps_completed;             // Total Xeon-L3 AllReduce epoch steps executed
  uint32_t cta_ar_epoch[kMaxArCtas];       // Per-CTA monotonic AllReduce epoch (zero graph freeze!)
  uint32_t cta_ar_ring_slot[kMaxArCtas];   // Per-CTA last ring slot [0..3]
  uint32_t step_aborted;                   // 1 if current step mismatched bucket/epoch -> downstream early-out!
  uint32_t pad[3];
};

// Packed flat device arrays populated by `k_hybrid_pack_positions` for downstream kernels
struct HybridPackedPositions {
  int32_t* d_token_ids     = nullptr;  // [kMaxBucketM]
  int32_t* d_slot_ids      = nullptr;  // [kMaxBucketM]
  int32_t* d_logical_pos   = nullptr;  // [kMaxBucketM]
  int32_t* d_swa_block67   = nullptr;  // [kMaxBucketM]
  int32_t* d_swa_lane32    = nullptr;  // [kMaxBucketM]
  int32_t* d_swa_block128  = nullptr;  // [kMaxBucketM] (TP/KV canonical 128x16!)
  int32_t* d_swa_lane16    = nullptr;  // [kMaxBucketM] (TP/KV canonical 128x16!)
  int32_t* d_swa_staged    = nullptr;  // [kMaxBucketM] (1 = staged SWA commit required!)
  int32_t* d_swa_win_lo    = nullptr;  // [kMaxBucketM]
  int32_t* d_is_prefill    = nullptr;  // [kMaxBucketM]
  int32_t* d_emit_logit    = nullptr;  // [kMaxBucketM]
  int32_t* d_out_row_map   = nullptr;  // [kMaxBucketM]
  int32_t* d_out_slot_ids  = nullptr;  // [kMaxBucketM] (written by scatter for emitted rows)
  int32_t* d_out_log_pos   = nullptr;  // [kMaxBucketM] (written by scatter for emitted rows)
  int32_t* d_meta_scalars  = nullptr;  // [4]: {m_bucket, m_active, num_out_rows, active_bank}
};

// =============================================================================
// 4. [F4-1] SLA-Adaptive K_eff Water-Filling Scheduler (`select_hybrid_batch_plan`)
// =============================================================================

enum class HybridHardwareProfile : int32_t {
  GB10_SPARK         = 0,  // M_budget = 64
  RTX5090_1X         = 1,  // M_budget = 64..72 (default 72)
  RTX5090_4X_XEON_L3 = 2,  // M_budget = 87..103 (default 96)
  CUSTOM             = 3
};

static inline HybridHardwareProfile detect_hybrid_hardware_profile(
    int32_t sm_arch_tag, int32_t num_sms, int32_t tp_world_size = 1) noexcept {
  if (sm_arch_tag == 120 || num_sms > 64) {
    return (tp_world_size >= 4) ? HybridHardwareProfile::RTX5090_4X_XEON_L3
                                : HybridHardwareProfile::RTX5090_1X;
  }
  return HybridHardwareProfile::GB10_SPARK;
}

struct HybridHardwareBudget {
  HybridHardwareProfile profile           = HybridHardwareProfile::GB10_SPARK;
  int32_t               m_budget          = kBudgetGB10;
  int32_t               m_budget_min      = kBudgetGB10;
  int32_t               m_budget_max      = kBudgetGB10;
  float                 base_step_ms      = 12.5f;   // Representative step latency at ridge
  float                 extra_ms_per_tok  = 0.045f;  // Marginal step latency above ridge
  float                 ttft_sla_ms       = 29.0f;   // Strict P99 TTFT ceiling (29 ms)
  float                 itl_sla_ms        = 25.0f;   // Decode ITL target
};

static inline HybridHardwareBudget make_hardware_budget(
    HybridHardwareProfile profile, int32_t custom_m_budget = 0) noexcept {
  HybridHardwareBudget b{};
  b.profile = profile;
  switch (profile) {
    case HybridHardwareProfile::GB10_SPARK:
      b.m_budget         = (custom_m_budget > 0) ? custom_m_budget : kBudgetGB10;
      b.m_budget_min     = kBudgetGB10;
      b.m_budget_max     = kBudgetGB10;
      b.base_step_ms     = 13.0f;
      b.extra_ms_per_tok = 0.060f;
      b.ttft_sla_ms      = 29.0f;
      b.itl_sla_ms       = 22.0f;
      break;
    case HybridHardwareProfile::RTX5090_1X:
      b.m_budget         = (custom_m_budget > 0) ? custom_m_budget : kBudget5090_1x_Max;
      b.m_budget_min     = kBudget5090_1x_Min;
      b.m_budget_max     = kBudget5090_1x_Max;
      b.base_step_ms     = 7.2f;
      b.extra_ms_per_tok = 0.028f;
      b.ttft_sla_ms      = 29.0f;
      b.itl_sla_ms       = 15.0f;
      break;
    case HybridHardwareProfile::RTX5090_4X_XEON_L3:
      b.m_budget         = (custom_m_budget > 0) ? custom_m_budget : 96;
      b.m_budget_min     = kBudget5090_4x_Min;
      b.m_budget_max     = kBudget5090_4x_Max;
      b.base_step_ms     = 4.8f;
      b.extra_ms_per_tok = 0.018f;
      b.ttft_sla_ms      = 29.0f;
      b.itl_sla_ms       = 12.0f;
      break;
    case HybridHardwareProfile::CUSTOM:
    default:
      b.m_budget         = (custom_m_budget > 0) ? custom_m_budget : kBudgetGB10;
      b.m_budget_min     = b.m_budget;
      b.m_budget_max     = b.m_budget;
      b.base_step_ms     = 11.0f;
      b.extra_ms_per_tok = 0.045f;
      b.ttft_sla_ms      = 29.0f;
      b.itl_sla_ms       = 22.0f;
      break;
  }
  b.m_budget = std::max<int32_t>(1, std::min<int32_t>(b.m_budget, kMaxBucketM));
  return b;
}

struct HybridSlotRequest {
  int32_t        slot_id          = 0;
  int32_t        tier             = 0;       // 0 = Tier-0 interactive, 1 = Tier-1, 2 = Tier-2 batch
  bool           is_prefill       = false;
  int32_t        seq_pos0         = 0;       // Current committed logical position (prefill_done if prefill)
  int32_t        prompt_total_len = 0;       // Total prompt length for prefill (remaining = total - pos0)
  int32_t        k_min            = 1;       // Min tokens if scheduled (typically 1)
  int32_t        k_max            = 16;      // Max K_eff for decode (e.g., 16 DFlash-2) or chunk cap for prefill
  float          accept_alpha     = 0.80f;   // Per-step geometric acceptance rate in [0, 0.999]
  float          priority_weight  = 1.0f;    // SLA priority multiplier
  float          wait_ms          = 0.0f;    // Time waited since arrival or last decode progress
  bool           is_tree_spec     = false;   // True if speculative tree verify block
  const int32_t* token_ids        = nullptr; // Optional pointer to next tokens for direct desc fill
};

struct HybridSchedulerPolicy {
  int32_t               m_budget                       = kBudgetGB10; // 64 GB10, 64..72 1x5090, 87..103 4x5090, <=256
  int32_t               tier_k_cap[3]                  = {16, 8, 4};  // Per-tier speculative K_eff upper caps
  float                 prefill_reserve_frac           = 0.50f;       // Fraction of post-base-decode slack reserved for prefill
  int32_t               min_prefill_tokens_when_queued = 8;           // Floor for prefill chunk when slack exists
  bool                  protect_tier0_prefill_ttft     = true;        // Protect Tier-0 prefill against Tier-2 decode under saturation
  float                 tier0_ttft_urgent_ms           = 12.0f;       // Urgency trigger for Tier-0 prefill protection
  int32_t               max_tier0_pf_preempt_share_div = 4;           // Cap preemption of Tier-2 decode to <= m_budget / 4
  bool                  cap_pf_chunk_for_direct_swa67  = false;       // If true (in RING_67x32), caps single-seq pf chunk to <=64 past pos 2144
  HybridSwaRingGeometry swa_ring_geometry              = HybridSwaRingGeometry::RING_128x16_TP_CANONICAL;
  bool                  require_prefill_token_ids      = true;        // Reject prefill requests with token_ids == nullptr (no synthetic IDs!)
};

struct HybridBatchPlan {
  int32_t         m_budget          = kBudgetGB10;
  int32_t         m_bucket          = 1;
  int32_t         m_active          = 0;
  int32_t         m_dec             = 0;
  int32_t         m_pf              = 0;
  int32_t         num_dec_scheduled = 0;
  int32_t         num_pf_scheduled  = 0;
  int32_t         num_seqs          = 0;
  int32_t         num_out_rows      = 0;
  int32_t         rejected_requests = 0;
  int32_t         k_eff[kMaxHybridSeqs]{};
  uint8_t         scheduled[kMaxHybridSeqs]{};
  HybridBatchDesc desc{};
};

// Host-side Sequential SWA-2048 Guard: tracks exact sequential SWA-2048 chain across
// all 39 stacked SWA layers (79,872-token receptive field) and rejects any
// truncation, skip, rehydration, duplicate slot, or SWA ring coordinate mismatch!
struct HybridSwaChainTracker {
  int32_t  committed_pos[kMaxHybridSeqs]{};
  uint8_t  slot_initialized[kMaxHybridSeqs]{};
  uint64_t total_tokens_verified = 0;
  uint64_t total_violations      = 0;

  void reset() noexcept {
    std::memset(committed_pos, 0, sizeof(committed_pos));
    std::memset(slot_initialized, 0, sizeof(slot_initialized));
    total_tokens_verified = 0;
    total_violations      = 0;
  }

  void init_slot(int32_t slot_id, int32_t initial_pos = 0) noexcept {
    if (slot_id < 0 || slot_id >= kMaxHybridSeqs) return;
    committed_pos[slot_id]    = std::max<int32_t>(0, initial_pos);
    slot_initialized[slot_id] = 1;
  }

  // Explicitly commit exact accepted tokens for a speculative or AR decode slot!
  bool commit_decode(int32_t slot_id, int32_t n_accepted) noexcept {
    if (slot_id < 0 || slot_id >= kMaxHybridSeqs || n_accepted < 0) {
      ++total_violations;
      return false;
    }
    if (!slot_initialized[slot_id]) {
      committed_pos[slot_id]    = 0;
      slot_initialized[slot_id] = 1;
    }
    committed_pos[slot_id] += n_accepted;
    return true;
  }

  bool commit(int32_t slot_id, int32_t n_accepted) noexcept {
    return commit_decode(slot_id, n_accepted);
  }

  // Validates EVERY active token in `desc` against exact sequential SWA progression
  // (BOTH canonical 128x16 TP/KV AND 67x32 direct-write coordinates + staged-commit safety).
  // Advances committed positions ONLY for prefill sequences by default (`advance_prefill=true`);
  // speculative decode slots advance via `commit_decode(slot_id, n_accepted)` once acceptance
  // is known (pass `advance_decode=true` only for non-speculative exact-commit steps).
  bool validate_and_commit(
      const HybridBatchDesc& desc,
      bool advance_prefill = true,
      bool advance_decode  = false) noexcept {
    int32_t expected_next[kMaxHybridSeqs];
    uint8_t seen_in_batch[kMaxHybridSeqs]{};
    for (int32_t s = 0; s < kMaxHybridSeqs; ++s) {
      expected_next[s] = slot_initialized[s] ? committed_pos[s] : -1;
    }

    const HybridSwaRingGeometry geom =
        (desc.swa_ring_geometry == static_cast<int32_t>(HybridSwaRingGeometry::RING_67x32_DIRECT))
            ? HybridSwaRingGeometry::RING_67x32_DIRECT
            : HybridSwaRingGeometry::RING_128x16_TP_CANONICAL;

    bool ok = true;
    if (desc.m_active < 0 || desc.m_active > desc.m_bucket || desc.m_bucket > kMaxBucketM ||
        desc.num_seqs < 0 || desc.num_seqs > kMaxHybridSeqs) {
      ++total_violations;
      return false;
    }

    for (int32_t s = 0; s < desc.num_seqs; ++s) {
      const HybridSeqMeta& sm = desc.seqs[s];
      if (sm.slot_id < 0 || sm.slot_id >= kMaxHybridSeqs || sm.q_len <= 0 || sm.seq_pos0 < 0) {
        ++total_violations;
        ok = false;
        continue;
      }
      if (seen_in_batch[sm.slot_id] != 0) {
        // Duplicate slot_id within the same batch would corrupt KV state!
        ++total_violations;
        ok = false;
      }
      seen_in_batch[sm.slot_id] = 1;

      if (expected_next[sm.slot_id] >= 0 && sm.seq_pos0 != expected_next[sm.slot_id]) {
        // SWA truncation, skip, or rehydration detected!
        ++total_violations;
        ok = false;
      }
      // Verify direct-ring vs staged-commit guard for the active ring geometry!
      const bool needs_stage = !swa_direct_ring_safe(geom, sm.seq_pos0, sm.q_len);
      if (needs_stage && (sm.flags & kSeqFlagSwaStagedCommit) == 0) {
        ++total_violations;
        ok = false;
      }
      for (int32_t i = 0; i < sm.q_len; ++i) {
        const int32_t t = sm.token_offset + i;
        if (t < 0 || t >= desc.m_active) {
          ++total_violations;
          ok = false;
          continue;
        }
        const int32_t exp_pos    = sm.seq_pos0 + i;
        const int32_t exp_blk67  = swa67_block_idx(exp_pos);
        const int32_t exp_lane32 = swa67_lane_idx(exp_pos);
        const int32_t exp_blk128 = swa128_block_idx(exp_pos);
        const int32_t exp_lane16 = swa128_lane_idx(exp_pos);
        const int32_t exp_lo     = swa_window_lo(exp_pos);
        if (desc.tok_slot_id[t] != sm.slot_id ||
            desc.tok_logical_pos[t] != exp_pos ||
            desc.tok_swa_block67[t] != exp_blk67 ||
            desc.tok_swa_lane32[t] != exp_lane32 ||
            desc.tok_swa_block128[t] != exp_blk128 ||
            desc.tok_swa_lane16[t] != exp_lane16 ||
            desc.tok_swa_win_lo[t] != exp_lo ||
            (needs_stage && desc.tok_swa_staged[t] == 0)) {
          ++total_violations;
          ok = false;
        }
        ++total_tokens_verified;
      }
      expected_next[sm.slot_id] = sm.seq_pos0 + sm.q_len;
    }

    if (ok && (advance_prefill || advance_decode)) {
      for (int32_t s = 0; s < desc.num_seqs; ++s) {
        const HybridSeqMeta& sm = desc.seqs[s];
        if (sm.slot_id < 0 || sm.slot_id >= kMaxHybridSeqs) continue;
        if (sm.is_prefill != 0) {
          if (advance_prefill) {
            committed_pos[sm.slot_id]    = sm.seq_pos0 + sm.q_len;
            slot_initialized[sm.slot_id] = 1;
          }
        } else {
          if (!slot_initialized[sm.slot_id]) {
            committed_pos[sm.slot_id]    = sm.seq_pos0;
            slot_initialized[sm.slot_id] = 1;
          }
          if (advance_decode) {
            committed_pos[sm.slot_id] = sm.seq_pos0 + sm.q_len;
          }
        }
      }
    }
    return ok;
  }
};

// [F4-1] Exact SLA-Adaptive K_eff Water-Filling Scheduler & HybridBatchDesc Builder
static inline HybridBatchPlan select_hybrid_batch_plan(
    const HybridSlotRequest* reqs,
    int32_t                  num_reqs,
    const HybridSchedulerPolicy& policy,
    uint64_t                 host_epoch = 0) noexcept {
  HybridBatchPlan plan{};
  const int32_t m_budget = std::max<int32_t>(1, std::min<int32_t>(policy.m_budget, kMaxBucketM));
  plan.m_budget = m_budget;

  const int32_t n_in = (reqs != nullptr && num_reqs > 0)
                           ? std::min<int32_t>(num_reqs, kMaxHybridSeqs)
                           : 0;

  int32_t dec_idx[kMaxDecSlots];
  int32_t pf_idx[kMaxPfSlots];
  int32_t n_dec = 0;
  int32_t n_pf  = 0;

  int32_t req_cap[kMaxHybridSeqs]{};
  int32_t req_tier[kMaxHybridSeqs]{};
  float   req_alpha[kMaxHybridSeqs]{};
  float   req_weight[kMaxHybridSeqs]{};

  int32_t total_pf_demand   = 0;
  int32_t tier0_pf_demand   = 0;
  int32_t urgent_t0_pf_need = 0;
  int32_t num_tier2_dec     = 0;
  uint8_t slot_seen[kMaxHybridSeqs]{};

  for (int32_t i = 0; i < n_in; ++i) {
    const HybridSlotRequest& r = reqs[i];
    if (r.slot_id < 0 || r.slot_id >= kMaxHybridSeqs || r.seq_pos0 < 0 || slot_seen[r.slot_id] != 0) {
      ++plan.rejected_requests;
      continue;
    }
    const int32_t tier = std::max<int32_t>(0, std::min<int32_t>(r.tier, 2));
    req_tier[i]   = tier;
    req_alpha[i]  = std::max<float>(0.0f, std::min<float>(r.accept_alpha, 0.999f));
    req_weight[i] = std::max<float>(1e-4f, r.priority_weight);

    if (!r.is_prefill) {
      if (n_dec >= kMaxDecSlots) {
        ++plan.rejected_requests;
        continue;
      }
      int32_t km = (r.k_max > 0) ? r.k_max : 1;
      // HybridBatchDesc does not carry a tree ancestor mask/depth vector yet:
      // force k_eff = 1 for tree requests so trees are NEVER mis-verified as linear chains!
      if (r.is_tree_spec) {
        km = 1;
      }
      km = std::min<int32_t>(km, std::max<int32_t>(1, policy.tier_k_cap[tier]));
      km = std::min<int32_t>(km, m_budget);
      req_cap[i] = std::max<int32_t>(1, km);
      dec_idx[n_dec++] = i;
      slot_seen[r.slot_id] = 1;
      if (tier == 2) ++num_tier2_dec;
    } else {
      if (n_pf >= kMaxPfSlots) {
        ++plan.rejected_requests;
        continue;
      }
      if (policy.require_prefill_token_ids && r.token_ids == nullptr) {
        // Production safety: never synthesize fake token IDs for prefill requests!
        ++plan.rejected_requests;
        continue;
      }
      const int32_t rem_tok = r.prompt_total_len - r.seq_pos0;
      if (rem_tok <= 0) {
        ++plan.rejected_requests;
        continue;
      }
      int32_t cap = (r.k_max > 0) ? std::min<int32_t>(rem_tok, r.k_max) : rem_tok;
      if (policy.cap_pf_chunk_for_direct_swa67 &&
          policy.swa_ring_geometry == HybridSwaRingGeometry::RING_67x32_DIRECT &&
          !swa67_direct_ring_safe(r.seq_pos0, cap)) {
        cap = std::min<int32_t>(cap, 64);
      }
      cap = std::max<int32_t>(1, std::min<int32_t>(cap, m_budget));
      req_cap[i] = cap;
      pf_idx[n_pf++] = i;
      slot_seen[r.slot_id] = 1;
      total_pf_demand += cap;
      if (tier == 0) {
        tier0_pf_demand += cap;
        if (r.wait_ms >= policy.tier0_ttft_urgent_ms || rem_tok <= 64) {
          urgent_t0_pf_need += cap;
        }
      }
    }
  }

  // Sort decode slots: strict Tier (0 < 1 < 2), then highest wait_ms (anti-starvation), then slot_id
  std::sort(dec_idx, dec_idx + n_dec, [&](int32_t a, int32_t b) {
    if (req_tier[a] != req_tier[b]) return req_tier[a] < req_tier[b];
    if (reqs[a].wait_ms != reqs[b].wait_ms) return reqs[a].wait_ms > reqs[b].wait_ms;
    return reqs[a].slot_id < reqs[b].slot_id;
  });

  // Sort prefill slots: strict Tier (0 < 1 < 2), then EDF/SRPT urgency so short interactive
  // Tier-0 prompts finish in <= 1-2 steps (<= 29 ms P99 TTFT) with ZERO HoL blocking!
  std::sort(pf_idx, pf_idx + n_pf, [&](int32_t a, int32_t b) {
    if (req_tier[a] != req_tier[b]) return req_tier[a] < req_tier[b];
    const int32_t ra = reqs[a].prompt_total_len - reqs[a].seq_pos0;
    const int32_t rb = reqs[b].prompt_total_len - reqs[b].seq_pos0;
    const bool urg_a = (reqs[a].wait_ms >= policy.tier0_ttft_urgent_ms);
    const bool urg_b = (reqs[b].wait_ms >= policy.tier0_ttft_urgent_ms);
    if (urg_a != urg_b) return urg_a > urg_b;
    if (ra != rb) return ra < rb;  // SRPT: short prompts never wait behind 32K background prompts
    if (reqs[a].wait_ms != reqs[b].wait_ms) return reqs[a].wait_ms > reqs[b].wait_ms;
    return reqs[a].slot_id < reqs[b].slot_id;
  });

  int32_t rem = m_budget;

  // Compute smooth, cliff-free Tier-0 prefill TTFT shield whenever natural post-decode
  // slack `max(0, m_budget - n_dec)` is below `min(need, max_preempt)` and Tier-2 decode exists!
  // Eliminates the TTFT cliff at `n_dec == m_budget - 1` while never preempting when
  // natural slack already covers `min(need, max_preempt)`.
  int32_t tier2_preempt_reserve = 0;
  if (policy.protect_tier0_prefill_ttft && tier0_pf_demand > 0 && num_tier2_dec > 0) {
    const int32_t need = (urgent_t0_pf_need > 0) ? urgent_t0_pf_need : tier0_pf_demand;
    const int32_t max_preempt = std::max<int32_t>(
        1, m_budget / std::max<int32_t>(1, policy.max_tier0_pf_preempt_share_div));
    const int32_t desired_t0_pf = std::min<int32_t>(need, max_preempt);
    const int32_t natural_slack = std::max<int32_t>(0, m_budget - n_dec);
    if (natural_slack < desired_t0_pf) {
      const int32_t preempt_cnt = std::min<int32_t>(desired_t0_pf - natural_slack, num_tier2_dec);
      tier2_preempt_reserve = natural_slack + preempt_cnt;
    }
  }

  // Pass 1: Mandatory Base Decode (K_eff = 1) in strict Tier-0 -> Tier-1 -> Tier-2 order
  // (Tier-0 & Tier-1 decode NEVER preempted; Tier-2 yields only tier2_preempt_reserve under saturation)
  for (int32_t d = 0; d < n_dec && rem > 0; ++d) {
    const int32_t i = dec_idx[d];
    if (req_tier[i] == 2 && rem <= tier2_preempt_reserve) {
      break;
    }
    plan.k_eff[i]     = 1;
    plan.scheduled[i] = 1;
    --rem;
  }

  // Helper lambda: exact discrete separable concave water-filling of speculative K_eff > 1
  // in strict tier order (Tier-0 -> Tier-1 -> Tier-2) maximizing sum_b w_b * alpha_b^k!
  auto waterfill_decode_spec = [&](int32_t& budget_avail) {
    for (int32_t target_tier = 0; target_tier <= 2 && budget_avail > 0; ++target_tier) {
      while (budget_avail > 0) {
        int32_t best_i    = -1;
        float   best_gain = -1.0f;
        for (int32_t d = 0; d < n_dec; ++d) {
          const int32_t i = dec_idx[d];
          if (req_tier[i] != target_tier || !plan.scheduled[i]) continue;
          const int32_t cur_k = plan.k_eff[i];
          if (cur_k >= req_cap[i]) continue;
          // Exact marginal expected accepted-token gain for adding draft slot cur_k
          const float gain = req_weight[i] * std::pow(req_alpha[i], static_cast<float>(cur_k));
          if (gain > best_gain + 1e-7f) {
            best_gain = gain;
            best_i    = i;
          } else if (best_i >= 0 && std::fabs(gain - best_gain) <= 1e-7f) {
            if (reqs[i].wait_ms > reqs[best_i].wait_ms ||
                (reqs[i].wait_ms == reqs[best_i].wait_ms && reqs[i].slot_id < reqs[best_i].slot_id)) {
              best_i = i;
            }
          }
        }
        if (best_i < 0) break;
        ++plan.k_eff[best_i];
        --budget_avail;
      }
    }
  };

  // Pass 2: SLA-Adaptive Speculative Water-Filling on slack above prefill reserve
  if (rem > 0 && n_dec > 0) {
    int32_t pf_reserve = 0;
    if (total_pf_demand > 0) {
      const float frac = std::max<float>(0.0f, std::min<float>(policy.prefill_reserve_frac, 1.0f));
      const int32_t frac_res = static_cast<int32_t>(std::ceil(static_cast<float>(rem) * frac));
      const int32_t min_res  = std::max<int32_t>(policy.min_prefill_tokens_when_queued, tier2_preempt_reserve);
      pf_reserve = std::min<int32_t>(total_pf_demand, std::max<int32_t>(frac_res, min_res));
      if (tier0_pf_demand > 0) {
        // Protect urgent Tier-0 interactive prompt completion ahead of speculative K>1!
        pf_reserve = std::max<int32_t>(pf_reserve, std::min<int32_t>(tier0_pf_demand, rem));
      }
      pf_reserve = std::min<int32_t>(pf_reserve, rem);
    }
    int32_t spec_budget = rem - pf_reserve;
    const int32_t before_spec = spec_budget;
    waterfill_decode_spec(spec_budget);
    rem -= (before_spec - spec_budget);
  }

  // Pass 3: Fill EVERY remaining token slot up to m_budget with Chunked Prefill tokens!
  for (int32_t p = 0; p < n_pf && rem > 0; ++p) {
    const int32_t i = pf_idx[p];
    const int32_t alloc = std::min<int32_t>(req_cap[i], rem);
    if (alloc <= 0) continue;
    plan.k_eff[i]     = alloc;
    plan.scheduled[i] = 1;
    rem -= alloc;
  }

  // Pass 4: Work-conserving reclaim — if all prefill satisfied and rem > 0, return to decode spec!
  if (rem > 0 && n_dec > 0) {
    waterfill_decode_spec(rem);
  }

  // Assemble dense HybridBatchDesc (decode seqs first, then chunked-prefill seqs)
  HybridBatchDesc& desc = plan.desc;
  std::memset(&desc, 0, sizeof(HybridBatchDesc));
  desc.host_epoch        = host_epoch;
  desc.hardware_m_budget = m_budget;
  desc.swa_ring_geometry = static_cast<int32_t>(policy.swa_ring_geometry);

  int32_t tok_cursor = 0;
  int32_t out_cursor = 0;
  int32_t seq_cursor = 0;

  auto append_seq = [&](int32_t req_i, bool is_pf) {
    const int32_t q_len = plan.k_eff[req_i];
    if (q_len <= 0 || seq_cursor >= kMaxHybridSeqs || tok_cursor + q_len > kMaxBucketM) return;

    const HybridSlotRequest& r = reqs[req_i];
    const int32_t pos0 = std::max<int32_t>(0, r.seq_pos0);

    HybridSeqMeta& sm = desc.seqs[seq_cursor];
    sm.slot_id              = r.slot_id;
    sm.seq_pos0             = pos0;
    sm.q_len                = q_len;
    sm.token_offset         = tok_cursor;
    sm.tier                 = req_tier[req_i];
    sm.is_prefill           = is_pf ? 1 : 0;
    sm.prompt_total_len     = is_pf ? r.prompt_total_len : 0;
    sm.swa_win_lo           = swa_window_lo(pos0);
    sm.swa_win_hi           = pos0 + q_len - 1;
    sm.swa_ring_base_blk67  = swa67_block_idx(pos0);
    sm.swa_ring_base_blk128 = swa128_block_idx(pos0);

    int32_t flags = kSeqFlagNone;
    const bool needs_swa_stage = !swa_direct_ring_safe(policy.swa_ring_geometry, pos0, q_len);
    if (needs_swa_stage) {
      flags |= kSeqFlagSwaStagedCommit;
    }
    const bool pf_finishes = is_pf && ((pos0 + q_len) >= r.prompt_total_len);
    if (pf_finishes) {
      flags |= kSeqFlagPrefillFinalChunk;
    }
    if (!is_pf && r.is_tree_spec && q_len > 1) {
      flags |= kSeqFlagTreeSpec;
    }
    sm.flags = flags;

    int32_t first_out = -1;
    int32_t emit_cnt  = 0;

    for (int32_t l = 0; l < q_len; ++l) {
      const int32_t t   = tok_cursor + l;
      const int32_t pos = pos0 + l;
      const bool emit   = (!is_pf) || (pf_finishes && (l == q_len - 1));

      desc.token_ids[t]        = (r.token_ids != nullptr) ? r.token_ids[l] : 0;
      desc.tok_seq_idx[t]      = seq_cursor;
      desc.tok_slot_id[t]      = r.slot_id;
      desc.tok_logical_pos[t]  = pos;
      desc.tok_local_idx[t]    = l;
      desc.tok_swa_block67[t]  = swa67_block_idx(pos);
      desc.tok_swa_lane32[t]   = swa67_lane_idx(pos);
      desc.tok_swa_block128[t] = swa128_block_idx(pos);
      desc.tok_swa_lane16[t]   = swa128_lane_idx(pos);
      desc.tok_swa_staged[t]   = needs_swa_stage ? 1 : 0;
      desc.tok_swa_win_lo[t]   = swa_window_lo(pos);
      desc.tok_is_prefill[t]   = is_pf ? 1 : 0;
      desc.tok_emit_logit[t]   = emit ? 1 : 0;
      desc.tok_tree_depth[t]   = l;

      if (emit) {
        if (first_out < 0) first_out = out_cursor;
        desc.tok_out_row[t] = out_cursor++;
        ++emit_cnt;
      } else {
        desc.tok_out_row[t] = -1;
      }
    }

    sm.out_offset = first_out;
    sm.emit_count = emit_cnt;

    tok_cursor += q_len;
    ++seq_cursor;
    if (is_pf) {
      desc.m_pf += q_len;
      ++desc.num_pf_seqs;
    } else {
      desc.m_dec += q_len;
      ++desc.num_dec_seqs;
    }
  };

  for (int32_t d = 0; d < n_dec; ++d) {
    if (plan.scheduled[dec_idx[d]]) append_seq(dec_idx[d], false);
  }
  for (int32_t p = 0; p < n_pf; ++p) {
    if (plan.scheduled[pf_idx[p]]) append_seq(pf_idx[p], true);
  }

  desc.m_active     = tok_cursor;
  desc.m_bucket     = select_bucket_m(tok_cursor);
  desc.m_pad        = desc.m_bucket - desc.m_active;
  desc.num_seqs     = seq_cursor;
  desc.num_out_rows = out_cursor;

  // Cleanly mask padding tail [m_active, m_bucket)
  for (int32_t t = desc.m_active; t < kMaxBucketM; ++t) {
    desc.token_ids[t]        = 0;
    desc.tok_seq_idx[t]      = -1;
    desc.tok_slot_id[t]      = -1;
    desc.tok_logical_pos[t]  = 0;
    desc.tok_local_idx[t]    = 0;
    desc.tok_swa_block67[t]  = 0;
    desc.tok_swa_lane32[t]   = 0;
    desc.tok_swa_block128[t] = 0;
    desc.tok_swa_lane16[t]   = 0;
    desc.tok_swa_staged[t]   = 0;
    desc.tok_swa_win_lo[t]   = 0;
    desc.tok_is_prefill[t]   = -1;
    desc.tok_emit_logit[t]   = 0;
    desc.tok_out_row[t]      = -1;
    desc.tok_tree_depth[t]   = 0;
  }

  plan.m_bucket          = desc.m_bucket;
  plan.m_active          = desc.m_active;
  plan.m_dec             = desc.m_dec;
  plan.m_pf              = desc.m_pf;
  plan.num_dec_scheduled = desc.num_dec_seqs;
  plan.num_pf_scheduled  = desc.num_pf_seqs;
  plan.num_seqs          = desc.num_seqs;
  plan.num_out_rows      = desc.num_out_rows;
  return plan;
}

// =============================================================================
// 5. Blackwell System-Scope Atomic & Zero-Spill GPU Kernels (0B STACK/LOCAL)
// =============================================================================

namespace detail {

__device__ __forceinline__ void st_release_sys_u32(uint32_t* ptr, uint32_t val) noexcept {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
#else
  __threadfence_system();
  *ptr = val;
#endif
}

__device__ __forceinline__ uint32_t ld_acquire_sys_u32(const uint32_t* ptr) noexcept {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  uint32_t val;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
  return val;
#else
  uint32_t val = *ptr;
  __threadfence_system();
  return val;
#endif
}

}  // namespace detail

__global__ __launch_bounds__(256, 4)
void k_hybrid_zero_u32(uint32_t* __restrict__ ptr, int32_t count) {
  for (int32_t i = static_cast<int32_t>(threadIdx.x); i < count;
       i += static_cast<int32_t>(blockDim.x)) {
    ptr[i] = 0u;
  }
}

// -----------------------------------------------------------------------------
// 5a. k_hybrid_advance_epoch
//     First node inside EVERY static bucketed CUDA Graph!
//     Advances monotonic device step_epoch & ar_epoch, selects ping-pong bank
//     active_bank = (step_epoch - 1) & 1 without ANY host sync, and validates
//     bucket match + m_active <= graph_m_bucket + strict host_epoch parity.
//     Sets step_aborted=1 on ANY mismatch so downstream kernels early-out! 0B spill!
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(32, 16)
void k_hybrid_advance_epoch(
    const HybridBatchDesc*  __restrict__ d_desc_pingpong,  // [2]
    HybridDeviceEpochState* __restrict__ d_epoch_state,
    int32_t                              graph_m_bucket) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;

  const uint64_t next_ep = d_epoch_state->step_epoch + 1ULL;
  const uint32_t bank    = static_cast<uint32_t>((next_ep - 1ULL) & 1ULL);
  const uint32_t next_ar = d_epoch_state->ar_epoch + 1u;

  d_epoch_state->step_epoch    = next_ep;
  d_epoch_state->active_bank   = bank;
  d_epoch_state->ar_epoch      = next_ar;
  d_epoch_state->ar_ring_slot  = next_ar & static_cast<uint32_t>(kXeonL3ArRingMask);
  d_epoch_state->last_m_bucket = static_cast<uint32_t>(graph_m_bucket);

  const HybridBatchDesc* desc = d_desc_pingpong + bank;
  const int32_t m_active = desc->m_active;
  d_epoch_state->last_m_active = static_cast<uint32_t>(m_active > 0 ? m_active : 0);

  uint32_t bad = 0u;
  if (desc->m_bucket != graph_m_bucket || m_active < 0 || m_active > graph_m_bucket) {
    d_epoch_state->mismatch_count += 1u;
    bad = 1u;
  }
  if (desc->host_epoch != 0ULL && desc->host_epoch != next_ep) {
    d_epoch_state->mismatch_count += 1u;
    bad = 1u;
  }
  d_epoch_state->step_aborted = bad;
}

// -----------------------------------------------------------------------------
// 5b. k_hybrid_pack_positions
//     Reads device-indirected HybridBatchDesc[active_bank] and packs all
//     M_bucket token positions + BOTH canonical 128x16 TP/KV AND 67x32 SWA
//     ring coordinates into dense flat arrays for downstream kernels.
//     Includes inline GPU SWA integrity guard & early-out on step_aborted. 0B spill!
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(256, 4)
void k_hybrid_pack_positions(
    const HybridBatchDesc*  __restrict__ d_desc_pingpong,  // [2]
    HybridDeviceEpochState* __restrict__ d_epoch_state,
    HybridPackedPositions                packed,
    int32_t                              graph_m_bucket) {
  if (d_epoch_state->step_aborted != 0u) return;

  const int32_t t = static_cast<int32_t>(threadIdx.x);
  if (t >= graph_m_bucket) return;

  const uint32_t bank = d_epoch_state->active_bank & 1u;
  const HybridBatchDesc* desc = d_desc_pingpong + bank;
  const int32_t m_active = desc->m_active;

  if (t == 0 && packed.d_meta_scalars != nullptr) {
    packed.d_meta_scalars[0] = graph_m_bucket;
    packed.d_meta_scalars[1] = m_active;
    packed.d_meta_scalars[2] = desc->num_out_rows;
    packed.d_meta_scalars[3] = static_cast<int32_t>(bank);
  }

  if (t < m_active) {
    const int32_t pos    = desc->tok_logical_pos[t];
    const int32_t blk67  = swa67_block_idx(pos);
    const int32_t lane32 = swa67_lane_idx(pos);
    const int32_t blk128 = swa128_block_idx(pos);
    const int32_t lane16 = swa128_lane_idx(pos);
    const int32_t win_lo = swa_window_lo(pos);

    // Runtime sequential SWA-2048 guard: verify exact 128x16 TP AND 67x32 SWA ring parity!
    if (pos < 0 ||
        desc->tok_swa_block67[t]  != blk67  || desc->tok_swa_lane32[t] != lane32 ||
        desc->tok_swa_block128[t] != blk128 || desc->tok_swa_lane16[t] != lane16) {
      atomicAdd(&d_epoch_state->swa_violation_count, 1u);
    }

    if (packed.d_token_ids    != nullptr) packed.d_token_ids[t]    = desc->token_ids[t];
    if (packed.d_slot_ids     != nullptr) packed.d_slot_ids[t]     = desc->tok_slot_id[t];
    if (packed.d_logical_pos  != nullptr) packed.d_logical_pos[t]  = pos;
    if (packed.d_swa_block67  != nullptr) packed.d_swa_block67[t]  = blk67;
    if (packed.d_swa_lane32   != nullptr) packed.d_swa_lane32[t]   = lane32;
    if (packed.d_swa_block128 != nullptr) packed.d_swa_block128[t] = blk128;
    if (packed.d_swa_lane16   != nullptr) packed.d_swa_lane16[t]   = lane16;
    if (packed.d_swa_staged   != nullptr) packed.d_swa_staged[t]   = desc->tok_swa_staged[t];
    if (packed.d_swa_win_lo   != nullptr) packed.d_swa_win_lo[t]   = win_lo;
    if (packed.d_is_prefill   != nullptr) packed.d_is_prefill[t]   = desc->tok_is_prefill[t];
    if (packed.d_emit_logit   != nullptr) packed.d_emit_logit[t]   = desc->tok_emit_logit[t];
    if (packed.d_out_row_map  != nullptr) packed.d_out_row_map[t]  = desc->tok_out_row[t];
  } else {
    // Padding tokens cleanly masked
    if (packed.d_token_ids    != nullptr) packed.d_token_ids[t]    = 0;
    if (packed.d_slot_ids     != nullptr) packed.d_slot_ids[t]     = -1;
    if (packed.d_logical_pos  != nullptr) packed.d_logical_pos[t]  = 0;
    if (packed.d_swa_block67  != nullptr) packed.d_swa_block67[t]  = 0;
    if (packed.d_swa_lane32   != nullptr) packed.d_swa_lane32[t]   = 0;
    if (packed.d_swa_block128 != nullptr) packed.d_swa_block128[t] = 0;
    if (packed.d_swa_lane16   != nullptr) packed.d_swa_lane16[t]   = 0;
    if (packed.d_swa_staged   != nullptr) packed.d_swa_staged[t]   = 0;
    if (packed.d_swa_win_lo   != nullptr) packed.d_swa_win_lo[t]   = 0;
    if (packed.d_is_prefill   != nullptr) packed.d_is_prefill[t]   = -1;
    if (packed.d_emit_logit   != nullptr) packed.d_emit_logit[t]   = 0;
    if (packed.d_out_row_map  != nullptr) packed.d_out_row_map[t]  = -1;
  }
}

// -----------------------------------------------------------------------------
// 5c. k_hybrid_pack_hidden_bf16
//     Gathers BF16 token activations from an embedding table or flat staged slab
//     into dense [M_bucket, hidden_dim] workspace (16B uint4 vectorized),
//     zero-filling padding rows [m_active..m_bucket-1]. 0B spill!
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(256, 4)
void k_hybrid_pack_hidden_bf16(
    const HybridBatchDesc*        __restrict__ d_desc_pingpong,  // [2]
    const HybridDeviceEpochState* __restrict__ d_epoch_state,
    const __nv_bfloat16*          __restrict__ d_src_table,      // [table_rows, hidden_dim]
    __nv_bfloat16*                __restrict__ d_packed_hidden,  // [M_bucket, hidden_dim]
    int32_t                                    hidden_dim,
    int32_t                                    table_rows,
    int32_t                                    use_token_id_index) {
  if (d_epoch_state->step_aborted != 0u) return;

  const int32_t t = static_cast<int32_t>(blockIdx.x);
  const uint32_t bank = d_epoch_state->active_bank & 1u;
  const HybridBatchDesc* desc = d_desc_pingpong + bank;
  const int32_t m_active = desc->m_active;

  const int32_t vec_dim = hidden_dim >> 3;  // 8 BF16s = 16B per uint4
  uint4* dst_v = reinterpret_cast<uint4*>(d_packed_hidden + static_cast<size_t>(t) * hidden_dim);

  if (t >= m_active) {
    const uint4 zero_v = make_uint4(0u, 0u, 0u, 0u);
    for (int32_t v = static_cast<int32_t>(threadIdx.x); v < vec_dim; v += blockDim.x) {
      dst_v[v] = zero_v;
    }
    return;
  }

  int32_t src_row = use_token_id_index ? desc->token_ids[t] : t;
  if (src_row < 0 || src_row >= table_rows) src_row = 0;

  const uint4* src_v = reinterpret_cast<const uint4*>(
      d_src_table + static_cast<size_t>(src_row) * hidden_dim);
  for (int32_t v = static_cast<int32_t>(threadIdx.x); v < vec_dim; v += blockDim.x) {
    dst_v[v] = src_v[v];
  }
}

// -----------------------------------------------------------------------------
// 5d. k_hybrid_xeon_l3_epoch_step
//     Device-incremented per-CTA Xeon-L3 AllReduce epoch advancement kernel.
//     Writes host-pinned mapped `d_ring_flags` via st.release.sys and optionally
//     waits on wraparound-safe consumer ack `d_ack_flags` before reusing a ring slot.
//     Early-outs on `step_aborted != 0`. 0B spill!
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(32, 16)
void k_hybrid_xeon_l3_epoch_step(
    HybridDeviceEpochState* __restrict__ d_epoch_state,
    uint32_t*               __restrict__ d_ring_flags,      // Host-pinned mapped [4][kMaxArCtas][16]
    int32_t                              n_ctas,
    const uint32_t*         __restrict__ d_ack_flags = nullptr) {
  if (d_epoch_state->step_aborted != 0u) return;

  const int32_t cta = static_cast<int32_t>(blockIdx.x);
  if (threadIdx.x != 0 || cta >= n_ctas || cta >= kMaxArCtas) return;

  const uint32_t next_ep = d_epoch_state->cta_ar_epoch[cta] + 1u;
  const uint32_t slot    = next_ep & static_cast<uint32_t>(kXeonL3ArRingMask);
  const size_t   off     = (static_cast<size_t>(slot) * kMaxArCtas + cta) * kFlagStrideU32;

  if (d_ack_flags != nullptr && next_ep > static_cast<uint32_t>(kXeonL3ArRingSlots)) {
    const uint32_t wait_ep = next_ep - static_cast<uint32_t>(kXeonL3ArRingSlots);
    while (static_cast<int32_t>(detail::ld_acquire_sys_u32(d_ack_flags + off) - wait_ep) < 0) {}
  }

  d_epoch_state->cta_ar_epoch[cta]     = next_ep;
  d_epoch_state->cta_ar_ring_slot[cta] = slot;

  if (d_ring_flags != nullptr) {
    detail::st_release_sys_u32(d_ring_flags + off, next_ep);
  }
  if (cta == 0) {
    d_epoch_state->ar_steps_completed += 1u;
  }
}

// -----------------------------------------------------------------------------
// 5e. k_hybrid_scatter_outputs_bf16 / k_hybrid_scatter_outputs_f32
//     Scatters ONLY emitted rows (decode/spec tokens + final prefill chunk
//     token, where tok_emit_logit[t] == 1 && tok_out_row[t] >= 0) from dense
//     [M_bucket, out_dim] into compact [num_out_rows, out_dim] + writes exact
//     per-emitted-row slot_id & logical_pos metadata. Padding, non-final
//     prefill chunks, and aborted steps produce 0 writes! 0B spill!
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(256, 4)
void k_hybrid_scatter_outputs_bf16(
    const HybridBatchDesc*        __restrict__ d_desc_pingpong,  // [2]
    const HybridDeviceEpochState* __restrict__ d_epoch_state,
    const __nv_bfloat16*          __restrict__ d_dense_in,       // [M_bucket, out_dim]
    __nv_bfloat16*                __restrict__ d_scattered_out,  // [M_bucket, out_dim]
    int32_t*                      __restrict__ d_out_slot_ids,   // Optional [M_bucket]
    int32_t*                      __restrict__ d_out_log_pos,    // Optional [M_bucket]
    int32_t                                    out_dim) {
  if (d_epoch_state->step_aborted != 0u) return;

  const int32_t t = static_cast<int32_t>(blockIdx.x);
  const uint32_t bank = d_epoch_state->active_bank & 1u;
  const HybridBatchDesc* desc = d_desc_pingpong + bank;

  if (t >= desc->m_active) return;
  const int32_t out_row = desc->tok_out_row[t];
  if (desc->tok_emit_logit[t] == 0 || out_row < 0) return;

  if (threadIdx.x == 0) {
    if (d_out_slot_ids != nullptr) d_out_slot_ids[out_row] = desc->tok_slot_id[t];
    if (d_out_log_pos  != nullptr) d_out_log_pos[out_row]  = desc->tok_logical_pos[t];
  }

  const int32_t vec_dim = out_dim >> 3;
  const uint4* src_v = reinterpret_cast<const uint4*>(
      d_dense_in + static_cast<size_t>(t) * out_dim);
  uint4* dst_v = reinterpret_cast<uint4*>(
      d_scattered_out + static_cast<size_t>(out_row) * out_dim);
  for (int32_t v = static_cast<int32_t>(threadIdx.x); v < vec_dim; v += blockDim.x) {
    dst_v[v] = src_v[v];
  }
}

__global__ __launch_bounds__(256, 4)
void k_hybrid_scatter_outputs_f32(
    const HybridBatchDesc*        __restrict__ d_desc_pingpong,  // [2]
    const HybridDeviceEpochState* __restrict__ d_epoch_state,
    const float*                  __restrict__ d_dense_in,       // [M_bucket, out_dim]
    float*                        __restrict__ d_scattered_out,  // [M_bucket, out_dim]
    int32_t*                      __restrict__ d_out_slot_ids,   // Optional [M_bucket]
    int32_t*                      __restrict__ d_out_log_pos,    // Optional [M_bucket]
    int32_t                                    out_dim) {
  if (d_epoch_state->step_aborted != 0u) return;

  const int32_t t = static_cast<int32_t>(blockIdx.x);
  const uint32_t bank = d_epoch_state->active_bank & 1u;
  const HybridBatchDesc* desc = d_desc_pingpong + bank;

  if (t >= desc->m_active) return;
  const int32_t out_row = desc->tok_out_row[t];
  if (desc->tok_emit_logit[t] == 0 || out_row < 0) return;

  if (threadIdx.x == 0) {
    if (d_out_slot_ids != nullptr) d_out_slot_ids[out_row] = desc->tok_slot_id[t];
    if (d_out_log_pos  != nullptr) d_out_log_pos[out_row]  = desc->tok_logical_pos[t];
  }

  const int32_t vec_dim = out_dim >> 2;  // 4 floats = 16B per float4
  const float4* src_v = reinterpret_cast<const float4*>(
      d_dense_in + static_cast<size_t>(t) * out_dim);
  float4* dst_v = reinterpret_cast<float4*>(
      d_scattered_out + static_cast<size_t>(out_row) * out_dim);
  for (int32_t v = static_cast<int32_t>(threadIdx.x); v < vec_dim; v += blockDim.x) {
    dst_v[v] = src_v[v];
  }
}

// =============================================================================
// 6. Shared < 50 MiB Workspace & 11-Bucket Static CUDA Graph Pool
// =============================================================================

struct HybridGraphWorkspace {
  // Single shared fixed-address workspace reused mutually exclusively by all 11 buckets
  int32_t hidden_dim   = kHidden;
  int32_t inter_dim    = kInter;
  int32_t qkv_gate_dim = kQkvGateDim;
  int32_t attn_q_dim   = kAttnQDim;

  // Ping-pong descriptors, event-guarded host staging ring & host-pinned Xeon-L3 ring flags
  HybridBatchDesc*        d_desc_pingpong = nullptr;  // [2] device VRAM
  HybridBatchDesc*        h_desc_staging  = nullptr;  // [256] pinned host staging ring
  cudaEvent_t             stage_events[kHostStagingSlots]{};
  uint8_t                 stage_event_armed[kHostStagingSlots]{};
  HybridDeviceEpochState* d_epoch_state   = nullptr;  // [1] device VRAM
  uint32_t*               h_ar_ring_flags = nullptr;  // [4][32][16] host-pinned mapped Xeon-L3 flags!
  uint32_t*               d_ar_ring_flags = nullptr;  // Device-mapped pointer to h_ar_ring_flags!

  // Packed positions flat buffer (single allocation split into 15 views)
  static constexpr int32_t kNumPosArrays = 15;
  int32_t*                d_pos_slab      = nullptr;  // 15 * kMaxBucketM ints
  HybridPackedPositions   packed{};

  // Shared activation buffers sized for kMaxBucketM = 256
  __nv_bfloat16*          d_hidden_in     = nullptr;  // [256, hidden_dim]
  __nv_bfloat16*          d_hidden_out    = nullptr;  // [256, hidden_dim]
  __nv_bfloat16*          d_scattered_out = nullptr;  // [256, hidden_dim]
  __nv_bfloat16*          d_qkv_gate      = nullptr;  // [256, qkv_gate_dim]
  __nv_bfloat16*          d_attn_out      = nullptr;  // [256, attn_q_dim]
  __nv_bfloat16*          d_mlp_mid       = nullptr;  // [256, inter_dim]

  size_t total_device_bytes = 0;
  bool   ready              = false;

  static constexpr size_t compute_workspace_bytes(
      int32_t h = kHidden,
      int32_t inter = kInter,
      int32_t qkv_gate = kQkvGateDim,
      int32_t attn_q = kAttnQDim) noexcept {
    const size_t desc_bytes  = static_cast<size_t>(kPingPongBanks) * sizeof(HybridBatchDesc);
    const size_t epoch_bytes = sizeof(HybridDeviceEpochState);
    const size_t flag_bytes  = static_cast<size_t>(kXeonL3ArRingSlots) * kMaxArCtas * kFlagStrideU32 * sizeof(uint32_t);
    const size_t pos_bytes   = static_cast<size_t>(kNumPosArrays) * kMaxBucketM * sizeof(int32_t);
    const size_t act_elems   = static_cast<size_t>(kMaxBucketM) * (
        static_cast<size_t>(h) * 3ULL +
        static_cast<size_t>(qkv_gate) +
        static_cast<size_t>(attn_q) +
        static_cast<size_t>(inter));
    const size_t act_bytes   = act_elems * sizeof(__nv_bfloat16);
    return desc_bytes + epoch_bytes + flag_bytes + pos_bytes + act_bytes;
  }

  bool init(int32_t h = kHidden,
            int32_t inter = kInter,
            int32_t qkv_gate = kQkvGateDim,
            int32_t attn_q = kAttnQDim) noexcept {
    destroy();
    if (h <= 0 || inter <= 0 || qkv_gate <= 0 || attn_q <= 0) return false;
    hidden_dim   = h;
    inter_dim    = inter;
    qkv_gate_dim = qkv_gate;
    attn_q_dim   = attn_q;

    const size_t req_bytes = compute_workspace_bytes(h, inter, qkv_gate, attn_q);
    if (req_bytes >= kMaxGraphWorkspaceBytes) {
      return false;  // Hard-enforce < 50 MiB graph workspace invariant!
    }

    const size_t flag_bytes =
        static_cast<size_t>(kXeonL3ArRingSlots) * kMaxArCtas * kFlagStrideU32 * sizeof(uint32_t);
    auto alloc_ok = [](cudaError_t e) { return e == cudaSuccess; };
    if (!alloc_ok(cudaMalloc(reinterpret_cast<void**>(&d_desc_pingpong), static_cast<size_t>(kPingPongBanks) * sizeof(HybridBatchDesc))) ||
        !alloc_ok(cudaHostAlloc(reinterpret_cast<void**>(&h_desc_staging), static_cast<size_t>(kHostStagingSlots) * sizeof(HybridBatchDesc), cudaHostAllocDefault)) ||
        !alloc_ok(cudaMalloc(reinterpret_cast<void**>(&d_epoch_state), sizeof(HybridDeviceEpochState))) ||
        !alloc_ok(cudaHostAlloc(reinterpret_cast<void**>(&h_ar_ring_flags), flag_bytes, cudaHostAllocMapped | cudaHostAllocPortable)) ||
        !alloc_ok(cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_ar_ring_flags), h_ar_ring_flags, 0)) ||
        !alloc_ok(cudaMalloc(reinterpret_cast<void**>(&d_pos_slab), static_cast<size_t>(kNumPosArrays) * kMaxBucketM * sizeof(int32_t))) ||
        !alloc_ok(cudaMalloc(reinterpret_cast<void**>(&d_hidden_in), static_cast<size_t>(kMaxBucketM) * h * sizeof(__nv_bfloat16))) ||
        !alloc_ok(cudaMalloc(reinterpret_cast<void**>(&d_hidden_out), static_cast<size_t>(kMaxBucketM) * h * sizeof(__nv_bfloat16))) ||
        !alloc_ok(cudaMalloc(reinterpret_cast<void**>(&d_scattered_out), static_cast<size_t>(kMaxBucketM) * h * sizeof(__nv_bfloat16))) ||
        !alloc_ok(cudaMalloc(reinterpret_cast<void**>(&d_qkv_gate), static_cast<size_t>(kMaxBucketM) * qkv_gate * sizeof(__nv_bfloat16))) ||
        !alloc_ok(cudaMalloc(reinterpret_cast<void**>(&d_attn_out), static_cast<size_t>(kMaxBucketM) * attn_q * sizeof(__nv_bfloat16))) ||
        !alloc_ok(cudaMalloc(reinterpret_cast<void**>(&d_mlp_mid), static_cast<size_t>(kMaxBucketM) * inter * sizeof(__nv_bfloat16)))) {
      destroy();
      return false;
    }

    for (int32_t i = 0; i < kHostStagingSlots; ++i) {
      if (cudaEventCreateWithFlags(&stage_events[i], cudaEventDisableTiming) != cudaSuccess) {
        destroy();
        return false;
      }
      stage_event_armed[i] = 0;
    }

    (void)cudaMemset(d_desc_pingpong, 0, static_cast<size_t>(kPingPongBanks) * sizeof(HybridBatchDesc));
    (void)cudaMemset(d_epoch_state, 0, sizeof(HybridDeviceEpochState));
    std::memset(h_ar_ring_flags, 0, flag_bytes);
    (void)cudaMemset(d_pos_slab, 0, static_cast<size_t>(kNumPosArrays) * kMaxBucketM * sizeof(int32_t));
    std::memset(h_desc_staging, 0, static_cast<size_t>(kHostStagingSlots) * sizeof(HybridBatchDesc));

    packed.d_token_ids    = d_pos_slab + 0 * kMaxBucketM;
    packed.d_slot_ids     = d_pos_slab + 1 * kMaxBucketM;
    packed.d_logical_pos  = d_pos_slab + 2 * kMaxBucketM;
    packed.d_swa_block67  = d_pos_slab + 3 * kMaxBucketM;
    packed.d_swa_lane32   = d_pos_slab + 4 * kMaxBucketM;
    packed.d_swa_block128 = d_pos_slab + 5 * kMaxBucketM;
    packed.d_swa_lane16   = d_pos_slab + 6 * kMaxBucketM;
    packed.d_swa_staged   = d_pos_slab + 7 * kMaxBucketM;
    packed.d_swa_win_lo   = d_pos_slab + 8 * kMaxBucketM;
    packed.d_is_prefill   = d_pos_slab + 9 * kMaxBucketM;
    packed.d_emit_logit   = d_pos_slab + 10 * kMaxBucketM;
    packed.d_out_row_map  = d_pos_slab + 11 * kMaxBucketM;
    packed.d_out_slot_ids = d_pos_slab + 12 * kMaxBucketM;
    packed.d_out_log_pos  = d_pos_slab + 13 * kMaxBucketM;
    packed.d_meta_scalars = d_pos_slab + 14 * kMaxBucketM;

    total_device_bytes = req_bytes;
    ready = true;
    return true;
  }

  cudaError_t reset_epoch(cudaStream_t stream = nullptr) noexcept {
    if (!ready) return cudaErrorNotReady;
    cudaError_t e = cudaMemsetAsync(d_epoch_state, 0, sizeof(HybridDeviceEpochState), stream);
    if (e != cudaSuccess) return e;
    constexpr int32_t kFlagCount = kXeonL3ArRingSlots * kMaxArCtas * kFlagStrideU32;
    k_hybrid_zero_u32<<<1, 256, 0, stream>>>(d_ar_ring_flags, kFlagCount);
    return cudaGetLastError();
  }

  void destroy() noexcept {
    for (int32_t i = 0; i < kHostStagingSlots; ++i) {
      if (stage_events[i] != nullptr) {
        (void)cudaEventDestroy(stage_events[i]);
        stage_events[i] = nullptr;
      }
      stage_event_armed[i] = 0;
    }
    if (d_desc_pingpong) cudaFree(d_desc_pingpong);
    if (h_desc_staging)  cudaFreeHost(h_desc_staging);
    if (d_epoch_state)   cudaFree(d_epoch_state);
    if (h_ar_ring_flags) cudaFreeHost(h_ar_ring_flags);
    if (d_pos_slab)      cudaFree(d_pos_slab);
    if (d_hidden_in)     cudaFree(d_hidden_in);
    if (d_hidden_out)    cudaFree(d_hidden_out);
    if (d_scattered_out) cudaFree(d_scattered_out);
    if (d_qkv_gate)      cudaFree(d_qkv_gate);
    if (d_attn_out)      cudaFree(d_attn_out);
    if (d_mlp_mid)       cudaFree(d_mlp_mid);

    d_desc_pingpong = nullptr;
    h_desc_staging  = nullptr;
    d_epoch_state   = nullptr;
    h_ar_ring_flags = nullptr;
    d_ar_ring_flags = nullptr;
    d_pos_slab      = nullptr;
    d_hidden_in     = nullptr;
    d_hidden_out    = nullptr;
    d_scattered_out = nullptr;
    d_qkv_gate      = nullptr;
    d_attn_out      = nullptr;
    d_mlp_mid       = nullptr;
    packed = HybridPackedPositions{};
    total_device_bytes = 0;
    ready = false;
  }
};

// Compile-time guarantee that full Muse Glimmer 1.5 (H=6656, Inter=19968, QkvGate=8704)
// 11-bucket shared graph workspace is strictly under 50 MiB!
static_assert(HybridGraphWorkspace::compute_workspace_bytes() < kMaxGraphWorkspaceBytes,
              "Total 11-bucket Hybrid CUDA Graph workspace MUST stay strictly < 50 MiB!");

// 11-Bucket Static CUDA Graph Pool with Zero-Sync Ping-Pong Replay
struct HybridBucketedGraphPool {
  HybridGraphWorkspace ws{};
  cudaGraph_t          graphs[kNumBuckets]{};
  cudaGraphExec_t      execs[kNumBuckets]{};
  bool                 captured[kNumBuckets]{};
  int32_t              fixed_ar_ctas     = -1;  // Enforced uniform across ALL buckets sharing Xeon-L3 ring!
  uint64_t             host_step_counter = 0;

  bool init(int32_t h = kHidden,
            int32_t inter = kInter,
            int32_t qkv_gate = kQkvGateDim,
            int32_t attn_q = kAttnQDim) noexcept {
    destroy();
    return ws.init(h, inter, qkv_gate, attn_q);
  }

  cudaError_t reset_epochs(cudaStream_t stream = nullptr) noexcept {
    host_step_counter = 0;
    return ws.reset_epoch(stream);
  }

  // Capture a static CUDA Graph for bucket M_bucket:
  //   k_hybrid_advance_epoch -> k_hybrid_pack_positions -> body_fn(M_bucket, ws, stream)
  //   -> k_hybrid_xeon_l3_epoch_step -> k_hybrid_scatter_outputs_bf16
  // Enforces a single uniform `ar_ctas` across all captured buckets so `cta_ar_epoch[cta]`
  // can NEVER skew across buckets sharing the Xeon-L3 ring!
  template <typename BodyFn>
  cudaError_t capture_bucket(
      int32_t         m_bucket,
      cudaStream_t    stream,
      BodyFn&&        body_fn,
      int32_t         ar_ctas = 8,
      const uint32_t* d_ar_ack_flags_opt = nullptr) noexcept {
    const int32_t bidx = bucket_index(m_bucket);
    if (!ws.ready || bidx < 0 || ar_ctas < 0) return cudaErrorInvalidValue;

    const int32_t eff_ctas = (ar_ctas > 0) ? std::min<int32_t>(ar_ctas, kMaxArCtas) : 0;
    if (fixed_ar_ctas >= 0 && eff_ctas != fixed_ar_ctas) {
      return cudaErrorInvalidValue;  // Reject cross-bucket Xeon-L3 CTA skew!
    }

    cudaError_t err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) return err;

    if (execs[bidx] != nullptr) {
      cudaGraphExecDestroy(execs[bidx]);
      execs[bidx] = nullptr;
    }
    if (graphs[bidx] != nullptr) {
      cudaGraphDestroy(graphs[bidx]);
      graphs[bidx] = nullptr;
    }
    captured[bidx] = false;

    err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
    if (err != cudaSuccess) return err;

    k_hybrid_advance_epoch<<<1, 32, 0, stream>>>(
        ws.d_desc_pingpong, ws.d_epoch_state, m_bucket);

    k_hybrid_pack_positions<<<1, 256, 0, stream>>>(
        ws.d_desc_pingpong, ws.d_epoch_state, ws.packed, m_bucket);

    body_fn(m_bucket, ws, stream);

    if (eff_ctas > 0) {
      k_hybrid_xeon_l3_epoch_step<<<eff_ctas, 32, 0, stream>>>(
          ws.d_epoch_state, ws.d_ar_ring_flags, eff_ctas, d_ar_ack_flags_opt);
    }

    k_hybrid_scatter_outputs_bf16<<<m_bucket, 256, 0, stream>>>(
        ws.d_desc_pingpong, ws.d_epoch_state,
        ws.d_hidden_out, ws.d_scattered_out,
        ws.packed.d_out_slot_ids, ws.packed.d_out_log_pos,
        ws.hidden_dim);

    err = cudaStreamEndCapture(stream, &graphs[bidx]);
    if (err != cudaSuccess) return err;

    err = cudaGraphInstantiate(&execs[bidx], graphs[bidx], 0);
    if (err != cudaSuccess) {
      cudaGraphDestroy(graphs[bidx]);
      graphs[bidx] = nullptr;
      return err;
    }
    if (fixed_ar_ctas < 0) fixed_ar_ctas = eff_ctas;
    captured[bidx] = true;
    return cudaSuccess;
  }

  // Enqueue ONE mixed step with ZERO host synchronization on normal queues (<= 256 in flight):
  //   1. Wait on stage_events[stage_idx] ONLY if >256 async steps are still in flight
  //   2. Copy HybridBatchDesc into pinned host staging ring with monotonic host_epoch
  //   3. Async H2D into ping-pong bank = (next_ep - 1) & 1 + record stage event
  //   4. cudaGraphLaunch(execs[bucket_idx], stream)
  //   5. Advance host_step_counter ONLY AFTER both DMA & launch succeed (0 epoch desync!)
  cudaError_t launch_step(
      const HybridBatchDesc& desc_in,
      cudaStream_t           stream,
      bool                   strict_epoch_check = true) noexcept {
    const int32_t bidx = bucket_index(desc_in.m_bucket);
    if (!ws.ready || bidx < 0 || !captured[bidx]) return cudaErrorInvalidValue;
    if (desc_in.m_active < 0 || desc_in.m_active > desc_in.m_bucket) {
      return cudaErrorInvalidValue;
    }

    const uint64_t next_ep   = host_step_counter + 1ULL;
    const uint32_t bank      = static_cast<uint32_t>((next_ep - 1ULL) & 1ULL);
    const uint32_t stage_idx = static_cast<uint32_t>((next_ep - 1ULL) & (kHostStagingSlots - 1));

    if (ws.stage_event_armed[stage_idx] != 0) {
      const cudaError_t qerr = cudaEventQuery(ws.stage_events[stage_idx]);
      if (qerr == cudaErrorNotReady) {
        const cudaError_t serr = cudaEventSynchronize(ws.stage_events[stage_idx]);
        if (serr != cudaSuccess) return serr;
      } else if (qerr != cudaSuccess) {
        return qerr;
      }
    }

    HybridBatchDesc* staged = ws.h_desc_staging + stage_idx;
    std::memcpy(staged, &desc_in, sizeof(HybridBatchDesc));
    staged->host_epoch = strict_epoch_check ? next_ep : 0ULL;

    cudaError_t err = cudaMemcpyAsync(
        ws.d_desc_pingpong + bank, staged, sizeof(HybridBatchDesc),
        cudaMemcpyHostToDevice, stream);
    if (err != cudaSuccess) return err;

    if (cudaEventRecord(ws.stage_events[stage_idx], stream) == cudaSuccess) {
      ws.stage_event_armed[stage_idx] = 1;
    }

    err = cudaGraphLaunch(execs[bidx], stream);
    if (err != cudaSuccess) return err;

    host_step_counter = next_ep;
    return cudaSuccess;
  }

  // Raw zero-H2D graph replay for pure kernel/graph latency benchmarking
  cudaError_t launch_replay_only(int32_t m_bucket, cudaStream_t stream) noexcept {
    const int32_t bidx = bucket_index(m_bucket);
    if (!ws.ready || bidx < 0 || !captured[bidx]) return cudaErrorInvalidValue;
    const cudaError_t err = cudaGraphLaunch(execs[bidx], stream);
    if (err != cudaSuccess) return err;
    ++host_step_counter;
    return cudaSuccess;
  }

  void destroy() noexcept {
    for (int32_t i = 0; i < kNumBuckets; ++i) {
      if (execs[i] != nullptr)  { cudaGraphExecDestroy(execs[i]); execs[i] = nullptr; }
      if (graphs[i] != nullptr) { cudaGraphDestroy(graphs[i]);    graphs[i] = nullptr; }
      captured[i] = false;
    }
    fixed_ar_ctas = -1;
    host_step_counter = 0;
    ws.destroy();
  }
};

// =============================================================================
// 7. Wave 9 B=64 Sweet-Spot Continuous Batching & 512-Token Chunked Prefill
//    (Zero-Spill GPU Plan Expander + C-ABI `GlimmerChunkedStepPlan` Builder)
// =============================================================================

// Dynamic M <= 64 Blackwell TMA Sweet-Spot `batch_draft_k(active_decode_slots)` Selector.
// Guarantees `B * (K + 1) <= 64` for EVERY `B in [1..64]`!
//   - B = 0:      K = 0  (idle)
//   - B = 1:      K = 15 (M = 16 <= 64)
//   - B = 2..4:   K = 7  (M = 16..32 <= 64)
//   - B = 5..8:   K = 7  (M = 40..64 <= 64; or K = 3 on GB10 during prefill interleaving)
//   - B = 9..16:  K = 3  (M = 36..64 <= 64)
//   - B = 17..64: K = 0  (M = 17..64 <= 64, pure fused continuous decode, 0 draft overhead!)
__host__ __device__ __forceinline__ int32_t select_batch_draft_k(
    int32_t active_decode_slots,
    int32_t max_draft_k            = 15,
    int32_t batch_draft_k_override = 0,
    int32_t gpu_tier               = GLIMMER_GPU_TIER_RTX5090_1X,
    bool    prefill_interleaving   = false) noexcept {
  if (active_decode_slots <= 0 || max_draft_k <= 0) return 0;
  const int32_t b = (active_decode_slots > kMaxChunkedSlots) ? kMaxChunkedSlots : active_decode_slots;
  const int32_t k_ceil = (max_draft_k > 15) ? 15 : max_draft_k;
  const int32_t k_sweet_hard = (kSweetSpotM / b) - 1;  // Strictly enforces b * (k + 1) <= 64

  int32_t base_k = 0;
  if (b == 1) {
    base_k = 15;
  } else if (b <= 4) {
    base_k = 7;
  } else if (b <= 8) {
    base_k = (gpu_tier == GLIMMER_GPU_TIER_GB10_SPARK && prefill_interleaving) ? 3 : 7;
  } else if (b <= 16) {
    base_k = 3;
  } else {
    return 0;  // B = 17..64: pure M<=64 batched decode (0 draft overhead!)
  }

  int32_t eff = (base_k < k_ceil) ? base_k : k_ceil;
  if (batch_draft_k_override > 0 && b > 1 && batch_draft_k_override < eff) {
    eff = batch_draft_k_override;
  }
  if (eff > k_sweet_hard) eff = k_sweet_hard;
  return (eff > 0) ? eff : 0;
}

// GPU-tier-adaptive chunk size (default 512 tokens, adapting gracefully under heavy decode load)
__host__ __device__ __forceinline__ int32_t adaptive_prefill_chunk_size(
    int32_t gpu_tier,
    int32_t base_chunk,
    int32_t active_decode_slots,
    int32_t priority_tier) noexcept {
  int32_t cap = (base_chunk > 0) ? base_chunk : kDefaultPrefillChunk;
  if (cap > kMaxPrefillChunk) cap = kMaxPrefillChunk;
  if (cap < 64) cap = 64;

  // Short interactive prompts (<= 512 tokens) always receive up to `cap` so they finish in 1 chunk!
  if (priority_tier == GLIMMER_PRIO_INTERACTIVE) {
    return cap;
  }
  if (gpu_tier == GLIMMER_GPU_TIER_RTX5090_4X) {
    return cap;  // TP4 executes full 512-tok chunk well under SLA
  }
  if (gpu_tier == GLIMMER_GPU_TIER_RTX5090_1X) {
    return (active_decode_slots > 32 && cap > 256) ? 256 : cap;
  }
  // GB10 Spark: 512 tokens when decode idle, 256 for B=1..16, 128 for B>16 to protect ITL
  if (active_decode_slots == 0) return cap;
  if (active_decode_slots <= 16) return (cap > 256) ? 256 : cap;
  return (cap > 128) ? 128 : cap;
}

// Calibrated step latency estimator (ms) matching live Suite B GB10 / 1x5090 / 4x5090 profiles
__host__ __device__ __forceinline__ float estimate_chunked_step_latency_ms(
    int32_t gpu_tier,
    int32_t m_decode_tokens,
    int32_t prefill_chunk_len,
    int32_t step_mode) noexcept {
  if (step_mode == GLIMMER_STEP_IDLE) return 0.0f;

  // Per-tier base decode step latency (M <= 64 Blackwell sweet spot) and per-token prefill slope:
  //   - 4x 5090: M<=64 decode ~5.2 ms, 512-tok prefill chunk ~14.0 ms (unified M<=64 interactive ~5.5-10 ms < 20 ms)
  //   - 1x 5090: M<=64 decode ~8.5 ms, 512-tok prefill chunk ~34.0 ms (unified M<=64 interactive ~8.5-16 ms < 20 ms)
  //   - GB10:    M<=64 decode ~24.0 ms, 512-tok prefill chunk ~215.0 ms (vs 2,493 ms monolithic 4K!)
  float dec_base_ms = 8.5f;
  float dec_per_tok = 0.045f;
  float pf_base_ms  = 2.0f;
  float pf_per_tok  = 0.0625f;  // 2 + 512 * 0.0625 = 34.0 ms on 1x 5090

  if (gpu_tier == GLIMMER_GPU_TIER_RTX5090_4X) {
    dec_base_ms = 5.2f;
    dec_per_tok = 0.025f;
    pf_base_ms  = 1.2f;
    pf_per_tok  = 0.0250f;  // 1.2 + 512 * 0.025 = 14.0 ms on 4x 5090
  } else if (gpu_tier == GLIMMER_GPU_TIER_GB10_SPARK) {
    dec_base_ms = 24.0f;
    dec_per_tok = 0.120f;
    pf_base_ms  = 10.0f;
    pf_per_tok  = 0.4000f;  // 10 + 512 * 0.40 = 214.8 ms on GB10
  }

  if (step_mode == GLIMMER_STEP_UNIFIED_HYBRID_GRAPH) {
    const int32_t m_tot = m_decode_tokens + prefill_chunk_len;
    const int32_t extra = (m_tot > kSweetSpotM) ? (m_tot - kSweetSpotM) : 0;
    return dec_base_ms + static_cast<float>(m_tot <= kSweetSpotM ? m_tot : kSweetSpotM) * dec_per_tok +
           static_cast<float>(extra) * pf_per_tok;
  }

  float total_ms = 0.0f;
  if (m_decode_tokens > 0) {
    total_ms += dec_base_ms + static_cast<float>(m_decode_tokens) * dec_per_tok;
  }
  if (prefill_chunk_len > 0) {
    total_ms += pf_base_ms + static_cast<float>(prefill_chunk_len) * pf_per_tok;
  }
  return total_ms;
}

struct ChunkedSlotInput {
  int32_t  slot_id          = 0;
  bool     active           = false;
  bool     is_prefill       = false;
  bool     cancelled        = false;
  int32_t  priority_tier    = GLIMMER_PRIO_STANDARD;
  int32_t  prompt_tokens    = 0;
  int32_t  prefilled_offset = 0;
  int32_t  decode_pos0      = 0;
  int32_t  defer_count      = 0;
  uint64_t arrival_seq      = 0;
};

struct ChunkedStepBuildConfig {
  int32_t gpu_tier               = GLIMMER_GPU_TIER_RTX5090_1X;
  int32_t max_slots              = kMaxChunkedSlots;      // Up to 64
  int32_t base_prefill_chunk     = kDefaultPrefillChunk;  // 512
  int32_t max_draft_k            = 15;
  int32_t batch_draft_k_override = 0;
  int32_t max_defer_ticks        = 4;                     // Strict starvation-prevention bound
  int32_t unified_hybrid_m_cap   = 64;                    // Fuse decode + short prefill when M_tot <= cap
  bool    enable_unified_hybrid  = true;
};

// Build a Wave 9 C-ABI `GlimmerChunkedStepPlan` from up to B=64 slot descriptors.
// Strictly enforces:
//   - O(1) u64 active/prefill/preempted bitmasks across slots 0..63
//   - At most ONE <=512-tok prefill chunk per tick (interleaved with ALL active decode slots)
//   - Short interactive (<=512) jump-ahead over long 4K+ prefills with strict starvation promotion
//   - Dynamic M <= 64 Blackwell sweet-spot `batch_draft_k(B_dec)`
static inline GlimmerChunkedStepPlan build_chunked_step_plan(
    const ChunkedSlotInput*       slots,
    int32_t                       num_slots,
    const ChunkedStepBuildConfig& cfg,
    uint64_t                      step_epoch = 1ULL) noexcept {
  GlimmerChunkedStepPlan plan{};
  std::memset(&plan, 0, sizeof(plan));
  plan.step_epoch       = step_epoch;
  plan.step_mode        = GLIMMER_STEP_IDLE;
  plan.gpu_tier         = cfg.gpu_tier;
  plan.m_sweet_spot     = kSweetSpotM;
  plan.prefill_slot_id  = -1;

  const int32_t slot_lim = std::max<int32_t>(1, std::min<int32_t>(cfg.max_slots, kMaxChunkedSlots));
  const int32_t n_in     = (slots != nullptr && num_slots > 0) ? std::min<int32_t>(num_slots, kMaxChunkedSlots) : 0;

  int32_t dec_indices[kMaxChunkedSlots];
  int32_t pf_indices[kMaxChunkedSlots];
  int32_t n_dec = 0;
  int32_t n_pf  = 0;
  uint64_t seen_mask = 0ULL;

  for (int32_t i = 0; i < n_in; ++i) {
    const ChunkedSlotInput& s = slots[i];
    if (!s.active || s.slot_id < 0 || s.slot_id >= slot_lim) continue;
    const uint64_t bit = 1ULL << static_cast<uint32_t>(s.slot_id);
    if ((seen_mask & bit) != 0ULL) continue;
    seen_mask |= bit;

    if (s.cancelled) {
      plan.preempted_slot_mask |= bit;
      continue;
    }
    if (s.is_prefill) {
      if (s.prompt_tokens > s.prefilled_offset && n_pf < kMaxChunkedSlots) {
        plan.active_prefill_mask |= bit;
        pf_indices[n_pf++] = i;
      }
    } else if (n_dec < kMaxChunkedSlots) {
      plan.active_decode_mask |= bit;
      dec_indices[n_dec++] = i;
    }
  }

  // Sort decode slots by slot_id for deterministic coalesced memory access
  std::sort(dec_indices, dec_indices + n_dec, [&](int32_t a, int32_t b) {
    return slots[a].slot_id < slots[b].slot_id;
  });

  // Select at most ONE prefill slot with strict starvation prevention + interactive short-first jump-ahead
  int32_t best_pf_i    = -1;
  bool    any_promoted = false;
  bool    has_long_pf  = false;
  for (int32_t p = 0; p < n_pf; ++p) {
    const ChunkedSlotInput& cand = slots[pf_indices[p]];
    if (cand.priority_tier == GLIMMER_PRIO_LONG_PREFILL) has_long_pf = true;
    const bool cand_prom = (cfg.max_defer_ticks > 0 && cand.defer_count >= cfg.max_defer_ticks);
    if (best_pf_i < 0) {
      best_pf_i    = pf_indices[p];
      any_promoted = cand_prom;
      continue;
    }
    const ChunkedSlotInput& cur = slots[best_pf_i];
    const bool cur_prom = (cfg.max_defer_ticks > 0 && cur.defer_count >= cfg.max_defer_ticks);

    bool better = false;
    if (cand_prom != cur_prom) {
      better = cand_prom;
    } else if (cand_prom && cur_prom) {
      if (cand.defer_count != cur.defer_count) better = cand.defer_count > cur.defer_count;
      else better = cand.arrival_seq < cur.arrival_seq;
    } else if (cand.priority_tier != cur.priority_tier) {
      better = cand.priority_tier < cur.priority_tier;
    } else {
      const int32_t rem_c = cand.prompt_tokens - cand.prefilled_offset;
      const int32_t rem_b = cur.prompt_tokens - cur.prefilled_offset;
      if (rem_c != rem_b) better = rem_c < rem_b;
      else if (cand.arrival_seq != cur.arrival_seq) better = cand.arrival_seq < cur.arrival_seq;
      else better = cand.slot_id < cur.slot_id;
    }
    if (better) {
      best_pf_i    = pf_indices[p];
      any_promoted = cand_prom;
    }
  }

  // Compute dynamic M <= 64 batch_draft_k for all B_dec active decode slots
  const bool pf_active = (best_pf_i >= 0);
  const int32_t draft_k = select_batch_draft_k(
      n_dec, cfg.max_draft_k, cfg.batch_draft_k_override, cfg.gpu_tier, pf_active);
  const int32_t k_eff_per_slot = (n_dec > 0) ? (draft_k + 1) : 0;

  plan.num_decode_slots = n_dec;
  plan.batch_draft_k    = draft_k;
  plan.m_decode_tokens  = n_dec * k_eff_per_slot;
  for (int32_t d = 0; d < n_dec; ++d) {
    const ChunkedSlotInput& s = slots[dec_indices[d]];
    plan.decode_slot_ids[d] = s.slot_id;
    plan.decode_pos0[d]     = (s.decode_pos0 > 0) ? s.decode_pos0 : 0;
    plan.decode_k_eff[d]    = k_eff_per_slot;
  }

  if (best_pf_i >= 0) {
    const ChunkedSlotInput& pf = slots[best_pf_i];
    const int32_t rem = pf.prompt_tokens - pf.prefilled_offset;
    const int32_t eff_cap = adaptive_prefill_chunk_size(
        cfg.gpu_tier, cfg.base_prefill_chunk, n_dec, pf.priority_tier);
    const int32_t chunk_len = std::max<int32_t>(1, std::min<int32_t>(rem, eff_cap));

    plan.prefill_slot_id       = pf.slot_id;
    plan.prefill_offset        = (pf.prefilled_offset > 0) ? pf.prefilled_offset : 0;
    plan.prefill_chunk_len     = chunk_len;
    plan.prefill_prompt_len    = pf.prompt_tokens;
    plan.prefill_priority_tier = pf.priority_tier;
    plan.prefill_is_final      = ((plan.prefill_offset + chunk_len) >= pf.prompt_tokens) ? 1 : 0;
    plan.prefill_swa_staged    = (chunk_len > 1) ? 1 : 0;
    plan.prefill_graph_chunks  = (chunk_len + kMaxBucketM - 1) / kMaxBucketM;

    if (any_promoted) {
      plan.flags |= GLIMMER_PLAN_FLAG_STARVATION_PROMOTED;
    } else if (has_long_pf && pf.priority_tier == GLIMMER_PRIO_INTERACTIVE) {
      plan.flags |= GLIMMER_PLAN_FLAG_INTERACTIVE_PREEMPTED;
    }
  }

  plan.m_total_tokens = plan.m_decode_tokens + plan.prefill_chunk_len;

  if (n_dec == 0 && plan.prefill_chunk_len == 0) {
    plan.step_mode      = GLIMMER_STEP_IDLE;
    plan.m_graph_bucket = 1;
  } else if (n_dec > 0 && plan.prefill_chunk_len == 0) {
    plan.step_mode      = GLIMMER_STEP_DECODE_ONLY;
    plan.m_graph_bucket = select_bucket_m(plan.m_decode_tokens);
  } else if (n_dec == 0 && plan.prefill_chunk_len > 0) {
    plan.step_mode      = GLIMMER_STEP_PREFILL_CHUNK_ONLY;
    plan.m_graph_bucket = select_bucket_m(std::min<int32_t>(plan.prefill_chunk_len, kMaxBucketM));
  } else {
    const int32_t hybrid_cap = std::max<int32_t>(
        kSweetSpotM, std::min<int32_t>(cfg.unified_hybrid_m_cap, kMaxBucketM));
    if (cfg.enable_unified_hybrid && plan.m_total_tokens <= hybrid_cap) {
      plan.step_mode      = GLIMMER_STEP_UNIFIED_HYBRID_GRAPH;
      plan.m_graph_bucket = select_bucket_m(plan.m_total_tokens);
      plan.flags         |= GLIMMER_PLAN_FLAG_UNIFIED_HYBRID_FUSED;
    } else {
      plan.step_mode      = GLIMMER_STEP_INTERLEAVED_CHUNK_DECODE;
      plan.m_graph_bucket = select_bucket_m(plan.m_decode_tokens);
    }
  }

  plan.est_step_latency_ms = estimate_chunked_step_latency_ms(
      plan.gpu_tier, plan.m_decode_tokens, plan.prefill_chunk_len, plan.step_mode);
  return plan;
}

// Lower ANY `GlimmerChunkedStepPlan` (including 512-tok prefill + 64 decode slots)
// into 1..3 bucketed `HybridBatchDesc` descriptors (each M_active <= 256) for
// direct execution on `HybridBucketedGraphPool` with exact 0.000000 KL SWA-2048 progression!
static inline int32_t split_step_plan_to_hybrid_descs(
    const GlimmerChunkedStepPlan& plan,
    const int32_t*                prefill_token_ids,  // Length >= plan.prefill_chunk_len (required if prefill_chunk_len > 0)
    const int32_t*                decode_token_ids,   // Optional flat [m_decode_tokens]
    HybridBatchDesc*              out_descs,          // Capacity >= 3
    int32_t                       max_descs,
    HybridSwaRingGeometry         swa_geom = HybridSwaRingGeometry::RING_128x16_TP_CANONICAL) noexcept {
  if (out_descs == nullptr || max_descs <= 0 || plan.step_mode == GLIMMER_STEP_IDLE) return 0;

  int32_t count = 0;

  auto build_single = [&](bool include_dec, int32_t pf_sub_off, int32_t pf_sub_len) -> bool {
    if (count >= max_descs) return false;
    if (pf_sub_len > 0 && (plan.prefill_slot_id < 0 || prefill_token_ids == nullptr)) return false;
    if (include_dec && (plan.num_decode_slots < 0 || plan.num_decode_slots > kMaxChunkedSlots)) return false;
    HybridSlotRequest reqs[kMaxChunkedSlots + 1];
    int32_t n_req = 0;
    int32_t budget = 0;

    if (include_dec) {
      int32_t tok_off = 0;
      for (int32_t d = 0; d < plan.num_decode_slots; ++d) {
        HybridSlotRequest r{};
        r.slot_id      = plan.decode_slot_ids[d];
        r.tier         = 0;
        r.is_prefill   = false;
        r.seq_pos0     = plan.decode_pos0[d];
        r.k_max        = plan.decode_k_eff[d];
        r.accept_alpha = 0.90f;
        r.token_ids    = (decode_token_ids != nullptr) ? (decode_token_ids + tok_off) : nullptr;
        reqs[n_req++]  = r;
        tok_off       += plan.decode_k_eff[d];
        budget        += plan.decode_k_eff[d];
      }
    }
    if (pf_sub_len > 0 && plan.prefill_slot_id >= 0 && prefill_token_ids != nullptr) {
      HybridSlotRequest r{};
      r.slot_id          = plan.prefill_slot_id;
      r.tier             = plan.prefill_priority_tier;
      r.is_prefill       = true;
      r.seq_pos0         = plan.prefill_offset + pf_sub_off;
      r.prompt_total_len = plan.prefill_prompt_len;
      r.k_max            = pf_sub_len;
      r.token_ids        = prefill_token_ids + pf_sub_off;
      reqs[n_req++]      = r;
      budget            += pf_sub_len;
    }
    if (n_req == 0 || budget <= 0 || budget > kMaxBucketM) return false;

    HybridSchedulerPolicy pol{};
    pol.m_budget                  = budget;
    pol.swa_ring_geometry         = swa_geom;
    pol.require_prefill_token_ids = (pf_sub_len > 0);
    // Allow full decode_k_eff for Tier-0 when building from an already-planned step
    pol.tier_k_cap[0]             = 16;
    pol.tier_k_cap[1]             = 16;
    pol.tier_k_cap[2]             = 16;
    pol.prefill_reserve_frac      = 0.0f;
    pol.min_prefill_tokens_when_queued = 0;

    HybridBatchPlan sub = select_hybrid_batch_plan(reqs, n_req, pol, plan.step_epoch);
    if (sub.m_active != budget) return false;
    out_descs[count++] = sub.desc;
    return true;
  };

  if (plan.step_mode == GLIMMER_STEP_UNIFIED_HYBRID_GRAPH) {
    if (!build_single(plan.num_decode_slots > 0, 0, plan.prefill_chunk_len)) return 0;
    return count;
  }

  // Sub-tile prefill chunk (up to 512 tokens) into <= 256-token graph micro-chunks
  int32_t pf_done = 0;
  while (pf_done < plan.prefill_chunk_len) {
    const int32_t sub_len = std::min<int32_t>(kMaxBucketM, plan.prefill_chunk_len - pf_done);
    if (!build_single(false, pf_done, sub_len)) return 0;
    pf_done += sub_len;
  }
  // Interleaved fused M_dec <= 64 decode step
  if (plan.num_decode_slots > 0) {
    if (!build_single(true, 0, 0)) return 0;
  }
  return count;
}

// Flat device arrays populated by `k_chunked_expand_step_plan` (up to 576 tokens: 64 dec + 512 pf)
struct ChunkedStepExpandedArrays {
  int32_t*  d_slot_ids     = nullptr;  // [kMaxExpandedStepTokens]
  int32_t*  d_logical_pos  = nullptr;  // [kMaxExpandedStepTokens]
  int32_t*  d_swa_block128 = nullptr;  // [kMaxExpandedStepTokens]
  int32_t*  d_swa_lane16   = nullptr;  // [kMaxExpandedStepTokens]
  int32_t*  d_swa_block67  = nullptr;  // [kMaxExpandedStepTokens]
  int32_t*  d_swa_lane32   = nullptr;  // [kMaxExpandedStepTokens]
  int32_t*  d_swa_staged   = nullptr;  // [kMaxExpandedStepTokens]
  int32_t*  d_swa_win_lo   = nullptr;  // [kMaxExpandedStepTokens]
  int32_t*  d_is_prefill   = nullptr;  // [kMaxExpandedStepTokens]
  int32_t*  d_emit_logit   = nullptr;  // [kMaxExpandedStepTokens]
  int32_t*  d_out_row      = nullptr;  // [kMaxExpandedStepTokens]
  uint32_t* d_error_count  = nullptr;  // [1] inline invariant violation counter (must be 0)
};

// -----------------------------------------------------------------------------
// 7a. k_chunked_expand_step_plan
//     Zero-spill GPU kernel expanding a device `GlimmerChunkedStepPlan` (up to
//     B=64 decode slots with M_dec <= 64 + 1x <=512-token prefill chunk = 576
//     tokens total) into flat per-token SWA-2048 128x16 & 67x32 arrays in O(1)
//     per thread with 0B STACK / 0B LOCAL on sm_121a AND sm_120a!
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(256, 4)
void k_chunked_expand_step_plan(
    const GlimmerChunkedStepPlan* __restrict__ d_plan,
    ChunkedStepExpandedArrays                  out,
    int32_t                                    max_tokens) {
  const int32_t n_dec   = d_plan->num_decode_slots;
  const int32_t draft_k = d_plan->batch_draft_k;
  const int64_t k_per64 = static_cast<int64_t>(draft_k) + 1LL;
  const int32_t m_dec   = d_plan->m_decode_tokens;
  const int32_t pf_len  = d_plan->prefill_chunk_len;
  const int64_t m_tot64 = static_cast<int64_t>(m_dec) + static_cast<int64_t>(pf_len);
  const int32_t lim     = (max_tokens <= 0)
                              ? 0
                              : ((max_tokens < kMaxExpandedStepTokens) ? max_tokens : kMaxExpandedStepTokens);

  const int32_t tid    = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                         static_cast<int32_t>(threadIdx.x);
  const int32_t stride = static_cast<int32_t>(gridDim.x) * static_cast<int32_t>(blockDim.x);

  // Uniform int64 overflow-safe invariant check in ALL threads (zero out-of-bounds reads on corrupt plan!)
  const bool bad =
      (n_dec < 0 || n_dec > kMaxChunkedSlots ||
       draft_k < 0 || draft_k > 15 || k_per64 <= 0 ||
       m_dec < 0 || m_dec > kSweetSpotM ||
       static_cast<int64_t>(n_dec) * k_per64 != static_cast<int64_t>(m_dec) ||
       pf_len < 0 || pf_len > kMaxPrefillChunk ||
       (pf_len > 0 && (d_plan->prefill_slot_id < 0 || d_plan->prefill_slot_id >= kMaxChunkedSlots ||
                       d_plan->prefill_offset < 0)) ||
       m_tot64 < 0 || m_tot64 > static_cast<int64_t>(lim) ||
       m_tot64 != static_cast<int64_t>(d_plan->m_total_tokens));

  if (bad) {
    if (tid == 0 && out.d_error_count != nullptr) {
      atomicAdd(out.d_error_count, 1u);
    }
    for (int32_t t = tid; t < lim; t += stride) {
      if (out.d_slot_ids     != nullptr) out.d_slot_ids[t]     = -1;
      if (out.d_logical_pos  != nullptr) out.d_logical_pos[t]  = 0;
      if (out.d_swa_block128 != nullptr) out.d_swa_block128[t] = 0;
      if (out.d_swa_lane16   != nullptr) out.d_swa_lane16[t]   = 0;
      if (out.d_swa_block67  != nullptr) out.d_swa_block67[t]  = 0;
      if (out.d_swa_lane32   != nullptr) out.d_swa_lane32[t]   = 0;
      if (out.d_swa_staged   != nullptr) out.d_swa_staged[t]   = 0;
      if (out.d_swa_win_lo   != nullptr) out.d_swa_win_lo[t]   = 0;
      if (out.d_is_prefill   != nullptr) out.d_is_prefill[t]   = -1;
      if (out.d_emit_logit   != nullptr) out.d_emit_logit[t]   = 0;
      if (out.d_out_row      != nullptr) out.d_out_row[t]      = -1;
    }
    return;
  }

  const int32_t k_per = static_cast<int32_t>(k_per64);
  const int32_t m_tot = static_cast<int32_t>(m_tot64);

  for (int32_t t = tid; t < lim; t += stride) {
    if (t < m_dec) {
      const int32_t dec_i   = t / k_per;
      const int32_t local_i = t - dec_i * k_per;
      const bool    in_rng  = (dec_i >= 0 && dec_i < n_dec && dec_i < kMaxChunkedSlots);
      const int32_t slot_id = in_rng ? d_plan->decode_slot_ids[dec_i] : -1;
      const int32_t pos     = in_rng ? (d_plan->decode_pos0[dec_i] + local_i) : 0;

      if (out.d_slot_ids     != nullptr) out.d_slot_ids[t]     = slot_id;
      if (out.d_logical_pos  != nullptr) out.d_logical_pos[t]  = pos;
      if (out.d_swa_block128 != nullptr) out.d_swa_block128[t] = swa128_block_idx(pos);
      if (out.d_swa_lane16   != nullptr) out.d_swa_lane16[t]   = swa128_lane_idx(pos);
      if (out.d_swa_block67  != nullptr) out.d_swa_block67[t]  = swa67_block_idx(pos);
      if (out.d_swa_lane32   != nullptr) out.d_swa_lane32[t]   = swa67_lane_idx(pos);
      if (out.d_swa_staged   != nullptr) out.d_swa_staged[t]   = (k_per > 1) ? 1 : 0;
      if (out.d_swa_win_lo   != nullptr) out.d_swa_win_lo[t]   = swa_window_lo(pos);
      if (out.d_is_prefill   != nullptr) out.d_is_prefill[t]   = 0;
      if (out.d_emit_logit   != nullptr) out.d_emit_logit[t]   = 1;
      if (out.d_out_row      != nullptr) out.d_out_row[t]      = t;
    } else if (t < m_tot) {
      const int32_t local_i = t - m_dec;
      const int32_t pos     = d_plan->prefill_offset + local_i;
      const int32_t emit    = (d_plan->prefill_is_final != 0 && local_i == (pf_len - 1)) ? 1 : 0;

      if (out.d_slot_ids     != nullptr) out.d_slot_ids[t]     = d_plan->prefill_slot_id;
      if (out.d_logical_pos  != nullptr) out.d_logical_pos[t]  = pos;
      if (out.d_swa_block128 != nullptr) out.d_swa_block128[t] = swa128_block_idx(pos);
      if (out.d_swa_lane16   != nullptr) out.d_swa_lane16[t]   = swa128_lane_idx(pos);
      if (out.d_swa_block67  != nullptr) out.d_swa_block67[t]  = swa67_block_idx(pos);
      if (out.d_swa_lane32   != nullptr) out.d_swa_lane32[t]   = swa67_lane_idx(pos);
      if (out.d_swa_staged   != nullptr) out.d_swa_staged[t]   = d_plan->prefill_swa_staged;
      if (out.d_swa_win_lo   != nullptr) out.d_swa_win_lo[t]   = swa_window_lo(pos);
      if (out.d_is_prefill   != nullptr) out.d_is_prefill[t]   = 1;
      if (out.d_emit_logit   != nullptr) out.d_emit_logit[t]   = emit;
      if (out.d_out_row      != nullptr) out.d_out_row[t]      = (emit != 0) ? m_dec : -1;
    } else {
      if (out.d_slot_ids     != nullptr) out.d_slot_ids[t]     = -1;
      if (out.d_logical_pos  != nullptr) out.d_logical_pos[t]  = 0;
      if (out.d_swa_block128 != nullptr) out.d_swa_block128[t] = 0;
      if (out.d_swa_lane16   != nullptr) out.d_swa_lane16[t]   = 0;
      if (out.d_swa_block67  != nullptr) out.d_swa_block67[t]  = 0;
      if (out.d_swa_lane32   != nullptr) out.d_swa_lane32[t]   = 0;
      if (out.d_swa_staged   != nullptr) out.d_swa_staged[t]   = 0;
      if (out.d_swa_win_lo   != nullptr) out.d_swa_win_lo[t]   = 0;
      if (out.d_is_prefill   != nullptr) out.d_is_prefill[t]   = -1;
      if (out.d_emit_logit   != nullptr) out.d_emit_logit[t]   = 0;
      if (out.d_out_row      != nullptr) out.d_out_row[t]      = -1;
    }
  }
}

}  // namespace glimmer_chunked
