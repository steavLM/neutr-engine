#pragma once
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// strata_glimmer_qsa_4m.cuh
//
// Wave 5-QsaL3Nvme: 3-Level Hierarchical NoPE QSA (2M-4M Context) +
//                   Grace C2C Forced Orbital Block Union +
//                   NVMe O_DIRECT Cold VMM KV Slab Pager
//                   for Meta Muse Glimmer 1.5 (:8086 Superluminal ONLY)
//
// Strict :8085 Fail-Closed Isolation:
//   - kDefaultQsa4MThreshold = INT32_MAX (disabled unless explicitly opted-in
//     for :8086 Superluminal via Qsa4MConfig::superluminal_8086()).
//   - Distinct tier magic kQsa4MTierMagic = 0x4F524253u ("ORBS") and non-zero
//     uint64_t tier_commit_hash validated on config, C2C ring, and NVMe slabs.
//   - When disabled or below threshold, selector outputs d_sel_count = -1
//     (exact dense fallback) and never touches Orbital or NVMe artifacts.
//
// 3-Level Hierarchical NoPE Geometry (up to 4,194,304 tokens):
//   - 13 Global NoPE layers (52/4, il % 4 == 3), 2 KV heads, 32 Q heads (16:1 GQA), HD = 128
//   - L1 =   32 tokens/block       -> 131,072 blocks at 4M (strict uint32_t IDs)
//   - L2 =  256 tokens/block (8xL1) ->  16,384 blocks at 4M (min/max box + mean)
//   - L3 = 4096 tokens/SB   (16xL2) ->   1,024 SBs    at 4M (min/max box + mean)
//   - Single fused zero-spill PDL-compatible selector:
//       L3 (1024) -> top_l3 (64) -> L2 (1024) -> top_l2 (64) -> L1 (512)
//       -> Grace C2C Orbital forced-block union (ld.acquire.sys + un-foldable
//          PTX xor.b32 seqlock) -> sorted, deduplicated, clamped uint32_t output
//   - Tree-64 (uint64_t tree_mask[64]) & M=1..64 ragged decode batch compatible.
//
// NVMe O_DIRECT Cold VMM KV Slab Pager (GlimmerNvmeKvPager):
//   - 2 MiB KV slabs (kSlabBytes = 2 << 20), 4096B-aligned bounce buffer via
//     posix_memalign, 64B header in 4 KiB header page ("GQ4S", slot_id,
//     slab_idx, tier_magic, tier_hash, payload CRC32C + header CRC32C).
//   - Fail-closed on CRC/header/tier mismatch or short read (never corrupts GPU).
//   - LRU hot-slab tracking + plan_prefetch_for_sel_blks(sel_blks, n_sel).
//   - Graceful fallback to buffered pread/pwrite when filesystem rejects O_DIRECT.
// =============================================================================

#if defined(__CUDACC__)
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#define GLIMMER_QSA4M_HD __host__ __device__ __forceinline__
#else
#define GLIMMER_QSA4M_HD inline
#endif

#include "strata_env.h"
#include "strata_ir_coherence.cuh"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(__linux__) || defined(__unix__)
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/types.h>
#include <unistd.h>
#endif

namespace glimmer_qsa4m {

// =============================================================================
// 1. Architecture, Hierarchy & Fail-Closed Tier Isolation Constants
// =============================================================================

static constexpr int32_t  kQsa4MMaxCtx               = 4194304;  // 4M tokens
static constexpr int32_t  kQsa100MMaxCtx             = 100000000; // 100M tokens (narmer-orbital cold cap)
static constexpr int32_t  kQsa4ML1Tokens             = 32;
static constexpr int32_t  kQsa4ML1Shift              = 5;
static constexpr int32_t  kQsa4ML2GroupL1            = 8;        // 8 L1 = 256 tokens
static constexpr int32_t  kQsa4ML2GroupShift         = 3;
static constexpr int32_t  kQsa4ML2Tokens             = 256;
static constexpr int32_t  kQsa4ML2Shift              = 8;
static constexpr int32_t  kQsa4ML3GroupL2            = 16;       // 16 L2 = 4096 tokens
static constexpr int32_t  kQsa4ML3GroupShift         = 4;
static constexpr int32_t  kQsa4ML3Tokens             = 4096;
static constexpr int32_t  kQsa4ML3Shift              = 12;
static constexpr int32_t  kQsa4ML3GroupL1            = 128;      // 16 * 8 = 128 L1
static constexpr int32_t  kQsa4ML3L1Shift            = 7;

static constexpr int32_t  kQsa4MMaxL1Blks            = kQsa4MMaxCtx >> kQsa4ML1Shift;  // 131,072
static constexpr uint32_t kQsa100MMaxL1Blks          = static_cast<uint32_t>(kQsa100MMaxCtx) / static_cast<uint32_t>(kQsa4ML1Tokens); // 3,125,000 exact!
static_assert((static_cast<uint32_t>(kQsa100MMaxCtx) % static_cast<uint32_t>(kQsa4ML1Tokens)) == 0u,
              "kQsa100MMaxCtx must be an exact multiple of 32-tok L1 blocks");
static constexpr size_t   kGlimmer15Nvfp4BytesPerTok   = 3744u;    // 13L * 2H * 144 B/tok/head
static constexpr size_t   kGlimmer15Nvfp4BytesPerL1Blk = 119808u;  // 32 * 3,744 B = 117 KiB/L1 block
static constexpr int32_t  kQsa4MMaxL2Blks            = kQsa4MMaxCtx >> kQsa4ML2Shift;  //  16,384
static constexpr int32_t  kQsa4MMaxL3Blks            = kQsa4MMaxCtx >> kQsa4ML3Shift;  //   1,024

static constexpr int32_t  kQsa4MDefaultGlobalLayers  = 13;       // 52/4 (il % 4 == 3)
static constexpr int32_t  kQsa4MDefaultKvHeads       = 2;        // 16:1 GQA with 32 Q heads
static constexpr int32_t  kQsa4MDefaultQHeads        = 32;
static constexpr int32_t  kQsa4MDefaultHeadDim       = 128;      // glimmer_config.h:36-41
static constexpr int32_t  kQsa4MMaxSlots             = 64;
static constexpr int32_t  kQsa4MMaxTreeNodes         = 64;

// Strict :8085 Fail-Closed Defaults & :8086 Superluminal Tier Isolation Magic
static constexpr int32_t  kDefaultQsa4MThreshold     = INT32_MAX;     // OFF on :8085 Lossless!
static constexpr int32_t  kSuperluminalQsa4MThresh   = 65536;         // Explicit :8086 opt-in
static constexpr uint32_t kQsa4MTierMagic            = 0x4F524253u;   // "ORBS" (:8086 ONLY)
static constexpr uint32_t kNvmeSlabMagic             = 0x47513453u;   // "GQ4S"
static constexpr uint16_t kQsa4ML2MetaMagic          = 0x4C32u;       // "L2"
static constexpr uint16_t kQsa4ML3MetaMagic          = 0x4C33u;       // "L3"

// Selector Capacity Constants
static constexpr int32_t  kDefaultTopL3              = 64;
static constexpr int32_t  kDefaultTopL2              = 64;
static constexpr int32_t  kDefaultTopL1              = 512;
static constexpr int32_t  kDefaultSinkBlks           = 4;
static constexpr int32_t  kDefaultLocalBlks          = 64;
static constexpr int32_t  kMaxOrbitalForced          = 128;
static constexpr int32_t  kDefaultMaxTotalSel        = 768;

static constexpr int32_t  kMaxTopL3Cap               = 256;
static constexpr int32_t  kMaxTopL2Cap               = 256;
static constexpr int32_t  kMaxTopL1Cap               = 512;
static constexpr int32_t  kMaxUnionCap               = 1024;
static constexpr int32_t  kMaxQTileVecs              = 32;

// Scoring Modes
enum Qsa4MScoreMode : int32_t {
  kQsa4MScoreBoxUpper        = 0,  // Exact coordinate min/max bounding-box upper bound U_box
  kQsa4MScoreBoxPlusCentroid = 1,  // U_box + centroid_weight * <q, k_mean>
  kQsa4MScoreIrCenteredBox   = 2,  // Exact U_box + centroid_weight * <q, nu(c_{h,b} - mu_h)>
};

// Grace C2C Orbital Read Diagnostic Status
enum GlimmerOrbitalStatus : uint32_t {
  ORBITAL_STATUS_NONE          = 0u,  // d_orbital_ring == nullptr
  ORBITAL_STATUS_OK            = 1u,  // Validated seqlock + magic + hash + slot + checksum
  ORBITAL_STATUS_DISABLED      = 2u,  // :8085 / below threshold / QSA disabled
  ORBITAL_STATUS_TORN          = 3u,  // Busy odd seq_gen or torn seq_gen != seq_commit
  ORBITAL_STATUS_BAD_MAGIC     = 4u,  // tier_magic != 0x4F524253u
  ORBITAL_STATUS_BAD_HASH      = 5u,  // tier_commit_hash mismatch or zero
  ORBITAL_STATUS_SLOT_MISMATCH = 6u,  // slot_id mismatch
  ORBITAL_STATUS_BAD_COUNT     = 7u,  // count > 128
  ORBITAL_STATUS_BAD_CHECKSUM  = 8u,  // checksum_xor mismatch
};

// =============================================================================
// 2. Runtime Policy, Sequence Descriptors & Summary Data Structures
// =============================================================================

struct Qsa4MConfig {
  int32_t  max_ctx            = kQsa4MMaxCtx;            // Up to 4,194,304 tokens
  int32_t  qsa_threshold      = kDefaultQsa4MThreshold;  // INT32_MAX -> :8085 fail-closed OFF!
  int32_t  top_l3             = kDefaultTopL3;           // 64
  int32_t  top_l2             = kDefaultTopL2;           // 64
  int32_t  top_l1             = kDefaultTopL1;           // 512
  int32_t  sink_blks          = kDefaultSinkBlks;        // 4
  int32_t  local_blks         = kDefaultLocalBlks;       // 64
  int32_t  max_forced_orbital = kMaxOrbitalForced;       // 128
  int32_t  max_total_sel      = kDefaultMaxTotalSel;     // 768 (always <= out_cap)
  int32_t  num_global_layers  = kQsa4MDefaultGlobalLayers;  // 13
  int32_t  num_kv_heads       = kQsa4MDefaultKvHeads;       // 2
  int32_t  num_q_heads        = kQsa4MDefaultQHeads;        // 32 (16:1 GQA)
  int32_t  head_dim           = kQsa4MDefaultHeadDim;       // 128
  int32_t  score_mode         = kQsa4MScoreBoxUpper;
  float    centroid_weight    = 0.0f;
  int32_t  enable_ir_centered = 0;                       // STRATA_QSA_IR_BAND (default 0 = OFF)
  int32_t  enable_pr_topk     = 0;                       // STRATA_QSA_PR_TOPK (default 0 = OFF)
  float    pr_tau             = 1.0f;                    // STRATA_QSA_PR_TAU
  float    pr_gamma           = 1.5f;                    // STRATA_QSA_PR_GAMMA
  int32_t  pr_k_min           = 16;                      // STRATA_QSA_PR_KMIN
  int32_t  enable_ir_cut      = 0;                       // STRATA_QSA_IR_CUT (default 0 = OFF)
  int32_t  enable_qsa_4m      = 0;                       // 0 = fail-closed OFF (:8085 safe!)
  uint32_t tier_magic         = 0u;                      // Must be kQsa4MTierMagic for :8086
  uint64_t tier_commit_hash   = 0ULL;                    // Must be non-zero for :8086

  static constexpr Qsa4MConfig lossless_8085() noexcept {
    return Qsa4MConfig{};
  }

  static constexpr Qsa4MConfig superluminal_8086(
      uint64_t commit_hash,
      int32_t  threshold = kSuperluminalQsa4MThresh) noexcept {
    Qsa4MConfig c{};
    c.qsa_threshold    = threshold;
    c.enable_qsa_4m    = (commit_hash != 0ULL) ? 1 : 0;
    c.tier_magic       = (commit_hash != 0ULL) ? kQsa4MTierMagic : 0u;
    c.tier_commit_hash = commit_hash;
    return c;
  }

  GLIMMER_QSA4M_HD bool is_superluminal_armed() const noexcept {
    return (enable_qsa_4m != 0) &&
           (tier_magic == kQsa4MTierMagic) &&
           (tier_commit_hash != 0ULL) &&
           (qsa_threshold < INT32_MAX);
  }

  // Opt-in :8086 IR-band centered scoring, PR_* adaptive Top-K, and IR boundary cut parsing.
  // Strictly fail-closed no-op on :8085 (uses strata_env_* via strata_ir_coherence.cuh; 0 raw getenv!).
  inline void apply_coherence_env_8086() noexcept {
    if (!is_superluminal_armed()) return;
    const auto ir_cfg = strata::coherence::IrBandConfig::from_env(
        head_dim, /*rd=*/0, kQsa4ML1Tokens);
    if (ir_cfg.enabled) {
      enable_ir_centered = 1;
      score_mode         = kQsa4MScoreIrCenteredBox;
      centroid_weight    = ir_cfg.centroid_weight;
    }
    const auto pr_cfg = strata::coherence::PrTopKConfig::from_env(/*default_k_min=*/16);
    if (pr_cfg.enabled) {
      enable_pr_topk = 1;
      pr_tau         = pr_cfg.tau;
      pr_gamma       = pr_cfg.gamma;
      pr_k_min       = pr_cfg.k_min;
    }
    const auto cut_cfg = strata::coherence::IrBoundaryConfig::from_env();
    if (cut_cfg.enabled) {
      enable_ir_cut = 1;
    }
  }
};

// Ragged multi-slot / Tree-64 sequence descriptor (compatible with M=1..64)
struct alignas(16) Qsa4MSeqDesc {
  int32_t  slot_id;                              // Logical KV slot in [0, max_slots)
  int32_t  pos0;                                 // Starting KV position (overridden if d_pos0 != nullptr)
  int32_t  q_offset;                             // Row offset into packed Q [total_tokens, num_q_heads, HD]
  int32_t  q_len;                                // 1..64 tokens in this decode/verify step
  int32_t  has_tree_mask;                        // 0 = linear causal; 1 = Tree-64 mask active
  int32_t  reserved0;
  uint64_t active_tree_bits;                     // Optional bitmask of active tree rows (0 => derive from tree_mask)
  uint64_t tree_mask[kQsa4MMaxTreeNodes];        // Bit j of tree_mask[i] = 1 iff node i attends to node j
};
static_assert(sizeof(Qsa4MSeqDesc) == 544, "Qsa4MSeqDesc must be 544 bytes");

#if defined(__CUDACC__)
// Summary vector types parameterized by HD (default HD = 128 -> 256B key, 512B box)
template <int32_t HD = kQsa4MDefaultHeadDim>
struct alignas(64) GlimmerQsa4MKey {
  __half k[HD];
};

template <int32_t HD = kQsa4MDefaultHeadDim>
struct alignas(64) GlimmerQsa4MBox {
  __half k_min[HD];
  __half k_max[HD];
};

static_assert(sizeof(GlimmerQsa4MKey<128>) == 256,  "GlimmerQsa4MKey<128> must be 256B");
static_assert(sizeof(GlimmerQsa4MBox<128>) == 512,  "GlimmerQsa4MBox<128> must be 512B");
static_assert(sizeof(GlimmerQsa4MKey<256>) == 512,  "GlimmerQsa4MKey<256> must be 512B");
static_assert(sizeof(GlimmerQsa4MBox<256>) == 1024, "GlimmerQsa4MBox<256> must be 1024B");
#endif

// Compact 16B metadata for L2 and L3 blocks (1 coalesced uint4 load)
struct alignas(16) GlimmerQsa4MMeta {
  uint32_t valid_l1;         // Number of valid L1 blocks covered (L2: 1..8, L3: 1..128)
  uint16_t valid_children;   // Direct child count (L2: 1..8 L1s, L3: 1..16 L2s)
  uint16_t magic;            // kQsa4ML2MetaMagic or kQsa4ML3MetaMagic
  float    mean_abs_radius;  // Mean half-width 0.5 * (k_max - k_min) across HD
  uint32_t reserved;
};
static_assert(sizeof(GlimmerQsa4MMeta) == 16, "GlimmerQsa4MMeta must be 16B");

// Selector per-(seq, h_kv) telemetry output (64B aligned)
struct alignas(64) Qsa4MSelectMeta {
  int32_t  sel_count;           // Output count (-1 = dense fallback)
  int32_t  n_l1_blks;           // Total L1 blocks for this sequence
  int32_t  n_l3_scanned;        // L3 superblocks scored
  int32_t  n_l2_scanned;        // L2 blocks scored
  int32_t  n_l1_scanned;        // L1 blocks scored
  int32_t  n_orbital_raw;       // Count read from C2C ring before bounds filter
  int32_t  n_orbital_accepted;  // Valid in-bounds Orbital forced blocks unioned
  uint32_t orbital_status;      // GlimmerOrbitalStatus
  uint32_t orbital_seq_seen;    // Seqlock generation observed
  int32_t  used_dense_fallback; // 1 if :8085 / below threshold dense fallback
  int32_t  pr_k_eff;            // PR_* adaptive middle Top-K retained (0 when disabled)
  float    pr_support;          // Participation ratio PR_*(pi) (0.0f when disabled)
  uint32_t pad[4];
};
static_assert(sizeof(Qsa4MSelectMeta) == 64, "Qsa4MSelectMeta must be 64B");

// =============================================================================
// 3. Grace C2C Coherent Orbital Forced Block Ring (64B-Aligned, Pure C POD)
// =============================================================================

struct alignas(64) GlimmerOrbitalForcedBlocks {
  // Cache line 0 (bytes 0..63): Lock-free seqlock + tier isolation + integrity
  uint32_t seq_gen;           // [0]  Even non-zero = published; odd = CPU writer active (torn)
  uint32_t seq_commit;        // [4]  Must equal seq_gen after payload read
  uint32_t tier_magic;        // [8]  Must equal kQsa4MTierMagic (0x4F524253u, "ORBS")
  uint32_t count;             // [12] Number of valid L1 block IDs in blk_ids[0..count-1] (0..128)
  uint64_t tier_commit_hash;  // [16] 64-bit :8086 tier commit hash (non-zero, exact match)
  int32_t  slot_id;           // [24] Target KV slot ID (must match active slot)
  int32_t  query_pos;         // [28] Informational logical query pos (-1 = wildcard)
  uint32_t checksum_xor;      // [32] Position-mixed XOR integrity checksum over meta + blk_ids
  uint32_t flags;             // [36] Reserved flags
  uint32_t max_l1_blk_hint;   // [40] Optional n_l1_blks snapshot from Grace CPU
  uint32_t reserved[5];       // [44..63] Pad header to exact 64B cache line

  // Cache lines 1..8 (bytes 64..575): Up to 128 exact uint32_t L1 block IDs (512B)
  uint32_t blk_ids[kMaxOrbitalForced];
};
static_assert(sizeof(GlimmerOrbitalForcedBlocks) == 576,
              "GlimmerOrbitalForcedBlocks must be 576B (9 cache lines)");
static_assert(offsetof(GlimmerOrbitalForcedBlocks, blk_ids) == 64,
              "blk_ids must start at byte offset 64");

GLIMMER_QSA4M_HD uint32_t rotl32(uint32_t x, uint32_t r) noexcept {
  r &= 31u;
  return r ? ((x << r) | (x >> (32u - r))) : x;
}

GLIMMER_QSA4M_HD uint32_t compute_orbital_meta_xor(
    uint32_t        tier_magic,
    uint64_t        tier_commit_hash,
    int32_t         slot_id,
    uint32_t        count,
    int32_t         query_pos,
    uint32_t        flags,
    uint32_t        max_l1_blk_hint = 0u,
    const uint32_t* reserved        = nullptr) noexcept {
  const uint32_t h_lo = static_cast<uint32_t>(tier_commit_hash & 0xFFFFFFFFULL);
  const uint32_t h_hi = static_cast<uint32_t>(tier_commit_hash >> 32);
  uint32_t ck = 0x9E3779B9u;
  ck ^= tier_magic;
  ck ^= rotl32(h_lo, 7u) ^ rotl32(h_hi, 19u);
  ck ^= rotl32(static_cast<uint32_t>(slot_id), 11u) ^ (count * 0x85EBCA6Bu);
  ck ^= rotl32(static_cast<uint32_t>(query_pos), 17u) ^ rotl32(flags, 23u);
  ck ^= rotl32(max_l1_blk_hint, 29u);
  if (reserved != nullptr) {
#if defined(__CUDA_ARCH__)
    #pragma unroll
#endif
    for (int k = 0; k < 5; ++k) {
      ck ^= rotl32(reserved[k], static_cast<uint32_t>(k * 5 + 3));
    }
  }
  return ck;
}

// Non-permutation-invariant order-sensitive per-block mix (exact canonical wire formula shared with Zig)
GLIMMER_QSA4M_HD uint32_t orbital_blk_mix(uint32_t blk_id, uint32_t idx) noexcept {
  return rotl32(blk_id * 0x27D4EB2Du + (idx + 1u) * 0x165667B1u, (idx * 7u + 5u) & 31u);
}

GLIMMER_QSA4M_HD uint32_t compute_orbital_checksum_xor(
    const GlimmerOrbitalForcedBlocks& e) noexcept {
  const uint32_t n = (e.count > static_cast<uint32_t>(kMaxOrbitalForced))
                         ? static_cast<uint32_t>(kMaxOrbitalForced)
                         : e.count;
  uint32_t ck = compute_orbital_meta_xor(
      e.tier_magic, e.tier_commit_hash, e.slot_id, n,
      e.query_pos, e.flags, e.max_l1_blk_hint, e.reserved);
  for (uint32_t i = 0u; i < n; ++i) {
    ck ^= orbital_blk_mix(e.blk_ids[i], i);
  }
  return ck;
}

static inline void host_c2c_store_fence() noexcept {
#if defined(__aarch64__)
  asm volatile("dmb oshst" ::: "memory");
#else
  std::atomic_thread_fence(std::memory_order_release);
#endif
}

// Host (Grace ARM64) lock-free seqlock publisher for GlimmerOrbitalForcedBlocks.
// Bounded spin (100,000 iterations) so a dead odd-seq writer never causes an infinite hang;
// returns published even seq_gen (> 0) on success, or 0u on failure/timeout.
static inline uint32_t host_publish_orbital_forced(
    GlimmerOrbitalForcedBlocks* entry,
    int32_t                     slot_id,
    uint64_t                    tier_commit_hash,
    const uint32_t*             blk_ids,
    uint32_t                    count,
    int32_t                     query_pos       = -1,
    uint32_t                    max_l1_blk_hint = 0u,
    uint32_t                    flags           = 1u,
    uint32_t                    tier_magic      = kQsa4MTierMagic) noexcept {
  if (!entry) return 0u;
  const uint32_t clamped = (count > static_cast<uint32_t>(kMaxOrbitalForced))
                               ? static_cast<uint32_t>(kMaxOrbitalForced)
                               : count;

  // Step 1: Bounded lock-free CAS claim of even -> odd transition on seq_gen.
  // Serializes concurrent host writers without C++ data-race UB (GPU reader never spins).
  static constexpr uint32_t kMaxPublishSpins = 100000u;
  uint32_t cur   = __atomic_load_n(&entry->seq_gen, __ATOMIC_ACQUIRE);
  uint32_t odd   = 1u;
  uint32_t even  = 2u;
  uint32_t spins = 0u;
  for (;;) {
    if ((cur & 1u) != 0u) {
      if (++spins >= kMaxPublishSpins) return 0u;
#if defined(__aarch64__)
      asm volatile("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
      asm volatile("pause" ::: "memory");
#endif
      cur = __atomic_load_n(&entry->seq_gen, __ATOMIC_ACQUIRE);
      continue;
    }
    odd  = cur + 1u;
    even = cur + 2u;
    if (even == 0u) { odd = 1u; even = 2u; }
    if (__atomic_compare_exchange_n(
            &entry->seq_gen, &cur, odd, false,
            __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
      break;
    }
    if (++spins >= kMaxPublishSpins) return 0u;
  }
  host_c2c_store_fence();

  // Step 2: Populate header + zero reserved[0..4] + payload + zero tail blk_ids + order-sensitive checksum
  __atomic_store_n(&entry->tier_magic,       tier_magic,       __ATOMIC_RELAXED);
  __atomic_store_n(&entry->count,            clamped,          __ATOMIC_RELAXED);
  __atomic_store_n(&entry->tier_commit_hash, tier_commit_hash, __ATOMIC_RELAXED);
  __atomic_store_n(&entry->slot_id,          slot_id,          __ATOMIC_RELAXED);
  __atomic_store_n(&entry->query_pos,        query_pos,        __ATOMIC_RELAXED);
  __atomic_store_n(&entry->flags,            flags,            __ATOMIC_RELAXED);
  __atomic_store_n(&entry->max_l1_blk_hint,  max_l1_blk_hint,  __ATOMIC_RELAXED);
  for (int k = 0; k < 5; ++k) {
    __atomic_store_n(&entry->reserved[k], 0u, __ATOMIC_RELAXED);
  }

  const uint32_t zero_res[5] = {0u, 0u, 0u, 0u, 0u};
  uint32_t ck = compute_orbital_meta_xor(
      tier_magic, tier_commit_hash, slot_id, clamped, query_pos, flags,
      max_l1_blk_hint, zero_res);
  for (uint32_t i = 0u; i < clamped; ++i) {
    const uint32_t b = (blk_ids != nullptr) ? blk_ids[i] : 0xFFFFFFFFu;
    __atomic_store_n(&entry->blk_ids[i], b, __ATOMIC_RELAXED);
    ck ^= orbital_blk_mix(b, i);
  }
  // Zero trailing blk_ids[clamped..127] so prior block IDs never linger in C2C memory
  for (uint32_t i = clamped; i < static_cast<uint32_t>(kMaxOrbitalForced); ++i) {
    __atomic_store_n(&entry->blk_ids[i], 0u, __ATOMIC_RELAXED);
  }
  __atomic_store_n(&entry->checksum_xor, ck, __ATOMIC_RELAXED);

  // Step 3: Release-publish seq_commit, then seq_gen = even
  host_c2c_store_fence();
  __atomic_store_n(&entry->seq_commit, even, __ATOMIC_RELEASE);
  __atomic_store_n(&entry->seq_gen,    even, __ATOMIC_RELEASE);
  return even;
}

static inline void host_clear_orbital_forced(
    GlimmerOrbitalForcedBlocks* entry,
    int32_t                     slot_id,
    uint64_t                    tier_commit_hash) noexcept {
  (void)host_publish_orbital_forced(entry, slot_id, tier_commit_hash, nullptr, 0u, -1, 0u, 0u);
}

// =============================================================================
// 3b. Zero-Embedder Pre-RoPE IR Key Semantic Boundary Cuts (:8086 Opt-In)
//     Works over Glimmer's NoPE Global L1 keys (`rope_dim = 0`, all 128 dims
//     in M_IR) to export semantic L1 block cut positions for ORB1 / QSA chunking.
// =============================================================================

struct IrBoundaryCutResult {
  std::vector<uint32_t> cut_l1_blks;   // L1 block indices where semantic cuts fired
  int32_t               n_l1_scanned = 0;
  int32_t               n_cuts       = 0;
  bool                  enabled      = false;
};

// Apply streaming Welford z-score cut rule over precomputed sliding-window cosines
// `rho_seq[0..n_l1_blks-1]` (e.g., computed on GPU by `k_ir_key_window_cosine_fp16`).
inline IrBoundaryCutResult detect_ir_boundary_cuts_from_rho(
    const float*                               rho_seq,
    int32_t                                    n_l1_blks,
    const strata::coherence::IrBoundaryConfig& cfg) {
  IrBoundaryCutResult out{};
  out.enabled = cfg.enabled;
  if (!cfg.enabled || rho_seq == nullptr || n_l1_blks <= 0) return out;
  const int32_t w       = std::max<int32_t>(2, std::min<int32_t>(cfg.window_w, strata::coherence::kMaxIrBoundaryWin));
  const int32_t min_seg = std::max<int32_t>(4, cfg.min_seg);
  const int32_t max_seg = std::max<int32_t>(min_seg, cfg.max_seg);
  const int32_t cap     = 2 * w;
  int32_t seg_len = 0;
  int32_t n_obs   = 0;
  double  mu_rho  = 0.0;
  double  m2_rho  = 0.0;
  out.n_l1_scanned = n_l1_blks;
  for (int32_t t = 0; t < n_l1_blks; ++t) {
    ++seg_len;
    bool fire = false;
    if (t + 1 >= cap && std::isfinite(rho_seq[t])) {
      const double rho = std::max(-1.0, std::min(1.0, static_cast<double>(rho_seq[t])));
      const double sigma_prev = (n_obs >= 2)
          ? std::sqrt(std::max(0.0, m2_rho / static_cast<double>(n_obs - 1)))
          : 0.0;
      const double eff_sigma = std::max(sigma_prev, 1.0e-5);
      const double thresh = mu_rho - static_cast<double>(cfg.z_cut) * eff_sigma;
      if (seg_len >= max_seg) {
        fire = true;
      } else if (seg_len >= min_seg && n_obs >= 4 && rho < thresh) {
        fire = true;
      }
      ++n_obs;
      const double delta = rho - mu_rho;
      mu_rho += delta / static_cast<double>(n_obs);
      const double delta2 = rho - mu_rho;
      m2_rho += delta * delta2;
    } else if (seg_len >= max_seg) {
      fire = true;
    }
    if (fire) {
      out.cut_l1_blks.push_back(static_cast<uint32_t>(t));
      ++out.n_cuts;
      seg_len = 0;
    }
  }
  return out;
}

// Host streaming IR boundary cut detector over NoPE L1 keys [n_l1_blks, head_dim].
// Returns empty result immediately when `!cfg.enabled` (0-bit diff default OFF!).
inline IrBoundaryCutResult detect_ir_boundary_cuts_from_l1_f32(
    const float*                               l1_keys_f32,
    int32_t                                    n_l1_blks,
    int32_t                                    head_dim,
    const strata::coherence::IrBoundaryConfig& cfg) {
  IrBoundaryCutResult out{};
  out.enabled = cfg.enabled;
  if (!cfg.enabled || l1_keys_f32 == nullptr || n_l1_blks <= 0 || head_dim <= 0) return out;
  strata::coherence::IrBoundaryDetector det{};
  det.init(cfg, head_dim);
  out.n_l1_scanned = n_l1_blks;
  for (int32_t b = 0; b < n_l1_blks; ++b) {
    const auto dec = det.push(l1_keys_f32 + static_cast<size_t>(b) * static_cast<size_t>(head_dim));
    if (dec.cut) {
      out.cut_l1_blks.push_back(static_cast<uint32_t>(b));
      ++out.n_cuts;
    }
  }
  return out;
}

#if defined(__CUDACC__)

// RAII C2C coherent ring allocator (0 B GPU VRAM via cudaHostAllocMapped)
struct GlimmerOrbitalCoherentRing {
  GlimmerOrbitalForcedBlocks* h_ring  = nullptr;
  GlimmerOrbitalForcedBlocks* d_ring  = nullptr;
  int32_t                     n_slots = 0;

  cudaError_t init(int32_t max_slots = kQsa4MMaxSlots) noexcept {
    destroy();
    if (max_slots <= 0 || max_slots > kQsa4MMaxSlots) return cudaErrorInvalidValue;
    const size_t bytes = static_cast<size_t>(max_slots) * sizeof(GlimmerOrbitalForcedBlocks);
    cudaError_t ce = cudaHostAlloc(
        reinterpret_cast<void**>(&h_ring), bytes, cudaHostAllocMapped);
    if (ce != cudaSuccess) {
      h_ring = nullptr;
      return ce;
    }
    ce = cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_ring), h_ring, 0);
    if (ce != cudaSuccess) {
      destroy();
      return ce;
    }
    std::memset(h_ring, 0, bytes);
    n_slots = max_slots;
    return cudaSuccess;
  }

  void destroy() noexcept {
    if (h_ring) {
      (void)cudaFreeHost(h_ring);
      h_ring = nullptr;
      d_ring = nullptr;
    }
    n_slots = 0;
  }

  ~GlimmerOrbitalCoherentRing() { destroy(); }
  GlimmerOrbitalCoherentRing() = default;
  GlimmerOrbitalCoherentRing(const GlimmerOrbitalCoherentRing&) = delete;
  GlimmerOrbitalCoherentRing& operator=(const GlimmerOrbitalCoherentRing&) = delete;
};

// =============================================================================
// 4. Device PTX Primitives (C2C Coherent Seqlock + PDL + Bitonic Sort + Dedup)
// =============================================================================

namespace detail {

__device__ __forceinline__ void pdl_wait_prior() noexcept {
#if defined(GLIMMER_ENABLE_PDL) && GLIMMER_ENABLE_PDL && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_launch_dependents() noexcept {
#if defined(GLIMMER_ENABLE_PDL) && GLIMMER_ENABLE_PDL && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ uint32_t ld_acquire_sys_u32(const uint32_t* ptr) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  uint32_t val = 0u;
  asm volatile("ld.acquire.sys.global.b32 %0, [%1];"
               : "=r"(val)
               : "l"(ptr)
               : "memory");
  return val;
#else
  return *reinterpret_cast<const volatile uint32_t*>(ptr);
#endif
}

__device__ __forceinline__ uint32_t ld_relaxed_sys_u32(const uint32_t* ptr) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  uint32_t val = 0u;
  asm volatile("ld.relaxed.sys.global.b32 %0, [%1];"
               : "=r"(val)
               : "l"(ptr)
               : "memory");
  return val;
#else
  return *reinterpret_cast<const volatile uint32_t*>(ptr);
#endif
}

// Formal PTX ISA system-scope acquire-release fence:
// Orders all prior ld.relaxed.sys payload reads strictly before the trailing
// seq_gen / seq_commit re-check under the formal PTX memory consistency model.
__device__ __forceinline__ void fence_acq_rel_sys() noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("fence.acq_rel.sys;" ::: "memory");
#else
  __threadfence_system();
#endif
}

// Un-foldable PTX xor.b32 dependency barrier:
// Guarantees NVCC/LLVM/PTXAS cannot fold `x ^ x -> 0` and hoist the post-payload
// ld.acquire.sys seqlock validation above the payload loads!
__device__ __forceinline__ uintptr_t dep_zero_bytes(uint32_t warp_xor) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  // Cross-lane peer XOR of a warp-uniform value is identically 0 at runtime,
  // yet opaque to both NVCC/LLVM AND ptxas SASS peephole constant folding!
  const uint32_t peer = __shfl_xor_sync(0xFFFFFFFFu, warp_xor, 1);
  uint32_t z = 0u;
  asm volatile("xor.b32 %0, %1, %2;" : "=r"(z) : "r"(warp_xor), "r"(peer));
  return static_cast<uintptr_t>(z);
#else
  (void)warp_xor;
  return 0u;
#endif
}

__device__ __forceinline__ uint32_t warp_xor_all(uint32_t v) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  return __reduce_xor_sync(0xFFFFFFFFu, v);
#else
  v ^= __shfl_xor_sync(0xFFFFFFFFu, v, 16);
  v ^= __shfl_xor_sync(0xFFFFFFFFu, v, 8);
  v ^= __shfl_xor_sync(0xFFFFFFFFu, v, 4);
  v ^= __shfl_xor_sync(0xFFFFFFFFu, v, 2);
  v ^= __shfl_xor_sync(0xFFFFFFFFu, v, 1);
  return v;
#endif
}

__device__ __forceinline__ float warp_sum_all(float v) noexcept {
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
  return v;
}

template <typename QT>
__device__ __forceinline__ __half to_half_val(QT v) noexcept;

template <>
__device__ __forceinline__ __half to_half_val<__nv_bfloat16>(__nv_bfloat16 v) noexcept {
  return __float2half_rn(__bfloat162float(v));
}

template <>
__device__ __forceinline__ __half to_half_val<__half>(__half v) noexcept {
  return v;
}

template <>
__device__ __forceinline__ __half to_half_val<float>(float v) noexcept {
  return __float2half_rn(v);
}

// 256-thread in-SMEM descending bitonic sort of 1024 (score, idx) pairs.
// Ties break deterministically by ascending idx. 0B register spills!
__device__ __forceinline__ void smem_bitonic_sort_desc_1024(
    float*    s_score,
    uint32_t* s_idx,
    int32_t   tid) noexcept {
  for (int32_t log_k = 1; log_k <= 10; ++log_k) {
    const int32_t k = 1 << log_k;
    for (int32_t log_j = log_k - 1; log_j >= 0; --log_j) {
      const int32_t j = 1 << log_j;
      const int32_t low_mask = j - 1;
      #pragma unroll
      for (int32_t pass = 0; pass < 2; ++pass) {
        const int32_t p   = tid + pass * 256;
        const int32_t i   = ((p >> log_j) << (log_j + 1)) | (p & low_mask);
        const int32_t ixj = i | j;
        const float    sa = s_score[i];
        const float    sb = s_score[ixj];
        const uint32_t ia = s_idx[i];
        const uint32_t ib = s_idx[ixj];
        const bool want_desc = ((i & k) == 0);
        const bool b_better  = (sb > sa) || (sb == sa && ib < ia);
        const bool a_better  = (sa > sb) || (sa == sb && ia < ib);
        if (want_desc ? b_better : a_better) {
          s_score[i]   = sb;
          s_score[ixj] = sa;
          s_idx[i]     = ib;
          s_idx[ixj]   = ia;
        }
      }
      __syncthreads();
    }
  }
}

// 256-thread in-SMEM ascending bitonic sort of 1024 uint32_t keys. 0B spills!
__device__ __forceinline__ void smem_bitonic_sort_asc_1024(
    uint32_t* s_val,
    int32_t   tid) noexcept {
  for (int32_t log_k = 1; log_k <= 10; ++log_k) {
    const int32_t k = 1 << log_k;
    for (int32_t log_j = log_k - 1; log_j >= 0; --log_j) {
      const int32_t j = 1 << log_j;
      const int32_t low_mask = j - 1;
      #pragma unroll
      for (int32_t pass = 0; pass < 2; ++pass) {
        const int32_t p   = tid + pass * 256;
        const int32_t i   = ((p >> log_j) << (log_j + 1)) | (p & low_mask);
        const int32_t ixj = i | j;
        const uint32_t va = s_val[i];
        const uint32_t vb = s_val[ixj];
        const bool want_asc = ((i & k) == 0);
        if (want_asc ? (va > vb) : (va < vb)) {
          s_val[i]   = vb;
          s_val[ixj] = va;
        }
      }
      __syncthreads();
    }
  }
}

// Compact sorted s_src[0..1023] -> s_dst[0..out_cnt-1], deduplicating and keeping only < limit.
// Uses 256 threads (8 warps), 17 ints SMEM, 0B spills!
__device__ __forceinline__ int32_t smem_compact_sorted_unique_1024(
    const uint32_t*   s_src,
    uint32_t*         s_dst,
    uint32_t          limit,
    int32_t           tid,
    volatile int32_t* s_warp_cnt,
    volatile int32_t* s_warp_off,
    volatile int32_t* s_chunk_tot) noexcept {
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  int32_t out_base = 0;

  for (int32_t chunk = 0; chunk < 4; ++chunk) {
    const int32_t  idx  = chunk * 256 + tid;
    const uint32_t v    = s_src[idx];
    const uint32_t prev = (idx > 0) ? s_src[idx - 1] : 0xFFFFFFFFu;
    const bool     keep = (v < limit) && (idx == 0 || v != prev);
    const uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
    const int32_t  loff = __popc(mask & ((1u << lane) - 1u));
    if (lane == 0) s_warp_cnt[warp] = __popc(mask);
    __syncthreads();
    if (tid == 0) {
      int32_t run = 0;
      #pragma unroll
      for (int32_t w = 0; w < 8; ++w) {
        const int32_t c = s_warp_cnt[w];
        s_warp_off[w] = run;
        run += c;
      }
      *s_chunk_tot = run;
    }
    __syncthreads();
    const int32_t w_off = s_warp_off[warp];
    const int32_t c_tot = *s_chunk_tot;
    if (keep) {
      s_dst[out_base + w_off + loff] = v;
    }
    out_base += c_tot;
    __syncthreads();
  }
  return out_base;
}

// Binary search in sorted ascending SMEM array s_arr[0..n-1] (0B spills)
__device__ __forceinline__ bool smem_bsearch_u32(
    const uint32_t* s_arr,
    int32_t         n,
    uint32_t        target) noexcept {
  int32_t lo = 0;
  int32_t hi = n;
  while (lo < hi) {
    const int32_t mid = (lo + hi) >> 1;
    const uint32_t mv = s_arr[mid];
    if (mv == target) return true;
    if (mv < target) lo = mid + 1;
    else hi = mid;
  }
  return false;
}

// Warp-level exact bounding-box upper-bound score (+ optional centroid / IR mean-centered term)
// 100% coalesced global loads & 0-way SMEM bank conflicts across 32 lanes, 0 B register spills!
template <int32_t HD>
__device__ __forceinline__ float warp_score_box_block(
    const __half2 (&s_Q)[kMaxQTileVecs][HD / 2],
    int32_t                        n_q_vecs,
    const GlimmerQsa4MBox<HD>*     __restrict__ box_ptr,
    const GlimmerQsa4MKey<HD>*     __restrict__ mean_ptr,
    int32_t                        score_mode,
    float                          centroid_weight,
    int32_t                        lane,
    const GlimmerQsa4MKey<HD>*     __restrict__ d_head_mean_k = nullptr) noexcept {
  constexpr int32_t kHalf2Cols   = HD / 2;
  constexpr int32_t kPerLane     = kHalf2Cols / 32;  // 4 for HD=256, 2 for HD=128
  static_assert((kHalf2Cols % 32) == 0, "HD must be a multiple of 64");

  const __half2* __restrict__ p_min = reinterpret_cast<const __half2*>(box_ptr->k_min);
  const __half2* __restrict__ p_max = reinterpret_cast<const __half2*>(box_ptr->k_max);
  const bool use_ir_centered = (score_mode == kQsa4MScoreIrCenteredBox) &&
                               (d_head_mean_k != nullptr) &&
                               (centroid_weight != 0.0f);
  const bool use_mean = !use_ir_centered &&
                        (score_mode == kQsa4MScoreBoxPlusCentroid) &&
                        (mean_ptr != nullptr) &&
                        (centroid_weight != 0.0f);
  const __half2* __restrict__ p_mu  = use_mean
                                          ? reinterpret_cast<const __half2*>(mean_ptr->k)
                                          : nullptr;

  float mn_x[kPerLane], mn_y[kPerLane];
  float mx_x[kPerLane], mx_y[kPerLane];

  #pragma unroll
  for (int32_t i = 0; i < kPerLane; ++i) {
    const int32_t col = lane + i * 32;
    const float2 fmn = __half22float2(__ldg(p_min + col));
    const float2 fmx = __half22float2(__ldg(p_max + col));
    mn_x[i] = fmn.x;
    mn_y[i] = fmn.y;
    mx_x[i] = fmx.x;
    mx_y[i] = fmx.y;
  }

  float best = -1.0e38f;
  if (use_ir_centered) {
    // Glimmer global layers are NoPE (all HD=128 dims in M_IR):
    //   c_tilde_{h,b} = nu(c_{h,b} - mu_h), nu(x) = x / max(||x||_2, 1e-6)
    // Uses stored mean_ptr if present, else zero-extra-DRAM box midpoint 0.5*(k_min + k_max).
    const __half2* __restrict__ p_hmu = reinterpret_cast<const __half2*>(d_head_mean_k->k);
    const __half2* __restrict__ p_bmu = (mean_ptr != nullptr)
                                            ? reinterpret_cast<const __half2*>(mean_ptr->k)
                                            : nullptr;
    float ct_x[kPerLane], ct_y[kPerLane];
    float n2 = 0.0f;
    #pragma unroll
    for (int32_t i = 0; i < kPerLane; ++i) {
      const int32_t col = lane + i * 32;
      const float2 fhmu = __half22float2(__ldg(p_hmu + col));
      float cx, cy;
      if (p_bmu != nullptr) {
        const float2 fbmu = __half22float2(__ldg(p_bmu + col));
        cx = fbmu.x - fhmu.x;
        cy = fbmu.y - fhmu.y;
      } else {
        cx = 0.5f * (mn_x[i] + mx_x[i]) - fhmu.x;
        cy = 0.5f * (mn_y[i] + mx_y[i]) - fhmu.y;
      }
      ct_x[i] = cx;
      ct_y[i] = cy;
      n2 = fmaf(cx, cx, fmaf(cy, cy, n2));
    }
    const float norm_sq = warp_sum_all(n2);
    const float inv_n   = 1.0f / fmaxf(sqrtf(fmaxf(norm_sq, 0.0f)), 1.0e-6f);
    #pragma unroll
    for (int32_t i = 0; i < kPerLane; ++i) {
      ct_x[i] *= inv_n;
      ct_y[i] *= inv_n;
    }
    for (int32_t r = 0; r < n_q_vecs; ++r) {
      float acc_box = 0.0f;
      float acc_ct  = 0.0f;
      #pragma unroll
      for (int32_t i = 0; i < kPerLane; ++i) {
        const int32_t col = lane + i * 32;
        const float2 qf   = __half22float2(s_Q[r][col]);
        acc_box = fmaf(qf.x, (qf.x >= 0.0f) ? mx_x[i] : mn_x[i], acc_box);
        acc_box = fmaf(qf.y, (qf.y >= 0.0f) ? mx_y[i] : mn_y[i], acc_box);
        acc_ct  = fmaf(qf.x, ct_x[i], acc_ct);
        acc_ct  = fmaf(qf.y, ct_y[i], acc_ct);
      }
      float r_sc = warp_sum_all(fmaf(centroid_weight, acc_ct, acc_box));
      if (!isfinite(r_sc)) r_sc = -1.0e30f;
      best = fmaxf(best, r_sc);
    }
  } else if (!use_mean) {
    for (int32_t r = 0; r < n_q_vecs; ++r) {
      float acc = 0.0f;
      #pragma unroll
      for (int32_t i = 0; i < kPerLane; ++i) {
        const int32_t col = lane + i * 32;
        const float2 qf   = __half22float2(s_Q[r][col]);
        acc = fmaf(qf.x, (qf.x >= 0.0f) ? mx_x[i] : mn_x[i], acc);
        acc = fmaf(qf.y, (qf.y >= 0.0f) ? mx_y[i] : mn_y[i], acc);
      }
      float r_sc = warp_sum_all(acc);
      if (!isfinite(r_sc)) r_sc = -1.0e30f;
      best = fmaxf(best, r_sc);
    }
  } else {
    float mu_x[kPerLane], mu_y[kPerLane];
    #pragma unroll
    for (int32_t i = 0; i < kPerLane; ++i) {
      const int32_t col = lane + i * 32;
      const float2 fmu = __half22float2(__ldg(p_mu + col));
      mu_x[i] = fmu.x;
      mu_y[i] = fmu.y;
    }
    for (int32_t r = 0; r < n_q_vecs; ++r) {
      float acc_box = 0.0f;
      float acc_mu  = 0.0f;
      #pragma unroll
      for (int32_t i = 0; i < kPerLane; ++i) {
        const int32_t col = lane + i * 32;
        const float2 qf   = __half22float2(s_Q[r][col]);
        acc_box = fmaf(qf.x, (qf.x >= 0.0f) ? mx_x[i] : mn_x[i], acc_box);
        acc_box = fmaf(qf.y, (qf.y >= 0.0f) ? mx_y[i] : mn_y[i], acc_box);
        acc_mu  = fmaf(qf.x, mu_x[i], acc_mu);
        acc_mu  = fmaf(qf.y, mu_y[i], acc_mu);
      }
      float r_sc = warp_sum_all(fmaf(centroid_weight, acc_mu, acc_box));
      if (!isfinite(r_sc)) r_sc = -1.0e30f;
      best = fmaxf(best, r_sc);
    }
  }
  return isfinite(best) ? best : -1.0e30f;
}

// Warp-level L1 exact mean-key dot product score (+ optional IR mean-centered term)
// 100% coalesced, 0-way SMEM conflicts, 0 B register spills!
template <int32_t HD>
__device__ __forceinline__ float warp_score_l1_block(
    const __half2 (&s_Q)[kMaxQTileVecs][HD / 2],
    int32_t                        n_q_vecs,
    const GlimmerQsa4MKey<HD>*     __restrict__ key_ptr,
    int32_t                        lane,
    const GlimmerQsa4MKey<HD>*     __restrict__ d_head_mean_k = nullptr,
    int32_t                        score_mode = kQsa4MScoreBoxUpper,
    float                          centroid_weight = 0.0f) noexcept {
  constexpr int32_t kHalf2Cols = HD / 2;
  constexpr int32_t kPerLane   = kHalf2Cols / 32;

  const __half2* __restrict__ p_k = reinterpret_cast<const __half2*>(key_ptr->k);
  float kx[kPerLane], ky[kPerLane];
  #pragma unroll
  for (int32_t i = 0; i < kPerLane; ++i) {
    const int32_t col = lane + i * 32;
    const float2 fk   = __half22float2(__ldg(p_k + col));
    kx[i] = fk.x;
    ky[i] = fk.y;
  }

  const bool use_ir_centered = (score_mode == kQsa4MScoreIrCenteredBox) &&
                               (d_head_mean_k != nullptr) &&
                               (centroid_weight != 0.0f);
  float best = -1.0e38f;
  if (use_ir_centered) {
    const __half2* __restrict__ p_hmu = reinterpret_cast<const __half2*>(d_head_mean_k->k);
    float ct_x[kPerLane], ct_y[kPerLane];
    float n2 = 0.0f;
    #pragma unroll
    for (int32_t i = 0; i < kPerLane; ++i) {
      const int32_t col = lane + i * 32;
      const float2 fhmu = __half22float2(__ldg(p_hmu + col));
      const float cx    = kx[i] - fhmu.x;
      const float cy    = ky[i] - fhmu.y;
      ct_x[i] = cx;
      ct_y[i] = cy;
      n2 = fmaf(cx, cx, fmaf(cy, cy, n2));
    }
    const float norm_sq = warp_sum_all(n2);
    const float inv_n   = 1.0f / fmaxf(sqrtf(fmaxf(norm_sq, 0.0f)), 1.0e-6f);
    #pragma unroll
    for (int32_t i = 0; i < kPerLane; ++i) {
      ct_x[i] *= inv_n;
      ct_y[i] *= inv_n;
    }
    for (int32_t r = 0; r < n_q_vecs; ++r) {
      float acc_raw = 0.0f;
      float acc_ct  = 0.0f;
      #pragma unroll
      for (int32_t i = 0; i < kPerLane; ++i) {
        const int32_t col = lane + i * 32;
        const float2 qf   = __half22float2(s_Q[r][col]);
        acc_raw = fmaf(qf.x, kx[i], acc_raw);
        acc_raw = fmaf(qf.y, ky[i], acc_raw);
        acc_ct  = fmaf(qf.x, ct_x[i], acc_ct);
        acc_ct  = fmaf(qf.y, ct_y[i], acc_ct);
      }
      float r_sc = warp_sum_all(fmaf(centroid_weight, acc_ct, acc_raw));
      if (!isfinite(r_sc)) r_sc = -1.0e30f;
      best = fmaxf(best, r_sc);
    }
  } else {
    for (int32_t r = 0; r < n_q_vecs; ++r) {
      float acc = 0.0f;
      #pragma unroll
      for (int32_t i = 0; i < kPerLane; ++i) {
        const int32_t col = lane + i * 32;
        const float2 qf   = __half22float2(s_Q[r][col]);
        acc = fmaf(qf.x, kx[i], acc);
        acc = fmaf(qf.y, ky[i], acc);
      }
      acc = warp_sum_all(acc);
      if (!isfinite(acc)) acc = -1.0e30f;
      best = fmaxf(best, acc);
    }
  }
  return isfinite(best) ? best : -1.0e30f;
}

// Warp-0 lock-free C2C read of GlimmerOrbitalForcedBlocks with ld.acquire.sys +
// Un-foldable PTX xor.b32 seqlock validation + position-mixed checksum_xor.
// Bounded 2 attempts, 0 spin loops, 0B register spills, strictly fail-safe!
__device__ __forceinline__ void warp0_read_orbital_c2c(
    const GlimmerOrbitalForcedBlocks* __restrict__ entry,
    int32_t                                        expected_slot_id,
    uint64_t                                       expected_tier_hash,
    int32_t                                        max_forced_cap,
    uint32_t                                       n_l1_blks,
    int32_t                                        lane,
    uint32_t*                                      s_orb_out,
    volatile int32_t*                              s_orb_cnt,
    volatile int32_t*                              s_orb_raw,
    volatile uint32_t*                             s_orb_status,
    volatile uint32_t*                             s_orb_seq) noexcept {
  if (entry == nullptr) {
    if (lane == 0) {
      *s_orb_cnt    = 0;
      *s_orb_raw    = 0;
      *s_orb_status = ORBITAL_STATUS_NONE;
      *s_orb_seq    = 0u;
    }
    return;
  }

  const int32_t eff_cap = min(max(0, max_forced_cap), kMaxOrbitalForced);
  if (eff_cap <= 0 || expected_tier_hash == 0ULL) {
    if (lane == 0) {
      *s_orb_cnt    = 0;
      *s_orb_raw    = 0;
      *s_orb_status = (expected_tier_hash == 0ULL) ? ORBITAL_STATUS_BAD_HASH : ORBITAL_STATUS_NONE;
      *s_orb_seq    = 0u;
    }
    return;
  }

  uint32_t final_status = ORBITAL_STATUS_TORN;
  uint32_t final_seq    = 0u;
  int32_t  final_raw    = 0;
  int32_t  final_valid  = 0;

  // Bounded 2 attempts on transient concurrent CPU seqlock writes (never spins!)
  for (int32_t attempt = 0; attempt < 2; ++attempt) {
    // RTT 1: Acquire-system load of seq_gen on lane 0, broadcast uniformly to warp 0
    uint32_t s1 = 0u;
    if (lane == 0) {
      s1 = ld_acquire_sys_u32(&entry->seq_gen);
    }
    s1 = __shfl_sync(0xFFFFFFFFu, s1, 0);

    if (s1 == 0u || (s1 & 1u) != 0u) {
      final_status = ORBITAL_STATUS_TORN;
      final_seq    = s1;
      continue;
    }

    // RTT 2: Coalesced relaxed-system read of full 64B cache line 0 header words (lanes 0..15)
    uint32_t hdr_w = 0u;
    if (lane < 16) {
      const uint32_t* hw = reinterpret_cast<const uint32_t*>(entry);
      hdr_w = ld_relaxed_sys_u32(hw + lane);
    }
    const uint32_t r_magic  = __shfl_sync(0xFFFFFFFFu, hdr_w, 2);
    const uint32_t r_count  = __shfl_sync(0xFFFFFFFFu, hdr_w, 3);
    const uint32_t r_hlo    = __shfl_sync(0xFFFFFFFFu, hdr_w, 4);
    const uint32_t r_hhi    = __shfl_sync(0xFFFFFFFFu, hdr_w, 5);
    const int32_t  r_slot   = static_cast<int32_t>(__shfl_sync(0xFFFFFFFFu, hdr_w, 6));
    const int32_t  r_qpos   = static_cast<int32_t>(__shfl_sync(0xFFFFFFFFu, hdr_w, 7));
    const uint32_t r_ck_exp = __shfl_sync(0xFFFFFFFFu, hdr_w, 8);
    const uint32_t r_flags  = __shfl_sync(0xFFFFFFFFu, hdr_w, 9);
    const uint32_t r_max_l1 = __shfl_sync(0xFFFFFFFFu, hdr_w, 10);
    const uint64_t r_hash   = (static_cast<uint64_t>(r_hhi) << 32) | static_cast<uint64_t>(r_hlo);

    // Zero-extra-register warp check + checksum mix for reserved[0..4] (lanes 11..15)
    const bool any_res_nz =
        (__ballot_sync(0xFFFFFFFFu, (lane >= 11 && lane < 16) && (hdr_w != 0u)) != 0u);
    const uint32_t res_ck = warp_xor_all(
        (lane >= 11 && lane < 16)
            ? rotl32(hdr_w, static_cast<uint32_t>((lane - 11) * 5 + 3))
            : 0u);
    const uint32_t hdr_dep = warp_xor_all((lane < 16) ? hdr_w : 0u);

    // Fail-closed header checks (all uniform across all 32 lanes!)
    uint32_t err = 0u;
    if (r_magic != kQsa4MTierMagic) {
      err = ORBITAL_STATUS_BAD_MAGIC;
    } else if (r_hash != expected_tier_hash) {
      err = ORBITAL_STATUS_BAD_HASH;
    } else if (r_slot != expected_slot_id) {
      err = ORBITAL_STATUS_SLOT_MISMATCH;
    } else if (r_count > static_cast<uint32_t>(kMaxOrbitalForced)) {
      err = ORBITAL_STATUS_BAD_COUNT;
    } else if (any_res_nz) {
      err = ORBITAL_STATUS_BAD_CHECKSUM;
    }

    // Even if header looks bad, verify seqlock once to distinguish genuine corruption from torn write
    if (err != 0u) {
      fence_acq_rel_sys();
      const uintptr_t zoff = dep_zero_bytes(hdr_dep);
      uint32_t vchk = s1;
      if (lane == 0) {
        vchk = ld_acquire_sys_u32(
            reinterpret_cast<const uint32_t*>(reinterpret_cast<uintptr_t>(&entry->seq_gen) + zoff));
      } else if (lane == 1) {
        vchk = ld_acquire_sys_u32(
            reinterpret_cast<const uint32_t*>(reinterpret_cast<uintptr_t>(&entry->seq_commit) + zoff));
      }
      const bool seq_clean = (__ballot_sync(0xFFFFFFFFu, vchk == s1) == 0xFFFFFFFFu);
      final_seq = s1;
      if (!seq_clean) {
        final_status = ORBITAL_STATUS_TORN;
        continue;
      }
      final_status = err;
      break;
    }

    // RTT 3: Coalesced relaxed-system load of blk_ids[0..r_count-1] across all 32 lanes
    uint32_t lane_ck_xor  = 0u;
    uint32_t lane_dep_xor = 0u;
    uint32_t b0 = 0xFFFFFFFFu, b1 = 0xFFFFFFFFu, b2 = 0xFFFFFFFFu, b3 = 0xFFFFFFFFu;

    const uint32_t i0 = static_cast<uint32_t>(lane);
    const uint32_t i1 = i0 + 32u;
    const uint32_t i2 = i0 + 64u;
    const uint32_t i3 = i0 + 96u;

    if (i0 < r_count) {
      b0 = ld_relaxed_sys_u32(&entry->blk_ids[i0]);
      lane_ck_xor  ^= orbital_blk_mix(b0, i0);
      lane_dep_xor ^= b0;
    }
    if (i1 < r_count) {
      b1 = ld_relaxed_sys_u32(&entry->blk_ids[i1]);
      lane_ck_xor  ^= orbital_blk_mix(b1, i1);
      lane_dep_xor ^= b1;
    }
    if (i2 < r_count) {
      b2 = ld_relaxed_sys_u32(&entry->blk_ids[i2]);
      lane_ck_xor  ^= orbital_blk_mix(b2, i2);
      lane_dep_xor ^= b2;
    }
    if (i3 < r_count) {
      b3 = ld_relaxed_sys_u32(&entry->blk_ids[i3]);
      lane_ck_xor  ^= orbital_blk_mix(b3, i3);
      lane_dep_xor ^= b3;
    }

    const uint32_t payload_ck = warp_xor_all(lane_ck_xor);
    const uint32_t warp_dep   = warp_xor_all(lane_dep_xor) ^ payload_ck ^ hdr_dep;

    // RTT 4: Formal PTX fence.acq_rel.sys + un-foldable xor.b32 dependency -> acquire-sys seq_gen & seq_commit re-check
    fence_acq_rel_sys();
    const uintptr_t zoff = dep_zero_bytes(warp_dep);
    uint32_t vchk = s1;
    if (lane == 0) {
      vchk = ld_acquire_sys_u32(
          reinterpret_cast<const uint32_t*>(reinterpret_cast<uintptr_t>(&entry->seq_gen) + zoff));
    } else if (lane == 1) {
      vchk = ld_acquire_sys_u32(
          reinterpret_cast<const uint32_t*>(reinterpret_cast<uintptr_t>(&entry->seq_commit) + zoff));
    }
    const bool seq_clean = (__ballot_sync(0xFFFFFFFFu, vchk == s1) == 0xFFFFFFFFu);

    if (!seq_clean) {
      final_status = ORBITAL_STATUS_TORN;
      final_seq    = s1;
      continue;
    }

    const uint32_t ck_calc = compute_orbital_meta_xor(
        r_magic, r_hash, r_slot, r_count, r_qpos, r_flags, r_max_l1, nullptr) ^ res_ck ^ payload_ck;
    if (ck_calc != r_ck_exp || any_res_nz) {
      final_status = ORBITAL_STATUS_BAD_CHECKSUM;
      final_seq    = s1;
      break;
    }

    // Validated! Compact valid in-bounds (< n_l1_blks) block IDs up to eff_cap into s_orb_out
    const uint32_t cap_u = static_cast<uint32_t>(eff_cap);
    const uint32_t take  = (r_count < cap_u) ? r_count : cap_u;
    int32_t out_pos = 0;

    // 4 warp-ballot passes (32 items per pass) -> 0B spills, preserves exact order
    const uint32_t vals[4] = {b0, b1, b2, b3};
    #pragma unroll
    for (int32_t pass = 0; pass < 4; ++pass) {
      const uint32_t idx  = static_cast<uint32_t>(lane + pass * 32);
      const uint32_t bv   = vals[pass];
      const bool     keep = (idx < take) && (bv < n_l1_blks);
      const uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
      const int32_t  loff = __popc(mask & ((1u << lane) - 1u));
      if (keep) {
        s_orb_out[out_pos + loff] = bv;
      }
      out_pos += __popc(mask);
    }

    final_status = ORBITAL_STATUS_OK;
    final_seq    = s1;
    final_raw    = static_cast<int32_t>(r_count);
    final_valid  = out_pos;
    break;
  }

  if (lane == 0) {
    *s_orb_cnt    = final_valid;
    *s_orb_raw    = final_raw;
    *s_orb_status = final_status;
    *s_orb_seq    = final_seq;
  }
}

// Resolve sequence parameters across single-seq, batched, or Tree-64 ragged mode
__device__ __forceinline__ void resolve_qsa4m_seq(
    const Qsa4MSeqDesc* __restrict__ d_seqs,
    const int32_t*      __restrict__ d_slot_ids,
    const int32_t*      __restrict__ d_pos0,
    int32_t                          slot_host,
    int32_t                          pos0_host,
    int32_t                          q_len_host,
    int32_t                          seq_idx,
    int32_t&                         out_slot,
    int32_t&                         out_pos0,
    int32_t&                         out_q_off,
    int32_t&                         out_q_len,
    int32_t&                         out_has_tree,
    uint64_t&                        out_active_bits) noexcept {
  if (d_seqs != nullptr) {
    const Qsa4MSeqDesc& s = d_seqs[seq_idx];
    out_slot        = s.slot_id;
    out_pos0        = (d_pos0 != nullptr) ? d_pos0[seq_idx] : s.pos0;
    out_q_off       = s.q_offset;
    out_q_len       = min(max(0, s.q_len), kQsa4MMaxTreeNodes);
    out_has_tree    = s.has_tree_mask;
    out_active_bits = s.active_tree_bits;
  } else if (d_slot_ids != nullptr) {
    out_slot        = d_slot_ids[seq_idx];
    out_pos0        = (d_pos0 != nullptr) ? d_pos0[seq_idx] : pos0_host;
    out_q_off       = seq_idx;
    out_q_len       = 1;
    out_has_tree    = 0;
    out_active_bits = 0ULL;
  } else {
    out_slot        = slot_host;
    out_pos0        = (d_pos0 != nullptr) ? *d_pos0 : pos0_host;
    out_q_off       = 0;
    out_q_len       = min(max(0, q_len_host), kQsa4MMaxTreeNodes);
    out_has_tree    = 0;
    out_active_bits = 0ULL;
  }
}

// Load a tile of Q vectors [t0 .. t0 + tokens_per_tile) for (h_kv, gqa) into SMEM s_Q.
// Respects Tree-64 active_tree_bits / tree_mask[t] != 0ULL. Returns loaded vector count.
template <typename QT, int32_t HD>
__device__ __forceinline__ int32_t load_q_tile_smem(
    const QT*           __restrict__ q_base,
    int32_t                          q_off,
    int32_t                          t0,
    int32_t                          t_end,
    int32_t                          num_q_heads,
    int32_t                          h_kv,
    int32_t                          gqa_ratio,
    int32_t                          has_tree_mask,
    uint64_t                         active_tree_bits,
    const Qsa4MSeqDesc* __restrict__ seq_desc,
    __half2 (&s_Q)[kMaxQTileVecs][HD / 2],
    int32_t                          tid) noexcept {
  constexpr int32_t kHalf2Cols = HD / 2;
  int32_t row = 0;
  for (int32_t t = t0; t < t_end; ++t) {
    if (has_tree_mask != 0 && seq_desc != nullptr) {
      const bool active = (active_tree_bits != 0ULL)
                              ? (((active_tree_bits >> t) & 1ULL) != 0ULL)
                              : (seq_desc->tree_mask[t] != 0ULL);
      if (!active) continue;
    }
    for (int32_t g = 0; g < gqa_ratio; ++g) {
      if (row >= kMaxQTileVecs) break;
      const int32_t q_head = h_kv * gqa_ratio + g;
      const size_t  base   = (static_cast<size_t>(q_off + t) * static_cast<size_t>(num_q_heads) +
                              static_cast<size_t>(q_head)) * static_cast<size_t>(HD);
      // 256 threads load kHalf2Cols = 128 half2s (or 64 for HD=128) in 1 coalesced step
      if (tid < kHalf2Cols) {
        const __half h0 = to_half_val<QT>(__ldg(q_base + base + tid * 2));
        const __half h1 = to_half_val<QT>(__ldg(q_base + base + tid * 2 + 1));
        s_Q[row][tid]   = __halves2half2(h0, h1);
      }
      ++row;
    }
  }
  __syncthreads();
  return row;
}

}  // namespace detail

// =============================================================================
// 5. Incremental & Full-Rebuild L2 (256t) and L3 (4096t) Summary Builders
// =============================================================================

// Build L2 (256-tok = 8 L1 blocks) min/max bounding-box + mean summaries from L1 keys.
// Supports both full build and incremental chunked prefill / decode updates (0B spills).
// Grid: dim3(l2_count, num_kv_heads, num_slots_or_1), Block: 128 threads.
template <int32_t HD = kQsa4MDefaultHeadDim>
__global__ __launch_bounds__(128, 4)
void k_glimmer_qsa4m_build_l2_summary(
    const GlimmerQsa4MKey<HD>*  __restrict__ d_l1_keys,
    size_t                                   l1_slot_stride,
    size_t                                   l1_head_stride,
    GlimmerQsa4MBox<HD>*        __restrict__ d_l2_boxes,
    GlimmerQsa4MKey<HD>*        __restrict__ d_l2_means,     // optional (may be nullptr)
    GlimmerQsa4MMeta*           __restrict__ d_l2_meta,      // optional (may be nullptr)
    size_t                                   l2_slot_stride,
    size_t                                   l2_head_stride,
    const int32_t*              __restrict__ d_slot_ids,     // optional (nullptr => slot_host + blockIdx.z)
    const int32_t*              __restrict__ d_pos0,         // optional (nullptr => pos0_host)
    int32_t                                  slot_host,
    int32_t                                  pos0_host,
    int32_t                                  append_len,     // tokens appended at pos0 (touched range)
    int32_t                                  max_l1_blks,
    int32_t                                  max_l2_blks,
    int32_t                                  total_seq_len_opt = 0) {
  static_assert((HD % 64) == 0 && HD <= 256, "HD must be 64, 128, 192, or 256");
  constexpr int32_t kHalf2Cols = HD / 2;

  detail::pdl_wait_prior();

  const int32_t tid   = static_cast<int32_t>(threadIdx.x);  // 0..127
  const int32_t h_kv  = static_cast<int32_t>(blockIdx.y);
  const int32_t b_idx = static_cast<int32_t>(blockIdx.z);

  const int32_t slot = (d_slot_ids != nullptr) ? d_slot_ids[b_idx] : (slot_host + b_idx);
  const int32_t pos0 = (d_pos0 != nullptr)     ? d_pos0[b_idx]     : pos0_host;
  if (slot < 0 || pos0 < 0 || append_len <= 0) {
    detail::pdl_launch_dependents();
    return;
  }

  const int32_t touch_end = pos0 + append_len;
  const int32_t total_seq = (total_seq_len_opt > touch_end) ? total_seq_len_opt : touch_end;
  const int32_t n_l1      = min((total_seq + kQsa4ML1Tokens - 1) >> kQsa4ML1Shift, max_l1_blks);
  const int32_t l2_beg    = pos0 >> kQsa4ML2Shift;
  const int32_t l2_end    = min(((touch_end - 1) >> kQsa4ML2Shift) + 1, max_l2_blks);
  const int32_t l2_idx  = l2_beg + static_cast<int32_t>(blockIdx.x);
  if (l2_idx >= l2_end || l2_idx < 0) {
    detail::pdl_launch_dependents();
    return;
  }

  const int32_t l1_start = l2_idx << kQsa4ML2GroupShift;
  const int32_t cnt      = min(kQsa4ML2GroupL1, n_l1 - l1_start);
  if (cnt <= 0) {
    detail::pdl_launch_dependents();
    return;
  }

  const GlimmerQsa4MKey<HD>* l1_head =
      d_l1_keys + static_cast<size_t>(slot) * l1_slot_stride + static_cast<size_t>(h_kv) * l1_head_stride;
  const size_t l2_off =
      static_cast<size_t>(slot) * l2_slot_stride + static_cast<size_t>(h_kv) * l2_head_stride +
      static_cast<size_t>(l2_idx);

  __shared__ float s_wsum[4];
  float half_width_sum = 0.0f;

  if (tid < kHalf2Cols) {
    float mn0 =  FLT_MAX, mn1 =  FLT_MAX;
    float mx0 = -FLT_MAX, mx1 = -FLT_MAX;
    float sm0 =  0.0f,    sm1 =  0.0f;

    for (int32_t j = 0; j < cnt; ++j) {
      const __half2* p = reinterpret_cast<const __half2*>(l1_head[l1_start + j].k);
      const float2 fv  = __half22float2(__ldg(p + tid));
      mn0 = fminf(mn0, fv.x);
      mn1 = fminf(mn1, fv.y);
      mx0 = fmaxf(mx0, fv.x);
      mx1 = fmaxf(mx1, fv.y);
      sm0 += fv.x;
      sm1 += fv.y;
    }

    const __half2 h_min = __floats2half2_rn(mn0, mn1);
    const __half2 h_max = __floats2half2_rn(mx0, mx1);
    reinterpret_cast<__half2*>(d_l2_boxes[l2_off].k_min)[tid] = h_min;
    reinterpret_cast<__half2*>(d_l2_boxes[l2_off].k_max)[tid] = h_max;

    if (d_l2_means != nullptr) {
      const float inv = 1.0f / static_cast<float>(cnt);
      reinterpret_cast<__half2*>(d_l2_means[l2_off].k)[tid] = __floats2half2_rn(sm0 * inv, sm1 * inv);
    }
    half_width_sum = 0.5f * ((mx0 - mn0) + (mx1 - mn1));
  }

  if (d_l2_meta != nullptr) {
    const float wsum = detail::warp_sum_all(half_width_sum);
    if ((tid & 31) == 0) s_wsum[tid >> 5] = wsum;
    __syncthreads();
    if (tid == 0) {
      const float tot = (s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3]);
      GlimmerQsa4MMeta meta{};
      meta.valid_l1        = static_cast<uint32_t>(cnt);
      meta.valid_children  = static_cast<uint16_t>(cnt);
      meta.magic           = kQsa4ML2MetaMagic;
      meta.mean_abs_radius = tot * (1.0f / static_cast<float>(HD));
      meta.reserved        = 0u;
      d_l2_meta[l2_off]    = meta;
    }
  }

  detail::pdl_launch_dependents();
}

// Build L3 (4,096-tok = 16 L2 blocks) min/max bounding-box + weighted centroid summaries from L2.
// Incremental appendable during chunked prefill & single-token decode (O(1) per touched L3, 0B spills).
// Grid: dim3(l3_count, num_kv_heads, num_slots_or_1), Block: 128 threads.
template <int32_t HD = kQsa4MDefaultHeadDim>
__global__ __launch_bounds__(128, 4)
void k_glimmer_qsa4m_build_l3_summary(
    const GlimmerQsa4MBox<HD>*  __restrict__ d_l2_boxes,
    const GlimmerQsa4MKey<HD>*  __restrict__ d_l2_means,     // optional (nullptr => use box midpoints)
    const GlimmerQsa4MMeta*     __restrict__ d_l2_meta,      // optional (nullptr => exact count from n_l1)
    size_t                                   l2_slot_stride,
    size_t                                   l2_head_stride,
    GlimmerQsa4MBox<HD>*        __restrict__ d_l3_boxes,
    GlimmerQsa4MKey<HD>*        __restrict__ d_l3_means,     // optional (may be nullptr)
    GlimmerQsa4MMeta*           __restrict__ d_l3_meta,      // optional (may be nullptr)
    size_t                                   l3_slot_stride,
    size_t                                   l3_head_stride,
    const int32_t*              __restrict__ d_slot_ids,     // optional (nullptr => slot_host + blockIdx.z)
    const int32_t*              __restrict__ d_pos0,         // optional (nullptr => pos0_host)
    int32_t                                  slot_host,
    int32_t                                  pos0_host,
    int32_t                                  append_len,     // tokens appended at pos0 (touched range)
    int32_t                                  max_l2_blks,
    int32_t                                  max_l3_blks,
    int32_t                                  total_seq_len_opt = 0) {
  static_assert((HD % 64) == 0 && HD <= 256, "HD must be 64, 128, 192, or 256");
  constexpr int32_t kHalf2Cols = HD / 2;

  detail::pdl_wait_prior();

  const int32_t tid   = static_cast<int32_t>(threadIdx.x);  // 0..127
  const int32_t h_kv  = static_cast<int32_t>(blockIdx.y);
  const int32_t b_idx = static_cast<int32_t>(blockIdx.z);

  const int32_t slot = (d_slot_ids != nullptr) ? d_slot_ids[b_idx] : (slot_host + b_idx);
  const int32_t pos0 = (d_pos0 != nullptr)     ? d_pos0[b_idx]     : pos0_host;
  if (slot < 0 || pos0 < 0 || append_len <= 0) {
    detail::pdl_launch_dependents();
    return;
  }

  const int32_t touch_end = pos0 + append_len;
  const int32_t total_seq = (total_seq_len_opt > touch_end) ? total_seq_len_opt : touch_end;
  const int32_t n_l1      = (total_seq + kQsa4ML1Tokens - 1) >> kQsa4ML1Shift;
  const int32_t n_l2      = min((total_seq + kQsa4ML2Tokens - 1) >> kQsa4ML2Shift, max_l2_blks);
  const int32_t l3_beg    = pos0 >> kQsa4ML3Shift;
  const int32_t l3_end    = min(((touch_end - 1) >> kQsa4ML3Shift) + 1, max_l3_blks);
  const int32_t l3_idx  = l3_beg + static_cast<int32_t>(blockIdx.x);
  if (l3_idx >= l3_end || l3_idx < 0) {
    detail::pdl_launch_dependents();
    return;
  }

  const int32_t l2_start = l3_idx << kQsa4ML3GroupShift;
  const int32_t cnt_l2   = min(kQsa4ML3GroupL2, n_l2 - l2_start);
  if (cnt_l2 <= 0) {
    detail::pdl_launch_dependents();
    return;
  }

  const size_t l2_base_off =
      static_cast<size_t>(slot) * l2_slot_stride + static_cast<size_t>(h_kv) * l2_head_stride;
  const size_t l3_off =
      static_cast<size_t>(slot) * l3_slot_stride + static_cast<size_t>(h_kv) * l3_head_stride +
      static_cast<size_t>(l3_idx);

  const GlimmerQsa4MBox<HD>* l2_boxes_h = d_l2_boxes + l2_base_off;
  const GlimmerQsa4MKey<HD>* l2_means_h = (d_l2_means != nullptr) ? (d_l2_means + l2_base_off) : nullptr;
  const GlimmerQsa4MMeta*    l2_meta_h  = (d_l2_meta  != nullptr) ? (d_l2_meta  + l2_base_off) : nullptr;

  __shared__ float s_wsum[4];
  float    half_width_sum = 0.0f;
  uint32_t total_l1_in_l3 = 0u;

  if (tid < kHalf2Cols) {
    float mn0 =  FLT_MAX, mn1 =  FLT_MAX;
    float mx0 = -FLT_MAX, mx1 = -FLT_MAX;
    float sm0 =  0.0f,    sm1 =  0.0f;
    float w_tot = 0.0f;

    for (int32_t j = 0; j < cnt_l2; ++j) {
      const int32_t c_l2 = l2_start + j;
      const __half2* pmn = reinterpret_cast<const __half2*>(l2_boxes_h[c_l2].k_min);
      const __half2* pmx = reinterpret_cast<const __half2*>(l2_boxes_h[c_l2].k_max);
      const float2 fmn   = __half22float2(__ldg(pmn + tid));
      const float2 fmx   = __half22float2(__ldg(pmx + tid));

      mn0 = fminf(mn0, fmn.x);
      mn1 = fminf(mn1, fmn.y);
      mx0 = fmaxf(mx0, fmx.x);
      mx1 = fmaxf(mx1, fmx.y);

      uint32_t child_l1 = static_cast<uint32_t>(kQsa4ML2GroupL1);
      if (l2_meta_h != nullptr) {
        const uint32_t ml1 = __ldg(&l2_meta_h[c_l2].valid_l1);
        child_l1 = (ml1 > 0u && ml1 <= static_cast<uint32_t>(kQsa4ML2GroupL1)) ? ml1 : 1u;
      } else {
        const int32_t rem = n_l1 - (c_l2 << kQsa4ML2GroupShift);
        child_l1 = static_cast<uint32_t>(max(1, min(kQsa4ML2GroupL1, rem)));
      }
      total_l1_in_l3 += child_l1;

      if (d_l3_means != nullptr) {
        const float w = static_cast<float>(child_l1);
        if (l2_means_h != nullptr) {
          const __half2* pmu = reinterpret_cast<const __half2*>(l2_means_h[c_l2].k);
          const float2 fmu   = __half22float2(__ldg(pmu + tid));
          sm0 = fmaf(w, fmu.x, sm0);
          sm1 = fmaf(w, fmu.y, sm1);
        } else {
          sm0 = fmaf(w, 0.5f * (fmn.x + fmx.x), sm0);
          sm1 = fmaf(w, 0.5f * (fmn.y + fmx.y), sm1);
        }
        w_tot += w;
      }
    }

    reinterpret_cast<__half2*>(d_l3_boxes[l3_off].k_min)[tid] = __floats2half2_rn(mn0, mn1);
    reinterpret_cast<__half2*>(d_l3_boxes[l3_off].k_max)[tid] = __floats2half2_rn(mx0, mx1);

    if (d_l3_means != nullptr && w_tot > 0.0f) {
      const float inv = 1.0f / w_tot;
      reinterpret_cast<__half2*>(d_l3_means[l3_off].k)[tid] = __floats2half2_rn(sm0 * inv, sm1 * inv);
    }
    half_width_sum = 0.5f * ((mx0 - mn0) + (mx1 - mn1));
  }

  if (d_l3_meta != nullptr) {
    const float wsum = detail::warp_sum_all(half_width_sum);
    if ((tid & 31) == 0) s_wsum[tid >> 5] = wsum;
    __syncthreads();
    if (tid == 0) {
      const float tot = (s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3]);
      GlimmerQsa4MMeta meta{};
      meta.valid_l1        = total_l1_in_l3;
      meta.valid_children  = static_cast<uint16_t>(cnt_l2);
      meta.magic           = kQsa4ML3MetaMagic;
      meta.mean_abs_radius = tot * (1.0f / static_cast<float>(HD));
      meta.reserved        = 0u;
      d_l3_meta[l3_off]    = meta;
    }
  }

  detail::pdl_launch_dependents();
}

// =============================================================================
// 6. Single Fused 3-Level Selector + Grace C2C Orbital Union (PDL, 0B Spills)
// =============================================================================
// Grid:  dim3(num_kv_heads, num_seqs)
// Block: 256 threads (8 warps)
// Output:
// Zero-spill per-(layer, slot, h_kv) running mean-key kernel for IR-Band centered scoring
// (`STRATA_QSA_IR_BAND=1`, :8086 ONLY; 0 B SMEM, < 20 regs, 0 B register spills!).
// Grid: dim3(num_kv_heads, n_layers), Block: 128 threads.
template <int32_t HD = kQsa4MDefaultHeadDim>
__global__ __launch_bounds__(128, 2)
void k_glimmer_qsa4m_update_head_mean_k(
    const GlimmerQsa4MKey<HD>* __restrict__ d_l1_base,
    size_t                                  l1_slot_stride,
    size_t                                  l1_layer_stride,
    size_t                                  l1_head_stride,
    GlimmerQsa4MKey<HD>*       __restrict__ d_head_mean_base,   // [kNumGlobLayers, max_slots, num_kv_heads]
    size_t                                  hm_layer_stride,    // max_slots * num_kv_heads
    int32_t                                 num_kv_heads,
    int32_t                                 g_idx_beg,
    int32_t                                 slot_id,
    const int32_t*             __restrict__ d_pos0,
    int32_t                                 pos0_host,
    int32_t                                 append_len,
    int32_t                                 total_seq_len_opt,
    int32_t                                 max_l1_blks) {
  const int32_t h_kv  = static_cast<int32_t>(blockIdx.x);
  const int32_t g_idx = g_idx_beg + static_cast<int32_t>(blockIdx.y);
  const int32_t tid   = static_cast<int32_t>(threadIdx.x);
  if (h_kv >= num_kv_heads || slot_id < 0) return;

  const int32_t pos0    = (d_pos0 != nullptr) ? *d_pos0 : pos0_host;
  const int32_t seq_len = (total_seq_len_opt > 0) ? total_seq_len_opt : (pos0 + append_len);
  const int32_t n_l1    = min(max(0, (seq_len + kQsa4ML1Tokens - 1) >> kQsa4ML1Shift), max_l1_blks);

  const GlimmerQsa4MKey<HD>* l1_h =
      d_l1_base +
      static_cast<size_t>(g_idx) * l1_layer_stride +
      static_cast<size_t>(slot_id) * l1_slot_stride +
      static_cast<size_t>(h_kv) * l1_head_stride;
  GlimmerQsa4MKey<HD>* out_mu =
      d_head_mean_base +
      static_cast<size_t>(g_idx) * hm_layer_stride +
      static_cast<size_t>(slot_id) * static_cast<size_t>(num_kv_heads) +
      static_cast<size_t>(h_kv);

  for (int32_t d = tid; d < HD; d += 128) {
    float acc = 0.0f;
    for (int32_t b = 0; b < n_l1; ++b) {
      acc += __half2float(__ldg(&l1_h[b].k[d]));
    }
    const float mu = (n_l1 > 0) ? (acc / static_cast<float>(n_l1)) : 0.0f;
    out_mu->k[d] = __float2half(isfinite(mu) ? mu : 0.0f);
  }
}

//   - d_sel_blks[(seq_idx * num_kv_heads + h_kv) * out_cap + 0..cnt-1] (strict uint32_t!)
//   - d_sel_count[seq_idx * num_kv_heads + h_kv] (-1 on :8085 / below-threshold dense fallback)
//   - d_meta_out[seq_idx * num_kv_heads + h_kv]  (optional diagnostic telemetry)
template <typename QT = __nv_bfloat16, int32_t HD = kQsa4MDefaultHeadDim>
__global__ __launch_bounds__(256, 2)
void k_glimmer_qsa4m_select_3level_with_orbital(
    const QT*                         __restrict__ d_q,              // [total_q_toks, num_q_heads, HD]
    const GlimmerQsa4MBox<HD>*        __restrict__ d_l3_boxes,
    const GlimmerQsa4MKey<HD>*        __restrict__ d_l3_means,       // optional (nullptr for pure U_box)
    size_t                                         l3_slot_stride,
    size_t                                         l3_head_stride,
    const GlimmerQsa4MBox<HD>*        __restrict__ d_l2_boxes,
    const GlimmerQsa4MKey<HD>*        __restrict__ d_l2_means,       // optional
    size_t                                         l2_slot_stride,
    size_t                                         l2_head_stride,
    const GlimmerQsa4MKey<HD>*        __restrict__ d_l1_keys,
    size_t                                         l1_slot_stride,
    size_t                                         l1_head_stride,
    const GlimmerOrbitalForcedBlocks* __restrict__ d_orbital_ring,   // optional C2C ring indexed by slot_id
    int32_t                                        orbital_ring_slots,
    const Qsa4MSeqDesc*               __restrict__ d_seqs,           // optional ragged / Tree-64 descriptors
    const int32_t*                    __restrict__ d_slot_ids,       // optional batched slot IDs
    const int32_t*                    __restrict__ d_pos0,           // optional dynamic pos0
    int32_t                                        slot_host,
    int32_t                                        pos0_host,
    int32_t                                        q_len_host,
    Qsa4MConfig                                    cfg,
    int32_t                                        out_cap,
    uint32_t*                         __restrict__ d_sel_blks,       // strict uint32_t!
    int32_t*                          __restrict__ d_sel_count,
    Qsa4MSelectMeta*                  __restrict__ d_meta_out = nullptr,
    const GlimmerQsa4MKey<HD>*        __restrict__ d_head_mean_k = nullptr) {
  static_assert((HD % 64) == 0 && HD <= 256, "HD must be 64, 128, 192, or 256");

  detail::pdl_wait_prior();

  const int32_t tid     = static_cast<int32_t>(threadIdx.x);  // 0..255
  const int32_t warp    = tid >> 5;                           // 0..7
  const int32_t lane    = tid & 31;                           // 0..31
  const int32_t h_kv    = static_cast<int32_t>(blockIdx.x);
  const int32_t seq_idx = static_cast<int32_t>(blockIdx.y);
  const int32_t out_row = seq_idx * cfg.num_kv_heads + h_kv;

  int32_t  slot = 0, pos0 = 0, q_off = 0, q_len = 0, has_tree = 0;
  uint64_t active_tree_bits = 0ULL;
  detail::resolve_qsa4m_seq(
      d_seqs, d_slot_ids, d_pos0, slot_host, pos0_host, q_len_host, seq_idx,
      slot, pos0, q_off, q_len, has_tree, active_tree_bits);

  const int32_t seq_len   = (slot >= 0 && pos0 >= 0 && q_len > 0) ? (pos0 + q_len) : 0;
  const int32_t max_l1    = max(0, cfg.max_ctx >> kQsa4ML1Shift);
  const int32_t max_l2    = max(0, cfg.max_ctx >> kQsa4ML2Shift);
  const int32_t max_l3    = max(0, cfg.max_ctx >> kQsa4ML3Shift);
  const int32_t n_l1_blks = min((seq_len + kQsa4ML1Tokens - 1) >> kQsa4ML1Shift, max_l1);
  const int32_t n_l2_blks = min((seq_len + kQsa4ML2Tokens - 1) >> kQsa4ML2Shift, max_l2);
  const int32_t n_l3_blks = min((seq_len + kQsa4ML3Tokens - 1) >> kQsa4ML3Shift, max_l3);

  // Strict :8085 Fail-Closed Guard!
  // Default Qsa4MConfig has enable_qsa_4m=0, tier_magic=0, qsa_threshold=INT32_MAX -> exact dense (-1)!
  if (!cfg.is_superluminal_armed() || slot < 0 || q_len <= 0 || seq_len < cfg.qsa_threshold ||
      out_cap <= 0 || d_sel_blks == nullptr || d_sel_count == nullptr) {
    if (tid == 0) {
      if (d_sel_count != nullptr) d_sel_count[out_row] = -1;
      if (d_meta_out != nullptr) {
        Qsa4MSelectMeta m{};
        m.sel_count           = -1;
        m.n_l1_blks           = n_l1_blks;
        m.orbital_status      = ORBITAL_STATUS_DISABLED;
        m.used_dense_fallback = 1;
        d_meta_out[out_row]   = m;
      }
    }
    detail::pdl_launch_dependents();
    return;
  }

  // Shared memory workspace (~26.5 KiB total, 0 dynamic SMEM, 0B register spills!)
  __shared__ __half2           s_Q[kMaxQTileVecs][HD / 2];
  __shared__ union {
    float    f[1024];
    uint32_t u[1024];
  } s_work;
  float*    s_score   = s_work.f;
  uint32_t* s_union_b = s_work.u;
  __shared__ uint32_t          s_idx[1024];
  __shared__ uint32_t          s_win_l3[kMaxTopL3Cap];
  __shared__ uint32_t          s_win_l2[kMaxTopL2Cap];
  __shared__ uint32_t          s_orb_blks[kMaxOrbitalForced];
  __shared__ uint32_t          s_union_a[kMaxUnionCap];
  __shared__ volatile int32_t  s_orb_cnt;
  __shared__ volatile int32_t  s_orb_raw;
  __shared__ volatile uint32_t s_orb_status;
  __shared__ volatile uint32_t s_orb_seq;
  __shared__ volatile int32_t  s_warp_cnt[8];
  __shared__ volatile int32_t  s_warp_off[8];
  __shared__ volatile int32_t  s_chunk_tot;
  __shared__ float             s_pr_scratch[16];

  // Step 0: Warp 0 reads Grace C2C Orbital Forced Blocks (ld.acquire.sys + un-foldable PTX xor.b32)
  if (warp == 0) {
    const GlimmerOrbitalForcedBlocks* orb_entry =
        (d_orbital_ring != nullptr && slot >= 0 && slot < orbital_ring_slots)
            ? &d_orbital_ring[slot]
            : nullptr;
    detail::warp0_read_orbital_c2c(
        orb_entry,
        slot,
        cfg.tier_commit_hash,
        cfg.max_forced_orbital,
        static_cast<uint32_t>(n_l1_blks),
        lane,
        s_orb_blks,
        &s_orb_cnt,
        &s_orb_raw,
        &s_orb_status,
        &s_orb_seq);
  }

  // Compute exact sink, local, orbital, and middle L1 regions up front!
  // Priority: {sink, most-recent local tail, orbital} strictly bounded so
  // n_sink + n_local + n_orb <= eff_cap <= kMaxUnionCap (active local tail NEVER truncated!).
  const int32_t eff_cap     = min(min(max(1, cfg.max_total_sel), out_cap), kMaxUnionCap);
  const int32_t sink_end    = min(min(max(0, cfg.sink_blks), n_l1_blks), eff_cap);
  const int32_t rem_local   = eff_cap - sink_end;
  const int32_t n_local     = min(min(max(0, cfg.local_blks), n_l1_blks - sink_end), rem_local);
  const int32_t local_beg   = n_l1_blks - n_local;
  const int32_t mid_beg     = sink_end;
  const int32_t mid_end     = local_beg;
  const int32_t n_mid_l1    = max(0, mid_end - mid_beg);
  const int32_t rem_orb     = eff_cap - (sink_end + n_local);
  const int32_t eff_orb_cap = min(min(max(0, cfg.max_forced_orbital), kMaxOrbitalForced), rem_orb);

  const int32_t eff_top_l3 = min(max(1, cfg.top_l3), kMaxTopL3Cap);
  const int32_t eff_top_l2 = min(max(1, cfg.top_l2), kMaxTopL2Cap);
  const int32_t eff_top_l1 = min(max(0, cfg.top_l1), kMaxTopL1Cap);

  const int32_t gqa_ratio = max(1, min(cfg.num_q_heads / max(1, cfg.num_kv_heads), kMaxQTileVecs));
  const int32_t tok_tile  = max(1, kMaxQTileVecs / gqa_ratio);
  const bool    single_q_tile = (q_len <= tok_tile);
  const Qsa4MSeqDesc* seq_desc_ptr = (d_seqs != nullptr) ? &d_seqs[seq_idx] : nullptr;

  int32_t n_q_vecs_single = 0;
  if (single_q_tile) {
    n_q_vecs_single = detail::load_q_tile_smem<QT, HD>(
        d_q, q_off, 0, q_len, cfg.num_q_heads, h_kv, gqa_ratio,
        has_tree, active_tree_bits, seq_desc_ptr, s_Q, tid);
  } else {
    __syncthreads();
  }

  int32_t n_l3_scanned   = 0;
  int32_t n_l2_scanned   = 0;
  int32_t n_l1_scanned   = 0;
  int32_t n_qsa_k        = 0;
  int32_t pr_k_eff_out   = 0;
  float   pr_support_out = 0.0f;

  // Base pointers for this (slot, h_kv)
  const GlimmerQsa4MKey<HD>* head_mu_h =
      (d_head_mean_k != nullptr && cfg.enable_ir_centered != 0)
          ? (d_head_mean_k + static_cast<size_t>(slot) * static_cast<size_t>(cfg.num_kv_heads) +
             static_cast<size_t>(h_kv))
          : nullptr;
  const GlimmerQsa4MBox<HD>* l3_box_h =
      d_l3_boxes + static_cast<size_t>(slot) * l3_slot_stride + static_cast<size_t>(h_kv) * l3_head_stride;
  const GlimmerQsa4MKey<HD>* l3_mu_h =
      (d_l3_means != nullptr)
          ? (d_l3_means + static_cast<size_t>(slot) * l3_slot_stride + static_cast<size_t>(h_kv) * l3_head_stride)
          : nullptr;
  const GlimmerQsa4MBox<HD>* l2_box_h =
      d_l2_boxes + static_cast<size_t>(slot) * l2_slot_stride + static_cast<size_t>(h_kv) * l2_head_stride;
  const GlimmerQsa4MKey<HD>* l2_mu_h =
      (d_l2_means != nullptr)
          ? (d_l2_means + static_cast<size_t>(slot) * l2_slot_stride + static_cast<size_t>(h_kv) * l2_head_stride)
          : nullptr;
  const GlimmerQsa4MKey<HD>* l1_key_h =
      d_l1_keys + static_cast<size_t>(slot) * l1_slot_stride + static_cast<size_t>(h_kv) * l1_head_stride;

  // Run 3-level coarse-to-fine QSA iff middle region is non-empty and top_l1 > 0
  if (n_mid_l1 > 0 && eff_top_l1 > 0 && n_l3_blks > 0) {
    // -------------------------------------------------------------------------
    // Stage 1: L3 Coarse Scan (up to 1,024+ L3 superblocks -> top_l3)
    // -------------------------------------------------------------------------
    const int32_t l3_beg = mid_beg >> kQsa4ML3L1Shift;
    const int32_t l3_end = min(((mid_end - 1) >> kQsa4ML3L1Shift) + 1, n_l3_blks);
    const int32_t l3_cnt = max(0, l3_end - l3_beg);
    n_l3_scanned = l3_cnt;

    if (l3_cnt > 0) {
      int32_t processed = 0;
      bool    first_b   = true;
      while (processed < l3_cnt) {
        const int32_t dst_off = first_b ? 0 : 512;
        const int32_t max_b   = first_b ? 1024 : 512;
        const int32_t b_cnt   = min(max_b, l3_cnt - processed);

        // Pad unused upper slots
        for (int32_t i = dst_off + b_cnt + tid; i < 1024; i += 256) {
          s_score[i] = -1.0e38f;
          s_idx[i]   = 0xFFFFFFFFu;
        }
        __syncthreads();

        if (single_q_tile) {
          for (int32_t j = warp; j < b_cnt; j += 8) {
            const uint32_t l3_id = static_cast<uint32_t>(l3_beg + processed + j);
            float sc = (n_q_vecs_single > 0)
                           ? detail::warp_score_box_block<HD>(
                                 s_Q, n_q_vecs_single, &l3_box_h[l3_id],
                                 (l3_mu_h != nullptr) ? &l3_mu_h[l3_id] : nullptr,
                                 cfg.score_mode, cfg.centroid_weight, lane, head_mu_h)
                           : -1.0e38f;
            if (!isfinite(sc)) sc = -1.0e30f;
            if (lane == 0) {
              s_score[dst_off + j] = sc;
              s_idx[dst_off + j]   = l3_id;
            }
          }
          __syncthreads();
        } else {
          for (int32_t t0 = 0; t0 < q_len; t0 += tok_tile) {
            const int32_t t_end = min(t0 + tok_tile, q_len);
            const int32_t nqv   = detail::load_q_tile_smem<QT, HD>(
                d_q, q_off, t0, t_end, cfg.num_q_heads, h_kv, gqa_ratio,
                has_tree, active_tree_bits, seq_desc_ptr, s_Q, tid);
            for (int32_t j = warp; j < b_cnt; j += 8) {
              const uint32_t l3_id = static_cast<uint32_t>(l3_beg + processed + j);
              float sc = (nqv > 0)
                             ? detail::warp_score_box_block<HD>(
                                   s_Q, nqv, &l3_box_h[l3_id],
                                   (l3_mu_h != nullptr) ? &l3_mu_h[l3_id] : nullptr,
                                   cfg.score_mode, cfg.centroid_weight, lane, head_mu_h)
                             : -1.0e38f;
              if (!isfinite(sc)) sc = -1.0e30f;
              if (lane == 0) {
                if (t0 == 0) {
                  s_score[dst_off + j] = sc;
                  s_idx[dst_off + j]   = l3_id;
                } else {
                  s_score[dst_off + j] = fmaxf(s_score[dst_off + j], sc);
                }
              }
            }
            __syncthreads();
          }
        }

        detail::smem_bitonic_sort_desc_1024(s_score, s_idx, tid);
        processed += b_cnt;
        first_b = false;
      }

      const int32_t k_l3 = min(eff_top_l3, l3_cnt);
      if (tid < k_l3) {
        s_win_l3[tid] = s_idx[tid];
      }
      __syncthreads();

      // -----------------------------------------------------------------------
      // Stage 2: L2 Mid Scan (k_l3 * 16 L2 candidates -> top_l2, middle-filtered!)
      // -----------------------------------------------------------------------
      const uint32_t l2_mid_beg = static_cast<uint32_t>(mid_beg >> kQsa4ML2GroupShift);
      const uint32_t l2_mid_end = static_cast<uint32_t>(
          min(((mid_end - 1) >> kQsa4ML2GroupShift) + 1, n_l2_blks));
      const int32_t  n_mid_l2   = max(0, static_cast<int32_t>(l2_mid_end) - static_cast<int32_t>(l2_mid_beg));
      const int32_t total_l2_cands = k_l3 * kQsa4ML3GroupL2;
      n_l2_scanned = total_l2_cands;

      processed = 0;
      first_b   = true;
      while (processed < total_l2_cands) {
        const int32_t dst_off = first_b ? 0 : 512;
        const int32_t max_b   = first_b ? 1024 : 512;
        const int32_t b_cnt   = min(max_b, total_l2_cands - processed);

        for (int32_t i = dst_off + b_cnt + tid; i < 1024; i += 256) {
          s_score[i] = -1.0e38f;
          s_idx[i]   = 0xFFFFFFFFu;
        }
        __syncthreads();

        if (single_q_tile) {
          for (int32_t j = warp; j < b_cnt; j += 8) {
            const int32_t  g_cand = processed + j;
            const uint32_t parent = s_win_l3[g_cand >> kQsa4ML3GroupShift];
            const uint32_t l2_id  = (parent << kQsa4ML3GroupShift) |
                                    static_cast<uint32_t>(g_cand & (kQsa4ML3GroupL2 - 1));
            const bool valid = (parent != 0xFFFFFFFFu) &&
                               (l2_id >= l2_mid_beg) &&
                               (l2_id <  l2_mid_end);
            float sc = -1.0e38f;
            if (valid && n_q_vecs_single > 0) {
              sc = detail::warp_score_box_block<HD>(
                  s_Q, n_q_vecs_single, &l2_box_h[l2_id],
                  (l2_mu_h != nullptr) ? &l2_mu_h[l2_id] : nullptr,
                  cfg.score_mode, cfg.centroid_weight, lane, head_mu_h);
              if (!isfinite(sc)) sc = -1.0e30f;
            }
            if (lane == 0) {
              s_score[dst_off + j] = sc;
              s_idx[dst_off + j]   = valid ? l2_id : 0xFFFFFFFFu;
            }
          }
          __syncthreads();
        } else {
          for (int32_t t0 = 0; t0 < q_len; t0 += tok_tile) {
            const int32_t t_end = min(t0 + tok_tile, q_len);
            const int32_t nqv   = detail::load_q_tile_smem<QT, HD>(
                d_q, q_off, t0, t_end, cfg.num_q_heads, h_kv, gqa_ratio,
                has_tree, active_tree_bits, seq_desc_ptr, s_Q, tid);
            for (int32_t j = warp; j < b_cnt; j += 8) {
              const int32_t  g_cand = processed + j;
              const uint32_t parent = s_win_l3[g_cand >> kQsa4ML3GroupShift];
              const uint32_t l2_id  = (parent << kQsa4ML3GroupShift) |
                                      static_cast<uint32_t>(g_cand & (kQsa4ML3GroupL2 - 1));
              const bool valid = (parent != 0xFFFFFFFFu) &&
                                 (l2_id >= l2_mid_beg) &&
                                 (l2_id <  l2_mid_end);
              float sc = -1.0e38f;
              if (valid && nqv > 0) {
                sc = detail::warp_score_box_block<HD>(
                    s_Q, nqv, &l2_box_h[l2_id],
                    (l2_mu_h != nullptr) ? &l2_mu_h[l2_id] : nullptr,
                    cfg.score_mode, cfg.centroid_weight, lane, head_mu_h);
                if (!isfinite(sc)) sc = -1.0e30f;
              }
              if (lane == 0) {
                if (t0 == 0) {
                  s_score[dst_off + j] = sc;
                  s_idx[dst_off + j]   = valid ? l2_id : 0xFFFFFFFFu;
                } else {
                  s_score[dst_off + j] = fmaxf(s_score[dst_off + j], sc);
                }
              }
            }
            __syncthreads();
          }
        }

        detail::smem_bitonic_sort_desc_1024(s_score, s_idx, tid);
        processed += b_cnt;
        first_b = false;
      }

      const int32_t k_l2 = min(eff_top_l2, min(total_l2_cands, n_mid_l2));
      if (tid < k_l2) {
        s_win_l2[tid] = s_idx[tid];
      }
      __syncthreads();

      // -----------------------------------------------------------------------
      // Stage 3: L1 Fine Scan (k_l2 * 8 L1 candidates -> top_l1)
      // -----------------------------------------------------------------------
      const int32_t total_l1_cands = k_l2 * kQsa4ML2GroupL1;
      n_l1_scanned = total_l1_cands;

      processed = 0;
      first_b   = true;
      while (processed < total_l1_cands) {
        const int32_t dst_off = first_b ? 0 : 512;
        const int32_t max_b   = first_b ? 1024 : 512;
        const int32_t b_cnt   = min(max_b, total_l1_cands - processed);

        for (int32_t i = dst_off + b_cnt + tid; i < 1024; i += 256) {
          s_score[i] = -1.0e38f;
          s_idx[i]   = 0xFFFFFFFFu;
        }
        __syncthreads();

        if (single_q_tile) {
          for (int32_t j = warp; j < b_cnt; j += 8) {
            const int32_t  g_cand = processed + j;
            const uint32_t parent = s_win_l2[g_cand >> kQsa4ML2GroupShift];
            const uint32_t l1_id  = (parent << kQsa4ML2GroupShift) |
                                    static_cast<uint32_t>(g_cand & (kQsa4ML2GroupL1 - 1));
            const bool valid = (parent != 0xFFFFFFFFu) &&
                               (l1_id >= static_cast<uint32_t>(mid_beg)) &&
                               (l1_id <  static_cast<uint32_t>(mid_end));
            float sc = -1.0e38f;
            if (valid && n_q_vecs_single > 0) {
              sc = detail::warp_score_l1_block<HD>(
                  s_Q, n_q_vecs_single, &l1_key_h[l1_id], lane,
                  head_mu_h, cfg.score_mode, cfg.centroid_weight);
              if (!isfinite(sc)) sc = -1.0e30f;
            }
            if (lane == 0) {
              s_score[dst_off + j] = sc;
              s_idx[dst_off + j]   = valid ? l1_id : 0xFFFFFFFFu;
            }
          }
          __syncthreads();
        } else {
          for (int32_t t0 = 0; t0 < q_len; t0 += tok_tile) {
            const int32_t t_end = min(t0 + tok_tile, q_len);
            const int32_t nqv   = detail::load_q_tile_smem<QT, HD>(
                d_q, q_off, t0, t_end, cfg.num_q_heads, h_kv, gqa_ratio,
                has_tree, active_tree_bits, seq_desc_ptr, s_Q, tid);
            for (int32_t j = warp; j < b_cnt; j += 8) {
              const int32_t  g_cand = processed + j;
              const uint32_t parent = s_win_l2[g_cand >> kQsa4ML2GroupShift];
              const uint32_t l1_id  = (parent << kQsa4ML2GroupShift) |
                                      static_cast<uint32_t>(g_cand & (kQsa4ML2GroupL1 - 1));
              const bool valid = (parent != 0xFFFFFFFFu) &&
                                 (l1_id >= static_cast<uint32_t>(mid_beg)) &&
                                 (l1_id <  static_cast<uint32_t>(mid_end));
              float sc = -1.0e38f;
              if (valid && nqv > 0) {
                sc = detail::warp_score_l1_block<HD>(
                    s_Q, nqv, &l1_key_h[l1_id], lane,
                    head_mu_h, cfg.score_mode, cfg.centroid_weight);
                if (!isfinite(sc)) sc = -1.0e30f;
              }
              if (lane == 0) {
                if (t0 == 0) {
                  s_score[dst_off + j] = sc;
                  s_idx[dst_off + j]   = valid ? l1_id : 0xFFFFFFFFu;
                } else {
                  s_score[dst_off + j] = fmaxf(s_score[dst_off + j], sc);
                }
              }
            }
            __syncthreads();
          }
        }

        detail::smem_bitonic_sort_desc_1024(s_score, s_idx, tid);
        processed += b_cnt;
        first_b = false;
      }

      n_qsa_k = min(eff_top_l1, min(total_l1_cands, n_mid_l1));

      // Opt-in :8086 Participation-Ratio Adaptive Top-K (PR_*; 0 B spills, 0 extra DRAM!)
      if (cfg.enable_pr_topk != 0) {
        if (n_qsa_k > cfg.pr_k_min) {
          float pr_val = 0.0f;
          const int32_t k_eff = strata::coherence::device_detail::block_pr_adaptive_topk_256(
              s_score, n_qsa_k, n_qsa_k,
              cfg.pr_tau, cfg.pr_gamma, cfg.pr_k_min,
              tid, s_pr_scratch, &pr_val);
          n_qsa_k        = k_eff;
          pr_k_eff_out   = k_eff;
          pr_support_out = pr_val;
        } else {
          pr_k_eff_out   = n_qsa_k;
          pr_support_out = static_cast<float>(n_qsa_k);
        }
      }
    }
  }

  // ---------------------------------------------------------------------------
  // Stage 4: Union {sink} U {most-recent local tail} U {valid Orbital forced} U {top-K QSA L1}
  //          Strictly sorted ascending, deduplicated, clamped < n_l1_blks & <= eff_cap!
  // ---------------------------------------------------------------------------
  // s_work.f is no longer needed -> reuse s_work.u (s_union_b) cleanly!

  const int32_t n_sink = sink_end;
  // n_local and eff_orb_cap were clamped up front so n_sink + n_local + n_orb <= eff_cap <= 1024!
  const int32_t n_orb  = min(s_orb_cnt, eff_orb_cap);

  // 4a. Populate mandatory set: sink -> most-recent local tail -> surviving Orbital forced blocks
  for (int32_t i = tid; i < kMaxUnionCap; i += 256) {
    uint32_t v = 0xFFFFFFFFu;
    if (i < n_sink) {
      v = static_cast<uint32_t>(i);
    } else if (i < n_sink + n_local) {
      v = static_cast<uint32_t>(local_beg + (i - n_sink));
    } else if (i < n_sink + n_local + n_orb) {
      v = s_orb_blks[i - n_sink - n_local];
    }
    s_union_a[i] = v;
  }
  __syncthreads();

  detail::smem_bitonic_sort_asc_1024(s_union_a, tid);
  int32_t n_mand = detail::smem_compact_sorted_unique_1024(
      s_union_a, s_union_b, static_cast<uint32_t>(n_l1_blks), tid,
      s_warp_cnt, s_warp_off, &s_chunk_tot);
  if (n_mand > eff_cap) n_mand = eff_cap;

  // 4b. Append highest-scoring distinct QSA blocks up to exact remaining budget (eff_cap - n_mand)
  const int32_t rem_qsa = eff_cap - n_mand;
  int32_t n_final = n_mand;
  if (rem_qsa > 0 && n_qsa_k > 0) {
    // Compact distinct QSA blocks (preserving descending score rank!) in 2 chunks of 256 (max 512)
    int32_t qsa_out = 0;
    for (int32_t chunk = 0; chunk < 2; ++chunk) {
      const int32_t  q_i  = chunk * 256 + tid;
      const uint32_t q_id = (q_i < n_qsa_k) ? s_idx[q_i] : 0xFFFFFFFFu;
      const bool     keep = (q_id < static_cast<uint32_t>(n_l1_blks)) &&
                            !detail::smem_bsearch_u32(s_union_b, n_mand, q_id);
      const uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
      const int32_t  loff = __popc(mask & ((1u << lane) - 1u));
      if (lane == 0) s_warp_cnt[warp] = __popc(mask);
      __syncthreads();
      if (tid == 0) {
        int32_t run = 0;
        #pragma unroll
        for (int32_t w = 0; w < 8; ++w) {
          const int32_t c = s_warp_cnt[w];
          s_warp_off[w] = run;
          run += c;
        }
        s_chunk_tot = run;
      }
      __syncthreads();
      const int32_t w_off    = s_warp_off[warp];
      const int32_t c_tot    = s_chunk_tot;
      const int32_t dst_slot = qsa_out + w_off + loff;
      if (keep && dst_slot < rem_qsa) {
        s_union_b[n_mand + dst_slot] = q_id;
      }
      qsa_out += c_tot;
      __syncthreads();
    }
    n_final = n_mand + min(qsa_out, rem_qsa);
  }

  // 4c. Final ascending bitonic sort + invariant dedup & < n_l1_blks compaction
  for (int32_t i = n_final + tid; i < kMaxUnionCap; i += 256) {
    s_union_b[i] = 0xFFFFFFFFu;
  }
  __syncthreads();

  detail::smem_bitonic_sort_asc_1024(s_union_b, tid);
  int32_t n_out = detail::smem_compact_sorted_unique_1024(
      s_union_b, s_union_a, static_cast<uint32_t>(n_l1_blks), tid,
      s_warp_cnt, s_warp_off, &s_chunk_tot);
  if (n_out > eff_cap) n_out = eff_cap;

  // 4d. Coalesced output write (strict uint32_t!)
  uint32_t* out_ptr = d_sel_blks + static_cast<size_t>(out_row) * static_cast<size_t>(out_cap);
  for (int32_t i = tid; i < n_out; i += 256) {
    out_ptr[i] = s_union_a[i];
  }
  if (tid == 0) {
    d_sel_count[out_row] = n_out;
    if (d_meta_out != nullptr) {
      Qsa4MSelectMeta m{};
      m.sel_count           = n_out;
      m.n_l1_blks           = n_l1_blks;
      m.n_l3_scanned        = n_l3_scanned;
      m.n_l2_scanned        = n_l2_scanned;
      m.n_l1_scanned        = n_l1_scanned;
      m.n_orbital_raw       = s_orb_raw;
      m.n_orbital_accepted  = n_orb;
      m.orbital_status      = s_orb_status;
      m.orbital_seq_seen    = s_orb_seq;
      m.used_dense_fallback = 0;
      m.pr_k_eff            = pr_k_eff_out;
      m.pr_support          = pr_support_out;
      d_meta_out[out_row]   = m;
    }
  }

  detail::pdl_launch_dependents();
}

// =============================================================================
// 6b. GPU Zero-Embedder Pre-RoPE IR Key Semantic Boundary Cut Hook (:8086 Opt-In)
//     Allocates 0 B VRAM when STRATA_QSA_IR_CUT=0 (default OFF).
// =============================================================================

template <int32_t HD = kQsa4MDefaultHeadDim>
struct GlimmerQsa4MIrBoundaryHook {
  strata::coherence::IrBoundaryConfig cfg{};
  strata::coherence::IrSubspaceMask   ir_mask{};
  float*                              d_rho   = nullptr;
  int32_t                             rho_cap = 0;
  bool                                armed   = false;

  bool init_from_config(const Qsa4MConfig& qsa_cfg) noexcept {
    destroy();
    if (!qsa_cfg.is_superluminal_armed() || qsa_cfg.enable_ir_cut == 0) {
      return false;
    }
    cfg         = strata::coherence::IrBoundaryConfig::from_env();
    cfg.enabled = true;
    // Glimmer global layers are full NoPE (rope_dim = 0 => all HD dims in M_IR!)
    ir_mask     = strata::coherence::build_ir_rope_mask(HD, /*rope_dim=*/0, kQsa4ML1Tokens);
    armed       = true;
    return true;
  }

  void destroy() noexcept {
    if (d_rho != nullptr) {
      (void)cudaFree(d_rho);
      d_rho = nullptr;
    }
    rho_cap = 0;
    armed   = false;
  }

  ~GlimmerQsa4MIrBoundaryHook() { destroy(); }
  GlimmerQsa4MIrBoundaryHook() = default;
  GlimmerQsa4MIrBoundaryHook(const GlimmerQsa4MIrBoundaryHook&) = delete;
  GlimmerQsa4MIrBoundaryHook& operator=(const GlimmerQsa4MIrBoundaryHook&) = delete;

  // Compute L1 semantic boundary block cuts over contiguous FP16 NoPE L1 keys
  // `d_l1_keys_h[0..n_l1_blks-1]` via zero-spill `k_ir_key_window_cosine_fp16`.
  IrBoundaryCutResult compute_cuts_from_l1_gpu(
      const GlimmerQsa4MKey<HD>* d_l1_keys_h,
      int32_t                    n_l1_blks,
      cudaStream_t               stream = nullptr) {
    IrBoundaryCutResult out{};
    if (!armed || !cfg.enabled || d_l1_keys_h == nullptr || n_l1_blks <= 0) {
      return out;
    }
    if (n_l1_blks > rho_cap) {
      if (d_rho != nullptr) {
        (void)cudaFree(d_rho);
        d_rho   = nullptr;
        rho_cap = 0;
      }
      if (cudaMalloc(&d_rho, static_cast<size_t>(n_l1_blks) * sizeof(float)) != cudaSuccess) {
        (void)cudaGetLastError();
        return out;
      }
      rho_cap = n_l1_blks;
    }
    const __half* k_fp16 = reinterpret_cast<const __half*>(d_l1_keys_h);
    strata::coherence::k_ir_key_window_cosine_fp16
        <<<static_cast<unsigned>(n_l1_blks), 128u, 0, stream>>>(
            k_fp16, n_l1_blks, HD, cfg.window_w, ir_mask, d_rho);
    if (cudaGetLastError() != cudaSuccess) {
      (void)cudaGetLastError();
      return out;
    }
    std::vector<float> h_rho(static_cast<size_t>(n_l1_blks), 1.0f);
    if (cudaMemcpyAsync(h_rho.data(), d_rho,
                        static_cast<size_t>(n_l1_blks) * sizeof(float),
                        cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) {
      (void)cudaGetLastError();
      return out;
    }
    return detect_ir_boundary_cuts_from_rho(h_rho.data(), n_l1_blks, cfg);
  }
};

// =============================================================================
// 7. NVMe O_DIRECT Cold VMM KV Slab Pager (GlimmerNvmeKvPager)
// =============================================================================

namespace nvme_detail {

// Castagnoli CRC32C (0x82F63B78u) -- slicing-by-8 portable fast table (2 KiB)
// Uses ARMv8 hardware CRC32C instructions when compiled with +crc, exact bit-for-bit match!
struct Crc32cTables {
  uint32_t t[8][256];
  Crc32cTables() noexcept {
    constexpr uint32_t kPoly = 0x82F63B78u;
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t c = i;
      for (int k = 0; k < 8; ++k) {
        c = (c & 1u) ? (kPoly ^ (c >> 1)) : (c >> 1);
      }
      t[0][i] = c;
    }
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t c = t[0][i];
      for (int s = 1; s < 8; ++s) {
        c = t[0][c & 0xFFu] ^ (c >> 8);
        t[s][i] = c;
      }
    }
  }
};

static inline uint32_t crc32c_compute(const void* data, size_t len, uint32_t init_crc = 0u) noexcept {
  const uint8_t* p = static_cast<const uint8_t*>(data);
  uint32_t crc = ~init_crc;

#if defined(__ARM_FEATURE_CRC32)
  while (len >= 8) {
    uint64_t v = 0;
    std::memcpy(&v, p, 8);
    crc = __builtin_arm_crc32cd(crc, v);
    p += 8;
    len -= 8;
  }
  while (len > 0) {
    crc = __builtin_arm_crc32cb(crc, *p++);
    --len;
  }
#else
  static const Crc32cTables kTbl{};
  while (len >= 8) {
    uint32_t lo = 0, hi = 0;
    std::memcpy(&lo, p, 4);
    std::memcpy(&hi, p + 4, 4);
    crc ^= lo;
    crc = kTbl.t[7][ crc        & 0xFFu] ^
          kTbl.t[6][(crc >>  8) & 0xFFu] ^
          kTbl.t[5][(crc >> 16) & 0xFFu] ^
          kTbl.t[4][(crc >> 24) & 0xFFu] ^
          kTbl.t[3][ hi         & 0xFFu] ^
          kTbl.t[2][(hi  >>  8) & 0xFFu] ^
          kTbl.t[1][(hi  >> 16) & 0xFFu] ^
          kTbl.t[0][(hi  >> 24) & 0xFFu];
    p += 8;
    len -= 8;
  }
  while (len > 0) {
    crc = kTbl.t[0][(crc ^ *p++) & 0xFFu] ^ (crc >> 8);
    --len;
  }
#endif
  return ~crc;
}

}  // namespace nvme_detail

// 64B per-slab metadata header (stored at byte 0 of a 4096B O_DIRECT header page)
struct alignas(64) GlimmerNvmeSlabHeader {
  uint32_t magic;           // [0]  kNvmeSlabMagic (0x47513453u, "GQ4S")
  uint32_t tier_magic;      // [4]  kQsa4MTierMagic (0x4F524253u, "ORBS")
  int32_t  slot_id;         // [8]  Owning KV slot ID
  uint32_t slab_idx;        // [12] Slab index within slot
  uint64_t tier_hash;       // [16] :8086 tier_commit_hash (must be non-zero & match)
  uint32_t payload_bytes;   // [24] Must equal GlimmerNvmeKvPager::kSlabBytes (2 MiB)
  uint32_t crc32c;          // [28] CRC32C of 2 MiB payload
  uint64_t generation;      // [32] Monotonic write generation for this (slot_id, slab_idx)
  uint32_t header_crc32c;   // [40] CRC32C of bytes [0..40) of this header
  uint32_t reserved[5];     // [44..63] Zero-padded to 64B
};
static_assert(sizeof(GlimmerNvmeSlabHeader) == 64, "GlimmerNvmeSlabHeader must be 64B");

enum class PagerStatus : int32_t {
  OK               = 0,
  ALREADY_RESIDENT = 1,
  NOT_SPILLED      = 2,
  IO_ERROR         = 3,
  CORRUPT_CRC      = 4,
  INVALID_ARG      = 5,
};

enum class VmmResidencyPolicy : uint8_t {
  PURE_LRU        = 0u,
  SINK_IMPORTANCE = 1u,
};

struct GlimmerNvmePagerConfig {
  std::string        dir_path              = "/tmp";
  uint32_t           tier_magic            = 0u;              // Fail-closed: must be kQsa4MTierMagic (:8086)
  uint64_t           tier_hash             = 0ULL;            // Fail-closed: must be non-zero (:8086)
  size_t             max_disk_bytes        = 24ULL << 30;     // Bounded max disk footprint (24 GiB default, > 4M toks)
  size_t             max_hot_slabs         = 256;             // Hot resident VMM slab budget for residency tracking
  size_t             bytes_per_l1_blk      = kGlimmer15Nvfp4BytesPerL1Blk; // 3,744 B/tok * 32 toks
  uint32_t           max_l1_blks           = static_cast<uint32_t>(kQsa4MMaxL1Blks); // 4M default; 100M for narmer-orbital
  bool               try_o_direct          = true;            // Request O_DIRECT (0B Linux page-cache pollution)
  bool               unlink_on_destroy     = true;            // Unlink immediately after open() -> anonymous open fd!
  bool               check_disk_free_space = false;           // Fail-closed statvfs check before creating backing file
  size_t             min_free_bytes        = 0u;              // 0 => require max_disk_bytes when check_disk_free_space=true
  VmmResidencyPolicy residency_policy      = VmmResidencyPolicy::SINK_IMPORTANCE;

  static constexpr uint64_t cold_nvfp4_raw_bytes(uint64_t n_tokens) noexcept {
    return n_tokens * static_cast<uint64_t>(kGlimmer15Nvfp4BytesPerTok);
  }
  static constexpr uint64_t cold_nvfp4_slab_disk_bytes(uint64_t n_tokens) noexcept {
    constexpr uint64_t kSlabB = 2ULL << 20;
    constexpr uint64_t kStride = 4096ULL + kSlabB;
    const uint64_t raw = cold_nvfp4_raw_bytes(n_tokens);
    const uint64_t slabs = (raw + kSlabB - 1ULL) / kSlabB;
    return slabs * kStride;
  }
  static constexpr uint64_t cold_nvfp4_l1_aligned_disk_bytes(uint64_t n_tokens) noexcept {
    constexpr uint64_t kSlabB = 2ULL << 20;
    constexpr uint64_t kStride = 4096ULL + kSlabB;
    constexpr uint64_t kBlksPerSlab = kSlabB / static_cast<uint64_t>(kGlimmer15Nvfp4BytesPerL1Blk); // 17
    const uint64_t l1_blks = (n_tokens + static_cast<uint64_t>(kQsa4ML1Tokens) - 1ULL) /
                             static_cast<uint64_t>(kQsa4ML1Tokens);
    const uint64_t slabs = (l1_blks + kBlksPerSlab - 1ULL) / kBlksPerSlab;
    return slabs * kStride;
  }

  static GlimmerNvmePagerConfig superluminal_8086(
      const std::string& dir,
      uint64_t           commit_hash,
      size_t             max_disk = (24ULL << 30),
      size_t             hot_cap  = 256,
      size_t             l1_bytes = kGlimmer15Nvfp4BytesPerL1Blk,
      VmmResidencyPolicy policy   = VmmResidencyPolicy::SINK_IMPORTANCE) {
    GlimmerNvmePagerConfig c{};
    c.dir_path          = dir;
    c.tier_magic        = (commit_hash != 0ULL) ? kQsa4MTierMagic : 0u;
    c.tier_hash         = commit_hash;
    c.max_disk_bytes    = max_disk;
    c.max_hot_slabs     = hot_cap;
    c.bytes_per_l1_blk  = l1_bytes;
    c.max_l1_blks       = static_cast<uint32_t>(kQsa4MMaxL1Blks);
    c.try_o_direct      = true;
    c.unlink_on_destroy = true;
    c.residency_policy  = policy;
    return c;
  }

  static GlimmerNvmePagerConfig superluminal_8086_100m(
      const std::string& dir,
      uint64_t           commit_hash,
      size_t             max_disk = static_cast<size_t>(cold_nvfp4_l1_aligned_disk_bytes(static_cast<uint64_t>(kQsa100MMaxCtx))),
      size_t             hot_cap  = 256,
      bool               enforce_free_space = true,
      size_t             min_free_override  = 0u,
      VmmResidencyPolicy policy   = VmmResidencyPolicy::SINK_IMPORTANCE) {
    GlimmerNvmePagerConfig c = superluminal_8086(
        dir, commit_hash, max_disk, hot_cap, kGlimmer15Nvfp4BytesPerL1Blk, policy);
    c.max_l1_blks           = kQsa100MMaxL1Blks;
    c.check_disk_free_space = enforce_free_space;
    c.min_free_bytes        = min_free_override;
    return c;
  }
};

struct GlimmerNvmePagerStats {
  uint64_t slabs_spilled          = 0;
  uint64_t slabs_prefetched       = 0;
  uint64_t bytes_written          = 0;
  uint64_t bytes_read             = 0;
  uint64_t crc_or_header_errors   = 0;
  uint64_t io_errors              = 0;
  uint64_t disk_full_rejects      = 0;
  uint64_t sink_evictions_avoided = 0;
  uint64_t score_guided_evictions = 0;
  bool     used_o_direct          = false;
};

class GlimmerNvmeKvPager {
 public:
  static constexpr size_t kSlabBytes           = 2ULL << 20;  // 2 MiB VMM KV slab
  static constexpr size_t kDirectAlign         = 4096ULL;     // 4 KiB O_DIRECT alignment
  static constexpr size_t kSlabHeaderPageBytes = 4096ULL;     // 4 KiB header page (64B header + pad)
  static constexpr size_t kSlabDiskStride      = kSlabHeaderPageBytes + kSlabBytes;  // 2,101,248 B

  GlimmerNvmeKvPager() = default;
  ~GlimmerNvmeKvPager() { destroy(); }
  GlimmerNvmeKvPager(const GlimmerNvmeKvPager&) = delete;
  GlimmerNvmeKvPager& operator=(const GlimmerNvmeKvPager&) = delete;

  bool init(const GlimmerNvmePagerConfig& cfg) {
    std::lock_guard<std::mutex> lk(mu_);
    destroy_locked();
#if !defined(__linux__) && !defined(__unix__)
    (void)cfg;
    return false;
#else
    // Strict :8085 Fail-Closed Gate: never open/create NVMe pager without :8086 magic + hash!
    if (cfg.tier_magic != kQsa4MTierMagic || cfg.tier_hash == 0ULL) {
      return false;
    }
    if (cfg.max_disk_bytes < kSlabDiskStride || cfg.dir_path.empty()) {
      return false;
    }

    // Ensure directory exists (0700) and verify it is an accessible directory (fail closed on error)
    if (::mkdir(cfg.dir_path.c_str(), 0700) != 0 && errno != EEXIST) {
      return false;
    }
    struct stat dir_st{};
    if (::stat(cfg.dir_path.c_str(), &dir_st) != 0 || !S_ISDIR(dir_st.st_mode)) {
      return false;
    }

    if (cfg.check_disk_free_space) {
      const uint64_t req_free = static_cast<uint64_t>(
          (cfg.min_free_bytes > 0u) ? cfg.min_free_bytes : cfg.max_disk_bytes);
      uint64_t avail = 0ULL;
      if (!query_free_space_bytes(cfg.dir_path.c_str(), avail) || avail < req_free) {
        return false;
      }
    }

    cfg_            = cfg;
    if (cfg_.max_l1_blks == 0u) {
      cfg_.max_l1_blks = static_cast<uint32_t>(kQsa4MMaxL1Blks);
    }
    if (const char* env_pol = std::getenv("NEUTR_VMM_RESIDENCY_POLICY")) {
      if (env_pol[0] != '\0') {
        if (std::strcmp(env_pol, "lru") == 0 ||
            std::strcmp(env_pol, "LRU") == 0 ||
            std::strcmp(env_pol, "pure_lru") == 0 ||
            std::strcmp(env_pol, "0") == 0) {
          cfg_.residency_policy = VmmResidencyPolicy::PURE_LRU;
        } else if (std::strcmp(env_pol, "sink_importance") == 0 ||
                   std::strcmp(env_pol, "SINK_IMPORTANCE") == 0 ||
                   std::strcmp(env_pol, "1") == 0) {
          cfg_.residency_policy = VmmResidencyPolicy::SINK_IMPORTANCE;
        }
      }
    }
    max_disk_slots_ = cfg_.max_disk_bytes / kSlabDiskStride;
    if (max_disk_slots_ == 0) return false;

    // Allocate 4096B-aligned bounce buffer (4 KiB header page + 2 MiB payload) via posix_memalign
    void* raw_buf = nullptr;
    if (::posix_memalign(&raw_buf, kDirectAlign, kSlabDiskStride) != 0 || raw_buf == nullptr) {
      return false;
    }
    bounce_buf_ = static_cast<uint8_t*>(raw_buf);
    std::memset(bounce_buf_, 0, kSlabHeaderPageBytes);

    // Unique backing file name (0600 perms, O_EXCL | O_NOFOLLOW)
    static std::atomic<uint64_t> s_nonce{1};
    const uint64_t nonce = s_nonce.fetch_add(1, std::memory_order_relaxed);
    char fname[128];
    std::snprintf(fname, sizeof(fname), "/glimmer_qsa4m_nvme_%ld_%llu.slab",
                  static_cast<long>(::getpid()),
                  static_cast<unsigned long long>(nonce));
    file_path_ = cfg_.dir_path + std::string(fname);

    int base_flags = O_RDWR | O_CREAT | O_EXCL;
#ifdef O_NOFOLLOW
    base_flags |= O_NOFOLLOW;
#endif
#ifdef O_CLOEXEC
    base_flags |= O_CLOEXEC;
#endif

    used_o_direct_ = false;
#ifdef O_DIRECT
    if (cfg_.try_o_direct) {
      fd_ = ::open(file_path_.c_str(), base_flags | O_DIRECT, 0600);
      if (fd_ >= 0) {
        used_o_direct_ = true;
      } else if (errno == EINVAL || errno == EOPNOTSUPP || errno == EPERM) {
        // Graceful fallback for tmpfs / filesystems that reject O_DIRECT at open()
        fd_ = ::open(file_path_.c_str(), base_flags, 0600);
        used_o_direct_ = false;
      }
    } else {
      fd_ = ::open(file_path_.c_str(), base_flags, 0600);
    }
#else
    fd_ = ::open(file_path_.c_str(), base_flags, 0600);
#endif

    if (fd_ < 0) {
      std::free(bounce_buf_);
      bounce_buf_ = nullptr;
      file_path_.clear();
      return false;
    }

    // Immediately unlink spill file after open() -> anonymous open fd!
    // Guarantees zero plaintext KV remains on disk even after SIGKILL/crash.
    unlinked_ = false;
    bool keep_file = false;
    if (const char* ev_keep = std::getenv("STRATA_NARMER_KEEP_NVME_FILE")) {
      keep_file = (ev_keep[0] == '1' && ev_keep[1] == '\0');
    }
    if (cfg_.unlink_on_destroy && !keep_file) {
      if (::unlink(file_path_.c_str()) == 0) {
        unlinked_ = true;
      }
    }

    stats_               = GlimmerNvmePagerStats{};
    stats_.used_o_direct = used_o_direct_;
    next_disk_slot_      = 0;
    next_gen_            = 1;
    initialized_         = true;
    return true;
#endif
  }

  void destroy() {
    std::lock_guard<std::mutex> lk(mu_);
    destroy_locked();
  }

  bool is_initialized() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return initialized_;
  }
  bool used_o_direct() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return used_o_direct_;
  }
  std::string file_path() const {
    std::lock_guard<std::mutex> lk(mu_);
    return file_path_;
  }
  GlimmerNvmePagerStats stats() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return stats_;
  }
  size_t hot_slab_count() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return hot_lru_.size();
  }
  size_t max_disk_slots() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return max_disk_slots_;
  }
  int backing_fd() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return fd_;
  }
  VmmResidencyPolicy residency_policy() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return cfg_.residency_policy;
  }
  void set_residency_policy(VmmResidencyPolicy policy) noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    cfg_.residency_policy = policy;
  }

  // Thread-safe EMA importance update (strictly alpha = 0, zero age multiplier):
  //   importance_score = decay * importance_score + score
  void record_slab_importance(
      int32_t  slot_id,
      uint32_t slab_idx,
      float    score,
      float    decay = 0.875f) noexcept {
    if (slot_id < 0) return;
    if (!std::isfinite(score) || score < 0.0f) score = 0.0f;
    if (!std::isfinite(decay)) decay = 0.875f;
    if (decay < 0.0f) decay = 0.0f;
    if (decay > 1.0f) decay = 1.0f;
    std::lock_guard<std::mutex> lk(mu_);
    auto it = slabs_.find(pack_key(slot_id, slab_idx));
    if (it == slabs_.end()) return;
    it->second.importance_score = decay * it->second.importance_score + score;
    ++it->second.touch_count;
  }

  float slab_importance(int32_t slot_id, uint32_t slab_idx) const noexcept {
    if (slot_id < 0) return 0.0f;
    std::lock_guard<std::mutex> lk(mu_);
    auto it = slabs_.find(pack_key(slot_id, slab_idx));
    return (it != slabs_.end()) ? it->second.importance_score : 0.0f;
  }

  // Mark a 2 MiB slab as resident in hot VMM RAM (updates LRU MRU position and clears `spilled`
  // so stale on-disk copies can NEVER overwrite newer GPU KV!).
  void mark_resident(int32_t slot_id, uint32_t slab_idx) {
    if (slot_id < 0) return;
    std::lock_guard<std::mutex> lk(mu_);
    const uint64_t key = pack_key(slot_id, slab_idx);
    auto it = slabs_.find(key);
    if (it == slabs_.end()) {
      hot_lru_.push_front(key);
      SlabEntry e{};
      e.resident         = true;
      e.spilled          = false;
      e.importance_score = 0.0f;
      e.touch_count      = 1u;
      e.lru_it           = hot_lru_.begin();
      slabs_.emplace(key, e);
    } else {
      if (it->second.resident) {
        hot_lru_.splice(hot_lru_.begin(), hot_lru_, it->second.lru_it);
      } else {
        hot_lru_.push_front(key);
        it->second.lru_it   = hot_lru_.begin();
        it->second.resident = true;
      }
      it->second.spilled = false;
      ++it->second.touch_count;
    }
  }

  bool is_resident(int32_t slot_id, uint32_t slab_idx) const {
    if (slot_id < 0) return false;
    std::lock_guard<std::mutex> lk(mu_);
    auto it = slabs_.find(pack_key(slot_id, slab_idx));
    return (it != slabs_.end()) && it->second.resident;
  }

  bool is_spilled(int32_t slot_id, uint32_t slab_idx) const {
    if (slot_id < 0) return false;
    std::lock_guard<std::mutex> lk(mu_);
    auto it = slabs_.find(pack_key(slot_id, slab_idx));
    return (it != slabs_.end()) && it->second.spilled;
  }

  bool needs_eviction() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return hot_lru_.size() > cfg_.max_hot_slabs;
  }

  // Score-Aware Sink-0 + Active-Tail Residency victim selector (alpha = 0):
  //   - PURE_LRU: returns hot_lru_.back() directly.
  //   - SINK_IMPORTANCE:
  //       1. Protects slab_idx == 0 (Sink-32 attention-sink slab) AND each slot's
  //          highest resident slab_idx (active recent tail slab) whenever ANY
  //          non-sink, non-tail resident slab exists.
  //       2. Among eligible middle slabs, selects the slab with minimum
  //          importance_score, breaking ties by oldest LRU.
  //       3. Falls back cleanly to non-sink slabs, then hot_lru_.back() only if
  //          all resident slabs are sink slabs (never deadlocks).
  bool peek_eviction_victim(int32_t& out_slot_id, uint32_t& out_slab_idx) const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    if (hot_lru_.empty()) return false;

    const uint64_t lru_back_key = hot_lru_.back();
    if (cfg_.residency_policy == VmmResidencyPolicy::PURE_LRU) {
      out_slot_id  = static_cast<int32_t>(static_cast<uint32_t>(lru_back_key >> 32));
      out_slab_idx = static_cast<uint32_t>(lru_back_key & 0xFFFFFFFFULL);
      return true;
    }

    // Track highest resident slab_idx per slot (active recent tail protection, zero heap allocs).
    uint32_t max_slab_fast[kQsa4MMaxSlots];
    bool     has_slot_fast[kQsa4MMaxSlots];
    for (int32_t i = 0; i < kQsa4MMaxSlots; ++i) {
      max_slab_fast[i] = 0u;
      has_slot_fast[i] = false;
    }
    for (uint64_t k : hot_lru_) {
      const int32_t  s   = static_cast<int32_t>(static_cast<uint32_t>(k >> 32));
      const uint32_t idx = static_cast<uint32_t>(k & 0xFFFFFFFFULL);
      if (s >= 0 && s < kQsa4MMaxSlots) {
        if (!has_slot_fast[s] || idx > max_slab_fast[s]) {
          max_slab_fast[s] = idx;
          has_slot_fast[s] = true;
        }
      }
    }

    auto max_slab_for_slot = [&](int32_t s) noexcept -> uint32_t {
      if (s >= 0 && s < kQsa4MMaxSlots && has_slot_fast[s]) {
        return max_slab_fast[s];
      }
      uint32_t best = 0u;
      for (uint64_t k : hot_lru_) {
        const int32_t ks = static_cast<int32_t>(static_cast<uint32_t>(k >> 32));
        if (ks == s) {
          const uint32_t kidx = static_cast<uint32_t>(k & 0xFFFFFFFFULL);
          if (kidx > best) best = kidx;
        }
      }
      return best;
    };

    bool     has_mid   = false;
    uint64_t best_mid  = lru_back_key;
    uint64_t first_mid = 0ULL;
    float    sc_mid    = FLT_MAX;

    bool     has_tail   = false;
    uint64_t best_tail  = lru_back_key;
    uint64_t first_tail = 0ULL;
    float    sc_tail    = FLT_MAX;

    bool     has_sink   = false;
    uint64_t best_sink  = lru_back_key;
    uint64_t first_sink = 0ULL;
    float    sc_sink    = FLT_MAX;

    // Iterate oldest LRU (rbegin) -> newest MRU (rend): strict `<` breaks ties by oldest LRU.
    for (auto rit = hot_lru_.rbegin(); rit != hot_lru_.rend(); ++rit) {
      const uint64_t k   = *rit;
      const int32_t  s   = static_cast<int32_t>(static_cast<uint32_t>(k >> 32));
      const uint32_t idx = static_cast<uint32_t>(k & 0xFFFFFFFFULL);
      auto sit = slabs_.find(k);
      const float sc = (sit != slabs_.end()) ? sit->second.importance_score : 0.0f;

      const bool is_sink = (idx == 0u);
      const bool is_tail = (idx == max_slab_for_slot(s));

      if (!is_sink && !is_tail) {
        if (!has_mid) {
          has_mid   = true;
          first_mid = k;
          best_mid  = k;
          sc_mid    = sc;
        } else if (sc < sc_mid) {
          best_mid = k;
          sc_mid   = sc;
        }
      } else if (!is_sink) {
        if (!has_tail) {
          has_tail   = true;
          first_tail = k;
          best_tail  = k;
          sc_tail    = sc;
        } else if (sc < sc_tail) {
          best_tail = k;
          sc_tail   = sc;
        }
      } else {
        if (!has_sink) {
          has_sink   = true;
          first_sink = k;
          best_sink  = k;
          sc_sink    = sc;
        } else if (sc < sc_sink) {
          best_sink = k;
          sc_sink   = sc;
        }
      }
    }

    uint64_t chosen = lru_back_key;
    uint64_t oldest_in_tier = lru_back_key;
    if (has_mid) {
      chosen = best_mid;
      oldest_in_tier = first_mid;
    } else if (has_tail) {
      chosen = best_tail;
      oldest_in_tier = first_tail;
    } else if (has_sink) {
      chosen = best_sink;
      oldest_in_tier = first_sink;
    }

    const uint32_t lru_back_slab = static_cast<uint32_t>(lru_back_key & 0xFFFFFFFFULL);
    const uint32_t chosen_slab   = static_cast<uint32_t>(chosen & 0xFFFFFFFFULL);
    if (lru_back_slab == 0u && chosen_slab != 0u) {
      ++stats_.sink_evictions_avoided;
    }
    if (chosen != oldest_in_tier || (chosen != lru_back_key && lru_back_slab != 0u)) {
      ++stats_.score_guided_evictions;
    }

    out_slot_id  = static_cast<int32_t>(static_cast<uint32_t>(chosen >> 32));
    out_slab_idx = chosen_slab;
    return true;
  }

  bool peek_lru_victim(int32_t& out_slot_id, uint32_t& out_slab_idx) const noexcept {
    return peek_eviction_victim(out_slot_id, out_slab_idx);
  }

  static bool query_free_space_bytes(const char* dir_path, uint64_t& out_avail_bytes) noexcept {
    out_avail_bytes = 0ULL;
#if !defined(__linux__) && !defined(__unix__)
    (void)dir_path;
    return false;
#else
    if (!dir_path || dir_path[0] == '\0') return false;
    struct statvfs vfs{};
    if (::statvfs(dir_path, &vfs) != 0) return false;
    const uint64_t bsize = static_cast<uint64_t>(vfs.f_frsize ? vfs.f_frsize : vfs.f_bsize);
    const uint64_t bavail = static_cast<uint64_t>(vfs.f_bavail);
    if (bsize == 0ULL) return false;
    if (bavail > UINT64_MAX / bsize) {
      out_avail_bytes = UINT64_MAX;
    } else {
      out_avail_bytes = bavail * bsize;
    }
    return true;
#endif
  }

  static bool slab_disk_offset(uint64_t dslot, off_t& out_off) noexcept {
    constexpr uint64_t kMaxOff = static_cast<uint64_t>(INT64_MAX);
    constexpr uint64_t kStride = static_cast<uint64_t>(kSlabDiskStride);
    if (dslot > (kMaxOff / kStride)) return false;
    const uint64_t off_u64 = dslot * kStride;
    if (off_u64 > (kMaxOff - kStride)) return false;
    out_off = static_cast<off_t>(off_u64);
    return true;
  }

  // Spill one 2 MiB host slab directly to NVMe O_DIRECT with 64B CRC32C-verified header.
  // Shares the exact same on-disk format, header, CRC32C, and fallback path as `spill_slab`.
  bool spill_slab_host(
      int32_t     slot_id,
      uint32_t    slab_idx,
      const void* host_ptr) {
#if !defined(__linux__) && !defined(__unix__)
    (void)slot_id; (void)slab_idx; (void)host_ptr;
    return false;
#else
    std::lock_guard<std::mutex> lk(mu_);
    if (!initialized_ || fd_ < 0 || bounce_buf_ == nullptr || host_ptr == nullptr || slot_id < 0) {
      return false;
    }

    const uint64_t key = pack_key(slot_id, slab_idx);
    auto it = slabs_.find(key);
    uint64_t dslot = 0;
    bool allocated_new_disk_slot = false;

    if (it != slabs_.end() && it->second.has_disk_slot) {
      dslot = it->second.disk_slot;
    } else {
      if (!alloc_disk_slot(dslot)) {
        ++stats_.disk_full_rejects;
        return false;
      }
      allocated_new_disk_slot = true;
    }

    std::memcpy(bounce_buf_ + kSlabHeaderPageBytes, host_ptr, kSlabBytes);
    return commit_bounce_slab_locked(it, key, slot_id, slab_idx, dslot, allocated_new_disk_slot);
#endif
  }

  // Spill one 2 MiB GPU VMM KV slab to NVMe O_DIRECT with 64B CRC32C-verified header.
  bool spill_slab(
      int32_t      slot_id,
      uint32_t     slab_idx,
      const void*  device_ptr,
      cudaStream_t stream = nullptr) {
#if !defined(__linux__) && !defined(__unix__)
    (void)slot_id; (void)slab_idx; (void)device_ptr; (void)stream;
    return false;
#else
    std::lock_guard<std::mutex> lk(mu_);
    if (!initialized_ || fd_ < 0 || bounce_buf_ == nullptr || device_ptr == nullptr || slot_id < 0) {
      return false;
    }

    const uint64_t key = pack_key(slot_id, slab_idx);
    auto it = slabs_.find(key);
    uint64_t dslot = 0;
    bool allocated_new_disk_slot = false;

    if (it != slabs_.end() && it->second.has_disk_slot) {
      dslot = it->second.disk_slot;
    } else {
      if (!alloc_disk_slot(dslot)) {
        ++stats_.disk_full_rejects;
        return false;
      }
      allocated_new_disk_slot = true;
    }

    // Copy 2 MiB device slab into 4096B-aligned bounce buffer payload region
    uint8_t* payload_dst = bounce_buf_ + kSlabHeaderPageBytes;
    cudaError_t ce = cudaMemcpyAsync(
        payload_dst, device_ptr, kSlabBytes, cudaMemcpyDeviceToHost, stream);
    if (ce == cudaSuccess) {
      ce = (stream != nullptr) ? cudaStreamSynchronize(stream) : cudaDeviceSynchronize();
    }
    if (ce != cudaSuccess) {
      if (allocated_new_disk_slot) free_disk_slots_.push_back(dslot);
      ++stats_.io_errors;
      return false;
    }

    return commit_bounce_slab_locked(it, key, slot_id, slab_idx, dslot, allocated_new_disk_slot);
#endif
  }

  // Explicit-status host prefetch of one 2 MiB cold KV slab from NVMe (CRC32C-verified).
  // Does not evict/overwrite caller's LRU residency decision; caller manages host cache.
  PagerStatus prefetch_slab_host_status(
      int32_t  slot_id,
      uint32_t slab_idx,
      void*    host_ptr) {
#if !defined(__linux__) && !defined(__unix__)
    (void)slot_id; (void)slab_idx; (void)host_ptr;
    return PagerStatus::IO_ERROR;
#else
    std::lock_guard<std::mutex> lk(mu_);
    if (!initialized_ || fd_ < 0 || bounce_buf_ == nullptr || host_ptr == nullptr || slot_id < 0) {
      return PagerStatus::INVALID_ARG;
    }
    const uint64_t key = pack_key(slot_id, slab_idx);
    auto it = slabs_.find(key);
    if (it == slabs_.end() || !it->second.spilled || !it->second.has_disk_slot) {
      return PagerStatus::NOT_SPILLED;
    }
    const PagerStatus st = read_verify_bounce_slab_locked(it, slot_id, slab_idx);
    if (st != PagerStatus::OK) return st;
    std::memcpy(host_ptr, bounce_buf_ + kSlabHeaderPageBytes, kSlabBytes);
    ++it->second.touch_count;
    ++stats_.slabs_prefetched;
    stats_.bytes_read += kSlabDiskStride;
    return PagerStatus::OK;
#endif
  }

  // Explicit-status prefetch of one 2 MiB cold KV slab from NVMe back to GPU VMM memory.
  // Fail-closed: refuses ALREADY_RESIDENT / NOT_SPILLED cleanly, verifies header CRC, magic,
  // tier_magic, tier_hash, slot_id, slab_idx, generation, and full 2 MiB payload CRC32C
  // BEFORE touching device_ptr, and clears `spilled` on success!
  PagerStatus prefetch_slab_status(
      int32_t      slot_id,
      uint32_t     slab_idx,
      void*        device_ptr,
      cudaStream_t stream = nullptr) {
#if !defined(__linux__) && !defined(__unix__)
    (void)slot_id; (void)slab_idx; (void)device_ptr; (void)stream;
    return PagerStatus::IO_ERROR;
#else
    std::lock_guard<std::mutex> lk(mu_);
    if (!initialized_ || fd_ < 0 || bounce_buf_ == nullptr || device_ptr == nullptr || slot_id < 0) {
      return PagerStatus::INVALID_ARG;
    }

    const uint64_t key = pack_key(slot_id, slab_idx);
    auto it = slabs_.find(key);
    if (it == slabs_.end()) {
      return PagerStatus::NOT_SPILLED;
    }
    if (it->second.resident) {
      return PagerStatus::ALREADY_RESIDENT;
    }
    if (!it->second.spilled || !it->second.has_disk_slot) {
      return PagerStatus::NOT_SPILLED;
    }

    const PagerStatus st = read_verify_bounce_slab_locked(it, slot_id, slab_idx);
    if (st != PagerStatus::OK) return st;

    const uint8_t* payload_src = bounce_buf_ + kSlabHeaderPageBytes;
    // Verified bit-exact! DMA payload back into GPU device_ptr
    cudaError_t ce = cudaMemcpyAsync(
        device_ptr, payload_src, kSlabBytes, cudaMemcpyHostToDevice, stream);
    if (ce == cudaSuccess) {
      ce = (stream != nullptr) ? cudaStreamSynchronize(stream) : cudaDeviceSynchronize();
    }
    if (ce != cudaSuccess) {
      ++stats_.io_errors;
      return PagerStatus::IO_ERROR;
    }

    // Promote slab to MRU resident in hot table AND clear `spilled` so it can never be
    // overwritten by a stale disk copy on a repeat prefetch!
    hot_lru_.push_front(key);
    it->second.lru_it   = hot_lru_.begin();
    it->second.resident = true;
    it->second.spilled  = false;
    ++it->second.touch_count;

    ++stats_.slabs_prefetched;
    stats_.bytes_read += kSlabDiskStride;
    return PagerStatus::OK;
#endif
  }

  // Backwards-friendly bool wrapper around `prefetch_slab_status` with optional out-param
  // so callers cleanly distinguish ALREADY_RESIDENT / NOT_SPILLED from CORRUPT_CRC.
  bool prefetch_slab(
      int32_t      slot_id,
      uint32_t     slab_idx,
      void*        device_ptr,
      cudaStream_t stream     = nullptr,
      PagerStatus* out_status = nullptr) {
    const PagerStatus st = prefetch_slab_status(slot_id, slab_idx, device_ptr, stream);
    if (out_status != nullptr) *out_status = st;
    return st == PagerStatus::OK;
  }

  // Map selected L1 blocks (32 toks each) to sorted, deduplicated 2 MiB slab indices
  // that are actually `spilled && !resident` (overflow-safe uint64_t arithmetic!).
  std::vector<uint32_t> plan_prefetch_for_sel_blks(
      const uint32_t* sel_blks,
      int32_t         n_sel,
      int32_t         slot_id          = 0,
      size_t          bytes_per_l1_blk = 0) const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<uint32_t> needed;
    if (!initialized_ || sel_blks == nullptr || n_sel <= 0 || slot_id < 0) return needed;

    const uint64_t blk_bytes = static_cast<uint64_t>(
        (bytes_per_l1_blk > 0) ? bytes_per_l1_blk : cfg_.bytes_per_l1_blk);
    if (blk_bytes == 0ULL) return needed;

    const uint64_t max_b_no_ovf = (UINT64_MAX - blk_bytes) / blk_bytes;

    const uint64_t max_l1 = static_cast<uint64_t>(
        (cfg_.max_l1_blks > 0u) ? cfg_.max_l1_blks : static_cast<uint32_t>(kQsa4MMaxL1Blks));
    needed.reserve(static_cast<size_t>(n_sel));
    for (int32_t i = 0; i < n_sel; ++i) {
      const uint64_t b = static_cast<uint64_t>(sel_blks[i]);
      if (b >= max_l1) continue;
      if (b > max_b_no_ovf) continue;
      const uint64_t byte_beg   = b * blk_bytes;
      const uint64_t byte_end   = byte_beg + blk_bytes - 1ULL;
      const uint64_t s_beg64    = byte_beg / kSlabBytes;
      const uint64_t s_end_excl = (byte_end / kSlabBytes) + 1ULL;
      if (s_beg64 > static_cast<uint64_t>(UINT32_MAX)) continue;
      const uint64_t s_cap_excl =
          std::min<uint64_t>(s_end_excl, static_cast<uint64_t>(UINT32_MAX) + static_cast<uint64_t>(1));
      for (uint64_t s = s_beg64; s < s_cap_excl; ++s) {
        const uint32_t s32 = static_cast<uint32_t>(s);
        auto it = slabs_.find(pack_key(slot_id, s32));
        if (it != slabs_.end() && it->second.spilled && !it->second.resident) {
          needed.push_back(s32);
        }
      }
    }
    std::sort(needed.begin(), needed.end());
    needed.erase(std::unique(needed.begin(), needed.end()), needed.end());
    return needed;
  }

  // Release all hot & disk tracking for a completed slot, recycling its disk slots
  void evict_slot(int32_t slot_id) {
    if (slot_id < 0) return;
    std::lock_guard<std::mutex> lk(mu_);
    for (auto it = slabs_.begin(); it != slabs_.end(); ) {
      const int32_t s = static_cast<int32_t>(static_cast<uint32_t>(it->first >> 32));
      if (s == slot_id) {
        if (it->second.resident) {
          hot_lru_.erase(it->second.lru_it);
        }
        if (it->second.has_disk_slot) {
          free_disk_slots_.push_back(it->second.disk_slot);
        }
        it = slabs_.erase(it);
      } else {
        ++it;
      }
    }
  }

  // Diagnostic helper (useful for fault-injection / CRC integrity tests)
  bool file_offset_for_slab(int32_t slot_id, uint32_t slab_idx, off_t& out_off) const noexcept {
    if (slot_id < 0) return false;
    std::lock_guard<std::mutex> lk(mu_);
    auto it = slabs_.find(pack_key(slot_id, slab_idx));
    if (it == slabs_.end() || !it->second.has_disk_slot) return false;
    return slab_disk_offset(it->second.disk_slot, out_off);
  }

 private:
  struct SlabEntry {
    bool                          resident         = false;
    bool                          spilled          = false;
    bool                          has_disk_slot    = false;
    uint64_t                      disk_slot        = 0;
    uint64_t                      generation       = 0;
    float                         importance_score = 0.0f;
    uint32_t                      touch_count      = 0u;
    std::list<uint64_t>::iterator lru_it{};
  };

#if defined(__linux__) || defined(__unix__)
  bool commit_bounce_slab_locked(
      std::unordered_map<uint64_t, SlabEntry>::iterator it,
      uint64_t key,
      int32_t  slot_id,
      uint32_t slab_idx,
      uint64_t dslot,
      bool     allocated_new_disk_slot) {
    off_t off = 0;
    if (!slab_disk_offset(dslot, off)) {
      if (allocated_new_disk_slot) free_disk_slots_.push_back(dslot);
      ++stats_.io_errors;
      return false;
    }

    const uint8_t* payload_dst = bounce_buf_ + kSlabHeaderPageBytes;
    const uint64_t gen = next_gen_++;
    const uint32_t payload_crc = nvme_detail::crc32c_compute(payload_dst, kSlabBytes);

    GlimmerNvmeSlabHeader hdr{};
    hdr.magic         = kNvmeSlabMagic;
    hdr.tier_magic    = cfg_.tier_magic;
    hdr.slot_id       = slot_id;
    hdr.slab_idx      = slab_idx;
    hdr.tier_hash     = cfg_.tier_hash;
    hdr.payload_bytes = static_cast<uint32_t>(kSlabBytes);
    hdr.crc32c        = payload_crc;
    hdr.generation    = gen;
    hdr.header_crc32c = nvme_detail::crc32c_compute(&hdr, offsetof(GlimmerNvmeSlabHeader, header_crc32c));

    std::memset(bounce_buf_, 0, kSlabHeaderPageBytes);
    std::memcpy(bounce_buf_, &hdr, sizeof(hdr));

    if (!pwrite_with_fallback(bounce_buf_, kSlabDiskStride, off)) {
      if (allocated_new_disk_slot) free_disk_slots_.push_back(dslot);
      ++stats_.io_errors;
      return false;
    }

    if (it == slabs_.end()) {
      SlabEntry e{};
      e.resident      = false;
      e.spilled       = true;
      e.has_disk_slot = true;
      e.disk_slot     = dslot;
      e.generation    = gen;
      slabs_.emplace(key, e);
    } else {
      if (it->second.resident) {
        hot_lru_.erase(it->second.lru_it);
        it->second.resident = false;
      }
      it->second.spilled       = true;
      it->second.has_disk_slot = true;
      it->second.disk_slot     = dslot;
      it->second.generation    = gen;
    }

    ++stats_.slabs_spilled;
    stats_.bytes_written += kSlabDiskStride;
    return true;
  }

  PagerStatus read_verify_bounce_slab_locked(
      std::unordered_map<uint64_t, SlabEntry>::iterator it,
      int32_t  slot_id,
      uint32_t slab_idx) {
    off_t off = 0;
    if (!slab_disk_offset(it->second.disk_slot, off)) {
      ++stats_.io_errors;
      return PagerStatus::IO_ERROR;
    }
    if (!pread_full(fd_, bounce_buf_, kSlabDiskStride, off)) {
      ++stats_.io_errors;
      return PagerStatus::IO_ERROR;
    }

    GlimmerNvmeSlabHeader hdr{};
    std::memcpy(&hdr, bounce_buf_, sizeof(hdr));
    const uint32_t calc_hcrc =
        nvme_detail::crc32c_compute(&hdr, offsetof(GlimmerNvmeSlabHeader, header_crc32c));

    if (hdr.header_crc32c != calc_hcrc ||
        hdr.magic         != kNvmeSlabMagic ||
        hdr.tier_magic    != kQsa4MTierMagic ||
        hdr.tier_hash     != cfg_.tier_hash ||
        hdr.tier_hash     == 0ULL ||
        hdr.slot_id       != slot_id ||
        hdr.slab_idx      != slab_idx ||
        hdr.payload_bytes != static_cast<uint32_t>(kSlabBytes) ||
        hdr.generation    != it->second.generation) {
      ++stats_.crc_or_header_errors;
      return PagerStatus::CORRUPT_CRC;
    }

    const uint8_t* payload_src = bounce_buf_ + kSlabHeaderPageBytes;
    const uint32_t calc_pcrc   = nvme_detail::crc32c_compute(payload_src, kSlabBytes);
    if (calc_pcrc != hdr.crc32c) {
      ++stats_.crc_or_header_errors;
      return PagerStatus::CORRUPT_CRC;
    }
    return PagerStatus::OK;
  }
#endif

  void destroy_locked() {
#if defined(__linux__) || defined(__unix__)
    if (fd_ >= 0) {
      (void)::close(fd_);
      fd_ = -1;
    }
    if (!unlinked_ && cfg_.unlink_on_destroy && !file_path_.empty()) {
      (void)::unlink(file_path_.c_str());
    }
#endif
    if (bounce_buf_ != nullptr) {
      std::free(bounce_buf_);
      bounce_buf_ = nullptr;
    }
    file_path_.clear();
    slabs_.clear();
    hot_lru_.clear();
    free_disk_slots_.clear();
    max_disk_slots_ = 0;
    next_disk_slot_ = 0;
    used_o_direct_  = false;
    unlinked_       = false;
    initialized_    = false;
  }

  static constexpr uint64_t pack_key(int32_t slot_id, uint32_t slab_idx) noexcept {
    return (static_cast<uint64_t>(static_cast<uint32_t>(slot_id)) << 32) |
           static_cast<uint64_t>(slab_idx);
  }

  bool alloc_disk_slot(uint64_t& out_slot) {
    if (!free_disk_slots_.empty()) {
      out_slot = free_disk_slots_.back();
      free_disk_slots_.pop_back();
      return true;
    }
    if (next_disk_slot_ >= max_disk_slots_) {
      return false;
    }
    out_slot = next_disk_slot_++;
    return true;
  }

#if defined(__linux__) || defined(__unix__)
  bool pwrite_full(int fd, const uint8_t* buf, size_t len, off_t off, int* out_errno = nullptr) const noexcept {
    size_t done = 0;
    while (done < len) {
      const ssize_t n = ::pwrite(fd, buf + done, len - done, off + static_cast<off_t>(done));
      if (n < 0) {
        if (errno == EINTR) continue;
        if (out_errno != nullptr) *out_errno = errno;
        return false;
      }
      if (n == 0) {
        if (out_errno != nullptr) *out_errno = EIO;
        return false;
      }
      if (used_o_direct_ && (static_cast<size_t>(n) % kDirectAlign) != 0) {
        if (out_errno != nullptr) *out_errno = EINVAL;
        return false;
      }
      done += static_cast<size_t>(n);
    }
    return true;
  }

  bool pwrite_with_fallback(const uint8_t* buf, size_t len, off_t off) noexcept {
    int last_err = 0;
    if (pwrite_full(fd_, buf, len, off, &last_err)) {
      return true;
    }
#ifdef O_DIRECT
    if (used_o_direct_ && last_err == EINVAL) {
      const int fl = ::fcntl(fd_, F_GETFL);
      if (fl >= 0 && ::fcntl(fd_, F_SETFL, fl & ~O_DIRECT) == 0) {
        used_o_direct_       = false;
        stats_.used_o_direct = false;
        return pwrite_full(fd_, buf, len, off, nullptr);
      }
    }
#endif
    return false;
  }

  bool pread_full(int fd, uint8_t* buf, size_t len, off_t off) const noexcept {
    size_t done = 0;
    while (done < len) {
      const ssize_t n = ::pread(fd, buf + done, len - done, off + static_cast<off_t>(done));
      if (n < 0) {
        if (errno == EINTR) continue;
        return false;
      }
      if (n == 0) return false;  // Fail-closed on short read / EOF
      if (used_o_direct_ && (static_cast<size_t>(n) % kDirectAlign) != 0) {
        return false;
      }
      done += static_cast<size_t>(n);
    }
    return true;
  }
#endif

  mutable std::mutex                     mu_;
  GlimmerNvmePagerConfig                 cfg_{};
  std::string                            file_path_;
  int                                    fd_             = -1;
  uint8_t*                               bounce_buf_     = nullptr;
  size_t                                 max_disk_slots_ = 0;
  uint64_t                               next_disk_slot_ = 0;
  uint64_t                               next_gen_       = 1;
  bool                                   used_o_direct_  = false;
  bool                                   unlinked_       = false;
  bool                                   initialized_    = false;
  mutable GlimmerNvmePagerStats          stats_{};
  std::unordered_map<uint64_t, SlabEntry> slabs_;
  std::list<uint64_t>                    hot_lru_;
  std::vector<uint64_t>                  free_disk_slots_;
};

#endif  // defined(__CUDACC__)

}  // namespace glimmer_qsa4m
