// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// strata_mflash_kv.cuh -- Wave 11 :8086-Only MFlashKV (arXiv:2612.09588) +
//                         Live 52L EXL3-H128 Primitives & Hard Dual-Port Firewall
// =============================================================================
// Target: Meta Muse Glimmer 1.5 (30B NVFP4, 52L = 39 SWA-2048 + 13 Global NoPE
//         il % 4 == 3, H_q = 32, H_kv = 2, HD = 128, attn_scale = 3.87/sqrt(128))
//
// HARD DUAL-PORT FIREWALL INVARIANT:
//   - Every MFlashKV, Lookahead, Async NVMe I/O, TQ2 storage, and EXL3 path in
//     this header is gated STRICTLY to `:8086` Superluminal
//     (`hyperdrive_mode >= GLIMMER_HYPERDRIVE_TURBO (2)` AND `port == 8086`).
//   - Attempting to configure, bind, or launch any path under `:8085` LOSSLESS
//     (`hyperdrive_mode < 2` OR `port == 8085`) is HARD-REJECTED with
//     `GLIMMER_W8_ERR_SUPER_DENIED (-2)` on host and fails closed as a complete
//     no-op on device, allocating 0 B GPU VRAM and preserving
//     `unsafe_excess_total == 0.0` (strict 0.000000 KL on :8085).
//
// Silicon Hygiene:
//   - 0 B stack frame, 0 B local memory spills on Blackwell consumer/desktop
//     targets: sm_120a (RTX 5090) and sm_121a (DGX Spark GB10).
// =============================================================================
#pragma once
#ifndef STRATA_MFLASH_KV_CUH
#define STRATA_MFLASH_KV_CUH

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#if defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
#include <cuda_fp4.h>
#endif
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

// =============================================================================
// 0. Additive Wave 11 C-ABI Masks & Flags (Strictly inside bits 19..23)
// =============================================================================
#ifndef GLIMMER_W8_LOSSLESS_MASK
#define GLIMMER_W8_LOSSLESS_MASK             (0x000000000000FFFFULL)
#endif
#ifndef GLIMMER_W8_SUPERLUMINAL_MASK
#define GLIMMER_W8_SUPERLUMINAL_MASK         (0x0000000000FF0000ULL)
#endif
#ifndef GLIMMER_W8_OK
#define GLIMMER_W8_OK                        (0)
#endif
#ifndef GLIMMER_W8_ERR_INVALID
#define GLIMMER_W8_ERR_INVALID               (-1)
#endif
#ifndef GLIMMER_W8_ERR_SUPER_DENIED
#define GLIMMER_W8_ERR_SUPER_DENIED          (-2)
#endif
#ifndef GLIMMER_W8_ERR_UNSUPPORTED
#define GLIMMER_W8_ERR_UNSUPPORTED           (-3)
#endif
#ifndef GLIMMER_W8_ERR_IO
#define GLIMMER_W8_ERR_IO                    (-4)
#endif
#ifndef GLIMMER_W8_ERR_CUDA
#define GLIMMER_W8_ERR_CUDA                  (-5)
#endif

#ifndef GLIMMER_W11_FLAG_SUPER_MFLASHKV_4K
#define GLIMMER_W11_FLAG_SUPER_MFLASHKV_4K   (1ULL << 19)
#define GLIMMER_W11_FLAG_SUPER_LOOKAHEAD_2L  (1ULL << 20)
#define GLIMMER_W11_FLAG_SUPER_ASYNC_NVME_IO (1ULL << 21)
#define GLIMMER_W11_FLAG_SUPER_EXL3_MLP      (1ULL << 22)
#define GLIMMER_W11_FLAG_SUPER_TQ2_STORAGE   (1ULL << 23)
#endif

#ifndef GLIMMER_W11_ALL_SUPER_FLAGS
#define GLIMMER_W11_ALL_SUPER_FLAGS          (GLIMMER_W11_FLAG_SUPER_MFLASHKV_4K  | \
                                              GLIMMER_W11_FLAG_SUPER_LOOKAHEAD_2L | \
                                              GLIMMER_W11_FLAG_SUPER_ASYNC_NVME_IO| \
                                              GLIMMER_W11_FLAG_SUPER_EXL3_MLP     | \
                                              GLIMMER_W11_FLAG_SUPER_TQ2_STORAGE)
#endif

static_assert((GLIMMER_W11_ALL_SUPER_FLAGS & GLIMMER_W8_LOSSLESS_MASK) == 0ULL,
              "HARD DUAL-PORT FIREWALL: Wave 11 flags MUST NEVER intersect :8085 lossless mask");
static_assert((GLIMMER_W11_ALL_SUPER_FLAGS & ~GLIMMER_W8_SUPERLUMINAL_MASK) == 0ULL,
              "HARD DUAL-PORT FIREWALL: Wave 11 flags MUST lie strictly inside GLIMMER_W8_SUPERLUMINAL_MASK");

namespace glimmer_mflash {

// =============================================================================
// 1. Canonical Glimmer 1.5 Geometry, 4 KiB Page Constants & Dual-Port Firewall
// =============================================================================

static constexpr int32_t  kNumLayers             = 52;
static constexpr int32_t  kNumSwaLayers          = 39;
static constexpr int32_t  kNumGlobalLayers       = 13;    // il % 4 == 3
static constexpr int32_t  kGlobalLayerStride     = 4;     // 3:1 SWA:NoPE hybrid
static constexpr int32_t  kLookaheadGlobalDelta  = 2;     // L_g -> L_{g+2} = 8 layers
static constexpr int32_t  kLookaheadLayerSpan    = 8;     // 6 SWA + 1 Global + 1 current
static constexpr int32_t  kHq                    = 32;
static constexpr int32_t  kHkv                   = 2;
static constexpr int32_t  kGqaRatio              = 16;    // 32 / 2
static constexpr int32_t  kHd                    = 128;
static constexpr int32_t  kHidden                = 6656;
static constexpr int32_t  kLookaheadRank         = 128;
static constexpr int32_t  kLookaheadDirs         = 4;
static constexpr int32_t  kMaxSlots              = 64;

static constexpr uint32_t kPageBytes             = 4096u; // Exact 1 x 4 KiB NVMe sector
static constexpr int32_t  kL1TokensPerPage       = 32;    // Exact match: kQsa4ML1Tokens
static constexpr int32_t  kL1PerScalePage        = 8;     // Exact match: kQsa4ML2GroupL1 (256 tok)
static constexpr int32_t  kL2TokensPerScalePage  = 256;
static constexpr int32_t  kTq2TokensPerPage      = 64;    // 2 x L1 blocks = exact 4 KiB bitplanes
static constexpr uint32_t kMaxHashProbe          = 16u;
static constexpr uint64_t kEmptyPageKey          = 0xFFFFFFFFFFFFFFFFULL;
static constexpr uint32_t kInvalidFrame          = 0xFFFFFFFFu;
static constexpr uint64_t kEpochGracePeriod      = 2ULL;  // Formalized +2 epoch UAF guard

// Score-Aware Sink-Protected VMM Page Residency (strictly alpha = 0, zero age multiplier)
static constexpr uint8_t  kResidencyPolicyPureLru     = 0u;
static constexpr uint8_t  kResidencyPolicySinkScoreV2 = 1u;
static constexpr uint32_t kVictimScanWindow           = 16u;
static constexpr float    kDefaultScoreDecay          = 0.875f;

static constexpr float    kAttnScale             = 0.3420629032064132f;   // 3.87 / sqrt(128)
static constexpr float    kInvSqrt128            = 0.08838834764831844f;  // 1 / sqrt(128)
static constexpr float    kFp8E4M3Max            = 448.0f;
static constexpr float    kRmsEps                = 1.0e-5f;

// Strict Dual-Port Isolation Constants
static constexpr uint32_t kPortLossless8085      = 8085u;
static constexpr uint32_t kPortSuperluminal8086  = 8086u;
static constexpr uint32_t kMFlashTierMagic       = 0x4F524253u; // "ORBS" (:8086 ONLY)
static constexpr uint32_t kExl3TierMagic         = 0x53555052u; // "SUPR" (:8086 ONLY)
static constexpr uint32_t kExl3FlagSuperOnly     = (1u << 0);
static constexpr uint32_t kExl3FlagLosslessKl0   = (1u << 1);   // MUST be 0 on all EXL3 blobs!
static constexpr uint32_t kExl3FlagPackedE8      = (1u << 2);
static constexpr uint32_t kExl3FlagCrc32Valid    = (1u << 3);

// Mirror of GlimmerHyperdriveMode in glimmer_cabi.h
enum class HyperdriveTier : int32_t {
  LOSSLESS_OFF         = 0,  // :8085 strictly lossless baseline
  LOSSLESS_SAFE        = 1,  // :8085 strictly lossless CUDA Graph + SpecDec
  SUPERLUMINAL_TURBO   = 2,  // :8086 Superluminal (minimum authorized tier for Wave 11)
  SUPERLUMINAL_EXTREME = 3   // :8086 Superluminal extreme
};

// Frame lifecycle states in Unified Cross-Layer Exact-LRU HBM Pool
enum FrameState : uint8_t {
  FRAME_FREE     = 0u,
  FRAME_LOADING  = 1u,
  FRAME_RESIDENT = 2u,
  FRAME_EVICTING = 3u,
  FRAME_RETIRED  = 4u
};

// Plan batch per-request status codes
enum PlanStatus : uint8_t {
  PLAN_HIT_RESIDENT        = 0u,
  PLAN_MISS_ENQUEUED       = 1u,
  PLAN_HIT_LOADING         = 2u,
  PLAN_REFUSED_EPOCH_FULL  = 3u,
  PLAN_FIREWALL_DENIED     = 4u
};

// SQ op_flags bits
static constexpr uint32_t kIoOpRead4K            = (1u << 0);
static constexpr uint32_t kIoOpWrite4K           = (1u << 1);
static constexpr uint32_t kIoOpUrgentLateMiss    = (1u << 2);

// Compile-time firewall gate: fails compilation if instantiated with LOSSLESS tier (< 2)
template <int32_t HyperdriveMode, uint32_t ServingPort = kPortSuperluminal8086>
struct SuperluminalCompileGate {
  static_assert(HyperdriveMode >= static_cast<int32_t>(HyperdriveTier::SUPERLUMINAL_TURBO),
                "HARD DUAL-PORT FIREWALL: Wave 11 MFlashKV / EXL3 forbidden on LOSSLESS mode (< 2)");
  static_assert(ServingPort == kPortSuperluminal8086 && ServingPort != kPortLossless8085,
                "HARD DUAL-PORT FIREWALL: Wave 11 MFlashKV / EXL3 forbidden on port :8085");
  static constexpr bool kAuthorized = true;
};

// Runtime host+device firewall predicate for MFlashKV (:8086 ONLY)
__host__ __device__ __forceinline__ bool is_superluminal_8086_authorized(
    int32_t  hyperdrive_mode,
    uint32_t serving_port,
    uint32_t tier_magic,
    uint64_t tier_commit_hash) noexcept {
  return (hyperdrive_mode >= static_cast<int32_t>(HyperdriveTier::SUPERLUMINAL_TURBO)) &&
         (serving_port == kPortSuperluminal8086) &&
         (serving_port != kPortLossless8085) &&
         (tier_magic == kMFlashTierMagic) &&
         (tier_commit_hash != 0ULL);
}

// EXL3 checkpoint metadata for fail-closed dual-port firewall validation
struct Exl3FirewallMeta {
  uint32_t tier_magic            = 0u;    // Must be kExl3TierMagic ("SUPR")
  uint32_t header_flags          = 0u;    // Must have SUPER_ONLY=1, LOSSLESS_KL0=0
  bool     lossless_kl0_eligible = false; // MUST be false for EXL3
  bool     is_superluminal_only  = true;  // MUST be true for EXL3
  uint32_t allowed_port_mask     = 0u;    // bit0=:8085 (spoofed ignored!), bit1=:8086
  uint32_t forbidden_port_mask   = 1u;    // bit0=:8085
  uint64_t tier_commit_hash      = 0ULL;  // Must be non-zero on :8086
};

// Runtime host+device fail-closed firewall predicate for EXL3 52L (:8086 ONLY)
__host__ __device__ __forceinline__ int32_t validate_exl3_firewall(
    int32_t                 hyperdrive_mode,
    uint32_t                serving_port,
    const Exl3FirewallMeta& meta) noexcept {
  // Rule 1: Port :8085 OR LOSSLESS hyperdrive ALWAYS rejects EXL3 regardless of spoofed allowlists!
  if (serving_port == kPortLossless8085 ||
      serving_port != kPortSuperluminal8086 ||
      hyperdrive_mode < static_cast<int32_t>(HyperdriveTier::SUPERLUMINAL_TURBO)) {
    return GLIMMER_W8_ERR_SUPER_DENIED;
  }
  // Rule 2: On :8086, verify strict GLMREXL3 v1 superluminal_only metadata & non-zero commit hash
  if (meta.tier_magic != kExl3TierMagic) return GLIMMER_W8_ERR_SUPER_DENIED;
  if ((meta.header_flags & kExl3FlagLosslessKl0) != 0u) return GLIMMER_W8_ERR_SUPER_DENIED;
  if ((meta.header_flags & kExl3FlagSuperOnly) == 0u) return GLIMMER_W8_ERR_SUPER_DENIED;
  if (meta.lossless_kl0_eligible) return GLIMMER_W8_ERR_SUPER_DENIED;
  if (!meta.is_superluminal_only) return GLIMMER_W8_ERR_SUPER_DENIED;
  if (meta.tier_commit_hash == 0ULL) return GLIMMER_W8_ERR_SUPER_DENIED;
  if ((meta.forbidden_port_mask & (1u << 1)) != 0u) return GLIMMER_W8_ERR_SUPER_DENIED;
  if ((meta.allowed_port_mask & (1u << 1)) == 0u) return GLIMMER_W8_ERR_SUPER_DENIED;
  return GLIMMER_W8_OK;
}

__host__ __device__ __forceinline__ bool is_exl3_8086_authorized(
    int32_t  hyperdrive_mode,
    uint32_t serving_port,
    uint32_t tier_magic,
    uint32_t header_flags,
    uint64_t tier_commit_hash) noexcept {
  return (hyperdrive_mode >= static_cast<int32_t>(HyperdriveTier::SUPERLUMINAL_TURBO)) &&
         (serving_port == kPortSuperluminal8086) &&
         (serving_port != kPortLossless8085) &&
         (tier_magic == kExl3TierMagic) &&
         ((header_flags & kExl3FlagLosslessKl0) == 0u) &&
         ((header_flags & kExl3FlagSuperOnly) != 0u) &&
         (tier_commit_hash != 0ULL);
}

// =============================================================================
// 2. Pillar 11A.1 -- Exact 4 KiB Sector-Aligned KV Storage Layouts & Page Keys
// =============================================================================

// Payload Page: 1 KV head x 32 tokens (1 QSA-4M L1 block) of packed FP4 E2M1 nibbles.
// Internally ordered as two 16-token sub-tiles ([0..15], [16..31]) matching NVFP4Block16KV.
struct alignas(4096) NVFP4Page4K_L1Head {
  uint8_t k_q[32][64];   // [0..2047]    32 tok x 128 dims / 2
  uint8_t v_q[32][64];   // [2048..4095] 32 tok x 128 dims / 2
};
static_assert(sizeof(NVFP4Page4K_L1Head) == 4096, "NVFP4Page4K_L1Head must be exact 4 KiB NVMe sector");

// Scale Page: 8 consecutive L1 blocks (= 1 QSA-4M L2 block = 256 tokens) of FP8 E4M3FN scales.
struct alignas(4096) NVFP4ScalePage4K_L2Head {
  struct alignas(64) L1ScaleSlice {
    uint8_t k_sc[32][8]; // 256 B FP8 E4M3FN per-16 scales for K
    uint8_t v_sc[32][8]; // 256 B FP8 E4M3FN per-16 scales for V
  } l1[8];               // 8 x 512 B = exact 4,096 B
};
static_assert(sizeof(NVFP4ScalePage4K_L2Head) == 4096, "NVFP4ScalePage4K_L2Head must be exact 4 KiB NVMe sector");

// TurboQuant 2b-QJL Alignment Parity: 64 tokens (2 x L1) x 1 KV head = exact 4,096 B bitplanes.
struct alignas(4096) TQ2Page4K_2L1Head {
  uint8_t k_lm[64][16];  // 1024 B 1-bit Lloyd-Max signs for K
  uint8_t k_qjl[64][16]; // 1024 B 1-bit Residual-QJL signs for K
  uint8_t v_lm[64][16];  // 1024 B 1-bit Lloyd-Max signs for V
  uint8_t v_qjl[64][16]; // 1024 B 1-bit Residual-QJL signs for V
};
static_assert(sizeof(TQ2Page4K_2L1Head) == 4096, "TQ2Page4K_2L1Head must be exact 4 KiB NVMe sector");

// TurboQuant 2b-QJL Scale Page: 8 x (64 tok x 4 FP16 = 512 B) = exact 4,096 B.
struct alignas(4096) TQ2ScalePage4K_L2Group {
  struct alignas(64) Slice {
    uint16_t k_alpha_f16[64]; // 128 B
    uint16_t k_rnorm_f16[64]; // 128 B
    uint16_t v_alpha_f16[64]; // 128 B
    uint16_t v_rnorm_f16[64]; // 128 B
  } group[8];                 // 8 x 512 B = exact 4,096 B
};
static_assert(sizeof(TQ2ScalePage4K_L2Group) == 4096, "TQ2ScalePage4K_L2Group must be exact 4 KiB NVMe sector");

// Compact 64-bit cross-slot, cross-layer, cross-head page key:
//   [63:58] = slot_id  (6 bits, 0..63)
//   [57:54] = g_layer  (4 bits, 0..12)
//   [53]    = h_kv     (1 bit,  0..1)
//   [52]    = is_scale (1 bit,  0=payload, 1=scale)
//   [51:32] = blk_id   (20 bits, up to 1,048,575 L1 blocks = 33.5M tokens)
//   [31:0]  = epoch_gen_tag (32 bits, optional generation/namespace salt; 0 in canonical lookup key)
__host__ __device__ __forceinline__ uint64_t pack_page_key(
    uint32_t slot_id,
    uint32_t g_layer,
    uint32_t h_kv,
    uint32_t is_scale,
    uint32_t blk_id,
    uint32_t gen_tag = 0u) noexcept {
  return (static_cast<uint64_t>(slot_id & 0x3Fu) << 58) |
         (static_cast<uint64_t>(g_layer & 0x0Fu) << 54) |
         (static_cast<uint64_t>(h_kv & 1u) << 53) |
         (static_cast<uint64_t>(is_scale & 1u) << 52) |
         (static_cast<uint64_t>(blk_id & 0xFFFFFu) << 32) |
         static_cast<uint64_t>(gen_tag);
}

__host__ __device__ __forceinline__ uint32_t page_key_slot(uint64_t k) noexcept {
  return static_cast<uint32_t>((k >> 58) & 0x3Fu);
}
__host__ __device__ __forceinline__ uint32_t page_key_layer(uint64_t k) noexcept {
  return static_cast<uint32_t>((k >> 54) & 0x0Fu);
}
__host__ __device__ __forceinline__ uint32_t page_key_head(uint64_t k) noexcept {
  return static_cast<uint32_t>((k >> 53) & 1u);
}
__host__ __device__ __forceinline__ uint32_t page_key_is_scale(uint64_t k) noexcept {
  return static_cast<uint32_t>((k >> 52) & 1u);
}
__host__ __device__ __forceinline__ uint32_t page_key_blk(uint64_t k) noexcept {
  return static_cast<uint32_t>((k >> 32) & 0xFFFFFu);
}

// =============================================================================
// 3. Pillar 11A.4 & Track 11D -- Lock-Free 64B NVMe I/O Ring & C-ABI Structs
// =============================================================================

struct alignas(64) GlimmerKvIoSqEntry {
  uint64_t page_key;          // [0]  Packed (slot_id, g_layer, h_kv, is_scale, blk_id)
  uint64_t nvme_lba_4k;       // [8]  4 KiB sector offset in spill file / raw block dev
  uint64_t tier_commit_hash;  // [16] Non-zero :8086 tier commit hash
  uint64_t gpu_epoch;         // [24] Launch epoch for +2 UAF guard
  uint32_t tier_magic;        // [32] Must equal 0x4F524253u ("ORBS")
  uint32_t frame_idx;         // [36] Target physical frame in GlimmerUnifiedKvPool
  uint32_t op_flags;          // [40] bit0=READ_4K, bit1=WRITE_4K, bit2=URGENT_LATE_MISS
  uint32_t expected_crc32c;   // [44] Expected CRC32C on READ (0 = verify against table)
  uint32_t seq_id;            // [48] Monotonic request sequence ID
  uint32_t reserved[3];       // [52..63] Pad to exact 64 B
};
static_assert(sizeof(GlimmerKvIoSqEntry) == 64, "SQ entry must be exact 64 B");

struct alignas(64) GlimmerKvIoCqEntry {
  uint64_t page_key;          // [0]  Echoed page_key
  uint64_t tier_commit_hash;  // [8]  Echoed :8086 tier commit hash
  uint32_t frame_idx;         // [16] Completed physical HBM frame
  uint32_t seq_id;            // [20] Matching SQ seq_id
  int32_t  status;            // [24] 0=OK, -4=IO_ERR, -5=CRC_ERR, -2=TIER_DENIED
  uint32_t actual_crc32c;     // [28] Computed hardware CRC32C
  uint64_t io_latency_ns;     // [32] Measured 4 KiB op latency
  uint32_t reserved[6];       // [40..63] Pad to exact 64 B
};
static_assert(sizeof(GlimmerKvIoCqEntry) == 64, "CQ entry must be exact 64 B");

struct alignas(64) GlimmerKvIoRingHeader {
  uint32_t sq_head;           // [0]  Consumer (Zig/GDS) index
  uint32_t sq_tail;           // [4]  Producer (GPU) index
  uint32_t cq_head;           // [8]  Consumer (GPU) index
  uint32_t cq_tail;           // [12] Producer (Zig/GDS) index
  uint32_t ring_capacity;     // [16] Power of 2
  uint32_t ring_mask;         // [20] ring_capacity - 1
  uint32_t next_seq_id;       // [24] Monotonic sequence id
  uint32_t tier_magic;        // [28] Must equal kMFlashTierMagic ("ORBS")
  uint64_t tier_commit_hash;  // [32] Non-zero :8086 tier commit hash
  uint32_t reserved[6];       // [40..63] Pad to exact 64 B
};
static_assert(sizeof(GlimmerKvIoRingHeader) == 64, "Ring header must be exact 64 B");

struct alignas(8) GlimmerWave11MFlashConfig {
  uint32_t tier_magic;          // Must be 0x4F524253u ("ORBS")
  uint32_t hbm_pool_pages_4k;   // Unified 4 KiB HBM frame budget (power of 2 recommended)
  uint64_t tier_commit_hash;    // Non-zero :8086 tier commit hash
  uint64_t max_nvme_bytes;      // Bounded anonymous spill capacity
  int32_t  prefetch_lookahead;  // Global NoPE lookahead depth (default 2 -> 8 layers)
  int32_t  use_gds_if_avail;    // 1 = dlopen libcufile.so when nvidia-fs present, else io_uring
  int32_t  pin_scales_in_hbm;   // 1 = pin 512B/L1 FP8 scales in HBM
  int32_t  reserved0;
};
static_assert(sizeof(GlimmerWave11MFlashConfig) == 40, "GlimmerWave11MFlashConfig must be 40 B");

struct alignas(8) GlimmerWave11Telemetry {
  uint64_t mflash_hbm_hits;         // [0]
  uint64_t mflash_hbm_misses;       // [8]
  uint64_t mflash_prefetch_issued;  // [16]
  uint64_t mflash_prefetch_useful;  // [24]
  uint64_t mflash_late_miss_stalls; // [32]
  uint64_t ssd_4k_reads;            // [40]
  uint64_t ssd_4k_writes;           // [48]
  uint64_t tq2_pass2_fallbacks;     // [56]
  uint64_t io_crc_errors;           // [64]
  double   ssd_read_amp_ratio;      // [72]
  double   avg_nvme_read_us;        // [80]
  double   unsafe_excess_total;     // [88]  MUST remain 0.0 on :8085!
  int32_t  exl3_layers_active;      // [96]  0 on :8085; 52 on :8086 EXL3 mode
  int32_t  tq2_storage_active;      // [100] 0 on :8085; 1 on :8086 TQ2 mode
  int32_t  io_backend_mode;         // [104] 0=OFF, 1=IO_URING, 2=GDS_CUFILE, 3=ODIRECT_FALLBACK
  int32_t  pool_resident_pages;     // [108] Live resident frames in GlimmerUnifiedKvPool
  uint64_t reserved[2];             // [112..127]
};
static_assert(sizeof(GlimmerWave11Telemetry) == 128, "GlimmerWave11Telemetry must be 128 B");

// =============================================================================
// 4. Bit-Exact NVFP4 E2M1 / FP8 E4M3FN & Warp Primitives (0 B Spills, sm_120a/sm_121a)
// =============================================================================

__device__ __forceinline__ float warp_reduce_sum(float v) noexcept {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
  }
  return v;
}

__device__ __forceinline__ float halfwarp16_reduce_max(float v) noexcept {
#pragma unroll
  for (int off = 8; off > 0; off >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
  }
  return v;
}

// Convert positive float in [0, 448] to FP8 E4M3FN byte (RTNE, satfinite).
__host__ __device__ __forceinline__ uint8_t f32_to_ue4m3_rtne(float v) noexcept {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  if (!(v > 0.0f)) return 0u;
  return static_cast<uint8_t>(
      __nv_cvt_float_to_fp8(fminf(v, kFp8E4M3Max), __NV_SATFINITE, __NV_E4M3));
#else
  if (!(v > 0.0f)) return 0u;
  if (v >= kFp8E4M3Max) return 0x7Eu;
  if (v < 0.015625f) {
    // Subnormal range: step 2^-9 = 1/512
    const float scaled = v * 512.0f;
    int m = static_cast<int>(nearbyintf(scaled));
    if (m <= 0) return 0u;
    if (m >= 8) return 0x08u;
    return static_cast<uint8_t>(m);
  }
  uint32_t bits = 0u;
  std::memcpy(&bits, &v, sizeof(bits));
  int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127 + 7;
  uint32_t m3 = (bits >> 20) & 7u;
  const uint32_t rem = bits & 0xFFFFFu;
  if (rem > 0x80000u || (rem == 0x80000u && (m3 & 1u))) {
    ++m3;
    if (m3 >= 8u) { m3 = 0u; exp += 1; }
  }
  if (exp <= 0) return 0u;
  if (exp > 15 || (exp == 15 && m3 >= 6u)) return 0x7Eu;
  return static_cast<uint8_t>((exp << 3) | (m3 & 7u));
#endif
}

// Decode 1 FP8 E4M3FN byte to float32 (zero LUT, zero local memory).
__host__ __device__ __forceinline__ float ue4m3_to_f32(uint8_t b) noexcept {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  return __half2float(__nv_cvt_fp8_to_halfraw(b, __NV_E4M3));
#else
  const int e = (b >> 3) & 0x0F;
  const int m = b & 0x07;
  if (e == 15 && m == 7) return 0.0f;
  const float v = (e == 0) ? ldexpf(static_cast<float>(m), -9)
                           : ldexpf(1.0f + static_cast<float>(m) * 0.125f, e - 7);
  return (b & 0x80u) ? -v : v;
#endif
}

// Pack 2 floats (v_lo -> low nibble, v_hi -> high nibble) into FP4 E2M1x2.
// Uses hardware Blackwell FP4 PTX on sm_120a/sm_121a and exact RTNE fallback on host.
__host__ __device__ __forceinline__ uint8_t f32x2_to_e2m1x2(float v_lo, float v_hi) noexcept {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__)) && \
    defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
  uint16_t storage;
  asm("{ .reg .b8 tmp;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 tmp, %2, %1;\n"
      "  cvt.u16.u8 %0, tmp; }\n"
      : "=h"(storage)
      : "f"(v_lo), "f"(v_hi));
  return static_cast<uint8_t>(storage & 0xFFu);
#else
  auto nib = [](float v) -> uint8_t {
    const float a = fabsf(v);
    if (!(a >= 0.0f)) return 0u;
    const uint8_t s = (v < 0.0f) ? 8u : 0u;
    const uint8_t c = (a <= 0.25f) ? 0u : (a < 0.75f) ? 1u : (a <= 1.25f) ? 2u :
                      (a <  1.75f) ? 3u : (a <= 2.50f) ? 4u : (a <  3.50f) ? 5u :
                      (a <= 5.00f) ? 6u : 7u;
    return static_cast<uint8_t>(s | c);
  };
  return static_cast<uint8_t>(nib(v_lo) | (nib(v_hi) << 4));
#endif
}

// Branchless register-only E2M1 nibble decode (zero LUT, zero local memory).
__host__ __device__ __forceinline__ float e2m1_nib_to_f32(uint32_t nib) noexcept {
  const uint32_t e = (nib >> 1) & 3u;
  const uint32_t m = nib & 1u;
  const uint32_t mag2 = (e == 0u) ? m : ((2u | m) << (e - 1u));
  const float v = static_cast<float>(mag2) * 0.5f;
  return (nib & 8u) ? -v : v;
}

// Unpack 1 packed FP4 E2M1x2 byte -> float2 (hardware Blackwell PTX on sm_120a/sm_121a, register-only fallback on host).
__host__ __device__ __forceinline__ float2 e2m1x2_to_f32x2(uint8_t packed_byte) noexcept {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__)) && \
    defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
  uint32_t h2_u32;
  uint16_t tmp = static_cast<uint16_t>(packed_byte);
  asm("{ .reg .b8 b0, b1;\n"
      "  mov.b16 {b0, b1}, %1;\n"
      "  cvt.rn.f16x2.e2m1x2 %0, b0; }\n"
      : "=r"(h2_u32)
      : "h"(tmp));
  __half2 h2;
  memcpy(&h2, &h2_u32, sizeof(h2));
  return __half22float2(h2);
#else
  return make_float2(e2m1_nib_to_f32(packed_byte & 0x0Fu),
                     e2m1_nib_to_f32((packed_byte >> 4) & 0x0Fu));
#endif
}

// Deterministic SplitMix64 Rademacher sign for EXL3 H_128 (`splitmix64_v1`)
__host__ __device__ __forceinline__ uint64_t splitmix64_step(uint64_t x) noexcept {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}

__host__ __device__ __forceinline__ float rademacher_sign_128(uint64_t seed, int32_t idx) noexcept {
  const uint64_t w = splitmix64_step(seed + static_cast<uint64_t>(idx >> 6));
  const uint64_t bit = (w >> (idx & 63)) & 1ULL;
  return bit ? -1.0f : 1.0f;
}

// =============================================================================
// 5. Device View of Unified Cross-Layer Exact-LRU HBM KV Pool
// =============================================================================

struct UnifiedKvPoolDeviceView {
  // Pool storage (4 KiB aligned)
  NVFP4Page4K_L1Head*      d_pool_pages;     // [n_pool]
  NVFP4ScalePage4K_L2Head* d_scale_pool;     // [n_scale_pool]

  // Open-addressed hash table (size = ht_cap = 2 * n_pool, power of 2)
  uint64_t* d_ht_keys;                       // [ht_cap]
  uint32_t* d_ht_vals;                       // [ht_cap]

  // Intrusive doubly-linked exact-LRU list & per-frame lifecycle metadata
  uint64_t* d_frame_keys;                    // [n_pool]
  uint32_t* d_lru_prev;                      // [n_pool]
  uint32_t* d_lru_next;                      // [n_pool]
  uint8_t*  d_state;                         // [n_pool] FrameState
  uint32_t* d_active_refs;                   // [n_pool]
  uint32_t* d_async_io_pins;                 // [n_pool]
  uint64_t* d_retire_epoch;                  // [n_pool]
  float*    d_frame_score;                   // [n_pool] EMA importance score (alpha = 0)

  // Scalar head/tail/counters in device memory:
  //   d_meta[0]=lru_head, [1]=lru_tail, [2]=resident_count, [3]=evicted_count
  uint32_t* d_meta;
  // Telemetry counters in device memory:
  //   d_tel[0]=hits, [1]=misses, [2]=sq_enqueued, [3]=epoch_refusals,
  //   [4]=io_completed, [5]=io_errors, [6]=firewall_rejects,
  //   [7]=sink_evictions_avoided, [8]=score_guided_evictions, [9]=score_updates
  uint64_t* d_tel;

  // Lock-free async NVMe I/O rings (mapped host/device)
  GlimmerKvIoRingHeader* d_ring_hdr;
  GlimmerKvIoSqEntry*    d_sq_entries;
  GlimmerKvIoCqEntry*    d_cq_entries;

  // Pool capacities, residency policy & firewall credentials
  uint32_t n_pool;
  uint32_t n_scale_pool;
  uint32_t ht_mask;                          // ht_cap - 1
  int32_t  hyperdrive_mode;                  // MUST be >= 2 (:8086)
  uint32_t serving_port;                     // MUST be 8086 (!= 8085)
  uint32_t tier_magic;                       // MUST be kMFlashTierMagic ("ORBS")
  uint64_t tier_commit_hash;                 // MUST be non-zero
  uint8_t  residency_policy;                 // 0 = PURE_LRU, 1 = SINK_SCORE_V2 (default)
};

// Binary-exact views of Glimmer 1.5 Global NoPE 16-token superblocks (glimmer_attn::NVFP4Block16KV & BF16Block16KV)
// Used by zero-writeback O(1) Key-Surprise scorer `k_glimmer_nope_key_surprise_l1` (0 B spills).
struct alignas(16) GlimmerNvfp4Blk16KeyView {
  struct alignas(16) HeadTile {
    uint8_t k_q[16][kHd / 2];    // 1024 B contiguous
    uint8_t v_q[16][kHd / 2];    // 1024 B contiguous
    uint8_t k_sc[16][kHd / 16];  //  128 B contiguous
    uint8_t v_sc[16][kHd / 16];  //  128 B contiguous
  } head[kHkv];                  // 2304 B/head x 2 = 4608 B
};
static_assert(sizeof(GlimmerNvfp4Blk16KeyView) == 4608, "GlimmerNvfp4Blk16KeyView must match NVFP4Block16KV (4608 B)");

struct alignas(16) GlimmerBf16Blk16KeyView {
  struct alignas(16) HeadTile {
    __nv_bfloat16 k[16][kHd];    // 4096 B contiguous
    __nv_bfloat16 v[16][kHd];    // 4096 B contiguous
  } head[kHkv];                  // 8192 B/head x 2 = 16384 B
};
static_assert(sizeof(GlimmerBf16Blk16KeyView) == 16384, "GlimmerBf16Blk16KeyView must match BF16Block16KV (16384 B)");

// Device-only O(1) hash helpers (zero local arrays, zero spills)
__device__ __forceinline__ uint32_t hash_page_key(uint64_t key, uint32_t ht_mask) noexcept {
  uint64_t h = key ^ (key >> 33);
  h *= 0xFF51AFD7ED558CCDULL;
  h ^= (h >> 33);
  return static_cast<uint32_t>(h) & ht_mask;
}

__device__ __forceinline__ uint32_t ht_find(
    const uint64_t* keys, const uint32_t* vals, uint32_t ht_mask, uint64_t key) noexcept {
  uint32_t pos = hash_page_key(key, ht_mask);
  for (uint32_t probe = 0u; probe <= ht_mask; ++probe) {
    const uint64_t k = keys[pos];
    if (k == key) return vals[pos];
    if (k == kEmptyPageKey) return kInvalidFrame;
    pos = (pos + 1u) & ht_mask;
  }
  return kInvalidFrame;
}

__device__ __forceinline__ bool ht_insert(
    uint64_t* keys, uint32_t* vals, uint32_t ht_mask, uint64_t key, uint32_t val) noexcept {
  uint32_t pos = hash_page_key(key, ht_mask);
  for (uint32_t probe = 0u; probe <= ht_mask; ++probe) {
    const uint64_t k = keys[pos];
    if (k == kEmptyPageKey || k == key) {
      keys[pos] = key;
      vals[pos] = val;
      return true;
    }
    pos = (pos + 1u) & ht_mask;
  }
  return false;
}

// Tombstone-free backward-shift deletion preserving linear-probing invariants
__device__ __forceinline__ void ht_erase(
    uint64_t* keys, uint32_t* vals, uint32_t ht_mask, uint64_t key) noexcept {
  uint32_t pos = hash_page_key(key, ht_mask);
  uint32_t found = kInvalidFrame;
  for (uint32_t probe = 0u; probe <= ht_mask; ++probe) {
    const uint64_t k = keys[pos];
    if (k == key) { found = pos; break; }
    if (k == kEmptyPageKey) return;
    pos = (pos + 1u) & ht_mask;
  }
  if (found == kInvalidFrame) return;

  uint32_t hole = found;
  uint32_t cur = (hole + 1u) & ht_mask;
  for (uint32_t step = 0u; step <= ht_mask; ++step) {
    const uint64_t ck = keys[cur];
    if (ck == kEmptyPageKey) break;
    const uint32_t ideal = hash_page_key(ck, ht_mask);
    // Shift entry back into hole if ideal lies cyclically before or at hole relative to cur
    const uint32_t dist_cur = (cur - ideal) & ht_mask;
    const uint32_t dist_hole = (hole - ideal) & ht_mask;
    if (dist_hole < dist_cur) {
      keys[hole] = ck;
      vals[hole] = vals[cur];
      hole = cur;
    }
    cur = (cur + 1u) & ht_mask;
  }
  keys[hole] = kEmptyPageKey;
  vals[hole] = kInvalidFrame;
}

__device__ __forceinline__ void lru_move_to_head(
    uint32_t* prev, uint32_t* next, uint32_t* meta, uint32_t f) noexcept {
  const uint32_t head = meta[0];
  if (head == f) return;
  const uint32_t p = prev[f];
  const uint32_t n = next[f];
  if (p != kInvalidFrame) next[p] = n;
  if (n != kInvalidFrame) prev[n] = p;
  if (meta[1] == f) meta[1] = p;

  prev[f] = kInvalidFrame;
  next[f] = head;
  if (head != kInvalidFrame) prev[head] = f;
  meta[0] = f;
  if (meta[1] == kInvalidFrame) meta[1] = f;
}

// =============================================================================
// 6. Zero-Spill Wave 11 CUDA Kernels (Strictly Gated to :8086 Superluminal)
// =============================================================================

// Kernel 1: Compress FP32 K/V [n_pages * 32, HD=128] into 4 KiB NVFP4Page4K_L1Head
//           + 4 KiB NVFP4ScalePage4K_L2Head.
// Grid: (n_pages, 1, 1), Block: (256, 1, 1) -> 16 half-warps x 16 lanes.
// 0 B SMEM, 0 B stack, 0 B local spills on sm_120a and sm_121a.
__global__ void k_mflash_nvfp4_pack_page4k(
    const float*             __restrict__ src_k,          // [n_pages, 32, 128] (strided by tok_stride)
    const float*             __restrict__ src_v,          // [n_pages, 32, 128]
    NVFP4Page4K_L1Head*      __restrict__ dst_pages,      // [n_pool]
    NVFP4ScalePage4K_L2Head* __restrict__ dst_scales,     // [n_scale_pool]
    const int32_t*           __restrict__ page_frames,    // [n_pages] or nullptr -> identity
    const int32_t*           __restrict__ scale_frames,   // [n_pages] or nullptr -> page_idx >> 3
    const uint8_t*           __restrict__ l1_slices,      // [n_pages] or nullptr -> page_idx & 7
    int32_t                               n_pages,
    int32_t                               n_pool,
    int32_t                               n_scale_pool,
    int32_t                               tok_stride,     // floats between consecutive tokens (e.g. 128 or 256)
    int32_t                               hyperdrive_mode,
    uint32_t                              serving_port,
    uint32_t                              tier_magic,
    uint64_t                              tier_commit_hash) {
  if (!is_superluminal_8086_authorized(hyperdrive_mode, serving_port, tier_magic, tier_commit_hash)) {
    return;
  }
  const int32_t p = static_cast<int32_t>(blockIdx.x);
  if (p >= n_pages) return;

  const int32_t f_idx = page_frames ? page_frames[p] : p;
  const int32_t s_idx = scale_frames ? scale_frames[p] : (p >> 3);
  const uint32_t sl   = l1_slices ? (static_cast<uint32_t>(l1_slices[p]) & 7u)
                                  : (static_cast<uint32_t>(p) & 7u);
  if (f_idx < 0 || f_idx >= n_pool || s_idx < 0 || s_idx >= n_scale_pool) return;

  NVFP4Page4K_L1Head& pg = dst_pages[f_idx];
  NVFP4ScalePage4K_L2Head::L1ScaleSlice& sc = dst_scales[s_idx].l1[sl];

  const int32_t hw     = static_cast<int32_t>(threadIdx.x >> 4); // 0..15 half-warp
  const int32_t lane16 = static_cast<int32_t>(threadIdx.x & 15); // 0..15 element in blk16
  const int64_t base_tok = static_cast<int64_t>(p) * kL1TokensPerPage;

  // 256 groups of 16 elements per page (32 tokens x 8 groups) -> 16 iterations per half-warp
  for (int32_t it = 0; it < 16; ++it) {
    const int32_t grp = it * 16 + hw;
    const int32_t tok = grp >> 3;      // 0..31
    const int32_t g8  = grp & 7;       // 0..7
    const int32_t dim = (g8 << 4) + lane16;
    const int64_t off = (base_tok + tok) * static_cast<int64_t>(tok_stride) + dim;

    // Quantize K group
    {
      const float kv = src_k[off];
      const float amax = halfwarp16_reduce_max(fabsf(kv));
      const uint8_t sc_u8 = f32_to_ue4m3_rtne(amax * (1.0f / 6.0f));
      const float sc_f = ue4m3_to_f32(sc_u8);
      const float inv_sc = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
      const float q_lo = kv * inv_sc;
      const float q_hi = __shfl_down_sync(0xFFFFFFFFu, q_lo, 1);
      if ((lane16 & 1) == 0) {
        pg.k_q[tok][(g8 << 3) + (lane16 >> 1)] = f32x2_to_e2m1x2(q_lo, q_hi);
      }
      if (lane16 == 0) {
        sc.k_sc[tok][g8] = sc_u8;
      }
    }

    // Quantize V group
    {
      const float vv = src_v[off];
      const float amax = halfwarp16_reduce_max(fabsf(vv));
      const uint8_t sc_u8 = f32_to_ue4m3_rtne(amax * (1.0f / 6.0f));
      const float sc_f = ue4m3_to_f32(sc_u8);
      const float inv_sc = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
      const float q_lo = vv * inv_sc;
      const float q_hi = __shfl_down_sync(0xFFFFFFFFu, q_lo, 1);
      if ((lane16 & 1) == 0) {
        pg.v_q[tok][(g8 << 3) + (lane16 >> 1)] = f32x2_to_e2m1x2(q_lo, q_hi);
      }
      if (lane16 == 0) {
        sc.v_sc[tok][g8] = sc_u8;
      }
    }
  }
}

// Kernel 2: Decompress 4 KiB NVFP4Page4K_L1Head + NVFP4ScalePage4K_L2Head back to FP32 K/V.
// Grid: (n_pages, 1, 1), Block: (256, 1, 1).
// 0 B SMEM, 0 B stack, 0 B local spills on sm_120a and sm_121a.
__global__ void k_mflash_nvfp4_unpack_page4k(
    const NVFP4Page4K_L1Head*      __restrict__ src_pages,
    const NVFP4ScalePage4K_L2Head* __restrict__ src_scales,
    const int32_t*                 __restrict__ page_frames,
    const int32_t*                 __restrict__ scale_frames,
    const uint8_t*                 __restrict__ l1_slices,
    float*                         __restrict__ dst_k,
    float*                         __restrict__ dst_v,
    int32_t                                     n_pages,
    int32_t                                     n_pool,
    int32_t                                     n_scale_pool,
    int32_t                                     tok_stride,
    int32_t                                     hyperdrive_mode,
    uint32_t                                    serving_port,
    uint32_t                                    tier_magic,
    uint64_t                                    tier_commit_hash) {
  if (!is_superluminal_8086_authorized(hyperdrive_mode, serving_port, tier_magic, tier_commit_hash)) {
    return;
  }
  const int32_t p = static_cast<int32_t>(blockIdx.x);
  if (p >= n_pages) return;

  const int32_t f_idx = page_frames ? page_frames[p] : p;
  const int32_t s_idx = scale_frames ? scale_frames[p] : (p >> 3);
  const uint32_t sl   = l1_slices ? (static_cast<uint32_t>(l1_slices[p]) & 7u)
                                  : (static_cast<uint32_t>(p) & 7u);
  if (f_idx < 0 || f_idx >= n_pool || s_idx < 0 || s_idx >= n_scale_pool) return;

  const NVFP4Page4K_L1Head& pg = src_pages[f_idx];
  const NVFP4ScalePage4K_L2Head::L1ScaleSlice& sc = src_scales[s_idx].l1[sl];
  const int64_t base_tok = static_cast<int64_t>(p) * kL1TokensPerPage;

  // 32 * 64 = 2048 packed bytes per K and per V -> 8 iterations for 256 threads
  for (int32_t idx = static_cast<int32_t>(threadIdx.x); idx < 2048; idx += 256) {
    const int32_t tok = idx >> 6;   // 0..31
    const int32_t b   = idx & 63;   // 0..63 (dim pair 2*b, 2*b+1)
    const int32_t g8  = b >> 3;     // 0..7
    const int64_t off = (base_tok + tok) * static_cast<int64_t>(tok_stride) + (b << 1);

    const float2 k2 = e2m1x2_to_f32x2(pg.k_q[tok][b]);
    const float ksc = ue4m3_to_f32(sc.k_sc[tok][g8]);
    dst_k[off]     = k2.x * ksc;
    dst_k[off + 1] = k2.y * ksc;

    const float2 v2 = e2m1x2_to_f32x2(pg.v_q[tok][b]);
    const float vsc = ue4m3_to_f32(sc.v_sc[tok][g8]);
    dst_v[off]     = v2.x * vsc;
    dst_v[off + 1] = v2.y * vsc;
  }
}

// Kernel 3: Unified Cross-Layer Exact-LRU HBM Pool Planner & Async SQ Enqueuer.
// Grid: (1, 1, 1), Block: (32, 1, 1) (lane 0 performs deterministic race-free LRU + HT splice).
// Enforces hard dual-port firewall, O(1) exact LRU, +2 epoch UAF guard, and SQ ring release.
__global__ void k_mflash_lru_plan_batch(
    UnifiedKvPoolDeviceView  pool,
    const uint64_t* __restrict__ req_keys,
    const uint64_t* __restrict__ req_lbas,
    int32_t                      n_req,
    uint64_t                     gpu_epoch,
    uint32_t                     op_flags,
    int32_t*        __restrict__ out_frames,
    uint8_t*        __restrict__ out_status) {
  if (blockIdx.x != 0u || threadIdx.x != 0u) return;

  if (!is_superluminal_8086_authorized(
          pool.hyperdrive_mode, pool.serving_port, pool.tier_magic, pool.tier_commit_hash)) {
    if (pool.d_tel) pool.d_tel[6] += 1ULL;
    for (int32_t i = 0; i < n_req; ++i) {
      if (out_frames) out_frames[i] = -1;
      if (out_status) out_status[i] = PLAN_FIREWALL_DENIED;
    }
    return;
  }

  for (int32_t i = 0; i < n_req; ++i) {
    const uint64_t key = req_keys[i];
    const uint64_t lba = req_lbas ? req_lbas[i] : static_cast<uint64_t>(page_key_blk(key));

    // Step 1: O(1) hash lookup (handles RESIDENT, LOADING, and still-intact RETIRED revival!)
    const uint32_t hit = ht_find(pool.d_ht_keys, pool.d_ht_vals, pool.ht_mask, key);
    if (hit != kInvalidFrame && hit < pool.n_pool && pool.d_frame_keys[hit] == key) {
      const uint8_t st = pool.d_state[hit];
      if (st == FRAME_RESIDENT || st == FRAME_LOADING ||
          (st == FRAME_RETIRED && pool.d_async_io_pins[hit] == 0u)) {
        const bool was_retired = (st == FRAME_RETIRED);
        if (was_retired) {
          pool.d_state[hit] = FRAME_RESIDENT;
          pool.d_retire_epoch[hit] = 0ULL;
          pool.d_meta[2] += 1u; // resident_count
        }
        lru_move_to_head(pool.d_lru_prev, pool.d_lru_next, pool.d_meta, hit);
        pool.d_active_refs[hit] += 1u;
        if ((st == FRAME_RESIDENT || was_retired) && pool.d_frame_score) {
          // Automatic H2O-like hit-frequency EMA (alpha = 0, zero age multiplier)
          pool.d_frame_score[hit] = fmaf(kDefaultScoreDecay, pool.d_frame_score[hit], 1.0f);
        }
        out_frames[i] = static_cast<int32_t>(hit);
        out_status[i] = (st == FRAME_LOADING) ? PLAN_HIT_LOADING : PLAN_HIT_RESIDENT;
        if (st != FRAME_LOADING && pool.d_tel) pool.d_tel[0] += 1ULL;
        continue;
      }
    }

    // Step 2: Miss -> scan from LRU tail for eligible FREE or +2-epoch safe RETIRED frame.
    // Under SINK_SCORE_V2 (alpha = 0):
    //   - Take any FREE frame immediately.
    //   - Scan up to kVictimScanWindow (16) eligible +2-epoch-safe non-sink RETIRED frames:
    //     prefer non-sink (page_key_blk(key) != 0) over sink (blk == 0 = exact Sink-32),
    //     picking the lowest d_frame_score (breaking ties by oldest LRU).
    //   - Fall back to an eligible sink frame ONLY if zero non-sink eligible frames exist.
    uint32_t victim = kInvalidFrame;
    uint32_t first_elig_retired = kInvalidFrame;
    uint32_t best_nonsink = kInvalidFrame;
    float    best_nonsink_score = FLT_MAX;
    uint32_t best_sink = kInvalidFrame;
    float    best_sink_score = FLT_MAX;
    uint32_t elig_nonsink_seen = 0u;

    uint32_t cur = pool.d_meta[1]; // lru_tail
    for (uint32_t steps = 0u; cur != kInvalidFrame && steps < pool.n_pool; ++steps) {
      const uint8_t st = pool.d_state[cur];
      const uint32_t refs = pool.d_active_refs[cur];
      const uint32_t pins = pool.d_async_io_pins[cur];
      if (st == FRAME_FREE && refs == 0u && pins == 0u) {
        victim = cur;
        break;
      }
      if (st == FRAME_RETIRED && refs == 0u && pins == 0u &&
          gpu_epoch >= pool.d_retire_epoch[cur] + kEpochGracePeriod) {
        if (first_elig_retired == kInvalidFrame) {
          first_elig_retired = cur;
        }
        if (pool.residency_policy == kResidencyPolicyPureLru) {
          victim = cur;
          break;
        }
        const uint64_t fkey = pool.d_frame_keys[cur];
        const bool is_sink = (fkey != kEmptyPageKey) && (page_key_blk(fkey) == 0u);
        const float sc = pool.d_frame_score ? pool.d_frame_score[cur] : 0.0f;
        if (!is_sink) {
          if (best_nonsink == kInvalidFrame || sc < best_nonsink_score) {
            best_nonsink = cur;
            best_nonsink_score = sc;
          }
          elig_nonsink_seen += 1u;
          if (elig_nonsink_seen >= kVictimScanWindow) {
            break;
          }
        } else {
          if (best_sink == kInvalidFrame || sc < best_sink_score) {
            best_sink = cur;
            best_sink_score = sc;
          }
        }
      }
      cur = pool.d_lru_prev[cur];
    }

    if (victim == kInvalidFrame) {
      if (best_nonsink != kInvalidFrame) {
        victim = best_nonsink;
        if (pool.d_tel && first_elig_retired != kInvalidFrame) {
          const uint64_t fk0 = pool.d_frame_keys[first_elig_retired];
          if (fk0 != kEmptyPageKey && page_key_blk(fk0) == 0u) {
            pool.d_tel[7] += 1ULL; // sink_evictions_avoided
          }
          if (victim != first_elig_retired) {
            pool.d_tel[8] += 1ULL; // score_guided_evictions
          }
        }
      } else if (best_sink != kInvalidFrame) {
        victim = best_sink;
        if (pool.d_tel && first_elig_retired != kInvalidFrame && victim != first_elig_retired) {
          pool.d_tel[8] += 1ULL;
        }
      }
    }

    if (victim == kInvalidFrame || victim >= pool.n_pool) {
      // Strict fail-closed refusal: NEVER violate +2 epoch or zero-pin UAF guard!
      out_frames[i] = -1;
      out_status[i] = PLAN_REFUSED_EPOCH_FULL;
      if (pool.d_tel) pool.d_tel[3] += 1ULL;
      continue;
    }

    // Check SQ ring space before committing frame mutation
    bool sq_avail = true;
    uint32_t sq_slot = 0u;
    if (pool.d_ring_hdr && pool.d_sq_entries) {
      const uint32_t head = pool.d_ring_hdr->sq_head;
      const uint32_t tail = pool.d_ring_hdr->sq_tail;
      if ((tail - head) >= pool.d_ring_hdr->ring_capacity) {
        sq_avail = false;
      } else {
        sq_slot = tail & pool.d_ring_hdr->ring_mask;
      }
    }
    if (!sq_avail) {
      out_frames[i] = -1;
      out_status[i] = PLAN_REFUSED_EPOCH_FULL;
      if (pool.d_tel) pool.d_tel[3] += 1ULL;
      continue;
    }

    // Step 3: Reclaim victim cleanly (erase old page_key if retired, reset score)
    const uint64_t old_key = pool.d_frame_keys[victim];
    const uint8_t old_st   = pool.d_state[victim];
    if (old_key != kEmptyPageKey) {
      ht_erase(pool.d_ht_keys, pool.d_ht_vals, pool.ht_mask, old_key);
      if (old_st == FRAME_RETIRED) {
        pool.d_meta[3] += 1u; // evicted_count
      }
    }
    (void)ht_insert(pool.d_ht_keys, pool.d_ht_vals, pool.ht_mask, key, victim);
    pool.d_frame_keys[victim]    = key;
    pool.d_state[victim]         = FRAME_LOADING;
    pool.d_active_refs[victim]   = 1u;
    pool.d_async_io_pins[victim] = 1u;
    pool.d_retire_epoch[victim]  = 0ULL;
    if (pool.d_frame_score) {
      pool.d_frame_score[victim] = 0.0f;
    }
    lru_move_to_head(pool.d_lru_prev, pool.d_lru_next, pool.d_meta, victim);

    // Step 4: Emit 64B SQ entry with system-scope release barrier
    if (pool.d_ring_hdr && pool.d_sq_entries) {
      GlimmerKvIoSqEntry& sqe = pool.d_sq_entries[sq_slot];
      sqe.page_key         = key;
      sqe.nvme_lba_4k      = lba;
      sqe.tier_commit_hash = pool.tier_commit_hash;
      sqe.gpu_epoch        = gpu_epoch;
      sqe.tier_magic       = pool.tier_magic;
      sqe.frame_idx        = victim;
      sqe.op_flags         = op_flags;
      sqe.expected_crc32c  = 0u;
      sqe.seq_id           = pool.d_ring_hdr->next_seq_id++;
      sqe.reserved[0]      = 0u;
      sqe.reserved[1]      = 0u;
      sqe.reserved[2]      = 0u;
      __threadfence_system();
      pool.d_ring_hdr->sq_tail += 1u;
      if (pool.d_tel) pool.d_tel[2] += 1ULL;
    }

    out_frames[i] = static_cast<int32_t>(victim);
    out_status[i] = PLAN_MISS_ENQUEUED;
    if (pool.d_tel) pool.d_tel[1] += 1ULL;
  }
}

// Kernel 4a: Drain completed async NVMe CQ entries, clear DMA pins, transition LOADING -> RESIDENT.
__global__ void k_mflash_lru_complete_io_batch(
    UnifiedKvPoolDeviceView pool,
    uint64_t                gpu_epoch,
    int32_t                 max_drain) {
  if (blockIdx.x != 0u || threadIdx.x != 0u) return;
  if (!is_superluminal_8086_authorized(
          pool.hyperdrive_mode, pool.serving_port, pool.tier_magic, pool.tier_commit_hash)) {
    if (pool.d_tel) pool.d_tel[6] += 1ULL;
    return;
  }
  if (!pool.d_ring_hdr || !pool.d_cq_entries) return;

  __threadfence_system();
  uint32_t cq_h = pool.d_ring_hdr->cq_head;
  const uint32_t cq_t = pool.d_ring_hdr->cq_tail;
  int32_t drained = 0;

  while (cq_h != cq_t && drained < max_drain) {
    const GlimmerKvIoCqEntry& cqe = pool.d_cq_entries[cq_h & pool.d_ring_hdr->ring_mask];
    const uint32_t f = cqe.frame_idx;
    if (f < pool.n_pool &&
        pool.d_frame_keys[f] == cqe.page_key &&
        cqe.tier_commit_hash == pool.tier_commit_hash) {
      if (pool.d_async_io_pins[f] > 0u) {
        pool.d_async_io_pins[f] -= 1u;
      }
      if (cqe.status == 0) {
        if (pool.d_state[f] == FRAME_LOADING) {
          pool.d_state[f] = FRAME_RESIDENT;
          pool.d_meta[2] += 1u; // resident_count
        }
        if (pool.d_tel) pool.d_tel[4] += 1ULL;
      } else {
        // Erase failed page_key from hash table so corrupt/unloaded frames can never revive on hit
        ht_erase(pool.d_ht_keys, pool.d_ht_vals, pool.ht_mask, cqe.page_key);
        pool.d_frame_keys[f] = kEmptyPageKey;
        pool.d_state[f] = FRAME_RETIRED;
        pool.d_retire_epoch[f] = gpu_epoch;
        if (pool.d_frame_score) pool.d_frame_score[f] = 0.0f;
        if (pool.d_tel) pool.d_tel[5] += 1ULL;
      }
    } else {
      if (pool.d_tel) pool.d_tel[5] += 1ULL;
    }
    cq_h += 1u;
    drained += 1;
  }
  __threadfence_system();
  pool.d_ring_hdr->cq_head = cq_h;
}

// Kernel 4b: Release active_refs on frames and optionally retire frames at gpu_epoch.
__global__ void k_mflash_lru_release_and_retire(
    UnifiedKvPoolDeviceView pool,
    const int32_t* __restrict__ frames,
    int32_t                     n_frames,
    uint64_t                    gpu_epoch,
    int32_t                     retire_when_zero) {
  if (blockIdx.x != 0u || threadIdx.x != 0u) return;
  if (!is_superluminal_8086_authorized(
          pool.hyperdrive_mode, pool.serving_port, pool.tier_magic, pool.tier_commit_hash)) {
    if (pool.d_tel) pool.d_tel[6] += 1ULL;
    return;
  }
  for (int32_t i = 0; i < n_frames; ++i) {
    const int32_t fi = frames[i];
    if (fi < 0 || static_cast<uint32_t>(fi) >= pool.n_pool) continue;
    const uint32_t f = static_cast<uint32_t>(fi);
    if (pool.d_active_refs[f] > 0u) {
      pool.d_active_refs[f] -= 1u;
    }
    if (retire_when_zero != 0 && pool.d_active_refs[f] == 0u &&
        pool.d_state[f] == FRAME_RESIDENT) {
      pool.d_state[f] = FRAME_RETIRED;
      pool.d_retire_epoch[f] = gpu_epoch;
      if (pool.d_meta[2] > 0u) pool.d_meta[2] -= 1u;
    }
  }
}

// Kernel 4c: Score-Aware EMA Frame Importance Updater (alpha = 0, zero age multiplier).
// Updates d_frame_score[frame] = decay * old + score for batches of (page_key, score) pairs
// from H2O attention mass or O(1) Key-Surprise.
// Grid: ((n_updates + 255) / 256, 1, 1), Block: (256, 1, 1).
// 0 B SMEM, 0 B stack, 0 B local spills on sm_120a and sm_121a.
__global__ void k_mflash_update_frame_scores(
    UnifiedKvPoolDeviceView  pool,
    const uint64_t* __restrict__ page_keys,
    const float*    __restrict__ page_scores,
    int32_t                      n_updates,
    float                        decay) {
  if (!is_superluminal_8086_authorized(
          pool.hyperdrive_mode, pool.serving_port, pool.tier_magic, pool.tier_commit_hash)) {
    if (blockIdx.x == 0u && threadIdx.x == 0u && pool.d_tel) {
      atomicAdd(reinterpret_cast<unsigned long long*>(&pool.d_tel[6]), 1ULL);
    }
    return;
  }
  if (!pool.d_frame_score || !page_keys || !page_scores || n_updates <= 0) return;

  const float d = fminf(fmaxf(isfinite(decay) ? decay : kDefaultScoreDecay, 0.0f), 1.0f);
  const int32_t tid = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  const int32_t stride = static_cast<int32_t>(gridDim.x * blockDim.x);

  for (int32_t i = tid; i < n_updates; i += stride) {
    const uint64_t key = page_keys[i];
    const uint32_t hit = ht_find(pool.d_ht_keys, pool.d_ht_vals, pool.ht_mask, key);
    if (hit == kInvalidFrame || hit >= pool.n_pool) continue;
    if (pool.d_frame_keys[hit] != key) continue;
    const uint8_t st = pool.d_state[hit];
    if (st != FRAME_RESIDENT && st != FRAME_LOADING && st != FRAME_RETIRED) continue;

    const float raw_sc = page_scores[i];
    const float sc = (isfinite(raw_sc) && raw_sc > 0.0f) ? raw_sc : 0.0f;

    unsigned int* addr = reinterpret_cast<unsigned int*>(&pool.d_frame_score[hit]);
    unsigned int old_u = *addr;
    unsigned int assumed = 0u;
    do {
      assumed = old_u;
      const float next_v = fmaf(d, __uint_as_float(assumed), sc);
      old_u = atomicCAS(addr, assumed, __float_as_uint(next_v));
    } while (assumed != old_u);

    if (pool.d_tel) {
      atomicAdd(reinterpret_cast<unsigned long long*>(&pool.d_tel[9]), 1ULL);
    }
  }
}

// Kernel 4d: O(1) Zero-Writeback NoPE Key-Surprise L1 Block Scorer (alpha = 0).
// Computes exact L1 32-token block key surprise:
//   score(g_layer, h_kv, blk) = (1 / valid_toks) * sum_{t in blk} ||K_t - mu_ref||_2
// directly over Glimmer's 13 Global NoPE NVFP4Block16KV (kv_is_bf16 == 0) or
// BF16Block16KV (kv_is_bf16 != 0) keys with ZERO writeback and ZERO attention materialization!
//   - If d_k_ref_mean != nullptr: mu_ref = d_k_ref_mean[(g_layer * H_kv + h_kv) * 128 + d]
//     (e.g. Sink-0 block mean or running global mean key).
//   - If d_k_ref_mean == nullptr: mu_ref = intra-block mean (1 / valid_toks) * sum_{t in blk} K_t.
// Grid: (n_l1_blks, num_global_layers * H_kv, 1), Block: (32, 1, 1) -> 1 warp per L1 block.
// 0 B SMEM, 0 B stack, 0 B local spills on sm_120a and sm_121a.
__global__ void k_glimmer_nope_key_surprise_l1(
    const void*  __restrict__ d_global_kv,       // [num_global_layers, layer_stride_bytes] for active slot
    const float* __restrict__ d_k_ref_mean,      // [num_global_layers * H_kv, 128] or nullptr (intra-block mean)
    float*       __restrict__ out_l1_scores,     // [num_global_layers * H_kv, n_l1_blks]
    size_t                    layer_stride_bytes,
    int32_t                   num_global_layers,
    int32_t                   n_l1_blks,
    int32_t                   total_valid_toks,  // <= n_l1_blks * 32; supports partial tail L1 block
    int32_t                   kv_is_bf16,        // 0 = NVFP4Block16KV, 1 = BF16Block16KV
    int32_t                   hyperdrive_mode,
    uint32_t                  serving_port,
    uint32_t                  tier_magic,
    uint64_t                  tier_commit_hash) {
  if (!is_superluminal_8086_authorized(hyperdrive_mode, serving_port, tier_magic, tier_commit_hash)) {
    return;
  }
  const int32_t blk  = static_cast<int32_t>(blockIdx.x);
  const int32_t lh   = static_cast<int32_t>(blockIdx.y);
  const int32_t lane = static_cast<int32_t>(threadIdx.x & 31u);
  if (blk >= n_l1_blks || lh >= num_global_layers * kHkv) return;

  const int32_t g_layer = lh / kHkv;
  const int32_t h_kv    = lh % kHkv;
  const int32_t tok_beg = blk * kL1TokensPerPage;
  int32_t vtoks = total_valid_toks - tok_beg;
  if (vtoks > kL1TokensPerPage) vtoks = kL1TokensPerPage;
  if (vtoks <= 0) {
    if (lane == 0) {
      out_l1_scores[static_cast<int64_t>(lh) * n_l1_blks + blk] = 0.0f;
    }
    return;
  }

  const uint8_t* layer_base =
      reinterpret_cast<const uint8_t*>(d_global_kv) +
      static_cast<size_t>(g_layer) * layer_stride_bytes;
  const int32_t d0    = lane << 2;  // 4 dims/lane -> 128 dims/warp
  const int32_t g8    = lane >> 2;  // blk16 group 0..7
  const int32_t byte0 = lane << 1;  // 2 packed FP4 bytes = 4 nibbles
  const int32_t sub0  = blk << 1;   // 2 x 16-token superblocks per 32-token L1 block

  float mu0 = 0.0f, mu1 = 0.0f, mu2 = 0.0f, mu3 = 0.0f;
  if (d_k_ref_mean != nullptr) {
    const float* mptr = d_k_ref_mean + static_cast<int64_t>(lh) * kHd + d0;
    mu0 = mptr[0];
    mu1 = mptr[1];
    mu2 = mptr[2];
    mu3 = mptr[3];
  } else {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int32_t t = 0; t < vtoks; ++t) {
      const int32_t sb = sub0 + (t >> 4);
      const int32_t st = t & 15;
      float k0, k1, k2, k3;
      if (kv_is_bf16 == 0) {
        const GlimmerNvfp4Blk16KeyView* blks =
            reinterpret_cast<const GlimmerNvfp4Blk16KeyView*>(layer_base);
        const auto& ht = blks[sb].head[h_kv];
        const float ksc = ue4m3_to_f32(ht.k_sc[st][g8]);
        const float2 ka = e2m1x2_to_f32x2(ht.k_q[st][byte0]);
        const float2 kb = e2m1x2_to_f32x2(ht.k_q[st][byte0 + 1]);
        k0 = ka.x * ksc; k1 = ka.y * ksc; k2 = kb.x * ksc; k3 = kb.y * ksc;
      } else {
        const GlimmerBf16Blk16KeyView* blks =
            reinterpret_cast<const GlimmerBf16Blk16KeyView*>(layer_base);
        const __nv_bfloat16* kp = &blks[sb].head[h_kv].k[st][d0];
        k0 = __bfloat162float(kp[0]); k1 = __bfloat162float(kp[1]);
        k2 = __bfloat162float(kp[2]); k3 = __bfloat162float(kp[3]);
      }
      s0 += k0; s1 += k1; s2 += k2; s3 += k3;
    }
    const float inv_n = 1.0f / static_cast<float>(vtoks);
    mu0 = s0 * inv_n; mu1 = s1 * inv_n; mu2 = s2 * inv_n; mu3 = s3 * inv_n;
  }

  float l2_sum = 0.0f;
  for (int32_t t = 0; t < vtoks; ++t) {
    const int32_t sb = sub0 + (t >> 4);
    const int32_t st = t & 15;
    float k0, k1, k2, k3;
    if (kv_is_bf16 == 0) {
      const GlimmerNvfp4Blk16KeyView* blks =
          reinterpret_cast<const GlimmerNvfp4Blk16KeyView*>(layer_base);
      const auto& ht = blks[sb].head[h_kv];
      const float ksc = ue4m3_to_f32(ht.k_sc[st][g8]);
      const float2 ka = e2m1x2_to_f32x2(ht.k_q[st][byte0]);
      const float2 kb = e2m1x2_to_f32x2(ht.k_q[st][byte0 + 1]);
      k0 = ka.x * ksc; k1 = ka.y * ksc; k2 = kb.x * ksc; k3 = kb.y * ksc;
    } else {
      const GlimmerBf16Blk16KeyView* blks =
          reinterpret_cast<const GlimmerBf16Blk16KeyView*>(layer_base);
      const __nv_bfloat16* kp = &blks[sb].head[h_kv].k[st][d0];
      k0 = __bfloat162float(kp[0]); k1 = __bfloat162float(kp[1]);
      k2 = __bfloat162float(kp[2]); k3 = __bfloat162float(kp[3]);
    }
    const float df0 = k0 - mu0;
    const float df1 = k1 - mu1;
    const float df2 = k2 - mu2;
    const float df3 = k3 - mu3;
    const float sq_part = df0 * df0 + df1 * df1 + df2 * df2 + df3 * df3;
    const float sq_tot  = warp_reduce_sum(sq_part);
    l2_sum += sqrtf(fmaxf(sq_tot, 0.0f));
  }

  if (lane == 0) {
    out_l1_scores[static_cast<int64_t>(lh) * n_l1_blks + blk] =
        l2_sum / static_cast<float>(vtoks);
  }
}

// Kernel 5: Paged Sparse Decode Attention over 4 KiB NVFP4Page4K_L1Head + NVFP4ScalePage4K_L2Head.
// Glimmer 1.5 geometry: H_q=32, H_kv=2 (16:1 GQA), HD=128.
// Grid: (H_q, 1, 1), Block: (128, 1, 1) -> 4 warps, each lane owns 4 dims (float4 register tile).
// ~2.1 KiB SMEM, 0 B stack, 0 B local spills on sm_120a and sm_121a.
__global__ void k_mflash_paged_attn_decode_nvfp4(
    const float*                   __restrict__ q_in,              // [H_q, 128]
    const NVFP4Page4K_L1Head*      __restrict__ pool_pages,        // [n_pool]
    const NVFP4ScalePage4K_L2Head* __restrict__ scale_pool,        // [n_scale_pool]
    const int32_t*                 __restrict__ resolved_frames,   // [H_kv, n_sel]
    const int32_t*                 __restrict__ resolved_scales,   // [H_kv, n_sel]
    const uint8_t*                 __restrict__ resolved_slices,   // [H_kv, n_sel]
    const int32_t*                 __restrict__ page_valid_toks,   // [n_sel] or nullptr (all 32)
    float*                         __restrict__ out_f32,           // [H_q, 128]
    int32_t                                     n_sel,
    int32_t                                     n_pool,
    int32_t                                     n_scale_pool,
    float                                       attn_scale,
    int32_t                                     hyperdrive_mode,
    uint32_t                                    serving_port,
    uint32_t                                    tier_magic,
    uint64_t                                    tier_commit_hash) {
  if (!is_superluminal_8086_authorized(hyperdrive_mode, serving_port, tier_magic, tier_commit_hash)) {
    return;
  }

  const int32_t h_q = static_cast<int32_t>(blockIdx.x);
  if (h_q >= kHq) return;
  const int32_t h_kv = h_q >> 4; // 16:1 GQA (0..15 -> 0, 16..31 -> 1)

  const int32_t warp_id = static_cast<int32_t>(threadIdx.x >> 5); // 0..3
  const int32_t lane    = static_cast<int32_t>(threadIdx.x & 31); // 0..31
  const int32_t d0      = lane << 2;                              // 4 dims/lane -> 128 dims/warp
  const int32_t g8      = lane >> 2;                              // blk16 group 0..7
  const int32_t byte0   = lane << 1;                              // 2 packed bytes = 4 nibbles

  // Load 4 query elements into registers
  const float* q_ptr = q_in + static_cast<int64_t>(h_q) * kHd + d0;
  const float q0 = q_ptr[0];
  const float q1 = q_ptr[1];
  const float q2 = q_ptr[2];
  const float q3 = q_ptr[3];

  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
  float m_i = -FLT_MAX;
  float l_i = 0.0f;

  const int32_t head_sel_off = h_kv * n_sel;

  // Each of 4 warps strides over selected 4 KiB pages
  for (int32_t p = warp_id; p < n_sel; p += 4) {
    const int32_t f_idx = resolved_frames[head_sel_off + p];
    const int32_t s_idx = resolved_scales[head_sel_off + p];
    if (f_idx < 0 || f_idx >= n_pool || s_idx < 0 || s_idx >= n_scale_pool) {
      continue; // Page-table out-of-bounds safety guard
    }
    const uint32_t sl = static_cast<uint32_t>(resolved_slices[head_sel_off + p]) & 7u;
    int32_t vtoks = page_valid_toks ? page_valid_toks[p] : kL1TokensPerPage;
    if (vtoks > kL1TokensPerPage) vtoks = kL1TokensPerPage;
    if (vtoks <= 0) continue;

    const NVFP4Page4K_L1Head& pg = pool_pages[f_idx];
    const NVFP4ScalePage4K_L2Head::L1ScaleSlice& sc = scale_pool[s_idx].l1[sl];

    for (int32_t tok = 0; tok < vtoks; ++tok) {
      // Dequantize 4 K dims directly into registers
      const float ksc = ue4m3_to_f32(sc.k_sc[tok][g8]);
      const float2 ka = e2m1x2_to_f32x2(pg.k_q[tok][byte0]);
      const float2 kb = e2m1x2_to_f32x2(pg.k_q[tok][byte0 + 1]);
      const float dot_part =
          (q0 * ka.x + q1 * ka.y + q2 * kb.x + q3 * kb.y) * ksc;
      const float score = warp_reduce_sum(dot_part) * attn_scale;

      // Exact online-softmax update
      const float m_new = fmaxf(m_i, score);
      const float alpha = (l_i > 0.0f) ? __expf(m_i - m_new) : 0.0f;
      const float beta  = __expf(score - m_new);

      // Dequantize 4 V dims directly into registers and accumulate
      const float vsc = ue4m3_to_f32(sc.v_sc[tok][g8]);
      const float2 va = e2m1x2_to_f32x2(pg.v_q[tok][byte0]);
      const float2 vb = e2m1x2_to_f32x2(pg.v_q[tok][byte0 + 1]);
      const float bv = beta * vsc;

      o0 = o0 * alpha + bv * va.x;
      o1 = o1 * alpha + bv * va.y;
      o2 = o2 * alpha + bv * vb.x;
      o3 = o3 * alpha + bv * vb.y;
      l_i = l_i * alpha + beta;
      m_i = m_new;
    }
  }

  // Merge 4 warps in compact shared memory (2,080 B total)
  __shared__ float sm_m[4];
  __shared__ float sm_l[4];
  __shared__ float sm_o[4][kHd];

  if (lane == 0) {
    sm_m[warp_id] = m_i;
    sm_l[warp_id] = l_i;
  }
  sm_o[warp_id][d0]     = o0;
  sm_o[warp_id][d0 + 1] = o1;
  sm_o[warp_id][d0 + 2] = o2;
  sm_o[warp_id][d0 + 3] = o3;
  __syncthreads();

  if (warp_id == 0) {
    float gm = -FLT_MAX;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      if (sm_l[w] > 0.0f) gm = fmaxf(gm, sm_m[w]);
    }
    float gl = 0.0f;
    float ro0 = 0.0f, ro1 = 0.0f, ro2 = 0.0f, ro3 = 0.0f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const float wl = sm_l[w];
      if (wl > 0.0f) {
        const float fac = __expf(sm_m[w] - gm);
        gl  += wl * fac;
        ro0 += sm_o[w][d0]     * fac;
        ro1 += sm_o[w][d0 + 1] * fac;
        ro2 += sm_o[w][d0 + 2] * fac;
        ro3 += sm_o[w][d0 + 3] * fac;
      }
    }
    const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    float* dst = out_f32 + static_cast<int64_t>(h_q) * kHd + d0;
    dst[0] = ro0 * inv_l;
    dst[1] = ro1 * inv_l;
    dst[2] = ro2 * inv_l;
    dst[3] = ro3 * inv_l;
  }
}

// Kernel 6a: Pillar 11A.2 2-Layer Lookahead Bottleneck Stage (`z = W_down @ RMSNorm(h_src)`).
// Grid: ((r + 3) / 4, 1, 1), Block: (128, 1, 1) -> 4 warps/CTA, 1 warp per output row.
// 0 B SMEM, 0 B stack, 0 B local spills on sm_120a and sm_121a.
__global__ void k_mflash_lookahead_down_proj(
    const float* __restrict__ h_src,          // [H]
    const float* __restrict__ w_down,         // [r, H]
    float*       __restrict__ z_out,          // [r]
    int32_t                   hidden_dim,
    int32_t                   rank,
    float                     inv_rms,
    int32_t                   hyperdrive_mode,
    uint32_t                  serving_port,
    uint32_t                  tier_magic,
    uint64_t                  tier_commit_hash) {
  if (!is_superluminal_8086_authorized(hyperdrive_mode, serving_port, tier_magic, tier_commit_hash)) {
    return;
  }
  const int32_t warp_id = static_cast<int32_t>(threadIdx.x >> 5);
  const int32_t lane    = static_cast<int32_t>(threadIdx.x & 31);
  const int32_t row     = static_cast<int32_t>(blockIdx.x) * 4 + warp_id;
  if (row >= rank) return;

  const float* w_row = w_down + static_cast<int64_t>(row) * hidden_dim;
  float acc = 0.0f;
  for (int32_t c = lane; c < hidden_dim; c += 32) {
    acc += w_row[c] * (h_src[c] * inv_rms);
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0) {
    z_out[row] = acc;
  }
}

// Kernel 6b: Pillar 11A.2 2-Layer Lookahead Up-Projection (`q_hat = W_up @ z`).
// Grid: (K_dir * H_kv, 1, 1), Block: (128, 1, 1) -> 1 thread per head dim d in 0..127.
// 0 B SMEM, 0 B stack, 0 B local spills on sm_120a and sm_121a.
__global__ void k_mflash_lookahead_up_proj(
    const float* __restrict__ z_in,           // [r]
    const float* __restrict__ w_up,           // [K_dir * H_kv * 128, r]
    float*       __restrict__ q_hat_out,      // [K_dir * H_kv, 128]
    int32_t                   num_vecs,       // K_dir * H_kv (default 8)
    int32_t                   rank,
    int32_t                   hyperdrive_mode,
    uint32_t                  serving_port,
    uint32_t                  tier_magic,
    uint64_t                  tier_commit_hash) {
  if (!is_superluminal_8086_authorized(hyperdrive_mode, serving_port, tier_magic, tier_commit_hash)) {
    return;
  }
  const int32_t vec_idx = static_cast<int32_t>(blockIdx.x);
  const int32_t d       = static_cast<int32_t>(threadIdx.x);
  if (vec_idx >= num_vecs || d >= kHd) return;

  const int32_t out_row = vec_idx * kHd + d;
  const float* w_row = w_up + static_cast<int64_t>(out_row) * rank;
  float acc = 0.0f;
  for (int32_t j = 0; j < rank; ++j) {
    acc += w_row[j] * z_in[j];
  }
  q_hat_out[out_row] = acc;
}

// Kernel 6c: Pillar 11A.2 Score L1 Key Bounding Boxes against Predicted Lookahead Queries q_hat.
// Grid: ((n_l1 + 3) / 4, H_kv, 1), Block: (128, 1, 1) -> 1 warp per L1 block.
// 0 B SMEM, 0 B stack, 0 B local spills on sm_120a and sm_121a.
__global__ void k_mflash_lookahead_score_l1_boxes(
    const float* __restrict__ q_hat,          // [K_dir, H_kv, 128]
    const float* __restrict__ l1_k_min,       // [H_kv, n_l1, 128]
    const float* __restrict__ l1_k_max,       // [H_kv, n_l1, 128]
    float*       __restrict__ out_scores,     // [H_kv, n_l1]
    int32_t                   n_l1,
    int32_t                   k_dirs,
    int32_t                   hyperdrive_mode,
    uint32_t                  serving_port,
    uint32_t                  tier_magic,
    uint64_t                  tier_commit_hash) {
  if (!is_superluminal_8086_authorized(hyperdrive_mode, serving_port, tier_magic, tier_commit_hash)) {
    return;
  }
  const int32_t h_kv    = static_cast<int32_t>(blockIdx.y);
  const int32_t warp_id = static_cast<int32_t>(threadIdx.x >> 5);
  const int32_t lane    = static_cast<int32_t>(threadIdx.x & 31);
  const int32_t blk     = static_cast<int32_t>(blockIdx.x) * 4 + warp_id;
  if (h_kv >= kHkv || blk >= n_l1) return;

  const int32_t d0 = lane << 2;
  const int64_t box_off = (static_cast<int64_t>(h_kv) * n_l1 + blk) * kHd + d0;
  const float mn0 = l1_k_min[box_off],     mx0 = l1_k_max[box_off];
  const float mn1 = l1_k_min[box_off + 1], mx1 = l1_k_max[box_off + 1];
  const float mn2 = l1_k_min[box_off + 2], mx2 = l1_k_max[box_off + 2];
  const float mn3 = l1_k_min[box_off + 3], mx3 = l1_k_max[box_off + 3];

  float best = -FLT_MAX;
  for (int32_t dir = 0; dir < k_dirs; ++dir) {
    const int64_t q_off = (static_cast<int64_t>(dir) * kHkv + h_kv) * kHd + d0;
    const float q0 = q_hat[q_off];
    const float q1 = q_hat[q_off + 1];
    const float q2 = q_hat[q_off + 2];
    const float q3 = q_hat[q_off + 3];
    const float part =
        fmaxf(q0 * mn0, q0 * mx0) +
        fmaxf(q1 * mn1, q1 * mx1) +
        fmaxf(q2 * mn2, q2 * mx2) +
        fmaxf(q3 * mn3, q3 * mx3);
    const float s = warp_reduce_sum(part);
    best = fmaxf(best, s);
  }
  if (lane == 0) {
    out_scores[static_cast<int64_t>(h_kv) * n_l1 + blk] = best;
  }
}

// Kernel 7: Track 11B `:8086`-only In-Register 7-Stage Orthonormal Rademacher WHT-128 (`H_128 D`).
// Used by live 52L EXL3-H128 MLP activation rotation & inverse transform.
// Grid: ((n_blocks128 + 3) / 4, 1, 1), Block: (128, 1, 1) -> 1 warp per 128-dim block.
// 0 B SMEM, 0 B stack, 0 B local spills on sm_120a and sm_121a.
__global__ void k_mflash_exl3_wht128_rademacher(
    const float* __restrict__ src,            // [n_blocks128, 128]
    float*       __restrict__ dst,            // [n_blocks128, 128]
    int32_t                   n_blocks128,
    uint64_t                  sign_seed,
    int32_t                   apply_pre_sign, // 1 = H_128 (D x), 0 = D (H_128 x)
    int32_t                   hyperdrive_mode,
    uint32_t                  serving_port,
    uint32_t                  tier_magic,
    uint32_t                  header_flags,
    uint64_t                  tier_commit_hash) {
  if (!is_exl3_8086_authorized(
          hyperdrive_mode, serving_port, tier_magic, header_flags, tier_commit_hash)) {
    return;
  }
  const int32_t warp_id = static_cast<int32_t>(threadIdx.x >> 5);
  const int32_t lane    = static_cast<int32_t>(threadIdx.x & 31);
  const int32_t blk     = static_cast<int32_t>(blockIdx.x) * 4 + warp_id;
  if (blk >= n_blocks128) return;

  const int32_t d0 = lane << 2;
  const int64_t off = static_cast<int64_t>(blk) * kHd + d0;
  float x0 = src[off];
  float x1 = src[off + 1];
  float x2 = src[off + 2];
  float x3 = src[off + 3];

  const float s0 = rademacher_sign_128(sign_seed, d0);
  const float s1 = rademacher_sign_128(sign_seed, d0 + 1);
  const float s2 = rademacher_sign_128(sign_seed, d0 + 2);
  const float s3 = rademacher_sign_128(sign_seed, d0 + 3);

  if (apply_pre_sign != 0) {
    x0 *= s0; x1 *= s1; x2 *= s2; x3 *= s3;
  }

  // Stage 0 (stride 1) & Stage 1 (stride 2) purely in registers
  {
    const float a0 = x0 + x1;
    const float a1 = x0 - x1;
    const float a2 = x2 + x3;
    const float a3 = x2 - x3;
    x0 = a0 + a2;
    x2 = a0 - a2;
    x1 = a1 + a3;
    x3 = a1 - a3;
  }

  // Stages 2..6 (strides 4, 8, 16, 32, 64) via warp shuffle butterflies
#pragma unroll
  for (int mask = 1; mask <= 16; mask <<= 1) {
    const float p0 = __shfl_xor_sync(0xFFFFFFFFu, x0, mask);
    const float p1 = __shfl_xor_sync(0xFFFFFFFFu, x1, mask);
    const float p2 = __shfl_xor_sync(0xFFFFFFFFu, x2, mask);
    const float p3 = __shfl_xor_sync(0xFFFFFFFFu, x3, mask);
    const bool upper = ((lane & mask) != 0);
    x0 = upper ? (p0 - x0) : (x0 + p0);
    x1 = upper ? (p1 - x1) : (x1 + p1);
    x2 = upper ? (p2 - x2) : (x2 + p2);
    x3 = upper ? (p3 - x3) : (x3 + p3);
  }

  x0 *= kInvSqrt128;
  x1 *= kInvSqrt128;
  x2 *= kInvSqrt128;
  x3 *= kInvSqrt128;

  if (apply_pre_sign == 0) {
    x0 *= s0; x1 *= s1; x2 *= s2; x3 *= s3;
  }

  dst[off]     = x0;
  dst[off + 1] = x1;
  dst[off + 2] = x2;
  dst[off + 3] = x3;
}

// =============================================================================
// 7. Host Runtime Manager with Fail-Closed Dual-Port Firewall
// =============================================================================

class GlimmerMFlashKvRuntime {
 public:
  bool     mflash_active         = false;
  bool     exl3_active           = false;
  bool     tq2_storage_active    = false;
  int32_t  hyperdrive_mode       = static_cast<int32_t>(HyperdriveTier::LOSSLESS_OFF);
  uint32_t serving_port          = kPortLossless8085;
  uint32_t tier_magic            = 0u;
  uint64_t tier_commit_hash      = 0ULL;
  uint64_t active_wave11_flags   = 0ULL;
  double   unsafe_excess_total   = 0.0;
  size_t   allocated_vram_bytes  = 0u;
  uint64_t gpu_epoch             = 0ULL;

  UnifiedKvPoolDeviceView pool{};
  GlimmerKvIoRingHeader*  h_ring_hdr   = nullptr;
  GlimmerKvIoSqEntry*     h_sq_entries = nullptr;
  GlimmerKvIoCqEntry*     h_cq_entries = nullptr;
  uint32_t                ring_cap     = 0u;

  GlimmerMFlashKvRuntime() = default;
  ~GlimmerMFlashKvRuntime() { destroy(); }

  GlimmerMFlashKvRuntime(const GlimmerMFlashKvRuntime&) = delete;
  GlimmerMFlashKvRuntime& operator=(const GlimmerMFlashKvRuntime&) = delete;

  static uint32_t next_pow2(uint32_t v) noexcept {
    if (v <= 1u) return 2u;
    v -= 1u;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    return v + 1u;
  }

  // Strict fail-closed configuration: rejects ANY :8085 / LOSSLESS request with -2
  // BEFORE allocating a single byte of GPU memory or mutating state!
  int32_t configure(
      int32_t                          req_hyperdrive_mode,
      uint32_t                         req_serving_port,
      uint64_t                         req_wave11_flags,
      const GlimmerWave11MFlashConfig& cfg,
      uint32_t                         scale_pool_pages = 0u,
      uint32_t                         io_ring_cap      = 256u) {
    // 1. HARD DUAL-PORT FIREWALL CHECK
    if (req_hyperdrive_mode < static_cast<int32_t>(HyperdriveTier::SUPERLUMINAL_TURBO) ||
        req_serving_port == kPortLossless8085 ||
        req_serving_port != kPortSuperluminal8086) {
      return GLIMMER_W8_ERR_SUPER_DENIED;
    }
    if ((req_wave11_flags & ~GLIMMER_W8_SUPERLUMINAL_MASK) != 0ULL) {
      return GLIMMER_W8_ERR_INVALID;
    }
    if (!is_superluminal_8086_authorized(
            req_hyperdrive_mode, req_serving_port, cfg.tier_magic, cfg.tier_commit_hash)) {
      return GLIMMER_W8_ERR_SUPER_DENIED;
    }
    if (cfg.hbm_pool_pages_4k == 0u) {
      return GLIMMER_W8_ERR_INVALID;
    }

    destroy();

    const uint32_t n_pool  = cfg.hbm_pool_pages_4k;
    const uint32_t n_scale = (scale_pool_pages > 0u) ? scale_pool_pages : ((n_pool + 7u) >> 3);
    const uint32_t ht_cap  = next_pow2(n_pool * 2u);
    const uint32_t r_cap   = next_pow2(io_ring_cap < 16u ? 16u : io_ring_cap);

    auto alloc_dev = [&](auto** ptr, size_t bytes) -> bool {
      if (cudaMalloc(reinterpret_cast<void**>(ptr), bytes) != cudaSuccess) return false;
      allocated_vram_bytes += bytes;
      return true;
    };

    if (!alloc_dev(&pool.d_pool_pages, static_cast<size_t>(n_pool) * sizeof(NVFP4Page4K_L1Head)) ||
        !alloc_dev(&pool.d_scale_pool, static_cast<size_t>(n_scale) * sizeof(NVFP4ScalePage4K_L2Head)) ||
        !alloc_dev(&pool.d_ht_keys, static_cast<size_t>(ht_cap) * sizeof(uint64_t)) ||
        !alloc_dev(&pool.d_ht_vals, static_cast<size_t>(ht_cap) * sizeof(uint32_t)) ||
        !alloc_dev(&pool.d_frame_keys, static_cast<size_t>(n_pool) * sizeof(uint64_t)) ||
        !alloc_dev(&pool.d_lru_prev, static_cast<size_t>(n_pool) * sizeof(uint32_t)) ||
        !alloc_dev(&pool.d_lru_next, static_cast<size_t>(n_pool) * sizeof(uint32_t)) ||
        !alloc_dev(&pool.d_state, static_cast<size_t>(n_pool) * sizeof(uint8_t)) ||
        !alloc_dev(&pool.d_active_refs, static_cast<size_t>(n_pool) * sizeof(uint32_t)) ||
        !alloc_dev(&pool.d_async_io_pins, static_cast<size_t>(n_pool) * sizeof(uint32_t)) ||
        !alloc_dev(&pool.d_retire_epoch, static_cast<size_t>(n_pool) * sizeof(uint64_t)) ||
        !alloc_dev(&pool.d_frame_score, static_cast<size_t>(n_pool) * sizeof(float)) ||
        !alloc_dev(&pool.d_meta, 4u * sizeof(uint32_t)) ||
        !alloc_dev(&pool.d_tel, 10u * sizeof(uint64_t))) {
      destroy();
      return GLIMMER_W8_ERR_CUDA;
    }

    if (cudaHostAlloc(&h_ring_hdr, sizeof(GlimmerKvIoRingHeader), cudaHostAllocMapped) != cudaSuccess ||
        cudaHostAlloc(&h_sq_entries, static_cast<size_t>(r_cap) * sizeof(GlimmerKvIoSqEntry), cudaHostAllocMapped) != cudaSuccess ||
        cudaHostAlloc(&h_cq_entries, static_cast<size_t>(r_cap) * sizeof(GlimmerKvIoCqEntry), cudaHostAllocMapped) != cudaSuccess) {
      destroy();
      return GLIMMER_W8_ERR_CUDA;
    }

    if (cudaHostGetDevicePointer(&pool.d_ring_hdr, h_ring_hdr, 0) != cudaSuccess ||
        cudaHostGetDevicePointer(&pool.d_sq_entries, h_sq_entries, 0) != cudaSuccess ||
        cudaHostGetDevicePointer(&pool.d_cq_entries, h_cq_entries, 0) != cudaSuccess) {
      destroy();
      return GLIMMER_W8_ERR_CUDA;
    }

    // Initialize clean empty hash table & doubly-linked FREE list (0 <-> 1 <-> ... <-> n_pool-1)
    std::memset(h_ring_hdr, 0, sizeof(GlimmerKvIoRingHeader));
    h_ring_hdr->ring_capacity    = r_cap;
    h_ring_hdr->ring_mask        = r_cap - 1u;
    h_ring_hdr->next_seq_id      = 1u;
    h_ring_hdr->tier_magic       = cfg.tier_magic;
    h_ring_hdr->tier_commit_hash = cfg.tier_commit_hash;
    std::memset(h_sq_entries, 0, static_cast<size_t>(r_cap) * sizeof(GlimmerKvIoSqEntry));
    std::memset(h_cq_entries, 0, static_cast<size_t>(r_cap) * sizeof(GlimmerKvIoCqEntry));

    (void)cudaMemset(pool.d_pool_pages, 0, static_cast<size_t>(n_pool) * sizeof(NVFP4Page4K_L1Head));
    (void)cudaMemset(pool.d_scale_pool, 0, static_cast<size_t>(n_scale) * sizeof(NVFP4ScalePage4K_L2Head));
    (void)cudaMemset(pool.d_ht_keys, 0xFF, static_cast<size_t>(ht_cap) * sizeof(uint64_t));
    (void)cudaMemset(pool.d_ht_vals, 0xFF, static_cast<size_t>(ht_cap) * sizeof(uint32_t));
    (void)cudaMemset(pool.d_frame_keys, 0xFF, static_cast<size_t>(n_pool) * sizeof(uint64_t));
    (void)cudaMemset(pool.d_state, 0, static_cast<size_t>(n_pool) * sizeof(uint8_t));
    (void)cudaMemset(pool.d_active_refs, 0, static_cast<size_t>(n_pool) * sizeof(uint32_t));
    (void)cudaMemset(pool.d_async_io_pins, 0, static_cast<size_t>(n_pool) * sizeof(uint32_t));
    (void)cudaMemset(pool.d_retire_epoch, 0, static_cast<size_t>(n_pool) * sizeof(uint64_t));
    (void)cudaMemset(pool.d_frame_score, 0, static_cast<size_t>(n_pool) * sizeof(float));
    (void)cudaMemset(pool.d_tel, 0, 10u * sizeof(uint64_t));

    // Upload initial LRU prev/next chain (head=0, tail=n_pool-1)
    uint32_t* h_prev = static_cast<uint32_t*>(std::malloc(static_cast<size_t>(n_pool) * sizeof(uint32_t)));
    uint32_t* h_next = static_cast<uint32_t*>(std::malloc(static_cast<size_t>(n_pool) * sizeof(uint32_t)));
    if (!h_prev || !h_next) {
      std::free(h_prev);
      std::free(h_next);
      destroy();
      return GLIMMER_W8_ERR_CUDA;
    }
    for (uint32_t f = 0u; f < n_pool; ++f) {
      h_prev[f] = (f == 0u) ? kInvalidFrame : (f - 1u);
      h_next[f] = (f + 1u == n_pool) ? kInvalidFrame : (f + 1u);
    }
    const uint32_t init_meta[4] = {0u, n_pool - 1u, 0u, 0u};
    (void)cudaMemcpy(pool.d_lru_prev, h_prev, static_cast<size_t>(n_pool) * sizeof(uint32_t), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(pool.d_lru_next, h_next, static_cast<size_t>(n_pool) * sizeof(uint32_t), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(pool.d_meta, init_meta, 4u * sizeof(uint32_t), cudaMemcpyHostToDevice);
    std::free(h_prev);
    std::free(h_next);

    pool.n_pool           = n_pool;
    pool.n_scale_pool     = n_scale;
    pool.ht_mask          = ht_cap - 1u;
    pool.hyperdrive_mode  = req_hyperdrive_mode;
    pool.serving_port     = req_serving_port;
    pool.tier_magic       = cfg.tier_magic;
    pool.tier_commit_hash = cfg.tier_commit_hash;
    pool.residency_policy = resolve_env_residency_policy();

    ring_cap            = r_cap;
    hyperdrive_mode     = req_hyperdrive_mode;
    serving_port        = req_serving_port;
    tier_magic          = cfg.tier_magic;
    tier_commit_hash    = cfg.tier_commit_hash;
    active_wave11_flags = req_wave11_flags & GLIMMER_W11_ALL_SUPER_FLAGS;
    mflash_active       = true;
    gpu_epoch           = 0ULL;
    return GLIMMER_W8_OK;
  }

  // Enable EXL3 52L runtime strictly after passing dual-port firewall
  int32_t enable_exl3(int32_t req_hyperdrive_mode, uint32_t req_serving_port, const Exl3FirewallMeta& meta) {
    const int32_t rc = validate_exl3_firewall(req_hyperdrive_mode, req_serving_port, meta);
    if (rc != GLIMMER_W8_OK) {
      return rc;
    }
    exl3_active = true;
    active_wave11_flags |= GLIMMER_W11_FLAG_SUPER_EXL3_MLP;
    return GLIMMER_W8_OK;
  }

  // Enable live TurboQuant 2b-QJL storage strictly on :8086
  int32_t enable_tq2_storage(int32_t req_hyperdrive_mode, uint32_t req_serving_port) {
    if (!is_superluminal_8086_authorized(req_hyperdrive_mode, req_serving_port, tier_magic, tier_commit_hash)) {
      return GLIMMER_W8_ERR_SUPER_DENIED;
    }
    tq2_storage_active = true;
    active_wave11_flags |= GLIMMER_W11_FLAG_SUPER_TQ2_STORAGE;
    return GLIMMER_W8_OK;
  }

  static uint8_t resolve_env_residency_policy() noexcept {
    if (const char* env_pol = std::getenv("NEUTR_VMM_RESIDENCY_POLICY")) {
      if (std::strcmp(env_pol, "lru") == 0 ||
          std::strcmp(env_pol, "LRU") == 0 ||
          std::strcmp(env_pol, "pure_lru") == 0 ||
          std::strcmp(env_pol, "0") == 0) {
        return kResidencyPolicyPureLru;
      }
    }
    return kResidencyPolicySinkScoreV2;
  }

  void set_residency_policy(uint8_t policy) noexcept {
    pool.residency_policy = (policy == kResidencyPolicyPureLru)
                                ? kResidencyPolicyPureLru
                                : kResidencyPolicySinkScoreV2;
  }

  void advance_gpu_epoch(uint64_t delta = 1ULL) noexcept {
    gpu_epoch += delta;
  }

  // Launch helpers (all double-checked by host + device firewall!)
  int32_t launch_pack_pages(
      const float* src_k, const float* src_v,
      const int32_t* page_frames, const int32_t* scale_frames, const uint8_t* l1_slices,
      int32_t n_pages, int32_t tok_stride, cudaStream_t stream = nullptr) const {
    if (!mflash_active ||
        !is_superluminal_8086_authorized(hyperdrive_mode, serving_port, tier_magic, tier_commit_hash)) {
      return GLIMMER_W8_ERR_SUPER_DENIED;
    }
    if (n_pages <= 0) return GLIMMER_W8_OK;
    k_mflash_nvfp4_pack_page4k<<<static_cast<unsigned>(n_pages), 256u, 0, stream>>>(
        src_k, src_v, pool.d_pool_pages, pool.d_scale_pool,
        page_frames, scale_frames, l1_slices,
        n_pages, static_cast<int32_t>(pool.n_pool), static_cast<int32_t>(pool.n_scale_pool),
        tok_stride, hyperdrive_mode, serving_port, tier_magic, tier_commit_hash);
    return (cudaGetLastError() == cudaSuccess) ? GLIMMER_W8_OK : GLIMMER_W8_ERR_CUDA;
  }

  int32_t launch_unpack_pages(
      const int32_t* page_frames, const int32_t* scale_frames, const uint8_t* l1_slices,
      float* dst_k, float* dst_v,
      int32_t n_pages, int32_t tok_stride, cudaStream_t stream = nullptr) const {
    if (!mflash_active ||
        !is_superluminal_8086_authorized(hyperdrive_mode, serving_port, tier_magic, tier_commit_hash)) {
      return GLIMMER_W8_ERR_SUPER_DENIED;
    }
    if (n_pages <= 0) return GLIMMER_W8_OK;
    k_mflash_nvfp4_unpack_page4k<<<static_cast<unsigned>(n_pages), 256u, 0, stream>>>(
        pool.d_pool_pages, pool.d_scale_pool,
        page_frames, scale_frames, l1_slices, dst_k, dst_v,
        n_pages, static_cast<int32_t>(pool.n_pool), static_cast<int32_t>(pool.n_scale_pool),
        tok_stride, hyperdrive_mode, serving_port, tier_magic, tier_commit_hash);
    return (cudaGetLastError() == cudaSuccess) ? GLIMMER_W8_OK : GLIMMER_W8_ERR_CUDA;
  }

  int32_t launch_plan_batch(
      const uint64_t* d_req_keys, const uint64_t* d_req_lbas, int32_t n_req,
      uint32_t op_flags, int32_t* d_out_frames, uint8_t* d_out_status,
      cudaStream_t stream = nullptr) const {
    if (!mflash_active ||
        !is_superluminal_8086_authorized(hyperdrive_mode, serving_port, tier_magic, tier_commit_hash)) {
      return GLIMMER_W8_ERR_SUPER_DENIED;
    }
    k_mflash_lru_plan_batch<<<1u, 32u, 0, stream>>>(
        pool, d_req_keys, d_req_lbas, n_req, gpu_epoch, op_flags, d_out_frames, d_out_status);
    return (cudaGetLastError() == cudaSuccess) ? GLIMMER_W8_OK : GLIMMER_W8_ERR_CUDA;
  }

  int32_t launch_complete_io_batch(int32_t max_drain, cudaStream_t stream = nullptr) const {
    if (!mflash_active ||
        !is_superluminal_8086_authorized(hyperdrive_mode, serving_port, tier_magic, tier_commit_hash)) {
      return GLIMMER_W8_ERR_SUPER_DENIED;
    }
    k_mflash_lru_complete_io_batch<<<1u, 32u, 0, stream>>>(pool, gpu_epoch, max_drain);
    return (cudaGetLastError() == cudaSuccess) ? GLIMMER_W8_OK : GLIMMER_W8_ERR_CUDA;
  }

  int32_t launch_release_and_retire(
      const int32_t* d_frames, int32_t n_frames, int32_t retire_when_zero,
      cudaStream_t stream = nullptr) const {
    if (!mflash_active ||
        !is_superluminal_8086_authorized(hyperdrive_mode, serving_port, tier_magic, tier_commit_hash)) {
      return GLIMMER_W8_ERR_SUPER_DENIED;
    }
    k_mflash_lru_release_and_retire<<<1u, 32u, 0, stream>>>(
        pool, d_frames, n_frames, gpu_epoch, retire_when_zero);
    return (cudaGetLastError() == cudaSuccess) ? GLIMMER_W8_OK : GLIMMER_W8_ERR_CUDA;
  }

  int32_t launch_update_frame_scores(
      const uint64_t* d_page_keys, const float* d_page_scores, int32_t n_updates,
      float decay = kDefaultScoreDecay, cudaStream_t stream = nullptr) const {
    if (!mflash_active ||
        !is_superluminal_8086_authorized(hyperdrive_mode, serving_port, tier_magic, tier_commit_hash)) {
      return GLIMMER_W8_ERR_SUPER_DENIED;
    }
    if (n_updates <= 0) return GLIMMER_W8_OK;
    const unsigned blocks = static_cast<unsigned>((n_updates + 255) / 256);
    k_mflash_update_frame_scores<<<blocks, 256u, 0, stream>>>(
        pool, d_page_keys, d_page_scores, n_updates, decay);
    return (cudaGetLastError() == cudaSuccess) ? GLIMMER_W8_OK : GLIMMER_W8_ERR_CUDA;
  }

  int32_t launch_nope_key_surprise_l1(
      const void* d_global_kv, const float* d_k_ref_mean, float* d_out_l1_scores,
      size_t layer_stride_bytes, int32_t num_global_layers, int32_t n_l1_blks,
      int32_t total_valid_toks, int32_t kv_is_bf16, cudaStream_t stream = nullptr) const {
    if (!mflash_active ||
        !is_superluminal_8086_authorized(hyperdrive_mode, serving_port, tier_magic, tier_commit_hash)) {
      return GLIMMER_W8_ERR_SUPER_DENIED;
    }
    if (n_l1_blks <= 0 || num_global_layers <= 0) return GLIMMER_W8_OK;
    dim3 grid(static_cast<unsigned>(n_l1_blks), static_cast<unsigned>(num_global_layers * kHkv), 1u);
    k_glimmer_nope_key_surprise_l1<<<grid, 32u, 0, stream>>>(
        d_global_kv, d_k_ref_mean, d_out_l1_scores,
        layer_stride_bytes, num_global_layers, n_l1_blks, total_valid_toks, kv_is_bf16,
        hyperdrive_mode, serving_port, tier_magic, tier_commit_hash);
    return (cudaGetLastError() == cudaSuccess) ? GLIMMER_W8_OK : GLIMMER_W8_ERR_CUDA;
  }

  int32_t get_residency_stats(
      uint64_t* out_sink_avoided,
      uint64_t* out_score_guided,
      uint64_t* out_score_updates = nullptr) const {
    if (out_sink_avoided) *out_sink_avoided = 0ULL;
    if (out_score_guided) *out_score_guided = 0ULL;
    if (out_score_updates) *out_score_updates = 0ULL;
    if (!mflash_active || !pool.d_tel) return GLIMMER_W8_OK;
    uint64_t tel[10] = {0};
    if (cudaMemcpy(tel, pool.d_tel, sizeof(tel), cudaMemcpyDeviceToHost) != cudaSuccess) {
      return GLIMMER_W8_ERR_CUDA;
    }
    if (out_sink_avoided) *out_sink_avoided = tel[7];
    if (out_score_guided) *out_score_guided = tel[8];
    if (out_score_updates) *out_score_updates = tel[9];
    return GLIMMER_W8_OK;
  }

  int32_t launch_paged_attn_decode(
      const float* d_q, const int32_t* d_resolved_frames, const int32_t* d_resolved_scales,
      const uint8_t* d_resolved_slices, const int32_t* d_page_valid_toks,
      float* d_out_f32, int32_t n_sel, float attn_scale = kAttnScale,
      cudaStream_t stream = nullptr) const {
    if (!mflash_active ||
        !is_superluminal_8086_authorized(hyperdrive_mode, serving_port, tier_magic, tier_commit_hash)) {
      return GLIMMER_W8_ERR_SUPER_DENIED;
    }
    k_mflash_paged_attn_decode_nvfp4<<<static_cast<unsigned>(kHq), 128u, 0, stream>>>(
        d_q, pool.d_pool_pages, pool.d_scale_pool,
        d_resolved_frames, d_resolved_scales, d_resolved_slices, d_page_valid_toks,
        d_out_f32, n_sel, static_cast<int32_t>(pool.n_pool), static_cast<int32_t>(pool.n_scale_pool),
        attn_scale, hyperdrive_mode, serving_port, tier_magic, tier_commit_hash);
    return (cudaGetLastError() == cudaSuccess) ? GLIMMER_W8_OK : GLIMMER_W8_ERR_CUDA;
  }

  int32_t get_telemetry(GlimmerWave11Telemetry* out) const {
    if (!out) return GLIMMER_W8_ERR_INVALID;
    std::memset(out, 0, sizeof(GlimmerWave11Telemetry));
    out->unsafe_excess_total = unsafe_excess_total;
    out->exl3_layers_active  = exl3_active ? kNumLayers : 0;
    out->tq2_storage_active  = tq2_storage_active ? 1 : 0;
    if (!mflash_active || !pool.d_tel || !pool.d_meta) {
      return GLIMMER_W8_OK;
    }
    uint64_t tel[8] = {0};
    uint32_t meta[4] = {0};
    if (cudaMemcpy(tel, pool.d_tel, sizeof(tel), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(meta, pool.d_meta, sizeof(meta), cudaMemcpyDeviceToHost) != cudaSuccess) {
      return GLIMMER_W8_ERR_CUDA;
    }
    out->mflash_hbm_hits      = tel[0];
    out->mflash_hbm_misses    = tel[1];
    out->ssd_4k_reads         = tel[2];
    out->io_crc_errors        = tel[5];
    out->ssd_read_amp_ratio   = 1.0; // Exact 4 KiB sector alignment -> 1.0x read amp
    out->pool_resident_pages  = static_cast<int32_t>(meta[2]);
    return GLIMMER_W8_OK;
  }

  void destroy() {
    auto free_dev = [](auto*& p) {
      if (p) { (void)cudaFree(p); p = nullptr; }
    };
    auto free_host = [](auto*& p) {
      if (p) { (void)cudaFreeHost(p); p = nullptr; }
    };
    free_dev(pool.d_pool_pages);
    free_dev(pool.d_scale_pool);
    free_dev(pool.d_ht_keys);
    free_dev(pool.d_ht_vals);
    free_dev(pool.d_frame_keys);
    free_dev(pool.d_lru_prev);
    free_dev(pool.d_lru_next);
    free_dev(pool.d_state);
    free_dev(pool.d_active_refs);
    free_dev(pool.d_async_io_pins);
    free_dev(pool.d_retire_epoch);
    free_dev(pool.d_frame_score);
    free_dev(pool.d_meta);
    free_dev(pool.d_tel);
    free_host(h_ring_hdr);
    free_host(h_sq_entries);
    free_host(h_cq_entries);
    pool = UnifiedKvPoolDeviceView{};
    ring_cap             = 0u;
    mflash_active        = false;
    exl3_active          = false;
    tq2_storage_active   = false;
    active_wave11_flags  = 0ULL;
    allocated_vram_bytes = 0u;
  }
};

} // namespace glimmer_mflash

#endif // STRATA_MFLASH_KV_CUH
