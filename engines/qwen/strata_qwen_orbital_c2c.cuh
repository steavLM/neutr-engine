// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// strata_qwen_orbital_c2c.cuh — Qwen 4 Tier 2 Orbital C2C Forced-Block Injection
//
// Reuses Qwen 4's existing 4-token-block QSA selector (d_qsa_sel_blks / d_qsa_n_sel,
// kQsaTopkBlks = 512) without reimplementing QSA-4M!
//
// Guarantees:
//   - Byte-for-byte wire parity with Glimmer's `GlimmerOrbitalForcedBlocks` (576 B,
//     alignas(64), tier_magic = 0x4F524253u "ORBS", order-sensitive XOR checksum,
//     bounded lock-free seqlock with ARM64 `dmb oshst` + CUDA `ld.acquire.sys` /
//     `fence.acq_rel.sys` + un-foldable PTX `xor.b32` dependency).
//   - Zero overhead & 0 B VRAM when unused/unregistered (never touches existing
//     k_qsa_topk_* kernels; injector launches ONLY when armed).
//   - Ring lives in cudaHostAllocMapped Grace-C2C coherent memory (0 B GPU VRAM).
//     Optional 32 B device telemetry allocated on init, freed on disable/destroy.
//   - Fail-closed :8085 lossless / STRATA_NO_HYPERDRIVE=1 / TP (ep_size > 1) /
//     non-CUDA rejection (caller enforces rc = -2).
//   - Never evicts/corrupts sink blocks [0, sink_blks) or local tail blocks
//     [max(0, n_blks_lim - local_blks), n_blks_lim) or already-forced blocks;
//     preserves ascending sorted unique kQsaTopkBlks (512) invariant.
//
// Safe to include from pure host C++17, NVIDIA CUDA (sm_86/89/120a/121a), and HIP.
// =============================================================================
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>

#if defined(__CUDACC__) && !defined(STRATA_HIP_AMD)
#include <cuda_runtime.h>
#endif

namespace strata {
namespace orbital_c2c {

// Canonical Tier 2 constants (exact wire match with glimmer_qsa4m)
static constexpr uint32_t kTierMagic         = 0x4F524253u;  // "ORBS" (:8086 ONLY)
static constexpr int32_t  kMaxSlots          = 64;
static constexpr int32_t  kMaxOrbitalForced  = 128;
static constexpr int32_t  kQsaBlkTokens      = 4;            // Qwen 4 QSA block size
static constexpr int32_t  kQsaSelCap         = 512;          // Matches kQsaTopkBlks
static constexpr int32_t  kDefaultSinkBlks   = 4;            // Blocks [0, 4) = tokens [0..15]
static constexpr int32_t  kDefaultLocalBlks  = 64;           // Last 64 blocks = 256 tokens

enum OrbitalStatus : uint32_t {
  ORBITAL_STATUS_NONE          = 0u,  // ring == nullptr or unarmed
  ORBITAL_STATUS_OK            = 1u,  // validated seqlock + magic + hash + slot + checksum
  ORBITAL_STATUS_DISABLED      = 2u,  // :8085 lossless / TP / dense fallback
  ORBITAL_STATUS_TORN          = 3u,  // busy odd seq_gen or torn seq_gen != seq_commit
  ORBITAL_STATUS_BAD_MAGIC     = 4u,  // tier_magic != 0x4F524253u
  ORBITAL_STATUS_BAD_HASH      = 5u,  // tier_commit_hash mismatch or zero
  ORBITAL_STATUS_SLOT_MISMATCH = 6u,  // slot_id mismatch
  ORBITAL_STATUS_BAD_COUNT     = 7u,  // count > 128
  ORBITAL_STATUS_BAD_CHECKSUM  = 8u,  // checksum_xor mismatch or reserved[] non-zero
};

// 576-byte (9 cache lines) C2C coherent ring entry — wire-identical to
// glimmer_qsa4m::GlimmerOrbitalForcedBlocks and zig/src/glimmer_orbital_qsa.zig.
struct alignas(64) QwenOrbitalForcedBlocks {
  // Cache line 0 (bytes 0..63): lock-free seqlock + tier isolation + integrity
  uint32_t seq_gen;           // [0]  Even non-zero = published; odd = CPU writer active (torn)
  uint32_t seq_commit;        // [4]  Must equal seq_gen after payload read
  uint32_t tier_magic;        // [8]  Must equal kTierMagic (0x4F524253u, "ORBS")
  uint32_t count;             // [12] Number of valid L1 block IDs in blk_ids[0..count-1] (0..128)
  uint64_t tier_commit_hash;  // [16] 64-bit :8086 tier commit hash (non-zero, exact match)
  int32_t  slot_id;           // [24] Target KV slot ID (must match active slot)
  int32_t  query_pos;         // [28] Informational logical query pos (-1 = wildcard)
  uint32_t checksum_xor;      // [32] Position-mixed XOR integrity checksum over meta + blk_ids
  uint32_t flags;             // [36] Reserved flags
  uint32_t max_l1_blk_hint;   // [40] Optional n_l1_blks snapshot from host CPU
  uint32_t reserved[5];       // [44..63] Must be zero (covered by checksum_xor)

  // Cache lines 1..8 (bytes 64..575): up to 128 exact uint32_t QSA block IDs (512 B)
  uint32_t blk_ids[kMaxOrbitalForced];
};

static_assert(alignof(QwenOrbitalForcedBlocks) == 64,
              "QwenOrbitalForcedBlocks must be 64B aligned");
static_assert(sizeof(QwenOrbitalForcedBlocks) == 576,
              "QwenOrbitalForcedBlocks must be 576B (9 cache lines)");
static_assert(offsetof(QwenOrbitalForcedBlocks, seq_gen) == 0, "seq_gen offset");
static_assert(offsetof(QwenOrbitalForcedBlocks, seq_commit) == 4, "seq_commit offset");
static_assert(offsetof(QwenOrbitalForcedBlocks, tier_magic) == 8, "tier_magic offset");
static_assert(offsetof(QwenOrbitalForcedBlocks, count) == 12, "count offset");
static_assert(offsetof(QwenOrbitalForcedBlocks, tier_commit_hash) == 16, "tier_commit_hash offset");
static_assert(offsetof(QwenOrbitalForcedBlocks, slot_id) == 24, "slot_id offset");
static_assert(offsetof(QwenOrbitalForcedBlocks, query_pos) == 28, "query_pos offset");
static_assert(offsetof(QwenOrbitalForcedBlocks, checksum_xor) == 32, "checksum_xor offset");
static_assert(offsetof(QwenOrbitalForcedBlocks, flags) == 36, "flags offset");
static_assert(offsetof(QwenOrbitalForcedBlocks, max_l1_blk_hint) == 40, "max_l1_blk_hint offset");
static_assert(offsetof(QwenOrbitalForcedBlocks, reserved) == 44, "reserved offset");
static_assert(offsetof(QwenOrbitalForcedBlocks, blk_ids) == 64, "blk_ids offset");

// 40-byte device telemetry block (allocated ONLY when armed; 0 B when unused)
struct alignas(8) QwenOrbitalDeviceTelemetry {
  uint64_t injected_total;   // [0]  Total unique valid forced blocks ensured in qsa_sel_blks
  uint64_t calls_total;      // [8]  Selector rows processed with non-empty forced blocks
  uint64_t evictions_total;  // [16] Interior non-sink/non-tail blocks replaced
  uint64_t rejects_total;    // [24] Failed C2C validations (torn/bad-magic/hash/slot/count/ck)
  uint32_t last_status;      // [32] Most recent OrbitalStatus observed
  uint32_t pad0;             // [36]
};
static_assert(sizeof(QwenOrbitalDeviceTelemetry) == 40,
              "QwenOrbitalDeviceTelemetry must be 40B");

// Host/Device shared checksum helpers (exact wire match with Glimmer & Zig)
#if defined(__CUDACC__) || defined(__HIPCC__)
#define QWEN_ORB_HD __host__ __device__ __forceinline__
#else
#define QWEN_ORB_HD inline
#endif

QWEN_ORB_HD uint32_t rotl32(uint32_t x, uint32_t r) noexcept {
  r &= 31u;
  return r ? ((x << r) | (x >> (32u - r))) : x;
}

QWEN_ORB_HD uint32_t compute_orbital_meta_xor(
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

QWEN_ORB_HD uint32_t orbital_blk_mix(uint32_t blk_id, uint32_t idx) noexcept {
  return rotl32(blk_id * 0x27D4EB2Du + (idx + 1u) * 0x165667B1u, (idx * 7u + 5u) & 31u);
}

QWEN_ORB_HD uint32_t compute_orbital_checksum_xor(
    const QwenOrbitalForcedBlocks& e) noexcept {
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

#undef QWEN_ORB_HD

static inline void host_c2c_store_fence() noexcept {
#if defined(__aarch64__)
  asm volatile("dmb oshst" ::: "memory");
#else
  std::atomic_thread_fence(std::memory_order_release);
#endif
}

// Host lock-free bounded-spin seqlock publisher (exact match with Glimmer's protocol).
// Returns published even seq_gen (> 0) on success, or 0u on failure/timeout.
static inline uint32_t host_publish_orbital_forced(
    QwenOrbitalForcedBlocks* entry,
    int32_t                  slot_id,
    uint64_t                 tier_commit_hash,
    const uint32_t*          blk_ids,
    uint32_t                 count,
    int32_t                  query_pos       = -1,
    uint32_t                 max_l1_blk_hint = 0u,
    uint32_t                 flags           = 1u,
    uint32_t                 tier_magic      = kTierMagic) noexcept {
  if (!entry) return 0u;
  const uint32_t clamped = (count > static_cast<uint32_t>(kMaxOrbitalForced))
                               ? static_cast<uint32_t>(kMaxOrbitalForced)
                               : count;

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
  for (uint32_t i = clamped; i < static_cast<uint32_t>(kMaxOrbitalForced); ++i) {
    __atomic_store_n(&entry->blk_ids[i], 0u, __ATOMIC_RELAXED);
  }
  __atomic_store_n(&entry->checksum_xor, ck, __ATOMIC_RELAXED);

  host_c2c_store_fence();
  __atomic_store_n(&entry->seq_commit, even, __ATOMIC_RELEASE);
  host_c2c_store_fence();
  __atomic_store_n(&entry->seq_gen,    even, __ATOMIC_RELEASE);
  return even;
}

static inline void host_clear_orbital_forced(
    QwenOrbitalForcedBlocks* entry,
    int32_t                  slot_id,
    uint64_t                 tier_commit_hash) noexcept {
  (void)host_publish_orbital_forced(entry, slot_id, tier_commit_hash, nullptr, 0u, -1, 0u, 0u);
}

// =============================================================================
// Device PTX C2C Coherent Seqlock Reader + QSA Forced-Block Injector Kernel
// =============================================================================

#if defined(__CUDACC__) && !defined(STRATA_HIP_AMD)

namespace detail {

__device__ __forceinline__ uint32_t ld_acquire_sys_u32(const uint32_t* p) noexcept {
  uint32_t v;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ uint32_t ld_relaxed_sys_u32(const uint32_t* p) noexcept {
  uint32_t v;
  asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void fence_acq_rel_sys() noexcept {
  asm volatile("fence.acq_rel.sys;" ::: "memory");
}

__device__ __forceinline__ uintptr_t dep_zero_bytes(uint32_t dep) noexcept {
  uint32_t z;
  asm volatile("xor.b32 %0, %1, %1;" : "=r"(z) : "r"(dep));
  return static_cast<uintptr_t>(z);
}

__device__ __forceinline__ uint32_t warp_xor_all(uint32_t v) noexcept {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v ^= __shfl_xor_sync(0xFFFFFFFFu, v, off);
  }
  return v;
}

__device__ __forceinline__ void warp0_read_orbital_c2c(
    const QwenOrbitalForcedBlocks* __restrict__ entry,
    int32_t                                     expected_slot_id,
    uint64_t                                    expected_tier_hash,
    int32_t                                     max_forced_cap,
    uint32_t                                    n_blks_lim,
    int32_t                                     lane,
    uint32_t*                                   s_orb_out,
    volatile int32_t*                           s_orb_cnt,
    volatile int32_t*                           s_orb_raw,
    volatile uint32_t*                          s_orb_status,
    volatile uint32_t*                          s_orb_seq) noexcept {
  if (entry == nullptr) {
    if (lane == 0) {
      *s_orb_cnt = 0; *s_orb_raw = 0;
      *s_orb_status = ORBITAL_STATUS_NONE; *s_orb_seq = 0u;
    }
    return;
  }

  const int32_t eff_cap = min(max(0, max_forced_cap), kMaxOrbitalForced);
  if (eff_cap <= 0 || expected_tier_hash == 0ULL) {
    if (lane == 0) {
      *s_orb_cnt = 0; *s_orb_raw = 0;
      *s_orb_status = (expected_tier_hash == 0ULL) ? ORBITAL_STATUS_BAD_HASH : ORBITAL_STATUS_NONE;
      *s_orb_seq = 0u;
    }
    return;
  }

  uint32_t final_status = ORBITAL_STATUS_TORN;
  uint32_t final_seq    = 0u;
  int32_t  final_raw    = 0;
  int32_t  final_valid  = 0;

  // Bounded 2 attempts on transient concurrent CPU seqlock writes (never spins!)
  for (int32_t attempt = 0; attempt < 2; ++attempt) {
    uint32_t s1 = 0u;
    if (lane == 0) s1 = ld_acquire_sys_u32(&entry->seq_gen);
    s1 = __shfl_sync(0xFFFFFFFFu, s1, 0);

    if (s1 == 0u) {
      final_status = ORBITAL_STATUS_NONE;
      final_seq    = 0u;
      break;
    }
    if ((s1 & 1u) != 0u) {
      final_status = ORBITAL_STATUS_TORN;
      final_seq    = s1;
      continue;
    }
    fence_acq_rel_sys();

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

    const bool any_res_nz =
        (__ballot_sync(0xFFFFFFFFu, (lane >= 11 && lane < 16) && (hdr_w != 0u)) != 0u);
    const uint32_t res_ck = warp_xor_all(
        (lane >= 11 && lane < 16)
            ? rotl32(hdr_w, static_cast<uint32_t>((lane - 11) * 5 + 3))
            : 0u);
    const uint32_t hdr_dep = warp_xor_all((lane < 16) ? hdr_w : 0u);

    uint32_t err = 0u;
    if (r_magic != kTierMagic) {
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

    uint32_t lane_ck_xor  = 0u;
    uint32_t lane_dep_xor = 0u;
    uint32_t b0 = 0xFFFFFFFFu, b1 = 0xFFFFFFFFu, b2 = 0xFFFFFFFFu, b3 = 0xFFFFFFFFu;
    const uint32_t i0 = static_cast<uint32_t>(lane);
    const uint32_t i1 = i0 + 32u;
    const uint32_t i2 = i0 + 64u;
    const uint32_t i3 = i0 + 96u;
    if (i0 < r_count) { b0 = ld_relaxed_sys_u32(&entry->blk_ids[i0]); lane_ck_xor ^= orbital_blk_mix(b0, i0); lane_dep_xor ^= b0; }
    if (i1 < r_count) { b1 = ld_relaxed_sys_u32(&entry->blk_ids[i1]); lane_ck_xor ^= orbital_blk_mix(b1, i1); lane_dep_xor ^= b1; }
    if (i2 < r_count) { b2 = ld_relaxed_sys_u32(&entry->blk_ids[i2]); lane_ck_xor ^= orbital_blk_mix(b2, i2); lane_dep_xor ^= b2; }
    if (i3 < r_count) { b3 = ld_relaxed_sys_u32(&entry->blk_ids[i3]); lane_ck_xor ^= orbital_blk_mix(b3, i3); lane_dep_xor ^= b3; }

    const uint32_t payload_ck = warp_xor_all(lane_ck_xor);
    const uint32_t warp_dep   = warp_xor_all(lane_dep_xor) ^ payload_ck ^ hdr_dep;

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

    const uint32_t take = (r_count < static_cast<uint32_t>(eff_cap)) ? r_count : static_cast<uint32_t>(eff_cap);
    int32_t out_pos = 0;
    const uint32_t vals[4] = {b0, b1, b2, b3};
    #pragma unroll
    for (int32_t pass = 0; pass < 4; ++pass) {
      const uint32_t idx  = static_cast<uint32_t>(lane + pass * 32);
      const uint32_t bv   = vals[pass];
      const bool     keep = (idx < take) && (bv < n_blks_lim);
      const uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
      const int32_t  loff = __popc(mask & ((1u << lane) - 1u));
      if (keep) s_orb_out[out_pos + loff] = bv;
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

__device__ __forceinline__ int32_t binary_search_sorted_i32(
    const int32_t* arr, int32_t n, uint32_t target) noexcept {
  int32_t lo = 0;
  int32_t hi = n - 1;
  while (lo <= hi) {
    const int32_t mid = (lo + hi) >> 1;
    const uint32_t v = static_cast<uint32_t>(arr[mid]);
    if (v == target) return mid;
    if (v < target) lo = mid + 1;
    else hi = mid - 1;
  }
  return -1;
}

__device__ __forceinline__ int32_t orb_tree_alt_lim_pos(
    int32_t pos0, int32_t tas_raw, int32_t s) noexcept {
  // Exact bit-for-bit mirror of st_tree_slot_branch in qwen_attn_gdn.cu.
  const int32_t t0 = tas_raw & 0xF;
  const int32_t p0 = (tas_raw >> 16) & 0xF;
  if (t0 > 0 && p0 < t0) {
    const int32_t t1 = (tas_raw >> 8) & 0xF;
    const int32_t p1 = (tas_raw >> 24) & 0xF;
    if (t1 > t0 && p1 >= p0 && p1 < t0) {
      const int32_t t2 = (tas_raw >> 4) & 0xF;
      const int32_t p2 = (tas_raw >> 12) & 0xF;
      if (t2 > t1 && p2 >= p1 && p2 < t0 && s >= t2) return pos0 + p2;
      if (s >= t1) return pos0 + p1;
    }
    if (s >= t0) return pos0 + p0;
  }
  return pos0 + s;
}

}  // namespace detail

// Post-TopK Orbital C2C Union/Injection kernel.
// Launched ONLY when orbital_c2c.armed == true (ZERO instructions/regs/SMEM inside k_qsa_topk_*!).
// Preserves:
//   - exact kQsaSelCap (512) capacity & row stride
//   - ascending sorted, duplicate-free block IDs
//   - sink blocks [0, sink_blks) and local tail [max(0, n_blks_lim - local_blks), n_blks_lim)
//   - dense causal mode (qsa_n_sel[row] < 0) left untouched
// Grid: dim3(n_rows, 1), Block: 256, Dynamic SMEM: 0 B (static SMEM ~8.4 KiB)
__global__ __launch_bounds__(256)
void k_qwen_orbital_inject_sel_blks(
    const QwenOrbitalForcedBlocks* __restrict__ d_ring,
    int32_t                                     ring_slots,
    uint64_t                                    tier_commit_hash,
    int32_t                                     max_forced,
    int32_t                                     sink_blks,
    int32_t                                     local_blks,
    int32_t                                     max_blks_live,
    const uint16_t* __restrict__                qsa_scores_u16,
    int32_t                                     score_stride,
    int32_t                                     grp_tok,
    int32_t                                     prepooled_scores,
    int32_t                                     m_cur_tile,
    int32_t* __restrict__                       sel_blks_base,
    int32_t* __restrict__                       n_sel_base,
    const int32_t* __restrict__                 d_pos_b,
    int32_t                                     const_base_pos,
    int32_t                                     pos_row_base,
    int32_t                                     query_stride,
    int32_t                                     const_slot_id,
    const int32_t* __restrict__                 d_slot_ids,
    int32_t                                     S,
    const int32_t* __restrict__                 d_tok_bi,
    const int32_t* __restrict__                 d_tok_s,
    const int32_t* __restrict__                 d_tree_alt_start,
    const uint8_t* __restrict__                 ph_exact_mask,
    uint32_t* __restrict__                      ph_unexact_hits,
    int32_t                                     ph_lazy_slots,
    int32_t                                     ph_mask_stride,
    QwenOrbitalDeviceTelemetry* __restrict__    d_tel) {
  const int32_t row_loc = static_cast<int32_t>(blockIdx.x);
  const int32_t tid     = static_cast<int32_t>(threadIdx.x);
  const int32_t wid     = tid >> 5;
  const int32_t lane    = tid & 31;

  if (!d_ring || ring_slots <= 0 || !sel_blks_base || !n_sel_base) return;

  const int32_t ns = n_sel_base[row_loc];
  // Dense causal (n_blks <= 512): all blocks already attended densely!
  if (ns < 0) return;

  int32_t slot = -1;
  int32_t n_blks = 0;
  if (const_slot_id >= 0) {
    slot = const_slot_id;
    const int32_t pos0 = (const_base_pos >= 0) ? const_base_pos : (d_pos_b ? *d_pos_b : 0);
    const int32_t qs = (query_stride > 0) ? query_stride : 1;
    if (grp_tok > 1) {
      const int32_t pos_first = pos0 + (pos_row_base + row_loc * grp_tok) * qs;
      n_blks = pos_first >> 2;
    } else {
      n_blks = (pos0 + (pos_row_base + row_loc + 1) * qs) >> 2;
    }
  } else {
    const int32_t bi = d_tok_bi ? d_tok_bi[row_loc] : ((S > 1) ? (row_loc / S) : row_loc);
    if (bi < 0) return;
    const int32_t s = d_tok_s ? d_tok_s[row_loc] : ((S > 1) ? (row_loc - bi * S) : 0);
    slot = d_slot_ids ? d_slot_ids[bi] : bi;
    if (slot < 0) return;
    const int32_t pos0 = d_pos_b ? d_pos_b[bi] : 0;
    int32_t blk_lim_pos = pos0 + s;
    if (d_tree_alt_start != nullptr && bi == 0) {
      blk_lim_pos = detail::orb_tree_alt_lim_pos(pos0, *d_tree_alt_start, s);
    }
    n_blks = (blk_lim_pos + 1) >> 2;
  }

  if (slot < 0 || slot >= ring_slots) return;
  const int32_t n_blks_lim = min(n_blks, max_blks_live);
  if (n_blks_lim <= 0) return;

  __shared__ uint32_t s_orb[kMaxOrbitalForced];
  __shared__ uint8_t  s_dup[kMaxOrbitalForced];
  __shared__ uint32_t s_uniq[kMaxOrbitalForced];
  __shared__ uint8_t  s_orb_present[kMaxOrbitalForced];
  __shared__ uint32_t s_miss[kMaxOrbitalForced];
  __shared__ int32_t  s_sel[kQsaSelCap];
  __shared__ uint8_t  s_prot[kQsaSelCap];
  __shared__ uint32_t s_vkey[kQsaSelCap];
  __shared__ int32_t  s_vidx[kQsaSelCap];
  __shared__ volatile int32_t  s_orb_cnt;
  __shared__ volatile int32_t  s_orb_raw;
  __shared__ volatile uint32_t s_orb_status;
  __shared__ volatile uint32_t s_orb_seq;
  __shared__ int32_t  s_n_uniq;
  __shared__ int32_t  s_n_miss;
  __shared__ int32_t  s_n_evict;
  __shared__ int32_t  s_n_act_evict;

  if (wid == 0) {
    detail::warp0_read_orbital_c2c(
        d_ring + slot, slot, tier_commit_hash, max_forced,
        static_cast<uint32_t>(n_blks_lim), lane,
        s_orb, &s_orb_cnt, &s_orb_raw, &s_orb_status, &s_orb_seq);
  }
  __syncthreads();

  const uint32_t st = s_orb_status;
  if (st != ORBITAL_STATUS_OK) {
    if (tid == 0 && d_tel != nullptr) {
      atomicExch(&d_tel->last_status, st);
      if (st != ORBITAL_STATUS_NONE && st != ORBITAL_STATUS_DISABLED) {
        atomicAdd(reinterpret_cast<unsigned long long*>(&d_tel->rejects_total), 1ULL);
      }
    }
    return;
  }

  const int32_t n_orb = s_orb_cnt;
  if (n_orb <= 0) return;

  // Deduplicate s_orb[0..n_orb-1] -> s_uniq[0..n_uniq-1] preserving first occurrence
  if (tid < n_orb) {
    const uint32_t bv = s_orb[tid];
    uint8_t is_dup = 0u;
    for (int32_t j = 0; j < tid; ++j) {
      if (s_orb[j] == bv) { is_dup = 1u; break; }
    }
    s_dup[tid] = is_dup;
  }
  __syncthreads();
  if (tid == 0) {
    int32_t nu = 0;
    for (int32_t i = 0; i < n_orb; ++i) {
      if (!s_dup[i]) s_uniq[nu++] = s_orb[i];
    }
    s_n_uniq = nu;
  }
  __syncthreads();

  const int32_t n_uniq = s_n_uniq;
  if (n_uniq <= 0) return;

  const int32_t ns_eff = min(ns, kQsaSelCap);
  int32_t* sel_row = sel_blks_base + static_cast<size_t>(row_loc) * kQsaSelCap;
  const int32_t local_lo = max(0, n_blks_lim - max(0, local_blks));

  #pragma unroll
  for (int32_t p = 0; p < 2; ++p) {
    const int32_t idx = tid + p * 256;
    const int32_t b   = (idx < ns_eff) ? sel_row[idx] : 0x7FFFFFFF;
    s_sel[idx] = b;
    s_prot[idx] = (idx < ns_eff && b >= 0 && (b < sink_blks || b >= local_lo)) ? 1u : 0u;
  }
  __syncthreads();

  // Check which unique forced blocks are already present via race-free binary search
  if (tid < n_uniq) {
    const int32_t hit = detail::binary_search_sorted_i32(s_sel, ns_eff, s_uniq[tid]);
    if (hit >= 0) {
      s_orb_present[tid] = 1u;
      s_prot[hit] = 1u;
    } else {
      s_orb_present[tid] = 0u;
    }
  }
  __syncthreads();

  if (tid == 0) {
    int32_t nm = 0;
    for (int32_t k = 0; k < n_uniq; ++k) {
      if (!s_orb_present[k]) s_miss[nm++] = s_uniq[k];
    }
    s_n_miss = nm;
  }
  __syncthreads();

  const int32_t n_miss = s_n_miss;
  if (n_miss <= 0) {
    // All valid forced blocks are already attended in QSA's top-512!
    if (tid == 0 && d_tel != nullptr) {
      atomicAdd(reinterpret_cast<unsigned long long*>(&d_tel->injected_total),
                static_cast<unsigned long long>(n_uniq));
      atomicAdd(reinterpret_cast<unsigned long long*>(&d_tel->calls_total), 1ULL);
      atomicExch(&d_tel->last_status, static_cast<uint32_t>(ORBITAL_STATUS_OK));
    }
    return;
  }

  // Score unprotected interior entries so lowest-scoring interior blocks are evicted first.
  // Empty slots (idx >= ns_eff) get key = 0u (filled first); protected entries get 0xFFFFFFFFu.
  const int32_t unpooled = (grp_tok > 1 && prepooled_scores == 0) ? 1 : 0;

  #pragma unroll
  for (int32_t p = 0; p < 2; ++p) {
    const int32_t idx = tid + p * 256;
    uint32_t key = 0xFFFFFFFFu;
    if (idx >= ns_eff) {
      key = 0u;
    } else if (s_prot[idx] == 0u) {
      const int32_t b = s_sel[idx];
      uint32_t sc = 0u;
      if (qsa_scores_u16 != nullptr && b >= 0 && b < score_stride) {
        if (unpooled) {
          const int32_t m_loc0 = row_loc * max(1, grp_tok);
          const int32_t m_loc1 = min(m_cur_tile, m_loc0 + grp_tok);
          for (int32_t mt = m_loc0; mt < m_loc1; ++mt) {
            const uint32_t u = static_cast<uint32_t>(
                __ldg(qsa_scores_u16 + static_cast<size_t>(mt) * score_stride + b));
            if (u > sc) sc = u;
          }
        } else {
          sc = static_cast<uint32_t>(
              __ldg(qsa_scores_u16 + static_cast<size_t>(row_loc) * score_stride + b));
        }
        if (sc > 0x7FFFu) sc = 0x7FFFu;
      }
      key = ((1u + sc) << 10) | static_cast<uint32_t>(511 - idx);
    }
    s_vkey[idx] = key;
    s_vidx[idx] = idx;
  }
  __syncthreads();

  // Ascending 512-element bitonic sort on (s_vkey, s_vidx)
  for (int k = 2; k <= kQsaSelCap; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      const int mask = j - 1;
      const int i = ((tid & ~mask) << 1) | (tid & mask);
      const int ixj = i | j;
      const uint32_t ka = s_vkey[i];
      const uint32_t kb = s_vkey[ixj];
      const bool asc = ((i & k) == 0);
      if ((ka > kb) == asc) {
        s_vkey[i] = kb; s_vkey[ixj] = ka;
        const int32_t ia = s_vidx[i];
        s_vidx[i] = s_vidx[ixj];
        s_vidx[ixj] = ia;
      }
      __syncthreads();
    }
  }

  if (tid == 0) {
    int32_t nev = 0;
    int32_t nact = 0;
    for (int32_t k = 0; k < n_miss; ++k) {
      if (s_vkey[k] == 0xFFFFFFFFu) break;
      ++nev;
      if (s_vkey[k] != 0u) ++nact;
    }
    s_n_evict = nev;
    s_n_act_evict = nact;
  }
  __syncthreads();

  const int32_t n_evict = s_n_evict;
  const int32_t n_act_evict = s_n_act_evict;
  if (n_evict > 0 && tid < n_evict) {
    const uint32_t fb = s_miss[tid];
    s_sel[s_vidx[tid]] = static_cast<int32_t>(fb);
    // Keep LazyPHOTON unexact-block hit telemetry aware of newly injected blocks
    if (ph_exact_mask != nullptr && ph_unexact_hits != nullptr &&
        slot < ph_lazy_slots && ph_mask_stride > 0 &&
        fb < static_cast<uint32_t>(ph_mask_stride)) {
      const size_t base_m = static_cast<size_t>(slot) * static_cast<size_t>(ph_mask_stride);
      if (__ldg(ph_exact_mask + base_m + fb) == 0u) {
        atomicAdd(ph_unexact_hits + base_m + fb, 1u);
      }
    }
  }
  __syncthreads();

  // Re-sort s_sel[0..511] ascending so KV reads stay coalesced (0x7FFFFFFF stays at tail)
  for (int k = 2; k <= kQsaSelCap; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      const int mask = j - 1;
      const int i = ((tid & ~mask) << 1) | (tid & mask);
      const int ixj = i | j;
      const int32_t a = s_sel[i];
      const int32_t b = s_sel[ixj];
      const bool asc = ((i & k) == 0);
      if ((a > b) == asc) { s_sel[i] = b; s_sel[ixj] = a; }
      __syncthreads();
    }
  }

  sel_row[tid]       = s_sel[tid];
  sel_row[tid + 256] = s_sel[tid + 256];
  const int32_t new_ns = min(kQsaSelCap, ns_eff + (n_evict - n_act_evict));
  if (tid == 0) {
    if (new_ns != ns) n_sel_base[row_loc] = new_ns;
    if (d_tel != nullptr) {
      const int32_t injected_now = n_uniq - (n_miss - n_evict);
      atomicAdd(reinterpret_cast<unsigned long long*>(&d_tel->injected_total),
                static_cast<unsigned long long>(injected_now));
      atomicAdd(reinterpret_cast<unsigned long long*>(&d_tel->evictions_total),
                static_cast<unsigned long long>(n_act_evict));
      atomicAdd(reinterpret_cast<unsigned long long*>(&d_tel->calls_total), 1ULL);
      atomicExch(&d_tel->last_status, static_cast<uint32_t>(ORBITAL_STATUS_OK));
    }
  }
}

#endif  // defined(__CUDACC__) && !defined(STRATA_HIP_AMD)

// =============================================================================
// RAII C2C Coherent Ring + Telemetry State (0 B VRAM when unused/unregistered)
// =============================================================================

struct QwenOrbitalC2CState {
  mutable std::mutex          mu;
  QwenOrbitalForcedBlocks*    h_ring           = nullptr;  // cudaHostAllocMapped host ptr
  QwenOrbitalForcedBlocks*    d_ring           = nullptr;  // device alias (0 B GPU VRAM!)
  QwenOrbitalDeviceTelemetry* d_tel            = nullptr;  // 40 B device telemetry (allocated ONLY on init)
  QwenOrbitalDeviceTelemetry  cached_tel{};                // host snapshot refreshed on GPU thread outside capture
  uint64_t                    tier_commit_hash = 0ULL;
  int32_t                     n_slots          = 0;
  int32_t                     max_forced       = kMaxOrbitalForced;
  int32_t                     sink_blks        = kDefaultSinkBlks;
  int32_t                     local_blks       = kDefaultLocalBlks;
  std::atomic<bool>           armed{false};

  inline int32_t init(
      uint64_t commit_hash,
      int32_t  req_max_slots  = kMaxSlots,
      int32_t  req_max_forced = kMaxOrbitalForced,
      int32_t  req_sink_blks  = kDefaultSinkBlks,
      int32_t  req_local_blks = kDefaultLocalBlks) noexcept {
#if defined(__CUDACC__) && !defined(STRATA_HIP_AMD)
    if (commit_hash == 0ULL) return -3;
    if (req_max_slots <= 0 || req_max_slots > kMaxSlots) return -3;
    if (req_max_forced < 0 || req_max_forced > kMaxOrbitalForced) return -3;
    if (req_sink_blks < 0 || req_local_blks < 0 ||
        req_sink_blks >= kQsaSelCap ||
        req_local_blks >= kQsaSelCap - req_sink_blks) return -3;
    destroy();
    const size_t bytes = static_cast<size_t>(req_max_slots) * sizeof(QwenOrbitalForcedBlocks);
    cudaError_t ce = cudaHostAlloc(
        reinterpret_cast<void**>(&h_ring), bytes, cudaHostAllocMapped);
    if (ce != cudaSuccess) {
      h_ring = nullptr;
      return -4;
    }
    ce = cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_ring), h_ring, 0);
    if (ce != cudaSuccess) {
      destroy();
      return -4;
    }
    std::memset(h_ring, 0, bytes);
    ce = cudaMalloc(reinterpret_cast<void**>(&d_tel), sizeof(QwenOrbitalDeviceTelemetry));
    if (ce != cudaSuccess) {
      d_tel = nullptr;
      destroy();
      return -4;
    }
    (void)cudaMemset(d_tel, 0, sizeof(QwenOrbitalDeviceTelemetry));
    cached_tel       = QwenOrbitalDeviceTelemetry{};
    tier_commit_hash = commit_hash;
    n_slots          = req_max_slots;
    max_forced       = req_max_forced;
    sink_blks        = req_sink_blks;
    local_blks       = req_local_blks;
    armed.store(true, std::memory_order_release);
    return 0;
#else
    (void)commit_hash; (void)req_max_slots; (void)req_max_forced;
    (void)req_sink_blks; (void)req_local_blks;
    return -2;
#endif
  }

  inline void clear_slot(int32_t slot_id) noexcept {
    if (!armed.load(std::memory_order_acquire) || h_ring == nullptr || slot_id < 0 || slot_id >= n_slots) return;
    host_clear_orbital_forced(&h_ring[slot_id], slot_id, tier_commit_hash);
  }

  inline void clear_all_slots() noexcept {
    if (!armed.load(std::memory_order_acquire) || h_ring == nullptr) return;
    for (int32_t s = 0; s < n_slots; ++s) {
      host_clear_orbital_forced(&h_ring[s], s, tier_commit_hash);
    }
  }

  inline void destroy() noexcept {
    armed.store(false, std::memory_order_release);
#if defined(__CUDACC__) && !defined(STRATA_HIP_AMD)
    if (d_tel != nullptr) {
      (void)cudaFree(d_tel);
      d_tel = nullptr;
    }
    if (h_ring != nullptr) {
      (void)cudaFreeHost(h_ring);
      h_ring = nullptr;
      d_ring = nullptr;
    }
#else
    h_ring = nullptr;
    d_ring = nullptr;
    d_tel  = nullptr;
#endif
    cached_tel       = QwenOrbitalDeviceTelemetry{};
    tier_commit_hash = 0ULL;
    n_slots          = 0;
    max_forced       = kMaxOrbitalForced;
    sink_blks        = kDefaultSinkBlks;
    local_blks       = kDefaultLocalBlks;
  }

#if defined(__CUDACC__) && !defined(STRATA_HIP_AMD)
  inline void launch_inject(
      int32_t        n_rows,
      int32_t        max_blks_live,
      const uint16_t* qsa_scores_u16,
      int32_t        score_stride,
      int32_t        grp_tok,
      int32_t        prepooled_scores,
      int32_t        m_cur_tile,
      int32_t*       sel_blks_base,
      int32_t*       n_sel_base,
      const int32_t* d_pos_b,
      int32_t        const_base_pos,
      int32_t        pos_row_base,
      int32_t        query_stride,
      int32_t        const_slot_id,
      const int32_t* d_slot_ids,
      int32_t        S,
      const int32_t* d_tok_bi,
      const int32_t* d_tok_s,
      const int32_t* d_tree_alt_start,
      const uint8_t* ph_exact_mask,
      uint32_t*      ph_unexact_hits,
      int32_t        ph_lazy_slots,
      int32_t        ph_mask_stride,
      cudaStream_t   stream) const noexcept {
    if (!armed.load(std::memory_order_acquire) || d_ring == nullptr || n_rows <= 0 || max_forced <= 0 || max_blks_live <= 0) return;
    k_qwen_orbital_inject_sel_blks<<<dim3(n_rows, 1), 256, 0, stream>>>(
        d_ring, n_slots, tier_commit_hash, max_forced, sink_blks, local_blks, max_blks_live,
        qsa_scores_u16, score_stride, grp_tok, prepooled_scores, m_cur_tile,
        sel_blks_base, n_sel_base, d_pos_b, const_base_pos, pos_row_base, query_stride,
        const_slot_id, d_slot_ids, S, d_tok_bi, d_tok_s, d_tree_alt_start,
        ph_exact_mask, ph_unexact_hits, ph_lazy_slots, ph_mask_stride, d_tel);
  }
#endif

  ~QwenOrbitalC2CState() { destroy(); }
  QwenOrbitalC2CState() = default;
  QwenOrbitalC2CState(const QwenOrbitalC2CState&) = delete;
  QwenOrbitalC2CState& operator=(const QwenOrbitalC2CState&) = delete;
};

}  // namespace orbital_c2c
}  // namespace strata
