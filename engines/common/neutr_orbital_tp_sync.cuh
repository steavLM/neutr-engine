// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// neutr_orbital_tp_sync.cuh — TP>=2 Immutable ORBS Snapshot & Stage-3b
//   Span Broadcast Contract (shared across Glimmer & Qwen 4)
//
// Core invariant:
//   In tensor parallelism (TP>=2), ranks 1..tp-1 MUST NEVER independently poll
//   the host C2C ring or clock. Rank 0 snapshots the 576 B ORBS frame once per
//   step/chunk, optionally expands Stage-3b PhotonRefreshSpans deterministically,
//   and broadcasts the fixed 1664 B `OrbitalStepSnapshot` to every rank. Every
//   rank validates magic/hash/slot/epoch/reserved/checksums before applying any
//   forced blocks or KV refresh spans. Any divergence fails closed.
//
// Pure header-only C++17 / CUDA / HIP (zero allocations, zero VRAM overhead).
// =============================================================================
#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace neutr {
namespace orbital_tp {

static constexpr uint32_t kTierMagic         = 0x4F524253u;  // "ORBS" (:8086 ONLY)
static constexpr uint32_t kSnapshotMagic     = 0x5350544Fu;  // "OPTS" LE
static constexpr uint32_t kSnapshotVersion   = 1u;
static constexpr uint32_t kMaxOrbitalForced  = 128u;
static constexpr uint32_t kMaxBroadcastSpans = 128u;
static constexpr uint32_t kFlagHasSpans      = 1u << 0;

inline constexpr uint32_t kInvalidSeqGen       = 0xFFFFFFFFu;
inline constexpr uint32_t kInvalidChecksum     = 0xDEADBEEFu;
inline constexpr uint32_t kInvalidSpanChecksum = 0xCAFEBABEu;

enum OrbitalStatus : uint32_t {
  STATUS_NONE          = 0u,  // ring == nullptr or unarmed (empty valid snapshot)
  STATUS_OK            = 1u,  // validated seqlock + magic + hash + slot + checksum
  STATUS_DISABLED      = 2u,  // :8085 lossless / disabled / dense fallback
  STATUS_TORN          = 3u,  // busy odd seq_gen or torn seq_gen != seq_commit
  STATUS_BAD_MAGIC     = 4u,  // tier_magic != 0x4F524253u
  STATUS_BAD_HASH      = 5u,  // tier_commit_hash mismatch or zero
  STATUS_SLOT_MISMATCH = 6u,  // slot_id mismatch
  STATUS_BAD_COUNT     = 7u,  // count > 128
  STATUS_BAD_CHECKSUM  = 8u,  // checksum_xor mismatch or reserved[] non-zero
  STATUS_BAD_SNAPSHOT  = 9u,  // OPTS header / epoch / span checksum / rank mismatch
};

// Byte-for-byte mirror of QwenOrbitalForcedBlocks / GlimmerOrbitalForcedBlocks (576 B).
struct alignas(64) OrbitalForcedFrame {
  uint32_t seq_gen;           // [0]
  uint32_t seq_commit;        // [4]
  uint32_t tier_magic;        // [8]  Must equal kTierMagic ("ORBS")
  uint32_t count;             // [12] 0..128
  uint64_t tier_commit_hash;  // [16] Non-zero :8086 commit hash
  int32_t  slot_id;           // [24] Target KV slot ID
  int32_t  query_pos;         // [28] Informational (-1 = wildcard)
  uint32_t checksum_xor;      // [32] Position-mixed XOR checksum
  uint32_t flags;             // [36] Reserved flags
  uint32_t max_l1_blk_hint;   // [40] Host n_l1_blks snapshot
  uint32_t reserved[5];       // [44..63] Must be zero
  uint32_t blk_ids[kMaxOrbitalForced];  // [64..575]
};

static_assert(alignof(OrbitalForcedFrame) == 64, "OrbitalForcedFrame must be 64B aligned");
static_assert(sizeof(OrbitalForcedFrame) == 576, "OrbitalForcedFrame must be 576B");
static_assert(offsetof(OrbitalForcedFrame, seq_gen) == 0, "seq_gen offset");
static_assert(offsetof(OrbitalForcedFrame, seq_commit) == 4, "seq_commit offset");
static_assert(offsetof(OrbitalForcedFrame, tier_magic) == 8, "tier_magic offset");
static_assert(offsetof(OrbitalForcedFrame, count) == 12, "count offset");
static_assert(offsetof(OrbitalForcedFrame, tier_commit_hash) == 16, "tier_commit_hash offset");
static_assert(offsetof(OrbitalForcedFrame, slot_id) == 24, "slot_id offset");
static_assert(offsetof(OrbitalForcedFrame, query_pos) == 28, "query_pos offset");
static_assert(offsetof(OrbitalForcedFrame, checksum_xor) == 32, "checksum_xor offset");
static_assert(offsetof(OrbitalForcedFrame, flags) == 36, "flags offset");
static_assert(offsetof(OrbitalForcedFrame, max_l1_blk_hint) == 40, "max_l1_blk_hint offset");
static_assert(offsetof(OrbitalForcedFrame, reserved) == 44, "reserved offset");
static_assert(offsetof(OrbitalForcedFrame, blk_ids) == 64, "blk_ids offset");

struct OrbitalRefreshSpan {
  int32_t beg;
  int32_t end;
};
static_assert(sizeof(OrbitalRefreshSpan) == 8, "OrbitalRefreshSpan must be 8B");

// Fixed 1664 B (26 cache lines) immutable broadcast envelope for TP>=2.
struct alignas(64) OrbitalStepSnapshot {
  // Cache line 0 (bytes 0..63): envelope metadata
  uint32_t wire_magic;         // [0]  kSnapshotMagic ("OPTS")
  uint32_t wire_version;       // [4]  kSnapshotVersion (1)
  uint64_t step_epoch;         // [8]  Monotonic step/chunk epoch assigned by Rank 0
  uint32_t rank0_seq_gen;      // [16] Snapshot frame.seq_gen (0 when STATUS_NONE/rejected)
  uint32_t span_count;         // [20] Valid spans in spans[0..span_count-1] (0..128)
  uint32_t snapshot_status;    // [24] OrbitalStatus produced by Rank 0
  uint32_t flags;              // [28] Bitfield (kFlagHasSpans)
  uint32_t span_checksum_xor;  // [32] Position-mixed XOR over spans[0..span_count-1]
  uint32_t hdr_checksum_xor;   // [36] XOR integrity over header + frame ck + span ck
  uint32_t reserved[6];        // [40..63] Must be zero

  // Cache lines 1..9 (bytes 64..639): exact 576 B ORBS frame
  OrbitalForcedFrame frame;

  // Cache lines 10..25 (bytes 640..1663): sorted coalesced Stage-3b spans
  OrbitalRefreshSpan spans[kMaxBroadcastSpans];
};

static_assert(alignof(OrbitalStepSnapshot) == 64, "OrbitalStepSnapshot must be 64B aligned");
static_assert(sizeof(OrbitalStepSnapshot) == 1664, "OrbitalStepSnapshot must be 1664B");
static_assert(offsetof(OrbitalStepSnapshot, frame) == 64, "frame offset must be 64");
static_assert(offsetof(OrbitalStepSnapshot, spans) == 640, "spans offset must be 640");

#if defined(__CUDACC__) || defined(__HIPCC__)
#define NEUTR_ORB_TP_HD __host__ __device__ __forceinline__
#else
#define NEUTR_ORB_TP_HD inline
#endif

NEUTR_ORB_TP_HD uint32_t rotl32(uint32_t x, uint32_t r) noexcept {
  r &= 31u;
  return r ? ((x << r) | (x >> (32u - r))) : x;
}

NEUTR_ORB_TP_HD uint32_t compute_forced_meta_xor(
    uint32_t        tier_magic,
    uint64_t        tier_commit_hash,
    int32_t         slot_id,
    uint32_t        count,
    int32_t         query_pos,
    uint32_t        flags,
    uint32_t        max_l1_blk_hint,
    const uint32_t* reserved) noexcept {
  const uint32_t h_lo = static_cast<uint32_t>(tier_commit_hash & 0xFFFFFFFFULL);
  const uint32_t h_hi = static_cast<uint32_t>(tier_commit_hash >> 32);
  uint32_t ck = 0x9E3779B9u;
  ck ^= tier_magic;
  ck ^= rotl32(h_lo, 7u) ^ rotl32(h_hi, 19u);
  ck ^= rotl32(static_cast<uint32_t>(slot_id), 11u) ^ (count * 0x85EBCA6Bu);
  ck ^= rotl32(static_cast<uint32_t>(query_pos), 17u) ^ rotl32(flags, 23u);
  ck ^= rotl32(max_l1_blk_hint, 29u);
  if (reserved != nullptr) {
    for (int k = 0; k < 5; ++k) {
      ck ^= rotl32(reserved[k], static_cast<uint32_t>(k * 5 + 3));
    }
  }
  return ck;
}

NEUTR_ORB_TP_HD uint32_t orbital_blk_mix(uint32_t blk_id, uint32_t idx) noexcept {
  return rotl32(blk_id * 0x27D4EB2Du + (idx + 1u) * 0x165667B1u, (idx * 7u + 5u) & 31u);
}

NEUTR_ORB_TP_HD uint32_t compute_forced_checksum_xor(const OrbitalForcedFrame& e) noexcept {
  const uint32_t n = (e.count > kMaxOrbitalForced) ? kMaxOrbitalForced : e.count;
  uint32_t ck = compute_forced_meta_xor(
      e.tier_magic, e.tier_commit_hash, e.slot_id, n,
      e.query_pos, e.flags, e.max_l1_blk_hint, e.reserved);
  for (uint32_t i = 0u; i < n; ++i) {
    ck ^= orbital_blk_mix(e.blk_ids[i], i);
  }
  return ck;
}

NEUTR_ORB_TP_HD uint32_t compute_spans_checksum_xor(
    const OrbitalRefreshSpan* spans, uint32_t count) noexcept {
  const uint32_t n = (count > kMaxBroadcastSpans) ? kMaxBroadcastSpans : count;
  uint32_t ck = 0x517CC1B7u ^ (n * 0x9E3779B1u);
  for (uint32_t i = 0u; i < n; ++i) {
    const uint32_t b = static_cast<uint32_t>(spans[i].beg);
    const uint32_t e = static_cast<uint32_t>(spans[i].end);
    ck ^= rotl32(b * 0x85EBCA6Bu + (i + 1u) * 0xC2B2AE35u, (i * 5u + 3u) & 31u);
    ck ^= rotl32(e * 0x27D4EB2Du + (i + 1u) * 0x165667B1u, (i * 11u + 7u) & 31u);
  }
  return ck;
}

NEUTR_ORB_TP_HD uint32_t compute_snapshot_hdr_xor(const OrbitalStepSnapshot& s) noexcept {
  const uint32_t e_lo = static_cast<uint32_t>(s.step_epoch & 0xFFFFFFFFULL);
  const uint32_t e_hi = static_cast<uint32_t>(s.step_epoch >> 32);
  uint32_t ck = 0xA5A55A5Au;
  ck ^= s.wire_magic;
  ck ^= rotl32(s.wire_version, 3u);
  ck ^= rotl32(e_lo, 7u) ^ rotl32(e_hi, 17u);
  ck ^= rotl32(s.rank0_seq_gen, 11u) ^ (s.span_count * 0x85EBCA6Bu);
  ck ^= rotl32(s.snapshot_status, 13u) ^ rotl32(s.flags, 21u);
  ck ^= rotl32(s.span_checksum_xor, 25u);
  ck ^= rotl32(s.frame.checksum_xor, 29u);
  for (int k = 0; k < 6; ++k) {
    ck ^= rotl32(s.reserved[k], static_cast<uint32_t>(k * 4 + 1));
  }
  return ck;
}

#undef NEUTR_ORB_TP_HD

inline OrbitalStatus validate_forced_frame(
    const OrbitalForcedFrame& f,
    int32_t                   expected_slot_id,
    uint64_t                  expected_tier_hash) noexcept {
  if (f.tier_magic != kTierMagic) return STATUS_BAD_MAGIC;
  if (expected_tier_hash == 0ULL || f.tier_commit_hash != expected_tier_hash) return STATUS_BAD_HASH;
  if (f.slot_id != expected_slot_id) return STATUS_SLOT_MISMATCH;
  if (f.count > kMaxOrbitalForced) return STATUS_BAD_COUNT;
  if (f.flags > 1u || (f.count != 0u && f.flags != 1u)) return STATUS_BAD_CHECKSUM;
  for (int k = 0; k < 5; ++k) {
    if (f.reserved[k] != 0u) return STATUS_BAD_CHECKSUM;
  }
  if (compute_forced_checksum_xor(f) != f.checksum_xor) return STATUS_BAD_CHECKSUM;
  return STATUS_OK;
}

inline void finalize_snapshot_checksums(OrbitalStepSnapshot* out_snap) noexcept {
  if (!out_snap) return;
  out_snap->wire_magic   = kSnapshotMagic;
  out_snap->wire_version = kSnapshotVersion;
  std::memset(out_snap->reserved, 0, sizeof(out_snap->reserved));
  if (out_snap->span_count > kMaxBroadcastSpans) out_snap->span_count = kMaxBroadcastSpans;
  out_snap->flags = (out_snap->span_count > 0u) ? (out_snap->flags | kFlagHasSpans)
                                                : (out_snap->flags & ~kFlagHasSpans);
  out_snap->span_checksum_xor = compute_spans_checksum_xor(out_snap->spans, out_snap->span_count);
  out_snap->hdr_checksum_xor  = compute_snapshot_hdr_xor(*out_snap);
}

// Pure deterministic Stage-3b span builder matching Glimmer's lifecycle expansion:
//   - sort + deduplicate blk_ids
//   - expand each [b_start, b_end) by [-pad_left, +pad_right)
//   - clamp to [0, comp_end)
//   - coalesce overlapping/adjacent spans while total width <= max_coalesce_len
//   - optionally bound total tokens emitted across spans via max_total_tokens (0 = unlimited)
// Returns span count (<= min(max_spans, kMaxBroadcastSpans)).
inline uint32_t build_photon_refresh_spans(
    const OrbitalForcedFrame& frame,
    int32_t                   l1_shift,
    int32_t                   l1_tokens,
    int32_t                   pad_left,
    int32_t                   pad_right,
    int32_t                   comp_end,
    int32_t                   max_coalesce_len,
    int32_t                   max_total_tokens,
    OrbitalRefreshSpan*       out_spans,
    uint32_t                  max_spans) noexcept {
  if (!out_spans || max_spans == 0u || comp_end <= 0 || frame.count == 0u ||
      frame.count > kMaxOrbitalForced || l1_shift < 0 || l1_shift >= 31 || l1_tokens <= 0) {
    return 0u;
  }
  const uint32_t cap = std::min<uint32_t>(max_spans, kMaxBroadcastSpans);
  uint32_t sorted_blks[kMaxOrbitalForced];
  for (uint32_t i = 0u; i < frame.count; ++i) sorted_blks[i] = frame.blk_ids[i];
  std::sort(sorted_blks, sorted_blks + frame.count);
  const uint32_t uniq_cnt = static_cast<uint32_t>(
      std::unique(sorted_blks, sorted_blks + frame.count) - sorted_blks);

  uint32_t out_n = 0u;
  int64_t  used_toks = 0;
  const int64_t comp_end64 = static_cast<int64_t>(comp_end);
  for (uint32_t i = 0u; i < uniq_cnt; ++i) {
    const uint64_t b_start64 = static_cast<uint64_t>(sorted_blks[i]) << static_cast<uint32_t>(l1_shift);
    if (b_start64 >= static_cast<uint64_t>(comp_end)) continue;
    const int64_t b_start = static_cast<int64_t>(b_start64);
    const int64_t b_end   = std::min<int64_t>(comp_end64, b_start + static_cast<int64_t>(l1_tokens));
    const int64_t s_beg64 = std::max<int64_t>(0, b_start - static_cast<int64_t>(pad_left));
    const int64_t s_end64 = std::min<int64_t>(comp_end64, b_end + static_cast<int64_t>(pad_right));
    if (s_beg64 >= s_end64) continue;
    const int32_t s_beg   = static_cast<int32_t>(s_beg64);
    const int32_t s_end   = static_cast<int32_t>(s_end64);

    if (out_n > 0u && s_beg <= out_spans[out_n - 1u].end &&
        (max_coalesce_len <= 0 ||
         (static_cast<int64_t>(s_end) - static_cast<int64_t>(out_spans[out_n - 1u].beg)) <=
             static_cast<int64_t>(max_coalesce_len))) {
      const int32_t new_end = std::max<int32_t>(out_spans[out_n - 1u].end, s_end);
      const int32_t delta   = new_end - out_spans[out_n - 1u].end;
      if (max_total_tokens > 0 && used_toks + delta > max_total_tokens) {
        const int32_t allow = static_cast<int32_t>(max_total_tokens - used_toks);
        if (allow > 0) {
          out_spans[out_n - 1u].end += allow;
          used_toks += allow;
        }
        break;
      }
      out_spans[out_n - 1u].end = new_end;
      used_toks += delta;
    } else {
      const int32_t eff_beg =
          (out_n > 0u) ? std::max<int32_t>(s_beg, out_spans[out_n - 1u].end) : s_beg;
      if (eff_beg >= s_end) continue;
      if (out_n >= cap) break;
      int32_t eff_end = s_end;
      if (max_total_tokens > 0) {
        const int64_t rem = static_cast<int64_t>(max_total_tokens) - used_toks;
        if (rem <= 0) break;
        if (static_cast<int64_t>(eff_end - eff_beg) > rem) {
          eff_end = eff_beg + static_cast<int32_t>(rem);
        }
      }
      if (eff_end <= eff_beg) break;
      out_spans[out_n++] = OrbitalRefreshSpan{eff_beg, eff_end};
      used_toks += static_cast<int64_t>(eff_end - eff_beg);
    }
  }
  return out_n;
}

// Rank-0-only bounded seqlock reader. Writes an immutable OrbitalStepSnapshot
// (safe to broadcast unchanged to ranks 1..tp-1). Returns out_snap->snapshot_status.
inline OrbitalStatus snapshot_orbital_ring_entry(
    const OrbitalForcedFrame* entry,
    int32_t                   slot_id,
    uint64_t                  expected_tier_hash,
    uint64_t                  step_epoch,
    OrbitalStepSnapshot*      out_snap,
    int                       max_attempts = 4) noexcept {
  if (!out_snap) return STATUS_BAD_SNAPSHOT;
  std::memset(out_snap, 0, sizeof(*out_snap));
  out_snap->step_epoch = step_epoch;
  if (!entry) {
    out_snap->snapshot_status = STATUS_NONE;
    finalize_snapshot_checksums(out_snap);
    return STATUS_NONE;
  }
  if (expected_tier_hash == 0ULL) {
    out_snap->snapshot_status = STATUS_DISABLED;
    finalize_snapshot_checksums(out_snap);
    return STATUS_DISABLED;
  }

  OrbitalStatus last_err = STATUS_TORN;
  for (int attempt = 0; attempt < max_attempts; ++attempt) {
    const uint32_t s1 = __atomic_load_n(&entry->seq_gen, __ATOMIC_ACQUIRE);
    if (s1 == 0u) {
      out_snap->snapshot_status = STATUS_NONE;
      finalize_snapshot_checksums(out_snap);
      return STATUS_NONE;
    }
    if ((s1 & 1u) != 0u) {
      last_err = STATUS_TORN;
      continue;
    }
    constexpr size_t kFrameWords = sizeof(OrbitalForcedFrame) / sizeof(uint32_t);
    uint32_t raw_words[kFrameWords];
    const uint32_t* src_words = reinterpret_cast<const uint32_t*>(entry);
    for (size_t wi = 0; wi < kFrameWords; ++wi) {
      raw_words[wi] = __atomic_load_n(src_words + wi, __ATOMIC_RELAXED);
    }
    OrbitalForcedFrame snap{};
    std::memcpy(&snap, raw_words, sizeof(snap));
#if defined(__aarch64__)
    asm volatile("dmb oshld" ::: "memory");
#endif
    std::atomic_thread_fence(std::memory_order_acquire);
    const uint32_t s2 = __atomic_load_n(&entry->seq_gen, __ATOMIC_ACQUIRE);
    const uint32_t sc = __atomic_load_n(&entry->seq_commit, __ATOMIC_ACQUIRE);
    if (s1 != s2 || sc != s1) {
      last_err = STATUS_TORN;
      continue;
    }
    const OrbitalStatus vst = validate_forced_frame(snap, slot_id, expected_tier_hash);
    if (vst != STATUS_OK) {
      out_snap->snapshot_status = vst;
      finalize_snapshot_checksums(out_snap);
      return vst;
    }
    out_snap->rank0_seq_gen   = s1;
    out_snap->snapshot_status = STATUS_OK;
    out_snap->frame           = snap;
    finalize_snapshot_checksums(out_snap);
    return STATUS_OK;
  }

  out_snap->snapshot_status = last_err;
  finalize_snapshot_checksums(out_snap);
  return last_err;
}

// Ranks 1..tp-1 validation gate before touching mirrored frame or spans.
// Returns true iff the broadcast envelope, frame (when STATUS_OK), and spans are valid.
inline bool validate_broadcast_snapshot(
    const OrbitalStepSnapshot& snap,
    int32_t                    expected_slot_id,
    uint64_t                   expected_tier_hash,
    uint64_t                   expected_epoch,
    int32_t                    max_span_end = INT32_MAX) noexcept {
  if (expected_tier_hash == 0ULL) return false;
  if (snap.wire_magic != kSnapshotMagic) return false;
  if (snap.wire_version != kSnapshotVersion) return false;
  if (snap.step_epoch != expected_epoch) return false;
  if (snap.span_count > kMaxBroadcastSpans) return false;
  if (snap.snapshot_status > STATUS_BAD_SNAPSHOT) return false;
  for (int k = 0; k < 6; ++k) {
    if (snap.reserved[k] != 0u) return false;
  }
  if ((snap.flags & ~kFlagHasSpans) != 0u) return false;
  const bool want_has_spans = (snap.span_count > 0u);
  if (((snap.flags & kFlagHasSpans) != 0u) != want_has_spans) return false;
  if (compute_spans_checksum_xor(snap.spans, snap.span_count) != snap.span_checksum_xor) return false;
  if (compute_snapshot_hdr_xor(snap) != snap.hdr_checksum_xor) return false;

  if (snap.snapshot_status == STATUS_OK) {
    if (snap.rank0_seq_gen == 0u || (snap.rank0_seq_gen & 1u) != 0u) return false;
    if (snap.frame.seq_gen != snap.rank0_seq_gen || snap.frame.seq_commit != snap.rank0_seq_gen) return false;
    if (validate_forced_frame(snap.frame, expected_slot_id, expected_tier_hash) != STATUS_OK) return false;
    // Validate span monotonicity & bounds
    int32_t prev_end = 0;
    for (uint32_t i = 0u; i < snap.span_count; ++i) {
      if (snap.spans[i].beg < 0 || snap.spans[i].end <= snap.spans[i].beg) return false;
      if (snap.spans[i].end > max_span_end) return false;
      if (i > 0u && snap.spans[i].beg < prev_end) return false;
      prev_end = snap.spans[i].end;
    }
  } else if (snap.snapshot_status == STATUS_NONE ||
             snap.snapshot_status == STATUS_DISABLED ||
             snap.snapshot_status == STATUS_TORN) {
    // Valid empty/transient-tear reject envelope: must carry zero forced blocks, spans, & frame fields.
    if (snap.span_count != 0u || snap.rank0_seq_gen != 0u ||
        snap.frame.seq_gen != 0u || snap.frame.seq_commit != 0u ||
        snap.frame.count != 0u || snap.frame.tier_magic != 0u ||
        snap.frame.tier_commit_hash != 0ULL || snap.frame.checksum_xor != 0u) {
      return false;
    }
  } else {
    // Fail closed on STATUS_BAD_MAGIC / STATUS_BAD_HASH / STATUS_SLOT_MISMATCH /
    // STATUS_BAD_COUNT / STATUS_BAD_CHECKSUM / STATUS_BAD_SNAPSHOT or unknown status.
    return false;
  }
  return true;
}

// Little-endian wire serialization (exact sizeof(OrbitalStepSnapshot) = 1664 B).
// Note: repo targets LE ARM64/x86_64; explicit helper keeps cross-node TCP framing uniform.
inline void serialize_snapshot_le(const OrbitalStepSnapshot& snap, uint8_t* dst) noexcept {
  std::memcpy(dst, &snap, sizeof(OrbitalStepSnapshot));
}

inline bool deserialize_snapshot_le(
    const uint8_t*       src,
    size_t               src_len,
    int32_t              expected_slot_id,
    uint64_t             expected_tier_hash,
    uint64_t             expected_epoch,
    OrbitalStepSnapshot* out_snap,
    int32_t              max_span_end = INT32_MAX) noexcept {
  if (!src || !out_snap || src_len != sizeof(OrbitalStepSnapshot)) {
    if (out_snap) std::memset(out_snap, 0, sizeof(*out_snap));
    return false;
  }
  std::memcpy(out_snap, src, sizeof(OrbitalStepSnapshot));
  if (!validate_broadcast_snapshot(
          *out_snap, expected_slot_id, expected_tier_hash, expected_epoch, max_span_end)) {
    std::memset(out_snap, 0, sizeof(*out_snap));
    return false;
  }
  return true;
}

// Cross-rank agreement check (call after barrier; fails closed on ANY divergence).
inline bool verify_rank_agreement(
    const uint32_t* rank_seq_gens,
    const uint32_t* rank_checksums,
    const uint32_t* rank_span_checksums,
    int32_t         tp_size) noexcept {
  if (!rank_seq_gens || !rank_checksums || tp_size <= 0) return false;
  const uint32_t s0  = rank_seq_gens[0];
  const uint32_t c0  = rank_checksums[0];
  const uint32_t sp0 = rank_span_checksums ? rank_span_checksums[0] : 0u;
  for (int32_t r = 1; r < tp_size; ++r) {
    if (rank_seq_gens[r] != s0) return false;
    if (rank_checksums[r] != c0) return false;
    if (rank_span_checksums && rank_span_checksums[r] != sp0) return false;
  }
  return true;
}

}  // namespace orbital_tp
}  // namespace neutr
