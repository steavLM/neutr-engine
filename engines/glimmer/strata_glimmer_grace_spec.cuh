#pragma once
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// strata_glimmer_grace_spec.cuh
//
// Wave 4-N5: Grace 20-Core Coherent CPU Speculation Trio Mailbox +
//            64-Byte Coherent GPU Stop/Cancel Bitmask for Meta Muse Glimmer 1.5
//            (DGX Spark GB10 NVLink-C2C, sm_121a, CUDA 12.4+/13.0)
//
// Architecture (0 B GPU VRAM, 0 cudaMemcpy, 0.000000 KL Lossless):
//   1. `GlimmerCoherentSuffixMailbox` (32 KiB, alignas(64), cudaHostAllocMapped):
//      - Supports B <= 32 concurrent slots, K_max = 63 candidate draft tokens
//        (covers both DFlash-2 K=15 and Wave 4 Tree-32/64 tip extension!).
//      - 3 independent lock-free seqlock channels per slot (1,024 B/slot):
//          * ch 0: `GraceSuffixIndex` 256K-token ring (64x deeper than GPU 4K!)
//          * ch 1: `AlphaSAM` AST-aware identifier/literal alpha-renaming
//          * ch 2: `GraceCorpusIndex` read-only workspace/repo index (Turn-1 cold!)
//      - 1 dedicated 64B GPU-written feedback cache line per slot (zero false
//        sharing with CPU writer cache lines!).
//      - Lock-free ARM64/Blackwell C2C seqlock protocol:
//          CPU:  __atomic_exchange_n(&seq_ready, odd, __ATOMIC_ACQ_REL)
//                -> write metadata + tokens[0..draft_len-1]
//                -> __atomic_store_n(&seq_commit, even, __ATOMIC_RELEASE)
//                -> __atomic_store_n(&seq_ready,  even, __ATOMIC_RELEASE)
//          GPU:  warp-parallel ld.acquire.sys.global.b32(seq_ready) (lanes 0..2)
//                -> warp-parallel ld.relaxed.sys.global.b32(meta) (lanes 0..23)
//                -> coalesced ld.relaxed.sys.global.b32(winning tokens[0..62])
//                -> REDUX.SYNC.XOR dependency-ordered ld.acquire.sys(seq_ready/commit)
//                -> accept iff s1 == s2 == sc && even && all tokens in [0, 202048)!
//
//   2. `GlimmerCoherentCancelMask` (64 B, alignas(64), cudaHostAllocMapped):
//      - 1 cache line for 0-us GPU burst cancellation when an SSE client
//        disconnects or a K-way sibling branch finishes (Audit #6 #10, saving
//        100-600 ms/burst!).
//      - Polled via `ld.acquire.sys.global.b32` inside `k_glimmer_while_decide`
//        and `k_glimmer_poll_cancel_batch` inside captured CUDA Graphs!
//
//   3. Zero-Spill Device Kernels (all 0B stack / 0B local memory, CUDA Graph
//      capture + replay compatible, < 2 us on GB10 C2C):
//      - `k_glimmer_poll_grace_mailbox`: picks longest valid match across
//        Suffix256K / AlphaSAM / Corpus (and optional GPU 4K SAM tie-compare),
//        writes up to K=63 draft tokens, drives `dflash_if_handle` bypass!
//      - `k_glimmer_grace_extend_tip`: appends up to K=63 tip extension tokens
//        onto existing DFlash-2 drafts (0 ms extra GPU draft!).
//      - `k_glimmer_while_seed_coherent` & `k_glimmer_while_decide`: 0-us
//        coherent cancel + K-way sibling abort + EOS/max_steps WHILE control!
//      - `k_glimmer_poll_cancel_batch`: propagates coherent cancel bits into
//        per-slot `d_stop_flags[0..B-1]` for batched decoding!
// =============================================================================

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#ifndef GLIMMER_HAS_COND_GRAPH
#if defined(__CUDACC__) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
#define GLIMMER_HAS_COND_GRAPH 1
#else
#define GLIMMER_HAS_COND_GRAPH 0
#endif
#endif

namespace glimmer_grace {

// =============================================================================
// 1. Muse Glimmer 1.5 ABI Constants (Byte-Exact Parity with glimmer_grace_spec.zig)
// =============================================================================

static constexpr int32_t  kMaxSlots          = 32;      // B <= 32 concurrent batch slots
static constexpr int32_t  kMaxDraftK         = 63;      // K_max = 63 (K=15 DFlash + Tree-32/64 tip ext)
static constexpr int32_t  kTokenBufLen       = 64;      // 64 * 4B = 256B (4 cache lines)
static constexpr int32_t  kNumChannels       = 3;       // 0=Suffix256K, 1=AlphaSAM, 2=Corpus
static constexpr int32_t  kVocabSize         = 202048;  // Muse Glimmer 1.5 exact vocab
static constexpr int32_t  kSpecialTokMin     = 200000;  // <|begin_of_text|> .. 202047
static constexpr int32_t  kMaxKwayGroups     = 4;       // up to 4 concurrent K-way sibling groups
static constexpr int32_t  kDefaultMinHit     = 6;       // >= 6 draft tokens to bypass DFlash-2
static constexpr int32_t  kDefaultMinMatch   = 4;       // >= 4 matched context tokens

#if GLIMMER_HAS_COND_GRAPH
using CondHandle_t = cudaGraphConditionalHandle;
#else
using CondHandle_t = unsigned long long;
#endif

enum GlimmerGraceSource : int32_t {
  GLIMMER_GRACE_SRC_NONE        = 0,
  GLIMMER_GRACE_SRC_SUFFIX_256K = 1,  // Channel 0: 262,144-token per-slot ring
  GLIMMER_GRACE_SRC_ALPHA_SAM   = 2,  // Channel 1: AST-aware alpha-renaming refactor speculator
  GLIMMER_GRACE_SRC_CORPUS      = 3,  // Channel 2: Immutable read-only workspace/repo index
};

enum GlimmerGraceFlags : uint32_t {
  GLIMMER_GRACE_FLAG_NONE         = 0u,
  GLIMMER_GRACE_FLAG_RENAMED      = 1u << 0,  // AlphaSAM emitted >= 1 renamed identifier/literal
  GLIMMER_GRACE_FLAG_DEEP_GT4K    = 1u << 1,  // Match distance > 4,096 (beyond GPU 4K ring!)
  GLIMMER_GRACE_FLAG_TURN1_COLD   = 1u << 2,  // Cold Turn-1 workspace hit from GraceCorpusIndex
  GLIMMER_GRACE_FLAG_TIP_EXT      = 1u << 3,  // Tip extension anchored at tip of DFlash-2 draft
  GLIMMER_GRACE_FLAG_WIDE_32      = 1u << 4,  // Eligible for W=32 wide verification escalation
  GLIMMER_GRACE_FLAG_WIDE_64      = 1u << 5,  // Eligible for W=64 wide verification escalation
  GLIMMER_GRACE_FLAG_FROM_CURSOR  = 1u << 6,  // Draft originated from cursor-locked SAM continuation
  GLIMMER_GRACE_FLAG_SHADOW_VIEW  = 1u << 7,  // Draft originated from lazy shadow view (JSON/diff/line-strip)
  GLIMMER_GRACE_FLAG_NUMERIC_PROG = 1u << 8,  // Draft originated from polynomial numeric progression
};

enum GlimmerCancelReason : uint32_t {
  GLIMMER_CANCEL_RUNNING      = 0u,
  GLIMMER_CANCEL_MAX_STEPS    = 1u,
  GLIMMER_CANCEL_EOS_ALL      = 2u,
  GLIMMER_CANCEL_HOST_SLOT    = 3u,
  GLIMMER_CANCEL_GLOBAL_ABORT = 4u,
  GLIMMER_CANCEL_KWAY_SIBLING = 5u,
};

// =============================================================================
// 2. Hardware C2C Capabilities Probe
// =============================================================================

struct GlimmerC2CCaps {
  int32_t device_id                 = 0;
  int32_t pageable_memory_access    = 0;
  int32_t pageable_uses_host_pt     = 0;
  int32_t host_native_atomic        = 0;
  int32_t concurrent_managed_access = 0;
  int32_t unified_addressing        = 0;
  int32_t integrated_soc            = 0;
  int32_t sm_count                  = 0;
  bool    is_grace_c2c              = false;  // true on Grace-Blackwell C2C or integrated SoC (false on x86_64 discrete PCIe!)

  bool supports_c2c_atomics() const noexcept {
    return (host_native_atomic != 0) && (unified_addressing != 0);
  }
};

static inline GlimmerC2CCaps probe_c2c_caps(int32_t dev_id = 0) noexcept {
  GlimmerC2CCaps c{};
  c.device_id = dev_id;
  (void)cudaDeviceGetAttribute(&c.pageable_memory_access, cudaDevAttrPageableMemoryAccess, dev_id);
  (void)cudaDeviceGetAttribute(&c.pageable_uses_host_pt, cudaDevAttrPageableMemoryAccessUsesHostPageTables, dev_id);
  (void)cudaDeviceGetAttribute(&c.host_native_atomic, cudaDevAttrHostNativeAtomicSupported, dev_id);
  (void)cudaDeviceGetAttribute(&c.concurrent_managed_access, cudaDevAttrConcurrentManagedAccess, dev_id);
  (void)cudaDeviceGetAttribute(&c.unified_addressing, cudaDevAttrUnifiedAddressing, dev_id);
  (void)cudaDeviceGetAttribute(&c.integrated_soc, cudaDevAttrIntegrated, dev_id);
  (void)cudaDeviceGetAttribute(&c.sm_count, cudaDevAttrMultiProcessorCount, dev_id);
#if defined(__aarch64__) || defined(_M_ARM64)
  c.is_grace_c2c = (c.integrated_soc != 0) ||
                   (c.pageable_uses_host_pt != 0 && c.supports_c2c_atomics());
#else
  c.is_grace_c2c = (c.integrated_soc != 0);
#endif
  return c;
}

// =============================================================================
// 3. C/Zig-Shared Coherent NVLink-C2C Mailbox & Cancel Mask Structs (POD)
// =============================================================================

// One 320-byte (5 cache lines) seqlock-protected candidate channel for one engine.
// Written EXCLUSIVELY by Grace CPU; read EXCLUSIVELY by Blackwell GPU over C2C.
struct alignas(64) GlimmerMailboxChannel {
  // Cache line 0 (64 bytes): seqlock + match metadata
  uint32_t seq_ready;          // [0]  even = stable, odd = CPU write in progress, 0 = empty
  int32_t  anchor_tok;         // [4]  exact anchor token ID this draft is conditioned on
  int32_t  anchor_pos;         // [8]  logical sequence pos0 (-1 = wildcard / skip pos check)
  int32_t  draft_len;          // [12] number of valid draft tokens in `tokens[0..draft_len-1]` (0..63)
  int32_t  match_len;          // [16] matched suffix/alpha length (primary ranking key!)
  int32_t  bound_prefix_len;   // [20] leading tokens strictly bound (for AlphaSAM tie-break)
  int32_t  source_id;          // [24] GlimmerGraceSource (1=Suffix256K, 2=AlphaSAM, 3=Corpus)
  uint32_t flags;              // [28] GlimmerGraceFlags bitmask
  uint32_t match_distance;     // [32] lookback distance (Suffix256K) or corpus offset (Corpus)
  int32_t  num_unseen_idents;  // [36] unseen identifier count (AlphaSAM telemetry/gating)
  uint32_t seq_commit;         // [40] mirrored commit seq written BEFORE seq_ready goes even
  uint32_t pad[5];             // [44..63]
  // Cache lines 1..4 (256 bytes): candidate draft token IDs (up to K_max = 63 + 1 pad)
  int32_t  tokens[kTokenBufLen];
};

static_assert(sizeof(GlimmerMailboxChannel) == 320, "GlimmerMailboxChannel must be 320B (5 cache lines)");
static_assert(offsetof(GlimmerMailboxChannel, seq_commit) == 40, "seq_commit offset mismatch");
static_assert(offsetof(GlimmerMailboxChannel, tokens) == 64, "tokens offset must be 64B aligned");

// One 64-byte GPU-written feedback cache line per slot (ZERO false sharing with CPU writers!).
struct alignas(64) GlimmerMailboxSlotFeedback {
  uint32_t seq_consumed[kNumChannels];  // [0..11]  last consumed seq per channel (st.release.sys)
  int32_t  last_chosen_source;          // [12]     winning GlimmerGraceSource (0=miss)
  int32_t  last_draft_len;              // [16]     winning draft length (0..63)
  int32_t  last_match_len;              // [20]     winning match length
  uint32_t gpu_hits;                    // [24]     cumulative mailbox hits for this slot
  uint32_t gpu_misses;                  // [28]     cumulative mailbox misses for this slot
  uint32_t gpu_stale_skips;             // [32]     proposals skipped due to anchor/pos mismatch
  uint32_t gpu_torn_retries;            // [36]     seqlock torn-read retries (concurrent CPU publish)
  uint32_t pad[6];                      // [40..63]
};

static_assert(sizeof(GlimmerMailboxSlotFeedback) == 64, "GlimmerMailboxSlotFeedback must be 64B");

// One 1,024-byte (1 KiB) slot containing all 3 engine channels + 1 GPU feedback line.
struct alignas(64) GlimmerMailboxSlot {
  GlimmerMailboxChannel      channels[kNumChannels];  // [0..959]   3 x 320B = 960B
  GlimmerMailboxSlotFeedback feedback;                // [960..1023] 64B
};

static_assert(sizeof(GlimmerMailboxSlot) == 1024, "GlimmerMailboxSlot must be 1024B");
static_assert(offsetof(GlimmerMailboxSlot, feedback) == 960, "feedback offset must be 960B");

// Explicit Grace-Blackwell C2C store fence paired with odd seqlock `swpal` (and symmetric
// GPU `__threadfence_system()` / `ld.acquire.sys` protocol) so NO payload/metadata store
// can ever become visible to Blackwell ahead of the odd `seq_ready` publish!
static inline void host_c2c_store_fence() noexcept {
#if defined(__aarch64__) || defined(_M_ARM64)
  asm volatile("dmb ishst" ::: "memory");
#else
  __atomic_thread_fence(__ATOMIC_RELEASE);
#endif
}

// Full 32-slot coherent mailbox = 32 KiB (100% resident in Grace L1/L2 & Blackwell L2; 0 B VRAM!).
struct alignas(64) GlimmerCoherentSuffixMailbox {
  GlimmerMailboxSlot slots[kMaxSlots];

  // Host CPU lock-free seqlock publish (ARM64 LSE `swpal` + `stlr` via GCC/Clang atomics; 0 cudaMemcpy!).
  inline uint32_t host_publish(
      int32_t        slot_id,
      int32_t        channel_idx,
      int32_t        anchor_tok,
      int32_t        anchor_pos,
      const int32_t* tok_ids,
      int32_t        draft_len,
      int32_t        match_len,
      int32_t        bound_prefix_len,
      int32_t        source_id,
      uint32_t       flags = GLIMMER_GRACE_FLAG_NONE,
      uint32_t       match_distance = 0u,
      int32_t        num_unseen_idents = 0) noexcept {
    if (slot_id < 0 || slot_id >= kMaxSlots || channel_idx < 0 || channel_idx >= kNumChannels) {
      return 0u;
    }
    GlimmerMailboxChannel& ch = slots[slot_id].channels[channel_idx];
    const int32_t n = (tok_ids == nullptr || draft_len <= 0)
                          ? 0
                          : ((draft_len > kMaxDraftK) ? kMaxDraftK : draft_len);

    // Compute next odd/even sequence pair (wrap safely avoiding 0)
    uint32_t prev = __atomic_load_n(&ch.seq_ready, __ATOMIC_RELAXED);
    if ((prev & 1u) != 0u) prev += 1u;
    uint32_t odd  = prev + 1u;
    uint32_t even = prev + 2u;
    if (even == 0u) { odd = 1u; even = 2u; }

    // Step 1: Publish odd seq with ACQ_REL (`swpal`) + explicit `dmb ishst` (symmetric with
    //         GPU `__threadfence_system()` / `ld.acquire.sys`) so NO payload write can precede odd!
    (void)__atomic_exchange_n(&ch.seq_ready, odd, __ATOMIC_ACQ_REL);
    host_c2c_store_fence();

    // Step 2: Write clamped metadata + up to 63 draft tokens
    const int32_t clamped_mlen = (match_len < 0) ? 0 : ((match_len > kMaxDraftK) ? kMaxDraftK : match_len);
    const int32_t clamped_bpfx = (bound_prefix_len < 0) ? 0 : ((bound_prefix_len > n) ? n : bound_prefix_len);
    ch.anchor_tok        = anchor_tok;
    ch.anchor_pos        = anchor_pos;
    ch.draft_len         = n;
    ch.match_len         = clamped_mlen;
    ch.bound_prefix_len  = clamped_bpfx;
    ch.source_id         = source_id;
    ch.flags             = flags;
    ch.match_distance    = match_distance;
    ch.num_unseen_idents = num_unseen_idents;
    for (int32_t i = 0; i < n; ++i) {
      ch.tokens[i] = tok_ids[i];
    }

    // Step 3: Release-publish seq_commit, then seq_ready = even!
    __atomic_store_n(&ch.seq_commit, even, __ATOMIC_RELEASE);
    __atomic_store_n(&ch.seq_ready,  even, __ATOMIC_RELEASE);
    return even;
  }

  inline void host_clear_channel(int32_t slot_id, int32_t channel_idx) noexcept {
    if (slot_id < 0 || slot_id >= kMaxSlots || channel_idx < 0 || channel_idx >= kNumChannels) return;
    GlimmerMailboxChannel& ch = slots[slot_id].channels[channel_idx];
    uint32_t prev = __atomic_load_n(&ch.seq_ready, __ATOMIC_RELAXED);
    if ((prev & 1u) != 0u) prev += 1u;
    uint32_t odd  = prev + 1u;
    uint32_t even = prev + 2u;
    if (even == 0u) { odd = 1u; even = 2u; }
    (void)__atomic_exchange_n(&ch.seq_ready, odd, __ATOMIC_ACQ_REL);
    host_c2c_store_fence();
    ch.anchor_tok       = -1;
    ch.anchor_pos       = -1;
    ch.draft_len        = 0;
    ch.match_len        = 0;
    ch.bound_prefix_len = 0;
    ch.source_id        = GLIMMER_GRACE_SRC_NONE;
    ch.flags            = 0u;
    __atomic_store_n(&ch.seq_commit, even, __ATOMIC_RELEASE);
    __atomic_store_n(&ch.seq_ready,  even, __ATOMIC_RELEASE);
  }

  inline void host_clear_slot(int32_t slot_id) noexcept {
    if (slot_id < 0 || slot_id >= kMaxSlots) return;
    for (int32_t c = 0; c < kNumChannels; ++c) {
      host_clear_channel(slot_id, c);
    }
  }

  inline uint32_t host_load_consumed(int32_t slot_id, int32_t channel_idx) const noexcept {
    if (slot_id < 0 || slot_id >= kMaxSlots || channel_idx < 0 || channel_idx >= kNumChannels) return 0u;
    return __atomic_load_n(&slots[slot_id].feedback.seq_consumed[channel_idx], __ATOMIC_ACQUIRE);
  }
};

static_assert(sizeof(GlimmerCoherentSuffixMailbox) == 32768, "GlimmerCoherentSuffixMailbox must be 32 KiB");

// 64-byte C2C-coherent GPU Stop/Cancel Bitmask (Audit #6 #10: 0-us SSE disconnect & K-way abort!).
struct alignas(64) GlimmerCoherentCancelMask {
  // CPU-written coherent control words (offsets 0..31)
  uint32_t cancel_bits;                     // [0]      bit s = 1 -> cancel slot s immediately
  uint32_t active_bits;                     // [4]      bit s = 1 -> slot s active in current burst
  uint32_t generation;                      // [8]      monotonic burst generation counter
  uint32_t global_abort;                    // [12]     non-zero -> abort entire burst immediately
  uint32_t kway_group_mask[kMaxKwayGroups]; // [16..31] K-way sibling bitmasks (any finishes -> abort siblings)
  // GPU-written coherent telemetry words (offsets 32..47)
  uint32_t gpu_aborted_bits;                // [32]     slots aborted via host cancel or K-way sibling finish
  uint32_t gpu_finished_bits;               // [36]     slots finished via EOS / max_tokens
  uint32_t gpu_steps_done;                  // [40]     WHILE iterations executed before exit
  uint32_t gpu_abort_reason;                // [44]     GlimmerCancelReason
  uint32_t pad[4];                          // [48..63]
};

static_assert(sizeof(GlimmerCoherentCancelMask) == 64, "GlimmerCoherentCancelMask must be exactly 64B!");
static_assert(offsetof(GlimmerCoherentCancelMask, gpu_aborted_bits) == 32, "gpu_aborted_bits offset mismatch");

// Host helper methods for GlimmerCoherentCancelMask (free functions keep struct pure C POD!)
static inline uint32_t cancel_mask_reset_burst(
    GlimmerCoherentCancelMask* m, uint32_t active_bits, bool clear_kway_groups = true) noexcept {
  if (!m) return 0u;
  // P1: Use atomic RELEASE stores so a reset burst never races with stale cancel bits!
  __atomic_store_n(&m->global_abort, 0u, __ATOMIC_RELEASE);
  __atomic_store_n(&m->cancel_bits, 0u, __ATOMIC_RELEASE);
  __atomic_store_n(&m->active_bits, active_bits, __ATOMIC_RELEASE);
  if (clear_kway_groups) {
    for (int i = 0; i < kMaxKwayGroups; ++i) {
      __atomic_store_n(&m->kway_group_mask[i], 0u, __ATOMIC_RELEASE);
    }
  }
  __atomic_store_n(&m->gpu_aborted_bits, 0u, __ATOMIC_RELEASE);
  __atomic_store_n(&m->gpu_finished_bits, 0u, __ATOMIC_RELEASE);
  __atomic_store_n(&m->gpu_steps_done, 0u, __ATOMIC_RELEASE);
  __atomic_store_n(&m->gpu_abort_reason, GLIMMER_CANCEL_RUNNING, __ATOMIC_RELEASE);
  host_c2c_store_fence();
  uint32_t next_gen = __atomic_add_fetch(&m->generation, 1u, __ATOMIC_RELEASE);
  if (next_gen == 0u) next_gen = __atomic_add_fetch(&m->generation, 1u, __ATOMIC_RELEASE);
  host_c2c_store_fence();
  return next_gen;
}

static inline uint32_t cancel_mask_load_generation(const GlimmerCoherentCancelMask* m) noexcept {
  if (!m) return 0u;
  return __atomic_load_n(&m->generation, __ATOMIC_ACQUIRE);
}

static inline void cancel_mask_cancel_slot(GlimmerCoherentCancelMask* m, int32_t slot_id) noexcept {
  if (!m || slot_id < 0 || slot_id >= kMaxSlots) return;
  (void)__atomic_fetch_or(&m->cancel_bits, (1u << static_cast<uint32_t>(slot_id)), __ATOMIC_RELEASE);
}

// Generation-guarded slot cancel: refuses stale cancel from an earlier burst!
static inline bool cancel_mask_cancel_slot_gen(
    GlimmerCoherentCancelMask* m, int32_t slot_id, uint32_t expected_gen) noexcept {
  if (!m || slot_id < 0 || slot_id >= kMaxSlots || expected_gen == 0u) return false;
  if (__atomic_load_n(&m->generation, __ATOMIC_ACQUIRE) != expected_gen) return false;
  (void)__atomic_fetch_or(&m->cancel_bits, (1u << static_cast<uint32_t>(slot_id)), __ATOMIC_RELEASE);
  return true;
}

static inline void cancel_mask_clear_slot(GlimmerCoherentCancelMask* m, int32_t slot_id) noexcept {
  if (!m || slot_id < 0 || slot_id >= kMaxSlots) return;
  (void)__atomic_fetch_and(&m->cancel_bits, ~(1u << static_cast<uint32_t>(slot_id)), __ATOMIC_RELEASE);
}

static inline void cancel_mask_set_global_abort(GlimmerCoherentCancelMask* m) noexcept {
  if (!m) return;
  __atomic_store_n(&m->global_abort, 1u, __ATOMIC_RELEASE);
}

static inline void cancel_mask_register_kway_group(
    GlimmerCoherentCancelMask* m, int32_t group_idx, uint32_t slot_mask) noexcept {
  if (!m || group_idx < 0 || group_idx >= kMaxKwayGroups) return;
  __atomic_store_n(&m->kway_group_mask[group_idx], slot_mask, __ATOMIC_RELEASE);
}

// Per-slot GPU poll telemetry output (64B aligned, device-resident or mapped)
struct alignas(64) GlimmerGracePollMeta {
  int32_t  draft_len;         // [0]  adopted draft tokens (0 on miss / GPU SAM kept)
  int32_t  match_len;         // [4]  matched suffix/alpha length of winning proposal
  int32_t  bound_prefix_len;  // [8]  bound prefix length of winning proposal
  int32_t  source_id;         // [12] winning GlimmerGraceSource (0=miss/kept GPU SAM)
  uint32_t flags;             // [16] winning GlimmerGraceFlags
  uint32_t seq_seen;          // [20] seqlock version read
  int32_t  bypass_dflash;     // [24] 1 if DFlash-2 bypassed, 0 otherwise
  uint32_t dflash_if_val;     // [28] conditional handle value written (0=bypass, 1=run DFlash)
  uint32_t stale_skips;       // [32] channels rejected due to anchor/pos mismatch
  uint32_t torn_retries;      // [36] channels retried due to concurrent CPU write
  uint32_t grace_won;         // [40] 1 if Grace mailbox beat/replaced existing draft
  uint32_t pad[5];            // [44..63]
};

static_assert(sizeof(GlimmerGracePollMeta) == 64, "GlimmerGracePollMeta must be 64B");

// Standalone 64-byte loop control state driven by `k_glimmer_while_seed_coherent` +
// `k_glimmer_while_decide` inside Conditional CUDA 12.4+/13.0 WHILE Graphs.
struct alignas(64) GlimmerWhileDecideState {
  int32_t  step_counter;      // [0]  completed WHILE steps
  int32_t  max_steps;         // [4]  max steps allowed in this burst
  uint32_t eos_bits;          // [8]  bit s = 1 -> slot s hit EOS / max_new_tokens
  uint32_t aborted_bits;      // [12] bit s = 1 -> slot s aborted by cancel_mask or K-way sibling
  int32_t  grace_bypass_cnt;  // [16] count of steps bypassed by Grace mailbox or GPU SAM
  int32_t  dflash_run_cnt;    // [20] count of steps that executed DFlash-2
  uint32_t last_reason;       // [24] GlimmerCancelReason
  uint32_t still_running;     // [28] 1 if WHILE loop continued, 0 if exited
  uint32_t seed_generation;   // [32] GlimmerCoherentCancelMask::generation latched at burst seed
  uint32_t pad[7];            // [36..63]
};

static_assert(sizeof(GlimmerWhileDecideState) == 64, "GlimmerWhileDecideState must be 64B");

// =============================================================================
// 4. RAII Zero-VRAM Mapped Host Arena (`cudaHostAllocMapped`)
// =============================================================================

struct GlimmerGraceCoherentArena {
  GlimmerCoherentSuffixMailbox* h_mailbox = nullptr;
  GlimmerCoherentSuffixMailbox* d_mailbox = nullptr;
  GlimmerCoherentCancelMask*    h_cancel  = nullptr;
  GlimmerCoherentCancelMask*    d_cancel  = nullptr;
  GlimmerC2CCaps                caps{};
  bool                          initialized = false;

  cudaError_t init(int32_t dev_id = 0) noexcept {
    destroy();
    caps = probe_c2c_caps(dev_id);

    cudaError_t ce = cudaHostAlloc(
        reinterpret_cast<void**>(&h_mailbox),
        sizeof(GlimmerCoherentSuffixMailbox),
        cudaHostAllocMapped);
    if (ce != cudaSuccess) {
      h_mailbox = nullptr;
      return ce;
    }
    ce = cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_mailbox), h_mailbox, 0);
    if (ce != cudaSuccess) {
      destroy();
      return ce;
    }

    ce = cudaHostAlloc(
        reinterpret_cast<void**>(&h_cancel),
        sizeof(GlimmerCoherentCancelMask),
        cudaHostAllocMapped);
    if (ce != cudaSuccess) {
      destroy();
      return ce;
    }
    ce = cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_cancel), h_cancel, 0);
    if (ce != cudaSuccess) {
      destroy();
      return ce;
    }

    std::memset(h_mailbox, 0, sizeof(GlimmerCoherentSuffixMailbox));
    std::memset(h_cancel,  0, sizeof(GlimmerCoherentCancelMask));
    initialized = true;
    return cudaSuccess;
  }

  void destroy() noexcept {
    if (h_cancel)  { (void)cudaFreeHost(h_cancel);  h_cancel  = nullptr; d_cancel  = nullptr; }
    if (h_mailbox) { (void)cudaFreeHost(h_mailbox); h_mailbox = nullptr; d_mailbox = nullptr; }
    initialized = false;
  }

  ~GlimmerGraceCoherentArena() { destroy(); }
  GlimmerGraceCoherentArena() = default;
  GlimmerGraceCoherentArena(const GlimmerGraceCoherentArena&) = delete;
  GlimmerGraceCoherentArena& operator=(const GlimmerGraceCoherentArena&) = delete;
};

// =============================================================================
// 5. System-Scope Coherent NVLink-C2C PTX Primitives (sm_70 .. sm_121a)
// =============================================================================

namespace detail {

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

__device__ __forceinline__ int32_t ld_relaxed_sys_i32(const int32_t* ptr) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  int32_t val = 0;
  asm volatile("ld.relaxed.sys.global.b32 %0, [%1];"
               : "=r"(val)
               : "l"(ptr)
               : "memory");
  return val;
#else
  return *reinterpret_cast<const volatile int32_t*>(ptr);
#endif
}

__device__ __forceinline__ uint64_t ld_relaxed_sys_u64(const uint64_t* ptr) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  uint64_t val = 0ULL;
  asm volatile("ld.relaxed.sys.global.b64 %0, [%1];"
               : "=l"(val)
               : "l"(ptr)
               : "memory");
  return val;
#else
  return *reinterpret_cast<const volatile uint64_t*>(ptr);
#endif
}

__device__ __forceinline__ void st_relaxed_sys_u32(uint32_t* ptr, uint32_t val) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("st.relaxed.sys.global.b32 [%0], %1;"
               :
               : "l"(ptr), "r"(val)
               : "memory");
#else
  *reinterpret_cast<volatile uint32_t*>(ptr) = val;
#endif
}

__device__ __forceinline__ void st_relaxed_sys_i32(int32_t* ptr, int32_t val) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("st.relaxed.sys.global.b32 [%0], %1;"
               :
               : "l"(ptr), "r"(val)
               : "memory");
#else
  *reinterpret_cast<volatile int32_t*>(ptr) = val;
#endif
}

__device__ __forceinline__ void st_release_sys_u32(uint32_t* ptr, uint32_t val) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("st.release.sys.global.b32 [%0], %1;"
               :
               : "l"(ptr), "r"(val)
               : "memory");
#else
  *reinterpret_cast<volatile uint32_t*>(ptr) = val;
#endif
}

__device__ __forceinline__ void st_release_sys_i32(int32_t* ptr, int32_t val) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("st.release.sys.global.b32 [%0], %1;"
               :
               : "l"(ptr), "r"(val)
               : "memory");
#else
  *reinterpret_cast<volatile int32_t*>(ptr) = val;
#endif
}

// Hardware-ordered zero offset derived from a warp-reduced payload checksum.
// Forces SM scoreboard to wait until EVERY lane's C2C payload load returns
// before issuing the seqlock validation load — 0 full-chip fence.acq_rel.sys!
__device__ __forceinline__ uintptr_t dep_zero_bytes(uint32_t warp_xor) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  // Emit an un-foldable PTX `xor.b32` so NVCC/LLVM CANNOT fold `x ^ x -> 0`
  //              before scheduling the subsequent seqlock validation load!
  uint32_t z;
  asm volatile("xor.b32 %0, %1, %1;" : "=r"(z) : "r"(warp_xor));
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

// Deterministic ranking comparator across the 3 Grace speculation engines:
//   1) Longer `match_len` (longest valid match across Suffix256K / AlphaSAM / Corpus!)
//   2) Longer `bound_prefix_len` (prefers fully bound tokens over unseen AlphaSAM idents)
//   3) Longer usable `eff_len`
//   4) Source specificity tie-break: Suffix256K (1) > AlphaSAM (2) > Corpus (3)
__device__ __forceinline__ bool candidate_beats(
    int32_t mlen, int32_t bpfx, int32_t elen, int32_t src,
    int32_t best_mlen, int32_t best_bpfx, int32_t best_elen, int32_t best_src) noexcept {
  if (best_mlen <= 0) return true;
  if (mlen != best_mlen) return mlen > best_mlen;
  if (bpfx != best_bpfx) return bpfx > best_bpfx;
  if (elen != best_elen) return elen > best_elen;
  // Lower non-zero source_id has higher specificity (1=Suffix256K > 2=AlphaSAM > 3=Corpus)
  return (src > 0) && (best_src <= 0 || src < best_src);
}

static inline cudaError_t graph_add_node_compat(
    cudaGraphNode_t*       out,
    cudaGraph_t            g,
    const cudaGraphNode_t* deps,
    size_t                 ndep,
    cudaGraphNodeParams*   np) noexcept {
#if CUDART_VERSION >= 13000
  return cudaGraphAddNode(out, g, deps, nullptr, ndep, np);
#else
  return cudaGraphAddNode(out, g, deps, ndep, np);
#endif
}

}  // namespace detail

// =============================================================================
// 6. Fast Zero-Spill Device Kernel: `k_glimmer_poll_grace_mailbox`
// =============================================================================
// Launch: `<<<B_slots, 32, 0, stream>>>` (< 2 us on GB10 NVLink-C2C, 0B spills!).
//
// Reads ready Grace CPU draft proposals across all 3 channels:
//   ch 0 = GraceSuffixIndex 256K
//   ch 1 = AlphaSAM AST-renamed refactor match
//   ch 2 = GraceCorpusIndex read-only workspace match
//
// Features:
//   - 0 cudaMemcpy, 0 B GPU VRAM, 100% CUDA Graph capture + replay safe.
//   - Lock-free warp-coherent seqlock verification (0 spin, 0 torn reads).
//   - Strict anchor_tok (+ optional pos0) validation prevents stale async hits.
//   - Strict vocab range validation `[0, 202048)` across all emitted tokens.
//   - Optional fusion with GPU 4K SAM (`merge_with_existing_gpu_sam = 1`):
//     overwrites `d_draft_out` only when Grace strictly beats GPU SAM's match!
//   - Conditional DFlash-2 bypass (`dflash_if_handle != 0` on `B_slots == 1`):
//     sets `0u` on hit (BYPASS 5-layer DFlash-2!), `1u` on miss (RUN DFlash-2!).
// =============================================================================
__global__ __launch_bounds__(32)
void k_glimmer_poll_grace_mailbox(
    GlimmerCoherentSuffixMailbox* __restrict__ mbox,
    const int32_t*                __restrict__ d_slot_ids,          // [B_slots] or nullptr (-> b)
    const int32_t*                __restrict__ d_anchor_toks,       // [B_slots] current anchor token
    const int32_t*                __restrict__ d_pos0,              // [B_slots] optional pos0 (or nullptr)
    int32_t                                    B_slots,             // 1..32
    int32_t                                    max_k,               // 1..63 (15 for DFlash-2, up to 63 for Tree-64)
    int32_t                                    draft_stride,        // row stride of d_draft_out (>= max_k)
    int32_t                                    min_hit_bypass,      // min draft tokens for bypass (default 6)
    int32_t                                    min_match_len,       // min matched suffix length (default 4)
    int32_t*                      __restrict__ d_draft_out,         // [B_slots, draft_stride]
    int32_t*                      __restrict__ d_draft_len_out,     // [B_slots]
    int32_t*                      __restrict__ d_used_bypass_flag,  // [B_slots]
    const int32_t*                __restrict__ d_existing_match_len = nullptr,  // optional GPU 4K SAM match_len
    int32_t                                    merge_with_existing  = 0,        // 1 = preserve GPU SAM if longer
    CondHandle_t                               dflash_if_handle     = 0,        // B==1 conditional IF handle
    GlimmerGracePollMeta*         __restrict__ d_meta_out           = nullptr) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  if (b >= B_slots || lane >= 32) return;

  int32_t eff_max_k = (max_k > kMaxDraftK) ? kMaxDraftK : ((max_k > 0) ? max_k : 0);
  if (draft_stride < eff_max_k) eff_max_k = (draft_stride > 0) ? draft_stride : 0;
  const int32_t eff_min_h = (min_hit_bypass > 0) ? min_hit_bypass : 1;
  const int32_t eff_min_m = (min_match_len > 1) ? min_match_len : 1;
  const int32_t slot_id   = (d_slot_ids != nullptr) ? d_slot_ids[b] : b;

  const int32_t existing_bypass = (merge_with_existing && d_used_bypass_flag != nullptr)
                                      ? d_used_bypass_flag[b]
                                      : 0;
  const int32_t existing_len    = (merge_with_existing && d_draft_len_out != nullptr && existing_bypass != 0)
                                      ? d_draft_len_out[b]
                                      : 0;
  const int32_t existing_mlen   = (merge_with_existing && d_existing_match_len != nullptr && existing_bypass != 0)
                                      ? d_existing_match_len[b]
                                      : 0;

  if (mbox == nullptr || slot_id < 0 || slot_id >= kMaxSlots || eff_max_k <= 0 ||
      d_anchor_toks == nullptr || d_draft_out == nullptr) {
    if (lane == 0) {
      if (!merge_with_existing) {
        if (d_draft_len_out)    d_draft_len_out[b]    = 0;
        if (d_used_bypass_flag) d_used_bypass_flag[b] = 0;
      }
      const uint32_t if_v = (existing_bypass != 0) ? 0u : 1u;
      if (d_meta_out != nullptr) {
        GlimmerGracePollMeta m{};
        m.draft_len     = existing_len;
        m.match_len     = existing_mlen;
        m.flags         = 0u;
        m.bypass_dflash = existing_bypass;
        m.dflash_if_val = if_v;
        d_meta_out[b]   = m;
      }
#if GLIMMER_HAS_COND_GRAPH
      if (B_slots == 1 && b == 0 && dflash_if_handle != 0) {
        cudaGraphSetConditional(dflash_if_handle, if_v);
      }
#else
      (void)dflash_if_handle;
#endif
    }
    return;
  }

  const int32_t cur_anchor = d_anchor_toks[b];
  const int32_t cur_pos    = (d_pos0 != nullptr) ? d_pos0[b] : -1;

  GlimmerMailboxSlot* slot = &mbox->slots[slot_id];

  int32_t  best_ch    = -1;
  uint32_t best_seq   = 0u;
  int32_t  best_mlen  = 0;
  int32_t  best_bpfx  = 0;
  int32_t  best_len   = 0;
  int32_t  best_src   = GLIMMER_GRACE_SRC_NONE;
  uint32_t best_flags = 0u;
  int32_t  best_tok0  = 0;  // lane's token [0..31]
  int32_t  best_tok1  = 0;  // lane's token [32..62]
  uint32_t stale_cnt  = 0u;
  uint32_t torn_cnt   = 0u;
  uint32_t skip_mask  = 0u;  // bitmask of channels permanently rejected (e.g. OOB/stale)

  // Warp-Parallel 3-Channel Coalesced C2C Poll (<= 2 bounded attempts, 0 spins, 0 spills!):
  //   - RTT 1: Lanes 0..2 fetch `seq_ready` of ALL 3 channels simultaneously!
  //   - RTT 2: Lanes 0..23 fetch ALL metadata words [1..7] of ALL 3 channels simultaneously!
  //   - Pure register warp-shuffle arbitration selects the SINGLE winning channel!
  //   - RTT 3: All 32 lanes fetch ONLY the winning channel's K<=63 tokens in 1 coalesced sweep!
  //   - RTT 4: Lane 0 validates winning channel's seqlock (`seq_ready == seq_commit == s1`)!
  for (int32_t attempt = 0; attempt < 2; ++attempt) {
    // RTT 1: Parallel acquire of seq_ready across all 3 channels (lanes 0, 1, 2)
    uint32_t lane_s1 = 0u;
    if (lane < kNumChannels && ((skip_mask & (1u << lane)) == 0u)) {
      lane_s1 = detail::ld_acquire_sys_u32(&slot->channels[lane].seq_ready);
    }
    const uint32_t s1_c0 = __shfl_sync(0xFFFFFFFFu, lane_s1, 0);
    const uint32_t s1_c1 = __shfl_sync(0xFFFFFFFFu, lane_s1, 1);
    const uint32_t s1_c2 = __shfl_sync(0xFFFFFFFFu, lane_s1, 2);

    const bool live0 = (s1_c0 != 0u) && ((s1_c0 & 1u) == 0u);
    const bool live1 = (s1_c1 != 0u) && ((s1_c1 & 1u) == 0u);
    const bool live2 = (s1_c2 != 0u) && ((s1_c2 & 1u) == 0u);
    if (!live0 && !live1 && !live2) {
      if ((s1_c0 & 1u) || (s1_c1 & 1u) || (s1_c2 & 1u)) torn_cnt += 1u;
      break;
    }

    // RTT 2: Parallel metadata load across ALL live channels simultaneously!
    // Mapping: lane = ch * 8 + word_idx (ch in 0..2, word_idx in 1..7 -> 21 active lanes!)
    const int32_t my_ch = lane >> 3;
    const int32_t my_w  = lane & 7;
    const bool my_live  = (my_ch == 0) ? live0 : ((my_ch == 1) ? live1 : ((my_ch == 2) ? live2 : false));
    int32_t my_val = 0;
    if (my_live && my_w >= 1 && my_w <= 7) {
      const auto* words = reinterpret_cast<const int32_t*>(&slot->channels[my_ch]);
      my_val = detail::ld_relaxed_sys_i32(words + my_w);
    }

    // Register-only warp-shuffle arbitration across all 3 channels (0 memory traffic!)
    int32_t  win_ch   = -1;
    uint32_t win_seq  = 0u;
    int32_t  win_mlen = 0;
    int32_t  win_bpfx = 0;
    int32_t  win_len  = 0;
    int32_t  win_src  = GLIMMER_GRACE_SRC_NONE;
    uint32_t win_flg  = 0u;
    uint32_t win_mxor = 0u;
    uint32_t round_stale = 0u;

    #pragma unroll
    for (int32_t c = 0; c < kNumChannels; ++c) {
      const bool clive = (c == 0) ? live0 : ((c == 1) ? live1 : live2);
      const uint32_t cs1 = (c == 0) ? s1_c0 : ((c == 1) ? s1_c1 : s1_c2);
      const int32_t base_l = c << 3;
      const int32_t  anc      = __shfl_sync(0xFFFFFFFFu, my_val, base_l + 1);
      const int32_t  apos     = __shfl_sync(0xFFFFFFFFu, my_val, base_l + 2);
      const int32_t  raw_dlen = __shfl_sync(0xFFFFFFFFu, my_val, base_l + 3);
      const int32_t  raw_mlen = __shfl_sync(0xFFFFFFFFu, my_val, base_l + 4);
      const int32_t  bpfx     = __shfl_sync(0xFFFFFFFFu, my_val, base_l + 5);
      const int32_t  src      = __shfl_sync(0xFFFFFFFFu, my_val, base_l + 6);
      const uint32_t flg      = static_cast<uint32_t>(__shfl_sync(0xFFFFFFFFu, my_val, base_l + 7));

      // P1: Immediately clamp draft_len and match_len to [0, 63] (and <= eff_max_k) before any use!
      const int32_t  dlen_63  = (raw_dlen < 0) ? 0 : ((raw_dlen > kMaxDraftK) ? kMaxDraftK : raw_dlen);
      const int32_t  dlen     = (dlen_63 > eff_max_k) ? eff_max_k : dlen_63;
      const int32_t  mlen     = (raw_mlen < 0) ? 0 : ((raw_mlen > kMaxDraftK) ? kMaxDraftK : raw_mlen);

      if (!clive) continue;
      if ((flg & GLIMMER_GRACE_FLAG_TIP_EXT) != 0u) continue;
      if (dlen <= 0 || src <= GLIMMER_GRACE_SRC_NONE || src > GLIMMER_GRACE_SRC_CORPUS) continue;

      const bool anc_ok = (anc == cur_anchor);
      const bool pos_ok = (apos < 0 || cur_pos < 0 || apos == cur_pos);
      if (!anc_ok || !pos_ok) {
        round_stale += 1u;
        continue;
      }

      const int32_t clamped_len = dlen;
      const int32_t clamped_bp  = (bpfx > clamped_len) ? clamped_len : ((bpfx < 0) ? 0 : bpfx);
      if (clamped_len < eff_min_h || mlen < eff_min_m) continue;

      if (detail::candidate_beats(mlen, clamped_bp, clamped_len, src,
                                  win_mlen, win_bpfx, win_len, win_src)) {
        win_ch   = c;
        win_seq  = cs1;
        win_mlen = mlen;
        win_bpfx = clamped_bp;
        win_len  = clamped_len;
        win_src  = src;
        win_flg  = flg;
        win_mxor = static_cast<uint32_t>(anc ^ apos ^ raw_dlen ^ raw_mlen ^ bpfx ^ src) ^ flg;
      }
    }

    if (win_ch < 0) {
      stale_cnt += round_stale;
      break;
    }

    // RTT 3: Single 64-bit vectorized coalesced C2C load of winning channel's K<=63 tokens!
    // Lane `l` loads (tokens[2*l], tokens[2*l + 1]) in ONE 8B transaction:
    //   K=15 -> only 8 lanes active = ONE 64B cache line!
    //   K=63 -> 32 lanes x 8B = ONE 256B coalesced sweep!
    const GlimmerMailboxChannel* wch = &slot->channels[win_ch];
    const int32_t idx0 = lane << 1;
    const int32_t idx1 = idx0 + 1;
    uint64_t tok_pair = 0ULL;
    if (idx0 < win_len) {
      const auto* tok_u64 = reinterpret_cast<const uint64_t*>(&wch->tokens[0]);
      tok_pair = detail::ld_relaxed_sys_u64(tok_u64 + lane);
    }
    const int32_t c_tok0 = static_cast<int32_t>(static_cast<uint32_t>(tok_pair & 0xFFFFFFFFULL));
    const int32_t c_tok1 = static_cast<int32_t>(static_cast<uint32_t>(tok_pair >> 32));

    const bool v0 = (idx0 >= win_len) || (c_tok0 >= 0 && c_tok0 < kVocabSize);
    const bool v1 = (idx1 >= win_len) || (c_tok1 >= 0 && c_tok1 < kVocabSize);
    const bool all_tok_valid = (__ballot_sync(0xFFFFFFFFu, v0 && v1) == 0xFFFFFFFFu);

    // RTT 4: Hardware-ordered seqlock validation on winning channel (lanes 0 & 1 in parallel!)
    const uint32_t warp_dep = detail::warp_xor_all(static_cast<uint32_t>(c_tok0 ^ c_tok1)) ^ win_mxor;
    const uintptr_t zoff = detail::dep_zero_bytes(warp_dep);
    uint32_t v_chk = win_seq;
    if (lane == 0) {
      v_chk = detail::ld_acquire_sys_u32(
          reinterpret_cast<const uint32_t*>(reinterpret_cast<uintptr_t>(&wch->seq_ready) + zoff));
    } else if (lane == 1) {
      // Use acquire-system load on seq_commit to match the seqlock acquire protocol!
      v_chk = detail::ld_acquire_sys_u32(
          reinterpret_cast<const uint32_t*>(reinterpret_cast<uintptr_t>(&wch->seq_commit) + zoff));
    }
    const bool seq_clean = (__ballot_sync(0xFFFFFFFFu, v_chk == win_seq) == 0xFFFFFFFFu);

    if (seq_clean && all_tok_valid) {
      best_ch    = win_ch;
      best_seq   = win_seq;
      best_mlen  = win_mlen;
      best_bpfx  = win_bpfx;
      best_len   = win_len;
      best_src   = win_src;
      best_flags = win_flg;
      best_tok0  = c_tok0;
      best_tok1  = c_tok1;
      stale_cnt += round_stale;
      break;
    }
    if (!all_tok_valid && seq_clean) {
      // Genuine OOB token in this channel -> mask it out and retry remaining channels!
      skip_mask |= (1u << win_ch);
    } else {
      torn_cnt += 1u;
    }
  }

  // Decide whether Grace wins (either standalone OR beating existing GPU 4K SAM)
  bool grace_wins = (best_ch >= 0 && best_len >= eff_min_h);
  if (grace_wins && merge_with_existing && existing_bypass != 0) {
    grace_wins = (best_mlen > existing_mlen) ||
                 (best_mlen == existing_mlen && best_len > existing_len);
  }

  if (grace_wins) {
    const size_t row_off = static_cast<size_t>(b) * static_cast<size_t>(draft_stride);
    const int32_t idx0 = lane << 1;
    const int32_t idx1 = idx0 + 1;
    if (idx0 < best_len) {
      d_draft_out[row_off + static_cast<size_t>(idx0)] = best_tok0;
    }
    if (idx1 < best_len) {
      d_draft_out[row_off + static_cast<size_t>(idx1)] = best_tok1;
    }
  }

  __syncwarp(0xFFFFFFFFu);

  if (lane == 0) {
    const int32_t final_bypass = (grace_wins || existing_bypass != 0) ? 1 : 0;
    const uint32_t if_val      = (final_bypass != 0) ? 0u : 1u;

    if (grace_wins) {
      if (d_draft_len_out)    d_draft_len_out[b]    = best_len;
      if (d_used_bypass_flag) d_used_bypass_flag[b] = 1;

      // Coalesced single-release coherent feedback to Grace CPU (0 RMW stalls!)
      GlimmerMailboxSlotFeedback* fb = &slot->feedback;
      detail::st_relaxed_sys_i32(&fb->last_chosen_source, best_src);
      detail::st_relaxed_sys_i32(&fb->last_draft_len, best_len);
      detail::st_relaxed_sys_i32(&fb->last_match_len, best_mlen);
      detail::st_release_sys_u32(&fb->seq_consumed[best_ch], best_seq);
    } else {
      if (!merge_with_existing) {
        if (d_draft_len_out)    d_draft_len_out[b]    = 0;
        if (d_used_bypass_flag) d_used_bypass_flag[b] = 0;
      }
      // On miss: ZERO C2C write traffic to host feedback cache line!
    }

    if (d_meta_out != nullptr) {
      GlimmerGracePollMeta m{};
      m.draft_len        = grace_wins ? best_len : existing_len;
      m.match_len        = grace_wins ? best_mlen : existing_mlen;
      m.bound_prefix_len = grace_wins ? best_bpfx : 0;
      m.source_id        = grace_wins ? best_src : GLIMMER_GRACE_SRC_NONE;
      m.flags            = grace_wins ? best_flags : 0u;
      m.seq_seen         = grace_wins ? best_seq : 0u;
      m.bypass_dflash    = final_bypass;
      m.dflash_if_val    = if_val;
      m.stale_skips      = stale_cnt;
      m.torn_retries     = torn_cnt;
      m.grace_won        = grace_wins ? 1u : 0u;
      d_meta_out[b]      = m;
    }

#if GLIMMER_HAS_COND_GRAPH
    if (B_slots == 1 && b == 0 && dflash_if_handle != 0) {
      cudaGraphSetConditional(dflash_if_handle, if_val);
    }
#else
    (void)dflash_if_handle;
#endif
  }
}

// =============================================================================
// 7. Zero-Spill Tip-Extension Kernel: `k_glimmer_grace_extend_tip`
// =============================================================================
// Ready for Wave 4 Tree-32/64 & K=15 -> K=31/63 zero-GPU-cost tip extension!
// Given an existing draft `d_draft_io[b, 0..base_len-1]` (e.g., from DFlash-2),
// queries Grace mailbox channels anchored at `tip_anchor = d_draft_io[b, base_len-1]`
// and appends up to `max_k - base_len` lossless tokens (total <= 63) in < 1.5 us!
// =============================================================================
__global__ __launch_bounds__(32)
void k_glimmer_grace_extend_tip(
    GlimmerCoherentSuffixMailbox* __restrict__ mbox,
    const int32_t*                __restrict__ d_slot_ids,     // [B_slots] or nullptr
    const int32_t*                __restrict__ d_pos0,         // [B_slots] or nullptr
    int32_t                                    B_slots,
    int32_t                                    max_k,          // up to 63
    int32_t                                    draft_stride,   // >= max_k
    int32_t                                    min_match_len,  // default 6 for tip ext
    int32_t*                      __restrict__ d_draft_io,     // [B_slots, draft_stride]
    int32_t*                      __restrict__ d_draft_len_io, // [B_slots]
    int32_t*                      __restrict__ d_added_out = nullptr) {
  const int32_t b    = static_cast<int32_t>(blockIdx.x);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  if (b >= B_slots || lane >= 32) return;

  if (mbox == nullptr || d_draft_io == nullptr || d_draft_len_io == nullptr) {
    if (lane == 0 && d_added_out) d_added_out[b] = 0;
    return;
  }

  const int32_t slot_id   = (d_slot_ids != nullptr) ? d_slot_ids[b] : b;
  int32_t eff_max_k       = (max_k > kMaxDraftK) ? kMaxDraftK : ((max_k > 0) ? max_k : 0);
  if (draft_stride < eff_max_k) eff_max_k = (draft_stride > 0) ? draft_stride : 0;
  const int32_t base_len  = d_draft_len_io[b];
  if (slot_id < 0 || slot_id >= kMaxSlots || eff_max_k <= 0 || base_len <= 0 || base_len >= eff_max_k) {
    if (lane == 0 && d_added_out) d_added_out[b] = 0;
    return;
  }

  const int32_t room       = eff_max_k - base_len;
  const size_t  row_off    = static_cast<size_t>(b) * static_cast<size_t>(draft_stride);
  const int32_t tip_anchor = d_draft_io[row_off + static_cast<size_t>(base_len - 1)];
  const int32_t tip_pos    = (d_pos0 != nullptr) ? (d_pos0[b] + base_len) : -1;
  const int32_t eff_min_m  = (min_match_len > 1) ? min_match_len : 1;

  GlimmerMailboxSlot* slot = &mbox->slots[slot_id];

  int32_t  best_ch   = -1;
  uint32_t best_seq  = 0u;
  int32_t  best_mlen = 0;
  int32_t  best_bpfx = 0;
  int32_t  best_len  = 0;
  int32_t  best_src  = GLIMMER_GRACE_SRC_NONE;
  int32_t  best_tok0 = 0;
  int32_t  best_tok1 = 0;

  for (int32_t ch_idx = 0; ch_idx < kNumChannels; ++ch_idx) {
    const GlimmerMailboxChannel* ch = &slot->channels[ch_idx];
    uint32_t s1_0 = 0u;
    if (lane == 0) {
      s1_0 = detail::ld_acquire_sys_u32(&ch->seq_ready);
    }
    s1_0 = __shfl_sync(0xFFFFFFFFu, s1_0, 0);
    if (s1_0 == 0u || (s1_0 & 1u) != 0u) {
      continue;
    }

    int32_t anc  = 0;
    int32_t apos = -1;
    int32_t dlen = 0;
    int32_t mlen = 0;
    int32_t bpfx = 0;
    int32_t src  = 0;
    if (lane == 0) {
      anc  = detail::ld_relaxed_sys_i32(&ch->anchor_tok);
      apos = detail::ld_relaxed_sys_i32(&ch->anchor_pos);
      dlen = detail::ld_relaxed_sys_i32(&ch->draft_len);
      mlen = detail::ld_relaxed_sys_i32(&ch->match_len);
      bpfx = detail::ld_relaxed_sys_i32(&ch->bound_prefix_len);
      src  = detail::ld_relaxed_sys_i32(&ch->source_id);
    }
    anc  = __shfl_sync(0xFFFFFFFFu, anc,  0);
    apos = __shfl_sync(0xFFFFFFFFu, apos, 0);
    const int32_t raw_dlen = __shfl_sync(0xFFFFFFFFu, dlen, 0);
    const int32_t raw_mlen = __shfl_sync(0xFFFFFFFFu, mlen, 0);
    bpfx = __shfl_sync(0xFFFFFFFFu, bpfx, 0);
    src  = __shfl_sync(0xFFFFFFFFu, src,  0);

    // P1: Immediately clamp draft_len & match_len to [0, 63] and <= min(room, 63) before any indexing!
    const int32_t eff_room = (room > kMaxDraftK) ? kMaxDraftK : ((room > 0) ? room : 0);
    const int32_t dlen_63  = (raw_dlen < 0) ? 0 : ((raw_dlen > kMaxDraftK) ? kMaxDraftK : raw_dlen);
    dlen = (dlen_63 > eff_room) ? eff_room : dlen_63;
    mlen = (raw_mlen < 0) ? 0 : ((raw_mlen > kMaxDraftK) ? kMaxDraftK : raw_mlen);

    if (anc != tip_anchor || (apos >= 0 && tip_pos >= 0 && apos != tip_pos)) continue;
    if (dlen <= 0 || mlen < eff_min_m || src <= 0 || src > kNumChannels) continue;

    const int32_t take    = dlen;
    const int32_t take_bp = (bpfx > take) ? take : ((bpfx < 0) ? 0 : bpfx);
    if (!detail::candidate_beats(mlen, take_bp, take, src,
                                 best_mlen, best_bpfx, best_len, best_src)) {
      continue;
    }

    const int32_t c_tok0 = (lane < take)      ? detail::ld_relaxed_sys_i32(&ch->tokens[lane])      : 0;
    const int32_t c_tok1 = (lane + 32 < take) ? detail::ld_relaxed_sys_i32(&ch->tokens[lane + 32]) : 0;

    const bool v0 = (lane >= take)      || (c_tok0 >= 0 && c_tok0 < kVocabSize);
    const bool v1 = (lane + 32 >= take) || (c_tok1 >= 0 && c_tok1 < kVocabSize);
    const bool all_tok_valid = (__ballot_sync(0xFFFFFFFFu, v0 && v1) == 0xFFFFFFFFu);

    const uint32_t meta_xor = static_cast<uint32_t>(anc ^ apos ^ raw_dlen ^ raw_mlen ^ bpfx ^ src);
    const uint32_t warp_dep = detail::warp_xor_all(static_cast<uint32_t>(c_tok0 ^ c_tok1)) ^ meta_xor;
    uint32_t seq_ok = 0u;
    if (lane == 0) {
      const uintptr_t zoff = detail::dep_zero_bytes(warp_dep);
      const auto* sr_ptr = reinterpret_cast<const uint32_t*>(
          reinterpret_cast<uintptr_t>(&ch->seq_ready) + zoff);
      const auto* sc_ptr = reinterpret_cast<const uint32_t*>(
          reinterpret_cast<uintptr_t>(&ch->seq_commit) + zoff);
      const uint32_t s2 = detail::ld_acquire_sys_u32(sr_ptr);
      const uint32_t sc = detail::ld_acquire_sys_u32(sc_ptr);
      seq_ok = (s2 == s1_0 && sc == s1_0) ? 1u : 0u;
    }
    if (all_tok_valid && __shfl_sync(0xFFFFFFFFu, seq_ok, 0) != 0u) {
      best_ch   = ch_idx;
      best_seq  = s1_0;
      best_mlen = mlen;
      best_bpfx = take_bp;
      best_len  = take;
      best_src  = src;
      best_tok0 = c_tok0;
      best_tok1 = c_tok1;
    }
  }

  if (best_ch >= 0 && best_len > 0) {
    if (lane < best_len) {
      d_draft_io[row_off + static_cast<size_t>(base_len + lane)] = best_tok0;
    }
    if (lane + 32 < best_len) {
      d_draft_io[row_off + static_cast<size_t>(base_len + lane + 32)] = best_tok1;
    }
    __syncwarp(0xFFFFFFFFu);
    if (lane == 0) {
      d_draft_len_io[b] = base_len + best_len;
      if (d_added_out) d_added_out[b] = best_len;
      detail::st_release_sys_u32(&slot->feedback.seq_consumed[best_ch], best_seq);
    }
  } else if (lane == 0) {
    if (d_added_out) d_added_out[b] = 0;
  }
}

// =============================================================================
// 8. 0-us C2C-Coherent GPU Stop/Cancel Kernels (`k_glimmer_while_decide`)
// =============================================================================
// Reads `GlimmerCoherentCancelMask` via `ld.acquire.sys.global.b32` inside
// captured CUDA 12.4+/13.0 Conditional WHILE graphs -> immediate 0-us abort
// saving 100-600 ms/burst on SSE client disconnect or K-way sibling completion!
// =============================================================================

__device__ __forceinline__ void while_seed_coherent_impl(
    GlimmerWhileDecideState*   __restrict__ state,
    GlimmerCoherentCancelMask* __restrict__ cancel,
    int32_t                                 max_steps,
    CondHandle_t                            while_handle) {
  state->step_counter     = 0;
  state->max_steps        = max_steps;
  state->eos_bits         = 0u;
  state->aborted_bits     = 0u;
  state->grace_bypass_cnt = 0;
  state->dflash_run_cnt   = 0;

  uint32_t active  = 1u;
  uint32_t canc    = 0u;
  uint32_t g_abort = 0u;
  uint32_t gen     = 0u;
  if (cancel != nullptr) {
    // Acquire generation FIRST to synchronize with cancel_mask_reset_burst() RELEASE stores!
    gen     = detail::ld_acquire_sys_u32(&cancel->generation);
    canc    = detail::ld_acquire_sys_u32(&cancel->cancel_bits);
    active  = detail::ld_relaxed_sys_u32(&cancel->active_bits);
    g_abort = detail::ld_relaxed_sys_u32(&cancel->global_abort);
  }
  state->seed_generation = gen;

  const uint32_t live = active & ~canc;
  uint32_t reason = GLIMMER_CANCEL_RUNNING;
  bool go = true;
  if (max_steps <= 0) {
    go = false; reason = GLIMMER_CANCEL_MAX_STEPS;
  } else if (g_abort != 0u) {
    go = false; reason = GLIMMER_CANCEL_GLOBAL_ABORT;
    state->aborted_bits = active;
  } else if (live == 0u) {
    go = false; reason = GLIMMER_CANCEL_HOST_SLOT;
    state->aborted_bits = active & canc;
  }

  state->last_reason   = reason;
  state->still_running = go ? 1u : 0u;
  if (cancel != nullptr) {
    detail::st_relaxed_sys_u32(&cancel->gpu_finished_bits, 0u);
    detail::st_relaxed_sys_u32(&cancel->gpu_aborted_bits, state->aborted_bits);
    detail::st_relaxed_sys_u32(&cancel->gpu_abort_reason, reason);
    detail::st_release_sys_u32(&cancel->gpu_steps_done, 0u);
  }

#if GLIMMER_HAS_COND_GRAPH
  if (while_handle != 0) {
    cudaGraphSetConditional(while_handle, go ? 1u : 0u);
  }
#else
  (void)while_handle;
#endif
}

__global__ __launch_bounds__(32)
void k_glimmer_while_seed_coherent(
    GlimmerWhileDecideState*   __restrict__ state,
    GlimmerCoherentCancelMask* __restrict__ cancel,
    int32_t                                 max_steps,
    CondHandle_t                            while_handle) {
  if (blockIdx.x != 0 || threadIdx.x != 0 || state == nullptr) return;
  while_seed_coherent_impl(state, cancel, max_steps, while_handle);
}

// Wave 10.6 Trap #1 Fix: Device-scalar max_steps variant so changing `cfg.max_rounds` (1<->2<->3<->8)
// NEVER invalidates or re-captures the Conditional CUDA WHILE Graph!
__global__ __launch_bounds__(32)
void k_glimmer_while_seed_coherent_dev(
    GlimmerWhileDecideState*   __restrict__ state,
    GlimmerCoherentCancelMask* __restrict__ cancel,
    const int32_t*             __restrict__ d_max_steps,
    CondHandle_t                            while_handle) {
  if (blockIdx.x != 0 || threadIdx.x != 0 || state == nullptr) return;
  const int32_t max_steps = (d_max_steps != nullptr) ? *d_max_steps : 1;
  while_seed_coherent_impl(state, cancel, max_steps, while_handle);
}

__global__ __launch_bounds__(32)
void k_glimmer_while_decide(
    GlimmerWhileDecideState*   __restrict__ state,
    GlimmerCoherentCancelMask* __restrict__ cancel,
    const int32_t*             __restrict__ d_used_bypass_flag,  // optional [1]
    const int32_t*             __restrict__ d_slot_stop_flags,   // optional [B_slots] (1=EOS/done)
    int32_t                                 B_slots,             // 1..32
    CondHandle_t                            while_handle,
    const int32_t*             __restrict__ d_slot_ids = nullptr) {
  if (blockIdx.x != 0 || threadIdx.x != 0 || state == nullptr) return;

  if (d_used_bypass_flag != nullptr) {
    if (*d_used_bypass_flag != 0) state->grace_bypass_cnt += 1;
    else                          state->dflash_run_cnt   += 1;
  }

  const int32_t next_step = state->step_counter + 1;
  state->step_counter = next_step;

  // Gather per-slot EOS/finished bits from device verify kernel
  uint32_t eos_bits = state->eos_bits;
  if (d_slot_stop_flags != nullptr) {
    const int32_t nb = (B_slots > kMaxSlots) ? kMaxSlots : ((B_slots > 0) ? B_slots : 0);
    for (int32_t b = 0; b < nb; ++b) {
      if (d_slot_stop_flags[b] != 0) {
        const int32_t sid = (d_slot_ids != nullptr) ? d_slot_ids[b] : b;
        if (sid >= 0 && sid < kMaxSlots) {
          eos_bits |= (1u << static_cast<uint32_t>(sid));
        }
      }
    }
  }
  state->eos_bits = eos_bits;

  // Coherent 0-us C2C read of host cancel bitmask + K-way sibling groups
  uint32_t active  = (B_slots >= 32) ? 0xFFFFFFFFu : ((B_slots > 0) ? ((1u << static_cast<uint32_t>(B_slots)) - 1u) : 1u);
  uint32_t canc    = 0u;
  uint32_t g_abort = 0u;
  uint32_t kway_aborted = 0u;
  bool     gen_mismatch = false;

  if (cancel != nullptr) {
    // Acquire generation FIRST so reset_burst() stores are observed cleanly and stale generations
    // cannot cross-contaminate a newly admitted burst!
    const uint32_t cur_gen = detail::ld_acquire_sys_u32(&cancel->generation);
    if (state->seed_generation == 0u) {
      state->seed_generation = cur_gen;
    }
    if (cur_gen != state->seed_generation) {
      gen_mismatch = true;
    } else {
      canc    = detail::ld_acquire_sys_u32(&cancel->cancel_bits);
      active  = detail::ld_relaxed_sys_u32(&cancel->active_bits);
      g_abort = detail::ld_relaxed_sys_u32(&cancel->global_abort);

      // K-way sibling cancellation: ONLY inspect sibling groups if >= 1 slot hit EOS/done!
      if (eos_bits != 0u) {
        #pragma unroll
        for (int32_t g = 0; g < kMaxKwayGroups; ++g) {
          const uint32_t gmask = detail::ld_relaxed_sys_u32(&cancel->kway_group_mask[g]);
          if (gmask != 0u && (eos_bits & gmask) != 0u) {
            kway_aborted |= (gmask & ~eos_bits);
          }
        }
      }
    }
  }

  const uint32_t host_aborted = active & canc;
  const uint32_t all_aborted  = state->aborted_bits | host_aborted | (kway_aborted & active) | (g_abort ? active : 0u);
  state->aborted_bits = all_aborted;

  const uint32_t remaining = active & ~(eos_bits | all_aborted);

  uint32_t reason = GLIMMER_CANCEL_RUNNING;
  bool keep = true;
  if (gen_mismatch) {
    // Host reset the cancel mask for a newer burst generation -> exit cleanly without clobbering!
    keep = false; reason = GLIMMER_CANCEL_HOST_SLOT;
  } else if (g_abort != 0u) {
    keep = false; reason = GLIMMER_CANCEL_GLOBAL_ABORT;
  } else if (remaining == 0u) {
    keep = false;
    if ((host_aborted & ~eos_bits) != 0u) {
      reason = GLIMMER_CANCEL_HOST_SLOT;
    } else if ((kway_aborted & active) != 0u) {
      reason = GLIMMER_CANCEL_KWAY_SIBLING;
    } else {
      reason = GLIMMER_CANCEL_EOS_ALL;
    }
  } else if (next_step >= state->max_steps) {
    keep = false; reason = GLIMMER_CANCEL_MAX_STEPS;
  }

  state->last_reason   = reason;
  state->still_running = keep ? 1u : 0u;

  if (cancel != nullptr && !gen_mismatch) {
    // Coalesced single-release writeback (3 relaxed writes + 1 release fence on gpu_steps_done!)
    detail::st_relaxed_sys_u32(&cancel->gpu_finished_bits, eos_bits);
    detail::st_relaxed_sys_u32(&cancel->gpu_aborted_bits, all_aborted);
    detail::st_relaxed_sys_u32(&cancel->gpu_abort_reason, reason);
    detail::st_release_sys_u32(&cancel->gpu_steps_done, static_cast<uint32_t>(next_step));
  }

#if GLIMMER_HAS_COND_GRAPH
  if (while_handle != 0) {
    cudaGraphSetConditional(while_handle, keep ? 1u : 0u);
  }
#else
  (void)while_handle;
#endif
}

// Batched 1-warp coherent cancel propagator for B <= 32 continuous batching (`<<<1, 32>>>`, < 0.5 us)
__global__ __launch_bounds__(32)
void k_glimmer_poll_cancel_batch(
    const GlimmerCoherentCancelMask* __restrict__ cancel,
    const int32_t*                   __restrict__ d_slot_ids,   // [B_slots] or nullptr
    int32_t                                       B_slots,      // 1..32
    int32_t*                         __restrict__ d_stop_flags, // [B_slots] (OR'd to 1 on cancel)
    uint32_t                                      expected_gen = 0u)
{
  if (blockIdx.x != 0 || cancel == nullptr || d_stop_flags == nullptr) return;
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  if (lane >= 32) return;

  uint32_t canc = 0u;
  uint32_t g_abort = 0u;
  if (lane == 0) {
    const uint32_t cur_gen = detail::ld_acquire_sys_u32(&cancel->generation);
    if (expected_gen == 0u || cur_gen == expected_gen) {
      canc    = detail::ld_acquire_sys_u32(&cancel->cancel_bits);
      g_abort = detail::ld_relaxed_sys_u32(&cancel->global_abort);
    }
  }
  canc    = __shfl_sync(0xFFFFFFFFu, canc, 0);
  g_abort = __shfl_sync(0xFFFFFFFFu, g_abort, 0);

  if (lane < B_slots && lane < kMaxSlots) {
    const int32_t sid = (d_slot_ids != nullptr) ? d_slot_ids[lane] : lane;
    if (sid >= 0 && sid < kMaxSlots) {
      if (g_abort != 0u || ((canc & (1u << static_cast<uint32_t>(sid))) != 0u)) {
        d_stop_flags[lane] = 1;
      }
    }
  }
}

}  // namespace glimmer_grace
